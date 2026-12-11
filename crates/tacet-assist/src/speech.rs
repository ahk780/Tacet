//! The loaded speech models, shared by everything that needs them.
//!
//! Loading a model takes seconds and hundreds of megabytes, so each is loaded once, when it is
//! first needed, and kept while it is in use and for a while afterwards: [`Speech::release_idle`]
//! lets go of the ones nobody has used for some time, [`Speech::unload`] of all of them.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::Result;

use crate::models::ModelStore;
use crate::segment::{Segmenter, SegmenterOptions};
use crate::speakers::{Diarizer, DiarizerOptions, SpeakerEncoder};
use crate::transcribe::{Transcriber, TranscriberOptions};
use crate::audio::Audio;
use crate::vocabulary::Vocabulary;
use crate::voice::Voice;

/// A loaded model, and when it was last seen in use.
struct Kept<T> {
    model: Arc<T>,
    used: Instant,
}

impl<T> Kept<T> {
    fn new(model: Arc<T>) -> Self {
        Self { model, used: Instant::now() }
    }

    /// Hand it out: it is in use now.
    fn take(&mut self) -> Arc<T> {
        self.used = Instant::now();
        self.model.clone()
    }

    /// Has nobody held it for at least `idle`? Whoever uses a model holds a copy of the
    /// pointer, so more than one holder means: in use at this moment.
    fn is_idle(&mut self, idle: Duration) -> bool {
        if Arc::strong_count(&self.model) > 1 {
            self.used = Instant::now();
            return false;
        }
        self.used.elapsed() >= idle
    }
}

pub struct Speech {
    store: ModelStore,
    transcribers: Mutex<HashMap<String, Kept<Transcriber>>>,
    encoder: Mutex<Option<Kept<SpeakerEncoder>>>,
    voices: Mutex<HashMap<String, Kept<Voice>>>,
    /// The sample of the user's own voice, for the voice model that copies a voice.
    own_voice: Mutex<Option<Arc<Audio>>>,
    /// Names and special words to spell the way the user does.
    vocabulary: Mutex<Arc<Vocabulary>>,
}

impl Speech {
    pub fn new(store: ModelStore) -> Arc<Self> {
        Arc::new(Self {
            store,
            transcribers: Mutex::new(HashMap::new()),
            encoder: Mutex::new(None),
            voices: Mutex::new(HashMap::new()),
            own_voice: Mutex::new(None),
            vocabulary: Mutex::default(),
        })
    }

    pub fn store(&self) -> &ModelStore {
        &self.store
    }

    /// The transcriber for these options, loading it if this is the first use.
    pub fn transcriber(&self, options: &TranscriberOptions) -> Result<Arc<Transcriber>> {
        let key = format!(
            "{}|{}|{}",
            options.model.as_deref().unwrap_or(""),
            options.language.as_deref().unwrap_or(""),
            options.threads
        );
        let mut loaded = self.transcribers.lock().unwrap();
        if let Some(t) = loaded.get_mut(&key) {
            return Ok(t.take());
        }
        let transcriber = Arc::new(Transcriber::load(&self.store, options)?);
        transcriber.set_vocabulary(self.vocabulary.lock().unwrap().clone());
        // One transcriber in memory at a time: they are the big ones.
        loaded.clear();
        loaded.insert(key, Kept::new(transcriber.clone()));
        Ok(transcriber)
    }

    /// The voiceprint model.
    pub fn encoder(&self) -> Result<Arc<SpeakerEncoder>> {
        let mut loaded = self.encoder.lock().unwrap();
        if let Some(e) = loaded.as_mut() {
            return Ok(e.take());
        }
        let encoder = Arc::new(SpeakerEncoder::load(&self.store)?);
        *loaded = Some(Kept::new(encoder.clone()));
        Ok(encoder)
    }

    /// A fresh speech detector. Each stream of audio needs its own.
    pub fn segmenter(&self, options: &SegmenterOptions) -> Result<Segmenter> {
        Segmenter::load(&self.store, options)
    }

    /// The whole-recording speaker finder. Not kept: it is only needed now and then.
    pub fn diarizer(&self, options: &DiarizerOptions) -> Result<Diarizer> {
        Diarizer::load(&self.store, options)
    }

    /// A text-to-speech voice model.
    pub fn voice(&self, model: Option<&str>) -> Result<Arc<Voice>> {
        let key = model.unwrap_or("").to_string();
        let mut loaded = self.voices.lock().unwrap();
        if let Some(v) = loaded.get_mut(&key) {
            return Ok(v.take());
        }
        let voice = Arc::new(Voice::load(&self.store, model)?);
        if voice.copies_a_voice() {
            voice.set_sample(self.own_voice.lock().unwrap().clone());
        }
        loaded.insert(key, Kept::new(voice.clone()));
        Ok(voice)
    }

    /// The names and special words to spell the way the user does, in everything transcribed
    /// from now on.
    pub fn set_vocabulary(&self, terms: &[String]) {
        let vocabulary = Arc::new(Vocabulary::new(terms));
        *self.vocabulary.lock().unwrap() = vocabulary.clone();
        for transcriber in self.transcribers.lock().unwrap().values() {
            transcriber.model.set_vocabulary(vocabulary.clone());
        }
    }

    /// The sample of the user's own voice (or none), for the voice model that copies a voice.
    pub fn set_own_voice(&self, sample: Option<Audio>) {
        let sample = sample.map(Arc::new);
        *self.own_voice.lock().unwrap() = sample.clone();
        for voice in self.voices.lock().unwrap().values().filter(|v| v.model.copies_a_voice()) {
            voice.model.set_sample(sample.clone());
        }
    }

    pub fn has_own_voice(&self) -> bool {
        self.own_voice.lock().unwrap().is_some()
    }

    /// Forget every loaded model. Memory is returned once nothing else is using them.
    pub fn unload(&self) {
        self.transcribers.lock().unwrap().clear();
        *self.encoder.lock().unwrap() = None;
        self.voices.lock().unwrap().clear();
    }

    /// Forget the models nothing has used for at least `idle`, and say how many that were.
    /// To be called now and then: a model counts as used whenever a call finds it held by
    /// somebody, so the time is measured from the first call after its last user let go.
    /// The next one to need a model loads it again.
    pub fn release_idle(&self, idle: Duration) -> usize {
        let mut released = 0;
        {
            let mut loaded = self.transcribers.lock().unwrap();
            let before = loaded.len();
            loaded.retain(|_, kept| !kept.is_idle(idle));
            released += before - loaded.len();
        }
        {
            let mut loaded = self.encoder.lock().unwrap();
            if loaded.as_mut().is_some_and(|kept| kept.is_idle(idle)) {
                *loaded = None;
                released += 1;
            }
        }
        {
            let mut loaded = self.voices.lock().unwrap();
            let before = loaded.len();
            loaded.retain(|_, kept| !kept.is_idle(idle));
            released += before - loaded.len();
        }
        released
    }

    /// How many models are in memory at the moment.
    pub fn loaded(&self) -> usize {
        self.transcribers.lock().unwrap().len() + usize::from(self.encoder.lock().unwrap().is_some()) + self.voices.lock().unwrap().len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_model_is_idle_only_when_nobody_holds_it_and_time_has_passed() {
        let mut kept = Kept::new(Arc::new(7));
        // Just loaded: not idle for any real length of time.
        assert!(!kept.is_idle(Duration::from_secs(60)));
        assert!(kept.is_idle(Duration::ZERO));

        // Somebody uses it: never idle, however long ago it was loaded.
        let user = kept.take();
        kept.used = Instant::now() - Duration::from_secs(600);
        assert!(!kept.is_idle(Duration::from_secs(60)));
        assert!(!kept.is_idle(Duration::ZERO));

        // Let go: the time starts at the last look that found it in use, not at the load.
        drop(user);
        assert!(!kept.is_idle(Duration::from_secs(60)));
        kept.used = Instant::now() - Duration::from_secs(61);
        assert!(kept.is_idle(Duration::from_secs(60)));
    }
}
