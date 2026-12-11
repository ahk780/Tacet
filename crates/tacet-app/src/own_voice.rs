//! A sample of the user's own voice, for the voice that is modelled on it.
//!
//! The sample is made in one way only: the user reads sentences that Tacet has just chosen,
//! at their own microphone, and Tacet checks that these are the sentences it hears. A file
//! cannot be turned into a sample. That keeps the feature to what it is for, a person's own
//! voice, and makes it a poor tool for copying somebody else's.

use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{bail, Context, Result};
use serde::Serialize;
use serde_json::json;
use tacet_assist::audio::{convert_rate, read_audio, to_speech_rate, write_wav};
use tacet_assist::voice::{is_a_reading_of, prepare_sample, reading_is_over, sentences_to_read, SAMPLE_SECONDS};
use tacet_audio::TapSource;
use tacet_core::SAMPLE_RATE;

use crate::App;

/// The rate the sample is kept at: enough for a voice, and small.
const KEPT_RATE: u32 = 24_000;

/// What is known about the kept sample.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct VoiceSample {
    pub seconds: f64,
    /// When it was recorded, in seconds since 1970.
    pub recorded: u64,
}

impl App {
    pub(crate) fn voice_sample_path(&self) -> PathBuf {
        self.0.options.data_dir.join("voice").join("sample.wav")
    }

    /// Hand the kept sample, if there is one, to the voice models. Done once at the start.
    pub(crate) fn load_voice_sample(&self) {
        let path = self.voice_sample_path();
        if !path.is_file() {
            return;
        }
        match read_audio(&path) {
            Ok(audio) => self.0.speech.set_own_voice(Some(audio)),
            Err(e) => log::warn!("the voice sample could not be read: {e:#}"),
        }
    }

    /// The kept sample of the user's voice, if one was recorded.
    pub fn voice_sample(&self) -> Option<VoiceSample> {
        let path = self.voice_sample_path();
        let recorded = std::fs::metadata(&path).ok()?.modified().ok().and_then(|t| t.duration_since(UNIX_EPOCH).ok()).map_or(0, |d| d.as_secs());
        let reader = hound::WavReader::open(&path).ok()?;
        let spec = reader.spec();
        let seconds = reader.duration() as f64 / spec.sample_rate.max(1) as f64;
        Some(VoiceSample { seconds, recorded })
    }

    /// Throw the sample away.
    pub fn delete_voice_sample(&self) -> Result<()> {
        if self.interpreter_running() && self.settings().interpreter.voice_model.as_deref() == Some("pocket-tts") {
            bail!("Stop the interpreter first: it is speaking with this voice.");
        }
        let path = self.voice_sample_path();
        if path.exists() {
            std::fs::remove_file(&path).with_context(|| format!("Could not delete {}", path.display()))?;
        }
        self.0.speech.set_own_voice(None);
        self.refresh_engine_assets();
        Ok(())
    }

    /// Choose the sentences to read aloud for a new sample. They are remembered for the
    /// recording that follows, and they differ from one time to the next.
    pub fn voice_sample_text(&self) -> Vec<String> {
        let seed = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64);
        let sentences: Vec<String> = sentences_to_read(seed).into_iter().map(String::from).collect();
        *self.0.sample_text.lock().unwrap() = sentences.clone();
        sentences
    }

    /// For tests, which must know beforehand what will be read.
    #[doc(hidden)]
    pub fn set_voice_sample_text(&self, sentences: Vec<String>) {
        *self.0.sample_text.lock().unwrap() = sentences;
    }

    /// Record the microphone while the user reads the sentences of [`App::voice_sample_text`],
    /// check that this is what was read, and keep the recording as the sample of their voice.
    pub fn record_voice_sample(&self) -> u64 {
        self.job("voice_sample", "microphone", move |app, job| {
            let sentences = std::mem::take(&mut *app.0.sample_text.lock().unwrap());
            if sentences.is_empty() {
                bail!("Ask for the sentences to read first.");
            }
            if app.settings().engine.microphone.muted {
                bail!("Your microphone is muted. Unmute it before recording your voice sample.");
            }
            // The reading is checked with the transcription model: say so now if there is none.
            // Force English because the verification sentences are in English even when the user's
            // meeting language is set to something else.
            job.progress("preparing", 0.0);
            let mut opts = app.transcriber_options();
            opts.language = Some("en".to_string());
            let transcriber = app.0.speech.transcriber(&opts)?;
            let longest = SAMPLE_SECONDS;
            let tap = app.0.engine.lock().unwrap().as_ref().map(|engine| engine.open_tap(TapSource::MicrophoneProcessed, longest + 5.0));
            let Some(mut tap) = tap else { bail!("Switch Tacet on first.") };
            let most = (longest * SAMPLE_RATE as f32) as usize;
            let mut recording = Vec::with_capacity(most);
            let began = Instant::now();
            // Until the reader has finished, or the time is up.
            while recording.len() < most && !reading_is_over(&recording, SAMPLE_RATE as u32) {
                if job.cancel.load(Ordering::Relaxed) {
                    bail!("Cancelled.");
                }
                if began.elapsed().as_secs_f32() > longest + 3.0 {
                    bail!("Nothing is coming from the microphone.");
                }
                tap.read(&mut recording);
                job.progress("recording", recording.len() as f64 / most as f64 * 0.9);
                std::thread::sleep(Duration::from_millis(30));
            }
            recording.truncate(most);
            job.progress("checking", 0.92);
            let heard = transcriber.recognise(&to_speech_rate(&recording, SAMPLE_RATE as u32)).text;
            if !is_a_reading_of(&sentences.join(" "), &heard) {
                bail!("That did not sound like the sentences shown. Read them aloud as they are, and try again.");
            }
            let sample = prepare_sample(&recording, SAMPLE_RATE as u32)?;
            let kept = tacet_assist::audio::Audio { samples: convert_rate(&sample.samples, sample.sample_rate, KEPT_RATE), sample_rate: KEPT_RATE };
            let path = app.voice_sample_path();
            std::fs::create_dir_all(path.parent().unwrap())?;
            write_wav(&path, &kept.samples, kept.sample_rate)?;
            let seconds = kept.seconds();
            app.0.speech.set_own_voice(Some(kept));
            app.refresh_engine_assets();
            Ok(json!({ "seconds": seconds, "heard": heard }))
        })
    }
}
