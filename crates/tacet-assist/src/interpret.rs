//! Speaking for the user: what they say is put into words, translated, and spoken in the
//! other language by a synthetic voice, sentence by sentence, as a human interpreter working
//! consecutively would. Without the translation it is a "second voice": the user's own words
//! spoken again clearly, for those who want their accent or a poor microphone out of the way.
//!
//! This module turns finished lines of text into speech; the application feeds it from the
//! live transcript and plays what it returns into the virtual microphone. The delay is the
//! length of the sentence plus the time to translate and to synthesise it: seconds, not the
//! fraction of a second of a voice changer that works on the sound itself.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Sender};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Instant;

use anyhow::{anyhow, bail, Result};
use serde::{Deserialize, Serialize};

use crate::audio::convert_rate;
use crate::llm::Llm;
use crate::models::{self, ModelKind};
use crate::speech::Speech;
use crate::translate::{language_name, translate_one};
use crate::voice::{base_language, SpeakOptions, Voice};

/// The rate of the audio handed out, which is the audio engine's.
pub const OUTPUT_RATE: u32 = 48_000;

/// How the interpreter works.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct InterpreterOptions {
    /// The language to speak, as a code such as "es".
    pub to: String,
    /// The language the user speaks, when known.
    pub from: Option<String>,
    /// Translate. Off: the user's own words are spoken again in the synthetic voice.
    pub translate: bool,
    /// The voice model to use; chosen by language when absent.
    pub voice_model: Option<String>,
    /// Which of the model's voices.
    pub voice: Option<usize>,
    /// 1.0 is the voice's natural pace.
    pub speed: f32,
}

impl Default for InterpreterOptions {
    fn default() -> Self {
        Self { to: "en".to_string(), from: None, translate: true, voice_model: None, voice: None, speed: 1.0 }
    }
}

/// What the interpreter did with a line.
#[derive(Clone, Debug, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum InterpreterEvent {
    Spoken {
        id: u64,
        original: String,
        /// What was said in the other language.
        spoken: String,
        /// Length of the speech, in seconds.
        seconds: f64,
        /// How long translating and synthesising took, in seconds.
        took: f64,
    },
    Failed {
        id: u64,
        message: String,
    },
}

/// Find a voice model that speaks a language: the one asked for, or the quickest installed.
pub fn voice_for(speech: &Speech, language: &str, wanted: Option<&str>) -> Result<Arc<Voice>> {
    if let Some(id) = wanted.map(str::trim).filter(|id| !id.is_empty()) {
        let voice = speech.voice(Some(id))?;
        if !voice.speaks(language) {
            bail!("The voice \"{}\" does not speak {}.", voice.spec().name, language_name(language));
        }
        return Ok(voice);
    }
    // The multilingual model first: it is several times quicker.
    let mut candidates: Vec<&str> = vec!["supertonic"];
    // A model that copies the user's voice is used only when asked for by name.
    candidates.extend(
        models::of_kind(ModelKind::Voice).filter(|m| m.id != "supertonic" && m.format != models::ModelFormat::Pocket).map(|m| m.id),
    );
    let mut installed_any = false;
    for id in candidates {
        let Some(spec) = models::find(id) else { continue };
        if !speech.store().is_installed(spec) {
            continue;
        }
        installed_any = true;
        let voice = speech.voice(Some(id))?;
        if voice.speaks(language) {
            return Ok(voice);
        }
    }
    if installed_any {
        Err(anyhow!("None of the installed voices speaks {}.", language_name(language)))
    } else {
        Err(anyhow!("No voice is installed yet."))
    }
}

/// Speaks lines for the user, off to the side so that nothing waits for it.
pub struct Interpreter {
    sender: Option<Sender<(u64, String)>>,
    waiting: Arc<AtomicUsize>,
    stop: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
}

impl Interpreter {
    /// `on_audio` is handed the speech, mono at [`OUTPUT_RATE`]; `on_event` what was said.
    /// A language model is needed only for translating.
    pub fn start(
        speech: &Speech,
        llm: Option<Llm>,
        options: InterpreterOptions,
        mut on_audio: impl FnMut(&[f32]) + Send + 'static,
        mut on_event: impl FnMut(InterpreterEvent) + Send + 'static,
    ) -> Result<Self> {
        let language = base_language(&options.to).to_string();
        if language.is_empty() {
            bail!("Choose the language to speak.");
        }
        if options.translate && llm.is_none() {
            bail!("Translating needs a language model.");
        }
        let voice = voice_for(speech, &language, options.voice_model.as_deref())?;
        if voice.copies_a_voice() && !voice.has_sample() {
            bail!(crate::voice::NO_SAMPLE);
        }
        let voice_id = voice
            .voice_for(&language, options.voice)
            .ok_or_else(|| anyhow!("The voice \"{}\" does not speak {}.", voice.spec().name, language_name(&language)))?;
        let speed = if options.speed.is_finite() { options.speed.clamp(0.6, 1.6) } else { 1.0 };

        let (sender, receiver) = mpsc::channel::<(u64, String)>();
        let waiting = Arc::new(AtomicUsize::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let (count, halt) = (waiting.clone(), stop.clone());
        let worker = std::thread::Builder::new().name("tacet-interpret".into()).spawn(move || {
            let mut before = String::new();
            while let Ok((id, text)) = receiver.recv() {
                if halt.load(Ordering::Relaxed) {
                    break;
                }
                let began = Instant::now();
                let outcome = (|| -> Result<(String, Vec<f32>)> {
                    let words = if options.translate {
                        let llm = llm.as_ref().expect("checked at the start");
                        let context = (!before.is_empty()).then_some(before.as_str());
                        translate_one(llm, &text, options.from.as_deref(), &language, context, &halt)?
                    } else {
                        text.clone()
                    };
                    if words.trim().is_empty() {
                        bail!("There was nothing to say.");
                    }
                    let audio = voice.speak(&words, &SpeakOptions { voice: voice_id, speed, language: Some(language.clone()) })?;
                    Ok((words, convert_rate(&audio.samples, audio.sample_rate, OUTPUT_RATE)))
                })();
                count.fetch_sub(1.min(count.load(Ordering::Relaxed)), Ordering::Relaxed);
                if halt.load(Ordering::Relaxed) {
                    break;
                }
                match outcome {
                    Ok((spoken, samples)) => {
                        on_audio(&samples);
                        on_event(InterpreterEvent::Spoken {
                            id,
                            original: text.clone(),
                            spoken,
                            seconds: samples.len() as f64 / OUTPUT_RATE as f64,
                            took: began.elapsed().as_secs_f64(),
                        });
                    }
                    Err(e) => on_event(InterpreterEvent::Failed { id, message: format!("{e:#}") }),
                }
                before = text;
            }
        })?;
        Ok(Self { sender: Some(sender), waiting, stop, worker: Some(worker) })
    }

    /// Hand over a finished line of what the user said. Never waits.
    pub fn say(&self, id: u64, text: &str) {
        if !text.chars().any(|c| c.is_alphanumeric()) {
            return;
        }
        if let Some(sender) = &self.sender {
            self.waiting.fetch_add(1, Ordering::Relaxed);
            if sender.send((id, text.trim().to_string())).is_err() {
                self.waiting.fetch_sub(1, Ordering::Relaxed);
            }
        }
    }

    /// Lines handed over and not yet spoken.
    pub fn waiting(&self) -> usize {
        self.waiting.load(Ordering::Relaxed)
    }

    /// Say what was handed over, then stop.
    pub fn finish(mut self) {
        self.sender = None;
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

impl Drop for Interpreter {
    fn drop(&mut self) {
        // Dropped without `finish`: what is waiting is not said.
        if let Some(worker) = self.worker.take() {
            self.stop.store(true, Ordering::Relaxed);
            self.sender = None;
            let _ = worker.join();
        }
    }
}
