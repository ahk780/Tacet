//! Speech to text.
//!
//! A [`Transcriber`] turns up to about half a minute of speech at a time into text with word
//! timings. Longer audio is cut at pauses first (see [`crate::segment`]).

use std::path::Path;
use std::sync::{Arc, RwLock};

use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};
use sherpa_onnx::{
    OfflineMoonshineModelConfig, OfflineRecognizer, OfflineRecognizerConfig, OfflineTransducerModelConfig,
    OfflineWhisperModelConfig,
};

use crate::audio::SPEECH_RATE;
use crate::models::{need_file, ModelFormat, ModelKind, ModelSpec, ModelStore};
use crate::vocabulary::Vocabulary;

/// How to load a transcriber.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct TranscriberOptions {
    /// Model id; the first installed transcriber when absent.
    pub model: Option<String>,
    /// Spoken language as a two-letter code such as "en"; detected automatically when absent.
    /// Only models that cannot detect the language themselves need it.
    pub language: Option<String>,
    /// Worker threads; 0 picks a sensible number for this machine.
    pub threads: usize,
}

/// One recognised word and when it was said, in seconds from the start of the audio.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Word {
    pub text: String,
    pub start: f64,
    pub end: f64,
}

/// What was recognised in one piece of audio.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Recognition {
    pub text: String,
    /// Empty when the model gives no timings.
    pub words: Vec<Word>,
    /// Detected language, when the model reports one.
    pub language: Option<String>,
    /// 0..1, when the model reports one.
    pub confidence: Option<f32>,
}

/// A loaded speech-to-text model. Cheap to share between threads behind an `Arc`.
pub struct Transcriber {
    recognizer: OfflineRecognizer,
    spec: &'static ModelSpec,
    threads: usize,
    /// Names and special words to spell the way the user does.
    vocabulary: RwLock<Arc<Vocabulary>>,
}

/// A sensible number of threads for speech models: they should be quick, but must leave the
/// real-time audio thread and the rest of the computer alone.
pub fn default_threads() -> usize {
    let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    (cores / 2).clamp(1, 4)
}

impl Transcriber {
    /// Load the model chosen in `options` from the store.
    pub fn load(store: &ModelStore, options: &TranscriberOptions) -> Result<Self> {
        let spec = match &options.model {
            Some(id) => {
                let spec = crate::models::find(id).ok_or_else(|| anyhow!("There is no model called \"{id}\"."))?;
                if spec.kind != ModelKind::Transcriber {
                    return Err(anyhow!("\"{}\" is not a transcription model.", spec.name));
                }
                spec
            }
            None => store
                .pick(ModelKind::Transcriber, None)
                .ok_or_else(|| anyhow!("No transcription model is installed yet."))?,
        };
        let dir = store.installed(spec.id)?;
        Self::load_from(spec, &dir, options)
    }

    fn load_from(spec: &'static ModelSpec, dir: &Path, options: &TranscriberOptions) -> Result<Self> {
        let threads = if options.threads == 0 { default_threads() } else { options.threads };
        let mut config = OfflineRecognizerConfig::default();
        config.model_config.num_threads = threads as i32;
        config.model_config.debug = false;
        match spec.format {
            ModelFormat::NemoTransducer => {
                config.model_config.transducer = OfflineTransducerModelConfig {
                    encoder: Some(need_file(dir, "encoder", |n| n.starts_with("encoder") && n.ends_with(".onnx"))?),
                    decoder: Some(need_file(dir, "decoder", |n| n.starts_with("decoder") && n.ends_with(".onnx"))?),
                    joiner: Some(need_file(dir, "joiner", |n| n.starts_with("joiner") && n.ends_with(".onnx"))?),
                };
                config.model_config.tokens = Some(need_file(dir, "token list", |n| n == "tokens.txt")?);
                config.model_config.model_type = Some("nemo_transducer".into());
            }
            ModelFormat::Whisper => {
                config.model_config.whisper = OfflineWhisperModelConfig {
                    encoder: Some(need_file(dir, "encoder", |n| n.ends_with("-encoder.int8.onnx"))?),
                    decoder: Some(need_file(dir, "decoder", |n| n.ends_with("-decoder.int8.onnx"))?),
                    language: Some(options.language.clone().unwrap_or_default()),
                    task: Some("transcribe".into()),
                    tail_paddings: -1,
                    enable_token_timestamps: false,
                    enable_segment_timestamps: false,
                };
                config.model_config.tokens = Some(need_file(dir, "token list", |n| n.ends_with("-tokens.txt"))?);
            }
            ModelFormat::Moonshine => {
                config.model_config.moonshine = OfflineMoonshineModelConfig {
                    preprocessor: None,
                    encoder: Some(need_file(dir, "encoder", |n| n.starts_with("encoder_model"))?),
                    uncached_decoder: None,
                    cached_decoder: None,
                    merged_decoder: Some(need_file(dir, "decoder", |n| n.starts_with("decoder_model_merged"))?),
                };
                config.model_config.tokens = Some(need_file(dir, "token list", |n| n == "tokens.txt")?);
            }
            other => return Err(anyhow!("\"{}\" ({other:?}) is not a transcription model.", spec.name)),
        }
        let recognizer = OfflineRecognizer::create(&config)
            .ok_or_else(|| anyhow!("The transcription model \"{}\" could not be loaded.", spec.name))?;
        Ok(Self { recognizer, spec, threads, vocabulary: RwLock::default() })
    }

    pub fn spec(&self) -> &'static ModelSpec {
        self.spec
    }

    pub fn threads(&self) -> usize {
        self.threads
    }

    /// The longest piece of audio, in seconds, this model should be given at once.
    pub fn max_seconds(&self) -> f32 {
        match self.spec.format {
            ModelFormat::Whisper => 28.0,
            ModelFormat::Moonshine => 20.0,
            _ => 30.0,
        }
    }

    /// Recognise speech in 16 kHz mono audio.
    ///
    /// The audio should hold one person speaking. These models follow one voice: given two
    /// people one after the other, they quite often leave out most of what one of them said
    /// (measured: in about one piece in six), so callers cut the audio where the speaker
    /// changes first.
    pub fn recognise(&self, samples: &[f32]) -> Recognition {
        // Less than a tenth of a second cannot hold a word, and some models choke on it.
        if samples.len() < SPEECH_RATE as usize / 10 {
            return Recognition::default();
        }
        // Models trained on whole recorded sentences expect a moment of quiet at both ends;
        // audio cut tightly around the speech costs them words there (measured on streams of
        // real speech: about a tenth fewer mistakes with the quiet put back).
        let quiet = match self.spec.format {
            ModelFormat::NemoTransducer => SPEECH_RATE as usize * 3 / 10,
            _ => 0,
        };
        let stream = self.recognizer.create_stream();
        if quiet > 0 {
            let mut padded = Vec::with_capacity(samples.len() + 2 * quiet);
            padded.resize(quiet, 0.0);
            padded.extend_from_slice(samples);
            padded.resize(padded.len() + quiet, 0.0);
            stream.accept_waveform(SPEECH_RATE as i32, &padded);
        } else {
            stream.accept_waveform(SPEECH_RATE as i32, samples);
        }
        self.recognizer.decode(&stream);
        let Some(result) = stream.get_result() else {
            return Recognition::default();
        };
        let seconds = samples.len() as f32 / SPEECH_RATE as f32;
        let lead = quiet as f32 / SPEECH_RATE as f32;
        let text = tidy(&result.text);
        let mut words = match &result.timestamps {
            Some(starts) if starts.len() == result.tokens.len() && !starts.is_empty() => {
                words_from_tokens(&result.tokens, starts, result.durations.as_deref(), seconds + 2.0 * lead)
            }
            _ => Vec::new(),
        };
        if quiet > 0 {
            // Back to times in the audio as it was given.
            for word in words.iter_mut() {
                word.start = (word.start - lead as f64).clamp(0.0, seconds as f64);
                word.end = (word.end - lead as f64).clamp(word.start, seconds as f64);
            }
        }
        let language = {
            let l = result.lang.trim().trim_start_matches("<|").trim_end_matches("|>").to_lowercase();
            (!l.is_empty()).then_some(l)
        };
        let confidence = (!result.ys_log_probs.is_empty()).then(|| {
            let mean = result.ys_log_probs.iter().sum::<f32>() / result.ys_log_probs.len() as f32;
            mean.exp().clamp(0.0, 1.0)
        });
        let mut recognition = Recognition { text, words, language, confidence };
        self.vocabulary.read().unwrap().apply(&mut recognition);
        recognition
    }

    /// The names and special words to spell the way the user does, from now on.
    pub fn set_vocabulary(&self, vocabulary: Arc<Vocabulary>) {
        *self.vocabulary.write().unwrap() = vocabulary;
    }
}

/// Collapse runs of white space and trim.
pub fn tidy(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for piece in text.split_whitespace() {
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(piece);
    }
    out
}

fn is_wide(c: char) -> bool {
    // Scripts written without spaces between words: each token is treated as a word.
    matches!(c as u32,
        0x2E80..=0x9FFF | 0xAC00..=0xD7AF | 0xF900..=0xFAFF | 0x0E00..=0x0E7F | 0x20000..=0x2FFFF)
}

/// Group sub-word tokens into words with start and end times.
fn words_from_tokens(tokens: &[String], starts: &[f32], durations: Option<&[f32]>, total: f32) -> Vec<Word> {
    struct Building {
        text: String,
        start: f32,
        last_start: f32,
        last_duration: Option<f32>,
    }
    let mut words: Vec<Word> = Vec::new();
    let mut current: Option<Building> = None;
    let mut previous_wide = false;

    let close = |b: Building, next_start: Option<f32>, words: &mut Vec<Word>| {
        let text = b.text.trim().to_string();
        if text.is_empty() {
            return;
        }
        let natural_end = match b.last_duration {
            Some(d) if d > 0.0 => b.last_start + d,
            _ => b.last_start + 0.25,
        };
        let limit = next_start.unwrap_or(total).max(b.start);
        let end = natural_end.min(limit).max(b.start).min(total.max(b.start));
        words.push(Word { text, start: b.start as f64, end: end as f64 });
    };

    for (i, token) in tokens.iter().enumerate() {
        let start = starts[i].max(0.0);
        let duration = durations.and_then(|d| d.get(i).copied());
        let starts_word = token.starts_with(' ') || token.starts_with('\u{2581}');
        let piece = token.trim_start_matches([' ', '\u{2581}']);
        let wide = piece.chars().next().map(is_wide).unwrap_or(false);
        let new_word = current.is_none() || starts_word || wide || (previous_wide && !piece.is_empty());
        // Punctuation never starts a word of its own; it belongs to the word before it.
        let only_punctuation = !piece.is_empty() && piece.chars().all(|c| c.is_ascii_punctuation());
        if new_word && !(only_punctuation && current.is_some()) {
            if let Some(b) = current.take() {
                close(b, Some(start), &mut words);
            }
            current = Some(Building { text: piece.to_string(), start, last_start: start, last_duration: duration });
        } else if let Some(b) = current.as_mut() {
            b.text.push_str(piece);
            if !only_punctuation {
                b.last_start = start;
                b.last_duration = duration;
            }
        }
        previous_wide = piece.chars().last().map(is_wide).unwrap_or(false);
    }
    if let Some(b) = current.take() {
        close(b, None, &mut words);
    }
    words
}

#[cfg(test)]
mod tests {
    use super::*;

    fn toks(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn tokens_become_words_with_times() {
        let tokens = toks(&[" Mis", "ter", " Qu", "il", "ter", ",", " hello", "."]);
        let starts = [0.10, 0.20, 0.50, 0.60, 0.70, 0.80, 1.00, 1.30];
        let words = words_from_tokens(&tokens, &starts, None, 2.0);
        let texts: Vec<&str> = words.iter().map(|w| w.text.as_str()).collect();
        assert_eq!(texts, ["Mister", "Quilter,", "hello."]);
        assert!((words[0].start - 0.10).abs() < 1e-6);
        assert!(words[0].end <= 0.50 + 1e-6 && words[0].end > words[0].start);
        assert!((words[1].start - 0.50).abs() < 1e-6);
        assert!(words[2].end <= 2.0);
        for w in &words {
            assert!(w.end >= w.start);
        }
    }

    #[test]
    fn sentencepiece_markers_and_durations_are_understood() {
        let tokens = toks(&["\u{2581}good", "\u{2581}mor", "ning"]);
        let starts = [0.0, 0.4, 0.6];
        let durations = [0.3, 0.2, 0.16];
        let words = words_from_tokens(&tokens, &starts, Some(&durations), 1.0);
        assert_eq!(words.len(), 2);
        assert_eq!(words[1].text, "morning");
        assert!((words[0].end - 0.3).abs() < 1e-6);
        assert!((words[1].end - 0.76).abs() < 1e-6);
    }

    #[test]
    fn scripts_without_spaces_get_a_word_per_token() {
        let tokens = toks(&["你", "好", "世界"]);
        let starts = [0.0, 0.2, 0.4];
        let words = words_from_tokens(&tokens, &starts, None, 1.0);
        assert_eq!(words.len(), 3);
    }

    #[test]
    fn tidy_collapses_white_space() {
        assert_eq!(tidy("  a  b \n c "), "a b c");
    }
}
