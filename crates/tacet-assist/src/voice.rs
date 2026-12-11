//! Text to speech, for spoken translation.

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

use anyhow::{anyhow, bail, Result};
use serde::{Deserialize, Serialize};
use sherpa_onnx::{
    GenerationConfig, OfflineTts, OfflineTtsConfig, OfflineTtsKokoroModelConfig, OfflineTtsModelConfig,
    OfflineTtsPocketModelConfig, OfflineTtsSupertonicModelConfig,
};

use crate::audio::Audio;
use crate::pronounce::{spell_numbers, Pronouncer};
use crate::models::{find_file, need_file, ModelFormat, ModelKind, ModelSpec, ModelStore};
use crate::transcribe::default_threads;

/// One voice of a voice model.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VoiceInfo {
    /// Number of the voice inside its model.
    pub id: usize,
    /// Name shown to people, such as "Bella".
    pub name: String,
    /// What kind of voice it is, such as "American, female".
    pub description: String,
    /// Language codes it can speak ("en", "zh", …).
    pub languages: Vec<String>,
}

/// How something should be said.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct SpeakOptions {
    /// Which voice of the model.
    pub voice: usize,
    /// 1.0 is the voice's natural pace.
    pub speed: f32,
    /// Language of the text as a two-letter code; needed by models that speak many languages.
    pub language: Option<String>,
}

impl Default for SpeakOptions {
    fn default() -> Self {
        Self { voice: 0, speed: 1.0, language: None }
    }
}

/// A loaded voice model.
pub struct Voice {
    tts: OfflineTts,
    spec: &'static ModelSpec,
    voices: Vec<VoiceInfo>,
    /// For a model that copies a voice: the sample of the voice to copy.
    sample: Mutex<Option<Arc<Audio>>>,
    /// For a model that says English from a list of pronunciations: the list, and rules for
    /// the words that are not on it.
    pronouncer: Option<Pronouncer>,
}

/// How many refinement steps the voice-copying model takes for each piece of speech. Its
/// makers use two; more made the result no more like the speaker in our own survey.
const COPY_STEPS: i32 = 2;

/// What is said when the voice-copying model is asked to speak without a sample.
pub const NO_SAMPLE: &str = "Record a sample of your voice first.";

/// The languages Supertonic 3 speaks.
pub const SUPERTONIC_LANGUAGES: &[&str] = &[
    "en", "ko", "ja", "ar", "bg", "cs", "da", "de", "el", "es", "et", "fi", "fr", "hi", "hr", "hu", "id", "it",
    "lt", "lv", "nl", "pl", "pt", "ro", "ru", "sk", "sl", "sv", "tr", "uk", "vi",
];

/// Kokoro's voices in the order the model numbers them. The first letter of the code is the
/// accent (a American, b British, z Chinese, and others this build cannot pronounce), the
/// second the gender.
const KOKORO_VOICES: &[&str] = &[
    "af_alloy", "af_aoede", "af_bella", "af_heart", "af_jessica", "af_kore", "af_nicole", "af_nova", "af_river",
    "af_sarah", "af_sky", "am_adam", "am_echo", "am_eric", "am_fenrir", "am_liam", "am_michael", "am_onyx",
    "am_puck", "am_santa", "bf_alice", "bf_emma", "bf_isabella", "bf_lily", "bm_daniel", "bm_fable", "bm_george",
    "bm_lewis", "ef_dora", "em_alex", "ff_siwis", "hf_alpha", "hf_beta", "hm_omega", "hm_psi", "if_sara",
    "im_nicola", "jf_alpha", "jf_gongitsune", "jf_nezumi", "jf_tebukuro", "jm_kumo", "pf_dora", "pm_alex",
    "pm_santa", "zf_xiaobei", "zf_xiaoni", "zf_xiaoxiao", "zf_xiaoyi", "zm_yunjian", "zm_yunxi", "zm_yunxia",
    "zm_yunyang",
];

fn capitalised(word: &str) -> String {
    let mut chars = word.chars();
    match chars.next() {
        Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
        None => String::new(),
    }
}

fn kokoro_voices(count: usize) -> Vec<VoiceInfo> {
    let mut out = Vec::new();
    for (id, code) in KOKORO_VOICES.iter().enumerate().take(count) {
        let (prefix, name) = code.split_once('_').unwrap_or(("", code));
        let mut letters = prefix.chars();
        let (accent, languages) = match letters.next() {
            Some('a') => ("American", vec!["en".to_string()]),
            Some('b') => ("British", vec!["en".to_string()]),
            Some('z') => ("Chinese", vec!["zh".to_string(), "en".to_string()]),
            // Voices of languages whose pronunciation rules are not available here.
            _ => continue,
        };
        let gender = match letters.next() {
            Some('f') => "female",
            Some('m') => "male",
            _ => "",
        };
        out.push(VoiceInfo {
            id,
            name: capitalised(name),
            description: format!("{accent}, {gender}"),
            languages,
        });
    }
    out
}

fn supertonic_voices(count: usize) -> Vec<VoiceInfo> {
    let languages: Vec<String> = SUPERTONIC_LANGUAGES.iter().map(|l| l.to_string()).collect();
    (0..count)
        .map(|id| {
            // The model's styles come in two halves: female voices first, then male ones
            // (checked by measuring the pitch of each; see tests/speech.rs).
            let half = count.div_ceil(2).max(1);
            let (gender, number) = if id < half { ("female", id + 1) } else { ("male", id - half + 1) };
            VoiceInfo {
                id,
                name: format!("{} {number}", if gender == "male" { "M" } else { "F" }),
                description: gender.to_string(),
                languages: languages.clone(),
            }
        })
        .collect()
}

impl Voice {
    /// Load a voice model: the one named, or the first one installed.
    pub fn load(store: &ModelStore, model: Option<&str>) -> Result<Self> {
        let spec = match model.filter(|m| !m.is_empty()) {
            Some(id) => {
                let spec = crate::models::find(id).ok_or_else(|| anyhow!("There is no model called \"{id}\"."))?;
                if spec.kind != ModelKind::Voice {
                    bail!("\"{}\" is not a voice model.", spec.name);
                }
                spec
            }
            None => store.pick(ModelKind::Voice, None).ok_or_else(|| anyhow!("No voice model is installed yet."))?,
        };
        let dir = store.installed(spec.id)?;
        Self::load_from(spec, &dir)
    }

    fn load_from(spec: &'static ModelSpec, dir: &Path) -> Result<Self> {
        let mut model = OfflineTtsModelConfig { num_threads: default_threads() as i32, debug: false, ..Default::default() };
        let mut config = OfflineTtsConfig::default();
        match spec.format {
            ModelFormat::Kokoro => {
                let mut lexicons = vec![need_file(dir, "pronunciation list", |n| n == "lexicon-us-en.txt")?];
                if let Some(gb) = find_file(dir, |n| n == "lexicon-gb-en.txt") {
                    lexicons.push(gb.to_string_lossy().into_owned());
                }
                if let Some(zh) = find_file(dir, |n| n == "lexicon-zh.txt") {
                    lexicons.push(zh.to_string_lossy().into_owned());
                }
                model.kokoro = OfflineTtsKokoroModelConfig {
                    model: Some(need_file(dir, "model file", |n| n.starts_with("model") && n.ends_with(".onnx"))?),
                    voices: Some(need_file(dir, "voices file", |n| n == "voices.bin")?),
                    tokens: Some(need_file(dir, "token list", |n| n == "tokens.txt")?),
                    lexicon: Some(lexicons.join(",")),
                    length_scale: 1.0,
                    ..Default::default()
                };
                // Rules that spell out Chinese dates, numbers and phone numbers.
                let rules: Vec<String> = ["date-zh.fst", "number-zh.fst", "phone-zh.fst"]
                    .iter()
                    .filter_map(|name| find_file(dir, |n| n == *name))
                    .map(|p| p.to_string_lossy().into_owned())
                    .collect();
                if !rules.is_empty() {
                    config.rule_fsts = Some(rules.join(","));
                }
            }
            ModelFormat::Supertonic => {
                model.supertonic = OfflineTtsSupertonicModelConfig {
                    duration_predictor: Some(need_file(dir, "duration model", |n| n.starts_with("duration_predictor"))?),
                    text_encoder: Some(need_file(dir, "text model", |n| n.starts_with("text_encoder"))?),
                    vector_estimator: Some(need_file(dir, "voice model", |n| n.starts_with("vector_estimator"))?),
                    vocoder: Some(need_file(dir, "vocoder", |n| n.starts_with("vocoder"))?),
                    tts_json: Some(need_file(dir, "settings file", |n| n == "tts.json")?),
                    unicode_indexer: Some(need_file(dir, "character table", |n| n == "unicode_indexer.bin")?),
                    voice_style: Some(need_file(dir, "voices file", |n| n == "voice.bin")?),
                };
            }
            ModelFormat::Pocket => {
                model.pocket = OfflineTtsPocketModelConfig {
                    lm_flow: Some(need_file(dir, "flow model", |n| n.starts_with("lm_flow"))?),
                    lm_main: Some(need_file(dir, "main model", |n| n.starts_with("lm_main"))?),
                    encoder: Some(need_file(dir, "voice encoder", |n| n.starts_with("encoder") && n.ends_with(".onnx"))?),
                    decoder: Some(need_file(dir, "decoder", |n| n.starts_with("decoder") && n.ends_with(".onnx"))?),
                    text_conditioner: Some(need_file(dir, "text model", |n| n.starts_with("text_conditioner"))?),
                    vocab_json: Some(need_file(dir, "word list", |n| n == "vocab.json")?),
                    token_scores_json: Some(need_file(dir, "word scores", |n| n == "token_scores.json")?),
                    voice_embedding_cache_capacity: 4,
                };
            }
            other => bail!("\"{}\" ({other:?}) is not a voice model.", spec.name),
        }
        config.model = model;
        config.max_num_sentences = 1;
        let tts =
            OfflineTts::create(&config).ok_or_else(|| anyhow!("The voice model \"{}\" could not be loaded.", spec.name))?;
        let count = tts.num_speakers().max(1) as usize;
        let voices = match spec.format {
            ModelFormat::Kokoro => kokoro_voices(count),
            ModelFormat::Pocket => vec![VoiceInfo {
                id: 0,
                name: "A voice modelled on yours".to_string(),
                description: "Made from the sample you recorded; like you, not identical".to_string(),
                languages: vec!["en".to_string()],
            }],
            _ => supertonic_voices(count),
        };
        let pronouncer = match spec.format {
            ModelFormat::Kokoro => find_file(dir, |n| n == "lexicon-us-en.txt").and_then(|list| match Pronouncer::load(&list) {
                Ok(pronouncer) => Some(pronouncer),
                Err(e) => {
                    log::warn!("{e:#}");
                    None
                }
            }),
            _ => None,
        };
        Ok(Self { tts, spec, voices, sample: Mutex::new(None), pronouncer })
    }

    /// Whether this model speaks in a copy of a voice, and so needs a sample of it.
    pub fn copies_a_voice(&self) -> bool {
        self.spec.format == ModelFormat::Pocket
    }

    /// The sample of the voice to copy (for a model that copies a voice).
    pub fn set_sample(&self, sample: Option<Arc<Audio>>) {
        *self.sample.lock().unwrap() = sample;
    }

    pub fn has_sample(&self) -> bool {
        self.sample.lock().unwrap().is_some()
    }

    pub fn spec(&self) -> &'static ModelSpec {
        self.spec
    }

    /// The voices this model offers.
    pub fn voices(&self) -> &[VoiceInfo] {
        &self.voices
    }

    /// Whether this model can speak a language (a two-letter code; a region such as "en-GB" is
    /// ignored).
    pub fn speaks(&self, language: &str) -> bool {
        let wanted = base_language(language);
        self.voices.iter().any(|v| v.languages.iter().any(|l| *l == wanted))
    }

    /// The first voice that speaks a language, preferring `wanted` if it does.
    pub fn voice_for(&self, language: &str, wanted: Option<usize>) -> Option<usize> {
        let language = base_language(language);
        let speaks = |v: &&VoiceInfo| v.languages.iter().any(|l| *l == language);
        if let Some(v) = self.voices.iter().filter(speaks).find(|v| Some(v.id) == wanted) {
            return Some(v.id);
        }
        self.voices.iter().find(speaks).map(|v| v.id)
    }

    /// Say `text`. Returns mono audio at the model's own sample rate.
    pub fn speak(&self, text: &str, options: &SpeakOptions) -> Result<Audio> {
        // Numbers as they are said: the models read long ones in digits badly.
        let text = spell_numbers(text.trim(), &base_language(options.language.as_deref().unwrap_or("en")));
        let text = text.as_str();
        if text.is_empty() {
            return Ok(Audio { samples: Vec::new(), sample_rate: self.tts.sample_rate().max(1) as u32 });
        }
        if !self.voices.iter().any(|v| v.id == options.voice) {
            bail!("{} has no voice number {}.", self.spec.name, options.voice);
        }
        let mut generation = GenerationConfig {
            sid: options.voice as i32,
            speed: options.speed.clamp(0.5, 2.0),
            ..Default::default()
        };
        if self.spec.format == ModelFormat::Supertonic {
            let language = base_language(options.language.as_deref().unwrap_or("en"));
            if !SUPERTONIC_LANGUAGES.contains(&language.as_str()) {
                bail!("{} cannot speak the language \"{language}\".", self.spec.name);
            }
            let mut extra = HashMap::new();
            extra.insert("lang".to_string(), serde_json::json!(language));
            generation.extra = Some(extra);
            generation.num_steps = 8;
        }
        if self.copies_a_voice() {
            let sample = self.sample.lock().unwrap().clone().ok_or_else(|| anyhow!(NO_SAMPLE))?;
            generation.sid = 0;
            generation.speed = 1.0;
            generation.reference_audio = Some(sample.samples.clone());
            generation.reference_sample_rate = sample.sample_rate as i32;
            generation.num_steps = COPY_STEPS;
        }
        // English with names or numbers the model's list does not hold: as sounds, so that
        // nothing is left out.
        if let Some(pronouncer) = &self.pronouncer {
            if base_language(options.language.as_deref().unwrap_or("en")) == "en" {
                generation.phoneme_codepoints = pronouncer.sounds(text);
            }
        }
        let audio = self
            .tts
            .generate_with_config(text, &generation, None::<fn(&[f32], f32) -> bool>)
            .ok_or_else(|| anyhow!("{} could not say that.", self.spec.name))?;
        Ok(Audio { samples: audio.samples().to_vec(), sample_rate: audio.sample_rate().max(1) as u32 })
    }
}

// ---------------------------------------------------------------------------------------
// A sample of the user's own voice
// ---------------------------------------------------------------------------------------

/// Sentences a person reads aloud to give a sample of their voice. A few are picked afresh
/// each time and the reading is checked against them, so that the sample is somebody speaking
/// now, at this microphone, and not a recording of someone else found somewhere.
pub const SAMPLE_SENTENCES: &[&str] = &[
    "The morning train leaves the old station at a quarter past seven.",
    "She bought fresh bread, yellow cheese and a jar of dark honey.",
    "A quiet river runs through the valley below the mountain village.",
    "Please bring the blue folder with you to the meeting on Thursday.",
    "Our neighbours painted their garden fence green last weekend.",
    "The children watched the white ship sail slowly out of the harbour.",
    "He usually drinks strong coffee before he reads the daily paper.",
    "Winter evenings are long, and the kitchen is the warmest room.",
    "They finished the project three weeks earlier than anyone expected.",
    "A large orange cat was sleeping on the bench near the window.",
    "Remember to water the young trees when the weather is dry.",
    "The museum opens at ten and closes shortly after five in summer.",
];

/// How many of the sentences are read for one sample, and how long the reading may take at
/// most. (Recording ends sooner, when the reader falls silent: see [`reading_is_over`].)
pub const SENTENCES_PER_SAMPLE: usize = 3;
pub const SAMPLE_SECONDS: f32 = 30.0;
/// The least speech a sample must hold after the silence around it is cut away.
const MIN_SAMPLE_SECONDS: f32 = 5.0;
/// How long the reader must have been silent for the reading to count as finished.
const SILENCE_AT_THE_END: f32 = 2.5;
/// Loudness is looked at in pieces of a fiftieth of a second.
const PIECES_PER_SECOND: usize = 50;

/// The power of each fiftieth of a second, and the power above which a piece counts as speech:
/// within 35 dB of the loudest moment, and not below -55 dBFS.
fn loudness(samples: &[f32], sample_rate: u32) -> (Vec<f32>, f32) {
    let piece = (sample_rate as usize / PIECES_PER_SECOND).max(1);
    let powers: Vec<f32> = samples.chunks(piece).map(|f| f.iter().map(|v| v * v).sum::<f32>() / f.len() as f32).collect();
    let loudest = powers.iter().copied().fold(0.0f32, f32::max);
    (powers, (loudest * 10f32.powf(-3.5)).max(10f32.powf(-5.5)))
}

/// Whether someone reading for a sample has finished: enough was said, and nothing since.
pub fn reading_is_over(samples: &[f32], sample_rate: u32) -> bool {
    let (powers, threshold) = loudness(samples, sample_rate);
    let spoken = powers.iter().filter(|p| **p > threshold).count() as f32 / PIECES_PER_SECOND as f32;
    let quiet = powers.iter().rev().take_while(|p| **p <= threshold).count() as f32 / PIECES_PER_SECOND as f32;
    spoken >= MIN_SAMPLE_SECONDS && quiet >= SILENCE_AT_THE_END
}

/// Pick the sentences for one sample. `seed` should differ from one time to the next.
pub fn sentences_to_read(seed: u64) -> Vec<&'static str> {
    // A small mixing step (splitmix64) is plenty: the point is variety, not secrecy.
    let mut state = seed;
    let mut next = move || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let mut left: Vec<&'static str> = SAMPLE_SENTENCES.to_vec();
    let mut picked = Vec::new();
    while picked.len() < SENTENCES_PER_SAMPLE && !left.is_empty() {
        picked.push(left.remove((next() % left.len() as u64) as usize));
    }
    picked
}

fn plain_words(text: &str) -> Vec<String> {
    text.split(|c: char| !(c.is_alphanumeric() || c == '\''))
        .map(|w| w.trim_matches('\'').to_lowercase())
        .filter(|w| !w.is_empty())
        .collect()
}

/// Whether `heard` (what a transcription model made of a recording) is a reading of
/// `expected`: at least seven in ten of its words, in their order.
pub fn is_a_reading_of(expected: &str, heard: &str) -> bool {
    let (want, got) = (plain_words(expected), plain_words(heard));
    if want.is_empty() {
        return false;
    }
    // Longest common run of words in order.
    let mut row = vec![0usize; got.len() + 1];
    for w in &want {
        let mut diagonal = 0;
        for (j, g) in got.iter().enumerate() {
            let above = row[j + 1];
            row[j + 1] = if w == g { diagonal + 1 } else { row[j + 1].max(row[j]) };
            diagonal = above;
        }
    }
    row[got.len()] as f32 >= 0.7 * want.len() as f32
}

/// Turn a recording of someone reading into a sample: the silence before and after is cut
/// away and the level evened out. Fails when too little speech is left.
pub fn prepare_sample(samples: &[f32], sample_rate: u32) -> Result<Audio> {
    let frame = (sample_rate as usize / PIECES_PER_SECOND).max(1);
    let (powers, threshold) = loudness(samples, sample_rate);
    let first = powers.iter().position(|p| *p > threshold);
    let last = powers.iter().rposition(|p| *p > threshold);
    let (Some(first), Some(last)) = (first, last) else { bail!("Nothing was heard. Is the microphone on?") };
    // Keep a fifth of a second of room on both sides.
    let from = first.saturating_sub(10) * frame;
    let to = ((last + 11) * frame).min(samples.len());
    let mut kept = samples[from..to].to_vec();
    let spoken = powers[first..=last].iter().filter(|p| **p > threshold).count() as f32 / PIECES_PER_SECOND as f32;
    if spoken < MIN_SAMPLE_SECONDS {
        bail!("Too little was said: {spoken:.0} seconds of speech, where at least {MIN_SAMPLE_SECONDS:.0} are needed. Read all the sentences.");
    }
    let peak = kept.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    if peak > 1e-4 {
        let gain = 0.7 / peak;
        kept.iter_mut().for_each(|v| *v *= gain);
    }
    Ok(Audio { samples: kept, sample_rate })
}

/// "en-GB" and "EN" both become "en".
pub fn base_language(code: &str) -> String {
    code.split(['-', '_']).next().unwrap_or(code).trim().to_lowercase()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kokoro_offers_only_the_voices_it_can_pronounce() {
        let voices = kokoro_voices(53);
        assert_eq!(voices.len(), 28 + 8);
        assert_eq!(voices[0].name, "Alloy");
        assert_eq!(voices[0].description, "American, female");
        let george = voices.iter().find(|v| v.name == "George").unwrap();
        assert_eq!((george.id, george.description.as_str()), (26, "British, male"));
        assert!(voices.iter().all(|v| v.id < 28 || v.id >= 45));
        // A model with fewer voices than the table lists never offers one it does not have.
        assert!(kokoro_voices(11).iter().all(|v| v.id < 11));
    }

    #[test]
    fn the_sentences_to_read_change_and_a_reading_is_recognised() {
        let first = sentences_to_read(1);
        assert_eq!(first.len(), SENTENCES_PER_SAMPLE);
        assert!(first.iter().all(|s| SAMPLE_SENTENCES.contains(s)));
        let mut distinct = first.clone();
        distinct.dedup();
        assert_eq!(distinct.len(), SENTENCES_PER_SAMPLE, "no sentence twice");
        let different = (2..40).filter(|seed| sentences_to_read(*seed) != first).count();
        assert!(different >= 35, "the choice varies: {different} of 38 differ");

        let text = first.join(" ");
        assert!(is_a_reading_of(&text, &text.to_lowercase().replace(['.', ','], "")));
        // A slip or two is still a reading; other speech is not, nor is a third of it.
        let slipped = text.replacen(first[0].split(' ').nth(1).unwrap(), "um", 1);
        assert!(is_a_reading_of(&text, &slipped));
        assert!(!is_a_reading_of(&text, "Good morning. I am happy to be here. I can send the updated numbers by Friday."));
        assert!(!is_a_reading_of(&text, first[0]));
        assert!(!is_a_reading_of(&text, ""));
    }

    #[test]
    fn a_sample_is_cut_to_the_speech_in_it() {
        let rate = 16_000usize;
        let tone = |seconds: f32, level: f32| (0..(seconds * rate as f32) as usize).map(move |i| level * (i as f32 * 0.05).sin());
        let mut recording: Vec<f32> = vec![0.0; 2 * rate];
        recording.extend(tone(7.0, 0.1));
        recording.extend(vec![0.0; 3 * rate]);
        let sample = prepare_sample(&recording, rate as u32).unwrap();
        assert!((sample.seconds() - 7.4).abs() < 0.1, "{}", sample.seconds());
        let peak = sample.samples.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        assert!((peak - 0.7).abs() < 0.01);

        // The reading is over once the reader has been silent for a while, not before.
        assert!(reading_is_over(&recording, rate as u32));
        assert!(!reading_is_over(&recording[..10 * rate], rate as u32), "one second of silence is a pause");
        assert!(!reading_is_over(&recording[..2 * rate], rate as u32), "nothing was said yet");
        let mut pausing: Vec<f32> = tone(3.0, 0.1).collect();
        pausing.extend(vec![0.0; 4 * rate]);
        assert!(!reading_is_over(&pausing, rate as u32), "too little was said for that to be the end");

        let mut short: Vec<f32> = vec![0.0; rate];
        short.extend(tone(2.0, 0.1));
        assert!(prepare_sample(&short, rate as u32).unwrap_err().to_string().contains("Too little"));
        assert!(prepare_sample(&vec![0.0; 5 * rate], rate as u32).unwrap_err().to_string().contains("Nothing was heard"));
    }

    #[test]
    fn language_codes_are_reduced_to_their_base() {
        assert_eq!(base_language("en-GB"), "en");
        assert_eq!(base_language("PT_br"), "pt");
        assert_eq!(base_language("de"), "de");
    }

    #[test]
    fn supertonic_voices_are_named_by_gender() {
        let v = supertonic_voices(10);
        assert_eq!(v.len(), 10);
        assert_eq!(v[0].name, "F 1");
        assert_eq!(v[5].name, "M 1");
        assert!(v[0].languages.contains(&"fr".to_string()));
    }
}
