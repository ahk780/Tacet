//! What the tests that need the downloaded models share: finding the models, and the made-up
//! call they listen to (`tests/assets/call.wav`, made by `examples/make_test_call.rs`).
#![allow(dead_code)]

use std::path::{Path, PathBuf};

use tacet_assist::audio::SPEECH_RATE;
use tacet_assist::models::{self, ModelStore};

pub fn store_with(ids: &[&str]) -> Option<ModelStore> {
    let dir = std::env::var_os("TACET_MODELS_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models"));
    let store = ModelStore::new(dir);
    for id in ids {
        let spec = models::find(id).expect("known model");
        if !store.is_installed(spec) {
            eprintln!("skipped: the model \"{id}\" is not installed");
            return None;
        }
    }
    Some(store)
}

pub fn assets() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join("assets")
}

pub fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("tacet-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// One line of the made-up call.
pub struct Line {
    pub me: bool,
    pub voice: u64,
    pub text: String,
    pub start: f64,
    pub end: f64,
}

/// The made-up call: what I said, what they said (both at 16 kHz), and the script.
pub struct Call {
    pub me: Vec<f32>,
    pub them: Vec<f32>,
    pub lines: Vec<Line>,
}

pub fn call() -> Call {
    let mut reader = hound::WavReader::open(assets().join("call.wav")).unwrap();
    assert_eq!((reader.spec().channels, reader.spec().sample_rate), (2, SPEECH_RATE));
    let samples: Vec<f32> = reader.samples::<i16>().map(|s| s.unwrap() as f32 / 32768.0).collect();
    let about: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(assets().join("call.json")).unwrap()).unwrap();
    let lines = about["call"]
        .as_array()
        .unwrap()
        .iter()
        .map(|l| Line {
            me: l["who"] == "me",
            voice: l["voice"].as_u64().unwrap(),
            text: l["text"].as_str().unwrap().to_string(),
            start: l["start"].as_f64().unwrap(),
            end: l["end"].as_f64().unwrap(),
        })
        .collect();
    Call { me: samples.iter().step_by(2).copied().collect(), them: samples.iter().skip(1).step_by(2).copied().collect(), lines }
}

/// Lower-case words without punctuation, with numbers the way the script writes them.
pub fn words(text: &str) -> Vec<String> {
    text.to_lowercase()
        .replace("10%", "ten percent")
        .split(|c: char| !(c.is_alphanumeric() || c == '\''))
        .filter(|w| !w.is_empty())
        .map(|w| w.to_string())
        .collect()
}

/// Word error rate of `heard` against `said`.
pub fn word_error_rate(said: &str, heard: &str) -> f32 {
    let a = words(said);
    let b = words(heard);
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for i in 1..=a.len() {
        let mut previous = row[0];
        row[0] = i;
        for j in 1..=b.len() {
            let current = row[j];
            row[j] = if a[i - 1] == b[j - 1] { previous } else { 1 + previous.min(row[j]).min(row[j - 1]) };
            previous = current;
        }
    }
    row[b.len()] as f32 / a.len().max(1) as f32
}

/// Median pitch of the voiced parts of a recording, in Hz.
pub fn median_pitch(samples: &[f32], rate: u32) -> f32 {
    let frame = (rate as usize * 40) / 1000;
    let (low, high) = (rate as usize / 400, rate as usize / 60);
    let mut pitches = Vec::new();
    for chunk in samples.chunks(frame) {
        if chunk.len() < frame {
            break;
        }
        let energy: f32 = chunk.iter().map(|s| s * s).sum::<f32>() / frame as f32;
        if energy < 1e-4 {
            continue;
        }
        let mut best = (0usize, 0.0f32);
        for lag in low..high.min(frame - 1) {
            let mut sum = 0.0f32;
            let mut ea = 0.0f32;
            let mut eb = 0.0f32;
            for i in 0..frame - lag {
                sum += chunk[i] * chunk[i + lag];
                ea += chunk[i] * chunk[i];
                eb += chunk[i + lag] * chunk[i + lag];
            }
            let score = sum / (ea * eb).sqrt().max(1e-9);
            if score > best.1 {
                best = (lag, score);
            }
        }
        if best.1 > 0.6 {
            pitches.push(rate as f32 / best.0 as f32);
        }
    }
    if pitches.is_empty() {
        return 0.0;
    }
    pitches.sort_by(|a, b| a.total_cmp(b));
    pitches[pitches.len() / 2]
}
