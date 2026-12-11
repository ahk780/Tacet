//! Telling the people in a meeting apart.
//!
//! Three tools, all built on a "voiceprint": a short vector that is close for two recordings of
//! the same voice and far apart for different voices.
//!
//! * [`SpeakerBook`] labels utterances one at a time while a meeting is going on.
//! * [`relabel`] looks at all the voiceprints of a finished meeting together and repairs the
//!   mistakes that deciding on the spot inevitably makes.
//! * [`Diarizer`] works on a whole recording and finds who spoke when, including changes of
//!   speaker in the middle of an utterance and people talking at the same time.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use anyhow::{anyhow, Context, Result};
use serde::{Deserialize, Serialize};
use sherpa_onnx::{
    FastClusteringConfig, OfflineSpeakerDiarization, OfflineSpeakerDiarizationConfig,
    OfflineSpeakerSegmentationModelConfig, OfflineSpeakerSegmentationPyannoteModelConfig, SpeakerEmbeddingExtractor,
    SpeakerEmbeddingExtractorConfig,
};

use crate::audio::SPEECH_RATE;
use crate::models::{need_file, ModelKind, ModelStore};
use crate::transcribe::default_threads;
use crate::transcript::Transcript;

/// A voiceprint at least this similar (cosine) to a known voice is that voice. Measured on 40
/// speakers: two different people score above this about once in 400 comparisons, while the
/// same person heard for 2.5 seconds scores below it about once in 20. See
/// `examples/speaker_calibration.rs`.
pub const SAME_VOICE: f32 = 0.40;

/// Below [`SAME_VOICE`] but at least this similar, a short utterance is still given to the
/// closest known voice: short utterances give vague voiceprints.
pub const PROBABLY_SAME_VOICE: f32 = 0.25;

/// Strict cosine threshold for automatically recognising a named person from past meetings
/// (`VoiceDirectory`). Same-speaker cross-recording scores are typically 0.65–0.88 while
/// different speakers sit around 0.05–0.30.
pub const RECOGNIZE_VOICE: f32 = 0.52;

/// Utterances shorter than this (seconds) give voiceprints too vague to found a new speaker on.
pub const MIN_SECONDS_FOR_NEW_SPEAKER: f32 = 1.5;

/// Utterances shorter than this (seconds) give no usable voiceprint at all.
pub const MIN_SECONDS_FOR_VOICEPRINT: f32 = 0.6;

/// Turns speech into voiceprints.
/// The most speech the voiceprint model is given in one go, and how many such pieces of a
/// long stretch of speech are looked at.
const MAX_SECONDS_AT_ONCE: usize = 30;
const MAX_PIECES: usize = 6;

pub struct SpeakerEncoder {
    extractor: SpeakerEmbeddingExtractor,
    model: String,
}

impl SpeakerEncoder {
    pub fn load(store: &ModelStore) -> Result<Self> {
        let spec = store
            .pick(ModelKind::SpeakerEncoder, None)
            .ok_or_else(|| anyhow!("The voice recognition model is not installed yet."))?;
        let dir = store.installed(spec.id)?;
        let model = need_file(&dir, "model file", |n| n.ends_with(".onnx"))?;
        let config = SpeakerEmbeddingExtractorConfig {
            model: Some(model.clone()),
            num_threads: default_threads().min(2) as i32,
            debug: false,
            provider: None,
        };
        let extractor = SpeakerEmbeddingExtractor::create(&config)
            .ok_or_else(|| anyhow!("The voice recognition model could not be loaded."))?;
        Ok(Self { extractor, model })
    }

    /// Path of the model file, for tools that load it themselves.
    pub fn model_path(&self) -> &str {
        &self.model
    }

    /// The voiceprint of 16 kHz mono speech, scaled to length one. `None` when the audio is too
    /// short to say anything about the voice.
    pub fn voiceprint(&self, samples: &[f32]) -> Option<Vec<f32>> {
        if (samples.len() as f32) < MIN_SECONDS_FOR_VOICEPRINT * SPEECH_RATE as f32 {
            return None;
        }
        // The model fails outright on a couple of minutes of audio in one go (and takes the
        // whole program with it). Long speech is looked at in pieces spread across it.
        let piece = MAX_SECONDS_AT_ONCE * SPEECH_RATE as usize;
        if samples.len() <= piece {
            return self.voiceprint_of_piece(samples);
        }
        let pieces = samples.len().div_ceil(piece).min(MAX_PIECES);
        let step = (samples.len() - piece) / (pieces - 1);
        let mut sum: Vec<f32> = Vec::new();
        for i in 0..pieces {
            let Some(print) = self.voiceprint_of_piece(&samples[i * step..i * step + piece]) else { continue };
            if sum.is_empty() {
                sum = print;
            } else {
                sum.iter_mut().zip(&print).for_each(|(s, p)| *s += p);
            }
        }
        (!sum.is_empty() && normalise(&mut sum)).then_some(sum)
    }

    fn voiceprint_of_piece(&self, samples: &[f32]) -> Option<Vec<f32>> {
        let stream = self.extractor.create_stream()?;
        stream.accept_waveform(SPEECH_RATE as i32, samples);
        stream.input_finished();
        if !self.extractor.is_ready(&stream) {
            return None;
        }
        let mut v = self.extractor.compute(&stream)?;
        normalise(&mut v).then_some(v)
    }
}

/// Scale a vector to length one. False when it has no length.
fn normalise(v: &mut [f32]) -> bool {
    let norm = v.iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>().sqrt();
    if !(norm.is_finite() && norm > 1e-9) {
        return false;
    }
    let scale = (1.0 / norm) as f32;
    for x in v.iter_mut() {
        *x *= scale;
    }
    true
}

/// How alike two voiceprints are: 1 for identical, around 0 for unrelated voices.
pub fn similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// True when a speaker label is an automatic placeholder ("Speaker 1", "Others", "Me")
/// rather than a real person's name worth remembering across meetings.
pub fn is_generic_speaker_name(name: &str) -> bool {
    let t = name.trim();
    if t.is_empty() {
        return true;
    }
    let low = t.to_lowercase();
    if matches!(low.as_str(), "me" | "you" | "others" | "speaker" | "unknown") {
        return true;
    }
    if let Some(rest) = low.strip_prefix("speaker ") {
        if !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit()) {
            return true;
        }
    }
    false
}

/// Average weighted voiceprints into a single unit-length centroid vector.
pub fn average_voiceprints<'a>(items: impl IntoIterator<Item = (&'a [f32], f32)>) -> Option<Vec<f32>> {
    let mut sum: Vec<f32> = Vec::new();
    for (print, weight) in items {
        if print.is_empty() || !weight.is_finite() || weight <= 0.0 {
            continue;
        }
        let w = weight.clamp(0.1, 30.0);
        if sum.is_empty() {
            sum = print.iter().map(|x| x * w).collect();
        } else if sum.len() == print.len() {
            for (s, p) in sum.iter_mut().zip(print) {
                *s += p * w;
            }
        }
    }
    (!sum.is_empty() && normalise(&mut sum)).then_some(sum)
}

/// A named person's voiceprint remembered locally across meetings.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct VoiceProfile {
    pub name: String,
    pub centre: Vec<f32>,
    #[serde(default)]
    sum: Vec<f32>,
    /// Number of meetings/enrollments that contributed to this profile.
    pub samples: u32,
}

impl Default for VoiceProfile {
    fn default() -> Self {
        Self { name: String::new(), centre: Vec::new(), sum: Vec::new(), samples: 0 }
    }
}

/// Public summary of a remembered person (without exposing raw embedding floats to the UI).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct KnownPerson {
    pub name: String,
    pub samples: u32,
}

/// 100% local directory of named voiceprints (`known_voices.json`) so returning colleagues are
/// named automatically once you rename them in a meeting.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct VoiceDirectory {
    pub profiles: Vec<VoiceProfile>,
}

impl VoiceDirectory {
    pub fn load(path: &Path) -> Self {
        std::fs::read(path)
            .ok()
            .and_then(|bytes| serde_json::from_slice::<Self>(&bytes).ok())
            .unwrap_or_default()
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).with_context(|| format!("Could not create {}", parent.display()))?;
        }
        let bytes = serde_json::to_vec_pretty(self)?;
        let partial = path.with_extension("json.partial");
        std::fs::write(&partial, &bytes).with_context(|| format!("Could not write {}", partial.display()))?;
        for attempt in 0..8 {
            match std::fs::rename(&partial, path) {
                Ok(()) => return Ok(()),
                Err(_) if attempt < 7 => std::thread::sleep(std::time::Duration::from_millis(20 * (attempt + 1))),
                Err(e) => {
                    let _ = std::fs::remove_file(&partial);
                    return Err(e).with_context(|| format!("Could not write {}", path.display()));
                }
            }
        }
        Ok(())
    }

    pub fn people(&self) -> Vec<KnownPerson> {
        self.profiles
            .iter()
            .map(|p| KnownPerson { name: p.name.clone(), samples: p.samples.max(1) })
            .collect()
    }

    /// Remember or refine a named person's voiceprint. Returns true when stored.
    pub fn remember(&mut self, name: &str, print: &[f32], weight: f32) -> bool {
        let clean = name.trim();
        if is_generic_speaker_name(clean) || print.is_empty() {
            return false;
        }
        let mut unit = print.to_vec();
        if !normalise(&mut unit) {
            return false;
        }
        let w = weight.clamp(0.5, 10.0);
        if let Some(existing) = self.profiles.iter_mut().find(|p| p.name.eq_ignore_ascii_case(clean)) {
            existing.name = clean.to_string();
            if existing.sum.len() == unit.len() {
                for (s, u) in existing.sum.iter_mut().zip(&unit) {
                    *s += u * w;
                }
            } else {
                existing.sum = unit.iter().map(|u| u * w).collect();
            }
            existing.centre = existing.sum.clone();
            normalise(&mut existing.centre);
            existing.samples = existing.samples.saturating_add(1);
        } else {
            let sum = unit.iter().map(|u| u * w).collect();
            self.profiles.push(VoiceProfile {
                name: clean.to_string(),
                centre: unit,
                sum,
                samples: 1,
            });
            self.profiles.sort_by(|a, b| a.name.to_lowercase().cmp(&b.name.to_lowercase()));
        }
        true
    }

    /// Forget a person by name (case-insensitive). Returns true if removed.
    pub fn forget(&mut self, name: &str) -> bool {
        let before = self.profiles.len();
        let target = name.trim();
        self.profiles.retain(|p| !p.name.eq_ignore_ascii_case(target));
        self.profiles.len() != before
    }

    /// Return the best matching known person for `print` if above [`RECOGNIZE_VOICE`].
    pub fn identify(&self, print: &[f32]) -> Option<(&str, f32)> {
        if print.is_empty() {
            return None;
        }
        self.profiles
            .iter()
            .filter(|p| p.centre.len() == print.len())
            .map(|p| (p.name.as_str(), similarity(&p.centre, print)))
            .filter(|(_, score)| *score >= RECOGNIZE_VOICE)
            .max_by(|a, b| a.1.total_cmp(&b.1))
    }

    /// Automatically name generic speakers ("Speaker 1", "Speaker 2", …) in `transcript`
    /// using one-to-one highest-similarity matching against stored voiceprints.
    pub fn apply_to_transcript(&self, transcript: &mut Transcript, speaker_prints: &HashMap<String, Vec<f32>>) -> usize {
        if self.profiles.is_empty() || speaker_prints.is_empty() {
            return 0;
        }
        let mut already_named: HashSet<String> = transcript
            .speakers
            .iter()
            .filter(|s| !is_generic_speaker_name(&s.name))
            .map(|s| s.name.to_lowercase())
            .collect();
        let mut candidates: Vec<(f32, String, String)> = Vec::new();
        for speaker in &transcript.speakers {
            if !is_generic_speaker_name(&speaker.name) {
                continue;
            }
            let Some(print) = speaker_prints.get(&speaker.key) else { continue };
            for profile in &self.profiles {
                if already_named.contains(&profile.name.to_lowercase()) {
                    continue;
                }
                let score = similarity(&profile.centre, print);
                if score >= RECOGNIZE_VOICE {
                    candidates.push((score, speaker.key.clone(), profile.name.clone()));
                }
            }
        }
        candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut used_keys: HashSet<String> = HashSet::new();
        let mut applied = 0usize;
        for (_, key, name) in candidates {
            let low = name.to_lowercase();
            if used_keys.contains(&key) || already_named.contains(&low) {
                continue;
            }
            if transcript.rename_speaker(&key, &name) {
                used_keys.insert(key);
                already_named.insert(low);
                applied += 1;
            }
        }
        applied
    }
}

/// One voice a [`SpeakerBook`] knows.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct KnownVoice {
    /// Sum of the voiceprints heard, each weighted by its length in seconds.
    sum: Vec<f32>,
    /// The same, scaled to length one.
    centre: Vec<f32>,
    seconds: f32,
}

/// Labels utterances with speaker numbers as they arrive.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SpeakerBook {
    voices: Vec<KnownVoice>,
    /// The speaker of the previous utterance.
    last: Option<usize>,
}

impl SpeakerBook {
    pub fn new() -> Self {
        Self::default()
    }

    /// How many different voices have been heard.
    pub fn len(&self) -> usize {
        self.voices.len()
    }

    pub fn is_empty(&self) -> bool {
        self.voices.is_empty()
    }

    /// Decide who spoke an utterance. `voiceprint` is `None` when the utterance was too short
    /// for one. Returns the speaker's number, counting from zero in order of first appearance.
    pub fn assign(&mut self, voiceprint: Option<&[f32]>, start: f64, end: f64) -> usize {
        let seconds = (end - start).max(0.0) as f32;
        let long = seconds >= MIN_SECONDS_FOR_NEW_SPEAKER;
        let speaker = match voiceprint {
            None => self.fallback(),
            Some(print) => {
                let best = self
                    .voices
                    .iter()
                    .enumerate()
                    .filter(|(_, v)| !v.centre.is_empty())
                    .map(|(i, v)| (i, similarity(&v.centre, print)))
                    .max_by(|a, b| a.1.total_cmp(&b.1));
                match best {
                    Some((i, score)) if score >= SAME_VOICE => {
                        self.learn(i, print, seconds);
                        i
                    }
                    // A short utterance unlike anyone is more likely a known voice heard badly
                    // than a new person.
                    Some((i, score)) if !long && score >= PROBABLY_SAME_VOICE => i,
                    _ if !long && !self.voices.is_empty() => self.fallback(),
                    _ => {
                        // A new voice. If the meeting began with utterances too short to tell,
                        // they were provisionally speaker 0: this voice defines that speaker.
                        match self.voices.iter().position(|v| v.centre.is_empty()) {
                            Some(i) => {
                                self.learn(i, print, seconds);
                                i
                            }
                            None => {
                                self.voices.push(KnownVoice::default());
                                let i = self.voices.len() - 1;
                                self.learn(i, print, seconds);
                                i
                            }
                        }
                    }
                }
            }
        };
        self.last = Some(speaker);
        speaker
    }

    /// With nothing to go on, an utterance is taken to be the person who spoke last.
    fn fallback(&mut self) -> usize {
        match self.last {
            Some(speaker) => speaker,
            None => {
                if self.voices.is_empty() {
                    // The very first utterance was too short for a voiceprint: a speaker with
                    // no voice yet; the first long utterance will define it.
                    self.voices.push(KnownVoice::default());
                }
                0
            }
        }
    }

    fn learn(&mut self, index: usize, print: &[f32], seconds: f32) {
        let voice = &mut self.voices[index];
        if voice.sum.is_empty() {
            voice.sum = vec![0.0; print.len()];
        }
        let weight = seconds.clamp(0.1, 10.0);
        for (s, p) in voice.sum.iter_mut().zip(print) {
            *s += p * weight;
        }
        voice.seconds += seconds;
        voice.centre = voice.sum.clone();
        normalise(&mut voice.centre);
    }
}

/// Label the utterances of a finished meeting, looking at all of them together.
///
/// `prints[i]` is the voiceprint of utterance `i` (or `None`) and `seconds[i]` its length.
/// Returns a speaker number for every utterance, numbered in order of first appearance.
///
/// Deciding on the spot, as [`SpeakerBook`] must, sometimes takes one person for two. Here the
/// long utterances are grouped first (agglomerative clustering with average linkage: start with
/// every utterance on its own and keep joining the two most similar groups until no two are
/// similar enough); then each short utterance joins the group it resembles most.
pub fn relabel(prints: &[Option<Vec<f32>>], seconds: &[f32], threshold: f32) -> Vec<usize> {
    struct Group {
        first: usize,
        sum: Vec<f32>,
        centre: Vec<f32>,
    }
    let length = |i: usize| seconds.get(i).copied().unwrap_or(1.0);
    let mut groups: Vec<Group> = Vec::new();
    for (i, print) in prints.iter().enumerate() {
        if let Some(p) = print {
            if length(i) >= MIN_SECONDS_FOR_NEW_SPEAKER {
                let w = length(i).clamp(0.1, 10.0);
                groups.push(Group { first: i, sum: p.iter().map(|x| x * w).collect(), centre: p.clone() });
            }
        }
    }
    loop {
        let mut best: Option<(usize, usize, f32)> = None;
        for a in 0..groups.len() {
            for b in a + 1..groups.len() {
                let score = similarity(&groups[a].centre, &groups[b].centre);
                if best.map(|(_, _, s)| score > s).unwrap_or(true) {
                    best = Some((a, b, score));
                }
            }
        }
        match best {
            Some((a, b, score)) if score >= threshold => {
                let removed = groups.swap_remove(b);
                let target = &mut groups[a];
                target.first = target.first.min(removed.first);
                for (s, r) in target.sum.iter_mut().zip(&removed.sum) {
                    *s += r;
                }
                target.centre = target.sum.clone();
                normalise(&mut target.centre);
            }
            _ => break,
        }
    }
    groups.sort_by_key(|g| g.first);

    // Every utterance with a voiceprint goes to the group it resembles most.
    let mut labels: Vec<Option<usize>> = prints
        .iter()
        .map(|print| {
            let print = print.as_ref()?;
            groups
                .iter()
                .enumerate()
                .map(|(g, group)| (g, similarity(&group.centre, print)))
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .map(|(g, _)| g)
        })
        .collect();
    // The rest take the label of the utterance before them (or after, at the very start).
    let mut last = labels.iter().flatten().next().copied();
    for label in labels.iter_mut() {
        match label {
            Some(l) => last = Some(*l),
            None => *label = last,
        }
    }
    let mut labels: Vec<usize> = labels.into_iter().map(|l| l.unwrap_or(0)).collect();
    // Number by first appearance.
    let mut seen: Vec<usize> = Vec::new();
    for label in labels.iter_mut() {
        let number = match seen.iter().position(|s| s == label) {
            Some(n) => n,
            None => {
                seen.push(*label);
                seen.len() - 1
            }
        };
        *label = number;
    }
    labels
}

/// The similarity at which [`relabel`] stops joining groups of utterances.
pub const SAME_SPEAKER_GROUPS: f32 = 0.38;

/// A stretch of a recording spoken by one person.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Turn {
    pub start: f64,
    pub end: f64,
    /// Speaker number, counting from zero in order of first appearance.
    pub speaker: usize,
}

/// Options for [`Diarizer`].
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct DiarizerOptions {
    /// The number of people speaking, when it is known; found automatically otherwise.
    pub speakers: Option<usize>,
    /// How different two voices must be to count as two people (0..1); smaller finds more
    /// speakers.
    pub threshold: f32,
}

impl Default for DiarizerOptions {
    fn default() -> Self {
        Self { speakers: None, threshold: 0.5 }
    }
}

/// Finds who spoke when in a whole recording.
pub struct Diarizer {
    engine: OfflineSpeakerDiarization,
}

impl Diarizer {
    pub fn load(store: &ModelStore, options: &DiarizerOptions) -> Result<Self> {
        let segmenter = store
            .pick(ModelKind::SpeakerSegmenter, None)
            .ok_or_else(|| anyhow!("The speaker segmentation model is not installed yet."))?;
        let encoder = store
            .pick(ModelKind::SpeakerEncoder, None)
            .ok_or_else(|| anyhow!("The voice recognition model is not installed yet."))?;
        let segmenter_dir = store.installed(segmenter.id)?;
        let encoder_dir = store.installed(encoder.id)?;
        let threads = default_threads() as i32;
        let config = OfflineSpeakerDiarizationConfig {
            segmentation: OfflineSpeakerSegmentationModelConfig {
                pyannote: OfflineSpeakerSegmentationPyannoteModelConfig {
                    model: Some(need_file(&segmenter_dir, "model file", |n| n == "model.onnx")?),
                    ..Default::default()
                },
                num_threads: threads,
                debug: false,
                provider: None,
            },
            embedding: SpeakerEmbeddingExtractorConfig {
                model: Some(need_file(&encoder_dir, "model file", |n| n.ends_with(".onnx"))?),
                num_threads: threads,
                debug: false,
                provider: None,
            },
            clustering: FastClusteringConfig {
                num_clusters: options.speakers.map(|n| n.max(1) as i32).unwrap_or(-1),
                threshold: options.threshold,
                compute_confidence: false,
            },
            min_duration_on: 0.3,
            min_duration_off: 0.5,
        };
        let engine = OfflineSpeakerDiarization::create(&config)
            .ok_or_else(|| anyhow!("The speaker models could not be loaded."))?;
        if engine.sample_rate() != SPEECH_RATE as i32 {
            return Err(anyhow!("The speaker segmentation model expects an unsupported sample rate."));
        }
        Ok(Self { engine })
    }

    /// Find the turns in 16 kHz mono audio. `progress` is called with (done, total) steps.
    pub fn turns(&self, samples: &[f32], mut progress: impl FnMut(usize, usize)) -> Vec<Turn> {
        if samples.len() < SPEECH_RATE as usize / 2 {
            return Vec::new();
        }
        let result = self
            .engine
            .process_with_callback(samples, |done, total| progress(done.max(0) as usize, total.max(0) as usize));
        let Some(result) = result else {
            return Vec::new();
        };
        let mut turns: Vec<Turn> = result
            .sort_by_start_time()
            .into_iter()
            .filter(|s| s.end > s.start && s.speaker >= 0)
            .map(|s| Turn { start: s.start as f64, end: s.end as f64, speaker: s.speaker as usize })
            .collect();
        renumber(&mut turns);
        turns
    }
}

/// Where the speaker changes inside a piece of audio that starts `offset` seconds into the
/// recording the turns were found in and is `length` samples long. The answer is in samples
/// from the start of the piece, in rising order.
///
/// Speech models follow one voice, so a piece holding two people is cut here before it is
/// transcribed. Someone speaking briefly over a longer turn (a "yes" while the other carries
/// on) does not cut it, and no part is made shorter than about half a second.
pub fn change_points(turns: &[Turn], offset: f64, length: usize) -> Vec<usize> {
    const STEP: f64 = 0.01;
    const SHORTEST_RUN: usize = 30; // 0.3 s
    const SHORTEST_PART: usize = SPEECH_RATE as usize / 2;
    let steps = (length as f64 / SPEECH_RATE as f64 / STEP) as usize;
    if steps == 0 || turns.len() < 2 {
        return Vec::new();
    }
    // Who is speaking at each moment: of several at once, the one with the longest turn.
    let mut who: Vec<Option<(usize, f64)>> = vec![None; steps];
    for turn in turns {
        let from = ((turn.start - offset) / STEP).ceil().max(0.0) as usize;
        let to = (((turn.end - offset) / STEP).floor().max(0.0) as usize).min(steps);
        let weight = turn.end - turn.start;
        for slot in who.iter_mut().take(to).skip(from) {
            if slot.map(|(_, w)| weight > w).unwrap_or(true) {
                *slot = Some((turn.speaker, weight));
            }
        }
    }
    // Stretches of one speaker: (speaker, first step, last step).
    let mut runs: Vec<(usize, usize, usize)> = Vec::new();
    for (i, slot) in who.iter().enumerate() {
        let Some((speaker, _)) = slot else { continue };
        match runs.last_mut() {
            Some(run) if run.0 == *speaker && i - run.2 <= 1 => run.2 = i,
            _ => runs.push((*speaker, i, i)),
        }
    }
    // Blips are not turns.
    runs.retain(|r| r.2 - r.1 + 1 >= SHORTEST_RUN);
    let mut points: Vec<usize> = Vec::new();
    for pair in runs.windows(2) {
        if pair[0].0 == pair[1].0 {
            continue;
        }
        // In the middle of the pause between them (or where one hands over to the other).
        let middle = (pair[0].2 + 1 + pair[1].1) as f64 / 2.0 * STEP;
        let at = (middle * SPEECH_RATE as f64) as usize;
        let after_last = points.last().copied().unwrap_or(0);
        if at >= after_last + SHORTEST_PART && at + SHORTEST_PART <= length {
            points.push(at);
        }
    }
    points
}

/// Renumber speakers in order of first appearance.
fn renumber(turns: &mut [Turn]) {
    let mut seen: Vec<usize> = Vec::new();
    for turn in turns.iter_mut() {
        let number = match seen.iter().position(|s| *s == turn.speaker) {
            Some(n) => n,
            None => {
                seen.push(turn.speaker);
                seen.len() - 1
            }
        };
        turn.speaker = number;
    }
}

/// Who spoke most during the stretch from `start` to `end`? `None` when nobody's turn touches it.
pub fn speaker_during(turns: &[Turn], start: f64, end: f64) -> Option<usize> {
    let mut overlap: Vec<(usize, f64)> = Vec::new();
    for turn in turns {
        let shared = turn.end.min(end) - turn.start.max(start);
        if shared > 0.0 {
            match overlap.iter_mut().find(|(s, _)| *s == turn.speaker) {
                Some(entry) => entry.1 += shared,
                None => overlap.push((turn.speaker, shared)),
            }
        }
    }
    if let Some(best) = overlap.iter().max_by(|a, b| a.1.total_cmp(&b.1)) {
        return Some(best.0);
    }
    // Nothing overlaps (a very short word between turns): take the nearest turn within reach.
    let middle = (start + end) / 2.0;
    turns
        .iter()
        .map(|t| {
            let distance = if middle < t.start {
                t.start - middle
            } else if middle > t.end {
                middle - t.end
            } else {
                0.0
            };
            (t.speaker, distance)
        })
        .filter(|(_, d)| *d <= 1.0)
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(s, _)| s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pieces_are_cut_where_the_speaker_changes() {
        let turn = |start: f64, end: f64, speaker: usize| Turn { start, end, speaker };
        let rate = SPEECH_RATE as usize;
        // One speaker, or none: nothing to cut.
        assert!(change_points(&[], 0.0, 10 * rate).is_empty());
        assert!(change_points(&[turn(0.0, 4.0, 0), turn(4.5, 9.0, 0)], 0.0, 10 * rate).is_empty());
        // Two speakers with a pause between them: cut in the middle of the pause.
        let points = change_points(&[turn(0.2, 4.0, 0), turn(5.0, 9.0, 1)], 0.0, 10 * rate);
        assert_eq!(points.len(), 1);
        assert!((points[0] as f64 / rate as f64 - 4.5).abs() < 0.03, "{points:?}");
        // The piece is part of a longer recording: positions are relative to the piece.
        let points = change_points(&[turn(100.2, 104.0, 0), turn(105.0, 109.0, 1)], 100.0, 10 * rate);
        assert!((points[0] as f64 / rate as f64 - 4.5).abs() < 0.03, "{points:?}");
        // Three turns, two cuts.
        let points = change_points(&[turn(0.0, 3.0, 0), turn(3.2, 6.0, 1), turn(6.4, 9.5, 0)], 0.0, 10 * rate);
        assert_eq!(points.len(), 2);
        // A short "yes" over someone who carries on does not cut their sentence...
        assert!(change_points(&[turn(0.0, 9.0, 0), turn(4.0, 4.6, 1)], 0.0, 10 * rate).is_empty());
        // ...and neither does a blip the speaker finder imagined.
        assert!(change_points(&[turn(0.0, 4.0, 0), turn(4.05, 4.2, 1), turn(4.3, 9.0, 0)], 0.0, 10 * rate).is_empty());
        // One starts before the other has finished: cut where they hand over.
        let points = change_points(&[turn(0.0, 5.2, 0), turn(5.0, 9.0, 1)], 0.0, 10 * rate);
        assert_eq!(points.len(), 1);
        assert!((points[0] as f64 / rate as f64 - 5.2).abs() < 0.05, "{points:?}");
        // No slivers at the edges.
        assert!(change_points(&[turn(0.0, 0.3, 0), turn(0.35, 9.0, 1)], 0.0, 10 * rate).is_empty());
        assert!(change_points(&[turn(0.0, 9.6, 0), turn(9.65, 10.0, 1)], 0.0, 10 * rate).is_empty());
        // Turns that lie outside the piece do not matter.
        assert!(change_points(&[turn(0.0, 4.0, 0), turn(20.0, 25.0, 1)], 0.0, 10 * rate).is_empty());
    }

    /// A unit vector mostly along axis `axis`, with a little of the next axis mixed in.
    fn print(axis: usize, lean: f32) -> Vec<f32> {
        let mut v = vec![0.0f32; 8];
        v[axis] = 1.0;
        v[(axis + 1) % 8] = lean;
        normalise(&mut v);
        v
    }

    #[test]
    fn the_book_tells_voices_apart_and_recognises_them_again() {
        let mut book = SpeakerBook::new();
        assert_eq!(book.assign(Some(&print(0, 0.1)), 0.0, 4.0), 0);
        assert_eq!(book.assign(Some(&print(3, 0.1)), 5.0, 9.0), 1);
        assert_eq!(book.assign(Some(&print(0, 0.3)), 10.0, 14.0), 0);
        assert_eq!(book.assign(Some(&print(3, -0.2)), 15.0, 19.0), 1);
        assert_eq!(book.assign(Some(&print(6, 0.0)), 20.0, 24.0), 2);
        assert_eq!(book.len(), 3);
    }

    #[test]
    fn short_utterances_never_found_a_new_speaker() {
        let mut book = SpeakerBook::new();
        assert_eq!(book.assign(Some(&print(0, 0.0)), 0.0, 4.0), 0);
        // "Yes." — half a second, no voiceprint: the person who was just speaking.
        assert_eq!(book.assign(None, 4.2, 4.7), 0);
        // A short utterance with a voiceprint unlike anyone: still nobody new.
        assert_eq!(book.assign(Some(&print(5, 0.0)), 5.0, 6.0), 0);
        assert_eq!(book.len(), 1);
        // The same voiceprint on a long utterance is a new person.
        assert_eq!(book.assign(Some(&print(5, 0.0)), 7.0, 11.0), 1);
        // And now a short utterance in that voice is recognised.
        assert_eq!(book.assign(Some(&print(0, 0.2)), 11.5, 12.3), 0);
        assert_eq!(book.assign(Some(&print(5, 0.2)), 12.5, 13.3), 1);
    }

    #[test]
    fn a_meeting_may_begin_with_a_short_word() {
        let mut book = SpeakerBook::new();
        assert_eq!(book.assign(None, 0.0, 0.4), 0);
        assert_eq!(book.len(), 1);
        // The first voice heard properly is that same first speaker, not a second one.
        assert_eq!(book.assign(Some(&print(2, 0.0)), 1.0, 5.0), 0);
        assert_eq!(book.len(), 1);
        assert_eq!(book.assign(Some(&print(6, 0.0)), 6.0, 10.0), 1);
    }

    #[test]
    fn relabelling_repairs_a_split_speaker_and_places_short_utterances() {
        // Two voices. The first one's prints drift: 0.0 and 0.9 of lean are not alike enough to
        // be matched directly, but the one in between links them.
        let prints = vec![
            Some(print(0, 0.0)),
            Some(print(4, 0.0)),
            Some(print(0, 0.5)),
            None,
            Some(print(4, 0.3)),
            Some(print(0, 0.9)),
            Some(print(4, 0.1)),
        ];
        let seconds = vec![3.0, 3.0, 3.0, 0.4, 3.0, 3.0, 0.8];
        let labels = relabel(&prints, &seconds, 0.5);
        assert_eq!(labels, [0, 1, 0, 0, 1, 0, 1]);
        assert!(relabel(&[], &[], 0.5).is_empty());
        assert_eq!(relabel(&[None, None], &[0.3, 0.3], 0.5), [0, 0]);
    }

    #[test]
    fn turns_are_numbered_by_first_appearance_and_looked_up_by_overlap() {
        let mut turns = vec![
            Turn { start: 0.0, end: 5.0, speaker: 7 },
            Turn { start: 5.5, end: 9.0, speaker: 2 },
            Turn { start: 9.5, end: 12.0, speaker: 7 },
        ];
        renumber(&mut turns);
        assert_eq!(turns.iter().map(|t| t.speaker).collect::<Vec<_>>(), [0, 1, 0]);
        assert_eq!(speaker_during(&turns, 1.0, 2.0), Some(0));
        assert_eq!(speaker_during(&turns, 4.8, 6.5), Some(1));
        assert_eq!(speaker_during(&turns, 9.1, 9.3), Some(1)); // between turns: the nearest
        assert_eq!(speaker_during(&turns, 30.0, 31.0), None);
    }

    #[test]
    fn voice_directory_remembers_identifies_and_applies_one_to_one() {
        let mut dir = VoiceDirectory::default();
        // Generic placeholder names are ignored.
        assert!(!dir.remember("Speaker 1", &print(0, 0.0), 3.0));
        assert!(!dir.remember("Me", &print(0, 0.0), 3.0));
        assert!(dir.remember("Priya", &print(0, 0.05), 3.0));
        assert!(dir.remember("Alex", &print(4, 0.05), 3.0));
        // Refining an existing person blends their voiceprint and increments sample count.
        assert!(dir.remember("priya", &print(0, -0.05), 3.0));
        assert_eq!(dir.people().len(), 2);
        assert_eq!(dir.profiles.iter().find(|p| p.name == "priya").unwrap().samples, 2);

        let (who, score) = dir.identify(&print(0, 0.1)).unwrap();
        assert_eq!(who, "priya");
        assert!(score > 0.9);
        assert!(dir.identify(&print(2, 0.0)).is_none());

        let mut transcript = Transcript::new();
        transcript.ensure_speaker("s1", "Speaker 1");
        transcript.ensure_speaker("s2", "Speaker 2");
        transcript.ensure_speaker("s3", "Speaker 3");
        let mut prints = HashMap::new();
        prints.insert("s1".into(), print(4, 0.1));
        prints.insert("s2".into(), print(0, 0.1));
        prints.insert("s3".into(), print(2, 0.0)); // unknown voice

        assert_eq!(dir.apply_to_transcript(&mut transcript, &prints), 2);
        assert_eq!(transcript.speaker_name("s1"), "Alex");
        assert_eq!(transcript.speaker_name("s2"), "priya");
        assert_eq!(transcript.speaker_name("s3"), "Speaker 3");

        assert!(dir.forget("Alex"));
        assert_eq!(dir.people().len(), 1);
    }
}
