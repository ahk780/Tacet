//! Cutting a stream of audio into stretches of speech.
//!
//! Speech models are given one utterance at a time: it keeps them quick, it keeps silence and
//! background sound out of the transcript, and the pauses between utterances are the natural
//! places to start a new line.

use std::collections::VecDeque;

use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};
use sherpa_onnx::{SileroVadModelConfig, VadModelConfig, VoiceActivityDetector};

use crate::audio::SPEECH_RATE;
use crate::models::{need_file, ModelKind, ModelStore};

/// How speech is cut up.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct SegmenterOptions {
    /// How sure the detector must be that it hears speech (0..1).
    pub threshold: f32,
    /// A pause this long (seconds) ends an utterance.
    pub min_silence: f32,
    /// Sounds shorter than this (seconds) are not speech.
    pub min_speech: f32,
    /// Utterances longer than this (seconds) are cut at their weakest point.
    pub max_speech: f32,
    /// How much of the audio just before an utterance (seconds) is kept with it.
    ///
    /// The detector tends to report the start of speech a little late, most of all after a
    /// long silence, and a recogniser handed an utterance that begins in the middle of a word
    /// may drop the word or lose its footing altogether.
    pub lead_in: f32,
}

impl Default for SegmenterOptions {
    fn default() -> Self {
        Self { threshold: 0.5, min_silence: 0.45, min_speech: 0.2, max_speech: 18.0, lead_in: 0.3 }
    }
}

/// One utterance. `start` counts 16 kHz samples from the beginning of the stream.
#[derive(Clone, Debug)]
pub struct Utterance {
    pub start: u64,
    pub samples: Vec<f32>,
}

impl Utterance {
    pub fn start_seconds(&self) -> f64 {
        self.start as f64 / SPEECH_RATE as f64
    }

    pub fn end_seconds(&self) -> f64 {
        (self.start + self.samples.len() as u64) as f64 / SPEECH_RATE as f64
    }

    /// Cut into consecutive parts at these positions (samples from the utterance's start, in
    /// rising order). Positions outside the utterance are ignored.
    pub fn cut(self, points: &[usize]) -> Vec<Utterance> {
        let mut parts = Vec::with_capacity(points.len() + 1);
        let mut from = 0usize;
        for &point in points {
            if point > from && point < self.samples.len() {
                parts.push(Utterance { start: self.start + from as u64, samples: self.samples[from..point].to_vec() });
                from = point;
            }
        }
        if from == 0 {
            return vec![self];
        }
        parts.push(Utterance { start: self.start + from as u64, samples: self.samples[from..].to_vec() });
        parts
    }
}

/// How much audio before the moment speech is noticed is kept.
const LEAD_IN: u64 = SPEECH_RATE as u64 * 9 / 10;

/// The detector learnt from real recordings, which always have some noise in them. Sound
/// without any (speech from an MP3 decoder, with perfect digital silence in between) puts it
/// off: of seven quiet sentences it found four, and none at a quarter of the level, where it
/// finds all seven once a hiss far below hearing is mixed in. So it is never given sound
/// without noise: this much is added to what it hears, 90 dB below full scale, quieter than
/// the rounding of a 16-bit file. The same hiss is in the utterances it hands back.
const NOISE_FLOOR: f32 = 3.1623e-5 * 1.7321;

/// Cuts a 16 kHz mono stream into utterances.
pub struct Segmenter {
    vad: VoiceActivityDetector,
    options: SegmenterOptions,
    /// Samples pushed so far.
    position: u64,
    /// Where the noise that is mixed in has got to (it is the same for every recording).
    noise: u64,
    /// The most recent audio, starting at `history_start`.
    history: VecDeque<f32>,
    history_start: u64,
    /// Where the utterance now being spoken began (an estimate until it is finished).
    speaking_since: Option<u64>,
    /// Where the last finished utterance ended.
    last_end: u64,
}

impl Segmenter {
    pub fn load(store: &ModelStore, options: &SegmenterOptions) -> Result<Self> {
        let spec = store
            .pick(ModelKind::VoiceDetector, None)
            .ok_or_else(|| anyhow!("The speech detector model is not installed yet."))?;
        let dir = store.installed(spec.id)?;
        let model = need_file(&dir, "model file", |n| n.ends_with(".onnx"))?;
        let config = VadModelConfig {
            silero_vad: SileroVadModelConfig {
                model: Some(model),
                threshold: options.threshold,
                min_silence_duration: options.min_silence,
                min_speech_duration: options.min_speech,
                window_size: 512,
                max_speech_duration: options.max_speech,
            },
            sample_rate: SPEECH_RATE as i32,
            num_threads: 1,
            provider: None,
            debug: false,
            ..Default::default()
        };
        // The detector keeps this much audio inside; utterances are taken out as soon as they
        // end, so it only has to hold the longest one with room to spare.
        let buffer_seconds = (options.max_speech * 2.0).max(60.0);
        let vad = VoiceActivityDetector::create(&config, buffer_seconds)
            .ok_or_else(|| anyhow!("The speech detector could not be loaded."))?;
        Ok(Self {
            vad,
            options: options.clone(),
            position: 0,
            noise: 0x2545_F491_4F6C_DD1D,
            history: VecDeque::new(),
            history_start: 0,
            speaking_since: None,
            last_end: 0,
        })
    }

    pub fn options(&self) -> &SegmenterOptions {
        &self.options
    }

    /// Samples pushed so far.
    pub fn position(&self) -> u64 {
        self.position
    }

    /// Feed 16 kHz audio. Utterances that ended are appended to `finished`.
    pub fn push(&mut self, samples: &[f32], finished: &mut Vec<Utterance>) {
        if samples.is_empty() {
            return;
        }
        // In pieces, so that the start of speech is noticed close to where it happened.
        let mut heard = [0f32; 1024];
        for piece in samples.chunks(1024) {
            let was_speaking = self.vad.detected();
            let heard = &mut heard[..piece.len()];
            for (with_noise, sample) in heard.iter_mut().zip(piece) {
                // Xorshift: evenly spread values between -1 and 1.
                self.noise ^= self.noise << 13;
                self.noise ^= self.noise >> 7;
                self.noise ^= self.noise << 17;
                let even = (self.noise >> 40) as f32 / (1u64 << 23) as f32 - 1.0;
                *with_noise = sample + even * NOISE_FLOOR;
            }
            self.vad.accept_waveform(heard);
            self.history.extend(piece.iter().copied());
            self.position += piece.len() as u64;
            self.collect(finished);
            let speaking = self.vad.detected();
            if speaking && !was_speaking && self.speaking_since.is_none() {
                self.speaking_since = Some(self.position.saturating_sub(piece.len() as u64 + LEAD_IN));
            } else if !speaking {
                self.speaking_since = None;
            }
        }
        self.trim_history();
    }

    /// The end of the stream: whatever is being said is closed and returned.
    pub fn finish(&mut self, finished: &mut Vec<Utterance>) {
        self.vad.flush();
        self.collect(finished);
        self.speaking_since = None;
        self.trim_history();
    }

    fn collect(&mut self, finished: &mut Vec<Utterance>) {
        while let Some(segment) = self.vad.front() {
            let mut start = segment.start().max(0) as u64;
            let mut samples = segment.samples().to_vec();
            drop(segment);
            self.vad.pop();
            let end = start + samples.len() as u64;

            // The lead-in, from our own copy of the audio (as far as that does not belong to the
            // utterance before).
            let lead_in = (self.options.lead_in.clamp(0.0, 0.8) * SPEECH_RATE as f32) as u64;
            let from = start.saturating_sub(lead_in).max(self.last_end).max(self.history_start).min(start);
            if from < start {
                let skip = (from - self.history_start) as usize;
                let take = (start - from) as usize;
                if skip + take <= self.history.len() {
                    let mut with_lead: Vec<f32> = self.history.iter().skip(skip).take(take).copied().collect();
                    with_lead.append(&mut samples);
                    samples = with_lead;
                    start = from;
                }
            }
            self.last_end = end;

            // If speech carries on (a long utterance was cut), the next one starts here.
            self.speaking_since = if self.vad.detected() { Some(end) } else { None };
            if !samples.is_empty() {
                finished.push(Utterance { start, samples });
            }
        }
    }

    fn trim_history(&mut self) {
        // Keep the unfinished utterance, or else just the lead-in.
        let keep_from = match self.speaking_since {
            Some(since) => since.max(self.history_start),
            None => self.position.saturating_sub(LEAD_IN).max(self.history_start),
        };
        // An utterance that never ends cannot grow for ever.
        let floor = self.position.saturating_sub((self.options.max_speech as u64 + 5) * SPEECH_RATE as u64);
        let keep_from = keep_from.max(floor);
        let drop = (keep_from - self.history_start) as usize;
        if drop > 0 {
            self.history.drain(..drop.min(self.history.len()));
            self.history_start = keep_from;
        }
    }

    /// The utterance being spoken right now, if any: where it began and the audio so far.
    pub fn in_progress(&self) -> Option<Utterance> {
        let since = self.speaking_since?.max(self.history_start);
        let skip = (since - self.history_start) as usize;
        if skip >= self.history.len() {
            return None;
        }
        Some(Utterance { start: since, samples: self.history.iter().skip(skip).copied().collect() })
    }

    /// Whether speech is being heard right now.
    pub fn is_speaking(&self) -> bool {
        self.speaking_since.is_some()
    }
}

/// Cut a whole recording into utterances.
pub fn utterances(store: &ModelStore, options: &SegmenterOptions, samples: &[f32]) -> Result<Vec<Utterance>> {
    let mut segmenter = Segmenter::load(store, options)?;
    let mut out = Vec::new();
    for block in samples.chunks(SPEECH_RATE as usize) {
        segmenter.push(block, &mut out);
    }
    segmenter.finish(&mut out);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_utterance_is_cut_into_consecutive_parts() {
        let utterance = Utterance { start: 1000, samples: (0..100).map(|i| i as f32).collect() };
        let parts = utterance.clone().cut(&[30, 70]);
        assert_eq!(parts.len(), 3);
        assert_eq!((parts[0].start, parts[0].samples.len()), (1000, 30));
        assert_eq!((parts[1].start, parts[1].samples.len()), (1030, 40));
        assert_eq!((parts[2].start, parts[2].samples.len()), (1070, 30));
        assert_eq!(parts[1].samples[0], 30.0);
        // Nothing to cut, and positions that make no sense.
        assert_eq!(utterance.clone().cut(&[]).len(), 1);
        assert_eq!(utterance.clone().cut(&[0, 100, 500]).len(), 1);
        let parts = utterance.cut(&[50, 50, 20]);
        assert_eq!(parts.iter().map(|p| p.samples.len()).collect::<Vec<_>>(), [50, 50]);
    }
}
