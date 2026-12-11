//! Helpers shared by the integration tests.
#![allow(dead_code)]

use tacet_core::dsp::resample::{resample_all, Quality};
use tacet_core::pipeline::{FrameInfo, VoicePipeline};
use tacet_core::{FRAME_SIZE, SAMPLE_RATE};

pub const FS: usize = SAMPLE_RATE as usize;

/// Load one of the speech clips in `tests/assets` at 48 kHz.
pub fn speech(name: &str) -> Vec<f32> {
    // Also used by the tests of the audio crate, hence the detour through the parent.
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../tacet-core/tests/assets").join(name);
    let mut reader = hound::WavReader::open(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let rate = reader.spec().sample_rate;
    let x: Vec<f32> = reader.samples::<i16>().map(|s| s.unwrap() as f32 / 32768.0).collect();
    resample_all(&x, rate, SAMPLE_RATE, Quality::Best)
}

pub fn rms(x: &[f32]) -> f32 {
    (x.iter().map(|v| v * v).sum::<f32>() / x.len().max(1) as f32).sqrt()
}

pub fn db(x: f32) -> f32 {
    20.0 * x.max(1e-10).log10()
}

pub fn level_db(x: &[f32]) -> f32 {
    db(rms(x))
}

pub fn peak(x: &[f32]) -> f32 {
    x.iter().fold(0.0f32, |m, v| m.max(v.abs()))
}

/// Level of the loud parts of a signal: RMS over 20 ms blocks within 40 dB of the loudest.
pub fn active_level_db(x: &[f32]) -> f32 {
    let powers: Vec<f32> = x.chunks(960).map(|c| c.iter().map(|v| v * v).sum::<f32>() / c.len() as f32).collect();
    let top = powers.iter().cloned().fold(0.0f32, f32::max);
    let kept: Vec<f32> = powers.into_iter().filter(|&p| p > top * 1e-4).collect();
    10.0 * (kept.iter().sum::<f32>() / kept.len().max(1) as f32).max(1e-20).log10()
}

/// Scale `x` so that its active level is `target_db` dBFS.
pub fn at_level(x: &[f32], target_db: f32) -> Vec<f32> {
    let g = 10f32.powf((target_db - active_level_db(x)) / 20.0);
    x.iter().map(|v| v * g).collect()
}

pub fn scaled(x: &[f32], gain_db: f32) -> Vec<f32> {
    let g = 10f32.powf(gain_db / 20.0);
    x.iter().map(|v| v * g).collect()
}

pub fn add(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b).map(|(x, y)| x + y).collect()
}

pub fn silence(seconds: f32) -> Vec<f32> {
    vec![0.0; (seconds * FS as f32) as usize]
}

pub fn concat(parts: &[&[f32]]) -> Vec<f32> {
    parts.iter().flat_map(|p| p.iter().copied()).collect()
}

/// Deterministic random numbers in -1..1.
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    }
}

/// Pink noise (Paul Kellet's filter) with an RMS of `level_db` dBFS, without the sub-bass
/// that no microphone signal reaches the noise suppressor with (the pipeline's rumble
/// filter removes it; tests that switch that filter off would otherwise mostly measure
/// rumble).
pub fn pink_noise(samples: usize, level_db: f32, seed: u64) -> Vec<f32> {
    let mut out = raw_pink_noise(samples, seed);
    tacet_core::dsp::biquad::RumbleFilter::new(FS as f32, 100.0).process(&mut out);
    let g = 10f32.powf(level_db / 20.0) / rms(&out);
    out.iter_mut().for_each(|v| *v *= g);
    out
}

/// Pink noise including its sub-bass, with an RMS of `level_db` dBFS.
pub fn pink_noise_with_rumble(samples: usize, level_db: f32, seed: u64) -> Vec<f32> {
    let mut out = raw_pink_noise(samples, seed);
    let g = 10f32.powf(level_db / 20.0) / rms(&out);
    out.iter_mut().for_each(|v| *v *= g);
    out
}

fn raw_pink_noise(samples: usize, seed: u64) -> Vec<f32> {
    let mut rng = Rng(seed | 1);
    let mut b = [0.0f32; 7];
    (0..samples)
        .map(|_| {
            let w = rng.next();
            b[0] = 0.99886 * b[0] + w * 0.0555179;
            b[1] = 0.99332 * b[1] + w * 0.0750759;
            b[2] = 0.96900 * b[2] + w * 0.1538520;
            b[3] = 0.86650 * b[3] + w * 0.3104856;
            b[4] = 0.55000 * b[4] + w * 0.5329522;
            b[5] = -0.7616 * b[5] - w * 0.0168980;
            let y = b.iter().sum::<f32>() + w * 0.5362;
            b[6] = w * 0.115926;
            y
        })
        .collect()
}

/// A synthetic room response: a direct path after `delay_ms`, followed by exponentially
/// decaying noise with the given reverberation time.
pub fn room_response(delay_ms: f32, rt60_s: f32, direct_to_reverb_db: f32, seed: u64) -> Vec<f32> {
    let delay = (delay_ms * 1e-3 * FS as f32) as usize;
    let len = delay + (rt60_s * FS as f32) as usize;
    let mut rng = Rng(seed | 1);
    let mut h = vec![0.0f32; len];
    // -60 dB after rt60 seconds.
    let decay = (-6.908 / (rt60_s * FS as f32)).exp();
    let mut env = 1.0f32;
    for v in h.iter_mut().skip(delay + 48) {
        *v = rng.next() * env;
        env *= decay;
    }
    let tail_energy: f32 = h.iter().map(|v| v * v).sum();
    let g = (10f32.powf(-direct_to_reverb_db / 10.0) / tail_energy).sqrt();
    h.iter_mut().for_each(|v| *v *= g);
    h[delay] = 1.0;
    h
}

/// Plain convolution (the responses used in tests are short enough).
pub fn convolve(x: &[f32], h: &[f32]) -> Vec<f32> {
    let mut y = vec![0.0f32; x.len()];
    // Skip zero taps: the synthetic responses start with a run of zeros.
    let taps: Vec<(usize, f32)> = h.iter().copied().enumerate().filter(|&(_, v)| v != 0.0).collect();
    for (n, out) in y.iter_mut().enumerate() {
        let mut acc = 0.0f32;
        for &(k, v) in &taps {
            if k > n {
                break;
            }
            acc += x[n - k] * v;
        }
        *out = acc;
    }
    y
}

/// Scale-invariant signal-to-distortion ratio in dB.
pub fn si_sdr(reference: &[f32], estimate: &[f32]) -> f32 {
    let n = reference.len().min(estimate.len());
    let (r, e) = (&reference[..n], &estimate[..n]);
    let dot: f64 = r.iter().zip(e).map(|(a, b)| *a as f64 * *b as f64).sum();
    let rr: f64 = r.iter().map(|a| *a as f64 * *a as f64).sum();
    let scale = dot / rr.max(1e-20);
    let mut signal = 0.0f64;
    let mut noise = 0.0f64;
    for (a, b) in r.iter().zip(e) {
        let s = scale * *a as f64;
        signal += s * s;
        noise += (*b as f64 - s) * (*b as f64 - s);
    }
    (10.0 * (signal / noise.max(1e-20)).log10()) as f32
}

/// Run `input` through the pipeline. The returned audio is aligned with the input (the
/// pipeline's delay is removed), and there is one `FrameInfo` per processed frame.
pub fn run(pipeline: &mut VoicePipeline, input: &[f32], reference: Option<&[f32]>) -> (Vec<f32>, Vec<FrameInfo>) {
    let latency = pipeline.latency_samples();
    let n = input.len();
    let mut x = input.to_vec();
    x.resize((n + latency).div_ceil(FRAME_SIZE) * FRAME_SIZE, 0.0);
    let mut y = vec![0.0f32; x.len()];
    let mut infos = Vec::new();
    let mut far = vec![0.0f32; FRAME_SIZE];
    for (i, (inp, out)) in x.chunks_exact(FRAME_SIZE).zip(y.chunks_exact_mut(FRAME_SIZE)).enumerate() {
        if let Some(reference) = reference {
            far.fill(0.0);
            let start = i * FRAME_SIZE;
            if start < reference.len() {
                let end = (start + FRAME_SIZE).min(reference.len());
                far[..end - start].copy_from_slice(&reference[start..end]);
            }
            pipeline.process_reference(&far).unwrap();
        }
        infos.push(pipeline.process(inp, out).unwrap());
    }
    (y[latency..latency + n].to_vec(), infos)
}

/// Seconds to a sample index.
pub fn at(seconds: f32) -> usize {
    (seconds * FS as f32) as usize
}

/// Index where the last loud part of `x` ends: the end of the last 10 ms block whose level is
/// within 20 dB of the signal's active level.
pub fn end_of_sound(x: &[f32]) -> usize {
    let threshold = 10f32.powf((active_level_db(x) - 20.0) / 10.0);
    let last = x.chunks(480).rposition(|c| c.iter().map(|v| v * v).sum::<f32>() / c.len() as f32 > threshold);
    last.map_or(0, |i| ((i + 1) * 480).min(x.len()))
}
