//! Target-speaker neural background voice isolation (VoxLock) and optional high-resolution
//! noise suppressor asset resolution (`dpdfnet8-48khz-hr`).
//!
//! [`VoxLockIsolator`] wraps `sherpa-onnx`'s streaming [`OnlineSpeechDenoiser`] running
//! Arbaz Siddiqui's Apache-2.0 VoxLock model (`voxlock-int8`), preserving full-band 48 kHz
//! brilliance above 7.2 kHz via a time-aligned high-band side-chain gated by the target
//! speaker's survival ratio. When the user has enrolled a Personal Voice Profile
//! (`voice/sample.wav`), VoxLock locks onto their voice from frame 1; otherwise it
//! auto-enrolls from the first ~3 seconds of speech.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread::{self, JoinHandle};

use anyhow::{anyhow, bail, Result};
use sherpa_onnx::{
    OfflineSpeechDenoiserModelConfig, OfflineSpeechDenoiserVoxLockModelConfig,
    OnlineSpeechDenoiser, OnlineSpeechDenoiserConfig,
};
use tacet_core::dsp::biquad::Biquad;
use tacet_core::dsp::resample::{Quality, Resampler};
use tacet_core::ns::VoiceIsolator;
use tacet_core::{FRAME_SIZE, SAMPLE_RATE};

use crate::models::{find_file, need_file, ModelStore};

const VOXLOCK_SR: u32 = 16_000;
const FRAME_16K: usize = 160; // 10 ms at 16 kHz
/// Batch 8 frames (80 ms = 10 VoxLock hops of 128 samples) per ONNX call.
/// VoxLock's cross-attention over the 3 s enrollment profile has a ~20 ms fixed per-call
/// cost; batching 80 ms amortises that cost so real-time factor drops from ~1.14 to ~0.35
/// while running asynchronously on a dedicated worker thread so the 10 ms audio callback
/// never blocks or glitches.
const CHUNK_16K: usize = 1280;
/// Mean power below which a frame counts as digital silence (-100 dBFS).
const SILENCE_POWER: f32 = 1e-10;
/// Wait 1.0 s of digital silence before sleeping so all buffered audio (144.5 ms) and
/// VoxLock's internal 24 ms STFT window have fully drained cleanly.
const SILENT_FRAMES_BEFORE_SLEEP: usize = 100;

enum WorkerReq {
    Process(Vec<f32>),
    Reset,
}

enum WorkerResp {
    Processed(Vec<f32>),
    ResetDone,
}

/// Locate the installed `dpdfnet8-48khz-hr` ONNX file, if present in the model store.
pub fn dpdfnet8_path(store: &ModelStore) -> Option<PathBuf> {
    let dir = store.installed("dpdfnet8-48khz-hr").ok()?;
    find_file(&dir, |n| n.ends_with(".onnx"))
}

/// Locate the installed `voxlock-int8` model directory, if present in the model store.
pub fn voxlock_dir(store: &ModelStore) -> Option<PathBuf> {
    store.installed("voxlock-int8").ok()
}

/// Full-band 48 kHz streaming target-speaker voice isolator backed by VoxLock (16 kHz core +
/// time-aligned 7.2–24 kHz brilliance restoration), with an asynchronous inference worker so
/// the real-time 10 ms audio thread never stalls on ONNX execution.
pub struct VoxLockIsolator {
    req_tx: Option<Sender<WorkerReq>>,
    resp_rx: Receiver<WorkerResp>,
    worker: Option<JoinHandle<()>>,
    in_flight: usize,
    /// True once at least one chunk has been submitted since creation / `denoiser.reset()`.
    denoiser_primed: bool,
    enrolled: bool,
    down: Resampler,
    up: Resampler,
    in16_q: VecDeque<f32>,
    out16_q: VecDeque<f32>,
    out48_q: VecDeque<f32>,
    scratch16: Vec<f32>,
    scratch48: Vec<f32>,

    dry_ring: VecDeque<f32>,
    dry_frame: Vec<f32>,
    hf_frame: Vec<f32>,
    lf_frame: Vec<f32>,
    hf_hp1: Biquad,
    hf_hp2: Biquad,
    lf_lp1: Biquad,
    lf_lp2: Biquad,
    hf_gain: f32,
    mix: f32,
    silent_frames: usize,
    asleep: bool,
}

impl Drop for VoxLockIsolator {
    fn drop(&mut self) {
        self.req_tx.take();
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

impl VoxLockIsolator {
    /// Total constant streaming latency in 48 kHz samples:
    /// - `OUT16_PRIME = 2304` @ 16 kHz (80 ms chunk + 24 ms STFT priming + 40 ms async worker window) -> 6912 samples
    /// - 48->16 + 16->48 resamplers (`Quality::Fast`) -> 24 samples
    /// Total = 6936 samples (144.5 ms), verified to the exact sample by unit test.
    pub const LATENCY_SAMPLES: usize = Self::OUT16_PRIME * 3 + 24;
    /// Initial 16 kHz output queue priming: 80 ms chunk + 24 ms VoxLock STFT priming (384)
    /// + 40 ms steady-state async worker compute headroom (640) = 2304 samples.
    const OUT16_PRIME: usize = CHUNK_16K + 384 + 640;
    /// Fine 48 kHz output alignment pad so measured lag equals `LATENCY_SAMPLES`.
    const OUT48_ALIGN_PAD: usize = 0;

    /// Load VoxLock from the model store, optionally locking onto an enrolled voice sample WAV.
    pub fn load(store: &ModelStore, voice_sample: Option<&Path>) -> Result<Self> {
        let dir = store.installed("voxlock-int8")?;
        Self::from_dir(&dir, voice_sample)
    }

    /// Load VoxLock from an unpacked model directory (`enroll.onnx` + `chunk_int8.onnx` or `chunk.onnx`).
    pub fn from_dir(dir: &Path, voice_sample: Option<&Path>) -> Result<Self> {
        let enroll_model = need_file(dir, "VoxLock enroll model", |n| {
            n.starts_with("enroll") && n.ends_with(".onnx")
        })?;
        let chunk_model = need_file(dir, "VoxLock chunk model", |n| {
            n.starts_with("chunk") && n.ends_with(".onnx")
        })?;
        let sample_str = voice_sample
            .filter(|p| p.is_file())
            .map(|p| p.to_string_lossy().into_owned());
        let enrolled = sample_str.is_some();

        // Use half of logical cores (clamped 2..=6) so VoxLock runs well faster than real time
        // (~0.35 RTF) without starving video-call apps or other audio routes.
        let threads = std::thread::available_parallelism()
            .map(|n| (n.get() / 2).clamp(2, 6) as i32)
            .unwrap_or(4);
        let cfg = OnlineSpeechDenoiserConfig {
            model: OfflineSpeechDenoiserModelConfig {
                voxlock: OfflineSpeechDenoiserVoxLockModelConfig {
                    enroll_model: Some(enroll_model),
                    chunk_model: Some(chunk_model),
                    voice_sample: sample_str,
                },
                num_threads: threads,
                debug: false,
                provider: Some("cpu".to_string()),
                ..Default::default()
            },
        };
        let denoiser = OnlineSpeechDenoiser::create(&cfg)
            .ok_or_else(|| anyhow!("Could not load VoxLock model from {}", dir.display()))?;
        if denoiser.sample_rate() as u32 != VOXLOCK_SR {
            bail!(
                "unexpected VoxLock sample rate {} (expected {VOXLOCK_SR})",
                denoiser.sample_rate()
            );
        }

        let (req_tx, req_rx) = mpsc::channel::<WorkerReq>();
        let (resp_tx, resp_rx) = mpsc::channel::<WorkerResp>();
        let worker = thread::Builder::new()
            .name("tacet-voxlock".into())
            .spawn(move || {
                while let Ok(msg) = req_rx.recv() {
                    match msg {
                        WorkerReq::Process(chunk) => {
                            let denoised = denoiser.run(&chunk, VOXLOCK_SR as i32);
                            if resp_tx.send(WorkerResp::Processed(denoised.samples)).is_err() {
                                break;
                            }
                        }
                        WorkerReq::Reset => {
                            denoiser.reset();
                            if resp_tx.send(WorkerResp::ResetDone).is_err() {
                                break;
                            }
                        }
                    }
                }
            })
            .map_err(|e| anyhow!("spawning VoxLock worker thread: {e}"))?;

        let mut out16_q = VecDeque::with_capacity(Self::OUT16_PRIME + CHUNK_16K * 2);
        out16_q.resize(Self::OUT16_PRIME, 0.0);
        let mut out48_q = VecDeque::with_capacity(FRAME_SIZE * 4);
        out48_q.resize(Self::OUT48_ALIGN_PAD, 0.0);
        let mut dry_ring = VecDeque::with_capacity(Self::LATENCY_SAMPLES + FRAME_SIZE);
        dry_ring.resize(Self::LATENCY_SAMPLES, 0.0);

        let sr = SAMPLE_RATE as f32;
        Ok(Self {
            req_tx: Some(req_tx),
            resp_rx,
            worker: Some(worker),
            in_flight: 0,
            denoiser_primed: false,
            enrolled,
            down: Resampler::new(SAMPLE_RATE, VOXLOCK_SR, Quality::Fast),
            up: Resampler::new(VOXLOCK_SR, SAMPLE_RATE, Quality::Fast),
            in16_q: VecDeque::with_capacity(CHUNK_16K * 2),
            out16_q,
            out48_q,
            scratch16: Vec::with_capacity(FRAME_16K + 32),
            scratch48: Vec::with_capacity(FRAME_SIZE + 64),
            dry_ring,
            dry_frame: vec![0.0; FRAME_SIZE],
            hf_frame: vec![0.0; FRAME_SIZE],
            lf_frame: vec![0.0; FRAME_SIZE],
            hf_hp1: Biquad::high_pass(sr, 7200.0, std::f32::consts::FRAC_1_SQRT_2),
            hf_hp2: Biquad::high_pass(sr, 7200.0, std::f32::consts::FRAC_1_SQRT_2),
            lf_lp1: Biquad::low_pass(sr, 7200.0, std::f32::consts::FRAC_1_SQRT_2),
            lf_lp2: Biquad::low_pass(sr, 7200.0, std::f32::consts::FRAC_1_SQRT_2),
            hf_gain: 1.0,
            mix: 1.0,
            silent_frames: 0,
            asleep: false,
        })
    }

    /// Whether this isolator was initialized with an explicit personal voice sample.
    pub fn is_enrolled(&self) -> bool {
        self.enrolled
    }

    fn drain_ready(&mut self) {
        while let Ok(resp) = self.resp_rx.try_recv() {
            if let WorkerResp::Processed(samples) = resp {
                self.in_flight = self.in_flight.saturating_sub(1);
                self.out16_q.extend(samples);
            }
        }
    }

    fn drain_all_in_flight(&mut self) {
        while self.in_flight > 0 {
            match self.resp_rx.recv() {
                Ok(WorkerResp::Processed(_)) => self.in_flight -= 1,
                Ok(WorkerResp::ResetDone) => {}
                Err(_) => {
                    self.in_flight = 0;
                    break;
                }
            }
        }
    }

    fn reset_queues(&mut self, prime_16k: usize) {
        self.drain_all_in_flight();
        self.down.reset();
        self.up.reset();
        self.in16_q.clear();
        self.out16_q.clear();
        self.out16_q.resize(prime_16k, 0.0);
        self.out48_q.clear();
        self.out48_q.resize(Self::OUT48_ALIGN_PAD, 0.0);
    }

    fn reset_worker(&mut self) {
        self.drain_all_in_flight();
        if let Some(tx) = &self.req_tx {
            if tx.send(WorkerReq::Reset).is_ok() {
                while let Ok(resp) = self.resp_rx.recv() {
                    if matches!(resp, WorkerResp::ResetDone) {
                        break;
                    }
                }
            }
        }
        self.denoiser_primed = false;
    }
}

impl VoiceIsolator for VoxLockIsolator {
    fn latency_samples(&self) -> usize {
        Self::LATENCY_SAMPLES
    }

    fn name(&self) -> &'static str {
        if self.enrolled {
            "VoxLock (Personal Voice Profile)"
        } else {
            "VoxLock (Auto-Lock)"
        }
    }

    fn reset(&mut self) {
        self.reset_worker();
        self.reset_queues(Self::OUT16_PRIME);
        self.dry_ring.clear();
        self.dry_ring.resize(Self::LATENCY_SAMPLES, 0.0);
        self.hf_hp1.reset();
        self.hf_hp2.reset();
        self.lf_lp1.reset();
        self.lf_lp2.reset();
        self.hf_gain = 1.0;
        self.mix = 1.0;
        self.silent_frames = 0;
        self.asleep = false;
    }

    fn process_frame(&mut self, input: &[f32], output: &mut [f32], strength: f32) -> Result<()> {
        if input.len() != FRAME_SIZE || output.len() != FRAME_SIZE {
            bail!("VoxLockIsolator expects {FRAME_SIZE}-sample frames");
        }
        let target_mix = strength.clamp(0.0, 1.0);
        let prev_mix = self.mix;
        let next_mix = prev_mix + (target_mix - prev_mix) * 0.25;
        self.mix = if (next_mix - target_mix).abs() < 1e-4 { target_mix } else { next_mix };

        // Exact latency-aligned dry delay line.
        self.dry_ring.extend(input.iter().copied());
        for slot in self.dry_frame.iter_mut() {
            *slot = self.dry_ring.pop_front().unwrap_or(0.0);
        }

        let power = input.iter().map(|v| v * v).sum::<f32>() / FRAME_SIZE as f32;
        if power < SILENCE_POWER {
            self.silent_frames = self.silent_frames.saturating_add(1);
        } else {
            self.silent_frames = 0;
        }
        let sleep_now = self.silent_frames > SILENT_FRAMES_BEFORE_SLEEP || (target_mix <= 0.0 && self.mix < 1e-4);
        if sleep_now {
            if !self.asleep {
                if self.enrolled {
                    // Enrolled mode keeps the speaker embedding across `reset()`, so resetting
                    // the STFT/LSTM state guarantees zero phase drift on wake-up.
                    self.reset_worker();
                    self.reset_queues(Self::OUT16_PRIME);
                } else {
                    // Auto-Lock must preserve its learned speaker embedding across pauses.
                    // Because an already-primed VoxLock STFT emits 384 internal delay samples
                    // on the first wake chunk, subtract 384 from `OUT16_PRIME` to keep exact
                    // `LATENCY_SAMPLES` alignment without drifting by +24 ms.
                    let prime = if self.denoiser_primed { Self::OUT16_PRIME - 384 } else { Self::OUT16_PRIME };
                    self.reset_queues(prime);
                }
                self.asleep = true;
            }
            if target_mix <= 0.0 && self.mix < 1e-4 {
                output.copy_from_slice(&self.dry_frame);
            } else {
                output.fill(0.0);
            }
            // Keep HF/LF filters warm on dry signal.
            self.hf_frame.copy_from_slice(&self.dry_frame);
            self.hf_hp1.process(&mut self.hf_frame);
            self.hf_hp2.process(&mut self.hf_frame);
            self.lf_frame.copy_from_slice(&self.dry_frame);
            self.lf_lp1.process(&mut self.lf_frame);
            self.lf_lp2.process(&mut self.lf_frame);
            self.hf_gain = 1.0;
            return Ok(());
        }
        self.asleep = false;

        // Collect any completed chunks from the background worker without blocking.
        self.drain_ready();

        // Downsample 48 kHz -> 16 kHz and submit 80 ms chunks asynchronously to the worker.
        self.scratch16.clear();
        self.down.process(input, &mut self.scratch16);
        self.in16_q.extend(self.scratch16.iter().copied());

        while self.in16_q.len() >= CHUNK_16K {
            let mut chunk = Vec::with_capacity(CHUNK_16K);
            for _ in 0..CHUNK_16K {
                chunk.push(self.in16_q.pop_front().unwrap_or(0.0));
            }
            if let Some(tx) = &self.req_tx {
                tx.send(WorkerReq::Process(chunk))
                    .map_err(|_| anyhow!("VoxLock worker thread exited unexpectedly"))?;
                self.in_flight += 1;
                self.denoiser_primed = true;
            }
        }

        // Wait only if the output queue does not yet hold 10 ms (happens in offline batch
        // mode running faster than real time; in live 10 ms real-time calls the worker
        // finishes ~10–15 ms before the 40 ms headroom runs out).
        while self.out16_q.len() < FRAME_16K && self.in_flight > 0 {
            match self.resp_rx.recv() {
                Ok(WorkerResp::Processed(samples)) => {
                    self.in_flight -= 1;
                    self.out16_q.extend(samples);
                }
                Ok(WorkerResp::ResetDone) => {}
                Err(_) => bail!("VoxLock worker thread disconnected"),
            }
        }

        // Pull 10 ms @ 16 kHz and upsample back to 48 kHz.
        self.scratch16.clear();
        for _ in 0..FRAME_16K {
            self.scratch16.push(self.out16_q.pop_front().unwrap_or(0.0));
        }
        self.scratch48.clear();
        self.up.process(&self.scratch16, &mut self.scratch48);
        self.out48_q.extend(self.scratch48.iter().copied());

        // High-band (7.2–24 kHz) side-chain gated by 0–7.2 kHz survival ratio.
        self.hf_frame.copy_from_slice(&self.dry_frame);
        self.hf_hp1.process(&mut self.hf_frame);
        self.hf_hp2.process(&mut self.hf_frame);

        self.lf_frame.copy_from_slice(&self.dry_frame);
        self.lf_lp1.process(&mut self.lf_frame);
        self.lf_lp2.process(&mut self.lf_frame);

        let mut dry_lf_e = 0.0f32;
        let mut vl_e = 0.0f32;
        for i in 0..FRAME_SIZE {
            let v = self.out48_q.pop_front().unwrap_or(0.0);
            output[i] = v;
            dry_lf_e += self.lf_frame[i] * self.lf_frame[i];
            vl_e += v * v;
        }
        let ratio = if dry_lf_e > 1e-12 {
            (vl_e / dry_lf_e).sqrt().clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.hf_gain = if ratio > self.hf_gain {
            ratio
        } else {
            self.hf_gain + (ratio - self.hf_gain) * 0.4
        };

        let step = (self.mix - prev_mix) / FRAME_SIZE as f32;
        let mut m = prev_mix;
        let hfg = self.hf_gain;
        for i in 0..FRAME_SIZE {
            m += step;
            let fullband = output[i] + self.hf_frame[i] * hfg;
            output[i] = fullband * m + self.dry_frame[i] * (1.0 - m);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn voxlock_streaming_latency_and_isolation() {
        let dir = match std::env::var("TACET_TEST_VOXLOCK_DIR") {
            Ok(d) => PathBuf::from(d),
            Err(_) => {
                let store = ModelStore::standard();
                match voxlock_dir(&store) {
                    Some(d) => d,
                    None => return, // skip when model not installed locally
                }
            }
        };
        let talker_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../tacet-core/tests/assets/talker_a.wav");
        let mut r = hound::WavReader::open(&talker_path).unwrap();
        let rate = r.spec().sample_rate;
        let raw: Vec<f32> = r.samples::<i16>().map(|s| s.unwrap() as f32 / 32768.0).collect();
        let speech = tacet_core::dsp::resample::resample_all(&raw, rate, SAMPLE_RATE, Quality::Best);

        let mut iso = VoxLockIsolator::from_dir(&dir, Some(&talker_path)).unwrap();
        assert!(iso.is_enrolled());
        let n = (speech.len() / FRAME_SIZE) * FRAME_SIZE;
        let mut out = vec![0.0f32; n];
        for (inp, o) in speech[..n].chunks_exact(FRAME_SIZE).zip(out.chunks_exact_mut(FRAME_SIZE)) {
            iso.process_frame(inp, o, 1.0).unwrap();
        }
        // Measure exact cross-correlation lag in 0..9000 samples.
        let search = 9000usize;
        let seg_start = SAMPLE_RATE as usize; // skip initial transient
        let seg_len = (n - seg_start - search).min(SAMPLE_RATE as usize * 3);
        let mut best_lag = 0usize;
        let mut best_corr = f64::NEG_INFINITY;
        for lag in 0..search {
            let mut dot = 0.0f64;
            for i in 0..seg_len {
                dot += speech[seg_start + i] as f64 * out[seg_start + i + lag] as f64;
            }
            if dot.abs() > best_corr {
                best_corr = dot.abs();
                best_lag = lag;
            }
        }
        println!("Measured VoxLockIsolator lag: {best_lag} samples (expected {})", VoxLockIsolator::LATENCY_SAMPLES);
        assert!(
            best_lag.abs_diff(VoxLockIsolator::LATENCY_SAMPLES) <= 4,
            "lag {best_lag} != expected {}",
            VoxLockIsolator::LATENCY_SAMPLES
        );

        // Verify waking from digital-silence sleep preserves exact sample latency (no +24 ms drift).
        let silence = [0.0f32; FRAME_SIZE];
        let mut scratch_out = [0.0f32; FRAME_SIZE];
        for _ in 0..(SILENT_FRAMES_BEFORE_SLEEP + 20) {
            iso.process_frame(&silence, &mut scratch_out, 1.0).unwrap();
        }
        assert!(iso.asleep);
        let wake_n = (SAMPLE_RATE as usize * 3 / FRAME_SIZE) * FRAME_SIZE;
        let mut wake_out = vec![0.0f32; wake_n];
        for (inp, o) in speech[..wake_n].chunks_exact(FRAME_SIZE).zip(wake_out.chunks_exact_mut(FRAME_SIZE)) {
            iso.process_frame(inp, o, 1.0).unwrap();
        }
        let wake_start = SAMPLE_RATE as usize / 2;
        let wake_len = wake_n - wake_start - search;
        let mut wake_lag = 0usize;
        let mut wake_corr = f64::NEG_INFINITY;
        for lag in (VoxLockIsolator::LATENCY_SAMPLES - 2000)..(VoxLockIsolator::LATENCY_SAMPLES + 2000).min(search) {
            let mut dot = 0.0f64;
            for i in 0..wake_len {
                dot += speech[wake_start + i] as f64 * wake_out[wake_start + i + lag] as f64;
            }
            if dot.abs() > wake_corr {
                wake_corr = dot.abs();
                wake_lag = lag;
            }
        }
        assert!(
            wake_lag.abs_diff(VoxLockIsolator::LATENCY_SAMPLES) <= 4,
            "wake-from-sleep lag {wake_lag} != expected {}",
            VoxLockIsolator::LATENCY_SAMPLES
        );

        // Now verify background-speaker suppression: feed an unenrolled speaker (`talker_b`)
        // to the isolator locked onto `talker_a` and confirm strong attenuation (> 14 dB).
        let other_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../tacet-core/tests/assets/talker_b.wav");
        let mut r2 = hound::WavReader::open(&other_path).unwrap();
        let rate2 = r2.spec().sample_rate;
        let raw2: Vec<f32> = r2.samples::<i16>().map(|s| s.unwrap() as f32 / 32768.0).collect();
        let other = tacet_core::dsp::resample::resample_all(&raw2, rate2, SAMPLE_RATE, Quality::Best);
        iso.reset();
        let n2 = (other.len() / FRAME_SIZE) * FRAME_SIZE;
        let mut out2 = vec![0.0f32; n2];
        for (inp, o) in other[..n2].chunks_exact(FRAME_SIZE).zip(out2.chunks_exact_mut(FRAME_SIZE)) {
            iso.process_frame(inp, o, 1.0).unwrap();
        }
        let rms = |xs: &[f32]| (xs.iter().map(|v| v * v).sum::<f32>() / xs.len().max(1) as f32).sqrt();
        let start = SAMPLE_RATE as usize;
        let end = n2 - best_lag - 1000;
        let in_db = 20.0 * rms(&other[start..end]).max(1e-10).log10();
        let out_db = 20.0 * rms(&out2[start + best_lag..end + best_lag]).max(1e-10).log10();
        let atten = in_db - out_db;
        println!("VoxLock background speaker attenuation: {atten:.1} dB ({in_db:.1} -> {out_db:.1} dBFS)");
        assert!(atten > 14.0, "VoxLock only attenuated background talker by {atten:.1} dB");
    }
}
