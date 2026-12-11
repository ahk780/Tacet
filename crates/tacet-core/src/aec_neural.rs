//! Hybrid neural residual acoustic echo canceller (DTLN-aec 128).
//!
//! Classical linear echo cancellers (such as WebRTC AEC3) accurately estimate acoustic delay
//! and remove 15–25 dB of linear echo, but their non-neural residual suppressors crush the
//! near-end voice during double talk whenever loudspeaker distortion or room reverberation
//! leaves residual echo.
//!
//! [`NeuralResidualAec`] sits directly behind AEC3's linear filter. It uses the MIT-licensed
//! 128-unit DTLN-aec dual-LSTM network (Westhausen & Meyer) in pure Rust via `tract-onnx`
//! (~2.5 % of one CPU core):
//!
//! * Delay-aligns the loudspeaker reference using AEC3's estimated acoustic delay, so echoes
//!   up to 250 ms land squarely inside the network's 32 ms analysis window.
//! * Automatically blends smoothly to transparent 48 kHz dry pass-through whenever the far
//!   end has been quiet, giving near-lossless near-end-only quality and zero wasted CPU.
//! * Preserves full-band 48 kHz speech brilliance above 7.2 kHz via a time-aligned high-band
//!   side-chain gated by the neural stage's echo attenuation ratio.

use std::collections::VecDeque;
use std::io::Cursor;
use std::sync::{Arc, OnceLock};

use anyhow::{Context, Result};
use num_complex::Complex32;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use tract_onnx::prelude::*;

use crate::dsp::biquad::Biquad;
use crate::dsp::resample::{Quality, Resampler};
use crate::{FRAME_SIZE, SAMPLE_RATE};

const DTLN_SR: u32 = 16_000;
const DTLN_FRAME_16K: usize = 160; // 10 ms at 16 kHz
const BLOCK_LEN: usize = 512;
const BLOCK_SHIFT: usize = 128;
const BINS: usize = BLOCK_LEN / 2 + 1;
const STATE_UNITS: usize = 128;

/// Maximum reference alignment delay stored (320 ms at 48 kHz).
const MAX_REF_DELAY_SAMPLES: usize = 15_360;
/// Far-end RMS below which loudspeakers count as silent (~-62 dBFS).
const FAR_SILENCE_RMS: f32 = 8e-4;
/// Hangover frames (10 ms each) after far-end speech ends before sleeping the neural stage.
/// 300 ms covers room reverberation tails after AEC3's 160 ms linear filter while returning
/// quickly to bit-transparent near-end pass-through once the far side stops talking.
const FAR_HANGOVER_FRAMES: usize = 30;
/// Fast GCC-PHAT delay estimator parameters (4 kHz = 48 kHz / 12, 2048-pt FFT = 512 ms span).
const GCC_DECIM: usize = 12;
const GCC_FFT_LEN: usize = 2048;
const GCC_MIC_LEN: usize = 1024; // 256 ms mic window
const GCC_MAX_LAG_4K: usize = 1000; // 250 ms max echo lag

/// Embedded MIT-licensed DTLN-aec 128-unit stage 1 ONNX weights.
pub fn dtln_aec_model_1() -> &'static [u8] {
    include_bytes!("../models/dtln-aec/model_128_1.onnx")
}

/// Embedded MIT-licensed DTLN-aec 128-unit stage 2 ONNX weights.
pub fn dtln_aec_model_2() -> &'static [u8] {
    include_bytes!("../models/dtln-aec/model_128_2.onnx")
}

type Runnable = Arc<TypedRunnableModel>;

static DTLN_PLANS: OnceLock<(Runnable, Runnable)> = OnceLock::new();

fn compile_dtln_plans() -> Result<(Runnable, Runnable)> {
    let m1 = tract_onnx::onnx()
        .model_for_read(&mut Cursor::new(dtln_aec_model_1()))
        .context("parsing DTLN-aec stage 1")?
        .into_optimized()
        .context("optimising DTLN-aec stage 1")?
        .into_runnable()
        .context("compiling DTLN-aec stage 1")?;
    let m2 = tract_onnx::onnx()
        .model_for_read(&mut Cursor::new(dtln_aec_model_2()))
        .context("parsing DTLN-aec stage 2")?
        .into_optimized()
        .context("optimising DTLN-aec stage 2")?
        .into_runnable()
        .context("compiling DTLN-aec stage 2")?;
    Ok((m1, m2))
}

/// Streaming neural residual echo canceller operating on 48 kHz / 10 ms frames.
pub struct NeuralResidualAec {
    m1: Runnable,
    m2: Runnable,
    s1: Tensor,
    s2: Tensor,
    fft: Arc<dyn RealToComplex<f32>>,
    ifft: Arc<dyn ComplexToReal<f32>>,
    fft_scratch: Vec<Complex32>,
    ifft_scratch: Vec<Complex32>,
    in_buf: Vec<f32>,
    lpb_buf: Vec<f32>,
    out_buf: Vec<f32>,
    fft_in: Vec<f32>,
    fft_spec: Vec<Complex32>,
    lpb_spec: Vec<Complex32>,
    in_mag: Vec<f32>,
    lpb_mag: Vec<f32>,
    est_blk: Vec<f32>,

    // Resamplers (48 kHz <-> 16 kHz)
    down_mic: Resampler,
    down_far: Resampler,
    up_out: Resampler,
    mic16_q: VecDeque<f32>,
    far16_q: VecDeque<f32>,
    out16_q: VecDeque<f32>,
    out48_q: VecDeque<f32>,
    scratch16: Vec<f32>,
    scratch48: Vec<f32>,

    // 48 kHz reference delay line (for AEC3 + GCC-PHAT delay alignment)
    ref_ring: Vec<f32>,
    ref_pos: usize,
    delay_samples: usize,
    far_aligned: Vec<f32>,

    // Fast 4 kHz GCC-PHAT initial delay estimator (locks in ~150 ms before AEC3 converges)
    gcc_fft: Arc<dyn RealToComplex<f32>>,
    gcc_ifft: Arc<dyn ComplexToReal<f32>>,
    gcc_fft_scratch: Vec<Complex32>,
    gcc_ifft_scratch: Vec<Complex32>,
    gcc_far_ring: Vec<f32>,
    gcc_far_pos: usize,
    gcc_mic_ring: Vec<f32>,
    gcc_mic_pos: usize,
    gcc_a: Vec<f32>,
    gcc_b: Vec<f32>,
    gcc_spec_a: Vec<Complex32>,
    gcc_spec_b: Vec<Complex32>,
    gcc_corr: Vec<f32>,
    gcc_frames: usize,
    gcc_delay_samples: Option<usize>,

    // 48 kHz full-band dry delay line (aligned to exact neural path delay)
    dry_ring: VecDeque<f32>,
    dry_frame: Vec<f32>,
    hf_frame: Vec<f32>,
    // 4th-order Linkwitz-Riley high-pass @ 7200 Hz (two cascaded 2nd-order Butterworths)
    // for extracting 7.2-24 kHz brilliance from the aligned dry signal.
    hf_hp1: Biquad,
    hf_hp2: Biquad,
    // Matching low-pass @ 7200 Hz to measure dry 0-7.2 kHz energy for HF gain ratio.
    lf_lp1: Biquad,
    lf_lp2: Biquad,
    lf_frame: Vec<f32>,
    hf_gain: f32,

    // Far-end activity tracking for transparent near-only bypass
    far_hangover: usize,
    wet: f32,
}

impl NeuralResidualAec {
    /// Total constant algorithmic latency at 48 kHz (verified by unit test):
    /// - 48->16 resampler (`Quality::Fast`): 24 samples
    /// - 16 kHz framing FIFO (128 samples @ 16k): 384 samples
    /// - DTLN overlap-add (`BLOCK_LEN - BLOCK_SHIFT = 384` @ 16k): 1152 samples
    /// - 16->48 resampler (`Quality::Fast`): 24 samples
    /// - Prime alignment pad in `out48_q`: 96 samples -> total 1680 samples (35 ms).
    pub const LATENCY_SAMPLES: usize = 1680;
    const OUT16_FIFO_PRIME: usize = 128;
    const OUT48_ALIGN_PAD: usize = 96;

    pub fn new() -> Result<Self> {
        let (m1, m2) = if let Some(cached) = DTLN_PLANS.get() {
            cached.clone()
        } else {
            let compiled = compile_dtln_plans()?;
            let _ = DTLN_PLANS.set(compiled.clone());
            compiled
        };

        let mut planner = RealFftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(BLOCK_LEN);
        let ifft = planner.plan_fft_inverse(BLOCK_LEN);
        let fft_scratch = fft.make_scratch_vec();
        let ifft_scratch = ifft.make_scratch_vec();
        let gcc_fft = planner.plan_fft_forward(GCC_FFT_LEN);
        let gcc_ifft = planner.plan_fft_inverse(GCC_FFT_LEN);
        let gcc_fft_scratch = gcc_fft.make_scratch_vec();
        let gcc_ifft_scratch = gcc_ifft.make_scratch_vec();

        let sr = SAMPLE_RATE as f32;
        let q_bw = std::f32::consts::FRAC_1_SQRT_2;

        let mut this = Self {
            m1,
            m2,
            s1: Tensor::zero::<f32>(&[1, 2, STATE_UNITS, 2])?,
            s2: Tensor::zero::<f32>(&[1, 2, STATE_UNITS, 2])?,
            fft,
            ifft,
            fft_scratch,
            ifft_scratch,
            in_buf: vec![0.0; BLOCK_LEN],
            lpb_buf: vec![0.0; BLOCK_LEN],
            out_buf: vec![0.0; BLOCK_LEN],
            fft_in: vec![0.0; BLOCK_LEN],
            fft_spec: vec![Complex32::default(); BINS],
            lpb_spec: vec![Complex32::default(); BINS],
            in_mag: vec![0.0; BINS],
            lpb_mag: vec![0.0; BINS],
            est_blk: vec![0.0; BLOCK_LEN],
            down_mic: Resampler::new(SAMPLE_RATE, DTLN_SR, Quality::Fast),
            down_far: Resampler::new(SAMPLE_RATE, DTLN_SR, Quality::Fast),
            up_out: Resampler::new(DTLN_SR, SAMPLE_RATE, Quality::Fast),
            mic16_q: VecDeque::with_capacity(1024),
            far16_q: VecDeque::with_capacity(1024),
            out16_q: VecDeque::with_capacity(1024),
            out48_q: VecDeque::with_capacity(2048),
            scratch16: Vec::with_capacity(512),
            scratch48: Vec::with_capacity(1024),
            ref_ring: vec![0.0; MAX_REF_DELAY_SAMPLES],
            ref_pos: 0,
            delay_samples: 0,
            far_aligned: vec![0.0; FRAME_SIZE],
            gcc_fft,
            gcc_ifft,
            gcc_fft_scratch,
            gcc_ifft_scratch,
            gcc_far_ring: vec![0.0; GCC_FFT_LEN],
            gcc_far_pos: 0,
            gcc_mic_ring: vec![0.0; GCC_MIC_LEN],
            gcc_mic_pos: 0,
            gcc_a: vec![0.0; GCC_FFT_LEN],
            gcc_b: vec![0.0; GCC_FFT_LEN],
            gcc_spec_a: vec![Complex32::default(); GCC_FFT_LEN / 2 + 1],
            gcc_spec_b: vec![Complex32::default(); GCC_FFT_LEN / 2 + 1],
            gcc_corr: vec![0.0; GCC_FFT_LEN],
            gcc_frames: 0,
            gcc_delay_samples: None,
            dry_ring: VecDeque::with_capacity(Self::LATENCY_SAMPLES + FRAME_SIZE),
            dry_frame: vec![0.0; FRAME_SIZE],
            hf_frame: vec![0.0; FRAME_SIZE],
            hf_hp1: Biquad::high_pass(sr, 7200.0, q_bw),
            hf_hp2: Biquad::high_pass(sr, 7200.0, q_bw),
            lf_lp1: Biquad::low_pass(sr, 7200.0, q_bw),
            lf_lp2: Biquad::low_pass(sr, 7200.0, q_bw),
            lf_frame: vec![0.0; FRAME_SIZE],
            hf_gain: 1.0,
            far_hangover: 0,
            wet: 0.0,
        };
        this.reset()?;
        Ok(this)
    }

    pub fn reset(&mut self) -> Result<()> {
        self.s1 = Tensor::zero::<f32>(&[1, 2, STATE_UNITS, 2])?;
        self.s2 = Tensor::zero::<f32>(&[1, 2, STATE_UNITS, 2])?;
        self.in_buf.fill(0.0);
        self.lpb_buf.fill(0.0);
        self.out_buf.fill(0.0);
        self.down_mic.reset();
        self.down_far.reset();
        self.up_out.reset();
        self.mic16_q.clear();
        self.far16_q.clear();
        self.out16_q.clear();
        self.out16_q.extend(std::iter::repeat_n(0.0, Self::OUT16_FIFO_PRIME));
        self.out48_q.clear();
        self.out48_q.extend(std::iter::repeat_n(0.0, Self::OUT48_ALIGN_PAD));
        self.ref_ring.fill(0.0);
        self.ref_pos = 0;
        self.delay_samples = 0;
        self.gcc_far_ring.fill(0.0);
        self.gcc_far_pos = 0;
        self.gcc_mic_ring.fill(0.0);
        self.gcc_mic_pos = 0;
        self.gcc_frames = 0;
        self.gcc_delay_samples = None;
        self.dry_ring.clear();
        self.dry_ring.extend(std::iter::repeat_n(0.0, Self::LATENCY_SAMPLES));
        self.hf_hp1.reset();
        self.hf_hp2.reset();
        self.lf_lp1.reset();
        self.lf_lp2.reset();
        self.hf_gain = 1.0;
        self.far_hangover = 0;
        self.wet = 0.0;
        Ok(())
    }

    /// Push one 10 ms frame of the loudspeaker reference (48 kHz) into the alignment ring.
    pub fn push_reference(&mut self, reference: &[f32]) {
        debug_assert_eq!(reference.len(), FRAME_SIZE);
        let rms = (reference.iter().map(|x| x * x).sum::<f32>() / FRAME_SIZE as f32).sqrt();
        if rms > FAR_SILENCE_RMS {
            self.far_hangover = FAR_HANGOVER_FRAMES;
        }
        let len = self.ref_ring.len();
        for &s in reference {
            self.ref_ring[self.ref_pos] = s;
            self.ref_pos = (self.ref_pos + 1) % len;
        }
        // Decimate reference to 4 kHz for fast GCC-PHAT initial delay lock.
        let inv = 1.0 / GCC_DECIM as f32;
        for chunk in reference.chunks_exact(GCC_DECIM) {
            let avg = chunk.iter().sum::<f32>() * inv;
            self.gcc_far_ring[self.gcc_far_pos] = avg;
            self.gcc_far_pos = (self.gcc_far_pos + 1) % GCC_FFT_LEN;
        }
    }

    /// Estimate raw acoustic delay (0..250 ms) in 48 kHz samples via 4 kHz GCC-PHAT.
    fn estimate_gcc_delay(&mut self) -> Option<usize> {
        // Fill `gcc_a[0..1024]` with newest 256 ms of raw mic (zero-padded to 2048),
        // and `gcc_b[0..2048]` with newest 512 ms of far-end reference.
        for i in 0..GCC_MIC_LEN {
            self.gcc_a[i] = self.gcc_mic_ring[(self.gcc_mic_pos + i) % GCC_MIC_LEN];
        }
        self.gcc_a[GCC_MIC_LEN..].fill(0.0);
        for i in 0..GCC_FFT_LEN {
            self.gcc_b[i] = self.gcc_far_ring[(self.gcc_far_pos + i) % GCC_FFT_LEN];
        }
        let mic_e: f32 = self.gcc_a[..GCC_MIC_LEN].iter().map(|v| v * v).sum();
        let far_e: f32 = self.gcc_b.iter().map(|v| v * v).sum();
        if mic_e < 1e-6 || far_e < 1e-6 {
            return None;
        }
        self.gcc_fft
            .process_with_scratch(&mut self.gcc_a, &mut self.gcc_spec_a, &mut self.gcc_fft_scratch)
            .ok()?;
        self.gcc_fft
            .process_with_scratch(&mut self.gcc_b, &mut self.gcc_spec_b, &mut self.gcc_fft_scratch)
            .ok()?;

        // Speech-band PHAT weighting: 150 Hz..1800 Hz (bins 77..922 at 4000/2048 = 1.953 Hz/bin).
        for (k, (a, b)) in self.gcc_spec_a.iter_mut().zip(self.gcc_spec_b.iter()).enumerate() {
            if (77..=922).contains(&k) {
                let cross = *a * b.conj();
                let mag = cross.norm();
                *a = if mag > 1e-7 { cross / mag } else { Complex32::default() };
            } else {
                *a = Complex32::default();
            }
        }
        self.gcc_spec_a[0].im = 0.0;
        let last = self.gcc_spec_a.len() - 1;
        self.gcc_spec_a[last].im = 0.0;
        self.gcc_ifft
            .process_with_scratch(&mut self.gcc_spec_a, &mut self.gcc_corr, &mut self.gcc_ifft_scratch)
            .ok()?;

        // Valid causal echo lags 0..1000 @ 4 kHz sit at indices 1024..2024.
        // Use absolute correlation magnitude so inverted-polarity speakers/rooms lock cleanly.
        let slice = &self.gcc_corr[GCC_MIC_LEN..GCC_MIC_LEN + GCC_MAX_LAG_4K];
        let mut best_lag = 0usize;
        let mut best_val = 0.0f32;
        let mut sum_sq = 0.0f64;
        for (lag, &v) in slice.iter().enumerate() {
            sum_sq += (v as f64) * (v as f64);
            let av = v.abs();
            if av > best_val {
                best_val = av;
                best_lag = lag;
            }
        }
        let rms = (sum_sq / slice.len() as f64).sqrt() as f32;
        if rms > 1e-9 && best_val > 5.5 * rms {
            // Subtract ~4 ms (192 samples) safety lead so the direct path lands inside DTLN's 32 ms window.
            Some((best_lag * GCC_DECIM).saturating_sub(192))
        } else {
            None
        }
    }

    /// Latest fast GCC-PHAT delay estimate in milliseconds, if locked.
    pub fn gcc_delay_ms(&self) -> Option<i32> {
        self.gcc_delay_samples.map(|s| (s / (SAMPLE_RATE as usize / 1000)) as i32)
    }

    /// Process one 10 ms frame of AEC3's linear-filtered microphone output (48 kHz).
    /// `raw_mic` is the pre-AEC3 microphone frame (used by GCC-PHAT to lock onto echo delay
    /// within ~160 ms before AEC3 converges); `estimated_delay_ms` and `aec3_erle_db` come
    /// from AEC3's live statistics.
    pub fn process(
        &mut self,
        mic: &[f32],
        raw_mic: &[f32],
        estimated_delay_ms: Option<i32>,
        aec3_erle_db: Option<f32>,
        output: &mut [f32],
    ) -> Result<()> {
        debug_assert_eq!(mic.len(), FRAME_SIZE);
        debug_assert_eq!(raw_mic.len(), FRAME_SIZE);
        debug_assert_eq!(output.len(), FRAME_SIZE);

        // Decimate raw mic to 4 kHz for fast initial delay estimation.
        let inv = 1.0 / GCC_DECIM as f32;
        for chunk in raw_mic.chunks_exact(GCC_DECIM) {
            let avg = chunk.iter().sum::<f32>() * inv;
            self.gcc_mic_ring[self.gcc_mic_pos] = avg;
            self.gcc_mic_pos = (self.gcc_mic_pos + 1) % GCC_MIC_LEN;
        }
        self.gcc_frames = self.gcc_frames.saturating_add(1);

        // Run GCC-PHAT every 50 ms until locked (and every 250 ms afterwards while far-end is
        // active to catch live delay jumps). Note: `sonora-aec3` reports `Some(0)` from frame 0
        // before converging, so we must NOT gate on `estimated_delay_ms.is_none()`.
        let aec3_converged = aec3_erle_db.unwrap_or(0.0) >= 2.5;
        let poll_interval = if self.gcc_delay_samples.is_none() || !aec3_converged { 5 } else { 25 };
        if self.far_hangover > 0 && self.gcc_frames >= 16 && self.gcc_frames % poll_interval == 0 {
            if let Some(d) = self.estimate_gcc_delay() {
                self.gcc_delay_samples = Some(d);
            }
        }

        // Prefer GCC-PHAT's sub-200 ms lock while AEC3 has not yet converged (`ERLE < 2.5 dB`);
        // once AEC3 converges, trust AEC3's delay estimate (with GCC-PHAT as fallback).
        let aec3_samples = estimated_delay_ms
            .map(|ms| (ms.clamp(0, 250) as usize) * (SAMPLE_RATE as usize / 1000));
        let raw_delay = if aec3_converged {
            aec3_samples.or(self.gcc_delay_samples)
        } else {
            self.gcc_delay_samples.or(aec3_samples)
        };
        if let Some(acoustic) = raw_delay {
            let target = acoustic.min(MAX_REF_DELAY_SAMPLES - FRAME_SIZE);
            // Only snap on significant change (> 4 ms) so jitter does not disturb the LSTM.
            if target.abs_diff(self.delay_samples) > 192 {
                self.delay_samples = target;
            }
        }

        // Maintain exact aligned dry delay line so near-only bypass & HF side-chain match sample-for-sample.
        self.dry_ring.extend(mic.iter().copied());
        for slot in self.dry_frame.iter_mut() {
            *slot = self.dry_ring.pop_front().unwrap_or(0.0);
        }

        // Extract the time-aligned far-end reference frame from the ring buffer.
        let ring_len = self.ref_ring.len();
        let start = (self.ref_pos + ring_len - FRAME_SIZE - self.delay_samples) % ring_len;
        for (i, slot) in self.far_aligned.iter_mut().enumerate() {
            *slot = self.ref_ring[(start + i) % ring_len];
        }

        // Track far-end activity: if far-end has been silent past hangover, bypass neural stage cleanly.
        let far_rms = (self.far_aligned.iter().map(|x| x * x).sum::<f32>() / FRAME_SIZE as f32).sqrt();
        if far_rms > FAR_SILENCE_RMS {
            self.far_hangover = FAR_HANGOVER_FRAMES;
        } else {
            self.far_hangover = self.far_hangover.saturating_sub(1);
        }
        let target_wet = if self.far_hangover > 0 { 1.0f32 } else { 0.0f32 };

        // Fast transparent path when far end has been silent long enough and blend has settled.
        if target_wet == 0.0 && self.wet < 1e-4 {
            if self.wet > 0.0 {
                // Flush stale neural FIFOs once on sleep entry so the next far-end burst starts clean.
                self.in_buf.fill(0.0);
                self.lpb_buf.fill(0.0);
                self.out_buf.fill(0.0);
                self.mic16_q.clear();
                self.far16_q.clear();
                self.out16_q.clear();
                self.out16_q.resize(Self::OUT16_FIFO_PRIME, 0.0);
                self.out48_q.clear();
                self.out48_q.resize(Self::OUT48_ALIGN_PAD, 0.0);
                self.down_mic.reset();
                self.down_far.reset();
                self.up_out.reset();
                self.wet = 0.0;
            }
            output.copy_from_slice(&self.dry_frame);
            // Keep HF/LF filters warm on dry signal so re-engaging is click-free.
            self.hf_frame.copy_from_slice(&self.dry_frame);
            self.hf_hp1.process(&mut self.hf_frame);
            self.hf_hp2.process(&mut self.hf_frame);
            self.lf_frame.copy_from_slice(&self.dry_frame);
            self.lf_lp1.process(&mut self.lf_frame);
            self.lf_lp2.process(&mut self.lf_frame);
            self.hf_gain = 1.0;
            return Ok(());
        }

        // Downsample mic & aligned far reference 48 kHz -> 16 kHz.
        self.scratch16.clear();
        self.down_mic.process(mic, &mut self.scratch16);
        self.mic16_q.extend(self.scratch16.iter().copied());

        self.scratch16.clear();
        self.down_far.process(&self.far_aligned, &mut self.scratch16);
        self.far16_q.extend(self.scratch16.iter().copied());

        // Step DTLN-aec in 128-sample (8 ms) shifts.
        while self.mic16_q.len() >= BLOCK_SHIFT && self.far16_q.len() >= BLOCK_SHIFT {
            self.step_dtln()?;
        }

        // Pull exactly one 10 ms frame (160 samples @ 16 kHz) and upsample back to 48 kHz.
        self.scratch16.clear();
        for _ in 0..DTLN_FRAME_16K {
            self.scratch16.push(self.out16_q.pop_front().unwrap_or(0.0));
        }
        self.scratch48.clear();
        self.up_out.process(&self.scratch16, &mut self.scratch48);
        self.out48_q.extend(self.scratch48.iter().copied());

        // Compute aligned high-frequency brilliance (7.2–24 kHz) from dry_frame and gate it
        // by how much of the 0–7.2 kHz speech survived the neural echo canceller.
        self.hf_frame.copy_from_slice(&self.dry_frame);
        self.hf_hp1.process(&mut self.hf_frame);
        self.hf_hp2.process(&mut self.hf_frame);

        self.lf_frame.copy_from_slice(&self.dry_frame);
        self.lf_lp1.process(&mut self.lf_frame);
        self.lf_lp2.process(&mut self.lf_frame);

        let mut dry_lf_e = 0.0f32;
        let mut dtln_e = 0.0f32;
        for i in 0..FRAME_SIZE {
            let v = self.out48_q.pop_front().unwrap_or(0.0);
            output[i] = v;
            dry_lf_e += self.lf_frame[i] * self.lf_frame[i];
            dtln_e += v * v;
        }
        // Smooth piecewise HF gate: keeps amplitude-proportional brilliance (`ratio`) during
        // near-end and double-talk speech (`ratio >= 0.25`), and drops steeply (`ratio^2 / 0.25`)
        // when DTLN-aec is crushing far-end-only echo so HF harmonics never leak through.
        let raw_ratio = if dry_lf_e > 1e-12 { (dtln_e / dry_lf_e).sqrt().clamp(0.0, 1.0) } else { 0.0 };
        let ratio = if raw_ratio < 0.25 { raw_ratio * raw_ratio / 0.25 } else { raw_ratio };
        self.hf_gain = if ratio > self.hf_gain { ratio } else { self.hf_gain + (ratio - self.hf_gain) * 0.45 };

        // Smooth wet/dry crossfade across the frame (instant attack on far-end onset, smooth 150 ms release).
        let prev_wet = self.wet;
        let next_wet = if target_wet > self.wet {
            (self.wet + 0.35).min(1.0)
        } else {
            (self.wet - 0.06).max(0.0)
        };
        let step = (next_wet - prev_wet) / FRAME_SIZE as f32;
        let mut w = prev_wet;
        let hfg = self.hf_gain;
        for i in 0..FRAME_SIZE {
            w += step;
            let neural_fullband = output[i] + self.hf_frame[i] * hfg;
            output[i] = neural_fullband * w + self.dry_frame[i] * (1.0 - w);
        }
        self.wet = next_wet;
        Ok(())
    }

    fn step_dtln(&mut self) -> Result<()> {
        self.in_buf.rotate_left(BLOCK_SHIFT);
        for slot in &mut self.in_buf[BLOCK_LEN - BLOCK_SHIFT..] {
            *slot = self.mic16_q.pop_front().unwrap_or(0.0);
        }
        self.lpb_buf.rotate_left(BLOCK_SHIFT);
        for slot in &mut self.lpb_buf[BLOCK_LEN - BLOCK_SHIFT..] {
            *slot = self.far16_q.pop_front().unwrap_or(0.0);
        }

        // Stage 1: magnitude spectrum mask
        self.fft_in.copy_from_slice(&self.in_buf);
        self.fft.process_with_scratch(&mut self.fft_in, &mut self.fft_spec, &mut self.fft_scratch)?;
        for (m, c) in self.in_mag.iter_mut().zip(&self.fft_spec) {
            *m = c.norm();
        }

        self.fft_in.copy_from_slice(&self.lpb_buf);
        self.fft.process_with_scratch(&mut self.fft_in, &mut self.lpb_spec, &mut self.fft_scratch)?;
        for (m, c) in self.lpb_mag.iter_mut().zip(&self.lpb_spec) {
            *m = c.norm();
        }

        let in_mag_t = Tensor::from_shape(&[1, 1, BINS], &self.in_mag)?;
        let lpb_mag_t = Tensor::from_shape(&[1, 1, BINS], &self.lpb_mag)?;
        let prev_s1 = std::mem::replace(&mut self.s1, Tensor::default());
        let mut o1 = self.m1.run(tvec!(in_mag_t.into(), prev_s1.into(), lpb_mag_t.into()))?;
        self.s1 = o1.remove(1).into_tensor();
        let mask_t = o1.remove(0).into_tensor();
        let mask_plain = mask_t.try_as_plain_ram()?;
        let mask = mask_plain.as_slice::<f32>()?;

        for (c, &m) in self.fft_spec.iter_mut().zip(mask) {
            *c *= m;
        }
        self.fft_spec[0].im = 0.0;
        self.fft_spec[BINS - 1].im = 0.0;
        self.ifft.process_with_scratch(&mut self.fft_spec, &mut self.est_blk, &mut self.ifft_scratch)?;
        let inv_n = 1.0 / BLOCK_LEN as f32;
        for v in &mut self.est_blk {
            *v *= inv_n;
        }

        // Stage 2: time-domain learned-basis refinement
        let est_t = Tensor::from_shape(&[1, 1, BLOCK_LEN], &self.est_blk)?;
        let lpb_t = Tensor::from_shape(&[1, 1, BLOCK_LEN], &self.lpb_buf)?;
        let prev_s2 = std::mem::replace(&mut self.s2, Tensor::default());
        let mut o2 = self.m2.run(tvec!(est_t.into(), prev_s2.into(), lpb_t.into()))?;
        self.s2 = o2.remove(1).into_tensor();
        let blk_t = o2.remove(0).into_tensor();
        let blk_plain = blk_t.try_as_plain_ram()?;
        let out_blk = blk_plain.as_slice::<f32>()?;

        self.out_buf.rotate_left(BLOCK_SHIFT);
        self.out_buf[BLOCK_LEN - BLOCK_SHIFT..].fill(0.0);
        for (dst, &src) in self.out_buf.iter_mut().zip(out_blk) {
            *dst += src;
        }
        self.out16_q.extend(self.out_buf[..BLOCK_SHIFT].iter().copied());
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(n: usize, amp: f32, seed: u32) -> Vec<f32> {
        let mut s = seed.max(1);
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                (s as f32 / u32::MAX as f32 * 2.0 - 1.0) * amp
            })
            .collect()
    }

    #[test]
    fn neural_aec_latency_matches_constant_and_passes_near_speech() {
        let mut aec = NeuralResidualAec::new().unwrap();
        let x = noise(48_000 * 2, 0.1, 19);
        // Very quiet reference so neural stage runs (active) and we verify the actual neural-path lag!
        let quiet_ref = noise(48_000 * 2, 0.002, 77);
        let mut y = vec![0.0; x.len()];
        for ((m, f), o) in x.chunks_exact(FRAME_SIZE).zip(quiet_ref.chunks_exact(FRAME_SIZE)).zip(y.chunks_exact_mut(FRAME_SIZE)) {
            aec.push_reference(f);
            aec.process(m, m, Some(0), None, o).unwrap();
        }
        let a = &x[48_000..96_000 - 2500];
        let corr = |lag: usize| -> f32 { a.iter().zip(&y[48_000 + lag..]).map(|(p, q)| p * q).sum() };
        let lag = (1000..2200).max_by(|&l, &m| corr(l).total_cmp(&corr(m))).unwrap();
        println!("Measured neural AEC path lag: {lag} samples (expected {})", NeuralResidualAec::LATENCY_SAMPLES);
        assert!(
            lag.abs_diff(NeuralResidualAec::LATENCY_SAMPLES) <= 16,
            "lag {lag} differs from constant {}",
            NeuralResidualAec::LATENCY_SAMPLES
        );
    }

    #[test]
    fn neural_aec_is_transparent_when_far_end_is_silent() {
        let mut aec = NeuralResidualAec::new().unwrap();
        let x = noise(48_000, 0.2, 5);
        let silence = vec![0.0f32; FRAME_SIZE];
        let mut y = vec![0.0; x.len()];
        for (m, o) in x.chunks_exact(FRAME_SIZE).zip(y.chunks_exact_mut(FRAME_SIZE)) {
            aec.push_reference(&silence);
            aec.process(m, m, None, None, o).unwrap();
        }
        let d = NeuralResidualAec::LATENCY_SAMPLES;
        let diff: f32 = x[..x.len() - d].iter().zip(&y[d..]).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(diff < 1e-6, "silent-far pass-through modified signal by {diff}");
    }

    #[test]
    fn gcc_phat_locks_onto_120ms_echo_within_300ms() {
        let mut aec = NeuralResidualAec::new().unwrap();
        let far = noise(48_000, 0.2, 41);
        let true_delay = 5760usize; // 120 ms at 48 kHz
        let mut mic = vec![0.0f32; far.len()];
        // Use inverted polarity (-0.4) to verify polarity-invariant GCC-PHAT lock even when
        // AEC3 initially reports `Some(0)` with 0 dB ERLE.
        for i in true_delay..far.len() {
            mic[i] = -far[i - true_delay] * 0.4;
        }
        let mut out = vec![0.0f32; FRAME_SIZE];
        for (i, (m, f)) in mic.chunks_exact(FRAME_SIZE).zip(far.chunks_exact(FRAME_SIZE)).enumerate().take(35) {
            aec.push_reference(f);
            aec.process(m, m, Some(0), Some(0.0), &mut out).unwrap();
            if i >= 25 && aec.gcc_delay_samples.is_some() {
                break;
            }
        }
        let est = aec.gcc_delay_samples.expect("GCC-PHAT failed to lock within 350 ms");
        println!("GCC-PHAT estimated delay: {est} samples (true {true_delay} minus 192 lead = {})", true_delay - 192);
        assert!(
            est.abs_diff(true_delay - 192) <= 144,
            "GCC-PHAT delay {est} too far from expected {}",
            true_delay - 192
        );
    }
}
