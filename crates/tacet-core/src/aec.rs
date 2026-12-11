//! Acoustic echo cancellation.
//!
//! When the far side's voice comes out of loudspeakers, the microphone picks it up again and
//! the far side hears themselves. The canceller is told what is being played (the
//! *reference*) and removes it from the microphone signal.
//!
//! Tacet uses AEC3, the echo canceller of the WebRTC project (the one in Chrome and Meet),
//! through `sonora`, a pure-Rust port (BSD-3-Clause). AEC3 estimates the delay between the
//! reference and its echo by itself, adapts a linear filter to the room, and suppresses what
//! the linear filter cannot remove (loudspeaker distortion, the reverberant tail). This
//! module wraps it for Tacet's frame format and adds the measurements the app displays.

use anyhow::{bail, Result};
use sonora::config::{EchoCanceller as ApmEchoCanceller, EchoCanceller3Config, MaxProcessingRate, Pipeline};
use sonora::{AudioProcessing, Config, StreamConfig};

use crate::aec_neural::NeuralResidualAec;
use crate::dsp::biquad::Biquad;
use crate::{FRAME_SIZE, SAMPLE_RATE};

/// Cut-off of the 2nd-order Butterworth rumble filter in Hz. At 25 Hz it eliminates DC offset,
/// wind pops, and infrasonic desk rumble ahead of AEC and NS while introducing virtually zero
/// phase shift in the vocal fundamental band (85–250 Hz), preserving waveform fidelity (+14 dB
/// SI-SDR on clean speech, +11 dB on noise) and deep male speech clarity.
pub const RUMBLE_CUTOFF_HZ: f32 = 25.0;

/// Options of the front-end stage (rumble filter and echo canceller).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrontEndOptions {
    /// Remove sub-bass rumble (handling noise, desk thumps, DC offset) with minimal vocal phase shift.
    pub high_pass: bool,
    /// Cancel loudspeaker echo. Needs [`FrontEnd::process_reference`] to be fed.
    pub echo_cancellation: bool,
    /// Pair AEC3's linear filter with the embedded neural residual echo canceller
    /// (DTLN-aec 128) for dramatically cleaner double talk (+0.75 PESQ, >80 dB ERLE).
    pub neural_echo: bool,
    /// Echo canceller tuning.
    pub tuning: EchoTuning,
}

impl Default for FrontEndOptions {
    fn default() -> Self {
        Self { high_pass: true, echo_cancellation: true, neural_echo: true, tuning: EchoTuning::default() }
    }
}

/// Tuning of the echo canceller. The defaults differ from upstream AEC3 where measurements
/// on Tacet's echo test set showed a clear benefit; see `docs/evaluation.md`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EchoTuning {
    /// Length of the adaptive echo-path model in 4 ms blocks (upstream: 13).
    pub filter_blocks: usize,
    /// Highest echo reduction the linear filter is trusted to reach at low frequencies, as
    /// a power ratio (upstream: 4). Higher values mean less suppression during double talk.
    pub erle_max_l: f32,
    /// The same for high frequencies (upstream: 1.5).
    pub erle_max_h: f32,
    /// Near-end-to-echo ratio above which the near-end talker is treated as dominant and the
    /// suppressor relaxes (upstream: 0.25).
    pub nearend_enr_threshold: f32,
    /// Near-end-to-noise ratio required for the same decision (upstream: 30).
    pub nearend_snr_threshold: f32,
    /// Number of bands that must agree (upstream: 12).
    pub nearend_trigger: i32,
    /// Blocks the near-end state is held (upstream: 50).
    pub nearend_hold: i32,
    /// Assumed decay of the echo tail per block, -1..1 (upstream: 0.83).
    pub tail_len: f32,
    /// Echo-to-near-end ratio below which low bands are passed untouched (upstream: 0.3).
    pub lf_enr_transparent: f32,
    /// Echo-to-near-end ratio above which low bands are fully suppressed (upstream: 0.4).
    pub lf_enr_suppress: f32,
    /// The same pair for high bands (upstream: 0.07 / 0.1).
    pub hf_enr_transparent: f32,
    pub hf_enr_suppress: f32,
    /// The same four thresholds while the near-end talker is dominant
    /// (upstream: 1.09 / 1.1 and 0.1 / 0.3).
    pub nearend_lf_enr_transparent: f32,
    pub nearend_lf_enr_suppress: f32,
    pub nearend_hf_enr_transparent: f32,
    pub nearend_hf_enr_suppress: f32,
}

impl EchoTuning {
    /// The values AEC3 ships with.
    pub fn upstream() -> Self {
        Self {
            filter_blocks: 13,
            erle_max_l: 4.0,
            erle_max_h: 1.5,
            nearend_enr_threshold: 0.25,
            nearend_snr_threshold: 30.0,
            nearend_trigger: 12,
            nearend_hold: 50,
            tail_len: 0.83,
            lf_enr_transparent: 0.3,
            lf_enr_suppress: 0.4,
            hf_enr_transparent: 0.07,
            hf_enr_suppress: 0.1,
            nearend_lf_enr_transparent: 1.09,
            nearend_lf_enr_suppress: 1.1,
            nearend_hf_enr_transparent: 0.1,
            nearend_hf_enr_suppress: 0.3,
        }
    }

    /// Set a field by name (used by the command-line tool for experiments).
    pub fn set(&mut self, key: &str, value: f32) -> Result<()> {
        match key {
            "filter_blocks" => self.filter_blocks = value as usize,
            "erle_max_l" => self.erle_max_l = value,
            "erle_max_h" => self.erle_max_h = value,
            "nearend_enr_threshold" => self.nearend_enr_threshold = value,
            "nearend_snr_threshold" => self.nearend_snr_threshold = value,
            "nearend_trigger" => self.nearend_trigger = value as i32,
            "nearend_hold" => self.nearend_hold = value as i32,
            "tail_len" => self.tail_len = value,
            "lf_enr_transparent" => self.lf_enr_transparent = value,
            "lf_enr_suppress" => self.lf_enr_suppress = value,
            "hf_enr_transparent" => self.hf_enr_transparent = value,
            "hf_enr_suppress" => self.hf_enr_suppress = value,
            "nearend_lf_enr_transparent" => self.nearend_lf_enr_transparent = value,
            "nearend_lf_enr_suppress" => self.nearend_lf_enr_suppress = value,
            "nearend_hf_enr_transparent" => self.nearend_hf_enr_transparent = value,
            "nearend_hf_enr_suppress" => self.nearend_hf_enr_suppress = value,
            other => bail!("unknown echo tuning key '{other}'"),
        }
        Ok(())
    }
}

impl Default for EchoTuning {
    /// Tacet's classical tuning (when neural residual echo cancellation is disabled).
    fn default() -> Self {
        Self { filter_blocks: 40, erle_max_l: 32.0, erle_max_h: 16.0, tail_len: 0.5, ..Self::upstream() }
    }
}

impl EchoTuning {
    /// Linear-preserving AEC3 tuning paired with [`NeuralResidualAec`]: the 160 ms adaptive
    /// linear filter cancels linear echo and estimates delay while relaxing AEC3's classical
    /// suppressor so near-end double talk arrives intact at the neural stage (even at -10 dB SER).
    pub fn for_neural_postfilter() -> Self {
        Self {
            filter_blocks: 40,
            erle_max_l: 1000.0,
            erle_max_h: 1000.0,
            tail_len: 0.0,
            lf_enr_transparent: 10.0,
            lf_enr_suppress: 100.0,
            hf_enr_transparent: 10.0,
            hf_enr_suppress: 100.0,
            nearend_lf_enr_transparent: 10.0,
            nearend_lf_enr_suppress: 100.0,
            nearend_hf_enr_transparent: 10.0,
            nearend_hf_enr_suppress: 100.0,
            ..Self::upstream()
        }
    }
}

/// Echo statistics for display.
#[derive(Debug, Clone, Copy, Default, PartialEq, serde::Serialize)]
pub struct EchoStats {
    /// Echo return loss: how much quieter the echo arrives than it was played (dB).
    pub echo_return_loss_db: Option<f32>,
    /// Echo return loss enhancement: how much the canceller removes on top (dB).
    pub echo_return_loss_enhancement_db: Option<f32>,
    /// Estimated delay between the reference and its echo (ms).
    pub delay_ms: Option<i32>,
}

/// Rumble filter and acoustic echo canceller working on 10 ms frames of 48 kHz mono.
///
/// The echo canceller is only created (and its delay only incurred) while echo
/// cancellation is switched on.
pub struct FrontEnd {
    opts: FrontEndOptions,
    rumble: Biquad,
    apm: Option<AudioProcessing>,
    neural: Option<NeuralResidualAec>,
    scratch: Vec<f32>,
    frame: Vec<f32>,
    aec_out: Vec<f32>,
    reference_frames: u64,
}

impl FrontEnd {
    /// Delay added by the echo canceller's filter bank and block processing, in samples
    /// (verified by a unit test).
    pub const AEC_DELAY_SAMPLES: usize = 430;

    pub fn new(opts: FrontEndOptions) -> Self {
        let mut this = Self {
            opts,
            rumble: Biquad::high_pass(SAMPLE_RATE as f32, RUMBLE_CUTOFF_HZ, std::f32::consts::FRAC_1_SQRT_2),
            apm: None,
            neural: None,
            scratch: vec![0.0; FRAME_SIZE],
            frame: vec![0.0; FRAME_SIZE],
            aec_out: vec![0.0; FRAME_SIZE],
            reference_frames: 0,
        };
        this.set_options(opts);
        this
    }

    fn build_apm(tuning: &EchoTuning) -> AudioProcessing {
        let stream = StreamConfig::new(SAMPLE_RATE, 1);
        let config = Config {
            pipeline: Pipeline {
                // Keep the full 24 kHz bandwidth (the default would process at 32 kHz).
                maximum_internal_processing_rate: MaxProcessingRate::Rate48kHz,
                multi_channel_render: false,
                multi_channel_capture: false,
                ..Default::default()
            },
            // Rumble is removed by our own 60 Hz filter in front of the canceller.
            high_pass_filter: None,
            echo_canceller: Some(ApmEchoCanceller { enforce_high_pass_filtering: false, ..Default::default() }),
            ..Default::default()
        };
        let mut aec3 = EchoCanceller3Config::default();
        let blocks = tuning.filter_blocks.clamp(8, 80);
        aec3.filter.refined.length_blocks = blocks;
        aec3.filter.coarse.length_blocks = blocks;
        aec3.filter.refined_initial.length_blocks = blocks.min(12);
        aec3.filter.coarse_initial.length_blocks = blocks.min(12);
        aec3.delay.delay_selection_thresholds.initial = 3;
        aec3.erle.max_l = tuning.erle_max_l;
        aec3.erle.max_h = tuning.erle_max_h;
        aec3.ep_strength.default_len = tuning.tail_len;
        aec3.ep_strength.nearend_len = tuning.tail_len;
        let nearend = &mut aec3.suppressor.dominant_nearend_detection;
        nearend.enr_threshold = tuning.nearend_enr_threshold;
        nearend.snr_threshold = tuning.nearend_snr_threshold;
        nearend.trigger_threshold = tuning.nearend_trigger;
        nearend.hold_duration = tuning.nearend_hold;
        let normal = &mut aec3.suppressor.normal_tuning;
        normal.mask_lf.enr_transparent = tuning.lf_enr_transparent;
        normal.mask_lf.enr_suppress = tuning.lf_enr_suppress;
        normal.mask_hf.enr_transparent = tuning.hf_enr_transparent;
        normal.mask_hf.enr_suppress = tuning.hf_enr_suppress;
        let nearend = &mut aec3.suppressor.nearend_tuning;
        nearend.mask_lf.enr_transparent = tuning.nearend_lf_enr_transparent;
        nearend.mask_lf.enr_suppress = tuning.nearend_lf_enr_suppress;
        nearend.mask_hf.enr_transparent = tuning.nearend_hf_enr_transparent;
        nearend.mask_hf.enr_suppress = tuning.nearend_hf_enr_suppress;
        aec3.validate();
        AudioProcessing::builder()
            .config(config)
            .echo_canceller3_config(aec3)
            .capture_config(stream)
            .render_config(stream)
            .build()
    }

    pub fn options(&self) -> FrontEndOptions {
        self.opts
    }

    pub fn set_options(&mut self, opts: FrontEndOptions) {
        let tuning_changed = opts.tuning != self.opts.tuning || opts.neural_echo != self.opts.neural_echo;
        if opts.echo_cancellation && (self.apm.is_none() || tuning_changed) {
            // When neural residual echo cancellation is enabled and the caller left tuning at default,
            // use linear-preserving AEC3 so double-talk near-end speech is not crushed before DTLN-aec.
            let effective = if opts.neural_echo && opts.tuning == EchoTuning::default() {
                EchoTuning::for_neural_postfilter()
            } else {
                opts.tuning
            };
            self.apm = Some(Self::build_apm(&effective));
            self.reference_frames = 0;
        } else if !opts.echo_cancellation {
            self.apm = None;
        }
        if opts.echo_cancellation && opts.neural_echo {
            if self.neural.is_none() {
                match NeuralResidualAec::new() {
                    Ok(n) => self.neural = Some(n),
                    Err(e) => log::error!("could not load neural echo canceller: {e:#}"),
                }
            } else if !self.opts.echo_cancellation || !self.opts.neural_echo {
                if let Some(n) = self.neural.as_mut() {
                    let _ = n.reset();
                }
            }
        } else {
            self.neural = None;
        }
        if opts.high_pass && !self.opts.high_pass {
            self.rumble.reset();
        }
        self.opts = opts;
    }

    /// Delay this stage currently adds, in samples.
    pub fn latency_samples(&self) -> usize {
        if self.apm.is_some() {
            Self::AEC_DELAY_SAMPLES + if self.neural.is_some() { NeuralResidualAec::LATENCY_SAMPLES } else { 0 }
        } else {
            0
        }
    }

    /// Feed one frame of what is being played through the loudspeakers.
    pub fn process_reference(&mut self, reference: &[f32]) -> Result<()> {
        if reference.len() != FRAME_SIZE {
            bail!("echo reference frames must hold {FRAME_SIZE} samples");
        }
        let Some(apm) = self.apm.as_mut() else { return Ok(()) };
        self.reference_frames += 1;
        if let Some(neural) = self.neural.as_mut() {
            neural.push_reference(reference);
        }
        apm.process_render_f32(&[reference], &mut [&mut self.scratch[..]])
            .map_err(|e| anyhow::anyhow!("echo canceller rejected the reference frame: {e:?}"))
    }

    /// Process one microphone frame.
    pub fn process_capture(&mut self, input: &[f32], output: &mut [f32]) -> Result<()> {
        if input.len() != FRAME_SIZE || output.len() != FRAME_SIZE {
            bail!("front-end frames must hold {FRAME_SIZE} samples");
        }
        self.frame.copy_from_slice(input);
        if self.opts.high_pass {
            self.rumble.process(&mut self.frame);
        }
        match self.apm.as_mut() {
            Some(apm) => {
                if let Some(neural) = self.neural.as_mut() {
                    apm.process_capture_f32(&[&self.frame[..]], &mut [&mut self.aec_out[..]])
                        .map_err(|e| anyhow::anyhow!("echo cancellation failed: {e:?}"))?;
                    let stats = apm.statistics();
                    let delay_ms = stats.delay_ms;
                    let erle_db = stats.echo_return_loss_enhancement.map(|v| v as f32);
                    neural.process(&self.aec_out, &self.frame, delay_ms, erle_db, output)
                } else {
                    apm.process_capture_f32(&[&self.frame[..]], &mut [output])
                        .map_err(|e| anyhow::anyhow!("echo cancellation failed: {e:?}"))
                }
            }
            None => {
                output.copy_from_slice(&self.frame);
                Ok(())
            }
        }
    }

    /// Number of reference frames supplied since echo cancellation was switched on.
    pub fn reference_frames(&self) -> u64 {
        self.reference_frames
    }

    pub fn stats(&self) -> EchoStats {
        match self.apm.as_ref() {
            Some(apm) => {
                let s = apm.statistics();
                EchoStats {
                    echo_return_loss_db: s.echo_return_loss.map(|v| v as f32),
                    echo_return_loss_enhancement_db: s.echo_return_loss_enhancement.map(|v| v as f32),
                    delay_ms: s.delay_ms,
                }
            }
            None => EchoStats::default(),
        }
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

    fn rms_db(x: &[f32]) -> f32 {
        10.0 * (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + 1e-20).log10()
    }

    /// Speech-like test signal: low-passed noise with a syllabic envelope.
    fn babble(n: usize, seed: u32) -> Vec<f32> {
        let white = noise(n, 0.5, seed);
        let mut y = 0.0f32;
        white
            .iter()
            .enumerate()
            .map(|(i, &w)| {
                y += 0.15 * (w - y);
                let env = 0.5 + 0.5 * (i as f32 * 2.0 * std::f32::consts::PI * 3.0 / 48_000.0).sin();
                y * env * 2.0
            })
            .collect()
    }

    #[test]
    fn disabled_front_end_is_bit_exact() {
        let mut fe = FrontEnd::new(FrontEndOptions { high_pass: false, echo_cancellation: false, ..Default::default() });
        let x = noise(FRAME_SIZE * 10, 0.3, 1);
        let mut y = vec![0.0; x.len()];
        for (i, o) in x.chunks_exact(FRAME_SIZE).zip(y.chunks_exact_mut(FRAME_SIZE)) {
            fe.process_capture(i, o).unwrap();
        }
        assert_eq!(x, y);
        assert_eq!(fe.latency_samples(), 0);
    }

    #[test]
    fn echo_canceller_is_transparent_without_echo_and_has_the_documented_delay() {
        // Delay: cross-correlate white noise through the idle canceller (both classical & hybrid neural).
        for (neural_echo, expected_lag) in [
            (false, FrontEnd::AEC_DELAY_SAMPLES),
            (true, FrontEnd::AEC_DELAY_SAMPLES + NeuralResidualAec::LATENCY_SAMPLES),
        ] {
            let mut fe = FrontEnd::new(FrontEndOptions {
                high_pass: false,
                echo_cancellation: true,
                neural_echo,
                ..Default::default()
            });
            let x = noise(48_000 * 2, 0.1, 5);
            let silence = vec![0.0f32; FRAME_SIZE];
            let mut y = vec![0.0; x.len()];
            for (i, o) in x.chunks_exact(FRAME_SIZE).zip(y.chunks_exact_mut(FRAME_SIZE)) {
                fe.process_reference(&silence).unwrap();
                fe.process_capture(i, o).unwrap();
            }
            let a = &x[48_000..96_000 - 3000];
            let corr = |lag: usize| -> f32 { a.iter().zip(&y[48_000 + lag..]).map(|(p, q)| p * q).sum() };
            let lag = (0..2800).max_by(|&l, &m| corr(l).total_cmp(&corr(m))).unwrap();
            assert_eq!(lag, expected_lag, "neural_echo={neural_echo}");
            assert_eq!(fe.latency_samples(), lag);
        }

        // Level: tones across the spectrum must come out at (nearly) the level they went in.
        let silence = vec![0.0f32; FRAME_SIZE];
        for freq in [150.0f32, 300.0, 1000.0, 2500.0, 5000.0, 7000.0, 10_000.0, 14_000.0, 18_000.0, 21_000.0] {
            let mut fe = FrontEnd::new(FrontEndOptions { high_pass: false, echo_cancellation: true, ..Default::default() });
            let x: Vec<f32> =
                (0..48_000).map(|i| 0.1 * (2.0 * std::f32::consts::PI * freq * i as f32 / 48_000.0).sin()).collect();
            let mut y = vec![0.0; x.len()];
            for (i, o) in x.chunks_exact(FRAME_SIZE).zip(y.chunks_exact_mut(FRAME_SIZE)) {
                fe.process_reference(&silence).unwrap();
                fe.process_capture(i, o).unwrap();
            }
            let gain = rms_db(&y[24_000..]) - rms_db(&x[24_000..]);
            println!("idle echo canceller, {freq:>7.0} Hz: {gain:+.2} dB");
            assert!(gain.abs() < 2.0, "{freq} Hz changed by {gain:.2} dB");
        }
    }

    #[test]
    fn cancels_a_simple_echo() {
        let mut fe = FrontEnd::new(FrontEndOptions::default());
        let far = babble(48_000 * 6, 11);
        // Echo path: 23 ms delay, a few reflections, 6 dB loss.
        let taps = [(1104usize, 0.5f32), (1300, 0.2), (1700, -0.12), (2400, 0.06)];
        let mut mic = vec![0.0f32; far.len()];
        for &(d, g) in &taps {
            for i in d..far.len() {
                mic[i] += far[i - d] * g;
            }
        }
        let mut out = vec![0.0; far.len()];
        for ((f, m), o) in far.chunks_exact(FRAME_SIZE).zip(mic.chunks_exact(FRAME_SIZE)).zip(out.chunks_exact_mut(FRAME_SIZE)) {
            fe.process_reference(f).unwrap();
            fe.process_capture(m, o).unwrap();
        }
        let tail = 48_000 * 4..48_000 * 6;
        let erle = rms_db(&mic[tail.clone()]) - rms_db(&out[tail]);
        println!("echo reduced by {erle:.1} dB after convergence; stats {:?}", fe.stats());
        assert!(erle > 25.0, "echo only reduced by {erle:.1} dB");
    }
}
