//! The voice pipeline: everything that happens to one direction of a call.
//!
//! A [`VoicePipeline`] consumes and produces 10 ms frames of 48 kHz mono audio. The
//! microphone direction and the loudspeaker ("others") direction each own one instance.
//!
//! ```text
//!  in ─► rumble ─► echo canceller ─► noise suppressor ─► [voice isolator] ─► studio voice ─► auto gain ─► limiter ─► out
//!                        ▲              │ (inside its transform)
//!        loudspeaker reference          ├─ room-echo removal (before the network)
//!                                       └─ built-in voice focus (after the network, if no external isolator)
//! ```

use std::path::PathBuf;

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

use crate::aec::{EchoStats, EchoTuning, FrontEnd, FrontEndOptions};
use crate::dereverb::{Dereverb, DereverbOptions};
use crate::level::{self, AutoGain, AutoGainOptions, FrameLevel, Limiter, SpeechDetector, SpeechDetectorOptions};
use crate::ns::voice_focus::{VoiceFocus, VoiceFocusOptions};
use crate::ns::{DfOptions, NoiseModel, NoiseSuppressor, SpectralFrame, VoiceIsolator};
use crate::studio::{StudioVoice, StudioVoiceOptions};
use crate::{FRAME_SIZE, SAMPLE_RATE};

/// One-click audio environment presets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PipelinePreset {
    /// Clean everyday voice with DPDFNet2 48kHz HR (50 ms latency).
    Balanced,
    /// Aggressive noise & background voice removal + pause gate for cafes and open offices.
    NoisyOffice,
    /// Hybrid neural echo cancellation + room-echo removal for bare rooms and speakerphones.
    EchoeyRoom,
    /// Broadcast clarity EQ, de-esser, vocal compressor, auto-gain, and DPDFNet2 48kHz HR.
    StudioVoice,
    /// Minimum CPU and latency profile for gaming or older laptops.
    LowLatency,
}

/// User-facing configuration of one pipeline. Every field can be changed while running.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PipelineConfig {
    /// Remove sub-bass rumble and DC offset (25 Hz 2nd-order Butterworth).
    pub high_pass: bool,
    /// Cancel loudspeaker echo (needs the loudspeaker signal as reference).
    pub echo_cancellation: bool,
    /// Pair AEC3's linear filter with the neural residual echo canceller for clean double talk.
    pub neural_echo: bool,
    /// Remove background noise.
    pub noise_cancellation: bool,
    /// Which neural noise-suppression model to use (`dpdf_net2`, `deep_filter_net3`, `dpdf_net8`).
    pub noise_model: NoiseModel,
    /// Maximum noise attenuation in dB (100 = unlimited).
    pub noise_attenuation_db: f32,
    /// Remove other people's voices, keeping the dominant (or enrolled) talker.
    pub voice_focus: bool,
    /// 0..1, how strongly background voices are removed.
    pub voice_focus_strength: f32,
    /// Remove room echo (reverberation).
    pub dereverb: bool,
    /// 0..1, how much of the predicted reverberation is removed.
    pub dereverb_strength: f32,
    /// Broadcast voice clarity EQ, dynamic de-esser, and soft-knee vocal compressor.
    pub studio_voice: bool,
    /// 0..1, intensity of Studio Voice shaping.
    pub studio_voice_strength: f32,
    /// Smooth downward noise gate / expander during non-speech pauses.
    pub noise_gate: bool,
    /// Even out how loud the voice is.
    pub auto_gain: bool,
    /// Level the automatic gain brings speech to (dBFS).
    pub target_level_db: f32,
    /// Fixed gain applied to the output (dB).
    pub output_gain_db: f32,
    /// Keep peaks below full scale.
    pub limiter: bool,
}

impl Default for PipelineConfig {
    fn default() -> Self {
        Self {
            high_pass: true,
            echo_cancellation: false,
            neural_echo: true,
            noise_cancellation: true,
            noise_model: NoiseModel::DpdfNet2,
            noise_attenuation_db: 100.0,
            voice_focus: false,
            voice_focus_strength: 1.0,
            dereverb: false,
            dereverb_strength: 1.0,
            studio_voice: false,
            studio_voice_strength: 0.7,
            noise_gate: false,
            auto_gain: false,
            target_level_db: AutoGainOptions::default().target_db,
            output_gain_db: 0.0,
            limiter: true,
        }
    }
}

impl PipelineConfig {
    /// A pipeline that passes audio through untouched (apart from its constant delay).
    pub fn bypass() -> Self {
        Self {
            high_pass: false,
            echo_cancellation: false,
            neural_echo: false,
            noise_cancellation: false,
            voice_focus: false,
            dereverb: false,
            studio_voice: false,
            noise_gate: false,
            auto_gain: false,
            output_gain_db: 0.0,
            limiter: false,
            ..Default::default()
        }
    }

    /// The default for the loudspeaker direction: clean up what the other side sends.
    pub fn speaker() -> Self {
        Self { high_pass: false, ..Default::default() }
    }

    /// Build a pipeline configuration from a one-click [`PipelinePreset`].
    pub fn from_preset(preset: PipelinePreset) -> Self {
        match preset {
            PipelinePreset::Balanced => Self::default(),
            PipelinePreset::NoisyOffice => Self {
                voice_focus: true,
                voice_focus_strength: 1.0,
                noise_gate: true,
                auto_gain: true,
                ..Self::default()
            },
            PipelinePreset::EchoeyRoom => Self {
                echo_cancellation: true,
                neural_echo: true,
                dereverb: true,
                dereverb_strength: 0.85,
                auto_gain: true,
                ..Self::default()
            },
            PipelinePreset::StudioVoice => Self {
                studio_voice: true,
                studio_voice_strength: 0.75,
                noise_gate: true,
                auto_gain: true,
                target_level_db: -18.0,
                ..Self::default()
            },
            PipelinePreset::LowLatency => Self {
                noise_model: NoiseModel::DeepFilterNet3,
                echo_cancellation: false,
                neural_echo: false,
                voice_focus: false,
                dereverb: false,
                studio_voice: false,
                noise_gate: false,
                ..Self::default()
            },
        }
    }
}

/// Per-frame measurements for meters and statistics.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FrameInfo {
    /// Local signal-to-noise estimate of the noise suppressor (dB), when it ran.
    pub lsnr: Option<f32>,
    /// Level of the frame that went in.
    pub input: FrameLevel,
    /// Level of the frame that came out (which is the input of `latency_samples()` ago).
    pub output: FrameLevel,
    /// Whether the output frame holds speech.
    pub speech: bool,
    /// Gain applied by the automatic gain and the fixed output gain (dB).
    pub gain_db: f32,
    /// Peak reduction applied by the limiter (dB, 0 = none).
    pub limiter_reduction_db: f32,
}

/// Running totals since the pipeline was created or [`VoicePipeline::reset_stats`] was called.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct PipelineStats {
    /// Frames processed (10 ms each).
    pub frames: u64,
    /// Frames in which speech was active: the basis of talk time.
    pub speech_frames: u64,
}

impl PipelineStats {
    /// Seconds of speech.
    pub fn talk_seconds(&self) -> f64 {
        self.speech_frames as f64 * FRAME_SIZE as f64 / SAMPLE_RATE as f64
    }
}

pub struct VoicePipeline {
    cfg: PipelineConfig,
    front_end: FrontEnd,
    ns: NoiseSuppressor,
    loaded_noise_model: NoiseModel,
    dpdfnet8_path: Option<PathBuf>,
    voice_focus: Option<VoiceFocus>,
    external_isolator: Option<Box<dyn VoiceIsolator>>,
    dereverb: Option<Dereverb>,
    studio: StudioVoice,
    speech: SpeechDetector,
    auto_gain: AutoGain,
    limiter: Limiter,
    output_gain: f32,
    stats: PipelineStats,
    clean_in: Vec<f32>,
    clean_ref: Vec<f32>,
    stage: Vec<f32>,
    iso_stage: Vec<f32>,
    /// Tuning parameters of Voice Focus (strength is taken from the configuration).
    pub voice_focus_tuning: VoiceFocusOptions,
    /// Tuning of the echo canceller (applied by the next `set_config`).
    pub echo_tuning: EchoTuning,
    /// Tuning parameters of the de-reverberation stage (applied when it is next created).
    pub dereverb_tuning: DereverbOptions,
}

impl VoicePipeline {
    pub fn new(cfg: PipelineConfig) -> Result<Self> {
        Self::with_assets(cfg, None, None)
    }

    /// Construct a pipeline with optional downloadable model assets (DPDFNet8 Ultra path and/or
    /// an external target-speaker isolator such as VoxLock).
    pub fn with_assets(
        cfg: PipelineConfig,
        dpdfnet8_path: Option<PathBuf>,
        external_isolator: Option<Box<dyn VoiceIsolator>>,
    ) -> Result<Self> {
        let ns = NoiseSuppressor::new(cfg.noise_model, Self::ns_options(&cfg), dpdfnet8_path.as_deref())?;
        if ns.sample_rate() != SAMPLE_RATE as usize || ns.hop_size() != FRAME_SIZE {
            bail!("the noise-suppression model does not run at 48 kHz / 10 ms");
        }
        let mut this = Self {
            front_end: FrontEnd::new(FrontEndOptions {
                high_pass: cfg.high_pass,
                echo_cancellation: cfg.echo_cancellation,
                neural_echo: cfg.neural_echo,
                ..Default::default()
            }),
            echo_tuning: EchoTuning::default(),
            loaded_noise_model: cfg.noise_model,
            dpdfnet8_path,
            cfg: cfg.clone(),
            ns,
            voice_focus: None,
            external_isolator,
            dereverb: None,
            studio: StudioVoice::new(
                SAMPLE_RATE as f32,
                StudioVoiceOptions {
                    enabled: cfg.studio_voice,
                    strength: cfg.studio_voice_strength,
                    noise_gate: cfg.noise_gate,
                },
            ),
            speech: SpeechDetector::new(SpeechDetectorOptions::default()),
            auto_gain: AutoGain::new(AutoGainOptions::default(), FRAME_SIZE as f32 / SAMPLE_RATE as f32),
            limiter: Limiter::new(SAMPLE_RATE as f32, Limiter::DEFAULT_CEILING_DB),
            output_gain: 1.0,
            stats: PipelineStats::default(),
            clean_in: vec![0.0; FRAME_SIZE],
            clean_ref: vec![0.0; FRAME_SIZE],
            stage: vec![0.0; FRAME_SIZE],
            iso_stage: vec![0.0; FRAME_SIZE],
            voice_focus_tuning: VoiceFocusOptions::default(),
            dereverb_tuning: DereverbOptions::default(),
        };
        this.set_config(cfg)?;
        Ok(this)
    }

    /// Attach or replace the optional external voice isolator (e.g. VoxLock).
    pub fn set_external_isolator(&mut self, isolator: Option<Box<dyn VoiceIsolator>>) {
        self.external_isolator = isolator;
    }

    /// Name of the active voice isolator when `voice_focus` is enabled.
    pub fn active_isolator_name(&self) -> Option<&'static str> {
        if !self.cfg.voice_focus {
            return None;
        }
        match &self.external_isolator {
            Some(iso) => Some(iso.name()),
            None => Some("Built-in Hush"),
        }
    }

    /// Set the on-disk path of the optional downloadable DPDFNet8 model.
    pub fn set_dpdfnet8_path(&mut self, path: Option<PathBuf>) -> Result<()> {
        if self.dpdfnet8_path != path {
            self.dpdfnet8_path = path;
            if self.cfg.noise_model == NoiseModel::DpdfNet8 {
                self.ns = NoiseSuppressor::new(
                    NoiseModel::DpdfNet8,
                    Self::ns_options(&self.cfg),
                    self.dpdfnet8_path.as_deref(),
                )?;
            }
        }
        Ok(())
    }

    fn ns_options(cfg: &PipelineConfig) -> DfOptions {
        DfOptions {
            atten_lim_db: if cfg.noise_cancellation { cfg.noise_attenuation_db.max(0.0) } else { 0.0 },
            ..Default::default()
        }
    }

    fn front_end_options(&self, cfg: &PipelineConfig) -> FrontEndOptions {
        FrontEndOptions {
            high_pass: cfg.high_pass,
            echo_cancellation: cfg.echo_cancellation,
            neural_echo: cfg.neural_echo,
            tuning: self.echo_tuning,
        }
    }

    pub fn config(&self) -> &PipelineConfig {
        &self.cfg
    }

    /// Preload optional built-in stages that may be toggled during a call without stalling the
    /// audio thread.
    pub fn preload(&mut self) -> Result<()> {
        if self.voice_focus.is_none() && self.cfg.voice_focus {
            let mut vf = VoiceFocus::new(self.ns.config(), VoiceFocusOptions::default())?;
            vf.set_options(VoiceFocusOptions {
                strength: self.cfg.voice_focus_strength,
                ..self.voice_focus_tuning
            });
            self.voice_focus = Some(vf);
        }
        Ok(())
    }

    pub fn set_config(&mut self, cfg: PipelineConfig) -> Result<()> {
        let front_end = self.front_end_options(&cfg);
        self.front_end.set_options(front_end);

        if cfg.noise_model != self.loaded_noise_model {
            self.ns = NoiseSuppressor::new(cfg.noise_model, Self::ns_options(&cfg), self.dpdfnet8_path.as_deref())?;
            self.loaded_noise_model = cfg.noise_model;
        } else {
            self.ns.set_options(Self::ns_options(&cfg));
        }

        // Keep embedded Hush active alongside any external speaker-identity isolator (VoxLock):
        // Hush suppresses quieter distant talkers even when timbre matches the main speaker,
        // while VoxLock suppresses loud nearby talkers by speaker identity.
        if cfg.voice_focus && self.voice_focus.is_none() {
            self.voice_focus = Some(VoiceFocus::new(self.ns.config(), VoiceFocusOptions::default())?);
        }
        if let Some(vf) = self.voice_focus.as_mut() {
            vf.set_options(VoiceFocusOptions {
                strength: if cfg.voice_focus { cfg.voice_focus_strength } else { 0.0 },
                ..self.voice_focus_tuning
            });
        }
        if !cfg.voice_focus && self.cfg.voice_focus {
            if let Some(iso) = self.external_isolator.as_mut() {
                iso.reset();
            }
        }

        if cfg.dereverb {
            let strength = cfg.dereverb_strength.clamp(0.0, 1.0);
            match self.dereverb.as_mut() {
                Some(d) => d.set_strength(strength),
                None => {
                    let c = self.ns.config();
                    let hz_per_bin = c.sr as f32 / c.fft_size as f32;
                    self.dereverb = Some(Dereverb::new(
                        c.n_freqs(),
                        hz_per_bin,
                        DereverbOptions { strength, ..self.dereverb_tuning },
                    ));
                }
            }
        } else {
            self.dereverb = None;
        }

        self.studio.set_options(StudioVoiceOptions {
            enabled: cfg.studio_voice,
            strength: cfg.studio_voice_strength,
            noise_gate: cfg.noise_gate,
        });

        if cfg.auto_gain && !self.cfg.auto_gain {
            self.auto_gain.reset();
        }
        self.auto_gain.set_options(AutoGainOptions {
            target_db: cfg.target_level_db.clamp(-40.0, -6.0),
            ..self.auto_gain.options()
        });
        if cfg.limiter && !self.cfg.limiter {
            self.limiter.reset();
        }
        self.cfg = cfg;
        Ok(())
    }

    /// Totals since creation or the last reset.
    pub fn stats(&self) -> PipelineStats {
        self.stats
    }

    pub fn reset_stats(&mut self) {
        self.stats = PipelineStats::default();
    }

    /// Algorithmic delay from input to output in samples.
    pub fn latency_samples(&self) -> usize {
        let iso_latency = if self.cfg.voice_focus {
            self.external_isolator.as_ref().map_or(0, |i| i.latency_samples())
        } else {
            0
        };
        self.front_end.latency_samples() + self.ns.latency_samples() + iso_latency
    }

    /// Echo-canceller measurements.
    pub fn echo_stats(&self) -> EchoStats {
        self.front_end.stats()
    }

    /// Feed one 10 ms frame of what is being played through the loudspeakers. Call it for
    /// every rendered frame while echo cancellation is on, ideally just before the
    /// microphone frame captured at the same time.
    pub fn process_reference(&mut self, reference: &[f32]) -> Result<()> {
        if reference.len() != FRAME_SIZE {
            bail!("the pipeline works on frames of {FRAME_SIZE} samples");
        }
        let _no_denormals = crate::dsp::denormal::NoDenormals::new();
        let mut clean_ref = std::mem::take(&mut self.clean_ref);
        sanitize_frame(reference, &mut clean_ref);
        let result = self.front_end.process_reference(&clean_ref);
        self.clean_ref = clean_ref;
        result
    }

    /// Process one 10 ms frame.
    pub fn process(&mut self, input: &[f32], output: &mut [f32]) -> Result<FrameInfo> {
        if input.len() != FRAME_SIZE || output.len() != FRAME_SIZE {
            bail!("the pipeline works on frames of {FRAME_SIZE} samples");
        }
        let _no_denormals = crate::dsp::denormal::NoDenormals::new();
        let mut clean_in = std::mem::take(&mut self.clean_in);
        sanitize_frame(input, &mut clean_in);
        let mut stage = std::mem::take(&mut self.stage);
        let mut iso_stage = std::mem::take(&mut self.iso_stage);
        let result = self.process_inner(&clean_in, &mut stage, &mut iso_stage, output);
        for x in output.iter_mut() {
            if !x.is_finite() {
                *x = 0.0;
            }
        }
        self.clean_in = clean_in;
        self.stage = stage;
        self.iso_stage = iso_stage;
        result
    }

    fn process_inner(
        &mut self,
        input: &[f32],
        stage: &mut [f32],
        iso_stage: &mut [f32],
        output: &mut [f32],
    ) -> Result<FrameInfo> {
        self.front_end.process_capture(input, stage)?;
        let mut hook_error = None;
        let mut dereverb = self.dereverb.as_mut();
        // Run WPE dereverberation BEFORE the neural noise suppressor where the complex spectrum
        // preserves linear room-reflection phase (+0.11 PESQ over post-NS WPE).
        let mut pre = |spec: &mut [num_complex::Complex32]| {
            if let Some(d) = dereverb.as_mut() {
                d.process_frame(spec);
            }
        };
        let mut voice_focus = self.voice_focus.as_mut().filter(|_| self.cfg.voice_focus);
        let mut post = |frame: SpectralFrame<'_>| {
            if let Some(vf) = voice_focus.as_mut() {
                if let Err(e) = vf.process(frame.noisy, frame.enhanced) {
                    hook_error = Some(e);
                }
            }
        };
        let lsnr = self.ns.process_with_hooks(stage, output, Some(&mut pre), Some(&mut post))?;
        if let Some(e) = hook_error {
            return Err(e);
        }

        // External target-speaker isolator (e.g. VoxLock), when installed and voice focus is on.
        if self.cfg.voice_focus {
            if let Some(isolator) = self.external_isolator.as_mut() {
                let strength = self.cfg.voice_focus_strength.clamp(0.0, 1.0);
                isolator.process_frame(output, iso_stage, strength)?;
                output.copy_from_slice(iso_stage);
            }
        }

        // Activity is judged on the cleaned signal, before Studio Voice / gain.
        let speech = self.speech.update(level::measure(output).rms_db, lsnr);

        // Studio Voice (clarity EQ, de-esser, vocal compressor) & optional pause noise gate.
        self.studio.process(output, speech);

        let mut gain_db = 0.0;
        if self.cfg.auto_gain {
            gain_db += self.auto_gain.process(output, speech);
        }
        // The fixed gain is ramped across the frame when it changes.
        let wanted = level::db_to_amplitude(self.cfg.output_gain_db.clamp(-60.0, 30.0));
        if wanted != 1.0 || self.output_gain != 1.0 {
            let step = (wanted - self.output_gain) / FRAME_SIZE as f32;
            let mut g = self.output_gain;
            for x in output.iter_mut() {
                g += step;
                *x *= g;
            }
            self.output_gain = wanted;
            gain_db += level::amplitude_to_db(wanted);
        }
        let limiter_reduction_db = if self.cfg.limiter { self.limiter.process(output) } else { 0.0 };

        self.stats.frames += 1;
        self.stats.speech_frames += speech as u64;
        Ok(FrameInfo {
            lsnr,
            input: level::measure(input),
            output: level::measure(output),
            speech,
            gain_db,
            limiter_reduction_db,
        })
    }
}

/// Replace any non-finite (`NaN`/`Inf`) driver glitch with silence and clamp extreme out-of-range
/// spikes so IIR filters, adaptive RLS matrices, and neural states can never be poisoned.
#[inline]
fn sanitize_frame(src: &[f32], dst: &mut [f32]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = if s.is_finite() { s.clamp(-1.5, 1.5) } else { 0.0 };
    }
}
