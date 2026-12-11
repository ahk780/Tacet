//! Streaming DeepFilterNet3 runtime.
//!
//! DeepFilterNet (Schröter et al., <https://github.com/Rikorose/DeepFilterNet>, MIT/Apache-2.0)
//! is a two-stage full-band (48 kHz) speech-enhancement network: an ERB-band gain stage that
//! shapes the spectral envelope, followed by a "deep filtering" stage that applies a short
//! complex FIR filter across time to each of the lowest frequency bins to restore the
//! periodic fine structure of speech.
//!
//! This module is Tacet's own runtime for networks exported in the DeepFilterNet3 format
//! (`enc.onnx`, `erb_dec.onnx`, `df_dec.onnx`, `config.ini`). The feature extraction follows
//! the reference implementation (`libDF`) so the features match what the networks were
//! trained on, but the runtime is restructured for a real-time voice pipeline:
//!
//! * [`DfCore`] works purely on spectra, so several networks can share one STFT. Tacet uses
//!   that to run a 16 kHz background-voice network on the lower bins of the 48 kHz
//!   transform with exact time alignment and no resampler.
//! * [`DeepFilter`] adds the STFT and a [`SpectralHook`] through which later stages
//!   (residual-echo suppression, de-reverberation, voice focus) modify the enhanced spectrum
//!   before synthesis, so the whole chain adds no latency beyond one transform.
//! * Digital silence is handled without corrupting the feature normalisers and without
//!   replaying stale frames when the signal returns.
//! * The attenuation limit is smoothed, so switching noise cancellation on and off (or
//!   moving a strength slider) never clicks and never changes the latency.

use std::collections::VecDeque;
use std::io::Cursor;

use anyhow::{anyhow, bail, Context, Result};
use num_complex::Complex32;
use tract_core::internal::DimLike;
use tract_core::plan::{SimplePlan, SimpleState};
use tract_onnx::prelude::*;
use tract_onnx::tract_hir::infer::{GenericFactoid, ShapeFactoid};
use tract_pulse::model::{PulsedModel, PulsedModelExt};

use crate::dsp::stft::{StftAnalyzer, StftSynthesizer};

/// Initial values of the ERB log-energy mean normaliser (dB), interpolated across bands.
const MEAN_NORM_INIT: [f32; 2] = [-60.0, -90.0];
/// Initial values of the complex-spectrum unit normaliser, interpolated across bins.
const UNIT_NORM_INIT: [f32; 2] = [0.001, 0.0001];
/// Mean power below which a hop counts as digital silence (-100 dBFS).
const SILENCE_POWER: f32 = 1e-10;
/// Consecutive silent hops after which the network is no longer evaluated.
const SILENT_HOPS_BEFORE_SLEEP: usize = 50;
/// Per-frame smoothing of the attenuation-limit mix (time constant of about 50 ms).
const MIX_SMOOTHING: f32 = 0.2;

/// The embedded default model: DeepFilterNet3 (48 kHz, 20 ms window, 10 ms hop, 20 ms look-ahead).
pub fn default_model() -> DfModel<'static> {
    DfModel {
        enc: include_bytes!("../../models/dfn3/enc.onnx"),
        erb_dec: include_bytes!("../../models/dfn3/erb_dec.onnx"),
        df_dec: include_bytes!("../../models/dfn3/df_dec.onnx"),
        config: include_str!("../../models/dfn3/config.ini"),
    }
}

/// The embedded background-voice model: Hush (16 kHz, 20 ms window, 10 ms hop, no look-ahead),
/// a DeepFilterNet3-format network trained to keep the dominant talker and remove competing
/// voices as well as noise. See `models/hush/` for its licence.
pub fn voice_focus_model() -> DfModel<'static> {
    DfModel {
        enc: include_bytes!("../../models/hush/enc.onnx"),
        erb_dec: include_bytes!("../../models/hush/erb_dec.onnx"),
        df_dec: include_bytes!("../../models/hush/df_dec.onnx"),
        config: include_str!("../../models/hush/config.ini"),
    }
}

/// Raw model files of a DeepFilterNet3-format export.
#[derive(Clone, Copy)]
pub struct DfModel<'a> {
    pub enc: &'a [u8],
    pub erb_dec: &'a [u8],
    pub df_dec: &'a [u8],
    pub config: &'a str,
}

/// Owned variant of [`DfModel`] for models loaded from disk (e.g. the low-latency variant).
#[derive(Clone)]
pub struct DfModelOwned {
    pub enc: Vec<u8>,
    pub erb_dec: Vec<u8>,
    pub df_dec: Vec<u8>,
    pub config: String,
}

impl DfModelOwned {
    /// Load `enc.onnx`, `erb_dec.onnx`, `df_dec.onnx` and `config.ini` from a directory.
    pub fn from_dir(dir: &std::path::Path) -> Result<Self> {
        let read = |name: &str| {
            std::fs::read(dir.join(name)).with_context(|| format!("reading {}", dir.join(name).display()))
        };
        Ok(Self {
            enc: read("enc.onnx")?,
            erb_dec: read("erb_dec.onnx")?,
            df_dec: read("df_dec.onnx")?,
            config: String::from_utf8(read("config.ini")?).context("config.ini is not UTF-8")?,
        })
    }

    pub fn as_model(&self) -> DfModel<'_> {
        DfModel { enc: &self.enc, erb_dec: &self.erb_dec, df_dec: &self.df_dec, config: &self.config }
    }
}

/// Network hyper-parameters read from the model's `config.ini`.
#[derive(Debug, Clone, PartialEq)]
pub struct DfConfig {
    pub sr: usize,
    pub fft_size: usize,
    pub hop_size: usize,
    pub nb_erb: usize,
    pub nb_df: usize,
    pub min_nb_erb_freqs: usize,
    pub df_order: usize,
    pub df_lookahead: usize,
    pub conv_lookahead: usize,
    /// Smoothing factor of the feature normalisers.
    pub alpha: f32,
}

impl DfConfig {
    pub fn parse(ini: &str) -> Result<Self> {
        let ini = Ini::parse(ini);
        let model_type = ini.get("train", "model").unwrap_or("deepfilternet3");
        if model_type != "deepfilternet3" {
            bail!("unsupported model type `{model_type}` (only DeepFilterNet3-format exports are supported)");
        }
        let df = |key: &str| ini.get("df", key);
        let net = |key: &str| ini.get("deepfilternet", key);
        let num = |v: Option<&str>, name: &str| -> Result<usize> {
            v.ok_or_else(|| anyhow!("missing `{name}` in model config"))?
                .trim()
                .parse::<usize>()
                .with_context(|| format!("parsing `{name}` in model config"))
        };
        let sr = num(df("sr"), "sr")?;
        let hop_size = num(df("hop_size"), "hop_size")?;
        let alpha = match df("norm_alpha") {
            Some(a) => a.trim().parse::<f32>().context("parsing norm_alpha")?,
            None => {
                let tau = df("norm_tau")
                    .ok_or_else(|| anyhow!("missing `norm_tau` in model config"))?
                    .trim()
                    .parse::<f32>()
                    .context("parsing norm_tau")?;
                norm_alpha(sr, hop_size, tau)
            }
        };
        let cfg = Self {
            sr,
            fft_size: num(df("fft_size"), "fft_size")?,
            hop_size,
            nb_erb: num(df("nb_erb"), "nb_erb")?,
            nb_df: num(df("nb_df"), "nb_df")?,
            min_nb_erb_freqs: num(df("min_nb_erb_freqs"), "min_nb_erb_freqs")?,
            df_order: num(df("df_order").or(net("df_order")), "df_order")?,
            df_lookahead: num(df("df_lookahead").or(net("df_lookahead")), "df_lookahead")?,
            conv_lookahead: num(net("conv_lookahead"), "conv_lookahead")?,
            alpha,
        };
        if cfg.hop_size * 2 != cfg.fft_size {
            bail!("unsupported STFT geometry: fft {} / hop {}", cfg.fft_size, cfg.hop_size);
        }
        if cfg.lookahead() >= cfg.df_order {
            bail!("unsupported model: look-ahead {} must be smaller than the filter order {}", cfg.lookahead(), cfg.df_order);
        }
        if cfg.nb_df > cfg.n_freqs() || cfg.nb_erb == 0 || cfg.df_order == 0 {
            bail!("inconsistent model config: {cfg:?}");
        }
        Ok(cfg)
    }

    pub fn n_freqs(&self) -> usize {
        self.fft_size / 2 + 1
    }

    /// Frames of look-ahead the network needs before it can emit a frame.
    pub fn lookahead(&self) -> usize {
        self.conv_lookahead.max(self.df_lookahead)
    }

    /// End-to-end algorithmic delay in samples (STFT overlap plus look-ahead).
    pub fn latency_samples(&self) -> usize {
        (self.fft_size - self.hop_size) + self.lookahead() * self.hop_size
    }
}

/// Runtime tuning of the enhancer. All fields can be changed while running.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DfOptions {
    /// Maximum noise attenuation in dB. `>= 100` means unlimited; `0` bypasses enhancement
    /// (the signal still takes the same path, so the latency does not change).
    pub atten_lim_db: f32,
    /// Post-filter strength (`0` disables it). The post-filter slightly over-attenuates bins
    /// the network already attenuated, which deepens suppression between speech harmonics.
    pub post_filter_beta: f32,
    /// Local SNR (dB) below which a frame is treated as noise only and fully attenuated.
    pub min_db_thresh: f32,
    /// Local SNR (dB) above which a frame is treated as clean and passed through.
    pub max_db_erb_thresh: f32,
    /// Local SNR (dB) above which only the gain stage is applied (deep filtering skipped).
    pub max_db_df_thresh: f32,
}

impl Default for DfOptions {
    /// Both stages run on every frame.
    ///
    /// The network's local-SNR output is bounded to -15..35 dB, so these thresholds never
    /// trigger. That is deliberate: DeepFilterNet3 trains the gain stage only for the bins
    /// above the deep-filtering range, so skipping deep filtering on "cleaner" frames (as
    /// lower thresholds would) applies untrained gains to the speech band. On a 6 dB SNR
    /// test clip that costs about 14 dB of SI-SDR.
    fn default() -> Self {
        Self {
            atten_lim_db: 100.0,
            post_filter_beta: 0.0,
            min_db_thresh: -15.0,
            max_db_erb_thresh: 35.0,
            max_db_df_thresh: 35.0,
        }
    }
}

impl DfOptions {
    /// Fraction of the unprocessed signal mixed back in (`0` = full enhancement, `1` = bypass).
    fn mix(&self) -> f32 {
        let lim = self.atten_lim_db.abs();
        if lim >= 100.0 {
            0.0
        } else {
            10f32.powf(-lim / 20.0)
        }
    }
}

/// How [`DfCore::process_spectrum`] should treat the newest frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameMode {
    /// Ordinary audio.
    Normal,
    /// Digital silence: process as usual but do not let it drag the feature normalisers.
    Silent,
    /// Every buffered frame is silent: skip the network and emit silence.
    Asleep,
}

/// Outcome of one processed frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DfFrame {
    /// Local SNR estimate in dB (roughly -15..35) for the newest frame, when the network ran.
    pub lsnr: Option<f32>,
}

type StreamState = TypedSimpleState;

/// The spectral core of a DeepFilterNet3-format network: features, network evaluation and
/// frame alignment. It consumes one noisy spectrum per call and produces the enhanced
/// spectrum of the frame `lookahead` hops earlier.
pub struct DfCore {
    cfg: DfConfig,
    opts: DfOptions,
    mix_target: f32,
    mix: f32,
    enc: StreamState,
    erb_dec: StreamState,
    df_dec: StreamState,
    erb_widths: Vec<usize>,
    mean_norm: Vec<f32>,
    unit_norm: Vec<f32>,
    feat_erb: Vec<f32>,
    feat_spec: Vec<f32>,
    /// Most recent noisy spectra, oldest first (`df_order` frames).
    rolling_x: VecDeque<Vec<Complex32>>,
    /// Noisy spectra awaiting their ERB gains, oldest first (`df_order + conv_lookahead` frames).
    rolling_y: VecDeque<Vec<Complex32>>,
}

impl DfCore {
    pub fn with_model(model: DfModel<'_>, opts: DfOptions) -> Result<Self> {
        let cfg = DfConfig::parse(model.config)?;
        let n_freqs = cfg.n_freqs();

        // Encoder: its output shapes define the decoder inputs, so they are read back from
        // the graph instead of being recomputed from hyper-parameters.
        let (enc, enc_shapes) = load_streaming(
            model.enc,
            &[("feat_erb", vec![1, 1, 1, cfg.nb_erb], 2), ("feat_spec", vec![1, 2, 1, cfg.nb_df], 2)],
            &["e0", "e1", "e2", "e3", "emb", "c0", "lsnr"],
        )
        .context("loading DeepFilterNet encoder")?;
        let shape = |i: usize| enc_shapes[i].clone();
        let (e0, e1, e2, e3, emb, c0) = (shape(0), shape(1), shape(2), shape(3), shape(4), shape(5));
        if emb.len() != 3 || [&e0, &e1, &e2, &e3, &c0].iter().any(|s| s.len() != 4) {
            bail!("unexpected encoder output ranks: {enc_shapes:?}");
        }
        let (erb_dec, _) = load_streaming(
            model.erb_dec,
            &[("emb", emb.clone(), 1), ("e3", e3, 2), ("e2", e2, 2), ("e1", e1, 2), ("e0", e0, 2)],
            &["m"],
        )
        .context("loading DeepFilterNet ERB decoder")?;
        let (df_dec, _) = load_streaming(model.df_dec, &[("emb", emb, 1), ("c0", c0, 2)], &["coefs"])
            .context("loading DeepFilterNet DF decoder")?;

        let erb_widths = erb_filterbank(cfg.sr, cfg.fft_size, cfg.nb_erb, cfg.min_nb_erb_freqs);
        let zero_frame = || vec![Complex32::default(); n_freqs];
        let mix = opts.mix();
        Ok(Self {
            opts,
            mix_target: mix,
            mix,
            enc,
            erb_dec,
            df_dec,
            erb_widths,
            mean_norm: linspace(MEAN_NORM_INIT[0], MEAN_NORM_INIT[1], cfg.nb_erb),
            unit_norm: linspace(UNIT_NORM_INIT[0], UNIT_NORM_INIT[1], cfg.nb_df),
            feat_erb: vec![0.0; cfg.nb_erb],
            feat_spec: vec![0.0; 2 * cfg.nb_df],
            rolling_x: (0..cfg.df_order).map(|_| zero_frame()).collect(),
            rolling_y: (0..cfg.df_order + cfg.conv_lookahead).map(|_| zero_frame()).collect(),
            cfg,
        })
    }

    pub fn config(&self) -> &DfConfig {
        &self.cfg
    }

    pub fn erb_widths(&self) -> &[usize] {
        &self.erb_widths
    }

    pub fn options(&self) -> DfOptions {
        self.opts
    }

    /// Change the runtime options. A new attenuation limit is approached smoothly.
    pub fn set_options(&mut self, opts: DfOptions) {
        self.opts = opts;
        self.mix_target = opts.mix();
    }

    /// The noisy spectrum of the frame most recently emitted by [`Self::process_spectrum`].
    pub fn delayed_noisy(&self) -> &[Complex32] {
        &self.rolling_x[self.rolling_x.len() - 1 - self.cfg.lookahead()]
    }

    /// Push the newest noisy spectrum and write the enhanced spectrum of the frame
    /// `lookahead` hops earlier to `out`.
    pub fn process_spectrum(&mut self, newest: &[Complex32], mode: FrameMode, out: &mut [Complex32]) -> Result<DfFrame> {
        let n_freqs = self.cfg.n_freqs();
        if newest.len() != n_freqs || out.len() != n_freqs {
            bail!("expected spectra of {n_freqs} bins (got {} in / {} out)", newest.len(), out.len());
        }
        // Rotate the frame histories, reusing the oldest buffers for the newest frame.
        let mut x = self.rolling_x.pop_front().expect("history is never empty");
        x.copy_from_slice(newest);
        self.rolling_x.push_back(x);
        let mut y = self.rolling_y.pop_front().expect("history is never empty");
        y.copy_from_slice(newest);
        self.rolling_y.push_back(y);

        self.mix += (self.mix_target - self.mix) * MIX_SMOOTHING;
        if (self.mix - self.mix_target).abs() < 1e-4 {
            self.mix = self.mix_target;
        }
        let bypass = self.mix >= 1.0;

        let df_order = self.cfg.df_order;
        let nb_df = self.cfg.nb_df;
        let y_target = df_order - 1;
        let x_target = self.rolling_x.len() - 1 - self.cfg.lookahead();

        if mode == FrameMode::Asleep {
            out.fill(Complex32::default());
            return Ok(DfFrame { lsnr: None });
        }
        // Keep the feature normalisers tracking the signal level even while bypassed, so
        // re-enabling enhancement does not start from stale statistics.
        self.compute_features(mode == FrameMode::Normal);
        if bypass {
            out.copy_from_slice(&self.rolling_x[x_target]);
            return Ok(DfFrame { lsnr: None });
        }

        let (lsnr, gains, coefs) = self.run_network()?;
        if let Some(gains) = gains.as_deref() {
            apply_band_gains(&mut self.rolling_y[y_target], gains, &self.erb_widths);
        }
        out.copy_from_slice(&self.rolling_y[y_target]);
        if let Some(coefs) = coefs.as_deref() {
            // Deep filtering: out[f] = sum_i x[t - order + 1 + i][f] * c[f][i]
            out[..nb_df].fill(Complex32::default());
            for (i, frame) in self.rolling_x.iter().enumerate() {
                for (f, (o, x)) in out[..nb_df].iter_mut().zip(&frame[..nb_df]).enumerate() {
                    let k = (f * df_order + i) * 2;
                    *o += x * Complex32::new(coefs[k], coefs[k + 1]);
                }
            }
        }
        let noisy = &self.rolling_x[x_target];
        if gains.is_some() && self.opts.post_filter_beta > 0.0 {
            post_filter(noisy, out, self.opts.post_filter_beta);
        }
        if self.mix > 0.0 {
            let mix = self.mix;
            for (e, n) in out.iter_mut().zip(noisy.iter()) {
                *e = *e * (1.0 - mix) + n * mix;
            }
        }
        Ok(DfFrame { lsnr: Some(lsnr) })
    }

    /// Compute the network input features from the newest noisy frame.
    fn compute_features(&mut self, update_norm: bool) {
        let spec = self.rolling_x.back().expect("history is never empty");
        let alpha = self.cfg.alpha;
        // ERB log-energy features with exponential mean normalisation.
        let mut bin = 0;
        for ((feat, &width), state) in self.feat_erb.iter_mut().zip(&self.erb_widths).zip(self.mean_norm.iter_mut()) {
            let mut e = 0.0f32;
            for x in &spec[bin..bin + width] {
                e += x.norm_sqr();
            }
            bin += width;
            let db = 10.0 * (e / width as f32 + 1e-10).log10();
            if update_norm {
                *state = db * (1.0 - alpha) + *state * alpha;
            }
            *feat = (db - *state) / 40.0;
        }
        // Complex spectrum of the lowest bins with exponential unit normalisation, laid out
        // as [all real parts, all imaginary parts].
        let nb_df = self.cfg.nb_df;
        let (re, im) = self.feat_spec.split_at_mut(nb_df);
        for (((x, state), re), im) in spec[..nb_df].iter().zip(self.unit_norm.iter_mut()).zip(re).zip(im) {
            if update_norm {
                *state = x.norm() * (1.0 - alpha) + *state * alpha;
            }
            let scale = 1.0 / state.sqrt();
            *re = x.re * scale;
            *im = x.im * scale;
        }
    }

    /// Run encoder and decoders. Returns `(lsnr, erb_gains, df_coefs)`.
    #[allow(clippy::type_complexity)]
    fn run_network(&mut self) -> Result<(f32, Option<Vec<f32>>, Option<Vec<f32>>)> {
        let cfg = &self.cfg;
        let feat_erb = Tensor::from_shape(&[1, 1, 1, cfg.nb_erb], &self.feat_erb)?;
        let feat_spec = Tensor::from_shape(&[1, 2, 1, cfg.nb_df], &self.feat_spec)?;
        let mut enc_out = self.enc.run(tvec!(feat_erb.into(), feat_spec.into()))?;
        if enc_out.len() != 7 {
            bail!("encoder produced {} outputs, expected 7", enc_out.len());
        }
        let lsnr = *enc_out.pop().unwrap().try_as_plain_ram()?.as_slice::<f32>()?.first().context("empty lsnr output")?;
        let c0 = enc_out.pop().unwrap();
        let emb = enc_out.pop().unwrap();
        let e3 = enc_out.pop().unwrap();
        let e2 = enc_out.pop().unwrap();
        let e1 = enc_out.pop().unwrap();
        let e0 = enc_out.pop().unwrap();

        let o = &self.opts;
        // Stage selection from the local SNR, as in the reference implementation.
        let (apply_gains, zero_gains, apply_df) = if lsnr < o.min_db_thresh {
            (false, true, false)
        } else if lsnr > o.max_db_erb_thresh {
            (false, false, false)
        } else if lsnr > o.max_db_df_thresh {
            (true, false, false)
        } else {
            (true, false, true)
        };

        // Both decoders are streaming models with internal state, so they are evaluated on
        // every frame to stay aligned with the encoder even when their output is not used.
        let m = self.erb_dec.run(tvec!(emb.clone(), e3, e2, e1, e0))?;
        let coefs = self.df_dec.run(tvec!(emb, c0))?;

        let gains = if apply_gains {
            let m = m.first().context("ERB decoder produced no output")?;
            let m = m.try_as_plain_ram()?.as_slice::<f32>()?.to_vec();
            if m.len() != cfg.nb_erb {
                bail!("ERB decoder produced {} gains, expected {}", m.len(), cfg.nb_erb);
            }
            Some(m)
        } else if zero_gains {
            Some(vec![0.0; cfg.nb_erb])
        } else {
            None
        };
        let coefs = if apply_df {
            let c = coefs.first().context("DF decoder produced no output")?;
            let c = c.try_as_plain_ram()?.as_slice::<f32>()?.to_vec();
            if c.len() != cfg.nb_df * cfg.df_order * 2 {
                bail!("DF decoder produced {} values, expected {}", c.len(), cfg.nb_df * cfg.df_order * 2);
            }
            Some(c)
        } else {
            None
        };
        Ok((lsnr, gains, coefs))
    }
}

/// Per-frame information handed to a [`SpectralHook`].
pub struct SpectralFrame<'a> {
    /// The input ("noisy") spectrum of the frame being emitted.
    pub noisy: &'a [Complex32],
    /// The enhanced spectrum of the same frame; the hook may modify it in place.
    pub enhanced: &'a mut [Complex32],
    /// Local SNR estimate (dB, roughly -15..35) of the newest frame; `None` while the
    /// network is bypassed or resting.
    pub lsnr: Option<f32>,
    /// Whether the newest input hop was digital silence.
    pub silent: bool,
}

/// Callback that post-processes the enhanced spectrum before it is synthesised.
pub type SpectralHook<'a> = &'a mut dyn FnMut(SpectralFrame<'_>);

/// A streaming time-domain enhancer: STFT, [`DfCore`], optional spectral hook, inverse STFT.
pub struct DeepFilter {
    core: DfCore,
    analyzer: StftAnalyzer,
    synthesizer: StftSynthesizer,
    spec_in: Vec<Complex32>,
    spec_out: Vec<Complex32>,
    silent_hops: usize,
    last_lsnr: Option<f32>,
}

impl DeepFilter {
    /// Build an enhancer from the embedded default model.
    pub fn new(opts: DfOptions) -> Result<Self> {
        Self::with_model(default_model(), opts)
    }

    pub fn with_model(model: DfModel<'_>, opts: DfOptions) -> Result<Self> {
        let core = DfCore::with_model(model, opts)?;
        let (fft, hop, n) = (core.cfg.fft_size, core.cfg.hop_size, core.cfg.n_freqs());
        Ok(Self {
            core,
            analyzer: StftAnalyzer::new(fft, hop),
            synthesizer: StftSynthesizer::new(fft, hop),
            spec_in: vec![Complex32::default(); n],
            spec_out: vec![Complex32::default(); n],
            silent_hops: 0,
            last_lsnr: None,
        })
    }

    pub fn config(&self) -> &DfConfig {
        &self.core.cfg
    }

    pub fn sample_rate(&self) -> usize {
        self.core.cfg.sr
    }

    pub fn hop_size(&self) -> usize {
        self.core.cfg.hop_size
    }

    pub fn latency_samples(&self) -> usize {
        self.core.cfg.latency_samples()
    }

    pub fn erb_widths(&self) -> &[usize] {
        &self.core.erb_widths
    }

    pub fn options(&self) -> DfOptions {
        self.core.opts
    }

    pub fn set_options(&mut self, opts: DfOptions) {
        self.core.set_options(opts);
    }

    /// Local SNR estimate (dB) of the most recently analysed hop, if the network ran on it.
    pub fn last_lsnr(&self) -> Option<f32> {
        self.last_lsnr
    }

    /// Enhance one hop of audio. Returns the local SNR estimate when the network ran.
    pub fn process(&mut self, input: &[f32], output: &mut [f32]) -> Result<Option<f32>> {
        self.process_with_hook(input, output, None)
    }

    /// Enhance one hop of audio, letting `hook` post-process the enhanced spectrum.
    ///
    /// The hook is called on every hop, including bypassed and silent ones, with the frame
    /// that is about to be synthesised (delayed by the model look-ahead relative to `input`),
    /// so stateful hooks stay time-aligned.
    pub fn process_with_hook(
        &mut self,
        input: &[f32],
        output: &mut [f32],
        hook: Option<SpectralHook<'_>>,
    ) -> Result<Option<f32>> {
        self.process_with_hooks(input, output, None, hook)
    }

    /// Like [`Self::process_with_hook`], with an additional `pre` hook that may modify the
    /// input spectrum before the network sees it (used for de-reverberation).
    pub fn process_with_hooks(
        &mut self,
        input: &[f32],
        output: &mut [f32],
        pre: Option<&mut dyn FnMut(&mut [Complex32])>,
        mut hook: Option<SpectralHook<'_>>,
    ) -> Result<Option<f32>> {
        let hop = self.core.cfg.hop_size;
        if input.len() != hop || output.len() != hop {
            bail!("DeepFilter::process expects hops of {hop} samples (got {} in / {} out)", input.len(), output.len());
        }
        let _no_denormals = crate::dsp::denormal::NoDenormals::new();
        let power = input.iter().map(|x| x * x).sum::<f32>() / hop as f32;
        let silent = power < SILENCE_POWER;
        self.silent_hops = if silent { self.silent_hops + 1 } else { 0 };
        // Once every buffered frame is silent there is nothing to enhance and nothing in
        // flight, so the network can rest. Its recurrent state simply resumes afterwards.
        let mode = if self.silent_hops > SILENT_HOPS_BEFORE_SLEEP {
            FrameMode::Asleep
        } else if silent {
            FrameMode::Silent
        } else {
            FrameMode::Normal
        };

        self.analyzer.process(input, &mut self.spec_in);
        if let Some(pre) = pre {
            pre(&mut self.spec_in);
        }
        let frame = self.core.process_spectrum(&self.spec_in, mode, &mut self.spec_out)?;
        self.last_lsnr = frame.lsnr;
        if let Some(hook) = hook.as_mut() {
            hook(SpectralFrame {
                noisy: self.core.delayed_noisy(),
                enhanced: &mut self.spec_out,
                lsnr: frame.lsnr,
                silent,
            });
        }
        self.synthesizer.process(&mut self.spec_out, output);
        Ok(frame.lsnr)
    }
}

/// Load an ONNX graph whose time axis is symbolic and convert it into a stateful model that
/// consumes exactly one frame per call.
///
/// `inputs` lists `(name, shape, time_axis)`; the size given for the time axis is ignored.
/// Returns the runnable state and the per-frame shape of every requested output.
fn load_streaming(
    onnx: &[u8],
    inputs: &[(&str, Vec<usize>, usize)],
    outputs: &[&str],
) -> Result<(StreamState, Vec<Vec<usize>>)> {
    let mut model = tract_onnx::onnx()
        .with_ignore_output_shapes(true)
        .model_for_read(&mut Cursor::new(onnx))
        .context("parsing ONNX graph")?;
    let s = model.symbols.sym("S");
    for (i, (_, shape, time_axis)) in inputs.iter().enumerate() {
        let dims: TVec<GenericFactoid<TDim>> = shape
            .iter()
            .enumerate()
            .map(|(axis, &d)| GenericFactoid::Only(if axis == *time_axis { s.to_dim() } else { d.to_dim() }))
            .collect();
        model = model.with_input_fact(i, InferenceFact::dt_shape(f32::datum_type(), ShapeFactoid::closed(dims)))?;
    }
    model = model
        .with_input_names(inputs.iter().map(|(n, _, _)| *n))?
        .with_outputs_by_name(outputs.iter().copied())?;
    model.analyse(true).context("shape inference")?;
    let mut typed = model.into_typed().context("typing model")?;
    typed.declutter().context("decluttering model")?;
    let pulsed = PulsedModel::new(&typed, s, &1.to_dim()).context("converting model to streaming form")?;
    let mut shapes = Vec::with_capacity(outputs.len());
    for (i, name) in outputs.iter().enumerate() {
        let fact = pulsed.output_fact(i)?;
        let delay = fact.stream.as_ref().map_or(0, |s| s.delay);
        log::debug!("streaming output `{name}`: shape {:?}, delay {delay}", fact.shape);
        // The frame alignment in `DfCore::process_spectrum` assumes the graphs themselves add
        // no delay (the look-ahead is realised by the caller's frame histories).
        if delay != 0 {
            bail!("streaming conversion gave output `{name}` a delay of {delay} frames, which this runtime does not compensate");
        }
        let shape = fact
            .shape
            .iter()
            .map(|d| d.to_usize().map_err(|e| anyhow!("{e}")))
            .collect::<Result<Vec<usize>>>()
            .with_context(|| format!("output `{name}` has a non-constant per-frame shape"))?;
        shapes.push(shape);
    }
    let optimized = pulsed.into_typed()?.into_optimized().context("optimising model")?;
    let plan = SimplePlan::new(optimized)?;
    Ok((SimpleState::new(&plan)?, shapes))
}

/// ERB-scale filterbank as contiguous band widths in FFT bins (matches the training code).
pub fn erb_filterbank(sr: usize, fft_size: usize, nb_bands: usize, min_nb_freqs: usize) -> Vec<usize> {
    fn freq2erb(f: f32) -> f32 {
        9.265 * (f / (24.7 * 9.265)).ln_1p()
    }
    fn erb2freq(e: f32) -> f32 {
        24.7 * 9.265 * ((e / 9.265).exp() - 1.0)
    }
    let nyq = (sr / 2) as f32;
    let freq_width = sr as f32 / fft_size as f32;
    let erb_low = freq2erb(0.0);
    let erb_high = freq2erb(nyq);
    let step = (erb_high - erb_low) / nb_bands as f32;
    let min_nb = min_nb_freqs as i32;
    let mut erb = vec![0usize; nb_bands];
    let mut prev_freq = 0i32;
    let mut freq_over = 0i32;
    for i in 1..=nb_bands {
        let f = erb2freq(erb_low + i as f32 * step);
        let fb = (f / freq_width).round() as i32;
        let mut nb_freqs = fb - prev_freq - freq_over;
        if nb_freqs < min_nb {
            freq_over = min_nb - nb_freqs;
            nb_freqs = min_nb;
        } else {
            freq_over = 0;
        }
        erb[i - 1] = nb_freqs as usize;
        prev_freq = fb;
    }
    erb[nb_bands - 1] += 1; // fft_size / 2 + 1 bins in total
    let total: usize = erb.iter().sum();
    let n_freqs = fft_size / 2 + 1;
    if total > n_freqs {
        erb[nb_bands - 1] -= total - n_freqs;
    }
    debug_assert_eq!(erb.iter().sum::<usize>(), n_freqs);
    erb
}

/// Multiply each bin by the gain of the ERB band it belongs to.
pub fn apply_band_gains(spec: &mut [Complex32], gains: &[f32], widths: &[usize]) {
    let mut bin = 0;
    for (&g, &w) in gains.iter().zip(widths) {
        for x in &mut spec[bin..bin + w] {
            *x *= g;
        }
        bin += w;
    }
}

/// Post-filter from Valin et al., "A Perceptually-Motivated Approach for Low-Complexity,
/// Real-Time Enhancement of Fullband Speech" (as used by the reference implementation).
pub(crate) fn post_filter(noisy: &[Complex32], enh: &mut [Complex32], beta: f32) {
    let beta_p1 = beta + 1.0;
    let eps = 1e-12f32;
    let half_pi = std::f32::consts::FRAC_PI_2;
    for (n, e) in noisy.iter().zip(enh.iter_mut()) {
        let g = (e.norm() / (n.norm() + eps)).clamp(eps, 1.0);
        let g_sin = g * (g * half_pi).sin();
        let pf = beta_p1 / (1.0 + beta * (g / g_sin).powi(2));
        *e *= pf;
    }
}

fn linspace(start: f32, end: f32, n: usize) -> Vec<f32> {
    let step = (end - start) / (n.max(2) - 1) as f32;
    (0..n).map(|i| start + i as f32 * step).collect()
}

/// Normaliser smoothing factor for a time constant `tau` (seconds), rounded like the
/// training code so the features match exactly.
fn norm_alpha(sr: usize, hop_size: usize, tau: f32) -> f32 {
    let dt = hop_size as f32 / sr as f32;
    let alpha = (-dt / tau).exp();
    let mut a = 1.0f32;
    let mut precision = 3;
    while a >= 1.0 {
        let scale = 10f32.powi(precision);
        a = (alpha * scale).round() / scale;
        precision += 1;
    }
    a
}

/// Minimal INI reader: `[section]` headers and `key = value` lines.
struct Ini<'a> {
    entries: Vec<(&'a str, &'a str, &'a str)>,
}

impl<'a> Ini<'a> {
    fn parse(text: &'a str) -> Self {
        let mut section = "";
        let mut entries = Vec::new();
        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') || line.starts_with(';') {
                continue;
            }
            if let Some(name) = line.strip_prefix('[').and_then(|l| l.strip_suffix(']')) {
                section = name.trim();
            } else if let Some((k, v)) = line.split_once('=') {
                entries.push((section, k.trim(), v.trim()));
            }
        }
        Self { entries }
    }

    fn get(&self, section: &str, key: &str) -> Option<&'a str> {
        self.entries.iter().find(|(s, k, _)| *s == section && *k == key).map(|(_, _, v)| *v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic white noise in [-amp, amp] (xorshift), so tests need no RNG crate.
    fn white_noise(n: usize, amp: f32, seed: u32) -> Vec<f32> {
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

    fn run(df: &mut DeepFilter, x: &[f32]) -> Vec<f32> {
        let hop = df.hop_size();
        let mut y = vec![0.0; x.len()];
        for (i, o) in x.chunks_exact(hop).zip(y.chunks_exact_mut(hop)) {
            df.process(i, o).unwrap();
        }
        y
    }

    #[test]
    fn default_config_parses() {
        let cfg = DfConfig::parse(default_model().config).unwrap();
        assert_eq!(cfg.sr, 48_000);
        assert_eq!(cfg.fft_size, 960);
        assert_eq!(cfg.hop_size, 480);
        assert_eq!(cfg.nb_erb, 32);
        assert_eq!(cfg.nb_df, 96);
        assert_eq!(cfg.df_order, 5);
        assert_eq!(cfg.lookahead(), 2);
        assert_eq!(cfg.latency_samples(), 480 + 2 * 480);
        assert!((cfg.alpha - 0.99).abs() < 1e-6, "alpha = {}", cfg.alpha);
    }

    #[test]
    fn erb_filterbank_covers_all_bins() {
        let erb = erb_filterbank(48_000, 960, 32, 2);
        assert_eq!(erb.len(), 32);
        assert_eq!(erb.iter().sum::<usize>(), 481);
        assert!(erb.iter().all(|&w| w >= 2));
        assert!(erb[31] > erb[0]);
    }

    #[test]
    fn stationary_noise_is_strongly_attenuated() {
        let mut df = DeepFilter::new(DfOptions::default()).unwrap();
        let x = white_noise(48_000 * 3, 0.1, 7);
        let y = run(&mut df, &x);
        // Judge the last second, after the normalisers and the network have settled.
        let reduction = rms_db(&x[96_000..]) - rms_db(&y[96_000..]);
        assert!(reduction > 25.0, "white noise only reduced by {reduction:.1} dB");
    }

    #[test]
    fn bypass_is_a_pure_delay() {
        let mut df = DeepFilter::new(DfOptions { atten_lim_db: 0.0, ..Default::default() }).unwrap();
        let x = white_noise(48_000, 0.1, 3);
        let y = run(&mut df, &x);
        let lat = df.latency_samples();
        let err: f32 = x[..x.len() - lat].iter().zip(&y[lat..]).map(|(a, b)| (a - b).powi(2)).sum();
        let sig: f32 = x[..x.len() - lat].iter().map(|a| a * a).sum();
        let snr = 10.0 * (sig / err.max(1e-20)).log10();
        assert!(snr > 80.0, "bypass path is not transparent: {snr:.1} dB");
    }

    #[test]
    fn attenuation_limit_bounds_the_reduction() {
        let mut df = DeepFilter::new(DfOptions { atten_lim_db: 12.0, ..Default::default() }).unwrap();
        let x = white_noise(48_000 * 3, 0.1, 11);
        let y = run(&mut df, &x);
        let reduction = rms_db(&x[96_000..]) - rms_db(&y[96_000..]);
        assert!((10.0..13.5).contains(&reduction), "12 dB limit gave {reduction:.1} dB");
    }

    #[test]
    fn digital_silence_stays_silent_and_recovers() {
        let mut df = DeepFilter::new(DfOptions::default()).unwrap();
        let noise = white_noise(48_000, 0.1, 5);
        run(&mut df, &noise);
        let silence = vec![0.0f32; 48_000];
        let y = run(&mut df, &silence);
        assert!(y[24_000..].iter().all(|v| v.abs() < 1e-6));
        // Processing must resume normally afterwards.
        let y = run(&mut df, &white_noise(48_000 * 2, 0.1, 9));
        assert!(y.iter().all(|v| v.is_finite()));
    }
}
