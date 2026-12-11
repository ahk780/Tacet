//! Streaming DPDFNet (Dual-Path DeepFilterNet) 48 kHz High-Resolution runtime.
//!
//! DPDFNet (Rika et al., <https://github.com/ceva-ip/DPDFNet>, Apache-2.0) upgrades the
//! DeepFilterNet architecture with Dual-Path RNN blocks and full-band 48 kHz high-resolution
//! spectral modeling. It shares Tacet's exact 960-point / 480-hop Vorbis STFT grid with a
//! 4-frame internal lookahead (50 ms total algorithmic delay: 10 ms STFT overlap + 40 ms
//! lookahead), delivering major gains in PESQ, ESTOI, SI-SDR, DNSMOS, dereverberation, and
//! clean-speech transparency over DeepFilterNet3.

use std::collections::{HashMap, VecDeque};
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use anyhow::{anyhow, bail, Context, Result};
use num_complex::Complex32;
use tract_core::internal::DimLike;
use tract_onnx::prelude::*;

use super::dfn::{post_filter, DfConfig, DfOptions, SpectralFrame, SpectralHook};
use crate::dsp::stft::{StftAnalyzer, StftSynthesizer};

/// Mean power below which a hop counts as digital silence (-100 dBFS).
const SILENCE_POWER: f32 = 1e-10;
/// Consecutive silent hops after which the network rests.
const SILENT_HOPS_BEFORE_SLEEP: usize = 50;
/// Per-frame smoothing of the attenuation-limit wet/dry mix (~50 ms time constant).
const MIX_SMOOTHING: f32 = 0.2;
/// Internal lookahead of DPDFNet 48 kHz HR models (4 hops = 40 ms).
const LOOKAHEAD_HOPS: usize = 4;

/// The embedded default DPDFNet model: `dpdfnet2_48khz_hr.onnx` (Apache-2.0, 10.0 MB,
/// 48 kHz, 20 ms window, 10 ms hop, 40 ms lookahead, ~5.3x real-time on one CPU thread).
pub fn default_dpdfnet_model() -> &'static [u8] {
    include_bytes!("../../models/dpdfnet2/dpdfnet2_48khz_hr.onnx")
}

/// Metadata extracted from a DPDFNet ONNX export.
#[derive(Debug, Clone)]
pub struct DpdfMeta {
    pub sample_rate: usize,
    pub n_fft: usize,
    pub hop_length: usize,
    pub freq_bins: usize,
    pub state_size: usize,
    pub erb_norm_state_size: usize,
    pub erb_norm_init: Vec<f32>,
    pub spec_norm_init: Vec<f32>,
}

impl DpdfMeta {
    fn from_model(model: &InferenceModel) -> Result<Self> {
        let get_str = |key: &str| -> Result<String> {
            let prop = format!("onnx.metadata_props.{key}");
            let t = model
                .properties
                .get(&prop)
                .ok_or_else(|| anyhow!("missing ONNX metadata `{key}` in DPDFNet model"))?;
            t.try_as_plain_ram()?
                .as_slice::<String>()?
                .first()
                .cloned()
                .ok_or_else(|| anyhow!("empty ONNX metadata `{key}`"))
        };
        let get_usize = |key: &str| -> Result<usize> {
            get_str(key)?
                .trim()
                .parse::<usize>()
                .with_context(|| format!("parsing ONNX metadata `{key}` as integer"))
        };
        let get_vec_f32 = |key: &str| -> Result<Vec<f32>> {
            let s = get_str(key)?;
            s.split(',')
                .filter(|v| !v.trim().is_empty())
                .map(|v| v.trim().parse::<f32>().with_context(|| format!("parsing float `{v}` in `{key}`")))
                .collect()
        };

        let sample_rate = get_usize("sample_rate")?;
        let n_fft = get_usize("n_fft")?;
        let hop_length = get_usize("hop_length")?;
        let freq_bins = get_usize("freq_bins").unwrap_or(n_fft / 2 + 1);
        let state_size = get_usize("state_size")?;
        let erb_norm_state_size = get_usize("erb_norm_state_size")?;
        let erb_norm_init = get_vec_f32("erb_norm_init")?;
        let spec_norm_init = get_vec_f32("spec_norm_init")?;

        if hop_length * 2 != n_fft {
            bail!("unsupported DPDFNet STFT geometry: fft {n_fft} / hop {hop_length}");
        }
        if freq_bins != n_fft / 2 + 1 {
            bail!("DPDFNet freq_bins ({freq_bins}) does not match n_fft/2 + 1");
        }
        if erb_norm_init.len() > erb_norm_state_size
            || erb_norm_state_size + spec_norm_init.len() > state_size
        {
            bail!("DPDFNet initialiser vectors exceed state_size ({state_size})");
        }
        Ok(Self {
            sample_rate,
            n_fft,
            hop_length,
            freq_bins,
            state_size,
            erb_norm_state_size,
            erb_norm_init,
            spec_norm_init,
        })
    }

    fn init_state(&self) -> Vec<f32> {
        let mut st = vec![0.0f32; self.state_size];
        st[..self.erb_norm_init.len()].copy_from_slice(&self.erb_norm_init);
        let off = self.erb_norm_state_size;
        st[off..off + self.spec_norm_init.len()].copy_from_slice(&self.spec_norm_init);
        st
    }

    fn as_df_config(&self) -> DfConfig {
        DfConfig {
            sr: self.sample_rate,
            fft_size: self.n_fft,
            hop_size: self.hop_length,
            nb_erb: 32,
            nb_df: 96,
            min_nb_erb_freqs: 2,
            df_order: 5,
            df_lookahead: 2,
            conv_lookahead: 2,
            alpha: 0.99,
        }
    }
}

type Runnable = std::sync::Arc<TypedRunnableModel>;

static DEFAULT_PLAN: OnceLock<(DpdfMeta, Runnable)> = OnceLock::new();
static PATH_PLANS: OnceLock<Mutex<HashMap<PathBuf, (DpdfMeta, Runnable)>>> = OnceLock::new();

fn compile_dpdfnet(onnx: &[u8]) -> Result<(DpdfMeta, Runnable)> {
    let model = tract_onnx::onnx()
        .model_for_read(&mut Cursor::new(onnx))
        .context("parsing DPDFNet ONNX graph")?;
    let meta = DpdfMeta::from_model(&model)?;
    let plan = model
        .into_optimized()
        .context("optimising DPDFNet graph")?
        .into_runnable()
        .context("compiling DPDFNet runnable plan")?;
    let model_state_len: usize = plan
        .model()
        .input_fact(1)?
        .shape
        .iter()
        .map(|d| d.to_usize().map_err(|e| anyhow!("{e}")))
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .product();
    if model_state_len != meta.state_size {
        bail!("DPDFNet state input length ({model_state_len}) disagrees with metadata ({})", meta.state_size);
    }
    Ok((meta, plan))
}

/// Streaming 48 kHz DPDFNet speech enhancer sharing Tacet's 960/480 Vorbis STFT.
pub struct DpdfNet {
    meta: DpdfMeta,
    df_cfg: DfConfig,
    opts: DfOptions,
    mix_target: f32,
    mix: f32,
    plan: Runnable,
    state: Tensor,
    analyzer: StftAnalyzer,
    synthesizer: StftSynthesizer,
    spec_in: Vec<Complex32>,
    /// Delay line of noisy spectra aligned to the model's 4-hop lookahead so bypass,
    /// attenuation-limit wet/dry blending, post-filter, LSNR, and post-hooks stay
    /// phase-coherent with `spec_out`.
    spec_delay: VecDeque<Vec<Complex32>>,
    spec_noisy: Vec<Complex32>,
    spec_out: Vec<Complex32>,
    onnx_in: Vec<f32>,
    fft_scale: f32,
    inv_fft_scale: f32,
    silent_hops: usize,
    last_lsnr: Option<f32>,
    lsnr_smooth: f32,
}

impl DpdfNet {
    /// Build a DPDFNet enhancer from the embedded `dpdfnet2_48khz_hr.onnx` model.
    pub fn new(opts: DfOptions) -> Result<Self> {
        let (meta, plan) = if let Some(cached) = DEFAULT_PLAN.get() {
            cached.clone()
        } else {
            let compiled = compile_dpdfnet(default_dpdfnet_model())?;
            let _ = DEFAULT_PLAN.set(compiled.clone());
            compiled
        };
        Self::from_compiled(meta, plan, opts)
    }

    /// Load a DPDFNet ONNX model (such as `dpdfnet8_48khz_hr.onnx`) from disk.
    pub fn from_path(path: &Path, opts: DfOptions) -> Result<Self> {
        let key = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        let cache = PATH_PLANS.get_or_init(|| Mutex::new(HashMap::new()));
        if let Some((meta, plan)) = cache.lock().unwrap().get(&key).cloned() {
            return Self::from_compiled(meta, plan, opts);
        }
        let bytes = std::fs::read(path).with_context(|| format!("reading DPDFNet model {}", path.display()))?;
        let (meta, plan) = compile_dpdfnet(&bytes)?;
        cache.lock().unwrap().insert(key, (meta.clone(), plan.clone()));
        Self::from_compiled(meta, plan, opts)
    }

    /// Load a DPDFNet ONNX model from raw bytes.
    pub fn from_bytes(onnx: &[u8], opts: DfOptions) -> Result<Self> {
        let (meta, plan) = compile_dpdfnet(onnx)?;
        Self::from_compiled(meta, plan, opts)
    }

    fn from_compiled(meta: DpdfMeta, plan: Runnable, opts: DfOptions) -> Result<Self> {
        let init = meta.init_state();
        let state = Tensor::from_shape(&[meta.state_size], &init)?;
        let df_cfg = meta.as_df_config();
        let mix = atten_to_mix(opts.atten_lim_db);
        // `StftAnalyzer` divides by `fft_size^2 / (2 * hop) = fft_size` (for 50% overlap),
        // whereas DPDFNet expects unnormalised `rfft(frame * vorbis_window)`.
        let fft_scale = (meta.n_fft * meta.n_fft) as f32 / (2 * meta.hop_length) as f32;
        let spec_delay = (0..LOOKAHEAD_HOPS).map(|_| vec![Complex32::default(); meta.freq_bins]).collect();
        Ok(Self {
            analyzer: StftAnalyzer::new(meta.n_fft, meta.hop_length),
            synthesizer: StftSynthesizer::new(meta.n_fft, meta.hop_length),
            spec_in: vec![Complex32::default(); meta.freq_bins],
            spec_delay,
            spec_noisy: vec![Complex32::default(); meta.freq_bins],
            spec_out: vec![Complex32::default(); meta.freq_bins],
            onnx_in: vec![0.0; meta.freq_bins * 2],
            fft_scale,
            inv_fft_scale: 1.0 / fft_scale,
            meta,
            df_cfg,
            opts,
            mix_target: mix,
            mix,
            plan,
            state,
            silent_hops: 0,
            last_lsnr: None,
            lsnr_smooth: 0.0,
        })
    }

    pub fn config(&self) -> &DfConfig {
        &self.df_cfg
    }

    pub fn sample_rate(&self) -> usize {
        self.meta.sample_rate
    }

    pub fn hop_size(&self) -> usize {
        self.meta.hop_length
    }

    /// End-to-end algorithmic delay in samples (STFT overlap + 4-hop internal lookahead = 2400 = 50 ms).
    pub fn latency_samples(&self) -> usize {
        (self.meta.n_fft - self.meta.hop_length) + LOOKAHEAD_HOPS * self.meta.hop_length
    }

    pub fn options(&self) -> DfOptions {
        self.opts
    }

    pub fn set_options(&mut self, opts: DfOptions) {
        self.opts = opts;
        self.mix_target = atten_to_mix(opts.atten_lim_db);
    }

    pub fn last_lsnr(&self) -> Option<f32> {
        self.last_lsnr
    }

    pub fn reset(&mut self) -> Result<()> {
        self.analyzer.reset();
        self.synthesizer.reset();
        for frame in &mut self.spec_delay {
            frame.fill(Complex32::default());
        }
        self.spec_noisy.fill(Complex32::default());
        let init = self.meta.init_state();
        self.state = Tensor::from_shape(&[self.meta.state_size], &init)?;
        self.silent_hops = 0;
        self.last_lsnr = None;
        self.lsnr_smooth = 0.0;
        Ok(())
    }

    /// Enhance one hop of audio.
    pub fn process(&mut self, input: &[f32], output: &mut [f32]) -> Result<Option<f32>> {
        self.process_with_hooks(input, output, None, None)
    }

    /// Enhance one hop of audio, with optional pre-network (`dereverb`) and post-network
    /// (`voice_focus`) spectral hooks sharing the single 48 kHz STFT.
    pub fn process_with_hooks(
        &mut self,
        input: &[f32],
        output: &mut [f32],
        pre: Option<&mut dyn FnMut(&mut [Complex32])>,
        mut post: Option<SpectralHook<'_>>,
    ) -> Result<Option<f32>> {
        let hop = self.meta.hop_length;
        if input.len() != hop || output.len() != hop {
            bail!("DpdfNet::process expects hops of {hop} samples (got {} in / {} out)", input.len(), output.len());
        }
        let _no_denormals = crate::dsp::denormal::NoDenormals::new();
        let power = input.iter().map(|x| x * x).sum::<f32>() / hop as f32;
        let silent = power < SILENCE_POWER;
        self.silent_hops = if silent { self.silent_hops + 1 } else { 0 };
        let asleep = self.silent_hops > SILENT_HOPS_BEFORE_SLEEP;

        self.mix += (self.mix_target - self.mix) * MIX_SMOOTHING;
        if (self.mix - self.mix_target).abs() < 1e-4 {
            self.mix = self.mix_target;
        }
        let bypass = self.mix >= 1.0;

        self.analyzer.process(input, &mut self.spec_in);
        if let Some(pre) = pre {
            pre(&mut self.spec_in);
        }
        // Shift `spec_in` into the lookahead ring and pull out the noisy spectrum that
        // corresponds to the frame the network emits on this hop (`t - LOOKAHEAD_HOPS`).
        let mut oldest = self.spec_delay.pop_front().expect("lookahead queue is non-empty");
        std::mem::swap(&mut self.spec_noisy, &mut oldest);
        oldest.copy_from_slice(&self.spec_in);
        self.spec_delay.push_back(oldest);

        let lsnr = if asleep {
            self.spec_out.fill(Complex32::default());
            None
        } else if bypass {
            self.spec_out.copy_from_slice(&self.spec_noisy);
            None
        } else {
            let bins = self.meta.freq_bins;
            let scale = self.fft_scale;
            for (i, c) in self.spec_in.iter().enumerate() {
                self.onnx_in[2 * i] = c.re * scale;
                self.onnx_in[2 * i + 1] = c.im * scale;
            }
            let spec_tensor = Tensor::from_shape(&[1, 1, bins, 2], &self.onnx_in)?;
            let prev_state = std::mem::replace(&mut self.state, Tensor::default());
            let mut outputs = match self.plan.run(tvec!(spec_tensor.into(), prev_state.into())) {
                Ok(out) => out,
                Err(e) => {
                    // Recover state so future frames remain valid.
                    let init = self.meta.init_state();
                    self.state = Tensor::from_shape(&[self.meta.state_size], &init)?;
                    return Err(e.context("running DPDFNet frame"));
                }
            };
            let next_state = outputs.remove(1).into_tensor();
            self.state = next_state;
            let enh_tensor = outputs.remove(0).into_tensor();
            let enh_plain = enh_tensor.try_as_plain_ram()?;
            let enh_slice = enh_plain.as_slice::<f32>()?;
            let inv = self.inv_fft_scale;

            // Estimate local speech-to-noise ratio across 22 formant subbands (150 Hz..4550 Hz,
            // 200 Hz / 4 bins each). Using the top-4 formant subbands matches how human speech
            // concentrates energy in harmonic formants, preventing false speech misses at -5 dB
            // broadband SNR while still rejecting noise-only and transient frames cleanly.
            const BAND_START: usize = 3; // 150 Hz
            const BAND_WIDTH: usize = 4; // 200 Hz
            const NUM_BANDS: usize = 22; // up to 4550 Hz (bin 91)
            const BAND_FLOOR: f32 = 1e-10;
            let mut band_enh = [0.0f32; NUM_BANDS];
            let mut band_diff = [0.0f32; NUM_BANDS];
            for i in 0..bins {
                let e = Complex32::new(enh_slice[2 * i] * inv, enh_slice[2 * i + 1] * inv);
                self.spec_out[i] = e;
                if i >= BAND_START && i < BAND_START + NUM_BANDS * BAND_WIDTH {
                    let b = (i - BAND_START) / BAND_WIDTH;
                    band_enh[b] += e.norm_sqr();
                    band_diff[b] += (self.spec_noisy[i] - e).norm_sqr();
                }
            }

            if self.opts.post_filter_beta > 0.0 {
                post_filter(&self.spec_noisy, &mut self.spec_out, self.opts.post_filter_beta);
            }
            if self.mix > 0.0 {
                let mix = self.mix;
                for (e, n) in self.spec_out.iter_mut().zip(self.spec_noisy.iter()) {
                    *e = *e * (1.0 - mix) + *n * mix;
                }
            }

            let mut top4 = [-15.0f32; 4];
            for b in 0..NUM_BANDS {
                let snr = if band_enh[b] < 1e-12 {
                    -15.0
                } else {
                    (10.0 * (band_enh[b] / (band_diff[b] + BAND_FLOOR)).log10()).clamp(-15.0, 35.0)
                };
                // Keep the 4 highest-SNR formant bands without sorting the full array.
                if snr > top4[3] {
                    top4[3] = snr;
                    let mut j = 3;
                    while j > 0 && top4[j] > top4[j - 1] {
                        top4.swap(j, j - 1);
                        j -= 1;
                    }
                }
            }
            let raw_lsnr = 0.25 * (top4[0] + top4[1] + top4[2] + top4[3]);
            self.lsnr_smooth += (raw_lsnr - self.lsnr_smooth) * 0.4;
            Some(self.lsnr_smooth)
        };

        self.last_lsnr = lsnr;
        if let Some(hook) = post.as_mut() {
            hook(SpectralFrame {
                noisy: &self.spec_noisy,
                enhanced: &mut self.spec_out,
                lsnr,
                silent,
            });
        }
        self.synthesizer.process(&mut self.spec_out, output);
        Ok(lsnr)
    }
}

fn atten_to_mix(atten_lim_db: f32) -> f32 {
    let lim = atten_lim_db.abs();
    if lim >= 100.0 {
        0.0
    } else {
        10f32.powf(-lim / 20.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn white_noise(len: usize, amp: f32, seed: u32) -> Vec<f32> {
        let mut s = seed.max(1);
        (0..len)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                (s as f32 / u32::MAX as f32 * 2.0 - 1.0) * amp
            })
            .collect()
    }

    fn rms_db(x: &[f32]) -> f32 {
        let p = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
        10.0 * (p + 1e-20).log10()
    }

    #[test]
    fn bypass_is_a_pure_50ms_delay() {
        let mut net = DpdfNet::new(DfOptions { atten_lim_db: 0.0, ..Default::default() }).unwrap();
        assert_eq!(net.sample_rate(), 48_000);
        assert_eq!(net.hop_size(), 480);
        assert_eq!(net.latency_samples(), 2400);

        let input = white_noise(480 * 40, 0.25, 7);
        let mut out = vec![0.0f32; input.len()];
        for (i, o) in input.chunks_exact(480).zip(out.chunks_exact_mut(480)) {
            assert_eq!(net.process(i, o).unwrap(), None);
        }
        let delay = net.latency_samples();
        let mut err = 0.0f64;
        let mut sig = 0.0f64;
        for i in delay..input.len() {
            let d = (out[i] - input[i - delay]) as f64;
            err += d * d;
            sig += (input[i - delay] as f64).powi(2);
        }
        let snr = 10.0 * (sig / err.max(1e-30)).log10();
        assert!(snr > 100.0, "bypass fidelity too low: {snr:.1} dB");
    }

    #[test]
    fn stationary_noise_is_strongly_attenuated() {
        let mut net = DpdfNet::new(DfOptions::default()).unwrap();
        let input = white_noise(48_000 * 3, 0.05, 42);
        let mut out = vec![0.0f32; input.len()];
        for (i, o) in input.chunks_exact(480).zip(out.chunks_exact_mut(480)) {
            net.process(i, o).unwrap();
        }
        let reduction = rms_db(&input[48_000..]) - rms_db(&out[48_000..]);
        println!("DPDFNet2 noise reduction: {reduction:.1} dB");
        assert!(reduction > 25.0, "noise only reduced by {reduction:.1} dB");
    }

    #[test]
    fn attenuation_limit_bounds_reduction() {
        let mut net = DpdfNet::new(DfOptions { atten_lim_db: 12.0, ..Default::default() }).unwrap();
        let input = white_noise(48_000 * 3, 0.05, 99);
        let mut out = vec![0.0f32; input.len()];
        for (i, o) in input.chunks_exact(480).zip(out.chunks_exact_mut(480)) {
            net.process(i, o).unwrap();
        }
        let reduction = rms_db(&input[48_000..]) - rms_db(&out[48_000..]);
        println!("DPDFNet2 12 dB limited reduction: {reduction:.1} dB");
        assert!((9.5..=13.5).contains(&reduction), "limited reduction {reduction:.1} dB");
    }

    #[test]
    fn digital_silence_sleeps_and_recovers() {
        let mut net = DpdfNet::new(DfOptions::default()).unwrap();
        let zero = vec![0.0f32; 480];
        let mut out = vec![0.0f32; 480];
        for _ in 0..80 {
            net.process(&zero, &mut out).unwrap();
        }
        assert_eq!(net.last_lsnr(), None);
        assert!(out.iter().all(|&x| x == 0.0));
        // Now feed signal: recovers without NaNs.
        let noise = white_noise(480 * 10, 0.1, 3);
        for chunk in noise.chunks_exact(480) {
            net.process(chunk, &mut out).unwrap();
            assert!(out.iter().all(|v| v.is_finite()));
        }
        assert!(net.last_lsnr().is_some());
    }
}
