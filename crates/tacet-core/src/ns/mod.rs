//! Noise suppression and background-voice cancellation.

pub mod dfn;
pub mod dpdfnet;
pub mod voice_focus;

use std::path::Path;

use anyhow::Result;
use num_complex::Complex32;
use serde::{Deserialize, Serialize};

pub use dfn::{
    DeepFilter, DfConfig, DfCore, DfFrame, DfModel, DfModelOwned, DfOptions, FrameMode, SpectralFrame, SpectralHook,
};
pub use dpdfnet::{default_dpdfnet_model, DpdfMeta, DpdfNet};
pub use voice_focus::{VoiceFocus, VoiceFocusOptions};

/// Which neural noise-suppression model runs in the pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NoiseModel {
    /// Embedded DPDFNet2 48 kHz High-Resolution (default): 50 ms algorithmic latency,
    /// Dual-Path RNN full-band enhancement, strong noise/reverb/clean-speech quality.
    #[default]
    DpdfNet2,
    /// Embedded DeepFilterNet3 48 kHz: 30 ms latency, ultra-low CPU usage for older hardware.
    DeepFilterNet3,
    /// Downloadable DPDFNet8 48 kHz High-Resolution (8 DPRNN blocks): highest full-band
    /// quality (falls back to `DpdfNet2` if not installed).
    DpdfNet8,
}

impl NoiseModel {
    pub fn name(self) -> &'static str {
        match self {
            NoiseModel::DpdfNet2 => "DPDFNet2 48kHz HR (Balanced)",
            NoiseModel::DeepFilterNet3 => "DeepFilterNet3 (Low CPU)",
            NoiseModel::DpdfNet8 => "DPDFNet8 48kHz HR (Ultra)",
        }
    }
}

/// Unified wrapper over Tacet's streaming 48 kHz noise-suppression models.
pub enum NoiseSuppressor {
    Dpdf(Box<DpdfNet>),
    Dfn(Box<DeepFilter>),
}

impl NoiseSuppressor {
    /// Build a suppressor for `kind`, loading `dpdfnet8_path` when `NoiseModel::DpdfNet8` is
    /// requested and present on disk (falling back gracefully to embedded `DpdfNet2` otherwise).
    pub fn new(kind: NoiseModel, opts: DfOptions, dpdfnet8_path: Option<&Path>) -> Result<Self> {
        match kind {
            NoiseModel::DpdfNet2 => Ok(Self::Dpdf(Box::new(DpdfNet::new(opts)?))),
            NoiseModel::DeepFilterNet3 => Ok(Self::Dfn(Box::new(DeepFilter::new(opts)?))),
            NoiseModel::DpdfNet8 => match dpdfnet8_path.filter(|p| p.is_file()) {
                Some(path) => match DpdfNet::from_path(path, opts) {
                    Ok(net) => Ok(Self::Dpdf(Box::new(net))),
                    Err(e) => {
                        log::warn!("failed to load DPDFNet8 from {} ({e:#}); falling back to DPDFNet2", path.display());
                        Ok(Self::Dpdf(Box::new(DpdfNet::new(opts)?)))
                    }
                },
                None => Ok(Self::Dpdf(Box::new(DpdfNet::new(opts)?))),
            },
        }
    }

    pub fn config(&self) -> &DfConfig {
        match self {
            Self::Dpdf(n) => n.config(),
            Self::Dfn(n) => n.config(),
        }
    }

    pub fn sample_rate(&self) -> usize {
        match self {
            Self::Dpdf(n) => n.sample_rate(),
            Self::Dfn(n) => n.sample_rate(),
        }
    }

    pub fn hop_size(&self) -> usize {
        match self {
            Self::Dpdf(n) => n.hop_size(),
            Self::Dfn(n) => n.hop_size(),
        }
    }

    pub fn latency_samples(&self) -> usize {
        match self {
            Self::Dpdf(n) => n.latency_samples(),
            Self::Dfn(n) => n.latency_samples(),
        }
    }

    pub fn options(&self) -> DfOptions {
        match self {
            Self::Dpdf(n) => n.options(),
            Self::Dfn(n) => n.options(),
        }
    }

    pub fn set_options(&mut self, opts: DfOptions) {
        match self {
            Self::Dpdf(n) => n.set_options(opts),
            Self::Dfn(n) => n.set_options(opts),
        }
    }

    pub fn last_lsnr(&self) -> Option<f32> {
        match self {
            Self::Dpdf(n) => n.last_lsnr(),
            Self::Dfn(n) => n.last_lsnr(),
        }
    }

    pub fn process_with_hooks(
        &mut self,
        input: &[f32],
        output: &mut [f32],
        pre: Option<&mut dyn FnMut(&mut [Complex32])>,
        post: Option<SpectralHook<'_>>,
    ) -> Result<Option<f32>> {
        match self {
            Self::Dpdf(n) => n.process_with_hooks(input, output, pre, post),
            Self::Dfn(n) => n.process_with_hooks(input, output, pre, post),
        }
    }
}

/// Pluggable high-accuracy target-speaker voice isolator (e.g. VoxLock via `sherpa-onnx`).
///
/// Consumes and produces 10 ms frames (480 samples) of 48 kHz mono audio.
pub trait VoiceIsolator: Send {
    /// Isolate the target speaker from `input` into `output`, blended by `strength` (`0..=1`).
    fn process_frame(&mut self, input: &[f32], output: &mut [f32], strength: f32) -> Result<()>;
    /// Algorithmic delay added by this stage, in 48 kHz samples.
    fn latency_samples(&self) -> usize;
    /// Clear internal streaming state.
    fn reset(&mut self);
    /// Short name for diagnostics/telemetry.
    fn name(&self) -> &'static str;
}
