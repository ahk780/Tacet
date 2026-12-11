//! Tacet core: the real-time voice engine.
//!
//! Everything here is platform independent and works on plain sample buffers, so it can be
//! driven by the desktop app, the command line tool, tests and benchmarks alike.

pub mod aec;
pub mod aec_neural;
pub mod dereverb;
pub mod dsp;
pub mod level;
pub mod ns;
pub mod pipeline;
pub mod studio;

/// The engine's internal sample rate.
pub const SAMPLE_RATE: u32 = 48_000;
/// Samples per processing frame (10 ms).
pub const FRAME_SIZE: usize = 480;
