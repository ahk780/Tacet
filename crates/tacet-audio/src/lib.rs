//! Tacet audio I/O.
//!
//! This crate connects the voice engine in `tacet-core` to real audio devices: it lists
//! devices, opens capture, playback and loopback streams, moves audio between devices that
//! run on different clocks, and runs the live engine that the app controls.

pub mod device;
pub mod diagnostics;
pub mod engine;
pub mod link;
pub mod sessions;
pub mod stream;
#[cfg(windows)]
mod windows;

pub use device::{list_devices, DeviceInfo, DeviceSelector, Direction, VirtualKind, VirtualMicrophone};
pub use engine::{
    Engine, EngineConfig, EngineStatus, IsolatorFactory, MicrophoneConfig, MicrophoneOutput, PipelineAssets, RouteState, RouteStatus,
    SpeakerConfig, Substitutes, TapReader, TapSource,
};
pub use sessions::{active_apps, AudioApp};
pub use stream::{Stream, StreamInfo, SubstituteSink, SubstituteSource};
