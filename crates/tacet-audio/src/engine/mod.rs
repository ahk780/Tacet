//! The live engine: devices in, voice pipeline, devices out.
//!
//! ```text
//!  microphone ─► [capture thread: resample ─► voice pipeline] ─► link ─► virtual cable ─► call app
//!                               ▲ echo reference
//!  real speakers ─► loopback ─► link
//!
//!  call app ─► "speaker" device ─► loopback ─► [resample ─► voice pipeline] ─► link ─► real speakers
//! ```
//!
//! Every stream runs on its own thread, driven by its device. Streams are connected by
//! [`crate::link`]s, which absorb the differences between device clocks. A supervisor thread
//! opens the streams, watches them, and reopens them when a device disappears, comes back,
//! or the default device changes.

mod processor;
mod route;
mod taps;

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use tacet_core::aec::EchoStats;
use tacet_core::level;
use tacet_core::ns::VoiceIsolator;
use tacet_core::pipeline::PipelineConfig;
use tacet_core::SAMPLE_RATE;

use self::route::{Input, Output, Route, Wanted};
use self::taps::Taps;
pub use self::taps::{TapReader, TapSource};
use crate::device::{self, DeviceInfo, DeviceSelector, Direction, VirtualMicrophone};
use crate::sessions::{active_apps, AudioApp};
use crate::stream::{SubstituteSink, SubstituteSource};

// ---------------------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------------------

/// Where the processed microphone signal goes.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(tag = "to", content = "device", rename_all = "lowercase")]
pub enum MicrophoneOutput {
    /// The first virtual cable found on the system.
    #[default]
    Auto,
    /// A specific playback device (normally the playback side of a virtual cable).
    Device(DeviceSelector),
    /// Nowhere: the microphone is processed for metering, recording and transcription only.
    None,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MicrophoneConfig {
    pub enabled: bool,
    /// The physical microphone.
    pub device: DeviceSelector,
    pub output: MicrophoneOutput,
    /// Send silence instead of the voice.
    pub muted: bool,
    pub pipeline: PipelineConfig,
}

impl Default for MicrophoneConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            device: DeviceSelector::Default,
            output: MicrophoneOutput::Auto,
            muted: false,
            pipeline: PipelineConfig::default(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SpeakerConfig {
    /// Clean up what the other side of a call sends before it is played.
    pub enabled: bool,
    /// The playback device call apps are pointed at; Tacet records what they play into it.
    /// Without one, the direction cannot run.
    pub source: Option<DeviceSelector>,
    /// The real loudspeakers or headphones. Also where echo comes from.
    pub output: DeviceSelector,
    pub pipeline: PipelineConfig,
    /// While the direction is off: still listen to what the loudspeakers play, so that the
    /// other side of a call can be recorded and transcribed.
    pub monitor: bool,
}

impl Default for SpeakerConfig {
    fn default() -> Self {
        Self { enabled: false, source: None, output: DeviceSelector::Default, pipeline: PipelineConfig::speaker(), monitor: false }
    }
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct EngineConfig {
    pub microphone: MicrophoneConfig,
    pub speaker: SpeakerConfig,
}

/// Factory creating a fresh target-speaker voice isolator (e.g. VoxLock) for the microphone route.
pub type IsolatorFactory = Arc<dyn Fn() -> Option<Box<dyn VoiceIsolator>> + Send + Sync>;

/// Optional downloadable model assets provided to the live engine (`dpdfnet8-48khz-hr`, `voxlock-int8`).
#[derive(Clone, Default)]
pub struct PipelineAssets {
    /// Path to an installed `dpdfnet8_48khz_hr.onnx` file, when available.
    pub dpdfnet8_path: Option<PathBuf>,
    /// Factory for an optional neural voice isolator (such as VoxLock).
    pub isolator: Option<IsolatorFactory>,
}

/// Stand-ins for real devices, for tests and demonstrations. Whatever is set here replaces
/// the corresponding device of the configuration.
#[derive(Debug, Clone, Default)]
pub struct Substitutes {
    pub microphone: Option<SubstituteSource>,
    /// Receives what the virtual microphone would carry.
    pub virtual_microphone: Option<SubstituteSink>,
    /// Stands in for the recording of what the loudspeakers play (the echo reference).
    pub loudspeaker_loopback: Option<SubstituteSource>,
    /// Stands in for what call apps play into the speaker source device.
    pub speaker_source: Option<SubstituteSource>,
    /// Receives what the loudspeakers would play.
    pub loudspeakers: Option<SubstituteSink>,
}

// ---------------------------------------------------------------------------------------
// Status
// ---------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RouteState {
    /// Switched off in the configuration.
    #[default]
    Off,
    /// Being opened, or waiting to retry after a failure.
    Starting,
    Running,
    /// Cannot run; see the message.
    Error,
}

/// What one direction (microphone or speaker) is doing.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RouteStatus {
    pub state: RouteState,
    /// Explanation for the user when something needs attention.
    pub message: Option<String>,
    pub input_device: Option<String>,
    pub output_device: Option<String>,
    /// Whether audio is being processed (as opposed to only listened to).
    pub processing: bool,
    /// Levels in dBFS: RMS of the latest frame, and the highest peak since the status was
    /// last requested.
    pub input_level_db: f32,
    pub input_peak_db: f32,
    pub output_level_db: f32,
    pub output_peak_db: f32,
    /// How much quieter the output is than the input at the moment (dB, smoothed): the
    /// noise being removed.
    pub reduction_db: f32,
    pub speech: bool,
    /// True when the user is speaking into a muted microphone.
    pub speaking_while_muted: bool,
    /// True when the raw microphone input recently hit digital full-scale clipping (> -0.5 dBFS).
    pub clipping: bool,
    /// Seconds of speech and seconds processed since the statistics were reset.
    pub talk_seconds: f64,
    pub seconds: f64,
    pub gain_db: f32,
    /// Strongest limiting since the status was last requested (dB).
    pub limiter_reduction_db: f32,
    /// Estimated delay from input device to output device, in milliseconds.
    pub latency_ms: f32,
    /// How much faster the input device's clock runs than the output device's, in parts
    /// per million (what the link between them is correcting).
    pub drift_ppm: f32,
    /// Processing time as a fraction of real time on one core (0.05 = 5 %).
    pub cpu_load: f32,
    /// Glitches: times audio ran out or had to be discarded between devices.
    pub underruns: u64,
    pub overruns: u64,
    pub echo: Option<EchoStats>,
    /// Name of the active background voice isolator when `voice_focus` is enabled
    /// (e.g. `"VoxLock (Personal Voice Profile)"`, `"VoxLock (Auto-Lock)"`, or `"Hush"`).
    pub voice_isolator: Option<String>,
}

impl Default for RouteStatus {
    fn default() -> Self {
        Self {
            state: RouteState::Off,
            message: None,
            input_device: None,
            output_device: None,
            processing: false,
            input_level_db: level::SILENCE_DB,
            input_peak_db: level::SILENCE_DB,
            output_level_db: level::SILENCE_DB,
            output_peak_db: level::SILENCE_DB,
            reduction_db: 0.0,
            speech: false,
            speaking_while_muted: false,
            clipping: false,
            talk_seconds: 0.0,
            seconds: 0.0,
            gain_db: 0.0,
            limiter_reduction_db: 0.0,
            latency_ms: 0.0,
            drift_ppm: 0.0,
            cpu_load: 0.0,
            underruns: 0,
            overruns: 0,
            echo: None,
            voice_isolator: None,
        }
    }
}

impl RouteStatus {
    /// Keep the highest peaks of an earlier status nobody has looked at yet.
    fn hold_peaks(&mut self, earlier: &RouteStatus) {
        self.input_peak_db = self.input_peak_db.max(earlier.input_peak_db);
        self.output_peak_db = self.output_peak_db.max(earlier.output_peak_db);
        self.limiter_reduction_db = self.limiter_reduction_db.max(earlier.limiter_reduction_db);
        self.clipping = self.clipping || earlier.clipping;
    }
}

#[derive(Debug, Clone, PartialEq, Default, Serialize)]
pub struct EngineStatus {
    pub microphone: RouteStatus,
    pub speaker: RouteStatus,
    /// The virtual microphone in use: what to pick as microphone in call apps.
    pub virtual_microphone: Option<VirtualMicrophone>,
    /// Apps that are recording from the virtual microphone right now: a call is on.
    pub listeners: Vec<AudioApp>,
}

// ---------------------------------------------------------------------------------------
// The engine
// ---------------------------------------------------------------------------------------

struct Control {
    config: Mutex<EngineConfig>,
    generation: AtomicU64,
    assets: Mutex<PipelineAssets>,
    assets_generation: AtomicU64,
    stop: AtomicBool,
    status: Mutex<EngineStatus>,
    status_taken: AtomicBool,
    taps: Arc<Taps>,
    reset_stats: AtomicBool,
    inject: Arc<processor::Injector>,
}

/// The running engine. Dropping it stops all audio.
pub struct Engine {
    control: Arc<Control>,
    supervisor: Option<JoinHandle<()>>,
}

impl Engine {
    /// Start the engine. Devices are opened in the background; watch [`Engine::status`].
    pub fn start(config: EngineConfig) -> Engine {
        Self::start_with_assets(config, Substitutes::default(), PipelineAssets::default())
    }

    /// Start the engine with stand-ins for some devices.
    pub fn start_with(config: EngineConfig, substitutes: Substitutes) -> Engine {
        Self::start_with_assets(config, substitutes, PipelineAssets::default())
    }

    /// Start the engine with optional device stand-ins and downloadable model assets.
    pub fn start_with_assets(config: EngineConfig, substitutes: Substitutes, assets: PipelineAssets) -> Engine {
        let control = Arc::new(Control {
            config: Mutex::new(config),
            generation: AtomicU64::new(1),
            assets: Mutex::new(assets.clone()),
            assets_generation: AtomicU64::new(1),
            stop: AtomicBool::new(false),
            status: Mutex::new(EngineStatus::default()),
            status_taken: AtomicBool::new(true),
            taps: Arc::new(Taps::default()),
            reset_stats: AtomicBool::new(false),
            inject: Arc::default(),
        });
        let thread_control = control.clone();
        let supervisor = std::thread::Builder::new()
            .name("tacet-supervisor".into())
            .spawn(move || Supervisor::new(thread_control, substitutes, assets).run())
            .expect("starting the supervisor thread");
        Engine { control, supervisor: Some(supervisor) }
    }

    /// Update downloadable model assets (such as a newly installed DPDFNet8/VoxLock model
    /// or newly enrolled Personal Voice Profile) while the engine is running.
    pub fn set_assets(&self, assets: PipelineAssets) {
        *self.control.assets.lock().unwrap() = assets;
        self.control.assets_generation.fetch_add(1, Ordering::AcqRel);
    }

    pub fn config(&self) -> EngineConfig {
        self.control.config.lock().unwrap().clone()
    }

    /// Change the configuration. Settings of the voice pipelines take effect within a
    /// frame; device changes reopen the streams concerned.
    pub fn set_config(&self, config: EngineConfig) {
        let mut current = self.control.config.lock().unwrap();
        if *current != config {
            *current = config;
            self.control.generation.fetch_add(1, Ordering::AcqRel);
        }
    }

    /// What the engine is doing. Peaks are reported once: they cover the time since the
    /// previous call.
    pub fn status(&self) -> EngineStatus {
        let status = self.control.status.lock().unwrap().clone();
        self.control.status_taken.store(true, Ordering::Release);
        status
    }

    /// Restart the talk-time and duration counters.
    pub fn reset_stats(&self) {
        self.control.reset_stats.store(true, Ordering::Release);
    }

    /// Listen to one of the engine's signals. `buffer_seconds` is how much audio is kept
    /// if the reader is slow; beyond that, audio is dropped and counted.
    pub fn open_tap(&self, source: TapSource, buffer_seconds: f32) -> TapReader {
        self.control.taps.open(source, buffer_seconds, SAMPLE_RATE)
    }

    /// Say something into the microphone's output: mono audio at 48 kHz that the other side
    /// of the call hears on top of the user's voice (or in place of it, see
    /// [`Engine::withhold_voice`]). It is not heard on the taps. Returns how many samples
    /// there was room for; at most half a minute can wait.
    ///
    /// The microphone must be running: its clock is what plays the speech out.
    pub fn inject(&self, samples: &[f32]) -> usize {
        self.control.inject.push(samples)
    }

    /// How much injected speech is waiting to be played, in seconds.
    pub fn inject_waiting_seconds(&self) -> f32 {
        self.control.inject.waiting() as f32 / SAMPLE_RATE as f32
    }

    /// Drop injected speech that has not been played yet.
    pub fn clear_inject(&self) {
        self.control.inject.clear();
    }

    /// Keep the user's own voice out of the microphone's output, for when an interpreter
    /// speaks in their place. The taps still carry the voice, so that it can be transcribed.
    pub fn withhold_voice(&self, withhold: bool) {
        self.control.inject.withhold_voice.store(withhold, Ordering::Release);
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        self.control.stop.store(true, Ordering::Release);
        if let Some(join) = self.supervisor.take() {
            let _ = join.join();
        }
    }
}

struct Supervisor {
    control: Arc<Control>,
    substitutes: Substitutes,
    microphone: Route,
    speaker: Route,
    seen_generation: u64,
    seen_assets_generation: u64,
    devices: Vec<DeviceInfo>,
    devices_at: Option<Instant>,
    virtual_microphone: Option<VirtualMicrophone>,
    listeners: Vec<AudioApp>,
}

const DEVICE_POLL: Duration = Duration::from_millis(1000);
const TICK: Duration = Duration::from_millis(50);

impl Supervisor {
    fn new(control: Arc<Control>, substitutes: Substitutes, assets: PipelineAssets) -> Self {
        let taps = control.taps.clone();
        Self {
            microphone: Route::with_injector(taps.clone(), control.inject.clone(), assets.clone()),
            speaker: Route::new(taps, assets, false),
            control,
            substitutes,
            seen_generation: 0,
            seen_assets_generation: 1,
            devices: Vec::new(),
            devices_at: None,
            virtual_microphone: None,
            listeners: Vec::new(),
        }
    }

    fn run(mut self) {
        while !self.control.stop.load(Ordering::Acquire) {
            let assets_gen = self.control.assets_generation.load(Ordering::Acquire);
            if assets_gen != self.seen_assets_generation {
                let assets = self.control.assets.lock().unwrap().clone();
                self.seen_assets_generation = assets_gen;
                self.microphone.set_assets(assets.clone());
                self.speaker.set_assets(assets);
            }
            let generation = self.control.generation.load(Ordering::Acquire);
            if generation != self.seen_generation || self.devices_at.map_or(true, |t| t.elapsed() >= DEVICE_POLL) {
                match device::list_devices() {
                    Ok(devices) => self.devices = devices,
                    Err(e) => {
                        log::debug!("could not list audio devices: {e:#}");
                        self.devices.clear();
                    }
                }
                self.devices_at = Some(Instant::now());
            }
            let devices_refreshed = self.devices_at.is_some_and(|t| t.elapsed() < TICK);
            let config = self.control.config.lock().unwrap().clone();
            self.seen_generation = generation;
            let microphone = self.wanted_microphone(&config);
            self.microphone.reconcile(microphone);
            if devices_refreshed {
                // Who records from the cable's far end (once a second is plenty).
                self.listeners = match &self.virtual_microphone {
                    Some(cable) => active_apps(&cable.source.id).unwrap_or_default(),
                    None => Vec::new(),
                };
            }
            let speaker = self.wanted_speaker(&config);
            self.speaker.reconcile(speaker);
            if self.control.reset_stats.swap(false, Ordering::AcqRel) {
                self.microphone.reset_stats();
                self.speaker.reset_stats();
            }
            self.publish();
            std::thread::sleep(TICK);
        }
        self.microphone.close_streams();
        self.speaker.close_streams();
    }

    fn resolve(&self, selector: &DeviceSelector, direction: Direction) -> Option<&DeviceInfo> {
        device::resolve(&self.devices, selector, direction)
    }

    /// The physical microphone a selector stands for. When the system default microphone
    /// is itself a virtual cable (people set it so that every app uses the cleaned-up
    /// voice), "default" must not lead back into our own output.
    fn physical_microphone(&self, selector: &DeviceSelector) -> Option<&DeviceInfo> {
        let chosen = self.resolve(selector, Direction::Capture);
        let follows_default = matches!(selector, DeviceSelector::Default | DeviceSelector::Communications);
        match chosen {
            Some(d) if follows_default && d.virtual_kind.is_some() => {
                let physical = || self.devices.iter().filter(|d| d.direction == Direction::Capture && d.virtual_kind.is_none());
                physical().find(|d| d.is_default_communications).or_else(|| physical().next()).or(chosen)
            }
            other => other,
        }
    }

    /// The real loudspeakers or headphones a render selector stands for. When Windows' default
    /// playback device is a virtual cable or third-party virtual speaker (e.g. Krisp Speaker),
    /// "default" automatically targets real physical headphones/speakers instead.
    fn physical_render(&self, selector: &DeviceSelector) -> Option<&DeviceInfo> {
        let chosen = self.resolve(selector, Direction::Render);
        let follows_default = matches!(selector, DeviceSelector::Default | DeviceSelector::Communications);
        match chosen {
            Some(d) if follows_default && d.virtual_kind.is_some() => {
                let physical = || self.devices.iter().filter(|d| d.direction == Direction::Render && d.virtual_kind.is_none());
                physical().find(|d| d.is_default_communications).or_else(|| physical().next()).or(chosen)
            }
            other => other,
        }
    }

    fn wanted_microphone(&mut self, config: &EngineConfig) -> Option<Wanted> {
        let cfg = &config.microphone;
        let mut message = None;

        // The virtual microphone to feed.
        let cables = device::virtual_microphones(&self.devices);
        let (sink_id, cable) = match &cfg.output {
            MicrophoneOutput::None => (None, None),
            MicrophoneOutput::Auto => match cables.first() {
                Some(c) => (Some(c.sink.id.clone()), Some(c.clone())),
                None => (None, None),
            },
            MicrophoneOutput::Device(selector) => {
                let id = self.resolve(selector, Direction::Render).map(|d| d.id.clone());
                let cable = cables.iter().find(|c| Some(&c.sink.id) == id.as_ref()).cloned();
                (id, cable)
            }
        };
        self.virtual_microphone = cable.clone();
        if !cfg.enabled {
            return None;
        }
        let output = match &self.substitutes.virtual_microphone {
            Some(sink) => Some(Output::Substitute(sink.clone())),
            None => {
                if sink_id.is_none() {
                    match cfg.output {
                        MicrophoneOutput::None => {}
                        MicrophoneOutput::Auto => {
                            message = Some(
                                "No virtual audio cable is installed, so other apps cannot receive the cleaned-up microphone yet.".to_string(),
                            )
                        }
                        MicrophoneOutput::Device(_) => message = Some("The device chosen as virtual microphone is not available.".to_string()),
                    }
                }
                sink_id.clone().map(|id| Output::Device { id })
            }
        };

        let input = match &self.substitutes.microphone {
            Some(source) => Some(Input::Substitute(source.clone())),
            None => match self.physical_microphone(&cfg.device) {
                // Recording from the cable we play into would feed our output back in.
                Some(d) if cable.as_ref().is_some_and(|c| c.source.id == d.id) => {
                    message = Some("The microphone is set to the virtual cable itself. Choose your real microphone.".to_string());
                    None
                }
                Some(d) => Some(Input::Device { id: d.id.clone(), loopback: false }),
                None => {
                    let has_any = self.devices.iter().any(|d| d.direction == Direction::Capture && d.virtual_kind.is_none());
                    message = Some(if has_any && matches!(cfg.device, DeviceSelector::Id(_) | DeviceSelector::Name(_)) {
                        "The chosen microphone is disconnected — reconnect it or pick another microphone.".to_string()
                    } else {
                        "No microphone found.".to_string()
                    });
                    None
                }
            },
        };

        // Echo reference: what the real loudspeakers play. Never the cable or a virtual speaker.
        let reference = if !cfg.pipeline.echo_cancellation {
            None
        } else if let Some(source) = &self.substitutes.loudspeaker_loopback {
            Some(Input::Substitute(source.clone()))
        } else {
            self.physical_render(&config.speaker.output)
                .filter(|d| Some(&d.id) != sink_id.as_ref())
                .map(|d| Input::Device { id: d.id.clone(), loopback: true })
        };

        Some(Wanted {
            input,
            output,
            reference,
            pipeline: Some(cfg.pipeline.clone()),
            taps: (TapSource::MicrophoneRaw, TapSource::MicrophoneProcessed),
            muted: cfg.muted,
            message,
            input_label: "microphone",
            output_label: "virtual microphone",
        })
    }

    fn wanted_speaker(&mut self, config: &EngineConfig) -> Option<Wanted> {
        let cfg = &config.speaker;
        let taps = (TapSource::SpeakerRaw, TapSource::SpeakerProcessed);
        let output_device = self.physical_render(&cfg.output).map(|d| d.id.clone());
        let processing = cfg.enabled && (cfg.source.is_some() || self.substitutes.speaker_source.is_some());
        if !processing {
            if !cfg.monitor {
                return None;
            }
            // Only listen to what the loudspeakers play.
            let (input, message) = match (&self.substitutes.speaker_source, output_device) {
                (Some(source), _) => (Some(Input::Substitute(source.clone())), None),
                (None, Some(id)) => (Some(Input::Device { id, loopback: true }), None),
                (None, None) => (None, Some("No loudspeakers or headphones found.".to_string())),
            };
            return Some(Wanted {
                input,
                output: None,
                reference: None,
                pipeline: None,
                taps,
                muted: false,
                message,
                input_label: "loudspeaker recording",
                output_label: "loudspeakers",
            });
        }

        let mut message = None;
        let source_device = cfg.source.as_ref().and_then(|s| self.resolve(s, Direction::Render)).map(|d| d.id.clone());
        let mut input = match &self.substitutes.speaker_source {
            Some(source) => Some(Input::Substitute(source.clone())),
            None => match &source_device {
                Some(id) => Some(Input::Device { id: id.clone(), loopback: true }),
                None => {
                    message = Some("The device apps should play into is not available.".to_string());
                    None
                }
            },
        };
        let output = match &self.substitutes.loudspeakers {
            Some(sink) => Some(Output::Substitute(sink.clone())),
            None => match output_device {
                // Playing into the device we record from would feed the output back in.
                Some(id) if Some(&id) == source_device.as_ref() && self.substitutes.speaker_source.is_none() => {
                    message = Some("The device apps play into and the loudspeakers must be two different devices.".to_string());
                    input = None;
                    None
                }
                Some(id) => Some(Output::Device { id }),
                None => {
                    message.get_or_insert("No loudspeakers or headphones found.".to_string());
                    None
                }
            },
        };
        Some(Wanted {
            input,
            output,
            reference: None,
            pipeline: Some(cfg.pipeline.clone()),
            taps,
            muted: false,
            message,
            input_label: "app audio",
            output_label: "loudspeakers",
        })
    }

    fn publish(&mut self) {
        let mut microphone = self.microphone.status();
        let mut speaker = self.speaker.status();
        let mut status = self.control.status.lock().unwrap();
        if !self.control.status_taken.swap(false, Ordering::AcqRel) {
            microphone.hold_peaks(&status.microphone);
            speaker.hold_peaks(&status.speaker);
        }
        *status = EngineStatus { microphone, speaker, virtual_microphone: self.virtual_microphone.clone(), listeners: self.listeners.clone() };
    }
}
