//! One direction of the engine (microphone or speaker): its streams and their upkeep.

use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::Result;
use tacet_core::aec::EchoStats;
use tacet_core::pipeline::PipelineConfig;
use tacet_core::{FRAME_SIZE, SAMPLE_RATE};

use super::processor::{from_centi, Injector, Processor, RouteShared, NO_VALUE, SILENCE_CENTI};
use super::taps::{TapSource, Taps};
use super::{PipelineAssets, RouteState, RouteStatus};
use crate::device::DeviceSelector;
use crate::link::{link, LinkCounters, LinkOptions};
use crate::stream::{CaptureCallback, RenderCallback, Stream, StreamInfo, SubstituteSink, SubstituteSource};

/// Something to record from.
#[derive(Debug, Clone)]
pub(super) enum Input {
    Device { id: String, loopback: bool },
    Substitute(SubstituteSource),
}

impl Input {
    /// Identity: an open stream is kept as long as this stays the same.
    fn key(&self) -> String {
        match self {
            Input::Device { id, loopback } => format!("{}{id}", if *loopback { "loopback:" } else { "" }),
            Input::Substitute(s) => format!("substitute:{}", s.name),
        }
    }

    fn open(&self, make: impl FnOnce(&StreamInfo) -> Result<CaptureCallback> + Send + 'static) -> Result<Opened> {
        let (stream, keepalive) = match self {
            Input::Device { id, loopback } => {
                let selector = DeviceSelector::Id(id.clone());
                let stream = Stream::capture(&selector, *loopback, make)?;
                // A loopback recording only delivers audio while something is playing.
                // Playing silence keeps it flowing, which keeps the timing steady.
                let keepalive = if *loopback {
                    Stream::render(&selector, |_| Ok(Box::new(|out: &mut [f32]| out.fill(0.0)) as RenderCallback))
                        .map_err(|e| log::warn!("could not keep the loopback recording running: {e:#}"))
                        .ok()
                } else {
                    None
                };
                (stream, keepalive)
            }
            Input::Substitute(source) => (Stream::substitute_capture(source.clone(), make)?, None),
        };
        Ok(Opened { stream, key: self.key(), _keepalive: keepalive })
    }
}

/// Something to play into.
#[derive(Debug, Clone)]
pub(super) enum Output {
    Device { id: String },
    Substitute(SubstituteSink),
}

impl Output {
    fn key(&self) -> String {
        match self {
            Output::Device { id } => id.clone(),
            Output::Substitute(s) => format!("substitute:{}", s.name),
        }
    }

    fn open(&self, make: impl FnOnce(&StreamInfo) -> Result<RenderCallback> + Send + 'static) -> Result<Opened> {
        let stream = match self {
            Output::Device { id } => Stream::render(&DeviceSelector::Id(id.clone()), make)?,
            Output::Substitute(sink) => Stream::substitute_render(sink.clone(), make)?,
        };
        Ok(Opened { stream, key: self.key(), _keepalive: None })
    }
}

/// One open stream together with what it was opened for.
struct Opened {
    stream: Stream,
    key: String,
    _keepalive: Option<Stream>,
}

impl Opened {
    fn healthy(&self) -> bool {
        self.stream.is_running()
    }

    fn period_ms(&self) -> f32 {
        let info = self.stream.info();
        info.period_frames as f32 * 1e3 / info.sample_rate.max(1) as f32
    }
}

/// Whether the stream in `open` is the one `key` asks for and still alive.
fn matches(open: &Option<Opened>, key: &Option<String>) -> bool {
    match (open, key) {
        (Some(open), Some(key)) => open.healthy() && &open.key == key,
        (None, None) => true,
        _ => false,
    }
}

/// Counters and latency of a link, shared with the supervisor.
#[derive(Default)]
struct LinkProbe {
    counters: Mutex<Option<Arc<LinkCounters>>>,
    latency_centi_ms: AtomicI32,
    /// The link's ratio correction in tenths of a part per million.
    speed_deci_ppm: AtomicI32,
}

impl LinkProbe {
    fn counts(&self) -> (u64, u64) {
        self.counters.lock().unwrap().as_ref().map_or((0, 0), |c| (c.underruns.load(Ordering::Relaxed), c.overruns.load(Ordering::Relaxed)))
    }
}

/// What a direction should be doing, worked out from the configuration and the devices
/// that are present.
pub(super) struct Wanted {
    pub input: Option<Input>,
    pub output: Option<Output>,
    /// What the loudspeakers play, for echo cancellation.
    pub reference: Option<Input>,
    /// `None`: listen only.
    pub pipeline: Option<PipelineConfig>,
    pub taps: (TapSource, TapSource),
    pub muted: bool,
    /// A problem found while working this out.
    pub message: Option<String>,
    /// What to call the two ends in messages.
    pub input_label: &'static str,
    pub output_label: &'static str,
}

pub(super) struct Route {
    shared: Arc<RouteShared>,
    taps: Arc<Taps>,
    /// The stream that records and processes.
    input: Option<Opened>,
    /// The stream that plays the result.
    output: Option<Opened>,
    /// Loopback recording of the loudspeakers for echo cancellation.
    reference: Option<Opened>,
    output_probe: Arc<LinkProbe>,
    reference_probe: Arc<LinkProbe>,
    input_retry_at: Option<Instant>,
    output_retry_at: Option<Instant>,
    reference_retry_at: Option<Instant>,
    last_input_key: Option<String>,
    last_output_key: Option<String>,
    last_reference_key: Option<String>,
    input_failures: u32,
    message: Option<String>,
    /// Whether the direction is switched on at all.
    wanted: bool,
    pipeline: Option<PipelineConfig>,
    /// Totals of earlier streams of this direction (before a device change).
    carried_frames: u64,
    carried_speech_frames: u64,
    /// Optional external model assets (DPDFNet8 Ultra, VoxLock voice isolator).
    assets: PipelineAssets,
    /// Whether this route should use the external target-speaker isolator (microphone only).
    use_isolator: bool,
}

const RETRY_AFTER: Duration = Duration::from_millis(1500);

fn due(at: Option<Instant>) -> bool {
    at.map_or(true, |t| Instant::now() >= t)
}

impl Route {
    /// A direction into whose output speech can be put from outside.
    pub(super) fn with_injector(taps: Arc<Taps>, injector: Arc<Injector>, assets: PipelineAssets) -> Self {
        let mut route = Self::new(taps, assets, true);
        route.shared = Arc::new(RouteShared { inject: injector, ..Default::default() });
        route
    }

    pub(super) fn new(taps: Arc<Taps>, assets: PipelineAssets, use_isolator: bool) -> Self {
        Self {
            shared: Arc::default(),
            taps,
            input: None,
            output: None,
            reference: None,
            output_probe: Arc::default(),
            reference_probe: Arc::default(),
            input_retry_at: None,
            output_retry_at: None,
            reference_retry_at: None,
            last_input_key: None,
            last_output_key: None,
            last_reference_key: None,
            input_failures: 0,
            message: None,
            wanted: false,
            pipeline: None,
            carried_frames: 0,
            carried_speech_frames: 0,
            assets,
            use_isolator,
        }
    }

    /// Update external model assets without interrupting a running stream.
    pub(super) fn set_assets(&mut self, assets: PipelineAssets) {
        self.assets = assets;
        if self.input.is_some() {
            self.shared.pending_dpdfnet8.post(self.assets.dpdfnet8_path.clone());
            if self.use_isolator {
                let iso = self.assets.isolator.as_ref().and_then(|make| make());
                self.shared.pending_isolator.post(iso);
            }
        }
    }

    pub(super) fn close_streams(&mut self) {
        // The input first: its thread writes into the other two.
        if self.input.take().is_some() {
            self.carried_frames += self.shared.meters.frames.load(Ordering::Relaxed);
            self.carried_speech_frames += self.shared.meters.speech_frames.load(Ordering::Relaxed);
            // Preserve the shared injector across device switches/reconnects so the interpreter
            // stays connected to the live microphone route.
            let inject = self.shared.inject.clone();
            self.shared = Arc::new(RouteShared { inject, ..Default::default() });
        }
        self.output = None;
        self.reference = None;
    }

    pub(super) fn reset_stats(&mut self) {
        self.carried_frames = 0;
        self.carried_speech_frames = 0;
        self.shared.meters.reset.store(true, Ordering::Release);
    }

    /// Bring the open streams in line with what is wanted.
    pub(super) fn reconcile(&mut self, wanted: Option<Wanted>) {
        let Some(w) = wanted else {
            self.close_streams();
            self.wanted = false;
            self.message = None;
            self.pipeline = None;
            self.input_retry_at = None;
            self.output_retry_at = None;
            self.reference_retry_at = None;
            self.last_input_key = None;
            self.last_output_key = None;
            self.last_reference_key = None;
            self.input_failures = 0;
            return;
        };
        self.wanted = true;
        let mut message = w.message.clone();

        // Settings of the voice pipeline travel to the audio thread; a change between
        // processing and only listening needs a new stream.
        if self.pipeline != w.pipeline {
            match (&self.pipeline, &w.pipeline) {
                (Some(_), Some(new)) if self.input.is_some() => self.shared.pending_pipeline.post(new.clone()),
                _ => self.close_streams(),
            }
            self.pipeline = w.pipeline.clone();
        }

        // Input: the recording stream, with the processing on its thread.
        let input_key = w.input.as_ref().map(Input::key);
        if input_key != self.last_input_key {
            // Switching to a different device takes effect immediately without waiting for any
            // previous device's retry backoff.
            self.last_input_key = input_key.clone();
            self.input_retry_at = None;
            self.input_failures = 0;
        }
        if !matches(&self.input, &input_key) {
            if let Some(e) = self.input.as_ref().and_then(|old| old.stream.error()) {
                log::warn!("{} stream ended: {e}", w.input_label);
                self.input_retry_at = Some(Instant::now() + RETRY_AFTER);
            }
            self.close_streams();
            if let Some(input) = &w.input {
                if due(self.input_retry_at) {
                    let (shared, taps, pipeline, tap_sources) = (self.shared.clone(), self.taps.clone(), w.pipeline.clone(), w.taps);
                    let dpdfnet8_path = self.assets.dpdfnet8_path.clone();
                    let isolator = if self.use_isolator && pipeline.is_some() {
                        self.assets.isolator.as_ref().and_then(|make| make())
                    } else {
                        None
                    };
                    let opened = input.open(move |info: &StreamInfo| {
                        let mut processor =
                            Processor::new(shared, &taps, pipeline, info.sample_rate, tap_sources, dpdfnet8_path, isolator)?;
                        Ok(Box::new(move |mono: &[f32]| processor.push(mono)) as CaptureCallback)
                    });
                    match opened {
                        Ok(opened) => {
                            log::info!("{}: {}", w.input_label, opened.stream.info().device_name);
                            self.input = Some(opened);
                            self.input_retry_at = None;
                            self.input_failures = 0;
                        }
                        Err(e) => {
                            message.get_or_insert(format!("Cannot open the {}: {e:#}", w.input_label));
                            self.input_failures = self.input_failures.saturating_add(1);
                            self.input_retry_at = Some(Instant::now() + RETRY_AFTER);
                        }
                    }
                } else {
                    message = message.or_else(|| self.message.clone()).or_else(|| Some(format!("Reconnecting to the {}...", w.input_label)));
                }
            }
        }
        self.shared.muted.store(w.muted, Ordering::Relaxed);

        if self.input.is_some() {
            // Output: plays what the processing thread produces.
            let output_key = w.output.as_ref().map(Output::key);
            if output_key != self.last_output_key {
                self.last_output_key = output_key.clone();
                self.output_retry_at = None;
            }
            if !matches(&self.output, &output_key) {
                self.output = None;
                if let Some(output) = w.output.as_ref().filter(|_| due(self.output_retry_at)) {
                    let (shared, probe) = (self.shared.clone(), self.output_probe.clone());
                    let opened = output.open(move |info: &StreamInfo| {
                        let (writer, mut reader) = link(LinkOptions::new(SAMPLE_RATE, info.sample_rate));
                        *probe.counters.lock().unwrap() = Some(reader.counters().clone());
                        shared.sink.post(writer);
                        let mut calls = 0u32;
                        Ok(Box::new(move |out: &mut [f32]| {
                            reader.read(out);
                            calls = calls.wrapping_add(1);
                            if calls % 16 == 0 {
                                probe.latency_centi_ms.store((reader.latency_ms() * 100.0) as i32, Ordering::Relaxed);
                                probe.speed_deci_ppm.store(((reader.status().speed - 1.0) * 1e7) as i32, Ordering::Relaxed);
                            }
                        }) as RenderCallback)
                    });
                    match opened {
                        Ok(opened) => {
                            log::info!("{}: {}", w.output_label, opened.stream.info().device_name);
                            self.output = Some(opened);
                            self.output_retry_at = None;
                        }
                        Err(e) => {
                            message.get_or_insert(format!("Cannot open the {}: {e:#}", w.output_label));
                            self.output_retry_at = Some(Instant::now() + RETRY_AFTER);
                        }
                    }
                }
            }

            // Echo reference: what the loudspeakers play.
            let reference_key = w.reference.as_ref().map(Input::key);
            if reference_key != self.last_reference_key {
                self.last_reference_key = reference_key.clone();
                self.reference_retry_at = None;
            }
            if !matches(&self.reference, &reference_key) {
                self.reference = None;
                if let Some(reference) = w.reference.as_ref().filter(|_| due(self.reference_retry_at)) {
                    let (shared, probe) = (self.shared.clone(), self.reference_probe.clone());
                    let opened = reference.open(move |info: &StreamInfo| {
                        // The reference must not arrive later than its echo: keep its
                        // cushion from growing much.
                        let options = LinkOptions { max_target_ms: 12.0, ..LinkOptions::new(info.sample_rate, SAMPLE_RATE) };
                        let (mut writer, reader) = link(options);
                        *probe.counters.lock().unwrap() = Some(reader.counters().clone());
                        shared.reference.post(reader);
                        Ok(Box::new(move |mono: &[f32]| {
                            writer.write(mono);
                        }) as CaptureCallback)
                    });
                    match opened {
                        Ok(opened) => {
                            log::info!("echo reference: {}", opened.stream.info().device_name);
                            self.reference = Some(opened);
                            self.reference_retry_at = None;
                        }
                        Err(e) => {
                            message.get_or_insert(format!("Echo cancellation cannot listen to the loudspeakers: {e:#}"));
                            self.reference_retry_at = Some(Instant::now() + RETRY_AFTER);
                        }
                    }
                }
            }
        }
        self.message = message;
    }

    pub(super) fn status(&self) -> RouteStatus {
        if !self.wanted {
            return RouteStatus::default();
        }
        let m = &self.shared.meters;
        let frames = m.frames.load(Ordering::Relaxed);
        let healthy = self.input.as_ref().is_some_and(Opened::healthy);
        let state = if healthy && frames > 0 {
            RouteState::Running
        } else if self.input.is_none() && self.message.is_some() && (self.input_retry_at.is_none() || self.input_failures >= 3) {
            RouteState::Error
        } else {
            RouteState::Starting
        };
        let (out_under, out_over) = if self.output.is_some() { self.output_probe.counts() } else { (0, 0) };
        let (ref_under, ref_over) = if self.reference.is_some() { self.reference_probe.counts() } else { (0, 0) };

        // Delay estimate: waiting for the input device to deliver a block, the processing,
        // the link to the output device, and that device's buffer.
        let period_ms = |o: &Option<Opened>| o.as_ref().map_or(0.0, Opened::period_ms);
        let mut latency_ms = period_ms(&self.input) + m.algorithmic_latency_samples.load(Ordering::Relaxed) as f32 * 1e3 / SAMPLE_RATE as f32;
        if self.output.is_some() {
            latency_ms += from_centi(self.output_probe.latency_centi_ms.load(Ordering::Relaxed)) + period_ms(&self.output);
        }
        let optional = |a: &AtomicI32| Some(a.load(Ordering::Relaxed)).filter(|&v| v != NO_VALUE);
        let echo = self.reference.is_some().then(|| EchoStats {
            echo_return_loss_db: optional(&m.echo_erl).map(from_centi),
            echo_return_loss_enhancement_db: optional(&m.echo_erle).map(from_centi),
            delay_ms: optional(&m.echo_delay),
        });
        let frame_seconds = FRAME_SIZE as f64 / SAMPLE_RATE as f64;
        RouteStatus {
            state,
            message: self.message.clone(),
            input_device: self.input.as_ref().map(|o| o.stream.info().device_name.clone()),
            output_device: self.output.as_ref().map(|o| o.stream.info().device_name.clone()),
            processing: self.pipeline.is_some() && state == RouteState::Running,
            input_level_db: from_centi(m.input_rms.load(Ordering::Relaxed)),
            input_peak_db: from_centi(m.input_peak.swap(SILENCE_CENTI, Ordering::Relaxed)),
            output_level_db: from_centi(m.output_rms.load(Ordering::Relaxed)),
            output_peak_db: from_centi(m.output_peak.swap(SILENCE_CENTI, Ordering::Relaxed)),
            reduction_db: from_centi(m.reduction.load(Ordering::Relaxed)),
            speech: m.speech.load(Ordering::Relaxed),
            speaking_while_muted: m.speaking_while_muted.load(Ordering::Relaxed),
            clipping: m.clipping.load(Ordering::Relaxed),
            talk_seconds: (self.carried_speech_frames + m.speech_frames.load(Ordering::Relaxed)) as f64 * frame_seconds,
            seconds: (self.carried_frames + frames) as f64 * frame_seconds,
            gain_db: from_centi(m.gain.load(Ordering::Relaxed)),
            limiter_reduction_db: from_centi(m.limiter.swap(0, Ordering::Relaxed)),
            latency_ms,
            drift_ppm: if self.output.is_some() { self.output_probe.speed_deci_ppm.load(Ordering::Relaxed) as f32 / 10.0 } else { 0.0 },
            cpu_load: m.cpu_ppm.load(Ordering::Relaxed) as f32 * 1e-6,
            underruns: out_under + ref_under,
            overruns: out_over + ref_over,
            echo,
            voice_isolator: self.shared.active_isolator.lock().unwrap().clone(),
        }
    }
}
