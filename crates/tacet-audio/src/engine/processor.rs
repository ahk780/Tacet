//! What happens on the capture thread of one direction: framing, the voice pipeline,
//! meters, taps, and handing the result to the output device's link.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::Result;
use tacet_core::dsp::resample::{Quality, Resampler};
use tacet_core::level;
use tacet_core::ns::VoiceIsolator;
use tacet_core::pipeline::{FrameInfo, PipelineConfig, VoicePipeline};
use tacet_core::{FRAME_SIZE, SAMPLE_RATE};

use super::taps::{TapFeed, TapSource, Taps};
use crate::link::{LinkReader, LinkWriter};

/// Meters written by an audio thread and read by the supervisor. Levels are stored in
/// hundredths of a decibel.
pub(super) struct Meters {
    pub input_rms: AtomicI32,
    pub input_peak: AtomicI32,
    pub output_rms: AtomicI32,
    pub output_peak: AtomicI32,
    pub reduction: AtomicI32,
    pub gain: AtomicI32,
    pub limiter: AtomicI32,
    pub cpu_ppm: AtomicU32,
    pub speech: AtomicBool,
    pub speaking_while_muted: AtomicBool,
    pub clipping: AtomicBool,
    pub frames: AtomicU64,
    pub speech_frames: AtomicU64,
    /// Set by the supervisor to restart the statistics.
    pub reset: AtomicBool,
    pub echo_erl: AtomicI32,
    pub echo_erle: AtomicI32,
    pub echo_delay: AtomicI32,
    pub algorithmic_latency_samples: AtomicU32,
}

pub(super) const NO_VALUE: i32 = i32::MIN;
pub(super) const SILENCE_CENTI: i32 = -20_000;

impl Default for Meters {
    fn default() -> Self {
        Self {
            input_rms: AtomicI32::new(SILENCE_CENTI),
            input_peak: AtomicI32::new(SILENCE_CENTI),
            output_rms: AtomicI32::new(SILENCE_CENTI),
            output_peak: AtomicI32::new(SILENCE_CENTI),
            reduction: AtomicI32::new(0),
            gain: AtomicI32::new(0),
            limiter: AtomicI32::new(0),
            cpu_ppm: AtomicU32::new(0),
            speech: AtomicBool::new(false),
            speaking_while_muted: AtomicBool::new(false),
            clipping: AtomicBool::new(false),
            frames: AtomicU64::new(0),
            speech_frames: AtomicU64::new(0),
            reset: AtomicBool::new(false),
            echo_erl: AtomicI32::new(NO_VALUE),
            echo_erle: AtomicI32::new(NO_VALUE),
            echo_delay: AtomicI32::new(NO_VALUE),
            algorithmic_latency_samples: AtomicU32::new(0),
        }
    }
}

pub(super) fn to_centi(db: f32) -> i32 {
    (db.clamp(-200.0, 200.0) * 100.0) as i32
}

pub(super) fn from_centi(v: i32) -> f32 {
    v as f32 / 100.0
}

/// A slot through which one thread hands an object to another without the receiver waiting.
pub(super) struct Mailbox<T> {
    slot: Mutex<Option<T>>,
    fresh: AtomicBool,
}

impl<T> Default for Mailbox<T> {
    fn default() -> Self {
        Self { slot: Mutex::new(None), fresh: AtomicBool::new(false) }
    }
}

impl<T> Mailbox<T> {
    pub(super) fn post(&self, value: T) {
        *self.slot.lock().unwrap() = Some(value);
        self.fresh.store(true, Ordering::Release);
    }

    /// Non-blocking: returns the posted object if there is a new one.
    pub(super) fn take(&self) -> Option<T> {
        if !self.fresh.load(Ordering::Acquire) {
            return None;
        }
        let mut slot = self.slot.try_lock().ok()?;
        self.fresh.store(false, Ordering::Release);
        slot.take()
    }
}

/// Speech from outside, such as an interpreter's voice, on its way into what the other side
/// of the call hears. Written by whoever speaks, read by the microphone's audio thread; the two
/// never wait for each other.
pub(super) struct Injector {
    producer: Mutex<rtrb::Producer<f32>>,
    consumer: Mutex<rtrb::Consumer<f32>>,
    capacity: usize,
    clear: AtomicBool,
    /// Keep the user's own voice out of the output. The taps still hear it.
    pub withhold_voice: AtomicBool,
}

impl Default for Injector {
    fn default() -> Self {
        // Room for half a minute of speech.
        let capacity = SAMPLE_RATE as usize * 30;
        let (producer, consumer) = rtrb::RingBuffer::new(capacity);
        Self {
            producer: Mutex::new(producer),
            consumer: Mutex::new(consumer),
            capacity,
            clear: AtomicBool::new(false),
            withhold_voice: AtomicBool::new(false),
        }
    }
}

impl Injector {
    /// Queue mono audio at 48 kHz. Returns how much of it there was room for.
    pub fn push(&self, samples: &[f32]) -> usize {
        let mut producer = self.producer.lock().unwrap();
        let mut taken = 0;
        for &sample in samples {
            if producer.push(sample).is_err() {
                break;
            }
            taken += 1;
        }
        taken
    }

    /// Samples queued and not yet played.
    pub fn waiting(&self) -> usize {
        if self.clear.load(Ordering::Relaxed) {
            return 0;
        }
        self.capacity - self.producer.lock().unwrap().slots()
    }

    /// Forget what is queued.
    pub fn clear(&self) {
        self.clear.store(true, Ordering::Release);
    }

    /// On the audio thread: the next samples to play. Returns how many were written.
    fn take(&self, out: &mut [f32]) -> usize {
        // Only this thread ever takes this lock; it cannot block.
        let Ok(mut consumer) = self.consumer.try_lock() else {
            return 0;
        };
        if self.clear.swap(false, Ordering::AcqRel) {
            while consumer.pop().is_ok() {}
            return 0;
        }
        let mut taken = 0;
        for slot in out.iter_mut() {
            match consumer.pop() {
                Ok(sample) => {
                    *slot = sample;
                    taken += 1;
                }
                Err(_) => break,
            }
        }
        taken
    }
}

/// State shared between the supervisor and the processing thread of one direction.
#[derive(Default)]
pub(super) struct RouteShared {
    pub meters: Meters,
    pub pending_pipeline: Mailbox<PipelineConfig>,
    pub pending_dpdfnet8: Mailbox<Option<PathBuf>>,
    pub pending_isolator: Mailbox<Option<Box<dyn VoiceIsolator>>>,
    pub active_isolator: Mutex<Option<String>>,
    pub muted: AtomicBool,
    /// Speech to add to the output from outside.
    pub inject: Arc<Injector>,
    /// Where processed audio goes (posted by the output stream when it opens).
    pub sink: Mailbox<LinkWriter>,
    /// The loudspeaker signal for echo cancellation (posted by the loopback stream).
    pub reference: Mailbox<LinkReader>,
}

/// Extra delay given to the microphone while echo cancellation is on, so that the
/// loudspeaker reference (recorded by loopback and passed through a link) is certain to
/// reach the canceller before its echo does.
pub(super) const ECHO_MIC_DELAY_SAMPLES: usize = 960;

pub(super) struct Processor {
    shared: Arc<RouteShared>,
    raw_tap: TapFeed,
    processed_tap: TapFeed,
    resampler: Option<Resampler>,
    /// Audio at 48 kHz waiting to fill a frame.
    pending: Vec<f32>,
    /// `None`: the audio is only listened to (levels and taps).
    pipeline: Option<VoicePipeline>,
    sink: Option<LinkWriter>,
    reference: Option<LinkReader>,
    reference_frame: Vec<f32>,
    delay_line: Vec<f32>,
    delay_pos: usize,
    delayed: Vec<f32>,
    out: Vec<f32>,
    mute_gain: f32,
    /// How much of the user's own voice reaches the output (0 while it is withheld).
    voice_gain: f32,
    injected: Vec<f32>,
    reduction_db: f32,
    cpu: f32,
    frames: u64,
    muted_speech_frames: u32,
    muted_alert_hold: u32,
    clip_hold: u32,
}

impl Processor {
    pub(super) fn new(
        shared: Arc<RouteShared>,
        taps: &Arc<Taps>,
        config: Option<PipelineConfig>,
        device_rate: u32,
        tap_sources: (TapSource, TapSource),
        dpdfnet8_path: Option<PathBuf>,
        isolator: Option<Box<dyn VoiceIsolator>>,
    ) -> Result<Self> {
        let pipeline = match config {
            Some(config) => {
                let mut pipeline = VoicePipeline::with_assets(config, dpdfnet8_path, isolator)?;
                // Load everything that could be switched on later, so that toggling a
                // feature during a call does not stall the audio thread.
                pipeline.preload()?;
                *shared.active_isolator.lock().unwrap() = pipeline.active_isolator_name().map(str::to_string);
                Some(pipeline)
            }
            None => None,
        };
        Ok(Self {
            shared,
            raw_tap: TapFeed::new(taps.clone(), tap_sources.0),
            processed_tap: TapFeed::new(taps.clone(), tap_sources.1),
            resampler: (device_rate != SAMPLE_RATE).then(|| Resampler::new(device_rate, SAMPLE_RATE, Quality::Good)),
            pending: Vec::with_capacity(16 * FRAME_SIZE),
            pipeline,
            sink: None,
            reference: None,
            reference_frame: vec![0.0; FRAME_SIZE],
            delay_line: vec![0.0; ECHO_MIC_DELAY_SAMPLES],
            delay_pos: 0,
            delayed: vec![0.0; FRAME_SIZE],
            out: vec![0.0; FRAME_SIZE],
            mute_gain: 1.0,
            voice_gain: 1.0,
            injected: vec![0.0; FRAME_SIZE],
            reduction_db: 0.0,
            cpu: 0.0,
            frames: 0,
            muted_speech_frames: 0,
            muted_alert_hold: 0,
            clip_hold: 0,
        })
    }

    /// Audio from the device, mono at the device's rate.
    pub(super) fn push(&mut self, mono: &[f32]) {
        if mono.iter().any(|x| !x.is_finite()) {
            let clean: Vec<f32> = mono.iter().map(|&x| if x.is_finite() { x.clamp(-4.0, 4.0) } else { 0.0 }).collect();
            match self.resampler.as_mut() {
                Some(r) => {
                    r.process(&clean, &mut self.pending);
                }
                None => self.pending.extend_from_slice(&clean),
            }
        } else {
            match self.resampler.as_mut() {
                Some(r) => {
                    r.process(mono, &mut self.pending);
                }
                None => self.pending.extend_from_slice(mono),
            }
        }
        // Cap stale sleep/wake or USB stall bursts to 120 ms so live latency snaps back immediately
        // without blocking the WASAPI thread for seconds.
        const MAX_PENDING: usize = 12 * FRAME_SIZE;
        if self.pending.len() > MAX_PENDING {
            let drop_n = self.pending.len() - MAX_PENDING;
            self.pending.drain(..drop_n);
        }
        let mut start = 0;
        let mut frame = [0.0f32; FRAME_SIZE];
        while self.pending.len() - start >= FRAME_SIZE {
            frame.copy_from_slice(&self.pending[start..start + FRAME_SIZE]);
            self.frame(&frame);
            start += FRAME_SIZE;
        }
        self.pending.drain(..start);
    }

    fn frame(&mut self, input: &[f32; FRAME_SIZE]) {
        let shared = self.shared.clone();
        let meters = &shared.meters;
        if let Some(sink) = shared.sink.take() {
            self.sink = Some(sink);
        }
        if let Some(reference) = shared.reference.take() {
            self.reference = Some(reference);
        }
        self.raw_tap.write(input);

        let started = Instant::now();
        let info = match self.pipeline.as_mut() {
            Some(pipeline) => {
                if let Some(path) = shared.pending_dpdfnet8.take() {
                    if let Err(e) = pipeline.set_dpdfnet8_path(path) {
                        log::error!("could not update DPDFNet8 path: {e:#}");
                    }
                }
                if let Some(iso) = shared.pending_isolator.take() {
                    pipeline.set_external_isolator(iso);
                    if let Ok(mut guard) = shared.active_isolator.try_lock() {
                        *guard = pipeline.active_isolator_name().map(str::to_string);
                    }
                }
                if let Some(cfg) = shared.pending_pipeline.take() {
                    if let Err(e) = pipeline.set_config(cfg) {
                        log::error!("could not apply settings: {e:#}");
                    }
                    if let Ok(mut guard) = shared.active_isolator.try_lock() {
                        *guard = pipeline.active_isolator_name().map(str::to_string);
                    }
                }
                if meters.reset.swap(false, Ordering::AcqRel) {
                    pipeline.reset_stats();
                }
                let echo = pipeline.config().echo_cancellation;
                let input: &[f32] = if echo {
                    // Loudspeaker reference first, then the (slightly delayed) microphone.
                    let live = match self.reference.as_mut() {
                        Some(reader) if !reader.is_abandoned() => {
                            reader.read(&mut self.reference_frame);
                            true
                        }
                        _ => false,
                    };
                    if !live {
                        self.reference = None;
                        self.reference_frame.fill(0.0);
                    }
                    if let Err(e) = pipeline.process_reference(&self.reference_frame) {
                        log::error!("echo reference rejected: {e:#}");
                    }
                    for (d, &x) in self.delayed.iter_mut().zip(input.iter()) {
                        *d = self.delay_line[self.delay_pos];
                        self.delay_line[self.delay_pos] = x;
                        self.delay_pos = (self.delay_pos + 1) % ECHO_MIC_DELAY_SAMPLES;
                    }
                    &self.delayed
                } else {
                    input
                };
                let info = match pipeline.process(input, &mut self.out) {
                    Ok(info) => info,
                    Err(e) => {
                        log::error!("processing failed: {e:#}");
                        self.out.fill(0.0);
                        FrameInfo::default()
                    }
                };
                let stats = pipeline.stats();
                meters.frames.store(stats.frames, Ordering::Relaxed);
                meters.speech_frames.store(stats.speech_frames, Ordering::Relaxed);
                let latency = pipeline.latency_samples() + if echo { ECHO_MIC_DELAY_SAMPLES } else { 0 };
                meters.algorithmic_latency_samples.store(latency as u32, Ordering::Relaxed);
                if echo && stats.frames % 50 == 0 {
                    let e = pipeline.echo_stats();
                    meters.echo_erl.store(e.echo_return_loss_db.map_or(NO_VALUE, to_centi), Ordering::Relaxed);
                    meters.echo_erle.store(e.echo_return_loss_enhancement_db.map_or(NO_VALUE, to_centi), Ordering::Relaxed);
                    meters.echo_delay.store(e.delay_ms.unwrap_or(NO_VALUE), Ordering::Relaxed);
                }
                info
            }
            None => {
                self.out.copy_from_slice(input);
                if meters.reset.swap(false, Ordering::AcqRel) {
                    self.frames = 0;
                }
                self.frames += 1;
                meters.frames.store(self.frames, Ordering::Relaxed);
                let measured = level::measure(input);
                FrameInfo { input: measured, output: measured, ..Default::default() }
            }
        };
        let spent = started.elapsed().as_secs_f32() / (FRAME_SIZE as f32 / SAMPLE_RATE as f32);
        self.cpu += (spent - self.cpu) * 0.02;

        // Mute with a ramp across one frame.
        let wanted = if shared.muted.load(Ordering::Relaxed) { 0.0 } else { 1.0 };
        if wanted != 1.0 || self.mute_gain != 1.0 {
            let step = (wanted - self.mute_gain) / FRAME_SIZE as f32;
            for v in self.out.iter_mut() {
                self.mute_gain += step;
                *v *= self.mute_gain;
            }
            self.mute_gain = wanted;
        }

        self.processed_tap.write(&self.out);

        // What the other side hears: the user's own voice, unless someone speaks for them,
        // and whatever is said on their behalf. Listeners on the tap get the voice alone.
        let keep = if shared.inject.withhold_voice.load(Ordering::Relaxed) { 0.0 } else { 1.0 };
        if keep != 1.0 || self.voice_gain != 1.0 {
            let step = (keep - self.voice_gain) / FRAME_SIZE as f32;
            for v in self.out.iter_mut() {
                self.voice_gain += step;
                *v *= self.voice_gain;
            }
            self.voice_gain = keep;
        }
        let spoken = shared.inject.take(&mut self.injected);
        // While muted nothing is said for the user either; what was queued is let go.
        if spoken > 0 && wanted == 1.0 {
            for (v, s) in self.out.iter_mut().zip(&self.injected[..spoken]) {
                *v = (*v + s).clamp(-1.0, 1.0);
            }
        }
        if let Some(sink) = self.sink.as_mut() {
            if sink.is_abandoned() {
                self.sink = None;
            } else {
                sink.write(&self.out);
            }
        }

        meters.input_rms.store(to_centi(info.input.rms_db), Ordering::Relaxed);
        meters.input_peak.fetch_max(to_centi(info.input.peak_db), Ordering::Relaxed);
        // The output meter shows what really leaves: silence while muted, the interpreter's
        // voice while it speaks. (The noise-reduction figure below stays with the pipeline.)
        let leaving = level::measure(&self.out);
        meters.output_rms.store(to_centi(leaving.rms_db), Ordering::Relaxed);
        meters.output_peak.fetch_max(to_centi(leaving.peak_db), Ordering::Relaxed);
        if info.input.rms_db > -70.0 {
            let now = (info.input.rms_db - info.output.rms_db + info.gain_db).clamp(0.0, 60.0);
            self.reduction_db += (now - self.reduction_db) * 0.05;
        } else {
            self.reduction_db *= 0.98;
        }
        meters.reduction.store(to_centi(self.reduction_db), Ordering::Relaxed);
        meters.gain.store(to_centi(info.gain_db), Ordering::Relaxed);
        meters.limiter.fetch_max(to_centi(info.limiter_reduction_db), Ordering::Relaxed);
        meters.cpu_ppm.store((self.cpu * 1e6) as u32, Ordering::Relaxed);
        meters.speech.store(info.speech, Ordering::Relaxed);

        // Detect sustained speech while muted (>= 350 ms) with a 2 s display hold.
        if wanted == 0.0 {
            if info.speech {
                self.muted_speech_frames = self.muted_speech_frames.saturating_add(1);
                if self.muted_speech_frames >= 35 {
                    self.muted_alert_hold = 200;
                }
            } else {
                self.muted_speech_frames = 0;
                self.muted_alert_hold = self.muted_alert_hold.saturating_sub(1);
            }
        } else {
            self.muted_speech_frames = 0;
            self.muted_alert_hold = 0;
        }
        meters.speaking_while_muted.store(self.muted_alert_hold > 0, Ordering::Relaxed);

        // Flag hardware ADC clipping on the raw input (> -0.5 dBFS) with a 2.5 s hold.
        if info.input.peak_db > -0.5 {
            self.clip_hold = 250;
        } else {
            self.clip_hold = self.clip_hold.saturating_sub(1);
        }
        meters.clipping.store(self.clip_hold > 0, Ordering::Relaxed);
    }
}
