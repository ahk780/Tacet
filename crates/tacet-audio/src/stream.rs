//! Audio streams: a device plus the thread that serves it.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};

use crate::device::{DeviceSelector, Direction};

/// What a stream ended up with after the device was opened.
#[derive(Debug, Clone, PartialEq)]
pub struct StreamInfo {
    pub device_id: String,
    pub device_name: String,
    /// Whether the stream records or plays.
    pub direction: Direction,
    /// A recording of what a playback device is playing.
    pub loopback: bool,
    /// Sample rate of the samples exchanged with the callback.
    pub sample_rate: u32,
    /// Channels of the device (the callback always sees mono).
    pub channels: u16,
    /// Size of the device buffer in frames.
    pub buffer_frames: u32,
    /// Frames per device period: the usual size of one callback.
    pub period_frames: u32,
}

/// Receives recorded audio: mono samples at the stream's sample rate. Runs on a real-time
/// thread: it must not block.
pub type CaptureCallback = Box<dyn FnMut(&[f32]) + Send>;
/// Supplies audio to play: fills the buffer with mono samples at the stream's sample rate.
/// Runs on a real-time thread: it must not block.
pub type RenderCallback = Box<dyn FnMut(&mut [f32]) + Send>;

pub(crate) struct StreamShared {
    pub stop: AtomicBool,
    pub running: AtomicBool,
    pub error: Mutex<Option<String>>,
}

/// A running stream. Dropping it stops the stream and waits for its thread.
pub struct Stream {
    info: StreamInfo,
    shared: Arc<StreamShared>,
    join: Option<JoinHandle<()>>,
}

/// The loop a stream thread runs once its device is open.
pub(crate) type StreamLoop = Box<dyn FnOnce() -> Result<()>>;

/// Start a thread that owns a stream. `setup` runs on that thread and returns the stream's
/// description plus the loop to run; the description (or the error) is handed back before
/// this function returns.
pub(crate) fn spawn_stream<F>(name: &str, setup: F) -> Result<Stream>
where
    F: FnOnce(&Arc<StreamShared>) -> Result<(StreamInfo, StreamLoop)> + Send + 'static,
{
    let shared = Arc::new(StreamShared { stop: AtomicBool::new(false), running: AtomicBool::new(true), error: Mutex::new(None) });
    let (tx, rx) = mpsc::channel::<Result<StreamInfo>>();
    let thread_shared = shared.clone();
    let join = std::thread::Builder::new()
        .name(name.to_string())
        .spawn(move || {
            // Runs however the thread ends, so that a crashed stream is noticed and reopened.
            struct Finish(Arc<StreamShared>);
            impl Drop for Finish {
                fn drop(&mut self) {
                    if std::thread::panicking() {
                        if let Ok(mut error) = self.0.error.lock() {
                            error.get_or_insert_with(|| "the audio thread stopped unexpectedly".to_string());
                        }
                    }
                    self.0.running.store(false, Ordering::Release);
                }
            }
            let _finish = Finish(thread_shared.clone());
            let result = match setup(&thread_shared) {
                Ok((info, run)) => {
                    let _ = tx.send(Ok(info));
                    run()
                }
                Err(e) => {
                    let _ = tx.send(Err(e));
                    Ok(())
                }
            };
            if let Err(e) = result {
                log::warn!("audio stream ended: {e:#}");
                *thread_shared.error.lock().unwrap() = Some(format!("{e:#}"));
            }
        })
        .context("starting an audio thread")?;
    match rx.recv_timeout(Duration::from_secs(20)) {
        Ok(Ok(info)) => Ok(Stream { info, shared, join: Some(join) }),
        Ok(Err(e)) => {
            let _ = join.join();
            Err(e)
        }
        Err(_) => {
            shared.stop.store(true, Ordering::Release);
            bail!("the audio device did not respond")
        }
    }
}

impl Stream {
    /// Record from a microphone, or (with `loopback`) record what a playback device plays.
    /// `make` is called once, on the stream's thread, with the stream's format, and returns
    /// the callback that receives the audio.
    pub fn capture(
        selector: &DeviceSelector,
        loopback: bool,
        make: impl FnOnce(&StreamInfo) -> Result<CaptureCallback> + Send + 'static,
    ) -> Result<Stream> {
        #[cfg(windows)]
        {
            crate::windows::open_capture(selector, loopback, Box::new(make))
        }
        #[cfg(not(windows))]
        {
            let _ = (selector, loopback, make);
            bail!("audio devices are only supported on Windows in this version")
        }
    }

    /// Play to a device. `make` is called once, on the stream's thread, with the stream's
    /// format, and returns the callback that supplies the audio.
    pub fn render(selector: &DeviceSelector, make: impl FnOnce(&StreamInfo) -> Result<RenderCallback> + Send + 'static) -> Result<Stream> {
        #[cfg(windows)]
        {
            crate::windows::open_render(selector, Box::new(make))
        }
        #[cfg(not(windows))]
        {
            let _ = (selector, make);
            bail!("audio devices are only supported on Windows in this version")
        }
    }

    /// A stand-in for a recording device: delivers prepared audio in real time.
    pub fn substitute_capture(source: SubstituteSource, make: impl FnOnce(&StreamInfo) -> Result<CaptureCallback> + Send + 'static) -> Result<Stream> {
        spawn_stream("tacet-substitute-in", move |shared| {
            if source.sample_rate == 0 || source.block == 0 {
                bail!("{}: unusable format", source.name);
            }
            let info = StreamInfo {
                device_id: format!("substitute:{}", source.name),
                device_name: source.name.clone(),
                direction: Direction::Capture,
                loopback: false,
                sample_rate: source.sample_rate,
                channels: 1,
                buffer_frames: source.block as u32,
                period_frames: source.block as u32,
            };
            let mut callback = make(&info)?;
            let shared = shared.clone();
            let run = move || -> Result<()> {
                let mut clock = Pacer::new(source.sample_rate, source.clock_ppm, source.block);
                let mut block = vec![0.0f32; source.block];
                let mut position = 0usize;
                while !shared.stop.load(Ordering::Acquire) {
                    for _ in 0..clock.blocks_due() {
                        for v in block.iter_mut() {
                            if position >= source.samples.len() && source.repeat && !source.samples.is_empty() {
                                position = 0;
                            }
                            // After the end: silence, like a microphone in a quiet room.
                            *v = source.samples.get(position).copied().unwrap_or(0.0);
                            position += 1;
                        }
                        callback(&block);
                    }
                    clock.sleep();
                }
                Ok(())
            };
            Ok((info, Box::new(run) as StreamLoop))
        })
    }

    /// A stand-in for a playback device: pulls audio in real time and keeps it.
    pub fn substitute_render(sink: SubstituteSink, make: impl FnOnce(&StreamInfo) -> Result<RenderCallback> + Send + 'static) -> Result<Stream> {
        spawn_stream("tacet-substitute-out", move |shared| {
            if sink.sample_rate == 0 || sink.block == 0 {
                bail!("{}: unusable format", sink.name);
            }
            let info = StreamInfo {
                device_id: format!("substitute:{}", sink.name),
                device_name: sink.name.clone(),
                direction: Direction::Render,
                loopback: false,
                sample_rate: sink.sample_rate,
                channels: 1,
                buffer_frames: sink.block as u32,
                period_frames: sink.block as u32,
            };
            let mut callback = make(&info)?;
            let shared = shared.clone();
            let run = move || -> Result<()> {
                let mut clock = Pacer::new(sink.sample_rate, sink.clock_ppm, sink.block);
                let mut block = vec![0.0f32; sink.block];
                while !shared.stop.load(Ordering::Acquire) {
                    for _ in 0..clock.blocks_due() {
                        callback(&mut block);
                        let mut collected = sink.collected.lock().unwrap();
                        collected.extend_from_slice(&block);
                        if sink.keep > 0 && collected.len() > sink.keep * 2 {
                            let surplus = collected.len() - sink.keep;
                            collected.drain(..surplus);
                        }
                    }
                    clock.sleep();
                }
                Ok(())
            };
            Ok((info, Box::new(run) as StreamLoop))
        })
    }

    pub fn info(&self) -> &StreamInfo {
        &self.info
    }

    /// Whether the stream's thread is still serving the device.
    pub fn is_running(&self) -> bool {
        self.shared.running.load(Ordering::Acquire)
    }

    /// Why the stream stopped, if it stopped by itself (device unplugged, format changed...).
    pub fn error(&self) -> Option<String> {
        self.shared.error.lock().unwrap().clone()
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Release);
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}

/// Prepared audio that stands in for a recording device (for tests and demonstrations).
#[derive(Debug, Clone)]
pub struct SubstituteSource {
    pub name: String,
    /// Mono samples.
    pub samples: Arc<Vec<f32>>,
    pub sample_rate: u32,
    /// Start again at the end instead of continuing with silence.
    pub repeat: bool,
    /// How much faster than the system clock this pretend device runs, in parts per million.
    pub clock_ppm: f64,
    /// Samples delivered per block.
    pub block: usize,
}

impl SubstituteSource {
    pub fn new(name: &str, samples: Vec<f32>, sample_rate: u32) -> Self {
        Self { name: name.to_string(), samples: Arc::new(samples), sample_rate, repeat: false, clock_ppm: 0.0, block: (sample_rate / 100) as usize }
    }
}

/// Stands in for a playback device and keeps what would have been played.
#[derive(Debug, Clone)]
pub struct SubstituteSink {
    pub name: String,
    pub sample_rate: u32,
    /// Samples requested per block.
    pub block: usize,
    pub clock_ppm: f64,
    pub collected: Arc<Mutex<Vec<f32>>>,
    /// Keep only this many of the latest samples (0: keep everything, as tests want).
    pub keep: usize,
}

impl SubstituteSink {
    pub fn new(name: &str, sample_rate: u32) -> Self {
        Self { name: name.to_string(), sample_rate, block: (sample_rate / 100) as usize, clock_ppm: 0.0, collected: Arc::default(), keep: 0 }
    }

    /// A copy of everything collected so far.
    pub fn snapshot(&self) -> Vec<f32> {
        self.collected.lock().unwrap().clone()
    }
}

/// Paces a pretend device: says how many blocks are due according to its clock.
struct Pacer {
    start: Instant,
    blocks_per_second: f64,
    done: u64,
}

impl Pacer {
    fn new(sample_rate: u32, clock_ppm: f64, block: usize) -> Self {
        Self { start: Instant::now(), blocks_per_second: sample_rate as f64 * (1.0 + clock_ppm * 1e-6) / block as f64, done: 0 }
    }

    fn blocks_due(&mut self) -> u64 {
        let due = (self.start.elapsed().as_secs_f64() * self.blocks_per_second) as u64;
        // After a long stall (a suspended machine), do not replay the gap.
        let n = due.saturating_sub(self.done).min(50);
        self.done = due;
        n
    }

    fn sleep(&self) {
        let next = (self.done + 1) as f64 / self.blocks_per_second;
        let wait = next - self.start.elapsed().as_secs_f64();
        std::thread::sleep(Duration::from_secs_f64(wait.clamp(0.0002, 0.1)));
    }
}
