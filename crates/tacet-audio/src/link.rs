//! Links between audio clocks.
//!
//! A microphone, a loudspeaker and a virtual cable each run on their own clock. Two clocks
//! that are both nominally 48 kHz differ by a few hundred parts per million, so audio handed
//! from one device to another slowly piles up or runs dry. A [`link`] is a lock-free queue
//! between a writer on one clock and a reader on another; the reader resamples by a ratio
//! that is steered, very gently, so that the amount of audio waiting in the queue stays
//! constant. It also converts between sample rates on the way.
//!
//! The writer and the reader may live on different real-time threads; neither ever blocks.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use tacet_core::dsp::resample::{Quality, Resampler};

/// Counters shared by both ends of a link.
#[derive(Debug, Default)]
pub struct LinkCounters {
    /// Times the reader found too little audio waiting and had to output silence.
    pub underruns: AtomicU64,
    /// Times audio had to be discarded because the reader fell behind.
    pub overruns: AtomicU64,
    /// Samples discarded in total (writer side and reader side).
    pub dropped_samples: AtomicU64,
    /// When the writer last delivered a block (nanoseconds on the link's clock).
    last_write_ns: AtomicU64,
    /// Size of the largest block the writer has delivered recently, in samples.
    write_block: AtomicU64,
}

/// The largest of the last few values: how block sizes are tracked. A regular pattern of
/// sizes gives a steady result, and one unusual block is forgotten after `LEN` more.
#[derive(Debug, Clone)]
struct RecentMax {
    values: [u32; Self::LEN],
    next: usize,
}

impl RecentMax {
    const LEN: usize = 64;

    fn new() -> Self {
        Self { values: [0; Self::LEN], next: 0 }
    }

    fn push(&mut self, value: usize) -> usize {
        self.values[self.next] = value.min(u32::MAX as usize) as u32;
        self.next = (self.next + 1) % Self::LEN;
        self.values.iter().copied().max().unwrap_or(0) as usize
    }
}

/// Nanoseconds since the first call in this process: the clock both ends of a link share.
pub fn now_ns() -> u64 {
    use std::sync::OnceLock;
    use std::time::Instant;
    static ORIGIN: OnceLock<Instant> = OnceLock::new();
    ORIGIN.get_or_init(Instant::now).elapsed().as_nanos() as u64
}

/// A snapshot of a link's state for display and tests.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinkStatus {
    pub underruns: u64,
    pub overruns: u64,
    /// Audio waiting in the queue, in milliseconds (smoothed).
    pub fill_ms: f32,
    /// The fill the reader steers towards, in milliseconds.
    pub target_ms: f32,
    /// Current ratio correction: 1.0001 means the reader consumes 100 ppm faster than nominal.
    pub speed: f64,
    /// Whether the reader is waiting for the queue to fill before it starts (or resumes).
    pub refilling: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinkOptions {
    /// Sample rate of what the writer delivers.
    pub in_rate: u32,
    /// Sample rate the reader wants.
    pub out_rate: u32,
    /// Safety margin kept in the queue on top of one writer block and one reader block
    /// (which are measured as the link runs). It covers scheduling jitter.
    pub target_ms: f32,
    /// The target grows by this much after each underrun, up to `max_target_ms`.
    pub grow_ms: f32,
    pub max_target_ms: f32,
    /// Queue length in milliseconds; audio beyond it is discarded.
    pub capacity_ms: f32,
}

impl LinkOptions {
    pub fn new(in_rate: u32, out_rate: u32) -> Self {
        Self { in_rate, out_rate, target_ms: 4.0, grow_ms: 4.0, max_target_ms: 60.0, capacity_ms: 500.0 }
    }
}

/// Create a link. The writer goes to the thread that produces audio, the reader to the one
/// that consumes it.
pub fn link(opts: LinkOptions) -> (LinkWriter, LinkReader) {
    let capacity = ((opts.capacity_ms.max(200.0) * 1e-3) * opts.in_rate as f32) as usize + 1;
    let (producer, consumer) = rtrb::RingBuffer::new(capacity);
    let counters = Arc::new(LinkCounters::default());
    let in_per_ms = opts.in_rate as f64 / 1000.0;
    let reader = LinkReader {
        consumer,
        counters: counters.clone(),
        resampler: Resampler::new(opts.in_rate, opts.out_rate, Quality::Fast),
        scratch: Vec::with_capacity(4096),
        pending: Vec::with_capacity(8192),
        pending_pos: 0,
        opts,
        in_per_ms,
        margin: opts.target_ms as f64 * in_per_ms,
        read_block: 0.0,
        reads: RecentMax::new(),
        fill_avg: 0.0,
        integral: 0.0,
        speed: 1.0,
        refilling: true,
        underrun_ns: 0,
        margin_before_underrun: opts.target_ms as f64 * in_per_ms,
        quiet_samples: 0,
    };
    (LinkWriter { producer, counters, blocks: RecentMax::new() }, reader)
}

/// The producing end of a link.
pub struct LinkWriter {
    producer: rtrb::Producer<f32>,
    counters: Arc<LinkCounters>,
    blocks: RecentMax,
}

impl LinkWriter {
    /// Queue samples. If the queue is full (the reader has stopped or fallen far behind),
    /// what does not fit is discarded; returns the number of samples accepted.
    pub fn write(&mut self, samples: &[f32]) -> usize {
        self.write_at(samples, now_ns())
    }

    /// [`Self::write`] with an explicit time, for simulations.
    pub fn write_at(&mut self, samples: &[f32], now_ns: u64) -> usize {
        let free = self.producer.slots().min(samples.len());
        if free > 0 {
            if let Ok(mut chunk) = self.producer.write_chunk(free) {
                let (a, b) = chunk.as_mut_slices();
                let split = a.len();
                a.copy_from_slice(&samples[..split]);
                b.copy_from_slice(&samples[split..free]);
                chunk.commit_all();
            }
        }
        if free < samples.len() {
            self.counters.dropped_samples.fetch_add((samples.len() - free) as u64, Ordering::Relaxed);
        }
        // Tell the reader when this block arrived and how large blocks are.
        if !samples.is_empty() {
            let block = self.blocks.push(samples.len());
            self.counters.write_block.store(block as u64, Ordering::Relaxed);
            self.counters.last_write_ns.store(now_ns, Ordering::Release);
        }
        free
    }

    /// Whether the reading end has been dropped.
    pub fn is_abandoned(&self) -> bool {
        self.producer.is_abandoned()
    }

    pub fn counters(&self) -> &Arc<LinkCounters> {
        &self.counters
    }
}

/// The consuming end of a link.
pub struct LinkReader {
    consumer: rtrb::Consumer<f32>,
    counters: Arc<LinkCounters>,
    resampler: Resampler,
    scratch: Vec<f32>,
    /// Resampled audio not yet handed out.
    pending: Vec<f32>,
    pending_pos: usize,
    opts: LinkOptions,
    in_per_ms: f64,
    /// Safety margin in input samples.
    margin: f64,
    /// Largest recent read, in input samples.
    read_block: f64,
    reads: RecentMax,
    fill_avg: f64,
    integral: f64,
    speed: f64,
    refilling: bool,
    /// When the queue last ran dry, and the margin before that.
    underrun_ns: u64,
    margin_before_underrun: f64,
    /// Output samples delivered since the last underrun or the last shrink of the margin.
    quiet_samples: u64,
}

impl LinkReader {
    /// An outage longer than this is a pause of the writer (a stream being reopened, a
    /// device that stops), not a scheduling glitch: it says nothing about how large the
    /// cushion should be.
    const PAUSE_NS: u64 = 250_000_000;
    /// After this long without an underrun the cushion shrinks by half a step.
    const SHRINK_AFTER_S: u64 = 120;

    /// Proportional gain: a surplus of 10 ms is worked off at 0.1 % speed, i.e. in 10 s.
    const KP: f64 = 0.1;
    /// Integral gain: absorbs the constant offset between the two clocks.
    const KI: f64 = 0.004;
    /// Largest ratio correction. 0.5 % is a twelfth of a semitone, inaudible while it lasts.
    const MAX_CORRECTION: f64 = 0.005;
    /// Smoothing of the fill measurement per second of audio read.
    const FILL_SMOOTHING_PER_S: f64 = 4.0;

    /// The fill the reader steers towards, in input samples: one block from each side (the
    /// queue swings by that much between a write and a read) plus the margin.
    fn target(&self) -> f64 {
        self.counters.write_block.load(Ordering::Relaxed) as f64 + self.read_block + self.margin
    }

    /// Fill `out` with the next samples at the reader's rate. If the queue runs dry, the
    /// rest of `out` is silence and reading pauses until the queue has refilled. Returns the
    /// number of real (non-padding) samples.
    pub fn read(&mut self, out: &mut [f32]) -> usize {
        self.read_at(out, now_ns())
    }

    /// [`Self::read`] with an explicit time, for simulations.
    pub fn read_at(&mut self, out: &mut [f32], now_ns: u64) -> usize {
        let step = self.resampler.in_rate() / self.resampler.out_rate();
        let read_block = out.len() as f64 * step;
        self.read_block = self.reads.push(out.len()) as f64 * step;
        // After a pause of the writer, go back to the cushion from before it.
        if self.refilling && self.margin > self.margin_before_underrun && now_ns.saturating_sub(self.underrun_ns) > Self::PAUSE_NS {
            self.margin = self.margin_before_underrun;
        }
        // A long time without trouble: the cushion may shrink again, a little at a time.
        self.quiet_samples += out.len() as u64;
        if self.quiet_samples > Self::SHRINK_AFTER_S * self.opts.out_rate as u64 {
            self.quiet_samples = 0;
            let base = self.opts.target_ms as f64 * self.in_per_ms;
            self.margin = (self.margin - 0.5 * self.opts.grow_ms as f64 * self.in_per_ms).max(base);
        }
        let target = self.target();
        let mut available = self.consumer.slots();

        // What is in the queue jumps by a whole block whenever the writer delivers one. To
        // steer smoothly, add what the writer has (presumably) produced since its last
        // delivery: that sum grows and shrinks only with the difference between the clocks.
        let write_block = self.counters.write_block.load(Ordering::Relaxed) as f64;
        let since_write = now_ns.saturating_sub(self.counters.last_write_ns.load(Ordering::Acquire)) as f64 * 1e-9;
        let in_flight = (since_write * self.opts.in_rate as f64).min(write_block);

        if self.refilling {
            // Start (or resume) only once the cushion is in place, so that the first block
            // does not immediately run dry again.
            if (available as f64) < target {
                out.fill(0.0);
                return 0;
            }
            // Start exactly at the target: nothing is playing yet, so skipping the surplus
            // costs nothing and spares the control loop a transient.
            let surplus = (available as f64 + in_flight - target).floor().max(0.0) as usize;
            let surplus = surplus.min(available.saturating_sub(read_block.ceil() as usize + 1));
            if surplus > 0 {
                if let Ok(chunk) = self.consumer.read_chunk(surplus) {
                    chunk.commit_all();
                }
                available -= surplus;
            }
            self.refilling = false;
            self.fill_avg = available as f64 + in_flight;
            self.integral = 0.0;
            self.speed = 1.0;
            self.resampler.set_speed(1.0);
        }

        // Far too much waiting (the reader stalled, or the writer burst): discard the
        // surplus rather than play it back late.
        if available as f64 > target + 100.0 * self.in_per_ms {
            let surplus = (available as f64 - target) as usize;
            if let Ok(chunk) = self.consumer.read_chunk(surplus) {
                chunk.commit_all();
            }
            self.counters.overruns.fetch_add(1, Ordering::Relaxed);
            self.counters.dropped_samples.fetch_add(surplus as u64, Ordering::Relaxed);
            available -= surplus;
            self.fill_avg = target;
            self.integral = 0.0;
        }

        let fill = available as f64 + in_flight;

        let seconds = out.len() as f64 / self.opts.out_rate as f64;
        let a = (Self::FILL_SMOOTHING_PER_S * seconds).min(1.0);
        self.fill_avg += (fill - self.fill_avg) * a;
        let error_s = (self.fill_avg - target) / self.opts.in_rate as f64;
        self.integral = (self.integral + Self::KI * error_s * seconds).clamp(-Self::MAX_CORRECTION, Self::MAX_CORRECTION);
        let correction = (Self::KP * error_s + self.integral).clamp(-Self::MAX_CORRECTION, Self::MAX_CORRECTION);
        self.speed = 1.0 + correction;
        self.resampler.set_speed(self.speed);

        let mut written = 0;
        loop {
            // Hand out what has already been resampled.
            let ready = self.pending.len() - self.pending_pos;
            let take = ready.min(out.len() - written);
            out[written..written + take].copy_from_slice(&self.pending[self.pending_pos..self.pending_pos + take]);
            self.pending_pos += take;
            written += take;
            if self.pending_pos == self.pending.len() {
                self.pending.clear();
                self.pending_pos = 0;
            } else if self.pending_pos >= 4096 {
                self.pending.drain(..self.pending_pos);
                self.pending_pos = 0;
            }
            if written == out.len() {
                return written;
            }
            // Resample some more input.
            let missing = out.len() - written;
            let want_in = ((missing as f64 * step * self.speed).ceil() as usize + 1).max(1);
            let got = want_in.min(self.consumer.slots());
            if got == 0 {
                break;
            }
            self.scratch.clear();
            if let Ok(chunk) = self.consumer.read_chunk(got) {
                let (x, y) = chunk.as_slices();
                self.scratch.extend_from_slice(x);
                self.scratch.extend_from_slice(y);
                chunk.commit_all();
            }
            self.resampler.process(&self.scratch, &mut self.pending);
        }

        // Ran dry.
        out[written..].fill(0.0);
        self.counters.underruns.fetch_add(1, Ordering::Relaxed);
        self.refilling = true;
        self.underrun_ns = now_ns;
        self.quiet_samples = 0;
        self.margin_before_underrun = self.margin;
        let largest = (self.opts.max_target_ms as f64).max(self.opts.target_ms as f64) * self.in_per_ms;
        self.margin = (self.margin + self.opts.grow_ms as f64 * self.in_per_ms).min(largest);
        written
    }

    /// Discard everything waiting and start over (after a device change, for instance).
    pub fn reset(&mut self) {
        let n = self.consumer.slots();
        if let Ok(chunk) = self.consumer.read_chunk(n) {
            chunk.commit_all();
        }
        self.pending.clear();
        self.pending_pos = 0;
        self.resampler.reset();
        self.refilling = true;
        self.integral = 0.0;
        self.speed = 1.0;
    }

    /// Whether the writing end has been dropped.
    pub fn is_abandoned(&self) -> bool {
        self.consumer.is_abandoned()
    }

    /// Delay the link adds on average, in milliseconds (queue plus resampler).
    pub fn latency_ms(&self) -> f32 {
        ((self.target() - self.read_block) / self.in_per_ms + self.resampler.latency_seconds() * 1e3) as f32
    }

    pub fn status(&self) -> LinkStatus {
        LinkStatus {
            underruns: self.counters.underruns.load(Ordering::Relaxed),
            overruns: self.counters.overruns.load(Ordering::Relaxed),
            fill_ms: (self.fill_avg / self.in_per_ms) as f32,
            target_ms: (self.target() / self.in_per_ms) as f32,
            speed: self.speed,
            refilling: self.refilling,
        }
    }

    pub fn counters(&self) -> &Arc<LinkCounters> {
        &self.counters
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Run {
        out: Vec<f32>,
        status: LinkStatus,
        /// Ratio correction at every read during the last ten seconds, in ppm.
        late_ppm: Vec<f64>,
    }

    /// Drive a link with a writer whose clock runs `ppm` parts per million fast, in blocks
    /// of `write_block` (at `in_rate`), against a reader taking `read_block` samples per
    /// block of its own clock. `jitter` (0..1) delays each event by up to that fraction of
    /// its period, as thread scheduling does.
    #[allow(clippy::too_many_arguments)]
    fn simulate(
        in_rate: u32,
        out_rate: u32,
        ppm: f64,
        write_block: usize,
        read_block: usize,
        seconds: f64,
        jitter: f64,
        mut source: impl FnMut(u64) -> f32,
    ) -> Run {
        let (mut w, mut r) = link(LinkOptions::new(in_rate, out_rate));
        let write_period = write_block as f64 / (in_rate as f64 * (1.0 + ppm * 1e-6));
        let read_period = read_block as f64 / out_rate as f64;
        let (mut next_write, mut next_read) = (0.0f64, 0.37 * read_period);
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut rand = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut n = 0u64;
        let mut out = Vec::new();
        let mut late_ppm = Vec::new();
        let mut block = vec![0.0f32; write_block];
        let mut got = vec![0.0f32; read_block];
        while next_read < seconds {
            if next_write <= next_read {
                for v in block.iter_mut() {
                    *v = source(n);
                    n += 1;
                }
                let at = next_write + rand() * jitter * write_period;
                w.write_at(&block, (at * 1e9) as u64);
                next_write += write_period;
            } else {
                let at = next_read + rand() * jitter * read_period;
                r.read_at(&mut got, (at * 1e9) as u64);
                out.extend_from_slice(&got);
                if next_read > seconds - 10.0 {
                    late_ppm.push((r.status().speed - 1.0) * 1e6);
                }
                next_read += read_period;
            }
        }
        Run { out, status: r.status(), late_ppm }
    }

    fn sine(freq: f64, rate: f64) -> impl FnMut(u64) -> f32 {
        move |n| (2.0 * std::f64::consts::PI * freq * n as f64 / rate).sin() as f32 * 0.5
    }

    /// Signal-to-noise ratio of `x` against a sine near `freq`, fitted in 100 ms windows so
    /// that slow, inaudible phase drift is not counted as noise but clicks, gaps and
    /// distortion are.
    fn sine_snr(x: &[f32], freq: f64, rate: f64) -> f64 {
        let window = (rate / 10.0) as usize;
        let (mut sig, mut err) = (0.0f64, 0.0f64);
        for chunk in x.chunks_exact(window) {
            let (mut ss, mut sc, mut cc, mut xs, mut xc) = (0.0f64, 0.0, 0.0, 0.0, 0.0);
            for (i, &v) in chunk.iter().enumerate() {
                let (s, c) = (2.0 * std::f64::consts::PI * freq * i as f64 / rate).sin_cos();
                ss += s * s;
                sc += s * c;
                cc += c * c;
                xs += v as f64 * s;
                xc += v as f64 * c;
            }
            let det = ss * cc - sc * sc;
            let (a, b) = ((xs * cc - xc * sc) / det, (xc * ss - xs * sc) / det);
            for (i, &v) in chunk.iter().enumerate() {
                let (s, c) = (2.0 * std::f64::consts::PI * freq * i as f64 / rate).sin_cos();
                let fit = a * s + b * c;
                sig += fit * fit;
                err += (v as f64 - fit) * (v as f64 - fit);
            }
        }
        10.0 * (sig / err.max(1e-30)).log10()
    }

    fn mean_and_spread(v: &[f64]) -> (f64, f64) {
        let mean = v.iter().sum::<f64>() / v.len() as f64;
        let var = v.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / v.len() as f64;
        (mean, var.sqrt())
    }

    #[test]
    fn matched_clocks_pass_audio_cleanly() {
        let run = simulate(48_000, 48_000, 0.0, 480, 480, 180.0, 0.0, sine(1000.0, 48_000.0));
        assert_eq!(run.status.underruns, 0);
        assert_eq!(run.status.overruns, 0);
        assert!((run.status.fill_ms - run.status.target_ms).abs() < 2.0, "fill {} ms vs target {} ms", run.status.fill_ms, run.status.target_ms);
        let (mean, spread) = mean_and_spread(&run.late_ppm);
        assert!(mean.abs() < 10.0 && spread < 10.0, "ratio wanders: {mean:.1} +/- {spread:.1} ppm");
        let snr = sine_snr(&run.out[run.out.len() - 96_000..], 1000.0, 48_000.0);
        assert!(snr > 60.0, "tone degraded: {snr:.1} dB");
        // While it settles after the start, the ratio stays within a range nobody hears.
        let early = sine_snr(&run.out[48_000..480_000], 1000.0, 48_000.0);
        println!("first ten seconds: {early:.1} dB; settled: {snr:.1} dB");
        assert!(early > 40.0, "start-up transient too strong: {early:.1} dB");
    }

    #[test]
    fn drifting_clocks_are_followed_without_glitches() {
        for ppm in [-300.0, 150.0, 300.0] {
            let run = simulate(48_000, 48_000, ppm, 480, 480, 300.0, 0.0, sine(440.0, 48_000.0));
            assert_eq!(run.status.underruns, 0, "{ppm} ppm: underruns");
            assert_eq!(run.status.overruns, 0, "{ppm} ppm: overruns");
            let (mean, spread) = mean_and_spread(&run.late_ppm);
            assert!((mean - ppm).abs() < 15.0, "{ppm} ppm: settled at {mean:.0} ppm");
            assert!(spread < 15.0, "{ppm} ppm: ratio wanders by {spread:.1} ppm");
            assert!((run.status.fill_ms - run.status.target_ms).abs() < 2.0, "{ppm} ppm: fill {} ms", run.status.fill_ms);
            let snr = sine_snr(&run.out[run.out.len() - 96_000..], 440.0 * (1.0 + ppm * 1e-6), 48_000.0);
            assert!(snr > 60.0, "{ppm} ppm: tone degraded: {snr:.1} dB");
        }
    }

    #[test]
    fn scheduling_jitter_does_not_disturb_the_ratio() {
        // Every write and read arrives up to 30 % of a period late.
        let run = simulate(48_000, 48_000, 200.0, 480, 480, 300.0, 0.3, sine(440.0, 48_000.0));
        assert_eq!(run.status.underruns, 0);
        let (mean, spread) = mean_and_spread(&run.late_ppm);
        assert!((mean - 200.0).abs() < 25.0, "settled at {mean:.0} ppm");
        assert!(spread < 60.0, "ratio wanders by {spread:.1} ppm");
        let snr = sine_snr(&run.out[run.out.len() - 96_000..], 440.0 * (1.0 + 200e-6), 48_000.0);
        assert!(snr > 55.0, "tone degraded: {snr:.1} dB");
    }

    #[test]
    fn converts_sample_rates_and_block_sizes() {
        // A 44.1 kHz device delivering 441-sample blocks to a 48 kHz reader taking 128.
        let run = simulate(44_100, 48_000, 80.0, 441, 128, 120.0, 0.0, sine(1000.0, 44_100.0));
        assert_eq!(run.status.underruns, 0);
        assert_eq!(run.status.overruns, 0);
        let snr = sine_snr(&run.out[run.out.len() - 96_000..], 1000.0 * (1.0 + 80e-6), 48_000.0);
        assert!(snr > 55.0, "tone degraded: {snr:.1} dB");
        // And the other way, with a large writer block.
        let run = simulate(48_000, 44_100, -120.0, 1024, 441, 120.0, 0.0, sine(1000.0, 48_000.0));
        assert_eq!(run.status.underruns, 0);
        let snr = sine_snr(&run.out[run.out.len() - 88_200..], 1000.0 * (1.0 - 120e-6), 44_100.0);
        assert!(snr > 55.0, "tone degraded: {snr:.1} dB");
    }

    #[test]
    fn recovers_from_a_stalled_writer() {
        let (mut w, mut r) = link(LinkOptions::new(48_000, 48_000));
        let block = vec![0.25f32; 480];
        let mut out = vec![0.0f32; 480];
        let mut t = 0u64;
        let mut tick = |w: Option<&mut LinkWriter>, r: &mut LinkReader, out: &mut [f32]| {
            t += 10_000_000;
            if let Some(w) = w {
                w.write_at(&block, t);
            }
            r.read_at(out, t + 3_000_000);
        };
        // Normal operation.
        for _ in 0..200 {
            tick(Some(&mut w), &mut r, &mut out);
        }
        assert_eq!(r.status().underruns, 0);
        assert!(out.iter().all(|&v| (v - 0.25).abs() < 1e-3));
        let target_before = r.status().target_ms;

        // A glitch: the writer misses three blocks. Silence comes out, counted once.
        for _ in 0..3 {
            tick(None, &mut r, &mut out);
        }
        assert!(out.iter().all(|&v| v == 0.0));
        assert_eq!(r.status().underruns, 1);
        assert!(r.status().refilling);
        // It returns: audio resumes after the cushion has been rebuilt, with a larger one.
        for _ in 0..50 {
            tick(Some(&mut w), &mut r, &mut out);
        }
        assert!(!r.status().refilling);
        assert!(out.iter().all(|&v| (v - 0.25).abs() < 1e-3));
        assert_eq!(r.status().underruns, 1);
        let target_after_glitch = r.status().target_ms;
        assert!(target_after_glitch > target_before + 3.0, "{target_before} -> {target_after_glitch}");

        // A pause: the writer stops for a second. That is no reason for a larger cushion.
        for _ in 0..100 {
            tick(None, &mut r, &mut out);
        }
        assert!(out.iter().all(|&v| v == 0.0));
        assert_eq!(r.status().underruns, 2);
        for _ in 0..50 {
            tick(Some(&mut w), &mut r, &mut out);
        }
        assert!(!r.status().refilling);
        assert!(out.iter().all(|&v| (v - 0.25).abs() < 1e-3));
        assert!((r.status().target_ms - target_after_glitch).abs() < 0.5, "{} vs {target_after_glitch}", r.status().target_ms);

        // After minutes without trouble the cushion shrinks back, step by step.
        for _ in 0..(100 * 60 * 9) {
            tick(Some(&mut w), &mut r, &mut out);
        }
        assert_eq!(r.status().underruns, 2);
        assert!((r.status().target_ms - target_before).abs() < 0.5, "{} vs {target_before}", r.status().target_ms);
    }

    #[test]
    fn discards_a_backlog_instead_of_playing_it_late() {
        let (mut w, mut r) = link(LinkOptions::new(48_000, 48_000));
        let block = vec![0.1f32; 480];
        let mut out = vec![0.0f32; 480];
        let mut t = 0u64;
        for _ in 0..10 {
            t += 10_000_000;
            w.write_at(&block, t);
            r.read_at(&mut out, t);
        }
        // The reader stalls for 300 ms while the writer keeps going.
        for _ in 0..30 {
            t += 10_000_000;
            w.write_at(&block, t);
        }
        r.read_at(&mut out, t);
        let status = r.status();
        assert_eq!(status.overruns, 1);
        assert!(status.fill_ms < 40.0, "backlog kept: {} ms", status.fill_ms);
        // A full queue rejects what does not fit and counts it.
        let (mut w, _r) = link(LinkOptions { capacity_ms: 200.0, ..LinkOptions::new(48_000, 48_000) });
        let accepted: usize = (0..40).map(|_| w.write(&block)).sum();
        assert!(accepted < 40 * 480);
        assert_eq!(w.counters().dropped_samples.load(Ordering::Relaxed) as usize, 40 * 480 - accepted);
    }

    #[test]
    fn reports_its_latency() {
        let (mut w, mut r) = link(LinkOptions::new(48_000, 48_000));
        let block = vec![0.0f32; 480];
        let mut out = vec![0.0f32; 480];
        for i in 0..100u64 {
            w.write_at(&block, i * 10_000_000);
            r.read_at(&mut out, i * 10_000_000 + 1_000_000);
        }
        // One writer block (10 ms) plus the 4 ms jitter margin, plus the resampler's few samples.
        let latency = r.latency_ms();
        assert!((13.0..16.0).contains(&latency), "latency {latency} ms");
    }
}
