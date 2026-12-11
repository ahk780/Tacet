//! Voice Focus: background-voice cancellation.
//!
//! Ordinary noise suppression keeps *all* speech, so a colleague talking at the next desk or
//! a television in the room passes straight through. Voice Focus keeps only the dominant
//! (closest) talker. It combines two things:
//!
//! **A neural side-chain.** Hush is a 16 kHz DeepFilterNet3-format network trained with
//! competing talkers as interference. Rather than resampling the microphone signal to
//! 16 kHz, running the network and resampling back (which costs latency and discards
//! everything above 8 kHz), Tacet runs it *inside the 48 kHz transform*: the 48 kHz
//! transform (960-point, hop 480) and the network's native one (320-point, hop 160) share
//! the same window shape, the same 10 ms hop and the same 50 Hz bin spacing, so the lowest
//! 161 bins of the 48 kHz spectrum *are* the 16 kHz spectrum of the same frame. The
//! network's output becomes a per-bin gain on top of the 48 kHz noise suppressor's output;
//! above 8 kHz the gain follows how much of the upper speech band (4-8 kHz) survived.
//!
//! **Main-talker protection.** On its own the network sometimes mistakes the main talker
//! for a background voice and turns them down by several dB. Tacet therefore tracks the
//! level at which the main talker normally speaks; frames close to that level are passed
//! unchanged, and the network is only allowed to remove speech that is clearly quieter
//! (the situation it was trained for: a neighbour 12 dB or more below the main talker).
//!
//! The side-chain has no look-ahead and runs on the frame the host is about to emit, so
//! Voice Focus adds no delay.

use anyhow::{bail, Result};
use num_complex::Complex32;

use super::dfn::{voice_focus_model, DfConfig, DfCore, DfModel, DfOptions, FrameMode};

/// Spectral power (sum over the side-chain bins) below which a frame is digital silence.
const SILENCE_ENERGY: f32 = 2.5e-11;
const SILENT_FRAMES_BEFORE_SLEEP: usize = 50;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VoiceFocusOptions {
    /// 0 = off, 1 = full background-voice removal.
    pub strength: f32,
    /// Lower limit of the applied gain in dB (negative).
    pub floor_db: f32,
    /// Keep the main talker untouched (see the module documentation). Turning this off
    /// exposes the raw behaviour of the network.
    pub protect_main_talker: bool,
    /// Speech this far (dB) below the main talker's usual level is fully handed to the
    /// network; speech `protect_range_db` closer than that is fully protected.
    pub protect_below_db: f32,
    pub protect_range_db: f32,
    /// How long protection is held after a protected frame, in milliseconds. Covers the
    /// quiet consonants and word endings that follow a loud vowel.
    pub hangover_ms: f32,
    /// How quickly protection is withdrawn after the hold, in milliseconds.
    pub release_ms: f32,
}

impl Default for VoiceFocusOptions {
    fn default() -> Self {
        Self {
            strength: 1.0,
            floor_db: -60.0,
            protect_main_talker: true,
            protect_below_db: 16.0,
            protect_range_db: 8.0,
            hangover_ms: 100.0,
            release_ms: 60.0,
        }
    }
}

/// Tracks the level at which the main talker usually speaks (roughly the 90th percentile
/// of their louder frames), in dB.
///
/// * Louder frames pull the estimate up, but slowly, so a cough or a door slam cannot
///   drag it far. Only during the first half second of speech does it rise quickly.
/// * Frames within 10 dB below pull it down gently; the two balance at an upper
///   percentile of the main talker's own level distribution.
/// * Quieter speech that the network nevertheless regards as the main talker lowers it at
///   a moderate pace (the user leaned back or lowered their voice).
/// * Anything else (pauses, a distant voice) barely moves it, so a neighbour who keeps
///   talking while the user listens does not become the "main talker" for a long time.
#[derive(Debug, Clone)]
struct TalkerLevel {
    level_db: f32,
    warmup_left: usize,
}

impl TalkerLevel {
    const RISE_DB: f32 = 0.2; // per 10 ms frame while louder: 20 dB/s
    const WARMUP_RISE_DB: f32 = 3.0;
    const WARMUP_FRAMES: usize = 50;
    const SETTLE_DB: f32 = 0.02; // per frame while within the main talker's range
    const FOLLOW_DB: f32 = 0.03; // per frame for quieter speech the network keeps: 3 dB/s
    const DRIFT_DB: f32 = 0.0005; // per frame otherwise: 3 dB/min
    const RANGE_DB: f32 = 10.0;
    /// Speech more than this far below the estimate is not attributed to the main talker.
    const FOLLOW_RANGE_DB: f32 = 30.0;
    /// Frames quieter than this are not speech at all and never move the estimate.
    const ACTIVITY_FLOOR_DB: f32 = -70.0;

    fn new() -> Self {
        Self { level_db: Self::ACTIVITY_FLOOR_DB, warmup_left: Self::WARMUP_FRAMES }
    }

    /// `network_keeps`: the background-voice network left this frame essentially intact.
    fn update(&mut self, frame_db: f32, network_keeps: bool) -> f32 {
        if frame_db < Self::ACTIVITY_FLOOR_DB {
            return self.level_db;
        }
        if frame_db > self.level_db {
            let step = if self.warmup_left > 0 { Self::WARMUP_RISE_DB } else { Self::RISE_DB };
            self.level_db += (frame_db - self.level_db).min(step);
        } else if frame_db > self.level_db - Self::RANGE_DB {
            self.level_db -= Self::SETTLE_DB;
        } else if network_keeps && frame_db > self.level_db - Self::FOLLOW_RANGE_DB {
            self.level_db -= Self::FOLLOW_DB;
        } else {
            self.level_db -= Self::DRIFT_DB;
        }
        self.warmup_left = self.warmup_left.saturating_sub(1);
        self.level_db
    }
}

pub struct VoiceFocus {
    core: DfCore,
    opts: VoiceFocusOptions,
    /// Number of host bins covered by the side-chain.
    bins: usize,
    /// First bin of the anti-aliasing taper (the network never saw energy right below its
    /// Nyquist frequency, because its training data was band-limited by a resampler).
    taper_start: usize,
    /// Bins used to measure the speech level of a frame (about 100 Hz to 8 kHz).
    level_band: (usize, usize),
    /// Band used to extrapolate the gain above the side-chain's range.
    hf_probe: (usize, usize),
    input: Vec<Complex32>,
    output: Vec<Complex32>,
    gains: Vec<f32>,
    talker: TalkerLevel,
    protection: f32,
    hold_frames: usize,
    hf_gain: f32,
    silent_frames: usize,
    frame_seconds: f32,
}

impl VoiceFocus {
    /// Create a Voice Focus stage for a host transform described by `host`.
    pub fn new(host: &DfConfig, opts: VoiceFocusOptions) -> Result<Self> {
        Self::with_model(voice_focus_model(), host, opts)
    }

    pub fn with_model(model: DfModel<'_>, host: &DfConfig, opts: VoiceFocusOptions) -> Result<Self> {
        let core = DfCore::with_model(model, DfOptions::default())?;
        let cfg = core.config().clone();
        // The side-chain must share the host's frame rate and bin spacing.
        if host.sr * cfg.fft_size != cfg.sr * host.fft_size || host.sr * cfg.hop_size != cfg.sr * host.hop_size {
            bail!(
                "voice-focus model ({} Hz, fft {}, hop {}) does not line up with the host transform ({} Hz, fft {}, hop {})",
                cfg.sr, cfg.fft_size, cfg.hop_size, host.sr, host.fft_size, host.hop_size
            );
        }
        if cfg.lookahead() != 0 {
            bail!("voice-focus model must not use look-ahead");
        }
        let bins = cfg.n_freqs();
        if bins > host.n_freqs() {
            bail!("voice-focus model covers more bandwidth than the host transform");
        }
        let hz_per_bin = cfg.sr as f32 / cfg.fft_size as f32;
        let bin = |hz: f32| ((hz / hz_per_bin).round() as usize).min(bins - 1);
        let nyquist = cfg.sr as f32 / 2.0;
        Ok(Self {
            core,
            opts,
            bins,
            taper_start: bin(nyquist * 0.95),
            level_band: (bin(100.0).max(1), bin(nyquist * 0.95)),
            hf_probe: (bin(nyquist * 0.5), bin(nyquist * 0.94)),
            input: vec![Complex32::default(); bins],
            output: vec![Complex32::default(); bins],
            gains: vec![1.0; bins],
            talker: TalkerLevel::new(),
            protection: 0.0,
            hold_frames: 0,
            hf_gain: 1.0,
            silent_frames: 0,
            frame_seconds: cfg.hop_size as f32 / cfg.sr as f32,
        })
    }

    pub fn options(&self) -> VoiceFocusOptions {
        self.opts
    }

    pub fn set_options(&mut self, opts: VoiceFocusOptions) {
        self.opts = opts;
    }

    /// The tracked speaking level of the main talker in dB (for diagnostics).
    pub fn main_talker_level_db(&self) -> f32 {
        self.talker.level_db
    }

    /// Process one frame. `noisy` is the host's input spectrum of the frame being emitted
    /// and `enhanced` the host's output for it, which is modified in place.
    pub fn process(&mut self, noisy: &[Complex32], enhanced: &mut [Complex32]) -> Result<()> {
        let bins = self.bins;
        if noisy.len() < bins || enhanced.len() != noisy.len() {
            bail!("voice focus: unexpected spectrum size {} / {}", noisy.len(), enhanced.len());
        }
        self.input.copy_from_slice(&noisy[..bins]);
        let taper_len = (bins - self.taper_start) as f32;
        for (i, x) in self.input[self.taper_start..].iter_mut().enumerate() {
            let t = (i as f32 + 1.0) / taper_len;
            *x *= 0.5 * (1.0 + (std::f32::consts::PI * t).cos());
        }
        let energy: f32 = self.input.iter().map(|x| x.norm_sqr()).sum();
        let silent = energy < SILENCE_ENERGY;
        self.silent_frames = if silent { self.silent_frames + 1 } else { 0 };
        let mode = if self.silent_frames > SILENT_FRAMES_BEFORE_SLEEP {
            FrameMode::Asleep
        } else if silent {
            FrameMode::Silent
        } else {
            FrameMode::Normal
        };
        // The network always runs so its state follows the signal even while the effect
        // is switched off; turning it on then takes effect immediately.
        self.core.process_spectrum(&self.input, mode, &mut self.output)?;

        let o = self.opts;
        let floor = 10f32.powf(o.floor_db.min(0.0) / 20.0);
        let top = self.taper_start;
        let (l0, l1) = self.level_band;

        // Raw gains of the network relative to the noise suppressor's output, the speech
        // level of the frame, and the energy-weighted average gain. In a frame dominated
        // by the main talker that average is the gain the network gave *them*.
        let mut num = 0.0f32;
        let mut den = 0.0f32;
        for k in 0..top {
            let e_mag = enhanced[k].norm();
            let h_mag = self.output[k].norm();
            let g = if e_mag > 1e-12 { (h_mag / e_mag).clamp(floor, 1.0) } else { 1.0 };
            self.gains[k] = g;
            if k >= l0 && k < l1 {
                num += (e_mag * g).powi(2);
                den += e_mag * e_mag;
            }
        }
        let frame_gain = if den > 1e-14 { (num / den).sqrt().clamp(floor, 1.0) } else { 1.0 };
        let frame_db = 10.0 * (den + 1e-12).log10();
        let main_db = self.talker.update(frame_db, frame_gain > 0.7);

        // How close is this frame to the main talker's usual level?
        let target = if o.protect_main_talker {
            let x = (frame_db - (main_db - o.protect_below_db)) / o.protect_range_db.max(0.1);
            let x = x.clamp(0.0, 1.0);
            x * x * (3.0 - 2.0 * x)
        } else {
            0.0
        };
        // Instant attack, short hold, then a quick linear release.
        if target >= self.protection {
            self.protection = target;
            self.hold_frames = (o.hangover_ms / (self.frame_seconds * 1000.0)).round() as usize;
        } else if self.hold_frames > 0 {
            self.hold_frames -= 1;
        } else {
            let step = self.frame_seconds * 1000.0 / o.release_ms.max(1.0);
            self.protection = (self.protection - step).max(target);
        }
        let protection = self.protection;

        let strength = o.strength.clamp(0.0, 1.0);
        if strength <= 0.0 {
            self.hf_gain += (1.0 - self.hf_gain) * 0.5;
            return Ok(());
        }
        log::trace!("vf frame_db={frame_db:.2} main_db={main_db:.2} protection={protection:.3} frame_gain={frame_gain:.4}");
        let (p0, p1) = self.hf_probe;
        let mut kept = 0.0f32;
        let mut total = 0.0f32;
        for k in 0..top {
            // A protected frame is left alone; in between, protection sets the lowest gain.
            let g = self.gains[k].max(protection);
            // Interpolate in the log domain so partial strength means "fewer dB".
            let g = if strength < 1.0 { g.powf(strength) } else { g };
            let e = enhanced[k];
            if k >= p0 && k < p1 {
                let m = e.norm_sqr();
                kept += m * g * g;
                total += m;
            }
            enhanced[k] = e * g;
        }
        // Everything above the side-chain's reliable range follows the fraction of the
        // upper speech band that survived in this frame.
        let ratio = if total > 1e-14 { (kept / total).sqrt().clamp(floor, 1.0) } else { self.hf_gain };
        // Open instantly (speech onsets are bright), close a little more slowly.
        self.hf_gain = if ratio > self.hf_gain { ratio } else { self.hf_gain + (ratio - self.hf_gain) * 0.6 };
        let g = self.hf_gain;
        for e in &mut enhanced[top..] {
            *e *= g;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn talker_level_settles_near_the_loud_frames() {
        let mut t = TalkerLevel::new();
        // The estimate reaches a talker's level within the first half second.
        let mut level = 0.0;
        for i in 0..50 {
            level = t.update(if i % 3 == 0 { -38.0 } else { -20.0 }, true);
        }
        assert!(level > -23.0, "slow start: {level}");
        // A talker alternating loud vowels (-20 dB) and quiet consonants (-38 dB).
        for i in 0..3000 {
            level = t.update(if i % 3 == 0 { -38.0 } else { -20.0 }, true);
        }
        assert!((-24.0..=-19.0).contains(&level), "level = {level}");
        // A neighbour 15 dB quieter, recognised as such, barely moves it in a minute.
        for _ in 0..6000 {
            level = t.update(-35.0, false);
        }
        assert!(level > -24.5, "level drifted to {level}");
        // A short loud bang moves it by at most a couple of dB.
        let before = level;
        for _ in 0..10 {
            level = t.update(0.0, false);
        }
        assert!(level - before <= 2.01, "bang moved the level by {}", level - before);
        // The talker leans back (15 dB quieter): the estimate follows within ten seconds.
        for i in 0..1000 {
            level = t.update(if i % 3 == 0 { -53.0 } else { -35.0 }, true);
        }
        assert!(level < -30.0, "did not follow the quieter talker: {level}");
    }

    #[test]
    fn geometry_matches_the_default_host() {
        let host = DfConfig::parse(crate::ns::dfn::default_model().config).unwrap();
        let vf = VoiceFocus::new(&host, VoiceFocusOptions::default()).unwrap();
        assert_eq!(vf.bins, 161);
        assert_eq!(vf.taper_start, 152);
        assert_eq!(vf.level_band, (2, 152));
    }
}
