//! Levels: metering, speech-activity detection, automatic gain and limiting.
//!
//! These stages sit at the end of the pipeline, after the noise suppressor, so they see a
//! clean signal: the activity detector can be a simple level comparison, and the automatic
//! gain cannot pump background noise up during pauses.

/// Amplitude to decibels relative to full scale.
#[inline]
pub fn amplitude_to_db(x: f32) -> f32 {
    20.0 * x.max(1e-10).log10()
}

/// Decibels to a linear amplitude factor.
#[inline]
pub fn db_to_amplitude(db: f32) -> f32 {
    10f32.powf(db / 20.0)
}

/// Level of one frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameLevel {
    /// Highest absolute sample value, dBFS.
    pub peak_db: f32,
    /// Root-mean-square level, dBFS.
    pub rms_db: f32,
}

impl Default for FrameLevel {
    fn default() -> Self {
        Self { peak_db: SILENCE_DB, rms_db: SILENCE_DB }
    }
}

/// Level reported for digital silence.
pub const SILENCE_DB: f32 = -200.0;

/// Measure the peak and RMS level of a frame.
pub fn measure(frame: &[f32]) -> FrameLevel {
    if frame.is_empty() {
        return FrameLevel::default();
    }
    let mut peak = 0.0f32;
    let mut sum = 0.0f32;
    for &x in frame {
        peak = peak.max(x.abs());
        sum += x * x;
    }
    FrameLevel { peak_db: amplitude_to_db(peak), rms_db: amplitude_to_db((sum / frame.len() as f32).sqrt()) }
}

// ---------------------------------------------------------------------------------------
// Speech activity
// ---------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpeechDetectorOptions {
    /// Frames quieter than this never count as speech (dBFS).
    pub min_level_db: f32,
    /// How far above the tracked background level a frame must be (dB).
    pub margin_db: f32,
    /// When the noise suppressor supplies a local signal-to-noise estimate, frames below
    /// this value (dB) are not speech.
    pub min_lsnr_db: f32,
    /// Consecutive frames needed to switch on.
    pub onset_frames: u32,
    /// Frames the decision stays on after the last active frame (bridges short pauses
    /// between words).
    pub hangover_frames: u32,
}

impl Default for SpeechDetectorOptions {
    fn default() -> Self {
        Self { min_level_db: -55.0, margin_db: 12.0, min_lsnr_db: -5.0, onset_frames: 2, hangover_frames: 25 }
    }
}

/// Decides, frame by frame, whether someone is talking.
///
/// It follows the background level with a slow minimum tracker and reports speech when a
/// frame rises clearly above it. Behind the noise suppressor the background is very quiet,
/// which makes this simple rule reliable; on unprocessed audio it still copes with steady
/// noise, but sudden noises will count as speech.
#[derive(Debug, Clone)]
pub struct SpeechDetector {
    opts: SpeechDetectorOptions,
    floor_db: f32,
    run: u32,
    hang: u32,
    active: bool,
}

impl SpeechDetector {
    /// How fast the background estimate may rise (dB per frame): slow, so that speech does
    /// not pull it up.
    const FLOOR_RISE_DB: f32 = 0.02;
    /// The background estimate never drops below this (dBFS).
    const FLOOR_MIN_DB: f32 = -90.0;

    pub fn new(opts: SpeechDetectorOptions) -> Self {
        Self { opts, floor_db: -70.0, run: 0, hang: 0, active: false }
    }

    pub fn reset(&mut self) {
        *self = Self::new(self.opts);
    }

    pub fn is_active(&self) -> bool {
        self.active
    }

    /// Background level currently assumed (dBFS).
    pub fn background_db(&self) -> f32 {
        self.floor_db
    }

    /// Update with the RMS level of a frame and, if available, the noise suppressor's local
    /// signal-to-noise estimate. Returns whether speech is active.
    pub fn update(&mut self, rms_db: f32, lsnr_db: Option<f32>) -> bool {
        let level = rms_db.max(Self::FLOOR_MIN_DB);
        if level < self.floor_db {
            // Follow drops quickly: a quieter frame is certainly background.
            self.floor_db += (level - self.floor_db) * 0.2;
        } else {
            self.floor_db = (self.floor_db + Self::FLOOR_RISE_DB).min(level);
        }
        let loud = rms_db > self.opts.min_level_db && rms_db > self.floor_db + self.opts.margin_db;
        let voiced = lsnr_db.map_or(true, |l| l > self.opts.min_lsnr_db);
        if loud && voiced {
            self.run += 1;
            if self.run >= self.opts.onset_frames {
                self.active = true;
                self.hang = self.opts.hangover_frames;
            }
        } else {
            self.run = 0;
            if self.hang > 0 {
                self.hang -= 1;
            } else {
                self.active = false;
            }
        }
        self.active
    }
}

// ---------------------------------------------------------------------------------------
// Automatic gain
// ---------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AutoGainOptions {
    /// Level speech is brought to (RMS of loud speech frames, dBFS).
    pub target_db: f32,
    /// Largest boost (dB).
    pub max_gain_db: f32,
    /// Largest cut (dB, negative).
    pub min_gain_db: f32,
    /// How fast the gain may rise (dB per second).
    pub rise_db_per_s: f32,
    /// How fast the gain may fall (dB per second).
    pub fall_db_per_s: f32,
}

impl Default for AutoGainOptions {
    fn default() -> Self {
        Self { target_db: -20.0, max_gain_db: 24.0, min_gain_db: -12.0, rise_db_per_s: 3.0, fall_db_per_s: 12.0 }
    }
}

/// Slow automatic gain that evens out how loud a voice is.
///
/// It measures the level of the loud parts of speech (quiet syllable tails are ignored, as
/// in ITU-T P.56's active speech level), and moves the gain gradually towards the value that
/// brings that level to the target. The gain is frozen whenever nobody is talking, so pauses
/// are not pumped up.
#[derive(Debug, Clone)]
pub struct AutoGain {
    opts: AutoGainOptions,
    frame_seconds: f32,
    /// Tracked speech level before gain (dBFS); `None` until speech has been seen.
    level_db: Option<f32>,
    speech_frames: u32,
    gain_db: f32,
    applied: f32,
}

impl AutoGain {
    /// Speech frames more than this far below the tracked level do not lower it.
    const TRACK_RANGE_DB: f32 = 12.0;
    /// During the first frames of speech the gain may move faster, to settle quickly.
    const SETTLE_FRAMES: u32 = 150;
    const SETTLE_SPEEDUP: f32 = 4.0;

    pub fn new(opts: AutoGainOptions, frame_seconds: f32) -> Self {
        Self { opts, frame_seconds, level_db: None, speech_frames: 0, gain_db: 0.0, applied: 1.0 }
    }

    pub fn options(&self) -> AutoGainOptions {
        self.opts
    }

    pub fn set_options(&mut self, opts: AutoGainOptions) {
        self.opts = opts;
    }

    pub fn reset(&mut self) {
        *self = Self::new(self.opts, self.frame_seconds);
    }

    /// Gain currently applied (dB).
    pub fn gain_db(&self) -> f32 {
        self.gain_db
    }

    /// Speech level measured before gain (dBFS), once known.
    pub fn speech_level_db(&self) -> Option<f32> {
        self.level_db
    }

    /// Apply the gain to `frame` in place; `speech` says whether the frame holds speech.
    /// Returns the gain in dB at the end of the frame.
    pub fn process(&mut self, frame: &mut [f32], speech: bool) -> f32 {
        if speech {
            let rms_db = measure(frame).rms_db;
            let level = match self.level_db {
                None => rms_db,
                Some(level) if rms_db > level => level + (rms_db - level) * 0.05,
                Some(level) if rms_db > level - Self::TRACK_RANGE_DB => level + (rms_db - level) * 0.005,
                Some(level) => level,
            };
            self.level_db = Some(level);
            self.speech_frames = self.speech_frames.saturating_add(1);
            let wanted = (self.opts.target_db - level).clamp(self.opts.min_gain_db, self.opts.max_gain_db);
            let speedup = if self.speech_frames < Self::SETTLE_FRAMES { Self::SETTLE_SPEEDUP } else { 1.0 };
            let up = self.opts.rise_db_per_s * self.frame_seconds * speedup;
            let down = self.opts.fall_db_per_s * self.frame_seconds * speedup;
            self.gain_db += (wanted - self.gain_db).clamp(-down, up);
        }
        // Ramp linearly across the frame so that gain steps are inaudible.
        let target = db_to_amplitude(self.gain_db);
        let step = (target - self.applied) / frame.len().max(1) as f32;
        let mut g = self.applied;
        for x in frame.iter_mut() {
            g += step;
            *x *= g;
        }
        self.applied = target;
        self.gain_db
    }
}

// ---------------------------------------------------------------------------------------
// Limiter
// ---------------------------------------------------------------------------------------

/// Peak limiter without added delay: the output never exceeds the ceiling.
///
/// Uses a 1.5 dB soft knee approaching the ceiling so transient peaks are rounded smoothly
/// instead of hard-clamped, then recovers smoothly. Signals more than 1.5 dB below the
/// ceiling pass untouched, bit for bit.
#[derive(Debug, Clone)]
pub struct Limiter {
    ceiling: f32,
    knee_start: f32,
    gain: f32,
    release: f32,
}

impl Limiter {
    pub const DEFAULT_CEILING_DB: f32 = -1.0;
    const KNEE_DB: f32 = 1.5;
    const RELEASE_SECONDS: f32 = 0.08;

    pub fn new(sample_rate: f32, ceiling_db: f32) -> Self {
        let ceiling_db = ceiling_db.min(0.0);
        Self {
            ceiling: db_to_amplitude(ceiling_db),
            knee_start: db_to_amplitude(ceiling_db - Self::KNEE_DB),
            gain: 1.0,
            release: 1.0 - (-1.0 / (Self::RELEASE_SECONDS * sample_rate)).exp(),
        }
    }

    pub fn reset(&mut self) {
        self.gain = 1.0;
    }

    /// Limit `frame` in place. Returns the largest gain reduction applied in the frame, as
    /// a positive number of dB (0 = untouched).
    pub fn process(&mut self, frame: &mut [f32]) -> f32 {
        let mut lowest = 1.0f32;
        let ceiling_db = amplitude_to_db(self.ceiling);
        let knee_start_db = ceiling_db - Self::KNEE_DB;
        for x in frame.iter_mut() {
            let a = x.abs();
            if self.gain >= 1.0 && a <= self.knee_start {
                continue; // fast path: fully transparent
            }
            let needed = if a > self.ceiling {
                self.ceiling / a
            } else if a > self.knee_start {
                // Smooth quadratic soft-knee curve tangent to 0 dB at knee_start and reaching ceiling at ceiling.
                let over = amplitude_to_db(a) - knee_start_db;
                let gr_db = (over * over) / (4.0 * Self::KNEE_DB);
                db_to_amplitude(-gr_db).min(self.ceiling / a)
            } else {
                1.0
            };
            let recovered = self.gain + (1.0 - self.gain) * self.release;
            self.gain = if recovered > 0.999_99 { 1.0 } else { recovered }.min(needed);
            lowest = lowest.min(self.gain);
            *x *= self.gain;
        }
        -amplitude_to_db(lowest)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(freq: f32, amplitude: f32, samples: usize) -> Vec<f32> {
        (0..samples).map(|i| amplitude * (2.0 * std::f32::consts::PI * freq * i as f32 / 48_000.0).sin()).collect()
    }

    #[test]
    fn measures_a_full_scale_sine() {
        let level = measure(&sine(1000.0, 1.0, 4800));
        assert!((level.peak_db - 0.0).abs() < 0.01, "peak {}", level.peak_db);
        assert!((level.rms_db + 3.01).abs() < 0.02, "rms {}", level.rms_db);
        assert_eq!(measure(&[0.0; 480]).rms_db, SILENCE_DB);
    }

    #[test]
    fn limiter_is_transparent_below_the_ceiling_and_never_exceeds_it() {
        let mut limiter = Limiter::new(48_000.0, -1.0);
        let quiet = sine(440.0, 0.5, 4800);
        let mut out = quiet.clone();
        assert_eq!(limiter.process(&mut out), 0.0);
        assert_eq!(out, quiet, "quiet signal was changed");

        let ceiling = db_to_amplitude(-1.0);
        let mut loud = sine(440.0, 2.5, 48_000);
        let reduction = limiter.process(&mut loud);
        let peak = loud.iter().fold(0.0f32, |m, x| m.max(x.abs()));
        assert!(peak <= ceiling * 1.0001, "peak {peak} exceeds the ceiling {ceiling}");
        assert!((reduction - amplitude_to_db(2.5 / ceiling)).abs() < 0.1, "reduction {reduction} dB");
        // A steady over-level tone settles to a nearly constant gain, i.e. little distortion:
        // the output's peak-to-RMS ratio stays close to a sine's 3 dB.
        let tail = measure(&loud[24_000..]);
        assert!((tail.peak_db - tail.rms_db - 3.01).abs() < 0.3, "crest factor {}", tail.peak_db - tail.rms_db);

        // And it recovers afterwards.
        let mut after = sine(440.0, 0.5, 48_000);
        limiter.process(&mut after);
        let end = measure(&after[43_200..]);
        assert!((end.peak_db - amplitude_to_db(0.5)).abs() < 0.05, "did not recover: {}", end.peak_db);
    }

    #[test]
    fn auto_gain_reaches_the_target_and_holds_in_pauses() {
        let mut agc = AutoGain::new(AutoGainOptions::default(), 0.01);
        let quiet_speech = sine(300.0, db_to_amplitude(-40.0 + 3.01), 480); // RMS -40 dBFS
        let mut last = Vec::new();
        for _ in 0..1500 {
            let mut frame = quiet_speech.clone();
            agc.process(&mut frame, true);
            last = frame;
        }
        let level = measure(&last).rms_db;
        assert!((level - AutoGainOptions::default().target_db).abs() < 0.5, "settled at {level} dBFS");
        let gain = agc.gain_db();
        // Silence between sentences must not change the gain.
        for _ in 0..1000 {
            let mut frame = vec![1e-4f32; 480];
            agc.process(&mut frame, false);
        }
        assert_eq!(agc.gain_db(), gain);
        // A much louder talker is turned down, within the configured range.
        let loud_speech = sine(300.0, db_to_amplitude(-3.0), 480);
        for _ in 0..1500 {
            let mut frame = loud_speech.clone();
            agc.process(&mut frame, true);
        }
        assert!(agc.gain_db() <= AutoGainOptions::default().min_gain_db + 0.01, "gain {}", agc.gain_db());
    }

    #[test]
    fn auto_gain_changes_are_smooth() {
        let mut agc = AutoGain::new(AutoGainOptions::default(), 0.01);
        let mut prev = 0.0f32;
        let mut biggest_jump = 0.0f32;
        for n in 0..300 {
            // A constant (DC) input exposes every gain step as a jump between samples.
            let mut frame = vec![0.01f32; 480];
            agc.process(&mut frame, true);
            for &x in &frame {
                if n > 0 {
                    biggest_jump = biggest_jump.max((x - prev).abs() / 0.01);
                }
                prev = x;
            }
        }
        assert!(biggest_jump < 1e-3, "gain jumped by a factor of {biggest_jump} between samples");
    }

    #[test]
    fn speech_detector_follows_bursts_with_hangover() {
        let mut vad = SpeechDetector::new(SpeechDetectorOptions::default());
        let mut decisions = Vec::new();
        for n in 0..600 {
            // 2 s background at -75 dBFS, 2 s speech at -30 dBFS, 2 s background.
            let level = if (200..400).contains(&n) { -30.0 } else { -75.0 };
            decisions.push(vad.update(level, None));
        }
        assert!(decisions[..200].iter().all(|&d| !d), "false alarm on background");
        assert!(decisions[202..400].iter().all(|&d| d), "missed speech");
        let hang = SpeechDetectorOptions::default().hangover_frames as usize;
        assert!(decisions[400 + hang + 1..].iter().all(|&d| !d), "did not switch off after the hangover");
        assert!(decisions[400..400 + hang].iter().all(|&d| d), "hangover too short");
        // The suppressor's signal-to-noise estimate can veto a loud non-speech frame.
        let mut vad = SpeechDetector::new(SpeechDetectorOptions::default());
        for _ in 0..50 {
            assert!(!vad.update(-30.0, Some(-15.0)));
        }
    }

    #[test]
    fn speech_detector_adapts_to_a_raised_noise_floor() {
        let mut vad = SpeechDetector::new(SpeechDetectorOptions::default());
        // A steady noise at -45 dBFS starts; after a while it must be treated as background.
        let mut active_late = 0;
        for n in 0..3000 {
            let a = vad.update(-45.0, None);
            if n > 2500 && a {
                active_late += 1;
            }
        }
        assert_eq!(active_late, 0, "steady noise still counted as speech after 25 s");
        assert!(vad.update(-25.0, None) || vad.update(-25.0, None), "speech over the noise was missed");
    }
}
