//! Room-echo removal (de-reverberation).
//!
//! In a reverberant room every sound is followed by a tail of reflections that smears
//! speech and makes a voice sound distant. Reflections are *copies* of what was said a
//! moment ago, so within one frequency bin the reverberant part of a frame can be predicted
//! from earlier frames with a linear filter, whereas new speech cannot (its phase is
//! unrelated to that of the frames before). Subtracting the predictable part therefore
//! removes reverberation and leaves the direct sound alone.
//!
//! This is the weighted-prediction-error (WPE) method of Nakatani et al., in its online
//! form (Yoshioka et al.; Caroselli et al., "Adaptive Multichannel Dereverberation for
//! Automatic Speech Recognition", 2017): one small recursive-least-squares filter per
//! frequency bin, weighted by the short-time power of the signal so that loud frames do
//! not dominate the fit. A prediction delay keeps the filter from touching the direct sound
//! and the earliest reflections, which belong to the natural timbre of a voice.
//!
//! Dry speech has nothing predictable in it, so the filters stay near zero and the stage is
//! transparent; no estimate of the room's reverberation time is needed.

use num_complex::{Complex32, Complex64};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DereverbOptions {
    /// 0 = off, 1 = subtract the full predicted reverberation.
    pub strength: f32,
    /// Frames between the current frame and the newest frame used for prediction. With a
    /// 10 ms hop, 3 protects the direct sound and the first 30 ms of reflections.
    pub delay: usize,
    /// Number of past frames used for prediction (filter length).
    pub taps: usize,
    /// Forgetting factor of the recursive estimate per frame (0.999 = about ten seconds).
    pub forgetting: f32,
    /// Bins at and above this frequency are left untouched.
    pub max_freq_hz: f32,
}

impl Default for DereverbOptions {
    fn default() -> Self {
        Self { strength: 1.0, delay: 4, taps: 10, forgetting: 0.996, max_freq_hz: 8_000.0 }
    }
}

/// Online WPE for a single channel.
pub struct Dereverb {
    opts: DereverbOptions,
    bins: usize,
    active_bins: usize,
    /// Ring buffer of past input frames, newest last: `(delay + taps)` frames of `bins`.
    history: Vec<Complex64>,
    history_len: usize,
    history_pos: usize,
    /// Inverse correlation matrix per bin (`taps * taps`), row-major.
    inv_corr: Vec<Complex64>,
    /// Prediction filter per bin (`taps`).
    filter: Vec<Complex64>,
    /// Smoothed power of the signal per bin, for weighting.
    power: Vec<f64>,
    /// Smoothed direct-signal (prediction error) power per bin, for unbiased WPE weighting.
    err_power: Vec<f64>,
    /// Per-bin frequency taper (1.0 up to 4 kHz, smooth cosine roll-off to 0 at `max_freq_hz`).
    bin_weight: Vec<f64>,
    // Scratch.
    y: Vec<Complex64>,
    k: Vec<Complex64>,
    py: Vec<Complex64>,
    frames_seen: usize,
}

impl Dereverb {
    /// `bins` is the size of the spectra and `hz_per_bin` their spacing.
    pub fn new(bins: usize, hz_per_bin: f32, opts: DereverbOptions) -> Self {
        let taps = opts.taps.max(1);
        let history_len = opts.delay + taps;
        let active_bins = ((opts.max_freq_hz / hz_per_bin).round() as usize).min(bins);
        let taper_start = ((4_000.0 / hz_per_bin).round() as usize).min(active_bins);
        let bin_weight: Vec<f64> = (0..active_bins)
            .map(|b| {
                if b <= taper_start || active_bins <= taper_start {
                    1.0
                } else {
                    let frac = (b - taper_start) as f64 / (active_bins - taper_start) as f64;
                    0.5 * (1.0 + (std::f64::consts::PI * frac).cos())
                }
            })
            .collect();
        let mut this = Self {
            opts: DereverbOptions { taps, ..opts },
            bins,
            active_bins,
            history: vec![Complex64::default(); history_len * bins],
            history_len,
            history_pos: 0,
            inv_corr: vec![Complex64::default(); active_bins * taps * taps],
            filter: vec![Complex64::default(); active_bins * taps],
            power: vec![0.0; active_bins],
            err_power: vec![0.0; active_bins],
            bin_weight,
            y: vec![Complex64::default(); taps],
            k: vec![Complex64::default(); taps],
            py: vec![Complex64::default(); taps],
            frames_seen: 0,
        };
        this.reset();
        this
    }

    pub fn options(&self) -> DereverbOptions {
        self.opts
    }

    /// Change the strength (other parameters are fixed at construction).
    pub fn set_strength(&mut self, strength: f32) {
        self.opts.strength = strength.clamp(0.0, 1.0);
    }

    pub fn reset(&mut self) {
        let taps = self.opts.taps;
        self.history.fill(Complex64::default());
        self.filter.fill(Complex64::default());
        self.inv_corr.fill(Complex64::default());
        // Start from a regularised identity prior so dry speech vowels are not overfit
        // while reverberant tails still converge within the first second.
        for b in 0..self.active_bins {
            for i in 0..taps {
                self.inv_corr[b * taps * taps + i * taps + i] = Complex64::new(500.0, 0.0);
            }
        }
        self.power.fill(0.0);
        self.err_power.fill(0.0);
        self.history_pos = 0;
        self.frames_seen = 0;
    }

    fn process(&mut self, spec: &mut [Complex32]) {
        debug_assert_eq!(spec.len(), self.bins);
        let taps = self.opts.taps;
        let delay = self.opts.delay;
        let bins = self.bins;
        let hl = self.history_len;
        // Warm-start adaptive forgetting: converge 3x faster in the first 1.5 s of a room,
        // then smoothly settle to the configured forgetting factor.
        let target_alpha = self.opts.forgetting.clamp(0.9, 0.99999) as f64;
        let warmup_t = (self.frames_seen as f64 / 150.0).min(1.0);
        let alpha = 0.985_f64.min(target_alpha) * (1.0 - warmup_t) + target_alpha * warmup_t;
        let strength = self.opts.strength.clamp(0.0, 1.0) as f64;
        // Frames older than this many hops are available once the history has filled.
        let warm = self.frames_seen >= hl;

        for b in 0..self.active_bins {
            let x = Complex64::new(spec[b].re as f64, spec[b].im as f64);
            // Short-time power of the observed signal, used as a safe floor for weighting.
            let p = x.norm_sqr();
            self.power[b] = 0.5 * self.power[b] + 0.5 * p;
            if !warm {
                self.err_power[b] = self.power[b];
                continue;
            }
            // Regressor: frames t-delay, t-delay-1, ..., t-delay-taps+1.
            for (i, y) in self.y.iter_mut().enumerate() {
                let age = delay + i; // hops back from the current frame
                let idx = (self.history_pos + hl - age) % hl;
                *y = self.history[idx * bins + b];
            }
            let energy: f64 = self.y.iter().map(|v| v.norm_sqr()).sum();
            if energy < 1e-18 {
                continue; // nothing to predict from (silence)
            }
            let g = &mut self.filter[b * taps..(b + 1) * taps];
            let pm = &mut self.inv_corr[b * taps * taps..(b + 1) * taps * taps];
            // Prediction with the current filter: late = g^H y.
            let late: Complex64 = g.iter().zip(self.y.iter()).map(|(gi, yi)| gi.conj() * yi).sum();
            let err = x - late;

            // True online WPE weighting: weight by estimated direct-signal power |err|^2
            // floored at 10 % of observed power so noise/zeros never destabilise the RLS gain.
            self.err_power[b] = 0.5 * self.err_power[b] + 0.5 * err.norm_sqr();
            let weight = self.err_power[b].max(0.1 * self.power[b]).max(1e-12);
            // py = P y
            for i in 0..taps {
                let row = &pm[i * taps..(i + 1) * taps];
                self.py[i] = row.iter().zip(self.y.iter()).map(|(a, yv)| a * yv).sum();
            }
            let denom = alpha * weight + self.y.iter().zip(self.py.iter()).map(|(yv, pv)| (yv.conj() * pv).re).sum::<f64>();
            if denom > 1e-30 && denom.is_finite() {
                let inv = 1.0 / denom;
                for i in 0..taps {
                    self.k[i] = self.py[i] * inv;
                }
                // P <- (P - k (P y)^H) / alpha   (P is Hermitian, so y^H P = (P y)^H)
                let inv_alpha = 1.0 / alpha;
                for i in 0..taps {
                    let ki = self.k[i];
                    for j in 0..taps {
                        let v = pm[i * taps + j] - ki * self.py[j].conj();
                        pm[i * taps + j] = v * inv_alpha;
                    }
                }
                // g <- g + k * conj(err)
                let e_conj = err.conj();
                for i in 0..taps {
                    g[i] += self.k[i] * e_conj;
                }
            }
            let out = x - late * (strength * self.bin_weight[b]);
            // Never amplify: the prediction should only ever remove energy.
            let out = if out.norm_sqr() > p { x } else { out };
            spec[b] = Complex32::new(out.re as f32, out.im as f32);
        }

        self.frames_seen += 1;
    }

    /// De-reverberate one frame in place. The prediction always works from the observed
    /// (unprocessed) past frames, which are recorded here before `spec` is modified.
    pub fn process_frame(&mut self, spec: &mut [Complex32]) {
        let bins = self.bins;
        let hl = self.history_len;
        // Advance the ring and store the observed frame at the new position, then predict
        // from frames at least `delay` hops old (delay >= 1 never reads the new slot).
        self.history_pos = (self.history_pos + 1) % hl;
        let base = self.history_pos * bins;
        for (h, s) in self.history[base..base + bins].iter_mut().zip(spec.iter()) {
            *h = Complex64::new(s.re as f64, s.im as f64);
        }
        if self.opts.strength > 0.0 && self.opts.delay >= 1 {
            self.process(spec);
        } else {
            self.frames_seen += 1;
        }
        // Keep the recursion healthy: re-symmetrise occasionally and recover from blow-ups.
        if self.frames_seen % 256 == 0 {
            self.stabilise();
        }
    }

    fn stabilise(&mut self) {
        let taps = self.opts.taps;
        for b in 0..self.active_bins {
            let pm = &mut self.inv_corr[b * taps * taps..(b + 1) * taps * taps];
            let mut bad = false;
            for i in 0..taps {
                for j in i..taps {
                    let a = pm[i * taps + j];
                    let c = pm[j * taps + i].conj();
                    let m = (a + c) * 0.5;
                    if !m.re.is_finite() || !m.im.is_finite() || m.norm() > 1e14 {
                        bad = true;
                    }
                    pm[i * taps + j] = m;
                    pm[j * taps + i] = m.conj();
                }
                // The diagonal of a Hermitian matrix is real.
                pm[i * taps + i].im = 0.0;
            }
            let g = &mut self.filter[b * taps..(b + 1) * taps];
            if bad || g.iter().any(|v| !v.re.is_finite() || !v.im.is_finite() || v.norm() > 1e3) {
                pm.fill(Complex64::default());
                for i in 0..taps {
                    pm[i * taps + i] = Complex64::new(500.0, 0.0);
                }
                g.fill(Complex64::default());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u32);
    impl Rng {
        fn next(&mut self) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 17;
            self.0 ^= self.0 << 5;
            self.0 as f32 / u32::MAX as f32 * 2.0 - 1.0
        }
        fn complex(&mut self) -> Complex32 {
            Complex32::new(self.next(), self.next())
        }
    }

    /// A synthetic "speech" spectrogram: independent complex noise per frame with a
    /// syllable-like on/off envelope, i.e. unpredictable from frame to frame.
    fn dry_frames(n: usize, bins: usize, seed: u32) -> Vec<Vec<Complex32>> {
        let mut rng = Rng(seed);
        (0..n)
            .map(|t| {
                let on = (t / 12) % 2 == 0;
                (0..bins).map(|_| rng.complex() * if on { 1.0 } else { 0.02 }).collect()
            })
            .collect()
    }

    /// Add an exponentially decaying tail of earlier frames (reverberation in the STFT
    /// domain). The tail is kept weak enough to be minimum phase, the case in which a
    /// single-channel linear predictor can cancel it exactly, so the test checks the
    /// implementation rather than the limits of the method.
    fn reverberate(dry: &[Vec<Complex32>], decay: f32, len: usize, seed: u32) -> Vec<Vec<Complex32>> {
        let bins = dry[0].len();
        let mut rng = Rng(seed);
        let coeffs: Vec<Vec<Complex32>> =
            (1..=len).map(|d| (0..bins).map(|_| rng.complex() * decay.powi(d as i32) * 0.28).collect()).collect();
        (0..dry.len())
            .map(|t| {
                let mut f = dry[t].clone();
                for (d, c) in coeffs.iter().enumerate() {
                    if t > d {
                        for (o, (x, h)) in f.iter_mut().zip(dry[t - d - 1].iter().zip(c)) {
                            *o += x * h;
                        }
                    }
                }
                f
            })
            .collect()
    }

    fn error_db(reference: &[Vec<Complex32>], test: &[Vec<Complex32>], from: usize) -> f32 {
        let mut err = 0.0f32;
        let mut sig = 0.0f32;
        for (r, t) in reference.iter().zip(test).skip(from) {
            for (a, b) in r.iter().zip(t) {
                err += (a - b).norm_sqr();
                sig += a.norm_sqr();
            }
        }
        10.0 * (err / sig).log10()
    }

    /// Energy in the pauses (where only the tail is audible) relative to the energy while
    /// the source is active, in dB.
    fn tail_db(frames: &[Vec<Complex32>], from: usize) -> f32 {
        let (mut on, mut off) = (0.0f32, 0.0f32);
        for (t, f) in frames.iter().enumerate().skip(from) {
            let e: f32 = f.iter().map(|v| v.norm_sqr()).sum();
            if (t / 12) % 2 == 0 {
                on += e;
            } else {
                off += e;
            }
        }
        10.0 * (off / on).log10()
    }

    #[test]
    fn removes_a_synthetic_reverberant_tail() {
        let bins = 24;
        let dry = dry_frames(3000, bins, 3);
        let wet = reverberate(&dry, 0.7, 14, 7);
        let opts = DereverbOptions { delay: 1, taps: 14, forgetting: 0.999, max_freq_hz: 1e9, ..Default::default() };
        let mut d = Dereverb::new(bins, 50.0, opts);
        let out: Vec<Vec<Complex32>> = wet
            .iter()
            .map(|f| {
                let mut f = f.clone();
                d.process_frame(&mut f);
                f
            })
            .collect();
        let (dry_tail, before, after) = (tail_db(&dry, 1500), tail_db(&wet, 1500), tail_db(&out, 1500));
        println!("energy in pauses relative to speech: dry {dry_tail:.1} dB, reverberant {before:.1} dB, processed {after:.1} dB");
        assert!(after < before - 6.0, "tail only reduced from {before:.1} to {after:.1} dB");
    }

    #[test]
    fn leaves_dry_speech_alone() {
        let bins = 24;
        let dry = dry_frames(1500, bins, 9);
        let mut d = Dereverb::new(bins, 50.0, DereverbOptions { max_freq_hz: 1e9, ..Default::default() });
        let out: Vec<Vec<Complex32>> = dry
            .iter()
            .map(|f| {
                let mut f = f.clone();
                d.process_frame(&mut f);
                f
            })
            .collect();
        let change = error_db(&dry, &out, 500);
        println!("change to dry input: {change:.1} dB");
        assert!(change < -20.0, "dry speech altered: {change:.1} dB");
    }

    #[test]
    fn survives_silence_and_extreme_levels() {
        let bins = 8;
        let mut d = Dereverb::new(bins, 50.0, DereverbOptions { max_freq_hz: 1e9, ..Default::default() });
        let mut rng = Rng(5);
        for t in 0..4000 {
            let scale = match (t / 500) % 4 {
                0 => 0.0,
                1 => 1e-6,
                2 => 1.0,
                _ => 30.0,
            };
            let mut f: Vec<Complex32> = (0..bins).map(|_| rng.complex() * scale).collect();
            d.process_frame(&mut f);
            assert!(f.iter().all(|v| v.re.is_finite() && v.im.is_finite()), "non-finite output at frame {t}");
        }
    }
}
