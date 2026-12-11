//! Studio Voice: broadcast-grade vocal clarity, de-essing, gentle compression, and pause gating.
//!
//! Runs at zero added latency on 48 kHz mono audio behind the noise suppressor, turning an
//! ordinary laptop or headset microphone into a clean, present, studio-style broadcast voice.

use crate::dsp::biquad::Biquad;
use crate::level::{amplitude_to_db, db_to_amplitude};

/// Options for the Studio Voice vocal chain.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StudioVoiceOptions {
    /// Enable broadcast EQ + de-esser + vocal compressor.
    pub enabled: bool,
    /// Overall intensity of the Studio Voice shaping (`0.0..=1.0`, default `0.7`).
    pub strength: f32,
    /// Enable gentle downward noise gate / expander during non-speech pauses.
    pub noise_gate: bool,
}

impl Default for StudioVoiceOptions {
    fn default() -> Self {
        Self { enabled: false, strength: 0.7, noise_gate: false }
    }
}

/// Zero-latency broadcast voice processor:
///
/// 1. **Adaptive Clarity EQ**: speech-gated spectral tilt detector compares low-mid body
///    (300 Hz) against upper-mid presence (2.8 kHz) and smoothly tunes warmth (+0.5..+1.8 dB
///    @ 130 Hz), boxiness/mud cut (-2.0 dB @ 260 Hz), presence (+1.4..+3.2 dB @ 3.2 kHz),
///    and studio air (+1.5 dB shelf @ 9.5 kHz) to make muffled laptop mics and thin headsets
///    alike sound balanced and broadcast-ready.
/// 2. **Dynamic De-Esser**: split-band sibilance detector (5.5–9.5 kHz) that softly attenuates
///    harsh "s/sh/ch" bursts without dulling regular consonants.
/// 3. **Soft-Knee Vocal Compressor + Subtle Broadcast Polish**: gentle 2.5:1 ratio above
///    -22 dBFS with 6 dB soft knee, 8 ms attack, 80 ms release, subtle makeup gain, and mild
///    harmonic soft-saturation on hot peaks.
/// 4. **Downward Pause Expander (Noise Gate)**: smoothly ducks quiet non-speech pauses by
///    up to -12 dB (4 ms attack on speech onset, 120 ms release into silence) without ever
///    chopping the start of a word.
pub struct StudioVoice {
    sr: f32,
    opts: StudioVoiceOptions,
    warmth: Biquad,
    demud: Biquad,
    presence: Biquad,
    air: Biquad,
    // Adaptive tilt probe filters (low-mid vs upper-mid during active speech)
    tilt_low_bp: Biquad,
    tilt_hi_bp: Biquad,
    tilt_low_pow: f32,
    tilt_hi_pow: f32,
    tilt_bias: f32,
    last_eq_bias: f32,
    // De-esser sidechain (band-pass around 7 kHz) + detector envelope
    deess_bp: Biquad,
    deess_env: f32,
    deess_gain: f32,
    deess_attack: f32,
    deess_release: f32,
    // Soft-knee compressor envelope
    comp_env_db: f32,
    comp_attack: f32,
    comp_release: f32,
    // Smooth pause expander gain
    gate_gain: f32,
    gate_attack: f32,
    gate_release: f32,
}

impl StudioVoice {
    pub fn new(sample_rate: f32, opts: StudioVoiceOptions) -> Self {
        let coeff = |ms: f32| 1.0 - (-1.0 / ((ms * 1e-3) * sample_rate)).exp();
        let mut this = Self {
            sr: sample_rate,
            opts,
            warmth: Biquad::peaking_eq(sample_rate, 130.0, 1.1, 0.0),
            demud: Biquad::peaking_eq(sample_rate, 260.0, 1.2, 0.0),
            presence: Biquad::peaking_eq(sample_rate, 3200.0, 1.0, 0.0),
            air: Biquad::high_shelf(sample_rate, 9500.0, 0.7071, 0.0),
            tilt_low_bp: Biquad::band_pass(sample_rate, 320.0, 0.9),
            tilt_hi_bp: Biquad::band_pass(sample_rate, 2800.0, 0.9),
            tilt_low_pow: 1e-5,
            tilt_hi_pow: 2e-6,
            tilt_bias: 0.0,
            last_eq_bias: 0.0,
            deess_bp: Biquad::band_pass(sample_rate, 7000.0, 1.4),
            deess_env: 0.0,
            deess_gain: 1.0,
            deess_attack: coeff(2.0),
            deess_release: coeff(40.0),
            comp_env_db: -60.0,
            comp_attack: coeff(8.0),
            comp_release: coeff(80.0),
            gate_gain: 1.0,
            gate_attack: coeff(4.0),
            gate_release: coeff(120.0),
        };
        this.rebuild_eq(opts.strength.clamp(0.0, 1.0), 0.0);
        this
    }

    pub fn options(&self) -> StudioVoiceOptions {
        self.opts
    }

    pub fn set_options(&mut self, opts: StudioVoiceOptions) {
        let s = opts.strength.clamp(0.0, 1.0);
        if (s - self.opts.strength).abs() > 1e-3 {
            let bias = self.tilt_bias;
            self.rebuild_eq(s, bias);
        }
        if opts.enabled && !self.opts.enabled {
            self.reset_dynamics();
        }
        self.opts = StudioVoiceOptions { strength: s, ..opts };
    }

    /// `bias` in `-1.0..=1.0`: positive for muffled/dark mics (extra presence, gentle warmth),
    /// negative for thin/bright mics (extra warmth, milder presence).
    fn rebuild_eq(&mut self, s: f32, bias: f32) {
        let b = bias.clamp(-1.0, 1.0);
        let warmth_db = (1.2 - 0.6 * b) * s;
        let demud_db = (-2.0 - 0.4 * b) * s;
        let presence_db = (2.5 + 0.8 * b) * s;
        let air_db = (1.5 + 0.3 * b) * s;
        self.warmth = Biquad::peaking_eq(self.sr, 130.0, 1.1, warmth_db);
        self.demud = Biquad::peaking_eq(self.sr, 260.0, 1.2, demud_db);
        self.presence = Biquad::peaking_eq(self.sr, 3200.0, 1.0, presence_db);
        self.air = Biquad::high_shelf(self.sr, 9500.0, 0.7071, air_db);
        self.last_eq_bias = b;
    }

    pub fn reset(&mut self) {
        self.warmth.reset();
        self.demud.reset();
        self.presence.reset();
        self.air.reset();
        self.tilt_low_bp.reset();
        self.tilt_hi_bp.reset();
        self.tilt_low_pow = 1e-5;
        self.tilt_hi_pow = 2e-6;
        self.tilt_bias = 0.0;
        self.rebuild_eq(self.opts.strength.clamp(0.0, 1.0), 0.0);
        self.reset_dynamics();
    }

    fn reset_dynamics(&mut self) {
        self.deess_bp.reset();
        self.deess_env = 0.0;
        self.deess_gain = 1.0;
        self.comp_env_db = -60.0;
        self.gate_gain = 1.0;
    }

    /// Process one 48 kHz mono frame in place. `speech` is the speech detector's decision.
    pub fn process(&mut self, frame: &mut [f32], speech: bool) {
        if self.opts.enabled && self.opts.strength > 0.0 {
            let s = self.opts.strength;
            // 0. Speech-gated spectral tilt adaptation (slow 1.5 s tracker comparing 320 Hz
            //    body vs 2.8 kHz presence to automatically adapt to dark vs bright mics).
            if speech && !frame.is_empty() {
                let mut low_e = 0.0f32;
                let mut hi_e = 0.0f32;
                for &x in frame.iter() {
                    let lo = self.tilt_low_bp.process_sample(x);
                    let hi = self.tilt_hi_bp.process_sample(x);
                    low_e += lo * lo;
                    hi_e += hi * hi;
                }
                let inv_n = 1.0 / frame.len() as f32;
                low_e *= inv_n;
                hi_e *= inv_n;
                if low_e + hi_e > 1e-7 {
                    self.tilt_low_pow += (low_e - self.tilt_low_pow) * 0.015;
                    self.tilt_hi_pow += (hi_e - self.tilt_hi_pow) * 0.015;
                    // Typical balanced voice has ~8 dB more power at 320 Hz than 2.8 kHz.
                    let tilt_db = 10.0 * ((self.tilt_low_pow + 1e-12) / (self.tilt_hi_pow + 1e-12)).log10();
                    let target_bias = ((tilt_db - 8.0) / 10.0).clamp(-1.0, 1.0);
                    self.tilt_bias += (target_bias - self.tilt_bias) * 0.05;
                    if (self.tilt_bias - self.last_eq_bias).abs() > 0.06 {
                        let bias = self.tilt_bias;
                        self.rebuild_eq(s, bias);
                    }
                }
            }
            // 1. Voice Clarity EQ
            self.warmth.process(frame);
            self.demud.process(frame);
            self.presence.process(frame);
            self.air.process(frame);

            // 2. Dynamic split-band De-Esser (only attenuates excess sibilant energy above -26 dBFS)
            let deess_thresh = db_to_amplitude(-26.0);
            let max_cut = db_to_amplitude(-6.0 * s);

            // 3. Soft-knee vocal compressor parameters (-22 dBFS, 2.5:1 ratio, 6 dB knee)
            let thresh_db = -22.0f32;
            let ratio = 1.0 + 1.5 * s; // 1.0 .. 2.5
            let knee_db = 6.0f32;
            let half_knee = knee_db * 0.5;
            let makeup_db = 1.5 * s;

            for x in frame.iter_mut() {
                // Split-band de-esser: subtract part of the sibilant band when it exceeds threshold.
                let sib = self.deess_bp.process_sample(*x);
                let sib_abs = sib.abs();
                let a = if sib_abs > self.deess_env { self.deess_attack } else { self.deess_release };
                self.deess_env += (sib_abs - self.deess_env) * a;
                let target_g = if self.deess_env > deess_thresh {
                    (deess_thresh / self.deess_env).powf(0.6 * s).max(max_cut)
                } else {
                    1.0
                };
                self.deess_gain += (target_g - self.deess_gain) * 0.1;
                let mut v = *x - sib * (1.0 - self.deess_gain);

                // Soft-knee compressor
                let lvl_db = amplitude_to_db(v.abs()).max(-60.0);
                let ca = if lvl_db > self.comp_env_db { self.comp_attack } else { self.comp_release };
                self.comp_env_db += (lvl_db - self.comp_env_db) * ca;

                let over = self.comp_env_db - thresh_db;
                let gr_db = if over <= -half_knee {
                    0.0
                } else if over >= half_knee {
                    over * (1.0 - 1.0 / ratio)
                } else {
                    let t = over + half_knee;
                    (1.0 - 1.0 / ratio) * t * t / (2.0 * knee_db)
                };
                v *= db_to_amplitude(makeup_db - gr_db);
                // Gentle broadcast soft-saturation on peaks for warm studio sheen without clipping.
                let sat = (v * 1.15).tanh() / 1.15;
                *x = v * (1.0 - 0.12 * s) + sat * (0.12 * s);
            }
        }

        // 4. Optional smooth downward noise gate / expander during pauses (-12 dB floor).
        if self.opts.noise_gate {
            let target = if speech { 1.0f32 } else { db_to_amplitude(-12.0) };
            for x in frame.iter_mut() {
                let coeff = if target > self.gate_gain { self.gate_attack } else { self.gate_release };
                self.gate_gain += (target - self.gate_gain) * coeff;
                *x *= self.gate_gain;
            }
        } else if self.gate_gain < 0.9999 {
            for x in frame.iter_mut() {
                self.gate_gain += (1.0 - self.gate_gain) * self.gate_attack;
                *x *= self.gate_gain;
            }
            if self.gate_gain > 0.9999 {
                self.gate_gain = 1.0;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(freq: f32, amp: f32, n: usize) -> Vec<f32> {
        (0..n).map(|i| amp * (2.0 * std::f32::consts::PI * freq * i as f32 / 48_000.0).sin()).collect()
    }

    fn rms(x: &[f32]) -> f32 {
        (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt()
    }

    #[test]
    fn disabled_studio_voice_is_bit_exact() {
        let mut sv = StudioVoice::new(48_000.0, StudioVoiceOptions::default());
        let src = sine(1000.0, 0.2, 4800);
        let mut buf = src.clone();
        sv.process(&mut buf, true);
        assert_eq!(buf, src);
    }

    #[test]
    fn studio_voice_shapes_clarity_and_tames_sibilance() {
        let mut sv = StudioVoice::new(48_000.0, StudioVoiceOptions { enabled: true, strength: 1.0, noise_gate: false });
        // Loud 7 kHz sibilance gets compressed/de-essed; 3.2 kHz quiet presence gets lifted.
        let mut quiet_3k = sine(3200.0, 0.02, 24_000);
        let in_3k = rms(&quiet_3k[12_000..]);
        sv.process(&mut quiet_3k, true);
        let out_3k = rms(&quiet_3k[12_000..]);
        assert!(out_3k > in_3k * 1.25, "3.2 kHz presence did not lift: {in_3k} -> {out_3k}");

        sv.reset();
        let mut harsh_7k = sine(7000.0, 0.4, 24_000);
        let in_7k = rms(&harsh_7k[12_000..]);
        sv.process(&mut harsh_7k, true);
        let out_7k = rms(&harsh_7k[12_000..]);
        assert!(out_7k < in_7k * 0.85, "7 kHz harsh sibilance was not tamed: {in_7k} -> {out_7k}");
    }

    #[test]
    fn noise_gate_ducks_pauses_and_opens_fast_on_speech() {
        let mut sv = StudioVoice::new(48_000.0, StudioVoiceOptions { enabled: false, strength: 0.0, noise_gate: true });
        let mut pause = sine(500.0, 0.01, 48_000);
        sv.process(&mut pause, false);
        let ducked = amplitude_to_db(rms(&pause[36_000..]) / rms(&sine(500.0, 0.01, 12_000)));
        assert!((-13.0..=-11.0).contains(&ducked), "pause ducking {ducked:.1} dB");

        let mut speech = sine(500.0, 0.1, 4800); // 100 ms
        sv.process(&mut speech, true);
        let opened = amplitude_to_db(rms(&speech[2400..]) / rms(&sine(500.0, 0.1, 2400)));
        assert!(opened.abs() < 0.3, "gate did not open quickly on speech: {opened:.2} dB");
    }
}
