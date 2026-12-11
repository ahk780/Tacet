//! Second-order IIR sections (RBJ cookbook designs), used for the rumble filter and for
//! simple tone shaping.

/// A biquad filter in transposed direct form II (good numerical behaviour for audio).
#[derive(Debug, Clone)]
pub struct Biquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

impl Biquad {
    /// Butterworth-style high-pass (`q` = 0.7071 gives a maximally flat pass band).
    pub fn high_pass(sample_rate: f32, cutoff_hz: f32, q: f32) -> Self {
        let w0 = 2.0 * std::f32::consts::PI * cutoff_hz / sample_rate;
        let (sin, cos) = w0.sin_cos();
        let alpha = sin / (2.0 * q);
        let a0 = 1.0 + alpha;
        Self::from_coefficients(
            (1.0 + cos) / 2.0 / a0,
            -(1.0 + cos) / a0,
            (1.0 + cos) / 2.0 / a0,
            -2.0 * cos / a0,
            (1.0 - alpha) / a0,
        )
    }

    /// Low-pass counterpart of [`Biquad::high_pass`].
    pub fn low_pass(sample_rate: f32, cutoff_hz: f32, q: f32) -> Self {
        let w0 = 2.0 * std::f32::consts::PI * cutoff_hz / sample_rate;
        let (sin, cos) = w0.sin_cos();
        let alpha = sin / (2.0 * q);
        let a0 = 1.0 + alpha;
        Self::from_coefficients(
            (1.0 - cos) / 2.0 / a0,
            (1.0 - cos) / a0,
            (1.0 - cos) / 2.0 / a0,
            -2.0 * cos / a0,
            (1.0 - alpha) / a0,
        )
    }

    /// Constant-0 dB-peak band-pass filter (for side-chain detectors such as a de-esser).
    pub fn band_pass(sample_rate: f32, center_hz: f32, q: f32) -> Self {
        let w0 = 2.0 * std::f32::consts::PI * center_hz / sample_rate;
        let (sin, cos) = w0.sin_cos();
        let alpha = sin / (2.0 * q);
        let a0 = 1.0 + alpha;
        Self::from_coefficients(alpha / a0, 0.0, -alpha / a0, -2.0 * cos / a0, (1.0 - alpha) / a0)
    }

    /// Peaking EQ (bell filter) with `gain_db` boost or cut at `center_hz`.
    pub fn peaking_eq(sample_rate: f32, center_hz: f32, q: f32, gain_db: f32) -> Self {
        let a = 10f32.powf(gain_db / 40.0);
        let w0 = 2.0 * std::f32::consts::PI * center_hz / sample_rate;
        let (sin, cos) = w0.sin_cos();
        let alpha = sin / (2.0 * q);
        let a0 = 1.0 + alpha / a;
        Self::from_coefficients(
            (1.0 + alpha * a) / a0,
            -2.0 * cos / a0,
            (1.0 - alpha * a) / a0,
            -2.0 * cos / a0,
            (1.0 - alpha / a) / a0,
        )
    }

    /// Low-shelf filter with `gain_db` boost or cut below `shelf_hz` (slope `q`, typically `0.7071`).
    pub fn low_shelf(sample_rate: f32, shelf_hz: f32, q: f32, gain_db: f32) -> Self {
        let a = 10f32.powf(gain_db / 40.0);
        let w0 = 2.0 * std::f32::consts::PI * shelf_hz / sample_rate;
        let (sin, cos) = w0.sin_cos();
        let alpha = sin / (2.0 * q);
        let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;
        let a0 = (a + 1.0) + (a - 1.0) * cos + two_sqrt_a_alpha;
        Self::from_coefficients(
            a * ((a + 1.0) - (a - 1.0) * cos + two_sqrt_a_alpha) / a0,
            2.0 * a * ((a - 1.0) - (a + 1.0) * cos) / a0,
            a * ((a + 1.0) - (a - 1.0) * cos - two_sqrt_a_alpha) / a0,
            -2.0 * ((a - 1.0) + (a + 1.0) * cos) / a0,
            ((a + 1.0) + (a - 1.0) * cos - two_sqrt_a_alpha) / a0,
        )
    }

    /// High-shelf filter with `gain_db` boost or cut above `shelf_hz` (slope `q`, typically `0.7071`).
    pub fn high_shelf(sample_rate: f32, shelf_hz: f32, q: f32, gain_db: f32) -> Self {
        let a = 10f32.powf(gain_db / 40.0);
        let w0 = 2.0 * std::f32::consts::PI * shelf_hz / sample_rate;
        let (sin, cos) = w0.sin_cos();
        let alpha = sin / (2.0 * q);
        let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;
        let a0 = (a + 1.0) - (a - 1.0) * cos + two_sqrt_a_alpha;
        Self::from_coefficients(
            a * ((a + 1.0) + (a - 1.0) * cos + two_sqrt_a_alpha) / a0,
            -2.0 * a * ((a - 1.0) + (a + 1.0) * cos) / a0,
            a * ((a + 1.0) + (a - 1.0) * cos - two_sqrt_a_alpha) / a0,
            2.0 * ((a - 1.0) - (a + 1.0) * cos) / a0,
            ((a + 1.0) - (a - 1.0) * cos - two_sqrt_a_alpha) / a0,
        )
    }

    pub fn from_coefficients(b0: f32, b1: f32, b2: f32, a1: f32, a2: f32) -> Self {
        Self { b0, b1, b2, a1, a2, z1: 0.0, z2: 0.0 }
    }

    pub fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }

    #[inline]
    pub fn process_sample(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }

    /// Filter a buffer in place.
    pub fn process(&mut self, buf: &mut [f32]) {
        for s in buf.iter_mut() {
            *s = self.process_sample(*s);
        }
        // Keep the state out of the denormal range during long silences.
        if self.z1.abs() < 1e-20 {
            self.z1 = 0.0;
        }
        if self.z2.abs() < 1e-20 {
            self.z2 = 0.0;
        }
    }

    /// Magnitude response at `freq_hz`.
    pub fn magnitude(&self, sample_rate: f32, freq_hz: f32) -> f32 {
        let w = 2.0 * std::f32::consts::PI * freq_hz / sample_rate;
        let (s1, c1) = w.sin_cos();
        let (s2, c2) = (2.0 * w).sin_cos();
        let num_re = self.b0 + self.b1 * c1 + self.b2 * c2;
        let num_im = -(self.b1 * s1 + self.b2 * s2);
        let den_re = 1.0 + self.a1 * c1 + self.a2 * c2;
        let den_im = -(self.a1 * s1 + self.a2 * s2);
        ((num_re * num_re + num_im * num_im) / (den_re * den_re + den_im * den_im)).sqrt()
    }
}

/// A fourth-order Butterworth high-pass built from two cascaded sections.
#[derive(Debug, Clone)]
pub struct RumbleFilter {
    stages: [Biquad; 2],
}

impl RumbleFilter {
    pub fn new(sample_rate: f32, cutoff_hz: f32) -> Self {
        // Pole Q values of a 4th-order Butterworth filter.
        Self {
            stages: [
                Biquad::high_pass(sample_rate, cutoff_hz, 0.541_196_1),
                Biquad::high_pass(sample_rate, cutoff_hz, 1.306_563),
            ],
        }
    }

    pub fn reset(&mut self) {
        self.stages.iter_mut().for_each(Biquad::reset);
    }

    pub fn process(&mut self, buf: &mut [f32]) {
        for s in &mut self.stages {
            s.process(buf);
        }
    }

    pub fn magnitude(&self, sample_rate: f32, freq_hz: f32) -> f32 {
        self.stages.iter().map(|s| s.magnitude(sample_rate, freq_hz)).product()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rumble_filter_response() {
        let f = RumbleFilter::new(48_000.0, 80.0);
        let db = |hz: f32| 20.0 * f.magnitude(48_000.0, hz).log10();
        assert!((db(80.0) + 3.0).abs() < 0.2, "-3 dB point: {}", db(80.0));
        assert!(db(20.0) < -45.0, "20 Hz: {}", db(20.0));
        assert!(db(40.0) < -22.0, "40 Hz: {}", db(40.0));
        assert!(db(160.0) > -0.4, "160 Hz: {}", db(160.0));
        assert!(db(1000.0).abs() < 0.01);
    }

    #[test]
    fn rumble_filter_removes_dc_and_passes_speech_band() {
        let mut f = RumbleFilter::new(48_000.0, 80.0);
        let n = 48_000;
        let mut x: Vec<f32> = (0..n)
            .map(|i| 0.5 + 0.25 * (2.0 * std::f32::consts::PI * 1000.0 * i as f32 / 48_000.0).sin())
            .collect();
        f.process(&mut x);
        let tail = &x[n / 2..];
        let mean = tail.iter().sum::<f32>() / tail.len() as f32;
        let rms = (tail.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / tail.len() as f32).sqrt();
        assert!(mean.abs() < 1e-4, "DC left: {mean}");
        assert!((rms - 0.25 / 2f32.sqrt()).abs() < 1e-3, "1 kHz level changed: {rms}");
    }

    #[test]
    fn eq_and_shelf_responses_match_design() {
        let db = |b: &Biquad, hz: f32| 20.0 * b.magnitude(48_000.0, hz).log10();
        let peak = Biquad::peaking_eq(48_000.0, 3000.0, 1.0, 3.0);
        assert!((db(&peak, 3000.0) - 3.0).abs() < 0.05);
        assert!(db(&peak, 100.0).abs() < 0.1);

        let hs = Biquad::high_shelf(48_000.0, 8000.0, 0.7071, 2.0);
        assert!((db(&hs, 18_000.0) - 2.0).abs() < 0.25);
        assert!(db(&hs, 200.0).abs() < 0.05);

        let bp = Biquad::band_pass(48_000.0, 7000.0, 1.5);
        assert!(db(&bp, 7000.0).abs() < 0.05);
        assert!(db(&bp, 500.0) < -20.0);
    }
}
