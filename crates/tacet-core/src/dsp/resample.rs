//! Streaming band-limited resampler with a continuously adjustable ratio.
//!
//! A Kaiser-windowed sinc kernel is tabulated at a fixed number of sub-sample phases and
//! linearly interpolated between them, so any (and any time-varying) ratio is supported with
//! one table. Two things in Tacet need that:
//!
//! * converting between device sample rates (44.1/48/96 kHz, 16 kHz for speech models);
//! * clock-drift compensation between two audio devices: the capture and playback devices
//!   run from different crystals, so their "48 kHz" differ by tens to hundreds of ppm, and
//!   the ratio has to be nudged continuously to keep the buffer between them level.

/// Kernel quality presets (number of sinc zero crossings on each side of the centre).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Quality {
    /// 8 zero crossings: enough for near-unity drift correction of already band-limited audio.
    Fast,
    /// 16 zero crossings.
    Good,
    /// 32 zero crossings: used where the transition band matters (down-sampling for ASR).
    Best,
}

impl Quality {
    fn zero_crossings(self) -> usize {
        match self {
            Quality::Fast => 8,
            Quality::Good => 16,
            Quality::Best => 32,
        }
    }
}

const PHASES: usize = 512;
const KAISER_BETA: f64 = 8.6;

/// Mono streaming resampler.
pub struct Resampler {
    in_rate: f64,
    out_rate: f64,
    /// Input samples advanced per output sample at the nominal ratio.
    nominal_step: f64,
    step: f64,
    /// Kernel half-length in input samples.
    half_len: usize,
    taps: usize,
    /// `(PHASES + 1)` rows of `taps` coefficients.
    table: Vec<f32>,
    buf: Vec<f32>,
    /// Position of the next output sample in input samples, relative to `buf[0]`.
    pos: f64,
}

impl Resampler {
    pub fn new(in_rate: u32, out_rate: u32, quality: Quality) -> Self {
        assert!(in_rate > 0 && out_rate > 0);
        let in_rate_f = in_rate as f64;
        let out_rate_f = out_rate as f64;
        let nominal_step = in_rate_f / out_rate_f;
        // When down-sampling the kernel is stretched so that it low-passes at the output
        // Nyquist frequency; a small guard band leaves room for +/-1 % ratio adjustments.
        let stretch = nominal_step.max(1.0);
        let zc = quality.zero_crossings();
        let half_len = (zc as f64 * stretch).ceil() as usize;
        let taps = 2 * half_len;
        let cutoff = 0.5 / stretch * 0.96; // cycles per input sample
        let mut table = vec![0.0f32; (PHASES + 1) * taps];
        let i0_beta = bessel_i0(KAISER_BETA);
        for p in 0..=PHASES {
            let frac = p as f64 / PHASES as f64;
            let row = &mut table[p * taps..(p + 1) * taps];
            let mut sum = 0.0f64;
            let mut coeffs = vec![0.0f64; taps];
            for (k, c) in coeffs.iter_mut().enumerate() {
                // Tap k weights input sample n + (k - half_len + 1) for an output at n + frac.
                let t = (k as f64 - half_len as f64 + 1.0) - frac;
                let x = t / half_len as f64;
                let w = if x.abs() >= 1.0 { 0.0 } else { bessel_i0(KAISER_BETA * (1.0 - x * x).sqrt()) / i0_beta };
                *c = 2.0 * cutoff * sinc(2.0 * cutoff * t) * w;
                sum += *c;
            }
            // Normalise every phase to unity DC gain so the gain does not ripple with phase.
            for (r, c) in row.iter_mut().zip(&coeffs) {
                *r = (c / sum) as f32;
            }
        }
        let mut this = Self {
            in_rate: in_rate_f,
            out_rate: out_rate_f,
            nominal_step,
            step: nominal_step,
            half_len,
            taps,
            table,
            buf: Vec::with_capacity(4096),
            pos: 0.0,
        };
        this.reset();
        this
    }

    pub fn reset(&mut self) {
        self.buf.clear();
        // Prime with silence so the first output sample is centred on the first input sample.
        self.buf.resize(self.half_len - 1, 0.0);
        self.pos = (self.half_len - 1) as f64;
        self.step = self.nominal_step;
    }

    pub fn in_rate(&self) -> f64 {
        self.in_rate
    }

    pub fn out_rate(&self) -> f64 {
        self.out_rate
    }

    /// Latency of the resampler in seconds (it needs `half_len` future input samples).
    pub fn latency_seconds(&self) -> f64 {
        self.half_len as f64 / self.in_rate
    }

    /// Scale the conversion ratio: values above 1 consume input faster (produce fewer output
    /// samples per input sample), values below 1 produce more. Clamped to +/-2 %.
    pub fn set_speed(&mut self, speed: f64) {
        self.step = self.nominal_step * speed.clamp(0.98, 1.02);
    }

    pub fn speed(&self) -> f64 {
        self.step / self.nominal_step
    }

    /// Upper bound on the number of output samples produced for `input_len` input samples.
    pub fn max_output_len(&self, input_len: usize) -> usize {
        ((input_len as f64 + 2.0) / (self.nominal_step * 0.98)).ceil() as usize + 2
    }

    /// Feed input samples; resampled output is appended to `out`. Returns the number of
    /// samples appended.
    pub fn process(&mut self, input: &[f32], out: &mut Vec<f32>) -> usize {
        self.buf.extend_from_slice(input);
        let start_len = out.len();
        let half = self.half_len;
        let taps = self.taps;
        let len = self.buf.len();
        loop {
            let n = self.pos.floor();
            let ni = n as usize;
            // Needs samples ni - half + 1 ..= ni + half.
            if ni + half >= len {
                break;
            }
            let frac = self.pos - n;
            let ph = frac * PHASES as f64;
            let p0 = (ph.floor() as usize).min(PHASES - 1);
            let mix = (ph - p0 as f64).clamp(0.0, 1.0) as f32;
            let row0 = &self.table[p0 * taps..(p0 + 1) * taps];
            let row1 = &self.table[(p0 + 1) * taps..(p0 + 2) * taps];
            let x = &self.buf[ni + 1 - half..ni + 1 + half];
            let mut a = 0.0f32;
            let mut b = 0.0f32;
            for ((&xv, &h0), &h1) in x.iter().zip(row0).zip(row1) {
                a += xv * h0;
                b += xv * h1;
            }
            out.push(a + (b - a) * mix);
            self.pos += self.step;
        }
        // Drop input that no future output can reach.
        let keep_from = (self.pos.floor() as usize + 1).saturating_sub(half).min(self.buf.len());
        if keep_from > 0 {
            self.buf.drain(..keep_from);
            self.pos -= keep_from as f64;
        }
        out.len() - start_len
    }
}

fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-9 {
        1.0
    } else {
        let px = std::f64::consts::PI * x;
        px.sin() / px
    }
}

/// Zeroth-order modified Bessel function of the first kind (power series).
fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0;
    let mut term = 1.0;
    let half = x / 2.0;
    for k in 1..64 {
        term *= (half / k as f64) * (half / k as f64);
        sum += term;
        if term < 1e-14 * sum {
            break;
        }
    }
    sum
}

/// Convenience: resample a whole buffer in one go (offline use and tests).
pub fn resample_all(input: &[f32], in_rate: u32, out_rate: u32, quality: Quality) -> Vec<f32> {
    if in_rate == out_rate {
        return input.to_vec();
    }
    let mut rs = Resampler::new(in_rate, out_rate, quality);
    let mut out = Vec::with_capacity(rs.max_output_len(input.len()));
    rs.process(input, &mut out);
    // Flush the kernel tail so the output covers the whole input.
    let tail = vec![0.0f32; rs.half_len + 1];
    rs.process(&tail, &mut out);
    let expected = (input.len() as f64 * out_rate as f64 / in_rate as f64).round() as usize;
    out.truncate(expected);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(freq: f64, rate: f64, n: usize) -> Vec<f32> {
        (0..n).map(|i| (2.0 * std::f64::consts::PI * freq * i as f64 / rate).sin() as f32).collect()
    }

    /// SNR of `out` against an ideal sine of the same frequency at the output rate,
    /// skipping the edges where the kernel sees the zero padding.
    fn sine_snr(freq: f64, in_rate: u32, out_rate: u32, q: Quality) -> f64 {
        let input = sine(freq, in_rate as f64, in_rate as usize);
        let out = resample_all(&input, in_rate, out_rate, q);
        let ideal = sine(freq, out_rate as f64, out.len());
        let skip = 2000;
        let mut err = 0.0f64;
        let mut sig = 0.0f64;
        for i in skip..out.len() - skip {
            err += ((out[i] - ideal[i]) as f64).powi(2);
            sig += (ideal[i] as f64).powi(2);
        }
        10.0 * (sig / err.max(1e-30)).log10()
    }

    #[test]
    fn output_length_tracks_ratio() {
        let one_second = |rate: usize| vec![0.0f32; rate];
        assert_eq!(resample_all(&one_second(44_100), 44_100, 48_000, Quality::Good).len(), 48_000);
        assert_eq!(resample_all(&one_second(48_000), 48_000, 16_000, Quality::Good).len(), 16_000);
        assert_eq!(resample_all(&one_second(16_000), 16_000, 48_000, Quality::Fast).len(), 48_000);
    }

    #[test]
    fn sine_is_preserved_across_common_ratios() {
        for (f, a, b) in [
            (1000.0, 44_100, 48_000),
            (1000.0, 48_000, 44_100),
            (3000.0, 48_000, 16_000),
            (3000.0, 16_000, 48_000),
            (6000.0, 96_000, 48_000),
        ] {
            let snr = sine_snr(f, a, b, Quality::Good);
            assert!(snr > 60.0, "{f} Hz {a}->{b}: SNR {snr:.1} dB");
        }
    }

    #[test]
    fn downsampling_rejects_aliases() {
        // 11 kHz cannot be represented at 16 kHz and must be removed, not folded to 5 kHz.
        let input = sine(11_000.0, 48_000.0, 48_000);
        let out = resample_all(&input, 48_000, 16_000, Quality::Best);
        let rms = (out[2000..out.len() - 2000].iter().map(|x| (*x as f64).powi(2)).sum::<f64>()
            / (out.len() - 4000) as f64)
            .sqrt();
        let db = 20.0 * (rms / std::f64::consts::FRAC_1_SQRT_2).log10();
        assert!(db < -70.0, "alias only attenuated by {db:.1} dB");
    }

    #[test]
    fn streaming_matches_one_shot() {
        let input = sine(440.0, 44_100.0, 20_000);
        let whole = {
            let mut rs = Resampler::new(44_100, 48_000, Quality::Good);
            let mut out = Vec::new();
            rs.process(&input, &mut out);
            out
        };
        let mut rs = Resampler::new(44_100, 48_000, Quality::Good);
        let mut chunked = Vec::new();
        for chunk in input.chunks(441) {
            rs.process(chunk, &mut chunked);
        }
        assert_eq!(whole.len(), chunked.len());
        for (a, b) in whole.iter().zip(&chunked) {
            assert!((a - b).abs() < 1e-6);
        }
    }

    #[test]
    fn speed_adjustment_changes_output_count() {
        let input = vec![0.1f32; 48_000];
        let mut rs = Resampler::new(48_000, 48_000, Quality::Fast);
        rs.set_speed(1.001);
        let mut out = Vec::new();
        rs.process(&input, &mut out);
        // 0.1 % faster consumption -> ~48 fewer output samples per second.
        let diff = 48_000i64 - out.len() as i64;
        assert!((40..=60).contains(&diff), "diff = {diff}");
    }
}
