//! Streaming short-time Fourier transform with a power-complementary (Vorbis) window.
//!
//! The framing is identical to the one DeepFilterNet was trained with (window length =
//! FFT size, hop = FFT size / 2, Vorbis window, analysis-side normalisation), which lets
//! every spectral stage in Tacet (noise suppression, residual-echo suppression,
//! de-reverberation, voice focus) share one frequency-domain representation and therefore
//! add no latency beyond the single analysis/synthesis pair.
//!
//! Analysis and synthesis are separate objects so auxiliary signals (for example the echo
//! estimate) can be analysed on the same grid without a matching synthesis.

use std::sync::Arc;

use num_complex::Complex32;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};

/// Vorbis power-complementary window: `sin(pi/2 * sin^2(pi * (n + 0.5) / N))`.
///
/// Satisfies `w[n]^2 + w[n + N/2]^2 = 1`, so applying it at both analysis and synthesis
/// with 50 % overlap reconstructs the signal exactly.
pub fn vorbis_window(fft_size: usize) -> Vec<f32> {
    let half = (fft_size / 2) as f64;
    (0..fft_size)
        .map(|i| {
            let s = (0.5 * std::f64::consts::PI * (i as f64 + 0.5) / half).sin();
            (0.5 * std::f64::consts::PI * s * s).sin() as f32
        })
        .collect()
}

/// Forward half of the STFT: time-domain hops in, complex spectra out.
pub struct StftAnalyzer {
    fft_size: usize,
    hop: usize,
    window: Vec<f32>,
    norm: f32,
    fft: Arc<dyn RealToComplex<f32>>,
    /// The `fft_size - hop` most recent input samples.
    mem: Vec<f32>,
    buf: Vec<f32>,
    scratch: Vec<Complex32>,
}

impl StftAnalyzer {
    pub fn new(fft_size: usize, hop: usize) -> Self {
        assert!(hop > 0 && hop * 2 <= fft_size, "hop must be at most half the FFT size");
        let fft = RealFftPlanner::<f32>::new().plan_fft_forward(fft_size);
        let scratch = fft.make_scratch_vec();
        Self {
            fft_size,
            hop,
            window: vorbis_window(fft_size),
            norm: 1.0 / ((fft_size * fft_size) as f32 / (2 * hop) as f32),
            mem: vec![0.0; fft_size - hop],
            buf: vec![0.0; fft_size],
            scratch,
            fft,
        }
    }

    pub fn fft_size(&self) -> usize {
        self.fft_size
    }

    pub fn hop(&self) -> usize {
        self.hop
    }

    /// Number of frequency bins produced per frame (`fft_size / 2 + 1`).
    pub fn bins(&self) -> usize {
        self.fft_size / 2 + 1
    }

    pub fn reset(&mut self) {
        self.mem.fill(0.0);
    }

    /// Consume one hop of samples and produce the spectrum of the window ending at it.
    pub fn process(&mut self, input: &[f32], out: &mut [Complex32]) {
        debug_assert_eq!(input.len(), self.hop);
        debug_assert_eq!(out.len(), self.bins());
        let overlap = self.fft_size - self.hop;
        for ((b, &m), &w) in self.buf[..overlap].iter_mut().zip(&self.mem).zip(&self.window[..overlap]) {
            *b = m * w;
        }
        for ((b, &x), &w) in self.buf[overlap..].iter_mut().zip(input).zip(&self.window[overlap..]) {
            *b = x * w;
        }
        if overlap > self.hop {
            self.mem.copy_within(self.hop.., 0);
        }
        self.mem[overlap - self.hop..].copy_from_slice(input);
        self.fft
            .process_with_scratch(&mut self.buf, out, &mut self.scratch)
            .expect("forward FFT buffer sizes are fixed at construction");
        let norm = self.norm;
        for x in out.iter_mut() {
            *x *= norm;
        }
    }
}

/// Inverse half of the STFT: complex spectra in, time-domain hops out (overlap-add).
pub struct StftSynthesizer {
    fft_size: usize,
    hop: usize,
    window: Vec<f32>,
    fft: Arc<dyn ComplexToReal<f32>>,
    /// Overlap-add tail carried into the following hops.
    mem: Vec<f32>,
    buf: Vec<f32>,
    scratch: Vec<Complex32>,
}

impl StftSynthesizer {
    pub fn new(fft_size: usize, hop: usize) -> Self {
        assert!(hop > 0 && hop * 2 <= fft_size, "hop must be at most half the FFT size");
        let fft = RealFftPlanner::<f32>::new().plan_fft_inverse(fft_size);
        let scratch = fft.make_scratch_vec();
        Self {
            fft_size,
            hop,
            window: vorbis_window(fft_size),
            mem: vec![0.0; fft_size - hop],
            buf: vec![0.0; fft_size],
            scratch,
            fft,
        }
    }

    pub fn bins(&self) -> usize {
        self.fft_size / 2 + 1
    }

    pub fn reset(&mut self) {
        self.mem.fill(0.0);
    }

    /// Consume one spectrum (it is used as scratch space and left in an unspecified state)
    /// and emit the next hop of time-domain samples.
    pub fn process(&mut self, spec: &mut [Complex32], out: &mut [f32]) {
        debug_assert_eq!(spec.len(), self.bins());
        debug_assert_eq!(out.len(), self.hop);
        // A real signal has purely real DC and Nyquist bins; spectral gains keep that true,
        // complex filtering may not, and the inverse real FFT insists on it.
        spec[0].im = 0.0;
        let last = spec.len() - 1;
        spec[last].im = 0.0;
        self.fft
            .process_with_scratch(spec, &mut self.buf, &mut self.scratch)
            .expect("inverse FFT buffer sizes are fixed at construction");
        for (x, &w) in self.buf.iter_mut().zip(&self.window) {
            *x *= w;
        }
        let hop = self.hop;
        let overlap = self.fft_size - hop;
        for ((o, &x), &m) in out.iter_mut().zip(&self.buf[..hop]).zip(&self.mem[..hop]) {
            *o = x + m;
        }
        // Shift the tail left by one hop, add the part of the new frame that overlaps it and
        // store the part that reaches past it.
        let split = overlap - hop;
        if split > 0 {
            self.mem.copy_within(hop.., 0);
        }
        for (m, &x) in self.mem[..split].iter_mut().zip(&self.buf[hop..hop + split]) {
            *m += x;
        }
        self.mem[split..].copy_from_slice(&self.buf[hop + split..]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn roundtrip(fft_size: usize, hop: usize) {
        let mut ana = StftAnalyzer::new(fft_size, hop);
        let mut syn = StftSynthesizer::new(fft_size, hop);
        let n_hops = 40;
        // Deterministic broadband test signal (sum of inharmonic sines plus a ramp).
        let signal: Vec<f32> = (0..n_hops * hop)
            .map(|i| {
                let t = i as f32;
                0.4 * (t * 0.031).sin() + 0.3 * (t * 0.47).sin() + 0.2 * (t * 1.9).cos() + 1e-4 * t
            })
            .collect();
        let mut spec = vec![Complex32::default(); ana.bins()];
        let mut out = vec![0.0f32; signal.len()];
        for (i, o) in signal.chunks(hop).zip(out.chunks_mut(hop)) {
            ana.process(i, &mut spec);
            syn.process(&mut spec, o);
        }
        // The chain delays the signal by `fft_size - hop` samples.
        let delay = fft_size - hop;
        let mut err = 0.0f64;
        let mut energy = 0.0f64;
        for i in delay..out.len() {
            let d = (out[i] - signal[i - delay]) as f64;
            err += d * d;
            energy += (signal[i - delay] as f64).powi(2);
        }
        let snr_db = 10.0 * (energy / err.max(1e-30)).log10();
        assert!(snr_db > 100.0, "reconstruction SNR too low: {snr_db:.1} dB (fft {fft_size}, hop {hop})");
    }

    #[test]
    fn perfect_reconstruction_at_half_overlap() {
        roundtrip(960, 480);
        roundtrip(512, 256);
        roundtrip(320, 160);
    }

    #[test]
    fn window_is_power_complementary() {
        let w = vorbis_window(960);
        for i in 0..480 {
            let s = w[i] * w[i] + w[i + 480] * w[i + 480];
            assert!((s - 1.0).abs() < 1e-6);
        }
    }
}
