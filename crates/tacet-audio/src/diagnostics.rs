//! Measurements for checking audio paths: is what arrived what was sent?
//!
//! Used by the tests and by the command-line self-checks, which verify real devices with
//! signals too quiet to hear.

use tacet_core::dsp::resample::{resample_all, Quality};

/// Normalised correlation (1 = identical shape) between `needle` and the stretch of
/// `actual` that starts at `from` and takes every `stride`-th sample, plus that stretch's
/// energy. `None` if the stretch does not lie inside `actual`.
fn similarity(needle: &[f32], needle_energy: f32, actual: &[f32], from: isize, stride: usize) -> Option<(f32, f32)> {
    if from < 0 || from as usize + (needle.len() - 1) * stride >= actual.len() {
        return None;
    }
    let other = actual[from as usize..].iter().step_by(stride);
    let (mut dot, mut energy) = (0.0f32, 0.0f32);
    for (a, b) in needle.iter().zip(other) {
        dot += a * b;
        energy += b * b;
    }
    Some((dot / (needle_energy * energy).sqrt().max(1e-20), energy))
}

/// The lag among `lags` at which `needle` fits `actual` best, with the fit and the energy
/// found there. Positions in `actual` are `start + lag`, in steps of `stride` samples.
fn best_lag(needle: &[f32], actual: &[f32], start: isize, stride: usize, lags: impl Iterator<Item = isize>) -> (isize, f32, f32) {
    let needle_energy: f32 = needle.iter().map(|v| v * v).sum();
    let mut best = (0isize, -1.0f32, 0.0f32);
    for lag in lags {
        if let Some((c, energy)) = similarity(needle, needle_energy, actual, start + lag, stride) {
            if c > best.1 {
                best = (lag, c, energy);
            }
        }
    }
    best
}

/// Result of [`compare`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Match {
    /// Share of the loud 50 ms windows of the expected signal that were found (almost)
    /// unchanged in the recording, 0..1.
    pub matched: f32,
    /// Number of loud windows examined.
    pub windows: usize,
    /// How alike a typical window is (the median normalised correlation, 1 = identical).
    pub similarity: f32,
    /// Delay of the recording behind the expected signal at the first and at the last
    /// matched window, in samples.
    pub first_lag: f32,
    pub last_lag: f32,
    /// Level of the recording relative to the expected signal over the matched windows (dB).
    pub gain_db: f32,
}

fn rms(x: &[f32]) -> f32 {
    (x.iter().map(|v| v * v).sum::<f32>() / x.len().max(1) as f32).sqrt()
}

/// Compare a recording made in real time (`actual`) with what it should contain
/// (`expected`), window by window and to a quarter of a sample, so that the slow drift
/// between device clocks is followed rather than counted as an error. `max_delay_s` bounds
/// the search for where the recording starts.
pub fn compare(expected: &[f32], actual: &[f32], rate: usize, max_delay_s: f32) -> Match {
    const UP: usize = 4;
    const COARSE: usize = 8;
    let window = rate / 20;
    let none = Match { matched: 0.0, windows: 0, similarity: 0.0, first_lag: 0.0, last_lag: 0.0, gain_db: f32::NEG_INFINITY };
    if expected.len() < rate || actual.len() < rate {
        return none;
    }
    // Windows within 25 dB of the loudest count.
    let powers: Vec<f32> = expected.chunks_exact(window).map(|w| w.iter().map(|v| v * v).sum::<f32>() / window as f32).collect();
    let top = powers.iter().cloned().fold(0.0f32, f32::max);
    if top <= 0.0 {
        return none;
    }
    let threshold = top * 10f32.powf(-2.5);

    // Roughly where: the loudest seconds, searched at an eighth of the sample rate. Several
    // are tried, in case the recording is damaged just there.
    let low_rate = (rate / COARSE) as u32;
    let expected_low = resample_all(expected, rate as u32, low_rate, Quality::Good);
    let actual_low = resample_all(actual, rate as u32, low_rate, Quality::Good);
    let second = low_rate as usize;
    let mut seconds: Vec<(usize, f32)> =
        expected_low.chunks(second).enumerate().filter(|(_, c)| c.len() == second).map(|(i, c)| (i * second, rms(c))).collect();
    seconds.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let reach = (max_delay_s * low_rate as f32) as isize;
    let mut coarse = (0isize, -1.0f32);
    for &(start, _) in seconds.iter().take(4) {
        let (lag, c, _) = best_lag(&expected_low[start..start + second], &actual_low, start as isize, 1, -reach / 8..=reach);
        if c > coarse.1 {
            coarse = (lag, c);
        }
    }

    // Exactly where, window by window, on a grid four times finer than the samples.
    let actual_fine = resample_all(actual, rate as u32, (rate * UP) as u32, Quality::Good);
    let mut lag = coarse.0 * (COARSE * UP) as isize;
    let (mut windows, mut matched) = (0usize, 0usize);
    let (mut first_lag, mut last_lag) = (None, lag);
    let (mut expected_energy, mut actual_energy) = (0.0f64, 0.0f64);
    let mut similarities = Vec::new();
    // Where the last match was; until the first one, the rough position has to do.
    let mut last_match: Option<usize> = None;
    for (i, w) in expected.chunks_exact(window).enumerate() {
        if powers[i] < threshold {
            continue;
        }
        // Since the last match the delay can only have changed by the drift between the
        // clocks: at most a thousandth of the time that has passed.
        let reach = match last_match {
            Some(at) => (2 * UP + (i - at) * window * UP / 1000) as isize,
            None => (2 * COARSE * UP) as isize,
        };
        let (found, c, energy) = best_lag(w, &actual_fine, (i * window * UP) as isize, UP, lag - reach..=lag + reach);
        windows += 1;
        similarities.push(c);
        if c > 0.97 {
            matched += 1;
            lag = found;
            last_match = Some(i);
            first_lag.get_or_insert(found);
            last_lag = found;
            expected_energy += w.iter().map(|v| (*v as f64).powi(2)).sum::<f64>();
            actual_energy += energy as f64;
        }
    }
    similarities.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    Match {
        matched: matched as f32 / windows.max(1) as f32,
        windows,
        similarity: similarities.get(similarities.len() / 2).copied().unwrap_or(0.0),
        first_lag: first_lag.unwrap_or(lag) as f32 / UP as f32,
        last_lag: last_lag as f32 / UP as f32,
        gain_db: 10.0 * (actual_energy / expected_energy.max(1e-30)).log10() as f32,
    }
}

/// Result of [`analyse_tone`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tone {
    /// Level of the tone (median over 100 ms windows), dBFS.
    pub level_db: f64,
    /// Tone power over everything else, overall and in the worst 100 ms window (dB).
    pub purity_db: f64,
    pub worst_purity_db: f64,
    /// Windows in which the tone was more than 3 dB below its usual level: drop-outs.
    pub gaps: usize,
    pub windows: usize,
}

/// Fit a sine of `freq` Hz to `x` in 100 ms windows. Slow phase drift is harmless and not
/// counted; clicks, gaps and distortion are.
pub fn analyse_tone(x: &[f32], freq: f64, rate: f64) -> Option<Tone> {
    let window = (rate / 10.0) as usize;
    let (mut worst, mut total_sig, mut total_err) = (f64::MAX, 0.0f64, 0.0f64);
    let mut levels = Vec::new();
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
        let (mut sig, mut err) = (0.0f64, 0.0f64);
        for (i, &v) in chunk.iter().enumerate() {
            let (s, c) = (2.0 * std::f64::consts::PI * freq * i as f64 / rate).sin_cos();
            let fit = a * s + b * c;
            sig += fit * fit;
            err += (v as f64 - fit) * (v as f64 - fit);
        }
        total_sig += sig;
        total_err += err;
        worst = worst.min(10.0 * (sig / err.max(1e-30)).log10());
        // Peak level of the fitted sine: its mean square times two.
        levels.push(10.0 * (sig / window as f64 * 2.0).max(1e-30).log10());
    }
    if levels.is_empty() {
        return None;
    }
    let mut sorted = levels.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let median = sorted[sorted.len() / 2];
    Some(Tone {
        level_db: median,
        purity_db: 10.0 * (total_sig / total_err.max(1e-30)).log10(),
        worst_purity_db: worst,
        gaps: levels.iter().filter(|&&l| l < median - 3.0).count(),
        windows: levels.len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chirpy(n: usize) -> Vec<f32> {
        // A signal with structure at many lags: a tone whose pitch wanders.
        let mut phase = 0.0f64;
        (0..n)
            .map(|i| {
                let f = 300.0 + 200.0 * (i as f64 / 7000.0).sin() + 90.0 * (i as f64 / 1300.0).cos();
                phase += 2.0 * std::f64::consts::PI * f / 48_000.0;
                (phase.sin() * 0.3 * (0.6 + 0.4 * (i as f64 / 9000.0).sin())) as f32
            })
            .collect()
    }

    #[test]
    fn finds_a_delayed_copy_and_notices_damage() {
        let x = chirpy(48_000 * 3);
        // Delayed by 1234 samples and 6 dB quieter.
        let mut y = vec![0.0f32; 1234];
        y.extend(x.iter().map(|v| v * 0.5));
        let m = compare(&x, &y, 48_000, 1.0);
        assert!(m.matched > 0.99 && m.similarity > 0.999, "{m:?}");
        assert_eq!((m.first_lag, m.last_lag), (1234.0, 1234.0));
        assert!((m.gain_db + 6.02).abs() < 0.05, "{m:?}");

        // A copy that is slowly drifting (200 ppm fast) and lies between the samples.
        let drifting = resample_all(&y, 48_000, 48_010, Quality::Best);
        let m = compare(&x, &drifting, 48_000, 1.0);
        assert!(m.matched > 0.99, "{m:?}");
        assert!((m.first_lag - 1234.0).abs() < 12.0 && m.last_lag > m.first_lag + 20.0, "{m:?}");

        // A second of the copy replaced by silence: a third of the windows is gone.
        let mut broken = y.clone();
        broken[48_000 + 1234..2 * 48_000 + 1234].fill(0.0);
        let m = compare(&x, &broken, 48_000, 1.0);
        assert!(m.matched > 0.6 && m.matched < 0.7, "{m:?}");

        // Something else entirely.
        let other: Vec<f32> = (0..x.len()).map(|i| ((i * 7919 % 1000) as f32 / 1000.0 - 0.5) * 0.2).collect();
        assert!(compare(&x, &other, 48_000, 1.0).matched < 0.05);
    }

    #[test]
    fn measures_a_tone() {
        let tone: Vec<f32> = (0..48_000).map(|i| (2.0 * std::f64::consts::PI * 1000.0 * i as f64 / 48_000.0).sin() as f32 * 0.001).collect();
        let t = analyse_tone(&tone, 1000.0, 48_000.0).unwrap();
        assert!((t.level_db + 60.0).abs() < 0.01, "{t:?}");
        assert!(t.purity_db > 100.0 && t.gaps == 0 && t.windows == 10, "{t:?}");
        let mut gap = tone.clone();
        gap[9600..14_400].fill(0.0);
        let t = analyse_tone(&gap, 1000.0, 48_000.0).unwrap();
        assert_eq!(t.gaps, 1, "{t:?}");
    }
}
