//! Black-box virtual-device audio benchmark harness.
//!
//! Plays test WAV files silently into a virtual playback device (e.g. `CABLE Input`)
//! and records the processed output from a virtual capture device (e.g. `Krisp Microphone`),
//! aligning each captured item to the exact sample so `eval/score.py` and `wer_eval` can
//! score any live virtual microphone head-to-head against Tacet.
//!
//! Usage:
//!   cargo run --release -p tacet-audio --example device_bench -- probe "<play>" "<cap>"
//!   cargo run --release -p tacet-audio --example device_bench -- batch "<play>" "<cap>" <testset> <out_dir> [suites] [max_per_suite]

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{bail, Context, Result};
use tacet_audio::device::DeviceSelector;
use tacet_audio::stream::Stream;
use tacet_core::dsp::resample::{resample_all, Quality};

const FS: u32 = 48_000;

fn read_wav_48k(path: &Path) -> Result<Vec<f32>> {
    let mut r = hound::WavReader::open(path).with_context(|| format!("opening {}", path.display()))?;
    let spec = r.spec();
    let ch = spec.channels as usize;
    let raw: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => r.samples::<f32>().collect::<std::result::Result<Vec<_>, _>>()?,
        hound::SampleFormat::Int => {
            let max = ((1i64 << (spec.bits_per_sample - 1)) as f32).max(1.0);
            r.samples::<i32>().map(|s| s.map(|v| v as f32 / max)).collect::<std::result::Result<Vec<_>, _>>()?
        }
    };
    let mono: Vec<f32> = if ch <= 1 {
        raw
    } else {
        raw.chunks_exact(ch).map(|f| f.iter().sum::<f32>() / ch as f32).collect()
    };
    Ok(if spec.sample_rate == FS { mono } else { resample_all(&mono, spec.sample_rate, FS, Quality::Best) })
}

fn write_wav_48k(path: &Path, samples: &[f32]) -> Result<()> {
    if let Some(p) = path.parent() {
        std::fs::create_dir_all(p)?;
    }
    let spec = hound::WavSpec { channels: 1, sample_rate: FS, bits_per_sample: 32, sample_format: hound::SampleFormat::Float };
    let mut w = hound::WavWriter::create(path, spec)?;
    for &s in samples {
        w.write_sample(s)?;
    }
    w.finalize()?;
    Ok(())
}

fn rms_db(xs: &[f32]) -> f32 {
    if xs.is_empty() {
        return -200.0;
    }
    let p = xs.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>() / xs.len() as f64;
    (10.0 * p.max(1e-20).log10()) as f32
}

/// Play `signal` (48 kHz mono) into `play_name` while recording `cap_name`, returning the
/// 48 kHz mono captured buffer covering `[0 .. signal.len() + tail_pad]`.
fn play_and_record(play_name: &str, cap_name: &str, signal: &[f32], pre_ms: usize, post_ms: usize) -> Result<Vec<f32>> {
    let pre = pre_ms * (FS as usize / 1000);
    let post = post_ms * (FS as usize / 1000);
    let mut to_play = Vec::with_capacity(pre + signal.len() + post);
    to_play.resize(pre, 0.0);
    to_play.extend_from_slice(signal);
    to_play.resize(pre + signal.len() + post, 0.0);

    let play_buf = Arc::new(to_play);
    let play_pos = Arc::new(AtomicUsize::new(0));
    let done = Arc::new(AtomicBool::new(false));
    let cap_buf: Arc<Mutex<Vec<f32>>> = Arc::new(Mutex::new(Vec::with_capacity(play_buf.len() + FS as usize)));
    let cap_rate = Arc::new(AtomicUsize::new(FS as usize));

    let cap_buf_c = cap_buf.clone();
    let cap_rate_c = cap_rate.clone();
    // When routing through VB-CABLE into a third-party virtual mic (e.g. Krisp Microphone),
    // holding a passive shared-mode capture handle on CABLE Output keeps Windows' shared
    // audio mixer (audiodg) actively clocked so VB-CABLE never stalls mid-stream.
    let _cable_keepalive = if play_name.to_ascii_lowercase().contains("cable input")
        && !cap_name.to_ascii_lowercase().contains("cable output")
    {
        Stream::capture(&DeviceSelector::Name("CABLE Output (VB-Audio Virtual Cable)".into()), false, |_| {
            Ok(Box::new(|_: &[f32]| {}))
        })
        .ok()
    } else {
        None
    };
    let _cap = Stream::capture(&DeviceSelector::Name(cap_name.to_string()), false, move |info| {
        cap_rate_c.store(info.sample_rate as usize, Ordering::Relaxed);
        Ok(Box::new(move |samples: &[f32]| {
            if let Ok(mut g) = cap_buf_c.try_lock() {
                g.extend_from_slice(samples);
            }
        }))
    })
    .with_context(|| format!("opening capture device '{cap_name}'"))?;

    // Let capture stream prime cleanly before playback begins.
    std::thread::sleep(Duration::from_millis(120));

    let play_buf_r = play_buf.clone();
    let play_pos_r = play_pos.clone();
    let done_r = done.clone();
    let _play = Stream::render(&DeviceSelector::Name(play_name.to_string()), move |info| {
        let rendered = if info.sample_rate == FS {
            play_buf_r.as_ref().clone()
        } else {
            resample_all(&play_buf_r, FS, info.sample_rate, Quality::Best)
        };
        let total = rendered.len();
        Ok(Box::new(move |out: &mut [f32]| {
            let pos = play_pos_r.load(Ordering::Relaxed);
            if pos >= total {
                out.fill(0.0);
                done_r.store(true, Ordering::Release);
                return;
            }
            let n = out.len().min(total - pos);
            out[..n].copy_from_slice(&rendered[pos..pos + n]);
            out[n..].fill(0.0);
            let next = pos + n;
            play_pos_r.store(next, Ordering::Relaxed);
            if next >= total {
                done_r.store(true, Ordering::Release);
            }
        }))
    })
    .with_context(|| format!("opening playback device '{play_name}'"))?;

    while !done.load(Ordering::Acquire) {
        std::thread::sleep(Duration::from_millis(20));
    }
    // Wait for virtual pipeline latency to flush cleanly.
    std::thread::sleep(Duration::from_millis(250));
    drop(_play);
    drop(_cap);
    drop(_cable_keepalive);

    let raw_cap = cap_buf.lock().unwrap().clone();
    let sr = cap_rate.load(Ordering::Relaxed) as u32;
    Ok(if sr == FS { raw_cap } else { resample_all(&raw_cap, sr, FS, Quality::Best) })
}

/// Find the best alignment offset of `reference` inside `captured` using a two-stage
/// phase-invariant RMS envelope search (immune to neural phase modification or high-pass
/// group delay), followed by fine waveform refinement when phase is preserved.
fn align_extract(reference: &[f32], captured: &[f32]) -> (Vec<f32>, usize, f32) {
    let n = reference.len();
    if captured.len() <= n {
        let mut out = captured.to_vec();
        out.resize(n, 0.0);
        return (out, 0, 0.0);
    }
    let max_lag = captured.len() - n;

    // Stage 1: Phase-invariant 2 ms (96-sample) RMS envelope correlation.
    let hop = 96usize;
    let env = |xs: &[f32]| -> Vec<f64> {
        let mut e: Vec<f64> = xs
            .chunks_exact(hop)
            .map(|c| (c.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>() / hop as f64).sqrt())
            .collect();
        let mean = if e.is_empty() { 0.0 } else { e.iter().sum::<f64>() / e.len() as f64 };
        for v in &mut e {
            *v -= mean;
        }
        e
    };
    let er = env(reference);
    let ec = env(captured);
    let max_env_lag = ec.len().saturating_sub(er.len());
    let er_norm: f64 = er.iter().map(|v| v * v).sum::<f64>().sqrt();
    let mut best_env_lag = 0usize;
    let mut best_env_ncc = f64::NEG_INFINITY;
    for lag in 0..=max_env_lag {
        let mut dot = 0.0f64;
        let mut ec_e = 0.0f64;
        for (a, b) in er.iter().zip(&ec[lag..lag + er.len()]) {
            dot += a * b;
            ec_e += b * b;
        }
        let denom = er_norm * ec_e.sqrt();
        let ncc = if denom > 1e-12 { dot / denom } else { 0.0 };
        if ncc > best_env_ncc {
            best_env_ncc = ncc;
            best_env_lag = lag;
        }
    }

    // Stage 2: Fine waveform refinement +/- 10 ms (480 samples) around the envelope peak.
    let env_sample_lag = (best_env_lag * hop).min(max_lag);
    let lo = env_sample_lag.saturating_sub(480);
    let hi = (env_sample_lag + 480).min(max_lag);
    let ref_e: f64 = reference.iter().map(|v| (*v as f64) * (*v as f64)).sum();
    let mut best_wave_lag = env_sample_lag;
    let mut best_wave_abs_dot = -1.0f64;
    for lag in lo..=hi {
        let mut dot = 0.0f64;
        for (a, b) in reference.iter().zip(&captured[lag..lag + n]) {
            dot += (*a as f64) * (*b as f64);
        }
        if dot.abs() > best_wave_abs_dot {
            best_wave_abs_dot = dot.abs();
            best_wave_lag = lag;
        }
    }
    let cap_e: f64 = captured[best_wave_lag..best_wave_lag + n].iter().map(|v| (*v as f64) * (*v as f64)).sum();
    let wave_ncc = if ref_e > 1e-12 && cap_e > 1e-12 { best_wave_abs_dot / (ref_e * cap_e).sqrt() } else { 0.0 };
    // Prefer sample-exact waveform lag when phase is coherent; otherwise trust the phase-invariant envelope lag.
    let best_lag = if wave_ncc > 0.25 { best_wave_lag } else { env_sample_lag };
    (captured[best_lag..best_lag + n].to_vec(), best_lag, best_env_ncc as f32)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        bail!("Usage: device_bench probe <play> <cap> | batch <play> <cap> <testset> <out_dir> [suites] [max_per_suite]");
    }
    match args[1].as_str() {
        "diag" => {
            let play = &args[2];
            let cap = &args[3];
            let mic = read_wav_48k(Path::new("eval/out/testset/reverb/reverb_000_rt300_d50/mic.wav"))?;
            let tgt = read_wav_48k(Path::new("eval/out/testset/reverb/reverb_000_rt300_d50/target.wav"))?;
            println!("Diag '{play}' -> '{cap}': playing 10.00 s reverb_000_rt300_d50 (no primer)...");
            let captured = play_and_record(play, cap, &mic, 250, 450)?;
            let (aligned, lag, env_ncc) = align_extract(&tgt, &captured);
            println!("Captured {:.2} s | lag={} | env_ncc_vs_clean={:.3} | aligned_out={:.1} dBFS", captured.len() as f32 / FS as f32, lag, env_ncc, rms_db(&aligned));
            for sec in 0..10 {
                let s = sec * FS as usize;
                let e = (s + FS as usize).min(aligned.len());
                println!(
                    "  sec {:2}: mic={:6.1}  tgt={:6.1}  krisp={:6.1} dBFS  peak={:.4}",
                    sec,
                    rms_db(&mic[s..e]),
                    rms_db(&tgt[s..e]),
                    rms_db(&aligned[s..e]),
                    aligned[s..e].iter().fold(0.0f32, |m, v| m.max(v.abs()))
                );
            }
        }
        "probe" => {
            let play = &args[2];
            let cap = &args[3];
            let speech_path = Path::new("crates/tacet-core/tests/assets/talker_a.wav");
            let sig = read_wav_48k(speech_path)?;
            // Use first 2.5 seconds of real speech so voice-activity denoisers pass it cleanly!
            let probe_sig = &sig[..sig.len().min(FS as usize * 5 / 2)];
            println!("Probing '{play}' -> '{cap}' with 2.5 s speech ({:.1} dBFS)...", rms_db(probe_sig));
            let captured = play_and_record(play, cap, probe_sig, 200, 300)?;
            let (aligned, lag, ncc) = align_extract(probe_sig, &captured);
            println!(
                "Captured {:.2} s | overall {:.1} dBFS | aligned {:.1} dBFS | lag={} samples ({:.1} ms incl. 200 ms pre + 120 ms prime) | correlation={:.3}",
                captured.len() as f32 / FS as f32,
                rms_db(&captured),
                rms_db(&aligned),
                lag,
                lag as f32 * 1000.0 / FS as f32,
                ncc
            );
            if ncc > 0.25 && rms_db(&aligned) > -50.0 {
                println!("ROUTE_OK");
            } else {
                println!("ROUTE_NOT_CONNECTED");
            }
        }
        "batch" => {
            if args.len() < 6 {
                bail!("batch requires <play> <cap> <testset> <out_dir> [suites] [max_per_suite]");
            }
            let play = &args[2];
            let cap = &args[3];
            let testset = Path::new(&args[4]);
            let out_dir = Path::new(&args[5]);
            let specs: Vec<String> = args
                .get(6)
                .map(|s| s.split(',').map(str::to_string).collect())
                .unwrap_or_else(|| vec!["clean".into(), "noise".into(), "reverb".into(), "wer".into()]);
            let default_max: usize = args.get(7).and_then(|s| s.parse().ok()).unwrap_or(usize::MAX);

            for spec in &specs {
                let (suite, count_opt, stratified) = match spec.split_once(':') {
                    Some((s, c)) if c.ends_with('s') => (s, c[..c.len() - 1].parse::<usize>().ok(), true),
                    Some((s, c)) => (s, c.parse::<usize>().ok(), false),
                    None => (spec.as_str(), None, false),
                };
                let max_items = count_opt.unwrap_or(default_max);
                let sdir = testset.join(suite);
                if !sdir.is_dir() {
                    continue;
                }
                let mut items: Vec<PathBuf> = std::fs::read_dir(&sdir)?
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| p.join("mic.wav").is_file())
                    .collect();
                items.sort();
                if max_items < items.len() {
                    if stratified {
                        let n = items.len();
                        items = (0..max_items).map(|k| items[k * n / max_items].clone()).collect();
                    } else {
                        items.truncate(max_items);
                    }
                }
                println!("== Suite '{suite}' ({} items, continuous stream) ==", items.len());
                // Load all pending items for this suite into one continuous call-like timeline so
                // virtual mic drivers (like Krisp) never see rapid open/close churn between items.
                let mut pending: Vec<(String, PathBuf, Vec<f32>, Vec<f32>)> = Vec::new();
                for item in &items {
                    let name = item.file_name().unwrap().to_string_lossy().to_string();
                    let out_path = out_dir.join(suite).join(format!("{name}.wav"));
                    if out_path.is_file() {
                        println!("  [cached] {name}");
                        continue;
                    }
                    let mic = read_wav_48k(&item.join("mic.wav"))?;
                    let target = read_wav_48k(&item.join("target.wav")).unwrap_or_else(|_| mic.clone());
                    pending.push((name, out_path, mic, target));
                }
                if pending.is_empty() {
                    continue;
                }

                // Build continuous playback buffer:
                //   [0.5 s silence] [2.0 s speech primer] [1.2 s silence] [item_0] [1.2 s silence] ...
                let primer_full = read_wav_48k(Path::new("crates/tacet-core/tests/assets/talker_a.wav"))?;
                let primer = &primer_full[..primer_full.len().min(FS as usize * 2)];
                let gap = (FS as usize * 8) / 10; // 0.8 s clean gap between items
                let mut timeline: Vec<f32> = Vec::new();
                timeline.resize(FS as usize / 2, 0.0);
                let primer_start = timeline.len();
                timeline.extend_from_slice(primer);
                timeline.resize(timeline.len() + gap, 0.0);

                let mut spans: Vec<(usize, usize)> = Vec::with_capacity(pending.len());
                for (_, _, mic, _) in &pending {
                    let start = timeline.len();
                    timeline.extend_from_slice(mic);
                    spans.push((start, mic.len()));
                    timeline.resize(timeline.len() + gap, 0.0);
                }

                let captured = play_and_record(play, cap, &timeline, 250, 450)?;
                // Lock onto the exact pipeline latency using the speech primer at the front.
                let primer_win_end = (primer_start + primer.len() + FS as usize * 2).min(captured.len());
                let (_, primer_lag, primer_ncc) = align_extract(primer, &captured[..primer_win_end]);
                let global_offset = primer_lag as isize - primer_start as isize;
                println!(
                    "  Stream locked: primer_ncc={:.3} | pipeline_offset={:+} samples ({:.1} ms incl. 250 ms pre + 120 ms prime)",
                    primer_ncc,
                    global_offset,
                    global_offset as f32 * 1000.0 / FS as f32
                );

                let search_pad = (FS as usize * 3) / 10; // +/- 300 ms local drift/jitter window
                for (idx, ((name, out_path, mic, target), &(start, len))) in pending.iter().zip(&spans).enumerate() {
                    let expected = (start as isize + global_offset).max(0) as usize;
                    let win_lo = expected.saturating_sub(search_pad);
                    let win_hi = (expected + len + search_pad).min(captured.len());
                    let slice = if win_lo < win_hi { &captured[win_lo..win_hi] } else { &[] };
                    let (aligned, local_lag, ncc) = align_extract(target, slice);
                    let drift = (win_lo + local_lag) as isize - expected as isize;
                    write_wav_48k(out_path, &aligned)?;
                    println!(
                        "  [{:2}/{}] {:26} | in={:5.1} out={:5.1} dBFS | drift={:+5} smp | env_ncc={:.3}",
                        idx + 1,
                        pending.len(),
                        name,
                        rms_db(mic),
                        rms_db(&aligned),
                        drift,
                        ncc
                    );
                }
                // Let the virtual driver cleanly settle between suites.
                std::thread::sleep(Duration::from_millis(1500));
            }
        }
        other => bail!("unknown mode '{other}' (use 'probe' or 'batch')"),
    }
    Ok(())
}
