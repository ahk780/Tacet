//! Commands that talk to real audio devices.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{bail, Context, Result};
use tacet_audio::device::{virtual_microphones, DeviceSelector, Direction};
use tacet_audio::stream::{CaptureCallback, RenderCallback};
use tacet_audio::{list_devices, Stream};
use tacet_core::level::{amplitude_to_db, db_to_amplitude};

fn selector(name: Option<String>) -> DeviceSelector {
    name.map_or(DeviceSelector::Default, DeviceSelector::Name)
}

pub fn devices(json: bool) -> Result<()> {
    let devices = list_devices()?;
    if json {
        println!("{}", serde_json::to_string_pretty(&devices)?);
        return Ok(());
    }
    for (direction, title) in [(Direction::Capture, "Microphones and inputs"), (Direction::Render, "Speakers and outputs")] {
        println!("{title}:");
        for d in devices.iter().filter(|d| d.direction == direction) {
            let mut tags = Vec::new();
            if d.is_default {
                tags.push("default".to_string());
            }
            if d.is_default_communications {
                tags.push("default for calls".to_string());
            }
            if let Some(kind) = d.virtual_kind {
                tags.push(format!("virtual: {kind:?}"));
            }
            let tags = if tags.is_empty() { String::new() } else { format!("  [{}]", tags.join(", ")) };
            println!("  {}  ({} Hz, {} ch){tags}", d.name, d.sample_rate, d.channels);
            let apps = tacet_audio::active_apps(&d.id).unwrap_or_default();
            if !apps.is_empty() {
                let names: Vec<&str> = apps.iter().map(|a| a.name.as_str()).collect();
                println!("      in use by: {}", names.join(", "));
            }
        }
    }
    let cables = virtual_microphones(&devices);
    println!();
    if cables.is_empty() {
        println!("No virtual audio cable found. One is needed to offer the cleaned-up microphone to other apps.");
    } else {
        for c in &cables {
            println!("Virtual microphone available: apps record from \"{}\" (Tacet plays into \"{}\").", c.source.name, c.sink.name);
        }
    }
    if let Some(cable) = tacet_audio::device::default_output_cable(&devices) {
        println!();
        println!("Warning: Windows plays all sound into \"{}\", a virtual cable, so nothing is heard and", cable.name);
        println!("everything the computer plays ends up in the virtual microphone. Choose your loudspeakers or");
        println!("headphones as the output in the Windows sound settings (unless you set this up on purpose).");
    }
    Ok(())
}

pub fn meter(device: Option<String>, seconds: f32) -> Result<()> {
    #[derive(Default)]
    struct Stats {
        peak: f32,
        sum: f64,
        samples: u64,
    }
    let stats = Arc::new(Mutex::new(Stats::default()));
    let sink = stats.clone();
    let stream = Stream::capture(&selector(device), false, move |_| {
        Ok(Box::new(move |mono: &[f32]| {
            let mut s = sink.lock().unwrap();
            for &v in mono {
                s.peak = s.peak.max(v.abs());
                s.sum += (v * v) as f64;
            }
            s.samples += mono.len() as u64;
        }) as CaptureCallback)
    })?;
    let info = stream.info().clone();
    println!("{} ({} Hz, {} ch, period {} frames)", info.device_name, info.sample_rate, info.channels, info.period_frames);
    let steps = (seconds * 2.0).ceil().max(1.0) as usize;
    for _ in 0..steps {
        std::thread::sleep(Duration::from_millis(500));
        let mut s = stats.lock().unwrap();
        let rms = if s.samples > 0 { (s.sum / s.samples as f64).sqrt() as f32 } else { 0.0 };
        println!("  level {:6.1} dBFS   peak {:6.1} dBFS   ({} samples)", amplitude_to_db(rms), amplitude_to_db(s.peak), s.samples);
        *s = Stats::default();
        if let Some(e) = stream.error() {
            bail!("the stream stopped: {e}");
        }
    }
    Ok(())
}

pub fn loopback_test(device: Option<String>, seconds: f32, level_db: f32) -> Result<()> {
    const FREQ: f64 = 1000.0;
    let selector = selector(device);
    let recorded: Arc<Mutex<Vec<f32>>> = Arc::new(Mutex::new(Vec::new()));
    let sink = recorded.clone();
    // Record first, so that nothing of the tone is missed.
    let capture =
        Stream::capture(&selector, true, move |_| Ok(Box::new(move |mono: &[f32]| sink.lock().unwrap().extend_from_slice(mono)) as CaptureCallback))?;
    let amplitude = db_to_amplitude(level_db);
    let render = Stream::render(&selector, move |info| {
        let step = 2.0 * std::f64::consts::PI * FREQ / info.sample_rate as f64;
        let mut phase = 0.0f64;
        Ok(Box::new(move |out: &mut [f32]| {
            for v in out.iter_mut() {
                *v = amplitude * phase.sin() as f32;
                phase = (phase + step) % (2.0 * std::f64::consts::PI);
            }
        }) as RenderCallback)
    })?;
    let (r, c) = (render.info().clone(), capture.info().clone());
    println!("playing a {FREQ} Hz tone at {level_db} dBFS on {} ({} Hz, {} ch, buffer {} frames)", r.device_name, r.sample_rate, r.channels, r.buffer_frames);
    std::thread::sleep(Duration::from_secs_f32(seconds));
    let (render_error, capture_error) = (render.error(), capture.error());
    drop(render);
    drop(capture);
    if let Some(e) = render_error.or(capture_error) {
        bail!("a stream stopped: {e}");
    }
    let x = recorded.lock().unwrap().clone();
    let rate = c.sample_rate as f64;
    println!("recorded {:.2} s by loopback ({} samples at {} Hz)", x.len() as f64 / rate, x.len(), c.sample_rate);
    if (x.len() as f64) < 0.8 * seconds as f64 * rate {
        bail!("too little audio came back");
    }
    // Skip the start-up, then fit the tone in 100 ms windows.
    let window = (rate / 10.0) as usize;
    let tone = tacet_audio::diagnostics::analyse_tone(&x[window * 5..], FREQ, rate).context("too little audio came back")?;
    println!(
        "tone came back at {:.1} dBFS (sent {level_db} dBFS); purity {:.1} dB overall, {:.1} dB in the worst 100 ms; {} of {} windows with drop-outs",
        tone.level_db, tone.purity_db, tone.worst_purity_db, tone.gaps, tone.windows
    );
    if tone.gaps > 0 || (tone.level_db - level_db as f64).abs() > 3.0 {
        bail!("the tone did not come back intact");
    }
    println!("playback and loopback recording work");
    Ok(())
}
