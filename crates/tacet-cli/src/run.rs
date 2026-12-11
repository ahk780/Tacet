//! `tacet run`: the live engine without a user interface.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use clap::Args;
use tacet_audio::device::{DeviceSelector, Direction};
use tacet_audio::diagnostics::compare;
use tacet_audio::stream::{CaptureCallback, RenderCallback};
use tacet_audio::{
    list_devices, Engine, EngineConfig, EngineStatus, MicrophoneOutput, RouteState, RouteStatus, Stream, SubstituteSource, Substitutes,
};
use tacet_core::dsp::resample::{resample_all, Quality};
use tacet_core::SAMPLE_RATE;

use crate::PipelineArgs;

#[derive(Args, Clone)]
pub struct RunArgs {
    /// Microphone name (default: the system default microphone).
    #[arg(long)]
    mic: Option<String>,
    /// Use a WAV file in place of the microphone.
    #[arg(long)]
    mic_file: Option<PathBuf>,
    /// Where the cleaned-up microphone goes: `auto` (the first virtual cable), `none`, or
    /// the name of a playback device.
    #[arg(long, default_value = "auto")]
    out: String,
    /// Send silence instead of the voice.
    #[arg(long)]
    muted: bool,
    /// Clean up what apps play: the name of the playback device they are pointed at.
    #[arg(long)]
    speaker_source: Option<String>,
    /// The real loudspeakers or headphones (default: the system default output).
    #[arg(long)]
    speaker_out: Option<String>,
    /// Listen to what the loudspeakers play without changing it.
    #[arg(long)]
    monitor: bool,
    /// Stop after this many seconds (default: run until interrupted).
    #[arg(long)]
    seconds: Option<f32>,
    /// Print the status as JSON, one line per second.
    #[arg(long)]
    json: bool,
    /// With --mic-file and --out <device>: record what reaches the device and compare it
    /// with the same file processed offline.
    #[arg(long, hide = true)]
    verify: bool,
    /// With --speaker-source <cable> and --speaker-out <device>: play this WAV file into the
    /// cable as a call app would, record what reaches the device, and compare it with the same
    /// file processed offline. The microphone is left alone. Add `--gain -60` to keep the
    /// device inaudible: the comparison is digital and does not mind.
    #[arg(long, hide = true)]
    verify_speaker: Option<PathBuf>,
    /// With --verify or --verify-speaker: also keep what was recorded, as a WAV file.
    #[arg(long, hide = true)]
    keep_recording: Option<PathBuf>,
    #[command(flatten)]
    pipeline: PipelineArgs,
}

fn clock(seconds: f64) -> String {
    let s = seconds as u64;
    format!("{}:{:02}", s / 60, s % 60)
}

fn line(name: &str, r: &RouteStatus) -> String {
    let state = match r.state {
        RouteState::Off => return format!("{name}: off"),
        RouteState::Starting => "starting",
        RouteState::Running => "running",
        RouteState::Error => "stopped",
    };
    let mut text = format!("{name}: {state}");
    if let Some(input) = &r.input_device {
        text += &format!(" | {input} -> {}", r.output_device.as_deref().unwrap_or("(nowhere)"));
    }
    if r.state == RouteState::Running {
        text += &format!(
            " | in {:.0} dB, out {:.0} dB, removing {:.0} dB | {} | talk {} of {} | {:.0} ms | cpu {:.1} % | glitches {}",
            r.input_level_db,
            r.output_level_db,
            r.reduction_db,
            if r.speech { "speech" } else { "quiet " },
            clock(r.talk_seconds),
            clock(r.seconds),
            r.latency_ms,
            r.cpu_load * 100.0,
            r.underruns + r.overruns
        );
        if r.output_device.is_some() {
            text += &format!(" | clocks {:+.0} ppm", r.drift_ppm);
        }
        if let Some(e) = &r.echo {
            if let (Some(erl), Some(erle)) = (e.echo_return_loss_db, e.echo_return_loss_enhancement_db) {
                text += &format!(" | echo {erl:.0}+{erle:.0} dB");
            }
        }
    }
    if let Some(message) = &r.message {
        text += &format!(" | {message}");
    }
    text
}

fn print_status(status: &EngineStatus, json: bool) -> Result<()> {
    if json {
        println!("{}", serde_json::to_string(status)?);
    } else {
        println!("{}", line("microphone", &status.microphone));
        if !status.listeners.is_empty() {
            let names: Vec<&str> = status.listeners.iter().map(|a| a.name.as_str()).collect();
            println!("            in use by: {}", names.join(", "));
        }
        if status.speaker.state != RouteState::Off {
            println!("{}", line("speaker   ", &status.speaker));
        }
    }
    Ok(())
}

pub fn run(args: RunArgs) -> Result<()> {
    let mut config = EngineConfig::default();
    config.microphone.pipeline = args.pipeline.config();
    config.microphone.muted = args.muted;
    if let Some(name) = &args.mic {
        config.microphone.device = DeviceSelector::Name(name.clone());
    }
    config.microphone.output = match args.out.as_str() {
        "auto" => MicrophoneOutput::Auto,
        "none" => MicrophoneOutput::None,
        name => MicrophoneOutput::Device(DeviceSelector::Name(name.to_string())),
    };
    if let Some(name) = &args.speaker_source {
        config.speaker.enabled = true;
        config.speaker.source = Some(DeviceSelector::Name(name.clone()));
    }
    if let Some(name) = &args.speaker_out {
        config.speaker.output = DeviceSelector::Name(name.clone());
    }
    config.speaker.monitor = args.monitor;

    let mut substitutes = Substitutes::default();
    let mut file_audio = None;
    if let Some(path) = &args.mic_file {
        let (samples, rate) = crate::read_wav_mono(path)?;
        let samples = resample_all(&samples, rate, SAMPLE_RATE, Quality::Best);
        let mut source = SubstituteSource::new(&path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default(), samples.clone(), SAMPLE_RATE);
        source.repeat = !args.verify;
        substitutes.microphone = Some(source);
        file_audio = Some(samples);
    }
    if args.verify {
        return verify(args, config, substitutes, file_audio);
    }
    if let Some(path) = args.verify_speaker.clone() {
        return verify_speaker(args, config, &path);
    }

    let engine = Engine::start_with(config, substitutes);
    let started = Instant::now();
    loop {
        std::thread::sleep(Duration::from_secs(1));
        print_status(&engine.status(), args.json)?;
        if args.seconds.is_some_and(|s| started.elapsed().as_secs_f32() >= s) {
            return Ok(());
        }
    }
}

/// Play a file through the whole microphone path into a real device and check, by
/// recording that device, that what arrives is what offline processing produces.
fn verify(args: RunArgs, config: EngineConfig, substitutes: Substitutes, file_audio: Option<Vec<f32>>) -> Result<()> {
    let input = file_audio.context("--verify needs --mic-file")?;
    let MicrophoneOutput::Device(selector) = &config.microphone.output else { bail!("--verify needs --out <playback device>") };
    let devices = list_devices()?;
    let device = tacet_audio::device::resolve(&devices, selector, Direction::Render).with_context(|| format!("no playback device matches {:?}", args.out))?;

    let mut offline = args.pipeline.build()?;
    let (expected, _) = crate::run_pipeline(&mut offline, &input, None)?;

    let recorded: Arc<Mutex<Vec<f32>>> = Arc::default();
    let sink = recorded.clone();
    let capture = Stream::capture(&DeviceSelector::Id(device.id.clone()), true, move |_| {
        Ok(Box::new(move |mono: &[f32]| sink.lock().unwrap().extend_from_slice(mono)) as CaptureCallback)
    })?;
    let rate = capture.info().sample_rate;
    let engine = Engine::start_with(config, substitutes);
    let seconds = input.len() as f32 / SAMPLE_RATE as f32 + 2.5;
    let started = Instant::now();
    let mut status = engine.status();
    while started.elapsed().as_secs_f32() < seconds {
        std::thread::sleep(Duration::from_millis(500));
        status = engine.status();
        if started.elapsed().as_secs_f32() % 5.0 < 0.5 {
            print_status(&status, false)?;
        }
    }
    drop(engine);
    if let Some(e) = capture.error() {
        bail!("the recording stopped: {e}");
    }
    drop(capture);
    print_status(&status, false)?;

    let heard = recorded.lock().unwrap().clone();
    if let Some(path) = &args.keep_recording {
        crate::write_wav_mono(path, &heard, rate)?;
    }
    let expected = resample_all(&expected, SAMPLE_RATE, rate, Quality::Best);
    let found = compare(&expected, &heard, rate as usize, 3.0);
    let per_ms = rate as f32 / 1000.0;
    println!(
        "recorded {:.1} s from {}; {:.1} % of {} windows arrived intact (typical similarity {:.4}); delay {:.1} ms at the start, {:.1} ms at the end; level {:+.2} dB",
        heard.len() as f32 / rate as f32,
        device.name,
        found.matched * 100.0,
        found.windows,
        found.similarity,
        found.first_lag / per_ms,
        found.last_lag / per_ms,
        found.gain_db
    );
    let m = &status.microphone;
    if found.matched < 0.95 || found.gain_db.abs() > 1.0 || m.underruns + m.overruns > 2 {
        bail!("the audio did not arrive intact");
    }
    println!("the microphone path works end to end on this device");
    Ok(())
}

/// Play a file into the device call apps are pointed at, let the hearing side clean it up and
/// play it on a real device, and check by recording that device that what arrives is what
/// offline processing produces.
fn verify_speaker(args: RunArgs, mut config: EngineConfig, path: &std::path::Path) -> Result<()> {
    let (samples, file_rate) = crate::read_wav_mono(path)?;
    let input = resample_all(&samples, file_rate, SAMPLE_RATE, Quality::Best);
    let source = config.speaker.source.clone().context("--verify-speaker needs --speaker-source <the cable call apps play into>")?;
    anyhow::ensure!(args.speaker_out.is_some(), "--verify-speaker needs --speaker-out <playback device>");
    config.microphone.enabled = false;
    config.speaker.pipeline = args.pipeline.config();

    let devices = list_devices()?;
    let find = |selector: &DeviceSelector| tacet_audio::device::resolve(&devices, selector, Direction::Render).cloned();
    let cable = find(&source).with_context(|| format!("no playback device matches {:?}", args.speaker_source))?;
    let device = find(&config.speaker.output).with_context(|| format!("no playback device matches {:?}", args.speaker_out))?;
    anyhow::ensure!(cable.id != device.id, "the cable and the device to play on must differ");

    let mut offline = args.pipeline.build()?;
    let (expected, _) = crate::run_pipeline(&mut offline, &input, None)?;

    let recorded: Arc<Mutex<Vec<f32>>> = Arc::default();
    let sink = recorded.clone();
    let capture = Stream::capture(&DeviceSelector::Id(device.id.clone()), true, move |_| {
        Ok(Box::new(move |mono: &[f32]| sink.lock().unwrap().extend_from_slice(mono)) as CaptureCallback)
    })?;
    let rate = capture.info().sample_rate;
    let engine = Engine::start_with(config, Substitutes::default());
    // Give the hearing side a moment to open its devices before the "call" starts.
    std::thread::sleep(Duration::from_millis(2000));

    // The call app: plays the file into the cable, once.
    let to_play = input.clone();
    let player = Stream::render(&DeviceSelector::Id(cable.id.clone()), move |info| {
        let audio = resample_all(&to_play, SAMPLE_RATE, info.sample_rate, Quality::Best);
        let mut at = 0usize;
        Ok(Box::new(move |out: &mut [f32]| {
            for v in out.iter_mut() {
                *v = audio.get(at).copied().unwrap_or(0.0);
                at += 1;
            }
        }) as RenderCallback)
    })?;

    let seconds = input.len() as f32 / SAMPLE_RATE as f32 + 2.5;
    let started = Instant::now();
    let mut status = engine.status();
    while started.elapsed().as_secs_f32() < seconds {
        std::thread::sleep(Duration::from_millis(500));
        status = engine.status();
        if started.elapsed().as_secs_f32() % 5.0 < 0.5 {
            println!("{}", line("speaker   ", &status.speaker));
        }
    }
    drop(player);
    drop(engine);
    if let Some(e) = capture.error() {
        bail!("the recording stopped: {e}");
    }
    drop(capture);
    println!("{}", line("speaker   ", &status.speaker));

    let heard = recorded.lock().unwrap().clone();
    if let Some(path) = &args.keep_recording {
        crate::write_wav_mono(path, &heard, rate)?;
    }
    let expected = resample_all(&expected, SAMPLE_RATE, rate, Quality::Best);
    let found = compare(&expected, &heard, rate as usize, 3.0);
    let per_ms = rate as f32 / 1000.0;
    println!(
        "played {:.1} s into {}; recorded {:.1} s from {}; {:.1} % of {} windows arrived intact (typical similarity {:.4}); delay {:.1} ms at the start, {:.1} ms at the end; level {:+.2} dB",
        input.len() as f32 / SAMPLE_RATE as f32,
        cable.name,
        heard.len() as f32 / rate as f32,
        device.name,
        found.matched * 100.0,
        found.windows,
        found.similarity,
        found.first_lag / per_ms,
        found.last_lag / per_ms,
        found.gain_db
    );
    let r = &status.speaker;
    // Noise cancellation does not repeat itself sample for sample when the same sound reaches
    // it a fraction of a frame earlier or later, as it does through real devices. With it on,
    // "the same" means close; with it off, the comparison is exact.
    let exact = { let p = args.pipeline.config(); !(p.noise_cancellation || p.voice_focus || p.dereverb || p.auto_gain) };
    let alike = if exact { found.matched >= 0.95 } else { found.similarity >= 0.8 };
    if !alike || found.gain_db.abs() > 1.0 || r.underruns + r.overruns > 2 {
        bail!("the audio did not arrive intact");
    }
    println!("the hearing side works end to end on these devices");
    Ok(())
}
