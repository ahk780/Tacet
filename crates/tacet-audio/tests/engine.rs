//! The live engine, end to end, in real time. Stand-ins replace the audio devices, so these
//! tests run anywhere; `tacet selftest` repeats the important ones on real hardware.

#[path = "../../tacet-core/tests/common/mod.rs"]
mod common;

use std::sync::Mutex;
use std::time::{Duration, Instant};

use common::*;
use tacet_audio::diagnostics::compare;
use tacet_audio::{Engine, EngineConfig, EngineStatus, RouteState, Substitutes, SubstituteSink, SubstituteSource, TapSource};
use tacet_core::dsp::resample::{resample_all, Quality};
use tacet_core::pipeline::{PipelineConfig, VoicePipeline};

/// The tests are about timing: run them one at a time.
static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

fn exclusive() -> std::sync::MutexGuard<'static, ()> {
    ONE_AT_A_TIME.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Poll the engine for `seconds`, returning the last status.
fn watch(engine: &Engine, seconds: f32) -> EngineStatus {
    let end = Instant::now() + Duration::from_secs_f32(seconds);
    let mut status = engine.status();
    while Instant::now() < end {
        std::thread::sleep(Duration::from_millis(50));
        status = engine.status();
    }
    status
}

fn wait_for(engine: &Engine, seconds: f32, mut done: impl FnMut(&EngineStatus) -> bool) -> EngineStatus {
    let end = Instant::now() + Duration::from_secs_f32(seconds);
    loop {
        let status = engine.status();
        if done(&status) || Instant::now() > end {
            return status;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

fn noisy_speech() -> Vec<f32> {
    let voice = at_level(&speech("talker_a.wav"), -26.0);
    let lead = silence(1.0);
    let clean = concat(&[&lead, &voice, &silence(0.5)]);
    add(&clean, &pink_noise(clean.len(), -42.0, 7))
}

#[test]
fn microphone_route_cleans_speech_in_real_time() {
    let _guard = exclusive();
    let input = noisy_speech();
    let seconds = input.len() as f32 / FS as f32;
    let mut offline = VoicePipeline::new(PipelineConfig::default()).unwrap();
    let latency = offline.latency_samples();
    let (expected, infos) = run(&mut offline, &input, None);
    let expected_talk = infos.iter().filter(|i| i.speech).count() as f64 * 0.01;

    // A microphone whose clock runs fast and a cable whose clock runs slow.
    let mut source = SubstituteSource::new("test microphone", input.clone(), 48_000);
    source.clock_ppm = 150.0;
    let mut sink = SubstituteSink::new("test cable", 48_000);
    sink.clock_ppm = -150.0;
    let substitutes = Substitutes { microphone: Some(source), virtual_microphone: Some(sink.clone()), ..Default::default() };

    // Start switched off, attach the taps, then switch on: the taps see everything.
    let mut config = EngineConfig::default();
    config.microphone.enabled = false;
    let engine = Engine::start_with(config.clone(), substitutes);
    let mut raw = engine.open_tap(TapSource::MicrophoneRaw, 60.0);
    let mut processed = engine.open_tap(TapSource::MicrophoneProcessed, 60.0);
    assert_eq!(engine.status().microphone.state, RouteState::Off);
    config.microphone.enabled = true;
    engine.set_config(config);
    let status = wait_for(&engine, 20.0, |s| s.microphone.state == RouteState::Running);
    assert_eq!(status.microphone.state, RouteState::Running, "{:?}", status.microphone);
    let status = watch(&engine, seconds + 1.0);
    drop(engine);

    let m = &status.microphone;
    println!(
        "latency {:.1} ms, cpu {:.1} %, underruns {}, overruns {}, talk {:.2} s of {:.2} s (offline: {expected_talk:.2} s)",
        m.latency_ms,
        m.cpu_load * 100.0,
        m.underruns,
        m.overruns,
        m.talk_seconds,
        m.seconds
    );
    assert_eq!(m.input_device.as_deref(), Some("test microphone"));
    assert_eq!(m.output_device.as_deref(), Some("test cable"));
    assert!(m.processing);
    assert!((50.0..90.0).contains(&m.latency_ms), "latency {} ms", m.latency_ms);
    assert!(m.cpu_load > 0.0 && m.cpu_load < 0.8, "cpu load {}", m.cpu_load);
    assert!(m.underruns <= 2 && m.overruns == 0, "glitches: {} underruns, {} overruns", m.underruns, m.overruns);
    assert!(m.seconds > seconds as f64, "processed only {} s", m.seconds);
    assert!((m.talk_seconds - expected_talk).abs() < 0.05, "talk time {} s, offline {expected_talk} s", m.talk_seconds);

    // The taps are loss-free: the raw one is the input, the processed one is exactly what
    // the pipeline produces offline.
    let (mut raw_audio, mut processed_audio) = (Vec::new(), Vec::new());
    raw.read(&mut raw_audio);
    processed.read(&mut processed_audio);
    assert_eq!((raw.dropped_samples(), processed.dropped_samples()), (0, 0));
    assert!(raw_audio.len() >= input.len());
    assert!(raw_audio[..input.len()] == input[..], "the raw tap differs from the microphone signal");
    let produced = &processed_audio[latency..latency + expected.len()];
    let worst = produced.iter().zip(&expected).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    println!("largest difference between live and offline processing: {worst:e}");
    assert!(worst < 1e-5, "live processing differs from offline processing by {worst}");

    // What reached the virtual cable is the same audio, re-clocked.
    let heard = sink.snapshot();
    let found = compare(&expected, &heard, FS, 2.0);
    println!(
        "cable: {:.1} % of windows matched, delay {:.1} ms -> {:.1} ms, level {:+.2} dB",
        found.matched * 100.0,
        found.first_lag / 48.0,
        found.last_lag / 48.0,
        found.gain_db
    );
    assert!(found.matched > 0.95, "only {:.0} % of the audio arrived intact", found.matched * 100.0);
    assert!(found.gain_db.abs() < 0.5);
    // 300 ppm between the two clocks over this clip is a few milliseconds; the link must
    // absorb it rather than let the delay run away.
    assert!((found.last_lag - found.first_lag).abs() < 480.0, "delay drifted from {} to {} samples", found.first_lag, found.last_lag);

    // And the noise is gone: the second before the voice starts.
    let noise_in = level_db(&input[at(0.3)..at(0.9)]);
    let lag = found.first_lag as usize;
    let noise_out = level_db(&heard[at(0.3) + lag..at(0.9) + lag]);
    println!("noise {noise_in:.1} dBFS -> {noise_out:.1} dBFS");
    assert!(noise_out < noise_in - 25.0);
}

#[test]
fn speaker_route_converts_rates_and_monitor_listens() {
    let _guard = exclusive();
    // The other side of a call, played by an app into a 44.1 kHz device; the real
    // loudspeakers run at 44.1 kHz too, so both ends are converted.
    let voice = at_level(&speech("talker_b.wav"), -26.0);
    let voice_441 = resample_all(&voice, 48_000, 44_100, Quality::Best);
    let source = SubstituteSource { block: 441, ..SubstituteSource::new("test app audio", voice_441.clone(), 44_100) };
    let sink = SubstituteSink { block: 441, ..SubstituteSink::new("test loudspeakers", 44_100) };
    let substitutes = Substitutes { speaker_source: Some(source), loudspeakers: Some(sink.clone()), ..Default::default() };

    let mut config = EngineConfig::default();
    config.microphone.enabled = false;
    config.speaker.enabled = true;
    config.speaker.pipeline = PipelineConfig::bypass();
    let engine = Engine::start_with(config, substitutes.clone());
    let status = wait_for(&engine, 20.0, |s| s.speaker.state == RouteState::Running);
    assert_eq!(status.speaker.state, RouteState::Running, "{:?}", status.speaker);
    assert_eq!(status.microphone.state, RouteState::Off);
    let status = watch(&engine, voice.len() as f32 / FS as f32 + 1.0);
    drop(engine);
    let s = &status.speaker;
    assert_eq!(s.input_device.as_deref(), Some("test app audio"));
    assert_eq!(s.output_device.as_deref(), Some("test loudspeakers"));
    assert!(s.underruns <= 2 && s.overruns == 0, "glitches: {} underruns, {} overruns", s.underruns, s.overruns);
    let heard = sink.snapshot();
    let found = compare(&voice_441, &heard, 44_100, 2.0);
    println!("loudspeakers: {:.1} % matched, delay {:.1} ms, level {:+.2} dB", found.matched * 100.0, found.first_lag / 44.1, found.gain_db);
    assert!(found.matched > 0.95, "only {:.0} % of the audio arrived intact", found.matched * 100.0);
    assert!(found.gain_db.abs() < 0.5);

    // Monitoring: the direction is off, but the far side can still be recorded.
    let mut config = EngineConfig::default();
    config.microphone.enabled = false;
    config.speaker.monitor = true;
    let quiet = SubstituteSink::new("unused", 48_000);
    let engine = Engine::start_with(config, Substitutes { loudspeakers: Some(quiet.clone()), ..substitutes });
    let mut tap = engine.open_tap(TapSource::SpeakerRaw, 30.0);
    let status = wait_for(&engine, 20.0, |s| s.speaker.state == RouteState::Running);
    assert_eq!(status.speaker.state, RouteState::Running, "{:?}", status.speaker);
    let status = watch(&engine, 2.0);
    drop(engine);
    assert!(!status.speaker.processing);
    assert!(status.speaker.output_device.is_none());
    assert!(quiet.snapshot().is_empty(), "monitoring must not play anything");
    let mut recorded = Vec::new();
    tap.read(&mut recorded);
    assert!(recorded.len() > FS, "recorded only {} samples", recorded.len());
    assert!(level_db(&recorded) > -50.0);
}

#[test]
fn settings_mute_and_statistics_change_while_running() {
    let _guard = exclusive();
    let noise = pink_noise(FS, -30.0, 3);
    let source = SubstituteSource { repeat: true, ..SubstituteSource::new("test microphone", noise, 48_000) };
    let sink = SubstituteSink::new("test cable", 48_000);
    let mut config = EngineConfig::default();
    config.microphone.pipeline = PipelineConfig::bypass();
    let engine = Engine::start_with(config.clone(), Substitutes { microphone: Some(source), virtual_microphone: Some(sink.clone()), ..Default::default() });
    let status = wait_for(&engine, 20.0, |s| s.microphone.state == RouteState::Running && s.microphone.output_device.is_some());
    assert_eq!(status.microphone.state, RouteState::Running, "{:?}", status.microphone);

    // The level of what arrived during the last 300 ms.
    let tail = |sink: &SubstituteSink| {
        let heard = sink.snapshot();
        level_db(&heard[heard.len().saturating_sub(FS * 3 / 10)..])
    };
    let status = watch(&engine, 1.0);
    let plain = tail(&sink);
    assert!((plain + 30.0).abs() < 1.5, "bypassed level {plain} dBFS");
    assert!((status.microphone.input_level_db + 30.0).abs() < 3.0, "input meter {}", status.microphone.input_level_db);
    assert!(status.microphone.input_peak_db > -30.0 && status.microphone.input_peak_db < -10.0);

    // A setting of the pipeline, changed during the call.
    config.microphone.pipeline.output_gain_db = -20.0;
    engine.set_config(config.clone());
    watch(&engine, 0.8);
    let quieter = tail(&sink);
    assert!((quieter - (plain - 20.0)).abs() < 1.0, "{plain} -> {quieter} dBFS");

    // Mute.
    config.microphone.muted = true;
    engine.set_config(config.clone());
    let status = watch(&engine, 0.8);
    assert!(tail(&sink) < -120.0, "muted level {} dBFS", tail(&sink));
    assert!(status.microphone.input_level_db > -40.0, "the input meter keeps working while muted");
    assert!(status.microphone.output_level_db < -120.0, "the output meter shows the silence: {}", status.microphone.output_level_db);
    config.microphone.muted = false;
    engine.set_config(config.clone());
    watch(&engine, 0.8);
    assert!((tail(&sink) - quieter).abs() < 1.0);

    // Statistics restart on request.
    let before = engine.status().microphone.seconds;
    assert!(before > 3.0);
    engine.reset_stats();
    let status = watch(&engine, 0.5);
    assert!(status.microphone.seconds < 1.0, "{} s after the reset", status.microphone.seconds);

    // Switching the direction off and on again.
    config.microphone.enabled = false;
    engine.set_config(config.clone());
    let status = wait_for(&engine, 5.0, |s| s.microphone.state == RouteState::Off);
    assert_eq!(status.microphone.state, RouteState::Off);
    let len = sink.snapshot().len();
    watch(&engine, 0.3);
    assert_eq!(sink.snapshot().len(), len, "nothing is played while switched off");
    config.microphone.enabled = true;
    engine.set_config(config);
    let status = wait_for(&engine, 20.0, |s| s.microphone.state == RouteState::Running);
    assert_eq!(status.microphone.state, RouteState::Running);
}

#[test]
fn echo_is_cancelled_with_a_live_reference() {
    let _guard = exclusive();
    // The far side talks first (only its echo reaches the microphone), then the user.
    let far = at_level(&speech("talker_b.wav"), -22.0);
    let near = at_level(&speech("talker_a.wav"), -26.0);
    let room = room_response(60.0, 0.25, 6.0, 11);
    let echo = scaled(&convolve(&far, &room), -8.0);
    let pause = silence(0.5);
    let near_start = far.len() + pause.len();
    let mut microphone = concat(&[&echo, &pause, &near, &silence(0.5)]);
    let floor = pink_noise(microphone.len(), -65.0, 5);
    microphone.iter_mut().zip(&floor).for_each(|(m, n)| *m += n);
    let seconds = microphone.len() as f32 / FS as f32;

    let substitutes = Substitutes {
        microphone: Some(SubstituteSource::new("test microphone", microphone.clone(), 48_000)),
        loudspeaker_loopback: Some(SubstituteSource::new("test loudspeakers", far.clone(), 48_000)),
        ..Default::default()
    };
    let mut config = EngineConfig::default();
    config.microphone.enabled = false;
    config.microphone.output = tacet_audio::MicrophoneOutput::None;
    config.microphone.pipeline.echo_cancellation = true;
    let engine = Engine::start_with(config.clone(), substitutes);
    let mut processed = engine.open_tap(TapSource::MicrophoneProcessed, 60.0);
    config.microphone.enabled = true;
    engine.set_config(config);
    let status = wait_for(&engine, 20.0, |s| s.microphone.state == RouteState::Running);
    assert_eq!(status.microphone.state, RouteState::Running, "{:?}", status.microphone);
    let status = watch(&engine, seconds + 0.5);
    drop(engine);
    let mut out = Vec::new();
    processed.read(&mut out);
    let delay = (status.microphone.latency_ms * 48.0) as usize;
    println!("echo statistics: {:?}; reported latency {:.1} ms", status.microphone.echo, status.microphone.latency_ms);
    assert!(status.microphone.echo.is_some());

    // Echo while only the far side talks, once the canceller has had two seconds.
    let echo_in = level_db(&microphone[at(2.0)..far.len()]);
    let echo_out = level_db(&out[at(2.0) + delay..far.len() + delay]);
    // The user's voice afterwards.
    let near_in = active_level_db(&microphone[near_start..near_start + near.len()]);
    let near_out = active_level_db(&out[near_start + delay..near_start + near.len() + delay]);
    println!("echo {echo_in:.1} -> {echo_out:.1} dBFS ({:.1} dB less); near voice {near_in:.1} -> {near_out:.1} dBFS", echo_in - echo_out);
    assert!(echo_in - echo_out > 30.0, "echo reduced by only {:.1} dB", echo_in - echo_out);
    assert!((near_out - near_in).abs() < 3.0, "near voice changed by {:.1} dB", near_out - near_in);
}

#[test]
fn problems_are_reported_and_survived() {
    let _guard = exclusive();
    // A microphone that cannot be opened.
    let broken = SubstituteSource { sample_rate: 0, ..SubstituteSource::new("broken microphone", vec![0.0; 480], 48_000) };
    let sink = SubstituteSink::new("test cable", 48_000);
    let engine = Engine::start_with(EngineConfig::default(), Substitutes { microphone: Some(broken), virtual_microphone: Some(sink), ..Default::default() });
    let status = wait_for(&engine, 10.0, |s| s.microphone.message.is_some());
    let message = status.microphone.message.clone().unwrap_or_default();
    assert!(message.contains("Cannot open the microphone"), "message: {message:?}");
    assert_ne!(status.microphone.state, RouteState::Running);
    // It keeps trying without falling over, and stops cleanly.
    let status = watch(&engine, 2.0);
    assert_ne!(status.microphone.state, RouteState::Running);
    drop(engine);
}

#[test]
fn speech_can_be_put_into_the_microphone_output() {
    let _guard = exclusive();
    // The user "speaks" noise at -30 dBFS; the interpreter's "voice" is a tone at -15 dBFS.
    let noise = pink_noise(FS, -30.0, 5);
    let source = SubstituteSource { repeat: true, ..SubstituteSource::new("test microphone", noise, 48_000) };
    let sink = SubstituteSink::new("test cable", 48_000);
    let mut config = EngineConfig::default();
    config.microphone.pipeline = PipelineConfig::bypass();
    let engine = Engine::start_with(config.clone(), Substitutes { microphone: Some(source), virtual_microphone: Some(sink.clone()), ..Default::default() });
    let status = wait_for(&engine, 20.0, |s| s.microphone.state == RouteState::Running && s.microphone.output_device.is_some());
    assert_eq!(status.microphone.state, RouteState::Running, "{:?}", status.microphone);
    let mut tap = engine.open_tap(TapSource::MicrophoneProcessed, 60.0);
    let tone = |seconds: f32| -> Vec<f32> {
        (0..(seconds * FS as f32) as usize).map(|i| 0.25 * (2.0 * std::f32::consts::PI * 1000.0 * i as f32 / FS as f32).sin()).collect()
    };
    let tail = |sink: &SubstituteSink| {
        let heard = sink.snapshot();
        level_db(&heard[heard.len().saturating_sub(FS * 3 / 10)..])
    };
    watch(&engine, 1.0);
    assert!((tail(&sink) + 30.0).abs() < 1.5, "the voice alone: {} dBFS", tail(&sink));

    // On top of the voice.
    let speech = tone(1.5);
    assert_eq!(engine.inject(&speech), speech.len());
    assert!(engine.inject_waiting_seconds() > 1.0);
    watch(&engine, 1.0);
    let both = tail(&sink);
    assert!((both + 14.9).abs() < 1.0, "voice and interpreter together: {both} dBFS");
    watch(&engine, 1.2);
    assert_eq!(engine.inject_waiting_seconds(), 0.0);
    assert!((tail(&sink) + 30.0).abs() < 1.5, "after the speech: {} dBFS", tail(&sink));

    // In place of the voice.
    engine.withhold_voice(true);
    watch(&engine, 0.8);
    assert!(tail(&sink) < -100.0, "the voice is withheld: {} dBFS", tail(&sink));
    engine.inject(&tone(1.5));
    watch(&engine, 1.0);
    let alone = tail(&sink);
    assert!((alone + 15.05).abs() < 0.7, "the interpreter alone: {alone} dBFS");

    // Whoever listens on the tap heard the voice all along, and never the interpreter.
    let mut heard = Vec::new();
    tap.read(&mut heard);
    assert!(heard.len() > FS * 4, "{} samples on the tap", heard.len());
    for second in heard.chunks(FS).filter(|c| c.len() == FS) {
        assert!((level_db(second) + 30.0).abs() < 1.5, "on the tap: {} dBFS", level_db(second));
    }

    // Speech that is no longer wanted can be dropped.
    watch(&engine, 1.0);
    engine.inject(&tone(20.0));
    watch(&engine, 0.5);
    assert!(tail(&sink) > -20.0);
    engine.clear_inject();
    assert_eq!(engine.inject_waiting_seconds(), 0.0);
    watch(&engine, 0.8);
    assert!(tail(&sink) < -100.0, "after dropping the speech: {} dBFS", tail(&sink));
    // No more than half a minute can wait.
    let accepted = engine.inject(&tone(40.0));
    assert!(accepted >= FS * 29 && accepted <= FS * 31, "{accepted} samples accepted");
    engine.clear_inject();

    // Muted means silent, whoever is speaking.
    engine.withhold_voice(false);
    config.microphone.muted = true;
    engine.set_config(config.clone());
    watch(&engine, 0.8);
    engine.inject(&tone(1.0));
    watch(&engine, 0.6);
    assert!(tail(&sink) < -100.0, "muted: {} dBFS", tail(&sink));
    config.microphone.muted = false;
    engine.set_config(config.clone());
    watch(&engine, 1.5);
    assert!((tail(&sink) + 30.0).abs() < 1.5, "the voice is back: {} dBFS", tail(&sink));

    // Reopening the microphone stream (disable -> re-enable, simulating a device switch or
    // reconnect) must keep the interpreter injector attached.
    config.microphone.enabled = false;
    engine.set_config(config.clone());
    wait_for(&engine, 5.0, |s| s.microphone.state == RouteState::Off);
    config.microphone.enabled = true;
    engine.set_config(config);
    wait_for(&engine, 15.0, |s| s.microphone.state == RouteState::Running && s.microphone.output_device.is_some());
    engine.inject(&tone(1.5));
    watch(&engine, 0.9);
    assert!(tail(&sink) > -18.0, "injector lost after microphone stream reopened: {} dBFS", tail(&sink));
}

#[test]
fn speaking_while_muted_and_clipping_alerts_work() {
    let _guard = exclusive();
    // 1. Speech while muted must raise `speaking_while_muted`, and unmuting clears it immediately.
    let talk = at_level(&speech("talker_a.wav"), -24.0);
    let source = SubstituteSource { repeat: true, ..SubstituteSource::new("talk mic", talk, 48_000) };
    let sink = SubstituteSink::new("alert cable", 48_000);
    let mut config = EngineConfig::default();
    config.microphone.muted = true;
    let engine = Engine::start_with(
        config.clone(),
        Substitutes { microphone: Some(source), virtual_microphone: Some(sink), ..Default::default() },
    );
    let alerted = wait_for(&engine, 10.0, |s| s.microphone.speaking_while_muted);
    assert!(alerted.microphone.speaking_while_muted, "expected speaking_while_muted alert on speech");
    assert!(!alerted.microphone.clipping, "normal -24 dBFS speech should not clip");
    config.microphone.muted = false;
    engine.set_config(config);
    let cleared = wait_for(&engine, 3.0, |s| !s.microphone.speaking_while_muted);
    assert!(!cleared.microphone.speaking_while_muted, "unmuting must clear speaking_while_muted");
    drop(engine);

    // 2. Stationary background noise while muted must NOT trigger false speaking_while_muted alerts,
    //    while hot full-scale clipping (> -0.5 dBFS) must raise `clipping`.
    let noise_only = pink_noise(FS, -38.0, 11);
    let noise_src = SubstituteSource { repeat: true, ..SubstituteSource::new("noisy mic", noise_only, 48_000) };
    let mut cfg_noise = EngineConfig::default();
    cfg_noise.microphone.muted = true;
    let engine2 = Engine::start_with(cfg_noise, Substitutes { microphone: Some(noise_src), ..Default::default() });
    wait_for(&engine2, 10.0, |s| s.microphone.state == RouteState::Running);
    let st = watch(&engine2, 1.5);
    assert!(!st.microphone.speaking_while_muted, "stationary noise falsely triggered speaking_while_muted");
    drop(engine2);

    let hot: Vec<f32> = (0..FS).map(|i| 0.99 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / FS as f32).sin()).collect();
    let hot_src = SubstituteSource { repeat: true, ..SubstituteSource::new("clipping mic", hot, 48_000) };
    let mut cfg_clip = EngineConfig::default();
    cfg_clip.microphone.pipeline = PipelineConfig::bypass();
    let engine3 = Engine::start_with(cfg_clip, Substitutes { microphone: Some(hot_src), ..Default::default() });
    let clipped = wait_for(&engine3, 10.0, |s| s.microphone.clipping);
    assert!(clipped.microphone.clipping, "full-scale > -0.5 dBFS input did not flag clipping");
}
