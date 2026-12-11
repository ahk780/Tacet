//! Multi-device matrix & chaos stress tests for `tacet-audio`.
//!
//! Exercises the real live `Engine` across Bluetooth HFP (8/16 kHz), consumer (44.1/48 kHz),
//! and studio (96/192 kHz) sample rates, mismatched clocks, odd block sizes, NaN driver bursts,
//! sleep/wake bursts, and rapid live settings changes.

use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use tacet_audio::device::{classify, DeviceInfo, DeviceSelector, Direction, VirtualKind};
use tacet_audio::link::{link, LinkOptions};
use tacet_audio::{Engine, EngineConfig, RouteState, SubstituteSink, SubstituteSource, Substitutes};
use tacet_core::dsp::resample::{resample_all, Quality};
use tacet_core::pipeline::PipelinePreset;

fn wait_until(timeout: Duration, mut check: impl FnMut() -> bool) -> bool {
    let start = Instant::now();
    while start.elapsed() < timeout {
        if check() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(25));
    }
    false
}

fn speech_wave(sample_rate: u32, _seconds: f32) -> Vec<f32> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../tacet-core/tests/assets/talker_a.wav");
    let mut reader = hound::WavReader::open(path).expect("talker_a.wav");
    let rate = reader.spec().sample_rate;
    let raw: Vec<f32> = reader.samples::<i16>().map(|s| s.unwrap() as f32 / 32768.0).collect();
    // Skip the leading 0.5 s of silence in talker_a.wav so speech starts immediately.
    let start = (rate as usize / 2).min(raw.len());
    resample_all(&raw[start..], rate, sample_rate, Quality::Best)
}

#[test]
fn engine_handles_bluetooth_consumer_and_studio_device_matrix() {
    // (label, preset, mic_rate, mic_block, out_rate, out_block, mic_ppm, out_ppm)
    let cases = [
        ("Bluetooth HFP 8k -> 48k (DPDFNet2)", PipelinePreset::Balanced, 8_000u32, 160usize, 48_000u32, 480usize, 250.0, -150.0),
        ("Bluetooth HFP 8k -> 48k (DFN3)", PipelinePreset::LowLatency, 8_000, 160, 48_000, 480, -200.0, 200.0),
        ("Bluetooth Wideband 16k -> 44.1k", PipelinePreset::Balanced, 16_000, 320, 44_100, 441, -300.0, 200.0),
        ("Consumer 44.1k -> 48k", PipelinePreset::Balanced, 44_100, 441, 48_000, 480, 180.0, -180.0),
        ("Studio 96k -> 48k", PipelinePreset::Balanced, 96_000, 1024, 48_000, 480, -250.0, 250.0),
        ("Hi-Res 48k -> 192k", PipelinePreset::LowLatency, 48_000, 480, 192_000, 1920, 200.0, -200.0),
    ];

    for (label, preset, in_rate, in_block, out_rate, out_block, in_ppm, out_ppm) in cases {
        let mut sink = SubstituteSink::new(&format!("{label} out"), out_rate);
        sink.block = out_block;
        sink.clock_ppm = out_ppm;
        let mut mic = SubstituteSource::new(&format!("{label} mic"), speech_wave(in_rate, 3.0), in_rate);
        mic.block = in_block;
        mic.clock_ppm = in_ppm;
        mic.repeat = true;
        let mut cfg = EngineConfig::default();
        cfg.microphone.pipeline = tacet_core::pipeline::PipelineConfig::from_preset(preset);
        let engine = Engine::start_with(
            cfg,
            Substitutes { microphone: Some(mic), virtual_microphone: Some(sink.clone()), ..Default::default() },
        );

        let started = wait_until(Duration::from_secs(5), || {
            let st = engine.status();
            st.microphone.state == RouteState::Running && st.microphone.seconds >= 0.70
        });
        assert!(started, "{label}: engine did not reach Running state cleanly");

        let out = sink.snapshot();
        drop(engine);
        assert!(out.len() > out_rate as usize / 3, "{label}: too few output samples ({})", out.len());
        assert!(out.iter().all(|x| x.is_finite()), "{label}: non-finite output sample");
        let rms = (out.iter().map(|x| x * x).sum::<f32>() / out.len() as f32).sqrt();
        assert!(rms > 0.01, "{label}: output signal vanished (rms={rms})");
    }
}

#[test]
fn engine_survives_nan_driver_glitches_and_rapid_live_toggles() {
    let mut bad = speech_wave(48_000, 2.0);
    // Inject driver NaN / Inf / +50.0 spikes right in the first half-second.
    for i in 4800..5200 {
        bad[i] = match i % 4 {
            0 => f32::NAN,
            1 => f32::INFINITY,
            2 => f32::NEG_INFINITY,
            _ => 50.0,
        };
    }
    let sink = SubstituteSink::new("clean out", 48_000);
    let mut mic = SubstituteSource::new("glitchy usb mic", bad, 48_000);
    mic.repeat = true;
    let mut cfg = EngineConfig::default();
    cfg.microphone.pipeline = tacet_core::pipeline::PipelineConfig::from_preset(PipelinePreset::StudioVoice);
    let engine = Engine::start_with(
        cfg.clone(),
        Substitutes { microphone: Some(mic), virtual_microphone: Some(sink.clone()), ..Default::default() },
    );

    assert!(wait_until(Duration::from_secs(5), || engine.status().microphone.state == RouteState::Running));

    // Rapidly toggle live settings while audio + NaN bursts stream through.
    for step in 0..8 {
        cfg.microphone.muted = step % 3 == 0;
        cfg.microphone.pipeline.studio_voice = step % 2 == 0;
        cfg.microphone.pipeline.dereverb = step % 2 == 1;
        cfg.microphone.pipeline.auto_gain = step % 3 != 1;
        cfg.microphone.pipeline.noise_gate = step % 2 == 1;
        engine.set_config(cfg.clone());
        std::thread::sleep(Duration::from_millis(75));
    }
    cfg.microphone.muted = false;
    engine.set_config(cfg);
    std::thread::sleep(Duration::from_millis(350));

    let st = engine.status();
    assert_eq!(st.microphone.state, RouteState::Running);
    let out = sink.snapshot();
    drop(engine);
    assert!(!out.is_empty());
    assert!(out.iter().all(|x| x.is_finite()), "NaN/Inf leaked out to virtual microphone!");
    let tail = &out[out.len().saturating_sub(4800)..];
    let tail_rms = (tail.iter().map(|x| x * x).sum::<f32>() / tail.len().max(1) as f32).sqrt();
    assert!(tail_rms > 0.005, "audio did not recover after NaN/mute chaos (tail_rms={tail_rms})");
}

#[test]
fn link_extreme_upsample_and_irregular_blocks_never_panic_or_leak() {
    for &(in_r, out_r) in &[(48_000u32, 192_000u32), (8_000, 48_000), (48_000, 8_000), (192_000, 44_100)] {
        let (mut w, mut r) = link(LinkOptions::new(in_r, out_r));
        let in_block = (in_r as usize / 100).max(80);
        let src: Vec<f32> = (0..in_block).map(|i| (i as f32 * 0.03).sin() * 0.4).collect();
        let odd_reads = [19usize, 37, 96, 251, 512];
        let mut now = 0u64;
        let step_ns = 10_000_000u64; // 10 ms
        let mut produced = 0usize;
        for tick in 0..400usize {
            w.write_at(&src, now);
            let target_out = (out_r as usize / 100).max(16);
            let mut rem = target_out;
            let mut idx = tick;
            while rem > 0 {
                let n = odd_reads[idx % odd_reads.len()].min(rem);
                let mut buf = vec![0.0f32; n];
                produced += r.read_at(&mut buf, now + 3_000_000);
                assert!(buf.iter().all(|x| x.is_finite()), "non-finite sample for {in_r}->{out_r}");
                rem -= n;
                idx += 1;
            }
            now += step_ns;
        }
        assert!(produced > out_r as usize, "link {in_r}->{out_r} delivered too little audio ({produced})");
    }
}

#[test]
fn third_party_virtual_speakers_and_mics_are_classified_non_cable() {
    for name in [
        "Krisp Microphone",
        "Krisp Speaker",
        "Microphone (NVIDIA Broadcast)",
        "SteelSeries Sonar - Chat",
        "Voicemod Virtual Audio Device",
        "OBS Virtual Audio",
        "Elgato Wave Link",
    ] {
        let kind = classify(name);
        assert_eq!(kind, Some(VirtualKind::Other), "{name} should be VirtualKind::Other");
        assert!(!kind.unwrap().is_cable(), "{name} must not be treated as a Tacet virtual cable");
    }
    let devices = vec![
        DeviceInfo {
            id: "krisp-spk".into(),
            name: "Krisp Speaker".into(),
            direction: Direction::Render,
            is_default: true,
            is_default_communications: true,
            sample_rate: 48_000,
            channels: 2,
            virtual_kind: classify("Krisp Speaker"),
        },
        DeviceInfo {
            id: "real-hp".into(),
            name: "Headphones (Realtek Audio)".into(),
            direction: Direction::Render,
            is_default: false,
            is_default_communications: false,
            sample_rate: 48_000,
            channels: 2,
            virtual_kind: classify("Headphones (Realtek Audio)"),
        },
    ];
    let physical = devices
        .iter()
        .find(|d| d.direction == Direction::Render && d.virtual_kind.is_none())
        .unwrap();
    assert_eq!(physical.id, "real-hp");
    let _ = (Arc::new(0), DeviceSelector::Default);
}
