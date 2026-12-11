//! Chaos and multi-rate stress tests for `tacet-core`.
//!
//! Ensures buggy audio drivers (NaN/Inf/extreme spikes/DC), unusual hardware sample rates
//! (8 kHz Bluetooth HFP through 192 kHz studio interfaces), uneven buffer sizes, and rapid
//! mid-call setting changes can never crash or permanently poison the audio thread.

use std::path::Path;

use tacet_core::dsp::resample::{resample_all, Quality, Resampler};
use tacet_core::level;
use tacet_core::ns::NoiseModel;
use tacet_core::pipeline::{PipelineConfig, PipelinePreset, VoicePipeline};
use tacet_core::{FRAME_SIZE, SAMPLE_RATE};

fn load_real_speech() -> Vec<f32> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/assets/talker_a.wav");
    let mut reader = hound::WavReader::open(path).expect("talker_a.wav test asset");
    let rate = reader.spec().sample_rate;
    let raw: Vec<f32> = reader.samples::<i16>().map(|s| s.unwrap() as f32 / 32768.0).collect();
    resample_all(&raw, rate, SAMPLE_RATE, Quality::Best)
}

fn speech_like_frame(frame_idx: usize) -> [f32; FRAME_SIZE] {
    let mut out = [0.0f32; FRAME_SIZE];
    let sr = SAMPLE_RATE as f32;
    let base = frame_idx * FRAME_SIZE;
    for (i, s) in out.iter_mut().enumerate() {
        let t = (base + i) as f32 / sr;
        // Voiced multi-harmonic speech-like waveform with 4 Hz syllable modulation.
        let env = 0.55 + 0.45 * (2.0 * std::f32::consts::PI * 4.0 * t).sin();
        let f0 = 150.0;
        let v = 0.14 * (2.0 * std::f32::consts::PI * f0 * t).sin()
            + 0.10 * (2.0 * std::f32::consts::PI * (f0 * 2.0) * t).sin()
            + 0.08 * (2.0 * std::f32::consts::PI * (f0 * 5.0) * t).sin()
            + 0.04 * (2.0 * std::f32::consts::PI * (f0 * 11.0) * t).sin();
        *s = env * v;
    }
    out
}

#[test]
fn nan_inf_spikes_and_dc_never_poison_any_preset() {
    let mut configs: Vec<(&str, PipelineConfig)> = vec![
        ("Balanced", PipelineConfig::from_preset(PipelinePreset::Balanced)),
        ("NoisyOffice", PipelineConfig::from_preset(PipelinePreset::NoisyOffice)),
        ("EchoeyRoom", PipelineConfig::from_preset(PipelinePreset::EchoeyRoom)),
        ("StudioVoice", PipelineConfig::from_preset(PipelinePreset::StudioVoice)),
        ("LowLatency", PipelineConfig::from_preset(PipelinePreset::LowLatency)),
    ];
    let mut everything = PipelineConfig::default();
    everything.high_pass = true;
    everything.echo_cancellation = true;
    everything.neural_echo = true;
    everything.noise_cancellation = true;
    everything.voice_focus = true;
    everything.dereverb = true;
    everything.studio_voice = true;
    everything.noise_gate = true;
    everything.auto_gain = true;
    everything.limiter = true;
    configs.push(("AllStagesOn", everything));

    let real_speech = load_real_speech();
    let mut poison = [0.0f32; FRAME_SIZE];
    for (i, slot) in poison.iter_mut().enumerate() {
        *slot = match i % 7 {
            0 => f32::NAN,
            1 => f32::INFINITY,
            2 => f32::NEG_INFINITY,
            3 => 1e20,
            4 => -1e20,
            5 => 1e-42, // subnormal
            _ => 0.95,  // heavy DC
        };
    }

    for (name, cfg) in configs {
        let mut pipe = VoicePipeline::new(cfg.clone()).unwrap();
        let mut out = [0.0f32; FRAME_SIZE];
        let mut frame_idx = 0usize;
        let speech_frame = |idx: usize| -> &[f32] {
            let total_frames = real_speech.len() / FRAME_SIZE;
            let f = idx % total_frames;
            &real_speech[f * FRAME_SIZE..(f + 1) * FRAME_SIZE]
        };

        // 1. Warm up on real human speech.
        for _ in 0..30 {
            let inp = speech_frame(frame_idx);
            if cfg.echo_cancellation {
                pipe.process_reference(inp).unwrap();
            }
            pipe.process(inp, &mut out).unwrap();
            assert!(out.iter().all(|x| x.is_finite()), "{name}: non-finite during warmup");
            frame_idx += 1;
        }

        // 2. Blast poisoned driver frames into BOTH mic and echo reference.
        for _ in 0..10 {
            if cfg.echo_cancellation {
                pipe.process_reference(&poison).unwrap();
            }
            pipe.process(&poison, &mut out).unwrap();
            assert!(out.iter().all(|x| x.is_finite()), "{name}: non-finite during poison burst");
        }

        // 3. Verify full recovery on real human speech (zero permanent filter/neural state poisoning).
        let silence = [0.0f32; FRAME_SIZE];
        let mut max_rms_db = f32::NEG_INFINITY;
        for _ in 0..120 {
            let inp = speech_frame(frame_idx);
            if cfg.echo_cancellation {
                pipe.process_reference(&silence).unwrap();
            }
            pipe.process(inp, &mut out).unwrap();
            assert!(out.iter().all(|x| x.is_finite()), "{name}: non-finite after poison recovery");
            max_rms_db = max_rms_db.max(level::measure(&out).rms_db);
            frame_idx += 1;
        }
        assert!(
            max_rms_db > -30.0,
            "{name}: pipeline stayed dead after NaN/Inf burst (max RMS = {max_rms_db:.1} dBFS)"
        );
    }
}

#[test]
fn resampler_full_device_rate_matrix_and_phase_edges() {
    let rates = [8_000u32, 11_025, 16_000, 22_050, 24_000, 32_000, 44_100, 48_000, 88_200, 96_000, 192_000];
    let chunks = [1usize, 7, 13, 64, 147, 441, 480, 960];

    for &rate in &rates {
        for &(in_r, out_r, q) in &[(rate, SAMPLE_RATE, Quality::Good), (SAMPLE_RATE, rate, Quality::Fast)] {
            let mut rs = Resampler::new(in_r, out_r, q);
            let total_in = (in_r as usize / 2).max(2048); // 0.5 s at in_r
            let input: Vec<f32> = (0..total_in)
                .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / in_r as f32).sin() * 0.5)
                .collect();
            let mut out = Vec::new();
            let mut pos = 0usize;
            let mut step_idx = 0usize;
            while pos < input.len() {
                let n = chunks[step_idx % chunks.len()].min(input.len() - pos);
                // Sweep speed across full +/-2% drift range to stress phase-table interpolation edges.
                let speed = 0.98 + 0.04 * ((step_idx % 25) as f64 / 24.0);
                rs.set_speed(speed);
                rs.process(&input[pos..pos + n], &mut out);
                pos += n;
                step_idx += 1;
            }
            assert!(!out.is_empty(), "empty output for {in_r} -> {out_r}");
            assert!(out.iter().all(|x| x.is_finite()), "non-finite output for {in_r} -> {out_r}");
            let peak = out.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
            assert!(peak > 0.25 && peak < 1.1, "unexpected peak {peak} for {in_r} -> {out_r}");
        }
    }
}

#[test]
fn rapid_live_config_thrashing_stays_stable() {
    let mut cfg = PipelineConfig::default();
    let mut pipe = VoicePipeline::new(cfg.clone()).unwrap();
    pipe.preload().unwrap();
    let mut out = [0.0f32; FRAME_SIZE];
    let silence = [0.0f32; FRAME_SIZE];

    for i in 0..240usize {
        if i % 15 == 0 {
            let step = i / 15;
            cfg.noise_model = if step % 2 == 0 { NoiseModel::DpdfNet2 } else { NoiseModel::DeepFilterNet3 };
            cfg.noise_cancellation = step % 3 != 0;
            cfg.voice_focus = step % 4 == 1;
            cfg.echo_cancellation = step % 2 == 1;
            cfg.neural_echo = step % 4 == 3;
            cfg.dereverb = step % 3 == 2;
            cfg.studio_voice = step % 2 == 0;
            cfg.noise_gate = step % 3 == 1;
            cfg.auto_gain = step % 2 == 1;
            cfg.output_gain_db = if step % 5 == 0 { 6.0 } else { 0.0 };
            cfg.limiter = true;
            pipe.set_config(cfg.clone()).unwrap();
        }
        let inp = speech_like_frame(i);
        if cfg.echo_cancellation {
            pipe.process_reference(&silence).unwrap();
        }
        pipe.process(&inp, &mut out).unwrap();
        assert!(out.iter().all(|x| x.is_finite()), "non-finite at thrash frame {i}");
        let peak = out.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
        assert!(peak <= 1.05, "limiter breached at thrash frame {i}: peak={peak}");
    }
}
