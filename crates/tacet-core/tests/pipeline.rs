//! End-to-end tests of the voice pipeline on real speech.
//!
//! The speech clips in `tests/assets` come from LibriSpeech (CC BY 4.0, see the README
//! there); noise, rooms and echo paths are synthesised so the tests are self-contained.

mod common;

use common::*;
use tacet_core::level::{db_to_amplitude, Limiter};
use tacet_core::pipeline::{PipelineConfig, VoicePipeline};
use tacet_core::FRAME_SIZE;

/// The configuration most tests start from: the defaults, minus the rumble filter (its
/// phase shift would dominate waveform comparisons).
fn base() -> PipelineConfig {
    PipelineConfig { high_pass: false, ..Default::default() }
}

#[test]
fn bypass_is_a_pure_delay() {
    let x = at_level(&speech("talker_a.wav"), -26.0);
    let mut p = VoicePipeline::new(PipelineConfig::bypass()).unwrap();
    assert_eq!(p.latency_samples(), 2400, "the default DPDFNet2 48kHz HR suppressor adds 50 ms");
    let (y, _) = run(&mut p, &x, None);
    let snr = si_sdr(&x, &y);
    println!("bypass fidelity (DPDFNet2): {snr:.1} dB");
    assert!(snr > 80.0, "bypass is not transparent: {snr:.1} dB");

    // Legacy DeepFilterNet3 mode keeps its 30 ms delay and exact transparency.
    let mut dfn = VoicePipeline::new(PipelineConfig {
        noise_model: tacet_core::ns::NoiseModel::DeepFilterNet3,
        ..PipelineConfig::bypass()
    })
    .unwrap();
    assert_eq!(dfn.latency_samples(), 1440);
    let (y_dfn, _) = run(&mut dfn, &x, None);
    assert!(si_sdr(&x, &y_dfn) > 80.0);
}

#[test]
fn removes_noise_and_keeps_speech() {
    let talk = at_level(&speech("talker_a.wav"), -26.0);
    let clean = concat(&[&silence(3.0), &talk, &silence(1.0)]);
    let noise = pink_noise(clean.len(), -31.0, 11); // 5 dB below the speech
    let noisy = add(&clean, &noise);

    let mut p = VoicePipeline::new(base()).unwrap();
    let (out, _) = run(&mut p, &noisy, None);

    // Noise alone (before the talker starts, after the suppressor has settled).
    let before = level_db(&noisy[at(1.5)..at(3.0)]);
    let after = level_db(&out[at(1.5)..at(3.0)]);
    let speech_region = at(3.0)..at(3.0) + talk.len();
    let in_quality = si_sdr(&clean[speech_region.clone()], &noisy[speech_region.clone()]);
    let out_quality = si_sdr(&clean[speech_region.clone()], &out[speech_region.clone()]);
    let level_change = active_level_db(&out[speech_region.clone()]) - active_level_db(&clean[speech_region]);
    println!("noise {before:.1} -> {after:.1} dBFS; SI-SDR {in_quality:.1} -> {out_quality:.1} dB; speech level change {level_change:+.1} dB");
    assert!(after < before - 30.0, "noise only reduced from {before:.1} to {after:.1} dBFS");
    assert!(out_quality > in_quality + 6.0, "SI-SDR {in_quality:.1} -> {out_quality:.1} dB");
    assert!(level_change.abs() < 2.0, "speech level changed by {level_change:+.1} dB");
}

#[test]
fn attenuation_limit_keeps_some_ambience() {
    let noise = pink_noise(at(4.0), -35.0, 5);
    let mut p = VoicePipeline::new(PipelineConfig { noise_attenuation_db: 12.0, ..base() }).unwrap();
    let (out, _) = run(&mut p, &noise, None);
    let reduction = level_db(&noise[at(2.0)..]) - level_db(&out[at(2.0)..]);
    println!("reduction with a 12 dB limit: {reduction:.1} dB");
    assert!((9.0..=13.5).contains(&reduction), "reduction {reduction:.1} dB");
}

#[test]
fn talk_time_follows_the_speech() {
    let talk = at_level(&speech("talker_a.wav"), -26.0);
    let clean = concat(&[&silence(3.0), &talk, &silence(4.0), &talk, &silence(3.0)]);
    let noisy = add(&clean, &pink_noise(clean.len(), -40.0, 3));
    let mut p = VoicePipeline::new(base()).unwrap();
    let (_, infos) = run(&mut p, &noisy, None);
    let stats = p.stats();
    assert_eq!(stats.frames as usize, infos.len());
    let spoken = 2.0 * talk.len() as f64 / FS as f64;
    let measured = stats.talk_seconds();
    println!("talk time {measured:.2} s for {spoken:.2} s of speech in {:.1} s", stats.frames as f64 * 0.01);
    // The detector bridges pauses and holds for 250 ms after each utterance, and the clips
    // have short leading/trailing silences, so allow a generous but meaningful band.
    assert!((spoken * 0.8..=spoken * 1.15).contains(&measured), "talk time {measured:.2} s vs {spoken:.2} s spoken");
    // Nothing is counted while only noise is present.
    let lead_in = infos[..280].iter().filter(|f| f.speech).count();
    assert_eq!(lead_in, 0, "speech reported during the noise-only lead-in");
    p.reset_stats();
    assert_eq!(p.stats().frames, 0);
}

#[test]
fn auto_gain_brings_a_quiet_voice_to_the_target() {
    let talk = at_level(&speech("talker_a.wav"), -45.0);
    let x = concat(&[&talk, &silence(1.0), &talk, &silence(1.0), &talk, &silence(1.0), &talk]);
    let cfg = PipelineConfig { auto_gain: true, target_level_db: -20.0, ..base() };
    let mut p = VoicePipeline::new(cfg).unwrap();
    let (out, infos) = run(&mut p, &x, None);
    let last = &out[out.len() - talk.len()..];
    let level = active_level_db(last);
    let gain = infos.last().unwrap().gain_db;
    println!("quiet voice: {:.1} dBFS in, {level:.1} dBFS out, final gain {gain:.1} dB", active_level_db(&talk));
    assert!((level + 20.0).abs() < 3.0, "settled at {level:.1} dBFS instead of -20");
    assert!((gain - 24.0).abs() < 0.01 || (20.0..24.0).contains(&gain), "final gain {gain:.1} dB");
    assert!(peak(&out) <= db_to_amplitude(Limiter::DEFAULT_CEILING_DB) * 1.0001);

    // The gain must not creep while nobody talks.
    let during_pause: Vec<f32> = infos[infos.len() - (talk.len() / FRAME_SIZE) - 90..infos.len() - (talk.len() / FRAME_SIZE) - 30]
        .iter()
        .map(|f| f.gain_db)
        .collect();
    let spread = during_pause.iter().cloned().fold(f32::MIN, f32::max) - during_pause.iter().cloned().fold(f32::MAX, f32::min);
    assert!(spread < 0.05, "gain moved by {spread:.2} dB during a pause");
}

#[test]
fn limiter_holds_the_ceiling() {
    let talk = speech("talker_a.wav");
    let hot = scaled(&talk, db(4.0 / peak(&talk))); // peaks at +12 dBFS
    let mut p = VoicePipeline::new(base()).unwrap();
    let (out, infos) = run(&mut p, &hot, None);
    let ceiling = db_to_amplitude(Limiter::DEFAULT_CEILING_DB);
    assert!(peak(&out) <= ceiling * 1.0001, "peak {} above the ceiling {ceiling}", peak(&out));
    assert!(infos.iter().any(|f| f.limiter_reduction_db > 6.0), "the limiter never engaged");

    // Without the limiter the same input passes the ceiling (which is why it is on by default).
    let mut p = VoicePipeline::new(PipelineConfig { limiter: false, ..base() }).unwrap();
    let (out, _) = run(&mut p, &hot, None);
    assert!(peak(&out) > 1.0);
}

#[test]
fn echo_is_cancelled_and_double_talk_survives() {
    let far_talk = at_level(&speech("talker_b.wav"), -22.0);
    let near_talk = at_level(&speech("talker_a.wav"), -24.0);
    // 0-12.4 s: only the far side talks. 12.4-18.2 s: both. Then the far side again.
    let far = concat(&[&far_talk, &far_talk, &far_talk, &far_talk]);
    let echo_path = room_response(20.0, 0.12, 6.0, 21);
    let mut echo = convolve(&far, &echo_path);
    let echo_gain = db_to_amplitude(-34.0 - active_level_db(&echo)); // 10 dB below the near talker
    echo.iter_mut().for_each(|v| *v *= echo_gain);
    let near_start = 2 * far_talk.len();
    let mut near = vec![0.0f32; far.len()];
    near[near_start..near_start + near_talk.len()].copy_from_slice(&near_talk);
    let mic = add(&add(&echo, &near), &pink_noise(far.len(), -70.0, 9));

    let cfg = PipelineConfig { echo_cancellation: true, ..base() };
    let mut p = VoicePipeline::new(cfg).unwrap();
    assert_eq!(
        p.latency_samples(),
        2400 + 430 + tacet_core::aec_neural::NeuralResidualAec::LATENCY_SAMPLES,
        "DPDFNet2 (50 ms) + AEC3 (9 ms) + neural residual AEC (35 ms)"
    );
    let (out, _) = run(&mut p, &mic, Some(&far));

    // Far side alone, after the canceller has had 6 s to adapt.
    let single = far_talk.len()..near_start;
    let erle = level_db(&echo[single.clone()]) - level_db(&out[single]);
    // Far side alone again, after the double talk.
    let tail = near_start + near_talk.len() + at(0.5)..far.len();
    let erle_after = level_db(&echo[tail.clone()]) - level_db(&out[tail]);
    // Both talking: the near voice must come through at about its own level.
    let both = near_start..near_start + near_talk.len();
    let kept = active_level_db(&out[both.clone()]) - active_level_db(&near[both]);
    let stats = p.echo_stats();
    println!("echo reduced by {erle:.1} dB (single talk), {erle_after:.1} dB (after double talk); near voice level {kept:+.1} dB; {stats:?}");
    assert!(erle > 35.0, "echo only reduced by {erle:.1} dB");
    assert!(erle_after > 33.0, "echo only reduced by {erle_after:.1} dB after double talk");
    assert!(kept.abs() < 3.0, "near-end voice changed by {kept:+.1} dB during double talk");
    assert!(stats.delay_ms.is_some());

    // Without cancellation the echo passes (it is speech, so the noise suppressor keeps it).
    let mut p = VoicePipeline::new(base()).unwrap();
    let (out, _) = run(&mut p, &mic, None);
    let single = far_talk.len()..near_start;
    let untouched = level_db(&echo[single.clone()]) - level_db(&out[single]);
    assert!(untouched < 6.0, "the echo test is not meaningful: echo reduced by {untouched:.1} dB without cancellation");
}

#[test]
fn voice_focus_quietens_a_background_talker() {
    let main = at_level(&speech("talker_a.wav"), -24.0);
    let other = at_level(&speech("talker_b.wav"), -42.0); // 18 dB quieter, as from across a room
    // The main talker speaks first; then only the background talker is heard.
    let main_track = concat(&[&main, &main, &silence(other.len() as f32 / FS as f32)]);
    let mut other_track = vec![0.0f32; main_track.len()];
    let start = 2 * main.len();
    other_track[start..start + other.len()].copy_from_slice(&other);
    let mic = add(&main_track, &other_track);

    let mut plain = VoicePipeline::new(base()).unwrap();
    let (out_plain, _) = run(&mut plain, &mic, None);
    let mut focus = VoicePipeline::new(PipelineConfig { voice_focus: true, ..base() }).unwrap();
    let (out_focus, _) = run(&mut focus, &mic, None);

    let background = start + at(0.3)..start + other.len();
    let input_level = level_db(&other_track[background.clone()]);
    let plain_level = level_db(&out_plain[background.clone()]);
    let focus_level = level_db(&out_focus[background]);
    let main_region = main.len()..2 * main.len();
    let main_change = active_level_db(&out_focus[main_region.clone()]) - active_level_db(&out_plain[main_region.clone()]);
    let main_quality = si_sdr(&out_plain[main_region.clone()], &out_focus[main_region]);
    println!(
        "background talker {input_level:.1} dBFS -> {plain_level:.1} (noise cancellation) -> {focus_level:.1} (voice focus); main talker {main_change:+.2} dB, similarity {main_quality:.1} dB"
    );
    assert!(focus_level < plain_level - 6.0, "voice focus only lowered the background talker from {plain_level:.1} to {focus_level:.1} dBFS");
    assert!(main_change.abs() < 1.5, "main talker level changed by {main_change:+.2} dB");
    assert!(main_quality > 15.0, "main talker altered: {main_quality:.1} dB");
}

#[test]
fn room_echo_removal_shortens_the_tail() {
    let talk = at_level(&speech("talker_a.wav"), -24.0);
    let dry = concat(&[&talk, &silence(1.5), &talk, &silence(1.5), &talk, &silence(1.5)]);
    let room = room_response(0.0, 0.7, 3.0, 4);
    let wet = convolve(&dry, &room);

    // Noise cancellation off, to see the stage on its own.
    let off = PipelineConfig { noise_cancellation: false, limiter: false, ..base() };
    let mut plain = VoicePipeline::new(off.clone()).unwrap();
    let (out_plain, _) = run(&mut plain, &wet, None);
    let mut derev = VoicePipeline::new(PipelineConfig { dereverb: true, ..off }).unwrap();
    let (out_derev, _) = run(&mut derev, &wet, None);

    // The reverberant tail right after the last utterance, relative to the utterance.
    let unit = talk.len() + at(1.5);
    let utterance = 2 * unit..2 * unit + talk.len();
    let end = 2 * unit + end_of_sound(&talk);
    let tail = end + at(0.05)..end + at(0.35);
    let tail_plain = level_db(&out_plain[tail.clone()]) - active_level_db(&out_plain[utterance.clone()]);
    let tail_derev = level_db(&out_derev[tail]) - active_level_db(&out_derev[utterance.clone()]);
    let direct = si_sdr(&dry[utterance.clone()], &out_plain[utterance.clone()]);
    let direct_derev = si_sdr(&dry[utterance.clone()], &out_derev[utterance]);
    println!("tail relative to speech: {tail_plain:.1} dB -> {tail_derev:.1} dB; closeness to the dry voice {direct:.1} -> {direct_derev:.1} dB");
    // Linear prediction on one microphone removes the predictable part of the tail only;
    // the thresholds reflect that (the noise suppressor removes more of it in pauses).
    assert!(tail_derev < tail_plain - 1.2, "tail only changed from {tail_plain:.1} to {tail_derev:.1} dB");
    assert!(direct_derev > direct + 0.7, "not closer to the dry voice: {direct:.1} -> {direct_derev:.1} dB");
}

#[test]
fn settings_can_change_while_running() {
    let talk = at_level(&speech("talker_a.wav"), -26.0);
    let far = at_level(&speech("talker_b.wav"), -26.0);
    let n = talk.len().min(far.len()) / FRAME_SIZE * FRAME_SIZE;
    let mic = add(&talk[..n], &pink_noise(n, -40.0, 17));
    let mut p = VoicePipeline::new(PipelineConfig::default()).unwrap();
    let mut out = vec![0.0f32; FRAME_SIZE];
    let ceiling = db_to_amplitude(Limiter::DEFAULT_CEILING_DB) * 1.0001;
    let mut seed = Rng(99);
    for (i, (frame, reference)) in mic.chunks_exact(FRAME_SIZE).zip(far.chunks_exact(FRAME_SIZE)).enumerate() {
        if i % 7 == 0 {
            // Every 70 ms, jump to a random combination of settings.
            let mut bit = || seed.next() > 0.0;
            let cfg = PipelineConfig {
                high_pass: bit(),
                echo_cancellation: bit(),
                neural_echo: bit(),
                noise_cancellation: bit(),
                noise_model: if bit() {
                    tacet_core::ns::NoiseModel::DpdfNet2
                } else {
                    tacet_core::ns::NoiseModel::DeepFilterNet3
                },
                noise_attenuation_db: if bit() { 100.0 } else { 18.0 },
                voice_focus: bit(),
                voice_focus_strength: if bit() { 1.0 } else { 0.5 },
                dereverb: bit(),
                dereverb_strength: if bit() { 1.0 } else { 0.4 },
                studio_voice: bit(),
                studio_voice_strength: 0.7,
                noise_gate: bit(),
                auto_gain: bit(),
                target_level_db: -20.0,
                output_gain_db: if bit() { 0.0 } else { 6.0 },
                limiter: true,
            };
            p.set_config(cfg.clone()).unwrap();
            assert_eq!(p.config(), &cfg);
            let ns_lat = match cfg.noise_model {
                tacet_core::ns::NoiseModel::DeepFilterNet3 => 1440,
                _ => 2400,
            };
            let aec_lat = if cfg.echo_cancellation {
                430 + if cfg.neural_echo { tacet_core::aec_neural::NeuralResidualAec::LATENCY_SAMPLES } else { 0 }
            } else {
                0
            };
            assert_eq!(p.latency_samples(), ns_lat + aec_lat);
        }
        p.process_reference(reference).unwrap();
        let info = p.process(frame, &mut out).unwrap();
        assert!(out.iter().all(|v| v.is_finite()), "non-finite output at frame {i}");
        assert!(peak(&out) <= ceiling, "output above the ceiling at frame {i}: {}", peak(&out));
        assert!(info.output.rms_db.is_finite() && info.input.rms_db.is_finite());
    }
}

#[test]
fn rejects_frames_of_the_wrong_size() {
    let mut p = VoicePipeline::new(PipelineConfig::default()).unwrap();
    let mut out = vec![0.0f32; FRAME_SIZE];
    assert!(p.process(&[0.0; 100], &mut out).is_err());
    assert!(p.process(&[0.0; FRAME_SIZE], &mut out[..10]).is_err());
    assert!(p.process_reference(&[0.0; 7]).is_err());
    assert!(p.process(&[0.0; FRAME_SIZE], &mut out).is_ok());
}

#[test]
fn configuration_round_trips_through_json() {
    let cfg = PipelineConfig { voice_focus: true, noise_attenuation_db: 24.0, auto_gain: true, ..Default::default() };
    let text = serde_json::to_string(&cfg).unwrap();
    assert_eq!(serde_json::from_str::<PipelineConfig>(&text).unwrap(), cfg);
    // Older or partial settings files keep working: missing fields take their defaults.
    let partial: PipelineConfig = serde_json::from_str(r#"{"voice_focus": true}"#).unwrap();
    assert_eq!(partial, PipelineConfig { voice_focus: true, ..Default::default() });
}

#[test]
fn rumble_is_removed_before_the_noise_suppressor() {
    // Sub-bass (wind, desk thumps, air conditioning) dominates the level of many rooms. The
    // network was not trained on it, so the pipeline filters it out first.
    let talk = at_level(&speech("talker_a.wav"), -26.0);
    let clean = concat(&[&silence(3.0), &talk]);
    let noisy = add(&clean, &pink_noise_with_rumble(clean.len(), -34.0, 23));
    let mut p = VoicePipeline::new(PipelineConfig::default()).unwrap();
    let (out, infos) = run(&mut p, &noisy, None);
    let before = level_db(&noisy[at(1.5)..at(3.0)]);
    let after = level_db(&out[at(1.5)..at(3.0)]);
    println!("rumbling noise {before:.1} -> {after:.1} dBFS");
    assert!(after < before - 35.0, "noise with rumble only reduced from {before:.1} to {after:.1} dBFS");
    assert_eq!(infos[150..290].iter().filter(|f| f.speech).count(), 0, "rumble mistaken for speech");
}
