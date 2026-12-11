//! Tests that need the downloaded models. They are skipped (and say so) when the models are
//! not installed: run `tacet models install` with the ids named in the message first.
//!
//! The model folder is `TACET_MODELS_DIR`, or `models/` at the top of the repository.
//!
//! Most of them listen to `tests/assets/call.wav`, a made-up call between three people (see
//! `examples/make_test_call.rs`, which makes it).

mod common;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use tacet_assist::audio::{read_audio, write_wav, SPEECH_RATE};
use tacet_assist::live::{LiveEvent, LiveOptions, LiveSession};
use tacet_assist::recording::{transcribe_file, RecordingOptions, RecordingStage};
use tacet_assist::speech::Speech;
use tacet_assist::transcribe::TranscriberOptions;
use tacet_assist::transcript::{Channel, ME};
use tacet_assist::voice::SpeakOptions;

use common::*;

#[test]
fn transcribes_the_reference_recordings() {
    let Some(store) = store_with(&["parakeet-v3"]) else { return };
    let speech = Speech::new(store);
    let transcriber = speech.transcriber(&TranscriberOptions::default()).unwrap();
    let dir = speech.store().installed("parakeet-v3").unwrap().join("test_wavs");
    for (file, expected) in [
        ("en.wav", "Ask not what your country can do for you, ask what you can do for your country."),
        ("de.wav", "Alles hat ein Ende, nur die Wurst hat zwei."),
    ] {
        let audio = read_audio(&dir.join(file)).unwrap().into_speech_rate();
        let result = transcriber.recognise(&audio);
        assert_eq!(result.text, expected);
        assert!(result.confidence.unwrap() > 0.9);
        // Word timings are in order and inside the recording.
        let seconds = audio.len() as f64 / SPEECH_RATE as f64;
        assert_eq!(result.words.len(), expected.split_whitespace().count());
        for pair in result.words.windows(2) {
            assert!(pair[0].start <= pair[1].start && pair[0].end <= pair[1].start + 1e-6);
        }
        assert!(result.words.last().unwrap().end <= seconds + 1e-6);
    }
    // Silence and near-nothing give no text rather than invented words.
    assert_eq!(transcriber.recognise(&vec![0.0; SPEECH_RATE as usize * 2]).text, "");
    assert_eq!(transcriber.recognise(&[0.0; 100]).text, "");
}

#[test]
fn every_transcription_model_works() {
    for (model, language, file, expected) in [
        ("moonshine-tiny-en", None, "en.wav", "Ask not what your country can do for you. Ask what you can do for your country."),
        ("moonshine-base-en", None, "en.wav", "Ask not what your country can do for you. Ask what you can do for your country."),
        ("whisper-base", None, "en.wav", "Ask not what your country can do for you, ask what you can do for your country."),
        ("whisper-turbo", Some("de"), "de.wav", "Alles hat ein Ende, nur die Wurst hat zwei."),
    ] {
        let Some(store) = store_with(&[model, "parakeet-v3"]) else { continue };
        let wav = store.installed("parakeet-v3").unwrap().join("test_wavs").join(file);
        let speech = Speech::new(store);
        let options = TranscriberOptions { model: Some(model.into()), language: language.map(String::from), threads: 0 };
        let transcriber = speech.transcriber(&options).unwrap();
        let audio = read_audio(&wav).unwrap().into_speech_rate();
        let began = Instant::now();
        let result = transcriber.recognise(&audio);
        println!(
            "{model}: {:.2}s for {:.1}s of speech: {} (language {:?})",
            began.elapsed().as_secs_f64(),
            audio.len() as f64 / SPEECH_RATE as f64,
            result.text,
            result.language
        );
        let wer = word_error_rate(expected, &result.text);
        assert!(wer <= 0.15, "{model}: expected \"{expected}\", heard \"{}\"", result.text);
    }
    // Asking for something that is not a transcription model is an error that says so.
    if let Some(store) = store_with(&["silero-vad"]) {
        let speech = Speech::new(store);
        let wrong = TranscriberOptions { model: Some("silero-vad".into()), ..Default::default() };
        assert!(speech.transcriber(&wrong).err().unwrap().to_string().contains("not a transcription model"));
        let unknown = TranscriberOptions { model: Some("nope".into()), ..Default::default() };
        assert!(speech.transcriber(&unknown).err().unwrap().to_string().contains("no model called"));
    }
}

#[test]
fn models_nobody_uses_are_let_go() {
    let Some(store) = store_with(&["moonshine-tiny-en", "titanet-small", "parakeet-v3"]) else { return };
    let wav = store.installed("parakeet-v3").unwrap().join("test_wavs").join("en.wav");
    let speech = Speech::new(store);
    let options = TranscriberOptions { model: Some("moonshine-tiny-en".into()), ..Default::default() };
    let transcriber = speech.transcriber(&options).unwrap();
    let encoder = speech.encoder().unwrap();
    assert_eq!(speech.loaded(), 2);

    // In use: kept, however little patience there is.
    assert_eq!(speech.release_idle(Duration::ZERO), 0);
    assert!(Arc::ptr_eq(&transcriber, &speech.transcriber(&options).unwrap()), "the loaded model is handed out again");

    // No longer in use, but not for long enough.
    drop(transcriber);
    drop(encoder);
    assert_eq!(speech.release_idle(Duration::from_secs(3600)), 0);
    assert_eq!(speech.loaded(), 2);

    // Long enough: both go, and the next one to ask gets a model that works.
    assert_eq!(speech.release_idle(Duration::ZERO), 2);
    assert_eq!(speech.loaded(), 0);
    let again = speech.transcriber(&options).unwrap();
    let heard = again.recognise(&read_audio(&wav).unwrap().into_speech_rate()).text;
    assert!(word_error_rate("Ask not what your country can do for you. Ask what you can do for your country.", &heard) <= 0.15, "{heard}");
    assert_eq!(speech.loaded(), 1);
}

#[test]
fn voices_say_what_they_are_told() {
    let Some(store) = store_with(&["parakeet-v3", "kokoro"]) else { return };
    let speech = Speech::new(store);
    let transcriber = speech.transcriber(&TranscriberOptions::default()).unwrap();
    let voice = speech.voice(Some("kokoro")).unwrap();
    assert_eq!(voice.voices().len(), 36);
    assert!(voice.speaks("en") && voice.speaks("en-GB") && voice.speaks("zh") && !voice.speaks("fr"));

    let text = "Good morning everyone. The quarterly report is ready, and the meeting starts at nine thirty.";
    let mut pitches = Vec::new();
    for id in [3usize, 11, 21, 26] {
        let info = voice.voices().iter().find(|v| v.id == id).unwrap().clone();
        let started = Instant::now();
        let audio = voice.speak(text, &SpeakOptions { voice: id, ..Default::default() }).unwrap();
        let took = started.elapsed().as_secs_f64();
        let seconds = audio.seconds();
        assert!(seconds > 3.0 && seconds < 12.0, "{} spoke for {seconds:.1}s", info.name);
        let pitch = median_pitch(&audio.samples, audio.sample_rate);
        let heard = transcriber.recognise(&audio.clone().into_speech_rate());
        println!(
            "{} ({}): {seconds:.1}s of speech in {took:.2}s (x{:.1} real time), pitch {pitch:.0} Hz, heard: {}",
            info.name,
            info.description,
            seconds / took,
            heard.text
        );
        let heard_plain = heard.text.replace("9.30", "nine thirty").replace("9:30", "nine thirty").replace("930", "nine thirty");
        let wer = word_error_rate(text, &heard_plain);
        assert!(wer <= 0.15, "{}: word error rate {wer:.2}: {}", info.name, heard.text);
        pitches.push((info.description.contains("female"), pitch));
    }
    // The voice table's genders match what the voices sound like.
    for (female, pitch) in pitches {
        if female {
            assert!(pitch > 160.0, "a female voice has pitch {pitch:.0} Hz");
        } else {
            assert!(pitch < 160.0, "a male voice has pitch {pitch:.0} Hz");
        }
    }

    // Speed changes the length, and silence in gives silence out.
    let normal = voice.speak(text, &SpeakOptions { voice: 3, ..Default::default() }).unwrap().seconds();
    let fast = voice.speak(text, &SpeakOptions { voice: 3, speed: 1.4, ..Default::default() }).unwrap().seconds();
    assert!(fast < normal * 0.85, "normal {normal:.1}s, fast {fast:.1}s");
    assert!(voice.speak("   ", &SpeakOptions::default()).unwrap().samples.is_empty());
    assert!(voice.speak("Hello", &SpeakOptions { voice: 30, ..Default::default() }).is_err());
}

#[test]
fn the_multilingual_voice_speaks_other_languages() {
    let Some(store) = store_with(&["parakeet-v3", "supertonic"]) else { return };
    let speech = Speech::new(store);
    let transcriber = speech.transcriber(&TranscriberOptions::default()).unwrap();
    let voice = speech.voice(Some("supertonic")).unwrap();
    assert_eq!(voice.voices().len(), 10);
    assert!(voice.speaks("de") && voice.speaks("hi") && !voice.speaks("zh"));
    assert_eq!(voice.voice_for("fr", Some(7)), Some(7));
    assert_eq!(voice.voice_for("fr", Some(99)), Some(0));
    assert_eq!(voice.voice_for("zh", None), None);
    for (language, text) in [
        ("en", "The delivery will arrive on Tuesday morning, so please confirm the address today."),
        ("es", "La reunión empieza mañana por la tarde, por favor no lleguen tarde."),
        ("de", "Wir treffen uns morgen früh im großen Besprechungsraum."),
        ("fr", "Le rapport trimestriel est prêt et sera envoyé cet après-midi."),
    ] {
        let started = Instant::now();
        let audio = voice
            .speak(text, &SpeakOptions { voice: 0, language: Some(language.into()), ..Default::default() })
            .unwrap();
        let took = started.elapsed().as_secs_f64();
        let heard = transcriber.recognise(&audio.clone().into_speech_rate());
        let wer = word_error_rate(text, &heard.text);
        println!("{language}: {:.1}s in {took:.2}s, word error rate {wer:.2}, heard: {}", audio.seconds(), heard.text);
        assert!(wer <= 0.2, "{language}: word error rate {wer:.2}: {}", heard.text);
    }
    // The voice table says which voices are female and which male; listen to check.
    let text = "This is a short sentence to listen to the pitch of each voice.";
    for v in voice.voices() {
        let audio =
            voice.speak(text, &SpeakOptions { voice: v.id, language: Some("en".into()), ..Default::default() }).unwrap();
        let pitch = median_pitch(&audio.samples, audio.sample_rate);
        println!("{} ({}): {pitch:.0} Hz", v.name, v.description);
        // Over several runs the female voices measured 159 to 226 Hz and the male ones 88 to
        // 134 Hz (a voice differs a little each time it speaks): the line is drawn between.
        if v.description == "female" {
            assert!(pitch > 147.0, "{} is listed as female but has pitch {pitch:.0} Hz", v.name);
        } else {
            assert!(pitch < 147.0, "{} is listed as male but has pitch {pitch:.0} Hz", v.name);
        }
    }
    assert!(voice.speak("Hallo", &SpeakOptions { voice: 0, language: Some("zh".into()), ..Default::default() }).is_err());
}

#[test]
fn a_call_is_transcribed_with_the_right_speakers() {
    let Some(store) = store_with(&["silero-vad", "parakeet-v3", "titanet-small"]) else { return };
    let speech = Speech::new(store);
    let call = call();
    let folder = scratch("live");

    let events = Arc::new(Mutex::new(Vec::new()));
    let sink = events.clone();
    let options = LiveOptions { realtime: false, record_to: Some(folder.clone()), ..Default::default() };
    let session = LiveSession::start(&speech, options, move |e| sink.lock().unwrap().push(e)).unwrap();
    // As a sound card would deliver it, but at 48 kHz, to exercise the rate conversion.
    let me = tacet_assist::audio::convert_rate(&call.me, SPEECH_RATE, 48_000);
    let them = tacet_assist::audio::convert_rate(&call.them, SPEECH_RATE, 48_000);
    for (a, b) in me.chunks(480).zip(them.chunks(480)) {
        session.feed(Channel::Me, a, 48_000);
        session.feed(Channel::Them, b, 48_000);
    }
    let outcome = session.finish().unwrap();
    let transcript = outcome.transcript;
    println!("{}", transcript.to_text(true));

    // One paragraph per line of the call, in order, saying what was said, when it was said.
    let paragraphs = transcript.paragraphs(0.8);
    assert_eq!(paragraphs.len(), call.lines.len(), "{paragraphs:#?}");
    for (paragraph, line) in paragraphs.iter().zip(&call.lines) {
        assert_eq!(words(&paragraph.text), words(&line.text));
        assert_eq!(paragraph.speaker == ME, line.me);
        assert!(
            paragraph.start <= line.start + 0.05 && paragraph.start > line.start - 0.4,
            "the line at {:.2}s was placed at {:.2}s",
            line.start,
            paragraph.start
        );
        assert!((paragraph.end - line.end).abs() < 0.4, "the line ending at {:.2}s ends at {:.2}s", line.end, paragraph.end);
    }
    // Two different people on the other side, told apart by voice alone.
    for (i, a) in call.lines.iter().enumerate() {
        for (j, b) in call.lines.iter().enumerate() {
            assert_eq!(a.voice == b.voice, paragraphs[i].speaker == paragraphs[j].speaker, "lines {i} and {j}");
        }
    }
    assert_eq!(transcript.speakers.len(), 3);
    assert_eq!(paragraphs[0].name, "Speaker 1");
    assert_eq!(paragraphs[2].name, "Speaker 2");
    assert_eq!(transcript.speaker_name(ME), "Me");

    // Events told the same story as it happened.
    let events = events.lock().unwrap();
    let segments = events.iter().filter(|e| matches!(e, LiveEvent::Segment { .. })).count();
    let new_speakers = events.iter().filter(|e| matches!(e, LiveEvent::Speaker { .. })).count();
    assert_eq!(segments, transcript.segments.len());
    assert_eq!(new_speakers, 2);

    // Word timings lie inside their utterances, on the meeting's clock.
    for segment in &transcript.segments {
        assert!(!segment.words.is_empty());
        for word in &segment.words {
            assert!(word.start >= segment.start - 1e-6 && word.end <= segment.end + 1e-6);
        }
    }

    // Talk time: I said three short lines, the others four longer ones.
    let talk = transcript.talk_time();
    assert_eq!(talk.len(), 3);
    let mine = talk.iter().find(|t| t.speaker == ME).unwrap();
    assert!(mine.share > 0.2 && mine.share < 0.45, "my share was {:.2}", mine.share);
    assert!(mine.pace > 100.0 && mine.pace < 280.0, "my pace was {:.0} words a minute", mine.pace);

    // The recording has me on the left and them on the right, and lasts as long as the call.
    let recording = outcome.recording.expect("a recording was asked for");
    let mut reader = hound::WavReader::open(&recording).unwrap();
    assert_eq!((reader.spec().channels, reader.spec().sample_rate), (2, 16_000));
    let seconds = reader.duration() as f64 / 16_000.0;
    let expected = call.me.len() as f64 / SPEECH_RATE as f64;
    assert!((seconds - expected).abs() < 0.15, "the recording lasts {seconds:.2}s, the call {expected:.2}s");
    let samples: Vec<i16> = reader.samples::<i16>().map(|s| s.unwrap()).collect();
    let energy = |line: &Line, side: usize| -> f64 {
        let (from, to) = ((line.start * 16_000.0) as usize * 2, (line.end * 16_000.0) as usize * 2);
        samples[from..to].chunks(2).map(|f| (f[side] as f64).powi(2)).sum::<f64>() / ((to - from) / 2) as f64
    };
    for line in &call.lines {
        let (mine, theirs) = (energy(line, 0), energy(line, 1));
        if line.me {
            assert!(mine > 1e4 && theirs < 1.0);
        } else {
            assert!(theirs > 1e4 && mine < 1.0);
        }
    }
    assert!(!folder.join("me.wav").exists() && !folder.join("them.wav").exists());
    std::fs::remove_dir_all(&folder).unwrap();
    assert!((outcome.seconds - expected).abs() < 0.2);
}

/// The call as an MP3 (`tests/assets/call.mp3`, made from `call.wav` with LAME at 96 kbit/s),
/// and as two Opus files (`call.opus`, `call.webm`).
/// A decoder's output is not like a WAV file's: no noise at all, and perfect silence between
/// the sentences. The speech detector used to lose the first two sentences of this very file
/// and run others together; and a recording made far too quietly lost all of them.
#[test]
fn a_compressed_or_very_quiet_recording_is_heard_whole() {
    let Some(store) = store_with(&["silero-vad", "parakeet-v3", "titanet-small", "pyannote-segmentation"]) else {
        return;
    };
    let call = call();
    let cancel = AtomicBool::new(false);
    let check = |what: &str, outcome: &tacet_assist::recording::RecordingOutcome| {
        let paragraphs = outcome.transcript.paragraphs(0.8);
        println!("{what}:\n{}", outcome.transcript.to_text(true));
        assert_eq!(paragraphs.len(), call.lines.len(), "{what}: {paragraphs:#?}");
        for (paragraph, line) in paragraphs.iter().zip(&call.lines) {
            assert_eq!(words(&paragraph.text), words(&line.text), "{what}");
            // The silence an encoder puts before the sound is not counted.
            assert!((paragraph.start - line.start).abs() < 0.4, "{what}: said at {:.2} s, written at {:.2} s", line.start, paragraph.start);
        }
        assert_eq!(outcome.transcript.speakers.len(), 3, "{what}");
        for (i, a) in call.lines.iter().enumerate() {
            for (j, b) in call.lines.iter().enumerate() {
                assert_eq!(a.voice == b.voice, paragraphs[i].speaker == paragraphs[j].speaker, "{what}: lines {i} and {j}");
            }
        }
    };

    let speech = Speech::new(store);
    let mp3 = assets().join("call.mp3");
    // Also as a voice note (Opus, 16 kbit/s) and as a browser recording (Opus in WebM).
    for file in ["call.mp3", "call.opus", "call.webm"] {
        let outcome = transcribe_file(&speech, &assets().join(file), &RecordingOptions::default(), &mut |_| {}, &cancel).unwrap();
        assert!((outcome.seconds - call.me.len() as f64 / SPEECH_RATE as f64).abs() < 0.1, "{file}: {} s", outcome.seconds);
        check(file, &outcome);
    }

    // The speech detector by itself, at the level of the file and far below it.
    let decoded = read_audio(&mp3).unwrap().into_speech_rate();
    for gain in [1.0f32, 0.25, 0.1] {
        let quiet: Vec<f32> = decoded.iter().map(|s| s * gain).collect();
        let found = tacet_assist::segment::utterances(speech.store(), &Default::default(), &quiet).unwrap();
        assert_eq!(found.len(), call.lines.len(), "at {gain} of the level: {:?}", found.iter().map(|u| (u.start_seconds(), u.end_seconds())).collect::<Vec<_>>());
    }

    // Recorded forty times too quietly (the loudest moment 46 dB below full scale): whole
    // recordings are brought up before they are listened to.
    let folder = scratch("quiet");
    let path = folder.join("quiet.wav");
    let mut writer = hound::WavWriter::create(&path, hound::WavSpec { channels: 1, sample_rate: SPEECH_RATE, bits_per_sample: 32, sample_format: hound::SampleFormat::Float }).unwrap();
    for sample in &decoded {
        writer.write_sample(sample * 0.025).unwrap();
    }
    writer.finalize().unwrap();
    let outcome = transcribe_file(&speech, &path, &RecordingOptions::default(), &mut |_| {}, &cancel).unwrap();
    check("forty times too quiet", &outcome);
    let _ = std::fs::remove_dir_all(&folder);
}

#[test]
fn a_recording_is_transcribed_and_its_speakers_found() {
    let Some(store) = store_with(&["silero-vad", "parakeet-v3", "titanet-small", "pyannote-segmentation"]) else {
        return;
    };
    let speech = Speech::new(store);
    let call = call();
    let folder = scratch("recording");
    let cancel = AtomicBool::new(false);

    // Everyone in one channel, as in a recording made with a single microphone.
    let mixed: Vec<f32> = call.me.iter().zip(&call.them).map(|(a, b)| a + b).collect();
    let path = folder.join("call.wav");
    write_wav(&path, &mixed, SPEECH_RATE).unwrap();

    let mut stages = Vec::new();
    let mut last = 0.0;
    let outcome = transcribe_file(
        &speech,
        &path,
        &RecordingOptions::default(),
        &mut |p| {
            assert!(p.done >= last - 1e-9 && p.done <= 1.0 + 1e-9, "progress went from {last} to {}", p.done);
            last = p.done;
            if stages.last() != Some(&p.stage) {
                stages.push(p.stage);
            }
        },
        &cancel,
    )
    .unwrap();
    println!("{}", outcome.transcript.to_text(true));
    assert_eq!(
        stages,
        [
            RecordingStage::Reading,
            RecordingStage::FindingSpeech,
            RecordingStage::FindingSpeakers,
            RecordingStage::Transcribing,
            RecordingStage::Done
        ]
    );
    assert!((outcome.seconds - mixed.len() as f64 / SPEECH_RATE as f64).abs() < 0.01);
    let paragraphs = outcome.transcript.paragraphs(0.8);
    assert_eq!(paragraphs.len(), call.lines.len(), "{paragraphs:#?}");
    // Three voices: the same voice always gets the same label, different voices different ones.
    for (i, a) in call.lines.iter().enumerate() {
        for (j, b) in call.lines.iter().enumerate() {
            assert_eq!(
                a.voice == b.voice,
                paragraphs[i].speaker == paragraphs[j].speaker,
                "lines {i} and {j} are labelled {} and {}",
                paragraphs[i].name,
                paragraphs[j].name
            );
        }
    }
    for (paragraph, line) in paragraphs.iter().zip(&call.lines) {
        assert_eq!(words(&paragraph.text), words(&line.text));
        assert!((paragraph.start - line.start).abs() < 0.4);
    }
    assert_eq!(outcome.transcript.speakers.len(), 3);
    assert_eq!(paragraphs[0].name, "Speaker 1");
    assert_eq!(paragraphs[1].name, "Speaker 2");
    assert_eq!(paragraphs[2].name, "Speaker 3");

    // The same call as Tacet records it: me on the left, the others on the right.
    let options = RecordingOptions { me_on_the_left: true, my_name: "Sam".into(), ..Default::default() };
    let outcome = transcribe_file(&speech, &assets().join("call.wav"), &options, &mut |_| {}, &cancel).unwrap();
    println!("{}", outcome.transcript.to_text(true));
    let paragraphs = outcome.transcript.paragraphs(0.8);
    assert_eq!(paragraphs.len(), call.lines.len());
    for (paragraph, line) in paragraphs.iter().zip(&call.lines) {
        assert_eq!(paragraph.name == "Sam", line.me);
        assert_eq!(words(&paragraph.text), words(&line.text));
    }
    assert_eq!(outcome.transcript.speakers.len(), 3);
    assert_eq!(paragraphs[0].name, "Speaker 1");
    assert_eq!(paragraphs[2].name, "Speaker 2");

    // Two people with no pause between them: one utterance for the speech detector, two lines
    // in the transcript.
    let outcome =
        transcribe_file(&speech, &assets().join("quick.wav"), &RecordingOptions::default(), &mut |_| {}, &cancel).unwrap();
    println!("{}", outcome.transcript.to_text(true));
    let paragraphs = outcome.transcript.paragraphs(0.8);
    let about: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(assets().join("call.json")).unwrap()).unwrap();
    let said: Vec<&str> = about["quick"].as_array().unwrap().iter().map(|l| l["text"].as_str().unwrap()).collect();
    assert_eq!(paragraphs.len(), said.len(), "{paragraphs:#?}");
    for (paragraph, line) in paragraphs.iter().zip(&said) {
        assert_eq!(words(&paragraph.text), words(line));
    }
    assert_ne!(paragraphs[0].speaker, paragraphs[1].speaker);

    // Stopping on request, and files that are not recordings.
    cancel.store(true, Ordering::Relaxed);
    let stopped = transcribe_file(&speech, &path, &RecordingOptions::default(), &mut |_| {}, &cancel);
    assert!(stopped.unwrap_err().to_string().contains("Cancelled"));
    cancel.store(false, Ordering::Relaxed);
    std::fs::write(folder.join("notes.txt"), "not audio").unwrap();
    assert!(transcribe_file(&speech, &folder.join("notes.txt"), &RecordingOptions::default(), &mut |_| {}, &cancel)
        .is_err());
    let silence = folder.join("silence.wav");
    write_wav(&silence, &vec![0.0; 48_000], SPEECH_RATE).unwrap();
    let outcome = transcribe_file(&speech, &silence, &RecordingOptions::default(), &mut |_| {}, &cancel).unwrap();
    assert!(outcome.transcript.is_empty());
    std::fs::remove_dir_all(&folder).unwrap();
}

#[test]
fn the_interpreter_speaks_for_the_user() {
    use tacet_assist::interpret::{Interpreter, InterpreterEvent, InterpreterOptions, OUTPUT_RATE};
    use tacet_assist::llm::mock::MockServer;
    use tacet_assist::llm::{Llm, LlmApi};

    let Some(store) = store_with(&["parakeet-v3", "supertonic"]) else { return };
    let speech = Speech::new(store);
    let transcriber = speech.transcriber(&TranscriberOptions::default()).unwrap();
    let listen = |audio: &[f32]| transcriber.recognise(&tacet_assist::audio::convert_rate(audio, OUTPUT_RATE, SPEECH_RATE)).text;

    // A second voice: the user's own words, spoken again. No language model is involved.
    let heard = Arc::new(Mutex::new(Vec::<f32>::new()));
    let events = Arc::new(Mutex::new(Vec::new()));
    let (sink, log) = (heard.clone(), events.clone());
    let options = InterpreterOptions { to: "en-US".into(), translate: false, ..Default::default() };
    let interpreter = Interpreter::start(
        &speech,
        None,
        options,
        move |audio| sink.lock().unwrap().extend_from_slice(audio),
        move |event| log.lock().unwrap().push(event),
    )
    .unwrap();
    let line = "The quarterly report is ready and will be sent this afternoon.";
    interpreter.say(1, line);
    interpreter.say(2, "  ...  ");
    interpreter.finish();
    let text = listen(&heard.lock().unwrap());
    assert!(word_error_rate(line, &text) <= 0.15, "{text}");
    match &events.lock().unwrap()[..] {
        [InterpreterEvent::Spoken { id: 1, original, spoken, seconds, took }] => {
            assert_eq!((original.as_str(), spoken.as_str()), (line, line));
            assert!(*seconds > 2.0 && *seconds < 8.0 && *took > 0.0, "{seconds}s of speech in {took}s");
            println!("a second voice: {seconds:.1}s of speech ready {took:.2}s after the sentence ended");
        }
        other => panic!("{other:?}"),
    }

    // An interpreter: the "language model" here always answers with the same Spanish sentence.
    let spanish = "La reunión empieza mañana por la tarde.";
    let server = MockServer::start(LlmApi::Ollama, Box::new(move |_, _| (200, spanish.to_string())));
    let heard = Arc::new(Mutex::new(Vec::<f32>::new()));
    let events = Arc::new(Mutex::new(Vec::new()));
    let (sink, log) = (heard.clone(), events.clone());
    let options = InterpreterOptions { to: "es".into(), from: Some("en".into()), voice: Some(6), speed: 1.1, ..Default::default() };
    let interpreter = Interpreter::start(
        &speech,
        Some(Llm::new(server.settings())),
        options.clone(),
        move |audio| sink.lock().unwrap().extend_from_slice(audio),
        move |event| log.lock().unwrap().push(event),
    )
    .unwrap();
    interpreter.say(7, "The meeting starts tomorrow afternoon.");
    interpreter.finish();
    let text = listen(&heard.lock().unwrap());
    assert!(word_error_rate(spanish, &text) <= 0.2, "{text}");
    assert!(matches!(&events.lock().unwrap()[..], [InterpreterEvent::Spoken { id: 7, spoken, .. }] if spoken == spanish));
    let asked = &server.chats()[0];
    assert!(asked["messages"][0]["content"].as_str().unwrap().contains("from English into Spanish"));
    assert_eq!(asked["messages"][1]["content"], "The meeting starts tomorrow afternoon.");

    // What cannot work says so at once.
    let nothing = || (|_: &[f32]| {}, |_: InterpreterEvent| {});
    let (a, e) = nothing();
    let no_model = Interpreter::start(&speech, None, options.clone(), a, e);
    assert!(no_model.err().unwrap().to_string().contains("needs a language model"));
    let (a, e) = nothing();
    let no_voice = Interpreter::start(&speech, None, InterpreterOptions { to: "eo".into(), translate: false, ..Default::default() }, a, e);
    let message = no_voice.err().unwrap().to_string();
    assert!(message.contains("speaks eo"), "{message}");
    // A language model that is not there: the line is reported as failed, nothing is said.
    let events = Arc::new(Mutex::new(Vec::new()));
    let log = events.clone();
    let nowhere = Llm::new(tacet_assist::llm::LlmSettings { url: "http://127.0.0.1:9".into(), model: "m".into(), ..Default::default() });
    let interpreter = Interpreter::start(&speech, Some(nowhere), options, |_| panic!("nothing should be said"), move |event| log.lock().unwrap().push(event)).unwrap();
    interpreter.say(3, "Hello.");
    interpreter.finish();
    assert!(matches!(&events.lock().unwrap()[..], [InterpreterEvent::Failed { id: 3, .. }]));
}
