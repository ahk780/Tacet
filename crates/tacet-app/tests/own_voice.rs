//! A sample of the user's own voice: made only by reading aloud the sentences shown, kept from
//! one run to the next, and used by the interpreter to speak in a voice modelled on it.
//! A ready-made voice plays the reader. Needs the speech models; without them the test says so
//! and passes.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use tacet_app::{App, AppEvent, AppOptions};
use tacet_assist::audio::{convert_rate, read_audio};
use tacet_assist::interpret::InterpreterEvent;
use tacet_assist::models::{self, ModelStore};
use tacet_assist::speakers::{similarity, SpeakerEncoder};
use tacet_assist::speech::Speech;
use tacet_assist::voice::{SpeakOptions, NO_SAMPLE, SAMPLE_SENTENCES};
use tacet_audio::{SubstituteSink, SubstituteSource, Substitutes};

fn models_dir() -> Option<PathBuf> {
    let dir = std::env::var_os("TACET_MODELS_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models"));
    let store = ModelStore::new(dir.clone());
    for id in ["silero-vad", "parakeet-v3", "titanet-small", "kokoro", "pocket-tts"] {
        if !store.is_installed(models::find(id).expect("known model")) {
            eprintln!("skipped: the model \"{id}\" is not installed");
            return None;
        }
    }
    Some(dir)
}

fn wait_until(seconds: f32, mut done: impl FnMut() -> bool) -> bool {
    let began = Instant::now();
    while began.elapsed().as_secs_f32() < seconds {
        if done() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    done()
}

/// How a job ended: its error, or none.
fn outcome(events: &Arc<Mutex<Vec<AppEvent>>>, job: u64) -> Option<Option<String>> {
    events.lock().unwrap().iter().find_map(|e| match e {
        AppEvent::JobDone { job: info, error, .. } if info.job == job => Some(error.clone()),
        _ => None,
    })
}

#[test]
fn a_voice_sample_is_made_by_reading_and_the_interpreter_speaks_with_it() {
    let Some(models_dir) = models_dir() else { return };
    let store = ModelStore::new(models_dir.clone());
    let speech = Speech::new(store.clone());
    let shown: Vec<String> = SAMPLE_SENTENCES[..3].iter().map(|s| s.to_string()).collect();
    let others: Vec<String> = SAMPLE_SENTENCES[3..6].iter().map(|s| s.to_string()).collect();

    // The "user" (a woman's ready-made voice) reads the sentences; a man's voice is the stranger.
    let ready_made = speech.voice(Some("kokoro")).unwrap();
    let voice_named = |name: &str| ready_made.voices().iter().find(|v| v.name.eq_ignore_ascii_case(name)).unwrap_or_else(|| panic!("no voice {name}")).id;
    let read_by = |voice: usize| ready_made.speak(&shown.join(" "), &SpeakOptions { voice, speed: 1.0, language: Some("en".into()) }).unwrap();
    let (reader, stranger) = (read_by(voice_named("Heart")), read_by(voice_named("Michael")));
    let mut microphone = vec![0.0f32; 48_000];
    microphone.extend(convert_rate(&reader.samples, reader.sample_rate, 48_000));
    microphone.extend(vec![0.0f32; 48_000 * 8]);

    let cable = SubstituteSink::new("test cable", 48_000);
    let folder = std::env::temp_dir().join(format!("tacet-voice-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&folder);
    let options = AppOptions {
        models_dir,
        substitutes: Substitutes {
            microphone: Some(SubstituteSource::new("test microphone", microphone, 48_000)),
            virtual_microphone: Some(cable.clone()),
            loudspeaker_loopback: Some(SubstituteSource::new("nothing playing", vec![0.0; 4_800], 48_000)),
            speaker_source: Some(SubstituteSource::new("nobody calling", vec![0.0; 4_800], 48_000)),
            loudspeakers: Some(SubstituteSink::new("test loudspeakers", 48_000)),
        },
        ..AppOptions::within(&folder)
    };
    let events: Arc<Mutex<Vec<AppEvent>>> = Arc::default();
    let log = events.clone();
    let app = App::open(options.clone(), move |event| log.lock().unwrap().push(event));
    app.change_settings(|s| {
        s.interpreter.to = "en".into();
        s.interpreter.translate = false;
        s.interpreter.voice_model = Some("pocket-tts".into());
    })
    .unwrap();
    // Have the model that checks the reading ready, so that recording begins at once.
    app.speech().transcriber(&Default::default()).unwrap();

    // ------------------------------------------------------------------ before there is a sample
    assert_eq!(app.voice_sample(), None);
    assert_eq!(app.start_interpreter().unwrap_err().to_string(), NO_SAMPLE);
    assert!(!app.interpreter_running());
    app.stop_engine();

    // Recording wants sentences to have been asked for, and Tacet to be on.
    let job = app.record_voice_sample();
    assert!(wait_until(5.0, || outcome(&events, job).is_some()));
    assert!(outcome(&events, job).unwrap().unwrap().contains("sentences"));
    let asked = app.voice_sample_text();
    assert_eq!(asked.len(), 3);
    assert!(asked.iter().all(|s| SAMPLE_SENTENCES.contains(&s.as_str())));
    let job = app.record_voice_sample();
    assert!(wait_until(5.0, || outcome(&events, job).is_some()));
    assert!(outcome(&events, job).unwrap().unwrap().contains("Switch Tacet on"));

    // ------------------------------------------------------------------ somebody reads something else
    // The sentences shown are not the ones heard: no sample is made of that.
    app.start_engine();
    assert!(app.engine_running());
    app.set_voice_sample_text(others.clone());
    let job = app.record_voice_sample();
    assert!(wait_until(45.0, || outcome(&events, job).is_some()), "the recording never ended");
    let refused = outcome(&events, job).unwrap().expect("other speech must be refused");
    assert!(refused.contains("did not sound like the sentences"), "{refused}");
    assert_eq!(app.voice_sample(), None);
    assert!(!app.speech().has_own_voice());
    app.stop_engine();

    // ------------------------------------------------------------------ the user reads the sentences
    app.start_engine();
    assert!(app.engine_running());
    app.set_voice_sample_text(shown.clone());
    let began = Instant::now();
    let job = app.record_voice_sample();
    assert!(wait_until(45.0, || outcome(&events, job).is_some()), "the recording never ended");
    assert_eq!(outcome(&events, job).unwrap(), None, "the reading was not accepted");
    let took = began.elapsed().as_secs_f32();
    assert!(took < reader.seconds() as f32 + 9.0, "recording ends when the reader does: {took:.1} s for a reading of {:.1} s", reader.seconds());
    let kept = app.voice_sample().expect("a sample is kept");
    assert!((kept.seconds - reader.seconds()).abs() < 1.5, "the sample holds the reading and little else: {:.1} s of {:.1} s", kept.seconds, reader.seconds());
    assert!(app.speech().has_own_voice());
    let file = folder.join("voice").join("sample.wav");
    assert!(file.is_file());
    app.stop_engine();

    // The kept sample is the reader's voice.
    let encoder = SpeakerEncoder::load(&store).unwrap();
    let print = |samples: &[f32], rate: u32| encoder.voiceprint(&convert_rate(samples, rate, 16_000)).expect("a voiceprint");
    let (of_reader, of_stranger) = (print(&reader.samples, reader.sample_rate), print(&stranger.samples, stranger.sample_rate));
    let sample = read_audio(&file).unwrap();
    let of_sample = print(&sample.samples, sample.sample_rate);
    let (own, foreign) = (similarity(&of_sample, &of_reader), similarity(&of_sample, &of_stranger));
    eprintln!("the kept sample: likeness to the reader {own:.2}, to a stranger {foreign:.2}");
    assert!(own > 0.6 && own > foreign + 0.3, "likeness to the reader {own:.2}, to a stranger {foreign:.2}");

    // ------------------------------------------------------------------ the interpreter speaks with it
    let before = cable.snapshot().len();
    app.start_interpreter().unwrap();
    let spoken = || {
        events.lock().unwrap().iter().filter(|e| matches!(e, AppEvent::Interpreted { event: InterpreterEvent::Spoken { .. } })).count()
    };
    let began = Instant::now();
    assert!(wait_until(60.0, || spoken() >= 1), "the interpreter said nothing");
    // Until the reader has finished and everything said for them has played out.
    assert!(wait_until(60.0, || began.elapsed().as_secs_f64() > reader.seconds() + 4.0 && app.state().interpreter_waiting == 0.0));
    std::thread::sleep(Duration::from_millis(300));
    // The sample cannot be thrown away while it is being spoken with.
    assert!(app.delete_voice_sample().unwrap_err().to_string().contains("Stop the interpreter"));
    app.stop_interpreter();
    let to_the_other_side = cable.snapshot()[before..].to_vec();
    let heard = speech.transcriber(&Default::default()).unwrap().recognise(&convert_rate(&to_the_other_side, 48_000, 16_000)).text;
    eprintln!("the other side heard: {heard}");
    assert!(tacet_assist::voice::is_a_reading_of(&shown.join(" "), &heard), "the other side heard: {heard}");
    let of_copy = print(&to_the_other_side, 48_000);
    let (own, foreign) = (similarity(&of_copy, &of_reader), similarity(&of_copy, &of_stranger));
    eprintln!("the voice the other side hears: likeness to the reader {own:.2}, to a stranger {foreign:.2}");
    assert!(own > 0.35 && own > foreign + 0.15, "likeness to the reader {own:.2}, to a stranger {foreign:.2}");

    // ------------------------------------------------------------------ next time, and deleting
    app.close();
    let again = App::open(options, |_| {});
    assert_eq!(again.voice_sample(), Some(kept));
    assert!(again.speech().has_own_voice(), "the sample is there again after a restart");
    again.delete_voice_sample().unwrap();
    assert_eq!(again.voice_sample(), None);
    assert!(!file.exists() && !again.speech().has_own_voice());
    assert_eq!(again.start_interpreter().unwrap_err().to_string(), NO_SAMPLE);
    again.close();
    let _ = std::fs::remove_dir_all(&folder);
}
