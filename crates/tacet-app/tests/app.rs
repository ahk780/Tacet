//! The whole application, driven the way its window drives it, with prepared audio standing
//! in for the microphone and for the other side of a call, and a stand-in language model.
//! Needs the speech models; without them the test says so and passes.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::{json, Map, Value};
use tacet_app::{App, AppEvent, AppOptions};
use tacet_assist::audio::convert_rate;
use tacet_assist::export::ExportFormat;
use tacet_assist::llm::mock::MockServer;
use tacet_assist::llm::LlmApi;
use tacet_assist::models::{self, ModelStore};
use tacet_assist::transcript::Channel;
use tacet_audio::{SubstituteSink, SubstituteSource, Substitutes};

fn models_dir() -> Option<PathBuf> {
    let dir = std::env::var_os("TACET_MODELS_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models"));
    let store = ModelStore::new(dir.clone());
    for id in ["silero-vad", "parakeet-v3", "titanet-small", "pyannote-segmentation", "supertonic"] {
        if !store.is_installed(models::find(id).expect("known model")) {
            eprintln!("skipped: the model \"{id}\" is not installed");
            return None;
        }
    }
    Some(dir)
}

fn words(text: &str) -> Vec<String> {
    text.to_lowercase().split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).map(str::to_string).collect()
}

/// The share of the words of `said` that turn up in `heard`.
fn found(said: &str, heard: &str) -> f32 {
    let heard = words(heard);
    let said = words(said);
    said.iter().filter(|w| heard.contains(w)).count() as f32 / said.len().max(1) as f32
}

/// A language model that always knows what to say: notes when notes are asked for, the
/// numbered lines back in "German" when a batch is to be translated, and so on.
fn language_model() -> MockServer {
    MockServer::start(
        LlmApi::Ollama,
        Box::new(|_, body| {
            let system = body["messages"][0]["content"].as_str().unwrap_or_default().to_lowercase();
            let last = body["messages"].as_array().and_then(|m| m.last()).map(|m| m["content"].as_str().unwrap_or_default().to_string()).unwrap_or_default();
            if body["format"]["properties"].get("key_points").is_some() {
                let notes = json!({
                    "title": "Travel budget review",
                    "summary": "The team agreed to cut travel costs.",
                    "key_points": ["Travel costs go down by ten percent."],
                    "decisions": ["Cut travel costs."],
                    "action_items": [{ "task": "Send the updated numbers", "owner": "Sam", "due": "Friday" }],
                    "questions": [],
                    "topics": [{ "title": "Budget", "start": "0:07", "summary": "Travel costs." }]
                });
                (200, notes.to_string())
            } else if body.get("format").is_some() {
                let mut out = Map::new();
                for line in last.lines() {
                    if let Some((number, text)) = line.split_once(": ") {
                        out.insert(number.to_string(), json!(format!("DE {text}")));
                    }
                }
                (200, Value::Object(out).to_string())
            } else if system.contains("translat") {
                (200, format!("DE {last}"))
            } else {
                (200, "Sam will send the updated numbers by Friday.".to_string())
            }
        }),
    )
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

#[test]
fn the_whole_application_works_without_hardware() {
    let Some(models_dir) = models_dir() else { return };
    let assets = Path::new(env!("CARGO_MANIFEST_DIR")).join("../tacet-assist/tests/assets");
    let script: Value = serde_json::from_str(&std::fs::read_to_string(assets.join("call.json")).unwrap()).unwrap();
    let lines = script["call"].as_array().unwrap();
    let said_by = |who: &str| -> String {
        lines.iter().filter(|l| l["who"] == who).map(|l| l["text"].as_str().unwrap()).collect::<Vec<_>>().join(" ")
    };

    // The call: the user on the left, everyone else on the right.
    let mut reader = hound::WavReader::open(assets.join("call.wav")).unwrap();
    let rate = reader.spec().sample_rate;
    let all: Vec<f32> = reader.samples::<i16>().map(|s| s.unwrap() as f32 / 32768.0).collect();
    let me = convert_rate(&all.iter().step_by(2).copied().collect::<Vec<_>>(), rate, 48_000);
    let them = convert_rate(&all.iter().skip(1).step_by(2).copied().collect::<Vec<_>>(), rate, 48_000);
    let call_seconds = me.len() as f32 / 48_000.0;
    let cable = SubstituteSink::new("test cable", 48_000);

    let folder = std::env::temp_dir().join(format!("tacet-app-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&folder);
    let options = AppOptions {
        models_dir,
        substitutes: Substitutes {
            microphone: Some(SubstituteSource::new("test microphone", me, 48_000)),
            speaker_source: Some(SubstituteSource::new("test call", them, 48_000)),
            virtual_microphone: Some(cable.clone()),
            ..Default::default()
        },
        ..AppOptions::within(&folder)
    };
    let server = language_model();
    let events: Arc<Mutex<Vec<AppEvent>>> = Arc::default();
    let log = events.clone();
    // Like the desktop app's tray, this listener asks the application about itself the moment
    // it hears something. That must never hang, whatever the application is in the middle of.
    let itself: Arc<std::sync::OnceLock<App>> = Arc::default();
    let asking = itself.clone();
    let app = App::open(options.clone(), move |event| {
        if let Some(app) = asking.get() {
            if !matches!(event, AppEvent::Live { .. } | AppEvent::Job { .. } | AppEvent::JobText { .. }) {
                let _ = (app.state(), app.settings(), app.jobs());
            }
        }
        log.lock().unwrap().push(event);
    });
    let _ = itself.set(app.clone());
    let count = |events: &Arc<Mutex<Vec<AppEvent>>>, wanted: &dyn Fn(&AppEvent) -> bool| events.lock().unwrap().iter().filter(|e| wanted(e)).count();

    app.change_settings(|s| {
        s.assistant.llm = server.settings();
        s.assistant.my_name = "Sam".into();
        s.assistant.translate_captions_to = Some("de".into());
        s.assistant.record_audio = true;
        s.interpreter.to = "en".into();
        s.interpreter.translate = false;
    })
    .unwrap();
    assert!(folder.join("settings.json").is_file());
    assert!(!app.engine_running() && app.state().meeting.is_none());

    // ------------------------------------------------------------------ a meeting
    let asked = std::time::Instant::now();
    let started = app.start_meeting().unwrap();
    assert!(app.engine_running(), "starting a meeting starts the engine");
    assert_eq!(app.start_meeting().unwrap().id, started.id, "there is one meeting at a time");
    assert!(app.delete_meeting(&started.id).is_err(), "a running meeting cannot be deleted");
    assert!(app.edit_meeting(&started.id, |_| Ok(())).is_err(), "nor changed: it is still being written");
    std::thread::sleep(Duration::from_secs_f32(call_seconds * 0.5));
    let state = app.state();
    let live = state.meeting.expect("a meeting is running");
    assert!(live.status.segments >= 2, "{:?}", live.status);
    assert!(live.seconds > 5.0 && !live.automatic);
    assert!(!live.talk_time.is_empty());
    assert!(state.engine.unwrap().speaker.input_device.is_some(), "the other side is being listened to");
    // A question can be asked while the meeting is still going on.
    app.ask(&started.id, "Who sends the numbers?", Vec::new());
    std::thread::sleep(Duration::from_secs_f32(call_seconds * 0.5 + 1.5));
    let until_the_end = asked.elapsed().as_secs_f64();
    let ended = app.stop_meeting().unwrap().expect("something was said");
    let all_told = asked.elapsed().as_secs_f64();
    assert_eq!(ended.id, started.id);
    assert!(app.stop_meeting().unwrap().is_none());
    app.wait_for_jobs();

    let meeting = app.meeting(&started.id).unwrap();
    let transcript = &meeting.transcript;
    let heard = |channel: Channel| -> String {
        transcript.segments.iter().filter(|s| s.channel == channel).map(|s| s.text.as_str()).collect::<Vec<_>>().join(" ")
    };
    assert!(found(&said_by("me"), &heard(Channel::Me)) > 0.9, "me: {}", heard(Channel::Me));
    // The meeting listens from the moment it is asked for, not from when the speech models are
    // ready (which takes many seconds when they are read from disk for the first time): the
    // user's first sentence stands in the transcript at the time it was said.
    let first = transcript.segments.iter().find(|s| s.channel == Channel::Me).unwrap();
    let scripted = lines.iter().find(|l| l["who"] == "me").unwrap()["start"].as_f64().unwrap();
    eprintln!("the first sentence was said at {scripted:.1} s and stands at {:.1} s", first.start);
    assert!((first.start - scripted).abs() < 1.0, "said at {scripted:.1} s, written at {:.1} s", first.start);
    assert!(found(&said_by("them"), &heard(Channel::Them)) > 0.9, "them: {}", heard(Channel::Them));
    assert!(found(&said_by("them"), &heard(Channel::Me)) < 0.5, "the two sides are kept apart");
    assert_eq!(transcript.speaker_name("me"), "Sam");
    let others = transcript.speakers.iter().filter(|s| s.key != "me").count();
    assert_eq!(others, 2, "{:?}", transcript.speakers);
    // The meeting lasted from when it was asked for to when it was ended, however long the
    // speech models took to load in between (many seconds when they are read from disk anew).
    assert!(meeting.seconds > until_the_end - 1.5 && meeting.seconds < all_told + 0.5, "{} s, ended after {until_the_end:.1} to {all_told:.1} s", meeting.seconds);
    // Captions were translated as they arrived; the user's own lines were left alone.
    for line in &transcript.segments {
        match line.channel {
            Channel::Them => assert_eq!(line.translation.as_deref(), Some(format!("DE {}", line.text).as_str())),
            _ => assert_eq!(line.translation, None),
        }
    }
    assert!(count(&events, &|e| matches!(e, AppEvent::Translation { .. })) >= 3);
    assert!(count(&events, &|e| matches!(e, AppEvent::Live { .. })) >= transcript.segments.len());
    // The sound was kept, and the notes were written without being asked for.
    let recording = app.recording(&meeting.id).unwrap().expect("the recording");
    assert!(std::fs::metadata(&recording).unwrap().len() > 100_000);
    let notes = meeting.notes.as_ref().expect("notes");
    assert_eq!(meeting.title, "Travel budget review");
    assert_eq!(notes.action_items[0].owner.as_deref(), Some("Sam"));
    let answered = events.lock().unwrap().iter().any(|e| matches!(e, AppEvent::JobDone { job, error: None, result } if job.what == "ask" && result["answer"] == "Sam will send the updated numbers by Friday."));
    assert!(answered, "the question asked during the meeting was answered");
    assert!(count(&events, &|e| matches!(e, AppEvent::JobText { .. })) >= 1);
    // While the user spoke, the cleaned-up voice went to the virtual microphone.
    assert!(tacet_assist::audio::level_db(&cable.snapshot()) > -50.0);
    // After the meeting the other side is no longer listened to.
    assert!(wait_until(5.0, || app.engine_status().is_some_and(|s| s.speaker.input_device.is_none())));

    // ------------------------------------------------------------------ afterwards
    app.translate_meeting(&meeting.id, "fr", true);
    app.wait_for_jobs();
    let translated = app.meeting(&meeting.id).unwrap();
    assert!(translated.transcript.segments.iter().all(|s| s.translation.as_deref() == Some(format!("DE {}", s.text).as_str())));
    assert_eq!(translated.title, "Travel budget review");

    let renamed = app.edit_meeting(&meeting.id, |m| { m.rename("Budget call"); Ok(()) }).unwrap();
    assert!(!renamed.automatic_title);
    assert_eq!(app.meetings()[0].title, "Budget call");
    assert_eq!(app.search_meetings("travel costs", 10).len(), 1);
    assert!(app.search_meetings("zebra", 10).is_empty());
    for format in ExportFormat::ALL {
        let path = app.export_meeting(&meeting.id, format, &folder).unwrap();
        assert!(std::fs::metadata(&path).unwrap().len() > 200, "{}", path.display());
    }

    // A recording brought in from a file becomes a meeting of its own, with notes.
    app.import_recording(&assets.join("call.wav"), true);
    app.wait_for_jobs();
    let list = app.meetings();
    assert_eq!(list.len(), 2, "{list:?}");
    let imported = app.meeting(&list[0].id).unwrap();
    assert_eq!(imported.file_name.as_deref(), Some("call.wav"));
    assert!(found(&said_by("them"), &imported.transcript.to_text(false)) > 0.9);
    assert!(imported.notes.is_some());
    // What cannot be read is reported, and nothing is left behind.
    app.import_recording(&folder.join("settings.json"), false);
    app.wait_for_jobs();
    assert!(events.lock().unwrap().iter().any(|e| matches!(e, AppEvent::JobDone { job, error: Some(_), .. } if job.what == "import")));
    assert_eq!(app.meetings().len(), 2);
    app.delete_recording(&meeting.id).unwrap();
    assert!(app.recording(&meeting.id).unwrap().is_none());
    app.delete_meeting(&list[0].id).unwrap();
    assert_eq!(app.meetings().len(), 1);

    // ------------------------------------------------------------------ the microphone test
    app.record_test(1.0);
    app.wait_for_jobs();
    let (original, cleaned) = app.test_recordings();
    assert!(original.is_file() && cleaned.is_file());

    // ------------------------------------------------------------------ the interpreter
    // The engine is started again so that the prepared "microphone" speaks from the start.
    app.stop_engine();
    assert!(!app.engine_running());
    let before = cable.snapshot().len();
    app.start_interpreter().unwrap();
    assert!(app.state().interpreter_running && app.engine_running());
    let spoken = |events: &Arc<Mutex<Vec<AppEvent>>>| count(events, &|e| matches!(e, AppEvent::Interpreted { event: tacet_assist::interpret::InterpreterEvent::Spoken { .. } }));
    assert!(wait_until(20.0, || spoken(&events) >= 1), "the interpreter said nothing");
    // Let what it said play out.
    assert!(wait_until(15.0, || app.state().interpreter_waiting == 0.0));
    std::thread::sleep(Duration::from_millis(300));
    app.stop_interpreter();
    assert!(!app.interpreter_running());
    let to_the_other_side = cable.snapshot()[before..].to_vec();
    let first_line = lines.iter().find(|l| l["who"] == "me").unwrap();
    // Before the interpreter spoke, the other side heard nothing: the user's own voice was held back.
    let own_voice = &to_the_other_side[..(first_line["end"].as_f64().unwrap() * 48_000.0) as usize];
    assert!(tacet_assist::audio::level_db(own_voice) < -70.0, "{} dBFS", tacet_assist::audio::level_db(own_voice));
    // Then it heard the user's sentence, in the other voice.
    let speech = tacet_assist::speech::Speech::new(ModelStore::new(options.models_dir.clone()));
    let text = speech.transcriber(&Default::default()).unwrap().recognise(&convert_rate(&to_the_other_side, 48_000, 16_000)).text;
    assert!(found(first_line["text"].as_str().unwrap(), &text) > 0.85, "{text}");

    // ------------------------------------------------------------------ memory
    // Everything has ended, so nothing holds a speech model any longer: all of them can be
    // let go. (The application does this by itself after a few idle minutes.)
    assert!(app.speech().loaded() >= 2, "the models of the meeting are still in memory for the next one");
    app.speech().release_idle(Duration::ZERO);
    assert_eq!(app.speech().loaded(), 0, "something still holds a model after everything ended");

    // ------------------------------------------------------------------ next time
    app.close();
    assert!(!app.engine_running());
    let again = App::open(options, |_| {});
    assert_eq!(again.settings(), app.settings());
    assert_eq!(again.settings().assistant.my_name, "Sam");
    assert_eq!(again.meetings().len(), 1);
    again.close();
    let _ = std::fs::remove_dir_all(&folder);
}
