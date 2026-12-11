//! Listening: the meeting in progress, and the interpreter that speaks for the user.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Result};
use tacet_assist::calendar;
use tacet_assist::interpret::Interpreter;
use tacet_assist::live::{LiveEvent, LiveOptions, LiveSession};
use tacet_assist::llm::Llm;
use tacet_assist::meetings::{Bookmark, Meeting, MeetingInfo, Source};
use tacet_assist::segment::SegmenterOptions;
use tacet_assist::transcribe::TranscriberOptions;
use tacet_assist::transcript::{Channel, TalkShare};
use tacet_assist::translate::LiveTranslator;
use tacet_audio::{TapReader, TapSource};
use tacet_core::SAMPLE_RATE;

use crate::{App, AppEvent, LiveState};

struct LiveCache {
    segments: usize,
    talk_time: Vec<TalkShare>,
    words: usize,
    speakers: Vec<String>,
}

pub(crate) struct LiveMeeting {
    pub meeting: Meeting,
    pub automatic: bool,
    session: Arc<LiveSession>,
    began: Instant,
    stop: Arc<AtomicBool>,
    pump: Option<JoinHandle<()>>,
    translator: Arc<Mutex<Option<LiveTranslator>>>,
    translations: Arc<Mutex<HashMap<u64, String>>>,
    bookmarks: Arc<Mutex<Vec<Bookmark>>>,
    cache: Mutex<LiveCache>,
}

pub(crate) struct Interpreting {
    session: Arc<LiveSession>,
    stop: Arc<AtomicBool>,
    pump: Option<JoinHandle<()>>,
    interpreter: Arc<Mutex<Option<Interpreter>>>,
}

/// Carry what the engine hears to a listening session until told to stop. `now_and_then` is
/// called every twenty seconds or so.
fn pump(
    session: Arc<LiveSession>,
    mut me: TapReader,
    mut them: Option<TapReader>,
    stop: Arc<AtomicBool>,
    mut now_and_then: impl FnMut() + Send + 'static,
) -> Result<JoinHandle<()>> {
    Ok(std::thread::Builder::new().name("tacet-listen".into()).spawn(move || {
        let mut buffer = Vec::new();
        let mut last = Instant::now();
        while !stop.load(Ordering::Relaxed) {
            buffer.clear();
            if me.read(&mut buffer) > 0 {
                session.feed(Channel::Me, &buffer, SAMPLE_RATE as u32);
            }
            if let Some(them) = them.as_mut() {
                buffer.clear();
                if them.read(&mut buffer) > 0 {
                    session.feed(Channel::Them, &buffer, SAMPLE_RATE as u32);
                }
            }
            if last.elapsed() > Duration::from_secs(20) {
                last = Instant::now();
                now_and_then();
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    })?)
}

impl App {
    pub(crate) fn transcriber_options(&self) -> TranscriberOptions {
        let assistant = self.settings().assistant;
        TranscriberOptions {
            model: assistant.transcriber.filter(|m| !m.trim().is_empty()),
            language: assistant.language.filter(|l| !l.trim().is_empty()),
            threads: 0,
        }
    }

    /// Start a meeting: from now on what is said is written down. The engine is started when
    /// it is not running.
    pub fn start_meeting(&self) -> Result<MeetingInfo> {
        self.start_meeting_titled(None)
    }

    /// Start a meeting with an explicit title (e.g. from an upcoming calendar event).
    pub fn start_meeting_titled(&self, title: Option<&str>) -> Result<MeetingInfo> {
        let app = self.calls_in_progress().into_iter().next();
        self.begin_meeting_inner(app.as_deref(), false, title)
    }

    pub(crate) fn begin_meeting(&self, call_app: Option<&str>, automatic: bool) -> Result<MeetingInfo> {
        self.begin_meeting_inner(call_app, automatic, None)
    }

    fn begin_meeting_inner(&self, call_app: Option<&str>, automatic: bool, title: Option<&str>) -> Result<MeetingInfo> {
        // Nothing is announced while the meeting is being set up under lock: whoever hears an
        // announcement may ask about the meeting straight away. So the engine starts first.
        let was_running = self.engine_running();
        self.start_engine();
        let mut problems = Vec::new();
        let mut live = self.0.live.lock().unwrap();
        if let Some(live) = live.as_ref() {
            return Ok(live.meeting.info());
        }
        let assistant = self.settings().assistant;

        // Hear both sides from this moment on (the other side is whatever the loudspeakers
        // play), before the speech models are loaded: that can take several seconds the first
        // time, and what is said meanwhile must not be lost.
        self.0.listening.store(true, Ordering::Relaxed);
        self.apply_engine_config();
        let not_after_all = || {
            self.0.listening.store(false, Ordering::Relaxed);
            self.apply_engine_config();
        };
        let cleanup_engine = |app: &App| {
            if !was_running {
                let engine = app.0.engine.lock().unwrap().take();
                if engine.is_some() {
                    drop(engine);
                    app.emit(AppEvent::Engine { running: false });
                }
            }
        };
        let taps = self.0.engine.lock().unwrap().as_ref().map(|engine| {
            (engine.open_tap(TapSource::MicrophoneProcessed, 60.0), engine.open_tap(TapSource::SpeakerProcessed, 60.0))
        });
        let Some((me, them)) = taps else {
            not_after_all();
            bail!("The audio engine is not running.");
        };
        let began = Instant::now();

        let mut meeting = match self.0.meetings.create(Source::Live, call_app, None) {
            Ok(meeting) => meeting,
            Err(e) => {
                not_after_all();
                return Err(e);
            }
        };
        if let Some(custom) = title.map(str::trim).filter(|t| !t.is_empty()) {
            meeting.rename(custom);
        } else if !assistant.calendar_ics.trim().is_empty() {
            if let Ok(events) = calendar::load_upcoming(&assistant.calendar_ics, 2) {
                let now_ts = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_secs() as i64)
                    .unwrap_or(0);
                if let Some(ev) = calendar::active_event(&events, now_ts) {
                    meeting.rename(&ev.title);
                }
            }
        }
        let id = meeting.id.clone();
        let folder = match assistant.record_audio.then(|| self.0.meetings.folder(&id)).transpose() {
            Ok(folder) => folder,
            Err(e) => {
                let _ = self.0.meetings.delete(&id);
                not_after_all();
                return Err(e);
            }
        };
        let options = LiveOptions {
            transcriber: self.transcriber_options(),
            label_speakers: assistant.label_speakers,
            interim: assistant.interim,
            my_name: assistant.my_name.clone(),
            realtime: true,
            record_to: folder,
            known_voices: self.voice_directory(),
            ..Default::default()
        };

        let translator: Arc<Mutex<Option<LiveTranslator>>> = Arc::default();
        let translations: Arc<Mutex<HashMap<u64, String>>> = Arc::default();
        let (weak, slot, meeting_id) = (Arc::downgrade(&self.0), translator.clone(), id.clone());
        let started = LiveSession::start(&self.0.speech, options, move |event| {
            if let LiveEvent::Segment { segment } = &event {
                if segment.channel == Channel::Them {
                    if let Some(translator) = slot.lock().unwrap().as_ref() {
                        translator.push(segment.id, &segment.text);
                    }
                }
            }
            if let Some(app) = App::from_weak(&weak) {
                app.emit(AppEvent::Live { meeting: meeting_id.clone(), event });
            }
        });
        let session = match started {
            Ok(session) => Arc::new(session),
            Err(e) => {
                let _ = self.0.meetings.delete(&id);
                not_after_all();
                drop(live);
                cleanup_engine(self);
                return Err(e);
            }
        };

        // Captions in the user's language, when wanted and a language model is set up.
        if let Some(to) = assistant.translate_captions_to.as_deref().map(str::trim).filter(|to| !to.is_empty()) {
            let (weak, done, shared, meeting_id) = (Arc::downgrade(&self.0), translations.clone(), session.transcript(), id.clone());
            let last_err = Arc::new(Mutex::new(None::<Instant>));
            let started = LiveTranslator::start(Llm::new(assistant.llm.clone()), to.to_string(), move |segment, outcome| {
                let text = match outcome {
                    Ok(text) => text,
                    Err(e) => {
                        let mut guard = last_err.lock().unwrap();
                        if guard.is_none_or(|t| t.elapsed() >= Duration::from_secs(30)) {
                            *guard = Some(Instant::now());
                            if let Some(app) = App::from_weak(&weak) {
                                app.problem(format!("Caption translation failed: {e:#}"));
                            }
                        }
                        return;
                    }
                };
                done.lock().unwrap().insert(segment, text.clone());
                if let Some(line) = shared.lock().unwrap().segment_mut(segment) {
                    line.translation = Some(text.clone());
                }
                if let Some(app) = App::from_weak(&weak) {
                    app.emit(AppEvent::Translation { meeting: meeting_id.clone(), segment, text });
                }
            });
            match started {
                Ok(started) => *translator.lock().unwrap() = Some(started),
                Err(e) => problems.push(format!("Captions cannot be translated: {e:#}")),
            }
        }

        // Keep what has been said so far, so that a crash or a power cut loses little.
        let stop = Arc::new(AtomicBool::new(false));
        let bookmarks: Arc<Mutex<Vec<Bookmark>>> = Arc::default();
        let (weak, shared, shared_bookmarks, mut snapshot) =
            (Arc::downgrade(&self.0), session.transcript(), bookmarks.clone(), meeting.clone());
        let save = move || {
            snapshot.transcript = shared.lock().unwrap().clone();
            snapshot.bookmarks = shared_bookmarks.lock().unwrap().clone();
            snapshot.seconds = began.elapsed().as_secs_f64();
            if let Some(app) = App::from_weak(&weak) {
                if !snapshot.transcript.is_empty() || !snapshot.bookmarks.is_empty() {
                    let _ = app.0.meetings.save(&snapshot);
                }
            }
        };
        let pump = match pump(session.clone(), me, Some(them), stop.clone(), save) {
            Ok(pump) => pump,
            Err(e) => {
                let _ = self.0.meetings.delete(&id);
                not_after_all();
                drop(live);
                cleanup_engine(self);
                return Err(e);
            }
        };
        let info = meeting.info();
        *live = Some(LiveMeeting {
            meeting,
            automatic,
            session,
            began,
            stop,
            pump: Some(pump),
            translator,
            translations,
            bookmarks,
            cache: Mutex::new(LiveCache { segments: usize::MAX, talk_time: Vec::new(), words: 0, speakers: Vec::new() }),
        });
        drop(live);
        self.emit(AppEvent::MeetingStarted { meeting: info.clone() });
        for message in problems {
            self.problem(message);
        }
        Ok(info)
    }

    /// The meeting in progress, if there is one.
    pub fn live_state(&self) -> Option<LiveState> {
        let live = self.0.live.lock().unwrap();
        let live = live.as_ref()?;
        let transcript_arc = live.session.transcript();
        let mut cache = live.cache.lock().unwrap();
        let transcript = transcript_arc.lock().unwrap();
        if cache.segments != transcript.segments.len() {
            cache.segments = transcript.segments.len();
            cache.talk_time = transcript.talk_time();
            cache.words = transcript.word_count();
            cache.speakers = transcript.speakers.iter().map(|s| s.name.clone()).collect();
        }
        drop(transcript);
        let mut info = live.meeting.info();
        let bookmarks = live.bookmarks.lock().unwrap().clone();
        info.seconds = live.began.elapsed().as_secs_f64();
        info.words = cache.words;
        info.speakers = cache.speakers.clone();
        info.bookmarks = bookmarks.len();
        let talk_time = cache.talk_time.clone();
        drop(cache);
        Some(LiveState {
            meeting: info,
            seconds: live.began.elapsed().as_secs_f64(),
            status: live.session.status(),
            talk_time,
            bookmarks,
            automatic: live.automatic,
        })
    }

    /// Pin the current moment of the live meeting (auto-capturing the latest spoken line if
    /// `note` is empty) so it stands out in notes, exports, and the meeting timeline.
    pub fn pin_live_moment(&self, note: Option<&str>) -> Result<Bookmark> {
        let (bookmark, id) = {
            let guard = self.0.live.lock().unwrap();
            let Some(live) = guard.as_ref() else {
                bail!("No meeting is currently in progress.");
            };
            let elapsed = live.began.elapsed().as_secs_f64();
            let trimmed = note.map(str::trim).filter(|s| !s.is_empty());
            let label = match trimmed {
                Some(custom) => custom.to_string(),
                None => {
                    let transcript = live.session.transcript();
                    let t = transcript.lock().unwrap();
                    match t.segments.last() {
                        Some(seg) if !seg.text.trim().is_empty() => {
                            let speaker = t.speaker_name(&seg.speaker);
                            let raw = format!("{speaker}: {}", seg.text.trim());
                            if raw.chars().count() <= 120 {
                                raw
                            } else {
                                let cut: String = raw.chars().take(119).collect();
                                format!("{cut}…")
                            }
                        }
                        _ => "Pinned moment".to_string(),
                    }
                }
            };
            let bookmark = Bookmark { start: elapsed, note: label };
            {
                let mut list = live.bookmarks.lock().unwrap();
                let pos = list.iter().position(|b| b.start > bookmark.start).unwrap_or(list.len());
                list.insert(pos, bookmark.clone());
            }
            (bookmark, live.meeting.id.clone())
        };
        self.emit(AppEvent::MeetingsChanged { id });
        Ok(bookmark)
    }

    /// What has been said so far in the meeting in progress.
    pub fn live_meeting(&self) -> Option<Meeting> {
        let live = self.0.live.lock().unwrap();
        let live = live.as_ref()?;
        let mut meeting = live.meeting.clone();
        meeting.transcript = live.session.transcript().lock().unwrap().clone();
        meeting.bookmarks = live.bookmarks.lock().unwrap().clone();
        meeting.seconds = live.began.elapsed().as_secs_f64();
        Some(meeting)
    }

    /// End the meeting in progress and keep it. Returns nothing when no meeting was running
    /// or nothing was said in it. Notes are written afterwards when the settings say so.
    pub fn stop_meeting(&self) -> Result<Option<MeetingInfo>> {
        let Some(mut live) = self.0.live.lock().unwrap().take() else {
            return Ok(None);
        };
        live.stop.store(true, Ordering::Relaxed);
        if let Some(pump) = live.pump.take() {
            let _ = pump.join();
        }
        self.0.listening.store(false, Ordering::Relaxed);
        self.apply_engine_config();
        let mut meeting = live.meeting;
        let id = meeting.id.clone();

        let session = Arc::try_unwrap(live.session).map_err(|_| anyhow!("The meeting is still in use."))?;
        let outcome = session.finish();
        // Lines still being translated are waited for.
        let translator = live.translator.lock().unwrap().take();
        if let Some(translator) = translator {
            translator.finish();
        }
        let outcome = match outcome {
            Ok(outcome) => outcome,
            Err(e) => {
                self.emit(AppEvent::MeetingEnded { id, meeting: None });
                return Err(e);
            }
        };
        meeting.transcript = outcome.transcript;
        meeting.bookmarks = live.bookmarks.lock().unwrap().clone();
        meeting.speaker_prints = outcome.speaker_prints;
        meeting.seconds = outcome.seconds;
        {
            let translations = live.translations.lock().unwrap();
            for segment in &mut meeting.transcript.segments {
                if let Some(text) = translations.get(&segment.id) {
                    segment.translation = Some(text.clone());
                }
            }
        }

        if meeting.transcript.is_empty() {
            // Nobody said anything: there is nothing worth keeping.
            let _ = self.0.meetings.delete(&id);
            self.emit(AppEvent::MeetingEnded { id, meeting: None });
            return Ok(None);
        }
        if let Some(recording) = &outcome.recording {
            self.0.meetings.adopt_recording(&mut meeting, recording)?;
        }
        self.0.meetings.save(&meeting)?;
        let info = meeting.info();
        self.emit(AppEvent::MeetingEnded { id: id.clone(), meeting: Some(info.clone()) });
        self.emit(AppEvent::MeetingsChanged { id: id.clone() });
        if self.settings().assistant.notes_automatically {
            self.write_notes(&id);
        }
        Ok(Some(info))
    }

    // -----------------------------------------------------------------------------------
    // The interpreter
    // -----------------------------------------------------------------------------------

    pub fn interpreter_running(&self) -> bool {
        self.0.interpreting.lock().unwrap().is_some()
    }

    /// Start speaking for the user: what they say reaches the other side in the chosen
    /// language (or, without translation, in a clear synthetic voice), not in their own.
    pub fn start_interpreter(&self) -> Result<()> {
        // As with meetings: the engine starts, and says so, before anything is locked.
        self.start_engine();
        let mut interpreting = self.0.interpreting.lock().unwrap();
        if interpreting.is_some() {
            return Ok(());
        }
        let settings = self.settings();
        let options = settings.interpreter.clone();
        let llm = options.translate.then(|| Llm::new(settings.assistant.llm.clone()));
        let (speaker, reporter) = (Arc::downgrade(&self.0), Arc::downgrade(&self.0));
        let interpreter = Interpreter::start(
            &self.0.speech,
            llm,
            options.clone(),
            move |audio| {
                if let Some(app) = App::from_weak(&speaker) {
                    if let Some(engine) = app.0.engine.lock().unwrap().as_ref() {
                        engine.inject(audio);
                    }
                }
            },
            move |event| {
                if let Some(app) = App::from_weak(&reporter) {
                    app.emit(AppEvent::Interpreted { event });
                }
            },
        )?;
        let interpreter = Arc::new(Mutex::new(Some(interpreter)));

        // Its own ears: only the user's side, no speaker labels, no half-finished text.
        let mut transcriber = self.transcriber_options();
        if let Some(from) = options.from.as_deref().map(str::trim).filter(|f| !f.is_empty()) {
            transcriber.language = Some(from.to_string());
        }
        // Snappier endpointing for live interpreter / second voice: shorter silence & clause
        // caps cut perceived turn-around latency nearly in half during natural conversation.
        let listen = LiveOptions {
            transcriber,
            segmenter: SegmenterOptions { min_silence: 0.30, max_speech: 6.5, ..Default::default() },
            label_speakers: false,
            interim: false,
            realtime: true,
            record_to: None,
            ..Default::default()
        };
        let voice = interpreter.clone();
        let session = Arc::new(LiveSession::start(&self.0.speech, listen, move |event| {
            if let LiveEvent::Segment { segment } = event {
                if segment.channel == Channel::Me {
                    if let Some(interpreter) = voice.lock().unwrap().as_ref() {
                        interpreter.say(segment.id, &segment.text);
                    }
                }
            }
        })?);

        let tap = self.0.engine.lock().unwrap().as_ref().map(|engine| {
            engine.withhold_voice(true);
            engine.open_tap(TapSource::MicrophoneProcessed, 30.0)
        });
        let Some(me) = tap else { bail!("The audio engine is not running.") };
        let stop = Arc::new(AtomicBool::new(false));
        let pump = pump(session.clone(), me, None, stop.clone(), || {})?;
        *interpreting = Some(Interpreting { session, stop, pump: Some(pump), interpreter });
        drop(interpreting);
        self.emit(AppEvent::Interpreter { running: true });
        Ok(())
    }

    /// Stop speaking for the user: their own voice is heard again.
    pub fn stop_interpreter(&self) {
        let Some(mut interpreting) = self.0.interpreting.lock().unwrap().take() else {
            return;
        };
        interpreting.stop.store(true, Ordering::Relaxed);
        if let Some(pump) = interpreting.pump.take() {
            let _ = pump.join();
        }
        // What is half said is dropped: the user wants their own voice back now.
        let interpreter = interpreting.interpreter.lock().unwrap().take();
        drop(interpreter);
        drop(interpreting.session);
        if let Some(engine) = self.0.engine.lock().unwrap().as_ref() {
            engine.clear_inject();
            engine.withhold_voice(false);
        }
        self.emit(AppEvent::Interpreter { running: false });
    }
}
