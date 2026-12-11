//! The Tacet application without its window. The desktop app and the command line both sit
//! on this: one place that knows the settings, runs the audio engine, listens to meetings,
//! keeps them, and does the slow work (notes, translation, downloads) off to the side.
//!
//! Everything that happens is announced as an [`AppEvent`]; whoever shows Tacet to the user
//! listens to those and asks [`App::state`] for the rest.

mod jobs;
mod meeting;
mod own_voice;
pub mod settings;

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::Duration;

use anyhow::{anyhow, Result};
use serde::Serialize;
use tacet_assist::calendar::{self, CalendarEvent};
use tacet_assist::interpret::InterpreterEvent;
use tacet_assist::isolator::{dpdfnet8_path, voxlock_dir, VoxLockIsolator};
use tacet_assist::live::{LiveEvent, LiveStatus};
use tacet_assist::llm::{self, Found, Llm};
use tacet_assist::meetings::{Bookmark, Meeting, MeetingHit, MeetingInfo, MeetingStore};
use tacet_assist::models::{ModelStatus, ModelStore};
use tacet_assist::speakers::{is_generic_speaker_name, KnownPerson, VoiceDirectory};
use tacet_assist::speech::Speech;
use tacet_assist::transcript::TalkShare;
use tacet_assist::webhook;
use tacet_audio::device::{resolve, DeviceSelector};
use tacet_audio::{
    active_apps, list_devices, DeviceInfo, Direction, Engine, EngineConfig, EngineStatus, IsolatorFactory, PipelineAssets, Substitutes,
};

pub use jobs::JobInfo;
pub use own_voice::VoiceSample;
pub use settings::{AssistantSettings, GeneralSettings, Settings};

/// Where the application keeps its things, and what stands in for devices in tests.
#[derive(Clone, Debug)]
pub struct AppOptions {
    pub data_dir: PathBuf,
    pub models_dir: PathBuf,
    pub meetings_dir: PathBuf,
    pub substitutes: Substitutes,
    /// How long a speech model nobody uses stays in memory. The models of a meeting take
    /// about a gigabyte: kept for a while they make the next meeting start at once, kept
    /// for ever they weigh on a computer that Tacet runs on all day.
    pub idle_models: Duration,
}

/// Five minutes, or the number of seconds in `TACET_MODELS_IDLE_SECONDS`.
fn idle_models() -> Duration {
    let asked = std::env::var("TACET_MODELS_IDLE_SECONDS").ok().and_then(|s| s.trim().parse::<u64>().ok());
    Duration::from_secs(asked.unwrap_or(300))
}

impl AppOptions {
    /// The standard places for this user.
    pub fn standard() -> Self {
        Self {
            data_dir: tacet_assist::paths::data_dir(),
            models_dir: tacet_assist::paths::models_dir(),
            meetings_dir: tacet_assist::paths::meetings_dir(),
            substitutes: Substitutes::default(),
            idle_models: idle_models(),
        }
    }

    /// Everything inside one folder.
    pub fn within(folder: impl Into<PathBuf>) -> Self {
        let data_dir = folder.into();
        Self { models_dir: data_dir.join("models"), meetings_dir: data_dir.join("meetings"), data_dir, substitutes: Substitutes::default(), idle_models: idle_models() }
    }
}

/// What the application announces.
#[derive(Clone, Debug, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum AppEvent {
    /// The settings changed.
    Settings,
    /// The audio engine was started or stopped.
    Engine { running: bool },
    MeetingStarted { meeting: MeetingInfo },
    /// Something was said in the running meeting.
    Live { meeting: String, event: LiveEvent },
    /// A line of the running meeting in the user's language.
    Translation { meeting: String, segment: u64, text: String },
    /// The meeting is over. `meeting` is absent when nothing was said and nothing kept.
    MeetingEnded { id: String, meeting: Option<MeetingInfo> },
    /// A stored meeting was changed, added or deleted.
    MeetingsChanged { id: String },
    /// Slow work moved on.
    Job { job: JobInfo },
    /// Text arriving from a job that writes (an answer to a question).
    JobText { job: u64, text: String },
    /// Slow work ended. `error` says why when it did not succeed.
    JobDone { job: JobInfo, error: Option<String>, result: serde_json::Value },
    /// The interpreter was switched on or off.
    Interpreter { running: bool },
    /// The interpreter said (or could not say) something for the user.
    Interpreted { event: InterpreterEvent },
    /// The models that are installed changed.
    Models,
    /// Something the user should know about.
    Problem { message: String },
}

/// The meeting in progress.
#[derive(Clone, Debug, Serialize)]
pub struct LiveState {
    pub meeting: MeetingInfo,
    /// Seconds since it began.
    pub seconds: f64,
    pub status: LiveStatus,
    pub talk_time: Vec<TalkShare>,
    /// Key moments pinned during this live call.
    pub bookmarks: Vec<Bookmark>,
    /// Started by Tacet because a call began.
    pub automatic: bool,
}

/// An action item linked back to the stored meeting it came from.
#[derive(Clone, Debug, Serialize)]
pub struct GlobalActionItem {
    pub meeting_id: String,
    pub meeting_title: String,
    pub started: String,
    pub index: usize,
    pub task: String,
    pub owner: Option<String>,
    pub due: Option<String>,
    pub done: bool,
}

/// Everything a window needs to draw itself.
#[derive(Clone, Debug, Serialize)]
pub struct AppState {
    pub engine_running: bool,
    pub engine: Option<EngineStatus>,
    pub meeting: Option<LiveState>,
    pub interpreter_running: bool,
    /// Seconds of the interpreter's speech still to be played to the other side.
    pub interpreter_waiting: f32,
    pub jobs: Vec<JobInfo>,
}

pub(crate) struct Inner {
    pub options: AppOptions,
    on_event: Box<dyn Fn(AppEvent) + Send + Sync>,
    pub settings: Mutex<Settings>,
    pub engine: Mutex<Option<Engine>>,
    pub speech: Arc<Speech>,
    pub meetings: MeetingStore,
    /// One change to a stored meeting at a time.
    pub editing: Mutex<()>,
    pub live: Mutex<Option<meeting::LiveMeeting>>,
    pub interpreting: Mutex<Option<meeting::Interpreting>>,
    /// The loudspeakers are being listened to (a meeting is running).
    pub listening: AtomicBool,
    pub jobs: Mutex<HashMap<u64, jobs::Running>>,
    pub next_job: AtomicU64,
    /// The sentences the user was last asked to read for a sample of their voice.
    pub sample_text: Mutex<Vec<String>>,
    closing: AtomicBool,
}

/// The application. Cheap to copy; every copy is the same application.
#[derive(Clone)]
pub struct App(pub(crate) Arc<Inner>);

impl App {
    /// Open the application: read the settings and get ready. Nothing is listened to yet.
    ///
    /// `on_event` is called from whichever thread something happens on, never while the
    /// application holds one of its locks: a listener may ask the application anything.
    pub fn open(options: AppOptions, on_event: impl Fn(AppEvent) + Send + Sync + 'static) -> App {
        let settings = Settings::load(&options.data_dir.join("settings.json"));
        let app = App(Arc::new(Inner {
            speech: Speech::new(ModelStore::new(options.models_dir.clone())),
            meetings: MeetingStore::new(options.meetings_dir.clone()),
            options,
            on_event: Box::new(on_event),
            settings: Mutex::new(settings),
            engine: Mutex::new(None),
            editing: Mutex::new(()),
            live: Mutex::new(None),
            interpreting: Mutex::new(None),
            listening: AtomicBool::new(false),
            jobs: Mutex::new(HashMap::new()),
            next_job: AtomicU64::new(1),
            sample_text: Mutex::new(Vec::new()),
            closing: AtomicBool::new(false),
        }));
        app.load_voice_sample();
        app.0.speech.set_vocabulary(&app.settings().assistant.vocabulary);
        let weak = Arc::downgrade(&app.0);
        let _ = std::thread::Builder::new().name("tacet-calls".into()).spawn(move || watch_calls(weak));
        app
    }

    pub(crate) fn from_weak(weak: &Weak<Inner>) -> Option<App> {
        weak.upgrade().map(App)
    }

    pub(crate) fn emit(&self, event: AppEvent) {
        (self.0.on_event)(event);
    }

    pub(crate) fn problem(&self, message: impl Into<String>) {
        let message = message.into();
        log::warn!("{message}");
        self.emit(AppEvent::Problem { message });
    }

    // -----------------------------------------------------------------------------------
    // Settings
    // -----------------------------------------------------------------------------------

    pub fn settings(&self) -> Settings {
        self.0.settings.lock().unwrap().clone()
    }

    fn settings_file(&self) -> PathBuf {
        self.0.options.data_dir.join("settings.json")
    }

    /// Replace the settings: they are saved, and what is running follows them at once.
    pub fn set_settings(&self, new: Settings) -> Result<()> {
        let old = std::mem::replace(&mut *self.0.settings.lock().unwrap(), new.clone());
        if old == new {
            return Ok(());
        }
        let saved = new.save(&self.settings_file());
        if old.engine != new.engine {
            self.apply_engine_config();
        }
        if old.assistant.vocabulary != new.assistant.vocabulary {
            self.0.speech.set_vocabulary(&new.assistant.vocabulary);
        }
        self.emit(AppEvent::Settings);
        saved
    }

    /// Change the settings in place.
    pub fn change_settings(&self, change: impl FnOnce(&mut Settings)) -> Result<()> {
        let mut settings = self.settings();
        change(&mut settings);
        self.set_settings(settings)
    }

    // -----------------------------------------------------------------------------------
    // The audio engine
    // -----------------------------------------------------------------------------------

    /// What the engine should be doing: the user's settings, plus listening to the
    /// loudspeakers while a meeting needs to hear the other side.
    fn effective_config(&self) -> EngineConfig {
        let mut config = self.settings().engine;
        if self.0.listening.load(Ordering::Relaxed) {
            config.speaker.monitor = true;
        }
        config
    }

    pub(crate) fn apply_engine_config(&self) {
        let config = self.effective_config();
        if let Some(engine) = self.0.engine.lock().unwrap().as_ref() {
            engine.set_config(config);
        }
    }

    pub fn engine_running(&self) -> bool {
        self.0.engine.lock().unwrap().is_some()
    }

    /// Resolve installed optional audio enhancement models (`dpdfnet8-48khz-hr`, `voxlock-int8`)
    /// together with the user's enrolled Personal Voice Profile (`voice/sample.wav`) if present.
    pub(crate) fn pipeline_assets(&self) -> PipelineAssets {
        let store = self.0.speech.store().clone();
        let d8 = dpdfnet8_path(&store);
        let isolator: Option<IsolatorFactory> = voxlock_dir(&store).map(|dir| {
            let sample = self.voice_sample_path();
            Arc::new(move || {
                let sample_opt = sample.is_file().then_some(sample.as_path());
                match VoxLockIsolator::from_dir(&dir, sample_opt) {
                    Ok(iso) => Some(Box::new(iso) as Box<dyn tacet_core::ns::VoiceIsolator>),
                    Err(e) => {
                        log::warn!("could not load VoxLock isolator ({e:#}); falling back to built-in Voice Focus");
                        None
                    }
                }
            }) as IsolatorFactory
        });
        PipelineAssets { dpdfnet8_path: d8, isolator }
    }

    /// Push updated downloadable audio model assets (or a newly enrolled/deleted voice sample)
    /// into the running audio engine without interrupting audio.
    pub(crate) fn refresh_engine_assets(&self) {
        let assets = self.pipeline_assets();
        if let Some(engine) = self.0.engine.lock().unwrap().as_ref() {
            engine.set_assets(assets);
        }
    }

    /// Start cleaning up the sound. Does nothing when it is already running.
    pub fn start_engine(&self) {
        let config = self.effective_config();
        let assets = self.pipeline_assets();
        let mut engine = self.0.engine.lock().unwrap();
        if engine.is_none() {
            *engine = Some(Engine::start_with_assets(config, self.0.options.substitutes.clone(), assets));
            drop(engine);
            self.emit(AppEvent::Engine { running: true });
        }
    }

    /// Stop all audio. A running meeting ends first, and is kept.
    pub fn stop_engine(&self) {
        self.stop_interpreter();
        if let Err(e) = self.stop_meeting() {
            self.problem(format!("The meeting could not be saved: {e:#}"));
        }
        let engine = self.0.engine.lock().unwrap().take();
        if engine.is_some() {
            drop(engine);
            self.emit(AppEvent::Engine { running: false });
        }
    }

    pub fn engine_status(&self) -> Option<EngineStatus> {
        self.0.engine.lock().unwrap().as_ref().map(Engine::status)
    }

    /// Start the talk-time and noise statistics again from zero.
    pub fn reset_statistics(&self) {
        if let Some(engine) = self.0.engine.lock().unwrap().as_ref() {
            engine.reset_stats();
        }
    }

    pub fn devices(&self) -> Result<Vec<DeviceInfo>> {
        list_devices()
    }

    /// Everything a window needs to draw itself, in one call.
    pub fn state(&self) -> AppState {
        let (engine, interpreter_waiting) = match self.0.engine.lock().unwrap().as_ref() {
            Some(engine) => (Some(engine.status()), engine.inject_waiting_seconds()),
            None => (None, 0.0),
        };
        AppState {
            engine_running: engine.is_some(),
            engine,
            meeting: self.live_state(),
            interpreter_running: self.interpreter_running(),
            interpreter_waiting,
            jobs: self.jobs(),
        }
    }

    // -----------------------------------------------------------------------------------
    // Stored meetings
    // -----------------------------------------------------------------------------------

    pub fn meetings(&self) -> Vec<MeetingInfo> {
        self.0.meetings.list()
    }

    pub fn meeting(&self, id: &str) -> Result<Meeting> {
        self.0.meetings.load(id)
    }

    pub fn search_meetings(&self, query: &str, limit: usize) -> Vec<MeetingHit> {
        self.0.meetings.search(query, limit)
    }

    /// Action items gathered across every stored meeting, newest meeting first.
    pub fn action_items(&self) -> Vec<GlobalActionItem> {
        let mut all = Vec::new();
        for info in self.0.meetings.list() {
            let Ok(meeting) = self.0.meetings.load(&info.id) else { continue };
            let Some(notes) = meeting.notes else { continue };
            for (index, item) in notes.action_items.into_iter().enumerate() {
                all.push(GlobalActionItem {
                    meeting_id: meeting.id.clone(),
                    meeting_title: meeting.title.clone(),
                    started: meeting.started.clone(),
                    index,
                    task: item.task,
                    owner: item.owner,
                    due: item.due,
                    done: item.done,
                });
            }
        }
        all
    }

    /// Upcoming events from the configured read-only `.ics` file or feed (next 24 hours).
    pub fn upcoming_calendar_events(&self) -> Result<Vec<CalendarEvent>> {
        let source = self.settings().assistant.calendar_ics;
        if source.trim().is_empty() {
            return Ok(Vec::new());
        }
        calendar::load_upcoming(&source, 24)
    }

    /// Push a stored meeting's recap to the user's configured webhook URL.
    pub fn send_meeting_webhook(&self, id: &str) -> Result<()> {
        let url = self.settings().assistant.webhook_url;
        let meeting = self.meeting(id)?;
        webhook::send_meeting(&url, &meeting)
    }

    pub(crate) fn known_voices_path(&self) -> PathBuf {
        self.0.options.data_dir.join("known_voices.json")
    }

    pub(crate) fn voice_directory(&self) -> VoiceDirectory {
        VoiceDirectory::load(&self.known_voices_path())
    }

    /// People whose voices Tacet recognises automatically across meetings (100% local).
    pub fn known_voices(&self) -> Vec<KnownPerson> {
        self.voice_directory().people()
    }

    /// Forget a remembered person's voiceprint. Returns true if removed.
    pub fn forget_known_voice(&self, name: &str) -> Result<bool> {
        let _one_at_a_time = self.0.editing.lock().unwrap();
        let path = self.known_voices_path();
        let mut dir = VoiceDirectory::load(&path);
        let removed = dir.forget(name);
        if removed {
            dir.save(&path)?;
        }
        Ok(removed)
    }

    /// A meeting that is still running is written to disk again and again, so that little is
    /// lost in a crash; a change made to the stored copy meanwhile would be overwritten.
    pub(crate) fn not_running(&self, id: &str) -> Result<()> {
        if self.0.live.lock().unwrap().as_ref().is_some_and(|live| live.meeting.id == id) {
            return Err(anyhow!("This meeting is still running. End it first."));
        }
        Ok(())
    }

    /// Change a stored meeting. Changes never overlap, so none is lost.
    pub fn edit_meeting(&self, id: &str, change: impl FnOnce(&mut Meeting) -> Result<()>) -> Result<Meeting> {
        self.not_running(id)?;
        let meeting = {
            let _one_at_a_time = self.0.editing.lock().unwrap();
            let mut meeting = self.0.meetings.load(id)?;
            let before_names: HashMap<String, String> = meeting
                .transcript
                .speakers
                .iter()
                .map(|s| (s.key.clone(), s.name.clone()))
                .collect();
            change(&mut meeting)?;
            // Whenever a speaker with a captured voiceprint is given a real name, remember
            // their voice locally so future calls recognise them automatically.
            if !meeting.speaker_prints.is_empty() {
                let mut learned = Vec::new();
                for s in &meeting.transcript.speakers {
                    let changed = before_names.get(&s.key).map(String::as_str) != Some(s.name.as_str());
                    if changed && !is_generic_speaker_name(&s.name) {
                        if let Some(print) = meeting.speaker_prints.get(&s.key) {
                            learned.push((s.name.clone(), print.clone()));
                        }
                    }
                }
                if !learned.is_empty() {
                    let path = self.known_voices_path();
                    let mut dir = VoiceDirectory::load(&path);
                    let mut updated = false;
                    for (name, print) in learned {
                        updated |= dir.remember(&name, &print, 3.0);
                    }
                    if updated {
                        let _ = dir.save(&path);
                    }
                }
            }
            self.0.meetings.save(&meeting)?;
            meeting
        };
        self.emit(AppEvent::MeetingsChanged { id: id.to_string() });
        Ok(meeting)
    }

    pub fn delete_meeting(&self, id: &str) -> Result<()> {
        self.not_running(id)?;
        {
            let _one_at_a_time = self.0.editing.lock().unwrap();
            self.0.meetings.delete(id)?;
        }
        self.emit(AppEvent::MeetingsChanged { id: id.to_string() });
        Ok(())
    }

    /// Delete the sound of a meeting and keep its words.
    pub fn delete_recording(&self, id: &str) -> Result<Meeting> {
        self.not_running(id)?;
        let meeting = {
            let _one_at_a_time = self.0.editing.lock().unwrap();
            let mut meeting = self.0.meetings.load(id)?;
            self.0.meetings.delete_recording(&mut meeting)?;
            self.0.meetings.save(&meeting)?;
            meeting
        };
        self.emit(AppEvent::MeetingsChanged { id: id.to_string() });
        Ok(meeting)
    }

    /// Where the sound of a meeting is, when it was kept.
    pub fn recording(&self, id: &str) -> Result<Option<PathBuf>> {
        Ok(self.0.meetings.recording(&self.0.meetings.load(id)?))
    }

    // -----------------------------------------------------------------------------------
    // Models
    // -----------------------------------------------------------------------------------

    pub fn speech(&self) -> &Arc<Speech> {
        &self.0.speech
    }

    pub fn models(&self) -> Vec<ModelStatus> {
        self.0.speech.store().list()
    }

    pub fn remove_model(&self, id: &str) -> Result<()> {
        // Let go of loaded models first: their files cannot be deleted while in use.
        self.0.speech.unload();
        let is_audio_model = matches!(id, "dpdfnet8-48khz-hr" | "voxlock-int8");
        if is_audio_model {
            if let Some(engine) = self.0.engine.lock().unwrap().as_ref() {
                engine.set_assets(PipelineAssets::default());
            }
            // Give the audio thread a brief moment to drop file handles on Windows.
            std::thread::sleep(Duration::from_millis(80));
        }
        let result = self.0.speech.store().remove(id);
        if is_audio_model {
            self.refresh_engine_assets();
        }
        result?;
        self.emit(AppEvent::Models);
        Ok(())
    }

    /// The language model the settings point at.
    pub fn llm(&self) -> Llm {
        Llm::new(self.settings().assistant.llm)
    }

    /// Language-model programs found running on this computer.
    pub fn detect_llm(&self) -> Vec<Found> {
        llm::detect()
    }

    /// Stop everything in an orderly way; the running meeting is kept.
    pub fn close(&self) {
        self.0.closing.store(true, Ordering::Relaxed);
        self.cancel_all_jobs();
        self.stop_engine();
    }
}

/// Programs people hold calls in, by the name of their executable (lower case). Browsers are
/// among them because that is where web meetings happen.
const CALL_APPS: &[&str] = &[
    "zoom", "teams", "ms-teams", "msteams", "slack", "discord", "skype", "lync", "webex", "webexmta", "ciscocollabhost", "atmgr",
    "whatsapp", "telegram", "signal", "viber", "line", "wechat", "g2mcomm", "gotomeeting", "bluejeans", "ringcentral", "dialpad",
    "mattermost", "element", "jitsi", "chime", "facetime", "wire", "chrome", "msedge", "firefox", "brave", "opera", "vivaldi", "arc",
];

fn is_call_app(name: &str, more: &[String]) -> bool {
    let name = name.to_lowercase();
    CALL_APPS.contains(&name.as_str()) || more.iter().any(|m| m.trim().trim_end_matches(".exe").eq_ignore_ascii_case(&name))
}

impl App {
    /// Call programs that are using the microphone right now (the real one or Tacet's).
    pub fn calls_in_progress(&self) -> Vec<String> {
        let settings = self.settings();
        let mut apps = Vec::new();
        if let Some(status) = self.engine_status() {
            apps.extend(status.listeners);
        }
        if let Ok(devices) = list_devices() {
            let selector = &settings.engine.microphone.device;
            let chosen = resolve(&devices, selector, Direction::Capture);
            let follows_default = matches!(selector, DeviceSelector::Default | DeviceSelector::Communications);
            let microphone = match chosen {
                Some(d) if follows_default && d.virtual_kind.is_some() => {
                    let physical = || devices.iter().filter(|d| d.direction == Direction::Capture && d.virtual_kind.is_none());
                    physical().find(|d| d.is_default_communications).or_else(|| physical().next()).or(chosen)
                }
                other => other,
            };
            if let Some(microphone) = microphone {
                apps.extend(active_apps(&microphone.id).unwrap_or_default());
            }
        }
        let mut names: Vec<String> =
            apps.into_iter().map(|a| a.name).filter(|n| is_call_app(n, &settings.assistant.more_call_apps)).collect();
        names.sort();
        names.dedup();
        names
    }
}

/// Start a meeting when a call begins and end it when the call is over, if the user wants that.
/// The same watch lets go of speech models nobody has used for a while.
fn watch_calls(weak: Weak<Inner>) {
    let (mut seen, mut gone) = (0, 0);
    let mut looks = 0u64;
    loop {
        std::thread::sleep(Duration::from_millis(1500));
        let Some(app) = App::from_weak(&weak) else { break };
        if app.0.closing.load(Ordering::Relaxed) {
            break;
        }
        // Every half minute, or more often when models are to be kept only briefly.
        looks += 1;
        let idle = app.0.options.idle_models;
        let every = (idle.as_millis() / 3000).clamp(1, 20) as u64;
        if looks % every == 0 {
            let released = app.0.speech.release_idle(idle);
            if released > 0 {
                log::info!("{released} speech model(s) not used for {} s were let go", idle.as_secs());
            }
        }
        if !app.settings().assistant.start_with_calls {
            (seen, gone) = (0, 0);
            continue;
        }
        let calls = app.calls_in_progress();
        let running = app.0.live.lock().unwrap().as_ref().map(|live| live.automatic);
        match (calls.first(), running) {
            (Some(name), None) => {
                seen += 1;
                // Two looks in a row: a program that only tries the microphone is not a call.
                if seen >= 2 {
                    seen = 0;
                    if let Err(e) = app.begin_meeting(Some(name), true) {
                        app.problem(format!("A call began, but the meeting could not be started: {e:#}"));
                        // Not again until this call is over.
                        seen = i32::MIN;
                    }
                }
            }
            (None, Some(true)) => {
                gone += 1;
                // Calls drop the microphone for a moment now and then; ten seconds is the end.
                if gone >= 7 {
                    gone = 0;
                    if let Err(e) = app.stop_meeting() {
                        app.problem(format!("The meeting could not be saved: {e:#}"));
                    }
                }
            }
            (None, _) => (seen, gone) = (0, 0),
            (Some(_), Some(_)) => gone = 0,
        }
    }
}
