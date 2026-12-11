//! The Tacet desktop app: a window, a tray icon and hotkeys around the application in
//! `tacet-app`. Nothing in here knows about audio or speech; it passes requests along and
//! forwards what the application announces to the window as the event "tacet".

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::path::PathBuf;
use std::sync::Mutex;

use serde::Serialize;
use tacet_app::{App, AppEvent, AppOptions, AppState, GlobalActionItem, Settings};
use tacet_assist::calendar::CalendarEvent;
use tacet_assist::export::{export, file_name, ExportFormat};
use tacet_assist::interpret::voice_for;
use tacet_assist::llm::{Found, Llm, LlmSettings, Message};
use tacet_assist::meetings::{Bookmark, Meeting, MeetingHit, MeetingInfo};
use tacet_assist::models::ModelStatus;
use tacet_assist::speakers::KnownPerson;
use tacet_assist::translate::LANGUAGES;
use tacet_assist::voice::{SpeakOptions, VoiceInfo};
use tacet_audio::device::virtual_microphones;
use tacet_audio::DeviceInfo;
use tauri::menu::{CheckMenuItem, Menu, MenuItem, PredefinedMenuItem};
use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use tauri::{AppHandle, Emitter, Manager, RunEvent, State, WindowEvent};
use tauri_plugin_autostart::ManagerExt as _;
use tauri_plugin_dialog::DialogExt as _;
use tauri_plugin_global_shortcut::{GlobalShortcutExt as _, ShortcutState};
use tauri_plugin_opener::OpenerExt as _;

type Answer<T> = Result<T, String>;

fn plain<T>(result: anyhow::Result<T>) -> Answer<T> {
    result.map_err(|e| format!("{e:#}"))
}

/// The items of the tray menu that change with what Tacet is doing.
struct Tray {
    mini: CheckMenuItem<tauri::Wry>,
    on: CheckMenuItem<tauri::Wry>,
    noise: CheckMenuItem<tauri::Wry>,
    voice_focus: CheckMenuItem<tauri::Wry>,
    echo: CheckMenuItem<tauri::Wry>,
    studio: CheckMenuItem<tauri::Wry>,
    speaker: CheckMenuItem<tauri::Wry>,
    mute: CheckMenuItem<tauri::Wry>,
    meeting: MenuItem<tauri::Wry>,
}

/// Remembers normal window bounds while the floating always-on-top call widget is active.
#[derive(Default)]
struct MiniState {
    active: bool,
    saved_size: Option<tauri::PhysicalSize<u32>>,
    saved_pos: Option<tauri::PhysicalPosition<i32>>,
}

#[derive(Default)]
struct MiniMode(Mutex<MiniState>);

/// The hotkeys in force, so that they are only set again when they change.
#[derive(Default)]
struct Hotkeys(Mutex<(String, String, String)>);

// ---------------------------------------------------------------------------------------
// What the window can ask for
// ---------------------------------------------------------------------------------------

#[derive(Serialize)]
struct About {
    version: &'static str,
    data_folder: String,
    meetings_folder: String,
    models_folder: String,
    languages: Vec<(&'static str, &'static str)>,
    export_formats: Vec<&'static str>,
}

#[tauri::command(async)]
fn about(app: State<'_, App>) -> About {
    let _ = app;
    About {
        version: env!("CARGO_PKG_VERSION"),
        data_folder: tacet_assist::paths::data_dir().display().to_string(),
        meetings_folder: tacet_assist::paths::meetings_dir().display().to_string(),
        models_folder: tacet_assist::paths::models_dir().display().to_string(),
        languages: LANGUAGES.iter().map(|l| (l.code, l.name)).collect(),
        export_formats: ExportFormat::ALL.iter().map(|f| f.extension()).collect(),
    }
}

#[tauri::command(async)]
fn get_state(app: State<'_, App>) -> AppState {
    app.state()
}

#[tauri::command(async)]
fn get_settings(app: State<'_, App>) -> Settings {
    app.settings()
}

#[tauri::command(async)]
fn set_settings(handle: AppHandle, app: State<'_, App>, settings: Settings) -> Answer<()> {
    let before = app.settings().general;
    plain(app.set_settings(settings.clone()))?;
    if before.start_with_system != settings.general.start_with_system {
        let autostart = handle.autolaunch();
        let changed = if settings.general.start_with_system { autostart.enable() } else { autostart.disable() };
        if let Err(e) = changed {
            let _ = app.change_settings(|s| s.general.start_with_system = before.start_with_system);
            return Err(format!("Windows did not accept the change to starting with the system: {e}"));
        }
    }
    set_hotkeys(&handle, &settings);
    Ok(())
}

#[tauri::command(async)]
fn apply_preset(app: State<'_, App>, preset: tacet_core::pipeline::PipelinePreset) -> Answer<()> {
    plain(app.change_settings(|s| {
        let prev_model = s.engine.microphone.pipeline.noise_model;
        let mut next = tacet_core::pipeline::PipelineConfig::from_preset(preset);
        // Keep DPDFNet8 Ultra if the user already chose it and is not explicitly picking Low Latency.
        if prev_model == tacet_core::ns::NoiseModel::DpdfNet8
            && preset != tacet_core::pipeline::PipelinePreset::LowLatency
        {
            next.noise_model = prev_model;
        }
        s.engine.microphone.pipeline = next;
    }))
}

#[derive(Serialize)]
struct Devices {
    devices: Vec<DeviceInfo>,
    /// Whether a virtual cable is installed: without one, call apps cannot be given the cleaned-up voice.
    virtual_microphone: Option<String>,
}

#[tauri::command(async)]
fn devices(app: State<'_, App>) -> Answer<Devices> {
    let devices = plain(app.devices())?;
    let virtual_microphone = virtual_microphones(&devices).into_iter().next().map(|cable| cable.source.name);
    Ok(Devices { devices, virtual_microphone })
}

#[tauri::command(async)]
fn set_engine(app: State<'_, App>, on: bool) {
    if on {
        app.start_engine();
    } else {
        app.stop_engine();
    }
}

#[tauri::command(async)]
fn reset_statistics(app: State<'_, App>) {
    app.reset_statistics();
}

#[tauri::command(async)]
fn start_meeting(app: State<'_, App>, title: Option<String>) -> Answer<MeetingInfo> {
    plain(app.start_meeting_titled(title.as_deref()))
}

#[tauri::command(async)]
fn action_items(app: State<'_, App>) -> Vec<GlobalActionItem> {
    app.action_items()
}

#[tauri::command(async)]
fn calendar_events(app: State<'_, App>) -> Answer<Vec<CalendarEvent>> {
    plain(app.upcoming_calendar_events())
}

#[tauri::command(async)]
fn pick_calendar_file(handle: AppHandle) -> Option<String> {
    let chosen = handle
        .dialog()
        .file()
        .add_filter("Calendar files", &["ics"])
        .blocking_pick_file();
    chosen.and_then(|file| file.into_path().ok()).map(|p| p.display().to_string())
}

#[tauri::command(async)]
fn send_meeting_webhook(app: State<'_, App>, id: String) -> Answer<()> {
    plain(app.send_meeting_webhook(&id))
}

/// Guided one-click VB-CABLE installer on Windows via built-in `winget`, falling back to the
/// official VB-Audio page if `winget` is unavailable.
#[tauri::command(async)]
fn install_virtual_cable(handle: AppHandle) -> Answer<String> {
    #[cfg(windows)]
    {
        let status = std::process::Command::new("winget")
            .args([
                "install",
                "--id",
                "VB-Audio.VirtualCable",
                "-e",
                "--accept-source-agreements",
                "--accept-package-agreements",
            ])
            .status();
        match status {
            Ok(s) if s.success() => {
                return Ok("VB-CABLE installed. Restart Tacet (or Windows if asked) so the virtual microphone appears.".to_string());
            }
            _ => {
                let _ = handle.opener().open_url("https://vb-audio.com/Cable/", None::<&str>);
                return Err("Could not finish automatic installation with winget, so the official VB-CABLE page was opened instead.".to_string());
            }
        }
    }
    #[cfg(not(windows))]
    {
        let _ = handle.opener().open_url("https://vb-audio.com/Cable/", None::<&str>);
        Err("Automatic VB-CABLE install is only available on Windows.".to_string())
    }
}

#[tauri::command(async)]
fn stop_meeting(app: State<'_, App>) -> Answer<Option<MeetingInfo>> {
    plain(app.stop_meeting())
}

#[tauri::command(async)]
fn live_meeting(app: State<'_, App>) -> Option<Meeting> {
    app.live_meeting()
}

#[tauri::command(async)]
fn meetings(app: State<'_, App>) -> Vec<MeetingInfo> {
    app.meetings()
}

#[tauri::command(async)]
fn meeting(handle: AppHandle, app: State<'_, App>, id: String) -> Answer<(Meeting, Option<String>)> {
    let meeting = plain(app.meeting(&id))?;
    // The window may play this meeting's recording, and only that.
    let recording = plain(app.recording(&id))?;
    if let Some(path) = &recording {
        let _ = handle.asset_protocol_scope().allow_file(path);
    }
    Ok((meeting, recording.map(|p| p.display().to_string())))
}

#[tauri::command(async)]
fn search_meetings(app: State<'_, App>, query: String) -> Vec<MeetingHit> {
    app.search_meetings(&query, 50)
}

/// A small change to a stored meeting.
#[derive(serde::Deserialize)]
#[serde(tag = "change", rename_all = "snake_case")]
enum Change {
    Rename { title: String },
    RenameSpeaker { speaker: String, name: String },
    MergeSpeakers { from: String, into: String },
    ActionDone { index: usize, done: bool },
    AddBookmark { start: f64, note: String },
    RemoveBookmark { index: usize },
    DeleteRecording,
}

#[tauri::command(async)]
fn change_meeting(app: State<'_, App>, id: String, change: Change) -> Answer<Meeting> {
    if matches!(change, Change::DeleteRecording) {
        return plain(app.delete_recording(&id));
    }
    plain(app.edit_meeting(&id, |meeting| {
        match change {
            Change::Rename { title } => meeting.rename(&title),
            Change::RenameSpeaker { speaker, name } => {
                meeting.transcript.rename_speaker(&speaker, &name);
            }
            Change::MergeSpeakers { from, into } => {
                meeting.transcript.merge_speakers(&from, &into);
            }
            Change::ActionDone { index, done } => {
                if let Some(item) = meeting.notes.as_mut().and_then(|notes| notes.action_items.get_mut(index)) {
                    item.done = done;
                }
            }
            Change::AddBookmark { start, note } => {
                meeting.add_bookmark(start, &note);
            }
            Change::RemoveBookmark { index } => {
                meeting.remove_bookmark(index);
            }
            Change::DeleteRecording => {}
        }
        Ok(())
    }))
}

#[tauri::command(async)]
fn pin_live_moment(app: State<'_, App>, note: Option<String>) -> Answer<Bookmark> {
    plain(app.pin_live_moment(note.as_deref()))
}

#[tauri::command(async)]
fn known_voices(app: State<'_, App>) -> Vec<KnownPerson> {
    app.known_voices()
}

#[tauri::command(async)]
fn forget_known_voice(app: State<'_, App>, name: String) -> Answer<bool> {
    plain(app.forget_known_voice(&name))
}

#[tauri::command(async)]
fn delete_meeting(app: State<'_, App>, id: String) -> Answer<()> {
    plain(app.delete_meeting(&id))
}

fn format_named(name: &str) -> Answer<ExportFormat> {
    ExportFormat::from_name(name).ok_or_else(|| format!("Unknown format \"{name}\"."))
}

/// A meeting as text in one of the export formats, for copying.
#[tauri::command(async)]
fn meeting_text(app: State<'_, App>, id: String, format: String) -> Answer<String> {
    plain(export(&plain(app.meeting(&id))?, format_named(&format)?))
}

/// Ask where to save, then write the meeting there. Returns the file, or nothing when the
/// user changed their mind.
#[tauri::command(async)]
fn export_meeting(handle: AppHandle, app: State<'_, App>, id: String, format: String) -> Answer<Option<String>> {
    let format = format_named(&format)?;
    let meeting = plain(app.meeting(&id))?;
    let chosen = handle.dialog().file().set_file_name(file_name(&meeting, format)).add_filter(format.extension(), &[format.extension()]).blocking_save_file();
    let Some(path) = chosen.and_then(|file| file.into_path().ok()) else { return Ok(None) };
    let written = plain(app.export_meeting(&id, format, &path))?;
    Ok(Some(written.display().to_string()))
}

/// Ask for a recording and bring it in. Returns the job, or nothing when no file was chosen.
#[tauri::command(async)]
fn import_recording(handle: AppHandle, app: State<'_, App>, me_on_the_left: bool) -> Option<u64> {
    let chosen = handle
        .dialog()
        .file()
        .add_filter("Recordings", &["wav", "mp3", "m4a", "aac", "flac", "ogg", "opus", "mp4", "mkv", "webm", "caf", "aiff"])
        .blocking_pick_file();
    let path = chosen.and_then(|file| file.into_path().ok())?;
    Some(app.import_recording(&path, me_on_the_left))
}

#[tauri::command(async)]
fn write_notes(app: State<'_, App>, id: String, style: Option<tacet_assist::notes::NoteStyle>) -> u64 {
    app.write_notes_with_style(&id, style)
}

#[tauri::command(async)]
fn ask(app: State<'_, App>, id: String, question: String, history: Vec<Message>) -> u64 {
    app.ask(&id, &question, history)
}

#[tauri::command(async)]
fn ask_all_meetings(app: State<'_, App>, question: String, history: Vec<Message>) -> u64 {
    app.ask_all_meetings(&question, history)
}

#[tauri::command(async)]
fn translate_meeting(app: State<'_, App>, id: String, to: String, again: Option<bool>) -> u64 {
    app.translate_meeting(&id, &to, again.unwrap_or(true))
}

#[tauri::command(async)]
fn cancel_job(app: State<'_, App>, job: u64) {
    app.cancel_job(job);
}

#[tauri::command(async)]
fn models(app: State<'_, App>) -> Vec<ModelStatus> {
    app.models()
}

#[tauri::command(async)]
fn install_models(app: State<'_, App>, ids: Vec<String>) -> u64 {
    app.install_models(&ids)
}

#[tauri::command(async)]
fn remove_model(app: State<'_, App>, id: String) -> Answer<()> {
    plain(app.remove_model(&id))
}

#[tauri::command(async)]
fn detect_llm(app: State<'_, App>) -> Vec<Found> {
    app.detect_llm()
}

/// The models a language-model program offers, to check settings before they are saved.
#[tauri::command(async)]
fn llm_models(settings: LlmSettings) -> Answer<Vec<String>> {
    plain(Llm::new(settings).models())
}

#[tauri::command(async)]
fn set_interpreter(app: State<'_, App>, on: bool) -> Answer<()> {
    if on {
        plain(app.start_interpreter())
    } else {
        app.stop_interpreter();
        Ok(())
    }
}

/// The voices that speak a language.
#[tauri::command(async)]
fn voices(app: State<'_, App>, language: String) -> Answer<Vec<VoiceInfo>> {
    let model = app.settings().interpreter.voice_model;
    let voice = plain(voice_for(app.speech(), &language, model.as_deref()))?;
    let base = tacet_assist::voice::base_language(&language);
    Ok(voice.voices().iter().filter(|v| v.languages.is_empty() || v.languages.iter().any(|l| tacet_assist::voice::base_language(l) == base)).cloned().collect())
}

/// Say a short sentence in a voice, for choosing by ear. Returns the file to play.
#[tauri::command(async)]
fn preview_voice(handle: AppHandle, app: State<'_, App>, language: String, voice: Option<usize>, speed: f32, text: String) -> Answer<String> {
    let model = app.settings().interpreter.voice_model;
    let speaker = plain(voice_for(app.speech(), &language, model.as_deref()))?;
    let which = speaker.voice_for(&language, voice).ok_or("This voice does not speak that language.")?;
    let audio = plain(speaker.speak(&text, &SpeakOptions { voice: which, speed, language: Some(language) }))?;
    let (original, _) = app.test_recordings();
    if let Some(dir) = original.parent() {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        // Remove previous temporary voice preview clips so they do not accumulate on disk.
        if let Ok(entries) = std::fs::read_dir(dir) {
            for entry in entries.flatten() {
                if let Some(name) = entry.file_name().to_str() {
                    if name.starts_with("voice-") && name.ends_with(".wav") {
                        let _ = std::fs::remove_file(entry.path());
                    }
                }
            }
        }
    }
    let path = original.with_file_name(format!("voice-{}.wav", std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis()).unwrap_or(0) % 100_000));
    plain(tacet_assist::audio::write_wav(&path, &audio.samples, audio.sample_rate))?;
    let _ = handle.asset_protocol_scope().allow_file(&path);
    Ok(path.display().to_string())
}

/// The sample of the user's own voice, for the voice modelled on it.
#[tauri::command(async)]
fn voice_sample(app: State<'_, App>) -> Option<tacet_app::VoiceSample> {
    app.voice_sample()
}

/// The sentences to read aloud for a new sample.
#[tauri::command(async)]
fn voice_sample_text(app: State<'_, App>) -> Vec<String> {
    app.voice_sample_text()
}

#[tauri::command(async)]
fn record_voice_sample(app: State<'_, App>) -> u64 {
    app.record_voice_sample()
}

#[tauri::command(async)]
fn delete_voice_sample(app: State<'_, App>) -> Answer<()> {
    plain(app.delete_voice_sample())
}

#[tauri::command(async)]
fn record_test(handle: AppHandle, app: State<'_, App>, seconds: f32) -> u64 {
    let (original, cleaned) = app.test_recordings();
    if let Some(folder) = original.parent() {
        let _ = std::fs::create_dir_all(folder);
    }
    let scope = handle.asset_protocol_scope();
    let _ = scope.allow_file(&original);
    let _ = scope.allow_file(&cleaned);
    app.record_test(seconds)
}

/// Open a web page in the browser, or a folder of Tacet's in the file manager.
#[tauri::command(async)]
fn set_mini_mode(handle: AppHandle, mini: bool) -> Answer<bool> {
    apply_mini_mode(&handle, mini)
}

#[tauri::command(async)]
fn open_place(handle: AppHandle, place: String) -> Answer<()> {
    let opener = handle.opener();
    if place.starts_with("https://") {
        return opener.open_url(place, None::<&str>).map_err(|e| e.to_string());
    }
    let folder = match place.as_str() {
        "data" => tacet_assist::paths::data_dir(),
        "meetings" => tacet_assist::paths::meetings_dir(),
        "models" => tacet_assist::paths::models_dir(),
        "sound-settings" => return opener.open_url("ms-settings:sound", None::<&str>).map_err(|e| e.to_string()),
        other => {
            // A file Tacet has just written: show it in its folder.
            let path = PathBuf::from(other);
            if path.is_file() {
                return opener.reveal_item_in_dir(path).map_err(|e| e.to_string());
            }
            return Err("Tacet does not open that.".to_string());
        }
    };
    let _ = std::fs::create_dir_all(&folder);
    opener.open_path(folder.display().to_string(), None::<&str>).map_err(|e| e.to_string())
}

// ---------------------------------------------------------------------------------------
// Window, tray and hotkeys
// ---------------------------------------------------------------------------------------

fn show_window(handle: &AppHandle) {
    if let Some(window) = handle.get_webview_window("main") {
        let _ = window.show();
        let _ = window.unminimize();
        let _ = window.set_focus();
    }
}

/// Switch between the full desktop window and a compact always-on-top call HUD.
fn apply_mini_mode(handle: &AppHandle, mini: bool) -> Answer<bool> {
    let Some(window) = handle.get_webview_window("main") else {
        return Err("Main window is not available.".to_string());
    };
    let state = handle.state::<MiniMode>();
    let mut guard = state.0.lock().unwrap();
    if mini && !guard.active {
        guard.saved_size = window.inner_size().ok();
        guard.saved_pos = window.outer_position().ok();
        let _ = window.unmaximize();
        let _ = window.set_min_size(Some(tauri::LogicalSize::new(360.0, 128.0)));
        let _ = window.set_size(tauri::LogicalSize::new(408.0, 152.0));
        let _ = window.set_always_on_top(true);
        let _ = window.set_title("Tacet — Call Widget");
        guard.active = true;
    } else if !mini && guard.active {
        let _ = window.set_always_on_top(false);
        let _ = window.set_min_size(Some(tauri::LogicalSize::new(880.0, 580.0)));
        if let Some(size) = guard.saved_size.take() {
            let _ = window.set_size(size);
        } else {
            let _ = window.set_size(tauri::LogicalSize::new(1100.0, 740.0));
        }
        if let Some(pos) = guard.saved_pos.take() {
            let _ = window.set_position(pos);
        }
        let _ = window.set_title("Tacet");
        guard.active = false;
    }
    let active = guard.active;
    drop(guard);
    if active {
        show_window(handle);
    }
    let _ = handle.emit("tacet-mini", active);
    refresh_tray(handle);
    Ok(active)
}

fn toggle_mute(app: &App) {
    let _ = app.change_settings(|s| s.engine.microphone.muted = !s.engine.microphone.muted);
}

fn toggle_noise(app: &App) {
    let _ = app.change_settings(|s| {
        let pipeline = &mut s.engine.microphone.pipeline;
        pipeline.noise_cancellation = !pipeline.noise_cancellation;
    });
}

/// Make the tray menu say what is true now.
fn refresh_tray(handle: &AppHandle) {
    let (Some(tray), Some(app)) = (handle.try_state::<Tray>(), handle.try_state::<App>()) else { return };
    let settings = app.settings();
    let running = app.engine_running();
    let p = &settings.engine.microphone.pipeline;
    if let Some(mini_state) = handle.try_state::<MiniMode>() {
        let _ = tray.mini.set_checked(mini_state.0.lock().unwrap().active);
    }
    let _ = tray.on.set_checked(running);
    let _ = tray.noise.set_checked(p.noise_cancellation);
    let _ = tray.voice_focus.set_checked(p.voice_focus);
    let _ = tray.echo.set_checked(p.echo_cancellation);
    let _ = tray.studio.set_checked(p.studio_voice);
    let _ = tray.speaker.set_checked(settings.engine.speaker.enabled);
    let _ = tray.mute.set_checked(settings.engine.microphone.muted);
    let in_meeting = app.live_state().is_some();
    let _ = tray.meeting.set_text(if in_meeting { "End meeting" } else { "Start meeting" });
    if let Some(icon) = handle.tray_by_id("tacet") {
        let speaking_muted = app.state().engine.is_some_and(|e| e.microphone.speaking_while_muted);
        let what = match (running, settings.engine.microphone.muted, speaking_muted, in_meeting) {
            (false, _, _, _) => "Tacet is off",
            (true, true, true, _) => "Tacet: you are muted while speaking!",
            (true, true, false, _) => "Tacet: microphone muted",
            (true, false, _, true) => "Tacet: in a meeting",
            (true, false, _, false) => "Tacet is on",
        };
        let _ = icon.set_tooltip(Some(what));
    }
}

fn set_hotkeys(handle: &AppHandle, settings: &Settings) {
    let wanted = (
        settings.general.mute_hotkey.trim().to_string(),
        settings.general.toggle_hotkey.trim().to_string(),
        settings.general.pin_hotkey.trim().to_string(),
    );
    let hotkeys = handle.state::<Hotkeys>();
    let mut current = hotkeys.0.lock().unwrap();
    if *current == wanted {
        return;
    }
    let shortcuts = handle.global_shortcut();
    let _ = shortcuts.unregister_all();
    let mut problems = Vec::new();
    for (keys, what) in [(&wanted.0, "mute"), (&wanted.1, "noise"), (&wanted.2, "pin")] {
        if keys.is_empty() {
            continue;
        }
        let registered = shortcuts.on_shortcut(keys.as_str(), move |handle, _, event| {
            if event.state() == ShortcutState::Pressed {
                if let Some(app) = handle.try_state::<App>() {
                    match what {
                        "mute" => toggle_mute(&app),
                        "noise" => toggle_noise(&app),
                        "pin" => {
                            let _ = app.pin_live_moment(None);
                        }
                        _ => {}
                    }
                }
            }
        });
        if let Err(e) = registered {
            problems.push(format!("The hotkey {keys} could not be set ({e}). Another program may be using it."));
        }
    }
    *current = wanted;
    drop(current);
    for message in problems {
        let _ = handle.emit("tacet", &AppEvent::Problem { message });
    }
}

fn build_tray(handle: &AppHandle) -> tauri::Result<()> {
    let open = MenuItem::with_id(handle, "open", "Open Tacet", true, None::<&str>)?;
    let mini = CheckMenuItem::with_id(handle, "mini", "Compact call widget", true, false, None::<&str>)?;
    let on = CheckMenuItem::with_id(handle, "on", "Tacet on", true, false, None::<&str>)?;
    let mute = CheckMenuItem::with_id(handle, "mute", "Mute microphone", true, false, None::<&str>)?;
    let noise = CheckMenuItem::with_id(handle, "noise", "Noise cancellation", true, true, None::<&str>)?;
    let voice_focus = CheckMenuItem::with_id(handle, "voice_focus", "Background voice cancellation", true, false, None::<&str>)?;
    let echo = CheckMenuItem::with_id(handle, "echo", "Echo cancellation", true, false, None::<&str>)?;
    let studio = CheckMenuItem::with_id(handle, "studio", "Studio Voice", true, false, None::<&str>)?;
    let speaker = CheckMenuItem::with_id(handle, "speaker", "Speaker noise cancellation", true, false, None::<&str>)?;
    let meeting = MenuItem::with_id(handle, "meeting", "Start meeting", true, None::<&str>)?;
    let quit = MenuItem::with_id(handle, "quit", "Quit Tacet", true, None::<&str>)?;
    let line = PredefinedMenuItem::separator(handle)?;
    let line2 = PredefinedMenuItem::separator(handle)?;
    let line3 = PredefinedMenuItem::separator(handle)?;
    let menu = Menu::with_items(
        handle,
        &[&open, &mini, &line, &on, &mute, &line2, &noise, &voice_focus, &echo, &studio, &speaker, &line3, &meeting, &quit],
    )?;
    let mut tray = TrayIconBuilder::with_id("tacet").tooltip("Tacet").menu(&menu).show_menu_on_left_click(false);
    if let Some(icon) = handle.default_window_icon() {
        tray = tray.icon(icon.clone());
    }
    tray.on_menu_event(|handle, event| {
        let Some(app) = handle.try_state::<App>() else { return };
        let app = app.inner().clone();
        let handle = handle.clone();
        match event.id().as_ref() {
            "open" => {
                let _ = apply_mini_mode(&handle, false);
                show_window(&handle);
            }
            "mini" => {
                let next = handle.try_state::<MiniMode>().is_some_and(|m| !m.0.lock().unwrap().active);
                let _ = apply_mini_mode(&handle, next);
            }
            "quit" => handle.exit(0),
            // The rest may take a moment: never on the thread that draws the window.
            what => {
                let what = what.to_string();
                std::thread::spawn(move || {
                    match what.as_str() {
                        "on" if app.engine_running() => app.stop_engine(),
                        "on" => app.start_engine(),
                        "noise" => toggle_noise(&app),
                        "voice_focus" => {
                            let _ = app.change_settings(|s| s.engine.microphone.pipeline.voice_focus = !s.engine.microphone.pipeline.voice_focus);
                        }
                        "echo" => {
                            let _ = app.change_settings(|s| s.engine.microphone.pipeline.echo_cancellation = !s.engine.microphone.pipeline.echo_cancellation);
                        }
                        "studio" => {
                            let _ = app.change_settings(|s| s.engine.microphone.pipeline.studio_voice = !s.engine.microphone.pipeline.studio_voice);
                        }
                        "speaker" => {
                            let _ = app.change_settings(|s| s.engine.speaker.enabled = !s.engine.speaker.enabled);
                        }
                        "mute" => toggle_mute(&app),
                        "meeting" => {
                            let outcome = if app.live_state().is_some() { app.stop_meeting().map(|_| ()) } else { app.start_meeting().map(|_| ()) };
                            if let Err(e) = outcome {
                                let _ = handle.emit("tacet", &AppEvent::Problem { message: format!("{e:#}") });
                            }
                        }
                        _ => {}
                    }
                    refresh_tray(&handle);
                });
            }
        }
    })
    .on_tray_icon_event(|tray, event| {
        if let TrayIconEvent::Click { button: MouseButton::Left, button_state: MouseButtonState::Up, .. } = event {
            show_window(tray.app_handle());
        }
    })
    .build(handle)?;
    handle.manage(Tray { mini, on, noise, voice_focus, echo, studio, speaker, mute, meeting });
    Ok(())
}

/// Where Tacet keeps its things. With `TACET_DEMO_CALL` set to a stereo WAV file (you on the
/// left, the others on the right), that recording stands in for the microphone and for the
/// call, over and over: the whole app can then be tried and tested without a call, without a
/// microphone, and without a sound being played. The cleaned-up voice then goes nowhere,
/// unless `TACET_DEMO_OUTPUT=cable` sends it to the real virtual microphone, to check with
/// another program that it arrives there.
fn options() -> AppOptions {
    let mut options = AppOptions::standard();
    let Some(path) = std::env::var_os("TACET_DEMO_CALL").filter(|p| !p.is_empty()) else { return options };
    let read = || -> anyhow::Result<(Vec<f32>, Vec<f32>, u32)> {
        let mut reader = hound::WavReader::open(&path)?;
        let spec = reader.spec();
        anyhow::ensure!(spec.channels == 2 && spec.sample_format == hound::SampleFormat::Int && spec.bits_per_sample == 16, "a 16-bit stereo WAV file is needed");
        let all: Vec<f32> = reader.samples::<i16>().map(|s| s.map(|v| v as f32 / 32768.0)).collect::<Result<_, _>>()?;
        Ok((all.iter().step_by(2).copied().collect(), all.iter().skip(1).step_by(2).copied().collect(), spec.sample_rate))
    };
    match read() {
        Ok((me, them, rate)) => {
            let again = |name: &str, samples: Vec<f32>| tacet_audio::SubstituteSource { repeat: true, ..tacet_audio::SubstituteSource::new(name, samples, rate) };
            options.substitutes = tacet_audio::Substitutes {
                microphone: Some(again("Demonstration microphone", me)),
                speaker_source: Some(again("Demonstration call", them)),
                // Nothing listens to it; only the last few seconds are kept.
                virtual_microphone: Some(tacet_audio::SubstituteSink { keep: 48_000 * 10, ..tacet_audio::SubstituteSink::new("Demonstration virtual microphone", 48_000) }),
                ..Default::default()
            };
        }
        Err(e) => log::warn!("the demonstration call could not be read: {e:#}"),
    }
    if std::env::var("TACET_DEMO_OUTPUT").is_ok_and(|v| v == "cable") {
        options.substitutes.virtual_microphone = None;
    }
    options
}

fn main() {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("warn")).init();
    let hidden = std::env::args().any(|a| a == "--hidden");
    let built = tauri::Builder::default()
        // A second start only brings the first one to the front.
        .plugin(tauri_plugin_single_instance::init(|handle, _, _| show_window(handle)))
        .plugin(tauri_plugin_autostart::init(tauri_plugin_autostart::MacosLauncher::LaunchAgent, Some(vec!["--hidden"])))
        .plugin(tauri_plugin_global_shortcut::Builder::new().build())
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_opener::init())
        .manage(Hotkeys::default())
        .manage(MiniMode::default())
        .setup(move |setup| {
            let handle = setup.handle().clone();
            // The window is made here and not by Tauri (`"create": false` in tauri.conf.json),
            // to say where it keeps its own cache: inside Tacet's data folder, wherever that
            // is. Left to itself it would make the usual folder even when the data was moved.
            tauri::WebviewWindowBuilder::from_config(&handle, &handle.config().app.windows[0])?.data_directory(tacet_assist::paths::data_dir()).build()?;
            let forward = handle.clone();
            let app = App::open(options(), move |event| {
                let tray_changed = matches!(event, AppEvent::Settings | AppEvent::Engine { .. } | AppEvent::MeetingStarted { .. } | AppEvent::MeetingEnded { .. });
                let _ = forward.emit("tacet", &event);
                if tray_changed {
                    refresh_tray(&forward);
                }
            });
            let settings = app.settings();
            handle.manage(app.clone());
            build_tray(&handle)?;
            set_hotkeys(&handle, &settings);
            if settings.general.start_engine {
                app.start_engine();
            }
            refresh_tray(&handle);
            if !(hidden || settings.general.start_hidden) {
                show_window(&handle);
            }
            Ok(())
        })
        .on_window_event(|window, event| {
            if let WindowEvent::CloseRequested { api, .. } = event {
                let stay = window.app_handle().try_state::<App>().is_some_and(|app| app.settings().general.close_to_tray);
                if stay {
                    api.prevent_close();
                    let _ = window.hide();
                }
            }
        })
        .invoke_handler(tauri::generate_handler![
            about,
            voice_sample,
            voice_sample_text,
            record_voice_sample,
            delete_voice_sample,
            get_state,
            get_settings,
            set_settings,
            apply_preset,
            devices,
            set_engine,
            reset_statistics,
            start_meeting,
            pin_live_moment,
            known_voices,
            forget_known_voice,
            action_items,
            calendar_events,
            pick_calendar_file,
            send_meeting_webhook,
            install_virtual_cable,
            stop_meeting,
            live_meeting,
            meetings,
            meeting,
            search_meetings,
            change_meeting,
            delete_meeting,
            meeting_text,
            export_meeting,
            import_recording,
            write_notes,
            ask,
            ask_all_meetings,
            translate_meeting,
            cancel_job,
            models,
            install_models,
            remove_model,
            detect_llm,
            llm_models,
            set_interpreter,
            voices,
            preview_voice,
            record_test,
            set_mini_mode,
            open_place,
        ])
        .build(tauri::generate_context!())
        .expect("Tacet could not start");
    built.run(|handle, event| {
        if let RunEvent::Exit = event {
            // The running meeting is kept, and all audio stops.
            if let Some(app) = handle.try_state::<App>() {
                app.close();
            }
        }
    });
}
