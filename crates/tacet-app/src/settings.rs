//! What the user has chosen, kept in `settings.json` in Tacet's data folder.

use std::path::Path;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use tacet_assist::interpret::InterpreterOptions;
use tacet_assist::llm::LlmSettings;
use tacet_assist::notes::NoteStyle;
use tacet_audio::EngineConfig;

/// Everything the user can set.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    /// Devices and what is done to the sound.
    pub engine: EngineConfig,
    pub assistant: AssistantSettings,
    pub interpreter: InterpreterOptions,
    pub general: GeneralSettings,
}

/// Settings of the meeting assistant.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AssistantSettings {
    /// What the user is called in transcripts.
    pub my_name: String,
    /// The transcription model; the first installed one when absent.
    pub transcriber: Option<String>,
    /// The language spoken, for models that cannot tell.
    pub language: Option<String>,
    /// Tell the people on the other side apart.
    pub label_speakers: bool,
    /// Show words while they are being said.
    pub interim: bool,
    /// Keep the sound of meetings, not only their words.
    pub record_audio: bool,
    /// Write notes when a meeting ends.
    pub notes_automatically: bool,
    pub note_style: NoteStyle,
    /// Further wishes for the notes, in the user's own words.
    pub note_instructions: String,
    /// The language notes are written in; the meeting's own when absent.
    pub notes_language: Option<String>,
    /// The language model that writes notes and translates.
    pub llm: LlmSettings,
    /// Show what the other side says in this language too.
    pub translate_captions_to: Option<String>,
    /// Start a meeting when a call app begins to use the microphone, and end it when it stops.
    pub start_with_calls: bool,
    /// Programs to treat as call apps besides the ones Tacet knows, by executable name.
    pub more_call_apps: Vec<String>,
    /// Names and special words, spelled the way they should appear in transcripts.
    pub vocabulary: Vec<String>,
    /// Optional read-only iCalendar (`.ics`) file path or `https://` / `webcal://` feed URL
    /// for showing upcoming meetings and auto-naming calls.
    pub calendar_ics: String,
    /// Optional webhook URL (Slack, Discord, Teams, or JSON endpoint) for one-click meeting recap push.
    pub webhook_url: String,
}

impl Default for AssistantSettings {
    fn default() -> Self {
        Self {
            my_name: "Me".to_string(),
            transcriber: None,
            language: None,
            label_speakers: true,
            interim: true,
            record_audio: false,
            notes_automatically: true,
            note_style: NoteStyle::General,
            note_instructions: String::new(),
            notes_language: None,
            llm: LlmSettings::default(),
            translate_captions_to: None,
            start_with_calls: false,
            more_call_apps: Vec::new(),
            vocabulary: Vec::new(),
            calendar_ics: String::new(),
            webhook_url: String::new(),
        }
    }
}

/// Settings of the application itself.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GeneralSettings {
    /// Start Tacet when the user signs in.
    pub start_with_system: bool,
    /// Start in the notification area, without a window.
    pub start_hidden: bool,
    /// Start cleaning the microphone as soon as Tacet starts.
    pub start_engine: bool,
    /// Closing the window keeps Tacet running in the notification area.
    pub close_to_tray: bool,
    /// Key combination that mutes and unmutes the microphone from anywhere; empty for none.
    pub mute_hotkey: String,
    /// Key combination that switches noise cancellation on and off from anywhere.
    pub toggle_hotkey: String,
    /// Key combination that pins the current moment of a live meeting from anywhere; empty for none.
    pub pin_hotkey: String,
    /// "system", "light" or "dark".
    pub theme: String,
}

impl Default for GeneralSettings {
    fn default() -> Self {
        Self {
            start_with_system: false,
            start_hidden: false,
            start_engine: true,
            close_to_tray: true,
            mute_hotkey: "Ctrl+Alt+M".to_string(),
            toggle_hotkey: "Ctrl+Alt+N".to_string(),
            pin_hotkey: "Ctrl+Alt+B".to_string(),
            theme: "system".to_string(),
        }
    }
}

impl Settings {
    /// Read the settings. A missing file gives the defaults; a damaged one too, and is kept
    /// beside the new one so that nothing is lost for good.
    pub fn load(path: &Path) -> Settings {
        let Ok(text) = std::fs::read_to_string(path) else {
            return Settings::default();
        };
        match serde_json::from_str(&text) {
            Ok(settings) => settings,
            Err(e) => {
                log::warn!("the settings file is damaged ({e}); starting from the defaults");
                let _ = std::fs::rename(path, path.with_extension("json.damaged"));
                Settings::default()
            }
        }
    }

    /// Write the settings, whole or not at all. Retries briefly on Windows where antivirus
    /// scanners can hold a newly written file for a moment.
    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(folder) = path.parent() {
            std::fs::create_dir_all(folder).with_context(|| format!("Could not create {}", folder.display()))?;
        }
        let partial = path.with_extension("json.partial");
        std::fs::write(&partial, serde_json::to_vec_pretty(self)?)
            .with_context(|| format!("Could not write {}", partial.display()))?;
        for attempt in 0..10 {
            match std::fs::rename(&partial, path) {
                Ok(()) => return Ok(()),
                Err(_) if attempt < 9 => std::thread::sleep(std::time::Duration::from_millis(25 * (attempt + 1))),
                Err(e) => {
                    let _ = std::fs::remove_file(&partial);
                    return Err(e).with_context(|| format!("Could not write {}", path.display()));
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_survive_being_saved_and_files_from_other_versions() {
        let dir = std::env::temp_dir().join(format!("tacet-settings-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("settings.json");
        assert_eq!(Settings::load(&path), Settings::default());

        let mut settings = Settings::default();
        settings.engine.microphone.pipeline.voice_focus = true;
        settings.assistant.my_name = "Sam".into();
        settings.assistant.translate_captions_to = Some("de".into());
        settings.interpreter.to = "es".into();
        settings.general.theme = "dark".into();
        settings.save(&path).unwrap();
        assert_eq!(Settings::load(&path), settings);

        // A file written by an older or newer version: what is known is kept, the rest is
        // default or ignored.
        std::fs::write(&path, r#"{"assistant":{"my_name":"Kim","something_new":1},"unknown":true}"#).unwrap();
        let loaded = Settings::load(&path);
        assert_eq!(loaded.assistant.my_name, "Kim");
        assert!(loaded.assistant.label_speakers);
        assert_eq!(loaded.general, GeneralSettings::default());

        // A damaged file is put aside, not overwritten in silence.
        std::fs::write(&path, "{ not json").unwrap();
        assert_eq!(Settings::load(&path), Settings::default());
        assert!(path.with_extension("json.damaged").is_file());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
