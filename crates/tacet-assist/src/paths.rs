//! Where Tacet keeps its files on this machine.
//!
//! Everything lives under one data directory, so that removing it removes every trace:
//! downloaded models, saved meetings and settings.

use std::path::PathBuf;

/// The folder name used under the operating system's per-user data directory.
pub const APP_DIR: &str = "Tacet";

/// On Windows the data folder carries the desktop app's identifier instead (the same text as
/// `identifier` in `app/src-tauri/tauri.conf.json`). The installer puts the program itself in
/// `%LOCALAPPDATA%\Tacet`, so the data must not live there; and the uninstaller's "delete
/// application data" box removes exactly the folder with this name, so that ticking it really
/// does remove every transcript.
pub const WINDOWS_DATA_DIR: &str = "app.tacet.desktop";

fn env_dir(name: &str) -> Option<PathBuf> {
    match std::env::var_os(name) {
        Some(v) if !v.is_empty() => Some(PathBuf::from(v)),
        _ => None,
    }
}

/// The per-user data directory. `TACET_DATA_DIR` overrides the default.
pub fn data_dir() -> PathBuf {
    if let Some(dir) = env_dir("TACET_DATA_DIR") {
        return dir;
    }
    #[cfg(windows)]
    {
        if let Some(base) = env_dir("LOCALAPPDATA") {
            return base.join(WINDOWS_DATA_DIR);
        }
        if let Some(home) = env_dir("USERPROFILE") {
            return home.join("AppData").join("Local").join(WINDOWS_DATA_DIR);
        }
    }
    #[cfg(target_os = "macos")]
    {
        if let Some(home) = env_dir("HOME") {
            return home.join("Library").join("Application Support").join(APP_DIR);
        }
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        if let Some(base) = env_dir("XDG_DATA_HOME") {
            return base.join(APP_DIR.to_lowercase());
        }
        if let Some(home) = env_dir("HOME") {
            return home.join(".local").join("share").join(APP_DIR.to_lowercase());
        }
    }
    PathBuf::from(".").join(APP_DIR)
}

/// Where downloaded models are kept. `TACET_MODELS_DIR` overrides the default.
pub fn models_dir() -> PathBuf {
    env_dir("TACET_MODELS_DIR").unwrap_or_else(|| data_dir().join("models"))
}

/// Where meetings (transcripts, notes and optional recordings) are kept.
pub fn meetings_dir() -> PathBuf {
    env_dir("TACET_MEETINGS_DIR").unwrap_or_else(|| data_dir().join("meetings"))
}
