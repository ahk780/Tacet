//! Which apps are using an audio device right now.
//!
//! Tacet shows who is listening to the virtual microphone, and uses the same information
//! to notice that a call has started.

use anyhow::Result;
use serde::Serialize;

/// An app with a running stream on a device.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize)]
pub struct AudioApp {
    pub pid: u32,
    /// The program's name without path and extension, e.g. `zoom`.
    pub name: String,
}

/// Apps that currently record from (for a microphone) or play to (for an output) the
/// device, other than this process and the system itself.
pub fn active_apps(device_id: &str) -> Result<Vec<AudioApp>> {
    #[cfg(windows)]
    {
        windows_impl::active_apps(device_id)
    }
    #[cfg(not(windows))]
    {
        let _ = device_id;
        anyhow::bail!("audio devices are only supported on Windows in this version")
    }
}

#[cfg(windows)]
mod windows_impl {
    use anyhow::{Context, Result};
    use wasapi::{DeviceEnumerator, SessionState};
    use windows::core::PWSTR;
    use windows::Win32::Foundation::CloseHandle;
    use windows::Win32::System::Threading::{OpenProcess, QueryFullProcessImageNameW, PROCESS_NAME_FORMAT, PROCESS_QUERY_LIMITED_INFORMATION};

    use super::AudioApp;

    /// The program name of a process, if it may be asked for.
    fn process_name(pid: u32) -> Option<String> {
        // SAFETY: plain system calls; the handle is closed before returning, and the
        // buffer outlives the call that fills it.
        unsafe {
            let handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid).ok()?;
            let mut buffer = [0u16; 1024];
            let mut len = buffer.len() as u32;
            let result = QueryFullProcessImageNameW(handle, PROCESS_NAME_FORMAT(0), PWSTR(buffer.as_mut_ptr()), &mut len);
            let _ = CloseHandle(handle);
            result.ok()?;
            let path = String::from_utf16_lossy(&buffer[..len as usize]);
            let file = path.rsplit(['\\', '/']).next()?;
            let stem = file.strip_suffix(".exe").or_else(|| file.strip_suffix(".EXE")).unwrap_or(file);
            (!stem.is_empty()).then(|| stem.to_string())
        }
    }

    pub fn active_apps(device_id: &str) -> Result<Vec<AudioApp>> {
        let _ = wasapi::initialize_mta();
        let enumerator = DeviceEnumerator::new().context("opening the system's device list")?;
        let device = enumerator.get_device(device_id)?;
        let sessions = device.get_iaudiosessionmanager()?.get_audiosessionenumerator()?;
        let own = std::process::id();
        let mut apps: Vec<AudioApp> = Vec::new();
        for index in 0..sessions.get_count()? {
            let Ok(session) = sessions.get_session(index) else { continue };
            if !matches!(session.get_state(), Ok(SessionState::Active)) {
                continue;
            }
            // Process 0 is the system-sounds session.
            let Ok(pid) = session.get_process_id() else { continue };
            if pid == 0 || pid == own || apps.iter().any(|a| a.pid == pid) {
                continue;
            }
            let name = process_name(pid).unwrap_or_else(|| format!("process {pid}"));
            apps.push(AudioApp { pid, name });
        }
        apps.sort_by(|a, b| a.name.to_lowercase().cmp(&b.name.to_lowercase()).then(a.pid.cmp(&b.pid)));
        Ok(apps)
    }
}
