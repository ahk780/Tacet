//! Keeping meetings: each in a folder of its own under the meetings folder, holding
//! `meeting.json` (everything about it), `info.json` (the few facts a list needs, so that a
//! long list opens quickly) and, when the meeting was recorded, `audio.wav`.
//!
//! Nothing here leaves the computer, and deleting a meeting's folder deletes the meeting.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, Context, Result};
use chrono::{DateTime, Local};
use serde::{Deserialize, Serialize};

use crate::notes::Notes;
use crate::paths;
use crate::transcript::{excerpt, Transcript};

/// The time now, as local time with its offset: `2026-12-10T09:32:07+01:00`.
pub fn now() -> String {
    Local::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, false)
}

/// A stored time as people write it: `10 December 2026, 09:32`.
pub fn friendly_time(stored: &str) -> String {
    match DateTime::parse_from_rfc3339(stored) {
        Ok(time) => time.format("%-d %B %Y, %H:%M").to_string(),
        Err(_) => stored.to_string(),
    }
}

/// Where a meeting's words came from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Source {
    /// Listened to as it happened.
    #[default]
    Live,
    /// A recording brought in afterwards.
    File,
}

/// A moment pinned by the user during or after a meeting.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Bookmark {
    /// Seconds from the start of the meeting.
    pub start: f64,
    /// Short label or quote explaining why this moment mattered.
    pub note: String,
}

/// A meeting and everything known about it.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Meeting {
    pub id: String,
    pub title: String,
    /// The title was made up by Tacet and may be replaced by a better one.
    pub automatic_title: bool,
    /// When it began, as local time with its offset.
    pub started: String,
    /// How long it lasted.
    pub seconds: f64,
    /// The program the call was in, when known.
    pub app: Option<String>,
    pub source: Source,
    /// For a recording brought in: the name of the file.
    pub file_name: Option<String>,
    pub transcript: Transcript,
    pub notes: Option<Notes>,
    /// Key moments pinned by the user, ordered by timestamp.
    pub bookmarks: Vec<Bookmark>,
    /// Unit-length voiceprint centroid per speaker key (used locally to learn & recognise
    /// returning colleagues across meetings once renamed).
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub speaker_prints: HashMap<String, Vec<f32>>,
    /// The name of the audio file in the meeting's folder, when it was recorded.
    pub recording: Option<String>,
}

/// The few facts about a meeting that a list shows.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MeetingInfo {
    pub id: String,
    pub title: String,
    pub started: String,
    pub seconds: f64,
    pub app: Option<String>,
    pub source: Source,
    pub speakers: Vec<String>,
    pub words: usize,
    pub has_notes: bool,
    pub has_recording: bool,
    /// Action items not yet ticked off.
    pub open_actions: usize,
    /// Pinned moments in this meeting.
    pub bookmarks: usize,
    /// The summary, or failing that how the meeting began.
    pub preview: String,
}

impl Meeting {
    pub fn info(&self) -> MeetingInfo {
        let preview = match self.notes.as_ref().map(|n| n.summary.trim()).filter(|s| !s.is_empty()) {
            Some(summary) => summary.to_string(),
            None => self.transcript.segments.iter().map(|s| s.text.as_str()).collect::<Vec<_>>().join(" "),
        };
        MeetingInfo {
            id: self.id.clone(),
            title: self.title.clone(),
            started: self.started.clone(),
            seconds: self.seconds,
            app: self.app.clone(),
            source: self.source,
            speakers: self.transcript.speakers.iter().map(|s| s.name.clone()).collect(),
            words: self.transcript.word_count(),
            has_notes: self.notes.as_ref().map(|n| !n.is_empty()).unwrap_or(false),
            has_recording: self.recording.is_some(),
            open_actions: self.notes.as_ref().map(|n| n.action_items.iter().filter(|a| !a.done).count()).unwrap_or(0),
            bookmarks: self.bookmarks.len(),
            preview: shorten(&preview, 240),
        }
    }

    /// Take the title the notes suggest, unless the user has given the meeting a name.
    pub fn adopt_suggested_title(&mut self) {
        if !self.automatic_title {
            return;
        }
        if let Some(title) = self.notes.as_ref().and_then(|n| n.title.as_deref()).map(str::trim).filter(|t| !t.is_empty()) {
            self.title = title.to_string();
        }
    }

    /// Give the meeting a name of the user's choosing.
    pub fn rename(&mut self, title: &str) {
        let title = title.trim();
        if !title.is_empty() {
            self.title = title.to_string();
            self.automatic_title = false;
        }
    }

    /// Pin a moment in the meeting, keeping bookmarks ordered by timestamp.
    pub fn add_bookmark(&mut self, start: f64, note: &str) -> Bookmark {
        let bookmark = Bookmark {
            start: if start.is_finite() { start.max(0.0) } else { 0.0 },
            note: note.trim().to_string(),
        };
        let pos = self
            .bookmarks
            .iter()
            .position(|b| b.start > bookmark.start)
            .unwrap_or(self.bookmarks.len());
        self.bookmarks.insert(pos, bookmark.clone());
        bookmark
    }

    /// Remove a pinned moment by index. Returns true if it existed.
    pub fn remove_bookmark(&mut self, index: usize) -> bool {
        if index < self.bookmarks.len() {
            self.bookmarks.remove(index);
            true
        } else {
            false
        }
    }
}

fn shorten(text: &str, limit: usize) -> String {
    let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if text.chars().count() <= limit {
        return text;
    }
    let mut out: String = text.chars().take(limit).collect();
    if let Some(space) = out.rfind(' ') {
        out.truncate(space);
    }
    out.push('…');
    out
}

/// Where a search found something.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct MeetingHit {
    pub meeting: MeetingInfo,
    pub in_title: bool,
    pub in_notes: bool,
    /// The places in the transcript, best first: (seconds, speaker, excerpt).
    pub places: Vec<Place>,
}

/// A place in a transcript that a search found.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Place {
    pub segment: u64,
    pub start: f64,
    pub speaker: String,
    pub excerpt: String,
}

/// The meetings kept on this computer.
#[derive(Clone, Debug)]
pub struct MeetingStore {
    root: PathBuf,
}

const MEETING_FILE: &str = "meeting.json";
const INFO_FILE: &str = "info.json";
/// The name a meeting's recording is kept under.
pub const RECORDING_FILE: &str = "audio.wav";

impl MeetingStore {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    /// The usual place.
    pub fn standard() -> Self {
        Self::new(paths::meetings_dir())
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// A meeting's folder. Ids are names of folders and nothing else: anything that could
    /// point outside the meetings folder is refused.
    pub fn folder(&self, id: &str) -> Result<PathBuf> {
        let plain = !id.is_empty() && id.len() <= 64 && id.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_');
        if !plain {
            bail!("\"{id}\" is not the name of a meeting.");
        }
        Ok(self.root.join(id))
    }

    /// Begin a meeting: it gets an id, a folder and a title, and is saved when [`Self::save`]
    /// is called.
    pub fn create(&self, source: Source, app: Option<&str>, file_name: Option<&str>) -> Result<Meeting> {
        let time = Local::now();
        let stamp = time.format("%Y%m%d-%H%M%S").to_string();
        let mut id = stamp.clone();
        let mut number = 2;
        // Taking the folder is what reserves the id.
        std::fs::create_dir_all(&self.root).with_context(|| format!("Could not create {}", self.root.display()))?;
        loop {
            match std::fs::create_dir(self.root.join(&id)) {
                Ok(()) => break,
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists && number < 1000 => {
                    id = format!("{stamp}-{number}");
                    number += 1;
                }
                Err(e) => return Err(anyhow!("Could not create a folder for the meeting: {e}")),
            }
        }
        let when = time.format("%-d %b %Y, %H:%M").to_string();
        let app = app.map(str::trim).filter(|a| !a.is_empty());
        let title = match (source, file_name, app) {
            (Source::File, Some(name), _) => {
                Path::new(name).file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| name.to_string())
            }
            (_, _, Some(app)) => format!("{app} call, {when}"),
            _ => format!("Meeting, {when}"),
        };
        Ok(Meeting {
            id,
            title,
            automatic_title: true,
            started: time.to_rfc3339_opts(chrono::SecondsFormat::Secs, false),
            app: app.map(str::to_string),
            source,
            file_name: file_name.map(str::to_string),
            ..Default::default()
        })
    }

    /// Write a meeting to disk. A crash in the middle leaves the previous version intact.
    pub fn save(&self, meeting: &Meeting) -> Result<()> {
        let folder = self.folder(&meeting.id)?;
        std::fs::create_dir_all(&folder).with_context(|| format!("Could not create {}", folder.display()))?;
        write_whole(&folder.join(MEETING_FILE), &serde_json::to_vec(meeting)?)?;
        write_whole(&folder.join(INFO_FILE), &serde_json::to_vec(&meeting.info())?)?;
        Ok(())
    }

    pub fn load(&self, id: &str) -> Result<Meeting> {
        let path = self.folder(id)?.join(MEETING_FILE);
        let bytes = std::fs::read(&path).map_err(|_| anyhow!("There is no meeting \"{id}\"."))?;
        let mut meeting: Meeting =
            serde_json::from_slice(&bytes).with_context(|| format!("{} is damaged", path.display()))?;
        // The folder's name is the id, whatever the file says.
        meeting.id = id.to_string();
        Ok(meeting)
    }

    /// All meetings, the latest first.
    pub fn list(&self) -> Vec<MeetingInfo> {
        let Ok(entries) = std::fs::read_dir(&self.root) else {
            return Vec::new();
        };
        let mut all: Vec<MeetingInfo> = Vec::new();
        for entry in entries.flatten() {
            let folder = entry.path();
            let Some(id) = folder.file_name().and_then(|n| n.to_str()).map(str::to_string) else { continue };
            if !folder.join(MEETING_FILE).is_file() || self.folder(&id).is_err() {
                continue;
            }
            let quick = std::fs::read(folder.join(INFO_FILE))
                .ok()
                .and_then(|bytes| serde_json::from_slice::<MeetingInfo>(&bytes).ok())
                .filter(|info| info.id == id);
            match quick {
                Some(info) => all.push(info),
                // No summary card, or a stale one: read the meeting itself and repair it.
                None => match self.load(&id) {
                    Ok(meeting) => {
                        let info = meeting.info();
                        let _ = write_whole(&folder.join(INFO_FILE), &serde_json::to_vec(&info).unwrap_or_default());
                        all.push(info);
                    }
                    Err(e) => log::warn!("skipping a meeting that cannot be read: {e:#}"),
                },
            }
        }
        all.sort_by(|a, b| b.started.cmp(&a.started).then(b.id.cmp(&a.id)));
        all
    }

    /// Delete a meeting with its recording.
    pub fn delete(&self, id: &str) -> Result<()> {
        let folder = self.folder(id)?;
        if !folder.join(MEETING_FILE).is_file() && !folder.is_dir() {
            bail!("There is no meeting \"{id}\".");
        }
        std::fs::remove_dir_all(&folder).with_context(|| format!("Could not delete {}", folder.display()))
    }

    /// The meeting's recording, if it has one that is still there.
    pub fn recording(&self, meeting: &Meeting) -> Option<PathBuf> {
        let name = meeting.recording.as_deref()?;
        // A plain file name inside the folder, nothing else.
        if name.contains(['/', '\\']) || name.contains("..") {
            return None;
        }
        let path = self.folder(&meeting.id).ok()?.join(name);
        path.is_file().then_some(path)
    }

    /// Move a recording into the meeting's folder and remember it.
    pub fn adopt_recording(&self, meeting: &mut Meeting, from: &Path) -> Result<()> {
        let folder = self.folder(&meeting.id)?;
        std::fs::create_dir_all(&folder)?;
        let to = folder.join(RECORDING_FILE);
        if from != to {
            // Across drives a rename is not possible: copy, then remove.
            if std::fs::rename(from, &to).is_err() {
                std::fs::copy(from, &to).with_context(|| format!("Could not keep the recording {}", from.display()))?;
                let _ = std::fs::remove_file(from);
            }
        }
        meeting.recording = Some(RECORDING_FILE.to_string());
        Ok(())
    }

    /// Copy an imported recording into the meeting's folder without removing the original file,
    /// so the meeting can be played back and seeked in the UI.
    pub fn copy_recording(&self, meeting: &mut Meeting, source: &Path) -> Result<()> {
        let folder = self.folder(&meeting.id)?;
        std::fs::create_dir_all(&folder)?;
        let ext = source
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .filter(|e| !e.is_empty() && e.len() <= 8 && e.chars().all(|c| c.is_ascii_alphanumeric()))
            .unwrap_or_else(|| "wav".to_string());
        let name = format!("audio.{ext}");
        let to = folder.join(&name);
        if source != to {
            std::fs::copy(source, &to)
                .with_context(|| format!("Could not copy the recording {}", source.display()))?;
        }
        meeting.recording = Some(name);
        Ok(())
    }

    /// Delete a meeting's recording and keep the rest.
    pub fn delete_recording(&self, meeting: &mut Meeting) -> Result<()> {
        if let Some(path) = self.recording(meeting) {
            std::fs::remove_file(&path).with_context(|| format!("Could not delete {}", path.display()))?;
        }
        meeting.recording = None;
        self.save(meeting)
    }

    /// Meetings in which every word of `query` occurs (in the title, the notes or what was
    /// said), the latest first, each with the best places in its transcript.
    pub fn search(&self, query: &str, limit: usize) -> Vec<MeetingHit> {
        let needles: Vec<String> = query.split_whitespace().map(|w| w.to_lowercase()).collect();
        if needles.is_empty() {
            return Vec::new();
        }
        // Reading the file as text first spares parsing the meetings that cannot match. A word
        // containing a character that is written differently inside the file would be missed
        // that way, so such queries skip the shortcut.
        let shortcut = needles.iter().all(|n| !n.contains(['"', '\\']) && !n.chars().any(|c| c.is_control()));
        let mut found = Vec::new();
        for info in self.list() {
            if found.len() >= limit.max(1) {
                break;
            }
            let Ok(folder) = self.folder(&info.id) else { continue };
            let Ok(raw) = std::fs::read_to_string(folder.join(MEETING_FILE)) else { continue };
            if shortcut {
                let low = raw.to_lowercase();
                if !needles.iter().all(|n| low.contains(n.as_str())) {
                    continue;
                }
            }
            let Ok(meeting) = serde_json::from_str::<Meeting>(&raw) else { continue };
            let title = meeting.title.to_lowercase();
            let mut notes = meeting.notes.as_ref().map(|n| n.to_markdown().to_lowercase()).unwrap_or_default();
            for b in &meeting.bookmarks {
                if !b.note.is_empty() {
                    notes.push('\n');
                    notes.push_str(&b.note.to_lowercase());
                }
            }
            let mut places: Vec<(usize, Place)> = Vec::new();
            let mut said = String::new();
            for segment in &meeting.transcript.segments {
                let mut text = segment.text.to_lowercase();
                if let Some(t) = &segment.translation {
                    text.push('\n');
                    text.push_str(&t.to_lowercase());
                }
                let matched = needles.iter().filter(|n| text.contains(n.as_str())).count();
                if matched > 0 {
                    let first = needles.iter().find(|n| text.contains(n.as_str())).expect("one matched");
                    places.push((
                        matched,
                        Place {
                            segment: segment.id,
                            start: segment.start,
                            speaker: meeting.transcript.speaker_name(&segment.speaker).to_string(),
                            excerpt: excerpt(&segment.text, first, 160),
                        },
                    ));
                }
                said.push_str(&text);
                said.push('\n');
            }
            let everywhere = format!("{title}\n{notes}\n{said}");
            if !needles.iter().all(|n| everywhere.contains(n.as_str())) {
                continue;
            }
            // Places holding more of the words come first; then in the order they were said.
            places.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.start.total_cmp(&b.1.start)));
            found.push(MeetingHit {
                meeting: info,
                in_title: needles.iter().any(|n| title.contains(n.as_str())),
                in_notes: needles.iter().any(|n| notes.contains(n.as_str())),
                places: places.into_iter().take(5).map(|p| p.1).collect(),
            });
        }
        found
    }
}

/// Write a file so that it is either the old version or the new one, never half of each.
/// Retries briefly on Windows where antivirus scanners can hold a newly written file for a moment.
fn write_whole(path: &Path, bytes: &[u8]) -> Result<()> {
    let partial = path.with_extension("json.partial");
    std::fs::write(&partial, bytes).with_context(|| format!("Could not write {}", partial.display()))?;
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::notes::ActionItem;
    use crate::transcript::{Channel, Segment};

    fn store(name: &str) -> MeetingStore {
        let dir = std::env::temp_dir().join(format!("tacet-meetings-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        MeetingStore::new(dir)
    }

    fn say(transcript: &mut Transcript, who: &str, start: f64, text: &str) {
        let key = who.to_lowercase();
        transcript.ensure_speaker(&key, who);
        transcript.add(Segment {
            id: 0,
            channel: Channel::Them,
            speaker: key,
            start,
            end: start + 3.0,
            text: text.to_string(),
            words: Vec::new(),
            language: None,
            translation: None,
        });
    }

    #[test]
    fn meetings_are_kept_listed_and_deleted() {
        let store = store("keep");
        assert!(store.list().is_empty());

        let mut first = store.create(Source::Live, Some("Zoom"), None).unwrap();
        assert!(first.title.starts_with("Zoom call, "), "{}", first.title);
        assert!(first.automatic_title);
        say(&mut first.transcript, "Anna", 0.0, "Let us talk about the travel budget.");
        say(&mut first.transcript, "Ben", 4.0, "It is over by ten percent.");
        first.seconds = 8.0;
        store.save(&first).unwrap();

        // Two meetings begun in the same second get different ids.
        let mut second = store.create(Source::File, None, Some("C:\\calls\\interview with Dana.m4a")).unwrap();
        assert_ne!(second.id, first.id);
        assert_eq!(second.title, "interview with Dana");
        second.started = "2031-01-01T10:00:00+00:00".into();
        second.notes = Some(Notes {
            title: Some("Interview with Dana".into()),
            summary: "Dana was interviewed about the pineapple project.".into(),
            action_items: vec![
                ActionItem { task: "Call Dana back".into(), ..Default::default() },
                ActionItem { task: "Send the form".into(), done: true, ..Default::default() },
            ],
            ..Default::default()
        });
        second.adopt_suggested_title();
        assert_eq!(second.title, "Interview with Dana");
        store.save(&second).unwrap();

        let back = store.load(&first.id).unwrap();
        assert_eq!(back, first);

        let list = store.list();
        assert_eq!(list.iter().map(|m| m.id.as_str()).collect::<Vec<_>>(), [second.id.as_str(), first.id.as_str()]);
        assert_eq!(list[0].open_actions, 1);
        assert!(list[0].has_notes && !list[0].has_recording);
        assert_eq!(list[0].preview, "Dana was interviewed about the pineapple project.");
        assert_eq!(list[1].speakers, ["Anna", "Ben"]);
        assert_eq!(list[1].words, 13);
        assert!(list[1].preview.starts_with("Let us talk about the travel budget."));

        // A name the user chose is not replaced by a suggestion.
        let mut renamed = back.clone();
        renamed.rename("  Budget talk ");
        renamed.notes = Some(Notes { title: Some("Something else".into()), ..Default::default() });
        renamed.adopt_suggested_title();
        assert_eq!(renamed.title, "Budget talk");
        store.save(&renamed).unwrap();
        assert_eq!(store.list()[1].title, "Budget talk");

        // The list repairs itself when the summary card is missing or damaged.
        std::fs::write(store.folder(&first.id).unwrap().join(INFO_FILE), "not json").unwrap();
        std::fs::remove_file(store.folder(&second.id).unwrap().join(INFO_FILE)).unwrap();
        assert_eq!(store.list().len(), 2);
        assert!(store.folder(&second.id).unwrap().join(INFO_FILE).is_file());

        store.delete(&first.id).unwrap();
        assert_eq!(store.list().len(), 1);
        assert!(store.load(&first.id).is_err());
        assert!(store.delete("20200101-000000").is_err());
        std::fs::remove_dir_all(store.root()).unwrap();
    }

    #[test]
    fn ids_cannot_point_outside_the_meetings_folder() {
        let store = store("ids");
        for bad in ["", "..", "../x", "a/b", "a\\b", "C:", "x y", &"a".repeat(65)] {
            assert!(store.folder(bad).is_err(), "{bad:?}");
            assert!(store.load(bad).is_err());
            assert!(store.delete(bad).is_err());
        }
        assert!(store.folder("20261210-093207-2").is_ok());
        let meeting = Meeting { id: "ok".into(), recording: Some("..\\..\\secret.wav".into()), ..Default::default() };
        assert_eq!(store.recording(&meeting), None);
    }

    #[test]
    fn recordings_are_kept_with_their_meeting() {
        let store = store("audio");
        let mut meeting = store.create(Source::Live, None, None).unwrap();
        assert!(meeting.title.starts_with("Meeting, "));
        let outside = store.root().join("just-recorded.wav");
        std::fs::write(&outside, b"RIFF").unwrap();
        store.adopt_recording(&mut meeting, &outside).unwrap();
        store.save(&meeting).unwrap();
        assert!(!outside.exists());
        let kept = store.recording(&meeting).unwrap();
        assert_eq!(kept, store.folder(&meeting.id).unwrap().join(RECORDING_FILE));
        assert!(store.list()[0].has_recording);

        store.delete_recording(&mut meeting).unwrap();
        assert!(!kept.exists());
        assert!(!store.list()[0].has_recording);
        assert_eq!(store.load(&meeting.id).unwrap().recording, None);
        std::fs::remove_dir_all(store.root()).unwrap();
    }

    #[test]
    fn search_looks_through_titles_notes_and_what_was_said() {
        let store = store("search");
        let mut budget = store.create(Source::Live, None, None).unwrap();
        budget.rename("Budget talk");
        budget.started = "2026-03-01T10:00:00+00:00".into();
        say(&mut budget.transcript, "Anna", 0.0, "Let us talk about the travel budget.");
        say(&mut budget.transcript, "Ben", 4.0, "Travel is over budget by ten percent, she said \"freeze it\".");
        say(&mut budget.transcript, "Anna", 9.0, "Then the conference trip moves to spring.");
        store.save(&budget).unwrap();

        let mut hiring = store.create(Source::Live, None, None).unwrap();
        hiring.rename("Hiring");
        hiring.started = "2026-04-01T10:00:00+00:00".into();
        say(&mut hiring.transcript, "Cleo", 0.0, "We need two more engineers.");
        hiring.notes = Some(Notes { summary: "Two engineers are to be hired; the budget allows it.".into(), ..Default::default() });
        store.save(&hiring).unwrap();

        let hits = store.search("BUDGET", 10);
        assert_eq!(hits.iter().map(|h| h.meeting.title.as_str()).collect::<Vec<_>>(), ["Hiring", "Budget talk"]);
        assert!(hits[0].in_notes && !hits[0].in_title && hits[0].places.is_empty());
        assert!(hits[1].in_title && hits[1].places.len() == 2);

        // Every word must be somewhere in the meeting; places with more of them come first.
        let hits = store.search("travel percent", 10);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].places[0].speaker, "Ben");
        assert_eq!(hits[0].places[0].start, 4.0);
        assert!(hits[0].places[0].excerpt.contains("ten percent"));
        assert_eq!(hits[0].places.len(), 2);

        assert!(store.search("engineers budget", 10).len() == 1);
        assert!(store.search("zebra", 10).is_empty());
        assert!(store.search("   ", 10).is_empty());
        // Characters that are written differently inside the file are still found.
        assert_eq!(store.search("\"freeze", 10).len(), 1);
        assert_eq!(store.search("budget", 1).len(), 1);
        std::fs::remove_dir_all(store.root()).unwrap();
    }

    #[test]
    fn times_read_the_way_people_write_them() {
        assert_eq!(friendly_time("2026-12-10T09:32:07+01:00"), "10 December 2026, 09:32");
        assert_eq!(friendly_time("yesterday"), "yesterday");
        let stamp = now();
        assert!(DateTime::parse_from_rfc3339(&stamp).is_ok(), "{stamp}");
    }

    #[test]
    fn bookmarks_sort_persist_and_are_searchable() {
        let store = store("bookmarks");
        let mut m = store.create(Source::Live, None, None).unwrap();
        m.rename("Architecture review");
        m.add_bookmark(92.5, "  Decided to migrate to Rust  ");
        m.add_bookmark(14.0, "Latency target under 40ms");
        assert_eq!(m.bookmarks.len(), 2);
        assert_eq!(m.bookmarks[0].start, 14.0);
        assert_eq!(m.bookmarks[1].note, "Decided to migrate to Rust");
        assert_eq!(m.info().bookmarks, 2);
        store.save(&m).unwrap();

        let loaded = store.load(&m.id).unwrap();
        assert_eq!(loaded.bookmarks, m.bookmarks);
        let hits = store.search("latency 40ms", 5);
        assert_eq!(hits.len(), 1);
        assert!(hits[0].in_notes);

        let mut loaded = loaded;
        assert!(loaded.remove_bookmark(0));
        assert!(!loaded.remove_bookmark(5));
        assert_eq!(loaded.bookmarks.len(), 1);
        std::fs::remove_dir_all(store.root()).unwrap();
    }

    #[test]
    fn corrupt_files_and_fifty_meetings_recover_and_search_cleanly() {
        let store = store("chaos");
        let mut valid_ids = Vec::new();
        for i in 0..50 {
            let mut m = store.create(Source::Live, Some("Zoom"), None).unwrap();
            m.rename(&format!("Sprint Sync #{i}"));
            m.started = format!("2026-05-{:02}T{:02}:00:00+00:00", 1 + (i % 28), i % 24);
            say(&mut m.transcript, "Priya", 0.0, &format!("Milestone {i} covers topic alpha{i}."));
            if i == 37 {
                m.add_bookmark(12.0, "Zero-downtime PostgreSQL upgrade approved");
            }
            store.save(&m).unwrap();
            valid_ids.push(m.id);
        }

        // Corrupt one meeting's info.json (must auto-repair) and create a broken meeting folder (must skip safely).
        let broken_info = store.folder(&valid_ids[0]).unwrap().join(INFO_FILE);
        std::fs::write(&broken_info, "{truncated json").unwrap();
        let corrupt_folder = store.root().join("20260599-999999");
        std::fs::create_dir_all(&corrupt_folder).unwrap();
        std::fs::write(corrupt_folder.join(MEETING_FILE), "<<<not valid json>>>").unwrap();

        let listed = store.list();
        assert_eq!(listed.len(), 50, "corrupt meeting folder must be skipped without crashing");
        let hits = store.search("PostgreSQL approved", 10);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].meeting.title, "Sprint Sync #37");

        // Corrupted known_voices.json recovers cleanly as empty directory.
        let bad_voices = store.root().join("known_voices.json");
        std::fs::write(&bad_voices, "{broken").unwrap();
        assert!(crate::speakers::VoiceDirectory::load(&bad_voices).people().is_empty());

        std::fs::remove_dir_all(store.root()).unwrap();
    }
}
