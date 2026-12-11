//! Slow work, done off to the side: notes, answers, translation, bringing in recordings,
//! downloading models, the test recording. Each piece of work is a job that reports how far
//! it is and can be cancelled.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use serde::Serialize;
use serde_json::{json, Value};
use tacet_assist::export::{export, file_name, ExportFormat};
use tacet_assist::llm::{Llm, Message};
use tacet_assist::meetings::Source;
use tacet_assist::models;
use tacet_assist::notes::{
    ask, ask_all, basic_ask, basic_ask_all, basic_notes_with_options, write_notes, NoteOptions,
};
use tacet_assist::recording::{transcribe_file, RecordingOptions, RecordingStage};
use tacet_assist::translate::{language_name, translate_transcript};
use tacet_audio::TapSource;
use tacet_core::SAMPLE_RATE;

use crate::{App, AppEvent};

/// A piece of slow work and how far it is.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct JobInfo {
    pub job: u64,
    /// "notes", "ask", "translate", "import", "models" or "test".
    pub what: String,
    /// What it works on: a meeting's id, a file, a model.
    pub target: String,
    /// What it is doing at the moment, in a word.
    pub stage: String,
    /// How far it is, from 0 to 1.
    pub done: f64,
}

pub(crate) struct Running {
    info: JobInfo,
    cancel: Arc<AtomicBool>,
}

/// What a job is given to work with.
pub(crate) struct Job {
    app: App,
    id: u64,
    pub cancel: Arc<AtomicBool>,
    reported: Instant,
}

impl Job {
    /// Say how far the work is. Announced at most ten times a second.
    pub fn progress(&mut self, stage: &str, done: f64) {
        let mut jobs = self.app.0.jobs.lock().unwrap();
        let Some(running) = jobs.get_mut(&self.id) else { return };
        let new_stage = running.info.stage != stage;
        running.info.stage = stage.to_string();
        running.info.done = if done.is_finite() { done.clamp(0.0, 1.0) } else { 0.0 };
        if new_stage || self.reported.elapsed() > Duration::from_millis(100) {
            self.reported = Instant::now();
            let info = running.info.clone();
            drop(jobs);
            self.app.emit(AppEvent::Job { job: info });
        }
    }

    pub fn target(&mut self, target: &str) {
        if let Some(running) = self.app.0.jobs.lock().unwrap().get_mut(&self.id) {
            running.info.target = target.to_string();
        }
    }

    pub fn text(&self, text: &str) {
        self.app.emit(AppEvent::JobText { job: self.id, text: text.to_string() });
    }
}

impl App {
    pub(crate) fn job(&self, what: &str, target: &str, work: impl FnOnce(&App, &mut Job) -> Result<Value> + Send + 'static) -> u64 {
        let id = self.0.next_job.fetch_add(1, Ordering::Relaxed);
        let cancel = Arc::new(AtomicBool::new(false));
        let info = JobInfo { job: id, what: what.to_string(), target: target.to_string(), stage: "starting".to_string(), done: 0.0 };
        self.0.jobs.lock().unwrap().insert(id, Running { info: info.clone(), cancel: cancel.clone() });
        self.emit(AppEvent::Job { job: info });
        let app = self.clone();
        let spawned = std::thread::Builder::new().name(format!("tacet-{what}")).spawn(move || {
            let mut job = Job { app: app.clone(), id, cancel, reported: Instant::now() };
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| work(&app, &mut job)))
                .unwrap_or_else(|_| Err(anyhow!("Something went wrong inside Tacet.")));
            let info = app.0.jobs.lock().unwrap().remove(&id).map(|running| running.info);
            let Some(mut info) = info else { return };
            let (error, result) = match outcome {
                Ok(result) => {
                    info.done = 1.0;
                    (None, result)
                }
                Err(_) if job.cancel.load(Ordering::Relaxed) => (Some("Cancelled.".to_string()), Value::Null),
                Err(e) => (Some(format!("{e:#}")), Value::Null),
            };
            info.stage = "done".to_string();
            app.emit(AppEvent::JobDone { job: info, error, result });
        });
        if let Err(e) = spawned {
            let running = self.0.jobs.lock().unwrap().remove(&id);
            if let Some(running) = running {
                self.emit(AppEvent::JobDone { job: running.info, error: Some(format!("{e}")), result: Value::Null });
            }
        }
        id
    }

    /// The work in progress.
    pub fn jobs(&self) -> Vec<JobInfo> {
        let mut jobs: Vec<JobInfo> = self.0.jobs.lock().unwrap().values().map(|running| running.info.clone()).collect();
        jobs.sort_by_key(|job| job.job);
        jobs
    }

    /// Ask a job to stop. It ends with the error "Cancelled."
    pub fn cancel_job(&self, job: u64) {
        if let Some(running) = self.0.jobs.lock().unwrap().get(&job) {
            running.cancel.store(true, Ordering::Relaxed);
        }
    }

    pub(crate) fn cancel_all_jobs(&self) {
        for running in self.0.jobs.lock().unwrap().values() {
            running.cancel.store(true, Ordering::Relaxed);
        }
    }

    /// Wait until no work is in progress (for the command line and for tests).
    pub fn wait_for_jobs(&self) {
        while !self.0.jobs.lock().unwrap().is_empty() {
            std::thread::sleep(Duration::from_millis(30));
        }
    }

    /// If a job with the same kind and target is already running, return its id instead of
    /// spawning a duplicate.
    fn existing_job(&self, what: &str, target: &str) -> Option<u64> {
        self.0
            .jobs
            .lock()
            .unwrap()
            .values()
            .find(|r| r.info.what == what && (target.is_empty() || r.info.target == target))
            .map(|r| r.info.job)
    }

    /// Write the notes of a meeting: with the language model when one answers, otherwise the
    /// simple notes Tacet can make by itself.
    pub fn write_notes(&self, meeting: &str) -> u64 {
        self.write_notes_with_style(meeting, None)
    }

    /// Write the notes of a meeting using an optional per-meeting note template override.
    pub fn write_notes_with_style(&self, meeting: &str, style: Option<tacet_assist::notes::NoteStyle>) -> u64 {
        if let Some(existing) = self.existing_job("notes", meeting) {
            return existing;
        }
        let id = meeting.to_string();
        self.job("notes", meeting, move |app, job| {
            app.not_running(&id)?;
            let meeting = app.meeting(&id)?;
            let assistant = app.settings().assistant;
            let options = NoteOptions {
                style: style.unwrap_or(assistant.note_style),
                instructions: assistant.note_instructions.clone(),
                language: assistant.notes_language.as_deref().map(str::trim).filter(|l| !l.is_empty()).map(language_name),
                bookmarks: meeting.bookmarks.clone(),
            };
            job.progress("writing", 0.0);
            let cancel = job.cancel.clone();
            let written = write_notes(
                &Llm::new(assistant.llm),
                &meeting.transcript,
                &options,
                &mut |done, total| job.progress("writing", done as f64 / total.max(1) as f64),
                &cancel,
            );
            let (notes, simple) = match written {
                Ok(notes) => (notes, None),
                Err(e) if cancel.load(Ordering::Relaxed) => return Err(e),
                Err(e) => (basic_notes_with_options(&meeting.transcript, &options), Some(format!("{e:#}"))),
            };
            app.edit_meeting(&id, |meeting| {
                meeting.notes = Some(notes);
                meeting.adopt_suggested_title();
                Ok(())
            })?;
            // Simple notes are a result, not a failure; the reason is passed along.
            Ok(json!({ "simple": simple.is_some(), "reason": simple }))
        })
    }

    /// Answer a question about a meeting. The answer arrives as [`AppEvent::JobText`] while
    /// it is written, and whole in the result.
    pub fn ask(&self, meeting: &str, question: &str, history: Vec<Message>) -> u64 {
        let (id, question) = (meeting.to_string(), question.to_string());
        self.job("ask", meeting, move |app, job| {
            let meeting = match app.live_meeting().filter(|live| live.id == id) {
                Some(live) => live,
                None => app.meeting(&id)?,
            };
            job.progress("thinking", 0.0);
            let cancel = job.cancel.clone();
            match ask(&app.llm(), &meeting.transcript, meeting.notes.as_ref(), &history, &question, &mut |text| job.text(text), &cancel) {
                Ok(reply) => Ok(json!({ "answer": reply.text, "model": reply.model, "seconds": reply.seconds, "simple": false })),
                Err(e) if cancel.load(Ordering::Relaxed) => Err(e),
                Err(_) => {
                    let answer = basic_ask(&meeting.transcript, meeting.notes.as_ref(), &history, &question);
                    job.text(&answer);
                    Ok(json!({ "answer": answer, "model": "built-in", "seconds": 0.0, "simple": true }))
                }
            }
        })
    }

    /// Answer a question across ALL stored meetings (plus any active live meeting). Streams
    /// locally with the configured LLM, or falls back to zero-LLM cross-meeting BM25 retrieval.
    pub fn ask_all_meetings(&self, question: &str, history: Vec<Message>) -> u64 {
        let question = question.to_string();
        self.job("ask_all", "all", move |app, job| {
            let mut meetings = Vec::new();
            let mut live_id = None;
            if let Some(live) = app.live_meeting() {
                live_id = Some(live.id.clone());
                meetings.push(live);
            }
            for info in app.meetings() {
                if live_id.as_deref() == Some(info.id.as_str()) {
                    continue;
                }
                if let Ok(m) = app.meeting(&info.id) {
                    meetings.push(m);
                }
            }
            job.progress("searching", 0.0);
            let cancel = job.cancel.clone();
            match ask_all(&app.llm(), &meetings, &history, &question, &mut |text| job.text(text), &cancel) {
                Ok(reply) => Ok(json!({
                    "answer": reply.text,
                    "model": reply.model,
                    "seconds": reply.seconds,
                    "meetings": meetings.len(),
                    "simple": false
                })),
                Err(e) if cancel.load(Ordering::Relaxed) => Err(e),
                Err(_) => {
                    let answer = basic_ask_all(&meetings, &history, &question);
                    job.text(&answer);
                    Ok(json!({
                        "answer": answer,
                        "model": "built-in",
                        "seconds": 0.0,
                        "meetings": meetings.len(),
                        "simple": true
                    }))
                }
            }
        })
    }

    /// Translate every line of a stored meeting.
    pub fn translate_meeting(&self, meeting: &str, to: &str, again: bool) -> u64 {
        if let Some(existing) = self.existing_job("translate", meeting) {
            return existing;
        }
        let (id, to) = (meeting.to_string(), to.to_string());
        self.job("translate", meeting, move |app, job| {
            app.not_running(&id)?;
            let mut transcript = app.meeting(&id)?.transcript;
            job.progress("translating", 0.0);
            let cancel = job.cancel.clone();
            let lines = translate_transcript(
                &app.llm(),
                &mut transcript,
                &to,
                again,
                &mut |done, total| job.progress("translating", done as f64 / total.max(1) as f64),
                &cancel,
            )?;
            // Only the translations are carried over: the meeting may have been renamed meanwhile.
            app.edit_meeting(&id, |meeting| {
                for line in &transcript.segments {
                    if let Some(stored) = meeting.transcript.segment_mut(line.id) {
                        stored.translation = line.translation.clone();
                    }
                }
                Ok(())
            })?;
            Ok(json!({ "lines": lines }))
        })
    }

    /// Bring in a recording: it becomes a meeting with a transcript, and notes when the
    /// settings say so. `me_on_the_left`: a stereo file with the user on the left channel.
    pub fn import_recording(&self, path: &Path, me_on_the_left: bool) -> u64 {
        let path = path.to_path_buf();
        self.job("import", &path.display().to_string(), move |app, job| {
            let assistant = app.settings().assistant;
            let options = RecordingOptions {
                transcriber: app.transcriber_options(),
                label_speakers: assistant.label_speakers,
                me_on_the_left,
                my_name: assistant.my_name.clone(),
                known_voices: app.voice_directory(),
                ..Default::default()
            };
            let cancel = job.cancel.clone();
            let outcome = transcribe_file(
                &app.0.speech,
                &path,
                &options,
                &mut |progress| {
                    let stage = match progress.stage {
                        RecordingStage::Reading => "reading",
                        RecordingStage::FindingSpeech => "finding speech",
                        RecordingStage::FindingSpeakers => "finding speakers",
                        RecordingStage::Transcribing => "transcribing",
                        RecordingStage::Done => "finishing",
                    };
                    job.progress(stage, progress.done);
                },
                &cancel,
            )?;
            if outcome.transcript.is_empty() {
                bail!("No speech was found in this recording.");
            }
            let name = path.file_name().map(|n| n.to_string_lossy().to_string());
            let mut meeting = app.0.meetings.create(Source::File, None, name.as_deref())?;
            meeting.transcript = outcome.transcript;
            meeting.speaker_prints = outcome.speaker_prints;
            meeting.seconds = outcome.seconds;
            if let Err(e) = app.0.meetings.copy_recording(&mut meeting, &path) {
                log::warn!("imported recording could not be copied for playback: {e:#}");
            }
            app.0.meetings.save(&meeting)?;
            job.target(&meeting.id);
            app.emit(AppEvent::MeetingsChanged { id: meeting.id.clone() });
            if assistant.notes_automatically {
                app.write_notes(&meeting.id);
            }
            Ok(json!({ "meeting": meeting.id }))
        })
    }

    /// Download and check models, one after the other.
    pub fn install_models(&self, ids: &[String]) -> u64 {
        if let Some(existing) = self.existing_job("models", "") {
            return existing;
        }
        let ids = ids.to_vec();
        self.job("models", &ids.join(", "), move |app, job| {
            let store = app.0.speech.store();
            let mut audio_model_installed = false;
            for (index, id) in ids.iter().enumerate() {
                let spec = models::find(id).ok_or_else(|| anyhow!("There is no model called \"{id}\"."))?;
                let cancel = job.cancel.clone();
                let installed = store.install(
                    spec,
                    &mut |progress| {
                        let part = if progress.total > 0 { progress.done as f64 / progress.total as f64 } else { 0.0 };
                        job.target(&progress.id);
                        job.progress(&format!("{:?}", progress.stage).to_lowercase(), (index as f64 + part) / ids.len() as f64);
                    },
                    &cancel,
                );
                if installed.is_ok() && matches!(id.as_str(), "dpdfnet8-48khz-hr" | "voxlock-int8") {
                    audio_model_installed = true;
                }
                app.emit(AppEvent::Models);
                installed.with_context(|| format!("Installing {}", spec.name))?;
            }
            if audio_model_installed {
                app.refresh_engine_assets();
            }
            Ok(json!({ "installed": ids }))
        })
    }

    /// Where the two files of the microphone test are: what the microphone picked up, and
    /// what Tacet made of it.
    pub fn test_recordings(&self) -> (PathBuf, PathBuf) {
        let folder = self.0.options.data_dir.join("test");
        (folder.join("original.wav"), folder.join("cleaned.wav"))
    }

    /// Record the microphone for a few seconds, before and after Tacet, for comparing by ear.
    pub fn record_test(&self, seconds: f32) -> u64 {
        let seconds = if seconds.is_finite() { seconds.clamp(1.0, 60.0) } else { 5.0 };
        self.job("test", "microphone", move |app, job| {
            let taps = app.0.engine.lock().unwrap().as_ref().map(|engine| {
                (engine.open_tap(TapSource::MicrophoneRaw, seconds + 5.0), engine.open_tap(TapSource::MicrophoneProcessed, seconds + 5.0))
            });
            let Some((mut raw, mut cleaned)) = taps else { bail!("Switch Tacet on first.") };
            let wanted = (seconds * SAMPLE_RATE as f32) as usize;
            let (mut original, mut processed) = (Vec::with_capacity(wanted), Vec::with_capacity(wanted));
            let began = Instant::now();
            while original.len() < wanted || processed.len() < wanted {
                if job.cancel.load(Ordering::Relaxed) {
                    bail!("Cancelled.");
                }
                if began.elapsed().as_secs_f32() > seconds + 3.0 {
                    bail!("Nothing is coming from the microphone.");
                }
                raw.read(&mut original);
                cleaned.read(&mut processed);
                job.progress("recording", original.len().min(processed.len()) as f64 / wanted as f64);
                std::thread::sleep(Duration::from_millis(30));
            }
            let (first, second) = app.test_recordings();
            std::fs::create_dir_all(first.parent().unwrap())?;
            for (path, samples) in [(&first, &original[..wanted]), (&second, &processed[..wanted])] {
                let spec = hound::WavSpec { channels: 1, sample_rate: SAMPLE_RATE as u32, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
                let mut writer = hound::WavWriter::create(path, spec).with_context(|| format!("Could not write {}", path.display()))?;
                for sample in samples.iter() {
                    writer.write_sample((sample.clamp(-1.0, 1.0) * 32767.0) as i16)?;
                }
                writer.finalize()?;
            }
            Ok(json!({
                "original": first, "cleaned": second, "seconds": seconds,
                "original_db": tacet_core::level::measure(&original[..wanted]).rms_db,
                "cleaned_db": tacet_core::level::measure(&processed[..wanted]).rms_db,
            }))
        })
    }

    /// Write a meeting to a file in one of the export formats. `to` may be a folder.
    pub fn export_meeting(&self, id: &str, format: ExportFormat, to: &Path) -> Result<PathBuf> {
        let meeting = self.meeting(id)?;
        let path = if to.is_dir() { to.join(file_name(&meeting, format)) } else { to.to_path_buf() };
        std::fs::write(&path, export(&meeting, format)?).with_context(|| format!("Could not write {}", path.display()))?;
        Ok(path)
    }
}
