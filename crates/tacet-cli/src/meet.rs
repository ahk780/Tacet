//! The meeting assistant on the command line: listen to a call, bring in recordings, read,
//! search and export meetings, write notes, translate, ask questions, and speak.

use std::io::Write;
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use clap::{Args, Subcommand};
use tacet_app::{App, AppEvent, AppOptions};
use tacet_assist::export::{export, ExportFormat};
use tacet_assist::interpret::{voice_for, InterpreterEvent};
use tacet_assist::live::LiveEvent;
use tacet_assist::meetings::{friendly_time, Meeting};
use tacet_assist::transcript::clock;
use tacet_assist::translate::{language_name, LANGUAGES};
use tacet_assist::voice::SpeakOptions;

#[derive(Subcommand)]
pub enum MeetingsCommand {
    /// Show the meetings that are kept, newest first.
    List {
        /// Print as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Print a meeting: its notes and what was said.
    Show {
        id: String,
        /// markdown, html, text, email, slack, srt, vtt or json.
        #[arg(long, default_value = "markdown")]
        format: String,
    },
    /// Write a meeting to a file.
    Export {
        id: String,
        /// markdown, html, text, email, slack, srt, vtt or json.
        #[arg(long, default_value = "markdown")]
        format: String,
        /// File or folder to write to (default: the current folder).
        #[arg(long, default_value = ".")]
        out: PathBuf,
    },
    /// Find meetings in which something was said.
    Search { query: Vec<String> },
    /// Bring in a recording (WAV, MP3, M4A, FLAC, OGG, Opus, WebM…): it is transcribed and kept as a meeting.
    Import {
        file: PathBuf,
        /// The file is stereo with you on the left channel and the others on the right.
        #[arg(long)]
        me_left: bool,
        /// Do not write notes afterwards.
        #[arg(long)]
        no_notes: bool,
    },
    /// Write (or write again) the notes of a meeting.
    Notes { id: String },
    /// Translate every line of a meeting.
    Translate {
        id: String,
        /// Language code such as "es" (see `tacet languages`).
        #[arg(long)]
        to: String,
    },
    /// Ask a question about a meeting.
    Ask { id: String, question: Vec<String> },
    /// Ask a question across ALL stored meetings (100% local, with meeting/date citations).
    AskAll { question: Vec<String> },
    /// Show open action items gathered across all stored meetings.
    Todos {
        /// Include completed action items too.
        #[arg(long)]
        all: bool,
        /// Filter by owner name (case-insensitive substring).
        #[arg(long)]
        owner: Option<String>,
        /// Print as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Pin a key moment (bookmark) on a stored meeting.
    Pin {
        id: String,
        /// Timestamp in seconds from the start of the meeting.
        #[arg(long, default_value_t = 0.0)]
        at: f64,
        note: Vec<String>,
    },
    /// Show upcoming meetings from the configured local/ICS calendar.
    Calendar,
    /// List locally remembered speaker voices (or forget one by name).
    Voices {
        /// Forget a remembered person's voiceprint.
        #[arg(long)]
        forget: Option<String>,
    },
    /// Give a meeting a name.
    Rename { id: String, title: Vec<String> },
    /// Delete a meeting for good.
    Delete { id: String },
    /// Print the folder meetings are kept in.
    Path,
}

#[derive(Args)]
pub struct ListenArgs {
    /// Stop after this many seconds (default: when Enter is pressed).
    #[arg(long)]
    seconds: Option<f32>,
    /// Keep the sound of the meeting too.
    #[arg(long)]
    record: bool,
    /// Do not write notes at the end.
    #[arg(long)]
    no_notes: bool,
    /// Show what the others say in this language as well (needs a language model).
    #[arg(long)]
    translate: Option<String>,
}

#[derive(Args)]
pub struct InterpretArgs {
    /// The language the other side should hear, as a code such as "es".
    #[arg(long, default_value = "en")]
    to: String,
    /// The language you speak, when the transcription model cannot tell.
    #[arg(long)]
    from: Option<String>,
    /// Do not translate: say your own words again in the synthetic voice.
    #[arg(long)]
    same_language: bool,
    /// Which of the voices to use.
    #[arg(long)]
    voice: Option<usize>,
    /// Stop after this many seconds (default: when Enter is pressed).
    #[arg(long)]
    seconds: Option<f32>,
}

#[derive(Args)]
pub struct SpeakArgs {
    /// What to say.
    text: Vec<String>,
    /// The language of the text, as a code such as "en".
    #[arg(long, default_value = "en")]
    language: String,
    #[arg(long)]
    voice: Option<usize>,
    #[arg(long, default_value_t = 1.0)]
    speed: f32,
    /// WAV file to write.
    #[arg(long, default_value = "speech.wav")]
    out: PathBuf,
}

#[derive(Subcommand)]
pub enum WordsCommand {
    /// Add names or special words, each spelled as it should be ("Priya Raman" in quotes).
    Add {
        #[arg(required = true)]
        words: Vec<String>,
    },
    /// Remove names or special words.
    Remove {
        #[arg(required = true)]
        words: Vec<String>,
    },
    /// Show how a sentence would be written with these words known.
    Try { sentence: String },
}

/// Show or change the names and special words that transcripts should spell the user's way.
pub fn words(command: Option<WordsCommand>) -> Result<()> {
    let (app, _events) = open();
    let same = |a: &str, b: &str| a.trim().eq_ignore_ascii_case(b.trim());
    match command {
        None => {}
        Some(WordsCommand::Add { words }) => app.change_settings(|s| {
            for word in words.iter().map(|w| w.trim()).filter(|w| !w.is_empty()) {
                s.assistant.vocabulary.retain(|known| !same(known, word));
                s.assistant.vocabulary.push(word.to_string());
            }
        })?,
        Some(WordsCommand::Remove { words }) => app.change_settings(|s| s.assistant.vocabulary.retain(|known| !words.iter().any(|w| same(known, w))))?,
        Some(WordsCommand::Try { sentence }) => {
            let known = tacet_assist::vocabulary::Vocabulary::new(&app.settings().assistant.vocabulary);
            println!("{}", known.correct(&sentence));
            return Ok(());
        }
    }
    let known = app.settings().assistant.vocabulary;
    if known.is_empty() {
        println!("No names or special words yet. Add some with: tacet words add Kubernetes \"Priya Raman\"");
    }
    for word in known {
        println!("{word}");
    }
    Ok(())
}

/// The application, with its events on a channel.
fn open() -> (App, Receiver<AppEvent>) {
    let (sender, receiver) = mpsc::channel();
    let sender = std::sync::Mutex::new(sender);
    let app = App::open(AppOptions::standard(), move |event| {
        let _ = sender.lock().unwrap().send(event);
    });
    (app, receiver)
}

fn format(name: &str) -> Result<ExportFormat> {
    ExportFormat::from_name(name).ok_or_else(|| anyhow!("Unknown format \"{name}\". Use markdown, html, text, email, slack, srt, vtt or json."))
}

/// Wait for a job to end, showing how far it is. Returns its result.
fn follow(app: &App, events: &Receiver<AppEvent>, job: u64, print_text: bool) -> Result<serde_json::Value> {
    let mut shown = String::new();
    loop {
        match events.recv_timeout(Duration::from_secs(1)) {
            Ok(AppEvent::Job { job: info }) if info.job == job && !print_text => {
                let line = format!("{} {:3.0} %", info.stage, info.done * 100.0);
                if line != shown {
                    eprint!("\r{line:<40}");
                    shown = line;
                }
            }
            Ok(AppEvent::JobText { job: id, text }) if id == job && print_text => {
                print!("{text}");
                let _ = std::io::stdout().flush();
            }
            Ok(AppEvent::JobDone { job: info, error, result }) if info.job == job => {
                if !shown.is_empty() {
                    eprintln!("\r{:<40}\r", "");
                }
                if print_text {
                    println!();
                }
                return match error {
                    Some(message) => Err(anyhow!(message)),
                    None => Ok(result),
                };
            }
            Ok(AppEvent::Problem { message }) => eprintln!("{message}"),
            Ok(_) => {}
            Err(_) if app.jobs().iter().all(|j| j.job != job) => bail!("The work ended without saying how."),
            Err(_) => {}
        }
    }
}

fn print_meeting(meeting: &Meeting, format: ExportFormat) -> Result<()> {
    println!("{}", export(meeting, format)?);
    Ok(())
}

/// Wait for Enter, or for a number of seconds, handing each event to `on_event` meanwhile.
fn until_done(seconds: Option<f32>, events: &Receiver<AppEvent>, mut on_event: impl FnMut(AppEvent)) {
    let (sender, enter) = mpsc::channel();
    if seconds.is_none() {
        std::thread::spawn(move || {
            let mut line = String::new();
            let _ = std::io::stdin().read_line(&mut line);
            let _ = sender.send(());
        });
    }
    let began = Instant::now();
    loop {
        if enter.try_recv().is_ok() || seconds.is_some_and(|s| began.elapsed().as_secs_f32() >= s) {
            break;
        }
        if let Ok(event) = events.recv_timeout(Duration::from_millis(100)) {
            on_event(event);
        }
    }
}

pub fn meetings(command: MeetingsCommand) -> Result<()> {
    let (app, events) = open();
    match command {
        MeetingsCommand::List { json } => {
            let list = app.meetings();
            if json {
                println!("{}", serde_json::to_string_pretty(&list)?);
            } else if list.is_empty() {
                println!("No meetings yet. `tacet listen` starts one; `tacet meetings import <file>` brings one in.");
            } else {
                for m in list {
                    println!("{}  {:>8}  {:<22}  {}", m.id, clock(m.seconds), friendly_time(&m.started), m.title);
                }
            }
        }
        MeetingsCommand::Show { id, format: name } => print_meeting(&app.meeting(&id)?, format(&name)?)?,
        MeetingsCommand::Export { id, format: name, out } => {
            println!("{}", app.export_meeting(&id, format(&name)?, &out)?.display());
        }
        MeetingsCommand::Search { query } => {
            let hits = app.search_meetings(&query.join(" "), 20);
            if hits.is_empty() {
                println!("Nothing found.");
            }
            for hit in hits {
                println!("{}  {}  {}", hit.meeting.id, friendly_time(&hit.meeting.started), hit.meeting.title);
                for place in hit.places.iter().take(3) {
                    println!("    [{}] {}: {}", clock(place.start), place.speaker, place.excerpt);
                }
            }
        }
        MeetingsCommand::Import { file, me_left, no_notes } => {
            if !file.is_file() {
                bail!("There is no file {}.", file.display());
            }
            // For this run only: the user's own setting is put back afterwards.
            let keep = app.settings();
            if no_notes {
                app.change_settings(|s| s.assistant.notes_automatically = false).ok();
            }
            let result = follow(&app, &events, app.import_recording(&file, me_left), false);
            let writes_notes = app.settings().assistant.notes_automatically;
            app.set_settings(keep).ok();
            let id = result?["meeting"].as_str().unwrap_or_default().to_string();
            if writes_notes {
                eprintln!("Writing notes…");
                app.wait_for_jobs();
            }
            print_meeting(&app.meeting(&id)?, ExportFormat::Markdown)?;
            eprintln!("Kept as meeting {id}.");
        }
        MeetingsCommand::Notes { id } => {
            let result = follow(&app, &events, app.write_notes(&id), false)?;
            if result["simple"] == true {
                eprintln!("No language model answered ({}). These are the simple notes Tacet makes by itself.", result["reason"].as_str().unwrap_or("unknown reason"));
            }
            match app.meeting(&id)?.notes {
                Some(notes) => println!("{}", notes.to_markdown()),
                None => bail!("No notes were written."),
            }
        }
        MeetingsCommand::Translate { id, to } => {
            let result = follow(&app, &events, app.translate_meeting(&id, &to, true), false)?;
            eprintln!("{} lines translated into {}.", result["lines"], language_name(&to));
            for line in &app.meeting(&id)?.transcript.segments {
                println!("[{}] {}", clock(line.start), line.translation.as_deref().unwrap_or(&line.text));
            }
        }
        MeetingsCommand::Ask { id, question } => {
            if question.is_empty() {
                bail!("What is the question?");
            }
            follow(&app, &events, app.ask(&id, &question.join(" "), Vec::new()), true)?;
        }
        MeetingsCommand::AskAll { question } => {
            if question.is_empty() {
                bail!("What is the question?");
            }
            follow(&app, &events, app.ask_all_meetings(&question.join(" "), Vec::new()), true)?;
        }
        MeetingsCommand::Todos { all, owner, json } => {
            let filter = owner.as_deref().map(|s| s.trim().to_lowercase()).filter(|s| !s.is_empty());
            let items: Vec<_> = app
                .action_items()
                .into_iter()
                .filter(|t| all || !t.done)
                .filter(|t| {
                    filter.as_ref().is_none_or(|f| t.owner.as_deref().is_some_and(|o| o.to_lowercase().contains(f)))
                })
                .collect();
            if json {
                println!("{}", serde_json::to_string_pretty(&items)?);
            } else if items.is_empty() {
                println!("{}", if all { "No action items found." } else { "No open action items." });
            } else {
                for t in items {
                    let mark = if t.done { "[x]" } else { "[ ]" };
                    let owner = t.owner.as_deref().map(|o| format!(" — {o}")).unwrap_or_default();
                    let due = t.due.as_deref().map(|d| format!(" ({d})")).unwrap_or_default();
                    println!("{mark} {}{owner}{due}  [{}]", t.task, t.meeting_title);
                }
            }
        }
        MeetingsCommand::Pin { id, at, note } => {
            let label = note.join(" ");
            if label.trim().is_empty() {
                bail!("Provide a short note describing the pinned moment.");
            }
            app.edit_meeting(&id, |m| {
                m.add_bookmark(at, &label);
                Ok(())
            })?;
            println!("Pinned [{}] {}", clock(at), label.trim());
        }
        MeetingsCommand::Calendar => {
            let events = app.upcoming_calendar_events()?;
            if events.is_empty() {
                println!("No upcoming calendar events in the next 24 hours (configure assistant.calendar_ics in Settings).");
            } else {
                for ev in events {
                    let link = ev.meeting_url.as_deref().map(|u| format!("  {u}")).unwrap_or_default();
                    println!("{}  {}{link}", friendly_time(&ev.start), ev.title);
                }
            }
        }
        MeetingsCommand::Voices { forget } => {
            if let Some(name) = forget {
                if app.forget_known_voice(&name)? {
                    println!("Forgot \"{name}\".");
                } else {
                    println!("No remembered voice named \"{name}\".");
                }
            } else {
                let voices = app.known_voices();
                if voices.is_empty() {
                    println!("No remembered voices yet. Rename a speaker in any meeting and Tacet learns their voice locally.");
                } else {
                    for v in voices {
                        println!("{}  ({} {})", v.name, v.samples, if v.samples == 1 { "meeting" } else { "meetings" });
                    }
                }
            }
        }
        MeetingsCommand::Rename { id, title } => {
            let title = title.join(" ");
            let meeting = app.edit_meeting(&id, |m| {
                m.rename(&title);
                Ok(())
            })?;
            println!("{}", meeting.title);
        }
        MeetingsCommand::Delete { id } => {
            app.delete_meeting(&id)?;
            println!("Deleted.");
        }
        MeetingsCommand::Path => println!("{}", tacet_assist::paths::meetings_dir().display()),
    }
    app.close();
    Ok(())
}

/// Listen to a call and write down what is said, live.
pub fn listen(args: ListenArgs) -> Result<()> {
    let (app, events) = open();
    let mut settings = app.settings();
    // For this run only: nothing here is saved.
    settings.assistant.record_audio |= args.record;
    settings.assistant.notes_automatically &= !args.no_notes;
    if args.translate.is_some() {
        settings.assistant.translate_captions_to = args.translate.clone();
    }
    let keep = app.settings();
    app.set_settings(settings)?;
    let started = app.start_meeting();
    let outcome = started.and_then(|meeting| {
        eprintln!("Listening. {}", if args.seconds.is_some() { "" } else { "Press Enter to end the meeting." });
        let names = std::cell::RefCell::new(std::collections::HashMap::<String, String>::new());
        until_done(args.seconds, &events, |event| match event {
            AppEvent::Live { event: LiveEvent::Speaker { speaker }, .. } => {
                names.borrow_mut().insert(speaker.key, speaker.name);
            }
            AppEvent::Live { event: LiveEvent::Interim { text, .. }, .. } => {
                let shown: String = text.chars().rev().take(76).collect::<Vec<_>>().into_iter().rev().collect();
                eprint!("\r{shown:<78}\r");
            }
            AppEvent::Live { event: LiveEvent::Segment { segment }, .. } => {
                let names = names.borrow();
                let who = names.get(&segment.speaker).map(String::as_str).unwrap_or(&segment.speaker);
                eprint!("\r{:<78}\r", "");
                println!("[{}] {}: {}", clock(segment.start), who, segment.text);
            }
            AppEvent::Translation { text, .. } => println!("         → {text}"),
            AppEvent::Problem { message } => eprintln!("{message}"),
            _ => {}
        });
        let _ = meeting;
        app.stop_meeting()
    });
    let finished = outcome.and_then(|kept| {
        let Some(info) = kept else {
            eprintln!("Nothing was said, so nothing was kept.");
            return Ok(());
        };
        if app.settings().assistant.notes_automatically {
            eprintln!("Writing notes…");
            app.wait_for_jobs();
        }
        let meeting = app.meeting(&info.id)?;
        if let Some(notes) = &meeting.notes {
            println!("\n{}", notes.to_markdown());
        }
        eprintln!("Kept as meeting {} ({}).", meeting.id, clock(meeting.seconds));
        Ok(())
    });
    app.set_settings(keep).ok();
    app.close();
    finished
}

/// Speak for the user into the virtual microphone, in another language or another voice.
pub fn interpret(args: InterpretArgs) -> Result<()> {
    let (app, events) = open();
    let keep = app.settings();
    let mut settings = keep.clone();
    settings.interpreter.to = args.to.clone();
    settings.interpreter.from = args.from.clone();
    settings.interpreter.translate = !args.same_language;
    settings.interpreter.voice = args.voice.or(settings.interpreter.voice);
    app.set_settings(settings)?;
    let outcome = app.start_interpreter().map(|()| {
        let cable = app.engine_status().and_then(|s| s.virtual_microphone).map(|c| c.source.name);
        match cable {
            Some(name) => eprintln!("Speaking {} for you. In your call app, choose the microphone \"{name}\".", language_name(&args.to)),
            None => eprintln!("Speaking {} for you, but no virtual microphone was found, so nobody can hear it. Install a virtual audio cable first.", language_name(&args.to)),
        }
        if args.seconds.is_none() {
            eprintln!("Press Enter to stop.");
        }
        until_done(args.seconds, &events, |event| match event {
            AppEvent::Interpreted { event: InterpreterEvent::Spoken { original, spoken, took, .. } } => {
                println!("you:   {original}\nsaid:  {spoken}   ({took:.1} s)");
            }
            AppEvent::Interpreted { event: InterpreterEvent::Failed { message, .. } } => eprintln!("Could not say that: {message}"),
            AppEvent::Problem { message } => eprintln!("{message}"),
            _ => {}
        });
    });
    app.stop_interpreter();
    app.set_settings(keep).ok();
    app.close();
    outcome
}

/// Say a text in a synthetic voice and write it to a WAV file.
pub fn speak(args: SpeakArgs) -> Result<()> {
    let text = args.text.join(" ");
    if text.trim().is_empty() {
        bail!("What should be said?");
    }
    let (app, _events) = open();
    let voice = voice_for(app.speech(), &args.language, app.settings().interpreter.voice_model.as_deref())?;
    let which = voice
        .voice_for(&args.language, args.voice)
        .ok_or_else(|| anyhow!("This voice does not speak {}.", language_name(&args.language)))?;
    let began = Instant::now();
    let audio = voice.speak(&text, &SpeakOptions { voice: which, speed: args.speed, language: Some(args.language.clone()) })?;
    tacet_assist::audio::write_wav(&args.out, &audio.samples, audio.sample_rate).with_context(|| format!("writing {}", args.out.display()))?;
    let seconds = audio.samples.len() as f32 / audio.sample_rate as f32;
    println!("{} ({seconds:.1} s of speech, made in {:.1} s)", args.out.display(), began.elapsed().as_secs_f32());
    Ok(())
}

/// Show the language-model programs found on this computer and the one Tacet would use.
pub fn language_models() -> Result<()> {
    let (app, _events) = open();
    let found = app.detect_llm();
    if found.is_empty() {
        println!("No language model program is running on this computer.");
        println!("Notes, answers and translation need one. Ollama (ollama.com) or LM Studio work as they come;");
        println!("without one Tacet still writes simple notes by itself.");
    }
    for program in &found {
        println!("{} at {}", program.name, program.url);
        for model in &program.models {
            println!("    {model}");
        }
    }
    let settings = app.settings().assistant.llm;
    match app.llm().model() {
        Ok(model) => println!("Tacet uses: {model} at {}", settings.url),
        Err(e) => println!("Tacet is set to {} and cannot use it: {e:#}", settings.url),
    }
    Ok(())
}

pub fn languages() {
    for language in LANGUAGES {
        println!("{:<6} {}", language.code, language.name);
    }
}
