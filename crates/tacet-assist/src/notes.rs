//! Meeting notes: a summary, the main points, decisions, action items, open questions and
//! the topics covered, written from the transcript by a language model.
//!
//! When there is no language model, [`basic_notes`] picks out the sentences that best cover
//! what was said and those that sound like commitments. It is a fallback and labelled as one.

use std::collections::HashMap;
use std::sync::atomic::AtomicBool;

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::llm::{estimate_tokens, Llm, Message, Reply, Want};
use crate::meetings::{friendly_time, Bookmark, Meeting};
use crate::transcript::{clock, Paragraph, Transcript};

/// Something someone is to do.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ActionItem {
    pub task: String,
    /// Who is to do it, when that was said.
    pub owner: Option<String>,
    /// By when, in the words used in the meeting.
    pub due: Option<String>,
    pub done: bool,
}

/// A subject the meeting turned to.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Topic {
    pub title: String,
    /// Where in the meeting it begins, in seconds.
    pub start: f64,
    pub summary: String,
}

/// The notes of a meeting.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Notes {
    /// A title suggested for the meeting.
    pub title: Option<String>,
    pub summary: String,
    pub key_points: Vec<String>,
    pub decisions: Vec<String>,
    pub action_items: Vec<ActionItem>,
    /// Questions that were left open.
    pub questions: Vec<String>,
    pub topics: Vec<Topic>,
    /// What wrote them: the model's name, or [`BUILT_IN`].
    pub made_with: String,
    /// When, as local time.
    pub made_at: String,
}

/// `Notes::made_with` for notes made without a language model.
pub const BUILT_IN: &str = "built-in";

impl Notes {
    pub fn is_empty(&self) -> bool {
        self.summary.trim().is_empty()
            && self.key_points.is_empty()
            && self.decisions.is_empty()
            && self.action_items.is_empty()
            && self.questions.is_empty()
            && self.topics.is_empty()
    }

    /// The notes as Markdown, without a title line.
    pub fn to_markdown(&self) -> String {
        let mut out = String::new();
        let mut section = |title: &str, body: String| {
            if !body.trim().is_empty() {
                if !out.is_empty() {
                    out.push('\n');
                }
                out.push_str(&format!("## {title}\n\n{}\n", body.trim_end()));
            }
        };
        let list = |items: &[String]| items.iter().map(|i| format!("- {i}\n")).collect::<String>();
        section("Summary", self.summary.clone());
        section("Key points", list(&self.key_points));
        section("Decisions", list(&self.decisions));
        section(
            "Action items",
            self.action_items
                .iter()
                .map(|a| {
                    let mut line = format!("- [{}] {}", if a.done { "x" } else { " " }, a.task);
                    match (&a.owner, &a.due) {
                        (Some(owner), Some(due)) => line.push_str(&format!(" — **{owner}**, {due}")),
                        (Some(owner), None) => line.push_str(&format!(" — **{owner}**")),
                        (None, Some(due)) => line.push_str(&format!(" — {due}")),
                        (None, None) => {}
                    }
                    line.push('\n');
                    line
                })
                .collect(),
        );
        section("Open questions", list(&self.questions));
        section(
            "Topics",
            self.topics
                .iter()
                .map(|t| {
                    if t.summary.is_empty() {
                        format!("- **[{}] {}**\n", clock(t.start), t.title)
                    } else {
                        format!("- **[{}] {}** — {}\n", clock(t.start), t.title, t.summary)
                    }
                })
                .collect(),
        );
        out
    }
}

/// What kind of meeting it was, which decides what the notes pay attention to.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NoteStyle {
    #[default]
    General,
    StandUp,
    OneOnOne,
    Sales,
    Interview,
    Lecture,
}

impl NoteStyle {
    pub const ALL: [NoteStyle; 6] = [
        NoteStyle::General,
        NoteStyle::StandUp,
        NoteStyle::OneOnOne,
        NoteStyle::Sales,
        NoteStyle::Interview,
        NoteStyle::Lecture,
    ];

    pub fn name(self) -> &'static str {
        match self {
            NoteStyle::General => "General meeting",
            NoteStyle::StandUp => "Stand-up",
            NoteStyle::OneOnOne => "One-to-one",
            NoteStyle::Sales => "Sales or customer call",
            NoteStyle::Interview => "Interview",
            NoteStyle::Lecture => "Lecture or talk",
        }
    }

    fn guidance(self) -> &'static str {
        match self {
            NoteStyle::General => "",
            NoteStyle::StandUp => {
                "This is a team stand-up. In the key points, say for each person what they did, what they will do next and what is in their way."
            }
            NoteStyle::OneOnOne => {
                "This is a one-to-one conversation. Pay attention to feedback given, concerns raised, goals and what each of the two agreed to do."
            }
            NoteStyle::Sales => {
                "This is a call with a customer or prospect. Pay attention to their needs and problems, objections, budget, who decides, the timeline and the agreed next steps."
            }
            NoteStyle::Interview => {
                "This is an interview. Pay attention to the questions asked and the substance of each answer, and to the next steps agreed."
            }
            NoteStyle::Lecture => {
                "This is a lecture or talk. Pay attention to the concepts explained, definitions, examples and anything the audience was asked to do."
            }
        }
    }
}

/// How notes are to be written.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct NoteOptions {
    pub style: NoteStyle,
    /// Further wishes, in the user's own words.
    pub instructions: String,
    /// The language to write in, as its English name ("German"); the transcript's own when
    /// absent.
    pub language: Option<String>,
    /// Key moments pinned by the user during or after the meeting.
    pub bookmarks: Vec<Bookmark>,
}

fn notes_shape() -> Value {
    let strings = json!({ "type": "array", "items": { "type": "string" } });
    json!({
        "type": "object",
        "properties": {
            "title": { "type": "string" },
            "summary": { "type": "string" },
            "key_points": strings,
            "decisions": strings,
            "action_items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "task": { "type": "string" },
                        "owner": { "type": ["string", "null"] },
                        "due": { "type": ["string", "null"] }
                    },
                    "required": ["task", "owner", "due"]
                }
            },
            "questions": strings,
            "topics": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "title": { "type": "string" },
                        "start": { "type": "string" },
                        "summary": { "type": "string" }
                    },
                    "required": ["title", "start", "summary"]
                }
            }
        },
        "required": ["title", "summary", "key_points", "decisions", "action_items", "questions", "topics"]
    })
}

fn instructions(options: &NoteOptions, part: Option<(usize, usize)>) -> String {
    let language = match options.language.as_deref().map(str::trim).filter(|l| !l.is_empty()) {
        Some(language) => format!("Write in {language}."),
        None => "Write in the language the meeting was held in.".to_string(),
    };
    let mut text = format!(
        "You write the notes of a meeting from its transcript.\n\
         \n\
         Rules:\n\
         - Use only what is said in the transcript. Never add facts, names, dates or numbers that are not in it.\n\
         - If nothing was decided, or nothing is to be done, or nothing was left open, leave that list empty. Do not fill lists for the sake of it.\n\
         - Be specific and brief: who, what, by when. Refer to people by the names the transcript uses.\n\
         - The transcript was made by a machine and may contain misheard words; go by the sense.\n\
         - {language}\n\
         \n\
         Answer with one JSON object and nothing else, with these fields:\n\
         - \"title\": a title for the meeting, at most eight words.\n\
         - \"summary\": two to four sentences on what the meeting was about and what came of it.\n\
         - \"key_points\": the main points made, each a full sentence.\n\
         - \"decisions\": what was decided.\n\
         - \"action_items\": what is to be done, each with \"task\", \"owner\" (the person's name, or null if nobody was named) and \"due\" (as it was said, such as \"Friday\", or null).\n\
         - \"questions\": questions that were raised and not answered.\n\
         - \"topics\": the subjects in the order they came up, each with \"title\", \"start\" (the time it begins, as shown in the transcript) and a one-sentence \"summary\".\n"
    );
    let guidance = options.style.guidance();
    if !guidance.is_empty() {
        text.push('\n');
        text.push_str(guidance);
        text.push('\n');
    }
    let wishes = options.instructions.trim();
    if !wishes.is_empty() {
        text.push_str("\nThe reader also asks: ");
        text.push_str(wishes);
        text.push('\n');
    }
    if !options.bookmarks.is_empty() {
        text.push_str("\nThe user pinned these key moments during the meeting — ensure each is reflected in the summary, key points, decisions or action items as appropriate:\n");
        for b in options.bookmarks.iter().take(20) {
            let note = b.note.trim();
            if note.is_empty() {
                text.push_str(&format!("- [{}]\n", clock(b.start)));
            } else {
                text.push_str(&format!("- [{}] {note}\n", clock(b.start)));
            }
        }
    }
    if let Some((number, of)) = part {
        text.push_str(&format!(
            "\nThe meeting is long, so you are given it in parts. This is part {number} of {of}: write the notes of this part only.\n"
        ));
    }
    text
}

/// The transcript the way the model reads it: `[m:ss] Name: text`, one paragraph per line.
fn lines(paragraphs: &[Paragraph]) -> Vec<String> {
    paragraphs.iter().map(|p| format!("[{}] {}: {}", clock(p.start), p.name, p.text)).collect()
}

/// Group lines so that each group fits in `budget` tokens.
fn parts(lines: &[String], budget: usize) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    let mut used = 0usize;
    for line in lines {
        let cost = estimate_tokens(line) + 1;
        if used + cost > budget && !current.is_empty() {
            out.push(std::mem::take(&mut current));
            used = 0;
        }
        // A single line too long for the budget is still sent whole, alone.
        current.push_str(line);
        current.push('\n');
        used += cost;
    }
    if !current.is_empty() {
        out.push(current);
    }
    out
}

/// Tokens kept free for the instructions and for the answer.
const OVERHEAD: usize = 700;
const ANSWER: u32 = 1500;

/// Write the notes of a meeting with a language model.
///
/// `progress` is told (steps done, steps in all): a long meeting is read in several parts.
pub fn write_notes(
    llm: &Llm,
    transcript: &Transcript,
    options: &NoteOptions,
    progress: &mut dyn FnMut(usize, usize),
    cancel: &AtomicBool,
) -> Result<Notes> {
    let paragraphs = transcript.paragraphs(2.0);
    if paragraphs.is_empty() {
        bail!("There is nothing in the transcript to write notes from.");
    }
    let lines = lines(&paragraphs);
    let context = llm.settings().context.max(2048) as usize;
    let budget = context.saturating_sub(OVERHEAD + ANSWER as usize).max(600);
    let pieces = parts(&lines, budget);
    let want = Want { json: Some(notes_shape()), max_tokens: Some(ANSWER) };
    let duration = transcript.duration();
    let names: Vec<String> = transcript.speakers.iter().map(|s| s.name.clone()).collect();
    let said = lines.join("\n").to_lowercase();

    let steps = if pieces.len() == 1 { 1 } else { pieces.len() + 1 };
    progress(0, steps);
    let mut written: Vec<Notes> = Vec::new();
    let mut model = String::new();
    for (i, piece) in pieces.iter().enumerate() {
        let part = (pieces.len() > 1).then_some((i + 1, pieces.len()));
        let messages = [
            Message::system(instructions(options, part)),
            Message::user(format!(
                "The transcript (times are minutes:seconds from the start of the meeting):\n\n{piece}"
            )),
        ];
        let (value, reply) = llm.chat_json(&messages, &want, cancel)?;
        model = reply.model;
        written.push(read_notes(&value, duration, &names, &said));
        progress(i + 1, steps);
    }

    let mut notes = if written.len() == 1 {
        written.remove(0)
    } else {
        // Put the parts together. If the model cannot, the parts are simply joined.
        let together = written.iter().map(|n| serde_json::to_string(&for_merging(n)).unwrap_or_default()).collect::<Vec<_>>();
        let messages = [
            Message::system(format!(
                "{}\nYou are given the notes of the consecutive parts of one long meeting, each as a JSON object with the fields above. \
                 Combine them into the notes of the whole meeting: one title, one summary of two to five sentences, and the lists merged in order, \
                 without repeating the same point twice. Keep every decision and every action item.",
                instructions(options, None)
            )),
            Message::user(together.join("\n\n")),
        ];
        let merged = llm
            .chat_json(&messages, &want, cancel)
            .map(|(value, _)| read_notes(&value, duration, &names, &said))
            .ok()
            .filter(|n| !n.summary.trim().is_empty());
        if cancel.load(std::sync::atomic::Ordering::Relaxed) {
            bail!("Cancelled.");
        }
        progress(steps, steps);
        match merged {
            Some(mut merged) => {
                // Lists are safer taken from the parts when the merge dropped things.
                let parts_actions: usize = written.iter().map(|n| n.action_items.len()).sum();
                if merged.action_items.len() * 2 < parts_actions {
                    merged.action_items = written.iter().flat_map(|n| n.action_items.clone()).collect();
                }
                if merged.topics.is_empty() {
                    merged.topics = written.iter().flat_map(|n| n.topics.clone()).collect();
                }
                merged
            }
            None => join(written),
        }
    };
    notes.made_with = model;
    notes.made_at = crate::meetings::now();
    if notes.is_empty() {
        bail!("The language model wrote nothing usable.");
    }
    Ok(notes)
}

fn for_merging(notes: &Notes) -> Value {
    json!({
        "title": notes.title,
        "summary": notes.summary,
        "key_points": notes.key_points,
        "decisions": notes.decisions,
        "action_items": notes.action_items.iter().map(|a| json!({ "task": a.task, "owner": a.owner, "due": a.due })).collect::<Vec<_>>(),
        "questions": notes.questions,
        "topics": notes.topics.iter().map(|t| json!({ "title": t.title, "start": clock(t.start), "summary": t.summary })).collect::<Vec<_>>(),
    })
}

/// Notes of parts, simply put one after the other.
fn join(parts: Vec<Notes>) -> Notes {
    let mut all = Notes::default();
    for part in parts {
        if all.title.is_none() {
            all.title = part.title;
        }
        if !part.summary.trim().is_empty() {
            if !all.summary.is_empty() {
                all.summary.push(' ');
            }
            all.summary.push_str(part.summary.trim());
        }
        all.key_points.extend(part.key_points);
        all.decisions.extend(part.decisions);
        all.action_items.extend(part.action_items);
        all.questions.extend(part.questions);
        all.topics.extend(part.topics);
    }
    all
}

/// Read notes from a model's answer, forgiving what can be forgiven.
///
/// `said` is the whole transcript in lower case: an owner the model names who appears nowhere
/// in the meeting is an invention and is dropped.
fn read_notes(value: &Value, duration: f64, names: &[String], said: &str) -> Notes {
    let text = |v: Option<&Value>| -> String {
        match v {
            Some(Value::String(s)) => clean(s),
            Some(Value::Array(items)) => items.iter().filter_map(|i| i.as_str()).map(clean).collect::<Vec<_>>().join(" "),
            _ => String::new(),
        }
    };
    let list = |v: Option<&Value>| -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        let mut add = |s: String| {
            if !s.is_empty() && !out.iter().any(|o| o.eq_ignore_ascii_case(&s)) {
                out.push(s);
            }
        };
        match v {
            Some(Value::Array(items)) => {
                for item in items {
                    match item {
                        Value::String(s) => add(clean(s)),
                        // Some models wrap each point in an object.
                        Value::Object(map) => {
                            if let Some(s) = map.values().find_map(|v| v.as_str()) {
                                add(clean(s))
                            }
                        }
                        _ => {}
                    }
                }
            }
            Some(Value::String(s)) => {
                for line in s.lines() {
                    add(clean(line.trim_start_matches(['-', '*', '•', ' '])))
                }
            }
            _ => {}
        }
        out
    };
    let optional = |v: Option<&Value>| -> Option<String> {
        let s = clean(v?.as_str()?);
        let low = s.to_lowercase();
        let nothing = ["", "null", "none", "n/a", "na", "-", "unknown", "unassigned", "not specified", "tbd", "not mentioned"];
        (!nothing.contains(&low.as_str())).then_some(s)
    };

    let mut notes = Notes {
        title: optional(value.get("title")).map(|t| t.trim_matches(['"', '.']).to_string()).filter(|t| !t.is_empty()),
        summary: text(value.get("summary")),
        key_points: list(value.get("key_points")),
        decisions: list(value.get("decisions")),
        questions: list(value.get("questions")),
        ..Default::default()
    };
    if let Some(Value::Array(items)) = value.get("action_items") {
        for item in items {
            let action = match item {
                Value::String(s) => ActionItem { task: clean(s), ..Default::default() },
                Value::Object(_) => {
                    let mut owner = optional(item.get("owner").or_else(|| item.get("assignee")));
                    if let Some(name) = &owner {
                        let low = name.to_lowercase();
                        let known = names.iter().any(|n| n.eq_ignore_ascii_case(name))
                            || low.split_whitespace().all(|w| said.contains(w));
                        if !known {
                            owner = None;
                        }
                    }
                    ActionItem {
                        task: text(item.get("task").or_else(|| item.get("description"))),
                        owner,
                        due: optional(item.get("due").or_else(|| item.get("deadline"))),
                        done: false,
                    }
                }
                _ => continue,
            };
            if !action.task.is_empty() && !notes.action_items.iter().any(|a| a.task.eq_ignore_ascii_case(&action.task)) {
                notes.action_items.push(action);
            }
        }
    }
    if let Some(Value::Array(items)) = value.get("topics") {
        for item in items {
            let title = match item {
                Value::String(s) => clean(s),
                _ => text(item.get("title")),
            };
            if title.is_empty() {
                continue;
            }
            let start = match item.get("start") {
                Some(Value::String(s)) => parse_clock(s).unwrap_or(0.0),
                Some(Value::Number(n)) => n.as_f64().unwrap_or(0.0),
                _ => 0.0,
            };
            notes.topics.push(Topic { title, start: start.clamp(0.0, duration.max(0.0)), summary: text(item.get("summary")) });
        }
        notes.topics.sort_by(|a, b| a.start.total_cmp(&b.start));
    }
    notes
}

fn clean(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Read `m:ss`, `h:mm:ss` or `[m:ss]` as seconds.
pub fn parse_clock(text: &str) -> Option<f64> {
    let text = text.trim().trim_matches(['[', ']', '(', ')']);
    let mut seconds = 0.0;
    let mut fields = 0;
    for field in text.split(':') {
        let value: f64 = field.trim().parse().ok()?;
        if value < 0.0 {
            return None;
        }
        seconds = seconds * 60.0 + value;
        fields += 1;
    }
    (1..=3).contains(&fields).then_some(seconds)
}

/// Ask a question about a meeting. `history` holds the earlier questions and answers.
pub fn ask(
    llm: &Llm,
    transcript: &Transcript,
    notes: Option<&Notes>,
    history: &[Message],
    question: &str,
    on_text: &mut dyn FnMut(&str),
    cancel: &AtomicBool,
) -> Result<Reply> {
    let paragraphs = transcript.paragraphs(2.0);
    if paragraphs.is_empty() {
        bail!("There is no transcript to ask about.");
    }
    let lines = lines(&paragraphs);
    let context = llm.settings().context.max(2048) as usize;
    let spoken_for: usize = history.iter().map(|m| estimate_tokens(&m.content) + 8).sum::<usize>() + estimate_tokens(question);
    let budget = context.saturating_sub(OVERHEAD + 800 + spoken_for).max(500);
    let whole: usize = lines.iter().map(|l| estimate_tokens(l) + 1).sum();

    let (shown, partial) = if whole <= budget {
        (lines.join("\n"), false)
    } else {
        (most_relevant(&lines, question, history, budget), true)
    };
    let mut system = String::from(
        "You answer questions about a meeting, using only its transcript below. \
         If the transcript does not hold the answer, say so plainly instead of guessing. \
         Be brief. When it helps, say when something was said, like [12:34]. \
         Answer in the language of the question.\n",
    );
    if partial {
        system.push_str("The meeting is long: only the parts of the transcript that seem to bear on the question are shown, with […] where something was left out.\n");
    }
    if let Some(notes) = notes {
        if !notes.summary.is_empty() {
            system.push_str(&format!("\nSummary of the meeting: {}\n", notes.summary));
        }
        if !notes.decisions.is_empty() {
            system.push_str("\nKey decisions:\n");
            for d in notes.decisions.iter().take(10) {
                system.push_str(&format!("- {d}\n"));
            }
        }
        if !notes.action_items.is_empty() {
            system.push_str("\nAction items:\n");
            for a in notes.action_items.iter().take(15) {
                system.push_str(&format!(
                    "- {}{}{}\n",
                    a.task,
                    a.owner.as_deref().map_or(String::new(), |o| format!(" (owner: {o})")),
                    a.due.as_deref().map_or(String::new(), |d| format!(" [due: {d}]")),
                ));
            }
        }
    }
    system.push_str("\nTranscript (times are minutes:seconds from the start):\n\n");
    system.push_str(&shown);

    let mut messages = vec![Message::system(system)];
    messages.extend(history.iter().cloned());
    messages.push(Message::user(question.trim()));
    llm.chat(&messages, &Want { json: None, max_tokens: Some(800) }, on_text, cancel)
}

/// Select the most relevant transcript lines using BM25/IDF-weighted scoring over the
/// current question plus recent conversation turns (so follow-ups like "When is that due?"
/// keep context), keeping neighbour lines and meeting start/end anchors in chronological order.
fn most_relevant(lines: &[String], question: &str, history: &[Message], budget: usize) -> String {
    let mut query_weights: HashMap<String, f64> = HashMap::new();
    for w in content_words(question) {
        *query_weights.entry(w).or_insert(0.0) += 2.0;
    }
    // Include content words from the most recent conversation turns at lower weight so
    // pronoun follow-ups ("Who owns it?", "By when?") retrieve the right transcript lines.
    for msg in history.iter().rev().take(3) {
        for w in content_words(&msg.content) {
            *query_weights.entry(w).or_insert(0.0) += 0.65;
        }
    }

    let line_words: Vec<Vec<String>> = lines.iter().map(|l| content_words(l)).collect();
    let n_docs = lines.len().max(1) as f64;
    let avg_len = (line_words.iter().map(|w| w.len()).sum::<usize>() as f64 / n_docs).max(1.0);

    // Document frequency across transcript lines for IDF weighting.
    let mut df: HashMap<&str, usize> = HashMap::new();
    for words in &line_words {
        let mut seen = std::collections::HashSet::new();
        for w in words {
            if query_weights.contains_key(w.as_str()) && seen.insert(w.as_str()) {
                *df.entry(w.as_str()).or_insert(0) += 1;
            }
        }
    }

    // BM25 scoring (k1 = 1.2, b = 0.75) + exact substring boost for multi-word phrases.
    let q_low = question.trim().to_lowercase();
    let mut scored: Vec<(f64, usize)> = line_words
        .iter()
        .enumerate()
        .map(|(i, words)| {
            let mut tf: HashMap<&str, usize> = HashMap::new();
            for w in words {
                if query_weights.contains_key(w.as_str()) {
                    *tf.entry(w.as_str()).or_insert(0) += 1;
                }
            }
            let dl = words.len() as f64;
            let k1 = 1.2;
            let b = 0.75;
            let mut score = 0.0;
            for (term, &qw) in &query_weights {
                if let Some(&f) = tf.get(term.as_str()) {
                    let n_q = *df.get(term.as_str()).unwrap_or(&1) as f64;
                    let idf = ((n_docs - n_q + 0.5) / (n_q + 0.5) + 1.0).ln();
                    let f = f as f64;
                    score += qw * idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / avg_len));
                }
            }
            if q_low.len() >= 8 && lines[i].to_lowercase().contains(&q_low) {
                score += 5.0;
            }
            (score, i)
        })
        .collect();
    // Best first; among equals, earlier first.
    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    let mut keep = vec![false; lines.len()];
    let mut used = 0usize;
    'outer: for (score, i) in scored {
        if score <= 0.0 && used > 0 {
            break;
        }
        // The line with the one before and the one after, for context.
        for j in i.saturating_sub(1)..=(i + 1).min(lines.len() - 1) {
            if !keep[j] {
                let cost = estimate_tokens(&lines[j]) + 1;
                if used + cost > budget {
                    break 'outer;
                }
                keep[j] = true;
                used += cost;
            }
        }
    }
    // Always try to anchor the opening and closing lines if budget remains.
    let anchors = [0, 1, lines.len().saturating_sub(2), lines.len().saturating_sub(1)];
    for &idx in &anchors {
        if idx < lines.len() && !keep[idx] {
            let cost = estimate_tokens(&lines[idx]) + 1;
            if used + cost <= budget {
                keep[idx] = true;
                used += cost;
            }
        }
    }
    let mut out = String::new();
    let mut skipped = false;
    for (i, line) in lines.iter().enumerate() {
        if keep[i] {
            if skipped {
                out.push_str("[…]\n");
                skipped = false;
            }
            out.push_str(line);
            out.push('\n');
        } else {
            skipped = true;
        }
    }
    out
}

// ---------------------------------------------------------------------------------------------
// Without a language model

const STOP_WORDS: &[&str] = &[
    "the", "and", "that", "this", "with", "for", "you", "have", "are", "was", "were", "not", "but", "they", "what",
    "your", "from", "will", "would", "there", "their", "them", "then", "than", "about", "which", "when", "been",
    "has", "had", "can", "could", "should", "our", "out", "who", "how", "all", "any", "also", "just", "like", "into",
    "over", "some", "more", "very", "here", "its", "it's", "i'm", "we're", "that's", "don't", "does", "did", "one",
    "get", "got", "going", "really", "think", "know", "yeah", "yes", "okay", "well", "right", "want", "need", "let",
    "let's", "now", "these", "those", "because", "her", "him", "his", "she", "too", "thing", "things", "kind",
    "sort", "mean", "say", "said", "see", "look", "make", "much", "many", "good", "great", "sure", "thanks",
    "thank", "being", "only", "other", "where", "why", "may", "might", "still", "even", "back", "way", "time",
    // The commonest little words of a few other languages, so that the fallback is not blind
    // outside English.
    "der", "die", "das", "und", "ist", "nicht", "ich", "wir", "sie", "mit", "auf", "für", "ein", "eine", "dass",
    "que", "los", "las", "una", "por", "con", "para", "como", "pero", "más", "est", "les", "des", "une", "pas",
    "pour", "dans", "sur", "avec", "nous", "vous", "che", "non", "per", "sono", "het", "een", "van", "niet",
];

fn content_words(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| !(c.is_alphanumeric() || c == '\''))
        .filter(|w| w.chars().count() >= 3 && !STOP_WORDS.contains(w))
        .map(|w| w.to_string())
        .collect()
}

struct Sentence {
    speaker: String,
    text: String,
    /// The last sentence of its paragraph.
    last: bool,
    paragraph: usize,
}

fn sentences(paragraphs: &[Paragraph]) -> Vec<Sentence> {
    let mut out = Vec::new();
    for (index, paragraph) in paragraphs.iter().enumerate() {
        let mut current = String::new();
        let chars: Vec<char> = paragraph.text.chars().collect();
        let first = out.len();
        for (i, &c) in chars.iter().enumerate() {
            current.push(c);
            let ends = matches!(c, '.' | '!' | '?' | '。' | '？' | '！')
                && chars.get(i + 1).map(|n| n.is_whitespace()).unwrap_or(true)
                // "3.5" and "e.g." are not ends of sentences.
                && !(c == '.' && current.trim_end_matches('.').split_whitespace().last().map(|w| w.chars().count() <= 1).unwrap_or(false));
            if ends {
                let text = current.trim().to_string();
                if !text.is_empty() {
                    out.push(Sentence { speaker: paragraph.name.clone(), text, last: false, paragraph: index });
                }
                current.clear();
            }
        }
        let rest = current.trim().to_string();
        if !rest.is_empty() {
            out.push(Sentence { speaker: paragraph.name.clone(), text: rest, last: false, paragraph: index });
        }
        if out.len() > first {
            out.last_mut().unwrap().last = true;
        }
    }
    out
}

const WHEN: &[&str] = &[
    "by the end of the day",
    "by the end of the week",
    "by the end of the month",
    "by end of day",
    "by end of week",
    "by tomorrow",
    "by monday",
    "by tuesday",
    "by wednesday",
    "by thursday",
    "by friday",
    "by saturday",
    "by sunday",
    "next monday",
    "next tuesday",
    "next wednesday",
    "next thursday",
    "next friday",
    "on monday",
    "on tuesday",
    "on wednesday",
    "on thursday",
    "on friday",
    "next week",
    "next month",
    "this week",
    "this afternoon",
    "this evening",
    "tomorrow",
    "tonight",
    "today",
];

/// Notes made without a language model: the sentences that best cover what was said, and
/// those that sound like commitments, decisions and unanswered questions. English works
/// best; the commitment phrases are English only.
pub fn basic_notes(transcript: &Transcript) -> Notes {
    basic_notes_with_style(transcript, NoteStyle::General)
}

/// Template- and bookmark-aware offline notes made without a language model.
pub fn basic_notes_with_options(transcript: &Transcript, options: &NoteOptions) -> Notes {
    let mut notes = basic_notes_with_style(transcript, options.style);
    for b in &options.bookmarks {
        let label = b.note.trim();
        if label.is_empty() {
            continue;
        }
        let formatted = format!("[{}] Pinned: {label}", clock(b.start));
        let already = notes
            .key_points
            .iter()
            .any(|kp| kp.to_lowercase().contains(&label.to_lowercase()));
        if !already {
            notes.key_points.push(formatted);
        }
    }
    notes
}

/// Template-aware offline notes made without a language model.
pub fn basic_notes_with_style(transcript: &Transcript, style: NoteStyle) -> Notes {
    let paragraphs = transcript.paragraphs(2.0);
    let sentences = sentences(&paragraphs);
    let mut notes = Notes { made_with: BUILT_IN.to_string(), made_at: crate::meetings::now(), ..Default::default() };
    if sentences.is_empty() {
        return notes;
    }

    // Key sentences: those whose words are the words of the meeting, lightly boosted by cues
    // relevant to the chosen meeting template. Each choice reduces its words' remaining weight
    // so subsequent key points cover fresh ground.
    let style_cues: &[&str] = match style {
        NoteStyle::General => &[],
        NoteStyle::StandUp => &["yesterday", "today", "blocked", "blocker", "shipping", "ship", "deploy", "review", "sprint", "fix"],
        NoteStyle::OneOnOne => &["feedback", "goal", "goals", "career", "growth", "support", "priority", "workload", "manager"],
        NoteStyle::Sales => &["price", "pricing", "budget", "timeline", "contract", "proposal", "customer", "pilot", "demo", "discount"],
        NoteStyle::Interview => &["experience", "project", "role", "team", "architecture", "challenge", "strength", "background"],
        NoteStyle::Lecture => &["concept", "example", "definition", "means", "important", "formula", "summary", "principle"],
    };

    let words: Vec<Vec<String>> = sentences.iter().map(|s| content_words(&s.text)).collect();
    let mut weight: HashMap<&str, f64> = HashMap::new();
    let total: usize = words.iter().map(|w| w.len()).sum();
    for word in words.iter().flatten() {
        *weight.entry(word.as_str()).or_insert(0.0) += 1.0 / total.max(1) as f64;
    }
    // Suggest a concise meeting title from the top 3 distinctive content words.
    let mut top_terms: Vec<(&str, f64)> = weight.iter().map(|(&w, &sc)| (w, sc)).collect();
    top_terms.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(b.0)));
    let title_parts: Vec<String> = top_terms
        .into_iter()
        .take(3)
        .map(|(w, _)| {
            let mut c = w.chars();
            match c.next() {
                Some(f) => f.to_uppercase().collect::<String>() + c.as_str(),
                None => String::new(),
            }
        })
        .collect();
    if !title_parts.is_empty() && sentences.len() >= 2 {
        let prefix = match style {
            NoteStyle::StandUp => "Stand-up: ",
            NoteStyle::OneOnOne => "1:1: ",
            NoteStyle::Sales => "Sales: ",
            NoteStyle::Interview => "Interview: ",
            NoteStyle::Lecture => "Lecture: ",
            NoteStyle::General => "",
        };
        notes.title = Some(format!("{prefix}{}", title_parts.join(" ")));
    }

    let wanted = (sentences.len() / 10).clamp(3, 7).min(sentences.len());
    let mut chosen: Vec<usize> = Vec::new();
    while chosen.len() < wanted {
        let best = (0..sentences.len())
            .filter(|i| !chosen.contains(i))
            .filter(|&i| (5..=45).contains(&words[i].len()) || sentences.len() <= wanted)
            .map(|i| {
                let base = words[i].iter().map(|w| weight[w.as_str()]).sum::<f64>() / (words[i].len() as f64 + 2.0);
                let style_hit = if !style_cues.is_empty() && words[i].iter().any(|w| style_cues.contains(&w.as_str())) {
                    1.25
                } else {
                    1.0
                };
                (i, base * style_hit)
            })
            .max_by(|a, b| a.1.total_cmp(&b.1));
        let Some((index, score)) = best else { break };
        if score <= 0.0 && !chosen.is_empty() {
            break;
        }
        for word in &words[index] {
            if let Some(w) = weight.get_mut(word.as_str()) {
                *w *= *w;
            }
        }
        chosen.push(index);
    }
    chosen.sort_unstable();
    notes.key_points = chosen.iter().map(|&i| format!("{}: {}", sentences[i].speaker, sentences[i].text)).collect();
    notes.summary = chosen.iter().take(2).map(|&i| sentences[i].text.clone()).collect::<Vec<_>>().join(" ");

    let names: Vec<String> = transcript.speakers.iter().map(|s| s.name.to_lowercase()).collect();
    for (i, sentence) in sentences.iter().enumerate() {
        let low = format!(" {} ", sentence.text.to_lowercase().replace('’', "'"));
        let count = sentence.text.split_whitespace().count();
        let question = sentence.text.trim_end().ends_with('?');
        if !(3..=45).contains(&count) {
            continue;
        }
        let has = |cues: &[&str]| cues.iter().any(|c| low.contains(c));

        if has(&[
            " we decided", " we agreed", " we've decided", " we have decided", " it's decided", " the decision is",
            " let's go with", " we'll go with", " we will go with", " we're going with", " we are going with",
            " final decision", " agreed to ", " confirmed that ", " signed off ", " settled on ", " locked in ",
        ]) && !question
        {
            if !notes.decisions.iter().any(|d| d.eq_ignore_ascii_case(&sentence.text)) {
                notes.decisions.push(sentence.text.clone());
            }
        }

        let mine = has(&[" i will ", " i'll ", " i am going to ", " i'm going to ", " let me ", " i can send", " i can do", " i can take", " i can have "]);
        let ours = has(&[" we will ", " we'll ", " we need to ", " we have to ", " we must ", " action item", " follow up ", " make sure "]);
        let asked = has(&[" can you ", " could you ", " would you ", " will you ", " please "]);
        let named_owner = names.iter().enumerate().find_map(|(idx, n)| {
            if n.len() >= 2
                && (low.contains(&format!(" {n} will "))
                    || low.contains(&format!(" {n} is going to "))
                    || low.contains(&format!(" {n} can "))
                    || low.contains(&format!(" {n}'ll ")))
            {
                Some(transcript.speakers[idx].name.clone())
            } else {
                None
            }
        });
        if ((mine || ours || named_owner.is_some()) && !question) || asked {
            let due = WHEN.iter().find(|w| low.contains(*w)).map(|w| w.to_string());
            let owner = if let Some(who) = named_owner {
                Some(who)
            } else if mine {
                Some(sentence.speaker.clone())
            } else if asked {
                // "Anna, could you…": the one who is asked.
                let first = sentence.text.split([',', ' ']).next().unwrap_or("").to_lowercase();
                names.iter().position(|n| !first.is_empty() && *n == first).map(|p| transcript.speakers[p].name.clone())
            } else {
                None
            };
            if notes.action_items.len() < 15 && !notes.action_items.iter().any(|a| a.task.eq_ignore_ascii_case(&sentence.text)) {
                notes.action_items.push(ActionItem { task: sentence.text.clone(), owner, due, done: false });
            }
        }

        // A question nobody took up: the same person carries on, or the meeting ends.
        if question && sentence.last && count >= 4 {
            let answered = sentences.get(i + 1).map(|next| next.paragraph != sentence.paragraph && next.speaker != sentence.speaker).unwrap_or(false);
            if !answered && notes.questions.len() < 10 && !notes.questions.iter().any(|q| q.eq_ignore_ascii_case(&sentence.text)) {
                notes.questions.push(sentence.text.clone());
            }
        }
    }

    // Automatic timeline topics for longer offline meetings (>= 90 s and >= 6 paragraphs):
    // partition chronologically into 2..5 sections and label each by its top distinctive terms.
    let duration = transcript.duration();
    if duration >= 90.0 && paragraphs.len() >= 6 {
        let sections = ((duration / 180.0).ceil() as usize).clamp(2, 5).min(paragraphs.len() / 2);
        let chunk = paragraphs.len().div_ceil(sections);
        let mut df_all: HashMap<String, usize> = HashMap::new();
        let para_words: Vec<Vec<String>> = paragraphs.iter().map(|p| content_words(&p.text)).collect();
        for pw in &para_words {
            let unique: std::collections::HashSet<&str> = pw.iter().map(String::as_str).collect();
            for w in unique {
                *df_all.entry(w.to_string()).or_insert(0) += 1;
            }
        }
        let n_p = paragraphs.len() as f64;
        for sec in 0..sections {
            let start_idx = sec * chunk;
            if start_idx >= paragraphs.len() {
                break;
            }
            let end_idx = (start_idx + chunk).min(paragraphs.len());
            let mut tf_sec: HashMap<&str, f64> = HashMap::new();
            for pw in &para_words[start_idx..end_idx] {
                for w in pw {
                    let df = *df_all.get(w).unwrap_or(&1) as f64;
                    let idf = (n_p / df).ln() + 0.5;
                    *tf_sec.entry(w.as_str()).or_insert(0.0) += idf;
                }
            }
            let mut top: Vec<(&str, f64)> = tf_sec.into_iter().collect();
            top.sort_by(|a, b| b.1.total_cmp(&a.1));
            let title_words: Vec<String> = top
                .into_iter()
                .take(3)
                .map(|(w, _)| {
                    let mut c = w.chars();
                    match c.next() {
                        Some(f) => f.to_uppercase().collect::<String>() + c.as_str(),
                        None => String::new(),
                    }
                })
                .collect();
            let title = if title_words.is_empty() {
                format!("Part {}", sec + 1)
            } else {
                title_words.join(" · ")
            };
            let summary = sentences
                .iter()
                .find(|s| s.paragraph >= start_idx && s.paragraph < end_idx && s.text.split_whitespace().count() >= 5)
                .map(|s| s.text.clone())
                .unwrap_or_default();
            notes.topics.push(Topic { title, start: paragraphs[start_idx].start, summary });
        }
    }
    notes
}

/// Extractive question answering without a language model: handles direct questions about
/// action items, decisions, or summaries, and retrieves the highest-scoring BM25 transcript
/// moments for any topic query (including multi-turn follow-ups).
pub fn basic_ask(transcript: &Transcript, notes: Option<&Notes>, history: &[Message], question: &str) -> String {
    let q_low = question.trim().to_lowercase();
    let derived = if notes.is_none() && !transcript.is_empty() { Some(basic_notes(transcript)) } else { None };
    let effective_notes = notes.or(derived.as_ref());

    if q_low.contains("action item") || q_low.contains("to do") || q_low.contains("todo") || q_low.contains("have to do") || q_low.contains("next step") {
        if let Some(n) = effective_notes.filter(|n| !n.action_items.is_empty()) {
            let mut out = String::from("Action items from this meeting:\n");
            for a in &n.action_items {
                let mark = if a.done { "[done] " } else { "" };
                out.push_str(&format!("- {mark}{}", a.task));
                if let Some(o) = &a.owner {
                    out.push_str(&format!(" — {o}"));
                }
                if let Some(d) = &a.due {
                    out.push_str(&format!(" ({d})"));
                }
                out.push('\n');
            }
            out.push_str("\n(Answered locally without a language model.)");
            return out;
        }
    }

    if q_low.contains("decid") || q_low.contains("decision") || q_low.contains("agreed") {
        if let Some(n) = effective_notes.filter(|n| !n.decisions.is_empty()) {
            let mut out = String::from("Decisions recorded:\n");
            for d in &n.decisions {
                out.push_str(&format!("- {d}\n"));
            }
            out.push_str("\n(Answered locally without a language model.)");
            return out;
        }
    }

    let paragraphs = transcript.paragraphs(2.0);
    if paragraphs.is_empty() {
        return "Nothing has been said in this meeting yet.".to_string();
    }
    let all_lines = lines(&paragraphs);
    let excerpt = most_relevant(&all_lines, question, history, 320);
    if excerpt.trim().is_empty() {
        return "Nothing in the transcript matched that question.\n\n(Answered locally without a language model.)".to_string();
    }
    format!("Most relevant parts of the transcript:\n\n{}\n(Answered locally without a language model. Start Ollama or LM Studio for full generative answers.)", excerpt.trim())
}

// ---------------------------------------------------------------------------------------------
// Cross-meeting local AI Q&A ("Ask all meetings")

struct CrossPassage {
    meeting_idx: usize,
    line: String,
    kind_boost: f64,
    is_open_action: bool,
    is_decision: bool,
    is_bookmark: bool,
}

/// Retrieve the highest-scoring cited passages across all stored meetings using BM25/IDF
/// with diversity capping so one long meeting cannot drown out other relevant meetings.
pub fn cross_meeting_evidence(meetings: &[Meeting], history: &[Message], question: &str, budget: usize) -> String {
    if meetings.is_empty() {
        return String::new();
    }
    let mut passages: Vec<CrossPassage> = Vec::new();
    for (m_idx, meeting) in meetings.iter().take(200).enumerate() {
        let title = if meeting.title.trim().is_empty() { "Untitled" } else { meeting.title.trim() };
        let when = friendly_time(&meeting.started);
        if let Some(notes) = meeting.notes.as_ref().filter(|n| !n.is_empty()) {
            if !notes.summary.trim().is_empty() {
                passages.push(CrossPassage {
                    meeting_idx: m_idx,
                    line: format!("[{title} · {when} · Summary] {}", notes.summary.trim()),
                    kind_boost: 1.35,
                    is_open_action: false,
                    is_decision: false,
                    is_bookmark: false,
                });
            }
            for d in &notes.decisions {
                if !d.trim().is_empty() {
                    passages.push(CrossPassage {
                        meeting_idx: m_idx,
                        line: format!("[{title} · {when} · Decision] {}", d.trim()),
                        kind_boost: 1.45,
                        is_open_action: false,
                        is_decision: true,
                        is_bookmark: false,
                    });
                }
            }
            for a in &notes.action_items {
                if a.task.trim().is_empty() {
                    continue;
                }
                let state = if a.done { "done" } else { "open" };
                let mut text = format!("[{title} · {when} · Action ({state})] {}", a.task.trim());
                if let Some(o) = a.owner.as_deref().filter(|o| !o.trim().is_empty()) {
                    text.push_str(&format!(" — {o}"));
                }
                if let Some(d) = a.due.as_deref().filter(|d| !d.trim().is_empty()) {
                    text.push_str(&format!(" ({d})"));
                }
                passages.push(CrossPassage {
                    meeting_idx: m_idx,
                    line: text,
                    kind_boost: 1.45,
                    is_open_action: !a.done,
                    is_decision: false,
                    is_bookmark: false,
                });
            }
            for kp in &notes.key_points {
                if !kp.trim().is_empty() {
                    passages.push(CrossPassage {
                        meeting_idx: m_idx,
                        line: format!("[{title} · {when} · Key point] {}", kp.trim()),
                        kind_boost: 1.15,
                        is_open_action: false,
                        is_decision: false,
                        is_bookmark: false,
                    });
                }
            }
        }
        for b in &meeting.bookmarks {
            if !b.note.trim().is_empty() {
                passages.push(CrossPassage {
                    meeting_idx: m_idx,
                    line: format!("[{title} · {when} · Pinned {}] {}", clock(b.start), b.note.trim()),
                    kind_boost: 1.4,
                    is_open_action: false,
                    is_decision: false,
                    is_bookmark: true,
                });
            }
        }
        for p in meeting.transcript.paragraphs(2.0) {
            if !p.text.trim().is_empty() {
                passages.push(CrossPassage {
                    meeting_idx: m_idx,
                    line: format!("[{title} · {when} · {}] {}: {}", clock(p.start), p.name, p.text.trim()),
                    kind_boost: 1.0,
                    is_open_action: false,
                    is_decision: false,
                    is_bookmark: false,
                });
            }
        }
    }
    if passages.is_empty() {
        return String::new();
    }

    let mut query_weights: HashMap<String, f64> = HashMap::new();
    for w in content_words(question) {
        *query_weights.entry(w).or_insert(0.0) += 2.0;
    }
    for msg in history.iter().rev().take(3) {
        for w in content_words(&msg.content) {
            *query_weights.entry(w).or_insert(0.0) += 0.6;
        }
    }

    let q_low = question.trim().to_lowercase();
    let wants_actions = ["action", "to do", "todo", "commit", "task", "owe", "next step", "follow up", "follow-up"]
        .iter()
        .any(|k| q_low.contains(k));
    let wants_decisions = ["decid", "decision", "agreed", "agreement", "conclud"].iter().any(|k| q_low.contains(k));
    let wants_bookmarks = ["pin", "bookmark", "highlight", "flag"].iter().any(|k| q_low.contains(k));

    let doc_words: Vec<Vec<String>> = passages.iter().map(|p| content_words(&p.line)).collect();
    let n_docs = passages.len().max(1) as f64;
    let avg_len = (doc_words.iter().map(|w| w.len()).sum::<usize>() as f64 / n_docs).max(1.0);

    let mut df: HashMap<&str, usize> = HashMap::new();
    for words in &doc_words {
        let mut seen = std::collections::HashSet::new();
        for w in words {
            if query_weights.contains_key(w.as_str()) && seen.insert(w.as_str()) {
                *df.entry(w.as_str()).or_insert(0) += 1;
            }
        }
    }

    let mut scored: Vec<(f64, usize)> = doc_words
        .iter()
        .enumerate()
        .map(|(i, words)| {
            let mut tf: HashMap<&str, usize> = HashMap::new();
            for w in words {
                if query_weights.contains_key(w.as_str()) {
                    *tf.entry(w.as_str()).or_insert(0) += 1;
                }
            }
            let dl = words.len() as f64;
            let k1 = 1.2;
            let b = 0.75;
            let mut score = 0.0;
            for (term, &qw) in &query_weights {
                if let Some(&f) = tf.get(term.as_str()) {
                    let n_q = *df.get(term.as_str()).unwrap_or(&1) as f64;
                    let idf = ((n_docs - n_q + 0.5) / (n_q + 0.5) + 1.0).ln();
                    let f = f as f64;
                    score += qw * idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / avg_len));
                }
            }
            if q_low.len() >= 8 && passages[i].line.to_lowercase().contains(&q_low) {
                score += 5.0;
            }
            score *= passages[i].kind_boost;
            if wants_actions && passages[i].is_open_action {
                score += 4.5;
            }
            if wants_decisions && passages[i].is_decision {
                score += 4.0;
            }
            if wants_bookmarks && passages[i].is_bookmark {
                score += 4.5;
            }
            // Slight recency tie-breaker (meetings are ordered newest first).
            if score > 0.0 {
                score += 0.15 / (1.0 + passages[i].meeting_idx as f64 * 0.25);
            }
            (score, i)
        })
        .collect();
    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));

    let matching_meetings: std::collections::HashSet<usize> = scored
        .iter()
        .filter(|(s, _)| *s > 0.0)
        .map(|(_, i)| passages[*i].meeting_idx)
        .collect();
    let per_meeting_cap = if matching_meetings.len() > 1 { (budget * 45 / 100).max(160) } else { budget };
    let mut per_meeting_used: HashMap<usize, usize> = HashMap::new();
    let mut chosen: Vec<usize> = Vec::new();
    let mut used = 0usize;

    for (score, i) in scored {
        if score <= 0.0 {
            break;
        }
        let cost = estimate_tokens(&passages[i].line) + 1;
        if used + cost > budget {
            continue;
        }
        let m_used = per_meeting_used.entry(passages[i].meeting_idx).or_insert(0);
        if *m_used + cost > per_meeting_cap && *m_used > 0 {
            continue;
        }
        *m_used += cost;
        used += cost;
        chosen.push(i);
    }

    // If nothing matched directly (e.g. a broad question like "Summarize my recent meetings"),
    // include the newest meeting summaries / openings so the assistant still has concrete context.
    if chosen.is_empty() {
        for (i, p) in passages.iter().enumerate() {
            if p.kind_boost >= 1.3 || p.meeting_idx < 5 {
                let cost = estimate_tokens(&p.line) + 1;
                if used + cost > budget {
                    break;
                }
                let m_used = per_meeting_used.entry(p.meeting_idx).or_insert(0);
                if *m_used + cost > (budget / 3).max(120) && *m_used > 0 {
                    continue;
                }
                *m_used += cost;
                used += cost;
                chosen.push(i);
            }
        }
    }

    let mut out = String::new();
    for i in chosen {
        out.push_str(&passages[i].line);
        out.push('\n');
    }
    out
}

/// Answer a question across ALL stored meetings using the configured local language model.
/// Every excerpt sent to the model carries `[Meeting title · Date · Location]` citations.
pub fn ask_all(
    llm: &Llm,
    meetings: &[Meeting],
    history: &[Message],
    question: &str,
    on_text: &mut dyn FnMut(&str),
    cancel: &AtomicBool,
) -> Result<Reply> {
    if question.trim().is_empty() {
        bail!("Ask a question.");
    }
    if meetings.is_empty() {
        bail!("There are no meetings yet to search across.");
    }
    let context = llm.settings().context.max(2048) as usize;
    let history_tokens: usize = history.iter().map(|m| estimate_tokens(&m.content) + 8).sum();
    let budget = context.saturating_sub(OVERHEAD + 900 + history_tokens).clamp(600, 3600);
    let evidence = cross_meeting_evidence(meetings, history, question, budget);
    if evidence.trim().is_empty() {
        bail!("None of the stored meetings contain transcripts or notes yet.");
    }
    let system = format!(
        "You answer questions across the user's past meetings using ONLY the excerpts below.\n\
         - Cite the meeting title and date (and timestamp when given) in square brackets, e.g. [Q4 Roadmap · 10 December 2026, 09:32].\n\
         - Synthesize across meetings when multiple meetings discuss the topic, noting changes over time.\n\
         - If the answer is not in the excerpts, say so plainly. Never invent facts, names, dates or numbers.\n\
         - Answer in the language of the question.\n\n\
         Excerpts from {} stored meetings:\n\n{}",
        meetings.len(),
        evidence
    );
    let mut messages = vec![Message::system(system)];
    messages.extend(history.iter().cloned());
    messages.push(Message::user(question.trim()));
    llm.chat(&messages, &Want { json: None, max_tokens: Some(900) }, on_text, cancel)
}

/// Offline cross-meeting Q&A fallback when no language model is running: returns direct open
/// action items across meetings or the top BM25-ranked cited passages across all meetings.
pub fn basic_ask_all(meetings: &[Meeting], history: &[Message], question: &str) -> String {
    if meetings.is_empty() {
        return "There are no stored meetings yet.".to_string();
    }
    let q_low = question.trim().to_lowercase();
    let asks_open_actions = ["action item", "to do", "todo", "open commitment", "commitments", "my tasks", "have to do"]
        .iter()
        .any(|k| q_low.contains(k));
    if asks_open_actions {
        let mut lines = Vec::new();
        for m in meetings {
            if let Some(notes) = &m.notes {
                for a in &notes.action_items {
                    if !a.done {
                        let mut line = format!("- {} — [{}]", a.task, m.title);
                        if let Some(o) = a.owner.as_deref().filter(|o| !o.trim().is_empty()) {
                            line.push_str(&format!(" ({o})"));
                        }
                        if let Some(d) = a.due.as_deref().filter(|d| !d.trim().is_empty()) {
                            line.push_str(&format!(" · due {d}"));
                        }
                        lines.push(line);
                    }
                }
            }
        }
        if !lines.is_empty() {
            let mut out = format!("Open action items across {} meetings:\n\n", meetings.len());
            for line in lines.iter().take(25) {
                out.push_str(line);
                out.push('\n');
            }
            out.push_str("\n(Answered locally without a language model. Start Ollama or LM Studio for full cross-meeting synthesis.)");
            return out;
        }
    }

    let evidence = cross_meeting_evidence(meetings, history, question, 480);
    if evidence.trim().is_empty() {
        return "Nothing across your stored meetings matched that question.\n\n(Answered locally without a language model.)".to_string();
    }
    format!(
        "Most relevant moments across {} meetings:\n\n{}\n(Answered locally without a language model. Start Ollama or LM Studio for full cross-meeting synthesis.)",
        meetings.len(),
        evidence.trim()
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::mock::MockServer;
    use crate::llm::{LlmApi, LlmSettings};
    use crate::transcript::{Channel, Segment};

    fn meeting(lines: &[(&str, &str)]) -> Transcript {
        let mut transcript = Transcript::new();
        let mut at = 0.0;
        for (who, text) in lines {
            let key = who.to_lowercase();
            transcript.ensure_speaker(&key, who);
            let length = 1.0 + text.split_whitespace().count() as f64 * 0.4;
            transcript.add(Segment {
                id: 0,
                channel: Channel::Them,
                speaker: key,
                start: at,
                end: at + length,
                text: text.to_string(),
                words: Vec::new(),
                language: None,
                translation: None,
            });
            at += length + 3.0;
        }
        transcript
    }

    fn budget_call() -> Transcript {
        meeting(&[
            ("Anna", "Good morning. Let us start with the travel budget for next quarter."),
            ("Ben", "The travel budget is over by ten percent. We need to cut travel costs before the next quarter starts."),
            ("Anna", "We decided to move the conference trip to the spring. Ben, could you update the budget sheet?"),
            ("Ben", "I will send the updated numbers by Friday."),
            ("Anna", "Great. Who is going to tell the sales team about the travel freeze?"),
            ("Anna", "Then I will schedule the review for next Tuesday."),
        ])
    }

    #[test]
    fn a_model_s_answer_becomes_notes() {
        let answer = json!({
            "title": "\"Travel budget review.\"",
            "summary": "The team  reviewed the travel budget.\nIt is over by ten percent.",
            "key_points": ["The travel budget is over by ten percent.", "The travel budget is over by ten percent.", ""],
            "decisions": "- Move the conference trip to the spring\n- Freeze travel",
            "action_items": [
                { "task": "Send the updated numbers", "owner": "Ben", "due": "Friday" },
                { "task": "Schedule the review", "owner": "Anna", "due": "null" },
                { "task": "Book the venue", "owner": "Carlos", "due": null },
                { "task": "Tell the sales team", "owner": "None", "due": "" },
                "Update the budget sheet",
                { "task": "" }
            ],
            "questions": ["Who tells the sales team?"],
            "topics": [
                { "title": "Review date", "start": "1:10", "summary": "A review was set." },
                { "title": "Travel budget", "start": "[0:00]", "summary": "Over by ten percent." },
                { "title": "Beyond the end", "start": "9:59:00", "summary": "" }
            ]
        });
        let said = "anna: hello ben, the budget is over.";
        let notes = read_notes(&answer, 120.0, &["Anna".into(), "Ben".into()], said);
        assert_eq!(notes.title.as_deref(), Some("Travel budget review"));
        assert_eq!(notes.summary, "The team reviewed the travel budget. It is over by ten percent.");
        assert_eq!(notes.key_points.len(), 1);
        assert_eq!(notes.decisions, ["Move the conference trip to the spring", "Freeze travel"]);
        assert_eq!(notes.action_items.len(), 5);
        assert_eq!(notes.action_items[0], ActionItem { task: "Send the updated numbers".into(), owner: Some("Ben".into()), due: Some("Friday".into()), done: false });
        assert_eq!((notes.action_items[1].owner.as_deref(), notes.action_items[1].due.as_deref()), (Some("Anna"), None));
        // Nobody called Carlos was in the meeting or mentioned in it.
        assert_eq!(notes.action_items[2].owner, None);
        assert_eq!(notes.action_items[3].owner, None);
        assert_eq!(notes.action_items[4].task, "Update the budget sheet");
        // Topics are put in order and kept inside the meeting.
        assert_eq!(notes.topics.iter().map(|t| t.start).collect::<Vec<_>>(), [0.0, 70.0, 120.0]);

        // Nothing usable at all.
        assert!(read_notes(&json!({ "summary": 3 }), 10.0, &[], "").is_empty());
    }

    #[test]
    fn notes_are_asked_for_and_read() {
        let server = MockServer::start(
            LlmApi::Ollama,
            Box::new(|_, body| {
                let transcript = body["messages"][1]["content"].as_str().unwrap_or_default();
                assert!(transcript.contains("[0:00] Anna: Good morning."), "{transcript}");
                assert!(transcript.contains("Ben: I will send the updated numbers by Friday."));
                (
                    200,
                    json!({
                        "title": "Travel budget",
                        "summary": "The travel budget is over and will be cut.",
                        "key_points": ["Travel is ten percent over budget."],
                        "decisions": ["The conference trip moves to the spring."],
                        "action_items": [{ "task": "Send the updated numbers", "owner": "Ben", "due": "Friday" }],
                        "questions": [],
                        "topics": [{ "title": "Budget", "start": "0:00", "summary": "Over budget." }]
                    })
                    .to_string(),
                )
            }),
        );
        let llm = Llm::new(server.settings());
        let mut steps = Vec::new();
        let options = NoteOptions {
            style: NoteStyle::Sales,
            instructions: "List every number.".into(),
            language: Some("German".into()),
            bookmarks: Vec::new(),
        };
        let notes = write_notes(&llm, &budget_call(), &options, &mut |done, of| steps.push((done, of)), &AtomicBool::new(false)).unwrap();
        assert_eq!(notes.title.as_deref(), Some("Travel budget"));
        assert_eq!(notes.action_items[0].owner.as_deref(), Some("Ben"));
        assert_eq!(notes.made_with, "test-model");
        assert!(notes.made_at.len() >= 19);
        assert_eq!(steps, [(0, 1), (1, 1)]);

        let chats = server.chats();
        assert_eq!(chats.len(), 1);
        let system = chats[0]["messages"][0]["content"].as_str().unwrap();
        assert!(system.contains("Write in German."));
        assert!(system.contains("customer or prospect"));
        assert!(system.contains("The reader also asks: List every number."));
        assert!(chats[0]["format"]["properties"]["action_items"].is_object());

        // An empty transcript is not sent anywhere.
        assert!(write_notes(&llm, &Transcript::new(), &NoteOptions::default(), &mut |_, _| {}, &AtomicBool::new(false)).is_err());
        assert_eq!(server.chats().len(), 1);
    }

    #[test]
    fn a_long_meeting_is_read_in_parts_and_put_together() {
        let server = MockServer::start(
            LlmApi::OpenAi,
            Box::new(|_, body| {
                let system = body["messages"][0]["content"].as_str().unwrap_or_default();
                let user = body["messages"][1]["content"].as_str().unwrap_or_default();
                if system.contains("Combine them") {
                    let parts = user.matches("\"key_points\"").count();
                    (200, json!({ "title": "Whole", "summary": format!("Combined from {parts} parts."), "key_points": ["All of it."], "decisions": [], "action_items": [], "questions": [], "topics": [] }).to_string())
                } else {
                    let part = system.split("This is part ").nth(1).and_then(|s| s.split(' ').next()).unwrap_or("?").to_string();
                    (200, json!({ "title": format!("Part {part}"), "summary": format!("Summary of part {part}."), "key_points": [format!("Point of part {part}.")], "decisions": [], "action_items": [{ "task": format!("Task of part {part}"), "owner": null, "due": null }], "questions": [], "topics": [{ "title": format!("Topic {part}"), "start": "0:00", "summary": "" }] }).to_string())
                }
            }),
        );
        // A small context, so that the meeting does not fit at once.
        let llm = Llm::new(LlmSettings { context: 2600, ..server.settings() });
        let many: Vec<(&str, &str)> = (0..60)
            .map(|i| if i % 2 == 0 { ("Anna", "We talked about the quarterly numbers and what they mean for the plan of the coming year in some detail.") } else { ("Ben", "I agree with that reading of the figures, and the plan should say so clearly in its first chapter.") })
            .collect();
        let mut steps = Vec::new();
        let notes = write_notes(&llm, &meeting(&many), &NoteOptions::default(), &mut |done, of| steps.push((done, of)), &AtomicBool::new(false)).unwrap();
        let chats = server.chats();
        let parts = chats.len() - 1;
        assert!(parts >= 3, "{parts} parts");
        assert_eq!(notes.summary, format!("Combined from {parts} parts."));
        // The merge dropped the action items and topics: they are taken from the parts.
        assert_eq!(notes.action_items.len(), parts);
        assert_eq!(notes.topics.len(), parts);
        assert_eq!(steps.first(), Some(&(0, parts + 1)));
        assert_eq!(steps.last(), Some(&(parts + 1, parts + 1)));
        // Every line of the meeting went to the model exactly once.
        let sent: usize = chats[..parts].iter().map(|c| c["messages"][1]["content"].as_str().unwrap().matches("] Anna: ").count()).sum();
        assert_eq!(sent, 30);
    }

    #[test]
    fn questions_about_a_meeting_come_with_its_transcript() {
        let server = MockServer::start(LlmApi::Ollama, Box::new(|_, _| (200, "Ben, by Friday [0:27].".into())));
        let llm = Llm::new(server.settings());
        let mut heard = String::new();
        let history = [Message::user("What was it about?"), Message::assistant("The travel budget.")];
        let reply = ask(&llm, &budget_call(), None, &history, " Who sends the numbers? ", &mut |p| heard.push_str(p), &AtomicBool::new(false)).unwrap();
        assert_eq!(reply.text, "Ben, by Friday [0:27].");
        assert_eq!(heard, reply.text);
        let chat = &server.chats()[0];
        let messages = chat["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 4);
        assert!(messages[0]["content"].as_str().unwrap().contains("Ben: I will send the updated numbers by Friday."));
        assert_eq!(messages[1]["content"], "What was it about?");
        assert_eq!(messages[3]["content"], "Who sends the numbers?");
        assert!(chat.get("format").is_none());

        // A meeting too long for the model: the lines that bear on the question are shown.
        let mut lines: Vec<(&str, &str)> = (0..300).map(|_| ("Anna", "Nothing of note was said in this stretch of the long meeting at all.")).collect();
        lines[150] = ("Ben", "The password for the projector is pineapple.");
        let llm = Llm::new(LlmSettings { context: 2048, ..server.settings() });
        ask(&llm, &meeting(&lines), None, &[], "What is the projector password?", &mut |_| {}, &AtomicBool::new(false)).unwrap();
        let system = server.chats()[1]["messages"][0]["content"].as_str().unwrap().to_string();
        assert!(system.contains("pineapple"));
        assert!(system.contains("[…]"));
        assert!(estimate_tokens(&system) < 2048);
    }

    #[test]
    fn notes_without_a_model_pick_out_what_matters() {
        let notes = basic_notes(&budget_call());
        assert_eq!(notes.made_with, BUILT_IN);
        assert!(!notes.key_points.is_empty());
        assert!(notes.key_points.iter().any(|p| p.contains("travel")), "{:?}", notes.key_points);
        assert_eq!(notes.decisions, ["We decided to move the conference trip to the spring."]);
        let tasks: Vec<(&str, Option<&str>, Option<&str>)> =
            notes.action_items.iter().map(|a| (a.task.as_str(), a.owner.as_deref(), a.due.as_deref())).collect();
        assert!(tasks.contains(&("We need to cut travel costs before the next quarter starts.", None, None)), "{tasks:?}");
        assert!(tasks.contains(&("Ben, could you update the budget sheet?", Some("Ben"), None)), "{tasks:?}");
        assert!(tasks.contains(&("I will send the updated numbers by Friday.", Some("Ben"), Some("by friday"))), "{tasks:?}");
        assert!(tasks.contains(&("Then I will schedule the review for next Tuesday.", Some("Anna"), Some("next tuesday"))), "{tasks:?}");
        // Anna asked and then carried on herself: nobody answered.
        assert_eq!(notes.questions, ["Who is going to tell the sales team about the travel freeze?"]);
        assert!(basic_notes(&Transcript::new()).is_empty());
    }

    #[test]
    fn notes_read_well_as_markdown() {
        let notes = Notes {
            summary: "A short meeting.".into(),
            key_points: vec!["One point.".into()],
            action_items: vec![
                ActionItem { task: "Send numbers".into(), owner: Some("Ben".into()), due: Some("Friday".into()), done: false },
                ActionItem { task: "Book room".into(), owner: None, due: None, done: true },
            ],
            topics: vec![Topic { title: "Budget".into(), start: 75.0, summary: "Over.".into() }],
            ..Default::default()
        };
        assert_eq!(
            notes.to_markdown(),
            "## Summary\n\nA short meeting.\n\n## Key points\n\n- One point.\n\n## Action items\n\n- [ ] Send numbers — **Ben**, Friday\n- [x] Book room\n\n## Topics\n\n- **[1:15] Budget** — Over.\n"
        );
        assert_eq!(Notes::default().to_markdown(), "");
    }

    #[test]
    fn times_are_read_in_the_usual_forms() {
        assert_eq!(parse_clock("1:10"), Some(70.0));
        assert_eq!(parse_clock("[0:05]"), Some(5.0));
        assert_eq!(parse_clock("1:02:03"), Some(3723.0));
        assert_eq!(parse_clock("90"), Some(90.0));
        assert_eq!(parse_clock("soon"), None);
        assert_eq!(parse_clock("1:2:3:4"), None);
    }

    #[test]
    fn multi_turn_bm25_retrieves_pronoun_followups_and_offline_topics_work() {
        let mut lines = Vec::new();
        for i in 0..80 {
            lines.push(format!("[{}:00] Sam: Routine status update number {i} on standard weekly metrics.", i));
        }
        lines[42] = "[42:00] Priya: The Kubernetes migration will wrap up by Friday afternoon.".to_string();
        let history = vec![
            Message::user("What did Priya say about Kubernetes?"),
            Message::assistant("Priya mentioned the Kubernetes migration."),
        ];
        // Follow-up uses a pronoun ("it") with no direct "Kubernetes" keyword; history must pull line 42!
        let picked = most_relevant(&lines, "When is it supposed to finish?", &history, 250);
        assert!(picked.contains("Kubernetes migration"), "follow-up retrieval missed context: {picked}");

        // Long offline meeting generates chronological topics and named-owner actions.
        let mut long = Transcript::new();
        long.ensure_speaker("priya", "Priya");
        long.ensure_speaker("alex", "Alex");
        let utterances = [
            (0.0, 20.0, "priya", "First let us review the database migration latency and schema changes."),
            (25.0, 45.0, "alex", "The database query latency dropped after adding the composite index."),
            (50.0, 70.0, "priya", "Alex will publish the latency benchmarks by Friday."),
            (80.0, 100.0, "alex", "Now let us switch to the mobile checkout redesign and payment flow."),
            (105.0, 125.0, "priya", "The mobile checkout conversion improved ten percent in the beta test."),
            (130.0, 150.0, "alex", "We decided to roll out the checkout redesign next Monday."),
        ];
        for (start, end, spk, text) in utterances {
            long.add(Segment {
                id: 0,
                channel: Channel::Them,
                speaker: spk.into(),
                start,
                end,
                text: text.into(),
                words: Vec::new(),
                language: None,
                translation: None,
            });
        }
        let offline = basic_notes(&long);
        assert!(offline.topics.len() >= 2, "expected >= 2 offline topics, got {:?}", offline.topics);
        assert!(offline.title.is_some(), "expected automatic offline title");
        assert!(
            offline.action_items.iter().any(|a| a.owner.as_deref() == Some("Alex") && a.due.as_deref() == Some("by friday")),
            "expected named owner Alex: {:?}",
            offline.action_items
        );

        let standup = basic_notes_with_style(&long, NoteStyle::StandUp);
        assert!(standup.title.as_deref().unwrap_or("").starts_with("Stand-up: "));

        // Offline Q&A answers action items, decisions, and BM25 topic queries without any LLM.
        let qa_actions = basic_ask(&long, Some(&offline), &[], "What are the action items?");
        assert!(qa_actions.contains("Alex"), "{qa_actions}");
        let qa_decisions = basic_ask(&long, Some(&offline), &[], "What did we decide?");
        assert!(qa_decisions.contains("checkout redesign"), "{qa_decisions}");
        let qa_topic = basic_ask(&long, Some(&offline), &[], "What happened with database latency?");
        assert!(qa_topic.contains("composite index"), "{qa_topic}");

        // Pinned moments appear in offline notes and cross-meeting Q&A retrieves across meetings.
        let with_pins = basic_notes_with_options(
            &long,
            &NoteOptions {
                style: NoteStyle::General,
                bookmarks: vec![Bookmark { start: 30.0, note: "Composite index cut p99 latency in half".into() }],
                ..Default::default()
            },
        );
        assert!(with_pins.key_points.iter().any(|k| k.contains("Composite index cut p99")), "{:?}", with_pins.key_points);

        let mut m1 = Meeting {
            id: "m1".into(),
            title: "Infra Review".into(),
            started: "2026-04-02T10:00:00+00:00".into(),
            transcript: long,
            notes: Some(with_pins),
            bookmarks: vec![Bookmark { start: 30.0, note: "Composite index cut p99 latency in half".into() }],
            ..Default::default()
        };
        let mut m2 = Meeting {
            id: "m2".into(),
            title: "Travel Budget Sync".into(),
            started: "2026-04-01T10:00:00+00:00".into(),
            transcript: budget_call(),
            ..Default::default()
        };
        m2.notes = Some(basic_notes(&m2.transcript));
        let both = [m1.clone(), m2.clone()];

        let cross_actions = basic_ask_all(&both, &[], "What open commitments do I have?");
        assert!(cross_actions.contains("Infra Review") && cross_actions.contains("Travel Budget Sync"), "{cross_actions}");

        let cross_topic = basic_ask_all(&both, &[], "What did we decide about the conference trip and checkout redesign?");
        assert!(cross_topic.contains("Travel Budget Sync") && cross_topic.contains("Infra Review"), "{cross_topic}");

        // Verify cross-meeting LLM ask_all streams and receives cited excerpts from both meetings.
        let server = MockServer::start(
            LlmApi::OpenAi,
            Box::new(|_, _| {
                (200, "Conference moved to spring [Travel Budget Sync], checkout rolls out Monday [Infra Review].".into())
            }),
        );
        let llm = Llm::new(server.settings());
        let mut streamed = String::new();
        let reply = ask_all(&llm, &both, &[], "Summarize conference and checkout decisions", &mut |t| streamed.push_str(t), &AtomicBool::new(false)).unwrap();
        assert!(reply.text.contains("Travel Budget Sync"));
        assert_eq!(streamed, reply.text);
        let chats = server.chats();
        let sys = chats[0]["messages"][0]["content"].as_str().unwrap();
        assert!(sys.contains("Travel Budget Sync") && sys.contains("Infra Review"), "system prompt missing citations: {sys}");
        m1.bookmarks.clear();
        let _ = (m1, m2);
    }
}
