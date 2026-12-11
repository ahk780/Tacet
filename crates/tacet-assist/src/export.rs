//! Taking a meeting out of Tacet: as a document (Markdown or plain text), as subtitles for
//! its recording (SRT or WebVTT), or whole, as JSON.

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

use crate::meetings::{friendly_time, Meeting};
use crate::transcript::{clock, Transcript};

/// A form a meeting can be exported in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExportFormat {
    Markdown,
    Html,
    Text,
    Email,
    Slack,
    Srt,
    Vtt,
    Json,
}

impl ExportFormat {
    pub const ALL: [ExportFormat; 6] = [
        ExportFormat::Markdown,
        ExportFormat::Html,
        ExportFormat::Text,
        ExportFormat::Srt,
        ExportFormat::Vtt,
        ExportFormat::Json,
    ];

    /// The ending of a file of this kind.
    pub fn extension(self) -> &'static str {
        match self {
            ExportFormat::Markdown => "md",
            ExportFormat::Html => "html",
            ExportFormat::Text | ExportFormat::Email | ExportFormat::Slack => "txt",
            ExportFormat::Srt => "srt",
            ExportFormat::Vtt => "vtt",
            ExportFormat::Json => "json",
        }
    }

    /// From a name or a file ending: "markdown", "md", "html", "email", "slack", ".srt", …
    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().trim_start_matches('.').to_lowercase().as_str() {
            "markdown" | "md" => Some(ExportFormat::Markdown),
            "html" | "htm" => Some(ExportFormat::Html),
            "text" | "txt" => Some(ExportFormat::Text),
            "email" | "followup" | "follow_up" => Some(ExportFormat::Email),
            "slack" | "recap" | "teams" => Some(ExportFormat::Slack),
            "srt" => Some(ExportFormat::Srt),
            "vtt" | "webvtt" => Some(ExportFormat::Vtt),
            "json" => Some(ExportFormat::Json),
            _ => None,
        }
    }
}

/// A meeting in the wanted form.
pub fn export(meeting: &Meeting, format: ExportFormat) -> Result<String> {
    Ok(match format {
        ExportFormat::Markdown => markdown(meeting),
        ExportFormat::Html => html_document(meeting),
        ExportFormat::Text => text(meeting),
        ExportFormat::Email => follow_up_email(meeting),
        ExportFormat::Slack => slack_recap(meeting),
        ExportFormat::Srt => {
            if meeting.transcript.is_empty() {
                bail!("There is nothing in the transcript to make subtitles from.");
            }
            srt(&meeting.transcript)
        }
        ExportFormat::Vtt => {
            if meeting.transcript.is_empty() {
                bail!("There is nothing in the transcript to make subtitles from.");
            }
            vtt(&meeting.transcript)
        }
        ExportFormat::Json => serde_json::to_string_pretty(meeting)?,
    })
}

/// A file name for an exported meeting: its title made safe for every file system
/// (including Windows reserved device names like CON, PRN, AUX, NUL, COM1–9, LPT1–9).
pub fn file_name(meeting: &Meeting, format: ExportFormat) -> String {
    let mut name: String = meeting
        .title
        .chars()
        .map(|c| if c.is_control() || "<>:\"/\\|?*".contains(c) { ' ' } else { c })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    name = name.trim_matches(['.', ' ']).chars().take(80).collect::<String>().trim().to_string();
    let reserved = matches!(
        name.to_ascii_uppercase().as_str(),
        "CON" | "PRN" | "AUX" | "NUL"
            | "COM1" | "COM2" | "COM3" | "COM4" | "COM5" | "COM6" | "COM7" | "COM8" | "COM9"
            | "LPT1" | "LPT2" | "LPT3" | "LPT4" | "LPT5" | "LPT6" | "LPT7" | "LPT8" | "LPT9"
    );
    if name.is_empty() || reserved {
        name = format!("meeting {}", meeting.id);
    }
    format!("{name}.{}", format.extension())
}

/// "1 h 05 min", "24 min", "40 s".
fn length(seconds: f64) -> String {
    let total = seconds.max(0.0).round() as u64;
    if total >= 3600 {
        format!("{} h {:02} min", total / 3600, (total % 3600) / 60)
    } else if total >= 60 {
        format!("{} min", (total as f64 / 60.0).round() as u64)
    } else {
        format!("{total} s")
    }
}

fn facts(meeting: &Meeting) -> String {
    let mut facts = vec![friendly_time(&meeting.started)];
    let seconds = if meeting.seconds > 0.0 { meeting.seconds } else { meeting.transcript.duration() };
    if seconds > 0.0 {
        facts.push(length(seconds));
    }
    if let Some(app) = meeting.app.as_deref().filter(|a| !a.is_empty()) {
        facts.push(app.to_string());
    }
    facts.retain(|f| !f.is_empty());
    facts.join(" · ")
}

fn markdown(meeting: &Meeting) -> String {
    let mut out = format!("# {}\n\n", meeting.title.trim());
    let facts = facts(meeting);
    if !facts.is_empty() {
        out.push_str(&format!("{facts}\n\n"));
    }
    let transcript = &meeting.transcript;
    if !transcript.speakers.is_empty() {
        let names: Vec<&str> = transcript.speakers.iter().map(|s| s.name.as_str()).collect();
        out.push_str(&format!("**Participants:** {}\n\n", names.join(", ")));
    }
    if let Some(notes) = meeting.notes.as_ref().filter(|n| !n.is_empty()) {
        out.push_str(&notes.to_markdown());
        out.push('\n');
    }
    if !meeting.bookmarks.is_empty() {
        out.push_str("## Pinned moments\n\n");
        for b in &meeting.bookmarks {
            let label = if b.note.is_empty() { "Pinned moment" } else { b.note.as_str() };
            out.push_str(&format!("- **[{}]** {label}\n", clock(b.start)));
        }
        out.push('\n');
    }
    let talk = transcript.talk_time();
    if talk.len() > 1 {
        out.push_str("## Talk time\n\n| Speaker | Time | Share | Words a minute |\n|---|---|---|---|\n");
        for t in &talk {
            let pace = if t.pace > 0.0 { format!("{:.0}", t.pace) } else { "–".to_string() };
            out.push_str(&format!("| {} | {} | {:.0}% | {pace} |\n", t.name, clock(t.seconds), t.share * 100.0));
        }
        out.push('\n');
    }
    if !transcript.is_empty() {
        out.push_str("## Transcript\n\n");
        for p in transcript.paragraphs(2.0) {
            out.push_str(&format!("**[{}] {}:** {}\n\n", clock(p.start), p.name, p.text));
            if let Some(translation) = p.translation.as_deref().filter(|t| !t.is_empty()) {
                out.push_str(&format!("> {translation}\n\n"));
            }
        }
    }
    out.trim_end().to_string() + "\n"
}

fn escape_html(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

/// Self-contained, shareable single-file HTML recap (light/dark adaptive, collapsible transcript,
/// talk-time breakdown, and interactive action-item checkboxes — works offline in any browser).
fn html_document(meeting: &Meeting) -> String {
    let title = escape_html(meeting.title.trim());
    let meta = escape_html(&facts(meeting));
    let mut body = String::new();

    body.push_str(&format!("<header><h1>{title}</h1>"));
    if !meta.is_empty() {
        body.push_str(&format!("<p class=\"meta\">{meta}</p>"));
    }
    if !meeting.transcript.speakers.is_empty() {
        let chips: String = meeting
            .transcript
            .speakers
            .iter()
            .map(|s| format!("<span class=\"chip\">{}</span>", escape_html(&s.name)))
            .collect();
        body.push_str(&format!("<div class=\"chips\">{chips}</div>"));
    }
    body.push_str("</header>");

    if let Some(notes) = meeting.notes.as_ref().filter(|n| !n.is_empty()) {
        body.push_str("<section class=\"card\">");
        if !notes.summary.trim().is_empty() {
            body.push_str(&format!("<h2>Summary</h2><p>{}</p>", escape_html(notes.summary.trim())));
        }
        if !notes.decisions.is_empty() {
            body.push_str("<h2>Decisions</h2><ul>");
            for d in &notes.decisions {
                body.push_str(&format!("<li>{}</li>", escape_html(d)));
            }
            body.push_str("</ul>");
        }
        if !notes.action_items.is_empty() {
            body.push_str("<h2>Action items</h2><ul class=\"actions\">");
            for a in &notes.action_items {
                let checked = if a.done { " checked" } else { "" };
                let mut detail = escape_html(&a.task);
                if let Some(o) = &a.owner {
                    detail.push_str(&format!(" <strong>— {}</strong>", escape_html(o)));
                }
                if let Some(d) = &a.due {
                    detail.push_str(&format!(" <span class=\"meta\">({})</span>", escape_html(d)));
                }
                body.push_str(&format!("<li><label><input type=\"checkbox\"{checked}><span>{detail}</span></label></li>"));
            }
            body.push_str("</ul>");
        }
        if !notes.key_points.is_empty() {
            body.push_str("<h2>Key points</h2><ul>");
            for p in &notes.key_points {
                body.push_str(&format!("<li>{}</li>", escape_html(p)));
            }
            body.push_str("</ul>");
        }
        if !notes.questions.is_empty() {
            body.push_str("<h2>Open questions</h2><ul>");
            for q in &notes.questions {
                body.push_str(&format!("<li>{}</li>", escape_html(q)));
            }
            body.push_str("</ul>");
        }
        if !notes.topics.is_empty() {
            body.push_str("<h2>Topics</h2><ul class=\"topics\">");
            for t in &notes.topics {
                body.push_str(&format!(
                    "<li><span class=\"ts\">{}</span> <strong>{}</strong> {}</li>",
                    clock(t.start),
                    escape_html(&t.title),
                    escape_html(&t.summary)
                ));
            }
            body.push_str("</ul>");
        }
        body.push_str("</section>");
    }

    if !meeting.bookmarks.is_empty() {
        body.push_str("<section class=\"card\"><h2>Pinned moments</h2><ul class=\"topics\">");
        for b in &meeting.bookmarks {
            let label = if b.note.is_empty() { "Pinned moment" } else { b.note.as_str() };
            body.push_str(&format!("<li><span class=\"ts\">{}</span> {}</li>", clock(b.start), escape_html(label)));
        }
        body.push_str("</ul></section>");
    }

    let talk = meeting.transcript.talk_time();
    if talk.len() > 1 {
        body.push_str("<section class=\"card\"><h2>Talk time</h2><div class=\"talk\">");
        for t in &talk {
            let pct = (t.share * 100.0).round() as u32;
            body.push_str(&format!(
                "<div class=\"talk-row\"><div class=\"talk-head\"><span>{}</span><span class=\"meta\">{} · {}%</span></div><div class=\"bar\"><div style=\"width:{}%\"></div></div></div>",
                escape_html(&t.name),
                clock(t.seconds),
                pct,
                pct.max(2)
            ));
        }
        body.push_str("</div></section>");
    }

    if !meeting.transcript.is_empty() {
        body.push_str("<details class=\"card\" open><summary><strong>Transcript</strong></summary><div class=\"transcript\">");
        for p in meeting.transcript.paragraphs(2.0) {
            body.push_str(&format!(
                "<p><span class=\"ts\">{}</span> <strong>{}</strong> {}</p>",
                clock(p.start),
                escape_html(&p.name),
                escape_html(&p.text)
            ));
            if let Some(tr) = p.translation.as_deref().filter(|t| !t.is_empty()) {
                body.push_str(&format!("<blockquote>{}</blockquote>", escape_html(tr)));
            }
        }
        body.push_str("</div></details>");
    }

    format!(
        "<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">\n<title>{title} — Tacet</title>\n<style>\n\
:root{{--bg:#f4f6f6;--panel:#fff;--line:#dde3e3;--text:#16232a;--muted:#5c6b72;--accent:#0f766e;--soft:#d9f2ee}}\n\
@media(prefers-color-scheme:dark){{:root{{--bg:#0e1719;--panel:#152124;--line:#26373b;--text:#e6eeee;--muted:#93a4a8;--accent:#2dd4bf;--soft:#123b37}}}}\n\
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--text);font:15px/1.55 system-ui,-apple-system,Segoe UI,sans-serif}}\n\
main{{max-width:820px;margin:0 auto;padding:28px 20px 64px}}header{{margin-bottom:18px}}h1{{margin:0 0 4px;font-size:26px}}h2{{margin:18px 0 8px;font-size:16px}}\n\
.meta{{color:var(--muted);font-size:13px;margin:0}}.chips{{display:flex;flex-wrap:wrap;gap:6px;margin-top:10px}}\n\
.chip{{font-size:12px;padding:2px 9px;border-radius:99px;background:var(--soft);color:var(--text)}}\n\
.card{{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:18px 20px;margin-bottom:14px}}\n\
ul{{margin:6px 0 0;padding-left:20px}}ul.actions,ul.topics{{list-style:none;padding-left:0}}ul.actions li{{margin:6px 0}}ul.actions label{{display:flex;gap:8px;align-items:baseline}}\n\
ul.actions input:checked+span{{text-decoration:line-through;color:var(--muted)}}.ts{{font:600 12px/1 ui-monospace,Consolas,monospace;color:var(--accent);margin-right:6px}}\n\
.talk-row{{margin:8px 0}}.talk-head{{display:flex;justify-content:space-between;font-size:13px}}.bar{{height:7px;border-radius:4px;background:var(--bg);overflow:hidden;margin-top:4px}}.bar>div{{height:100%;background:var(--accent)}}\n\
details summary{{cursor:pointer;list-style:none}}details summary::-webkit-details-marker{{display:none}}.transcript{{margin-top:12px}}.transcript p{{margin:8px 0}}\n\
blockquote{{margin:0 0 10px 14px;padding-left:10px;border-left:2px solid var(--accent);color:var(--muted)}}footer{{text-align:center;margin-top:24px}}\n\
</style>\n</head>\n<body><main>{body}<footer class=\"meta\">Exported locally by Tacet — 100% offline.</footer></main></body>\n</html>\n"
    )
}

fn text(meeting: &Meeting) -> String {
    let mut out = format!("{}\n", meeting.title.trim());
    let facts = facts(meeting);
    if !facts.is_empty() {
        out.push_str(&format!("{facts}\n"));
    }
    out.push('\n');
    if let Some(notes) = meeting.notes.as_ref().filter(|n| !n.is_empty()) {
        // The Markdown without its marks.
        for line in notes.to_markdown().lines() {
            let line = line.trim_start_matches("## ").replace("**", "");
            let line = line.replace("- [ ] ", "- ").replace("- [x] ", "- (done) ");
            out.push_str(&line);
            out.push('\n');
        }
        out.push('\n');
    }
    if !meeting.bookmarks.is_empty() {
        out.push_str("Pinned moments\n\n");
        for b in &meeting.bookmarks {
            let label = if b.note.is_empty() { "Pinned moment" } else { b.note.as_str() };
            out.push_str(&format!("- [{}] {label}\n", clock(b.start)));
        }
        out.push('\n');
    }
    if !meeting.transcript.is_empty() {
        if meeting.notes.as_ref().map(|n| !n.is_empty()).unwrap_or(false) {
            out.push_str("Transcript\n\n");
        }
        for p in meeting.transcript.paragraphs(2.0) {
            out.push_str(&format!("[{}] {}: {}\n", clock(p.start), p.name, p.text));
            if let Some(translation) = p.translation.as_deref().filter(|t| !t.is_empty()) {
                out.push_str(&format!("        ({translation})\n"));
            }
        }
    }
    out.trim_end().to_string() + "\n"
}

/// Ready-to-send follow-up email summarising the meeting, decisions, and next steps.
fn follow_up_email(meeting: &Meeting) -> String {
    let title = meeting.title.trim();
    let mut out = format!("Subject: Follow-up: {title}\n\nHi everyone,\n\n");
    let facts = facts(meeting);
    if !facts.is_empty() {
        out.push_str(&format!("Thanks for joining \"{title}\" ({facts}). Here is a quick recap:\n\n"));
    } else {
        out.push_str(&format!("Thanks for joining \"{title}\". Here is a quick recap:\n\n"));
    }
    if let Some(notes) = meeting.notes.as_ref().filter(|n| !n.is_empty()) {
        if !notes.summary.trim().is_empty() {
            out.push_str(&format!("{}\n\n", notes.summary.trim()));
        }
        if !notes.decisions.is_empty() {
            out.push_str("Decisions:\n");
            for d in &notes.decisions {
                out.push_str(&format!("- {d}\n"));
            }
            out.push('\n');
        }
        if !notes.action_items.is_empty() {
            out.push_str("Next steps:\n");
            for a in &notes.action_items {
                let status = if a.done { "[done] " } else { "" };
                out.push_str(&format!("- {status}{}", a.task));
                match (&a.owner, &a.due) {
                    (Some(o), Some(d)) => out.push_str(&format!(" ({o}, due {d})")),
                    (Some(o), None) => out.push_str(&format!(" ({o})")),
                    (None, Some(d)) => out.push_str(&format!(" (due {d})")),
                    (None, None) => {}
                }
                out.push('\n');
            }
            out.push('\n');
        }
        if !notes.questions.is_empty() {
            out.push_str("Open questions:\n");
            for q in &notes.questions {
                out.push_str(&format!("- {q}\n"));
            }
            out.push('\n');
        }
        if notes.decisions.is_empty() && notes.action_items.is_empty() && !notes.key_points.is_empty() {
            out.push_str("Key points:\n");
            for p in &notes.key_points {
                out.push_str(&format!("- {p}\n"));
            }
            out.push('\n');
        }
    } else if !meeting.transcript.is_empty() {
        out.push_str("Highlights from the transcript:\n");
        for p in meeting.transcript.paragraphs(2.0).into_iter().take(5) {
            out.push_str(&format!("- {}: {}\n", p.name, p.text));
        }
        out.push('\n');
    }
    if !meeting.bookmarks.is_empty() {
        out.push_str("Pinned moments:\n");
        for b in &meeting.bookmarks {
            let label = if b.note.is_empty() { "Pinned moment" } else { b.note.as_str() };
            out.push_str(&format!("- [{}] {label}\n", clock(b.start)));
        }
        out.push('\n');
    }
    out.push_str("Best,\n");
    out
}

/// Concise chat-ready recap for Slack, Teams, or Discord.
fn slack_recap(meeting: &Meeting) -> String {
    let title = meeting.title.trim();
    let mut out = format!("*{title}*\n");
    let facts = facts(meeting);
    if !facts.is_empty() {
        out.push_str(&format!("_{facts}_\n"));
    }
    out.push('\n');
    if let Some(notes) = meeting.notes.as_ref().filter(|n| !n.is_empty()) {
        if !notes.summary.trim().is_empty() {
            out.push_str(&format!("*Summary*\n{}\n\n", notes.summary.trim()));
        }
        if !notes.decisions.is_empty() {
            out.push_str("*Decisions*\n");
            for d in &notes.decisions {
                out.push_str(&format!("• {d}\n"));
            }
            out.push('\n');
        }
        if !notes.action_items.is_empty() {
            out.push_str("*Action items*\n");
            for a in &notes.action_items {
                let mark = if a.done { "[x]" } else { "[ ]" };
                out.push_str(&format!("• {mark} {}", a.task));
                match (&a.owner, &a.due) {
                    (Some(o), Some(d)) => out.push_str(&format!(" — *{o}* ({d})")),
                    (Some(o), None) => out.push_str(&format!(" — *{o}*")),
                    (None, Some(d)) => out.push_str(&format!(" — {d}")),
                    (None, None) => {}
                }
                out.push('\n');
            }
            out.push('\n');
        }
        if !notes.questions.is_empty() {
            out.push_str("*Open questions*\n");
            for q in &notes.questions {
                out.push_str(&format!("• {q}\n"));
            }
            out.push('\n');
        }
    } else if !meeting.transcript.is_empty() {
        out.push_str("*Transcript excerpt*\n");
        for p in meeting.transcript.paragraphs(2.0).into_iter().take(5) {
            out.push_str(&format!("• *{}*: {}\n", p.name, p.text));
        }
    }
    if !meeting.bookmarks.is_empty() {
        out.push_str("\n*Pinned moments*\n");
        for b in &meeting.bookmarks {
            let label = if b.note.is_empty() { "Pinned moment" } else { b.note.as_str() };
            out.push_str(&format!("• [{}] {label}\n", clock(b.start)));
        }
    }
    out.trim_end().to_string() + "\n"
}

/// One subtitle.
#[derive(Clone, Debug, PartialEq)]
pub struct Cue {
    pub start: f64,
    pub end: f64,
    pub speaker: String,
    pub text: String,
}

/// The longest subtitle: two lines of the usual width, and no more than this long on screen.
const CUE_CHARS: usize = 84;
const CUE_SECONDS: f64 = 7.0;

/// The transcript as subtitles: no cue too long to read, cut between words, timed by the
/// words where their times are known.
pub fn cues(transcript: &Transcript) -> Vec<Cue> {
    let mut out: Vec<Cue> = Vec::new();
    for segment in &transcript.segments {
        if segment.text.trim().is_empty() {
            continue;
        }
        let speaker = transcript.speaker_name(&segment.speaker).to_string();
        // (word, start, end): from the recogniser's timings, or spread evenly over the
        // utterance by length when there are none.
        let timed: Vec<(String, f64, f64)> = if !segment.words.is_empty() {
            segment.words.iter().map(|w| (w.text.clone(), w.start, w.end)).collect()
        } else {
            let words: Vec<&str> = segment.text.split_whitespace().collect();
            let total: usize = words.iter().map(|w| w.chars().count() + 1).sum();
            let span = (segment.end - segment.start).max(0.0);
            let mut at = 0usize;
            words
                .iter()
                .map(|w| {
                    let from = segment.start + span * at as f64 / total.max(1) as f64;
                    at += w.chars().count() + 1;
                    (w.to_string(), from, segment.start + span * at as f64 / total.max(1) as f64)
                })
                .collect()
        };
        let mut current: Option<Cue> = None;
        for (word, start, end) in timed {
            let fits = current
                .as_ref()
                .map(|c| c.text.chars().count() + 1 + word.chars().count() <= CUE_CHARS && end - c.start <= CUE_SECONDS)
                .unwrap_or(false);
            if fits {
                let cue = current.as_mut().expect("checked");
                cue.text.push(' ');
                cue.text.push_str(&word);
                cue.end = end.max(cue.end);
            } else {
                out.extend(current.take());
                current = Some(Cue { start, end: end.max(start), speaker: speaker.clone(), text: word });
            }
        }
        if let Some(mut last) = current {
            // The last words stay on screen until the utterance is over.
            last.end = last.end.max(segment.end.min(last.start + CUE_SECONDS));
            out.push(last);
        }
    }
    // Nothing flashes by too fast to read.
    for cue in out.iter_mut() {
        if cue.end - cue.start < 0.4 {
            cue.end = cue.start + 0.4;
        }
    }
    out
}

fn stamp(seconds: f64, separator: char) -> String {
    let millis = (seconds.max(0.0) * 1000.0).round() as u64;
    format!("{:02}:{:02}:{:02}{separator}{:03}", millis / 3_600_000, (millis / 60_000) % 60, (millis / 1000) % 60, millis % 1000)
}

fn srt(transcript: &Transcript) -> String {
    let several = transcript.speakers.len() > 1;
    let mut out = String::new();
    let mut previous = String::new();
    for (i, cue) in cues(transcript).iter().enumerate() {
        out.push_str(&format!("{}\n{} --> {}\n", i + 1, stamp(cue.start, ','), stamp(cue.end, ',')));
        // The name is given where the speaker changes.
        if several && cue.speaker != previous {
            out.push_str(&format!("{}: ", cue.speaker));
        }
        previous = cue.speaker.clone();
        out.push_str(&cue.text);
        out.push_str("\n\n");
    }
    out
}

fn vtt(transcript: &Transcript) -> String {
    let mut out = String::from("WEBVTT\n\n");
    for cue in cues(transcript) {
        // In WebVTT these three characters have a meaning of their own.
        let safe = |t: &str| t.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;");
        out.push_str(&format!(
            "{} --> {}\n<v {}>{}\n\n",
            stamp(cue.start, '.'),
            stamp(cue.end, '.'),
            safe(&cue.speaker).replace('\n', " "),
            safe(&cue.text)
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::notes::{ActionItem, Notes};
    use crate::transcribe::Word;
    use crate::transcript::{Channel, Segment, ME};

    fn meeting() -> Meeting {
        let mut transcript = Transcript::new();
        transcript.ensure_speaker(ME, "Sam");
        transcript.ensure_speaker("s1", "Anna");
        transcript.add(Segment {
            id: 0,
            channel: Channel::Them,
            speaker: "s1".into(),
            start: 1.0,
            end: 4.0,
            text: "Is the budget <final> & agreed?".into(),
            words: vec![
                Word { text: "Is".into(), start: 1.0, end: 1.2 },
                Word { text: "the".into(), start: 1.2, end: 1.4 },
                Word { text: "budget".into(), start: 1.4, end: 2.0 },
                Word { text: "<final>".into(), start: 2.1, end: 2.6 },
                Word { text: "&".into(), start: 2.7, end: 2.8 },
                Word { text: "agreed?".into(), start: 2.9, end: 3.6 },
            ],
            language: Some("en".into()),
            translation: Some("Ist das Budget endgültig?".into()),
        });
        transcript.add(Segment {
            id: 0,
            channel: Channel::Me,
            speaker: ME.into(),
            start: 3661.5,
            end: 3668.0,
            text: "Yes, I will send the numbers by Friday.".into(),
            words: Vec::new(),
            language: None,
            translation: None,
        });
        Meeting {
            id: "20261210-093207".into(),
            title: "Budget: Q1/Q2 \"review\"?".into(),
            started: "2026-12-10T09:32:07+01:00".into(),
            seconds: 3670.0,
            app: Some("Zoom".into()),
            transcript,
            notes: Some(Notes {
                summary: "The budget was agreed.".into(),
                action_items: vec![ActionItem { task: "Send the numbers".into(), owner: Some("Sam".into()), due: Some("Friday".into()), done: false }],
                ..Default::default()
            }),
            ..Default::default()
        }
    }

    #[test]
    fn a_meeting_reads_well_as_a_document() {
        let m = meeting();
        let md = export(&m, ExportFormat::Markdown).unwrap();
        assert!(md.starts_with("# Budget: Q1/Q2 \"review\"?\n\n10 December 2026, 09:32 · 1 h 01 min · Zoom\n\n**Participants:** Sam, Anna\n\n## Summary\n\nThe budget was agreed.\n"), "{md}");
        assert!(md.contains("- [ ] Send the numbers — **Sam**, Friday\n"));
        assert!(md.contains("## Talk time\n\n| Speaker | Time | Share | Words a minute |"));
        assert!(md.contains("| Sam | 0:06 | 68% | 74 |"), "{md}");
        assert!(md.contains("**[0:01] Anna:** Is the budget <final> & agreed?\n\n> Ist das Budget endgültig?\n\n"));
        assert!(md.ends_with("**[1:01:01] Sam:** Yes, I will send the numbers by Friday.\n"));

        let txt = export(&m, ExportFormat::Text).unwrap();
        assert!(txt.starts_with("Budget: Q1/Q2 \"review\"?\n10 December 2026, 09:32 · 1 h 01 min · Zoom\n\nSummary\n\nThe budget was agreed.\n"), "{txt}");
        assert!(txt.contains("- Send the numbers — Sam, Friday\n"));
        assert!(txt.contains("\nTranscript\n\n[0:01] Anna: Is the budget <final> & agreed?\n        (Ist das Budget endgültig?)\n"));
        assert!(!txt.contains("**") && !txt.contains("##"));

        // The whole meeting comes back from its JSON.
        let json = export(&m, ExportFormat::Json).unwrap();
        assert_eq!(serde_json::from_str::<Meeting>(&json).unwrap(), m);

        // Without notes or speakers there is still a document.
        let bare = Meeting { title: "Empty".into(), ..Default::default() };
        assert_eq!(export(&bare, ExportFormat::Markdown).unwrap(), "# Empty\n");
        assert!(export(&bare, ExportFormat::Srt).is_err());
    }

    #[test]
    fn subtitles_follow_the_words() {
        let m = meeting();
        let srt = export(&m, ExportFormat::Srt).unwrap();
        assert_eq!(
            srt,
            "1\n00:00:01,000 --> 00:00:04,000\nAnna: Is the budget <final> & agreed?\n\n\
             2\n01:01:01,500 --> 01:01:08,000\nSam: Yes, I will send the numbers by Friday.\n\n"
        );
        let vtt = export(&m, ExportFormat::Vtt).unwrap();
        assert_eq!(
            vtt,
            "WEBVTT\n\n00:00:01.000 --> 00:00:04.000\n<v Anna>Is the budget &lt;final&gt; &amp; agreed?\n\n\
             01:01:01.500 --> 01:01:08.000\n<v Sam>Yes, I will send the numbers by Friday.\n\n"
        );
    }

    #[test]
    fn long_utterances_become_several_subtitles() {
        let mut transcript = Transcript::new();
        transcript.ensure_speaker("s1", "Anna");
        let words: Vec<Word> = (0..60)
            .map(|i| Word { text: format!("word{i:02}"), start: 10.0 + i as f64 * 0.4, end: 10.0 + i as f64 * 0.4 + 0.3 })
            .collect();
        let text = words.iter().map(|w| w.text.clone()).collect::<Vec<_>>().join(" ");
        transcript.add(Segment { id: 0, channel: Channel::Them, speaker: "s1".into(), start: 10.0, end: 34.0, text: text.clone(), words, language: None, translation: None });
        // The same utterance without word timings.
        transcript.add(Segment { id: 0, channel: Channel::Them, speaker: "s1".into(), start: 40.0, end: 64.0, text: text.clone(), words: Vec::new(), language: None, translation: None });
        let cues = cues(&transcript);
        assert!(cues.len() >= 8, "{}", cues.len());
        for cue in &cues {
            assert!(cue.text.chars().count() <= CUE_CHARS, "{}", cue.text);
            assert!(cue.end - cue.start <= CUE_SECONDS + 1e-6 && cue.end > cue.start);
        }
        for pair in cues.windows(2) {
            assert!(pair[1].start >= pair[0].start);
        }
        // Every word is there once, in order, for both utterances.
        let all: Vec<String> = cues.iter().flat_map(|c| c.text.split_whitespace().map(str::to_string).collect::<Vec<_>>()).collect();
        let expected: Vec<String> = text.split_whitespace().chain(text.split_whitespace()).map(str::to_string).collect();
        assert_eq!(all, expected);
        // With timings, a cue starts when its first word is said.
        assert!((cues[0].start - 10.0).abs() < 1e-9);
        assert!((cues[1].start - (10.0 + cues[0].text.split_whitespace().count() as f64 * 0.4)).abs() < 1e-9);
        // Without, the words are spread over the utterance.
        let second: Vec<&Cue> = cues.iter().filter(|c| c.start >= 40.0).collect();
        assert!((second[0].start - 40.0).abs() < 1e-9 && second.last().unwrap().end <= 64.0 + 1e-9);
    }

    #[test]
    fn names_and_file_names() {
        assert_eq!(ExportFormat::from_name(".SRT"), Some(ExportFormat::Srt));
        assert_eq!(ExportFormat::from_name("markdown"), Some(ExportFormat::Markdown));
        assert_eq!(ExportFormat::from_name("docx"), None);
        for format in ExportFormat::ALL {
            assert_eq!(ExportFormat::from_name(format.extension()), Some(format));
        }
        let m = meeting();
        assert_eq!(file_name(&m, ExportFormat::Markdown), "Budget Q1 Q2 review.md");
        let unnamed = Meeting { id: "x1".into(), title: " ../.. ".into(), ..Default::default() };
        assert_eq!(file_name(&unnamed, ExportFormat::Vtt), "meeting x1.vtt");
        for reserved in ["CON", "nul", "PRN", "AUX", "COM1", "lpt9"] {
            let m = Meeting { id: "r1".into(), title: reserved.into(), ..Default::default() };
            assert_eq!(file_name(&m, ExportFormat::Html), "meeting r1.html");
        }
        let unicode = Meeting { id: "u1".into(), title: "日本語 ミーティング 🎙️ Q4".into(), ..Default::default() };
        assert_eq!(file_name(&unicode, ExportFormat::Markdown), "日本語 ミーティング 🎙️ Q4.md");
        assert_eq!(length(40.0), "40 s");
        assert_eq!(length(1440.0), "24 min");
        assert_eq!(length(3900.0), "1 h 05 min");
        assert_eq!(stamp(3661.5, ','), "01:01:01,500");
        assert_eq!(ExportFormat::from_name("email"), Some(ExportFormat::Email));
        assert_eq!(ExportFormat::from_name("slack"), Some(ExportFormat::Slack));
    }

    #[test]
    fn email_and_slack_recaps_summarise_decisions_and_actions() {
        let m = meeting();
        let email = export(&m, ExportFormat::Email).unwrap();
        assert!(email.starts_with("Subject: Follow-up: Budget: Q1/Q2 \"review\"?\n"), "{email}");
        assert!(email.contains("The budget was agreed."), "{email}");
        assert!(email.contains("- Send the numbers (Sam, due Friday)"), "{email}");

        let slack = export(&m, ExportFormat::Slack).unwrap();
        assert!(slack.starts_with("*Budget: Q1/Q2 \"review\"?*\n"), "{slack}");
        assert!(slack.contains("*Action items*\n• [ ] Send the numbers — *Sam* (Friday)"), "{slack}");

        let html = export(&m, ExportFormat::Html).unwrap();
        assert!(html.contains("<!doctype html>"));
        assert!(html.contains("Budget: Q1/Q2 &quot;review&quot;?"));
        assert!(html.contains("&lt;final&gt; &amp; agreed?"));
        assert!(html.contains("Send the numbers"));
    }
}
