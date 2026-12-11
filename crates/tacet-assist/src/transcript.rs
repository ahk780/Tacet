//! The transcript of a meeting: who said what, and when.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::transcribe::Word;

/// Which stream of a call a piece of speech came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Channel {
    /// The user's own microphone.
    Me,
    /// What the other people in the call said (the computer's sound output).
    Them,
    /// A recording that was brought in afterwards.
    File,
}

/// The key of the person using Tacet.
pub const ME: &str = "me";

/// Someone who speaks in a meeting. Segments refer to speakers by `key`, so a speaker can be
/// renamed in one place.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Speaker {
    pub key: String,
    pub name: String,
}

/// One utterance.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Segment {
    pub id: u64,
    pub channel: Channel,
    /// Key of the speaker.
    pub speaker: String,
    /// Seconds from the start of the meeting.
    pub start: f64,
    pub end: f64,
    pub text: String,
    /// Word timings in seconds from the start of the meeting; may be empty.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub words: Vec<Word>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    /// The text in the user's chosen language, when translation is on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub translation: Option<String>,
}

/// Consecutive utterances of one speaker, joined for reading.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Paragraph {
    pub speaker: String,
    pub name: String,
    pub start: f64,
    pub end: f64,
    pub text: String,
    pub translation: Option<String>,
    pub segments: Vec<u64>,
}

/// How much one speaker talked.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TalkShare {
    pub speaker: String,
    pub name: String,
    pub seconds: f64,
    /// Share of all speech, 0..1.
    pub share: f64,
    pub words: usize,
    /// Words per minute while speaking.
    pub pace: f64,
    /// The longest stretch of uninterrupted speech, in seconds.
    pub longest_monologue: f64,
    /// Spoken filler words/phrases ("um", "uh", "you know", "basically", …).
    #[serde(default)]
    pub fillers: usize,
    /// Questions asked by this speaker.
    #[serde(default)]
    pub questions: usize,
}

/// A place in the transcript where a search matched.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Hit {
    pub segment: u64,
    pub start: f64,
    pub speaker: String,
    /// The text around the match.
    pub excerpt: String,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Transcript {
    #[serde(default)]
    pub speakers: Vec<Speaker>,
    #[serde(default)]
    pub segments: Vec<Segment>,
    #[serde(default)]
    next_id: u64,
}

impl Transcript {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_empty(&self) -> bool {
        self.segments.is_empty()
    }

    /// Seconds from the start to the end of the last utterance.
    pub fn duration(&self) -> f64 {
        self.segments.iter().map(|s| s.end).fold(0.0, f64::max)
    }

    pub fn word_count(&self) -> usize {
        self.segments.iter().map(|s| count_words(&s.text)).sum()
    }

    /// Make sure a speaker exists; returns its key.
    pub fn ensure_speaker(&mut self, key: &str, name: &str) -> String {
        if !self.speakers.iter().any(|s| s.key == key) {
            self.speakers.push(Speaker { key: key.to_string(), name: name.to_string() });
        }
        key.to_string()
    }

    /// The name shown for a speaker.
    pub fn speaker_name<'a>(&'a self, key: &'a str) -> &'a str {
        self.speakers.iter().find(|s| s.key == key).map(|s| s.name.as_str()).unwrap_or(key)
    }

    /// Give a speaker a new name. Returns false when there is no such speaker.
    pub fn rename_speaker(&mut self, key: &str, name: &str) -> bool {
        let name = name.trim();
        if name.is_empty() {
            return false;
        }
        match self.speakers.iter_mut().find(|s| s.key == key) {
            Some(speaker) => {
                speaker.name = name.to_string();
                true
            }
            None => false,
        }
    }

    /// Everything `from` said becomes `into`'s, and `from` disappears. For when one person was
    /// mistaken for two.
    pub fn merge_speakers(&mut self, from: &str, into: &str) -> bool {
        if from == into
            || !self.speakers.iter().any(|s| s.key == from)
            || !self.speakers.iter().any(|s| s.key == into)
        {
            return false;
        }
        for segment in &mut self.segments {
            if segment.speaker == from {
                segment.speaker = into.to_string();
            }
        }
        self.speakers.retain(|s| s.key != from);
        true
    }

    /// Add an utterance, keeping the transcript in order of time. The segment's id is assigned
    /// here and returned.
    pub fn add(&mut self, mut segment: Segment) -> u64 {
        self.next_id = self.next_id.max(self.segments.iter().map(|s| s.id + 1).max().unwrap_or(0));
        segment.id = self.next_id;
        self.next_id += 1;
        let id = segment.id;
        let at = self.segments.partition_point(|s| s.start <= segment.start);
        self.segments.insert(at, segment);
        id
    }

    pub fn segment_mut(&mut self, id: u64) -> Option<&mut Segment> {
        self.segments.iter_mut().find(|s| s.id == id)
    }

    /// Speakers that no utterance refers to any more are dropped.
    pub fn drop_unused_speakers(&mut self) {
        let used: std::collections::HashSet<&str> = self.segments.iter().map(|s| s.speaker.as_str()).collect();
        let used: std::collections::HashSet<String> = used.into_iter().map(|s| s.to_string()).collect();
        self.speakers.retain(|s| used.contains(&s.key));
    }

    /// The transcript as paragraphs: consecutive utterances of one speaker are joined while the
    /// pause between them is at most `max_gap` seconds and the paragraph stays readable.
    pub fn paragraphs(&self, max_gap: f64) -> Vec<Paragraph> {
        const MAX_CHARS: usize = 900;
        let mut out: Vec<Paragraph> = Vec::new();
        for segment in &self.segments {
            if segment.text.trim().is_empty() {
                continue;
            }
            if let Some(last) = out.last_mut() {
                if last.speaker == segment.speaker
                    && segment.start - last.end <= max_gap
                    && last.text.len() + segment.text.len() < MAX_CHARS
                {
                    last.text.push(' ');
                    last.text.push_str(segment.text.trim());
                    match (&mut last.translation, &segment.translation) {
                        (Some(a), Some(b)) => {
                            a.push(' ');
                            a.push_str(b.trim());
                        }
                        (None, Some(b)) => last.translation = Some(b.trim().to_string()),
                        _ => {}
                    }
                    last.end = last.end.max(segment.end);
                    last.segments.push(segment.id);
                    continue;
                }
            }
            out.push(Paragraph {
                speaker: segment.speaker.clone(),
                name: self.speaker_name(&segment.speaker).to_string(),
                start: segment.start,
                end: segment.end,
                text: segment.text.trim().to_string(),
                translation: segment.translation.as_ref().map(|t| t.trim().to_string()),
                segments: vec![segment.id],
            });
        }
        out
    }

    /// How much each speaker talked, the most talkative first.
    pub fn talk_time(&self) -> Vec<TalkShare> {
        struct Tally {
            seconds: f64,
            words: usize,
            longest: f64,
            fillers: usize,
            questions: usize,
        }
        let mut tallies: HashMap<&str, Tally> = HashMap::new();
        let mut order: Vec<&str> = Vec::new();
        for segment in &self.segments {
            let tally = tallies.entry(segment.speaker.as_str()).or_insert_with(|| {
                order.push(segment.speaker.as_str());
                Tally { seconds: 0.0, words: 0, longest: 0.0, fillers: 0, questions: 0 }
            });
            tally.seconds += (segment.end - segment.start).max(0.0);
            tally.words += count_words(&segment.text);
            tally.fillers += count_fillers(&segment.text);
            tally.questions += count_questions(&segment.text);
        }
        for paragraph in self.paragraphs(2.0) {
            if let Some(tally) = tallies.get_mut(paragraph.speaker.as_str()) {
                tally.longest = tally.longest.max(paragraph.end - paragraph.start);
            }
        }
        let total: f64 = tallies.values().map(|t| t.seconds).sum();
        let mut out: Vec<TalkShare> = order
            .into_iter()
            .map(|key| {
                let t = &tallies[key];
                TalkShare {
                    speaker: key.to_string(),
                    name: self.speaker_name(key).to_string(),
                    seconds: t.seconds,
                    share: if total > 0.0 { t.seconds / total } else { 0.0 },
                    words: t.words,
                    pace: if t.seconds >= 5.0 { t.words as f64 / (t.seconds / 60.0) } else { 0.0 },
                    longest_monologue: t.longest,
                    fillers: t.fillers,
                    questions: t.questions,
                }
            })
            .collect();
        out.sort_by(|a, b| b.seconds.total_cmp(&a.seconds));
        out
    }

    /// The transcript as plain text, one paragraph per line: `[12:34] Name: text`.
    pub fn to_text(&self, with_times: bool) -> String {
        let mut out = String::new();
        for p in self.paragraphs(2.0) {
            if with_times {
                out.push_str(&format!("[{}] ", clock(p.start)));
            }
            out.push_str(&p.name);
            out.push_str(": ");
            out.push_str(&p.text);
            out.push('\n');
        }
        out
    }

    /// Find utterances containing every word of `query` (case is ignored).
    pub fn search(&self, query: &str) -> Vec<Hit> {
        let needles: Vec<String> = query.split_whitespace().map(|w| w.to_lowercase()).collect();
        if needles.is_empty() {
            return Vec::new();
        }
        let mut hits = Vec::new();
        for segment in &self.segments {
            let mut haystack = segment.text.to_lowercase();
            if let Some(t) = &segment.translation {
                haystack.push('\n');
                haystack.push_str(&t.to_lowercase());
            }
            if needles.iter().all(|n| haystack.contains(n.as_str())) {
                hits.push(Hit {
                    segment: segment.id,
                    start: segment.start,
                    speaker: self.speaker_name(&segment.speaker).to_string(),
                    excerpt: excerpt(&segment.text, &needles[0], 160),
                });
            }
        }
        hits
    }
}

/// Words in a piece of text. Scripts written without spaces count one word per character,
/// which is the usual convention.
pub fn count_words(text: &str) -> usize {
    let mut count = 0;
    for piece in text.split_whitespace() {
        let wide = piece.chars().filter(|c| matches!(*c as u32, 0x2E80..=0x9FFF | 0xAC00..=0xD7AF)).count();
        if wide > 0 {
            count += wide;
        } else if piece.chars().any(|c| c.is_alphanumeric()) {
            count += 1;
        }
    }
    count
}

/// Count spoken filler words and phrases ("um", "uh", "you know", "I mean", "basically",
/// comma-isolated "like", …) on word boundaries so normal words like "umbrella" or "I like it"
/// are never miscounted.
pub fn count_fillers(text: &str) -> usize {
    let mut count = 0usize;
    let tokens: Vec<(&str, String)> = text
        .split_whitespace()
        .map(|raw| {
            let clean: String = raw
                .to_lowercase()
                .trim_matches(|c: char| !(c.is_alphanumeric() || c == '\''))
                .to_string();
            (raw, clean)
        })
        .filter(|(_, c)| !c.is_empty())
        .collect();
    let mut i = 0;
    while i < tokens.len() {
        let (raw, ref w) = tokens[i];
        let next = tokens.get(i + 1).map(|(_, s)| s.as_str());
        if matches!((w.as_str(), next), ("you", Some("know")) | ("i", Some("mean")) | ("sort", Some("of")) | ("kind", Some("of"))) {
            count += 1;
            i += 2;
            continue;
        }
        if matches!(
            w.as_str(),
            "um" | "uh" | "uhm" | "umm" | "uhh" | "erm" | "hmm" | "basically" | "literally" | "actually"
        ) {
            count += 1;
        } else if w == "like" {
            // Only count "like" as a filler when set off by a comma/pause (e.g. "and, like, ...")
            // or immediately repeated ("like like").
            let prev_comma = i > 0 && tokens[i - 1].0.ends_with(',');
            let self_comma = raw.ends_with(',');
            if (prev_comma && self_comma) || next == Some("like") {
                count += 1;
            }
        }
        i += 1;
    }
    count
}

/// Count questions asked in a segment (`?` or `？`).
pub fn count_questions(text: &str) -> usize {
    text.chars().filter(|&c| c == '?' || c == '？').count()
}

/// A time as `m:ss`, or `h:mm:ss` from one hour on.
pub fn clock(seconds: f64) -> String {
    let total = seconds.max(0.0).floor() as u64;
    let (h, m, s) = (total / 3600, (total / 60) % 60, total % 60);
    if h > 0 {
        format!("{h}:{m:02}:{s:02}")
    } else {
        format!("{m}:{s:02}")
    }
}

/// Up to `width` characters of `text` around the first occurrence of `needle`.
pub(crate) fn excerpt(text: &str, needle: &str, width: usize) -> String {
    let chars: Vec<char> = text.chars().collect();
    if chars.len() <= width {
        return text.to_string();
    }
    let lower: Vec<char> = text.to_lowercase().chars().collect();
    let needle: Vec<char> = needle.chars().collect();
    let at = if lower.len() == chars.len() && !needle.is_empty() {
        lower.windows(needle.len()).position(|w| w == needle.as_slice()).unwrap_or(0)
    } else {
        0
    };
    let start = at.saturating_sub(width / 3);
    let end = (start + width).min(chars.len());
    let mut out = String::new();
    if start > 0 {
        out.push('…');
    }
    out.extend(&chars[start..end]);
    if end < chars.len() {
        out.push('…');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seg(speaker: &str, start: f64, end: f64, text: &str) -> Segment {
        Segment {
            id: 0,
            channel: if speaker == ME { Channel::Me } else { Channel::Them },
            speaker: speaker.to_string(),
            start,
            end,
            text: text.to_string(),
            words: Vec::new(),
            language: None,
            translation: None,
        }
    }

    fn sample() -> Transcript {
        let mut t = Transcript::new();
        t.ensure_speaker(ME, "Me");
        t.ensure_speaker("s1", "Speaker 1");
        t.add(seg("s1", 10.0, 14.0, "We should ship the beta on Friday."));
        t.add(seg(ME, 0.0, 4.0, "Good morning everyone."));
        t.add(seg(ME, 4.5, 8.0, "Let us start with the release plan."));
        t.add(seg("s1", 14.4, 16.0, "Does that work?"));
        t.add(seg(ME, 17.0, 18.0, "Yes."));
        t
    }

    #[test]
    fn utterances_are_kept_in_order_and_get_ids() {
        let t = sample();
        let starts: Vec<f64> = t.segments.iter().map(|s| s.start).collect();
        assert_eq!(starts, [0.0, 4.5, 10.0, 14.4, 17.0]);
        let mut ids: Vec<u64> = t.segments.iter().map(|s| s.id).collect();
        ids.sort();
        ids.dedup();
        assert_eq!(ids.len(), 5);
    }

    #[test]
    fn paragraphs_join_one_speakers_utterances() {
        let t = sample();
        let p = t.paragraphs(2.0);
        assert_eq!(p.len(), 3);
        assert_eq!(p[0].text, "Good morning everyone. Let us start with the release plan.");
        assert_eq!(p[0].name, "Me");
        assert_eq!(p[1].segments.len(), 2);
        assert_eq!(p[2].text, "Yes.");
        // With no joining allowed every utterance stands alone.
        assert_eq!(t.paragraphs(0.0).len(), 5);
    }

    #[test]
    fn talk_time_adds_up() {
        let t = sample();
        let shares = t.talk_time();
        assert_eq!(shares.len(), 2);
        assert_eq!(shares[0].speaker, ME);
        assert!((shares[0].seconds - 8.5).abs() < 1e-9);
        assert!((shares[1].seconds - 5.6).abs() < 1e-9);
        assert!((shares.iter().map(|s| s.share).sum::<f64>() - 1.0).abs() < 1e-9);
        assert_eq!(shares[0].words, 11);
        assert!((shares[0].longest_monologue - 8.0).abs() < 1e-9);
        assert_eq!(shares[1].questions, 1);
        assert_eq!(count_fillers("Um, you know, I like coffee and, like, basically um it works."), 5);
        assert_eq!(count_fillers("I like umbrellas and human speech."), 0);
        assert_eq!(count_questions("Does that work? Really?"), 2);
    }

    #[test]
    fn renaming_and_merging_speakers() {
        let mut t = sample();
        assert!(t.rename_speaker("s1", "Dana"));
        assert!(!t.rename_speaker("nobody", "X"));
        assert!(!t.rename_speaker("s1", "  "));
        assert!(t.to_text(true).contains("[0:10] Dana: We should ship the beta on Friday. Does that work?"));
        t.ensure_speaker("s2", "Speaker 2");
        t.add(seg("s2", 20.0, 21.0, "Me too."));
        assert!(t.merge_speakers("s2", "s1"));
        assert!(t.speakers.iter().all(|s| s.key != "s2"));
        assert_eq!(t.segments.last().unwrap().speaker, "s1");
        assert!(!t.merge_speakers("s1", "s1"));
    }

    #[test]
    fn search_finds_all_words_in_any_case() {
        let t = sample();
        let hits = t.search("BETA friday");
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].speaker, "Speaker 1");
        assert!(t.search("beta monday").is_empty());
        assert!(t.search("   ").is_empty());
    }

    #[test]
    fn clock_and_word_count() {
        assert_eq!(clock(0.0), "0:00");
        assert_eq!(clock(75.9), "1:15");
        assert_eq!(clock(3725.0), "1:02:05");
        assert_eq!(count_words("Hello, world — it's 9 o'clock."), 5);
        assert_eq!(count_words("你好 世界"), 4);
    }

    #[test]
    fn it_survives_a_round_trip_through_json() {
        let t = sample();
        let json = serde_json::to_string(&t).unwrap();
        let back: Transcript = serde_json::from_str(&json).unwrap();
        assert_eq!(t, back);
    }
}
