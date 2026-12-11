//! Translation, done by the language model the user has connected.
//!
//! Three uses: a whole transcript after the meeting, each line as it is said (so that captions
//! can be read in another language while the call goes on), and single sentences for the
//! spoken interpreter.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;
use std::thread::JoinHandle;

use anyhow::{bail, Result};
use serde::Serialize;
use serde_json::{json, Map, Value};

use crate::llm::{estimate_tokens, Llm, Message, Want};
use crate::transcript::Transcript;

/// A language and its two-letter code.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct Language {
    pub code: &'static str,
    pub name: &'static str,
}

/// The languages offered. A language model can be asked for others by name.
pub const LANGUAGES: &[Language] = &[
    Language { code: "ar", name: "Arabic" },
    Language { code: "bg", name: "Bulgarian" },
    Language { code: "bn", name: "Bengali" },
    Language { code: "ca", name: "Catalan" },
    Language { code: "cs", name: "Czech" },
    Language { code: "da", name: "Danish" },
    Language { code: "de", name: "German" },
    Language { code: "el", name: "Greek" },
    Language { code: "en", name: "English" },
    Language { code: "es", name: "Spanish" },
    Language { code: "et", name: "Estonian" },
    Language { code: "fa", name: "Persian" },
    Language { code: "fi", name: "Finnish" },
    Language { code: "fr", name: "French" },
    Language { code: "he", name: "Hebrew" },
    Language { code: "hi", name: "Hindi" },
    Language { code: "hr", name: "Croatian" },
    Language { code: "hu", name: "Hungarian" },
    Language { code: "id", name: "Indonesian" },
    Language { code: "it", name: "Italian" },
    Language { code: "ja", name: "Japanese" },
    Language { code: "ko", name: "Korean" },
    Language { code: "lt", name: "Lithuanian" },
    Language { code: "lv", name: "Latvian" },
    Language { code: "ms", name: "Malay" },
    Language { code: "nl", name: "Dutch" },
    Language { code: "no", name: "Norwegian" },
    Language { code: "pl", name: "Polish" },
    Language { code: "pt", name: "Portuguese" },
    Language { code: "ro", name: "Romanian" },
    Language { code: "ru", name: "Russian" },
    Language { code: "sk", name: "Slovak" },
    Language { code: "sl", name: "Slovenian" },
    Language { code: "sr", name: "Serbian" },
    Language { code: "sv", name: "Swedish" },
    Language { code: "sw", name: "Swahili" },
    Language { code: "ta", name: "Tamil" },
    Language { code: "th", name: "Thai" },
    Language { code: "tl", name: "Filipino" },
    Language { code: "tr", name: "Turkish" },
    Language { code: "uk", name: "Ukrainian" },
    Language { code: "ur", name: "Urdu" },
    Language { code: "vi", name: "Vietnamese" },
    Language { code: "zh", name: "Chinese" },
];

/// The English name of a language, from its code ("pt-BR" counts as "pt"). A name is returned
/// as it is, so that callers may pass either.
pub fn language_name(code_or_name: &str) -> String {
    let wanted = code_or_name.trim();
    let base = wanted.split(['-', '_']).next().unwrap_or(wanted).to_lowercase();
    LANGUAGES
        .iter()
        .find(|l| l.code == base || l.name.eq_ignore_ascii_case(wanted))
        .map(|l| l.name.to_string())
        .unwrap_or_else(|| wanted.to_string())
}

/// Translate one piece of text and return just the translation. `before` is what was said
/// just before, for the sense of it; it is not translated.
pub fn translate_one(
    llm: &Llm,
    text: &str,
    from: Option<&str>,
    to: &str,
    before: Option<&str>,
    cancel: &AtomicBool,
) -> Result<String> {
    let text = text.trim();
    if text.is_empty() {
        return Ok(String::new());
    }
    let to = language_name(to);
    let source = from.map(|f| format!(" from {}", language_name(f))).unwrap_or_default();
    let mut system = format!(
        "You are an interpreter. Translate what the user says{source} into {to}. \
         Give the translation only: no explanations, no notes, no quotation marks. \
         Keep the meaning, the tone, the names and the numbers. \
         If it is already in {to}, repeat it unchanged."
    );
    if let Some(before) = before.map(str::trim).filter(|b| !b.is_empty()) {
        system.push_str(&format!("\nFor the sense of it only, this was said just before: \"{before}\""));
    }
    let want = Want { json: None, max_tokens: Some((estimate_tokens(text) as u32 * 3).clamp(64, 1200)) };
    let reply = llm.chat(&[Message::system(system), Message::user(text)], &want, &mut |_| {}, cancel)?;
    Ok(tidy(&reply.text))
}

/// A model asked for "the translation only" still likes to wrap it in quotation marks.
fn tidy(text: &str) -> String {
    let text = text.trim();
    let pairs = [('"', '"'), ('“', '”'), ('«', '»'), ('„', '“'), ('\'', '\'')];
    for (open, close) in pairs {
        if text.starts_with(open) && text.ends_with(close) && text.chars().count() > 2 {
            let inner = &text[open.len_utf8()..text.len() - close.len_utf8()];
            if !inner.contains(open) && !inner.contains(close) {
                return inner.trim().to_string();
            }
        }
    }
    text.to_string()
}

/// How much is sent to the model in one go.
const BATCH_TOKENS: usize = 900;
const BATCH_LINES: usize = 24;

/// Translate many pieces of text that follow one another (the lines of a conversation). The
/// answer has one translation for each piece, in the same order. `progress` is told how many
/// are done.
pub fn translate(
    llm: &Llm,
    texts: &[String],
    from: Option<&str>,
    to: &str,
    progress: &mut dyn FnMut(usize, usize),
    cancel: &AtomicBool,
) -> Result<Vec<String>> {
    let to_name = language_name(to);
    let source = from.map(|f| format!(" from {}", language_name(f))).unwrap_or_default();
    let system = format!(
        "You are a translator. You are given consecutive lines of one conversation, each beginning \
         with its number and a colon. Translate every line{source} into {to_name}. \
         Keep the meaning, the tone, the names and the numbers; add nothing and leave nothing out. \
         Answer with one JSON object and nothing else: its keys are the line numbers, its values the translations."
    );
    let mut out = vec![String::new(); texts.len()];
    let mut done = 0usize;
    progress(0, texts.len());
    let mut at = 0usize;
    while at < texts.len() {
        if cancel.load(Ordering::Relaxed) {
            bail!("Cancelled.");
        }
        // The next batch: as many lines as fit.
        let mut batch: Vec<usize> = Vec::new();
        let mut tokens = 0usize;
        while at < texts.len() && batch.len() < BATCH_LINES {
            let cost = estimate_tokens(&texts[at]) + 6;
            if !batch.is_empty() && tokens + cost > BATCH_TOKENS {
                break;
            }
            if !texts[at].trim().is_empty() {
                batch.push(at);
                tokens += cost;
            }
            at += 1;
        }
        if batch.is_empty() {
            continue;
        }
        // In the order they were said, which a JSON object would not promise to keep.
        let mut lines = String::new();
        let mut shape = Map::new();
        for (n, &index) in batch.iter().enumerate() {
            let line = texts[index].split_whitespace().collect::<Vec<_>>().join(" ");
            lines.push_str(&format!("{}: {line}\n", n + 1));
            shape.insert((n + 1).to_string(), json!({ "type": "string" }));
        }
        let keys: Vec<String> = shape.keys().cloned().collect();
        let want = Want {
            json: Some(json!({ "type": "object", "properties": shape, "required": keys })),
            max_tokens: Some((tokens as u32 * 3).clamp(200, 4000)),
        };
        let messages = [Message::system(system.clone()), Message::user(lines)];
        let answer = llm.chat_json(&messages, &want, cancel).map(|(value, _)| value);
        if cancel.load(Ordering::Relaxed) {
            bail!("Cancelled.");
        }
        let answer = match answer {
            Ok(value) => value,
            // A server that is not there will not be there for the next line either.
            Err(e) if batch.len() == 1 || e.to_string().contains("No language-model server") => return Err(e),
            Err(_) => Value::Null,
        };
        for (n, &index) in batch.iter().enumerate() {
            let translated = answer.get((n + 1).to_string()).and_then(|v| v.as_str()).map(tidy).filter(|t| !t.is_empty());
            out[index] = match translated {
                Some(t) => t,
                // The model lost this line: ask for it alone.
                None => {
                    let before = index.checked_sub(1).map(|i| texts[i].as_str());
                    translate_one(llm, &texts[index], from, to, before, cancel)?
                }
            };
            done += 1;
            progress(done, texts.len());
        }
    }
    progress(texts.len(), texts.len());
    Ok(out)
}

/// Translate every line of a transcript, storing the translation beside the original.
/// Lines already translated are left alone unless `again` is set.
pub fn translate_transcript(
    llm: &Llm,
    transcript: &mut Transcript,
    to: &str,
    again: bool,
    progress: &mut dyn FnMut(usize, usize),
    cancel: &AtomicBool,
) -> Result<usize> {
    let wanted: Vec<usize> = transcript
        .segments
        .iter()
        .enumerate()
        .filter(|(_, s)| !s.text.trim().is_empty() && (again || s.translation.is_none()))
        .map(|(i, _)| i)
        .collect();
    let texts: Vec<String> = wanted.iter().map(|&i| transcript.segments[i].text.clone()).collect();
    let translated = translate(llm, &texts, None, to, progress, cancel)?;
    for (&index, text) in wanted.iter().zip(translated) {
        transcript.segments[index].translation = Some(text);
    }
    Ok(wanted.len())
}

/// Translates lines as they are said, off to the side so that listening never waits for it.
/// When lines arrive faster than the model translates, the waiting ones go to it together.
pub struct LiveTranslator {
    sender: Option<Sender<(u64, String)>>,
    waiting: Arc<AtomicUsize>,
    stop: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
}

impl LiveTranslator {
    /// `on_done` is given the line's id and its translation, or what went wrong.
    pub fn start(
        llm: Llm,
        to: String,
        mut on_done: impl FnMut(u64, Result<String, String>) + Send + 'static,
    ) -> Result<Self> {
        let (sender, receiver): (Sender<(u64, String)>, Receiver<(u64, String)>) = mpsc::channel();
        let waiting = Arc::new(AtomicUsize::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let (count, halt) = (waiting.clone(), stop.clone());
        let worker = std::thread::Builder::new().name("tacet-translate".into()).spawn(move || {
            let mut last = String::new();
            while let Ok(first) = receiver.recv() {
                let mut batch = vec![first];
                while let Ok(more) = receiver.try_recv() {
                    batch.push(more);
                }
                if halt.load(Ordering::Relaxed) {
                    break;
                }
                let texts: Vec<String> = batch.iter().map(|b| b.1.clone()).collect();
                let result = if texts.len() == 1 {
                    let before = (!last.is_empty()).then_some(last.as_str());
                    translate_one(&llm, &texts[0], None, &to, before, &halt).map(|t| vec![t])
                } else {
                    translate(&llm, &texts, None, &to, &mut |_, _| {}, &halt)
                };
                count.fetch_sub(batch.len().min(count.load(Ordering::Relaxed)), Ordering::Relaxed);
                if halt.load(Ordering::Relaxed) {
                    break;
                }
                match result {
                    Ok(translated) => {
                        for ((id, _), text) in batch.iter().zip(translated) {
                            on_done(*id, Ok(text));
                        }
                    }
                    Err(e) => {
                        for (id, _) in &batch {
                            on_done(*id, Err(format!("{e:#}")));
                        }
                    }
                }
                last = texts.last().cloned().unwrap_or_default();
            }
        })?;
        Ok(Self { sender: Some(sender), waiting, stop, worker: Some(worker) })
    }

    /// Hand over a line. Never waits.
    pub fn push(&self, id: u64, text: &str) {
        if text.trim().is_empty() {
            return;
        }
        if let Some(sender) = &self.sender {
            self.waiting.fetch_add(1, Ordering::Relaxed);
            if sender.send((id, text.to_string())).is_err() {
                self.waiting.fetch_sub(1, Ordering::Relaxed);
            }
        }
    }

    /// Lines handed over and not yet translated.
    pub fn waiting(&self) -> usize {
        self.waiting.load(Ordering::Relaxed)
    }

    /// Finish what was handed over, then stop.
    pub fn finish(mut self) {
        self.sender = None;
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

impl Drop for LiveTranslator {
    fn drop(&mut self) {
        // Dropped without `finish`: give up what is waiting.
        if let Some(worker) = self.worker.take() {
            self.stop.store(true, Ordering::Relaxed);
            self.sender = None;
            let _ = worker.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;
    use crate::llm::mock::MockServer;
    use crate::llm::LlmApi;
    use crate::transcript::{Channel, Segment};

    /// A "model" that translates by writing in capitals, and forgets a line when told to.
    fn shouting(forget: Option<&'static str>) -> MockServer {
        MockServer::start(
            LlmApi::Ollama,
            Box::new(move |_, body| {
                let said = body["messages"][1]["content"].as_str().unwrap_or_default();
                if body.get("format").is_some() {
                    // Numbered lines in, a JSON object out.
                    let mut out = Map::new();
                    for line in said.lines() {
                        let (number, text) = line.split_once(": ").expect("a numbered line");
                        if Some(text) != forget {
                            out.insert(number.to_string(), json!(text.to_uppercase()));
                        }
                    }
                    (200, Value::Object(out).to_string())
                } else {
                    (200, format!("\"{}\"", said.to_uppercase()))
                }
            }),
        )
    }

    #[test]
    fn single_sentences_are_translated() {
        let server = shouting(None);
        let llm = Llm::new(server.settings());
        let quiet = AtomicBool::new(false);
        // The quotation marks the model put around its answer are taken off.
        assert_eq!(translate_one(&llm, " Good morning. ", Some("en"), "de", Some("Hello."), &quiet).unwrap(), "GOOD MORNING.");
        let chat = &server.chats()[0];
        let system = chat["messages"][0]["content"].as_str().unwrap();
        assert!(system.contains("from English into German"), "{system}");
        assert!(system.contains("this was said just before: \"Hello.\""));
        assert_eq!(chat["messages"][1]["content"], "Good morning.");
        assert!(chat.get("format").is_none());
        // Nothing to translate: nothing is sent.
        assert_eq!(translate_one(&llm, "  ", None, "de", None, &quiet).unwrap(), "");
        assert_eq!(server.chats().len(), 1);
    }

    #[test]
    fn many_lines_keep_their_order_and_number() {
        let server = shouting(Some("three"));
        let llm = Llm::new(server.settings());
        let texts: Vec<String> = ["one", "two", "", "three", "four"].iter().map(|s| s.to_string()).collect();
        let mut steps = Vec::new();
        let out = translate(&llm, &texts, None, "Spanish", &mut |done, of| steps.push((done, of)), &AtomicBool::new(false)).unwrap();
        // The line the model forgot was asked for again, alone; the empty one stays empty.
        assert_eq!(out, ["ONE", "TWO", "", "THREE", "FOUR"]);
        assert_eq!(steps.first(), Some(&(0, 5)));
        assert_eq!(steps.last(), Some(&(5, 5)));
        let chats = server.chats();
        assert_eq!(chats.len(), 2);
        assert_eq!(chats[0]["messages"][1]["content"], "1: one\n2: two\n3: three\n4: four\n");
        assert!(chats[0]["messages"][0]["content"].as_str().unwrap().contains("into Spanish"));
        assert_eq!(chats[0]["format"]["required"].as_array().unwrap().len(), 4);

        // A long conversation goes in several batches, none of them huge.
        let long: Vec<String> = (0..70).map(|i| format!("This is line number {i} of a rather long conversation.")).collect();
        let out = translate(&llm, &long, None, "fr", &mut |_, _| {}, &AtomicBool::new(false)).unwrap();
        assert_eq!(out.len(), 70);
        assert_eq!(out[69], long[69].to_uppercase());
        let batches = server.chats().len() - 2;
        assert!((3..=6).contains(&batches), "{batches} batches");

        // No server: an error, not a row of empty translations.
        let nowhere = Llm::new(crate::llm::LlmSettings { url: "http://127.0.0.1:9".into(), model: "m".into(), ..Default::default() });
        assert!(translate(&nowhere, &texts, None, "fr", &mut |_, _| {}, &AtomicBool::new(false)).is_err());
        let stop = AtomicBool::new(true);
        assert!(translate(&llm, &texts, None, "fr", &mut |_, _| {}, &stop).unwrap_err().to_string().contains("Cancelled"));
    }

    #[test]
    fn a_transcript_gets_its_translation_beside_it() {
        let server = shouting(None);
        let llm = Llm::new(server.settings());
        let mut transcript = Transcript::new();
        for (i, text) in ["hello there", "how are you", "fine"].iter().enumerate() {
            transcript.ensure_speaker("s1", "Anna");
            transcript.add(Segment {
                id: 0,
                channel: Channel::Them,
                speaker: "s1".into(),
                start: i as f64 * 5.0,
                end: i as f64 * 5.0 + 2.0,
                text: text.to_string(),
                words: Vec::new(),
                language: None,
                translation: (i == 1).then(|| "kept".to_string()),
            });
        }
        let quiet = AtomicBool::new(false);
        assert_eq!(translate_transcript(&llm, &mut transcript, "de", false, &mut |_, _| {}, &quiet).unwrap(), 2);
        let got: Vec<&str> = transcript.segments.iter().map(|s| s.translation.as_deref().unwrap()).collect();
        assert_eq!(got, ["HELLO THERE", "kept", "FINE"]);
        assert_eq!(translate_transcript(&llm, &mut transcript, "de", true, &mut |_, _| {}, &quiet).unwrap(), 3);
        assert_eq!(transcript.segments[1].translation.as_deref(), Some("HOW ARE YOU"));
    }

    #[test]
    fn lines_are_translated_as_they_come() {
        let server = shouting(None);
        let done = Arc::new(Mutex::new(Vec::new()));
        let sink = done.clone();
        let translator = LiveTranslator::start(Llm::new(server.settings()), "de".into(), move |id, result| {
            sink.lock().unwrap().push((id, result));
        })
        .unwrap();
        for (id, text) in [(7u64, "first line"), (8, "second line"), (9, "  "), (10, "third line")] {
            translator.push(id, text);
        }
        translator.finish();
        let done = done.lock().unwrap();
        assert_eq!(
            *done,
            [(7, Ok("FIRST LINE".to_string())), (8, Ok("SECOND LINE".to_string())), (10, Ok("THIRD LINE".to_string()))]
        );

        // A model that is not there: every line is answered with what went wrong.
        let failed = Arc::new(Mutex::new(Vec::new()));
        let sink = failed.clone();
        let nowhere = Llm::new(crate::llm::LlmSettings { url: "http://127.0.0.1:9".into(), model: "m".into(), ..Default::default() });
        let translator = LiveTranslator::start(nowhere, "de".into(), move |id, result| sink.lock().unwrap().push((id, result.is_err()))).unwrap();
        translator.push(1, "hello");
        translator.finish();
        assert_eq!(*failed.lock().unwrap(), [(1, true)]);
    }

    #[test]
    fn languages_are_named() {
        assert_eq!(language_name("de"), "German");
        assert_eq!(language_name("pt-BR"), "Portuguese");
        assert_eq!(language_name("german"), "German");
        assert_eq!(language_name("Klingon"), "Klingon");
        assert_eq!(tidy("“Guten Morgen.”"), "Guten Morgen.");
        assert_eq!(tidy("\"He said \"no\" twice\""), "\"He said \"no\" twice\"");
        assert_eq!(tidy("\""), "\"");
        let mut codes: Vec<&str> = LANGUAGES.iter().map(|l| l.code).collect();
        codes.dedup();
        assert_eq!(codes.len(), LANGUAGES.len());
        assert!(codes.windows(2).all(|w| w[0] < w[1]), "kept in order of code");
    }
}
