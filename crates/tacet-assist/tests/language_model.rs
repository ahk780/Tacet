//! Tests with a real language model. They need Ollama running on this machine and are skipped
//! unless asked for, because a model takes a minute or two to answer on a processor:
//!
//! ```text
//! TACET_TEST_LLM=1 cargo test -p tacet-assist --test language_model -- --nocapture --test-threads 1
//! ```
//!
//! `TACET_TEST_LLM_MODEL` names the model (default `qwen3:8b`). The model is kept off the
//! graphics card unless `TACET_TEST_LLM_GPU=1`, so that the test disturbs nothing else.

use std::sync::atomic::AtomicBool;
use std::time::Instant;

use tacet_assist::llm::{detect, Llm, LlmApi, LlmSettings, Message, Want};
use tacet_assist::notes::{ask, write_notes, NoteOptions};
use tacet_assist::transcript::{Channel, Segment, Transcript};
use tacet_assist::translate::{translate, translate_one};

fn model() -> Option<Llm> {
    if std::env::var("TACET_TEST_LLM").ok().as_deref() != Some("1") {
        eprintln!("skipped: set TACET_TEST_LLM=1 to test with a real language model");
        return None;
    }
    let wanted = std::env::var("TACET_TEST_LLM_MODEL").unwrap_or_else(|_| "qwen3:8b".to_string());
    let settings = LlmSettings {
        api: LlmApi::Ollama,
        model: wanted.clone(),
        context: 4096,
        temperature: 0.0,
        cpu_only: std::env::var("TACET_TEST_LLM_GPU").ok().as_deref() != Some("1"),
        ..Default::default()
    };
    let llm = Llm::new(settings);
    match llm.models() {
        Ok(models) if models.iter().any(|m| *m == wanted) => Some(llm),
        Ok(models) => {
            eprintln!("skipped: Ollama does not have the model {wanted} (it has {models:?})");
            None
        }
        Err(e) => {
            eprintln!("skipped: {e}");
            None
        }
    }
}

fn call() -> Transcript {
    let mut transcript = Transcript::new();
    let lines = [
        ("Anna", "Good morning, and thanks for joining the call today."),
        ("Sam", "Good morning. I am happy to be here."),
        ("Ben", "Let us start with the budget. We need to cut travel costs by ten percent."),
        ("Sam", "I can send the updated numbers by Friday."),
        ("Anna", "Great. Then I will schedule the review for next Tuesday."),
        ("Ben", "That sounds good to me. One thing we still do not know is who approves the new travel policy."),
        ("Sam", "Perfect. See you all next week."),
    ];
    let mut at = 0.5;
    for (who, text) in lines {
        let key = who.to_lowercase();
        transcript.ensure_speaker(&key, who);
        let length = 1.0 + text.split_whitespace().count() as f64 * 0.35;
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
        at += length + 1.0;
    }
    transcript
}

#[test]
fn a_real_model_is_found_and_answers() {
    let Some(llm) = model() else { return };
    let found = detect();
    assert!(found.iter().any(|f| f.api == LlmApi::Ollama && !f.models.is_empty()), "{found:?}");

    let quiet = AtomicBool::new(false);
    let began = Instant::now();
    let mut pieces = 0;
    let reply = llm
        .chat(
            &[Message::user("What is the capital of France? Answer with the one word.")],
            &Want { max_tokens: Some(40), ..Default::default() },
            &mut |_| pieces += 1,
            &quiet,
        )
        .unwrap();
    println!("\"{}\" in {:.1}s ({pieces} pieces, {:?} tokens in, {:?} out)", reply.text, began.elapsed().as_secs_f64(), reply.prompt_tokens, reply.reply_tokens);
    assert!(reply.text.to_lowercase().contains("paris"), "{}", reply.text);
    // No thinking out loud in the answer, and it did not take a detour through one.
    assert!(!reply.text.contains("<think>"));
    assert!(reply.reply_tokens.unwrap_or(0) < 40);
    assert!(pieces >= 1);
}

#[test]
fn a_real_model_writes_notes_and_answers_questions() {
    let Some(llm) = model() else { return };
    let quiet = AtomicBool::new(false);
    let transcript = call();
    let began = Instant::now();
    let notes = write_notes(&llm, &transcript, &NoteOptions::default(), &mut |_, _| {}, &quiet).unwrap();
    println!("notes in {:.1}s with {}:\n{}", began.elapsed().as_secs_f64(), notes.made_with, notes.to_markdown());
    println!("title: {:?}", notes.title);
    assert!(notes.summary.split_whitespace().count() >= 8, "{}", notes.summary);
    assert!(notes.summary.to_lowercase().contains("budget") || notes.summary.to_lowercase().contains("travel"));
    assert!(notes.title.as_deref().map(|t| !t.is_empty() && t.split_whitespace().count() <= 10).unwrap_or(false));
    assert!(!notes.key_points.is_empty());
    // The two commitments, with the right people and days.
    let numbers = notes
        .action_items
        .iter()
        .find(|a| a.task.to_lowercase().contains("number"))
        .unwrap_or_else(|| panic!("no action item about the numbers in {:?}", notes.action_items));
    assert_eq!(numbers.owner.as_deref(), Some("Sam"));
    assert!(numbers.due.as_deref().unwrap_or_default().to_lowercase().contains("friday"), "{numbers:?}");
    let review = notes
        .action_items
        .iter()
        .find(|a| a.task.to_lowercase().contains("review"))
        .unwrap_or_else(|| panic!("no action item about the review in {:?}", notes.action_items));
    assert_eq!(review.owner.as_deref(), Some("Anna"));
    assert!(review.due.as_deref().unwrap_or_default().to_lowercase().contains("tuesday"), "{review:?}");
    // Nobody who was not there is given work.
    for action in &notes.action_items {
        if let Some(owner) = &action.owner {
            assert!(["Anna", "Sam", "Ben"].iter().any(|n| owner.contains(n)), "{action:?}");
        }
    }
    assert!(notes.topics.iter().all(|t| t.start >= 0.0 && t.start <= transcript.duration()));

    let began = Instant::now();
    let mut heard = String::new();
    let reply = ask(&llm, &transcript, Some(&notes), &[], "Who will send the updated numbers, and by when?", &mut |p| heard.push_str(p), &quiet).unwrap();
    println!("answer in {:.1}s: {}", began.elapsed().as_secs_f64(), reply.text);
    assert!(reply.text.contains("Sam") && reply.text.to_lowercase().contains("friday"), "{}", reply.text);
    // What is not in the meeting is not made up.
    let reply = ask(&llm, &transcript, None, &[], "What is the name of Anna's dog?", &mut |_| {}, &quiet).unwrap();
    println!("answer to something that was never said: {}", reply.text);
    let low = reply.text.to_lowercase();
    assert!(
        ["not", "no ", "n't", "does not", "unknown"].iter().any(|w| low.contains(w)),
        "the model should say that the transcript does not tell: {}",
        reply.text
    );
}

#[test]
fn a_real_model_translates() {
    let Some(llm) = model() else { return };
    let quiet = AtomicBool::new(false);
    let began = Instant::now();
    let german = translate_one(&llm, "Good morning, how are you today?", Some("en"), "de", None, &quiet).unwrap();
    println!("one sentence in {:.1}s: {german}", began.elapsed().as_secs_f64());
    assert!(german.to_lowercase().contains("guten morgen"), "{german}");
    assert!(!german.contains('"') && !german.contains('\n'));

    let lines: Vec<String> =
        ["Thank you very much for your help.", "The meeting starts at nine tomorrow.", "We need to cut travel costs by ten percent."]
            .iter()
            .map(|s| s.to_string())
            .collect();
    let began = Instant::now();
    let spanish = translate(&llm, &lines, None, "es", &mut |_, _| {}, &quiet).unwrap();
    println!("three lines in {:.1}s: {spanish:#?}", began.elapsed().as_secs_f64());
    assert_eq!(spanish.len(), 3);
    assert!(spanish[0].to_lowercase().contains("gracias"), "{}", spanish[0]);
    assert!(spanish[1].to_lowercase().contains("reunión"), "{}", spanish[1]);
    assert!(spanish[2].to_lowercase().contains("diez") || spanish[2].contains("10"), "{}", spanish[2]);
}
