//! How quickly words appear while someone is speaking. Needs the downloaded models, and is
//! skipped (and says so) without them.
//!
//! This test measures time, so it has a test program to itself: beside the other tests, which
//! keep every processor core busy, it would measure them instead.

mod common;

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use tacet_assist::audio::SPEECH_RATE;
use tacet_assist::live::{LiveEvent, LiveOptions, LiveSession};
use tacet_assist::speech::Speech;
use tacet_assist::transcript::Channel;

use common::*;

#[test]
fn text_appears_while_someone_is_still_speaking() {
    let Some(store) = store_with(&["silero-vad", "parakeet-v3", "titanet-small"]) else { return };
    let speech = Speech::new(store);
    let call = call();
    // The longest line of the call, with half a second of quiet around it.
    let line = &call.lines[2];
    let from = ((line.start - 0.5) * SPEECH_RATE as f64) as usize;
    let to = ((line.end + 1.0) * SPEECH_RATE as f64) as usize;
    let them = &call.them[from..to];

    let events = Arc::new(Mutex::new(Vec::new()));
    let sink = events.clone();
    let session =
        LiveSession::start(&speech, LiveOptions::default(), move |e| sink.lock().unwrap().push((Instant::now(), e)))
            .unwrap();
    let began = Instant::now();
    // This side of the call starts two seconds late: the timeline must still follow the clock.
    std::thread::sleep(Duration::from_secs(2));
    let started = Instant::now();
    for (i, chunk) in them.chunks(320).enumerate() {
        if let Some(wait) = Duration::from_millis(20 * i as u64).checked_sub(started.elapsed()) {
            std::thread::sleep(wait);
        }
        session.feed(Channel::Them, chunk, SPEECH_RATE);
    }
    let status = session.status();
    let outcome = session.finish().unwrap();
    let text: String = outcome.transcript.segments.iter().map(|s| s.text.clone()).collect::<Vec<_>>().join(" ");
    println!("{}", outcome.transcript.to_text(true));
    assert_eq!(words(&text), words(&line.text));

    let events = events.lock().unwrap();
    let events: Vec<(f64, &LiveEvent)> =
        events.iter().map(|(at, e)| (at.saturating_duration_since(began).as_secs_f64(), e)).collect();
    let mut shown = Vec::new();
    for (t, event) in &events {
        if let LiveEvent::Interim { text: guess, settled, start, end, .. } = event {
            if guess.is_empty() {
                continue;
            }
            println!("  at {t:.2}s, having heard {start:.2}-{end:.2}s: [{settled}]{}", &guess[settled.len()..]);
            // The text is shown soon after it was said...
            assert!(t - end < 1.0, "text for audio up to {end:.2}s was shown at {t:.2}s");
            // ...and what was called settled is how the line really went on to read.
            assert!(
                words(&text).starts_with(&words(settled)),
                "\"{settled}\" was called settled, but the line became \"{text}\""
            );
            shown.push(*t);
        }
    }
    let final_text = events.iter().find(|(_, e)| matches!(e, LiveEvent::Segment { .. })).map(|(t, _)| *t).unwrap();
    println!("{} interim texts, the first at {:.1}s; the finished line at {final_text:.1}s", shown.len(), shown[0]);
    assert!(shown.len() >= 3, "only {} interim texts", shown.len());
    // Speech begins at 2.5 s on the clock; the first words are on screen about a second later
    // and long before the line is finished.
    assert!(shown[0] < 4.0, "the first text came after {:.1}s", shown[0]);
    assert!(shown[0] < final_text - 2.0);
    // On the meeting's clock the utterance sits where it was spoken, not at zero.
    let first = &outcome.transcript.segments[0];
    assert!((first.start - 2.5).abs() < 0.4, "the utterance was placed at {:.2}s", first.start);
    assert!(status.seconds[1] > 5.0 && status.backlog_seconds < 2.0, "{status:?}");
    println!("transcribing used {:.0}% of one processor core", status.load * 100.0);
    assert!(status.load < 0.8);
}
