//! Makes the recordings the tests listen to: a short made-up call between three people, spoken
//! by the multilingual voice model. Every line is checked by transcribing it on its own, and
//! spoken again a little faster or slower if the recogniser did not hear exactly what was
//! written, so the fixture is clean.
//!
//! The voices are chosen by listening: voices made by one model sound more alike than people
//! do, so the three that the voice recognition model finds least alike are used.
//!
//! Usage: cargo run --release -p tacet-assist --example make_test_call -- <models dir> <output dir>

use std::path::Path;

use tacet_assist::audio::{convert_rate, SPEECH_RATE};
use tacet_assist::models::ModelStore;
use tacet_assist::segment::{utterances, SegmenterOptions};
use tacet_assist::speech::Speech;
use tacet_assist::transcribe::TranscriberOptions;
use tacet_assist::voice::SpeakOptions;

/// `(who, part, text)`: "me" is the user's microphone, "them" the other side of the call, where
/// two people speak (parts 0 and 1). Part 2 is the user.
const CALL: &[(&str, usize, &str)] = &[
    ("them", 0, "Good morning, and thanks for joining the call today."),
    ("me", 2, "Good morning. I am happy to be here."),
    ("them", 1, "Let us start with the budget. We need to cut travel costs by ten percent."),
    ("me", 2, "I can send the updated numbers by Friday."),
    ("them", 0, "Great. Then I will schedule the review for next Tuesday."),
    ("them", 1, "That sounds good to me."),
    ("me", 2, "Perfect. See you all next week."),
];

/// Two people (parts 0 and 1) speaking with no pause between them.
const QUICK: &[(usize, &str)] = &[
    (0, "Can everybody see the slides on the big screen right now?"),
    (1, "Yes, we can see them clearly, please go ahead with the presentation."),
];

fn plain(text: &str) -> Vec<String> {
    text.to_lowercase()
        .replace("10%", "ten percent")
        .split(|c: char| !(c.is_alphanumeric() || c == '\''))
        .filter(|w| !w.is_empty())
        .map(|w| w.to_string())
        .collect()
}

fn write_wav(path: &Path, channels: &[&[f32]]) {
    let spec = hound::WavSpec {
        channels: channels.len() as u16,
        sample_rate: SPEECH_RATE,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(path, spec).unwrap();
    for i in 0..channels[0].len() {
        for channel in channels {
            writer.write_sample((channel[i].clamp(-1.0, 1.0) * 32767.0).round() as i16).unwrap();
        }
    }
    writer.finalize().unwrap();
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let speech = Speech::new(ModelStore::new(&args[1]));
    let out = Path::new(&args[2]);
    std::fs::create_dir_all(out).unwrap();
    let voice = speech.voice(Some("supertonic")).unwrap();
    let transcriber = speech.transcriber(&TranscriberOptions::default()).unwrap();

    // The sound of a line, trimmed to where it is audible.
    let sound = |id: usize, text: &str, speed: f32| -> Vec<f32> {
        let audio = voice
            .speak(text, &SpeakOptions { voice: id, speed, language: Some("en".into()) })
            .unwrap();
        let x = convert_rate(&audio.samples, audio.sample_rate, SPEECH_RATE);
        let from = x.iter().position(|s| s.abs() > 0.01).unwrap_or(0);
        let to = x.iter().rposition(|s| s.abs() > 0.01).map(|i| i + 1).unwrap_or(x.len());
        x[from..to].to_vec()
    };

    // Which voices sound least alike?
    let encoder = speech.encoder().unwrap();
    let samples_of_each: Vec<Vec<Vec<f32>>> = (0..voice.voices().len())
        .map(|id| {
            ["The weather has been unusually warm for this time of the year.", "Please send me the report before the end of the week."]
                .iter()
                .map(|text| encoder.voiceprint(&sound(id, text, 1.0)).unwrap())
                .collect()
        })
        .collect();
    let alike = |a: usize, b: usize| -> f32 {
        let mut sum = 0.0;
        for x in &samples_of_each[a] {
            for y in &samples_of_each[b] {
                sum += tacet_assist::speakers::similarity(x, y);
            }
        }
        sum / 4.0
    };
    let count = samples_of_each.len();
    let mut best = (f32::MAX, [0usize; 3]);
    for a in 0..count {
        for b in a + 1..count {
            for c in b + 1..count {
                let worst = alike(a, b).max(alike(a, c)).max(alike(b, c));
                if worst < best.0 {
                    best = (worst, [a, b, c]);
                }
            }
        }
    }
    let cast = best.1;
    println!(
        "voices {cast:?}: alike {:.2}, {:.2}, {:.2} (each with itself: {:.2}, {:.2}, {:.2})",
        alike(cast[0], cast[1]),
        alike(cast[0], cast[2]),
        alike(cast[1], cast[2]),
        alike(cast[0], cast[0]),
        alike(cast[1], cast[1]),
        alike(cast[2], cast[2])
    );

    // Say a line until Tacet hears exactly what was written, listening the way it does in a
    // meeting: the speech detector first, then the recogniser.
    let say = |part: usize, text: &str| -> Vec<f32> {
        for speed in [1.0f32, 0.95, 1.05, 0.9, 1.1, 0.85, 1.15] {
            let x = sound(cast[part], text, speed);
            let mut stream = vec![0.0f32; SPEECH_RATE as usize];
            stream.extend_from_slice(&x);
            stream.extend(vec![0.0f32; SPEECH_RATE as usize]);
            let heard = utterances(speech.store(), &SegmenterOptions::default(), &stream)
                .unwrap()
                .iter()
                .map(|u| transcriber.recognise(&u.samples).text)
                .collect::<Vec<_>>()
                .join(" ");
            if plain(&heard) == plain(text) {
                return x;
            }
            eprintln!("at speed {speed}: wanted \"{text}\", heard \"{heard}\"");
        }
        panic!("could not get a clean reading of \"{text}\"");
    };

    let gap = SPEECH_RATE as usize * 13 / 10;
    let mut me = vec![0.0f32; SPEECH_RATE as usize / 2];
    let mut them = me.clone();
    let mut lines = Vec::new();
    for (who, part, text) in CALL {
        let x = say(*part, text);
        let id = &cast[*part];
        let start = me.len() as f64 / SPEECH_RATE as f64;
        let end = (me.len() + x.len()) as f64 / SPEECH_RATE as f64;
        let silence = vec![0.0f32; x.len()];
        if *who == "me" {
            me.extend_from_slice(&x);
            them.extend_from_slice(&silence);
        } else {
            them.extend_from_slice(&x);
            me.extend_from_slice(&silence);
        }
        me.extend(vec![0.0f32; gap]);
        them.extend(vec![0.0f32; gap]);
        lines.push(serde_json::json!({ "who": who, "voice": id, "text": text, "start": start, "end": end }));
        println!("{start:6.2}-{end:6.2}  {who:<4} voice {id}: {text}");
    }
    write_wav(&out.join("call.wav"), &[&me, &them]);

    let mut quick = vec![0.0f32; SPEECH_RATE as usize / 2];
    let mut quick_lines = Vec::new();
    for (i, (part, text)) in QUICK.iter().enumerate() {
        if i > 0 {
            quick.extend(vec![0.0f32; SPEECH_RATE as usize / 8]);
        }
        let x = say(*part, text);
        let id = &cast[*part];
        let start = quick.len() as f64 / SPEECH_RATE as f64;
        quick.extend_from_slice(&x);
        let end = quick.len() as f64 / SPEECH_RATE as f64;
        quick_lines.push(serde_json::json!({ "voice": id, "text": text, "start": start, "end": end }));
    }
    quick.extend(vec![0.0f32; SPEECH_RATE as usize / 2]);
    write_wav(&out.join("quick.wav"), &[&quick]);

    let about = serde_json::json!({
        "about": "A made-up call for the tests, spoken by synthetic voices (Supertonic 3). call.wav: left = me, right = them. quick.wav: two people with no pause between them.",
        "sample_rate": SPEECH_RATE,
        "call": lines,
        "quick": quick_lines,
    });
    std::fs::write(out.join("call.json"), serde_json::to_string_pretty(&about).unwrap()).unwrap();
    println!("written to {}", out.display());
}
