//! Tests of the voices and of names and numbers, which need the downloaded models. They are
//! skipped (and say so) when the models are not installed.
//!
//! They are kept apart from `speech.rs` because they keep the processor busy for a long time,
//! and one of the tests there measures how quickly words appear.

mod common;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use tacet_assist::audio::{read_audio, SPEECH_RATE};
use tacet_assist::models;
use tacet_assist::speech::Speech;
use tacet_assist::transcribe::TranscriberOptions;
use tacet_assist::voice::SpeakOptions;

use common::*;

/// The voice that copies a voice: it must say what it is told, sound like the sample it was
/// given rather than like somebody else, and be quick enough to speak in a call.
#[test]
fn the_copied_voice_sounds_like_its_sample() {
    let Some(store) = store_with(&["pocket-tts", "titanet-small", "parakeet-v3", "silero-vad"]) else { return };
    let speech = Speech::new(store.clone());
    let voice = speech.voice(Some("pocket-tts")).unwrap();
    assert!(voice.copies_a_voice());
    assert!(voice.speak("Hello.", &SpeakOptions::default()).unwrap_err().to_string().contains("sample"), "without a sample it says so");

    // Two different people: one whose voice is copied, one to compare with. (The model comes
    // with recordings of both.)
    let dir = store.installed("pocket-tts").unwrap();
    let wav = |name: &str| tacet_assist::audio::read_audio(&tacet_assist::models::find_file(&dir, |n| n == name).unwrap()).unwrap();
    let (sample, other) = (wav("bria.wav"), wav("sample_fr_hibiki_crepes.wav"));
    let encoder = tacet_assist::speakers::SpeakerEncoder::load(&store).unwrap();
    let print = |a: &tacet_assist::audio::Audio| encoder.voiceprint(&a.clone().into_speech_rate()).unwrap();
    let (of_sample, of_other) = (print(&sample), print(&other));

    voice.set_sample(Some(std::sync::Arc::new(sample.clone())));
    let text = "I can send the updated numbers by Friday, and we will talk about the budget next week.";
    let started = std::time::Instant::now();
    let said = voice.speak(text, &SpeakOptions::default()).unwrap();
    let first = started.elapsed().as_secs_f64();
    let started = std::time::Instant::now();
    let again = voice.speak("Thank you all for joining the call this morning.", &SpeakOptions::default()).unwrap();
    let second = started.elapsed().as_secs_f64();
    eprintln!(
        "copied voice: {:.1} s of speech in {:.2} s (the first time), then {:.1} s in {:.2} s; sample of {:.1} s",
        said.seconds(),
        first,
        again.seconds(),
        second,
        sample.seconds()
    );
    assert!(said.seconds() > 2.5 && said.seconds() < 12.0, "{} s", said.seconds());
    assert!(second < again.seconds() * 1.5, "too slow to speak in a call: {second:.2} s for {:.1} s", again.seconds());

    let of_copy = print(&said);
    let (alike, unlike) = (tacet_assist::speakers::similarity(&of_copy, &of_sample), tacet_assist::speakers::similarity(&of_copy, &of_other));
    eprintln!("copied voice: likeness to its sample {alike:.2}, to another person {unlike:.2}");
    // (The voice differs a little each time it speaks: 0.50 to 0.57 here over several runs.)
    assert!(alike > 0.4 && alike > unlike + 0.25, "likeness to the sample {alike:.2}, to another person {unlike:.2}");

    let transcriber = speech.transcriber(&TranscriberOptions::default()).unwrap();
    let heard = transcriber.recognise(&said.clone().into_speech_rate()).text;
    let wrong = word_error_rate(text, &heard);
    eprintln!("copied voice, heard back as: {heard} ({:.0} % of words wrong)", wrong * 100.0);
    assert!(wrong < 0.15, "{heard}");
}

/// Names and special words come out spelled the user's way, in the text and in the timed
/// words, and speech without them is not touched.
#[test]
fn names_are_spelled_the_users_way() {
    let Some(store) = store_with(&["kokoro", "parakeet-v3"]) else { return };
    let speech = Speech::new(store);
    let voice = speech.voice(Some("kokoro")).unwrap();
    let say = |text: &str| voice.speak(text, &SpeakOptions { voice: 3, speed: 1.0, language: Some("en".into()) }).unwrap().into_speech_rate();
    let transcriber = speech.transcriber(&TranscriberOptions::default()).unwrap();
    let terms = ["Tacet", "Okonkwo", "Quorvex", "Annika Sorensen"];
    let with_names = say("We tested Tacet with Mister Okonkwo yesterday. Annika Sorensen will show Quorvex on Friday.");
    let ordinary_text = "I need to set the date for the test, and then send the numbers to the whole team.";
    let ordinary = say(ordinary_text);

    let plain = transcriber.recognise(&with_names);
    let plain_ordinary = transcriber.recognise(&ordinary);
    eprintln!("without the words: {}", plain.text);
    let missing = terms.iter().filter(|t| !plain.text.contains(*t)).count();
    assert!(missing >= 2, "the model already knows these words, so the test shows nothing: {}", plain.text);

    speech.set_vocabulary(&terms.map(String::from));
    let right = transcriber.recognise(&with_names);
    eprintln!("with the words:    {}", right.text);
    for term in terms {
        assert!(right.text.contains(term), "\"{term}\" is missing: {}", right.text);
        let last = term.split(' ').last().unwrap();
        assert!(right.words.iter().any(|w| w.text.contains(last)), "\"{term}\" is missing among the timed words: {:?}", right.words);
    }
    assert!(right.words.windows(2).all(|w| w[0].start <= w[1].start && w[0].end >= w[0].start), "the times are in order");
    // Ordinary speech is written as before.
    assert_eq!(transcriber.recognise(&ordinary).text, plain_ordinary.text);
    assert!(word_error_rate(ordinary_text, &plain_ordinary.text) < 0.1, "{}", plain_ordinary.text);

    // And without the words, everything is as it was.
    speech.set_vocabulary(&[]);
    assert_eq!(transcriber.recognise(&with_names).text, plain.text);
}

/// Every voice says names it has never seen, and numbers written in digits. (One model used
/// to leave unknown words out without a sound, and the other to make "room 214" into "room 2
/// number 10".) What a voice says is checked by transcribing it.
#[test]
fn voices_say_names_and_numbers() {
    let Some(store) = store_with(&["parakeet-v3"]) else { return };
    let speech = Speech::new(store.clone());
    let transcriber = speech.transcriber(&TranscriberOptions::default()).unwrap();
    let names = ["Okonkwo", "Annika Sorensen", "Quorvex"];
    let known = tacet_assist::vocabulary::Vocabulary::new(&names.map(String::from));
    let numbers = [
        ("en", "The meeting is at 10 on May 3rd, in room 214."),
        ("es", "La reunión es a las 10 en la sala 214."),
        ("fr", "La réunion est à 10 heures dans la salle 214."),
        ("de", "Das Treffen ist um 10 Uhr in Raum 214."),
        ("pt", "A reunião é às 10 na sala 214."),
        ("it", "La riunione è alle 10 nella sala 214."),
        ("nl", "De vergadering is om 10 uur in zaal 214."),
    ];
    for id in ["kokoro", "supertonic"] {
        let Some(spec) = models::find(id).filter(|spec| store.is_installed(spec)) else {
            eprintln!("skipped: the model \"{id}\" is not installed");
            continue;
        };
        let voice = speech.voice(Some(spec.id)).unwrap();
        // What comes back when the voice says something. Some voices differ a little from one
        // time to the next, so each sentence is said twice.
        let heard = |language: &str, text: &str| -> Vec<String> {
            let which = voice.voice_for(language, None).unwrap();
            (0..2)
                .map(|_| {
                    let said = voice.speak(text, &SpeakOptions { voice: which, speed: 1.0, language: Some(language.into()) }).unwrap();
                    transcriber.recognise(&said.into_speech_rate()).text
                })
                .collect()
        };

        let text = "Mister Okonkwo and Annika Sorensen will show Quorvex on Friday.";
        let back = heard("en", text);
        eprintln!("{id}: {text}\n   heard back as: {}", back[0]);
        for name in names {
            assert!(back.iter().any(|b| known.correct(b).contains(name)), "{id} did not say \"{name}\" so that it could be recognised: {back:?}");
        }
        for (language, text) in numbers {
            if !voice.speaks(language) {
                continue;
            }
            let back = heard(language, text);
            eprintln!("{id} ({language}): {text}\n   heard back as: {}", back[0]);
            // The transcriber writes a number in digits or in words, as it pleases.
            let in_words = tacet_assist::pronounce::spell_numbers("214", language).to_lowercase();
            assert!(back.iter().any(|b| b.contains("214") || b.to_lowercase().contains(&in_words)), "{id} did not say 214 in \"{language}\": {back:?}");
            assert!(back.iter().any(|b| b.contains("10") || b.to_lowercase().contains("ten")), "{id} did not say 10 in \"{language}\": {back:?}");
        }
    }
}

/// A voice is recognised in a long stretch of speech too. (The voiceprint model used to bring
/// the whole program down when given more than about two minutes at once.)
#[test]
fn a_voiceprint_is_made_of_very_long_speech() {
    let Some(store) = store_with(&["titanet-small"]) else { return };
    let encoder = tacet_assist::speakers::SpeakerEncoder::load(&store).unwrap();
    // The two sides of the made-up call: different voices.
    let call = call();
    let (me, them) = (call.me, call.them);
    let short = encoder.voiceprint(&me).unwrap();
    let five_minutes: Vec<f32> = me.iter().copied().cycle().take(300 * SPEECH_RATE as usize).collect();
    let long = encoder.voiceprint(&five_minutes).expect("a voiceprint of five minutes of speech");
    let other = encoder.voiceprint(&them).unwrap();
    let like = tacet_assist::speakers::similarity;
    assert!(like(&long, &short) > 0.8, "{}", like(&long, &short));
    assert!(like(&long, &other) < like(&long, &short) - 0.2);
}

/// A survey rather than a test: how well the copied voice matches real people, for samples of
/// different lengths. Needs a folder of speakers as LibriSpeech lays them out
/// (`<speaker>/<chapter>/*.flac`):
///
///     TACET_VOICE_SURVEY=eval/data/LibriSpeech/dev-clean cargo test --release -p tacet-assist --test speech survey -- --ignored --nocapture
#[test]
#[ignore]
fn survey_of_the_copied_voice() {
    let Some(folder) = std::env::var_os("TACET_VOICE_SURVEY").map(PathBuf::from) else {
        eprintln!("skipped: TACET_VOICE_SURVEY is not set");
        return;
    };
    let Some(store) = store_with(&["pocket-tts", "titanet-small", "parakeet-v3", "silero-vad"]) else { return };
    let speech = Speech::new(store.clone());
    let voice = speech.voice(Some("pocket-tts")).unwrap();
    let encoder = tacet_assist::speakers::SpeakerEncoder::load(&store).unwrap();
    let transcriber = speech.transcriber(&TranscriberOptions::default()).unwrap();
    let how_many: usize = std::env::var("TACET_VOICE_SURVEY_SPEAKERS").ok().and_then(|v| v.parse().ok()).unwrap_or(12);

    let sorted = |dir: &Path| -> Vec<PathBuf> {
        let mut all: Vec<PathBuf> = std::fs::read_dir(dir).unwrap().filter_map(|e| e.ok()).map(|e| e.path()).collect();
        all.sort();
        all
    };
    // For each speaker: speech to copy (from the first chapter) and other speech of theirs to
    // compare with (from the last chapter, or the end of the only one).
    struct Person {
        name: String,
        first: Vec<f32>,
        later: Vec<f32>,
    }
    let mut people = Vec::new();
    for speaker in sorted(&folder).into_iter().filter(|p| p.is_dir()).take(how_many) {
        let chapters: Vec<PathBuf> = sorted(&speaker).into_iter().filter(|p| p.is_dir()).collect();
        let read = |chapter: &Path, seconds: f64, from_end: bool| -> Vec<f32> {
            let mut files: Vec<PathBuf> = sorted(chapter).into_iter().filter(|p| p.extension().is_some_and(|e| e == "flac" || e == "wav")).collect();
            if from_end {
                files.reverse();
            }
            let mut all = Vec::new();
            for file in files {
                all.extend(read_audio(&file).unwrap().into_speech_rate());
                if all.len() as f64 >= seconds * SPEECH_RATE as f64 {
                    break;
                }
            }
            all
        };
        let first = read(&chapters[0], 32.0, false);
        let later = read(chapters.last().unwrap(), 20.0, true);
        people.push(Person { name: speaker.file_name().unwrap().to_string_lossy().into_owned(), first, later });
    }
    let print = |samples: &[f32]| encoder.voiceprint(samples).unwrap();
    let later_prints: Vec<Vec<f32>> = people.iter().map(|p| print(&p.later)).collect();
    let texts = [
        "I can send the updated numbers by Friday, and we will talk about the budget next week.",
        "Thank you all for joining the call this morning. Let us start with the schedule.",
    ];
    let like = tacet_assist::speakers::similarity;
    let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len().max(1) as f32;

    // The yardstick: one person in two recordings, and two different people.
    let mut same = Vec::new();
    let mut different = Vec::new();
    for (i, person) in people.iter().enumerate() {
        let own = print(&person.first[..(15 * SPEECH_RATE as usize).min(person.first.len())]);
        same.push(like(&own, &later_prints[i]));
        different.push(like(&own, &later_prints[(i + 1) % people.len()]));
    }
    println!("{} real people: the same person in two recordings {:.2}, two different people {:.2}", people.len(), mean(&same), mean(&different));

    let lengths: Vec<usize> = std::env::var("TACET_VOICE_SURVEY_SECONDS").ok().map(|v| v.split(',').filter_map(|n| n.parse().ok()).collect()).unwrap_or_else(|| vec![8, 15, 30]);
    for seconds in lengths {
        let (mut alike, mut unlike, mut wrong, mut speed) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut recognised = 0;
        for (i, person) in people.iter().enumerate() {
            let sample = &person.first[..(seconds * SPEECH_RATE as usize).min(person.first.len())];
            voice.set_sample(Some(Arc::new(tacet_assist::audio::Audio { samples: sample.to_vec(), sample_rate: SPEECH_RATE })));
            for text in texts {
                let started = Instant::now();
                let said = voice.speak(text, &SpeakOptions::default()).unwrap();
                speed.push(said.seconds() as f32 / started.elapsed().as_secs_f32());
                let copy = print(&said.clone().into_speech_rate());
                let to_person = like(&copy, &later_prints[i]);
                alike.push(to_person);
                unlike.push(like(&copy, &later_prints[(i + 1) % people.len()]));
                // Would the copy be taken for this person among all of them?
                let best = later_prints.iter().map(|p| like(&copy, p)).fold(f32::MIN, f32::max);
                recognised += (to_person >= best) as usize;
                wrong.push(word_error_rate(text, &transcriber.recognise(&said.into_speech_rate()).text));
            }
            if seconds == 15 {
                println!("  speaker {:>5}: likeness {:.2}", person.name, mean(&alike[alike.len() - texts.len()..]));
            }
        }
        println!(
            "sample of {seconds:>2} s: likeness to the person {:.2} (to someone else {:.2}); picked out among {} people {} times of {}; words wrong {:.1} %; {:.1} times faster than speech",
            mean(&alike),
            mean(&unlike),
            people.len(),
            recognised,
            alike.len(),
            mean(&wrong) * 100.0,
            mean(&speed)
        );
    }
}
