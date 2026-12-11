//! Measures how well a stream of real speech is transcribed by the same code that transcribes
//! a recording in Tacet: speech detection, cutting at changes of speaker, recognition.
//!
//! The streams are made from LibriSpeech: readings by different people, one after another,
//! with pauses of 0.1 to 2 seconds between them and a faint hiss underneath. Short pauses
//! matter: two people in one piece of audio is what speech models find hardest.
//!
//! Usage: cargo run --release -p tacet-assist --example asr_eval -- <models dir> <LibriSpeech dir> [streams] [utterances per stream] [model id]

use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use tacet_assist::audio::{read_audio, SPEECH_RATE};
use tacet_assist::models::ModelStore;
use tacet_assist::recording::{transcribe_samples, RecordingOptions};
use tacet_assist::segment::SegmenterOptions;
use tacet_assist::speech::Speech;
use tacet_assist::transcribe::TranscriberOptions;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
}

fn collect(dir: &Path, out: &mut Vec<(PathBuf, String)>) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    let mut entries: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    entries.sort();
    for path in entries {
        if path.is_dir() {
            collect(&path, out);
        } else if path.to_string_lossy().ends_with(".trans.txt") {
            for line in std::fs::read_to_string(&path).unwrap_or_default().lines() {
                if let Some((id, text)) = line.split_once(' ') {
                    out.push((path.with_file_name(format!("{id}.flac")), text.to_string()));
                }
            }
        }
    }
}

fn words(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| !(c.is_alphanumeric() || c == '\''))
        .filter(|w| !w.is_empty())
        .map(|w| w.to_string())
        .collect()
}

/// (substitutions, deletions, insertions) turning `said` into `heard`.
fn errors(said: &[String], heard: &[String]) -> (usize, usize, usize) {
    let (n, m) = (said.len(), heard.len());
    let mut row: Vec<(usize, usize, usize, usize)> = (0..=m).map(|j| (j, 0, 0, j)).collect();
    for i in 1..=n {
        let mut next = Vec::with_capacity(m + 1);
        next.push((i, 0, i, 0));
        for j in 1..=m {
            let diagonal = row[j - 1];
            let best = if said[i - 1] == heard[j - 1] {
                diagonal
            } else {
                let substitute = (diagonal.0 + 1, diagonal.1 + 1, diagonal.2, diagonal.3);
                let delete = (row[j].0 + 1, row[j].1, row[j].2 + 1, row[j].3);
                let insert = (next[j - 1].0 + 1, next[j - 1].1, next[j - 1].2, next[j - 1].3 + 1);
                [substitute, delete, insert].into_iter().min_by_key(|c| c.0).unwrap()
            };
            next.push(best);
        }
        row = next;
    }
    (row[m].1, row[m].2, row[m].3)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let speech = Speech::new(ModelStore::new(&args[1]));
    let streams: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(16);
    let per_stream: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(12);
    let model = args.get(5).cloned();
    let mut all = Vec::new();
    collect(Path::new(&args[2]), &mut all);
    assert!(!all.is_empty(), "no transcripts under {}", args[2]);

    let mut rng = Rng(0x5EED_1234_ABCD_0001);
    let mut made: Vec<(Vec<f32>, Vec<String>, usize)> = Vec::new();
    let mut seconds = 0.0;
    for _ in 0..streams {
        let mut samples = vec![0.0f32; SPEECH_RATE as usize / 2];
        let mut reference = Vec::new();
        let mut readers: Vec<PathBuf> = Vec::new();
        for _ in 0..per_stream {
            let (path, text) = &all[(rng.next() % all.len() as u64) as usize];
            let reader = path.parent().and_then(|p| p.parent()).unwrap().to_path_buf();
            if !readers.contains(&reader) {
                readers.push(reader);
            }
            let audio = read_audio(path).unwrap().into_speech_rate();
            samples.extend_from_slice(&audio);
            reference.extend(words(text));
            // Half the pauses are short, as when people answer each other quickly.
            let gap = if rng.unit() < 0.5 { 0.1 + 0.4 * rng.unit() } else { 0.5 + 1.5 * rng.unit() };
            samples.extend(std::iter::repeat(0.0).take((gap * SPEECH_RATE as f32) as usize));
        }
        // A faint hiss, as any real microphone or call has (about -66 dB).
        for s in samples.iter_mut() {
            *s += (rng.unit() - 0.5) * 0.001;
        }
        seconds += samples.len() as f64 / SPEECH_RATE as f64;
        made.push((samples, reference, readers.len()));
    }
    let total_words: usize = made.iter().map(|m| m.1.len()).sum();
    println!("{streams} streams, {:.1} minutes, {total_words} words", seconds / 60.0);
    println!(
        "{:>9} {:>8} | {:>6} {:>6} {:>5} {:>5} {:>5} | {:>13} | {:>6} {:>7}",
        "threshold", "speakers", "lines", "WER %", "sub", "del", "ins", "right count", "time s", "x real"
    );
    let cancel = AtomicBool::new(false);
    for (threshold, label_speakers) in [(0.5, false), (0.5, true), (0.4, true), (0.35, true)] {
        let options = RecordingOptions {
            transcriber: TranscriberOptions { model: model.clone(), ..Default::default() },
            segmenter: SegmenterOptions { threshold, ..Default::default() },
            label_speakers,
            ..Default::default()
        };
        let began = Instant::now();
        let (mut sub, mut del, mut ins, mut lines, mut right_count) = (0, 0, 0, 0, 0);
        for (samples, reference, readers) in &made {
            let transcript = transcribe_samples(&speech, samples, &options, &mut |_| {}, &cancel).unwrap();
            lines += transcript.segments.len();
            let heard: Vec<String> = transcript.segments.iter().flat_map(|s| words(&s.text)).collect();
            let (s, d, i) = errors(reference, &heard);
            sub += s;
            del += d;
            ins += i;
            if transcript.speakers.len() == *readers {
                right_count += 1;
            }
        }
        let took = began.elapsed().as_secs_f64();
        println!(
            "{threshold:>9.2} {:>8} | {lines:>6} {:>6.2} {sub:>5} {del:>5} {ins:>5} | {:>13} | {took:>6.1} {:>7.1}",
            if label_speakers { "found" } else { "no" },
            100.0 * (sub + del + ins) as f64 / total_words as f64,
            if label_speakers { format!("{right_count}/{streams}") } else { "-".to_string() },
            seconds / took
        );
    }
}
