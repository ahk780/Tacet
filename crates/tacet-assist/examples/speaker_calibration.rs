//! Measures how similar the voiceprints of the same and of different speakers are, to choose
//! the thresholds in `speakers.rs`.
//!
//! Usage: cargo run --release -p tacet-assist --example speaker_calibration -- <models dir> <LibriSpeech/dev-clean>

use std::path::{Path, PathBuf};

use tacet_assist::audio::{read_audio, SPEECH_RATE};
use tacet_assist::models::ModelStore;
use tacet_assist::speakers::{similarity, SpeakerEncoder};

fn files_of(speaker: &Path, limit: usize) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut chapters: Vec<_> = std::fs::read_dir(speaker).unwrap().filter_map(|e| e.ok()).map(|e| e.path()).collect();
    chapters.sort();
    for chapter in chapters {
        let mut files: Vec<_> = std::fs::read_dir(&chapter)
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| p.extension().map(|e| e == "flac").unwrap_or(false))
            .collect();
        files.sort();
        out.extend(files);
    }
    // Spread the picks over the speaker's chapters.
    let step = (out.len() / limit).max(1);
    out.into_iter().step_by(step).take(limit).collect()
}

fn percentile(sorted: &[f32], p: f32) -> f32 {
    sorted[((sorted.len() - 1) as f32 * p).round() as usize]
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let store = ModelStore::new(&args[1]);
    let corpus = Path::new(&args[2]);
    let encoder = SpeakerEncoder::load(&store).unwrap();

    let mut speakers: Vec<_> = std::fs::read_dir(corpus).unwrap().filter_map(|e| e.ok()).map(|e| e.path()).collect();
    speakers.sort();
    let per_speaker = 10;
    // audio[speaker][utterance]
    let audio: Vec<Vec<Vec<f32>>> = speakers
        .iter()
        .map(|s| files_of(s, per_speaker).iter().map(|f| read_audio(f).unwrap().into_speech_rate()).collect())
        .collect();
    println!("{} speakers, {} utterances each", audio.len(), per_speaker);

    for seconds in [0.8f32, 1.5, 2.5, 4.0, 8.0] {
        let n = (seconds * SPEECH_RATE as f32) as usize;
        let offset = SPEECH_RATE as usize / 2;
        let prints: Vec<Vec<Vec<f32>>> = audio
            .iter()
            .map(|utts| {
                utts.iter()
                    .filter(|u| u.len() >= offset + n)
                    .filter_map(|u| encoder.voiceprint(&u[offset..offset + n]))
                    .collect()
            })
            .collect();
        let mut same = Vec::new();
        let mut different = Vec::new();
        for (a, pa) in prints.iter().enumerate() {
            for i in 0..pa.len() {
                for j in i + 1..pa.len() {
                    same.push(similarity(&pa[i], &pa[j]));
                }
                for pb in prints.iter().skip(a + 1) {
                    for q in pb.iter().step_by(3) {
                        different.push(similarity(&pa[i], q));
                    }
                }
            }
        }
        same.sort_by(|a, b| a.total_cmp(b));
        different.sort_by(|a, b| a.total_cmp(b));
        // Equal error rate: the threshold where as many same pairs fall below as different pairs rise above.
        let mut best = (0.0f32, 1.0f32);
        let mut t = -0.2f32;
        while t < 1.0 {
            let miss = same.partition_point(|s| *s < t) as f32 / same.len() as f32;
            let false_alarm = 1.0 - different.partition_point(|s| *s < t) as f32 / different.len() as f32;
            if (miss - false_alarm).abs() < best.1 {
                best = (t, (miss - false_alarm).abs());
            }
            t += 0.005;
        }
        let eer_t = best.0;
        let eer = same.partition_point(|s| *s < eer_t) as f32 / same.len() as f32;
        println!(
            "{seconds:>4.1}s  same: p5 {:.2} p25 {:.2} median {:.2}   different: median {:.2} p95 {:.2} p99 {:.2}   equal-error threshold {:.2} (error {:.1}%)",
            percentile(&same, 0.05),
            percentile(&same, 0.25),
            percentile(&same, 0.5),
            percentile(&different, 0.5),
            percentile(&different, 0.95),
            percentile(&different, 0.99),
            eer_t,
            eer * 100.0
        );
        for t in [0.35f32, 0.4, 0.45, 0.5, 0.55, 0.6] {
            let miss = same.partition_point(|s| *s < t) as f32 / same.len() as f32;
            let false_alarm = 1.0 - different.partition_point(|s| *s < t) as f32 / different.len() as f32;
            print!("   at {t:.2}: split {:.1}% merged {:.2}% |", miss * 100.0, false_alarm * 100.0);
        }
        println!();
    }

    simulate_meetings(&encoder, &audio);
}

/// A tiny deterministic random number generator, so runs can be compared.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn unit(&mut self) -> f32 {
        (self.next() % 1_000_000) as f32 / 1_000_000.0
    }
}

/// Purity: how often an utterance carries the label that most of its label-mates' true speaker has.
fn purity(found: &[usize], truth: &[usize]) -> f32 {
    let labels = found.iter().copied().max().unwrap_or(0) + 1;
    let people = truth.iter().copied().max().unwrap_or(0) + 1;
    let mut table = vec![vec![0usize; people]; labels];
    for (f, t) in found.iter().zip(truth) {
        table[*f][*t] += 1;
    }
    table.iter().map(|row| row.iter().copied().max().unwrap_or(0)).sum::<usize>() as f32 / found.len() as f32
}

/// Simulated meetings: utterances of random length from 2 to 6 people in random order. Reports
/// how well labelling on the spot works, and how much the clean-up at the end improves it.
fn simulate_meetings(encoder: &SpeakerEncoder, audio: &[Vec<Vec<f32>>]) {
    use tacet_assist::speakers::{relabel, SpeakerBook};
    let mut rng = Rng(0x9E3779B97F4A7C15);
    let meetings = 60;
    struct Utt {
        truth: usize,
        seconds: f32,
        print: Option<Vec<f32>>,
    }
    let mut all: Vec<Vec<Utt>> = Vec::new();
    for _ in 0..meetings {
        let people = 2 + rng.below(5);
        let mut cast: Vec<usize> = Vec::new();
        while cast.len() < people {
            let s = rng.below(audio.len());
            if !cast.contains(&s) {
                cast.push(s);
            }
        }
        let mut utts = Vec::new();
        for _ in 0..40 {
            let who = rng.below(people);
            let source = &audio[cast[who]][rng.below(audio[cast[who]].len())];
            // Mostly short remarks, sometimes long ones, as in conversation.
            let seconds = if rng.unit() < 0.25 { 0.4 + rng.unit() * 0.8 } else { 1.2 + rng.unit() * rng.unit() * 9.0 };
            let n = ((seconds * SPEECH_RATE as f32) as usize).min(source.len());
            let start = rng.below(source.len() - n + 1);
            let piece = &source[start..start + n];
            utts.push(Utt { truth: who, seconds: n as f32 / SPEECH_RATE as f32, print: encoder.voiceprint(piece) });
        }
        all.push(utts);
    }

    println!("\nSimulated meetings ({meetings} meetings, 40 utterances each, 2 to 6 people):");
    let mut live_pure = 0.0;
    let mut live_cover = 0.0;
    let mut live_count_right = 0;
    let mut live_extra = 0i64;
    for utts in &all {
        let truth: Vec<usize> = utts.iter().map(|u| u.truth).collect();
        let mut book = SpeakerBook::new();
        let mut t = 0.0f64;
        let found: Vec<usize> = utts
            .iter()
            .map(|u| {
                let label = book.assign(u.print.as_deref(), t, t + u.seconds as f64);
                t += u.seconds as f64 + 0.6;
                label
            })
            .collect();
        let people = truth.iter().copied().max().unwrap() + 1;
        live_pure += purity(&found, &truth);
        live_cover += purity(&truth, &found);
        live_count_right += (book.len() == people) as usize;
        live_extra += book.len() as i64 - people as i64;
    }
    let m = meetings as f32;
    println!(
        "  on the spot:           labels pure {:.1}%, speakers whole {:.1}%, right head-count in {} of {meetings}, {:+.2} speakers on average",
        live_pure / m * 100.0,
        live_cover / m * 100.0,
        live_count_right,
        live_extra as f32 / m
    );
    for threshold in [0.30f32, 0.34, 0.38, 0.42, 0.46, 0.50] {
        let mut pure = 0.0;
        let mut cover = 0.0;
        let mut right = 0;
        let mut extra = 0i64;
        for utts in &all {
            let truth: Vec<usize> = utts.iter().map(|u| u.truth).collect();
            let prints: Vec<Option<Vec<f32>>> = utts.iter().map(|u| u.print.clone()).collect();
            let seconds: Vec<f32> = utts.iter().map(|u| u.seconds).collect();
            let found = relabel(&prints, &seconds, threshold);
            let people = truth.iter().copied().max().unwrap() + 1;
            let count = found.iter().copied().max().unwrap() + 1;
            pure += purity(&found, &truth);
            cover += purity(&truth, &found);
            right += (count == people) as usize;
            extra += count as i64 - people as i64;
        }
        println!(
            "  cleaned up at {threshold:.2}:    labels pure {:.1}%, speakers whole {:.1}%, right head-count in {right} of {meetings}, {:+.2} speakers on average",
            pure / m * 100.0,
            cover / m * 100.0,
            extra as f32 / m
        );
    }
}
