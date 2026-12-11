//! Measures true ASR Word Error Rate (WER) on Tacet's `eval/out/testset/wer` benchmark
//! using Tacet's own local speech recognition engine (`moonshine-base-en`, `parakeet-v3`, etc.).
//!
//! Pass `unprocessed` as `<run_dir>` to score raw `mic.wav` files, or a processed batch run
//! directory containing `<item>.wav` outputs.
//!
//! Usage:
//!   cargo run --release -p tacet-assist --example wer_eval -- <models_dir> <testset/wer> <run_dir|unprocessed> [model_id]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use serde::Deserialize;
use tacet_assist::audio::read_audio;
use tacet_assist::models::ModelStore;
use tacet_assist::speech::Speech;
use tacet_assist::transcribe::TranscriberOptions;

#[derive(Deserialize)]
struct Meta {
    condition: String,
    text: String,
}

fn words(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| !(c.is_alphanumeric() || c == '\''))
        .filter(|w| !w.is_empty())
        .map(|w| w.to_string())
        .collect()
}

fn edit_ops(said: &[String], heard: &[String]) -> (usize, usize, usize) {
    let (n, m) = (said.len(), heard.len());
    let mut row: Vec<(usize, usize, usize, usize)> = (0..=m).map(|j| (j, 0, 0, j)).collect();
    for i in 1..=n {
        let mut next = Vec::with_capacity(m + 1);
        next.push((i, 0, i, 0));
        for j in 1..=m {
            let diag = row[j - 1];
            let best = if said[i - 1] == heard[j - 1] {
                diag
            } else {
                let sub = (diag.0 + 1, diag.1 + 1, diag.2, diag.3);
                let del = (row[j].0 + 1, row[j].1, row[j].2 + 1, row[j].3);
                let ins = (next[j - 1].0 + 1, next[j - 1].1, next[j - 1].2, next[j - 1].3 + 1);
                [sub, del, ins].into_iter().min_by_key(|c| c.0).unwrap()
            };
            next.push(best);
        }
        row = next;
    }
    (row[m].1, row[m].2, row[m].3)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        eprintln!("Usage: wer_eval <models_dir> <testset/wer> <run_dir|unprocessed> [model_id]");
        std::process::exit(2);
    }
    let store = ModelStore::new(&args[1]);
    let speech = Speech::new(store);
    let testset_wer = Path::new(&args[2]);
    let run_arg = &args[3];
    let model = args.get(4).cloned();
    let transcriber = speech
        .transcriber(&TranscriberOptions { model, ..Default::default() })
        .expect("could not load transcriber");

    let mut items: Vec<PathBuf> = std::fs::read_dir(testset_wer)
        .expect("reading testset/wer")
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir() && p.join("meta.json").is_file())
        .collect();
    items.sort();

    let t0 = Instant::now();
    // condition -> (ref_words, sub, del, ins, n)
    let mut by_cond: BTreeMap<String, (usize, usize, usize, usize, usize)> = BTreeMap::new();
    let mut total = (0usize, 0usize, 0usize, 0usize, 0usize);

    for item in &items {
        let meta: Meta = serde_json::from_str(&std::fs::read_to_string(item.join("meta.json")).unwrap()).unwrap();
        let wav = if run_arg == "unprocessed" {
            item.join("mic.wav")
        } else {
            let name = item.file_name().unwrap().to_string_lossy();
            let direct = Path::new(run_arg).join(format!("{name}.wav"));
            let nested = Path::new(run_arg).join("wer").join(format!("{name}.wav"));
            if direct.is_file() {
                direct
            } else if nested.is_file() {
                nested
            } else {
                continue;
            }
        };
        let audio = read_audio(&wav).unwrap_or_else(|e| panic!("reading {}: {e:#}", wav.display())).into_speech_rate();
        let rec = transcriber.recognise(&audio);
        let r_words = words(&meta.text);
        let h_words = words(&rec.text);
        let (s, d, i) = edit_ops(&r_words, &h_words);
        let e = by_cond.entry(meta.condition).or_default();
        e.0 += r_words.len();
        e.1 += s;
        e.2 += d;
        e.3 += i;
        e.4 += 1;
        total.0 += r_words.len();
        total.1 += s;
        total.2 += d;
        total.3 += i;
        total.4 += 1;
    }

    println!("== WER ({run_arg}, model={}, {} items, {:.1}s) ==", transcriber.spec().id, total.4, t0.elapsed().as_secs_f64());
    for (cond, (w, s, d, i, n)) in &by_cond {
        let wer = 100.0 * (*s + *d + *i) as f64 / (*w).max(1) as f64;
        println!("  {cond:18} (n={n:2}, words={w:4}): WER {wer:5.2}% (sub={s:3}, del={d:3}, ins={i:3})");
    }
    let overall = 100.0 * (total.1 + total.2 + total.3) as f64 / total.0.max(1) as f64;
    println!("  OVERALL            (n={:2}, words={:4}): WER {overall:5.2}% (sub={:3}, del={:3}, ins={:3})", total.4, total.0, total.1, total.2, total.3);
}
