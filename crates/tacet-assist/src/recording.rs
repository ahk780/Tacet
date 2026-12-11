//! Transcribing a recording that already exists: a file someone brings along, or a meeting
//! recorded earlier.
//!
//! Unlike a live meeting there is no hurry, and the whole recording can be looked at together:
//! speech is found first, then the speaker finder decides where one person stops and the next
//! begins, and only then is each stretch of one voice turned into text. The order matters: the
//! speech models follow one voice and lose words when handed two people at once.

use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

use crate::audio::{self, SPEECH_RATE};
use crate::live::number_unnamed_speakers;
use crate::segment::{utterances, SegmenterOptions, Utterance};
use crate::speakers::{
    average_voiceprints, change_points, relabel, speaker_during, DiarizerOptions, Turn, VoiceDirectory,
    SAME_SPEAKER_GROUPS,
};
use crate::speech::Speech;
use crate::transcribe::{Recognition, TranscriberOptions, Word};
use crate::transcript::{Channel, Segment, Transcript, ME};

/// How a recording is transcribed.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct RecordingOptions {
    pub transcriber: TranscriberOptions,
    pub segmenter: SegmenterOptions,
    /// Find out who spoke when.
    pub label_speakers: bool,
    pub diarizer: DiarizerOptions,
    /// For a stereo recording made by Tacet itself: the left side is the user, the right side
    /// everyone else.
    pub me_on_the_left: bool,
    /// The user's name, for `me_on_the_left`.
    pub my_name: String,
    /// Known named voiceprints from past meetings for automatic returning-speaker recognition.
    #[serde(skip)]
    pub known_voices: VoiceDirectory,
}

impl Default for RecordingOptions {
    fn default() -> Self {
        Self {
            transcriber: TranscriberOptions::default(),
            segmenter: SegmenterOptions::default(),
            label_speakers: true,
            diarizer: DiarizerOptions::default(),
            me_on_the_left: false,
            my_name: "Me".to_string(),
            known_voices: VoiceDirectory::default(),
        }
    }
}

/// What is being done to a recording.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RecordingStage {
    Reading,
    FindingSpeech,
    FindingSpeakers,
    Transcribing,
    Done,
}

/// Progress of a transcription: the stage and how much of it is done (0..1).
#[derive(Clone, Copy, Debug, Serialize)]
pub struct RecordingProgress {
    pub stage: RecordingStage,
    pub done: f64,
}

/// The result of transcribing a recording.
#[derive(Clone, Debug)]
pub struct RecordingOutcome {
    pub transcript: Transcript,
    /// Length of the recording in seconds.
    pub seconds: f64,
    /// Unit-length voiceprint centroid per speaker key from this recording.
    pub speaker_prints: HashMap<String, Vec<f32>>,
}

/// Transcribe an audio file.
pub fn transcribe_file(
    speech: &Speech,
    path: &Path,
    options: &RecordingOptions,
    progress: &mut dyn FnMut(RecordingProgress),
    cancel: &AtomicBool,
) -> Result<RecordingOutcome> {
    progress(RecordingProgress { stage: RecordingStage::Reading, done: 0.0 });
    if options.me_on_the_left {
        if let Some((left, right, rate)) = read_two_sides(path)? {
            let seconds = left.len().max(right.len()) as f64 / rate as f64;
            let mut left = audio::to_speech_rate(&left, rate);
            let mut right = audio::to_speech_rate(&right, rate);
            bring_up(&mut left);
            bring_up(&mut right);
            let mut transcript = Transcript::new();
            let mut speaker_prints = HashMap::new();
            transcript.ensure_speaker(ME, &options.my_name);
            let mine = Options { label_speakers: false, ..Options::from(options) };
            add_side(speech, &left, Channel::Me, &mine, (0.0, 0.4), progress, cancel, &mut transcript, &mut speaker_prints)?;
            add_side(speech, &right, Channel::Them, &Options::from(options), (0.4, 1.0), progress, cancel, &mut transcript, &mut speaker_prints)?;
            options.known_voices.apply_to_transcript(&mut transcript, &speaker_prints);
            number_unnamed_speakers(&mut transcript);
            progress(RecordingProgress { stage: RecordingStage::Done, done: 1.0 });
            return Ok(RecordingOutcome { transcript, seconds, speaker_prints });
        }
    }
    let audio = audio::read_audio(path)?;
    let seconds = audio.seconds();
    let mut samples = audio.into_speech_rate();
    bring_up(&mut samples);
    let mut transcript = Transcript::new();
    let mut speaker_prints = HashMap::new();
    add_side(speech, &samples, Channel::File, &Options::from(options), (0.0, 1.0), progress, cancel, &mut transcript, &mut speaker_prints)?;
    options.known_voices.apply_to_transcript(&mut transcript, &speaker_prints);
    number_unnamed_speakers(&mut transcript);
    progress(RecordingProgress { stage: RecordingStage::Done, done: 1.0 });
    Ok(RecordingOutcome { transcript, seconds, speaker_prints })
}

/// Make a very quiet recording louder before it is listened to: the speech detector misses
/// sentences that lie 50 dB and more below full scale. The loudest moments are brought to a
/// quarter of full scale; a recording that is loud enough, or holds nothing but faint noise,
/// is left as it is.
pub fn bring_up(samples: &mut [f32]) {
    const LOUD_ENOUGH: f32 = 0.1;
    const TO: f32 = 0.25;
    const AT_MOST: f32 = 30.0;
    const ONLY_NOISE: f32 = 0.001;
    // The level only one sample in a thousand exceeds, from at most 200 000 samples spread
    // over the recording: a click or two does not count as loud.
    let step = (samples.len() / 200_000).max(1);
    let mut levels: Vec<f32> = samples.iter().step_by(step).map(|s| s.abs()).filter(|s| s.is_finite()).collect();
    if levels.is_empty() {
        return;
    }
    let at = (levels.len() - 1) * 999 / 1000;
    let (_, loudest, _) = levels.select_nth_unstable_by(at, |a, b| a.total_cmp(b));
    let loudest = *loudest;
    if loudest >= LOUD_ENOUGH || loudest < ONLY_NOISE {
        return;
    }
    let gain = (TO / loudest).min(AT_MOST);
    // A click that stood out of the quiet recording is cut off at full scale.
    for sample in samples.iter_mut() {
        *sample = (*sample * gain).clamp(-1.0, 1.0);
    }
}

/// Transcribe 16 kHz mono audio.
pub fn transcribe_samples(
    speech: &Speech,
    samples: &[f32],
    options: &RecordingOptions,
    progress: &mut dyn FnMut(RecordingProgress),
    cancel: &AtomicBool,
) -> Result<Transcript> {
    let mut transcript = Transcript::new();
    let mut speaker_prints = HashMap::new();
    add_side(speech, samples, Channel::File, &Options::from(options), (0.0, 1.0), progress, cancel, &mut transcript, &mut speaker_prints)?;
    options.known_voices.apply_to_transcript(&mut transcript, &speaker_prints);
    number_unnamed_speakers(&mut transcript);
    progress(RecordingProgress { stage: RecordingStage::Done, done: 1.0 });
    Ok(transcript)
}

/// The options that matter for one side of a recording.
struct Options {
    transcriber: TranscriberOptions,
    segmenter: SegmenterOptions,
    label_speakers: bool,
    diarizer: DiarizerOptions,
}

impl From<&RecordingOptions> for Options {
    fn from(o: &RecordingOptions) -> Self {
        Self {
            transcriber: o.transcriber.clone(),
            segmenter: o.segmenter.clone(),
            label_speakers: o.label_speakers,
            diarizer: o.diarizer.clone(),
        }
    }
}

/// Transcribe one stream and add its utterances to `transcript`. `span` is the part of the
/// overall progress (0..1) this stream accounts for.
#[allow(clippy::too_many_arguments)]
fn add_side(
    speech: &Speech,
    samples: &[f32],
    channel: Channel,
    options: &Options,
    span: (f64, f64),
    progress: &mut dyn FnMut(RecordingProgress),
    cancel: &AtomicBool,
    transcript: &mut Transcript,
    speaker_prints: &mut HashMap<String, Vec<f32>>,
) -> Result<()> {
    let within = |done: f64| span.0 + (span.1 - span.0) * done.clamp(0.0, 1.0);
    progress(RecordingProgress { stage: RecordingStage::FindingSpeech, done: within(0.0) });
    let found: Vec<Utterance> = utterances(speech.store(), &options.segmenter, samples)?;
    if cancel.load(Ordering::Relaxed) {
        bail!("Cancelled.");
    }

    // Who spoke when. Finding out is a quarter of the work, transcribing the rest.
    let tell_apart = options.label_speakers && channel != Channel::Me && !found.is_empty();
    let share = if tell_apart { 0.25 } else { 0.0 };
    let turns: Vec<Turn> = if tell_apart {
        match speech.diarizer(&options.diarizer) {
            Ok(diarizer) => diarizer.turns(samples, |step, steps| {
                progress(RecordingProgress {
                    stage: RecordingStage::FindingSpeakers,
                    done: within(share * step as f64 / steps.max(1) as f64),
                });
            }),
            Err(e) => {
                log::warn!("speakers will not be told apart: {e:#}");
                Vec::new()
            }
        }
    } else {
        Vec::new()
    };
    if cancel.load(Ordering::Relaxed) {
        bail!("Cancelled.");
    }

    // One voice per piece. `origins` remembers which utterance each piece was cut from.
    let mut pieces: Vec<Utterance> = Vec::with_capacity(found.len());
    let mut origins: Vec<usize> = Vec::with_capacity(found.len());
    for (origin, utterance) in found.into_iter().enumerate() {
        let points = change_points(&turns, utterance.start_seconds(), utterance.samples.len());
        let parts = utterance.cut(&points);
        origins.extend(std::iter::repeat(origin).take(parts.len()));
        pieces.extend(parts);
    }

    let transcriber = speech.transcriber(&options.transcriber)?;
    let total: usize = pieces.iter().map(|u| u.samples.len()).sum();
    let mut done = 0usize;
    let mut lines: Vec<Line> = Vec::with_capacity(pieces.len());
    for (piece, &origin) in pieces.iter().zip(&origins) {
        if cancel.load(Ordering::Relaxed) {
            bail!("Cancelled.");
        }
        let recognition = transcriber.recognise(&piece.samples);
        done += piece.samples.len();
        progress(RecordingProgress {
            stage: RecordingStage::Transcribing,
            done: within(share + (1.0 - share) * done as f64 / total.max(1) as f64),
        });
        if !recognition.text.chars().any(|c| c.is_alphanumeric()) {
            continue;
        }
        let (start, end) = (piece.start_seconds(), piece.end_seconds());
        lines.push(Line {
            origin,
            // The speaker finder's own answer, replaced below when voices can be compared.
            speaker: speaker_during(&turns, start, end).unwrap_or(0),
            start,
            end,
            text: recognition.text,
            words: recognition
                .words
                .into_iter()
                .map(|w| Word { text: w.text, start: w.start + start, end: (w.end + start).min(end) })
                .collect(),
            language: recognition.language,
        });
    }

    // Decide who is who: the voiceprint of every line is taken and all of them are grouped
    // together, with the same rules that label a live meeting.
    if !turns.is_empty() {
        if let Ok(encoder) = speech.encoder() {
            let mut prints = Vec::with_capacity(lines.len());
            let mut lengths = Vec::with_capacity(lines.len());
            for line in &lines {
                let from = ((line.start * SPEECH_RATE as f64) as usize).min(samples.len());
                let to = ((line.end * SPEECH_RATE as f64) as usize).clamp(from, samples.len());
                prints.push(encoder.voiceprint(&samples[from..to]));
                lengths.push((line.end - line.start) as f32);
            }
            if prints.iter().any(|p| p.is_some()) {
                let labels = relabel(&prints, &lengths, SAME_SPEAKER_GROUPS);
                let mut grouped: HashMap<usize, Vec<(&[f32], f32)>> = HashMap::new();
                for ((line, label), (print, len)) in lines.iter_mut().zip(labels).zip(prints.iter().zip(&lengths)) {
                    line.speaker = label;
                    if let Some(p) = print.as_deref() {
                        grouped.entry(label).or_default().push((p, *len));
                    }
                }
                for (label, items) in grouped {
                    if let Some(centroid) = average_voiceprints(items) {
                        speaker_prints.insert(format!("s{}", label + 1), centroid);
                    }
                }
            }
        }
        // The speaker finder sometimes hears a change of voice where there is none, and its
        // cut may fall inside a word ("thanks for joining." / "Winning the call today.").
        lines = undo_cuts_between_the_same_voice(lines, |start, end| {
            let from = ((start * SPEECH_RATE as f64).round() as usize).min(samples.len());
            let to = ((end * SPEECH_RATE as f64).round() as usize).clamp(from, samples.len());
            transcriber.recognise(&samples[from..to])
        });
    }

    for line in lines {
        let (key, name) = match channel {
            Channel::Me => (ME.to_string(), String::new()),
            _ => (format!("s{}", line.speaker + 1), format!("Speaker {}", line.speaker + 1)),
        };
        if channel != Channel::Me {
            transcript.ensure_speaker(&key, &name);
        }
        transcript.add(Segment {
            id: 0,
            channel,
            speaker: key,
            start: line.start,
            end: line.end,
            text: line.text,
            words: line.words,
            language: line.language,
            translation: None,
        });
    }
    Ok(())
}

/// Where an utterance was cut for a change of voice and both sides turned out to be the same
/// voice, the cut separated nothing: the stretch is heard again whole and becomes one line.
/// `hear` recognises the recording between two times (seconds).
fn undo_cuts_between_the_same_voice(lines: Vec<Line>, mut hear: impl FnMut(f64, f64) -> Recognition) -> Vec<Line> {
    let mut joined: Vec<Line> = Vec::with_capacity(lines.len());
    for line in lines {
        let Some(last) = joined.last_mut().filter(|last| last.origin == line.origin && last.speaker == line.speaker) else {
            joined.push(line);
            continue;
        };
        let whole = hear(last.start, line.end);
        if whole.text.chars().any(|c| c.is_alphanumeric()) {
            let start = last.start;
            last.text = whole.text;
            last.words = whole.words.into_iter().map(|w| Word { text: w.text, start: w.start + start, end: (w.end + start).min(line.end) }).collect();
            last.language = whole.language.or(last.language.take());
        } else {
            // Heard whole it says nothing (it should not happen): keep what the halves said.
            last.text = format!("{} {}", last.text, line.text);
            last.words.extend(line.words);
        }
        last.end = line.end;
    }
    joined
}

/// One transcribed piece: a stretch of one voice.
struct Line {
    /// The utterance (a stretch of speech between two silences) this piece was cut from.
    origin: usize,
    speaker: usize,
    start: f64,
    end: f64,
    text: String,
    words: Vec<Word>,
    language: Option<String>,
}

/// Read a two-channel file in any supported format as two separate streams. `None` when the file is not stereo.
fn read_two_sides(path: &Path) -> Result<Option<(Vec<f32>, Vec<f32>, u32)>> {
    crate::audio::read_audio_stereo(path)
}

#[cfg(test)]
mod tests {
    use super::{bring_up, undo_cuts_between_the_same_voice, Line};
    use crate::transcribe::Recognition;

    fn line(origin: usize, speaker: usize, start: f64, end: f64, text: &str) -> Line {
        Line { origin, speaker, start, end, text: text.into(), words: Vec::new(), language: None }
    }

    #[test]
    fn a_cut_between_two_pieces_of_the_same_voice_is_undone() {
        let lines = vec![
            // One utterance cut in two, both halves the same voice: a cut that separated nothing.
            line(0, 0, 0.2, 2.0, "Good morning and thanks for joining."),
            line(0, 0, 2.0, 3.4, "Winning the call today."),
            // One utterance cut where the voice really changes: stays cut.
            line(1, 1, 4.0, 6.0, "Shall we start?"),
            line(1, 2, 6.0, 7.5, "Yes."),
            // The same voice again, but after a silence (another utterance): stays apart.
            line(2, 2, 9.0, 10.0, "Here are the numbers."),
            // Cut in three, the same voice throughout.
            line(3, 0, 12.0, 13.0, "One"),
            line(3, 0, 13.0, 14.0, "two"),
            line(3, 0, 14.0, 15.0, "three."),
        ];
        let mut asked = Vec::new();
        let joined = undo_cuts_between_the_same_voice(lines, |start, end| {
            asked.push((start, end));
            let text = if start < 1.0 { "Good morning and thanks for joining the call today." } else { "One, two, three." };
            Recognition { text: text.into(), words: Vec::new(), language: None, confidence: None }
        });
        let seen: Vec<(usize, f64, f64, &str)> = joined.iter().map(|l| (l.speaker, l.start, l.end, l.text.as_str())).collect();
        assert_eq!(
            seen,
            [
                (0, 0.2, 3.4, "Good morning and thanks for joining the call today."),
                (1, 4.0, 6.0, "Shall we start?"),
                (2, 6.0, 7.5, "Yes."),
                (2, 9.0, 10.0, "Here are the numbers."),
                (0, 12.0, 15.0, "One, two, three."),
            ]
        );
        // Each joined stretch was heard again from its beginning to its end.
        assert_eq!(asked, [(0.2, 3.4), (12.0, 14.0), (12.0, 15.0)]);
    }

    /// A second of sound whose loudest moments are at `peak`.
    fn sound(peak: f32) -> Vec<f32> {
        (0..16_000).map(|i| (i as f32 * 0.05).sin() * peak).collect()
    }

    fn loudest(samples: &[f32]) -> f32 {
        samples.iter().fold(0.0, |m, s| m.max(s.abs()))
    }

    #[test]
    fn only_very_quiet_recordings_are_made_louder() {
        // Loud enough: untouched.
        let mut normal = sound(0.3);
        bring_up(&mut normal);
        assert!((loudest(&normal) - 0.3).abs() < 1e-3);

        // Quiet: its loudest moments come to a quarter of full scale.
        let mut quiet = sound(0.01);
        bring_up(&mut quiet);
        assert!((loudest(&quiet) - 0.25).abs() < 0.01, "{}", loudest(&quiet));

        // Very quiet: no more than thirty times louder.
        let mut faint = sound(0.002);
        bring_up(&mut faint);
        assert!((loudest(&faint) - 0.06).abs() < 0.005, "{}", loudest(&faint));

        // Nothing but faint noise, or nothing at all: left alone.
        let mut noise = sound(0.0005);
        bring_up(&mut noise);
        assert!((loudest(&noise) - 0.0005).abs() < 1e-5);
        let mut silence = vec![0.0f32; 16_000];
        bring_up(&mut silence);
        assert_eq!(loudest(&silence), 0.0);
        bring_up(&mut []);

        // One click in a quiet recording does not make it "loud enough".
        let mut clicked = sound(0.01);
        clicked[8_000] = 0.9;
        bring_up(&mut clicked);
        assert!(clicked[0..7_000].iter().fold(0f32, |m, s| m.max(s.abs())) > 0.2);
    }
}
