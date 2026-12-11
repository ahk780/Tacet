//! Transcribing a meeting while it happens.
//!
//! Two streams of audio are followed: the user's own microphone ("me") and the sound the
//! computer plays ("them", the other people in the call). Each is cut into utterances, every
//! utterance is turned into text, and the utterances of the other side are labelled by voice.
//!
//! All the work happens on one background thread. Feeding audio never waits for it.

use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::{anyhow, Context, Result};
use serde::{Deserialize, Serialize};

use crate::audio::{RateConverter, SPEECH_RATE};
use crate::segment::{Segmenter, SegmenterOptions, Utterance};
use crate::speakers::{
    average_voiceprints, change_points, relabel, Diarizer, DiarizerOptions, SpeakerBook, SpeakerEncoder, VoiceDirectory,
    SAME_SPEAKER_GROUPS,
};
use crate::speech::Speech;
use crate::transcribe::{Transcriber, TranscriberOptions, Word};
use crate::transcript::{Channel, Segment, Speaker, Transcript, ME};

/// How a live session behaves.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct LiveOptions {
    pub transcriber: TranscriberOptions,
    pub segmenter: SegmenterOptions,
    /// Tell the other people apart by voice ("Speaker 1", "Speaker 2", …).
    pub label_speakers: bool,
    /// Show text while someone is still speaking.
    pub interim: bool,
    /// The user's name in the transcript.
    pub my_name: String,
    /// Audio arrives as it is spoken (true), or as fast as it can be read (false, for files
    /// and tests). When true the two streams are kept aligned to the clock.
    pub realtime: bool,
    /// Keep the audio of the meeting in this folder.
    pub record_to: Option<PathBuf>,
    /// Known named voiceprints from past meetings for automatic returning-speaker recognition.
    #[serde(skip)]
    pub known_voices: VoiceDirectory,
}

impl Default for LiveOptions {
    fn default() -> Self {
        Self {
            transcriber: TranscriberOptions::default(),
            segmenter: SegmenterOptions::default(),
            label_speakers: true,
            interim: true,
            my_name: "Me".to_string(),
            realtime: true,
            record_to: None,
            known_voices: VoiceDirectory::default(),
        }
    }
}

/// What a session reports while it runs.
#[derive(Clone, Debug, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum LiveEvent {
    /// The text so far of an utterance that is still being spoken, from `start` to `end`
    /// seconds. Replaces the previous interim text of the same channel; empty text means
    /// "nothing in progress any more".
    ///
    /// The last words of `text` are a guess that often changes as more is heard. `settled` is
    /// the beginning of `text` that two guesses in a row agreed on, and seldom changes.
    Interim { channel: Channel, start: f64, end: f64, text: String, settled: String },
    /// A finished utterance was added to the transcript.
    Segment { segment: Segment },
    /// Someone new started to speak.
    Speaker { speaker: Speaker },
}

/// Numbers about a running session.
#[derive(Clone, Debug, Default, Serialize)]
pub struct LiveStatus {
    /// Seconds of audio received per channel (me, them).
    pub seconds: [f64; 2],
    pub segments: u64,
    /// Seconds of speech waiting to be turned into text. Stays near zero on a computer that
    /// keeps up.
    pub backlog_seconds: f64,
    pub me_speaking: bool,
    pub them_speaking: bool,
    /// Share of one processor core the transcription has used so far.
    pub load: f64,
}

/// What a finished session leaves behind.
#[derive(Debug)]
pub struct LiveOutcome {
    pub transcript: Transcript,
    /// The recording, when one was asked for and audio arrived.
    pub recording: Option<PathBuf>,
    /// Length of the meeting in seconds.
    pub seconds: f64,
    /// Unit-length voiceprint centroid per speaker key from this meeting.
    pub speaker_prints: HashMap<String, Vec<f32>>,
}

enum Message {
    Audio { channel: Channel, samples: Vec<f32>, rate: u32, at: Instant },
    Finish,
    Abort,
}

#[derive(Default)]
struct Shared {
    samples: [AtomicU64; 2],
    segments: AtomicU64,
    backlog_samples: AtomicU64,
    queued_samples: AtomicU64,
    speaking: [AtomicBool; 2],
    busy_micros: AtomicU64,
}

/// A running live transcription.
pub struct LiveSession {
    sender: Sender<Message>,
    worker: Option<JoinHandle<Result<LiveOutcome>>>,
    transcript: Arc<Mutex<Transcript>>,
    shared: Arc<Shared>,
    started: Instant,
}

fn lane_index(channel: Channel) -> usize {
    match channel {
        Channel::Me => 0,
        _ => 1,
    }
}

impl LiveSession {
    /// Load what is needed and start listening. `on_event` is called on the session's own
    /// thread, so it should hand events on quickly.
    pub fn start(
        speech: &Speech,
        options: LiveOptions,
        on_event: impl FnMut(LiveEvent) + Send + 'static,
    ) -> Result<Self> {
        let transcriber = speech.transcriber(&options.transcriber)?;
        let encoder = if options.label_speakers {
            match speech.encoder() {
                Ok(e) => Some(e),
                Err(e) => {
                    log::warn!("speakers will not be told apart: {e:#}");
                    None
                }
            }
        } else {
            None
        };
        // Several people share the other side of a call, and the speech model follows one
        // voice: with the speaker models installed, what they say is cut where the speaker
        // changes before it is transcribed.
        let splitter = match &encoder {
            Some(_) => speech.diarizer(&DiarizerOptions::default()).ok(),
            None => None,
        };
        let lanes = [
            Lane::new(Channel::Me, speech.segmenter(&options.segmenter)?),
            Lane::new(Channel::Them, speech.segmenter(&options.segmenter)?),
        ];
        if let Some(dir) = &options.record_to {
            std::fs::create_dir_all(dir).with_context(|| format!("Could not create {}", dir.display()))?;
        }

        let mut transcript = Transcript::new();
        transcript.ensure_speaker(ME, &options.my_name);
        let transcript = Arc::new(Mutex::new(transcript));
        let shared = Arc::new(Shared::default());
        let (sender, receiver) = mpsc::channel();
        let started = Instant::now();
        let mut worker = Worker {
            transcriber,
            encoder,
            splitter,
            book: SpeakerBook::new(),
            lanes,
            transcript: transcript.clone(),
            prints: Vec::new(),
            on_event: Box::new(on_event),
            started,
            options,
            shared: shared.clone(),
            ready: VecDeque::new(),
        };
        let handle = std::thread::Builder::new()
            .name("tacet-transcribe".into())
            .spawn(move || worker.run(receiver))
            .context("Could not start the transcription thread")?;
        Ok(Self { sender, worker: Some(handle), transcript, shared, started })
    }

    /// Hand over audio of one channel: mono samples at any rate. Never waits.
    pub fn feed(&self, channel: Channel, samples: &[f32], sample_rate: u32) {
        if samples.is_empty() || sample_rate == 0 {
            return;
        }
        self.shared.queued_samples.fetch_add(
            samples.len() as u64 * SPEECH_RATE as u64 / sample_rate as u64,
            Ordering::Relaxed,
        );
        let _ = self.sender.send(Message::Audio {
            channel,
            samples: samples.to_vec(),
            rate: sample_rate,
            at: Instant::now(),
        });
    }

    /// The transcript so far. It can be changed while the session runs, for instance to rename
    /// a speaker or to attach a translation.
    pub fn transcript(&self) -> Arc<Mutex<Transcript>> {
        self.transcript.clone()
    }

    pub fn status(&self) -> LiveStatus {
        let s = &self.shared;
        let rate = SPEECH_RATE as f64;
        let elapsed = self.started.elapsed().as_secs_f64().max(1e-3);
        LiveStatus {
            seconds: [
                s.samples[0].load(Ordering::Relaxed) as f64 / rate,
                s.samples[1].load(Ordering::Relaxed) as f64 / rate,
            ],
            segments: s.segments.load(Ordering::Relaxed),
            backlog_seconds: (s.backlog_samples.load(Ordering::Relaxed) + s.queued_samples.load(Ordering::Relaxed))
                as f64
                / rate,
            me_speaking: s.speaking[0].load(Ordering::Relaxed),
            them_speaking: s.speaking[1].load(Ordering::Relaxed),
            load: s.busy_micros.load(Ordering::Relaxed) as f64 / 1e6 / elapsed,
        }
    }

    /// Stop listening, finish what is still being worked on and tidy up the speaker labels.
    pub fn finish(mut self) -> Result<LiveOutcome> {
        let _ = self.sender.send(Message::Finish);
        let handle = self.worker.take().expect("finish is called once");
        handle.join().map_err(|_| anyhow!("The transcription thread stopped unexpectedly."))?
    }
}

impl Drop for LiveSession {
    fn drop(&mut self) {
        if let Some(handle) = self.worker.take() {
            let _ = self.sender.send(Message::Abort);
            let _ = handle.join();
        }
    }
}

/// One of the two streams.
struct Lane {
    channel: Channel,
    converter: Option<(u32, RateConverter)>,
    segmenter: Segmenter,
    scratch: Vec<f32>,
    started: bool,
    last_interim: Instant,
    interim_cost: Duration,
    interim_shown: bool,
    /// The previous guess at the utterance being spoken.
    previous_interim: String,
    recorder: Option<Recorder>,
}

impl Lane {
    fn new(channel: Channel, segmenter: Segmenter) -> Self {
        Self {
            channel,
            converter: None,
            segmenter,
            scratch: Vec::new(),
            started: false,
            last_interim: Instant::now(),
            interim_cost: Duration::ZERO,
            interim_shown: false,
            previous_interim: String::new(),
            recorder: None,
        }
    }

    fn file_name(&self) -> &'static str {
        match self.channel {
            Channel::Me => "me.wav",
            _ => "them.wav",
        }
    }
}

/// Writes one stream to a 16 kHz mono WAV file as it arrives.
struct Recorder {
    writer: hound::WavWriter<BufWriter<File>>,
    path: PathBuf,
}

impl Recorder {
    fn create(path: PathBuf) -> Result<Self> {
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: SPEECH_RATE,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let writer = hound::WavWriter::create(&path, spec)
            .with_context(|| format!("Could not create {}", path.display()))?;
        Ok(Self { writer, path })
    }

    fn write(&mut self, samples: &[f32]) -> Result<()> {
        for &s in samples {
            self.writer.write_sample((s.clamp(-1.0, 1.0) * 32767.0).round() as i16)?;
        }
        Ok(())
    }
}

struct Worker {
    transcriber: Arc<Transcriber>,
    encoder: Option<Arc<SpeakerEncoder>>,
    /// Finds changes of speaker inside an utterance of the other side.
    splitter: Option<Diarizer>,
    book: SpeakerBook,
    lanes: [Lane; 2],
    transcript: Arc<Mutex<Transcript>>,
    /// For every utterance of the other side: its segment, voiceprint and length.
    prints: Vec<(u64, Option<Vec<f32>>, f32)>,
    on_event: Box<dyn FnMut(LiveEvent) + Send>,
    started: Instant,
    options: LiveOptions,
    shared: Arc<Shared>,
    /// Finished utterances waiting to be turned into text, oldest first.
    ready: VecDeque<(Channel, Utterance)>,
}

impl Worker {
    fn run(&mut self, receiver: Receiver<Message>) -> Result<LiveOutcome> {
        let mut finishing = false;
        let mut aborted = false;
        while !finishing {
            // Take in all the audio that is waiting, so that speech detection never lags
            // behind, then do one piece of slow work and look again.
            match receiver.recv_timeout(Duration::from_millis(100)) {
                Ok(Message::Abort) => {
                    finishing = true;
                    aborted = true;
                }
                Ok(message) => finishing = self.accept(message),
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => finishing = true,
            }
            while !finishing {
                match receiver.try_recv() {
                    Ok(Message::Abort) => {
                        finishing = true;
                        aborted = true;
                    }
                    Ok(message) => finishing = self.accept(message),
                    Err(_) => break,
                }
            }
            if finishing {
                break;
            }
            if let Some((channel, utterance)) = self.ready.pop_front() {
                self.transcribe(channel, utterance);
            } else if self.options.interim {
                self.show_interim();
            }
            self.publish();
        }

        if !aborted {
            // The end: close what is being said, and finish the queue.
            for i in 0..self.lanes.len() {
                let mut finished = Vec::new();
                let lane = &mut self.lanes[i];
                if let Some((_, converter)) = lane.converter.as_mut() {
                    lane.scratch.clear();
                    converter.finish(&mut lane.scratch);
                    let tail = std::mem::take(&mut lane.scratch);
                    lane.segmenter.push(&tail, &mut finished);
                    lane.scratch = tail;
                }
                lane.segmenter.finish(&mut finished);
                let channel = lane.channel;
                self.ready.extend(finished.into_iter().map(|u| (channel, u)));
            }
            while let Some((channel, utterance)) = self.ready.pop_front() {
                self.transcribe(channel, utterance);
            }
            self.tidy_speakers();
        }
        let recording = self.close_recording()?;
        self.publish();

        let (transcript, speaker_prints) = {
            let mut t = self.transcript.lock().unwrap().clone();
            let mut by_key: HashMap<String, Vec<(&[f32], f32)>> = HashMap::new();
            for (seg_id, print, len) in &self.prints {
                let Some(p) = print.as_deref() else { continue };
                if let Some(seg) = t.segments.iter().find(|s| s.id == *seg_id) {
                    by_key.entry(seg.speaker.clone()).or_default().push((p, *len));
                }
            }
            let speaker_prints: HashMap<String, Vec<f32>> = by_key
                .into_iter()
                .filter_map(|(k, items)| average_voiceprints(items).map(|c| (k, c)))
                .collect();
            self.options.known_voices.apply_to_transcript(&mut t, &speaker_prints);
            number_unnamed_speakers(&mut t);
            (t, speaker_prints)
        };
        let heard = self.lanes.iter().map(|l| l.segmenter.position()).max().unwrap_or(0);
        let seconds = (heard as f64 / SPEECH_RATE as f64).max(transcript.duration());
        Ok(LiveOutcome { transcript, recording, seconds, speaker_prints })
    }

    /// Returns true when this was the request to finish.
    fn accept(&mut self, message: Message) -> bool {
        let Message::Audio { channel, samples, rate, at } = message else {
            return true;
        };
        let index = lane_index(channel);
        let expected_end = at.saturating_duration_since(self.started).as_secs_f64();
        let realtime = self.options.realtime;
        let record_to = self.options.record_to.clone();
        let lane = &mut self.lanes[index];

        // To 16 kHz.
        let rebuild = match &lane.converter {
            Some((r, _)) => *r != rate,
            None => true,
        };
        if rebuild {
            lane.converter = Some((rate, RateConverter::new(rate, SPEECH_RATE)));
        }
        lane.scratch.clear();
        let (_, converter) = lane.converter.as_mut().expect("just set");
        converter.push(&samples, &mut lane.scratch);
        self.shared
            .queued_samples
            .fetch_sub(
                (samples.len() as u64 * SPEECH_RATE as u64 / rate as u64)
                    .min(self.shared.queued_samples.load(Ordering::Relaxed)),
                Ordering::Relaxed,
            );

        let mut finished = Vec::new();
        // Keep the stream on the clock: if audio went missing (the device changed, the stream
        // started late), put silence where it would have been.
        if realtime {
            let end = (lane.segmenter.position() + lane.scratch.len() as u64) as f64 / SPEECH_RATE as f64;
            let behind = expected_end - end;
            let tolerance = if lane.started { 0.3 } else { 0.02 };
            if behind > tolerance {
                let silence = vec![0.0f32; (behind * SPEECH_RATE as f64) as usize];
                lane.segmenter.push(&silence, &mut finished);
                if let Some(recorder) = lane.recorder.as_mut() {
                    let _ = recorder.write(&silence);
                }
            }
        }
        lane.started = true;

        if lane.recorder.is_none() {
            if let Some(dir) = &record_to {
                match Recorder::create(dir.join(lane.file_name())) {
                    Ok(mut recorder) => {
                        // Silence up to now, so that both files start at the meeting's start.
                        let lead = vec![0.0f32; lane.segmenter.position() as usize];
                        let _ = recorder.write(&lead);
                        lane.recorder = Some(recorder);
                    }
                    Err(e) => log::warn!("the meeting is not being recorded: {e:#}"),
                }
            }
        }
        if let Some(recorder) = lane.recorder.as_mut() {
            if let Err(e) = recorder.write(&lane.scratch) {
                log::warn!("recording stopped: {e:#}");
                lane.recorder = None;
            }
        }

        let block = std::mem::take(&mut lane.scratch);
        lane.segmenter.push(&block, &mut finished);
        lane.scratch = block;
        self.shared.samples[index].store(lane.segmenter.position(), Ordering::Relaxed);
        self.shared.speaking[index].store(lane.segmenter.is_speaking(), Ordering::Relaxed);
        self.ready.extend(finished.into_iter().map(|u| (channel, u)));
        false
    }

    fn publish(&self) {
        let waiting: u64 = self.ready.iter().map(|(_, u)| u.samples.len() as u64).sum();
        self.shared.backlog_samples.store(waiting, Ordering::Relaxed);
    }

    fn emit(&mut self, event: LiveEvent) {
        (self.on_event)(event);
    }

    /// Turn a finished utterance into lines of the transcript: one, unless the speaker changed
    /// in the middle of it.
    fn transcribe(&mut self, channel: Channel, utterance: Utterance) {
        let index = lane_index(channel);
        let (start, end) = (utterance.start_seconds(), utterance.end_seconds());
        let parts = match &self.splitter {
            // Shorter than this, there is no room for two people to say something each.
            Some(splitter) if channel != Channel::Me && utterance.samples.len() >= SPEECH_RATE as usize * 5 / 2 => {
                let began = Instant::now();
                let turns = splitter.turns(&utterance.samples, |_, _| {});
                let points = change_points(&turns, 0.0, utterance.samples.len());
                self.count_work(began);
                utterance.cut(&points)
            }
            _ => vec![utterance],
        };
        let mut lines: Vec<Option<LiveEvent>> = parts.into_iter().map(|part| self.transcribe_part(channel, part)).collect();

        // Whatever was shown as "being said" on this channel is now settled.
        if self.lanes[index].interim_shown {
            self.lanes[index].interim_shown = false;
            self.lanes[index].previous_interim.clear();
            self.emit(LiveEvent::Interim { channel, start, end, text: String::new(), settled: String::new() });
        }
        for line in lines.drain(..).flatten() {
            self.emit(line);
        }
    }

    /// Turn a stretch of one voice into a line of the transcript.
    fn transcribe_part(&mut self, channel: Channel, utterance: Utterance) -> Option<LiveEvent> {
        let began = Instant::now();
        let recognition = self.transcriber.recognise(&utterance.samples);
        let start = utterance.start_seconds();
        let end = utterance.end_seconds();
        let has_text = recognition.text.chars().any(|c| c.is_alphanumeric());
        if !has_text {
            self.count_work(began);
            return None;
        }

        let speaker = match channel {
            Channel::Me => {
                if self.is_echo_of_them(&recognition.text, start, end) {
                    log::debug!("dropped an echo of the other side: {}", recognition.text);
                    self.count_work(began);
                    return None;
                }
                ME.to_string()
            }
            _ => {
                let print = self.encoder.as_ref().and_then(|e| e.voiceprint(&utterance.samples));
                let (key, default_name) = if self.encoder.is_some() {
                    let number = self.book.assign(print.as_deref(), start, end);
                    (format!("s{}", number + 1), format!("Speaker {}", number + 1))
                } else {
                    ("them".to_string(), "Others".to_string())
                };
                let (is_new, shown_name) = {
                    let mut transcript = self.transcript.lock().unwrap();
                    let is_new = !transcript.speakers.iter().any(|s| s.key == key);
                    let recognised = if is_new && (end - start) >= 1.5 {
                        print
                            .as_deref()
                            .and_then(|p| self.options.known_voices.identify(p))
                            .map(|(n, _)| n.to_string())
                            .filter(|n| !transcript.speakers.iter().any(|s| s.name.eq_ignore_ascii_case(n)))
                    } else {
                        None
                    };
                    let shown = recognised.unwrap_or(default_name);
                    transcript.ensure_speaker(&key, &shown);
                    (is_new, shown)
                };
                if is_new {
                    self.emit(LiveEvent::Speaker { speaker: Speaker { key: key.clone(), name: shown_name } });
                }
                self.prints.push((u64::MAX, print, (end - start) as f32));
                key
            }
        };

        let words: Vec<Word> = recognition
            .words
            .into_iter()
            .map(|w| Word { text: w.text, start: w.start + start, end: (w.end + start).min(end) })
            .collect();
        let mut segment = Segment {
            id: 0,
            channel,
            speaker,
            start,
            end,
            text: recognition.text,
            words,
            language: recognition.language,
            translation: None,
        };
        segment.id = self.transcript.lock().unwrap().add(segment.clone());
        if channel != Channel::Me {
            if let Some(last) = self.prints.last_mut() {
                last.0 = segment.id;
            }
        }
        self.shared.segments.fetch_add(1, Ordering::Relaxed);
        self.count_work(began);
        Some(LiveEvent::Segment { segment })
    }

    fn count_work(&self, began: Instant) {
        self.shared.busy_micros.fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
    }

    /// Without headphones the microphone hears the loudspeakers. The echo canceller removes
    /// nearly all of it, but a remainder can still be clear enough to be transcribed: a line of
    /// "mine" that repeats what the other side said at the same moment is dropped.
    fn is_echo_of_them(&self, text: &str, start: f64, end: f64) -> bool {
        let mine = plain_words(text);
        if mine.is_empty() {
            return false;
        }
        let transcript = self.transcript.lock().unwrap();
        let mut theirs: Vec<String> = transcript
            .segments
            .iter()
            .filter(|s| s.channel == Channel::Them && s.end > start - 3.0 && s.start < end + 1.5)
            .flat_map(|s| plain_words(&s.text))
            .collect();
        drop(transcript);
        // Also compare against the other side's live interim utterance in case our short echo
        // finishes slightly before their longer sentence ends.
        let them_lane = &self.lanes[lane_index(Channel::Them)];
        if !them_lane.previous_interim.is_empty() {
            theirs.extend(plain_words(&them_lane.previous_interim));
        }
        if theirs.is_empty() {
            return false;
        }
        if mine.len() <= 2 {
            // Short 1-2 word leaks: require an exact contiguous match in their simultaneous speech.
            return theirs.windows(mine.len()).any(|w| w == mine.as_slice());
        }
        let found = mine.iter().filter(|w| theirs.contains(w)).count();
        found as f32 / mine.len() as f32 >= 0.8
    }

    /// Show the text so far of an utterance that is still being spoken.
    fn show_interim(&mut self) {
        for index in 0..self.lanes.len() {
            let lane = &mut self.lanes[index];
            let channel = lane.channel;
            let Some(utterance) = lane.segmenter.in_progress() else {
                if lane.interim_shown {
                    // What sounded like speech was not: take the text back.
                    lane.interim_shown = false;
                    let start = lane.segmenter.position() as f64 / SPEECH_RATE as f64;
                    lane.previous_interim.clear();
                    self.emit(LiveEvent::Interim {
                        channel,
                        start,
                        end: start,
                        text: String::new(),
                        settled: String::new(),
                    });
                }
                continue;
            };
            // Often enough to feel live, seldom enough to leave the computer alone: no more
            // than a quarter of the time is spent on text that will be replaced anyway.
            let pause = Duration::from_millis(700).max(lane.interim_cost * 4);
            if utterance.samples.len() < SPEECH_RATE as usize * 6 / 10 || lane.last_interim.elapsed() < pause {
                continue;
            }
            let began = Instant::now();
            let recognition = self.transcriber.recognise(&utterance.samples);
            let lane = &mut self.lanes[index];
            lane.interim_cost = began.elapsed();
            lane.last_interim = Instant::now();
            self.count_work(began);
            if recognition.text.chars().any(|c| c.is_alphanumeric()) {
                let lane = &mut self.lanes[index];
                lane.interim_shown = true;
                let settled = agreed_beginning(&lane.previous_interim, &recognition.text);
                lane.previous_interim = recognition.text.clone();
                self.emit(LiveEvent::Interim {
                    channel,
                    start: utterance.start_seconds(),
                    end: utterance.end_seconds(),
                    text: recognition.text,
                    settled,
                });
            }
            // One at a time: new audio is taken in before the other channel gets its turn.
            return;
        }
    }

    /// Look at all the voices of the meeting together and repair the labels given on the spot.
    fn tidy_speakers(&mut self) {
        if self.encoder.is_none() || self.prints.len() < 2 {
            return;
        }
        let prints: Vec<Option<Vec<f32>>> = self.prints.iter().map(|p| p.1.clone()).collect();
        let seconds: Vec<f32> = self.prints.iter().map(|p| p.2).collect();
        let groups = relabel(&prints, &seconds, SAME_SPEAKER_GROUPS);
        let group_count = groups.iter().copied().max().map(|m| m + 1).unwrap_or(0);

        let mut transcript = self.transcript.lock().unwrap();
        // For every group: how long each of the labels given on the spot spoke in it.
        let mut tallies: Vec<Vec<(String, f32)>> = vec![Vec::new(); group_count];
        let mut totals = vec![0.0f32; group_count];
        for ((id, _, length), group) in self.prints.iter().zip(&groups) {
            let Some(segment) = transcript.segments.iter().find(|s| s.id == *id) else { continue };
            totals[*group] += length;
            match tallies[*group].iter_mut().find(|(k, _)| *k == segment.speaker) {
                Some(entry) => entry.1 += length,
                None => tallies[*group].push((segment.speaker.clone(), *length)),
            }
        }
        // The biggest groups choose first; each keeps the label it mostly had, so names people
        // gave during the meeting stay with the right voice.
        let mut order: Vec<usize> = (0..group_count).collect();
        order.sort_by(|a, b| totals[*b].total_cmp(&totals[*a]));
        let mut key_of: Vec<Option<String>> = vec![None; group_count];
        let mut taken: Vec<String> = Vec::new();
        for group in order {
            tallies[group].sort_by(|a, b| b.1.total_cmp(&a.1));
            let chosen = tallies[group].iter().map(|(k, _)| k.clone()).find(|k| !taken.contains(k));
            let key = chosen.unwrap_or_else(|| {
                let mut n = 1;
                loop {
                    let candidate = format!("s{n}");
                    if !taken.contains(&candidate) && !transcript.speakers.iter().any(|s| s.key == candidate) {
                        break candidate;
                    }
                    n += 1;
                }
            });
            taken.push(key.clone());
            key_of[group] = Some(key);
        }
        for ((id, _, _), group) in self.prints.iter().zip(&groups) {
            let Some(key) = key_of[*group].clone() else { continue };
            transcript.ensure_speaker(&key, "Speaker");
            if let Some(segment) = transcript.segment_mut(*id) {
                segment.speaker = key;
            }
        }
        transcript.drop_unused_speakers();
        transcript.ensure_speaker(ME, &self.options.my_name);
        number_unnamed_speakers(&mut transcript);
    }

    /// Finish the recording: the two streams become the left (me) and right (them) channels of
    /// one file.
    fn close_recording(&mut self) -> Result<Option<PathBuf>> {
        let Some(dir) = self.options.record_to.clone() else {
            return Ok(None);
        };
        let mut parts: [Option<PathBuf>; 2] = [None, None];
        for (i, lane) in self.lanes.iter_mut().enumerate() {
            if let Some(recorder) = lane.recorder.take() {
                let path = recorder.path.clone();
                recorder.writer.finalize()?;
                parts[i] = Some(path);
            }
        }
        if parts.iter().all(|p| p.is_none()) {
            return Ok(None);
        }
        let out = dir.join("audio.wav");
        merge_recordings(parts[0].as_deref(), parts[1].as_deref(), &out)?;
        for part in parts.iter().flatten() {
            let _ = std::fs::remove_file(part);
        }
        Ok(Some(out))
    }
}

/// Speakers still called "Speaker N" are numbered 1, 2, 3… in the order they first speak.
pub(crate) fn number_unnamed_speakers(transcript: &mut Transcript) {
    let is_default = |name: &str| {
        name == "Speaker"
            || name.strip_prefix("Speaker ").map(|n| !n.is_empty() && n.chars().all(|c| c.is_ascii_digit())).unwrap_or(false)
    };
    let mut order: Vec<String> = Vec::new();
    for segment in &transcript.segments {
        if !order.contains(&segment.speaker) {
            order.push(segment.speaker.clone());
        }
    }
    let taken: Vec<String> =
        transcript.speakers.iter().filter(|s| !is_default(&s.name)).map(|s| s.name.clone()).collect();
    let mut next = 1;
    for key in order {
        if let Some(speaker) = transcript.speakers.iter_mut().find(|s| s.key == key) {
            if is_default(&speaker.name) {
                let mut name = format!("Speaker {next}");
                while taken.contains(&name) {
                    next += 1;
                    name = format!("Speaker {next}");
                }
                speaker.name = name;
                next += 1;
            }
        }
    }
}

/// The words at the beginning of `now` that `before` began with too (ignoring capitals and
/// punctuation), as they are written in `now`.
fn agreed_beginning(before: &str, now: &str) -> String {
    let plain = |w: &str| -> String { w.chars().filter(|c| c.is_alphanumeric()).flat_map(|c| c.to_lowercase()).collect() };
    let mut agreed = 0;
    for (a, b) in before.split_whitespace().zip(now.split_whitespace()) {
        if plain(a) != plain(b) {
            break;
        }
        agreed += 1;
    }
    now.split_whitespace().take(agreed).collect::<Vec<_>>().join(" ")
}

/// Lower-case words without punctuation.
fn plain_words(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(|w| w.to_string())
        .collect()
}

/// Combine the two mono recordings into one stereo file (me on the left, them on the right).
/// A side that was never recorded is silent.
fn merge_recordings(me: Option<&Path>, them: Option<&Path>, out: &Path) -> Result<()> {
    let open = |path: Option<&Path>| -> Result<Option<hound::WavReader<std::io::BufReader<File>>>> {
        match path {
            Some(p) => Ok(Some(hound::WavReader::open(p).with_context(|| format!("Could not read {}", p.display()))?)),
            None => Ok(None),
        }
    };
    let mut left = open(me)?;
    let mut right = open(them)?;
    let spec = hound::WavSpec {
        channels: 2,
        sample_rate: SPEECH_RATE,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer =
        hound::WavWriter::create(out, spec).with_context(|| format!("Could not create {}", out.display()))?;
    let mut l = left.as_mut().map(|r| r.samples::<i16>());
    let mut r = right.as_mut().map(|r| r.samples::<i16>());
    loop {
        let a = l.as_mut().and_then(|it| it.next()).transpose()?;
        let b = r.as_mut().and_then(|it| it.next()).transpose()?;
        if a.is_none() && b.is_none() {
            break;
        }
        writer.write_sample(a.unwrap_or(0))?;
        writer.write_sample(b.unwrap_or(0))?;
    }
    writer.finalize()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seg(speaker: &str, start: f64, text: &str) -> Segment {
        Segment {
            id: 0,
            channel: Channel::Them,
            speaker: speaker.into(),
            start,
            end: start + 1.0,
            text: text.into(),
            words: Vec::new(),
            language: None,
            translation: None,
        }
    }

    #[test]
    fn unnamed_speakers_are_numbered_in_order_of_speaking() {
        let mut t = Transcript::new();
        t.ensure_speaker(ME, "Me");
        t.ensure_speaker("s4", "Speaker 4");
        t.ensure_speaker("s2", "Dana");
        t.ensure_speaker("s7", "Speaker");
        t.add(seg("s7", 0.0, "one"));
        t.add(seg("s2", 2.0, "two"));
        t.add(seg("s4", 4.0, "three"));
        number_unnamed_speakers(&mut t);
        assert_eq!(t.speaker_name("s7"), "Speaker 1");
        assert_eq!(t.speaker_name("s2"), "Dana");
        assert_eq!(t.speaker_name("s4"), "Speaker 2");
        assert_eq!(t.speaker_name(ME), "Me");
    }

    #[test]
    fn recordings_are_merged_side_by_side() {
        let dir = std::env::temp_dir().join(format!("tacet-merge-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut a = Recorder::create(dir.join("me.wav")).unwrap();
        a.write(&[0.5; 100]).unwrap();
        a.writer.finalize().unwrap();
        let mut b = Recorder::create(dir.join("them.wav")).unwrap();
        b.write(&[-0.25; 160]).unwrap();
        b.writer.finalize().unwrap();
        let out = dir.join("audio.wav");
        merge_recordings(Some(&dir.join("me.wav")), Some(&dir.join("them.wav")), &out).unwrap();
        let mut reader = hound::WavReader::open(&out).unwrap();
        assert_eq!(reader.spec().channels, 2);
        let samples: Vec<i16> = reader.samples::<i16>().map(|s| s.unwrap()).collect();
        assert_eq!(samples.len(), 320);
        assert_eq!((samples[0], samples[1]), (16384, -8192));
        assert_eq!((samples[300], samples[301]), (0, -8192));
        // One side only.
        merge_recordings(None, Some(&dir.join("them.wav")), &out).unwrap();
        let mut reader = hound::WavReader::open(&out).unwrap();
        let samples: Vec<i16> = reader.samples::<i16>().map(|s| s.unwrap()).collect();
        assert_eq!((samples[0], samples[1]), (0, -8192));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn settled_text_is_what_two_guesses_agree_on() {
        assert_eq!(agreed_beginning("This is the same.", "This sentence is long."), "This");
        assert_eq!(
            agreed_beginning("this sentence is long", "This sentence is long enough that some"),
            "This sentence is long"
        );
        assert_eq!(agreed_beginning("", "Anything at all"), "");
        assert_eq!(agreed_beginning("Well, yes", "Well yes. And"), "Well yes.");
    }

    #[test]
    fn plain_words_ignore_case_and_punctuation() {
        assert_eq!(plain_words("Hello, World! It's 9."), ["hello", "world", "it", "s", "9"]);
    }
}
