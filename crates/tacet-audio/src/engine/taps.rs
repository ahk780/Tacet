//! Taps: copies of the engine's signals for recording and transcription.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};
use tacet_core::FRAME_SIZE;

/// Which signal a tap listens to. All taps deliver 48 kHz mono.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum TapSource {
    /// The microphone as recorded.
    MicrophoneRaw,
    /// The microphone after processing: what call apps receive.
    MicrophoneProcessed,
    /// The other side of the call as received.
    SpeakerRaw,
    /// The other side of the call after processing: what is played to the user.
    SpeakerProcessed,
}

impl TapSource {
    fn index(self) -> usize {
        match self {
            TapSource::MicrophoneRaw => 0,
            TapSource::MicrophoneProcessed => 1,
            TapSource::SpeakerRaw => 2,
            TapSource::SpeakerProcessed => 3,
        }
    }
}

/// Reads a copy of one of the engine's signals. The tap stays attached across device
/// changes and ends when the reader is dropped.
pub struct TapReader {
    consumer: rtrb::Consumer<f32>,
    dropped: Arc<AtomicU64>,
}

impl TapReader {
    /// Append the samples that have arrived to `out`; returns how many.
    pub fn read(&mut self, out: &mut Vec<f32>) -> usize {
        let n = self.consumer.slots();
        if n == 0 {
            return 0;
        }
        if let Ok(chunk) = self.consumer.read_chunk(n) {
            let (a, b) = chunk.as_slices();
            out.extend_from_slice(a);
            out.extend_from_slice(b);
            chunk.commit_all();
        }
        n
    }

    /// Samples lost because the reader did not keep up.
    pub fn dropped_samples(&self) -> u64 {
        self.dropped.load(Ordering::Relaxed)
    }
}

struct TapWriter {
    producer: rtrb::Producer<f32>,
    dropped: Arc<AtomicU64>,
}

impl TapWriter {
    fn push(&mut self, samples: &[f32]) {
        let free = self.producer.slots().min(samples.len());
        if let Ok(mut chunk) = self.producer.write_chunk(free) {
            let (a, b) = chunk.as_mut_slices();
            let split = a.len();
            a.copy_from_slice(&samples[..split]);
            b.copy_from_slice(&samples[split..free]);
            chunk.commit_all();
        }
        if free < samples.len() {
            self.dropped.fetch_add((samples.len() - free) as u64, Ordering::Relaxed);
        }
    }
}

/// The taps attached to the engine, by source. Each source is fed by one audio thread.
#[derive(Default)]
pub(super) struct Taps {
    lists: [Mutex<Vec<TapWriter>>; 4],
    active: [AtomicU32; 4],
}

impl Taps {
    /// Attach a new tap. `seconds` is how much audio it keeps if its reader is slow.
    pub(super) fn open(&self, source: TapSource, seconds: f32, sample_rate: u32) -> TapReader {
        let capacity = (seconds.max(0.1) * sample_rate as f32) as usize;
        let (producer, consumer) = rtrb::RingBuffer::new(capacity);
        let dropped = Arc::new(AtomicU64::new(0));
        let i = source.index();
        let mut list = self.lists[i].lock().unwrap();
        list.retain(|w| !w.producer.is_abandoned());
        list.push(TapWriter { producer, dropped: dropped.clone() });
        self.active[i].store(list.len() as u32, Ordering::Release);
        TapReader { consumer, dropped }
    }
}

/// The audio-thread end of the taps of one source.
pub(super) struct TapFeed {
    taps: Arc<Taps>,
    source: TapSource,
    /// Audio that could not be delivered because a tap was being attached at that moment.
    backlog: Vec<f32>,
}

impl TapFeed {
    const MAX_BACKLOG: usize = 50 * FRAME_SIZE;

    pub(super) fn new(taps: Arc<Taps>, source: TapSource) -> Self {
        Self { taps, source, backlog: Vec::with_capacity(Self::MAX_BACKLOG) }
    }

    /// Hand a block to every tap of this source. Never waits.
    pub(super) fn write(&mut self, samples: &[f32]) {
        let i = self.source.index();
        if self.taps.active[i].load(Ordering::Acquire) == 0 {
            self.backlog.clear();
            return;
        }
        match self.taps.lists[i].try_lock() {
            Ok(mut list) => {
                let mut abandoned = false;
                for w in list.iter_mut() {
                    if w.producer.is_abandoned() {
                        abandoned = true;
                        continue;
                    }
                    if !self.backlog.is_empty() {
                        w.push(&self.backlog);
                    }
                    w.push(samples);
                }
                self.backlog.clear();
                if abandoned {
                    list.retain(|w| !w.producer.is_abandoned());
                    self.taps.active[i].store(list.len() as u32, Ordering::Release);
                }
            }
            Err(_) => {
                // A tap is being attached right now: keep the audio for the next block.
                if self.backlog.len() + samples.len() <= Self::MAX_BACKLOG {
                    self.backlog.extend_from_slice(samples);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn taps_receive_their_source_and_end_with_their_reader() {
        let taps = Arc::new(Taps::default());
        let mut feed = TapFeed::new(taps.clone(), TapSource::MicrophoneProcessed);
        let mut other = TapFeed::new(taps.clone(), TapSource::SpeakerRaw);
        // Nobody listens: nothing happens.
        feed.write(&[1.0; 480]);

        let mut reader = taps.open(TapSource::MicrophoneProcessed, 0.1, 48_000);
        let mut second = taps.open(TapSource::MicrophoneProcessed, 1.0, 48_000);
        feed.write(&[0.5; 480]);
        other.write(&[0.9; 480]);
        let mut got = Vec::new();
        assert_eq!(reader.read(&mut got), 480);
        assert!(got.iter().all(|&v| v == 0.5));

        // A slow reader loses audio and knows how much; a fast one does not.
        for _ in 0..20 {
            feed.write(&[0.25; 480]);
        }
        got.clear();
        assert_eq!(reader.read(&mut got), 4800);
        assert_eq!(reader.dropped_samples(), 20 * 480 - 4800);
        got.clear();
        assert_eq!(second.read(&mut got), 21 * 480);
        assert_eq!(second.dropped_samples(), 0);

        // Dropping a reader detaches its tap.
        drop(reader);
        feed.write(&[0.0; 480]);
        assert_eq!(taps.active[TapSource::MicrophoneProcessed.index()].load(Ordering::Acquire), 1);
        drop(second);
        feed.write(&[0.0; 480]);
        assert_eq!(taps.active[TapSource::MicrophoneProcessed.index()].load(Ordering::Acquire), 0);
    }

    #[test]
    fn audio_is_kept_while_a_tap_is_being_attached() {
        let taps = Arc::new(Taps::default());
        let mut feed = TapFeed::new(taps.clone(), TapSource::MicrophoneRaw);
        let mut reader = taps.open(TapSource::MicrophoneRaw, 1.0, 48_000);
        {
            // Another thread holds the list (as `open` does for a moment).
            let _held = taps.lists[TapSource::MicrophoneRaw.index()].lock().unwrap();
            feed.write(&[0.1; 480]);
            feed.write(&[0.2; 480]);
        }
        feed.write(&[0.3; 480]);
        let mut got = Vec::new();
        assert_eq!(reader.read(&mut got), 3 * 480);
        assert_eq!((got[0], got[480], got[960]), (0.1, 0.2, 0.3));
    }
}
