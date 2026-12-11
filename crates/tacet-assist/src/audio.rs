//! Audio helpers for the assistant: reading recordings, changing sample rates, writing WAV.
//!
//! Speech models work on 16 kHz mono audio; the voice engine works at 48 kHz. Everything here
//! is mono `f32` in the range -1..1.

use std::fs::File;
use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::{CodecParameters, DecoderOptions, CODEC_TYPE_NULL, CODEC_TYPE_OPUS};
use symphonia::core::errors::Error as MediaError;
use symphonia::core::formats::{FormatOptions, FormatReader, Packet};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;
use tacet_core::dsp::resample::{Quality, Resampler};

/// The sample rate of every speech model.
pub const SPEECH_RATE: u32 = 16_000;

/// Mono audio at some sample rate.
#[derive(Clone, Debug, Default)]
pub struct Audio {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
}

impl Audio {
    pub fn seconds(&self) -> f64 {
        if self.sample_rate == 0 {
            0.0
        } else {
            self.samples.len() as f64 / self.sample_rate as f64
        }
    }

    /// The same audio at the speech models' rate.
    pub fn into_speech_rate(self) -> Vec<f32> {
        if self.sample_rate == SPEECH_RATE {
            self.samples
        } else {
            to_speech_rate(&self.samples, self.sample_rate)
        }
    }
}

/// Read a recording in any supported format (WAV, MP3, M4A/MP4, AAC, FLAC, OGG with Vorbis or
/// Opus, AIFF, CAF, MKV/WebM with one of these inside) and mix it down to mono.
pub fn read_audio(path: &Path) -> Result<Audio> {
    let file = File::open(path).with_context(|| format!("Could not open {}", path.display()))?;
    let stream = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }
    let probed = symphonia::default::get_probe()
        // Gapless: the silence an MP3 or AAC encoder puts before the sound is left out, so
        // that times in the transcript are times in the recording.
        .format(&hint, stream, &FormatOptions { enable_gapless: true, ..Default::default() }, &MetadataOptions::default())
        .map_err(|e| anyhow!("{} is not an audio file Tacet can read ({e}).", path.display()))?;
    let mut format = probed.format;
    let track = format
        .tracks()
        .iter()
        .find(|t| t.codec_params.codec != CODEC_TYPE_NULL && t.codec_params.sample_rate.is_some())
        .ok_or_else(|| anyhow!("{} has no audio track.", path.display()))?;
    let track_id = track.id;
    if track.codec_params.codec == CODEC_TYPE_OPUS {
        let about = track.codec_params.clone();
        return read_opus(format.as_mut(), track_id, &about, path);
    }
    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .map_err(|e| anyhow!("The audio in {} uses a format Tacet cannot decode ({e}).", path.display()))?;

    let mut samples: Vec<f32> = Vec::new();
    let mut sample_rate = track.codec_params.sample_rate.unwrap_or(0);
    let mut buffer: Option<SampleBuffer<f32>> = None;
    let mut bad_packets = 0usize;
    while let Some(packet) = next_packet(format.as_mut(), track_id, samples.is_empty(), path)? {
        let decoded = match decoder.decode(&packet) {
            Ok(d) => d,
            Err(MediaError::DecodeError(e)) => {
                // A damaged packet: skip it, as players do.
                bad_packets += 1;
                log::debug!("{}: skipped a damaged packet ({e})", path.display());
                continue;
            }
            Err(MediaError::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(e) => bail!("Could not decode {} ({e}).", path.display()),
        };
        let spec = *decoded.spec();
        sample_rate = spec.rate;
        let channels = spec.channels.count().max(1);
        let frames = decoded.frames();
        let needs_new = match &buffer {
            Some(b) => b.capacity() < frames * channels,
            None => true,
        };
        if needs_new {
            buffer = Some(SampleBuffer::<f32>::new(decoded.capacity() as u64, spec));
        }
        let buf = buffer.as_mut().expect("just created");
        buf.copy_interleaved_ref(decoded);
        let interleaved = buf.samples();
        if channels == 1 {
            samples.extend_from_slice(interleaved);
        } else {
            let scale = 1.0 / channels as f32;
            samples.extend(interleaved.chunks_exact(channels).map(|frame| frame.iter().sum::<f32>() * scale));
        }
    }
    if sample_rate == 0 || samples.is_empty() {
        bail!("{} contains no audio.", path.display());
    }
    if bad_packets > 0 {
        log::warn!("{}: {bad_packets} damaged packets were skipped", path.display());
    }
    Ok(Audio { samples, sample_rate })
}

/// Read a two-channel recording in any supported format (WAV, MP3, M4A/MP4, AAC, FLAC, OGG
/// with Vorbis or Opus, AIFF, CAF, MKV/WebM) as separate `(left, right, sample_rate)` streams.
/// Returns `Ok(None)` if the file is not stereo (e.g. mono or surround).
pub fn read_audio_stereo(path: &Path) -> Result<Option<(Vec<f32>, Vec<f32>, u32)>> {
    let file = File::open(path).with_context(|| format!("Could not open {}", path.display()))?;
    let stream = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }
    let probed = symphonia::default::get_probe()
        .format(&hint, stream, &FormatOptions { enable_gapless: true, ..Default::default() }, &MetadataOptions::default())
        .map_err(|e| anyhow!("{} is not an audio file Tacet can read ({e}).", path.display()))?;
    let mut format = probed.format;
    let track = format
        .tracks()
        .iter()
        .find(|t| t.codec_params.codec != CODEC_TYPE_NULL && t.codec_params.sample_rate.is_some())
        .ok_or_else(|| anyhow!("{} has no audio track.", path.display()))?;
    let track_id = track.id;
    if track.codec_params.codec == CODEC_TYPE_OPUS {
        let about = track.codec_params.clone();
        return read_opus_stereo(format.as_mut(), track_id, &about, path);
    }
    if let Some(ch) = track.codec_params.channels {
        if ch.count() != 2 {
            return Ok(None);
        }
    }
    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .map_err(|e| anyhow!("The audio in {} uses a format Tacet cannot decode ({e}).", path.display()))?;

    let mut left: Vec<f32> = Vec::new();
    let mut right: Vec<f32> = Vec::new();
    let mut sample_rate = track.codec_params.sample_rate.unwrap_or(0);
    let mut buffer: Option<SampleBuffer<f32>> = None;
    while let Some(packet) = next_packet(format.as_mut(), track_id, left.is_empty(), path)? {
        let decoded = match decoder.decode(&packet) {
            Ok(d) => d,
            Err(MediaError::DecodeError(_)) => continue,
            Err(MediaError::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(e) => bail!("Could not decode {} ({e}).", path.display()),
        };
        let spec = *decoded.spec();
        if spec.channels.count() != 2 {
            return Ok(None);
        }
        sample_rate = spec.rate;
        let frames = decoded.frames();
        if buffer.as_ref().is_none_or(|b| b.capacity() < frames * 2) {
            buffer = Some(SampleBuffer::<f32>::new(decoded.capacity() as u64, spec));
        }
        let buf = buffer.as_mut().expect("just created");
        buf.copy_interleaved_ref(decoded);
        for pair in buf.samples().chunks_exact(2) {
            left.push(pair[0]);
            right.push(pair[1]);
        }
    }
    if sample_rate == 0 || left.is_empty() {
        return Ok(None);
    }
    Ok(Some((left, right, sample_rate)))
}

fn read_opus_stereo(
    format: &mut dyn FormatReader,
    track_id: u32,
    about: &CodecParameters,
    path: &Path,
) -> Result<Option<(Vec<f32>, Vec<f32>, u32)>> {
    const RATE: u32 = 48_000;
    const LONGEST: usize = 5760;
    let head = about.extra_data.as_deref().filter(|head| head.len() >= 19 && head.starts_with(b"OpusHead"));
    let channels = head.map(|h| h[9] as usize).or(about.channels.map(|c| c.count())).unwrap_or(1);
    if channels != 2 {
        return Ok(None);
    }
    let mut settling = head.map(|h| u16::from_le_bytes([h[10], h[11]]) as usize).or(about.delay.map(|d| d as usize)).unwrap_or(0);
    let gain = head.map(|h| i16::from_le_bytes([h[16], h[17]]) as i32).unwrap_or(0);
    let cannot = |e: opus::Error| anyhow!("The Opus sound in {} could not be decoded ({e}).", path.display());
    let mut decoder = opus::Decoder::new(RATE, opus::Channels::Stereo).map_err(cannot)?;
    if gain != 0 {
        decoder.set_gain(gain).map_err(cannot)?;
    }
    let mut left = Vec::new();
    let mut right = Vec::new();
    let mut frame = vec![0f32; LONGEST * 2];
    while let Some(packet) = next_packet(format, track_id, left.is_empty(), path)? {
        let Ok(frames) = decoder.decode_float(&packet.data, &mut frame, false) else { continue };
        let frames = frames.saturating_sub(packet.trim_end() as usize);
        let skipped = settling.min(frames);
        settling -= skipped;
        for pair in frame[skipped * 2..frames * 2].chunks_exact(2) {
            left.push(pair[0]);
            right.push(pair[1]);
        }
    }
    if left.is_empty() {
        return Ok(None);
    }
    Ok(Some((left, right, RATE)))
}

/// The next packet of one track, or `None` where the file ends (or, once something has been
/// read, where it can no longer be read: a recording cut short is still a recording).
fn next_packet(format: &mut dyn FormatReader, track_id: u32, nothing_yet: bool, path: &Path) -> Result<Option<Packet>> {
    loop {
        match format.next_packet() {
            Ok(packet) if packet.track_id() == track_id => return Ok(Some(packet)),
            Ok(_) => continue,
            Err(MediaError::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
            Err(MediaError::ResetRequired) => return Ok(None),
            Err(e) if nothing_yet => bail!("Could not read {} ({e}).", path.display()),
            Err(e) => {
                log::warn!("{}: stopped reading early ({e})", path.display());
                return Ok(None);
            }
        }
    }
}

/// Opus sound: voice notes from messengers, recordings made in a browser, most WebM files.
/// The reader finds its packets in the file; the reference Opus library turns them into sound.
fn read_opus(format: &mut dyn FormatReader, track_id: u32, about: &CodecParameters, path: &Path) -> Result<Audio> {
    /// Opus always decodes to this rate, whatever was recorded.
    const RATE: u32 = 48_000;
    /// The longest packet there can be: 120 ms.
    const LONGEST: usize = 5760;

    // The header every Opus stream starts with ("OpusHead"): the number of channels, how many
    // samples at the start are the decoder settling and not part of the recording, and a gain
    // the file asks for (256 steps to the decibel).
    let head = about.extra_data.as_deref().filter(|head| head.len() >= 19 && head.starts_with(b"OpusHead"));
    let channels = head.map(|h| h[9] as usize).or(about.channels.map(|c| c.count())).unwrap_or(1);
    let mut settling = head.map(|h| u16::from_le_bytes([h[10], h[11]]) as usize).or(about.delay.map(|d| d as usize)).unwrap_or(0);
    let gain = head.map(|h| i16::from_le_bytes([h[16], h[17]]) as i32).unwrap_or(0);
    let layout = match channels {
        1 => opus::Channels::Mono,
        2 => opus::Channels::Stereo,
        more => bail!("{} holds Opus sound with {more} channels. Tacet reads Opus with one or two.", path.display()),
    };
    let cannot = |e: opus::Error| anyhow!("The Opus sound in {} could not be decoded ({e}).", path.display());
    let mut decoder = opus::Decoder::new(RATE, layout).map_err(cannot)?;
    if gain != 0 {
        decoder.set_gain(gain).map_err(cannot)?;
    }

    let mut samples: Vec<f32> = Vec::new();
    let mut frame = vec![0f32; LONGEST * channels];
    let mut bad_packets = 0usize;
    while let Some(packet) = next_packet(format, track_id, samples.is_empty(), path)? {
        let frames = match decoder.decode_float(&packet.data, &mut frame, false) {
            Ok(frames) => frames,
            Err(e) => {
                // A damaged packet: skip it, as players do.
                bad_packets += 1;
                log::debug!("{}: skipped a damaged packet ({e})", path.display());
                continue;
            }
        };
        // What the encoder added after the end of the recording to fill its last packet.
        let frames = frames.saturating_sub(packet.trim_end() as usize);
        let skipped = settling.min(frames);
        settling -= skipped;
        let scale = 1.0 / channels as f32;
        samples.extend(frame[skipped * channels..frames * channels].chunks_exact(channels).map(|f| f.iter().sum::<f32>() * scale));
    }
    if samples.is_empty() {
        bail!("{} contains no audio.", path.display());
    }
    if bad_packets > 0 {
        log::warn!("{}: {bad_packets} damaged packets were skipped", path.display());
    }
    Ok(Audio { samples, sample_rate: RATE })
}

/// Convert a whole buffer to the speech models' rate.
pub fn to_speech_rate(samples: &[f32], sample_rate: u32) -> Vec<f32> {
    convert_rate(samples, sample_rate, SPEECH_RATE)
}

/// Convert a whole buffer from one rate to another, keeping it time-aligned.
pub fn convert_rate(samples: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to {
        return samples.to_vec();
    }
    let mut converter = RateConverter::new(from, to);
    let mut out = Vec::with_capacity((samples.len() as u64 * to as u64 / from as u64) as usize + 64);
    converter.push(samples, &mut out);
    converter.finish(&mut out);
    let wanted = (samples.len() as u64 * to as u64 / from as u64) as usize;
    out.resize(wanted, 0.0);
    out
}

/// A streaming sample-rate converter whose output stays aligned with its input: sample `n` of
/// the output is the moment `n / to` of the input. (The output only *arrives* a few
/// milliseconds late, because the filter needs to see a little of the future.)
pub struct RateConverter {
    resampler: Option<Resampler>,
    from: u32,
}

impl RateConverter {
    pub fn new(from: u32, to: u32) -> Self {
        if from == to {
            return Self { resampler: None, from };
        }
        Self { resampler: Some(Resampler::new(from, to, Quality::Best)), from }
    }

    /// Feed input; converted samples are appended to `out`.
    pub fn push(&mut self, input: &[f32], out: &mut Vec<f32>) {
        match self.resampler.as_mut() {
            Some(resampler) => {
                resampler.process(input, out);
            }
            None => out.extend_from_slice(input),
        }
    }

    /// Push out what is still inside the filter. Call once, at the end of the audio.
    pub fn finish(&mut self, out: &mut Vec<f32>) {
        if self.resampler.is_some() {
            let tail = vec![0.0f32; self.from as usize / 10];
            self.push(&tail, out);
        }
    }
}

/// Write mono audio as a 16-bit WAV file.
pub fn write_wav(path: &Path, samples: &[f32], sample_rate: u32) -> Result<()> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer =
        hound::WavWriter::create(path, spec).with_context(|| format!("Could not create {}", path.display()))?;
    for &s in samples {
        writer.write_sample((s.clamp(-1.0, 1.0) * 32767.0).round() as i16)?;
    }
    writer.finalize()?;
    Ok(())
}

/// The level of a buffer in dBFS (RMS), or -120 for silence.
pub fn level_db(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return -120.0;
    }
    let power = samples.iter().map(|&s| (s as f64) * (s as f64)).sum::<f64>() / samples.len() as f64;
    (10.0 * power.max(1e-12).log10()) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(freq: f32, rate: u32, seconds: f32) -> Vec<f32> {
        (0..(rate as f32 * seconds) as usize)
            .map(|i| 0.5 * (2.0 * std::f32::consts::PI * freq * i as f32 / rate as f32).sin())
            .collect()
    }

    #[test]
    fn conversion_keeps_time_alignment_and_level() {
        // A click at exactly one second must stay at one second after conversion.
        let mut x = tone(440.0, 48_000, 2.0);
        for (i, s) in x.iter_mut().enumerate() {
            let t = i as f32 / 48_000.0;
            if (t - 1.0).abs() < 0.0005 {
                *s = 0.95;
            }
        }
        let y = to_speech_rate(&x, 48_000);
        assert_eq!(y.len(), 32_000);
        let peak = y.iter().enumerate().max_by(|a, b| a.1.abs().total_cmp(&b.1.abs())).unwrap().0;
        assert!((peak as i64 - 16_000).abs() <= 8, "click moved to sample {peak}");
        let before = level_db(&x[4800..43_200]);
        let after = level_db(&y[1600..14_400]);
        assert!((before - after).abs() < 0.3, "level changed from {before} to {after}");
    }

    #[test]
    fn streaming_conversion_matches_one_shot() {
        let x = tone(300.0, 44_100, 1.0);
        let whole = convert_rate(&x, 44_100, 16_000);
        let mut conv = RateConverter::new(44_100, 16_000);
        let mut pieces = Vec::new();
        for chunk in x.chunks(441) {
            conv.push(chunk, &mut pieces);
        }
        conv.finish(&mut pieces);
        pieces.resize(whole.len(), 0.0);
        let worst = whole.iter().zip(&pieces).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(worst < 1e-4, "difference {worst}");
    }

    #[test]
    fn wav_round_trip_through_the_general_reader() {
        let dir = std::env::temp_dir().join(format!("tacet-audio-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tone.wav");
        let x = tone(1000.0, 16_000, 0.5);
        write_wav(&path, &x, 16_000).unwrap();
        let audio = read_audio(&path).unwrap();
        assert_eq!(audio.sample_rate, 16_000);
        assert_eq!(audio.samples.len(), x.len());
        let worst = x.iter().zip(&audio.samples).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(worst < 1e-3, "difference {worst}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The test call as an MP3 (LAME, 96 kbit/s), as a voice note (Opus in its speech mode,
    /// 16 kbit/s, in an Ogg file) and as a browser recording (Opus at 32 kbit/s in WebM): each
    /// must come out as long as the WAV it was made from, and in step with it. Likeness is 1
    /// for the same sound and falls quickly when one of the two is late.
    #[test]
    fn compressed_recordings_are_read_whole_and_in_step() {
        let assets = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join("assets");
        let original = read_audio(&assets.join("call.wav")).unwrap();
        assert_eq!(original.sample_rate, SPEECH_RATE);
        let likeness = |a: &[f32], b: &[f32]| {
            let n = a.len().min(b.len());
            let dot: f64 = a[..n].iter().zip(&b[..n]).map(|(x, y)| *x as f64 * *y as f64).sum();
            let size = |x: &[f32]| x.iter().map(|v| *v as f64 * *v as f64).sum::<f64>().sqrt();
            dot / (size(&a[..n]) * size(&b[..n]) + 1e-12)
        };
        for (file, rate, at_least) in [("call.mp3", 16_000, 0.99), ("call.opus", 48_000, 0.8), ("call.webm", 48_000, 0.8)] {
            let read = read_audio(&assets.join(file)).unwrap();
            assert_eq!(read.sample_rate, rate, "{file}");
            assert!((read.seconds() - original.seconds()).abs() < 0.03, "{file} is {} s long, the call {} s", read.seconds(), original.seconds());
            let heard = read.into_speech_rate();
            let like = likeness(&heard, &original.samples);
            println!("{file}: likeness {like:.4}, three milliseconds late {:.4}", likeness(&heard[48..], &original.samples));
            assert!(like > at_least, "{file}: likeness {like:.4}");
            // Three milliseconds late is already much less like it.
            assert!(likeness(&heard[48..], &original.samples) < like - 0.2, "{file}");
        }
    }

    #[test]
    fn unreadable_files_give_a_clear_error() {
        let dir = std::env::temp_dir().join(format!("tacet-audio-bad-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("notes.txt");
        std::fs::write(&path, b"this is not audio").unwrap();
        let err = read_audio(&path).unwrap_err().to_string();
        assert!(err.contains("not an audio file"), "{err}");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
