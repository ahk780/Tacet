//! Windows backend (WASAPI, shared mode, event driven).

use std::sync::atomic::Ordering;

use anyhow::{anyhow, bail, Context, Result};
use wasapi::{DeviceEnumerator, Direction as WasapiDirection, Role, SampleType, StreamMode, WaveFormat};

use crate::device::{classify, DeviceInfo, DeviceSelector, Direction};
use crate::stream::{spawn_stream, CaptureCallback, RenderCallback, Stream, StreamInfo, StreamLoop};

/// COM must be initialised on every thread that touches the audio API. Calling this again
/// on a thread that already has COM (in whatever mode) is harmless.
fn init_com() {
    let _ = wasapi::initialize_mta();
}

fn wasapi_direction(direction: Direction) -> WasapiDirection {
    match direction {
        Direction::Capture => WasapiDirection::Capture,
        Direction::Render => WasapiDirection::Render,
    }
}

pub fn list_devices() -> Result<Vec<DeviceInfo>> {
    init_com();
    let enumerator = DeviceEnumerator::new().context("opening the system's device list")?;
    let mut out = Vec::new();
    for direction in [Direction::Capture, Direction::Render] {
        let wdir = wasapi_direction(direction);
        let id_of = |role| enumerator.get_default_device_for_role(wdir, role).ok().and_then(|d| d.get_id().ok());
        let default_id = id_of(Role::Console);
        let communications_id = id_of(Role::Communications);
        let collection = enumerator.get_device_collection(wdir)?;
        for index in 0..collection.get_nbr_devices()? {
            // A device can disappear between counting and opening; skip what cannot be read.
            let Ok(device) = collection.get_device_at_index(index) else { continue };
            let (Ok(id), Ok(name)) = (device.get_id(), device.get_friendlyname()) else { continue };
            let (sample_rate, channels) =
                device.get_device_format().map(|f| (f.get_samplespersec(), f.get_nchannels())).unwrap_or((0, 0));
            out.push(DeviceInfo {
                is_default: default_id.as_deref() == Some(id.as_str()),
                is_default_communications: communications_id.as_deref() == Some(id.as_str()),
                virtual_kind: classify(&name),
                id,
                name,
                direction,
                sample_rate,
                channels,
            });
        }
    }
    Ok(out)
}

fn open_device(enumerator: &DeviceEnumerator, selector: &DeviceSelector, direction: Direction) -> Result<wasapi::Device> {
    let wdir = wasapi_direction(direction);
    let what = match direction {
        Direction::Capture => "recording",
        Direction::Render => "playback",
    };
    match selector {
        DeviceSelector::Default => {
            enumerator.get_default_device_for_role(wdir, Role::Console).with_context(|| format!("no default {what} device"))
        }
        DeviceSelector::Communications => enumerator
            .get_default_device_for_role(wdir, Role::Communications)
            .or_else(|_| enumerator.get_default_device_for_role(wdir, Role::Console))
            .with_context(|| format!("no default {what} device")),
        DeviceSelector::Id(id) => {
            let device = enumerator.get_device(id).with_context(|| format!("{what} device {id} is not available"))?;
            if device.get_direction() != wdir {
                bail!("device {id} is not a {what} device");
            }
            Ok(device)
        }
        DeviceSelector::Name(_) => {
            let devices = list_devices()?;
            let info = crate::device::resolve(&devices, selector, direction)
                .ok_or_else(|| anyhow!("no {what} device matches {selector:?}"))?;
            Ok(enumerator.get_device(&info.id)?)
        }
    }
}

/// Raise the calling thread to the system's pro-audio scheduling class for as long as the
/// returned guard lives.
struct AudioThreadPriority(windows::Win32::Foundation::HANDLE);

impl AudioThreadPriority {
    fn raise() -> Option<Self> {
        use windows::core::w;
        use windows::Win32::System::Threading::AvSetMmThreadCharacteristicsW;
        let mut task_index = 0u32;
        // SAFETY: plain system call with valid arguments; failure is reported in the result.
        unsafe { AvSetMmThreadCharacteristicsW(w!("Pro Audio"), &mut task_index) }.ok().map(Self)
    }
}

impl Drop for AudioThreadPriority {
    fn drop(&mut self) {
        use windows::Win32::System::Threading::AvRevertMmThreadCharacteristics;
        // SAFETY: the handle came from AvSetMmThreadCharacteristicsW on this thread.
        let _ = unsafe { AvRevertMmThreadCharacteristics(self.0) };
    }
}

/// View a slice of samples as bytes (for the audio API's byte buffers).
fn as_bytes_mut(samples: &mut [f32]) -> &mut [u8] {
    // SAFETY: f32 has no padding and every bit pattern is a valid u8; the length is exact.
    unsafe { std::slice::from_raw_parts_mut(samples.as_mut_ptr().cast::<u8>(), std::mem::size_of_val(samples)) }
}

fn as_bytes(samples: &[f32]) -> &[u8] {
    // SAFETY: as above.
    unsafe { std::slice::from_raw_parts(samples.as_ptr().cast::<u8>(), std::mem::size_of_val(samples)) }
}

struct Opened {
    client: wasapi::AudioClient,
    event: wasapi::Handle,
    info: StreamInfo,
}

/// Open a device in shared mode with 32-bit float samples at the system mixer's rate and
/// channel count.
fn open_client(selector: &DeviceSelector, device_direction: Direction, stream_direction: Direction) -> Result<Opened> {
    init_com();
    let enumerator = DeviceEnumerator::new().context("opening the system's device list")?;
    let device = open_device(&enumerator, selector, device_direction)?;
    let device_name = device.get_friendlyname().unwrap_or_else(|_| "unknown device".into());
    let device_id = device.get_id()?;
    let mut client = device.get_iaudioclient().with_context(|| format!("opening {device_name}"))?;
    let mix = client.get_mixformat().with_context(|| format!("reading the format of {device_name}"))?;
    let (sample_rate, channels) = (mix.get_samplespersec(), mix.get_nchannels());
    if sample_rate == 0 || channels == 0 {
        bail!("{device_name} reports an unusable format");
    }
    // The mixer format is float already on practically every system; if not, let the system
    // convert.
    let is_float = matches!(mix.get_subformat(), Ok(SampleType::Float)) && mix.get_bitspersample() == 32;
    let format =
        if is_float { mix } else { WaveFormat::new(32, 32, SampleType::Float, sample_rate as usize, channels as usize, None) };
    let (default_period, _) = client.get_device_period().unwrap_or((100_000, 100_000));
    let period_hns = default_period.max(100_000);
    // Recording gets a generous buffer so that a late wake-up loses nothing; playback keeps
    // it short, because everything in it is delay. If a strict driver (e.g. Bluetooth HFP)
    // rejects the explicit shared-mode duration, fall back to WASAPI's aligned default (0).
    let buffer_duration_hns = match stream_direction {
        Direction::Capture => period_hns * 4,
        Direction::Render => period_hns,
    };
    let mode = StreamMode::EventsShared { autoconvert: true, buffer_duration_hns };
    if let Err(first_err) = client.initialize_client(&format, wasapi_direction(stream_direction), mode, None) {
        let fallback_mode = StreamMode::EventsShared { autoconvert: true, buffer_duration_hns: 0 };
        client = device.get_iaudioclient().with_context(|| format!("re-opening {device_name}"))?;
        client
            .initialize_client(&format, wasapi_direction(stream_direction), fallback_mode, None)
            .with_context(|| format!("starting a stream on {device_name} (after {first_err:#})"))?;
    }
    let event = client.set_get_eventhandle()?;
    let buffer_frames = client.get_buffer_size()?;
    if buffer_frames == 0 {
        bail!("{device_name} reported a zero-length audio buffer");
    }
    let info = StreamInfo {
        device_id,
        device_name,
        direction: stream_direction,
        loopback: device_direction == Direction::Render && stream_direction == Direction::Capture,
        sample_rate,
        channels,
        buffer_frames,
        period_frames: ((period_hns as f64 * 1e-7 * sample_rate as f64).round() as u32).max(1),
    };
    Ok(Opened { client, event, info })
}

/// How long to wait for the device before checking whether to stop.
const WAIT_MS: u32 = 200;
/// A device that should deliver audio but stays silent this long is treated as failed.
const STALL_LIMIT: u32 = 10;

/// Multi-channel capture downmixer tailored for real Windows devices:
/// - Mono devices pass straight through (sanitized).
/// - Surround loopback (5.1 / 7.1 headsets) preserves stereo Front L/R at unity gain plus
///   Center and surrounds while skipping the LFE channel instead of dividing by 8 (-12 dB loss).
/// - Multi-channel microphones (e.g. Focusrite Scarlett 2i2 / Solo, GoXLR, 4–8 ch interfaces
///   with an XLR mic plugged into a single channel) smoothly normalize by the number of *active*
///   channels instead of dividing by silent empty inputs (-6 to -18 dB loss).
pub(crate) struct CaptureDownmixer {
    channels: usize,
    loopback: bool,
    ch_power: Vec<f32>,
    scale: f32,
}

impl CaptureDownmixer {
    pub(crate) fn new(channels: usize, loopback: bool) -> Self {
        let ch = channels.max(1);
        let init_scale = if !loopback && ch > 1 { 1.0 / ch as f32 } else { 1.0 };
        Self { channels: ch, loopback, ch_power: vec![0.0; ch], scale: init_scale }
    }

    pub(crate) fn downmix(&mut self, interleaved: &[f32], frames: usize, out: &mut Vec<f32>) {
        out.clear();
        let ch = self.channels;
        if frames == 0 {
            return;
        }
        if ch == 1 {
            out.extend(interleaved[..frames].iter().map(|&v| if v.is_finite() { v } else { 0.0 }));
            return;
        }
        if self.loopback {
            if ch == 2 {
                out.extend(interleaved[..frames * 2].chunks_exact(2).map(|f| {
                    let l = if f[0].is_finite() { f[0] } else { 0.0 };
                    let r = if f[1].is_finite() { f[1] } else { 0.0 };
                    0.5 * (l + r)
                }));
            } else {
                // ITU-R 5.1 / 7.1 surround loopback downmix (FL, FR, FC, [skip LFE], surrounds).
                out.extend(interleaved[..frames * ch].chunks_exact(ch).map(|f| {
                    let s = |i: usize| {
                        let v = f.get(i).copied().unwrap_or(0.0);
                        if v.is_finite() { v } else { 0.0 }
                    };
                    let mut acc = 0.5 * (s(0) + s(1));
                    if ch >= 3 {
                        acc += 0.7071 * s(2); // Front Center
                    }
                    // Skip index 3 (LFE subwoofer) when ch >= 6; mix rear/side surrounds softly.
                    let surround_start = if ch >= 6 { 4 } else { 3 };
                    let mut surr = 0.0f32;
                    let mut surr_n = 0usize;
                    for i in surround_start..ch {
                        surr += s(i);
                        surr_n += 1;
                    }
                    if surr_n > 0 {
                        acc += 0.35 * surr / (surr_n as f32).sqrt();
                    }
                    acc.clamp(-4.0, 4.0)
                }));
            }
            return;
        }

        // Microphone capture with >= 2 channels: measure per-channel energy over this packet.
        let mut pkt_pow = [0.0f32; 16];
        let tracked = ch.min(16);
        for frame in interleaved[..frames * ch].chunks_exact(ch) {
            for (c, &raw) in frame.iter().take(tracked).enumerate() {
                let v = if raw.is_finite() { raw } else { 0.0 };
                pkt_pow[c] += v * v;
            }
        }
        let inv_n = 1.0 / frames as f32;
        let mut max_pow = 0.0f32;
        for c in 0..tracked {
            let p = pkt_pow[c] * inv_n;
            // Fast rise when a channel starts carrying speech, slow decay across pauses.
            let coeff = if p > self.ch_power[c] { 0.25 } else { 0.005 };
            self.ch_power[c] += (p - self.ch_power[c]) * coeff;
            max_pow = max_pow.max(self.ch_power[c]);
        }
        let target_scale = if max_pow > 1e-8 {
            // Count channels within 24 dB (power ratio 1/250) of the loudest active channel.
            let thresh = max_pow * 0.004;
            let active = self.ch_power[..tracked].iter().filter(|&&p| p >= thresh).count().max(1);
            1.0 / active as f32
        } else {
            self.scale
        };
        let start_scale = self.scale;
        let next_scale = start_scale + (target_scale - start_scale) * 0.25;
        let step = (next_scale - start_scale) / frames as f32;
        let mut g = start_scale;
        for frame in interleaved[..frames * ch].chunks_exact(ch) {
            g += step;
            let mut sum = 0.0f32;
            for &raw in frame {
                if raw.is_finite() {
                    sum += raw;
                }
            }
            out.push((sum * g).clamp(-4.0, 4.0));
        }
        self.scale = next_scale;
    }
}

pub fn open_capture(
    selector: &DeviceSelector,
    loopback: bool,
    make: Box<dyn FnOnce(&StreamInfo) -> Result<CaptureCallback> + Send>,
) -> Result<Stream> {
    let selector = selector.clone();
    spawn_stream(if loopback { "tacet-loopback" } else { "tacet-capture" }, move |shared| {
        let device_direction = if loopback { Direction::Render } else { Direction::Capture };
        let Opened { client, event, info } = open_client(&selector, device_direction, Direction::Capture)?;
        let capture = client.get_audiocaptureclient()?;
        let mut callback = make(&info)?;
        let channels = info.channels as usize;
        let shared = shared.clone();
        let described = info.clone();
        let run = move || -> Result<()> {
            let _priority = AudioThreadPriority::raise();
            let mut interleaved: Vec<f32> = vec![0.0; 4 * info.buffer_frames.max(4800) as usize * channels];
            let mut mono: Vec<f32> = Vec::with_capacity(interleaved.len() / channels);
            let mut downmixer = CaptureDownmixer::new(channels, loopback);
            client.start_stream()?;
            let mut stalled = 0u32;
            while !shared.stop.load(Ordering::Acquire) {
                if event.wait_for_event(WAIT_MS).is_err() {
                    // Loopback delivers nothing while nothing is being played; that is normal.
                    stalled += 1;
                    if !loopback && stalled >= STALL_LIMIT {
                        bail!("{} stopped delivering audio", info.device_name);
                    }
                    continue;
                }
                stalled = 0;
                loop {
                    let frames = match capture.get_next_packet_size()? {
                        Some(n) if n > 0 => n as usize,
                        _ => break,
                    };
                    if frames * channels > interleaved.len() {
                        interleaved.resize(frames * channels, 0.0);
                    }
                    let (read, buf_info) = capture.read_from_device(as_bytes_mut(&mut interleaved[..frames * channels]))?;
                    let read = read as usize;
                    if read == 0 {
                        break;
                    }
                    if buf_info.flags.silent {
                        // WASAPI does not guarantee zeroed bytes when AUDCLNT_BUFFERFLAGS_SILENT is set.
                        mono.clear();
                        mono.resize(read, 0.0);
                    } else {
                        downmixer.downmix(&interleaved, read, &mut mono);
                    }
                    callback(&mono);
                }
            }
            let _ = client.stop_stream();
            Ok(())
        };
        Ok((described, Box::new(run) as StreamLoop))
    })
}

pub fn open_render(selector: &DeviceSelector, make: Box<dyn FnOnce(&StreamInfo) -> Result<RenderCallback> + Send>) -> Result<Stream> {
    let selector = selector.clone();
    spawn_stream("tacet-render", move |shared| {
        let Opened { client, event, info } = open_client(&selector, Direction::Render, Direction::Render)?;
        let render = client.get_audiorenderclient()?;
        let mut callback = make(&info)?;
        let channels = info.channels as usize;
        let shared = shared.clone();
        let described = info.clone();
        let run = move || -> Result<()> {
            let _priority = AudioThreadPriority::raise();
            let capacity = info.buffer_frames as usize;
            let period = (info.period_frames as usize).clamp(1, capacity);
            let mut mono: Vec<f32> = vec![0.0; capacity];
            let mut interleaved: Vec<f32> = vec![0.0; capacity * channels];
            // How much audio is kept queued in the device after each delivery. The system
            // mixer takes one period at a time; a little more than that is enough, and
            // everything beyond it is delay. It grows if the mixer ever finds the queue
            // empty (a slow or busy machine).
            let mut keep = (period + period / 4).min(capacity);
            // Start with the queue pre-filled with silence, so that every request to the
            // callback, from the first one on, is exactly one period.
            let preroll = keep - period.min(keep);
            if preroll > 0 {
                render.write_to_device(as_bytes(&interleaved[..preroll * channels]), None)?;
            }
            client.start_stream()?;
            let (mut stalled, mut started) = (0u32, false);
            while !shared.stop.load(Ordering::Acquire) {
                if event.wait_for_event(WAIT_MS).is_err() {
                    stalled += 1;
                    if stalled >= STALL_LIMIT {
                        bail!("{} stopped accepting audio", info.device_name);
                    }
                    continue;
                }
                stalled = 0;
                let available = (client.get_available_space_in_frames()? as usize).min(capacity);
                let queued = capacity - available;
                if queued == 0 && started {
                    keep = (keep + period / 4).min(capacity);
                    log::debug!("{}: the device queue ran empty; keeping {keep} frames queued from now on", info.device_name);
                }
                started = true;
                let frames = keep.saturating_sub(queued).min(available);
                if frames == 0 {
                    continue;
                }
                callback(&mut mono[..frames]);
                // The voice goes to the front left and right channels; any others stay silent.
                let out = &mut interleaved[..frames * channels];
                if channels == 1 {
                    out.copy_from_slice(&mono[..frames]);
                } else {
                    for (frame, &v) in out.chunks_exact_mut(channels).zip(&mono[..frames]) {
                        frame[0] = v;
                        frame[1] = v;
                        frame[2..].fill(0.0);
                    }
                }
                render.write_to_device(as_bytes(out), None)?;
            }
            let _ = client.stop_stream();
            Ok(())
        };
        Ok((described, Box::new(run) as StreamLoop))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rms(xs: &[f32]) -> f32 {
        (xs.iter().map(|x| x * x).sum::<f32>() / xs.len().max(1) as f32).sqrt()
    }

    #[test]
    fn downmix_focusrite_2ch_single_input_recovers_unity_gain() {
        let mut dm = CaptureDownmixer::new(2, false);
        let frames = 480;
        let mut interleaved = vec![0.0f32; frames * 2];
        let mut mono = Vec::new();
        for p in 0..20 {
            for i in 0..frames {
                let s = (2.0 * std::f32::consts::PI * 300.0 * (p * frames + i) as f32 / 48_000.0).sin() * 0.5;
                interleaved[i * 2] = s; // Mic plugged into Input 1
                interleaved[i * 2 + 1] = 0.0; // Input 2 empty
            }
            dm.downmix(&interleaved, frames, &mut mono);
        }
        let expected = 0.5 / 2.0f32.sqrt();
        let got = rms(&mono);
        assert!(
            (got - expected).abs() < 0.03,
            "2-ch single-mic should preserve unity gain (~{expected:.3}), got {got:.3}"
        );
    }

    #[test]
    fn downmix_8ch_interface_single_input_recovers_unity_gain() {
        let mut dm = CaptureDownmixer::new(8, false);
        let frames = 480;
        let mut interleaved = vec![0.0f32; frames * 8];
        let mut mono = Vec::new();
        for p in 0..25 {
            interleaved.fill(0.0);
            for i in 0..frames {
                let s = (2.0 * std::f32::consts::PI * 300.0 * (p * frames + i) as f32 / 48_000.0).sin() * 0.5;
                interleaved[i * 8 + 2] = s; // Only channel 2 has a mic
            }
            dm.downmix(&interleaved, frames, &mut mono);
        }
        let expected = 0.5 / 2.0f32.sqrt();
        let got = rms(&mono);
        assert!(
            (got - expected).abs() < 0.03,
            "8-ch single-mic should preserve unity gain (~{expected:.3}), got {got:.3}"
        );
    }

    #[test]
    fn downmix_stereo_mic_both_active_does_not_boost() {
        let mut dm = CaptureDownmixer::new(2, false);
        let frames = 480;
        let mut interleaved = vec![0.0f32; frames * 2];
        let mut mono = Vec::new();
        for p in 0..20 {
            for i in 0..frames {
                let s = (2.0 * std::f32::consts::PI * 300.0 * (p * frames + i) as f32 / 48_000.0).sin() * 0.5;
                interleaved[i * 2] = s;
                interleaved[i * 2 + 1] = s;
            }
            dm.downmix(&interleaved, frames, &mut mono);
        }
        let expected = 0.5 / 2.0f32.sqrt();
        let got = rms(&mono);
        assert!(
            (got - expected).abs() < 0.02,
            "stereo dual-active mic should stay at unity (~{expected:.3}), got {got:.3}"
        );
    }

    #[test]
    fn downmix_7_1_surround_loopback_preserves_stereo_and_skips_lfe() {
        let mut dm = CaptureDownmixer::new(8, true);
        let frames = 480;
        let mut interleaved = vec![0.0f32; frames * 8];
        for i in 0..frames {
            let voice = (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 48_000.0).sin() * 0.5;
            interleaved[i * 8] = voice; // FL
            interleaved[i * 8 + 1] = voice; // FR
            interleaved[i * 8 + 3] = 0.9; // LFE subwoofer (must be skipped!)
        }
        let mut mono = Vec::new();
        dm.downmix(&interleaved, frames, &mut mono);
        let expected = 0.5 / 2.0f32.sqrt();
        let got = rms(&mono);
        assert!(
            (got - expected).abs() < 0.01,
            "7.1 loopback should keep stereo call at unity (~{expected:.3}) and skip LFE, got {got:.3}"
        );
    }

    #[test]
    fn downmix_sanitizes_nan_and_inf() {
        let mut dm = CaptureDownmixer::new(2, false);
        let bad = [f32::NAN, 0.2, f32::INFINITY, f32::NEG_INFINITY, 0.3, 0.3];
        let mut mono = Vec::new();
        dm.downmix(&bad, 3, &mut mono);
        assert_eq!(mono.len(), 3);
        assert!(mono.iter().all(|x| x.is_finite()));
    }
}
