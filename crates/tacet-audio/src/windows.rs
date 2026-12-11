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
    let (default_period, _) = client.get_device_period()?;
    // Recording gets a generous buffer so that a late wake-up loses nothing; playback keeps
    // it short, because everything in it is delay.
    let buffer_duration_hns = match stream_direction {
        Direction::Capture => default_period * 4,
        Direction::Render => default_period,
    };
    let mode = StreamMode::EventsShared { autoconvert: true, buffer_duration_hns };
    client
        .initialize_client(&format, wasapi_direction(stream_direction), mode, None)
        .with_context(|| format!("starting a stream on {device_name}"))?;
    let event = client.set_get_eventhandle()?;
    let buffer_frames = client.get_buffer_size()?;
    let info = StreamInfo {
        device_id,
        device_name,
        direction: stream_direction,
        loopback: device_direction == Direction::Render && stream_direction == Direction::Capture,
        sample_rate,
        channels,
        buffer_frames,
        period_frames: (default_period as f64 * 1e-7 * sample_rate as f64).round() as u32,
    };
    Ok(Opened { client, event, info })
}

/// How long to wait for the device before checking whether to stop.
const WAIT_MS: u32 = 200;
/// A device that should deliver audio but stays silent this long is treated as failed.
const STALL_LIMIT: u32 = 10;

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
                    let (read, _) = capture.read_from_device(as_bytes_mut(&mut interleaved[..frames * channels]))?;
                    let read = read as usize;
                    if read == 0 {
                        break;
                    }
                    mono.clear();
                    if channels == 1 {
                        mono.extend_from_slice(&interleaved[..read]);
                    } else {
                        let scale = 1.0 / channels as f32;
                        mono.extend(interleaved[..read * channels].chunks_exact(channels).map(|f| f.iter().sum::<f32>() * scale));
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
