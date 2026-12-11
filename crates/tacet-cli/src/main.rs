use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use clap::{Args, Parser, Subcommand, ValueEnum};
use tacet_core::dsp::resample::{resample_all, Quality};
use tacet_core::ns::{DeepFilter, DfModelOwned, DfOptions, NoiseModel};
use tacet_core::pipeline::{FrameInfo, PipelineConfig, PipelinePreset, VoicePipeline};
use tacet_core::{FRAME_SIZE, SAMPLE_RATE};

mod assist;
mod live;
mod mcp;
mod meet;
mod run;

#[derive(Parser)]
#[command(name = "tacet", version, about = "Tacet voice engine command line")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Run a WAV file through the voice pipeline.
    Process {
        input: PathBuf,
        output: PathBuf,
        /// Loudspeaker reference recording for echo cancellation (time-aligned with the input).
        #[arg(long)]
        far: Option<PathBuf>,
        /// Write per-frame measurements (levels, speech activity, gain) to this CSV file.
        #[arg(long)]
        frames: Option<PathBuf>,
        #[command(flatten)]
        pipeline: PipelineArgs,
    },
    /// Process every item of a test set (see eval/make_testset.py).
    Batch {
        /// Test-set directory containing `<suite>/<item>/mic.wav`.
        testset: PathBuf,
        /// Output directory; results are written to `<run>/<suite>/<item>.wav`.
        run: PathBuf,
        /// Comma-separated suites to process (default: all).
        #[arg(long)]
        suites: Option<String>,
        /// Worker threads.
        #[arg(long, default_value_t = 8)]
        jobs: usize,
        /// Also write per-frame measurements next to each output (`<item>.frames.csv`).
        #[arg(long)]
        frames: bool,
        #[command(flatten)]
        pipeline: PipelineArgs,
    },
    /// Run the engine on live devices: microphone in, cleaned-up voice out.
    Run(run::RunArgs),
    /// List the audio devices of this computer.
    Devices {
        /// Print as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Show the level of a microphone for a few seconds (nothing is stored).
    Meter {
        /// Microphone name (default: the system default microphone).
        #[arg(long)]
        device: Option<String>,
        #[arg(long, default_value_t = 3.0)]
        seconds: f32,
    },
    /// Check playback and loopback recording on a device: plays a very quiet tone and
    /// verifies that it arrives intact.
    LoopbackTest {
        /// Playback device name (default: the system default output).
        #[arg(long)]
        device: Option<String>,
        #[arg(long, default_value_t = 5.0)]
        seconds: f32,
        /// Tone level in dBFS.
        #[arg(long, default_value_t = -60.0, allow_negative_numbers = true)]
        level: f32,
    },
    /// Download, list and remove the models of the meeting assistant.
    Models {
        #[command(subcommand)]
        command: assist::ModelsCommand,
    },
    /// Listen to a call: what is said is written down as it is said, and kept as a meeting.
    Listen(meet::ListenArgs),
    /// Read, search, export and bring in meetings; write notes, translate, ask questions.
    Meetings {
        #[command(subcommand)]
        command: meet::MeetingsCommand,
    },
    /// Speak for you in a call, in another language or in a clear synthetic voice.
    Interpret(meet::InterpretArgs),
    /// Say a text in a synthetic voice and write it to a WAV file.
    Speak(meet::SpeakArgs),
    /// Names and special words that transcripts should spell your way: show, add or remove.
    Words {
        #[command(subcommand)]
        command: Option<meet::WordsCommand>,
    },
    /// Show the language-model programs found on this computer.
    Llm,
    /// List the languages Tacet translates between.
    Languages,
    /// Run a 100% local MCP (Model Context Protocol) server over stdio for AI assistants.
    Mcp,
    /// Run a WAV file through a bare DeepFilterNet3-format model at its native sample rate.
    Denoise {
        input: PathBuf,
        output: PathBuf,
        /// Maximum noise attenuation in dB (100 = unlimited).
        #[arg(long, default_value_t = 100.0)]
        atten_lim: f32,
        /// Post-filter strength (0 disables).
        #[arg(long, default_value_t = 0.0)]
        post_filter: f32,
        /// Directory with a DeepFilterNet3-format model to use instead of the built-in one.
        #[arg(long)]
        model_dir: Option<PathBuf>,
    },
}

#[derive(Clone, Copy, Debug, ValueEnum)]
pub enum CliNoiseModel {
    Dpdfnet2,
    Dfn3,
    Dpdfnet8,
}

impl From<CliNoiseModel> for NoiseModel {
    fn from(m: CliNoiseModel) -> Self {
        match m {
            CliNoiseModel::Dpdfnet2 => NoiseModel::DpdfNet2,
            CliNoiseModel::Dfn3 => NoiseModel::DeepFilterNet3,
            CliNoiseModel::Dpdfnet8 => NoiseModel::DpdfNet8,
        }
    }
}

#[derive(Clone, Copy, Debug, ValueEnum)]
pub enum CliPreset {
    Balanced,
    NoisyOffice,
    EchoeyRoom,
    StudioVoice,
    LowLatency,
}

impl From<CliPreset> for PipelinePreset {
    fn from(p: CliPreset) -> Self {
        match p {
            CliPreset::Balanced => PipelinePreset::Balanced,
            CliPreset::NoisyOffice => PipelinePreset::NoisyOffice,
            CliPreset::EchoeyRoom => PipelinePreset::EchoeyRoom,
            CliPreset::StudioVoice => PipelinePreset::StudioVoice,
            CliPreset::LowLatency => PipelinePreset::LowLatency,
        }
    }
}

#[derive(Args, Clone)]
pub struct PipelineArgs {
    /// Start from a one-click audio environment preset.
    #[arg(long, value_enum)]
    preset: Option<CliPreset>,
    /// Disable the 25 Hz sub-bass rumble filter.
    #[arg(long)]
    no_high_pass: bool,
    /// Cancel loudspeaker echo (needs a reference signal: `--far` or the item's far.wav).
    #[arg(long)]
    echo_cancellation: bool,
    /// Disable the neural residual echo canceller (use AEC3 alone for lowest echo latency).
    #[arg(long)]
    no_neural_echo: bool,
    /// Disable noise cancellation.
    #[arg(long)]
    no_noise_cancellation: bool,
    /// Noise cancellation neural engine (`dpdfnet2` default, `dpdfnet8`, or `dfn3`).
    #[arg(long, value_enum)]
    noise_model: Option<CliNoiseModel>,
    /// Path to an optional `dpdfnet8_48khz_hr.onnx` model file (when `--noise-model dpdfnet8`).
    #[arg(long)]
    dpdfnet8_path: Option<PathBuf>,
    /// Path to an unpacked `voxlock-int8` model directory for neural background-voice isolation.
    #[arg(long)]
    voxlock_dir: Option<PathBuf>,
    /// Optional 3s+ WAV recording of the target speaker's voice for VoxLock enrollment.
    #[arg(long)]
    voice_sample: Option<PathBuf>,
    /// Force VoxLock Auto-Lock mode (do not auto-enrol from target.wav in batch runs).
    #[arg(long, hide = true)]
    voxlock_auto: bool,
    /// Maximum noise attenuation in dB (100 = unlimited).
    #[arg(long, default_value_t = 100.0)]
    atten_lim: f32,
    /// Remove background voices (keep the dominant talker).
    #[arg(long)]
    voice_focus: bool,
    /// Background-voice removal strength, 0..1.
    #[arg(long, default_value_t = 1.0)]
    voice_focus_strength: f32,
    /// Tuning: let the background-voice network act without main-talker protection.
    #[arg(long, hide = true)]
    vf_no_protect: bool,
    /// Tuning: protection threshold below the main talker's level (dB).
    #[arg(long, hide = true)]
    vf_below: Option<f32>,
    /// Tuning: width of the protection transition (dB).
    #[arg(long, hide = true)]
    vf_range: Option<f32>,
    /// Tuning: protection hangover (ms).
    #[arg(long, hide = true)]
    vf_hangover: Option<f32>,
    /// Tuning: protection release (ms).
    #[arg(long, hide = true)]
    vf_release: Option<f32>,
    /// Tuning: echo-canceller parameters as `key=value,key=value`, or `upstream`.
    #[arg(long, hide = true)]
    aec_tune: Option<String>,
    /// Remove room echo (reverberation).
    #[arg(long)]
    dereverb: bool,
    /// Room-echo removal strength, 0..1.
    #[arg(long, default_value_t = 1.0)]
    dereverb_strength: f32,
    /// Tuning: de-reverberation prediction delay in frames.
    #[arg(long, hide = true)]
    wpe_delay: Option<usize>,
    /// Tuning: de-reverberation filter taps.
    #[arg(long, hide = true)]
    wpe_taps: Option<usize>,
    /// Tuning: de-reverberation forgetting factor.
    #[arg(long, hide = true)]
    wpe_forgetting: Option<f32>,
    /// Enable broadcast Studio Voice (clarity EQ, de-esser, vocal compressor).
    #[arg(long)]
    studio_voice: bool,
    /// Studio Voice intensity, 0..1.
    #[arg(long, default_value_t = 0.7)]
    studio_voice_strength: f32,
    /// Enable the smooth downward noise gate during pauses.
    #[arg(long)]
    noise_gate: bool,
    /// Even out the loudness of the voice automatically.
    #[arg(long)]
    auto_gain: bool,
    /// Level the automatic gain aims for (dBFS).
    #[arg(long, default_value_t = -20.0, allow_negative_numbers = true)]
    target_level: f32,
    /// Fixed output gain (dB).
    #[arg(long, default_value_t = 0.0, allow_negative_numbers = true)]
    gain: f32,
    /// Disable the output limiter.
    #[arg(long)]
    no_limiter: bool,
}

impl PipelineArgs {
    /// The pipeline settings these arguments describe.
    pub fn config(&self) -> PipelineConfig {
        let mut cfg = match self.preset {
            Some(p) => PipelineConfig::from_preset(p.into()),
            None => PipelineConfig::default(),
        };
        if self.no_high_pass {
            cfg.high_pass = false;
        }
        if self.echo_cancellation {
            cfg.echo_cancellation = true;
        }
        if self.no_neural_echo {
            cfg.neural_echo = false;
        }
        if self.no_noise_cancellation {
            cfg.noise_cancellation = false;
        }
        if let Some(m) = self.noise_model {
            cfg.noise_model = m.into();
        }
        cfg.noise_attenuation_db = self.atten_lim;
        if self.voice_focus {
            cfg.voice_focus = true;
            cfg.voice_focus_strength = self.voice_focus_strength;
        }
        if self.dereverb {
            cfg.dereverb = true;
            cfg.dereverb_strength = self.dereverb_strength;
        }
        if self.studio_voice {
            cfg.studio_voice = true;
            cfg.studio_voice_strength = self.studio_voice_strength;
        }
        if self.noise_gate {
            cfg.noise_gate = true;
        }
        if self.auto_gain {
            cfg.auto_gain = true;
        }
        cfg.target_level_db = self.target_level;
        cfg.output_gain_db = self.gain;
        if self.no_limiter {
            cfg.limiter = false;
        }
        cfg
    }

    /// A pipeline with these settings, including the hidden tuning options.
    pub fn build(&self) -> Result<VoicePipeline> {
        self.build_with_sample(self.voice_sample.as_deref())
    }

    /// Build a pipeline, optionally overriding the target-speaker enrollment sample.
    pub fn build_with_sample(&self, sample: Option<&Path>) -> Result<VoicePipeline> {
        let cfg = self.config();
        let isolator: Option<Box<dyn tacet_core::ns::VoiceIsolator>> = match &self.voxlock_dir {
            Some(dir) if cfg.voice_focus => {
                Some(Box::new(tacet_assist::isolator::VoxLockIsolator::from_dir(dir, sample)?))
            }
            _ => None,
        };
        // The tuning of the de-reverberation stage applies when the stage is created.
        let mut p = VoicePipeline::with_assets(
            PipelineConfig { dereverb: false, ..cfg.clone() },
            self.dpdfnet8_path.clone(),
            isolator,
        )?;
        if let Some(v) = self.wpe_delay {
            p.dereverb_tuning.delay = v;
        }
        if let Some(v) = self.wpe_taps {
            p.dereverb_tuning.taps = v;
        }
        if let Some(v) = self.wpe_forgetting {
            p.dereverb_tuning.forgetting = v;
        }
        if let Some(spec) = &self.aec_tune {
            for part in spec.split(',').filter(|s| !s.is_empty()) {
                if part == "upstream" {
                    p.echo_tuning = tacet_core::aec::EchoTuning::upstream();
                    continue;
                }
                let (key, value) = part.split_once('=').with_context(|| format!("expected key=value, got '{part}'"))?;
                p.echo_tuning.set(key, value.parse().with_context(|| format!("bad number in '{part}'"))?)?;
            }
        }
        let t = &mut p.voice_focus_tuning;
        t.protect_main_talker = !self.vf_no_protect;
        if let Some(v) = self.vf_below {
            t.protect_below_db = v;
        }
        if let Some(v) = self.vf_range {
            t.protect_range_db = v;
        }
        if let Some(v) = self.vf_hangover {
            t.hangover_ms = v;
        }
        if let Some(v) = self.vf_release {
            t.release_ms = v;
        }
        p.set_config(cfg)?;
        Ok(p)
    }
}

fn main() -> Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("warn")).init();
    match Cli::parse().command {
        Command::Process { input, output, far, frames, pipeline } => {
            process(&input, &output, far.as_deref(), frames.as_deref(), &pipeline)
        }
        Command::Batch { testset, run, suites, jobs, frames, pipeline } => {
            batch(&testset, &run, suites.as_deref(), jobs, frames, &pipeline)
        }
        Command::Denoise { input, output, atten_lim, post_filter, model_dir } => {
            denoise(input, output, atten_lim, post_filter, model_dir)
        }
        Command::Run(args) => run::run(args),
        Command::Devices { json } => live::devices(json),
        Command::Models { command } => assist::models(command),
        Command::Listen(args) => meet::listen(args),
        Command::Meetings { command } => meet::meetings(command),
        Command::Interpret(args) => meet::interpret(args),
        Command::Speak(args) => meet::speak(args),
        Command::Words { command } => meet::words(command),
        Command::Llm => meet::language_models(),
        Command::Languages => {
            meet::languages();
            Ok(())
        }
        Command::Mcp => mcp::serve_stdio(),
        Command::Meter { device, seconds } => live::meter(device, seconds),
        Command::LoopbackTest { device, seconds, level } => live::loopback_test(device, seconds, level),
    }
}

/// Read a WAV file as mono f32 (channels averaged) plus its sample rate.
pub fn read_wav_mono(path: &Path) -> Result<(Vec<f32>, u32)> {
    let mut reader = hound::WavReader::open(path).with_context(|| format!("opening {}", path.display()))?;
    let spec = reader.spec();
    let ch = spec.channels as usize;
    let interleaved: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader.samples::<f32>().collect::<Result<_, _>>()?,
        hound::SampleFormat::Int => {
            let scale = 1.0 / (1i64 << (spec.bits_per_sample - 1)) as f32;
            reader.samples::<i32>().map(|s| s.map(|v| v as f32 * scale)).collect::<Result<_, _>>()?
        }
    };
    if ch == 0 {
        bail!("{} has no channels", path.display());
    }
    let mono = interleaved.chunks_exact(ch).map(|f| f.iter().sum::<f32>() / ch as f32).collect();
    Ok((mono, spec.sample_rate))
}

/// Write mono audio as 32-bit float WAV (no clipping or quantisation, so measurements see
/// exactly what the engine produced).
pub fn write_wav_mono(path: &Path, samples: &[f32], rate: u32) -> Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).ok();
    }
    let spec = hound::WavSpec { channels: 1, sample_rate: rate, bits_per_sample: 32, sample_format: hound::SampleFormat::Float };
    let mut w = hound::WavWriter::create(path, spec).with_context(|| format!("creating {}", path.display()))?;
    for &s in samples {
        w.write_sample(s)?;
    }
    w.finalize()?;
    Ok(())
}

/// Write per-frame measurements as CSV. Row `n` describes output frame `n`, i.e. the input
/// of `latency` earlier.
fn write_frames_csv(path: &Path, frames: &[FrameInfo]) -> Result<()> {
    use std::io::Write;
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).ok();
    }
    let mut w = std::io::BufWriter::new(std::fs::File::create(path).with_context(|| format!("creating {}", path.display()))?);
    writeln!(w, "time_s,in_rms_db,in_peak_db,out_rms_db,out_peak_db,lsnr_db,speech,gain_db,limiter_db")?;
    for (i, f) in frames.iter().enumerate() {
        writeln!(
            w,
            "{:.2},{:.2},{:.2},{:.2},{:.2},{},{},{:.2},{:.2}",
            i as f64 * FRAME_SIZE as f64 / SAMPLE_RATE as f64,
            f.input.rms_db,
            f.input.peak_db,
            f.output.rms_db,
            f.output.peak_db,
            f.lsnr.map_or(String::new(), |l| format!("{l:.2}")),
            f.speech as u8,
            f.gain_db,
            f.limiter_reduction_db,
        )?;
    }
    Ok(())
}

/// Run `mic` (48 kHz) through a pipeline and return the output aligned with the input,
/// plus the per-frame measurements. `far` is the loudspeaker reference on the same
/// timeline, if any.
pub fn run_pipeline(pipeline: &mut VoicePipeline, mic: &[f32], far: Option<&[f32]>) -> Result<(Vec<f32>, Vec<FrameInfo>)> {
    let latency = pipeline.latency_samples();
    let n = mic.len();
    let mut x = mic.to_vec();
    x.resize((n + latency).div_ceil(FRAME_SIZE) * FRAME_SIZE, 0.0);
    let mut y = vec![0.0f32; x.len()];
    let mut reference = vec![0.0f32; FRAME_SIZE];
    let mut infos = Vec::with_capacity(x.len() / FRAME_SIZE);
    for (i, (inp, out)) in x.chunks_exact(FRAME_SIZE).zip(y.chunks_exact_mut(FRAME_SIZE)).enumerate() {
        if let Some(far) = far {
            reference.fill(0.0);
            let start = i * FRAME_SIZE;
            if start < far.len() {
                let end = (start + FRAME_SIZE).min(far.len());
                reference[..end - start].copy_from_slice(&far[start..end]);
            }
            pipeline.process_reference(&reference)?;
        }
        infos.push(pipeline.process(inp, out)?);
    }
    Ok((y[latency..latency + n].to_vec(), infos))
}

fn process(input: &Path, output: &Path, far: Option<&Path>, frames: Option<&Path>, args: &PipelineArgs) -> Result<()> {
    let (samples, rate) = read_wav_mono(input)?;
    let far = match far {
        Some(path) => {
            let (f, far_rate) = read_wav_mono(path)?;
            Some(resample_all(&f, far_rate, SAMPLE_RATE, Quality::Best))
        }
        None => None,
    };
    let t0 = Instant::now();
    let mut pipeline = args.build()?;
    let init = t0.elapsed();
    let x = resample_all(&samples, rate, SAMPLE_RATE, Quality::Best);
    let t1 = Instant::now();
    let (y, infos) = run_pipeline(&mut pipeline, &x, far.as_deref())?;
    let proc = t1.elapsed();
    if let Some(path) = frames {
        write_frames_csv(path, &infos)?;
    }
    write_wav_mono(output, &resample_all(&y, SAMPLE_RATE, rate, Quality::Best), rate)?;
    let audio_s = x.len() as f64 / SAMPLE_RATE as f64;
    eprintln!(
        "{:.2} s of audio | init {:.0} ms | processing {:.0} ms | real-time factor {:.4} ({:.0}x real time) | latency {:.1} ms",
        audio_s,
        init.as_secs_f64() * 1e3,
        proc.as_secs_f64() * 1e3,
        proc.as_secs_f64() / audio_s,
        audio_s / proc.as_secs_f64(),
        pipeline.latency_samples() as f64 * 1e3 / SAMPLE_RATE as f64,
    );
    if far.is_some() {
        eprintln!("echo canceller: {:?}", pipeline.echo_stats());
    }
    let stats = pipeline.stats();
    eprintln!("speech active for {:.1} s of {:.1} s", stats.talk_seconds(), stats.frames as f64 * 0.01);
    Ok(())
}

fn batch(testset: &Path, run: &Path, suites: Option<&str>, jobs: usize, frames: bool, args: &PipelineArgs) -> Result<()> {
    let mut items: Vec<(PathBuf, PathBuf)> = Vec::new();
    let wanted: Option<Vec<&str>> = suites.map(|s| s.split(',').collect());
    for suite in std::fs::read_dir(testset).with_context(|| format!("reading {}", testset.display()))? {
        let suite = suite?.path();
        let name = suite.file_name().unwrap().to_string_lossy().to_string();
        if !suite.is_dir() || wanted.as_ref().is_some_and(|w| !w.contains(&name.as_str())) {
            continue;
        }
        for item in std::fs::read_dir(&suite)? {
            let item = item?.path();
            if item.join("mic.wav").exists() {
                let out = run.join(&name).join(format!("{}.wav", item.file_name().unwrap().to_string_lossy()));
                items.push((item, out));
            }
        }
    }
    items.sort();
    if items.is_empty() {
        bail!("no test items found under {}", testset.display());
    }
    let next = AtomicUsize::new(0);
    let audio_samples = AtomicUsize::new(0);
    let t0 = Instant::now();
    let errors = std::sync::Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for _ in 0..jobs.max(1).min(items.len()) {
            s.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some((item, out)) = items.get(i) else { break };
                let result = (|| -> Result<()> {
                    let (mic, rate) = read_wav_mono(&item.join("mic.wav"))?;
                    if rate != SAMPLE_RATE {
                        bail!("{}: expected 48 kHz", item.display());
                    }
                    let far_path = item.join("far.wav");
                    let far = if far_path.exists() { Some(read_wav_mono(&far_path)?.0) } else { None };
                    let target_path = item.join("target.wav");
                    let item_sample: Option<&Path> = if args.voxlock_auto {
                        None
                    } else {
                        args.voice_sample
                            .as_deref()
                            .or_else(|| (args.voxlock_dir.is_some() && target_path.exists()).then_some(target_path.as_path()))
                    };
                    let mut pipeline = args.build_with_sample(item_sample)?;
                    let (y, infos) = run_pipeline(&mut pipeline, &mic, far.as_deref())?;
                    audio_samples.fetch_add(mic.len(), Ordering::Relaxed);
                    if frames {
                        write_frames_csv(&out.with_extension("frames.csv"), &infos)?;
                    }
                    write_wav_mono(out, &y, SAMPLE_RATE)
                })();
                if let Err(e) = result {
                    errors.lock().unwrap().push(format!("{}: {e:#}", item.display()));
                }
            });
        }
    });
    let errors = errors.into_inner().unwrap();
    for e in &errors {
        eprintln!("error: {e}");
    }
    let secs = audio_samples.load(Ordering::Relaxed) as f64 / SAMPLE_RATE as f64;
    eprintln!("{} items, {:.0} s of audio in {:.1} s", items.len() - errors.len(), secs, t0.elapsed().as_secs_f64());
    if !errors.is_empty() {
        bail!("{} items failed", errors.len());
    }
    Ok(())
}

fn denoise(input: PathBuf, output: PathBuf, atten_lim: f32, post_filter: f32, model_dir: Option<PathBuf>) -> Result<()> {
    let (samples, rate) = read_wav_mono(&input)?;
    let t0 = Instant::now();
    let opts = DfOptions { atten_lim_db: atten_lim, post_filter_beta: post_filter, ..Default::default() };
    let mut df = match model_dir {
        Some(dir) => DeepFilter::with_model(DfModelOwned::from_dir(&dir)?.as_model(), opts)?,
        None => DeepFilter::new(opts)?,
    };
    let init = t0.elapsed();
    let sr = df.sample_rate() as u32;
    let hop = df.hop_size();
    let mut x = resample_all(&samples, rate, sr, Quality::Best);
    let latency = df.latency_samples();
    let orig_len = x.len();
    // Pad so the delayed tail is flushed, then trim the latency off the front.
    x.resize((orig_len + latency).div_ceil(hop) * hop, 0.0);
    let mut y = vec![0.0f32; x.len()];
    let t1 = Instant::now();
    for (i, o) in x.chunks_exact(hop).zip(y.chunks_exact_mut(hop)) {
        df.process(i, o)?;
    }
    let proc = t1.elapsed();
    let y = &y[latency..latency + orig_len];
    let out = resample_all(y, sr, rate, Quality::Best);
    write_wav_mono(&output, &out, rate)?;
    let audio_s = orig_len as f64 / sr as f64;
    eprintln!(
        "{:.2} s of audio | model init {:.0} ms | processing {:.0} ms | real-time factor {:.4} ({:.0}x real time)",
        audio_s,
        init.as_secs_f64() * 1e3,
        proc.as_secs_f64() * 1e3,
        proc.as_secs_f64() / audio_s,
        audio_s / proc.as_secs_f64()
    );
    Ok(())
}
