//! The model catalogue and the on-disk model store.
//!
//! Models are large, so they are not shipped with the app: each one is downloaded when the user
//! asks for the feature that needs it. Every download is checked against a SHA-256 hash that is
//! part of this source file, so a damaged or tampered file is never loaded.
//!
//! On disk each model has a directory of its own under the store's root:
//!
//! ```text
//! models/
//!   parakeet-v3/            the unpacked model
//!     tacet-model.json      written last; its presence means "installed and verified"
//!   .downloads/             partial downloads, resumed when the user tries again
//! ```

use std::fs::{self, File};
use std::io::{self, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::http::{self, Timeouts};

/// What a model is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelKind {
    /// Finds the stretches of audio that contain speech.
    VoiceDetector,
    /// Turns speech into text.
    Transcriber,
    /// Finds where one talker stops and another starts.
    SpeakerSegmenter,
    /// Turns a voice into a fingerprint, to tell talkers apart.
    SpeakerEncoder,
    /// Turns text into speech.
    Voice,
    /// High-resolution neural noise suppression engine.
    NoiseSuppressor,
    /// Target-speaker neural background voice isolation.
    VoiceIsolator,
}

/// How a model's files are laid out and loaded.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelFormat {
    SileroVad,
    NemoTransducer,
    Whisper,
    Moonshine,
    Pyannote,
    SpeakerEmbedding,
    Kokoro,
    Supertonic,
    Pocket,
    DpdfNet,
    VoxLock,
}

/// One entry of the catalogue.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct ModelSpec {
    /// Short stable name, also the directory name.
    pub id: &'static str,
    /// Name shown to people.
    pub name: &'static str,
    pub kind: ModelKind,
    pub format: ModelFormat,
    /// Where it is downloaded from.
    pub url: &'static str,
    /// SHA-256 of the downloaded file, in lowercase hex.
    pub sha256: &'static str,
    /// Size of the download in bytes.
    pub bytes: u64,
    /// Licence of the model's weights.
    pub licence: &'static str,
    /// Who made it.
    pub author: &'static str,
    /// Languages it handles, for people to read.
    pub languages: &'static str,
    /// One sentence for the model picker.
    pub about: &'static str,
    /// Part of the standard set that "set up the assistant" installs.
    pub recommended: bool,
}

impl ModelSpec {
    /// The name of the downloaded file.
    pub fn file_name(&self) -> &'static str {
        self.url.rsplit('/').next().unwrap_or(self.url)
    }

    /// Whether the download is an archive that must be unpacked.
    pub fn is_archive(&self) -> bool {
        self.file_name().ends_with(".tar.bz2")
    }
}

macro_rules! release {
    ($path:literal) => {
        concat!("https://github.com/k2-fsa/sherpa-onnx/releases/download/", $path)
    };
}

/// Every model Tacet knows how to use.
pub static CATALOGUE: &[ModelSpec] = &[
    ModelSpec {
        id: "silero-vad",
        name: "Silero VAD",
        kind: ModelKind::VoiceDetector,
        format: ModelFormat::SileroVad,
        url: release!("asr-models/silero_vad.onnx"),
        sha256: "9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6",
        bytes: 643_854,
        licence: "MIT",
        author: "Silero Team",
        languages: "any",
        about: "Finds speech in audio, so that only speech is transcribed.",
        recommended: true,
    },
    ModelSpec {
        id: "parakeet-v3",
        name: "Parakeet TDT 0.6B v3",
        kind: ModelKind::Transcriber,
        format: ModelFormat::NemoTransducer,
        url: release!("asr-models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8.tar.bz2"),
        sha256: "1495e91b59d7fc53ddca91f3431758ec99f8fa253fdb0e1e851be0f72b14b0f9",
        bytes: 487_211_443,
        licence: "CC-BY-4.0",
        author: "NVIDIA",
        languages: "25 European languages, detected automatically",
        about: "The best all-round choice: very accurate, fast, with punctuation and capital letters.",
        recommended: true,
    },
    ModelSpec {
        id: "whisper-turbo",
        name: "Whisper large-v3 turbo",
        kind: ModelKind::Transcriber,
        format: ModelFormat::Whisper,
        url: release!("asr-models/sherpa-onnx-whisper-turbo.tar.bz2"),
        sha256: "b11acbbcd660b44a8e0df33724feb5aaa709cf65668f2823d59f656312544f22",
        bytes: 563_790_207,
        licence: "MIT",
        author: "OpenAI",
        languages: "99 languages",
        about: "For languages Parakeet does not cover, such as Arabic, Chinese, Hindi, Japanese or Urdu. Slower.",
        recommended: false,
    },
    ModelSpec {
        id: "whisper-base",
        name: "Whisper base",
        kind: ModelKind::Transcriber,
        format: ModelFormat::Whisper,
        url: release!("asr-models/sherpa-onnx-whisper-base.tar.bz2"),
        sha256: "911b2083efd7c0dca2ac3b358b75222660dc09fb716d64fbfc417ba6c99ff3de",
        bytes: 207_557_382,
        licence: "MIT",
        author: "OpenAI",
        languages: "99 languages",
        about: "A small download that understands many languages, with lower accuracy.",
        recommended: false,
    },
    ModelSpec {
        id: "moonshine-base-en",
        name: "Moonshine base (English)",
        kind: ModelKind::Transcriber,
        format: ModelFormat::Moonshine,
        url: release!("asr-models/sherpa-onnx-moonshine-base-en-quantized-2026-02-27.tar.bz2"),
        sha256: "43232c1d13013d37317163baec3135bd771a186a4356f28c889bab453bb0e891",
        bytes: 111_266_225,
        licence: "MIT",
        author: "Moonshine AI",
        languages: "English",
        about: "A small, quick English model for modest computers.",
        recommended: false,
    },
    ModelSpec {
        id: "moonshine-tiny-en",
        name: "Moonshine tiny (English)",
        kind: ModelKind::Transcriber,
        format: ModelFormat::Moonshine,
        url: release!("asr-models/sherpa-onnx-moonshine-tiny-en-quantized-2026-02-27.tar.bz2"),
        sha256: "9ec31b342d8fa3240c3b81b8f82e1cf7e3ac467c93ca5a999b741d5887164f8d",
        bytes: 29_858_559,
        licence: "MIT",
        author: "Moonshine AI",
        languages: "English",
        about: "The smallest English model: for very old computers or a quick try.",
        recommended: false,
    },
    ModelSpec {
        id: "pyannote-segmentation",
        name: "pyannote segmentation 3.0",
        kind: ModelKind::SpeakerSegmenter,
        format: ModelFormat::Pyannote,
        url: release!("speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2"),
        sha256: "24615ee884c897d9d2ba09bb4d30da6bb1b15e685065962db5b02e76e4996488",
        bytes: 6_958_444,
        licence: "MIT",
        author: "pyannote (Hervé Bredin)",
        languages: "any",
        about: "Finds who speaks when in a recording, including people talking over each other.",
        recommended: true,
    },
    ModelSpec {
        id: "titanet-small",
        name: "TitaNet small",
        kind: ModelKind::SpeakerEncoder,
        format: ModelFormat::SpeakerEmbedding,
        url: release!("speaker-recongition-models/nemo_en_titanet_small.onnx"),
        sha256: "ad4a1802485d8b34c722d2a9d04249662f2ece5d28a7a039063ca22f515a789e",
        bytes: 40_257_283,
        licence: "CC-BY-4.0",
        author: "NVIDIA",
        languages: "any",
        about: "Recognises voices, to label the talkers in a meeting.",
        recommended: true,
    },
    ModelSpec {
        id: "kokoro",
        name: "Kokoro 82M",
        kind: ModelKind::Voice,
        format: ModelFormat::Kokoro,
        url: release!("tts-models/kokoro-int8-multi-lang-v1_0.tar.bz2"),
        sha256: "72c347230107ef8a31098ec4d468a605244beef5f1ed00db97efa13518800653",
        bytes: 132_353_410,
        licence: "Apache-2.0",
        author: "hexgrad",
        languages: "English (American and British), Chinese",
        about: "Natural-sounding voices, 28 of them English, for spoken translation.",
        recommended: false,
    },
    ModelSpec {
        id: "supertonic",
        name: "Supertonic 3",
        kind: ModelKind::Voice,
        format: ModelFormat::Supertonic,
        url: release!("tts-models/sherpa-onnx-supertonic-3-tts-int8-2026-05-11.tar.bz2"),
        sha256: "82fa96f91c4ef8abaae3a14a3f4153facf88bed821d1f7331cec2700f432c427",
        bytes: 128_774_318,
        licence: "OpenRAIL-M (free to use, with rules against harmful use)",
        author: "Supertone",
        languages: "31 languages",
        about: "Fast voices for spoken translation into languages Kokoro does not speak.",
        recommended: false,
    },
    ModelSpec {
        id: "pocket-tts",
        name: "Pocket TTS",
        kind: ModelKind::Voice,
        format: ModelFormat::Pocket,
        url: release!("tts-models/sherpa-onnx-pocket-tts-int8-2026-01-26.tar.bz2"),
        sha256: "f4da7c7bd465f7b91e89191487fe90504396a51d6f0bcf94d0787633e2657293",
        bytes: 98_337_865,
        licence: "CC-BY-4.0 (its makers forbid copying a voice without that person's consent)",
        author: "Kyutai",
        languages: "English",
        about: "Speaks in a copy of your own voice, made from a short sample you record.",
        recommended: false,
    },
    ModelSpec {
        id: "dpdfnet8-48khz-hr",
        name: "DPDFNet8 48kHz Ultra",
        kind: ModelKind::NoiseSuppressor,
        format: ModelFormat::DpdfNet,
        url: "https://huggingface.co/Ceva-IP/DPDFNet/resolve/main/onnx/dpdfnet8_48khz_hr.onnx",
        sha256: "7b3afbb260a08fe9af3d16e3bda992971be1e7e951d1dee7c2d235f5c43f5631",
        bytes: 14_857_107,
        licence: "Apache-2.0",
        author: "Ceva Inc.",
        languages: "any",
        about: "Studio-grade full-band 48 kHz noise cancellation for very loud environments (higher CPU use than the built-in DPDFNet2).",
        recommended: false,
    },
    ModelSpec {
        id: "voxlock-int8",
        name: "VoxLock Voice Isolation",
        kind: ModelKind::VoiceIsolator,
        format: ModelFormat::VoxLock,
        url: release!("speech-enhancement-models/sherpa-onnx-voxlock-int8.tar.bz2"),
        sha256: "bcb947f9e8676d3e963f6048b0088505c84f0843bfdc88cb26dde3264d81570b",
        bytes: 72_508_647,
        licence: "Apache-2.0",
        author: "Arbaz Siddiqui",
        languages: "any",
        about: "Neural background voice cancellation that locks onto your voice (automatically or from your Personal Voice Profile) and removes nearby talkers.",
        recommended: false,
    },
];

/// Look a model up by its id.
pub fn find(id: &str) -> Option<&'static ModelSpec> {
    CATALOGUE.iter().find(|m| m.id == id)
}

/// All models of one kind, in catalogue order (the preferred one first).
pub fn of_kind(kind: ModelKind) -> impl Iterator<Item = &'static ModelSpec> {
    CATALOGUE.iter().filter(move |m| m.kind == kind)
}

/// What an installation is doing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Stage {
    Downloading,
    Verifying,
    Unpacking,
    Done,
}

/// Progress of an installation.
#[derive(Clone, Debug, Serialize)]
pub struct Progress {
    pub id: String,
    pub stage: Stage,
    /// Bytes handled so far in this stage.
    pub done: u64,
    /// Bytes this stage has to handle.
    pub total: u64,
}

/// One row of the model list shown to people.
#[derive(Clone, Debug, Serialize)]
pub struct ModelStatus {
    #[serde(flatten)]
    pub spec: ModelSpec,
    pub installed: bool,
    /// Bytes of an unfinished download that the next attempt will continue from.
    pub partial_bytes: u64,
    pub path: Option<String>,
}

/// The marker written into a model's directory once it is complete.
#[derive(Serialize, Deserialize)]
struct Marker {
    id: String,
    sha256: String,
}

const MARKER: &str = "tacet-model.json";

/// The directory that holds the installed models.
#[derive(Clone, Debug)]
pub struct ModelStore {
    root: PathBuf,
}

impl ModelStore {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    /// The store in the standard place for this user.
    pub fn standard() -> Self {
        Self::new(crate::paths::models_dir())
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    fn dir_of(&self, id: &str) -> PathBuf {
        self.root.join(id)
    }

    fn downloads(&self) -> PathBuf {
        self.root.join(".downloads")
    }

    fn part_of(&self, spec: &ModelSpec) -> PathBuf {
        self.downloads().join(format!("{}.part", spec.file_name()))
    }

    /// Whether a model is installed and is the version this catalogue describes.
    pub fn is_installed(&self, spec: &ModelSpec) -> bool {
        let Ok(text) = fs::read_to_string(self.dir_of(spec.id).join(MARKER)) else {
            return false;
        };
        match serde_json::from_str::<Marker>(&text) {
            Ok(marker) => marker.id == spec.id && marker.sha256 == spec.sha256,
            Err(_) => false,
        }
    }

    /// The directory of an installed model.
    pub fn installed(&self, id: &str) -> Result<PathBuf> {
        let spec = find(id).ok_or_else(|| anyhow!("There is no model called \"{id}\"."))?;
        if self.is_installed(spec) {
            Ok(self.dir_of(id))
        } else {
            bail!("The model \"{}\" is not installed yet.", spec.name)
        }
    }

    /// The first installed model of a kind, preferring `wanted` when it is installed.
    pub fn pick(&self, kind: ModelKind, wanted: Option<&str>) -> Option<&'static ModelSpec> {
        if let Some(spec) = wanted.and_then(find) {
            if spec.kind == kind && self.is_installed(spec) {
                return Some(spec);
            }
        }
        of_kind(kind).find(|spec| self.is_installed(spec))
    }

    /// The whole catalogue with what is installed.
    pub fn list(&self) -> Vec<ModelStatus> {
        CATALOGUE
            .iter()
            .map(|spec| {
                let installed = self.is_installed(spec);
                let partial_bytes = if installed {
                    0
                } else {
                    fs::metadata(self.part_of(spec)).map(|m| m.len()).unwrap_or(0)
                };
                ModelStatus {
                    spec: *spec,
                    installed,
                    partial_bytes,
                    path: installed.then(|| self.dir_of(spec.id).to_string_lossy().into_owned()),
                }
            })
            .collect()
    }

    /// Remove an installed model and any unfinished download of it.
    pub fn remove(&self, id: &str) -> Result<()> {
        let spec = find(id).ok_or_else(|| anyhow!("There is no model called \"{id}\"."))?;
        let dir = self.dir_of(spec.id);
        if dir.exists() {
            fs::remove_dir_all(&dir).with_context(|| format!("Could not remove {}", dir.display()))?;
        }
        let _ = fs::remove_file(self.part_of(spec));
        Ok(())
    }

    /// Download, verify and unpack a model. Returns its directory.
    ///
    /// `progress` is called a few times a second. Setting `cancel` stops the work; what has been
    /// downloaded so far is kept, and the next call continues from there.
    pub fn install(
        &self,
        spec: &ModelSpec,
        progress: &mut dyn FnMut(&Progress),
        cancel: &AtomicBool,
    ) -> Result<PathBuf> {
        let dir = self.dir_of(spec.id);
        if self.is_installed(spec) {
            return Ok(dir);
        }
        fs::create_dir_all(self.downloads())
            .with_context(|| format!("Could not create {}", self.downloads().display()))?;

        let part = self.part_of(spec);
        self.download(spec, &part, progress, cancel)?;

        // Unpack into a temporary directory first, so that a half-unpacked model can never be
        // mistaken for an installed one.
        let staging = self.root.join(format!(".{}.unpacking", spec.id));
        if staging.exists() {
            fs::remove_dir_all(&staging)?;
        }
        fs::create_dir_all(&staging)?;
        let outcome = (|| -> Result<()> {
            if spec.is_archive() {
                unpack(spec, &part, &staging, progress, cancel)?;
            } else {
                fs::copy(&part, staging.join(spec.file_name()))?;
            }
            Ok(())
        })();
        if let Err(e) = outcome {
            let _ = fs::remove_dir_all(&staging);
            return Err(e);
        }

        // Archives hold a single top-level directory; that directory becomes the model's.
        let content = single_directory(&staging).unwrap_or_else(|| staging.clone());
        let marker = Marker { id: spec.id.to_string(), sha256: spec.sha256.to_string() };
        if dir.exists() {
            fs::remove_dir_all(&dir)?;
        }
        rename_with_retry(&content, &dir)
            .with_context(|| format!("Could not move the model into {}", dir.display()))?;
        if staging.exists() {
            let _ = fs::remove_dir_all(&staging);
        }
        fs::write(dir.join(MARKER), serde_json::to_vec_pretty(&marker)?)?;
        let _ = fs::remove_file(&part);

        progress(&Progress { id: spec.id.to_string(), stage: Stage::Done, done: spec.bytes, total: spec.bytes });
        Ok(dir)
    }

    /// Fetch the file into `part`, continuing an earlier attempt, and check its hash.
    fn download(
        &self,
        spec: &ModelSpec,
        part: &Path,
        progress: &mut dyn FnMut(&Progress),
        cancel: &AtomicBool,
    ) -> Result<()> {
        let mut report = Reporter::new(spec.id, Stage::Downloading, spec.bytes);
        let mut attempts = 0;
        loop {
            let have = fs::metadata(part).map(|m| m.len()).unwrap_or(0);
            if have > spec.bytes {
                // Not ours, or the catalogue changed: start again.
                fs::remove_file(part)?;
                continue;
            }
            if have == spec.bytes {
                break;
            }
            match fetch(spec, part, have, &mut report, progress, cancel) {
                Ok(()) => {}
                Err(e) if cancel.load(Ordering::Relaxed) => return Err(e),
                Err(e) => {
                    attempts += 1;
                    let now = fs::metadata(part).map(|m| m.len()).unwrap_or(0);
                    if now > have {
                        attempts = 0; // it is getting somewhere; keep going
                    }
                    if attempts >= 4 {
                        return Err(e.context(format!("Could not download {}", spec.name)));
                    }
                    log::warn!("download of {} interrupted ({e:#}); trying again", spec.id);
                    std::thread::sleep(Duration::from_secs(2));
                }
            }
        }

        // Verify what is on disk, whatever way it got there.
        let mut report = Reporter::new(spec.id, Stage::Verifying, spec.bytes);
        let mut file = BufReader::with_capacity(1 << 20, File::open(part)?);
        let mut hasher = Sha256::new();
        let mut buf = vec![0u8; 1 << 20];
        loop {
            if cancel.load(Ordering::Relaxed) {
                bail!("Cancelled.");
            }
            let n = file.read(&mut buf)?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
            report.add(n as u64, progress);
        }
        let actual = hex(&hasher.finalize());
        if actual != spec.sha256 {
            let _ = fs::remove_file(part);
            bail!(
                "The download of {} is damaged (its checksum does not match), so it was deleted. Please try again.",
                spec.name
            );
        }
        Ok(())
    }
}

/// One HTTP request that appends to `part` from byte `have`.
fn fetch(
    spec: &ModelSpec,
    part: &Path,
    have: u64,
    report: &mut Reporter,
    progress: &mut dyn FnMut(&Progress),
    cancel: &AtomicBool,
) -> Result<()> {
    let agent = http::agent(Timeouts::DOWNLOAD);
    let mut request = agent.get(spec.url);
    if have > 0 {
        request = request.header("Range", format!("bytes={have}-"));
    }
    let response = request.call().map_err(|e| anyhow!("{e}"))?;
    let status = response.status().as_u16();
    let mut file = match status {
        206 => fs::OpenOptions::new().append(true).open(part)?,
        200 => File::create(part)?, // the server ignored the range: start over
        other => bail!("the server answered {other}"),
    };
    let mut done = if status == 206 { have } else { 0 };
    report.set(done, progress);

    let mut reader = response.into_body().into_reader();
    let mut buf = vec![0u8; 256 * 1024];
    loop {
        if cancel.load(Ordering::Relaxed) {
            file.flush()?;
            bail!("Cancelled.");
        }
        let n = match reader.read(&mut buf) {
            Ok(n) => n,
            Err(e) => {
                file.flush()?;
                return Err(anyhow!("the connection was lost ({e})"));
            }
        };
        if n == 0 {
            break;
        }
        done += n as u64;
        if done > spec.bytes {
            bail!("the server sent more data than the model is known to have");
        }
        file.write_all(&buf[..n])?;
        report.set(done, progress);
    }
    file.flush()?;
    if done < spec.bytes {
        bail!("the connection closed early");
    }
    Ok(())
}

/// Unpack a `.tar.bz2` archive, refusing anything but plain files and directories inside `to`.
fn unpack(
    spec: &ModelSpec,
    archive: &Path,
    to: &Path,
    progress: &mut dyn FnMut(&Progress),
    cancel: &AtomicBool,
) -> Result<()> {
    let total = fs::metadata(archive)?.len();
    let mut report = Reporter::new(spec.id, Stage::Unpacking, total);
    let consumed = Arc::new(AtomicU64::new(0));
    let counted =
        Counting { inner: BufReader::with_capacity(1 << 20, File::open(archive)?), count: consumed.clone() };
    let mut tar = tar::Archive::new(bzip2::read::BzDecoder::new(counted));
    for entry in tar.entries()? {
        if cancel.load(Ordering::Relaxed) {
            bail!("Cancelled.");
        }
        let mut entry = entry?;
        let kind = entry.header().entry_type();
        if !(kind.is_file() || kind.is_dir()) {
            continue; // links and devices have no business in a model archive
        }
        // `unpack_in` refuses paths that would land outside `to`.
        if !entry.unpack_in(to)? {
            bail!("The archive of {} contains a file outside its own folder.", spec.name);
        }
        report.set(consumed.load(Ordering::Relaxed).min(total), progress);
    }
    report.set(total, progress);
    Ok(())
}

/// Counts the compressed bytes read, which is what unpacking progress is measured in.
struct Counting<R> {
    inner: R,
    count: Arc<AtomicU64>,
}

impl<R: Read> Read for Counting<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.count.fetch_add(n as u64, Ordering::Relaxed);
        Ok(n)
    }
}

/// Throttles progress reports to a few per second.
struct Reporter {
    progress: Progress,
    last: Instant,
}

impl Reporter {
    fn new(id: &str, stage: Stage, total: u64) -> Self {
        Self {
            progress: Progress { id: id.to_string(), stage, done: 0, total },
            last: Instant::now() - Duration::from_secs(1),
        }
    }

    fn set(&mut self, done: u64, sink: &mut dyn FnMut(&Progress)) {
        self.progress.done = done;
        if self.last.elapsed() >= Duration::from_millis(200) || done >= self.progress.total {
            self.last = Instant::now();
            sink(&self.progress);
        }
    }

    fn add(&mut self, more: u64, sink: &mut dyn FnMut(&Progress)) {
        self.set(self.progress.done + more, sink);
    }
}

fn hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

/// If `dir` holds exactly one entry and it is a directory, return it.
fn single_directory(dir: &Path) -> Option<PathBuf> {
    let mut entries = fs::read_dir(dir).ok()?.filter_map(|e| e.ok());
    let first = entries.next()?;
    if entries.next().is_some() {
        return None;
    }
    let path = first.path();
    path.is_dir().then_some(path)
}

/// Rename a directory; on Windows a virus scanner may hold a fresh file open for a moment.
fn rename_with_retry(from: &Path, to: &Path) -> io::Result<()> {
    let mut tries = 0;
    loop {
        match fs::rename(from, to) {
            Ok(()) => return Ok(()),
            Err(e) if tries < 20 => {
                tries += 1;
                log::debug!("rename failed ({e}); retrying");
                std::thread::sleep(Duration::from_millis(250));
            }
            Err(e) => return Err(e),
        }
    }
}

/// Find a file in a model directory by a test on its name. Looks in sub-directories too and
/// returns the alphabetically first match, so the result does not depend on the file system.
pub fn find_file(dir: &Path, wanted: impl Fn(&str) -> bool + Copy) -> Option<PathBuf> {
    fn walk(dir: &Path, depth: usize, wanted: &dyn Fn(&str) -> bool, found: &mut Vec<PathBuf>) {
        let Ok(entries) = fs::read_dir(dir) else { return };
        for entry in entries.filter_map(|e| e.ok()) {
            let path = entry.path();
            if path.is_dir() {
                if depth < 3 {
                    walk(&path, depth + 1, wanted, found);
                }
            } else if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                if wanted(name) {
                    found.push(path);
                }
            }
        }
    }
    let mut found = Vec::new();
    walk(dir, 0, &wanted, &mut found);
    found.sort();
    found.into_iter().next()
}

/// Like [`find_file`], with an error that names what was missing.
pub fn need_file(dir: &Path, what: &str, wanted: impl Fn(&str) -> bool + Copy) -> Result<String> {
    find_file(dir, wanted)
        .map(|p| p.to_string_lossy().into_owned())
        .ok_or_else(|| anyhow!("The model in {} is incomplete: its {what} is missing.", dir.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_catalogue_is_well_formed() {
        let mut ids = std::collections::HashSet::new();
        for spec in CATALOGUE {
            assert!(ids.insert(spec.id), "duplicate id {}", spec.id);
            assert!(spec.url.starts_with("https://"), "{} must be fetched over https", spec.id);
            assert_eq!(spec.sha256.len(), 64, "{} needs a SHA-256", spec.id);
            assert!(spec.sha256.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)));
            assert!(spec.bytes > 0);
            assert!(!spec.licence.is_empty() && !spec.author.is_empty());
            assert!(spec.id.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-'));
        }
        for kind in [
            ModelKind::VoiceDetector,
            ModelKind::Transcriber,
            ModelKind::SpeakerSegmenter,
            ModelKind::SpeakerEncoder,
            ModelKind::Voice,
            ModelKind::NoiseSuppressor,
            ModelKind::VoiceIsolator,
        ] {
            assert!(of_kind(kind).next().is_some(), "no model of kind {kind:?}");
        }
    }

    #[test]
    fn hex_is_lowercase_and_padded() {
        assert_eq!(hex(&[0x00, 0x0f, 0xa0, 0xff]), "000fa0ff");
    }
}
