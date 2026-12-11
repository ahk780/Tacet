# Other people's work in Tacet

Tacet's own code is offered under the Apache License, Version 2.0 (`LICENSE`, `NOTICE`).
It stands on the work listed here, which keeps its own licences.

## Models built into the engine

| What | By | Licence | Where |
|---|---|---|---|
| DPDFNet2 48kHz HR (default full-band noise suppression network and weights) | Ceva Inc. (Rika et al.) | Apache-2.0 | `crates/tacet-core/models/dpdfnet2` |
| DTLN-aec 128 (neural residual acoustic echo cancellation network and weights) | Nils L. Westhausen and Bernd T. Meyer | MIT | `crates/tacet-core/models/dtln-aec` |
| DeepFilterNet3 (low-latency / low-CPU noise suppression network and weights) | Hendrik Schröter and contributors | MIT or Apache-2.0 | `crates/tacet-core/models/dfn3` |
| Hush (built-in background-voice network in the DeepFilterNet3 format) | its authors, see the licence file beside it | Apache-2.0 | `crates/tacet-core/models/hush` |

## Models downloaded on request

These are not part of Tacet. The app downloads them from their publishers only when you ask it to,
checks each file against a known SHA-256, and uses them on your computer.

| Model | Used for | By | Licence |
|---|---|---|---|
| Silero VAD | finding speech | Silero Team | MIT |
| Parakeet TDT 0.6B v3 | speech to text (25 European languages) | NVIDIA | CC-BY-4.0 |
| Whisper large-v3 turbo, Whisper base | speech to text (about 100 languages) | OpenAI | MIT |
| Moonshine base, Moonshine tiny | speech to text (English) | Moonshine AI | MIT |
| pyannote segmentation 3.0 | finding speaker changes | pyannote (Hervé Bredin) | MIT |
| TitaNet small | telling voices apart | NVIDIA | CC-BY-4.0 |
| Kokoro 82M | speaking | hexgrad | Apache-2.0 |
| Supertonic 3 | speaking | Supertone | OpenRAIL-M (free to use, with rules against harmful use) |
| Pocket TTS | speaking in a voice modelled on a sample of the user's own (English) | Kyutai | CC-BY-4.0 (its makers forbid copying a voice without that person's consent) |
| DPDFNet8 48kHz Ultra | high-capacity full-band 48 kHz noise suppression | Ceva Inc. (Rika et al.) | Apache-2.0 |
| VoxLock (int8) | target-speaker neural background voice isolation (auto-lock or Personal Voice Profile) | Arbaz Siddiqui | Apache-2.0 |

CC-BY-4.0 asks for attribution: if you ship a product built on Tacet that uses Parakeet or
TitaNet, name NVIDIA as their author, and Kyutai for Pocket TTS. OpenRAIL-M forbids some uses
of Supertonic (for example impersonating people without their consent); read its terms before
building on it. Kyutai asks the same of Pocket TTS: no copying of a voice without that
person's explicit consent. Tacet only makes a voice sample from somebody reading sentences
aloud at the microphone; keep that safeguard if you build on it.

The speech models are run through the conversions published by the sherpa-onnx project.

## Libraries

The complete list, with versions and licences, is produced from the build itself:

    cargo metadata --format-version 1 | python -c "import json,sys; [print(p['name'], p['version'], p['license']) for p in json.load(sys.stdin)['packages']]"
    cd app && npx license-checker --summary

The ones that do the heavy lifting:

| Library | Used for | Licence |
|---|---|---|
| tract | running the engine's networks | MIT or Apache-2.0 |
| sonora | acoustic echo cancellation (a Rust port of WebRTC's AEC3) | BSD-3-Clause |
| sherpa-onnx | speech recognition, speaker models, speech synthesis | Apache-2.0 |
| ONNX Runtime | running the downloaded models | MIT |
| symphonia | reading MP3, AAC, FLAC, OGG and other recordings | MPL-2.0 |
| libopus 1.6.1, through the opus and opusic-sys crates | decoding Opus recordings | BSD-3-Clause; the crates MIT or Apache-2.0, and BSD-3-Clause |
| wasapi, windows | sound devices on Windows | MIT |
| rtrb | passing audio between threads without waiting | MIT or Apache-2.0 |
| rustfft, realfft | Fourier transforms | MIT or Apache-2.0 |
| ureq, native-tls | downloads, and talking to the language model you choose | MIT or Apache-2.0 |
| chrono, serde, clap, anyhow | dates, files, the command line | MIT or Apache-2.0 |
| Tauri | the desktop window, tray and installer | MIT or Apache-2.0 |
| React, Vite, TypeScript | the window's contents | MIT, MIT, Apache-2.0 |

symphonia is under the Mozilla Public Licence 2.0: it is used unchanged; if you change its files,
those changes must be published under the same licence.

## Data used to measure Tacet (not shipped)

| Data | Used for | Licence |
|---|---|---|
| LibriSpeech (dev-clean) | word error rates | CC-BY-4.0 |
| EARS | clean speech for the sound tests | CC-BY-NC-4.0 (testing only; nothing is trained on it or shipped) |
| DEMAND | background noise for the sound tests | CC-BY-SA-3.0 (testing only) |
| ESC-50 | everyday noises for the sound tests | CC-BY-NC-3.0 (testing only) |
| DNSMOS (Microsoft) | estimating perceived quality | MIT |

## Not affiliated

Tacet is an independent project. It is not made by, connected to or endorsed by Krisp
Technologies, VB-Audio, or any of the authors above. Names of other products are used only to say
what Tacet works with.
