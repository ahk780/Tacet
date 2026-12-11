<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/banner-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/banner-light.svg">
    <img alt="Tacet — Open-Source Local AI Noise Cancellation & Meeting Assistant" src="docs/banner-light.svg" width="100%">
  </picture>
</p>

<h1 align="center">Tacet</h1>

<p align="center">
  <strong>The free, open-source, 100% local alternative to Krisp.</strong><br>
  Real-time 48 kHz AI noise cancellation, background voice isolation, hybrid neural echo removal,<br>
  offline meeting transcription, AI notes, cross-meeting Q&amp;A, and local MCP — with zero cloud and zero telemetry.
</p>

<p align="center">
  <a href="https://github.com/ahk780/Tacet/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/ahk780/Tacet/actions/workflows/ci.yml/badge.svg"></a>
  <a href="LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-0f766e?style=flat-square"></a>
  <img alt="Rust 1.91+" src="https://img.shields.io/badge/rust-1.91%2B-ea580c?style=flat-square&logo=rust&logoColor=white">
  <img alt="Platform: Windows 10/11" src="https://img.shields.io/badge/platform-Windows%2010%20%2F%2011-0284c7?style=flat-square&logo=windows&logoColor=white">
  <img alt="100% Local & Offline" src="https://img.shields.io/badge/privacy-100%25%20local%20%26%20offline-0f766e?style=flat-square">
  <img alt="Audio: 48 kHz Full-Band" src="https://img.shields.io/badge/audio-48%20kHz%20full--band-0d9488?style=flat-square">
  <img alt="Tests: 193 Passing" src="https://img.shields.io/badge/tests-193%20passing-16a34a?style=flat-square">
</p>

<p align="center">
  <a href="#why-tacet-vs-krisp">Why Tacet</a> &bull;
  <a href="#features">Features</a> &bull;
  <a href="#how-it-works">Architecture</a> &bull;
  <a href="#benchmarks">Benchmarks</a> &bull;
  <a href="#quick-start">Quick Start</a> &bull;
  <a href="#cli--local-mcp-server">CLI &amp; MCP</a> &bull;
  <a href="#privacy">Privacy</a> &bull;
  <a href="#honest-limits">Honest Limits</a>
</p>

---

> ***tacet*** *(Latin: "it is silent")* — the instruction in a musical score for an instrument to remain quiet.
> Everything runs locally on your CPU in Rust + Tauri. Your microphone audio, transcripts, voiceprints, and notes never leave your machine.

---

## Why Tacet vs. Krisp

Benchmarked head-to-head on Windows 11 against the installed desktop **Krisp** app over real virtual audio routing (identical 48 kHz test material, polarity-normalized so Krisp's output inversion is never penalized):

| Dimension | Tacet (Open Source) | Krisp Desktop (Paid Cloud App) |
| :--- | :--- | :--- |
| **Price & License** | **Free forever** (`Apache-2.0` with attribution) | Paid subscription / freemium minutes |
| **Account & Telemetry** | **None** — 100% offline on disk | Account login required; cloud sync |
| **Memory Footprint (NC active)** | **~51 MB RAM** (~15 MB engine off) | ~2,203 MB RAM (17 processes) — **43× heavier** |
| **Audio Bandwidth** | **Full 48 kHz** (0–24 kHz preserved) | Band-limited to **32 kHz** (−18 dB > 16 kHz) |
| **Noise Removal (PESQ, 20-clip live match)** | **3.21** (DPDFNet2) / **3.24** (glitch-free) | 2.32 (2.38 glitch-free) |
| **Intelligibility (ESTOI)** | **0.937** | 0.845 |
| **DNSMOS OVRL / SIG / BAK / P.808** | **3.35 / 3.58 / 4.16 / 4.04** | 3.15 / 3.40 / 4.07 / 3.80 |
| **Clean Speech Transparency (PESQ / SI-SDR)** | **4.51 / 19.5 dB** (whispers: **4.25**) | 3.76–3.92 / 16.5–18.2 dB (whispers: 2.29) |
| **Downstream ASR Word Error Rate** | **5.87%** (DPDFNet8) / **5.37%** (VoxLock) | 11.24% (9.86% glitch-free) — **~2× more errors** |
| **Distant / Reverberant Room Speech** | Preserves & de-reverbs (**2.48–2.57 PESQ**) | Drops distant speech −68 dB after ~3 s |
| **Cross-Meeting AI Memory ("Ask all")** | **100% local** (LLM or zero-LLM BM25) | Cloud-hosted paid tier |
| **Local AI Assistant Integration (MCP)** | **Built-in `tacet mcp`** (11 read/write tools) | Cloud API / integrations only |
| **Returning-Speaker Auto-Naming** | **100% local voiceprints** (`known_voices.json`) | Manual / calendar-only |

---

## Features

### Real-Time Audio & Studio DSP
- **Two-Way 48 kHz AI Noise Cancellation** — Removes keyboards, fans, traffic, dogs, sirens, and babies from *both* your microphone and what you hear. Choose **DPDFNet2 48kHz HR** (default), optional **DPDFNet8 48kHz Ultra** (14 MB), or ultra-light **DeepFilterNet3** (30 ms).
- **Background Voice Isolation** — Keeps your voice and eliminates nearby colleagues or TVs with built-in **Hush** or optional **VoxLock** hybrid isolation (3-second Auto-Lock or instant frame-1 lock via your local **Personal Voice Profile**).
- **Hybrid Neural Echo Cancellation** — WebRTC AEC3 linear filter + polarity-invariant GCC-PHAT fast delay lock + **DTLN-aec 128** neural residual echo canceller (`~80 dB` converged ERLE, clean double-talk).
- **Room-Echo Removal (Dereverb)** — Frequency-tapered 10-tap regularized online WPE inside the STFT, tightening lively rooms while keeping dry speech virtually untouched.
- **Studio Voice & Mic Protection** — Zero-latency adaptive-tilt broadcast clarity EQ, dynamic de-esser, soft-knee vocal compressor, opt-in smooth pause noise gate, auto loudness leveling, soft-knee limiter, plus live **speaking-while-muted**, **clipping**, and **mic-health coaching** alerts.
- **One-Click Presets & Synced A/B Tester** — Instant presets (*Balanced*, *Noisy Office*, *Echoey Room*, *Studio Voice*, *Low Latency*), live raw-vs-cleaned sparkline graph, and a time-synced Before/After audio player.
- **Zero-Friction Call Setup** — 1-click **VB-CABLE** installation (`winget`), interactive per-app setup guide (*Zoom, Teams, Discord, Google Meet, OBS*), and automatic third-party virtual-mic conflict avoidance (never double-processes Krisp, NVIDIA Broadcast, Sonar, or Voicemod).

### Local Meeting Assistant & Team Memory
- **Live Transcription & Speaker Diarization** — Real-time streaming captions for both sides of a call with speaker separation, custom vocabulary spelling correction, and live caption translation.
- **Known Voices (Returning-Colleague Recognition)** — Rename `"Speaker 1"` once and Tacet remembers their voiceprint locally (`known_voices.json`) to name them automatically in future calls and imported recordings. Forget anyone in one click.
- **Live Moment Bookmarks ("Pin moment")** — Flag critical moments in one click from the live meeting view, the always-on-top compact call widget, any post-call transcript line, or globally from *any* app with **`Ctrl+Alt+B`**. Pinned moments flow into AI notes, Markdown/HTML/Email/Slack exports, and search.
- **Structured Notes & Per-Meeting Templates** — Summary, key points, decisions, action items with owners & due dates, open questions, and timestamped topics. Pick *General*, *Stand-up*, *1:1*, *Sales*, *Interview*, or *Lecture* templates — powered by your local LLM (Ollama, LM Studio, llama.cpp) or **template-aware offline notes without any LLM**.
- **"Ask all" Cross-Meeting Local AI Q&A** — Query across *every* stored meeting with `[Meeting Title · Date · Time]` citations, powered by your local LLM or instant zero-LLM BM25 retrieval.
- **Cross-Meeting Action Items ("To do") & `.ics` Calendar Sync** — Track open commitments across all calls in one hub; point Tacet at any local `.ics` file or private ICS URL (Google/Outlook/iCloud — zero OAuth) to preview upcoming meetings and auto-name calls.
- **Talk Time & Speaking Insights** — Per-speaker share bars, pace coaching badges (*Calm / Clear / Fast pace*), filler-word counts (*"um"*, *"uh"*, *"you know"*, *"basically"*…), questions asked, longest turns, and conversation balance tips.
- **Instant Export & Optional Webhook Push** — Export to **Markdown**, **self-contained dark/light HTML**, **plain text**, **Follow-Up Email**, **Slack/Teams recap**, **SRT**, **WebVTT**, or **JSON**, or push recaps on demand to your own Slack/Discord/Teams/JSON webhook.
- **Import Any Recording** — Drop in `WAV`, `MP3`, `M4A`, `AAC`, `FLAC`, `OGG`, `Opus`, `MP4`, `MKV`, `WebM`, `CAF`, or `AIFF` files for full offline transcription, speaker diarization, and notes at ~10× real time on CPU.

### Live Voice & Accessibility
- **Live Voice Interpreter** — Speak in your language; Tacet translates and speaks to the other side in theirs via local neural TTS.
- **Clear Second Voice** — Speaks your words in a crisp synthetic voice (or an English voice modeled on a locally consented sample of your own voice) for noisy environments, accents, or poor microphones.

### Always-On-Top Companion, CLI & Local MCP
- **Compact Call Widget** — Floating `408 × 152` always-on-top HUD with 1-click Mute (pulsing red when speaking while muted), NC, Voices, Echo, Studio, Pin, level meter, and Start/End meeting.
- **Global Hotkeys & System Tray** — System-wide shortcuts for **Mute** (`Ctrl+Alt+M`), **Noise Cancellation** (`Ctrl+Alt+N`), and **Pin Moment** (`Ctrl+Alt+B`).
- **100% Local Bi-Directional MCP Server (`tacet mcp`)** — Connect Claude Desktop, Cursor, Windsurf, VS Code, or Antigravity directly to your local meetings with **11 read/write tools** and zero cloud accounts.

---

## How It Works

Sound is processed at **48 kHz in lock-free 10 ms frames** — audio threads never wait for a lock, a file, or the network:

```mermaid
flowchart LR
    Mic["Microphone (48 kHz)"] --> HPF["25 Hz 2nd-Order\nRumble Filter"]
    Spk["Speaker Ref"] -.-> AEC
    HPF --> AEC["Hybrid Neural AEC\n(AEC3 + GCC-PHAT +\nDTLN-aec 128)"]
    AEC --> STFT["48 kHz STFT\n(WPE Dereverb +\nDPDFNet2/8 or DFN3 +\nHush Voice Focus)"]
    STFT --> Iso["Optional VoxLock\nTarget-Speaker\nIsolator"]
    Iso --> Studio["Studio Voice\n(Adaptive EQ, De-Esser,\nCompressor, Gate)"]
    Studio --> Gain["Auto Gain &\nSoft-Knee Limiter"]
    Gain --> Out["Virtual Mic\n(VB-CABLE)"]
    Gain -.-> Tap["Lock-Free Tap\n(Live ASR, Diarization,\nNotes & Local MCP)"]
```

### Workspace Layout

```text
crates/
├── tacet-core     # Pure-Rust DSP engine (filters, hybrid neural AEC, DPDFNet2/8, DFN3, WPE, Hush, Studio Voice, AGC, limiter)
├── tacet-audio    # Windows WASAPI engine, virtual-cable routing, clock-drift compensation, call-app detection
├── tacet-assist   # Offline ASR, VAD, diarization, Known Voices, notes, BM25 Q&A, calendar, webhooks, exports, TTS
├── tacet-app      # Headless application core shared by the desktop UI and CLI
└── tacet-cli      # Full CLI (`tacet`) + 100% local stdio MCP server (`tacet mcp`)
app/               # Tauri 2 desktop shell (src-tauri) + React/TypeScript UI (src)
eval/              # Reproducible benchmark suite (PESQ, ESTOI, DNSMOS, SI-SDR, ERLE, WER, live device comparison)
```

---

## Benchmarks

All results below were measured locally on CPU (no GPU required) using the reproducible test harness in [`eval/`](eval/).

### Summary at a Glance

| Suite | Metric | Untreated Mic | Tacet Default (`DPDFNet2`) | Tacet Ultra (`DPDFNet8` / `VoxLock`) |
| :--- | :--- | :---: | :---: | :---: |
| **Clean speech** (10 clips) | PESQ / ESTOI / SI-SDR | — | **4.51** / **0.997** / **19.5 dB** | **4.51+** / **0.997** |
| **Noise** (60 clips, 0–20 dB) | PESQ / ESTOI / DNSMOS OVRL | 1.60 / 0.79 / 2.49 | **3.13** / **0.930** / **3.32** | **3.21** / **0.940** / **3.32** |
| **Echo** (18 clips, nonlinear) | Converged ERLE / Double-Talk PESQ | 0 dB / 1.38 | **79.9–82.8 dB** / **2.70** | — |
| **Room echo** (24 clips, 0.3–1.2 s) | PESQ / ESTOI / DNSMOS OVRL | 1.72 / 0.72 / 2.27 | **2.48** / **0.842** / **2.81** | **2.57** / **0.850** / **2.83** |
| **Background voices** (40 clips) | Pause Atten. / pDNSMOS OVRL / PESQ | — | **25.9 dB** / **3.92** / **2.98** | **28.4 dB** / **3.95** / **3.00** |
| **Heavy Noise ASR** (`0 dB` WER) | Moonshine-base Word Error Rate | 14.73% (DFN3: 19.27%) | **11.27%** | **10.91%** (−43% vs DFN3) |

<details>
<summary><strong>Expand full benchmark tables &amp; methodology (Noise, Echo, Reverb, VoxLock, ASR, Soak Test)</strong></summary>

#### Noise (60 mixtures, 0 to +20 dB SNR)

| Metric | Untreated | DFN3 (Low-CPU) | DPDFNet2 (Default) | DPDFNet8 (Ultra) |
| :--- | :---: | :---: | :---: | :---: |
| Speech quality (PESQ, 1–4.6) | 1.60 | 2.74 | **3.13** | **3.21** |
| Background quality (DNSMOS BAK, 1–5) | 2.71 | 4.13 | **4.16** (**4.17** Studio) | **4.16** |
| Overall quality (DNSMOS OVRL, 1–5) | 2.49 | 3.28 | **3.32** (**3.35** Studio) | **3.32** |
| DNSMOS P.808 (1–5) | 3.24 | 3.94 | **4.01** | **4.02** |
| Intelligibility (ESTOI, 0–1) | 0.79 | 0.90 | **0.93** | **0.94** |
| SI-SDR (25 Hz HPF on / off) | 4.4 dB | 15.9 dB | **14.1 dB** / **18.2 dB** | **14.4 dB** / **18.6 dB** |

- **Clean speech**: **PESQ 4.51**, **ESTOI 0.997**, **SI-SDR 19.5 dB** at full 48 kHz (0–24 kHz) using ~10.5% of one CPU core.
- **Echo (18 linear + nonlinear mixtures, 10–120 ms delay, −10 to +10 dB SER)**: Converged ERLE **79.9–82.8 dB**; double-talk PESQ **2.70** (**+7.53 dB** SI-SDR vs 1.38 / −0.30 dB untreated); near-end-only PESQ **4.23** (**+12.53 dB** SI-SDR).
- **Room echo (24 clips, RT60 0.3–1.2 s)**: Frequency-tapered 10-tap regularized WPE (`delay = 4`) + DPDFNet2 lifts PESQ `1.72 → 2.48` (`2.57` DPDFNet8), ESTOI `0.72 → 0.84` (`0.85`), SI-SDR `5.16 → 7.23 dB`, DNSMOS OVRL `2.27 → 2.81` (`2.83`), while keeping dry clean speech at **4.26 PESQ / 0.987 ESTOI / 16.9 dB SI-SDR**.
- **Background voices (40 mixtures, +5 to +25 dB SIR)**: Built-in Hush hits **25.9 dB** pause attenuation, **3.92** pDNSMOS OVRL, **2.98** PESQ. Optional **VoxLock** hybrid isolation (running at **2.2× real time** on CPU + Personal Voice Profile) reaches **28.4 dB** pause attenuation (`26.7 dB` Auto-Lock, 40 dB non-target rejection), **4.48** pDNSMOS BAK, **3.95** OVRL, **3.00** PESQ, and **0.933** ESTOI.
- **ASR WER & VAD (80 LibriSpeech mixtures / 2,200 words via Moonshine-base)**: `0 dB` noise WER drops from `19.27%` (DFN3) / `14.73%` (raw) to **`11.27%`** (`DPDFNet2`) and **`10.91%`** (`DPDFNet8` / Studio Voice). `+10 dB` noise drops to **`2.36%`**. Formant-subband VAD hits **92.7%** recall in heavy noise (`1.0%` false alarms), **96.0%** on clean speech (**84%** whispers vs 65% DFN3), and **97.0%** in reverberant rooms.
- **Transcription & Diarization**: Parakeet v3 scores **3.0% WER** at ~10× real time on CPU; live captions appear ~1 s after speech using ~10% of one core.
- **30-Minute Live Window Soak Test**: Stable `1,103–1,108 MB` RAM with live ASR models loaded (57–60 threads, 471–480 handles, zero dropped frames, ~1 ms UI response). Five minutes after a meeting ends, speech models unload automatically and memory drops to **`~51 MB`** (NC active) / **`~15 MB`** (engine off).
- **1-Hour MP3 Import (96 kbit/s)**: Imported in 6 minutes on CPU (~10× real time); all 966 utterances detected and assigned to the right speaker.
- **Virtual Cable Fidelity (VB-CABLE on Windows 11)**: Correlation `0.999`, level within `0.01 dB`, ~65 ms mic-to-virtual-mic end-to-end latency (~60 ms on speaker side).

</details>

---

## Quick Start

### Prerequisites (Windows 10 / 11)
- [Rust](https://rustup.rs) (toolchain version is pinned automatically via `rust-toolchain.toml`)
- [CMake](https://cmake.org) + Visual Studio C++ Build Tools (used to build the bundled Opus decoder)
- [Node.js](https://nodejs.org) 20+ (WebView2 is already built into Windows 11)

### Build & Run

```powershell
git clone https://github.com/ahk780/Tacet.git
cd Tacet

# 1. Build the voice engine & CLI (target/release/tacet.exe)
cargo build --release

# 2. Build the desktop app & Windows installer (target/release/bundle/nsis/)
cd app
npm install
npm run tauri build
```

For active UI development:

```powershell
cd app
npm run tauri dev
```

### Try Without a Call or Microphone (Demo Mode)

```powershell
$env:TACET_DEMO_CALL = "crates/tacet-assist/tests/assets/call.wav"
# Optional: also route cleaned audio into your real VB-CABLE virtual mic:
# $env:TACET_DEMO_OUTPUT = "cable"
cd app; npm run tauri dev
```

### Models & Local LLMs
- **Noise cancellation & Hybrid Neural AEC** work immediately with zero downloads.
- Open **Models** in the app (or run `tacet models install`) to fetch the recommended offline speech bundle (~540 MB, SHA-256 verified) plus optional **DPDFNet8 Ultra** (14 MB), **VoxLock Voice Isolation**, and TTS voices.
- For generative meeting notes, live translation, and synthesized Q&A, start [Ollama](https://ollama.com) or [LM Studio](https://lmstudio.ai) — Tacet auto-discovers it under **Settings → Language model**. Even without any LLM installed, Tacet generates template-aware offline notes and answers questions via local BM25 retrieval.

---

## CLI & Local MCP Server

### Command-Line Interface

Everything in the desktop app is scriptable from `tacet`:

```bash
tacet devices                                    # List audio devices & check virtual cable
tacet run                                        # Clean your microphone live until Ctrl+C
tacet process in.wav out.wav                     # Denoise any WAV file
tacet models install                             # Download recommended local speech models
tacet listen                                     # Transcribe a live call & generate notes
tacet meetings import interview.mp3              # Transcribe, diarize & summarize any recording
tacet meetings list | show | search | export     # Inspect, search & export (md/html/email/slack/srt/vtt/json)
tacet meetings ask <id> "What did we decide?"    # Q&A on one meeting (local LLM or offline BM25)
tacet meetings ask-all "My open commitments?"    # Cross-meeting local AI Q&A with citations
tacet meetings todos [--all] [--owner Alex]      # Cross-meeting action-item tracker
tacet meetings pin <id> --at 95 "Ship Friday"    # Pin a key moment on any meeting
tacet meetings calendar                          # Upcoming calls from your local/ICS calendar
tacet meetings voices [--forget Name]            # Manage locally learned speaker voiceprints
tacet interpret --to es                          # Real-time translated voice output
tacet interpret --same-language                  # Speak your words in a clear synthetic voice
tacet words add Kubernetes "Priya Raman"         # Custom spelling vocabulary
tacet mcp                                        # 100% local stdio MCP server (11 tools)
```

### Connect to Claude Desktop, Cursor, Windsurf, or Antigravity (MCP)

Copy this snippet (or click **Copy MCP config** in **Settings → AI assistants (MCP)**) to give your AI assistant 100% local read/write memory over your meetings — zero cloud required:

```json
{
  "mcpServers": {
    "tacet": {
      "command": "tacet",
      "args": ["mcp"]
    }
  }
}
```

<details>
<summary><strong>All 11 local MCP tools exposed by <code>tacet mcp</code></strong></summary>

| Tool | Description |
| :--- | :--- |
| `list_meetings` | List stored meetings (newest first) with speakers, open action count & previews |
| `search_meetings` | Full-text search across titles, notes, pinned moments, and transcripts |
| `get_meeting` | Retrieve a meeting as `markdown`, `html`, `email`, `slack`, `text`, `srt`, `vtt`, or `json` |
| `ask_all_meetings` | BM25 cross-meeting retrieval returning cited `[Title · Date · Time]` evidence |
| `list_action_items` | Aggregate open or completed action items across all meetings (filterable by owner) |
| `complete_action_item` | Mark an action item done or undone directly in local meeting files |
| `add_action_item` | Append a new action item (with optional owner & due date) to a meeting |
| `add_bookmark` | Pin a timestamped highlight onto a meeting |
| `rename_meeting` | Rename any stored meeting |
| `add_vocabulary` | Teach Tacet custom names, acronyms, and domain terms |
| `get_status` | Local version, meeting count, open action items, vocabulary & installed models |

</details>

---

## Privacy

- **Zero audio retention by default** — Sound is processed in RAM and discarded immediately. Recordings are kept only when you explicitly turn on *Keep the sound* (always inform participants where required by law).
- **Plain local files you own** — Meetings, notes, `known_voices.json`, settings, and models live in `%LOCALAPPDATA%\app.tacet.desktop` (override with `TACET_DATA_DIR`). Delete a meeting and it is gone; uninstall with *Delete application data* to wipe everything cleanly.
- **Zero accounts, zero telemetry, zero analytics** — Tacet only touches the network for actions you explicitly initiate: downloading SHA-256-verified models, polling an `.ics` calendar URL you enter, pushing a recap when you click *Send to webhook*, or calling a remote LLM URL you configure (with a clear warning if non-local).
- **Consented voice sample** — Creating a local voice sample requires reading aloud freshly prompted sentences verified by Tacet so only your own voice is enrolled.

---

## Honest Limits

Tacet is transparent about where it still has edges:

- **Windows only for live sound** — Live capture/playback uses Windows WASAPI. The DSP core, assistant, and CLI are pure Rust and cross-platform, with macOS CoreAudio and Linux PipeWire backends welcome via PRs.
- **Uses VB-CABLE as its virtual microphone** — A signed kernel audio driver is beyond what an independent OSS project ships today; Tacet installs/detects free [VB-CABLE](https://vb-audio.com/Cable/) automatically (1-click in the app). Cleaning *incoming* speaker audio requires a second virtual cable or spare output.
- **Consecutive interpreter & second voice** — Real-time accent conversion preserving an exact speaker identity has no open-weight model yet; Tacet provides consecutive sentence-level translation/re-voicing (~2–5 s turn-around) and optional local Pocket TTS voice resemblance (0.30–0.40 cosine similarity).
- **First-time speakers start as "Speaker 1", "Speaker 2"** — Once renamed, Tacet learns their voiceprint locally and names them automatically on future calls (forget anyone in Settings). Very similar voices can occasionally merge or split.
- **Single-machine local tool** — No hosted team workspaces, cloud share links, or mobile companion app; share recaps via standalone HTML/Markdown export, optional webhooks, or `tacet mcp`.

---

## Tests

```powershell
cargo test --workspace            # 193 tests (model-backed tests skip gracefully if models aren't installed)
cd app; npm run build             # TypeScript type-check + Vite production bundle
```

End-to-end automated verification covers the full application without hardware (`crates/tacet-app/tests/app.rs`), voice-sample consent (`tests/own_voice.rs`), live latency (`tests/live.rs`), multi-format audio imports (WAV/MP3/M4A/AAC/FLAC/OGG/Opus/MP4/MKV/WebM/CAF/AIFF), MCP JSON-RPC round-trips, and desktop smoke/tray/soak harnesses (`app/e2e/`).

---

## Contributing, License & Attribution

Contributions are warmly welcomed! See [CONTRIBUTING.md](CONTRIBUTING.md) for build setup, coding standards, DSP benchmark verification, and PR guidelines.

- **License**: Licensed under the **[Apache License, Version 2.0](LICENSE)** — free for anyone to use, modify, and distribute (including commercially), **provided you give clear attribution** by keeping the copyright notice and [NOTICE](NOTICE) file intact and stating any modifications made to the files (Apache-2.0 Sections 4(b) & 4(d)).
- **Attribution**: Please credit **Tacet** (`https://github.com/ahk780/Tacet`) when reusing or modifying this project.
- **Third-Party Models & Libraries**: See [THIRD-PARTY.md](THIRD-PARTY.md) for all bundled and downloadable model licenses.

*Tacet is an independent open-source project and is not affiliated with Krisp Technologies or VB-Audio.*
