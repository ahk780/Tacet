# Contributing to Tacet

Thank you for helping make local, private, open-source audio & meeting intelligence better for everyone!

## Principles

1. **100% local & zero telemetry** — Never introduce background phone-home requests, analytics, or mandatory cloud accounts. Any network feature (model downloads, `.ics` calendars, remote LLMs, webhooks) must be strictly opt-in and transparent.
2. **Evidence-based DSP changes** — Audio changes in `crates/tacet-core` must be measured with `eval/score.py` across `clean`, `noise`, `echo`, and `reverb` (plus `wer_eval` where applicable). Never trade speech quality (PESQ/ESTOI) away without clear justification.
3. **Permissive open licenses only** — All dependencies and downloadable models must use permissive open licenses compatible with `Apache-2.0` (update [THIRD-PARTY.md](THIRD-PARTY.md) when adding models or crates).
4. **Backward-compatible user data** — New fields in `settings.json`, `meeting.json`, and `known_voices.json` must use `#[serde(default)]` so existing user data upgrades smoothly.

## Development Setup

### Prerequisites
- Rust (toolchain auto-selected from `rust-toolchain.toml`)
- CMake + Visual Studio C++ Build Tools (Windows)
- Node.js 20+

### Common Commands

```powershell
# Check the entire Rust workspace (must compile with zero warnings)
cargo check --workspace --examples --tests

# Run all automated tests
cargo test --workspace

# Type-check and build the desktop UI
cd app
npm install
npm run build

# Run the desktop app in dev mode (or pass TACET_DEMO_CALL for hardware-free testing)
npm run tauri dev
```

### Benchmarking DSP Changes

```powershell
# Build release CLI
cargo build --release -p tacet-cli

# Process evaluation suites and score with PESQ, ESTOI, DNSMOS, SI-SDR, and ERLE
target\release\tacet.exe batch eval\out\testset eval\out\runs\my_change --suites clean,noise --jobs 12
target\release\tacet.exe batch eval\out\testset eval\out\runs\my_change --suites echo --echo-cancellation --jobs 12
eval\.venv\Scripts\python.exe eval\score.py --run eval\out\runs\my_change --suites clean,noise,echo
```

## Pull Requests

- Keep PRs focused and well-scoped.
- Ensure `cargo check --workspace --examples --tests`, `cargo test --workspace`, and `cd app && npm run build` all pass with zero warnings.
- For DSP changes, paste before/after benchmark numbers in the PR description.
- For UI changes, attach a screenshot or short clip (light & dark mode appreciated!).
- Contributions are licensed under the project's **Apache-2.0** license (see [LICENSE](LICENSE) and [NOTICE](NOTICE)).

## High-Impact Areas Looking for Contributors

- **macOS (CoreAudio)** and **Linux (PipeWire / PulseAudio)** live device backends in `crates/tacet-audio`
- Additional localization & multi-language filler-word lists
- Accessibility & keyboard navigation polish in `app/src/`
