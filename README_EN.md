# Rustle

[简体中文](README.md) | English

A lightweight Windows-native Mumble voice client with **0 MB GPU VRAM** usage, built with Rust and Slint pure-CPU software rendering as a single standalone binary (`rustle.exe`).

Current version: `v1.4.5` · MSRV: Rust `1.98` (Edition 2024) · License: [MIT](LICENSE)

<a href="https://slint.dev">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/slint-ui/slint/master/logo/MadeWithSlint-logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/slint-ui/slint/master/logo/MadeWithSlint-logo-light.svg">
    <img alt="#MadeWithSlint" src="https://raw.githubusercontent.com/slint-ui/slint/master/logo/MadeWithSlint-logo-light.svg">
  </picture>
</a>

![Rustle UI Preview](docs/assets/rustle-hero-cover.png)

---

## Highlights

### Voice & Real-Time DSP (`mumble-dsp`)
- **Pure-Rust Opus 1.6.1 (`opus1`)**: Deep PLC, OSCE speech enhancement, BBWENet BWE, and DRED, dynamically aligned with Mumble protocol bitrate bounds (adaptive FEC / DRED compatible with standard clients).
- **Neural Denoise & Dereverb (DeepFilterNet3)**: Available on TX and on RX either globally or per user.
- **Silero VAD v6.2**: Embedded 16 kHz weights with configurable pre-roll (default `120 ms`, `0–150 ms`), continuous sensitivity slider, adjustable hangover, and near-field level gate to reduce distant-voice false triggers.
- **Speaker Voiceprint & Causal Target Speaker Extraction (CAM++ & VoxLock v2)**:
  - Embedded pure-Rust `int8` **CAM++** (192-dim cosine similarity, two-regime short-utterance calibration, and guided enrollment). A single ~5 s enrollment captures both the CAM++ profile and a 3 s clean reference clip (`voiceprint_ref.wav`).
  - Optional **VoxLock v2 Causal TSE**: dynamically loads ONNX Runtime (CPU INT8 and optional DirectML FP16 GPU acceleration) for low-latency streaming overlap separation and denoise replacement, plus **VoxLock + CAM++ Hybrid** mode to also block solo bystanders in Voice Activity mode.
  - **Auto Direct / Mirror Selection & Offline Import**: leaving the custom mirror field blank automatically probes direct sources (`huggingface.co` / `api.nuget.org`) vs. China mirrors (`hf-mirror.com` / Huawei Cloud NuGet), preferring direct connections when reachable. Also supports a custom HTTPS mirror prefix and SHA-256 verified offline import (`.onnx` / `.dll` / `.nupkg` / `.zip`).
- **Echo Cancellation & Jitter Buffer**: WebRTC AEC3 and a NetEQ-inspired pitch-preserving WSOLA adaptive jitter buffer.
- **Loudness & Transient Protection**: Per-user Gated LUFS normalization, 5–8 kHz de-esser, and soft limiter.
- **Spatial Audio & Mixing**:
  - Lightweight externalization (constant-power pan + ITD delay + head-shadow high shelf) with hysteresis-based smart auto-seating.
  - Dan Dugan gain-sharing automixer and dynamic spectral unmasking.
  - Optional unified comfort noise to avoid dead-silence gate pumping.
- **Sound Cues & TTS**: 13 redesigned built-in cues (toggleable and replaceable with custom WAV files) plus optional Windows SAPI voice announcements.

### UI & Desktop Features (`mumble-win`)
- **Pure-CPU UI Rendering**: Slint `renderer-software` with a custom frameless window — the UI itself uses **0 MB GPU VRAM** (the GPU is only used if you explicitly opt into optional VoxLock DirectML FP16 acceleration), with minimal footprint when minimized to the system tray.
- **Desktop Integration & Single-Instance Protection**: Single-instance lock that wakes/focuses the existing window, launch-at-startup, silent start minimized to tray, `mumble://` protocol handler integration, exponential backoff auto-reconnect (capped at 60 s), and portable mode (`portable.flag` + `rustle-data/` one-click migration).
- **Multi-State System Tray Icon**: Color-coded 3-bar waveform (green = speaking, yellow = muted, red = deafened, white = idle, cyan = whispering), orthogonal bottom-right red dot when recording, and top-right connecting/error badges.
- **Themes, Languages & Modal UX**: Fluent Light / Dark themes and Simplified Chinese / English UI; drag windows by the title bar even while modals are open, separate Apply / OK semantics in Preferences, resizable persistent split pane, dedicated tabless Connection & Voice Stats view, and channel delete confirmation modal.
- **Channel Drag-and-Drop & Rich Editors**: Channel tree drag-and-drop (self move, move users, reparent with cycle guard, Shift/Ctrl link/unlink), search, and hide-empty filter; standalone scrollable Markdown/HTML rich editors with inline images and toolbar right-aligned mode/preview toggles (personal comment & channel description); drag-and-drop / paste multimedia chat (cancellable), local-timezone timestamps, and zoomable image lightbox.
- **Zero-Dependency Auto-Updater**: Dedicated About and Check for Updates modals supporting GitHub Release checks, progress display, SHA-256 verification, ZIP extraction, and Windows in-place restart.
- **All 6 Hotkey Slots & Server Administration**: PTT, Mute, Deafen, Whisper, Push-to-Mute, and Record all support presets and custom key/mouse capture (including Mouse 3/X1/X2 and Escape to cancel); 8-tab settings with TOFU verification, client identity PEM backup export/import & registration, `Ctrl+K` quick connect, and consolidated Server Management / Channel Properties & ACL / User Properties & Admin dialogs.

---

## Download & Run

Grab `rustle-v<version>-windows-x86_64.zip` and `SHA256SUMS.txt` from [GitHub Releases](https://github.com/Pycnocline/rustle/releases), extract, and run `rustle.exe`.

- Links only standard Windows system DLLs — no external runtimes required for core voice chat (optional VoxLock Causal TSE assets can be downloaded or imported offline inside Preferences).
- Config, certificates, voiceprint profile, and reference clip are stored under `%APPDATA%\rustle` (falls back to legacy `%APPDATA%\mumble-lite`). Switch to portable mode from Preferences → Hotkeys & Appearance, or pass `--portable` / create `portable.flag` beside the executable to store data under `rustle-data/`.

---

## Build & Test from Source

### Prerequisites
- Rust `1.98+` (Edition 2024). `opus1` and CAM++ inference are pure Rust (no C compiler required).
- Windows native (MSVC): Visual Studio Build Tools with `rc.exe` / Windows SDK.
- Linux testing and Windows cross-compilation:
  ```bash
  sudo apt-get install -y pkg-config libfontconfig1-dev libxkbcommon-dev gcc-mingw-w64-x86-64 zip
  rustup target add x86_64-pc-windows-gnu
  ```

### Commands
```bash
# Run full workspace test suite (including Slint software-rendered ui_smoke)
cargo test --workspace --locked

# Cross-check / build Windows release from Linux
cargo check --target x86_64-pc-windows-gnu -p mumble-win --bin rustle --locked
cargo build --release --locked --target x86_64-pc-windows-gnu -p mumble-win --bin rustle

# Build Windows release natively (MSVC)
cargo build --release --locked -p mumble-win --bin rustle
```

Release binaries are emitted at `target/<triple>/release/rustle.exe` (`opt-level = "s"`, `opt-level = 3` for DSP crates, fat LTO, `codegen-units = 1`, `strip = true`).

---

## Workspace Layout

```text
crates/
  mumble-dsp/   # Real-time DSP (Opus 1.6.1, DeepFilterNet3, Silero VAD v6.2, CAM++, VoxLock v2 TSE, AEC3, NetEQ, spatial mixer, cues)
  mumble-core/  # Mumble session/protocol, WASAPI backend, config & ref WAV persistence, certs, avatars, Windows SAPI TTS
  mumble-win/   # Windows desktop app (Slint software UI, frameless window, multi-state tray, hotkeys, 8-tab settings, TSE assets, auto-updater)
.github/
  workflows/    # ci.yml (Linux tests + Windows MSVC check) and release.yml (tag-driven release packaging)
```

---

## Changelog

See [CHANGELOG.md](CHANGELOG.md).

---

## License & Acknowledgments

- Licensed under the [MIT License](LICENSE).
- The UI is built with [Slint](https://slint.dev), used under the Slint Royalty-free Desktop, Mobile, and Web Applications License 2.0.
- Embedded Silero VAD v6.2 16 kHz weights are sourced from [snakers4/silero-vad](https://github.com/snakers4/silero-vad) under the MIT License (see [`crates/mumble-dsp/assets/SILERO_VAD_LICENSE.txt`](crates/mumble-dsp/assets/SILERO_VAD_LICENSE.txt)).
- Embedded quantized 3D-Speaker CAM++ (ZH/EN) weights are derived from [modelscope/3D-Speaker](https://github.com/modelscope/3D-Speaker) (via `k2-fsa/sherpa-onnx`) under the Apache License 2.0 (see [`crates/mumble-dsp/assets/CAMPPLUS_LICENSE.txt`](crates/mumble-dsp/assets/CAMPPLUS_LICENSE.txt)).
- Optional Causal TSE downloads [VoxLock v2](https://huggingface.co/arbazsiddiqui/voxlock) weights and the [ONNX Runtime](https://github.com/microsoft/onnxruntime) DirectML runtime on demand (not bundled with the binary).
- Thanks to the authors of `opus1`, `deep-filter-rt`, `aec3`, `mumble-client-protocol`, and `slint`.
