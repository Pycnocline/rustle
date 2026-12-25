# Rustle

[简体中文](README.md) | English

A lightweight Windows-native Mumble voice client with **0 MB GPU VRAM** usage, built with Rust and Slint pure-CPU software rendering as a single standalone binary (`rustle.exe`).

Current version: `v1.2.2` · MSRV: Rust `1.98` (Edition 2024) · License: [MIT](LICENSE)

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
- **Silero VAD v6.2**: Embedded 16 kHz weights with configurable pre-roll (default `120 ms`, `0–150 ms`), continuous sensitivity slider, adjustable hangover, near-field level gate, and speaker voiceprint gating to reduce distant-voice false triggers.
- **Echo Cancellation & Jitter Buffer**: WebRTC AEC3 and a NetEQ-inspired pitch-preserving WSOLA adaptive jitter buffer.
- **Loudness & Transient Protection**: Per-user Gated LUFS normalization, 5–8 kHz de-esser, and soft limiter.
- **Spatial Audio & Mixing**:
  - Lightweight externalization (constant-power pan + ITD delay + head-shadow high shelf) with hysteresis-based smart auto-seating.
  - Dan Dugan gain-sharing automixer and dynamic spectral unmasking.
  - Optional unified comfort noise to avoid dead-silence gate pumping.
- **Sound Cues & TTS**: 13 redesigned built-in cues (toggleable and replaceable with custom WAV files) plus optional Windows SAPI voice announcements.

### UI & Desktop Features (`mumble-win`)
- **Pure-CPU Rendering**: Slint `renderer-software` with a custom frameless window; zero GPU / D3D / OpenGL / Vulkan runtime dependencies and minimal footprint when minimized to the system tray.
- **Themes & Languages**: Fluent Light / Dark themes and Simplified Chinese / English UI.
- **Channels & Rich Chat**: Channel search, hide-empty filter, hover cards for rich channel notes with read state, drag-and-drop / paste multimedia sending (with cancel support), local-timezone timestamps, and zoomable image lightbox.
- **All 6 Hotkey Slots**: PTT, Mute, Deafen, Whisper, Push-to-Mute, and Record all support presets and custom key/mouse capture (including Mouse 3/X1/X2 and Escape to cancel).
- **8-Tab Settings & Administration**: Audio Devices, Microphone, Listen & Mix, Hotkeys & UI, Profile, Sounds & Speech, Troubleshooting, and Network; includes TOFU verification, certificate registration, channel editing, ACL, and ban management.

---

## Download & Run

Grab `rustle-v<version>-windows-x86_64.zip` and `SHA256SUMS.txt` from [GitHub Releases](https://github.com/Pycnocline/rustle/releases), extract, and run `rustle.exe`.

- Links only standard Windows system DLLs — no external runtimes required.
- Config and certificates are stored under `%APPDATA%\rustle` (falls back to legacy `%APPDATA%\mumble-lite`).

---

## Build & Test from Source

### Prerequisites
- Rust `1.98+` (Edition 2024). `opus1` is pure Rust (no C compiler required for the codec).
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
  mumble-dsp/   # Real-time DSP (Opus 1.6.1, DeepFilterNet3, Silero VAD v6.2, AEC3, NetEQ, spatial mixer, cues)
  mumble-core/  # Mumble session/protocol, WASAPI backend, config, certs, avatars, Windows SAPI TTS
  mumble-win/   # Windows desktop app (Slint software UI, frameless window, tray, hotkeys, 8-tab settings)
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
- Thanks to the authors of `opus1`, `deep-filter-rt`, `aec3`, `mumble-client-protocol`, and `slint`.
