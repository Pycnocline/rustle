# Mumble Lite

Ultra-low-footprint, cross-platform (**Windows & Linux**) Mumble client written in Rust using **Slint 1.19 (CPU software renderer, Fluent Light) + WASAPI / Cross-platform Audio + WebRTC AEC3 / Earshot 2.0**, preserving the classic minimalist Mumble channel-tree / chat / real-time telemetry interface with **0 MB GPU VRAM**.

## Workspace Architecture

- **`crates/mumble-dsp`** — Pure-Rust real-time audio & DSP pipeline:
  - **Resampling**: Precomputed 256-phase polyphase Blackman-sinc LUT (`StreamingResampler`, zero per-sample trig, passthrough skip when sample rates match) and 48 kHz -> 16 kHz anti-aliasing decimator (`Decimator3to1`).
  - **Codec**: Pure-Rust `rusty-opus` (`codec-rusty-opus` at complexity 5, default, zero C dependencies) or optional native C `libopus 1.5/1.6` (`codec-libopus` / `codec-libopus-dred` with Deep PLC / NoLACE / DRED).
  - **Zero-Calibration VAD**: `earshot` 2.0 minGRU VAD (`EarshotVad`) with pre-roll and hangover, skipped automatically in Push-To-Talk and Continuous modes.
  - **TX Chain**: WebRTC `aec3::pipelines::linear` (HPF -> AEC3 -> WebRTC NS -> AGC2, automatically bypassed when toggled off) + fast-path mute / PTT-idle skip + `EarshotVad` + 20 ms Opus framing.
  - **Per-User RX Tracks**: Adaptive jitter buffer (`AdaptiveJitterBuffer`), Opus PLC/FEC, **Lazy Noise Suppression** (off by default, WebRTC NS or optional DeepFilterNet3 `deep-filter`, auto-suspended after 200 ms idle), **Gated LUFS** (ITU-R BS.1770-4 K-weighting gated by `earshot` 2.0 so gain freezes on silence/noise), and 1.5 ms lookahead soft limiter (`-1.0 dBTP`).
  - **Multi-User Spatial Mixer**: Automatic stereo panning (`±15%–25%`) across concurrent speakers, Priority Speaker Smart Ducking (`-6` to `-8 dB`), idle-tail zero-CPU gating (`has_pending_work()`), master `-1.0 dBTP` soft limiter, synthesized non-blocking audio cues (`CuePlayer`), stereo WAV recording (`WavRecorder`), and loopback self-test bypass (`LOOPBACK_SESSION_ID`).
  - **Lock-Free Diagnostics**: `AtomicAudioDiagnostics` with continuous zero-buffer capture monitoring (triggers silent warning after 1.5 s of pure `0.0` / `AUDCLNT_BUFFERFLAGS_SILENT` frames).

- **`crates/mumble-core`** — Headless protocol, configuration, TOFU, and audio I/O:
  - Single-threaded Tokio runtime + `mpsc` control channel (`mumble-client-protocol` TLS control channel, TOFU certificate pinning & trusted cert management, persistent `rcgen` P-256 client identity with inspect/regenerate support, OCB2-AES128 UDP voice with automatic TCP tunnel fallback, force-TCP option, and configurable auto-reconnect).
  - **Mumble Parity State & Administration**: Server bookmarks with live UDP ping & startup auto-connect, channel listener toggle & listener volume, channel CRUD / linking / ACL editor, VoiceTarget #1 Whisper/Shout (`ChannelTree` or user sessions), multi-target text chat (Channel / Tree / Direct DM), server info / access tokens / ban list / registered users, user stats / remote & local comments / self-registration / server moderation (mute, deaf, suppress, priority speaker, move, kick, ban).
  - **Lazy Audio Activation**: WASAPI capture/loopback/playback streams only spin up when connecting, connected, recording, looping back, or when **Live Mic Preview** is toggled in Settings; offline TX DSP parks and idle RX mixer blocks at 0% CPU.
  - Windows WASAPI Shared Event-Driven capture, Automatic Stream Routing, and render loopback capture (`wasapi` + `AvSetMmThreadCharacteristicsW("Pro Audio")`), enforcing zero heap allocation (including allocation-free `WasapiError::EventTimeout` matching), zero mutexes, and zero file/network I/O on audio threads.

- **`crates/mumble-win`** — Cross-platform **Slint (`backend-winit` + `renderer-software`, Fluent Light)** UI + Windows Tray/Raw Input:
  - Modular Fluent Light UI across the searchable minimalist channel tree (with `[Listen]` / `[Link]` badges), multi-target chat composer & word-wrapped log, single-line elided telemetry bar + meter + wrapped silent-mic alert banner, and 6 responsive modals (`Connect & Bookmarks`, 4-tab `Settings`, `User`, `Channel & ACL`, `Server & Admin`, `TOFU`) supporting `Escape` / `×` / Cancel close.
  - **0 Hz Idle Timer & 0 MB GPU VRAM**: Pure CPU software rendering (`softbuffer`, zero Direct3D/Direct2D/OpenGL/Vulkan DLL imports); meter timer activates strictly while audio streams are active.
  - **Zero-VRAM System Tray Residency (Windows)**: Minimizing to tray drops the Slint window and pixel buffer while keeping a dedicated `HWND_MESSAGE` tray host (`PostMessageW`-only communication) with status/recording/whisper indicators + conditional Raw Input shortcuts (PTT, Toggle Mute, Toggle Deafen, Push-to-Whisper).
  - **Automatic Crash Diagnostics**: Logs Rust panics and unhandled Win32 SEH exceptions to `crash.log` (`%APPDATA%\mumble-lite\crash.log` on Windows / `~/.config/mumble-lite/crash.log` on Linux).

## Build & Verify

```bash
# Run all workspace unit tests + headless Slint software-renderer UI tests (Windows or Linux)
cargo test --workspace

# Run only the Slint headless interactive & PNG snapshot UI test suite
cargo test -p mumble-win --test ui_smoke

# Verify optional DeepFilterNet3 feature compilation
cargo check -p mumble-dsp --features deep-filter

# Cross-compile optimized Windows x86_64 executable from Linux (requires mingw-w64)
cargo build --release --target x86_64-pc-windows-gnu --bin mumble-lite

# Native Windows / Linux release build (optionally with libopus Deep PLC / DRED or DeepFilterNet3)
cargo build --release --bin mumble-lite
# Optional features:
# cargo build --release --bin mumble-lite --no-default-features --features codec-libopus
# cargo build --release --bin mumble-lite --features deep-filter
```
