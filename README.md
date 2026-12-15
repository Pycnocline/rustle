# Mumble Lite

Ultra-low-footprint, cross-platform (**Windows & Linux**) Mumble client written in Rust using **Slint 1.19 (CPU software renderer, Fluent Light & Dark) + WASAPI / Cross-platform Audio + WebRTC AEC3 / Earshot 2.0**, preserving the minimalist Mumble channel-tree / chat / real-time telemetry interface with **0 MB GPU VRAM** and **0 Hz idle UI wakeups**.

## Workspace Architecture

- **`crates/mumble-dsp`** — Pure-Rust real-time audio & DSP pipeline:
  - **Resampling**: Precomputed 256-phase polyphase Blackman-sinc LUT (`StreamingResampler`, zero per-sample trig, passthrough skip when sample rates match) and 48 kHz -> 16 kHz anti-aliasing decimator (`Decimator3to1`).
  - **Codec**: Pure-Rust `rusty-opus` (`codec-rusty-opus` at 40 kbps default, complexity 5, zero C dependencies) or optional native C `libopus 1.5/1.6` (`codec-libopus` / `codec-libopus-dred` with Deep PLC / NoLACE / DRED).
  - **Zero-Calibration VAD**: `earshot` 2.0 minGRU VAD (`EarshotVad`) with pre-roll and hangover, skipped automatically in Push-To-Talk and Continuous modes.
  - **TX Chain**: Configurable mic pre-gain (`mic_gain_db`), TX high-pass filter (`enable_hpf`), WebRTC `aec3::pipelines::linear` (HPF -> AEC3 -> WebRTC NS -> AGC2, automatically bypassed when toggled off) + fast-path mute / PTT-idle / Push-to-Mute skip + `EarshotVad` + 20 ms Opus framing.
  - **Per-User RX Tracks & Comfort DSP**: Adaptive jitter buffer (`AdaptiveJitterBuffer`), Opus PLC/FEC, **Lazy Noise Suppression** (off by default, WebRTC NS or optional DeepFilterNet3 `deep-filter`, auto-suspended after 200 ms idle), **Comfort Auto-Level Window** (Gated LUFS with configurable `floor`/`ceiling` deadband, max boost limit, and adaptation speed), **Voice Clarity / Warm Soft EQ** (`RxEqPreset`), and configurable **Anti-Blast Lookahead Limiter** (`-1` / `-3` / `-6 dBTP`).
  - **Multi-User Spatial Mixer**: Automatic stereo panning (`±15%–25%`) across concurrent speakers, **Priority Speaker Smart Ducking** (`-6` to `-8 dB`), **Self-TX Ducking** (smoothly attenuates remote speakers while you talk), idle-tail zero-CPU gating (`has_pending_work()`), master lookahead soft limiter, synthesized non-blocking audio cues (`CuePlayer`), stereo WAV recording (`WavRecorder`), and loopback self-test bypass (`LOOPBACK_SESSION_ID`).
  - **Lock-Free Diagnostics**: `AtomicAudioDiagnostics` with continuous zero-buffer capture monitoring (triggers silent warning after 1.5 s of pure `0.0` / `AUDCLNT_BUFFERFLAGS_SILENT` frames).

- **`crates/mumble-core`** — Headless protocol, configuration, TOFU, avatars, and audio I/O:
  - Single-threaded Tokio runtime + `mpsc` control channel (`mumble-client-protocol` TLS control channel, TOFU certificate pinning & trusted cert management, persistent `rcgen` P-256 client identity with inspect/regenerate support, OCB2-AES128 UDP voice with automatic TCP tunnel fallback, force-TCP option, and configurable auto-reconnect).
  - **Mumble Parity State & Administration**: `mumble://` URL parsing with credentials and channel-path auto-join, saved bookmarks with auto UDP ping & startup auto-connect, own/remote **circular avatars** (`prepare_upload_avatar_png` / `decode_avatar_rgba` / `RequestBlobs`), channel listener toggle & listener volume, channel CRUD / linking / ACL editor, VoiceTarget #1 Whisper/Shout (`ChannelTree` or user sessions), multi-target text chat (`Channel` / `Tree` / `Direct DM` / `Ignore Messages` / `Clear Chat`), server info / access tokens / `Add Ban` & ban list / registered users / **Server `ContextActions`**, user stats / remote & local comments / continuous `0..200%` per-user volume / self-registration / server moderation (mute, deaf, suppress, priority speaker, move, kick, ban).
  - **Lazy Audio Activation**: WASAPI capture/loopback/playback streams only spin up when connecting, connected, recording, looping back, or when **Live Mic Preview** is toggled in Settings; offline TX DSP parks and idle RX mixer blocks at 0% CPU.
  - Windows WASAPI Shared Event-Driven capture, Automatic Stream Routing, and render loopback capture (`wasapi` + `AvSetMmThreadCharacteristicsW("Pro Audio")`), enforcing zero heap allocation, zero mutexes, and zero file/network I/O on audio threads.

- **`crates/mumble-win`** — Cross-platform **Slint (`backend-winit` + `renderer-software`, Fluent Light & Dark)** UI + Windows Tray/Raw Input:
  - Unified design system with runtime **Light / Dark theme** toggle, runtime **Simplified Chinese / English (`中文 / EN`)** switch, 32 inline vector SVG icons (zero external icon assets), searchable channel tree with **Expand All / Collapse All**, mouse hover hints, double-click actions (connect bookmark / join channel / DM user / inspect self), clickable chat links & sender DM, and floating right-click **`ContextMenu`**.
  - **Bottom Audio Dock & Multi-Zone Studio Meter**: Unified Mute Mic / Deafen / Record / Whisper controls paired alongside a multi-zone dBFS + peak-hold meter, VAD/TX pill, telemetry readout, and wrapped silent-mic alert banner; 6 responsive modals (`Connect & Bookmarks`, 4-tab `Settings`, `User`, `Channel & ACL`, `Server Hub`, `TOFU`) plus native `GetOpenFileNameW` avatar picker.
  - **0 Hz Idle Timer & 0 MB GPU VRAM**: Pure CPU software rendering (`softbuffer`, zero Direct3D/Direct2D/OpenGL/Vulkan DLL imports); meter timer activates strictly while audio streams are active.
  - **Zero-VRAM System Tray Residency (Windows)**: Minimizing to tray drops the Slint window and pixel buffer while keeping a dedicated `HWND_MESSAGE` tray host (`PostMessageW`-only communication) with status/recording/whisper indicators + conditional Raw Input shortcuts (`PTT`, `Toggle Mute`, `Toggle Deafen`, `Push-to-Whisper`, `Push-to-Mute`, `Toggle Record`).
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
