# Mumble Lite

Ultra-low-footprint, high-quality Windows Mumble client written in Rust using **Win32 API + Direct2D/DirectWrite + WASAPI**, preserving the classic minimalist Mumble channel-tree / chat / meter interface.

## Workspace Architecture

- **`crates/mumble-dsp`** — Pure-Rust real-time audio & DSP pipeline:
  - **Resampling**: Zero-allocation streaming windowed-sinc (`StreamingResampler`) and 48 kHz -> 16 kHz anti-aliasing decimator (`Decimator3to1`).
  - **Codec**: Pure-Rust `rusty-opus` (`codec-rusty-opus`, default, zero C dependencies) or optional native C `libopus 1.5/1.6` (`codec-libopus` / `codec-libopus-dred` with Deep PLC / NoLACE / DRED).
  - **Zero-Calibration VAD**: `earshot` 2.0 minGRU VAD (`EarshotVad`) with pre-roll and hangover.
  - **TX Chain**: WebRTC `aec3::pipelines::linear` (HPF -> AEC3 -> WebRTC NS -> AGC2) + `EarshotVad` + 20 ms Opus framing.
  - **Per-User RX Tracks**: Adaptive jitter buffer (`AdaptiveJitterBuffer`), Opus PLC/FEC, **Lazy Noise Suppression** (off by default, WebRTC NS or optional DeepFilterNet3 `deep-filter`, auto-suspended after 200 ms idle), **Gated LUFS** (ITU-R BS.1770-4 K-weighting gated by `earshot` 2.0 so gain freezes on silence/noise), and 1.5 ms lookahead soft limiter (`-1.0 dBTP`).
  - **Multi-User Spatial Mixer**: Automatic stereo panning (`±15%–25%`) across concurrent speakers, Priority Speaker Smart Ducking (`-6` to `-8 dB`), and master `-1.0 dBTP` soft limiter.
  - **Lock-Free Diagnostics**: `AtomicAudioDiagnostics` with continuous zero-buffer capture monitoring (triggers silent warning after 1.5 s of pure `0.0` / `AUDCLNT_BUFFERFLAGS_SILENT` frames).

- **`crates/mumble-core`** — Headless protocol, configuration, TOFU, and audio I/O:
  - `mumble-client-protocol` TLS control channel, TOFU self-signed certificate pinning, persistent `rcgen` client identity, OCB2-AES128 UDP voice with automatic TCP tunnel fallback.
  - Windows WASAPI Shared Event-Driven capture, Automatic Stream Routing, and render loopback capture (`wasapi` + `AvSetMmThreadCharacteristicsW("Pro Audio")`), enforcing zero heap allocation, zero mutexes, and zero file/network I/O on audio threads.

- **`crates/mumble-win`** — Native Win32 + Direct2D/DirectWrite UI:
  - Classic minimalist channel tree + chat log + bottom real-time dBFS / VAD / transport / silent-mic diagnostic bar.
  - **Zero-VRAM System Tray Residency**: Minimizing/closing to tray destroys the main `HWND`, unbinds `ID2D1Bitmap1`, drops the `IDXGISwapChain1`, and flushes `ID3D11DeviceContext`.
  - **Global Raw Input PTT**: `RegisterRawInputDevices` (`RIDEV_INPUTSINK`) bound to the persistent `HWND_MESSAGE` tray host window (works even when the main window is destroyed).

## Build & Verify

```bash
# Run unit & integration tests on Linux/Windows host
cargo test --workspace

# Verify optional DeepFilterNet3 feature compilation
cargo check -p mumble-dsp --features deep-filter

# Cross-compile Windows x86_64 binary from Linux (requires mingw-w64)
cargo build --target x86_64-pc-windows-gnu --bin mumble-lite

# Native Windows MSVC release build (optionally with libopus Deep PLC / DRED or DeepFilterNet3)
cargo build --release --bin mumble-lite
# Optional features:
# cargo build --release --bin mumble-lite --no-default-features --features codec-libopus
# cargo build --release --bin mumble-lite --features deep-filter
```
