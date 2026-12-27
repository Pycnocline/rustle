# Causal Target Speaker Extraction (VoxLock v2) Design Spec

**Date:** 2026-12-27
**Status:** Approved for implementation

## 1. Goal & Scope
Add an optional **Causal Target Speaker Extraction (Causal TSE)** voiceprint mode (`VoiceprintMode::Off | Gate | CausalTse`) alongside Rustle's existing CAM++ 192-dim voiceprint gate. The mode extracts the enrolled speaker's voice in real time under overlapping speech (Mandarin and English) while preserving single-exe `x86_64-pc-windows-gnu` cross-compilation, MIT license compatibility, optional Windows GPU acceleration via DirectML, and reliable asset delivery in mainland China.

## 2. Phase 0 Empirical Evidence
Evaluated on real Mandarin (`fangjun`, `leijun`, `zh_itn`, AliMeeting) and English (`obama`, `en_inp`, AMI) audio using a fixed 3.0 s enrolled reference clip:

- **Runtime selection**:
  - `tract-onnx 0.23.11`: eliminated — fails to analyze dynamic-quantized `voice-isolator` graphs (`Sym(C)` vs `Val(2)`), 2.75x–5x slower than ONNX Runtime on CPU, and lacks GPU acceleration.
  - **Dynamic ONNX Runtime C-API (`Microsoft.ML.OnnxRuntime.DirectML 1.24.4`, MIT)**: selected — zero new Cargo dependencies, supports both `CPUExecutionProvider` and Windows DX12 `DmlExecutionProvider` (NVIDIA/AMD/Intel) via Windows 10 1903+/11 built-in `DirectML.dll`, and works on Linux `libonnxruntime.so` for automated tests.
- **Model selection**:
  - `Scicom-intl/voice-isolator-cpu`: eliminated — Mandarin bystander-only attenuation 0.1–0.6 dB, swallowed English short bursts (-10 to -12.5 dB), forgot target after 15 s bystander.
  - `saynaai/doom-v1` (`edge`): eliminated — RTF 1.275 on 1 CPU thread and weak Mandarin overlap separation (-10.5 to +3.6 dB).
  - **`arbazsiddiqui/voxlock` (`onnx/v2`, rev `2413b292bc2c337bfc19a9802aaf3e011e68e9c4`, Apache-2.0)**: selected — 27.3M causal BSRNN + ECAPA-TDNN + TF-map cross-attention directly to the enrolled 3.0 s clip.
    - Solo target SI-SDR: +18.6 to +43.6 dB.
    - Short bursts (0.25–0.60 s): +0.3 to +0.7 dB (0% swallowing).
    - Overlap SI-SDR improvement (+6 / 0 / -6 dB SIR): +7.4 to +17.5 dB across Mandarin & English.
    - Return after 15 s bystander: +0.40 to +0.66 dB (never forgets target).
    - Bystander-only 8 s: 26–27 dB attenuation on some pairs, 0 dB on other close-mic Mandarin pairs -> motivates the Hybrid CAM++ Guard below.

## 3. Architecture
### 3.1 Dynamic ONNX Runtime Loader (`crates/mumble-dsp/src/ort_dyn.rs`)
- Zero extra Rust crates; uses `LoadLibraryExW(..., LOAD_WITH_ALTERED_SEARCH_PATH)` on Windows and `dlopen(..., RTLD_NOW | RTLD_LOCAL)` on Unix.
- Negotiates `OrtApi` version `[24, 20, 17]` with verified vtable indices from ORT 1.24.4 `onnxruntime_c_api.h` (ABI-compatible with ORT 1.17–1.32).
- Never unloads loaded ORT libraries mid-process (cached globally as `Arc<OrtRuntime>` by canonical path).
- DirectML EP (`OrtDmlApi::SessionOptionsAppendExecutionProvider_DML(opts, 0)`) uses `ORT_SEQUENTIAL` + `DisableMemPattern`; any failure automatically falls back to `CPUExecutionProvider`.

### 3.2 VoxLock v2 Streaming Engine (`crates/mumble-dsp/src/tse.rs`)
- Packs (downloaded on demand into `<config_dir>/tse/models/voxlock-v2/`):
  - CPU INT8 (74.0 MiB): `enroll.onnx` (`21,023,799` B) + `chunk_int8.onnx` (`56,560,589` B).
  - GPU DirectML FP16 (47.5 MiB): `enroll_fp16.onnx` (`10,893,975` B) + `chunk_fp16.onnx` (`38,947,947` B).
- Enrollment runs once on a 3.0 s (`48,000` sample @ 16 kHz) reference clip (loudest 3.0 s window if longer, cyclically tiled if shorter), producing `enroll_n [257, 376]`, `k [32, 2, 64, 298]`, `v [32, 2, 298, 64]`, then drops the enroll session to save ~21 MB RAM.
- Streaming OLA matches VoxLock v2 exactly: `SR=16000`, `HOP=128` (8 ms), `NFFT=512` (32 ms), `PAD=256` (16 ms), reflect prefix, squared Hann window, `GAIN=-0.5`, persistent recurrent state `h/c: [6, 32, 256]`.
- `AsyncTseProcessor` runs on a dedicated worker thread (`rustle-tse-worker`) with bounded channels, FIFO cap (`chunk_frames * 128 + 640`), overrun counting, and smooth fade on transient underruns.

### 3.3 Hybrid VoxLock + CAM++ Guard (`TxPipeline`)
- Single enrollment captures both the CAM++ 192-dim `SpeakerVoiceprint` and the 3.0 s 16 kHz reference clip persisted to `<config_dir>/voiceprint_ref.wav` (16-bit mono PCM, ~96 KB).
- When `CausalTse` is active and ready:
  - Decimates post-AEC3 48 kHz capture to 16 kHz, processes through `AsyncTseProcessor`, bypasses DeepFilterNet3 to avoid double-denoise distortion and free CPU, and upsamples 16 kHz -> 48 kHz via primed `StreamingResampler`.
  - In `VAD` mode with `tse_campp_guard == true` (default), feeds the TSE-extracted 16 kHz audio into `VoiceprintEngine` (CAM++) to block close-mic lone bystanders with 0% leak while separating overlapping speech.
  - In `PushToTalk` / `Continuous` mode or when `tse_campp_guard == false`, runs pure low-latency Causal TSE with no CAM++ wait.
- When runtime/models/reference WAV are missing or still loading, `TxPipeline` falls back cleanly to DeepFilterNet3 (+ CAM++ guard if enabled and profile exists) and reports exact `TseBackendStatus` to the UI.

## 4. Mainland China Connectivity & Local Import (`crates/mumble-win/src/tse_assets.rs`)
- WinHTTP upgrades to `WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY` (fallback `DEFAULT_PROXY`) with explicit up-to-6-hop HTTPS redirect handling (`301/302/307/308`, refusing HTTP downgrades) and cancellation support.
- Multi-mirror failover:
  - VoxLock models: `[custom mirror] -> hf-mirror.com -> huggingface.co`.
  - ORT DirectML `.nupkg`: `[custom mirror] -> api.nuget.org -> mirrors.huaweicloud.com`.
- Every downloaded or locally imported file is verified against pinned SHA-256 digests and installed atomically (`.tmp` -> rename).
- Supports local manual import of `.nupkg`, `.zip`, `.onnx`, or `.dll` matched by SHA-256 (even if renamed) plus opening the model directory.

## 5. Configuration & UI
- `AudioSettings` adds backward-compatible `voiceprint_mode: Option<ConfigVoiceprintMode>` (legacy `voiceprint_enabled = true` migrates to `Gate`), `tse_device: ConfigTseDevice`, `tse_campp_guard: bool`, `tse_chunk_frames: u8` (`3 | 5 | 8`), and `tse_custom_mirror_url: String`.
- Settings -> Microphone exposes mode selection across all transmit modes, CAM++ guard toggle and strictness slider, device/precision selector, chunk latency selector, custom mirror URL, download/cancel/import/open-folder actions, asset inventory status, and live backend/RTF/latency telemetry.
