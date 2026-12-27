# Causal Target Speaker Extraction Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add optional Causal TSE (`VoiceprintMode::CausalTse`) powered by VoxLock v2, dynamic ONNX Runtime (DirectML GPU + CPU INT8), Hybrid CAM++ anti-leak guard, and mainland China-resilient asset delivery with zero new Cargo dependencies.

**Architecture:** Dynamic ORT C-API loader (`ort_dyn.rs`) feeds a streaming VoxLock v2 engine (`tse.rs`) running on a dedicated non-blocking worker thread (`AsyncTseProcessor`). `TxPipeline` bypasses DeepFilterNet3 while TSE is active and optionally routes TSE-extracted 16 kHz audio into CAM++ (`VoiceprintEngine`) to eliminate lone-bystander leaks.

**Tech Stack:** Rust 2024, Win32 `LoadLibraryExW` / Unix `dlopen`, ONNX Runtime DirectML 1.24.4 C API, VoxLock v2 (`onnx/v2`), WinHTTP, Slint UI.

**Spec:** [2026-12-27-causal-tse-design.md](../specs/2026-12-27-causal-tse-design.md)

## Global Constraints
- Zero new crates in `Cargo.toml` / `Cargo.lock`.
- Single-exe `x86_64-pc-windows-gnu` cross-compilation stays intact.
- Never unload `onnxruntime.dll` / `libonnxruntime.so` once loaded.
- Never block the 10 ms TX audio thread on model loading, enrollment, or chunk inference.
- Follow TDD: write failing test, confirm RED, implement minimal code, confirm GREEN.
- Do not push to GitHub or upload to Google Drive yet; keep `/tmp/tse_spike` intact until verification completes.

---

- [ ] **Step 1: Dynamic ONNX Runtime C-API Wrapper (`crates/mumble-dsp/src/ort_dyn.rs`)**
  - Write failing tests (`load_missing_library_returns_error`, `linux_real_ort_load_and_run_voxlock_enroll_if_present`).
  - Implement `OrtExecBackend`, `OrtRuntime`, `OrtSession`, `probe_directml_runtime` with verified ORT 1.24.4 vtable indices and DirectML fallback to CPU.
  - Export `pub mod ort_dyn;` in `crates/mumble-dsp/src/lib.rs` and verify tests pass.

- [ ] **Step 2: VoxLock v2 Streaming Engine (`crates/mumble-dsp/src/tse.rs`)**
  - Write failing tests (`prepare_enroll_clip_*`, `resolve_voxlock_model_pair_respects_device_and_fallback`, `voxlock_stream_matches_python_reference_and_separates_mandarin_overlap`).
  - Implement `VoiceprintMode`, `TseDevicePreference`, `TseBackendStatus`, `TsePipelineConfig`, `TseMetricsSnapshot`, `prepare_enroll_clip_16k`, `resolve_voxlock_model_pair`, `VoxLockStream`, and `AsyncTseProcessor`.
  - Export `pub mod tse;` and re-export types in `crates/mumble-dsp/src/lib.rs`; verify tests pass.

- [ ] **Step 3: `TxPipeline`, `VoiceprintEngine` & `AtomicAudioDiagnostics` Integration**
  - Add TSE diagnostics fields and `set_tse_metrics`.
  - Extend `VoiceprintEngine` enrollment completion to also emit 3.0 s `ref_pcm_16k`.
  - Integrate `AsyncTseProcessor`, primed 16k->48k `StreamingResampler`, DF3 bypass, graceful fallback, and Hybrid CAM++ guard into `TxPipeline`.
  - Write TDD tests (upsampler priming, dual enrollment output, missing-assets fallback, real-audio Hybrid overlap + 0-leak lone-bystander test) and verify pass.

- [ ] **Step 4: `mumble-core` Config, Reference WAV Persistence & Engine Wiring**
  - Add `ConfigVoiceprintMode`, `ConfigTseDevice`, `AudioSettings` fields & migration helpers, `tse_*` path helpers, atomic 16-bit mono 16 kHz WAV save/load/clear helpers.
  - Add `CoreCommand::ReloadTseAssets`, extend `EngineCmd::VoiceprintEnrolled`, maintain `cached_vp_ref_pcm`.
  - Add TDD tests for migration, WAV roundtrip, and `ClearVoiceprint` cleanup.

- [ ] **Step 5: China-Resilient Downloader & Local Importer**
  - Upgrade `update_check.rs` WinHTTP downloader with `WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY`, explicit 301/302/307/308 HTTPS redirect loop, and cancellation.
  - Add `pick_tse_asset_file` and `open_directory_in_explorer` to `file_dialog.rs`.
  - Implement `crates/mumble-win/src/tse_assets.rs` with pinned SHA-256 manifest, mirror failover, atomic writes, inventory inspection, and local SHA-256 import.
  - Add unit tests for mirror ordering, tampered-file rejection, and verified local import.

- [ ] **Step 6: Settings UI & Live Telemetry**
  - Update `settings_modal.slint`, `app.slint`, `ui_modals.rs`, and `app_ui.rs` with mode selector across all transmit modes, CAM++ guard toggle, device/latency/mirror settings, download/cancel/import/open-folder actions, and live backend/RTF status.

- [ ] **Step 7: Full Verification Suite**
  - Run `cargo test --workspace`, `cargo clippy --workspace --all-targets -- -D warnings`, and `cargo build --release --locked --target x86_64-pc-windows-gnu -p mumble-win --bin rustle`.
  - Inspect `git status` and `git diff --stat`.
