use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender, TrySendError};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::Instant;

use crate::ort_dyn::{OrtExecBackend, OrtIoBinding, OrtRuntime, OrtSession};

pub const TSE_SAMPLE_RATE: u32 = 16_000;
pub const TSE_ENROLL_SAMPLES: usize = 48_000;
pub const TSE_FRAME_10MS: usize = 160;
pub const TSE_HOP: usize = 128;
pub const TSE_NFFT: usize = 512;
pub const TSE_PAD: usize = 256;
pub const TSE_GAIN: f32 = -0.5;
pub const TSE_DEFAULT_CHUNK_FRAMES: u8 = 5;

const ENROLL_MAX_SEARCH_SAMPLES: usize = 30 * TSE_SAMPLE_RATE as usize;
const ENROLL_FRAME_WIN: usize = TSE_ENROLL_SAMPLES / TSE_FRAME_10MS; // 300 frames = 3.0 s
const STATE_ELEMS: usize = 6 * 32 * 256;
const WORKER_QUEUE_CAP: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VoiceprintMode {
    #[default]
    Off,
    Gate,
    CausalTse,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TseDevicePreference {
    #[default]
    Auto,
    CpuInt8,
    DirectMlFp16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum TseBackendStatus {
    #[default]
    Off = 0,
    MissingAssets = 1,
    MissingReference = 2,
    Loading = 3,
    ActiveCpu = 4,
    ActiveDirectMl = 5,
    Failed = 6,
}

impl TseBackendStatus {
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::MissingAssets,
            2 => Self::MissingReference,
            3 => Self::Loading,
            4 => Self::ActiveCpu,
            5 => Self::ActiveDirectMl,
            6 => Self::Failed,
            _ => Self::Off,
        }
    }

    #[inline]
    pub fn is_active(self) -> bool {
        matches!(self, Self::ActiveCpu | Self::ActiveDirectMl)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct TsePipelineConfig {
    pub runtime_lib_path: PathBuf,
    pub model_dir: PathBuf,
    pub device: TseDevicePreference,
    pub chunk_frames: u8,
    pub ref_pcm_16k: Arc<Vec<f32>>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TseMetricsSnapshot {
    pub status: TseBackendStatus,
    pub rtf_x1000: u32,
    pub latency_ms: u16,
    pub overruns: u64,
}

#[inline]
fn sanitize_sample(x: f32) -> f32 {
    if x.is_finite() { x } else { 0.0 }
}

/// Produces an exact 3.0 s (`48_000`-sample) 16 kHz enrollment clip matching VoxLock's
/// `loud_sample` / `fit_sample`: selects the loudest contiguous 3 s window if longer,
/// or tiles cyclically if shorter.
pub fn prepare_enroll_clip_16k(raw_pcm: &[f32]) -> Vec<f32> {
    if raw_pcm.is_empty() {
        return vec![0.0; TSE_ENROLL_SAMPLES];
    }
    if raw_pcm.len() == TSE_ENROLL_SAMPLES {
        return raw_pcm.iter().copied().map(sanitize_sample).collect();
    }
    if raw_pcm.len() < TSE_ENROLL_SAMPLES {
        let mut out = Vec::with_capacity(TSE_ENROLL_SAMPLES);
        for i in 0..TSE_ENROLL_SAMPLES {
            out.push(sanitize_sample(raw_pcm[i % raw_pcm.len()]));
        }
        return out;
    }

    let search_len = raw_pcm.len().min(ENROLL_MAX_SEARCH_SAMPLES);
    let n_frames = search_len / TSE_FRAME_10MS;
    if n_frames <= ENROLL_FRAME_WIN {
        return raw_pcm[..TSE_ENROLL_SAMPLES]
            .iter()
            .copied()
            .map(sanitize_sample)
            .collect();
    }

    let mut frame_energy = Vec::with_capacity(n_frames);
    for f in 0..n_frames {
        let base = f * TSE_FRAME_10MS;
        let mut e = 0.0f64;
        for &raw in &raw_pcm[base..base + TSE_FRAME_10MS] {
            let s = sanitize_sample(raw) as f64;
            e += s * s;
        }
        frame_energy.push(e / TSE_FRAME_10MS as f64);
    }

    let mut cur_sum: f64 = frame_energy[..ENROLL_FRAME_WIN].iter().sum();
    let mut best_sum = cur_sum;
    let mut best_start = 0usize;
    for i in ENROLL_FRAME_WIN..n_frames {
        cur_sum += frame_energy[i] - frame_energy[i - ENROLL_FRAME_WIN];
        if cur_sum > best_sum {
            best_sum = cur_sum;
            best_start = i - ENROLL_FRAME_WIN + 1;
        }
    }

    let start = best_start * TSE_FRAME_10MS;
    raw_pcm[start..start + TSE_ENROLL_SAMPLES]
        .iter()
        .copied()
        .map(sanitize_sample)
        .collect()
}

/// Resolves the VoxLock v2 `(enroll_onnx, chunk_onnx, use_directml)` tuple for a directory
/// and device preference.
pub fn resolve_voxlock_model_pair(
    model_dir: &Path,
    device: TseDevicePreference,
    directml_available: bool,
) -> Result<(PathBuf, PathBuf, bool), String> {
    let enroll_int8 = model_dir.join("enroll.onnx");
    let chunk_int8 = model_dir.join("chunk_int8.onnx");
    let enroll_fp16 = model_dir.join("enroll_fp16.onnx");
    let chunk_fp16 = model_dir.join("chunk_fp16.onnx");

    let has_int8 = enroll_int8.is_file() && chunk_int8.is_file();
    let has_fp16 = enroll_fp16.is_file() && chunk_fp16.is_file();

    match device {
        TseDevicePreference::DirectMlFp16 => {
            if has_fp16 {
                Ok((enroll_fp16, chunk_fp16, directml_available))
            } else {
                Err(format!(
                    "missing FP16 VoxLock models (enroll_fp16.onnx, chunk_fp16.onnx) in '{}'",
                    model_dir.display()
                ))
            }
        }
        TseDevicePreference::CpuInt8 => {
            if has_int8 {
                Ok((enroll_int8, chunk_int8, false))
            } else {
                Err(format!(
                    "missing INT8 VoxLock models (enroll.onnx, chunk_int8.onnx) in '{}'",
                    model_dir.display()
                ))
            }
        }
        TseDevicePreference::Auto => {
            if directml_available && has_fp16 {
                Ok((enroll_fp16, chunk_fp16, true))
            } else if has_int8 {
                Ok((enroll_int8, chunk_int8, false))
            } else if has_fp16 {
                Ok((enroll_fp16, chunk_fp16, directml_available))
            } else {
                Err(format!(
                    "missing VoxLock models in '{}' (need enroll.onnx+chunk_int8.onnx or enroll_fp16.onnx+chunk_fp16.onnx)",
                    model_dir.display()
                ))
            }
        }
    }
}

fn build_hann_sq_window() -> [f32; TSE_NFFT] {
    let mut win = [0.0f32; TSE_NFFT];
    for (i, w) in win.iter_mut().enumerate() {
        let h = 0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / TSE_NFFT as f64).cos();
        let hf = h as f32;
        *w = hf * hf;
    }
    win
}

pub struct VoxLockStream {
    // CRITICAL DROP ORDER: `io_binding` must be declared before `chunk_session` and every
    // pinned input/output buffer so `ReleaseIoBinding` runs before backing memory is freed.
    io_binding: Option<OrtIoBinding>,
    chunk_session: OrtSession,
    backend: OrtExecBackend,
    chunk_frames: usize,
    enroll_n: Box<[f32]>,
    enroll_n_shape: Vec<i64>,
    k_tensor: Box<[f32]>,
    k_shape: Vec<i64>,
    v_tensor: Box<[f32]>,
    v_shape: Vec<i64>,
    frames_out_buf: Box<[f32]>,
    h_out_buf: Box<[f32]>,
    c_out_buf: Box<[f32]>,
    h_state: Vec<f32>,
    c_state: Vec<f32>,
    win2: [f32; TSE_NFFT],
    in_buf: Vec<f32>,
    ola: Vec<f32>,
    env: Vec<f32>,
    started: bool,
    dropped: usize,
    n_in: usize,
    n_out: usize,
    chunks_executed: u64,
}

impl VoxLockStream {
    pub fn new(cfg: &TsePipelineConfig) -> Result<Self, String> {
        let rt = OrtRuntime::load(&cfg.runtime_lib_path)?;
        let directml_avail = rt.supports_directml();
        let (enroll_path, chunk_path, use_directml) =
            resolve_voxlock_model_pair(&cfg.model_dir, cfg.device, directml_avail)?;

        let intra_threads = thread::available_parallelism()
            .map_or(2, |n| (n.get() / 2).clamp(2, 4));
        let chunk_frames = cfg.chunk_frames.clamp(3, 8) as usize;
        let seg_len = (chunk_frames - 1) * TSE_HOP + TSE_NFFT;

        // Run one-shot enrollment on CPU first to avoid compiling an extra DirectML shader graph
        // on GPU for a single 3 s pass; fall back to DirectML only if CPU fails.
        struct EnrollTensors {
            enroll_n_shape: Vec<i64>,
            enroll_n: Box<[f32]>,
            k_shape: Vec<i64>,
            k_tensor: Box<[f32]>,
            v_shape: Vec<i64>,
            v_tensor: Box<[f32]>,
        }
        let run_enroll = |prefer_dml: bool| -> Result<EnrollTensors, String> {
            let (mut enroll_sess, _) = rt.create_session(&enroll_path, prefer_dml, intra_threads)?;
            let clip = prepare_enroll_clip_16k(&cfg.ref_pcm_16k);
            let mut outputs = enroll_sess.run_f32(
                &[("enroll", &[1, TSE_ENROLL_SAMPLES as i64], &clip)],
                &["enroll_n", "k", "v"],
            )?;
            if outputs.len() != 3 {
                return Err(format!(
                    "expected 3 outputs from enroll model, got {}",
                    outputs.len()
                ));
            }
            let (v_shape, v_tensor) = outputs.pop().unwrap();
            let (k_shape, k_tensor) = outputs.pop().unwrap();
            let (enroll_n_shape, enroll_n) = outputs.pop().unwrap();
            Ok(EnrollTensors {
                enroll_n_shape,
                enroll_n: enroll_n.into_boxed_slice(),
                k_shape,
                k_tensor: k_tensor.into_boxed_slice(),
                v_shape,
                v_tensor: v_tensor.into_boxed_slice(),
            })
        };
        let EnrollTensors {
            enroll_n_shape,
            enroll_n,
            k_shape,
            k_tensor,
            v_shape,
            v_tensor,
        } = match run_enroll(false) {
            Ok(res) => res,
            Err(cpu_err) => {
                if use_directml {
                    run_enroll(true)?
                } else {
                    return Err(cpu_err);
                }
            }
        };

        let dim_overrides = [(c"S", seg_len as i64), (c"K", chunk_frames as i64)];
        let (chunk_session, backend) = rt.create_session_with_dim_overrides(
            &chunk_path,
            use_directml,
            intra_threads,
            &dim_overrides,
        )?;

        let mut frames_out_buf = vec![0.0f32; chunk_frames * TSE_NFFT].into_boxed_slice();
        let mut h_out_buf = vec![0.0f32; STATE_ELEMS].into_boxed_slice();
        let mut c_out_buf = vec![0.0f32; STATE_ELEMS].into_boxed_slice();
        let frames_shape = [1i64, chunk_frames as i64, TSE_NFFT as i64];
        let state_shape = [6i64, 32, 256];

        let io_binding = (|| -> Result<OrtIoBinding, String> {
            let mut binding = chunk_session.create_io_binding()?;
            // SAFETY: `enroll_n`, `k_tensor`, `v_tensor`, `frames_out_buf`, `h_out_buf`, and
            // `c_out_buf` are heap-allocated `Box<[f32]>` values stored after `io_binding` in
            // `VoxLockStream` and never reallocated, so their addresses stay valid until after
            // `io_binding` is dropped.
            unsafe {
                binding.bind_static_input_f32(c"enroll_n", &enroll_n_shape, &enroll_n)?;
                binding.bind_static_input_f32(c"k", &k_shape, &k_tensor)?;
                binding.bind_static_input_f32(c"v", &v_shape, &v_tensor)?;
                binding.bind_output_f32(c"frames", &frames_shape, &mut frames_out_buf)?;
                binding.bind_output_f32(c"h_out", &state_shape, &mut h_out_buf)?;
                binding.bind_output_f32(c"c_out", &state_shape, &mut c_out_buf)?;
            }
            Ok(binding)
        })()
        .ok();

        Ok(Self {
            io_binding,
            chunk_session,
            backend,
            chunk_frames,
            enroll_n,
            enroll_n_shape,
            k_tensor,
            k_shape,
            v_tensor,
            v_shape,
            frames_out_buf,
            h_out_buf,
            c_out_buf,
            h_state: vec![0.0; STATE_ELEMS],
            c_state: vec![0.0; STATE_ELEMS],
            win2: build_hann_sq_window(),
            in_buf: Vec::with_capacity(TSE_NFFT * 4),
            ola: vec![0.0; TSE_NFFT],
            env: vec![0.0; TSE_NFFT],
            started: false,
            dropped: 0,
            n_in: 0,
            n_out: 0,
            chunks_executed: 0,
        })
    }

    #[cfg(test)]
    pub(crate) fn disable_io_binding_for_test(&mut self) {
        self.io_binding = None;
    }

    #[inline]
    pub fn chunks_executed(&self) -> u64 {
        self.chunks_executed
    }

    pub fn reset_stream(&mut self) {
        self.h_state.fill(0.0);
        self.c_state.fill(0.0);
        self.in_buf.clear();
        self.ola.clear();
        self.ola.resize(TSE_NFFT, 0.0);
        self.env.clear();
        self.env.resize(TSE_NFFT, 0.0);
        self.started = false;
        self.dropped = 0;
        self.n_in = 0;
        self.n_out = 0;
    }

    fn run_frames(
        &mut self,
        max_frames_per_run: usize,
        exact_batch: bool,
        out: &mut Vec<f32>,
    ) -> Result<usize, String> {
        let mut produced_total = 0usize;
        let state_shape = [6i64, 32, 256];

        while self.started && self.in_buf.len() >= TSE_NFFT {
            let avail_frames = 1 + (self.in_buf.len() - TSE_NFFT) / TSE_HOP;
            if exact_batch && avail_frames < max_frames_per_run {
                break;
            }
            let k = max_frames_per_run.min(avail_frames);
            let seg_len = (k - 1) * TSE_HOP + TSE_NFFT;
            let wav_shape = [1i64, seg_len as i64];

            let mut used_binding = false;
            if k == self.chunk_frames
                && let Some(binding) = self.io_binding.as_mut()
            {
                if self
                    .chunk_session
                    .run_with_binding(
                        binding,
                        &[
                            (c"wav", &wav_shape, &self.in_buf[..seg_len]),
                            (c"h", &state_shape, &self.h_state),
                            (c"c", &state_shape, &self.c_state),
                        ],
                    )
                    .is_ok()
                {
                    self.h_state.copy_from_slice(&self.h_out_buf);
                    self.c_state.copy_from_slice(&self.c_out_buf);
                    used_binding = true;
                } else {
                    self.io_binding = None;
                }
            }
            let dynamic_frames = if used_binding {
                None
            } else {
                let mut outputs = self.chunk_session.run_f32(
                    &[
                        ("wav", &wav_shape, &self.in_buf[..seg_len]),
                        ("enroll_n", &self.enroll_n_shape, &self.enroll_n),
                        ("k", &self.k_shape, &self.k_tensor),
                        ("v", &self.v_shape, &self.v_tensor),
                        ("h", &state_shape, &self.h_state),
                        ("c", &state_shape, &self.c_state),
                    ],
                    &["frames", "h_out", "c_out"],
                )?;
                if outputs.len() != 3 {
                    return Err(format!(
                        "expected 3 outputs from chunk model, got {}",
                        outputs.len()
                    ));
                }
                let (_, c_out) = outputs.pop().unwrap();
                let (_, h_out) = outputs.pop().unwrap();
                let (_, frames) = outputs.pop().unwrap();
                if h_out.len() != STATE_ELEMS || c_out.len() != STATE_ELEMS {
                    return Err(format!(
                        "unexpected VoxLock state size: h={} c={} (expected {STATE_ELEMS})",
                        h_out.len(),
                        c_out.len()
                    ));
                }
                if frames.len() < k * TSE_NFFT {
                    return Err(format!(
                        "unexpected VoxLock frames size: {} < {}",
                        frames.len(),
                        k * TSE_NFFT
                    ));
                }
                self.h_state.copy_from_slice(&h_out);
                self.c_state.copy_from_slice(&c_out);
                Some(frames)
            };
            self.chunks_executed = self.chunks_executed.saturating_add(1);
            let frames: &[f32] = dynamic_frames.as_deref().unwrap_or(&self.frames_out_buf);

            let done = k * TSE_HOP;
            self.ola.resize(self.ola.len() + done, 0.0);
            self.env.resize(self.env.len() + done, 0.0);
            for j in 0..k {
                let dst_start = j * TSE_HOP;
                let src_start = j * TSE_NFFT;
                for m in 0..TSE_NFFT {
                    self.ola[dst_start + m] += frames[src_start + m];
                    self.env[dst_start + m] += self.win2[m];
                }
            }

            let cut = self.dropped.min(done);
            self.dropped -= cut;
            for i in cut..done {
                let denom = if self.env[i] > 1e-11 {
                    self.env[i]
                } else {
                    1.0
                };
                let s = (self.ola[i] / denom) * TSE_GAIN;
                out.push(sanitize_sample(s).clamp(-2.0, 2.0));
                produced_total += 1;
            }
            self.ola.drain(..done);
            self.env.drain(..done);
            self.in_buf.drain(..done);
        }

        self.n_out += produced_total;
        Ok(produced_total)
    }

    pub fn process_samples(&mut self, input_16k: &[f32], out: &mut Vec<f32>) -> Result<usize, String> {
        if input_16k.is_empty() {
            return Ok(0);
        }
        self.n_in += input_16k.len();
        if !self.started {
            self.in_buf
                .extend(input_16k.iter().copied().map(sanitize_sample));
            if self.in_buf.len() <= TSE_PAD {
                return Ok(0);
            }
            let head = std::mem::take(&mut self.in_buf);
            let mut padded = Vec::with_capacity(TSE_PAD + head.len());
            for i in (1..=TSE_PAD).rev() {
                padded.push(head[i]);
            }
            padded.extend_from_slice(&head);
            self.in_buf = padded;
            self.started = true;
            self.dropped = TSE_PAD;
        } else {
            self.in_buf
                .extend(input_16k.iter().copied().map(sanitize_sample));
        }

        self.run_frames(self.chunk_frames, true, out)
    }

    /// Flushes remaining buffered audio with reflect end-padding and resets stream state,
    /// matching `voxlock.core.Stream.flush` while keeping fixed chunk shapes for `OrtIoBinding`.
    pub fn flush(&mut self, out: &mut Vec<f32>) -> Result<usize, String> {
        if !self.started {
            self.reset_stream();
            return Ok(0);
        }
        let target_rem = self.n_in.saturating_sub(self.n_out);
        let start_out_len = out.len();

        let len = self.in_buf.len();
        if len > TSE_PAD {
            let mut tail = Vec::with_capacity(TSE_PAD);
            for idx in (len - TSE_PAD - 1..len - 1).rev() {
                tail.push(self.in_buf[idx]);
            }
            self.in_buf.extend_from_slice(&tail);
        } else if len > 1 {
            let mut tail = Vec::with_capacity(len - 1);
            for idx in (0..len - 1).rev() {
                tail.push(self.in_buf[idx]);
            }
            self.in_buf.extend_from_slice(&tail);
        }
        if self.in_buf.len() >= TSE_NFFT {
            let nfr = 1 + (self.in_buf.len() - TSE_NFFT) / TSE_HOP;
            let padded_nfr = nfr.div_ceil(self.chunk_frames) * self.chunk_frames;
            let needed = (padded_nfr - 1) * TSE_HOP + TSE_NFFT;
            if self.in_buf.len() < needed {
                self.in_buf.resize(needed, 0.0);
            }
            let _ = self.run_frames(self.chunk_frames, true, out)?;
        }

        let rem_ola = self.ola.len().min(self.env.len());
        let cut = self.dropped.min(rem_ola);
        for i in cut..rem_ola {
            let denom = if self.env[i] > 1e-11 {
                self.env[i]
            } else {
                1.0
            };
            let s = (self.ola[i] / denom) * TSE_GAIN;
            out.push(sanitize_sample(s).clamp(-2.0, 2.0));
        }
        let max_len = start_out_len + target_rem;
        if out.len() > max_len {
            out.truncate(max_len);
        }
        let emitted = out.len() - start_out_len;
        self.reset_stream();
        Ok(emitted)
    }

    #[inline]
    pub fn backend(&self) -> OrtExecBackend {
        self.backend
    }

    #[inline]
    pub fn algorithmic_latency_ms(&self) -> u16 {
        16 + (self.chunk_frames as u16) * 8
    }
}

struct AtomicTseMetrics {
    status: AtomicU8,
    rtf_x1000: AtomicU32,
    latency_ms: AtomicU32,
    overruns: AtomicU64,
    chunks_executed: AtomicU64,
}

impl AtomicTseMetrics {
    fn new(status: TseBackendStatus) -> Self {
        Self {
            status: AtomicU8::new(status as u8),
            rtf_x1000: AtomicU32::new(0),
            latency_ms: AtomicU32::new(0),
            overruns: AtomicU64::new(0),
            chunks_executed: AtomicU64::new(0),
        }
    }

    fn record_rtf(&self, elapsed_us: u64, produced_samples: usize) {
        if produced_samples == 0 {
            return;
        }
        let audio_us = (produced_samples as u64 * 1_000_000) / TSE_SAMPLE_RATE as u64;
        if audio_us == 0 {
            return;
        }
        let inst = ((elapsed_us.saturating_mul(1000)) / audio_us).min(99_999) as u32;
        let prev = self.rtf_x1000.load(Ordering::Relaxed);
        let next = if prev == 0 {
            inst
        } else {
            (prev * 3 + inst) / 4
        };
        self.rtf_x1000.store(next, Ordering::Relaxed);
    }

    fn snapshot(&self) -> TseMetricsSnapshot {
        TseMetricsSnapshot {
            status: TseBackendStatus::from_u8(self.status.load(Ordering::Acquire)),
            rtf_x1000: self.rtf_x1000.load(Ordering::Relaxed),
            latency_ms: self.latency_ms.load(Ordering::Relaxed).min(u16::MAX as u32) as u16,
            overruns: self.overruns.load(Ordering::Relaxed),
        }
    }
}

// Keep the 10 ms frame inline to avoid heap allocations on the real-time TX audio thread.
#[allow(clippy::large_enum_variant)]
enum TseWorkerCmd {
    Frame([f32; TSE_FRAME_10MS]),
    WakeBatch(Vec<[f32; TSE_FRAME_10MS]>),
    Reset,
    Shutdown,
}

pub struct AsyncTseProcessor {
    in_tx: Option<SyncSender<TseWorkerCmd>>,
    out_rx: Option<Receiver<Vec<f32>>>,
    out_fifo: VecDeque<f32>,
    max_fifo_cap: usize,
    primed: bool,
    last_sample: f32,
    metrics: Arc<AtomicTseMetrics>,
    worker: Option<JoinHandle<()>>,
    #[cfg(test)]
    sync_stream: Option<VoxLockStream>,
}

impl AsyncTseProcessor {
    pub fn new(cfg: TsePipelineConfig) -> Self {
        let chunk_frames = cfg.chunk_frames.clamp(3, 8) as usize;
        let max_fifo_cap = chunk_frames * TSE_HOP + 640;
        let (in_tx, in_rx) = mpsc::sync_channel::<TseWorkerCmd>(WORKER_QUEUE_CAP);
        let (out_tx, out_rx) = mpsc::sync_channel::<Vec<f32>>(WORKER_QUEUE_CAP);
        let metrics = Arc::new(AtomicTseMetrics::new(TseBackendStatus::Loading));
        let worker_metrics = Arc::clone(&metrics);

        let worker = thread::Builder::new()
            .name("rustle-tse-worker".to_owned())
            .spawn(move || run_tse_worker(cfg, in_rx, out_tx, worker_metrics))
            .ok();
        if worker.is_none() {
            metrics
                .status
                .store(TseBackendStatus::Failed as u8, Ordering::Release);
        }

        Self {
            in_tx: Some(in_tx),
            out_rx: Some(out_rx),
            out_fifo: VecDeque::with_capacity(max_fifo_cap + TSE_FRAME_10MS),
            max_fifo_cap,
            primed: false,
            last_sample: 0.0,
            metrics,
            worker,
            #[cfg(test)]
            sync_stream: None,
        }
    }

    #[cfg(test)]
    pub fn new_sync(cfg: &TsePipelineConfig) -> Result<Self, String> {
        let stream = VoxLockStream::new(cfg)?;
        let chunk_frames = cfg.chunk_frames.clamp(3, 8) as usize;
        let max_fifo_cap = chunk_frames * TSE_HOP + 640;
        let status = match stream.backend() {
            OrtExecBackend::DirectMl => TseBackendStatus::ActiveDirectMl,
            OrtExecBackend::Cpu => TseBackendStatus::ActiveCpu,
        };
        let metrics = Arc::new(AtomicTseMetrics::new(status));
        metrics
            .latency_ms
            .store(u32::from(stream.algorithmic_latency_ms()), Ordering::Relaxed);
        Ok(Self {
            in_tx: None,
            out_rx: None,
            out_fifo: VecDeque::with_capacity(max_fifo_cap + TSE_FRAME_10MS),
            max_fifo_cap,
            primed: false,
            last_sample: 0.0,
            metrics,
            worker: None,
            sync_stream: Some(stream),
        })
    }

    fn drain_output_fifo(&mut self) -> Option<[f32; TSE_FRAME_10MS]> {
        if self.out_fifo.len() > self.max_fifo_cap {
            let excess = self.out_fifo.len() - self.max_fifo_cap;
            self.out_fifo.drain(..excess);
            self.metrics.overruns.fetch_add(1, Ordering::Relaxed);
        }

        if !self.primed {
            if self.out_fifo.len() >= TSE_FRAME_10MS {
                self.primed = true;
            } else {
                return Some([0.0; TSE_FRAME_10MS]);
            }
        }

        let mut out = [0.0f32; TSE_FRAME_10MS];
        if self.out_fifo.len() >= TSE_FRAME_10MS {
            for s in &mut out {
                *s = self.out_fifo.pop_front().unwrap_or(0.0);
            }
            self.last_sample = out[TSE_FRAME_10MS - 1];
        } else {
            // Smooth fade on transient underrun to avoid clicks.
            self.metrics.overruns.fetch_add(1, Ordering::Relaxed);
            let start = self.last_sample;
            let inv = 1.0 / TSE_FRAME_10MS as f32;
            for (i, s) in out.iter_mut().enumerate() {
                *s = start * (1.0 - (i + 1) as f32 * inv);
            }
            self.last_sample = 0.0;
        }
        Some(out)
    }

    pub fn wake_and_step_10ms(
        &mut self,
        pre_frames: &[[f32; TSE_FRAME_10MS]],
        cur: &[f32; TSE_FRAME_10MS],
    ) -> Option<[f32; TSE_FRAME_10MS]> {
        let status = TseBackendStatus::from_u8(self.metrics.status.load(Ordering::Acquire));
        if !status.is_active() {
            return None;
        }

        #[cfg(test)]
        if let Some(stream) = self.sync_stream.as_mut() {
            let mut flat = Vec::with_capacity((pre_frames.len() + 1) * TSE_FRAME_10MS);
            for frame in pre_frames {
                flat.extend_from_slice(frame);
            }
            flat.extend_from_slice(cur);
            let mut produced = Vec::new();
            let t0 = Instant::now();
            match stream.process_samples(&flat, &mut produced) {
                Ok(n) => {
                    self.metrics
                        .chunks_executed
                        .store(stream.chunks_executed(), Ordering::Relaxed);
                    if n > 0 {
                        self.metrics
                            .record_rtf(t0.elapsed().as_micros() as u64, n);
                        self.out_fifo.extend(produced);
                    }
                }
                Err(_) => {
                    self.metrics
                        .status
                        .store(TseBackendStatus::Failed as u8, Ordering::Release);
                    return None;
                }
            }
            return self.drain_output_fifo();
        }

        let mut batch = Vec::with_capacity(pre_frames.len() + 1);
        batch.extend_from_slice(pre_frames);
        batch.push(*cur);
        if let Some(tx) = &self.in_tx {
            match tx.try_send(TseWorkerCmd::WakeBatch(batch)) {
                Ok(()) => {}
                Err(TrySendError::Full(_)) => {
                    self.metrics.overruns.fetch_add(1, Ordering::Relaxed);
                }
                Err(TrySendError::Disconnected(_)) => {
                    self.metrics
                        .status
                        .store(TseBackendStatus::Failed as u8, Ordering::Release);
                    return None;
                }
            }
        }
        if let Some(rx) = &self.out_rx {
            while let Ok(chunk) = rx.try_recv() {
                self.out_fifo.extend(chunk);
            }
        }
        self.drain_output_fifo()
    }

    pub fn step_10ms(&mut self, in_16k: &[f32; TSE_FRAME_10MS]) -> Option<[f32; TSE_FRAME_10MS]> {
        let status = TseBackendStatus::from_u8(self.metrics.status.load(Ordering::Acquire));
        if !status.is_active() {
            return None;
        }

        #[cfg(test)]
        if let Some(stream) = self.sync_stream.as_mut() {
            let mut produced = Vec::new();
            let t0 = Instant::now();
            match stream.process_samples(in_16k, &mut produced) {
                Ok(n) => {
                    self.metrics
                        .chunks_executed
                        .store(stream.chunks_executed(), Ordering::Relaxed);
                    if n > 0 {
                        self.metrics
                            .record_rtf(t0.elapsed().as_micros() as u64, n);
                        self.out_fifo.extend(produced);
                    }
                }
                Err(_) => {
                    self.metrics
                        .status
                        .store(TseBackendStatus::Failed as u8, Ordering::Release);
                    return None;
                }
            }
            return self.drain_output_fifo();
        }

        if let Some(tx) = &self.in_tx {
            match tx.try_send(TseWorkerCmd::Frame(*in_16k)) {
                Ok(()) => {}
                Err(TrySendError::Full(_)) => {
                    self.metrics.overruns.fetch_add(1, Ordering::Relaxed);
                }
                Err(TrySendError::Disconnected(_)) => {
                    self.metrics
                        .status
                        .store(TseBackendStatus::Failed as u8, Ordering::Release);
                    return None;
                }
            }
        }
        if let Some(rx) = &self.out_rx {
            while let Ok(chunk) = rx.try_recv() {
                self.out_fifo.extend(chunk);
            }
        }
        self.drain_output_fifo()
    }

    pub fn reset(&mut self) {
        self.out_fifo.clear();
        self.primed = false;
        self.last_sample = 0.0;
        #[cfg(test)]
        if let Some(stream) = self.sync_stream.as_mut() {
            stream.reset_stream();
        }
        if let Some(tx) = &self.in_tx {
            let _ = tx.try_send(TseWorkerCmd::Reset);
        }
        if let Some(rx) = &self.out_rx {
            while rx.try_recv().is_ok() {}
        }
    }

    #[inline]
    pub fn chunks_executed(&self) -> u64 {
        self.metrics.chunks_executed.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn metrics(&self) -> TseMetricsSnapshot {
        self.metrics.snapshot()
    }
}

impl Drop for AsyncTseProcessor {
    fn drop(&mut self) {
        if let Some(tx) = self.in_tx.take() {
            let _ = tx.try_send(TseWorkerCmd::Shutdown);
        }
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

fn run_tse_worker(
    cfg: TsePipelineConfig,
    in_rx: Receiver<TseWorkerCmd>,
    out_tx: SyncSender<Vec<f32>>,
    metrics: Arc<AtomicTseMetrics>,
) {
    let mut stream = match VoxLockStream::new(&cfg) {
        Ok(s) => s,
        Err(_) => {
            metrics
                .status
                .store(TseBackendStatus::Failed as u8, Ordering::Release);
            return;
        }
    };

    let active_status = match stream.backend() {
        OrtExecBackend::DirectMl => TseBackendStatus::ActiveDirectMl,
        OrtExecBackend::Cpu => TseBackendStatus::ActiveCpu,
    };
    metrics
        .latency_ms
        .store(u32::from(stream.algorithmic_latency_ms()), Ordering::Relaxed);
    metrics
        .status
        .store(active_status as u8, Ordering::Release);

    let out_cap = cfg.chunk_frames.clamp(3, 8) as usize * TSE_HOP + 160;
    let mut chunk_out = Vec::with_capacity(out_cap);
    let mut wake_flat_buf = Vec::with_capacity(12 * TSE_FRAME_10MS);
    while let Ok(cmd) = in_rx.recv() {
        match cmd {
            TseWorkerCmd::Frame(frame) => {
                chunk_out.clear();
                let t0 = Instant::now();
                match stream.process_samples(&frame, &mut chunk_out) {
                    Ok(n) => {
                        metrics
                            .chunks_executed
                            .store(stream.chunks_executed(), Ordering::Relaxed);
                        if n > 0 {
                            metrics.record_rtf(t0.elapsed().as_micros() as u64, n);
                            let payload = std::mem::replace(
                                &mut chunk_out,
                                Vec::with_capacity(out_cap),
                            );
                            if out_tx.try_send(payload).is_err() {
                                metrics.overruns.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                    }
                    Err(_) => {
                        metrics
                            .status
                            .store(TseBackendStatus::Failed as u8, Ordering::Release);
                        return;
                    }
                }
            }
            TseWorkerCmd::WakeBatch(frames) => {
                wake_flat_buf.clear();
                wake_flat_buf.reserve(frames.len() * TSE_FRAME_10MS);
                for f in &frames {
                    wake_flat_buf.extend_from_slice(f);
                }
                chunk_out.clear();
                let t0 = Instant::now();
                match stream.process_samples(&wake_flat_buf, &mut chunk_out) {
                    Ok(n) => {
                        metrics
                            .chunks_executed
                            .store(stream.chunks_executed(), Ordering::Relaxed);
                        if n > 0 {
                            metrics.record_rtf(t0.elapsed().as_micros() as u64, n);
                            let payload = std::mem::replace(
                                &mut chunk_out,
                                Vec::with_capacity(out_cap),
                            );
                            if out_tx.try_send(payload).is_err() {
                                metrics.overruns.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                    }
                    Err(_) => {
                        metrics
                            .status
                            .store(TseBackendStatus::Failed as u8, Ordering::Release);
                        return;
                    }
                }
            }
            TseWorkerCmd::Reset => {
                stream.reset_stream();
                chunk_out.clear();
            }
            TseWorkerCmd::Shutdown => break,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::process::Command;

    pub(crate) fn read_pcm_wav_16k_mono(path: &Path) -> Option<Vec<f32>> {
        let bytes = fs::read(path).ok()?;
        if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
            return None;
        }
        let mut pos = 12usize;
        let mut channels = 1u16;
        let mut bits_per_sample = 16u16;
        let mut data_slice: Option<&[u8]> = None;
        while pos + 8 <= bytes.len() {
            let id = &bytes[pos..pos + 4];
            let sz = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().ok()?) as usize;
            let body_start = pos + 8;
            let body_end = body_start.checked_add(sz)?.min(bytes.len());
            let body = &bytes[body_start..body_end];
            if id == b"fmt " && body.len() >= 16 {
                let fmt = u16::from_le_bytes([body[0], body[1]]);
                if fmt != 1 && fmt != 3 {
                    return None;
                }
                channels = u16::from_le_bytes([body[2], body[3]]).max(1);
                let sample_rate = u32::from_le_bytes([body[4], body[5], body[6], body[7]]);
                bits_per_sample = u16::from_le_bytes([body[14], body[15]]);
                if sample_rate != 16_000 {
                    return None;
                }
            } else if id == b"data" {
                data_slice = Some(body);
                break;
            }
            pos = body_start + sz + (sz & 1);
        }
        let data = data_slice?;
        let ch = channels as usize;
        match bits_per_sample {
            16 => {
                let frames = data.len() / (2 * ch);
                let mut out = Vec::with_capacity(frames);
                for f in 0..frames {
                    let mut sum = 0.0f32;
                    for c in 0..ch {
                        let o = (f * ch + c) * 2;
                        sum += i16::from_le_bytes([data[o], data[o + 1]]) as f32 / 32768.0;
                    }
                    out.push(sum / ch as f32);
                }
                Some(out)
            }
            _ => None,
        }
    }

    fn si_sdr_db(ref_sig: &[f32], est_sig: &[f32]) -> f32 {
        let n = ref_sig.len().min(est_sig.len());
        let r_mean: f32 = ref_sig[..n].iter().sum::<f32>() / n as f32;
        let e_mean: f32 = est_sig[..n].iter().sum::<f32>() / n as f32;
        let mut dot = 0.0f64;
        let mut r_pow = 0.0f64;
        for i in 0..n {
            let r = (ref_sig[i] - r_mean) as f64;
            let e = (est_sig[i] - e_mean) as f64;
            dot += e * r;
            r_pow += r * r;
        }
        let scale = dot / (r_pow + 1e-12);
        let mut s_pow = 0.0f64;
        let mut n_pow = 0.0f64;
        for i in 0..n {
            let r = (ref_sig[i] - r_mean) as f64;
            let e = (est_sig[i] - e_mean) as f64;
            let s = scale * r;
            let noise = e - s;
            s_pow += s * s;
            n_pow += noise * noise;
        }
        (10.0 * ((s_pow + 1e-12) / (n_pow + 1e-12)).log10()) as f32
    }

    fn pearson_corr(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        let mut ab = 0.0f64;
        let mut aa = 0.0f64;
        let mut bb = 0.0f64;
        for i in 0..n {
            let x = a[i] as f64;
            let y = b[i] as f64;
            ab += x * y;
            aa += x * x;
            bb += y * y;
        }
        (ab / ((aa * bb).sqrt() + 1e-12)) as f32
    }

    #[test]
    fn prepare_enroll_clip_selects_loudest_3s_window() {
        let mut raw = vec![0.01f32; 16_000 * 5];
        for s in &mut raw[16_000..16_000 * 4] {
            *s = 0.5;
        }
        let out = prepare_enroll_clip_16k(&raw);
        assert_eq!(out.len(), TSE_ENROLL_SAMPLES);
        let avg: f32 = out.iter().map(|v| v.abs()).sum::<f32>() / out.len() as f32;
        assert!(avg > 0.49, "expected loudest 3 s region, got avg={avg}");
    }

    #[test]
    fn prepare_enroll_clip_tiles_short_input() {
        let short: Vec<f32> = (0..1000).map(|i| (i as f32) / 1000.0).collect();
        let out = prepare_enroll_clip_16k(&short);
        assert_eq!(out.len(), TSE_ENROLL_SAMPLES);
        assert!((out[1000] - short[0]).abs() < 1e-6);
        assert!((out[2500] - short[500]).abs() < 1e-6);
        let empty = prepare_enroll_clip_16k(&[]);
        assert_eq!(empty.len(), TSE_ENROLL_SAMPLES);
        assert!(empty.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn resolve_voxlock_model_pair_respects_device_and_fallback() {
        let dir = std::env::temp_dir().join(format!("rustle_tse_resolve_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        assert!(resolve_voxlock_model_pair(&dir, TseDevicePreference::Auto, true).is_err());

        for name in ["enroll.onnx", "chunk_int8.onnx"] {
            fs::write(dir.join(name), b"x").unwrap();
        }
        let (e, c, dml) = resolve_voxlock_model_pair(&dir, TseDevicePreference::Auto, true).unwrap();
        assert_eq!(e.file_name().unwrap(), "enroll.onnx");
        assert_eq!(c.file_name().unwrap(), "chunk_int8.onnx");
        assert!(!dml);
        assert!(resolve_voxlock_model_pair(&dir, TseDevicePreference::DirectMlFp16, true).is_err());

        for name in ["enroll_fp16.onnx", "chunk_fp16.onnx"] {
            fs::write(dir.join(name), b"x").unwrap();
        }
        let (e, c, dml) = resolve_voxlock_model_pair(&dir, TseDevicePreference::Auto, true).unwrap();
        assert_eq!(e.file_name().unwrap(), "enroll_fp16.onnx");
        assert_eq!(c.file_name().unwrap(), "chunk_fp16.onnx");
        assert!(dml);

        let (e, c, dml) = resolve_voxlock_model_pair(&dir, TseDevicePreference::Auto, false).unwrap();
        assert_eq!(e.file_name().unwrap(), "enroll.onnx");
        assert_eq!(c.file_name().unwrap(), "chunk_int8.onnx");
        assert!(!dml);

        let (e, c, dml) =
            resolve_voxlock_model_pair(&dir, TseDevicePreference::CpuInt8, true).unwrap();
        assert_eq!(e.file_name().unwrap(), "enroll.onnx");
        assert_eq!(c.file_name().unwrap(), "chunk_int8.onnx");
        assert!(!dml);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn voxlock_stream_matches_python_reference_and_separates_mandarin_overlap() {
        let ort_lib = PathBuf::from(
            "/tmp/tse_spike/venv/lib/python3.12/site-packages/onnxruntime/capi/libonnxruntime.so.1.32.0",
        );
        let model_dir = PathBuf::from("/tmp/tse_spike/models/voxlock");
        let fj_enroll_p = Path::new("/tmp/tse_spike/audio/clean/fangjun-sr-2.wav");
        let fj_test_p = Path::new("/tmp/tse_spike/audio/clean/fangjun-test-sr-1.wav");
        let lj_test_p = Path::new("/tmp/tse_spike/audio/clean/leijun-test-sr-1.wav");
        let py = Path::new("/tmp/tse_spike/venv/bin/python");
        if !(ort_lib.is_file()
            && model_dir.join("chunk_int8.onnx").is_file()
            && fj_enroll_p.is_file()
            && fj_test_p.is_file()
            && lj_test_p.is_file()
            && py.is_file())
        {
            return;
        }

        let enroll_raw = read_pcm_wav_16k_mono(fj_enroll_p).expect("fangjun enroll wav");
        let target_raw = read_pcm_wav_16k_mono(fj_test_p).expect("fangjun test wav");
        let interf_raw = read_pcm_wav_16k_mono(lj_test_p).expect("leijun test wav");
        let n = target_raw.len().min(interf_raw.len()).min(16_000 * 4);
        let target = &target_raw[..n];
        let interf = &interf_raw[..n];
        let rms = |xs: &[f32]| -> f32 {
            (xs.iter().map(|v| v * v).sum::<f32>() / xs.len() as f32).sqrt()
        };
        let scale_i = rms(target) / rms(interf).max(1e-6);
        let mix: Vec<f32> = target
            .iter()
            .zip(interf.iter())
            .map(|(&t, &i)| (t + i * scale_i).clamp(-0.99, 0.99))
            .collect();

        let ref_pcm = Arc::new(prepare_enroll_clip_16k(&enroll_raw));
        let cfg = TsePipelineConfig {
            runtime_lib_path: ort_lib,
            model_dir: model_dir.clone(),
            device: TseDevicePreference::CpuInt8,
            chunk_frames: 5,
            ref_pcm_16k: Arc::clone(&ref_pcm),
        };
        let mut stream = VoxLockStream::new(&cfg).expect("VoxLockStream::new failed");
        assert_eq!(stream.backend(), OrtExecBackend::Cpu);
        assert_eq!(stream.algorithmic_latency_ms(), 16 + 5 * 8);

        let mut rust_out = Vec::with_capacity(n);
        for chunk in mix.chunks(TSE_FRAME_10MS) {
            stream
                .process_samples(chunk, &mut rust_out)
                .expect("process_samples failed");
        }
        stream.flush(&mut rust_out).expect("flush failed");
        rust_out.truncate(n);
        assert_eq!(rust_out.len(), n);

        let mix_sdr = si_sdr_db(target, &mix);
        let out_sdr = si_sdr_db(target, &rust_out);
        let gain = out_sdr - mix_sdr;
        eprintln!("VoxLock Rust Mandarin 0dB overlap: mix={mix_sdr:.2} dB, out={out_sdr:.2} dB, gain={gain:+.2} dB");
        assert!(gain >= 10.0, "expected >= +10 dB SI-SDR gain, got {gain:+.2} dB");

        // Compare numerically against official Python voxlock reference.
        let tmp_dir = std::env::temp_dir().join(format!("rustle_voxlock_parity_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp_dir);
        fs::create_dir_all(&tmp_dir).unwrap();
        let write_f32 = |name: &str, xs: &[f32]| {
            let mut b = Vec::with_capacity(xs.len() * 4);
            for &v in xs {
                b.extend_from_slice(&v.to_le_bytes());
            }
            fs::write(tmp_dir.join(name), b).unwrap();
        };
        write_f32("enroll.f32", &ref_pcm);
        write_f32("mix.f32", &mix);
        let py_script = r#"
import sys, numpy as np
sys.path.insert(0, "/tmp/tse_spike/models/voxlock/pkg")
from voxlock.core import VoxLock
d = sys.argv[1]
en = np.fromfile(f"{d}/enroll.f32", np.float32)
mx = np.fromfile(f"{d}/mix.f32", np.float32)
vl = VoxLock("/tmp/tse_spike/models/voxlock", precision="int8", threads=2)
st = vl.stream(en)
y = np.concatenate([st.push(mx, frames_per_run=5), st.flush()])[:len(mx)]
y.astype(np.float32).tofile(f"{d}/py_out.f32")
"#;
        let status = Command::new(py)
            .args(["-c", py_script, tmp_dir.to_str().unwrap()])
            .status()
            .expect("spawn python parity check");
        assert!(status.success(), "python parity script failed");
        let py_bytes = fs::read(tmp_dir.join("py_out.f32")).unwrap();
        let py_out: Vec<f32> = py_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        let corr = pearson_corr(&rust_out, &py_out);
        eprintln!("VoxLock Rust vs Python parity correlation: {corr:.6}");
        let _ = fs::remove_dir_all(&tmp_dir);
        assert!(corr >= 0.999, "expected corr >= 0.999 vs Python VoxLock, got {corr:.6}");
    }

    #[test]
    fn voxlock_io_binding_matches_run_f32_and_flush_emits_exact_len() {
        let ort_lib = PathBuf::from(
            "/tmp/tse_spike/venv/lib/python3.12/site-packages/onnxruntime/capi/libonnxruntime.so.1.32.0",
        );
        let model_dir = PathBuf::from("/tmp/tse_spike/models/voxlock");
        let fj_enroll_p = Path::new("/tmp/tse_spike/audio/clean/fangjun-sr-2.wav");
        let fj_test_p = Path::new("/tmp/tse_spike/audio/clean/fangjun-test-sr-1.wav");
        if !(ort_lib.is_file()
            && model_dir.join("chunk_int8.onnx").is_file()
            && model_dir.join("enroll_fp16.onnx").is_file()
            && fj_enroll_p.is_file()
            && fj_test_p.is_file())
        {
            return;
        }

        // Verify CPU enrollment works on enroll_fp16.onnx as well.
        let rt = OrtRuntime::load(&ort_lib).expect("load ORT");
        let (mut enroll_fp16_sess, enroll_backend) = rt
            .create_session(&model_dir.join("enroll_fp16.onnx"), false, 2)
            .expect("enroll_fp16.onnx must run on CPU EP");
        assert_eq!(enroll_backend, OrtExecBackend::Cpu);
        let enroll_raw = read_pcm_wav_16k_mono(fj_enroll_p).expect("fangjun enroll wav");
        let clip = prepare_enroll_clip_16k(&enroll_raw);
        let enroll_out = enroll_fp16_sess
            .run_f32(
                &[("enroll", &[1, TSE_ENROLL_SAMPLES as i64], &clip)],
                &["enroll_n", "k", "v"],
            )
            .expect("enroll_fp16 CPU run failed");
        assert_eq!(enroll_out.len(), 3);

        let target_raw = read_pcm_wav_16k_mono(fj_test_p).expect("fangjun test wav");
        let n = target_raw.len().min(16_000 + 370); // non-multiple of chunk size to exercise flush
        let sample = &target_raw[..n];
        let cfg = TsePipelineConfig {
            runtime_lib_path: ort_lib,
            model_dir,
            device: TseDevicePreference::CpuInt8,
            chunk_frames: 5,
            ref_pcm_16k: Arc::new(clip),
        };

        let mut bound = VoxLockStream::new(&cfg).expect("bound VoxLockStream::new");
        assert!(bound.io_binding.is_some(), "expected OrtIoBinding to initialize");
        assert_eq!(bound.chunks_executed(), 0);

        let mut unbound = VoxLockStream::new(&cfg).expect("unbound VoxLockStream::new");
        unbound.disable_io_binding_for_test();

        let mut out_bound = Vec::with_capacity(n);
        let mut out_unbound = Vec::with_capacity(n);
        for chunk in sample.chunks(TSE_FRAME_10MS) {
            bound.process_samples(chunk, &mut out_bound).unwrap();
            unbound.process_samples(chunk, &mut out_unbound).unwrap();
        }
        assert!(bound.chunks_executed() > 0);
        let before_flush = bound.chunks_executed();
        bound.flush(&mut out_bound).unwrap();
        unbound.flush(&mut out_unbound).unwrap();
        assert!(bound.chunks_executed() >= before_flush);
        assert_eq!(out_bound.len(), n);
        assert_eq!(out_unbound.len(), n);

        let max_diff = out_bound
            .iter()
            .zip(out_unbound.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "IoBinding output diverged from run_f32: max_diff={max_diff}"
        );
    }
}
