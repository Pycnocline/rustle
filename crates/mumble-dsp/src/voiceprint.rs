use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;
use std::thread::{self, JoinHandle};

use crate::campplus::{CAMPPLUS_EMBED_DIM, CamPlusRunner};

/// Dimensionality of the L2-normalized neural CAM++ speaker embedding.
pub const VOICEPRINT_EMBED_DIM: usize = CAMPPLUS_EMBED_DIM;
/// Saved voiceprint profile schema version (`3` = 3D-Speaker CAM++ ZH/EN 192-dim int8).
pub const VOICEPRINT_PROFILE_VERSION: u8 = 3;
/// Number of clean voiced 10 ms frames needed to complete enrollment (`4.0 s` active voiced speech).
pub const VOICEPRINT_ENROLL_TARGET_FRAMES: u32 = 400;
/// Default cosine similarity threshold calibrated on real multi-speaker Chinese/English speech.
pub const DEFAULT_VOICEPRINT_THRESHOLD: f32 = 0.46;
/// Minimum user-configurable voiceprint similarity threshold.
pub const VOICEPRINT_MIN_THRESHOLD: f32 = 0.25;
/// Maximum user-configurable voiceprint similarity threshold.
pub const VOICEPRINT_MAX_THRESHOLD: f32 = 0.80;
/// Minimum accumulated active 10 ms speech frames before first onset verification (`400 ms`).
pub const VOICEPRINT_ONSET_MIN_FRAMES: usize = 40;
/// Progressive early-accept onset probe threshold in 10 ms frames (`240 ms`).
pub const VOICEPRINT_FAST_ONSET_MIN_FRAMES: usize = 24;
/// Minimum voiced 10 ms frames (`120 ms`) flushed for end-of-utterance verification on short phrases.
pub const VOICEPRINT_SHORT_FLUSH_MIN_FRAMES: usize = 12;
/// Pre-roll floor (10 ms frames) kept while voiceprint gating is active (`440 ms` < 480 ms jitter cap).
pub const VOICEPRINT_PREROLL_FLOOR_FRAMES: usize = 44;

const MIN_VALID_ENROLL_FRAMES: u32 = 100;
const QUIET_RESET_FRAMES: u32 = 45; // 450 ms
const QUIET_RESET_PENDING_MAX_FRAMES: u32 = 90; // 900 ms
const MAX_ENROLL_PCM_SAMPLES: usize = 96_000; // 6.0 s @ 16 kHz
const MAX_SPEECH_RING_SAMPLES: usize = 40_000; // 2.5 s @ 16 kHz
const FAST_ONSET_MIN_SAMPLES: usize = VOICEPRINT_FAST_ONSET_MIN_FRAMES * 160; // 240 ms
const SHORT_FLUSH_MIN_SAMPLES: usize = VOICEPRINT_SHORT_FLUSH_MIN_FRAMES * 160; // 120 ms
const ONSET_MAX_WINDOW_SAMPLES: usize = 25_600; // 1.60 s @ 16 kHz
const ONSET_RETRY_INTERVAL_FRAMES: u32 = 4; // 40 ms (< 0.80 s)
const ONSET_RETRY_INTERVAL_LONG_FRAMES: u32 = 6; // 60 ms (>= 0.80 s)
const PRE_VOICED_CAP_FRAMES: usize = 6; // 60 ms
const TAKEOVER_MIN_RING_SAMPLES: usize = 120 * 160; // 1.20 s
const TAKEOVER_SHORT_SAMPLES: usize = 80 * 160; // 0.80 s
const TAKEOVER_RETRY_STRIDE: u32 = 3;
const SHORT_END_NON_VOICED_FRAMES: u32 = 5; // 50 ms
const RECENT_OWNER_TTL_FRAMES: u32 = 1_500; // 15.0 s
const HOLD_INTERVAL_FRAMES: u32 = 30; // 300 ms
const HOLD_MIN_RING_SAMPLES: usize = 48 * 160; // 0.48 s
const HOLD_WINDOW_SAMPLES: usize = 28_800; // 1.80 s
const HOLD_SHORT_WINDOW_SAMPLES: usize = 12_800; // 0.80 s
const MIN_ENROLL_PCM_FALLBACK: usize = 16_000; // 1.0 s
const MULTIVIEW_MIN_PCM: usize = 48_000; // 3.0 s
const SHORT_TILE_MIN_SAMPLES: usize = 14_400; // 0.90 s @ 16 kHz
const SHORT_TILE_MAX_SAMPLES: usize = 22_400; // 1.40 s @ 16 kHz
const SHORT_TILE_XFADE_SAMPLES: usize = 160; // 10 ms @ 16 kHz

const AUTOCORR_WIN: usize = 320; // 20 ms @ 16 kHz
const AUTOCORR_MIN_LAG: usize = 40; // ~400 Hz
const AUTOCORR_MAX_LAG: usize = 228; // ~70 Hz

/// Computes the duration-aware live onset verification threshold while speech is ongoing.
/// Because live onset retries every 40–60 ms across ongoing speech, it stays near full `t`
/// (`0.95 * t` at `0.40 s` ramping to full `t` at `>= 0.90 s`, and tightening to `0.99 * t`
/// for early `0.24 s` probes) so sequential peeking cannot false-accept similar-timbre
/// impostors. Completed short phrases use `effective_ended_threshold`.
#[inline]
pub fn effective_onset_threshold(base_threshold: f32, active_samples: usize) -> f32 {
    let t = base_threshold.clamp(VOICEPRINT_MIN_THRESHOLD, VOICEPRINT_MAX_THRESHOLD);
    if t <= VOICEPRINT_MIN_THRESHOLD {
        return VOICEPRINT_MIN_THRESHOLD;
    }
    let dur_s = active_samples as f32 / 16_000.0;
    let scale = if dur_s < 0.40 {
        let early_frac = ((0.40 - dur_s) / (0.40 - 0.24)).clamp(0.0, 1.0);
        0.95 + 0.04 * early_frac
    } else {
        let short_frac = ((0.90 - dur_s) / (0.90 - 0.40)).clamp(0.0, 1.0);
        1.0 - 0.05 * short_frac
    };
    (t * scale).clamp(VOICEPRINT_MIN_THRESHOLD, VOICEPRINT_MAX_THRESHOLD)
}

/// Computes the end-of-utterance verification threshold for completed short phrases.
/// Evaluated once after speech ends (no sequential peeking), calibrated on real human
/// speech: scales from `0.70 * t` at `0.40 s` to full `t` at `>= 0.90 s`, with
/// `0.28 s..0.40 s` at `0.66 * t..0.70 * t` and `0.12 s..0.28 s` tightening to `0.78 * t`.
#[inline]
pub fn effective_ended_threshold(base_threshold: f32, active_samples: usize) -> f32 {
    let t = base_threshold.clamp(VOICEPRINT_MIN_THRESHOLD, VOICEPRINT_MAX_THRESHOLD);
    if t <= VOICEPRINT_MIN_THRESHOLD {
        return VOICEPRINT_MIN_THRESHOLD;
    }
    let dur_s = active_samples as f32 / 16_000.0;
    let scale = if dur_s >= 0.40 {
        let short_frac = ((0.90 - dur_s) / (0.90 - 0.40)).clamp(0.0, 1.0);
        1.0 - 0.30 * short_frac
    } else if dur_s >= 0.28 {
        let frac = ((dur_s - 0.28) / (0.40 - 0.28)).clamp(0.0, 1.0);
        0.66 + 0.04 * frac
    } else {
        let ultra_short_frac = ((0.28 - dur_s) / (0.28 - 0.12)).clamp(0.0, 1.0);
        0.66 + 0.12 * ultra_short_frac
    };
    (t * scale).clamp(VOICEPRINT_MIN_THRESHOLD, VOICEPRINT_MAX_THRESHOLD)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpeakerVoiceprint {
    pub version: u8,
    pub embedding: [f32; VOICEPRINT_EMBED_DIM],
    pub enroll_self_sim: f32,
    pub sample_frames: u32,
}

impl SpeakerVoiceprint {
    pub fn is_valid(&self) -> bool {
        if self.version != VOICEPRINT_PROFILE_VERSION
            || self.sample_frames < MIN_VALID_ENROLL_FRAMES
            || !self.enroll_self_sim.is_finite()
        {
            return false;
        }
        let mut norm_sq = 0.0f32;
        for &v in &self.embedding {
            if !v.is_finite() {
                return false;
            }
            norm_sq += v * v;
        }
        (0.90..=1.10).contains(&norm_sq)
    }

    #[inline]
    pub fn cosine_similarity(&self, other: &[f32; VOICEPRINT_EMBED_DIM]) -> f32 {
        let dot: f32 = self
            .embedding
            .iter()
            .zip(other.iter())
            .map(|(a, b)| a * b)
            .sum();
        if dot.is_finite() {
            dot.clamp(-1.0, 1.0)
        } else {
            0.0
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VoiceprintVerifyResult {
    pub onset_ok: bool,
    pub hold_ok: bool,
    /// `-1.0` when inactive or no neural score has arrived yet; otherwise `0.0..=1.0`.
    pub score: f32,
    pub is_voiced: bool,
    /// True when an asynchronous verification or end-of-utterance flush is still awaiting a result.
    pub pending: bool,
}

enum WorkerReq {
    Warmup,
    Enroll {
        generation: u64,
        pcm_16k: Vec<f32>,
        sample_frames: u32,
    },
    Verify {
        generation: u64,
        profile: Box<SpeakerVoiceprint>,
        pcm_16k: Vec<f32>,
        win_samples: usize,
        short_pcm_16k: Option<Vec<f32>>,
        short_thresh: f32,
        is_hold: bool,
    },
    Shutdown,
}

enum WorkerRes {
    EnrollDone {
        generation: u64,
        profile: Option<Box<SpeakerVoiceprint>>,
        ref_pcm_16k: Option<Vec<f32>>,
    },
    VerifyDone {
        generation: u64,
        full_sim: Option<f32>,
        win_samples: usize,
        short_sim: Option<f32>,
        short_thresh: f32,
        is_hold: bool,
    },
}

fn l2_normalize(v: &mut [f32; VOICEPRINT_EMBED_DIM]) -> bool {
    let norm_sq: f32 = v.iter().map(|x| x * x).sum();
    let norm = norm_sq.sqrt();
    if norm < 1e-8 || !norm.is_finite() {
        return false;
    }
    let inv = 1.0 / norm;
    for x in v.iter_mut() {
        *x *= inv;
    }
    true
}

fn dot_embed(a: &[f32; VOICEPRINT_EMBED_DIM], b: &[f32; VOICEPRINT_EMBED_DIM]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum::<f32>().clamp(-1.0, 1.0)
}

/// Trims leading and trailing quiet 10 ms frames using a gain-invariant relative RMS floor,
/// never shrinking below `SHORT_FLUSH_MIN_SAMPLES` (`120 ms`).
fn trim_quiet_edges(pcm: &[f32]) -> &[f32] {
    if pcm.len() <= SHORT_FLUSH_MIN_SAMPLES {
        return pcm;
    }
    let n_chunks = pcm.len() / 160;
    if n_chunks == 0 {
        return pcm;
    }
    let mut max_rms = 0.0f32;
    let mut sum_rms = 0.0f32;
    for chunk in pcm.as_chunks::<160>().0 {
        let mut sq = 0.0f32;
        for &raw in chunk {
            let s = if raw.is_finite() { raw } else { 0.0 };
            sq += s * s;
        }
        let rms = (sq / 160.0).sqrt();
        if rms > max_rms {
            max_rms = rms;
        }
        sum_rms += rms;
    }
    let mean_rms = sum_rms / n_chunks as f32;
    let edge_floor = (max_rms.min(mean_rms * 2.5) * 0.12).max(1e-5);

    let mut first = None;
    let mut last = 0usize;
    for (idx, chunk) in pcm.as_chunks::<160>().0.iter().enumerate() {
        let mut sq = 0.0f32;
        for &raw in chunk {
            let s = if raw.is_finite() { raw } else { 0.0 };
            sq += s * s;
        }
        let rms = (sq / 160.0).sqrt();
        if rms >= edge_floor {
            if first.is_none() {
                first = Some(idx);
            }
            last = idx;
        }
    }
    let Some(first_idx) = first else {
        return pcm;
    };
    let mut start = first_idx * 160;
    let mut end = if last + 1 == n_chunks {
        pcm.len()
    } else {
        (last + 1) * 160
    };
    if end - start < SHORT_FLUSH_MIN_SAMPLES {
        let deficit = SHORT_FLUSH_MIN_SAMPLES - (end - start);
        let add_left = (deficit / 2).min(start);
        start -= add_left;
        let add_right = (deficit - add_left).min(pcm.len() - end);
        end += add_right;
        if end - start < SHORT_FLUSH_MIN_SAMPLES {
            start = start.saturating_sub(SHORT_FLUSH_MIN_SAMPLES - (end - start));
        }
    }
    &pcm[start..end]
}

/// Pads short (`< 0.71 s`) utterances by tiling whole crossfaded copies into `0.90–1.40 s`
/// so CAM++'s 52-layer dilated Conv1d receptive field (~92 frames / 1.84 s) does not collapse
/// into zero-padded border regions. Slices `>= 0.71 s` stay untouched (zero partial-tail bias).
fn tile_short_pcm_for_cam(pcm: &[f32]) -> std::borrow::Cow<'_, [f32]> {
    if pcm.len() < 320 || pcm.len() >= SHORT_TILE_MIN_SAMPLES {
        return std::borrow::Cow::Borrowed(pcm);
    }
    let fade = SHORT_TILE_XFADE_SAMPLES.min(pcm.len() / 4);
    let step = pcm.len() - fade;
    if pcm.len() + step > SHORT_TILE_MAX_SAMPLES {
        return std::borrow::Cow::Borrowed(pcm);
    }
    let mut out = Vec::with_capacity(SHORT_TILE_MAX_SAMPLES.min(pcm.len() * 4));
    out.extend_from_slice(pcm);
    while out.len() < SHORT_TILE_MIN_SAMPLES && out.len() + step <= SHORT_TILE_MAX_SAMPLES {
        let start = out.len() - fade;
        for i in 0..fade {
            let alpha = i as f32 / fade as f32;
            out[start + i] = out[start + i] * (1.0 - alpha) + pcm[i] * alpha;
        }
        out.extend_from_slice(&pcm[fade..]);
    }
    std::borrow::Cow::Owned(out)
}

fn compute_enroll_profile(
    runner: &mut CamPlusRunner,
    pcm: &[f32],
    sample_frames: u32,
) -> Option<SpeakerVoiceprint> {
    let pcm = trim_quiet_edges(pcm);
    let full = runner.embed_16k(pcm)?;
    let (centroid, enroll_self_sim) = if pcm.len() >= MULTIVIEW_MIN_PCM {
        let half = pcm.len() / 2;
        let quarter = pcm.len() / 4;
        if let (Some(s1), Some(s2), Some(s3)) = (
            runner.embed_16k(&pcm[..half]),
            runner.embed_16k(&pcm[quarter..quarter + half]),
            runner.embed_16k(&pcm[pcm.len() - half..]),
        ) {
            let mut c = [0.0f32; VOICEPRINT_EMBED_DIM];
            for i in 0..VOICEPRINT_EMBED_DIM {
                c[i] = 0.40 * full[i] + 0.20 * s1[i] + 0.20 * s2[i] + 0.20 * s3[i];
            }
            if l2_normalize(&mut c) {
                let self_sim = (dot_embed(&c, &s1) + dot_embed(&c, &s2) + dot_embed(&c, &s3)) / 3.0;
                (c, self_sim)
            } else {
                (full, 1.0)
            }
        } else {
            (full, 1.0)
        }
    } else {
        (full, 1.0)
    };

    let profile = SpeakerVoiceprint {
        version: VOICEPRINT_PROFILE_VERSION,
        embedding: centroid,
        enroll_self_sim,
        sample_frames,
    };
    profile.is_valid().then_some(profile)
}

/// Evaluates a verification job, checking the shorter slice first when present so confident
/// onset takeovers (`!is_hold && short_sim >= short_thresh`) and fast hold rejections
/// (`is_hold && short_sim < short_thresh`) skip the larger full-window inference.
fn run_verify_job(
    runner: &mut CamPlusRunner,
    profile: &SpeakerVoiceprint,
    pcm_16k: &[f32],
    short_pcm_16k: Option<&[f32]>,
    short_thresh: f32,
    is_hold: bool,
    cancel: Option<(&AtomicU64, u64)>,
) -> (Option<f32>, Option<f32>) {
    let is_stale = || {
        cancel.is_some_and(|(gen_atom, expected)| gen_atom.load(Ordering::Acquire) != expected)
    };
    if let Some(slice) = short_pcm_16k {
        let tiled_short = tile_short_pcm_for_cam(slice);
        let short_sim = runner
            .embed_16k_cancellable(tiled_short.as_ref(), cancel)
            .map(|emb| profile.cosine_similarity(&emb));
        if (!is_hold && short_sim.is_some_and(|s| s >= short_thresh))
            || (is_hold && short_sim.is_some_and(|s| s < short_thresh))
        {
            return (None, short_sim);
        }
        if is_stale() {
            return (None, None);
        }
        let tiled_full = tile_short_pcm_for_cam(pcm_16k);
        let full_sim = runner
            .embed_16k_cancellable(tiled_full.as_ref(), cancel)
            .map(|emb| profile.cosine_similarity(&emb));
        (full_sim, short_sim)
    } else {
        let tiled_full = tile_short_pcm_for_cam(pcm_16k);
        let full_sim = runner
            .embed_16k_cancellable(tiled_full.as_ref(), cancel)
            .map(|emb| profile.cosine_similarity(&emb));
        (full_sim, None)
    }
}

fn worker_loop(
    req_rx: Receiver<WorkerReq>,
    res_tx: Sender<WorkerRes>,
    latest_verify_gen: Arc<AtomicU64>,
    worker_pending: Arc<AtomicUsize>,
) {
    let mut runner: Option<CamPlusRunner> = None;
    while let Ok(req) = req_rx.recv() {
        match req {
            WorkerReq::Warmup => {
                let _ = runner.get_or_insert_with(CamPlusRunner::new);
                worker_pending.fetch_sub(1, Ordering::Release);
            }
            WorkerReq::Enroll {
                generation,
                pcm_16k,
                sample_frames,
            } => {
                let r = runner.get_or_insert_with(CamPlusRunner::new);
                let profile = compute_enroll_profile(r, &pcm_16k, sample_frames).map(Box::new);
                let ref_pcm_16k = profile
                    .as_ref()
                    .map(|_| crate::tse::prepare_enroll_clip_16k(&pcm_16k));
                let send_ok = res_tx
                    .send(WorkerRes::EnrollDone {
                        generation,
                        profile,
                        ref_pcm_16k,
                    })
                    .is_ok();
                worker_pending.fetch_sub(1, Ordering::Release);
                if !send_ok {
                    break;
                }
            }
            WorkerReq::Verify {
                generation,
                profile,
                pcm_16k,
                win_samples,
                short_pcm_16k,
                short_thresh,
                is_hold,
            } => {
                let (full_sim, short_sim) =
                    if latest_verify_gen.load(Ordering::Acquire) != generation {
                        (None, None)
                    } else {
                        let r = runner.get_or_insert_with(CamPlusRunner::new);
                        run_verify_job(
                            r,
                            &profile,
                            &pcm_16k,
                            short_pcm_16k.as_deref(),
                            short_thresh,
                            is_hold,
                            Some((&latest_verify_gen, generation)),
                        )
                    };
                let send_ok = res_tx
                    .send(WorkerRes::VerifyDone {
                        generation,
                        full_sim,
                        win_samples,
                        short_sim,
                        short_thresh,
                        is_hold,
                    })
                    .is_ok();
                worker_pending.fetch_sub(1, Ordering::Release);
                if !send_ok {
                    break;
                }
            }
            WorkerReq::Shutdown => break,
        }
    }
}

#[inline]
fn slice_rms_and_zcr(pcm: &[f32]) -> (f32, f32) {
    if pcm.is_empty() {
        return (0.0, 1.0);
    }
    let mut sum_sq = 0.0f32;
    let mut crossings = 0u32;
    let mut prev = if pcm[0].is_finite() { pcm[0] } else { 0.0 };
    sum_sq += prev * prev;
    for &raw in &pcm[1..] {
        let s = if raw.is_finite() { raw } else { 0.0 };
        sum_sq += s * s;
        if (prev >= 0.0 && s < 0.0) || (prev < 0.0 && s >= 0.0) {
            crossings += 1;
        }
        prev = s;
    }
    let rms = (sum_sq / pcm.len() as f32).sqrt();
    let zcr = if pcm.len() > 1 {
        crossings as f32 / (pcm.len() - 1) as f32
    } else {
        1.0
    };
    (rms, zcr)
}

#[inline]
fn append_capped(buf: &mut Vec<f32>, pcm: &[f32], cap: usize) {
    if pcm.is_empty() {
        return;
    }
    if pcm.len() >= cap {
        buf.clear();
        buf.extend(
            pcm[pcm.len() - cap..]
                .iter()
                .map(|&s| if s.is_finite() { s } else { 0.0 }),
        );
        return;
    }
    let overflow = (buf.len() + pcm.len()).saturating_sub(cap);
    if overflow > 0 {
        buf.drain(0..overflow);
    }
    buf.extend(pcm.iter().map(|&s| if s.is_finite() { s } else { 0.0 }));
}

/// Real-time non-blocking speaker voiceprint enrollment and verification engine powered by
/// embedded 3D-Speaker CAM++ (`192`-dim L2-normalized embeddings).
///
/// The 10 ms audio callback only appends voiced 16 kHz frames and drains completed results;
/// all neural inference runs asynchronously on a dedicated worker thread.
pub struct VoiceprintEngine {
    profile: Option<SpeakerVoiceprint>,
    req_tx: Option<Sender<WorkerReq>>,
    res_rx: Option<Receiver<WorkerRes>>,
    worker: Option<JoinHandle<()>>,
    sync_runner: Option<CamPlusRunner>,
    sync_mode: bool,
    enroll_gen: u64,
    verify_gen: u64,
    latest_verify_gen: Arc<AtomicU64>,
    worker_pending: Arc<AtomicUsize>,
    prev_gate_open: bool,
    in_flight_verify: usize,
    in_flight_gen: Option<u64>,
    warmed_up: bool,
    // Enrollment state
    enrolling: bool,
    enroll_computing: bool,
    enroll_count: u32,
    enroll_pcm: Vec<f32>,
    tonality_buf: [f32; AUTOCORR_WIN],
    tonality_dc: [f32; AUTOCORR_WIN],
    // Utterance verification state
    pre_voiced: VecDeque<[f32; 160]>,
    speech_ring: Vec<f32>,
    noise_rms_floor: f32,
    quiet_frames: u32,
    non_voiced_frames: u32,
    frames_since_dispatch: u32,
    onset_retry_count: u32,
    last_dispatched_samples: usize,
    has_utterance_score: bool,
    utterance_ended: bool,
    end_flush_dispatched: bool,
    pending_end_flush: bool,
    recent_owner_ttl_frames: u32,
    verified_score: f32,
    verified_samples: usize,
    hold_short_failed: bool,
    completed_ref_pcm: Option<Vec<f32>>,
}

impl Default for VoiceprintEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for VoiceprintEngine {
    fn drop(&mut self) {
        if let Some(tx) = self.req_tx.take() {
            let _ = tx.send(WorkerReq::Shutdown);
        }
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

impl VoiceprintEngine {
    pub fn new() -> Self {
        let (req_tx, req_rx) = mpsc::channel();
        let (res_tx, res_rx) = mpsc::channel();
        let latest_verify_gen = Arc::new(AtomicU64::new(0));
        let worker_verify_gen = Arc::clone(&latest_verify_gen);
        let worker_pending = Arc::new(AtomicUsize::new(0));
        let worker_pending_bg = Arc::clone(&worker_pending);
        let worker = thread::Builder::new()
            .name("rustle-vp".to_owned())
            .spawn(move || worker_loop(req_rx, res_tx, worker_verify_gen, worker_pending_bg))
            .ok();
        let (req_tx, res_rx) = if worker.is_some() {
            (Some(req_tx), Some(res_rx))
        } else {
            (None, None)
        };
        Self {
            profile: None,
            req_tx,
            res_rx,
            worker,
            sync_runner: None,
            sync_mode: false,
            enroll_gen: 0,
            verify_gen: 0,
            latest_verify_gen,
            worker_pending,
            prev_gate_open: false,
            in_flight_verify: 0,
            in_flight_gen: None,
            warmed_up: false,
            enrolling: false,
            enroll_computing: false,
            enroll_count: 0,
            enroll_pcm: Vec::with_capacity(MAX_ENROLL_PCM_SAMPLES),
            tonality_buf: [0.0; AUTOCORR_WIN],
            tonality_dc: [0.0; AUTOCORR_WIN],
            pre_voiced: VecDeque::with_capacity(PRE_VOICED_CAP_FRAMES),
            speech_ring: Vec::with_capacity(MAX_SPEECH_RING_SAMPLES),
            noise_rms_floor: 0.0,
            quiet_frames: 0,
            non_voiced_frames: 0,
            frames_since_dispatch: 0,
            onset_retry_count: 0,
            last_dispatched_samples: 0,
            has_utterance_score: false,
            utterance_ended: false,
            end_flush_dispatched: false,
            pending_end_flush: false,
            recent_owner_ttl_frames: 0,
            verified_score: -1.0,
            verified_samples: 0,
            hold_short_failed: false,
            completed_ref_pcm: None,
        }
    }

    #[cfg(test)]
    pub fn new_sync() -> Self {
        let mut eng = Self::new();
        eng.set_sync_mode(true);
        eng
    }

    #[cfg(test)]
    pub fn has_in_flight_verify(&self) -> bool {
        self.in_flight_verify > 0
    }

    #[cfg(test)]
    pub fn wait_worker_idle(&self, timeout: std::time::Duration) -> bool {
        let deadline = std::time::Instant::now() + timeout;
        while self.worker_pending.load(Ordering::Acquire) > 0 {
            if std::time::Instant::now() >= deadline {
                return false;
            }
            thread::sleep(std::time::Duration::from_millis(2));
        }
        true
    }

    #[cfg(test)]
    pub fn set_sync_mode(&mut self, sync: bool) {
        self.sync_mode = sync;
        if sync && self.sync_runner.is_none() {
            self.sync_runner = Some(CamPlusRunner::new());
        }
    }

    pub fn set_profile(&mut self, profile: Option<SpeakerVoiceprint>) {
        self.profile = profile.filter(SpeakerVoiceprint::is_valid);
        self.noise_rms_floor = 0.0;
        self.recent_owner_ttl_frames = 0;
        self.reset_utterance();
        if self.profile.is_some()
            && !self.sync_mode
            && !self.warmed_up
            && let Some(tx) = &self.req_tx
        {
            self.worker_pending.fetch_add(1, Ordering::Release);
            if tx.send(WorkerReq::Warmup).is_ok() {
                self.warmed_up = true;
            } else {
                self.worker_pending.fetch_sub(1, Ordering::Release);
            }
        }
    }

    pub fn profile(&self) -> Option<SpeakerVoiceprint> {
        self.profile
    }

    pub fn start_enroll(&mut self) {
        self.enroll_gen = self.enroll_gen.wrapping_add(1);
        self.enrolling = true;
        self.enroll_computing = false;
        self.enroll_count = 0;
        self.enroll_pcm.clear();
        self.completed_ref_pcm = None;
        self.tonality_buf.fill(0.0);
        self.noise_rms_floor = 0.0;
        self.recent_owner_ttl_frames = 0;
        self.reset_utterance();
    }

    pub fn cancel_enroll(&mut self) {
        self.enrolling = false;
        self.enroll_computing = false;
        self.enroll_count = 0;
        self.enroll_pcm.clear();
        self.completed_ref_pcm = None;
        self.tonality_buf.fill(0.0);
        self.enroll_gen = self.enroll_gen.wrapping_add(1);
    }

    #[inline]
    pub fn take_completed_ref_pcm(&mut self) -> Option<Vec<f32>> {
        self.completed_ref_pcm.take()
    }

    #[inline]
    pub const fn is_enrolling(&self) -> bool {
        self.enrolling
    }

    #[inline]
    pub fn enroll_progress_pct(&self) -> u8 {
        if !self.enrolling {
            return 0;
        }
        if self.enroll_computing {
            return 99;
        }
        let pct = ((self.enroll_count.min(VOICEPRINT_ENROLL_TARGET_FRAMES) as u64 * 100)
            / VOICEPRINT_ENROLL_TARGET_FRAMES as u64) as u8;
        pct.min(99)
    }

    #[inline]
    pub fn enroll_count(&self) -> u32 {
        self.enroll_count
    }

    pub fn reset_utterance(&mut self) {
        self.verify_gen = self.verify_gen.wrapping_add(1);
        self.latest_verify_gen
            .store(self.verify_gen, Ordering::Release);
        self.prev_gate_open = false;
        self.pre_voiced.clear();
        self.speech_ring.clear();
        self.quiet_frames = 0;
        self.non_voiced_frames = 0;
        self.frames_since_dispatch = 0;
        self.onset_retry_count = 0;
        self.last_dispatched_samples = 0;
        self.has_utterance_score = false;
        self.utterance_ended = false;
        self.end_flush_dispatched = false;
        self.pending_end_flush = false;
        self.verified_score = -1.0;
        self.verified_samples = 0;
        self.hold_short_failed = false;
    }

    fn push_tonality_window(&mut self, pcm_16k: &[f32]) {
        if pcm_16k.len() >= AUTOCORR_WIN {
            for (dst, &s) in self
                .tonality_buf
                .iter_mut()
                .zip(&pcm_16k[pcm_16k.len() - AUTOCORR_WIN..])
            {
                *dst = if s.is_finite() { s } else { 0.0 };
            }
        } else if !pcm_16k.is_empty() {
            let n = pcm_16k.len();
            self.tonality_buf.copy_within(n..AUTOCORR_WIN, 0);
            for (dst, &s) in self.tonality_buf[AUTOCORR_WIN - n..].iter_mut().zip(pcm_16k) {
                *dst = if s.is_finite() { s } else { 0.0 };
            }
        }
    }

    fn autocorr_peak(&mut self) -> f32 {
        let mean = self.tonality_buf.iter().copied().sum::<f32>() / AUTOCORR_WIN as f32;
        for (dst, &src) in self.tonality_dc.iter_mut().zip(&self.tonality_buf) {
            *dst = src - mean;
        }
        let mut best = 0.0f32;
        for lag in AUTOCORR_MIN_LAG..=AUTOCORR_MAX_LAG {
            let n = AUTOCORR_WIN - lag;
            let mut num = 0.0f32;
            let mut e0 = 0.0f32;
            let mut e1 = 0.0f32;
            for i in 0..n {
                let a = self.tonality_dc[i];
                let b = self.tonality_dc[i + lag];
                num += a * b;
                e0 += a * a;
                e1 += b * b;
            }
            let denom = (e0 * e1).sqrt();
            if denom > 1e-10 {
                let r = num / denom;
                if r > best {
                    best = r;
                }
            }
        }
        best
    }

    fn apply_verify_result(
        &mut self,
        full_sim: Option<f32>,
        win_samples: usize,
        short_sim: Option<f32>,
        short_thresh: f32,
        is_hold: bool,
    ) {
        if !is_hold {
            if let Some(s) = short_sim
                && s >= short_thresh
            {
                if self.speech_ring.len() > TAKEOVER_SHORT_SAMPLES {
                    let drop = self.speech_ring.len() - TAKEOVER_SHORT_SAMPLES;
                    self.speech_ring.drain(0..drop);
                }
                self.verified_score = s;
                self.verified_samples = TAKEOVER_SHORT_SAMPLES;
                self.has_utterance_score = true;
                self.hold_short_failed = false;
                return;
            }
            if let Some(sim) = full_sim {
                self.verified_score = sim;
                self.verified_samples = win_samples;
                self.has_utterance_score = true;
                self.hold_short_failed = false;
            }
            return;
        }
        if let Some(sim) = full_sim {
            self.verified_score = if self.has_utterance_score {
                self.verified_score * 0.25 + sim * 0.75
            } else {
                sim
            };
            self.verified_samples = win_samples;
            self.has_utterance_score = true;
        }
        self.hold_short_failed = short_sim.is_some_and(|s| s < short_thresh);
    }

    fn drain_results(&mut self) -> Option<SpeakerVoiceprint> {
        let mut completed = None;
        while let Some(res) = self.res_rx.as_ref().and_then(|rx| rx.try_recv().ok()) {
            match res {
                WorkerRes::EnrollDone {
                    generation,
                    profile,
                    ref_pcm_16k,
                } => {
                    if generation != self.enroll_gen || !self.enrolling {
                        continue;
                    }
                    if let Some(valid) = profile.map(|p| *p).filter(SpeakerVoiceprint::is_valid) {
                        self.enrolling = false;
                        self.enroll_computing = false;
                        self.enroll_pcm.clear();
                        self.completed_ref_pcm = ref_pcm_16k;
                        completed = Some(valid);
                    } else {
                        // Retry enrollment seamlessly if audio clip failed to yield a valid embedding.
                        self.enroll_computing = false;
                        self.enroll_count = 0;
                        self.enroll_pcm.clear();
                        self.completed_ref_pcm = None;
                    }
                }
                WorkerRes::VerifyDone {
                    generation,
                    full_sim,
                    win_samples,
                    short_sim,
                    short_thresh,
                    is_hold,
                } => {
                    self.in_flight_verify = self.in_flight_verify.saturating_sub(1);
                    if self.in_flight_gen == Some(generation) {
                        self.in_flight_gen = None;
                    }
                    if generation != self.verify_gen {
                        continue;
                    }
                    self.apply_verify_result(full_sim, win_samples, short_sim, short_thresh, is_hold);
                }
            }
        }
        completed
    }

    pub fn push_enroll_frame(
        &mut self,
        pcm_16k: &[f32],
        vad_prob: f32,
        clean_rms_db: f32,
    ) -> Option<SpeakerVoiceprint> {
        if let Some(done) = self.drain_results() {
            return Some(done);
        }
        if !self.enrolling || self.enroll_computing {
            return None;
        }

        self.push_tonality_window(pcm_16k);
        let (frame_rms, zcr) = slice_rms_and_zcr(pcm_16k);
        if vad_prob >= 0.35 && clean_rms_db >= -66.0 && frame_rms >= 2.5e-4 {
            append_capped(&mut self.enroll_pcm, pcm_16k, MAX_ENROLL_PCM_SAMPLES);
        }
        if vad_prob >= 0.60
            && clean_rms_db >= -66.0
            && frame_rms >= 2.5e-4
            && zcr < 0.35
            && self.autocorr_peak() >= 0.25
        {
            self.enroll_count = self.enroll_count.saturating_add(1);
        }

        if self.enroll_count >= VOICEPRINT_ENROLL_TARGET_FRAMES
            && self.enroll_pcm.len() >= MIN_ENROLL_PCM_FALLBACK
        {
            let pcm_snapshot = std::mem::take(&mut self.enroll_pcm);
            let sample_frames = self.enroll_count;
            let generation = self.enroll_gen;
            if self.sync_mode {
                let runner = self.sync_runner.get_or_insert_with(CamPlusRunner::new);
                if let Some(valid) = compute_enroll_profile(runner, &pcm_snapshot, sample_frames) {
                    self.enrolling = false;
                    self.enroll_computing = false;
                    self.completed_ref_pcm = Some(crate::tse::prepare_enroll_clip_16k(&pcm_snapshot));
                    return Some(valid);
                }
                self.enroll_computing = false;
                self.enroll_count = 0;
                self.completed_ref_pcm = None;
                return None;
            }
            if let Some(tx) = &self.req_tx {
                self.enroll_computing = true;
                self.worker_pending.fetch_add(1, Ordering::Release);
                if tx
                    .send(WorkerReq::Enroll {
                        generation,
                        pcm_16k: pcm_snapshot,
                        sample_frames,
                    })
                    .is_err()
                {
                    self.worker_pending.fetch_sub(1, Ordering::Release);
                    self.enroll_computing = false;
                    self.enroll_count = 0;
                }
            }
        }
        None
    }

    pub fn evaluate_16k(
        &mut self,
        pcm_16k: &[f32],
        vad_prob: f32,
        clean_rms_db: f32,
        threshold: f32,
        gate_currently_open: bool,
    ) -> VoiceprintVerifyResult {
        let _ = self.drain_results();
        let Some(profile) = self.profile else {
            return VoiceprintVerifyResult {
                onset_ok: true,
                hold_ok: true,
                score: -1.0,
                is_voiced: false,
                pending: false,
            };
        };

        if self.prev_gate_open && !gate_currently_open {
            self.reset_utterance();
        }
        self.prev_gate_open = gate_currently_open;
        if !gate_currently_open {
            self.recent_owner_ttl_frames = self.recent_owner_ttl_frames.saturating_sub(1);
        }

        let verify_pending = !gate_currently_open
            && (self.pending_end_flush || self.in_flight_gen == Some(self.verify_gen));
        let quiet_reset_limit = if verify_pending {
            QUIET_RESET_PENDING_MAX_FRAMES
        } else {
            QUIET_RESET_FRAMES
        };
        if !gate_currently_open && vad_prob < 0.15 {
            self.quiet_frames = self.quiet_frames.saturating_add(1);
            if self.quiet_frames >= quiet_reset_limit {
                self.reset_utterance();
            }
        } else {
            self.quiet_frames = 0;
        }

        let (frame_rms, _) = slice_rms_and_zcr(pcm_16k);
        if !gate_currently_open && vad_prob < 0.10 && frame_rms > 0.0 {
            let sample_rms = frame_rms.min(0.05);
            if self.noise_rms_floor <= 0.0 {
                self.noise_rms_floor = sample_rms;
            } else if sample_rms >= self.noise_rms_floor * 3.0 {
                // Slow upward slew on sudden bursts so speech onset during Silero warmup never
                // drags burst_floor above speech, while sustained new fan noise still adapts.
                self.noise_rms_floor = self.noise_rms_floor * 0.995 + sample_rms * 0.005;
            } else {
                self.noise_rms_floor = self.noise_rms_floor * 0.95 + sample_rms * 0.05;
            }
        }

        let is_voiced = vad_prob >= 0.30 && clean_rms_db >= -66.0 && frame_rms >= 2.5e-4;
        if is_voiced {
            self.non_voiced_frames = 0;
            self.utterance_ended = false;
            self.end_flush_dispatched = false;
            self.pending_end_flush = false;
            if self.speech_ring.is_empty() && !self.pre_voiced.is_empty() {
                while let Some(prev) = self.pre_voiced.pop_front() {
                    append_capped(&mut self.speech_ring, &prev, MAX_SPEECH_RING_SAMPLES);
                }
            } else {
                self.pre_voiced.clear();
            }
            append_capped(&mut self.speech_ring, pcm_16k, MAX_SPEECH_RING_SAMPLES);
            self.frames_since_dispatch = self.frames_since_dispatch.saturating_add(1);
        } else {
            if !gate_currently_open {
                self.non_voiced_frames = self.non_voiced_frames.saturating_add(1);
            } else {
                self.non_voiced_frames = 0;
            }
            if !gate_currently_open && self.speech_ring.is_empty() {
                let onset_floor = (self.noise_rms_floor * 2.0).max(2.5e-4);
                let burst_floor = if self.noise_rms_floor > 0.0 {
                    (self.noise_rms_floor * 3.0).max(2.0e-3)
                } else {
                    2.0e-3
                };
                let vad_ramp_ok =
                    vad_prob >= 0.15 && clean_rms_db >= -66.0 && frame_rms >= onset_floor;
                let burst_ok = clean_rms_db >= -54.0 && frame_rms >= burst_floor;
                if (vad_ramp_ok || burst_ok) && pcm_16k.len() == 160 {
                    let mut buf = [0.0f32; 160];
                    for (dst, &s) in buf.iter_mut().zip(pcm_16k) {
                        *dst = if s.is_finite() { s } else { 0.0 };
                    }
                    if self.pre_voiced.len() >= PRE_VOICED_CAP_FRAMES {
                        self.pre_voiced.pop_front();
                    }
                    self.pre_voiced.push_back(buf);
                } else {
                    self.pre_voiced.clear();
                }
            }
        }

        let t = threshold.clamp(VOICEPRINT_MIN_THRESHOLD, VOICEPRINT_MAX_THRESHOLD);
        let has_recent_owner = !gate_currently_open && self.recent_owner_ttl_frames > 0;
        let eff_for = |samples: usize, ended: bool| -> f32 {
            let base_eff = if ended {
                effective_ended_threshold(t, samples)
            } else {
                effective_onset_threshold(t, samples)
            };
            if ended && has_recent_owner {
                let dur_s = samples as f32 / 16_000.0;
                let bonus = 0.03 * ((0.85 - dur_s) / (0.85 - 0.24)).clamp(0.0, 1.0);
                let floor = base_eff.min(0.27f32.max(VOICEPRINT_MIN_THRESHOLD));
                (base_eff - bonus).max(floor)
            } else {
                base_eff
            }
        };

        let can_dispatch = self.sync_mode
            || (self.in_flight_gen != Some(self.verify_gen) && self.in_flight_verify < 2);
        if is_voiced && can_dispatch {
            if !gate_currently_open {
                let ring_len = self.speech_ring.len();
                let retry_interval = if ring_len >= 12_800 {
                    ONSET_RETRY_INTERVAL_LONG_FRAMES
                } else {
                    ONSET_RETRY_INTERVAL_FRAMES
                };
                let should_dispatch = ring_len >= FAST_ONSET_MIN_SAMPLES
                    && (!self.has_utterance_score || self.frames_since_dispatch >= retry_interval);
                if should_dispatch {
                    let onset_start = ring_len.saturating_sub(ONSET_MAX_WINDOW_SAMPLES);
                    let onset_slice = trim_quiet_edges(&self.speech_ring[onset_start..ring_len]);
                    let win_samples = onset_slice.len();
                    let cur_eff = eff_for(self.verified_samples.max(FAST_ONSET_MIN_SAMPLES), false);
                    self.onset_retry_count = self.onset_retry_count.saturating_add(1);
                    let short_pcm_16k = if ring_len >= TAKEOVER_MIN_RING_SAMPLES
                        && self.has_utterance_score
                        && self.verified_score < cur_eff
                        && self.onset_retry_count.is_multiple_of(TAKEOVER_RETRY_STRIDE)
                    {
                        Some(self.speech_ring[ring_len - TAKEOVER_SHORT_SAMPLES..].to_vec())
                    } else {
                        None
                    };
                    let short_thresh = (t + 0.02).min(0.85);
                    self.frames_since_dispatch = 0;
                    self.last_dispatched_samples = ring_len;
                    if self.sync_mode {
                        let runner = self.sync_runner.get_or_insert_with(CamPlusRunner::new);
                        let (full_sim, short_sim) = run_verify_job(
                            runner,
                            &profile,
                            onset_slice,
                            short_pcm_16k.as_deref(),
                            short_thresh,
                            false,
                            None,
                        );
                        self.apply_verify_result(
                            full_sim,
                            win_samples,
                            short_sim,
                            short_thresh,
                            false,
                        );
                    } else if let Some(tx) = &self.req_tx {
                        self.worker_pending.fetch_add(1, Ordering::Release);
                        let sent = tx
                            .send(WorkerReq::Verify {
                                generation: self.verify_gen,
                                profile: Box::new(profile),
                                pcm_16k: onset_slice.to_vec(),
                                win_samples,
                                short_pcm_16k,
                                short_thresh,
                                is_hold: false,
                            })
                            .is_ok();
                        if sent {
                            self.in_flight_verify = self.in_flight_verify.saturating_add(1);
                            self.in_flight_gen = Some(self.verify_gen);
                        } else {
                            self.worker_pending.fetch_sub(1, Ordering::Release);
                        }
                    }
                }
            } else if self.speech_ring.len() >= HOLD_MIN_RING_SAMPLES
                && self.frames_since_dispatch >= HOLD_INTERVAL_FRAMES
            {
                let len = self.speech_ring.len();
                let start = len.saturating_sub(HOLD_WINDOW_SAMPLES);
                let hold_slice = &self.speech_ring[start..len];
                let win_samples = hold_slice.len();
                let short_pcm_16k = if len >= HOLD_SHORT_WINDOW_SAMPLES + 3_200 {
                    Some(self.speech_ring[len - HOLD_SHORT_WINDOW_SAMPLES..].to_vec())
                } else {
                    None
                };
                let short_thresh =
                    (effective_onset_threshold(t, HOLD_SHORT_WINDOW_SAMPLES) - 0.14).max(0.20);
                self.frames_since_dispatch = 0;
                if self.sync_mode {
                    let runner = self.sync_runner.get_or_insert_with(CamPlusRunner::new);
                    let (full_sim, short_sim) = run_verify_job(
                        runner,
                        &profile,
                        hold_slice,
                        short_pcm_16k.as_deref(),
                        short_thresh,
                        true,
                        None,
                    );
                    self.apply_verify_result(
                        full_sim,
                        win_samples,
                        short_sim,
                        short_thresh,
                        true,
                    );
                } else if let Some(tx) = &self.req_tx {
                    self.worker_pending.fetch_add(1, Ordering::Release);
                    let sent = tx
                        .send(WorkerReq::Verify {
                            generation: self.verify_gen,
                            profile: Box::new(profile),
                            pcm_16k: hold_slice.to_vec(),
                            win_samples,
                            short_pcm_16k,
                            short_thresh,
                            is_hold: true,
                        })
                        .is_ok();
                    if sent {
                        self.in_flight_verify = self.in_flight_verify.saturating_add(1);
                        self.in_flight_gen = Some(self.verify_gen);
                    } else {
                        self.worker_pending.fetch_sub(1, Ordering::Release);
                    }
                }
            }
        } else if !gate_currently_open
            && !is_voiced
            && self.non_voiced_frames >= SHORT_END_NON_VOICED_FRAMES
            && self.speech_ring.len() >= SHORT_FLUSH_MIN_SAMPLES
        {
            let ring_len = self.speech_ring.len();
            let cur_ended_eff = eff_for(self.verified_samples.max(SHORT_FLUSH_MIN_SAMPLES), true);
            let already_passing =
                self.has_utterance_score && self.verified_score >= cur_ended_eff;
            if !self.end_flush_dispatched {
                self.utterance_ended = true;
                if already_passing || ring_len <= self.last_dispatched_samples {
                    self.end_flush_dispatched = true;
                    self.pending_end_flush = false;
                } else {
                    self.pending_end_flush = true;
                }
            }
            if self.pending_end_flush && already_passing {
                self.end_flush_dispatched = true;
                self.pending_end_flush = false;
            } else if self.pending_end_flush && can_dispatch {
                let onset_start = ring_len.saturating_sub(ONSET_MAX_WINDOW_SAMPLES);
                let onset_slice = trim_quiet_edges(&self.speech_ring[onset_start..ring_len]);
                let win_samples = onset_slice.len();
                self.utterance_ended = true;
                self.end_flush_dispatched = true;
                self.pending_end_flush = false;
                self.last_dispatched_samples = ring_len;
                self.frames_since_dispatch = 0;
                if self.sync_mode {
                    let runner = self.sync_runner.get_or_insert_with(CamPlusRunner::new);
                    let (full_sim, short_sim) = run_verify_job(
                        runner,
                        &profile,
                        onset_slice,
                        None,
                        t,
                        false,
                        None,
                    );
                    self.apply_verify_result(full_sim, win_samples, short_sim, t, false);
                } else if let Some(tx) = &self.req_tx {
                    self.worker_pending.fetch_add(1, Ordering::Release);
                    let sent = tx
                        .send(WorkerReq::Verify {
                            generation: self.verify_gen,
                            profile: Box::new(profile),
                            pcm_16k: onset_slice.to_vec(),
                            win_samples,
                            short_pcm_16k: None,
                            short_thresh: t,
                            is_hold: false,
                        })
                        .is_ok();
                    if sent {
                        self.in_flight_verify = self.in_flight_verify.saturating_add(1);
                        self.in_flight_gen = Some(self.verify_gen);
                    } else {
                        self.worker_pending.fetch_sub(1, Ordering::Release);
                    }
                }
            }
        }

        let eff_samples = if self.utterance_ended {
            self.verified_samples.max(SHORT_FLUSH_MIN_SAMPLES)
        } else {
            self.verified_samples.max(FAST_ONSET_MIN_SAMPLES)
        };
        let base_eff = if self.utterance_ended {
            effective_ended_threshold(t, eff_samples)
        } else {
            effective_onset_threshold(t, eff_samples)
        };
        let eff_onset = eff_for(eff_samples, self.utterance_ended);
        let eff_hold =
            (effective_onset_threshold(t, self.verified_samples.max(HOLD_MIN_RING_SAMPLES)) - 0.08)
                .min(base_eff - 0.04)
                .max(0.22);
        let onset_ok = self.has_utterance_score && self.verified_score >= eff_onset;
        let hold_ok =
            !self.has_utterance_score || (!self.hold_short_failed && self.verified_score >= eff_hold);
        if (gate_currently_open
            && self.has_utterance_score
            && !self.hold_short_failed
            && self.verified_score >= base_eff)
            || (!gate_currently_open && onset_ok && self.verified_score >= base_eff + 0.02)
        {
            self.recent_owner_ttl_frames = RECENT_OWNER_TTL_FRAMES;
        } else if !gate_currently_open
            && self.has_utterance_score
            && !onset_ok
            && self.verified_samples >= 6_400
            && self.verified_score
                < (effective_ended_threshold(t, self.verified_samples) - 0.08).max(0.22)
        {
            self.recent_owner_ttl_frames = 0;
        }
        let pending = !gate_currently_open
            && !onset_ok
            && (self.pending_end_flush || self.in_flight_gen == Some(self.verify_gen));
        let score = if self.has_utterance_score {
            self.verified_score.clamp(0.0, 1.0)
        } else {
            -1.0
        };

        VoiceprintVerifyResult {
            onset_ok,
            hold_ok,
            score,
            is_voiced,
            pending,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit_embedding(seed: f32) -> [f32; VOICEPRINT_EMBED_DIM] {
        let mut e = [0.0f32; VOICEPRINT_EMBED_DIM];
        for (i, v) in e.iter_mut().enumerate() {
            *v = (seed + i as f32 * 0.13).sin();
        }
        assert!(l2_normalize(&mut e));
        e
    }

    #[test]
    fn profile_validation_and_cosine_similarity() {
        let e = unit_embedding(0.3);
        let p = SpeakerVoiceprint {
            version: VOICEPRINT_PROFILE_VERSION,
            embedding: e,
            enroll_self_sim: 0.91,
            sample_frames: 400,
        };
        assert!(p.is_valid());
        assert!((p.cosine_similarity(&e) - 1.0).abs() < 1e-4);

        let mut bad_ver = p;
        bad_ver.version = 2;
        assert!(!bad_ver.is_valid());

        let mut short = p;
        short.sample_frames = 50;
        assert!(!short.is_valid());

        let mut bad_norm = p;
        bad_norm.embedding = [0.0; VOICEPRINT_EMBED_DIM];
        assert!(!bad_norm.is_valid());

        let mut bad_nan = p;
        bad_nan.embedding[0] = f32::NAN;
        assert!(!bad_nan.is_valid());
    }

    #[test]
    fn silence_and_white_noise_never_advance_enrollment() {
        let mut eng = VoiceprintEngine::new();
        eng.start_enroll();
        assert!(eng.is_enrolling());
        assert_eq!(eng.enroll_progress_pct(), 0);

        // Even with overridden high VAD probability and loud dB, silence must never advance.
        let silence = [0.0f32; 160];
        for _ in 0..80 {
            assert!(eng.push_enroll_frame(&silence, 0.99, -20.0).is_none());
        }
        assert_eq!(eng.enroll_count(), 0);
        assert_eq!(eng.enroll_progress_pct(), 0);

        // Broadband white noise must also be rejected by ZCR / tonality checks.
        let mut seed = 0x1357_9BDFu32;
        let mut noise = [0.0f32; 160];
        for _ in 0..120 {
            for s in &mut noise {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *s = (((seed >> 8) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0) * 0.20;
            }
            assert!(eng.push_enroll_frame(&noise, 0.99, -15.0).is_none());
        }
        assert_eq!(eng.enroll_count(), 0);
        assert_eq!(eng.enroll_progress_pct(), 0);
        eng.cancel_enroll();
        assert!(!eng.is_enrolling());
    }

    #[test]
    fn effective_onset_threshold_monotonic_and_bounded() {
        let short = effective_onset_threshold(DEFAULT_VOICEPRINT_THRESHOLD, 6_400); // 0.40 s
        let mid = effective_onset_threshold(DEFAULT_VOICEPRINT_THRESHOLD, 10_400); // 0.65 s
        let full = effective_onset_threshold(DEFAULT_VOICEPRINT_THRESHOLD, 14_400); // 0.90 s
        let longer = effective_onset_threshold(DEFAULT_VOICEPRINT_THRESHOLD, 40_000); // 2.50 s
        assert!((short - (DEFAULT_VOICEPRINT_THRESHOLD * 0.95)).abs() < 1e-5);
        assert!((mid - (DEFAULT_VOICEPRINT_THRESHOLD * 0.975)).abs() < 1e-5);
        assert!(short < mid && mid < full);
        assert!((full - DEFAULT_VOICEPRINT_THRESHOLD).abs() < 1e-5);
        assert!((longer - DEFAULT_VOICEPRINT_THRESHOLD).abs() < 1e-5);
        assert_eq!(
            effective_onset_threshold(VOICEPRINT_MIN_THRESHOLD, 1_600),
            VOICEPRINT_MIN_THRESHOLD
        );
        assert_eq!(
            effective_onset_threshold(1.2, 40_000),
            VOICEPRINT_MAX_THRESHOLD
        );
    }

    #[test]
    fn async_worker_roundtrip_and_stale_generation_discard() {
        let mut eng = VoiceprintEngine::new();
        let profile = SpeakerVoiceprint {
            version: VOICEPRINT_PROFILE_VERSION,
            embedding: unit_embedding(1.1),
            enroll_self_sim: 0.9,
            sample_frames: 400,
        };
        eng.set_profile(Some(profile));
        let mut frame = [0.0f32; 160];
        for (i, s) in frame.iter_mut().enumerate() {
            *s = 0.15 * (std::f32::consts::TAU * 160.0 * i as f32 / 16_000.0).sin();
        }
        let min_onset = effective_onset_threshold(
            DEFAULT_VOICEPRINT_THRESHOLD,
            VOICEPRINT_ONSET_MIN_FRAMES * 160,
        );
        for _ in 0..40 {
            let r = eng.evaluate_16k(&frame, 0.9, -20.0, DEFAULT_VOICEPRINT_THRESHOLD, false);
            assert!(!r.onset_ok || r.score >= min_onset);
        }
        // Reset immediately increments generation so any in-flight result is discarded cleanly.
        eng.reset_utterance();
        let r = eng.evaluate_16k(&[0.0; 160], 0.0, -90.0, DEFAULT_VOICEPRINT_THRESHOLD, false);
        assert!(!r.onset_ok);
        assert!(r.score < 0.0);
        drop(eng);
    }

    #[test]
    fn gate_close_resets_utterance_immediately_blocking_followup_speaker() {
        let mut eng = VoiceprintEngine::new();
        let profile = SpeakerVoiceprint {
            version: VOICEPRINT_PROFILE_VERSION,
            embedding: unit_embedding(2.3),
            enroll_self_sim: 0.9,
            sample_frames: 400,
        };
        eng.set_profile(Some(profile));
        eng.verified_score = 0.85;
        eng.has_utterance_score = true;
        eng.prev_gate_open = true;

        let mut loud = [0.0f32; 160];
        for (i, s) in loud.iter_mut().enumerate() {
            *s = 0.2 * (std::f32::consts::TAU * 220.0 * i as f32 / 16_000.0).sin();
        }
        let r = eng.evaluate_16k(&loud, 0.95, -18.0, DEFAULT_VOICEPRINT_THRESHOLD, false);
        assert!(!r.onset_ok, "gate-close edge must clear prior owner score immediately");
        assert!(r.score < 0.0, "expected cleared score < 0.0, got {}", r.score);
    }

    #[test]
    fn reset_utterance_does_not_invalidate_in_flight_enroll_generation() {
        let mut eng = VoiceprintEngine::new();
        let profile = SpeakerVoiceprint {
            version: VOICEPRINT_PROFILE_VERSION,
            embedding: unit_embedding(3.1),
            enroll_self_sim: 0.92,
            sample_frames: 400,
        };
        eng.start_enroll();
        let enroll_gen = eng.enroll_gen;
        let verify_gen = eng.verify_gen;

        eng.reset_utterance();
        assert_eq!(eng.enroll_gen, enroll_gen);
        assert_ne!(eng.verify_gen, verify_gen);

        let verify_gen_2 = eng.verify_gen;
        eng.set_profile(Some(profile));
        assert_eq!(eng.enroll_gen, enroll_gen);
        assert_ne!(eng.verify_gen, verify_gen_2);

        eng.cancel_enroll();
        assert_ne!(eng.enroll_gen, enroll_gen);
    }

    #[test]
    fn effective_onset_threshold_early_probe_is_stricter_than_400ms() {
        let early = effective_onset_threshold(DEFAULT_VOICEPRINT_THRESHOLD, 3_840); // 0.24 s
        let mid_early = effective_onset_threshold(DEFAULT_VOICEPRINT_THRESHOLD, 5_120); // 0.32 s
        let at_400ms = effective_onset_threshold(DEFAULT_VOICEPRINT_THRESHOLD, 6_400); // 0.40 s
        let full = effective_onset_threshold(DEFAULT_VOICEPRINT_THRESHOLD, 14_400); // 0.90 s
        assert!(
            (early - (DEFAULT_VOICEPRINT_THRESHOLD * 0.99)).abs() < 1e-5,
            "expected 0.24s threshold ~0.4554, got {early}"
        );
        assert!(
            (mid_early - (DEFAULT_VOICEPRINT_THRESHOLD * 0.97)).abs() < 1e-5,
            "expected 0.32s threshold ~0.4462, got {mid_early}"
        );
        assert!(
            (at_400ms - (DEFAULT_VOICEPRINT_THRESHOLD * 0.95)).abs() < 1e-5,
            "expected 0.40s threshold ~0.4370, got {at_400ms}"
        );
        assert!(
            early > mid_early && mid_early > at_400ms && early < full,
            "expected early={early} > mid_early={mid_early} > at_400ms={at_400ms}, early < full={full}"
        );
        assert_eq!(
            effective_onset_threshold(VOICEPRINT_MIN_THRESHOLD, 1_600),
            VOICEPRINT_MIN_THRESHOLD
        );
    }

    #[test]
    fn pre_voiced_recovery_prepends_energetic_onset_frames() {
        let mut eng = VoiceprintEngine::new();
        let profile = SpeakerVoiceprint {
            version: VOICEPRINT_PROFILE_VERSION,
            embedding: unit_embedding(4.2),
            enroll_self_sim: 0.9,
            sample_frames: 400,
        };
        eng.set_profile(Some(profile));
        let mut energetic = [0.0f32; 160];
        for (i, s) in energetic.iter_mut().enumerate() {
            *s = 0.08 * (std::f32::consts::TAU * 180.0 * i as f32 / 16_000.0).sin();
        }
        // Simulate 8 ramping onset frames (vad_prob >= 0.15) arriving before VAD crosses 0.30; capped at PRE_VOICED_CAP_FRAMES (6).
        for _ in 0..8 {
            let _ = eng.evaluate_16k(&energetic, 0.18, -25.0, DEFAULT_VOICEPRINT_THRESHOLD, false);
        }
        let _ = eng.evaluate_16k(&energetic, 0.90, -25.0, DEFAULT_VOICEPRINT_THRESHOLD, false);
        assert_eq!(
            eng.speech_ring.len(),
            (PRE_VOICED_CAP_FRAMES + 1) * 160,
            "expected 6 capped pre-voiced frames + 1 voiced frame (1120 samples)"
        );

        // Silence before voiced frame must clear pre_voiced buffer
        eng.reset_utterance();
        for _ in 0..3 {
            let _ = eng.evaluate_16k(&energetic, 0.18, -25.0, DEFAULT_VOICEPRINT_THRESHOLD, false);
        }
        let _ = eng.evaluate_16k(&[0.0; 160], 0.0, -90.0, DEFAULT_VOICEPRINT_THRESHOLD, false);
        let _ = eng.evaluate_16k(&energetic, 0.90, -25.0, DEFAULT_VOICEPRINT_THRESHOLD, false);
        assert_eq!(
            eng.speech_ring.len(),
            160,
            "quiet frame must clear buffered pre-voiced frames"
        );
    }

    #[test]
    fn pre_voiced_rejects_idle_room_noise_and_only_captures_onset_ramp() {
        let mut eng = VoiceprintEngine::new();
        let profile = SpeakerVoiceprint {
            version: VOICEPRINT_PROFILE_VERSION,
            embedding: unit_embedding(4.7),
            enroll_self_sim: 0.9,
            sample_frames: 400,
        };
        eng.set_profile(Some(profile));
        // -46 dBFS room/fan noise (~0.005 RMS, well above 2.5e-4) with low idle VAD probability
        let mut noise = [0.0f32; 160];
        let mut seed = 0xCAFE_BABEu32;
        for s in &mut noise {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let u = ((seed >> 8) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0;
            *s = u * 0.0087;
        }
        for _ in 0..30 {
            let _ = eng.evaluate_16k(&noise, 0.02, -46.0, DEFAULT_VOICEPRINT_THRESHOLD, false);
        }
        assert!(eng.pre_voiced.is_empty(), "idle room noise must not populate pre_voiced");
        let mut voiced = [0.0f32; 160];
        for (i, s) in voiced.iter_mut().enumerate() {
            *s = 0.08 * (std::f32::consts::TAU * 180.0 * i as f32 / 16_000.0).sin();
        }
        // Energetic speech onset (> 3x ambient noise floor) during Silero 32 ms chunk warmup
        // is captured up to PRE_VOICED_CAP_FRAMES (6 frames).
        for _ in 0..8 {
            let _ = eng.evaluate_16k(&voiced, 0.02, -25.0, DEFAULT_VOICEPRINT_THRESHOLD, false);
        }
        assert_eq!(
            eng.pre_voiced.len(),
            PRE_VOICED_CAP_FRAMES,
            "energetic onset burst during VAD warmup should fill up to 6 pre_voiced frames"
        );
        let _ = eng.evaluate_16k(&voiced, 0.90, -25.0, DEFAULT_VOICEPRINT_THRESHOLD, false);
        assert_eq!(
            eng.speech_ring.len(),
            (PRE_VOICED_CAP_FRAMES + 1) * 160,
            "expected 6 burst pre_voiced frames + 1 voiced frame"
        );
    }

    #[test]
    fn trim_quiet_edges_strips_leading_and_trailing_room_noise_gain_invariantly() {
        let make_clip = |scale: f32| {
            let mut pcm = Vec::with_capacity(80 * 160);
            let mut seed = 0x1234_5678u32;
            let mut push_noise = |dst: &mut Vec<f32>, frames: usize| {
                for _ in 0..frames * 160 {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let u = ((seed >> 8) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0;
                    dst.push(u * 0.005 * scale);
                }
            };
            push_noise(&mut pcm, 15);
            for i in 0..40 * 160 {
                let s = 0.12 * (std::f32::consts::TAU * 180.0 * i as f32 / 16_000.0).sin();
                pcm.push(s * scale);
            }
            push_noise(&mut pcm, 15);
            pcm
        };

        let loud = make_clip(1.0);
        let quiet = make_clip(10.0f32.powf(-24.0 / 20.0));
        let t_loud = trim_quiet_edges(&loud);
        let t_quiet = trim_quiet_edges(&quiet);
        assert_eq!(t_loud.len(), 40 * 160, "expected exact 40 active frames after trim at 0 dB");
        assert_eq!(t_quiet.len(), 40 * 160, "expected exact 40 active frames after trim at -24 dB");

        // Never shrinks below SHORT_FLUSH_MIN_SAMPLES (120 ms)
        let short_clip = make_clip(1.0);
        let tiny = trim_quiet_edges(&short_clip[..SHORT_FLUSH_MIN_SAMPLES]);
        assert_eq!(tiny.len(), SHORT_FLUSH_MIN_SAMPLES);
    }

    #[test]
    fn early_onset_dispatches_at_240ms_and_retries_every_40ms() {
        let mut eng = VoiceprintEngine::new_sync();
        let profile = SpeakerVoiceprint {
            version: VOICEPRINT_PROFILE_VERSION,
            embedding: unit_embedding(5.3),
            enroll_self_sim: 0.9,
            sample_frames: 400,
        };
        eng.set_profile(Some(profile));
        let mut frame = [0.0f32; 160];
        for (i, s) in frame.iter_mut().enumerate() {
            *s = 0.15 * (std::f32::consts::TAU * 160.0 * i as f32 / 16_000.0).sin();
        }
        for i in 1..=23 {
            let r = eng.evaluate_16k(&frame, 0.90, -20.0, DEFAULT_VOICEPRINT_THRESHOLD, false);
            assert!(r.score < 0.0, "frame {i} should not dispatch before 240ms");
        }
        let r24 = eng.evaluate_16k(&frame, 0.90, -20.0, DEFAULT_VOICEPRINT_THRESHOLD, false);
        assert!(r24.score >= 0.0, "expected first verify score on frame 24 (240ms)");
        assert_eq!(eng.frames_since_dispatch, 0);

        for i in 1..=3 {
            let _ = eng.evaluate_16k(&frame, 0.90, -20.0, DEFAULT_VOICEPRINT_THRESHOLD, false);
            assert_eq!(eng.frames_since_dispatch, i);
        }
        let _ = eng.evaluate_16k(&frame, 0.90, -20.0, DEFAULT_VOICEPRINT_THRESHOLD, false);
        assert_eq!(
            eng.frames_since_dispatch, 0,
            "expected onset retry dispatch after 4 frames (40ms)"
        );
    }

    #[test]
    fn stale_generation_does_not_block_new_utterance_dispatch() {
        let mut eng = VoiceprintEngine::new();
        let profile = SpeakerVoiceprint {
            version: VOICEPRINT_PROFILE_VERSION,
            embedding: unit_embedding(6.4),
            enroll_self_sim: 0.9,
            sample_frames: 400,
        };
        eng.set_profile(Some(profile));
        // Simulate an in-flight verify from the previous utterance
        eng.in_flight_verify = 1;
        eng.in_flight_gen = Some(eng.verify_gen);
        eng.reset_utterance();
        assert_eq!(eng.latest_verify_gen.load(Ordering::Acquire), eng.verify_gen);

        let mut frame = [0.0f32; 160];
        for (i, s) in frame.iter_mut().enumerate() {
            *s = 0.15 * (std::f32::consts::TAU * 160.0 * i as f32 / 16_000.0).sin();
        }
        for _ in 0..24 {
            let _ = eng.evaluate_16k(&frame, 0.90, -20.0, DEFAULT_VOICEPRINT_THRESHOLD, false);
        }
        assert!(
            eng.in_flight_verify >= 2 && eng.in_flight_gen == Some(eng.verify_gen),
            "stale in-flight job must not block dispatching the new utterance"
        );
        drop(eng);
    }

    #[test]
    fn pending_end_flush_waits_for_in_flight_job_and_is_not_cancelled_at_300ms() {
        let mut eng = VoiceprintEngine::new();
        let profile = SpeakerVoiceprint {
            version: VOICEPRINT_PROFILE_VERSION,
            embedding: unit_embedding(6.9),
            enroll_self_sim: 0.9,
            sample_frames: 400,
        };
        eng.set_profile(Some(profile));
        // Build a synthetic in-flight state at 240 ms without involving the worker thread.
        eng.req_tx = None;
        eng.res_rx = None;
        let mut frame = [0.0f32; 160];
        for (i, s) in frame.iter_mut().enumerate() {
            *s = 0.15 * (std::f32::consts::TAU * 160.0 * i as f32 / 16_000.0).sin();
        }
        for _ in 0..30 {
            let _ = eng.evaluate_16k(&frame, 0.90, -20.0, DEFAULT_VOICEPRINT_THRESHOLD, false);
        }
        let gen_before = eng.verify_gen;
        eng.in_flight_verify = 1;
        eng.in_flight_gen = Some(gen_before);
        eng.last_dispatched_samples = 24 * 160; // speech grew to 30 frames while job #1 stayed in flight

        // Feed 35 quiet frames (350 ms > old 20-frame flush cap & old 30-frame reset cap).
        for i in 1..=35 {
            let r = eng.evaluate_16k(&[0.0; 160], 0.05, -80.0, DEFAULT_VOICEPRINT_THRESHOLD, false);
            assert_eq!(eng.verify_gen, gen_before, "quiet frame {i} must not cancel pending job");
            assert!(r.pending, "expected pending=true on quiet frame {i}");
        }
        assert!(eng.pending_end_flush, "end flush must remain queued past non_voiced_frames=20");

        // Now simulate job #1 completing with a sub-threshold score; engine must dispatch end-flush immediately.
        eng.in_flight_verify = 0;
        eng.in_flight_gen = None;
        eng.apply_verify_result(Some(0.30), 24 * 160, None, DEFAULT_VOICEPRINT_THRESHOLD, false);
        let (tx, rx) = mpsc::channel();
        eng.req_tx = Some(tx);
        let r_after = eng.evaluate_16k(&[0.0; 160], 0.05, -80.0, DEFAULT_VOICEPRINT_THRESHOLD, false);
        assert!(r_after.pending);
        assert!(
            matches!(rx.try_recv(), Ok(WorkerReq::Verify { generation, win_samples, .. }) if generation == gen_before && win_samples == 30 * 160),
            "expected queued end-flush Verify job with full 30-frame slice after prior in-flight job completed"
        );
    }

    #[test]
    fn recent_owner_continuity_helps_followup_short_phrase_and_clears_on_impostor() {
        let mut eng = VoiceprintEngine::new();
        let profile = SpeakerVoiceprint {
            version: VOICEPRINT_PROFILE_VERSION,
            embedding: unit_embedding(7.1),
            enroll_self_sim: 0.9,
            sample_frames: 400,
        };
        eng.set_profile(Some(profile));
        let mut frame = [0.0f32; 160];
        for (i, s) in frame.iter_mut().enumerate() {
            *s = 0.15 * (std::f32::consts::TAU * 160.0 * i as f32 / 16_000.0).sin();
        }
        // Strong owner match sets recent_owner_ttl_frames
        eng.has_utterance_score = true;
        eng.verified_score = 0.72;
        eng.verified_samples = 16_000;
        let r_owner = eng.evaluate_16k(&frame, 0.90, -20.0, DEFAULT_VOICEPRINT_THRESHOLD, true);
        assert!(r_owner.hold_ok);
        assert_eq!(eng.recent_owner_ttl_frames, RECENT_OWNER_TTL_FRAMES);

        // Gate closes -> utterance resets, but recent_owner_ttl_frames survives.
        let _ = eng.evaluate_16k(&[0.0; 160], 0.05, -80.0, DEFAULT_VOICEPRINT_THRESHOLD, false);
        assert!(eng.recent_owner_ttl_frames > 0);

        // Short 0.40s ended follow-up: ended base_eff = 0.322, continuity bonus ~0.022 -> 0.31 passes on 5th quiet frame.
        eng.speech_ring = vec![0.1; 6_400];
        eng.last_dispatched_samples = 6_400;
        eng.has_utterance_score = true;
        eng.verified_score = 0.31;
        eng.verified_samples = 6_400;
        let mut r_short_end =
            eng.evaluate_16k(&[0.0; 160], 0.05, -80.0, DEFAULT_VOICEPRINT_THRESHOLD, false);
        assert!(!r_short_end.onset_ok, "live 0.40s at 0.31 must wait until end-flush confirms pause");
        for _ in 1..SHORT_END_NON_VOICED_FRAMES {
            r_short_end =
                eng.evaluate_16k(&[0.0; 160], 0.05, -80.0, DEFAULT_VOICEPRINT_THRESHOLD, false);
        }
        assert!(r_short_end.onset_ok, "expected continuity bonus to pass 0.31 ended short follow-up");

        // 0.90s live follow-up receives zero continuity bonus (base_eff = 0.460 -> 0.44 stays gated).
        eng.reset_utterance();
        eng.speech_ring = vec![0.1; 14_400];
        eng.last_dispatched_samples = 14_400;
        eng.has_utterance_score = true;
        eng.verified_score = 0.44;
        eng.verified_samples = 14_400;
        let r_long = eng.evaluate_16k(&frame, 0.90, -20.0, DEFAULT_VOICEPRINT_THRESHOLD, false);
        assert!(!r_long.onset_ok, "0.90s follow-up must not receive continuity bonus");
        assert!(eng.recent_owner_ttl_frames > 0, "borderline 0.44 >= 0.380 should not clear TTL");

        // Low-scoring impostor (>= 0.40s, score < (effective_ended_threshold - 0.08).max(0.22) = 0.242) immediately clears TTL.
        eng.reset_utterance();
        eng.speech_ring = vec![0.1; 6_400];
        eng.last_dispatched_samples = 6_400;
        eng.has_utterance_score = true;
        eng.verified_score = 0.20;
        eng.verified_samples = 6_400;
        let r_imp = eng.evaluate_16k(&frame, 0.90, -20.0, DEFAULT_VOICEPRINT_THRESHOLD, false);
        assert!(!r_imp.onset_ok);
        assert_eq!(eng.recent_owner_ttl_frames, 0, "impostor must clear recent_owner_ttl_frames immediately");
    }

    #[test]
    fn short_utterance_160ms_flushes_verification_on_speech_end() {
        let mut eng = VoiceprintEngine::new_sync();
        let profile = SpeakerVoiceprint {
            version: VOICEPRINT_PROFILE_VERSION,
            embedding: unit_embedding(7.5),
            enroll_self_sim: 0.9,
            sample_frames: 400,
        };
        eng.set_profile(Some(profile));
        let mut frame = [0.0f32; 160];
        for (i, s) in frame.iter_mut().enumerate() {
            *s = 0.15 * (std::f32::consts::TAU * 160.0 * i as f32 / 16_000.0).sin();
        }
        // 16 voiced frames (160 ms) < 24-frame fast onset probe: must not dispatch prematurely
        for i in 1..=16 {
            let r = eng.evaluate_16k(&frame, 0.90, -20.0, DEFAULT_VOICEPRINT_THRESHOLD, false);
            assert!(r.score < 0.0, "frame {i} should not dispatch before speech ends");
        }
        // First 4 trailing quiet frames wait for SHORT_END_NON_VOICED_FRAMES (50 ms)
        for i in 1..SHORT_END_NON_VOICED_FRAMES {
            let r = eng.evaluate_16k(&[0.0; 160], 0.05, -80.0, DEFAULT_VOICEPRINT_THRESHOLD, false);
            assert!(r.score < 0.0, "quiet frame {i} should not flush before 50ms pause");
        }
        let r_flush = eng.evaluate_16k(&[0.0; 160], 0.05, -80.0, DEFAULT_VOICEPRINT_THRESHOLD, false);
        assert!(
            r_flush.score >= 0.0,
            "expected short 160ms utterance to flush verification after 5 quiet frames, got {}",
            r_flush.score
        );
    }

    #[test]
    fn effective_ended_threshold_covers_short_phrases_safely() {
        let e_120 = effective_ended_threshold(DEFAULT_VOICEPRINT_THRESHOLD, 1_920); // 0.12 s
        let e_200 = effective_ended_threshold(DEFAULT_VOICEPRINT_THRESHOLD, 3_200); // 0.20 s
        let e_280 = effective_ended_threshold(DEFAULT_VOICEPRINT_THRESHOLD, 4_480); // 0.28 s
        let e_400 = effective_ended_threshold(DEFAULT_VOICEPRINT_THRESHOLD, 6_400); // 0.40 s
        let e_650 = effective_ended_threshold(DEFAULT_VOICEPRINT_THRESHOLD, 10_400); // 0.65 s
        let e_900 = effective_ended_threshold(DEFAULT_VOICEPRINT_THRESHOLD, 14_400); // 0.90 s
        assert!((e_120 - (DEFAULT_VOICEPRINT_THRESHOLD * 0.78)).abs() < 1e-5);
        assert!((e_200 - (DEFAULT_VOICEPRINT_THRESHOLD * 0.72)).abs() < 1e-5);
        assert!((e_280 - (DEFAULT_VOICEPRINT_THRESHOLD * 0.66)).abs() < 1e-5);
        assert!((e_400 - (DEFAULT_VOICEPRINT_THRESHOLD * 0.70)).abs() < 1e-5);
        assert!((e_650 - (DEFAULT_VOICEPRINT_THRESHOLD * 0.85)).abs() < 1e-5);
        assert!((e_900 - DEFAULT_VOICEPRINT_THRESHOLD).abs() < 1e-5);
        assert!(
            e_400 < effective_onset_threshold(DEFAULT_VOICEPRINT_THRESHOLD, 6_400),
            "ended 0.40s threshold must stay looser than live sequential-peeking onset threshold"
        );
        assert_eq!(
            effective_ended_threshold(VOICEPRINT_MIN_THRESHOLD, 1_920),
            VOICEPRINT_MIN_THRESHOLD
        );
    }

    #[test]
    fn ended_240ms_utterance_re_evaluates_with_ended_threshold() {
        let mut eng = VoiceprintEngine::new();
        let profile = SpeakerVoiceprint {
            version: VOICEPRINT_PROFILE_VERSION,
            embedding: unit_embedding(8.6),
            enroll_self_sim: 0.9,
            sample_frames: 400,
        };
        eng.set_profile(Some(profile));
        eng.speech_ring = vec![0.1; 3_840];
        eng.has_utterance_score = true;
        eng.verified_score = 0.34;
        eng.verified_samples = 3_840;
        eng.last_dispatched_samples = 3_840;

        let mut voiced = [0.0f32; 160];
        for (i, s) in voiced.iter_mut().enumerate() {
            *s = 0.15 * (std::f32::consts::TAU * 160.0 * i as f32 / 16_000.0).sin();
        }
        // While ongoing speech continues, live 0.24s requires 0.4416 -> 0.34 stays gated
        let r_live = eng.evaluate_16k(&voiced, 0.90, -20.0, DEFAULT_VOICEPRINT_THRESHOLD, false);
        assert!(!r_live.onset_ok);
        // Set exact length back to match last_dispatched_samples (no new audio to re-infer)
        eng.speech_ring.truncate(3_840);
        eng.last_dispatched_samples = 3_840;
        eng.verified_score = 0.34;
        eng.verified_samples = 3_840;

        // Ended 0.24s requires 0.3174 -> 0.34 opens on the 5th quiet frame (SHORT_END_NON_VOICED_FRAMES)
        let mut r_end = r_live;
        for _ in 0..SHORT_END_NON_VOICED_FRAMES {
            r_end = eng.evaluate_16k(&[0.0; 160], 0.05, -80.0, DEFAULT_VOICEPRINT_THRESHOLD, false);
        }
        assert!(
            r_end.onset_ok,
            "once 0.24s utterance ends, 0.34 >= 0.3174 ended threshold must open gate"
        );
    }

    #[test]
    fn tile_short_pcm_for_cam_tiles_only_sub_710ms_whole_copies() {
        use std::borrow::Cow;

        let tiny = vec![0.5f32; 319];
        assert!(matches!(tile_short_pcm_for_cam(&tiny), Cow::Borrowed(_)));

        let s_240 = vec![1.0f32; 3_840];
        let t_240 = tile_short_pcm_for_cam(&s_240);
        assert!(matches!(t_240, Cow::Owned(_)));
        assert_eq!(t_240.len(), 14_880); // 4x whole copies with 3x160 crossfade overlap
        assert!(t_240.iter().all(|&v| (v - 1.0).abs() < 1e-5));

        let s_400 = vec![1.0f32; 6_400];
        let t_400 = tile_short_pcm_for_cam(&s_400);
        assert!(matches!(t_400, Cow::Owned(_)));
        assert_eq!(t_400.len(), 18_880); // 3x whole copies with 2x160 overlap

        let s_600 = vec![1.0f32; 9_600];
        let t_600 = tile_short_pcm_for_cam(&s_600);
        assert!(matches!(t_600, Cow::Owned(_)));
        assert_eq!(t_600.len(), 19_040); // 2x whole copies with 1x160 overlap

        let s_700 = vec![1.0f32; 11_200];
        let t_700 = tile_short_pcm_for_cam(&s_700);
        assert!(matches!(t_700, Cow::Owned(_)));
        assert_eq!(t_700.len(), 22_240); // 2x whole copies <= 22_400

        for untouched_len in [11_360usize, 12_000, 16_000] {
            let s = vec![0.25f32; untouched_len];
            assert!(
                matches!(tile_short_pcm_for_cam(&s), Cow::Borrowed(_)),
                "len {untouched_len} must stay borrowed untouched"
            );
        }
    }

    #[cfg(test)]
    fn read_wav_16k_mono(path: &str) -> Vec<f32> {
        let bytes = std::fs::read(path).expect("read wav");
        assert_eq!(&bytes[0..4], b"RIFF");
        assert_eq!(&bytes[8..12], b"WAVE");
        let mut pos = 12usize;
        let mut sr = 0u32;
        let mut ch = 0u16;
        let mut bps = 0u16;
        while pos + 8 <= bytes.len() {
            let id = &bytes[pos..pos + 4];
            let sz = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
            let body = &bytes[pos + 8..(pos + 8 + sz).min(bytes.len())];
            if id == b"fmt " {
                ch = u16::from_le_bytes([body[2], body[3]]);
                sr = u32::from_le_bytes(body[4..8].try_into().unwrap());
                bps = u16::from_le_bytes([body[14], body[15]]);
            } else if id == b"data" {
                assert_eq!(sr, 16_000);
                assert_eq!(ch, 1);
                assert_eq!(bps, 16);
                let (chunks, _) = body.as_chunks::<2>();
                return chunks
                    .iter()
                    .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0)
                    .collect();
            }
            pos += 8 + sz + (sz & 1);
        }
        panic!("no data chunk in {path}");
    }

    fn upsample_16k_to_48k(pcm_16k: &[f32]) -> Vec<f32> {
        let mut out = Vec::with_capacity(pcm_16k.len() * 3);
        for i in 0..pcm_16k.len() {
            let a = pcm_16k[i];
            let b = pcm_16k.get(i + 1).copied().unwrap_or(a);
            out.push(a);
            out.push(a + (b - a) * (1.0 / 3.0));
            out.push(a + (b - a) * (2.0 / 3.0));
        }
        out
    }

    #[test]
    #[ignore = "requires downloaded Chinese/English speaker WAVs in /tmp/vp_research"]
    fn real_chinese_tx_pipeline_voiceprint_discriminates_speakers() {
        use crate::denoise::DeepFilterStrength;
        use crate::diagnostics::AtomicAudioDiagnostics;
        use crate::tx_pipeline::{TransmitMode, TxConfig, TxPipeline};
        use crate::vad::VadGateReason;
        use crate::FRAME_SAMPLES_10MS;

        let single_enrolls = [
            ("fangjun", "/tmp/vp_research/fangjun-sr-2.wav"),
            ("leijun", "/tmp/vp_research/leijun-sr-1.wav"),
            ("liudehua", "/tmp/vp_research/liudehua-sr-2.wav"),
            ("cn1", "/tmp/vp_research/3d/speaker1_a_cn_16k.wav"),
            ("en1", "/tmp/vp_research/3d/speaker1_a_en_16k.wav"),
        ];
        let test_files = [
            ("fangjun", "/tmp/vp_research/fangjun-test-sr-1.wav"),
            ("fangjun", "/tmp/vp_research/fangjun-test-sr-2.wav"),
            ("leijun", "/tmp/vp_research/leijun-test-sr-1.wav"),
            ("leijun", "/tmp/vp_research/leijun-test-sr-2.wav"),
            ("leijun", "/tmp/vp_research/leijun-test-sr-3.wav"),
            ("liudehua", "/tmp/vp_research/liudehua-test-sr-1.wav"),
            ("liudehua", "/tmp/vp_research/liudehua-test-sr-2.wav"),
            ("cn1", "/tmp/vp_research/3d/speaker1_b_cn_16k.wav"),
            ("cn2", "/tmp/vp_research/3d/speaker2_a_cn_16k.wav"),
            ("en1", "/tmp/vp_research/3d/speaker1_b_en_16k.wav"),
            ("en2", "/tmp/vp_research/3d/speaker2_a_en_16k.wav"),
        ];

        let mut enrolled_profiles = Vec::new();
        for (owner, enroll_path) in single_enrolls {
            let enroll_cfg = TxConfig {
                transmit_mode: TransmitMode::Vad,
                denoise_strength: DeepFilterStrength::Balanced18dB,
                enable_hpf: true,
                enable_agc2: true,
                vad_min_db: -60.0,
                voiceprint_enabled: true,
                voiceprint_threshold: DEFAULT_VOICEPRINT_THRESHOLD,
                speaker_profile: None,
                ..TxConfig::default()
            };
            let mut tx = TxPipeline::new(enroll_cfg).unwrap();
            tx.set_voiceprint_sync_mode(true);
            let diag = AtomicAudioDiagnostics::new();
            tx.start_voiceprint_enroll();

            let single_pcm_48k = upsample_16k_to_48k(&read_wav_16k_mono(enroll_path));
            let mut profile = None;
            'enroll: for _pass in 0..4 {
                for frame in single_pcm_48k.as_chunks::<FRAME_SAMPLES_10MS>().0 {
                    assert!(
                        tx.process_capture_10ms(frame, false, false, Some(&diag))
                            .is_none()
                    );
                    if let Some(p) = tx.take_completed_voiceprint() {
                        profile = Some(p);
                        break 'enroll;
                    }
                }
            }
            let profile = profile.unwrap_or_else(|| panic!("enrollment failed for {owner}"));
            println!(
                "\n=== Enrolled {owner} from {enroll_path} (frames={}, self_sim={:.3}) ===",
                profile.sample_frames, profile.enroll_self_sim
            );
            assert!(profile.is_valid());
            enrolled_profiles.push((owner, profile));
        }

        let loaded_tests: Vec<(&str, &str, Vec<f32>)> = test_files
            .iter()
            .map(|&(spk, test_path)| {
                let pcm_48k = upsample_16k_to_48k(&read_wav_16k_mono(test_path));
                (spk, test_path, pcm_48k)
            })
            .collect();

        let scenarios = [
            ("Clean (Bal18)", DeepFilterStrength::Balanced18dB, 0.0f32),
            ("Quiet -24dB (Bal18)", DeepFilterStrength::Balanced18dB, -24.0f32),
            ("Mismatched DF3 (Bal18->Max)", DeepFilterStrength::Max, 0.0f32),
        ];

        for (sc_name, df_strength, gain_db) in scenarios {
            println!("\n--- Scenario: {sc_name} (threshold={DEFAULT_VOICEPRINT_THRESHOLD:.2}) ---");
            let gain = 10.0f32.powf(gain_db / 20.0);
            let owner_results: Vec<(Vec<String>, Option<String>)> = std::thread::scope(|s| {
                let handles: Vec<_> = enrolled_profiles
                    .iter()
                    .map(|&(owner, profile)| {
                        let loaded_tests = &loaded_tests;
                        s.spawn(move || {
                            let mut lines = Vec::with_capacity(loaded_tests.len());
                            let mut first_failure = None;
                            for (spk, test_path, raw_pcm_48k) in loaded_tests {
                                let eval_cfg = TxConfig {
                                    transmit_mode: TransmitMode::Vad,
                                    denoise_strength: df_strength,
                                    enable_hpf: true,
                                    enable_agc2: true,
                                    vad_min_db: -60.0,
                                    voiceprint_enabled: true,
                                    voiceprint_threshold: DEFAULT_VOICEPRINT_THRESHOLD,
                                    speaker_profile: Some(profile),
                                    ..TxConfig::default()
                                };
                                let mut eval_tx = TxPipeline::new(eval_cfg).unwrap();
                                eval_tx.set_voiceprint_sync_mode(true);
                                let eval_diag = AtomicAudioDiagnostics::new();
                                let pcm_48k: Vec<f32> = raw_pcm_48k
                                    .iter()
                                    .map(|&sample| (sample * gain).clamp(-0.99, 0.99))
                                    .collect();
                                let mut emitted = 0usize;
                                let mut max_score = -1.0f32;
                                let mut saw_vp_block = false;
                                for frame in pcm_48k.as_chunks::<FRAME_SAMPLES_10MS>().0 {
                                    if eval_tx
                                        .process_capture_10ms(frame, false, false, Some(&eval_diag))
                                        .is_some()
                                    {
                                        emitted += 1;
                                        while eval_tx.take_pending_packet().is_some() {
                                            emitted += 1;
                                        }
                                    }
                                    let snap = eval_diag.snapshot();
                                    max_score = max_score.max(snap.voiceprint_score);
                                    if snap.vad_gate_reason == VadGateReason::BlockedByVoiceprint as u8
                                    {
                                        saw_vp_block = true;
                                    }
                                }
                                let short = test_path.rsplit('/').next().unwrap_or(test_path);
                                lines.push(format!(
                                    "  owner={owner:<8} test={short:<24} (true={spk:<8}): emitted={emitted:3} pkts, max_score={max_score:.3}, blocked={saw_vp_block}"
                                ));
                                if first_failure.is_none() {
                                    if *spk == owner {
                                        if emitted == 0 {
                                            first_failure = Some(format!(
                                                "[{sc_name}] enrolled owner {owner} was rejected on {test_path} (max_score={max_score:.3})"
                                            ));
                                        }
                                    } else if emitted != 0 {
                                        first_failure = Some(format!(
                                            "[{sc_name}] impostor {spk} leaked {emitted} pkts against {owner} on {test_path} (max_score={max_score:.3})"
                                        ));
                                    }
                                }
                            }
                            (lines, first_failure)
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| h.join().expect("owner eval thread panicked"))
                    .collect()
            });

            let mut failures = Vec::new();
            for (lines, failure) in owner_results {
                for line in lines {
                    println!("{line}");
                }
                if let Some(msg) = failure {
                    failures.push(msg);
                }
            }
            assert!(
                failures.is_empty(),
                "scenario {sc_name} failures:\n{}",
                failures.join("\n")
            );
        }
    }
}
