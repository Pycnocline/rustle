use std::sync::mpsc::{self, Receiver, Sender};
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
/// Pre-roll floor (10 ms frames) kept while voiceprint gating is active (`400 ms` < 480 ms jitter cap).
pub const VOICEPRINT_PREROLL_FLOOR_FRAMES: usize = 40;

const MIN_VALID_ENROLL_FRAMES: u32 = 100;
const QUIET_RESET_FRAMES: u32 = 30; // 300 ms
const MAX_ENROLL_PCM_SAMPLES: usize = 96_000; // 6.0 s @ 16 kHz
const MAX_SPEECH_RING_SAMPLES: usize = 40_000; // 2.5 s @ 16 kHz
const ONSET_MIN_SAMPLES: usize = VOICEPRINT_ONSET_MIN_FRAMES * 160;
const ONSET_RETRY_INTERVAL_FRAMES: u32 = 10;
const TAKEOVER_MIN_RING_SAMPLES: usize = 90 * 160; // 0.90 s
const TAKEOVER_SHORT_SAMPLES: usize = 60 * 160; // 0.60 s
const HOLD_INTERVAL_FRAMES: u32 = 30; // 300 ms
const HOLD_MIN_RING_SAMPLES: usize = 48 * 160; // 0.48 s
const HOLD_WINDOW_SAMPLES: usize = 28_800; // 1.80 s
const HOLD_SHORT_WINDOW_SAMPLES: usize = 12_800; // 0.80 s
const MIN_ENROLL_PCM_FALLBACK: usize = 16_000; // 1.0 s
const MULTIVIEW_MIN_PCM: usize = 48_000; // 3.0 s

const AUTOCORR_WIN: usize = 320; // 20 ms @ 16 kHz
const AUTOCORR_MIN_LAG: usize = 40; // ~400 Hz
const AUTOCORR_MAX_LAG: usize = 228; // ~70 Hz

/// Computes the duration-aware onset verification threshold.
/// Short `0.40 s` onset slices have slightly lower cosine similarity than full `>=1.0 s` windows,
/// so the threshold smoothly ramps down by up to `0.04` below `1.00 s` without letting short
/// impostor syllables slip through.
#[inline]
pub fn effective_onset_threshold(base_threshold: f32, active_samples: usize) -> f32 {
    let t = base_threshold.clamp(VOICEPRINT_MIN_THRESHOLD, VOICEPRINT_MAX_THRESHOLD);
    let dur_s = active_samples as f32 / 16_000.0;
    let short_frac = ((1.00 - dur_s) / (1.00 - 0.40)).clamp(0.0, 1.0);
    (t - 0.04 * short_frac).max(VOICEPRINT_MIN_THRESHOLD)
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
}

enum WorkerReq {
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

fn compute_enroll_profile(
    runner: &mut CamPlusRunner,
    pcm: &[f32],
    sample_frames: u32,
) -> Option<SpeakerVoiceprint> {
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

fn worker_loop(req_rx: Receiver<WorkerReq>, res_tx: Sender<WorkerRes>) {
    let mut runner: Option<CamPlusRunner> = None;
    while let Ok(req) = req_rx.recv() {
        match req {
            WorkerReq::Enroll {
                generation,
                pcm_16k,
                sample_frames,
            } => {
                let r = runner.get_or_insert_with(CamPlusRunner::new);
                let profile = compute_enroll_profile(r, &pcm_16k, sample_frames).map(Box::new);
                if res_tx
                    .send(WorkerRes::EnrollDone {
                        generation,
                        profile,
                    })
                    .is_err()
                {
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
                let r = runner.get_or_insert_with(CamPlusRunner::new);
                let full_sim = r
                    .embed_16k(&pcm_16k)
                    .map(|emb| profile.cosine_similarity(&emb));
                let short_sim = short_pcm_16k.and_then(|slice| {
                    r.embed_16k(&slice)
                        .map(|emb| profile.cosine_similarity(&emb))
                });
                if res_tx
                    .send(WorkerRes::VerifyDone {
                        generation,
                        full_sim,
                        win_samples,
                        short_sim,
                        short_thresh,
                        is_hold,
                    })
                    .is_err()
                {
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
    prev_gate_open: bool,
    in_flight_verify: usize,
    // Enrollment state
    enrolling: bool,
    enroll_computing: bool,
    enroll_count: u32,
    enroll_pcm: Vec<f32>,
    tonality_buf: [f32; AUTOCORR_WIN],
    tonality_dc: [f32; AUTOCORR_WIN],
    // Utterance verification state
    speech_ring: Vec<f32>,
    quiet_frames: u32,
    frames_since_dispatch: u32,
    has_utterance_score: bool,
    verified_score: f32,
    verified_samples: usize,
    hold_short_failed: bool,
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
        let worker = thread::Builder::new()
            .name("rustle-vp".to_owned())
            .spawn(move || worker_loop(req_rx, res_tx))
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
            prev_gate_open: false,
            in_flight_verify: 0,
            enrolling: false,
            enroll_computing: false,
            enroll_count: 0,
            enroll_pcm: Vec::with_capacity(MAX_ENROLL_PCM_SAMPLES),
            tonality_buf: [0.0; AUTOCORR_WIN],
            tonality_dc: [0.0; AUTOCORR_WIN],
            speech_ring: Vec::with_capacity(MAX_SPEECH_RING_SAMPLES),
            quiet_frames: 0,
            frames_since_dispatch: 0,
            has_utterance_score: false,
            verified_score: -1.0,
            verified_samples: 0,
            hold_short_failed: false,
        }
    }

    #[cfg(test)]
    pub fn new_sync() -> Self {
        let mut eng = Self::new();
        eng.set_sync_mode(true);
        eng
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
        self.reset_utterance();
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
        self.tonality_buf.fill(0.0);
        self.reset_utterance();
    }

    pub fn cancel_enroll(&mut self) {
        self.enrolling = false;
        self.enroll_computing = false;
        self.enroll_count = 0;
        self.enroll_pcm.clear();
        self.tonality_buf.fill(0.0);
        self.enroll_gen = self.enroll_gen.wrapping_add(1);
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
        self.prev_gate_open = false;
        self.speech_ring.clear();
        self.quiet_frames = 0;
        self.frames_since_dispatch = 0;
        self.has_utterance_score = false;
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
                } => {
                    if generation != self.enroll_gen || !self.enrolling {
                        continue;
                    }
                    if let Some(valid) = profile.map(|p| *p).filter(SpeakerVoiceprint::is_valid) {
                        self.enrolling = false;
                        self.enroll_computing = false;
                        self.enroll_pcm.clear();
                        completed = Some(valid);
                    } else {
                        // Retry enrollment seamlessly if audio clip failed to yield a valid embedding.
                        self.enroll_computing = false;
                        self.enroll_count = 0;
                        self.enroll_pcm.clear();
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
                    return Some(valid);
                }
                self.enroll_computing = false;
                self.enroll_count = 0;
                return None;
            }
            if let Some(tx) = &self.req_tx {
                self.enroll_computing = true;
                if tx
                    .send(WorkerReq::Enroll {
                        generation,
                        pcm_16k: pcm_snapshot,
                        sample_frames,
                    })
                    .is_err()
                {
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
            };
        };

        if self.prev_gate_open && !gate_currently_open {
            self.reset_utterance();
        }
        self.prev_gate_open = gate_currently_open;

        if !gate_currently_open && vad_prob < 0.15 {
            self.quiet_frames = self.quiet_frames.saturating_add(1);
            if self.quiet_frames >= QUIET_RESET_FRAMES {
                self.reset_utterance();
            }
        } else {
            self.quiet_frames = 0;
        }

        let (frame_rms, _) = slice_rms_and_zcr(pcm_16k);
        let is_voiced = vad_prob >= 0.30 && clean_rms_db >= -66.0 && frame_rms >= 2.5e-4;
        if is_voiced {
            append_capped(&mut self.speech_ring, pcm_16k, MAX_SPEECH_RING_SAMPLES);
            self.frames_since_dispatch = self.frames_since_dispatch.saturating_add(1);
        }

        let t = threshold.clamp(VOICEPRINT_MIN_THRESHOLD, VOICEPRINT_MAX_THRESHOLD);
        if is_voiced && (self.sync_mode || self.in_flight_verify == 0) {
            if !gate_currently_open {
                let should_dispatch = self.speech_ring.len() >= ONSET_MIN_SAMPLES
                    && (!self.has_utterance_score
                        || self.frames_since_dispatch >= ONSET_RETRY_INTERVAL_FRAMES);
                if should_dispatch {
                    let win_samples = self.speech_ring.len();
                    let cur_eff =
                        effective_onset_threshold(t, self.verified_samples.max(ONSET_MIN_SAMPLES));
                    let short_pcm_16k = if win_samples >= TAKEOVER_MIN_RING_SAMPLES
                        && self.has_utterance_score
                        && self.verified_score < cur_eff
                    {
                        Some(self.speech_ring[win_samples - TAKEOVER_SHORT_SAMPLES..].to_vec())
                    } else {
                        None
                    };
                    let short_thresh =
                        (effective_onset_threshold(t, TAKEOVER_SHORT_SAMPLES) + 0.03).min(0.85);
                    self.frames_since_dispatch = 0;
                    if self.sync_mode {
                        let runner = self.sync_runner.get_or_insert_with(CamPlusRunner::new);
                        let full_sim = runner
                            .embed_16k(&self.speech_ring)
                            .map(|emb| profile.cosine_similarity(&emb));
                        let short_sim = short_pcm_16k.and_then(|slice| {
                            runner
                                .embed_16k(&slice)
                                .map(|emb| profile.cosine_similarity(&emb))
                        });
                        self.apply_verify_result(
                            full_sim,
                            win_samples,
                            short_sim,
                            short_thresh,
                            false,
                        );
                    } else if let Some(tx) = &self.req_tx {
                        let sent = tx
                            .send(WorkerReq::Verify {
                                generation: self.verify_gen,
                                profile: Box::new(profile),
                                pcm_16k: self.speech_ring.clone(),
                                win_samples,
                                short_pcm_16k,
                                short_thresh,
                                is_hold: false,
                            })
                            .is_ok();
                        if sent {
                            self.in_flight_verify = self.in_flight_verify.saturating_add(1);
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
                    let full_sim = runner
                        .embed_16k(hold_slice)
                        .map(|emb| profile.cosine_similarity(&emb));
                    let short_sim = short_pcm_16k.and_then(|slice| {
                        runner
                            .embed_16k(&slice)
                            .map(|emb| profile.cosine_similarity(&emb))
                    });
                    self.apply_verify_result(
                        full_sim,
                        win_samples,
                        short_sim,
                        short_thresh,
                        true,
                    );
                } else if let Some(tx) = &self.req_tx {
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
                    }
                }
            }
        }

        let eff_onset = effective_onset_threshold(t, self.verified_samples.max(ONSET_MIN_SAMPLES));
        let eff_hold =
            (effective_onset_threshold(t, self.verified_samples.max(HOLD_MIN_RING_SAMPLES)) - 0.08)
                .max(0.22);
        let onset_ok = self.has_utterance_score && self.verified_score >= eff_onset;
        let hold_ok =
            !self.has_utterance_score || (!self.hold_short_failed && self.verified_score >= eff_hold);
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
        let mid = effective_onset_threshold(DEFAULT_VOICEPRINT_THRESHOLD, 11_200); // 0.70 s
        let full = effective_onset_threshold(DEFAULT_VOICEPRINT_THRESHOLD, 16_000); // 1.00 s
        let longer = effective_onset_threshold(DEFAULT_VOICEPRINT_THRESHOLD, 40_000); // 2.50 s
        assert!((short - (DEFAULT_VOICEPRINT_THRESHOLD - 0.04)).abs() < 1e-5);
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
