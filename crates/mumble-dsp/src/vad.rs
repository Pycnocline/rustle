use crate::resampler::Decimator3to1;
use crate::silero_v6::SileroVadV6;
use crate::{FRAME_SAMPLES_10MS, VAD_FRAME_SAMPLES};

/// Maximum pre-roll capacity in 10 ms frames (`440 ms`, strictly below `AdaptiveJitterBuffer`'s 24-packet cap).
pub const MAX_PREROLL_FRAMES: usize = 44;
pub const DEFAULT_PREROLL_MS: u32 = 120;
const VP_DEFERRED_QUIET_FRAMES: u32 = 45;
const VP_DEFERRED_QUIET_PENDING_MAX: u32 = 90;
const VP_PREROLL_FREEZE_QUIET_FRAMES: u32 = 6;

/// Why the VAD gate is currently open or blocking speech onset.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VadGateReason {
    #[default]
    Idle = 0,
    Open = 1,
    BlockedByLevel = 2,
    BlockedByVoiceprint = 3,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VadDecision {
    pub is_speech_now: bool,
    pub gate_open: bool,
    pub probability: f32,
    /// True on the exact 10 ms frame where the gate closes (used for Mumble Opus terminator).
    pub is_terminator: bool,
    /// True on the exact 10 ms frame where the gate transitions from closed -> open.
    pub just_opened: bool,
    pub gate_reason: VadGateReason,
}

/// Neural Voice Activity Detector powered by pure-Rust `Silero VAD v6.2`.
/// Downsamples 48 kHz 10 ms mono frames to 16 kHz / 32 ms (`512`-sample + `64`-sample context) chunks
/// and maintains a configurable `0–150 ms` pre-roll ring buffer (expanded up to `440 ms` while
/// neural voiceprint gating is active) to prevent initial syllable clipping.
pub struct SileroVadGate {
    vad: SileroVadV6,
    decimator: Decimator3to1,
    stage_16k: [f32; VAD_FRAME_SAMPLES * 2],
    stage_len: usize,
    decim_scratch: [f32; 160],
    last_prob: f32,
    threshold: f32,
    hangover_frames: u32,
    hangover_remaining: u32,
    prev_open: bool,
    quiet_closed_frames: u32,
    user_preroll_frames: usize,
    voiceprint_preroll_floor: usize,
    preroll_target_frames: usize,
    vp_candidate_frames: usize,
    vp_quiet_frames: u32,
    preroll_frozen: bool,
    preroll: Box<[[f32; FRAME_SAMPLES_10MS]; MAX_PREROLL_FRAMES]>,
    preroll_write: usize,
    preroll_count: usize,
    #[cfg(test)]
    test_prob_override: Option<f32>,
}

impl SileroVadGate {
    pub fn new(threshold: f32, hangover_ms: u32, preroll_ms: u32) -> Self {
        let vad = SileroVadV6::new();
        let user_preroll_frames = preroll_ms_to_frames(preroll_ms);
        Self {
            vad,
            decimator: Decimator3to1::new(),
            stage_16k: [0.0; VAD_FRAME_SAMPLES * 2],
            stage_len: 0,
            decim_scratch: [0.0; 160],
            last_prob: 0.0,
            threshold: threshold.clamp(0.05, 0.95),
            hangover_frames: (hangover_ms / 10).clamp(5, 150),
            hangover_remaining: 0,
            prev_open: false,
            quiet_closed_frames: 0,
            user_preroll_frames,
            voiceprint_preroll_floor: 0,
            preroll_target_frames: user_preroll_frames,
            vp_candidate_frames: 0,
            vp_quiet_frames: 0,
            preroll_frozen: false,
            preroll: Box::new([[0.0; FRAME_SAMPLES_10MS]; MAX_PREROLL_FRAMES]),
            preroll_write: 0,
            preroll_count: 0,
            #[cfg(test)]
            test_prob_override: None,
        }
    }

    #[cfg(test)]
    pub fn set_test_prob_override(&mut self, prob: Option<f32>) {
        self.test_prob_override = prob;
    }

    #[cfg(test)]
    pub fn test_prob_override(&self) -> Option<f32> {
        self.test_prob_override
    }

    pub fn set_params(&mut self, threshold: f32, hangover_ms: u32, preroll_ms: u32) {
        self.threshold = threshold.clamp(0.05, 0.95);
        self.hangover_frames = (hangover_ms / 10).clamp(5, 150);
        self.user_preroll_frames = preroll_ms_to_frames(preroll_ms);
        self.recompute_preroll_target();
    }

    /// Sets a temporary minimum pre-roll window (in 10 ms frames) used while voiceprint
    /// gating waits for neural onset verification. Clamped to `MAX_PREROLL_FRAMES`.
    pub fn set_voiceprint_preroll_floor(&mut self, min_frames: usize) {
        self.voiceprint_preroll_floor = min_frames.min(MAX_PREROLL_FRAMES);
        self.recompute_preroll_target();
    }

    #[inline]
    fn recompute_preroll_target(&mut self) {
        self.preroll_target_frames = self
            .user_preroll_frames
            .max(self.voiceprint_preroll_floor)
            .min(MAX_PREROLL_FRAMES);
        if self.preroll_count > self.preroll_target_frames {
            self.preroll_count = self.preroll_target_frames;
        }
    }

    #[inline]
    pub const fn preroll_frames(&self) -> usize {
        self.preroll_target_frames
    }

    #[inline]
    pub const fn last_prob(&self) -> f32 {
        self.last_prob
    }

    #[inline]
    pub const fn is_open(&self) -> bool {
        self.prev_open
    }

    pub fn reset(&mut self) {
        self.vad.reset();
        self.decimator.reset();
        self.stage_16k.fill(0.0);
        self.stage_len = 0;
        self.last_prob = 0.0;
        self.hangover_remaining = 0;
        self.prev_open = false;
        self.quiet_closed_frames = 0;
        self.vp_candidate_frames = 0;
        self.vp_quiet_frames = 0;
        self.preroll_frozen = false;
        self.preroll_write = 0;
        self.preroll_count = 0;
    }

    #[inline]
    fn push_preroll(&mut self, frame_48k: &[f32; FRAME_SAMPLES_10MS]) {
        if self.preroll_target_frames == 0 {
            return;
        }
        self.preroll[self.preroll_write] = *frame_48k;
        self.preroll_write = (self.preroll_write + 1) % MAX_PREROLL_FRAMES;
        self.preroll_count = (self.preroll_count + 1).min(self.preroll_target_frames);
    }

    /// Downsamples one 10 ms 48 kHz mono frame to 16 kHz, updates Silero VAD v6.2, and returns
    /// `(effective_prob, pcm_16k_slice)` without allocating.
    pub fn feed_and_score_10ms(
        &mut self,
        frame_48k: &[f32; FRAME_SAMPLES_10MS],
    ) -> (f32, &[f32]) {
        let produced = self
            .decimator
            .process_48k_to_16k(frame_48k, &mut self.decim_scratch);
        if self.stage_len + produced <= self.stage_16k.len() {
            self.stage_16k[self.stage_len..self.stage_len + produced]
                .copy_from_slice(&self.decim_scratch[..produced]);
            self.stage_len += produced;
        }

        while self.stage_len >= VAD_FRAME_SAMPLES {
            let chunk: &[f32; VAD_FRAME_SAMPLES] = (&self.stage_16k[..VAD_FRAME_SAMPLES])
                .try_into()
                .expect("512-sample VAD chunk");
            let prob = self.vad.process_512(chunk);
            self.last_prob = if prob.is_finite() {
                prob.clamp(0.0, 1.0)
            } else {
                0.0
            };
            let rem = self.stage_len - VAD_FRAME_SAMPLES;
            if rem > 0 {
                self.stage_16k
                    .copy_within(VAD_FRAME_SAMPLES..self.stage_len, 0);
            }
            self.stage_len = rem;
        }

        #[cfg(test)]
        let effective_prob = if let Some(p) = self.test_prob_override {
            self.last_prob = p;
            p
        } else {
            self.last_prob
        };
        #[cfg(not(test))]
        let effective_prob = self.last_prob;

        (effective_prob, &self.decim_scratch[..produced])
    }

    /// Evaluates the Schmitt-trigger + hangover gate combining VAD probability with optional
    /// near-field energy and speaker voiceprint gates.
    pub fn evaluate_gate(
        &mut self,
        frame_48k: &[f32; FRAME_SAMPLES_10MS],
        effective_prob: f32,
        level_onset_ok: bool,
        level_hold_ok: bool,
        speaker_onset_ok: bool,
        speaker_hold_ok: bool,
    ) -> VadDecision {
        self.evaluate_gate_ex(
            frame_48k,
            effective_prob,
            level_onset_ok,
            level_hold_ok,
            speaker_onset_ok,
            speaker_hold_ok,
            false,
        )
    }

    /// Extended gate evaluation aware of whether asynchronous voiceprint verification is still
    /// pending so short finished utterances keep their frozen pre-roll until a verdict arrives.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_gate_ex(
        &mut self,
        frame_48k: &[f32; FRAME_SAMPLES_10MS],
        effective_prob: f32,
        level_onset_ok: bool,
        level_hold_ok: bool,
        speaker_onset_ok: bool,
        speaker_hold_ok: bool,
        speaker_pending: bool,
    ) -> VadDecision {
        // Schmitt-trigger hysteresis prevents stuttering on syllables near threshold
        let onset_thresh = self.threshold;
        let offset_thresh = (self.threshold - 0.15).max(0.08);
        let prob_ok = if self.prev_open {
            effective_prob >= offset_thresh
        } else {
            effective_prob >= onset_thresh
        };
        let level_ok = if self.prev_open {
            level_hold_ok
        } else {
            level_onset_ok
        };
        let speaker_ok = if self.prev_open {
            speaker_hold_ok
        } else {
            speaker_onset_ok
        };
        let quiet_limit = if speaker_pending {
            VP_DEFERRED_QUIET_PENDING_MAX
        } else {
            VP_DEFERRED_QUIET_FRAMES
        };
        let is_speech_now = prob_ok && level_ok && speaker_ok;
        let deferred_vp_open = !self.prev_open
            && !is_speech_now
            && self.vp_candidate_frames > 0
            && self.vp_quiet_frames < quiet_limit
            && speaker_onset_ok;
        if is_speech_now {
            self.hangover_remaining = self.hangover_frames;
        } else if deferred_vp_open {
            // Short verified phrase just finished: flush preroll with a brief 80 ms tail.
            self.hangover_remaining = self.hangover_frames.min(8);
        } else if self.hangover_remaining > 0 {
            self.hangover_remaining -= 1;
        }

        let gate_open = is_speech_now || deferred_vp_open || self.hangover_remaining > 0;
        let just_opened = !self.prev_open && gate_open;
        let is_terminator = self.prev_open && !gate_open;
        self.prev_open = gate_open;

        if !gate_open && self.last_prob < 0.05 {
            self.quiet_closed_frames = self.quiet_closed_frames.saturating_add(1);
            if self.quiet_closed_frames >= 300 {
                self.vad.reset_rnn_only();
                self.quiet_closed_frames = 0;
            }
        } else {
            self.quiet_closed_frames = 0;
        }

        if !gate_open {
            let freeze_preroll = self.vp_candidate_frames > 0
                && self.vp_quiet_frames >= VP_PREROLL_FREEZE_QUIET_FRAMES
                && effective_prob < 0.15;
            if freeze_preroll {
                self.preroll_frozen = true;
            } else {
                if self.preroll_frozen && self.vp_candidate_frames == 0 {
                    self.preroll_count = 0;
                }
                self.preroll_frozen = false;
                // Keep rolling pre-roll while closed so onset preserves consonants cleanly.
                self.push_preroll(frame_48k);
            }
            if prob_ok && level_onset_ok && !speaker_onset_ok {
                self.vp_candidate_frames = self
                    .vp_candidate_frames
                    .saturating_add(1)
                    .min(MAX_PREROLL_FRAMES);
                self.vp_quiet_frames = 0;
            } else if self.vp_candidate_frames > 0 {
                if effective_prob < 0.15 {
                    self.vp_quiet_frames = self.vp_quiet_frames.saturating_add(1);
                    if self.vp_quiet_frames >= quiet_limit {
                        self.vp_candidate_frames = 0;
                        self.vp_quiet_frames = 0;
                        if self.preroll_frozen {
                            self.preroll_count = 0;
                            self.preroll_frozen = false;
                        }
                    }
                } else {
                    self.vp_candidate_frames = self
                        .vp_candidate_frames
                        .saturating_add(1)
                        .min(MAX_PREROLL_FRAMES);
                    self.vp_quiet_frames = 0;
                }
            }
        } else if just_opened {
            if self.voiceprint_preroll_floor > 0 && self.vp_candidate_frames > 0 {
                let quiet_pushed = self.vp_quiet_frames.min(VP_PREROLL_FREEZE_QUIET_FRAMES) as usize;
                let smart_frames = self
                    .vp_candidate_frames
                    .saturating_add(quiet_pushed)
                    .saturating_add(self.user_preroll_frames)
                    .min(self.preroll_target_frames);
                self.preroll_count = self.preroll_count.min(smart_frames);
            }
            self.vp_candidate_frames = 0;
            self.vp_quiet_frames = 0;
            self.preroll_frozen = false;
        }
        if is_terminator {
            self.vp_candidate_frames = 0;
            self.vp_quiet_frames = 0;
            self.preroll_frozen = false;
        }

        let gate_reason = if gate_open {
            VadGateReason::Open
        } else if prob_ok && !level_onset_ok {
            VadGateReason::BlockedByLevel
        } else if prob_ok && level_onset_ok && !speaker_onset_ok {
            VadGateReason::BlockedByVoiceprint
        } else {
            VadGateReason::Idle
        };

        VadDecision {
            is_speech_now,
            gate_open,
            probability: self.last_prob,
            is_terminator,
            just_opened,
            gate_reason,
        }
    }

    /// Evaluates one 10 ms 48 kHz mono frame (`480` samples) with zero heap allocations.
    pub fn process_10ms(&mut self, frame_48k: &[f32; FRAME_SAMPLES_10MS]) -> VadDecision {
        let (prob, _) = self.feed_and_score_10ms(frame_48k);
        self.evaluate_gate(frame_48k, prob, true, true, true, true)
    }

    /// Writes stored pre-roll frames in strict chronological order into `out[0..count]`
    /// and clears the pre-roll buffer (zero heap allocations).
    pub fn take_preroll_into(
        &mut self,
        out: &mut [[f32; FRAME_SAMPLES_10MS]; MAX_PREROLL_FRAMES],
    ) -> usize {
        let count = self.preroll_count.min(self.preroll_target_frames);
        self.preroll_count = 0;
        if count == 0 {
            return 0;
        }
        let start = (self.preroll_write + MAX_PREROLL_FRAMES - count) % MAX_PREROLL_FRAMES;
        for (dst_idx, slot) in out.iter_mut().enumerate().take(count) {
            let src_idx = (start + dst_idx) % MAX_PREROLL_FRAMES;
            *slot = self.preroll[src_idx];
        }
        count
    }
}

#[inline]
const fn preroll_ms_to_frames(preroll_ms: u32) -> usize {
    let clamped_ms = if preroll_ms > 150 { 150 } else { preroll_ms };
    (clamped_ms / 10) as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn silence_never_opens_vad_gate() {
        let mut vad = SileroVadGate::new(0.45, 250, 120);
        let silence = [0.0f32; FRAME_SAMPLES_10MS];
        for _ in 0..120 {
            let d = vad.process_10ms(&silence);
            assert!(!d.gate_open);
            assert!(!d.is_terminator);
        }
    }

    #[test]
    fn broadband_impulsive_click_does_not_hold_long_speech() {
        let mut vad = SileroVadGate::new(0.50, 200, 120);
        let mut click = [0.0f32; FRAME_SAMPLES_10MS];
        click[10] = 0.6;
        click[11] = -0.5;
        click[12] = 0.3;
        let _ = vad.process_10ms(&click);
        let silence = [0.0f32; FRAME_SAMPLES_10MS];
        let mut open_count = 0;
        for _ in 0..60 {
            if vad.process_10ms(&silence).gate_open {
                open_count += 1;
            }
        }
        assert!(open_count < 30, "unexpected long hold after impulse: {open_count}");
    }

    #[test]
    fn preroll_ring_preserves_exact_100_to_150ms_chronological_order() {
        let mut vad = SileroVadGate::new(0.50, 300, 120);
        assert_eq!(vad.preroll_frames(), 12);

        // Push 20 distinct quiet tagged frames so the ring wraps around past MAX_PREROLL_FRAMES
        for tag in 1..=20u32 {
            let mut f = [0.0f32; FRAME_SAMPLES_10MS];
            f[0] = (tag as f32) * 1e-4;
            let d = vad.process_10ms(&f);
            assert!(!d.gate_open);
        }

        let mut out = [[0.0f32; FRAME_SAMPLES_10MS]; MAX_PREROLL_FRAMES];
        let count = vad.take_preroll_into(&mut out);
        assert_eq!(count, 12);
        // Should contain the most recent 12 frames: tags 9..=20 in strict chronological order
        for (i, slot) in out.iter().enumerate().take(count) {
            let expected_tag = (9 + i) as f32 * 1e-4;
            assert!(
                (slot[0] - expected_tag).abs() < 1e-7,
                "frame {i} out of order: got {}, expected {expected_tag}",
                slot[0]
            );
        }
        assert_eq!(vad.take_preroll_into(&mut out), 0);
    }

    #[test]
    fn synthetic_multi_vowel_speech_opens_silero_v6_gate_without_override() {
        use std::f32::consts::TAU;
        let mut vad = SileroVadGate::new(0.45, 420, 120);

        // Confirm silence stays below 0.10 and never opens
        let silence = [0.0f32; FRAME_SAMPLES_10MS];
        let mut max_sil_prob = 0.0f32;
        for _ in 0..80 {
            let d = vad.process_10ms(&silence);
            max_sil_prob = max_sil_prob.max(d.probability);
            assert!(!d.gate_open);
        }
        assert!(max_sil_prob < 0.10, "silence prob too high: {max_sil_prob}");

        // Generate 3s of 48 kHz multi-vowel formant speech -> Decimator3to1 -> SileroVadV6
        let sr = 48_000.0f32;
        let mut speech_48k = vec![0.0f32; 48_000 * 3];
        let mut seed = 42u32;
        let mut phase = 0.0f32;
        let vowels = [
            (730.0f32, 1090.0f32, 2440.0f32),
            (270.0, 2290.0, 3010.0),
            (530.0, 1840.0, 2480.0),
            (300.0, 870.0, 2240.0),
        ];
        for (i, s) in speech_48k.iter_mut().enumerate() {
            let t = i as f32 / sr;
            let syl = ((t * 4.0) as usize) % 4;
            let frac = (t * 4.0).fract();
            let (f1, f2, f3) = vowels[syl];
            let f0 = 125.0 + 25.0 * (TAU * 0.9 * t).sin() + 10.0 * (TAU * 2.3 * t).cos();
            phase += f0 / sr;
            if phase >= 1.0 {
                phase -= 1.0;
            }
            let env = if frac < 0.08 {
                frac / 0.08
            } else if frac < 0.75 {
                1.0
            } else if frac < 0.85 {
                (0.85 - frac) / 0.10
            } else {
                0.0
            };
            let mut v = 0.0f32;
            for h in 1..30 {
                let f = f0 * h as f32;
                let g1 = (-((f - f1) / 90.0).powi(2)).exp();
                let g2 = 0.65 * (-((f - f2) / 130.0).powi(2)).exp();
                let g3 = 0.30 * (-((f - f3) / 180.0).powi(2)).exp();
                let tilt = 1.0 / (1.0 + (f / 1200.0));
                v += (g1 + g2 + g3) * tilt * (TAU * h as f32 * phase).sin();
            }
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let wn = ((seed >> 8) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0;
            let fric = if frac < 0.12 { wn * 0.04 } else { 0.0 };
            *s = (v * 0.12 * env + fric).clamp(-0.95, 0.95);
        }

        let mut max_prob = 0.0f32;
        let mut open_frames = 0usize;
        for arr in speech_48k.as_chunks::<FRAME_SAMPLES_10MS>().0 {
            let d = vad.process_10ms(arr);
            max_prob = max_prob.max(d.probability);
            if d.gate_open {
                open_frames += 1;
            }
        }
        assert!(
            max_prob > 0.85,
            "expected multi-vowel speech max_prob > 0.85, got {max_prob}"
        );
        assert!(
            open_frames >= 50,
            "expected VAD gate to stay open across speech, open_frames={open_frames}"
        );
    }

    #[test]
    fn expanded_hangover_preroll_and_gate_reasons_work() {
        let f = [0.0f32; FRAME_SAMPLES_10MS];

        let vad_zero = SileroVadGate::new(0.45, 200, 0);
        assert_eq!(vad_zero.preroll_frames(), 0);
        let vad_60 = SileroVadGate::new(0.45, 200, 60);
        assert_eq!(vad_60.preroll_frames(), 6);

        let mut vad = SileroVadGate::new(0.45, 1400, 100);
        let d_lvl = vad.evaluate_gate(&f, 0.90, false, false, true, true);
        assert!(!d_lvl.gate_open);
        assert_eq!(d_lvl.gate_reason, VadGateReason::BlockedByLevel);

        let d_vp = vad.evaluate_gate(&f, 0.90, true, true, false, false);
        assert!(!d_vp.gate_open);
        assert_eq!(d_vp.gate_reason, VadGateReason::BlockedByVoiceprint);

        let d_open = vad.evaluate_gate(&f, 0.90, true, true, true, true);
        assert!(d_open.gate_open && d_open.just_opened);
        assert_eq!(d_open.gate_reason, VadGateReason::Open);

        // Hangover holds for 1400 ms total: the active frame + 139 quiet frames stay open, frame 140 closes
        for _ in 0..139 {
            let d = vad.evaluate_gate(&f, 0.01, false, false, false, false);
            assert!(d.gate_open);
            assert_eq!(d.gate_reason, VadGateReason::Open);
        }
        let d_end = vad.evaluate_gate(&f, 0.01, false, false, false, false);
        assert!(!d_end.gate_open && d_end.is_terminator);
        assert_eq!(d_end.gate_reason, VadGateReason::Idle);
    }

    #[test]
    fn voiceprint_preroll_floor_expands_and_restores_cleanly() {
        let mut vad = SileroVadGate::new(0.45, 300, 120);
        assert_eq!(vad.preroll_frames(), 12);
        vad.set_voiceprint_preroll_floor(40);
        assert_eq!(vad.preroll_frames(), 40);

        for tag in 1..=50u32 {
            let mut f = [0.0f32; FRAME_SAMPLES_10MS];
            f[0] = (tag as f32) * 1e-4;
            let _ = vad.evaluate_gate(&f, 0.01, true, true, false, false);
        }
        let mut out = Box::new([[0.0f32; FRAME_SAMPLES_10MS]; MAX_PREROLL_FRAMES]);
        let count = vad.take_preroll_into(&mut out);
        assert_eq!(count, 40);
        for (i, slot) in out.iter().enumerate().take(count) {
            let expected = (11 + i) as f32 * 1e-4;
            assert!((slot[0] - expected).abs() < 1e-7);
        }

        vad.set_voiceprint_preroll_floor(0);
        assert_eq!(vad.preroll_frames(), 12);
    }

    #[test]
    fn voiceprint_smart_preroll_trims_leading_silence_on_early_open() {
        let mut vad = SileroVadGate::new(0.45, 300, 60); // user_preroll_frames = 6
        vad.set_voiceprint_preroll_floor(40);

        for tag in 1..=40u32 {
            let mut f = [0.0f32; FRAME_SAMPLES_10MS];
            f[0] = (tag as f32) * 1e-4;
            let d = vad.evaluate_gate(&f, 0.01, true, true, false, false);
            assert!(!d.gate_open);
        }
        for tag in 41..=64u32 {
            let mut f = [0.0f32; FRAME_SAMPLES_10MS];
            f[0] = (tag as f32) * 1e-4;
            let d = vad.evaluate_gate(&f, 0.90, true, true, false, false);
            assert!(!d.gate_open);
            assert_eq!(d.gate_reason, VadGateReason::BlockedByVoiceprint);
        }
        let mut open_frame = [0.0f32; FRAME_SAMPLES_10MS];
        open_frame[0] = 65.0 * 1e-4;
        let d_open = vad.evaluate_gate(&open_frame, 0.90, true, true, true, true);
        assert!(d_open.gate_open && d_open.just_opened);

        let mut out = Box::new([[0.0f32; FRAME_SAMPLES_10MS]; MAX_PREROLL_FRAMES]);
        let count = vad.take_preroll_into(&mut out);
        assert_eq!(
            count, 30,
            "expected 24 candidate + 6 user preroll frames (30), got {count}"
        );
        for (i, slot) in out.iter().enumerate().take(count) {
            let expected = (35 + i) as f32 * 1e-4;
            assert!(
                (slot[0] - expected).abs() < 1e-7,
                "frame {i} mismatch: got {}, expected {expected}",
                slot[0]
            );
        }
    }

    #[test]
    fn deferred_voiceprint_open_flushes_preroll_after_short_speech_ends() {
        let mut vad = SileroVadGate::new(0.45, 420, 60); // user_preroll = 6
        vad.set_voiceprint_preroll_floor(40);

        for tag in 1..=30u32 {
            let mut f = [0.0f32; FRAME_SAMPLES_10MS];
            f[0] = (tag as f32) * 1e-4;
            let d = vad.evaluate_gate(&f, 0.01, true, true, false, false);
            assert!(!d.gate_open);
        }
        for tag in 31..=46u32 {
            let mut f = [0.0f32; FRAME_SAMPLES_10MS];
            f[0] = (tag as f32) * 1e-4;
            let d = vad.evaluate_gate(&f, 0.90, true, true, false, false);
            assert!(!d.gate_open);
            assert_eq!(d.gate_reason, VadGateReason::BlockedByVoiceprint);
        }
        for tag in 47..=49u32 {
            let mut f = [0.0f32; FRAME_SAMPLES_10MS];
            f[0] = (tag as f32) * 1e-4;
            let d = vad.evaluate_gate(&f, 0.05, false, false, false, false);
            assert!(!d.gate_open);
        }
        let mut open_frame = [0.0f32; FRAME_SAMPLES_10MS];
        open_frame[0] = 50.0 * 1e-4;
        let d_open = vad.evaluate_gate(&open_frame, 0.05, false, false, true, true);
        assert!(
            d_open.gate_open && d_open.just_opened,
            "deferred voiceprint completion right after short speech ended must open gate"
        );

        let mut out = Box::new([[0.0f32; FRAME_SAMPLES_10MS]; MAX_PREROLL_FRAMES]);
        let count = vad.take_preroll_into(&mut out);
        assert_eq!(
            count, 25,
            "expected 16 candidate + 3 trailing quiet + 6 user preroll = 25, got {count}"
        );
        for (i, slot) in out.iter().enumerate().take(count) {
            let expected = (25 + i) as f32 * 1e-4;
            assert!(
                (slot[0] - expected).abs() < 1e-7,
                "frame {i} mismatch: got {}, expected {expected}",
                slot[0]
            );
        }

        // Post-flush tail must close quickly (<= 10 quiet frames), not hold 420ms dead air.
        let silence = [0.0f32; FRAME_SAMPLES_10MS];
        let mut still_open = 0usize;
        for _ in 0..12 {
            if vad.evaluate_gate(&silence, 0.01, false, false, true, true).gate_open {
                still_open += 1;
            }
        }
        assert!(still_open <= 10, "expected short post-flush tail <= 10 frames, got {still_open}");
    }

    #[test]
    fn deferred_voiceprint_freezes_preroll_and_waits_while_pending() {
        let mut vad = SileroVadGate::new(0.45, 420, 60); // user_preroll = 6
        vad.set_voiceprint_preroll_floor(44);

        for tag in 1..=20u32 {
            let mut f = [0.0f32; FRAME_SAMPLES_10MS];
            f[0] = (tag as f32) * 1e-4;
            let d = vad.evaluate_gate_ex(&f, 0.01, true, true, false, false, false);
            assert!(!d.gate_open);
        }
        for tag in 21..=36u32 {
            let mut f = [0.0f32; FRAME_SAMPLES_10MS];
            f[0] = (tag as f32) * 1e-4;
            let d = vad.evaluate_gate_ex(&f, 0.90, true, true, false, false, true);
            assert!(!d.gate_open);
            assert_eq!(d.gate_reason, VadGateReason::BlockedByVoiceprint);
        }
        // 35 quiet frames (350 ms) while async verification is pending: preroll freezes after 6 quiet frames.
        for tag in 37..=71u32 {
            let mut f = [0.0f32; FRAME_SAMPLES_10MS];
            f[0] = (tag as f32) * 1e-4;
            let d = vad.evaluate_gate_ex(&f, 0.05, false, false, false, false, true);
            assert!(!d.gate_open);
        }
        let mut open_frame = [0.0f32; FRAME_SAMPLES_10MS];
        open_frame[0] = 72.0 * 1e-4;
        let d_open = vad.evaluate_gate_ex(&open_frame, 0.05, false, false, true, true, false);
        assert!(
            d_open.gate_open && d_open.just_opened,
            "deferred voiceprint completion while pending at 350ms must still open gate"
        );

        let mut out = Box::new([[0.0f32; FRAME_SAMPLES_10MS]; MAX_PREROLL_FRAMES]);
        let count = vad.take_preroll_into(&mut out);
        assert_eq!(
            count, 28,
            "expected 16 candidate + 6 frozen-release quiet + 6 user preroll = 28, got {count}"
        );
        for (i, slot) in out.iter().enumerate().take(count) {
            let expected = (15 + i) as f32 * 1e-4;
            assert!(
                (slot[0] - expected).abs() < 1e-7,
                "frame {i} mismatch: got {}, expected {expected}",
                slot[0]
            );
        }
    }

    #[test]
    fn expired_frozen_preroll_is_cleared_so_rejected_speaker_never_leaks() {
        let mut vad = SileroVadGate::new(0.45, 420, 60); // user_preroll = 6
        vad.set_voiceprint_preroll_floor(44);

        for tag in 1..=20u32 {
            let mut f = [0.0f32; FRAME_SAMPLES_10MS];
            f[0] = (tag as f32) * 1e-4;
            let d = vad.evaluate_gate_ex(&f, 0.01, true, true, false, false, false);
            assert!(!d.gate_open);
        }
        for tag in 21..=36u32 {
            let mut f = [0.0f32; FRAME_SAMPLES_10MS];
            f[0] = (tag as f32) * 1e-4;
            let d = vad.evaluate_gate_ex(&f, 0.90, true, true, false, false, false);
            assert!(!d.gate_open);
            assert_eq!(d.gate_reason, VadGateReason::BlockedByVoiceprint);
        }
        for tag in 37..=81u32 {
            let mut f = [0.0f32; FRAME_SAMPLES_10MS];
            f[0] = (tag as f32) * 1e-4;
            let d = vad.evaluate_gate_ex(&f, 0.05, false, false, false, false, false);
            assert!(!d.gate_open);
        }
        let mut late_open = [0.0f32; FRAME_SAMPLES_10MS];
        late_open[0] = 82.0 * 1e-4;
        let d_late = vad.evaluate_gate_ex(&late_open, 0.05, false, false, true, true, false);
        assert!(
            !d_late.gate_open,
            "expired candidate must not open gate after quiet timeout"
        );
        let mut out = Box::new([[0.0f32; FRAME_SAMPLES_10MS]; MAX_PREROLL_FRAMES]);
        let count = vad.take_preroll_into(&mut out);
        assert_eq!(
            count, 1,
            "expected expired frozen preroll to be cleared (only post-expiry frame 82 pushed), got {count}"
        );
        assert!((out[0][0] - 82.0 * 1e-4).abs() < 1e-7);
    }
}
