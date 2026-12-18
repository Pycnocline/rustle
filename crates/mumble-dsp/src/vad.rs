use silero_vad_pure::{SampleRate as SileroSampleRate, SileroVad};

use crate::resampler::Decimator3to1;
use crate::{FRAME_SAMPLES_10MS, VAD_FRAME_SAMPLES};

/// Maximum pre-roll capacity in 10 ms frames (supports up to 150 ms + margin cleanly).
pub const MAX_PREROLL_FRAMES: usize = 16;
pub const DEFAULT_PREROLL_MS: u32 = 120;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VadDecision {
    pub is_speech_now: bool,
    pub gate_open: bool,
    pub probability: f32,
    /// True on the exact 10 ms frame where the gate closes (used for Mumble Opus terminator).
    pub is_terminator: bool,
    /// True on the exact 10 ms frame where the gate transitions from closed -> open.
    pub just_opened: bool,
}

/// Neural Voice Activity Detector powered by pure-Rust `Silero VAD v6.2`.
/// Downsamples 48 kHz 10 ms mono frames to 16 kHz / 32 ms (`512`-sample) chunks and
/// maintains a configurable `100–150 ms` pre-roll ring buffer to prevent initial syllable clipping.
pub struct SileroVadGate {
    vad: SileroVad,
    decimator: Decimator3to1,
    stage_16k: [f32; VAD_FRAME_SAMPLES * 2],
    stage_len: usize,
    decim_scratch: [f32; 160],
    last_prob: f32,
    threshold: f32,
    hangover_frames: u32,
    hangover_remaining: u32,
    prev_open: bool,
    preroll_target_frames: usize,
    preroll: [[f32; FRAME_SAMPLES_10MS]; MAX_PREROLL_FRAMES],
    preroll_write: usize,
    preroll_count: usize,
    #[cfg(test)]
    test_prob_override: Option<f32>,
}

impl SileroVadGate {
    pub fn new(threshold: f32, hangover_ms: u32, preroll_ms: u32) -> Self {
        let vad = SileroVad::new(SileroSampleRate::Hz16000)
            .expect("embedded Silero VAD v6.2 weights must load");
        Self {
            vad,
            decimator: Decimator3to1::new(),
            stage_16k: [0.0; VAD_FRAME_SAMPLES * 2],
            stage_len: 0,
            decim_scratch: [0.0; 160],
            last_prob: 0.0,
            threshold: threshold.clamp(0.05, 0.95),
            hangover_frames: (hangover_ms / 10).clamp(5, 100),
            hangover_remaining: 0,
            prev_open: false,
            preroll_target_frames: preroll_ms_to_frames(preroll_ms),
            preroll: [[0.0; FRAME_SAMPLES_10MS]; MAX_PREROLL_FRAMES],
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

    pub fn set_params(&mut self, threshold: f32, hangover_ms: u32, preroll_ms: u32) {
        self.threshold = threshold.clamp(0.05, 0.95);
        self.hangover_frames = (hangover_ms / 10).clamp(5, 100);
        self.preroll_target_frames = preroll_ms_to_frames(preroll_ms);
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

    pub fn reset(&mut self) {
        self.vad.reset();
        self.decimator.reset();
        self.stage_16k.fill(0.0);
        self.stage_len = 0;
        self.last_prob = 0.0;
        self.hangover_remaining = 0;
        self.prev_open = false;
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

    /// Evaluates one 10 ms 48 kHz mono frame (`480` samples) with zero heap allocations.
    pub fn process_10ms(&mut self, frame_48k: &[f32; FRAME_SAMPLES_10MS]) -> VadDecision {
        let produced = self
            .decimator
            .process_48k_to_16k(frame_48k, &mut self.decim_scratch);
        if self.stage_len + produced <= self.stage_16k.len() {
            self.stage_16k[self.stage_len..self.stage_len + produced]
                .copy_from_slice(&self.decim_scratch[..produced]);
            self.stage_len += produced;
        }

        while self.stage_len >= VAD_FRAME_SAMPLES {
            if let Ok(prob) = self.vad.process(&self.stage_16k[..VAD_FRAME_SAMPLES]) {
                self.last_prob = if prob.is_finite() {
                    prob.clamp(0.0, 1.0)
                } else {
                    0.0
                };
            }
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

        let is_speech_now = effective_prob >= self.threshold;
        if is_speech_now {
            self.hangover_remaining = self.hangover_frames;
        } else if self.hangover_remaining > 0 {
            self.hangover_remaining -= 1;
        }

        let gate_open = is_speech_now || self.hangover_remaining > 0;
        let just_opened = !self.prev_open && gate_open;
        let is_terminator = self.prev_open && !gate_open;
        self.prev_open = gate_open;

        if !gate_open {
            // Keep rolling 100-150 ms pre-roll while closed so onset preserves consonants cleanly.
            self.push_preroll(frame_48k);
        }

        VadDecision {
            is_speech_now,
            gate_open,
            probability: self.last_prob,
            is_terminator,
            just_opened,
        }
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
    if preroll_ms == 0 {
        return 0;
    }
    let clamped_ms = if preroll_ms < 100 {
        100
    } else if preroll_ms > 150 {
        150
    } else {
        preroll_ms
    };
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
}
