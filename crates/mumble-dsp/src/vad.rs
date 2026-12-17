use earshot::{Detector, FRAME_SIZE as EARSHOT_FRAME_16K};

use crate::FRAME_SAMPLES_10MS;
use crate::resampler::Decimator3to1;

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

/// Zero-calibration minGRU Voice Activity Detector powered by `earshot` 2.0.
/// Converts 48 kHz 10 ms mono frames to 16 kHz / 16 ms frames with hangover & pre-roll.
pub struct EarshotVad {
    detector: Box<Detector>,
    decimator: Decimator3to1,
    stage_16k: [f32; EARSHOT_FRAME_16K * 2],
    stage_len: usize,
    decim_scratch: [f32; 160],
    last_prob: f32,
    threshold: f32,
    hangover_frames: u32,
    hangover_remaining: u32,
    prev_open: bool,
    /// 30 ms (3 x 10 ms) pre-roll ring buffer to preserve initial consonant onsets.
    preroll: [[f32; FRAME_SAMPLES_10MS]; 3],
    preroll_count: usize,
}

impl EarshotVad {
    pub fn new(threshold: f32, hangover_ms: u32) -> Self {
        Self {
            detector: Detector::default_boxed(),
            decimator: Decimator3to1::new(),
            stage_16k: [0.0; EARSHOT_FRAME_16K * 2],
            stage_len: 0,
            decim_scratch: [0.0; 160],
            last_prob: 0.0,
            threshold: threshold.clamp(0.05, 0.95),
            hangover_frames: (hangover_ms / 10).clamp(5, 100),
            hangover_remaining: 0,
            prev_open: false,
            preroll: [[0.0; FRAME_SAMPLES_10MS]; 3],
            preroll_count: 0,
        }
    }

    pub fn set_params(&mut self, threshold: f32, hangover_ms: u32) {
        self.threshold = threshold.clamp(0.05, 0.95);
        self.hangover_frames = (hangover_ms / 10).clamp(5, 100);
    }

    pub fn reset(&mut self) {
        self.detector.reset();
        self.decimator.reset();
        self.stage_16k.fill(0.0);
        self.stage_len = 0;
        self.last_prob = 0.0;
        self.hangover_remaining = 0;
        self.prev_open = false;
        self.preroll_count = 0;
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

        while self.stage_len >= EARSHOT_FRAME_16K {
            let score = self.detector.predict(&self.stage_16k[..EARSHOT_FRAME_16K]);
            self.last_prob = score.as_f32();
            let rem = self.stage_len - EARSHOT_FRAME_16K;
            if rem > 0 {
                self.stage_16k.copy_within(EARSHOT_FRAME_16K..self.stage_len, 0);
            }
            self.stage_len = rem;
        }

        let is_speech_now = self.last_prob >= self.threshold;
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
            // Keep rolling 30 ms pre-roll while closed
            self.preroll[0] = self.preroll[1];
            self.preroll[1] = self.preroll[2];
            self.preroll[2] = *frame_48k;
            self.preroll_count = (self.preroll_count + 1).min(3);
        }

        VadDecision {
            is_speech_now,
            gate_open,
            probability: self.last_prob,
            is_terminator,
            just_opened,
        }
    }

    /// Returns stored pre-roll frames left-aligned at `out[0..count]` and clears pre-roll count.
    pub fn take_preroll(&mut self) -> ([[f32; FRAME_SAMPLES_10MS]; 3], usize) {
        let count = self.preroll_count.min(3);
        self.preroll_count = 0;
        let mut out = [[0.0f32; FRAME_SAMPLES_10MS]; 3];
        let start = 3 - count;
        out[..count].copy_from_slice(&self.preroll[start..(start + count)]);
        (out, count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn silence_never_opens_vad_gate() {
        let mut vad = EarshotVad::new(0.5, 250);
        let silence = [0.0f32; FRAME_SAMPLES_10MS];
        for _ in 0..100 {
            let d = vad.process_10ms(&silence);
            assert!(!d.gate_open);
            assert!(!d.is_terminator);
        }
    }

    #[test]
    fn broadband_impulsive_click_does_not_hold_long_speech() {
        let mut vad = EarshotVad::new(0.5, 200);
        // Simulate single keyboard tap impulse followed by silence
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
        assert!(open_count < 30);
    }
}
