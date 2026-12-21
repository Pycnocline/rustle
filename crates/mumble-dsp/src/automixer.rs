use crate::{FRAME_SAMPLES_10MS, INTERNAL_SAMPLE_RATE};

#[inline]
fn frame_rms(samples: &[f32; FRAME_SAMPLES_10MS]) -> f32 {
    let sq: f32 = samples.iter().map(|&s| s * s).sum();
    (sq / FRAME_SAMPLES_10MS as f32).sqrt()
}

/// Dan Dugan Gain-Sharing Automixer helper.
/// Computes linear target gains proportional to weighted RMS signal energy so
/// the sum of active remote channel gains stays near `1.0` (0 dB), preventing
/// noise floor build-up and pumping when multiple speakers talk at once.
pub struct DuganAutomixer;

impl DuganAutomixer {
    /// Background noise regularization floor (~ -76 dBFS) so pure silence gets near-zero share.
    const NOISE_REG_FLOOR: f32 = 1.5e-4;
    const MIN_LINEAR_GAIN: f32 = 0.08;

    /// Populates `out_targets` (matching `energies.len()`) with unity-sum Dan Dugan gains.
    /// `energies` are per-speaker smoothed linear RMS magnitudes; `is_priority` prioritizes
    /// server/local priority speakers proportionally.
    pub fn compute_gains(
        energies: &[f32],
        is_priority: &[bool],
        priority_duck_db: f32,
        out_targets: &mut Vec<f32>,
    ) {
        out_targets.clear();
        if energies.is_empty() {
            return;
        }
        if energies.len() == 1 {
            out_targets.push(1.0);
            return;
        }
        let any_prio = is_priority.iter().any(|&p| p);
        let prio_cap = 10.0f32.powf(-priority_duck_db.clamp(0.0, 18.0) / 20.0);

        if any_prio {
            let mut prio_count = 0usize;
            let mut total_prio = Self::NOISE_REG_FLOOR;
            let mut total_weighted = Self::NOISE_REG_FLOOR;
            for (&e, &prio) in energies.iter().zip(is_priority.iter()) {
                let e = e.max(Self::NOISE_REG_FLOOR);
                if prio {
                    prio_count += 1;
                    total_prio += e;
                    total_weighted += e * 3.5;
                } else {
                    total_weighted += e * prio_cap;
                }
            }

            for (&e, &prio) in energies.iter().zip(is_priority.iter()) {
                let e = e.max(Self::NOISE_REG_FLOOR);
                if prio {
                    let g = if prio_count == 1 {
                        1.0
                    } else {
                        (e / total_prio).clamp(Self::MIN_LINEAR_GAIN, 1.0)
                    };
                    out_targets.push(g);
                } else {
                    let g = ((e * prio_cap) / total_weighted)
                        .clamp(Self::MIN_LINEAR_GAIN.min(prio_cap), prio_cap)
                        .min(prio_cap);
                    out_targets.push(g);
                }
            }
            return;
        }

        let mut total_energy = Self::NOISE_REG_FLOOR;
        for &e in energies {
            total_energy += e.max(Self::NOISE_REG_FLOOR);
        }

        for &e in energies {
            let e = e.max(Self::NOISE_REG_FLOOR);
            let g = (e / total_energy).clamp(Self::MIN_LINEAR_GAIN, 1.0);
            out_targets.push(g);
        }
    }
}

/// Dynamic 2–4 kHz Spectral Unmasker (sidechain dynamic EQ).
/// When 2+ speakers overlap within close spatial proximity, gently attenuates
/// secondary speakers' `2–4 kHz` consonant presence by `2–3 dB` so the primary
/// speaker cuts through effortlessly without muddy frequency collisions.
pub struct SpectralUnmasker {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
    smoothed_presence_rms: f32,
    current_cut_db: f32,
}

impl Default for SpectralUnmasker {
    fn default() -> Self {
        Self::new()
    }
}

impl SpectralUnmasker {
    /// Max gentle dip in the 2-4 kHz intelligibility band (`3.0 dB`).
    const MAX_CUT_DB: f32 = 3.0;

    pub fn new() -> Self {
        // 2nd-order peaking bandpass centered at 3.0 kHz (Q = 1.2 -> spans ~2-4 kHz)
        let w0 = std::f32::consts::TAU * 3_000.0 / INTERNAL_SAMPLE_RATE as f32;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * 1.2);
        let a0 = 1.0 + alpha;
        Self {
            b0: alpha / a0,
            b1: 0.0,
            b2: -alpha / a0,
            a1: (-2.0 * cos_w0) / a0,
            a2: (1.0 - alpha) / a0,
            z1: 0.0,
            z2: 0.0,
            smoothed_presence_rms: 0.0,
            current_cut_db: 0.0,
        }
    }

    pub fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
        self.smoothed_presence_rms = 0.0;
        self.current_cut_db = 0.0;
    }

    #[inline]
    pub const fn current_cut_db(&self) -> f32 {
        self.current_cut_db
    }

    #[inline]
    pub const fn smoothed_presence_rms(&self) -> f32 {
        self.smoothed_presence_rms
    }

    /// Analyzes 2–4 kHz presence RMS of this frame without modifying audio (used for the primary speaker).
    pub fn analyze_and_release_10ms(&mut self, frame: &[f32; FRAME_SAMPLES_10MS]) {
        let mut sq = 0.0f32;
        let (b0, b1, b2, a1, a2) = (self.b0, self.b1, self.b2, self.a1, self.a2);
        let (mut z1, mut z2) = (self.z1, self.z2);
        for &s in frame.iter() {
            let x = if s.is_finite() { s } else { 0.0 };
            let bp = b0 * x + z1;
            z1 = b1 * x - a1 * bp + z2;
            z2 = b2 * x - a2 * bp;
            sq += bp * bp;
        }
        self.z1 = if z1.is_finite() { z1 } else { 0.0 };
        self.z2 = if z2.is_finite() { z2 } else { 0.0 };

        let rms = (sq / FRAME_SAMPLES_10MS as f32).sqrt();
        self.smoothed_presence_rms = self.smoothed_presence_rms * 0.65 + rms * 0.35;
        // Release any previous cut smoothly toward 0 dB (~100 ms release)
        self.current_cut_db *= 0.88;
        if self.current_cut_db < 0.01 {
            self.current_cut_db = 0.0;
        }
    }

    /// Applies 2–4 kHz dynamic ducking in place driven by `primary_presence_rms`.
    pub fn apply_unmask_dip_10ms(
        &mut self,
        frame: &mut [f32; FRAME_SAMPLES_10MS],
        primary_presence_rms: f32,
    ) {
        // Above -42 dBFS (0.008) scale linearly to 3.0 dB at -22 dBFS (0.08)
        let target_cut_db = if primary_presence_rms > 0.008 {
            (((primary_presence_rms - 0.008) / 0.055).clamp(0.0, 1.0)) * Self::MAX_CUT_DB
        } else {
            0.0
        };

        let start_cut_db = self.current_cut_db;
        let alpha = if target_cut_db > start_cut_db {
            0.48 // ~15 ms attack
        } else {
            0.12 // ~80 ms release
        };
        let end_cut_db = start_cut_db + (target_cut_db - start_cut_db) * alpha;
        self.current_cut_db = end_cut_db;

        let start_atten = 1.0 - 10.0f32.powf(-start_cut_db / 20.0);
        let end_atten = 1.0 - 10.0f32.powf(-end_cut_db / 20.0);

        let inv_n = 1.0 / FRAME_SAMPLES_10MS as f32;
        let (b0, b1, b2, a1, a2) = (self.b0, self.b1, self.b2, self.a1, self.a2);
        let (mut z1, mut z2) = (self.z1, self.z2);
        let mut sq = 0.0f32;

        for (i, s) in frame.iter_mut().enumerate() {
            let x = if s.is_finite() { *s } else { 0.0 };
            let bp = b0 * x + z1;
            z1 = b1 * x - a1 * bp + z2;
            z2 = b2 * x - a2 * bp;
            sq += bp * bp;

            let t = (i + 1) as f32 * inv_n;
            let atten = start_atten + (end_atten - start_atten) * t;
            let y = x - atten * bp;
            *s = if y.is_finite() { y } else { 0.0 };
        }
        self.z1 = if z1.is_finite() { z1 } else { 0.0 };
        self.z2 = if z2.is_finite() { z2 } else { 0.0 };

        let rms = (sq / FRAME_SAMPLES_10MS as f32).sqrt();
        self.smoothed_presence_rms = self.smoothed_presence_rms * 0.65 + rms * 0.35;
    }
}

/// Computes smoothed speech energy helper from a precomputed frame RMS.
#[inline]
pub fn update_smoothed_rms_val(prev: f32, cur: f32) -> f32 {
    let alpha = if cur > prev { 0.62 } else { 0.10 };
    prev + (cur - prev) * alpha
}

/// Computes smoothed speech energy helper.
#[inline]
pub fn update_smoothed_rms(prev: f32, frame: &[f32; FRAME_SAMPLES_10MS]) -> f32 {
    update_smoothed_rms_val(prev, frame_rms(frame))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    #[test]
    fn dugan_automixer_sums_to_unity_for_equal_speakers_and_gives_full_gain_to_solo() {
        let mut gains = Vec::new();
        DuganAutomixer::compute_gains(&[0.2], &[false], 7.0, &mut gains);
        assert!(gains[0] > 0.99, "solo speaker must get near unity, got {}", gains[0]);

        DuganAutomixer::compute_gains(&[0.2, 0.2], &[false, false], 7.0, &mut gains);
        let sum: f32 = gains.iter().sum();
        assert!((sum - 1.0).abs() < 0.01, "expected unity sum 1.0, got {sum}");
        assert!((gains[0] - 0.5).abs() < 0.02);
        assert!((gains[1] - 0.5).abs() < 0.02);

        // Priority speaker dominates non-priority speaker cleanly
        DuganAutomixer::compute_gains(&[0.2, 0.2], &[true, false], 7.0, &mut gains);
        assert!(gains[0] > 0.80 && gains[1] < 0.20, "gains={gains:?}");
    }

    #[test]
    fn spectral_unmasker_reduces_3khz_on_secondary_while_passing_low_end() {
        let mut primary = SpectralUnmasker::new();
        let mut secondary = SpectralUnmasker::new();

        let mut frame_3k = [0.0f32; FRAME_SAMPLES_10MS];
        let mut frame_300 = [0.0f32; FRAME_SAMPLES_10MS];
        for i in 0..FRAME_SAMPLES_10MS {
            let t = i as f32 / 48_000.0;
            frame_3k[i] = (TAU * 3_000.0 * t).sin() * 0.2;
            frame_300[i] = (TAU * 300.0 * t).sin() * 0.2;
        }
        let raw_3k_rms = frame_rms(&frame_3k);
        let raw_300_rms = frame_rms(&frame_300);

        for _ in 0..10 {
            primary.analyze_and_release_10ms(&frame_3k);
            let mut work = frame_3k;
            secondary.apply_unmask_dip_10ms(&mut work, primary.smoothed_presence_rms());
        }

        let mut probe_3k = frame_3k;
        secondary.apply_unmask_dip_10ms(&mut probe_3k, primary.smoothed_presence_rms());
        let cut_3k_rms = frame_rms(&probe_3k);
        assert!(
            cut_3k_rms < raw_3k_rms * 0.80,
            "expected ~2-3 dB reduction @ 3 kHz: raw={raw_3k_rms}, cut={cut_3k_rms}"
        );

        let mut sec_low = SpectralUnmasker::new();
        for _ in 0..10 {
            let mut probe_300 = frame_300;
            sec_low.apply_unmask_dip_10ms(&mut probe_300, primary.smoothed_presence_rms());
        }
        let mut probe_300 = frame_300;
        sec_low.apply_unmask_dip_10ms(&mut probe_300, primary.smoothed_presence_rms());
        let low_ratio = frame_rms(&probe_300) / raw_300_rms;
        assert!(
            (0.95..=1.05).contains(&low_ratio),
            "expected 300 Hz unaffected by 2-4 kHz unmasker, ratio={low_ratio}"
        );
    }

    #[test]
    fn dugan_priority_speaker_keeps_full_gain_even_when_non_priority_is_much_louder() {
        let mut gains = Vec::new();
        // Very quiet solo speaker still gets exact 1.0 unity fast-path
        DuganAutomixer::compute_gains(&[0.0005], &[false], 12.0, &mut gains);
        assert_eq!(gains, vec![1.0]);

        // Quiet priority speaker vs 16x louder non-priority speaker
        DuganAutomixer::compute_gains(&[0.05, 0.80], &[true, false], 7.0, &mut gains);
        let prio_cap = 10.0f32.powf(-7.0 / 20.0);
        assert!(
            (gains[0] - 1.0).abs() < 1e-5,
            "solo priority speaker should stay at 1.0, got {}",
            gains[0]
        );
        assert!(
            gains[1] <= prio_cap + 1e-5,
            "non-priority speaker must not exceed prio_cap ({prio_cap}), got {}",
            gains[1]
        );

        // Two equal priority speakers share 1.0 equally regardless of a loud non-priority speaker
        DuganAutomixer::compute_gains(&[0.2, 0.2, 0.9], &[true, true, false], 12.0, &mut gains);
        assert!((gains[0] - 0.5).abs() < 0.01 && (gains[1] - 0.5).abs() < 0.01);
        let prio_cap_12 = 10.0f32.powf(-12.0 / 20.0);
        assert!(gains[2] <= prio_cap_12 + 1e-5);
    }
}
