use crate::{FRAME_SAMPLES_10MS, INTERNAL_SAMPLE_RATE};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DeEsserMode {
    Off,
    #[default]
    Gentle,
    Strong,
}

#[derive(Debug, Clone, Copy)]
struct BandpassBiquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

impl BandpassBiquad {
    fn new(center_hz: f32, q: f32) -> Self {
        let w0 = std::f32::consts::TAU * center_hz / INTERNAL_SAMPLE_RATE as f32;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * q.max(0.1));
        let a0 = 1.0 + alpha;
        Self {
            b0: alpha / a0,
            b1: 0.0,
            b2: -alpha / a0,
            a1: (-2.0 * cos_w0) / a0,
            a2: (1.0 - alpha) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }

    #[inline]
    fn process(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        if y.is_finite() { y } else { 0.0 }
    }
}

/// Zero-alloc split-band vocal De-Esser targeting harsh `5–8 kHz` sibilance while leaving
/// `1 kHz` fundamental voice energy completely untouched.
pub struct VocalDeEsser {
    mode: DeEsserMode,
    sibilance_bp: BandpassBiquad,
    body_bp: BandpassBiquad,
    sib_env: f32,
    body_env: f32,
    gain: f32,
    attack_coeff: f32,
    release_coeff: f32,
}

impl VocalDeEsser {
    pub fn new(mode: DeEsserMode) -> Self {
        let sr = INTERNAL_SAMPLE_RATE as f32;
        Self {
            mode,
            sibilance_bp: BandpassBiquad::new(6_500.0, 1.6),
            body_bp: BandpassBiquad::new(1_200.0, 0.7),
            sib_env: 0.0,
            body_env: 0.0,
            gain: 1.0,
            attack_coeff: 1.0 - (-1.0 / (sr * 0.0015)).exp(),
            release_coeff: 1.0 - (-1.0 / (sr * 0.030)).exp(),
        }
    }

    pub fn set_mode(&mut self, mode: DeEsserMode) {
        self.mode = mode;
        if mode == DeEsserMode::Off {
            self.gain = 1.0;
        }
    }

    pub fn reset(&mut self) {
        self.sibilance_bp.reset();
        self.body_bp.reset();
        self.sib_env = 0.0;
        self.body_env = 0.0;
        self.gain = 1.0;
    }

    pub fn process_10ms_in_place(&mut self, frame: &mut [f32; FRAME_SAMPLES_10MS]) {
        if self.mode == DeEsserMode::Off {
            return;
        }

        let (abs_thresh, ratio_thresh, max_atten): (f32, f32, f32) = match self.mode {
            DeEsserMode::Off => return,
            DeEsserMode::Gentle => (0.020, 0.42, 0.45),  // ~ -34 dBFS, max ~ -6.9 dB cut
            DeEsserMode::Strong => (0.012, 0.30, 0.28),  // ~ -38 dBFS, max ~ -11 dB cut
        };

        for s in frame.iter_mut() {
            let x = if s.is_finite() { *s } else { 0.0 };
            let sib = self.sibilance_bp.process(x);
            let body = self.body_bp.process(x);

            let sib_abs = sib.abs();
            let sib_alpha = if sib_abs > self.sib_env {
                self.attack_coeff
            } else {
                self.release_coeff
            };
            self.sib_env += (sib_abs - self.sib_env) * sib_alpha;

            let body_abs = body.abs();
            let body_alpha = if body_abs > self.body_env {
                self.attack_coeff
            } else {
                self.release_coeff
            };
            self.body_env += (body_abs - self.body_env) * body_alpha;

            let thresh = abs_thresh.max(self.body_env * ratio_thresh);
            let target_gain = if self.sib_env > thresh {
                (thresh / self.sib_env).clamp(max_atten, 1.0)
            } else {
                1.0
            };

            let gain_alpha = if target_gain < self.gain {
                self.attack_coeff
            } else {
                self.release_coeff
            };
            self.gain += (target_gain - self.gain) * gain_alpha;

            // Parallel split-band attenuation: reduce ONLY the 5-8 kHz component
            let out = x - (1.0 - self.gain) * sib;
            *s = if out.is_finite() { out } else { 0.0 };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    fn sine_rms_after(mode: DeEsserMode, freq_hz: f32, amp: f32) -> f32 {
        let mut de = VocalDeEsser::new(mode);
        let mut phase = 0usize;
        let mut tail_sq = 0.0f32;
        let mut count = 0usize;
        for step in 0..16usize {
            let mut frame = [0.0f32; FRAME_SAMPLES_10MS];
            for s in &mut frame {
                let t = phase as f32 / 48_000.0;
                phase += 1;
                *s = (TAU * freq_hz * t).sin() * amp;
            }
            de.process_10ms_in_place(&mut frame);
            if step >= 8 {
                tail_sq += frame.iter().map(|v| v * v).sum::<f32>();
                count += FRAME_SAMPLES_10MS;
            }
        }
        (tail_sq / count as f32).sqrt()
    }

    #[test]
    fn deesser_attenuates_harsh_sibilance_and_leaves_1khz_transparent() {
        let sib_off = sine_rms_after(DeEsserMode::Off, 6_500.0, 0.25);
        let sib_gentle = sine_rms_after(DeEsserMode::Gentle, 6_500.0, 0.25);
        let sib_strong = sine_rms_after(DeEsserMode::Strong, 6_500.0, 0.25);

        assert!(
            sib_gentle < sib_off * 0.65,
            "expected >=3.7 dB sibilance cut in Gentle mode: off={sib_off}, gentle={sib_gentle}"
        );
        assert!(
            sib_strong < sib_gentle * 0.78,
            "expected Strong mode stronger than Gentle: gentle={sib_gentle}, strong={sib_strong}"
        );

        let body_off = sine_rms_after(DeEsserMode::Off, 1_000.0, 0.25);
        let body_strong = sine_rms_after(DeEsserMode::Strong, 1_000.0, 0.25);
        let body_ratio = body_strong / body_off;
        assert!(
            (0.95..=1.05).contains(&body_ratio),
            "1 kHz fundamental should pass untouched, ratio={body_ratio}"
        );
    }
}
