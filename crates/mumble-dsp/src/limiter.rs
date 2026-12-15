/// -1.0 dBTP peak ceiling in linear amplitude (10^(-1 / 20)).
pub const LIMITER_CEILING_DBTP: f32 = -1.0;
pub const LIMITER_CEILING_LINEAR: f32 = 0.89125094;
/// 1.5 ms lookahead at 48 kHz = 72 samples.
pub const LOOKAHEAD_SAMPLES_48K: usize = 72;

/// Zero-allocation 1.5 ms lookahead soft limiter enforcing a strict `-1.0 dBTP` ceiling.
/// Supports mono (`channels = 1`) and stereo-linked (`channels = 2`) operation.
pub struct LookaheadSoftLimiter {
    channels: usize,
    ceiling: f32,
    delay: Vec<[f32; 2]>,
    write_idx: usize,
    gain: f32,
    attack_coeff: f32,
    release_coeff: f32,
}

impl LookaheadSoftLimiter {
    pub fn new(sample_rate: u32, channels: usize) -> Self {
        let channels = channels.clamp(1, 2);
        let lookahead = ((sample_rate as usize * 15) / 10_000).clamp(48, 96); // 1.5 ms (~72 @ 48 kHz)
        // Reach ~99% of target attenuation within the lookahead window.
        let attack_coeff = 1.0 - (-4.6 / lookahead as f32).exp();
        // ~50 ms release at sample rate.
        let release_samples = (sample_rate as f32 * 0.050).max(1.0);
        let release_coeff = 1.0 - (-1.0 / release_samples).exp();

        Self {
            channels,
            ceiling: LIMITER_CEILING_LINEAR,
            delay: vec![[0.0; 2]; lookahead],
            write_idx: 0,
            gain: 1.0,
            attack_coeff,
            release_coeff,
        }
    }

    pub fn reset(&mut self) {
        self.delay.fill([0.0; 2]);
        self.write_idx = 0;
        self.gain = 1.0;
    }

    pub fn set_ceiling_dbtp(&mut self, dbtp: f32) {
        self.ceiling = 10.0f32.powf(dbtp.clamp(-12.0, -0.5) / 20.0);
    }

    pub fn ceiling_linear(&self) -> f32 {
        self.ceiling
    }

    #[inline]
    pub fn process_mono_in_place(&mut self, samples: &mut [f32]) {
        debug_assert_eq!(self.channels, 1);
        for s in samples.iter_mut() {
            let x = if s.is_finite() { *s } else { 0.0 };
            let delayed = self.delay[self.write_idx][0];
            self.delay[self.write_idx][0] = x;
            self.write_idx = (self.write_idx + 1) % self.delay.len();

            let mut window_peak = 0.0f32;
            for frame in &self.delay {
                let a = frame[0].abs();
                if a > window_peak {
                    window_peak = a;
                }
            }

            let target_gain = if window_peak > self.ceiling {
                self.ceiling / window_peak
            } else {
                1.0
            };

            if target_gain < self.gain {
                self.gain += (target_gain - self.gain) * self.attack_coeff;
            } else {
                self.gain += (target_gain - self.gain) * self.release_coeff;
            }

            *s = soft_ceiling_clamp(delayed * self.gain, self.ceiling);
        }
    }

    /// Processes interleaved stereo samples `[L0, R0, L1, R1, ...]` with stereo-linked gain.
    #[inline]
    pub fn process_stereo_interleaved_in_place(&mut self, samples: &mut [f32]) {
        debug_assert_eq!(self.channels, 2);
        for pair in samples.as_chunks_mut::<2>().0 {
            let l = if pair[0].is_finite() { pair[0] } else { 0.0 };
            let r = if pair[1].is_finite() { pair[1] } else { 0.0 };

            let delayed = self.delay[self.write_idx];
            self.delay[self.write_idx] = [l, r];
            self.write_idx = (self.write_idx + 1) % self.delay.len();

            let mut window_peak = 0.0f32;
            for frame in &self.delay {
                let a = frame[0].abs().max(frame[1].abs());
                if a > window_peak {
                    window_peak = a;
                }
            }

            let target_gain = if window_peak > self.ceiling {
                self.ceiling / window_peak
            } else {
                1.0
            };

            if target_gain < self.gain {
                self.gain += (target_gain - self.gain) * self.attack_coeff;
            } else {
                self.gain += (target_gain - self.gain) * self.release_coeff;
            }

            pair[0] = soft_ceiling_clamp(delayed[0] * self.gain, self.ceiling);
            pair[1] = soft_ceiling_clamp(delayed[1] * self.gain, self.ceiling);
        }
    }
}

/// Smooth soft-knee safety saturation ensuring output never exceeds `ceiling` (-1 dBTP).
#[inline]
fn soft_ceiling_clamp(x: f32, ceiling: f32) -> f32 {
    if !x.is_finite() {
        return 0.0;
    }
    let abs = x.abs();
    let knee = ceiling * 0.94;
    if abs <= knee {
        x
    } else {
        let headroom = ceiling - knee;
        let excess = abs - knee;
        let saturated = knee + headroom * (excess / headroom).tanh();
        x.signum() * saturated.min(ceiling)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn limiter_enforces_minus_1_dbtp_ceiling_on_hot_transients() {
        let mut lim = LookaheadSoftLimiter::new(48_000, 1);
        let mut samples = vec![0.0f32; 960];
        for (i, s) in samples.iter_mut().enumerate() {
            *s = if (200..400).contains(&i) { 4.5 } else { 0.1 };
        }
        lim.process_mono_in_place(&mut samples);
        let max_out = samples.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        assert!(
            max_out <= LIMITER_CEILING_LINEAR + 1e-6,
            "output exceeded -1 dBTP: {max_out}"
        );
        assert!(max_out > 0.75, "limiter over-attenuated signal: {max_out}");
    }

    #[test]
    fn stereo_limiter_sanitizes_nans_and_caps_peaks() {
        let mut lim = LookaheadSoftLimiter::new(48_000, 2);
        let mut stereo = vec![3.0f32; 480];
        stereo[10] = f32::NAN;
        stereo[11] = f32::INFINITY;
        lim.process_stereo_interleaved_in_place(&mut stereo);
        for &v in &stereo {
            assert!(v.is_finite());
            assert!(v.abs() <= LIMITER_CEILING_LINEAR + 1e-6);
        }
    }

    #[test]
    fn limiter_respects_custom_ceiling_dbtp() {
        let mut lim = LookaheadSoftLimiter::new(48_000, 2);
        lim.set_ceiling_dbtp(-6.0);
        let expected_max = 10.0f32.powf(-6.0 / 20.0) + 1e-3;
        assert!((lim.ceiling_linear() - 10.0f32.powf(-6.0 / 20.0)).abs() < 1e-5);

        let mut stereo = vec![2.5f32; 960];
        lim.process_stereo_interleaved_in_place(&mut stereo);
        for &v in &stereo {
            assert!(v.abs() <= expected_max, "peak {v} exceeded -6 dBTP ({expected_max})");
        }
    }
}
