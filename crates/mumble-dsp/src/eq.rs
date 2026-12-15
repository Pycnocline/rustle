/// Lightweight stereo voice EQ presets (`48 kHz`, zero heap allocation).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RxEqPreset {
    #[default]
    Flat,
    VoiceClarity,
    WarmSoft,
}

#[derive(Debug, Clone, Copy)]
struct StereoBiquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: [f32; 2],
    z2: [f32; 2],
}

impl StereoBiquad {
    fn from_coeffs(b0: f64, b1: f64, b2: f64, a0: f64, a1: f64, a2: f64) -> Self {
        Self {
            b0: (b0 / a0) as f32,
            b1: (b1 / a0) as f32,
            b2: (b2 / a0) as f32,
            a1: (a1 / a0) as f32,
            a2: (a2 / a0) as f32,
            z1: [0.0; 2],
            z2: [0.0; 2],
        }
    }

    /// 2nd-order Butterworth high-pass filter.
    fn hpf(freq_hz: f64, fs: f64) -> Self {
        let w0 = std::f64::consts::TAU * freq_hz / fs;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / std::f64::consts::SQRT_2;
        Self::from_coeffs(
            (1.0 + cos_w0) * 0.5,
            -(1.0 + cos_w0),
            (1.0 + cos_w0) * 0.5,
            1.0 + alpha,
            -2.0 * cos_w0,
            1.0 - alpha,
        )
    }

    /// Peaking EQ biquad (Audio EQ Cookbook).
    fn peaking(freq_hz: f64, q: f64, gain_db: f64, fs: f64) -> Self {
        let a = 10.0f64.powf(gain_db / 40.0);
        let w0 = std::f64::consts::TAU * freq_hz / fs;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * q);
        Self::from_coeffs(
            1.0 + alpha * a,
            -2.0 * cos_w0,
            1.0 - alpha * a,
            1.0 + alpha / a,
            -2.0 * cos_w0,
            1.0 - alpha / a,
        )
    }

    /// High-shelf EQ biquad (Audio EQ Cookbook).
    fn high_shelf(freq_hz: f64, slope: f64, gain_db: f64, fs: f64) -> Self {
        let a = 10.0f64.powf(gain_db / 40.0);
        let w0 = std::f64::consts::TAU * freq_hz / fs;
        let cos_w0 = w0.cos();
        let sin_w0 = w0.sin();
        let alpha = (sin_w0 * 0.5) * ((a + 1.0 / a) * (1.0 / slope - 1.0) + 2.0).sqrt();
        let sqrt_a2_alpha = 2.0 * a.sqrt() * alpha;
        Self::from_coeffs(
            a * ((a + 1.0) + (a - 1.0) * cos_w0 + sqrt_a2_alpha),
            -2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w0),
            a * ((a + 1.0) + (a - 1.0) * cos_w0 - sqrt_a2_alpha),
            (a + 1.0) - (a - 1.0) * cos_w0 + sqrt_a2_alpha,
            2.0 * ((a - 1.0) - (a + 1.0) * cos_w0),
            (a + 1.0) - (a - 1.0) * cos_w0 - sqrt_a2_alpha,
        )
    }

    fn reset(&mut self) {
        self.z1 = [0.0; 2];
        self.z2 = [0.0; 2];
    }

    #[inline]
    fn process(&mut self, ch: usize, x: f32) -> f32 {
        let y = self.b0 * x + self.z1[ch];
        self.z1[ch] = self.b1 * x - self.a1 * y + self.z2[ch];
        self.z2[ch] = self.b2 * x - self.a2 * y;
        y
    }
}

/// Master stereo voice equalizer applied immediately before the `-dBTP` soft limiter.
pub struct StereoVoiceEq {
    preset: RxEqPreset,
    clarity_stages: [StereoBiquad; 2],
    warm_stages: [StereoBiquad; 2],
}

impl StereoVoiceEq {
    const FS: f64 = 48_000.0;

    pub fn new(preset: RxEqPreset) -> Self {
        Self {
            preset,
            clarity_stages: [
                StereoBiquad::hpf(85.0, Self::FS),
                StereoBiquad::peaking(2800.0, 1.0, 2.5, Self::FS),
            ],
            warm_stages: [
                StereoBiquad::peaking(220.0, 0.9, 1.0, Self::FS),
                StereoBiquad::high_shelf(4200.0, 0.8, -3.5, Self::FS),
            ],
        }
    }

    pub fn set_preset(&mut self, preset: RxEqPreset) {
        if self.preset != preset {
            self.preset = preset;
            self.reset();
        }
    }

    pub fn reset(&mut self) {
        for s in &mut self.clarity_stages {
            s.reset();
        }
        for s in &mut self.warm_stages {
            s.reset();
        }
    }

    #[inline]
    pub fn process_stereo_interleaved_in_place(&mut self, samples: &mut [f32]) {
        match self.preset {
            RxEqPreset::Flat => {}
            RxEqPreset::VoiceClarity => {
                for pair in samples.as_chunks_mut::<2>().0 {
                    for (ch, s) in pair.iter_mut().enumerate() {
                        let x = if s.is_finite() { *s } else { 0.0 };
                        let y1 = self.clarity_stages[0].process(ch, x);
                        *s = self.clarity_stages[1].process(ch, y1);
                    }
                }
            }
            RxEqPreset::WarmSoft => {
                for pair in samples.as_chunks_mut::<2>().0 {
                    for (ch, s) in pair.iter_mut().enumerate() {
                        let x = if s.is_finite() { *s } else { 0.0 };
                        let y1 = self.warm_stages[0].process(ch, x);
                        *s = self.warm_stages[1].process(ch, y1);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    #[test]
    fn flat_is_exact_passthrough() {
        let mut eq = StereoVoiceEq::new(RxEqPreset::Flat);
        let original: Vec<f32> = (0..960)
            .map(|i| ((i as f32) * 0.13).sin() * 0.4)
            .collect();
        let mut buf = original.clone();
        eq.process_stereo_interleaved_in_place(&mut buf);
        assert_eq!(buf, original);
    }

    #[test]
    fn clarity_and_warm_stay_finite_and_bounded() {
        let mut clarity = StereoVoiceEq::new(RxEqPreset::VoiceClarity);
        let mut warm = StereoVoiceEq::new(RxEqPreset::WarmSoft);

        let mut s1 = [0.0f32; 960];
        let mut s2 = [0.0f32; 960];
        for (i, frame) in s1.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            let v = (TAU * 2800.0 * i as f32 / 48_000.0).sin() * 0.25;
            *frame = [v, v];
        }
        s2.copy_from_slice(&s1);

        clarity.process_stereo_interleaved_in_place(&mut s1);
        warm.process_stereo_interleaved_in_place(&mut s2);

        assert!(s1.iter().all(|v| v.is_finite() && v.abs() < 1.0));
        assert!(s2.iter().all(|v| v.is_finite() && v.abs() < 1.0));

        // 2.8 kHz should be stronger under VoiceClarity than WarmSoft
        let e1: f32 = s1.iter().map(|v| v * v).sum();
        let e2: f32 = s2.iter().map(|v| v * v).sum();
        assert!(e1 > e2, "expected clarity e1={e1} > warm e2={e2}");
    }
}
