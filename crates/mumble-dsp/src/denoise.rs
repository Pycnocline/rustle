use std::sync::{Arc, Mutex, Weak};

use deep_filter_rt::tract::{DfParams, DfTract, RuntimeParams};
use ndarray::Array2;

use crate::{FRAME_SAMPLES_10MS, INTERNAL_SAMPLE_RATE};

/// Suppression & dereverberation intensity for shared TX/RX DeepFilterNet3 processing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DeepFilterStrength {
    Off,
    Light12dB,
    #[default]
    Balanced18dB,
    Strong30dB,
    Max,
}

impl DeepFilterStrength {
    #[inline]
    pub const fn is_enabled(self) -> bool {
        !matches!(self, Self::Off)
    }

    #[inline]
    pub const fn atten_lim_db(self) -> f32 {
        match self {
            Self::Off => 0.0,
            Self::Light12dB => 12.0,
            Self::Balanced18dB => 18.0,
            Self::Strong30dB => 30.0,
            Self::Max => 100.0,
        }
    }

    #[inline]
    pub const fn post_filter_beta(self) -> f32 {
        match self {
            Self::Off | Self::Light12dB | Self::Balanced18dB => 0.0,
            Self::Strong30dB => 0.012,
            Self::Max => 0.02,
        }
    }
}

struct SharedDfTemplate {
    template: Mutex<DfTract>,
    /// Serializes `DfTract::process` across clones derived from the same template.
    /// `deep-filter-rt 0.2.0` derives `Clone` on `DfTract`, which shallow-clones
    /// `erb_buf`/`cplx_buf` (`TValue(Arc<Tensor>)`) and mutates them in place inside
    /// `DfTract::encode` via raw pointer cast. Holding this lock around `process()`
    /// eliminates cross-thread data races (e.g. TX vs RX audio threads) while keeping
    /// the compiled ONNX weights (~15-20 MB) shared across instances.
    process_lock: Mutex<()>,
}

static DF_TEMPLATE: Mutex<Option<Weak<SharedDfTemplate>>> = Mutex::new(None);

fn acquire_shared_df_tract() -> Result<(DfTract, Arc<SharedDfTemplate>), String> {
    if let Some(arc) = DF_TEMPLATE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(Weak::upgrade)
    {
        let cloned = arc
            .template
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        return Ok((cloned, arc));
    }

    let r_params = RuntimeParams::default_with_ch(1)
        .with_atten_lim(18.0)
        .with_post_filter(0.02);
    let df_params = DfParams::default();
    let built = DfTract::new(df_params, &r_params).map_err(|e| format!("{e:#}"))?;
    let built_arc = Arc::new(SharedDfTemplate {
        template: Mutex::new(built),
        process_lock: Mutex::new(()),
    });

    let chosen = {
        let mut slot = DF_TEMPLATE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = slot.as_ref().and_then(Weak::upgrade) {
            existing
        } else {
            *slot = Some(Arc::downgrade(&built_arc));
            built_arc
        }
    };
    let cloned = chosen
        .template
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    Ok((cloned, chosen))
}

/// Zero-alloc 2nd-order Butterworth 80 Hz high-pass biquad @ 48 kHz.
struct Hpf80Hz {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

impl Hpf80Hz {
    fn new() -> Self {
        let w0 = std::f32::consts::TAU * 80.0 / INTERNAL_SAMPLE_RATE as f32;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / std::f32::consts::SQRT_2;
        let a0 = 1.0 + alpha;
        let b0 = ((1.0 + cos_w0) * 0.5) / a0;
        let b1 = -(1.0 + cos_w0) / a0;
        let b2 = b0;
        let a1 = (-2.0 * cos_w0) / a0;
        let a2 = (1.0 - alpha) / a0;
        Self {
            b0,
            b1,
            b2,
            a1,
            a2,
            z1: 0.0,
            z2: 0.0,
        }
    }

    fn process_in_place(&mut self, frame: &mut [f32; FRAME_SAMPLES_10MS]) {
        let (b0, b1, b2, a1, a2) = (self.b0, self.b1, self.b2, self.a1, self.a2);
        let (mut z1, mut z2) = (self.z1, self.z2);
        for s in frame.iter_mut() {
            let x = if s.is_finite() { *s } else { 0.0 };
            let y = b0 * x + z1;
            z1 = b1 * x - a1 * y + z2;
            z2 = b2 * x - a2 * y;
            *s = if y.is_finite() { y } else { 0.0 };
        }
        self.z1 = if z1.is_finite() { z1 } else { 0.0 };
        self.z2 = if z2.is_finite() { z2 } else { 0.0 };
    }
}

/// Real-time pure-Rust DeepFilterNet3 denoiser + dereverberator (48 kHz / 10 ms frames).
/// Clones immutable compiled ONNX plan weights from a lazy global cache so multiple
/// TX/RX instances share weights in RAM while keeping strictly isolated GRU/STFT state.
pub struct DeepFilterEngine {
    hpf: Option<Hpf80Hz>,
    df: DfTract,
    shared_template: Arc<SharedDfTemplate>,
    strength: DeepFilterStrength,
    in_arr: Array2<f32>,
    out_arr: Array2<f32>,
    last_lsnr_db: f32,
}

impl DeepFilterEngine {
    pub fn new(strength: DeepFilterStrength, enable_hpf: bool) -> Result<Self, String> {
        let (mut df, shared_template) = acquire_shared_df_tract()?;
        let ch = df.ch;
        let hop = df.hop_size;
        df.set_atten_lim(strength.atten_lim_db());
        df.set_pf_beta(strength.post_filter_beta());
        Ok(Self {
            hpf: enable_hpf.then(Hpf80Hz::new),
            df,
            shared_template,
            strength,
            in_arr: Array2::zeros((ch, hop)),
            out_arr: Array2::zeros((ch, hop)),
            last_lsnr_db: 0.0,
        })
    }

    #[inline]
    pub const fn strength(&self) -> DeepFilterStrength {
        self.strength
    }

    pub fn set_strength(&mut self, strength: DeepFilterStrength) {
        if self.strength != strength {
            self.strength = strength;
            self.df.set_atten_lim(strength.atten_lim_db());
            self.df.set_pf_beta(strength.post_filter_beta());
            if !strength.is_enabled() {
                self.last_lsnr_db = 35.0;
            }
        }
    }

    pub fn reset(&mut self) {
        let mut fresh = self
            .shared_template
            .template
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        fresh.set_atten_lim(self.strength.atten_lim_db());
        fresh.set_pf_beta(self.strength.post_filter_beta());
        self.df = fresh;
        if self.hpf.is_some() {
            self.hpf = Some(Hpf80Hz::new());
        }
        self.in_arr.fill(0.0);
        self.out_arr.fill(0.0);
        self.last_lsnr_db = if self.strength.is_enabled() { 0.0 } else { 35.0 };
    }

    #[inline]
    pub const fn last_lsnr_db(&self) -> f32 {
        self.last_lsnr_db
    }

    /// Enhances one 10 ms (`480`-sample) 48 kHz mono frame in place and returns the estimated
    /// neural local SNR (`dB`) from DeepFilterNet3.
    pub fn process_10ms(&mut self, frame: &mut [f32; FRAME_SAMPLES_10MS]) -> f32 {
        if let Some(hpf) = self.hpf.as_mut() {
            hpf.process_in_place(frame);
        }
        if !self.strength.is_enabled() {
            self.last_lsnr_db = 35.0;
            return 35.0;
        }
        if let Some(dst) = self.in_arr.as_slice_mut() {
            let n = dst.len().min(FRAME_SAMPLES_10MS);
            for (d, &s) in dst[..n].iter_mut().zip(&frame[..n]) {
                *d = if s.is_finite() {
                    s.clamp(-0.99, 0.99)
                } else {
                    0.0
                };
            }
        }
        let res = {
            let _guard = self
                .shared_template
                .process_lock
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            self.df.process(self.in_arr.view(), self.out_arr.view_mut())
        };
        match res {
            Ok(lsnr) => {
                self.last_lsnr_db = lsnr;
                if let Some(src) = self.out_arr.as_slice() {
                    let n = src.len().min(FRAME_SAMPLES_10MS);
                    for (dst, &s) in frame[..n].iter_mut().zip(&src[..n]) {
                        *dst = if s.is_finite() { s } else { 0.0 };
                    }
                }
                lsnr
            }
            Err(_) => self.last_lsnr_db,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    fn lcg_noise_frame(state: &mut u32, amp: f32) -> [f32; FRAME_SAMPLES_10MS] {
        let mut frame = [0.0f32; FRAME_SAMPLES_10MS];
        for s in &mut frame {
            *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let u = ((*state >> 8) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0;
            *s = u * amp;
        }
        frame
    }

    #[test]
    fn deepfilternet3_clones_cleanly_and_suppresses_stationary_noise() {
        let mut df_light = DeepFilterEngine::new(DeepFilterStrength::Light12dB, true).unwrap();
        let mut df_max = DeepFilterEngine::new(DeepFilterStrength::Max, true).unwrap();

        let mut seed_a = 0xCAFE_BABEu32;
        let mut seed_b = 0xCAFE_BABEu32;
        let mut sq_raw = 0.0f32;
        let mut sq_light = 0.0f32;
        let mut sq_max = 0.0f32;
        let mut tail_samples = 0usize;

        for step in 0..80usize {
            let mut f_a = lcg_noise_frame(&mut seed_a, 0.06);
            let mut f_b = lcg_noise_frame(&mut seed_b, 0.06);
            if step >= 50 {
                sq_raw += f_a.iter().map(|s| s * s).sum::<f32>();
                tail_samples += FRAME_SAMPLES_10MS;
            }
            df_light.process_10ms(&mut f_a);
            df_max.process_10ms(&mut f_b);
            assert!(f_a.iter().all(|s| s.is_finite()));
            assert!(f_b.iter().all(|s| s.is_finite()));
            if step >= 50 {
                sq_light += f_a.iter().map(|s| s * s).sum::<f32>();
                sq_max += f_b.iter().map(|s| s * s).sum::<f32>();
            }
        }

        let rms_raw = (sq_raw / tail_samples as f32).sqrt();
        let rms_light = (sq_light / tail_samples as f32).sqrt();
        let rms_max = (sq_max / tail_samples as f32).sqrt();

        assert!(
            rms_light < rms_raw * 0.60,
            "expected Light DeepFilterNet3 to suppress noise: raw={rms_raw}, light={rms_light}"
        );
        assert!(
            rms_max < rms_light * 0.70,
            "expected Max DeepFilterNet3 stronger than Light: light={rms_light}, max={rms_max}"
        );
    }

    #[test]
    fn deepfilternet3_preserves_speech_like_harmonics_and_updates_strength_live() {
        let mut df = DeepFilterEngine::new(DeepFilterStrength::Balanced18dB, false).unwrap();
        let mut phase = 0usize;
        let mut out_rms = 0.0f32;
        let mut count = 0usize;

        for step in 0..45usize {
            let mut frame = [0.0f32; FRAME_SAMPLES_10MS];
            for s in &mut frame {
                let t = phase as f32 / 48_000.0;
                phase += 1;
                let f0 = 165.0 + 15.0 * (TAU * 3.0 * t).sin();
                *s = (TAU * f0 * t).sin() * 0.14
                    + (TAU * 2.0 * f0 * t).sin() * 0.09
                    + (TAU * 3.0 * f0 * t).sin() * 0.05;
            }
            if step == 20 {
                df.set_strength(DeepFilterStrength::Strong30dB);
                assert_eq!(df.strength(), DeepFilterStrength::Strong30dB);
            }
            let _lsnr = df.process_10ms(&mut frame);
            assert!(frame.iter().all(|s| s.is_finite()));
            if step >= 25 {
                out_rms += frame.iter().map(|s| s * s).sum::<f32>();
                count += FRAME_SAMPLES_10MS;
            }
        }
        let rms = (out_rms / count as f32).sqrt();
        assert!(rms > 0.04, "speech-like harmonics should pass cleanly, got rms={rms}");
    }

    #[test]
    fn deepfilternet3_concurrent_clones_stay_isolated_and_deterministic() {
        use std::sync::{Arc, Barrier};
        use std::thread;

        let make_speech_frames = || -> Vec<[f32; FRAME_SAMPLES_10MS]> {
            let mut frames = Vec::with_capacity(50);
            let mut phase = 0usize;
            for _ in 0..50usize {
                let mut frame = [0.0f32; FRAME_SAMPLES_10MS];
                for s in &mut frame {
                    let t = phase as f32 / 48_000.0;
                    phase += 1;
                    let f0 = 165.0 + 15.0 * (TAU * 3.0 * t).sin();
                    *s = (TAU * f0 * t).sin() * 0.14
                        + (TAU * 2.0 * f0 * t).sin() * 0.09
                        + (TAU * 3.0 * f0 * t).sin() * 0.05;
                }
                frames.push(frame);
            }
            frames
        };

        let run_speech = move |mut engine: DeepFilterEngine| -> (Vec<[f32; FRAME_SAMPLES_10MS]>, f32) {
            let mut frames = make_speech_frames();
            let mut last_lsnr = 0.0f32;
            for f in &mut frames {
                last_lsnr = engine.process_10ms(f);
            }
            (frames[40..].to_vec(), last_lsnr)
        };

        let ref_engine = DeepFilterEngine::new(DeepFilterStrength::Balanced18dB, false).unwrap();
        let (ref_tail, ref_lsnr) = run_speech(ref_engine);

        let barrier = Arc::new(Barrier::new(2));
        let eng_a = DeepFilterEngine::new(DeepFilterStrength::Balanced18dB, false).unwrap();
        let eng_b = DeepFilterEngine::new(DeepFilterStrength::Strong30dB, false).unwrap();

        let b_a = Arc::clone(&barrier);
        let handle_a = thread::spawn(move || {
            b_a.wait();
            run_speech(eng_a)
        });

        let b_b = Arc::clone(&barrier);
        let handle_b = thread::spawn(move || {
            let mut engine = eng_b;
            let mut seed = 0xDEAD_BEEFu32;
            b_b.wait();
            for step in 0..60usize {
                let mut f = if step % 2 == 0 {
                    lcg_noise_frame(&mut seed, 0.08)
                } else {
                    [0.0f32; FRAME_SAMPLES_10MS]
                };
                let _ = engine.process_10ms(&mut f);
            }
        });

        let (conc_tail, conc_lsnr) = handle_a.join().expect("thread A panicked");
        handle_b.join().expect("thread B panicked");

        let mut max_sample_diff = 0.0f32;
        for (rf, cf) in ref_tail.iter().zip(conc_tail.iter()) {
            for (&r, &c) in rf.iter().zip(cf.iter()) {
                max_sample_diff = max_sample_diff.max((r - c).abs());
            }
        }
        let lsnr_diff = (ref_lsnr - conc_lsnr).abs();
        assert!(
            max_sample_diff < 1e-6,
            "concurrent DfTract clones corrupted output: max_sample_diff={max_sample_diff}"
        );
        assert!(
            lsnr_diff < 1e-5,
            "concurrent DfTract clones corrupted LSNR: ref={ref_lsnr}, conc={conc_lsnr}"
        );
    }
}
