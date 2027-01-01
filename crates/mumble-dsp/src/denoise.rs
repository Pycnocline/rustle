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
        .with_post_filter(0.0)
        .with_thresholds(-13.5, 30.0, 20.0);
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

const DF_COND_TARGET_RMS: f32 = 0.095; // ~ -20.5 dBFS: normal speech stays at unity 1.0x
const DF_COND_MIN_ACTIVE_RMS: f32 = 1.0e-3; // -60 dBFS floor so silence does not ramp gain
const DF_COND_MIN_ENV: f32 = 0.0079; // yields up to ~12x boost for -42 dBFS mics
const DF_COND_MAX_GAIN: f32 = 12.0; // +21.6 dB max pre-conditioning boost
const DF_SKIP_MEAN_SQ_THRESH: f32 = 1e-7; // matches deep-filter-rt tract.rs silence skip threshold
const DF_SKIP_FRAME_LIMIT: usize = 5; // matches deep-filter-rt tract.rs skip_counter > 5
const DF_DELAY_FRAMES: usize = 3; // DfTract::delay() == 1440 samples == 3 x 10 ms frames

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
    level_env: f32,
    has_level_env: bool,
    warmup_frames: u8,
    pre_gain: f32,
    gain_delay: [(f32, f32); DF_DELAY_FRAMES],
    df_skip_counter: usize,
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
            level_env: DF_COND_TARGET_RMS,
            has_level_env: false,
            warmup_frames: 0,
            pre_gain: 1.0,
            gain_delay: [(1.0, 1.0); DF_DELAY_FRAMES],
            df_skip_counter: 0,
        })
    }

    #[inline]
    fn reset_conditioning(&mut self) {
        self.level_env = DF_COND_TARGET_RMS;
        self.has_level_env = false;
        self.warmup_frames = 0;
        self.pre_gain = 1.0;
        self.gain_delay = [(1.0, 1.0); DF_DELAY_FRAMES];
    }

    #[inline]
    pub const fn strength(&self) -> DeepFilterStrength {
        self.strength
    }

    pub fn set_strength(&mut self, strength: DeepFilterStrength) {
        if self.strength != strength {
            let was_enabled = self.strength.is_enabled();
            self.strength = strength;
            self.df.set_atten_lim(strength.atten_lim_db());
            self.df.set_pf_beta(strength.post_filter_beta());
            if !strength.is_enabled() {
                self.last_lsnr_db = 35.0;
                self.reset_conditioning();
            } else if !was_enabled {
                self.reset();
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
        self.df_skip_counter = 0;
        self.reset_conditioning();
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

        let mut sum_sq = 0.0f32;
        let mut frame_peak = 0.0f32;
        for &s in frame.iter() {
            let x = if s.is_finite() { s } else { 0.0 };
            sum_sq += x * x;
            let a = x.abs();
            if a > frame_peak {
                frame_peak = a;
            }
        }
        let frame_rms = (sum_sq / FRAME_SAMPLES_10MS as f32).sqrt();

        if frame_rms > DF_COND_MIN_ACTIVE_RMS {
            let level_meas = frame_rms.max(frame_peak * 0.35);
            if !self.has_level_env {
                self.level_env = level_meas;
                self.has_level_env = true;
            } else if level_meas > self.level_env {
                self.level_env = self.level_env * 0.75 + level_meas * 0.25;
            } else {
                self.level_env = self.level_env * 0.996 + level_meas * 0.004;
            }
            if self.warmup_frames < 30 {
                self.warmup_frames += 1;
            }
        }

        let target_gain =
            (DF_COND_TARGET_RMS / self.level_env.max(DF_COND_MIN_ENV)).clamp(1.0, DF_COND_MAX_GAIN);
        let (max_up, max_down) = if self.warmup_frames < 30 {
            (1.12, 0.85)
        } else {
            (1.02, 0.94)
        };
        let mut next_gain = target_gain
            .min(self.pre_gain * max_up)
            .max(self.pre_gain * max_down)
            .clamp(1.0, DF_COND_MAX_GAIN);
        if frame_peak * next_gain > 0.88 {
            next_gain = (0.88 / frame_peak.max(1e-6)).clamp(1.0, next_gain);
        }
        let start_g = self.pre_gain;
        self.pre_gain = next_gain;

        let mut in_sum_sq = 0.0f32;
        if let Some(in_dst) = self.in_arr.as_slice_mut() {
            let n = in_dst.len().min(FRAME_SAMPLES_10MS);
            let inv_n = 1.0 / FRAME_SAMPLES_10MS as f32;
            for (i, (d, &s)) in in_dst[..n].iter_mut().zip(&frame[..n]).enumerate() {
                let x = if s.is_finite() { s } else { 0.0 };
                let g = start_g + (next_gain - start_g) * ((i + 1) as f32 * inv_n);
                let y = (x * g).clamp(-0.99, 0.99);
                *d = y;
                in_sum_sq += y * y;
            }
        }
        let in_mean_sq = in_sum_sq / FRAME_SAMPLES_10MS as f32;
        if in_mean_sq < DF_SKIP_MEAN_SQ_THRESH {
            self.df_skip_counter = self.df_skip_counter.saturating_add(1);
        } else {
            self.df_skip_counter = 0;
        }
        let df_skipped = self.df_skip_counter > DF_SKIP_FRAME_LIMIT;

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
                if df_skipped {
                    // Keep gain_delay phase-locked to DfTract::rolling_spec_buf_x when it skips processing.
                    frame.fill(0.0);
                } else {
                    let (out_start_g, out_end_g) = self.gain_delay[0];
                    self.gain_delay[0] = self.gain_delay[1];
                    self.gain_delay[1] = self.gain_delay[2];
                    self.gain_delay[2] = (start_g, next_gain);
                    if let Some(src) = self.out_arr.as_slice() {
                        let n = src.len().min(FRAME_SAMPLES_10MS);
                        let inv_n = 1.0 / FRAME_SAMPLES_10MS as f32;
                        for (i, (dst, &s)) in frame[..n].iter_mut().zip(&src[..n]).enumerate() {
                            let u = (i + 1) as f32 * inv_n;
                            let inv_g = 1.0 / (out_start_g + (out_end_g - out_start_g) * u).max(1.0);
                            *dst = if s.is_finite() { s * inv_g } else { 0.0 };
                        }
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

    fn synth_syllabic_speech_frames(target_rms: f32, n_frames: usize) -> Vec<[f32; FRAME_SAMPLES_10MS]> {
        const VOWELS: [(f32, f32, f32); 4] = [
            (730.0, 1090.0, 2440.0),
            (270.0, 2290.0, 3010.0),
            (530.0, 1840.0, 2480.0),
            (300.0, 870.0, 2240.0),
        ];
        let sr = 48_000.0f32;
        let mut raw = vec![0.0f32; n_frames * FRAME_SAMPLES_10MS];
        let mut phase = 0.0f32;
        let mut seed = 0x1357_2468u32;
        let mut active_sq = 0.0f32;
        let mut active_n = 0usize;

        for (i, s) in raw.iter_mut().enumerate() {
            let t = i as f32 / sr;
            let syl = ((t * 4.0) as usize) % VOWELS.len();
            let frac = (t * 4.0).fract();
            let (f1, f2, f3) = VOWELS[syl];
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
            let fric = if frac < 0.10 { wn * 0.10 * env } else { 0.0 };
            let sample = v * env + fric;
            *s = sample;
            if (0.15..0.70).contains(&frac) {
                active_sq += sample * sample;
                active_n += 1;
            }
        }
        let active_rms = (active_sq / active_n.max(1) as f32).sqrt().max(1e-6);
        let gain = target_rms / active_rms;
        raw.as_chunks::<FRAME_SAMPLES_10MS>()
            .0
            .iter()
            .map(|c| {
                let mut f = [0.0f32; FRAME_SAMPLES_10MS];
                for (dst, &src) in f.iter_mut().zip(c) {
                    *dst = (src * gain).clamp(-0.95, 0.95);
                }
                f
            })
            .collect()
    }

    #[test]
    fn deepfilternet3_preserves_quiet_clean_speech_without_chopping() {
        let eval_case = |strength: DeepFilterStrength, target_rms: f32, _label: &str| {
            let mut df = DeepFilterEngine::new(strength, true).unwrap();
            let frames = synth_syllabic_speech_frames(target_rms, 200);
            let mut in_sq = 0.0f32;
            let mut out_sq = 0.0f32;
            let mut active_checked = 0usize;
            let mut dropout_frames = 0usize;
            let mut lsnr_sum = 0.0f32;

            for (step, mut frame) in frames.into_iter().enumerate() {
                let frac = ((step as f32 * 0.01) * 4.0).fract();
                let f_in_rms =
                    (frame.iter().map(|s| s * s).sum::<f32>() / FRAME_SAMPLES_10MS as f32).sqrt();
                let lsnr = df.process_10ms(&mut frame);
                let f_out_rms =
                    (frame.iter().map(|s| s * s).sum::<f32>() / FRAME_SAMPLES_10MS as f32).sqrt();
                assert!(frame.iter().all(|s| s.is_finite()));

                // Evaluate steady syllable centers after initial warm-up (accounting for 30 ms DF3 delay)
                if step >= 25 && (0.25..0.68).contains(&frac) && f_in_rms > target_rms * 0.3 {
                    in_sq += f_in_rms * f_in_rms;
                    out_sq += f_out_rms * f_out_rms;
                    lsnr_sum += lsnr;
                    active_checked += 1;
                    if f_out_rms < f_in_rms * 0.15 {
                        dropout_frames += 1;
                    }
                }
            }
            let ratio = (out_sq / active_checked.max(1) as f32).sqrt()
                / (in_sq / active_checked.max(1) as f32).sqrt().max(1e-6);
            let mean_lsnr = lsnr_sum / active_checked.max(1) as f32;
            (ratio, mean_lsnr, dropout_frames, active_checked, df.pre_gain)
        };

        let (ratio_m20, lsnr_m20, drop_m20, _, _) =
            eval_case(DeepFilterStrength::Balanced18dB, 0.10, "balanced@-20dBFS");
        let (ratio_m42, lsnr_m42, drop_m42, chk_m42, gain_m42) =
            eval_case(DeepFilterStrength::Balanced18dB, 0.00794, "balanced@-42dBFS");
        let (ratio_s32, lsnr_s32, drop_s32, chk_s32, gain_s32) =
            eval_case(DeepFilterStrength::Strong30dB, 0.02512, "strong@-32dBFS");

        assert!(gain_m42 > 3.0, "expected pre_gain to adapt up for -42 dBFS mic, got {gain_m42:.2}");
        assert!(gain_s32 > 2.0, "expected pre_gain to adapt up for -32 dBFS mic, got {gain_s32:.2}");
        assert!(
            ratio_m42 >= ratio_m20 * 0.80,
            "quiet -42 dBFS speech degraded vs -20 dBFS ref: m42={ratio_m42:.3}, m20={ratio_m20:.3}"
        );
        assert!(
            lsnr_m42 >= lsnr_m20 - 1.5,
            "quiet -42 dBFS LSNR dropped vs -20 dBFS ref: m42={lsnr_m42:.2}, m20={lsnr_m20:.2}"
        );
        assert!(
            drop_m42 <= drop_m20 + 5,
            "quiet -42 dBFS introduced extra dropouts: m42={drop_m42}/{chk_m42}, m20={drop_m20}"
        );
        assert!(
            ratio_s32 >= ratio_m20 * 0.70,
            "quiet -32 dBFS speech (Strong) degraded vs ref: s32={ratio_s32:.3}, m20={ratio_m20:.3}"
        );
        assert!(
            lsnr_s32 >= lsnr_m20 - 2.0 && drop_s32 <= drop_m20 + 10,
            "quiet -32 dBFS (Strong) unstable: lsnr={lsnr_s32:.2} (ref {lsnr_m20:.2}), dropouts={drop_s32}/{chk_s32} (ref {drop_m20})"
        );
    }

    #[test]
    fn deepfilternet3_max_zero_masks_pure_noise_deeply() {
        let mut df_max = DeepFilterEngine::new(DeepFilterStrength::Max, true).unwrap();
        let mut seed = 0x51A7_E9C3u32;
        let mut raw_sq = 0.0f32;
        let mut out_sq = 0.0f32;
        let mut tail_n = 0usize;

        for step in 0..120usize {
            let mut frame = lcg_noise_frame(&mut seed, 0.06);
            if step >= 60 {
                raw_sq += frame.iter().map(|s| s * s).sum::<f32>();
                tail_n += FRAME_SAMPLES_10MS;
            }
            df_max.process_10ms(&mut frame);
            assert!(frame.iter().all(|s| s.is_finite()));
            if step >= 60 {
                out_sq += frame.iter().map(|s| s * s).sum::<f32>();
            }
        }
        let raw_rms = (raw_sq / tail_n as f32).sqrt();
        let out_rms = (out_sq / tail_n as f32).sqrt();
        assert!(
            out_rms < raw_rms * 0.01,
            "expected Max DF3 to zero-mask pure noise >40 dB: raw={raw_rms:.6}, out={out_rms:.6}"
        );
    }

    #[test]
    fn deepfilternet3_keeps_normal_speech_at_unity_gain_and_suppresses_noise() {
        let mut df_sp = DeepFilterEngine::new(DeepFilterStrength::Strong30dB, true).unwrap();
        let mut seed_sp = 0xBEEF_1234u32;
        let mut phase = 0usize;

        let mut in_sp_sq = 0.0f32;
        let mut out_sp_sq = 0.0f32;
        let mut checked = 0usize;
        for step in 0..120usize {
            let mut frame = [0.0f32; FRAME_SAMPLES_10MS];
            for s in &mut frame {
                let t = phase as f32 / 48_000.0;
                phase += 1;
                let f0 = 165.0 + 15.0 * (TAU * 3.0 * t).sin();
                *s = (TAU * f0 * t).sin() * 0.14
                    + (TAU * 2.0 * f0 * t).sin() * 0.09
                    + (TAU * 3.0 * f0 * t).sin() * 0.05;
            }
            let noise = lcg_noise_frame(&mut seed_sp, 0.025);
            let in_rms =
                (frame.iter().map(|s| s * s).sum::<f32>() / FRAME_SAMPLES_10MS as f32).sqrt();
            for (d, n) in frame.iter_mut().zip(noise.iter()) {
                *d = (*d + n).clamp(-0.95, 0.95);
            }
            df_sp.process_10ms(&mut frame);
            let out_rms =
                (frame.iter().map(|s| s * s).sum::<f32>() / FRAME_SAMPLES_10MS as f32).sqrt();
            if step >= 25 {
                in_sp_sq += in_rms * in_rms;
                out_sp_sq += out_rms * out_rms;
                checked += 1;
            }
        }
        let pre_gain_after_speech = df_sp.pre_gain;

        let mut noise_sq = 0.0f32;
        let mut tail_sq = 0.0f32;
        let mut tail_n = 0usize;
        for step in 0..80usize {
            let mut frame = lcg_noise_frame(&mut seed_sp, 0.025);
            if step >= 30 {
                noise_sq += frame.iter().map(|s| s * s).sum::<f32>();
                tail_n += FRAME_SAMPLES_10MS;
            }
            df_sp.process_10ms(&mut frame);
            assert!(frame.iter().all(|s| s.is_finite()));
            if step >= 30 {
                tail_sq += frame.iter().map(|s| s * s).sum::<f32>();
            }
        }

        let ratio = (out_sp_sq / checked.max(1) as f32).sqrt()
            / (in_sp_sq / checked.max(1) as f32).sqrt().max(1e-6);
        let noise_rms = (noise_sq / tail_n.max(1) as f32).sqrt();
        let tail_rms = (tail_sq / tail_n.max(1) as f32).sqrt();
        assert!(
            pre_gain_after_speech <= 1.05,
            "normal speech must keep DF3 pre_gain at unity, got {pre_gain_after_speech}"
        );
        assert!(
            df_sp.pre_gain <= 1.35,
            "slow release must resist gain pumping across 800 ms noise pause, got {}",
            df_sp.pre_gain
        );
        assert!(
            ratio >= 0.40,
            "Strong30dB degraded normal speech+noise too much: ratio={ratio:.3}"
        );
        assert!(
            tail_rms < noise_rms * 0.06,
            "expected >24 dB noise suppression in pause tail: noise={noise_rms:.6}, tail={tail_rms:.6}"
        );
    }

    #[test]
    fn deepfilternet3_preserves_quiet_speech_after_long_silence_gap() {
        let target_rms = 0.00794; // -42 dBFS
        let utt = synth_syllabic_speech_frames(target_rms, 120);

        let measure_second_pass = |gap_frames: (usize, usize)| -> (f32, f32) {
            let mut df = DeepFilterEngine::new(DeepFilterStrength::Balanced18dB, true).unwrap();
            for _ in 0..gap_frames.0 {
                let mut sil = [0.0f32; FRAME_SAMPLES_10MS];
                df.process_10ms(&mut sil);
            }
            for mut frame in utt.iter().copied() {
                df.process_10ms(&mut frame);
                assert!(frame.iter().all(|s| s.is_finite()));
            }
            for _ in 0..gap_frames.1 {
                let mut sil = [0.0f32; FRAME_SAMPLES_10MS];
                df.process_10ms(&mut sil);
            }

            let mut in_sq = 0.0f32;
            let mut out_sq = 0.0f32;
            let mut checked = 0usize;
            for (step, mut frame) in utt.iter().copied().enumerate() {
                let frac = ((step as f32 * 0.01) * 4.0).fract();
                let in_rms =
                    (frame.iter().map(|s| s * s).sum::<f32>() / FRAME_SAMPLES_10MS as f32).sqrt();
                df.process_10ms(&mut frame);
                let out_rms =
                    (frame.iter().map(|s| s * s).sum::<f32>() / FRAME_SAMPLES_10MS as f32).sqrt();
                assert!(frame.iter().all(|s| s.is_finite()));
                if step >= 20 && (0.25..0.68).contains(&frac) && in_rms > target_rms * 0.3 {
                    in_sq += in_rms * in_rms;
                    out_sq += out_rms * out_rms;
                    checked += 1;
                }
            }
            let ratio = (out_sq / checked.max(1) as f32).sqrt()
                / (in_sq / checked.max(1) as f32).sqrt().max(1e-6);
            (ratio, df.pre_gain)
        };

        let (ref_ratio, _) = measure_second_pass((0, 0));
        let (gap_ratio, gap_pre_gain) = measure_second_pass((100, 40));
        assert!(
            gap_pre_gain > 3.0,
            "expected pre_gain > 3.0 for -42 dBFS mic after silence gaps, got {gap_pre_gain}"
        );
        let rel = gap_ratio / ref_ratio.max(1e-6);
        assert!(
            (0.75..=1.25).contains(&rel),
            "quiet speech after silence gap showed gain desync/overshoot: gap={gap_ratio:.3}, ref={ref_ratio:.3}, rel={rel:.3}"
        );
    }
}
