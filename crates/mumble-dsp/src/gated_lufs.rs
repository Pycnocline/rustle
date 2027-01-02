use crate::{FRAME_SAMPLES_10MS, INTERNAL_SAMPLE_RATE};

/// Direct Form II Transposed biquad filter for ITU-R BS.1770-4 K-weighting and vocal band gating.
#[derive(Debug, Clone, Copy)]
struct Biquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl Biquad {
    const fn new(b0: f64, b1: f64, b2: f64, a1: f64, a2: f64) -> Self {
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

    fn bandpass(center_hz: f64, q: f64) -> Self {
        let w0 = std::f64::consts::TAU * center_hz / INTERNAL_SAMPLE_RATE as f64;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * q.max(0.1));
        let a0 = 1.0 + alpha;
        Self::new(
            alpha / a0,
            0.0,
            -alpha / a0,
            (-2.0 * cos_w0) / a0,
            (1.0 - alpha) / a0,
        )
    }

    fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }

    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }
}

/// Configuration for the speech-gated LUFS comfort-window auto-leveler.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AutoLevelConfig {
    pub enabled: bool,
    pub floor_lufs: f32,
    pub ceiling_lufs: f32,
    pub max_boost_db: f32,
    pub max_cut_db: f32,
    /// 0 = Gentle, 1 = Balanced, 2 = Fast
    pub speed: u8,
}

impl Default for AutoLevelConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            floor_lufs: -20.0,
            ceiling_lufs: -16.0,
            max_boost_db: 18.0,
            max_cut_db: 24.0,
            speed: 1,
        }
    }
}

impl AutoLevelConfig {
    pub fn sanitized(self) -> Self {
        let def = Self::default();
        let floor_raw = if self.floor_lufs.is_finite() {
            self.floor_lufs
        } else {
            def.floor_lufs
        };
        let ceil_raw = if self.ceiling_lufs.is_finite() {
            self.ceiling_lufs
        } else {
            def.ceiling_lufs
        };
        let boost_raw = if self.max_boost_db.is_finite() {
            self.max_boost_db
        } else {
            def.max_boost_db
        };
        let cut_raw = if self.max_cut_db.is_finite() {
            self.max_cut_db
        } else {
            def.max_cut_db
        };
        let floor = floor_raw.clamp(-34.0, -14.0);
        let min_ceil = (floor + 2.0).max(-30.0);
        let ceiling = ceil_raw.clamp(min_ceil, -10.0);
        Self {
            enabled: self.enabled,
            floor_lufs: floor,
            ceiling_lufs: ceiling,
            max_boost_db: boost_raw.clamp(0.0, 24.0),
            max_cut_db: cut_raw.clamp(0.0, 30.0),
            speed: self.speed.min(2),
        }
    }
}

/// Computes `(target_gain_db, in_comfort_window)` for a pre-gain measured LUFS level.
#[inline]
pub fn compute_window_gain_db(cfg: &AutoLevelConfig, measured_lufs: f32) -> (f32, bool) {
    if measured_lufs < cfg.floor_lufs {
        (
            (cfg.floor_lufs - measured_lufs).clamp(0.0, cfg.max_boost_db),
            false,
        )
    } else if measured_lufs > cfg.ceiling_lufs {
        (
            (cfg.ceiling_lufs - measured_lufs).clamp(-cfg.max_cut_db, 0.0),
            false,
        )
    } else {
        (0.0, true)
    }
}

/// Per-user Gated LUFS normalizer using ITU-R BS.1770-4 K-weighting and zero-alloc
/// speech-band SNR gating (optionally assisted by neural DeepFilterNet3 local SNR).
///
/// Gain estimation and adaptation ONLY update during genuine human speech frames;
/// during silence, mic mute, or stationary background noise, the gain freezes completely
/// so background noise is never boosted.
pub struct GatedLufsNormalizer {
    enabled: bool,
    config: AutoLevelConfig,

    // BS.1770-4 48 kHz K-weighting stages
    shelf: Biquad,
    highpass: Biquad,

    // Zero-alloc vocal bandpass (~300-3400 Hz) + rolling background noise floor tracker
    speech_bp: Biquad,
    noise_floor_lufs: f32,
    speech_hangover: u8,
    recent_lufs: [f32; Self::MOD_WIN_FRAMES],
    recent_lufs_pos: usize,
    recent_lufs_len: usize,

    // Gated loudness & gain state
    ema_speech_lufs: f32,
    voiced_frames: u32,
    has_speech_measurement: bool,
    measured_lufs: f32,
    target_gain_db: f32,
    current_gain_db: f32,
    prev_linear_gain: f32,
    frozen: bool,
    in_comfort_window: bool,
}

impl GatedLufsNormalizer {
    pub const DEFAULT_TARGET_LUFS: f32 = -18.0;
    const SPEECH_GATE_ABS_LUFS: f32 = -48.0;
    const MOD_WIN_FRAMES: usize = 32; // 320 ms envelope stationarity window

    pub fn new(target_lufs: f32) -> Self {
        let clamped = target_lufs.clamp(-30.0, -10.0);
        Self::new_with_config(AutoLevelConfig {
            floor_lufs: clamped - 1.5,
            ceiling_lufs: clamped + 1.5,
            ..AutoLevelConfig::default()
        })
    }

    pub fn new_with_config(cfg: AutoLevelConfig) -> Self {
        let cfg = cfg.sanitized();
        let shelf = Biquad::new(
            1.53512485958697,
            -2.69169618940638,
            1.19839281085285,
            -1.69065929318241,
            0.73248077421585,
        );
        let highpass = Biquad::new(
            1.0,
            -2.0,
            1.0,
            -1.99004745483398,
            0.99007225036621,
        );
        let speech_bp = Biquad::bandpass(1_010.0, 0.55);

        let mid = 0.5 * (cfg.floor_lufs + cfg.ceiling_lufs);
        Self {
            enabled: true,
            config: cfg,
            shelf,
            highpass,
            speech_bp,
            noise_floor_lufs: -60.0,
            speech_hangover: 0,
            recent_lufs: [-60.0; Self::MOD_WIN_FRAMES],
            recent_lufs_pos: 0,
            recent_lufs_len: 0,
            ema_speech_lufs: mid,
            voiced_frames: 0,
            has_speech_measurement: false,
            measured_lufs: mid,
            target_gain_db: 0.0,
            current_gain_db: 0.0,
            prev_linear_gain: 1.0,
            frozen: true,
            in_comfort_window: true,
        }
    }

    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
        if !enabled {
            self.target_gain_db = 0.0;
            self.current_gain_db = 0.0;
            self.prev_linear_gain = 1.0;
            self.frozen = true;
            self.in_comfort_window = true;
        }
    }

    pub fn mark_idle(&mut self) {
        self.frozen = true;
        self.speech_hangover = 0;
        self.recent_lufs_pos = 0;
        self.recent_lufs_len = 0;
        self.noise_floor_lufs += (-60.0 - self.noise_floor_lufs) * 0.01;
    }

    /// Resets loudness and noise-floor measurements when an upstream denoise stage is toggled
    /// while preserving `current_gain_db`/`prev_linear_gain` to avoid audible clicks.
    pub fn on_input_stage_changed(&mut self) {
        self.noise_floor_lufs = -60.0;
        self.recent_lufs_pos = 0;
        self.recent_lufs_len = 0;
        self.has_speech_measurement = false;
        self.ema_speech_lufs = 0.5 * (self.config.floor_lufs + self.config.ceiling_lufs);
        self.voiced_frames = 0;
        self.speech_hangover = 0;
    }

    /// Applies the current frozen LUFS gain without modifying measurements (used during tail drain).
    pub fn apply_frozen_gain_in_place(&mut self, frame_48k: &mut [f32; FRAME_SAMPLES_10MS]) {
        if !self.enabled || !self.config.enabled {
            return;
        }
        let next_linear_gain = 10.0f32.powf(self.current_gain_db / 20.0);
        let start_gain = self.prev_linear_gain;
        let inv_samples = 1.0 / FRAME_SAMPLES_10MS as f32;
        for (i, s) in frame_48k.iter_mut().enumerate() {
            let t = (i + 1) as f32 * inv_samples;
            let g = start_gain + (next_linear_gain - start_gain) * t;
            *s = if s.is_finite() { *s * g } else { 0.0 };
        }
        self.prev_linear_gain = next_linear_gain;
    }

    pub fn set_config(&mut self, cfg: AutoLevelConfig) {
        self.config = cfg.sanitized();
        if !self.config.enabled {
            self.target_gain_db = 0.0;
            self.current_gain_db = 0.0;
            self.prev_linear_gain = 1.0;
            self.frozen = true;
            self.in_comfort_window = true;
        }
    }

    pub fn set_target_lufs(&mut self, target_lufs: f32) {
        let clamped = target_lufs.clamp(-30.0, -10.0);
        self.set_config(AutoLevelConfig {
            floor_lufs: clamped - 1.5,
            ceiling_lufs: clamped + 1.5,
            ..self.config
        });
    }

    pub fn reset(&mut self) {
        let mid = 0.5 * (self.config.floor_lufs + self.config.ceiling_lufs);
        self.shelf.reset();
        self.highpass.reset();
        self.speech_bp.reset();
        self.noise_floor_lufs = -60.0;
        self.speech_hangover = 0;
        self.recent_lufs = [-60.0; Self::MOD_WIN_FRAMES];
        self.recent_lufs_pos = 0;
        self.recent_lufs_len = 0;
        self.ema_speech_lufs = mid;
        self.voiced_frames = 0;
        self.has_speech_measurement = false;
        self.measured_lufs = mid;
        self.target_gain_db = 0.0;
        self.current_gain_db = 0.0;
        self.prev_linear_gain = 1.0;
        self.frozen = true;
        self.in_comfort_window = true;
    }

    pub fn current_gain_db(&self) -> f32 {
        self.current_gain_db
    }

    pub fn measured_lufs(&self) -> f32 {
        self.measured_lufs
    }

    pub fn is_frozen(&self) -> bool {
        self.frozen
    }

    pub fn in_comfort_window(&self) -> bool {
        self.in_comfort_window
    }

    /// Processes a 10 ms 48 kHz mono frame in place.
    /// `has_active_packet` should be false during PLC/idle so gain never tracks synthetic frames.
    /// `external_lsnr_db` may supply DeepFilterNet3's local SNR estimate when active.
    pub fn process_10ms_in_place(
        &mut self,
        frame_48k: &mut [f32; FRAME_SAMPLES_10MS],
        has_active_packet: bool,
        external_lsnr_db: Option<f32>,
    ) {
        if !self.enabled || !self.config.enabled {
            self.frozen = true;
            self.in_comfort_window = true;
            return;
        }

        // 1. Compute BS.1770-4 K-weighted energy AND 300-3400 Hz speech-band energy in one zero-alloc pass.
        let mut raw_sq = 0.0f64;
        let mut kw_sq = 0.0f64;
        let mut bp_sq = 0.0f64;
        for &s in frame_48k.iter() {
            let x = if s.is_finite() { s as f64 } else { 0.0 };
            raw_sq += x * x;
            let y1 = self.shelf.process(x);
            let y2 = self.highpass.process(y1);
            kw_sq += y2 * y2;
            let bp = self.speech_bp.process(x);
            bp_sq += bp * bp;
        }

        let inv_n = 1.0 / FRAME_SAMPLES_10MS as f64;
        let raw_ms = raw_sq * inv_n;
        let frame_ms = kw_sq * inv_n;
        let bp_ms = bp_sq * inv_n;

        let momentary_lufs = (-0.691 + 10.0 * frame_ms.max(1e-12).log10()) as f32;
        let speech_band_ratio = if raw_ms > 1e-11 {
            (bp_ms / raw_ms) as f32
        } else {
            0.0
        };

        // 2. Envelope stationarity tracking + asymmetric noise floor & speech gating.
        let mut lufs_spread_db = 0.0f32;
        if has_active_packet {
            self.recent_lufs[self.recent_lufs_pos] = momentary_lufs;
            self.recent_lufs_pos = (self.recent_lufs_pos + 1) % Self::MOD_WIN_FRAMES;
            self.recent_lufs_len = (self.recent_lufs_len + 1).min(Self::MOD_WIN_FRAMES);
            let mut min_l = f32::INFINITY;
            let mut max_l = f32::NEG_INFINITY;
            for &v in &self.recent_lufs[..self.recent_lufs_len] {
                if v < min_l {
                    min_l = v;
                }
                if v > max_l {
                    max_l = v;
                }
            }
            if max_l >= min_l {
                lufs_spread_db = max_l - min_l;
            }
        }
        let is_stationary = self.recent_lufs_len >= 12 && lufs_spread_db < 1.5;
        let is_modulated_speech =
            self.recent_lufs_len >= 8 && lufs_spread_db >= 2.0 && speech_band_ratio > 0.25;

        let abs_gate_lufs = if external_lsnr_db.is_some() {
            -56.0
        } else if is_modulated_speech {
            -54.0
        } else {
            Self::SPEECH_GATE_ABS_LUFS
        };
        let is_voice = match external_lsnr_db {
            Some(lsnr) => {
                // Audio is already denoised by DeepFilterNet3; accept softer/lower-LSNR speech
                // without freezing on distant/reverberant voices.
                let neural_voice = momentary_lufs > -56.0
                    && momentary_lufs > self.noise_floor_lufs + 4.0
                    && lsnr > -6.0;
                let acoustic_voice = momentary_lufs > -52.0
                    && momentary_lufs > self.noise_floor_lufs + 5.0
                    && speech_band_ratio > 0.28
                    && lsnr > -14.0;
                let voice = neural_voice || acoustic_voice;
                if has_active_packet && momentary_lufs > -75.0 {
                    if momentary_lufs < self.noise_floor_lufs {
                        self.noise_floor_lufs += (momentary_lufs - self.noise_floor_lufs) * 0.25;
                    } else if !voice
                        && !is_modulated_speech
                        && lsnr < -6.0
                        && momentary_lufs < self.noise_floor_lufs + 5.0
                    {
                        self.noise_floor_lufs = (self.noise_floor_lufs + 0.035).min(-45.0);
                    } else if !voice
                        && !is_modulated_speech
                        && lsnr < -8.0
                        && momentary_lufs <= -45.0
                    {
                        self.noise_floor_lufs =
                            (self.noise_floor_lufs + 0.25).min(momentary_lufs).min(-45.0);
                    }
                }
                voice
            }
            None => {
                // Raw un-denoised path: drops swiftly during pauses, rises quickly only for
                // stationary or non-vocal <= -40 LUFS noise so quiet speech is never trapped.
                if has_active_packet && momentary_lufs > -75.0 {
                    if momentary_lufs < self.noise_floor_lufs {
                        self.noise_floor_lufs += (momentary_lufs - self.noise_floor_lufs) * 0.14;
                    } else if !is_modulated_speech && momentary_lufs < self.noise_floor_lufs + 5.0 {
                        self.noise_floor_lufs = (self.noise_floor_lufs + 0.030).min(-35.0);
                    } else if momentary_lufs <= -40.0
                        && (is_stationary || speech_band_ratio <= 0.25)
                    {
                        self.noise_floor_lufs =
                            (self.noise_floor_lufs + 0.35).min(momentary_lufs).min(-35.0);
                    }
                }
                let raw_abs_ok = if momentary_lufs <= -38.0 {
                    is_modulated_speech && momentary_lufs > -54.0
                } else {
                    true
                };
                let snr_margin = if is_modulated_speech { 5.0 } else { 6.5 };
                let ratio_thresh = if is_modulated_speech { 0.25 } else { 0.30 };
                raw_abs_ok
                    && momentary_lufs > self.noise_floor_lufs + snr_margin
                    && speech_band_ratio > ratio_thresh
            }
        };

        if is_voice && has_active_packet {
            self.speech_hangover = 8; // 80 ms consonant bridge
        } else if self.speech_hangover > 0 {
            self.speech_hangover -= 1;
        }

        let speech_gate_open = has_active_packet
            && (is_voice || self.speech_hangover > 0)
            && momentary_lufs > abs_gate_lufs;

        if speech_gate_open {
            self.frozen = false;
            if is_voice {
                self.voiced_frames = self.voiced_frames.saturating_add(1);
                let base_alpha: f32 = match self.config.speed {
                    0 => 0.015,
                    2 => 0.045,
                    _ => 0.025,
                };
                if !self.has_speech_measurement {
                    self.ema_speech_lufs = momentary_lufs;
                    self.has_speech_measurement = true;
                } else if self.voiced_frames <= 12 && momentary_lufs > self.ema_speech_lufs {
                    // Fast upward tracking during DF3/Opus fade-in prevents under-estimating onset loudness
                    // and overshooting boost on the first syllable.
                    self.ema_speech_lufs += 0.40 * (momentary_lufs - self.ema_speech_lufs);
                } else {
                    let alpha = if self.voiced_frames <= 50 {
                        base_alpha.max(1.0 / (self.voiced_frames as f32 + 4.0))
                    } else {
                        base_alpha
                    };
                    let delta = (momentary_lufs - self.ema_speech_lufs).clamp(-10.0, 10.0);
                    self.ema_speech_lufs += alpha * delta;
                }
                self.measured_lufs = self.ema_speech_lufs;
                let (target_db, in_window) =
                    compute_window_gain_db(&self.config, self.measured_lufs);
                self.target_gain_db = target_db;
                self.in_comfort_window = in_window;
            }

            let slew: f32 = if self.target_gain_db < self.current_gain_db {
                match self.config.speed {
                    0 => 0.032,
                    2 => 0.100,
                    _ => 0.060,
                }
            } else {
                let base: f32 = match self.config.speed {
                    0 => 0.018,
                    2 => 0.065,
                    _ => 0.038,
                };
                if (10..=60).contains(&self.voiced_frames)
                    && self.target_gain_db > self.current_gain_db + 2.0
                {
                    (base * 1.5).min(0.10)
                } else {
                    base
                }
            };
            self.current_gain_db += (self.target_gain_db - self.current_gain_db) * slew;
        } else {
            // FREEZE gain completely on noise, silence, or mute!
            self.frozen = true;
        }

        let next_linear_gain = 10.0f32.powf(self.current_gain_db / 20.0);
        let start_gain = self.prev_linear_gain;
        let inv_samples = 1.0 / FRAME_SAMPLES_10MS as f32;
        for (i, s) in frame_48k.iter_mut().enumerate() {
            let t = (i + 1) as f32 * inv_samples;
            let g = start_gain + (next_linear_gain - start_gain) * t;
            *s = if s.is_finite() { *s * g } else { 0.0 };
        }
        self.prev_linear_gain = next_linear_gain;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    #[test]
    fn gain_stays_frozen_during_noise_and_silence() {
        let mut norm = GatedLufsNormalizer::new(-20.0);
        // Low-level deterministic hum noise (-52 dBFS)
        let mut noise = [0.0f32; FRAME_SAMPLES_10MS];
        for (i, s) in noise.iter_mut().enumerate() {
            *s = ((i as f32 * 0.37).sin() * 0.002) + ((i as f32 * 1.91).cos() * 0.001);
        }

        for _ in 0..200 {
            let mut frame = noise;
            norm.process_10ms_in_place(&mut frame, true, None);
        }
        assert!(norm.is_frozen());
        assert!(
            norm.current_gain_db().abs() < 0.05,
            "gain drifted on noise/silence: {}",
            norm.current_gain_db()
        );
    }

    #[test]
    fn gated_lufs_boosts_quiet_speech_and_attenuates_loud_speech() {
        let mut norm_q = GatedLufsNormalizer::new(-20.0);
        let mut norm_l = GatedLufsNormalizer::new(-20.0);

        let mut phase = 0usize;
        for _ in 0..120 {
            let mut quiet = [0.0f32; FRAME_SAMPLES_10MS];
            let mut loud = [0.0f32; FRAME_SAMPLES_10MS];
            for idx in 0..FRAME_SAMPLES_10MS {
                let t = phase as f32 / 48_000.0;
                phase += 1;
                let wave = (TAU * 550.0 * t).sin() + 0.4 * (TAU * 1_100.0 * t).sin();
                quiet[idx] = wave * 0.02; // ~ -34 LUFS -> needs boost
                loud[idx] = wave * 0.40;  // ~ -8 LUFS -> needs cut
            }
            norm_q.process_10ms_in_place(&mut quiet, true, None);
            norm_l.process_10ms_in_place(&mut loud, true, None);
        }

        assert!(
            norm_q.current_gain_db() > 5.0 && norm_q.current_gain_db() <= 18.01,
            "expected positive boost on quiet speech, got {}",
            norm_q.current_gain_db()
        );
        assert!(
            norm_l.current_gain_db() < -5.0,
            "expected attenuation on loud speech, got {}",
            norm_l.current_gain_db()
        );
    }

    #[test]
    fn comfort_window_deadband_math_boosts_quiet_attenuates_loud_and_keeps_middle_flat() {
        let cfg = AutoLevelConfig {
            enabled: true,
            floor_lufs: -23.0,
            ceiling_lufs: -17.0,
            max_boost_db: 12.0,
            max_cut_db: 20.0,
            speed: 1,
        }
        .sanitized();

        assert_eq!(compute_window_gain_db(&cfg, -20.0), (0.0, true));
        assert_eq!(compute_window_gain_db(&cfg, -23.0), (0.0, true));
        assert_eq!(compute_window_gain_db(&cfg, -17.0), (0.0, true));
        assert_eq!(compute_window_gain_db(&cfg, -29.0), (6.0, false));
        assert_eq!(compute_window_gain_db(&cfg, -45.0), (12.0, false));
        assert_eq!(compute_window_gain_db(&cfg, -10.0), (-7.0, false));
        assert_eq!(compute_window_gain_db(&cfg, 10.0), (-20.0, false));

        let inv = AutoLevelConfig {
            floor_lufs: -18.0,
            ceiling_lufs: -22.0,
            ..AutoLevelConfig::default()
        }
        .sanitized();
        assert!((inv.ceiling_lufs - -16.0).abs() < 1e-4);
    }

    #[test]
    fn set_config_disabled_resets_gain_and_frozen_state() {
        let mut norm = GatedLufsNormalizer::new(-16.0);
        norm.set_config(AutoLevelConfig {
            enabled: false,
            ..AutoLevelConfig::default()
        });
        assert_eq!(norm.current_gain_db(), 0.0);
        assert!(norm.is_frozen());
        assert!(norm.in_comfort_window());
    }

    #[test]
    fn steady_minus_45_lufs_noise_does_not_trap_floor_tracker_or_boost_gain() {
        let mut norm = GatedLufsNormalizer::new(-20.0);
        // Steady ~-45 LUFS vocal-band hum (amplitude ~0.008 at 900 Hz) that previously stayed
        // trapped above noise_floor_lufs (-60) + 5 dB and could keep creeping to +12 dB.
        let mut hum = [0.0f32; FRAME_SAMPLES_10MS];
        for (i, s) in hum.iter_mut().enumerate() {
            *s = (TAU * 900.0 * i as f32 / 48_000.0).sin() * 0.008;
        }
        for _ in 0..220 {
            let mut f = hum;
            norm.process_10ms_in_place(&mut f, true, None);
        }
        assert!(norm.is_frozen(), "steady -45 LUFS noise must converge and freeze gain");
        let settled_gain = norm.current_gain_db();
        assert!(
            settled_gain < 5.0,
            "steady -45 LUFS noise must freeze before large boost, got {settled_gain}"
        );
        for _ in 0..220 {
            let mut f = hum;
            norm.process_10ms_in_place(&mut f, true, None);
        }
        assert!(norm.is_frozen());
        assert!(
            (norm.current_gain_db() - settled_gain).abs() < 1e-4,
            "gain drifted after floor converged: {settled_gain} -> {}",
            norm.current_gain_db()
        );
    }

    #[test]
    fn post_df3_quiet_and_low_lsnr_speech_stays_unfrozen_and_reconverges_after_stage_change() {
        let mut norm = GatedLufsNormalizer::new_with_config(AutoLevelConfig::default());
        let mut noisy = [0.0f32; FRAME_SAMPLES_10MS];
        for (i, s) in noisy.iter_mut().enumerate() {
            *s = (TAU * 900.0 * i as f32 / 48_000.0).sin() * 0.01;
        }
        for _ in 0..60 {
            let mut f = noisy;
            norm.process_10ms_in_place(&mut f, true, None);
        }

        norm.on_input_stage_changed();

        // Quiet vocal-band speech (~-38..-42 LUFS) with modest LSNR (-4.0 dB) and low LSNR (-8.5 dB).
        let mut quiet_speech = [0.0f32; FRAME_SAMPLES_10MS];
        for (i, s) in quiet_speech.iter_mut().enumerate() {
            let t = i as f32 / 48_000.0;
            *s = (TAU * 700.0 * t).sin() * 0.010 + (TAU * 1400.0 * t).sin() * 0.006;
        }
        for k in 0..180 {
            let mut f = quiet_speech;
            let lsnr = if k < 110 { -4.0 } else { -8.5 };
            norm.process_10ms_in_place(&mut f, true, Some(lsnr));
        }
        assert!(
            !norm.is_frozen(),
            "post-DF3 quiet/low-LSNR speech must remain unfrozen"
        );
        assert!(
            norm.current_gain_db() > 5.0,
            "expected > 5 dB boost for quiet post-DF3 speech, got {}",
            norm.current_gain_db()
        );

        let before_sil = norm.current_gain_db();
        let mut near_sil = [0.0f32; FRAME_SAMPLES_10MS];
        for (i, s) in near_sil.iter_mut().enumerate() {
            *s = (TAU * 500.0 * i as f32 / 48_000.0).sin() * 0.0007;
        }
        for _ in 0..100 {
            let mut f = near_sil;
            norm.process_10ms_in_place(&mut f, true, Some(-15.0));
        }
        assert!(norm.is_frozen(), "denoised near-silence must freeze gain");
        assert!(
            (norm.current_gain_db() - before_sil).abs() < 0.1,
            "gain drifted during denoised near-silence: {before_sil} -> {}",
            norm.current_gain_db()
        );
    }

    #[test]
    fn quiet_modulated_minus_44_lufs_speech_boosts_rapidly_without_noise_floor_trap() {
        let mut norm = GatedLufsNormalizer::new_with_config(AutoLevelConfig::default());
        let mut phase = 0usize;
        // 1.0 s (100 frames) of realistic modulated vocal speech around -44 LUFS:
        // 180 ms syllables alternating with 80 ms soft gaps so envelope spread >= 2 dB.
        let mut unfrozen_on_syllable = false;
        for f in 0..100 {
            let cycle = f % 26;
            let env = if cycle < 18 {
                let syllable_t = cycle as f32 / 18.0;
                0.55 + 0.45 * (std::f32::consts::PI * syllable_t).sin()
            } else {
                0.15
            };
            let mut frame = [0.0f32; FRAME_SAMPLES_10MS];
            for s in &mut frame {
                let t = phase as f32 / 48_000.0;
                phase += 1;
                let wave = (TAU * 300.0 * t).sin() * 0.45
                    + (TAU * 700.0 * t).sin() * 0.55
                    + (TAU * 1_400.0 * t).sin() * 0.30;
                *s = wave * 0.009 * env;
            }
            norm.process_10ms_in_place(&mut frame, true, None);
            if f >= 30 && cycle == 9 && !norm.is_frozen() {
                unfrozen_on_syllable = true;
            }
        }
        assert!(
            unfrozen_on_syllable,
            "quiet modulated -44 LUFS speech must remain unfrozen on active syllables"
        );
        assert!(
            norm.current_gain_db() > 14.0,
            "expected > 14 dB boost on quiet modulated speech within 1.0 s, got {}",
            norm.current_gain_db()
        );
    }

    #[test]
    fn quiet_speech_recovers_quickly_after_brief_plosive_spike() {
        let mut norm = GatedLufsNormalizer::new_with_config(AutoLevelConfig::default());
        let mut phase = 0usize;
        for f in 0..100 {
            let cycle = f % 24;
            let base_env = if cycle < 16 {
                0.6 + 0.4 * (std::f32::consts::PI * (cycle as f32 / 16.0)).sin()
            } else {
                0.18
            };
            let amp = if (40..43).contains(&f) {
                0.28 // 30 ms ~-12 LUFS plosive spike
            } else {
                0.014 * base_env // ~-38 LUFS modulated speech
            };
            let mut frame = [0.0f32; FRAME_SAMPLES_10MS];
            for s in &mut frame {
                let t = phase as f32 / 48_000.0;
                phase += 1;
                let wave = (TAU * 300.0 * t).sin() * 0.45
                    + (TAU * 700.0 * t).sin() * 0.55
                    + (TAU * 1_400.0 * t).sin() * 0.30;
                *s = wave * amp;
            }
            norm.process_10ms_in_place(&mut frame, true, None);
        }
        assert!(
            norm.current_gain_db() > 13.0,
            "expected > 13 dB boost after brief plosive spike, got {}",
            norm.current_gain_db()
        );
    }
}
