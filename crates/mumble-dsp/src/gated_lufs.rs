use earshot::{Detector, FRAME_SIZE as EARSHOT_FRAME_16K};

use crate::FRAME_SAMPLES_10MS;
use crate::resampler::Decimator3to1;

/// Direct Form II Transposed biquad filter for ITU-R BS.1770-4 K-weighting.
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

/// Configuration for the Earshot-gated LUFS comfort-window auto-leveler.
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
            floor_lufs: -24.0,
            ceiling_lufs: -16.0,
            max_boost_db: 12.0,
            max_cut_db: 24.0,
            speed: 1,
        }
    }
}

impl AutoLevelConfig {
    pub fn sanitized(self) -> Self {
        let floor = self.floor_lufs.clamp(-34.0, -14.0);
        let min_ceil = (floor + 2.0).max(-30.0);
        let ceiling = self.ceiling_lufs.clamp(min_ceil, -10.0);
        Self {
            enabled: self.enabled,
            floor_lufs: floor,
            ceiling_lufs: ceiling,
            max_boost_db: self.max_boost_db.clamp(0.0, 24.0),
            max_cut_db: self.max_cut_db.clamp(0.0, 30.0),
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

/// Per-user Gated LUFS normalizer using ITU-R BS.1770-4 K-weighting and `earshot` 2.0 speech gating.
///
/// Crucially, gain estimation and adaptation ONLY update during genuine human speech frames;
/// during silence, mic mute, or background noise, the gain freezes completely so background
/// noise is never boosted. Speech already inside `[floor_lufs, ceiling_lufs]` stays at `0.0 dB`.
pub struct GatedLufsNormalizer {
    enabled: bool,
    config: AutoLevelConfig,

    // BS.1770-4 48 kHz K-weighting stages
    shelf: Biquad,
    highpass: Biquad,

    // Speech gate via Earshot 2.0
    vad_detector: Box<Detector>,
    decimator: Decimator3to1,
    stage_16k: [f32; EARSHOT_FRAME_16K * 2],
    stage_len: usize,
    decim_scratch: [f32; 160],
    last_speech_prob: f32,
    speech_hangover: u8,

    // Gated loudness & gain state
    ema_speech_ms: f64,
    has_speech_measurement: bool,
    measured_lufs: f32,
    target_gain_db: f32,
    current_gain_db: f32,
    prev_linear_gain: f32,
    frozen: bool,
    in_comfort_window: bool,
}

impl GatedLufsNormalizer {
    /// Default target loudness for voice tracks (-20.0 LUFS leaves clean headroom before limiter).
    pub const DEFAULT_TARGET_LUFS: f32 = -20.0;
    const SPEECH_GATE_ABS_LUFS: f32 = -55.0;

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
        // Exact ITU-R BS.1770-4 coefficients for 48 kHz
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

        let mid = 0.5 * (cfg.floor_lufs + cfg.ceiling_lufs);
        Self {
            enabled: true,
            config: cfg,
            shelf,
            highpass,
            vad_detector: Detector::default_boxed(),
            decimator: Decimator3to1::new(),
            stage_16k: [0.0; EARSHOT_FRAME_16K * 2],
            stage_len: 0,
            decim_scratch: [0.0; 160],
            last_speech_prob: 0.0,
            speech_hangover: 0,
            ema_speech_ms: 0.0,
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
        self.last_speech_prob = 0.0;
        self.speech_hangover = 0;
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
        self.shelf.reset();
        self.highpass.reset();
        self.vad_detector.reset();
        self.decimator.reset();
        self.stage_16k.fill(0.0);
        self.stage_len = 0;
        self.last_speech_prob = 0.0;
        self.speech_hangover = 0;
        self.ema_speech_ms = 0.0;
        self.has_speech_measurement = false;
        self.measured_lufs = 0.5 * (self.config.floor_lufs + self.config.ceiling_lufs);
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
    pub fn process_10ms_in_place(
        &mut self,
        frame_48k: &mut [f32; FRAME_SAMPLES_10MS],
        has_active_packet: bool,
    ) {
        if !self.enabled || !self.config.enabled {
            self.frozen = true;
            self.in_comfort_window = true;
            return;
        }

        // 1. Compute K-weighted momentary energy for this 10 ms frame.
        let mut sum_sq = 0.0f64;
        for &s in frame_48k.iter() {
            let x = if s.is_finite() { s as f64 } else { 0.0 };
            let y1 = self.shelf.process(x);
            let y2 = self.highpass.process(y1);
            sum_sq += y2 * y2;
        }
        let frame_ms = sum_sq / FRAME_SAMPLES_10MS as f64;
        let momentary_lufs = (-0.691 + 10.0 * frame_ms.max(1e-12).log10()) as f32;

        // 2. Run Earshot speech detector on downsampled 16 kHz stream.
        let produced = self
            .decimator
            .process_48k_to_16k(frame_48k, &mut self.decim_scratch);
        if self.stage_len + produced <= self.stage_16k.len() {
            self.stage_16k[self.stage_len..self.stage_len + produced]
                .copy_from_slice(&self.decim_scratch[..produced]);
            self.stage_len += produced;
        }
        while self.stage_len >= EARSHOT_FRAME_16K {
            let score = self.vad_detector.predict(&self.stage_16k[..EARSHOT_FRAME_16K]);
            self.last_speech_prob = score.as_f32();
            let rem = self.stage_len - EARSHOT_FRAME_16K;
            if rem > 0 {
                self.stage_16k.copy_within(EARSHOT_FRAME_16K..self.stage_len, 0);
            }
            self.stage_len = rem;
        }

        let is_voice = self.last_speech_prob >= 0.50;
        if is_voice && has_active_packet {
            self.speech_hangover = 4; // 40 ms brief syllable bridge
        } else if self.speech_hangover > 0 {
            self.speech_hangover -= 1;
        }

        let speech_gate_open =
            has_active_packet && (is_voice || self.speech_hangover > 0) && momentary_lufs > Self::SPEECH_GATE_ABS_LUFS;

        if speech_gate_open {
            self.frozen = false;
            let alpha = match self.config.speed {
                0 => 0.007,
                2 => 0.022,
                _ => 0.012,
            };
            if !self.has_speech_measurement {
                self.ema_speech_ms = frame_ms;
                self.has_speech_measurement = true;
            } else {
                self.ema_speech_ms += alpha * (frame_ms - self.ema_speech_ms);
            }
            self.measured_lufs = (-0.691 + 10.0 * self.ema_speech_ms.max(1e-12).log10()) as f32;
            let (target_db, in_window) = compute_window_gain_db(&self.config, self.measured_lufs);
            self.target_gain_db = target_db;
            self.in_comfort_window = in_window;

            // Asymmetric slew by response speed (fast cut to tame loud speech, smooth boost/release)
            let slew = if self.target_gain_db < self.current_gain_db {
                match self.config.speed {
                    0 => 0.020,
                    2 => 0.055,
                    _ => 0.032,
                }
            } else {
                match self.config.speed {
                    0 => 0.007,
                    2 => 0.022,
                    _ => 0.012,
                }
            };
            self.current_gain_db += (self.target_gain_db - self.current_gain_db) * slew;
        } else {
            // FREEZE gain completely on noise, silence, or mute!
            self.frozen = true;
        }

        let next_linear_gain = 10.0f32.powf(self.current_gain_db / 20.0);
        let start_gain = self.prev_linear_gain;
        let inv_n = 1.0 / FRAME_SAMPLES_10MS as f32;
        for (i, s) in frame_48k.iter_mut().enumerate() {
            let t = (i + 1) as f32 * inv_n;
            let g = start_gain + (next_linear_gain - start_gain) * t;
            *s = if s.is_finite() { *s * g } else { 0.0 };
        }
        self.prev_linear_gain = next_linear_gain;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gain_stays_frozen_during_noise_and_silence() {
        let mut norm = GatedLufsNormalizer::new(-20.0);
        // Low-level white-ish / deterministic hum noise (-52 dBFS)
        let mut noise = [0.0f32; FRAME_SAMPLES_10MS];
        for (i, s) in noise.iter_mut().enumerate() {
            *s = ((i as f32 * 0.37).sin() * 0.002) + ((i as f32 * 1.91).cos() * 0.001);
        }

        for _ in 0..200 {
            let mut frame = noise;
            norm.process_10ms_in_place(&mut frame, true);
        }
        assert!(norm.is_frozen());
        assert!(
            norm.current_gain_db().abs() < 0.05,
            "gain drifted on noise/silence: {}",
            norm.current_gain_db()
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

        // Inside [-23, -17] -> 0 dB unity
        assert_eq!(compute_window_gain_db(&cfg, -20.0), (0.0, true));
        assert_eq!(compute_window_gain_db(&cfg, -23.0), (0.0, true));
        assert_eq!(compute_window_gain_db(&cfg, -17.0), (0.0, true));

        // Too quiet -> boosted toward -23 LUFS, capped at +12 dB
        assert_eq!(compute_window_gain_db(&cfg, -29.0), (6.0, false));
        assert_eq!(compute_window_gain_db(&cfg, -45.0), (12.0, false));

        // Too loud -> attenuated toward -17 LUFS, capped at -20 dB
        assert_eq!(compute_window_gain_db(&cfg, -10.0), (-7.0, false));
        assert_eq!(compute_window_gain_db(&cfg, 10.0), (-20.0, false));

        // Inverted window is sanitized so ceiling >= floor + 2.0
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
}
