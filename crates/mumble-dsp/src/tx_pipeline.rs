use std::collections::VecDeque;

use aec3::audio_processing::agc2::input_volume_controller::Config as InputVolumeControllerConfig;
use aec3::audio_processing::audio_buffer::AudioBuffer;
use aec3::audio_processing::gain_controller2::{
    AdaptiveDigitalControllerConfig, FixedDigitalConfig, GainController2, GainController2Config,
    InputVolumeControllerRuntimeConfig,
};
use aec3::audio_processing::stream_config::StreamConfig;
use aec3::graph::NodeControlState;
use aec3::nodes::audio::AudioFormat;
use aec3::pipelines::linear::{self, LinearPipeline};
use bytes::Bytes;

use crate::codec::{TxRedundancyMode, VoiceEncoder};
use crate::denoise::{DeepFilterEngine, DeepFilterStrength};
use crate::diagnostics::{AtomicAudioDiagnostics, linear_to_dbfs};
use crate::resampler::{Decimator3to1, StreamingResampler};
use crate::silero_v6::SileroVadV6;
use crate::tse::{
    AsyncTseProcessor, TSE_FRAME_10MS, TseBackendStatus, TsePipelineConfig, VoiceprintMode,
};
use crate::vad::{DEFAULT_PREROLL_MS, MAX_PREROLL_FRAMES, SileroVadGate, VadGateReason};
use crate::voiceprint::{
    DEFAULT_VOICEPRINT_THRESHOLD, SpeakerVoiceprint, VOICEPRINT_PREROLL_FLOOR_FRAMES,
    VoiceprintEngine,
};
use crate::{
    FRAME_SAMPLES_10MS, FRAME_SAMPLES_20MS, INTERNAL_SAMPLE_RATE, VAD_FRAME_SAMPLES,
    VAD_SAMPLE_RATE,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransmitMode {
    Vad,
    PushToTalk,
    Continuous,
}

/// Backward-compatible alias during migration to DeepFilterNet3 levels.
pub type TxNsLevel = DeepFilterStrength;

#[derive(Debug, Clone, PartialEq)]
pub struct TxConfig {
    pub enable_hpf: bool,
    pub enable_aec3: bool,
    pub denoise_strength: DeepFilterStrength,
    pub enable_agc2: bool,
    pub aec_initial_delay_ms: i32,
    pub transmit_mode: TransmitMode,
    pub vad_threshold: f32,
    /// Minimum post-DF3, pre-AGC RMS level (`dBFS`) required to open VAD (`-60.0` disables).
    pub vad_min_db: f32,
    pub vad_hangover_ms: u32,
    /// Configurable pre-roll window in ms (`0..=150`, default `120`) to prevent onset clipping.
    pub vad_preroll_ms: u32,
    pub bitrate_bps: i32,
    pub mic_gain_db: f32,
    pub redundancy_mode: TxRedundancyMode,
    pub voiceprint_enabled: bool,
    pub voiceprint_mode: VoiceprintMode,
    pub voiceprint_threshold: f32,
    pub speaker_profile: Option<SpeakerVoiceprint>,
    /// When `voiceprint_mode == CausalTse` and `transmit_mode == Vad`, also run CAM++ on the
    /// extracted 16 kHz audio to block close-mic lone bystanders.
    pub tse_campp_guard: bool,
    /// Distinguishes `MissingReference` from `MissingAssets` when `tse_config` is `None`.
    pub tse_has_ref: bool,
    pub tse_config: Option<TsePipelineConfig>,
}

impl TxConfig {
    #[inline]
    pub fn effective_voiceprint_mode(&self) -> VoiceprintMode {
        if self.voiceprint_mode != VoiceprintMode::Off {
            self.voiceprint_mode
        } else if self.voiceprint_enabled {
            VoiceprintMode::Gate
        } else {
            VoiceprintMode::Off
        }
    }

    #[inline]
    pub fn campp_gate_active(&self) -> bool {
        match self.effective_voiceprint_mode() {
            VoiceprintMode::Off => false,
            VoiceprintMode::Gate => self.speaker_profile.is_some(),
            VoiceprintMode::CausalTse => self.tse_campp_guard && self.speaker_profile.is_some(),
        }
    }
}

impl Default for TxConfig {
    fn default() -> Self {
        Self {
            enable_hpf: true,
            enable_aec3: false,
            denoise_strength: DeepFilterStrength::Balanced18dB,
            enable_agc2: true,
            aec_initial_delay_ms: 40,
            transmit_mode: TransmitMode::Vad,
            vad_threshold: 0.45,
            vad_min_db: -60.0,
            vad_hangover_ms: 420,
            vad_preroll_ms: DEFAULT_PREROLL_MS,
            bitrate_bps: 40_000,
            mic_gain_db: 0.0,
            redundancy_mode: TxRedundancyMode::AutoAdaptive,
            voiceprint_enabled: false,
            voiceprint_mode: VoiceprintMode::Off,
            voiceprint_threshold: DEFAULT_VOICEPRINT_THRESHOLD,
            speaker_profile: None,
            tse_campp_guard: false,
            tse_has_ref: false,
            tse_config: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TxEncodedPacket {
    pub payload: Bytes,
    pub frames_10ms: u8,
    pub is_last: bool,
    pub target: u8,
}

/// Lightweight 2nd-order Butterworth 80 Hz high-pass biquad @ 48 kHz (zero allocations).
#[derive(Debug, Clone)]
struct SimpleHpf80Hz {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

impl SimpleHpf80Hz {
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

    fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }

    fn process_frame(
        &mut self,
        input: &[f32; FRAME_SAMPLES_10MS],
        output: &mut [f32; FRAME_SAMPLES_10MS],
    ) {
        let (b0, b1, b2, a1, a2) = (self.b0, self.b1, self.b2, self.a1, self.a2);
        let (mut z1, mut z2) = (self.z1, self.z2);
        for (&x_raw, y_out) in input.iter().zip(output.iter_mut()) {
            let x = if x_raw.is_finite() { x_raw } else { 0.0 };
            let y = b0 * x + z1;
            z1 = b1 * x - a1 * y + z2;
            z2 = b2 * x - a2 * y;
            *y_out = if y.is_finite() { y } else { 0.0 };
        }
        self.z1 = if z1.is_finite() { z1 } else { 0.0 };
        self.z2 = if z2.is_finite() { z2 } else { 0.0 };
    }
}

/// Desktop VoIP-tuned AGC2 configuration:
/// - `initial_gain_db: 0.0` prevents a +15 dB blast on the very first syllable.
/// - `max_gain_db: 24.0` and `max_output_noise_level_dbfs: -55.0` keep breathing/room noise tamed.
fn desktop_voip_agc2_config() -> GainController2Config {
    GainController2Config {
        fixed_digital: FixedDigitalConfig { gain_db: 0.0 },
        adaptive_digital: AdaptiveDigitalControllerConfig {
            enabled: true,
            headroom_db: 6.0,
            max_gain_db: 24.0,
            initial_gain_db: 0.0,
            max_gain_change_db_per_second: 6.0,
            max_output_noise_level_dbfs: -55.0,
        },
        input_volume_controller: InputVolumeControllerRuntimeConfig { enabled: false },
    }
}

#[inline]
fn frame_rms(samples: &[f32; FRAME_SAMPLES_10MS]) -> f32 {
    let sum_sq: f32 = samples.iter().map(|&s| s * s).sum();
    (sum_sq / FRAME_SAMPLES_10MS as f32).sqrt()
}

/// Lightweight direct AGC2 processor when AEC3 is disabled.
struct DirectAgc2 {
    buf: AudioBuffer,
    cfg: StreamConfig,
    agc2: GainController2,
}

impl DirectAgc2 {
    fn new() -> Self {
        let rate = INTERNAL_SAMPLE_RATE as usize;
        Self {
            buf: AudioBuffer::from_sample_rates(rate, 1, rate, 1, rate),
            cfg: StreamConfig::new(rate, 1, false),
            agc2: GainController2::new(
                desktop_voip_agc2_config(),
                InputVolumeControllerConfig::default(),
                rate,
                1,
                true,
            ),
        }
    }

    fn process_10ms_in_place(&mut self, frame: &mut [f32; FRAME_SAMPLES_10MS]) {
        let in_ref: [&[f32]; 1] = [&frame[..]];
        self.buf.copy_from(&in_ref, &self.cfg);
        self.agc2.process(false, &mut self.buf);
        {
            let mut out_ref: [&mut [f32]; 1] = [&mut frame[..]];
            self.buf.copy_to_stream(&self.cfg, &mut out_ref);
        }
        for s in frame.iter_mut() {
            if !s.is_finite() {
                *s = 0.0;
            }
        }
    }
}

#[inline]
fn soft_knee_saturate(x: f32) -> f32 {
    let abs = x.abs();
    const KNEE: f32 = 0.92;
    const CEIL: f32 = 0.99;
    if abs <= KNEE {
        x
    } else {
        let head = CEIL - KNEE;
        let excess = abs - KNEE;
        let sat = KNEE + head * (excess / head).tanh();
        x.signum() * sat.min(CEIL)
    }
}

fn build_linear_pipeline(cfg: &TxConfig) -> Result<LinearPipeline, String> {
    let fmt = AudioFormat::ten_ms(INTERNAL_SAMPLE_RATE, 1);
    let mut chain = linear::builder(fmt, fmt)
        .initial_delay_ms(cfg.aec_initial_delay_ms)
        .enable_high_pass_filter(false) // SimpleHpf80Hz runs before mic pre-gain
        .enable_noise_suppression(false) // Replaced by DeepFilterNet3 post-AEC
        .enable_gain_controller2(false)  // Runs cleanly after DeepFilterNet3
        .enable_post_filter(false)
        .export_metrics(true)
        .build()
        .map_err(|e| format!("failed to build AEC3 linear pipeline: {e}"))?;
    let _ = chain.set_node_state(chain.handles().aec3.node_id(), NodeControlState::Active);
    Ok(chain)
}

/// Complete TX DSP chain:
/// Capture 48 kHz mono -> HPF (80 Hz) -> Mic Pre-Gain (soft knee) ->
/// Optional AEC3 (speakers) -> Continuous DeepFilterNet3 AI Denoise/Dereverb ->
/// Pre-AGC RMS envelope -> Silero VAD v6.2 + Near-Field Gate + Optional Speaker Voiceprint ->
/// Post-gate AGC2 (only on transmitted frames) -> 5 ms onset/offset ramp -> Opus 1.6.1 (Adaptive FEC + DRED).
pub struct TxPipeline {
    config: TxConfig,
    mic_gain_lin: f32,
    aec_chain: Option<LinearPipeline>,
    df_engine: Option<Box<DeepFilterEngine>>,
    direct_agc: Option<Box<DirectAgc2>>,
    simple_hpf: SimpleHpf80Hz,
    vad: Option<SileroVadGate>,
    voiceprint: Option<Box<VoiceprintEngine>>,
    vp_decimator: Decimator3to1,
    vp_decim_scratch: [f32; 160],
    vp_pre_delay: [[f32; 160]; Self::VP_PRE_DELAY_CAP],
    vp_pre_delay_pos: usize,
    vp_pre_delay_filled: usize,
    completed_voiceprint: Option<SpeakerVoiceprint>,
    completed_voiceprint_ref_pcm: Option<Vec<f32>>,
    tse: Option<Box<AsyncTseProcessor>>,
    tse_decimator: Decimator3to1,
    tse_decim_scratch: [f32; TSE_FRAME_10MS],
    tse_upsampler: StreamingResampler,
    tse_last_config: Option<TsePipelineConfig>,
    tse_missing_status: TseBackendStatus,
    tse_wake_vad: SileroVadV6,
    tse_wake_stage_16k: [f32; VAD_FRAME_SAMPLES * 2],
    tse_wake_stage_len: usize,
    tse_wake_last_prob: f32,
    tse_pre_ring: [[f32; TSE_FRAME_10MS]; Self::TSE_PRE_RING_CAP],
    tse_pre_ring_write: usize,
    tse_pre_ring_count: usize,
    tse_sleeping: bool,
    tse_idle_frames: u32,
    encoder: VoiceEncoder,
    hpf_10ms: [f32; FRAME_SAMPLES_10MS],
    gained_10ms: [f32; FRAME_SAMPLES_10MS],
    processed_10ms: [f32; FRAME_SAMPLES_10MS],
    frame_20ms_buf: [f32; FRAME_SAMPLES_20MS],
    preroll_scratch: Box<[[f32; FRAME_SAMPLES_10MS]; MAX_PREROLL_FRAMES]>,
    accum_samples: usize,
    encode_buf: [u8; 958],
    pending_packets: VecDeque<TxEncodedPacket>,
    was_transmitting: bool,
    active_target: u8,
    last_tx_sample: f32,
    smoothed_ns_reduction_db: f32,
    gate_env_rms: f32,
    last_loss_hint: i32,
    frame_counter: u64,
    #[cfg(test)]
    test_vp_sync: bool,
    #[cfg(test)]
    test_tse_sync: bool,
}

impl TxPipeline {
    const RAMP_SAMPLES_5MS: usize = 240;
    const VP_PRE_DELAY_CAP: usize = 2;
    const VP_PRE_DELAY_DF3_FRAMES: usize = 2; // Exact deep-filter-rt lookahead (20 ms)
    const VP_PRE_DELAY_NODF_FRAMES: usize = 0; // No DF3 delay when denoiser is disabled
    const TSE_PRE_RING_CAP: usize = 10; // 100 ms raw 16 kHz pre-roll for sleep->wake onset
    const TSE_WAKE_MIN_RMS: f32 = 0.0008; // ~-62 dBFS: skip wake VAD inference on near-silence
    const TSE_WAKE_PROB_ONSET: f32 = 0.18;
    const TSE_WAKE_PROB_HOLD: f32 = 0.15;
    const TSE_SLEEP_HANGOVER_FRAMES: u32 = 150; // 1.5 s quiet hangover before sleeping VoxLock

    #[inline]
    fn calc_mic_gain_lin(mic_gain_db: f32) -> f32 {
        if mic_gain_db.abs() > 0.05 {
            10.0f32.powf(mic_gain_db.clamp(-12.0, 24.0) / 20.0)
        } else {
            1.0
        }
    }

    #[inline]
    fn voiceprint_preroll_floor(config: &TxConfig) -> usize {
        if config.campp_gate_active() {
            VOICEPRINT_PREROLL_FLOOR_FRAMES
        } else {
            0
        }
    }

    #[inline]
    fn desired_tse_state(config: &TxConfig) -> (Option<&TsePipelineConfig>, TseBackendStatus) {
        if config.effective_voiceprint_mode() != VoiceprintMode::CausalTse {
            (None, TseBackendStatus::Off)
        } else if let Some(ref tse_cfg) = config.tse_config {
            (Some(tse_cfg), TseBackendStatus::Off)
        } else if !config.tse_has_ref {
            (None, TseBackendStatus::MissingReference)
        } else {
            (None, TseBackendStatus::MissingAssets)
        }
    }

    #[inline]
    fn prime_tse_upsampler(up: &mut StreamingResampler) {
        up.reset();
        up.push_interleaved(&[0.0f32; 8]);
    }

    pub fn new(config: TxConfig) -> Result<Self, String> {
        let aec_chain = if config.enable_aec3 {
            Some(build_linear_pipeline(&config)?)
        } else {
            None
        };
        let df_engine = if config.denoise_strength.is_enabled() {
            Some(Box::new(DeepFilterEngine::new(config.denoise_strength, false)?))
        } else {
            None
        };
        let direct_agc = config.enable_agc2.then(|| Box::new(DirectAgc2::new()));

        let vad = (config.transmit_mode == TransmitMode::Vad).then(|| {
            let mut g = SileroVadGate::new(
                config.vad_threshold,
                config.vad_hangover_ms,
                config.vad_preroll_ms,
            );
            g.set_voiceprint_preroll_floor(Self::voiceprint_preroll_floor(&config));
            g
        });
        let voiceprint = if config.campp_gate_active() {
            let mut vp = Box::new(VoiceprintEngine::new());
            vp.set_profile(config.speaker_profile);
            Some(vp)
        } else {
            None
        };
        let (desired_tse, tse_missing_status) = Self::desired_tse_state(&config);
        let (tse, tse_last_config) = if let Some(tse_cfg) = desired_tse {
            (
                Some(Box::new(AsyncTseProcessor::new(tse_cfg.clone()))),
                Some(tse_cfg.clone()),
            )
        } else {
            (None, None)
        };
        let mut tse_upsampler =
            StreamingResampler::new(VAD_SAMPLE_RATE, INTERNAL_SAMPLE_RATE, 1, 1024);
        Self::prime_tse_upsampler(&mut tse_upsampler);

        let encoder = VoiceEncoder::new(config.bitrate_bps).map_err(|e| e.to_string())?;
        let mic_gain_lin = Self::calc_mic_gain_lin(config.mic_gain_db);
        let tse_sleeping = config.transmit_mode == TransmitMode::Vad;

        let mut pipe = Self {
            config,
            mic_gain_lin,
            aec_chain,
            df_engine,
            direct_agc,
            simple_hpf: SimpleHpf80Hz::new(),
            vad,
            voiceprint,
            vp_decimator: Decimator3to1::new(),
            vp_decim_scratch: [0.0; 160],
            vp_pre_delay: [[0.0; 160]; Self::VP_PRE_DELAY_CAP],
            vp_pre_delay_pos: 0,
            vp_pre_delay_filled: 0,
            completed_voiceprint: None,
            completed_voiceprint_ref_pcm: None,
            tse,
            tse_decimator: Decimator3to1::new(),
            tse_decim_scratch: [0.0; TSE_FRAME_10MS],
            tse_upsampler,
            tse_last_config,
            tse_missing_status,
            tse_wake_vad: SileroVadV6::new(),
            tse_wake_stage_16k: [0.0; VAD_FRAME_SAMPLES * 2],
            tse_wake_stage_len: 0,
            tse_wake_last_prob: 0.0,
            tse_pre_ring: [[0.0; TSE_FRAME_10MS]; Self::TSE_PRE_RING_CAP],
            tse_pre_ring_write: 0,
            tse_pre_ring_count: 0,
            tse_sleeping,
            tse_idle_frames: 0,
            encoder,
            hpf_10ms: [0.0; FRAME_SAMPLES_10MS],
            gained_10ms: [0.0; FRAME_SAMPLES_10MS],
            processed_10ms: [0.0; FRAME_SAMPLES_10MS],
            frame_20ms_buf: [0.0; FRAME_SAMPLES_20MS],
            preroll_scratch: Box::new([[0.0; FRAME_SAMPLES_10MS]; MAX_PREROLL_FRAMES]),
            accum_samples: 0,
            encode_buf: [0u8; 958],
            pending_packets: VecDeque::with_capacity(MAX_PREROLL_FRAMES + 2),
            was_transmitting: false,
            active_target: 0,
            last_tx_sample: 0.0,
            smoothed_ns_reduction_db: 0.0,
            gate_env_rms: 0.0,
            last_loss_hint: 0,
            frame_counter: 0,
            #[cfg(test)]
            test_vp_sync: false,
            #[cfg(test)]
            test_tse_sync: false,
        };
        pipe.apply_redundancy();
        Ok(pipe)
    }

    pub fn has_linear_pipeline(&self) -> bool {
        self.aec_chain.is_some()
    }

    pub fn has_deep_filter(&self) -> bool {
        self.df_engine.is_some()
    }

    pub fn has_agc2(&self) -> bool {
        self.direct_agc.is_some()
    }

    #[inline]
    pub fn dred_duration_frames(&self) -> u8 {
        self.encoder.dred_duration()
    }

    #[inline]
    pub fn vad_last_prob(&self) -> f32 {
        self.vad.as_ref().map_or(0.0, SileroVadGate::last_prob)
    }

    fn make_voiceprint_engine(&self) -> Box<VoiceprintEngine> {
        #[cfg(test)]
        let mut vp = Box::new(VoiceprintEngine::new());
        #[cfg(not(test))]
        let vp = Box::new(VoiceprintEngine::new());
        #[cfg(test)]
        if self.test_vp_sync {
            vp.set_sync_mode(true);
        }
        vp
    }

    #[cfg(test)]
    pub fn set_voiceprint_sync_mode(&mut self, sync: bool) {
        self.test_vp_sync = sync;
        if let Some(vp) = self.voiceprint.as_mut() {
            vp.set_sync_mode(sync);
        }
    }

    #[cfg(test)]
    pub fn set_tse_sync_mode(&mut self, sync: bool) -> Result<(), String> {
        self.test_tse_sync = sync;
        if sync && let Some(cfg) = self.tse_last_config.clone() {
            self.tse = Some(Box::new(AsyncTseProcessor::new_sync(&cfg)?));
        }
        Ok(())
    }

    #[cfg(test)]
    pub fn tse_chunks_executed(&self) -> u64 {
        self.tse.as_deref().map_or(0, AsyncTseProcessor::chunks_executed)
    }

    #[cfg(test)]
    pub fn is_tse_sleeping(&self) -> bool {
        self.tse_sleeping
    }

    fn reset_tse_wake_state(&mut self) {
        self.tse_wake_vad.reset();
        self.tse_wake_stage_16k.fill(0.0);
        self.tse_wake_stage_len = 0;
        self.tse_wake_last_prob = 0.0;
        self.tse_pre_ring_write = 0;
        self.tse_pre_ring_count = 0;
        self.tse_idle_frames = 0;
        self.tse_sleeping = self.config.transmit_mode == TransmitMode::Vad;
    }

    fn reset_tse_frontend(&mut self) {
        self.tse_decimator.reset();
        self.tse_decim_scratch.fill(0.0);
        Self::prime_tse_upsampler(&mut self.tse_upsampler);
        self.reset_tse_wake_state();
        if let Some(tse) = self.tse.as_mut() {
            tse.reset();
        }
    }

    fn score_tse_wake_10ms(&mut self, in_16k: &[f32; TSE_FRAME_10MS]) -> f32 {
        let rms = (in_16k.iter().map(|&s| s * s).sum::<f32>() / TSE_FRAME_10MS as f32).sqrt();
        if rms < Self::TSE_WAKE_MIN_RMS {
            self.tse_wake_last_prob *= 0.5;
            if self.tse_wake_last_prob < 0.01 {
                self.tse_wake_last_prob = 0.0;
            }
            return self.tse_wake_last_prob;
        }
        if self.tse_wake_stage_len + TSE_FRAME_10MS <= self.tse_wake_stage_16k.len() {
            self.tse_wake_stage_16k
                [self.tse_wake_stage_len..self.tse_wake_stage_len + TSE_FRAME_10MS]
                .copy_from_slice(in_16k);
            self.tse_wake_stage_len += TSE_FRAME_10MS;
        }
        while self.tse_wake_stage_len >= VAD_FRAME_SAMPLES {
            let chunk: &[f32; VAD_FRAME_SAMPLES] = (&self.tse_wake_stage_16k[..VAD_FRAME_SAMPLES])
                .try_into()
                .expect("512-sample wake VAD chunk");
            let prob = self.tse_wake_vad.process_512(chunk);
            self.tse_wake_last_prob = if prob.is_finite() {
                prob.clamp(0.0, 1.0)
            } else {
                0.0
            };
            let rem = self.tse_wake_stage_len - VAD_FRAME_SAMPLES;
            if rem > 0 {
                self.tse_wake_stage_16k
                    .copy_within(VAD_FRAME_SAMPLES..self.tse_wake_stage_len, 0);
            }
            self.tse_wake_stage_len = rem;
        }
        #[cfg(test)]
        if let Some(p) = self.vad.as_ref().and_then(SileroVadGate::test_prob_override) {
            return self.tse_wake_last_prob.max(p);
        }
        self.tse_wake_last_prob
    }

    #[inline]
    fn push_tse_pre_ring(&mut self, frame: &[f32; TSE_FRAME_10MS]) {
        self.tse_pre_ring[self.tse_pre_ring_write] = *frame;
        self.tse_pre_ring_write = (self.tse_pre_ring_write + 1) % Self::TSE_PRE_RING_CAP;
        self.tse_pre_ring_count = (self.tse_pre_ring_count + 1).min(Self::TSE_PRE_RING_CAP);
    }

    fn copy_tse_pre_ring(
        &self,
        max_frames: usize,
        dst: &mut [[f32; TSE_FRAME_10MS]; Self::TSE_PRE_RING_CAP],
    ) -> usize {
        let take = self.tse_pre_ring_count.min(max_frames).min(Self::TSE_PRE_RING_CAP);
        let start = (self.tse_pre_ring_write + Self::TSE_PRE_RING_CAP - take) % Self::TSE_PRE_RING_CAP;
        for (i, slot) in dst.iter_mut().take(take).enumerate() {
            *slot = self.tse_pre_ring[(start + i) % Self::TSE_PRE_RING_CAP];
        }
        take
    }

    fn reset_vp_frontend(&mut self) {
        self.vp_decimator.reset();
        self.vp_decim_scratch.fill(0.0);
        self.vp_pre_delay = [[0.0; 160]; Self::VP_PRE_DELAY_CAP];
        self.vp_pre_delay_pos = 0;
        self.vp_pre_delay_filled = 0;
    }

    fn feed_vp_pre_df_10ms(
        &mut self,
        pre_df_48k: &[f32; FRAME_SAMPLES_10MS],
        delay_frames: usize,
    ) -> [f32; 160] {
        let produced = self
            .vp_decimator
            .process_48k_to_16k(pre_df_48k, &mut self.vp_decim_scratch);
        let mut cur = [0.0f32; 160];
        let n = produced.min(160);
        cur[..n].copy_from_slice(&self.vp_decim_scratch[..n]);
        let delay = delay_frames.min(Self::VP_PRE_DELAY_CAP);
        if delay == 0 {
            return cur;
        }
        let slot = self.vp_pre_delay_pos;
        let out = if self.vp_pre_delay_filled >= delay {
            self.vp_pre_delay[slot]
        } else {
            self.vp_pre_delay_filled += 1;
            [0.0; 160]
        };
        self.vp_pre_delay[slot] = cur;
        self.vp_pre_delay_pos = (slot + 1) % delay;
        out
    }

    pub fn start_voiceprint_enroll(&mut self) {
        self.completed_voiceprint = None;
        self.completed_voiceprint_ref_pcm = None;
        self.reset_vp_frontend();
        self.reset_tse_frontend();
        if self.voiceprint.is_none() {
            self.voiceprint = Some(self.make_voiceprint_engine());
        }
        let vp = self.voiceprint.as_mut().unwrap();
        vp.set_profile(self.config.speaker_profile);
        vp.start_enroll();
        if let Some(vad) = self.vad.as_mut() {
            vad.reset();
            vad.set_voiceprint_preroll_floor(0);
        } else {
            self.vad = Some(SileroVadGate::new(
                self.config.vad_threshold,
                self.config.vad_hangover_ms,
                self.config.vad_preroll_ms,
            ));
        }
    }

    pub fn cancel_voiceprint_enroll(&mut self) {
        self.completed_voiceprint_ref_pcm = None;
        self.reset_vp_frontend();
        self.reset_tse_frontend();
        if let Some(vp) = self.voiceprint.as_mut() {
            vp.cancel_enroll();
        }
        if !self.config.campp_gate_active() {
            self.voiceprint = None;
        }
        if let Some(vad) = self.vad.as_mut() {
            vad.reset();
            vad.set_voiceprint_preroll_floor(Self::voiceprint_preroll_floor(&self.config));
        }
        if self.config.transmit_mode != TransmitMode::Vad {
            self.vad = None;
        }
    }

    #[inline]
    pub fn is_voiceprint_enrolling(&self) -> bool {
        self.voiceprint
            .as_deref()
            .is_some_and(VoiceprintEngine::is_enrolling)
    }

    #[inline]
    pub fn take_completed_voiceprint(&mut self) -> Option<SpeakerVoiceprint> {
        self.completed_voiceprint.take()
    }

    #[inline]
    pub fn take_completed_voiceprint_ref_pcm(&mut self) -> Option<Vec<f32>> {
        self.completed_voiceprint_ref_pcm.take()
    }

    #[cfg(test)]
    pub fn voiceprint_has_in_flight_verify(&self) -> bool {
        self.voiceprint
            .as_deref()
            .is_some_and(VoiceprintEngine::has_in_flight_verify)
    }

    #[cfg(test)]
    pub fn wait_voiceprint_worker_idle(&self, timeout: std::time::Duration) -> bool {
        self.voiceprint
            .as_deref()
            .is_none_or(|vp| vp.wait_worker_idle(timeout))
    }

    #[cfg(test)]
    pub fn set_vad_prob_override(&mut self, prob: Option<f32>) {
        if self.vad.is_none() {
            let mut g = SileroVadGate::new(
                self.config.vad_threshold,
                self.config.vad_hangover_ms,
                self.config.vad_preroll_ms,
            );
            g.set_voiceprint_preroll_floor(Self::voiceprint_preroll_floor(&self.config));
            self.vad = Some(g);
        }
        if let Some(vad) = self.vad.as_mut() {
            vad.set_test_prob_override(prob);
        }
    }

    pub fn last_processed_10ms(&self) -> &[f32; FRAME_SAMPLES_10MS] {
        &self.processed_10ms
    }

    pub fn is_transmitting(&self) -> bool {
        self.was_transmitting
    }

    /// Drains secondary 20 ms packets queued during a pre-roll onset burst.
    pub fn take_pending_packet(&mut self) -> Option<TxEncodedPacket> {
        self.pending_packets.pop_front()
    }

    pub fn update_config(&mut self, config: TxConfig) {
        let mode_changed = self.config.transmit_mode != config.transmit_mode;
        let aec_changed = self.config.enable_aec3 != config.enable_aec3;
        let delay_changed = self.config.aec_initial_delay_ms != config.aec_initial_delay_ms;
        let bitrate_changed = self.config.bitrate_bps != config.bitrate_bps;
        let red_changed = self.config.redundancy_mode != config.redundancy_mode;
        let profile_changed = self.config.speaker_profile != config.speaker_profile;
        let df_enabled_changed =
            self.config.denoise_strength.is_enabled() != config.denoise_strength.is_enabled();
        let vp_mode_changed =
            self.config.effective_voiceprint_mode() != config.effective_voiceprint_mode();
        self.config = config;
        self.mic_gain_lin = Self::calc_mic_gain_lin(self.config.mic_gain_db);

        if mode_changed || df_enabled_changed || profile_changed || vp_mode_changed {
            self.reset_vp_frontend();
        }

        let (desired_tse, missing_status) = Self::desired_tse_state(&self.config);
        self.tse_missing_status = missing_status;
        if desired_tse != self.tse_last_config.as_ref() {
            self.tse_decimator.reset();
            self.tse_decim_scratch.fill(0.0);
            Self::prime_tse_upsampler(&mut self.tse_upsampler);
            if let Some(tse_cfg) = desired_tse {
                #[cfg(test)]
                let proc = if self.test_tse_sync {
                    AsyncTseProcessor::new_sync(tse_cfg).ok()
                } else {
                    Some(AsyncTseProcessor::new(tse_cfg.clone()))
                };
                #[cfg(not(test))]
                let proc = Some(AsyncTseProcessor::new(tse_cfg.clone()));
                self.tse = proc.map(Box::new);
                self.tse_last_config = Some(tse_cfg.clone());
            } else {
                self.tse = None;
                self.tse_last_config = None;
            }
            self.reset_tse_wake_state();
        } else if mode_changed || profile_changed {
            self.reset_tse_frontend();
        }

        let enrolling = self.is_voiceprint_enrolling();
        if self.config.campp_gate_active() {
            if self.voiceprint.is_none() {
                self.voiceprint = Some(self.make_voiceprint_engine());
            }
            let vp = self.voiceprint.as_mut().unwrap();
            if profile_changed || vp.profile() != self.config.speaker_profile {
                vp.set_profile(self.config.speaker_profile);
            }
        } else if !enrolling {
            self.voiceprint = None;
        } else if profile_changed && let Some(vp) = self.voiceprint.as_mut() {
            vp.set_profile(self.config.speaker_profile);
        }

        let vp_floor = if enrolling {
            0
        } else {
            Self::voiceprint_preroll_floor(&self.config)
        };
        if self.config.transmit_mode == TransmitMode::Vad || enrolling {
            if let Some(vad) = self.vad.as_mut() {
                if mode_changed {
                    vad.reset();
                    if let Some(vp) = self.voiceprint.as_mut() {
                        vp.reset_utterance();
                    }
                }
                vad.set_params(
                    self.config.vad_threshold,
                    self.config.vad_hangover_ms,
                    self.config.vad_preroll_ms,
                );
                vad.set_voiceprint_preroll_floor(vp_floor);
            } else {
                let mut g = SileroVadGate::new(
                    self.config.vad_threshold,
                    self.config.vad_hangover_ms,
                    self.config.vad_preroll_ms,
                );
                g.set_voiceprint_preroll_floor(vp_floor);
                self.vad = Some(g);
                if let Some(vp) = self.voiceprint.as_mut() {
                    vp.reset_utterance();
                }
            }
        } else {
            self.vad = None;
            if let Some(vp) = self.voiceprint.as_mut() {
                vp.reset_utterance();
            }
        }

        if self.config.enable_aec3 {
            if self.aec_chain.is_none() || aec_changed {
                if let Ok(chain) = build_linear_pipeline(&self.config) {
                    self.aec_chain = Some(chain);
                }
            } else if delay_changed && let Some(chain) = self.aec_chain.as_mut() {
                let _ = chain.set_delay_ms(self.config.aec_initial_delay_ms);
            }
        } else {
            self.aec_chain = None;
        }

        if self.config.denoise_strength.is_enabled() {
            if let Some(df) = self.df_engine.as_mut() {
                df.set_strength(self.config.denoise_strength);
            } else if let Ok(df) = DeepFilterEngine::new(self.config.denoise_strength, false) {
                self.df_engine = Some(Box::new(df));
            }
        } else {
            self.df_engine = None;
            self.smoothed_ns_reduction_db = 0.0;
        }

        if self.config.enable_agc2 {
            if self.direct_agc.is_none() {
                self.direct_agc = Some(Box::new(DirectAgc2::new()));
            }
        } else {
            self.direct_agc = None;
        }
        if bitrate_changed {
            self.encoder.set_bitrate(self.config.bitrate_bps);
        }
        if bitrate_changed || red_changed {
            self.apply_redundancy();
        }
    }

    pub fn set_bitrate(&mut self, bitrate_bps: i32) {
        self.config.bitrate_bps = bitrate_bps;
        self.encoder.set_bitrate(bitrate_bps);
        self.apply_redundancy();
    }

    pub fn set_packet_loss_hint(&mut self, loss_perc: i32) {
        self.last_loss_hint = loss_perc.clamp(0, 40);
        self.apply_redundancy();
    }

    fn apply_redundancy(&mut self) {
        let loss = self.last_loss_hint.clamp(0, 40);
        let bps = self.config.bitrate_bps;
        match self.config.redundancy_mode {
            TxRedundancyMode::Off => {
                self.encoder.set_inband_fec(false);
                self.encoder.set_packet_loss_perc(0);
                self.encoder.set_dred_duration(0);
            }
            TxRedundancyMode::AutoAdaptive => {
                if loss == 0 {
                    // Disable FEC at 0% loss so Opus can enter fullband CELT-only at high bitrates.
                    self.encoder.set_inband_fec(false);
                    self.encoder.set_packet_loss_perc(0);
                    self.encoder.set_dred_duration(0);
                } else {
                    self.encoder.set_inband_fec(true);
                    self.encoder.set_packet_loss_perc(loss.clamp(2, 40));
                    let dred = if bps < 20_000 {
                        0
                    } else if loss >= 15 {
                        12
                    } else if loss >= 5 {
                        8
                    } else {
                        4
                    };
                    self.encoder.set_dred_duration(dred);
                }
            }
            TxRedundancyMode::AlwaysOn => {
                self.encoder.set_inband_fec(true);
                self.encoder.set_packet_loss_perc(loss.clamp(12, 40));
                let dred = if bps < 20_000 {
                    4
                } else if loss >= 15 {
                    12
                } else {
                    8
                };
                self.encoder.set_dred_duration(dred);
            }
        }
    }

    /// Feeds one 10 ms 48 kHz mono render reference frame (from loopback or mixer) into AEC3.
    pub fn feed_render_10ms(&mut self, render_48k_mono: &[f32; FRAME_SAMPLES_10MS]) {
        if self.config.enable_aec3
            && let Some(chain) = self.aec_chain.as_mut()
        {
            let _ = chain.handle_render_frame(render_48k_mono);
        }
    }

    fn flush_fade_out_terminator(&mut self) -> Option<TxEncodedPacket> {
        let ramp = Self::RAMP_SAMPLES_5MS;
        let pkt = if self.accum_samples == FRAME_SAMPLES_10MS {
            let fade_start = FRAME_SAMPLES_10MS - ramp;
            for i in 0..ramp {
                let g = 1.0 - (i as f32 / ramp as f32);
                self.frame_20ms_buf[fade_start + i] *= g;
            }
            self.frame_20ms_buf[FRAME_SAMPLES_10MS..].fill(0.0);
            self.accum_samples = 0;
            self.encode_chunk(2, true)
        } else {
            self.frame_20ms_buf[..FRAME_SAMPLES_10MS].fill(0.0);
            if self.last_tx_sample.abs() > 1e-6 {
                for i in 0..ramp {
                    let g = 1.0 - (i as f32 / ramp as f32);
                    self.frame_20ms_buf[i] = self.last_tx_sample * g;
                }
            }
            self.accum_samples = 0;
            self.encode_chunk(1, true)
        };
        self.last_tx_sample = 0.0;
        pkt
    }

    /// Processes one 10 ms 48 kHz mono microphone frame with default channel target `0`.
    pub fn process_capture_10ms(
        &mut self,
        capture_48k_mono: &[f32; FRAME_SAMPLES_10MS],
        ptt_active: bool,
        self_muted: bool,
        diagnostics: Option<&AtomicAudioDiagnostics>,
    ) -> Option<TxEncodedPacket> {
        self.process_capture_10ms_with_target(
            capture_48k_mono,
            ptt_active,
            self_muted,
            0,
            diagnostics,
        )
    }

    /// Processes one 10 ms 48 kHz mono microphone frame and optionally yields an encoded 20 ms Opus packet
    /// stamped with `target` (preserving the prior target on fade-out terminators).
    pub fn process_capture_10ms_with_target(
        &mut self,
        capture_48k_mono: &[f32; FRAME_SAMPLES_10MS],
        ptt_active: bool,
        self_muted: bool,
        target: u8,
        diagnostics: Option<&AtomicAudioDiagnostics>,
    ) -> Option<TxEncodedPacket> {
        self.process_capture_10ms_ex(
            capture_48k_mono,
            ptt_active,
            self_muted,
            target,
            false,
            diagnostics,
        )
    }

    /// Extended capture step allowing `skip_encode` (e.g. mic preview / muted preview) so
    /// AGC2 and Opus encoding are bypassed while live metering/VAD/voiceprint stay active.
    pub fn process_capture_10ms_ex(
        &mut self,
        capture_48k_mono: &[f32; FRAME_SAMPLES_10MS],
        ptt_active: bool,
        self_muted: bool,
        target: u8,
        skip_encode: bool,
        diagnostics: Option<&AtomicAudioDiagnostics>,
    ) -> Option<TxEncodedPacket> {
        self.frame_counter = self.frame_counter.wrapping_add(1);

        let ptt_idle = self.config.transmit_mode == TransmitMode::PushToTalk && !ptt_active;
        let enrolling = self.is_voiceprint_enrolling();
        if (self_muted || ptt_idle) && !enrolling {
            self.pending_packets.clear();
            self.smoothed_ns_reduction_db = 0.0;
            self.gate_env_rms = 0.0;
            if let Some(vp) = self.voiceprint.as_mut() {
                vp.reset_utterance();
            }
            self.reset_vp_frontend();
            self.reset_tse_frontend();
            self.processed_10ms.fill(0.0);
            if let Some(vad) = self.vad.as_mut() {
                vad.reset();
            }
            if let Some(diag) = diagnostics {
                diag.set_tx_state(0.0, false, ptt_active, false);
                diag.clear_tx_processed();
                if let Some(tse) = self.tse.as_ref() {
                    let m = tse.metrics();
                    diag.set_tse_metrics(m.status as u8, m.rtf_x1000, m.latency_ms, m.overruns);
                } else if self.config.effective_voiceprint_mode() == VoiceprintMode::CausalTse {
                    diag.set_tse_metrics(self.tse_missing_status as u8, 0, 0, 0);
                } else {
                    diag.set_tse_metrics(TseBackendStatus::Off as u8, 0, 0, 0);
                }
            }
            if self.was_transmitting {
                self.was_transmitting = false;
                self.simple_hpf.reset();
                let term = self.flush_fade_out_terminator();
                if let Some(df) = self.df_engine.as_mut() {
                    df.reset();
                }
                self.active_target = target;
                return term;
            }
            self.active_target = target;
            self.accum_samples = 0;
            self.last_tx_sample = 0.0;
            return None;
        }

        // Stage 1: 80 Hz HPF BEFORE mic pre-gain so DC offset / rumble never clips gain stage
        if self.config.enable_hpf {
            self.simple_hpf
                .process_frame(capture_48k_mono, &mut self.hpf_10ms);
        } else {
            for (dst, &src) in self.hpf_10ms.iter_mut().zip(capture_48k_mono.iter()) {
                *dst = if src.is_finite() { src } else { 0.0 };
            }
        }

        // Stage 2: Mic pre-gain with smooth soft-knee saturation
        if self.config.mic_gain_db.abs() > 0.05 {
            let gain = self.mic_gain_lin;
            for (dst, &src) in self.gained_10ms.iter_mut().zip(self.hpf_10ms.iter()) {
                *dst = soft_knee_saturate(src * gain);
            }
        } else {
            self.gained_10ms.copy_from_slice(&self.hpf_10ms);
        }

        // Stage 3a: Optional AEC3 (for speaker users)
        if let Some(chain) = self.aec_chain.as_mut() {
            let produced = chain
                .process_capture_frame(&self.gained_10ms, &mut self.processed_10ms)
                .unwrap_or(false);
            if !produced {
                self.processed_10ms.copy_from_slice(&self.gained_10ms);
            }
            if self.frame_counter.is_multiple_of(50)
                && let Ok(Some(metrics_pkt)) = chain.try_pull_metrics()
                && let Some(diag) = diagnostics
            {
                let m = metrics_pkt.payload();
                diag.set_aec_metrics(m.echo_return_loss_enhancement as f32, m.delay_ms);
            }
        } else {
            self.processed_10ms.copy_from_slice(&self.gained_10ms);
        }

        // Stage 3b (Optional): Causal Target Speaker Extraction (VoxLock v2).
        // When active, bypasses DeepFilterNet3 to avoid double-denoise artifacts and feeds the
        // extracted 16 kHz audio straight to the optional CAM++ anti-leak guard.
        let campp_active = self.config.campp_gate_active();
        let want_tse =
            !enrolling && self.config.effective_voiceprint_mode() == VoiceprintMode::CausalTse;
        let can_sleep_tse = self.config.transmit_mode == TransmitMode::Vad && target == 0;
        let pre_df_48k = self.processed_10ms;
        let mut tse_used = false;
        let mut tse_vp_16k = [0.0f32; TSE_FRAME_10MS];
        let mut raw_wake_prob = 1.0f32;
        if want_tse {
            let tse_active_now = self
                .tse
                .as_ref()
                .is_some_and(|tse| tse.metrics().status.is_active());
            if self.tse.is_some() {
                let n = self
                    .tse_decimator
                    .process_48k_to_16k(&pre_df_48k, &mut self.tse_decim_scratch);
                let mut tse_in = [0.0f32; TSE_FRAME_10MS];
                let copy_n = n.min(TSE_FRAME_10MS);
                tse_in[..copy_n].copy_from_slice(&self.tse_decim_scratch[..copy_n]);

                let mut wake_pre_buf = [[0.0f32; TSE_FRAME_10MS]; Self::TSE_PRE_RING_CAP];
                let mut wake_pre_len = 0usize;
                let mut do_wake_batch = false;
                let mut run_tse_step = false;

                if !can_sleep_tse {
                    self.tse_idle_frames = 0;
                    if self.tse_sleeping {
                        self.tse_sleeping = false;
                    }
                    self.push_tse_pre_ring(&tse_in);
                    run_tse_step = true;
                } else {
                    raw_wake_prob = self.score_tse_wake_10ms(&tse_in);
                    if self.tse_sleeping {
                        if tse_active_now && raw_wake_prob >= Self::TSE_WAKE_PROB_ONSET {
                            let n_pre = self
                                .tse_last_config
                                .as_ref()
                                .map_or(6, |c| (c.chunk_frames as usize + 1).clamp(5, 8));
                            wake_pre_len = self.copy_tse_pre_ring(n_pre, &mut wake_pre_buf);
                            self.push_tse_pre_ring(&tse_in);
                            self.tse_sleeping = false;
                            self.tse_idle_frames = 0;
                            do_wake_batch = true;
                            run_tse_step = true;
                        } else {
                            self.push_tse_pre_ring(&tse_in);
                            if tse_active_now {
                                self.processed_10ms.fill(0.0);
                                tse_vp_16k = [0.0; TSE_FRAME_10MS];
                                tse_used = true;
                                self.smoothed_ns_reduction_db = 0.0;
                            }
                        }
                    } else {
                        self.push_tse_pre_ring(&tse_in);
                        run_tse_step = true;
                    }
                }

                if let Some(tse) = self.tse.as_mut() {
                    if run_tse_step {
                        let tse_out_opt = if do_wake_batch {
                            tse.wake_and_step_10ms(&wake_pre_buf[..wake_pre_len], &tse_in)
                        } else {
                            tse.step_10ms(&tse_in)
                        };
                        if let Some(tse_out) = tse_out_opt {
                            let pre_rms = frame_rms(&self.processed_10ms);
                            self.tse_upsampler.push_interleaved(&tse_out);
                            if !self.tse_upsampler.pop_exact(&mut self.processed_10ms) {
                                let got = self.tse_upsampler.pop_available(&mut self.processed_10ms);
                                if got < FRAME_SAMPLES_10MS {
                                    self.processed_10ms[got..].fill(0.0);
                                }
                            }
                            let post_rms = frame_rms(&self.processed_10ms);
                            if pre_rms > 1e-5 && post_rms > 1e-9 && post_rms < pre_rms {
                                let inst_db =
                                    (20.0 * (pre_rms / post_rms).log10()).clamp(0.0, 40.0);
                                self.smoothed_ns_reduction_db =
                                    self.smoothed_ns_reduction_db * 0.90 + inst_db * 0.10;
                            }
                            tse_vp_16k = tse_out;
                            tse_used = true;
                        }
                    }
                    if let Some(diag) = diagnostics {
                        let m = tse.metrics();
                        diag.set_tse_metrics(m.status as u8, m.rtf_x1000, m.latency_ms, m.overruns);
                    }
                }
            } else if let Some(diag) = diagnostics {
                diag.set_tse_metrics(self.tse_missing_status as u8, 0, 0, 0);
            }
        } else if let Some(diag) = diagnostics {
            diag.set_tse_metrics(TseBackendStatus::Off as u8, 0, 0, 0);
        }

        // Tap post-HPF/Gain/AEC3, pre-DF3 16 kHz audio (delay-aligned to DF3 lookahead)
        // when enrolling or falling back to CAM++ gate without active TSE.
        let need_pre_df_vp =
            !tse_used && (enrolling || (self.config.transmit_mode == TransmitMode::Vad && campp_active));
        let vp_pcm_16k = if tse_used {
            tse_vp_16k
        } else if need_pre_df_vp {
            let delay_frames = if self.df_engine.is_some() {
                Self::VP_PRE_DELAY_DF3_FRAMES
            } else {
                Self::VP_PRE_DELAY_NODF_FRAMES
            };
            self.feed_vp_pre_df_10ms(&pre_df_48k, delay_frames)
        } else {
            [0.0; 160]
        };

        // Stage 3b (Standard): Continuous DeepFilterNet3 AI Denoise + Dereverb so room noise
        // floor stays tracked and Silero VAD / TX speech always evaluate clean audio.
        let inst_rms = if tse_used {
            frame_rms(&self.processed_10ms)
        } else if let Some(df) = self.df_engine.as_mut() {
            let mut inst_ns_reduction_db = 0.0f32;
            let pre_rms = frame_rms(&self.processed_10ms);
            let _lsnr = df.process_10ms(&mut self.processed_10ms);
            let post_rms = frame_rms(&self.processed_10ms);
            if pre_rms > 1e-5 && post_rms > 1e-9 && post_rms < pre_rms {
                inst_ns_reduction_db = (20.0 * (pre_rms / post_rms).log10()).clamp(0.0, 40.0);
            }
            self.smoothed_ns_reduction_db =
                self.smoothed_ns_reduction_db * 0.90 + inst_ns_reduction_db * 0.10;
            post_rms
        } else {
            self.smoothed_ns_reduction_db = 0.0;
            frame_rms(&self.processed_10ms)
        };

        // Stage 3c: Post-DF3/TSE, pre-AGC RMS envelope (fast attack, ~80 ms decay) for near-field gate
        self.gate_env_rms = if inst_rms >= self.gate_env_rms {
            inst_rms
        } else {
            self.gate_env_rms * 0.88 + inst_rms * 0.12
        };
        let gate_rms_db = linear_to_dbfs(self.gate_env_rms, -96.0);

        // Speaker voiceprint enrollment branch (never transmits live speech while enrolling)
        if enrolling {
            let vad = self.vad.get_or_insert_with(|| {
                SileroVadGate::new(
                    self.config.vad_threshold,
                    self.config.vad_hangover_ms,
                    self.config.vad_preroll_ms,
                )
            });
            let (vad_prob, _post_df_16k) = vad.feed_and_score_10ms(&self.processed_10ms);
            let (still_enrolling, enroll_pct) = if let Some(vp) = self.voiceprint.as_mut() {
                if let Some(done) = vp.push_enroll_frame(&vp_pcm_16k, vad_prob, gate_rms_db) {
                    self.completed_voiceprint = Some(done);
                    self.completed_voiceprint_ref_pcm = vp.take_completed_ref_pcm();
                    vp.set_profile(Some(done));
                    vad.reset();
                    self.reset_vp_frontend();
                    // Keep enrolling=true at 100% until EngineCmd::VoiceprintEnrolled commits cfg.
                    (true, 100)
                } else {
                    (vp.is_enrolling(), vp.enroll_progress_pct())
                }
            } else {
                (false, 0)
            };
            if let Some(diag) = diagnostics {
                diag.observe_tx_processed(&self.processed_10ms, self.smoothed_ns_reduction_db);
                diag.set_tx_state(vad_prob, false, false, false);
                diag.set_tx_gate_metrics(gate_rms_db, VadGateReason::Idle as u8, -1.0);
                diag.set_voiceprint_enroll_state(still_enrolling, enroll_pct);
            }
            if self.was_transmitting {
                self.was_transmitting = false;
                self.pending_packets.clear();
                let term = self.flush_fade_out_terminator();
                self.active_target = target;
                return term;
            }
            self.active_target = target;
            self.accum_samples = 0;
            self.last_tx_sample = 0.0;
            return None;
        }

        // Stage 4: Neural Silero VAD v6.2 + Near-field energy gate + Optional Speaker Voiceprint
        let (should_tx, vad_prob, vad_open, vad_just_opened, gate_reason, vp_score) =
            match self.config.transmit_mode {
                TransmitMode::Vad => {
                    let vp_floor = Self::voiceprint_preroll_floor(&self.config);
                    let vad = self.vad.get_or_insert_with(|| {
                        let mut g = SileroVadGate::new(
                            self.config.vad_threshold,
                            self.config.vad_hangover_ms,
                            self.config.vad_preroll_ms,
                        );
                        g.set_voiceprint_preroll_floor(vp_floor);
                        g
                    });
                    if target > 0 {
                        vad.reset();
                        if let Some(vp) = self.voiceprint.as_mut() {
                            vp.reset_utterance();
                        }
                        self.reset_vp_frontend();
                        (true, 1.0, true, false, VadGateReason::Open, -1.0)
                    } else {
                        let gate_was_open = vad.is_open();
                        let (vad_prob, _post_df_16k) = vad.feed_and_score_10ms(&self.processed_10ms);
                        let (level_onset_ok, level_hold_ok) = if self.config.vad_min_db <= -59.5 {
                            (true, true)
                        } else {
                            (
                                gate_rms_db >= self.config.vad_min_db,
                                gate_rms_db >= self.config.vad_min_db - 10.0,
                            )
                        };
                        let (spk_onset_ok, spk_hold_ok, vp_score, spk_pending) =
                            if campp_active && let Some(vp_eng) = self.voiceprint.as_mut() {
                                let vp = vp_eng.evaluate_16k(
                                    &vp_pcm_16k,
                                    vad_prob,
                                    gate_rms_db,
                                    self.config.voiceprint_threshold,
                                    gate_was_open,
                                );
                                (vp.onset_ok, vp.hold_ok, vp.score, vp.pending)
                            } else {
                                (true, true, -1.0, false)
                            };
                        let d = vad.evaluate_gate_ex(
                            &self.processed_10ms,
                            vad_prob,
                            level_onset_ok,
                            level_hold_ok,
                            spk_onset_ok,
                            spk_hold_ok,
                            spk_pending,
                        );
                        (
                            d.gate_open,
                            d.probability,
                            d.gate_open,
                            d.just_opened,
                            d.gate_reason,
                            vp_score,
                        )
                    }
                }
                TransmitMode::PushToTalk => (
                    ptt_active,
                    if ptt_active { 1.0 } else { 0.0 },
                    ptt_active,
                    false,
                    if ptt_active {
                        VadGateReason::Open
                    } else {
                        VadGateReason::Idle
                    },
                    -1.0,
                ),
                TransmitMode::Continuous => (true, 1.0, true, false, VadGateReason::Open, -1.0),
            };

        if want_tse && can_sleep_tse && !self.tse_sleeping {
            if raw_wake_prob < Self::TSE_WAKE_PROB_HOLD && !vad_open && !self.was_transmitting {
                self.tse_idle_frames = self.tse_idle_frames.saturating_add(1);
                if self.tse_idle_frames >= Self::TSE_SLEEP_HANGOVER_FRAMES {
                    self.reset_tse_frontend();
                }
            } else {
                self.tse_idle_frames = 0;
            }
        }

        if let Some(diag) = diagnostics {
            diag.set_tx_state(vad_prob, vad_open, ptt_active, should_tx && !skip_encode);
            diag.set_tx_gate_metrics(gate_rms_db, gate_reason as u8, vp_score);
        }

        if skip_encode {
            if let Some(diag) = diagnostics {
                diag.observe_tx_processed(&self.processed_10ms, self.smoothed_ns_reduction_db);
            }
            if self.was_transmitting {
                self.was_transmitting = false;
                self.pending_packets.clear();
                let term = self.flush_fade_out_terminator();
                self.active_target = target;
                return term;
            }
            self.active_target = target;
            self.accum_samples = 0;
            self.last_tx_sample = 0.0;
            return None;
        }

        // Transition: Target changed mid-stream (e.g. whisper released while VAD/PTT stays live)
        if self.was_transmitting && target != self.active_target {
            self.was_transmitting = false;
            self.pending_packets.clear();
            let term = self.flush_fade_out_terminator();
            self.active_target = target;
            if should_tx {
                if let Some(agc) = self.direct_agc.as_mut() {
                    agc.process_10ms_in_place(&mut self.processed_10ms);
                }
                if let Some(diag) = diagnostics {
                    diag.observe_tx_processed(&self.processed_10ms, self.smoothed_ns_reduction_db);
                }
                self.was_transmitting = true;
                self.frame_20ms_buf[..FRAME_SAMPLES_10MS].copy_from_slice(&self.processed_10ms);
                Self::apply_onset_ramp(&mut self.frame_20ms_buf[..Self::RAMP_SAMPLES_5MS]);
                self.accum_samples = FRAME_SAMPLES_10MS;
            } else if let Some(diag) = diagnostics {
                diag.observe_tx_processed(&self.processed_10ms, self.smoothed_ns_reduction_db);
            }
            return term;
        }

        // Transition: Active -> Idle => send clickless fade-out silent terminator frame on active_target
        if self.was_transmitting && !should_tx {
            if let Some(diag) = diagnostics {
                diag.observe_tx_processed(&self.processed_10ms, self.smoothed_ns_reduction_db);
            }
            self.was_transmitting = false;
            self.pending_packets.clear();
            let term = self.flush_fade_out_terminator();
            self.active_target = target;
            return term;
        }

        if !should_tx {
            // Show clean post-DF3 level on live monitor, but NEVER run AGC2 on rejected silence/chatter.
            if let Some(diag) = diagnostics {
                diag.observe_tx_processed(&self.processed_10ms, self.smoothed_ns_reduction_db);
            }
            self.active_target = target;
            self.accum_samples = 0;
            self.last_tx_sample = 0.0;
            return None;
        }

        // Stage 5: Post-gate AGC2 runs ONLY on frames that will actually be transmitted
        let just_started = !self.was_transmitting;
        if just_started {
            self.was_transmitting = true;
            self.active_target = target;
            // On Silero VAD onset, flush the full 0-150 ms pre-roll FIFO (already post-DF3!)
            if self.config.transmit_mode == TransmitMode::Vad && vad_just_opened {
                let count = self
                    .vad
                    .as_mut()
                    .map_or(0, |v| v.take_preroll_into(&mut self.preroll_scratch));
                if let Some(agc) = self.direct_agc.as_mut() {
                    for frame in self.preroll_scratch.iter_mut().take(count) {
                        agc.process_10ms_in_place(frame);
                    }
                    agc.process_10ms_in_place(&mut self.processed_10ms);
                }
                if let Some(diag) = diagnostics {
                    diag.observe_tx_processed(&self.processed_10ms, self.smoothed_ns_reduction_db);
                }
                if count > 0 && self.accum_samples == 0 {
                    // Build sequential pairs across [pre[0..count], processed_10ms]
                    let total_frames = count + 1;
                    let pairs = total_frames / 2;
                    let mut first_pkt = None;
                    for p in 0..pairs {
                        let idx_a = p * 2;
                        let idx_b = idx_a + 1;
                        let f_a = &self.preroll_scratch[idx_a];
                        let f_b = if idx_b < count {
                            &self.preroll_scratch[idx_b]
                        } else {
                            &self.processed_10ms
                        };
                        self.frame_20ms_buf[..FRAME_SAMPLES_10MS].copy_from_slice(f_a);
                        self.frame_20ms_buf[FRAME_SAMPLES_10MS..FRAME_SAMPLES_20MS]
                            .copy_from_slice(f_b);
                        if p == 0 {
                            Self::apply_onset_ramp(&mut self.frame_20ms_buf[..Self::RAMP_SAMPLES_5MS]);
                        }
                        self.last_tx_sample = self.frame_20ms_buf[FRAME_SAMPLES_20MS - 1];
                        if let Some(pkt) = self.encode_chunk(2, false) {
                            if first_pkt.is_none() {
                                first_pkt = Some(pkt);
                            } else {
                                self.pending_packets.push_back(pkt);
                            }
                        }
                    }
                    if total_frames % 2 == 1 {
                        // Odd trailing frame (always processed_10ms) starts the next 20 ms pair cleanly
                        self.frame_20ms_buf[..FRAME_SAMPLES_10MS]
                            .copy_from_slice(&self.processed_10ms);
                        self.accum_samples = FRAME_SAMPLES_10MS;
                    } else {
                        self.accum_samples = 0;
                    }
                    return first_pkt;
                }
            } else {
                if let Some(agc) = self.direct_agc.as_mut() {
                    agc.process_10ms_in_place(&mut self.processed_10ms);
                }
                if let Some(diag) = diagnostics {
                    diag.observe_tx_processed(&self.processed_10ms, self.smoothed_ns_reduction_db);
                }
            }
        } else {
            if let Some(agc) = self.direct_agc.as_mut() {
                agc.process_10ms_in_place(&mut self.processed_10ms);
            }
            if let Some(diag) = diagnostics {
                diag.observe_tx_processed(&self.processed_10ms, self.smoothed_ns_reduction_db);
            }
        }

        let end = self.accum_samples + FRAME_SAMPLES_10MS;
        self.frame_20ms_buf[self.accum_samples..end].copy_from_slice(&self.processed_10ms);
        self.accum_samples = end;

        if just_started {
            Self::apply_onset_ramp(&mut self.frame_20ms_buf[..Self::RAMP_SAMPLES_5MS]);
        }

        if self.accum_samples >= FRAME_SAMPLES_20MS {
            self.accum_samples = 0;
            self.last_tx_sample = self.frame_20ms_buf[FRAME_SAMPLES_20MS - 1];
            return self.encode_chunk(2, false);
        }

        None
    }

    #[inline]
    fn apply_onset_ramp(slice: &mut [f32]) {
        let inv_ramp = 1.0 / Self::RAMP_SAMPLES_5MS as f32;
        for (i, s) in slice.iter_mut().enumerate() {
            *s *= i as f32 * inv_ramp;
        }
    }

    fn encode_chunk(&mut self, frames_10ms: u8, is_last: bool) -> Option<TxEncodedPacket> {
        let sample_count = usize::from(frames_10ms) * FRAME_SAMPLES_10MS;
        match self
            .encoder
            .encode(&self.frame_20ms_buf[..sample_count], &mut self.encode_buf)
        {
            Ok(len) if len > 0 => Some(TxEncodedPacket {
                payload: Bytes::copy_from_slice(&self.encode_buf[..len]),
                frames_10ms,
                is_last,
                target: self.active_target,
            }),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    #[test]
    fn tx_pipeline_ptt_emits_20ms_packets_and_terminator_on_release() {
        let cfg = TxConfig {
            transmit_mode: TransmitMode::PushToTalk,
            denoise_strength: DeepFilterStrength::Off,
            ..TxConfig::default()
        };
        let mut tx = TxPipeline::new(cfg).unwrap();
        let diag = AtomicAudioDiagnostics::new();
        let render = [0.0f32; FRAME_SAMPLES_10MS];
        let mut tone = [0.0f32; FRAME_SAMPLES_10MS];
        for (i, s) in tone.iter_mut().enumerate() {
            *s = (i as f32 * 0.1).sin() * 0.25;
        }

        tx.feed_render_10ms(&render);
        assert!(tx.process_capture_10ms(&tone, true, false, Some(&diag)).is_none());
        let pkt = tx
            .process_capture_10ms(&tone, true, false, Some(&diag))
            .expect("second 10ms frame should emit 20ms packet");
        assert_eq!(pkt.frames_10ms, 2);
        assert!(!pkt.is_last);

        let term = tx
            .process_capture_10ms(&tone, false, false, Some(&diag))
            .expect("PTT release should emit terminator");
        assert!(term.is_last);
        assert!(tx.process_capture_10ms(&tone, false, false, Some(&diag)).is_none());
    }

    #[test]
    fn tx_pipeline_self_mute_skips_dsp_and_emits_terminator() {
        let cfg = TxConfig {
            transmit_mode: TransmitMode::Continuous,
            denoise_strength: DeepFilterStrength::Off,
            ..TxConfig::default()
        };
        let mut tx = TxPipeline::new(cfg).unwrap();
        let diag = AtomicAudioDiagnostics::new();
        let tone = [0.2f32; FRAME_SAMPLES_10MS];

        assert!(tx.process_capture_10ms(&tone, false, false, Some(&diag)).is_none());
        assert!(tx.process_capture_10ms(&tone, false, false, Some(&diag)).is_some());

        let term = tx
            .process_capture_10ms(&tone, false, true, Some(&diag))
            .expect("mute should emit terminator");
        assert!(term.is_last);
        assert!(tx.process_capture_10ms(&tone, false, true, Some(&diag)).is_none());
        assert!(!diag.snapshot().tx_active);
    }

    #[test]
    fn tx_pipeline_applies_mic_gain_and_smooth_onset_offset_ramps() {
        use crate::codec::VoiceDecoder;

        let make_cfg = |mic_gain_db: f32| TxConfig {
            transmit_mode: TransmitMode::Continuous,
            enable_hpf: false,
            enable_aec3: false,
            denoise_strength: DeepFilterStrength::Off,
            enable_agc2: false,
            mic_gain_db,
            ..TxConfig::default()
        };

        let mut frame = [0.0f32; FRAME_SAMPLES_10MS];
        for (i, s) in frame.iter_mut().enumerate() {
            *s = (TAU * 350.0 * i as f32 / 48_000.0).sin() * 0.04;
        }

        let mut tx_flat = TxPipeline::new(make_cfg(0.0)).unwrap();
        let mut dec_flat = VoiceDecoder::new().unwrap();
        assert!(tx_flat.process_capture_10ms(&frame, false, false, None).is_none());
        let pkt_flat = tx_flat.process_capture_10ms(&frame, false, false, None).unwrap();
        let mut out_flat = [0.0f32; FRAME_SAMPLES_20MS];
        dec_flat.decode(&pkt_flat.payload, FRAME_SAMPLES_20MS, &mut out_flat).unwrap();

        let mut tx_boost = TxPipeline::new(make_cfg(12.0)).unwrap();
        let mut dec_boost = VoiceDecoder::new().unwrap();
        assert!(tx_boost.process_capture_10ms(&frame, false, false, None).is_none());
        let pkt_boost = tx_boost.process_capture_10ms(&frame, false, false, None).unwrap();
        let mut out_boost = [0.0f32; FRAME_SAMPLES_20MS];
        dec_boost.decode(&pkt_boost.payload, FRAME_SAMPLES_20MS, &mut out_boost).unwrap();

        let onset_rms: f32 = (out_boost[..60].iter().map(|s| s * s).sum::<f32>() / 60.0).sqrt();
        let steady_boost_rms: f32 =
            (out_boost[300..900].iter().map(|s| s * s).sum::<f32>() / 600.0).sqrt();
        let steady_flat_rms: f32 =
            (out_flat[300..900].iter().map(|s| s * s).sum::<f32>() / 600.0).sqrt();

        assert!(onset_rms < steady_boost_rms * 0.35, "expected soft onset: {onset_rms} vs {steady_boost_rms}");
        assert!(steady_boost_rms > steady_flat_rms * 2.5, "expected ~4x boost: {steady_boost_rms} vs {steady_flat_rms}");
    }

    #[test]
    fn tx_pipeline_lazy_switching_between_hpf_deepfilter_and_aec3() {
        let hpf_only_cfg = TxConfig {
            transmit_mode: TransmitMode::Continuous,
            enable_hpf: true,
            enable_aec3: false,
            denoise_strength: DeepFilterStrength::Off,
            enable_agc2: false,
            ..TxConfig::default()
        };
        let mut tx = TxPipeline::new(hpf_only_cfg.clone()).unwrap();
        assert!(!tx.has_linear_pipeline());
        assert!(!tx.has_deep_filter());
        assert!(!tx.has_agc2());

        tx.update_config(TxConfig {
            denoise_strength: DeepFilterStrength::Balanced18dB,
            enable_agc2: true,
            ..hpf_only_cfg.clone()
        });
        assert!(!tx.has_linear_pipeline());
        assert!(tx.has_deep_filter());
        assert!(tx.has_agc2());

        tx.update_config(TxConfig {
            enable_aec3: true,
            denoise_strength: DeepFilterStrength::Strong30dB,
            ..hpf_only_cfg.clone()
        });
        assert!(tx.has_linear_pipeline());
        assert!(tx.has_deep_filter());

        tx.update_config(hpf_only_cfg);
        assert!(!tx.has_linear_pipeline());
        assert!(!tx.has_deep_filter());
        assert!(!tx.has_agc2());
    }

    #[test]
    fn tx_pipeline_adaptive_dred_scales_with_network_packet_loss() {
        let cfg = TxConfig {
            denoise_strength: DeepFilterStrength::Off,
            bitrate_bps: 40_000,
            redundancy_mode: TxRedundancyMode::AutoAdaptive,
            ..TxConfig::default()
        };
        let mut tx = TxPipeline::new(cfg.clone()).unwrap();
        assert_eq!(tx.dred_duration_frames(), 0);
        tx.set_packet_loss_hint(2);
        assert_eq!(tx.dred_duration_frames(), 4);
        tx.set_packet_loss_hint(7);
        assert_eq!(tx.dred_duration_frames(), 8);
        tx.set_packet_loss_hint(18);
        assert_eq!(tx.dred_duration_frames(), 12);

        tx.update_config(TxConfig {
            redundancy_mode: TxRedundancyMode::Off,
            ..cfg.clone()
        });
        assert_eq!(tx.dred_duration_frames(), 0);

        tx.update_config(TxConfig {
            redundancy_mode: TxRedundancyMode::AlwaysOn,
            ..cfg
        });
        assert_eq!(tx.dred_duration_frames(), 12);
        tx.set_packet_loss_hint(0);
        assert_eq!(tx.dred_duration_frames(), 8);
    }

    #[test]
    fn tx_pipeline_vad_emits_full_120ms_preroll_burst_without_dropping_frames() {
        let cfg = TxConfig {
            transmit_mode: TransmitMode::Vad,
            denoise_strength: DeepFilterStrength::Off,
            enable_hpf: false,
            enable_agc2: false,
            vad_threshold: 0.35,
            vad_hangover_ms: 350,
            vad_preroll_ms: 120,
            ..TxConfig::default()
        };
        let mut tx = TxPipeline::new(cfg).unwrap();

        // Feed 15 quiet frames to fill the 120 ms (12 frame) pre-roll ring
        let quiet = [0.0005f32; FRAME_SAMPLES_10MS];
        for _ in 0..15 {
            assert!(tx.process_capture_10ms(&quiet, false, false, None).is_none());
        }

        // Trigger VAD onset on speech frame; 120 ms (12 frames) + 1 current = 13 frames ->
        // 6 sequential 20 ms packets immediately (120 ms) with trailing 10 ms buffered cleanly!
        tx.set_vad_prob_override(Some(0.92));
        let mut speech_frame = [0.0f32; FRAME_SAMPLES_10MS];
        for (i, s) in speech_frame.iter_mut().enumerate() {
            *s = (TAU * 320.0 * i as f32 / 48_000.0).sin() * 0.25;
        }
        let mut burst_packets = Vec::new();
        if let Some(pkt) = tx.process_capture_10ms(&speech_frame, false, false, None) {
            burst_packets.push(pkt);
            while let Some(extra) = tx.take_pending_packet() {
                burst_packets.push(extra);
            }
        }
        assert_eq!(
            burst_packets.len(),
            6,
            "expected exactly 6x20ms packets (120ms pre-roll) on Silero VAD onset, got {}",
            burst_packets.len()
        );
        let mut dec = crate::codec::VoiceDecoder::new().unwrap();
        let mut decoded = [0.0f32; FRAME_SAMPLES_20MS];
        for (idx, pkt) in burst_packets.iter().enumerate() {
            assert_eq!(pkt.frames_10ms, 2, "packet {idx} duration");
            assert!(!pkt.is_last, "packet {idx} should not terminate");
            let n = dec
                .decode(&pkt.payload, FRAME_SAMPLES_20MS, &mut decoded)
                .expect("decoded pre-roll packet");
            assert_eq!(n, FRAME_SAMPLES_20MS);
            assert!(decoded.iter().all(|v| v.is_finite()));
        }
        // Very next 10 ms speech frame completes the 7th 20 ms packet cleanly!
        let next_pkt = tx
            .process_capture_10ms(&speech_frame, false, false, None)
            .expect("following 10ms speech frame should complete odd buffered frame");
        assert_eq!(next_pkt.frames_10ms, 2);
    }

    #[test]
    fn tx_pipeline_whisper_release_sends_terminator_to_whisper_target_not_channel() {
        let cfg = TxConfig {
            transmit_mode: TransmitMode::Continuous,
            denoise_strength: DeepFilterStrength::Off,
            ..TxConfig::default()
        };
        let mut tx = TxPipeline::new(cfg).unwrap();
        let tone = [0.2f32; FRAME_SAMPLES_10MS];

        assert!(tx.process_capture_10ms_with_target(&tone, false, false, 1, None).is_none());
        let p1 = tx
            .process_capture_10ms_with_target(&tone, false, false, 1, None)
            .expect("initial whisper packet");
        assert_eq!(p1.target, 1);
        assert!(!p1.is_last);

        let term = tx
            .process_capture_10ms_with_target(&tone, false, false, 0, None)
            .expect("releasing whisper should emit fade-out terminator");
        assert_eq!(term.target, 1);
        assert!(term.is_last);

        let pub_pkt = tx
            .process_capture_10ms_with_target(&tone, false, false, 0, None)
            .expect("subsequent frame finishes 20ms public packet");
        assert_eq!(pub_pkt.target, 0);
        assert!(!pub_pkt.is_last);
    }

    #[test]
    fn tx_pipeline_always_on_dred_scales_and_resets_vad_and_df_cleanly() {
        let cfg = TxConfig {
            transmit_mode: TransmitMode::Vad,
            denoise_strength: DeepFilterStrength::Balanced18dB,
            redundancy_mode: TxRedundancyMode::AlwaysOn,
            bitrate_bps: 32_000,
            ..TxConfig::default()
        };
        let mut tx = TxPipeline::new(cfg.clone()).unwrap();
        assert_eq!(tx.dred_duration_frames(), 8);
        tx.set_packet_loss_hint(15);
        assert_eq!(tx.dred_duration_frames(), 12);

        // Whisper in VAD mode resets VAD so releasing whisper does not trigger pre-roll burst
        let speech = [0.25f32; FRAME_SAMPLES_10MS];
        tx.set_vad_prob_override(Some(0.92));
        let _ = tx.process_capture_10ms_with_target(&speech, false, false, 0, None);
        let _ = tx.process_capture_10ms_with_target(&speech, false, false, 1, None);
        tx.set_vad_prob_override(Some(0.0));
        let _ = tx.process_capture_10ms_with_target(&speech, false, false, 0, None);
        assert!(tx.take_pending_packet().is_none());

        // Transition to mute resets DeepFilterNet3 without panicking
        let _ = tx.process_capture_10ms_with_target(&speech, false, true, 0, None);
        assert!(!tx.is_transmitting());

        // Mode change resets VAD cleanly
        tx.update_config(TxConfig {
            transmit_mode: TransmitMode::PushToTalk,
            ..cfg
        });
        assert_eq!(tx.vad_last_prob(), 0.0);
    }

    #[test]
    fn tx_pipeline_default_vad_mode_transmits_real_speech_with_df3_and_agc2() {
        let cfg = TxConfig {
            transmit_mode: TransmitMode::Vad,
            denoise_strength: DeepFilterStrength::Balanced18dB,
            enable_hpf: true,
            enable_agc2: true,
            vad_threshold: 0.45,
            ..TxConfig::default()
        };
        let mut tx = TxPipeline::new(cfg).unwrap();

        let sr = 48_000.0f32;
        let mut speech_48k = vec![0.0f32; 48_000 * 3];
        let mut seed = 42u32;
        let mut phase = 0.0f32;
        let vowels = [
            (730.0f32, 1090.0f32, 2440.0f32),
            (270.0, 2290.0, 3010.0),
            (530.0, 1840.0, 2480.0),
            (300.0, 870.0, 2240.0),
        ];
        for (i, s) in speech_48k.iter_mut().enumerate() {
            let t = i as f32 / sr;
            let syl = ((t * 4.0) as usize) % 4;
            let frac = (t * 4.0).fract();
            let (f1, f2, f3) = vowels[syl];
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
            let fric = if frac < 0.12 { wn * 0.04 } else { 0.0 };
            *s = (v * 0.12 * env + fric).clamp(-0.95, 0.95);
        }

        let mut packets = Vec::new();
        let mut max_prob = 0.0f32;
        for arr in speech_48k.as_chunks::<FRAME_SAMPLES_10MS>().0 {
            if let Some(pkt) = tx.process_capture_10ms(arr, false, false, None) {
                packets.push(pkt);
                while let Some(extra) = tx.take_pending_packet() {
                    packets.push(extra);
                }
            }
            max_prob = max_prob.max(tx.vad_last_prob());
        }
        assert!(
            max_prob > 0.65,
            "expected default TxPipeline Silero VAD v6.2 to detect speech > 0.65, got {max_prob}"
        );
        assert!(
            packets.len() >= 10,
            "expected default VAD pipeline to transmit speech packets, got {}",
            packets.len()
        );

        let mut dec = crate::codec::VoiceDecoder::new().unwrap();
        let mut pcm_out = [0.0f32; FRAME_SAMPLES_20MS];
        for pkt in packets.iter().take(5) {
            let n = dec
                .decode(&pkt.payload, FRAME_SAMPLES_20MS, &mut pcm_out)
                .expect("decoded VAD speech packet");
            assert_eq!(n, FRAME_SAMPLES_20MS);
            assert!(pcm_out.iter().all(|v| v.is_finite()));
        }
    }

    fn synth_speaker_48k(
        base_f0: f32,
        formants: (f32, f32, f32),
        tilt_hz: f32,
        amp: f32,
        secs: f32,
    ) -> Vec<f32> {
        let sr = 48_000.0f32;
        let n = (sr * secs) as usize;
        let mut out = vec![0.0f32; n];
        let mut phase = 0.0f32;
        for (i, s) in out.iter_mut().enumerate() {
            let t = i as f32 / sr;
            let f0 = base_f0 + (base_f0 * 0.08) * (TAU * 1.4 * t).sin();
            phase += f0 / sr;
            if phase >= 1.0 {
                phase -= 1.0;
            }
            let (f1, f2, f3) = formants;
            let mut v = 0.0f32;
            for h in 1..28 {
                let f = f0 * h as f32;
                if f >= 7_800.0 {
                    break;
                }
                let g1 = (-((f - f1) / 110.0).powi(2)).exp();
                let g2 = 0.70 * (-((f - f2) / 160.0).powi(2)).exp();
                let g3 = 0.35 * (-((f - f3) / 220.0).powi(2)).exp();
                let tilt = 1.0 / (1.0 + (f / tilt_hz));
                v += (g1 + g2 + g3) * tilt * (TAU * h as f32 * phase).sin();
            }
            *s = (v * amp).clamp(-0.95, 0.95);
        }
        out
    }

    #[test]
    fn tx_pipeline_keeps_df3_continuous_across_silence_and_transmits_clean_speech() {
        let cfg = TxConfig {
            transmit_mode: TransmitMode::Vad,
            denoise_strength: DeepFilterStrength::Balanced18dB,
            enable_hpf: true,
            enable_agc2: true,
            vad_threshold: 0.45,
            vad_min_db: -42.0,
            vad_preroll_ms: 120,
            ..TxConfig::default()
        };
        let mut tx = TxPipeline::new(cfg).unwrap();
        let diag = AtomicAudioDiagnostics::new();

        // 3.5 s of low room noise (-55 dBFS) keeps DF3 active with nonzero attenuation metric
        let mut seed = 0x1234_5678u32;
        for _ in 0..350 {
            let mut ambient = [0.0f32; FRAME_SAMPLES_10MS];
            for s in &mut ambient {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *s = (((seed >> 8) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0) * 0.0018;
            }
            assert!(tx.process_capture_10ms(&ambient, false, false, Some(&diag)).is_none());
        }
        assert!(
            diag.snapshot().tx_ns_reduction_db > 0.5,
            "expected continuous DF3 attenuation during quiet room floor, got {}",
            diag.snapshot().tx_ns_reduction_db
        );

        let sr = 48_000.0f32;
        let mut speech_48k = vec![0.0f32; 48_000 * 2];
        let mut phase = 0.0f32;
        let vowels = [
            (730.0f32, 1090.0f32, 2440.0f32),
            (270.0, 2290.0, 3010.0),
            (530.0, 1840.0, 2480.0),
            (300.0, 870.0, 2240.0),
        ];
        for (i, s) in speech_48k.iter_mut().enumerate() {
            let t = i as f32 / sr;
            let syl = ((t * 4.0) as usize) % 4;
            let frac = (t * 4.0).fract();
            let (f1, f2, f3) = vowels[syl];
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
            *s = (v * 0.12 * env).clamp(-0.95, 0.95);
        }

        let mut packets = Vec::new();
        for arr in speech_48k.as_chunks::<FRAME_SAMPLES_10MS>().0 {
            if let Some(pkt) = tx.process_capture_10ms(arr, false, false, Some(&diag)) {
                packets.push(pkt);
                while let Some(extra) = tx.take_pending_packet() {
                    packets.push(extra);
                }
            }
        }
        assert!(packets.len() >= 10, "expected speech packets, got {}", packets.len());

        let mut dec = crate::codec::VoiceDecoder::new().unwrap();
        let mut pcm_out = [0.0f32; FRAME_SAMPLES_20MS];
        let mut max_abs = 0.0f32;
        for pkt in &packets {
            let n = dec
                .decode(&pkt.payload, FRAME_SAMPLES_20MS, &mut pcm_out)
                .expect("decoded VAD packet");
            assert_eq!(n, FRAME_SAMPLES_20MS);
            for &s in &pcm_out {
                assert!(s.is_finite());
                max_abs = max_abs.max(s.abs());
            }
        }
        assert!(max_abs > 0.02, "expected non-silent decoded speech, got {max_abs}");
    }

    #[test]
    fn tx_pipeline_near_field_gate_blocks_distant_voice_even_with_agc2_and_high_vad_prob() {
        let cfg = TxConfig {
            transmit_mode: TransmitMode::Vad,
            denoise_strength: DeepFilterStrength::Off,
            enable_hpf: false,
            enable_agc2: true,
            vad_threshold: 0.45,
            vad_min_db: -42.0,
            ..TxConfig::default()
        };
        let mut tx = TxPipeline::new(cfg).unwrap();
        let diag = AtomicAudioDiagnostics::new();
        tx.set_vad_prob_override(Some(0.95));

        // Distant faint speech (~ -52 dBFS RMS) must be blocked by near-field energy gate
        let mut distant = [0.0f32; FRAME_SAMPLES_10MS];
        for (i, s) in distant.iter_mut().enumerate() {
            *s = (TAU * 320.0 * i as f32 / 48_000.0).sin() * 0.0035;
        }
        for _ in 0..40 {
            assert!(
                tx.process_capture_10ms(&distant, false, false, Some(&diag))
                    .is_none()
            );
        }
        assert_eq!(
            diag.snapshot().vad_gate_reason,
            VadGateReason::BlockedByLevel as u8
        );
        assert!(!diag.snapshot().tx_active);

        // Near-field speech (~ -22 dBFS RMS) opens immediately and transmits
        let mut near = [0.0f32; FRAME_SAMPLES_10MS];
        for (i, s) in near.iter_mut().enumerate() {
            *s = (TAU * 320.0 * i as f32 / 48_000.0).sin() * 0.11;
        }
        let mut emitted = 0usize;
        for _ in 0..20 {
            if tx.process_capture_10ms(&near, false, false, Some(&diag)).is_some() {
                emitted += 1;
                while tx.take_pending_packet().is_some() {
                    emitted += 1;
                }
            }
        }
        assert!(emitted > 0, "expected near-field speech to transmit");
        assert_eq!(diag.snapshot().vad_gate_reason, VadGateReason::Open as u8);
    }

    #[test]
    fn tx_pipeline_voiceprint_enrolls_passes_owner_and_blocks_bystander() {
        let cfg = TxConfig {
            transmit_mode: TransmitMode::Vad,
            denoise_strength: DeepFilterStrength::Off,
            enable_hpf: false,
            enable_agc2: false,
            vad_threshold: 0.45,
            vad_min_db: -45.0,
            vad_preroll_ms: 120,
            voiceprint_enabled: true,
            voiceprint_threshold: DEFAULT_VOICEPRINT_THRESHOLD,
            ..TxConfig::default()
        };
        let mut tx = TxPipeline::new(cfg.clone()).unwrap();
        tx.set_voiceprint_sync_mode(true);
        let diag = AtomicAudioDiagnostics::new();
        tx.set_vad_prob_override(Some(0.92));

        let spk_a = synth_speaker_48k(120.0, (520.0, 1180.0, 2400.0), 900.0, 0.14, 4.6);
        let spk_b = synth_speaker_48k(240.0, (820.0, 2250.0, 3250.0), 2200.0, 0.14, 1.2);

        tx.start_voiceprint_enroll();
        assert!(tx.is_voiceprint_enrolling());
        let mut enrolled = None;
        for arr in spk_a.as_chunks::<FRAME_SAMPLES_10MS>().0 {
            // Enrollment must never transmit audio
            assert!(tx.process_capture_10ms(arr, false, false, Some(&diag)).is_none());
            if let Some(p) = tx.take_completed_voiceprint() {
                enrolled = Some(p);
                break;
            }
        }
        let profile = enrolled.expect("enrollment should produce profile");
        assert!(profile.is_valid());
        assert!(!tx.is_voiceprint_enrolling());

        // Pre-roll expands to cover async onset verification.
        let mut mismatched_profile = profile;
        for v in &mut mismatched_profile.embedding {
            *v = -*v;
        }
        tx.update_config(TxConfig {
            speaker_profile: Some(mismatched_profile),
            ..cfg.clone()
        });
        assert_eq!(
            tx.vad.as_ref().unwrap().preroll_frames(),
            VOICEPRINT_PREROLL_FLOOR_FRAMES
        );

        // Non-matching speaker profile (orthogonal/negated neural embedding) must stay blocked.
        // Real human multi-speaker separation is validated by
        // `voiceprint::tests::real_chinese_tx_pipeline_voiceprint_discriminates_speakers`.
        let mut bystander_emitted = 0usize;
        for arr in spk_b.as_chunks::<FRAME_SAMPLES_10MS>().0 {
            if tx.process_capture_10ms(arr, false, false, Some(&diag)).is_some() {
                bystander_emitted += 1;
            }
        }
        assert_eq!(
            bystander_emitted, 0,
            "mismatched voiceprint should be blocked (last score={})",
            diag.snapshot().voiceprint_score
        );
        assert_eq!(
            diag.snapshot().vad_gate_reason,
            VadGateReason::BlockedByVoiceprint as u8
        );

        // Switch to enrolled owner profile, flush silence (>300 ms), and verify owner transmits.
        tx.update_config(TxConfig {
            speaker_profile: Some(profile),
            ..cfg.clone()
        });
        let silence = [0.0f32; FRAME_SAMPLES_10MS];
        tx.set_vad_prob_override(Some(0.02));
        for _ in 0..35 {
            let _ = tx.process_capture_10ms(&silence, false, false, Some(&diag));
        }

        tx.set_vad_prob_override(Some(0.92));
        let mut owner_emitted = 0usize;
        for arr in spk_a[..48_000].as_chunks::<FRAME_SAMPLES_10MS>().0 {
            if tx.process_capture_10ms(arr, false, false, Some(&diag)).is_some() {
                owner_emitted += 1;
                while tx.take_pending_packet().is_some() {
                    owner_emitted += 1;
                }
            }
        }
        assert!(
            owner_emitted > 0,
            "enrolled owner voice should transmit (last score={})",
            diag.snapshot().voiceprint_score
        );
        assert_eq!(diag.snapshot().vad_gate_reason, VadGateReason::Open as u8);

        // Disabling voiceprint restores the user's configured pre-roll target.
        tx.update_config(TxConfig {
            voiceprint_enabled: false,
            speaker_profile: Some(profile),
            ..cfg
        });
        assert_eq!(tx.vad.as_ref().unwrap().preroll_frames(), 12);
    }

    #[test]
    fn tx_pipeline_auto_adaptive_uses_celt_at_high_bitrate_when_loss_zero() {
        let cfg = TxConfig {
            transmit_mode: TransmitMode::Continuous,
            denoise_strength: DeepFilterStrength::Off,
            enable_hpf: false,
            enable_agc2: false,
            redundancy_mode: TxRedundancyMode::AutoAdaptive,
            bitrate_bps: 128_000,
            ..TxConfig::default()
        };
        let mut tx = TxPipeline::new(cfg).unwrap();
        assert_eq!(tx.dred_duration_frames(), 0);

        let speech = synth_speaker_48k(160.0, (600.0, 1400.0, 2600.0), 1400.0, 0.25, 0.8);
        let mut celt_count = 0usize;
        let mut checked = 0usize;
        for arr in speech.as_chunks::<FRAME_SAMPLES_10MS>().0 {
            if let Some(pkt) = tx.process_capture_10ms(arr, false, false, None) {
                assert!(
                    !crate::codec::VoiceDecoder::packet_has_fec(&pkt.payload),
                    "expected FEC disabled at 0% loss in AutoAdaptive mode"
                );
                let toc_cfg = pkt.payload[0] >> 3;
                if toc_cfg >= 16 {
                    celt_count += 1;
                }
                checked += 1;
            }
        }
        assert!(checked >= 10, "expected >=10 encoded packets, got {checked}");
        assert!(
            celt_count * 2 >= checked,
            "expected CELT-only TOC configs (>=16) at 128 kbps and 0% loss, got {celt_count}/{checked}"
        );

        tx.set_packet_loss_hint(5);
        assert_eq!(tx.dred_duration_frames(), 8);
    }

    #[test]
    fn tx_pipeline_default_config_transmits_quiet_clean_speech_without_chopping() {
        let cfg = TxConfig::default();
        assert!(cfg.vad_min_db <= -59.5);
        let mut tx = TxPipeline::new(cfg).unwrap();
        let diag = AtomicAudioDiagnostics::new();
        tx.set_vad_prob_override(Some(0.90));

        // Build ~1.5 s of quiet clean multi-vowel speech at -42 dBFS RMS (~0.00794)
        const VOWELS: [(f32, f32, f32); 5] = [
            (730.0, 1090.0, 2440.0),
            (530.0, 1840.0, 2480.0),
            (270.0, 2290.0, 3010.0),
            (570.0, 840.0, 2410.0),
            (300.0, 870.0, 2240.0),
        ];
        let mut phase = 0.0f32;
        let mut sample_idx = 0usize;
        let mut emitted_packets = 0usize;
        let mut gate_open_frames = 0usize;
        let mut blocked_frames = 0usize;

        for step in 0..150usize {
            let mut frame = [0.0f32; FRAME_SAMPLES_10MS];
            let mut sq = 0.0f32;
            for s in &mut frame {
                let t = sample_idx as f32 / 48_000.0;
                let (f1, f2, f3) = VOWELS[(sample_idx / 12_000) % VOWELS.len()];
                sample_idx += 1;
                let f0 = 140.0 + 16.0 * (TAU * 2.2 * t).sin();
                phase += f0 / 48_000.0;
                if phase >= 1.0 {
                    phase -= 1.0;
                }
                let mut v = 0.0f32;
                for h in 1..28 {
                    let f = f0 * h as f32;
                    if f >= 7_800.0 {
                        break;
                    }
                    let g1 = (-((f - f1) / 95.0).powi(2)).exp();
                    let g2 = 0.65 * (-((f - f2) / 140.0).powi(2)).exp();
                    let g3 = 0.30 * (-((f - f3) / 190.0).powi(2)).exp();
                    let tilt = 1.0 / (1.0 + f / 1200.0);
                    v += (g1 + g2 + g3) * tilt * (TAU * h as f32 * phase).sin();
                }
                *s = v;
                sq += v * v;
            }
            let rms = (sq / FRAME_SAMPLES_10MS as f32).sqrt().max(1e-6);
            let gain = 0.00794 / rms; // -42 dBFS RMS
            for s in &mut frame {
                *s = (*s * gain).clamp(-0.95, 0.95);
            }
            if tx.process_capture_10ms(&frame, false, false, Some(&diag)).is_some() {
                emitted_packets += 1;
                while tx.take_pending_packet().is_some() {
                    emitted_packets += 1;
                }
            }
            if step >= 15 {
                let d = diag.snapshot();
                if d.tx_active {
                    gate_open_frames += 1;
                }
                if d.vad_gate_reason == VadGateReason::BlockedByLevel as u8 {
                    blocked_frames += 1;
                }
            }
        }
        assert_eq!(blocked_frames, 0, "default TxConfig must never block -42 dBFS clean speech");
        assert!(
            gate_open_frames >= 130,
            "expected continuous transmission of quiet clean speech, got {gate_open_frames}/135"
        );
        assert!(emitted_packets >= 60, "expected >=60 Opus packets, got {emitted_packets}");
    }

    fn synth_syllabic_speech_48k(duration_s: f32, target_rms: f32) -> Vec<f32> {
        const VOWELS: [(f32, f32, f32); 4] = [
            (730.0, 1090.0, 2440.0),
            (270.0, 2290.0, 3010.0),
            (530.0, 1840.0, 2480.0),
            (300.0, 870.0, 2240.0),
        ];
        let sr = 48_000.0f32;
        let n_frames = ((duration_s * 100.0).round() as usize).max(1);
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
        for s in &mut raw {
            *s = (*s * gain).clamp(-0.95, 0.95);
        }
        raw
    }

    #[test]
    fn tx_pipeline_voiceprint_survives_df3_strength_changes_and_quiet_mic() {
        let base_cfg = TxConfig {
            transmit_mode: TransmitMode::Vad,
            denoise_strength: DeepFilterStrength::Balanced18dB,
            enable_hpf: true,
            enable_agc2: true,
            vad_threshold: 0.45,
            vad_min_db: -60.0,
            vad_preroll_ms: 120,
            voiceprint_enabled: true,
            voiceprint_threshold: DEFAULT_VOICEPRINT_THRESHOLD,
            speaker_profile: None,
            ..TxConfig::default()
        };
        let mut tx = TxPipeline::new(base_cfg.clone()).unwrap();
        tx.set_voiceprint_sync_mode(true);
        let diag = AtomicAudioDiagnostics::new();
        tx.set_vad_prob_override(Some(0.92));

        let spk = synth_syllabic_speech_48k(7.5, 0.10);
        tx.start_voiceprint_enroll();
        let mut profile = None;
        for arr in spk.as_chunks::<FRAME_SAMPLES_10MS>().0 {
            assert!(tx.process_capture_10ms(arr, false, false, Some(&diag)).is_none());
            if let Some(p) = tx.take_completed_voiceprint() {
                profile = Some(p);
                break;
            }
        }
        let profile = profile.expect("enrollment under Balanced18dB should succeed");
        assert!(profile.is_valid());

        for (label, strength, gain_db) in [
            ("Max", DeepFilterStrength::Max, 0.0f32),
            ("Off", DeepFilterStrength::Off, 0.0f32),
            ("Quiet -24dB", DeepFilterStrength::Balanced18dB, -24.0f32),
        ] {
            let mut eval_tx = TxPipeline::new(TxConfig {
                denoise_strength: strength,
                speaker_profile: Some(profile),
                ..base_cfg.clone()
            })
            .unwrap();
            eval_tx.set_voiceprint_sync_mode(true);
            eval_tx.set_vad_prob_override(Some(0.92));
            let eval_diag = AtomicAudioDiagnostics::new();
            let scale = 10.0f32.powf(gain_db / 20.0);
            let eval_pcm: Vec<f32> = spk[..96_000].iter().map(|&s| s * scale).collect();
            let mut emitted = 0usize;
            let mut max_score = -1.0f32;
            for arr in eval_pcm.as_chunks::<FRAME_SAMPLES_10MS>().0 {
                if eval_tx
                    .process_capture_10ms(arr, false, false, Some(&eval_diag))
                    .is_some()
                {
                    emitted += 1;
                    while eval_tx.take_pending_packet().is_some() {
                        emitted += 1;
                    }
                }
                max_score = max_score.max(eval_diag.snapshot().voiceprint_score);
            }
            assert!(
                emitted > 0 && max_score > 0.85,
                "[{label}] expected strong owner match, got emitted={emitted}, max_score={max_score:.3}"
            );
        }
    }

    fn synth_distinct_speaker_48k(duration_s: f32, target_rms: f32) -> Vec<f32> {
        const VOWELS: [(f32, f32, f32); 4] = [
            (850.0, 1450.0, 2900.0),
            (380.0, 2650.0, 3400.0),
            (660.0, 1180.0, 2750.0),
            (420.0, 990.0, 2600.0),
        ];
        let sr = 48_000.0f32;
        let n_frames = ((duration_s * 100.0).round() as usize).max(1);
        let mut raw = vec![0.0f32; n_frames * FRAME_SAMPLES_10MS];
        let mut phase = 0.0f32;
        let mut seed = 0x9E37_79B9u32;
        let mut active_sq = 0.0f32;
        let mut active_n = 0usize;

        for (i, s) in raw.iter_mut().enumerate() {
            let t = i as f32 / sr;
            let syl = ((t * 4.5) as usize) % VOWELS.len();
            let frac = (t * 4.5).fract();
            let (f1, f2, f3) = VOWELS[syl];
            let f0 = 250.0 + 35.0 * (TAU * 1.4 * t).sin() + 14.0 * (TAU * 3.1 * t).cos();
            phase += f0 / sr;
            if phase >= 1.0 {
                phase -= 1.0;
            }
            let env = if frac < 0.06 {
                frac / 0.06
            } else if frac < 0.78 {
                1.0
            } else if frac < 0.88 {
                (0.88 - frac) / 0.10
            } else {
                0.0
            };
            let mut v = 0.0f32;
            for h in 1..24 {
                let f = f0 * h as f32;
                let g1 = (-((f - f1) / 110.0).powi(2)).exp();
                let g2 = 0.70 * (-((f - f2) / 160.0).powi(2)).exp();
                let g3 = 0.35 * (-((f - f3) / 210.0).powi(2)).exp();
                let tilt = 1.0 / (1.0 + (f / 1500.0));
                v += (g1 + g2 + g3) * tilt * (TAU * h as f32 * phase).sin();
            }
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let wn = ((seed >> 8) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0;
            let fric = if frac < 0.10 { wn * 0.12 * env } else { 0.0 };
            let sample = v * env + fric;
            *s = sample;
            if (0.15..0.70).contains(&frac) {
                active_sq += sample * sample;
                active_n += 1;
            }
        }
        let active_rms = (active_sq / active_n.max(1) as f32).sqrt().max(1e-6);
        let gain = target_rms / active_rms;
        for s in &mut raw {
            *s = (*s * gain).clamp(-0.95, 0.95);
        }
        raw
    }

    #[test]
    fn tx_pipeline_voiceprint_early_onset_opens_faster_without_leaking_impostor() {
        let base_cfg = TxConfig {
            transmit_mode: TransmitMode::Vad,
            denoise_strength: DeepFilterStrength::Off,
            enable_hpf: true,
            enable_agc2: true,
            vad_threshold: 0.45,
            vad_min_db: -60.0,
            vad_preroll_ms: 120,
            voiceprint_enabled: true,
            voiceprint_threshold: DEFAULT_VOICEPRINT_THRESHOLD,
            speaker_profile: None,
            ..TxConfig::default()
        };
        let mut enroll_tx = TxPipeline::new(base_cfg.clone()).unwrap();
        enroll_tx.set_voiceprint_sync_mode(true);
        let diag = AtomicAudioDiagnostics::new();
        enroll_tx.set_vad_prob_override(Some(0.92));

        let owner_pcm = synth_syllabic_speech_48k(7.5, 0.10);
        enroll_tx.start_voiceprint_enroll();
        let mut profile = None;
        for arr in owner_pcm.as_chunks::<FRAME_SAMPLES_10MS>().0 {
            assert!(enroll_tx.process_capture_10ms(arr, false, false, Some(&diag)).is_none());
            if let Some(p) = enroll_tx.take_completed_voiceprint() {
                profile = Some(p);
                break;
            }
        }
        let profile = profile.expect("owner enrollment should succeed");

        // Owner onset after 30 frames of silence: should open well before legacy 40-frame floor
        let mut owner_tx = TxPipeline::new(TxConfig {
            speaker_profile: Some(profile),
            ..base_cfg.clone()
        })
        .unwrap();
        owner_tx.set_voiceprint_sync_mode(true);
        let silence = [0.0f32; FRAME_SAMPLES_10MS];
        owner_tx.set_vad_prob_override(Some(0.01));
        for _ in 0..30 {
            assert!(owner_tx.process_capture_10ms(&silence, false, false, None).is_none());
        }
        owner_tx.set_vad_prob_override(Some(0.92));
        let mut first_pkt_frame = None;
        for (idx, arr) in owner_pcm[..48_000].as_chunks::<FRAME_SAMPLES_10MS>().0.iter().enumerate()
        {
            if owner_tx.process_capture_10ms(arr, false, false, None).is_some() {
                first_pkt_frame = Some(idx + 1);
                break;
            }
        }
        let open_frame = first_pkt_frame.expect("owner should trigger TX packet");
        println!("early_onset_owner_open_frame={open_frame} ({} ms)", open_frame * 10);
        assert!(
            open_frame <= 32,
            "expected early owner onset <= 32 frames (320ms), got {open_frame} frames"
        );

        // Orthogonal/negated speaker profile against distinct-pitch/formant speech (2.0 s) must leak 0 packets.
        // Real human multi-speaker separation is covered by `real_chinese_tx_pipeline_voiceprint_discriminates_speakers`.
        let mut mismatched_profile = profile;
        for v in &mut mismatched_profile.embedding {
            *v = -*v;
        }
        let impostor_pcm = synth_distinct_speaker_48k(2.0, 0.10);
        let mut imp_tx = TxPipeline::new(TxConfig {
            speaker_profile: Some(mismatched_profile),
            ..base_cfg.clone()
        })
        .unwrap();
        imp_tx.set_voiceprint_sync_mode(true);
        imp_tx.set_vad_prob_override(Some(0.92));
        let mut imp_emitted = 0usize;
        for arr in impostor_pcm.as_chunks::<FRAME_SAMPLES_10MS>().0 {
            if imp_tx.process_capture_10ms(arr, false, false, None).is_some() {
                imp_emitted += 1;
                while imp_tx.take_pending_packet().is_some() {
                    imp_emitted += 1;
                }
            }
        }
        assert_eq!(imp_emitted, 0, "mismatched speaker leaked {imp_emitted} packets");
    }

    #[test]
    fn tx_pipeline_voiceprint_transmits_short_180ms_owner_phrase_and_blocks_impostor() {
        let base_cfg = TxConfig {
            transmit_mode: TransmitMode::Vad,
            denoise_strength: DeepFilterStrength::Off,
            enable_hpf: true,
            enable_agc2: true,
            vad_threshold: 0.45,
            vad_min_db: -45.0,
            vad_preroll_ms: 120,
            voiceprint_enabled: true,
            voiceprint_threshold: DEFAULT_VOICEPRINT_THRESHOLD,
            speaker_profile: None,
            ..TxConfig::default()
        };
        let mut enroll_tx = TxPipeline::new(base_cfg.clone()).unwrap();
        enroll_tx.set_voiceprint_sync_mode(true);
        enroll_tx.set_vad_prob_override(Some(0.92));

        let owner_pcm = synth_syllabic_speech_48k(7.5, 0.10);
        enroll_tx.start_voiceprint_enroll();
        let mut profile = None;
        for arr in owner_pcm.as_chunks::<FRAME_SAMPLES_10MS>().0 {
            assert!(enroll_tx.process_capture_10ms(arr, false, false, None).is_none());
            if let Some(p) = enroll_tx.take_completed_voiceprint() {
                profile = Some(p);
                break;
            }
        }
        let profile = profile.expect("owner enrollment should succeed");

        let silence = [0.0f32; FRAME_SAMPLES_10MS];
        let mut owner_tx = TxPipeline::new(TxConfig {
            speaker_profile: Some(profile),
            ..base_cfg.clone()
        })
        .unwrap();
        owner_tx.set_voiceprint_sync_mode(true);
        owner_tx.set_vad_prob_override(Some(0.01));
        for _ in 0..30 {
            assert!(owner_tx.process_capture_10ms(&silence, false, false, None).is_none());
        }
        owner_tx.set_vad_prob_override(Some(0.92));
        let owner_diag = AtomicAudioDiagnostics::new();
        let mut owner_emitted = 0usize;
        let mut max_score = -1.0f32;
        let mut last_reason = 0u8;
        let mut last_rms = -96.0f32;
        // Slice 100..280 ms spans the syllable boundary + fricative rather than a single static synthetic vowel.
        for arr in owner_pcm[10 * FRAME_SAMPLES_10MS..28 * FRAME_SAMPLES_10MS]
            .as_chunks::<FRAME_SAMPLES_10MS>()
            .0
        {
            if owner_tx.process_capture_10ms(arr, false, false, Some(&owner_diag)).is_some() {
                owner_emitted += 1;
                while owner_tx.take_pending_packet().is_some() {
                    owner_emitted += 1;
                }
            }
            let snap = owner_diag.snapshot();
            max_score = max_score.max(snap.voiceprint_score);
            last_reason = snap.vad_gate_reason;
            last_rms = snap.tx_gate_rms_db;
        }
        owner_tx.set_vad_prob_override(Some(0.01));
        for _ in 0..25 {
            if owner_tx.process_capture_10ms(&silence, false, false, Some(&owner_diag)).is_some() {
                owner_emitted += 1;
                while owner_tx.take_pending_packet().is_some() {
                    owner_emitted += 1;
                }
            }
            let snap = owner_diag.snapshot();
            max_score = max_score.max(snap.voiceprint_score);
            last_reason = snap.vad_gate_reason;
            last_rms = snap.tx_gate_rms_db;
        }
        assert!(
            owner_emitted >= 6,
            "expected short 180ms owner phrase to emit >= 6 packets, got {owner_emitted} (max_score={max_score:.4}, last_reason={last_reason}, last_rms={last_rms:.2})"
        );
        assert!(
            !owner_tx.is_transmitting(),
            "short phrase tail should close cleanly after trailing silence"
        );

        let mut mismatched_profile = profile;
        for v in &mut mismatched_profile.embedding {
            *v = -*v;
        }
        let imp_pcm = synth_distinct_speaker_48k(0.25, 0.10);
        let mut imp_tx = TxPipeline::new(TxConfig {
            speaker_profile: Some(mismatched_profile),
            ..base_cfg.clone()
        })
        .unwrap();
        imp_tx.set_voiceprint_sync_mode(true);
        imp_tx.set_vad_prob_override(Some(0.92));
        let mut imp_emitted = 0usize;
        for arr in imp_pcm[..18 * FRAME_SAMPLES_10MS].as_chunks::<FRAME_SAMPLES_10MS>().0 {
            if imp_tx.process_capture_10ms(arr, false, false, None).is_some() {
                imp_emitted += 1;
                while imp_tx.take_pending_packet().is_some() {
                    imp_emitted += 1;
                }
            }
        }
        imp_tx.set_vad_prob_override(Some(0.01));
        for _ in 0..25 {
            if imp_tx.process_capture_10ms(&silence, false, false, None).is_some() {
                imp_emitted += 1;
                while imp_tx.take_pending_packet().is_some() {
                    imp_emitted += 1;
                }
            }
        }
        assert_eq!(imp_emitted, 0, "mismatched short phrase leaked {imp_emitted} packets");
    }

    #[test]
    fn tx_pipeline_async_real_vad_df3_and_room_noise_transmits_short_phrases_under_1500ms_and_blocks_impostor()
    {
        use std::time::Duration;

        const WORKER_TIMEOUT: Duration = Duration::from_secs(30);

        let base_cfg = TxConfig {
            transmit_mode: TransmitMode::Vad,
            denoise_strength: DeepFilterStrength::Balanced18dB,
            enable_hpf: true,
            enable_agc2: true,
            vad_threshold: 0.45,
            vad_min_db: -60.0,
            vad_preroll_ms: 120,
            voiceprint_enabled: true,
            voiceprint_threshold: DEFAULT_VOICEPRINT_THRESHOLD,
            speaker_profile: None,
            ..TxConfig::default()
        };

        let make_noise_frame = |seed: &mut u32| -> [f32; FRAME_SAMPLES_10MS] {
            // -46 dBFS RMS ambient room/fan floor (0.00501 RMS -> ~0.00868 peak for uniform noise)
            let mut out = [0.0f32; FRAME_SAMPLES_10MS];
            for s in &mut out {
                *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let u = ((seed.wrapping_shr(8)) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0;
                *s = u * 0.00868;
            }
            out
        };
        let mix_with_noise = |pcm: &[f32], seed: &mut u32| -> Vec<f32> {
            let mut mixed = pcm.to_vec();
            for s in &mut mixed {
                *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let u = ((seed.wrapping_shr(8)) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0;
                *s = (*s + u * 0.00868).clamp(-0.99, 0.99);
            }
            mixed
        };

        let mut noise_seed = 0x2468_ACE1u32;
        let owner_pcm = synth_syllabic_speech_48k(8.0, 0.10);
        let owner_noisy = mix_with_noise(&owner_pcm, &mut noise_seed);

        // Enroll asynchronously under real Silero VAD + DF3 Balanced18dB + -46 dBFS ambient noise.
        let mut enroll_tx = TxPipeline::new(base_cfg.clone()).unwrap();
        let enroll_diag = AtomicAudioDiagnostics::new();
        enroll_tx.set_vad_prob_override(Some(0.92));
        enroll_tx.start_voiceprint_enroll();
        let mut profile = None;
        let mut enroll_max_vad = 0.0f32;
        let mut enroll_max_rms = -96.0f32;
        'enroll: for _pass in 0..3 {
            for arr in owner_noisy.as_chunks::<FRAME_SAMPLES_10MS>().0 {
                assert!(
                    enroll_tx
                        .process_capture_10ms(arr, false, false, Some(&enroll_diag))
                        .is_none()
                );
                let snap = enroll_diag.snapshot();
                enroll_max_vad = enroll_max_vad.max(snap.vad_probability);
                enroll_max_rms = enroll_max_rms.max(snap.tx_gate_rms_db);
                if let Some(p) = enroll_tx.take_completed_voiceprint() {
                    profile = Some(p);
                    break 'enroll;
                }
            }
        }
        if profile.is_none() {
            assert!(
                enroll_tx.wait_voiceprint_worker_idle(WORKER_TIMEOUT),
                "async enrollment worker timed out"
            );
            let dummy = make_noise_frame(&mut noise_seed);
            for _ in 0..4 {
                if let Some(p) = enroll_tx.take_completed_voiceprint() {
                    profile = Some(p);
                    break;
                }
                assert!(
                    enroll_tx
                        .process_capture_10ms(&dummy, false, false, Some(&enroll_diag))
                        .is_none()
                );
            }
        }
        let last_enroll_pct = enroll_diag.snapshot().voiceprint_enroll_progress;
        let profile = profile.unwrap_or_else(|| {
            panic!(
                "async enrollment under DF3 + noise + lagged VAD should succeed (progress={last_enroll_pct}%, max_vad={enroll_max_vad:.3}, max_rms={enroll_max_rms:.2} dBFS)"
            )
        });
        println!(
            "async_enroll_done frames={} self_sim={:.3}",
            profile.sample_frames, profile.enroll_self_sim
        );

        let run_phrase = |tx: &mut TxPipeline,
                          diag: &AtomicAudioDiagnostics,
                          segments: &[&[f32]],
                          gap_frames: usize,
                          tail_frames: usize,
                          seed: &mut u32|
         -> (usize, f32, f32, u8) {
            let mut emitted = 0usize;
            let mut max_score = -1.0f32;
            let mut max_prob = 0.0f32;
            let mut last_reason = 0u8;
            let mut in_flight_frames = 0usize;
            let mut pump = |frame: &[f32; FRAME_SAMPLES_10MS], vad_prob: f32| {
                tx.set_vad_prob_override(Some(vad_prob));
                if tx.process_capture_10ms(frame, false, false, Some(diag)).is_some() {
                    emitted += 1;
                    while tx.take_pending_packet().is_some() {
                        emitted += 1;
                    }
                }
                let snap = diag.snapshot();
                max_score = max_score.max(snap.voiceprint_score);
                max_prob = max_prob.max(snap.vad_probability);
                last_reason = snap.vad_gate_reason;
                if tx.voiceprint_has_in_flight_verify() {
                    in_flight_frames += 1;
                    if in_flight_frames >= 3 {
                        assert!(
                            tx.wait_voiceprint_worker_idle(WORKER_TIMEOUT),
                            "async voiceprint verify timed out"
                        );
                        in_flight_frames = 0;
                    }
                } else {
                    in_flight_frames = 0;
                }
            };
            for (seg_idx, seg) in segments.iter().enumerate() {
                if seg_idx > 0 {
                    for g in 0..gap_frames {
                        let nf = make_noise_frame(seed);
                        // First 5 frames of trailing noise simulate Silero VAD release lag.
                        let p = if g < 5 { 0.55 } else { 0.02 };
                        pump(&nf, p);
                    }
                }
                for (i, arr) in seg.as_chunks::<FRAME_SAMPLES_10MS>().0.iter().enumerate() {
                    // First 3 frames of speech simulate Silero 32 ms chunk attack lag.
                    let p = if i < 3 { 0.02 } else { 0.92 };
                    pump(arr, p);
                }
            }
            for t in 0..tail_frames {
                let nf = make_noise_frame(seed);
                let p = if t < 5 { 0.55 } else { 0.02 };
                pump(&nf, p);
            }
            (emitted, max_score, max_prob, last_reason)
        };

        // Owner evaluation: async worker + realistic Silero VAD lag + DF3 Balanced18dB + -46 dBFS noise.
        let mut owner_tx = TxPipeline::new(TxConfig {
            speaker_profile: Some(profile),
            ..base_cfg.clone()
        })
        .unwrap();
        assert!(
            owner_tx.wait_voiceprint_worker_idle(WORKER_TIMEOUT),
            "owner voiceprint warmup timed out"
        );
        let owner_diag = AtomicAudioDiagnostics::new();
        // Warm up DF3, Silero VAD, and adaptive noise floor.
        owner_tx.set_vad_prob_override(Some(0.02));
        for _ in 0..40 {
            let nf = make_noise_frame(&mut noise_seed);
            assert!(
                owner_tx
                    .process_capture_10ms(&nf, false, false, Some(&owner_diag))
                    .is_none()
            );
        }

        let cases: [(&str, Vec<&[f32]>, usize); 5] = [
            ("0.35s", vec![&owner_noisy[..35 * FRAME_SAMPLES_10MS]], 0),
            ("0.70s", vec![&owner_noisy[..70 * FRAME_SAMPLES_10MS]], 0),
            ("1.10s", vec![&owner_noisy[..110 * FRAME_SAMPLES_10MS]], 0),
            ("1.40s", vec![&owner_noisy[..140 * FRAME_SAMPLES_10MS]], 0),
            (
                "0.40s+260ms+0.45s",
                vec![
                    &owner_noisy[..40 * FRAME_SAMPLES_10MS],
                    &owner_noisy[50 * FRAME_SAMPLES_10MS..95 * FRAME_SAMPLES_10MS],
                ],
                26,
            ),
        ];
        for (label, segs, gap) in cases {
            let (emitted, max_score, max_prob, last_reason) =
                run_phrase(&mut owner_tx, &owner_diag, &segs, gap, 80, &mut noise_seed);
            println!(
                "owner [{label}]: emitted={emitted}, max_score={max_score:.3}, max_vad={max_prob:.3}, last_reason={last_reason}, tx_open={}",
                owner_tx.is_transmitting()
            );
            assert!(
                emitted > 0,
                "owner short phrase [{label}] was swallowed (max_score={max_score:.3}, max_vad={max_prob:.3}, last_reason={last_reason})"
            );
            assert!(
                !owner_tx.is_transmitting(),
                "owner short phrase [{label}] should close cleanly after trailing noise"
            );
        }

        // Impostor evaluation under identical async + lagged VAD + DF3 + -46 dBFS noise pipeline.
        let mut mismatched_profile = profile;
        for v in &mut mismatched_profile.embedding {
            *v = -*v;
        }
        let impostor_pcm = synth_distinct_speaker_48k(2.0, 0.10);
        let impostor_noisy = mix_with_noise(&impostor_pcm, &mut noise_seed);
        let mut imp_tx = TxPipeline::new(TxConfig {
            speaker_profile: Some(mismatched_profile),
            ..base_cfg.clone()
        })
        .unwrap();
        assert!(
            imp_tx.wait_voiceprint_worker_idle(WORKER_TIMEOUT),
            "impostor voiceprint warmup timed out"
        );
        let imp_diag = AtomicAudioDiagnostics::new();
        imp_tx.set_vad_prob_override(Some(0.02));
        for _ in 0..40 {
            let nf = make_noise_frame(&mut noise_seed);
            assert!(
                imp_tx
                    .process_capture_10ms(&nf, false, false, Some(&imp_diag))
                    .is_none()
            );
        }
        for (label, frames) in [("0.40s", 40usize), ("1.00s", 100), ("1.40s", 140)] {
            let seg = [&impostor_noisy[..frames * FRAME_SAMPLES_10MS]];
            let (emitted, max_score, max_prob, last_reason) =
                run_phrase(&mut imp_tx, &imp_diag, &seg, 0, 70, &mut noise_seed);
            println!(
                "impostor [{label}]: emitted={emitted}, max_score={max_score:.3}, max_vad={max_prob:.3}, last_reason={last_reason}"
            );
            assert_eq!(
                emitted, 0,
                "impostor [{label}] leaked {emitted} packets (max_score={max_score:.3}, max_vad={max_prob:.3})"
            );
        }

        // Real Silero VAD v6.2 (NO override!) + DF3 Balanced18dB + async worker smoke check.
        let mut real_vad_tx = TxPipeline::new(TxConfig {
            speaker_profile: Some(profile),
            ..base_cfg.clone()
        })
        .unwrap();
        assert!(
            real_vad_tx.wait_voiceprint_worker_idle(WORKER_TIMEOUT),
            "real VAD voiceprint warmup timed out"
        );
        let real_diag = AtomicAudioDiagnostics::new();
        let mut real_max_vad = 0.0f32;
        let mut real_max_score = -1.0f32;
        let mut real_emitted = 0usize;
        let mut real_in_flight = 0usize;
        let mut step_real = |tx: &mut TxPipeline, frame: &[f32; FRAME_SAMPLES_10MS]| {
            if tx
                .process_capture_10ms(frame, false, false, Some(&real_diag))
                .is_some()
            {
                real_emitted += 1;
                while tx.take_pending_packet().is_some() {
                    real_emitted += 1;
                }
            }
            let snap = real_diag.snapshot();
            real_max_vad = real_max_vad.max(snap.vad_probability);
            real_max_score = real_max_score.max(snap.voiceprint_score);
            if tx.voiceprint_has_in_flight_verify() {
                real_in_flight += 1;
                if real_in_flight >= 3 {
                    assert!(
                        tx.wait_voiceprint_worker_idle(WORKER_TIMEOUT),
                        "real VAD voiceprint verify timed out"
                    );
                    real_in_flight = 0;
                }
            } else {
                real_in_flight = 0;
            }
        };
        for arr in owner_pcm[..150 * FRAME_SAMPLES_10MS].as_chunks::<FRAME_SAMPLES_10MS>().0 {
            step_real(&mut real_vad_tx, arr);
        }
        let silence = [0.0f32; FRAME_SAMPLES_10MS];
        for _ in 0..60 {
            step_real(&mut real_vad_tx, &silence);
        }
        println!(
            "real_vad_smoke: emitted={real_emitted}, max_vad={real_max_vad:.3}, max_score={real_max_score:.3}"
        );
        assert!(
            real_max_vad > 0.65,
            "expected real Silero VAD v6.2 to trigger > 0.65 on 1.5s speech, got {real_max_vad:.3}"
        );
        assert!(
            real_max_score >= 0.0,
            "expected async CAM++ verification to produce a score on real VAD speech"
        );
    }

    #[test]
    fn tse_upsampler_primed_16k_to_48k_always_yields_480_samples() {
        let mut up = StreamingResampler::new(VAD_SAMPLE_RATE, INTERNAL_SAMPLE_RATE, 1, 1024);
        TxPipeline::prime_tse_upsampler(&mut up);
        let mut out = [0.0f32; FRAME_SAMPLES_10MS];
        for frame_idx in 0..500usize {
            let input: [f32; TSE_FRAME_10MS] = std::array::from_fn(|i| {
                let t = (frame_idx * TSE_FRAME_10MS + i) as f32 / VAD_SAMPLE_RATE as f32;
                (TAU * 440.0 * t).sin() * 0.25
            });
            up.push_interleaved(&input);
            assert!(
                up.pop_exact(&mut out),
                "expected exact 480 samples at frame {frame_idx}, available={}",
                up.available_samples()
            );
            assert!(out.iter().all(|v| v.is_finite()));
        }
    }

    #[test]
    fn enrollment_produces_both_campp_profile_and_3s_ref_pcm() {
        let mut tx = TxPipeline::new(TxConfig {
            enable_hpf: false,
            enable_aec3: false,
            denoise_strength: DeepFilterStrength::Off,
            enable_agc2: false,
            transmit_mode: TransmitMode::Vad,
            ..Default::default()
        })
        .unwrap();
        tx.set_voiceprint_sync_mode(true);
        tx.set_vad_prob_override(Some(0.95));
        tx.start_voiceprint_enroll();
        let mut done_prof = None;
        let mut done_ref = None;
        for f in 0..600usize {
            let frame: [f32; FRAME_SAMPLES_10MS] = std::array::from_fn(|i| {
                let t = (f * FRAME_SAMPLES_10MS + i) as f32 / INTERNAL_SAMPLE_RATE as f32;
                (TAU * 160.0 * t).sin() * 0.2 + (TAU * 320.0 * t).sin() * 0.1
            });
            let _ = tx.process_capture_10ms(&frame, false, false, None);
            if let Some(p) = tx.take_completed_voiceprint() {
                done_prof = Some(p);
                done_ref = tx.take_completed_voiceprint_ref_pcm();
                break;
            }
        }
        assert!(done_prof.is_some(), "expected CAM++ profile to complete");
        let ref_pcm = done_ref.expect("expected 3.0s ref PCM alongside profile");
        assert_eq!(ref_pcm.len(), crate::tse::TSE_ENROLL_SAMPLES);
        assert!(ref_pcm.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn causal_tse_without_assets_gracefully_falls_back_to_df3_and_reports_status() {
        let diag = AtomicAudioDiagnostics::new();
        let mut tx = TxPipeline::new(TxConfig {
            enable_hpf: false,
            enable_aec3: false,
            denoise_strength: DeepFilterStrength::Off,
            enable_agc2: false,
            transmit_mode: TransmitMode::PushToTalk,
            voiceprint_mode: VoiceprintMode::CausalTse,
            tse_has_ref: false,
            tse_config: None,
            ..Default::default()
        })
        .unwrap();
        let frame: [f32; FRAME_SAMPLES_10MS] = std::array::from_fn(|i| (TAU * 300.0 * i as f32 / 48_000.0).sin() * 0.2);
        let mut pkts = 0usize;
        for _ in 0..6 {
            if tx.process_capture_10ms(&frame, true, false, Some(&diag)).is_some() {
                pkts += 1;
            }
        }
        assert!(pkts >= 1, "audio should still transmit via fallback");
        assert_eq!(diag.snapshot().tse_status, TseBackendStatus::MissingReference as u8);

        tx.update_config(TxConfig {
            enable_hpf: false,
            enable_aec3: false,
            denoise_strength: DeepFilterStrength::Off,
            enable_agc2: false,
            transmit_mode: TransmitMode::PushToTalk,
            voiceprint_mode: VoiceprintMode::CausalTse,
            tse_has_ref: true,
            tse_config: None,
            ..Default::default()
        });
        let _ = tx.process_capture_10ms(&frame, true, false, Some(&diag));
        assert_eq!(diag.snapshot().tse_status, TseBackendStatus::MissingAssets as u8);
    }

    fn upsample_16k_to_48k(src: &[f32]) -> Vec<f32> {
        let mut up = StreamingResampler::new(16_000, 48_000, 1, 1024);
        TxPipeline::prime_tse_upsampler(&mut up);
        let mut out = Vec::with_capacity(src.len() * 3);
        let mut tmp = [0.0f32; FRAME_SAMPLES_10MS];
        for chunk in src.chunks(160) {
            let mut pad = [0.0f32; 160];
            pad[..chunk.len()].copy_from_slice(chunk);
            up.push_interleaved(&pad);
            if up.pop_exact(&mut tmp) {
                out.extend_from_slice(&tmp);
            }
        }
        out
    }

    #[test]
    fn hybrid_causal_tse_plus_campp_guard_separates_overlap_and_blocks_lone_bystander() {
        let ort_lib = std::path::PathBuf::from(
            "/tmp/tse_spike/venv/lib/python3.12/site-packages/onnxruntime/capi/libonnxruntime.so.1.32.0",
        );
        let model_dir = std::path::PathBuf::from("/tmp/tse_spike/models/voxlock");
        let fj_en_p = std::path::Path::new("/tmp/tse_spike/audio/clean/fangjun-sr-2.wav");
        let fj_te_p = std::path::Path::new("/tmp/tse_spike/audio/clean/fangjun-test-sr-1.wav");
        let lj_te_p = std::path::Path::new("/tmp/tse_spike/audio/clean/leijun-test-sr-1.wav");
        if !(ort_lib.is_file()
            && model_dir.join("chunk_int8.onnx").is_file()
            && fj_en_p.is_file()
            && fj_te_p.is_file()
            && lj_te_p.is_file())
        {
            return;
        }
        let read_wav = |p: &std::path::Path| -> Vec<f32> {
            let b = std::fs::read(p).unwrap();
            let mut pos = 12usize;
            while pos + 8 <= b.len() {
                let sz = u32::from_le_bytes(b[pos + 4..pos + 8].try_into().unwrap()) as usize;
                if &b[pos..pos + 4] == b"data" {
                    let body = &b[pos + 8..(pos + 8 + sz).min(b.len())];
                    return body
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|c| i16::from_le_bytes(*c) as f32 / 32768.0)
                        .collect();
                }
                pos += 8 + sz + (sz & 1);
            }
            panic!("no data chunk in {}", p.display());
        };

        let fj_en_16k = read_wav(fj_en_p);
        let fj_te_16k = read_wav(fj_te_p);
        let lj_te_16k = read_wav(lj_te_p);
        let fj_en_48k = upsample_16k_to_48k(&fj_en_16k);

        // Enroll fangjun via TxPipeline (produces both CAM++ profile & 3.0s ref PCM)
        let mut enroll_tx = TxPipeline::new(TxConfig {
            enable_hpf: false,
            enable_aec3: false,
            denoise_strength: DeepFilterStrength::Off,
            enable_agc2: false,
            transmit_mode: TransmitMode::Vad,
            ..Default::default()
        })
        .unwrap();
        enroll_tx.set_voiceprint_sync_mode(true);
        enroll_tx.set_vad_prob_override(Some(0.95));
        enroll_tx.start_voiceprint_enroll();
        let mut profile = None;
        let mut ref_pcm = None;
        for rep in 0..4 {
            for frame in fj_en_48k.as_chunks::<FRAME_SAMPLES_10MS>().0 {
                let arr: [f32; FRAME_SAMPLES_10MS] = *frame;
                let _ = enroll_tx.process_capture_10ms(&arr, false, false, None);
                if let Some(p) = enroll_tx.take_completed_voiceprint() {
                    profile = Some(p);
                    ref_pcm = enroll_tx.take_completed_voiceprint_ref_pcm();
                    break;
                }
            }
            if profile.is_some() || rep == 3 {
                break;
            }
        }
        let profile = profile.expect("fangjun CAM++ enrollment failed");
        let ref_pcm = std::sync::Arc::new(ref_pcm.expect("fangjun ref PCM missing"));
        let tse_cfg = TsePipelineConfig {
            runtime_lib_path: ort_lib,
            model_dir,
            device: crate::tse::TseDevicePreference::CpuInt8,
            chunk_frames: 5,
            ref_pcm_16k: ref_pcm,
        };

        // Case A: Lone close-mic Mandarin bystander (leijun, 4 s) -> Hybrid CAM++ guard blocks 100%
        let n_byst = lj_te_16k.len().min(16_000 * 4);
        let lj_48k = upsample_16k_to_48k(&lj_te_16k[..n_byst]);
        let mut tx_a = TxPipeline::new(TxConfig {
            enable_hpf: false,
            enable_aec3: false,
            denoise_strength: DeepFilterStrength::Off,
            enable_agc2: false,
            transmit_mode: TransmitMode::Vad,
            voiceprint_mode: VoiceprintMode::CausalTse,
            voiceprint_threshold: DEFAULT_VOICEPRINT_THRESHOLD,
            speaker_profile: Some(profile),
            tse_campp_guard: true,
            tse_has_ref: true,
            tse_config: Some(tse_cfg.clone()),
            ..Default::default()
        })
        .unwrap();
        tx_a.set_voiceprint_sync_mode(true);
        tx_a.set_tse_sync_mode(true).unwrap();
        tx_a.set_vad_prob_override(Some(0.95));
        let mut bystander_pkts = 0usize;
        for frame in lj_48k.as_chunks::<FRAME_SAMPLES_10MS>().0 {
            let arr: [f32; FRAME_SAMPLES_10MS] = *frame;
            if tx_a.process_capture_10ms(&arr, false, false, None).is_some() {
                bystander_pkts += 1;
            }
        }
        for _ in 0..80 {
            if tx_a.process_capture_10ms(&[0.0; FRAME_SAMPLES_10MS], false, false, None).is_some() {
                bystander_pkts += 1;
            }
        }
        eprintln!("Hybrid TSE+CAM++ lone bystander pkts: {bystander_pkts}");
        assert_eq!(bystander_pkts, 0, "expected 0 leaked packets on lone Mandarin bystander");

        // Case B: 0 dB overlapping Mandarin speech (fangjun + leijun, 4 s) -> transmits & extracts target
        let n_ov = fj_te_16k.len().min(lj_te_16k.len()).min(16_000 * 4);
        let rms = |xs: &[f32]| (xs.iter().map(|v| v * v).sum::<f32>() / xs.len() as f32).sqrt();
        let sc = rms(&fj_te_16k[..n_ov]) / rms(&lj_te_16k[..n_ov]).max(1e-6);
        let mix_16k: Vec<f32> = fj_te_16k[..n_ov]
            .iter()
            .zip(&lj_te_16k[..n_ov])
            .map(|(&t, &i)| (t + i * sc).clamp(-0.99, 0.99))
            .collect();
        let mix_48k = upsample_16k_to_48k(&mix_16k);
        let mut tx_b = TxPipeline::new(TxConfig {
            enable_hpf: false,
            enable_aec3: false,
            denoise_strength: DeepFilterStrength::Off,
            enable_agc2: false,
            transmit_mode: TransmitMode::Vad,
            voiceprint_mode: VoiceprintMode::CausalTse,
            voiceprint_threshold: DEFAULT_VOICEPRINT_THRESHOLD,
            speaker_profile: Some(profile),
            tse_campp_guard: true,
            tse_has_ref: true,
            tse_config: Some(tse_cfg.clone()),
            ..Default::default()
        })
        .unwrap();
        tx_b.set_voiceprint_sync_mode(true);
        tx_b.set_tse_sync_mode(true).unwrap();
        tx_b.set_vad_prob_override(Some(0.95));
        let diag_b = AtomicAudioDiagnostics::new();
        let mut overlap_pkts = 0usize;
        let mut extracted_48k = Vec::with_capacity(mix_48k.len());
        for frame in mix_48k.as_chunks::<FRAME_SAMPLES_10MS>().0 {
            let arr: [f32; FRAME_SAMPLES_10MS] = *frame;
            if tx_b.process_capture_10ms(&arr, false, false, Some(&diag_b)).is_some() {
                overlap_pkts += 1;
            }
            extracted_48k.extend_from_slice(tx_b.last_processed_10ms());
        }
        eprintln!(
            "Hybrid TSE+CAM++ overlap pkts={overlap_pkts}, status={}, vp_score={:.3}",
            diag_b.snapshot().tse_status,
            diag_b.snapshot().voiceprint_score
        );
        assert!(overlap_pkts > 0, "expected overlap target speech to open VAD and transmit");
        assert_eq!(diag_b.snapshot().tse_status, TseBackendStatus::ActiveCpu as u8);
        assert!(rms(&extracted_48k) > 0.01);

        // Case C: Short 0.4 s fangjun burst with tse_campp_guard = false in PTT mode -> 0 swallowing
        let burst_48k = upsample_16k_to_48k(&fj_te_16k[..16_000 * 4 / 10]);
        let mut tx_c = TxPipeline::new(TxConfig {
            enable_hpf: false,
            enable_aec3: false,
            denoise_strength: DeepFilterStrength::Off,
            enable_agc2: false,
            transmit_mode: TransmitMode::PushToTalk,
            voiceprint_mode: VoiceprintMode::CausalTse,
            tse_campp_guard: false,
            tse_has_ref: true,
            tse_config: Some(tse_cfg),
            ..Default::default()
        })
        .unwrap();
        tx_c.set_tse_sync_mode(true).unwrap();
        let mut burst_pkts = 0usize;
        let mut burst_out = Vec::new();
        for frame in burst_48k.as_chunks::<FRAME_SAMPLES_10MS>().0 {
            let arr: [f32; FRAME_SAMPLES_10MS] = *frame;
            if tx_c.process_capture_10ms(&arr, true, false, None).is_some() {
                burst_pkts += 1;
            }
            burst_out.extend_from_slice(tx_c.last_processed_10ms());
        }
        for _ in 0..15 {
            if tx_c.process_capture_10ms(&[0.0; FRAME_SAMPLES_10MS], true, false, None).is_some() {
                burst_pkts += 1;
            }
            burst_out.extend_from_slice(tx_c.last_processed_10ms());
        }
        let burst_rms = rms(&burst_out);
        eprintln!("Pure CausalTSE PTT 0.4s burst: pkts={burst_pkts}, rms={burst_rms:.4}");
        assert!(burst_pkts >= 15 && burst_rms > 0.01, "expected short burst transmitted cleanly");
    }

    #[test]
    fn causal_tse_sleeps_at_zero_inferences_during_silence_and_fan_noise_then_wakes_on_real_speech() {
        let ort_lib = std::path::PathBuf::from(
            "/tmp/tse_spike/venv/lib/python3.12/site-packages/onnxruntime/capi/libonnxruntime.so.1.32.0",
        );
        let model_dir = std::path::PathBuf::from("/tmp/tse_spike/models/voxlock");
        let fj_en_p = std::path::Path::new("/tmp/tse_spike/audio/clean/fangjun-sr-2.wav");
        let fj_te_p = std::path::Path::new("/tmp/tse_spike/audio/clean/fangjun-test-sr-1.wav");
        if !(ort_lib.is_file()
            && model_dir.join("chunk_int8.onnx").is_file()
            && fj_en_p.is_file()
            && fj_te_p.is_file())
        {
            return;
        }
        let read_wav = |p: &std::path::Path| -> Vec<f32> {
            let b = std::fs::read(p).unwrap();
            let mut pos = 12usize;
            while pos + 8 <= b.len() {
                let sz = u32::from_le_bytes(b[pos + 4..pos + 8].try_into().unwrap()) as usize;
                if &b[pos..pos + 4] == b"data" {
                    let body = &b[pos + 8..(pos + 8 + sz).min(b.len())];
                    return body
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|c| i16::from_le_bytes(*c) as f32 / 32768.0)
                        .collect();
                }
                pos += 8 + sz + (sz & 1);
            }
            panic!("no data chunk in {}", p.display());
        };

        let ref_pcm = std::sync::Arc::new(crate::tse::prepare_enroll_clip_16k(&read_wav(fj_en_p)));
        let fj_te_16k = read_wav(fj_te_p);
        let n_sp = fj_te_16k.len().min(16_000 * 2);
        let speech_48k = upsample_16k_to_48k(&fj_te_16k[..n_sp]);
        let tse_cfg = TsePipelineConfig {
            runtime_lib_path: ort_lib,
            model_dir,
            device: crate::tse::TseDevicePreference::CpuInt8,
            chunk_frames: 5,
            ref_pcm_16k: ref_pcm,
        };

        // Real Silero VAD v6.2 (NO override!) in VAD mode.
        let mut tx = TxPipeline::new(TxConfig {
            enable_hpf: false,
            enable_aec3: false,
            denoise_strength: DeepFilterStrength::Off,
            enable_agc2: false,
            transmit_mode: TransmitMode::Vad,
            voiceprint_mode: VoiceprintMode::CausalTse,
            tse_campp_guard: false,
            tse_has_ref: true,
            tse_config: Some(tse_cfg),
            ..Default::default()
        })
        .unwrap();
        tx.set_tse_sync_mode(true).unwrap();

        // 1. Feed 2.0 s of pure silence -> must stay sleeping at 0 chunk inferences.
        let silence = [0.0f32; FRAME_SAMPLES_10MS];
        for _ in 0..200 {
            assert!(tx.process_capture_10ms(&silence, false, false, None).is_none());
        }
        assert!(tx.is_tse_sleeping(), "VoxLock must sleep during silence");
        assert_eq!(tx.tse_chunks_executed(), 0, "expected 0 inferences during silence");

        // 2. Feed 2.5 s of stationary -38 dBFS pink-ish broadband fan noise -> must stay sleeping at 0 inferences.
        let mut rng: u32 = 0x1234_5678;
        let mut lp = 0.0f32;
        for _ in 0..250 {
            let mut fan = [0.0f32; FRAME_SAMPLES_10MS];
            for s in &mut fan {
                rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let white = ((rng >> 8) as f32 / (1u32 << 23) as f32) - 1.0;
                lp = lp * 0.85 + white * 0.15;
                *s = lp * 0.055; // ~-38 dBFS RMS stationary fan noise
            }
            let _ = tx.process_capture_10ms(&fan, false, false, None);
        }
        assert!(tx.is_tse_sleeping(), "VoxLock must stay sleeping during stationary fan noise");
        assert_eq!(
            tx.tse_chunks_executed(),
            0,
            "expected 0 inferences during stationary fan noise"
        );

        // 3. Feed 2.0 s of real Mandarin speech -> must wake, run VoxLock, emit packets, RMS > 0.01.
        let mut pkts = 0usize;
        let mut out_pcm = Vec::with_capacity(speech_48k.len());
        for frame in speech_48k.as_chunks::<FRAME_SAMPLES_10MS>().0 {
            let arr: [f32; FRAME_SAMPLES_10MS] = *frame;
            if tx.process_capture_10ms(&arr, false, false, None).is_some() {
                pkts += 1;
                while tx.take_pending_packet().is_some() {
                    pkts += 1;
                }
            }
            out_pcm.extend_from_slice(tx.last_processed_10ms());
        }
        let rms = (out_pcm.iter().map(|v| v * v).sum::<f32>() / out_pcm.len() as f32).sqrt();
        assert!(!tx.is_tse_sleeping(), "VoxLock must wake on real speech");
        assert!(tx.tse_chunks_executed() > 0, "expected VoxLock chunks during speech");
        assert!(pkts >= 20, "expected >= 20 packets emitted on real speech, got {pkts}");
        assert!(rms > 0.01, "expected extracted speech RMS > 0.01, got {rms:.4}");

        // 4. Feed 2.5 s of trailing silence -> returns to sleep and stops executing chunks.
        for _ in 0..250 {
            let _ = tx.process_capture_10ms(&silence, false, false, None);
        }
        assert!(tx.is_tse_sleeping(), "VoxLock must return to sleep after trailing silence");
        let chunks_at_sleep = tx.tse_chunks_executed();
        for _ in 0..200 {
            let _ = tx.process_capture_10ms(&silence, false, false, None);
        }
        assert_eq!(
            tx.tse_chunks_executed(),
            chunks_at_sleep,
            "expected 0 additional inferences after returning to sleep"
        );
    }
}
