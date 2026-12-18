use aec3::audio_processing::audio_buffer::AudioBuffer;
use aec3::audio_processing::gain_controller2::{
    AdaptiveDigitalControllerConfig, FixedDigitalConfig, GainController2, GainController2Config,
    InputVolumeControllerRuntimeConfig,
};
use aec3::audio_processing::ns::{NoiseSuppressor, NsConfig, SuppressionLevel};
use aec3::audio_processing::stream_config::StreamConfig;
use aec3::audio_processing::agc2::input_volume_controller::Config as InputVolumeControllerConfig;
use aec3::graph::NodeControlState;
use aec3::nodes::audio::AudioFormat;
use aec3::pipelines::linear::{self, LinearPipeline};
use bytes::Bytes;

use crate::codec::VoiceEncoder;
use crate::diagnostics::AtomicAudioDiagnostics;
use crate::vad::EarshotVad;
use crate::{FRAME_SAMPLES_10MS, FRAME_SAMPLES_20MS, INTERNAL_SAMPLE_RATE};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransmitMode {
    Vad,
    PushToTalk,
    Continuous,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TxNsLevel {
    Off,
    Light12dB,
    #[default]
    Moderate18dB,
    Aggressive21dB,
}

impl TxNsLevel {
    pub fn suppression_level(self) -> Option<SuppressionLevel> {
        match self {
            Self::Off => None,
            Self::Light12dB => Some(SuppressionLevel::K12dB),
            Self::Moderate18dB => Some(SuppressionLevel::K18dB),
            Self::Aggressive21dB => Some(SuppressionLevel::K21dB),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TxConfig {
    pub enable_hpf: bool,
    pub enable_aec3: bool,
    pub enable_ns: bool,
    pub ns_level: TxNsLevel,
    pub enable_agc2: bool,
    pub aec_initial_delay_ms: i32,
    pub transmit_mode: TransmitMode,
    pub vad_threshold: f32,
    pub vad_hangover_ms: u32,
    pub bitrate_bps: i32,
    pub mic_gain_db: f32,
}

impl Default for TxConfig {
    fn default() -> Self {
        Self {
            enable_hpf: true,
            enable_aec3: false,
            enable_ns: true,
            ns_level: TxNsLevel::Moderate18dB,
            enable_agc2: true,
            aec_initial_delay_ms: 40,
            transmit_mode: TransmitMode::Vad,
            vad_threshold: 0.35,
            vad_hangover_ms: 420,
            bitrate_bps: 40_000,
            mic_gain_db: 0.0,
        }
    }
}

impl TxConfig {
    #[inline]
    pub fn effective_ns_level(&self) -> TxNsLevel {
        if !self.enable_ns {
            TxNsLevel::Off
        } else {
            self.ns_level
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

/// Lightweight direct WebRTC NS + AGC2 processor when AEC3 is disabled.
/// Eliminates EchoCanceller3 filter banks and Graph runtime overhead (~10x lighter on headsets).
struct DirectTxFrontEnd {
    ns_level: TxNsLevel,
    enable_agc2: bool,
    buf: AudioBuffer,
    cfg: StreamConfig,
    ns: Option<NoiseSuppressor>,
    agc2: Option<GainController2>,
}

impl DirectTxFrontEnd {
    fn new(ns_level: TxNsLevel, enable_agc2: bool) -> Self {
        let rate = INTERNAL_SAMPLE_RATE as usize;
        let ns = ns_level.suppression_level().map(|target_level| {
            NoiseSuppressor::new(
                NsConfig {
                    target_level,
                    analyze_linear_aec_output_when_available: false,
                },
                rate,
                1,
            )
        });
        let agc2 = enable_agc2.then(|| {
            GainController2::new(
                desktop_voip_agc2_config(),
                InputVolumeControllerConfig::default(),
                rate,
                1,
                true,
            )
        });
        Self {
            ns_level,
            enable_agc2,
            buf: AudioBuffer::from_sample_rates(rate, 1, rate, 1, rate),
            cfg: StreamConfig::new(rate, 1, false),
            ns,
            agc2,
        }
    }

    fn process_10ms(
        &mut self,
        input: &[f32; FRAME_SAMPLES_10MS],
        output: &mut [f32; FRAME_SAMPLES_10MS],
    ) -> f32 {
        let pre_rms = if self.ns.is_some() {
            frame_rms(input)
        } else {
            0.0
        };

        let in_ref: [&[f32]; 1] = [&input[..]];
        self.buf.copy_from(&in_ref, &self.cfg);

        let mut ns_reduction_db = 0.0f32;
        if let Some(ns) = self.ns.as_mut() {
            self.buf.split_into_frequency_bands();
            ns.analyze(&self.buf);
            ns.process(&mut self.buf);
            self.buf.merge_frequency_bands();

            if pre_rms > 1e-5 {
                let s16_sum_sq: f32 = self.buf.channel(0).iter().map(|&s| s * s).sum();
                let post_ns_rms =
                    (s16_sum_sq / FRAME_SAMPLES_10MS as f32).sqrt() / 32_768.0;
                if post_ns_rms > 1e-9 && post_ns_rms < pre_rms {
                    ns_reduction_db = (20.0 * (pre_rms / post_ns_rms).log10()).clamp(0.0, 40.0);
                }
            }
        }

        if let Some(agc) = self.agc2.as_mut() {
            agc.process(false, &mut self.buf);
        }

        {
            let mut out_ref: [&mut [f32]; 1] = [&mut output[..]];
            self.buf.copy_to_stream(&self.cfg, &mut out_ref);
        }
        for s in output.iter_mut() {
            if !s.is_finite() {
                *s = 0.0;
            }
        }
        ns_reduction_db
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

#[inline]
fn needs_direct_frontend(cfg: &TxConfig) -> bool {
    !cfg.enable_aec3 && (cfg.effective_ns_level() != TxNsLevel::Off || cfg.enable_agc2)
}

fn build_linear_pipeline(cfg: &TxConfig) -> Result<LinearPipeline, String> {
    let fmt = AudioFormat::ten_ms(INTERNAL_SAMPLE_RATE, 1);
    let ns_lvl = cfg.effective_ns_level();
    let ns_supp = ns_lvl.suppression_level();
    let ns_cfg = NsConfig {
        target_level: ns_supp.unwrap_or(SuppressionLevel::K18dB),
        analyze_linear_aec_output_when_available: true,
    };
    let mut chain = linear::builder(fmt, fmt)
        .initial_delay_ms(cfg.aec_initial_delay_ms)
        .enable_high_pass_filter(false) // SimpleHpf80Hz already ran before mic pre-gain
        .enable_noise_suppression(ns_supp.is_some())
        .noise_suppression_config(ns_cfg)
        .enable_gain_controller2(cfg.enable_agc2)
        .gain_controller2_config(desktop_voip_agc2_config())
        .enable_post_filter(false)
        .export_metrics(true)
        .build()
        .map_err(|e| format!("failed to build AEC3 linear pipeline: {e}"))?;
    let _ = chain.set_node_state(chain.handles().aec3.node_id(), NodeControlState::Active);
    Ok(chain)
}

/// Complete TX DSP chain:
/// Capture 48 kHz mono -> HPF (80 Hz) -> Mic Pre-Gain (soft knee) ->
/// (AEC3 LinearPipeline OR Direct WebRTC NS/AGC2) -> Earshot VAD (30 ms pre-roll) -> 5ms ramp -> Opus (20 ms).
pub struct TxPipeline {
    config: TxConfig,
    aec_chain: Option<LinearPipeline>,
    direct_fe: Option<Box<DirectTxFrontEnd>>,
    simple_hpf: SimpleHpf80Hz,
    vad: EarshotVad,
    encoder: VoiceEncoder,
    hpf_10ms: [f32; FRAME_SAMPLES_10MS],
    gained_10ms: [f32; FRAME_SAMPLES_10MS],
    processed_10ms: [f32; FRAME_SAMPLES_10MS],
    frame_20ms_buf: [f32; FRAME_SAMPLES_20MS],
    accum_samples: usize,
    encode_buf: [u8; 1500],
    pending_packet: Option<TxEncodedPacket>,
    was_transmitting: bool,
    active_target: u8,
    pending_terminator: bool,
    last_tx_sample: f32,
    smoothed_ns_reduction_db: f32,
    frame_counter: u64,
}

impl TxPipeline {
    const RAMP_SAMPLES_5MS: usize = 240;

    pub fn new(config: TxConfig) -> Result<Self, String> {
        let aec_chain = if config.enable_aec3 {
            Some(build_linear_pipeline(&config)?)
        } else {
            None
        };
        let direct_fe = if needs_direct_frontend(&config) {
            Some(Box::new(DirectTxFrontEnd::new(
                config.effective_ns_level(),
                config.enable_agc2,
            )))
        } else {
            None
        };

        let vad = EarshotVad::new(config.vad_threshold, config.vad_hangover_ms);
        let encoder = VoiceEncoder::new(config.bitrate_bps).map_err(|e| e.to_string())?;

        Ok(Self {
            config,
            aec_chain,
            direct_fe,
            simple_hpf: SimpleHpf80Hz::new(),
            vad,
            encoder,
            hpf_10ms: [0.0; FRAME_SAMPLES_10MS],
            gained_10ms: [0.0; FRAME_SAMPLES_10MS],
            processed_10ms: [0.0; FRAME_SAMPLES_10MS],
            frame_20ms_buf: [0.0; FRAME_SAMPLES_20MS],
            accum_samples: 0,
            encode_buf: [0u8; 1500],
            pending_packet: None,
            was_transmitting: false,
            active_target: 0,
            pending_terminator: false,
            last_tx_sample: 0.0,
            smoothed_ns_reduction_db: 0.0,
            frame_counter: 0,
        })
    }

    pub fn has_linear_pipeline(&self) -> bool {
        self.aec_chain.is_some()
    }

    pub fn has_direct_frontend(&self) -> bool {
        self.direct_fe.is_some()
    }

    pub fn last_processed_10ms(&self) -> &[f32; FRAME_SAMPLES_10MS] {
        &self.processed_10ms
    }

    pub fn is_transmitting(&self) -> bool {
        self.was_transmitting
    }

    /// Retrieves any secondary 20 ms packet queued during a 30 ms VAD pre-roll burst.
    pub fn take_pending_packet(&mut self) -> Option<TxEncodedPacket> {
        self.pending_packet.take()
    }

    pub fn update_config(&mut self, config: TxConfig) {
        let old_ns = self.config.effective_ns_level();
        let new_ns = config.effective_ns_level();
        let aec_changed = self.config.enable_aec3 != config.enable_aec3;
        let ns_changed = old_ns != new_ns;
        let agc_changed = self.config.enable_agc2 != config.enable_agc2;
        let delay_changed = self.config.aec_initial_delay_ms != config.aec_initial_delay_ms;
        self.config = config;

        if config.enable_aec3 {
            self.direct_fe = None;
            if self.aec_chain.is_none() || aec_changed || ns_changed || agc_changed {
                if let Ok(chain) = build_linear_pipeline(&config) {
                    self.aec_chain = Some(chain);
                }
            } else if delay_changed && let Some(chain) = self.aec_chain.as_mut() {
                let _ = chain.set_delay_ms(config.aec_initial_delay_ms);
            }
        } else {
            self.aec_chain = None;
            if needs_direct_frontend(&config) {
                let need_new = self
                    .direct_fe
                    .as_ref()
                    .is_none_or(|fe| fe.ns_level != new_ns || fe.enable_agc2 != config.enable_agc2);
                if need_new {
                    self.direct_fe = Some(Box::new(DirectTxFrontEnd::new(new_ns, config.enable_agc2)));
                }
            } else {
                self.direct_fe = None;
            }
        }

        if new_ns == TxNsLevel::Off {
            self.smoothed_ns_reduction_db = 0.0;
        }
        self.vad.set_params(config.vad_threshold, config.vad_hangover_ms);
        self.encoder.set_bitrate(config.bitrate_bps);
    }

    pub fn set_bitrate(&mut self, bitrate_bps: i32) {
        self.config.bitrate_bps = bitrate_bps;
        self.encoder.set_bitrate(bitrate_bps);
    }

    pub fn set_packet_loss_hint(&mut self, loss_perc: i32) {
        self.encoder.set_packet_loss_perc(loss_perc);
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
        self.frame_counter = self.frame_counter.wrapping_add(1);

        let ptt_idle = self.config.transmit_mode == TransmitMode::PushToTalk && !ptt_active;
        if self_muted || ptt_idle {
            self.pending_packet = None;
            self.smoothed_ns_reduction_db = 0.0;
            self.processed_10ms.fill(0.0);
            self.vad.reset();
            if let Some(diag) = diagnostics {
                diag.set_tx_state(0.0, false, ptt_active, false);
                diag.clear_tx_processed();
            }
            if self.was_transmitting {
                self.was_transmitting = false;
                self.simple_hpf.reset();
                let term = self.flush_fade_out_terminator();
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
            let gain = 10.0f32.powf(self.config.mic_gain_db.clamp(-12.0, 18.0) / 20.0);
            for (dst, &src) in self.gained_10ms.iter_mut().zip(self.hpf_10ms.iter()) {
                *dst = soft_knee_saturate(src * gain);
            }
        } else {
            self.gained_10ms.copy_from_slice(&self.hpf_10ms);
        }

        // Stage 3: AEC3 LinearPipeline (speakers) OR Direct WebRTC NS/AGC2 (headset) OR passthrough
        let mut inst_ns_reduction_db = 0.0f32;
        if let Some(chain) = self.aec_chain.as_mut() {
            let pre_rms = if self.config.effective_ns_level() != TxNsLevel::Off
                && !self.config.enable_agc2
            {
                frame_rms(&self.gained_10ms)
            } else {
                0.0
            };
            let produced = chain
                .process_capture_frame(&self.gained_10ms, &mut self.processed_10ms)
                .unwrap_or(false);
            if !produced {
                self.processed_10ms.copy_from_slice(&self.gained_10ms);
            } else if pre_rms > 1e-5 {
                let post_rms = frame_rms(&self.processed_10ms);
                if post_rms > 1e-9 && post_rms < pre_rms {
                    inst_ns_reduction_db = (20.0 * (pre_rms / post_rms).log10()).clamp(0.0, 40.0);
                }
            }
            if self.frame_counter.is_multiple_of(50)
                && let Ok(Some(metrics_pkt)) = chain.try_pull_metrics()
                && let Some(diag) = diagnostics
            {
                let m = metrics_pkt.payload();
                diag.set_aec_metrics(m.echo_return_loss_enhancement as f32, m.delay_ms);
            }
        } else if let Some(fe) = self.direct_fe.as_mut() {
            inst_ns_reduction_db = fe.process_10ms(&self.gained_10ms, &mut self.processed_10ms);
        } else {
            self.processed_10ms.copy_from_slice(&self.gained_10ms);
        }

        if self.config.effective_ns_level() != TxNsLevel::Off {
            self.smoothed_ns_reduction_db =
                self.smoothed_ns_reduction_db * 0.90 + inst_ns_reduction_db * 0.10;
        } else {
            self.smoothed_ns_reduction_db = 0.0;
        }

        if let Some(diag) = diagnostics {
            diag.observe_tx_processed(&self.processed_10ms, self.smoothed_ns_reduction_db);
        }

        // Stage 4: Zero-calibration Earshot VAD / PTT / Continuous gate
        let (should_tx, vad_prob, vad_open, vad_just_opened) = match self.config.transmit_mode {
            TransmitMode::Vad => {
                if target > 0 {
                    (true, 1.0, true, false)
                } else {
                    let d = self.vad.process_10ms(&self.processed_10ms);
                    (d.gate_open, d.probability, d.gate_open, d.just_opened)
                }
            }
            TransmitMode::PushToTalk => {
                (ptt_active, if ptt_active { 1.0 } else { 0.0 }, ptt_active, false)
            }
            TransmitMode::Continuous => (true, 1.0, true, false),
        };

        if let Some(diag) = diagnostics {
            diag.set_tx_state(vad_prob, vad_open, ptt_active, should_tx);
        }

        // Transition: Target changed mid-stream (e.g. whisper released while VAD/PTT stays live)
        if self.was_transmitting && target != self.active_target {
            self.was_transmitting = false;
            self.pending_packet = None;
            let term = self.flush_fade_out_terminator();
            self.active_target = target;
            if should_tx {
                self.was_transmitting = true;
                self.frame_20ms_buf[..FRAME_SAMPLES_10MS].copy_from_slice(&self.processed_10ms);
                Self::apply_onset_ramp(&mut self.frame_20ms_buf[..Self::RAMP_SAMPLES_5MS]);
                self.accum_samples = FRAME_SAMPLES_10MS;
            }
            return term;
        }

        // Transition: Active -> Idle => send clickless fade-out silent terminator frame on active_target
        if self.was_transmitting && !should_tx {
            self.was_transmitting = false;
            self.pending_packet = None;
            let term = self.flush_fade_out_terminator();
            self.active_target = target;
            return term;
        }

        if !should_tx {
            self.active_target = target;
            self.accum_samples = 0;
            self.last_tx_sample = 0.0;
            return None;
        }

        let just_started = !self.was_transmitting;
        if just_started {
            self.was_transmitting = true;
            self.active_target = target;
            // On VAD onset, preserve up to 30 ms pre-roll cleanly on 20 ms packet boundaries
            if self.config.transmit_mode == TransmitMode::Vad && vad_just_opened {
                let (pre, count) = self.vad.take_preroll();
                if count >= 3 && self.accum_samples == 0 {
                    self.frame_20ms_buf[..FRAME_SAMPLES_10MS].copy_from_slice(&pre[0]);
                    self.frame_20ms_buf[FRAME_SAMPLES_10MS..FRAME_SAMPLES_20MS]
                        .copy_from_slice(&pre[1]);
                    Self::apply_onset_ramp(&mut self.frame_20ms_buf[..Self::RAMP_SAMPLES_5MS]);
                    let first_pkt = self.encode_chunk(2, false);

                    self.frame_20ms_buf[..FRAME_SAMPLES_10MS].copy_from_slice(&pre[2]);
                    self.frame_20ms_buf[FRAME_SAMPLES_10MS..FRAME_SAMPLES_20MS]
                        .copy_from_slice(&self.processed_10ms);
                    self.last_tx_sample = self.frame_20ms_buf[FRAME_SAMPLES_20MS - 1];
                    self.accum_samples = 0;
                    self.pending_packet = self.encode_chunk(2, false);
                    return first_pkt;
                } else if count == 2 && self.accum_samples == 0 {
                    self.frame_20ms_buf[..FRAME_SAMPLES_10MS].copy_from_slice(&pre[0]);
                    self.frame_20ms_buf[FRAME_SAMPLES_10MS..FRAME_SAMPLES_20MS]
                        .copy_from_slice(&pre[1]);
                    Self::apply_onset_ramp(&mut self.frame_20ms_buf[..Self::RAMP_SAMPLES_5MS]);
                    let onset_pkt = self.encode_chunk(2, false);
                    self.frame_20ms_buf[..FRAME_SAMPLES_10MS]
                        .copy_from_slice(&self.processed_10ms);
                    self.accum_samples = FRAME_SAMPLES_10MS;
                    self.last_tx_sample = pre[1][FRAME_SAMPLES_10MS - 1];
                    return onset_pkt;
                } else if count == 1 && self.accum_samples == 0 {
                    self.frame_20ms_buf[..FRAME_SAMPLES_10MS].copy_from_slice(&pre[0]);
                    self.accum_samples = FRAME_SAMPLES_10MS;
                }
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
            let is_last = self.pending_terminator;
            self.pending_terminator = false;
            return self.encode_chunk(2, is_last);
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

    #[test]
    fn tx_pipeline_ptt_emits_20ms_packets_and_terminator_on_release() {
        let cfg = TxConfig {
            transmit_mode: TransmitMode::PushToTalk,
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
            ..TxConfig::default()
        };
        let mut tx = TxPipeline::new(cfg).unwrap();
        let diag = AtomicAudioDiagnostics::new();
        let tone = [0.2f32; FRAME_SAMPLES_10MS];

        assert!(tx.process_capture_10ms(&tone, false, false, Some(&diag)).is_none());
        assert!(tx.process_capture_10ms(&tone, false, false, Some(&diag)).is_some());

        // Muting mid-stream emits terminator and stops all further processing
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
        use std::f32::consts::TAU;

        let make_cfg = |mic_gain_db: f32| TxConfig {
            transmit_mode: TransmitMode::Continuous,
            enable_hpf: false,
            enable_aec3: false,
            enable_ns: false,
            ns_level: TxNsLevel::Off,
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
    fn tx_pipeline_lazy_linear_pipeline_and_direct_frontend_switching() {
        use std::f32::consts::TAU;

        let hpf_only_cfg = TxConfig {
            transmit_mode: TransmitMode::Continuous,
            enable_hpf: true,
            enable_aec3: false,
            enable_ns: false,
            ns_level: TxNsLevel::Off,
            enable_agc2: false,
            ..TxConfig::default()
        };
        let mut tx = TxPipeline::new(hpf_only_cfg).unwrap();
        assert!(!tx.has_linear_pipeline());
        assert!(!tx.has_direct_frontend());

        // DC + 20 Hz rumble should be attenuated by SimpleHpf80Hz, while Continuous emits packets
        let mut low_rumble = [0.0f32; FRAME_SAMPLES_10MS];
        for (i, s) in low_rumble.iter_mut().enumerate() {
            *s = 0.25 + (TAU * 20.0 * i as f32 / 48_000.0).sin() * 0.1;
        }
        assert!(tx.process_capture_10ms(&low_rumble, false, false, None).is_none());
        let pkt = tx.process_capture_10ms(&low_rumble, false, false, None).unwrap();
        assert_eq!(pkt.frames_10ms, 2);

        // Enabling NS without AEC3 allocates lightweight DirectTxFrontEnd (no LinearPipeline!)
        tx.update_config(TxConfig {
            enable_ns: true,
            ns_level: TxNsLevel::Moderate18dB,
            ..hpf_only_cfg
        });
        assert!(!tx.has_linear_pipeline());
        assert!(tx.has_direct_frontend());

        // Enabling AEC3 creates LinearPipeline and drops DirectTxFrontEnd
        tx.update_config(TxConfig {
            enable_aec3: true,
            enable_ns: true,
            ns_level: TxNsLevel::Moderate18dB,
            ..hpf_only_cfg
        });
        assert!(tx.has_linear_pipeline());
        assert!(!tx.has_direct_frontend());

        tx.update_config(hpf_only_cfg);
        assert!(!tx.has_linear_pipeline());
        assert!(!tx.has_direct_frontend());
    }

    #[test]
    fn tx_pipeline_direct_ns_attenuates_stationary_noise_stronger_at_higher_levels() {
        use crate::codec::VoiceDecoder;

        let run_noise = |ns_level: TxNsLevel| -> f32 {
            let cfg = TxConfig {
                transmit_mode: TransmitMode::Continuous,
                enable_hpf: true,
                enable_aec3: false,
                enable_ns: ns_level != TxNsLevel::Off,
                ns_level,
                enable_agc2: false,
                ..TxConfig::default()
            };
            let mut tx = TxPipeline::new(cfg).unwrap();
            assert!(!tx.has_linear_pipeline());
            let mut dec = VoiceDecoder::new().unwrap();
            let mut decoded = [0.0f32; FRAME_SAMPLES_20MS];
            let mut state = 0x1234_5678u32;
            let mut tail_sq = 0.0f32;
            let mut tail_cnt = 0usize;

            for step in 0..160usize {
                let mut frame = [0.0f32; FRAME_SAMPLES_10MS];
                for s in frame.iter_mut() {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let u = ((state >> 8) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0;
                    *s = u * 0.05;
                }
                if let Some(pkt) = tx.process_capture_10ms(&frame, false, false, None) {
                    let n = dec.decode(&pkt.payload, FRAME_SAMPLES_20MS, &mut decoded).unwrap();
                    if step >= 110 {
                        for &v in &decoded[..n] {
                            tail_sq += v * v;
                            tail_cnt += 1;
                        }
                    }
                }
            }
            (tail_sq / tail_cnt.max(1) as f32).sqrt()
        };

        let rms_off = run_noise(TxNsLevel::Off);
        let rms_12 = run_noise(TxNsLevel::Light12dB);
        let rms_21 = run_noise(TxNsLevel::Aggressive21dB);

        assert!(
            rms_12 < rms_off * 0.65,
            "expected Light 12dB NS to attenuate noise: off={rms_off}, 12dB={rms_12}"
        );
        assert!(
            rms_21 < rms_12 * 0.75,
            "expected Aggressive 21dB NS to suppress stronger than 12dB: 12dB={rms_12}, 21dB={rms_21}"
        );
    }

    #[test]
    fn tx_pipeline_agc2_does_not_blast_initial_gain_on_normal_speech() {
        use crate::codec::VoiceDecoder;
        use std::f32::consts::TAU;

        let cfg = TxConfig {
            transmit_mode: TransmitMode::Continuous,
            enable_hpf: true,
            enable_aec3: false,
            enable_ns: false,
            ns_level: TxNsLevel::Off,
            enable_agc2: true,
            ..TxConfig::default()
        };
        let mut tx = TxPipeline::new(cfg).unwrap();
        let mut dec = VoiceDecoder::new().unwrap();

        // Normal -18 dBFS peak (~0.125) sine speech
        let mut frame = [0.0f32; FRAME_SAMPLES_10MS];
        for (i, s) in frame.iter_mut().enumerate() {
            *s = (TAU * 420.0 * i as f32 / 48_000.0).sin() * 0.125;
        }
        assert!(tx.process_capture_10ms(&frame, false, false, None).is_none());
        let pkt = tx.process_capture_10ms(&frame, false, false, None).unwrap();
        let mut out = [0.0f32; FRAME_SAMPLES_20MS];
        dec.decode(&pkt.payload, FRAME_SAMPLES_20MS, &mut out).unwrap();

        let peak = out.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        assert!(
            peak < 0.35,
            "initial_gain_db=0 should not blast first syllable near clipping (peak={peak})"
        );
    }

    #[test]
    fn tx_pipeline_hpf_removes_dc_before_mic_gain_prevents_clipping() {
        use crate::codec::VoiceDecoder;
        use std::f32::consts::TAU;

        let cfg = TxConfig {
            transmit_mode: TransmitMode::Continuous,
            enable_hpf: true,
            enable_aec3: false,
            enable_ns: false,
            ns_level: TxNsLevel::Off,
            enable_agc2: false,
            mic_gain_db: 12.0,
            ..TxConfig::default()
        };
        let mut tx = TxPipeline::new(cfg).unwrap();
        let mut dec = VoiceDecoder::new().unwrap();
        let mut out = [0.0f32; FRAME_SAMPLES_20MS];
        let mut max_steady_peak = 0.0f32;

        // Heavy +0.40 DC offset would clip at +12 dB (4x => 1.6) if mic gain ran before HPF!
        let mut phase_idx = 0usize;
        for step in 0..30usize {
            let mut frame = [0.0f32; FRAME_SAMPLES_10MS];
            for s in frame.iter_mut() {
                *s = 0.40 + (TAU * 400.0 * phase_idx as f32 / 48_000.0).sin() * 0.05;
                phase_idx += 1;
            }
            if let Some(pkt) = tx.process_capture_10ms(&frame, false, false, None) {
                dec.decode(&pkt.payload, FRAME_SAMPLES_20MS, &mut out).unwrap();
                if step >= 20 {
                    for &v in &out {
                        max_steady_peak = max_steady_peak.max(v.abs());
                    }
                }
            }
        }
        assert!(
            max_steady_peak > 0.14 && max_steady_peak < 0.35,
            "expected clean ~0.20 peak after HPF + 12 dB gain (no DC clipping), got {max_steady_peak}"
        );
    }

    #[test]
    fn tx_pipeline_whisper_release_sends_terminator_to_whisper_target_not_channel() {
        let cfg = TxConfig {
            transmit_mode: TransmitMode::Continuous,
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

        // Releasing whisper while Continuous stays active must terminate target=1, never leak to target=0
        let term = tx
            .process_capture_10ms_with_target(&tone, false, false, 0, None)
            .expect("releasing whisper should emit fade-out terminator");
        assert_eq!(term.target, 1);
        assert!(term.is_last);

        // Subsequent packets belong to public channel target=0
        let pub_pkt = tx
            .process_capture_10ms_with_target(&tone, false, false, 0, None)
            .expect("subsequent frame finishes 20ms public packet");
        assert_eq!(pub_pkt.target, 0);
        assert!(!pub_pkt.is_last);
    }

    #[test]
    fn tx_pipeline_resets_vad_hangover_on_self_mute() {
        let cfg = TxConfig {
            transmit_mode: TransmitMode::Vad,
            vad_threshold: 0.35,
            vad_hangover_ms: 400,
            ..TxConfig::default()
        };
        let mut tx = TxPipeline::new(cfg).unwrap();
        let diag = AtomicAudioDiagnostics::new();
        let speech_like: [f32; FRAME_SAMPLES_10MS] = std::array::from_fn(|i| {
            let t = i as f32 / 48_000.0;
            (std::f32::consts::TAU * 220.0 * t).sin() * 0.2
                + (std::f32::consts::TAU * 680.0 * t).sin() * 0.1
        });
        for _ in 0..8 {
            let _ = tx.process_capture_10ms(&speech_like, false, false, Some(&diag));
        }
        // Mute with pure silence after unmuting must NOT transmit hangover
        let silence = [0.0f32; FRAME_SAMPLES_10MS];
        let _ = tx.process_capture_10ms(&silence, false, true, Some(&diag));
        assert!(tx.process_capture_10ms(&silence, false, false, Some(&diag)).is_none());
        assert!(!diag.snapshot().tx_active);
    }

    #[test]
    fn tx_pipeline_whisper_opens_tx_in_vad_mode_even_on_silence() {
        let cfg = TxConfig {
            transmit_mode: TransmitMode::Vad,
            vad_threshold: 0.9,
            ..TxConfig::default()
        };
        let mut tx = TxPipeline::new(cfg).unwrap();
        let quiet = [0.001f32; FRAME_SAMPLES_10MS];
        assert!(tx.process_capture_10ms_with_target(&quiet, true, false, 1, None).is_none());
        assert!(tx.is_transmitting());
        let pkt = tx
            .process_capture_10ms_with_target(&quiet, true, false, 1, None)
            .expect("whisper in VAD mode should transmit immediately");
        assert_eq!(pkt.target, 1);
        assert!(!pkt.is_last);
    }
}
