use std::collections::VecDeque;
use std::time::{Duration, Instant};

use bytes::Bytes;

use crate::automixer::{SpectralUnmasker, update_smoothed_rms_val};
use crate::codec::{OpusDecoderConfig, OpusDredState, VoiceDecoder, opus_packet_10ms_frames};
use crate::deesser::{DeEsserMode, VocalDeEsser};
use crate::denoise::{DeepFilterEngine, DeepFilterStrength};
use crate::diagnostics::linear_to_dbfs;
use crate::gated_lufs::{AutoLevelConfig, GatedLufsNormalizer};
use crate::jitter::{AdaptiveJitterBuffer, JitterPop};
use crate::limiter::LookaheadSoftLimiter;
use crate::spatial::{SpeakerExternalizer, UserSpatialSeatOverride};
use crate::time_scale::{TimeScaleAction, WsolaTimeScaler};
use crate::{FRAME_SAMPLES_10MS, INTERNAL_SAMPLE_RATE};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum UserRxNsOverride {
    #[default]
    FollowGlobal,
    Off,
    ForceDeepFilter,
}

impl UserRxNsOverride {
    #[inline]
    pub const fn resolve(self, global: DeepFilterStrength) -> DeepFilterStrength {
        match self {
            Self::FollowGlobal => global,
            Self::Off => DeepFilterStrength::Off,
            Self::ForceDeepFilter => match global {
                DeepFilterStrength::Max => DeepFilterStrength::Max,
                _ => DeepFilterStrength::Strong30dB,
            },
        }
    }
}

pub type RxNoiseSuppressionMode = UserRxNsOverride;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UserRxPrefs {
    pub volume: f32,
    pub local_mute: bool,
    pub local_priority: bool,
    pub ns_mode: UserRxNsOverride,
    pub gated_lufs_enabled: bool,
    pub spatial_seat: UserSpatialSeatOverride,
}

impl Default for UserRxPrefs {
    fn default() -> Self {
        Self {
            volume: 1.0,
            local_mute: false,
            local_priority: false,
            ns_mode: UserRxNsOverride::FollowGlobal,
            gated_lufs_enabled: true,
            spatial_seat: UserSpatialSeatOverride::Auto,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct RxTrackTelemetry {
    pub session_id: u32,
    pub is_speaking: bool,
    pub is_whispering: bool,
    pub rms_db: f32,
    pub lufs_gain_db: f32,
    pub lufs_frozen: bool,
    pub in_comfort_window: bool,
    pub ns_mode: UserRxNsOverride,
    pub ns_active: bool,
    pub ns_suspended: bool,
    pub spatial_pan: f32,
}

/// Per-user RX track keyed by `session_id`:
/// NetEQ Jitter (FEC / DRED / Deep PLC) -> Opus 1.6.1 Decode (OSCE / BWE) ->
/// Pitch-Preserving WSOLA Time-Scale -> Lazy DeepFilterNet3 (Global / Per-User) ->
/// Gated LUFS Auto-Leveler -> 5–8 kHz De-Esser -> User Volume -> 1.5 ms Soft Limiter.
pub struct RxUserTrack {
    pub session_id: u32,
    pub server_priority: bool,
    pub prefs: UserRxPrefs,

    jitter: AdaptiveJitterBuffer,
    decoder: VoiceDecoder,
    dred_cache: Option<(u64, Box<OpusDredState>)>,
    decoded_fifo: VecDeque<f32>,
    fifo_real_samples: usize,
    fifo_plc_consecutive: u32,
    decode_scratch: Vec<f32>,
    time_scaler: WsolaTimeScaler,
    neteq_time_scale_enabled: bool,

    global_ns_strength: DeepFilterStrength,
    last_applied_ns_strength: DeepFilterStrength,
    df_engine: Option<Box<DeepFilterEngine>>,
    lsnr_delay: [f32; 3],
    last_lsnr_db: Option<f32>,
    last_lookahead_lsnr_db: Option<f32>,
    rx_ns_gate_hold: u8,
    rx_ns_gate_gain: f32,
    idle_frames: u32,
    ns_suspended: bool,
    tail_drain_frames: u8,

    lufs: GatedLufsNormalizer,
    deesser: VocalDeEsser,
    limiter: LookaheadSoftLimiter,
    listener_gain: f32,

    // Mixer-owned spatial & automix state (persistent across talkspurts)
    pub(crate) externalizer: SpeakerExternalizer,
    pub(crate) unmasker: SpectralUnmasker,
    pub(crate) current_pan: f32,
    pub(crate) dugan_gain: f32,
    pub(crate) smoothed_rms: f32,
    pub(crate) speech_streak_ticks: u32,

    pub is_speaking: bool,
    pub last_target: u8,
    pub last_rms_db: f32,
    pub total_idle_ticks: u32,
    last_packet_at: Instant,
}

impl RxUserTrack {
    /// Suspend per-user DeepFilterNet3 after 200 ms (20 x 10 ms frames) without packets.
    pub const NS_IDLE_SUSPEND_FRAMES: u32 = 20;

    pub fn new(
        session_id: u32,
        prefs: UserRxPrefs,
        auto_level: AutoLevelConfig,
    ) -> Result<Self, String> {
        let decoder = VoiceDecoder::new().map_err(|e| e.to_string())?;
        let mut lufs = GatedLufsNormalizer::new_with_config(auto_level);
        lufs.set_enabled(prefs.gated_lufs_enabled);

        Ok(Self {
            session_id,
            server_priority: false,
            prefs,
            jitter: AdaptiveJitterBuffer::new(),
            decoder,
            dred_cache: None,
            decoded_fifo: VecDeque::with_capacity(5760),
            fifo_real_samples: 0,
            fifo_plc_consecutive: 0,
            decode_scratch: vec![0.0; 5760],
            time_scaler: WsolaTimeScaler::new(),
            neteq_time_scale_enabled: true,
            global_ns_strength: DeepFilterStrength::Off,
            last_applied_ns_strength: DeepFilterStrength::Off,
            df_engine: None,
            lsnr_delay: [-15.0; 3],
            last_lsnr_db: None,
            last_lookahead_lsnr_db: None,
            rx_ns_gate_hold: 0,
            rx_ns_gate_gain: 1.0,
            idle_frames: Self::NS_IDLE_SUSPEND_FRAMES,
            ns_suspended: true,
            tail_drain_frames: 0,
            lufs,
            deesser: VocalDeEsser::new(DeEsserMode::Gentle),
            limiter: LookaheadSoftLimiter::new(INTERNAL_SAMPLE_RATE, 1),
            listener_gain: 1.0,
            externalizer: SpeakerExternalizer::new(),
            unmasker: SpectralUnmasker::new(),
            current_pan: 0.0,
            dugan_gain: 1.0,
            smoothed_rms: 0.0,
            speech_streak_ticks: 0,
            is_speaking: false,
            last_target: 0,
            last_rms_db: -96.0,
            total_idle_ticks: 0,
            last_packet_at: Instant::now(),
        })
    }

    pub fn is_priority(&self) -> bool {
        self.server_priority || self.prefs.local_priority
    }

    #[inline]
    pub const fn effective_ns_strength(&self) -> DeepFilterStrength {
        self.prefs.ns_mode.resolve(self.global_ns_strength)
    }

    pub fn set_global_audio_options(
        &mut self,
        global_ns_strength: DeepFilterStrength,
        neteq_time_scale_enabled: bool,
        deesser_mode: DeEsserMode,
    ) {
        self.global_ns_strength = global_ns_strength;
        self.neteq_time_scale_enabled = neteq_time_scale_enabled;
        self.deesser.set_mode(deesser_mode);
        self.sync_ns_engine_state();
    }

    pub fn apply_prefs(&mut self, prefs: UserRxPrefs, auto_level: AutoLevelConfig) {
        self.prefs = prefs;
        self.lufs.set_enabled(prefs.gated_lufs_enabled);
        self.lufs.set_config(auto_level);
        self.sync_ns_engine_state();
    }

    #[inline]
    fn reset_rx_ns_post_gate(&mut self) {
        self.last_lookahead_lsnr_db = None;
        self.rx_ns_gate_hold = 0;
        self.rx_ns_gate_gain = 1.0;
    }

    fn sync_ns_engine_state(&mut self) {
        let strength = self.effective_ns_strength();
        if strength != self.last_applied_ns_strength {
            self.last_applied_ns_strength = strength;
            self.lsnr_delay = [-15.0; 3];
            self.reset_rx_ns_post_gate();
            self.lufs.on_input_stage_changed();
        }
        if !strength.is_enabled() {
            self.df_engine = None;
            self.last_lsnr_db = None;
            self.reset_rx_ns_post_gate();
        } else if let Some(df) = self.df_engine.as_mut() {
            df.set_strength(strength);
        }
    }

    pub fn reset_lufs(&mut self) {
        self.lufs.reset();
    }

    pub fn set_decoder_config(&mut self, cfg: OpusDecoderConfig) {
        self.decoder.apply_config(cfg);
    }

    #[inline]
    pub const fn decoder_complexity(&self) -> u8 {
        self.decoder.applied_complexity()
    }

    #[inline]
    pub const fn decoder_osce_bwe(&self) -> bool {
        self.decoder.osce_bwe_enabled()
    }

    pub fn push_packet(&mut self, seq: u64, payload: Bytes, is_last: bool) {
        self.push_packet_with_target(seq, payload, is_last, 0);
    }

    pub fn push_packet_with_target(&mut self, seq: u64, payload: Bytes, is_last: bool, target: u8) {
        self.push_packet_with_target_and_gain(seq, payload, is_last, target, 1.0);
    }

    pub fn push_packet_with_target_and_gain(
        &mut self,
        seq: u64,
        payload: Bytes,
        is_last: bool,
        target: u8,
        listener_gain: f32,
    ) {
        let frames_10ms = opus_packet_10ms_frames(&payload);
        self.jitter.push(seq, payload, frames_10ms, is_last);
        self.last_target = target;
        self.listener_gain = listener_gain.clamp(0.0, 2.5);
        self.idle_frames = 0;
        self.total_idle_ticks = 0;
        self.ns_suspended = false;
        self.last_packet_at = Instant::now();
    }

    pub fn discard_10ms_deaf(&mut self) -> bool {
        let mut had_real = false;
        loop {
            match self.jitter.pop_next() {
                JitterPop::Packet { payload, .. } => {
                    if !payload.is_empty() {
                        had_real = true;
                    }
                }
                JitterPop::UseFec { .. }
                | JitterPop::UseDred { .. }
                | JitterPop::Plc { .. } => {}
                JitterPop::Silence => break,
            }
        }
        self.decoded_fifo.clear();
        self.fifo_real_samples = 0;
        self.fifo_plc_consecutive = 0;
        self.dred_cache = None;
        self.tail_drain_frames = 0;
        self.lufs.mark_idle();
        self.reset_rx_ns_post_gate();
        self.is_speaking = false;
        self.smoothed_rms = 0.0;
        self.speech_streak_ticks = 0;
        self.last_rms_db = -96.0;
        self.idle_frames = Self::NS_IDLE_SUSPEND_FRAMES;
        self.ns_suspended = true;
        if had_real {
            self.total_idle_ticks = 0;
        } else {
            self.total_idle_ticks = self.total_idle_ticks.saturating_add(1);
        }
        false
    }

    /// Produces one 10 ms 48 kHz mono frame for this user. Returns `true` if audio is active.
    pub fn render_10ms(&mut self, out_frame: &mut [f32; FRAME_SAMPLES_10MS]) -> bool {
        self.time_scaler.tick_cooldown();

        while self.decoded_fifo.len() < FRAME_SAMPLES_10MS {
            match self.jitter.pop_next() {
                JitterPop::Packet {
                    payload,
                    frames_10ms,
                    ..
                } => {
                    if payload.is_empty() {
                        self.fifo_plc_consecutive = 0;
                        continue;
                    }
                    let expected_samples = usize::from(frames_10ms) * FRAME_SAMPLES_10MS;
                    let req = expected_samples.min(self.decode_scratch.len());
                    if let Ok(n) = self.decoder.decode(&payload, req, &mut self.decode_scratch) {
                        self.decoded_fifo.extend(&self.decode_scratch[..n]);
                        self.fifo_real_samples =
                            (self.fifo_real_samples + n).min(self.decoded_fifo.len());
                        self.fifo_plc_consecutive = 0;
                    } else if let Ok(n) = self.decoder.decode_plc(req, &mut self.decode_scratch) {
                        self.decoded_fifo.extend(&self.decode_scratch[..n]);
                        self.fifo_plc_consecutive = self.fifo_plc_consecutive.saturating_add(1);
                    } else {
                        break;
                    }
                }
                JitterPop::UseFec {
                    next_payload,
                    missing_frames_10ms,
                } => {
                    let req = (usize::from(missing_frames_10ms) * FRAME_SAMPLES_10MS)
                        .min(self.decode_scratch.len());
                    if VoiceDecoder::packet_has_fec(&next_payload)
                        && let Ok(n) =
                            self.decoder
                                .decode_fec(&next_payload, req, &mut self.decode_scratch)
                    {
                        self.decoded_fifo.extend(&self.decode_scratch[..n]);
                        self.fifo_real_samples =
                            (self.fifo_real_samples + n).min(self.decoded_fifo.len());
                        self.fifo_plc_consecutive = 0;
                    } else if let Ok(n) = self.decode_via_dred_or_plc(
                        &next_payload,
                        u64::MAX,
                        missing_frames_10ms,
                        req,
                    ) {
                        self.decoded_fifo.extend(&self.decode_scratch[..n]);
                        self.fifo_real_samples =
                            (self.fifo_real_samples + n).min(self.decoded_fifo.len());
                        self.fifo_plc_consecutive = 0;
                    } else if let Ok(n) = self.decoder.decode_plc(req, &mut self.decode_scratch) {
                        self.decoded_fifo.extend(&self.decode_scratch[..n]);
                        self.fifo_plc_consecutive = self.fifo_plc_consecutive.saturating_add(1);
                    } else {
                        break;
                    }
                }
                JitterPop::UseDred {
                    future_payload,
                    future_seq,
                    offset_10ms,
                    missing_frames_10ms,
                } => {
                    let req = (usize::from(missing_frames_10ms) * FRAME_SAMPLES_10MS)
                        .min(self.decode_scratch.len());
                    if let Ok(n) = self.decode_via_dred_or_plc(
                        &future_payload,
                        future_seq,
                        offset_10ms,
                        req,
                    ) {
                        self.decoded_fifo.extend(&self.decode_scratch[..n]);
                        self.fifo_real_samples =
                            (self.fifo_real_samples + n).min(self.decoded_fifo.len());
                        self.fifo_plc_consecutive = 0;
                    } else if let Ok(n) = self.decoder.decode_plc(req, &mut self.decode_scratch) {
                        self.decoded_fifo.extend(&self.decode_scratch[..n]);
                        self.fifo_plc_consecutive = self.fifo_plc_consecutive.saturating_add(1);
                    } else {
                        break;
                    }
                }
                JitterPop::Plc {
                    frames_10ms,
                    consecutive,
                } => {
                    let req = (usize::from(frames_10ms) * FRAME_SAMPLES_10MS)
                        .min(self.decode_scratch.len());
                    if let Ok(n) = self.decoder.decode_plc(req, &mut self.decode_scratch) {
                        self.decoded_fifo.extend(&self.decode_scratch[..n]);
                        self.fifo_plc_consecutive = consecutive;
                    } else {
                        break;
                    }
                }
                JitterPop::Silence => break,
            }
        }

        // NetEQ-inspired pitch-preserving WSOLA time-scale adaptation
        if self.neteq_time_scale_enabled && self.fifo_real_samples >= self.decoded_fifo.len() {
            match self.jitter.recommend_time_scale(self.decoded_fifo.len()) {
                TimeScaleAction::Accelerate => {
                    if self.decoded_fifo.len() < 1440 {
                        self.pop_one_queued_into_fifo();
                    }
                    if self.fifo_real_samples >= self.decoded_fifo.len() {
                        let removed = self.time_scaler.try_accelerate(&mut self.decoded_fifo);
                        self.fifo_real_samples = self.fifo_real_samples.saturating_sub(removed);
                    }
                }
                TimeScaleAction::PreemptiveExpand => {
                    let inserted = self
                        .time_scaler
                        .try_preemptive_expand(&mut self.decoded_fifo);
                    self.fifo_real_samples = self
                        .fifo_real_samples
                        .saturating_add(inserted)
                        .min(self.decoded_fifo.len());
                }
                TimeScaleAction::Normal => {}
            }
        }

        if self.decoded_fifo.len() < FRAME_SAMPLES_10MS && !self.jitter.is_active() {
            self.decoded_fifo.clear();
            self.fifo_real_samples = 0;
            self.fifo_plc_consecutive = 0;
            self.dred_cache = None;
        }
        if self.decoded_fifo.len() < FRAME_SAMPLES_10MS {
            out_frame.fill(0.0);
            self.idle_frames = self.idle_frames.saturating_add(1);
            self.total_idle_ticks = self.total_idle_ticks.saturating_add(1);
            if self.idle_frames >= Self::NS_IDLE_SUSPEND_FRAMES {
                self.ns_suspended = true;
            }
            if self.idle_frames >= 3000 && self.df_engine.is_some() {
                self.df_engine = None;
                self.last_lsnr_db = None;
                self.lsnr_delay = [-15.0; 3];
                self.reset_rx_ns_post_gate();
            }
            self.lufs.mark_idle();
            self.is_speaking = false;
            self.smoothed_rms = 0.0;
            self.speech_streak_ticks = 0;
            self.last_rms_db = -96.0;

            if self.tail_drain_frames > 0 && !self.prefs.local_mute {
                self.tail_drain_frames -= 1;
                if !self.ns_suspended {
                    self.run_lazy_ns(out_frame);
                } else {
                    self.last_lookahead_lsnr_db = None;
                }
                self.lufs.apply_frozen_gain_in_place(out_frame);
                self.apply_rx_ns_post_gate(out_frame);
                self.deesser.process_10ms_in_place(out_frame);
                let vol = (self.prefs.volume.clamp(0.0, 2.5) * self.listener_gain).clamp(0.0, 4.0);
                if (vol - 1.0).abs() > 1e-4 {
                    for s in out_frame.iter_mut() {
                        *s *= vol;
                    }
                }
                self.limiter.process_mono_in_place(out_frame);
                if self.tail_drain_frames == 0 {
                    self.limiter.reset();
                }
                let peak = out_frame.iter().fold(0.0f32, |m, &s| m.max(s.abs()));
                return peak > 1e-6;
            }
            return false;
        }

        for s in out_frame.iter_mut() {
            *s = self.decoded_fifo.pop_front().unwrap_or(0.0);
        }

        let frame_is_real = self.fifo_real_samples > 0;
        self.fifo_real_samples = self.fifo_real_samples.saturating_sub(FRAME_SAMPLES_10MS);

        if frame_is_real {
            self.idle_frames = 0;
            self.total_idle_ticks = 0;
            self.ns_suspended = false;
        } else {
            if self.fifo_plc_consecutive >= 2 {
                let plc_atten = 0.55f32.powi((self.fifo_plc_consecutive - 1) as i32);
                for s in out_frame.iter_mut() {
                    *s *= plc_atten;
                }
            }
            self.idle_frames = self.idle_frames.saturating_add(1);
            if self.idle_frames >= Self::NS_IDLE_SUSPEND_FRAMES {
                self.ns_suspended = true;
            }
        }

        if self.prefs.local_mute {
            out_frame.fill(0.0);
            self.lufs.mark_idle();
            self.reset_rx_ns_post_gate();
            self.tail_drain_frames = 0;
            self.limiter.reset();
            self.deesser.reset();
            self.is_speaking = false;
            self.smoothed_rms = 0.0;
            self.speech_streak_ticks = 0;
            self.last_rms_db = -96.0;
            return false;
        }

        // Lazy DeepFilterNet3 AI Denoise + Dereverb (runs only while active & < 200 ms idle)
        if !self.ns_suspended {
            self.run_lazy_ns(out_frame);
        } else {
            self.last_lsnr_db = None;
            self.last_lookahead_lsnr_db = None;
        }

        // Upgraded Gated LUFS normalization (freezes strictly on noise/silence/PLC)
        self.lufs
            .process_10ms_in_place(out_frame, frame_is_real, self.last_lsnr_db);

        // Zero-latency 30 ms lookahead noise-pause expander + positive-LUFS-boost ducking
        self.apply_rx_ns_post_gate(out_frame);

        // 5-8 kHz split-band vocal De-Esser before final gain
        self.deesser.process_10ms_in_place(out_frame);

        // Apply manual user volume * per-channel listener volume
        let vol = (self.prefs.volume.clamp(0.0, 2.5) * self.listener_gain).clamp(0.0, 4.0);
        if (vol - 1.0).abs() > 1e-4 {
            for s in out_frame.iter_mut() {
                *s *= vol;
            }
        }

        // Mandatory 1.5 ms lookahead soft limiter (-1.0 dBTP) per user track
        self.limiter.process_mono_in_place(out_frame);
        self.tail_drain_frames = if self.df_engine.is_some() { 4 } else { 2 };

        let sum_sq: f32 = out_frame.iter().map(|&s| s * s).sum();
        let rms = (sum_sq / FRAME_SAMPLES_10MS as f32).sqrt();
        self.last_rms_db = linear_to_dbfs(rms, -96.0);
        self.smoothed_rms = update_smoothed_rms_val(self.smoothed_rms, rms);
        self.is_speaking = rms > 1e-4 || frame_is_real;
        if self.is_speaking {
            self.speech_streak_ticks = self.speech_streak_ticks.saturating_add(1);
        } else {
            self.speech_streak_ticks = 0;
        }
        self.is_speaking
    }

    fn decode_via_dred_or_plc(
        &mut self,
        future_payload: &[u8],
        future_seq: u64,
        offset_10ms: u8,
        req_samples: usize,
    ) -> Result<usize, ()> {
        let offset_samples = i32::from(offset_10ms) * FRAME_SAMPLES_10MS as i32;
        let cache_hit = self
            .dred_cache
            .as_ref()
            .is_some_and(|(seq, _)| future_seq != u64::MAX && *seq == future_seq);

        if !cache_hit {
            let mut dred = self
                .dred_cache
                .take()
                .map(|(_, d)| d)
                .unwrap_or_else(|| Box::new(OpusDredState::new()));
            let Ok(parsed) = VoiceDecoder::parse_dred(&mut dred, future_payload, offset_samples + 960)
            else {
                return Err(());
            };
            if parsed.samples <= 0 {
                self.dred_cache = Some((future_seq, dred));
                return Err(());
            }
            self.dred_cache = Some((future_seq, dred));
        }

        let Some((_, ref dred)) = self.dred_cache else {
            return Err(());
        };
        if !dred.is_processed() {
            return Err(());
        }
        self.decoder
            .decode_dred(dred, offset_samples, req_samples, &mut self.decode_scratch)
            .map_err(|_| ())
    }

    fn pop_one_queued_into_fifo(&mut self) {
        loop {
            match self.jitter.pop_next() {
                JitterPop::Packet {
                    payload,
                    frames_10ms,
                    ..
                } => {
                    if payload.is_empty() {
                        continue;
                    }
                    let req = usize::from(frames_10ms).max(1) * FRAME_SAMPLES_10MS;
                    if let Ok(n) = self.decoder.decode(&payload, req, &mut self.decode_scratch) {
                        if self.fifo_real_samples == self.decoded_fifo.len() {
                            self.fifo_real_samples += n;
                        }
                        self.decoded_fifo.extend(&self.decode_scratch[..n]);
                        self.fifo_plc_consecutive = 0;
                    }
                    break;
                }
                JitterPop::UseFec {
                    next_payload,
                    missing_frames_10ms,
                } => {
                    let req = usize::from(missing_frames_10ms).max(1) * FRAME_SAMPLES_10MS;
                    let res = self
                        .decoder
                        .decode_fec(&next_payload, req, &mut self.decode_scratch)
                        .or_else(|_| self.decoder.decode_plc(req, &mut self.decode_scratch));
                    if let Ok(n) = res {
                        if self.fifo_real_samples == self.decoded_fifo.len() {
                            self.fifo_real_samples += n;
                        }
                        self.decoded_fifo.extend(&self.decode_scratch[..n]);
                        self.fifo_plc_consecutive = 0;
                    }
                    break;
                }
                JitterPop::UseDred {
                    future_payload,
                    future_seq,
                    offset_10ms,
                    missing_frames_10ms,
                } => {
                    let req = usize::from(missing_frames_10ms).max(1) * FRAME_SAMPLES_10MS;
                    let res = self
                        .decode_via_dred_or_plc(&future_payload, future_seq, offset_10ms, req)
                        .or_else(|_| self.decoder.decode_plc(req, &mut self.decode_scratch));
                    if let Ok(n) = res {
                        if self.fifo_real_samples == self.decoded_fifo.len() {
                            self.fifo_real_samples += n;
                        }
                        self.decoded_fifo.extend(&self.decode_scratch[..n]);
                        self.fifo_plc_consecutive = 0;
                    }
                    break;
                }
                JitterPop::Plc { frames_10ms, .. } => {
                    let req = usize::from(frames_10ms).max(1) * FRAME_SAMPLES_10MS;
                    if let Ok(n) = self.decoder.decode_plc(req, &mut self.decode_scratch) {
                        self.decoded_fifo.extend(&self.decode_scratch[..n]);
                        self.fifo_plc_consecutive = self.fifo_plc_consecutive.saturating_add(1);
                    }
                    break;
                }
                JitterPop::Silence => break,
            }
        }
    }

    fn run_lazy_ns(&mut self, frame: &mut [f32; FRAME_SAMPLES_10MS]) {
        let strength = self.effective_ns_strength();
        if !strength.is_enabled() {
            self.df_engine = None;
            self.last_lsnr_db = None;
            self.last_lookahead_lsnr_db = None;
            return;
        }
        if self.df_engine.is_none()
            && let Ok(engine) = DeepFilterEngine::new(strength, true)
        {
            self.df_engine = Some(Box::new(engine));
        }
        if let Some(df) = self.df_engine.as_mut() {
            df.set_strength(strength);
            let lsnr = df.process_10ms(frame);
            let d3 = self.lsnr_delay[0];
            let d2 = self.lsnr_delay[1];
            let d1 = self.lsnr_delay[2];
            self.lsnr_delay[0] = d2;
            self.lsnr_delay[1] = d1;
            self.lsnr_delay[2] = lsnr;
            self.last_lsnr_db = Some(d3.max(d2));
            let mut win = [d3, d2, d1, lsnr];
            win.sort_unstable_by(|a, b| a.total_cmp(b));
            // 2nd-largest of 4 frames (40 ms window): opens 20 ms BEFORE real speech exits DF3,
            // while rejecting single-frame 10 ms impulsive keyboard clicks / desk thumps.
            self.last_lookahead_lsnr_db = Some(win[2]);
        }
    }

    fn apply_rx_ns_post_gate(&mut self, frame: &mut [f32; FRAME_SAMPLES_10MS]) {
        if self.ns_suspended {
            return;
        }
        let strength = self.effective_ns_strength();
        if !strength.is_enabled() {
            return;
        }
        let Some(lookahead_lsnr) = self.last_lookahead_lsnr_db else {
            return;
        };
        if lookahead_lsnr > -7.5 {
            self.rx_ns_gate_hold = 18; // 180 ms hangover to protect trailing consonants & breaths
        } else {
            self.rx_ns_gate_hold = self.rx_ns_gate_hold.saturating_sub(1);
        }

        let extra_pause_cut_db = match strength {
            DeepFilterStrength::Off => 0.0,
            DeepFilterStrength::Light12dB => 6.0,
            DeepFilterStrength::Balanced18dB => 12.0,
            DeepFilterStrength::Strong30dB => 18.0,
            DeepFilterStrength::Max => 24.0,
        };
        let lufs_undo_db = self.lufs.current_gain_db().max(0.0);
        let target_gain = if self.rx_ns_gate_hold > 0 {
            1.0
        } else {
            let t = ((-7.5 - lookahead_lsnr) / 4.0).clamp(0.0, 1.0);
            let cut_db = (extra_pause_cut_db + lufs_undo_db) * t;
            10.0f32.powf(-cut_db / 20.0)
        };

        let start = self.rx_ns_gate_gain;
        let alpha = if target_gain > start { 0.88 } else { 0.22 };
        let next = start + (target_gain - start) * alpha;
        self.rx_ns_gate_gain = next;

        let inv_n = 1.0 / FRAME_SAMPLES_10MS as f32;
        for (i, s) in frame.iter_mut().enumerate() {
            let g = start + (next - start) * ((i + 1) as f32 * inv_n);
            *s *= g;
        }
    }

    pub fn is_ns_allocated(&self) -> bool {
        self.df_engine.is_some()
    }

    pub fn has_pending_audio(&self) -> bool {
        self.jitter.is_active()
            || self.decoded_fifo.len() >= FRAME_SAMPLES_10MS
            || self.tail_drain_frames > 0
            || self.idle_frames < Self::NS_IDLE_SUSPEND_FRAMES
            || self.is_speaking
    }

    pub fn is_idle_for(&self, dur: Duration) -> bool {
        self.last_packet_at.elapsed() >= dur
    }

    pub fn telemetry(&self) -> RxTrackTelemetry {
        RxTrackTelemetry {
            session_id: self.session_id,
            is_speaking: self.is_speaking,
            is_whispering: self.is_speaking && self.last_target > 0,
            rms_db: self.last_rms_db,
            lufs_gain_db: self.lufs.current_gain_db(),
            lufs_frozen: self.lufs.is_frozen(),
            in_comfort_window: self.lufs.in_comfort_window(),
            ns_mode: self.prefs.ns_mode,
            ns_active: self.effective_ns_strength().is_enabled(),
            ns_suspended: self.ns_suspended,
            spatial_pan: self.current_pan,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::VoiceEncoder;
    use std::f32::consts::TAU;

    #[test]
    fn lazy_ns_only_allocates_when_enabled_and_suspends_after_200ms_idle() {
        let prefs = UserRxPrefs {
            ns_mode: UserRxNsOverride::FollowGlobal,
            ..Default::default()
        };
        let mut track = RxUserTrack::new(7, prefs, AutoLevelConfig::default()).unwrap();
        assert!(!track.is_ns_allocated());

        let mut enc = VoiceEncoder::new(32_000).unwrap();
        let pcm: Vec<f32> = (0..960)
            .map(|i| (TAU * 300.0 * i as f32 / 48_000.0).sin() * 0.3)
            .collect();
        let mut pkt = [0u8; 512];
        let n = enc.encode(&pcm, &mut pkt).unwrap();

        // With global Off + FollowGlobal -> still not allocated
        track.push_packet(0, Bytes::copy_from_slice(&pkt[..n]), false);
        let mut out = [0.0f32; FRAME_SAMPLES_10MS];
        for _ in 0..4 {
            track.render_10ms(&mut out);
        }
        assert!(!track.is_ns_allocated());

        // Enable ForceDeepFilter on this user -> lazy-allocates DeepFilterNet3 & runs
        let mut prefs_ns = prefs;
        prefs_ns.ns_mode = UserRxNsOverride::ForceDeepFilter;
        track.apply_prefs(prefs_ns, AutoLevelConfig::default());
        track.push_packet(2, Bytes::copy_from_slice(&pkt[..n]), true);
        assert!(track.render_10ms(&mut out));
        assert!(track.is_ns_allocated());
        assert!(track.telemetry().ns_active);
        assert!(!track.telemetry().ns_suspended);

        // Drain & stay idle for > 200 ms -> auto-suspends cleanly
        for _ in 0..30 {
            track.render_10ms(&mut out);
        }
        assert!(track.telemetry().ns_suspended);
    }

    #[test]
    fn rx_track_20ms_packet_keeps_real_flag_for_both_10ms_halves() {
        let mut enc = VoiceEncoder::new(40_000).unwrap();
        let mut track =
            RxUserTrack::new(9, UserRxPrefs::default(), AutoLevelConfig::default()).unwrap();

        let mut pkt_buf = [0u8; 512];
        let mut out = [0.0f32; FRAME_SAMPLES_10MS];
        let mut phase = 0usize;
        let mut make_pkt = || -> Bytes {
            let pcm: Vec<f32> = (0..960)
                .map(|_| {
                    let t = phase as f32 / 48_000.0;
                    phase += 1;
                    let f0 = 145.0 + 30.0 * (TAU * 2.5 * t).sin();
                    let env = 0.7 + 0.3 * (TAU * 4.0 * t).sin();
                    env * (((TAU * f0 * t).sin() * 0.12)
                        + ((TAU * (f0 * 3.0) * t).sin() * 0.08)
                        + ((TAU * (f0 * 6.0) * t).sin() * 0.05)
                        + ((TAU * (f0 * 9.0) * t).sin() * 0.02))
                })
                .collect();
            let n = enc.encode(&pcm, &mut pkt_buf).unwrap();
            Bytes::copy_from_slice(&pkt_buf[..n])
        };

        track.push_packet(0, make_pkt(), false);
        for k in 1..30u64 {
            track.push_packet(k * 2, make_pkt(), false);
            assert!(track.render_10ms(&mut out));
            assert_eq!(track.idle_frames, 0, "first 10ms half treated as non-real at k={k}");
            assert!(track.render_10ms(&mut out));
            assert_eq!(track.idle_frames, 0, "second 10ms half falsely treated as non-real at k={k}");
        }
    }

    #[test]
    fn rx_track_deepfilternet3_suppresses_noise_globally_and_per_user() {
        let mut enc = VoiceEncoder::new(40_000).unwrap();
        let mut packets = Vec::with_capacity(80);
        let mut state = 0x9876_5432u32;
        let mut pkt_buf = [0u8; 512];
        for _ in 0..80 {
            let pcm: Vec<f32> = (0..960)
                .map(|_| {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let u = ((state >> 8) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0;
                    u * 0.06
                })
                .collect();
            let n = enc.encode(&pcm, &mut pkt_buf).unwrap();
            packets.push(Bytes::copy_from_slice(&pkt_buf[..n]));
        }

        let eval_track = |global: DeepFilterStrength, ov: UserRxNsOverride| -> f32 {
            let prefs = UserRxPrefs {
                ns_mode: ov,
                gated_lufs_enabled: false,
                ..Default::default()
            };
            let mut track = RxUserTrack::new(3, prefs, AutoLevelConfig::default()).unwrap();
            track.set_global_audio_options(global, true, DeEsserMode::Off);
            let mut out = [0.0f32; FRAME_SAMPLES_10MS];
            let mut sq = 0.0f32;
            let mut cnt = 0usize;
            for (k, p) in packets.iter().enumerate() {
                track.push_packet((k as u64) * 2, p.clone(), false);
                for _ in 0..2 {
                    track.render_10ms(&mut out);
                    if k >= 55 {
                        sq += out.iter().map(|s| s * s).sum::<f32>();
                        cnt += out.len();
                    }
                }
            }
            (sq / cnt.max(1) as f32).sqrt()
        };

        let rms_off = eval_track(DeepFilterStrength::Off, UserRxNsOverride::FollowGlobal);
        let rms_global_bal =
            eval_track(DeepFilterStrength::Balanced18dB, UserRxNsOverride::FollowGlobal);
        let rms_user_off_override =
            eval_track(DeepFilterStrength::Balanced18dB, UserRxNsOverride::Off);
        let rms_per_user_max =
            eval_track(DeepFilterStrength::Max, UserRxNsOverride::ForceDeepFilter);

        assert!(
            rms_global_bal < rms_off * 0.55,
            "expected global DeepFilterNet3 suppression: off={rms_off}, bal={rms_global_bal}"
        );
        assert!(
            rms_user_off_override > rms_global_bal * 1.5,
            "per-user Off must override global DeepFilterNet3: off_ov={rms_user_off_override}, bal={rms_global_bal}"
        );
        assert!(
            rms_per_user_max < rms_global_bal * 0.70,
            "Max DeepFilterNet3 must suppress stronger than Balanced: bal={rms_global_bal}, max={rms_per_user_max}"
        );
    }

    #[test]
    fn rx_track_ignores_empty_terminator_and_discards_when_deaf() {
        let mut enc = VoiceEncoder::new(32_000).unwrap();
        let mut track =
            RxUserTrack::new(11, UserRxPrefs::default(), AutoLevelConfig::default()).unwrap();
        let pcm: Vec<f32> = (0..960).map(|i| (i as f32 * 0.05).sin() * 0.25).collect();
        let mut pkt_buf = [0u8; 512];
        let n = enc.encode(&pcm, &mut pkt_buf).unwrap();
        let pkt = Bytes::copy_from_slice(&pkt_buf[..n]);

        track.push_packet(0, pkt.clone(), false);
        track.push_packet(2, Bytes::new(), true);
        let mut out = [0.0f32; FRAME_SAMPLES_10MS];
        assert!(track.render_10ms(&mut out));
        assert!(track.render_10ms(&mut out));
        let _ = track.render_10ms(&mut out);
        assert!(!track.telemetry().is_speaking);
        assert!(track.decoded_fifo.is_empty());

        track.push_packet(4, pkt, false);
        assert!(!track.discard_10ms_deaf());
        assert!(!track.telemetry().is_speaking);
        assert!(!track.render_10ms(&mut out));
    }

    #[test]
    fn rx_track_accelerates_10_packet_burst_and_leaves_fifo_empty_at_idle() {
        let mut enc = VoiceEncoder::new(40_000).unwrap();
        let mut track =
            RxUserTrack::new(21, UserRxPrefs::default(), AutoLevelConfig::default()).unwrap();
        let mut pkt_buf = [0u8; 512];
        let mut phase = 0usize;
        let mut make_pkt = || -> Bytes {
            // Periodic 150 Hz harmonic speech-like wave so WSOLA finds clean pitch splices
            let pcm: Vec<f32> = (0..960)
                .map(|_| {
                    let t = phase as f32 / 48_000.0;
                    phase += 1;
                    0.22 * (TAU * 150.0 * t).sin()
                        + 0.10 * (TAU * 300.0 * t).sin()
                        + 0.05 * (TAU * 450.0 * t).sin()
                })
                .collect();
            let n = enc.encode(&pcm, &mut pkt_buf).unwrap();
            Bytes::copy_from_slice(&pkt_buf[..n])
        };

        // 10 packets x 20 ms = 200 ms (20 x 10 ms output frames without WSOLA acceleration).
        for k in 0..10u64 {
            track.push_packet(k * 2, make_pkt(), k == 9);
        }

        let mut out = [0.0f32; FRAME_SAMPLES_10MS];
        let mut active_frames = 0usize;
        for _ in 0..25 {
            if track.render_10ms(&mut out) {
                active_frames += 1;
            }
        }
        assert!(
            active_frames < 20,
            "expected WSOLA Accelerate to drain 200 ms burst in <20 ticks, got {active_frames}"
        );

        // Drain past idle -> sub-frame residual must be cleared leaving decoded_fifo empty
        for _ in 0..10 {
            let _ = track.render_10ms(&mut out);
        }
        assert!(
            track.decoded_fifo.is_empty(),
            "expected empty decoded_fifo at idle, had {} samples",
            track.decoded_fifo.len()
        );
    }

    #[test]
    fn rx_track_deepfilternet3_with_gated_lufs_preserves_speech_loudness() {
        let mut enc = VoiceEncoder::new(40_000).unwrap();
        let mut packets = Vec::with_capacity(160);
        let mut pkt_buf = [0u8; 512];
        let mut sample_idx = 0usize;
        let mut phase = 0.0f32;
        let mut seed = 0x1357_2468u32;
        let sr = 48_000.0f32;
        let vowels = [
            (730.0f32, 1090.0f32, 2440.0f32),
            (270.0, 2290.0, 3010.0),
            (530.0, 1840.0, 2480.0),
            (300.0, 870.0, 2240.0),
        ];

        // First 40 packets (0.8 s): noisy background + moderate speech (to raise noise_floor_lufs prior to toggle).
        // Next 120 packets (2.4 s): quieter remote speech with light noise after toggling DF3 ON at packet 40.
        for k in 0..160usize {
            let voice_scale = if k < 40 { 0.12 } else { 0.085 };
            let noise_amp = if k < 40 { 0.015 } else { 0.004 };
            let pcm: Vec<f32> = (0..960)
                .map(|_| {
                    let t = sample_idx as f32 / sr;
                    sample_idx += 1;
                    let syl = ((t * 4.0) as usize) % 4;
                    let frac = (t * 4.0).fract();
                    let (f1, f2, f3) = vowels[syl];
                    let f0 =
                        125.0 + 25.0 * (TAU * 0.9 * t).sin() + 10.0 * (TAU * 2.3 * t).cos();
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
                    let fric = if frac < 0.10 { wn * 0.012 * env } else { 0.0 };
                    (v * voice_scale * env + fric + wn * noise_amp).clamp(-0.95, 0.95)
                })
                .collect();
            let n = enc.encode(&pcm, &mut pkt_buf).unwrap();
            packets.push(Bytes::copy_from_slice(&pkt_buf[..n]));
        }

        let eval = |toggle_at: Option<usize>,
                    strength: DeepFilterStrength,
                    lufs_enabled: bool|
         -> (f32, f32, usize) {
            let prefs = UserRxPrefs {
                ns_mode: UserRxNsOverride::FollowGlobal,
                gated_lufs_enabled: lufs_enabled,
                ..Default::default()
            };
            let mut track = RxUserTrack::new(42, prefs, AutoLevelConfig::default()).unwrap();
            if toggle_at.is_none() {
                track.set_global_audio_options(strength, true, DeEsserMode::Off);
            } else {
                track.set_global_audio_options(DeepFilterStrength::Off, true, DeEsserMode::Off);
            }
            let mut out = [0.0f32; FRAME_SAMPLES_10MS];
            let mut sq = 0.0f32;
            let mut cnt = 0usize;
            let mut unfrozen_ticks = 0usize;
            for (k, p) in packets.iter().enumerate() {
                if toggle_at == Some(k) {
                    track.set_global_audio_options(strength, true, DeEsserMode::Off);
                }
                track.push_packet((k as u64) * 2, p.clone(), false);
                for _ in 0..2 {
                    track.render_10ms(&mut out);
                    if k >= 45 && !track.telemetry().lufs_frozen {
                        unfrozen_ticks += 1;
                    }
                    if k >= 110 {
                        sq += out.iter().map(|s| s * s).sum::<f32>();
                        cnt += out.len();
                    }
                }
            }
            let rms_db = linear_to_dbfs((sq / cnt.max(1) as f32).sqrt(), -96.0);
            (rms_db, track.telemetry().lufs_gain_db, unfrozen_ticks)
        };

        let (bal_db, bal_gain, bal_unfrozen) = eval(Some(40), DeepFilterStrength::Balanced18dB, true);
        let (bal_no_lufs_db, _, _) = eval(Some(40), DeepFilterStrength::Balanced18dB, false);
        let (str_db, str_gain, str_unfrozen) = eval(Some(40), DeepFilterStrength::Strong30dB, true);
        let (str_no_lufs_db, _, _) = eval(Some(40), DeepFilterStrength::Strong30dB, false);

        assert!(
            bal_unfrozen >= 10 && bal_gain > 1.0,
            "LUFS must stay active and boost post-DF3 speech (Balanced): db={bal_db:.1}, gain={bal_gain:.2}, unfrozen={bal_unfrozen}"
        );
        assert!(
            str_unfrozen >= 10 && str_gain > 1.0,
            "LUFS must stay active and boost post-DF3 speech (Strong): db={str_db:.1}, gain={str_gain:.2}, unfrozen={str_unfrozen}"
        );
        assert!(
            bal_db > bal_no_lufs_db + 1.5,
            "Balanced DF3 + Gated LUFS should actively boost over DF3 without LUFS: with_lufs={bal_db:.1} dB, no_lufs={bal_no_lufs_db:.1} dB"
        );
        assert!(
            str_db > str_no_lufs_db + 1.5,
            "Strong DF3 + Gated LUFS should actively boost over DF3 without LUFS: with_lufs={str_db:.1} dB, no_lufs={str_no_lufs_db:.1} dB"
        );
    }

    #[test]
    fn user_rx_ns_override_force_deep_filter_uses_strong_by_default() {
        assert_eq!(
            UserRxNsOverride::ForceDeepFilter.resolve(DeepFilterStrength::Off),
            DeepFilterStrength::Strong30dB
        );
        assert_eq!(
            UserRxNsOverride::ForceDeepFilter.resolve(DeepFilterStrength::Light12dB),
            DeepFilterStrength::Strong30dB
        );
        assert_eq!(
            UserRxNsOverride::ForceDeepFilter.resolve(DeepFilterStrength::Balanced18dB),
            DeepFilterStrength::Strong30dB
        );
        assert_eq!(
            UserRxNsOverride::ForceDeepFilter.resolve(DeepFilterStrength::Strong30dB),
            DeepFilterStrength::Strong30dB
        );
        assert_eq!(
            UserRxNsOverride::ForceDeepFilter.resolve(DeepFilterStrength::Max),
            DeepFilterStrength::Max
        );
    }

    #[test]
    fn rx_track_suppresses_noise_pauses_under_gated_lufs_without_clipping_speech_onset() {
        let mut enc = VoiceEncoder::new(40_000).unwrap();
        let mut packets = Vec::with_capacity(175); // 3.5 s = 75 (1.5s) + 50 (1.0s) + 50 (1.0s)
        let mut pkt_buf = [0u8; 512];
        let mut sample_idx = 0usize;
        let mut seed = 0x5A3C_9E17u32;
        let sr = 48_000.0f32;

        // (a) 0..75: 1.5s quiet 3-harmonic speech (-28 dBFS) + noise (learns positive LUFS boost)
        // (b) 75..125: 1.0s pure background noise + keyboard-like clicks
        // (c) 125..175: 1.0s resumed quiet 3-harmonic speech + noise
        for k in 0..175usize {
            let in_speech = !(75..125).contains(&k);
            let pcm: Vec<f32> = (0..960)
                .map(|j| {
                    let t = sample_idx as f32 / sr;
                    sample_idx += 1;
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let wn = ((seed >> 8) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0;
                    let mut sample = wn * 0.008;
                    if in_speech {
                        let f0 = 165.0 + 15.0 * (TAU * 3.0 * t).sin();
                        sample += (TAU * f0 * t).sin() * 0.045
                            + (TAU * 2.0 * f0 * t).sin() * 0.028
                            + (TAU * 3.0 * f0 * t).sin() * 0.015;
                    } else if (k == 90 || k == 105) && j < 96 {
                        let env = (-(j as f32) / 16.0).exp();
                        sample += wn * 0.08 * env;
                    }
                    sample.clamp(-0.95, 0.95)
                })
                .collect();
            let n = enc.encode(&pcm, &mut pkt_buf).unwrap();
            packets.push(Bytes::copy_from_slice(&pkt_buf[..n]));
        }

        let eval = |strength: DeepFilterStrength, lufs_enabled: bool| -> (f32, f32, f32, f32) {
            let prefs = UserRxPrefs {
                ns_mode: UserRxNsOverride::FollowGlobal,
                gated_lufs_enabled: lufs_enabled,
                ..Default::default()
            };
            let mut track = RxUserTrack::new(77, prefs, AutoLevelConfig::default()).unwrap();
            track.set_global_audio_options(strength, true, DeEsserMode::Off);

            let mut out = [0.0f32; FRAME_SAMPLES_10MS];
            let mut sp1_sq = 0.0f32;
            let mut sp1_n = 0usize;
            let mut pause_sq = 0.0f32;
            let mut pause_n = 0usize;
            let mut onset_sq = 0.0f32;
            let mut onset_n = 0usize;
            let mut lufs_peak_gain = 0.0f32;

            for (k, p) in packets.iter().enumerate() {
                track.push_packet((k as u64) * 2, p.clone(), false);
                for f in 0..2usize {
                    let frame_idx = k * 2 + f;
                    track.render_10ms(&mut out);
                    let e: f32 = out.iter().map(|s| s * s).sum();
                    if (60..140).contains(&frame_idx) {
                        sp1_sq += e;
                        sp1_n += out.len();
                    }
                    if (190..240).contains(&frame_idx) {
                        pause_sq += e;
                        pause_n += out.len();
                    }
                    if (254..284).contains(&frame_idx) {
                        onset_sq += e;
                        onset_n += out.len();
                    }
                    lufs_peak_gain = lufs_peak_gain.max(track.telemetry().lufs_gain_db);
                }
            }
            let sp1_db = linear_to_dbfs((sp1_sq / sp1_n.max(1) as f32).sqrt(), -96.0);
            let pause_db = linear_to_dbfs((pause_sq / pause_n.max(1) as f32).sqrt(), -96.0);
            let onset_db = linear_to_dbfs((onset_sq / onset_n.max(1) as f32).sqrt(), -96.0);
            (sp1_db, pause_db, onset_db, lufs_peak_gain)
        };

        let (_, off_pause, _, off_lufs) = eval(DeepFilterStrength::Off, true);
        let (bal_raw_sp1, _, bal_raw_onset, _) = eval(DeepFilterStrength::Balanced18dB, false);
        let (str_raw_sp1, _, str_raw_onset, _) = eval(DeepFilterStrength::Strong30dB, false);
        let (bal_sp1, bal_pause, bal_onset, bal_lufs) = eval(DeepFilterStrength::Balanced18dB, true);
        let (str_sp1, str_pause, str_onset, str_lufs) = eval(DeepFilterStrength::Strong30dB, true);

        assert!(
            off_lufs > 4.0 && bal_lufs > 4.0 && str_lufs > 4.0,
            "expected LUFS to learn >4 dB boost on quiet speech: off={off_lufs:.2}, bal={bal_lufs:.2}, str={str_lufs:.2}"
        );
        assert!(
            bal_pause <= off_pause - 24.0,
            "Balanced18dB must suppress pause noise >=24 dB below Off under LUFS: off={off_pause:.1}, bal={bal_pause:.1}"
        );
        assert!(
            str_pause <= off_pause - 36.0,
            "Strong30dB must suppress pause noise >=36 dB below Off under LUFS: off={off_pause:.1}, str={str_pause:.1}"
        );
        let bal_rel = (bal_onset - bal_sp1) - (bal_raw_onset - bal_raw_sp1);
        assert!(
            bal_rel.abs() <= 1.5,
            "Balanced18dB clipped resumed speech onset vs DF3 baseline: sp1={bal_sp1:.1}, onset={bal_onset:.1}, raw_sp1={bal_raw_sp1:.1}, raw_onset={bal_raw_onset:.1}, rel={bal_rel:+.2}"
        );
        let str_rel = (str_onset - str_sp1) - (str_raw_onset - str_raw_sp1);
        assert!(
            str_rel.abs() <= 2.0,
            "Strong30dB clipped resumed speech onset vs DF3 baseline: sp1={str_sp1:.1}, onset={str_onset:.1}, raw_sp1={str_raw_sp1:.1}, raw_onset={str_raw_onset:.1}, rel={str_rel:+.2}"
        );
    }
}
