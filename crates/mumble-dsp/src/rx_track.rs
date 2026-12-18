use std::collections::VecDeque;
use std::time::{Duration, Instant};

use aec3::audio_processing::audio_buffer::AudioBuffer;
use aec3::audio_processing::ns::{NoiseSuppressor, NsConfig, SuppressionLevel};
use aec3::audio_processing::stream_config::StreamConfig;
use bytes::Bytes;

use crate::codec::{OpusDecoderConfig, VoiceDecoder, opus_packet_10ms_frames};
use crate::diagnostics::linear_to_dbfs;
use crate::gated_lufs::{AutoLevelConfig, GatedLufsNormalizer};
use crate::jitter::{AdaptiveJitterBuffer, JitterPop};
use crate::limiter::LookaheadSoftLimiter;
use crate::{FRAME_SAMPLES_10MS, INTERNAL_SAMPLE_RATE};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RxNoiseSuppressionMode {
    #[default]
    Off,
    LightWebRtc,
    HeavyDeepFilter,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UserRxPrefs {
    pub volume: f32,
    pub local_mute: bool,
    pub local_priority: bool,
    pub ns_mode: RxNoiseSuppressionMode,
    pub gated_lufs_enabled: bool,
}

impl Default for UserRxPrefs {
    fn default() -> Self {
        Self {
            volume: 1.0,
            local_mute: false,
            local_priority: false,
            ns_mode: RxNoiseSuppressionMode::Off,
            gated_lufs_enabled: true,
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
    pub ns_mode: RxNoiseSuppressionMode,
    pub ns_suspended: bool,
}

/// Lightweight 2nd-order Butterworth 80 Hz high-pass biquad @ 48 kHz (zero allocations).
struct RxHpf80Hz {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

impl RxHpf80Hz {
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

struct WebRtcBandNs {
    hpf: RxHpf80Hz,
    ns: NoiseSuppressor,
    buf: AudioBuffer,
    cfg: StreamConfig,
    scratch_out: [f32; FRAME_SAMPLES_10MS],
}

impl WebRtcBandNs {
    fn new(target_level: SuppressionLevel) -> Self {
        let rate = INTERNAL_SAMPLE_RATE as usize;
        Self {
            hpf: RxHpf80Hz::new(),
            ns: NoiseSuppressor::new(
                NsConfig {
                    target_level,
                    analyze_linear_aec_output_when_available: false,
                },
                rate,
                1,
            ),
            buf: AudioBuffer::from_sample_rates(rate, 1, rate, 1, rate),
            cfg: StreamConfig::new(rate, 1, false),
            scratch_out: [0.0; FRAME_SAMPLES_10MS],
        }
    }

    fn process_10ms(&mut self, frame: &mut [f32; FRAME_SAMPLES_10MS]) {
        self.hpf.process_in_place(frame);
        let in_ref: [&[f32]; 1] = [&frame[..]];
        self.buf.copy_from(&in_ref, &self.cfg);
        self.buf.split_into_frequency_bands();
        self.ns.analyze(&self.buf);
        self.ns.process(&mut self.buf);
        self.buf.merge_frequency_bands();
        {
            let mut out_ref: [&mut [f32]; 1] = [&mut self.scratch_out[..]];
            self.buf.copy_to_stream(&self.cfg, &mut out_ref);
        }
        frame.copy_from_slice(&self.scratch_out);
    }
}

#[cfg(feature = "deep-filter")]
struct DeepFilterHeavyNs {
    hpf: RxHpf80Hz,
    df: deep_filter_rt::tract::DfTract,
    in_arr: ndarray::Array2<f32>,
    out_arr: ndarray::Array2<f32>,
}

#[cfg(feature = "deep-filter")]
impl DeepFilterHeavyNs {
    fn new() -> Self {
        let df = deep_filter_rt::tract::DfTract::default();
        let ch = df.ch;
        let hop = df.hop_size;
        Self {
            hpf: RxHpf80Hz::new(),
            df,
            in_arr: ndarray::Array2::zeros((ch, hop)),
            out_arr: ndarray::Array2::zeros((ch, hop)),
        }
    }

    fn process_10ms(&mut self, frame: &mut [f32; FRAME_SAMPLES_10MS]) {
        self.hpf.process_in_place(frame);
        if let Some(dst) = self.in_arr.as_slice_mut() {
            let n = dst.len().min(FRAME_SAMPLES_10MS);
            dst[..n].copy_from_slice(&frame[..n]);
        }
        if self
            .df
            .process(self.in_arr.view(), self.out_arr.view_mut())
            .is_ok()
            && let Some(src) = self.out_arr.as_slice()
        {
            let n = src.len().min(FRAME_SAMPLES_10MS);
            for (dst, &s) in frame[..n].iter_mut().zip(&src[..n]) {
                *dst = if s.is_finite() { s } else { 0.0 };
            }
        }
    }
}

enum LazyNsInstance {
    None,
    Light(Box<WebRtcBandNs>),
    #[cfg(not(feature = "deep-filter"))]
    HeavyWebRtc(Box<WebRtcBandNs>),
    #[cfg(feature = "deep-filter")]
    Heavy(Box<DeepFilterHeavyNs>),
}

/// Per-user RX track keyed by `session_id`:
/// Jitter -> Opus Decode (PLC/FEC) -> Lazy NS (auto-suspended after 200 ms idle) ->
/// Gated LUFS -> User Volume -> 1.5 ms Lookahead Soft Limiter (-1 dBTP).
pub struct RxUserTrack {
    pub session_id: u32,
    pub server_priority: bool,
    pub prefs: UserRxPrefs,

    jitter: AdaptiveJitterBuffer,
    decoder: VoiceDecoder,
    decoded_fifo: VecDeque<f32>,
    fifo_real_samples: usize,
    fifo_plc_consecutive: u32,
    decode_scratch: Vec<f32>,

    ns_instance: LazyNsInstance,
    idle_frames: u32,
    ns_suspended: bool,
    tail_drain_frames: u8,

    lufs: GatedLufsNormalizer,
    limiter: LookaheadSoftLimiter,
    listener_gain: f32,

    // Mixer smoothing state (updated by SpatialMixer)
    pub(crate) current_pan: f32,
    pub(crate) duck_gain: f32,

    pub is_speaking: bool,
    pub last_target: u8,
    pub last_rms_db: f32,
    pub total_idle_ticks: u32,
    last_packet_at: Instant,
}

impl RxUserTrack {
    /// Suspend per-user noise suppression after 200 ms (20 x 10 ms frames) without packets.
    pub const NS_IDLE_SUSPEND_FRAMES: u32 = 20;

    pub fn new(session_id: u32, prefs: UserRxPrefs, auto_level: AutoLevelConfig) -> Result<Self, String> {
        let decoder = VoiceDecoder::new().map_err(|e| e.to_string())?;
        let mut lufs = GatedLufsNormalizer::new_with_config(auto_level);
        lufs.set_enabled(prefs.gated_lufs_enabled);

        Ok(Self {
            session_id,
            server_priority: false,
            prefs,
            jitter: AdaptiveJitterBuffer::new(),
            decoder,
            decoded_fifo: VecDeque::with_capacity(5760),
            fifo_real_samples: 0,
            fifo_plc_consecutive: 0,
            decode_scratch: vec![0.0; 5760],
            ns_instance: LazyNsInstance::None,
            idle_frames: Self::NS_IDLE_SUSPEND_FRAMES,
            ns_suspended: true,
            tail_drain_frames: 0,
            lufs,
            limiter: LookaheadSoftLimiter::new(INTERNAL_SAMPLE_RATE, 1),
            listener_gain: 1.0,
            current_pan: 0.0,
            duck_gain: 1.0,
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

    pub fn apply_prefs(&mut self, prefs: UserRxPrefs, auto_level: AutoLevelConfig) {
        if self.prefs.ns_mode != prefs.ns_mode {
            // Release old model immediately if switched off/changed; lazy-instantiate on next packet.
            self.ns_instance = LazyNsInstance::None;
        }
        self.prefs = prefs;
        self.lufs.set_enabled(prefs.gated_lufs_enabled);
        self.lufs.set_config(auto_level);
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
                JitterPop::UseFec { .. } | JitterPop::Plc { .. } => {}
                JitterPop::Silence => break,
            }
        }
        self.decoded_fifo.clear();
        self.fifo_real_samples = 0;
        self.fifo_plc_consecutive = 0;
        self.tail_drain_frames = 0;
        self.lufs.mark_idle();
        self.is_speaking = false;
        self.last_rms_db = -96.0;
        if had_real {
            self.idle_frames = 0;
            self.total_idle_ticks = 0;
        } else {
            self.idle_frames = self.idle_frames.saturating_add(1);
            self.total_idle_ticks = self.total_idle_ticks.saturating_add(1);
            if self.idle_frames >= Self::NS_IDLE_SUSPEND_FRAMES {
                self.ns_suspended = true;
            }
        }
        false
    }

    /// Produces one 10 ms 48 kHz mono frame for this user. Returns `true` if audio is active.
    pub fn render_10ms(&mut self, out_frame: &mut [f32; FRAME_SAMPLES_10MS]) -> bool {
        while self.decoded_fifo.len() < FRAME_SAMPLES_10MS {
            match self.jitter.pop_next() {
                JitterPop::Packet { payload, frames_10ms, .. } => {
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

        if self.decoded_fifo.len() < FRAME_SAMPLES_10MS {
            out_frame.fill(0.0);
            self.idle_frames = self.idle_frames.saturating_add(1);
            self.total_idle_ticks = self.total_idle_ticks.saturating_add(1);
            if self.idle_frames >= Self::NS_IDLE_SUSPEND_FRAMES {
                self.ns_suspended = true;
            }
            self.lufs.mark_idle();
            self.is_speaking = false;
            self.last_rms_db = -96.0;

            if self.tail_drain_frames > 0 && !self.prefs.local_mute {
                self.tail_drain_frames -= 1;
                if !self.ns_suspended {
                    self.run_lazy_ns(out_frame);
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
            // Smoothly fade deep consecutive PLC frames to prevent buzzing if terminator packet was lost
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
            self.tail_drain_frames = 0;
            self.limiter.reset();
            self.is_speaking = false;
            self.last_rms_db = -96.0;
            return false;
        }

        // Lazy per-user Noise Suppression (ONLY runs while active & < 200 ms idle)
        if !self.ns_suspended {
            self.run_lazy_ns(out_frame);
        }

        // Gated LUFS normalization (freezes gain during noise/silence/PLC)
        self.lufs.process_10ms_in_place(out_frame, frame_is_real);

        // Apply manual user volume * per-channel listener volume
        let vol = (self.prefs.volume.clamp(0.0, 2.5) * self.listener_gain).clamp(0.0, 4.0);
        if (vol - 1.0).abs() > 1e-4 {
            for s in out_frame.iter_mut() {
                *s *= vol;
            }
        }

        // Mandatory 1.5 ms lookahead soft limiter (-1.0 dBTP) per user track
        self.limiter.process_mono_in_place(out_frame);
        self.tail_drain_frames = 2;

        let sum_sq: f32 = out_frame.iter().map(|&s| s * s).sum();
        let rms = (sum_sq / FRAME_SAMPLES_10MS as f32).sqrt();
        self.last_rms_db = linear_to_dbfs(rms, -96.0);
        self.is_speaking = rms > 1e-4 || frame_is_real;
        self.is_speaking
    }

    fn run_lazy_ns(&mut self, frame: &mut [f32; FRAME_SAMPLES_10MS]) {
        match self.prefs.ns_mode {
            RxNoiseSuppressionMode::Off => {}
            RxNoiseSuppressionMode::LightWebRtc => {
                if !matches!(self.ns_instance, LazyNsInstance::Light(_)) {
                    self.ns_instance =
                        LazyNsInstance::Light(Box::new(WebRtcBandNs::new(SuppressionLevel::K12dB)));
                }
                if let LazyNsInstance::Light(ns) = &mut self.ns_instance {
                    ns.process_10ms(frame);
                }
            }
            RxNoiseSuppressionMode::HeavyDeepFilter => {
                #[cfg(feature = "deep-filter")]
                {
                    if !matches!(self.ns_instance, LazyNsInstance::Heavy(_)) {
                        self.ns_instance =
                            LazyNsInstance::Heavy(Box::new(DeepFilterHeavyNs::new()));
                    }
                    if let LazyNsInstance::Heavy(df) = &mut self.ns_instance {
                        df.process_10ms(frame);
                    }
                }
                #[cfg(not(feature = "deep-filter"))]
                {
                    // Strong WebRTC NS (-21 dB + 80 Hz HPF) when DeepFilterNet3 feature is disabled
                    if !matches!(self.ns_instance, LazyNsInstance::HeavyWebRtc(_)) {
                        self.ns_instance = LazyNsInstance::HeavyWebRtc(Box::new(
                            WebRtcBandNs::new(SuppressionLevel::K21dB),
                        ));
                    }
                    if let LazyNsInstance::HeavyWebRtc(ns) = &mut self.ns_instance {
                        ns.process_10ms(frame);
                    }
                }
            }
        }
    }

    pub fn is_ns_allocated(&self) -> bool {
        !matches!(self.ns_instance, LazyNsInstance::None)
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
            ns_suspended: self.ns_suspended,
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
            ns_mode: RxNoiseSuppressionMode::Off,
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

        // Push packet with NS Off -> still not allocated
        track.push_packet(0, Bytes::copy_from_slice(&pkt[..n]), false);
        let mut out = [0.0f32; FRAME_SAMPLES_10MS];
        for _ in 0..4 {
            track.render_10ms(&mut out);
        }
        assert!(!track.is_ns_allocated());

        // Enable LightWebRtc and push packet -> allocates & runs
        let mut prefs_ns = prefs;
        prefs_ns.ns_mode = RxNoiseSuppressionMode::LightWebRtc;
        track.apply_prefs(prefs_ns, AutoLevelConfig::default());
        track.push_packet(2, Bytes::copy_from_slice(&pkt[..n]), true);
        assert!(track.render_10ms(&mut out));
        assert!(track.is_ns_allocated());
        assert!(!track.telemetry().ns_suspended);

        // Drain & stay idle for > 200 ms (25 x 10 ms frames) -> auto-suspends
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
                    // Formant-rich voiced speech envelope (fundamental + formants around 450/900/1400 Hz)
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

        // Prime initial 40 ms jitter cushion with 2 x 20 ms packets
        track.push_packet(0, make_pkt(), false);
        for k in 1..30u64 {
            track.push_packet(k * 2, make_pkt(), false);

            // Render BOTH 10 ms halves from this queued 20 ms packet;
            // neither half may treat the packet as PLC/idle!
            assert!(track.render_10ms(&mut out));
            assert_eq!(track.idle_frames, 0, "first 10ms half treated as non-real at k={k}");
            assert!(track.render_10ms(&mut out));
            assert_eq!(track.idle_frames, 0, "second 10ms half falsely treated as non-real at k={k}");
        }
    }

    #[test]
    fn rx_track_heavy_ns_suppresses_more_noise_than_light_ns() {
        let mut enc = VoiceEncoder::new(40_000).unwrap();
        let mut packets = Vec::with_capacity(80);
        let mut state = 0x9876_5432u32;
        let mut pkt_buf = [0u8; 512];
        for _ in 0..80 {
            let pcm: Vec<f32> = (0..960)
                .map(|_| {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let u = ((state >> 8) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0;
                    u * 0.05
                })
                .collect();
            let n = enc.encode(&pcm, &mut pkt_buf).unwrap();
            packets.push(Bytes::copy_from_slice(&pkt_buf[..n]));
        }

        let eval_mode = |mode: RxNoiseSuppressionMode| -> f32 {
            let prefs = UserRxPrefs {
                ns_mode: mode,
                gated_lufs_enabled: false,
                ..Default::default()
            };
            let mut track = RxUserTrack::new(3, prefs, AutoLevelConfig::default()).unwrap();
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

        let rms_off = eval_mode(RxNoiseSuppressionMode::Off);
        let rms_light = eval_mode(RxNoiseSuppressionMode::LightWebRtc);
        let rms_heavy = eval_mode(RxNoiseSuppressionMode::HeavyDeepFilter);

        assert!(
            rms_light < rms_off * 0.65,
            "expected Light NS attenuation: off={rms_off}, light={rms_light}"
        );
        assert!(
            rms_heavy < rms_light * 0.85,
            "expected Heavy NS to attenuate more than Light NS: light={rms_light}, heavy={rms_heavy}"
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
        // Empty terminator must not decode PLC; speaking clears immediately while 2-frame limiter tail drains
        let _ = track.render_10ms(&mut out);
        assert!(!track.telemetry().is_speaking);
        assert!(track.decoded_fifo.is_empty());

        track.push_packet(4, pkt, false);
        assert!(!track.discard_10ms_deaf());
        assert!(!track.telemetry().is_speaking);
        assert!(!track.render_10ms(&mut out));
    }
}
