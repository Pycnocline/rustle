use std::collections::VecDeque;

use aec3::audio_processing::audio_buffer::AudioBuffer;
use aec3::audio_processing::ns::{NoiseSuppressor, NsConfig, SuppressionLevel};
use aec3::audio_processing::stream_config::StreamConfig;
use bytes::Bytes;

use crate::codec::{VoiceDecoder, opus_packet_10ms_frames};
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

struct WebRtcLightNs {
    ns: NoiseSuppressor,
    buf: AudioBuffer,
    cfg: StreamConfig,
    scratch_out: [f32; FRAME_SAMPLES_10MS],
}

impl WebRtcLightNs {
    fn new() -> Self {
        let rate = INTERNAL_SAMPLE_RATE as usize;
        Self {
            ns: NoiseSuppressor::new(
                NsConfig {
                    target_level: SuppressionLevel::K12dB,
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
            df,
            in_arr: ndarray::Array2::zeros((ch, hop)),
            out_arr: ndarray::Array2::zeros((ch, hop)),
        }
    }

    fn process_10ms(&mut self, frame: &mut [f32; FRAME_SAMPLES_10MS]) {
        if let Some(dst) = self.in_arr.as_slice_mut() {
            let n = dst.len().min(FRAME_SAMPLES_10MS);
            dst[..n].copy_from_slice(&frame[..n]);
        }
        if self
            .df
            .process(self.in_arr.view(), self.out_arr.view_mut())
            .is_ok()
        {
            if let Some(src) = self.out_arr.as_slice() {
                let n = src.len().min(FRAME_SAMPLES_10MS);
                frame[..n].copy_from_slice(&src[..n]);
            }
        }
    }
}

enum LazyNsInstance {
    None,
    Light(Box<WebRtcLightNs>),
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
    decode_scratch: Vec<f32>,

    ns_instance: LazyNsInstance,
    idle_frames: u32,
    ns_suspended: bool,

    lufs: GatedLufsNormalizer,
    limiter: LookaheadSoftLimiter,

    // Mixer smoothing state (updated by SpatialMixer)
    pub(crate) current_pan: f32,
    pub(crate) duck_gain: f32,

    pub is_speaking: bool,
    pub last_target: u8,
    pub last_rms_db: f32,
    pub total_idle_ticks: u32,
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
            decode_scratch: vec![0.0; 5760],
            ns_instance: LazyNsInstance::None,
            idle_frames: Self::NS_IDLE_SUSPEND_FRAMES,
            ns_suspended: true,
            lufs,
            limiter: LookaheadSoftLimiter::new(INTERNAL_SAMPLE_RATE, 1),
            current_pan: 0.0,
            duck_gain: 1.0,
            is_speaking: false,
            last_target: 0,
            last_rms_db: -96.0,
            total_idle_ticks: 0,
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

    pub fn push_packet(&mut self, seq: u64, payload: Bytes, is_last: bool) {
        self.push_packet_with_target(seq, payload, is_last, 0);
    }

    pub fn push_packet_with_target(&mut self, seq: u64, payload: Bytes, is_last: bool, target: u8) {
        let frames_10ms = opus_packet_10ms_frames(&payload);
        self.jitter.push(seq, payload, frames_10ms, is_last);
        self.last_target = target;
        self.idle_frames = 0;
        self.total_idle_ticks = 0;
        self.ns_suspended = false;
    }

    /// Produces one 10 ms 48 kHz mono frame for this user. Returns `true` if audio is active.
    pub fn render_10ms(&mut self, out_frame: &mut [f32; FRAME_SAMPLES_10MS]) -> bool {
        let mut had_real_packet = false;

        while self.decoded_fifo.len() < FRAME_SAMPLES_10MS {
            match self.jitter.pop_next() {
                JitterPop::Packet { payload, frames_10ms, .. } => {
                    let expected_samples = usize::from(frames_10ms) * FRAME_SAMPLES_10MS;
                    let req = expected_samples.min(self.decode_scratch.len());
                    if let Ok(n) = self.decoder.decode(&payload, req, &mut self.decode_scratch) {
                        self.decoded_fifo.extend(&self.decode_scratch[..n]);
                        had_real_packet = true;
                    }
                }
                JitterPop::UseFec {
                    next_payload,
                    missing_frames_10ms,
                } => {
                    let req = (usize::from(missing_frames_10ms) * FRAME_SAMPLES_10MS)
                        .min(self.decode_scratch.len());
                    if let Ok(n) =
                        self.decoder
                            .decode_fec(&next_payload, req, &mut self.decode_scratch)
                    {
                        self.decoded_fifo.extend(&self.decode_scratch[..n]);
                        had_real_packet = true;
                    }
                }
                JitterPop::Plc { frames_10ms } => {
                    let req = (usize::from(frames_10ms) * FRAME_SAMPLES_10MS)
                        .min(self.decode_scratch.len());
                    if let Ok(n) = self.decoder.decode_plc(req, &mut self.decode_scratch) {
                        self.decoded_fifo.extend(&self.decode_scratch[..n]);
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
            self.is_speaking = false;
            self.last_rms_db = -96.0;
            return false;
        }

        for s in out_frame.iter_mut() {
            *s = self.decoded_fifo.pop_front().unwrap_or(0.0);
        }

        if had_real_packet {
            self.idle_frames = 0;
            self.total_idle_ticks = 0;
            self.ns_suspended = false;
        } else {
            self.idle_frames = self.idle_frames.saturating_add(1);
            if self.idle_frames >= Self::NS_IDLE_SUSPEND_FRAMES {
                self.ns_suspended = true;
            }
        }

        if self.prefs.local_mute {
            out_frame.fill(0.0);
            self.is_speaking = false;
            self.last_rms_db = -96.0;
            return false;
        }

        // Lazy per-user Noise Suppression (ONLY runs while active & < 200 ms idle)
        if !self.ns_suspended {
            self.run_lazy_ns(out_frame);
        }

        // Gated LUFS normalization (freezes gain during noise/silence)
        self.lufs.process_10ms_in_place(out_frame, had_real_packet);

        // Apply manual user volume
        let vol = self.prefs.volume.clamp(0.0, 2.5);
        if (vol - 1.0).abs() > 1e-4 {
            for s in out_frame.iter_mut() {
                *s *= vol;
            }
        }

        // Mandatory 1.5 ms lookahead soft limiter (-1.0 dBTP) per user track
        self.limiter.process_mono_in_place(out_frame);

        let sum_sq: f32 = out_frame.iter().map(|&s| s * s).sum();
        let rms = (sum_sq / FRAME_SAMPLES_10MS as f32).sqrt();
        self.last_rms_db = linear_to_dbfs(rms, -96.0);
        self.is_speaking = rms > 1e-4 || had_real_packet;
        self.is_speaking
    }

    fn run_lazy_ns(&mut self, frame: &mut [f32; FRAME_SAMPLES_10MS]) {
        match self.prefs.ns_mode {
            RxNoiseSuppressionMode::Off => {}
            RxNoiseSuppressionMode::LightWebRtc => {
                if !matches!(self.ns_instance, LazyNsInstance::Light(_)) {
                    self.ns_instance = LazyNsInstance::Light(Box::new(WebRtcLightNs::new()));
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
                    // Clean fallback to WebRTC NS when compiled without heavy DeepFilterNet3 weights
                    if !matches!(self.ns_instance, LazyNsInstance::Light(_)) {
                        self.ns_instance = LazyNsInstance::Light(Box::new(WebRtcLightNs::new()));
                    }
                    if let LazyNsInstance::Light(ns) = &mut self.ns_instance {
                        ns.process_10ms(frame);
                    }
                }
            }
        }
    }

    pub fn is_ns_allocated(&self) -> bool {
        !matches!(self.ns_instance, LazyNsInstance::None)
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
}
