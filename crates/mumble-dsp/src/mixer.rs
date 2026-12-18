use std::collections::HashMap;
use std::f32::consts::FRAC_PI_4;
use std::time::Duration;

use bytes::Bytes;

use crate::codec::{OpusDecoderConfig, OpusDecoderEnhanceMode};
use crate::eq::{RxEqPreset, StereoVoiceEq};
use crate::gated_lufs::AutoLevelConfig;
use crate::limiter::LookaheadSoftLimiter;
use crate::rx_track::{RxTrackTelemetry, RxUserTrack, UserRxPrefs};
use crate::{FRAME_SAMPLES_10MS, FRAME_SAMPLES_20MS, INTERNAL_SAMPLE_RATE};

pub const LOOPBACK_SESSION_ID: u32 = u32::MAX;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MixerConfig {
    pub master_volume: f32,
    pub auto_level: AutoLevelConfig,
    pub spatial_pan_enabled: bool,
    /// Attenuation applied to non-priority tracks when a priority speaker talks (6.0..=8.0 dB).
    pub ducking_db: f32,
    /// Attenuation applied to remote speakers while own TX is active (0.0 = off, up to 18.0 dB).
    pub tx_ducking_db: f32,
    /// Master lookahead soft limiter ceiling in dBTP (e.g., -1.0, -3.0, -6.0).
    pub limiter_ceiling_dbtp: f32,
    /// Master RX voice EQ preset.
    pub eq_preset: RxEqPreset,
    pub self_deaf: bool,
    pub opus_decoder: OpusDecoderConfig,
}

impl Default for MixerConfig {
    fn default() -> Self {
        Self {
            master_volume: 1.0,
            auto_level: AutoLevelConfig::default(),
            spatial_pan_enabled: true,
            ducking_db: 7.0,
            tx_ducking_db: 0.0,
            limiter_ceiling_dbtp: -1.0,
            eq_preset: RxEqPreset::Flat,
            self_deaf: false,
            opus_decoder: OpusDecoderConfig::default(),
        }
    }
}

/// Multi-user RX spatial mixer:
/// - Tracks per-`session_id` `RxUserTrack`s and preserves user preferences across talkspurts
/// - Comfort-window Gated LUFS per user
/// - Automatically assigns subtle stereo panning (`±15%–25%`) when multiple users speak simultaneously
/// - Smart-ducks non-priority speakers smoothly (`-6` to `-8 dB`) when priority speaker or self TX talks
/// - Optional zero-alloc master voice EQ + configurable `-dBTP` master lookahead soft limiter
pub struct SpatialMixer {
    config: MixerConfig,
    self_tx_active: bool,
    tracks: HashMap<u32, RxUserTrack>,
    prefs: HashMap<u32, UserRxPrefs>,
    server_priorities: HashMap<u32, bool>,
    eq: StereoVoiceEq,
    master_limiter: LookaheadSoftLimiter,
    /// Scratch buffer holding per-track rendered 10 ms frames to avoid allocations in `mix_10ms`.
    rendered_scratch: Vec<(u32, bool, bool, [f32; FRAME_SAMPLES_10MS])>,
    active_sessions_scratch: Vec<u32>,
    stale_sessions_scratch: Vec<u32>,
    tail_ticks_remaining: u8,
}

impl SpatialMixer {
    const IDLE_EVICT_TICKS: u32 = 3000; // 30 seconds at 10 ms per tick
    const IDLE_EVICT_DURATION: Duration = Duration::from_secs(30);
    /// Smooth pan slew (~100 ms time constant per 10 ms tick).
    const PAN_SLEW_ALPHA: f32 = 0.095;
    /// Fast ducking attack (~15 ms -> alpha ~ 0.49 per 10 ms tick).
    const DUCK_ATTACK_ALPHA: f32 = 0.49;
    /// Smooth ducking release (~250 ms -> alpha ~ 0.039 per 10 ms tick).
    const DUCK_RELEASE_ALPHA: f32 = 0.039;

    pub fn new(config: MixerConfig) -> Self {
        let mut master_limiter = LookaheadSoftLimiter::new(INTERNAL_SAMPLE_RATE, 2);
        master_limiter.set_ceiling_dbtp(config.limiter_ceiling_dbtp);
        Self {
            config,
            self_tx_active: false,
            tracks: HashMap::with_capacity(32),
            prefs: HashMap::with_capacity(64),
            server_priorities: HashMap::with_capacity(64),
            eq: StereoVoiceEq::new(config.eq_preset),
            master_limiter,
            rendered_scratch: Vec::with_capacity(32),
            active_sessions_scratch: Vec::with_capacity(32),
            stale_sessions_scratch: Vec::with_capacity(16),
            tail_ticks_remaining: 0,
        }
    }

    pub fn has_pending_work(&self) -> bool {
        self.tail_ticks_remaining > 0 || self.tracks.values().any(RxUserTrack::has_pending_audio)
    }

    pub fn has_warm_tracks(&self) -> bool {
        !self.tracks.is_empty()
    }

    pub fn sweep_idle_tracks(&mut self) {
        self.tracks.retain(|_, t| {
            t.has_pending_audio()
                || (t.total_idle_ticks < Self::IDLE_EVICT_TICKS
                    && !t.is_idle_for(Self::IDLE_EVICT_DURATION))
        });
    }

    pub fn set_self_tx_active(&mut self, active: bool) {
        self.self_tx_active = active;
    }

    pub fn update_config(&mut self, config: MixerConfig) {
        let auto_changed = self.config.auto_level != config.auto_level;
        let dec_changed = self.config.opus_decoder != config.opus_decoder;
        self.config = config;
        self.eq.set_preset(config.eq_preset);
        self.master_limiter.set_ceiling_dbtp(config.limiter_ceiling_dbtp);
        if auto_changed || dec_changed {
            for (&sid, track) in self.tracks.iter_mut() {
                if auto_changed {
                    let p = self.prefs.get(&sid).copied().unwrap_or_default();
                    track.apply_prefs(p, config.auto_level);
                }
                if dec_changed {
                    track.set_decoder_config(config.opus_decoder);
                }
            }
        }
    }

    pub fn set_user_prefs(&mut self, session_id: u32, prefs: UserRxPrefs) {
        self.prefs.insert(session_id, prefs);
        if let Some(track) = self.tracks.get_mut(&session_id) {
            track.apply_prefs(prefs, self.config.auto_level);
        }
    }

    pub fn get_user_prefs(&self, session_id: u32) -> UserRxPrefs {
        self.prefs.get(&session_id).copied().unwrap_or_default()
    }

    pub fn set_server_priority(&mut self, session_id: u32, priority: bool) {
        self.server_priorities.insert(session_id, priority);
        if let Some(track) = self.tracks.get_mut(&session_id) {
            track.server_priority = priority;
        }
    }

    pub fn reset_user_lufs(&mut self, session_id: u32) {
        if let Some(track) = self.tracks.get_mut(&session_id) {
            track.reset_lufs();
        }
    }

    pub fn remove_user(&mut self, session_id: u32) {
        self.tracks.remove(&session_id);
        self.prefs.remove(&session_id);
        self.server_priorities.remove(&session_id);
    }

    pub fn clear_all(&mut self) {
        self.tracks.clear();
        self.prefs.clear();
        self.server_priorities.clear();
        self.tail_ticks_remaining = 0;
        self.self_tx_active = false;
        self.master_limiter.reset();
    }

    pub fn push_voice_packet(&mut self, session_id: u32, seq: u64, payload: Bytes, is_last: bool) {
        self.push_voice_packet_with_target(session_id, seq, payload, is_last, 0);
    }

    pub fn push_voice_packet_with_target(
        &mut self,
        session_id: u32,
        seq: u64,
        payload: Bytes,
        is_last: bool,
        target: u8,
    ) {
        self.push_voice_packet_ex(session_id, seq, payload, is_last, target, 1.0);
    }

    pub fn push_voice_packet_ex(
        &mut self,
        session_id: u32,
        seq: u64,
        payload: Bytes,
        is_last: bool,
        target: u8,
        listener_gain: f32,
    ) {
        if let Some(track) = self.tracks.get_mut(&session_id) {
            track.push_packet_with_target_and_gain(seq, payload, is_last, target, listener_gain);
            return;
        }

        let prefs = self.prefs.get(&session_id).copied().unwrap_or_else(|| {
            if session_id == LOOPBACK_SESSION_ID {
                UserRxPrefs {
                    gated_lufs_enabled: false,
                    ..UserRxPrefs::default()
                }
            } else {
                UserRxPrefs::default()
            }
        });
        if let Ok(mut track) = RxUserTrack::new(session_id, prefs, self.config.auto_level) {
            track.set_decoder_config(self.config.opus_decoder);
            track.server_priority = self.server_priorities.get(&session_id).copied().unwrap_or(false);
            track.push_packet_with_target_and_gain(seq, payload, is_last, target, listener_gain);
            self.tracks.insert(session_id, track);
        }
    }

    /// Mixes all active users into one 10 ms 48 kHz interleaved stereo frame (`960` floats).
    pub fn mix_10ms(&mut self, out_stereo: &mut [f32; FRAME_SAMPLES_20MS]) {
        out_stereo.fill(0.0);
        if !self.has_pending_work() {
            return;
        }
        self.rendered_scratch.clear();
        self.active_sessions_scratch.clear();
        self.stale_sessions_scratch.clear();

        let concurrent_remote_active = self
            .tracks
            .iter()
            .filter(|(sid, t)| **sid != LOOPBACK_SESSION_ID && t.has_pending_audio())
            .count();
        let overload_guard = !self.config.self_deaf && concurrent_remote_active > 4;

        // 1. Render each user's 10 ms track
        for (&sid, track) in self.tracks.iter_mut() {
            let mut mono = [0.0f32; FRAME_SAMPLES_10MS];
            let active = if self.config.self_deaf && sid != LOOPBACK_SESSION_ID {
                track.discard_10ms_deaf()
            } else {
                let target_dec = if overload_guard
                    && sid != LOOPBACK_SESSION_ID
                    && !track.is_priority()
                    && matches!(
                        self.config.opus_decoder.enhance_mode,
                        OpusDecoderEnhanceMode::Lace | OpusDecoderEnhanceMode::NoLace
                    ) {
                    OpusDecoderConfig {
                        enhance_mode: OpusDecoderEnhanceMode::DeepPlc,
                        osce_bwe: self.config.opus_decoder.osce_bwe,
                    }
                } else {
                    self.config.opus_decoder
                };
                track.set_decoder_config(target_dec);
                track.render_10ms(&mut mono)
            };
            if active {
                self.active_sessions_scratch.push(sid);
            } else if track.total_idle_ticks >= Self::IDLE_EVICT_TICKS
                || track.is_idle_for(Self::IDLE_EVICT_DURATION)
            {
                self.stale_sessions_scratch.push(sid);
            }
            self.rendered_scratch
                .push((sid, active, track.is_priority(), mono));
        }

        for sid in self.stale_sessions_scratch.drain(..) {
            self.tracks.remove(&sid);
        }

        let has_audible = self
            .active_sessions_scratch
            .iter()
            .any(|&sid| !self.config.self_deaf || sid == LOOPBACK_SESSION_ID);

        if !has_audible {
            if self.tail_ticks_remaining > 0 {
                self.tail_ticks_remaining -= 1;
                // Drain master lookahead limiter tail cleanly
                self.master_limiter
                    .process_stereo_interleaved_in_place(out_stereo);
            }
            return;
        }
        self.tail_ticks_remaining = 4;

        // Deterministic speaker order for stable spatial panning positions (loopback excluded).
        self.active_sessions_scratch
            .retain(|&sid| sid != LOOPBACK_SESSION_ID && !self.config.self_deaf);
        self.active_sessions_scratch.sort_unstable();
        let active_count = self.active_sessions_scratch.len();
        let any_priority_speaking = self
            .rendered_scratch
            .iter()
            .any(|(sid, active, is_prio, _)| {
                *active && *is_prio && *sid != LOOPBACK_SESSION_ID && !self.config.self_deaf
            });
        let prio_duck_target = 10.0f32.powf(-self.config.ducking_db.clamp(0.0, 18.0) / 20.0);
        let tx_duck_db = self.config.tx_ducking_db.abs();
        let self_tx_duck_target = if self.self_tx_active && tx_duck_db > 0.1 {
            10.0f32.powf(-tx_duck_db.clamp(0.0, 18.0) / 20.0)
        } else {
            1.0
        };

        for (sid, active, is_prio, mono) in self.rendered_scratch.iter() {
            let is_loopback = *sid == LOOPBACK_SESSION_ID;
            if !*active || (self.config.self_deaf && !is_loopback) {
                continue;
            }
            let Some(track) = self.tracks.get_mut(sid) else {
                continue;
            };

            // 2. Target pan in [-0.25, +0.25] when multiple remote speakers overlap
            let target_pan =
                if is_loopback || !self.config.spatial_pan_enabled || active_count <= 1 {
                    0.0
                } else {
                    let idx = self
                        .active_sessions_scratch
                        .binary_search(sid)
                        .unwrap_or(0);
                    compute_pan_for_slot(idx, active_count)
                };

            let start_pan = track.current_pan;
            let end_pan = start_pan + (target_pan - start_pan) * Self::PAN_SLEW_ALPHA;
            track.current_pan = end_pan;

            // 3. Priority Speaker + Self-TX Smart Ducking (never ducks loopback self-test)
            let prio_duck = if !is_loopback && any_priority_speaking && !*is_prio {
                prio_duck_target
            } else {
                1.0
            };
            let tx_duck = if !is_loopback {
                self_tx_duck_target
            } else {
                1.0
            };
            let target_duck = prio_duck.min(tx_duck);

            let start_duck = track.duck_gain;
            let duck_alpha = if target_duck < start_duck {
                Self::DUCK_ATTACK_ALPHA
            } else {
                Self::DUCK_RELEASE_ALPHA
            };
            let end_duck = start_duck + (target_duck - start_duck) * duck_alpha;
            track.duck_gain = end_duck;

            // Constant-power pan normalized so center (pan = 0) yields unity (1.0, 1.0)
            let inv_n = 1.0 / FRAME_SAMPLES_10MS as f32;
            for (i, &sample) in mono.iter().enumerate() {
                let t = (i + 1) as f32 * inv_n;
                let pan = start_pan + (end_pan - start_pan) * t;
                let duck = start_duck + (end_duck - start_duck) * t;
                let (gl, gr) = stereo_pan_gains(pan);
                let s = sample * duck;
                out_stereo[i * 2] += s * gl;
                out_stereo[i * 2 + 1] += s * gr;
            }
        }

        let master = self.config.master_volume.clamp(0.0, 2.0);
        if (master - 1.0).abs() > 1e-4 {
            for s in out_stereo.iter_mut() {
                *s *= master;
            }
        }

        self.eq.process_stereo_interleaved_in_place(out_stereo);
        self.master_limiter
            .process_stereo_interleaved_in_place(out_stereo);
    }

    pub fn collect_telemetry(&self, out: &mut Vec<RxTrackTelemetry>) {
        out.clear();
        for track in self.tracks.values() {
            out.push(track.telemetry());
        }
    }
}

/// Assigns subtle stereo pan in `[-0.25, +0.25]` (15%–25%) across concurrent speakers.
#[inline]
fn compute_pan_for_slot(slot: usize, total: usize) -> f32 {
    match total {
        0 | 1 => 0.0,
        2 => {
            if slot == 0 {
                -0.20
            } else {
                0.20
            }
        }
        3 => match slot {
            0 => -0.25,
            1 => 0.0,
            _ => 0.25,
        },
        _ => {
            let norm = (slot as f32 / (total - 1) as f32) * 2.0 - 1.0; // [-1, 1]
            norm * 0.25
        }
    }
}

/// Constant-power stereo pan normalized to `1.0` per channel at `pan = 0.0`.
#[inline]
fn stereo_pan_gains(pan: f32) -> (f32, f32) {
    let p = pan.clamp(-1.0, 1.0);
    let theta = FRAC_PI_4 * (1.0 + p);
    const SQRT2: f32 = std::f32::consts::SQRT_2;
    (theta.cos() * SQRT2, theta.sin() * SQRT2)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::VoiceEncoder;
    use crate::limiter::LIMITER_CEILING_LINEAR;
    use std::f32::consts::TAU;

    fn make_opus_packet(freq: f32) -> Bytes {
        let mut enc = VoiceEncoder::new(40_000).unwrap();
        let pcm: Vec<f32> = (0..960)
            .map(|i| (TAU * freq * i as f32 / 48_000.0).sin() * 0.35)
            .collect();
        let mut buf = [0u8; 512];
        let n = enc.encode(&pcm, &mut buf).unwrap();
        Bytes::copy_from_slice(&buf[..n])
    }

    #[test]
    fn spatial_pan_separates_concurrent_speakers_and_smart_ducks_non_priority() {
        let mut mixer = SpatialMixer::new(MixerConfig::default());
        let p1 = make_opus_packet(350.0);
        let p2 = make_opus_packet(650.0);

        // Mark session 1 as priority speaker
        mixer.set_server_priority(1, true);

        let mut stereo = [0.0f32; FRAME_SAMPLES_20MS];
        for k in 0..20u64 {
            mixer.push_voice_packet(1, k * 2, p1.clone(), false);
            mixer.push_voice_packet(2, k * 2, p2.clone(), false);
            mixer.mix_10ms(&mut stereo);
            mixer.mix_10ms(&mut stereo);
        }

        // Verify pan offsets converged near -0.20 and +0.20, and non-priority track was ducked!
        let t1 = &mixer.tracks[&1];
        let t2 = &mixer.tracks[&2];
        assert!(t1.current_pan < -0.15, "expected left pan, got {}", t1.current_pan);
        assert!(t2.current_pan > 0.15, "expected right pan, got {}", t2.current_pan);
        assert!(t1.duck_gain > 0.99);
        assert!(t2.duck_gain < 0.55, "expected ~-7dB ducking, got {}", t2.duck_gain);

        // Verify master limiter strictly stays below -1.0 dBTP
        assert!(stereo.iter().all(|s| s.abs() <= LIMITER_CEILING_LINEAR + 1e-6));
    }

    #[test]
    fn mixer_has_pending_work_tracks_active_and_drains_cleanly() {
        let mut mixer = SpatialMixer::new(MixerConfig::default());
        assert!(!mixer.has_pending_work());

        let mut stereo = [0.0f32; FRAME_SAMPLES_20MS];
        mixer.mix_10ms(&mut stereo);
        assert!(stereo.iter().all(|&s| s == 0.0));
        assert!(!mixer.has_pending_work());

        let pkt = make_opus_packet(400.0);
        mixer.push_voice_packet(42, 0, pkt, true);
        assert!(mixer.has_pending_work());

        // Shortly after the 20 ms packet finishes + 200 ms NS/release tail (~35 frames),
        // 100 Hz work stops while keeping the warm track cached for resumption.
        for _ in 0..40 {
            mixer.mix_10ms(&mut stereo);
        }
        assert!(
            !mixer.has_pending_work(),
            "mixer must stop spinning within ~400ms after talkspurt ends"
        );
        assert!(mixer.has_warm_tracks());

        // Pump active audio and drain past idle eviction
        for _ in 0..=SpatialMixer::IDLE_EVICT_TICKS {
            mixer.mix_10ms(&mut stereo);
        }
        assert!(!mixer.has_pending_work());
    }

    #[test]
    fn loopback_plays_when_self_deaf_and_bypasses_pan() {
        let cfg = MixerConfig {
            self_deaf: true,
            ..MixerConfig::default()
        };
        let mut mixer = SpatialMixer::new(cfg);
        let p_loop = make_opus_packet(440.0);
        let p_other = make_opus_packet(660.0);

        let mut stereo = [0.0f32; FRAME_SAMPLES_20MS];
        let mut loop_energy = 0.0f32;
        let mut pan_diff = 0.0f32;

        // First test while self_deaf=true: only loopback should be audible and dead-center (L == R).
        for k in 0..10u64 {
            mixer.push_voice_packet(LOOPBACK_SESSION_ID, k * 2, p_loop.clone(), false);
            mixer.push_voice_packet(7, k * 2, p_other.clone(), false);
            mixer.mix_10ms(&mut stereo);
            for frame in stereo.as_chunks::<2>().0 {
                loop_energy += frame[0] * frame[0] + frame[1] * frame[1];
                pan_diff = pan_diff.max((frame[0] - frame[1]).abs());
            }
            mixer.mix_10ms(&mut stereo);
        }

        assert!(loop_energy > 0.01, "expected loopback audio even when self_deaf=true");
        assert!(pan_diff < 1e-5, "expected zero L/R pan offset for loopback, got {pan_diff}");

        // Next disable self_deaf and verify loopback keeps zero pan even alongside another speaker.
        mixer.update_config(MixerConfig::default());
        for k in 10..20u64 {
            mixer.push_voice_packet(LOOPBACK_SESSION_ID, k * 2, p_loop.clone(), false);
            mixer.push_voice_packet(7, k * 2, p_other.clone(), false);
            mixer.mix_10ms(&mut stereo);
            mixer.mix_10ms(&mut stereo);
        }
        assert!(mixer.tracks[&LOOPBACK_SESSION_ID].current_pan.abs() < 1e-6);
    }

    #[test]
    fn self_tx_ducking_attenuates_remote_speakers_smoothly() {
        let cfg = MixerConfig {
            tx_ducking_db: 9.0,
            ..MixerConfig::default()
        };
        let mut mixer = SpatialMixer::new(cfg);
        let p = make_opus_packet(440.0);

        mixer.set_self_tx_active(true);
        let mut stereo = [0.0f32; FRAME_SAMPLES_20MS];
        for k in 0..16u64 {
            mixer.push_voice_packet(5, k * 2, p.clone(), false);
            mixer.mix_10ms(&mut stereo);
            mixer.mix_10ms(&mut stereo);
        }
        let ducked = mixer.tracks[&5].duck_gain;
        assert!(ducked < 0.45, "expected ~-9dB ducking (~0.355), got {ducked}");

        mixer.set_self_tx_active(false);
        for k in 16..60u64 {
            mixer.push_voice_packet(5, k * 2, p.clone(), false);
            mixer.mix_10ms(&mut stereo);
            mixer.mix_10ms(&mut stereo);
        }
        let released = mixer.tracks[&5].duck_gain;
        assert!(released > 0.85, "expected ducking release toward 1.0, got {released}");
    }

    #[test]
    fn self_tx_ducking_accepts_negative_or_positive_db_config() {
        let cfg = MixerConfig {
            tx_ducking_db: -10.0,
            ..MixerConfig::default()
        };
        let mut mixer = SpatialMixer::new(cfg);
        let p = make_opus_packet(440.0);

        mixer.set_self_tx_active(true);
        let mut stereo = [0.0f32; FRAME_SAMPLES_20MS];
        for k in 0..16u64 {
            mixer.push_voice_packet(6, k * 2, p.clone(), false);
            mixer.mix_10ms(&mut stereo);
            mixer.mix_10ms(&mut stereo);
        }
        let ducked = mixer.tracks[&6].duck_gain;
        assert!(ducked < 0.42, "expected ~-10dB ducking (~0.316), got {ducked}");
    }

    #[test]
    fn whisper_packet_sets_is_whispering_telemetry() {
        let mut mixer = SpatialMixer::new(MixerConfig::default());
        let p = make_opus_packet(440.0);
        let mut stereo = [0.0f32; FRAME_SAMPLES_20MS];

        for k in 0..8u64 {
            mixer.push_voice_packet_with_target(12, k * 2, p.clone(), false, 1);
            mixer.mix_10ms(&mut stereo);
            mixer.mix_10ms(&mut stereo);
        }
        let mut tele = Vec::new();
        mixer.collect_telemetry(&mut tele);
        let u12 = tele.iter().find(|t| t.session_id == 12).expect("track 12");
        assert!(u12.is_speaking);
        assert!(u12.is_whispering);

        for k in 8..16u64 {
            mixer.push_voice_packet_with_target(12, k * 2, p.clone(), false, 0);
            mixer.mix_10ms(&mut stereo);
            mixer.mix_10ms(&mut stereo);
        }
        mixer.collect_telemetry(&mut tele);
        let u12_normal = tele.iter().find(|t| t.session_id == 12).expect("track 12");
        assert!(u12_normal.is_speaking);
        assert!(!u12_normal.is_whispering);
    }

    #[test]
    fn self_deaf_bypasses_remote_user_dsp_while_clearing_speaking() {
        let mut mixer = SpatialMixer::new(MixerConfig {
            self_deaf: true,
            ..MixerConfig::default()
        });
        let p = make_opus_packet(440.0);
        let mut stereo = [0.0f32; FRAME_SAMPLES_20MS];
        for k in 0..4u64 {
            mixer.push_voice_packet(42, k * 2, p.clone(), false);
            mixer.mix_10ms(&mut stereo);
            mixer.mix_10ms(&mut stereo);
        }
        assert!(stereo.iter().all(|&s| s == 0.0));
        let mut tele = Vec::new();
        mixer.collect_telemetry(&mut tele);
        if let Some(u42) = tele.iter().find(|t| t.session_id == 42) {
            assert!(!u42.is_speaking);
        }
    }

    #[test]
    fn opus_decoder_guardrail_caps_non_priority_when_over_four_speakers() {
        let cfg = MixerConfig {
            opus_decoder: OpusDecoderConfig {
                enhance_mode: OpusDecoderEnhanceMode::NoLace,
                osce_bwe: true,
            },
            ..MixerConfig::default()
        };
        let mut mixer = SpatialMixer::new(cfg);
        mixer.set_server_priority(1, true);
        let p = make_opus_packet(380.0);
        let mut stereo = [0.0f32; FRAME_SAMPLES_20MS];

        // 5 active remote speakers (>4): priority speaker keeps NoLace (complexity 7),
        // non-priority speakers step down to DeepPlc (complexity 5).
        for k in 0..4u64 {
            for sid in 1..=5u32 {
                mixer.push_voice_packet(sid, k * 2, p.clone(), false);
            }
            mixer.mix_10ms(&mut stereo);
            mixer.mix_10ms(&mut stereo);
        }
        assert_eq!(mixer.tracks[&1].decoder_complexity(), 7);
        assert_eq!(mixer.tracks[&2].decoder_complexity(), 5);
        assert_eq!(mixer.tracks[&5].decoder_complexity(), 5);
        assert!(mixer.tracks[&2].decoder_osce_bwe());

        // Stop pushing session 5 so it drains past the 200 ms active tail and drops active speakers <= 4
        mixer.push_voice_packet(5, 8, Bytes::new(), true);
        for k in 4..20u64 {
            for sid in 1..=4u32 {
                mixer.push_voice_packet(sid, k * 2, p.clone(), false);
            }
            mixer.mix_10ms(&mut stereo);
            mixer.mix_10ms(&mut stereo);
        }
        assert_eq!(mixer.tracks[&1].decoder_complexity(), 7);
        assert_eq!(
            mixer.tracks[&2].decoder_complexity(),
            7,
            "remaining non-priority tracks should restore NoLace once <=4 speakers remain"
        );
    }
}

