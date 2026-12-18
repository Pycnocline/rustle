use std::collections::HashMap;
use std::time::Duration;

use bytes::Bytes;

use crate::automixer::DuganAutomixer;
use crate::codec::OpusDecoderConfig;
use crate::comfort_noise::{ComfortAmbience, ComfortAmbienceMode};
use crate::deesser::DeEsserMode;
use crate::denoise::DeepFilterStrength;
use crate::eq::{RxEqPreset, StereoVoiceEq};
use crate::gated_lufs::AutoLevelConfig;
use crate::limiter::LookaheadSoftLimiter;
use crate::rx_track::{RxTrackTelemetry, RxUserTrack, UserRxNsOverride, UserRxPrefs};
use crate::spatial::{MAX_SPATIAL_ANGLE_DEG, SpatialConfig, SpatialSeatTable};
use crate::{FRAME_SAMPLES_10MS, FRAME_SAMPLES_20MS, INTERNAL_SAMPLE_RATE};

pub const LOOPBACK_SESSION_ID: u32 = u32::MAX;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MixerConfig {
    pub master_volume: f32,
    pub auto_level: AutoLevelConfig,
    /// Global RX DeepFilterNet3 denoise + dereverb level (per-user can override).
    pub rx_denoise_strength: DeepFilterStrength,
    /// WebRTC NetEQ-inspired pitch-preserving WSOLA adaptive time-scaling.
    pub neteq_time_scale_enabled: bool,
    /// Per-user 5–8 kHz dynamic vocal De-Esser.
    pub deesser_mode: DeEsserMode,
    /// Lightweight out-of-head externalization (700 Hz head diffraction + Woodworth ITD + front ER + smart seat table).
    pub spatial: SpatialConfig,
    /// Dan Dugan Gain-Sharing Automixer (unity-sum gain distribution across active talkers).
    pub dugan_automixer_enabled: bool,
    /// Dynamic 2–4 kHz sidechain spectral unmasking for close-panned overlapping talkers.
    pub spectral_unmasking_enabled: bool,
    /// Unified subtle pink comfort noise + 10–20 ms micro early reflections.
    pub comfort_ambience: ComfortAmbienceMode,
    /// Priority-speaker bias / max non-priority attenuation in dB (6.0..=8.0 dB typical).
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
            rx_denoise_strength: DeepFilterStrength::Off,
            neteq_time_scale_enabled: true,
            deesser_mode: DeEsserMode::Gentle,
            spatial: SpatialConfig::default(),
            dugan_automixer_enabled: true,
            spectral_unmasking_enabled: true,
            comfort_ambience: ComfortAmbienceMode::Subtle,
            ducking_db: 7.0,
            tx_ducking_db: 0.0,
            limiter_ceiling_dbtp: -1.0,
            eq_preset: RxEqPreset::Flat,
            self_deaf: false,
            opus_decoder: OpusDecoderConfig::default(),
        }
    }
}

struct RenderedTrack {
    sid: u32,
    is_priority: bool,
    mono: [f32; FRAME_SAMPLES_10MS],
}

/// Multi-user RX spatial & broadcast mixer:
/// - Unlimited concurrent speakers running full Opus 1.6.1 OSCE/BWE (zero overload downgrade!)
/// - Per-user NetEQ WSOLA + Lazy Global/Per-User DeepFilterNet3 + Gated LUFS + 5–8 kHz De-Esser
/// - Center-Outward Smart Seat Table + 700 Hz Crossover Externalizer (Woodworth ITD + Front ER)
/// - Dan Dugan Gain-Sharing Automixer + 2–4 kHz Dynamic Spectral Unmasking
/// - Unified Pink Comfort Noise + 10–20 ms Micro Room Early Reflections
pub struct SpatialMixer {
    config: MixerConfig,
    self_tx_active: bool,
    tracks: HashMap<u32, RxUserTrack>,
    prefs: HashMap<u32, UserRxPrefs>,
    server_priorities: HashMap<u32, bool>,
    seat_table: SpatialSeatTable,
    comfort: ComfortAmbience,
    eq: StereoVoiceEq,
    master_limiter: LookaheadSoftLimiter,

    rendered_scratch: Vec<RenderedTrack>,
    active_remote_sids: Vec<u32>,
    dugan_energies_scratch: Vec<f32>,
    dugan_prio_scratch: Vec<bool>,
    dugan_gains_scratch: Vec<f32>,
    stale_sessions_scratch: Vec<u32>,
    tail_ticks_remaining: u8,
    last_activity_at: Option<std::time::Instant>,
}

impl SpatialMixer {
    const IDLE_EVICT_TICKS: u32 = 3000; // 30 seconds at 10 ms per tick
    const IDLE_EVICT_DURATION: Duration = Duration::from_secs(30);
    /// Smooth pan slew (~350 ms silky glide per 10 ms tick).
    const PAN_SLEW_ALPHA: f32 = 0.028;
    /// Fast automix / ducking attack (~15 ms -> alpha ~ 0.49 per 10 ms tick).
    const DUCK_ATTACK_ALPHA: f32 = 0.49;
    /// Smooth automix / ducking release (~220 ms -> alpha ~ 0.045 per 10 ms tick).
    const DUCK_RELEASE_ALPHA: f32 = 0.045;

    pub fn new(config: MixerConfig) -> Self {
        let mut master_limiter = LookaheadSoftLimiter::new(INTERNAL_SAMPLE_RATE, 2);
        master_limiter.set_ceiling_dbtp(config.limiter_ceiling_dbtp);
        let spatial_cfg = config.spatial.sanitized();
        Self {
            config: MixerConfig {
                spatial: spatial_cfg,
                ..config
            },
            self_tx_active: false,
            tracks: HashMap::with_capacity(32),
            prefs: HashMap::with_capacity(64),
            server_priorities: HashMap::with_capacity(64),
            seat_table: SpatialSeatTable::with_config(spatial_cfg),
            comfort: ComfortAmbience::new(config.comfort_ambience),
            eq: StereoVoiceEq::new(config.eq_preset),
            master_limiter,
            rendered_scratch: Vec::with_capacity(32),
            active_remote_sids: Vec::with_capacity(32),
            dugan_energies_scratch: Vec::with_capacity(32),
            dugan_prio_scratch: Vec::with_capacity(32),
            dugan_gains_scratch: Vec::with_capacity(32),
            stale_sessions_scratch: Vec::with_capacity(16),
            tail_ticks_remaining: 0,
            last_activity_at: None,
        }
    }

    pub fn set_channel_roster(&mut self, sessions: &[u32]) {
        self.seat_table.set_channel_roster(sessions);
    }

    pub fn has_pending_work(&self) -> bool {
        (!self.config.self_deaf
            && (self.tail_ticks_remaining > 0 || self.comfort.is_active()))
            || self.tracks.values().any(RxUserTrack::has_pending_audio)
    }

    pub fn has_warm_tracks(&self) -> bool {
        !self.tracks.is_empty()
    }

    fn sync_idle_seat_clock(&mut self, now: std::time::Instant) {
        if let Some(prev) = self.last_activity_at {
            let ticks = (now.saturating_duration_since(prev).as_millis() / 10) as u64;
            if ticks > 0 {
                self.seat_table.advance_idle_ticks(ticks);
                self.last_activity_at = Some(now);
            }
        }
    }

    pub fn sweep_idle_tracks(&mut self) {
        if !self.has_pending_work() {
            self.sync_idle_seat_clock(std::time::Instant::now());
        }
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
        let next_spatial = config.spatial.sanitized();
        let auto_changed = self.config.auto_level != config.auto_level;
        let dec_changed = self.config.opus_decoder != config.opus_decoder;
        let opt_changed = self.config.rx_denoise_strength != config.rx_denoise_strength
            || self.config.neteq_time_scale_enabled != config.neteq_time_scale_enabled
            || self.config.deesser_mode != config.deesser_mode;
        if self.config.comfort_ambience != config.comfort_ambience {
            self.comfort.set_mode(config.comfort_ambience);
        }
        if config.self_deaf {
            self.comfort.reset();
            self.tail_ticks_remaining = 0;
            for (&sid, track) in self.tracks.iter_mut() {
                if sid != LOOPBACK_SESSION_ID {
                    track.discard_10ms_deaf();
                }
            }
        }
        self.seat_table.set_config(next_spatial);
        if !next_spatial.enabled {
            for track in self.tracks.values_mut() {
                track.current_pan = 0.0;
                track.externalizer.reset();
            }
        }
        self.config = MixerConfig {
            spatial: next_spatial,
            ..config
        };
        self.eq.set_preset(config.eq_preset);
        self.master_limiter.set_ceiling_dbtp(config.limiter_ceiling_dbtp);
        if auto_changed || dec_changed || opt_changed {
            for (&sid, track) in self.tracks.iter_mut() {
                if auto_changed {
                    let p = self.prefs.get(&sid).copied().unwrap_or_default();
                    track.apply_prefs(p, config.auto_level);
                }
                if dec_changed {
                    track.set_decoder_config(config.opus_decoder);
                }
                if opt_changed && sid != LOOPBACK_SESSION_ID {
                    track.set_global_audio_options(
                        config.rx_denoise_strength,
                        config.neteq_time_scale_enabled,
                        config.deesser_mode,
                    );
                }
            }
        }
    }

    pub fn set_user_prefs(&mut self, session_id: u32, prefs: UserRxPrefs) {
        self.prefs.insert(session_id, prefs);
        self.seat_table.set_override(session_id, prefs.spatial_seat);
        let eff_prio = self.server_priorities.get(&session_id).copied().unwrap_or(false)
            || prefs.local_priority;
        self.seat_table.set_priority(session_id, eff_prio);
        if let Some(track) = self.tracks.get_mut(&session_id) {
            track.apply_prefs(prefs, self.config.auto_level);
        }
    }

    pub fn get_user_prefs(&self, session_id: u32) -> UserRxPrefs {
        self.prefs.get(&session_id).copied().unwrap_or_default()
    }

    pub fn set_server_priority(&mut self, session_id: u32, priority: bool) {
        self.server_priorities.insert(session_id, priority);
        let eff_prio =
            priority || self.prefs.get(&session_id).is_some_and(|p| p.local_priority);
        self.seat_table.set_priority(session_id, eff_prio);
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
        self.seat_table.remove_session(session_id);
    }

    pub fn clear_all(&mut self) {
        self.tracks.clear();
        self.prefs.clear();
        self.server_priorities.clear();
        self.seat_table.clear();
        self.comfort.reset();
        self.tail_ticks_remaining = 0;
        self.self_tx_active = false;
        self.master_limiter.reset();
        self.last_activity_at = None;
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
        if !self.has_pending_work() {
            self.sync_idle_seat_clock(std::time::Instant::now());
        }
        if let Some(track) = self.tracks.get_mut(&session_id) {
            track.push_packet_with_target_and_gain(seq, payload, is_last, target, listener_gain);
            return;
        }

        let is_loopback = session_id == LOOPBACK_SESSION_ID;
        let prefs = self.prefs.get(&session_id).copied().unwrap_or_else(|| {
            if is_loopback {
                UserRxPrefs {
                    gated_lufs_enabled: false,
                    ns_mode: UserRxNsOverride::Off,
                    ..UserRxPrefs::default()
                }
            } else {
                UserRxPrefs::default()
            }
        });
        if let Ok(mut track) = RxUserTrack::new(session_id, prefs, self.config.auto_level) {
            track.set_decoder_config(self.config.opus_decoder);
            if !is_loopback {
                track.set_global_audio_options(
                    self.config.rx_denoise_strength,
                    self.config.neteq_time_scale_enabled,
                    self.config.deesser_mode,
                );
            } else {
                track.set_global_audio_options(
                    DeepFilterStrength::Off,
                    false,
                    DeEsserMode::Off,
                );
            }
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
        self.active_remote_sids.clear();
        self.stale_sessions_scratch.clear();

        // 1. Render every track cleanly (no >4 speaker OSCE fallback!)
        let mut loopback_rendered: Option<[f32; FRAME_SAMPLES_10MS]> = None;
        for (&sid, track) in self.tracks.iter_mut() {
            let mut mono = [0.0f32; FRAME_SAMPLES_10MS];
            let active = if self.config.self_deaf && sid != LOOPBACK_SESSION_ID {
                track.discard_10ms_deaf()
            } else {
                track.set_decoder_config(self.config.opus_decoder);
                track.render_10ms(&mut mono)
            };
            if !active
                && (track.total_idle_ticks >= Self::IDLE_EVICT_TICKS
                    || track.is_idle_for(Self::IDLE_EVICT_DURATION))
            {
                self.stale_sessions_scratch.push(sid);
            }
            if active {
                if sid == LOOPBACK_SESSION_ID {
                    loopback_rendered = Some(mono);
                } else if !self.config.self_deaf {
                    self.active_remote_sids.push(sid);
                    self.rendered_scratch.push(RenderedTrack {
                        sid,
                        is_priority: track.is_priority(),
                        mono,
                    });
                }
            }
        }

        for sid in self.stale_sessions_scratch.drain(..) {
            self.tracks.remove(&sid);
        }

        let has_remote_audible = !self.rendered_scratch.is_empty();
        let has_audible = has_remote_audible || loopback_rendered.is_some();

        // Update 45-second Hysteresis spatial seat table deterministically
        self.active_remote_sids.sort_unstable();
        self.seat_table
            .update_active_speakers(&self.active_remote_sids);

        if !has_audible && !self.comfort.is_active() {
            if self.tail_ticks_remaining > 0 {
                self.tail_ticks_remaining -= 1;
                self.master_limiter
                    .process_stereo_interleaved_in_place(out_stereo);
            }
            return;
        }
        if has_audible {
            self.tail_ticks_remaining = 4;
        }

        // 2. Dan Dugan Gain-Sharing Automixer OR Legacy Priority Smart Ducking
        self.dugan_energies_scratch.clear();
        self.dugan_prio_scratch.clear();
        let mut primary_idx: Option<usize> = None;
        let mut best_score: (bool, u32, u32) = (false, 0, 0);

        for (idx, rt) in self.rendered_scratch.iter().enumerate() {
            let energy = self
                .tracks
                .get(&rt.sid)
                .map(|t| t.smoothed_rms)
                .unwrap_or(0.0);
            let streak = self
                .tracks
                .get(&rt.sid)
                .map(|t| t.speech_streak_ticks)
                .unwrap_or(0);
            self.dugan_energies_scratch.push(energy);
            self.dugan_prio_scratch.push(rt.is_priority);

            let energy_q = (energy * 10_000.0) as u32;
            let score = (rt.is_priority, streak, energy_q);
            if primary_idx.is_none() || score > best_score {
                best_score = score;
                primary_idx = Some(idx);
            }
        }

        if self.config.dugan_automixer_enabled {
            DuganAutomixer::compute_gains(
                &self.dugan_energies_scratch,
                &self.dugan_prio_scratch,
                self.config.ducking_db,
                &mut self.dugan_gains_scratch,
            );
        } else {
            let any_prio = self.dugan_prio_scratch.iter().any(|&p| p);
            let duck = 10.0f32.powf(-self.config.ducking_db.clamp(0.0, 18.0) / 20.0);
            self.dugan_gains_scratch.clear();
            for &is_prio in &self.dugan_prio_scratch {
                self.dugan_gains_scratch
                    .push(if any_prio && !is_prio { duck } else { 1.0 });
            }
        }

        // 3. Dynamic 2-4 kHz Spectral Unmasking for overlapping close-panned remote speakers
        let mut primary_presence_rms = 0.0f32;
        let mut primary_pan = 0.0f32;
        if let Some(p_idx) = primary_idx {
            let p_sid = self.rendered_scratch[p_idx].sid;
            primary_pan = if self.config.spatial.enabled {
                self.seat_table.pan_for(p_sid)
            } else {
                0.0
            };
            if let Some(track) = self.tracks.get_mut(&p_sid) {
                track
                    .unmasker
                    .analyze_and_release_10ms(&self.rendered_scratch[p_idx].mono);
                primary_presence_rms = track.unmasker.smoothed_presence_rms();
            }
        }

        if self.config.spectral_unmasking_enabled && self.rendered_scratch.len() >= 2 {
            for (idx, rt) in self.rendered_scratch.iter_mut().enumerate() {
                if Some(idx) == primary_idx {
                    continue;
                }
                let pan_i = if self.config.spatial.enabled {
                    self.seat_table.pan_for(rt.sid)
                } else {
                    0.0
                };
                if let Some(track) = self.tracks.get_mut(&rt.sid) {
                    if (pan_i - primary_pan).abs() <= 0.45 {
                        track
                            .unmasker
                            .apply_unmask_dip_10ms(&mut rt.mono, primary_presence_rms);
                    } else {
                        track.unmasker.analyze_and_release_10ms(&rt.mono);
                    }
                }
            }
        } else {
            for (idx, rt) in self.rendered_scratch.iter().enumerate() {
                if Some(idx) == primary_idx {
                    continue;
                }
                if let Some(track) = self.tracks.get_mut(&rt.sid) {
                    track.unmasker.analyze_and_release_10ms(&rt.mono);
                }
            }
        }

        // 4. Spatial Externalization (ITD + Head Shadow) & Gain Slewing into Stereo Bus
        let tx_duck_db = self.config.tx_ducking_db.abs();
        let self_tx_duck = if self.self_tx_active && tx_duck_db > 0.1 {
            10.0f32.powf(-tx_duck_db.clamp(0.0, 18.0) / 20.0)
        } else {
            1.0
        };

        for (idx, rt) in self.rendered_scratch.iter().enumerate() {
            let Some(track) = self.tracks.get_mut(&rt.sid) else {
                continue;
            };
            let target_pan = if self.config.spatial.enabled {
                self.seat_table.pan_for(rt.sid)
            } else {
                0.0
            };
            let start_pan = track.current_pan;
            let end_pan = start_pan + (target_pan - start_pan) * Self::PAN_SLEW_ALPHA;
            track.current_pan = end_pan;

            let dugan_target = self.dugan_gains_scratch[idx] * self_tx_duck;
            let start_gain = track.dugan_gain;
            let alpha = if dugan_target < start_gain {
                Self::DUCK_ATTACK_ALPHA
            } else {
                Self::DUCK_RELEASE_ALPHA
            };
            let end_gain = start_gain + (dugan_target - start_gain) * alpha;
            track.dugan_gain = end_gain;

            track.externalizer.mix_into_stereo(
                &rt.mono,
                start_pan * MAX_SPATIAL_ANGLE_DEG,
                end_pan * MAX_SPATIAL_ANGLE_DEG,
                start_gain,
                end_gain,
                self.config.spatial.enabled,
                self.config.spatial.strength,
                out_stereo,
            );
        }

        // 5. Loopback test track always stays bit-exact centered (L == R) & bypasses automix/ambience
        if let Some(loop_mono) = loopback_rendered {
            if let Some(track) = self.tracks.get_mut(&LOOPBACK_SESSION_ID) {
                track.current_pan = 0.0;
                track.dugan_gain = 1.0;
            }
            for (i, &s) in loop_mono.iter().enumerate() {
                let sample = if s.is_finite() { s } else { 0.0 };
                out_stereo[i * 2] += sample;
                out_stereo[i * 2 + 1] += sample;
            }
        }

        // 6. Unified Comfort Noise + 10-20 ms Micro Room Early Reflections (remote RX only)
        if !self.config.self_deaf && loopback_rendered.is_none() {
            self.comfort
                .process_10ms_in_place(out_stereo, has_remote_audible);
        }
        if has_remote_audible || (!self.config.self_deaf && self.comfort.is_active()) {
            self.last_activity_at = Some(std::time::Instant::now());
        }

        // 7. Master Volume + Master Voice EQ + Master Lookahead Soft Limiter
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::{OpusDecoderEnhanceMode, VoiceEncoder};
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

        mixer.set_server_priority(1, true);

        let mut stereo = [0.0f32; FRAME_SAMPLES_20MS];
        for k in 0..50u64 {
            mixer.push_voice_packet(1, k * 2, p1.clone(), false);
            mixer.push_voice_packet(2, k * 2, p2.clone(), false);
            mixer.mix_10ms(&mut stereo);
            mixer.mix_10ms(&mut stereo);
        }

        let t1 = &mixer.tracks[&1];
        let t2 = &mixer.tracks[&2];
        assert!(t1.current_pan.abs() < 0.05, "expected priority speaker centered (~0°), got {}", t1.current_pan);
        assert!(
            t2.current_pan > 0.20 && t2.current_pan < 0.45,
            "expected gentle right peer (~+22° / 60° = +0.367), got {}",
            t2.current_pan
        );
        assert!(t1.dugan_gain > 0.70, "priority speaker keeps strong gain, got {}", t1.dugan_gain);
        assert!(t2.dugan_gain < 0.45, "non-priority attenuated cleanly, got {}", t2.dugan_gain);
        assert!(stereo.iter().all(|s| s.abs() <= LIMITER_CEILING_LINEAR + 1e-6));
    }

    #[test]
    fn two_equal_speakers_glide_to_symmetric_gentle_18deg_seats() {
        let mut mixer = SpatialMixer::new(MixerConfig::default());
        let p1 = make_opus_packet(350.0);
        let p2 = make_opus_packet(650.0);

        let mut stereo = [0.0f32; FRAME_SAMPLES_20MS];
        for k in 0..50u64 {
            mixer.push_voice_packet(10, k * 2, p1.clone(), false);
            mixer.push_voice_packet(20, k * 2, p2.clone(), false);
            mixer.mix_10ms(&mut stereo);
            mixer.mix_10ms(&mut stereo);
        }

        let t10 = &mixer.tracks[&10];
        let t20 = &mixer.tracks[&20];
        assert!(
            t10.current_pan < -0.25 && t10.current_pan > -0.35,
            "expected gentle -18° left (-0.30), got {}",
            t10.current_pan
        );
        assert!(
            t20.current_pan > 0.25 && t20.current_pan < 0.35,
            "expected gentle +18° right (+0.30), got {}",
            t20.current_pan
        );
    }

    #[test]
    fn mixer_has_pending_work_tracks_active_and_drains_cleanly() {
        let mut mixer = SpatialMixer::new(MixerConfig {
            comfort_ambience: ComfortAmbienceMode::Off,
            ..MixerConfig::default()
        });
        assert!(!mixer.has_pending_work());

        let mut stereo = [0.0f32; FRAME_SAMPLES_20MS];
        mixer.mix_10ms(&mut stereo);
        assert!(stereo.iter().all(|&s| s == 0.0));
        assert!(!mixer.has_pending_work());

        let pkt = make_opus_packet(400.0);
        mixer.push_voice_packet(42, 0, pkt, true);
        assert!(mixer.has_pending_work());

        for _ in 0..40 {
            mixer.mix_10ms(&mut stereo);
        }
        assert!(
            !mixer.has_pending_work(),
            "mixer must stop spinning within ~400ms after talkspurt ends when comfort off"
        );
        assert!(mixer.has_warm_tracks());

        for _ in 0..=SpatialMixer::IDLE_EVICT_TICKS {
            mixer.mix_10ms(&mut stereo);
        }
        assert!(!mixer.has_pending_work());
    }

    #[test]
    fn mixer_with_comfort_ambience_bridges_brief_pauses_then_drops_to_zero_idle_cpu() {
        let mut mixer = SpatialMixer::new(MixerConfig::default());
        let mut stereo = [0.0f32; FRAME_SAMPLES_20MS];
        let pkt = make_opus_packet(400.0);
        mixer.push_voice_packet(42, 0, pkt, true);

        // Pump 100 ms: comfort bridge keeps subtle floor active across pauses
        for _ in 0..10 {
            mixer.mix_10ms(&mut stereo);
        }
        assert!(mixer.comfort.is_active());
        assert!(mixer.has_pending_work());

        // Pump ~2.8 seconds silent -> comfort bridge fades to 0 and drops pending work cleanly
        for _ in 0..280 {
            mixer.mix_10ms(&mut stereo);
        }
        assert!(!mixer.comfort.is_active());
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
        let ducked = mixer.tracks[&5].dugan_gain;
        assert!(ducked < 0.45, "expected ~-9dB ducking (~0.355), got {ducked}");

        mixer.set_self_tx_active(false);
        for k in 16..65u64 {
            mixer.push_voice_packet(5, k * 2, p.clone(), false);
            mixer.mix_10ms(&mut stereo);
            mixer.mix_10ms(&mut stereo);
        }
        let released = mixer.tracks[&5].dugan_gain;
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
        let ducked = mixer.tracks[&6].dugan_gain;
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
    fn all_concurrent_speakers_preserve_osce_without_fallback() {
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

        // Even with 6 simultaneous active speakers (>4), ALL tracks retain NoLace (complexity 7) & BWE!
        for k in 0..4u64 {
            for sid in 1..=6u32 {
                mixer.push_voice_packet(sid, k * 2, p.clone(), false);
            }
            mixer.mix_10ms(&mut stereo);
            mixer.mix_10ms(&mut stereo);
        }
        for sid in 1..=6u32 {
            assert_eq!(mixer.tracks[&sid].decoder_complexity(), 7);
            assert!(mixer.tracks[&sid].decoder_osce_bwe());
        }
    }

    #[test]
    fn self_deaf_ignores_active_comfort_in_has_pending_work() {
        let mut mixer = SpatialMixer::new(MixerConfig {
            comfort_ambience: ComfortAmbienceMode::Subtle,
            self_deaf: false,
            ..MixerConfig::default()
        });
        let p = make_opus_packet(440.0);
        mixer.push_voice_packet(5, 0, p, true);
        let mut stereo = [0.0f32; FRAME_SAMPLES_20MS];
        mixer.mix_10ms(&mut stereo);
        mixer.mix_10ms(&mut stereo);
        mixer.mix_10ms(&mut stereo);
        assert!(mixer.has_pending_work());

        mixer.update_config(MixerConfig {
            comfort_ambience: ComfortAmbienceMode::Subtle,
            self_deaf: true,
            ..MixerConfig::default()
        });
        assert!(!mixer.has_pending_work());
    }
}
