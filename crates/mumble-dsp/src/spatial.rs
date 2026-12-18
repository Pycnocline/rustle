use std::collections::HashMap;
use std::f32::consts::FRAC_PI_4;

use crate::{FRAME_SAMPLES_10MS, FRAME_SAMPLES_20MS, INTERNAL_SAMPLE_RATE};

#[derive(Debug, Clone, Copy)]
struct SeatEntry {
    slot_idx: usize,
    last_active_tick: u64,
}

/// Hysteresis virtual round-table spatial seat allocator.
/// Locks each active speaker to a stable pan position with a 45-second cooldown
/// so speakers stay spatially anchored instead of jumping left/right on every turn.
pub struct SpatialSeatTable {
    seats: HashMap<u32, SeatEntry>,
    tick: u64,
}

impl Default for SpatialSeatTable {
    fn default() -> Self {
        Self::new()
    }
}

impl SpatialSeatTable {
    /// Hold a speaker's virtual seat for 45 seconds (`4500 * 10 ms`) after their last word.
    pub const COOLDOWN_TICKS: u64 = 4_500;
    const SLOT_PANS: [f32; 9] = [-0.42, 0.42, -0.72, 0.72, -0.20, 0.20, 0.0, -0.58, 0.58];

    pub fn new() -> Self {
        Self {
            seats: HashMap::with_capacity(16),
            tick: 0,
        }
    }

    pub fn clear(&mut self) {
        self.seats.clear();
        self.tick = 0;
    }

    pub fn remove_session(&mut self, session_id: u32) {
        self.seats.remove(&session_id);
    }

    /// Advances cooldown time while no speakers are actively transmitting and expires timed-out seats.
    pub fn advance_idle_ticks(&mut self, ticks: u64) {
        if ticks == 0 || self.seats.is_empty() {
            return;
        }
        self.tick = self.tick.saturating_add(ticks);
        let now = self.tick;
        self.seats
            .retain(|_, entry| now.saturating_sub(entry.last_active_tick) <= Self::COOLDOWN_TICKS);
    }

    /// Advances the table by one 10 ms tick, expires timed-out seats, and updates active speakers.
    pub fn update_active_speakers(&mut self, active_sessions: &[u32]) {
        self.tick = self.tick.saturating_add(1);
        let now = self.tick;

        self.seats
            .retain(|_, entry| now.saturating_sub(entry.last_active_tick) <= Self::COOLDOWN_TICKS);

        for &sid in active_sessions {
            if let Some(entry) = self.seats.get_mut(&sid) {
                entry.last_active_tick = now;
            } else {
                // Allocate the lowest free slot_idx for deterministic spread
                let mut used = [false; 9];
                for entry in self.seats.values() {
                    if entry.slot_idx < used.len() {
                        used[entry.slot_idx] = true;
                    }
                }
                let slot = used
                    .iter()
                    .position(|&u| !u)
                    .unwrap_or(self.seats.len() % Self::SLOT_PANS.len());
                self.seats.insert(
                    sid,
                    SeatEntry {
                        slot_idx: slot,
                        last_active_tick: now,
                    },
                );
            }
        }
    }

    /// Returns assigned pan in `[-0.72, +0.72]` (centered `0.0` when only 1 speaker occupies the table).
    pub fn pan_for(&self, session_id: u32) -> f32 {
        if self.seats.len() <= 1 {
            return 0.0;
        }
        self.seats
            .get(&session_id)
            .map(|e| Self::SLOT_PANS[e.slot_idx % Self::SLOT_PANS.len()])
            .unwrap_or(0.0)
    }
}

/// Lightweight per-speaker out-of-head externalizer (Constant-Power Pan + Contralateral ITD
/// `0.2–0.6 ms` + `>1.5 kHz` `-3..-6 dB` Head Shadow shelf). Zero heap allocations.
pub struct SpeakerExternalizer {
    delay_ring: [f32; 32],
    write_idx: usize,
    hs_lp_state: f32,
    lp_alpha: f32,
}

impl Default for SpeakerExternalizer {
    fn default() -> Self {
        Self::new()
    }
}

impl SpeakerExternalizer {
    const MAX_ITD_SAMPLES: f32 = 26.0; // 0.54 ms @ 48 kHz (full pan = 0.54 ms; +/-0.72 = 0.39 ms; +/-0.42 = 0.23 ms)

    pub fn new() -> Self {
        // 1-pole LPF cutoff @ 1500 Hz / 48 kHz for Head Shadow shelf
        let lp_alpha = 1.0 - (-std::f32::consts::TAU * 1_500.0 / INTERNAL_SAMPLE_RATE as f32).exp();
        Self {
            delay_ring: [0.0; 32],
            write_idx: 0,
            hs_lp_state: 0.0,
            lp_alpha,
        }
    }

    pub fn reset(&mut self) {
        self.delay_ring.fill(0.0);
        self.write_idx = 0;
        self.hs_lp_state = 0.0;
    }

    /// Mixes one 10 ms mono frame into `out_stereo` applying smooth pan, gain, ITD, and Head Shadow.
    #[allow(clippy::too_many_arguments)]
    pub fn mix_into_stereo(
        &mut self,
        mono: &[f32; FRAME_SAMPLES_10MS],
        start_pan: f32,
        end_pan: f32,
        start_gain: f32,
        end_gain: f32,
        externalize: bool,
        out_stereo: &mut [f32; FRAME_SAMPLES_20MS],
    ) {
        let inv_n = 1.0 / FRAME_SAMPLES_10MS as f32;
        for (i, &sample_raw) in mono.iter().enumerate() {
            let sample = if sample_raw.is_finite() { sample_raw } else { 0.0 };
            let t = (i + 1) as f32 * inv_n;
            let pan = (start_pan + (end_pan - start_pan) * t).clamp(-1.0, 1.0);
            let gain = start_gain + (end_gain - start_gain) * t;
            let s = sample * gain;

            // Push dry sample into ITD ring buffer
            let w = self.write_idx;
            self.delay_ring[w] = sample;
            self.write_idx = (w + 1) & 31;

            if !externalize || pan.abs() <= 0.01 {
                let (gl, gr) = constant_power_pan_gains(pan);
                out_stereo[i * 2] += s * gl;
                out_stereo[i * 2 + 1] += s * gr;
                continue;
            }

            let abs_pan = pan.abs();
            // Contralateral delay 0..26 samples (0.0..0.54 ms) with linear fractional interpolation
            let delay_samples = abs_pan * Self::MAX_ITD_SAMPLES;
            let d_floor = delay_samples.floor() as usize;
            let frac = delay_samples - d_floor as f32;
            let idx0 = (w.wrapping_sub(d_floor)) & 31;
            let idx1 = (idx0.wrapping_sub(1)) & 31;
            let delayed_raw = self.delay_ring[idx0] * (1.0 - frac) + self.delay_ring[idx1] * frac;

            // Head Shadow: gentle >1.5 kHz high-shelf attenuation (-2.3 dB @ 0.42, -4.0 dB @ 0.72, -5.5 dB @ 1.0)
            self.hs_lp_state += self.lp_alpha * (delayed_raw - self.hs_lp_state);
            let hs_linear = 10.0f32.powf(-(abs_pan * 5.5) / 20.0);
            let hi = delayed_raw - self.hs_lp_state;
            let contra = (self.hs_lp_state + hi * hs_linear) * gain;

            let (gl, gr) = constant_power_pan_gains(pan);
            if pan < 0.0 {
                // Sound on the left: left ear ipsilateral, right ear contralateral (ITD + Head Shadow)
                out_stereo[i * 2] += s * gl;
                out_stereo[i * 2 + 1] += contra * gr;
            } else {
                // Sound on the right: right ear ipsilateral, left ear contralateral (ITD + Head Shadow)
                out_stereo[i * 2] += contra * gl;
                out_stereo[i * 2 + 1] += s * gr;
            }
        }
    }
}

/// Constant-power stereo pan normalized to `1.0` per channel at `pan = 0.0`.
#[inline]
pub fn constant_power_pan_gains(pan: f32) -> (f32, f32) {
    let p = pan.clamp(-1.0, 1.0);
    let theta = FRAC_PI_4 * (1.0 + p);
    const SQRT2: f32 = std::f32::consts::SQRT_2;
    (theta.cos() * SQRT2, theta.sin() * SQRT2)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    #[test]
    fn externalizer_introduces_contralateral_delay_and_head_shadow_rolloff() {
        let mut ext = SpeakerExternalizer::new();
        let mut out = [0.0f32; FRAME_SAMPLES_20MS];
        // Feed a bright 4 kHz tone panned hard right (+0.72)
        let mut mono = [0.0f32; FRAME_SAMPLES_10MS];
        for (i, s) in mono.iter_mut().enumerate() {
            *s = (TAU * 4_000.0 * i as f32 / 48_000.0).sin() * 0.4;
        }
        ext.mix_into_stereo(&mono, 0.72, 0.72, 1.0, 1.0, true, &mut out);
        out.fill(0.0);
        ext.mix_into_stereo(&mono, 0.72, 0.72, 1.0, 1.0, true, &mut out);

        // Right ear (ipsilateral) should be noticeably brighter/louder than left ear (contralateral),
        // AND more attenuated relative to ILD-only because of Head Shadow -4 dB shelf above 1.5 kHz!
        let mut l_sq = 0.0f32;
        let mut r_sq = 0.0f32;
        for frame in out.as_chunks::<2>().0 {
            l_sq += frame[0] * frame[0];
            r_sq += frame[1] * frame[1];
        }
        let l_rms = (l_sq / FRAME_SAMPLES_10MS as f32).sqrt();
        let r_rms = (r_sq / FRAME_SAMPLES_10MS as f32).sqrt();
        let ratio = l_rms / r_rms;
        // Pure ILD ratio at pan=0.72 is cos(pi/4*1.72)/sin(pi/4*1.72) = 0.223; with -4dB head shadow it drops further (< 0.16)
        assert!(
            ratio < 0.17,
            "expected Head Shadow + ILD attenuation on contralateral 4kHz, ratio={ratio}"
        );

        // Test ITD delay via impulse peak position
        let mut imp_ext = SpeakerExternalizer::new();
        let mut imp_in = [0.0f32; FRAME_SAMPLES_10MS];
        imp_in[50] = 1.0;
        let mut imp_out = [0.0f32; FRAME_SAMPLES_20MS];
        imp_ext.mix_into_stereo(&imp_in, -0.72, -0.72, 1.0, 1.0, true, &mut imp_out);
        let l_peak_idx = (0..FRAME_SAMPLES_10MS)
            .max_by(|&a, &b| imp_out[a * 2].abs().total_cmp(&imp_out[b * 2].abs()))
            .unwrap();
        let r_peak_idx = (0..FRAME_SAMPLES_10MS)
            .max_by(|&a, &b| imp_out[a * 2 + 1].abs().total_cmp(&imp_out[b * 2 + 1].abs()))
            .unwrap();
        assert_eq!(l_peak_idx, 50);
        // Contralateral right ear delayed by round(0.72 * 26) ~= 19 samples (~0.40 ms)
        assert!(
            (68..=70).contains(&r_peak_idx),
            "expected ~19 sample ITD delay on right ear, got {r_peak_idx}"
        );
    }

    #[test]
    fn hysteresis_seat_table_keeps_speaker_seat_during_cooldown() {
        let mut table = SpatialSeatTable::new();
        table.update_active_speakers(&[10, 20]);
        let pan10 = table.pan_for(10);
        let pan20 = table.pan_for(20);
        assert_ne!(pan10, pan20);

        // Speaker 10 stops talking for 10 seconds while 20 keeps talking -> seat 10 stays anchored!
        for _ in 0..1_000 {
            table.update_active_speakers(&[20]);
        }
        table.update_active_speakers(&[10]);
        assert_eq!(table.pan_for(10), pan10);
        assert_eq!(table.pan_for(20), pan20);

        // After 46 seconds silent, seat 10 expires and solo speaker 20 gracefully centers to 0.0!
        for _ in 0..4_600 {
            table.update_active_speakers(&[20]);
        }
        assert_eq!(table.pan_for(20), 0.0);
    }
}
