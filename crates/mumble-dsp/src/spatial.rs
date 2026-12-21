use std::collections::HashMap;
use std::f32::consts::{FRAC_PI_4, TAU};

use crate::{FRAME_SAMPLES_10MS, FRAME_SAMPLES_20MS, INTERNAL_SAMPLE_RATE};

/// Maximum azimuth angle represented by normalized `spatial_pan` in `[-1.0, 1.0]`.
pub const MAX_SPATIAL_ANGLE_DEG: f32 = 60.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SpatialSeatMode {
    #[default]
    SmartRoundTable,
    ChannelFixed,
    CenterOnly,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SpatialStrength {
    Subtle,
    #[default]
    Balanced,
    Deep,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum UserSpatialSeatOverride {
    #[default]
    Auto,
    Center,
    FrontLeft,
    FrontRight,
    OuterLeft,
    OuterRight,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpatialConfig {
    pub enabled: bool,
    pub seat_mode: SpatialSeatMode,
    pub width_deg: f32,
    pub strength: SpatialStrength,
    pub cooldown_secs: u32,
}

impl Default for SpatialConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            seat_mode: SpatialSeatMode::SmartRoundTable,
            width_deg: 40.0,
            strength: SpatialStrength::Balanced,
            cooldown_secs: 45,
        }
    }
}

impl SpatialConfig {
    pub fn sanitized(mut self) -> Self {
        self.width_deg = if self.width_deg.is_finite() {
            self.width_deg.clamp(15.0, 55.0)
        } else {
            40.0
        };
        self
    }
}

#[derive(Debug, Clone, Copy)]
struct SeatEntry {
    slot_idx: usize,
    last_active_tick: u64,
}

/// Center-outward front-hemisphere virtual round-table spatial seat allocator.
/// - Solo speaker centers at `0°` (`Center`).
/// - 2 equal speakers spread gently to `±18°` (not hard left/right!), keeping Priority at `0°` (`+22°` peer).
/// - Supports `SmartRoundTable` (hysteresis cooldown), `ChannelFixed` (roster-pinned), and `CenterOnly`,
///   plus explicit per-user seat overrides (`Center`, `FrontLeft`, `FrontRight`, `OuterLeft`, `OuterRight`).
pub struct SpatialSeatTable {
    config: SpatialConfig,
    seats: HashMap<u32, SeatEntry>,
    channel_roster: Vec<u32>,
    priorities: HashMap<u32, bool>,
    overrides: HashMap<u32, UserSpatialSeatOverride>,
    tick: u64,
}

impl Default for SpatialSeatTable {
    fn default() -> Self {
        Self::new()
    }
}

impl SpatialSeatTable {
    pub const COOLDOWN_TICKS: u64 = 4_500;

    pub fn new() -> Self {
        Self::with_config(SpatialConfig::default())
    }

    pub fn with_config(cfg: SpatialConfig) -> Self {
        Self {
            config: cfg.sanitized(),
            seats: HashMap::with_capacity(16),
            channel_roster: Vec::with_capacity(32),
            priorities: HashMap::with_capacity(32),
            overrides: HashMap::with_capacity(16),
            tick: 0,
        }
    }

    pub fn set_config(&mut self, cfg: SpatialConfig) {
        self.config = cfg.sanitized();
    }

    pub fn config(&self) -> SpatialConfig {
        self.config
    }

    pub fn clear(&mut self) {
        self.seats.clear();
        self.channel_roster.clear();
        self.priorities.clear();
        self.overrides.clear();
        self.tick = 0;
    }

    pub fn remove_session(&mut self, session_id: u32) {
        self.seats.remove(&session_id);
        self.priorities.remove(&session_id);
        self.overrides.remove(&session_id);
        self.channel_roster.retain(|&s| s != session_id);
    }

    pub fn set_priority(&mut self, session_id: u32, priority: bool) {
        if priority {
            self.priorities.insert(session_id, true);
        } else {
            self.priorities.remove(&session_id);
        }
    }

    pub fn set_override(&mut self, session_id: u32, ov: UserSpatialSeatOverride) {
        if matches!(ov, UserSpatialSeatOverride::Auto) {
            self.overrides.remove(&session_id);
        } else {
            self.overrides.insert(session_id, ov);
            self.seats.remove(&session_id);
        }
    }

    pub fn set_channel_roster(&mut self, sessions: &[u32]) {
        self.channel_roster.clear();
        self.channel_roster.extend_from_slice(sessions);
        self.channel_roster.sort_unstable();
        self.channel_roster.dedup();
        if self.config.seat_mode == SpatialSeatMode::ChannelFixed || self.config.cooldown_secs == 0
        {
            self.seats
                .retain(|sid, _| self.channel_roster.binary_search(sid).is_ok());
        }
    }

    #[inline]
    fn is_priority(&self, session_id: u32) -> bool {
        self.priorities.get(&session_id).copied().unwrap_or(false)
    }

    #[inline]
    fn override_for(&self, session_id: u32) -> UserSpatialSeatOverride {
        self.overrides
            .get(&session_id)
            .copied()
            .unwrap_or(UserSpatialSeatOverride::Auto)
    }

    #[inline]
    fn cooldown_ticks(&self) -> Option<u64> {
        if self.config.cooldown_secs == 0 {
            None
        } else {
            Some(u64::from(self.config.cooldown_secs) * 100)
        }
    }

    fn expire_timed_out_seats(&mut self) {
        if let Some(cd) = self.cooldown_ticks() {
            let now = self.tick;
            self.seats
                .retain(|_, entry| now.saturating_sub(entry.last_active_tick) <= cd);
        }
    }

    /// Advances cooldown time while no speakers are actively transmitting and expires timed-out seats.
    pub fn advance_idle_ticks(&mut self, ticks: u64) {
        if ticks == 0 || self.seats.is_empty() {
            return;
        }
        self.tick = self.tick.saturating_add(ticks);
        self.expire_timed_out_seats();
    }

    /// Advances the table by one 10 ms tick, expires timed-out seats, and updates active speakers.
    pub fn update_active_speakers(&mut self, active_sessions: &[u32]) {
        self.tick = self.tick.saturating_add(1);
        let now = self.tick;

        self.expire_timed_out_seats();
        let overrides = &self.overrides;
        self.seats.retain(|sid, _| {
            matches!(
                overrides.get(sid).copied().unwrap_or(UserSpatialSeatOverride::Auto),
                UserSpatialSeatOverride::Auto
            )
        });

        for &sid in active_sessions {
            if !matches!(self.override_for(sid), UserSpatialSeatOverride::Auto) {
                continue;
            }
            if let Some(entry) = self.seats.get_mut(&sid) {
                entry.last_active_tick = now;
                let cur_slot = entry.slot_idx;
                if self.is_priority(sid) && cur_slot > 0 {
                    let swap_target = self
                        .seats
                        .iter()
                        .filter(|(other_sid, other_e)| {
                            other_e.slot_idx < cur_slot && !self.is_priority(**other_sid)
                        })
                        .min_by_key(|(other_sid, other_e)| (other_e.slot_idx, **other_sid))
                        .map(|(&other_sid, other_e)| (other_sid, other_e.slot_idx));
                    if let Some((other_sid, other_slot)) = swap_target {
                        if let Some(e) = self.seats.get_mut(&sid) {
                            e.slot_idx = other_slot;
                        }
                        if let Some(oe) = self.seats.get_mut(&other_sid) {
                            oe.slot_idx = cur_slot;
                        }
                    }
                }
            } else {
                let mut used = [false; 32];
                for entry in self.seats.values() {
                    if entry.slot_idx < used.len() {
                        used[entry.slot_idx] = true;
                    }
                }
                let free_slot = used
                    .iter()
                    .position(|&u| !u)
                    .unwrap_or(self.seats.len());

                let assigned_slot = if self.is_priority(sid) {
                    let steal = self
                        .seats
                        .iter()
                        .filter(|(other_sid, _)| !self.is_priority(**other_sid))
                        .min_by_key(|(other_sid, entry)| (entry.slot_idx, **other_sid))
                        .map(|(&other_sid, entry)| (other_sid, entry.slot_idx));
                    if let Some((other_sid, other_slot)) = steal
                        && other_slot < free_slot
                    {
                        if let Some(oe) = self.seats.get_mut(&other_sid) {
                            oe.slot_idx = free_slot;
                        }
                        other_slot
                    } else {
                        free_slot
                    }
                } else {
                    free_slot
                };

                self.seats.insert(
                    sid,
                    SeatEntry {
                        slot_idx: assigned_slot,
                        last_active_tick: now,
                    },
                );
            }
        }
    }

    /// Returns assigned azimuth angle in `[-MAX_SPATIAL_ANGLE_DEG, +MAX_SPATIAL_ANGLE_DEG]` (`0.0` centered).
    pub fn azimuth_deg_for(&self, session_id: u32) -> f32 {
        if !self.config.enabled {
            return 0.0;
        }
        let w = self.config.width_deg.clamp(15.0, 55.0);
        match self.override_for(session_id) {
            UserSpatialSeatOverride::Center => return 0.0,
            UserSpatialSeatOverride::FrontLeft => return -0.45 * w,
            UserSpatialSeatOverride::FrontRight => return 0.45 * w,
            UserSpatialSeatOverride::OuterLeft => return -0.95 * w,
            UserSpatialSeatOverride::OuterRight => return 0.95 * w,
            UserSpatialSeatOverride::Auto => {}
        }

        match self.config.seat_mode {
            SpatialSeatMode::CenterOnly => 0.0,
            SpatialSeatMode::ChannelFixed => {
                if !self.channel_roster.is_empty() {
                    if self.channel_roster.binary_search(&session_id).is_err() {
                        return 0.0;
                    }
                    let my_key = (!self.is_priority(session_id), session_id);
                    let mut total = 0usize;
                    let mut rank = 0usize;
                    let mut prio_count = 0usize;
                    for &sid in &self.channel_roster {
                        if !matches!(self.override_for(sid), UserSpatialSeatOverride::Auto) {
                            continue;
                        }
                        total += 1;
                        let prio = self.is_priority(sid);
                        if prio {
                            prio_count += 1;
                        }
                        if (!prio, sid) < my_key {
                            rank += 1;
                        }
                    }
                    front_arc_angle_deg(rank, total, w, total == 2 && prio_count == 1)
                } else {
                    if !self.seats.contains_key(&session_id) {
                        return 0.0;
                    }
                    let my_key = (!self.is_priority(session_id), session_id);
                    let mut total = 0usize;
                    let mut rank = 0usize;
                    let mut prio_count = 0usize;
                    for &sid in self.seats.keys() {
                        if !matches!(self.override_for(sid), UserSpatialSeatOverride::Auto) {
                            continue;
                        }
                        total += 1;
                        let prio = self.is_priority(sid);
                        if prio {
                            prio_count += 1;
                        }
                        if (!prio, sid) < my_key {
                            rank += 1;
                        }
                    }
                    front_arc_angle_deg(rank, total, w, total == 2 && prio_count == 1)
                }
            }
            SpatialSeatMode::SmartRoundTable => {
                let Some(my_entry) = self.seats.get(&session_id) else {
                    return 0.0;
                };
                let my_key = (!self.is_priority(session_id), my_entry.slot_idx, session_id);
                let mut total = 0usize;
                let mut rank = 0usize;
                let mut prio_count = 0usize;
                for (&sid, entry) in &self.seats {
                    if !matches!(self.override_for(sid), UserSpatialSeatOverride::Auto) {
                        continue;
                    }
                    total += 1;
                    let prio = self.is_priority(sid);
                    if prio {
                        prio_count += 1;
                    }
                    if (!prio, entry.slot_idx, sid) < my_key {
                        rank += 1;
                    }
                }
                front_arc_angle_deg(rank, total, w, total == 2 && prio_count == 1)
            }
        }
    }

    /// Returns normalized pan in `[-1.0, +1.0]` (`angle_deg / 60°`, `0.0` centered).
    pub fn pan_for(&self, session_id: u32) -> f32 {
        (self.azimuth_deg_for(session_id) / MAX_SPATIAL_ANGLE_DEG).clamp(-1.0, 1.0)
    }
}

#[inline]
fn front_arc_angle_deg(rank: usize, total: usize, width_deg: f32, single_priority_pair: bool) -> f32 {
    if total <= 1 {
        return 0.0;
    }
    match total {
        2 => {
            if single_priority_pair {
                if rank == 0 {
                    0.0
                } else {
                    0.55 * width_deg
                }
            } else if rank == 0 {
                -0.45 * width_deg
            } else {
                0.45 * width_deg
            }
        }
        3 => match rank {
            0 => 0.0,
            1 => -0.70 * width_deg,
            _ => 0.70 * width_deg,
        },
        4 => match rank {
            0 => -0.33 * width_deg,
            1 => 0.33 * width_deg,
            2 => -0.88 * width_deg,
            _ => 0.88 * width_deg,
        },
        _ => {
            let k = if total % 2 == 1 {
                let mid = total / 2;
                if rank == 0 {
                    mid
                } else if rank % 2 == 1 {
                    mid.saturating_sub(rank.div_ceil(2))
                } else {
                    (mid + rank / 2).min(total - 1)
                }
            } else {
                let right_mid = total / 2;
                if rank.is_multiple_of(2) {
                    (right_mid - 1).saturating_sub(rank / 2)
                } else {
                    (right_mid + rank / 2).min(total - 1)
                }
            };
            -width_deg + 2.0 * width_deg * (k as f32 / (total - 1) as f32)
        }
    }
}

/// Physically grounded out-of-head externalizer:
/// - `700 Hz` Linkwitz-style 1-pole diffraction crossover (low frequencies keep `<= 1.7 dB` ILD so ears never feel pressure/vacuum)
/// - Contralateral Woodworth ITD `(r/c)*(theta + sin(theta))` up to `~0.7 ms`
/// - High-band head shadow (`> 700 Hz`) + subtle near-field table early reflections (`3.8–8.9 ms`, active even at `0°` center)
pub struct SpeakerExternalizer {
    delay_ring: [f32; 64],
    delay_w: usize,
    er_ring: [f32; 512],
    er_w: usize,
    ipsi_lp: f32,
    contra_lp: f32,
    er_lp_l: f32,
    er_lp_r: f32,
    lp_alpha: f32,
}

impl Default for SpeakerExternalizer {
    fn default() -> Self {
        Self::new()
    }
}

impl SpeakerExternalizer {
    const HEAD_LP_HZ: f32 = 700.0;
    const ER_LP_ALPHA: f32 = 0.37; // ~3.5 kHz warm table/room damping

    pub fn new() -> Self {
        let lp_alpha = 1.0 - (-TAU * Self::HEAD_LP_HZ / INTERNAL_SAMPLE_RATE as f32).exp();
        Self {
            delay_ring: [0.0; 64],
            delay_w: 0,
            er_ring: [0.0; 512],
            er_w: 0,
            ipsi_lp: 0.0,
            contra_lp: 0.0,
            er_lp_l: 0.0,
            er_lp_r: 0.0,
            lp_alpha,
        }
    }

    pub fn reset(&mut self) {
        self.delay_ring.fill(0.0);
        self.delay_w = 0;
        self.er_ring.fill(0.0);
        self.er_w = 0;
        self.ipsi_lp = 0.0;
        self.contra_lp = 0.0;
        self.er_lp_l = 0.0;
        self.er_lp_r = 0.0;
    }

    /// Mixes one 10 ms mono frame into `out_stereo` applying smooth angle, gain, 700 Hz head diffraction,
    /// Woodworth ITD, and subtle front near-field early reflections.
    #[allow(clippy::too_many_arguments)]
    pub fn mix_into_stereo(
        &mut self,
        mono: &[f32; FRAME_SAMPLES_10MS],
        start_deg: f32,
        end_deg: f32,
        start_gain: f32,
        end_gain: f32,
        externalize: bool,
        strength: SpatialStrength,
        out_stereo: &mut [f32; FRAME_SAMPLES_20MS],
    ) {
        let (shadow_scale, itd_scale, er_wet) = match strength {
            SpatialStrength::Subtle => (0.65f32, 0.75f32, 0.045f32),
            SpatialStrength::Balanced => (1.0, 1.0, 0.075),
            SpatialStrength::Deep => (1.30, 1.15, 0.115),
        };
        let inv_n = 1.0 / FRAME_SAMPLES_10MS as f32;

        if !externalize {
            for (i, &sample_raw) in mono.iter().enumerate() {
                let sample = if sample_raw.is_finite() { sample_raw } else { 0.0 };
                let t = (i + 1) as f32 * inv_n;
                let gain = start_gain + (end_gain - start_gain) * t;
                let w = self.delay_w;
                let ew = self.er_w;
                self.delay_w = (w + 1) & 63;
                self.er_w = (ew + 1) & 511;
                self.delay_ring[w] = 0.0;
                self.er_ring[ew] = 0.0;
                let s = sample * gain;
                out_stereo[i * 2] += s;
                out_stereo[i * 2 + 1] += s;
            }
            return;
        }

        #[derive(Clone, Copy)]
        struct AngleCoeffs {
            delay_samples: f32,
            ipsi_lo_g: f32,
            contra_lo_g: f32,
            ipsi_hi_g: f32,
            contra_hi_g: f32,
            norm: f32,
            er_w_l: f32,
            er_w_r: f32,
        }

        let eval_angle = |raw_deg: f32| -> AngleCoeffs {
            let angle_deg = raw_deg.clamp(-MAX_SPATIAL_ANGLE_DEG, MAX_SPATIAL_ANGLE_DEG);
            let abs_deg = angle_deg.abs();
            let theta = abs_deg.to_radians();
            let sin_t = theta.sin();
            let abs_norm = abs_deg / MAX_SPATIAL_ANGLE_DEG;
            let delay_samples =
                ((0.0875 / 343.0) * (theta + sin_t) * INTERNAL_SAMPLE_RATE as f32 * itd_scale)
                    .clamp(0.0, 34.0);
            let ipsi_lo_g = 1.0 + 0.08 * sin_t;
            let contra_lo_g = 1.0 - 0.14 * sin_t;
            let ipsi_hi_g = 10.0f32.powf((abs_norm * 0.8 * shadow_scale).min(1.2) / 20.0);
            let contra_hi_g = 10.0f32.powf(-(abs_norm * 5.0 * shadow_scale).min(7.5) / 20.0);
            let norm = (2.0 / (ipsi_lo_g * ipsi_lo_g + contra_lo_g * contra_lo_g)).sqrt();
            let (er_w_l, er_w_r) = if angle_deg < 0.0 {
                (1.0 - 0.15 * abs_norm, 1.0 + 0.30 * abs_norm)
            } else {
                (1.0 + 0.30 * abs_norm, 1.0 - 0.15 * abs_norm)
            };
            AngleCoeffs {
                delay_samples,
                ipsi_lo_g,
                contra_lo_g,
                ipsi_hi_g,
                contra_hi_g,
                norm,
                er_w_l,
                er_w_r,
            }
        };

        let c0 = eval_angle(start_deg);
        let moving = (end_deg - start_deg).abs() >= 1e-4;
        let c1 = if moving { eval_angle(end_deg) } else { c0 };
        let same_side = (start_deg < 0.0) == (end_deg < 0.0);

        for (i, &sample_raw) in mono.iter().enumerate() {
            let sample = if sample_raw.is_finite() { sample_raw } else { 0.0 };
            let t = (i + 1) as f32 * inv_n;
            let gain = start_gain + (end_gain - start_gain) * t;

            let w = self.delay_w;
            let ew = self.er_w;
            self.delay_w = (w + 1) & 63;
            self.er_w = (ew + 1) & 511;

            self.delay_ring[w] = sample;
            self.er_ring[ew] = sample;

            let (delay_samples, ipsi_lo_g, contra_lo_g, ipsi_hi_g, contra_hi_g, norm, er_w_l, er_w_r, is_left) =
                if !moving {
                    (
                        c0.delay_samples,
                        c0.ipsi_lo_g,
                        c0.contra_lo_g,
                        c0.ipsi_hi_g,
                        c0.contra_hi_g,
                        c0.norm,
                        c0.er_w_l,
                        c0.er_w_r,
                        start_deg < 0.0,
                    )
                } else {
                    let angle_deg = start_deg + (end_deg - start_deg) * t;
                    let c = if same_side {
                        AngleCoeffs {
                            delay_samples: c0.delay_samples + (c1.delay_samples - c0.delay_samples) * t,
                            ipsi_lo_g: c0.ipsi_lo_g + (c1.ipsi_lo_g - c0.ipsi_lo_g) * t,
                            contra_lo_g: c0.contra_lo_g + (c1.contra_lo_g - c0.contra_lo_g) * t,
                            ipsi_hi_g: c0.ipsi_hi_g + (c1.ipsi_hi_g - c0.ipsi_hi_g) * t,
                            contra_hi_g: c0.contra_hi_g + (c1.contra_hi_g - c0.contra_hi_g) * t,
                            norm: c0.norm + (c1.norm - c0.norm) * t,
                            er_w_l: c0.er_w_l + (c1.er_w_l - c0.er_w_l) * t,
                            er_w_r: c0.er_w_r + (c1.er_w_r - c0.er_w_r) * t,
                        }
                    } else {
                        eval_angle(angle_deg)
                    };
                    (
                        c.delay_samples,
                        c.ipsi_lo_g,
                        c.contra_lo_g,
                        c.ipsi_hi_g,
                        c.contra_hi_g,
                        c.norm,
                        c.er_w_l,
                        c.er_w_r,
                        angle_deg < 0.0,
                    )
                };

            let d_floor = delay_samples.floor() as usize;
            let frac = delay_samples - d_floor as f32;
            let idx0 = (w.wrapping_sub(d_floor)) & 63;
            let idx1 = (idx0.wrapping_sub(1)) & 63;
            let delayed_contra =
                self.delay_ring[idx0] * (1.0 - frac) + self.delay_ring[idx1] * frac;

            // 700 Hz head-diffraction split: low frequencies stay almost equal at both ears (no eardrum pressure!)
            self.ipsi_lp += self.lp_alpha * (sample - self.ipsi_lp);
            let ipsi_hi = sample - self.ipsi_lp;
            self.contra_lp += self.lp_alpha * (delayed_contra - self.contra_lp);
            let contra_hi = delayed_contra - self.contra_lp;

            let ipsi_sig = (self.ipsi_lp * ipsi_lo_g + ipsi_hi * ipsi_hi_g) * norm;
            let contra_sig = (self.contra_lp * contra_lo_g + contra_hi * contra_hi_g) * norm;

            // Near-field front table/room early reflections (3.8–8.9 ms), active even at 0 deg center
            let er_raw_l = 0.60 * self.er_ring[(ew.wrapping_sub(181)) & 511]
                + 0.40 * self.er_ring[(ew.wrapping_sub(353)) & 511];
            let er_raw_r = 0.60 * self.er_ring[(ew.wrapping_sub(245)) & 511]
                + 0.40 * self.er_ring[(ew.wrapping_sub(427)) & 511];
            self.er_lp_l += Self::ER_LP_ALPHA * (er_raw_l - self.er_lp_l);
            self.er_lp_r += Self::ER_LP_ALPHA * (er_raw_r - self.er_lp_r);

            let (direct_l, direct_r) = if is_left {
                (ipsi_sig, contra_sig)
            } else {
                (contra_sig, ipsi_sig)
            };

            out_stereo[i * 2] += (direct_l + self.er_lp_l * er_wet * er_w_l) * gain;
            out_stereo[i * 2 + 1] += (direct_r + self.er_lp_r * er_wet * er_w_r) * gain;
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

    fn stereo_band_ild_db(freq: f32, angle_deg: f32) -> f32 {
        let mut ext = SpeakerExternalizer::new();
        let mut out = [0.0f32; FRAME_SAMPLES_20MS];
        let mut mono = [0.0f32; FRAME_SAMPLES_10MS];
        let mut phase = 0usize;
        for _ in 0..4 {
            for s in &mut mono {
                *s = (TAU * freq * phase as f32 / INTERNAL_SAMPLE_RATE as f32).sin() * 0.35;
                phase += 1;
            }
            out.fill(0.0);
            ext.mix_into_stereo(
                &mono,
                angle_deg,
                angle_deg,
                1.0,
                1.0,
                true,
                SpatialStrength::Balanced,
                &mut out,
            );
        }
        let mut l_sq = 0.0f32;
        let mut r_sq = 0.0f32;
        for frame in out.as_chunks::<2>().0 {
            l_sq += frame[0] * frame[0];
            r_sq += frame[1] * frame[1];
        }
        let l_rms = (l_sq / FRAME_SAMPLES_10MS as f32).sqrt();
        let r_rms = (r_sq / FRAME_SAMPLES_10MS as f32).sqrt();
        20.0 * (r_rms / l_rms.max(1e-9)).log10()
    }

    #[test]
    fn low_freq_stays_balanced_while_high_freq_shows_head_shadow_and_itd() {
        let ild_250 = stereo_band_ild_db(250.0, 55.0);
        let ild_4k = stereo_band_ild_db(4_000.0, 55.0);
        assert!(
            ild_250.abs() < 2.0,
            "250 Hz low-end ILD must stay gentle (< 2.0 dB) to prevent eardrum vacuum, got {ild_250:.2} dB"
        );
        assert!(
            (3.0..=7.0).contains(&ild_4k),
            "4 kHz head shadow at +55 deg expected in 3..7 dB, got {ild_4k:.2} dB"
        );

        let mut imp_ext = SpeakerExternalizer::new();
        let mut imp_in = [0.0f32; FRAME_SAMPLES_10MS];
        imp_in[50] = 1.0;
        let mut imp_out = [0.0f32; FRAME_SAMPLES_20MS];
        imp_ext.mix_into_stereo(
            &imp_in,
            55.0,
            55.0,
            1.0,
            1.0,
            true,
            SpatialStrength::Balanced,
            &mut imp_out,
        );
        let l_peak_idx = (45..100)
            .max_by(|&a, &b| imp_out[a * 2].abs().total_cmp(&imp_out[b * 2].abs()))
            .unwrap();
        let r_peak_idx = (45..100)
            .max_by(|&a, &b| imp_out[a * 2 + 1].abs().total_cmp(&imp_out[b * 2 + 1].abs()))
            .unwrap();
        assert_eq!(r_peak_idx, 50);
        let itd_samples = l_peak_idx.saturating_sub(r_peak_idx);
        assert!(
            (20..=24).contains(&itd_samples),
            "expected Woodworth ITD ~21-23 samples at +55 deg, got {itd_samples}"
        );
    }

    #[test]
    fn center_zero_deg_still_produces_subtle_out_of_head_early_reflections() {
        let mut imp = [0.0f32; FRAME_SAMPLES_10MS];
        imp[10] = 1.0;

        let mut ext = SpeakerExternalizer::new();
        let mut out_ext = [0.0f32; FRAME_SAMPLES_20MS];
        ext.mix_into_stereo(
            &imp,
            0.0,
            0.0,
            1.0,
            1.0,
            true,
            SpatialStrength::Balanced,
            &mut out_ext,
        );
        let diff_ext: f32 = out_ext
            .as_chunks::<2>()
            .0
            .iter()
            .skip(150)
            .map(|p| (p[0] - p[1]).abs())
            .sum();
        assert!(
            diff_ext > 0.01,
            "expected subtle L/R decorrelated front early reflections at 0 deg, diff={diff_ext}"
        );

        let mut bypass = SpeakerExternalizer::new();
        let mut out_off = [0.0f32; FRAME_SAMPLES_20MS];
        bypass.mix_into_stereo(
            &imp,
            0.0,
            0.0,
            1.0,
            1.0,
            false,
            SpatialStrength::Balanced,
            &mut out_off,
        );
        assert!(
            out_off
                .as_chunks::<2>()
                .0
                .iter()
                .all(|p| (p[0] - p[1]).abs() == 0.0),
            "externalize=false must stay bit-exact centered"
        );
    }

    #[test]
    fn smart_seat_table_spreads_gently_centers_priority_and_supports_channel_fixed_and_overrides() {
        let mut table = SpatialSeatTable::new();
        table.update_active_speakers(&[10, 20]);
        assert!((table.azimuth_deg_for(10) - (-18.0)).abs() < 0.01);
        assert!((table.azimuth_deg_for(20) - 18.0).abs() < 0.01);

        // Speaker 10 silent for 10s while 20 talks -> seat 20 holds +18 deg (cooldown hysteresis)
        for _ in 0..1_000 {
            table.update_active_speakers(&[20]);
        }
        assert!((table.azimuth_deg_for(20) - 18.0).abs() < 0.01);

        // Adding a 3rd speaker arranges 3 seats [0, -28, +28] cleanly
        table.update_active_speakers(&[30]);
        let mut angles_3 = [
            table.azimuth_deg_for(10),
            table.azimuth_deg_for(20),
            table.azimuth_deg_for(30),
        ];
        angles_3.sort_by(|a, b| a.total_cmp(b));
        assert!((angles_3[0] - (-28.0)).abs() < 0.01);
        assert!(angles_3[1].abs() < 0.01);
        assert!((angles_3[2] - 28.0).abs() < 0.01);

        // Priority speaker pair: priority centered at 0 deg, peer at +22 deg
        let mut prio_table = SpatialSeatTable::new();
        prio_table.set_priority(2, true);
        prio_table.update_active_speakers(&[1, 2]);
        assert!(prio_table.azimuth_deg_for(2).abs() < 0.01);
        assert!((prio_table.azimuth_deg_for(1) - 22.0).abs() < 0.01);

        // ChannelFixed mode assigns deterministic angles from channel roster before speech
        let mut fixed = SpatialSeatTable::with_config(SpatialConfig {
            seat_mode: SpatialSeatMode::ChannelFixed,
            ..SpatialConfig::default()
        });
        fixed.set_channel_roster(&[100, 200, 300]);
        assert!(fixed.azimuth_deg_for(100).abs() < 0.01);
        assert!((fixed.azimuth_deg_for(200) - (-28.0)).abs() < 0.01);
        assert!((fixed.azimuth_deg_for(300) - 28.0).abs() < 0.01);

        // Per-user explicit seat override works across modes
        fixed.set_override(200, UserSpatialSeatOverride::OuterRight);
        assert!((fixed.azimuth_deg_for(200) - 38.0).abs() < 0.01);

        // CenterOnly keeps Auto speakers at 0 deg while preserving manual overrides
        fixed.set_config(SpatialConfig {
            seat_mode: SpatialSeatMode::CenterOnly,
            ..SpatialConfig::default()
        });
        assert!(fixed.azimuth_deg_for(100).abs() < 0.01);
        assert!((fixed.azimuth_deg_for(200) - 38.0).abs() < 0.01);

        // Idle expiry centers solo survivor gracefully
        table.advance_idle_ticks(4_600);
        table.update_active_speakers(&[20]);
        assert!(table.azimuth_deg_for(20).abs() < 0.01);
    }
}
