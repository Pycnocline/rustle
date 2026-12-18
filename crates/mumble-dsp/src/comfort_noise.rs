use crate::FRAME_SAMPLES_20MS;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ComfortAmbienceMode {
    Off,
    #[default]
    Subtle,
    RoomCozy,
}

#[derive(Debug, Clone, Copy)]
struct PinkState {
    b0: f32,
    b1: f32,
    b2: f32,
    b3: f32,
    b4: f32,
    b5: f32,
    b6: f32,
}

impl PinkState {
    const fn new() -> Self {
        Self {
            b0: 0.0,
            b1: 0.0,
            b2: 0.0,
            b3: 0.0,
            b4: 0.0,
            b5: 0.0,
            b6: 0.0,
        }
    }

    #[inline]
    fn next(&mut self, white: f32) -> f32 {
        // Paul Kellet's economical -3 dB/octave pink filter
        self.b0 = 0.99886 * self.b0 + white * 0.0555179;
        self.b1 = 0.99332 * self.b1 + white * 0.0750759;
        self.b2 = 0.96900 * self.b2 + white * 0.153_852;
        self.b3 = 0.86650 * self.b3 + white * 0.3104856;
        self.b4 = 0.55000 * self.b4 + white * 0.5329522;
        self.b5 = -0.7616 * self.b5 - white * 0.0168980;
        let pink = self.b0 + self.b1 + self.b2 + self.b3 + self.b4 + self.b5 + self.b6 + white * 0.5362;
        self.b6 = white * 0.115926;
        pink * 0.11
    }
}

#[inline]
fn xorshift64_unit(state: &mut u64) -> f32 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    ((x >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0
}

/// Unified RX acoustic bus comfort layer:
/// 1. Subtle micro room early reflections (`10–20 ms` taps with warm high-frequency absorption)
///    so speakers feel naturally seated in one acoustic room instead of floating dry.
/// 2. Ultra-low unified pink comfort noise bridging pauses between phrases (`~1.5 s` hold +
///    `1.0 s` smooth fade to `0.0` so idle CPU drops strictly to `0%` when channel is silent).
pub struct ComfortAmbience {
    mode: ComfortAmbienceMode,
    rng_l: u64,
    rng_r: u64,
    pink_l: PinkState,
    pink_r: PinkState,
    ring_l: [f32; 1024], // 21.3 ms @ 48 kHz
    ring_r: [f32; 1024],
    write_idx: usize,
    lp_l: f32,
    lp_r: f32,
    bridge_ticks_remaining: u16,
    envelope: f32,
}

impl ComfortAmbience {
    /// Hold constant subtle comfort floor for 1.5 s, then smoothly fade over 1.0 s to zero.
    const HOLD_TICKS: u16 = 150;
    const FADE_TICKS: u16 = 100;
    const TOTAL_BRIDGE_TICKS: u16 = Self::HOLD_TICKS + Self::FADE_TICKS;
    // 11.3 ms, 14.7 ms, 17.9 ms, 19.3 ms prime taps @ 48 kHz
    const TAP_L1: usize = 542;
    const TAP_L2: usize = 859;
    const TAP_R1: usize = 706;
    const TAP_R2: usize = 926;

    pub fn new(mode: ComfortAmbienceMode) -> Self {
        Self {
            mode,
            rng_l: 0x9E37_79B9_7F4A_7C15,
            rng_r: 0xBF58_476D_1CE4_E5B9,
            pink_l: PinkState::new(),
            pink_r: PinkState::new(),
            ring_l: [0.0; 1024],
            ring_r: [0.0; 1024],
            write_idx: 0,
            lp_l: 0.0,
            lp_r: 0.0,
            bridge_ticks_remaining: 0,
            envelope: 0.0,
        }
    }

    pub fn set_mode(&mut self, mode: ComfortAmbienceMode) {
        self.mode = mode;
        if mode == ComfortAmbienceMode::Off {
            self.reset();
        }
    }

    pub fn reset(&mut self) {
        self.ring_l.fill(0.0);
        self.ring_r.fill(0.0);
        self.write_idx = 0;
        self.lp_l = 0.0;
        self.lp_r = 0.0;
        self.bridge_ticks_remaining = 0;
        self.envelope = 0.0;
    }

    #[inline]
    pub const fn is_active(&self) -> bool {
        !matches!(self.mode, ComfortAmbienceMode::Off) && self.bridge_ticks_remaining > 0
    }

    /// Processes one 10 ms interleaved stereo frame (`960` floats) in place.
    /// When `remote_audio_active` is true, refreshes the 2.5 s comfort bridge timer.
    pub fn process_10ms_in_place(
        &mut self,
        stereo: &mut [f32; FRAME_SAMPLES_20MS],
        remote_audio_active: bool,
    ) {
        let (noise_amp, refl_wet) = match self.mode {
            ComfortAmbienceMode::Off => return,
            ComfortAmbienceMode::Subtle => (0.00063, 0.060),  // -64 dBFS pink, -24.4 dB early refl
            ComfortAmbienceMode::RoomCozy => (0.00125, 0.110), // -58 dBFS pink, -19.2 dB early refl
        };

        if remote_audio_active {
            self.bridge_ticks_remaining = Self::TOTAL_BRIDGE_TICKS;
        } else if self.bridge_ticks_remaining == 0 {
            return;
        } else {
            self.bridge_ticks_remaining -= 1;
        }

        let target_env = if self.bridge_ticks_remaining > Self::FADE_TICKS {
            1.0
        } else {
            self.bridge_ticks_remaining as f32 / Self::FADE_TICKS as f32
        };

        let start_env = self.envelope;
        let end_env = if self.bridge_ticks_remaining == 0 {
            0.0
        } else {
            start_env + (target_env - start_env) * 0.25
        };
        self.envelope = end_env;

        const ABSORB_ALPHA: f32 = 0.42; // Warm 4 kHz room wall damping
        let inv_n = 1.0 / 480.0;

        for (i, pair) in stereo.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            let dry_l = if pair[0].is_finite() { pair[0] } else { 0.0 };
            let dry_r = if pair[1].is_finite() { pair[1] } else { 0.0 };

            let w = self.write_idx;
            self.ring_l[w] = dry_l;
            self.ring_r[w] = dry_r;
            self.write_idx = (w + 1) & 1023;

            // Cross-channel 10-20 ms micro early reflections
            let refl_raw_l = 0.55 * self.ring_l[(w.wrapping_sub(Self::TAP_L1)) & 1023]
                + 0.45 * self.ring_r[(w.wrapping_sub(Self::TAP_L2)) & 1023];
            let refl_raw_r = 0.55 * self.ring_r[(w.wrapping_sub(Self::TAP_R1)) & 1023]
                + 0.45 * self.ring_l[(w.wrapping_sub(Self::TAP_R2)) & 1023];

            self.lp_l += ABSORB_ALPHA * (refl_raw_l - self.lp_l);
            self.lp_r += ABSORB_ALPHA * (refl_raw_r - self.lp_r);

            let env = start_env + (end_env - start_env) * ((i + 1) as f32 * inv_n);
            let pl = self.pink_l.next(xorshift64_unit(&mut self.rng_l)) * noise_amp * env;
            let pr = self.pink_r.next(xorshift64_unit(&mut self.rng_r)) * noise_amp * env;

            pair[0] = dry_l + self.lp_l * refl_wet + pl;
            pair[1] = dry_r + self.lp_r * refl_wet + pr;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn comfort_ambience_generates_micro_reflections_pink_floor_and_drains_to_zero() {
        let mut amb = ComfortAmbience::new(ComfortAmbienceMode::Subtle);
        assert!(!amb.is_active());

        // Inject short impulse on frame 0 with remote_audio_active = true
        let mut stereo = [0.0f32; FRAME_SAMPLES_20MS];
        stereo[100] = 0.8;
        stereo[101] = 0.8;
        amb.process_10ms_in_place(&mut stereo, true);
        assert!(amb.is_active());

        // Pump 2 silence frames -> micro early reflections (11.3-19.3 ms) should show up cleanly
        let mut refl_energy = 0.0f32;
        for _ in 0..2 {
            let mut s = [0.0f32; FRAME_SAMPLES_20MS];
            amb.process_10ms_in_place(&mut s, false);
            refl_energy += s.iter().map(|v| v * v).sum::<f32>();
        }
        assert!(refl_energy > 1e-4, "expected 10-20 ms micro early reflections, energy={refl_energy}");

        // Pump until bridge expires (~2.6 seconds) -> strictly shuts down for 0% idle CPU
        for _ in 0..260 {
            let mut s = [0.0f32; FRAME_SAMPLES_20MS];
            amb.process_10ms_in_place(&mut s, false);
        }
        assert!(!amb.is_active(), "comfort ambience must deactivate after idle bridge");
    }
}
