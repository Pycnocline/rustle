use crate::{FRAME_SAMPLES_10MS, FRAME_SAMPLES_20MS, INTERNAL_SAMPLE_RATE};
use std::f32::consts::PI;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub enum CueKind {
    MuteOn = 0,
    MuteOff = 1,
    DeafOn = 2,
    DeafOff = 3,
    PttOn = 4,
    PttOff = 5,
    Connected = 6,
    Disconnected = 7,
    UserJoin = 8,
    UserLeave = 9,
    TextMessage = 10,
    RecordingStart = 11,
    RecordingStop = 12,
}

impl CueKind {
    pub const COUNT: usize = 13;

    pub const ALL: [CueKind; Self::COUNT] = [
        Self::MuteOn,
        Self::MuteOff,
        Self::DeafOn,
        Self::DeafOff,
        Self::PttOn,
        Self::PttOff,
        Self::Connected,
        Self::Disconnected,
        Self::UserJoin,
        Self::UserLeave,
        Self::TextMessage,
        Self::RecordingStart,
        Self::RecordingStop,
    ];
}

#[derive(Clone, Copy)]
struct ActiveCueSlot {
    kind: usize,
    offset: usize,
    gain: f32,
}

/// Lock-free, zero-RT-allocation synthesized PCM UI cue generator at 48 kHz mono/stereo.
pub struct CuePlayer {
    clips: [Vec<f32>; CueKind::COUNT],
    slots: [Option<ActiveCueSlot>; 4],
}

impl Default for CuePlayer {
    fn default() -> Self {
        Self::new()
    }
}

impl CuePlayer {
    pub fn new() -> Self {
        Self {
            clips: [
                render_two_tone(620.0, 42, Some((420.0, 52)), 0.16), // MuteOn
                render_two_tone(420.0, 42, Some((660.0, 52)), 0.16), // MuteOff
                render_two_tone(520.0, 45, Some((330.0, 65)), 0.18), // DeafOn
                render_two_tone(330.0, 45, Some((580.0, 65)), 0.18), // DeafOff
                render_two_tone(880.0, 26, None, 0.11),              // PttOn
                render_two_tone(560.0, 26, None, 0.09),              // PttOff
                render_two_tone(523.25, 48, Some((783.99, 85)), 0.17), // Connected
                render_two_tone(587.33, 50, Some((392.0, 90)), 0.17), // Disconnected
                render_two_tone(659.25, 36, Some((880.0, 48)), 0.13), // UserJoin
                render_two_tone(659.25, 36, Some((493.88, 48)), 0.13), // UserLeave
                render_two_tone(987.77, 30, Some((1318.5, 46)), 0.13), // TextMessage
                render_two_tone(587.33, 45, Some((880.0, 72)), 0.16), // RecordingStart
                render_two_tone(783.99, 45, Some((523.25, 72)), 0.16), // RecordingStop
            ],
            slots: [None; 4],
        }
    }

    pub fn trigger(&mut self, kind: CueKind, volume: f32) {
        let gain = volume.clamp(0.0, 1.5);
        if gain <= 1e-4 {
            return;
        }
        let slot = ActiveCueSlot {
            kind: kind as usize,
            offset: 0,
            gain,
        };
        if let Some(free) = self.slots.iter_mut().find(|s| s.is_none()) {
            *free = Some(slot);
        } else {
            // Overwrite furthest-progressed slot so rapid key toggling stays crisp.
            if let Some(oldest) = self
                .slots
                .iter_mut()
                .max_by_key(|s| s.map_or(0, |c| c.offset))
            {
                *oldest = Some(slot);
            }
        }
    }

    pub fn is_active(&self) -> bool {
        self.slots.iter().any(|s| s.is_some())
    }

    pub fn clear(&mut self) {
        self.slots = [None; 4];
    }

    pub fn mix_into_stereo_10ms(&mut self, out_stereo: &mut [f32; FRAME_SAMPLES_20MS]) {
        if !self.is_active() {
            return;
        }
        for slot_opt in &mut self.slots {
            let Some(mut slot) = *slot_opt else {
                continue;
            };
            let clip = &self.clips[slot.kind];
            let avail = clip.len().saturating_sub(slot.offset);
            let n = avail.min(FRAME_SAMPLES_10MS);
            for i in 0..n {
                let s = clip[slot.offset + i] * slot.gain;
                let l = (out_stereo[i * 2] + s).clamp(-0.98, 0.98);
                let r = (out_stereo[i * 2 + 1] + s).clamp(-0.98, 0.98);
                out_stereo[i * 2] = l;
                out_stereo[i * 2 + 1] = r;
            }
            slot.offset += n;
            if slot.offset >= clip.len() {
                *slot_opt = None;
            } else {
                *slot_opt = Some(slot);
            }
        }
    }
}

fn render_two_tone(
    freq1: f32,
    ms1: usize,
    second: Option<(f32, usize)>,
    amp: f32,
) -> Vec<f32> {
    let len1 = (INTERNAL_SAMPLE_RATE as usize * ms1) / 1000;
    let gap = if second.is_some() {
        (INTERNAL_SAMPLE_RATE as usize * 8) / 1000
    } else {
        0
    };
    let len2 = second.map_or(0, |(_, ms2)| (INTERNAL_SAMPLE_RATE as usize * ms2) / 1000);
    let mut out = vec![0.0f32; len1 + gap + len2];

    fill_tone(&mut out[..len1], freq1, amp);
    if let Some((freq2, _)) = second {
        fill_tone(&mut out[len1 + gap..], freq2, amp);
    }
    out
}

fn fill_tone(dst: &mut [f32], freq: f32, amp: f32) {
    let n = dst.len();
    if n == 0 {
        return;
    }
    let fade_in = ((INTERNAL_SAMPLE_RATE as usize * 4) / 1000).min(n / 2).max(1);
    let fade_out = ((INTERNAL_SAMPLE_RATE as usize * 10) / 1000)
        .min(n / 2)
        .max(1);
    let sr = INTERNAL_SAMPLE_RATE as f32;
    for (i, sample) in dst.iter_mut().enumerate() {
        let env_in = if i < fade_in {
            0.5 * (1.0 - (PI * i as f32 / fade_in as f32).cos())
        } else {
            1.0
        };
        let rem = n - 1 - i;
        let env_out = if rem < fade_out {
            0.5 * (1.0 - (PI * rem as f32 / fade_out as f32).cos())
        } else {
            1.0
        };
        let phase = 2.0 * PI * freq * (i as f32 / sr);
        *sample = phase.sin() * amp * env_in * env_out;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_cues_produce_bounded_audio_and_complete() {
        let mut player = CuePlayer::new();
        for kind in CueKind::ALL {
            player.trigger(kind, 1.0);
            assert!(player.is_active());

            let mut max_abs = 0.0f32;
            let mut ticks = 0usize;
            while player.is_active() {
                let mut buf = [0.0f32; FRAME_SAMPLES_20MS];
                player.mix_into_stereo_10ms(&mut buf);
                for &s in &buf {
                    assert!(s.is_finite() && s.abs() <= 1.0);
                    max_abs = max_abs.max(s.abs());
                }
                ticks += 1;
                assert!(ticks < 100, "cue {kind:?} failed to finish cleanly");
            }
            assert!(max_abs > 0.01, "cue {kind:?} emitted near-silence");
        }
    }

    #[test]
    fn clear_stops_active_cues_immediately() {
        let mut player = CuePlayer::new();
        player.trigger(CueKind::Disconnected, 1.0);
        assert!(player.is_active());
        player.clear();
        assert!(!player.is_active());
        let mut buf = [0.0f32; FRAME_SAMPLES_20MS];
        player.mix_into_stereo_10ms(&mut buf);
        assert!(buf.iter().all(|&s| s == 0.0));
    }
}
