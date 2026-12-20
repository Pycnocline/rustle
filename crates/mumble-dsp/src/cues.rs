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
                render_mute_on(),
                render_mute_off(),
                render_deaf_on(),
                render_deaf_off(),
                render_ptt_on(),
                render_ptt_off(),
                render_connected(),
                render_disconnected(),
                render_user_join(),
                render_user_leave(),
                render_text_message(),
                render_recording_start(),
                render_recording_stop(),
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
        } else if let Some(oldest) = self
            .slots
            .iter_mut()
            .max_by_key(|s| s.map_or(0, |c| c.offset))
        {
            // Overwrite furthest-progressed slot so rapid key toggling stays crisp.
            *oldest = Some(slot);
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

#[derive(Clone, Copy)]
enum GlideCurve {
    Exp,
    SCurve,
    Fast,
}

#[derive(Clone, Copy)]
struct ToneOpts {
    curve: GlideCurve,
    attack_ms: f32,
    decay_k: f32,
    h2: f32,
    h3: f32,
    harm_decay: f32,
    end_fade_ms: f32,
}

impl Default for ToneOpts {
    fn default() -> Self {
        Self {
            curve: GlideCurve::Exp,
            attack_ms: 5.0,
            decay_k: 2.8,
            h2: 0.0,
            h3: 0.0,
            harm_decay: 4.2,
            end_fade_ms: 10.0,
        }
    }
}

#[inline]
fn make_buf(ms: usize) -> Vec<f32> {
    let len = ((INTERNAL_SAMPLE_RATE as usize * ms) / 1000).max(1);
    vec![0.0f32; len]
}

fn add_glide_tone(
    buf: &mut [f32],
    start_ms: f32,
    dur_ms: f32,
    f_start: f32,
    f_end: f32,
    amp: f32,
    opts: ToneOpts,
) {
    let sr = INTERNAL_SAMPLE_RATE as f32;
    let start_idx = ((start_ms * sr) / 1000.0).round().max(0.0) as usize;
    let n = ((dur_ms * sr) / 1000.0).round().max(1.0) as usize;
    let attack_n = ((opts.attack_ms * sr) / 1000.0)
        .round()
        .clamp(1.0, (n / 2).max(1) as f32) as usize;
    let fade_out_n = ((opts.end_fade_ms * sr) / 1000.0)
        .round()
        .clamp(1.0, (n / 2).max(1) as f32) as usize;
    let norm = 1.0 + opts.h2.abs() * 0.5 + opts.h3.abs() * 0.3;

    let mut phase = 0.0f32;
    let ratio = if f_start > 0.0 && f_end > 0.0 {
        f_end / f_start
    } else {
        1.0
    };
    let same_freq = (f_start - f_end).abs() < 1e-4;

    for i in 0..n {
        let dst_idx = start_idx + i;
        if dst_idx >= buf.len() {
            break;
        }
        let u = if n > 1 {
            i as f32 / (n - 1) as f32
        } else {
            1.0
        };
        let shaped = match opts.curve {
            GlideCurve::Exp => u,
            GlideCurve::SCurve => u * u * (3.0 - 2.0 * u),
            GlideCurve::Fast => 1.0 - (1.0 - u).powf(2.2),
        };
        let freq = if same_freq {
            f_start
        } else {
            f_start * ratio.powf(shaped)
        };
        phase += 2.0 * PI * freq / sr;

        let env_in = if i < attack_n {
            0.5 * (1.0 - (PI * i as f32 / attack_n as f32).cos())
        } else {
            1.0
        };
        let rem = n - 1 - i;
        let env_tail = if rem < fade_out_n {
            0.5 * (1.0 - (PI * rem as f32 / fade_out_n as f32).cos())
        } else {
            1.0
        };
        let env_decay = if opts.decay_k > 0.0 {
            (-u * opts.decay_k).exp()
        } else {
            1.0
        };

        let h_decay = (-u * opts.harm_decay).exp();
        let mut wave = phase.sin();
        if opts.h2 != 0.0 {
            wave += opts.h2 * h_decay * (2.0 * phase).sin();
        }
        if opts.h3 != 0.0 {
            wave += opts.h3 * h_decay * (3.0 * phase).sin();
        }

        buf[dst_idx] += (wave / norm) * amp * env_in * env_decay * env_tail;
    }
}

fn add_filtered_noise(
    buf: &mut [f32],
    start_ms: f32,
    dur_ms: f32,
    center_hz: f32,
    q: f32,
    amp: f32,
    attack_ms: f32,
) {
    let sr = INTERNAL_SAMPLE_RATE as f32;
    let start_idx = ((start_ms * sr) / 1000.0).round().max(0.0) as usize;
    let n = ((dur_ms * sr) / 1000.0).round().max(1.0) as usize;
    let attack_n = ((attack_ms * sr) / 1000.0)
        .round()
        .clamp(1.0, (n / 2).max(1) as f32) as usize;
    let tail_n = ((6.0 * sr) / 1000.0)
        .round()
        .clamp(1.0, (n / 2).max(1) as f32) as usize;

    // 2-pole RBJ bandpass filter
    let w0 = 2.0 * PI * center_hz.min(sr * 0.45) / sr;
    let cosw = w0.cos();
    let alpha = w0.sin() / (2.0 * q.max(0.25));
    let a0 = 1.0 + alpha;
    let b0 = alpha / a0;
    let b2 = -alpha / a0;
    let a1 = (-2.0 * cosw) / a0;
    let a2 = (1.0 - alpha) / a0;

    let mut x1 = 0.0f32;
    let mut x2 = 0.0f32;
    let mut y1 = 0.0f32;
    let mut y2 = 0.0f32;
    let mut rng: u32 = 0x9e37_79b9 ^ ((center_hz * 17.0).round() as u32) ^ (start_idx as u32);
    if rng == 0 {
        rng = 0x6d2b_79f5;
    }

    for i in 0..n {
        let dst_idx = start_idx + i;
        if dst_idx >= buf.len() {
            break;
        }
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        let white = (rng as f32 / u32::MAX as f32) * 2.0 - 1.0;

        let y = b0 * white + b2 * x2 - a1 * y1 - a2 * y2;
        x2 = x1;
        x1 = white;
        y2 = y1;
        y1 = y;

        let u = if n > 1 {
            i as f32 / (n - 1) as f32
        } else {
            1.0
        };
        let env_in = if i < attack_n {
            0.5 * (1.0 - (PI * i as f32 / attack_n as f32).cos())
        } else {
            1.0
        };
        let rem = n - 1 - i;
        let env_tail = if rem < tail_n {
            0.5 * (1.0 - (PI * rem as f32 / tail_n as f32).cos())
        } else {
            1.0
        };
        let env = env_in * (1.0 - u).max(0.0).powf(1.45) * env_tail;
        buf[dst_idx] += y * amp * env;
    }
}

/// C1-continuous soft knee limiter above |0.78|.
fn soft_limit(mut buf: Vec<f32>) -> Vec<f32> {
    for s in &mut buf {
        let a = s.abs();
        if a > 0.78 {
            let sign = s.signum();
            *s = sign * (0.78 + 0.17 * ((a - 0.78) / 0.17).tanh());
        }
    }
    buf
}

fn render_mute_on() -> Vec<f32> {
    let mut b = make_buf(125);
    add_glide_tone(
        &mut b,
        0.0,
        56.0,
        587.33,
        560.0,
        0.18,
        ToneOpts {
            curve: GlideCurve::Exp,
            attack_ms: 3.0,
            decay_k: 3.4,
            h2: 0.14,
            harm_decay: 5.5,
            end_fade_ms: 14.0,
            ..ToneOpts::default()
        },
    );
    add_glide_tone(
        &mut b,
        44.0,
        81.0,
        392.0,
        355.0,
        0.22,
        ToneOpts {
            curve: GlideCurve::Exp,
            attack_ms: 4.0,
            decay_k: 3.8,
            h2: 0.08,
            harm_decay: 7.0,
            end_fade_ms: 18.0,
            ..ToneOpts::default()
        },
    );
    add_filtered_noise(&mut b, 40.0, 22.0, 920.0, 2.6, 0.10, 2.0);
    soft_limit(b)
}

fn render_mute_off() -> Vec<f32> {
    let mut b = make_buf(130);
    add_glide_tone(
        &mut b,
        0.0,
        54.0,
        392.0,
        415.0,
        0.18,
        ToneOpts {
            curve: GlideCurve::Exp,
            attack_ms: 3.0,
            decay_k: 3.2,
            h2: 0.18,
            harm_decay: 4.5,
            end_fade_ms: 14.0,
            ..ToneOpts::default()
        },
    );
    add_glide_tone(
        &mut b,
        42.0,
        88.0,
        587.33,
        600.0,
        0.22,
        ToneOpts {
            curve: GlideCurve::Fast,
            attack_ms: 3.0,
            decay_k: 3.4,
            h2: 0.24,
            h3: 0.08,
            harm_decay: 4.0,
            end_fade_ms: 20.0,
        },
    );
    add_filtered_noise(&mut b, 40.0, 22.0, 3100.0, 2.4, 0.075, 2.0);
    soft_limit(b)
}

fn render_deaf_on() -> Vec<f32> {
    let mut b = make_buf(185);
    add_glide_tone(
        &mut b,
        0.0,
        48.0,
        587.33,
        572.0,
        0.18,
        ToneOpts {
            curve: GlideCurve::Exp,
            attack_ms: 2.5,
            decay_k: 4.2,
            h2: 0.14,
            harm_decay: 5.5,
            end_fade_ms: 12.0,
            ..ToneOpts::default()
        },
    );
    add_glide_tone(
        &mut b,
        42.0,
        52.0,
        440.0,
        425.0,
        0.20,
        ToneOpts {
            curve: GlideCurve::Exp,
            attack_ms: 2.5,
            decay_k: 4.0,
            h2: 0.12,
            harm_decay: 6.0,
            end_fade_ms: 12.0,
            ..ToneOpts::default()
        },
    );
    add_glide_tone(
        &mut b,
        86.0,
        98.0,
        293.66,
        278.0,
        0.24,
        ToneOpts {
            curve: GlideCurve::Exp,
            attack_ms: 3.0,
            decay_k: 3.6,
            h2: 0.08,
            harm_decay: 7.5,
            end_fade_ms: 20.0,
            ..ToneOpts::default()
        },
    );
    add_filtered_noise(&mut b, 84.0, 12.0, 950.0, 2.5, 0.075, 1.5);
    soft_limit(b)
}

fn render_deaf_off() -> Vec<f32> {
    let mut b = make_buf(190);
    add_glide_tone(
        &mut b,
        0.0,
        48.0,
        293.66,
        302.0,
        0.18,
        ToneOpts {
            curve: GlideCurve::Exp,
            attack_ms: 2.5,
            decay_k: 4.2,
            h2: 0.12,
            harm_decay: 5.5,
            end_fade_ms: 12.0,
            ..ToneOpts::default()
        },
    );
    add_glide_tone(
        &mut b,
        42.0,
        52.0,
        440.0,
        450.0,
        0.20,
        ToneOpts {
            curve: GlideCurve::Exp,
            attack_ms: 2.5,
            decay_k: 3.8,
            h2: 0.18,
            harm_decay: 5.0,
            end_fade_ms: 12.0,
            ..ToneOpts::default()
        },
    );
    add_glide_tone(
        &mut b,
        86.0,
        102.0,
        587.33,
        596.0,
        0.23,
        ToneOpts {
            curve: GlideCurve::Exp,
            attack_ms: 2.5,
            decay_k: 3.4,
            h2: 0.24,
            h3: 0.06,
            harm_decay: 4.5,
            end_fade_ms: 22.0,
        },
    );
    add_filtered_noise(&mut b, 84.0, 10.0, 2800.0, 2.4, 0.055, 1.5);
    soft_limit(b)
}

fn render_ptt_on() -> Vec<f32> {
    let mut b = make_buf(28);
    add_glide_tone(
        &mut b,
        0.0,
        26.0,
        460.0,
        920.0,
        0.15,
        ToneOpts {
            curve: GlideCurve::Fast,
            attack_ms: 2.0,
            decay_k: 4.2,
            h2: 0.12,
            harm_decay: 5.0,
            end_fade_ms: 8.0,
            ..ToneOpts::default()
        },
    );
    add_filtered_noise(&mut b, 0.0, 8.0, 2800.0, 3.0, 0.14, 1.0);
    soft_limit(b)
}

fn render_ptt_off() -> Vec<f32> {
    let mut b = make_buf(32);
    add_glide_tone(
        &mut b,
        0.0,
        30.0,
        540.0,
        280.0,
        0.13,
        ToneOpts {
            curve: GlideCurve::Exp,
            attack_ms: 2.0,
            decay_k: 4.4,
            h2: 0.06,
            harm_decay: 6.0,
            end_fade_ms: 9.0,
            ..ToneOpts::default()
        },
    );
    add_filtered_noise(&mut b, 0.0, 9.0, 1350.0, 2.6, 0.11, 1.0);
    soft_limit(b)
}

fn render_connected() -> Vec<f32> {
    let mut b = make_buf(360);
    add_glide_tone(
        &mut b,
        0.0,
        175.0,
        293.66,
        293.66,
        0.17,
        ToneOpts {
            curve: GlideCurve::Exp,
            attack_ms: 6.0,
            decay_k: 3.0,
            h2: 0.22,
            h3: 0.08,
            harm_decay: 5.0,
            end_fade_ms: 40.0,
        },
    );
    add_glide_tone(
        &mut b,
        72.0,
        195.0,
        369.99,
        369.99,
        0.17,
        ToneOpts {
            curve: GlideCurve::Exp,
            attack_ms: 6.0,
            decay_k: 2.9,
            h2: 0.22,
            h3: 0.08,
            harm_decay: 5.0,
            end_fade_ms: 45.0,
        },
    );
    add_glide_tone(
        &mut b,
        144.0,
        216.0,
        440.0,
        440.0,
        0.17,
        ToneOpts {
            curve: GlideCurve::Exp,
            attack_ms: 6.0,
            decay_k: 2.8,
            h2: 0.20,
            h3: 0.07,
            harm_decay: 4.8,
            end_fade_ms: 55.0,
        },
    );
    add_glide_tone(
        &mut b,
        152.0,
        208.0,
        587.33,
        587.33,
        0.13,
        ToneOpts {
            curve: GlideCurve::Exp,
            attack_ms: 8.0,
            decay_k: 3.2,
            h2: 0.12,
            h3: 0.04,
            harm_decay: 5.5,
            end_fade_ms: 60.0,
        },
    );
    soft_limit(b)
}

fn render_disconnected() -> Vec<f32> {
    let mut b = make_buf(360);
    add_glide_tone(
        &mut b,
        0.0,
        150.0,
        440.0,
        434.0,
        0.17,
        ToneOpts {
            curve: GlideCurve::Exp,
            attack_ms: 6.0,
            decay_k: 3.0,
            h2: 0.18,
            h3: 0.05,
            harm_decay: 5.5,
            end_fade_ms: 36.0,
        },
    );
    add_glide_tone(
        &mut b,
        78.0,
        165.0,
        369.99,
        362.0,
        0.17,
        ToneOpts {
            curve: GlideCurve::Exp,
            attack_ms: 6.0,
            decay_k: 2.9,
            h2: 0.15,
            h3: 0.04,
            harm_decay: 6.0,
            end_fade_ms: 42.0,
        },
    );
    add_glide_tone(
        &mut b,
        156.0,
        204.0,
        293.66,
        278.0,
        0.21,
        ToneOpts {
            curve: GlideCurve::SCurve,
            attack_ms: 7.0,
            decay_k: 2.6,
            h2: 0.10,
            h3: 0.0,
            harm_decay: 6.8,
            end_fade_ms: 56.0,
        },
    );
    soft_limit(b)
}

// Style A: warm steady marimba rising fourth (B4 -> E5)
fn render_user_join() -> Vec<f32> {
    let mut b = make_buf(170);
    add_glide_tone(
        &mut b,
        0.0,
        72.0,
        493.88,
        493.88,
        0.19,
        ToneOpts {
            curve: GlideCurve::Exp,
            attack_ms: 3.0,
            decay_k: 4.5,
            h2: 0.14,
            harm_decay: 6.5,
            end_fade_ms: 16.0,
            ..ToneOpts::default()
        },
    );
    add_glide_tone(
        &mut b,
        50.0,
        120.0,
        659.25,
        659.25,
        0.21,
        ToneOpts {
            curve: GlideCurve::Exp,
            attack_ms: 3.0,
            decay_k: 3.8,
            h2: 0.14,
            harm_decay: 6.0,
            end_fade_ms: 26.0,
            ..ToneOpts::default()
        },
    );
    soft_limit(b)
}

// Style A: warm steady marimba falling fourth (E5 -> B4)
fn render_user_leave() -> Vec<f32> {
    let mut b = make_buf(175);
    add_glide_tone(
        &mut b,
        0.0,
        72.0,
        659.25,
        659.25,
        0.19,
        ToneOpts {
            curve: GlideCurve::Exp,
            attack_ms: 3.0,
            decay_k: 4.5,
            h2: 0.12,
            harm_decay: 6.5,
            end_fade_ms: 16.0,
            ..ToneOpts::default()
        },
    );
    add_glide_tone(
        &mut b,
        52.0,
        122.0,
        493.88,
        493.88,
        0.20,
        ToneOpts {
            curve: GlideCurve::Exp,
            attack_ms: 3.5,
            decay_k: 4.0,
            h2: 0.08,
            harm_decay: 7.5,
            end_fade_ms: 28.0,
            ..ToneOpts::default()
        },
    );
    soft_limit(b)
}

// Style B: ultra-short warm single E5 soft tap (76 ms)
fn render_text_message() -> Vec<f32> {
    let mut b = make_buf(76);
    add_glide_tone(
        &mut b,
        0.0,
        76.0,
        659.25,
        659.25,
        0.19,
        ToneOpts {
            curve: GlideCurve::Exp,
            attack_ms: 3.0,
            decay_k: 5.4,
            h2: 0.08,
            h3: 0.0,
            harm_decay: 9.0,
            end_fade_ms: 18.0,
        },
    );
    soft_limit(b)
}

fn render_recording_start() -> Vec<f32> {
    let mut b = make_buf(210);
    add_glide_tone(
        &mut b,
        0.0,
        42.0,
        587.33,
        587.33,
        0.17,
        ToneOpts {
            curve: GlideCurve::Exp,
            attack_ms: 2.0,
            decay_k: 5.2,
            h2: 0.18,
            harm_decay: 5.5,
            end_fade_ms: 10.0,
            ..ToneOpts::default()
        },
    );
    add_filtered_noise(&mut b, 0.0, 7.0, 2400.0, 2.6, 0.06, 1.0);
    add_glide_tone(
        &mut b,
        56.0,
        152.0,
        587.33,
        587.33,
        0.16,
        ToneOpts {
            curve: GlideCurve::Exp,
            attack_ms: 3.0,
            decay_k: 3.2,
            h2: 0.16,
            h3: 0.04,
            harm_decay: 5.5,
            end_fade_ms: 30.0,
        },
    );
    add_glide_tone(
        &mut b,
        56.0,
        152.0,
        880.0,
        880.0,
        0.14,
        ToneOpts {
            curve: GlideCurve::Exp,
            attack_ms: 4.0,
            decay_k: 3.4,
            h2: 0.12,
            h3: 0.03,
            harm_decay: 6.0,
            end_fade_ms: 32.0,
        },
    );
    soft_limit(b)
}

fn render_recording_stop() -> Vec<f32> {
    let mut b = make_buf(215);
    add_glide_tone(
        &mut b,
        0.0,
        52.0,
        880.0,
        880.0,
        0.13,
        ToneOpts {
            curve: GlideCurve::Exp,
            attack_ms: 2.5,
            decay_k: 4.6,
            h2: 0.14,
            harm_decay: 5.5,
            end_fade_ms: 12.0,
            ..ToneOpts::default()
        },
    );
    add_glide_tone(
        &mut b,
        0.0,
        52.0,
        587.33,
        587.33,
        0.15,
        ToneOpts {
            curve: GlideCurve::Exp,
            attack_ms: 2.5,
            decay_k: 4.6,
            h2: 0.14,
            harm_decay: 5.5,
            end_fade_ms: 12.0,
            ..ToneOpts::default()
        },
    );
    add_glide_tone(
        &mut b,
        56.0,
        158.0,
        440.0,
        440.0,
        0.14,
        ToneOpts {
            curve: GlideCurve::Exp,
            attack_ms: 3.5,
            decay_k: 3.3,
            h2: 0.12,
            harm_decay: 6.5,
            end_fade_ms: 32.0,
            ..ToneOpts::default()
        },
    );
    add_glide_tone(
        &mut b,
        56.0,
        158.0,
        293.66,
        293.66,
        0.17,
        ToneOpts {
            curve: GlideCurve::Exp,
            attack_ms: 3.5,
            decay_k: 3.3,
            h2: 0.12,
            harm_decay: 6.5,
            end_fade_ms: 34.0,
            ..ToneOpts::default()
        },
    );
    add_filtered_noise(&mut b, 54.0, 8.0, 1200.0, 2.2, 0.055, 1.0);
    soft_limit(b)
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
    fn finalized_cues_match_expected_durations_and_join_differs_from_leave() {
        let player = CuePlayer::new();
        let ms = |k: CueKind| (player.clips[k as usize].len() * 1000) / INTERNAL_SAMPLE_RATE as usize;
        assert!(ms(CueKind::PttOn) <= 40);
        assert!(ms(CueKind::PttOff) <= 40);
        assert_eq!(ms(CueKind::TextMessage), 76);
        assert_eq!(ms(CueKind::UserJoin), 170);
        assert_eq!(ms(CueKind::UserLeave), 175);
        assert_eq!(ms(CueKind::Connected), 360);
        assert_eq!(ms(CueKind::Disconnected), 360);

        let join = &player.clips[CueKind::UserJoin as usize];
        let leave = &player.clips[CueKind::UserLeave as usize];
        let diff_energy: f32 = join
            .iter()
            .zip(leave.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum();
        assert!(diff_energy > 10.0, "UserJoin and UserLeave must sound clearly distinct");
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
