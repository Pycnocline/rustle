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

    pub const fn config_key(&self) -> &'static str {
        match self {
            Self::MuteOn => "mute_on",
            Self::MuteOff => "mute_off",
            Self::DeafOn => "deaf_on",
            Self::DeafOff => "deaf_off",
            Self::PttOn => "ptt_on",
            Self::PttOff => "ptt_off",
            Self::Connected => "connected",
            Self::Disconnected => "disconnected",
            Self::UserJoin => "user_join",
            Self::UserLeave => "user_leave",
            Self::TextMessage => "text_message",
            Self::RecordingStart => "recording_start",
            Self::RecordingStop => "recording_stop",
        }
    }

    pub fn from_config_key(key: &str) -> Option<Self> {
        match key {
            "mute_on" => Some(Self::MuteOn),
            "mute_off" => Some(Self::MuteOff),
            "deaf_on" => Some(Self::DeafOn),
            "deaf_off" => Some(Self::DeafOff),
            "ptt_on" => Some(Self::PttOn),
            "ptt_off" => Some(Self::PttOff),
            "connected" => Some(Self::Connected),
            "disconnected" => Some(Self::Disconnected),
            "user_join" => Some(Self::UserJoin),
            "user_leave" => Some(Self::UserLeave),
            "text_message" => Some(Self::TextMessage),
            "recording_start" => Some(Self::RecordingStart),
            "recording_stop" => Some(Self::RecordingStop),
            _ => None,
        }
    }

    pub const fn from_index(idx: usize) -> Option<Self> {
        match idx {
            0 => Some(Self::MuteOn),
            1 => Some(Self::MuteOff),
            2 => Some(Self::DeafOn),
            3 => Some(Self::DeafOff),
            4 => Some(Self::PttOn),
            5 => Some(Self::PttOff),
            6 => Some(Self::Connected),
            7 => Some(Self::Disconnected),
            8 => Some(Self::UserJoin),
            9 => Some(Self::UserLeave),
            10 => Some(Self::TextMessage),
            11 => Some(Self::RecordingStart),
            12 => Some(Self::RecordingStop),
            _ => None,
        }
    }
}

pub fn render_builtin_cue(kind: CueKind) -> Vec<f32> {
    match kind {
        CueKind::MuteOn => render_mute_on(),
        CueKind::MuteOff => render_mute_off(),
        CueKind::DeafOn => render_deaf_on(),
        CueKind::DeafOff => render_deaf_off(),
        CueKind::PttOn => render_ptt_on(),
        CueKind::PttOff => render_ptt_off(),
        CueKind::Connected => render_connected(),
        CueKind::Disconnected => render_disconnected(),
        CueKind::UserJoin => render_user_join(),
        CueKind::UserLeave => render_user_leave(),
        CueKind::TextMessage => render_text_message(),
        CueKind::RecordingStart => render_recording_start(),
        CueKind::RecordingStop => render_recording_stop(),
    }
}

const MAX_CUE_WAV_FILE_BYTES: u64 = 16 * 1024 * 1024;
const MAX_CUE_SAMPLES_48K: usize = (INTERNAL_SAMPLE_RATE as usize) * 5;

/// Decodes a RIFF/WAVE file from disk into bounded mono 48 kHz f32 PCM (max 5 s).
pub fn decode_wav_cue_48k(path: &std::path::Path) -> Result<Vec<f32>, String> {
    let meta = std::fs::metadata(path).map_err(|e| format!("Failed to inspect WAV file: {e}"))?;
    if !meta.is_file() {
        return Err("Selected path is not a regular file".to_owned());
    }
    if meta.len() > MAX_CUE_WAV_FILE_BYTES {
        return Err("WAV file exceeds 16 MiB limit".to_owned());
    }
    let bytes = std::fs::read(path).map_err(|e| format!("Failed to read WAV file: {e}"))?;
    decode_wav_cue_48k_bytes(&bytes)
}

/// Decodes RIFF/WAVE bytes (PCM 8/16/24/32-bit or IEEE float 32-bit, 1–8 ch, 8–192 kHz)
/// into mono 48 kHz f32 samples capped at 5 seconds with soft limiting and tail fade-out.
pub fn decode_wav_cue_48k_bytes(bytes: &[u8]) -> Result<Vec<f32>, String> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("Invalid WAV header (expected RIFF/WAVE)".to_owned());
    }

    let mut pos = 12usize;
    let mut format_tag: Option<u16> = None;
    let mut channels: u16 = 0;
    let mut sample_rate: u32 = 0;
    let mut bits_per_sample: u16 = 0;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let chunk_id = &bytes[pos..pos + 4];
        let chunk_size = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        let payload_start = pos + 8;
        let payload_end = payload_start
            .checked_add(chunk_size)
            .ok_or_else(|| "WAV chunk size overflow".to_owned())?;
        if payload_end > bytes.len() {
            if chunk_id == b"data" && payload_start < bytes.len() {
                data_slice = Some(&bytes[payload_start..]);
                break;
            }
            return Err("Truncated WAV chunk".to_owned());
        }
        let payload = &bytes[payload_start..payload_end];
        if chunk_id == b"fmt " {
            if payload.len() < 16 {
                return Err("Truncated WAV fmt chunk".to_owned());
            }
            let raw_tag = u16::from_le_bytes([payload[0], payload[1]]);
            channels = u16::from_le_bytes([payload[2], payload[3]]);
            sample_rate = u32::from_le_bytes([payload[4], payload[5], payload[6], payload[7]]);
            bits_per_sample = u16::from_le_bytes([payload[14], payload[15]]);
            // Handle WAVE_FORMAT_EXTENSIBLE (0xFFFE) subformat GUID first 2 bytes.
            format_tag = Some(if raw_tag == 0xFFFE && payload.len() >= 26 {
                u16::from_le_bytes([payload[24], payload[25]])
            } else {
                raw_tag
            });
        } else if chunk_id == b"data" {
            data_slice = Some(payload);
        }
        pos = payload_end.saturating_add(chunk_size & 1);
    }

    let tag = format_tag.ok_or_else(|| "Missing WAV fmt chunk".to_owned())?;
    let data = data_slice.ok_or_else(|| "Missing WAV data chunk".to_owned())?;
    if !(1..=8).contains(&channels) {
        return Err(format!("Unsupported channel count: {channels}"));
    }
    if !(8_000..=192_000).contains(&sample_rate) {
        return Err(format!("Unsupported sample rate: {sample_rate} Hz"));
    }

    let bytes_per_sample = match (tag, bits_per_sample) {
        (1, 8) => 1usize,
        (1, 16) => 2,
        (1, 24) => 3,
        (1, 32) => 4,
        (3, 32) => 4,
        _ => {
            return Err(format!(
                "Unsupported WAV format (tag={tag}, bits={bits_per_sample})"
            ));
        }
    };

    let ch = channels as usize;
    let frame_bytes = ch * bytes_per_sample;
    let total_frames = data.len() / frame_bytes;
    if total_frames == 0 {
        return Err("WAV audio data is empty".to_owned());
    }

    // Read only enough source frames to fill 5 s at 48 kHz (+ small filter margin).
    let max_src_frames = ((MAX_CUE_SAMPLES_48K as u64) * (sample_rate as u64))
        .div_ceil(INTERNAL_SAMPLE_RATE as u64) as usize
        + 64;
    let read_frames = total_frames.min(max_src_frames);
    let mut mono = Vec::with_capacity(read_frames);
    let inv_ch = 1.0 / (ch as f32);

    for f in 0..read_frames {
        let base = f * frame_bytes;
        let mut acc = 0.0f32;
        for c in 0..ch {
            let off = base + c * bytes_per_sample;
            let sample = match (tag, bits_per_sample) {
                (1, 8) => (data[off] as f32 - 128.0) / 128.0,
                (1, 16) => i16::from_le_bytes([data[off], data[off + 1]]) as f32 / 32768.0,
                (1, 24) => {
                    let raw = (data[off] as i32)
                        | ((data[off + 1] as i32) << 8)
                        | ((data[off + 2] as i32) << 16);
                    let signed = if (raw & 0x0080_0000) != 0 {
                        raw | !0x00FF_FFFF
                    } else {
                        raw
                    };
                    signed as f32 / 8_388_608.0
                }
                (1, 32) => {
                    i32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]])
                        as f32
                        / 2_147_483_648.0
                }
                (3, 32) => {
                    let v = f32::from_le_bytes([
                        data[off],
                        data[off + 1],
                        data[off + 2],
                        data[off + 3],
                    ]);
                    if v.is_finite() { v } else { 0.0 }
                }
                _ => 0.0,
            };
            acc += sample;
        }
        mono.push(acc * inv_ch);
    }

    let mut out = if sample_rate == INTERNAL_SAMPLE_RATE {
        mono
    } else {
        let mut resampler =
            crate::resampler::StreamingResampler::new(sample_rate, INTERNAL_SAMPLE_RATE, 1, 2048);
        let est_cap = (((mono.len() as u64) * (INTERNAL_SAMPLE_RATE as u64))
            / (sample_rate as u64)
            + 64)
            .min(MAX_CUE_SAMPLES_48K as u64) as usize;
        let mut resampled = Vec::with_capacity(est_cap);
        let mut scratch = [0.0f32; 2048];
        for chunk in mono.chunks(1024) {
            resampler.push_interleaved(chunk);
            loop {
                let n = resampler.pop_available(&mut scratch);
                if n == 0 {
                    break;
                }
                resampled.extend_from_slice(&scratch[..n]);
                if resampled.len() >= MAX_CUE_SAMPLES_48K {
                    break;
                }
            }
            if resampled.len() >= MAX_CUE_SAMPLES_48K {
                break;
            }
        }
        resampled
    };

    if out.is_empty() {
        return Err("Decoded WAV cue is empty".to_owned());
    }
    if out.len() > MAX_CUE_SAMPLES_48K {
        out.truncate(MAX_CUE_SAMPLES_48K);
    }

    // Apply gentle 5 ms tail fade-out so clipped files never click.
    let fade_len = ((INTERNAL_SAMPLE_RATE as usize) * 5 / 1000).min(out.len());
    let start = out.len() - fade_len;
    for i in 0..fade_len {
        let g = 1.0 - (i as f32) / (fade_len.max(1) as f32);
        out[start + i] *= g;
    }

    let mut limited = soft_limit(out);
    limited.shrink_to_fit();
    Ok(limited)
}

pub const fn builtin_cue_duration_ms(kind: CueKind) -> u64 {
    match kind {
        CueKind::MuteOn => 125,
        CueKind::MuteOff => 130,
        CueKind::DeafOn => 185,
        CueKind::DeafOff => 190,
        CueKind::PttOn => 28,
        CueKind::PttOff => 32,
        CueKind::Connected => 360,
        CueKind::Disconnected => 360,
        CueKind::UserJoin => 170,
        CueKind::UserLeave => 175,
        CueKind::TextMessage => 76,
        CueKind::RecordingStart => 210,
        CueKind::RecordingStop => 215,
    }
}

const CUE_PAIR_FADE_SAMPLES: u16 = 144; // 3 ms @ 48 kHz

#[derive(Clone, Copy)]
struct ActiveCueSlot {
    kind: usize,
    offset: usize,
    gain: f32,
    fade_out_total: u16,
    fade_out_rem: u16,
}

/// Lock-free, zero-RT-allocation synthesized PCM UI cue generator at 48 kHz mono/stereo.
pub struct CuePlayer {
    clips: [Vec<f32>; CueKind::COUNT],
    slots: [Option<ActiveCueSlot>; 6],
    oneshot_clip: Vec<f32>,
    oneshot_slot: Option<(usize, f32)>,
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
            slots: [None; 6],
            oneshot_clip: Vec::new(),
            oneshot_slot: None,
        }
    }

    pub fn set_custom_clip(&mut self, kind: CueKind, samples_48k: Option<Vec<f32>>) {
        let idx = kind as usize;
        for slot in &mut self.slots {
            if matches!(slot, Some(s) if s.kind == idx) {
                *slot = None;
            }
        }
        let mut next = samples_48k.unwrap_or_else(|| render_builtin_cue(kind));
        next.shrink_to_fit();
        self.clips[idx] = next;
    }

    pub fn clip_duration_ms(&self, kind: CueKind) -> u64 {
        ((self.clips[kind as usize].len() as u64) * 1000) / (INTERNAL_SAMPLE_RATE as u64)
    }

    const fn paired_cancel_group(kind: CueKind) -> Option<u8> {
        match kind {
            CueKind::MuteOn | CueKind::MuteOff | CueKind::DeafOn | CueKind::DeafOff => Some(1),
            CueKind::PttOn | CueKind::PttOff => Some(2),
            CueKind::RecordingStart | CueKind::RecordingStop => Some(3),
            _ => None,
        }
    }

    pub fn trigger(&mut self, kind: CueKind, volume: f32) {
        let gain = volume.clamp(0.0, 1.5);
        if gain <= 1e-4 {
            return;
        }
        let target_idx = kind as usize;
        let target_group = Self::paired_cancel_group(kind);
        if target_group.is_some() {
            for slot_opt in &mut self.slots {
                if let Some(active) = slot_opt.as_mut() {
                    let same_group = CueKind::from_index(active.kind)
                        .and_then(Self::paired_cancel_group)
                        == target_group;
                    if same_group && active.fade_out_rem == 0 {
                        active.fade_out_total = CUE_PAIR_FADE_SAMPLES;
                        active.fade_out_rem = CUE_PAIR_FADE_SAMPLES;
                    }
                }
            }
        }
        let slot = ActiveCueSlot {
            kind: target_idx,
            offset: 0,
            gain,
            fade_out_total: 0,
            fade_out_rem: 0,
        };
        if let Some(free) = self.slots.iter_mut().find(|s| s.is_none()) {
            *free = Some(slot);
        } else if let Some(fading) = self
            .slots
            .iter_mut()
            .filter(|s| s.is_some_and(|c| c.fade_out_rem > 0))
            .min_by_key(|s| s.map_or(u16::MAX, |c| c.fade_out_rem))
        {
            *fading = Some(slot);
        } else if let Some(oldest) = self
            .slots
            .iter_mut()
            .max_by_key(|s| s.map_or(0, |c| c.offset))
        {
            // Overwrite furthest-progressed slot so rapid key toggling stays crisp.
            *oldest = Some(slot);
        }
    }

    pub fn trigger_oneshot(&mut self, samples_48k: Vec<f32>, volume: f32) {
        let gain = volume.clamp(0.0, 1.5);
        if gain <= 1e-4 || samples_48k.is_empty() {
            return;
        }
        self.oneshot_clip = samples_48k;
        self.oneshot_slot = Some((0, gain));
    }

    pub fn is_active(&self) -> bool {
        self.oneshot_slot.is_some() || self.slots.iter().any(|s| s.is_some())
    }

    pub fn clear(&mut self) {
        self.slots = [None; 6];
        self.oneshot_slot = None;
        self.oneshot_clip.clear();
        self.oneshot_clip.shrink_to_fit();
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
            let mut finished = false;
            for i in 0..n {
                let mut s = clip[slot.offset + i] * slot.gain;
                if slot.fade_out_rem > 0 {
                    let fade = slot.fade_out_rem as f32 / slot.fade_out_total.max(1) as f32;
                    s *= fade;
                    slot.fade_out_rem -= 1;
                    if slot.fade_out_rem == 0 {
                        let l = (out_stereo[i * 2] + s).clamp(-0.98, 0.98);
                        let r = (out_stereo[i * 2 + 1] + s).clamp(-0.98, 0.98);
                        out_stereo[i * 2] = l;
                        out_stereo[i * 2 + 1] = r;
                        finished = true;
                        break;
                    }
                }
                let l = (out_stereo[i * 2] + s).clamp(-0.98, 0.98);
                let r = (out_stereo[i * 2 + 1] + s).clamp(-0.98, 0.98);
                out_stereo[i * 2] = l;
                out_stereo[i * 2 + 1] = r;
            }
            if finished {
                *slot_opt = None;
            } else {
                slot.offset += n;
                if slot.offset >= clip.len() {
                    *slot_opt = None;
                } else {
                    *slot_opt = Some(slot);
                }
            }
        }
        if let Some((mut offset, gain)) = self.oneshot_slot {
            let avail = self.oneshot_clip.len().saturating_sub(offset);
            let n = avail.min(FRAME_SAMPLES_10MS);
            for i in 0..n {
                let s = self.oneshot_clip[offset + i] * gain;
                let l = (out_stereo[i * 2] + s).clamp(-0.98, 0.98);
                let r = (out_stereo[i * 2 + 1] + s).clamp(-0.98, 0.98);
                out_stereo[i * 2] = l;
                out_stereo[i * 2 + 1] = r;
            }
            offset += n;
            if offset >= self.oneshot_clip.len() {
                self.oneshot_slot = None;
                self.oneshot_clip.clear();
                self.oneshot_clip.shrink_to_fit();
            } else {
                self.oneshot_slot = Some((offset, gain));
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

    fn make_wav_pcm16_mono(sr: u32, samples: &[i16]) -> Vec<u8> {
        let data_bytes = (samples.len() * 2) as u32;
        let mut out = Vec::with_capacity(44 + data_bytes as usize);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        out.extend_from_slice(b"WAVEfmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes()); // PCM
        out.extend_from_slice(&1u16.to_le_bytes()); // mono
        out.extend_from_slice(&sr.to_le_bytes());
        out.extend_from_slice(&(sr * 2).to_le_bytes());
        out.extend_from_slice(&2u16.to_le_bytes());
        out.extend_from_slice(&16u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_bytes.to_le_bytes());
        for &s in samples {
            out.extend_from_slice(&s.to_le_bytes());
        }
        out
    }

    fn make_wav_f32_stereo(sr: u32, frames: usize) -> Vec<u8> {
        let data_bytes = (frames * 8) as u32;
        let mut out = Vec::with_capacity(56 + data_bytes as usize);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(48 + data_bytes).to_le_bytes());
        out.extend_from_slice(b"WAVE");
        // Insert an unknown JUNK chunk to ensure chunk skipping works.
        out.extend_from_slice(b"JUNK");
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&[0u8; 4]);
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&3u16.to_le_bytes()); // IEEE float
        out.extend_from_slice(&2u16.to_le_bytes()); // stereo
        out.extend_from_slice(&sr.to_le_bytes());
        out.extend_from_slice(&(sr * 8).to_le_bytes());
        out.extend_from_slice(&8u16.to_le_bytes());
        out.extend_from_slice(&32u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_bytes.to_le_bytes());
        for i in 0..frames {
            let v = (2.0 * PI * 440.0 * (i as f32) / (sr as f32)).sin() * 0.4;
            out.extend_from_slice(&v.to_le_bytes());
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    #[test]
    fn wav_decoder_handles_pcm16_float_stereo_resample_and_rejects_bad_headers() {
        let src: Vec<i16> = (0..4800)
            .map(|i| ((2.0 * PI * 500.0 * (i as f32) / 48_000.0).sin() * 12000.0) as i16)
            .collect();
        let wav16 = make_wav_pcm16_mono(48_000, &src);
        let pcm = decode_wav_cue_48k_bytes(&wav16).expect("decode 48k pcm16");
        assert_eq!(pcm.len(), 4800);
        assert!(pcm.iter().all(|s| s.is_finite() && s.abs() <= 1.0));

        let wav_f32 = make_wav_f32_stereo(44_100, 4410);
        let resampled = decode_wav_cue_48k_bytes(&wav_f32).expect("decode 44.1k f32 stereo");
        assert!(resampled.len() > 4000 && resampled.len() < 5200);
        assert!(resampled.iter().all(|s| s.is_finite() && s.abs() <= 1.0));

        assert!(decode_wav_cue_48k_bytes(b"NOT_A_WAV").is_err());
        assert!(decode_wav_cue_48k_bytes(&make_wav_pcm16_mono(48_000, &[])).is_err());
    }

    #[test]
    fn custom_clip_replace_reset_and_oneshot_work() {
        let mut player = CuePlayer::new();
        let orig_ms = player.clip_duration_ms(CueKind::TextMessage);
        player.set_custom_clip(CueKind::TextMessage, Some(vec![0.25; 9600]));
        assert_eq!(player.clip_duration_ms(CueKind::TextMessage), 200);
        player.set_custom_clip(CueKind::TextMessage, None);
        assert_eq!(player.clip_duration_ms(CueKind::TextMessage), orig_ms);

        player.trigger_oneshot(vec![0.3; 960], 0.5);
        assert!(player.is_active());
        let mut buf = [0.0f32; FRAME_SAMPLES_20MS];
        player.mix_into_stereo_10ms(&mut buf);
        assert!(buf[0].abs() > 0.1);
        assert!(player.is_active());
        player.mix_into_stereo_10ms(&mut buf);
        assert!(!player.is_active());
    }

    #[test]
    fn paired_cues_fade_out_while_event_cues_layer_and_durations_match() {
        let mut player = CuePlayer::new();
        for idx in 0..CueKind::COUNT {
            let kind = CueKind::from_index(idx).unwrap();
            assert_eq!(
                builtin_cue_duration_ms(kind),
                player.clip_duration_ms(kind),
                "duration mismatch for {kind:?}"
            );
        }

        player.trigger(CueKind::MuteOn, 1.0);
        player.trigger(CueKind::MuteOff, 1.0);
        let mut buf = [0.0f32; FRAME_SAMPLES_20MS];
        player.mix_into_stereo_10ms(&mut buf);
        let active_kinds: Vec<usize> = player.slots.iter().flatten().map(|s| s.kind).collect();
        assert_eq!(active_kinds, vec![CueKind::MuteOff as usize]);

        player.trigger(CueKind::DeafOn, 1.0);
        player.mix_into_stereo_10ms(&mut buf);
        let active_kinds: Vec<usize> = player.slots.iter().flatten().map(|s| s.kind).collect();
        assert_eq!(active_kinds, vec![CueKind::DeafOn as usize]);

        player.trigger(CueKind::PttOn, 1.0);
        player.trigger(CueKind::PttOff, 1.0);
        player.trigger(CueKind::RecordingStart, 1.0);
        player.trigger(CueKind::RecordingStop, 1.0);
        player.trigger(CueKind::UserJoin, 1.0);
        player.trigger(CueKind::UserJoin, 1.0);
        player.mix_into_stereo_10ms(&mut buf);
        let active_kinds: Vec<usize> = player.slots.iter().flatten().map(|s| s.kind).collect();
        assert_eq!(active_kinds.len(), 5);
        assert!(active_kinds.contains(&(CueKind::DeafOn as usize)));
        assert!(active_kinds.contains(&(CueKind::PttOff as usize)));
        assert!(active_kinds.contains(&(CueKind::RecordingStop as usize)));
        assert_eq!(
            active_kinds
                .iter()
                .filter(|&&k| k == CueKind::UserJoin as usize)
                .count(),
            2
        );
    }
}
