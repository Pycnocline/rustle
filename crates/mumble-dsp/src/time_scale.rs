use std::collections::VecDeque;
use std::f32::consts::PI;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TimeScaleAction {
    #[default]
    Normal,
    Accelerate,
    PreemptiveExpand,
}

/// WebRTC NetEQ-inspired pitch-preserving WSOLA time-scale modifier at 48 kHz mono.
/// Zero heap allocations on the real-time hot path.
pub struct WsolaTimeScaler {
    work: Vec<f32>,
    out: Vec<f32>,
    cooldown_ticks: u8,
}

impl Default for WsolaTimeScaler {
    fn default() -> Self {
        Self::new()
    }
}

impl WsolaTimeScaler {
    /// Minimum pitch period at 48 kHz (`120` samples = `2.5 ms` = `400 Hz`).
    const MIN_LAG: usize = 120;
    /// Maximum pitch period for Accelerate (`600` samples = `12.5 ms` = `80 Hz`).
    const MAX_LAG_ACCEL: usize = 600;
    /// Maximum pitch period for Preemptive Expand (`480` samples = `10 ms` = `100 Hz`).
    const MAX_LAG_EXPAND: usize = 480;
    /// Cross-correlation comparison window (`480` samples = `10 ms`).
    const CORR_WIN: usize = 480;
    /// Silent cut/expand chunk size (`240` samples = `5 ms`).
    const SILENT_STEP: usize = 240;
    /// Below `-45 dBFS` linear RMS, skip pitch search and crossfade smoothly.
    const SILENCE_RMS: f32 = 0.0056;
    /// Minimum Normalized Cross-Correlation required to splice without artifacts.
    const MIN_NCC: f32 = 0.50;
    const CAP: usize = 2880;

    pub fn new() -> Self {
        Self {
            work: Vec::with_capacity(Self::CAP),
            out: Vec::with_capacity(Self::CAP),
            cooldown_ticks: 0,
        }
    }

    pub fn reset(&mut self) {
        self.work.clear();
        self.out.clear();
        self.cooldown_ticks = 0;
    }

    #[inline]
    pub fn tick_cooldown(&mut self) {
        self.cooldown_ticks = self.cooldown_ticks.saturating_sub(1);
    }

    /// Attempts to shorten `fifo` by one pitch period without altering pitch.
    /// Returns the number of samples removed (`0` if unsuitable or in cooldown).
    pub fn try_accelerate(&mut self, fifo: &mut VecDeque<f32>) -> usize {
        if self.cooldown_ticks > 0 || fifo.len() < 1440 {
            return 0;
        }
        let n = fifo.len().min(Self::CAP);
        self.work.clear();
        self.work.extend(fifo.iter().take(n).copied());

        let rms = slice_rms(&self.work[..Self::CORR_WIN + Self::MIN_LAG]);
        let lag = if rms < Self::SILENCE_RMS {
            Self::SILENT_STEP
        } else {
            let max_lag = Self::MAX_LAG_ACCEL.min(n.saturating_sub(Self::CORR_WIN + 16));
            if max_lag <= Self::MIN_LAG {
                return 0;
            }
            match find_best_pitch_lag(&self.work, Self::CORR_WIN, Self::MIN_LAG, max_lag) {
                Some((p, corr)) if corr >= Self::MIN_NCC => p,
                _ => return 0,
            }
        };

        // Splice `[0..lag)` crossfaded with `[lag..2*lag)`, dropping `lag` samples
        // Preserve the earliest `overlap_start` samples before overlap so output matches phase cleanly
        let overlap_start = 48usize.min(n.saturating_sub(lag * 2));
        let a_start = overlap_start;
        let b_start = a_start + lag;
        if b_start + lag > n {
            return 0;
        }

        self.out.clear();
        self.out.extend_from_slice(&self.work[..a_start]);
        let inv_lag = 1.0 / lag as f32;
        for i in 0..lag {
            let fade_out = 0.5 * (1.0 + (PI * i as f32 * inv_lag).cos());
            let fade_in = 1.0 - fade_out;
            let mixed = self.work[a_start + i] * fade_out + self.work[b_start + i] * fade_in;
            self.out.push(mixed);
        }
        self.out.extend_from_slice(&self.work[(b_start + lag)..]);

        // Replace `fifo[..n]` with `self.out[..n - lag]`
        for _ in 0..n {
            fifo.pop_front();
        }
        // Push tail then rotate? No—fifo still has trailing samples past `n`!
        // Keep allocation-free by draining tail into nothing? Usually fifo.len() <= CAP (2880 = 60ms).
        if fifo.is_empty() {
            fifo.extend(self.out.iter().copied());
        } else {
            // Rare >60 ms overflow: preserve remaining tail cleanly
            let rem_start = self.out.len();
            self.out.extend(fifo.drain(..));
            fifo.extend(self.out[..rem_start].iter().copied());
            fifo.extend(self.out[rem_start..].iter().copied());
        }

        self.cooldown_ticks = 4;
        lag
    }

    /// Attempts to lengthen `fifo` by one pitch period without altering pitch.
    /// Returns the number of samples inserted (`0` if unsuitable or in cooldown).
    pub fn try_preemptive_expand(&mut self, fifo: &mut VecDeque<f32>) -> usize {
        if self.cooldown_ticks > 0 || fifo.len() < 960 {
            return 0;
        }
        let n = fifo.len().min(Self::CAP);
        self.work.clear();
        self.work.extend(fifo.iter().take(n).copied());

        // Analyze pitch near the end of `work` (at tail_base..n)
        let tail_check = n.min(Self::CORR_WIN + Self::MIN_LAG);
        let rms = slice_rms(&self.work[(n - tail_check)..n]);
        let lag = if rms < Self::SILENCE_RMS {
            Self::SILENT_STEP
        } else {
            let max_lag = Self::MAX_LAG_EXPAND.min((n / 2).saturating_sub(16));
            if max_lag <= Self::MIN_LAG {
                return 0;
            }
            // Reverse view conceptually: correlate two segments ending near tail
            let search_win = n.min(Self::CORR_WIN + max_lag);
            let sub = &self.work[(n - search_win)..];
            let corr_len = Self::CORR_WIN.min(sub.len().saturating_sub(max_lag));
            if corr_len < 160 {
                return 0;
            }
            match find_best_pitch_lag_tail(sub, corr_len, Self::MIN_LAG, max_lag) {
                Some((p, corr)) if corr >= Self::MIN_NCC => p,
                _ => return 0,
            }
        };

        if lag * 2 > n {
            return 0;
        }
        // Repeat one pitch period before the tail: keep [0..n - lag], crossfade [n - 2*lag..n - lag]
        // with [n - lag..n], then append [n - lag..n]
        let keep_end = n - lag;
        let pre_start = n - 2 * lag;

        self.out.clear();
        self.out.extend_from_slice(&self.work[..pre_start]);
        // First copy [pre_start..keep_end] once
        self.out.extend_from_slice(&self.work[pre_start..keep_end]);
        // Then crossfade overlap-insert one pitch period fading from tail back into repeated period
        let inv_lag = 1.0 / lag as f32;
        for i in 0..lag {
            let fade_in = 0.5 * (1.0 - (PI * i as f32 * inv_lag).cos());
            let fade_out = 1.0 - fade_in;
            // Start smoothly from end-of-period (`work[keep_end + i]`) back to (`work[pre_start + i]`)
            let mixed = self.work[keep_end + i] * fade_out + self.work[pre_start + i] * fade_in;
            self.out.push(mixed);
        }
        // And append final tail [keep_end..n]
        self.out.extend_from_slice(&self.work[keep_end..n]);

        for _ in 0..n {
            fifo.pop_front();
        }
        if fifo.is_empty() {
            fifo.extend(self.out.iter().copied());
        } else {
            let rem_start = self.out.len();
            self.out.extend(fifo.drain(..));
            fifo.extend(self.out[..rem_start].iter().copied());
            fifo.extend(self.out[rem_start..].iter().copied());
        }

        self.cooldown_ticks = 4;
        lag
    }
}

#[inline]
fn slice_rms(s: &[f32]) -> f32 {
    if s.is_empty() {
        return 0.0;
    }
    let sq: f32 = s.iter().map(|&x| x * x).sum();
    (sq / s.len() as f32).sqrt()
}

fn find_best_pitch_lag(
    buf: &[f32],
    win: usize,
    min_lag: usize,
    max_lag: usize,
) -> Option<(usize, f32)> {
    if buf.len() < win + max_lag {
        return None;
    }
    let a = &buf[..win];
    let mut best_lag = min_lag;
    let mut best_corr = -1.0f32;

    // Stage 1: coarse search stride 4
    let mut lag = min_lag;
    while lag <= max_lag {
        let corr = ncc_decimated(a, &buf[lag..lag + win], 2);
        if corr > best_corr {
            best_corr = corr;
            best_lag = lag;
        }
        lag += 4;
    }

    // Stage 2: refine +-4 samples at full resolution
    let lo = best_lag.saturating_sub(4).max(min_lag);
    let hi = (best_lag + 4).min(max_lag);
    let mut fine_best_lag = best_lag;
    let mut fine_best_corr = -1.0f32;
    for l in lo..=hi {
        let corr = ncc_decimated(a, &buf[l..l + win], 1);
        if corr > fine_best_corr {
            fine_best_corr = corr;
            fine_best_lag = l;
        }
    }
    Some((fine_best_lag, fine_best_corr))
}

fn find_best_pitch_lag_tail(
    buf: &[f32],
    win: usize,
    min_lag: usize,
    max_lag: usize,
) -> Option<(usize, f32)> {
    if buf.len() < win + max_lag {
        return None;
    }
    let tail_start = buf.len() - win;
    let a = &buf[tail_start..];
    let mut best_lag = min_lag;
    let mut best_corr = -1.0f32;

    let mut lag = min_lag;
    while lag <= max_lag {
        let b_start = tail_start - lag;
        let corr = ncc_decimated(a, &buf[b_start..b_start + win], 2);
        if corr > best_corr {
            best_corr = corr;
            best_lag = lag;
        }
        lag += 4;
    }

    let lo = best_lag.saturating_sub(4).max(min_lag);
    let hi = (best_lag + 4).min(max_lag);
    let mut fine_best_lag = best_lag;
    let mut fine_best_corr = -1.0f32;
    for l in lo..=hi {
        let b_start = tail_start - l;
        let corr = ncc_decimated(a, &buf[b_start..b_start + win], 1);
        if corr > fine_best_corr {
            fine_best_corr = corr;
            fine_best_lag = l;
        }
    }
    Some((fine_best_lag, fine_best_corr))
}

#[inline]
fn ncc_decimated(a: &[f32], b: &[f32], stride: usize) -> f32 {
    let mut num = 0.0f32;
    let mut ea = 0.0f32;
    let mut eb = 0.0f32;
    let mut i = 0;
    let len = a.len().min(b.len());
    while i < len {
        let va = a[i];
        let vb = b[i];
        num += va * vb;
        ea += va * va;
        eb += vb * vb;
        i += stride;
    }
    let denom = (ea * eb).sqrt();
    if denom > 1e-12 {
        num / denom
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    fn estimate_freq_zero_crossing(samples: &[f32], sample_rate: f32) -> f32 {
        let mut crossings = 0usize;
        let mut first = None;
        let mut last = 0usize;
        for w in samples.windows(2).enumerate() {
            let (idx, pair) = w;
            if pair[0] <= 0.0 && pair[1] > 0.0 {
                if first.is_none() {
                    first = Some(idx);
                }
                last = idx;
                crossings += 1;
            }
        }
        let span = last.saturating_sub(first.unwrap_or(0));
        if crossings < 2 || span == 0 {
            return 0.0;
        }
        (crossings - 1) as f32 * sample_rate / span as f32
    }

    #[test]
    fn wsola_accelerate_shortens_fifo_without_changing_pitch_or_popping() {
        let mut scaler = WsolaTimeScaler::new();
        let mut fifo = VecDeque::with_capacity(2400);
        for i in 0..1920usize {
            let t = i as f32 / 48_000.0;
            // 200 Hz harmonic speech-like wave -> exact pitch period = 240 samples @ 48 kHz
            let s = 0.25 * (TAU * 200.0 * t).sin() + 0.12 * (TAU * 400.0 * t).sin();
            fifo.push_back(s);
        }

        let removed = scaler.try_accelerate(&mut fifo);
        assert!(
            (236..=244).contains(&removed) || removed == 480,
            "expected pitch-locked removal (~240 or 480), got {removed}"
        );
        assert_eq!(fifo.len(), 1920 - removed);

        let out: Vec<f32> = fifo.iter().copied().collect();
        let max_step = out
            .windows(2)
            .map(|w| (w[1] - w[0]).abs())
            .fold(0.0f32, f32::max);
        assert!(max_step < 0.08, "expected smooth splice without click, max_step={max_step}");

        let f_out = estimate_freq_zero_crossing(&out[100..], 48_000.0);
        assert!(
            (f_out - 200.0).abs() < 6.0,
            "pitch must remain near 200 Hz, got {f_out}"
        );
    }

    #[test]
    fn wsola_preemptive_expand_lengthens_fifo_without_changing_pitch() {
        let mut scaler = WsolaTimeScaler::new();
        let mut fifo = VecDeque::with_capacity(1920);
        for i in 0..1200usize {
            let t = i as f32 / 48_000.0;
            let s = 0.25 * (TAU * 200.0 * t).sin() + 0.12 * (TAU * 400.0 * t).sin();
            fifo.push_back(s);
        }

        let inserted = scaler.try_preemptive_expand(&mut fifo);
        assert!(
            (236..=244).contains(&inserted) || inserted == 480,
            "expected pitch-locked insertion (~240 or 480), got {inserted}"
        );
        assert_eq!(fifo.len(), 1200 + inserted);

        let out: Vec<f32> = fifo.iter().copied().collect();
        let max_step = out
            .windows(2)
            .map(|w| (w[1] - w[0]).abs())
            .fold(0.0f32, f32::max);
        assert!(max_step < 0.08, "expected smooth expand without click, max_step={max_step}");

        let f_out = estimate_freq_zero_crossing(&out[100..], 48_000.0);
        assert!(
            (f_out - 200.0).abs() < 6.0,
            "pitch must remain near 200 Hz, got {f_out}"
        );
    }
}
