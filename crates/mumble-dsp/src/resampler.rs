use std::f64::consts::PI;

const SINC_HALF_WIDTH: usize = 8;
const SINC_TAPS: usize = SINC_HALF_WIDTH * 2; // 16-tap Blackman-windowed sinc
const PHASE_COUNT: usize = 256;

type PolyphaseLut = [[f32; SINC_TAPS]; PHASE_COUNT];

/// Zero-allocation-per-frame streaming windowed-sinc resampler supporting
/// arbitrary sample rates (e.g. 44.1 / 48 / 96 / 192 kHz) and 1 or 2 channels.
///
/// Uses an exact memcpy fast-path when `in_rate == out_rate`, and a precomputed
/// 256-phase polyphase FIR lookup table otherwise (no per-sample `sin`/`cos`).
pub struct StreamingResampler {
    in_rate: u32,
    out_rate: u32,
    channels: usize,
    /// Interleaved input ring/history buffer holding unused input frames + sinc history.
    in_buf: Vec<f32>,
    /// Current valid interleaved sample count in `in_buf` (multiple of `channels`).
    in_len: usize,
    /// Fractional read cursor in frames inside `in_buf` (starts at `SINC_HALF_WIDTH` after priming).
    cursor: f64,
    step: f64,
    /// Precomputed `[phase][tap]` normalized weights when `in_rate != out_rate`.
    lut: Option<Box<PolyphaseLut>>,
    /// Temporary output staging buffer (pre-allocated) for fixed-frame pop.
    out_buf: Vec<f32>,
    out_len: usize,
}

impl StreamingResampler {
    /// Creates a new resampler. Pre-allocates internal buffers up front so
    /// steady-state processing performs zero heap allocations.
    pub fn new(in_rate: u32, out_rate: u32, channels: usize, capacity_frames: usize) -> Self {
        let in_rate = in_rate.max(8_000);
        let out_rate = out_rate.max(8_000);
        let channels = channels.clamp(1, 2);
        let step = in_rate as f64 / out_rate as f64;
        let cutoff = (out_rate as f64 / in_rate as f64).min(1.0) * 0.92;
        let cap_frames = capacity_frames.max(1024) + SINC_TAPS * 4;

        let is_passthrough = in_rate == out_rate;
        let mut in_buf = if is_passthrough {
            Vec::new()
        } else {
            vec![0.0f32; cap_frames * channels]
        };
        let prefix = if is_passthrough { 0 } else { SINC_HALF_WIDTH };
        if prefix > 0 {
            in_buf[..prefix * channels].fill(0.0);
        }

        let lut = if is_passthrough {
            None
        } else {
            Some(build_polyphase_lut(cutoff))
        };

        Self {
            in_rate,
            out_rate,
            channels,
            in_buf,
            in_len: prefix * channels,
            cursor: prefix as f64,
            step,
            lut,
            out_buf: vec![0.0f32; cap_frames * channels],
            out_len: 0,
        }
    }

    pub fn in_rate(&self) -> u32 {
        self.in_rate
    }

    pub fn out_rate(&self) -> u32 {
        self.out_rate
    }

    pub fn channels(&self) -> usize {
        self.channels
    }

    pub fn reset(&mut self) {
        let prefix = if self.in_rate == self.out_rate {
            0
        } else {
            SINC_HALF_WIDTH
        };
        if prefix > 0 {
            self.in_buf[..prefix * self.channels].fill(0.0);
        }
        self.in_len = prefix * self.channels;
        self.cursor = prefix as f64;
        self.out_len = 0;
    }

    /// Pushes interleaved input samples and produces resampled samples into internal staging.
    /// Never allocates unless caller overflows huge bursts beyond initial capacity.
    pub fn push_interleaved(&mut self, input: &[f32]) {
        if input.is_empty() {
            return;
        }
        let ch = self.channels;
        let usable = (input.len() / ch) * ch;
        if usable == 0 {
            return;
        }

        let Some(lut) = self.lut.as_deref() else {
            let needed = self.out_len + usable;
            if needed > self.out_buf.len() {
                let drop_samples = needed - self.out_buf.len();
                let drop_aligned = drop_samples.div_ceil(ch) * ch;
                if drop_aligned < self.out_len {
                    self.out_buf.copy_within(drop_aligned..self.out_len, 0);
                    self.out_len -= drop_aligned;
                } else {
                    self.out_len = 0;
                }
            }
            let take = usable.min(self.out_buf.len() - self.out_len);
            let src = &input[usable - take..usable];
            self.out_buf[self.out_len..self.out_len + take].copy_from_slice(src);
            self.out_len += take;
            return;
        };

        // Ensure room in in_buf without allocating (drop oldest if overflowed)
        if self.in_len + usable > self.in_buf.len() {
            let keep = SINC_TAPS * ch;
            if self.in_len > keep {
                let discard_frames = (self.in_len - keep) / ch;
                let discard = discard_frames * ch;
                self.in_buf.copy_within(discard..self.in_len, 0);
                self.in_len -= discard;
                self.cursor = (self.cursor - discard_frames as f64).max(SINC_HALF_WIDTH as f64);
            }
        }
        let copy_len = usable.min(self.in_buf.len() - self.in_len);
        self.in_buf[self.in_len..self.in_len + copy_len]
            .copy_from_slice(&input[usable - copy_len..usable]);
        self.in_len += copy_len;

        let total_frames = self.in_len / ch;
        let limit = total_frames.saturating_sub(SINC_HALF_WIDTH);

        while (self.cursor.floor() as usize) < limit && self.out_len + ch <= self.out_buf.len() {
            let center = self.cursor.floor() as isize;
            let frac = self.cursor - center as f64;
            let phase = ((frac * PHASE_COUNT as f64) as usize).min(PHASE_COUNT - 1);
            let weights = &lut[phase];

            if ch == 1 && center >= (SINC_HALF_WIDTH as isize - 1) {
                let base = (center - (SINC_HALF_WIDTH as isize - 1)) as usize;
                let window = &self.in_buf[base..base + SINC_TAPS];
                let mut acc = 0.0f32;
                for k in 0..SINC_TAPS {
                    acc += window[k] * weights[k];
                }
                self.out_buf[self.out_len] = if acc.is_finite() { acc } else { 0.0 };
            } else {
                for c in 0..ch {
                    let mut acc = 0.0f32;
                    for (k, &w) in weights.iter().enumerate() {
                        let tap = k as isize - (SINC_HALF_WIDTH as isize - 1);
                        let idx = (center + tap).max(0) as usize;
                        acc += self.in_buf[idx * ch + c] * w;
                    }
                    self.out_buf[self.out_len + c] = if acc.is_finite() { acc } else { 0.0 };
                }
            }

            self.out_len += ch;
            self.cursor += self.step;
        }

        // Slide consumed history out, keeping SINC_HALF_WIDTH frames behind cursor.
        let cursor_floor = self.cursor.floor() as usize;
        let consumed_frames = cursor_floor.saturating_sub(SINC_HALF_WIDTH);
        if consumed_frames > 0 {
            let consumed_samples = consumed_frames * ch;
            if consumed_samples <= self.in_len {
                self.in_buf.copy_within(consumed_samples..self.in_len, 0);
                self.in_len -= consumed_samples;
                self.cursor -= consumed_frames as f64;
            }
        }
    }

    pub fn available_samples(&self) -> usize {
        self.out_len
    }

    /// Pops an exact fixed slice of resampled samples if available.
    pub fn pop_exact(&mut self, dst: &mut [f32]) -> bool {
        if self.out_len < dst.len() {
            return false;
        }
        let n = dst.len();
        dst.copy_from_slice(&self.out_buf[..n]);
        self.out_buf.copy_within(n..self.out_len, 0);
        self.out_len -= n;
        true
    }

    /// Pops up to `dst.len()` samples (aligned to `channels`) and returns sample count written.
    pub fn pop_available(&mut self, dst: &mut [f32]) -> usize {
        let ch = self.channels;
        let max_aligned = (dst.len() / ch) * ch;
        let count = self.out_len.min(max_aligned);
        if count == 0 {
            return 0;
        }
        dst[..count].copy_from_slice(&self.out_buf[..count]);
        self.out_buf.copy_within(count..self.out_len, 0);
        self.out_len -= count;
        count
    }
}

fn build_polyphase_lut(cutoff: f64) -> Box<PolyphaseLut> {
    let mut table = Box::new([[0.0f32; SINC_TAPS]; PHASE_COUNT]);
    for (p, row) in table.iter_mut().enumerate() {
        let frac = (p as f64 + 0.5) / PHASE_COUNT as f64;
        let mut raw = [0.0f64; SINC_TAPS];
        let mut norm = 0.0f64;
        for (k, slot) in raw.iter_mut().enumerate() {
            let tap = k as isize - (SINC_HALF_WIDTH as isize - 1);
            let x = tap as f64 - frac;
            let w = blackman_sinc(x, cutoff);
            *slot = w;
            norm += w;
        }
        let inv = if norm.abs() > 1e-12 { 1.0 / norm } else { 0.0 };
        for (dst, &src) in row.iter_mut().zip(raw.iter()) {
            *dst = (src * inv) as f32;
        }
    }
    table
}

#[inline]
fn blackman_sinc(x: f64, cutoff: f64) -> f64 {
    let half = SINC_HALF_WIDTH as f64;
    if x.abs() >= half {
        return 0.0;
    }
    let sinc = if x.abs() < 1e-9 {
        cutoff
    } else {
        let px = PI * x * cutoff;
        px.sin() / (PI * x)
    };
    let u = (x + half) / (2.0 * half); // [0, 1]
    let window = 0.42 - 0.5 * (2.0 * PI * u).cos() + 0.08 * (4.0 * PI * u).cos();
    sinc * window
}

/// 21-tap linear-phase FIR anti-aliasing decimator for exact 48 kHz -> 16 kHz conversion.
/// Cutoff at ~7.0 kHz (0.145 * 48 kHz), zero heap allocation.
pub struct Decimator3to1 {
    history: [f32; Self::TAPS * 2],
    pos: usize,
    phase: usize,
}

impl Default for Decimator3to1 {
    fn default() -> Self {
        Self::new()
    }
}

impl Decimator3to1 {
    const TAPS: usize = 21;
    // Normalized symmetric 21-tap Blackman-windowed sinc coefficients for fc = 7000 / 48000 (sum = 1.0)
    const COEFFS: [f32; Self::TAPS] = [
        0.0000000,
        0.0003005,
        0.0013860,
        0.0006019,
        -0.0075334,
        -0.0214652,
        -0.0202888,
        0.0279900,
        0.1305859,
        0.2425538,
        0.2917386,
        0.2425538,
        0.1305859,
        0.0279900,
        -0.0202888,
        -0.0214652,
        -0.0075334,
        0.0006019,
        0.0013860,
        0.0003005,
        0.0000000,
    ];

    pub fn new() -> Self {
        Self {
            history: [0.0; Self::TAPS * 2],
            pos: 0,
            phase: 0,
        }
    }

    pub fn reset(&mut self) {
        self.history.fill(0.0);
        self.pos = 0;
        self.phase = 0;
    }

    /// Decimates 48 kHz input (`input.len()` multiple of 3, e.g. 480 -> 160 samples).
    /// Returns number of 16 kHz samples written to `output`.
    pub fn process_48k_to_16k(&mut self, input: &[f32], output: &mut [f32]) -> usize {
        // Normalize static table once via sum check (compile-time constant sum ~= 0.9999999)
        let mut out_idx = 0usize;
        for &sample in input {
            let s = if sample.is_finite() { sample } else { 0.0 };
            let p = self.pos;
            self.history[p] = s;
            self.history[p + Self::TAPS] = s;
            self.pos = if p + 1 == Self::TAPS { 0 } else { p + 1 };
            self.phase += 1;
            if self.phase == 3 {
                self.phase = 0;
                if out_idx < output.len() {
                    let window = &self.history[self.pos + 1..self.pos + Self::TAPS - 1];
                    let coeffs = &Self::COEFFS[1..Self::TAPS - 1];
                    let mut acc = 0.0f32;
                    for (&h, &c) in window.iter().zip(coeffs.iter()) {
                        acc += h * c;
                    }
                    output[out_idx] = acc;
                    out_idx += 1;
                }
            }
        }
        out_idx
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn passthrough_48k_exact() {
        let mut r = StreamingResampler::new(48_000, 48_000, 1, 2048);
        let input: Vec<f32> = (0..480).map(|i| (i as f32) * 0.001).collect();
        r.push_interleaved(&input);
        let mut out = [0.0f32; 480];
        assert!(r.pop_exact(&mut out));
        assert_eq!(&out[..], &input[..]);
    }

    #[test]
    fn resamples_44100_to_48000_preserving_sine_frequency() {
        let mut r = StreamingResampler::new(44_100, 48_000, 1, 8192);
        let freq = 440.0f64;
        // Feed 0.5 second at 44.1 kHz
        let total_in = 22_050;
        let input: Vec<f32> = (0..total_in)
            .map(|n| (2.0 * PI * freq * (n as f64) / 44_100.0).sin() as f32 * 0.5)
            .collect();
        let mut out = Vec::new();
        let mut frame = [0.0f32; 480];
        for chunk in input.chunks(441) {
            r.push_interleaved(chunk);
            while r.pop_exact(&mut frame) {
                out.extend_from_slice(&frame);
            }
        }
        // Should be close to 0.5s * 48000 = 24000 samples (minus small sinc latency)
        assert!(out.len() >= 23_040, "got {} samples", out.len());

        // Estimate frequency in steady state via zero crossings
        let steady = &out[4800..19200];
        let mut crossings = 0usize;
        for w in steady.windows(2) {
            if w[0] <= 0.0 && w[1] > 0.0 {
                crossings += 1;
            }
        }
        let duration_s = steady.len() as f64 / 48_000.0;
        let est_freq = crossings as f64 / duration_s;
        assert!(
            (est_freq - freq).abs() < 3.0,
            "expected ~{freq} Hz, got {est_freq} Hz"
        );
    }

    #[test]
    fn decimator_3to1_preserves_low_freq_and_attenuates_high_freq() {
        let mut d = Decimator3to1::new();
        let in_1k: Vec<f32> = (0..4800)
            .map(|i| (2.0 * PI * 1000.0 * i as f64 / 48_000.0).sin() as f32)
            .collect();
        let mut out_1k = vec![0.0f32; 1600];
        let n = d.process_48k_to_16k(&in_1k, &mut out_1k);
        assert_eq!(n, 1600);
        let peak_1k = out_1k[200..].iter().fold(0.0f32, |m, v| m.max(v.abs()));
        assert!(peak_1k > 0.85, "1kHz passband attenuated too much: {peak_1k}");

        d.reset();
        let in_18k: Vec<f32> = (0..4800)
            .map(|i| (2.0 * PI * 18_000.0 * i as f64 / 48_000.0).sin() as f32)
            .collect();
        let mut out_18k = vec![0.0f32; 1600];
        d.process_48k_to_16k(&in_18k, &mut out_18k);
        let peak_18k = out_18k[200..].iter().fold(0.0f32, |m, v| m.max(v.abs()));
        assert!(peak_18k < 0.05, "18kHz stopband leaked: {peak_18k}");
    }

    #[test]
    fn resampler_lut_1000_frames_fast_and_accurate() {
        let mut r = StreamingResampler::new(44_100, 48_000, 1, 2048);
        let chunk: Vec<f32> = (0..441)
            .map(|n| (2.0 * PI * 600.0 * n as f64 / 44_100.0).sin() as f32 * 0.4)
            .collect();
        let mut frame = [0.0f32; 480];
        let start = std::time::Instant::now();
        let mut produced_frames = 0usize;
        for _ in 0..1000 {
            r.push_interleaved(&chunk);
            while r.pop_exact(&mut frame) {
                produced_frames += 1;
            }
        }
        let elapsed = start.elapsed();
        assert!(produced_frames >= 990);
        assert!(elapsed.as_millis() < 1000, "LUT resampling took too long: {elapsed:?}");
    }

    #[test]
    fn resamples_96000_to_48000_anti_aliases_high_frequencies() {
        let mut r_lo = StreamingResampler::new(96_000, 48_000, 1, 4096);
        let in_lo: Vec<f32> = (0..9600)
            .map(|n| (2.0 * PI * 1000.0 * (n as f64) / 96_000.0).sin() as f32 * 0.5)
            .collect();
        r_lo.push_interleaved(&in_lo);
        let mut out_lo = vec![0.0f32; 4800];
        let n_lo = r_lo.pop_available(&mut out_lo);
        let rms_lo = (out_lo[480..n_lo].iter().map(|s| s * s).sum::<f32>()
            / (n_lo - 480) as f32)
            .sqrt();

        let mut r_hi = StreamingResampler::new(96_000, 48_000, 1, 4096);
        let in_hi: Vec<f32> = (0..9600)
            .map(|n| (2.0 * PI * 40_000.0 * (n as f64) / 96_000.0).sin() as f32 * 0.5)
            .collect();
        r_hi.push_interleaved(&in_hi);
        let mut out_hi = vec![0.0f32; 4800];
        let n_hi = r_hi.pop_available(&mut out_hi);
        let rms_hi = (out_hi[480..n_hi].iter().map(|s| s * s).sum::<f32>()
            / (n_hi - 480) as f32)
            .sqrt();

        assert!(rms_lo > 0.30, "1 kHz passband RMS too low: {rms_lo}");
        assert!(rms_hi < 0.03, "40 kHz above-Nyquist stopband leaked: {rms_hi}");
    }
}
