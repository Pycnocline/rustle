use std::f32::consts::TAU;

/// Number of MFCC dimensions (c1..=c16, skipping c0 for volume invariance).
pub const VOICEPRINT_MFCC_DIMS: usize = 16;
/// Number of clean voiced 10 ms frames needed to complete enrollment (~2.2 s voiced).
pub const VOICEPRINT_ENROLL_TARGET_FRAMES: u32 = 220;

const FFT_SIZE: usize = 512;
const FFT_BINS: usize = FFT_SIZE / 2 + 1; // 257
const N_MEL_BANDS: usize = 24;
const SAMPLE_RATE_16K: f32 = 16_000.0;
const MIN_F0_HZ: f32 = 70.0;
const MAX_F0_HZ: f32 = 380.0;
const YIN_MIN_LAG: usize = 42; // ~381 Hz
const YIN_MAX_LAG: usize = 228; // ~70 Hz
const YIN_WINDOW: usize = 256;
const YIN_STRIDE: usize = 2;
const MIN_VALID_ENROLL_FRAMES: u32 = 30;
const QUIET_RESET_FRAMES: u32 = 15; // 150 ms
const TOTAL_FEATURES: usize = VOICEPRINT_MFCC_DIMS + 3; // 16 MFCC + log2(f0) + prox + log2(centroid)

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpeakerVoiceprint {
    pub version: u8,
    pub mfcc_mean: [f32; VOICEPRINT_MFCC_DIMS],
    pub mfcc_std: [f32; VOICEPRINT_MFCC_DIMS],
    pub log_f0_mean: f32,
    pub log_f0_std: f32,
    pub prox_mean: f32,
    pub prox_std: f32,
    pub centroid_mean: f32,
    pub centroid_std: f32,
    pub sample_frames: u32,
}

impl SpeakerVoiceprint {
    pub fn is_valid(&self) -> bool {
        if (self.version != 1 && self.version != 2)
            || self.sample_frames < MIN_VALID_ENROLL_FRAMES
        {
            return false;
        }
        for i in 0..VOICEPRINT_MFCC_DIMS {
            if !self.mfcc_mean[i].is_finite()
                || !self.mfcc_std[i].is_finite()
                || self.mfcc_std[i] <= 0.0
            {
                return false;
            }
        }
        self.log_f0_mean.is_finite()
            && self.log_f0_std.is_finite()
            && self.log_f0_std > 0.0
            && self.prox_mean.is_finite()
            && self.prox_std.is_finite()
            && self.prox_std > 0.0
            && self.centroid_mean.is_finite()
            && self.centroid_std.is_finite()
            && self.centroid_std > 0.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VoiceprintVerifyResult {
    pub onset_ok: bool,
    pub hold_ok: bool,
    /// `-1.0` when inactive or no voiced frame scored yet; otherwise `0.0..=1.0`.
    pub score: f32,
    pub is_voiced: bool,
}

#[derive(Clone, Copy)]
struct MelSpan {
    start_bin: u16,
    len: u16,
    offset: u16,
}

#[derive(Clone, Copy)]
struct FrameFeatures {
    mfcc: [f32; VOICEPRINT_MFCC_DIMS],
    log_f0: f32,
    prox: f32,
    prox_v1: f32,
    log_centroid: f32,
    clarity: f32,
    voiced: bool,
}

/// Zero-allocation-per-frame pure-Rust speaker voiceprint enrollment & verification engine.
/// Operates on 16 kHz mono slices (~160 samples per 10 ms frame) from `SileroVadGate`.
pub struct VoiceprintEngine {
    profile: Option<SpeakerVoiceprint>,
    buf_16k: [f32; FFT_SIZE],
    // Precomputed tables
    hann: [f32; FFT_SIZE],
    bit_rev: [u16; FFT_SIZE],
    twiddle_cos: [f32; FFT_SIZE / 2],
    twiddle_sin: [f32; FFT_SIZE / 2],
    deemph_pow_inv: [f32; FFT_BINS],
    mel_spans: [MelSpan; N_MEL_BANDS],
    mel_weights: Vec<f32>,
    dct: [[f32; N_MEL_BANDS]; VOICEPRINT_MFCC_DIMS],
    // Reusable scratch buffers (zero heap alloc on hot path)
    dc_buf: [f32; FFT_SIZE],
    dc_even: [f32; FFT_SIZE / 2],
    dc_odd: [f32; FFT_SIZE / 2],
    cmndf_buf: [f32; YIN_MAX_LAG + 1],
    fft_re: [f32; FFT_SIZE],
    fft_im: [f32; FFT_SIZE],
    power: [f32; FFT_BINS],
    log_mel: [f32; N_MEL_BANDS],
    // Enrollment Welford accumulators
    enrolling: bool,
    enroll_count: u32,
    welford_mean: [f64; TOTAL_FEATURES],
    welford_m2: [f64; TOTAL_FEATURES],
    // Utterance verification state
    quiet_frames: u32,
    burst_voiced_frames: u32,
    burst_unvoiced_wait: u32,
    burst_score: f32,
    last_display_score: f32,
    // Rolling voiced feature EMA to average out cross-vowel articulation swings
    ema_valid: bool,
    ema_mfcc: [f32; VOICEPRINT_MFCC_DIMS],
    ema_log_f0: f32,
    ema_prox: f32,
    ema_centroid: f32,
}

impl Default for VoiceprintEngine {
    fn default() -> Self {
        Self::new()
    }
}

#[inline]
fn hz_to_mel(hz: f32) -> f32 {
    2595.0 * (1.0 + hz / 700.0).log10()
}

#[inline]
fn mel_to_hz(mel: f32) -> f32 {
    700.0 * (10.0f32.powf(mel / 2595.0) - 1.0)
}

impl VoiceprintEngine {
    pub fn new() -> Self {
        let mut hann = [0.0f32; FFT_SIZE];
        let denom = (FFT_SIZE - 1) as f32;
        for (i, w) in hann.iter_mut().enumerate() {
            *w = 0.5 - 0.5 * (TAU * i as f32 / denom).cos();
        }

        let mut bit_rev = [0u16; FFT_SIZE];
        let bits = FFT_SIZE.trailing_zeros();
        for (i, br) in bit_rev.iter_mut().enumerate() {
            *br = (i.reverse_bits() >> (usize::BITS - bits)) as u16;
        }

        let mut twiddle_cos = [0.0f32; FFT_SIZE / 2];
        let mut twiddle_sin = [0.0f32; FFT_SIZE / 2];
        for k in 0..(FFT_SIZE / 2) {
            let angle = -TAU * k as f32 / FFT_SIZE as f32;
            twiddle_cos[k] = angle.cos();
            twiddle_sin[k] = angle.sin();
        }

        // Inverse power response of pre-emphasis filter H(z) = 1 - 0.97 z^-1
        let mut deemph_pow_inv = [1.0f32; FFT_BINS];
        for (b, slot) in deemph_pow_inv.iter_mut().enumerate() {
            let omega = TAU * b as f32 / FFT_SIZE as f32;
            let resp = (1.0 + 0.97 * 0.97 - 2.0 * 0.97 * omega.cos()).max(1e-4);
            *slot = 1.0 / resp;
        }

        let mut mel_spans = [MelSpan {
            start_bin: 0,
            len: 0,
            offset: 0,
        }; N_MEL_BANDS];
        let mut mel_weights = Vec::with_capacity(640);
        let mel_min = hz_to_mel(100.0);
        let mel_max = hz_to_mel(7_400.0);
        let mut mel_pts = [0.0f32; N_MEL_BANDS + 2];
        for (i, pt) in mel_pts.iter_mut().enumerate() {
            let m = mel_min + (mel_max - mel_min) * (i as f32 / (N_MEL_BANDS + 1) as f32);
            *pt = mel_to_hz(m) * FFT_SIZE as f32 / SAMPLE_RATE_16K;
        }
        for m in 0..N_MEL_BANDS {
            let left = mel_pts[m];
            let center = mel_pts[m + 1];
            let right = mel_pts[m + 2];
            let start = (left.floor() as isize).max(0) as usize;
            let end = ((right.ceil() as usize) + 1).min(FFT_BINS);
            let offset = mel_weights.len() as u16;
            for b in start..end {
                let bf = b as f32;
                let w = if bf >= left && bf <= center && center > left {
                    (bf - left) / (center - left)
                } else if bf > center && bf <= right && right > center {
                    (right - bf) / (right - center)
                } else {
                    0.0
                };
                mel_weights.push(w);
            }
            mel_spans[m] = MelSpan {
                start_bin: start as u16,
                len: (end - start) as u16,
                offset,
            };
        }

        // DCT-II matrix for k = 1..=16 (skips c0 so MFCCs are invariant to overall loudness).
        let mut dct = [[0.0f32; N_MEL_BANDS]; VOICEPRINT_MFCC_DIMS];
        let scale = (2.0f32 / N_MEL_BANDS as f32).sqrt();
        for (row_idx, row) in dct.iter_mut().enumerate() {
            let k = (row_idx + 1) as f32;
            for (n, cell) in row.iter_mut().enumerate() {
                *cell = scale
                    * (std::f32::consts::PI * k * (n as f32 + 0.5) / N_MEL_BANDS as f32).cos();
            }
        }

        Self {
            profile: None,
            buf_16k: [0.0; FFT_SIZE],
            hann,
            bit_rev,
            twiddle_cos,
            twiddle_sin,
            deemph_pow_inv,
            mel_spans,
            mel_weights,
            dct,
            dc_buf: [0.0; FFT_SIZE],
            dc_even: [0.0; FFT_SIZE / 2],
            dc_odd: [0.0; FFT_SIZE / 2],
            cmndf_buf: [1.0; YIN_MAX_LAG + 1],
            fft_re: [0.0; FFT_SIZE],
            fft_im: [0.0; FFT_SIZE],
            power: [0.0; FFT_BINS],
            log_mel: [0.0; N_MEL_BANDS],
            enrolling: false,
            enroll_count: 0,
            welford_mean: [0.0; TOTAL_FEATURES],
            welford_m2: [0.0; TOTAL_FEATURES],
            quiet_frames: 0,
            burst_voiced_frames: 0,
            burst_unvoiced_wait: 0,
            burst_score: 0.0,
            last_display_score: -1.0,
            ema_valid: false,
            ema_mfcc: [0.0; VOICEPRINT_MFCC_DIMS],
            ema_log_f0: 0.0,
            ema_prox: 0.0,
            ema_centroid: 0.0,
        }
    }

    pub fn set_profile(&mut self, profile: Option<SpeakerVoiceprint>) {
        self.profile = profile.filter(SpeakerVoiceprint::is_valid);
        self.reset_utterance();
    }

    pub fn profile(&self) -> Option<SpeakerVoiceprint> {
        self.profile
    }

    pub fn start_enroll(&mut self) {
        self.enrolling = true;
        self.enroll_count = 0;
        self.welford_mean.fill(0.0);
        self.welford_m2.fill(0.0);
        self.reset_utterance();
    }

    pub fn cancel_enroll(&mut self) {
        self.enrolling = false;
        self.enroll_count = 0;
        self.welford_mean.fill(0.0);
        self.welford_m2.fill(0.0);
    }

    #[inline]
    pub const fn is_enrolling(&self) -> bool {
        self.enrolling
    }

    #[inline]
    pub fn enroll_progress_pct(&self) -> u8 {
        if !self.enrolling {
            return 0;
        }
        ((self.enroll_count.min(VOICEPRINT_ENROLL_TARGET_FRAMES) as u64 * 100)
            / VOICEPRINT_ENROLL_TARGET_FRAMES as u64) as u8
    }

    #[inline]
    pub fn enroll_count(&self) -> u32 {
        self.enroll_count
    }

    pub fn reset_utterance(&mut self) {
        self.quiet_frames = 0;
        self.burst_voiced_frames = 0;
        self.burst_unvoiced_wait = 0;
        self.burst_score = 0.0;
        self.last_display_score = -1.0;
        self.ema_valid = false;
        self.ema_mfcc.fill(0.0);
        self.ema_log_f0 = 0.0;
        self.ema_prox = 0.0;
        self.ema_centroid = 0.0;
    }

    fn push_16k(&mut self, pcm_16k: &[f32]) {
        if pcm_16k.is_empty() {
            return;
        }
        if pcm_16k.len() >= FFT_SIZE {
            let tail = &pcm_16k[pcm_16k.len() - FFT_SIZE..];
            for (dst, &s) in self.buf_16k.iter_mut().zip(tail) {
                *dst = if s.is_finite() { s } else { 0.0 };
            }
        } else {
            let n = pcm_16k.len();
            self.buf_16k.copy_within(n..FFT_SIZE, 0);
            for (dst, &s) in self.buf_16k[FFT_SIZE - n..].iter_mut().zip(pcm_16k) {
                *dst = if s.is_finite() { s } else { 0.0 };
            }
        }
    }

    fn extract_features(&mut self, min_clarity: f32) -> FrameFeatures {
        // 1. DC-remove into scratch buffer and deinterleave for unit-stride YIN
        let mean: f32 = self.buf_16k.iter().copied().sum::<f32>() / FFT_SIZE as f32;
        for (idx, (dst, &src)) in self.dc_buf.iter_mut().zip(&self.buf_16k).enumerate() {
            let v = src - mean;
            *dst = v;
            if (idx & 1) == 0 {
                self.dc_even[idx >> 1] = v;
            } else {
                self.dc_odd[idx >> 1] = v;
            }
        }

        // 2. Newest-window YIN CMNDF: compare [256..512] against [256-tau..512-tau]
        //    so pitch tracking follows newest audio without 16-32 ms lag.
        const YIN_COUNT: usize = YIN_WINDOW / YIN_STRIDE; // 128
        self.cmndf_buf[0] = 1.0;
        let mut running_sum = 0.0f32;
        let even_a = &self.dc_even[YIN_COUNT..FFT_SIZE / 2]; // samples 256, 258, ..., 510
        for tau in 1..=YIN_MAX_LAG {
            let k = tau >> 1;
            let rhs = if (tau & 1) == 0 {
                &self.dc_even[YIN_COUNT - k..FFT_SIZE / 2 - k]
            } else {
                &self.dc_odd[(YIN_COUNT - 1) - k..(FFT_SIZE / 2 - 1) - k]
            };
            let mut sum = 0.0f32;
            for (&a, &b) in even_a.iter().zip(rhs.iter()) {
                let d = a - b;
                sum += d * d;
            }
            running_sum += sum;
            self.cmndf_buf[tau] = if running_sum > 1e-12 {
                sum * (tau as f32) / running_sum
            } else {
                1.0
            };
        }

        // Find first local minimum below 0.15 (standard YIN threshold), else global minimum
        let mut best_tau = YIN_MIN_LAG;
        let mut found_thresh = false;
        let mut tau = YIN_MIN_LAG;
        while tau <= YIN_MAX_LAG {
            if self.cmndf_buf[tau] < 0.15 {
                while tau + 1 <= YIN_MAX_LAG && self.cmndf_buf[tau + 1] < self.cmndf_buf[tau] {
                    tau += 1;
                }
                best_tau = tau;
                found_thresh = true;
                break;
            }
            tau += 1;
        }
        if !found_thresh {
            let mut min_val = f32::MAX;
            for (t, &v) in self
                .cmndf_buf
                .iter()
                .enumerate()
                .take(YIN_MAX_LAG + 1)
                .skip(YIN_MIN_LAG)
            {
                if v < min_val {
                    min_val = v;
                    best_tau = t;
                }
            }
        }
        // Guard against octave-up locking on strong 2nd harmonics by checking 2 * best_tau
        let dbl = best_tau * 2;
        if dbl <= YIN_MAX_LAG {
            let lo = dbl.saturating_sub(2).max(YIN_MIN_LAG);
            let hi = (dbl + 2).min(YIN_MAX_LAG);
            let mut sub_tau = best_tau;
            let mut sub_val = self.cmndf_buf[best_tau] * 0.85;
            for (t, &v) in self.cmndf_buf.iter().enumerate().take(hi + 1).skip(lo) {
                if v < sub_val {
                    sub_val = v;
                    sub_tau = t;
                }
            }
            best_tau = sub_tau;
        }
        let min_cmndf = self.cmndf_buf[best_tau];
        let refined_tau = if best_tau > YIN_MIN_LAG && best_tau < YIN_MAX_LAG {
            let a = self.cmndf_buf[best_tau - 1];
            let b = self.cmndf_buf[best_tau];
            let c = self.cmndf_buf[best_tau + 1];
            let denom = a - 2.0 * b + c;
            if denom.abs() > 1e-9 {
                let shift = (0.5 * (a - c) / denom).clamp(-0.5, 0.5);
                best_tau as f32 + shift
            } else {
                best_tau as f32
            }
        } else {
            best_tau as f32
        };

        let f0_hz = SAMPLE_RATE_16K / refined_tau.max(1.0);
        let clarity = (1.0 - min_cmndf).clamp(0.0, 1.0);
        let voiced = clarity >= min_clarity && (MIN_F0_HZ..=MAX_F0_HZ).contains(&f0_hz);
        if !voiced {
            return FrameFeatures {
                mfcc: [0.0; VOICEPRINT_MFCC_DIMS],
                log_f0: 0.0,
                prox: 0.0,
                prox_v1: 0.0,
                log_centroid: 0.0,
                clarity,
                voiced: false,
            };
        }

        // 3. Pre-emphasis (0.97) + Hann window -> bit-reversed radix-2 FFT
        for i in 0..FFT_SIZE {
            let x = if i == 0 {
                self.dc_buf[0]
            } else {
                self.dc_buf[i] - 0.97 * self.dc_buf[i - 1]
            };
            let br = self.bit_rev[i] as usize;
            self.fft_re[br] = x * self.hann[i];
            self.fft_im[br] = 0.0;
        }

        let mut len = 2usize;
        while len <= FFT_SIZE {
            let half = len / 2;
            let step = FFT_SIZE / len;
            let mut i = 0usize;
            while i < FFT_SIZE {
                for j in 0..half {
                    let tw = j * step;
                    let wr = self.twiddle_cos[tw];
                    let wi = self.twiddle_sin[tw];
                    let idx_u = i + j;
                    let idx_v = idx_u + half;
                    let tr = wr * self.fft_re[idx_v] - wi * self.fft_im[idx_v];
                    let ti = wr * self.fft_im[idx_v] + wi * self.fft_re[idx_v];
                    self.fft_re[idx_v] = self.fft_re[idx_u] - tr;
                    self.fft_im[idx_v] = self.fft_im[idx_u] - ti;
                    self.fft_re[idx_u] += tr;
                    self.fft_im[idx_u] += ti;
                }
                i += len;
            }
            len <<= 1;
        }

        // Power spectrum (also normalize by energy so MFCCs stay level-invariant)
        let mut total_pow = 0.0f32;
        for b in 0..FFT_BINS {
            let p = self.fft_re[b] * self.fft_re[b] + self.fft_im[b] * self.fft_im[b];
            self.power[b] = p;
            total_pow += p;
        }
        let inv_norm = 1.0 / (total_pow / FFT_BINS as f32).max(1e-12);

        // 4. 24 packed Mel filterbanks -> log energy
        for (m, span) in self.mel_spans.iter().enumerate() {
            let sb = span.start_bin as usize;
            let l = span.len as usize;
            let off = span.offset as usize;
            let p_slice = &self.power[sb..sb + l];
            let w_slice = &self.mel_weights[off..off + l];
            let mut e = 0.0f32;
            for (&p, &w) in p_slice.iter().zip(w_slice.iter()) {
                e += p * w;
            }
            self.log_mel[m] = (e * inv_norm + 1e-10).ln();
        }

        // 5. 16 MFCCs (c1..=c16)
        let mut mfcc = [0.0f32; VOICEPRINT_MFCC_DIMS];
        for (k, out) in mfcc.iter_mut().enumerate() {
            let mut sum = 0.0f32;
            for (n, &lm) in self.log_mel.iter().enumerate() {
                sum += self.dct[k][n] * lm;
            }
            *out = sum;
        }

        // 6. Near-field warmth ratio: un-preemphasized disjoint bins (3..=15 vs 16..=102)
        //    plus legacy v1 formula for backwards compatibility with saved v1 profiles.
        let low_e_v1: f32 = self.power[3..=16].iter().copied().sum();
        let mid_e_v1: f32 = self.power[16..=102].iter().copied().sum();
        let prox_v1 = ((low_e_v1 + 1e-10) / (mid_e_v1 + 1e-10)).ln();

        let mut low_e = 0.0f32;
        for b in 3..=15 {
            low_e += self.power[b] * self.deemph_pow_inv[b];
        }
        let mut mid_e = 0.0f32;
        for b in 16..=102 {
            mid_e += self.power[b] * self.deemph_pow_inv[b];
        }
        let prox = ((low_e + 1e-10) / (mid_e + 1e-10)).ln();

        const BIN_HZ: f32 = SAMPLE_RATE_16K / FFT_SIZE as f32;
        let mut weighted_b = 0.0f32;
        let mut sum_f = 0.0f32;
        for b in 3..=240 {
            let p = self.power[b];
            weighted_b += b as f32 * p;
            sum_f += p;
        }
        let centroid_hz = ((weighted_b * BIN_HZ) / (sum_f + 1e-10)).max(100.0);

        FrameFeatures {
            mfcc,
            log_f0: f0_hz.log2(),
            prox,
            prox_v1,
            log_centroid: centroid_hz.log2(),
            clarity,
            voiced: true,
        }
    }

    pub fn push_enroll_frame(
        &mut self,
        pcm_16k: &[f32],
        vad_prob: f32,
        clean_rms_db: f32,
    ) -> Option<SpeakerVoiceprint> {
        self.push_16k(pcm_16k);
        if !self.enrolling {
            return None;
        }
        if vad_prob < 0.60 || clean_rms_db < -55.0 {
            return None;
        }
        let feat = self.extract_features(0.48);
        if !feat.voiced || feat.clarity < 0.48 {
            return None;
        }

        let mut x = [0.0f64; TOTAL_FEATURES];
        for i in 0..VOICEPRINT_MFCC_DIMS {
            x[i] = f64::from(feat.mfcc[i]);
        }
        x[VOICEPRINT_MFCC_DIMS] = f64::from(feat.log_f0);
        x[VOICEPRINT_MFCC_DIMS + 1] = f64::from(feat.prox);
        x[VOICEPRINT_MFCC_DIMS + 2] = f64::from(feat.log_centroid);

        self.enroll_count += 1;
        let n = f64::from(self.enroll_count);
        for i in 0..TOTAL_FEATURES {
            let delta = x[i] - self.welford_mean[i];
            self.welford_mean[i] += delta / n;
            let delta2 = x[i] - self.welford_mean[i];
            self.welford_m2[i] += delta * delta2;
        }

        if self.enroll_count >= VOICEPRINT_ENROLL_TARGET_FRAMES {
            let denom = f64::from((self.enroll_count - 1).max(1));
            let mut mfcc_mean = [0.0f32; VOICEPRINT_MFCC_DIMS];
            let mut mfcc_std = [0.0f32; VOICEPRINT_MFCC_DIMS];
            for i in 0..VOICEPRINT_MFCC_DIMS {
                mfcc_mean[i] = self.welford_mean[i] as f32;
                let std = (self.welford_m2[i] / denom).max(0.0).sqrt() as f32;
                mfcc_std[i] = std.clamp(1.6, 8.0);
            }
            let log_f0_mean = self.welford_mean[VOICEPRINT_MFCC_DIMS] as f32;
            let log_f0_std = ((self.welford_m2[VOICEPRINT_MFCC_DIMS] / denom).max(0.0).sqrt() as f32)
                .clamp(0.24, 0.55);
            let prox_mean = self.welford_mean[VOICEPRINT_MFCC_DIMS + 1] as f32;
            let prox_std = ((self.welford_m2[VOICEPRINT_MFCC_DIMS + 1] / denom).max(0.0).sqrt()
                as f32)
                .clamp(0.55, 2.5);
            let centroid_mean = self.welford_mean[VOICEPRINT_MFCC_DIMS + 2] as f32;
            let centroid_std = ((self.welford_m2[VOICEPRINT_MFCC_DIMS + 2] / denom).max(0.0).sqrt()
                as f32)
                .clamp(0.35, 1.5);

            let profile = SpeakerVoiceprint {
                version: 2,
                mfcc_mean,
                mfcc_std,
                log_f0_mean,
                log_f0_std,
                prox_mean,
                prox_std,
                centroid_mean,
                centroid_std,
                sample_frames: self.enroll_count,
            };
            self.enrolling = false;
            self.welford_mean.fill(0.0);
            self.welford_m2.fill(0.0);
            if profile.is_valid() {
                return Some(profile);
            }
        }
        None
    }

    #[inline]
    fn score_features(
        profile: &SpeakerVoiceprint,
        mfcc: &[f32; VOICEPRINT_MFCC_DIMS],
        log_f0: f32,
        prox: f32,
        log_centroid: f32,
    ) -> f32 {
        let mut d_mfcc_sq = 0.0f32;
        let mut dot = 0.0f32;
        let mut norm_a = 0.0f32;
        let mut norm_b = 0.0f32;
        for i in 0..VOICEPRINT_MFCC_DIMS {
            let c = mfcc[i];
            let mu = profile.mfcc_mean[i];
            let std = profile.mfcc_std[i];
            let z = ((c - mu) / std).clamp(-3.5, 3.5);
            d_mfcc_sq += z * z;
            dot += c * mu;
            norm_a += c * c;
            norm_b += mu * mu;
        }
        d_mfcc_sq /= VOICEPRINT_MFCC_DIMS as f32;
        let cos_sim = if norm_a > 1e-12 && norm_b > 1e-12 {
            (dot / (norm_a.sqrt() * norm_b.sqrt())).clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let s_mfcc = 0.60 * (-0.22 * d_mfcc_sq).exp() + 0.40 * ((cos_sim + 1.0) * 0.5);

        let d_f0 = (log_f0 - profile.log_f0_mean).abs() / profile.log_f0_std;
        let s_f0 = (-0.22 * d_f0 * d_f0).exp();

        let dp = ((prox - profile.prox_mean) / profile.prox_std).clamp(-3.5, 3.5);
        let dc = ((log_centroid - profile.centroid_mean) / profile.centroid_std).clamp(-3.5, 3.5);
        let d_shape = 0.5 * dp * dp + 0.5 * dc * dc;
        let s_shape = (-0.18 * d_shape).exp();

        (0.60 * s_mfcc + 0.30 * s_f0 + 0.10 * s_shape).clamp(0.0, 1.0)
    }

    pub fn evaluate_16k(
        &mut self,
        pcm_16k: &[f32],
        vad_prob: f32,
        clean_rms_db: f32,
        threshold: f32,
        gate_currently_open: bool,
    ) -> VoiceprintVerifyResult {
        self.push_16k(pcm_16k);
        let Some(profile) = self.profile else {
            return VoiceprintVerifyResult {
                onset_ok: true,
                hold_ok: true,
                score: -1.0,
                is_voiced: false,
            };
        };

        if !gate_currently_open && vad_prob < 0.15 {
            self.quiet_frames = self.quiet_frames.saturating_add(1);
            if self.quiet_frames >= QUIET_RESET_FRAMES {
                self.reset_utterance();
            }
        } else {
            self.quiet_frames = 0;
        }

        let mut is_voiced = false;
        if vad_prob >= 0.25 && clean_rms_db >= -58.0 {
            let feat = self.extract_features(0.48);
            if feat.voiced {
                is_voiced = true;
                let prox_val = if profile.version == 1 {
                    feat.prox_v1
                } else {
                    feat.prox
                };
                if !self.ema_valid {
                    self.ema_mfcc = feat.mfcc;
                    self.ema_log_f0 = feat.log_f0;
                    self.ema_prox = prox_val;
                    self.ema_centroid = feat.log_centroid;
                    self.ema_valid = true;
                } else {
                    const A: f32 = 0.35;
                    for i in 0..VOICEPRINT_MFCC_DIMS {
                        self.ema_mfcc[i] = self.ema_mfcc[i] * (1.0 - A) + feat.mfcc[i] * A;
                    }
                    self.ema_log_f0 = self.ema_log_f0 * (1.0 - A) + feat.log_f0 * A;
                    self.ema_prox = self.ema_prox * (1.0 - A) + prox_val * A;
                    self.ema_centroid = self.ema_centroid * (1.0 - A) + feat.log_centroid * A;
                }

                let frame_score = Self::score_features(
                    &profile,
                    &feat.mfcc,
                    feat.log_f0,
                    prox_val,
                    feat.log_centroid,
                );
                let ema_score = Self::score_features(
                    &profile,
                    &self.ema_mfcc,
                    self.ema_log_f0,
                    self.ema_prox,
                    self.ema_centroid,
                );
                let effective_score = if self.burst_voiced_frames >= 2 {
                    frame_score.max(ema_score)
                } else {
                    frame_score
                };

                if self.burst_voiced_frames == 0 {
                    self.burst_score = effective_score;
                } else if effective_score > self.burst_score {
                    // Fast upward recovery so owner is not dragged down by a prior bystander.
                    self.burst_score = self.burst_score * 0.50 + effective_score * 0.50;
                } else {
                    self.burst_score = self.burst_score * 0.65 + effective_score * 0.35;
                }
                self.burst_voiced_frames = self.burst_voiced_frames.saturating_add(1);
                self.burst_unvoiced_wait = 0;
                self.last_display_score = self.burst_score;
            } else {
                self.burst_unvoiced_wait = self.burst_unvoiced_wait.saturating_add(1);
            }
        }

        let t = threshold.clamp(0.35, 0.85);
        let onset_ok = if self.burst_voiced_frames >= 2 {
            self.burst_score >= t
        } else if self.burst_voiced_frames == 1 {
            self.burst_score >= (t + 0.08).min(0.92)
        } else {
            false
        };
        let hold_ok = if self.burst_voiced_frames == 0 {
            true
        } else {
            self.burst_score >= (t - 0.18).max(0.22)
        };

        VoiceprintVerifyResult {
            onset_ok,
            hold_ok,
            score: self.last_display_score,
            is_voiced,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synth_speaker_16k(
        base_f0: f32,
        formants: (f32, f32, f32),
        tilt_hz: f32,
        amp: f32,
        n_frames: usize,
    ) -> Vec<[f32; 160]> {
        let mut out = Vec::with_capacity(n_frames);
        let mut phase = 0.0f32;
        let mut sample_idx = 0usize;
        for _ in 0..n_frames {
            let mut frame = [0.0f32; 160];
            for s in &mut frame {
                let t = sample_idx as f32 / SAMPLE_RATE_16K;
                sample_idx += 1;
                let f0 = base_f0 + (base_f0 * 0.08) * (TAU * 1.4 * t).sin();
                phase += f0 / SAMPLE_RATE_16K;
                if phase >= 1.0 {
                    phase -= 1.0;
                }
                let (f1, f2, f3) = formants;
                let mut v = 0.0f32;
                for h in 1..28 {
                    let f = f0 * h as f32;
                    if f >= 7_800.0 {
                        break;
                    }
                    let g1 = (-((f - f1) / 110.0).powi(2)).exp();
                    let g2 = 0.70 * (-((f - f2) / 160.0).powi(2)).exp();
                    let g3 = 0.35 * (-((f - f3) / 220.0).powi(2)).exp();
                    let tilt = 1.0 / (1.0 + (f / tilt_hz));
                    v += (g1 + g2 + g3) * tilt * (TAU * h as f32 * phase).sin();
                }
                *s = (v * amp).clamp(-0.95, 0.95);
            }
            out.push(frame);
        }
        out
    }

    fn synth_multi_vowel_speaker_16k(
        base_f0: f32,
        formant_scale: f32,
        tilt_hz: f32,
        amp: f32,
        vowels: &[(f32, f32, f32)],
        frames_per_vowel: usize,
        cycles: usize,
    ) -> Vec<[f32; 160]> {
        let mut out = Vec::with_capacity(vowels.len() * frames_per_vowel * cycles);
        let mut phase = 0.0f32;
        let mut sample_idx = 0usize;
        for _ in 0..cycles {
            for &(f1, f2, f3) in vowels {
                let sf = (f1 * formant_scale, f2 * formant_scale, f3 * formant_scale);
                for _ in 0..frames_per_vowel {
                    let mut frame = [0.0f32; 160];
                    for s in &mut frame {
                        let t = sample_idx as f32 / SAMPLE_RATE_16K;
                        sample_idx += 1;
                        let f0 = base_f0 + (base_f0 * 0.08) * (TAU * 1.4 * t).sin();
                        phase += f0 / SAMPLE_RATE_16K;
                        if phase >= 1.0 {
                            phase -= 1.0;
                        }
                        let mut v = 0.0f32;
                        for h in 1..30 {
                            let f = f0 * h as f32;
                            if f >= 7_800.0 {
                                break;
                            }
                            let g1 = (-((f - sf.0) / 110.0).powi(2)).exp();
                            let g2 = 0.70 * (-((f - sf.1) / 160.0).powi(2)).exp();
                            let g3 = 0.35 * (-((f - sf.2) / 220.0).powi(2)).exp();
                            let tilt = 1.0 / (1.0 + f / tilt_hz);
                            v += (g1 + g2 + g3) * tilt * (TAU * h as f32 * phase).sin();
                        }
                        *s = (v * amp).clamp(-0.95, 0.95);
                    }
                    out.push(frame);
                }
            }
        }
        out
    }

    #[test]
    fn enroll_and_verify_separates_distinct_speakers_and_is_level_invariant() {
        let mut eng = VoiceprintEngine::new();
        let spk_a = synth_speaker_16k(120.0, (520.0, 1180.0, 2400.0), 900.0, 0.14, 260);
        let spk_a_quiet = synth_speaker_16k(120.0, (520.0, 1180.0, 2400.0), 900.0, 0.07, 60); // -6 dB
        let spk_a_loud = synth_speaker_16k(120.0, (520.0, 1180.0, 2400.0), 900.0, 0.28, 60); // +6 dB
        let spk_b = synth_speaker_16k(240.0, (820.0, 2250.0, 3250.0), 2200.0, 0.14, 60);

        eng.start_enroll();
        assert!(eng.is_enrolling());
        let mut profile = None;
        for f in &spk_a {
            if let Some(p) = eng.push_enroll_frame(f, 0.92, -24.0) {
                profile = Some(p);
                break;
            }
        }
        let profile = profile.expect("speaker A should finish enrolling");
        assert!(profile.is_valid());
        assert_eq!(profile.version, 2);
        assert!(!eng.is_enrolling());
        assert_eq!(profile.sample_frames, VOICEPRINT_ENROLL_TARGET_FRAMES);

        eng.set_profile(Some(profile));
        let score_speaker = |eng: &mut VoiceprintEngine, frames: &[[f32; 160]], db: f32| {
            eng.reset_utterance();
            let mut last = VoiceprintVerifyResult {
                onset_ok: false,
                hold_ok: false,
                score: -1.0,
                is_voiced: false,
            };
            for f in frames {
                last = eng.evaluate_16k(f, 0.90, db, 0.58, false);
            }
            last
        };

        let res_a = score_speaker(&mut eng, &spk_a[..50], -24.0);
        assert!(res_a.score >= 0.72, "speaker A score too low: {}", res_a.score);
        assert!(res_a.onset_ok, "speaker A should pass onset");

        let res_a_quiet = score_speaker(&mut eng, &spk_a_quiet, -30.0);
        assert!(res_a_quiet.onset_ok && res_a_quiet.score >= 0.70, "quiet A failed: {res_a_quiet:?}");

        let res_a_loud = score_speaker(&mut eng, &spk_a_loud, -18.0);
        assert!(res_a_loud.onset_ok && res_a_loud.score >= 0.70, "loud A failed: {res_a_loud:?}");

        let res_b = score_speaker(&mut eng, &spk_b, -24.0);
        assert!(res_b.score < 0.52, "speaker B score too high: {}", res_b.score);
        assert!(!res_b.onset_ok, "speaker B must be rejected at threshold 0.58");
    }

    #[test]
    fn yin_avoids_octave_jump_on_strong_second_harmonic() {
        let mut eng = VoiceprintEngine::new();
        let f0_true = 130.0f32;
        let mut buf = [0.0f32; FFT_SIZE];
        for (i, s) in buf.iter_mut().enumerate() {
            let t = i as f32 / SAMPLE_RATE_16K;
            // 2nd harmonic 1.8x stronger than fundamental — classic octave-up failure case
            *s = 0.25 * (TAU * f0_true * t).sin()
                + 0.45 * (TAU * 2.0 * f0_true * t).sin()
                + 0.20 * (TAU * 3.0 * f0_true * t).sin();
        }
        eng.push_16k(&buf);
        let feat = eng.extract_features(0.45);
        assert!(feat.voiced, "harmonic test signal must be detected as voiced");
        let f0_est = feat.log_f0.exp2();
        let rel_err = (f0_est - f0_true).abs() / f0_true;
        assert!(
            rel_err < 0.05,
            "YIN octave error: expected ~{f0_true} Hz, got {f0_est:.1} Hz (rel_err={rel_err:.3})"
        );
    }

    #[test]
    fn enroll_multi_vowel_passes_unseen_single_vowel_and_pitch_inflection_and_rejects_bystander() {
        let vowels = [
            (730.0, 1090.0, 2440.0), // /a/
            (530.0, 1840.0, 2480.0), // /e/
            (270.0, 2290.0, 3010.0), // /i/
            (570.0, 840.0, 2410.0),  // /o/
            (300.0, 870.0, 2240.0),  // /u/
        ];
        // Speaker A: baritone, vocal tract scale 1.0
        let spk_a_enroll =
            synth_multi_vowel_speaker_16k(125.0, 1.0, 1000.0, 0.14, &vowels, 25, 3);
        // Owner single vowel /i/ at quiet -48 dBFS and +3 semitone pitch inflection (125 * 2^(3/12) ~= 148.7 Hz)
        let spk_a_single_i_inflected =
            synth_multi_vowel_speaker_16k(148.7, 1.0, 1000.0, 0.02, &[vowels[2]], 50, 1);
        // Bystander Speaker B: distinct pitch & vocal tract
        let spk_b = synth_multi_vowel_speaker_16k(245.0, 1.35, 2200.0, 0.14, &vowels, 20, 1);

        let mut eng = VoiceprintEngine::new();
        eng.start_enroll();
        let mut profile = None;
        for f in &spk_a_enroll {
            if let Some(p) = eng.push_enroll_frame(f, 0.90, -48.0) {
                profile = Some(p);
                break;
            }
        }
        let profile = profile.expect("quiet -48 dBFS multi-vowel enrollment should complete");
        assert!(profile.is_valid());
        eng.set_profile(Some(profile));

        // 1. Single vowel /i/ + +3 semitone pitch shift + quiet -48 dBFS must pass
        eng.reset_utterance();
        let mut res_a = VoiceprintVerifyResult {
            onset_ok: false,
            hold_ok: false,
            score: -1.0,
            is_voiced: false,
        };
        for f in &spk_a_single_i_inflected {
            res_a = eng.evaluate_16k(f, 0.90, -48.0, 0.58, false);
        }
        assert!(
            res_a.onset_ok && res_a.score >= 0.58,
            "owner single vowel /i/ with +3 st pitch shift failed: {res_a:?}"
        );

        // 2. Bystander Speaker B must be rejected
        eng.reset_utterance();
        let mut res_b = res_a;
        for f in &spk_b[..50] {
            res_b = eng.evaluate_16k(f, 0.90, -24.0, 0.58, false);
        }
        assert!(
            !res_b.onset_ok && res_b.score < 0.55,
            "bystander must be rejected: {res_b:?}"
        );

        // 3. Owner speaking immediately after bystander (no silence reset) recovers quickly
        let mut res_recover = res_b;
        for f in &spk_a_single_i_inflected[..30] {
            res_recover = eng.evaluate_16k(f, 0.90, -48.0, 0.58, false);
        }
        assert!(
            res_recover.onset_ok && res_recover.score >= 0.58,
            "owner must recover quickly after bystander: {res_recover:?}"
        );
    }

    #[test]
    fn silence_and_broadband_noise_never_advance_enrollment() {
        let mut eng = VoiceprintEngine::new();
        eng.start_enroll();
        let silence = [0.0f32; 160];
        for _ in 0..80 {
            assert!(eng.push_enroll_frame(&silence, 0.95, -20.0).is_none());
        }
        let mut seed = 0x9E37_79B9u32;
        let mut noise = [0.0f32; 160];
        for _ in 0..120 {
            for s in &mut noise {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *s = (((seed >> 8) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0) * 0.2;
            }
            assert!(eng.push_enroll_frame(&noise, 0.90, -20.0).is_none());
        }
        assert_eq!(eng.enroll_count(), 0);
        assert_eq!(eng.enroll_progress_pct(), 0);
        eng.cancel_enroll();
        assert!(!eng.is_enrolling());
    }
}
