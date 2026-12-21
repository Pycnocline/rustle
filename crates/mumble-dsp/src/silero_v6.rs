use std::collections::HashMap;
use std::sync::{Arc, Mutex, Weak};

const CONTEXT_SAMPLES: usize = 64;
const CHUNK_SAMPLES: usize = 512;
const PAD_RIGHT: usize = 64;
const PADDED_LEN: usize = CONTEXT_SAMPLES + CHUNK_SAMPLES + PAD_RIGHT; // 640
const STFT_KERNEL: usize = 256;
const STFT_HOP: usize = 128;
const N_BINS: usize = 129;
const T_STFT: usize = (PADDED_LEN - STFT_KERNEL) / STFT_HOP + 1; // 4
const HIDDEN: usize = 128;
const GATES: usize = 4 * HIDDEN; // 512
const LSTM_INPUT: usize = 2 * HIDDEN; // 256

struct Silero16kWeights {
    stft_basis: Vec<f32>, // [258, 256]
    enc0_w: Vec<f32>,     // [128, 129, 3]
    enc0_b: Vec<f32>,     // [128]
    enc1_w: Vec<f32>,     // [64, 128, 3]
    enc1_b: Vec<f32>,     // [64]
    enc2_w: Vec<f32>,     // [64, 64, 3]
    enc2_b: Vec<f32>,     // [64]
    enc3_w: Vec<f32>,     // [128, 64, 3]
    enc3_b: Vec<f32>,     // [128]
    lstm_w: Vec<f32>,     // [512, 256]
    lstm_b: Vec<f32>,     // [512]
    head_w: Vec<f32>,     // [128]
    head_b: f32,
}

struct RawReader<'a> {
    bytes: &'a [u8],
    off: usize,
}

impl<'a> RawReader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .off
            .checked_add(n)
            .filter(|&e| e <= self.bytes.len())
            .ok_or_else(|| "unexpected EOF reading Silero VAD weights".to_owned())?;
        let s = &self.bytes[self.off..end];
        self.off = end;
        Ok(s)
    }

    fn u32(&mut self) -> Result<u32, String> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn f32s(&mut self, cnt: usize) -> Result<Vec<f32>, String> {
        let nbytes = cnt
            .checked_mul(4)
            .ok_or_else(|| "Silero tensor byte length overflow".to_owned())?;
        let raw = self.take(nbytes)?;
        let (chunks, _) = raw.as_chunks::<4>();
        Ok(chunks.iter().copied().map(f32::from_le_bytes).collect())
    }
}

fn parse_16k_weights(bytes: &[u8]) -> Result<Silero16kWeights, String> {
    let mut r = RawReader { bytes, off: 0 };
    if r.take(4)? != b"SVAD" {
        return Err("invalid SVAD magic in Silero VAD 16k asset".to_owned());
    }
    let version = r.u32()?;
    if version != 1 {
        return Err(format!("unsupported SVAD version {version}"));
    }
    let n_tensors = r.u32()? as usize;
    let mut map: HashMap<String, (Vec<usize>, Vec<f32>)> = HashMap::with_capacity(n_tensors);

    for _ in 0..n_tensors {
        let name_len = r.u32()? as usize;
        let name = std::str::from_utf8(r.take(name_len)?)
            .map_err(|e| format!("invalid tensor name utf-8: {e}"))?
            .to_owned();
        let ndim = r.u32()? as usize;
        if ndim > 4 {
            return Err(format!("tensor {name}: ndim {ndim} > 4"));
        }
        let mut dims = Vec::with_capacity(ndim);
        let mut count = 1usize;
        for _ in 0..ndim {
            let d = r.u32()? as usize;
            count = count
                .checked_mul(d)
                .ok_or_else(|| format!("tensor {name}: dims overflow"))?;
            dims.push(d);
        }
        let data = r.f32s(count)?;
        if map.insert(name.clone(), (dims, data)).is_some() {
            return Err(format!("duplicate Silero tensor {name}"));
        }
    }
    if r.off != bytes.len() {
        return Err("trailing bytes in Silero VAD 16k asset".to_owned());
    }

    let mut take = |name: &str, expected: &[usize]| -> Result<Vec<f32>, String> {
        let (dims, data) = map
            .remove(name)
            .ok_or_else(|| format!("missing Silero tensor {name}"))?;
        if dims != expected {
            return Err(format!(
                "tensor {name} dims {dims:?} != expected {expected:?}"
            ));
        }
        Ok(data)
    };

    Ok(Silero16kWeights {
        stft_basis: take("stft_basis_16k", &[258, 256])?,
        enc0_w: take("enc0_w_16k", &[128, 129, 3])?,
        enc0_b: take("enc0_b_16k", &[128])?,
        enc1_w: take("enc1_w_16k", &[64, 128, 3])?,
        enc1_b: take("enc1_b_16k", &[64])?,
        enc2_w: take("enc2_w_16k", &[64, 64, 3])?,
        enc2_b: take("enc2_b_16k", &[64])?,
        enc3_w: take("enc3_w_16k", &[128, 64, 3])?,
        enc3_b: take("enc3_b_16k", &[128])?,
        lstm_w: take("lstm_w_16k", &[512, 256])?,
        lstm_b: take("lstm_b_16k", &[512])?,
        head_w: take("head_w_16k", &[128])?,
        head_b: take("head_b_16k", &[1])?[0],
    })
}

fn shared_16k_weights() -> Arc<Silero16kWeights> {
    static WEIGHTS: Mutex<Option<Weak<Silero16kWeights>>> = Mutex::new(None);
    let mut slot = WEIGHTS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(existing) = slot.as_ref().and_then(Weak::upgrade) {
        return existing;
    }
    let parsed = Arc::new(
        parse_16k_weights(include_bytes!("../assets/silero_vad_v6_16k.bin"))
            .expect("embedded Silero VAD v6.2 16 kHz weights must be valid"),
    );
    *slot = Some(Arc::downgrade(&parsed));
    parsed
}

#[inline]
fn sgemm(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
    debug_assert_eq!(a.len(), m * k);
    debug_assert_eq!(b.len(), k * n);
    debug_assert_eq!(c.len(), m * n);
    // SAFETY: Caller ensures exact row-major extents (a: [m, k], b: [k, n], c: [m, n]).
    unsafe {
        matrixmultiply::sgemm(
            m,
            k,
            n,
            1.0,
            a.as_ptr(),
            k as isize,
            1,
            b.as_ptr(),
            n as isize,
            1,
            0.0,
            c.as_mut_ptr(),
            n as isize,
            1,
        );
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[allow(clippy::too_many_arguments)]
fn conv1d_k3_p1_relu(
    src: &[f32],
    cin: usize,
    t_in: usize,
    w: &[f32],
    bias: &[f32],
    cout: usize,
    stride: usize,
    im2col: &mut [f32],
    dst: &mut [f32],
) -> usize {
    const K: usize = 3;
    const PAD: usize = 1;
    let t_out = (t_in + 2 * PAD - K) / stride + 1;
    let im2col_len = cin * K * t_out;
    let im2 = &mut im2col[..im2col_len];
    im2.fill(0.0);

    for t in 0..t_out {
        let base = t * stride;
        for c in 0..cin {
            let src_ch = &src[c * t_in..(c + 1) * t_in];
            for kk in 0..K {
                let pos = base + kk;
                if pos >= PAD && pos - PAD < t_in {
                    im2[(c * K + kk) * t_out + t] = src_ch[pos - PAD];
                }
            }
        }
    }

    let out_len = cout * t_out;
    let out = &mut dst[..out_len];
    sgemm(cout, t_out, cin * K, w, im2, out);
    for oc in 0..cout {
        let b = bias[oc];
        for v in &mut out[oc * t_out..(oc + 1) * t_out] {
            let y = *v + b;
            *v = if y > 0.0 { y } else { 0.0 };
        }
    }
    t_out
}

/// Exact, zero-allocation pure-Rust streaming Silero VAD v6.2 inference engine (16 kHz).
/// Implements the official `64`-sample rolling left context + `64`-sample right reflection
/// padding (`512 -> 576 -> 640 -> 4 STFT frames -> 4 Conv1d layers -> LSTM -> Head`).
pub struct SileroVadV6 {
    weights: Arc<Silero16kWeights>,
    context: [f32; CONTEXT_SAMPLES],
    h: [f32; HIDDEN],
    c: [f32; HIDDEN],
    xp: [f32; PADDED_LEN],
    frames: [f32; STFT_KERNEL * T_STFT],
    stft_conv: [f32; (N_BINS * 2) * T_STFT],
    mag: [f32; N_BINS * T_STFT],
    im2col: Vec<f32>,
    enc_a: Vec<f32>,
    enc_b: Vec<f32>,
}

impl Default for SileroVadV6 {
    fn default() -> Self {
        Self::new()
    }
}

impl SileroVadV6 {
    pub fn new() -> Self {
        Self {
            weights: shared_16k_weights(),
            context: [0.0; CONTEXT_SAMPLES],
            h: [0.0; HIDDEN],
            c: [0.0; HIDDEN],
            xp: [0.0; PADDED_LEN],
            frames: [0.0; STFT_KERNEL * T_STFT],
            stft_conv: [0.0; (N_BINS * 2) * T_STFT],
            mag: [0.0; N_BINS * T_STFT],
            im2col: vec![0.0; N_BINS * 3 * T_STFT],
            enc_a: vec![0.0; HIDDEN * T_STFT],
            enc_b: vec![0.0; HIDDEN * T_STFT],
        }
    }

    /// Resets both rolling audio context and LSTM recurrent state (full stream boundary reset).
    pub fn reset(&mut self) {
        self.context.fill(0.0);
        self.h.fill(0.0);
        self.c.fill(0.0);
    }

    /// Resets only the LSTM recurrent state (`h`, `c`) while preserving the 64-sample audio context
    /// so long-silence drift cannot lock out subsequent speech without inducing click/gap jumps.
    pub fn reset_rnn_only(&mut self) {
        self.h.fill(0.0);
        self.c.fill(0.0);
    }

    /// Runs streaming inference on one 512-sample (32 ms @ 16 kHz) frame with zero heap allocations.
    pub fn process_512(&mut self, chunk: &[f32; CHUNK_SAMPLES]) -> f32 {
        // 1. Prepend 64-sample rolling left context -> 576 samples, update context for next chunk
        self.xp[..CONTEXT_SAMPLES].copy_from_slice(&self.context);
        for (dst, &s) in self.xp[CONTEXT_SAMPLES..CONTEXT_SAMPLES + CHUNK_SAMPLES]
            .iter_mut()
            .zip(chunk.iter())
        {
            *dst = if s.is_finite() {
                s.clamp(-1.0, 1.0)
            } else {
                0.0
            };
        }
        self.context
            .copy_from_slice(&self.xp[CONTEXT_SAMPLES + CHUNK_SAMPLES - CONTEXT_SAMPLES..CONTEXT_SAMPLES + CHUNK_SAMPLES]);

        // 2. Right-only 64-sample reflection padding -> 640 samples (F.pad(x, (0, 64), "reflect"))
        let n = CONTEXT_SAMPLES + CHUNK_SAMPLES; // 576
        for i in 0..PAD_RIGHT {
            self.xp[n + i] = self.xp[n - 2 - i];
        }

        // 3. STFT magnitude: Conv1d(1 -> 258, k=256, s=128) -> [129, 4]
        for t in 0..T_STFT {
            let off = t * STFT_HOP;
            for j in 0..STFT_KERNEL {
                self.frames[j * T_STFT + t] = self.xp[off + j];
            }
        }
        let w = &self.weights;
        sgemm(
            N_BINS * 2,
            T_STFT,
            STFT_KERNEL,
            &w.stft_basis,
            &self.frames,
            &mut self.stft_conv,
        );
        for i in 0..N_BINS {
            for t in 0..T_STFT {
                let re = self.stft_conv[i * T_STFT + t];
                let im = self.stft_conv[(N_BINS + i) * T_STFT + t];
                self.mag[i * T_STFT + t] = (re * re + im * im).sqrt();
            }
        }

        // 4. 4-layer Conv1d+ReLU encoder reducing T_STFT (4) -> 4 -> 2 -> 1 -> 1
        let t0 = conv1d_k3_p1_relu(
            &self.mag,
            129,
            T_STFT,
            &w.enc0_w,
            &w.enc0_b,
            128,
            1,
            &mut self.im2col,
            &mut self.enc_a,
        );
        let t1 = conv1d_k3_p1_relu(
            &self.enc_a[..128 * t0],
            128,
            t0,
            &w.enc1_w,
            &w.enc1_b,
            64,
            2,
            &mut self.im2col,
            &mut self.enc_b,
        );
        let t2 = conv1d_k3_p1_relu(
            &self.enc_b[..64 * t1],
            64,
            t1,
            &w.enc2_w,
            &w.enc2_b,
            64,
            2,
            &mut self.im2col,
            &mut self.enc_a,
        );
        let t3 = conv1d_k3_p1_relu(
            &self.enc_a[..64 * t2],
            64,
            t2,
            &w.enc3_w,
            &w.enc3_b,
            128,
            1,
            &mut self.im2col,
            &mut self.enc_b,
        );
        debug_assert_eq!(t3, 1);

        // 5. LSTM (128 -> 128, PyTorch gate order i, f, g, o)
        let mut xh = [0.0f32; LSTM_INPUT];
        xh[..HIDDEN].copy_from_slice(&self.enc_b[..HIDDEN]);
        xh[HIDDEN..].copy_from_slice(&self.h);

        let mut gates = [0.0f32; GATES];
        sgemm(GATES, 1, LSTM_INPUT, &w.lstm_w, &xh, &mut gates);

        for j in 0..HIDDEN {
            let ig = sigmoid(gates[j] + w.lstm_b[j]);
            let fg = sigmoid(gates[HIDDEN + j] + w.lstm_b[HIDDEN + j]);
            let gg = (gates[2 * HIDDEN + j] + w.lstm_b[2 * HIDDEN + j]).tanh();
            let og = sigmoid(gates[3 * HIDDEN + j] + w.lstm_b[3 * HIDDEN + j]);
            let c_new = fg * self.c[j] + ig * gg;
            self.c[j] = if c_new.is_finite() { c_new } else { 0.0 };
            let h_new = og * self.c[j].tanh();
            self.h[j] = if h_new.is_finite() { h_new } else { 0.0 };
        }

        // 6. Decoder: ReLU -> 1x1 conv -> sigmoid
        let mut logit = w.head_b;
        for j in 0..HIDDEN {
            logit += self.h[j].max(0.0) * w.head_w[j];
        }
        let prob = sigmoid(logit);
        if prob.is_finite() {
            prob.clamp(0.0, 1.0)
        } else {
            0.0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    fn synth_speech_16k(secs: usize) -> Vec<f32> {
        let sr = 16_000.0f32;
        let mut out = vec![0.0f32; 16_000 * secs];
        let mut seed = 42u32;
        let mut phase = 0.0f32;
        let vowels = [
            (730.0f32, 1090.0f32, 2440.0f32),
            (270.0, 2290.0, 3010.0),
            (530.0, 1840.0, 2480.0),
            (300.0, 870.0, 2240.0),
        ];
        for (i, s) in out.iter_mut().enumerate() {
            let t = i as f32 / sr;
            let syl = ((t * 4.0) as usize) % 4;
            let frac = (t * 4.0).fract();
            let (f1, f2, f3) = vowels[syl];
            let f0 = 125.0 + 25.0 * (TAU * 0.9 * t).sin() + 10.0 * (TAU * 2.3 * t).cos();
            phase += f0 / sr;
            if phase >= 1.0 {
                phase -= 1.0;
            }
            let env = if frac < 0.08 {
                frac / 0.08
            } else if frac < 0.75 {
                1.0
            } else if frac < 0.85 {
                (0.85 - frac) / 0.10
            } else {
                0.0
            };
            let mut v = 0.0f32;
            for h in 1..30 {
                let f = f0 * h as f32;
                let g1 = (-((f - f1) / 90.0).powi(2)).exp();
                let g2 = 0.65 * (-((f - f2) / 130.0).powi(2)).exp();
                let g3 = 0.30 * (-((f - f3) / 180.0).powi(2)).exp();
                let tilt = 1.0 / (1.0 + (f / 1200.0));
                v += (g1 + g2 + g3) * tilt * (TAU * h as f32 * phase).sin();
            }
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let wn = ((seed >> 8) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0;
            let fric = if frac < 0.12 { wn * 0.04 } else { 0.0 };
            *s = (v * 0.12 * env + fric).clamp(-0.9, 0.9);
        }
        out
    }

    #[test]
    fn silero_v6_16k_context_detects_speech_and_rejects_silence_and_noise() {
        let mut vad = SileroVadV6::new();
        let speech = synth_speech_16k(3);
        let mut max_speech_prob = 0.0f32;
        let mut speech_hits = 0usize;
        for arr in speech.as_chunks::<CHUNK_SAMPLES>().0 {
            let p = vad.process_512(arr);
            max_speech_prob = max_speech_prob.max(p);
            if p >= 0.45 {
                speech_hits += 1;
            }
        }
        assert!(
            max_speech_prob > 0.85 && speech_hits >= 15,
            "expected Silero v6.2 with 64-sample context to fire strongly on speech, max_prob={max_speech_prob}, hits={speech_hits}"
        );

        vad.reset();
        let silence = [0.0f32; CHUNK_SAMPLES];
        let mut max_silence_prob = 0.0f32;
        for _ in 0..80 {
            max_silence_prob = max_silence_prob.max(vad.process_512(&silence));
        }
        assert!(
            max_silence_prob < 0.05,
            "silence must stay well below threshold, got {max_silence_prob}"
        );

        vad.reset();
        let mut seed = 12345u32;
        let mut max_noise_prob = 0.0f32;
        let mut noise = [0.0f32; CHUNK_SAMPLES];
        for _ in 0..80 {
            for s in &mut noise {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *s = (((seed >> 8) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0) * 0.05;
            }
            max_noise_prob = max_noise_prob.max(vad.process_512(&noise));
        }
        assert!(
            max_noise_prob < 0.15,
            "stationary white noise must not trigger speech, got {max_noise_prob}"
        );
    }
}
