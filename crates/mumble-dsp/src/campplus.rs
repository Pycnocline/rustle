use std::collections::HashMap;
use std::f32::consts::TAU;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};

pub const CAMPPLUS_EMBED_DIM: usize = 192;

const SAMPLE_RATE_16K: f32 = 16_000.0;
const FBANK_WIN_LEN: usize = 400; // 25 ms @ 16 kHz
const FBANK_HOP_LEN: usize = 160; // 10 ms @ 16 kHz
const FBANK_FFT_SIZE: usize = 512;
const FBANK_HALF_BINS: usize = FBANK_FFT_SIZE / 2; // 256
const N_MELS: usize = 80;
const SEG_LEN: usize = 100; // 100 frames after stride-2 TDNN (~2.0 s)
const MIN_AUDIO_SAMPLES: usize = 1_600; // 100 ms @ 16 kHz
const DENSE_CAP: usize = 1024;

struct QuantConv {
    cout: usize,
    cin_k: usize,
    scales: Vec<f32>,
    weights_i8: Vec<i8>,
    bias: Option<Vec<f32>>,
}

impl QuantConv {
    fn dequant_into(&self, dst: &mut Vec<f32>) {
        let total = self.cout * self.cin_k;
        dst.resize(total, 0.0);
        for oc in 0..self.cout {
            let s = self.scales[oc];
            let base = oc * self.cin_k;
            let src_row = &self.weights_i8[base..base + self.cin_k];
            let dst_row = &mut dst[base..base + self.cin_k];
            for (d, &q) in dst_row.iter_mut().zip(src_row.iter()) {
                *d = f32::from(q) * s;
            }
        }
    }

    fn dequant_to_f32(&self) -> F32Conv {
        let mut weights = Vec::new();
        self.dequant_into(&mut weights);
        F32Conv {
            cout: self.cout,
            weights,
            bias: self.bias.clone(),
        }
    }

    /// Reorders Conv1d weights from `[cout, cin, k]` to `[cout, k, cin]` so time-major
    /// slices `[t + kk, 0..cin]` can be copied contiguously without striding.
    fn reorder_cin_k_to_k_cin(&mut self, cin: usize, k: usize) {
        debug_assert_eq!(self.cin_k, cin * k);
        let mut reordered = vec![0i8; self.weights_i8.len()];
        for oc in 0..self.cout {
            let base = oc * self.cin_k;
            for c in 0..cin {
                for kk in 0..k {
                    reordered[base + kk * cin + c] = self.weights_i8[base + c * k + kk];
                }
            }
        }
        self.weights_i8 = reordered;
    }
}

struct F32Conv {
    cout: usize,
    weights: Vec<f32>,
    bias: Option<Vec<f32>>,
}

struct BnParams {
    scale: Vec<f32>,
    shift: Vec<f32>,
}

struct CamLayerWeights {
    bn: BnParams,
    linear1: QuantConv,
    local: QuantConv,
    cam1: QuantConv,
    cam2: QuantConv,
}

struct CamBlockWeights {
    layers: Vec<CamLayerWeights>,
    transit_bn: BnParams,
    transit_conv: QuantConv,
}

struct ResBlockWeights {
    conv1: F32Conv,
    conv2: F32Conv,
    shortcut: Option<F32Conv>,
}

struct CamPlusWeights {
    head_conv1: F32Conv,
    head_l1_0: ResBlockWeights,
    head_l1_1: ResBlockWeights,
    head_l2_0: ResBlockWeights,
    head_l2_1: ResBlockWeights,
    head_conv2: F32Conv,
    tdnn: QuantConv,
    blocks: [CamBlockWeights; 3],
    dense: QuantConv,
}

enum RawTensor {
    F32(Vec<usize>, Vec<f32>),
    I8PerChannel(Vec<usize>, Vec<f32>, Vec<i8>),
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
            .ok_or_else(|| "unexpected EOF reading CAM++ weights".to_owned())?;
        let s = &self.bytes[self.off..end];
        self.off = end;
        Ok(s)
    }

    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }

    fn u32(&mut self) -> Result<u32, String> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn f32s(&mut self, count: usize) -> Result<Vec<f32>, String> {
        let nbytes = count
            .checked_mul(4)
            .ok_or_else(|| "CAM++ f32 tensor byte length overflow".to_owned())?;
        let raw = self.take(nbytes)?;
        let (chunks, _) = raw.as_chunks::<4>();
        Ok(chunks.iter().copied().map(f32::from_le_bytes).collect())
    }

    fn i8s(&mut self, count: usize) -> Result<Vec<i8>, String> {
        let raw = self.take(count)?;
        Ok(raw.iter().map(|&b| b as i8).collect())
    }
}

fn parse_weights(bytes: &[u8]) -> Result<CamPlusWeights, String> {
    let mut r = RawReader { bytes, off: 0 };
    if r.take(4)? != b"CMP+" {
        return Err("invalid CMP+ magic in CAM++ asset".to_owned());
    }
    let version = r.u32()?;
    if version != 1 {
        return Err(format!("unsupported CMP+ version {version}"));
    }
    let n_tensors = r.u32()? as usize;
    let mut map: HashMap<String, RawTensor> = HashMap::with_capacity(n_tensors);

    for _ in 0..n_tensors {
        let name_len = r.u32()? as usize;
        let name = std::str::from_utf8(r.take(name_len)?)
            .map_err(|e| format!("invalid CAM++ tensor name utf-8: {e}"))?
            .to_owned();
        let dtype = r.u8()?;
        let ndim = r.u32()? as usize;
        if ndim == 0 || ndim > 4 {
            return Err(format!("CAM++ tensor {name}: invalid ndim {ndim}"));
        }
        let mut dims = Vec::with_capacity(ndim);
        let mut count = 1usize;
        for _ in 0..ndim {
            let d = r.u32()? as usize;
            count = count
                .checked_mul(d)
                .ok_or_else(|| format!("CAM++ tensor {name}: dims overflow"))?;
            dims.push(d);
        }
        let tensor = match dtype {
            0 => RawTensor::F32(dims, r.f32s(count)?),
            1 => {
                let cout = dims[0];
                let scales = r.f32s(cout)?;
                let q = r.i8s(count)?;
                RawTensor::I8PerChannel(dims, scales, q)
            }
            _ => return Err(format!("CAM++ tensor {name}: unsupported dtype {dtype}")),
        };
        if map.insert(name.clone(), tensor).is_some() {
            return Err(format!("duplicate CAM++ tensor {name}"));
        }
    }
    if r.off != bytes.len() {
        return Err("trailing bytes in CAM++ asset".to_owned());
    }

    fn take_f32(
        map: &mut HashMap<String, RawTensor>,
        name: &str,
        expected: &[usize],
    ) -> Result<Vec<f32>, String> {
        match map.remove(name) {
            Some(RawTensor::F32(dims, vals)) if dims == expected => Ok(vals),
            Some(RawTensor::F32(dims, _)) => {
                Err(format!("tensor {name} dims {dims:?} != {expected:?}"))
            }
            Some(_) => Err(format!("tensor {name} expected f32")),
            None => Err(format!("missing tensor {name}")),
        }
    }

    fn take_conv(
        map: &mut HashMap<String, RawTensor>,
        prefix: &str,
        expected_w: &[usize],
        has_bias: bool,
    ) -> Result<QuantConv, String> {
        let wname = format!("{prefix}.w");
        let (scales, weights_i8) = match map.remove(&wname) {
            Some(RawTensor::I8PerChannel(dims, sc, q)) if dims == expected_w => (sc, q),
            Some(RawTensor::I8PerChannel(dims, _, _)) => {
                return Err(format!("tensor {wname} dims {dims:?} != {expected_w:?}"));
            }
            Some(_) => return Err(format!("tensor {wname} expected i8")),
            None => return Err(format!("missing tensor {wname}")),
        };
        let cout = expected_w[0];
        let cin_k: usize = expected_w[1..].iter().product();
        let bias = if has_bias {
            let bname = format!("{prefix}.b");
            Some(take_f32(map, &bname, &[cout])?)
        } else {
            None
        };
        Ok(QuantConv {
            cout,
            cin_k,
            scales,
            weights_i8,
            bias,
        })
    }

    fn take_bn(
        map: &mut HashMap<String, RawTensor>,
        prefix: &str,
        c: usize,
    ) -> Result<BnParams, String> {
        let scale = take_f32(map, &format!("{prefix}.scale"), &[c])?;
        let shift = take_f32(map, &format!("{prefix}.shift"), &[c])?;
        Ok(BnParams { scale, shift })
    }

    let head_conv1 = take_conv(&mut map, "head.conv1", &[32, 1, 3, 3], true)?.dequant_to_f32();
    let head_l1_0 = ResBlockWeights {
        conv1: take_conv(&mut map, "head.layer1.0.conv1", &[32, 32, 3, 3], true)?
            .dequant_to_f32(),
        conv2: take_conv(&mut map, "head.layer1.0.conv2", &[32, 32, 3, 3], true)?
            .dequant_to_f32(),
        shortcut: Some(
            take_conv(
                &mut map,
                "head.layer1.0.shortcut",
                &[32, 32, 1, 1],
                true,
            )?
            .dequant_to_f32(),
        ),
    };
    let head_l1_1 = ResBlockWeights {
        conv1: take_conv(&mut map, "head.layer1.1.conv1", &[32, 32, 3, 3], true)?
            .dequant_to_f32(),
        conv2: take_conv(&mut map, "head.layer1.1.conv2", &[32, 32, 3, 3], true)?
            .dequant_to_f32(),
        shortcut: None,
    };
    let head_l2_0 = ResBlockWeights {
        conv1: take_conv(&mut map, "head.layer2.0.conv1", &[32, 32, 3, 3], true)?
            .dequant_to_f32(),
        conv2: take_conv(&mut map, "head.layer2.0.conv2", &[32, 32, 3, 3], true)?
            .dequant_to_f32(),
        shortcut: Some(
            take_conv(
                &mut map,
                "head.layer2.0.shortcut",
                &[32, 32, 1, 1],
                true,
            )?
            .dequant_to_f32(),
        ),
    };
    let head_l2_1 = ResBlockWeights {
        conv1: take_conv(&mut map, "head.layer2.1.conv1", &[32, 32, 3, 3], true)?
            .dequant_to_f32(),
        conv2: take_conv(&mut map, "head.layer2.1.conv2", &[32, 32, 3, 3], true)?
            .dequant_to_f32(),
        shortcut: None,
    };
    let head_conv2 = take_conv(&mut map, "head.conv2", &[32, 32, 3, 3], true)?.dequant_to_f32();
    let mut tdnn = take_conv(&mut map, "xvector.tdnn", &[128, 320, 5], true)?;
    tdnn.reorder_cin_k_to_k_cin(320, 5);

    let mut c_in = 128usize;
    let mut blocks_vec = Vec::with_capacity(3);
    for (b_idx, n_layers) in [(1usize, 12usize), (2, 24), (3, 16)] {
        let mut layers = Vec::with_capacity(n_layers);
        for l_idx in 1..=n_layers {
            let pfx = format!("xvector.block{b_idx}.tdnnd{l_idx}");
            let bn = take_bn(&mut map, &format!("{pfx}.bn"), c_in)?;
            let linear1 = take_conv(&mut map, &format!("{pfx}.linear1"), &[128, c_in, 1], true)?;
            let mut local = take_conv(&mut map, &format!("{pfx}.local"), &[32, 128, 3], false)?;
            local.reorder_cin_k_to_k_cin(128, 3);
            let cam1 = take_conv(&mut map, &format!("{pfx}.cam1"), &[64, 128, 1], true)?;
            let cam2 = take_conv(&mut map, &format!("{pfx}.cam2"), &[32, 64, 1], true)?;
            layers.push(CamLayerWeights {
                bn,
                linear1,
                local,
                cam1,
                cam2,
            });
            c_in += 32;
        }
        let tpfx = format!("xvector.transit{b_idx}");
        let transit_bn = take_bn(&mut map, &format!("{tpfx}.bn"), c_in)?;
        let c_out = c_in / 2;
        let transit_conv = take_conv(&mut map, &tpfx, &[c_out, c_in, 1], b_idx == 3)?;
        blocks_vec.push(CamBlockWeights {
            layers,
            transit_bn,
            transit_conv,
        });
        c_in = c_out;
    }
    let dense = take_conv(&mut map, "xvector.dense", &[CAMPPLUS_EMBED_DIM, 1024], true)?;
    if !map.is_empty() {
        return Err(format!("unexpected extra tensors in CAM++ asset: {}", map.len()));
    }

    let [b1, b2, b3] = blocks_vec
        .try_into()
        .map_err(|_| "expected exactly 3 CAM++ blocks".to_owned())?;

    Ok(CamPlusWeights {
        head_conv1,
        head_l1_0,
        head_l1_1,
        head_l2_0,
        head_l2_1,
        head_conv2,
        tdnn,
        blocks: [b1, b2, b3],
        dense,
    })
}

fn shared_weights() -> Arc<CamPlusWeights> {
    static WEIGHTS: Mutex<Option<Weak<CamPlusWeights>>> = Mutex::new(None);
    let mut slot = WEIGHTS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(existing) = slot.as_ref().and_then(Weak::upgrade) {
        return existing;
    }
    let parsed = Arc::new(
        parse_weights(include_bytes!("../assets/campplus_zh_en_int8.bin"))
            .expect("embedded CAM++ ZH/EN int8 weights must be valid"),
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
fn kaldi_mel(freq_hz: f32) -> f32 {
    1127.0 * (1.0 + freq_hz / 700.0).ln()
}

#[derive(Clone, Copy)]
struct MelSpan {
    start: u16,
    len: u16,
    offset: u16,
}

struct KaldiFbank80 {
    povey: [f32; FBANK_WIN_LEN],
    bit_rev: [u16; FBANK_FFT_SIZE],
    twiddle_cos: [f32; FBANK_FFT_SIZE / 2],
    twiddle_sin: [f32; FBANK_FFT_SIZE / 2],
    mel_spans: [MelSpan; N_MELS],
    mel_weights: Vec<f32>,
    frame_buf: [f32; FBANK_WIN_LEN],
    fft_re: [f32; FBANK_FFT_SIZE],
    fft_im: [f32; FBANK_FFT_SIZE],
    power: [f32; FBANK_HALF_BINS],
}

impl KaldiFbank80 {
    fn new() -> Self {
        let mut povey = [0.0f32; FBANK_WIN_LEN];
        let denom = (FBANK_WIN_LEN - 1) as f64;
        for (i, w) in povey.iter_mut().enumerate() {
            let h = 0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / denom).cos();
            *w = h.max(0.0).powf(0.85) as f32;
        }

        let mut bit_rev = [0u16; FBANK_FFT_SIZE];
        let bits = FBANK_FFT_SIZE.trailing_zeros();
        for (i, br) in bit_rev.iter_mut().enumerate() {
            *br = (i.reverse_bits() >> (usize::BITS - bits)) as u16;
        }

        let mut twiddle_cos = [0.0f32; FBANK_FFT_SIZE / 2];
        let mut twiddle_sin = [0.0f32; FBANK_FFT_SIZE / 2];
        for k in 0..(FBANK_FFT_SIZE / 2) {
            let angle = -TAU * k as f32 / FBANK_FFT_SIZE as f32;
            twiddle_cos[k] = angle.cos();
            twiddle_sin[k] = angle.sin();
        }

        let mel_low = kaldi_mel(20.0);
        let mel_high = kaldi_mel(SAMPLE_RATE_16K * 0.5); // 8000 Hz (matches torchaudio kaldi default)
        let mel_delta = (mel_high - mel_low) / (N_MELS + 1) as f32;
        let fft_bin_width = SAMPLE_RATE_16K / FBANK_FFT_SIZE as f32;

        let mut mel_spans = [MelSpan {
            start: 0,
            len: 0,
            offset: 0,
        }; N_MELS];
        let mut mel_weights = Vec::with_capacity(1024);

        for (m, span) in mel_spans.iter_mut().enumerate() {
            let left = mel_low + m as f32 * mel_delta;
            let center = mel_low + (m + 1) as f32 * mel_delta;
            let right = mel_low + (m + 2) as f32 * mel_delta;
            let offset = mel_weights.len() as u16;
            let mut first = None;
            let mut last = 0usize;
            for k in 0..FBANK_HALF_BINS {
                let mel = kaldi_mel(fft_bin_width * k as f32);
                if mel > left && mel < right {
                    let w = if mel <= center {
                        (mel - left) / (center - left)
                    } else {
                        (right - mel) / (right - center)
                    };
                    if first.is_none() {
                        first = Some(k);
                    }
                    last = k;
                    mel_weights.push(w);
                } else if first.is_some() {
                    break;
                }
            }
            if let Some(start) = first {
                *span = MelSpan {
                    start: start as u16,
                    len: (last - start + 1) as u16,
                    offset,
                };
            }
        }

        Self {
            povey,
            bit_rev,
            twiddle_cos,
            twiddle_sin,
            mel_spans,
            mel_weights,
            frame_buf: [0.0; FBANK_WIN_LEN],
            fft_re: [0.0; FBANK_FFT_SIZE],
            fft_im: [0.0; FBANK_FFT_SIZE],
            power: [0.0; FBANK_HALF_BINS],
        }
    }

    /// Computes global-mean-normalized 80-dim Kaldi log-Mel Fbank in `[80, T]` row-major layout.
    fn compute_cmn(&mut self, pcm: &[f32], out: &mut Vec<f32>) -> usize {
        let mut sum_sq = 0.0f64;
        for &s in pcm {
            if s.is_finite() {
                let v = f64::from(s);
                sum_sq += v * v;
            }
        }
        let rms = (sum_sq / pcm.len().max(1) as f64).sqrt() as f32;
        let gain = if rms > 1e-7 { 0.1 / rms } else { 1.0 };

        let num_frames = if pcm.len() < FBANK_WIN_LEN {
            1
        } else {
            1 + (pcm.len() - FBANK_WIN_LEN) / FBANK_HOP_LEN
        };
        out.resize(N_MELS * num_frames, 0.0);

        for t in 0..num_frames {
            let start = t * FBANK_HOP_LEN;
            for (i, dst) in self.frame_buf.iter_mut().enumerate() {
                let s = pcm.get(start + i).copied().unwrap_or(0.0);
                *dst = if s.is_finite() { s * gain } else { 0.0 };
            }

            // DC removal
            let mean: f32 = self.frame_buf.iter().copied().sum::<f32>() / FBANK_WIN_LEN as f32;
            for s in &mut self.frame_buf {
                *s -= mean;
            }

            // Kaldi pre-emphasis (0.97)
            for i in (1..FBANK_WIN_LEN).rev() {
                self.frame_buf[i] -= 0.97 * self.frame_buf[i - 1];
            }
            self.frame_buf[0] -= 0.97 * self.frame_buf[0];

            // Povey window + zero-pad to 512 in bit-reversed order
            self.fft_re.fill(0.0);
            self.fft_im.fill(0.0);
            for i in 0..FBANK_WIN_LEN {
                let br = self.bit_rev[i] as usize;
                self.fft_re[br] = self.frame_buf[i] * self.povey[i];
            }

            // Radix-2 Cooley-Tukey FFT
            let mut len = 2usize;
            while len <= FBANK_FFT_SIZE {
                let half = len / 2;
                let step = FBANK_FFT_SIZE / len;
                let mut i = 0usize;
                while i < FBANK_FFT_SIZE {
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

            for k in 0..FBANK_HALF_BINS {
                let re = self.fft_re[k];
                let im = self.fft_im[k];
                self.power[k] = re * re + im * im;
            }

            for m in 0..N_MELS {
                let span = self.mel_spans[m];
                let sb = span.start as usize;
                let l = span.len as usize;
                let off = span.offset as usize;
                let mut e = 0.0f32;
                for (&p, &w) in self.power[sb..sb + l]
                    .iter()
                    .zip(self.mel_weights[off..off + l].iter())
                {
                    e += p * w;
                }
                out[m * num_frames + t] = e.max(f32::EPSILON).ln();
            }
        }

        // Global-mean normalization across time for each Mel band
        let inv_t = 1.0 / num_frames as f32;
        for m in 0..N_MELS {
            let row = &mut out[m * num_frames..(m + 1) * num_frames];
            let mean: f32 = row.iter().copied().sum::<f32>() * inv_t;
            for v in row.iter_mut() {
                *v -= mean;
            }
        }

        num_frames
    }
}

#[inline]
fn gemm_i8_bt_scalar(
    w: &QuantConv,
    b_t: &[f32],
    n: usize,
    dst_t: &mut [f32],
    dst_stride: usize,
    relu: bool,
) {
    let m = w.cout;
    let k = w.cin_k;
    let bias = w.bias.as_deref();
    debug_assert_eq!(b_t.len(), n * k);
    for oc in 0..m {
        let sc = w.scales[oc];
        let bi = bias.map_or(0.0, |bs| bs[oc]);
        let w_row = &w.weights_i8[oc * k..(oc + 1) * k];
        for t in 0..n {
            let x_row = &b_t[t * k..(t + 1) * k];
            let mut acc = 0.0f32;
            for (&q, &x) in w_row.iter().zip(x_row.iter()) {
                acc += f32::from(q) * x;
            }
            let y = acc * sc + bi;
            dst_t[t * dst_stride + oc] = if relu && y < 0.0 { 0.0 } else { y };
        }
    }
}

#[inline]
fn dot_i8_f32_scalar(w: &[i8], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (&q, &v) in w.iter().zip(x.iter()) {
        acc += f32::from(q) * v;
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn hsum_m256(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let sum4 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehl_ps(sum4, sum4);
    let sum2 = _mm_add_ps(sum4, shuf);
    let sum1 = _mm_shuffle_ps(sum2, sum2, 1);
    _mm_cvtss_f32(_mm_add_ss(sum2, sum1))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_i8_f32_avx2(w: &[i8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let len = w.len().min(x.len());
    let wp = w.as_ptr();
    let xp = x.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    unsafe {
        while i + 16 <= len {
            let w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                wp.add(i) as *const __m128i
            )));
            let x0 = _mm256_loadu_ps(xp.add(i));
            acc0 = _mm256_fmadd_ps(w0, x0, acc0);

            let w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                wp.add(i + 8) as *const __m128i
            )));
            let x1 = _mm256_loadu_ps(xp.add(i + 8));
            acc1 = _mm256_fmadd_ps(w1, x1, acc1);
            i += 16;
        }
        if i + 8 <= len {
            let w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                wp.add(i) as *const __m128i
            )));
            let x0 = _mm256_loadu_ps(xp.add(i));
            acc0 = _mm256_fmadd_ps(w0, x0, acc0);
            i += 8;
        }
        let mut sum = hsum_m256(_mm256_add_ps(acc0, acc1));
        while i < len {
            sum += f32::from(*wp.add(i)) * *xp.add(i);
            i += 1;
        }
        sum
    }
}

/// Fused int8-weight x f32-activation GEMM using AVX2+FMA with a `2 x 6` register tile.
/// Expects `m % 2 == 0` and `k % 8 == 0` (guaranteed for all CAM++ TDNN/CAM/Transit layers).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_i8_bt_avx2(
    w: &QuantConv,
    b_t: &[f32],
    n: usize,
    dst_t: &mut [f32],
    dst_stride: usize,
    relu: bool,
) {
    use std::arch::x86_64::*;
    let m = w.cout;
    let k = w.cin_k;
    let bias = w.bias.as_deref();
    let wp = w.weights_i8.as_ptr();
    let bp = b_t.as_ptr();
    let dp = dst_t.as_mut_ptr();

    unsafe {
        let mut oc = 0usize;
        while oc + 2 <= m {
            let w0p = wp.add(oc * k);
            let w1p = w0p.add(k);
            let s0 = w.scales[oc];
            let s1 = w.scales[oc + 1];
            let b0 = bias.map_or(0.0, |bs| bs[oc]);
            let b1 = bias.map_or(0.0, |bs| bs[oc + 1]);

            let mut t = 0usize;
            while t + 6 <= n {
                let bp0 = bp.add(t * k);
                let bp1 = bp0.add(k);
                let bp2 = bp1.add(k);
                let bp3 = bp2.add(k);
                let bp4 = bp3.add(k);
                let bp5 = bp4.add(k);

                let mut a00 = _mm256_setzero_ps();
                let mut a01 = _mm256_setzero_ps();
                let mut a02 = _mm256_setzero_ps();
                let mut a03 = _mm256_setzero_ps();
                let mut a04 = _mm256_setzero_ps();
                let mut a05 = _mm256_setzero_ps();

                let mut a10 = _mm256_setzero_ps();
                let mut a11 = _mm256_setzero_ps();
                let mut a12 = _mm256_setzero_ps();
                let mut a13 = _mm256_setzero_ps();
                let mut a14 = _mm256_setzero_ps();
                let mut a15 = _mm256_setzero_ps();

                let mut kk = 0usize;
                while kk + 8 <= k {
                    let wv0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                        w0p.add(kk) as *const __m128i,
                    )));
                    let wv1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                        w1p.add(kk) as *const __m128i,
                    )));

                    let bv0 = _mm256_loadu_ps(bp0.add(kk));
                    a00 = _mm256_fmadd_ps(wv0, bv0, a00);
                    a10 = _mm256_fmadd_ps(wv1, bv0, a10);

                    let bv1 = _mm256_loadu_ps(bp1.add(kk));
                    a01 = _mm256_fmadd_ps(wv0, bv1, a01);
                    a11 = _mm256_fmadd_ps(wv1, bv1, a11);

                    let bv2 = _mm256_loadu_ps(bp2.add(kk));
                    a02 = _mm256_fmadd_ps(wv0, bv2, a02);
                    a12 = _mm256_fmadd_ps(wv1, bv2, a12);

                    let bv3 = _mm256_loadu_ps(bp3.add(kk));
                    a03 = _mm256_fmadd_ps(wv0, bv3, a03);
                    a13 = _mm256_fmadd_ps(wv1, bv3, a13);

                    let bv4 = _mm256_loadu_ps(bp4.add(kk));
                    a04 = _mm256_fmadd_ps(wv0, bv4, a04);
                    a14 = _mm256_fmadd_ps(wv1, bv4, a14);

                    let bv5 = _mm256_loadu_ps(bp5.add(kk));
                    a05 = _mm256_fmadd_ps(wv0, bv5, a05);
                    a15 = _mm256_fmadd_ps(wv1, bv5, a15);

                    kk += 8;
                }

                let sums0 = [
                    hsum_m256(a00),
                    hsum_m256(a01),
                    hsum_m256(a02),
                    hsum_m256(a03),
                    hsum_m256(a04),
                    hsum_m256(a05),
                ];
                let sums1 = [
                    hsum_m256(a10),
                    hsum_m256(a11),
                    hsum_m256(a12),
                    hsum_m256(a13),
                    hsum_m256(a14),
                    hsum_m256(a15),
                ];
                for j in 0..6 {
                    let mut y0 = sums0[j] * s0 + b0;
                    let mut y1 = sums1[j] * s1 + b1;
                    if relu {
                        if y0 < 0.0 {
                            y0 = 0.0;
                        }
                        if y1 < 0.0 {
                            y1 = 0.0;
                        }
                    }
                    let row = dp.add((t + j) * dst_stride + oc);
                    *row = y0;
                    *row.add(1) = y1;
                }
                t += 6;
            }

            while t < n {
                let bpt = bp.add(t * k);
                let mut a0 = _mm256_setzero_ps();
                let mut a1 = _mm256_setzero_ps();
                let mut kk = 0usize;
                while kk + 8 <= k {
                    let wv0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                        w0p.add(kk) as *const __m128i,
                    )));
                    let wv1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                        w1p.add(kk) as *const __m128i,
                    )));
                    let bv = _mm256_loadu_ps(bpt.add(kk));
                    a0 = _mm256_fmadd_ps(wv0, bv, a0);
                    a1 = _mm256_fmadd_ps(wv1, bv, a1);
                    kk += 8;
                }
                let mut y0 = hsum_m256(a0) * s0 + b0;
                let mut y1 = hsum_m256(a1) * s1 + b1;
                if relu {
                    if y0 < 0.0 {
                        y0 = 0.0;
                    }
                    if y1 < 0.0 {
                        y1 = 0.0;
                    }
                }
                let row = dp.add(t * dst_stride + oc);
                *row = y0;
                *row.add(1) = y1;
                t += 1;
            }
            oc += 2;
        }
    }
}

#[inline]
fn dot_i8_f32(w: &[i8], x: &[f32], use_avx2: bool) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        // SAFETY: Caller verified runtime AVX2+FMA support.
        return unsafe { dot_i8_f32_avx2(w, x) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = use_avx2;
    dot_i8_f32_scalar(w, x)
}

#[inline]
fn gemm_i8_bt(
    w: &QuantConv,
    b_t: &[f32],
    n: usize,
    dst_t: &mut [f32],
    dst_stride: usize,
    relu: bool,
    use_avx2: bool,
) {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 && w.cout.is_multiple_of(2) && w.cin_k.is_multiple_of(8) {
        // SAFETY: Caller verified runtime AVX2+FMA support and tile divisibility.
        unsafe {
            gemm_i8_bt_avx2(w, b_t, n, dst_t, dst_stride, relu);
        }
        return;
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = use_avx2;
    gemm_i8_bt_scalar(w, b_t, n, dst_t, dst_stride, relu);
}

#[inline]
fn is_cancelled(cancel: Option<(&AtomicU64, u64)>) -> bool {
    cancel.is_some_and(|(atom, expected_gen)| atom.load(Ordering::Relaxed) != expected_gen)
}

/// Pure-Rust inference runner for Alibaba 3D-Speaker CAM++ (ZH/EN, 192-dim L2-normalized embedding).
/// Holds reusable scratch buffers and an `Arc` to lazily-parsed int8 weights (~6.83 MiB).
pub(crate) struct CamPlusRunner {
    weights: Arc<CamPlusWeights>,
    fbank: KaldiFbank80,
    use_avx2: bool,
    feat_buf: Vec<f32>,
    fcm_a: Vec<f32>,
    fcm_b: Vec<f32>,
    fcm_c: Vec<f32>,
    fcm_bt: Vec<f32>,
    im2col: Vec<f32>,
    dense_a: Vec<f32>,
    dense_b: Vec<f32>,
    bn_t: Vec<f32>,
    mid_t: Vec<f32>,
    local_t: Vec<f32>,
}

impl CamPlusRunner {
    pub(crate) fn new() -> Self {
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx2 = false;
        Self {
            weights: shared_weights(),
            fbank: KaldiFbank80::new(),
            use_avx2,
            feat_buf: Vec::new(),
            fcm_a: Vec::new(),
            fcm_b: Vec::new(),
            fcm_c: Vec::new(),
            fcm_bt: Vec::new(),
            im2col: Vec::new(),
            dense_a: Vec::new(),
            dense_b: Vec::new(),
            bn_t: Vec::new(),
            mid_t: Vec::new(),
            local_t: Vec::new(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn conv2d_k3_p1_f32(
        w: &F32Conv,
        im2col: &mut Vec<f32>,
        src: &[f32],
        cin: usize,
        fin: usize,
        tin: usize,
        stride_f: usize,
        relu: bool,
        dst: &mut Vec<f32>,
    ) -> usize {
        let fout = (fin + 2 - 3) / stride_f + 1;
        let tout = tin;
        let spatial = fout * tout;
        let k_dim = cin * 9;
        im2col.resize(k_dim * spatial, 0.0);
        let col = &mut im2col[..k_dim * spatial];

        for c in 0..cin {
            let ch_off = c * fin * tin;
            for kf in 0..3usize {
                for kt in 0..3usize {
                    let row_off = (c * 9 + kf * 3 + kt) * spatial;
                    for fo in 0..fout {
                        let fi = fo * stride_f + kf;
                        let dst_row = &mut col[row_off + fo * tout..row_off + (fo + 1) * tout];
                        if fi == 0 || fi > fin {
                            dst_row.fill(0.0);
                            continue;
                        }
                        let src_row = &src[ch_off + (fi - 1) * tin..ch_off + fi * tin];
                        if kt == 0 {
                            dst_row[0] = 0.0;
                            if tout > 1 {
                                dst_row[1..tout].copy_from_slice(&src_row[0..tout - 1]);
                            }
                        } else if kt == 1 {
                            dst_row.copy_from_slice(src_row);
                        } else {
                            if tout > 1 {
                                dst_row[0..tout - 1].copy_from_slice(&src_row[1..tout]);
                            }
                            dst_row[tout - 1] = 0.0;
                        }
                    }
                }
            }
        }

        dst.resize(w.cout * spatial, 0.0);
        sgemm(
            w.cout,
            spatial,
            k_dim,
            &w.weights[..w.cout * k_dim],
            col,
            &mut dst[..w.cout * spatial],
        );

        let bias = w.bias.as_deref();
        for oc in 0..w.cout {
            let b = bias.map_or(0.0, |bs| bs[oc]);
            let row = &mut dst[oc * spatial..(oc + 1) * spatial];
            if relu {
                for v in row.iter_mut() {
                    let y = *v + b;
                    *v = if y > 0.0 { y } else { 0.0 };
                }
            } else if b != 0.0 {
                for v in row.iter_mut() {
                    *v += b;
                }
            }
        }
        fout
    }

    #[allow(clippy::too_many_arguments)]
    fn conv2d_k1_stride_f2_f32(
        w: &F32Conv,
        im2col: &mut Vec<f32>,
        src: &[f32],
        cin: usize,
        fin: usize,
        tin: usize,
        dst: &mut Vec<f32>,
    ) -> usize {
        let fout = (fin - 1) / 2 + 1;
        let spatial = fout * tin;
        im2col.resize(cin * spatial, 0.0);
        let col = &mut im2col[..cin * spatial];
        for c in 0..cin {
            let src_ch = c * fin * tin;
            let dst_ch = c * spatial;
            for fo in 0..fout {
                let fi = fo * 2;
                col[dst_ch + fo * tin..dst_ch + (fo + 1) * tin]
                    .copy_from_slice(&src[src_ch + fi * tin..src_ch + (fi + 1) * tin]);
            }
        }
        dst.resize(w.cout * spatial, 0.0);
        sgemm(
            w.cout,
            spatial,
            cin,
            &w.weights[..w.cout * cin],
            col,
            &mut dst[..w.cout * spatial],
        );
        if let Some(bias) = w.bias.as_deref() {
            for oc in 0..w.cout {
                let b = bias[oc];
                for v in &mut dst[oc * spatial..(oc + 1) * spatial] {
                    *v += b;
                }
            }
        }
        fout
    }

    #[allow(clippy::too_many_arguments)]
    fn run_res_block_f32(
        blk: &ResBlockWeights,
        im2col: &mut Vec<f32>,
        src: &[f32],
        fin: usize,
        tin: usize,
        stride_f: usize,
        tmp: &mut Vec<f32>,
        dst: &mut Vec<f32>,
        sc_buf: &mut Vec<f32>,
    ) -> usize {
        let fout = Self::conv2d_k3_p1_f32(
            &blk.conv1, im2col, src, 32, fin, tin, stride_f, true, tmp,
        );
        Self::conv2d_k3_p1_f32(&blk.conv2, im2col, tmp, 32, fout, tin, 1, false, dst);
        let len = 32 * fout * tin;
        if let Some(sc) = &blk.shortcut {
            Self::conv2d_k1_stride_f2_f32(sc, im2col, src, 32, fin, tin, sc_buf);
            for (d, &s) in dst[..len].iter_mut().zip(&sc_buf[..len]) {
                let y = *d + s;
                *d = if y > 0.0 { y } else { 0.0 };
            }
        } else {
            for (d, &s) in dst[..len].iter_mut().zip(&src[..len]) {
                let y = *d + s;
                *d = if y > 0.0 { y } else { 0.0 };
            }
        }
        fout
    }

    #[inline]
    fn bn_relu_time_major(dense_t: &[f32], c: usize, t_half: usize, bn: &BnParams, dst_t: &mut Vec<f32>) {
        dst_t.resize(t_half * c, 0.0);
        for t in 0..t_half {
            let src_row = &dense_t[t * DENSE_CAP..t * DENSE_CAP + c];
            let dst_row = &mut dst_t[t * c..(t + 1) * c];
            for ch in 0..c {
                let y = src_row[ch] * bn.scale[ch] + bn.shift[ch];
                dst_row[ch] = if y > 0.0 { y } else { 0.0 };
            }
        }
    }

    /// Extracts an L2-normalized 192-dim speaker embedding from 16 kHz mono PCM (`[-1, 1]`).
    /// Returns `None` for clips shorter than 100 ms or near-digital silence.
    pub(crate) fn embed_16k(&mut self, pcm_16k: &[f32]) -> Option<[f32; CAMPPLUS_EMBED_DIM]> {
        self.embed_16k_cancellable(pcm_16k, None)
    }

    /// Like [`Self::embed_16k`], aborting early and returning `None` if `cancel`'s atomic
    /// generation diverges from the expected value.
    pub(crate) fn embed_16k_cancellable(
        &mut self,
        pcm_16k: &[f32],
        cancel: Option<(&AtomicU64, u64)>,
    ) -> Option<[f32; CAMPPLUS_EMBED_DIM]> {
        if pcm_16k.len() < MIN_AUDIO_SAMPLES || is_cancelled(cancel) {
            return None;
        }
        let energy: f32 = pcm_16k
            .iter()
            .copied()
            .filter(|x| x.is_finite())
            .map(|x| x * x)
            .sum();
        if energy / (pcm_16k.len() as f32) < 1e-8 {
            return None;
        }

        let w = Arc::clone(&self.weights);
        let use_avx2 = self.use_avx2;
        let t_frames = self.fbank.compute_cmn(pcm_16k, &mut self.feat_buf);
        if t_frames < 4 || is_cancelled(cancel) {
            return None;
        }

        // 1. FCM 2D residual front-end: [1, 80, T] -> [32, 10, T] == [320, T]
        let f0 = Self::conv2d_k3_p1_f32(
            &w.head_conv1,
            &mut self.im2col,
            &self.feat_buf,
            1,
            N_MELS,
            t_frames,
            1,
            true,
            &mut self.fcm_a,
        );
        let f1 = Self::run_res_block_f32(
            &w.head_l1_0,
            &mut self.im2col,
            &self.fcm_a,
            f0,
            t_frames,
            2,
            &mut self.fcm_b,
            &mut self.fcm_c,
            &mut self.bn_t,
        );
        let f2 = Self::run_res_block_f32(
            &w.head_l1_1,
            &mut self.im2col,
            &self.fcm_c,
            f1,
            t_frames,
            1,
            &mut self.fcm_b,
            &mut self.fcm_a,
            &mut self.bn_t,
        );
        let f3 = Self::run_res_block_f32(
            &w.head_l2_0,
            &mut self.im2col,
            &self.fcm_a,
            f2,
            t_frames,
            2,
            &mut self.fcm_b,
            &mut self.fcm_c,
            &mut self.bn_t,
        );
        let f4 = Self::run_res_block_f32(
            &w.head_l2_1,
            &mut self.im2col,
            &self.fcm_c,
            f3,
            t_frames,
            1,
            &mut self.fcm_b,
            &mut self.fcm_a,
            &mut self.bn_t,
        );
        let f5 = Self::conv2d_k3_p1_f32(
            &w.head_conv2,
            &mut self.im2col,
            &self.fcm_a,
            32,
            f4,
            t_frames,
            2,
            true,
            &mut self.fcm_b,
        );
        debug_assert_eq!(f5, 10);
        if is_cancelled(cancel) {
            return None;
        }

        // Transpose FCM output [320, t_frames] once into time-major [t_frames, 320].
        let tdnn_cin = 320usize;
        self.fcm_bt.resize(t_frames * tdnn_cin, 0.0);
        for c in 0..tdnn_cin {
            let src_row = &self.fcm_b[c * t_frames..(c + 1) * t_frames];
            for (t, &v) in src_row.iter().enumerate() {
                self.fcm_bt[t * tdnn_cin + c] = v;
            }
        }

        // 2. TDNN stem: Conv1d(320 -> 128, k=5, s=2, p=2) + bias + ReLU (k-first contiguous copies)
        let t_half = t_frames.div_ceil(2);
        let tdnn_k = tdnn_cin * 5;
        self.im2col.resize(t_half * tdnn_k, 0.0);
        for to in 0..t_half {
            let dst_base = to * tdnn_k;
            for kk in 0..5usize {
                let dst_slice =
                    &mut self.im2col[dst_base + kk * tdnn_cin..dst_base + (kk + 1) * tdnn_cin];
                let ti = to * 2 + kk;
                if ti >= 2 && ti - 2 < t_frames {
                    let src_off = (ti - 2) * tdnn_cin;
                    dst_slice.copy_from_slice(&self.fcm_bt[src_off..src_off + tdnn_cin]);
                } else {
                    dst_slice.fill(0.0);
                }
            }
        }
        self.dense_a.resize(t_half * DENSE_CAP, 0.0);
        gemm_i8_bt(
            &w.tdnn,
            &self.im2col[..t_half * tdnn_k],
            t_half,
            &mut self.dense_a,
            DENSE_CAP,
            true,
            use_avx2,
        );
        if is_cancelled(cancel) {
            return None;
        }

        // 3. Three CAMDenseTDNN blocks + Transit layers (fully time-major, zero transposes)
        let mut c_cur = 128usize;
        let inv_t_half = 1.0 / t_half as f32;
        let mut g_mean = [0.0f32; 128];
        let mut seg_sum = [0.0f32; 128];
        let mut ctx = [0.0f32; 128];
        let mut h64 = [0.0f32; 64];
        let mut mask = [0.0f32; 32];
        self.mid_t.resize(t_half * 128, 0.0);
        self.local_t.resize(t_half * 32, 0.0);

        for (b_idx, (block, dilation)) in w.blocks.iter().zip([1usize, 2, 2]).enumerate() {
            for (l_idx, layer) in block.layers.iter().enumerate() {
                if l_idx > 0 && l_idx.is_multiple_of(8) && is_cancelled(cancel) {
                    return None;
                }

                // Pre-act BN + ReLU directly into packed [t_half, c_cur]
                Self::bn_relu_time_major(&self.dense_a, c_cur, t_half, &layer.bn, &mut self.bn_t);

                // Bottleneck 1x1 Conv: c_cur -> 128 + bias + ReLU into time-major mid_t
                gemm_i8_bt(
                    &layer.linear1,
                    &self.bn_t[..t_half * c_cur],
                    t_half,
                    &mut self.mid_t,
                    128,
                    true,
                    use_avx2,
                );
                g_mean.fill(0.0);
                for t in 0..t_half {
                    let row = &self.mid_t[t * 128..(t + 1) * 128];
                    for c in 0..128 {
                        g_mean[c] += row[c];
                    }
                }
                for m in &mut g_mean {
                    *m *= inv_t_half;
                }

                // Local dilated Conv1d: 128 -> 32, k=3, d=dilation, p=dilation (k-first contiguous copies)
                let k_dim = 128 * 3;
                self.im2col.resize(t_half * k_dim, 0.0);
                for t in 0..t_half {
                    let col_base = t * k_dim;
                    if t >= dilation {
                        let off = (t - dilation) * 128;
                        self.im2col[col_base..col_base + 128]
                            .copy_from_slice(&self.mid_t[off..off + 128]);
                    } else {
                        self.im2col[col_base..col_base + 128].fill(0.0);
                    }
                    let mid_off = t * 128;
                    self.im2col[col_base + 128..col_base + 256]
                        .copy_from_slice(&self.mid_t[mid_off..mid_off + 128]);
                    if t + dilation < t_half {
                        let off = (t + dilation) * 128;
                        self.im2col[col_base + 256..col_base + 384]
                            .copy_from_slice(&self.mid_t[off..off + 128]);
                    } else {
                        self.im2col[col_base + 256..col_base + 384].fill(0.0);
                    }
                }
                gemm_i8_bt(
                    &layer.local,
                    &self.im2col[..t_half * k_dim],
                    t_half,
                    &mut self.local_t,
                    32,
                    false,
                    use_avx2,
                );

                // CAM segment context masking using EXACT actual segment length
                let c1_b = layer.cam1.bias.as_deref().unwrap();
                let c2_b = layer.cam2.bias.as_deref().unwrap();
                let mut t0 = 0usize;
                while t0 < t_half {
                    let t1 = (t0 + SEG_LEN).min(t_half);
                    let seg_inv = 1.0 / (t1 - t0) as f32;
                    seg_sum.fill(0.0);
                    for t in t0..t1 {
                        let row = &self.mid_t[t * 128..(t + 1) * 128];
                        for c in 0..128 {
                            seg_sum[c] += row[c];
                        }
                    }
                    for c in 0..128 {
                        ctx[c] = g_mean[c] + seg_sum[c] * seg_inv;
                    }
                    // cam1: [64, 128] * [128] + bias -> ReLU
                    for oc in 0..64 {
                        let sc = layer.cam1.scales[oc];
                        let base = oc * 128;
                        let acc = dot_i8_f32(&layer.cam1.weights_i8[base..base + 128], &ctx, use_avx2);
                        let y = acc * sc + c1_b[oc];
                        h64[oc] = if y > 0.0 { y } else { 0.0 };
                    }
                    // cam2: [32, 64] * [64] + bias -> Sigmoid
                    for oc in 0..32 {
                        let sc = layer.cam2.scales[oc];
                        let base = oc * 64;
                        let acc = dot_i8_f32(&layer.cam2.weights_i8[base..base + 64], &h64, use_avx2);
                        let logit = acc * sc + c2_b[oc];
                        mask[oc] = 1.0 / (1.0 + (-logit).exp());
                    }
                    for t in t0..t1 {
                        let src_row = &self.local_t[t * 32..(t + 1) * 32];
                        let dst_row = &mut self.dense_a[t * DENSE_CAP + c_cur..t * DENSE_CAP + c_cur + 32];
                        for oc in 0..32 {
                            dst_row[oc] = src_row[oc] * mask[oc];
                        }
                    }
                    t0 = t1;
                }
                c_cur += 32;
            }

            if is_cancelled(cancel) {
                return None;
            }

            // TransitLayer: pre-act BN -> ReLU -> 1x1 Conv (block 3 adds folded bias + out ReLU)
            Self::bn_relu_time_major(&self.dense_a, c_cur, t_half, &block.transit_bn, &mut self.bn_t);
            let c_out = block.transit_conv.cout;
            self.dense_b.resize(t_half * DENSE_CAP, 0.0);
            gemm_i8_bt(
                &block.transit_conv,
                &self.bn_t[..t_half * c_cur],
                t_half,
                &mut self.dense_b,
                DENSE_CAP,
                b_idx == 2,
                use_avx2,
            );
            std::mem::swap(&mut self.dense_a, &mut self.dense_b);
            c_cur = c_out;
        }
        debug_assert_eq!(c_cur, 512);
        if is_cancelled(cancel) {
            return None;
        }

        // 4. Statistics pooling: mean[512] || unbiased_std[512] -> [1024]
        let mut stats = [0.0f32; 1024];
        let var_denom = (t_half.saturating_sub(1)).max(1) as f32;
        for t in 0..t_half {
            let row = &self.dense_a[t * DENSE_CAP..t * DENSE_CAP + 512];
            for c in 0..512 {
                stats[c] += row[c];
            }
        }
        for s in &mut stats[..512] {
            *s *= inv_t_half;
        }
        for t in 0..t_half {
            let row = &self.dense_a[t * DENSE_CAP..t * DENSE_CAP + 512];
            for c in 0..512 {
                let d = row[c] - stats[c];
                stats[512 + c] += d * d;
            }
        }
        for c in 0..512 {
            stats[512 + c] = (stats[512 + c] / var_denom).max(0.0).sqrt();
        }

        // 5. Dense projection (with folded affine-free BatchNorm) + L2 normalize
        let db = w.dense.bias.as_deref().unwrap();
        let mut emb = [0.0f32; CAMPPLUS_EMBED_DIM];
        let mut norm_sq = 0.0f32;
        for oc in 0..CAMPPLUS_EMBED_DIM {
            let sc = w.dense.scales[oc];
            let base = oc * 1024;
            let acc = dot_i8_f32(&w.dense.weights_i8[base..base + 1024], &stats, use_avx2);
            let val = acc * sc + db[oc];
            if !val.is_finite() {
                return None;
            }
            emb[oc] = val;
            norm_sq += val * val;
        }
        let norm = norm_sq.sqrt();
        if norm < 1e-8 || !norm.is_finite() {
            return None;
        }
        let inv_norm = 1.0 / norm;
        for v in &mut emb {
            *v *= inv_norm;
        }
        Some(emb)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cosine(a: &[f32; CAMPPLUS_EMBED_DIM], b: &[f32; CAMPPLUS_EMBED_DIM]) -> f32 {
        a.iter().zip(b.iter()).map(|(x, y)| x * y).sum::<f32>().clamp(-1.0, 1.0)
    }

    fn read_wav_16k_mono(path: &str) -> Vec<f32> {
        let bytes = std::fs::read(path).expect("read wav");
        assert_eq!(&bytes[0..4], b"RIFF");
        assert_eq!(&bytes[8..12], b"WAVE");
        let mut pos = 12usize;
        let mut sr = 0u32;
        let mut ch = 0u16;
        let mut bps = 0u16;
        while pos + 8 <= bytes.len() {
            let id = &bytes[pos..pos + 4];
            let sz = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
            let body = &bytes[pos + 8..(pos + 8 + sz).min(bytes.len())];
            if id == b"fmt " {
                ch = u16::from_le_bytes([body[2], body[3]]);
                sr = u32::from_le_bytes(body[4..8].try_into().unwrap());
                bps = u16::from_le_bytes([body[14], body[15]]);
            } else if id == b"data" {
                assert_eq!(sr, 16_000, "expected 16k wav for {path}");
                assert_eq!(ch, 1, "expected mono wav for {path}");
                assert_eq!(bps, 16, "expected pcm16 wav for {path}");
                let (chunks, _) = body.as_chunks::<2>();
                return chunks
                    .iter()
                    .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0)
                    .collect();
            }
            pos += 8 + sz + (sz & 1);
        }
        panic!("no data chunk in {path}");
    }

    #[test]
    fn campplus_weights_parse_and_fbank_is_volume_invariant() {
        let mut runner = CamPlusRunner::new();
        assert_eq!(runner.weights.blocks[0].layers.len(), 12);
        assert_eq!(runner.weights.blocks[1].layers.len(), 24);
        assert_eq!(runner.weights.blocks[2].layers.len(), 16);
        assert!(runner.embed_16k(&[0.0; 8_000]).is_none());

        let mut sig = vec![0.0f32; 8_000];
        let mut sig_quiet = vec![0.0f32; 8_000];
        let mut seed = 0x9E37_79B9u32;
        for (i, (a, b)) in sig.iter_mut().zip(sig_quiet.iter_mut()).enumerate() {
            let t = i as f32 / SAMPLE_RATE_16K;
            let mut v = 0.0f32;
            for h in 1..20 {
                let f = 140.0 * h as f32;
                v += (TAU * f * t).sin() / (h as f32 * 0.8 + 0.5);
            }
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let wn = ((seed >> 8) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0;
            // Broadband floor keeps the 31.25 Hz lowest Mel band above f32::EPSILON
            // even after 0.97 pre-emphasis (~-30 dB) and -12 dB volume scaling.
            let sample = v * 0.10 + wn * 0.02;
            *a = sample;
            *b = sample * 0.25; // -12 dB
        }
        let mut f1 = Vec::new();
        let mut f2 = Vec::new();
        let t1 = runner.fbank.compute_cmn(&sig, &mut f1);
        let t2 = runner.fbank.compute_cmn(&sig_quiet, &mut f2);
        assert_eq!(t1, t2);
        assert!(t1 > 40);
        let max_diff = f1
            .iter()
            .zip(f2.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 0.01,
            "CMN Fbank should be volume-invariant, max_diff={max_diff}"
        );

        let e1 = runner.embed_16k(&sig).expect("embed loud");
        let e2 = runner.embed_16k(&sig_quiet).expect("embed quiet");
        assert!(e1.iter().all(|v| v.is_finite()));
        assert!(e2.iter().all(|v| v.is_finite()));
        let n1: f32 = e1.iter().map(|v| v * v).sum();
        let n2: f32 = e2.iter().map(|v| v * v).sum();
        assert!((n1 - 1.0).abs() < 1e-3 && (n2 - 1.0).abs() < 1e-3);
        let sim = cosine(&e1, &e2);
        assert!(
            sim > 0.995,
            "expected CAM++ embedding volume invariance > 0.995, got {sim}"
        );
    }

    #[test]
    fn campplus_embedding_is_gain_invariant_down_to_minus_36_db() {
        let mut runner = CamPlusRunner::new();
        let mut base = vec![0.0f32; 16_000];
        let mut phase = 0.0f32;
        const VOWELS: [(f32, f32, f32); 5] = [
            (730.0, 1090.0, 2440.0),
            (530.0, 1840.0, 2480.0),
            (270.0, 2290.0, 3010.0),
            (570.0, 840.0, 2410.0),
            (300.0, 870.0, 2240.0),
        ];
        for (i, out) in base.iter_mut().enumerate() {
            let t = i as f32 / SAMPLE_RATE_16K;
            let (f1, f2, f3) = VOWELS[(i / 3_200) % VOWELS.len()];
            let f0 = 135.0 + 18.0 * (TAU * 2.5 * t).sin();
            phase += f0 / SAMPLE_RATE_16K;
            if phase >= 1.0 {
                phase -= 1.0;
            }
            let mut v = 0.0f32;
            for h in 1..28 {
                let f = f0 * h as f32;
                if f >= 7_800.0 {
                    break;
                }
                let g1 = (-((f - f1) / 95.0).powi(2)).exp();
                let g2 = 0.65 * (-((f - f2) / 140.0).powi(2)).exp();
                let g3 = 0.30 * (-((f - f3) / 190.0).powi(2)).exp();
                let tilt = 1.0 / (1.0 + f / 1200.0);
                v += (g1 + g2 + g3) * tilt * (TAU * h as f32 * phase).sin();
            }
            *out = (v * 0.10).clamp(-0.95, 0.95);
        }

        let e_ref = runner.embed_16k(&base).expect("embed 0 dB");
        for g_db in [-24.0f32, -36.0f32] {
            let scale = 10.0f32.powf(g_db / 20.0);
            let scaled: Vec<f32> = base.iter().map(|&s| s * scale).collect();
            let e = runner.embed_16k(&scaled).expect("embed scaled");
            let sim = cosine(&e_ref, &e);
            assert!(
                sim > 0.999,
                "expected gain invariance > 0.999 at {g_db} dB, got {sim}"
            );
        }
    }

    fn extract_active_speech_16k(pcm: &[f32]) -> Vec<f32> {
        let mut out = Vec::with_capacity(pcm.len());
        let (chunks, _) = pcm.as_chunks::<160>();
        for frame in chunks {
            let rms = (frame.iter().map(|x| x * x).sum::<f32>() / 160.0).sqrt();
            if rms > 0.01 {
                out.extend_from_slice(frame);
            }
        }
        out
    }

    #[test]
    #[ignore = "requires downloaded Chinese speaker WAVs in /tmp/vp_research"]
    fn campplus_real_chinese_speaker_benchmark() {
        let mut runner = CamPlusRunner::new();
        let enroll_files = [
            ("fangjun", &["/tmp/vp_research/fangjun-sr-1.wav", "/tmp/vp_research/fangjun-sr-2.wav", "/tmp/vp_research/fangjun-sr-3.wav"][..]),
            ("leijun", &["/tmp/vp_research/leijun-sr-1.wav", "/tmp/vp_research/leijun-sr-2.wav"][..]),
            ("liudehua", &["/tmp/vp_research/liudehua-sr-1.wav", "/tmp/vp_research/liudehua-sr-2.wav"][..]),
        ];
        let test_files = [
            ("fangjun", "/tmp/vp_research/fangjun-test-sr-1.wav"),
            ("fangjun", "/tmp/vp_research/fangjun-test-sr-2.wav"),
            ("leijun", "/tmp/vp_research/leijun-test-sr-1.wav"),
            ("leijun", "/tmp/vp_research/leijun-test-sr-2.wav"),
            ("leijun", "/tmp/vp_research/leijun-test-sr-3.wav"),
            ("liudehua", "/tmp/vp_research/liudehua-test-sr-1.wav"),
            ("liudehua", "/tmp/vp_research/liudehua-test-sr-2.wav"),
        ];

        // Build per-speaker centroid from enrollment WAVs
        let mut centroids: Vec<(&str, [f32; CAMPPLUS_EMBED_DIM])> = Vec::new();
        for (spk, paths) in enroll_files {
            let mut sum = [0.0f32; CAMPPLUS_EMBED_DIM];
            for p in paths {
                let pcm = read_wav_16k_mono(p);
                let t0 = std::time::Instant::now();
                let emb = runner.embed_16k(&pcm).expect("enroll embed");
                println!("enroll {spk} {p}: {:.2}s -> {:.1} ms", pcm.len() as f32 / 16000.0, t0.elapsed().as_secs_f64() * 1000.0);
                for (d, &e) in sum.iter_mut().zip(emb.iter()) {
                    *d += e;
                }
            }
            let norm = sum.iter().map(|x| x * x).sum::<f32>().sqrt();
            for d in &mut sum {
                *d /= norm;
            }
            centroids.push((spk, sum));
        }

        // 1. Full clip similarity matrix
        println!("\n=== Full-clip cosine matrix ===");
        let mut min_same = 1.0f32;
        let mut max_diff = -1.0f32;
        for (true_spk, path) in test_files {
            let pcm = read_wav_16k_mono(path);
            let t0 = std::time::Instant::now();
            let emb = runner.embed_16k(&pcm).expect("test embed");
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            print!("{path:<40} ({:.2}s, {ms:5.1} ms):", pcm.len() as f32 / 16000.0);
            for (c_spk, c_emb) in &centroids {
                let sim = cosine(&emb, c_emb);
                print!("  {c_spk}={sim:.3}");
                if *c_spk == true_spk {
                    min_same = min_same.min(sim);
                } else {
                    max_diff = max_diff.max(sim);
                }
            }
            println!();
        }
        println!("Full-clip: min_same={min_same:.3}, max_diff={max_diff:.3}, margin={:.3}", min_same - max_diff);

        // 2. Active-speech-only short-crop analysis (matches live VoiceprintEngine)
        println!("\n=== Active-speech short-crop analysis (RMS > 0.01 frames) ===");
        for secs in [0.36f32, 0.45, 0.60, 0.80, 1.00, 1.50] {
            let win = (secs * 16_000.0) as usize;
            let mut s_min_same = 1.0f32;
            let mut s_max_diff = -1.0f32;
            let mut sum_ms = 0.0f64;
            let mut cnt = 0usize;
            for (true_spk, path) in test_files {
                let pcm = extract_active_speech_16k(&read_wav_16k_mono(path));
                if pcm.len() < win {
                    continue;
                }
                let start = (pcm.len() - win) / 2;
                let crop = &pcm[start..start + win];
                let t0 = std::time::Instant::now();
                let emb = runner.embed_16k(crop).expect("crop embed");
                sum_ms += t0.elapsed().as_secs_f64() * 1000.0;
                cnt += 1;
                for (c_spk, c_emb) in &centroids {
                    let sim = cosine(&emb, c_emb);
                    if *c_spk == true_spk {
                        s_min_same = s_min_same.min(sim);
                    } else {
                        s_max_diff = s_max_diff.max(sim);
                    }
                }
            }
            println!(
                "win={secs:.2}s ({cnt} clips, avg {:.1} ms): min_same={s_min_same:.3}, max_diff={s_max_diff:.3}, margin={:.3}",
                if cnt > 0 { sum_ms / cnt as f64 } else { 0.0 },
                s_min_same - s_max_diff
            );
        }

        // 3. Volume invariance (-12 dB and +6 dB)
        let pcm_ref = read_wav_16k_mono("/tmp/vp_research/fangjun-test-sr-1.wav");
        let pcm_q: Vec<f32> = pcm_ref.iter().map(|x| x * 0.2512).collect(); // -12 dB
        let pcm_l: Vec<f32> = pcm_ref.iter().map(|x| (x * 1.995).clamp(-1.0, 1.0)).collect(); // +6 dB
        let e_ref = runner.embed_16k(&pcm_ref).unwrap();
        let e_q = runner.embed_16k(&pcm_q).unwrap();
        let e_l = runner.embed_16k(&pcm_l).unwrap();
        println!(
            "\nVolume invariance: ref-vs-(-12dB)={:.4}, ref-vs-(+6dB)={:.4}",
            cosine(&e_ref, &e_q),
            cosine(&e_ref, &e_l)
        );
        assert!(
            min_same > 0.70 && max_diff < 0.52 && (min_same - max_diff) > 0.25,
            "poor full-clip separation: min_same={min_same}, max_diff={max_diff}"
        );
    }

    #[test]
    #[ignore = "microbenchmark for CAM++ inference latency"]
    fn campplus_latency_benchmark() {
        let mut runner = CamPlusRunner::new();
        let make_sig = |len: usize| -> Vec<f32> {
            let mut out = vec![0.0f32; len];
            let mut seed = 0x517c_c1b7u32;
            for (i, s) in out.iter_mut().enumerate() {
                let t = i as f32 / SAMPLE_RATE_16K;
                let mut v = 0.0f32;
                for h in 1..20 {
                    v += (TAU * 140.0 * h as f32 * t).sin() / (h as f32 * 0.8 + 0.5);
                }
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let wn = ((seed >> 8) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0;
                *s = v * 0.12 + wn * 0.015;
            }
            out
        };

        // Warmup once
        let warm = make_sig(6_400);
        let _ = runner.embed_16k(&warm);

        for secs in [0.24f32, 0.40, 0.60, 0.80, 1.00, 1.20, 1.80] {
            let len = (secs * 16_000.0).round() as usize;
            let sig = make_sig(len);
            let mut times = Vec::with_capacity(5);
            let mut emb = [0.0f32; CAMPPLUS_EMBED_DIM];
            for _ in 0..5 {
                let t0 = std::time::Instant::now();
                emb = runner.embed_16k(&sig).expect("embed");
                times.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
            times.sort_by(|a, b| a.total_cmp(b));
            let avg = times.iter().sum::<f64>() / times.len() as f64;
            println!(
                "len={secs:.2}s ({len:5} smp): min={:6.2} ms, med={:6.2} ms, avg={:6.2} ms | e0..4=[{:.5}, {:.5}, {:.5}, {:.5}]",
                times[0], times[2], avg, emb[0], emb[1], emb[2], emb[3]
            );
        }
    }

    #[test]
    fn campplus_avx2_matches_scalar_reference_across_odd_lengths() {
        let mut runner = CamPlusRunner::new();
        for len in [3_840usize, 6_400, 9_600, 16_000] {
            let mut sig = vec![0.0f32; len];
            let mut seed = 0x517c_c1b7u32 ^ len as u32;
            for (i, s) in sig.iter_mut().enumerate() {
                let t = i as f32 / SAMPLE_RATE_16K;
                let mut v = 0.0f32;
                for h in 1..20 {
                    v += (TAU * 140.0 * h as f32 * t).sin() / (h as f32 * 0.8 + 0.5);
                }
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let wn = ((seed >> 8) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0;
                *s = v * 0.12 + wn * 0.015;
            }
            let e_fast = runner.embed_16k(&sig).expect("fast embed");
            let prev = runner.use_avx2;
            runner.use_avx2 = false;
            let e_scalar = runner.embed_16k(&sig).expect("scalar embed");
            runner.use_avx2 = prev;

            let sim = cosine(&e_fast, &e_scalar);
            let max_diff = e_fast
                .iter()
                .zip(e_scalar.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                sim > 0.99995 && max_diff < 1e-3,
                "len={len}: AVX2 vs scalar drift sim={sim:.6}, max_diff={max_diff:.6}"
            );
        }
    }

    #[test]
    fn campplus_cancellable_aborts_immediately_when_generation_changes() {
        let mut runner = CamPlusRunner::new();
        let mut sig = vec![0.0f32; 6_400];
        for (i, s) in sig.iter_mut().enumerate() {
            *s = 0.15 * (TAU * 180.0 * i as f32 / SAMPLE_RATE_16K).sin();
        }
        let cancel_gen = AtomicU64::new(7);
        assert!(runner.embed_16k_cancellable(&sig, Some((&cancel_gen, 7))).is_some());
        cancel_gen.store(8, Ordering::Release);
        assert!(runner.embed_16k_cancellable(&sig, Some((&cancel_gen, 7))).is_none());
    }
}
