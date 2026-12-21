use std::num::NonZeroU32;
use std::sync::OnceLock;

use opus1::{
    Application, Bandwidth, Bitrate, Channels, DredParse, DredProcessing, InbandFec, OpusDecoder,
    OpusDred, OpusDredDecoder, OpusEncoder, SampleRate, Signal,
};
use thiserror::Error;

pub use opus1::{DredParse as OpusDredParse, OpusDred as OpusDredState};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OpusDecoderEnhanceMode {
    Off,
    #[default]
    DeepPlc,
    Lace,
    NoLace,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OpusDecoderConfig {
    pub enhance_mode: OpusDecoderEnhanceMode,
    pub osce_bwe: bool,
}

impl Default for OpusDecoderConfig {
    fn default() -> Self {
        Self {
            enhance_mode: OpusDecoderEnhanceMode::DeepPlc,
            osce_bwe: true,
        }
    }
}

impl OpusDecoderConfig {
    #[inline]
    pub const fn effective_complexity(self) -> u8 {
        match self.enhance_mode {
            OpusDecoderEnhanceMode::Off => {
                if self.osce_bwe {
                    4
                } else {
                    0
                }
            }
            OpusDecoderEnhanceMode::DeepPlc => 5,
            OpusDecoderEnhanceMode::Lace => 6,
            OpusDecoderEnhanceMode::NoLace => 7,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TxRedundancyMode {
    Off,
    #[default]
    AutoAdaptive,
    AlwaysOn,
}

#[derive(Debug, Error)]
pub enum CodecError {
    #[error("opus encoder init failed: {0}")]
    Init(String),
    #[error("opus encode failed: {0}")]
    Encode(String),
    #[error("opus decode failed: {0}")]
    Decode(String),
}

/// Parses RFC 6716 Opus TOC byte to determine total packet duration in 10 ms units (at 48 kHz).
pub fn opus_packet_10ms_frames(packet: &[u8]) -> u8 {
    if packet.is_empty() {
        return 2;
    }
    let toc = packet[0];
    let config = toc >> 3;
    let frame_samples_48k: usize = match config {
        // SILK NB/MB/WB (configs 0..11): 10, 20, 40, 60 ms
        0..=11 => match config & 0x03 {
            0 => 480,
            1 => 960,
            2 => 1920,
            _ => 2880,
        },
        // Hybrid SWB/FB (configs 12..15): 10, 20 ms
        12..=15 => match config & 0x01 {
            0 => 480,
            _ => 960,
        },
        // CELT NB/WB/SWB/FB (configs 16..31): 2.5, 5, 10, 20 ms
        _ => match config & 0x03 {
            0 => 120,
            1 => 240,
            2 => 480,
            _ => 960,
        },
    };
    let count: usize = match toc & 0x03 {
        0 => 1,
        1 | 2 => 2,
        _ => {
            if packet.len() >= 2 {
                (packet[1] & 0x3F) as usize
            } else {
                1
            }
        }
    };
    let total_samples = frame_samples_48k.saturating_mul(count.max(1));
    let units = total_samples.div_ceil(480).clamp(1, 12);
    units as u8
}

pub const fn opus_backend_label() -> &'static str {
    "Opus 1.6.1 (opus1, Deep PLC / OSCE / BWE / DRED)"
}

pub const fn opus_supports_neural_decoder() -> bool {
    true
}

static SHARED_DRED_DECODER: OnceLock<OpusDredDecoder> = OnceLock::new();

#[inline]
fn shared_dred_decoder() -> &'static OpusDredDecoder {
    SHARED_DRED_DECODER.get_or_init(OpusDredDecoder::new)
}

/// RFC 6716 minimum recommended Opus speech bitrate (6 kbps).
pub const OPUS_MIN_BITRATE_BPS: i32 = 6_000;
/// RFC 6716 maximum Opus mono bitrate (510 kbps).
pub const OPUS_MAX_BITRATE_BPS: i32 = 510_000;
/// Safe 20 ms mono Opus bitrate ceiling inside Mumble's `MAX_VOICE_PAYLOAD` (958 B/pkt = 383.2 kbps hard wire cap),
/// leaving headroom for VBR peaks and DRED redundancy.
pub const MUMBLE_20MS_MAX_BITRATE_BPS: i32 = 320_000;

pub struct VoiceEncoder {
    inner: OpusEncoder,
}

impl VoiceEncoder {
    pub fn new_with_fec(
        bitrate_bps: i32,
        inband_fec: bool,
        packet_loss_perc: u8,
        max_bandwidth: Bandwidth,
    ) -> Result<Self, CodecError> {
        let mut enc = OpusEncoder::new(SampleRate::Hz48000, Channels::Mono, Application::Voip)
            .map_err(|e| CodecError::Init(format!("{e:?}")))?;
        let clamped_bps = bitrate_bps.clamp(OPUS_MIN_BITRATE_BPS, OPUS_MAX_BITRATE_BPS) as u32;
        let nz = NonZeroU32::new(clamped_bps).unwrap_or(const { NonZeroU32::new(40_000).unwrap() });
        enc.set_bitrate(Bitrate::BitsPerSecond(nz));
        let _ = enc.set_complexity(7);
        enc.set_inband_fec(if inband_fec {
            InbandFec::On
        } else {
            InbandFec::Off
        });
        let _ = enc.set_packet_loss_perc(packet_loss_perc.min(100));
        let _ = enc.set_dred_duration(0);
        enc.set_dtx(false);
        enc.set_signal(Signal::Voice);
        enc.set_max_bandwidth(max_bandwidth);
        Ok(Self { inner: enc })
    }

    pub fn new(bitrate_bps: i32) -> Result<Self, CodecError> {
        Self::new_with_fec(bitrate_bps, true, 5, Bandwidth::Fullband)
    }

    pub fn set_bitrate(&mut self, bitrate_bps: i32) {
        let clamped_bps = bitrate_bps.clamp(OPUS_MIN_BITRATE_BPS, OPUS_MAX_BITRATE_BPS) as u32;
        if let Some(nz) = NonZeroU32::new(clamped_bps) {
            self.inner.set_bitrate(Bitrate::BitsPerSecond(nz));
        }
    }

    pub fn set_inband_fec(&mut self, enabled: bool) {
        self.inner.set_inband_fec(if enabled {
            InbandFec::On
        } else {
            InbandFec::Off
        });
    }

    pub fn set_packet_loss_perc(&mut self, loss_perc: i32) {
        let _ = self.inner.set_packet_loss_perc(loss_perc.clamp(0, 100) as u8);
    }

    /// Sets RFC 6716 DRED redundancy duration in 10 ms units (0 = disabled, max 100 = 1000 ms).
    pub fn set_dred_duration(&mut self, frames_10ms: u8) {
        let _ = self.inner.set_dred_duration(frames_10ms.min(100));
    }

    #[inline]
    pub fn dred_duration(&self) -> u8 {
        self.inner.dred_duration()
    }

    pub fn encode(&mut self, pcm_mono: &[f32], out_packet: &mut [u8]) -> Result<usize, CodecError> {
        self.inner
            .encode(pcm_mono, pcm_mono.len(), out_packet)
            .map_err(|e| CodecError::Encode(format!("{e:?}")))
    }
}

pub struct VoiceDecoder {
    inner: OpusDecoder,
    applied_complexity: u8,
    applied_osce_bwe: bool,
}

impl VoiceDecoder {
    pub fn new() -> Result<Self, CodecError> {
        Self::new_with_config(OpusDecoderConfig::default())
    }

    pub fn new_with_config(cfg: OpusDecoderConfig) -> Result<Self, CodecError> {
        let inner = OpusDecoder::new(SampleRate::Hz48000, Channels::Mono)
            .map_err(|e| CodecError::Init(format!("{e:?}")))?;
        let mut dec = Self {
            inner,
            applied_complexity: 0,
            applied_osce_bwe: false,
        };
        dec.apply_config(cfg);
        Ok(dec)
    }

    pub fn apply_config(&mut self, cfg: OpusDecoderConfig) {
        let target_c = cfg.effective_complexity();
        if target_c != self.applied_complexity && self.inner.set_complexity(target_c).is_ok() {
            self.applied_complexity = target_c;
        }
        if cfg.osce_bwe != self.applied_osce_bwe {
            self.inner.set_osce_bwe(cfg.osce_bwe);
            self.applied_osce_bwe = cfg.osce_bwe;
        }
    }

    #[inline]
    pub const fn applied_complexity(&self) -> u8 {
        self.applied_complexity
    }

    #[inline]
    pub const fn osce_bwe_enabled(&self) -> bool {
        self.applied_osce_bwe
    }

    pub fn packet_has_fec(packet: &[u8]) -> bool {
        opus1::packet::has_lbrr(packet).unwrap_or(false)
    }

    /// Parses and runs RDOVAE feature decoding for an incoming Opus packet with DRED extensions.
    pub fn parse_dred(
        dred: &mut OpusDred,
        packet: &[u8],
        max_dred_samples: i32,
    ) -> Result<DredParse, CodecError> {
        shared_dred_decoder()
            .parse(
                dred,
                packet,
                max_dred_samples.max(480),
                SampleRate::Hz48000,
                DredProcessing::Now,
            )
            .map_err(|e| CodecError::Decode(format!("{e:?}")))
    }

    pub fn decode(
        &mut self,
        packet: &[u8],
        frame_samples: usize,
        out: &mut [f32],
    ) -> Result<usize, CodecError> {
        let n = self
            .inner
            .decode(packet, frame_samples, out)
            .map_err(|e| CodecError::Decode(format!("{e:?}")))?;
        sanitize_pcm(&mut out[..n]);
        Ok(n)
    }

    pub fn decode_fec(
        &mut self,
        next_packet: &[u8],
        frame_samples: usize,
        out: &mut [f32],
    ) -> Result<usize, CodecError> {
        let n = self
            .inner
            .decode_fec(next_packet, frame_samples, out)
            .map_err(|e| CodecError::Decode(format!("{e:?}")))?;
        sanitize_pcm(&mut out[..n]);
        Ok(n)
    }

    pub fn decode_dred(
        &mut self,
        dred: &OpusDred,
        dred_offset_samples: i32,
        frame_samples: usize,
        out: &mut [f32],
    ) -> Result<usize, CodecError> {
        let n = self
            .inner
            .dred_decode(dred, dred_offset_samples, frame_samples, out)
            .map_err(|e| CodecError::Decode(format!("{e:?}")))?;
        sanitize_pcm(&mut out[..n]);
        Ok(n)
    }

    pub fn decode_plc(&mut self, frame_samples: usize, out: &mut [f32]) -> Result<usize, CodecError> {
        let n = self
            .inner
            .decode(&[], frame_samples, out)
            .map_err(|e| CodecError::Decode(format!("{e:?}")))?;
        sanitize_pcm(&mut out[..n]);
        Ok(n)
    }

    pub fn reset(&mut self) {
        self.inner.reset_state();
    }
}

#[inline]
fn sanitize_pcm(samples: &mut [f32]) {
    for s in samples.iter_mut() {
        if !s.is_finite() {
            *s = 0.0;
        } else {
            *s = s.clamp(-2.0, 2.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    fn make_speech_like_frames(count: usize) -> Vec<Vec<f32>> {
        let mut phase = 0usize;
        (0..count)
            .map(|_| {
                (0..960)
                    .map(|_| {
                        let t = phase as f32 / 48_000.0;
                        phase += 1;
                        let f0 = 150.0 + 18.0 * (TAU * 3.0 * t).sin();
                        let env = 0.72 + 0.28 * (TAU * 4.5 * t).sin();
                        let mut acc = 0.0f32;
                        for h in 1..=45 {
                            let weight = 0.12 / (h as f32).powf(0.8);
                            acc += weight * (TAU * f0 * h as f32 * t + h as f32 * 0.31).sin();
                        }
                        env * acc
                    })
                    .collect()
            })
            .collect()
    }

    fn encode_silk_wideband_packets(frames: &[Vec<f32>]) -> Vec<Vec<u8>> {
        let mut enc = VoiceEncoder::new_with_fec(16_000, false, 0, Bandwidth::Wideband).unwrap();
        let mut buf = [0u8; 512];
        frames
            .iter()
            .map(|pcm| {
                let n = enc.encode(pcm, &mut buf).unwrap();
                assert!(n > 0);
                let cfg = buf[0] >> 3;
                assert!(
                    (8..12).contains(&cfg),
                    "expected SILK wideband packet config 8..11 at 16 kbps VoIP, got {cfg}"
                );
                buf[..n].to_vec()
            })
            .collect()
    }

    fn highband_rms_above_9500hz(samples: &[f32]) -> f32 {
        // Cascaded 2nd-order Butterworth HPF @ 9.5 kHz / 48 kHz to reject <8 kHz SILK band cleanly
        let w0 = TAU * 9_500.0 / 48_000.0;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / std::f32::consts::SQRT_2;
        let a0 = 1.0 + alpha;
        let b0 = ((1.0 + cos_w0) * 0.5) / a0;
        let b1 = -(1.0 + cos_w0) / a0;
        let b2 = b0;
        let a1 = (-2.0 * cos_w0) / a0;
        let a2 = (1.0 - alpha) / a0;

        let mut stages = [(0.0f32, 0.0f32); 2];
        let mut sq_sum = 0.0f64;
        let mut count = 0usize;
        let warmup = 480.min(samples.len());
        for (idx, &x0) in samples.iter().enumerate() {
            let mut x = x0;
            for st in &mut stages {
                let y = b0 * x + st.0;
                st.0 = b1 * x - a1 * y + st.1;
                st.1 = b2 * x - a2 * y;
                x = y;
            }
            if idx >= warmup {
                sq_sum += f64::from(x) * f64::from(x);
                count += 1;
            }
        }
        (sq_sum / count.max(1) as f64).sqrt() as f32
    }

    #[test]
    fn opus_roundtrip_and_plc() {
        let mut enc = VoiceEncoder::new(40_000).unwrap();
        let mut dec = VoiceDecoder::new().unwrap();
        let pcm: Vec<f32> = (0..960)
            .map(|i| (TAU * 440.0 * i as f32 / 48_000.0).sin() * 0.4)
            .collect();
        let mut pkt = [0u8; 512];
        let n = enc.encode(&pcm, &mut pkt).unwrap();
        assert!(n > 0);
        assert_eq!(opus_packet_10ms_frames(&pkt[..n]), 2);

        let mut out = [0.0f32; 960];
        let decoded = dec.decode(&pkt[..n], 960, &mut out).unwrap();
        assert_eq!(decoded, 960);

        let plc = dec.decode_plc(960, &mut out).unwrap();
        assert_eq!(plc, 960);
        assert!(out.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn opus_bitrate_accepts_full_mumble_20ms_range() {
        let frames = make_speech_like_frames(6);
        let mut enc = VoiceEncoder::new(OPUS_MIN_BITRATE_BPS).unwrap();
        let mut buf = [0u8; 958];
        for &bps in &[OPUS_MIN_BITRATE_BPS, 40_000, 128_000, MUMBLE_20MS_MAX_BITRATE_BPS] {
            enc.set_bitrate(bps);
            for pcm in &frames {
                let n = enc.encode(pcm, &mut buf).unwrap();
                assert!(n > 0 && n <= buf.len(), "bps={bps} produced invalid packet len={n}");
            }
        }
    }

    #[test]
    fn opus_dred_recovers_multi_packet_burst_loss() {
        let frames = make_speech_like_frames(18);
        let mut enc = VoiceEncoder::new(40_000).unwrap();
        enc.set_packet_loss_perc(20);
        enc.set_dred_duration(12); // 120 ms DRED tail
        assert_eq!(enc.dred_duration(), 12);

        let mut buf = [0u8; 1275];
        let packets: Vec<Vec<u8>> = frames
            .iter()
            .map(|pcm| {
                let n = enc.encode(pcm, &mut buf).unwrap();
                buf[..n].to_vec()
            })
            .collect();

        let mut dec = VoiceDecoder::new().unwrap();
        let mut out = [0.0f32; 960];
        // Decode packets 0..10 normally to warm encoder/decoder states
        for pkt in &packets[..10] {
            dec.decode(pkt, 960, &mut out).unwrap();
        }
        // Drop packets 10, 11, 12 (60 ms burst loss) and parse DRED from packet 13!
        let mut dred = OpusDred::new();
        let parsed = VoiceDecoder::parse_dred(&mut dred, &packets[13], 6 * 480).unwrap();
        assert!(parsed.samples > 0, "expected DRED redundancy samples in packet 13");
        assert!(dred.is_processed());

        // Conceal lost packets 10, 11, 12 at offsets 2880, 1920, 960 samples before packet 13
        let mut rec_energy = 0.0f32;
        for offset in [2880, 1920, 960] {
            let n = dec.decode_dred(&dred, offset, 960, &mut out).unwrap();
            assert_eq!(n, 960);
            assert!(out.iter().all(|s| s.is_finite() && s.abs() <= 2.0));
            rec_energy += out.iter().map(|s| s * s).sum::<f32>();
        }
        assert!(rec_energy > 0.05, "expected audible DRED burst recovery, energy={rec_energy}");
        // Finally decode packet 13 normally
        assert_eq!(dec.decode(&packets[13], 960, &mut out).unwrap(), 960);
    }

    #[test]
    fn opus_deep_plc_active_and_differs_from_classic_plc() {
        let frames = make_speech_like_frames(14);
        let packets = encode_silk_wideband_packets(&frames);

        let mut dec_off = VoiceDecoder::new_with_config(OpusDecoderConfig {
            enhance_mode: OpusDecoderEnhanceMode::Off,
            osce_bwe: false,
        })
        .unwrap();
        let mut dec_deep = VoiceDecoder::new_with_config(OpusDecoderConfig {
            enhance_mode: OpusDecoderEnhanceMode::DeepPlc,
            osce_bwe: false,
        })
        .unwrap();

        let mut scratch = [0.0f32; 960];
        for pkt in &packets[..12] {
            assert_eq!(dec_off.decode(pkt, 960, &mut scratch).unwrap(), 960);
            assert_eq!(dec_deep.decode(pkt, 960, &mut scratch).unwrap(), 960);
        }

        let mut plc_off = [0.0f32; 960];
        let mut plc_deep = [0.0f32; 960];
        assert_eq!(dec_off.decode_plc(960, &mut plc_off).unwrap(), 960);
        assert_eq!(dec_deep.decode_plc(960, &mut plc_deep).unwrap(), 960);

        assert!(plc_deep.iter().all(|s| s.is_finite() && s.abs() <= 2.0));
        let deep_rms = (plc_deep.iter().map(|s| s * s).sum::<f32>() / 960.0).sqrt();
        let rms_diff = (plc_deep
            .iter()
            .zip(&plc_off)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            / 960.0)
            .sqrt();
        assert!(deep_rms > 1e-3, "expected audible Deep PLC output, got rms={deep_rms}");
        assert!(
            rms_diff > 1e-3,
            "expected Deep PLC output to differ meaningfully from classic PLC, got rms_diff={rms_diff}"
        );
    }

    #[test]
    fn opus_osce_lace_and_nolace_enhance_silk_speech() {
        let frames = make_speech_like_frames(15);
        let packets = encode_silk_wideband_packets(&frames);

        let decode_all = |mode: OpusDecoderEnhanceMode| -> Vec<f32> {
            let mut dec = VoiceDecoder::new_with_config(OpusDecoderConfig {
                enhance_mode: mode,
                osce_bwe: false,
            })
            .unwrap();
            let mut all = Vec::with_capacity(packets.len() * 960);
            let mut out = [0.0f32; 960];
            for pkt in &packets {
                let n = dec.decode(pkt, 960, &mut out).unwrap();
                assert_eq!(n, 960);
                assert!(out.iter().all(|s| s.is_finite() && s.abs() <= 2.0));
                all.extend_from_slice(&out);
            }
            all
        };

        let out_off = decode_all(OpusDecoderEnhanceMode::Off);
        let out_lace = decode_all(OpusDecoderEnhanceMode::Lace);
        let out_nolace = decode_all(OpusDecoderEnhanceMode::NoLace);

        let tail_start = 10 * 960;
        let tail_rms_diff = |a: &[f32], b: &[f32]| -> f32 {
            let slice_a = &a[tail_start..];
            let slice_b = &b[tail_start..];
            (slice_a
                .iter()
                .zip(slice_b)
                .map(|(x, y)| (x - y) * (x - y))
                .sum::<f32>()
                / slice_a.len() as f32)
                .sqrt()
        };

        let d_lace_off = tail_rms_diff(&out_lace, &out_off);
        let d_nolace_off = tail_rms_diff(&out_nolace, &out_off);
        let d_nolace_lace = tail_rms_diff(&out_nolace, &out_lace);

        assert!(d_lace_off > 1e-4, "expected LACE to modify SILK speech, diff={d_lace_off}");
        assert!(d_nolace_off > 1e-4, "expected NoLACE to modify SILK speech, diff={d_nolace_off}");
        assert!(d_nolace_lace > 1e-4, "expected NoLACE != LACE, diff={d_nolace_lace}");
    }

    #[test]
    fn opus_osce_bwe_synthesizes_highband_above_8khz_for_silk_wideband() {
        let frames = make_speech_like_frames(20);
        let packets = encode_silk_wideband_packets(&frames);

        let eval_hi_energy = |osce_bwe: bool| -> f32 {
            let mut dec = VoiceDecoder::new_with_config(OpusDecoderConfig {
                enhance_mode: OpusDecoderEnhanceMode::DeepPlc,
                osce_bwe,
            })
            .unwrap();
            let mut out = [0.0f32; 960];
            let mut tail = Vec::with_capacity(8 * 960);
            for (idx, pkt) in packets.iter().enumerate() {
                let n = dec.decode(pkt, 960, &mut out).unwrap();
                assert_eq!(n, 960);
                if idx >= 12 {
                    tail.extend_from_slice(&out);
                }
            }
            highband_rms_above_9500hz(&tail)
        };

        let hi_off = eval_hi_energy(false);
        let hi_on = eval_hi_energy(true);
        assert!(
            hi_on > hi_off * 2.0 && hi_on > 1e-4,
            "expected OSCE BWE to synthesize highband (>9.5 kHz) RMS energy: off={hi_off}, on={hi_on}"
        );
    }
}
