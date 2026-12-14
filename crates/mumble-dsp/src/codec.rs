use thiserror::Error;

use crate::INTERNAL_SAMPLE_RATE;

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

// ---------------- Pure-Rust Backend (rusty-opus) ----------------
#[cfg(feature = "codec-rusty-opus")]
mod imp {
    use rusty_opus::{Application, Bandwidth, OpusDecoder, OpusEncoder, SignalType};

    use super::*;

    pub struct VoiceEncoder {
        inner: OpusEncoder,
    }

    impl VoiceEncoder {
        pub fn new(bitrate_bps: i32) -> Result<Self, CodecError> {
            let mut enc = OpusEncoder::new(INTERNAL_SAMPLE_RATE as i32, 1, Application::Voip)
                .map_err(|e| CodecError::Init(format!("{e:?}")))?;
            enc.bitrate_bps = bitrate_bps.clamp(12_000, 128_000);
            enc.complexity = 10;
            enc.use_inband_fec = true;
            enc.packet_loss_perc = 5;
            enc.use_dtx = false;
            enc.signal_type = Some(SignalType::Voice);
            enc.max_bandwidth = Bandwidth::Fullband;
            Ok(Self { inner: enc })
        }

        pub fn set_bitrate(&mut self, bitrate_bps: i32) {
            self.inner.bitrate_bps = bitrate_bps.clamp(12_000, 128_000);
        }

        pub fn set_packet_loss_perc(&mut self, loss_perc: i32) {
            self.inner.packet_loss_perc = loss_perc.clamp(0, 100);
        }

        pub fn encode(&mut self, pcm_mono: &[f32], out_packet: &mut [u8]) -> Result<usize, CodecError> {
            self.inner
                .encode(pcm_mono, pcm_mono.len(), out_packet)
                .map_err(|e| CodecError::Encode(format!("{e:?}")))
        }
    }

    pub struct VoiceDecoder {
        inner: OpusDecoder,
    }

    impl VoiceDecoder {
        pub fn new() -> Result<Self, CodecError> {
            let dec = OpusDecoder::new(INTERNAL_SAMPLE_RATE as i32, 1)
                .map_err(|e| CodecError::Init(format!("{e:?}")))?;
            Ok(Self { inner: dec })
        }

        pub fn decode(&mut self, packet: &[u8], frame_samples: usize, out: &mut [f32]) -> Result<usize, CodecError> {
            let n = self
                .inner
                .decode(packet, frame_samples, out)
                .map_err(|e| CodecError::Decode(format!("{e:?}")))?;
            sanitize_pcm(&mut out[..n]);
            Ok(n)
        }

        pub fn decode_fec(&mut self, next_packet: &[u8], frame_samples: usize, out: &mut [f32]) -> Result<usize, CodecError> {
            let n = self
                .inner
                .decode_fec(next_packet, frame_samples, out)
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
            if let Ok(fresh) = OpusDecoder::new(INTERNAL_SAMPLE_RATE as i32, 1) {
                self.inner = fresh;
            }
        }
    }
}

// ---------------- C libopus 1.5/1.6 Backend (Deep PLC / NoLACE / Optional DRED) ----------------
#[cfg(all(feature = "codec-libopus", not(feature = "codec-rusty-opus")))]
mod imp {
    use opus_codec::{
        Application, Bandwidth, Bitrate, Channels, Complexity, Decoder, Encoder, SampleRate, Signal,
    };

    use super::*;

    pub struct VoiceEncoder {
        inner: Encoder,
    }

    impl VoiceEncoder {
        pub fn new(bitrate_bps: i32) -> Result<Self, CodecError> {
            let mut enc = Encoder::new(SampleRate::Hz48000, Channels::Mono, Application::Voip)
                .map_err(|e| CodecError::Init(format!("{e:?}")))?;
            enc.set_bitrate(Bitrate::Bits(bitrate_bps.clamp(12_000, 128_000)))
                .map_err(|e| CodecError::Init(format!("{e:?}")))?;
            let _ = enc.set_complexity(Complexity::new(10).unwrap());
            let _ = enc.set_inband_fec(true);
            let _ = enc.set_packet_loss_perc(5);
            let _ = enc.set_dtx(false);
            let _ = enc.set_signal(Signal::Voice);
            let _ = enc.set_max_bandwidth(Bandwidth::Fullband);
            #[cfg(feature = "codec-libopus-dred")]
            let _ = enc.set_dred_duration(4); // 40 ms DRED redundancy when enabled
            Ok(Self { inner: enc })
        }

        pub fn set_bitrate(&mut self, bitrate_bps: i32) {
            let _ = self
                .inner
                .set_bitrate(Bitrate::Bits(bitrate_bps.clamp(12_000, 128_000)));
        }

        pub fn set_packet_loss_perc(&mut self, loss_perc: i32) {
            let _ = self.inner.set_packet_loss_perc(loss_perc.clamp(0, 100));
        }

        pub fn encode(&mut self, pcm_mono: &[f32], out_packet: &mut [u8]) -> Result<usize, CodecError> {
            self.inner
                .encode_float(pcm_mono, out_packet)
                .map_err(|e| CodecError::Encode(format!("{e:?}")))
        }
    }

    pub struct VoiceDecoder {
        inner: Decoder,
    }

    impl VoiceDecoder {
        pub fn new() -> Result<Self, CodecError> {
            let dec = Decoder::new(SampleRate::Hz48000, Channels::Mono)
                .map_err(|e| CodecError::Init(format!("{e:?}")))?;
            Ok(Self { inner: dec })
        }

        pub fn decode(&mut self, packet: &[u8], frame_samples: usize, out: &mut [f32]) -> Result<usize, CodecError> {
            let n = self
                .inner
                .decode_float(packet, &mut out[..frame_samples], false)
                .map_err(|e| CodecError::Decode(format!("{e:?}")))?;
            sanitize_pcm(&mut out[..n]);
            Ok(n)
        }

        pub fn decode_fec(&mut self, next_packet: &[u8], frame_samples: usize, out: &mut [f32]) -> Result<usize, CodecError> {
            let n = self
                .inner
                .decode_float(next_packet, &mut out[..frame_samples], true)
                .map_err(|e| CodecError::Decode(format!("{e:?}")))?;
            sanitize_pcm(&mut out[..n]);
            Ok(n)
        }

        pub fn decode_plc(&mut self, frame_samples: usize, out: &mut [f32]) -> Result<usize, CodecError> {
            let n = self
                .inner
                .decode_float(&[], &mut out[..frame_samples], false)
                .map_err(|e| CodecError::Decode(format!("{e:?}")))?;
            sanitize_pcm(&mut out[..n]);
            Ok(n)
        }

        pub fn reset(&mut self) {
            let _ = self.inner.reset();
        }
    }
}

pub use imp::{VoiceDecoder, VoiceEncoder};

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
}
