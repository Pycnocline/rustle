pub mod codec;
pub mod cues;
pub mod diagnostics;
pub mod eq;
pub mod gated_lufs;
pub mod jitter;
pub mod limiter;
pub mod mixer;
pub mod recorder;
pub mod resampler;
pub mod rx_track;
pub mod tx_pipeline;
pub mod vad;

/// Fixed internal DSP sample rate (48 kHz mono/stereo).
pub const INTERNAL_SAMPLE_RATE: u32 = 48_000;
/// 10 ms frame length in samples per channel at 48 kHz.
pub const FRAME_SAMPLES_10MS: usize = 480;
/// 20 ms frame length in samples per channel at 48 kHz (also 10 ms stereo interleaved length).
pub const FRAME_SAMPLES_20MS: usize = 960;
/// Earshot VAD sample rate (16 kHz).
pub const VAD_SAMPLE_RATE: u32 = 16_000;
/// Earshot VAD frame size (256 samples = 16 ms @ 16 kHz).
pub const VAD_FRAME_SAMPLES: usize = 256;

pub use codec::{
    CodecError, OpusDecoderConfig, OpusDecoderEnhanceMode, VoiceDecoder, VoiceEncoder,
    opus_backend_label, opus_packet_10ms_frames, opus_supports_neural_decoder,
};
pub use cues::{CueKind, CuePlayer};
pub use diagnostics::{AtomicAudioDiagnostics, AudioDiagnosticsSnapshot, linear_to_dbfs};
pub use eq::{RxEqPreset, StereoVoiceEq};
pub use gated_lufs::{AutoLevelConfig, GatedLufsNormalizer};
pub use jitter::{AdaptiveJitterBuffer, JitterPop};
pub use limiter::{LIMITER_CEILING_DBTP, LIMITER_CEILING_LINEAR, LookaheadSoftLimiter};
pub use mixer::{LOOPBACK_SESSION_ID, MixerConfig, SpatialMixer};
pub use recorder::WavRecorder;
pub use resampler::{Decimator3to1, StreamingResampler};
pub use rx_track::{RxNoiseSuppressionMode, RxTrackTelemetry, RxUserTrack, UserRxPrefs};
pub use tx_pipeline::{TransmitMode, TxConfig, TxEncodedPacket, TxNsLevel, TxPipeline};
pub use vad::{EarshotVad, VadDecision};
