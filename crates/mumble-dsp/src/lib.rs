pub mod automixer;
mod campplus;
pub mod codec;
pub mod comfort_noise;
pub mod cues;
pub mod deesser;
pub mod denoise;
pub mod diagnostics;
pub mod eq;
pub mod gated_lufs;
pub mod jitter;
pub mod limiter;
pub mod mixer;
pub mod ort_dyn;
pub mod recorder;
pub mod resampler;
pub mod rx_track;
mod silero_v6;
pub mod spatial;
pub mod time_scale;
pub mod tse;
pub mod tx_pipeline;
pub mod vad;
pub mod voiceprint;

/// Fixed internal DSP sample rate (48 kHz mono/stereo).
pub const INTERNAL_SAMPLE_RATE: u32 = 48_000;
/// 10 ms frame length in samples per channel at 48 kHz.
pub const FRAME_SAMPLES_10MS: usize = 480;
/// 20 ms frame length in samples per channel at 48 kHz (also 10 ms stereo interleaved length).
pub const FRAME_SAMPLES_20MS: usize = 960;
/// Neural VAD sample rate (16 kHz).
pub const VAD_SAMPLE_RATE: u32 = 16_000;
/// Silero VAD v6.2 frame size (512 samples = 32 ms @ 16 kHz).
pub const VAD_FRAME_SAMPLES: usize = 512;

pub use automixer::{DuganAutomixer, SpectralUnmasker};
pub use codec::{
    CodecError, MUMBLE_20MS_MAX_BITRATE_BPS, OPUS_MAX_BITRATE_BPS, OPUS_MIN_BITRATE_BPS,
    OpusDecoderConfig, OpusDecoderEnhanceMode, OpusDredParse, OpusDredState, TxRedundancyMode,
    VoiceDecoder, VoiceEncoder, opus_backend_label, opus_packet_10ms_frames,
    opus_supports_neural_decoder,
};
pub use comfort_noise::{ComfortAmbience, ComfortAmbienceMode};
pub use cues::{
    CueKind, CuePlayer, builtin_cue_duration_ms, decode_wav_cue_48k, decode_wav_cue_48k_bytes,
    render_builtin_cue,
};
pub use deesser::{DeEsserMode, VocalDeEsser};
pub use denoise::{DeepFilterEngine, DeepFilterStrength};
pub use diagnostics::{AtomicAudioDiagnostics, AudioDiagnosticsSnapshot, linear_to_dbfs};
pub use eq::{RxEqPreset, StereoVoiceEq};
pub use gated_lufs::{AutoLevelConfig, GatedLufsNormalizer};
pub use jitter::{AdaptiveJitterBuffer, JitterPop};
pub use limiter::{LIMITER_CEILING_DBTP, LIMITER_CEILING_LINEAR, LookaheadSoftLimiter};
pub use mixer::{LOOPBACK_SESSION_ID, MixerConfig, SpatialMixer};
pub use recorder::WavRecorder;
pub use resampler::{Decimator3to1, StreamingResampler};
pub use rx_track::{RxNoiseSuppressionMode, RxTrackTelemetry, RxUserTrack, UserRxNsOverride, UserRxPrefs};
pub use spatial::{
    MAX_SPATIAL_ANGLE_DEG, SpatialConfig, SpatialSeatMode, SpatialSeatTable, SpatialStrength,
    SpeakerExternalizer, UserSpatialSeatOverride,
};
pub use time_scale::{TimeScaleAction, WsolaTimeScaler};
pub use tse::{
    AsyncTseProcessor, TSE_DEFAULT_CHUNK_FRAMES, TSE_ENROLL_SAMPLES, TSE_FRAME_10MS,
    TSE_SAMPLE_RATE, TseBackendStatus, TseDevicePreference, TseMetricsSnapshot, TsePipelineConfig,
    VoiceprintMode, VoxLockStream, prepare_enroll_clip_16k, resolve_voxlock_model_pair,
};
pub use tx_pipeline::{TransmitMode, TxConfig, TxEncodedPacket, TxNsLevel, TxPipeline};
pub use vad::{DEFAULT_PREROLL_MS, MAX_PREROLL_FRAMES, SileroVadGate, VadDecision, VadGateReason};
pub use voiceprint::{
    DEFAULT_VOICEPRINT_THRESHOLD, SpeakerVoiceprint, VOICEPRINT_EMBED_DIM,
    VOICEPRINT_ENROLL_TARGET_FRAMES, VOICEPRINT_FAST_ONSET_MIN_FRAMES, VOICEPRINT_MAX_THRESHOLD,
    VOICEPRINT_MIN_THRESHOLD, VOICEPRINT_ONSET_MIN_FRAMES, VOICEPRINT_PREROLL_FLOOR_FRAMES,
    VOICEPRINT_PROFILE_VERSION, VOICEPRINT_SHORT_FLUSH_MIN_FRAMES, VoiceprintEngine,
    VoiceprintVerifyResult, effective_ended_threshold, effective_onset_threshold,
};
