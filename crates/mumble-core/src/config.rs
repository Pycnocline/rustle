use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use mumble_dsp::{
    AutoLevelConfig, ComfortAmbienceMode, DEFAULT_PREROLL_MS, DEFAULT_VOICEPRINT_THRESHOLD,
    DeEsserMode, DeepFilterStrength, MixerConfig, OpusDecoderConfig, OpusDecoderEnhanceMode,
    RxEqPreset, SpatialConfig, SpatialSeatMode, SpatialStrength, SpeakerVoiceprint,
    TSE_DEFAULT_CHUNK_FRAMES, TSE_SAMPLE_RATE, TransmitMode, TseDevicePreference,
    TsePipelineConfig, TxConfig, TxRedundancyMode, UserRxNsOverride, UserSpatialSeatOverride,
    VOICEPRINT_EMBED_DIM, VOICEPRINT_MAX_THRESHOLD, VOICEPRINT_MIN_THRESHOLD,
    VOICEPRINT_PROFILE_VERSION, VoiceprintMode,
};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
pub enum ConfigOpusEnhanceMode {
    Off,
    #[default]
    DeepPlc,
    Lace,
    NoLace,
}

impl From<ConfigOpusEnhanceMode> for OpusDecoderEnhanceMode {
    fn from(m: ConfigOpusEnhanceMode) -> Self {
        match m {
            ConfigOpusEnhanceMode::Off => OpusDecoderEnhanceMode::Off,
            ConfigOpusEnhanceMode::DeepPlc => OpusDecoderEnhanceMode::DeepPlc,
            ConfigOpusEnhanceMode::Lace => OpusDecoderEnhanceMode::Lace,
            ConfigOpusEnhanceMode::NoLace => OpusDecoderEnhanceMode::NoLace,
        }
    }
}

impl From<OpusDecoderEnhanceMode> for ConfigOpusEnhanceMode {
    fn from(m: OpusDecoderEnhanceMode) -> Self {
        match m {
            OpusDecoderEnhanceMode::Off => ConfigOpusEnhanceMode::Off,
            OpusDecoderEnhanceMode::DeepPlc => ConfigOpusEnhanceMode::DeepPlc,
            OpusDecoderEnhanceMode::Lace => ConfigOpusEnhanceMode::Lace,
            OpusDecoderEnhanceMode::NoLace => ConfigOpusEnhanceMode::NoLace,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "lowercase")]
pub enum UiTheme {
    #[default]
    Light,
    Dark,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "lowercase")]
pub enum UiLanguage {
    #[default]
    Zh,
    En,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
pub enum ConfigRxEqPreset {
    #[default]
    Flat,
    VoiceClarity,
    WarmSoft,
}

impl From<ConfigRxEqPreset> for RxEqPreset {
    fn from(p: ConfigRxEqPreset) -> Self {
        match p {
            ConfigRxEqPreset::Flat => RxEqPreset::Flat,
            ConfigRxEqPreset::VoiceClarity => RxEqPreset::VoiceClarity,
            ConfigRxEqPreset::WarmSoft => RxEqPreset::WarmSoft,
        }
    }
}

impl From<RxEqPreset> for ConfigRxEqPreset {
    fn from(p: RxEqPreset) -> Self {
        match p {
            RxEqPreset::Flat => ConfigRxEqPreset::Flat,
            RxEqPreset::VoiceClarity => ConfigRxEqPreset::VoiceClarity,
            RxEqPreset::WarmSoft => ConfigRxEqPreset::WarmSoft,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SavedServer {
    pub name: String,
    pub host: String,
    pub port: u16,
    pub username: String,
    #[serde(default)]
    pub password: Option<String>,
    #[serde(default)]
    pub tokens: Vec<String>,
    #[serde(default)]
    pub channel: String,
    #[serde(default)]
    pub auto_connect: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PinnedCert {
    pub sha256_hex: String,
    pub sha1_hex: String,
    #[serde(default)]
    pub issuer: Option<String>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[derive(Default)]
pub enum PttKeyBind {
    #[default]
    RightCtrl,
    LeftAlt,
    RightAlt,
    CapsLock,
    KeyV,
    KeyB,
    F1,
    F2,
    F3,
    F4,
    MouseX1,
    MouseX2,
    CustomVk(u16),
}


impl PttKeyBind {
    pub fn label(self) -> String {
        match self {
            Self::RightCtrl => "Right Ctrl".to_owned(),
            Self::LeftAlt => "Left Alt".to_owned(),
            Self::RightAlt => "Right Alt".to_owned(),
            Self::CapsLock => "Caps Lock".to_owned(),
            Self::KeyV => "V".to_owned(),
            Self::KeyB => "B".to_owned(),
            Self::F1 => "F1".to_owned(),
            Self::F2 => "F2".to_owned(),
            Self::F3 => "F3".to_owned(),
            Self::F4 => "F4".to_owned(),
            Self::MouseX1 => "Mouse 4 (X1)".to_owned(),
            Self::MouseX2 => "Mouse 5 (X2)".to_owned(),
            Self::CustomVk(vk) => match vk {
                0x04 => "Mouse 3".to_owned(),
                0x08 => "Backspace".to_owned(),
                0x09 => "Tab".to_owned(),
                0x0D => "Enter".to_owned(),
                0x10 => "Shift".to_owned(),
                0x11 => "Ctrl".to_owned(),
                0x12 => "Alt".to_owned(),
                0x13 => "Pause".to_owned(),
                0x14 => "Caps Lock".to_owned(),
                0x20 => "Space".to_owned(),
                0x21 => "Page Up".to_owned(),
                0x22 => "Page Down".to_owned(),
                0x23 => "End".to_owned(),
                0x24 => "Home".to_owned(),
                0x25 => "Left".to_owned(),
                0x26 => "Up".to_owned(),
                0x27 => "Right".to_owned(),
                0x28 => "Down".to_owned(),
                0x2D => "Insert".to_owned(),
                0x2E => "Delete".to_owned(),
                0x30..=0x39 => ((vk as u8) as char).to_string(),
                0x41..=0x5A => ((vk as u8) as char).to_string(),
                0x60..=0x69 => format!("Numpad {}", vk - 0x60),
                0x6A => "Numpad *".to_owned(),
                0x6B => "Numpad +".to_owned(),
                0x6D => "Numpad -".to_owned(),
                0x6E => "Numpad .".to_owned(),
                0x6F => "Numpad /".to_owned(),
                0x70..=0x87 => format!("F{}", vk - 0x6F),
                0x90 => "Num Lock".to_owned(),
                0x91 => "Scroll Lock".to_owned(),
                0xA0 => "Left Shift".to_owned(),
                0xA1 => "Right Shift".to_owned(),
                0xA2 => "Left Ctrl".to_owned(),
                0xA3 => "Right Ctrl".to_owned(),
                0xA4 => "Left Alt".to_owned(),
                0xA5 => "Right Alt".to_owned(),
                0xBA => ";".to_owned(),
                0xBB => "=".to_owned(),
                0xBC => ",".to_owned(),
                0xBD => "-".to_owned(),
                0xBE => ".".to_owned(),
                0xBF => "/".to_owned(),
                0xC0 => "`".to_owned(),
                0xDB => "[".to_owned(),
                0xDC => "\\".to_owned(),
                0xDD => "]".to_owned(),
                0xDE => "'".to_owned(),
                _ => format!("VK 0x{vk:02X}"),
            },
        }
    }

    pub const PRESETS: [PttKeyBind; 12] = [
        Self::RightCtrl,
        Self::LeftAlt,
        Self::RightAlt,
        Self::CapsLock,
        Self::KeyV,
        Self::KeyB,
        Self::F1,
        Self::F2,
        Self::F3,
        Self::F4,
        Self::MouseX1,
        Self::MouseX2,
    ];
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
pub enum ConfigTransmitMode {
    #[default]
    Vad,
    PushToTalk,
    Continuous,
}

impl From<ConfigTransmitMode> for TransmitMode {
    fn from(m: ConfigTransmitMode) -> Self {
        match m {
            ConfigTransmitMode::Vad => TransmitMode::Vad,
            ConfigTransmitMode::PushToTalk => TransmitMode::PushToTalk,
            ConfigTransmitMode::Continuous => TransmitMode::Continuous,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
pub enum ConfigUserNsOverride {
    #[default]
    #[serde(alias = "LightWebRtc")]
    FollowGlobal,
    Off,
    #[serde(alias = "HeavyDeepFilter")]
    ForceDeepFilter,
}

pub type ConfigNsMode = ConfigUserNsOverride;

impl From<ConfigUserNsOverride> for UserRxNsOverride {
    fn from(m: ConfigUserNsOverride) -> Self {
        match m {
            ConfigUserNsOverride::FollowGlobal => UserRxNsOverride::FollowGlobal,
            ConfigUserNsOverride::Off => UserRxNsOverride::Off,
            ConfigUserNsOverride::ForceDeepFilter => UserRxNsOverride::ForceDeepFilter,
        }
    }
}

impl From<UserRxNsOverride> for ConfigUserNsOverride {
    fn from(m: UserRxNsOverride) -> Self {
        match m {
            UserRxNsOverride::FollowGlobal => ConfigUserNsOverride::FollowGlobal,
            UserRxNsOverride::Off => ConfigUserNsOverride::Off,
            UserRxNsOverride::ForceDeepFilter => ConfigUserNsOverride::ForceDeepFilter,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
pub enum ConfigDeepFilterStrength {
    Off,
    Light12dB,
    #[default]
    #[serde(alias = "Moderate18dB")]
    Balanced18dB,
    #[serde(alias = "Aggressive21dB")]
    Strong30dB,
    Max,
}

pub type ConfigTxNsLevel = ConfigDeepFilterStrength;

impl From<ConfigDeepFilterStrength> for DeepFilterStrength {
    fn from(level: ConfigDeepFilterStrength) -> Self {
        match level {
            ConfigDeepFilterStrength::Off => DeepFilterStrength::Off,
            ConfigDeepFilterStrength::Light12dB => DeepFilterStrength::Light12dB,
            ConfigDeepFilterStrength::Balanced18dB => DeepFilterStrength::Balanced18dB,
            ConfigDeepFilterStrength::Strong30dB => DeepFilterStrength::Strong30dB,
            ConfigDeepFilterStrength::Max => DeepFilterStrength::Max,
        }
    }
}

impl From<DeepFilterStrength> for ConfigDeepFilterStrength {
    fn from(level: DeepFilterStrength) -> Self {
        match level {
            DeepFilterStrength::Off => ConfigDeepFilterStrength::Off,
            DeepFilterStrength::Light12dB => ConfigDeepFilterStrength::Light12dB,
            DeepFilterStrength::Balanced18dB => ConfigDeepFilterStrength::Balanced18dB,
            DeepFilterStrength::Strong30dB => ConfigDeepFilterStrength::Strong30dB,
            DeepFilterStrength::Max => ConfigDeepFilterStrength::Max,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
pub enum ConfigTxRedundancyMode {
    Off,
    #[default]
    AutoAdaptive,
    AlwaysOn,
}

impl From<ConfigTxRedundancyMode> for TxRedundancyMode {
    fn from(m: ConfigTxRedundancyMode) -> Self {
        match m {
            ConfigTxRedundancyMode::Off => TxRedundancyMode::Off,
            ConfigTxRedundancyMode::AutoAdaptive => TxRedundancyMode::AutoAdaptive,
            ConfigTxRedundancyMode::AlwaysOn => TxRedundancyMode::AlwaysOn,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
pub enum ConfigDeEsserMode {
    Off,
    #[default]
    Gentle,
    Strong,
}

impl From<ConfigDeEsserMode> for DeEsserMode {
    fn from(m: ConfigDeEsserMode) -> Self {
        match m {
            ConfigDeEsserMode::Off => DeEsserMode::Off,
            ConfigDeEsserMode::Gentle => DeEsserMode::Gentle,
            ConfigDeEsserMode::Strong => DeEsserMode::Strong,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
pub enum ConfigComfortAmbience {
    Off,
    #[default]
    Subtle,
    RoomCozy,
}

impl From<ConfigComfortAmbience> for ComfortAmbienceMode {
    fn from(m: ConfigComfortAmbience) -> Self {
        match m {
            ConfigComfortAmbience::Off => ComfortAmbienceMode::Off,
            ConfigComfortAmbience::Subtle => ComfortAmbienceMode::Subtle,
            ConfigComfortAmbience::RoomCozy => ComfortAmbienceMode::RoomCozy,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
pub enum ConfigSpatialSeatMode {
    #[default]
    SmartRoundTable,
    ChannelFixed,
    CenterOnly,
}

impl From<ConfigSpatialSeatMode> for SpatialSeatMode {
    fn from(m: ConfigSpatialSeatMode) -> Self {
        match m {
            ConfigSpatialSeatMode::SmartRoundTable => SpatialSeatMode::SmartRoundTable,
            ConfigSpatialSeatMode::ChannelFixed => SpatialSeatMode::ChannelFixed,
            ConfigSpatialSeatMode::CenterOnly => SpatialSeatMode::CenterOnly,
        }
    }
}

impl From<SpatialSeatMode> for ConfigSpatialSeatMode {
    fn from(m: SpatialSeatMode) -> Self {
        match m {
            SpatialSeatMode::SmartRoundTable => ConfigSpatialSeatMode::SmartRoundTable,
            SpatialSeatMode::ChannelFixed => ConfigSpatialSeatMode::ChannelFixed,
            SpatialSeatMode::CenterOnly => ConfigSpatialSeatMode::CenterOnly,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
pub enum ConfigSpatialStrength {
    Subtle,
    #[default]
    Balanced,
    Deep,
}

impl From<ConfigSpatialStrength> for SpatialStrength {
    fn from(m: ConfigSpatialStrength) -> Self {
        match m {
            ConfigSpatialStrength::Subtle => SpatialStrength::Subtle,
            ConfigSpatialStrength::Balanced => SpatialStrength::Balanced,
            ConfigSpatialStrength::Deep => SpatialStrength::Deep,
        }
    }
}

impl From<SpatialStrength> for ConfigSpatialStrength {
    fn from(m: SpatialStrength) -> Self {
        match m {
            SpatialStrength::Subtle => ConfigSpatialStrength::Subtle,
            SpatialStrength::Balanced => ConfigSpatialStrength::Balanced,
            SpatialStrength::Deep => ConfigSpatialStrength::Deep,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
pub enum ConfigUserSpatialSeat {
    #[default]
    Auto,
    Center,
    FrontLeft,
    FrontRight,
    OuterLeft,
    OuterRight,
}

impl From<ConfigUserSpatialSeat> for UserSpatialSeatOverride {
    fn from(m: ConfigUserSpatialSeat) -> Self {
        match m {
            ConfigUserSpatialSeat::Auto => UserSpatialSeatOverride::Auto,
            ConfigUserSpatialSeat::Center => UserSpatialSeatOverride::Center,
            ConfigUserSpatialSeat::FrontLeft => UserSpatialSeatOverride::FrontLeft,
            ConfigUserSpatialSeat::FrontRight => UserSpatialSeatOverride::FrontRight,
            ConfigUserSpatialSeat::OuterLeft => UserSpatialSeatOverride::OuterLeft,
            ConfigUserSpatialSeat::OuterRight => UserSpatialSeatOverride::OuterRight,
        }
    }
}

impl From<UserSpatialSeatOverride> for ConfigUserSpatialSeat {
    fn from(m: UserSpatialSeatOverride) -> Self {
        match m {
            UserSpatialSeatOverride::Auto => ConfigUserSpatialSeat::Auto,
            UserSpatialSeatOverride::Center => ConfigUserSpatialSeat::Center,
            UserSpatialSeatOverride::FrontLeft => ConfigUserSpatialSeat::FrontLeft,
            UserSpatialSeatOverride::FrontRight => ConfigUserSpatialSeat::FrontRight,
            UserSpatialSeatOverride::OuterLeft => ConfigUserSpatialSeat::OuterLeft,
            UserSpatialSeatOverride::OuterRight => ConfigUserSpatialSeat::OuterRight,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ConfigSpeakerVoiceprint {
    #[serde(default)]
    pub version: u8,
    #[serde(default)]
    pub embedding: Vec<f32>,
    #[serde(default)]
    pub enroll_self_sim: f32,
    #[serde(default)]
    pub sample_frames: u32,
}

impl ConfigSpeakerVoiceprint {
    pub fn to_dsp_profile(&self) -> Option<SpeakerVoiceprint> {
        if self.version != VOICEPRINT_PROFILE_VERSION
            || self.embedding.len() != VOICEPRINT_EMBED_DIM
        {
            return None;
        }
        let mut embedding = [0.0f32; VOICEPRINT_EMBED_DIM];
        embedding.copy_from_slice(&self.embedding);
        let profile = SpeakerVoiceprint {
            version: self.version,
            embedding,
            enroll_self_sim: self.enroll_self_sim,
            sample_frames: self.sample_frames,
        };
        profile.is_valid().then_some(profile)
    }

    #[inline]
    pub fn is_valid(&self) -> bool {
        self.to_dsp_profile().is_some()
    }

    #[inline]
    pub fn is_legacy(&self) -> bool {
        self.version > 0 && self.version < VOICEPRINT_PROFILE_VERSION
    }
}

impl From<SpeakerVoiceprint> for ConfigSpeakerVoiceprint {
    fn from(v: SpeakerVoiceprint) -> Self {
        Self {
            version: v.version,
            embedding: v.embedding.to_vec(),
            enroll_self_sim: v.enroll_self_sim,
            sample_frames: v.sample_frames,
        }
    }
}

/// Calibration schema version for `AudioSettings::voiceprint_threshold`.
/// Bumping this resets uncalibrated thresholds from legacy MFCC / pre-duration-aware CAM++ builds.
pub const VOICEPRINT_CALIB_VERSION: u8 = 2;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
pub enum ConfigVoiceprintMode {
    #[default]
    Off,
    Gate,
    CausalTse,
}

impl From<ConfigVoiceprintMode> for VoiceprintMode {
    fn from(m: ConfigVoiceprintMode) -> Self {
        match m {
            ConfigVoiceprintMode::Off => VoiceprintMode::Off,
            ConfigVoiceprintMode::Gate => VoiceprintMode::Gate,
            ConfigVoiceprintMode::CausalTse => VoiceprintMode::CausalTse,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
pub enum ConfigTseDevice {
    #[default]
    Auto,
    CpuInt8,
    DirectMlFp16,
}

impl From<ConfigTseDevice> for TseDevicePreference {
    fn from(d: ConfigTseDevice) -> Self {
        match d {
            ConfigTseDevice::Auto => TseDevicePreference::Auto,
            ConfigTseDevice::CpuInt8 => TseDevicePreference::CpuInt8,
            ConfigTseDevice::DirectMlFp16 => TseDevicePreference::DirectMlFp16,
        }
    }
}

fn default_tse_chunk_frames() -> u8 {
    TSE_DEFAULT_CHUNK_FRAMES
}

#[inline]
pub fn sanitize_tse_chunk_frames(v: u8) -> u8 {
    match v {
        3 => 3,
        8 => 8,
        _ => 5,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AudioSettings {
    /// None = Default device with Windows Automatic Stream Routing.
    #[serde(default)]
    pub input_device_id: Option<String>,
    /// None = Default device with Windows Automatic Stream Routing.
    #[serde(default)]
    pub output_device_id: Option<String>,
    #[serde(default)]
    pub loopback_aec_enabled: bool,
    #[serde(default = "default_true")]
    pub enable_hpf: bool,
    #[serde(default)]
    pub enable_aec3: bool,
    #[serde(default = "default_true")]
    pub enable_ns: bool,
    #[serde(default, alias = "tx_denoise_strength")]
    pub tx_ns_level: ConfigDeepFilterStrength,
    #[serde(default = "default_rx_denoise_off")]
    pub rx_denoise_strength: ConfigDeepFilterStrength,
    #[serde(default = "default_true")]
    pub enable_agc2: bool,
    #[serde(default = "default_aec_delay")]
    pub aec_initial_delay_ms: i32,
    #[serde(default)]
    pub transmit_mode: ConfigTransmitMode,
    #[serde(default)]
    pub ptt_key: PttKeyBind,
    #[serde(default = "default_vad_thresh")]
    pub vad_threshold: f32,
    #[serde(default = "default_vad_min_db")]
    pub vad_min_db: f32,
    #[serde(default = "default_hangover_ms")]
    pub vad_hangover_ms: u32,
    #[serde(default = "default_preroll_ms")]
    pub vad_preroll_ms: u32,
    #[serde(default)]
    pub voiceprint_enabled: bool,
    #[serde(default)]
    pub voiceprint_mode: Option<ConfigVoiceprintMode>,
    #[serde(default = "default_voiceprint_threshold")]
    pub voiceprint_threshold: f32,
    #[serde(default)]
    pub voiceprint_calib_version: u8,
    #[serde(default)]
    pub speaker_profile: Option<ConfigSpeakerVoiceprint>,
    #[serde(default)]
    pub tse_device: ConfigTseDevice,
    #[serde(default)]
    pub tse_campp_guard: bool,
    #[serde(default = "default_tse_chunk_frames")]
    pub tse_chunk_frames: u8,
    #[serde(default)]
    pub tse_custom_mirror_url: String,
    #[serde(default = "default_bitrate")]
    pub opus_bitrate_bps: i32,
    #[serde(default)]
    pub tx_redundancy_mode: ConfigTxRedundancyMode,
    #[serde(default = "default_true")]
    pub neteq_time_scale_enabled: bool,
    #[serde(default)]
    pub deesser_mode: ConfigDeEsserMode,
    #[serde(default = "default_true")]
    pub rx_auto_level_enabled: bool,
    #[serde(default = "default_target_lufs")]
    pub target_lufs: f32,
    #[serde(default = "default_auto_level_floor")]
    pub auto_level_floor_lufs: f32,
    #[serde(default = "default_auto_level_ceiling")]
    pub auto_level_ceiling_lufs: f32,
    #[serde(default = "default_auto_level_max_boost")]
    pub auto_level_max_boost_db: f32,
    #[serde(default = "default_auto_level_speed")]
    pub auto_level_speed: u8,
    #[serde(default)]
    pub auto_level_calib_version: u32,
    #[serde(default)]
    pub tx_ducking_db: f32,
    #[serde(default)]
    pub mic_gain_db: f32,
    #[serde(default = "default_limiter_dbtp")]
    pub limiter_ceiling_dbtp: f32,
    #[serde(default)]
    pub rx_eq_preset: ConfigRxEqPreset,
    #[serde(default)]
    pub opus_enhance_mode: ConfigOpusEnhanceMode,
    #[serde(default = "default_true")]
    pub opus_osce_bwe: bool,
    #[serde(default = "default_true", alias = "spatial_externalize_enabled")]
    pub spatial_pan_enabled: bool,
    #[serde(default)]
    pub spatial_seat_mode: ConfigSpatialSeatMode,
    #[serde(default = "default_spatial_width_deg")]
    pub spatial_width_deg: f32,
    #[serde(default)]
    pub spatial_strength: ConfigSpatialStrength,
    #[serde(default = "default_spatial_cooldown_secs")]
    pub spatial_cooldown_secs: u32,
    #[serde(default = "default_true")]
    pub dugan_automixer_enabled: bool,
    #[serde(default = "default_true")]
    pub spectral_unmasking_enabled: bool,
    #[serde(default)]
    pub comfort_ambience: ConfigComfortAmbience,
    #[serde(default = "default_ducking_db")]
    pub smart_ducking_db: f32,
    #[serde(default = "default_one")]
    pub master_volume: f32,
    #[serde(default = "default_true")]
    pub audio_cues_enabled: bool,
    #[serde(default = "default_true")]
    pub cue_ptt_beep: bool,
    #[serde(default = "default_true")]
    pub cue_mute_deaf: bool,
    #[serde(default = "default_true")]
    pub cue_connect_disconnect: bool,
    #[serde(default = "default_true")]
    pub cue_user_join_leave: bool,
    #[serde(default = "default_true")]
    pub cue_text_message: bool,
    #[serde(default = "default_true")]
    pub cue_recording: bool,
    #[serde(default = "default_one")]
    pub cue_volume: f32,
    #[serde(default)]
    pub custom_cue_paths: BTreeMap<String, String>,
}

pub const AUTO_LEVEL_CALIB_VERSION: u32 = 2;

impl Default for AudioSettings {
    fn default() -> Self {
        Self {
            input_device_id: None,
            output_device_id: None,
            loopback_aec_enabled: false,
            enable_hpf: true,
            enable_aec3: false,
            enable_ns: true,
            tx_ns_level: ConfigDeepFilterStrength::Balanced18dB,
            rx_denoise_strength: ConfigDeepFilterStrength::Off,
            enable_agc2: true,
            aec_initial_delay_ms: 40,
            transmit_mode: ConfigTransmitMode::Vad,
            ptt_key: PttKeyBind::RightCtrl,
            vad_threshold: 0.45,
            vad_min_db: default_vad_min_db(),
            vad_hangover_ms: 420,
            vad_preroll_ms: DEFAULT_PREROLL_MS,
            voiceprint_enabled: false,
            voiceprint_mode: None,
            voiceprint_threshold: default_voiceprint_threshold(),
            voiceprint_calib_version: VOICEPRINT_CALIB_VERSION,
            speaker_profile: None,
            tse_device: ConfigTseDevice::Auto,
            tse_campp_guard: false,
            tse_chunk_frames: default_tse_chunk_frames(),
            tse_custom_mirror_url: String::new(),
            opus_bitrate_bps: 40_000,
            tx_redundancy_mode: ConfigTxRedundancyMode::AutoAdaptive,
            neteq_time_scale_enabled: true,
            deesser_mode: ConfigDeEsserMode::Gentle,
            rx_auto_level_enabled: true,
            target_lufs: -18.0,
            auto_level_floor_lufs: -20.0,
            auto_level_ceiling_lufs: -16.0,
            auto_level_max_boost_db: 18.0,
            auto_level_speed: 1,
            auto_level_calib_version: AUTO_LEVEL_CALIB_VERSION,
            tx_ducking_db: 0.0,
            mic_gain_db: 0.0,
            limiter_ceiling_dbtp: -1.0,
            rx_eq_preset: ConfigRxEqPreset::Flat,
            opus_enhance_mode: ConfigOpusEnhanceMode::DeepPlc,
            opus_osce_bwe: true,
            spatial_pan_enabled: true,
            spatial_seat_mode: ConfigSpatialSeatMode::SmartRoundTable,
            spatial_width_deg: 40.0,
            spatial_strength: ConfigSpatialStrength::Balanced,
            spatial_cooldown_secs: 45,
            dugan_automixer_enabled: true,
            spectral_unmasking_enabled: true,
            comfort_ambience: ConfigComfortAmbience::Subtle,
            smart_ducking_db: 7.0,
            master_volume: 1.0,
            audio_cues_enabled: true,
            cue_ptt_beep: true,
            cue_mute_deaf: true,
            cue_connect_disconnect: true,
            cue_user_join_leave: true,
            cue_text_message: true,
            cue_recording: true,
            cue_volume: 1.0,
            custom_cue_paths: BTreeMap::new(),
        }
    }
}

/// Approximate 20 ms (50 pkt/s) wire overhead for Mumble UDP voice packets (~40 B/pkt).
pub const MUMBLE_UDP_OVERHEAD_20MS_BPS: i32 = 16_000;
/// Approximate 20 ms (50 pkt/s) wire overhead for Mumble TCP-tunnelled voice packets (~50 B/pkt).
pub const MUMBLE_TCP_OVERHEAD_20MS_BPS: i32 = 20_000;

/// Returns `(min_bps, max_bps)` of usable Opus audio bitrate for 20 ms Mumble frames
/// given the server's advertised `max_bandwidth_bps` (`None` or `Some(0)` = unlimited)
/// and whether TCP voice tunnelling is active.
pub fn mumble_bitrate_bounds(max_bandwidth_bps: Option<u32>, force_tcp: bool) -> (i32, i32) {
    let min_bps = mumble_dsp::OPUS_MIN_BITRATE_BPS;
    let hard_max = mumble_dsp::MUMBLE_20MS_MAX_BITRATE_BPS;
    match max_bandwidth_bps {
        Some(bw) if bw > 0 => {
            let overhead = if force_tcp {
                MUMBLE_TCP_OVERHEAD_20MS_BPS
            } else {
                MUMBLE_UDP_OVERHEAD_20MS_BPS
            };
            let raw_max = (bw as i64).saturating_sub(i64::from(overhead));
            // Round down to nearest 1 kbps while staying within [min_bps, hard_max].
            let rounded = ((raw_max / 1000) * 1000) as i32;
            (min_bps, rounded.clamp(min_bps, hard_max))
        }
        _ => (min_bps, hard_max),
    }
}

impl AudioSettings {
    /// Migrates legacy/uncalibrated voiceprint thresholds (from v1.2.x MFCC or pre-duration-aware
    /// v1.3.0 CAM++ builds) onto the current calibrated scale while preserving user-tuned values
    /// saved under the current calibration version.
    pub fn migrate_voiceprint_calibration(&mut self) {
        if self.voiceprint_calib_version < VOICEPRINT_CALIB_VERSION {
            self.voiceprint_threshold = DEFAULT_VOICEPRINT_THRESHOLD;
            self.voiceprint_calib_version = VOICEPRINT_CALIB_VERSION;
        }
        self.voiceprint_threshold = self
            .voiceprint_threshold
            .clamp(VOICEPRINT_MIN_THRESHOLD, VOICEPRINT_MAX_THRESHOLD);
        self.tse_chunk_frames = sanitize_tse_chunk_frames(self.tse_chunk_frames);
        if self.auto_level_calib_version < AUTO_LEVEL_CALIB_VERSION {
            if (self.auto_level_floor_lufs - (-24.0)).abs() < 0.05
                && (self.auto_level_ceiling_lufs - (-16.0)).abs() < 0.05
                && (self.auto_level_max_boost_db - 12.0).abs() < 0.05
            {
                self.auto_level_floor_lufs = -20.0;
                self.auto_level_max_boost_db = 18.0;
                self.target_lufs = -18.0;
            }
            self.auto_level_calib_version = AUTO_LEVEL_CALIB_VERSION;
        }
    }

    #[inline]
    pub fn effective_voiceprint_mode(&self) -> ConfigVoiceprintMode {
        match self.voiceprint_mode {
            Some(mode) => mode,
            None if self.voiceprint_enabled => ConfigVoiceprintMode::Gate,
            None => ConfigVoiceprintMode::Off,
        }
    }

    #[inline]
    pub fn set_voiceprint_mode(&mut self, mode: ConfigVoiceprintMode) {
        self.voiceprint_mode = Some(mode);
        self.voiceprint_enabled = mode != ConfigVoiceprintMode::Off;
    }

    pub fn to_tx_config(&self) -> TxConfig {
        let denoise_strength = if !self.enable_ns {
            DeepFilterStrength::Off
        } else {
            self.tx_ns_level.into()
        };
        let dsp_profile = self
            .speaker_profile
            .as_ref()
            .and_then(ConfigSpeakerVoiceprint::to_dsp_profile);
        let eff_mode = self.effective_voiceprint_mode();
        TxConfig {
            enable_hpf: self.enable_hpf,
            enable_aec3: self.enable_aec3 && self.loopback_aec_enabled,
            denoise_strength,
            enable_agc2: self.enable_agc2,
            aec_initial_delay_ms: self.aec_initial_delay_ms.clamp(0, 200),
            transmit_mode: self.transmit_mode.into(),
            vad_threshold: self.vad_threshold.clamp(0.05, 0.95),
            vad_min_db: self.vad_min_db.clamp(-60.0, -15.0),
            vad_hangover_ms: self.vad_hangover_ms.clamp(100, 1500),
            vad_preroll_ms: self.vad_preroll_ms.min(150),
            bitrate_bps: self.opus_bitrate_bps,
            mic_gain_db: self.mic_gain_db.clamp(-12.0, 24.0),
            redundancy_mode: self.tx_redundancy_mode.into(),
            voiceprint_enabled: eff_mode != ConfigVoiceprintMode::Off && dsp_profile.is_some(),
            voiceprint_mode: eff_mode.into(),
            voiceprint_threshold: self
                .voiceprint_threshold
                .clamp(VOICEPRINT_MIN_THRESHOLD, VOICEPRINT_MAX_THRESHOLD),
            speaker_profile: dsp_profile,
            tse_campp_guard: self.tse_campp_guard,
            tse_has_ref: false,
            tse_config: None,
        }
    }

    pub fn to_tx_config_with_dir(
        &self,
        config_dir: &Path,
        cached_ref_pcm: Option<Arc<Vec<f32>>>,
    ) -> TxConfig {
        let mut cfg = self.to_tx_config();
        let has_ref = cached_ref_pcm
            .as_ref()
            .is_some_and(|p| p.len() >= TSE_SAMPLE_RATE as usize);
        cfg.tse_has_ref = has_ref;
        if self.effective_voiceprint_mode() == ConfigVoiceprintMode::CausalTse
            && let Some(ref_pcm) = cached_ref_pcm
            && ref_pcm.len() >= TSE_SAMPLE_RATE as usize
        {
            let runtime_lib_path = tse_runtime_lib_path(config_dir);
            let model_dir = tse_voxlock_model_dir(config_dir);
            if runtime_lib_path.is_file() && has_voxlock_model_pair(&model_dir, self.tse_device) {
                cfg.tse_config = Some(TsePipelineConfig {
                    runtime_lib_path,
                    model_dir,
                    device: self.tse_device.into(),
                    chunk_frames: sanitize_tse_chunk_frames(self.tse_chunk_frames),
                    ref_pcm_16k: ref_pcm,
                });
            }
        }
        cfg
    }

    pub fn to_auto_level_config(&self) -> AutoLevelConfig {
        AutoLevelConfig {
            enabled: self.rx_auto_level_enabled,
            floor_lufs: self.auto_level_floor_lufs,
            ceiling_lufs: self.auto_level_ceiling_lufs,
            max_boost_db: self.auto_level_max_boost_db,
            max_cut_db: 24.0,
            speed: self.auto_level_speed,
        }
        .sanitized()
    }

    pub fn to_opus_decoder_config(&self) -> OpusDecoderConfig {
        OpusDecoderConfig {
            enhance_mode: self.opus_enhance_mode.into(),
            osce_bwe: self.opus_osce_bwe,
        }
    }

    pub fn to_mixer_config(&self, self_deaf: bool) -> MixerConfig {
        MixerConfig {
            master_volume: self.master_volume,
            auto_level: self.to_auto_level_config(),
            rx_denoise_strength: self.rx_denoise_strength.into(),
            neteq_time_scale_enabled: self.neteq_time_scale_enabled,
            deesser_mode: self.deesser_mode.into(),
            spatial: SpatialConfig {
                enabled: self.spatial_pan_enabled,
                seat_mode: self.spatial_seat_mode.into(),
                width_deg: self.spatial_width_deg,
                strength: self.spatial_strength.into(),
                cooldown_secs: self.spatial_cooldown_secs,
            },
            dugan_automixer_enabled: self.dugan_automixer_enabled,
            spectral_unmasking_enabled: self.spectral_unmasking_enabled,
            comfort_ambience: self.comfort_ambience.into(),
            ducking_db: self.smart_ducking_db,
            tx_ducking_db: self.tx_ducking_db,
            limiter_ceiling_dbtp: self.limiter_ceiling_dbtp,
            eq_preset: self.rx_eq_preset.into(),
            self_deaf,
            opus_decoder: self.to_opus_decoder_config(),
        }
    }
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct ShortcutsConfig {
    #[serde(default)]
    pub toggle_mute: Option<PttKeyBind>,
    #[serde(default)]
    pub toggle_deaf: Option<PttKeyBind>,
    #[serde(default)]
    pub whisper: Option<PttKeyBind>,
    #[serde(default)]
    pub push_to_mute: Option<PttKeyBind>,
    #[serde(default)]
    pub toggle_record: Option<PttKeyBind>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
pub enum WhisperTargetMode {
    #[default]
    ChannelTree,
    Users,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct WhisperConfig {
    #[serde(default)]
    pub mode: WhisperTargetMode,
    #[serde(default)]
    pub channel_id: Option<u32>,
    #[serde(default = "default_true")]
    pub include_subchannels: bool,
    #[serde(default)]
    pub include_linked: bool,
    #[serde(default)]
    pub target_sessions: Vec<u32>,
}

impl Default for WhisperConfig {
    fn default() -> Self {
        Self {
            mode: WhisperTargetMode::ChannelTree,
            channel_id: None,
            include_subchannels: true,
            include_linked: false,
            target_sessions: Vec::new(),
        }
    }
}

pub const MAX_RECONNECT_BACKOFF_SECS: u64 = 60;

/// Computes an exponential reconnect retry delay in seconds, doubling from `base_delay_secs`
/// on each consecutive failed attempt and capping at `max_delay_secs.max(base_delay_secs)`.
pub fn compute_reconnect_backoff_secs(
    base_delay_secs: u64,
    attempt: u32,
    max_delay_secs: u64,
) -> u64 {
    let base = base_delay_secs.max(1);
    let cap = max_delay_secs.max(base);
    let shift = attempt.min(16);
    let factor = 1u64.checked_shl(shift).unwrap_or(u64::MAX);
    base.saturating_mul(factor).min(cap)
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct NetworkSettings {
    #[serde(default)]
    pub force_tcp: bool,
    #[serde(default = "default_true")]
    pub auto_reconnect: bool,
    #[serde(default = "default_reconnect_secs")]
    pub reconnect_delay_secs: u64,
    #[serde(default = "default_reconnect_max_secs")]
    pub reconnect_max_delay_secs: u64,
}

impl Default for NetworkSettings {
    fn default() -> Self {
        Self {
            force_tcp: false,
            auto_reconnect: true,
            reconnect_delay_secs: 3,
            reconnect_max_delay_secs: MAX_RECONNECT_BACKOFF_SECS,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SavedUserPrefs {
    #[serde(default = "default_one")]
    pub volume: f32,
    #[serde(default)]
    pub local_mute: bool,
    #[serde(default)]
    pub local_priority: bool,
    #[serde(default)]
    pub ns_mode: ConfigNsMode,
    #[serde(default = "default_true")]
    pub gated_lufs_enabled: bool,
    #[serde(default)]
    pub spatial_seat: ConfigUserSpatialSeat,
    #[serde(default)]
    pub ignore_messages: bool,
}

impl Default for SavedUserPrefs {
    fn default() -> Self {
        Self {
            volume: 1.0,
            local_mute: false,
            local_priority: false,
            ns_mode: ConfigUserNsOverride::FollowGlobal,
            gated_lufs_enabled: true,
            spatial_seat: ConfigUserSpatialSeat::Auto,
            ignore_messages: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct UiSettings {
    #[serde(default = "default_true")]
    pub minimize_to_tray: bool,
    #[serde(default)]
    pub launch_at_startup: bool,
    #[serde(default)]
    pub start_minimized_to_tray: bool,
    #[serde(default = "default_width")]
    pub window_width: i32,
    #[serde(default = "default_height")]
    pub window_height: i32,
    #[serde(default = "default_split")]
    pub splitter_ratio: f32,
    #[serde(default)]
    pub recording_dir: Option<String>,
    #[serde(default = "default_true")]
    pub show_user_count: bool,
    #[serde(default)]
    pub always_on_top: bool,
    #[serde(default)]
    pub compact_mode: bool,
    #[serde(default)]
    pub hide_empty_channels: bool,
    #[serde(default)]
    pub theme: UiTheme,
    #[serde(default)]
    pub language: UiLanguage,
}

impl Default for UiSettings {
    fn default() -> Self {
        Self {
            minimize_to_tray: true,
            launch_at_startup: false,
            start_minimized_to_tray: false,
            window_width: 820,
            window_height: 540,
            splitter_ratio: 0.42,
            recording_dir: None,
            show_user_count: true,
            always_on_top: false,
            compact_mode: false,
            hide_empty_channels: false,
            theme: UiTheme::Light,
            language: UiLanguage::Zh,
        }
    }
}

fn default_tts_volume() -> u8 {
    85
}

fn default_tts_rate() -> i8 {
    1
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TtsSettings {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default = "default_tts_volume")]
    pub volume: u8,
    #[serde(default = "default_tts_rate")]
    pub rate: i8,
    #[serde(default = "default_true")]
    pub announce_user_join_leave: bool,
    #[serde(default = "default_true")]
    pub announce_connect_disconnect: bool,
    #[serde(default = "default_true")]
    pub announce_text_message: bool,
    #[serde(default)]
    pub announce_mute_deaf: bool,
    #[serde(default)]
    pub announce_channel_switch: bool,
}

impl Default for TtsSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            volume: default_tts_volume(),
            rate: default_tts_rate(),
            announce_user_join_leave: true,
            announce_connect_disconnect: true,
            announce_text_message: true,
            announce_mute_deaf: false,
            announce_channel_switch: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppConfig {
    #[serde(default)]
    pub servers: Vec<SavedServer>,
    #[serde(default)]
    pub last_host: String,
    #[serde(default = "default_port")]
    pub last_port: u16,
    #[serde(default = "default_username")]
    pub last_username: String,
    #[serde(default)]
    pub known_certs: HashMap<String, PinnedCert>,
    #[serde(default)]
    pub audio: AudioSettings,
    #[serde(default)]
    pub shortcuts: ShortcutsConfig,
    #[serde(default)]
    pub whisper: WhisperConfig,
    #[serde(default)]
    pub network: NetworkSettings,
    #[serde(default)]
    pub ui: UiSettings,
    #[serde(default)]
    pub tts: TtsSettings,
    #[serde(default)]
    pub per_user_prefs: HashMap<String, SavedUserPrefs>,
    #[serde(default)]
    pub local_comments: HashMap<String, String>,
    #[serde(default)]
    pub seen_comments: HashMap<String, String>,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            servers: Vec::new(),
            last_host: String::new(),
            last_port: default_port(),
            last_username: default_username(),
            known_certs: HashMap::new(),
            audio: AudioSettings::default(),
            shortcuts: ShortcutsConfig::default(),
            whisper: WhisperConfig::default(),
            network: NetworkSettings::default(),
            ui: UiSettings::default(),
            tts: TtsSettings::default(),
            per_user_prefs: HashMap::new(),
            local_comments: HashMap::new(),
            seen_comments: HashMap::new(),
        }
    }
}

impl AppConfig {
    pub fn default_config_dir() -> PathBuf {
        fn pick(base: PathBuf) -> PathBuf {
            let preferred = base.join("rustle");
            let legacy = base.join("mumble-lite");
            if !preferred.exists() && legacy.exists() {
                legacy
            } else {
                preferred
            }
        }
        #[cfg(windows)]
        if let Some(appdata) = std::env::var_os("APPDATA") {
            return pick(PathBuf::from(appdata));
        }
        if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME") {
            return pick(PathBuf::from(xdg));
        }
        if let Some(home) = std::env::var_os("HOME") {
            return pick(PathBuf::from(home).join(".config"));
        }
        let preferred = PathBuf::from(".rustle");
        let legacy = PathBuf::from(".mumble-lite");
        if !preferred.exists() && legacy.exists() {
            legacy
        } else {
            preferred
        }
    }

    pub fn effective_recording_dir(&self, config_dir: &Path) -> PathBuf {
        if let Some(dir) = &self.ui.recording_dir {
            let trimmed = dir.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed);
            }
        }
        config_dir.join("recordings")
    }

    pub fn upsert_server(&mut self, server: SavedServer) {
        if let Some(pos) = self.servers.iter().position(|s| {
            (s.host.eq_ignore_ascii_case(&server.host)
                && s.port == server.port
                && s.username == server.username)
                || (!server.name.trim().is_empty() && s.name == server.name)
        }) {
            self.servers[pos] = server;
        } else {
            self.servers.push(server);
        }
    }

    pub fn remove_server(&mut self, index: usize) -> Option<SavedServer> {
        if index < self.servers.len() {
            Some(self.servers.remove(index))
        } else {
            None
        }
    }

    pub fn load_from_dir(dir: &Path) -> Self {
        let path = dir.join("config.toml");
        match fs::read_to_string(&path) {
            Ok(content) => match toml::from_str::<Self>(&content) {
                Ok(mut parsed) => {
                    parsed.audio.migrate_voiceprint_calibration();
                    return parsed;
                }
                Err(err) => {
                    tracing::warn!(
                        "Failed to parse {}: {err}; backing up to config.toml.bak",
                        path.display()
                    );
                    let backup = dir.join("config.toml.bak");
                    let _ = fs::copy(&path, backup);
                }
            },
            Err(err) if err.kind() != std::io::ErrorKind::NotFound => {
                tracing::warn!("Failed to read {}: {err}", path.display());
            }
            Err(_) => {}
        }
        Self {
            last_host: "127.0.0.1".to_owned(),
            last_port: 64738,
            last_username: default_username(),
            ..Self::default()
        }
    }

    pub fn save_to_dir(&self, dir: &Path) -> std::io::Result<()> {
        fs::create_dir_all(dir)?;
        let path = dir.join("config.toml");
        let tmp = dir.join("config.toml.tmp");
        let body = toml::to_string_pretty(self).map_err(std::io::Error::other)?;
        fs::write(&tmp, &body)?;
        if let Err(err) = fs::rename(&tmp, &path) {
            tracing::warn!(
                "Atomic rename of config.toml failed ({err}); falling back to direct write"
            );
            let _ = fs::remove_file(&tmp);
            fs::write(&path, body)?;
        }
        Ok(())
    }

    pub fn cert_key(host: &str, port: u16) -> String {
        format!("{}:{port}", host.trim().to_ascii_lowercase())
    }

    pub fn mark_comment_seen(&mut self, key: String, signature: String) {
        if key.is_empty() || signature.is_empty() {
            return;
        }
        if !self.seen_comments.contains_key(&key) && self.seen_comments.len() >= 512 {
            let evict: Vec<String> = self.seen_comments.keys().take(128).cloned().collect();
            for old_k in evict {
                self.seen_comments.remove(&old_k);
            }
        }
        self.seen_comments.insert(key, signature);
    }
}

fn default_true() -> bool {
    true
}
fn default_rx_denoise_off() -> ConfigDeepFilterStrength {
    ConfigDeepFilterStrength::Off
}
fn default_aec_delay() -> i32 {
    40
}
fn default_vad_thresh() -> f32 {
    0.45
}
fn default_vad_min_db() -> f32 {
    -60.0
}
fn default_voiceprint_threshold() -> f32 {
    DEFAULT_VOICEPRINT_THRESHOLD
}
fn default_hangover_ms() -> u32 {
    420
}
fn default_preroll_ms() -> u32 {
    DEFAULT_PREROLL_MS
}
fn default_bitrate() -> i32 {
    40_000
}
fn default_target_lufs() -> f32 {
    -18.0
}
fn default_auto_level_floor() -> f32 {
    -20.0
}
fn default_auto_level_ceiling() -> f32 {
    -16.0
}
fn default_auto_level_max_boost() -> f32 {
    18.0
}
fn default_auto_level_speed() -> u8 {
    1
}
fn default_limiter_dbtp() -> f32 {
    -1.0
}
fn default_ducking_db() -> f32 {
    7.0
}
fn default_spatial_width_deg() -> f32 {
    40.0
}
fn default_spatial_cooldown_secs() -> u32 {
    45
}
fn default_one() -> f32 {
    1.0
}
fn default_reconnect_secs() -> u64 {
    3
}
fn default_reconnect_max_secs() -> u64 {
    MAX_RECONNECT_BACKOFF_SECS
}

pub const PORTABLE_MARKER_FILE: &str = "portable.flag";
pub const PORTABLE_DATA_DIR_NAME: &str = "rustle-data";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedDataDir {
    pub path: PathBuf,
    pub portable: bool,
    pub marker_path: Option<PathBuf>,
    pub exe_dir: Option<PathBuf>,
}

/// Resolves whether the app should store its configuration and state in portable mode
/// (`<exe_dir>/rustle-data`) or in the OS-standard per-user config directory.
pub fn resolve_data_dir_for_exe(
    exe_path: Option<&Path>,
    standard_dir: PathBuf,
    force_portable: bool,
) -> ResolvedDataDir {
    let exe_dir = exe_path.and_then(|p| p.parent());
    if let Some(dir) = exe_dir {
        let marker = dir.join(PORTABLE_MARKER_FILE);
        if force_portable || marker.is_file() {
            return ResolvedDataDir {
                path: dir.join(PORTABLE_DATA_DIR_NAME),
                portable: true,
                marker_path: Some(marker),
                exe_dir: Some(dir.to_path_buf()),
            };
        }
        return ResolvedDataDir {
            path: standard_dir,
            portable: false,
            marker_path: Some(marker),
            exe_dir: Some(dir.to_path_buf()),
        };
    }
    ResolvedDataDir {
        path: standard_dir,
        portable: false,
        marker_path: None,
        exe_dir: None,
    }
}

/// Resolves the active data directory for the currently running executable.
pub fn resolve_app_data_dir(force_portable: bool) -> ResolvedDataDir {
    let exe_path = std::env::current_exe().ok();
    resolve_data_dir_for_exe(
        exe_path.as_deref(),
        AppConfig::default_config_dir(),
        force_portable,
    )
}

/// Verifies that `dir` can be created and written to by probing a temporary file.
pub fn check_dir_writable(dir: &Path) -> Result<(), String> {
    fs::create_dir_all(dir)
        .map_err(|e| format!("cannot create directory '{}': {e}", dir.display()))?;
    let probe = dir.join(format!(".rustle-write-probe-{}", std::process::id()));
    fs::write(&probe, b"ok")
        .map_err(|e| format!("directory '{}' is not writable: {e}", dir.display()))?;
    let _ = fs::remove_file(&probe);
    Ok(())
}

fn should_skip_portable_entry(name: &str) -> bool {
    name == "crash.log" || name.ends_with(".tmp") || name.ends_with(".bak")
}

fn copy_file_atomic(src: &Path, dst: &Path) -> std::io::Result<()> {
    if let Some(parent) = dst.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = dst.with_extension(format!(
        "{}tmp",
        dst.extension()
            .and_then(|e| e.to_str())
            .map(|e| format!("{e}."))
            .unwrap_or_default()
    ));
    fs::copy(src, &tmp)?;
    if let Err(err) = fs::rename(&tmp, dst) {
        let _ = fs::remove_file(&tmp);
        fs::copy(src, dst).map_err(|_| err)?;
    }
    Ok(())
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> std::io::Result<()> {
    fs::create_dir_all(dst)?;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if should_skip_portable_entry(&name_str) {
            continue;
        }
        let from = entry.path();
        let to = dst.join(&name);
        let ft = entry.file_type()?;
        if ft.is_dir() {
            copy_dir_recursive(&from, &to)?;
        } else if ft.is_file() {
            copy_file_atomic(&from, &to)?;
        }
    }
    Ok(())
}

/// Migrates user configuration and runtime assets between standard and portable mode,
/// then creates or removes `portable.flag` next to the executable.
pub fn switch_portable_mode(
    current_dir: &Path,
    exe_dir: &Path,
    standard_dir: &Path,
    enable_portable: bool,
) -> Result<PathBuf, String> {
    let target_dir = if enable_portable {
        exe_dir.join(PORTABLE_DATA_DIR_NAME)
    } else {
        standard_dir.to_path_buf()
    };
    let marker_path = exe_dir.join(PORTABLE_MARKER_FILE);
    if enable_portable {
        check_dir_writable(exe_dir)?;
    }
    check_dir_writable(&target_dir)?;

    const ITEMS: &[&str] = &[
        "config.toml",
        "client_cert.der",
        "client_key.der",
        "own_avatar.png",
        "voiceprint_ref.wav",
        "tse",
        "recordings",
    ];
    if current_dir != target_dir {
        for item in ITEMS {
            let src = current_dir.join(item);
            if !src.exists() {
                continue;
            }
            let dst = target_dir.join(item);
            if src.is_dir() {
                copy_dir_recursive(&src, &dst).map_err(|e| {
                    format!("failed to copy directory '{}': {e}", src.display())
                })?;
            } else if src.is_file() {
                copy_file_atomic(&src, &dst)
                    .map_err(|e| format!("failed to copy file '{}': {e}", src.display()))?;
            }
        }
    }

    if enable_portable {
        fs::write(&marker_path, b"1\n").map_err(|e| {
            format!(
                "failed to write portable marker '{}': {e}",
                marker_path.display()
            )
        })?;
    } else {
        match fs::remove_file(&marker_path) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => {
                return Err(format!(
                    "failed to remove portable marker '{}': {e}",
                    marker_path.display()
                ));
            }
        }
    }
    Ok(target_dir)
}
fn default_port() -> u16 {
    64738
}
fn default_username() -> String {
    "rustle".to_owned()
}
fn default_width() -> i32 {
    820
}
fn default_height() -> i32 {
    540
}
fn default_split() -> f32 {
    0.42
}

pub fn tse_dir(config_dir: &Path) -> PathBuf {
    config_dir.join("tse")
}

pub fn tse_runtime_dir(config_dir: &Path) -> PathBuf {
    tse_dir(config_dir).join("runtime")
}

pub fn tse_runtime_lib_path(config_dir: &Path) -> PathBuf {
    #[cfg(windows)]
    {
        tse_runtime_dir(config_dir).join("onnxruntime.dll")
    }
    #[cfg(not(windows))]
    {
        tse_runtime_dir(config_dir).join("libonnxruntime.so")
    }
}

pub fn tse_voxlock_model_dir(config_dir: &Path) -> PathBuf {
    tse_dir(config_dir).join("models").join("voxlock-v2")
}

pub fn has_voxlock_model_pair(model_dir: &Path, device: ConfigTseDevice) -> bool {
    let has_int8 = model_dir.join("enroll.onnx").is_file() && model_dir.join("chunk_int8.onnx").is_file();
    let has_fp16 =
        model_dir.join("enroll_fp16.onnx").is_file() && model_dir.join("chunk_fp16.onnx").is_file();
    match device {
        ConfigTseDevice::Auto => has_int8 || has_fp16,
        ConfigTseDevice::CpuInt8 => has_int8,
        ConfigTseDevice::DirectMlFp16 => has_fp16,
    }
}

pub fn voiceprint_ref_wav_path(config_dir: &Path) -> PathBuf {
    config_dir.join("voiceprint_ref.wav")
}

/// Atomically writes a 16 kHz mono 16-bit PCM WAV reference clip used by Causal TSE.
pub fn save_voiceprint_ref_wav(config_dir: &Path, pcm_16k: &[f32]) -> Result<(), String> {
    if pcm_16k.len() < TSE_SAMPLE_RATE as usize {
        return Err("reference voiceprint clip must be at least 1 second".to_owned());
    }
    fs::create_dir_all(config_dir)
        .map_err(|e| format!("failed to create config dir: {e}"))?;
    let data_bytes = (pcm_16k.len() * 2) as u32;
    let mut wav = Vec::with_capacity(44 + data_bytes as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36u32.saturating_add(data_bytes)).to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes()); // PCM fmt chunk size
    wav.extend_from_slice(&1u16.to_le_bytes()); // PCM format = 1
    wav.extend_from_slice(&1u16.to_le_bytes()); // mono
    wav.extend_from_slice(&TSE_SAMPLE_RATE.to_le_bytes());
    wav.extend_from_slice(&(TSE_SAMPLE_RATE * 2).to_le_bytes()); // byte rate
    wav.extend_from_slice(&2u16.to_le_bytes()); // block align
    wav.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes.to_le_bytes());
    for &raw in pcm_16k {
        let s = if raw.is_finite() {
            raw.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let q = (s * 32767.0).round().clamp(-32768.0, 32767.0) as i16;
        wav.extend_from_slice(&q.to_le_bytes());
    }
    let target = voiceprint_ref_wav_path(config_dir);
    let tmp = config_dir.join("voiceprint_ref.wav.tmp");
    fs::write(&tmp, &wav).map_err(|e| format!("failed to write ref WAV temp file: {e}"))?;
    fs::rename(&tmp, &target).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("failed to commit ref WAV: {e}")
    })
}

/// Loads a saved 16 kHz mono 16-bit PCM WAV reference clip normalized to `[-1.0, 1.0]`.
pub fn load_voiceprint_ref_wav(config_dir: &Path) -> Option<Vec<f32>> {
    let bytes = fs::read(voiceprint_ref_wav_path(config_dir)).ok()?;
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return None;
    }
    let mut pos = 12usize;
    let mut fmt_ok = false;
    let mut data_slice: Option<&[u8]> = None;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let sz = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().ok()?) as usize;
        let body_start = pos + 8;
        let body_end = body_start.checked_add(sz)?.min(bytes.len());
        let body = &bytes[body_start..body_end];
        if id == b"fmt " && body.len() >= 16 {
            let audio_fmt = u16::from_le_bytes([body[0], body[1]]);
            let channels = u16::from_le_bytes([body[2], body[3]]);
            let sample_rate = u32::from_le_bytes([body[4], body[5], body[6], body[7]]);
            let bits = u16::from_le_bytes([body[14], body[15]]);
            fmt_ok = audio_fmt == 1 && channels == 1 && sample_rate == TSE_SAMPLE_RATE && bits == 16;
            if !fmt_ok {
                return None;
            }
        } else if id == b"data" {
            data_slice = Some(body);
            break;
        }
        pos = body_start + sz + (sz & 1);
    }
    if !fmt_ok {
        return None;
    }
    let data = data_slice?;
    let samples: Vec<f32> = data
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| i16::from_le_bytes(*c) as f32 / 32767.0)
        .collect();
    (samples.len() >= TSE_SAMPLE_RATE as usize).then_some(samples)
}

pub fn clear_voiceprint_ref_wav(config_dir: &Path) {
    let _ = fs::remove_file(voiceprint_ref_wav_path(config_dir));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_roundtrips_toml() {
        let mut cfg = AppConfig {
            last_host: "voice.example.org".to_owned(),
            ..Default::default()
        };
        cfg.upsert_server(SavedServer {
            name: "Main Server".to_owned(),
            host: "voice.example.org".to_owned(),
            port: 64738,
            username: "Alice".to_owned(),
            password: None,
            channel: String::new(),
            tokens: vec!["vip".to_owned()],
            auto_connect: true,
        });
        cfg.shortcuts.toggle_mute = Some(PttKeyBind::F2);
        cfg.shortcuts.whisper = Some(PttKeyBind::LeftAlt);
        cfg.shortcuts.push_to_mute = Some(PttKeyBind::KeyB);
        cfg.shortcuts.toggle_record = Some(PttKeyBind::F4);
        cfg.audio.tx_ns_level = ConfigDeepFilterStrength::Max;
        cfg.audio.rx_denoise_strength = ConfigDeepFilterStrength::Balanced18dB;
        cfg.audio.vad_preroll_ms = 140;
        cfg.audio.tx_redundancy_mode = ConfigTxRedundancyMode::AlwaysOn;
        cfg.audio.neteq_time_scale_enabled = false;
        cfg.audio.deesser_mode = ConfigDeEsserMode::Strong;
        cfg.audio.spatial_seat_mode = ConfigSpatialSeatMode::ChannelFixed;
        cfg.audio.spatial_width_deg = 55.0;
        cfg.audio.spatial_strength = ConfigSpatialStrength::Deep;
        cfg.audio.spatial_cooldown_secs = 0;
        cfg.audio.dugan_automixer_enabled = false;
        cfg.audio.spectral_unmasking_enabled = false;
        cfg.audio.comfort_ambience = ConfigComfortAmbience::RoomCozy;
        cfg.audio.auto_level_floor_lufs = -24.0;
        cfg.audio.auto_level_ceiling_lufs = -16.0;
        cfg.audio.auto_level_max_boost_db = 12.0;
        cfg.audio.auto_level_speed = 2;
        cfg.audio.tx_ducking_db = 9.0;
        cfg.audio.mic_gain_db = 6.0;
        cfg.audio.limiter_ceiling_dbtp = -3.0;
        cfg.audio.rx_eq_preset = ConfigRxEqPreset::VoiceClarity;
        cfg.audio.opus_enhance_mode = ConfigOpusEnhanceMode::NoLace;
        cfg.audio.opus_osce_bwe = false;
        cfg.ui.theme = UiTheme::Dark;
        cfg.ui.language = UiLanguage::En;
        cfg.per_user_prefs.insert(
            "name:Bob".to_owned(),
            SavedUserPrefs {
                ignore_messages: true,
                ns_mode: ConfigUserNsOverride::ForceDeepFilter,
                spatial_seat: ConfigUserSpatialSeat::OuterLeft,
                ..Default::default()
            },
        );
        cfg.network.force_tcp = true;
        cfg.whisper.mode = WhisperTargetMode::ChannelTree;
        cfg.whisper.channel_id = Some(4);
        cfg.known_certs.insert(
            "voice.example.org:64738".to_owned(),
            PinnedCert {
                sha256_hex: "deadbeef".to_owned(),
                sha1_hex: "cafebabe".to_owned(),
                issuer: Some("CN=Mumble".to_owned()),
            },
        );
        let s = toml::to_string_pretty(&cfg).unwrap();
        let decoded: AppConfig = toml::from_str(&s).unwrap();
        assert_eq!(decoded.last_host, "voice.example.org");
        assert_eq!(decoded.servers.len(), 1);
        assert!(decoded.servers[0].auto_connect);
        assert_eq!(decoded.shortcuts.toggle_mute, Some(PttKeyBind::F2));
        assert_eq!(decoded.shortcuts.whisper, Some(PttKeyBind::LeftAlt));
        assert_eq!(decoded.shortcuts.push_to_mute, Some(PttKeyBind::KeyB));
        assert_eq!(decoded.shortcuts.toggle_record, Some(PttKeyBind::F4));
        assert_eq!(decoded.audio.tx_ns_level, ConfigDeepFilterStrength::Max);
        assert_eq!(decoded.audio.rx_denoise_strength, ConfigDeepFilterStrength::Balanced18dB);
        assert_eq!(decoded.audio.vad_preroll_ms, 140);
        assert_eq!(decoded.audio.tx_redundancy_mode, ConfigTxRedundancyMode::AlwaysOn);
        assert!(!decoded.audio.neteq_time_scale_enabled);
        assert_eq!(decoded.audio.deesser_mode, ConfigDeEsserMode::Strong);
        assert_eq!(decoded.audio.spatial_seat_mode, ConfigSpatialSeatMode::ChannelFixed);
        assert_eq!(decoded.audio.spatial_width_deg, 55.0);
        assert_eq!(decoded.audio.spatial_strength, ConfigSpatialStrength::Deep);
        assert_eq!(decoded.audio.spatial_cooldown_secs, 0);
        assert!(!decoded.audio.dugan_automixer_enabled);
        assert!(!decoded.audio.spectral_unmasking_enabled);
        assert_eq!(decoded.audio.comfort_ambience, ConfigComfortAmbience::RoomCozy);
        assert_eq!(decoded.audio.auto_level_floor_lufs, -24.0);
        assert_eq!(decoded.audio.auto_level_ceiling_lufs, -16.0);
        assert_eq!(decoded.audio.auto_level_speed, 2);
        assert_eq!(decoded.audio.tx_ducking_db, 9.0);
        assert_eq!(decoded.audio.mic_gain_db, 6.0);
        assert_eq!(decoded.audio.limiter_ceiling_dbtp, -3.0);
        assert_eq!(decoded.audio.rx_eq_preset, ConfigRxEqPreset::VoiceClarity);
        assert_eq!(decoded.audio.opus_enhance_mode, ConfigOpusEnhanceMode::NoLace);
        assert!(!decoded.audio.opus_osce_bwe);
        assert_eq!(decoded.ui.theme, UiTheme::Dark);
        assert_eq!(decoded.ui.language, UiLanguage::En);
        assert!(decoded.per_user_prefs["name:Bob"].ignore_messages);
        assert_eq!(
            decoded.per_user_prefs["name:Bob"].ns_mode,
            ConfigUserNsOverride::ForceDeepFilter
        );
        assert_eq!(
            decoded.per_user_prefs["name:Bob"].spatial_seat,
            ConfigUserSpatialSeat::OuterLeft
        );
        assert!(decoded.network.force_tcp);
        assert_eq!(decoded.whisper.channel_id, Some(4));
        assert_eq!(decoded.known_certs["voice.example.org:64738"].sha256_hex, "deadbeef");
    }

    #[test]
    fn minimal_legacy_toml_uses_sensible_defaults() {
        let legacy = r#"
last_host = "10.0.0.2"
last_port = 64738
last_username = "LegacyUser"
"#;
        let decoded: AppConfig = toml::from_str(legacy).unwrap();
        assert!(decoded.audio.audio_cues_enabled);
        assert!(decoded.audio.rx_auto_level_enabled);
        assert_eq!(decoded.audio.tx_ns_level, ConfigDeepFilterStrength::Balanced18dB);
        assert_eq!(decoded.audio.rx_denoise_strength, ConfigDeepFilterStrength::Off);
        assert_eq!(decoded.audio.vad_preroll_ms, 120);
        assert_eq!(decoded.audio.tx_redundancy_mode, ConfigTxRedundancyMode::AutoAdaptive);
        assert!(decoded.audio.neteq_time_scale_enabled);
        assert_eq!(decoded.audio.deesser_mode, ConfigDeEsserMode::Gentle);
        assert_eq!(decoded.audio.spatial_seat_mode, ConfigSpatialSeatMode::SmartRoundTable);
        assert_eq!(decoded.audio.spatial_width_deg, 40.0);
        assert_eq!(decoded.audio.spatial_strength, ConfigSpatialStrength::Balanced);
        assert_eq!(decoded.audio.spatial_cooldown_secs, 45);
        assert!(decoded.audio.dugan_automixer_enabled);
        assert!(decoded.audio.spectral_unmasking_enabled);
        assert_eq!(decoded.audio.comfort_ambience, ConfigComfortAmbience::Subtle);
        assert_eq!(decoded.audio.auto_level_floor_lufs, -20.0);
        assert_eq!(decoded.audio.auto_level_ceiling_lufs, -16.0);
        assert_eq!(decoded.audio.auto_level_max_boost_db, 18.0);
        assert_eq!(decoded.audio.auto_level_speed, 1);
        assert_eq!(decoded.audio.limiter_ceiling_dbtp, -1.0);
        assert_eq!(decoded.audio.rx_eq_preset, ConfigRxEqPreset::Flat);
        assert_eq!(decoded.audio.opus_enhance_mode, ConfigOpusEnhanceMode::DeepPlc);
        assert!(decoded.audio.opus_osce_bwe);
        assert_eq!(decoded.ui.theme, UiTheme::Light);
        assert_eq!(decoded.ui.language, UiLanguage::Zh);
        assert!(!decoded.ui.compact_mode);
        assert!(!decoded.ui.hide_empty_channels);
        assert!(decoded.network.auto_reconnect);
        assert_eq!(decoded.network.reconnect_delay_secs, 3);
        assert!(!decoded.network.force_tcp);
        assert!(decoded.ui.show_user_count);
        assert_eq!(decoded.shortcuts, ShortcutsConfig::default());
        assert_eq!(AppConfig::default().last_port, 64738);
    }

    #[test]
    fn corrupt_config_toml_creates_backup_and_falls_back() {
        let dir = std::env::temp_dir().join(format!(
            "mumble_cfg_corrupt_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("config.toml"), "invalid [[[ toml").unwrap();
        let loaded = AppConfig::load_from_dir(&dir);
        assert_eq!(loaded.last_port, 64738);
        assert!(dir.join("config.toml.bak").exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn v0_9_0_toml_aliases_migrate_cleanly() {
        let legacy_v09 = r#"
[audio]
enable_ns = true
tx_ns_level = "Moderate18dB"

[per_user_prefs."name:Alice"]
ns_mode = "LightWebRtc"

[per_user_prefs."name:Bob"]
ns_mode = "HeavyDeepFilter"
"#;
        let cfg: AppConfig = toml::from_str(legacy_v09).unwrap();
        assert_eq!(cfg.audio.tx_ns_level, ConfigDeepFilterStrength::Balanced18dB);
        assert_eq!(
            cfg.per_user_prefs["name:Alice"].ns_mode,
            ConfigUserNsOverride::FollowGlobal
        );
        assert_eq!(
            cfg.per_user_prefs["name:Bob"].ns_mode,
            ConfigUserNsOverride::ForceDeepFilter
        );

        let legacy_off = r#"
[audio]
enable_ns = false
"#;
        let cfg_off: AppConfig = toml::from_str(legacy_off).unwrap();
        assert_eq!(cfg_off.audio.to_tx_config().denoise_strength, DeepFilterStrength::Off);

        let legacy_strong = r#"
[audio]
enable_ns = true
tx_ns_level = "Aggressive21dB"
"#;
        let cfg_strong: AppConfig = toml::from_str(legacy_strong).unwrap();
        assert_eq!(
            cfg_strong.audio.to_tx_config().denoise_strength,
            DeepFilterStrength::Strong30dB
        );
    }

    #[test]
    fn seen_comments_roundtrip_and_cap() {
        let mut cfg = AppConfig::default();
        cfg.mark_comment_seen("ch:1".to_owned(), "sig-a".to_owned());
        cfg.mark_comment_seen("u:alice".to_owned(), "sig-b".to_owned());
        let toml_str = toml::to_string_pretty(&cfg).unwrap();
        let decoded: AppConfig = toml::from_str(&toml_str).unwrap();
        assert_eq!(decoded.seen_comments.get("ch:1").map(String::as_str), Some("sig-a"));
        assert_eq!(decoded.seen_comments.get("u:alice").map(String::as_str), Some("sig-b"));

        for i in 0..600 {
            cfg.mark_comment_seen(format!("k:{i}"), format!("v:{i}"));
        }
        assert!(cfg.seen_comments.len() <= 512);
    }

    #[test]
    fn custom_vk_labels_and_roundtrip() {
        assert_eq!(PttKeyBind::CustomVk(0xA2).label(), "Left Ctrl");
        assert_eq!(PttKeyBind::CustomVk(0x20).label(), "Space");
        assert_eq!(PttKeyBind::CustomVk(0x47).label(), "G");
        assert_eq!(PttKeyBind::CustomVk(0x04).label(), "Mouse 3");
        assert_eq!(PttKeyBind::CustomVk(0xC0).label(), "`");

        let mut cfg = AppConfig::default();
        cfg.audio.ptt_key = PttKeyBind::CustomVk(0x47);
        let s = toml::to_string_pretty(&cfg).unwrap();
        let parsed: AppConfig = toml::from_str(&s).unwrap();
        assert_eq!(parsed.audio.ptt_key, PttKeyBind::CustomVk(0x47));
    }

    #[test]
    fn tts_and_custom_cues_roundtrip_and_legacy_defaults() {
        let legacy: AppConfig = toml::from_str(r#"last_host = "127.0.0.1""#).unwrap();
        assert!(legacy.audio.cue_recording);
        assert!((legacy.audio.cue_volume - 1.0).abs() < 1e-6);
        assert!(legacy.audio.custom_cue_paths.is_empty());
        assert!(!legacy.tts.enabled);
        assert_eq!(legacy.tts.volume, 85);
        assert_eq!(legacy.tts.rate, 1);
        assert!(legacy.tts.announce_user_join_leave);
        assert!(legacy.tts.announce_connect_disconnect);
        assert!(legacy.tts.announce_text_message);
        assert!(!legacy.tts.announce_mute_deaf);
        assert!(!legacy.tts.announce_channel_switch);

        let mut cfg = AppConfig::default();
        cfg.audio.cue_recording = false;
        cfg.audio.cue_volume = 0.65;
        cfg.audio
            .custom_cue_paths
            .insert("mute_on".to_owned(), "C:\\cues\\mute.wav".to_owned());
        cfg.tts.enabled = true;
        cfg.tts.volume = 70;
        cfg.tts.rate = 3;
        cfg.tts.announce_user_join_leave = false;
        cfg.tts.announce_mute_deaf = true;
        cfg.tts.announce_channel_switch = true;

        let s = toml::to_string_pretty(&cfg).unwrap();
        let decoded: AppConfig = toml::from_str(&s).unwrap();
        assert!(!decoded.audio.cue_recording);
        assert!((decoded.audio.cue_volume - 0.65).abs() < 1e-5);
        assert_eq!(
            decoded.audio.custom_cue_paths.get("mute_on").map(String::as_str),
            Some("C:\\cues\\mute.wav")
        );
        assert_eq!(decoded.tts, cfg.tts);
    }

    #[test]
    fn mumble_bitrate_bounds_respects_server_and_transport_overhead() {
        assert_eq!(mumble_bitrate_bounds(None, false), (6_000, 320_000));
        assert_eq!(mumble_bitrate_bounds(Some(0), true), (6_000, 320_000));
        assert_eq!(mumble_bitrate_bounds(Some(558_000), false), (6_000, 320_000));
        assert_eq!(mumble_bitrate_bounds(Some(128_000), false), (6_000, 112_000));
        assert_eq!(mumble_bitrate_bounds(Some(128_000), true), (6_000, 108_000));
        assert_eq!(mumble_bitrate_bounds(Some(72_000), false), (6_000, 56_000));
        assert_eq!(mumble_bitrate_bounds(Some(20_000), false), (6_000, 6_000));
    }

    #[test]
    fn vad_and_voiceprint_config_roundtrip() {
        let mut cfg = AppConfig::default();
        assert!((cfg.audio.voiceprint_threshold - DEFAULT_VOICEPRINT_THRESHOLD).abs() < 1e-4);
        cfg.audio.vad_min_db = -37.0;
        cfg.audio.vad_hangover_ms = 920;
        cfg.audio.vad_preroll_ms = 60;
        cfg.audio.voiceprint_enabled = true;
        cfg.audio.voiceprint_threshold = 0.64;
        let inv_sqrt_dim = 1.0 / (VOICEPRINT_EMBED_DIM as f32).sqrt();
        cfg.audio.speaker_profile = Some(ConfigSpeakerVoiceprint {
            version: VOICEPRINT_PROFILE_VERSION,
            embedding: vec![inv_sqrt_dim; VOICEPRINT_EMBED_DIM],
            enroll_self_sim: 0.92,
            sample_frames: 400,
        });
        let s = toml::to_string_pretty(&cfg).unwrap();
        let decoded: AppConfig = toml::from_str(&s).unwrap();
        assert!((decoded.audio.vad_min_db - (-37.0)).abs() < 1e-4);
        assert_eq!(decoded.audio.vad_hangover_ms, 920);
        assert_eq!(decoded.audio.vad_preroll_ms, 60);
        assert!(decoded.audio.voiceprint_enabled);
        assert!((decoded.audio.voiceprint_threshold - 0.64).abs() < 1e-4);
        assert_eq!(decoded.audio.speaker_profile, cfg.audio.speaker_profile);
        let prof = decoded.audio.speaker_profile.as_ref().unwrap();
        assert!(prof.is_valid());
        assert!(!prof.is_legacy());
        let tx = decoded.audio.to_tx_config();
        assert_eq!(tx.vad_min_db, -37.0);
        assert_eq!(tx.vad_hangover_ms, 920);
        assert_eq!(tx.vad_preroll_ms, 60);
        assert!(tx.voiceprint_enabled);
        assert!(tx.speaker_profile.is_some());
    }

    #[test]
    fn legacy_v2_voiceprint_toml_deserializes_and_is_disabled() {
        let legacy_toml = r#"
[audio]
voiceprint_enabled = true
voiceprint_threshold = 0.58

[audio.speaker_profile]
version = 2
mfcc_mean = [0.0, 0.0]
mfcc_std = [2.0, 2.0]
log_f0_mean = 7.0
log_f0_std = 0.25
prox_mean = -0.3
prox_std = 0.6
centroid_mean = 9.7
centroid_std = 0.5
sample_frames = 220
"#;
        let decoded: AppConfig = toml::from_str(legacy_toml).unwrap();
        let prof = decoded.audio.speaker_profile.as_ref().unwrap();
        assert!(prof.is_legacy());
        assert!(!prof.is_valid());
        let tx = decoded.audio.to_tx_config();
        assert!(tx.speaker_profile.is_none());
        assert!(!tx.voiceprint_enabled);
    }

    #[test]
    fn voiceprint_calibration_migration_resets_legacy_and_preserves_current() {
        let dir = std::env::temp_dir().join(format!(
            "rustle-vp-calib-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();

        // 1. Legacy v2 profile with high threshold (0.72) and missing calib version -> resets to default & disables profile
        let v2_toml = r#"
[audio]
voiceprint_enabled = true
voiceprint_threshold = 0.72

[audio.speaker_profile]
version = 2
sample_frames = 220
"#;
        fs::write(dir.join("config.toml"), v2_toml).unwrap();
        let cfg_v2 = AppConfig::load_from_dir(&dir);
        assert_eq!(cfg_v2.audio.voiceprint_calib_version, VOICEPRINT_CALIB_VERSION);
        assert!((cfg_v2.audio.voiceprint_threshold - DEFAULT_VOICEPRINT_THRESHOLD).abs() < 1e-4);
        assert!(!cfg_v2.audio.to_tx_config().voiceprint_enabled);

        // 2. Uncalibrated v1.3.0 CAM++ profile (version = 3, threshold = 0.68, missing calib version) -> keeps valid profile, resets threshold
        let inv_sqrt_dim = 1.0 / (VOICEPRINT_EMBED_DIM as f32).sqrt();
        let mut v3_uncalib = AppConfig::default();
        v3_uncalib.audio.voiceprint_enabled = true;
        v3_uncalib.audio.voiceprint_threshold = 0.68;
        v3_uncalib.audio.voiceprint_calib_version = 0;
        v3_uncalib.audio.speaker_profile = Some(ConfigSpeakerVoiceprint {
            version: VOICEPRINT_PROFILE_VERSION,
            embedding: vec![inv_sqrt_dim; VOICEPRINT_EMBED_DIM],
            enroll_self_sim: 0.90,
            sample_frames: 400,
        });
        v3_uncalib.save_to_dir(&dir).unwrap();
        let cfg_v3 = AppConfig::load_from_dir(&dir);
        assert_eq!(cfg_v3.audio.voiceprint_calib_version, VOICEPRINT_CALIB_VERSION);
        assert!((cfg_v3.audio.voiceprint_threshold - DEFAULT_VOICEPRINT_THRESHOLD).abs() < 1e-4);
        assert!(cfg_v3.audio.to_tx_config().voiceprint_enabled);
        assert!(cfg_v3.audio.speaker_profile.as_ref().unwrap().is_valid());

        // 3. Calibrated config (calib version = current, threshold = 0.55) -> preserves user tuning
        let mut calibrated = cfg_v3.clone();
        calibrated.audio.voiceprint_threshold = 0.55;
        calibrated.save_to_dir(&dir).unwrap();
        let cfg_cur = AppConfig::load_from_dir(&dir);
        assert_eq!(cfg_cur.audio.voiceprint_calib_version, VOICEPRINT_CALIB_VERSION);
        assert!((cfg_cur.audio.voiceprint_threshold - 0.55).abs() < 1e-4);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn legacy_voiceprint_enabled_migrates_to_gate_mode() {
        let dir = std::env::temp_dir().join(format!(
            "rustle-vp-mode-mig-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        let legacy_toml = r#"
[audio]
voiceprint_enabled = true
tse_chunk_frames = 99
"#;
        fs::write(dir.join("config.toml"), legacy_toml).unwrap();
        let loaded = AppConfig::load_from_dir(&dir);
        assert_eq!(loaded.audio.effective_voiceprint_mode(), ConfigVoiceprintMode::Gate);
        assert_eq!(loaded.audio.to_tx_config().voiceprint_mode, VoiceprintMode::Gate);
        assert_eq!(loaded.audio.tse_chunk_frames, 5);

        let mut switched = loaded.audio.clone();
        switched.set_voiceprint_mode(ConfigVoiceprintMode::CausalTse);
        assert_eq!(switched.effective_voiceprint_mode(), ConfigVoiceprintMode::CausalTse);
        assert!(switched.voiceprint_enabled);
        switched.set_voiceprint_mode(ConfigVoiceprintMode::Off);
        assert_eq!(switched.effective_voiceprint_mode(), ConfigVoiceprintMode::Off);
        assert!(!switched.voiceprint_enabled);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn legacy_auto_level_defaults_migrate_while_custom_values_are_preserved() {
        let dir = std::env::temp_dir().join(format!(
            "rustle-lufs-mig-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();

        let untouched_legacy = r#"
[audio]
auto_level_floor_lufs = -24.0
auto_level_ceiling_lufs = -16.0
auto_level_max_boost_db = 12.0
"#;
        fs::write(dir.join("config.toml"), untouched_legacy).unwrap();
        let loaded = AppConfig::load_from_dir(&dir);
        assert_eq!(loaded.audio.auto_level_floor_lufs, -20.0);
        assert_eq!(loaded.audio.auto_level_ceiling_lufs, -16.0);
        assert_eq!(loaded.audio.auto_level_max_boost_db, 18.0);
        assert_eq!(loaded.audio.target_lufs, -18.0);
        assert_eq!(
            loaded.audio.auto_level_calib_version,
            AUTO_LEVEL_CALIB_VERSION
        );

        let custom_legacy = r#"
[audio]
auto_level_floor_lufs = -26.0
auto_level_ceiling_lufs = -15.0
auto_level_max_boost_db = 10.0
"#;
        fs::write(dir.join("config.toml"), custom_legacy).unwrap();
        let custom = AppConfig::load_from_dir(&dir);
        assert_eq!(custom.audio.auto_level_floor_lufs, -26.0);
        assert_eq!(custom.audio.auto_level_ceiling_lufs, -15.0);
        assert_eq!(custom.audio.auto_level_max_boost_db, 10.0);
        assert_eq!(
            custom.audio.auto_level_calib_version,
            AUTO_LEVEL_CALIB_VERSION
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn voiceprint_ref_wav_roundtrip_preserves_48000_samples() {
        let dir = std::env::temp_dir().join(format!(
            "rustle-vp-wav-rt-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        let pcm: Vec<f32> = (0..48_000)
            .map(|i| (std::f32::consts::TAU * 220.0 * i as f32 / 16_000.0).sin() * 0.4)
            .collect();
        save_voiceprint_ref_wav(&dir, &pcm).expect("save WAV");
        let loaded = load_voiceprint_ref_wav(&dir).expect("load WAV");
        assert_eq!(loaded.len(), 48_000);
        let max_err = pcm
            .iter()
            .zip(&loaded)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-4, "expected quantization error < 1e-4, got {max_err}");

        clear_voiceprint_ref_wav(&dir);
        assert!(load_voiceprint_ref_wav(&dir).is_none());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn reconnect_backoff_doubles_and_caps() {
        assert_eq!(compute_reconnect_backoff_secs(3, 0, 60), 3);
        assert_eq!(compute_reconnect_backoff_secs(3, 1, 60), 6);
        assert_eq!(compute_reconnect_backoff_secs(3, 2, 60), 12);
        assert_eq!(compute_reconnect_backoff_secs(3, 3, 60), 24);
        assert_eq!(compute_reconnect_backoff_secs(3, 4, 60), 48);
        assert_eq!(compute_reconnect_backoff_secs(3, 5, 60), 60);
        assert_eq!(compute_reconnect_backoff_secs(3, 25, 60), 60);
        assert_eq!(compute_reconnect_backoff_secs(0, 0, 10), 1);
        assert_eq!(compute_reconnect_backoff_secs(0, 2, 10), 4);
        assert_eq!(compute_reconnect_backoff_secs(30, 1, 10), 30);
    }

    #[test]
    fn legacy_config_with_auto_connect_first_bookmark_loads_cleanly() {
        let legacy = r#"
last_host = "mumble.example.com"
[network]
force_tcp = false
auto_reconnect = true
reconnect_delay_secs = 4
auto_connect_first_bookmark = true
[ui]
minimize_to_tray = true
"#;
        let parsed: AppConfig = toml::from_str(legacy).expect("legacy toml parses");
        assert!(parsed.network.auto_reconnect);
        assert_eq!(parsed.network.reconnect_delay_secs, 4);
        assert_eq!(parsed.network.reconnect_max_delay_secs, MAX_RECONNECT_BACKOFF_SECS);
        assert!(!parsed.ui.launch_at_startup);
        assert!(!parsed.ui.start_minimized_to_tray);
    }

    #[test]
    fn portable_mode_resolve_and_migrate_roundtrip() {
        let root = std::env::temp_dir().join(format!(
            "rustle-portable-rt-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        let exe_dir = root.join("bin");
        let exe_path = exe_dir.join("rustle.exe");
        let std_dir = root.join("appdata").join("rustle");
        fs::create_dir_all(&exe_dir).unwrap();
        fs::create_dir_all(std_dir.join("tse").join("models")).unwrap();
        fs::create_dir_all(std_dir.join("recordings")).unwrap();
        fs::write(std_dir.join("config.toml"), "last_host = \"p.local\"\n").unwrap();
        fs::write(std_dir.join("client_cert.der"), b"cert-bytes").unwrap();
        fs::write(std_dir.join("client_key.der"), b"key-bytes").unwrap();
        fs::write(std_dir.join("own_avatar.png"), b"png-bytes").unwrap();
        fs::write(std_dir.join("voiceprint_ref.wav"), b"wav-bytes").unwrap();
        fs::write(std_dir.join("tse").join("models").join("chunk_int8.onnx"), b"onnx").unwrap();
        fs::write(std_dir.join("tse").join("partial.tmp"), b"skip").unwrap();
        fs::write(std_dir.join("recordings").join("clip.wav"), b"rec").unwrap();
        fs::write(std_dir.join("crash.log"), b"skip").unwrap();
        fs::write(std_dir.join("config.toml.bak"), b"skip").unwrap();

        let r0 = resolve_data_dir_for_exe(Some(&exe_path), std_dir.clone(), false);
        assert!(!r0.portable);
        assert_eq!(r0.path, std_dir);

        let r_force = resolve_data_dir_for_exe(Some(&exe_path), std_dir.clone(), true);
        assert!(r_force.portable);
        assert_eq!(r_force.path, exe_dir.join(PORTABLE_DATA_DIR_NAME));

        // Switch standard -> portable
        let portable_dir = switch_portable_mode(&std_dir, &exe_dir, &std_dir, true).unwrap();
        assert_eq!(portable_dir, exe_dir.join(PORTABLE_DATA_DIR_NAME));
        assert!(exe_dir.join(PORTABLE_MARKER_FILE).is_file());
        assert_eq!(fs::read(portable_dir.join("client_cert.der")).unwrap(), b"cert-bytes");
        assert_eq!(fs::read(portable_dir.join("client_key.der")).unwrap(), b"key-bytes");
        assert_eq!(fs::read(portable_dir.join("own_avatar.png")).unwrap(), b"png-bytes");
        assert_eq!(fs::read(portable_dir.join("voiceprint_ref.wav")).unwrap(), b"wav-bytes");
        assert_eq!(
            fs::read(portable_dir.join("tse").join("models").join("chunk_int8.onnx")).unwrap(),
            b"onnx"
        );
        assert!(!portable_dir.join("tse").join("partial.tmp").exists());
        assert!(portable_dir.join("recordings").join("clip.wav").is_file());
        assert!(!portable_dir.join("crash.log").exists());
        assert!(!portable_dir.join("config.toml.bak").exists());

        let r1 = resolve_data_dir_for_exe(Some(&exe_path), std_dir.clone(), false);
        assert!(r1.portable);
        assert_eq!(r1.path, portable_dir);

        // Modify config in portable dir and migrate back -> standard
        fs::write(portable_dir.join("config.toml"), "last_host = \"back.local\"\n").unwrap();
        let back_dir = switch_portable_mode(&portable_dir, &exe_dir, &std_dir, false).unwrap();
        assert_eq!(back_dir, std_dir);
        assert!(!exe_dir.join(PORTABLE_MARKER_FILE).exists());
        assert_eq!(
            fs::read_to_string(std_dir.join("config.toml")).unwrap(),
            "last_host = \"back.local\"\n"
        );

        let r2 = resolve_data_dir_for_exe(Some(&exe_path), std_dir.clone(), false);
        assert!(!r2.portable);
        assert_eq!(r2.path, std_dir);

        let _ = fs::remove_dir_all(&root);
    }
}
