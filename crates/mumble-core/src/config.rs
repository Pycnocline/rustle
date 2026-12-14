use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use mumble_dsp::{RxNoiseSuppressionMode, TransmitMode, TxConfig};
use serde::{Deserialize, Serialize};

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
            Self::CustomVk(vk) => format!("VK 0x{vk:02X}"),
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
pub enum ConfigNsMode {
    #[default]
    Off,
    LightWebRtc,
    HeavyDeepFilter,
}

impl From<ConfigNsMode> for RxNoiseSuppressionMode {
    fn from(m: ConfigNsMode) -> Self {
        match m {
            ConfigNsMode::Off => RxNoiseSuppressionMode::Off,
            ConfigNsMode::LightWebRtc => RxNoiseSuppressionMode::LightWebRtc,
            ConfigNsMode::HeavyDeepFilter => RxNoiseSuppressionMode::HeavyDeepFilter,
        }
    }
}

impl From<RxNoiseSuppressionMode> for ConfigNsMode {
    fn from(m: RxNoiseSuppressionMode) -> Self {
        match m {
            RxNoiseSuppressionMode::Off => ConfigNsMode::Off,
            RxNoiseSuppressionMode::LightWebRtc => ConfigNsMode::LightWebRtc,
            RxNoiseSuppressionMode::HeavyDeepFilter => ConfigNsMode::HeavyDeepFilter,
        }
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
    #[serde(default = "default_true")]
    pub loopback_aec_enabled: bool,
    #[serde(default = "default_true")]
    pub enable_hpf: bool,
    #[serde(default = "default_true")]
    pub enable_aec3: bool,
    #[serde(default = "default_true")]
    pub enable_ns: bool,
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
    #[serde(default = "default_hangover_ms")]
    pub vad_hangover_ms: u32,
    #[serde(default = "default_bitrate")]
    pub opus_bitrate_bps: i32,
    #[serde(default = "default_target_lufs")]
    pub target_lufs: f32,
    #[serde(default = "default_true")]
    pub spatial_pan_enabled: bool,
    #[serde(default = "default_ducking_db")]
    pub smart_ducking_db: f32,
    #[serde(default = "default_one")]
    pub master_volume: f32,
}

impl Default for AudioSettings {
    fn default() -> Self {
        Self {
            input_device_id: None,
            output_device_id: None,
            loopback_aec_enabled: true,
            enable_hpf: true,
            enable_aec3: true,
            enable_ns: true,
            enable_agc2: true,
            aec_initial_delay_ms: 40,
            transmit_mode: ConfigTransmitMode::Vad,
            ptt_key: PttKeyBind::RightCtrl,
            vad_threshold: 0.50,
            vad_hangover_ms: 300,
            opus_bitrate_bps: 40_000,
            target_lufs: -20.0,
            spatial_pan_enabled: true,
            smart_ducking_db: 7.0,
            master_volume: 1.0,
        }
    }
}

impl AudioSettings {
    pub fn to_tx_config(&self) -> TxConfig {
        TxConfig {
            enable_hpf: self.enable_hpf,
            enable_aec3: self.enable_aec3,
            enable_ns: self.enable_ns,
            enable_agc2: self.enable_agc2,
            aec_initial_delay_ms: self.aec_initial_delay_ms,
            transmit_mode: self.transmit_mode.into(),
            vad_threshold: self.vad_threshold,
            vad_hangover_ms: self.vad_hangover_ms,
            bitrate_bps: self.opus_bitrate_bps,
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
}

impl Default for SavedUserPrefs {
    fn default() -> Self {
        Self {
            volume: 1.0,
            local_mute: false,
            local_priority: false,
            ns_mode: ConfigNsMode::Off,
            gated_lufs_enabled: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct UiSettings {
    #[serde(default = "default_true")]
    pub minimize_to_tray: bool,
    #[serde(default = "default_width")]
    pub window_width: i32,
    #[serde(default = "default_height")]
    pub window_height: i32,
    #[serde(default = "default_split")]
    pub splitter_ratio: f32,
}

impl Default for UiSettings {
    fn default() -> Self {
        Self {
            minimize_to_tray: true,
            window_width: 820,
            window_height: 540,
            splitter_ratio: 0.42,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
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
    pub ui: UiSettings,
    #[serde(default)]
    pub per_user_prefs: HashMap<String, SavedUserPrefs>,
}

impl AppConfig {
    pub fn default_config_dir() -> PathBuf {
        #[cfg(windows)]
        if let Some(appdata) = std::env::var_os("APPDATA") {
            return PathBuf::from(appdata).join("mumble-lite");
        }
        if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME") {
            return PathBuf::from(xdg).join("mumble-lite");
        }
        if let Some(home) = std::env::var_os("HOME") {
            return PathBuf::from(home).join(".config").join("mumble-lite");
        }
        PathBuf::from(".mumble-lite")
    }

    pub fn load_from_dir(dir: &Path) -> Self {
        let path = dir.join("config.toml");
        if let Ok(content) = fs::read_to_string(&path)
            && let Ok(parsed) = toml::from_str::<Self>(&content) {
                return parsed;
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
        let body = toml::to_string_pretty(self).map_err(std::io::Error::other)?;
        fs::write(path, body)
    }

    pub fn cert_key(host: &str, port: u16) -> String {
        format!("{host}:{port}")
    }
}

fn default_true() -> bool {
    true
}
fn default_aec_delay() -> i32 {
    40
}
fn default_vad_thresh() -> f32 {
    0.50
}
fn default_hangover_ms() -> u32 {
    300
}
fn default_bitrate() -> i32 {
    40_000
}
fn default_target_lufs() -> f32 {
    -20.0
}
fn default_ducking_db() -> f32 {
    7.0
}
fn default_one() -> f32 {
    1.0
}
fn default_port() -> u16 {
    64738
}
fn default_username() -> String {
    "MumbleUser".to_owned()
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_roundtrips_toml() {
        let mut cfg = AppConfig {
            last_host: "voice.example.org".to_owned(),
            ..Default::default()
        };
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
        assert_eq!(decoded.known_certs["voice.example.org:64738"].sha256_hex, "deadbeef");
    }
}
