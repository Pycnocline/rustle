use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use mumble_dsp::{
    AutoLevelConfig, OpusDecoderConfig, OpusDecoderEnhanceMode, RxEqPreset,
    RxNoiseSuppressionMode, TransmitMode, TxConfig, TxNsLevel,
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

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
pub enum ConfigTxNsLevel {
    Off,
    Light12dB,
    #[default]
    Moderate18dB,
    Aggressive21dB,
}

impl From<ConfigTxNsLevel> for TxNsLevel {
    fn from(level: ConfigTxNsLevel) -> Self {
        match level {
            ConfigTxNsLevel::Off => TxNsLevel::Off,
            ConfigTxNsLevel::Light12dB => TxNsLevel::Light12dB,
            ConfigTxNsLevel::Moderate18dB => TxNsLevel::Moderate18dB,
            ConfigTxNsLevel::Aggressive21dB => TxNsLevel::Aggressive21dB,
        }
    }
}

impl From<TxNsLevel> for ConfigTxNsLevel {
    fn from(level: TxNsLevel) -> Self {
        match level {
            TxNsLevel::Off => ConfigTxNsLevel::Off,
            TxNsLevel::Light12dB => ConfigTxNsLevel::Light12dB,
            TxNsLevel::Moderate18dB => ConfigTxNsLevel::Moderate18dB,
            TxNsLevel::Aggressive21dB => ConfigTxNsLevel::Aggressive21dB,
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
    #[serde(default)]
    pub enable_aec3: bool,
    #[serde(default = "default_true")]
    pub enable_ns: bool,
    #[serde(default)]
    pub tx_ns_level: ConfigTxNsLevel,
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
    #[serde(default = "default_true")]
    pub spatial_pan_enabled: bool,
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
}

impl Default for AudioSettings {
    fn default() -> Self {
        Self {
            input_device_id: None,
            output_device_id: None,
            loopback_aec_enabled: true,
            enable_hpf: true,
            enable_aec3: false,
            enable_ns: true,
            tx_ns_level: ConfigTxNsLevel::Moderate18dB,
            enable_agc2: true,
            aec_initial_delay_ms: 40,
            transmit_mode: ConfigTransmitMode::Vad,
            ptt_key: PttKeyBind::RightCtrl,
            vad_threshold: 0.35,
            vad_hangover_ms: 420,
            opus_bitrate_bps: 40_000,
            rx_auto_level_enabled: true,
            target_lufs: -20.0,
            auto_level_floor_lufs: -24.0,
            auto_level_ceiling_lufs: -16.0,
            auto_level_max_boost_db: 12.0,
            auto_level_speed: 1,
            tx_ducking_db: 0.0,
            mic_gain_db: 0.0,
            limiter_ceiling_dbtp: -1.0,
            rx_eq_preset: ConfigRxEqPreset::Flat,
            opus_enhance_mode: ConfigOpusEnhanceMode::DeepPlc,
            opus_osce_bwe: true,
            spatial_pan_enabled: true,
            smart_ducking_db: 7.0,
            master_volume: 1.0,
            audio_cues_enabled: true,
            cue_ptt_beep: true,
            cue_mute_deaf: true,
            cue_connect_disconnect: true,
            cue_user_join_leave: true,
            cue_text_message: true,
        }
    }
}

impl AudioSettings {
    pub fn to_tx_config(&self) -> TxConfig {
        let ns_level = if !self.enable_ns {
            TxNsLevel::Off
        } else {
            self.tx_ns_level.into()
        };
        TxConfig {
            enable_hpf: self.enable_hpf,
            enable_aec3: self.enable_aec3,
            enable_ns: ns_level != TxNsLevel::Off,
            ns_level,
            enable_agc2: self.enable_agc2,
            aec_initial_delay_ms: self.aec_initial_delay_ms,
            transmit_mode: self.transmit_mode.into(),
            vad_threshold: self.vad_threshold,
            vad_hangover_ms: self.vad_hangover_ms,
            bitrate_bps: self.opus_bitrate_bps,
            mic_gain_db: self.mic_gain_db,
        }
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

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct NetworkSettings {
    #[serde(default)]
    pub force_tcp: bool,
    #[serde(default = "default_true")]
    pub auto_reconnect: bool,
    #[serde(default = "default_reconnect_secs")]
    pub reconnect_delay_secs: u64,
    #[serde(default)]
    pub auto_connect_first_bookmark: bool,
}

impl Default for NetworkSettings {
    fn default() -> Self {
        Self {
            force_tcp: false,
            auto_reconnect: true,
            reconnect_delay_secs: 3,
            auto_connect_first_bookmark: false,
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
    pub ignore_messages: bool,
}

impl Default for SavedUserPrefs {
    fn default() -> Self {
        Self {
            volume: 1.0,
            local_mute: false,
            local_priority: false,
            ns_mode: ConfigNsMode::Off,
            gated_lufs_enabled: true,
            ignore_messages: false,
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
    pub per_user_prefs: HashMap<String, SavedUserPrefs>,
    #[serde(default)]
    pub local_comments: HashMap<String, String>,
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
            per_user_prefs: HashMap::new(),
            local_comments: HashMap::new(),
        }
    }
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
                Ok(parsed) => return parsed,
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
}

fn default_true() -> bool {
    true
}
fn default_aec_delay() -> i32 {
    40
}
fn default_vad_thresh() -> f32 {
    0.35
}
fn default_hangover_ms() -> u32 {
    420
}
fn default_bitrate() -> i32 {
    40_000
}
fn default_target_lufs() -> f32 {
    -20.0
}
fn default_auto_level_floor() -> f32 {
    -24.0
}
fn default_auto_level_ceiling() -> f32 {
    -16.0
}
fn default_auto_level_max_boost() -> f32 {
    12.0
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
fn default_one() -> f32 {
    1.0
}
fn default_reconnect_secs() -> u64 {
    3
}
fn default_port() -> u16 {
    64738
}
fn default_username() -> String {
    "mumble-lite".to_owned()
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
        assert_eq!(decoded.audio.tx_ns_level, ConfigTxNsLevel::Moderate18dB);
        assert_eq!(decoded.audio.auto_level_floor_lufs, -24.0);
        assert_eq!(decoded.audio.auto_level_ceiling_lufs, -16.0);
        assert_eq!(decoded.audio.auto_level_max_boost_db, 12.0);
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
    fn legacy_enable_ns_maps_to_tx_ns_level_cleanly() {
        let legacy_off = r#"
[audio]
enable_ns = false
"#;
        let cfg_off: AppConfig = toml::from_str(legacy_off).unwrap();
        let tx_off = cfg_off.audio.to_tx_config();
        assert!(!tx_off.enable_ns);
        assert_eq!(tx_off.ns_level, TxNsLevel::Off);

        let legacy_on = r#"
[audio]
enable_ns = true
"#;
        let cfg_on: AppConfig = toml::from_str(legacy_on).unwrap();
        let tx_on = cfg_on.audio.to_tx_config();
        assert!(tx_on.enable_ns);
        assert_eq!(tx_on.ns_level, TxNsLevel::Moderate18dB);

        let mut custom = AppConfig::default();
        custom.audio.tx_ns_level = ConfigTxNsLevel::Aggressive21dB;
        custom.audio.rx_auto_level_enabled = false;
        let serialized = toml::to_string_pretty(&custom).unwrap();
        let roundtrip: AppConfig = toml::from_str(&serialized).unwrap();
        assert_eq!(roundtrip.audio.tx_ns_level, ConfigTxNsLevel::Aggressive21dB);
        assert!(!roundtrip.audio.rx_auto_level_enabled);
        assert!(!roundtrip.audio.to_auto_level_config().enabled);
    }
}
