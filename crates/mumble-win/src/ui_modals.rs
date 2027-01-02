use std::collections::{BTreeMap, HashMap, HashSet};
use std::net::IpAddr;
use std::sync::Arc;

use mumble_core::cert::inspect_client_identity;
use mumble_core::{
    AclRuleView, AclView, AppConfig, AudioDeviceList, AudioDiagnosticsSnapshot, AudioSettings,
    BanView, ChannelView, ChatImage, ConfigComfortAmbience, ConfigDeEsserMode,
    ConfigDeepFilterStrength, ConfigOpusEnhanceMode, ConfigRxEqPreset, ConfigSpatialSeatMode,
    ConfigSpatialStrength, ConfigTransmitMode, ConfigTseDevice, ConfigTxRedundancyMode,
    ConfigVoiceprintMode, ConnectionStatus, CueKind, DecodedAvatar, ExtractedRichImage,
    NetworkSettings, PttKeyBind, RichBlockKind, RichLink, SavedServer, ShortcutsConfig,
    TofuPrompt, TofuReason, TransportKind, TseBackendStatus, TtsSettings, UiLanguage, UiSettings,
    UiSnapshot, UiTheme, UserRxNsOverride, UserSpatialSeatOverride, UserStatsView, UserView,
    WhisperConfig, WhisperTargetMode, expand_rich_editor_images, extract_inline_chat_images,
    extract_rich_editor_images, html_has_complex_markup_for_editor, html_to_rich_markdown,
    normalize_acl_group_target, parse_mumble_url, parse_rich_markdown_blocks,
    rich_markdown_to_mumble_html, sanitize_tse_chunk_frames, strip_html_basic,
};
use slint::{ComponentHandle, ModelRc, Rgba8Pixel, SharedPixelBuffer, SharedString, VecModel};

use crate::app_ui::sync_model_rc;
use crate::i18n::{format_ping_badge, is_zh, tr};
use crate::{
    AclRuleModel, AppWindow, BanEntryModel, BookmarkRowModel, ContextActionRowModel, CueRowModel,
    KnownCertModel, PendingChatImageModel, RegisteredUserModel, RichBlockModel, RichImageModel,
    RichLinkModel,
};

pub const USER_VOL_CHOICES: &[(f32, &str)] = &[
    (0.5, "50%"),
    (0.75, "75%"),
    (1.0, "100%"),
    (1.25, "125%"),
    (1.5, "150%"),
    (2.0, "200%"),
];

pub const USER_NS_LABELS: &[&str] = &["Follow Global", "Off", "AI Denoise"];
const USER_NS_LABELS_ZH: &[&str] = &["跟随全局", "关", "AI 降噪"];

pub const TX_NS_CHOICES: &[(ConfigDeepFilterStrength, &str)] = &[
    (ConfigDeepFilterStrength::Off, "Off"),
    (ConfigDeepFilterStrength::Light12dB, "Light (12 dB)"),
    (ConfigDeepFilterStrength::Balanced18dB, "Balanced (18 dB)"),
    (ConfigDeepFilterStrength::Strong30dB, "Strong (30 dB)"),
    (ConfigDeepFilterStrength::Max, "Max"),
];
const NS_ZH: &[&str] = &["关", "轻度 (12 dB)", "均衡 (18 dB)", "强力 (30 dB)", "最大"];

pub const RX_NS_CHOICES: &[(ConfigDeepFilterStrength, &str)] = TX_NS_CHOICES;

pub const TX_MODE_LABELS: &[&str] = &["Push-to-Talk", "Voice Activity", "Continuous"];
const TX_MODE_ZH: &[&str] = &["按键说话", "自由麦", "连续发送"];

pub const VP_MODE_LABELS: &[&str] = &[
    "Off",
    "CAM++ Voiceprint Gate",
    "VoxLock (Recommended)",
    "VoxLock + CAM++ Hybrid",
];
const VP_MODE_ZH: &[&str] = &[
    "关闭",
    "CAM++ 声纹门控",
    "VoxLock 因果提取（推荐）",
    "VoxLock + CAM++ 联合模式",
];

pub const TSE_DEVICE_CHOICES: &[(ConfigTseDevice, &str)] = &[
    (ConfigTseDevice::Auto, "Auto (DirectML / CPU)"),
    (ConfigTseDevice::CpuInt8, "CPU (INT8)"),
    (ConfigTseDevice::DirectMlFp16, "GPU DirectML (FP16)"),
];
const TSE_DEVICE_ZH: &[&str] = &[
    "自动（DirectML / CPU）",
    "CPU（INT8 轻量）",
    "GPU DirectML（FP16）",
];

pub const TSE_CHUNK_CHOICES: &[(u8, &str)] = &[
    (3, "24 ms (Low Latency)"),
    (5, "40 ms (Balanced)"),
    (8, "64 ms (Stable)"),
];
const TSE_CHUNK_ZH: &[&str] = &["24 ms（低延迟）", "40 ms（均衡推荐）", "64 ms（稳健抗抖动）"];

pub fn tse_device_from_idx(idx: i32) -> ConfigTseDevice {
    let i = idx.clamp(0, (TSE_DEVICE_CHOICES.len() - 1) as i32) as usize;
    TSE_DEVICE_CHOICES[i].0
}

pub fn tse_device_to_idx(d: ConfigTseDevice) -> i32 {
    TSE_DEVICE_CHOICES
        .iter()
        .position(|(v, _)| *v == d)
        .unwrap_or(0) as i32
}

pub fn tse_chunk_from_idx(idx: i32) -> u8 {
    let i = idx.clamp(0, (TSE_CHUNK_CHOICES.len() - 1) as i32) as usize;
    TSE_CHUNK_CHOICES[i].0
}

pub fn tse_chunk_to_idx(frames: u8) -> i32 {
    let s = sanitize_tse_chunk_frames(frames);
    TSE_CHUNK_CHOICES
        .iter()
        .position(|(v, _)| *v == s)
        .unwrap_or(1) as i32
}

pub const PTT_KEY_CHOICES: &[(PttKeyBind, &str)] = &[
    (PttKeyBind::RightCtrl, "Right Ctrl"),
    (PttKeyBind::CustomVk(0xA2), "Left Ctrl"),
    (PttKeyBind::RightAlt, "Right Alt"),
    (PttKeyBind::LeftAlt, "Left Alt"),
    (PttKeyBind::CustomVk(0xA0), "Left Shift"),
    (PttKeyBind::CustomVk(0xA1), "Right Shift"),
    (PttKeyBind::CapsLock, "Caps Lock"),
    (PttKeyBind::KeyV, "V"),
    (PttKeyBind::KeyB, "B"),
    (PttKeyBind::CustomVk(0x20), "Space"),
    (PttKeyBind::CustomVk(0xC0), "`"),
    (PttKeyBind::CustomVk(0x09), "Tab"),
    (PttKeyBind::F1, "F1"),
    (PttKeyBind::F2, "F2"),
    (PttKeyBind::F3, "F3"),
    (PttKeyBind::F4, "F4"),
    (PttKeyBind::CustomVk(0x74), "F5"),
    (PttKeyBind::CustomVk(0x75), "F6"),
    (PttKeyBind::CustomVk(0x76), "F7"),
    (PttKeyBind::CustomVk(0x77), "F8"),
    (PttKeyBind::CustomVk(0x78), "F9"),
    (PttKeyBind::CustomVk(0x79), "F10"),
    (PttKeyBind::CustomVk(0x7A), "F11"),
    (PttKeyBind::CustomVk(0x7B), "F12"),
    (PttKeyBind::CustomVk(0x04), "Mouse 3"),
    (PttKeyBind::MouseX1, "Mouse 4"),
    (PttKeyBind::MouseX2, "Mouse 5"),
    (PttKeyBind::CustomVk(0x2D), "Insert"),
    (PttKeyBind::CustomVk(0x2E), "Delete"),
    (PttKeyBind::CustomVk(0x24), "Home"),
    (PttKeyBind::CustomVk(0x23), "End"),
    (PttKeyBind::CustomVk(0x13), "Pause"),
    (PttKeyBind::CustomVk(0x91), "Scroll Lock"),
    (PttKeyBind::CustomVk(0x60), "Numpad 0"),
    (PttKeyBind::CustomVk(0x61), "Numpad 1"),
    (PttKeyBind::CustomVk(0x62), "Numpad 2"),
    (PttKeyBind::CustomVk(0x63), "Numpad 3"),
    (PttKeyBind::CustomVk(0x64), "Numpad 4"),
    (PttKeyBind::CustomVk(0x65), "Numpad 5"),
    (PttKeyBind::CustomVk(0x66), "Numpad 6"),
    (PttKeyBind::CustomVk(0x67), "Numpad 7"),
    (PttKeyBind::CustomVk(0x68), "Numpad 8"),
    (PttKeyBind::CustomVk(0x69), "Numpad 9"),
];

pub const SHORTCUT_KEY_CHOICES: &[(Option<PttKeyBind>, &str)] = &[
    (None, "Disabled"),
    (Some(PttKeyBind::RightCtrl), "Right Ctrl"),
    (Some(PttKeyBind::CustomVk(0xA2)), "Left Ctrl"),
    (Some(PttKeyBind::RightAlt), "Right Alt"),
    (Some(PttKeyBind::LeftAlt), "Left Alt"),
    (Some(PttKeyBind::CustomVk(0xA0)), "Left Shift"),
    (Some(PttKeyBind::CustomVk(0xA1)), "Right Shift"),
    (Some(PttKeyBind::CapsLock), "Caps Lock"),
    (Some(PttKeyBind::KeyV), "V"),
    (Some(PttKeyBind::KeyB), "B"),
    (Some(PttKeyBind::CustomVk(0x20)), "Space"),
    (Some(PttKeyBind::CustomVk(0xC0)), "`"),
    (Some(PttKeyBind::CustomVk(0x09)), "Tab"),
    (Some(PttKeyBind::F1), "F1"),
    (Some(PttKeyBind::F2), "F2"),
    (Some(PttKeyBind::F3), "F3"),
    (Some(PttKeyBind::F4), "F4"),
    (Some(PttKeyBind::CustomVk(0x74)), "F5"),
    (Some(PttKeyBind::CustomVk(0x75)), "F6"),
    (Some(PttKeyBind::CustomVk(0x76)), "F7"),
    (Some(PttKeyBind::CustomVk(0x77)), "F8"),
    (Some(PttKeyBind::CustomVk(0x78)), "F9"),
    (Some(PttKeyBind::CustomVk(0x79)), "F10"),
    (Some(PttKeyBind::CustomVk(0x7A)), "F11"),
    (Some(PttKeyBind::CustomVk(0x7B)), "F12"),
    (Some(PttKeyBind::CustomVk(0x04)), "Mouse 3"),
    (Some(PttKeyBind::MouseX1), "Mouse 4"),
    (Some(PttKeyBind::MouseX2), "Mouse 5"),
    (Some(PttKeyBind::CustomVk(0x2D)), "Insert"),
    (Some(PttKeyBind::CustomVk(0x2E)), "Delete"),
    (Some(PttKeyBind::CustomVk(0x24)), "Home"),
    (Some(PttKeyBind::CustomVk(0x23)), "End"),
    (Some(PttKeyBind::CustomVk(0x13)), "Pause"),
    (Some(PttKeyBind::CustomVk(0x91)), "Scroll Lock"),
    (Some(PttKeyBind::CustomVk(0x60)), "Numpad 0"),
    (Some(PttKeyBind::CustomVk(0x61)), "Numpad 1"),
    (Some(PttKeyBind::CustomVk(0x62)), "Numpad 2"),
    (Some(PttKeyBind::CustomVk(0x63)), "Numpad 3"),
    (Some(PttKeyBind::CustomVk(0x64)), "Numpad 4"),
    (Some(PttKeyBind::CustomVk(0x65)), "Numpad 5"),
    (Some(PttKeyBind::CustomVk(0x66)), "Numpad 6"),
    (Some(PttKeyBind::CustomVk(0x67)), "Numpad 7"),
    (Some(PttKeyBind::CustomVk(0x68)), "Numpad 8"),
    (Some(PttKeyBind::CustomVk(0x69)), "Numpad 9"),
];

#[derive(Debug, Clone, Default)]
pub struct SettingsModalChoices {
    pub ptt_choices: Vec<PttKeyBind>,
    pub shortcut_choices: Vec<Option<PttKeyBind>>,
    pub whisper_channel_ids: Vec<Option<u32>>,
}

pub const TX_REDUNDANCY_CHOICES: &[(ConfigTxRedundancyMode, &str)] = &[
    (ConfigTxRedundancyMode::Off, "Off"),
    (ConfigTxRedundancyMode::AutoAdaptive, "Auto"),
    (ConfigTxRedundancyMode::AlwaysOn, "Always On"),
];
const TX_REDUNDANCY_ZH: &[&str] = &["关", "自动", "始终开启"];

pub const LUFS_SPEED_CHOICES: &[(u8, &str)] = &[
    (0, "Slow"),
    (1, "Balanced"),
    (2, "Fast"),
];
const LUFS_SPEED_ZH: &[&str] = &["慢", "均衡", "快"];

pub const DEESSER_CHOICES: &[(ConfigDeEsserMode, &str)] = &[
    (ConfigDeEsserMode::Off, "Off"),
    (ConfigDeEsserMode::Gentle, "Gentle"),
    (ConfigDeEsserMode::Strong, "Strong"),
];
const DEESSER_ZH: &[&str] = &["关", "轻柔", "强力"];

pub const RX_EQ_CHOICES: &[(ConfigRxEqPreset, &str)] = &[
    (ConfigRxEqPreset::Flat, "Flat"),
    (ConfigRxEqPreset::VoiceClarity, "Voice Clarity"),
    (ConfigRxEqPreset::WarmSoft, "Warm"),
];
const RX_EQ_ZH: &[&str] = &["平直", "人声清晰", "柔和温暖"];

pub const OPUS_ENHANCE_CHOICES: &[(ConfigOpusEnhanceMode, &str)] = &[
    (ConfigOpusEnhanceMode::Off, "Off"),
    (ConfigOpusEnhanceMode::DeepPlc, "Deep PLC"),
    (ConfigOpusEnhanceMode::Lace, "Deep PLC + LACE"),
    (ConfigOpusEnhanceMode::NoLace, "Deep PLC + NoLACE"),
];
const OPUS_ENHANCE_ZH: &[&str] = &["关", "Deep PLC", "Deep PLC + LACE", "Deep PLC + NoLACE"];

pub const COMFORT_CHOICES: &[(ConfigComfortAmbience, &str)] = &[
    (ConfigComfortAmbience::Off, "Off"),
    (ConfigComfortAmbience::Subtle, "Pink Noise"),
    (ConfigComfortAmbience::RoomCozy, "Room"),
];
const COMFORT_ZH: &[&str] = &["关", "粉噪", "微房间"];

pub const SPATIAL_MODE_CHOICES: &[(ConfigSpatialSeatMode, &str)] = &[
    (ConfigSpatialSeatMode::SmartRoundTable, "Round Table"),
    (ConfigSpatialSeatMode::ChannelFixed, "Fixed Seats"),
    (ConfigSpatialSeatMode::CenterOnly, "Center"),
];
const SPATIAL_MODE_ZH: &[&str] = &["智能圆桌", "固定座位", "居中外化"];

pub const SPATIAL_STRENGTH_CHOICES: &[(ConfigSpatialStrength, &str)] = &[
    (ConfigSpatialStrength::Subtle, "Subtle"),
    (ConfigSpatialStrength::Balanced, "Balanced"),
    (ConfigSpatialStrength::Deep, "Deep"),
];
const SPATIAL_STRENGTH_ZH: &[&str] = &["轻柔", "均衡", "明显"];

pub const SPATIAL_COOLDOWN_CHOICES: &[(u32, &str)] = &[
    (15, "15 s"),
    (45, "45 s"),
    (90, "90 s"),
    (0, "Keep"),
];
const SPATIAL_COOLDOWN_ZH: &[&str] = &["15 秒", "45 秒", "90 秒", "同频道保留"];

pub const USER_SPATIAL_SEAT_CHOICES: &[(UserSpatialSeatOverride, &str)] = &[
    (UserSpatialSeatOverride::Auto, "Auto"),
    (UserSpatialSeatOverride::Center, "Center (0°)"),
    (UserSpatialSeatOverride::FrontLeft, "Front Left"),
    (UserSpatialSeatOverride::FrontRight, "Front Right"),
    (UserSpatialSeatOverride::OuterLeft, "Side Left"),
    (UserSpatialSeatOverride::OuterRight, "Side Right"),
];
const USER_SPATIAL_SEAT_ZH: &[&str] = &["自动", "居中 (0°)", "左前", "右前", "左外侧", "右外侧"];

const WH_MODE_EN: &[&str] = &["Channel Tree", "User Sessions"];
const WH_MODE_ZH: &[&str] = &["频道树", "指定成员"];

pub fn cue_label(kind: CueKind, zh: bool) -> &'static str {
    match kind {
        CueKind::MuteOn => tr(zh, "麦克风静音", "Mute on"),
        CueKind::MuteOff => tr(zh, "解除麦克风静音", "Mute off"),
        CueKind::DeafOn => tr(zh, "开启拒听", "Deafen on"),
        CueKind::DeafOff => tr(zh, "关闭拒听", "Deafen off"),
        CueKind::PttOn => tr(zh, "按键说话按下", "PTT press"),
        CueKind::PttOff => tr(zh, "按键说话松开", "PTT release"),
        CueKind::Connected => tr(zh, "已连接服务器", "Connected"),
        CueKind::Disconnected => tr(zh, "已断开服务器", "Disconnected"),
        CueKind::UserJoin => tr(zh, "成员进入频道", "User joined"),
        CueKind::UserLeave => tr(zh, "成员离开频道", "User left"),
        CueKind::TextMessage => tr(zh, "收到消息", "Text message"),
        CueKind::RecordingStart => tr(zh, "开始录音", "Recording started"),
        CueKind::RecordingStop => tr(zh, "停止录音", "Recording stopped"),
    }
}

pub fn build_cue_rows(custom_paths: &BTreeMap<String, String>, zh: bool) -> Vec<CueRowModel> {
    CueKind::ALL
        .iter()
        .enumerate()
        .map(|(idx, &kind)| {
            let key = kind.config_key();
            let path_opt = custom_paths
                .get(key)
                .map(String::as_str)
                .filter(|s| !s.trim().is_empty());
            let (is_custom, source_label) = match path_opt {
                Some(p) => {
                    let fname = std::path::Path::new(p)
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or(p);
                    (true, fname.to_owned())
                }
                None => (false, tr(zh, "内置", "Built-in").to_owned()),
            };
            CueRowModel {
                index: idx as i32,
                key: SharedString::from(key),
                label: SharedString::from(cue_label(kind, zh)),
                source_label: SharedString::from(source_label),
                is_custom,
            }
        })
        .collect()
}

pub fn sync_cue_rows(app: &AppWindow, custom_paths: &BTreeMap<String, String>, zh: bool) {
    sync_model_rc(
        &app.get_set_cue_rows(),
        build_cue_rows(custom_paths, zh),
        |m| app.set_set_cue_rows(m),
    );
}

fn sync_choice_pair<T>(
    current_opts: &ModelRc<SharedString>,
    set_opts: impl FnOnce(ModelRc<SharedString>),
    set_val: impl FnOnce(SharedString),
    idx: i32,
    en_choices: &[(T, &str)],
    zh_labels: &[&str],
    zh: bool,
) {
    let opts: Vec<SharedString> = if zh {
        zh_labels.iter().map(|s| SharedString::from(*s)).collect()
    } else {
        en_choices
            .iter()
            .map(|(_, s)| SharedString::from(*s))
            .collect()
    };
    let safe_i = (idx.max(0) as usize).min(opts.len().saturating_sub(1));
    let val = opts.get(safe_i).cloned().unwrap_or_default();
    sync_model_rc(current_opts, opts, set_opts);
    set_val(val);
}

fn sync_label_pair(
    current_opts: &ModelRc<SharedString>,
    set_opts: impl FnOnce(ModelRc<SharedString>),
    set_val: impl FnOnce(SharedString),
    idx: i32,
    en_labels: &[&str],
    zh_labels: &[&str],
    zh: bool,
) {
    let src = if zh { zh_labels } else { en_labels };
    let opts: Vec<SharedString> = src.iter().map(|s| SharedString::from(*s)).collect();
    let safe_i = (idx.max(0) as usize).min(opts.len().saturating_sub(1));
    let val = opts.get(safe_i).cloned().unwrap_or_default();
    sync_model_rc(current_opts, opts, set_opts);
    set_val(val);
}

pub fn sync_settings_choice_labels(
    app: &AppWindow,
    choices: &SettingsModalChoices,
    zh: bool,
) {
    sync_label_pair(
        &app.get_set_tx_modes(),
        |m| app.set_set_tx_modes(m),
        |v| app.set_set_tx_val(v),
        app.get_set_tx_idx(),
        TX_MODE_LABELS,
        TX_MODE_ZH,
        zh,
    );
    sync_label_pair(
        &app.get_set_vp_mode_options(),
        |m| app.set_set_vp_mode_options(m),
        |v| app.set_set_vp_mode_val(v),
        app.get_set_vp_mode_idx(),
        VP_MODE_LABELS,
        VP_MODE_ZH,
        zh,
    );
    sync_choice_pair(
        &app.get_set_tse_device_options(),
        |m| app.set_set_tse_device_options(m),
        |v| app.set_set_tse_device_val(v),
        app.get_set_tse_device_idx(),
        TSE_DEVICE_CHOICES,
        TSE_DEVICE_ZH,
        zh,
    );
    sync_choice_pair(
        &app.get_set_tse_chunk_options(),
        |m| app.set_set_tse_chunk_options(m),
        |v| app.set_set_tse_chunk_val(v),
        app.get_set_tse_chunk_idx(),
        TSE_CHUNK_CHOICES,
        TSE_CHUNK_ZH,
        zh,
    );
    sync_choice_pair(
        &app.get_set_tx_redundancy_options(),
        |m| app.set_set_tx_redundancy_options(m),
        |v| app.set_set_tx_redundancy_val(v),
        app.get_set_tx_redundancy_idx(),
        TX_REDUNDANCY_CHOICES,
        TX_REDUNDANCY_ZH,
        zh,
    );
    sync_choice_pair(
        &app.get_set_tx_ns_options(),
        |m| app.set_set_tx_ns_options(m),
        |v| app.set_set_tx_ns_val(v),
        app.get_set_tx_ns_idx(),
        TX_NS_CHOICES,
        NS_ZH,
        zh,
    );
    sync_choice_pair(
        &app.get_set_rx_ns_options(),
        |m| app.set_set_rx_ns_options(m),
        |v| app.set_set_rx_ns_val(v),
        app.get_set_rx_ns_idx(),
        RX_NS_CHOICES,
        NS_ZH,
        zh,
    );
    sync_choice_pair(
        &app.get_set_lufs_speed_options(),
        |m| app.set_set_lufs_speed_options(m),
        |v| app.set_set_lufs_speed_val(v),
        app.get_set_lufs_speed_idx(),
        LUFS_SPEED_CHOICES,
        LUFS_SPEED_ZH,
        zh,
    );
    sync_choice_pair(
        &app.get_set_deesser_options(),
        |m| app.set_set_deesser_options(m),
        |v| app.set_set_deesser_val(v),
        app.get_set_deesser_idx(),
        DEESSER_CHOICES,
        DEESSER_ZH,
        zh,
    );
    sync_choice_pair(
        &app.get_set_eq_options(),
        |m| app.set_set_eq_options(m),
        |v| app.set_set_eq_val(v),
        app.get_set_eq_idx(),
        RX_EQ_CHOICES,
        RX_EQ_ZH,
        zh,
    );
    sync_choice_pair(
        &app.get_set_opus_enhance_options(),
        |m| app.set_set_opus_enhance_options(m),
        |v| app.set_set_opus_enhance_val(v),
        app.get_set_opus_enhance_idx(),
        OPUS_ENHANCE_CHOICES,
        OPUS_ENHANCE_ZH,
        zh,
    );
    sync_choice_pair(
        &app.get_set_spatial_mode_options(),
        |m| app.set_set_spatial_mode_options(m),
        |v| app.set_set_spatial_mode_val(v),
        app.get_set_spatial_mode_idx(),
        SPATIAL_MODE_CHOICES,
        SPATIAL_MODE_ZH,
        zh,
    );
    sync_choice_pair(
        &app.get_set_spatial_strength_options(),
        |m| app.set_set_spatial_strength_options(m),
        |v| app.set_set_spatial_strength_val(v),
        app.get_set_spatial_strength_idx(),
        SPATIAL_STRENGTH_CHOICES,
        SPATIAL_STRENGTH_ZH,
        zh,
    );
    sync_choice_pair(
        &app.get_set_spatial_cooldown_options(),
        |m| app.set_set_spatial_cooldown_options(m),
        |v| app.set_set_spatial_cooldown_val(v),
        app.get_set_spatial_cooldown_idx(),
        SPATIAL_COOLDOWN_CHOICES,
        SPATIAL_COOLDOWN_ZH,
        zh,
    );
    sync_choice_pair(
        &app.get_set_comfort_ambience_options(),
        |m| app.set_set_comfort_ambience_options(m),
        |v| app.set_set_comfort_ambience_val(v),
        app.get_set_comfort_ambience_idx(),
        COMFORT_CHOICES,
        COMFORT_ZH,
        zh,
    );
    sync_label_pair(
        &app.get_set_wh_mode_options(),
        |m| app.set_set_wh_mode_options(m),
        |v| app.set_set_wh_mode_val(v),
        app.get_set_wh_mode_idx(),
        WH_MODE_EN,
        WH_MODE_ZH,
        zh,
    );

    let sc_names: Vec<SharedString> = choices
        .shortcut_choices
        .iter()
        .map(|slot| match slot {
            None => SharedString::from(tr(zh, "禁用", "Disabled")),
            Some(bind) => SharedString::from(ptt_key_label(*bind)),
        })
        .collect();
    sync_model_rc(&app.get_shortcut_key_names(), sc_names.clone(), |m| {
        app.set_shortcut_key_names(m)
    });
    let sync_sc_val = |idx: i32, setter: &dyn Fn(SharedString)| {
        let i = (idx.max(0) as usize).min(sc_names.len().saturating_sub(1));
        if let Some(v) = sc_names.get(i) {
            setter(v.clone());
        }
    };
    sync_sc_val(app.get_set_hk_mute_idx(), &|v| app.set_set_hk_mute_val(v));
    sync_sc_val(app.get_set_hk_deaf_idx(), &|v| app.set_set_hk_deaf_val(v));
    sync_sc_val(app.get_set_hk_whisper_idx(), &|v| {
        app.set_set_hk_whisper_val(v)
    });
    sync_sc_val(app.get_set_hk_ptm_idx(), &|v| app.set_set_hk_ptm_val(v));
    sync_sc_val(app.get_set_hk_rec_idx(), &|v| app.set_set_hk_rec_val(v));
}

pub fn sync_troubleshooting_summary(
    app: &AppWindow,
    diag: &AudioDiagnosticsSnapshot,
    audio_active: bool,
    snap: &UiSnapshot,
    zh: bool,
) {
    let conn = match &snap.status {
        ConnectionStatus::Connected { .. } => {
            let tr_str = match snap.transport {
                TransportKind::Udp => "UDP",
                TransportKind::TcpTunnel => "TCP",
                TransportKind::None => "--",
            };
            let rtt = snap
                .udp_rtt_ms
                .map_or_else(|| "--".to_owned(), |ms| format!("{ms} ms"));
            if zh {
                format!("已连接（{tr_str} · {rtt}）")
            } else {
                format!("Connected ({tr_str} · {rtt})")
            }
        }
        ConnectionStatus::Connecting { .. } => tr(zh, "连接中", "Connecting").to_owned(),
        ConnectionStatus::Error(_) => tr(zh, "连接异常", "Connection error").to_owned(),
        ConnectionStatus::Disconnected => tr(zh, "未连接", "Disconnected").to_owned(),
    };
    let line1 = if audio_active {
        let cap_hz = diag.capture_sample_rate / 1000;
        let play_hz = diag.playback_sample_rate / 1000;
        if zh {
            format!(
                "采集：{cap_hz} kHz / {} 声道 · 播放：{play_hz} kHz / {} 声道 · {conn}",
                diag.capture_channels, diag.playback_channels
            )
        } else {
            format!(
                "Capture: {cap_hz} kHz / {} ch · Playback: {play_hz} kHz / {} ch · {conn}",
                diag.capture_channels, diag.playback_channels
            )
        }
    } else if zh {
        format!("音频待机（点击下方“试麦”或“回环试听”检测）· {conn}")
    } else {
        format!("Audio standby (use Mic Test or Loopback below) · {conn}")
    };

    let xruns = diag.capture_xruns + diag.playback_xruns;
    let warn = diag.capture_silent_alert || matches!(snap.status, ConnectionStatus::Error(_));
    let line2 = if diag.capture_silent_alert {
        if zh {
            format!(
                "检测到连续 {} ms 麦克风无声，请检查系统权限或物理静音开关",
                diag.capture_silent_ms
            )
        } else {
            format!(
                "Mic silent for {} ms — check OS privacy permission or hardware mute",
                diag.capture_silent_ms
            )
        }
    } else if audio_active {
        if zh {
            format!(
                "输入 {:.0} dBFS · 欠载/溢出 {}/{} · 丢包 {:.1}%",
                diag.input_rms_db, diag.playback_xruns, diag.capture_xruns, snap.packet_loss_pct
            )
        } else {
            format!(
                "Input {:.0} dBFS · XRuns {}/{} · Loss {:.1}%",
                diag.input_rms_db, diag.playback_xruns, diag.capture_xruns, snap.packet_loss_pct
            )
        }
    } else if xruns > 0 {
        if zh {
            format!("累计欠载/溢出 {}/{}", diag.playback_xruns, diag.capture_xruns)
        } else {
            format!("XRuns {}/{}", diag.playback_xruns, diag.capture_xruns)
        }
    } else if zh {
        format!(
            "输入设备 {} 个 · 输出设备 {} 个",
            snap.devices.inputs.len(),
            snap.devices.outputs.len()
        )
    } else {
        format!(
            "{} input(s) · {} output(s) detected",
            snap.devices.inputs.len(),
            snap.devices.outputs.len()
        )
    };

    if app.get_set_diag_line_1().as_str() != line1 {
        app.set_set_diag_line_1(line1.into());
    }
    if app.get_set_diag_line_2().as_str() != line2 {
        app.set_set_diag_line_2(line2.into());
    }
    if app.get_set_diag_warn() != warn {
        app.set_set_diag_warn(warn);
    }
}

pub fn sync_tse_inventory_ui(
    app: &AppWindow,
    cfg_dir: &std::path::Path,
    device: ConfigTseDevice,
    zh: bool,
) -> crate::tse_assets::TseAssetInventory {
    let inv = crate::tse_assets::inspect_tse_inventory(cfg_dir);
    app.set_set_vp_has_ref_wav(inv.ref_wav_installed);
    app.set_set_tse_assets_ready(inv.is_ready_for_device(device));

    let rt_str = if inv.runtime_installed {
        tr(zh, "运行库已就绪", "Runtime ready")
    } else {
        tr(zh, "缺少运行库 (~12 MB)", "Runtime missing (~12 MB)")
    };
    let models_str = match (inv.int8_installed, inv.fp16_installed) {
        (true, true) => tr(zh, "模型：INT8 + FP16 均已就绪", "Models: INT8 + FP16 ready"),
        (true, false) => tr(zh, "模型：已安装 CPU INT8", "Models: CPU INT8 ready"),
        (false, true) => tr(zh, "模型：已安装 GPU FP16", "Models: GPU FP16 ready"),
        (false, false) => {
            if inv.recommended_pack_is_fp16(device) {
                tr(
                    zh,
                    "缺少模型（推荐 FP16 约 48 MB）",
                    "Models missing (FP16 ~48 MB recommended)",
                )
            } else {
                tr(
                    zh,
                    "缺少模型（推荐 INT8 约 74 MB）",
                    "Models missing (INT8 ~74 MB recommended)",
                )
            }
        }
    };
    let dml_str = if inv.directml_supported {
        tr(zh, "DirectML GPU 可用", "DirectML GPU available")
    } else {
        tr(zh, "未检测到 DirectML（使用 CPU）", "DirectML unavailable (CPU)")
    };
    let need_hint = if !inv.is_ready_for_device(device) {
        if inv.recommended_pack_is_fp16(device) {
            if zh {
                "；当前配置建议补全 FP16 包（约 60 MB）"
            } else {
                "; download FP16 pack (~60 MB)"
            }
        } else if zh {
            "；当前配置建议补全 INT8 包（约 86 MB）"
        } else {
            "; download INT8 pack (~86 MB)"
        }
    } else {
        ""
    };
    let summary = format!("{rt_str} · {models_str} · {dml_str}{need_hint}");
    app.set_set_tse_assets_summary(summary.into());
    let backend_tag = match device {
        ConfigTseDevice::CpuInt8 => "CPU INT8",
        ConfigTseDevice::DirectMlFp16 => "DirectML FP16",
        ConfigTseDevice::Auto => {
            if inv.recommended_pack_is_fp16(device) {
                "DirectML FP16"
            } else {
                "CPU INT8"
            }
        }
    };
    let status_tag = if inv.is_ready_for_device(device) {
        tr(zh, "已就绪", "Ready")
    } else {
        tr(zh, "缺少组件", "Setup needed")
    };
    app.set_set_tse_compact_summary(format!("{backend_tag} · {status_tag}").into());
    inv
}

pub fn format_tse_runtime_status(
    diag: &AudioDiagnosticsSnapshot,
    audio_active: bool,
    zh: bool,
) -> String {
    if !audio_active {
        return tr(
            zh,
            "待机（通话或试麦时加载）",
            "Idle (loads during call or mic test)",
        )
        .to_owned();
    }
    match TseBackendStatus::from_u8(diag.tse_status) {
        TseBackendStatus::Off => tr(zh, "未启用", "Off").to_owned(),
        TseBackendStatus::MissingAssets => tr(
            zh,
            "缺少运行库或模型（已回退常规降噪）",
            "Missing assets (using DeepFilterNet)",
        )
        .to_owned(),
        TseBackendStatus::MissingReference => tr(
            zh,
            "缺少 3s 参考音频（请重新录制声纹样本）",
            "Missing 3 s reference audio (re-enroll voice sample)",
        )
        .to_owned(),
        TseBackendStatus::Loading => tr(
            zh,
            "正在后台加载 VoxLock 模型…",
            "Loading VoxLock model…",
        )
        .to_owned(),
        TseBackendStatus::ActiveCpu | TseBackendStatus::ActiveDirectMl => {
            let backend = if TseBackendStatus::from_u8(diag.tse_status)
                == TseBackendStatus::ActiveDirectMl
            {
                "GPU DirectML (FP16)"
            } else {
                "CPU (INT8)"
            };
            let rtf = diag.tse_rtf_x1000 as f32 / 1000.0;
            let lat = diag.tse_latency_ms;
            if diag.tse_overruns > 0 {
                if zh {
                    format!(
                        "{backend} · RTF {rtf:.2}x · 延迟 {lat} ms · 过载 {}",
                        diag.tse_overruns
                    )
                } else {
                    format!(
                        "{backend} · RTF {rtf:.2}x · {lat} ms · overruns {}",
                        diag.tse_overruns
                    )
                }
            } else if zh {
                format!("{backend} · RTF {rtf:.2}x · 延迟 {lat} ms")
            } else {
                format!("{backend} · RTF {rtf:.2}x · {lat} ms")
            }
        }
        TseBackendStatus::Failed => tr(
            zh,
            "加载失败（已回退常规降噪）",
            "Load failed (using DeepFilterNet)",
        )
        .to_owned(),
    }
}

pub struct MicMonitorCache {
    pub audio_active: Option<bool>,
    pub rms_norm: f32,
    pub db_int: Option<i32>,
    pub vad_prob: f32,
    pub gate_reason: i32,
    pub vp_score: f32,
    pub enrolling: Option<bool>,
    pub enroll_pct: f32,
    pub tse_key: Option<(bool, u8, u32, u16, u64, bool)>,
}

impl Default for MicMonitorCache {
    fn default() -> Self {
        Self {
            audio_active: None,
            rms_norm: -1.0,
            db_int: None,
            vad_prob: -1.0,
            gate_reason: -1,
            vp_score: -2.0,
            enrolling: None,
            enroll_pct: -1.0,
            tse_key: None,
        }
    }
}

pub fn sync_mic_monitor_cached(
    app: &AppWindow,
    diag: &AudioDiagnosticsSnapshot,
    audio_active: bool,
    cache: &mut MicMonitorCache,
) {
    if cache.audio_active != Some(audio_active) {
        cache.audio_active = Some(audio_active);
        app.set_set_live_audio_active(audio_active);
    }
    if audio_active {
        let db = diag.tx_gate_rms_db.clamp(-80.0, 0.0);
        let raw_norm = if db <= -54.0 {
            0.0
        } else {
            ((db + 60.0) / 60.0).clamp(0.0, 1.0)
        };
        let norm = (raw_norm * 50.0).round() / 50.0;
        if (cache.rms_norm - norm).abs() >= 0.01 {
            cache.rms_norm = norm;
            app.set_set_live_rms_norm(norm);
        }
        let db_int = if db <= -79.0 {
            i32::MIN
        } else {
            db.round() as i32
        };
        if cache.db_int != Some(db_int) {
            cache.db_int = Some(db_int);
            let rms_text = if db_int == i32::MIN {
                "-∞ dB".to_owned()
            } else {
                format!("{db_int} dB")
            };
            app.set_set_live_rms_text(rms_text.into());
        }
        let vad_prob = (diag.vad_probability.clamp(0.0, 1.0) * 100.0).round() / 100.0;
        if (cache.vad_prob - vad_prob).abs() >= 0.005 {
            cache.vad_prob = vad_prob;
            app.set_set_live_vad_prob(vad_prob);
        }
        let gate_reason = i32::from(diag.vad_gate_reason);
        if cache.gate_reason != gate_reason {
            cache.gate_reason = gate_reason;
            app.set_set_live_gate_reason(gate_reason);
        }
        let vp_score = if diag.voiceprint_score < 0.0 {
            -1.0
        } else {
            (diag.voiceprint_score.clamp(0.0, 1.0) * 100.0).round() / 100.0
        };
        if (cache.vp_score - vp_score).abs() >= 0.005 {
            cache.vp_score = vp_score;
            app.set_set_live_vp_score(vp_score);
        }
    } else {
        if cache.rms_norm != 0.0 {
            cache.rms_norm = 0.0;
            app.set_set_live_rms_norm(0.0);
        }
        if cache.db_int != Some(i32::MIN) {
            cache.db_int = Some(i32::MIN);
            app.set_set_live_rms_text("-∞ dB".into());
        }
        if cache.vad_prob != 0.0 {
            cache.vad_prob = 0.0;
            app.set_set_live_vad_prob(0.0);
        }
        if cache.gate_reason != 0 {
            cache.gate_reason = 0;
            app.set_set_live_gate_reason(0);
        }
        if cache.vp_score != -1.0 {
            cache.vp_score = -1.0;
            app.set_set_live_vp_score(-1.0);
        }
    }
    if cache.enrolling != Some(diag.voiceprint_enrolling) {
        cache.enrolling = Some(diag.voiceprint_enrolling);
        app.set_set_vp_enrolling(diag.voiceprint_enrolling);
    }
    let enroll_pct = f32::from(diag.voiceprint_enroll_progress);
    if (cache.enroll_pct - enroll_pct).abs() >= 0.5 {
        cache.enroll_pct = enroll_pct;
        app.set_set_vp_enroll_pct(enroll_pct);
    }
    let zh = app.global::<crate::I18n>().get_zh();
    let tse_key = (
        audio_active,
        diag.tse_status,
        diag.tse_rtf_x1000,
        diag.tse_latency_ms,
        diag.tse_overruns,
        zh,
    );
    if cache.tse_key != Some(tse_key) {
        cache.tse_key = Some(tse_key);
        app.set_set_tse_runtime_status(format_tse_runtime_status(diag, audio_active, zh).into());
    }
}

pub fn sync_mic_monitor(app: &AppWindow, diag: &AudioDiagnosticsSnapshot, audio_active: bool) {
    let mut cache = MicMonitorCache::default();
    sync_mic_monitor_cached(app, diag, audio_active, &mut cache);
}

pub fn decoded_avatar_to_slint(av: &DecodedAvatar) -> slint::Image {
    if av.width == 0 || av.height == 0 || av.rgba.len() != (av.width * av.height * 4) as usize {
        return slint::Image::default();
    }
    let buf = SharedPixelBuffer::<Rgba8Pixel>::clone_from_slice(&av.rgba, av.width, av.height);
    slint::Image::from_rgba8(buf)
}

pub fn chat_image_to_slint(img: &ChatImage) -> slint::Image {
    if img.width == 0
        || img.height == 0
        || img.rgba.len() != (img.width * img.height * 4) as usize
    {
        return slint::Image::default();
    }
    let buf = SharedPixelBuffer::<Rgba8Pixel>::clone_from_slice(&img.rgba, img.width, img.height);
    slint::Image::from_rgba8(buf)
}

pub fn name_initial(name: &str) -> SharedString {
    match name.trim().chars().next() {
        Some(ch) => SharedString::from(ch.to_uppercase().collect::<String>()),
        None => SharedString::from("?"),
    }
}

pub fn rich_links_vec(links: &[RichLink]) -> Vec<RichLinkModel> {
    links
        .iter()
        .map(|l| RichLinkModel {
            label: SharedString::from(l.label.as_str()),
            url: SharedString::from(l.url.as_str()),
        })
        .collect()
}

pub fn rich_links_to_model(links: &[RichLink]) -> ModelRc<RichLinkModel> {
    if links.is_empty() {
        return ModelRc::default();
    }
    ModelRc::new(VecModel::from(rich_links_vec(links)))
}

pub fn rich_images_vec(
    images: &[Arc<ChatImage>],
    avatar_cache: &mut HashMap<String, slint::Image>,
) -> Vec<RichImageModel> {
    images
        .iter()
        .map(|img| {
            let key = format!("richimg:{}", img.id);
            let slint_img = avatar_cache
                .entry(key)
                .or_insert_with(|| chat_image_to_slint(img))
                .clone();
            RichImageModel {
                image_id: SharedString::from(img.id.to_string()),
                img: slint_img,
                width_px: img.width as i32,
                height_px: img.height as i32,
                dims_label: SharedString::from(format!(
                    "{}×{} · {} KB",
                    img.orig_width,
                    img.orig_height,
                    img.raw_bytes.len().div_ceil(1024)
                )),
            }
        })
        .collect()
}

pub fn rich_images_to_model(
    images: &[Arc<ChatImage>],
    avatar_cache: &mut HashMap<String, slint::Image>,
) -> ModelRc<RichImageModel> {
    if images.is_empty() {
        return ModelRc::default();
    }
    ModelRc::new(VecModel::from(rich_images_vec(images, avatar_cache)))
}

pub fn build_rich_block_models(
    html_or_plain: &str,
    local_note: Option<&str>,
    images: &[Arc<ChatImage>],
    avatar_cache: &mut HashMap<String, slint::Image>,
) -> Vec<RichBlockModel> {
    parse_rich_markdown_blocks(html_or_plain, local_note, images.len())
        .into_iter()
        .map(|blk| {
            let kind = match blk.kind {
                RichBlockKind::Heading => 0,
                RichBlockKind::Quote => 1,
                RichBlockKind::Code => 2,
                RichBlockKind::ListItem => 3,
                RichBlockKind::Paragraph => 4,
                RichBlockKind::Rule => 5,
                RichBlockKind::Link => 6,
                RichBlockKind::Image => 7,
                RichBlockKind::MediaLink => 8,
                RichBlockKind::OrderedListItem => 9,
                RichBlockKind::TaskItem => 10,
            };
            let styled = match blk.kind {
                RichBlockKind::Heading
                | RichBlockKind::Quote
                | RichBlockKind::ListItem
                | RichBlockKind::OrderedListItem
                | RichBlockKind::TaskItem
                | RichBlockKind::Paragraph => {
                    let raw_md = blk.inline_md.as_deref().unwrap_or(&blk.text);
                    let md_owned;
                    let md = if blk.kind == RichBlockKind::Heading && !raw_md.contains("**") {
                        md_owned = format!("**{raw_md}**");
                        md_owned.as_str()
                    } else {
                        raw_md
                    };
                    slint::StyledText::from_markdown(md)
                        .unwrap_or_else(|_| slint::StyledText::from_plain_text(&blk.text))
                }
                RichBlockKind::Code
                | RichBlockKind::Rule
                | RichBlockKind::Link
                | RichBlockKind::Image
                | RichBlockKind::MediaLink => slint::StyledText::default(),
            };
            if blk.kind == RichBlockKind::Image
                && let Some(idx) = blk.image_index
                && let Some(img) = images.get(idx)
            {
                let key = format!("richimg:{}", img.id);
                let slint_img = avatar_cache
                    .entry(key)
                    .or_insert_with(|| chat_image_to_slint(img))
                    .clone();
                RichBlockModel {
                    kind,
                    text: SharedString::from(blk.text),
                    styled,
                    url: SharedString::from(blk.url.unwrap_or_default()),
                    heading_level: blk.heading_level as i32,
                    list_index: blk.list_index as i32,
                    task_checked: blk.task_checked,
                    has_inline_link: blk.has_inline_link,
                    has_image: true,
                    img: slint_img,
                    img_w: img.width as i32,
                    img_h: img.height as i32,
                    image_index: idx as i32,
                }
            } else {
                RichBlockModel {
                    kind,
                    text: SharedString::from(blk.text),
                    styled,
                    url: SharedString::from(blk.url.unwrap_or_default()),
                    heading_level: blk.heading_level as i32,
                    list_index: blk.list_index as i32,
                    task_checked: blk.task_checked,
                    has_inline_link: blk.has_inline_link,
                    has_image: false,
                    img: slint::Image::default(),
                    img_w: 0,
                    img_h: 0,
                    image_index: -1,
                }
            }
        })
        .collect()
}

pub fn parse_tokens_csv(raw: &str) -> Vec<String> {
    raw.split([',', ';'])
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .collect()
}

pub fn parse_channel_path(raw: &str) -> Vec<String> {
    raw.split(['/', '\\'])
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .collect()
}

pub type ParsedConnectTarget = (String, u16, String, Option<String>, Vec<String>);

pub fn parse_connect_inputs(
    host_or_url: &str,
    port_raw: &str,
    user_raw: &str,
    pass_raw: &str,
    channel_raw: &str,
) -> Result<ParsedConnectTarget, String> {
    let trimmed_host = host_or_url.trim();
    if let Some(parsed) = parse_mumble_url(trimmed_host) {
        let user = parsed
            .username
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| user_raw.trim().to_owned());
        if user.is_empty() {
            return Err("Username cannot be empty".to_owned());
        }
        let pass = parsed.password.or_else(|| {
            let p = pass_raw.trim();
            (!p.is_empty()).then(|| p.to_owned())
        });
        let ch = if parsed.channel_path.is_empty() {
            parse_channel_path(channel_raw)
        } else {
            parsed.channel_path
        };
        return Ok((parsed.host, parsed.port, user, pass, ch));
    }

    if trimmed_host.is_empty() {
        return Err("Host cannot be empty".to_owned());
    }
    let port = port_raw
        .trim()
        .parse::<u16>()
        .map_err(|_| "Port must be a valid integer (1-65535)".to_owned())?;
    if port == 0 {
        return Err("Port must be > 0".to_owned());
    }
    let user = user_raw.trim();
    if user.is_empty() {
        return Err("Username cannot be empty".to_owned());
    }
    let pass = {
        let p = pass_raw.trim();
        (!p.is_empty()).then(|| p.to_owned())
    };
    Ok((
        trimmed_host.to_owned(),
        port,
        user.to_owned(),
        pass,
        parse_channel_path(channel_raw),
    ))
}

pub fn parse_ban_inputs(
    name_raw: &str,
    addr_raw: &str,
    mask_raw: &str,
    reason_raw: &str,
    mins_raw: &str,
) -> Result<BanView, String> {
    let addr: IpAddr = addr_raw
        .trim()
        .parse()
        .map_err(|_| "Invalid IPv4 or IPv6 address".to_owned())?;
    let max_bits = match addr {
        IpAddr::V4(_) => 32,
        IpAddr::V6(_) => 128,
    };
    let mask = mask_raw
        .trim()
        .parse::<u32>()
        .unwrap_or(max_bits)
        .clamp(1, max_bits);
    let mins = mins_raw.trim().parse::<u32>().unwrap_or(0);
    Ok(BanView {
        address: addr.to_string(),
        mask,
        name: name_raw.trim().to_owned(),
        hash: String::new(),
        reason: reason_raw.trim().to_owned(),
        start: String::new(),
        raw_start: String::new(),
        duration: mins.saturating_mul(60),
    })
}

pub fn child_channel_ids(snap: &UiSnapshot, parent_id: u32) -> Vec<u32> {
    let mut children: Vec<&ChannelView> = snap
        .channels
        .values()
        .filter(|c| c.parent == Some(parent_id) && c.id != parent_id)
        .collect();
    children.sort_by(|a, b| a.position.cmp(&b.position).then_with(|| a.name.cmp(&b.name)));
    children.into_iter().map(|c| c.id).collect()
}

pub fn ordered_channels(snap: &UiSnapshot) -> Vec<&ChannelView> {
    let mut children_by_parent: HashMap<u32, Vec<&ChannelView>> =
        HashMap::with_capacity(snap.channels.len());
    for ch in snap.channels.values() {
        if let Some(pid) = ch.parent
            && pid != ch.id
        {
            children_by_parent.entry(pid).or_default().push(ch);
        }
    }
    for bucket in children_by_parent.values_mut() {
        bucket.sort_by(|a, b| a.position.cmp(&b.position).then_with(|| a.name.cmp(&b.name)));
    }

    fn dfs<'a>(
        snap: &'a UiSnapshot,
        children_by_parent: &HashMap<u32, Vec<&'a ChannelView>>,
        cid: u32,
        seen: &mut HashSet<u32>,
        out: &mut Vec<&'a ChannelView>,
    ) {
        if !seen.insert(cid) {
            return;
        }
        if let Some(ch) = snap.channels.get(&cid) {
            out.push(ch);
            if let Some(children) = children_by_parent.get(&cid) {
                for child in children {
                    dfs(snap, children_by_parent, child.id, seen, out);
                }
            }
        }
    }

    let mut seen = HashSet::with_capacity(snap.channels.len());
    let mut out = Vec::with_capacity(snap.channels.len());
    if snap.channels.contains_key(&0) {
        dfs(snap, &children_by_parent, 0, &mut seen, &mut out);
    }
    let mut rest: Vec<u32> = snap
        .channels
        .keys()
        .copied()
        .filter(|id| !seen.contains(id))
        .collect();
    rest.sort_unstable();
    for id in rest {
        dfs(snap, &children_by_parent, id, &mut seen, &mut out);
    }
    out
}

pub fn sync_bookmarks_model(
    app: &AppWindow,
    cfg: &AppConfig,
    snap: &UiSnapshot,
    selected: Option<usize>,
) {
    let zh = is_zh(cfg.ui.language);
    let models: Vec<BookmarkRowModel> = cfg
        .servers
        .iter()
        .enumerate()
        .map(|(i, srv)| {
            let key = format!("{}:{}", srv.host, srv.port);
            let (ping_text, ping_ok) = format_ping_badge(zh, snap.server_pings.get(&key));
            BookmarkRowModel {
                name: SharedString::from(srv.name.as_str()),
                host_port: SharedString::from(key),
                username: SharedString::from(srv.username.as_str()),
                ping_text: SharedString::from(ping_text),
                ping_ok,
                selected: selected == Some(i),
            }
        })
        .collect();
    sync_model_rc(&app.get_bookmarks(), models, |m| app.set_bookmarks(m));
}

pub fn fill_connect_fields_from_bookmark(app: &AppWindow, srv: &SavedServer) {
    app.set_conn_name(srv.name.clone().into());
    app.set_server_host(srv.host.clone().into());
    app.set_server_port(srv.port.to_string().into());
    app.set_server_user(srv.username.clone().into());
    app.set_server_pass(srv.password.clone().unwrap_or_default().into());
    app.set_server_tokens(srv.tokens.join(", ").into());
    app.set_server_channel(srv.channel.clone().into());
    app.set_conn_auto_connect(srv.auto_connect);
}

pub fn open_connect_modal(app: &AppWindow, cfg: &AppConfig, snap: &UiSnapshot) {
    let idx = (!cfg.servers.is_empty()).then_some(0);
    sync_bookmarks_model(app, cfg, snap, idx);
    if let Some(first) = cfg.servers.first() {
        fill_connect_fields_from_bookmark(app, first);
    } else {
        app.set_conn_name("".into());
        app.set_server_host(cfg.last_host.clone().into());
        app.set_server_port(cfg.last_port.to_string().into());
        app.set_server_user(cfg.last_username.clone().into());
        app.set_server_pass("".into());
        app.set_server_tokens("".into());
        app.set_server_channel("".into());
        app.set_conn_auto_connect(false);
    }
    app.set_connect_error("".into());
    app.invoke_dismiss_overlays();
    app.set_active_modal("connect".into());
}

pub fn ptt_key_label(bind: PttKeyBind) -> String {
    if let Some((_, lbl)) = PTT_KEY_CHOICES.iter().find(|(b, _)| *b == bind) {
        return (*lbl).to_owned();
    }
    if let Some((_, lbl)) = SHORTCUT_KEY_CHOICES
        .iter()
        .find(|(b, _)| *b == Some(bind))
    {
        return (*lbl).to_owned();
    }
    bind.label()
}

pub fn apply_captured_ptt_bind(
    app: &AppWindow,
    choices: &mut SettingsModalChoices,
    bind: PttKeyBind,
) {
    let idx = if let Some(pos) = choices.ptt_choices.iter().position(|b| *b == bind) {
        pos
    } else {
        choices.ptt_choices.push(bind);
        let names: Vec<SharedString> = choices
            .ptt_choices
            .iter()
            .map(|b| SharedString::from(ptt_key_label(*b)))
            .collect();
        sync_model_rc(&app.get_set_ptt_options(), names, |m| {
            app.set_set_ptt_options(m)
        });
        choices.ptt_choices.len() - 1
    };
    app.set_set_ptt_idx(idx as i32);
    app.set_set_ptt_val(SharedString::from(ptt_key_label(bind)));
    app.set_set_ptt_capturing(false);
    app.set_set_hotkey_capture_slot(-1);
}

pub fn apply_captured_shortcut_bind(
    app: &AppWindow,
    choices: &mut SettingsModalChoices,
    slot: i32,
    bind: PttKeyBind,
    zh: bool,
) {
    let target = Some(bind);
    let idx = if let Some(pos) = choices.shortcut_choices.iter().position(|b| *b == target) {
        pos
    } else {
        choices.shortcut_choices.push(target);
        let names: Vec<SharedString> = choices
            .shortcut_choices
            .iter()
            .map(|s| match s {
                None => SharedString::from(tr(zh, "禁用", "Disabled")),
                Some(b) => SharedString::from(ptt_key_label(*b)),
            })
            .collect();
        sync_model_rc(&app.get_shortcut_key_names(), names, |m| {
            app.set_shortcut_key_names(m)
        });
        choices.shortcut_choices.len() - 1
    };
    let label = SharedString::from(ptt_key_label(bind));
    match slot {
        1 => {
            app.set_set_hk_mute_idx(idx as i32);
            app.set_set_hk_mute_val(label);
        }
        2 => {
            app.set_set_hk_deaf_idx(idx as i32);
            app.set_set_hk_deaf_val(label);
        }
        3 => {
            app.set_set_hk_whisper_idx(idx as i32);
            app.set_set_hk_whisper_val(label);
        }
        4 => {
            app.set_set_hk_ptm_idx(idx as i32);
            app.set_set_hk_ptm_val(label);
        }
        5 => {
            app.set_set_hk_rec_idx(idx as i32);
            app.set_set_hk_rec_val(label);
        }
        _ => {}
    }
    app.set_set_ptt_capturing(false);
    app.set_set_hotkey_capture_slot(-1);
}

pub fn ptt_bind_from_slint_key_text(text: &str) -> Option<PttKeyBind> {
    use slint::platform::Key;
    let mut chars = text.chars();
    let ch = chars.next()?;
    if chars.next().is_some() {
        return None;
    }
    if ch == char::from(Key::Escape) {
        return None;
    }
    if ch == char::from(Key::Backspace) {
        return Some(PttKeyBind::CustomVk(0x08));
    }
    if ch == char::from(Key::Tab) {
        return Some(PttKeyBind::CustomVk(0x09));
    }
    if ch == char::from(Key::Return) {
        return Some(PttKeyBind::CustomVk(0x0D));
    }
    if ch == char::from(Key::Insert) {
        return Some(PttKeyBind::CustomVk(0x2D));
    }
    if ch == char::from(Key::Delete) {
        return Some(PttKeyBind::CustomVk(0x2E));
    }
    if ch == char::from(Key::Home) {
        return Some(PttKeyBind::CustomVk(0x24));
    }
    if ch == char::from(Key::End) {
        return Some(PttKeyBind::CustomVk(0x23));
    }
    if ch == char::from(Key::PageUp) {
        return Some(PttKeyBind::CustomVk(0x21));
    }
    if ch == char::from(Key::PageDown) {
        return Some(PttKeyBind::CustomVk(0x22));
    }
    if ch == char::from(Key::LeftArrow) {
        return Some(PttKeyBind::CustomVk(0x25));
    }
    if ch == char::from(Key::UpArrow) {
        return Some(PttKeyBind::CustomVk(0x26));
    }
    if ch == char::from(Key::RightArrow) {
        return Some(PttKeyBind::CustomVk(0x27));
    }
    if ch == char::from(Key::DownArrow) {
        return Some(PttKeyBind::CustomVk(0x28));
    }
    if ch == char::from(Key::Pause) {
        return Some(PttKeyBind::CustomVk(0x13));
    }
    if ch == char::from(Key::ScrollLock) {
        return Some(PttKeyBind::CustomVk(0x91));
    }
    if ch == char::from(Key::F1) {
        return Some(PttKeyBind::F1);
    }
    if ch == char::from(Key::F2) {
        return Some(PttKeyBind::F2);
    }
    if ch == char::from(Key::F3) {
        return Some(PttKeyBind::F3);
    }
    if ch == char::from(Key::F4) {
        return Some(PttKeyBind::F4);
    }
    if ch == char::from(Key::F5) {
        return Some(PttKeyBind::CustomVk(0x74));
    }
    if ch == char::from(Key::F6) {
        return Some(PttKeyBind::CustomVk(0x75));
    }
    if ch == char::from(Key::F7) {
        return Some(PttKeyBind::CustomVk(0x76));
    }
    if ch == char::from(Key::F8) {
        return Some(PttKeyBind::CustomVk(0x77));
    }
    if ch == char::from(Key::F9) {
        return Some(PttKeyBind::CustomVk(0x78));
    }
    if ch == char::from(Key::F10) {
        return Some(PttKeyBind::CustomVk(0x79));
    }
    if ch == char::from(Key::F11) {
        return Some(PttKeyBind::CustomVk(0x7A));
    }
    if ch == char::from(Key::F12) {
        return Some(PttKeyBind::CustomVk(0x7B));
    }
    if ch == char::from(Key::CapsLock) {
        return Some(PttKeyBind::CapsLock);
    }
    if ch == char::from(Key::Control) {
        return Some(PttKeyBind::CustomVk(0xA2));
    }
    if ch == char::from(Key::ControlR) {
        return Some(PttKeyBind::RightCtrl);
    }
    if ch == char::from(Key::Alt) {
        return Some(PttKeyBind::LeftAlt);
    }
    if ch == char::from(Key::AltGr) {
        return Some(PttKeyBind::RightAlt);
    }
    if ch == char::from(Key::Shift) {
        return Some(PttKeyBind::CustomVk(0xA0));
    }
    if ch == char::from(Key::ShiftR) {
        return Some(PttKeyBind::CustomVk(0xA1));
    }
    match ch.to_ascii_uppercase() {
        'V' => Some(PttKeyBind::KeyV),
        'B' => Some(PttKeyBind::KeyB),
        c @ 'A'..='Z' => Some(PttKeyBind::CustomVk(c as u16)),
        c @ '0'..='9' => Some(PttKeyBind::CustomVk(c as u16)),
        ' ' => Some(PttKeyBind::CustomVk(0x20)),
        '\t' => Some(PttKeyBind::CustomVk(0x09)),
        ';' => Some(PttKeyBind::CustomVk(0xBA)),
        '=' => Some(PttKeyBind::CustomVk(0xBB)),
        ',' => Some(PttKeyBind::CustomVk(0xBC)),
        '-' => Some(PttKeyBind::CustomVk(0xBD)),
        '.' => Some(PttKeyBind::CustomVk(0xBE)),
        '/' => Some(PttKeyBind::CustomVk(0xBF)),
        '`' => Some(PttKeyBind::CustomVk(0xC0)),
        '[' => Some(PttKeyBind::CustomVk(0xDB)),
        '\\' => Some(PttKeyBind::CustomVk(0xDC)),
        ']' => Some(PttKeyBind::CustomVk(0xDD)),
        '\'' => Some(PttKeyBind::CustomVk(0xDE)),
        _ => None,
    }
}

pub fn hotkey_idx_from_bind(bind: Option<PttKeyBind>) -> usize {
    SHORTCUT_KEY_CHOICES
        .iter()
        .position(|(b, _)| *b == bind)
        .unwrap_or(0)
}

pub fn bind_from_hotkey_idx(idx: i32) -> Option<PttKeyBind> {
    let i = idx.clamp(0, (SHORTCUT_KEY_CHOICES.len() - 1) as i32) as usize;
    SHORTCUT_KEY_CHOICES[i].0
}

pub fn sync_settings_device_models(
    app: &AppWindow,
    devices: &AudioDeviceList,
    cfg: &AppConfig,
    preserve_selection: bool,
) {
    let zh = app.global::<crate::I18n>().get_zh();
    let default_lbl = tr(zh, "系统默认", "System Default");
    let mut in_names = vec![SharedString::from(default_lbl)];
    for d in &devices.inputs {
        in_names.push(SharedString::from(d.name.as_str()));
    }
    let cfg_in_idx = cfg
        .audio
        .input_device_id
        .as_ref()
        .and_then(|sel| devices.inputs.iter().position(|d| &d.id == sel || &d.name == sel))
        .map(|i| i + 1)
        .unwrap_or(0);
    let in_idx = if preserve_selection {
        let cur_idx = app.get_set_in_idx();
        let cur_val = app.get_set_in_val();
        if cur_idx == 0 {
            0
        } else {
            in_names
                .iter()
                .position(|n| n == &cur_val)
                .unwrap_or(cfg_in_idx)
        }
    } else {
        cfg_in_idx
    };
    let in_val = in_names.get(in_idx).cloned().unwrap_or_default();
    sync_model_rc(&app.get_set_in_devices(), in_names, |m| {
        app.set_set_in_devices(m)
    });
    app.set_set_in_idx(in_idx as i32);
    app.set_set_in_val(in_val);

    let mut out_names = vec![SharedString::from(default_lbl)];
    for d in &devices.outputs {
        out_names.push(SharedString::from(d.name.as_str()));
    }
    let cfg_out_idx = cfg
        .audio
        .output_device_id
        .as_ref()
        .and_then(|sel| devices.outputs.iter().position(|d| &d.id == sel || &d.name == sel))
        .map(|i| i + 1)
        .unwrap_or(0);
    let out_idx = if preserve_selection {
        let cur_idx = app.get_set_out_idx();
        let cur_val = app.get_set_out_val();
        if cur_idx == 0 {
            0
        } else {
            out_names
                .iter()
                .position(|n| n == &cur_val)
                .unwrap_or(cfg_out_idx)
        }
    } else {
        cfg_out_idx
    };
    let out_val = out_names.get(out_idx).cloned().unwrap_or_default();
    sync_model_rc(&app.get_set_out_devices(), out_names, |m| {
        app.set_set_out_devices(m)
    });
    app.set_set_out_idx(out_idx as i32);
    app.set_set_out_val(out_val);

    sync_known_certs_model(app, cfg);
}

pub fn sync_known_certs_model(app: &AppWindow, cfg: &AppConfig) {
    let models: Vec<KnownCertModel> = cfg
        .known_certs
        .iter()
        .map(|(k, v)| {
            let short = if v.sha256_hex.len() > 24 {
                format!("{}...", &v.sha256_hex[..24])
            } else {
                v.sha256_hex.clone()
            };
            KnownCertModel {
                key: SharedString::from(k.as_str()),
                sha256_short: SharedString::from(short),
                issuer: SharedString::from(v.issuer.as_deref().unwrap_or("")),
            }
        })
        .collect();
    sync_model_rc(&app.get_known_certs(), models, |m| app.set_known_certs(m));
}

pub fn sync_settings_channel_list(
    app: &AppWindow,
    snap: &UiSnapshot,
    choices: &mut SettingsModalChoices,
) {
    let cur_idx = app.get_set_wh_ch_idx().max(0) as usize;
    let prev_ch_id = choices.whisper_channel_ids.get(cur_idx).copied().flatten();
    let chans = ordered_channels(snap);
    let whisper_channel_ids: Vec<Option<u32>> = chans.iter().map(|c| Some(c.id)).collect();
    let ch_names: Vec<SharedString> = chans
        .iter()
        .map(|c| SharedString::from(format!("{} (#{})", c.name, c.id)))
        .collect();
    let next_idx = prev_ch_id
        .and_then(|cid| chans.iter().position(|c| c.id == cid))
        .unwrap_or(0);
    let next_val = ch_names.get(next_idx).cloned().unwrap_or_default();
    sync_model_rc(&app.get_whisper_channel_names(), ch_names, |m| {
        app.set_whisper_channel_names(m)
    });
    app.set_set_wh_ch_idx(next_idx as i32);
    app.set_set_wh_ch_val(next_val);
    choices.whisper_channel_ids = whisper_channel_ids;
}

pub fn sync_settings_server_limits(
    app: &AppWindow,
    cfg: &AppConfig,
    snap: &UiSnapshot,
    zh: bool,
    preserve_edited_bitrate: bool,
) {
    let max_bw = snap.server_info.as_ref().and_then(|s| s.max_bandwidth_bps);
    let force_tcp = if app.get_active_modal() == "settings" {
        app.get_set_force_tcp()
    } else {
        cfg.network.force_tcp
    };
    let (min_bps, max_bps) = mumble_core::mumble_bitrate_bounds(max_bw, force_tcp);
    let min_kbps = (min_bps / 1000) as f32;
    let max_kbps = (max_bps / 1000) as f32;
    app.set_set_bitrate_min_kbps(min_kbps);
    app.set_set_bitrate_max_kbps(max_kbps);

    let edited = app.get_set_bitrate_edited();
    if !preserve_edited_bitrate || !edited {
        let clamped_kbps = (cfg.audio.opus_bitrate_bps.clamp(min_bps, max_bps) / 1000) as f32;
        app.set_set_bitrate_kbps(clamped_kbps);
        if !preserve_edited_bitrate {
            app.set_set_bitrate_edited(false);
        }
    } else {
        let cur = app.get_set_bitrate_kbps();
        app.set_set_bitrate_kbps(cur.clamp(min_kbps, max_kbps));
    }

    let br_hint = if let Some(bw) = max_bw.filter(|&b| b > 0) {
        let bw_kbps = bw / 1000;
        let min_k = min_bps / 1000;
        let max_k = max_bps / 1000;
        if !app.get_set_bitrate_edited() && cfg.audio.opus_bitrate_bps > max_bps {
            let orig_k = cfg.audio.opus_bitrate_bps / 1000;
            if zh {
                format!("服务器带宽上限 {bw_kbps} kbps · 可用音频码率 {min_k}–{max_k} kbps（已按上限限制，原目标 {orig_k} kbps）")
            } else {
                format!("Server max bandwidth {bw_kbps} kbps · usable audio {min_k}–{max_k} kbps (capped from {orig_k} kbps)")
            }
        } else if zh {
            format!("服务器带宽上限 {bw_kbps} kbps · 当前可用音频码率 {min_k}–{max_k} kbps（已扣协议开销）")
        } else {
            format!("Server max bandwidth {bw_kbps} kbps · usable audio {min_k}–{max_k} kbps (after protocol overhead)")
        }
    } else {
        let min_k = min_bps / 1000;
        let max_k = max_bps / 1000;
        if zh {
            format!("Mumble 20 ms 帧可用范围：{min_k}–{max_k} kbps（连接服务器后自动按服务器上限约束）")
        } else {
            format!("Mumble 20 ms range: {min_k}–{max_k} kbps (auto-capped to server limit when connected)")
        }
    };
    app.set_set_bitrate_hint(br_hint.into());

    let avatar_hint = match snap
        .server_info
        .as_ref()
        .and_then(|s| s.max_image_message_length)
    {
        Some(n) if n > 0 => {
            let kb = n.div_ceil(1024);
            if zh {
                format!("按当前服务器上限自动压缩至 ≤ {kb} KB，用于频道名牌。")
            } else {
                format!("Auto-resized to server limit (≤ {kb} KB) for nameplate.")
            }
        }
        Some(_) => {
            if zh {
                "当前服务器不限图片大小，自动优化至 ≤ 512 KB，用于频道名牌。".to_owned()
            } else {
                "Server has no image size limit; auto-optimized to ≤ 512 KB.".to_owned()
            }
        }
        None => {
            if zh {
                "未连接服务器，默认压缩至 ≤ 128 KB（连接后按服务器上限适配）。".to_owned()
            } else {
                "Offline default: ≤ 128 KB (auto-adapts to server limit on connect).".to_owned()
            }
        }
    };
    app.set_set_avatar_limit_hint(avatar_hint.into());
}

pub fn open_settings_modal(
    app: &AppWindow,
    cfg: &AppConfig,
    devices: &AudioDeviceList,
    snap: &UiSnapshot,
    cfg_dir: &std::path::Path,
) -> SettingsModalChoices {
    let zh = app.global::<crate::I18n>().get_zh();
    app.set_set_tab(0);
    app.set_set_mic_advanced(false);
    app.set_set_rx_advanced(false);
    app.set_set_cues_custom_expanded(false);
    app.set_cert_status("".into());
    app.set_cert_status_error(false);
    app.set_set_avatar_error("".into());
    app.set_set_cue_error("".into());
    app.set_settings_vol_dragging(false);
    app.set_set_ptt_capturing(false);
    app.set_set_hotkey_capture_slot(-1);
    app.set_set_force_tcp(cfg.network.force_tcp);

    if let Some(summary) = inspect_client_identity(cfg_dir) {
        app.set_cert_path(summary.cert_path.into());
        app.set_cert_sha1(summary.sha1_hex.into());
        app.set_cert_sha256(summary.sha256_hex.into());
    }

    let mut ptt_choices: Vec<PttKeyBind> = PTT_KEY_CHOICES.iter().map(|(b, _)| *b).collect();
    let mut ptt_names: Vec<SharedString> = PTT_KEY_CHOICES
        .iter()
        .map(|(_, l)| SharedString::from(*l))
        .collect();
    if !ptt_choices.contains(&cfg.audio.ptt_key) {
        ptt_choices.push(cfg.audio.ptt_key);
        ptt_names.push(SharedString::from(ptt_key_label(cfg.audio.ptt_key)));
    }
    sync_model_rc(&app.get_set_ptt_options(), ptt_names.clone(), |m| {
        app.set_set_ptt_options(m)
    });

    let mut shortcut_choices: Vec<Option<PttKeyBind>> =
        SHORTCUT_KEY_CHOICES.iter().map(|(b, _)| *b).collect();
    let mut sc_names: Vec<SharedString> = SHORTCUT_KEY_CHOICES
        .iter()
        .enumerate()
        .map(|(i, (_, l))| {
            if i == 0 && zh {
                SharedString::from("禁用")
            } else {
                SharedString::from(*l)
            }
        })
        .collect();
    for slot in [
        cfg.shortcuts.toggle_mute,
        cfg.shortcuts.toggle_deaf,
        cfg.shortcuts.whisper,
        cfg.shortcuts.push_to_mute,
        cfg.shortcuts.toggle_record,
    ] {
        if let Some(bind) = slot
            && !shortcut_choices.contains(&Some(bind))
        {
            shortcut_choices.push(Some(bind));
            sc_names.push(SharedString::from(ptt_key_label(bind)));
        }
    }
    sync_model_rc(&app.get_shortcut_key_names(), sc_names.clone(), |m| {
        app.set_shortcut_key_names(m)
    });

    sync_settings_device_models(app, devices, cfg, false);

    let tx_idx = match cfg.audio.transmit_mode {
        ConfigTransmitMode::PushToTalk => 0,
        ConfigTransmitMode::Vad => 1,
        ConfigTransmitMode::Continuous => 2,
    };
    app.set_set_tx_idx(tx_idx);

    let ptt_idx = ptt_choices
        .iter()
        .position(|b| *b == cfg.audio.ptt_key)
        .unwrap_or(0);
    app.set_set_ptt_idx(ptt_idx as i32);
    app.set_set_ptt_val(ptt_names[ptt_idx].clone());

    app.set_set_preset_notice("".into());
    app.set_set_applied_notice("".into());
    app.set_set_vad_thresh_pct((cfg.audio.vad_threshold.clamp(0.10, 0.90) * 100.0).round());
    app.set_set_vad_min_db(cfg.audio.vad_min_db.clamp(-60.0, -15.0).round());
    app.set_set_vad_hangover_ms(cfg.audio.vad_hangover_ms.clamp(100, 1500) as f32);
    app.set_set_vad_preroll_ms(cfg.audio.vad_preroll_ms.min(150) as f32);
    app.set_set_aec_delay_ms(cfg.audio.aec_initial_delay_ms.clamp(0, 200) as f32);

    let has_vp = cfg
        .audio
        .speaker_profile
        .as_ref()
        .is_some_and(mumble_core::ConfigSpeakerVoiceprint::is_valid);
    let legacy_vp = cfg
        .audio
        .speaker_profile
        .as_ref()
        .is_some_and(mumble_core::ConfigSpeakerVoiceprint::is_legacy);
    app.set_set_vp_has_profile(has_vp);
    app.set_set_vp_legacy(legacy_vp);
    app.set_set_vp_frames(if has_vp {
        cfg.audio
            .speaker_profile
            .as_ref()
            .map_or(0, |p| p.sample_frames as i32)
    } else {
        0
    });
    let vp_mode_idx = match cfg.audio.effective_voiceprint_mode() {
        ConfigVoiceprintMode::CausalTse if cfg.audio.tse_campp_guard => 3,
        ConfigVoiceprintMode::CausalTse => 2,
        ConfigVoiceprintMode::Gate if has_vp => 1,
        _ => 0,
    };
    app.set_set_vp_mode_idx(vp_mode_idx);
    app.set_set_vp_enabled(vp_mode_idx != 0);
    app.set_set_vp_thresh_pct(
        (cfg.audio.voiceprint_threshold.clamp(
            mumble_core::VOICEPRINT_MIN_THRESHOLD,
            mumble_core::VOICEPRINT_MAX_THRESHOLD,
        ) * 100.0)
            .round(),
    );
    app.set_set_tse_campp_guard(cfg.audio.tse_campp_guard);
    app.set_set_tse_device_idx(tse_device_to_idx(cfg.audio.tse_device));
    app.set_set_tse_chunk_idx(tse_chunk_to_idx(cfg.audio.tse_chunk_frames));
    app.set_set_tse_mirror_url(cfg.audio.tse_custom_mirror_url.clone().into());
    if !app.get_set_tse_downloading() {
        app.set_set_tse_download_pct(0.0);
        app.set_set_tse_download_status("".into());
        app.set_set_tse_download_error("".into());
    }
    sync_tse_inventory_ui(app, cfg_dir, cfg.audio.tse_device, zh);

    app.set_set_bitrate_edited(false);
    sync_settings_server_limits(app, cfg, snap, zh, false);

    let tr_idx = TX_REDUNDANCY_CHOICES
        .iter()
        .position(|(m, _)| *m == cfg.audio.tx_redundancy_mode)
        .unwrap_or(1);
    app.set_set_tx_redundancy_idx(tr_idx as i32);

    app.set_set_mic_gain_db(cfg.audio.mic_gain_db.clamp(-12.0, 24.0).round());
    app.set_master_vol_pct((cfg.audio.master_volume.clamp(0.0, 2.0) * 100.0).round());

    // DSP, DeepFilterNet3, NetEQ & Comfort Auto-Level
    app.set_set_aec(cfg.audio.enable_aec3 && cfg.audio.loopback_aec_enabled);
    let effective_tx_ns = if !cfg.audio.enable_ns {
        ConfigDeepFilterStrength::Off
    } else {
        cfg.audio.tx_ns_level
    };
    let ns_idx = TX_NS_CHOICES
        .iter()
        .position(|(lvl, _)| *lvl == effective_tx_ns)
        .unwrap_or(2);
    app.set_set_tx_ns_idx(ns_idx as i32);

    let rns_idx = RX_NS_CHOICES
        .iter()
        .position(|(lvl, _)| *lvl == cfg.audio.rx_denoise_strength)
        .unwrap_or(0);
    app.set_set_rx_ns_idx(rns_idx as i32);
    app.set_set_neteq_timescale(cfg.audio.neteq_time_scale_enabled);

    app.set_set_agc(cfg.audio.enable_agc2);
    app.set_set_hpf(cfg.audio.enable_hpf);
    app.set_set_rx_lufs(cfg.audio.rx_auto_level_enabled);

    let floor = cfg.audio.auto_level_floor_lufs.clamp(-34.0, -14.0).round();
    let ceil = cfg
        .audio
        .auto_level_ceiling_lufs
        .clamp((floor + 2.0).max(-30.0), -10.0)
        .round();
    app.set_set_lufs_floor(floor);
    app.set_set_lufs_ceil(ceil);
    app.set_set_lufs_boost(cfg.audio.auto_level_max_boost_db.clamp(0.0, 24.0).round());

    let sp_idx = cfg.audio.auto_level_speed.min(2) as usize;
    app.set_set_lufs_speed_idx(sp_idx as i32);

    let ds_idx = DEESSER_CHOICES
        .iter()
        .position(|(m, _)| *m == cfg.audio.deesser_mode)
        .unwrap_or(1);
    app.set_set_deesser_idx(ds_idx as i32);

    app.set_set_tx_duck_db(cfg.audio.tx_ducking_db.abs().clamp(0.0, 18.0).round());
    app.set_set_limiter_ceil(cfg.audio.limiter_ceiling_dbtp.clamp(-12.0, -0.5));

    let eq_idx = RX_EQ_CHOICES
        .iter()
        .position(|(p, _)| *p == cfg.audio.rx_eq_preset)
        .unwrap_or(0);
    app.set_set_eq_idx(eq_idx as i32);

    let enhance_idx = OPUS_ENHANCE_CHOICES
        .iter()
        .position(|(m, _)| *m == cfg.audio.opus_enhance_mode)
        .unwrap_or(1);
    app.set_set_opus_enhance_idx(enhance_idx as i32);
    app.set_set_opus_bwe(cfg.audio.opus_osce_bwe);

    app.set_set_spatial(cfg.audio.spatial_pan_enabled);
    let sm_idx = SPATIAL_MODE_CHOICES
        .iter()
        .position(|(m, _)| *m == cfg.audio.spatial_seat_mode)
        .unwrap_or(0);
    app.set_set_spatial_mode_idx(sm_idx as i32);

    app.set_set_spatial_width_deg(cfg.audio.spatial_width_deg.clamp(15.0, 55.0).round());

    let ss_idx = SPATIAL_STRENGTH_CHOICES
        .iter()
        .position(|(s, _)| *s == cfg.audio.spatial_strength)
        .unwrap_or(1);
    app.set_set_spatial_strength_idx(ss_idx as i32);

    let sc_idx = SPATIAL_COOLDOWN_CHOICES
        .iter()
        .position(|(secs, _)| *secs == cfg.audio.spatial_cooldown_secs)
        .unwrap_or(1);
    app.set_set_spatial_cooldown_idx(sc_idx as i32);

    app.set_set_dugan(cfg.audio.dugan_automixer_enabled);
    app.set_set_spectral_unmask(cfg.audio.spectral_unmasking_enabled);
    let ca_idx = COMFORT_CHOICES
        .iter()
        .position(|(m, _)| *m == cfg.audio.comfort_ambience)
        .unwrap_or(1);
    app.set_set_comfort_ambience_idx(ca_idx as i32);

    app.set_set_priority_duck_db(cfg.audio.smart_ducking_db.clamp(0.0, 18.0).round());

    // Tab 5: Sound Cues & TTS
    app.set_set_cues(cfg.audio.audio_cues_enabled);
    app.set_set_cue_mute_deaf(cfg.audio.cue_mute_deaf);
    app.set_set_cue_ptt(cfg.audio.cue_ptt_beep);
    app.set_set_cue_connect(cfg.audio.cue_connect_disconnect);
    app.set_set_cue_join_leave(cfg.audio.cue_user_join_leave);
    app.set_set_cue_text(cfg.audio.cue_text_message);
    app.set_set_cue_recording(cfg.audio.cue_recording);
    app.set_set_cue_vol_pct((cfg.audio.cue_volume.clamp(0.0, 1.5) * 100.0).round());
    sync_cue_rows(app, &cfg.audio.custom_cue_paths, zh);

    app.set_set_tts_enabled(cfg.tts.enabled);
    app.set_set_tts_vol_pct(f32::from(cfg.tts.volume.min(100)));
    app.set_set_tts_rate(f32::from(cfg.tts.rate.clamp(-6, 6)));
    app.set_set_tts_join_leave(cfg.tts.announce_user_join_leave);
    app.set_set_tts_connect(cfg.tts.announce_connect_disconnect);
    app.set_set_tts_text(cfg.tts.announce_text_message);
    app.set_set_tts_mute_deaf(cfg.tts.announce_mute_deaf);
    app.set_set_tts_channel(cfg.tts.announce_channel_switch);

    // Shortcuts & Whisper
    let pick_sc = |bind: Option<PttKeyBind>| -> (i32, SharedString) {
        let i = shortcut_choices
            .iter()
            .position(|b| *b == bind)
            .unwrap_or(0);
        (i as i32, sc_names.get(i).cloned().unwrap_or_default())
    };
    let (hk_mute_idx, hk_mute_val) = pick_sc(cfg.shortcuts.toggle_mute);
    app.set_set_hk_mute_idx(hk_mute_idx);
    app.set_set_hk_mute_val(hk_mute_val);

    let (hk_deaf_idx, hk_deaf_val) = pick_sc(cfg.shortcuts.toggle_deaf);
    app.set_set_hk_deaf_idx(hk_deaf_idx);
    app.set_set_hk_deaf_val(hk_deaf_val);

    let (hk_wh_idx, hk_wh_val) = pick_sc(cfg.shortcuts.whisper);
    app.set_set_hk_whisper_idx(hk_wh_idx);
    app.set_set_hk_whisper_val(hk_wh_val);

    let (hk_ptm_idx, hk_ptm_val) = pick_sc(cfg.shortcuts.push_to_mute);
    app.set_set_hk_ptm_idx(hk_ptm_idx);
    app.set_set_hk_ptm_val(hk_ptm_val);

    let (hk_rec_idx, hk_rec_val) = pick_sc(cfg.shortcuts.toggle_record);
    app.set_set_hk_rec_idx(hk_rec_idx);
    app.set_set_hk_rec_val(hk_rec_val);

    let wh_mode_idx = match cfg.whisper.mode {
        WhisperTargetMode::ChannelTree => 0,
        WhisperTargetMode::Users => 1,
    };
    app.set_set_wh_mode_idx(wh_mode_idx);

    let chans = ordered_channels(snap);
    let whisper_channel_ids: Vec<Option<u32>> = chans.iter().map(|c| Some(c.id)).collect();
    let ch_names: Vec<SharedString> = chans
        .iter()
        .map(|c| SharedString::from(format!("{} (#{})", c.name, c.id)))
        .collect();
    let ch_idx = cfg
        .whisper
        .channel_id
        .and_then(|cid| chans.iter().position(|c| c.id == cid))
        .unwrap_or(0);
    let ch_val = ch_names.get(ch_idx).cloned().unwrap_or_default();
    app.set_whisper_channel_names(ModelRc::new(VecModel::from(ch_names)));
    app.set_set_wh_ch_idx(ch_idx as i32);
    app.set_set_wh_ch_val(ch_val);

    app.set_set_wh_subs(cfg.whisper.include_subchannels);
    app.set_set_wh_links(cfg.whisper.include_linked);
    let sess_csv: Vec<String> = cfg.whisper.target_sessions.iter().map(u32::to_string).collect();
    app.set_set_wh_sessions(sess_csv.join(", ").into());

    // Appearance, UI & Network
    app.set_set_theme_dark(matches!(cfg.ui.theme, UiTheme::Dark));
    app.set_set_lang_zh(is_zh(cfg.ui.language));
    app.set_set_minimize_tray(cfg.ui.minimize_to_tray);
    app.set_set_launch_at_startup(cfg.ui.launch_at_startup);
    app.set_set_start_minimized(cfg.ui.start_minimized_to_tray);
    app.set_set_mumble_url_handler(crate::platform_os::is_mumble_url_handler_registered());
    app.set_set_show_user_count(cfg.ui.show_user_count);
    app.set_set_recording_dir(cfg.ui.recording_dir.clone().unwrap_or_default().into());

    app.set_set_force_tcp(cfg.network.force_tcp);
    app.set_set_auto_reconnect(cfg.network.auto_reconnect);
    app.set_set_reconnect_secs(cfg.network.reconnect_delay_secs.to_string().into());

    let choices = SettingsModalChoices {
        ptt_choices,
        shortcut_choices,
        whisper_channel_ids,
    };
    sync_settings_choice_labels(app, &choices, zh);
    sync_troubleshooting_summary(app, &snap.diagnostics, false, snap, zh);
    sync_mic_monitor(app, &snap.diagnostics, false);

    app.invoke_dismiss_overlays();
    app.set_active_modal("settings".into());

    choices
}

pub fn read_settings_from_ui(
    app: &AppWindow,
    cfg: &AppConfig,
    devices: &AudioDeviceList,
    snap: &UiSnapshot,
    choices: &SettingsModalChoices,
) -> (
    AudioSettings,
    ShortcutsConfig,
    WhisperConfig,
    NetworkSettings,
    UiSettings,
    TtsSettings,
) {
    let mut audio = cfg.audio.clone();

    let in_idx = app.get_set_in_idx();
    audio.input_device_id = if in_idx > 0 {
        devices.inputs.get((in_idx - 1) as usize).map(|d| d.id.clone())
    } else {
        None
    };

    let out_idx = app.get_set_out_idx();
    audio.output_device_id = if out_idx > 0 {
        devices.outputs.get((out_idx - 1) as usize).map(|d| d.id.clone())
    } else {
        None
    };

    audio.transmit_mode = match app.get_set_tx_idx() {
        0 => ConfigTransmitMode::PushToTalk,
        2 => ConfigTransmitMode::Continuous,
        _ => ConfigTransmitMode::Vad,
    };

    let ptt_raw_i = app.get_set_ptt_idx().max(0) as usize;
    audio.ptt_key = choices
        .ptt_choices
        .get(ptt_raw_i)
        .copied()
        .unwrap_or_else(|| {
            let i = app
                .get_set_ptt_idx()
                .clamp(0, (PTT_KEY_CHOICES.len() - 1) as i32) as usize;
            PTT_KEY_CHOICES[i].0
        });

    audio.vad_threshold = (app.get_set_vad_thresh_pct() / 100.0).clamp(0.05, 0.95);
    audio.vad_min_db = app.get_set_vad_min_db().clamp(-60.0, -15.0);
    audio.vad_hangover_ms = app.get_set_vad_hangover_ms().round().clamp(100.0, 1500.0) as u32;
    audio.vad_preroll_ms = app.get_set_vad_preroll_ms().round().clamp(0.0, 150.0) as u32;
    audio.aec_initial_delay_ms = app.get_set_aec_delay_ms().round().clamp(0.0, 200.0) as i32;
    let has_valid_vp = audio
        .speaker_profile
        .as_ref()
        .is_some_and(mumble_core::ConfigSpeakerVoiceprint::is_valid);
    let (vp_mode, campp_guard) = match app.get_set_vp_mode_idx() {
        1 if has_valid_vp => (ConfigVoiceprintMode::Gate, false),
        2 => (ConfigVoiceprintMode::CausalTse, false),
        3 => (ConfigVoiceprintMode::CausalTse, true),
        _ => (ConfigVoiceprintMode::Off, audio.tse_campp_guard),
    };
    audio.set_voiceprint_mode(vp_mode);
    audio.voiceprint_threshold = (app.get_set_vp_thresh_pct() / 100.0).clamp(
        mumble_core::VOICEPRINT_MIN_THRESHOLD,
        mumble_core::VOICEPRINT_MAX_THRESHOLD,
    );
    audio.tse_device = tse_device_from_idx(app.get_set_tse_device_idx());
    audio.tse_campp_guard = campp_guard;
    audio.tse_chunk_frames = sanitize_tse_chunk_frames(tse_chunk_from_idx(app.get_set_tse_chunk_idx()));
    audio.tse_custom_mirror_url = app.get_set_tse_mirror_url().trim().to_owned();

    if app.get_set_bitrate_edited() {
        let raw_bps = (app.get_set_bitrate_kbps().round() as i32) * 1000;
        audio.opus_bitrate_bps = raw_bps.clamp(
            mumble_core::OPUS_MIN_BITRATE_BPS,
            mumble_core::MUMBLE_20MS_MAX_BITRATE_BPS,
        );
    } else {
        audio.opus_bitrate_bps = cfg.audio.opus_bitrate_bps;
    }

    let tr_i = app
        .get_set_tx_redundancy_idx()
        .clamp(0, (TX_REDUNDANCY_CHOICES.len() - 1) as i32) as usize;
    audio.tx_redundancy_mode = TX_REDUNDANCY_CHOICES[tr_i].0;

    audio.mic_gain_db = app.get_set_mic_gain_db().clamp(-12.0, 24.0);
    audio.master_volume = (app.get_master_vol_pct() / 100.0).clamp(0.0, 2.0);

    let aec = app.get_set_aec();
    audio.enable_aec3 = aec;
    audio.loopback_aec_enabled = aec;
    let ns_i = app
        .get_set_tx_ns_idx()
        .clamp(0, (TX_NS_CHOICES.len() - 1) as i32) as usize;
    audio.tx_ns_level = TX_NS_CHOICES[ns_i].0;
    audio.enable_ns = audio.tx_ns_level != ConfigDeepFilterStrength::Off;

    let rns_i = app
        .get_set_rx_ns_idx()
        .clamp(0, (RX_NS_CHOICES.len() - 1) as i32) as usize;
    audio.rx_denoise_strength = RX_NS_CHOICES[rns_i].0;
    audio.neteq_time_scale_enabled = app.get_set_neteq_timescale();

    audio.enable_agc2 = app.get_set_agc();
    audio.enable_hpf = app.get_set_hpf();

    audio.auto_level_floor_lufs = app.get_set_lufs_floor().clamp(-34.0, -14.0);
    audio.auto_level_ceiling_lufs = app
        .get_set_lufs_ceil()
        .clamp((audio.auto_level_floor_lufs + 2.0).max(-30.0), -10.0);
    audio.rx_auto_level_enabled = app.get_set_rx_lufs();
    audio.auto_level_max_boost_db = app.get_set_lufs_boost().clamp(0.0, 24.0);
    audio.target_lufs = (audio.auto_level_floor_lufs + audio.auto_level_ceiling_lufs) * 0.5;

    let sp_i = app
        .get_set_lufs_speed_idx()
        .clamp(0, (LUFS_SPEED_CHOICES.len() - 1) as i32) as usize;
    audio.auto_level_speed = LUFS_SPEED_CHOICES[sp_i].0;

    let ds_i = app
        .get_set_deesser_idx()
        .clamp(0, (DEESSER_CHOICES.len() - 1) as i32) as usize;
    audio.deesser_mode = DEESSER_CHOICES[ds_i].0;

    audio.tx_ducking_db = app.get_set_tx_duck_db().clamp(0.0, 18.0);
    audio.limiter_ceiling_dbtp = app.get_set_limiter_ceil().clamp(-12.0, -0.5);

    let eq_i = app
        .get_set_eq_idx()
        .clamp(0, (RX_EQ_CHOICES.len() - 1) as i32) as usize;
    audio.rx_eq_preset = RX_EQ_CHOICES[eq_i].0;

    let enhance_i = app
        .get_set_opus_enhance_idx()
        .clamp(0, (OPUS_ENHANCE_CHOICES.len() - 1) as i32) as usize;
    audio.opus_enhance_mode = OPUS_ENHANCE_CHOICES[enhance_i].0;
    audio.opus_osce_bwe = app.get_set_opus_bwe();

    audio.spatial_pan_enabled = app.get_set_spatial();
    let sm_i = app
        .get_set_spatial_mode_idx()
        .clamp(0, (SPATIAL_MODE_CHOICES.len() - 1) as i32) as usize;
    audio.spatial_seat_mode = SPATIAL_MODE_CHOICES[sm_i].0;
    audio.spatial_width_deg = app.get_set_spatial_width_deg().clamp(15.0, 55.0);
    let ss_i = app
        .get_set_spatial_strength_idx()
        .clamp(0, (SPATIAL_STRENGTH_CHOICES.len() - 1) as i32) as usize;
    audio.spatial_strength = SPATIAL_STRENGTH_CHOICES[ss_i].0;
    let sc_i = app
        .get_set_spatial_cooldown_idx()
        .clamp(0, (SPATIAL_COOLDOWN_CHOICES.len() - 1) as i32) as usize;
    audio.spatial_cooldown_secs = SPATIAL_COOLDOWN_CHOICES[sc_i].0;
    audio.dugan_automixer_enabled = app.get_set_dugan();
    audio.spectral_unmasking_enabled = app.get_set_spectral_unmask();

    let ca_i = app
        .get_set_comfort_ambience_idx()
        .clamp(0, (COMFORT_CHOICES.len() - 1) as i32) as usize;
    audio.comfort_ambience = COMFORT_CHOICES[ca_i].0;

    audio.smart_ducking_db = app.get_set_priority_duck_db().clamp(0.0, 18.0);
    audio.audio_cues_enabled = app.get_set_cues();
    audio.cue_mute_deaf = app.get_set_cue_mute_deaf();
    audio.cue_ptt_beep = app.get_set_cue_ptt();
    audio.cue_connect_disconnect = app.get_set_cue_connect();
    audio.cue_user_join_leave = app.get_set_cue_join_leave();
    audio.cue_text_message = app.get_set_cue_text();
    audio.cue_recording = app.get_set_cue_recording();
    audio.cue_volume = (app.get_set_cue_vol_pct() / 100.0).clamp(0.0, 1.5);

    let tts = TtsSettings {
        enabled: app.get_set_tts_enabled(),
        volume: app.get_set_tts_vol_pct().round().clamp(0.0, 100.0) as u8,
        rate: app.get_set_tts_rate().round().clamp(-10.0, 10.0) as i8,
        announce_user_join_leave: app.get_set_tts_join_leave(),
        announce_connect_disconnect: app.get_set_tts_connect(),
        announce_text_message: app.get_set_tts_text(),
        announce_mute_deaf: app.get_set_tts_mute_deaf(),
        announce_channel_switch: app.get_set_tts_channel(),
    };

    let read_sc = |idx: i32| -> Option<PttKeyBind> {
        choices
            .shortcut_choices
            .get(idx.max(0) as usize)
            .copied()
            .unwrap_or_else(|| bind_from_hotkey_idx(idx))
    };
    let shortcuts = ShortcutsConfig {
        toggle_mute: read_sc(app.get_set_hk_mute_idx()),
        toggle_deaf: read_sc(app.get_set_hk_deaf_idx()),
        whisper: read_sc(app.get_set_hk_whisper_idx()),
        push_to_mute: read_sc(app.get_set_hk_ptm_idx()),
        toggle_record: read_sc(app.get_set_hk_rec_idx()),
    };

    let wh_ch_idx = app.get_set_wh_ch_idx().max(0) as usize;
    let wh_ch_id = choices
        .whisper_channel_ids
        .get(wh_ch_idx)
        .copied()
        .flatten()
        .or_else(|| ordered_channels(snap).get(wh_ch_idx).map(|c| c.id))
        .or(cfg.whisper.channel_id);
    let target_sessions: Vec<u32> = app
        .get_set_wh_sessions()
        .split([',', ';', ' '])
        .filter_map(|s| s.trim().parse::<u32>().ok())
        .collect();

    let whisper = WhisperConfig {
        mode: if app.get_set_wh_mode_idx() == 1 {
            WhisperTargetMode::Users
        } else {
            WhisperTargetMode::ChannelTree
        },
        channel_id: wh_ch_id,
        include_subchannels: app.get_set_wh_subs(),
        include_linked: app.get_set_wh_links(),
        target_sessions,
    };

    let mut network = cfg.network.clone();
    network.force_tcp = app.get_set_force_tcp();
    network.auto_reconnect = app.get_set_auto_reconnect();
    network.reconnect_delay_secs = app
        .get_set_reconnect_secs()
        .trim()
        .parse::<u64>()
        .unwrap_or(3)
        .clamp(1, 300);

    let mut ui = cfg.ui.clone();
    ui.minimize_to_tray = app.get_set_minimize_tray();
    ui.launch_at_startup = app.get_set_launch_at_startup();
    ui.start_minimized_to_tray = app.get_set_start_minimized();
    ui.show_user_count = app.get_set_show_user_count();
    let rec_dir = app.get_set_recording_dir();
    let rec_trim = rec_dir.trim();
    ui.recording_dir = (!rec_trim.is_empty()).then(|| rec_trim.to_owned());
    ui.theme = if app.get_set_theme_dark() {
        UiTheme::Dark
    } else {
        UiTheme::Light
    };
    ui.language = if app.get_set_lang_zh() {
        UiLanguage::Zh
    } else {
        UiLanguage::En
    };

    (audio, shortcuts, whisper, network, ui, tts)
}

pub fn read_audio_preview_from_ui(app: &AppWindow, base_audio: &AudioSettings) -> AudioSettings {
    let mut audio = base_audio.clone();
    audio.transmit_mode = match app.get_set_tx_idx() {
        0 => ConfigTransmitMode::PushToTalk,
        2 => ConfigTransmitMode::Continuous,
        _ => ConfigTransmitMode::Vad,
    };
    audio.vad_threshold = (app.get_set_vad_thresh_pct() / 100.0).clamp(0.05, 0.95);
    audio.vad_min_db = app.get_set_vad_min_db().clamp(-60.0, -15.0);
    audio.vad_hangover_ms = app.get_set_vad_hangover_ms().round().clamp(100.0, 1500.0) as u32;
    audio.vad_preroll_ms = app.get_set_vad_preroll_ms().round().clamp(0.0, 150.0) as u32;
    audio.aec_initial_delay_ms = app.get_set_aec_delay_ms().round().clamp(0.0, 200.0) as i32;
    let has_valid_vp = audio
        .speaker_profile
        .as_ref()
        .is_some_and(mumble_core::ConfigSpeakerVoiceprint::is_valid);
    let (vp_mode, campp_guard) = match app.get_set_vp_mode_idx() {
        1 if has_valid_vp => (ConfigVoiceprintMode::Gate, false),
        2 => (ConfigVoiceprintMode::CausalTse, false),
        3 => (ConfigVoiceprintMode::CausalTse, true),
        _ => (ConfigVoiceprintMode::Off, audio.tse_campp_guard),
    };
    audio.set_voiceprint_mode(vp_mode);
    audio.voiceprint_threshold = (app.get_set_vp_thresh_pct() / 100.0).clamp(
        mumble_core::VOICEPRINT_MIN_THRESHOLD,
        mumble_core::VOICEPRINT_MAX_THRESHOLD,
    );
    audio.tse_device = tse_device_from_idx(app.get_set_tse_device_idx());
    audio.tse_campp_guard = campp_guard;
    audio.tse_chunk_frames = sanitize_tse_chunk_frames(tse_chunk_from_idx(app.get_set_tse_chunk_idx()));
    audio.tse_custom_mirror_url = app.get_set_tse_mirror_url().trim().to_owned();
    if app.get_set_bitrate_edited() {
        let raw_bps = (app.get_set_bitrate_kbps().round() as i32) * 1000;
        audio.opus_bitrate_bps = raw_bps.clamp(
            mumble_core::OPUS_MIN_BITRATE_BPS,
            mumble_core::MUMBLE_20MS_MAX_BITRATE_BPS,
        );
    }
    let tr_i = app
        .get_set_tx_redundancy_idx()
        .clamp(0, (TX_REDUNDANCY_CHOICES.len() - 1) as i32) as usize;
    audio.tx_redundancy_mode = TX_REDUNDANCY_CHOICES[tr_i].0;
    audio.mic_gain_db = app.get_set_mic_gain_db().clamp(-12.0, 24.0);
    audio.master_volume = (app.get_master_vol_pct() / 100.0).clamp(0.0, 2.0);

    let aec = app.get_set_aec();
    audio.enable_aec3 = aec;
    audio.loopback_aec_enabled = aec;
    let ns_i = app
        .get_set_tx_ns_idx()
        .clamp(0, (TX_NS_CHOICES.len() - 1) as i32) as usize;
    audio.tx_ns_level = TX_NS_CHOICES[ns_i].0;
    audio.enable_ns = audio.tx_ns_level != ConfigDeepFilterStrength::Off;

    let rns_i = app
        .get_set_rx_ns_idx()
        .clamp(0, (RX_NS_CHOICES.len() - 1) as i32) as usize;
    audio.rx_denoise_strength = RX_NS_CHOICES[rns_i].0;
    audio.neteq_time_scale_enabled = app.get_set_neteq_timescale();

    audio.enable_agc2 = app.get_set_agc();
    audio.enable_hpf = app.get_set_hpf();

    audio.auto_level_floor_lufs = app.get_set_lufs_floor().clamp(-34.0, -14.0);
    audio.auto_level_ceiling_lufs = app
        .get_set_lufs_ceil()
        .clamp((audio.auto_level_floor_lufs + 2.0).max(-30.0), -10.0);
    audio.rx_auto_level_enabled = app.get_set_rx_lufs();
    audio.auto_level_max_boost_db = app.get_set_lufs_boost().clamp(0.0, 24.0);
    audio.target_lufs = (audio.auto_level_floor_lufs + audio.auto_level_ceiling_lufs) * 0.5;

    let sp_i = app
        .get_set_lufs_speed_idx()
        .clamp(0, (LUFS_SPEED_CHOICES.len() - 1) as i32) as usize;
    audio.auto_level_speed = LUFS_SPEED_CHOICES[sp_i].0;

    let ds_i = app
        .get_set_deesser_idx()
        .clamp(0, (DEESSER_CHOICES.len() - 1) as i32) as usize;
    audio.deesser_mode = DEESSER_CHOICES[ds_i].0;

    audio.tx_ducking_db = app.get_set_tx_duck_db().clamp(0.0, 18.0);
    audio.limiter_ceiling_dbtp = app.get_set_limiter_ceil().clamp(-12.0, -0.5);

    let eq_i = app
        .get_set_eq_idx()
        .clamp(0, (RX_EQ_CHOICES.len() - 1) as i32) as usize;
    audio.rx_eq_preset = RX_EQ_CHOICES[eq_i].0;

    let enhance_i = app
        .get_set_opus_enhance_idx()
        .clamp(0, (OPUS_ENHANCE_CHOICES.len() - 1) as i32) as usize;
    audio.opus_enhance_mode = OPUS_ENHANCE_CHOICES[enhance_i].0;
    audio.opus_osce_bwe = app.get_set_opus_bwe();

    audio.spatial_pan_enabled = app.get_set_spatial();
    let sm_i = app
        .get_set_spatial_mode_idx()
        .clamp(0, (SPATIAL_MODE_CHOICES.len() - 1) as i32) as usize;
    audio.spatial_seat_mode = SPATIAL_MODE_CHOICES[sm_i].0;
    audio.spatial_width_deg = app.get_set_spatial_width_deg().clamp(15.0, 55.0);
    let ss_i = app
        .get_set_spatial_strength_idx()
        .clamp(0, (SPATIAL_STRENGTH_CHOICES.len() - 1) as i32) as usize;
    audio.spatial_strength = SPATIAL_STRENGTH_CHOICES[ss_i].0;
    let sc_i = app
        .get_set_spatial_cooldown_idx()
        .clamp(0, (SPATIAL_COOLDOWN_CHOICES.len() - 1) as i32) as usize;
    audio.spatial_cooldown_secs = SPATIAL_COOLDOWN_CHOICES[sc_i].0;
    audio.dugan_automixer_enabled = app.get_set_dugan();
    audio.spectral_unmasking_enabled = app.get_set_spectral_unmask();

    let ca_i = app
        .get_set_comfort_ambience_idx()
        .clamp(0, (COMFORT_CHOICES.len() - 1) as i32) as usize;
    audio.comfort_ambience = COMFORT_CHOICES[ca_i].0;

    audio.smart_ducking_db = app.get_set_priority_duck_db().clamp(0.0, 18.0);
    audio
}

pub fn open_tofu_modal(app: &AppWindow, prompt: &TofuPrompt) {
    let zh = app.global::<crate::I18n>().get_zh();
    let is_mismatch = matches!(prompt.reason, TofuReason::FingerprintMismatch { .. });
    let header = match &prompt.reason {
        TofuReason::FirstConnect => {
            if zh {
                format!(
                    "首次连接到 {}:{}，请在信任前核对证书指纹。",
                    prompt.host, prompt.port
                )
            } else {
                format!(
                    "First connection to {}:{}. Verify certificate fingerprint before trusting.",
                    prompt.host, prompt.port
                )
            }
        }
        TofuReason::FingerprintMismatch { expected_sha256, .. } => {
            if zh {
                format!(
                    "警告：{}:{} 的证书指纹已变化。\n原记录 SHA-256：{expected_sha256}",
                    prompt.host, prompt.port
                )
            } else {
                format!(
                    "WARNING: Certificate fingerprint changed for {}:{}!\nExpected SHA-256: {expected_sha256}",
                    prompt.host, prompt.port
                )
            }
        }
    };
    let validity = if prompt.valid_from.is_empty() && prompt.valid_until.is_empty() {
        tr(zh, "未知", "Unknown").to_owned()
    } else {
        format!("{} ~ {}", prompt.valid_from, prompt.valid_until)
    };

    app.set_tofu_prompt_id((prompt.id & 0x7FFF_FFFF) as i32);
    app.set_tofu_mismatch(is_mismatch);
    app.set_tofu_header(header.into());
    app.set_tofu_issuer(prompt.issuer.clone().into());
    app.set_tofu_validity(validity.into());
    app.set_tofu_sha1(prompt.sha1_hex.clone().into());
    app.set_tofu_sha256(prompt.sha256_hex.clone().into());
    app.invoke_dismiss_overlays();
    app.set_active_modal("tofu".into());
}

pub fn apply_audio_preset_to_ui(app: &AppWindow, preset_id: i32, zh: bool) {
    let pick = |en: &'static str, cn: &'static str| tr(zh, cn, en);
    let set_bitrate_kbps = |target_kbps: f32| {
        let lo = app.get_set_bitrate_min_kbps();
        let hi = app.get_set_bitrate_max_kbps().max(lo);
        app.set_set_bitrate_kbps(target_kbps.clamp(lo, hi));
        if target_kbps <= hi {
            app.set_set_bitrate_edited(true);
        }
    };
    let set_redundancy = |i: usize| {
        app.set_set_tx_redundancy_idx(i as i32);
        app.set_set_tx_redundancy_val(pick(TX_REDUNDANCY_CHOICES[i].1, TX_REDUNDANCY_ZH[i]).into());
    };
    let set_tx_ns = |i: usize| {
        app.set_set_tx_ns_idx(i as i32);
        app.set_set_tx_ns_val(pick(TX_NS_CHOICES[i].1, NS_ZH[i]).into());
    };
    let set_rx_ns = |i: usize| {
        app.set_set_rx_ns_idx(i as i32);
        app.set_set_rx_ns_val(pick(RX_NS_CHOICES[i].1, NS_ZH[i]).into());
    };
    let set_deesser = |i: usize| {
        app.set_set_deesser_idx(i as i32);
        app.set_set_deesser_val(pick(DEESSER_CHOICES[i].1, DEESSER_ZH[i]).into());
    };
    let set_opus_enh = |i: usize| {
        app.set_set_opus_enhance_idx(i as i32);
        app.set_set_opus_enhance_val(pick(OPUS_ENHANCE_CHOICES[i].1, OPUS_ENHANCE_ZH[i]).into());
    };
    let set_comfort = |i: usize| {
        app.set_set_comfort_ambience_idx(i as i32);
        app.set_set_comfort_ambience_val(pick(COMFORT_CHOICES[i].1, COMFORT_ZH[i]).into());
    };
    let set_eq = |i: usize| {
        app.set_set_eq_idx(i as i32);
        app.set_set_eq_val(pick(RX_EQ_CHOICES[i].1, RX_EQ_ZH[i]).into());
    };
    let set_spatial_opts = |mode_i: usize, width_deg: f32, strength_i: usize, cd_i: usize| {
        app.set_set_spatial_mode_idx(mode_i as i32);
        app.set_set_spatial_mode_val(pick(SPATIAL_MODE_CHOICES[mode_i].1, SPATIAL_MODE_ZH[mode_i]).into());
        app.set_set_spatial_width_deg(width_deg);
        app.set_set_spatial_strength_idx(strength_i as i32);
        app.set_set_spatial_strength_val(pick(SPATIAL_STRENGTH_CHOICES[strength_i].1, SPATIAL_STRENGTH_ZH[strength_i]).into());
        app.set_set_spatial_cooldown_idx(cd_i as i32);
        app.set_set_spatial_cooldown_val(pick(SPATIAL_COOLDOWN_CHOICES[cd_i].1, SPATIAL_COOLDOWN_ZH[cd_i]).into());
    };
    let set_lufs = |floor: f32, ceil: f32, boost: f32, sp: usize| {
        app.set_set_lufs_floor(floor);
        app.set_set_lufs_ceil(ceil);
        app.set_set_lufs_boost(boost);
        app.set_set_lufs_speed_idx(sp as i32);
        app.set_set_lufs_speed_val(pick(LUFS_SPEED_CHOICES[sp].1, LUFS_SPEED_ZH[sp]).into());
    };

    let label = match preset_id {
        1 => {
            app.set_set_vad_thresh_pct(35.0);
            app.set_set_vad_min_db(-60.0);
            app.set_set_vad_hangover_ms(280.0);
            app.set_set_vad_preroll_ms(100.0);
            app.set_set_mic_gain_db(0.0);
            app.set_set_aec_delay_ms(40.0);
            set_bitrate_kbps(40.0);
            set_redundancy(1);
            set_tx_ns(1);
            set_rx_ns(0);
            app.set_set_hpf(true);
            app.set_set_agc(true);
            app.set_set_neteq_timescale(true);
            set_opus_enh(1);
            app.set_set_opus_bwe(true);
            app.set_set_spatial(true);
            set_spatial_opts(0, 40.0, 1, 1);
            app.set_set_dugan(true);
            app.set_set_spectral_unmask(true);
            set_comfort(0);
            app.set_set_priority_duck_db(7.0);
            app.set_set_tx_duck_db(6.0);
            app.set_set_rx_lufs(true);
            set_lufs(-20.0, -16.0, 16.0, 2);
            set_deesser(1);
            set_eq(1);
            app.set_set_limiter_ceil(-1.0);
            tr(zh, "低延迟游戏", "Low Latency")
        }
        2 => {
            app.set_set_vad_thresh_pct(62.0);
            app.set_set_vad_min_db(-46.0);
            app.set_set_vad_hangover_ms(480.0);
            app.set_set_vad_preroll_ms(140.0);
            app.set_set_mic_gain_db(0.0);
            app.set_set_aec_delay_ms(40.0);
            set_bitrate_kbps(40.0);
            set_redundancy(2);
            set_tx_ns(3);
            set_rx_ns(3);
            app.set_set_hpf(true);
            app.set_set_agc(true);
            app.set_set_neteq_timescale(true);
            set_opus_enh(3);
            app.set_set_opus_bwe(true);
            app.set_set_spatial(true);
            set_spatial_opts(0, 25.0, 0, 1);
            app.set_set_dugan(true);
            app.set_set_spectral_unmask(true);
            set_comfort(2);
            app.set_set_priority_duck_db(7.0);
            app.set_set_tx_duck_db(10.0);
            app.set_set_rx_lufs(true);
            set_lufs(-20.0, -16.0, 20.0, 1);
            set_deesser(2);
            set_eq(1);
            app.set_set_limiter_ceil(-3.0);
            tr(zh, "强力降噪", "Strong Denoise")
        }
        3 => {
            app.set_set_vad_thresh_pct(30.0);
            app.set_set_vad_min_db(-60.0);
            app.set_set_vad_hangover_ms(420.0);
            app.set_set_vad_preroll_ms(120.0);
            app.set_set_mic_gain_db(0.0);
            app.set_set_aec_delay_ms(40.0);
            set_bitrate_kbps(128.0);
            set_redundancy(0);
            set_tx_ns(0);
            set_rx_ns(0);
            app.set_set_hpf(false);
            app.set_set_agc(false);
            app.set_set_aec(false);
            app.set_set_neteq_timescale(false);
            set_opus_enh(1);
            app.set_set_opus_bwe(false);
            app.set_set_spatial(false);
            set_spatial_opts(2, 40.0, 0, 1);
            app.set_set_dugan(false);
            app.set_set_spectral_unmask(false);
            set_comfort(0);
            app.set_set_priority_duck_db(0.0);
            app.set_set_tx_duck_db(0.0);
            app.set_set_rx_lufs(false);
            set_lufs(-22.0, -16.0, 6.0, 0);
            set_deesser(0);
            set_eq(0);
            app.set_set_limiter_ceil(-1.0);
            tr(zh, "原声直通", "Direct Audio")
        }
        _ => {
            app.set_set_vad_thresh_pct(45.0);
            app.set_set_vad_min_db(-60.0);
            app.set_set_vad_hangover_ms(420.0);
            app.set_set_vad_preroll_ms(120.0);
            app.set_set_mic_gain_db(0.0);
            app.set_set_aec_delay_ms(40.0);
            app.set_set_vp_thresh_pct((mumble_core::DEFAULT_VOICEPRINT_THRESHOLD * 100.0).round());
            set_bitrate_kbps(40.0);
            set_redundancy(1);
            set_tx_ns(2);
            set_rx_ns(0);
            app.set_set_hpf(true);
            app.set_set_agc(true);
            app.set_set_aec(false);
            app.set_set_neteq_timescale(true);
            set_opus_enh(1);
            app.set_set_opus_bwe(true);
            app.set_set_spatial(true);
            set_spatial_opts(0, 40.0, 1, 1);
            app.set_set_dugan(true);
            app.set_set_spectral_unmask(true);
            set_comfort(1);
            app.set_set_priority_duck_db(7.0);
            app.set_set_tx_duck_db(0.0);
            app.set_set_rx_lufs(true);
            set_lufs(-20.0, -16.0, 18.0, 1);
            set_deesser(1);
            set_eq(0);
            app.set_set_limiter_ceil(-1.0);
            tr(zh, "清晰人声", "Voice Clarity")
        }
    };

    let notice = if zh {
        format!("已填入“{label}”预设，点击“应用设置”生效。")
    } else {
        format!("\"{label}\" preset loaded — click Apply to save.")
    };
    app.set_set_preset_notice(notice.into());
}

pub fn format_user_telemetry_i18n(
    user: &UserView,
    global_rx_ns_enabled: bool,
    zh: bool,
) -> String {
    let lufs_state = if user.prefs.gated_lufs_enabled {
        if zh {
            if user.lufs_frozen {
                format!("响度 {:+.1} dB（静音保持）", user.lufs_gain_db)
            } else {
                format!("响度 {:+.1} dB（追踪中）", user.lufs_gain_db)
            }
        } else if user.lufs_frozen {
            format!("LUFS {:+.1} dB (silence hold)", user.lufs_gain_db)
        } else {
            format!("LUFS {:+.1} dB (active)", user.lufs_gain_db)
        }
    } else {
        tr(zh, "响度拉平关", "LUFS auto-level off").to_owned()
    };

    let ns_override = if zh {
        match user.prefs.ns_mode {
            UserRxNsOverride::FollowGlobal => "跟随全局",
            UserRxNsOverride::Off => "关",
            UserRxNsOverride::ForceDeepFilter => "强制开启",
        }
    } else {
        match user.prefs.ns_mode {
            UserRxNsOverride::FollowGlobal => "FollowGlobal",
            UserRxNsOverride::Off => "Off",
            UserRxNsOverride::ForceDeepFilter => "ForceDF3",
        }
    };
    let effective_ns = matches!(user.prefs.ns_mode, UserRxNsOverride::ForceDeepFilter)
        || (matches!(user.prefs.ns_mode, UserRxNsOverride::FollowGlobal) && global_rx_ns_enabled)
        || user.ns_active;
    let ns_state = if zh {
        if effective_ns {
            if user.ns_active && !user.ns_suspended {
                format!("降噪：运行中（{ns_override}）")
            } else {
                format!("降噪：待机（{ns_override}）")
            }
        } else {
            format!("降噪：关（{ns_override}）")
        }
    } else if effective_ns {
        if user.ns_active && !user.ns_suspended {
            format!("DeepFilter3: active [{ns_override}]")
        } else {
            format!("DeepFilter3: idle [{ns_override}]")
        }
    } else {
        format!("DeepFilter3: off [{ns_override}]")
    };

    let deg = (user.spatial_pan * mumble_core::MAX_SPATIAL_ANGLE_DEG).round() as i32;
    let base_seat = if zh {
        if deg.abs() < 2 {
            "位置：居中 (0°)".to_owned()
        } else if deg < 0 {
            format!("位置：左 {}°", -deg)
        } else {
            format!("位置：右 {}°", deg)
        }
    } else if deg.abs() < 2 {
        "Seat: C (0°)".to_owned()
    } else if deg < 0 {
        format!("Seat: L{}°", -deg)
    } else {
        format!("Seat: R{}°", deg)
    };
    let seat_state = if user.prefs.spatial_seat != UserSpatialSeatOverride::Auto {
        let seat_idx = USER_SPATIAL_SEAT_CHOICES
            .iter()
            .position(|(s, _)| *s == user.prefs.spatial_seat)
            .unwrap_or(0);
        let pin_label = if zh {
            USER_SPATIAL_SEAT_ZH[seat_idx]
        } else {
            USER_SPATIAL_SEAT_CHOICES[seat_idx].1
        };
        if zh {
            format!("{base_seat}（固定：{pin_label}）")
        } else {
            format!("{base_seat} [Pin: {pin_label}]")
        }
    } else {
        base_seat
    };

    if zh {
        format!(
            "会话 {} · 电平 {:.1} dBFS · {lufs_state} · {ns_state} · {seat_state}",
            user.session, user.rms_db
        )
    } else {
        format!(
            "Session {} | RMS {:.1} dBFS | {lufs_state} | {ns_state} | {seat_state}",
            user.session, user.rms_db
        )
    }
}

pub fn format_user_telemetry(user: &UserView, global_rx_ns_enabled: bool) -> String {
    format_user_telemetry_i18n(user, global_rx_ns_enabled, false)
}

pub fn format_user_stats_i18n(stats: Option<&UserStatsView>, session: u32, zh: bool) -> String {
    let Some(s) = stats.filter(|st| st.session == session) else {
        return if zh {
            format!("会话 #{session} · 点击“刷新统计”查询连接数据。")
        } else {
            format!("Session #{session} — click Refresh Stats to query server telemetry.")
        };
    };
    let mut lines = Vec::new();
    let unknown = tr(zh, "未知", "Unknown");
    let yes = tr(zh, "是", "Yes");
    let no = tr(zh, "否", "No");
    let udp_ping = s.udp_ping_ms.map_or("--".to_owned(), |v| format!("{v:.1}ms"));
    let tcp_ping = s.tcp_ping_ms.map_or("--".to_owned(), |v| format!("{v:.1}ms"));
    let ip_str = s
        .address
        .as_deref()
        .unwrap_or(tr(zh, "隐藏", "Hidden/Unknown"));
    let bw_str = s
        .bandwidth_bps
        .map_or("N/A".to_owned(), |b| format!("{} kbps", b / 1000));
    if zh {
        lines.push(format!(
            "客户端：{} · 系统：{} · Opus：{} · 强证书：{}",
            s.version.as_deref().unwrap_or(unknown),
            s.os.as_deref().unwrap_or(unknown),
            if s.opus { yes } else { no },
            if s.strong_certificate { yes } else { no }
        ));
        lines.push(format!(
            "IP：{ip_str} · 在线：{} 秒 · 空闲：{} 秒 · 带宽：{bw_str}",
            s.online_secs, s.idle_secs
        ));
        lines.push(format!(
            "UDP 包：{}（延迟 {udp_ping}）· TCP 包：{}（延迟 {tcp_ping}）",
            s.udp_packets, s.tcp_packets
        ));
        lines.push(format!(
            "上行：正常 {} / 延迟 {} / 丢失 {} / 重同步 {}",
            s.from_client_good, s.from_client_late, s.from_client_lost, s.from_client_resync
        ));
        lines.push(format!(
            "下行：正常 {} / 延迟 {} / 丢失 {} / 重同步 {}",
            s.from_server_good, s.from_server_late, s.from_server_lost, s.from_server_resync
        ));
        if let Some(first_cert) = s.cert_sha1_hex.first() {
            lines.push(format!("证书 SHA-1：{first_cert}"));
        }
    } else {
        lines.push(format!(
            "Client: {} | OS: {} | Opus: {} | Strong Cert: {}",
            s.version.as_deref().unwrap_or(unknown),
            s.os.as_deref().unwrap_or(unknown),
            if s.opus { yes } else { no },
            if s.strong_certificate { yes } else { no }
        ));
        lines.push(format!(
            "IP: {ip_str} | Online: {}s | Idle: {}s | BW: {bw_str}",
            s.online_secs, s.idle_secs
        ));
        lines.push(format!(
            "Packets UDP: {} (ping {udp_ping}) | TCP: {} (ping {tcp_ping})",
            s.udp_packets, s.tcp_packets
        ));
        lines.push(format!(
            "From Client -> Good {} / Late {} / Lost {} / Resync {}",
            s.from_client_good, s.from_client_late, s.from_client_lost, s.from_client_resync
        ));
        lines.push(format!(
            "From Server -> Good {} / Late {} / Lost {} / Resync {}",
            s.from_server_good, s.from_server_late, s.from_server_lost, s.from_server_resync
        ));
        if let Some(first_cert) = s.cert_sha1_hex.first() {
            lines.push(format!("Cert SHA-1: {first_cert}"));
        }
    }
    lines.join("\n")
}

pub fn format_user_stats(stats: Option<&UserStatsView>, session: u32) -> String {
    format_user_stats_i18n(stats, session, false)
}

pub fn sync_user_stats_text(app: &AppWindow, snap: &UiSnapshot) {
    let zh = app.global::<crate::I18n>().get_zh();
    let sid = app.get_um_session() as u32;
    app.set_um_stats_summary(format_user_stats_i18n(snap.user_stats.as_ref(), sid, zh).into());
}

pub fn format_user_badges_summary_i18n(user: &UserView, zh: bool) -> String {
    let mut b = Vec::new();
    if user.user_id.is_some() {
        b.push(tr(zh, "已注册", "Reg"));
    }
    if user.prefs.local_priority || user.server_priority {
        b.push(tr(zh, "优先", "Priority"));
    }
    if user.prefs.local_mute {
        b.push(tr(zh, "本地静音", "LocalMute"));
    }
    if user.ignore_messages {
        b.push(tr(zh, "屏蔽消息", "NoMsg"));
    }
    if user.server_mute {
        b.push(tr(zh, "服务器静音", "SrvMute"));
    }
    if user.server_deaf {
        b.push(tr(zh, "服务器拒听", "SrvDeaf"));
    }
    if user.suppressed {
        b.push(tr(zh, "被压制", "Suppressed"));
    }
    if user.recording {
        b.push(tr(zh, "录音中", "Rec"));
    }
    b.join(" · ")
}

pub fn format_user_badges_summary(user: &UserView) -> String {
    format_user_badges_summary_i18n(user, false)
}

pub fn sync_user_modal_live(
    app: &AppWindow,
    snap: &UiSnapshot,
    user: &UserView,
    dark: bool,
    avatar_cache: &mut HashMap<String, slint::Image>,
) {
    let zh = app.global::<crate::I18n>().get_zh();
    let global_rx_ns = snap.audio_settings.rx_denoise_strength != ConfigDeepFilterStrength::Off;
    app.set_um_telemetry(format_user_telemetry_i18n(user, global_rx_ns, zh).into());
    app.set_um_in_comfort_window(user.in_comfort_window);
    app.set_um_badges(format_user_badges_summary_i18n(user, zh).into());
    app.set_um_registered(user.user_id.is_some());
    let av_opt = user
        .avatar
        .as_ref()
        .or_else(|| user.is_self.then_some(snap.own_avatar.as_ref()).flatten());
    if let Some(av) = av_opt {
        let tex_id = user
            .texture_hash
            .as_deref()
            .filter(|h| !h.is_empty())
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| {
                if user.is_self && user.avatar.is_none() {
                    format!("own:{}:{}x{}", snap.own_avatar_bytes_len, av.width, av.height)
                } else {
                    format!("sess:{}:{}x{}", user.session, av.width, av.height)
                }
            });
        let av_key = format!("av:{tex_id}");
        let av_img = avatar_cache
            .entry(av_key)
            .or_insert_with(|| decoded_avatar_to_slint(av))
            .clone();
        let wash_key = format!(
            "wash:{}:{}:{}:{}x{}",
            if dark { "d" } else { "l" },
            if user.is_self { "s" } else { "p" },
            tex_id,
            av.width,
            av.height
        );
        let wash_img = avatar_cache
            .entry(wash_key)
            .or_insert_with(|| crate::app_ui::build_avatar_wash_slint(av, dark, user.is_self))
            .clone();
        app.set_um_avatar(av_img);
        app.set_um_has_avatar(true);
        app.set_um_avatar_wash(wash_img);
        app.set_um_has_avatar_wash(true);
    } else {
        app.set_um_avatar(slint::Image::default());
        app.set_um_has_avatar(false);
        app.set_um_avatar_wash(slint::Image::default());
        app.set_um_has_avatar_wash(false);
    }
    app.set_um_comment(user.comment.clone().unwrap_or_default().into());
    let comment_raw = user
        .comment_html
        .as_deref()
        .or(user.comment.as_deref())
        .unwrap_or_default();
    let comment_blocks =
        build_rich_block_models(comment_raw, None, &user.comment_images, avatar_cache);
    sync_model_rc(&app.get_um_comment_blocks(), comment_blocks, |m| {
        app.set_um_comment_blocks(m)
    });
    sync_model_rc(
        &app.get_um_comment_links(),
        rich_links_vec(&user.comment_links),
        |m| app.set_um_comment_links(m),
    );
    sync_model_rc(
        &app.get_um_comment_images(),
        rich_images_vec(&user.comment_images, avatar_cache),
        |m| app.set_um_comment_images(m),
    );
    app.set_um_comment_loading(user.comment_hash.is_some() && user.comment_html.is_none());
    sync_user_stats_text(app, snap);
}

pub fn sync_user_modal_channel_list(
    app: &AppWindow,
    snap: &UiSnapshot,
    move_channel_ids: &mut Vec<u32>,
) {
    let cur_idx = app.get_um_move_ch_idx().max(0) as usize;
    let prev_ch_id = move_channel_ids.get(cur_idx).copied();
    let chans = ordered_channels(snap);
    let move_ids: Vec<u32> = chans.iter().map(|c| c.id).collect();
    let ch_names: Vec<SharedString> = chans
        .iter()
        .map(|c| SharedString::from(format!("{} (#{})", c.name, c.id)))
        .collect();
    let next_idx = prev_ch_id
        .and_then(|cid| chans.iter().position(|c| c.id == cid))
        .unwrap_or(0);
    let next_val = ch_names.get(next_idx).cloned().unwrap_or_default();
    sync_model_rc(&app.get_um_channel_names(), ch_names, |m| {
        app.set_um_channel_names(m)
    });
    app.set_um_move_ch_idx(next_idx as i32);
    app.set_um_move_ch_val(next_val);
    *move_channel_ids = move_ids;
}

pub fn open_user_modal(
    app: &AppWindow,
    snap: &UiSnapshot,
    user: &UserView,
    dark: bool,
    avatar_cache: &mut HashMap<String, slint::Image>,
) -> Vec<u32> {
    let zh = app.global::<crate::I18n>().get_zh();
    app.set_um_tab(if user.is_self { 1 } else { 0 });
    app.set_um_session(user.session as i32);
    app.set_um_name(user.name.clone().into());
    app.set_um_initial(name_initial(&user.name));
    app.set_um_is_self(user.is_self);
    app.set_um_local_muted(user.prefs.local_mute);
    app.set_um_ignore_messages(user.ignore_messages);
    app.set_um_priority(user.prefs.local_priority);
    app.set_um_gated_lufs(user.prefs.gated_lufs_enabled);
    app.set_um_volume_pct((user.prefs.volume * 100.0).clamp(0.0, 200.0));
    app.set_user_vol_dragging(false);

    let ns_src = if zh { USER_NS_LABELS_ZH } else { USER_NS_LABELS };
    let ns_modes: Vec<SharedString> = ns_src.iter().map(|s| SharedString::from(*s)).collect();
    sync_model_rc(&app.get_um_ns_modes(), ns_modes, |m| app.set_um_ns_modes(m));
    let ns_idx = match user.prefs.ns_mode {
        UserRxNsOverride::FollowGlobal => 0,
        UserRxNsOverride::Off => 1,
        UserRxNsOverride::ForceDeepFilter => 2,
    };
    app.set_um_ns_idx(ns_idx as i32);
    app.set_um_ns_val(ns_src[ns_idx].into());

    let seat_labels: Vec<SharedString> = if zh {
        USER_SPATIAL_SEAT_ZH.iter().map(|s| SharedString::from(*s)).collect()
    } else {
        USER_SPATIAL_SEAT_CHOICES
            .iter()
            .map(|(_, s)| SharedString::from(*s))
            .collect()
    };
    sync_model_rc(&app.get_um_spatial_seats(), seat_labels.clone(), |m| {
        app.set_um_spatial_seats(m)
    });
    let seat_idx = USER_SPATIAL_SEAT_CHOICES
        .iter()
        .position(|(seat, _)| *seat == user.prefs.spatial_seat)
        .unwrap_or(0);
    app.set_um_spatial_seat_idx(seat_idx as i32);
    app.set_um_spatial_seat_val(seat_labels[seat_idx].clone());

    app.set_um_local_comment(user.local_comment.clone().unwrap_or_default().into());
    app.set_um_server_muted(user.server_mute);
    app.set_um_server_deafened(user.server_deaf);
    app.set_um_server_suppress(user.suppressed);
    app.set_um_server_priority(user.server_priority);
    app.set_um_kick_reason("".into());
    sync_user_modal_live(app, snap, user, dark, avatar_cache);

    let chans = ordered_channels(snap);
    let move_ids: Vec<u32> = chans.iter().map(|c| c.id).collect();
    let ch_names: Vec<SharedString> = chans
        .iter()
        .map(|c| SharedString::from(format!("{} (#{})", c.name, c.id)))
        .collect();
    let ch_idx = chans
        .iter()
        .position(|c| c.id == user.channel_id)
        .unwrap_or(0);
    let ch_val = ch_names.get(ch_idx).cloned().unwrap_or_default();
    sync_model_rc(&app.get_um_channel_names(), ch_names, |m| {
        app.set_um_channel_names(m)
    });
    app.set_um_move_ch_idx(ch_idx as i32);
    app.set_um_move_ch_val(ch_val);

    app.invoke_dismiss_overlays();
    app.set_active_modal("user-menu".into());
    move_ids
}

/// Builds the thumbnail strip model shown below a `RichTextEditor` for embedded images.
pub fn rich_editor_images_model(
    images: &[ExtractedRichImage],
    avatar_cache: &mut HashMap<String, slint::Image>,
) -> Vec<PendingChatImageModel> {
    images
        .iter()
        .map(|im| {
            let key = format!("richimg:{}", im.decoded.id);
            let slint_img = avatar_cache
                .entry(key)
                .or_insert_with(|| chat_image_to_slint(&im.decoded))
                .clone();
            PendingChatImageModel {
                img: slint_img,
                label: SharedString::from(format!(
                    "#{} · {}×{}",
                    im.id, im.decoded.orig_width, im.decoded.orig_height
                )),
            }
        })
        .collect()
}

pub fn sync_channel_modal_live(
    app: &AppWindow,
    snap: &UiSnapshot,
    ch: &ChannelView,
    cm_desc_loaded_src: &mut Option<String>,
    cm_desc_images: &mut Vec<ExtractedRichImage>,
    avatar_cache: &mut HashMap<String, slint::Image>,
) {
    let zh = app.global::<crate::I18n>().get_zh();
    app.set_cm_name(ch.name.clone().into());
    let max_u = ch
        .max_users
        .filter(|&m| m > 0)
        .map_or_else(|| tr(zh, "不限", "Unlimited").to_owned(), |m| m.to_string());
    let perms_str = ch
        .permissions
        .map_or_else(|| tr(zh, "未知", "Unknown").to_owned(), |p| format!("0x{p:X}"));
    let summary = if zh {
        format!(
            "ID: {} · 排序: {} · 人数: {}（上限 {}） · 临时: {} · 权限: {}",
            ch.id,
            ch.position,
            ch.user_count,
            max_u,
            if ch.temporary { "是" } else { "否" },
            perms_str
        )
    } else {
        format!(
            "Channel ID: {} | Position: {} | Users: {} (Max: {}) | Temp: {} | Perms: {}",
            ch.id,
            ch.position,
            ch.user_count,
            max_u,
            if ch.temporary { "Yes" } else { "No" },
            perms_str
        )
    };
    app.set_cm_info_summary(summary.into());
    app.set_cm_description_ro(ch.description.clone().unwrap_or_default().into());
    let raw_src = ch
        .description_html
        .as_deref()
        .or(ch.description.as_deref())
        .unwrap_or_default();
    let desc_blocks =
        build_rich_block_models(raw_src, None, &ch.description_images, avatar_cache);
    sync_model_rc(&app.get_cm_desc_blocks(), desc_blocks, |m| {
        app.set_cm_desc_blocks(m)
    });
    sync_model_rc(
        &app.get_cm_desc_links(),
        rich_links_vec(&ch.description_links),
        |m| app.set_cm_desc_links(m),
    );
    sync_model_rc(
        &app.get_cm_desc_images(),
        rich_images_vec(&ch.description_images, avatar_cache),
        |m| app.set_cm_desc_images(m),
    );
    let loading = ch.description_hash.is_some() && ch.description_html.is_none();
    app.set_cm_desc_loading(loading);
    if !app.get_cm_create_mode()
        && !app.get_cm_edit_desc_dirty()
        && !loading
        && cm_desc_loaded_src.as_deref() != Some(raw_src)
    {
        *cm_desc_loaded_src = Some(raw_src.to_owned());
        populate_channel_edit_desc(app, raw_src, cm_desc_images, avatar_cache);
    }

    let link_names: Vec<String> = ch
        .links
        .iter()
        .map(|lid| {
            snap.channels
                .get(lid)
                .map(|c| format!("{} (#{})", c.name, c.id))
                .unwrap_or_else(|| format!("#{lid}"))
        })
        .collect();
    app.set_cm_links_text(link_names.join(", ").into());

    app.set_cm_listening(ch.is_listening);
    let lv_idx = USER_VOL_CHOICES
        .iter()
        .enumerate()
        .min_by(|(_, (a, _)), (_, (b, _))| {
            (a - ch.listener_volume)
                .abs()
                .total_cmp(&(b - ch.listener_volume).abs())
        })
        .map(|(i, _)| i)
        .unwrap_or(2);
    app.set_cm_listen_vol_idx(lv_idx as i32);
    app.set_cm_listen_vol_val(USER_VOL_CHOICES[lv_idx].1.into());
}

pub fn sync_channel_desc_status(app: &AppWindow, image_count: usize, zh: bool) {
    let text = app.get_cm_edit_desc();
    let html_mode = app.get_cm_edit_desc_html_mode();
    app.set_cm_edit_desc_status_text(format_editor_status(text.as_str(), image_count, html_mode, zh).into());
}

pub fn sync_own_comment_status(app: &AppWindow, image_count: usize, zh: bool) {
    let text = app.get_oc_text();
    let html_mode = app.get_oc_html_mode();
    app.set_oc_status_text(format_editor_status(text.as_str(), image_count, html_mode, zh).into());
}

/// Populates the channel description editor, extracting embedded base64 images into compact
/// `rustle-img:{id}` tokens so standard HTML with images edits cleanly in Markdown mode.
pub fn populate_channel_edit_desc(
    app: &AppWindow,
    raw_src: &str,
    images_out: &mut Vec<ExtractedRichImage>,
    avatar_cache: &mut HashMap<String, slint::Image>,
) {
    let zh = app.global::<crate::I18n>().get_zh();
    let trimmed = raw_src.trim();
    app.set_cm_edit_error("".into());
    app.set_cm_edit_desc_scroll_y(0.0);
    app.set_cm_edit_desc_view_mode(0);
    app.set_cm_edit_desc_preview(false);
    if trimmed.is_empty() {
        images_out.clear();
        sync_model_rc(&app.get_cm_edit_images(), Vec::new(), |m| {
            app.set_cm_edit_images(m)
        });
        app.set_cm_edit_desc_html_mode(false);
        app.set_cm_edit_desc("".into());
        sync_channel_desc_status(app, 0, zh);
        return;
    }
    let (tokenized, extracted) = extract_rich_editor_images(trimmed);
    *images_out = extracted;
    sync_model_rc(
        &app.get_cm_edit_images(),
        rich_editor_images_model(images_out, avatar_cache),
        |m| app.set_cm_edit_images(m),
    );
    if html_has_complex_markup_for_editor(&tokenized) {
        app.set_cm_edit_desc_html_mode(true);
        app.set_cm_edit_desc(tokenized.into());
    } else {
        app.set_cm_edit_desc_html_mode(false);
        app.set_cm_edit_desc(html_to_rich_markdown(&tokenized).into());
    }
    sync_channel_desc_status(app, images_out.len(), zh);
}

/// Rebuilds the preview blocks model for the channel modal Edit/Create description preview tab,
/// expanding image tokens and decoding inline images in both Markdown and HTML modes.
pub fn sync_channel_desc_preview(
    app: &AppWindow,
    raw: &str,
    html_mode: bool,
    editor_images: &[ExtractedRichImage],
    preview_images_out: &mut Vec<Arc<ChatImage>>,
    avatar_cache: &mut HashMap<String, slint::Image>,
) {
    let html = if html_mode {
        raw.to_owned()
    } else {
        rich_markdown_to_mumble_html(raw)
    };
    let expanded = expand_rich_editor_images(&html, editor_images);
    let imgs = extract_inline_chat_images(&expanded);
    *preview_images_out = imgs.clone();
    let blocks = build_rich_block_models(&expanded, None, &imgs, avatar_cache);
    sync_model_rc(&app.get_cm_edit_desc_preview_blocks(), blocks, |m| {
        app.set_cm_edit_desc_preview_blocks(m)
    });
    sync_channel_desc_status(app, editor_images.len(), app.global::<crate::I18n>().get_zh());
}

/// Populates the standalone personal comment editor, extracting embedded base64 images into compact
/// `rustle-img:{id}` tokens so standard HTML with images edits cleanly in Markdown mode.
pub fn populate_own_comment_editor(
    app: &AppWindow,
    raw_src: &str,
    images_out: &mut Vec<ExtractedRichImage>,
    avatar_cache: &mut HashMap<String, slint::Image>,
) {
    let zh = app.global::<crate::I18n>().get_zh();
    let trimmed = raw_src.trim();
    app.set_oc_error("".into());
    app.set_oc_scroll_y(0.0);
    app.set_oc_view_mode(0);
    app.set_oc_preview(false);
    if trimmed.is_empty() {
        images_out.clear();
        sync_model_rc(&app.get_oc_images(), Vec::new(), |m| app.set_oc_images(m));
        app.set_oc_html_mode(false);
        app.set_oc_text("".into());
        sync_own_comment_status(app, 0, zh);
        return;
    }
    let (tokenized, extracted) = extract_rich_editor_images(trimmed);
    *images_out = extracted;
    sync_model_rc(
        &app.get_oc_images(),
        rich_editor_images_model(images_out, avatar_cache),
        |m| app.set_oc_images(m),
    );
    if html_has_complex_markup_for_editor(&tokenized) {
        app.set_oc_html_mode(true);
        app.set_oc_text(tokenized.into());
    } else {
        app.set_oc_html_mode(false);
        app.set_oc_text(html_to_rich_markdown(&tokenized).into());
    }
    sync_own_comment_status(app, images_out.len(), zh);
}

/// Rebuilds the preview blocks model for the standalone personal comment editor modal,
/// expanding image tokens and decoding inline images in both Markdown and HTML modes.
pub fn sync_own_comment_preview(
    app: &AppWindow,
    raw: &str,
    html_mode: bool,
    editor_images: &[ExtractedRichImage],
    preview_images_out: &mut Vec<Arc<ChatImage>>,
    avatar_cache: &mut HashMap<String, slint::Image>,
) {
    let html = if html_mode {
        raw.to_owned()
    } else {
        rich_markdown_to_mumble_html(raw)
    };
    let expanded = expand_rich_editor_images(&html, editor_images);
    let imgs = extract_inline_chat_images(&expanded);
    *preview_images_out = imgs.clone();
    let blocks = build_rich_block_models(&expanded, None, &imgs, avatar_cache);
    sync_model_rc(&app.get_oc_preview_blocks(), blocks, |m| {
        app.set_oc_preview_blocks(m)
    });
    sync_own_comment_status(app, editor_images.len(), app.global::<crate::I18n>().get_zh());
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FormatEditResult {
    pub text: String,
    pub sel_start: usize,
    pub sel_end: usize,
}

fn clamp_char_boundary(s: &str, offset: usize) -> usize {
    let mut i = offset.min(s.len());
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

pub fn selection_range_from_i32(s: &str, anchor: i32, cursor: i32) -> (usize, usize) {
    if anchor < 0 || cursor < 0 {
        return (s.len(), s.len());
    }
    (
        clamp_char_boundary(s, anchor as usize),
        clamp_char_boundary(s, cursor as usize),
    )
}

fn strip_heading_prefix(line: &str) -> &str {
    let hash_count = line.bytes().take_while(|&b| b == b'#').count();
    if (1..=6).contains(&hash_count) && line.as_bytes().get(hash_count) == Some(&b' ') {
        &line[hash_count + 1..]
    } else {
        line
    }
}

fn parse_ordered_prefix(line: &str) -> Option<(usize, usize)> {
    let digits = line.bytes().take_while(|b| b.is_ascii_digit()).count();
    if digits == 0 || digits > 6 {
        return None;
    }
    if line.as_bytes().get(digits) == Some(&b'.') && line.as_bytes().get(digits + 1) == Some(&b' ') {
        let num = line[..digits].parse::<usize>().ok()?;
        Some((num, digits + 2))
    } else {
        None
    }
}

fn strip_task_prefix_edit(line: &str) -> Option<(&str, &str)> {
    for p in ["- [ ] ", "- [x] ", "- [X] "] {
        if let Some(rest) = line.strip_prefix(p) {
            return Some((p, rest));
        }
    }
    None
}

fn is_italic_surrounded(before: &str, after: &str) -> bool {
    if !before.ends_with('*') || !after.starts_with('*') {
        return false;
    }
    let b_stars = before.bytes().rev().take_while(|&b| b == b'*').count();
    let a_stars = after.bytes().take_while(|&b| b == b'*').count();
    b_stars % 2 == 1 && a_stars % 2 == 1
}

fn is_italic_inner(selected: &str) -> bool {
    if selected.len() < 3 || !selected.starts_with('*') || !selected.ends_with('*') {
        return false;
    }
    let l_stars = selected.bytes().take_while(|&b| b == b'*').count();
    let r_stars = selected.bytes().rev().take_while(|&b| b == b'*').count();
    l_stars % 2 == 1 && r_stars % 2 == 1
}

/// Applies selection-aware Markdown or HTML formatting and returns the updated text and selection offsets.
pub fn apply_markdown_format_at_selection(
    current: &str,
    anchor: usize,
    cursor: usize,
    op: &str,
    html_mode: bool,
    zh: bool,
) -> FormatEditResult {
    let a = clamp_char_boundary(current, anchor);
    let b = clamp_char_boundary(current, cursor);
    let (sel_start, sel_end) = (a.min(b), a.max(b));
    let before = &current[..sel_start];
    let selected = &current[sel_start..sel_end];
    let after = &current[sel_end..];

    let apply_inline = |open: &str, close: &str, placeholder: &str, is_italic: bool| -> FormatEditResult {
        if !selected.is_empty() {
            let inner_match = if is_italic && !html_mode {
                is_italic_inner(selected)
            } else {
                selected.len() > open.len() + close.len()
                    && selected.starts_with(open)
                    && selected.ends_with(close)
            };
            if inner_match {
                let inner = &selected[open.len()..selected.len() - close.len()];
                let mut text = String::with_capacity(current.len());
                text.push_str(before);
                text.push_str(inner);
                text.push_str(after);
                return FormatEditResult {
                    text,
                    sel_start,
                    sel_end: sel_start + inner.len(),
                };
            }
            let outer_match = if is_italic && !html_mode {
                is_italic_surrounded(before, after)
            } else {
                before.ends_with(open) && after.starts_with(close)
            };
            if outer_match {
                let new_start = sel_start - open.len();
                let mut text = String::with_capacity(current.len());
                text.push_str(&current[..new_start]);
                text.push_str(selected);
                text.push_str(&after[close.len()..]);
                return FormatEditResult {
                    text,
                    sel_start: new_start,
                    sel_end: new_start + selected.len(),
                };
            }
            let mut text = String::with_capacity(current.len() + open.len() + close.len());
            text.push_str(before);
            text.push_str(open);
            text.push_str(selected);
            text.push_str(close);
            text.push_str(after);
            let ns = sel_start + open.len();
            return FormatEditResult {
                text,
                sel_start: ns,
                sel_end: ns + selected.len(),
            };
        }
        let mut text = String::with_capacity(current.len() + open.len() + placeholder.len() + close.len());
        text.push_str(before);
        text.push_str(open);
        text.push_str(placeholder);
        text.push_str(close);
        text.push_str(after);
        let ns = sel_start + open.len();
        FormatEditResult {
            text,
            sel_start: ns,
            sel_end: ns + placeholder.len(),
        }
    };

    match op {
        "bold" => {
            if html_mode {
                apply_inline("<b>", "</b>", tr(zh, "粗体文本", "bold text"), false)
            } else {
                apply_inline("**", "**", tr(zh, "粗体文本", "bold text"), false)
            }
        }
        "italic" => {
            if html_mode {
                apply_inline("<i>", "</i>", tr(zh, "斜体文本", "italic text"), false)
            } else {
                apply_inline("*", "*", tr(zh, "斜体文本", "italic text"), true)
            }
        }
        "strike" => {
            if html_mode {
                apply_inline("<del>", "</del>", tr(zh, "删除线文本", "strikethrough"), false)
            } else {
                apply_inline("~~", "~~", tr(zh, "删除线文本", "strikethrough"), false)
            }
        }
        "inline-code" => {
            if html_mode {
                apply_inline("<code>", "</code>", "code", false)
            } else {
                apply_inline("`", "`", "code", false)
            }
        }
        "link" => {
            let trimmed = selected.trim();
            let lower = trimmed.to_ascii_lowercase();
            let looks_like_url = lower.starts_with("http://")
                || lower.starts_with("https://")
                || lower.starts_with("mumble://");
            if html_mode {
                if looks_like_url {
                    let label = tr(zh, "链接标题", "Link label");
                    let snippet = format!("<a href=\"{trimmed}\">{label}</a>");
                    let label_start = sel_start + 9 + trimmed.len() + 2;
                    let mut text = String::with_capacity(current.len() + snippet.len());
                    text.push_str(before);
                    text.push_str(&snippet);
                    text.push_str(after);
                    FormatEditResult {
                        text,
                        sel_start: label_start,
                        sel_end: label_start + label.len(),
                    }
                } else {
                    let url = "https://example.com";
                    let label = if selected.is_empty() {
                        tr(zh, "链接标题", "Link label")
                    } else {
                        selected
                    };
                    let snippet = format!("<a href=\"{url}\">{label}</a>");
                    let url_start = sel_start + 9;
                    let mut text = String::with_capacity(current.len() + snippet.len());
                    text.push_str(before);
                    text.push_str(&snippet);
                    text.push_str(after);
                    FormatEditResult {
                        text,
                        sel_start: url_start,
                        sel_end: url_start + url.len(),
                    }
                }
            } else if looks_like_url {
                let label = tr(zh, "链接标题", "Link label");
                let snippet = format!("[{label}]({trimmed})");
                let label_start = sel_start + 1;
                let mut text = String::with_capacity(current.len() + snippet.len());
                text.push_str(before);
                text.push_str(&snippet);
                text.push_str(after);
                FormatEditResult {
                    text,
                    sel_start: label_start,
                    sel_end: label_start + label.len(),
                }
            } else {
                let url = "https://example.com";
                let label = if selected.is_empty() {
                    tr(zh, "链接标题", "Link label")
                } else {
                    selected
                };
                let snippet = format!("[{label}]({url})");
                let url_start = sel_start + 1 + label.len() + 2;
                let mut text = String::with_capacity(current.len() + snippet.len());
                text.push_str(before);
                text.push_str(&snippet);
                text.push_str(after);
                FormatEditResult {
                    text,
                    sel_start: url_start,
                    sel_end: url_start + url.len(),
                }
            }
        }
        "code" => {
            let line_start = current[..sel_start].rfind('\n').map_or(0, |p| p + 1);
            let line_end = current[sel_end..].find('\n').map_or(current.len(), |p| sel_end + p);
            let inner = if selected.is_empty() { "code" } else { selected };
            let (open, close) = if html_mode {
                ("<pre><code>", "</code></pre>")
            } else {
                ("```\n", "\n```")
            };
            let need_leading_nl = selected.is_empty() && !current[line_start..sel_start].trim().is_empty();
            let need_trailing_nl = !html_mode && !after.is_empty() && !after.starts_with('\n');
            let prefix_nl = if need_leading_nl { "\n" } else { "" };
            let suffix_nl = if need_trailing_nl { "\n" } else { "" };
            // If non-empty single-line selection starts mid-line in Markdown, put fence on its own line.
            let mid_line_nl = if !html_mode && !selected.is_empty() && !current[line_start..sel_start].is_empty() {
                "\n"
            } else {
                ""
            };
            let lead = if !mid_line_nl.is_empty() { mid_line_nl } else { prefix_nl };
            let snippet = format!("{lead}{open}{inner}{close}{suffix_nl}");
            let mut text = String::with_capacity(current.len() + snippet.len());
            text.push_str(before);
            text.push_str(&snippet);
            text.push_str(after);
            let _ = line_end;
            let ns = sel_start + lead.len() + open.len();
            FormatEditResult {
                text,
                sel_start: ns,
                sel_end: ns + inner.len(),
            }
        }
        "hr" => {
            let hr = if html_mode { "<hr/>" } else { "---" };
            let line_start = current[..sel_start].rfind('\n').map_or(0, |p| p + 1);
            let lead = if !current[line_start..sel_start].trim().is_empty() {
                "\n\n"
            } else if sel_start > 0 && !before.ends_with("\n\n") && !html_mode {
                "\n"
            } else {
                ""
            };
            let trail = if after.is_empty() { "\n" } else if after.starts_with('\n') { "" } else { "\n" };
            let snippet = format!("{lead}{hr}{trail}");
            let mut text = String::with_capacity(current.len() + snippet.len());
            text.push_str(before);
            text.push_str(&snippet);
            text.push_str(after);
            let caret = sel_start + snippet.len();
            FormatEditResult {
                text,
                sel_start: caret,
                sel_end: caret,
            }
        }
        "h1" | "h2" | "h3" | "quote" | "list" | "olist" | "task" | "indent" | "outdent" => {
            if html_mode && !matches!(op, "indent" | "outdent") {
                let inner_fallback = match op {
                    "h1" | "h2" | "h3" => tr(zh, "标题", "Heading"),
                    "quote" => tr(zh, "引用内容", "Quote"),
                    "list" | "olist" => tr(zh, "列表项", "List item"),
                    "task" => tr(zh, "待办事项", "Task item"),
                    _ => "",
                };
                let body = if selected.is_empty() { inner_fallback } else { selected };
                let (open, close) = match op {
                    "h1" => ("<h1>", "</h1>"),
                    "h2" => ("<h2>", "</h2>"),
                    "h3" => ("<h3>", "</h3>"),
                    "quote" => ("<blockquote>", "</blockquote>"),
                    "list" => ("<ul>\n  <li>", "</li>\n</ul>"),
                    "olist" => ("<ol>\n  <li>", "</li>\n</ol>"),
                    "task" => ("<ul>\n  <li>☐ ", "</li>\n</ul>"),
                    _ => ("", ""),
                };
                let lead = if !before.is_empty() && !before.ends_with('\n') { "\n" } else { "" };
                let trail = if !after.is_empty() && !after.starts_with('\n') { "\n" } else { "" };
                let snippet = format!("{lead}{open}{body}{close}{trail}");
                let mut text = String::with_capacity(current.len() + snippet.len());
                text.push_str(before);
                text.push_str(&snippet);
                text.push_str(after);
                let ns = sel_start + lead.len() + open.len();
                return FormatEditResult {
                    text,
                    sel_start: ns,
                    sel_end: ns + body.len(),
                };
            }

            let line_start = current[..sel_start].rfind('\n').map_or(0, |p| p + 1);
            let effective_end = if sel_end > sel_start && current[..sel_end].ends_with('\n') {
                sel_end - 1
            } else {
                sel_end
            };
            let line_end = current[effective_end..]
                .find('\n')
                .map_or(current.len(), |p| effective_end + p);
            let block = &current[line_start..line_end];
            let lines: Vec<&str> = block.split('\n').collect();
            let single_line = lines.len() == 1;

            let mut out_lines: Vec<String> = Vec::with_capacity(lines.len());
            let mut new_start = sel_start;
            let mut new_end = sel_end;

            match op {
                "h1" | "h2" | "h3" => {
                    let target = match op {
                        "h1" => "# ",
                        "h2" => "## ",
                        _ => "### ",
                    };
                    let all_match = lines
                        .iter()
                        .filter(|l| single_line || !l.trim().is_empty())
                        .all(|l| l.starts_with(target));
                    for l in &lines {
                        if !single_line && l.trim().is_empty() {
                            out_lines.push((*l).to_owned());
                        } else if all_match {
                            out_lines.push(l.strip_prefix(target).unwrap_or(l).to_owned());
                        } else {
                            out_lines.push(format!("{target}{}", strip_heading_prefix(l)));
                        }
                    }
                }
                "quote" => {
                    let all_match = lines
                        .iter()
                        .filter(|l| single_line || !l.trim().is_empty())
                        .all(|l| l.starts_with("> "));
                    for l in &lines {
                        if !single_line && l.trim().is_empty() {
                            out_lines.push((*l).to_owned());
                        } else if all_match {
                            out_lines.push(l.strip_prefix("> ").unwrap_or(l).to_owned());
                        } else {
                            out_lines.push(format!("> {l}"));
                        }
                    }
                }
                "list" => {
                    let all_match = lines
                        .iter()
                        .filter(|l| single_line || !l.trim().is_empty())
                        .all(|l| {
                            strip_task_prefix_edit(l).is_none()
                                && (l.starts_with("- ") || l.starts_with("* "))
                        });
                    for l in &lines {
                        if !single_line && l.trim().is_empty() {
                            out_lines.push((*l).to_owned());
                        } else if all_match {
                            out_lines.push(
                                l.strip_prefix("- ")
                                    .or_else(|| l.strip_prefix("* "))
                                    .unwrap_or(l)
                                    .to_owned(),
                            );
                        } else {
                            out_lines.push(format!("- {l}"));
                        }
                    }
                }
                "olist" => {
                    let all_match = lines
                        .iter()
                        .filter(|l| single_line || !l.trim().is_empty())
                        .all(|l| parse_ordered_prefix(l).is_some());
                    let mut n = 1usize;
                    for l in &lines {
                        if !single_line && l.trim().is_empty() {
                            out_lines.push((*l).to_owned());
                        } else if all_match {
                            let plen = parse_ordered_prefix(l).map_or(0, |(_, p)| p);
                            out_lines.push(l[plen..].to_owned());
                        } else {
                            out_lines.push(format!("{n}. {l}"));
                            n += 1;
                        }
                    }
                }
                "task" => {
                    let all_match = lines
                        .iter()
                        .filter(|l| single_line || !l.trim().is_empty())
                        .all(|l| strip_task_prefix_edit(l).is_some());
                    for l in &lines {
                        if !single_line && l.trim().is_empty() {
                            out_lines.push((*l).to_owned());
                        } else if all_match {
                            let rest = strip_task_prefix_edit(l).map_or(*l, |(_, r)| r);
                            out_lines.push(rest.to_owned());
                        } else {
                            out_lines.push(format!("- [ ] {l}"));
                        }
                    }
                }
                "indent" => {
                    let mut first_delta = 0isize;
                    let mut total_delta = 0isize;
                    for (idx, l) in lines.iter().enumerate() {
                        out_lines.push(format!("  {l}"));
                        if idx == 0 {
                            first_delta = 2;
                        }
                        total_delta += 2;
                    }
                    new_start = (sel_start as isize + first_delta).max(line_start as isize) as usize;
                    new_end = (sel_end as isize + total_delta).max(new_start as isize) as usize;
                }
                "outdent" => {
                    let mut first_delta = 0isize;
                    let mut total_delta = 0isize;
                    for (idx, l) in lines.iter().enumerate() {
                        let stripped = if let Some(r) = l.strip_prefix("  ") {
                            r
                        } else if let Some(r) = l.strip_prefix('\t') {
                            r
                        } else if let Some(r) = l.strip_prefix(' ') {
                            r
                        } else {
                            *l
                        };
                        let removed = (l.len() - stripped.len()) as isize;
                        out_lines.push(stripped.to_owned());
                        if idx == 0 {
                            first_delta = -removed;
                        }
                        total_delta -= removed;
                    }
                    new_start = (sel_start as isize + first_delta).max(line_start as isize) as usize;
                    new_end = (sel_end as isize + total_delta).max(new_start as isize) as usize;
                }
                _ => {}
            }

            let replaced = out_lines.join("\n");
            let mut text = String::with_capacity(current.len() + replaced.len());
            text.push_str(&current[..line_start]);
            text.push_str(&replaced);
            text.push_str(&current[line_end..]);

            if !matches!(op, "indent" | "outdent") {
                if sel_start == sel_end {
                    let caret = if single_line {
                        let delta = replaced.len() as isize - block.len() as isize;
                        (sel_start as isize + delta).clamp(line_start as isize, (line_start + replaced.len()) as isize) as usize
                    } else {
                        line_start + replaced.len()
                    };
                    new_start = caret;
                    new_end = caret;
                } else {
                    new_start = line_start;
                    new_end = line_start + replaced.len();
                }
            } else {
                new_start = clamp_char_boundary(&text, new_start);
                new_end = clamp_char_boundary(&text, new_end);
            }

            FormatEditResult {
                text,
                sel_start: new_start,
                sel_end: new_end,
            }
        }
        _ => FormatEditResult {
            text: current.to_owned(),
            sel_start,
            sel_end,
        },
    }
}

/// Continues Markdown lists, tasks, and quotes on Enter, or strips an empty marker to exit.
pub fn apply_smart_enter(
    current: &str,
    anchor: usize,
    cursor: usize,
    html_mode: bool,
) -> Option<FormatEditResult> {
    if html_mode {
        return None;
    }
    let a = clamp_char_boundary(current, anchor);
    let c = clamp_char_boundary(current, cursor);
    if a != c {
        return None;
    }
    let line_start = current[..c].rfind('\n').map_or(0, |p| p + 1);
    let line_end = current[c..].find('\n').map_or(current.len(), |p| c + p);
    let before_cursor = &current[line_start..c];
    let after_cursor = &current[c..line_end];

    let indent_len = before_cursor
        .bytes()
        .take_while(|&b| b == b' ' || b == b'\t')
        .count();
    let indent = &before_cursor[..indent_len];
    let rest = &before_cursor[indent_len..];

    let (marker_len, next_prefix): (usize, String) = if let Some((p, _)) = strip_task_prefix_edit(rest) {
        (p.len(), "- [ ] ".to_owned())
    } else if rest.starts_with("- ") {
        (2, "- ".to_owned())
    } else if rest.starts_with("* ") {
        (2, "* ".to_owned())
    } else if rest.starts_with("> ") {
        (2, "> ".to_owned())
    } else if let Some((num, plen)) = parse_ordered_prefix(rest) {
        (plen, format!("{}. ", num + 1))
    } else {
        return None;
    };

    let content_before = &rest[marker_len..];
    if content_before.trim().is_empty() && after_cursor.trim().is_empty() {
        let mut text = String::with_capacity(current.len());
        text.push_str(&current[..line_start]);
        text.push_str(&current[c..]);
        return Some(FormatEditResult {
            text,
            sel_start: line_start,
            sel_end: line_start,
        });
    }

    let insert = format!("\n{indent}{next_prefix}");
    let mut text = String::with_capacity(current.len() + insert.len());
    text.push_str(&current[..c]);
    text.push_str(&insert);
    text.push_str(&current[c..]);
    let caret = c + insert.len();
    Some(FormatEditResult {
        text,
        sel_start: caret,
        sel_end: caret,
    })
}

/// Formats the compact editor status line shown at the bottom of `RichTextEditor`.
pub fn format_editor_status(text: &str, image_count: usize, html_mode: bool, zh: bool) -> String {
    let chars = text.chars().count();
    let lines = if text.is_empty() {
        0
    } else {
        text.lines().count().max(1)
    };
    let mode = if html_mode { "HTML" } else { "Markdown" };
    if zh {
        if image_count > 0 {
            format!("{chars} 字 · {lines} 行 · {mode} · {image_count} 张图")
        } else {
            format!("{chars} 字 · {lines} 行 · {mode}")
        }
    } else if image_count > 0 {
        format!("{chars} chars · {lines} lines · {mode} · {image_count} img")
    } else {
        format!("{chars} chars · {lines} lines · {mode}")
    }
}

/// Appends a rich-text formatting snippet for the channel description toolbar in Markdown or HTML mode.
pub fn apply_desc_format_snippet(current: &str, op: &str, html_mode: bool, zh: bool) -> String {
    apply_markdown_format_at_selection(current, current.len(), current.len(), op, html_mode, zh).text
}

pub fn sync_channel_modal_other_list(
    app: &AppWindow,
    snap: &UiSnapshot,
    current_ch_id: u32,
    link_other_ids: &mut Vec<u32>,
) {
    let cur_idx = app.get_cm_link_target_idx().max(0) as usize;
    let prev_target = link_other_ids.get(cur_idx).copied();
    let others: Vec<&ChannelView> = ordered_channels(snap)
        .into_iter()
        .filter(|c| c.id != current_ch_id)
        .collect();
    let other_ids: Vec<u32> = others.iter().map(|c| c.id).collect();
    let other_names: Vec<SharedString> = others
        .iter()
        .map(|c| SharedString::from(format!("{} (#{})", c.name, c.id)))
        .collect();
    let next_idx = prev_target
        .and_then(|tid| others.iter().position(|c| c.id == tid))
        .unwrap_or(0);
    let next_val = other_names.get(next_idx).cloned().unwrap_or_default();
    sync_model_rc(&app.get_cm_other_channel_names(), other_names, |m| {
        app.set_cm_other_channel_names(m)
    });
    app.set_cm_link_target_idx(next_idx as i32);
    app.set_cm_link_target_val(next_val);
    *link_other_ids = other_ids;
}

pub fn is_channel_descendant(snap: &UiSnapshot, candidate: u32, ancestor: u32) -> bool {
    let mut cur = candidate;
    let mut seen = HashSet::new();
    while let Some(ch) = snap.channels.get(&cur) {
        if !seen.insert(cur) {
            return false;
        }
        let Some(pid) = ch.parent else {
            return false;
        };
        if pid == ancestor {
            return true;
        }
        if pid == cur {
            return false;
        }
        cur = pid;
    }
    false
}

pub fn sync_channel_modal_parent_list(
    app: &AppWindow,
    snap: &UiSnapshot,
    ch_id: u32,
    parent_ids: &mut Vec<u32>,
    preserve_selection: bool,
) {
    if ch_id == 0 {
        sync_model_rc(&app.get_cm_parent_names(), Vec::new(), |m| {
            app.set_cm_parent_names(m)
        });
        app.set_cm_parent_idx(0);
        app.set_cm_parent_val("".into());
        parent_ids.clear();
        return;
    }
    let cur_idx = app.get_cm_parent_idx().max(0) as usize;
    let prev_parent = if preserve_selection {
        parent_ids.get(cur_idx).copied()
    } else {
        snap.channels.get(&ch_id).and_then(|c| c.parent)
    };
    let current_parent = snap.channels.get(&ch_id).and_then(|c| c.parent);
    let valid: Vec<&ChannelView> = ordered_channels(snap)
        .into_iter()
        .filter(|c| c.id != ch_id && !is_channel_descendant(snap, c.id, ch_id))
        .collect();
    let valid_ids: Vec<u32> = valid.iter().map(|c| c.id).collect();
    let valid_names: Vec<SharedString> = valid
        .iter()
        .map(|c| SharedString::from(format!("{} (#{})", c.name, c.id)))
        .collect();
    let next_idx = prev_parent
        .and_then(|pid| valid.iter().position(|c| c.id == pid))
        .or_else(|| current_parent.and_then(|pid| valid.iter().position(|c| c.id == pid)))
        .unwrap_or(0);
    let next_val = valid_names.get(next_idx).cloned().unwrap_or_default();
    sync_model_rc(&app.get_cm_parent_names(), valid_names, |m| {
        app.set_cm_parent_names(m)
    });
    app.set_cm_parent_idx(next_idx as i32);
    app.set_cm_parent_val(next_val);
    *parent_ids = valid_ids;
}

pub fn open_channel_modal(
    app: &AppWindow,
    snap: &UiSnapshot,
    ch: &ChannelView,
    cm_desc_loaded_src: &mut Option<String>,
    cm_desc_images: &mut Vec<ExtractedRichImage>,
    avatar_cache: &mut HashMap<String, slint::Image>,
) -> Vec<u32> {
    app.set_cm_tab(0);
    app.set_cm_id(ch.id as i32);
    app.set_cm_create_mode(false);
    app.set_cm_edit_desc_dirty(false);
    app.set_cm_edit_desc_preview(false);
    app.set_cm_edit_error("".into());
    app.set_cm_edit_notice("".into());
    app.set_cm_edit_desc_scroll_y(0.0);
    app.set_cm_acl_error("".into());
    *cm_desc_loaded_src = None;
    cm_desc_images.clear();
    sync_model_rc(&app.get_cm_edit_images(), Vec::new(), |m| {
        app.set_cm_edit_images(m)
    });
    sync_model_rc(&app.get_cm_edit_desc_preview_blocks(), Vec::new(), |m| {
        app.set_cm_edit_desc_preview_blocks(m)
    });
    if ch.description_hash.is_some() && ch.description_html.is_none() {
        app.set_cm_edit_desc_html_mode(false);
        app.set_cm_edit_desc("".into());
    }
    sync_channel_modal_live(app, snap, ch, cm_desc_loaded_src, cm_desc_images, avatar_cache);

    let others: Vec<&ChannelView> = ordered_channels(snap)
        .into_iter()
        .filter(|c| c.id != ch.id)
        .collect();
    let other_ids: Vec<u32> = others.iter().map(|c| c.id).collect();
    let other_names: Vec<SharedString> = others
        .iter()
        .map(|c| SharedString::from(format!("{} (#{})", c.name, c.id)))
        .collect();
    let first_name = other_names.first().cloned().unwrap_or_default();
    sync_model_rc(&app.get_cm_other_channel_names(), other_names, |m| {
        app.set_cm_other_channel_names(m)
    });
    app.set_cm_link_target_idx(0);
    app.set_cm_link_target_val(first_name);

    let mut parent_ids = Vec::new();
    sync_channel_modal_parent_list(app, snap, ch.id, &mut parent_ids, false);

    app.set_cm_edit_name(ch.name.clone().into());
    app.set_cm_edit_pos(ch.position.to_string().into());
    app.set_cm_edit_max_users(ch.max_users.unwrap_or(0).to_string().into());
    app.set_cm_edit_temp(false);

    // Always wait for the fresh server ACL response when opening ChannelModal
    sync_acl_model(app, None);

    app.invoke_dismiss_overlays();
    app.set_active_modal("channel-menu".into());
    other_ids
}

pub fn perm_mask_labels_i18n(mask: u32, zh: bool) -> String {
    const FLAGS: [(u32, &str, &str); 13] = [
        (0x00001, "Write", "管理"),
        (0x00002, "Traverse", "遍历"),
        (0x00004, "Enter", "进入"),
        (0x00008, "Speak", "发言"),
        (0x00010, "MuteDeaf", "静音/拒听"),
        (0x00020, "Move", "移动"),
        (0x00040, "MakeCh", "建频道"),
        (0x00080, "Link", "链接"),
        (0x00100, "Whisper", "耳语"),
        (0x00200, "Text", "文字"),
        (0x00400, "TempCh", "临时频道"),
        (0x00800, "Listen", "旁听"),
        (0x10000, "Kick", "踢人"),
    ];
    let mut parts = Vec::new();
    for (bit, en, cn) in FLAGS {
        if (mask & bit) != 0 {
            parts.push(tr(zh, cn, en));
        }
    }
    if (mask & 0x2_0000) != 0 {
        parts.push(tr(zh, "封禁", "Ban"));
    }
    if (mask & 0x4_0000) != 0 {
        parts.push(tr(zh, "注册", "Reg"));
    }
    if parts.is_empty() {
        format!("0x{mask:X}")
    } else {
        parts.join(", ")
    }
}

pub fn perm_mask_labels(mask: u32) -> String {
    perm_mask_labels_i18n(mask, false)
}

fn format_acl_group_label(group: &str) -> String {
    let trimmed = group.trim();
    if trimmed.starts_with('@') {
        return trimmed.to_owned();
    }
    let core = trimmed
        .strip_prefix('!')
        .unwrap_or(trimmed)
        .strip_prefix('~')
        .unwrap_or(trimmed.strip_prefix('!').unwrap_or(trimmed));
    if matches!(core, "all" | "auth" | "in" | "out" | "sub") {
        format!("@{trimmed}")
    } else {
        trimmed.to_owned()
    }
}

fn resolve_acl_user_label(uid: u32, snap: Option<&UiSnapshot>, zh: bool) -> String {
    if let Some(s) = snap {
        if let Some(name) = s.acl_user_names.get(&uid).filter(|n| !n.is_empty()) {
            return format!("{name} (#{uid})");
        }
        if let Some(reg) = s.registered_users.iter().find(|r| r.user_id == uid)
            && !reg.name.is_empty()
        {
            return format!("{} (#{uid})", reg.name);
        }
        if let Some(u) = s.users.values().find(|u| u.user_id == Some(uid))
            && !u.name.is_empty()
        {
            return format!("{} (#{uid})", u.name);
        }
    }
    if zh {
        format!("成员 #{uid}")
    } else {
        format!("User #{uid}")
    }
}

pub fn format_acl_rule_model_with_names(
    index: usize,
    r: &AclRuleView,
    snap: Option<&UiSnapshot>,
    zh: bool,
) -> AclRuleModel {
    let target = match (&r.group, r.user_id) {
        (Some(g), _) => format_acl_group_label(g),
        (None, Some(uid)) => resolve_acl_user_label(uid, snap, zh),
        _ => tr(zh, "所有人", "Everyone").to_owned(),
    };
    let mut flags = Vec::new();
    if r.inherited {
        flags.push(tr(zh, "继承", "Inherited"));
    }
    if r.apply_here {
        flags.push(tr(zh, "当前", "Here"));
    }
    if r.apply_subs {
        flags.push(tr(zh, "子频道", "Subs"));
    }
    let mut perm_parts = Vec::new();
    if r.grant != 0 {
        perm_parts.push(format!(
            "{}: {}",
            tr(zh, "允许", "Allow"),
            perm_mask_labels_i18n(r.grant, zh)
        ));
    }
    if r.deny != 0 {
        perm_parts.push(format!(
            "{}: {}",
            tr(zh, "拒绝", "Deny"),
            perm_mask_labels_i18n(r.deny, zh)
        ));
    }
    if perm_parts.is_empty() {
        perm_parts.push(tr(zh, "未设置权限", "No permissions set").to_owned());
    }
    AclRuleModel {
        index: index as i32,
        target: SharedString::from(target),
        flags: SharedString::from(flags.join(" · ")),
        perms: SharedString::from(perm_parts.join(" · ")),
        inherited: r.inherited,
    }
}

pub fn format_acl_rule_model_i18n(index: usize, r: &AclRuleView, zh: bool) -> AclRuleModel {
    format_acl_rule_model_with_names(index, r, None, zh)
}

pub fn format_acl_rule_model(index: usize, r: &AclRuleView) -> AclRuleModel {
    format_acl_rule_model_i18n(index, r, false)
}

pub fn sync_acl_model_with_names(
    app: &AppWindow,
    acl: Option<&AclView>,
    snap: Option<&UiSnapshot>,
) {
    let zh = app.global::<crate::I18n>().get_zh();
    if let Some(acl) = acl {
        app.set_cm_acl_loaded(true);
        app.set_cm_acl_error("".into());
        app.set_cm_acl_inherit(acl.inherit_acls);
        let rules: Vec<AclRuleModel> = acl
            .acls
            .iter()
            .enumerate()
            .map(|(i, r)| format_acl_rule_model_with_names(i, r, snap, zh))
            .collect();
        sync_model_rc(&app.get_acl_rules(), rules, |m| app.set_acl_rules(m));
    } else {
        app.set_cm_acl_loaded(false);
        app.set_cm_acl_inherit(true);
        sync_model_rc(&app.get_acl_rules(), Vec::new(), |m| app.set_acl_rules(m));
    }
}

pub fn sync_acl_model(app: &AppWindow, acl: Option<&AclView>) {
    sync_acl_model_with_names(app, acl, None);
}

pub fn read_new_acl_rule_from_ui(app: &AppWindow, is_grant: bool) -> Option<AclRuleView> {
    let raw_target = app.get_acl_new_target();
    let target = raw_target.trim();
    if target.is_empty() {
        return None;
    }
    let mut mask = 0u32;
    if app.get_acl_perm_write() {
        mask |= 0x1;
    }
    if app.get_acl_perm_traverse() {
        mask |= 0x2;
    }
    if app.get_acl_perm_enter() {
        mask |= 0x4;
    }
    if app.get_acl_perm_speak() {
        mask |= 0x8;
    }
    if app.get_acl_perm_mute() {
        mask |= 0x10;
    }
    if app.get_acl_perm_move() {
        mask |= 0x20;
    }
    if app.get_acl_perm_make_ch() {
        mask |= 0x40;
    }
    if app.get_acl_perm_link() {
        mask |= 0x80;
    }
    if app.get_acl_perm_whisper() {
        mask |= 0x100;
    }
    if app.get_acl_perm_text() {
        mask |= 0x200;
    }
    if app.get_acl_perm_temp() {
        mask |= 0x400;
    }
    if app.get_acl_perm_listen() {
        mask |= 0x800;
    }
    if mask == 0 {
        return None;
    }
    let (user_id, group) = if let Some(num) = target.strip_prefix('#') {
        if let Ok(uid) = num.trim().parse::<u32>() {
            (Some(uid), None)
        } else {
            let norm = normalize_acl_group_target(target);
            if norm.is_empty() {
                return None;
            }
            (None, Some(norm))
        }
    } else if let Ok(uid) = target.parse::<u32>() {
        (Some(uid), None)
    } else {
        let norm = normalize_acl_group_target(target);
        if norm.is_empty() {
            return None;
        }
        (None, Some(norm))
    };

    Some(AclRuleView {
        apply_here: app.get_acl_new_here(),
        apply_subs: app.get_acl_new_subs(),
        inherited: false,
        user_id,
        group,
        grant: if is_grant { mask } else { 0 },
        deny: if is_grant { 0 } else { mask },
    })
}

pub fn format_ban_duration_i18n(secs: u32, zh: bool) -> String {
    if secs == 0 {
        tr(zh, "永久", "Permanent").to_owned()
    } else if secs >= 3600 {
        if zh {
            format!("{} 小时", secs / 3600)
        } else {
            format!("{}h", secs / 3600)
        }
    } else if zh {
        format!("{} 分钟", (secs / 60).max(1))
    } else {
        format!("{}m", (secs / 60).max(1))
    }
}

pub fn format_ban_duration(secs: u32) -> String {
    format_ban_duration_i18n(secs, false)
}

pub fn sync_ban_list_model(app: &AppWindow, bans: &[BanView]) {
    let zh = app.global::<crate::I18n>().get_zh();
    let models: Vec<BanEntryModel> = bans
        .iter()
        .enumerate()
        .map(|(idx, b)| {
            let hash_preview = if b.hash.chars().count() > 12 {
                let prefix: String = b.hash.chars().take(12).collect();
                format!("{prefix}…")
            } else {
                b.hash.clone()
            };
            let start_text = if !b.start.is_empty() {
                b.start.as_str()
            } else {
                b.raw_start.as_str()
            };
            BanEntryModel {
                index: idx as i32,
                name: SharedString::from(b.name.as_str()),
                address: SharedString::from(format!("{}/{}", b.address, b.mask)),
                reason: SharedString::from(b.reason.as_str()),
                duration_text: SharedString::from(format_ban_duration_i18n(b.duration, zh)),
                hash: SharedString::from(hash_preview),
                start_text: SharedString::from(start_text),
            }
        })
        .collect();
    sync_model_rc(&app.get_ban_entries(), models, |m| app.set_ban_entries(m));
}

pub fn localize_server_list_error(err: &str, is_ban_list: bool, zh: bool) -> String {
    if err.contains("Not connected") {
        return if is_ban_list {
            tr(
                zh,
                "未连接到服务器，无法读取封禁列表。",
                "Not connected to server; cannot load ban list.",
            )
            .to_owned()
        } else {
            tr(
                zh,
                "未连接到服务器，无法读取已注册用户列表。",
                "Not connected to server; cannot load registered users.",
            )
            .to_owned()
        };
    }
    if err.contains("Permission denied")
        || err.contains("Register")
        || err.contains("Ban")
        || err.contains("SuperUser")
        || err.contains("Write")
    {
        return if is_ban_list {
            if zh {
                format!("没有查看或修改封禁列表的权限（需要根频道 Ban 权限）：{err}")
            } else {
                format!("Insufficient permission to inspect/edit ban list (Ban required): {err}")
            }
        } else if zh {
            format!("没有查看或管理已注册用户的权限（需要根频道 Register 权限）：{err}")
        } else {
            format!(
                "Insufficient permission to inspect/manage registered users (Register required): {err}"
            )
        };
    }
    if err.contains("UserName") || err.contains("Invalid") {
        return if zh {
            format!("用户名不合法或已被占用：{err}")
        } else {
            format!("Invalid or duplicate username: {err}")
        };
    }
    if zh {
        format!("操作失败：{err}")
    } else {
        format!("Request failed: {err}")
    }
}

pub fn sync_server_hub_models(
    app: &AppWindow,
    snap: &UiSnapshot,
    avatar_cache: &mut HashMap<String, slint::Image>,
) {
    let zh = app.global::<crate::I18n>().get_zh();
    let own_user = snap.own_session.and_then(|sid| snap.users.get(&sid));
    let online_reg_count = snap.users.values().filter(|u| u.user_id.is_some()).count();

    let info_text = if let Some(si) = &snap.server_info {
        let mut lines = Vec::new();
        let endpoint = format!("{}:{}", si.host, si.port);
        let server_name = match &snap.status {
            ConnectionStatus::Connected { server_name, .. }
                if !server_name.is_empty() && server_name != &endpoint =>
            {
                Some(server_name.as_str())
            }
            _ => None,
        };
        let max_bw = si
            .max_bandwidth_bps
            .filter(|&b| b > 0)
            .map_or_else(|| tr(zh, "不限", "Unlimited").to_owned(), |b| format!("{} kbps", b / 1000));
        let max_u = si
            .max_users
            .filter(|&m| m > 0)
            .map_or_else(|| tr(zh, "不限", "Unlimited").to_owned(), |m| m.to_string());
        let max_msg = si
            .max_message_length
            .filter(|&m| m > 0)
            .map_or_else(
                || tr(zh, "不限", "Unlimited").to_owned(),
                |m| if zh { format!("{m} 字符") } else { format!("{m} chars") },
            );
        let max_img = si
            .max_image_message_length
            .filter(|&m| m > 0)
            .map_or_else(
                || tr(zh, "不限", "Unlimited").to_owned(),
                |m| format!("{} KB", m.div_ceil(1024)),
            );
        let tr_str = match snap.transport {
            TransportKind::Udp => "UDP",
            TransportKind::TcpTunnel => "TCP",
            TransportKind::None => "--",
        };
        let rtt_str = snap
            .udp_rtt_ms
            .map_or_else(|| "--".to_owned(), |ms| format!("{ms} ms"));
        let reg_line = if snap.registered_users_loaded {
            if zh {
                format!("{} 人", snap.registered_users.len())
            } else {
                format!("{} total", snap.registered_users.len())
            }
        } else if zh {
            format!("在线已注册 {online_reg_count}（切换“注册用户”查询完整列表）")
        } else {
            format!("{online_reg_count} online registered (open Users tab for full list)")
        };
        let account_str = if let Some(me) = own_user {
            if let Some(uid) = me.user_id {
                if zh {
                    format!("{}（已注册 #{uid}）", me.name)
                } else {
                    format!("{} (Registered #{uid})", me.name)
                }
            } else if zh {
                format!("{}（访客）", me.name)
            } else {
                format!("{} (Guest)", me.name)
            }
        } else {
            tr(zh, "未知", "Unknown").to_owned()
        };
        let root_perm_str = snap
            .root_permissions
            .map(|p| perm_mask_labels_i18n(p, zh));

        if zh {
            if let Some(sn) = server_name {
                lines.push(format!("名称：{sn}"));
            }
            lines.push(format!("地址：{endpoint}"));
            lines.push(format!(
                "版本：{} ({})",
                si.version.as_deref().unwrap_or("未知"),
                si.release.as_deref().unwrap_or("Murmur")
            ));
            if let Some(os) = &si.os {
                lines.push(format!("系统：{os}"));
            }
            lines.push(format!(
                "在线人数：{} / {max_u} · 频道数：{}",
                snap.users.len(),
                snap.channels.len()
            ));
            lines.push(format!("注册用户：{reg_line}"));
            lines.push(format!("当前账户：{account_str}"));
            if let Some(rp) = root_perm_str {
                lines.push(format!("根频道权限：{rp}"));
            }
            lines.push(format!(
                "传输：{tr_str} · 延迟：{rtt_str} · 丢包：{:.1}%",
                snap.packet_loss_pct
            ));
            lines.push(format!(
                "上限带宽：{max_bw} · HTML：{} · 允许录音：{}",
                if si.allow_html { "允许" } else { "禁止" },
                if si.recording_allowed { "允许" } else { "禁止" }
            ));
            lines.push(format!("消息上限：{max_msg} · 图片上限：{max_img}"));
            if let Some(issuer) = &si.cert_issuer {
                lines.push(format!("证书签发者：{issuer}"));
            }
            if let Some(sha1) = &si.cert_sha1 {
                lines.push(format!("证书 SHA-1：{sha1}"));
            }
            if let Some(sha256) = &si.cert_sha256 {
                lines.push(format!("证书 SHA-256：{sha256}"));
            }
        } else {
            if let Some(sn) = server_name {
                lines.push(format!("Name: {sn}"));
            }
            lines.push(format!("Endpoint: {endpoint}"));
            lines.push(format!(
                "Version: {} ({})",
                si.version.as_deref().unwrap_or("Unknown"),
                si.release.as_deref().unwrap_or("Murmur")
            ));
            if let Some(os) = &si.os {
                lines.push(format!("Server OS: {os}"));
            }
            lines.push(format!(
                "Users Online: {} / {max_u} | Channels: {}",
                snap.users.len(),
                snap.channels.len()
            ));
            lines.push(format!("Registered Users: {reg_line}"));
            lines.push(format!("Account: {account_str}"));
            if let Some(rp) = root_perm_str {
                lines.push(format!("Root Permissions: {rp}"));
            }
            lines.push(format!(
                "Transport: {tr_str} | RTT: {rtt_str} | Loss: {:.1}%",
                snap.packet_loss_pct
            ));
            lines.push(format!(
                "Max Bandwidth: {max_bw} | HTML: {} | Recording Allowed: {}",
                if si.allow_html { "Yes" } else { "No" },
                if si.recording_allowed { "Yes" } else { "No" }
            ));
            lines.push(format!("Max Text: {max_msg} | Max Image: {max_img}"));
            if let Some(issuer) = &si.cert_issuer {
                lines.push(format!("Cert Issuer: {issuer}"));
            }
            if let Some(sha1) = &si.cert_sha1 {
                lines.push(format!("Cert SHA-1: {sha1}"));
            }
            if let Some(sha256) = &si.cert_sha256 {
                lines.push(format!("Cert SHA-256: {sha256}"));
            }
        }
        lines.join("\n")
    } else {
        tr(zh, "未连接服务器。", "Not connected to a server.").to_owned()
    };
    app.set_server_info_text(info_text.into());

    if let Some(si) = &snap.server_info {
        app.set_sh_has_cert_fp(si.cert_sha256.is_some() || si.cert_sha1.is_some());
        let raw_welcome = si.welcome_text.as_deref().unwrap_or_default();
        let welcome_plain = strip_html_basic(raw_welcome);
        app.set_sh_welcome_text(welcome_plain.into());
        let welcome_blocks =
            build_rich_block_models(raw_welcome, None, &si.welcome_images, avatar_cache);
        sync_model_rc(&app.get_sh_welcome_blocks(), welcome_blocks, |m| {
            app.set_sh_welcome_blocks(m)
        });
        sync_model_rc(
            &app.get_sh_welcome_links(),
            rich_links_vec(&si.welcome_links),
            |m| app.set_sh_welcome_links(m),
        );
        sync_model_rc(
            &app.get_sh_welcome_images(),
            rich_images_vec(&si.welcome_images, avatar_cache),
            |m| app.set_sh_welcome_images(m),
        );
    } else {
        app.set_sh_has_cert_fp(false);
        app.set_sh_welcome_text("".into());
        sync_model_rc(&app.get_sh_welcome_blocks(), Vec::new(), |m| {
            app.set_sh_welcome_blocks(m)
        });
        sync_model_rc(&app.get_sh_welcome_links(), Vec::new(), |m| {
            app.set_sh_welcome_links(m)
        });
        sync_model_rc(&app.get_sh_welcome_images(), Vec::new(), |m| {
            app.set_sh_welcome_images(m)
        });
    }

    app.set_sh_self_registered(own_user.is_some_and(|u| u.user_id.is_some()));

    let tokens: Vec<SharedString> = snap
        .access_tokens
        .iter()
        .map(|t| SharedString::from(t.as_str()))
        .collect();
    sync_model_rc(&app.get_access_tokens(), tokens, |m| {
        app.set_access_tokens(m)
    });

    app.set_sh_ban_loading(snap.ban_list_loading);
    app.set_sh_ban_loaded(snap.ban_list_loaded);
    if let Some(err) = &snap.ban_list_error {
        app.set_sh_ban_error(localize_server_list_error(err, true, zh).into());
    }

    app.set_sh_reg_loading(snap.registered_users_loading);
    app.set_sh_reg_loaded(snap.registered_users_loaded);
    app.set_sh_reg_total_count(snap.registered_users.len() as i32);
    let reg_err = snap
        .registered_users_error
        .as_deref()
        .map(|e| localize_server_list_error(e, false, zh))
        .unwrap_or_default();
    app.set_sh_reg_error(reg_err.into());

    let online_by_uid: HashMap<u32, u32> = snap
        .users
        .values()
        .filter_map(|u| u.user_id.map(|uid| (uid, u.channel_id)))
        .collect();
    let filter_raw = app.get_sh_reg_filter();
    let filter = filter_raw.trim().to_lowercase();
    let mut reg_sorted: Vec<_> = snap.registered_users.iter().collect();
    reg_sorted.sort_by_key(|u| (!online_by_uid.contains_key(&u.user_id), u.user_id));

    let reg_models: Vec<RegisteredUserModel> = reg_sorted
        .into_iter()
        .filter(|u| {
            if filter.is_empty() {
                return true;
            }
            let id_str = u.user_id.to_string();
            let hash_id = format!("#{id_str}");
            u.name.to_lowercase().contains(&filter)
                || id_str.contains(&filter)
                || hash_id.contains(&filter)
        })
        .map(|u| {
            let online_cid = online_by_uid.get(&u.user_id).copied();
            let resolved_cid = online_cid.or(u.last_channel);
            let last_channel = resolved_cid
                .map(|cid| {
                    snap.channels
                        .get(&cid)
                        .map(|c| c.name.clone())
                        .unwrap_or_else(|| format!("#{cid}"))
                })
                .unwrap_or_default();
            RegisteredUserModel {
                user_id: u.user_id as i32,
                name: SharedString::from(u.name.as_str()),
                last_seen: SharedString::from(u.last_seen.as_str()),
                last_channel: SharedString::from(last_channel),
                online: online_cid.is_some(),
            }
        })
        .collect();
    sync_model_rc(&app.get_registered_users(), reg_models, |m| {
        app.set_registered_users(m)
    });

    let mut online_reg: Vec<_> = snap
        .users
        .values()
        .filter_map(|u| u.user_id.map(|uid| (uid, u)))
        .collect();
    online_reg.sort_by_key(|(uid, _)| *uid);
    let online_reg_models: Vec<RegisteredUserModel> = online_reg
        .into_iter()
        .map(|(uid, u)| {
            let ch_name = snap
                .channels
                .get(&u.channel_id)
                .map(|c| c.name.clone())
                .unwrap_or_else(|| format!("#{}", u.channel_id));
            RegisteredUserModel {
                user_id: uid as i32,
                name: SharedString::from(u.name.as_str()),
                last_seen: SharedString::default(),
                last_channel: SharedString::from(ch_name),
                online: true,
            }
        })
        .collect();
    sync_model_rc(&app.get_online_registered_users(), online_reg_models, |m| {
        app.set_online_registered_users(m)
    });

    let ctx_models: Vec<ContextActionRowModel> = snap
        .context_actions
        .iter()
        .map(|ca| {
            let mut scopes = Vec::new();
            if (ca.context & 0x01) != 0 {
                scopes.push(tr(zh, "服务器", "Server"));
            }
            if (ca.context & 0x02) != 0 {
                scopes.push(tr(zh, "频道", "Channel"));
            }
            if (ca.context & 0x04) != 0 {
                scopes.push(tr(zh, "成员", "User"));
            }
            let scope_text = if scopes.is_empty() {
                tr(zh, "服务器", "Server").to_owned()
            } else {
                scopes.join("/")
            };
            ContextActionRowModel {
                action: SharedString::from(ca.action.as_str()),
                label: SharedString::from(ca.text.as_str()),
                scope_text: SharedString::from(scope_text),
            }
        })
        .collect();
    sync_model_rc(&app.get_context_actions(), ctx_models, |m| {
        app.set_context_actions(m)
    });
}

pub fn open_server_hub_modal_tab(
    app: &AppWindow,
    snap: &UiSnapshot,
    tab: i32,
    avatar_cache: &mut HashMap<String, slint::Image>,
) {
    app.set_sh_tab(tab.clamp(0, 4));
    app.set_sh_reg_filter("".into());
    app.set_sh_reg_rename_idx(-1);
    app.set_sh_reg_rename_name("".into());
    app.set_sh_reg_delete_confirm_id(-1);
    app.set_sh_ban_name("".into());
    app.set_sh_ban_addr("".into());
    app.set_sh_ban_mask("32".into());
    app.set_sh_ban_reason("".into());
    app.set_sh_ban_mins("0".into());
    app.set_sh_ban_error("".into());
    app.set_sh_ban_dirty(false);
    sync_server_hub_models(app, snap, avatar_cache);
    sync_ban_list_model(app, &snap.ban_list);
    app.invoke_dismiss_overlays();
    app.set_active_modal("server".into());
}

pub fn open_server_hub_modal(
    app: &AppWindow,
    snap: &UiSnapshot,
    avatar_cache: &mut HashMap<String, slint::Image>,
) {
    open_server_hub_modal_tab(app, snap, 0, avatar_cache);
}

pub fn sync_detail_modal(
    app: &AppWindow,
    snap: &UiSnapshot,
    kind: &str,
    id: u32,
    zh: bool,
    avatar_cache: &mut HashMap<String, slint::Image>,
) {
    match kind {
        "user" => {
            app.set_detail_kind("user".into());
            app.set_detail_id(id as i32);
            if let Some(u) = snap.users.get(&id) {
                app.set_detail_title(u.name.clone().into());
                let ch_name = snap
                    .channels
                    .get(&u.channel_id)
                    .map(|c| c.name.as_str())
                    .unwrap_or("");
                let sub = if u.is_self {
                    format!("{} · #{ch_name}", tr(zh, "我自己", "Self"))
                } else if u.user_id.is_some() {
                    format!("{} · #{ch_name}", tr(zh, "已注册成员", "Registered"))
                } else {
                    format!("#{ch_name}")
                };
                app.set_detail_subtitle(sub.into());
                app.set_detail_text(u.comment.clone().unwrap_or_default().into());
                app.set_detail_local_note(u.local_comment.clone().unwrap_or_default().into());
                let raw_src = u
                    .comment_html
                    .as_deref()
                    .or(u.comment.as_deref())
                    .unwrap_or_default();
                let blocks =
                    build_rich_block_models(raw_src, None, &u.comment_images, avatar_cache);
                sync_model_rc(&app.get_detail_blocks(), blocks, |m| {
                    app.set_detail_blocks(m)
                });
                sync_model_rc(
                    &app.get_detail_links(),
                    rich_links_vec(&u.comment_links),
                    |m| app.set_detail_links(m),
                );
                sync_model_rc(
                    &app.get_detail_images(),
                    rich_images_vec(&u.comment_images, avatar_cache),
                    |m| app.set_detail_images(m),
                );
                app.set_detail_loading(u.comment_hash.is_some() && u.comment_html.is_none());
                app.set_detail_can_edit(u.is_self);
            } else {
                app.set_detail_title(format!("User #{id}").into());
                app.set_detail_subtitle("".into());
                app.set_detail_text("".into());
                app.set_detail_local_note("".into());
                sync_model_rc(&app.get_detail_blocks(), Vec::new(), |m| {
                    app.set_detail_blocks(m)
                });
                sync_model_rc(&app.get_detail_links(), Vec::new(), |m| {
                    app.set_detail_links(m)
                });
                sync_model_rc(&app.get_detail_images(), Vec::new(), |m| {
                    app.set_detail_images(m)
                });
                app.set_detail_loading(false);
                app.set_detail_can_edit(false);
            }
        }
        "server" => {
            app.set_detail_kind("server".into());
            app.set_detail_id(0);
            if let Some(si) = &snap.server_info {
                app.set_detail_title(format!("{}:{}", si.host, si.port).into());
                app.set_detail_subtitle(
                    si.release.as_deref().unwrap_or("Mumble Server").into(),
                );
                let raw_welcome = si.welcome_text.as_deref().unwrap_or_default();
                let plain = strip_html_basic(raw_welcome);
                app.set_detail_text(plain.into());
                let blocks =
                    build_rich_block_models(raw_welcome, None, &si.welcome_images, avatar_cache);
                sync_model_rc(&app.get_detail_blocks(), blocks, |m| {
                    app.set_detail_blocks(m)
                });
                sync_model_rc(
                    &app.get_detail_links(),
                    rich_links_vec(&si.welcome_links),
                    |m| app.set_detail_links(m),
                );
                sync_model_rc(
                    &app.get_detail_images(),
                    rich_images_vec(&si.welcome_images, avatar_cache),
                    |m| app.set_detail_images(m),
                );
            } else {
                app.set_detail_title(tr(zh, "服务器欢迎信息", "Server Details").into());
                app.set_detail_subtitle("".into());
                app.set_detail_text("".into());
                sync_model_rc(&app.get_detail_blocks(), Vec::new(), |m| {
                    app.set_detail_blocks(m)
                });
                sync_model_rc(&app.get_detail_links(), Vec::new(), |m| {
                    app.set_detail_links(m)
                });
                sync_model_rc(&app.get_detail_images(), Vec::new(), |m| {
                    app.set_detail_images(m)
                });
            }
            app.set_detail_local_note("".into());
            app.set_detail_loading(false);
            app.set_detail_can_edit(false);
        }
        _ => {
            app.set_detail_kind("channel".into());
            app.set_detail_id(id as i32);
            if let Some(ch) = snap.channels.get(&id) {
                app.set_detail_title(ch.name.clone().into());
                let sub = if let Some(max_u) = ch.max_users.filter(|&m| m > 0) {
                    format!(
                        "#{} · {}/{} {}",
                        ch.id,
                        ch.user_count,
                        max_u,
                        tr(zh, "成员", "users")
                    )
                } else {
                    format!("#{} · {} {}", ch.id, ch.user_count, tr(zh, "成员", "users"))
                };
                app.set_detail_subtitle(sub.into());
                app.set_detail_text(ch.description.clone().unwrap_or_default().into());
                app.set_detail_local_note("".into());
                let raw_src = ch
                    .description_html
                    .as_deref()
                    .or(ch.description.as_deref())
                    .unwrap_or_default();
                let blocks =
                    build_rich_block_models(raw_src, None, &ch.description_images, avatar_cache);
                sync_model_rc(&app.get_detail_blocks(), blocks, |m| {
                    app.set_detail_blocks(m)
                });
                sync_model_rc(
                    &app.get_detail_links(),
                    rich_links_vec(&ch.description_links),
                    |m| app.set_detail_links(m),
                );
                sync_model_rc(
                    &app.get_detail_images(),
                    rich_images_vec(&ch.description_images, avatar_cache),
                    |m| app.set_detail_images(m),
                );
                app.set_detail_loading(ch.description_hash.is_some() && ch.description_html.is_none());
                app.set_detail_can_edit(true);
            } else {
                app.set_detail_title(format!("Channel #{id}").into());
                app.set_detail_subtitle("".into());
                app.set_detail_text("".into());
                app.set_detail_local_note("".into());
                sync_model_rc(&app.get_detail_blocks(), Vec::new(), |m| {
                    app.set_detail_blocks(m)
                });
                sync_model_rc(&app.get_detail_links(), Vec::new(), |m| {
                    app.set_detail_links(m)
                });
                sync_model_rc(&app.get_detail_images(), Vec::new(), |m| {
                    app.set_detail_images(m)
                });
                app.set_detail_loading(false);
                app.set_detail_can_edit(false);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn markdown_format_wrap_unwrap_and_cjk_offsets() {
        let src = "你好世界";
        let r1 = apply_markdown_format_at_selection(src, 0, 6, "bold", false, true);
        assert_eq!(r1.text, "**你好**世界");
        assert!(r1.text.is_char_boundary(r1.sel_start));
        assert!(r1.text.is_char_boundary(r1.sel_end));
        assert_eq!(&r1.text[r1.sel_start..r1.sel_end], "你好");

        // Unwrap when delimiters are immediately outside selection
        let r2 = apply_markdown_format_at_selection(&r1.text, r1.sel_start, r1.sel_end, "bold", false, true);
        assert_eq!(r2.text, "你好世界");
        assert_eq!(&r2.text[r2.sel_start..r2.sel_end], "你好");

        // Italic must not mis-unwrap bold stars
        let r_it = apply_markdown_format_at_selection(&r1.text, r1.sel_start, r1.sel_end, "italic", false, true);
        assert_eq!(r_it.text, "***你好***世界");
        let r_it_back = apply_markdown_format_at_selection(
            &r_it.text,
            r_it.sel_start,
            r_it.sel_end,
            "italic",
            false,
            true,
        );
        assert_eq!(r_it_back.text, "**你好**世界");

        // Unwrap when delimiters are inside selection
        let r3 = apply_markdown_format_at_selection("~~删除~~", 0, "~~删除~~".len(), "strike", false, true);
        assert_eq!(r3.text, "删除");
        assert_eq!(&r3.text[r3.sel_start..r3.sel_end], "删除");

        // Inline code empty selection selects placeholder
        let r4 = apply_markdown_format_at_selection("a b", 2, 2, "inline-code", false, false);
        assert_eq!(r4.text, "a `code`b");
        assert_eq!(&r4.text[r4.sel_start..r4.sel_end], "code");

        // Mid-character byte offset clamps safely
        let r5 = apply_markdown_format_at_selection("你好", 1, 4, "strike", false, true);
        assert!(r5.text.is_char_boundary(r5.sel_start));
        assert!(r5.text.is_char_boundary(r5.sel_end));
        assert_eq!(r5.text, "~~你~~好");
    }

    #[test]
    fn markdown_format_links_headings_lists_and_indent() {
        // Link from plain text selects placeholder URL
        let l1 = apply_markdown_format_at_selection("官网", 0, "官网".len(), "link", false, true);
        assert_eq!(l1.text, "[官网](https://example.com)");
        assert_eq!(&l1.text[l1.sel_start..l1.sel_end], "https://example.com");

        // Link from URL selects label
        let url = "https://github.com/Pycnocline/rustle";
        let l2 = apply_markdown_format_at_selection(url, 0, url.len(), "link", false, false);
        assert_eq!(l2.text, format!("[Link label]({url})"));
        assert_eq!(&l2.text[l2.sel_start..l2.sel_end], "Link label");

        // Heading switch h1 -> h2 -> remove
        let h1 = apply_markdown_format_at_selection("标题", 0, 0, "h1", false, true);
        assert_eq!(h1.text, "# 标题");
        let h2 = apply_markdown_format_at_selection(&h1.text, 2, 2, "h2", false, true);
        assert_eq!(h2.text, "## 标题");
        let h0 = apply_markdown_format_at_selection(&h2.text, 3, 3, "h2", false, true);
        assert_eq!(h0.text, "标题");

        // Multiline list / olist / task / indent / outdent
        let multi = "一\n二";
        let ul = apply_markdown_format_at_selection(multi, 0, multi.len(), "list", false, true);
        assert_eq!(ul.text, "- 一\n- 二");
        let ol = apply_markdown_format_at_selection(multi, 0, multi.len(), "olist", false, true);
        assert_eq!(ol.text, "1. 一\n2. 二");
        let ol_off = apply_markdown_format_at_selection(&ol.text, 0, ol.text.len(), "olist", false, true);
        assert_eq!(ol_off.text, "一\n二");
        let tk = apply_markdown_format_at_selection(multi, 0, multi.len(), "task", false, true);
        assert_eq!(tk.text, "- [ ] 一\n- [ ] 二");
        let ind = apply_markdown_format_at_selection(multi, 0, multi.len(), "indent", false, true);
        assert_eq!(ind.text, "  一\n  二");
        let out = apply_markdown_format_at_selection(&ind.text, 0, ind.text.len(), "outdent", false, true);
        assert_eq!(out.text, "一\n二");

        // HTML mode & code/hr
        let hb = apply_markdown_format_at_selection("hi", 0, 2, "bold", true, false);
        assert_eq!(hb.text, "<b>hi</b>");
        let cd = apply_markdown_format_at_selection("let x = 1;", 0, 10, "code", false, false);
        assert_eq!(cd.text, "```\nlet x = 1;\n```");
        let hr = apply_markdown_format_at_selection("top", 3, 3, "hr", false, false);
        assert_eq!(hr.text, "top\n\n---\n");
    }

    #[test]
    fn smart_enter_continues_and_exits_lists() {
        let s1 = "- item";
        let e1 = apply_smart_enter(s1, s1.len(), s1.len(), false).expect("bullet continue");
        assert_eq!(e1.text, "- item\n- ");
        assert_eq!(e1.sel_start, e1.text.len());

        let s2 = "2. second";
        let e2 = apply_smart_enter(s2, s2.len(), s2.len(), false).expect("ordered continue");
        assert_eq!(e2.text, "2. second\n3. ");

        let s3 = "  - [x] done";
        let e3 = apply_smart_enter(s3, s3.len(), s3.len(), false).expect("task continue");
        assert_eq!(e3.text, "  - [x] done\n  - [ ] ");

        let s4 = "> ";
        let e4 = apply_smart_enter(s4, s4.len(), s4.len(), false).expect("quote exit");
        assert_eq!(e4.text, "");
        assert_eq!(e4.sel_start, 0);

        assert!(apply_smart_enter("plain text", 10, 10, false).is_none());
        assert!(apply_smart_enter("- item", 6, 6, true).is_none());
        assert!(apply_smart_enter("- item", 2, 6, false).is_none());
    }

    #[test]
    fn editor_status_and_styled_blocks_work() {
        assert_eq!(format_editor_status("", 0, false, true), "0 字 · 0 行 · Markdown");
        assert_eq!(
            format_editor_status("你好\nworld", 2, false, true),
            "8 字 · 2 行 · Markdown · 2 张图"
        );
        assert_eq!(
            format_editor_status("<p>hi</p>", 1, true, false),
            "9 chars · 1 lines · HTML · 1 img"
        );

        let mut cache = HashMap::new();
        let md_html = mumble_core::rich_markdown_to_mumble_html(
            "# Title\n\nSee [Rustle](https://github.com/Pycnocline/rustle) **now**\n\n1. First\n2. Second\n\n- [ ] Todo\n- [x] Done",
        );
        let blocks = build_rich_block_models(&md_html, None, &[], &mut cache);
        assert!(blocks.iter().any(|b| b.kind == 0 && b.heading_level == 1));
        assert!(blocks.iter().any(|b| b.kind == 4 && b.has_inline_link));
        assert!(blocks.iter().any(|b| b.kind == 9 && b.list_index == 2));
        assert!(blocks.iter().any(|b| b.kind == 10 && !b.task_checked));
        assert!(blocks.iter().any(|b| b.kind == 10 && b.task_checked));
    }
}
