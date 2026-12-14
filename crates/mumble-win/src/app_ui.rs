use std::cell::RefCell;
use std::collections::HashSet;
use std::rc::Rc;
use std::time::Duration;

use mumble_core::{
    AudioDeviceList, AudioDiagnosticsSnapshot, AudioSettings, ConfigTransmitMode,
    ConnectionStatus, CoreCommand, CoreEngine, PttKeyBind, RxNoiseSuppressionMode,
    TofuDecision, TofuPrompt, TofuReason, TransportKind, TreeRow, UiSnapshot, UserRxPrefs,
    UserView, build_tree_rows,
};
use slint::{CloseRequestResponse, ComponentHandle, ModelRc, SharedString, Timer, TimerMode, VecModel};

use crate::{AppWindow, ChatEntryModel, TreeRowModel};

pub const DEFAULT_DEVICE_LABEL: &str = "Default Device (Automatic Stream Routing)";

pub const TX_MODE_LABELS: [&str; 3] = [
    "Earshot 2.0 AI VAD (Zero-Calibration)",
    "Push-To-Talk (Windows Raw Input)",
    "Continuous",
];

pub const LUFS_CHOICES: [(f32, &str); 4] = [
    (-23.0, "-23 LUFS"),
    (-20.0, "-20 LUFS"),
    (-18.0, "-18 LUFS"),
    (-16.0, "-16 LUFS"),
];

pub const DUCK_CHOICES: [(f32, &str); 3] = [
    (6.0, "-6 dB"),
    (7.0, "-7 dB"),
    (8.0, "-8 dB"),
];

pub const USER_VOL_CHOICES: [(f32, &str); 6] = [
    (0.5, "50%"),
    (0.75, "75%"),
    (1.0, "100%"),
    (1.25, "125%"),
    (1.5, "150%"),
    (2.0, "200%"),
];

pub const USER_NS_LABELS: [&str; 3] = [
    "Off",
    "Light (WebRTC NS)",
    "Heavy (DeepFilterNet3)",
];

#[derive(Debug, Clone)]
pub struct DiagBarMeta {
    pub is_connected: bool,
    pub is_connecting: bool,
    pub is_audio_active: bool,
    pub transport: TransportKind,
    pub udp_rtt_ms: Option<u32>,
    pub packet_loss_pct: f32,
    pub transmit_mode: ConfigTransmitMode,
    pub ptt_key: PttKeyBind,
    pub aec_enabled: bool,
    pub self_mute: bool,
    pub self_deaf: bool,
}

impl Default for DiagBarMeta {
    fn default() -> Self {
        Self {
            is_connected: false,
            is_connecting: false,
            is_audio_active: false,
            transport: TransportKind::None,
            udp_rtt_ms: None,
            packet_loss_pct: 0.0,
            transmit_mode: ConfigTransmitMode::Vad,
            ptt_key: PttKeyBind::RightCtrl,
            aec_enabled: true,
            self_mute: false,
            self_deaf: false,
        }
    }
}

impl DiagBarMeta {
    pub fn from_snapshot(snap: &UiSnapshot, is_audio_active: bool) -> Self {
        Self {
            is_connected: matches!(snap.status, ConnectionStatus::Connected { .. }),
            is_connecting: matches!(snap.status, ConnectionStatus::Connecting { .. }),
            is_audio_active,
            transport: snap.transport,
            udp_rtt_ms: snap.udp_rtt_ms,
            packet_loss_pct: snap.packet_loss_pct,
            transmit_mode: snap.audio_settings.transmit_mode,
            ptt_key: snap.audio_settings.ptt_key,
            aec_enabled: snap.audio_settings.enable_aec3 && snap.audio_settings.loopback_aec_enabled,
            self_mute: snap.self_mute,
            self_deaf: snap.self_deaf,
        }
    }
}

#[derive(Debug, Default)]
pub struct MeterCache {
    rms_norm: Option<f32>,
    peak_norm: Option<f32>,
    tx_active: Option<bool>,
    diag_line: Option<String>,
    silent_alert: Option<bool>,
}

pub fn sync_structural(
    app: &AppWindow,
    snap: &UiSnapshot,
    collapsed: &HashSet<u32>,
    selected: Option<(bool, u32)>,
    tray_available: bool,
) {
    let is_connected = matches!(snap.status, ConnectionStatus::Connected { .. });
    let is_connecting = matches!(snap.status, ConnectionStatus::Connecting { .. });
    let (status_text, status_kind) = match &snap.status {
        ConnectionStatus::Disconnected => ("Offline".to_owned(), 0),
        ConnectionStatus::Connecting { host, port } => (format!("Connecting {host}:{port}..."), 0),
        ConnectionStatus::Connected {
            host,
            port,
            server_name,
        } => {
            let label = if server_name.trim().is_empty() {
                format!("Connected: {host}:{port}")
            } else {
                format!("Connected: {server_name} ({host}:{port})")
            };
            (label, 1)
        }
        ConnectionStatus::Error(err) => (format!("Error: {err}"), 2),
    };

    app.set_is_connected(is_connected);
    app.set_is_connecting(is_connecting);
    app.set_self_mute(snap.self_mute);
    app.set_self_deaf(snap.self_deaf);
    app.set_tray_available(tray_available);
    app.set_status_text(status_text.into());
    app.set_status_kind(status_kind);

    let flat_rows = build_tree_rows(snap, collapsed);
    let mut tree_models = Vec::with_capacity(flat_rows.len());
    for row in flat_rows {
        match row {
            TreeRow::Channel {
                id,
                depth,
                has_children,
                collapsed: is_collapsed,
            } => {
                let Some(ch) = snap.channels.get(&id) else {
                    continue;
                };
                let suffix = if ch.user_count > 0 {
                    format!(" ({})", ch.user_count)
                } else {
                    String::new()
                };
                tree_models.push(TreeRowModel {
                    is_channel: true,
                    id: id as i32,
                    depth: depth as i32,
                    label: SharedString::from(ch.name.as_str()),
                    suffix: SharedString::from(suffix),
                    has_children,
                    collapsed: is_collapsed,
                    is_mine: snap.own_channel_id == Some(id),
                    is_self: false,
                    is_speaking: false,
                    is_muted: false,
                    is_deaf: false,
                    is_priority: false,
                    selected: selected == Some((true, id)),
                });
            }
            TreeRow::User { session, depth } => {
                let Some(user) = snap.users.get(&session) else {
                    continue;
                };
                let suffix = format_user_badges(user);
                tree_models.push(TreeRowModel {
                    is_channel: false,
                    id: session as i32,
                    depth: depth as i32,
                    label: SharedString::from(user.name.as_str()),
                    suffix: SharedString::from(suffix),
                    has_children: false,
                    collapsed: false,
                    is_mine: false,
                    is_self: user.is_self,
                    is_speaking: user.is_speaking,
                    is_muted: user.self_mute
                        || user.server_mute
                        || user.suppressed
                        || user.prefs.local_mute,
                    is_deaf: user.self_deaf || user.server_deaf,
                    is_priority: user.server_priority || user.prefs.local_priority,
                    selected: selected == Some((false, session)),
                });
            }
        }
    }
    app.set_tree_rows(ModelRc::new(VecModel::from(tree_models)));

    let chat_models: Vec<ChatEntryModel> = snap
        .chat_log
        .iter()
        .map(|e| ChatEntryModel {
            timestamp: SharedString::from(e.timestamp.as_str()),
            sender: SharedString::from(e.sender.as_str()),
            text: SharedString::from(e.text.as_str()),
            is_system: e.is_system,
        })
        .collect();
    app.set_chat_entries(ModelRc::new(VecModel::from(chat_models)));
}

fn format_user_badges(user: &UserView) -> String {
    let mut s = String::new();
    if user.is_self {
        s.push_str(" (You)");
    }
    if user.server_priority || user.prefs.local_priority {
        s.push_str(" ★");
    }
    if user.self_deaf || user.server_deaf {
        s.push_str(" [Deaf]");
    } else if user.self_mute || user.server_mute || user.suppressed {
        s.push_str(" [Mute]");
    }
    if user.prefs.local_mute {
        s.push_str(" [LocalMute]");
    }
    match user.prefs.ns_mode {
        RxNoiseSuppressionMode::Off => {}
        RxNoiseSuppressionMode::LightWebRtc => s.push_str(" [NS]"),
        RxNoiseSuppressionMode::HeavyDeepFilter => s.push_str(" [DF3]"),
    }
    s
}

#[inline]
fn db_to_norm(db: f32) -> f32 {
    if !db.is_finite() {
        return 0.0;
    }
    let norm = ((db + 60.0) / 60.0).clamp(0.0, 1.0);
    (norm * 200.0).round() / 200.0
}

pub fn sync_diagnostics(
    app: &AppWindow,
    diag: &AudioDiagnosticsSnapshot,
    meta: &DiagBarMeta,
    cache: &mut MeterCache,
) {
    let (rms_norm, peak_norm, tx_active, diag_line, silent_alert) =
        if !meta.is_connected && !meta.is_connecting && !meta.is_audio_active {
            (
                0.0,
                0.0,
                false,
                "Idle | Standby (0% Audio CPU)".to_owned(),
                false,
            )
        } else {
            let net_part = if meta.is_connected {
                let tr = match meta.transport {
                    TransportKind::Udp => "UDP",
                    TransportKind::TcpTunnel => "TCP Tunnel",
                    TransportKind::None => "Control",
                };
                let rtt = match meta.udp_rtt_ms {
                    Some(ms) => format!("{ms}ms"),
                    None => "--".to_owned(),
                };
                let loss = if meta.packet_loss_pct >= 0.05 {
                    format!(" loss {:.1}%", meta.packet_loss_pct)
                } else {
                    String::new()
                };
                format!("{tr} {rtt}{loss}")
            } else if meta.is_connecting {
                "Connecting".to_owned()
            } else {
                "Mic Preview".to_owned()
            };

            let cap_part = format!(
                "Cap {:.1}kHz/{}ch",
                diag.capture_sample_rate as f32 / 1000.0,
                diag.capture_channels
            );

            let tx_part = if meta.self_deaf {
                "DEAF".to_owned()
            } else if meta.self_mute {
                "MUTED".to_owned()
            } else {
                match meta.transmit_mode {
                    ConfigTransmitMode::Vad => format!(
                        "VAD {:.0}%{}",
                        diag.vad_probability.clamp(0.0, 1.0) * 100.0,
                        if diag.tx_active { " TX" } else { "" }
                    ),
                    ConfigTransmitMode::PushToTalk => format!(
                        "PTT [{}]{}",
                        meta.ptt_key.label(),
                        if diag.tx_active { " TX" } else { "" }
                    ),
                    ConfigTransmitMode::Continuous => "TX Cont".to_owned(),
                }
            };

            let aec_part = if meta.aec_enabled {
                format!(" | AEC ERLE {:.1}dB ({}ms)", diag.aec_erle_db, diag.aec_delay_ms)
            } else {
                String::new()
            };

            let xrun_part = if diag.capture_xruns > 0 || diag.playback_xruns > 0 {
                format!(" | XRun c:{} p:{}", diag.capture_xruns, diag.playback_xruns)
            } else {
                String::new()
            };

            let line = format!("{net_part} | {cap_part} | {tx_part}{aec_part}{xrun_part}");
            let silent = meta.is_audio_active
                && diag.capture_silent_alert
                && !meta.self_mute
                && !meta.self_deaf;
            (
                db_to_norm(diag.input_rms_db),
                db_to_norm(diag.input_peak_db),
                diag.tx_active && !meta.self_mute && !meta.self_deaf,
                line,
                silent,
            )
        };

    if cache.rms_norm != Some(rms_norm) {
        cache.rms_norm = Some(rms_norm);
        app.set_meter_rms_norm(rms_norm);
    }
    if cache.peak_norm != Some(peak_norm) {
        cache.peak_norm = Some(peak_norm);
        app.set_meter_peak_norm(peak_norm);
    }
    if cache.tx_active != Some(tx_active) {
        cache.tx_active = Some(tx_active);
        app.set_tx_active(tx_active);
    }
    if cache.diag_line.as_deref() != Some(diag_line.as_str()) {
        app.set_diag_line(SharedString::from(diag_line.as_str()));
        cache.diag_line = Some(diag_line);
    }
    if cache.silent_alert != Some(silent_alert) {
        cache.silent_alert = Some(silent_alert);
        app.set_silent_alert(silent_alert);
    }
}

pub fn open_connect_modal(app: &AppWindow, host: &str, port: u16, username: &str) {
    let host_val = if host.trim().is_empty() {
        "127.0.0.1"
    } else {
        host.trim()
    };
    let user_val = if username.trim().is_empty() {
        "MumbleUser"
    } else {
        username.trim()
    };
    app.set_conn_host(host_val.into());
    app.set_conn_port(port.to_string().into());
    app.set_conn_username(user_val.into());
    app.set_conn_password("".into());
    app.set_conn_error("".into());
    app.set_active_modal("connect".into());
}

pub fn parse_connect_inputs(
    host: &str,
    port: &str,
    username: &str,
    password: &str,
) -> Result<(String, u16, String, Option<String>), String> {
    let host = host.trim();
    if host.is_empty() {
        return Err("Server host cannot be empty.".to_owned());
    }
    let port_num: u16 = port
        .trim()
        .parse::<u16>()
        .ok()
        .filter(|&p| p > 0)
        .ok_or_else(|| "Port must be an integer between 1 and 65535.".to_owned())?;
    let user = username.trim();
    if user.is_empty() {
        return Err("Username cannot be empty.".to_owned());
    }
    let pw = if password.is_empty() {
        None
    } else {
        Some(password.to_owned())
    };
    Ok((host.to_owned(), port_num, user.to_owned(), pw))
}

pub fn read_connect_from_ui(app: &AppWindow) -> Result<(String, u16, String, Option<String>), String> {
    let host = app.get_conn_host();
    let port = app.get_conn_port();
    let user = app.get_conn_username();
    let pass = app.get_conn_password();
    parse_connect_inputs(&host, &port, &user, &pass)
}

pub fn sync_settings_device_models(
    app: &AppWindow,
    devices: &AudioDeviceList,
    selected_in_id: Option<&str>,
    selected_out_id: Option<&str>,
) {
    let mut in_names = Vec::with_capacity(1 + devices.inputs.len());
    in_names.push(SharedString::from(DEFAULT_DEVICE_LABEL));
    for d in &devices.inputs {
        let label = if d.is_default {
            format!("{} [Default]", d.name)
        } else {
            d.name.clone()
        };
        in_names.push(SharedString::from(label));
    }
    let in_idx = selected_in_id
        .and_then(|id| devices.inputs.iter().position(|d| d.id == id))
        .map(|i| i + 1)
        .unwrap_or(0);
    let in_val = in_names
        .get(in_idx)
        .cloned()
        .unwrap_or_else(|| SharedString::from(DEFAULT_DEVICE_LABEL));
    app.set_in_device_names(ModelRc::new(VecModel::from(in_names)));
    app.set_set_in_dev_idx(in_idx as i32);
    app.set_set_in_dev_val(in_val);

    let mut out_names = Vec::with_capacity(1 + devices.outputs.len());
    out_names.push(SharedString::from(DEFAULT_DEVICE_LABEL));
    for d in &devices.outputs {
        let label = if d.is_default {
            format!("{} [Default]", d.name)
        } else {
            d.name.clone()
        };
        out_names.push(SharedString::from(label));
    }
    let out_idx = selected_out_id
        .and_then(|id| devices.outputs.iter().position(|d| d.id == id))
        .map(|i| i + 1)
        .unwrap_or(0);
    let out_val = out_names
        .get(out_idx)
        .cloned()
        .unwrap_or_else(|| SharedString::from(DEFAULT_DEVICE_LABEL));
    app.set_out_device_names(ModelRc::new(VecModel::from(out_names)));
    app.set_set_out_dev_idx(out_idx as i32);
    app.set_set_out_dev_val(out_val);
}

pub fn open_settings_modal(
    app: &AppWindow,
    snap: &UiSnapshot,
    minimize_to_tray: bool,
    mic_preview: bool,
) {
    sync_settings_device_models(
        app,
        &snap.devices,
        snap.audio_settings.input_device_id.as_deref(),
        snap.audio_settings.output_device_id.as_deref(),
    );

    let tx_idx = match snap.audio_settings.transmit_mode {
        ConfigTransmitMode::Vad => 0,
        ConfigTransmitMode::PushToTalk => 1,
        ConfigTransmitMode::Continuous => 2,
    };
    app.set_set_tx_mode_idx(tx_idx as i32);
    app.set_set_tx_mode_val(TX_MODE_LABELS[tx_idx].into());

    let mut ptt_names: Vec<SharedString> = PttKeyBind::PRESETS
        .iter()
        .map(|k| SharedString::from(k.label()))
        .collect();
    let ptt_idx = if let Some(idx) = PttKeyBind::PRESETS
        .iter()
        .position(|k| *k == snap.audio_settings.ptt_key)
    {
        idx
    } else {
        ptt_names.push(SharedString::from(snap.audio_settings.ptt_key.label()));
        ptt_names.len() - 1
    };
    let ptt_val = ptt_names[ptt_idx].clone();
    app.set_ptt_key_names(ModelRc::new(VecModel::from(ptt_names)));
    app.set_set_ptt_idx(ptt_idx as i32);
    app.set_set_ptt_val(ptt_val);

    app.set_set_hpf(snap.audio_settings.enable_hpf);
    app.set_set_aec(
        snap.audio_settings.enable_aec3 && snap.audio_settings.loopback_aec_enabled,
    );
    app.set_set_ns(snap.audio_settings.enable_ns);
    app.set_set_agc(snap.audio_settings.enable_agc2);
    app.set_set_pan(snap.audio_settings.spatial_pan_enabled);
    app.set_set_minimize_tray(minimize_to_tray);
    app.set_set_mic_preview(mic_preview);

    let lufs_idx = LUFS_CHOICES
        .iter()
        .enumerate()
        .min_by(|(_, (a, _)), (_, (b, _))| {
            (a - snap.audio_settings.target_lufs)
                .abs()
                .total_cmp(&(b - snap.audio_settings.target_lufs).abs())
        })
        .map(|(i, _)| i)
        .unwrap_or(1);
    app.set_set_lufs_idx(lufs_idx as i32);
    app.set_set_lufs_val(LUFS_CHOICES[lufs_idx].1.into());

    let duck_idx = DUCK_CHOICES
        .iter()
        .enumerate()
        .min_by(|(_, (a, _)), (_, (b, _))| {
            (a - snap.audio_settings.smart_ducking_db)
                .abs()
                .total_cmp(&(b - snap.audio_settings.smart_ducking_db).abs())
        })
        .map(|(i, _)| i)
        .unwrap_or(1);
    app.set_set_duck_idx(duck_idx as i32);
    app.set_set_duck_val(DUCK_CHOICES[duck_idx].1.into());

    app.set_active_modal("settings".into());
}

pub fn read_settings_from_ui(
    app: &AppWindow,
    base: &AudioSettings,
    devices: &AudioDeviceList,
) -> (AudioSettings, bool) {
    let mut next = base.clone();

    let in_idx = app.get_set_in_dev_idx();
    next.input_device_id = if in_idx > 0 {
        devices.inputs.get((in_idx - 1) as usize).map(|d| d.id.clone())
    } else {
        None
    };

    let out_idx = app.get_set_out_dev_idx();
    next.output_device_id = if out_idx > 0 {
        devices
            .outputs
            .get((out_idx - 1) as usize)
            .map(|d| d.id.clone())
    } else {
        None
    };

    next.transmit_mode = match app.get_set_tx_mode_idx() {
        1 => ConfigTransmitMode::PushToTalk,
        2 => ConfigTransmitMode::Continuous,
        _ => ConfigTransmitMode::Vad,
    };

    let ptt_idx = app.get_set_ptt_idx();
    if ptt_idx >= 0 && (ptt_idx as usize) < PttKeyBind::PRESETS.len() {
        next.ptt_key = PttKeyBind::PRESETS[ptt_idx as usize];
    }

    next.enable_hpf = app.get_set_hpf();
    let aec = app.get_set_aec();
    next.enable_aec3 = aec;
    next.loopback_aec_enabled = aec;
    next.enable_ns = app.get_set_ns();
    next.enable_agc2 = app.get_set_agc();
    next.spatial_pan_enabled = app.get_set_pan();

    let lufs_idx = app.get_set_lufs_idx().clamp(0, (LUFS_CHOICES.len() - 1) as i32) as usize;
    next.target_lufs = LUFS_CHOICES[lufs_idx].0;

    let duck_idx = app.get_set_duck_idx().clamp(0, (DUCK_CHOICES.len() - 1) as i32) as usize;
    next.smart_ducking_db = DUCK_CHOICES[duck_idx].0;

    let minimize_to_tray = app.get_set_minimize_tray();
    (next, minimize_to_tray)
}

pub fn open_tofu_modal(app: &AppWindow, prompt: &TofuPrompt) {
    let is_mismatch = matches!(prompt.reason, TofuReason::FingerprintMismatch { .. });
    let header = match &prompt.reason {
        TofuReason::FirstConnect => format!(
            "First connection to {}:{}. Verify certificate fingerprint before trusting.",
            prompt.host, prompt.port
        ),
        TofuReason::FingerprintMismatch {
            expected_sha256, ..
        } => format!(
            "WARNING: Certificate fingerprint changed for {}:{}!\nExpected SHA-256: {}",
            prompt.host, prompt.port, expected_sha256
        ),
    };
    let validity = if prompt.valid_from.is_empty() && prompt.valid_until.is_empty() {
        "Unknown".to_owned()
    } else {
        format!("{} .. {}", prompt.valid_from, prompt.valid_until)
    };

    app.set_tofu_prompt_id((prompt.id & 0x7FFF_FFFF) as i32);
    app.set_tofu_mismatch(is_mismatch);
    app.set_tofu_header(header.into());
    app.set_tofu_issuer(prompt.issuer.clone().into());
    app.set_tofu_validity(validity.into());
    app.set_tofu_sha1(prompt.sha1_hex.clone().into());
    app.set_tofu_sha256(prompt.sha256_hex.clone().into());
    app.set_active_modal("tofu".into());
}

pub fn format_user_telemetry(user: &UserView) -> String {
    let lufs_state = if user.prefs.gated_lufs_enabled {
        if user.lufs_frozen {
            format!("LUFS gain {:+.1} dB (frozen during silence)", user.lufs_gain_db)
        } else {
            format!("LUFS gain {:+.1} dB (adapting)", user.lufs_gain_db)
        }
    } else {
        "LUFS normalization disabled".to_owned()
    };
    let ns_state = match user.prefs.ns_mode {
        RxNoiseSuppressionMode::Off => "NS: off",
        RxNoiseSuppressionMode::LightWebRtc | RxNoiseSuppressionMode::HeavyDeepFilter => {
            if user.ns_suspended {
                "NS: suspended (idle >200ms)"
            } else {
                "NS: active"
            }
        }
    };
    format!(
        "Session {} | RMS {:.1} dBFS | {lufs_state} | {ns_state}",
        user.session, user.rms_db
    )
}

pub fn open_user_modal(app: &AppWindow, user: &UserView) {
    app.set_um_session(user.session as i32);
    app.set_um_name(user.name.clone().into());
    app.set_um_local_mute(user.prefs.local_mute);
    app.set_um_priority(user.prefs.local_priority);
    app.set_um_gated_lufs(user.prefs.gated_lufs_enabled);

    let vol_idx = USER_VOL_CHOICES
        .iter()
        .enumerate()
        .min_by(|(_, (a, _)), (_, (b, _))| {
            (a - user.prefs.volume)
                .abs()
                .total_cmp(&(b - user.prefs.volume).abs())
        })
        .map(|(i, _)| i)
        .unwrap_or(2);
    app.set_um_vol_idx(vol_idx as i32);
    app.set_um_vol_val(USER_VOL_CHOICES[vol_idx].1.into());

    let ns_idx = match user.prefs.ns_mode {
        RxNoiseSuppressionMode::Off => 0,
        RxNoiseSuppressionMode::LightWebRtc => 1,
        RxNoiseSuppressionMode::HeavyDeepFilter => 2,
    };
    app.set_um_ns_idx(ns_idx as i32);
    app.set_um_ns_val(USER_NS_LABELS[ns_idx].into());

    app.set_um_telemetry(format_user_telemetry(user).into());
    app.set_active_modal("user-menu".into());
}

pub fn read_user_prefs_from_ui(app: &AppWindow) -> (u32, UserRxPrefs) {
    let session = app.get_um_session() as u32;
    let vol_idx = app
        .get_um_vol_idx()
        .clamp(0, (USER_VOL_CHOICES.len() - 1) as i32) as usize;
    let ns_mode = match app.get_um_ns_idx() {
        1 => RxNoiseSuppressionMode::LightWebRtc,
        2 => RxNoiseSuppressionMode::HeavyDeepFilter,
        _ => RxNoiseSuppressionMode::Off,
    };
    let prefs = UserRxPrefs {
        volume: USER_VOL_CHOICES[vol_idx].0,
        local_mute: app.get_um_local_mute(),
        local_priority: app.get_um_priority(),
        ns_mode,
        gated_lufs_enabled: app.get_um_gated_lufs(),
    };
    (session, prefs)
}

pub struct UiHostHooks {
    pub tray_available: bool,
    pub on_hide_to_tray: Rc<dyn Fn()>,
    pub on_quit: Rc<dyn Fn()>,
    pub on_ptt_changed: Rc<dyn Fn(bool, PttKeyBind)>,
}

struct UiState {
    last_snapshot_version: u64,
    last_devices: AudioDeviceList,
    collapsed: HashSet<u32>,
    selected: Option<(bool, u32)>,
    mic_preview: bool,
    pending_tofu_id: Option<u64>,
    meta: DiagBarMeta,
    meter_cache: MeterCache,
}

impl Default for UiState {
    fn default() -> Self {
        Self {
            last_snapshot_version: u64::MAX,
            last_devices: AudioDeviceList::default(),
            collapsed: HashSet::new(),
            selected: None,
            mic_preview: false,
            pending_tofu_id: None,
            meta: DiagBarMeta::default(),
            meter_cache: MeterCache::default(),
        }
    }
}

pub struct UiRuntime {
    core: Rc<RefCell<CoreEngine>>,
    tray_available: bool,
    state: Rc<RefCell<UiState>>,
    diag_timer: Rc<Timer>,
}

impl UiRuntime {
    pub fn refresh_from_core(&self, app: &AppWindow) {
        let (cur_ver, audio_active) = {
            let core_ref = self.core.borrow();
            (core_ref.snapshot_version(), core_ref.is_audio_active())
        };

        let ver_changed = self.state.borrow().last_snapshot_version != cur_ver;
        if ver_changed {
            let snap = self.core.borrow().snapshot();
            let (collapsed_copy, selected_copy, prev_tofu_id, prev_devices) = {
                let mut st = self.state.borrow_mut();
                st.last_snapshot_version = cur_ver;
                st.meta = DiagBarMeta::from_snapshot(&snap, audio_active);
                let prev_devs = if st.last_devices != snap.devices {
                    Some(std::mem::replace(&mut st.last_devices, snap.devices.clone()))
                } else {
                    None
                };
                (st.collapsed.clone(), st.selected, st.pending_tofu_id, prev_devs)
            };

            sync_structural(app, &snap, &collapsed_copy, selected_copy, self.tray_available);

            if app.get_active_modal() == "settings"
                && let Some(prev) = prev_devices
            {
                let in_idx = app.get_set_in_dev_idx();
                let selected_in = if in_idx > 0 {
                    prev.inputs.get((in_idx - 1) as usize).map(|d| d.id.clone())
                } else if prev.inputs.is_empty() {
                    snap.audio_settings.input_device_id.clone()
                } else {
                    None
                };

                let out_idx = app.get_set_out_dev_idx();
                let selected_out = if out_idx > 0 {
                    prev.outputs.get((out_idx - 1) as usize).map(|d| d.id.clone())
                } else if prev.outputs.is_empty() {
                    snap.audio_settings.output_device_id.clone()
                } else {
                    None
                };

                sync_settings_device_models(
                    app,
                    &snap.devices,
                    selected_in.as_deref(),
                    selected_out.as_deref(),
                );
            }

            match &snap.pending_tofu {
                Some(prompt) if prev_tofu_id != Some(prompt.id) => {
                    self.state.borrow_mut().pending_tofu_id = Some(prompt.id);
                    open_tofu_modal(app, prompt);
                }
                None if prev_tofu_id.is_some() => {
                    self.state.borrow_mut().pending_tofu_id = None;
                    if app.get_active_modal() == "tofu" {
                        app.set_active_modal("".into());
                    }
                }
                _ => {}
            }

            if app.get_active_modal() == "user-menu" {
                let target_sess = app.get_um_session() as u32;
                if let Some(user) = snap.users.get(&target_sess) {
                    app.set_um_telemetry(format_user_telemetry(user).into());
                } else {
                    app.set_active_modal("".into());
                }
            }
        } else {
            self.state.borrow_mut().meta.is_audio_active = audio_active;
        }

        let diag = self.core.borrow().diagnostics_snapshot();
        {
            let mut st = self.state.borrow_mut();
            let meta = st.meta.clone();
            sync_diagnostics(app, &diag, &meta, &mut st.meter_cache);
        }

        self.sync_diag_timer(app, audio_active);
    }

    fn sync_diag_timer(&self, app: &AppWindow, audio_active: bool) {
        if audio_active && !self.diag_timer.running() {
            let core_tick = Rc::clone(&self.core);
            let state_tick = Rc::clone(&self.state);
            let timer_tick = Rc::clone(&self.diag_timer);
            let app_weak = app.as_weak();
            self.diag_timer.start(
                TimerMode::Repeated,
                Duration::from_millis(66),
                move || {
                    let Some(app) = app_weak.upgrade() else {
                        timer_tick.stop();
                        return;
                    };
                    let (active, diag) = {
                        let c = core_tick.borrow();
                        (c.is_audio_active(), c.diagnostics_snapshot())
                    };
                    {
                        let mut st = state_tick.borrow_mut();
                        st.meta.is_audio_active = active;
                        let meta = st.meta.clone();
                        sync_diagnostics(&app, &diag, &meta, &mut st.meter_cache);
                    }
                    if !active {
                        timer_tick.stop();
                    }
                },
            );
        } else if !audio_active && self.diag_timer.running() {
            self.diag_timer.stop();
        }
    }

    pub fn stop_timers_and_preview(&self) {
        self.diag_timer.stop();
        let was_preview = {
            let mut st = self.state.borrow_mut();
            let p = st.mic_preview;
            st.mic_preview = false;
            p
        };
        if was_preview {
            self.core.borrow().send(CoreCommand::SetAudioPreview(false));
        }
    }
}

impl Drop for UiRuntime {
    fn drop(&mut self) {
        self.diag_timer.stop();
    }
}

pub fn bind_app_window(
    app: &AppWindow,
    core: Rc<RefCell<CoreEngine>>,
    hooks: UiHostHooks,
) -> Rc<UiRuntime> {
    let runtime = Rc::new(UiRuntime {
        core: Rc::clone(&core),
        tray_available: hooks.tray_available,
        state: Rc::new(RefCell::new(UiState::default())),
        diag_timer: Rc::new(Timer::default()),
    });

    app.set_tray_available(hooks.tray_available);

    {
        let core = Rc::clone(&core);
        let app_w = app.as_weak();
        app.on_toolbar_connect_clicked(move || {
            let Some(app) = app_w.upgrade() else { return };
            let snap = core.borrow().snapshot();
            match snap.status {
                ConnectionStatus::Connecting { .. } | ConnectionStatus::Connected { .. } => {
                    core.borrow().send(CoreCommand::Disconnect);
                }
                ConnectionStatus::Disconnected | ConnectionStatus::Error(_) => {
                    let cfg = core.borrow().config_copy();
                    open_connect_modal(&app, &cfg.last_host, cfg.last_port, &cfg.last_username);
                }
            }
        });
    }

    {
        let core = Rc::clone(&core);
        let app_w = app.as_weak();
        app.on_toolbar_mute_clicked(move || {
            let Some(app) = app_w.upgrade() else { return };
            let next = !app.get_self_mute();
            core.borrow().send(CoreCommand::SetSelfMute(next));
        });
    }

    {
        let core = Rc::clone(&core);
        let app_w = app.as_weak();
        app.on_toolbar_deaf_clicked(move || {
            let Some(app) = app_w.upgrade() else { return };
            let next = !app.get_self_deaf();
            core.borrow().send(CoreCommand::SetSelfDeaf(next));
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_toolbar_settings_clicked(move || {
            let Some(app) = app_w.upgrade() else { return };
            let (cfg, snap) = {
                let c = core.borrow();
                c.send(CoreCommand::RefreshDevices);
                (c.config_copy(), c.snapshot())
            };
            let mic_preview = {
                let mut st = rt.state.borrow_mut();
                st.last_devices = snap.devices.clone();
                st.mic_preview
            };
            open_settings_modal(&app, &snap, cfg.ui.minimize_to_tray, mic_preview);
        });
    }

    {
        let hide_cb = Rc::clone(&hooks.on_hide_to_tray);
        let rt = Rc::clone(&runtime);
        app.on_toolbar_tray_clicked(move || {
            rt.stop_timers_and_preview();
            hide_cb();
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_toggle_channel_collapse(move |id| {
            let Some(app) = app_w.upgrade() else { return };
            let cid = id as u32;
            let (collapsed_copy, selected_copy) = {
                let mut st = rt.state.borrow_mut();
                if !st.collapsed.remove(&cid) {
                    st.collapsed.insert(cid);
                }
                (st.collapsed.clone(), st.selected)
            };
            let snap = core.borrow().snapshot();
            sync_structural(&app, &snap, &collapsed_copy, selected_copy, rt.tray_available);
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_select_tree_row(move |is_ch, id| {
            let Some(app) = app_w.upgrade() else { return };
            let sel = Some((is_ch, id as u32));
            let collapsed_copy = {
                let mut st = rt.state.borrow_mut();
                st.selected = sel;
                st.collapsed.clone()
            };
            let snap = core.borrow().snapshot();
            sync_structural(&app, &snap, &collapsed_copy, sel, rt.tray_available);
        });
    }

    {
        let core = Rc::clone(&core);
        app.on_join_channel(move |id| {
            core.borrow().send(CoreCommand::JoinChannel(id as u32));
        });
    }

    {
        let core = Rc::clone(&core);
        let app_w = app.as_weak();
        app.on_open_user_menu(move |session| {
            let Some(app) = app_w.upgrade() else { return };
            let snap = core.borrow().snapshot();
            if let Some(user) = snap.users.get(&(session as u32)) {
                open_user_modal(&app, user);
            }
        });
    }

    {
        let core = Rc::clone(&core);
        app.on_send_chat(move |text| {
            let trimmed = text.trim();
            if trimmed.is_empty() {
                return;
            }
            let c = core.borrow();
            let ch_id = c.snapshot().own_channel_id;
            c.send(CoreCommand::SendText {
                channel_id: ch_id,
                message: trimmed.to_owned(),
            });
        });
    }

    {
        let core = Rc::clone(&core);
        let app_w = app.as_weak();
        app.on_submit_connect(move |host, port, user, pass| {
            let Some(app) = app_w.upgrade() else { return };
            match parse_connect_inputs(&host, &port, &user, &pass) {
                Ok((h, p, u, pw)) => {
                    app.set_conn_error("".into());
                    app.set_active_modal("".into());
                    let c = core.borrow();
                    c.update_ui_settings(|cfg| {
                        cfg.last_host = h.clone();
                        cfg.last_port = p;
                        cfg.last_username = u.clone();
                    });
                    c.send(CoreCommand::Connect {
                        host: h,
                        port: p,
                        username: u,
                        password: pw,
                        tokens: Vec::new(),
                    });
                }
                Err(msg) => {
                    app.set_conn_error(msg.into());
                }
            }
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        let ptt_cb = Rc::clone(&hooks.on_ptt_changed);
        app.on_submit_settings(move || {
            let Some(app) = app_w.upgrade() else { return };
            let (cfg, snap) = {
                let c = core.borrow();
                (c.config_copy(), c.snapshot())
            };
            let (new_audio, minimize_to_tray) =
                read_settings_from_ui(&app, &cfg.audio, &snap.devices);

            {
                let c = core.borrow();
                c.update_ui_settings(|cfg_mut| {
                    cfg_mut.audio = new_audio.clone();
                    cfg_mut.ui.minimize_to_tray = minimize_to_tray;
                });
                c.send(CoreCommand::UpdateAudioSettings(new_audio.clone()));
            }

            let was_preview = {
                let mut st = rt.state.borrow_mut();
                let p = st.mic_preview;
                st.mic_preview = false;
                st.meta.transmit_mode = new_audio.transmit_mode;
                st.meta.ptt_key = new_audio.ptt_key;
                st.meta.aec_enabled = new_audio.enable_aec3 && new_audio.loopback_aec_enabled;
                p
            };
            if was_preview {
                app.set_set_mic_preview(false);
                core.borrow().send(CoreCommand::SetAudioPreview(false));
            }
            ptt_cb(
                new_audio.transmit_mode == ConfigTransmitMode::PushToTalk,
                new_audio.ptt_key,
            );
            app.set_active_modal("".into());
            rt.refresh_from_core(&app);
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_toggle_mic_preview(move |enabled| {
            rt.state.borrow_mut().mic_preview = enabled;
            core.borrow().send(CoreCommand::SetAudioPreview(enabled));
            if let Some(app) = app_w.upgrade() {
                rt.sync_diag_timer(&app, enabled || core.borrow().is_audio_active());
            }
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_respond_tofu(move |choice| {
            let decision = match choice {
                2 => TofuDecision::TrustAndPin,
                1 => TofuDecision::TrustOnce,
                _ => TofuDecision::Reject,
            };
            let prompt_id = rt.state.borrow_mut().pending_tofu_id.take();
            if let Some(id) = prompt_id {
                core.borrow().send(CoreCommand::RespondTofu {
                    prompt_id: id,
                    decision,
                });
            }
            if let Some(app) = app_w.upgrade() {
                app.set_active_modal("".into());
            }
        });
    }

    {
        let core = Rc::clone(&core);
        let app_w = app.as_weak();
        app.on_apply_user_prefs(move || {
            let Some(app) = app_w.upgrade() else { return };
            let (session, prefs) = read_user_prefs_from_ui(&app);
            let c = core.borrow();
            c.send(CoreCommand::SetUserLocalMute {
                session,
                muted: prefs.local_mute,
            });
            c.send(CoreCommand::SetUserLocalPriority {
                session,
                priority: prefs.local_priority,
            });
            c.send(CoreCommand::SetUserGatedLufs {
                session,
                enabled: prefs.gated_lufs_enabled,
            });
            c.send(CoreCommand::SetUserVolume {
                session,
                volume: prefs.volume,
            });
            c.send(CoreCommand::SetUserNsMode {
                session,
                mode: prefs.ns_mode,
            });
        });
    }

    {
        let core = Rc::clone(&core);
        app.on_reset_user_lufs(move |session| {
            core.borrow().send(CoreCommand::ResetUserLufs {
                session: session as u32,
            });
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_close_modal(move || {
            let Some(app) = app_w.upgrade() else { return };
            let current = app.get_active_modal();
            app.set_active_modal("".into());
            if current == "settings" {
                let was_preview = {
                    let mut st = rt.state.borrow_mut();
                    let p = st.mic_preview;
                    st.mic_preview = false;
                    p
                };
                if was_preview {
                    app.set_set_mic_preview(false);
                    core.borrow().send(CoreCommand::SetAudioPreview(false));
                }
            } else if current == "tofu"
                && let Some(id) = rt.state.borrow_mut().pending_tofu_id.take()
            {
                core.borrow().send(CoreCommand::RespondTofu {
                    prompt_id: id,
                    decision: TofuDecision::Reject,
                });
            }
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let hide_cb = Rc::clone(&hooks.on_hide_to_tray);
        let quit_cb = Rc::clone(&hooks.on_quit);
        let tray_avail = hooks.tray_available;
        app.window().on_close_requested(move || {
            rt.stop_timers_and_preview();
            let minimize = core.borrow().config_copy().ui.minimize_to_tray;
            if minimize && tray_avail {
                hide_cb();
            } else {
                quit_cb();
            }
            CloseRequestResponse::HideWindow
        });
    }

    runtime
}
