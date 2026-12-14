use std::path::Path;

use mumble_core::{
    AclRuleView, AclView, AppConfig, AudioDeviceList, AudioSettings, BanView, ChannelView,
    ConfigTransmitMode, NetworkSettings, PttKeyBind, RxNoiseSuppressionMode, SavedServer,
    ShortcutsConfig, TofuPrompt, TofuReason, UiSettings, UiSnapshot, UserRxPrefs,
    UserStatsView, UserView, WhisperConfig, WhisperTargetMode, inspect_client_identity,
    strip_html_basic,
};
use slint::{ModelRc, SharedString, VecModel};

use crate::{
    AclRuleModel, AppWindow, BanEntryModel, KnownCertModel, RegisteredUserModel,
    ServerBookmarkModel,
};

pub const DEFAULT_DEVICE_LABEL: &str = "Default Device (Automatic Stream Routing)";
pub const SHORTCUT_NONE_LABEL: &str = "None";

pub const TX_MODE_LABELS: [&str; 3] = [
    "Earshot 2.0 AI VAD (Zero-Calibration)",
    "Push-To-Talk (Windows Raw Input)",
    "Continuous",
];

pub const VAD_CHOICES: [(f32, &str); 4] = [
    (0.35, "Low (0.35)"),
    (0.50, "Normal (0.50)"),
    (0.65, "Strict (0.65)"),
    (0.80, "Very Strict (0.80)"),
];

pub const BITRATE_CHOICES: [(i32, &str); 4] = [
    (24_000, "24 kbps (Low BW)"),
    (40_000, "40 kbps (Balanced)"),
    (64_000, "64 kbps (High)"),
    (96_000, "96 kbps (Studio)"),
];

pub const LUFS_CHOICES: [(f32, &str); 4] = [
    (-23.0, "-23 LUFS"),
    (-20.0, "-20 LUFS"),
    (-18.0, "-18 LUFS"),
    (-16.0, "-16 LUFS"),
];

pub const DUCK_CHOICES: [(f32, &str); 3] = [(6.0, "-6 dB"), (7.0, "-7 dB"), (8.0, "-8 dB")];

pub const USER_VOL_CHOICES: [(f32, &str); 6] = [
    (0.5, "50%"),
    (0.75, "75%"),
    (1.0, "100%"),
    (1.25, "125%"),
    (1.5, "150%"),
    (2.0, "200%"),
];

pub const USER_NS_LABELS: [&str; 3] = ["Off", "Light (WebRTC NS)", "Heavy (DeepFilterNet3)"];

pub fn ordered_channels(snap: &UiSnapshot) -> Vec<&ChannelView> {
    let mut chans: Vec<&ChannelView> = snap.channels.values().collect();
    chans.sort_by(|a, b| {
        (a.id != 0)
            .cmp(&(b.id != 0))
            .then_with(|| a.position.cmp(&b.position))
            .then_with(|| a.name.cmp(&b.name))
            .then_with(|| a.id.cmp(&b.id))
    });
    chans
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

pub fn parse_tokens_csv(csv: &str) -> Vec<String> {
    csv.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .collect()
}

pub fn read_connect_from_ui(app: &AppWindow) -> Result<(String, u16, String, Option<String>), String> {
    let host = app.get_conn_host();
    let port = app.get_conn_port();
    let user = app.get_conn_username();
    let pass = app.get_conn_password();
    parse_connect_inputs(&host, &port, &user, &pass)
}

pub fn sync_bookmarks_model(
    app: &AppWindow,
    cfg: &AppConfig,
    snap: &UiSnapshot,
    selected_idx: Option<usize>,
) {
    let items: Vec<ServerBookmarkModel> = cfg
        .servers
        .iter()
        .enumerate()
        .map(|(idx, srv)| {
            let key = AppConfig::cert_key(&srv.host, srv.port);
            let (ping_text, online) = match snap.server_pings.get(&key) {
                Some(p) if p.online => {
                    let rtt = p.rtt_ms.map_or("--".to_owned(), |ms| format!("{ms}ms"));
                    let u_str = match (p.users, p.max_users) {
                        (Some(u), Some(m)) => format!("{u}/{m} · {rtt}"),
                        _ => rtt,
                    };
                    (u_str, true)
                }
                Some(_) => ("Offline".to_owned(), false),
                None => (String::new(), false),
            };
            ServerBookmarkModel {
                index: idx as i32,
                name: SharedString::from(if srv.name.trim().is_empty() {
                    format!("{}:{}", srv.host, srv.port)
                } else {
                    srv.name.clone()
                }),
                address: SharedString::from(format!("{}:{}", srv.host, srv.port)),
                username: SharedString::from(srv.username.as_str()),
                ping_text: SharedString::from(ping_text),
                online,
                auto_connect: srv.auto_connect,
                selected: selected_idx == Some(idx),
            }
        })
        .collect();
    app.set_bookmarks(ModelRc::new(VecModel::from(items)));
}

pub fn fill_connect_fields_from_bookmark(app: &AppWindow, srv: &SavedServer) {
    app.set_conn_name(srv.name.clone().into());
    app.set_conn_host(srv.host.clone().into());
    app.set_conn_port(srv.port.to_string().into());
    app.set_conn_username(srv.username.clone().into());
    app.set_conn_password(srv.password.clone().unwrap_or_default().into());
    app.set_conn_tokens(srv.tokens.join(", ").into());
    app.set_conn_auto_connect(srv.auto_connect);
    app.set_conn_error("".into());
}

pub fn open_connect_modal(
    app: &AppWindow,
    cfg: &AppConfig,
    snap: &UiSnapshot,
    selected_idx: Option<usize>,
) {
    sync_bookmarks_model(app, cfg, snap, selected_idx);
    if let Some(idx) = selected_idx
        && let Some(srv) = cfg.servers.get(idx)
    {
        fill_connect_fields_from_bookmark(app, srv);
    } else {
        let host_val = if cfg.last_host.trim().is_empty() {
            "127.0.0.1"
        } else {
            cfg.last_host.trim()
        };
        let user_val = if cfg.last_username.trim().is_empty() {
            "MumbleUser"
        } else {
            cfg.last_username.trim()
        };
        app.set_conn_name("".into());
        app.set_conn_host(host_val.into());
        app.set_conn_port(cfg.last_port.to_string().into());
        app.set_conn_username(user_val.into());
        app.set_conn_password("".into());
        app.set_conn_tokens("".into());
        app.set_conn_auto_connect(false);
        app.set_conn_error("".into());
    }
    app.set_active_modal("connect".into());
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

fn shortcut_idx_and_val(bind: Option<PttKeyBind>, names: &[SharedString]) -> (i32, SharedString) {
    let idx = bind
        .and_then(|b| PttKeyBind::PRESETS.iter().position(|p| *p == b).map(|i| i + 1))
        .unwrap_or(0);
    let val = names
        .get(idx)
        .cloned()
        .unwrap_or_else(|| SharedString::from(SHORTCUT_NONE_LABEL));
    (idx as i32, val)
}

fn shortcut_from_idx(idx: i32, fallback: Option<PttKeyBind>) -> Option<PttKeyBind> {
    if idx == 0 {
        None
    } else if idx > 0 {
        PttKeyBind::PRESETS
            .get((idx - 1) as usize)
            .copied()
            .or(fallback)
    } else {
        fallback
    }
}

pub fn sync_known_certs_model(app: &AppWindow, cfg: &AppConfig) {
    let mut entries: Vec<_> = cfg.known_certs.iter().collect();
    entries.sort_by_key(|(a, _)| *a);
    let list: Vec<KnownCertModel> = entries
        .into_iter()
        .map(|(key, cert)| KnownCertModel {
            key: SharedString::from(key.as_str()),
            sha256_short: SharedString::from(cert.sha256_hex.chars().take(29).collect::<String>()),
            issuer: SharedString::from(cert.issuer.as_deref().unwrap_or("")),
        })
        .collect();
    app.set_known_certs(ModelRc::new(VecModel::from(list)));
}

pub fn sync_client_cert_view(app: &AppWindow, config_dir: &Path) {
    if let Some(summary) = inspect_client_identity(config_dir) {
        app.set_cert_path(summary.cert_path.into());
        app.set_cert_sha1(summary.sha1_hex.into());
        app.set_cert_sha256(summary.sha256_hex.into());
    } else {
        app.set_cert_path(config_dir.join("client_cert.der").display().to_string().into());
        app.set_cert_sha1("Not generated".into());
        app.set_cert_sha256("Not generated".into());
    }
}

pub fn open_settings_modal(
    app: &AppWindow,
    cfg: &AppConfig,
    snap: &UiSnapshot,
    config_dir: &Path,
    mic_preview: bool,
) {
    sync_settings_device_models(
        app,
        &snap.devices,
        cfg.audio.input_device_id.as_deref(),
        cfg.audio.output_device_id.as_deref(),
    );

    let tx_idx = match cfg.audio.transmit_mode {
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
        .position(|k| *k == cfg.audio.ptt_key)
    {
        idx
    } else {
        ptt_names.push(SharedString::from(cfg.audio.ptt_key.label()));
        ptt_names.len() - 1
    };
    let ptt_val = ptt_names[ptt_idx].clone();
    app.set_ptt_key_names(ModelRc::new(VecModel::from(ptt_names)));
    app.set_set_ptt_idx(ptt_idx as i32);
    app.set_set_ptt_val(ptt_val);

    let vad_idx = VAD_CHOICES
        .iter()
        .enumerate()
        .min_by(|(_, (a, _)), (_, (b, _))| {
            (a - cfg.audio.vad_threshold)
                .abs()
                .total_cmp(&(b - cfg.audio.vad_threshold).abs())
        })
        .map(|(i, _)| i)
        .unwrap_or(1);
    app.set_set_vad_idx(vad_idx as i32);
    app.set_set_vad_val(VAD_CHOICES[vad_idx].1.into());

    let br_idx = BITRATE_CHOICES
        .iter()
        .enumerate()
        .min_by_key(|(_, (bps, _))| (bps - cfg.audio.opus_bitrate_bps).abs())
        .map(|(i, _)| i)
        .unwrap_or(1);
    app.set_set_bitrate_idx(br_idx as i32);
    app.set_set_bitrate_val(BITRATE_CHOICES[br_idx].1.into());

    let mv_idx = USER_VOL_CHOICES
        .iter()
        .enumerate()
        .min_by(|(_, (a, _)), (_, (b, _))| {
            (a - cfg.audio.master_volume)
                .abs()
                .total_cmp(&(b - cfg.audio.master_volume).abs())
        })
        .map(|(i, _)| i)
        .unwrap_or(2);
    app.set_set_master_vol_idx(mv_idx as i32);
    app.set_set_master_vol_val(USER_VOL_CHOICES[mv_idx].1.into());

    app.set_set_hpf(cfg.audio.enable_hpf);
    app.set_set_aec(cfg.audio.enable_aec3 && cfg.audio.loopback_aec_enabled);
    app.set_set_ns(cfg.audio.enable_ns);
    app.set_set_agc(cfg.audio.enable_agc2);
    app.set_set_pan(cfg.audio.spatial_pan_enabled);
    app.set_set_mic_preview(mic_preview);
    app.set_set_loopback_test(snap.loopback_test_active);

    let lufs_idx = LUFS_CHOICES
        .iter()
        .enumerate()
        .min_by(|(_, (a, _)), (_, (b, _))| {
            (a - cfg.audio.target_lufs)
                .abs()
                .total_cmp(&(b - cfg.audio.target_lufs).abs())
        })
        .map(|(i, _)| i)
        .unwrap_or(1);
    app.set_set_lufs_idx(lufs_idx as i32);
    app.set_set_lufs_val(LUFS_CHOICES[lufs_idx].1.into());

    let duck_idx = DUCK_CHOICES
        .iter()
        .enumerate()
        .min_by(|(_, (a, _)), (_, (b, _))| {
            (a - cfg.audio.smart_ducking_db)
                .abs()
                .total_cmp(&(b - cfg.audio.smart_ducking_db).abs())
        })
        .map(|(i, _)| i)
        .unwrap_or(1);
    app.set_set_duck_idx(duck_idx as i32);
    app.set_set_duck_val(DUCK_CHOICES[duck_idx].1.into());

    app.set_set_cues_enabled(cfg.audio.audio_cues_enabled);
    app.set_set_cue_ptt(cfg.audio.cue_ptt_beep);
    app.set_set_cue_mute(cfg.audio.cue_mute_deaf);
    app.set_set_cue_conn(cfg.audio.cue_connect_disconnect);
    app.set_set_cue_user(cfg.audio.cue_user_join_leave);
    app.set_set_cue_msg(cfg.audio.cue_text_message);

    // Shortcuts
    let mut sc_names = Vec::with_capacity(1 + PttKeyBind::PRESETS.len());
    sc_names.push(SharedString::from(SHORTCUT_NONE_LABEL));
    for k in PttKeyBind::PRESETS {
        sc_names.push(SharedString::from(k.label()));
    }
    let (m_i, m_v) = shortcut_idx_and_val(cfg.shortcuts.toggle_mute, &sc_names);
    let (d_i, d_v) = shortcut_idx_and_val(cfg.shortcuts.toggle_deaf, &sc_names);
    let (w_i, w_v) = shortcut_idx_and_val(cfg.shortcuts.whisper, &sc_names);
    app.set_shortcut_key_names(ModelRc::new(VecModel::from(sc_names)));
    app.set_set_hk_mute_idx(m_i);
    app.set_set_hk_mute_val(m_v);
    app.set_set_hk_deaf_idx(d_i);
    app.set_set_hk_deaf_val(d_v);
    app.set_set_hk_whisper_idx(w_i);
    app.set_set_hk_whisper_val(w_v);

    // Whisper
    let wh_mode_idx = match cfg.whisper.mode {
        WhisperTargetMode::ChannelTree => 0,
        WhisperTargetMode::Users => 1,
    };
    app.set_set_wh_mode_idx(wh_mode_idx);
    app.set_set_wh_mode_val(if wh_mode_idx == 0 {
        "Channel Tree".into()
    } else {
        "User Sessions".into()
    });
    let chans = ordered_channels(snap);
    let mut wh_chans = Vec::with_capacity(1 + chans.len());
    wh_chans.push(SharedString::from("Own Current Channel"));
    for c in &chans {
        wh_chans.push(SharedString::from(format!("#{} (ID {})", c.name, c.id)));
    }
    let wh_ch_idx = cfg
        .whisper
        .channel_id
        .and_then(|cid| chans.iter().position(|c| c.id == cid).map(|i| i + 1))
        .unwrap_or(0);
    let wh_ch_val = wh_chans
        .get(wh_ch_idx)
        .cloned()
        .unwrap_or_else(|| SharedString::from("Own Current Channel"));
    app.set_whisper_channel_names(ModelRc::new(VecModel::from(wh_chans)));
    app.set_set_wh_ch_idx(wh_ch_idx as i32);
    app.set_set_wh_ch_val(wh_ch_val);
    app.set_set_wh_subs(cfg.whisper.include_subchannels);
    app.set_set_wh_links(cfg.whisper.include_linked);
    let sess_csv: Vec<String> = cfg
        .whisper
        .target_sessions
        .iter()
        .map(ToString::to_string)
        .collect();
    app.set_set_wh_sessions(sess_csv.join(", ").into());

    // Interface
    app.set_set_minimize_tray(cfg.ui.minimize_to_tray);
    app.set_set_show_user_count(cfg.ui.show_user_count);
    app.set_set_recording_dir(cfg.ui.recording_dir.clone().unwrap_or_default().into());

    // Network & Certs
    app.set_set_force_tcp(cfg.network.force_tcp);
    app.set_set_auto_reconnect(cfg.network.auto_reconnect);
    app.set_set_auto_connect_startup(cfg.network.auto_connect_first_bookmark);
    app.set_set_reconnect_secs(cfg.network.reconnect_delay_secs.to_string().into());
    app.set_cert_status("".into());
    sync_client_cert_view(app, config_dir);
    sync_known_certs_model(app, cfg);

    app.set_active_modal("settings".into());
}

pub fn read_settings_from_ui(
    app: &AppWindow,
    cfg: &AppConfig,
    snap: &UiSnapshot,
) -> (AudioSettings, ShortcutsConfig, WhisperConfig, NetworkSettings, UiSettings) {
    let mut next_audio = cfg.audio.clone();

    let in_idx = app.get_set_in_dev_idx();
    next_audio.input_device_id = if in_idx > 0 {
        snap.devices
            .inputs
            .get((in_idx - 1) as usize)
            .map(|d| d.id.clone())
    } else {
        None
    };

    let out_idx = app.get_set_out_dev_idx();
    next_audio.output_device_id = if out_idx > 0 {
        snap.devices
            .outputs
            .get((out_idx - 1) as usize)
            .map(|d| d.id.clone())
    } else {
        None
    };

    next_audio.transmit_mode = match app.get_set_tx_mode_idx() {
        1 => ConfigTransmitMode::PushToTalk,
        2 => ConfigTransmitMode::Continuous,
        _ => ConfigTransmitMode::Vad,
    };

    let ptt_idx = app.get_set_ptt_idx();
    if ptt_idx >= 0 && (ptt_idx as usize) < PttKeyBind::PRESETS.len() {
        next_audio.ptt_key = PttKeyBind::PRESETS[ptt_idx as usize];
    }

    let vad_idx = app.get_set_vad_idx().clamp(0, (VAD_CHOICES.len() - 1) as i32) as usize;
    next_audio.vad_threshold = VAD_CHOICES[vad_idx].0;

    let br_idx = app
        .get_set_bitrate_idx()
        .clamp(0, (BITRATE_CHOICES.len() - 1) as i32) as usize;
    next_audio.opus_bitrate_bps = BITRATE_CHOICES[br_idx].0;

    let mv_idx = app
        .get_set_master_vol_idx()
        .clamp(0, (USER_VOL_CHOICES.len() - 1) as i32) as usize;
    next_audio.master_volume = USER_VOL_CHOICES[mv_idx].0;

    next_audio.enable_hpf = app.get_set_hpf();
    let aec = app.get_set_aec();
    next_audio.enable_aec3 = aec;
    next_audio.loopback_aec_enabled = aec;
    next_audio.enable_ns = app.get_set_ns();
    next_audio.enable_agc2 = app.get_set_agc();
    next_audio.spatial_pan_enabled = app.get_set_pan();

    let lufs_idx = app.get_set_lufs_idx().clamp(0, (LUFS_CHOICES.len() - 1) as i32) as usize;
    next_audio.target_lufs = LUFS_CHOICES[lufs_idx].0;

    let duck_idx = app.get_set_duck_idx().clamp(0, (DUCK_CHOICES.len() - 1) as i32) as usize;
    next_audio.smart_ducking_db = DUCK_CHOICES[duck_idx].0;

    next_audio.audio_cues_enabled = app.get_set_cues_enabled();
    next_audio.cue_ptt_beep = app.get_set_cue_ptt();
    next_audio.cue_mute_deaf = app.get_set_cue_mute();
    next_audio.cue_connect_disconnect = app.get_set_cue_conn();
    next_audio.cue_user_join_leave = app.get_set_cue_user();
    next_audio.cue_text_message = app.get_set_cue_msg();

    let shortcuts = ShortcutsConfig {
        toggle_mute: shortcut_from_idx(app.get_set_hk_mute_idx(), cfg.shortcuts.toggle_mute),
        toggle_deaf: shortcut_from_idx(app.get_set_hk_deaf_idx(), cfg.shortcuts.toggle_deaf),
        whisper: shortcut_from_idx(app.get_set_hk_whisper_idx(), cfg.shortcuts.whisper),
    };

    let chans = ordered_channels(snap);
    let wh_ch_idx = app.get_set_wh_ch_idx();
    let wh_channel_id = if wh_ch_idx > 0 {
        chans.get((wh_ch_idx - 1) as usize).map(|c| c.id)
    } else {
        None
    };
    let wh_sessions: Vec<u32> = app
        .get_set_wh_sessions()
        .split([',', ' '])
        .filter_map(|s| s.trim().parse::<u32>().ok())
        .collect();
    let whisper = WhisperConfig {
        mode: if app.get_set_wh_mode_idx() == 1 {
            WhisperTargetMode::Users
        } else {
            WhisperTargetMode::ChannelTree
        },
        channel_id: wh_channel_id,
        include_subchannels: app.get_set_wh_subs(),
        include_linked: app.get_set_wh_links(),
        target_sessions: wh_sessions,
    };

    let reconnect_delay_secs = app
        .get_set_reconnect_secs()
        .trim()
        .parse::<u64>()
        .unwrap_or(cfg.network.reconnect_delay_secs)
        .clamp(1, 300);
    let network = NetworkSettings {
        force_tcp: app.get_set_force_tcp(),
        auto_reconnect: app.get_set_auto_reconnect(),
        reconnect_delay_secs,
        auto_connect_first_bookmark: app.get_set_auto_connect_startup(),
    };

    let rec_dir_raw = app.get_set_recording_dir();
    let rec_dir_trimmed = rec_dir_raw.trim();
    let mut ui = cfg.ui.clone();
    ui.minimize_to_tray = app.get_set_minimize_tray();
    ui.show_user_count = app.get_set_show_user_count();
    ui.recording_dir = (!rec_dir_trimmed.is_empty()).then(|| rec_dir_trimmed.to_owned());

    (next_audio, shortcuts, whisper, network, ui)
}

pub fn open_tofu_modal(app: &AppWindow, prompt: &TofuPrompt) {
    let is_mismatch = matches!(prompt.reason, TofuReason::FingerprintMismatch { .. });
    let header = match &prompt.reason {
        TofuReason::FirstConnect => format!(
            "First connection to {}:{}. Verify certificate fingerprint before trusting.",
            prompt.host, prompt.port
        ),
        TofuReason::FingerprintMismatch { expected_sha256, .. } => format!(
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

pub fn format_user_stats(stats: Option<&UserStatsView>, session: u32) -> String {
    let Some(s) = stats.filter(|st| st.session == session) else {
        return format!("Session #{session} — click Refresh Stats to query server telemetry.");
    };
    let mut lines = Vec::new();
    lines.push(format!(
        "Client: {} | OS: {} | Opus: {} | Strong Cert: {}",
        s.version.as_deref().unwrap_or("Unknown"),
        s.os.as_deref().unwrap_or("Unknown"),
        if s.opus { "Yes" } else { "No" },
        if s.strong_certificate { "Yes" } else { "No" }
    ));
    let ip_str = s.address.as_deref().unwrap_or("Hidden/Unknown");
    let bw_str = s
        .bandwidth_bps
        .map_or("N/A".to_owned(), |b| format!("{} kbps", b / 1000));
    lines.push(format!(
        "IP: {ip_str} | Online: {}s | Idle: {}s | BW: {bw_str}",
        s.online_secs, s.idle_secs
    ));
    let udp_ping = s.udp_ping_ms.map_or("--".to_owned(), |v| format!("{v:.1}ms"));
    let tcp_ping = s.tcp_ping_ms.map_or("--".to_owned(), |v| format!("{v:.1}ms"));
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
    lines.join("\n")
}

pub fn sync_user_stats_text(app: &AppWindow, snap: &UiSnapshot) {
    let sid = app.get_um_session() as u32;
    app.set_um_stats_summary(format_user_stats(snap.user_stats.as_ref(), sid).into());
}

pub fn open_user_modal(app: &AppWindow, snap: &UiSnapshot, user: &UserView) {
    app.set_um_tab(0);
    app.set_um_session(user.session as i32);
    app.set_um_name(user.name.clone().into());
    app.set_um_is_self(user.is_self);
    app.set_um_registered(user.user_id.is_some());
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
    app.set_um_stats_summary(format_user_stats(snap.user_stats.as_ref(), user.session).into());
    app.set_um_remote_comment(user.comment.clone().unwrap_or_default().into());
    app.set_um_local_comment(user.local_comment.clone().unwrap_or_default().into());
    app.set_um_srv_mute(user.server_mute);
    app.set_um_srv_deaf(user.server_deaf);
    app.set_um_srv_suppress(user.suppressed);
    app.set_um_srv_priority(user.server_priority);
    app.set_um_kick_reason("".into());

    let chans = ordered_channels(snap);
    let ch_names: Vec<SharedString> = chans
        .iter()
        .map(|c| SharedString::from(format!("{} (#{})", c.name, c.id)))
        .collect();
    let ch_idx = chans
        .iter()
        .position(|c| c.id == user.channel_id)
        .unwrap_or(0);
    let ch_val = ch_names.get(ch_idx).cloned().unwrap_or_default();
    app.set_um_channel_names(ModelRc::new(VecModel::from(ch_names)));
    app.set_um_move_ch_idx(ch_idx as i32);
    app.set_um_move_ch_val(ch_val);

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

pub fn sync_channel_modal_live(app: &AppWindow, snap: &UiSnapshot, ch: &ChannelView) {
    app.set_cm_name(ch.name.clone().into());
    let max_u = ch
        .max_users
        .filter(|&m| m > 0)
        .map_or("Unlimited".to_owned(), |m| m.to_string());
    let perms_str = ch
        .permissions
        .map_or("Unknown".to_owned(), |p| format!("0x{p:X}"));
    app.set_cm_info_summary(
        format!(
            "Channel ID: {} | Position: {} | Users: {} (Max: {}) | Temp: {} | Perms: {}",
            ch.id,
            ch.position,
            ch.user_count,
            max_u,
            if ch.temporary { "Yes" } else { "No" },
            perms_str
        )
        .into(),
    );
    app.set_cm_description_ro(ch.description.clone().unwrap_or_default().into());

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

pub fn open_channel_modal(app: &AppWindow, snap: &UiSnapshot, ch: &ChannelView) -> Vec<u32> {
    app.set_cm_tab(0);
    app.set_cm_id(ch.id as i32);
    sync_channel_modal_live(app, snap, ch);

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
    app.set_cm_other_channel_names(ModelRc::new(VecModel::from(other_names)));
    app.set_cm_link_target_idx(0);
    app.set_cm_link_target_val(first_name);

    app.set_cm_create_mode(false);
    app.set_cm_edit_name(ch.name.clone().into());
    app.set_cm_edit_desc(ch.description.clone().unwrap_or_default().into());
    app.set_cm_edit_pos(ch.position.to_string().into());
    app.set_cm_edit_max_users(ch.max_users.unwrap_or(0).to_string().into());
    app.set_cm_edit_temp(false);

    let acl_for_ch = snap.active_acl.as_ref().filter(|a| a.channel_id == ch.id);
    sync_acl_model(app, acl_for_ch);

    app.set_active_modal("channel-menu".into());
    other_ids
}

pub fn perm_mask_labels(mask: u32) -> String {
    const FLAGS: [(u32, &str); 13] = [
        (0x00001, "Write"),
        (0x00002, "Traverse"),
        (0x00004, "Enter"),
        (0x00008, "Speak"),
        (0x00010, "MuteDeaf"),
        (0x00020, "Move"),
        (0x00040, "MakeCh"),
        (0x00080, "Link"),
        (0x00100, "Whisper"),
        (0x00200, "Text"),
        (0x00400, "TempCh"),
        (0x00800, "Listen"),
        (0x10000, "Kick"),
    ];
    let mut parts = Vec::new();
    for (bit, name) in FLAGS {
        if (mask & bit) != 0 {
            parts.push(name);
        }
    }
    if (mask & 0x2_0000) != 0 {
        parts.push("Ban");
    }
    if (mask & 0x4_0000) != 0 {
        parts.push("Reg");
    }
    if parts.is_empty() {
        format!("0x{mask:X}")
    } else {
        parts.join(", ")
    }
}

pub fn format_acl_rule_model(index: usize, r: &AclRuleView) -> AclRuleModel {
    let target = match (&r.group, r.user_id) {
        (Some(g), _) => g.clone(),
        (None, Some(uid)) => format!("User #{uid}"),
        _ => "Everyone".to_owned(),
    };
    let mut flags = Vec::new();
    if r.inherited {
        flags.push("Inherited");
    }
    if r.apply_here {
        flags.push("Here");
    }
    if r.apply_subs {
        flags.push("Subs");
    }
    let mut perm_parts = Vec::new();
    if r.grant != 0 {
        perm_parts.push(format!("Allow: {}", perm_mask_labels(r.grant)));
    }
    if r.deny != 0 {
        perm_parts.push(format!("Deny: {}", perm_mask_labels(r.deny)));
    }
    if perm_parts.is_empty() {
        perm_parts.push("No permissions set".to_owned());
    }
    AclRuleModel {
        index: index as i32,
        target: SharedString::from(target),
        flags: SharedString::from(flags.join(", ")),
        perms: SharedString::from(perm_parts.join(" | ")),
        inherited: r.inherited,
    }
}

pub fn sync_acl_model(app: &AppWindow, acl: Option<&AclView>) {
    if let Some(acl) = acl {
        app.set_cm_acl_inherit(acl.inherit_acls);
        let rules: Vec<AclRuleModel> = acl
            .acls
            .iter()
            .enumerate()
            .map(|(i, r)| format_acl_rule_model(i, r))
            .collect();
        app.set_acl_rules(ModelRc::new(VecModel::from(rules)));
    } else {
        app.set_cm_acl_inherit(true);
        app.set_acl_rules(ModelRc::new(VecModel::default()));
    }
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
    if app.get_acl_perm_text() {
        mask |= 0x200;
    }
    if app.get_acl_perm_listen() {
        mask |= 0x800;
    }
    let (user_id, group) = if let Some(num) = target.strip_prefix('#') {
        if let Ok(uid) = num.trim().parse::<u32>() {
            (Some(uid), None)
        } else {
            (None, Some(target.to_owned()))
        }
    } else if let Ok(uid) = target.parse::<u32>() {
        (Some(uid), None)
    } else {
        (None, Some(target.to_owned()))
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

pub fn format_ban_duration(secs: u32) -> String {
    if secs == 0 {
        "Permanent".to_owned()
    } else if secs >= 3600 {
        format!("{}h", secs / 3600)
    } else {
        format!("{}m", (secs / 60).max(1))
    }
}

pub fn sync_ban_list_model(app: &AppWindow, bans: &[BanView]) {
    let models: Vec<BanEntryModel> = bans
        .iter()
        .enumerate()
        .map(|(idx, b)| BanEntryModel {
            index: idx as i32,
            name: SharedString::from(b.name.as_str()),
            address: SharedString::from(format!("{}/{}", b.address, b.mask)),
            reason: SharedString::from(b.reason.as_str()),
            duration_text: SharedString::from(format_ban_duration(b.duration)),
        })
        .collect();
    app.set_ban_entries(ModelRc::new(VecModel::from(models)));
}

pub fn sync_server_hub_models(app: &AppWindow, snap: &UiSnapshot) {
    let info_text = if let Some(si) = &snap.server_info {
        let mut lines = Vec::new();
        lines.push(format!("Endpoint: {}:{}", si.host, si.port));
        lines.push(format!(
            "Version: {} ({})",
            si.version.as_deref().unwrap_or("Unknown"),
            si.release.as_deref().unwrap_or("Murmur")
        ));
        if let Some(os) = &si.os {
            lines.push(format!("Server OS: {os}"));
        }
        lines.push(format!(
            "Max Bandwidth: {} | Max Users: {} | HTML: {} | Recording Allowed: {}",
            si.max_bandwidth_bps
                .map_or("Unlimited".to_owned(), |b| format!("{} kbps", b / 1000)),
            si.max_users.map_or("Unlimited".to_owned(), |m| m.to_string()),
            if si.allow_html { "Yes" } else { "No" },
            if si.recording_allowed { "Yes" } else { "No" }
        ));
        if let Some(issuer) = &si.cert_issuer {
            lines.push(format!("Cert Issuer: {issuer}"));
        }
        if let Some(sha1) = &si.cert_sha1 {
            lines.push(format!("Cert SHA-1: {sha1}"));
        }
        if let Some(sha256) = &si.cert_sha256 {
            lines.push(format!("Cert SHA-256: {sha256}"));
        }
        if let Some(welcome) = &si.welcome_text {
            let plain = strip_html_basic(welcome);
            if !plain.is_empty() {
                lines.push(format!("Welcome: {plain}"));
            }
        }
        lines.join("\n")
    } else {
        "Not connected to a server.".to_owned()
    };
    app.set_server_info_text(info_text.into());

    let own_comment = snap
        .own_session
        .and_then(|sid| snap.users.get(&sid))
        .and_then(|u| u.comment.clone())
        .unwrap_or_default();
    if app.get_sh_own_comment().is_empty() && !own_comment.is_empty() {
        app.set_sh_own_comment(own_comment.into());
    }

    let tokens: Vec<SharedString> = snap
        .access_tokens
        .iter()
        .map(|t| SharedString::from(t.as_str()))
        .collect();
    app.set_access_tokens(ModelRc::new(VecModel::from(tokens)));

    sync_ban_list_model(app, &snap.ban_list);

    let reg_models: Vec<RegisteredUserModel> = snap
        .registered_users
        .iter()
        .map(|u| RegisteredUserModel {
            user_id: u.user_id as i32,
            name: SharedString::from(u.name.as_str()),
            last_seen: SharedString::from(u.last_seen.as_str()),
        })
        .collect();
    app.set_registered_users(ModelRc::new(VecModel::from(reg_models)));
}

pub fn open_server_hub_modal(app: &AppWindow, snap: &UiSnapshot) {
    app.set_sh_tab(0);
    app.set_sh_own_comment(
        snap.own_session
            .and_then(|sid| snap.users.get(&sid))
            .and_then(|u| u.comment.clone())
            .unwrap_or_default()
            .into(),
    );
    sync_server_hub_models(app, snap);
    app.set_active_modal("server-hub".into());
}
