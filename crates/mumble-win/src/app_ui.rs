use std::cell::RefCell;
use std::collections::HashSet;
use std::rc::Rc;
use std::time::Duration;

use mumble_core::{
    AclView, AudioDeviceList, AudioDiagnosticsSnapshot, BanView, ChatTargetMode,
    ConfigTransmitMode, ConnectionStatus, CoreCommand, CoreEngine, CueKind, PttKeyBind,
    RxNoiseSuppressionMode, ShortcutsConfig, TofuDecision, TransportKind, TreeRow, UiSnapshot,
    UserView, WhisperTargetMode, build_tree_rows, regenerate_client_identity,
};
use slint::{CloseRequestResponse, ComponentHandle, ModelRc, SharedString, Timer, TimerMode, VecModel};

pub use crate::ui_modals::*;
use crate::{AppWindow, ChatEntryModel, TreeRowModel};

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
    pub recording_active: bool,
    pub loopback_test_active: bool,
    pub whisper_active: bool,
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
            recording_active: false,
            loopback_test_active: false,
            whisper_active: false,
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
            recording_active: snap.recording_active,
            loopback_test_active: snap.loopback_test_active,
            whisper_active: snap.whisper_active,
        }
    }
}

#[derive(Debug, Default)]
pub struct MeterCache {
    rms_norm: Option<f32>,
    peak_norm: Option<f32>,
    tx_active: Option<bool>,
    whisper_active: Option<bool>,
    diag_line: Option<String>,
    silent_alert: Option<bool>,
}

fn build_filtered_tree_rows(snap: &UiSnapshot, collapsed: &HashSet<u32>, filter: &str) -> Vec<TreeRow> {
    let q = filter.trim().to_ascii_lowercase();
    if q.is_empty() {
        return build_tree_rows(snap, collapsed);
    }

    let mut matched_users = HashSet::new();
    let mut visible_channels = HashSet::new();

    for (&uid, u) in &snap.users {
        if u.name.to_ascii_lowercase().contains(&q) {
            matched_users.insert(uid);
            visible_channels.insert(u.channel_id);
        }
    }
    for (&cid, ch) in &snap.channels {
        if ch.name.to_ascii_lowercase().contains(&q) {
            visible_channels.insert(cid);
        }
    }

    // Walk ancestors so every matching channel or user stays anchored in its hierarchy.
    let initial: Vec<u32> = visible_channels.iter().copied().collect();
    for cid in initial {
        let mut cur = Some(cid);
        for _ in 0..snap.channels.len() {
            let Some(id) = cur else { break };
            visible_channels.insert(id);
            cur = snap.channels.get(&id).and_then(|c| c.parent);
        }
    }

    let empty_collapsed = HashSet::new();
    build_tree_rows(snap, &empty_collapsed)
        .into_iter()
        .filter(|row| match row {
            TreeRow::Channel { id, .. } => visible_channels.contains(id),
            TreeRow::User { session, .. } => matched_users.contains(session)
                || snap
                    .users
                    .get(session)
                    .is_some_and(|u| {
                        snap.channels
                            .get(&u.channel_id)
                            .is_some_and(|c| c.name.to_ascii_lowercase().contains(&q))
                    }),
        })
        .collect()
}

pub fn sync_structural(
    app: &AppWindow,
    snap: &UiSnapshot,
    collapsed: &HashSet<u32>,
    selected: Option<(bool, u32)>,
    tray_available: bool,
    tree_filter: &str,
    show_user_count: bool,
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
    app.set_recording_active(snap.recording_active);
    app.set_whisper_active(snap.whisper_active);
    app.set_tray_available(tray_available);
    app.set_status_text(status_text.into());
    app.set_status_kind(status_kind);

    let flat_rows = build_filtered_tree_rows(snap, collapsed, tree_filter);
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
                let mut suffix = String::new();
                if show_user_count && ch.user_count > 0 {
                    use std::fmt::Write as _;
                    let _ = write!(suffix, " ({})", ch.user_count);
                }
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
                    is_listening: ch.is_listening,
                    is_linked: !ch.links.is_empty(),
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
                    is_listening: false,
                    is_linked: false,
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
            target_label: SharedString::from(e.target_label.as_str()),
            target_kind: match e.target_mode {
                ChatTargetMode::Channel => 0,
                ChatTargetMode::Tree => 1,
                ChatTargetMode::DirectUser => 2,
                ChatTargetMode::System => 3,
            },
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
    } else if user.self_mute || user.server_mute {
        s.push_str(" [Mute]");
    } else if user.suppressed {
        s.push_str(" [Sup]");
    }
    if user.prefs.local_mute {
        s.push_str(" [LocalMute]");
    }
    if user.recording {
        s.push_str(" [Rec]");
    }
    if user.user_id.is_some() {
        s.push_str(" [Reg]");
    }
    if user.comment.as_deref().is_some_and(|c| !c.is_empty())
        || user.local_comment.as_deref().is_some_and(|c| !c.is_empty())
    {
        s.push_str(" [Note]");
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
            } else if meta.loopback_test_active {
                "Loopback Test".to_owned()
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

            let whisper_part = if meta.whisper_active { " | WHISPER" } else { "" };
            let rec_part = if meta.recording_active { " | REC" } else { "" };
            let loop_part = if meta.loopback_test_active && meta.is_connected {
                " | LOOPBACK"
            } else {
                ""
            };

            let line = format!(
                "{net_part} | {cap_part} | {tx_part}{aec_part}{xrun_part}{whisper_part}{rec_part}{loop_part}"
            );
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
    if cache.whisper_active != Some(meta.whisper_active) {
        cache.whisper_active = Some(meta.whisper_active);
        app.set_whisper_active(meta.whisper_active);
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ChatSendTarget {
    #[default]
    CurrentChannel,
    ChannelTree(u32),
    DirectUser(u32),
}

pub fn update_chat_target_ui(app: &AppWindow, snap: &UiSnapshot, target: ChatSendTarget) {
    match target {
        ChatSendTarget::CurrentChannel => {
            let name = snap
                .own_channel_id
                .and_then(|cid| snap.channels.get(&cid))
                .map(|c| format!("#{}", c.name))
                .unwrap_or_else(|| "Current Channel".to_owned());
            app.set_chat_target_label(format!("To: {name}").into());
            app.set_chat_target_kind(0);
        }
        ChatSendTarget::ChannelTree(cid) => {
            let name = snap
                .channels
                .get(&cid)
                .map(|c| c.name.clone())
                .unwrap_or_else(|| format!("Channel {cid}"));
            app.set_chat_target_label(format!("To: Tree #{name}").into());
            app.set_chat_target_kind(1);
        }
        ChatSendTarget::DirectUser(sid) => {
            let name = snap
                .users
                .get(&sid)
                .map(|u| u.name.clone())
                .unwrap_or_else(|| format!("Session {sid}"));
            app.set_chat_target_label(format!("To: DM @{name}").into());
            app.set_chat_target_kind(2);
        }
    }
}

pub struct UiHostHooks {
    pub tray_available: bool,
    pub on_hide_to_tray: Rc<dyn Fn()>,
    pub on_quit: Rc<dyn Fn()>,
    pub on_hotkeys_changed: Rc<dyn Fn(bool, PttKeyBind, ShortcutsConfig)>,
}

struct UiState {
    last_snapshot_version: u64,
    last_devices: AudioDeviceList,
    collapsed: HashSet<u32>,
    selected: Option<(bool, u32)>,
    tree_filter: String,
    chat_target: ChatSendTarget,
    mic_preview: bool,
    loopback_test: bool,
    pending_tofu_id: Option<u64>,
    selected_bookmark: Option<usize>,
    editing_acl: Option<AclView>,
    last_acl_snapshot: Option<AclView>,
    editing_bans: Vec<BanView>,
    last_ban_snapshot: Vec<BanView>,
    link_other_ids: Vec<u32>,
    move_channel_ids: Vec<u32>,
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
            tree_filter: String::new(),
            chat_target: ChatSendTarget::CurrentChannel,
            mic_preview: false,
            loopback_test: false,
            pending_tofu_id: None,
            selected_bookmark: None,
            editing_acl: None,
            last_acl_snapshot: None,
            editing_bans: Vec::new(),
            last_ban_snapshot: Vec::new(),
            link_other_ids: Vec::new(),
            move_channel_ids: Vec::new(),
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
        let (cur_ver, audio_active, cfg) = {
            let core_ref = self.core.borrow();
            (
                core_ref.snapshot_version(),
                core_ref.is_audio_active(),
                core_ref.config_copy(),
            )
        };

        let ver_changed = self.state.borrow().last_snapshot_version != cur_ver;
        if ver_changed {
            let snap = self.core.borrow().snapshot();
            let (
                collapsed_copy,
                selected_copy,
                filter_copy,
                prev_tofu_id,
                prev_devices,
                chat_target,
                selected_bm,
            ) = {
                let mut st = self.state.borrow_mut();
                st.last_snapshot_version = cur_ver;
                st.meta = DiagBarMeta::from_snapshot(&snap, audio_active);
                st.loopback_test = snap.loopback_test_active;
                let prev_devs = if st.last_devices != snap.devices {
                    Some(std::mem::replace(&mut st.last_devices, snap.devices.clone()))
                } else {
                    None
                };
                if st.last_acl_snapshot != snap.active_acl {
                    st.last_acl_snapshot = snap.active_acl.clone();
                    st.editing_acl = snap.active_acl.clone();
                }
                if st.last_ban_snapshot != snap.ban_list {
                    st.last_ban_snapshot = snap.ban_list.clone();
                    st.editing_bans = snap.ban_list.clone();
                }
                (
                    st.collapsed.clone(),
                    st.selected,
                    st.tree_filter.clone(),
                    st.pending_tofu_id,
                    prev_devs,
                    st.chat_target,
                    st.selected_bookmark,
                )
            };

            sync_structural(
                app,
                &snap,
                &collapsed_copy,
                selected_copy,
                self.tray_available,
                &filter_copy,
                cfg.ui.show_user_count,
            );
            update_chat_target_ui(app, &snap, chat_target);

            let active_modal = app.get_active_modal();
            if active_modal == "connect" {
                sync_bookmarks_model(app, &cfg, &snap, selected_bm);
            } else if active_modal == "settings" {
                if let Some(prev) = prev_devices {
                    let in_idx = app.get_set_in_dev_idx();
                    let selected_in = if in_idx > 0 {
                        prev.inputs.get((in_idx - 1) as usize).map(|d| d.id.clone())
                    } else if prev.inputs.is_empty() {
                        cfg.audio.input_device_id.clone()
                    } else {
                        None
                    };
                    let out_idx = app.get_set_out_dev_idx();
                    let selected_out = if out_idx > 0 {
                        prev.outputs.get((out_idx - 1) as usize).map(|d| d.id.clone())
                    } else if prev.outputs.is_empty() {
                        cfg.audio.output_device_id.clone()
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
            } else if active_modal == "user-menu" {
                let target_sess = app.get_um_session() as u32;
                if let Some(user) = snap.users.get(&target_sess) {
                    app.set_um_registered(user.user_id.is_some());
                    app.set_um_srv_mute(user.server_mute);
                    app.set_um_srv_deaf(user.server_deaf);
                    app.set_um_srv_suppress(user.suppressed);
                    app.set_um_srv_priority(user.server_priority);
                    if !user.is_self {
                        app.set_um_remote_comment(user.comment.clone().unwrap_or_default().into());
                    }
                    app.set_um_telemetry(format_user_telemetry(user).into());
                    sync_user_stats_text(app, &snap);
                } else {
                    app.set_active_modal("".into());
                }
            } else if active_modal == "channel-menu" {
                let target_ch = app.get_cm_id() as u32;
                if let Some(ch) = snap.channels.get(&target_ch) {
                    sync_channel_modal_live(app, &snap, ch);
                    let acl_for_ch = self
                        .state
                        .borrow()
                        .editing_acl
                        .clone()
                        .filter(|a| a.channel_id == target_ch);
                    sync_acl_model(app, acl_for_ch.as_ref());
                } else {
                    app.set_active_modal("".into());
                }
            } else if active_modal == "server-hub" {
                sync_server_hub_models(app, &snap);
                let bans = self.state.borrow().editing_bans.clone();
                sync_ban_list_model(app, &bans);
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
        let (was_preview, was_loopback) = {
            let mut st = self.state.borrow_mut();
            let p = st.mic_preview;
            let l = st.loopback_test;
            st.mic_preview = false;
            st.loopback_test = false;
            (p, l)
        };
        let c = self.core.borrow();
        if was_preview {
            c.send(CoreCommand::SetAudioPreview(false));
        }
        if was_loopback {
            c.send(CoreCommand::SetLoopbackTest(false));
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

    // ---- Main Toolbar ----
    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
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
                    let sel = rt.state.borrow().selected_bookmark;
                    open_connect_modal(&app, &cfg, &snap, sel);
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
        let app_w = app.as_weak();
        app.on_toolbar_record_clicked(move || {
            let Some(app) = app_w.upgrade() else { return };
            if app.get_recording_active() {
                core.borrow().send(CoreCommand::StopRecording);
            } else {
                core.borrow().send(CoreCommand::StartRecording);
            }
        });
    }

    {
        let core = Rc::clone(&core);
        let app_w = app.as_weak();
        app.on_toolbar_server_clicked(move || {
            let Some(app) = app_w.upgrade() else { return };
            let snap = core.borrow().snapshot();
            open_server_hub_modal(&app, &snap);
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_toolbar_settings_clicked(move || {
            let Some(app) = app_w.upgrade() else { return };
            let (cfg, snap, cfg_dir) = {
                let c = core.borrow();
                c.send(CoreCommand::RefreshDevices);
                (c.config_copy(), c.snapshot(), c.config_dir().to_path_buf())
            };
            let mic_preview = {
                let mut st = rt.state.borrow_mut();
                st.last_devices = snap.devices.clone();
                st.mic_preview
            };
            open_settings_modal(&app, &cfg, &snap, &cfg_dir, mic_preview);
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

    // ---- Tree & Chat ----
    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_tree_filter_changed(move |text| {
            let Some(app) = app_w.upgrade() else { return };
            let (collapsed_copy, selected_copy, filter_copy) = {
                let mut st = rt.state.borrow_mut();
                st.tree_filter = text.to_string();
                (st.collapsed.clone(), st.selected, st.tree_filter.clone())
            };
            let c = core.borrow();
            let snap = c.snapshot();
            let cfg = c.config_copy();
            sync_structural(
                &app,
                &snap,
                &collapsed_copy,
                selected_copy,
                rt.tray_available,
                &filter_copy,
                cfg.ui.show_user_count,
            );
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_toggle_channel_collapse(move |id| {
            let Some(app) = app_w.upgrade() else { return };
            let cid = id as u32;
            let (collapsed_copy, selected_copy, filter_copy) = {
                let mut st = rt.state.borrow_mut();
                if !st.collapsed.remove(&cid) {
                    st.collapsed.insert(cid);
                }
                (st.collapsed.clone(), st.selected, st.tree_filter.clone())
            };
            let c = core.borrow();
            let snap = c.snapshot();
            let cfg = c.config_copy();
            sync_structural(
                &app,
                &snap,
                &collapsed_copy,
                selected_copy,
                rt.tray_available,
                &filter_copy,
                cfg.ui.show_user_count,
            );
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_select_tree_row(move |is_ch, id| {
            let Some(app) = app_w.upgrade() else { return };
            let sel = Some((is_ch, id as u32));
            let (collapsed_copy, filter_copy) = {
                let mut st = rt.state.borrow_mut();
                st.selected = sel;
                (st.collapsed.clone(), st.tree_filter.clone())
            };
            let c = core.borrow();
            let snap = c.snapshot();
            let cfg = c.config_copy();
            sync_structural(
                &app,
                &snap,
                &collapsed_copy,
                sel,
                rt.tray_available,
                &filter_copy,
                cfg.ui.show_user_count,
            );
        });
    }

    {
        let core = Rc::clone(&core);
        let app_w = app.as_weak();
        app.on_join_channel(move |id| {
            core.borrow().send(CoreCommand::JoinChannel(id as u32));
            if let Some(app) = app_w.upgrade()
                && app.get_active_modal() == "channel-menu"
            {
                app.set_active_modal("".into());
            }
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_open_user_menu(move |session| {
            let Some(app) = app_w.upgrade() else { return };
            let sid = session as u32;
            let c = core.borrow();
            let snap = c.snapshot();
            if let Some(user) = snap.users.get(&sid) {
                let chans = ordered_channels(&snap);
                rt.state.borrow_mut().move_channel_ids = chans.iter().map(|ch| ch.id).collect();
                c.send(CoreCommand::RequestBlobs {
                    comment_sessions: vec![sid],
                    channel_descriptions: Vec::new(),
                });
                c.send(CoreCommand::RequestUserStats {
                    session: sid,
                    stats_only: false,
                });
                open_user_modal(&app, &snap, user);
            }
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_open_channel_menu(move |channel_id| {
            let Some(app) = app_w.upgrade() else { return };
            let cid = channel_id as u32;
            let c = core.borrow();
            let snap = c.snapshot();
            if let Some(ch) = snap.channels.get(&cid) {
                let other_ids = open_channel_modal(&app, &snap, ch);
                {
                    let mut st = rt.state.borrow_mut();
                    st.link_other_ids = other_ids;
                    if st.editing_acl.as_ref().is_some_and(|a| a.channel_id != cid) {
                        st.editing_acl = None;
                    }
                }
                c.send(CoreCommand::RequestBlobs {
                    comment_sessions: Vec::new(),
                    channel_descriptions: vec![cid],
                });
                c.send(CoreCommand::QueryPermissions(cid));
            }
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_set_chat_target_mode(move |mode| {
            let Some(app) = app_w.upgrade() else { return };
            let snap = core.borrow().snapshot();
            let target = if mode == 1 {
                let cid = rt
                    .state
                    .borrow()
                    .selected
                    .and_then(|(is_ch, id)| is_ch.then_some(id))
                    .or(snap.own_channel_id)
                    .unwrap_or(0);
                ChatSendTarget::ChannelTree(cid)
            } else {
                ChatSendTarget::CurrentChannel
            };
            rt.state.borrow_mut().chat_target = target;
            update_chat_target_ui(&app, &snap, target);
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        app.on_send_chat(move |text| {
            let trimmed = text.trim();
            if trimmed.is_empty() {
                return;
            }
            let target = rt.state.borrow().chat_target;
            let c = core.borrow();
            match target {
                ChatSendTarget::CurrentChannel => {
                    let ch_id = c.snapshot().own_channel_id;
                    c.send(CoreCommand::SendText {
                        channel_id: ch_id,
                        message: trimmed.to_owned(),
                    });
                }
                ChatSendTarget::ChannelTree(cid) => {
                    c.send(CoreCommand::SendTreeText {
                        channel_id: cid,
                        message: trimmed.to_owned(),
                    });
                }
                ChatSendTarget::DirectUser(sid) => {
                    c.send(CoreCommand::SendDirectText {
                        session: sid,
                        message: trimmed.to_owned(),
                    });
                }
            }
        });
    }

    // ---- Connect & Bookmarks ----
    {
        let core = Rc::clone(&core);
        app.on_ping_all_bookmarks(move || {
            let c = core.borrow();
            let targets: Vec<(String, u16)> = c
                .config_copy()
                .servers
                .into_iter()
                .map(|s| (s.host, s.port))
                .collect();
            if !targets.is_empty() {
                c.send(CoreCommand::PingServers(targets));
            }
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_select_bookmark(move |idx| {
            let Some(app) = app_w.upgrade() else { return };
            let i = idx.max(0) as usize;
            let (cfg, snap) = {
                let c = core.borrow();
                (c.config_copy(), c.snapshot())
            };
            rt.state.borrow_mut().selected_bookmark = Some(i);
            sync_bookmarks_model(&app, &cfg, &snap, Some(i));
            if let Some(srv) = cfg.servers.get(i) {
                fill_connect_fields_from_bookmark(&app, srv);
            }
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_connect_bookmark(move |idx| {
            let Some(app) = app_w.upgrade() else { return };
            let i = idx.max(0) as usize;
            let c = core.borrow();
            let cfg = c.config_copy();
            if let Some(srv) = cfg.servers.get(i) {
                rt.state.borrow_mut().selected_bookmark = Some(i);
                app.set_active_modal("".into());
                c.send(CoreCommand::Connect {
                    host: srv.host.clone(),
                    port: srv.port,
                    username: srv.username.clone(),
                    password: srv.password.clone(),
                    tokens: srv.tokens.clone(),
                });
            }
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_delete_bookmark(move |idx| {
            let Some(app) = app_w.upgrade() else { return };
            let i = idx.max(0) as usize;
            let c = core.borrow();
            c.update_ui_settings(|cfg| {
                cfg.remove_server(i);
            });
            let cfg = c.config_copy();
            let snap = c.snapshot();
            let mut st = rt.state.borrow_mut();
            st.selected_bookmark = None;
            sync_bookmarks_model(&app, &cfg, &snap, None);
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_save_bookmark(move || {
            let Some(app) = app_w.upgrade() else { return };
            match read_connect_from_ui(&app) {
                Ok((h, p, u, pw)) => {
                    app.set_conn_error("".into());
                    let label = app.get_conn_name().trim().to_owned();
                    let name = if label.is_empty() {
                        format!("{h}:{p}")
                    } else {
                        label
                    };
                    let tokens = parse_tokens_csv(&app.get_conn_tokens());
                    let auto_connect = app.get_conn_auto_connect();
                    let c = core.borrow();
                    c.update_ui_settings(|cfg| {
                        cfg.upsert_server(mumble_core::SavedServer {
                            name,
                            host: h,
                            port: p,
                            username: u,
                            password: pw,
                            tokens,
                            auto_connect,
                        });
                    });
                    let cfg = c.config_copy();
                    let snap = c.snapshot();
                    let sel = rt.state.borrow().selected_bookmark;
                    sync_bookmarks_model(&app, &cfg, &snap, sel);
                }
                Err(msg) => {
                    app.set_conn_error(msg.into());
                }
            }
        });
    }

    {
        let core = Rc::clone(&core);
        let app_w = app.as_weak();
        app.on_submit_connect(move |host, port, user, pass| {
            let Some(app) = app_w.upgrade() else { return };
            match parse_connect_inputs(&host, &port, &user, &pass) {
                Ok((h, p, u, pw)) => {
                    let tokens = parse_tokens_csv(&app.get_conn_tokens());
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
                        tokens,
                    });
                }
                Err(msg) => {
                    app.set_conn_error(msg.into());
                }
            }
        });
    }

    // ---- Settings ----
    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        let hotkeys_cb = Rc::clone(&hooks.on_hotkeys_changed);
        app.on_submit_settings(move || {
            let Some(app) = app_w.upgrade() else { return };
            let (cfg, snap) = {
                let c = core.borrow();
                (c.config_copy(), c.snapshot())
            };
            let (new_audio, new_shortcuts, new_whisper, new_network, new_ui) =
                read_settings_from_ui(&app, &cfg, &snap);

            {
                let c = core.borrow();
                c.update_ui_settings(|cfg_mut| {
                    cfg_mut.ui = new_ui;
                });
                c.send(CoreCommand::UpdateAudioSettings(new_audio.clone()));
                c.send(CoreCommand::UpdateShortcutsConfig(new_shortcuts));
                c.send(CoreCommand::UpdateWhisperConfig(new_whisper));
                c.send(CoreCommand::UpdateNetworkConfig(new_network));
            }

            let (was_preview, was_loopback) = {
                let mut st = rt.state.borrow_mut();
                let p = st.mic_preview;
                let l = st.loopback_test;
                st.mic_preview = false;
                st.loopback_test = false;
                st.meta.transmit_mode = new_audio.transmit_mode;
                st.meta.ptt_key = new_audio.ptt_key;
                st.meta.aec_enabled = new_audio.enable_aec3 && new_audio.loopback_aec_enabled;
                (p, l)
            };
            if was_preview {
                app.set_set_mic_preview(false);
                core.borrow().send(CoreCommand::SetAudioPreview(false));
            }
            if was_loopback {
                app.set_set_loopback_test(false);
                core.borrow().send(CoreCommand::SetLoopbackTest(false));
            }
            hotkeys_cb(
                new_audio.transmit_mode == ConfigTransmitMode::PushToTalk,
                new_audio.ptt_key,
                new_shortcuts,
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
        app.on_toggle_loopback_test(move |enabled| {
            rt.state.borrow_mut().loopback_test = enabled;
            core.borrow().send(CoreCommand::SetLoopbackTest(enabled));
            if let Some(app) = app_w.upgrade() {
                rt.sync_diag_timer(&app, enabled || core.borrow().is_audio_active());
            }
        });
    }

    {
        let core = Rc::clone(&core);
        app.on_test_cue_clicked(move || {
            let c = core.borrow();
            c.send(CoreCommand::PlayCue(CueKind::Connected));
        });
    }

    {
        let core = Rc::clone(&core);
        let app_w = app.as_weak();
        app.on_regenerate_client_cert(move || {
            let Some(app) = app_w.upgrade() else { return };
            let cfg_dir = core.borrow().config_dir().to_path_buf();
            match regenerate_client_identity(&cfg_dir) {
                Ok(summary) => {
                    app.set_cert_path(summary.cert_path.into());
                    app.set_cert_sha1(summary.sha1_hex.into());
                    app.set_cert_sha256(summary.sha256_hex.into());
                    app.set_cert_status("Generated new P-256 client certificate.".into());
                }
                Err(e) => {
                    app.set_cert_status(format!("Regenerate failed: {e}").into());
                }
            }
        });
    }

    {
        let core = Rc::clone(&core);
        let app_w = app.as_weak();
        app.on_delete_known_cert(move |key| {
            let Some(app) = app_w.upgrade() else { return };
            let c = core.borrow();
            c.send(CoreCommand::DeleteKnownCert(key.to_string()));
            c.update_ui_settings(|cfg| {
                cfg.known_certs.remove(key.as_str());
            });
            let cfg = c.config_copy();
            sync_known_certs_model(&app, &cfg);
        });
    }

    {
        let core = Rc::clone(&core);
        let app_w = app.as_weak();
        app.on_clear_known_certs(move || {
            let Some(app) = app_w.upgrade() else { return };
            let c = core.borrow();
            c.send(CoreCommand::ClearKnownCerts);
            c.update_ui_settings(|cfg| {
                cfg.known_certs.clear();
            });
            let cfg = c.config_copy();
            sync_known_certs_model(&app, &cfg);
        });
    }

    // ---- TOFU ----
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

    // ---- User Modal ----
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
        app.on_refresh_user_stats(move |session| {
            core.borrow().send(CoreCommand::RequestUserStats {
                session: session as u32,
                stats_only: false,
            });
        });
    }

    {
        let core = Rc::clone(&core);
        app.on_save_own_comment(move |comment| {
            core.borrow()
                .send(CoreCommand::SetOwnComment(comment.to_string()));
        });
    }

    {
        let core = Rc::clone(&core);
        app.on_save_local_comment(move |session, comment| {
            let c = core.borrow();
            let snap = c.snapshot();
            if let Some(u) = snap.users.get(&(session as u32)) {
                let key = match u.cert_hash.as_deref() {
                    Some(h) if !h.is_empty() => format!("cert:{h}"),
                    _ => format!("name:{}", u.name),
                };
                c.send(CoreCommand::SetLocalUserComment {
                    key,
                    comment: comment.to_string(),
                });
            }
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_start_dm(move |session| {
            let Some(app) = app_w.upgrade() else { return };
            let target = ChatSendTarget::DirectUser(session as u32);
            rt.state.borrow_mut().chat_target = target;
            let snap = core.borrow().snapshot();
            update_chat_target_ui(&app, &snap, target);
            app.set_active_modal("".into());
        });
    }

    {
        let core = Rc::clone(&core);
        app.on_register_self(move || {
            core.borrow().send(CoreCommand::RegisterSelf);
        });
    }

    {
        let core = Rc::clone(&core);
        app.on_register_user(move |session| {
            core.borrow().send(CoreCommand::RegisterUser(session as u32));
        });
    }

    {
        let core = Rc::clone(&core);
        let app_w = app.as_weak();
        app.on_apply_admin_user_state(move || {
            let Some(app) = app_w.upgrade() else { return };
            core.borrow().send(CoreCommand::AdminSetUserState {
                session: app.get_um_session() as u32,
                mute: Some(app.get_um_srv_mute()),
                deaf: Some(app.get_um_srv_deaf()),
                suppress: Some(app.get_um_srv_suppress()),
                priority_speaker: Some(app.get_um_srv_priority()),
            });
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        app.on_move_user_to_channel(move |session, ch_idx| {
            let cid = rt
                .state
                .borrow()
                .move_channel_ids
                .get(ch_idx.max(0) as usize)
                .copied();
            if let Some(channel_id) = cid {
                core.borrow().send(CoreCommand::MoveUser {
                    session: session as u32,
                    channel_id,
                });
            }
        });
    }

    {
        let core = Rc::clone(&core);
        let app_w = app.as_weak();
        app.on_kick_ban_user(move |session, reason, ban| {
            let r = reason.trim();
            core.borrow().send(CoreCommand::KickBanUser {
                session: session as u32,
                reason: (!r.is_empty()).then(|| r.to_owned()),
                ban,
            });
            if let Some(app) = app_w.upgrade() {
                app.set_active_modal("".into());
            }
        });
    }

    // ---- Channel Modal ----
    {
        let core = Rc::clone(&core);
        app.on_toggle_listen_channel(move |channel_id, listen| {
            core.borrow().send(CoreCommand::ListenChannel {
                channel_id: channel_id as u32,
                listen,
            });
        });
    }

    {
        let core = Rc::clone(&core);
        app.on_set_listener_volume(move |channel_id, vol_idx| {
            let idx = vol_idx.clamp(0, (USER_VOL_CHOICES.len() - 1) as i32) as usize;
            core.borrow().send(CoreCommand::SetListenerVolume {
                channel_id: channel_id as u32,
                volume: USER_VOL_CHOICES[idx].0,
            });
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_set_chat_tree(move |channel_id| {
            let Some(app) = app_w.upgrade() else { return };
            let target = ChatSendTarget::ChannelTree(channel_id as u32);
            rt.state.borrow_mut().chat_target = target;
            let snap = core.borrow().snapshot();
            update_chat_target_ui(&app, &snap, target);
            app.set_active_modal("".into());
        });
    }

    {
        let core = Rc::clone(&core);
        app.on_set_whisper_channel(move |channel_id| {
            let c = core.borrow();
            let mut next_whisper = c.config_copy().whisper;
            next_whisper.mode = WhisperTargetMode::ChannelTree;
            next_whisper.channel_id = Some(channel_id as u32);
            c.send(CoreCommand::UpdateWhisperConfig(next_whisper));
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        app.on_link_channel(move |channel_id, other_idx, is_link| {
            let target = rt
                .state
                .borrow()
                .link_other_ids
                .get(other_idx.max(0) as usize)
                .copied();
            if let Some(other_id) = target {
                core.borrow().send(CoreCommand::EditChannel {
                    channel_id: channel_id as u32,
                    name: None,
                    description: None,
                    position: None,
                    max_users: None,
                    add_links: if is_link { vec![other_id] } else { Vec::new() },
                    remove_links: if is_link { Vec::new() } else { vec![other_id] },
                });
            }
        });
    }

    {
        let core = Rc::clone(&core);
        let app_w = app.as_weak();
        app.on_remove_channel(move |channel_id| {
            core.borrow().send(CoreCommand::RemoveChannel(channel_id as u32));
            if let Some(app) = app_w.upgrade() {
                app.set_active_modal("".into());
            }
        });
    }

    {
        let core = Rc::clone(&core);
        let app_w = app.as_weak();
        app.on_submit_channel_edit(move || {
            let Some(app) = app_w.upgrade() else { return };
            let cid = app.get_cm_id() as u32;
            let name = app.get_cm_edit_name().trim().to_owned();
            if name.is_empty() {
                return;
            }
            let desc = app.get_cm_edit_desc().to_string();
            let pos = app.get_cm_edit_pos().trim().parse::<i32>().unwrap_or(0);
            let max_u = app.get_cm_edit_max_users().trim().parse::<u32>().unwrap_or(0);
            if app.get_cm_create_mode() {
                core.borrow().send(CoreCommand::CreateChannel {
                    parent: cid,
                    name,
                    description: desc,
                    temporary: app.get_cm_edit_temp(),
                    position: pos,
                    max_users: max_u,
                });
            } else {
                core.borrow().send(CoreCommand::EditChannel {
                    channel_id: cid,
                    name: Some(name),
                    description: Some(desc),
                    position: Some(pos),
                    max_users: Some(max_u),
                    add_links: Vec::new(),
                    remove_links: Vec::new(),
                });
            }
            app.set_active_modal("".into());
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        app.on_refresh_acl(move |channel_id| {
            rt.state.borrow_mut().last_acl_snapshot = None;
            core.borrow().send(CoreCommand::QueryAcl(channel_id as u32));
        });
    }

    {
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_remove_acl_rule(move |idx| {
            let Some(app) = app_w.upgrade() else { return };
            let cid = app.get_cm_id() as u32;
            let mut st = rt.state.borrow_mut();
            if st.editing_acl.as_ref().is_some_and(|a| a.channel_id != cid) {
                st.editing_acl = None;
            }
            if let Some(acl) = st.editing_acl.as_mut() {
                let i = idx.max(0) as usize;
                if i < acl.acls.len() && !acl.acls[i].inherited {
                    acl.acls.remove(i);
                }
                sync_acl_model(&app, Some(acl));
            }
        });
    }

    {
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_add_acl_rule(move |is_grant| {
            let Some(app) = app_w.upgrade() else { return };
            if let Some(rule) = read_new_acl_rule_from_ui(&app, is_grant) {
                let cid = app.get_cm_id() as u32;
                let cname = app.get_cm_name().to_string();
                let mut st = rt.state.borrow_mut();
                if st.editing_acl.as_ref().is_some_and(|a| a.channel_id != cid) {
                    st.editing_acl = None;
                }
                let acl = st.editing_acl.get_or_insert_with(|| AclView {
                    channel_id: cid,
                    channel_name: cname,
                    inherit_acls: app.get_cm_acl_inherit(),
                    groups: Vec::new(),
                    acls: Vec::new(),
                });
                acl.inherit_acls = app.get_cm_acl_inherit();
                acl.acls.push(rule);
                sync_acl_model(&app, Some(acl));
            }
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_save_acl(move || {
            let Some(app) = app_w.upgrade() else { return };
            let cid = app.get_cm_id() as u32;
            let cname = app.get_cm_name().to_string();
            let mut acl = rt
                .state
                .borrow()
                .editing_acl
                .clone()
                .filter(|a| a.channel_id == cid)
                .unwrap_or(AclView {
                    channel_id: cid,
                    channel_name: cname,
                    inherit_acls: true,
                    groups: Vec::new(),
                    acls: Vec::new(),
                });
            acl.channel_id = cid;
            acl.inherit_acls = app.get_cm_acl_inherit();
            core.borrow().send(CoreCommand::SendAcl(acl));
        });
    }

    // ---- Server Hub Modal ----
    {
        let core = Rc::clone(&core);
        app.on_add_access_token(move |token| {
            let t = token.trim();
            if t.is_empty() {
                return;
            }
            let c = core.borrow();
            let mut tokens = c.snapshot().access_tokens;
            if !tokens.iter().any(|existing| existing == t) {
                tokens.push(t.to_owned());
                c.send(CoreCommand::SetAccessTokens(tokens));
            }
        });
    }

    {
        let core = Rc::clone(&core);
        app.on_remove_access_token(move |idx| {
            let i = idx.max(0) as usize;
            let c = core.borrow();
            let mut tokens = c.snapshot().access_tokens;
            if i < tokens.len() {
                tokens.remove(i);
                c.send(CoreCommand::SetAccessTokens(tokens));
            }
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        app.on_refresh_ban_list(move || {
            rt.state.borrow_mut().last_ban_snapshot.clear();
            core.borrow().send(CoreCommand::QueryBanList);
        });
    }

    {
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_remove_ban_entry(move |idx| {
            let Some(app) = app_w.upgrade() else { return };
            let i = idx.max(0) as usize;
            let mut st = rt.state.borrow_mut();
            if i < st.editing_bans.len() {
                st.editing_bans.remove(i);
            }
            sync_ban_list_model(&app, &st.editing_bans);
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        app.on_save_ban_list(move || {
            let bans = rt.state.borrow().editing_bans.clone();
            core.borrow().send(CoreCommand::SendBanList(bans));
        });
    }

    {
        let core = Rc::clone(&core);
        app.on_refresh_user_list(move || {
            core.borrow().send(CoreCommand::QueryUserList);
        });
    }

    {
        let app_w = app.as_weak();
        app.on_select_registered_user(move |uid, name| {
            if let Some(app) = app_w.upgrade() {
                app.set_sh_reg_uid(uid.to_string().into());
                app.set_sh_reg_name(name);
            }
        });
    }

    {
        let core = Rc::clone(&core);
        app.on_rename_registered_user(move |uid_str, new_name| {
            let clean = new_name.trim();
            if let Ok(user_id) = uid_str.trim().parse::<u32>()
                && !clean.is_empty()
            {
                let c = core.borrow();
                c.send(CoreCommand::ChangeRegisteredUser {
                    user_id,
                    name: Some(clean.to_owned()),
                });
                c.send(CoreCommand::QueryUserList);
            }
        });
    }

    {
        let core = Rc::clone(&core);
        app.on_unregister_user(move |uid_str| {
            if let Ok(user_id) = uid_str.trim().parse::<u32>() {
                let c = core.borrow();
                c.send(CoreCommand::ChangeRegisteredUser {
                    user_id,
                    name: None,
                });
                c.send(CoreCommand::QueryUserList);
            }
        });
    }

    // ---- Modal Close & Window Close ----
    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_close_modal(move || {
            let Some(app) = app_w.upgrade() else { return };
            let current = app.get_active_modal();
            app.set_active_modal("".into());
            if current == "settings" {
                let (was_preview, was_loopback) = {
                    let mut st = rt.state.borrow_mut();
                    let p = st.mic_preview;
                    let l = st.loopback_test;
                    st.mic_preview = false;
                    st.loopback_test = false;
                    (p, l)
                };
                if was_preview {
                    app.set_set_mic_preview(false);
                    core.borrow().send(CoreCommand::SetAudioPreview(false));
                }
                if was_loopback {
                    app.set_set_loopback_test(false);
                    core.borrow().send(CoreCommand::SetLoopbackTest(false));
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
