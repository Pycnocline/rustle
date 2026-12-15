use mumble_core::{
    AudioDiagnosticsSnapshot, ConfigTransmitMode, ConnectionStatus, TransportKind, UiLanguage,
    UiSnapshot, ServerPingView,
};

pub fn is_zh(lang: UiLanguage) -> bool {
    matches!(lang, UiLanguage::Zh)
}

#[inline]
pub fn tr(zh: bool, cn: &'static str, en: &'static str) -> &'static str {
    if zh { cn } else { en }
}

pub fn format_connection_status(
    zh: bool,
    status: &ConnectionStatus,
    transport: TransportKind,
    udp_rtt_ms: Option<u32>,
    pending_tofu: bool,
) -> (String, i32, bool, bool) {
    if pending_tofu && let ConnectionStatus::Connecting { host, port } = status {
        return (
            if zh {
                format!("等待证书验证 {host}:{port}")
            } else {
                format!("Certificate verification ({host}:{port})")
            },
            2,
            false,
            true,
        );
    }
    match status {
        ConnectionStatus::Disconnected => {
            (tr(zh, "未连接", "Disconnected").to_owned(), 0, false, false)
        }
        ConnectionStatus::Connecting { host, port } => (
            if zh {
                format!("正在连接 {host}:{port}...")
            } else {
                format!("Connecting to {host}:{port}...")
            },
            2,
            false,
            true,
        ),
        ConnectionStatus::Connected { server_name, .. } => {
            let tr_str = match transport {
                TransportKind::Udp => "UDP",
                TransportKind::TcpTunnel => "TCP",
                TransportKind::None => "--",
            };
            let ping = udp_rtt_ms
                .map(|p| format!(" · {p}ms"))
                .unwrap_or_default();
            (
                if zh {
                    format!("已连接 {server_name} [{tr_str}{ping}]")
                } else {
                    format!("Connected {server_name} [{tr_str}{ping}]")
                },
                1,
                true,
                false,
            )
        }
        ConnectionStatus::Error(msg) => (
            if zh {
                format!("连接错误: {msg}")
            } else {
                format!("Error: {msg}")
            },
            3,
            false,
            false,
        ),
    }
}

pub fn format_tx_mode_badge(
    zh: bool,
    mode: ConfigTransmitMode,
    self_muted: bool,
    self_deaf: bool,
) -> &'static str {
    if self_deaf {
        tr(zh, "闭麦", "DEAF")
    } else if self_muted {
        tr(zh, "静音", "MUTE")
    } else {
        match mode {
            ConfigTransmitMode::PushToTalk => "PTT",
            ConfigTransmitMode::Vad => "VAD",
            ConfigTransmitMode::Continuous => tr(zh, "持续", "CONT"),
        }
    }
}

pub fn format_silent_mic_reason(zh: bool, silent_ms: u32) -> String {
    if zh {
        format!(
            "检测到连续 {silent_ms} ms 麦克风全零静音：请检查物理静音开关、系统音量或 Windows 麦克风隐私权限"
        )
    } else {
        format!(
            "Mic silent for {silent_ms} ms (0.0 buffer): check hardware mute switch, Windows Privacy Mic permission, or input volume"
        )
    }
}

fn format_khz(hz: u32) -> String {
    if hz == 0 {
        "--".to_owned()
    } else if hz.is_multiple_of(1000) {
        format!("{}k", hz / 1000)
    } else {
        format!("{:.1}k", hz as f32 / 1000.0)
    }
}

pub fn format_diag_line(
    zh: bool,
    active: bool,
    aec_enabled: bool,
    diag: &AudioDiagnosticsSnapshot,
    rx_tracks: usize,
) -> String {
    if !active {
        return tr(
            zh,
            "音频引擎待机 (0 MB GPU 显存 · 0 Hz 空闲界面刷新)",
            "Audio standby (0 MB GPU VRAM · 0 Hz idle UI)",
        )
        .to_owned();
    }
    let aec = if aec_enabled {
        format!("AEC:{:.0}dB", diag.aec_erle_db)
    } else {
        tr(zh, "AEC 关", "AEC Off").to_owned()
    };
    let cap = format_khz(diag.capture_sample_rate);
    let play = format_khz(diag.playback_sample_rate);
    if zh {
        format!(
            "TX {tx:.1} dBFS | {cap}→{play} | {aec} | 接收轨:{rx_tracks} | 欠载:{xr} 溢出:{or}",
            tx = diag.input_rms_db,
            xr = diag.playback_xruns,
            or = diag.capture_xruns,
        )
    } else {
        format!(
            "TX {tx:.1} dBFS | {cap}->{play} | {aec} | RX:{rx_tracks} | XR:{xr} OR:{or}",
            tx = diag.input_rms_db,
            xr = diag.playback_xruns,
            or = diag.capture_xruns,
        )
    }
}

pub fn format_ping_badge(zh: bool, ping: Option<&ServerPingView>) -> (String, bool) {
    match ping {
        Some(ServerPingView {
            rtt_ms: Some(ms),
            users: Some(u),
            max_users: Some(m),
            ..
        }) => (format!("{ms}ms · {u}/{m}"), true),
        Some(ServerPingView {
            rtt_ms: Some(ms), ..
        }) => (format!("{ms}ms"), true),
        Some(ServerPingView { error: Some(_), .. }) => {
            (tr(zh, "离线", "Offline").to_owned(), false)
        }
        _ => (tr(zh, "测速中", "...").to_owned(), false),
    }
}

pub fn format_welcome_banner(zh: bool, snap: &UiSnapshot) -> String {
    if let Some(si) = &snap.server_info {
        if let Some(ch) = snap
            .own_session
            .and_then(|sid| snap.users.get(&sid))
            .and_then(|u| snap.channels.get(&u.channel_id))
            .and_then(|c| c.description.as_deref())
        {
            let plain = mumble_core::strip_html_basic(ch);
            if !plain.is_empty() {
                return plain;
            }
        }
        let max_u = si
            .max_users
            .map_or(tr(zh, "不限", "unlimited").to_owned(), |v| v.to_string());
        if zh {
            format!("{} · 上限 {} 人", si.host, max_u)
        } else {
            format!("{} · max {} users", si.host, max_u)
        }
    } else {
        String::new()
    }
}
