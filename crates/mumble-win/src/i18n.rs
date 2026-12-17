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
    _transport: TransportKind,
    udp_rtt_ms: Option<u32>,
    pending_tofu: bool,
) -> (String, i32, bool, bool) {
    if pending_tofu && matches!(status, ConnectionStatus::Connecting { .. }) {
        return (
            tr(zh, "等待证书验证", "Verify Cert").to_owned(),
            2,
            false,
            true,
        );
    }
    match status {
        ConnectionStatus::Disconnected => {
            (tr(zh, "未连接", "Disconnected").to_owned(), 0, false, false)
        }
        ConnectionStatus::Connecting { .. } => {
            (tr(zh, "正在连接...", "Connecting...").to_owned(), 2, false, true)
        }
        ConnectionStatus::Connected { server_name, .. } => {
            let ping = udp_rtt_ms
                .map(|p| format!(" · {p}ms"))
                .unwrap_or_default();
            (format!("{server_name}{ping}"), 1, true, false)
        }
        ConnectionStatus::Error(_) => {
            (tr(zh, "连接错误", "Conn Error").to_owned(), 3, false, false)
        }
    }
}

pub fn format_connection_tooltip(zh: bool, snap: &UiSnapshot) -> String {
    if let Some(prompt) = &snap.pending_tofu {
        return if zh {
            format!("等待验证服务器证书: {}:{}（点击处理）", prompt.host, prompt.port)
        } else {
            format!("Pending TLS certificate verification for {}:{}", prompt.host, prompt.port)
        };
    }
    match &snap.status {
        ConnectionStatus::Disconnected => tr(
            zh,
            "未连接语音服务器 · 点击右上角状态胶囊可快速连接",
            "Not connected · Click status pill to connect to a server",
        )
        .to_owned(),
        ConnectionStatus::Connecting { host, port } => {
            if zh {
                format!("正在连接到 {host}:{port}...")
            } else {
                format!("Connecting to {host}:{port}...")
            }
        }
        ConnectionStatus::Connected {
            host,
            port,
            server_name,
        } => {
            let tr_str = match snap.transport {
                TransportKind::Udp => tr(zh, "UDP 低延迟", "UDP Low-Latency"),
                TransportKind::TcpTunnel => tr(zh, "TCP 隧道", "TCP Tunnel"),
                TransportKind::None => "--",
            };
            let rtt = snap
                .udp_rtt_ms
                .map_or_else(|| "--".to_owned(), |p| format!("{p} ms"));
            if zh {
                format!(
                    "{server_name} ({host}:{port}) · {tr_str} · 延迟 {rtt} · 丢包 {:.1}% · 点击查看服务器详情",
                    snap.packet_loss_pct
                )
            } else {
                format!(
                    "{server_name} ({host}:{port}) · {tr_str} · RTT {rtt} · Loss {:.1}% · Click for Server Hub",
                    snap.packet_loss_pct
                )
            }
        }
        ConnectionStatus::Error(msg) => {
            if zh {
                format!("连接失败: {msg} · 点击重新连接")
            } else {
                format!("Connection error: {msg} · Click to reconnect")
            }
        }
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
            "待机 · 0 MB 显存 · 0 Hz",
            "Standby · 0 MB VRAM · 0 Hz",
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
    let xruns = diag.playback_xruns + diag.capture_xruns;
    if zh {
        if xruns > 0 {
            format!(
                "{cap}→{play} · {aec} · 收听:{rx_tracks} · XR:{}/{}",
                diag.playback_xruns, diag.capture_xruns
            )
        } else {
            format!("{cap}→{play} · {aec} · 收听:{rx_tracks}")
        }
    } else if xruns > 0 {
        format!(
            "{cap}->{play} · {aec} · RX:{rx_tracks} · XR:{}/{}",
            diag.playback_xruns, diag.capture_xruns
        )
    } else {
        format!("{cap}->{play} · {aec} · RX:{rx_tracks}")
    }
}

pub fn format_diag_tooltip(
    zh: bool,
    active: bool,
    aec_enabled: bool,
    diag: &AudioDiagnosticsSnapshot,
    rx_tracks: usize,
) -> String {
    if !active {
        return tr(
            zh,
            "音频引擎待机：0 MB GPU 显存，0 Hz 空闲界面刷新率；连接服务器或开启试麦后自动唤醒",
            "Audio engine standby: 0 MB GPU VRAM, 0 Hz idle UI timer; wakes automatically on connect or mic preview",
        )
        .to_owned();
    }
    let cap = format_khz(diag.capture_sample_rate);
    let play = format_khz(diag.playback_sample_rate);
    let vad_pct = (diag.vad_probability.clamp(0.0, 1.0) * 100.0).round() as u32;
    let aec = if aec_enabled {
        if zh {
            format!("AEC3 开启 (回声抑制 {:.1} dB · 延迟 {} ms)", diag.aec_erle_db, diag.aec_delay_ms)
        } else {
            format!("AEC3 On (ERLE {:.1} dB · {} ms)", diag.aec_erle_db, diag.aec_delay_ms)
        }
    } else {
        tr(zh, "AEC3 关闭", "AEC3 Off").to_owned()
    };
    let ns_part = if diag.tx_ns_reduction_db >= 0.5 {
        if zh {
            format!(" · 发送降噪 -{:.1} dB", diag.tx_ns_reduction_db)
        } else {
            format!(" · TX NS -{:.1} dB", diag.tx_ns_reduction_db)
        }
    } else {
        String::new()
    };
    if zh {
        format!(
            "采集 {cap}/{}ch → 播放 {play}/{}ch · {aec}{ns_part} · VAD {vad_pct}% · 活跃收听 {rx_tracks} 路 · 欠载 {}/溢出 {}",
            diag.capture_channels,
            diag.playback_channels,
            diag.playback_xruns,
            diag.capture_xruns,
        )
    } else {
        format!(
            "Capture {cap}/{}ch -> Playback {play}/{}ch · {aec}{ns_part} · VAD {vad_pct}% · Active RX {rx_tracks} · XRuns {}/{}",
            diag.capture_channels,
            diag.playback_channels,
            diag.playback_xruns,
            diag.capture_xruns,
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
