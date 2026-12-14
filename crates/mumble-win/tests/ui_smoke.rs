use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use i_slint_backend_testing::{TestingBackend, TestingBackendOptions, mock_elapsed_time};
use mumble_core::cert::load_or_generate_identity;
use mumble_core::{
    AclGroupView, AclRuleView, AclView, AppConfig, AudioDeviceInfo, AudioDeviceList,
    AudioDiagnosticsSnapshot, AudioSettings, BanView, ChannelView, ChatEntry, ChatTargetMode,
    ConfigTransmitMode, ConnectionStatus, CoreEngine, NetworkSettings, PinnedCert, PttKeyBind,
    RegisteredUserView, RxNoiseSuppressionMode, SavedServer, ServerInfoView, ServerPingView,
    ShortcutsConfig, TofuPrompt, TofuReason, TransportKind, UiSettings, UiSnapshot, UserRxPrefs,
    UserStatsView, UserView, WhisperConfig, WhisperTargetMode,
};
use mumble_win::AppWindow;
use mumble_win::app_ui::{
    DiagBarMeta, MeterCache, UiHostHooks, bind_app_window, open_channel_modal, open_connect_modal,
    open_server_hub_modal, open_settings_modal, open_tofu_modal, open_user_modal,
    parse_connect_inputs, read_new_acl_rule_from_ui, read_settings_from_ui, sync_acl_model,
    sync_diagnostics, sync_structural,
};
use slint::platform::WindowEvent;
use slint::{ComponentHandle, Model, PhysicalSize};

const SCREENSHOT_DIR: &str = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/95fee02e-ab02-4803-9b22-e337d0fbdfed/scratch/screenshots";

fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

fn adler32(data: &[u8]) -> u32 {
    const MOD_ADLER: u32 = 65521;
    let mut s1 = 1u32;
    let mut s2 = 0u32;
    for &byte in data {
        s1 = (s1 + u32::from(byte)) % MOD_ADLER;
        s2 = (s2 + s1) % MOD_ADLER;
    }
    (s2 << 16) | s1
}

fn write_png_chunk(out: &mut Vec<u8>, tag: &[u8; 4], payload: &[u8]) {
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    out.extend_from_slice(tag);
    out.extend_from_slice(payload);
    let mut crc_buf = Vec::with_capacity(4 + payload.len());
    crc_buf.extend_from_slice(tag);
    crc_buf.extend_from_slice(payload);
    out.extend_from_slice(&crc32(&crc_buf).to_be_bytes());
}

fn encode_rgba8_png(width: u32, height: u32, rgba: &[u8]) -> Vec<u8> {
    let stride = (width as usize) * 4;
    assert_eq!(rgba.len(), stride * (height as usize));

    let mut raw = Vec::with_capacity((stride + 1) * (height as usize));
    for y in 0..(height as usize) {
        raw.push(0); // Filter type 0: None
        raw.extend_from_slice(&rgba[y * stride..(y + 1) * stride]);
    }

    let mut zlib = Vec::with_capacity(raw.len() + 64);
    zlib.push(0x78); // CMF: Deflate, 32K window
    zlib.push(0x01); // FLG: FCHECK (0x7801 % 31 == 0)

    if raw.is_empty() {
        zlib.extend_from_slice(&[0x01, 0x00, 0x00, 0xFF, 0xFF]);
    } else {
        let mut offset = 0usize;
        while offset < raw.len() {
            let chunk_len = (raw.len() - offset).min(65535);
            let is_last = offset + chunk_len == raw.len();
            zlib.push(u8::from(is_last));
            let len_u16 = chunk_len as u16;
            zlib.extend_from_slice(&len_u16.to_le_bytes());
            zlib.extend_from_slice(&(!len_u16).to_le_bytes());
            zlib.extend_from_slice(&raw[offset..offset + chunk_len]);
            offset += chunk_len;
        }
    }
    zlib.extend_from_slice(&adler32(&raw).to_be_bytes());

    let mut png = Vec::with_capacity(zlib.len() + 128);
    png.extend_from_slice(b"\x89PNG\r\n\x1a\n");

    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.push(8); // bit depth
    ihdr.push(6); // RGBA
    ihdr.push(0); // compression
    ihdr.push(0); // filter
    ihdr.push(0); // interlace
    write_png_chunk(&mut png, b"IHDR", &ihdr);
    write_png_chunk(&mut png, b"IDAT", &zlib);
    write_png_chunk(&mut png, b"IEND", &[]);
    png
}

fn capture_and_save_png(app: &AppWindow, width: u32, height: u32, filename: &str) -> PathBuf {
    app.window().set_size(PhysicalSize::new(width, height));
    mock_elapsed_time(Duration::from_millis(32));
    app.window().request_redraw();

    let shot = app
        .window()
        .take_snapshot()
        .expect("software renderer snapshot failed");
    assert_eq!(shot.width(), width);
    assert_eq!(shot.height(), height);

    let bytes = shot.as_bytes();
    let mut min_luma = u32::MAX;
    let mut max_luma = 0u32;
    for px in bytes.as_chunks::<4>().0 {
        let luma = u32::from(px[0]) + u32::from(px[1]) + u32::from(px[2]);
        min_luma = min_luma.min(luma);
        max_luma = max_luma.max(luma);
    }
    assert!(
        max_luma - min_luma > 30,
        "rendered frame for {filename} looks uniform/blank ({min_luma}..{max_luma})"
    );

    let png = encode_rgba8_png(shot.width(), shot.height(), bytes);
    let out_dir = Path::new(SCREENSHOT_DIR);
    fs::create_dir_all(out_dir).expect("create screenshots dir");
    let out_path = out_dir.join(filename);
    fs::write(&out_path, &png).expect("write PNG screenshot");
    assert!(
        fs::metadata(&out_path).expect("stat screenshot").len() > 500,
        "screenshot {filename} unexpectedly small"
    );
    out_path
}

fn build_rich_config() -> AppConfig {
    let mut known_certs = HashMap::new();
    known_certs.insert(
        AppConfig::cert_key("voice.pycnocline.example", 64738),
        PinnedCert {
            sha256_hex: "AB:CD:EF:01:23:45:67:89:AA:BB:CC:DD:EE:FF:00:11:22:33:44:55:66:77:88:99:12:34:56:78:9A:BC:DE:F0".to_owned(),
            sha1_hex: "12:34:56:78:9A:BC:DE:F0:11:22:33:44:55:66:77:88:99:00:AA:BB".to_owned(),
            issuer: Some("CN=Pycnocline Mumble Root".to_owned()),
        },
    );
    known_certs.insert(
        AppConfig::cert_key("backup.guild.example", 64739),
        PinnedCert {
            sha256_hex: "99:88:77:66:55:44:33:22:11:00:AA:BB:CC:DD:EE:FF:01:23:45:67:89:AB:CD:EF:FE:DC:BA:98:76:54:32:10".to_owned(),
            sha1_hex: "AA:BB:CC:DD:EE:FF:00:11:22:33:44:55:66:77:88:99:AA:BB:CC:DD".to_owned(),
            issuer: Some("CN=Guild Backup Murmur".to_owned()),
        },
    );

    AppConfig {
        servers: vec![
            SavedServer {
                name: "Pycnocline Main Raid".to_owned(),
                host: "voice.pycnocline.example".to_owned(),
                port: 64738,
                username: "测试玩家_Me".to_owned(),
                password: Some("guild-pass".to_owned()),
                tokens: vec!["vip-room".to_owned(), "raid-alpha".to_owned()],
                auto_connect: true,
            },
            SavedServer {
                name: "Backup Guild Hub".to_owned(),
                host: "backup.guild.example".to_owned(),
                port: 64739,
                username: "Tester_Backup".to_owned(),
                password: None,
                tokens: vec!["guest".to_owned()],
                auto_connect: false,
            },
            SavedServer {
                name: "Local Staging Murmur".to_owned(),
                host: "127.0.0.1".to_owned(),
                port: 64738,
                username: "DevTester".to_owned(),
                password: None,
                tokens: Vec::new(),
                auto_connect: false,
            },
        ],
        last_host: "voice.pycnocline.example".to_owned(),
        last_port: 64738,
        last_username: "测试玩家_Me".to_owned(),
        known_certs,
        audio: AudioSettings {
            input_device_id: Some("mic-1".to_owned()),
            output_device_id: Some("spk-1".to_owned()),
            transmit_mode: ConfigTransmitMode::Vad,
            ptt_key: PttKeyBind::RightCtrl,
            ..AudioSettings::default()
        },
        shortcuts: ShortcutsConfig {
            toggle_mute: Some(PttKeyBind::F2),
            toggle_deaf: Some(PttKeyBind::F3),
            whisper: Some(PttKeyBind::LeftAlt),
        },
        whisper: WhisperConfig {
            mode: WhisperTargetMode::ChannelTree,
            channel_id: Some(1),
            include_subchannels: true,
            include_linked: true,
            target_sessions: vec![11, 13],
        },
        network: NetworkSettings::default(),
        ui: UiSettings::default(),
        ..Default::default()
    }
}

fn build_rich_snapshot() -> UiSnapshot {
    let mut channels = BTreeMap::new();
    channels.insert(
        0,
        ChannelView {
            id: 0,
            parent: None,
            name: "Root 根频道".to_owned(),
            position: 0,
            temporary: false,
            user_count: 0,
            description: Some("Top-level Mumble root channel.".to_owned()),
            permissions: Some(0xF0F),
            ..Default::default()
        },
    );
    channels.insert(
        1,
        ChannelView {
            id: 1,
            parent: Some(0),
            name: "游戏开黑大厅 / Gaming Lobby".to_owned(),
            position: 1,
            temporary: false,
            user_count: 3,
            description: Some("Main gaming squad lobby — voice + low-latency DSP active.".to_owned()),
            is_listening: false,
            listener_volume: 1.0,
            max_users: Some(12),
            links: vec![2],
            permissions: Some(0xF0F),
        },
    );
    channels.insert(
        2,
        ChannelView {
            id: 2,
            parent: Some(1),
            name: "双语语音子频道 Sub-Channel".to_owned(),
            position: 2,
            temporary: false,
            user_count: 1,
            description: Some("Tactical sub-channel with channel listener enabled.".to_owned()),
            is_listening: true,
            listener_volume: 0.75,
            max_users: Some(6),
            links: vec![1],
            permissions: Some(0xF0F),
        },
    );
    channels.insert(
        3,
        ChannelView {
            id: 3,
            parent: Some(0),
            name: "暂离挂机 AFK".to_owned(),
            position: 3,
            temporary: false,
            user_count: 0,
            description: Some("Idle / away from keyboard".to_owned()),
            ..Default::default()
        },
    );

    let mut users = BTreeMap::new();
    users.insert(
        10,
        UserView {
            session: 10,
            name: "测试玩家_Me".to_owned(),
            channel_id: 1,
            is_self: true,
            self_mute: false,
            self_deaf: false,
            server_mute: false,
            server_deaf: false,
            suppressed: false,
            server_priority: false,
            recording: true,
            cert_hash: Some("aabbccddeeff0011223344556677889900112233".to_owned()),
            user_id: Some(1),
            comment: Some("Ready for raid".to_owned()),
            local_comment: None,
            comment_hash: None,
            is_speaking: true,
            rms_db: -18.2,
            lufs_gain_db: 0.0,
            lufs_frozen: false,
            ns_suspended: true,
            prefs: UserRxPrefs::default(),
        },
    );
    users.insert(
        11,
        UserView {
            session: 11,
            name: "Alice_优先指挥官".to_owned(),
            channel_id: 1,
            is_self: false,
            self_mute: false,
            self_deaf: false,
            server_mute: false,
            server_deaf: false,
            suppressed: false,
            server_priority: true,
            recording: false,
            cert_hash: Some("11223344556677889900aabbccddeeff00112233".to_owned()),
            user_id: Some(2),
            comment: Some("Raid leader — ping on channel 1".to_owned()),
            local_comment: Some("Boost +25%, light NS".to_owned()),
            comment_hash: None,
            is_speaking: true,
            rms_db: -19.6,
            lufs_gain_db: 3.4,
            lufs_frozen: false,
            ns_suspended: false,
            prefs: UserRxPrefs {
                volume: 1.25,
                local_mute: false,
                local_priority: true,
                ns_mode: RxNoiseSuppressionMode::LightWebRtc,
                gated_lufs_enabled: true,
            },
        },
    );
    users.insert(
        12,
        UserView {
            session: 12,
            name: "Bob_极长用户名溢出检查测试账号".to_owned(),
            channel_id: 1,
            is_self: false,
            self_mute: false,
            self_deaf: false,
            server_mute: true,
            server_deaf: false,
            suppressed: false,
            server_priority: false,
            recording: false,
            cert_hash: None,
            user_id: Some(3),
            comment: None,
            local_comment: None,
            comment_hash: None,
            is_speaking: false,
            rms_db: -58.0,
            lufs_gain_db: 1.2,
            lufs_frozen: true,
            ns_suspended: true,
            prefs: UserRxPrefs {
                volume: 1.0,
                local_mute: false,
                local_priority: false,
                ns_mode: RxNoiseSuppressionMode::HeavyDeepFilter,
                gated_lufs_enabled: true,
            },
        },
    );
    users.insert(
        13,
        UserView {
            session: 13,
            name: "Charlie".to_owned(),
            channel_id: 2,
            is_self: false,
            self_mute: true,
            self_deaf: true,
            server_mute: false,
            server_deaf: false,
            suppressed: false,
            server_priority: false,
            recording: false,
            cert_hash: None,
            user_id: Some(4),
            comment: None,
            local_comment: None,
            comment_hash: None,
            is_speaking: false,
            rms_db: -96.0,
            lufs_gain_db: 0.0,
            lufs_frozen: true,
            ns_suspended: true,
            prefs: UserRxPrefs::default(),
        },
    );

    let chat_log = vec![
        ChatEntry {
            timestamp: "09:30:12".to_owned(),
            sender: "System".to_owned(),
            text: "Connected via UDP low-latency path (TOFU pinned fingerprint verified)."
                .to_owned(),
            is_system: true,
            target_mode: ChatTargetMode::System,
            target_label: "System".to_owned(),
        },
        ChatEntry {
            timestamp: "09:31:04".to_owned(),
            sender: "Alice_优先指挥官".to_owned(),
            text: "欢迎来到测试频道！这是一条故意写得很长的中英文混排消息，用来验证 Slint Chat ScrollView 在窄窗口和正常窗口下都能自动换行，并检查链接 https://github.com/Pycnocline/mumble-lite 显示清晰不重叠。".to_owned(),
            is_system: false,
            target_mode: ChatTargetMode::Channel,
            target_label: "#游戏开黑大厅 / Gaming Lobby".to_owned(),
        },
        ChatEntry {
            timestamp: "09:31:28".to_owned(),
            sender: "Bob_极长用户名".to_owned(),
            text: "第二条Tree广播消息：全子频道广播测试，确认行距、滚动条留白 (14px) 以及字体渲染都清晰无重叠。"
                .to_owned(),
            is_system: false,
            target_mode: ChatTargetMode::Tree,
            target_label: "Tree #游戏开黑大厅".to_owned(),
        },
        ChatEntry {
            timestamp: "09:31:45".to_owned(),
            sender: "Alice_优先指挥官".to_owned(),
            text: "Direct DM ping: Whisper target Sub-Channel + Linked channels enabled."
                .to_owned(),
            is_system: false,
            target_mode: ChatTargetMode::DirectUser,
            target_label: "@测试玩家_Me".to_owned(),
        },
        ChatEntry {
            timestamp: "09:32:05".to_owned(),
            sender: "System".to_owned(),
            text: "Smart Ducking engaged (-7 dB) while Priority Speaker Alice is talking."
                .to_owned(),
            is_system: true,
            target_mode: ChatTargetMode::System,
            target_label: "System".to_owned(),
        },
    ];

    let mut server_pings = BTreeMap::new();
    server_pings.insert(
        AppConfig::cert_key("voice.pycnocline.example", 64738),
        ServerPingView {
            key: AppConfig::cert_key("voice.pycnocline.example", 64738),
            online: true,
            rtt_ms: Some(18),
            users: Some(14),
            max_users: Some(64),
            version: Some("1.5.634".to_owned()),
            error: None,
        },
    );
    server_pings.insert(
        AppConfig::cert_key("backup.guild.example", 64739),
        ServerPingView {
            key: AppConfig::cert_key("backup.guild.example", 64739),
            online: true,
            rtt_ms: Some(46),
            users: Some(3),
            max_users: Some(32),
            version: Some("1.4.287".to_owned()),
            error: None,
        },
    );
    server_pings.insert(
        AppConfig::cert_key("127.0.0.1", 64738),
        ServerPingView {
            key: AppConfig::cert_key("127.0.0.1", 64738),
            online: false,
            rtt_ms: None,
            users: None,
            max_users: None,
            version: None,
            error: Some("Connection refused".to_owned()),
        },
    );

    UiSnapshot {
        status: ConnectionStatus::Connected {
            host: "voice.pycnocline.example".to_owned(),
            port: 64738,
            server_name: "Mumble 测试主服".to_owned(),
        },
        own_session: Some(10),
        own_channel_id: Some(1),
        root_permissions: Some(0xF0F),
        self_mute: false,
        self_deaf: false,
        transport: TransportKind::Udp,
        udp_rtt_ms: Some(24),
        packet_loss_pct: 0.2,
        channels,
        users,
        chat_log,
        diagnostics: AudioDiagnosticsSnapshot {
            input_rms_db: -18.5,
            input_peak_db: -6.2,
            output_peak_db: -9.0,
            vad_probability: 0.92,
            vad_active: true,
            ptt_active: false,
            tx_active: true,
            capture_sample_rate: 48_000,
            capture_channels: 1,
            render_sample_rate: 48_000,
            render_channels: 2,
            playback_sample_rate: 48_000,
            playback_channels: 2,
            capture_silent_alert: true,
            capture_silent_ms: 1750,
            capture_xruns: 0,
            playback_xruns: 0,
            aec_erle_db: 14.3,
            aec_delay_ms: 40,
        },
        pending_tofu: None,
        audio_settings: AudioSettings {
            input_device_id: Some("mic-1".to_owned()),
            output_device_id: Some("spk-1".to_owned()),
            transmit_mode: ConfigTransmitMode::Vad,
            ptt_key: PttKeyBind::RightCtrl,
            ..AudioSettings::default()
        },
        devices: AudioDeviceList {
            inputs: vec![AudioDeviceInfo {
                id: "mic-1".to_owned(),
                name: "USB Studio Condenser Mic (48kHz)".to_owned(),
                is_default: true,
            }],
            outputs: vec![AudioDeviceInfo {
                id: "spk-1".to_owned(),
                name: "Gaming Headset DAC Output".to_owned(),
                is_default: true,
            }],
        },
        server_info: Some(ServerInfoView {
            version: Some("1.5.634".to_owned()),
            release: Some("Murmur 1.5.634".to_owned()),
            os: Some("Linux x86_64".to_owned()),
            host: "voice.pycnocline.example".to_owned(),
            port: 64738,
            max_bandwidth_bps: Some(128_000),
            max_users: Some(64),
            allow_html: true,
            max_message_length: Some(5000),
            recording_allowed: true,
            welcome_text: Some(
                "<p>Welcome to <b>Pycnocline Mumble</b>! Low-latency Opus 40kbps active.</p>"
                    .to_owned(),
            ),
            cert_sha256: Some(
                "AB:CD:EF:01:23:45:67:89:AA:BB:CC:DD:EE:FF:00:11:22:33:44:55:66:77:88:99:12:34:56:78:9A:BC:DE:F0".to_owned(),
            ),
            cert_sha1: Some(
                "12:34:56:78:9A:BC:DE:F0:11:22:33:44:55:66:77:88:99:00:AA:BB".to_owned(),
            ),
            cert_issuer: Some("CN=Pycnocline Mumble Root".to_owned()),
        }),
        user_stats: Some(UserStatsView {
            session: 11,
            name: "Alice_优先指挥官".to_owned(),
            version: Some("1.5.634".to_owned()),
            os: Some("Windows 11".to_owned()),
            address: Some("198.51.100.42:64738".to_owned()),
            opus: true,
            strong_certificate: true,
            online_secs: 4230,
            idle_secs: 12,
            bandwidth_bps: Some(52_400),
            udp_packets: 12_480,
            tcp_packets: 64,
            udp_ping_ms: Some(18.4),
            tcp_ping_ms: Some(21.0),
            from_client_good: 12_410,
            from_client_late: 12,
            from_client_lost: 4,
            from_client_resync: 0,
            from_server_good: 18_900,
            from_server_late: 8,
            from_server_lost: 2,
            from_server_resync: 0,
            cert_sha1_hex: vec!["11223344556677889900aabbccddeeff00112233".to_owned()],
        }),
        active_acl: Some(AclView {
            channel_id: 1,
            channel_name: "游戏开黑大厅 / Gaming Lobby".to_owned(),
            inherit_acls: true,
            groups: vec![AclGroupView {
                name: "admin".to_owned(),
                inherited: false,
                inherit: true,
                inheritable: true,
                add: vec![2],
                remove: Vec::new(),
                inherited_members: vec![1],
            }],
            acls: vec![
                AclRuleView {
                    apply_here: true,
                    apply_subs: true,
                    inherited: true,
                    user_id: None,
                    group: Some("@all".to_owned()),
                    grant: 0x4 | 0x8 | 0x200,
                    deny: 0,
                },
                AclRuleView {
                    apply_here: true,
                    apply_subs: true,
                    inherited: false,
                    user_id: None,
                    group: Some("@admin".to_owned()),
                    grant: 0x1,
                    deny: 0,
                },
                AclRuleView {
                    apply_here: true,
                    apply_subs: false,
                    inherited: false,
                    user_id: Some(2),
                    group: None,
                    grant: 0x10 | 0x20 | 0x40,
                    deny: 0,
                },
            ],
        }),
        ban_list: vec![
            BanView {
                address: "203.0.113.77".to_owned(),
                mask: 32,
                name: "SpamBot_01".to_owned(),
                hash: "deadbeef01020304".to_owned(),
                reason: "Automated mic flood".to_owned(),
                start: "2026-12-01T10:15:00Z".to_owned(),
                duration: 0,
            },
            BanView {
                address: "198.51.100.19".to_owned(),
                mask: 24,
                name: "TempBanUser".to_owned(),
                hash: "cafebabe55667788".to_owned(),
                reason: "1h cooldown".to_owned(),
                start: "2026-12-14T11:00:00Z".to_owned(),
                duration: 3600,
            },
        ],
        registered_users: vec![
            RegisteredUserView {
                user_id: 1,
                name: "测试玩家_Me".to_owned(),
                last_seen: "2026-12-14T13:30:00Z".to_owned(),
                last_channel: Some(1),
            },
            RegisteredUserView {
                user_id: 2,
                name: "Alice_优先指挥官".to_owned(),
                last_seen: "2026-12-14T13:35:00Z".to_owned(),
                last_channel: Some(1),
            },
            RegisteredUserView {
                user_id: 3,
                name: "Bob_极长用户名溢出检查测试账号".to_owned(),
                last_seen: "2026-12-13T20:10:00Z".to_owned(),
                last_channel: Some(1),
            },
        ],
        server_pings,
        recording_active: true,
        recording_path: Some("/tmp/mumble_rec_demo.wav".to_owned()),
        loopback_test_active: false,
        whisper_active: true,
        access_tokens: vec!["vip-room".to_owned(), "raid-alpha".to_owned()],
    }
}

#[test]
fn slint_ui_interactive_and_visual_screenshots() {
    slint::platform::set_platform(Box::new(TestingBackend::new(TestingBackendOptions {
        mock_time: true,
        threading: false,
        renderer_name: Some("software".into()),
    })))
    .expect("set Slint TestingBackend");

    // 1. Verify CoreEngine + UiRuntime idle window schedules ZERO Slint timers (0 Hz wakeups)
    let tmp_dir = std::env::temp_dir().join(format!("mumble-lite-ui-test-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp_dir);
    {
        let core = Rc::new(RefCell::new(CoreEngine::start(
            tmp_dir.clone(),
            Arc::new(|| {}),
        )));
        let idle_app = AppWindow::new().expect("create idle AppWindow");
        let rt = bind_app_window(
            &idle_app,
            Rc::clone(&core),
            UiHostHooks {
                tray_available: true,
                on_hide_to_tray: Rc::new(|| {}),
                on_quit: Rc::new(|| {}),
                on_hotkeys_changed: Rc::new(|_, _, _| {}),
            },
        );
        rt.refresh_from_core(&idle_app);
        // Drain Slint's one-shot 0ms window-property update scheduled on creation.
        mock_elapsed_time(Duration::from_millis(50));
        assert!(
            slint::platform::duration_until_next_timer_update().is_none(),
            "idle AppWindow must not keep a periodic timer running, got {:?}",
            slint::platform::duration_until_next_timer_update()
        );
        assert_eq!(
            idle_app.get_diag_line().as_str(),
            "Idle | Standby (0% Audio CPU)"
        );

        drop(rt);
        drop(idle_app);
        if let Ok(mut c) = core.try_borrow_mut() {
            c.shutdown();
        }
    }
    let _ = fs::remove_dir_all(&tmp_dir);

    // Clear stale PNGs in SCREENSHOT_DIR so only current run's 10 PNGs remain
    if let Ok(entries) = fs::read_dir(SCREENSHOT_DIR) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) == Some("png") {
                let _ = fs::remove_file(path);
            }
        }
    }

    // Create temp cert dir with real generated self-signed client identity
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock")
        .as_nanos();
    let cert_tmp_dir = std::env::temp_dir().join(format!("mumble-lite-cert-ui-{nonce}"));
    let _ = load_or_generate_identity(&cert_tmp_dir).expect("generate test client identity");

    // 2. Main visual & interactive regression suite
    let app = AppWindow::new().expect("create main AppWindow");
    app.show().expect("show AppWindow");

    let cfg = build_rich_config();
    let snap = build_rich_snapshot();
    let collapsed = HashSet::new();
    let mut meter_cache = MeterCache::default();
    let meta = DiagBarMeta::from_snapshot(&snap, true);

    sync_structural(&app, &snap, &collapsed, Some((false, 11)), true, "", true);
    sync_diagnostics(&app, &snap.diagnostics, &meta, &mut meter_cache);
    app.set_chat_target_kind(0);
    app.set_chat_target_label("#游戏开黑大厅 / Gaming Lobby".into());

    type CapturedConnect = Rc<RefCell<Option<(String, u16, String, Option<String>)>>>;
    type CapturedSettings = Rc<
        RefCell<
            Option<(
                AudioSettings,
                ShortcutsConfig,
                WhisperConfig,
                NetworkSettings,
                UiSettings,
            )>,
        >,
    >;
    let captured_connect: CapturedConnect = Rc::new(RefCell::new(None));
    let captured_settings: CapturedSettings = Rc::new(RefCell::new(None));
    let captured_tofu: Rc<RefCell<Option<i32>>> = Rc::new(RefCell::new(None));

    {
        let app_w = app.as_weak();
        let cap = Rc::clone(&captured_connect);
        app.on_submit_connect(move |h, p, u, pw| {
            let Some(app) = app_w.upgrade() else { return };
            match parse_connect_inputs(&h, &p, &u, &pw) {
                Ok(parsed) => {
                    *cap.borrow_mut() = Some(parsed);
                    app.set_conn_error("".into());
                    app.set_active_modal("".into());
                }
                Err(err) => {
                    app.set_conn_error(err.into());
                }
            }
        });
    }
    {
        let app_w = app.as_weak();
        let cap = Rc::clone(&captured_settings);
        let cfg_clone = cfg.clone();
        let snap_clone = snap.clone();
        app.on_submit_settings(move || {
            let Some(app) = app_w.upgrade() else { return };
            let parsed = read_settings_from_ui(&app, &cfg_clone, &snap_clone);
            *cap.borrow_mut() = Some(parsed);
            app.set_active_modal("".into());
        });
    }
    {
        let app_w = app.as_weak();
        let cap = Rc::clone(&captured_tofu);
        app.on_respond_tofu(move |choice| {
            *cap.borrow_mut() = Some(choice);
            if let Some(app) = app_w.upgrade() {
                app.set_active_modal("".into());
            }
        });
    }
    {
        let app_w = app.as_weak();
        app.on_close_modal(move || {
            if let Some(app) = app_w.upgrade() {
                app.set_active_modal("".into());
            }
        });
    }

    // Screenshots 1 & 2: Main desktop (920x600) and narrow (580x440)
    capture_and_save_png(&app, 920, 600, "01_main_desktop.png");
    capture_and_save_png(&app, 580, 440, "02_main_narrow.png");

    // Verify channel tree filter narrows down to Alice + ancestor channels, then restore
    let unfiltered_count = app.get_tree_rows().row_count();
    sync_structural(
        &app,
        &snap,
        &collapsed,
        Some((false, 11)),
        true,
        "Alice",
        true,
    );
    let filtered_rows = app.get_tree_rows();
    assert_eq!(
        filtered_rows.row_count(),
        3,
        "tree filter 'Alice' should keep Root, Gaming Lobby, and Alice"
    );
    assert!(
        filtered_rows
            .row_data(2)
            .expect("filtered Alice row")
            .label
            .contains("Alice")
    );
    sync_structural(&app, &snap, &collapsed, Some((false, 11)), true, "", true);
    assert_eq!(app.get_tree_rows().row_count(), unfiltered_count);

    // 3. Connect & Bookmarks modal: screenshot, invalid port, valid submit, Escape close
    open_connect_modal(&app, &cfg, &snap, Some(0));
    app.set_conn_password("secret123".into());
    assert_eq!(app.get_active_modal().as_str(), "connect");
    assert_eq!(app.get_bookmarks().row_count(), 3);
    capture_and_save_png(&app, 920, 600, "03_connect_bookmarks_modal.png");

    app.set_conn_port("99999".into());
    app.invoke_submit_connect_now();
    assert_eq!(app.get_active_modal().as_str(), "connect");
    assert!(!app.get_conn_error().is_empty());

    app.set_conn_port("64738".into());
    app.invoke_submit_connect_now();
    assert_eq!(app.get_active_modal().as_str(), "");
    assert_eq!(
        *captured_connect.borrow(),
        Some((
            "voice.pycnocline.example".to_owned(),
            64738,
            "测试玩家_Me".to_owned(),
            Some("secret123".to_owned())
        ))
    );

    open_connect_modal(&app, &cfg, &snap, Some(1));
    assert_eq!(app.get_active_modal().as_str(), "connect");
    mock_elapsed_time(Duration::from_millis(16));
    app.window().dispatch_event(WindowEvent::KeyPressed {
        text: slint::platform::Key::Escape.into(),
    });
    assert_eq!(
        app.get_active_modal().as_str(),
        "",
        "Escape key must close open modal immediately"
    );

    // 4. Settings modal: all tabs, screenshots 4/5/6/13, close & save roundtrip
    open_settings_modal(&app, &cfg, &snap, &cert_tmp_dir, false);
    assert_eq!(app.get_active_modal().as_str(), "settings");
    assert_eq!(app.get_set_tab(), 0);
    capture_and_save_png(&app, 920, 600, "04_settings_audio_modal.png");

    app.set_set_tab(1);
    assert_eq!(app.get_set_tab(), 1);
    capture_and_save_png(&app, 920, 600, "13_settings_dsp_cues_modal.png");

    app.set_set_tab(2);
    assert_eq!(app.get_set_tab(), 2);
    capture_and_save_png(&app, 920, 600, "05_settings_hotkeys_modal.png");

    app.set_set_tab(3);
    assert_eq!(app.get_set_tab(), 3);
    assert!(!app.get_cert_sha256().is_empty());
    assert_eq!(app.get_known_certs().row_count(), 2);
    capture_and_save_png(&app, 920, 600, "06_settings_network_certs_modal.png");

    app.invoke_close_modal();
    assert_eq!(app.get_active_modal().as_str(), "");

    open_settings_modal(&app, &cfg, &snap, &cert_tmp_dir, false);
    app.set_set_tx_mode_idx(1); // PushToTalk
    app.set_set_lufs_idx(2); // -18 LUFS
    app.set_set_force_tcp(true);
    app.set_set_minimize_tray(false);
    app.set_set_hk_mute_idx(1); // PttKeyBind::PRESETS[0] == RightCtrl
    app.invoke_submit_settings();
    assert_eq!(app.get_active_modal().as_str(), "");

    let saved = captured_settings
        .borrow()
        .clone()
        .expect("settings submit recorded");
    assert_eq!(saved.0.transmit_mode, ConfigTransmitMode::PushToTalk);
    assert!((saved.0.target_lufs - (-18.0)).abs() < 0.01);
    assert_eq!(saved.1.toggle_mute, Some(PttKeyBind::RightCtrl));
    assert_eq!(saved.2.mode, WhisperTargetMode::ChannelTree);
    assert_eq!(saved.2.channel_id, Some(1));
    assert!(saved.3.force_tcp);
    assert!(!saved.4.minimize_to_tray);

    // 5. User modal: verify stats summary, screenshot 7, close
    let alice = snap.users.get(&11).expect("Alice in mock snapshot");
    open_user_modal(&app, &snap, alice);
    assert_eq!(app.get_active_modal().as_str(), "user-menu");
    assert!(app.get_um_stats_summary().contains("UDP"));
    app.set_um_tab(0);
    capture_and_save_png(&app, 920, 600, "07_user_modal.png");

    app.invoke_close_modal();
    assert_eq!(app.get_active_modal().as_str(), "");

    // 6. Channel & ACL modal: verify ACL rules + builder helper, screenshots 8 & 12, close
    let ch1 = snap.channels.get(&1).expect("Channel 1 in mock snapshot");
    let other_ids = open_channel_modal(&app, &snap, ch1);
    assert!(!other_ids.is_empty());
    sync_acl_model(&app, snap.active_acl.as_ref());
    assert_eq!(app.get_active_modal().as_str(), "channel-menu");
    assert_eq!(app.get_acl_rules().row_count(), 3);
    assert!(read_new_acl_rule_from_ui(&app, true).is_some());
    app.set_cm_tab(2); // ACL Editor
    capture_and_save_png(&app, 920, 600, "08_channel_acl_modal.png");

    app.set_cm_tab(1); // Edit / Create in narrow viewport
    capture_and_save_png(&app, 580, 440, "12_narrow_channel_edit_modal.png");

    app.invoke_close_modal();
    assert_eq!(app.get_active_modal().as_str(), "");

    // Narrow Connect & Bookmarks modal screenshot
    open_connect_modal(&app, &cfg, &snap, Some(0));
    capture_and_save_png(&app, 580, 440, "11_narrow_connect_modal.png");
    app.invoke_close_modal();
    assert_eq!(app.get_active_modal().as_str(), "");

    // 7. Server Hub modal: verify tokens/bans/registered models, screenshot 9, close
    open_server_hub_modal(&app, &snap);
    assert_eq!(app.get_active_modal().as_str(), "server-hub");
    let srv_info = app.get_server_info_text();
    assert!(srv_info.contains("Welcome to Pycnocline Mumble"));
    assert!(!srv_info.contains("<p>") && !srv_info.contains("<b>"));
    assert_eq!(app.get_access_tokens().row_count(), 2);
    assert_eq!(app.get_ban_entries().row_count(), 2);
    assert_eq!(app.get_registered_users().row_count(), 3);
    app.set_sh_tab(0);
    capture_and_save_png(&app, 920, 600, "09_server_hub_modal.png");

    app.invoke_close_modal();
    assert_eq!(app.get_active_modal().as_str(), "");

    // 8. TOFU fingerprint mismatch modal: screenshot 10 & respond
    let tofu_prompt = TofuPrompt {
        id: 7,
        host: "voice.pycnocline.example".to_owned(),
        port: 64738,
        sha256_hex: "AB:CD:EF:01:23:45:67:89:AA:BB:CC:DD:EE:FF:00:11:22:33:44:55:66:77:88:99:12:34:56:78:9A:BC:DE:F0".to_owned(),
        sha1_hex: "12:34:56:78:9A:BC:DE:F0:11:22:33:44:55:66:77:88:99:00:AA:BB".to_owned(),
        issuer: "CN=Murmur Self-Signed Cert".to_owned(),
        valid_from: "2026-01-01".to_owned(),
        valid_until: "2036-01-01".to_owned(),
        reason: TofuReason::FingerprintMismatch {
            expected_sha256: "00:11:22:33:44:55:66:77:88:99:AA:BB:CC:DD:EE:FF:00:11:22:33:44:55:66:77:88:99:AA:BB:CC:DD:EE:FF".to_owned(),
            expected_sha1: "FF:EE:DD:CC:BB:AA:99:88:77:66:55:44:33:22:11:00:AA:BB:CC:DD".to_owned(),
        },
    };
    open_tofu_modal(&app, &tofu_prompt);
    assert_eq!(app.get_active_modal().as_str(), "tofu");
    capture_and_save_png(&app, 920, 600, "10_tofu_modal.png");

    app.invoke_respond_tofu(0);
    assert_eq!(app.get_active_modal().as_str(), "");
    assert_eq!(*captured_tofu.borrow(), Some(0));

    let _ = fs::remove_dir_all(&cert_tmp_dir);
    drop(app);

    // 9. Real CoreEngine + bind_app_window end-to-end flow (persistence, certs, bookmarks, mute/deaf, loopback, whisper)
    let e2e_dir = std::env::temp_dir().join(format!("mumble-lite-e2e-{nonce}"));
    let _ = fs::remove_dir_all(&e2e_dir);
    {
        let core = Rc::new(RefCell::new(CoreEngine::start(
            e2e_dir.clone(),
            Arc::new(|| {}),
        )));
        let live_app = AppWindow::new().expect("create live E2E AppWindow");
        let rt = bind_app_window(
            &live_app,
            Rc::clone(&core),
            UiHostHooks {
                tray_available: true,
                on_hide_to_tray: Rc::new(|| {}),
                on_quit: Rc::new(|| {}),
                on_hotkeys_changed: Rc::new(|_, _, _| {}),
            },
        );
        rt.refresh_from_core(&live_app);

        // 9a. Settings save persists to config.toml across Audio/DSP/Network/UI/Shortcuts
        live_app.invoke_toolbar_settings_clicked();
        assert_eq!(live_app.get_active_modal().as_str(), "settings");
        live_app.set_set_tx_mode_idx(1); // PushToTalk
        live_app.set_set_lufs_idx(2); // -18 LUFS
        live_app.set_set_force_tcp(true);
        live_app.set_set_show_user_count(false);
        let f2_shortcut_idx = PttKeyBind::PRESETS
            .iter()
            .position(|k| *k == PttKeyBind::F2)
            .expect("F2 preset exists")
            + 1;
        live_app.set_set_hk_mute_idx(f2_shortcut_idx as i32);
        live_app.invoke_submit_settings();
        assert_eq!(live_app.get_active_modal().as_str(), "");

        std::thread::sleep(Duration::from_millis(80));
        let persisted = AppConfig::load_from_dir(&e2e_dir);
        assert_eq!(persisted.audio.transmit_mode, ConfigTransmitMode::PushToTalk);
        assert!((persisted.audio.target_lufs - (-18.0)).abs() < 0.01);
        assert!(persisted.network.force_tcp);
        assert!(!persisted.ui.show_user_count);
        assert_eq!(persisted.shortcuts.toggle_mute, Some(PttKeyBind::F2));

        // 9b. Regenerate client cert updates both disk identity and modal fingerprint
        live_app.invoke_toolbar_settings_clicked();
        let before_sha = live_app.get_cert_sha256().to_string();
        assert!(!before_sha.is_empty());
        live_app.invoke_regenerate_client_cert();
        let after_sha = live_app.get_cert_sha256().to_string();
        assert_ne!(before_sha, after_sha);
        let disk_summary =
            mumble_core::inspect_client_identity(&e2e_dir).expect("regenerated identity on disk");
        assert_eq!(disk_summary.sha256_hex, after_sha);
        live_app.invoke_close_modal();
        assert_eq!(live_app.get_active_modal().as_str(), "");

        // 9c. Bookmark save & delete
        live_app.invoke_toolbar_connect_clicked();
        assert_eq!(live_app.get_active_modal().as_str(), "connect");
        live_app.set_conn_name("E2E Server".into());
        live_app.set_conn_host("127.0.0.1".into());
        live_app.set_conn_port("64738".into());
        live_app.set_conn_username("E2EUser".into());
        live_app.invoke_save_bookmark();
        assert_eq!(core.borrow().config_copy().servers.len(), 1);
        live_app.invoke_delete_bookmark(0);
        assert!(core.borrow().config_copy().servers.is_empty());
        live_app.invoke_close_modal();
        assert_eq!(live_app.get_active_modal().as_str(), "");

        // 9d. Mute & Deafen toolbar toggles propagate via CoreEngine snapshot
        live_app.invoke_toolbar_mute_clicked();
        live_app.invoke_toolbar_deaf_clicked();
        std::thread::sleep(Duration::from_millis(60));
        rt.refresh_from_core(&live_app);
        assert!(live_app.get_self_mute());
        assert!(live_app.get_self_deaf());

        // 9e. Loopback test activates audio streams and closes cleanly back to 0 Hz timer
        live_app.invoke_toolbar_settings_clicked();
        live_app.invoke_toggle_loopback_test(true);
        std::thread::sleep(Duration::from_millis(60));
        assert!(core.borrow().is_audio_active());
        live_app.invoke_close_modal();
        std::thread::sleep(Duration::from_millis(80));
        rt.refresh_from_core(&live_app);
        mock_elapsed_time(Duration::from_millis(50));
        assert!(!core.borrow().is_audio_active());
        assert!(
            slint::platform::duration_until_next_timer_update().is_none(),
            "closing Settings with active loopback must restore 0 Hz idle timer"
        );

        // 9f. Instant whisper indicator propagation
        core.borrow()
            .whisper_flag()
            .store(true, std::sync::atomic::Ordering::Relaxed);
        core.borrow().notify_whisper_changed();
        rt.refresh_from_core(&live_app);
        assert!(live_app.get_whisper_active());
        core.borrow()
            .whisper_flag()
            .store(false, std::sync::atomic::Ordering::Relaxed);
        core.borrow().notify_whisper_changed();
        rt.refresh_from_core(&live_app);
        assert!(!live_app.get_whisper_active());

        mock_elapsed_time(Duration::from_millis(50));
        assert!(slint::platform::duration_until_next_timer_update().is_none());

        drop(rt);
        drop(live_app);
        if let Ok(mut c) = core.try_borrow_mut() {
            c.shutdown();
        }
    }
    let _ = fs::remove_dir_all(&e2e_dir);

    // Confirm zero background timers leaked across all UI flows
    assert!(slint::platform::duration_until_next_timer_update().is_none());
}
