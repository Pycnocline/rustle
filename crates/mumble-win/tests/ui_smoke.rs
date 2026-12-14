use std::cell::RefCell;
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;
use std::time::Duration;

use i_slint_backend_testing::{TestingBackend, TestingBackendOptions, mock_elapsed_time};
use mumble_core::{
    AudioDeviceInfo, AudioDeviceList, AudioDiagnosticsSnapshot, AudioSettings, ChannelView,
    ChatEntry, ConfigTransmitMode, ConnectionStatus, CoreEngine, PttKeyBind,
    RxNoiseSuppressionMode, TofuPrompt, TofuReason, TransportKind, UiSnapshot, UserRxPrefs,
    UserView,
};
use mumble_win::AppWindow;
use mumble_win::app_ui::{
    DiagBarMeta, MeterCache, UiHostHooks, bind_app_window, open_connect_modal,
    open_settings_modal, open_tofu_modal, open_user_modal, parse_connect_inputs,
    read_settings_from_ui, sync_diagnostics, sync_structural,
};
use slint::platform::WindowEvent;
use slint::{ComponentHandle, PhysicalSize};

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
            recording: false,
            cert_hash: None,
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
            server_priority: false,
            recording: false,
            cert_hash: None,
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
            server_mute: false,
            server_deaf: false,
            suppressed: false,
            server_priority: false,
            recording: false,
            cert_hash: None,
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
        },
        ChatEntry {
            timestamp: "09:31:04".to_owned(),
            sender: "Alice_优先指挥官".to_owned(),
            text: "欢迎来到测试频道！这是一条故意写得很长的中英文混排消息，用来验证 Slint Chat ScrollView 在窄窗口和正常窗口下都能自动换行，并且绝对不会与下一条消息重叠或被右边界截断。Let's verify multi-line text wrapping cleanly!".to_owned(),
            is_system: false,
        },
        ChatEntry {
            timestamp: "09:31:28".to_owned(),
            sender: "Bob_极长用户名".to_owned(),
            text: "第二条紧跟其后的消息：确认行距、滚动条留白 (14px) 以及字体渲染都清晰无重叠。"
                .to_owned(),
            is_system: false,
        },
        ChatEntry {
            timestamp: "09:32:05".to_owned(),
            sender: "System".to_owned(),
            text: "Smart Ducking engaged (-7 dB) while Priority Speaker Alice is talking."
                .to_owned(),
            is_system: true,
        },
    ];

    UiSnapshot {
        status: ConnectionStatus::Connected {
            host: "voice.pycnocline.example".to_owned(),
            port: 64738,
            server_name: "Mumble 测试主服".to_owned(),
        },
        own_session: Some(10),
        own_channel_id: Some(1),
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
                on_ptt_changed: Rc::new(|_, _| {}),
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

    // 2. Main visual & interactive regression suite
    let app = AppWindow::new().expect("create main AppWindow");
    app.show().expect("show AppWindow");

    let snap = build_rich_snapshot();
    let collapsed = HashSet::new();
    let mut meter_cache = MeterCache::default();
    let meta = DiagBarMeta::from_snapshot(&snap, true);

    sync_structural(&app, &snap, &collapsed, Some((false, 11)), true);
    sync_diagnostics(&app, &snap.diagnostics, &meta, &mut meter_cache);

    type CapturedConnect = Rc<RefCell<Option<(String, u16, String, Option<String>)>>>;
    let captured_connect: CapturedConnect = Rc::new(RefCell::new(None));
    let captured_settings: Rc<RefCell<Option<(AudioSettings, bool)>>> = Rc::new(RefCell::new(None));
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
        let base_audio = snap.audio_settings.clone();
        let devices = snap.devices.clone();
        app.on_submit_settings(move || {
            let Some(app) = app_w.upgrade() else { return };
            let parsed = read_settings_from_ui(&app, &base_audio, &devices);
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

    // Screenshot 1 & 2: Main view at 820x540 and narrow 560x380
    capture_and_save_png(&app, 820, 540, "01_main_820x540.png");
    capture_and_save_png(&app, 560, 380, "02_main_narrow_560x380.png");

    // 3. Connect modal: capture screenshot, test invalid port error, valid submit, and Escape close
    open_connect_modal(&app, "voice.example.org", 64738, "Tester");
    app.set_conn_password("secret123".into());
    assert_eq!(app.get_active_modal().as_str(), "connect");
    capture_and_save_png(&app, 820, 540, "03_connect_modal.png");

    // Invalid port keeps modal open and surfaces inline error instead of crashing
    app.set_conn_port("99999".into());
    app.invoke_submit_connect_now();
    assert_eq!(app.get_active_modal().as_str(), "connect");
    assert!(!app.get_conn_error().is_empty());

    // Valid submit closes modal and passes exact values
    app.set_conn_port("64738".into());
    app.invoke_submit_connect_now();
    assert_eq!(app.get_active_modal().as_str(), "");
    assert_eq!(
        *captured_connect.borrow(),
        Some((
            "voice.example.org".to_owned(),
            64738,
            "Tester".to_owned(),
            Some("secret123".to_owned())
        ))
    );

    // Reopen and verify Escape key closes modal immediately
    open_connect_modal(&app, "127.0.0.1", 64738, "Tester");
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

    // 4. Settings modal: capture 820x540 & 560x380, test close & submit
    open_settings_modal(&app, &snap, true, true);
    assert_eq!(app.get_active_modal().as_str(), "settings");
    capture_and_save_png(&app, 820, 540, "04_settings_modal.png");
    capture_and_save_png(&app, 560, 380, "05_settings_narrow.png");

    app.invoke_close_modal();
    assert_eq!(app.get_active_modal().as_str(), "");

    open_settings_modal(&app, &snap, false, false);
    app.set_set_tx_mode_idx(1); // PushToTalk
    app.set_set_lufs_idx(2); // -18 LUFS
    app.invoke_submit_settings();
    assert_eq!(app.get_active_modal().as_str(), "");
    let saved = captured_settings
        .borrow()
        .clone()
        .expect("settings submit recorded");
    assert_eq!(saved.0.transmit_mode, ConfigTransmitMode::PushToTalk);
    assert!((saved.0.target_lufs - (-18.0)).abs() < 0.01);
    assert!(!saved.1);

    // 5. TOFU modal: capture fingerprint mismatch warning & test Reject
    let tofu_prompt = TofuPrompt {
        id: 7,
        host: "voice.example.org".to_owned(),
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
    capture_and_save_png(&app, 820, 540, "06_tofu_modal.png");

    app.invoke_respond_tofu(0);
    assert_eq!(app.get_active_modal().as_str(), "");
    assert_eq!(*captured_tofu.borrow(), Some(0));

    // 6. Per-User RX Audio modal: capture screenshot & verify close
    let alice = snap.users.get(&11).expect("Alice in mock snapshot");
    open_user_modal(&app, alice);
    assert_eq!(app.get_active_modal().as_str(), "user-menu");
    capture_and_save_png(&app, 820, 540, "07_user_modal.png");

    app.invoke_close_modal();
    assert_eq!(app.get_active_modal().as_str(), "");

    // Confirm zero background timers leaked across all UI flows
    assert!(slint::platform::duration_until_next_timer_update().is_none());
}
