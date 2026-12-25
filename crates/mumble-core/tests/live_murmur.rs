use std::fs;
use std::io::Cursor;
use std::net::TcpListener;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use image::{ImageFormat, Rgba, RgbaImage};
use mumble_core::{
    AclRuleView, BanView, ChatMessageTarget, ChatTargetMode, ConfigTransmitMode, ConnectionStatus,
    CoreCommand, CoreEngine, TofuDecision, TransportKind, UiSnapshot,
};

fn test_port() -> u16 {
    std::env::var("MUMBLE_TEST_PORT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(16473)
}

fn fresh_temp_dir(label: &str) -> PathBuf {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock after epoch")
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("mumble_lite_live_{label}_{nonce}"));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn make_test_png(width: u32, height: u32, color: [u8; 4]) -> Vec<u8> {
    let img = RgbaImage::from_fn(width, height, |x, y| {
        if (x + y) % 7 == 0 {
            Rgba([255, 255, 255, 255])
        } else {
            Rgba(color)
        }
    });
    let mut bytes = Vec::new();
    img.write_to(&mut Cursor::new(&mut bytes), ImageFormat::Png)
        .expect("encode PNG");
    bytes
}

fn wait_until<T>(
    timeout: Duration,
    desc: &str,
    mut poll: impl FnMut() -> Option<T>,
) -> T {
    let deadline = Instant::now() + timeout;
    loop {
        if let Some(v) = poll() {
            return v;
        }
        assert!(Instant::now() < deadline, "timed out waiting for: {desc}");
        std::thread::sleep(Duration::from_millis(25));
    }
}

fn wait_snap<T>(
    engine: &CoreEngine,
    timeout: Duration,
    desc: &str,
    mut pred: impl FnMut(&UiSnapshot) -> Option<T>,
) -> T {
    wait_until(timeout, desc, || {
        let s = engine.snapshot();
        pred(&s)
    })
}

fn connect_accepting_tofu(
    engine: &CoreEngine,
    port: u16,
    username: &str,
    password: &str,
    expect_tofu: bool,
) {
    engine.send(CoreCommand::Connect {
        host: "127.0.0.1".to_owned(),
        port,
        username: username.to_owned(),
        password: Some(password.to_owned()),
        tokens: Vec::new(),
        initial_channel: Vec::new(),
    });
    if expect_tofu {
        let prompt = wait_snap(engine, Duration::from_secs(6), "TOFU prompt", |s| {
            s.pending_tofu.clone()
        });
        assert!(!prompt.sha256_hex.is_empty());
        engine.send(CoreCommand::RespondTofu {
            prompt_id: prompt.id,
            decision: TofuDecision::TrustAndPin,
        });
    }
    wait_snap(
        engine,
        Duration::from_secs(8),
        &format!("{username} Connected"),
        |s| {
            matches!(s.status, ConnectionStatus::Connected { .. })
                .then_some(())
        },
    );
    if !expect_tofu {
        assert!(
            engine.snapshot().pending_tofu.is_none(),
            "pinned reconnect must not show TOFU prompt"
        );
    }
}

#[test]
#[ignore = "requires live mumble-server (Murmur) running on MUMBLE_TEST_PORT (default 16473)"]
fn live_murmur_end_to_end_suite() {
    let port = test_port();
    let run_id = (SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock after epoch")
        .as_millis()
        % 1_000_000) as u64;
    let alice_name = format!("VoiceAlice_{run_id}");
    let bob_name = format!("VoiceBob_{run_id}");
    let bob_renamed = format!("VoiceBobRen_{run_id}");
    let room_a_name = format!("RoomA_{run_id}");
    let room_b_name = format!("RoomB_{run_id}");

    let admin_dir = fresh_temp_dir("admin");
    let alice_dir = fresh_temp_dir("alice");
    let bob_dir = fresh_temp_dir("bob");

    // 1. Offline UDP Ping against live Murmur
    let mut admin = CoreEngine::start(admin_dir.clone(), Arc::new(|| {}));
    admin.send(CoreCommand::PingServers(vec![("127.0.0.1".to_owned(), port)]));
    let ping_key = format!("127.0.0.1:{port}");
    let ping = wait_snap(&admin, Duration::from_secs(5), "UDP ping reply", |s| {
        s.server_pings.get(&ping_key).cloned()
    });
    assert!(
        ping.error.is_none() && ping.rtt_ms.is_some(),
        "expected clean UDP ping reply from Murmur, got {ping:?}"
    );

    // 2. TOFU Pin + Reconnect Skip + Multi-client Connect
    connect_accepting_tofu(&admin, port, "SuperUser", "SuperSecret123", true);
    let admin_snap = admin.snapshot();
    assert!(
        admin_snap.chat_log.iter().any(|e| {
            e.text.contains("Welcome to Mumble Lite Live Test")
                && !e.text.contains("<b>")
                && !e.text.contains("</b>")
        }),
        "welcome HTML should be stripped cleanly in chat log: {:?}",
        admin_snap
            .chat_log
            .iter()
            .map(|e| &e.text)
            .collect::<Vec<_>>()
    );

    // Disconnect SuperUser and reconnect without TOFU prompt
    admin.send(CoreCommand::Disconnect);
    wait_snap(&admin, Duration::from_secs(4), "SuperUser disconnected", |s| {
        matches!(s.status, ConnectionStatus::Disconnected).then_some(())
    });
    connect_accepting_tofu(&admin, port, "SuperUser", "SuperSecret123", false);

    // Connect Alice & Bob (both stay in PushToTalk initially so only Alice transmits when switched to Continuous)
    let mut alice = CoreEngine::start(alice_dir.clone(), Arc::new(|| {}));
    let mut bob = CoreEngine::start(bob_dir.clone(), Arc::new(|| {}));
    {
        let mut acfg = alice.config_copy();
        acfg.audio.transmit_mode = ConfigTransmitMode::PushToTalk;
        alice.update_audio_config(acfg.audio);
        let mut bcfg = bob.config_copy();
        bcfg.audio.transmit_mode = ConfigTransmitMode::PushToTalk;
        bob.update_audio_config(bcfg.audio);
    }
    connect_accepting_tofu(&alice, port, &alice_name, "testpass", true);
    connect_accepting_tofu(&bob, port, &bob_name, "testpass", true);

    let alice_sid = wait_snap(&bob, Duration::from_secs(5), "Bob sees Alice", |s| {
        s.users
            .values()
            .find(|u| u.name == alice_name)
            .map(|u| u.session)
    });
    let bob_sid = wait_snap(&admin, Duration::from_secs(5), "Admin sees Bob", |s| {
        s.users
            .values()
            .find(|u| u.name == bob_name)
            .map(|u| u.session)
    });

    // 3. Channels, Descriptions, Links & Listening + Volume
    admin.send(CoreCommand::CreateChannel {
        parent: 0,
        name: room_a_name.clone(),
        description: "First room".to_owned(),
        temporary: false,
        position: 10,
        max_users: 20,
    });
    admin.send(CoreCommand::CreateChannel {
        parent: 0,
        name: room_b_name.clone(),
        description: "Second room".to_owned(),
        temporary: false,
        position: 20,
        max_users: 20,
    });
    let room_a_id = wait_snap(&admin, Duration::from_secs(5), "RoomA created", |s| {
        s.channels.values().find(|c| c.name == room_a_name).map(|c| c.id)
    });
    let room_b_id = wait_snap(&admin, Duration::from_secs(5), "RoomB created", |s| {
        s.channels.values().find(|c| c.name == room_b_name).map(|c| c.id)
    });

    admin.send(CoreCommand::CreateChannel {
        parent: room_a_id,
        name: "SubA".to_owned(),
        description: "Nested".to_owned(),
        temporary: false,
        position: 5,
        max_users: 0,
    });
    let sub_a_id = wait_snap(&admin, Duration::from_secs(5), "SubA created", |s| {
        s.channels
            .values()
            .find(|c| c.name == "SubA" && c.parent == Some(room_a_id))
            .map(|c| c.id)
    });

    let desc_png = make_test_png(32, 16, [58, 98, 135, 255]);
    let desc_b64 = mumble_core::avatar::encode_base64_ascii(&desc_png);
    admin.send(CoreCommand::EditChannel {
        channel_id: room_a_id,
        parent: None,
        name: None,
        description: Some(format!(
            r#"<p>RoomA Updated Desc <a href="https://example.com/room-doc">Room Doc</a></p><img src="data:image/png;base64,{desc_b64}"/>"#
        )),
        position: Some(15),
        max_users: None,
        add_links: vec![room_b_id],
        remove_links: Vec::new(),
    });
    wait_snap(
        &alice,
        Duration::from_secs(5),
        "Alice sees RoomA link and updated desc",
        |s| {
            s.channels.get(&room_a_id).and_then(|c| {
                (c.links.contains(&room_b_id) && c.position == 15).then_some(())
            })
        },
    );
    alice.send(CoreCommand::RequestBlobs {
        texture_sessions: Vec::new(),
        comment_sessions: Vec::new(),
        channel_descriptions: vec![room_a_id],
    });
    wait_snap(
        &alice,
        Duration::from_secs(5),
        "Alice receives rich RoomA description blob",
        |s| {
            let c = s.channels.get(&room_a_id)?;
            let has_text = c
                .description
                .as_deref()
                .is_some_and(|d| d.contains("RoomA Updated Desc"));
            let has_link = c
                .description_links
                .iter()
                .any(|l| l.url == "https://example.com/room-doc");
            let has_img = c.description_images.len() == 1
                && c.description_images[0].orig_width == 32
                && c.description_images[0].orig_height == 16;
            (has_text && has_link && has_img).then_some(())
        },
    );

    // Move Bob & Alice into RoomA for same-channel rich chat verification
    bob.send(CoreCommand::JoinChannel(room_a_id));
    alice.send(CoreCommand::JoinChannel(room_a_id));
    wait_snap(&bob, Duration::from_secs(5), "Both in RoomA", |s| {
        let a_in = s.users.get(&alice_sid).is_some_and(|u| u.channel_id == room_a_id);
        let b_in = s
            .own_session
            .and_then(|id| s.users.get(&id))
            .is_some_and(|u| u.channel_id == room_a_id);
        (a_in && b_in).then_some(())
    });

    // 4. Rich Chat: plain text, <3 / U+3000 / autolink, inline PNG image, DM, and Tree chat
    let seq_before_chat = bob.snapshot().chat_seq;
    alice.send(CoreCommand::SendText {
        channel_id: Some(room_a_id),
        message: "hello\u{3000}world <3 https://example.com/a?x=1&y=2".to_owned(),
    });
    let png_chat = make_test_png(64, 32, [34, 139, 230, 255]);
    alice.send(CoreCommand::SendRichMessage {
        target: ChatMessageTarget::Channel(Some(room_a_id)),
        text: "chart preview".to_owned(),
        images: vec![png_chat],
    });
    alice.send(CoreCommand::SendDirectText {
        session: bob_sid,
        message: "secret dm ping".to_owned(),
    });

    wait_snap(&bob, Duration::from_secs(6), "Bob receives channel/DM/image chat", |s| {
        let has_plain = s.chat_log.iter().any(|e| {
            !e.is_system
                && e.text.contains("hello\u{3000}world <3")
                && e.text.contains("https://example.com/a?x=1&y=2")
        });
        let img_entry = s
            .chat_log
            .iter()
            .find(|e| !e.is_system && !e.inline_images.is_empty());
        let has_dm = s
            .chat_log
            .iter()
            .any(|e| e.target_mode == ChatTargetMode::DirectUser && e.text.contains("secret dm ping"));
        match (has_plain, img_entry, has_dm) {
            (true, Some(ie), true) if s.chat_seq > seq_before_chat => {
                let img = &ie.inline_images[0];
                assert_eq!(img.orig_width, 64);
                assert_eq!(img.orig_height, 32);
                assert!(img.id > 0);
                Some(())
            }
            _ => None,
        }
    });

    // Now Alice joins RoomB and listens to RoomA with volume; Bob joins SubA and verifies tree chat
    bob.send(CoreCommand::JoinChannel(sub_a_id));
    alice.send(CoreCommand::JoinChannel(room_b_id));
    wait_snap(&bob, Duration::from_secs(5), "Alice in RoomB, Bob in SubA", |s| {
        let a_in = s.users.get(&alice_sid).is_some_and(|u| u.channel_id == room_b_id);
        let b_in = s
            .own_session
            .and_then(|id| s.users.get(&id))
            .is_some_and(|u| u.channel_id == sub_a_id);
        (a_in && b_in).then_some(())
    });

    alice.send(CoreCommand::ListenChannel {
        channel_id: room_a_id,
        listen: true,
    });
    alice.send(CoreCommand::SetListenerVolume {
        channel_id: room_a_id,
        volume: 1.5,
    });
    wait_snap(&alice, Duration::from_secs(5), "Alice listening RoomA", |s| {
        s.channels
            .get(&room_a_id)
            .is_some_and(|c| c.is_listening && (c.listener_volume - 1.5).abs() < 0.01)
            .then_some(())
    });

    alice.send(CoreCommand::SendTreeText {
        channel_id: room_a_id,
        message: "tree broadcast msg".to_owned(),
    });
    wait_snap(&bob, Duration::from_secs(5), "Bob in SubA receives tree chat", |s| {
        s.chat_log
            .iter()
            .any(|e| e.target_mode == ChatTargetMode::Tree && e.text.contains("tree broadcast msg"))
            .then_some(())
    });

    // 5. Live Opus Voice TX/RX over UDP + WAV Recording + UserStats
    // Bring Bob into RoomA alongside Alice (unlink/join same room for clean direct channel voice + listen test)
    bob.send(CoreCommand::JoinChannel(room_b_id));
    wait_snap(&bob, Duration::from_secs(5), "Bob joins RoomB with Alice", |s| {
        s.own_session
            .and_then(|id| s.users.get(&id))
            .is_some_and(|u| u.channel_id == room_b_id)
            .then_some(())
    });

    wait_snap(&alice, Duration::from_secs(6), "Alice UDP ready", |s| {
        (s.transport == TransportKind::Udp).then_some(())
    });
    wait_snap(&bob, Duration::from_secs(6), "Bob UDP ready", |s| {
        (s.transport == TransportKind::Udp).then_some(())
    });

    bob.send(CoreCommand::StartRecording);
    let rec_path = wait_snap(&bob, Duration::from_secs(4), "Bob recording active", |s| {
        s.recording_active
            .then(|| s.recording_path.clone())
            .flatten()
    });

    // Switch Alice to Continuous TX (MUMBLE_LITE_TEST_AUDIO=tone pumps 440 Hz tone into TX)
    {
        let mut acfg = alice.config_copy();
        acfg.audio.transmit_mode = ConfigTransmitMode::Continuous;
        alice.update_audio_config(acfg.audio);
    }

    wait_snap(
        &bob,
        Duration::from_secs(6),
        "Bob detects Alice speaking via live Opus UDP",
        |s| {
            s.users
                .get(&alice_sid)
                .is_some_and(|u| u.is_speaking && u.rms_db > -50.0)
                .then_some(())
        },
    );

    // Let additional audio frames accumulate cleanly for WAV + UserStats
    std::thread::sleep(Duration::from_millis(500));

    bob.send(CoreCommand::StopRecording);
    wait_snap(&bob, Duration::from_secs(4), "Bob stopped recording", |s| {
        (!s.recording_active).then_some(())
    });

    let wav_bytes = fs::read(&rec_path).expect("read recorded WAV file");
    assert!(
        wav_bytes.len() > 44 + 4096,
        "WAV must contain header and PCM frames, got {} bytes",
        wav_bytes.len()
    );
    assert_eq!(&wav_bytes[0..4], b"RIFF");
    assert_eq!(&wav_bytes[8..12], b"WAVE");
    let has_nonzero_pcm = wav_bytes[44..]
        .as_chunks::<2>()
        .0
        .iter()
        .any(|&c| i16::from_le_bytes(c).abs() > 200);
    assert!(
        has_nonzero_pcm,
        "WAV recording must contain non-silent received Opus PCM audio"
    );

    // Query UserStats for Alice and verify UDP / crypt packet counters incremented
    bob.send(CoreCommand::RequestUserStats {
        session: alice_sid,
        stats_only: false,
    });
    let alice_stats = wait_snap(&bob, Duration::from_secs(5), "Alice UserStats", |s| {
        s.user_stats
            .as_ref()
            .filter(|st| st.session == alice_sid)
            .cloned()
    });
    assert!(
        alice_stats.udp_packets > 0 || alice_stats.from_client_good > 0,
        "expected non-zero UDP/crypt counters for active Alice stream: {alice_stats:?}"
    );

    // 6. Live force_tcp toggle & Server mute TX suppression
    {
        let mut acfg = alice.config_copy();
        acfg.network.force_tcp = true;
        alice.send(CoreCommand::UpdateNetworkConfig(acfg.network));
    }
    wait_snap(
        &alice,
        Duration::from_secs(5),
        "Alice switches live to TCP tunnel",
        |s| (s.transport == TransportKind::TcpTunnel).then_some(()),
    );

    admin.send(CoreCommand::AdminSetUserState {
        session: alice_sid,
        mute: Some(true),
        deaf: None,
        suppress: None,
        priority_speaker: None,
    });
    wait_snap(
        &alice,
        Duration::from_secs(5),
        "Alice sees server_mute=true",
        |s| {
            s.own_session
                .and_then(|id| s.users.get(&id))
                .is_some_and(|u| u.server_mute)
                .then_some(())
        },
    );
    wait_until(Duration::from_secs(4), "Alice TX stops while server muted", || {
        (!alice.diagnostics_snapshot().tx_active).then_some(())
    });

    // Unmute & silence Alice after TX verification
    {
        let mut acfg = alice.config_copy();
        acfg.audio.transmit_mode = ConfigTransmitMode::PushToTalk;
        alice.update_audio_config(acfg.audio);
    }
    admin.send(CoreCommand::AdminSetUserState {
        session: alice_sid,
        mute: Some(false),
        deaf: None,
        suppress: None,
        priority_speaker: None,
    });

    // 7. Avatar & Rich Comment delivery + Live Volume + Un-deaf mute restore
    let avatar_png = make_test_png(160, 48, [220, 60, 80, 255]);
    let cmt_png = make_test_png(40, 20, [21, 128, 61, 255]);
    let cmt_b64 = mumble_core::avatar::encode_base64_ascii(&cmt_png);
    alice.send(CoreCommand::SetOwnComment(format!(
        r#"<p>Live test comment <a href="https://example.com/profile">Alice Profile</a></p><img src="data:image/png;base64,{cmt_b64}"/>"#
    )));
    alice.send(CoreCommand::SetOwnAvatar(Some(avatar_png)));

    wait_snap(
        &alice,
        Duration::from_secs(5),
        "Alice sees optimistic wide own avatar on self user row",
        |s| {
            let av = s.users.get(&alice_sid)?.avatar.as_ref()?;
            (av.width == 128 && (37..=39).contains(&av.height)).then_some(())
        },
    );

    wait_snap(
        &bob,
        Duration::from_secs(5),
        "Bob sees Alice comment/texture hashes",
        |s| {
            let u = s.users.get(&alice_sid)?;
            let has_cmt_ref = u.comment.is_some() || u.comment_hash.is_some();
            let has_tex_ref = u.avatar.is_some() || u.texture_hash.is_some();
            (has_cmt_ref && has_tex_ref).then_some(())
        },
    );
    bob.send(CoreCommand::RequestBlobs {
        texture_sessions: vec![alice_sid],
        comment_sessions: vec![alice_sid],
        channel_descriptions: Vec::new(),
    });
    wait_snap(
        &bob,
        Duration::from_secs(5),
        "Bob receives decoded Alice avatar & rich comment",
        |s| {
            let u = s.users.get(&alice_sid)?;
            let has_text = u
                .comment
                .as_deref()
                .is_some_and(|c| c.contains("Live test comment"));
            let has_link = u
                .comment_links
                .iter()
                .any(|l| l.url == "https://example.com/profile");
            let has_img = u.comment_images.len() == 1
                && u.comment_images[0].orig_width == 40
                && u.comment_images[0].orig_height == 20;
            let has_wide_avatar = u
                .avatar
                .as_ref()
                .is_some_and(|a| a.width == 128 && (37..=39).contains(&a.height));
            (has_wide_avatar && has_text && has_link && has_img).then_some(())
        },
    );

    alice.set_master_volume_live(1.35);
    assert!(
        (alice.snapshot().audio_settings.master_volume - 1.35).abs() < 0.01,
        "master_volume should update live"
    );
    alice.set_master_volume_live(1.0);

    alice.send(CoreCommand::SetSelfMute(false));
    wait_snap(&bob, Duration::from_secs(5), "Alice starts unmuted/undeaf", |s| {
        s.users
            .get(&alice_sid)
            .is_some_and(|u| !u.self_mute && !u.self_deaf)
            .then_some(())
    });

    alice.send(CoreCommand::SetSelfDeaf(true));
    wait_snap(&alice, Duration::from_secs(5), "Alice self_deaf implies self_mute", |s| {
        (s.self_deaf && s.self_mute).then_some(())
    });
    wait_snap(&bob, Duration::from_secs(5), "Bob sees Alice self_deaf + self_mute", |s| {
        s.users
            .get(&alice_sid)
            .is_some_and(|u| u.self_deaf && u.self_mute)
            .then_some(())
    });

    alice.send(CoreCommand::SetSelfDeaf(false));
    wait_snap(&alice, Duration::from_secs(5), "Alice un-deaf restores unmuted state", |s| {
        (!s.self_deaf && !s.self_mute).then_some(())
    });
    wait_snap(&bob, Duration::from_secs(5), "Bob sees Alice un-deaf + unmuted", |s| {
        s.users
            .get(&alice_sid)
            .is_some_and(|u| !u.self_deaf && !u.self_mute)
            .then_some(())
    });

    alice.send(CoreCommand::SetSelfMute(true));
    wait_snap(&bob, Duration::from_secs(5), "Bob sees Alice self_mute=true before deaf", |s| {
        s.users
            .get(&alice_sid)
            .is_some_and(|u| u.self_mute && !u.self_deaf)
            .then_some(())
    });
    alice.send(CoreCommand::SetSelfDeaf(true));
    wait_snap(&bob, Duration::from_secs(5), "Bob sees Alice self_deaf=true while muted", |s| {
        s.users
            .get(&alice_sid)
            .is_some_and(|u| u.self_deaf && u.self_mute)
            .then_some(())
    });
    alice.send(CoreCommand::SetSelfDeaf(false));
    wait_snap(&alice, Duration::from_secs(5), "Alice un-deaf preserves muted_before_deaf", |s| {
        (!s.self_deaf && s.self_mute).then_some(())
    });
    wait_snap(&bob, Duration::from_secs(5), "Bob sees Alice un-deaf preserves self_mute", |s| {
        s.users
            .get(&alice_sid)
            .is_some_and(|u| !u.self_deaf && u.self_mute)
            .then_some(())
    });
    alice.send(CoreCommand::SetSelfMute(false));
    wait_snap(&alice, Duration::from_secs(5), "Alice restores unmuted state", |s| {
        (!s.self_mute && !s.self_deaf).then_some(())
    });

    // 8. ACL Full Lifecycle: root/channel query, non-admin PermissionDenied, @all normalization,
    //    registered user_id resolution via query_users, inherit_acls toggle, Write grant to Bob,
    //    rule removal, and multi-line Markdown channel description round-trip.
    admin.send(CoreCommand::QueryAcl(0));
    let root_acl_seq = wait_snap(&admin, Duration::from_secs(5), "Root channel ACL", |s| {
        s.active_acl
            .as_ref()
            .filter(|a| a.channel_id == 0 && s.acl_error.is_none() && s.acl_seq > 0)
            .map(|_| s.acl_seq)
    });
    assert!(root_acl_seq > 0);

    // Non-admin Alice querying RoomA ACL must receive PermissionDenied -> acl_error (never hang)
    alice.send(CoreCommand::QueryAcl(room_a_id));
    let alice_acl_err = wait_snap(
        &alice,
        Duration::from_secs(5),
        "Alice QueryAcl(RoomA) reports acl_error",
        |s| {
            s.acl_error
                .as_ref()
                .filter(|(cid, msg)| *cid == room_a_id && !msg.is_empty())
                .map(|(_, msg)| msg.clone())
        },
    );
    assert!(
        alice_acl_err.to_ascii_lowercase().contains("write")
            || alice_acl_err.to_ascii_lowercase().contains("permission")
            || alice_acl_err.to_ascii_lowercase().contains("denied"),
        "expected permission-related ACL error for Alice, got: {alice_acl_err}"
    );

    // Register Bob first so we can bind a user_id ACL entry and verify query_users name resolution
    admin.send(CoreCommand::RegisterUser(bob_sid));
    let bob_uid = wait_snap(&admin, Duration::from_secs(5), "Bob registered", |s| {
        s.users.get(&bob_sid).and_then(|u| u.user_id)
    });

    admin.send(CoreCommand::QueryAcl(room_a_id));
    let mut acl = wait_snap(&admin, Duration::from_secs(5), "Initial RoomA ACL", |s| {
        s.active_acl
            .as_ref()
            .filter(|a| a.channel_id == room_a_id && s.acl_error.is_none())
            .cloned()
    });
    let orig_group_count = acl.groups.len();
    let orig_inherit = acl.inherit_acls;
    let orig_local_count = acl.acls.iter().filter(|r| !r.inherited).count();
    let all_group = mumble_core::normalize_acl_group_target("@all");
    assert_eq!(all_group, "all");
    acl.inherit_acls = false;
    acl.acls.push(AclRuleView {
        apply_here: true,
        apply_subs: true,
        inherited: false,
        user_id: None,
        group: Some(all_group),
        grant: 0x04 | 0x08 | 0x200,
        deny: 0x400,
    });
    acl.acls.push(AclRuleView {
        apply_here: true,
        apply_subs: false,
        inherited: false,
        user_id: Some(bob_uid),
        group: None,
        grant: 0x01 | 0x04 | 0x08, // Write + Enter + Speak
        deny: 0,
    });
    admin.send(CoreCommand::SendAcl(acl));
    std::thread::sleep(Duration::from_millis(200));
    admin.send(CoreCommand::QueryAcl(room_a_id));
    let updated_acl = wait_snap(&admin, Duration::from_secs(5), "Updated RoomA ACL", |s| {
        s.active_acl
            .as_ref()
            .filter(|a| {
                a.channel_id == room_a_id
                    && !a.inherit_acls
                    && a.acls.iter().any(|r| {
                        !r.inherited
                            && r.group.as_deref() == Some("all")
                            && r.grant == 0x20C
                            && r.deny == 0x400
                    })
                    && a.acls.iter().any(|r| {
                        !r.inherited && r.user_id == Some(bob_uid) && r.grant == 0x0D
                    })
            })
            .cloned()
    });
    assert_eq!(
        updated_acl.groups.len(),
        orig_group_count,
        "ACL save must preserve channel ACL groups cleanly"
    );
    // Verify Event::Acl triggered query_users and resolved Bob's user_id to name
    wait_snap(
        &admin,
        Duration::from_secs(5),
        "acl_user_names resolves Bob user_id",
        |s| {
            s.acl_user_names
                .get(&bob_uid)
                .filter(|name| name.as_str() == bob_name)
                .cloned()
        },
    );

    // Bob now has Write permission on RoomA, so QueryAcl(room_a_id) must succeed cleanly
    bob.send(CoreCommand::QueryAcl(room_a_id));
    wait_snap(
        &bob,
        Duration::from_secs(5),
        "Bob QueryAcl(RoomA) succeeds after Write grant",
        |s| {
            s.active_acl
                .as_ref()
                .filter(|a| a.channel_id == room_a_id && s.acl_error.is_none() && s.acl_seq > 0)
                .map(|_| ())
        },
    );

    // Remove the two added local rules and restore inherit_acls
    let mut cleaned_acl = updated_acl.clone();
    cleaned_acl.inherit_acls = orig_inherit;
    cleaned_acl.acls.retain(|r| {
        r.inherited
            || !(r.user_id == Some(bob_uid)
                || (r.group.as_deref() == Some("all") && r.grant == 0x20C && r.deny == 0x400))
    });
    admin.send(CoreCommand::SendAcl(cleaned_acl));
    std::thread::sleep(Duration::from_millis(200));
    admin.send(CoreCommand::QueryAcl(room_a_id));
    wait_snap(
        &admin,
        Duration::from_secs(5),
        "Cleaned RoomA ACL removes added rules and restores inherit_acls",
        |s| {
            s.active_acl
                .as_ref()
                .filter(|a| {
                    a.channel_id == room_a_id
                        && a.inherit_acls == orig_inherit
                        && a.acls.iter().filter(|r| !r.inherited).count() == orig_local_count
                })
                .map(|_| ())
        },
    );

    // Multi-line Markdown channel description round-trip via live Murmur
    let md_desc = "# 公告标题\n\n- **规则一**\n- *规则二* `code`\n\n> 重要引用\n\n[查看文档](https://example.com/md-doc)";
    let md_html = mumble_core::rich_markdown_to_mumble_html(md_desc);
    assert!(md_html.contains("<h1>"));
    assert!(md_html.contains("<ul>"));
    assert!(md_html.contains("<b>"));
    assert!(md_html.contains("<blockquote>"));
    assert!(md_html.contains("<a href=\"https://example.com/md-doc\">"));
    let prev_desc_hash = bob
        .snapshot()
        .channels
        .get(&room_a_id)
        .and_then(|c| c.description_hash.clone());
    admin.send(CoreCommand::EditChannel {
        channel_id: room_a_id,
        parent: None,
        name: None,
        description: Some(md_html),
        position: None,
        max_users: None,
        add_links: Vec::new(),
        remove_links: Vec::new(),
    });
    wait_snap(
        &bob,
        Duration::from_secs(5),
        "Bob observes updated RoomA description hash or HTML",
        |s| {
            let c = s.channels.get(&room_a_id)?;
            let html_updated = c
                .description_html
                .as_deref()
                .is_some_and(|h| h.contains("公告标题") && h.contains("https://example.com/md-doc"));
            let hash_changed = c.description_hash.is_some() && c.description_hash != prev_desc_hash;
            (html_updated || hash_changed).then_some(())
        },
    );
    bob.send(CoreCommand::RequestBlobs {
        texture_sessions: Vec::new(),
        comment_sessions: Vec::new(),
        channel_descriptions: vec![room_a_id],
    });
    let bob_desc_html = wait_snap(
        &bob,
        Duration::from_secs(5),
        "Bob receives multi-line RoomA description HTML",
        |s| {
            let c = s.channels.get(&room_a_id)?;
            c.description_html
                .as_deref()
                .filter(|h| h.contains("公告标题") && h.contains("https://example.com/md-doc"))
                .map(ToOwned::to_owned)
        },
    );
    let parsed_blocks = mumble_core::parse_rich_markdown_blocks(&bob_desc_html, None, 0);
    assert!(
        parsed_blocks.len() > 1,
        "expected multiple rich blocks from Murmur channel HTML, got: {parsed_blocks:?}"
    );
    let roundtrip_md = mumble_core::html_to_rich_markdown(&bob_desc_html);
    assert!(
        roundtrip_md.contains("公告标题")
            && roundtrip_md.contains("规则一")
            && roundtrip_md.contains("重要引用")
            && roundtrip_md.contains("https://example.com/md-doc")
            && roundtrip_md.contains('\n'),
        "unexpected html_to_rich_markdown round-trip: {roundtrip_md:?}"
    );

    // 9. Registered Users + BanList raw_start round-trip + Reparent + MoveUser + ResetComment/Avatar + Kick
    // 9a. Non-admin (Alice) must receive explicit permission errors instead of silent empty lists
    alice.send(CoreCommand::QueryUserList);
    alice.send(CoreCommand::QueryBanList);
    wait_snap(
        &alice,
        Duration::from_secs(5),
        "Alice sees permission denied for QueryUserList and QueryBanList",
        |s| {
            (!s.registered_users_loading
                && !s.registered_users_loaded
                && s.registered_users_error.is_some()
                && !s.ban_list_loading
                && !s.ban_list_loaded
                && s.ban_list_error.is_some())
            .then_some(())
        },
    );

    // 9b. Admin (SuperUser) sees populated UserList with loaded/seq/last_channel
    admin.send(CoreCommand::QueryUserList);
    let bob_uid_listed = wait_snap(&admin, Duration::from_secs(5), "UserList shows VoiceBob", |s| {
        if !s.registered_users_loaded || s.registered_users_loading || s.registered_users_seq == 0 {
            return None;
        }
        assert!(
            s.registered_users_error.is_none(),
            "unexpected UserList error for SuperUser: {:?}",
            s.registered_users_error
        );
        s.registered_users
            .iter()
            .find(|u| u.name == bob_name)
            .map(|u| (u.user_id, u.last_channel))
    });
    assert_eq!(bob_uid_listed.0, bob_uid);
    assert!(
        bob_uid_listed.1.is_some(),
        "expected Murmur to report last_channel for registered user: {bob_uid_listed:?}"
    );
    admin.send(CoreCommand::ChangeRegisteredUser {
        user_id: bob_uid,
        name: Some(bob_renamed.clone()),
    });
    std::thread::sleep(Duration::from_millis(150));
    admin.send(CoreCommand::QueryUserList);
    wait_snap(
        &admin,
        Duration::from_secs(5),
        "UserList reflects renamed user",
        |s| {
            s.registered_users
                .iter()
                .any(|u| u.user_id == bob_uid && u.name == bob_renamed)
                .then_some(())
        },
    );

    admin.send(CoreCommand::QueryBanList);
    wait_snap(&admin, Duration::from_secs(5), "Initial BanList loaded", |s| {
        (s.ban_list_loaded && !s.ban_list_loading && s.ban_list_seq > 0).then_some(())
    });
    let mut bans = admin.snapshot().ban_list;
    bans.push(BanView {
        address: "198.51.100.42".to_owned(),
        mask: 32,
        name: "BanTest".to_owned(),
        hash: String::new(),
        reason: "E2E ban check".to_owned(),
        start: String::new(),
        raw_start: String::new(),
        duration: 1800,
    });
    admin.send(CoreCommand::SendBanList(bans));
    std::thread::sleep(Duration::from_millis(200));
    admin.send(CoreCommand::QueryBanList);
    let first_ban = wait_snap(
        &admin,
        Duration::from_secs(5),
        "BanList returns raw_start",
        |s| {
            s.ban_list
                .iter()
                .find(|b| b.name == "BanTest" && b.address == "198.51.100.42")
                .cloned()
        },
    );
    assert!(
        !first_ban.raw_start.is_empty(),
        "Murmur BanList must populate raw_start timestamp: {first_ban:?}"
    );
    // Re-send existing ban entry to verify raw_start survives round-trip
    admin.send(CoreCommand::SendBanList(vec![first_ban.clone()]));
    std::thread::sleep(Duration::from_millis(200));
    admin.send(CoreCommand::QueryBanList);
    let roundtrip_ban = wait_snap(
        &admin,
        Duration::from_secs(5),
        "BanList round-trips raw_start",
        |s| {
            s.ban_list
                .iter()
                .find(|b| b.name == "BanTest")
                .cloned()
        },
    );
    assert_eq!(roundtrip_ban.raw_start, first_ban.raw_start);
    // Clean up ban rule
    admin.send(CoreCommand::SendBanList(Vec::new()));

    // 9c. Channel reparenting (move SubA from RoomA to RoomB)
    admin.send(CoreCommand::EditChannel {
        channel_id: sub_a_id,
        parent: Some(room_b_id),
        name: None,
        description: None,
        position: None,
        max_users: None,
        add_links: Vec::new(),
        remove_links: Vec::new(),
    });
    wait_snap(&admin, Duration::from_secs(5), "Admin sees SubA reparented to RoomB", |s| {
        s.channels
            .get(&sub_a_id)
            .is_some_and(|c| c.parent == Some(room_b_id))
            .then_some(())
    });
    wait_snap(&bob, Duration::from_secs(5), "Bob sees SubA reparented to RoomB", |s| {
        s.channels
            .get(&sub_a_id)
            .is_some_and(|c| c.parent == Some(room_b_id))
            .then_some(())
    });

    // 9d. MoveUser (admin drags/moves Alice into SubA)
    admin.send(CoreCommand::MoveUser {
        session: alice_sid,
        channel_id: sub_a_id,
    });
    wait_snap(&alice, Duration::from_secs(5), "Alice moved to SubA by admin", |s| {
        s.users
            .get(&alice_sid)
            .is_some_and(|u| u.channel_id == sub_a_id)
            .then_some(())
    });

    // 9e. Admin ResetUserComment & RemoveUserAvatar
    admin.send(CoreCommand::ResetUserComment(alice_sid));
    admin.send(CoreCommand::RemoveUserAvatar(alice_sid));
    wait_snap(
        &bob,
        Duration::from_secs(5),
        "Bob sees Alice comment and avatar cleared by admin",
        |s| {
            let u = s.users.get(&alice_sid)?;
            let cmt_cleared = u.comment.is_none() && u.comment_hash.is_none();
            let av_cleared = u.avatar.is_none() && u.texture_hash.is_none();
            (cmt_cleared && av_cleared).then_some(())
        },
    );

    // Kick VoiceBob
    admin.send(CoreCommand::KickBanUser {
        session: bob_sid,
        reason: Some("E2E kick test".to_owned()),
        ban: false,
    });
    wait_snap(&bob, Duration::from_secs(5), "Bob disconnected after kick", |s| {
        (!matches!(s.status, ConnectionStatus::Connected { .. })).then_some(())
    });

    // Clean up registered test user and test channels on Murmur
    admin.send(CoreCommand::ChangeRegisteredUser {
        user_id: bob_uid,
        name: None,
    });
    admin.send(CoreCommand::RemoveChannel(room_b_id));
    admin.send(CoreCommand::RemoveChannel(room_a_id));
    std::thread::sleep(Duration::from_millis(150));

    alice.shutdown();
    bob.shutdown();
    admin.shutdown();
    let _ = fs::remove_dir_all(&admin_dir);
    let _ = fs::remove_dir_all(&alice_dir);
    let _ = fs::remove_dir_all(&bob_dir);

    // 10. Disconnect cancellation latency on stalled TCP handshake
    let stall_listener = TcpListener::bind("127.0.0.1:0").expect("bind stall TCP listener");
    let stall_port = stall_listener.local_addr().expect("stall addr").port();
    let (hold_tx, hold_rx) = std::sync::mpsc::channel();
    let stall_thread = std::thread::spawn(move || {
        if let Ok((sock, _)) = stall_listener.accept() {
            let _ = hold_tx.send(sock);
            std::thread::sleep(Duration::from_secs(4));
        }
    });

    let stall_dir = fresh_temp_dir("stall");
    let mut stall_client = CoreEngine::start(stall_dir.clone(), Arc::new(|| {}));
    stall_client.send(CoreCommand::Connect {
        host: "127.0.0.1".to_owned(),
        port: stall_port,
        username: "StallClient".to_owned(),
        password: None,
        tokens: Vec::new(),
        initial_channel: Vec::new(),
    });
    wait_snap(
        &stall_client,
        Duration::from_secs(3),
        "Stall client Connecting",
        |s| matches!(s.status, ConnectionStatus::Connecting { .. }).then_some(()),
    );
    let _held_sock = hold_rx
        .recv_timeout(Duration::from_secs(3))
        .expect("listener accepted stalled connection");
    let cancel_t0 = Instant::now();
    stall_client.send(CoreCommand::Disconnect);
    wait_snap(
        &stall_client,
        Duration::from_millis(1500),
        "Disconnect cancels stalled TLS handshake in < 1.5s",
        |s| matches!(s.status, ConnectionStatus::Disconnected).then_some(()),
    );
    assert!(
        cancel_t0.elapsed() < Duration::from_millis(1500),
        "Disconnect took too long: {:?}",
        cancel_t0.elapsed()
    );

    stall_client.shutdown();
    drop(_held_sock);
    let _ = stall_thread.join();
    let _ = fs::remove_dir_all(&stall_dir);
}
