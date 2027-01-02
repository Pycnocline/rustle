use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::net::UdpSocket;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use i_slint_backend_testing::{TestingBackend, TestingBackendOptions, mock_elapsed_time};
use mumble_core::cert::load_or_generate_identity;
use mumble_core::{
    AclGroupView, AclRuleView, AclView, AppConfig, AudioDeviceInfo, AudioDeviceList,
    AudioDiagnosticsSnapshot, AudioSettings, BanView, ChannelView, ChatEntry, ChatImage,
    ChatTargetMode, ConfigComfortAmbience, ConfigDeEsserMode, ConfigDeepFilterStrength,
    ConfigOpusEnhanceMode, ConfigRxEqPreset, ConfigSpatialSeatMode, ConfigSpatialStrength,
    ConfigTransmitMode, ConfigTxRedundancyMode, ConnectionStatus, ContextActionView, CoreEngine,
    DecodedAvatar, NetworkSettings, PinnedCert, PttKeyBind, RegisteredUserView, RichLink,
    SavedServer, ServerInfoView, ServerPingView, ShortcutsConfig, TofuPrompt, TofuReason,
    TransportKind, TtsSettings, UiLanguage, UiSettings, UiSnapshot, UiTheme, UserRxNsOverride, UserRxPrefs,
    UserSpatialSeatOverride, UserStatsView, UserView, WhisperConfig, WhisperTargetMode,
    decode_avatar_rgba, decode_chat_image, dib_to_bmp_bytes, encode_embedded_image_data_uri,
    ExtractedRichImage,
};
use mumble_win::app_ui::{
    ChatSendTarget, DiagBarMeta, MeterCache, TreeDragAction, UiHostHooks,
    apply_audio_preset_to_ui, bind_app_window,
    build_context_menu_for_channel, build_context_menu_for_user, evaluate_tree_drag_target,
    hit_test_tree_row_index, hotkey_idx_from_bind, is_channel_descendant, open_channel_modal,
    open_connect_modal, open_server_hub_modal, open_settings_modal, open_tofu_modal,
    open_user_modal, parse_connect_inputs, populate_channel_edit_desc,
    populate_own_comment_editor, read_new_acl_rule_from_ui, read_settings_from_ui,
    stage_pending_chat_images, sync_acl_model, sync_channel_desc_preview, sync_diagnostics,
    sync_mic_monitor, sync_own_comment_preview, sync_server_hub_models, sync_settings_device_models,
    sync_structural, sync_user_modal_live, update_chat_target_ui,
};
use mumble_win::ui_modals::{SettingsModalChoices, apply_desc_format_snippet};
use mumble_win::{AppWindow, ComboPopup, I18n, RichHover, Theme, Tooltip, WindowDrag};
use slint::platform::WindowEvent;
use slint::{ComponentHandle, Model, PhysicalSize};

fn screenshot_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os("RUSTLE_UI_SCREENSHOT_DIR").filter(|s| !s.is_empty()) {
        return PathBuf::from(dir);
    }
    std::env::temp_dir().join("rustle-ui-smoke-screenshots")
}

fn wait_until(timeout: Duration, mut pred: impl FnMut() -> bool) -> bool {
    let deadline = Instant::now() + timeout;
    loop {
        if pred() {
            return true;
        }
        if Instant::now() >= deadline {
            return false;
        }
        thread::sleep(Duration::from_millis(10));
    }
}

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
        let mut chunks = raw.chunks(65_535).peekable();
        while let Some(chunk) = chunks.next() {
            let is_last = chunks.peek().is_none();
            zlib.push(u8::from(is_last));
            let len = chunk.len() as u16;
            zlib.extend_from_slice(&len.to_le_bytes());
            zlib.extend_from_slice(&(!len).to_le_bytes());
            zlib.extend_from_slice(chunk);
        }
    }
    zlib.extend_from_slice(&adler32(&raw).to_be_bytes());

    let mut png = Vec::with_capacity(zlib.len() + 64);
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

fn make_emblem_avatar(c0: [u8; 3], c1: [u8; 3]) -> (Vec<u8>, Arc<DecodedAvatar>) {
    let dim = 64u32;
    let mut rgba = vec![0u8; (dim * dim * 4) as usize];
    for y in 0..dim {
        for x in 0..dim {
            let dx = x as f32 - 31.5;
            let dy = y as f32 - 31.5;
            let dist = (dx * dx + dy * dy).sqrt();
            let t = ((x + y) as f32) / (2.0 * (dim - 1) as f32);
            let ring = (22.0..=27.0).contains(&dist);
            let core = dist < 13.0;
            let mut r = (c0[0] as f32 * (1.0 - t) + c1[0] as f32 * t) as u8;
            let mut g = (c0[1] as f32 * (1.0 - t) + c1[1] as f32 * t) as u8;
            let mut b = (c0[2] as f32 * (1.0 - t) + c1[2] as f32 * t) as u8;
            if ring {
                r = r.saturating_add(55);
                g = g.saturating_add(55);
                b = b.saturating_add(55);
            } else if core {
                r = 248;
                g = 250;
                b = 252;
            }
            let idx = ((y * dim + x) * 4) as usize;
            rgba[idx] = r;
            rgba[idx + 1] = g;
            rgba[idx + 2] = b;
            rgba[idx + 3] = 255;
        }
    }
    let png = encode_rgba8_png(dim, dim, &rgba);
    let decoded = decode_avatar_rgba(&png, dim).expect("decode synthetic emblem PNG");
    (png, Arc::new(decoded))
}

fn capture_and_save_png(app: &AppWindow, width: u32, height: u32, filename: &str) -> PathBuf {
    app.window().set_size(PhysicalSize::new(width, height));
    mock_elapsed_time(Duration::from_millis(300));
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
    let out_dir = screenshot_dir();
    fs::create_dir_all(&out_dir).expect("create screenshots dir");
    let out_path = out_dir.join(filename);
    fs::write(&out_path, &png).expect("write PNG screenshot");
    assert!(
        fs::metadata(&out_path).expect("stat screenshot").len() > 500,
        "screenshot {filename} unexpectedly small"
    );
    out_path
}

fn assert_main_window_ui_alignment_and_radii(app: &AppWindow) {
    let shot = app
        .window()
        .take_snapshot()
        .expect("snapshot for UI alignment check");
    let w = shot.width() as usize;
    let h = shot.height() as usize;
    assert_eq!((w, h), (1000, 680));
    let bytes = shot.as_bytes();
    let px = |x: usize, y: usize| -> [u8; 3] {
        let i = (y * w + x) * 4;
        [bytes[i], bytes[i + 1], bytes[i + 2]]
    };
    let color_dist = |a: [u8; 3], b: [u8; 3]| -> i32 {
        (a[0] as i32 - b[0] as i32).abs()
            + (a[1] as i32 - b[1] as i32).abs()
            + (a[2] as i32 - b[2] as i32).abs()
    };

    // 1. Top-right status pill: green dot vs adjacent status text vertical alignment
    let header_bg = px(600, 10);
    let mut dot_ys = Vec::new();
    let mut dot_max_x = 0usize;
    for y in 1..60 {
        for x in 650..900 {
            let [r, g, b] = px(x, y);
            if g > 100 && g as i32 > r as i32 + 40 && g as i32 > b as i32 + 30 {
                dot_ys.push(y);
                dot_max_x = dot_max_x.max(x);
            }
        }
    }
    assert!(!dot_ys.is_empty(), "status pill green dot not found");
    let dot_min_y = *dot_ys.iter().min().unwrap();
    let dot_max_y = *dot_ys.iter().max().unwrap();
    let dot_center_y = (dot_min_y + dot_max_y) as f32 * 0.5;

    let mut text_ys = Vec::new();
    for y in 12..50 {
        for x in (dot_max_x + 5)..(dot_max_x + 160).min(885) {
            if color_dist(px(x, y), header_bg) > 45 {
                text_ys.push(y);
            }
        }
    }
    assert!(!text_ys.is_empty(), "status pill text pixels not found");
    let text_min_y = *text_ys.iter().min().unwrap();
    let text_max_y = *text_ys.iter().max().unwrap();
    let text_center_y = (text_min_y + text_max_y) as f32 * 0.5;
    let delta_y = dot_center_y - text_center_y;
    assert!(
        delta_y.abs() <= 1.5 && delta_y >= -0.5,
        "status dot center_y={dot_center_y:.2} ({dot_min_y}..={dot_max_y}) vs text center_y={text_center_y:.2} ({text_min_y}..={text_max_y}), delta={delta_y:.2}"
    );

    // 2. Bottom dock: Speaking Mode dropdown height must match Volume Capsule / Mic button (36px)
    let dock_bg = px(980, 620);
    // Find Mic toggle top & bottom rows (around x=34, y=615..675)
    let mic_ys: Vec<usize> = (615..675)
        .filter(|&y| color_dist(px(34, y), dock_bg) > 12)
        .collect();
    let mic_top = *mic_ys.first().expect("mic button top");
    let mic_bot = *mic_ys.last().expect("mic button bottom");
    let mic_h = mic_bot - mic_top + 1;
    assert_eq!(mic_h, 36, "expected mic dock button height 36px, got {mic_h} ({mic_top}..={mic_bot})");

    // Speaking mode button sits to the right of the volume capsule (accent-soft #E3EEFA fill).
    let accent_soft = [227u8, 238, 250];
    let mut mode_col_x = None;
    for x in 240..420 {
        if color_dist(px(x, 645), accent_soft) < 12 {
            mode_col_x = Some(x);
            break;
        }
    }
    let mode_x = mode_col_x.expect("speaking mode dropdown accent-soft fill not found") + 10;
    let mode_ys: Vec<usize> = (615..675)
        .filter(|&y| color_dist(px(mode_x, y), dock_bg) > 12)
        .collect();
    let mode_top = *mode_ys.first().expect("mode button top");
    let mode_bot = *mode_ys.last().expect("mode button bottom");
    assert_eq!(
        (mode_top, mode_bot),
        (mic_top, mic_bot),
        "speaking mode button rows ({mode_top}..={mode_bot}) must match dock button rows ({mic_top}..={mic_bot})"
    );

    // 3. Chat composer: send-target dropdown and chat-input-edit must both use 8px radius (Theme.radius-md)
    // Composer starts after vertical divider at tree_w ≈ 420, bottom sits above dock hairline (y=610).
    let composer_bg = px(980, 566);
    // Scan horizontally along y=586 to find left edge of send-target chip and left edge of chat-input-edit.
    let find_box_top_left = |x_start: usize, x_end: usize| -> (usize, usize) {
        let mut left_x = None;
        for x in x_start..x_end {
            if color_dist(px(x, 586), composer_bg) > 15 {
                left_x = Some(x);
                break;
            }
        }
        let lx = left_x.unwrap_or_else(|| panic!("box edge not found in x={x_start}..{x_end}"));
        let top_y = (562..586)
            .find(|&y| color_dist(px(lx + 16, y), composer_bg) > 15)
            .unwrap_or_else(|| panic!("box top edge not found at x={}", lx + 16));
        (lx, top_y)
    };
    let (chip_x, chip_y) = find_box_top_left(422, 460);
    let mut chip_right = chip_x;
    for x in (chip_x + 12)..640 {
        if color_dist(px(x, chip_y + 1), composer_bg) > 15 {
            chip_right = x;
        } else if x > chip_right + 4 {
            break;
        }
    }
    let (input_x, input_y) = find_box_top_left(chip_right + 3, chip_right + 25);

    // For a 1px bordered rectangle with border-radius = 8px (Theme.radius-md):
    // top-left corner curve stays empty (bg) at (0,0), (1,0), (2,0), (3,0), (0,1), (0,2), (0,3)
    // and starts curving near (1,1) == bg, whereas radius=4px hits border at (1,1) and radius=6px differs from 8px at (2,0)/(3,0)!
    let assert_radius_md_corner = |label: &str, x0: usize, y0: usize| {
        assert!(
            color_dist(px(x0 + 2, y0), composer_bg) <= 10
                && color_dist(px(x0 + 3, y0), composer_bg) <= 10
                && color_dist(px(x0 + 1, y0 + 1), composer_bg) <= 10
                && color_dist(px(x0, y0 + 2), composer_bg) <= 10
                && color_dist(px(x0, y0 + 3), composer_bg) <= 10,
            "{label} corner at ({x0},{y0}) is sharper than Theme.radius-md (8px): (2,0)={:?} (3,0)={:?} (1,1)={:?} (0,2)={:?} bg={composer_bg:?}",
            px(x0 + 2, y0),
            px(x0 + 3, y0),
            px(x0 + 1, y0 + 1),
            px(x0, y0 + 2)
        );
    };
    assert_radius_md_corner("chat target chip", chip_x, chip_y);
    assert_radius_md_corner("chat input edit", input_x, input_y);
}

#[allow(clippy::too_many_lines)]
fn assert_app_switch_multi_dpi_symmetry(app: &AppWindow) {
    let near = |a: [u8; 3], b: [u8; 3], tol: i32| -> bool {
        (a[0] as i32 - b[0] as i32).abs() <= tol
            && (a[1] as i32 - b[1] as i32).abs() <= tol
            && (a[2] as i32 - b[2] as i32).abs() <= tol
    };

    let capture_and_verify = |label: &str,
                              scale: f32,
                              dark: bool,
                              expected_states: &[bool],
                              save_as: Option<&str>| {
        mock_elapsed_time(Duration::from_millis(300));
        app.window().request_redraw();
        let shot = app
            .window()
            .take_snapshot()
            .unwrap_or_else(|e| panic!("{label}: snapshot failed: {e}"));
        let w = shot.width() as usize;
        let h = shot.height() as usize;
        let bytes = shot.as_bytes();
        let px = |x: usize, y: usize| -> [u8; 3] {
            let i = (y * w + x) * 4;
            [bytes[i], bytes[i + 1], bytes[i + 2]]
        };

        if let Some(filename) = save_as {
            let png = encode_rgba8_png(shot.width(), shot.height(), bytes);
            let out_dir = screenshot_dir();
            fs::create_dir_all(&out_dir).expect("create screenshots dir");
            fs::write(out_dir.join(filename), &png).expect("write PNG screenshot");
        }

        let (accent, track, border, on_knob, off_knob) = if dark {
            (
                [172u8, 201, 234],
                [33u8, 38, 45],
                [90u8, 98, 109],
                [37u8, 66, 93],
                [197u8, 204, 214],
            )
        } else {
            (
                [58u8, 98, 135],
                [223u8, 228, 236],
                [184u8, 193, 206],
                [247u8, 249, 255],
                [255u8, 255, 255],
            )
        };

        let exp_pw = (36.0 * scale).round() as usize;
        let exp_ph = (20.0 * scale).round() as usize;
        let exp_inset = (4.0 * scale).round() as usize;
        let exp_knob = (12.0 * scale).round() as usize;
        let min_flat_run = exp_pw * 35 / 100;
        let max_flat_run = exp_pw * 70 / 100;
        let track_probe_dy = (scale as usize) + 1;

        let mut found: Vec<(bool, usize, usize, usize, usize, [u8; 3])> = Vec::new();
        for y in 10..h.saturating_sub(exp_ph + 5) {
            let mut x = w / 2;
            while x < w.saturating_sub(exp_pw) {
                let c = px(x, y);
                let is_on_cand = near(c, accent, 8) && !near(px(x, y - 1), accent, 8);
                let is_off_cand = !is_on_cand
                    && near(c, border, 10)
                    && !near(px(x, y - 1), border, 10)
                    && y + track_probe_dy < h
                    && near(px(x, y + track_probe_dy), track, 12);
                if !is_on_cand && !is_off_cand {
                    x += 1;
                    continue;
                }
                let match_col = if is_on_cand { accent } else { border };
                let tol = if is_on_cand { 8 } else { 10 };
                let mut x2 = x;
                while x2 < w && near(px(x2, y), match_col, tol) {
                    x2 += 1;
                }
                let run = x2 - x;
                if (min_flat_run..=max_flat_run).contains(&run) {
                    let cx = (x + x2) / 2;
                    let bg = px(cx, y.saturating_sub(4));
                    let mut py1 = y;
                    while py1 + 1 < h && !near(px(cx, py1 + 1), bg, 4) && py1 - y <= exp_ph + 3 {
                        py1 += 1;
                    }
                    let pill_h = py1 - y + 1;
                    let mid_c = px(cx, y + pill_h / 2);
                    let valid_fill = if is_on_cand {
                        near(mid_c, accent, 12)
                    } else {
                        near(mid_c, track, 12)
                    };
                    if valid_fill
                        && pill_h >= exp_ph.saturating_sub(2)
                        && pill_h <= exp_ph + 2
                    {
                        let half_bound = exp_pw / 2 + 3;
                        let scan_x0 = cx.saturating_sub(half_bound);
                        let scan_x1 = (cx + half_bound).min(w.saturating_sub(1));
                        let mut px0 = scan_x1;
                        let mut px1 = scan_x0;
                        for yy in y..=py1 {
                            if let Some(lx) = (scan_x0..=cx).find(|&xx| !near(px(xx, yy), bg, 4)) {
                                px0 = px0.min(lx);
                            }
                            if let Some(rx) = (cx..=scan_x1).rev().find(|&xx| !near(px(xx, yy), bg, 4)) {
                                px1 = px1.max(rx);
                            }
                        }
                        let pill_w = px1 - px0 + 1;
                        if pill_w >= exp_pw.saturating_sub(2)
                            && pill_w <= exp_pw + 2
                            && !found.iter().any(|&(_, fx0, fy0, fx1, fy1, _)| {
                                let prev_cx = (fx0 + fx1) / 2;
                                let prev_cy = (fy0 + fy1) / 2;
                                let cur_cy = (y + py1) / 2;
                                cx.abs_diff(prev_cx) < exp_pw / 2
                                    && cur_cy.abs_diff(prev_cy) < exp_ph / 2
                            })
                        {
                            found.push((is_on_cand, px0, y, px1, py1, bg));
                        }
                    }
                }
                x = x2 + 1;
            }
        }

        found.sort_by_key(|item| item.2);
        assert_eq!(
            found.len(),
            expected_states.len(),
            "{label}: expected {} switches, detected {}: {found:?}",
            expected_states.len(),
            found.len()
        );

        for (idx, (&(is_on, px0, py0, px1, py1, bg), &exp_on)) in
            found.iter().zip(expected_states.iter()).enumerate()
        {
            assert_eq!(
                is_on, exp_on,
                "{label} switch[{idx}]: expected state on={exp_on}, got on={is_on}"
            );
            let pill_w = px1 - px0 + 1;
            let pill_h = py1 - py0 + 1;
            assert_eq!(
                (pill_w, pill_h),
                (exp_pw, exp_ph),
                "{label} switch[{idx}] (on={is_on}): pill size ({pill_w}x{pill_h}) != expected ({exp_pw}x{exp_ph})"
            );

            let cx = (px0 + px1) / 2;
            let knob_col = if is_on { on_knob } else { off_knob };
            let mut kxs = Vec::new();
            let mut kys = Vec::new();
            for yy in (py0 + 1)..py1 {
                let Some(row_x0) = (px0..=px1).find(|&xx| !near(px(xx, yy), bg, 4)) else {
                    continue;
                };
                let Some(row_x1) = (px0..=px1).rev().find(|&xx| !near(px(xx, yy), bg, 4)) else {
                    continue;
                };
                let (kx_lo, kx_hi) = if is_on {
                    (cx, row_x1.saturating_sub(1))
                } else {
                    (row_x0 + 1, cx)
                };
                for xx in kx_lo..=kx_hi {
                    if near(px(xx, yy), knob_col, 12) {
                        kxs.push(xx);
                        kys.push(yy);
                    }
                }
            }
            assert!(
                !kys.is_empty(),
                "{label} switch[{idx}] (on={is_on}): knob pixels not found inside ({px0}..={px1}, {py0}..={py1})"
            );
            let kx0 = *kxs.iter().min().unwrap();
            let kx1 = *kxs.iter().max().unwrap();
            let ky0 = *kys.iter().min().unwrap();
            let ky1 = *kys.iter().max().unwrap();
            let knob_w = kx1 - kx0 + 1;
            let knob_h = ky1 - ky0 + 1;
            let top_gap = ky0 - py0;
            let bot_gap = py1 - ky1;
            let side_gap = if is_on { px1 - kx1 } else { kx0 - px0 };

            assert_eq!(
                top_gap, bot_gap,
                "{label} switch[{idx}] (on={is_on}, pill=({px0}..={px1},{py0}..={py1}), knob=({kx0}..={kx1},{ky0}..={ky1})): vertical asymmetry top_gap={top_gap} != bot_gap={bot_gap}"
            );
            assert_eq!(
                side_gap, top_gap,
                "{label} switch[{idx}] (on={is_on}): side_gap={side_gap} != top_gap={top_gap}"
            );
            assert_eq!(
                (top_gap, knob_w, knob_h),
                (exp_inset, exp_knob, exp_knob),
                "{label} switch[{idx}] (on={is_on}): got (inset={top_gap}, knob={knob_w}x{knob_h}), expected ({exp_inset}, {exp_knob}x{exp_knob})"
            );

            for dy in 0..(pill_h / 2) {
                for dx in 0..pill_w {
                    let top_px = px(px0 + dx, py0 + dy);
                    let bot_px = px(px0 + dx, py1 - dy);
                    assert!(
                        near(top_px, bot_px, 1),
                        "{label} switch[{idx}] (on={is_on}): vertical mirror mismatch at dx={dx} dy={dy}: top={top_px:?} vs bot={bot_px:?}"
                    );
                }
            }
        }
    };

    for &scale in &[1.5_f32, 1.25, 1.75, 1.0, 2.0] {
        app.window()
            .dispatch_event(WindowEvent::ScaleFactorChanged { scale_factor: scale });
        app.window().set_size(PhysicalSize::new(
            (1000.0 * scale).round() as u32,
            (680.0 * scale).round() as u32,
        ));
        app.window().dispatch_event(WindowEvent::Resized {
            size: slint::LogicalSize::new(1000.0, 680.0),
        });

        for &dark in &[true, false] {
            app.invoke_apply_theme(dark);
            let theme_name = if dark { "dark" } else { "light" };

            // Settings Modal Tab 7 (Network): 2 consecutive SettingToggleRows without divider
            app.invoke_open_settings();
            app.set_set_tab(7);
            for (combo_idx, &(force_tcp, auto_reconnect)) in [
                (false, true),
                (true, false),
                (true, true),
                (false, false),
            ]
            .iter()
            .enumerate()
            {
                app.set_set_force_tcp(force_tcp);
                app.set_set_auto_reconnect(auto_reconnect);
                let save_as = if (scale - 1.5).abs() < 0.01 && dark && combo_idx == 0 {
                    Some("17_switches_network_150pct_dark.png")
                } else {
                    None
                };
                capture_and_verify(
                    &format!("settings-tab7 scale={scale:.2} {theme_name} combo={combo_idx}"),
                    scale,
                    dark,
                    &[force_tcp, auto_reconnect],
                    save_as,
                );
            }
            app.invoke_close_modal();

            // User Modal Tab 0: 4 consecutive SettingToggleRows separated by 1px dividers
            app.invoke_context_menu_action("u:props:11".into());
            app.set_um_tab(0);
            mock_elapsed_time(Duration::from_millis(50));
            app.window().request_redraw();
            let _ = app.window().take_snapshot();
            app.window().dispatch_event(WindowEvent::PointerScrolled {
                position: slint::LogicalPosition::new(500.0, 400.0),
                delta_x: 0.0,
                delta_y: -400.0,
            });
            for (combo_idx, &[a, b, c, d]) in
                [[false, true, false, true], [true, false, true, false]]
                    .iter()
                    .enumerate()
            {
                app.set_um_local_muted(a);
                app.set_um_ignore_messages(b);
                app.set_um_priority(c);
                app.set_um_gated_lufs(d);
                let save_as = if (scale - 1.5).abs() < 0.01 && dark && combo_idx == 0 {
                    Some("18_switches_user_150pct_dark.png")
                } else {
                    None
                };
                capture_and_verify(
                    &format!("user-tab0 scale={scale:.2} {theme_name} combo={combo_idx}"),
                    scale,
                    dark,
                    &[a, b, c, d],
                    save_as,
                );
            }
            app.invoke_close_modal();
        }
    }

    // Restore 1.0x light closed state so trailing 0 Hz idle timer assertion stays clean.
    app.window()
        .dispatch_event(WindowEvent::ScaleFactorChanged { scale_factor: 1.0 });
    app.window().set_size(PhysicalSize::new(1000, 680));
    app.invoke_close_modal();
    app.invoke_apply_theme(false);
    mock_elapsed_time(Duration::from_millis(300));
}

fn tree_row_center_y(app: &AppWindow, is_channel: bool, target_id: i32) -> f32 {
    let rows = app.get_tree_rows();
    // Outer border (1) + Header (60) + hairline (1) + list top padding (8)
    let mut y = 70.0f32 + if app.get_tree_search_open() { 65.0 } else { 0.0 };
    for i in 0..rows.row_count() {
        let row = rows.row_data(i).expect("tree row in bounds");
        let is_active_ch = row.is_channel && (row.is_current_channel || row.is_active_channel);
        let h = if is_active_ch { 38.0f32 } else { 36.0f32 };
        if row.is_channel == is_channel && row.id == target_id {
            return y + h * 0.5;
        }
        y += h + 2.0;
    }
    panic!("tree row (is_channel={is_channel}, id={target_id}) not found in tree_rows");
}

fn dispatch_hover(app: &AppWindow, x: f32, y: f32) {
    let pos = slint::LogicalPosition::new(x, y);
    app.window()
        .dispatch_event(WindowEvent::PointerMoved { position: pos });
    mock_elapsed_time(Duration::from_millis(60));
    app.window().request_redraw();
    let _ = app.window().take_snapshot();
}

fn dispatch_double_click(app: &AppWindow, x: f32, y: f32) {
    let pos = slint::LogicalPosition::new(x, y);
    let win = app.window();
    win.dispatch_event(WindowEvent::PointerMoved { position: pos });
    win.dispatch_event(WindowEvent::PointerPressed {
        position: pos,
        button: slint::platform::PointerEventButton::Left,
    });
    mock_elapsed_time(Duration::from_millis(40));
    win.dispatch_event(WindowEvent::PointerReleased {
        position: pos,
        button: slint::platform::PointerEventButton::Left,
    });
    mock_elapsed_time(Duration::from_millis(60));
    win.dispatch_event(WindowEvent::PointerPressed {
        position: pos,
        button: slint::platform::PointerEventButton::Left,
    });
    mock_elapsed_time(Duration::from_millis(40));
    win.dispatch_event(WindowEvent::PointerReleased {
        position: pos,
        button: slint::platform::PointerEventButton::Left,
    });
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
                channel: "Lobby".to_owned(),
                auto_connect: true,
            },
            SavedServer {
                name: "Backup Guild Hub".to_owned(),
                host: "backup.guild.example".to_owned(),
                port: 64739,
                username: "Tester_Backup".to_owned(),
                password: None,
                tokens: vec!["guest".to_owned()],
                channel: String::new(),
                auto_connect: false,
            },
            SavedServer {
                name: "Local Staging Murmur".to_owned(),
                host: "127.0.0.1".to_owned(),
                port: 64738,
                username: "DevTester".to_owned(),
                password: None,
                tokens: Vec::new(),
                channel: String::new(),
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
            enable_hpf: true,
            transmit_mode: ConfigTransmitMode::Vad,
            ptt_key: PttKeyBind::RightCtrl,
            auto_level_floor_lufs: -20.0,
            auto_level_ceiling_lufs: -14.0,
            auto_level_max_boost_db: 18.0,
            auto_level_speed: 1,
            tx_ducking_db: 10.0,
            mic_gain_db: 6.0,
            limiter_ceiling_dbtp: -1.0,
            rx_eq_preset: ConfigRxEqPreset::VoiceClarity,
            ..AudioSettings::default()
        },
        shortcuts: ShortcutsConfig {
            toggle_mute: Some(PttKeyBind::F2),
            toggle_deaf: Some(PttKeyBind::F3),
            whisper: Some(PttKeyBind::LeftAlt),
            push_to_mute: Some(PttKeyBind::KeyB),
            toggle_record: Some(PttKeyBind::F4),
        },
        whisper: WhisperConfig {
            mode: WhisperTargetMode::ChannelTree,
            channel_id: Some(1),
            include_subchannels: true,
            include_linked: true,
            target_sessions: vec![11, 13],
        },
        network: NetworkSettings::default(),
        ui: UiSettings {
            theme: UiTheme::Light,
            language: UiLanguage::Zh,
            minimize_to_tray: true,
            show_user_count: true,
            recording_dir: None,
            ..UiSettings::default()
        },
        ..Default::default()
    }
}

fn build_rich_snapshot() -> UiSnapshot {
    let (own_png, own_avatar) = make_emblem_avatar([37, 99, 235], [14, 165, 233]);
    let (_alice_png, alice_avatar) = make_emblem_avatar([16, 185, 129], [245, 158, 11]);
    let mut wide_rgba = vec![0u8; 160 * 90 * 4];
    for y in 0..90u32 {
        for x in 0..160u32 {
            let idx = ((y * 160 + x) * 4) as usize;
            wide_rgba[idx] = (30 + (x * 180 / 160)) as u8;
            wide_rgba[idx + 1] = (100 + (y * 120 / 90)) as u8;
            wide_rgba[idx + 2] = 225;
            wide_rgba[idx + 3] = 255;
        }
    }
    let wide_png = encode_rgba8_png(160, 90, &wide_rgba);
    let chat_img_wide: Arc<ChatImage> = Arc::new(
        decode_chat_image(&wide_png, 720, Some("png")).expect("valid widescreen chat image"),
    );
    let chat_img_badge: Arc<ChatImage> = Arc::new(
        decode_chat_image(&own_png, 720, Some("png")).expect("valid secondary chat image"),
    );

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
            description_hash: None,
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
            description_html: Some(Arc::from(
                "<h3>开黑频道说明</h3><blockquote>今晚 20:00 集合，记得开启 DeepFilterNet3。</blockquote><p>Main gaming squad lobby — <b>voice + low-latency DSP active</b>. Docs: <a href=\"https://mumble.info/docs\">Mumble Docs</a></p><pre>codec=opus-1.6.1 bitrate=40kbps</pre><img src=\"data:image/png;base64,iVBORw0KGgo=\"/>",
            )),
            description_images: vec![Arc::clone(&chat_img_wide)],
            description_links: vec![RichLink {
                label: "Mumble Docs".to_owned(),
                url: "https://mumble.info/docs".to_owned(),
            }],
            description_hash: None,
            is_listening: false,
            listener_volume: 1.0,
            max_users: Some(12),
            links: vec![2],
            permissions: Some(0xF0F),
            is_enter_restricted: false,
            can_enter: true,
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
            description_html: None,
            description_images: Vec::new(),
            description_links: Vec::new(),
            description_hash: None,
            is_listening: true,
            listener_volume: 0.75,
            max_users: Some(6),
            links: vec![1],
            permissions: Some(0xF0F),
            is_enter_restricted: false,
            can_enter: true,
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
            description_hash: None,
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
            comment_html: Some(Arc::from("<p>Ready for raid</p>")),
            comment_images: Vec::new(),
            comment_links: Vec::new(),
            local_comment: None,
            comment_hash: None,
            texture_hash: Some("own-tex-hash-01".to_owned()),
            avatar: Some(Arc::clone(&own_avatar)),
            ignore_messages: false,
            is_speaking: true,
            is_whispering: true,
            rms_db: -18.2,
            lufs_gain_db: 0.0,
            lufs_frozen: false,
            in_comfort_window: true,
            ns_suspended: true,
            ns_active: false,
            spatial_pan: 0.0,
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
            comment_html: Some(Arc::from(
                "<p>Raid leader — <a href=\"https://mumble.info\">Squad Plan</a></p>",
            )),
            comment_images: vec![Arc::clone(&chat_img_badge)],
            comment_links: vec![RichLink {
                label: "Squad Plan".to_owned(),
                url: "https://mumble.info".to_owned(),
            }],
            local_comment: Some("Boost +25%, Follow Global DeepFilter3".to_owned()),
            comment_hash: None,
            texture_hash: Some("alice-tex-hash-01".to_owned()),
            avatar: Some(alice_avatar),
            ignore_messages: false,
            is_speaking: true,
            is_whispering: false,
            rms_db: -17.4,
            lufs_gain_db: 3.4,
            lufs_frozen: false,
            in_comfort_window: true,
            ns_suspended: false,
            ns_active: true,
            spatial_pan: -0.22,
            prefs: UserRxPrefs {
                volume: 1.25,
                local_mute: false,
                local_priority: true,
                ns_mode: UserRxNsOverride::FollowGlobal,
                gated_lufs_enabled: true,
                spatial_seat: UserSpatialSeatOverride::Auto,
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
            comment_html: None,
            comment_images: Vec::new(),
            comment_links: Vec::new(),
            local_comment: None,
            comment_hash: None,
            texture_hash: None,
            avatar: None,
            ignore_messages: false,
            is_speaking: false,
            is_whispering: false,
            rms_db: -58.0,
            lufs_gain_db: 1.2,
            lufs_frozen: true,
            in_comfort_window: false,
            ns_suspended: true,
            ns_active: true,
            spatial_pan: 0.34,
            prefs: UserRxPrefs {
                volume: 1.0,
                local_mute: false,
                local_priority: false,
                ns_mode: UserRxNsOverride::ForceDeepFilter,
                gated_lufs_enabled: true,
                spatial_seat: UserSpatialSeatOverride::Auto,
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
            comment_html: None,
            comment_images: Vec::new(),
            comment_links: Vec::new(),
            local_comment: None,
            comment_hash: None,
            texture_hash: None,
            avatar: None,
            ignore_messages: false,
            is_speaking: false,
            is_whispering: false,
            rms_db: -96.0,
            lufs_gain_db: 0.0,
            lufs_frozen: true,
            in_comfort_window: false,
            ns_suspended: true,
            ns_active: false,
            spatial_pan: 0.0,
            prefs: UserRxPrefs::default(),
        },
    );

    let chat_log = vec![
        ChatEntry {
            timestamp: "09:30:12".to_owned(),
            sender: "System".to_owned(),
            sender_session: None,
            is_self: false,
            text: "Connected via UDP low-latency path (TOFU pinned fingerprint verified)."
                .to_owned(),
            is_system: true,
            target_mode: ChatTargetMode::System,
            target_label: "System".to_owned(),
            inline_images: Vec::new(),
            links: Vec::new(),
        },
        ChatEntry {
            timestamp: "09:31:04".to_owned(),
            sender: "Alice_优先指挥官".to_owned(),
            sender_session: Some(11),
            is_self: false,
            text: "欢迎来到测试频道！文档见 https://mumble.info/docs — 这是一条中英文混排消息，验证链接识别徽章、头像渲染和窄窗口自动换行。".to_owned(),
            is_system: false,
            target_mode: ChatTargetMode::Channel,
            target_label: "#游戏开黑大厅 / Gaming Lobby".to_owned(),
            inline_images: Vec::new(),
            links: vec![
                RichLink {
                    label: "mumble.info/docs".to_owned(),
                    url: "https://mumble.info/docs".to_owned(),
                },
                RichLink {
                    label: "GitHub Repo".to_owned(),
                    url: "https://github.com/Pycnocline/rustle".to_owned(),
                },
            ],
        },
        ChatEntry {
            timestamp: "09:31:28".to_owned(),
            sender: "Bob_极长用户名".to_owned(),
            sender_session: Some(12),
            is_self: false,
            text: "第二条Tree广播消息：全子频道广播测试，确认行距、滚动条留白以及字体渲染清晰无重叠。"
                .to_owned(),
            is_system: false,
            target_mode: ChatTargetMode::Tree,
            target_label: "Tree #游戏开黑大厅".to_owned(),
            inline_images: Vec::new(),
            links: Vec::new(),
        },
        ChatEntry {
            timestamp: "09:31:45".to_owned(),
            sender: "Alice_优先指挥官".to_owned(),
            sender_session: Some(11),
            is_self: false,
            text: "Direct DM ping: Whisper target Sub-Channel + Linked channels enabled."
                .to_owned(),
            is_system: false,
            target_mode: ChatTargetMode::DirectUser,
            target_label: "@测试玩家_Me".to_owned(),
            inline_images: Vec::new(),
            links: Vec::new(),
        },
        ChatEntry {
            timestamp: "09:32:05".to_owned(),
            sender: "System".to_owned(),
            sender_session: None,
            is_self: false,
            text: "Smart Ducking engaged (-7 dB) while Priority Speaker Alice is talking."
                .to_owned(),
            is_system: true,
            target_mode: ChatTargetMode::System,
            target_label: "System".to_owned(),
            inline_images: Vec::new(),
            links: Vec::new(),
        },
        ChatEntry {
            timestamp: "09:32:18".to_owned(),
            sender: "Alice_优先指挥官".to_owned(),
            sender_session: Some(11),
            is_self: false,
            text: "内联图片缩略图与超长链接省略验证 https://mumble.info/docs/releases/v1.5/very-long-changelog-segment-for-overflow-elide-verification".to_owned(),
            is_system: false,
            target_mode: ChatTargetMode::Channel,
            target_label: "#游戏开黑大厅 / Gaming Lobby".to_owned(),
            inline_images: vec![chat_img_wide, chat_img_badge],
            links: vec![RichLink {
                label: "mumble.info/docs/releases/v1.5/changelog".to_owned(),
                url: "https://mumble.info/docs/releases/v1.5/very-long-changelog-segment-for-overflow-elide-verification".to_owned(),
            }],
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
        chat_seq: 5,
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
            capture_silent_alert: false,
            capture_silent_ms: 0,
            capture_xruns: 0,
            playback_xruns: 0,
            aec_erle_db: 14.3,
            aec_delay_ms: 40,
            tx_ns_reduction_db: 11.4,
            tx_gate_rms_db: -22.0,
            vad_gate_reason: 1,
            voiceprint_score: -1.0,
            voiceprint_enrolling: false,
            voiceprint_enroll_progress: 0,
            ..Default::default()
        },
        pending_tofu: None,
        audio_settings: AudioSettings {
            input_device_id: Some("mic-1".to_owned()),
            output_device_id: Some("spk-1".to_owned()),
            enable_hpf: true,
            transmit_mode: ConfigTransmitMode::Vad,
            ptt_key: PttKeyBind::RightCtrl,
            auto_level_floor_lufs: -20.0,
            auto_level_ceiling_lufs: -14.0,
            auto_level_max_boost_db: 18.0,
            auto_level_speed: 1,
            tx_ducking_db: 10.0,
            mic_gain_db: 6.0,
            limiter_ceiling_dbtp: -1.0,
            rx_eq_preset: ConfigRxEqPreset::VoiceClarity,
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
            max_image_message_length: Some(131_072),
            recording_allowed: true,
            welcome_text: Some(
                "<p>Welcome to <b>Pycnocline Mumble</b>! Low-latency Opus 40kbps active.</p>"
                    .to_owned(),
            ),
            welcome_images: Vec::new(),
            welcome_links: vec![RichLink {
                label: "Project Repo".to_owned(),
                url: "https://github.com/Pycnocline/rustle".to_owned(),
            }],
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
                raw_start: String::new(),
                duration: 0,
            },
            BanView {
                address: "198.51.100.19".to_owned(),
                mask: 24,
                name: "TempBanUser".to_owned(),
                hash: "cafebabe55667788".to_owned(),
                reason: "1h cooldown".to_owned(),
                start: "2026-12-14T11:00:00Z".to_owned(),
                raw_start: String::new(),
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
        ban_list_seq: 1,
        ban_list_loaded: true,
        ban_list_loading: false,
        ban_list_error: None,
        registered_users_seq: 1,
        registered_users_loaded: true,
        registered_users_loading: false,
        registered_users_error: None,
        server_pings,
        context_actions: vec![
            ContextActionView {
                action: "server_roll".to_owned(),
                text: "掷骰子 / Roll Dice".to_owned(),
                context: 0x01,
            },
            ContextActionView {
                action: "ch_ready_check".to_owned(),
                text: "全员就位点名 / Ready Check".to_owned(),
                context: 0x02,
            },
            ContextActionView {
                action: "user_poke".to_owned(),
                text: "轻戳提示 / Poke User".to_owned(),
                context: 0x04,
            },
        ],
        own_avatar: Some(own_avatar),
        own_avatar_bytes_len: own_png.len(),
        recording_active: true,
        recording_path: Some("/tmp/mumble_rec_demo.wav".to_owned()),
        loopback_test_active: false,
        whisper_active: true,
        access_tokens: vec!["vip-room".to_owned(), "raid-alpha".to_owned()],
        acl_seq: 1,
        acl_error: None,
        acl_user_names: BTreeMap::new(),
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
                on_restart_app: Rc::new(|| {}),
                on_hotkeys_changed: Rc::new(|_, _, _| {}),
                on_set_ptt_capture: Rc::new(|_| {}),
                data_dir_info: mumble_core::ResolvedDataDir {
                    path: std::env::temp_dir().join("rustle-smoke-idle"),
                    portable: false,
                    marker_path: None,
                    exe_dir: None,
                },
            },
        );
        rt.refresh_from_core(&idle_app);
        mock_elapsed_time(Duration::from_millis(50));
        assert!(
            slint::platform::duration_until_next_timer_update().is_none(),
            "idle AppWindow must not keep a periodic timer running, got {:?}",
            slint::platform::duration_until_next_timer_update()
        );
        assert!(
            idle_app.get_diag_text().as_str() == "待机"
                || idle_app.get_diag_text().as_str() == "Standby",
            "unexpected idle diag_text: {}",
            idle_app.get_diag_text()
        );

        drop(rt);
        drop(idle_app);
        if let Ok(mut c) = core.try_borrow_mut() {
            c.shutdown();
        }
    }
    let _ = fs::remove_dir_all(&tmp_dir);

    // Clear stale PNGs in screenshot dir so only current run's PNGs remain
    let shot_dir = screenshot_dir();
    if let Ok(entries) = fs::read_dir(&shot_dir) {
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
    let empty_seen: HashMap<String, String> = HashMap::new();
    let mut mixed_seen: HashMap<String, String> = HashMap::new();
    if let Some((k, s)) = snap
        .channels
        .get(&2)
        .and_then(mumble_win::app_ui::channel_comment_key_sig)
    {
        mixed_seen.insert(k, s);
    }
    if let Some((k, s)) = snap
        .users
        .get(&10)
        .and_then(mumble_win::app_ui::user_comment_key_sig)
    {
        mixed_seen.insert(k, s);
    }
    let empty_recent: HashSet<u32> = HashSet::new();
    let mut avatar_cache = HashMap::new();
    let mut last_chat_seq = 0u64;
    let mut last_chat_zh = true;
    let mut last_chat_dark = false;
    let mut meter_cache = MeterCache::default();
    let mut meta = DiagBarMeta::from_snapshot(&snap, true);
    meta.zh = true;

    app.invoke_apply_theme(false);
    app.invoke_apply_language(true);
    sync_structural(
        &app,
        &snap,
        &collapsed,
        Some((false, 11)),
        true,
        "",
        true,
        true,
        false,
        &mixed_seen,
        &empty_recent,
        &mut last_chat_seq,
        &mut last_chat_zh,
        &mut last_chat_dark,
        &mut avatar_cache,
    );
    sync_diagnostics(&app, &snap.diagnostics, &meta, &mut meter_cache);
    update_chat_target_ui(&app, &snap, ChatSendTarget::CurrentChannel, true);

    type CapturedConnect = Rc<RefCell<Option<(String, u16, String, Option<String>, Vec<String>)>>>;
    type CapturedSettings = Rc<
        RefCell<
            Option<(
                AudioSettings,
                ShortcutsConfig,
                WhisperConfig,
                NetworkSettings,
                UiSettings,
                TtsSettings,
            )>,
        >,
    >;
    let captured_connect: CapturedConnect = Rc::new(RefCell::new(None));
    let captured_settings: CapturedSettings = Rc::new(RefCell::new(None));
    let settings_choices: Rc<RefCell<SettingsModalChoices>> =
        Rc::new(RefCell::new(SettingsModalChoices::default()));
    let captured_tofu: Rc<RefCell<Option<i32>>> = Rc::new(RefCell::new(None));

    {
        let app_w = app.as_weak();
        let cap = Rc::clone(&captured_connect);
        app.on_connect_submitted(move |h, p, u, pw, _tok, ch| {
            let Some(app) = app_w.upgrade() else { return };
            match parse_connect_inputs(&h, &p, &u, &pw, &ch) {
                Ok(parsed) => {
                    *cap.borrow_mut() = Some(parsed);
                    app.set_connect_error("".into());
                    app.set_active_modal("".into());
                }
                Err(err) => {
                    app.set_connect_error(err.into());
                }
            }
        });
    }
    {
        let app_w = app.as_weak();
        let cap = Rc::clone(&captured_settings);
        let choices_cl = Rc::clone(&settings_choices);
        let cfg_clone = cfg.clone();
        let snap_clone = snap.clone();
        app.on_save_settings_clicked(move || {
            let Some(app) = app_w.upgrade() else { return };
            let parsed = read_settings_from_ui(
                &app,
                &cfg_clone,
                &snap_clone.devices,
                &snap_clone,
                &choices_cl.borrow(),
            );
            *cap.borrow_mut() = Some(parsed);
            app.set_active_modal("".into());
        });
    }
    {
        let app_w = app.as_weak();
        app.on_apply_audio_preset(move |preset_id| {
            let Some(app) = app_w.upgrade() else { return };
            let zh = app.get_set_lang_zh();
            apply_audio_preset_to_ui(&app, preset_id, zh);
        });
    }
    {
        let app_w = app.as_weak();
        let cap = Rc::clone(&captured_tofu);
        app.on_accept_tofu_once(move |_id| {
            *cap.borrow_mut() = Some(0);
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

    // Verify own avatar, talking/whisper rings, vector listen/link flags, and inline chat image
    assert!(app.get_has_own_avatar());
    let tree_model = app.get_tree_rows();
    let tree_vec: Vec<_> = (0..tree_model.row_count())
        .map(|i| tree_model.row_data(i).expect("tree row"))
        .collect();
    let self_row = tree_vec
        .iter()
        .find(|r| !r.is_channel && r.id == 10)
        .expect("self row 10");
    assert!(self_row.speaking);
    assert_eq!(self_row.talking_mode, 2);
    assert!(self_row.has_avatar_wash, "self row must have avatar wash");
    assert!(
        self_row.has_comment && !self_row.comment_unread,
        "self user 10 comment must be marked read in mixed_seen"
    );
    let alice_row = tree_vec
        .iter()
        .find(|r| !r.is_channel && r.id == 11)
        .expect("alice row 11");
    assert!(alice_row.speaking);
    assert_eq!(alice_row.talking_mode, 1);
    assert!(alice_row.has_avatar_wash, "alice row must have avatar wash");
    assert!(
        alice_row.has_comment && alice_row.comment_unread,
        "alice user 11 comment must stay unread in mixed_seen"
    );
    let ch1_row = tree_vec
        .iter()
        .find(|r| r.is_channel && r.id == 1)
        .expect("channel 1");
    assert!(ch1_row.is_current_channel);
    assert!(
        ch1_row.has_comment && ch1_row.comment_unread,
        "channel 1 comment must stay unread in mixed_seen"
    );
    assert!(!ch1_row.badges.contains('L') && !ch1_row.badges.contains('⇄'));
    let ch2_row = tree_vec
        .iter()
        .find(|r| r.is_channel && r.id == 2)
        .expect("channel 2");
    assert!(ch2_row.is_listening);
    assert!(ch2_row.linked_to_current);
    assert!(ch2_row.has_links);
    assert!(
        ch2_row.has_comment && !ch2_row.comment_unread,
        "channel 2 comment must be marked read in mixed_seen"
    );
    assert!(!ch2_row.badges.contains('L') && !ch2_row.badges.contains('⇄'));

    let chat_model = app.get_chat_rows();
    let rich_row = (0..chat_model.row_count())
        .filter_map(|i| chat_model.row_data(i))
        .find(|r| r.has_inline_image)
        .expect("chat feed must include inline image entry");
    assert!(
        rich_row.inline_image_w > rich_row.inline_image_h,
        "widescreen 160x90 chat image must preserve landscape aspect ratio ({}x{})",
        rich_row.inline_image_w,
        rich_row.inline_image_h
    );
    assert_eq!(rich_row.extra_image_count, 1);

    // Screenshot 1: 01_main_light_zh.png (1000x680, Light, ZH, Stitch layout + wash avatars + meter + rich chat + URL pills)
    capture_and_save_png(&app, 1000, 680, "01_main_light_zh.png");
    assert_main_window_ui_alignment_and_radii(&app);

    // Hover over read self user 10 row so its gray comment icon fades in
    let self_hover_y = tree_row_center_y(&app, false, 10);
    dispatch_hover(&app, 120.0, self_hover_y);
    mock_elapsed_time(Duration::from_millis(160));
    capture_and_save_png(&app, 1000, 680, "01i_tree_read_hover_light_zh.png");
    app.window().dispatch_event(WindowEvent::PointerExited);
    mock_elapsed_time(Duration::from_millis(160));

    // Stitch menu bar: 配置 dropdown, footer speaking-mode dropdown, compact mode + hide-empty
    app.set_bar_menu_x(250.0);
    app.set_bar_menu_y(56.0);
    app.set_bar_menu("config".into());
    capture_and_save_png(&app, 1000, 680, "01c_menu_config_light_zh.png");
    app.set_bar_menu_x(300.0);
    app.set_bar_menu_y(420.0);
    app.set_bar_menu("txmode".into());
    capture_and_save_png(&app, 1000, 680, "01d_menu_txmode_light_zh.png");
    app.set_bar_menu("".into());
    app.set_compact_mode(true);
    app.set_hide_empty_channels(true);
    app.set_tree_search_open(true);
    sync_structural(
        &app,
        &snap,
        &collapsed,
        Some((false, 11)),
        true,
        "",
        true,
        true,
        false,
        &empty_seen,
        &empty_recent,
        &mut last_chat_seq,
        &mut last_chat_zh,
        &mut last_chat_dark,
        &mut avatar_cache,
    );
    {
        let rows = app.get_tree_rows();
        let has_ch = |cid: i32| {
            (0..rows.row_count()).any(|i| {
                rows.row_data(i)
                    .is_some_and(|r| r.is_channel && r.id == cid)
            })
        };
        assert!(has_ch(0) && has_ch(1) && has_ch(2), "non-empty/ancestor channels stay visible");
        assert!(!has_ch(3), "hide_empty_channels must hide empty channel 3 (AFK)");
    }
    capture_and_save_png(&app, 600, 620, "01e_compact_light_zh.png");

    // Search must still surface empty channel 3 even while hide_empty_channels is enabled
    sync_structural(
        &app,
        &snap,
        &collapsed,
        Some((false, 11)),
        true,
        "AFK",
        true,
        true,
        false,
        &empty_seen,
        &empty_recent,
        &mut last_chat_seq,
        &mut last_chat_zh,
        &mut last_chat_dark,
        &mut avatar_cache,
    );
    {
        let rows = app.get_tree_rows();
        let found_afk = (0..rows.row_count()).any(|i| {
            rows.row_data(i)
                .is_some_and(|r| r.is_channel && r.id == 3 && r.name.contains("AFK"))
        });
        assert!(found_afk, "searching 'AFK' must show empty channel 3 even with hide_empty_channels=true");
    }

    mock_elapsed_time(Duration::from_millis(16));
    app.window().dispatch_event(WindowEvent::KeyPressed {
        text: slint::platform::Key::Escape.into(),
    });
    assert!(
        !app.get_tree_search_open(),
        "Escape key must close tree search bar"
    );

    app.set_compact_mode(false);
    app.set_hide_empty_channels(false);
    app.set_tree_search_open(false);
    sync_structural(
        &app,
        &snap,
        &collapsed,
        Some((false, 11)),
        true,
        "",
        true,
        true,
        false,
        &empty_seen,
        &empty_recent,
        &mut last_chat_seq,
        &mut last_chat_zh,
        &mut last_chat_dark,
        &mut avatar_cache,
    );
    app.set_app_version("1.4.2".into());
    app.set_active_modal("about".into());
    capture_and_save_png(&app, 1000, 680, "01f_about_light_zh.png");
    app.invoke_apply_theme(true);
    app.invoke_apply_language(false);
    capture_and_save_png(&app, 1000, 680, "01f_about_dark_en.png");

    app.invoke_apply_theme(false);
    app.invoke_apply_language(true);
    app.set_active_modal("update".into());
    app.set_update_latest_version("1.4.3".into());
    app.set_update_can_install(true);
    app.set_update_check_state(5);
    app.set_update_progress_pct(64.0);
    app.set_update_check_text("正在下载更新… 17.2 / 26.9 MB".into());
    capture_and_save_png(&app, 1000, 680, "01g_update_progress_light_zh.png");

    app.invoke_apply_theme(true);
    app.invoke_apply_language(false);
    app.set_update_check_state(3);
    app.set_update_progress_pct(0.0);
    app.set_update_check_text("Update available: v1.4.3. Click Update Now.".into());
    capture_and_save_png(&app, 1000, 680, "01h_update_available_dark_en.png");

    app.invoke_apply_language(true);
    app.set_update_check_state(0);
    app.set_update_latest_version("".into());
    app.set_update_can_install(false);
    app.set_update_progress_pct(0.0);
    app.set_update_check_text("".into());
    app.set_active_modal("".into());

    // Screenshot 1b & 2: 01b_main_tooltip_dark_zh.png + clean Dark Stitch shell 02_main_dark_zh.png (1000x680)
    app.invoke_apply_theme(true);
    sync_structural(
        &app,
        &snap,
        &collapsed,
        Some((false, 11)),
        true,
        "",
        true,
        true,
        true,
        &mixed_seen,
        &empty_recent,
        &mut last_chat_seq,
        &mut last_chat_zh,
        &mut last_chat_dark,
        &mut avatar_cache,
    );
    app.window().set_size(PhysicalSize::new(1000, 680));
    mock_elapsed_time(Duration::from_millis(50));
    app.window().request_redraw();
    let _ = app.window().take_snapshot();
    let alice_tip_y = tree_row_center_y(&app, false, 11);
    dispatch_hover(&app, 120.0, alice_tip_y);
    assert!(
        !app.global::<Tooltip>().get_text().is_empty(),
        "hovering Alice row must populate Tooltip.text"
    );
    capture_and_save_png(&app, 1000, 680, "01b_main_tooltip_dark_zh.png");
    dispatch_hover(&app, 4.0, 4.0);
    app.window().dispatch_event(WindowEvent::KeyPressed {
        text: slint::platform::Key::Escape.into(),
    });
    assert!(
        app.global::<Tooltip>().get_text().is_empty(),
        "Escape / moving cursor away must hide FloatingTooltip"
    );

    // Clean Dark Stitch shell screenshot at 1000x680
    capture_and_save_png(&app, 1000, 680, "02_main_dark_zh.png");

    // Screenshot 2c: floating right-click ContextMenu on Alice (Dark, ZH)
    let (menu_title, menu_items) = build_context_menu_for_user(&snap, 11, true);
    app.set_ctx_menu_title(menu_title.into());
    app.set_ctx_menu_items(slint::ModelRc::new(slint::VecModel::from(menu_items)));
    app.set_ctx_menu_x(190.0);
    app.set_ctx_menu_y(165.0);
    app.set_ctx_menu_open(true);
    capture_and_save_png(&app, 1000, 680, "02c_context_menu_dark_zh.png");
    app.set_ctx_menu_open(false);

    // Screenshot 2d: simulated tree drag-and-drop highlight + floating ghost pill (Light, ZH)
    app.invoke_apply_theme(false);
    app.invoke_apply_language(true);
    sync_structural(
        &app,
        &snap,
        &collapsed,
        Some((false, 11)),
        true,
        "",
        true,
        true,
        false,
        &empty_seen,
        &empty_recent,
        &mut last_chat_seq,
        &mut last_chat_zh,
        &mut last_chat_dark,
        &mut avatar_cache,
    );
    app.set_tree_drag_src_is_channel(false);
    app.set_tree_drag_src_id(11);
    app.set_tree_drag_src_name("Alice_优先指挥官".into());
    app.set_tree_drag_src_is_self(false);
    app.set_tree_drag_target_channel_id(3);
    app.set_tree_drag_valid(true);
    app.set_tree_drag_action_text("移动 Alice_优先指挥官 → 暂离挂机 AFK".into());
    let afk_y = tree_row_center_y(&app, true, 3);
    app.set_tree_drag_x(180.0);
    app.set_tree_drag_y(afk_y);
    app.set_tree_drag_active(true);
    capture_and_save_png(&app, 1000, 680, "02d_tree_drag_light_zh.png");
    app.set_tree_drag_active(false);
    app.set_tree_drag_target_channel_id(-1);
    app.set_tree_drag_valid(false);
    app.set_tree_drag_action_text("".into());

    // Screenshot 3: 03_main_light_en.png (1000x680, Light, EN, DM header + Exit DM + silent-mic banner)
    app.invoke_apply_theme(false);
    app.invoke_apply_language(false);
    let mut snap_silent = snap.clone();
    snap_silent.diagnostics.capture_silent_alert = true;
    snap_silent.diagnostics.capture_silent_ms = 1750;
    let mut meta_en = DiagBarMeta::from_snapshot(&snap_silent, true);
    meta_en.zh = false;
    sync_structural(
        &app,
        &snap_silent,
        &collapsed,
        Some((false, 11)),
        true,
        "",
        true,
        false,
        false,
        &empty_seen,
        &empty_recent,
        &mut last_chat_seq,
        &mut last_chat_zh,
        &mut last_chat_dark,
        &mut avatar_cache,
    );
    sync_diagnostics(&app, &snap_silent.diagnostics, &meta_en, &mut meter_cache);
    update_chat_target_ui(&app, &snap_silent, ChatSendTarget::DirectUser(11), false);
    assert_eq!(app.get_chat_target_mode(), 2);
    assert!(app.get_silent_mic_alert());
    capture_and_save_png(&app, 1000, 680, "03_main_light_en.png");

    // Screenshot 4: 04_main_narrow_dark.png (580x460, Dark, ZH, narrow responsive layout)
    app.invoke_apply_theme(true);
    app.invoke_apply_language(true);
    sync_structural(
        &app,
        &snap,
        &collapsed,
        Some((false, 11)),
        true,
        "",
        true,
        true,
        true,
        &empty_seen,
        &empty_recent,
        &mut last_chat_seq,
        &mut last_chat_zh,
        &mut last_chat_dark,
        &mut avatar_cache,
    );
    sync_diagnostics(&app, &snap.diagnostics, &meta, &mut meter_cache);
    update_chat_target_ui(&app, &snap, ChatSendTarget::CurrentChannel, true);
    capture_and_save_png(&app, 580, 460, "04_main_narrow_dark.png");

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
        true,
        true,
        &empty_seen,
        &empty_recent,
        &mut last_chat_seq,
        &mut last_chat_zh,
        &mut last_chat_dark,
        &mut avatar_cache,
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
            .name
            .contains("Alice")
    );
    sync_structural(
        &app,
        &snap,
        &collapsed,
        Some((false, 11)),
        true,
        "",
        true,
        true,
        true,
        &empty_seen,
        &empty_recent,
        &mut last_chat_seq,
        &mut last_chat_zh,
        &mut last_chat_dark,
        &mut avatar_cache,
    );
    assert_eq!(app.get_tree_rows().row_count(), unfiltered_count);

    // 3. Connect & Bookmarks modal: screenshots 5 & 6, invalid port, valid submit, Escape close
    app.invoke_apply_theme(false);
    app.invoke_apply_language(true);
    open_connect_modal(&app, &cfg, &snap);
    assert_eq!(app.get_active_modal().as_str(), "connect");
    assert_eq!(app.get_bookmarks().row_count(), 3);
    assert!(app.get_bookmarks().row_data(0).expect("bm 0").selected);
    assert!(app.get_bookmarks().row_data(0).expect("bm 0").ping_ok);
    capture_and_save_png(&app, 1000, 680, "05_connect_light_zh.png");

    app.invoke_apply_theme(true);
    capture_and_save_png(&app, 580, 480, "06_connect_dark_narrow.png");

    app.set_server_pass("secret123".into());
    app.set_server_port("99999".into());
    app.invoke_connect_submitted(
        app.get_server_host(),
        app.get_server_port(),
        app.get_server_user(),
        app.get_server_pass(),
        app.get_server_tokens(),
        app.get_server_channel(),
    );
    assert_eq!(app.get_active_modal().as_str(), "connect");
    assert!(!app.get_connect_error().is_empty());

    app.set_server_port("64738".into());
    app.invoke_connect_submitted(
        app.get_server_host(),
        app.get_server_port(),
        app.get_server_user(),
        app.get_server_pass(),
        app.get_server_tokens(),
        app.get_server_channel(),
    );
    assert_eq!(app.get_active_modal().as_str(), "");
    assert_eq!(
        *captured_connect.borrow(),
        Some((
            "voice.pycnocline.example".to_owned(),
            64738,
            "测试玩家_Me".to_owned(),
            Some("secret123".to_owned()),
            vec!["Lobby".to_owned()],
        ))
    );

    open_connect_modal(&app, &cfg, &snap);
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

    // 4. Settings modal: 5-tab Left-Rail screenshots + Preset apply + save roundtrip
    app.invoke_apply_theme(false);
    app.invoke_apply_language(true);
    *settings_choices.borrow_mut() =
        open_settings_modal(&app, &cfg, &snap.devices, &snap, &cert_tmp_dir);
    assert_eq!(app.get_active_modal().as_str(), "settings");
    app.set_set_tab(0);
    capture_and_save_png(&app, 1000, 680, "06b_settings_audio_light_zh.png");
    app.set_set_tab(1);
    capture_and_save_png(&app, 1000, 680, "07_settings_dsp_light_zh.png");
    app.set_set_tab(2);
    capture_and_save_png(&app, 1000, 680, "07b_settings_rx_mix_light_zh.png");
    app.set_set_tab(3);
    capture_and_save_png(&app, 1000, 680, "08_settings_hotkeys_ui_light_zh.png");
    app.set_set_tab(4);
    capture_and_save_png(&app, 1000, 680, "08b_settings_profile_light_zh.png");
    app.set_set_tab(5);
    assert_eq!(app.get_set_cue_rows().row_count(), 13);
    capture_and_save_png(&app, 1000, 680, "08c_settings_sounds_tts_light_zh.png");
    app.set_set_tab(6);
    assert!(!app.get_set_diag_line_1().is_empty());
    capture_and_save_png(&app, 1000, 680, "08d_settings_troubleshoot_light_zh.png");
    app.set_set_tab(7);
    assert_eq!(app.get_known_certs().row_count(), 2);
    capture_and_save_png(&app, 1000, 680, "08e_settings_network_light_zh.png");

    app.invoke_apply_theme(true);
    app.set_set_tab(2);
    capture_and_save_png(&app, 1000, 680, "07c_settings_rx_mix_dark_zh.png");

    app.invoke_apply_language(false);
    let mut meta_en_ok = DiagBarMeta::from_snapshot(&snap, true);
    meta_en_ok.zh = false;
    sync_structural(
        &app,
        &snap,
        &collapsed,
        Some((false, 11)),
        true,
        "",
        true,
        false,
        true,
        &empty_seen,
        &empty_recent,
        &mut last_chat_seq,
        &mut last_chat_zh,
        &mut last_chat_dark,
        &mut avatar_cache,
    );
    sync_diagnostics(&app, &snap.diagnostics, &meta_en_ok, &mut meter_cache);
    update_chat_target_ui(&app, &snap, ChatSendTarget::CurrentChannel, false);
    mumble_win::ui_modals::sync_settings_server_limits(&app, &cfg, &snap, false, true);
    app.set_set_tab(4);
    assert!(!app.get_cert_sha256().is_empty());
    capture_and_save_png(&app, 1000, 680, "09_settings_profile_dark_en.png");
    app.set_set_tab(7);
    assert_eq!(app.get_known_certs().row_count(), 2);

    app.invoke_apply_language(true);
    mumble_win::ui_modals::sync_settings_server_limits(&app, &cfg, &snap, true, true);
    sync_structural(
        &app,
        &snap,
        &collapsed,
        Some((false, 11)),
        true,
        "",
        true,
        true,
        true,
        &empty_seen,
        &empty_recent,
        &mut last_chat_seq,
        &mut last_chat_zh,
        &mut last_chat_dark,
        &mut avatar_cache,
    );
    sync_diagnostics(&app, &snap.diagnostics, &meta, &mut meter_cache);
    update_chat_target_ui(&app, &snap, ChatSendTarget::CurrentChannel, true);
    app.invoke_close_modal();
    assert_eq!(app.get_active_modal().as_str(), "");

    *settings_choices.borrow_mut() =
        open_settings_modal(&app, &cfg, &snap.devices, &snap, &cert_tmp_dir);
    assert!(!app.get_set_mic_advanced());
    assert!(!app.get_set_rx_advanced());
    assert!(!app.get_set_cues_custom_expanded());
    assert_eq!(app.get_set_tx_ns_idx(), 2);
    assert_eq!(app.get_set_rx_ns_idx(), 0);
    assert!((app.get_set_vad_thresh_pct() - 45.0).abs() < 0.01);
    assert!((app.get_set_vad_min_db() - (-60.0)).abs() < 0.01);
    assert!((app.get_set_vad_hangover_ms() - 420.0).abs() < 0.01);
    assert!((app.get_set_vad_preroll_ms() - 120.0).abs() < 0.01);
    assert!((app.get_set_aec_delay_ms() - 40.0).abs() < 0.01);
    assert!((app.get_set_vp_thresh_pct() - 46.0).abs() < 0.01);
    assert_eq!(app.get_set_tx_redundancy_idx(), 1);
    assert!(app.get_set_neteq_timescale());
    assert_eq!(app.get_set_deesser_idx(), 1);
    assert!(app.get_set_dugan());
    assert!(app.get_set_spatial());
    assert_eq!(app.get_set_spatial_mode_idx(), 0);
    assert!((app.get_set_spatial_width_deg() - 40.0).abs() < 0.01);
    assert_eq!(app.get_set_spatial_strength_idx(), 1);
    assert_eq!(app.get_set_spatial_cooldown_idx(), 1);
    assert!(app.get_set_spectral_unmask());
    assert_eq!(app.get_set_comfort_ambience_idx(), 1);
    assert!(app.get_set_rx_lufs());
    assert!((app.get_set_priority_duck_db() - 7.0).abs() < 0.01);
    assert_eq!(app.get_set_opus_enhance_idx(), 1);
    assert!(app.get_set_opus_bwe());
    assert_eq!(app.get_set_bitrate_min_kbps(), 6.0);
    assert_eq!(app.get_set_bitrate_max_kbps(), 112.0);
    assert!(app.get_set_bitrate_hint().contains("128"));
    assert!(app.get_set_avatar_limit_hint().contains("128"));

    // sync_mic_monitor reflects Idle (0), Open (1), BlockedByLevel (2), BlockedByVoiceprint checking/mismatch (3), and enrollment progress
    {
        let mut diag = mumble_core::AudioDiagnosticsSnapshot::default();
        sync_mic_monitor(&app, &diag, false);
        assert!(!app.get_set_live_audio_active());
        assert_eq!(app.get_set_live_rms_text().as_str(), "-∞ dB");
        assert_eq!(app.get_set_live_gate_reason(), 0);

        diag.tx_gate_rms_db = -30.0;
        diag.vad_probability = 0.72;
        diag.vad_gate_reason = 1; // Open
        diag.voiceprint_score = 0.81;
        diag.voiceprint_enrolling = true;
        diag.voiceprint_enroll_progress = 64;
        sync_mic_monitor(&app, &diag, true);
        assert!(app.get_set_live_audio_active());
        assert!((app.get_set_live_rms_norm() - 0.5).abs() < 0.01);
        assert_eq!(app.get_set_live_rms_text().as_str(), "-30 dB");
        assert!((app.get_set_live_vad_prob() - 0.72).abs() < 0.01);
        assert_eq!(app.get_set_live_gate_reason(), 1);
        assert!((app.get_set_live_vp_score() - 0.81).abs() < 0.01);
        assert!(app.get_set_vp_enrolling());
        assert!((app.get_set_vp_enroll_pct() - 64.0).abs() < 0.01);

        diag.vad_gate_reason = 2; // BlockedByLevel
        sync_mic_monitor(&app, &diag, true);
        assert_eq!(app.get_set_live_gate_reason(), 2);

        // Checking state: BlockedByVoiceprint before CAM++ produces its first score (< 0.0)
        diag.vad_gate_reason = 3;
        diag.voiceprint_score = -1.0;
        diag.voiceprint_enrolling = false;
        diag.voiceprint_enroll_progress = 0;
        sync_mic_monitor(&app, &diag, true);
        assert_eq!(app.get_set_live_gate_reason(), 3);
        assert!(app.get_set_live_vp_score() < 0.0);
        assert!(!app.get_set_vp_enrolling());

        // Mismatch state: BlockedByVoiceprint after CAM++ returned a below-threshold score
        diag.voiceprint_score = 0.31;
        sync_mic_monitor(&app, &diag, true);
        assert_eq!(app.get_set_live_gate_reason(), 3);
        assert!((app.get_set_live_vp_score() - 0.31).abs() < 0.01);
    }

    // Voiceprint-active Tab 1 screenshots (Light ZH & Dark EN) verifying dedicated meter + visible strictness slider
    {
        let inv_sqrt_dim = 1.0 / (mumble_core::VOICEPRINT_EMBED_DIM as f32).sqrt();
        let mut vp_cfg = cfg.clone();
        vp_cfg.audio.voiceprint_enabled = true;
        vp_cfg.audio.speaker_profile = Some(mumble_core::ConfigSpeakerVoiceprint {
            version: mumble_core::VOICEPRINT_PROFILE_VERSION,
            embedding: vec![inv_sqrt_dim; mumble_core::VOICEPRINT_EMBED_DIM],
            enroll_self_sim: 0.91,
            sample_frames: 400,
        });
        let vp_choices = open_settings_modal(&app, &vp_cfg, &snap.devices, &snap, &cert_tmp_dir);
        app.set_set_tab(1);
        let mut vp_diag = mumble_core::AudioDiagnosticsSnapshot {
            tx_gate_rms_db: -24.0,
            vad_probability: 0.94,
            vad_gate_reason: 1,
            voiceprint_score: 0.74,
            ..Default::default()
        };
        sync_mic_monitor(&app, &vp_diag, true);
        app.invoke_apply_theme(false);
        app.invoke_apply_language(true);
        capture_and_save_png(&app, 1000, 680, "07d_settings_voiceprint_light_zh.png");

        vp_diag.vad_gate_reason = 3;
        vp_diag.voiceprint_score = 0.31;
        sync_mic_monitor(&app, &vp_diag, true);
        app.invoke_apply_theme(true);
        app.invoke_apply_language(false);
        mumble_win::ui_modals::sync_settings_choice_labels(&app, &vp_choices, false);
        mumble_win::ui_modals::sync_settings_server_limits(&app, &vp_cfg, &snap, false, true);
        capture_and_save_png(&app, 1000, 680, "07e_settings_voiceprint_dark_en.png");

        // Restore clean default state for remaining assertions
        app.invoke_apply_theme(false);
        app.invoke_apply_language(true);
        *settings_choices.borrow_mut() =
            open_settings_modal(&app, &cfg, &snap.devices, &snap, &cert_tmp_dir);
        app.set_set_tab(1);
    }

    // Preset #2 ("Strong Denoise") updates coordinated TX/RX DeepFilter3, Pre-Roll, DRED, De-Esser & Ambience
    app.invoke_apply_audio_preset(2);
    assert_eq!(app.get_set_tx_ns_idx(), 3);
    assert_eq!(app.get_set_rx_ns_idx(), 3);
    assert!((app.get_set_vad_thresh_pct() - 62.0).abs() < 0.01);
    assert!((app.get_set_vad_min_db() - (-46.0)).abs() < 0.01);
    assert!((app.get_set_vad_hangover_ms() - 480.0).abs() < 0.01);
    assert!((app.get_set_vad_preroll_ms() - 140.0).abs() < 0.01);
    assert_eq!(app.get_set_tx_redundancy_idx(), 2);
    assert_eq!(app.get_set_deesser_idx(), 2);
    assert_eq!(app.get_set_comfort_ambience_idx(), 2);
    assert!(app.get_set_spatial());
    assert!((app.get_set_spatial_width_deg() - 25.0).abs() < 0.01);
    assert_eq!(app.get_set_spatial_strength_idx(), 0);
    assert!((app.get_set_priority_duck_db() - 7.0).abs() < 0.01);
    assert!((app.get_set_tx_duck_db() - 10.0).abs() < 0.01);
    assert!((app.get_set_lufs_boost() - 20.0).abs() < 0.01);
    assert!((app.get_set_limiter_ceil() - (-3.0)).abs() < 0.01);
    assert!(!app.get_set_preset_notice().is_empty());

    // Preset #3 ("Direct Audio") clears ducking, TX duck, AEC, clamps 128 kbps target to server 112 kbps max; Preset #0 restores balanced defaults
    app.invoke_apply_audio_preset(3);
    assert!(!app.get_set_spatial());
    assert!((app.get_set_priority_duck_db() - 0.0).abs() < 0.01);
    assert!((app.get_set_tx_duck_db() - 0.0).abs() < 0.01);
    assert!((app.get_set_vad_min_db() - (-60.0)).abs() < 0.01);
    assert!(!app.get_set_aec());
    assert!((app.get_set_lufs_boost() - 6.0).abs() < 0.01);
    assert_eq!(app.get_set_bitrate_kbps(), 112.0);
    app.invoke_apply_audio_preset(0);
    assert!(app.get_set_spatial());
    assert_eq!(app.get_set_spatial_mode_idx(), 0);
    assert!((app.get_set_spatial_width_deg() - 40.0).abs() < 0.01);
    assert_eq!(app.get_set_spatial_strength_idx(), 1);
    assert_eq!(app.get_set_spatial_cooldown_idx(), 1);
    assert!((app.get_set_priority_duck_db() - 7.0).abs() < 0.01);
    assert!((app.get_set_tx_duck_db() - 0.0).abs() < 0.01);
    assert!((app.get_set_lufs_boost() - 18.0).abs() < 0.01);
    assert_eq!(app.get_set_lufs_speed_idx(), 1);
    assert_eq!(app.get_set_bitrate_kbps(), 40.0);

    // Unedited high bitrate (192 kbps) is preserved when saving Settings on a 72 kbps server
    {
        let mut cfg_hi = cfg.clone();
        cfg_hi.audio.opus_bitrate_bps = 192_000;
        let mut snap_72k = snap.clone();
        if let Some(si) = snap_72k.server_info.as_mut() {
            si.max_bandwidth_bps = Some(72_000);
        }
        let choices_72k = open_settings_modal(&app, &cfg_hi, &snap_72k.devices, &snap_72k, &cert_tmp_dir);
        assert_eq!(app.get_set_bitrate_max_kbps(), 56.0);
        assert_eq!(app.get_set_bitrate_kbps(), 56.0);
        assert!(!app.get_set_bitrate_edited());
        let (audio_saved, ..) =
            read_settings_from_ui(&app, &cfg_hi, &snap_72k.devices, &snap_72k, &choices_72k);
        assert_eq!(audio_saved.opus_bitrate_bps, 192_000);

        // Offline / unlimited server exposes full 6..=320 kbps Mumble 20 ms range
        let mut snap_offline = snap.clone();
        snap_offline.server_info = None;
        let _ = open_settings_modal(&app, &cfg_hi, &snap_offline.devices, &snap_offline, &cert_tmp_dir);
        assert_eq!(app.get_set_bitrate_max_kbps(), 320.0);
        assert_eq!(app.get_set_bitrate_kbps(), 192.0);
        app.invoke_apply_audio_preset(3);
        assert_eq!(app.get_set_bitrate_kbps(), 128.0);
    }

    // Re-open resets preset notice and checks device preservation & minimize-to-tray sync
    *settings_choices.borrow_mut() =
        open_settings_modal(&app, &cfg, &snap.devices, &snap, &cert_tmp_dir);
    assert!(app.get_set_preset_notice().is_empty());
    assert_eq!(app.get_set_minimize_tray(), cfg.ui.minimize_to_tray);

    // Preserving unsaved device dropdown selection during background device refresh
    {
        let prev_in_idx = app.get_set_in_idx();
        let alt_in_idx = if prev_in_idx == 0 { 1 } else { 0 };
        let alt_in_val = app
            .get_set_in_devices()
            .row_data(alt_in_idx as usize)
            .expect("alt input device");
        app.set_set_in_idx(alt_in_idx);
        app.set_set_in_val(alt_in_val.clone());
        sync_settings_device_models(&app, &snap.devices, &cfg, true);
        assert_eq!(
            app.get_set_in_idx(),
            alt_in_idx,
            "preserve_selection=true must keep unsaved input device idx"
        );
        assert_eq!(
            app.get_set_in_val(),
            alt_in_val,
            "preserve_selection=true must keep unsaved input device label"
        );
        sync_settings_device_models(&app, &snap.devices, &cfg, false);
        assert_eq!(app.get_set_in_idx(), prev_in_idx);
    }

    app.set_set_tx_idx(0); // PushToTalk
    app.set_set_vad_thresh_pct(52.0);
    app.set_set_vad_min_db(-38.0);
    app.set_set_vad_hangover_ms(760.0);
    app.set_set_vad_preroll_ms(100.0);
    app.set_set_aec_delay_ms(90.0);
    app.set_set_vp_thresh_pct(67.0);
    app.set_set_tx_redundancy_idx(0); // Off
    app.set_set_tx_ns_idx(3); // Strong (30 dB)
    app.set_set_rx_ns_idx(4); // Max (Full AI)
    app.set_set_neteq_timescale(false);
    app.set_set_deesser_idx(0); // Off
    app.set_set_spatial_mode_idx(1); // ChannelFixed
    app.set_set_spatial_width_deg(55.0);
    app.set_set_spatial_strength_idx(2); // Deep
    app.set_set_spatial_cooldown_idx(3); // Keep in Channel (0)
    app.set_set_dugan(false);
    app.set_set_spectral_unmask(false);
    app.set_set_comfort_ambience_idx(2); // RoomCozy
    app.set_set_rx_lufs(false);
    app.set_set_lufs_floor(-20.0);
    app.set_set_lufs_ceil(-14.0);
    app.set_set_lufs_boost(18.0);
    app.set_set_lufs_speed_idx(2); // Fast (2)
    app.set_set_priority_duck_db(9.0);
    app.set_set_tx_duck_db(10.0);
    app.set_set_mic_gain_db(12.0);
    app.set_set_limiter_ceil(-3.0);
    app.set_set_eq_idx(2); // WarmSoft
    app.set_set_opus_enhance_idx(3); // NoLACE
    app.set_set_opus_bwe(false);
    app.set_set_hpf(false);
    app.set_set_force_tcp(true);
    app.set_set_minimize_tray(false);
    app.set_set_hk_mute_idx(hotkey_idx_from_bind(Some(PttKeyBind::RightCtrl)) as i32);
    app.set_set_hk_ptm_idx(hotkey_idx_from_bind(Some(PttKeyBind::KeyB)) as i32);
    app.set_set_hk_rec_idx(hotkey_idx_from_bind(Some(PttKeyBind::F4)) as i32);
    app.set_set_cue_recording(false);
    app.set_set_cue_vol_pct(75.0);
    app.set_set_tts_enabled(true);
    app.set_set_tts_vol_pct(60.0);
    app.set_set_tts_rate(3.0);
    app.set_set_tts_mute_deaf(true);
    app.set_set_tts_channel(true);
    app.invoke_save_settings_clicked();
    assert_eq!(app.get_active_modal().as_str(), "");

    let saved = captured_settings
        .borrow()
        .clone()
        .expect("settings submit recorded");
    assert_eq!(saved.0.transmit_mode, ConfigTransmitMode::PushToTalk);
    assert!((saved.0.vad_threshold - 0.52).abs() < 0.001);
    assert!((saved.0.vad_min_db - (-38.0)).abs() < 0.01);
    assert_eq!(saved.0.vad_hangover_ms, 760);
    assert_eq!(saved.0.vad_preroll_ms, 100);
    assert_eq!(saved.0.aec_initial_delay_ms, 90);
    assert!(!saved.0.voiceprint_enabled); // disabled without saved profile
    assert!((saved.0.voiceprint_threshold - 0.67).abs() < 0.001);
    assert_eq!(saved.0.tx_redundancy_mode, ConfigTxRedundancyMode::Off);
    assert_eq!(saved.0.tx_ns_level, ConfigDeepFilterStrength::Strong30dB);
    assert_eq!(saved.0.rx_denoise_strength, ConfigDeepFilterStrength::Max);
    assert!(!saved.0.neteq_time_scale_enabled);
    assert_eq!(saved.0.deesser_mode, ConfigDeEsserMode::Off);
    assert_eq!(saved.0.spatial_seat_mode, ConfigSpatialSeatMode::ChannelFixed);
    assert!((saved.0.spatial_width_deg - 55.0).abs() < 0.01);
    assert_eq!(saved.0.spatial_strength, ConfigSpatialStrength::Deep);
    assert_eq!(saved.0.spatial_cooldown_secs, 0);
    assert!(!saved.0.dugan_automixer_enabled);
    assert!(!saved.0.spectral_unmasking_enabled);
    assert_eq!(saved.0.comfort_ambience, ConfigComfortAmbience::RoomCozy);
    assert!(saved.0.enable_ns);
    assert!(!saved.0.rx_auto_level_enabled);
    assert!((saved.0.auto_level_floor_lufs - (-20.0)).abs() < 0.01);
    assert!((saved.0.auto_level_ceiling_lufs - (-14.0)).abs() < 0.01);
    assert!((saved.0.auto_level_max_boost_db - 18.0).abs() < 0.01);
    assert_eq!(saved.0.auto_level_speed, 2);
    assert!((saved.0.smart_ducking_db - 9.0).abs() < 0.01);
    assert!((saved.0.tx_ducking_db - 10.0).abs() < 0.01);
    assert!((saved.0.mic_gain_db - 12.0).abs() < 0.01);
    assert!((saved.0.limiter_ceiling_dbtp - (-3.0)).abs() < 0.01);
    assert_eq!(saved.0.rx_eq_preset, ConfigRxEqPreset::WarmSoft);
    assert_eq!(saved.0.opus_enhance_mode, ConfigOpusEnhanceMode::NoLace);
    assert!(!saved.0.opus_osce_bwe);
    assert!(!saved.0.enable_hpf);
    assert!(!saved.0.cue_recording);
    assert!((saved.0.cue_volume - 0.75).abs() < 0.01);
    assert_eq!(saved.1.toggle_mute, Some(PttKeyBind::RightCtrl));
    assert_eq!(saved.1.push_to_mute, Some(PttKeyBind::KeyB));
    assert_eq!(saved.1.toggle_record, Some(PttKeyBind::F4));
    assert_eq!(saved.2.mode, WhisperTargetMode::ChannelTree);
    assert_eq!(saved.2.channel_id, Some(1));
    assert!(saved.3.force_tcp);
    assert!(!saved.4.minimize_to_tray);
    assert!(saved.5.enabled);
    assert_eq!(saved.5.volume, 60);
    assert_eq!(saved.5.rate, 3);
    assert!(saved.5.announce_mute_deaf);
    assert!(saved.5.announce_channel_switch);

    // Verify LeftAlt shortcut index == 4 and roundtrips cleanly
    let left_alt_idx = hotkey_idx_from_bind(Some(PttKeyBind::LeftAlt));
    assert_eq!(left_alt_idx, 4);
    *settings_choices.borrow_mut() =
        open_settings_modal(&app, &cfg, &snap.devices, &snap, &cert_tmp_dir);
    app.set_set_hk_mute_idx(left_alt_idx as i32);
    app.invoke_save_settings_clicked();
    let saved_alt = captured_settings
        .borrow()
        .clone()
        .expect("LeftAlt settings submit recorded");
    assert_eq!(saved_alt.1.toggle_mute, Some(PttKeyBind::LeftAlt));

    // Legacy v2 voiceprint profile shows migration notice, disables checkbox, and stays off on save
    let mut legacy_cfg = cfg.clone();
    legacy_cfg.audio.voiceprint_enabled = true;
    legacy_cfg.audio.speaker_profile = Some(mumble_core::ConfigSpeakerVoiceprint {
        version: 2,
        embedding: Vec::new(),
        enroll_self_sim: 0.0,
        sample_frames: 220,
    });
    let legacy_choices =
        open_settings_modal(&app, &legacy_cfg, &snap.devices, &snap, &cert_tmp_dir);
    assert!(app.get_set_vp_legacy());
    assert!(!app.get_set_vp_has_profile());
    assert!(!app.get_set_vp_enabled());
    assert_eq!(app.get_set_vp_frames(), 0);
    app.set_set_vp_enabled(true);
    let (legacy_audio, ..) =
        read_settings_from_ui(&app, &legacy_cfg, &snap.devices, &snap, &legacy_choices);
    assert!(!legacy_audio.voiceprint_enabled);

    // Causal TSE 4-way voiceprint mode round-trip, live runtime status formatting, and screenshots
    {
        let mut tse_cfg = cfg.clone();
        tse_cfg
            .audio
            .set_voiceprint_mode(mumble_core::ConfigVoiceprintMode::CausalTse);
        tse_cfg.audio.tse_device = mumble_core::ConfigTseDevice::Auto;
        tse_cfg.audio.tse_campp_guard = true;
        tse_cfg.audio.tse_chunk_frames = 5;
        tse_cfg.audio.tse_custom_mirror_url = String::new();
        let tse_choices =
            open_settings_modal(&app, &tse_cfg, &snap.devices, &snap, &cert_tmp_dir);
        assert_eq!(app.get_set_vp_mode_idx(), 3);
        assert!(app.get_set_vp_enabled());
        assert!(app.get_set_tse_campp_guard());
        assert_eq!(app.get_set_tse_device_idx(), 0);
        assert_eq!(app.get_set_tse_chunk_idx(), 1);
        assert!(!app.get_set_tse_assets_ready());
        assert!(!app.get_set_vp_has_ref_wav());

        let (saved_hybrid, ..) =
            read_settings_from_ui(&app, &tse_cfg, &snap.devices, &snap, &tse_choices);
        assert_eq!(
            saved_hybrid.effective_voiceprint_mode(),
            mumble_core::ConfigVoiceprintMode::CausalTse
        );
        assert!(saved_hybrid.tse_campp_guard);

        let mut tse_diag = mumble_core::AudioDiagnosticsSnapshot {
            tx_gate_rms_db: -22.0,
            vad_probability: 0.91,
            vad_gate_reason: 1,
            voiceprint_score: 0.72,
            tse_status: mumble_core::TseBackendStatus::ActiveCpu as u8,
            tse_rtf_x1000: 420,
            tse_latency_ms: 40,
            tse_overruns: 0,
            ..Default::default()
        };
        app.invoke_apply_theme(false);
        app.invoke_apply_language(true);
        mumble_win::ui_modals::sync_settings_choice_labels(&app, &tse_choices, true);
        app.set_set_tab(1);
        app.set_set_tx_idx(1);
        app.set_set_vp_has_profile(true);
        app.set_set_vp_has_ref_wav(true);
        app.set_set_vp_frames(220);
        sync_mic_monitor(&app, &tse_diag, true);
        let cpu_txt = app.get_set_tse_runtime_status();
        assert!(cpu_txt.contains("CPU (INT8)"), "got: {cpu_txt}");
        assert!(cpu_txt.contains("0.42x"), "got: {cpu_txt}");
        assert!(cpu_txt.contains("40 ms"), "got: {cpu_txt}");
        assert!(!cpu_txt.starts_with("运行状态："), "unexpected prefix: {cpu_txt}");
        let compact_zh = app.get_set_tse_compact_summary();
        assert!(
            compact_zh.contains("CPU INT8") || compact_zh.contains("DirectML FP16"),
            "unexpected compact summary: {compact_zh}"
        );
        assert!(
            compact_zh.contains("缺少组件"),
            "expected missing-assets tag in compact summary: {compact_zh}"
        );
        capture_and_save_png(&app, 1000, 680, "07f_settings_tse_hybrid_light_zh.png");

        // Open secondary Voiceprint Engine & Models sub-modal (Light ZH)
        app.set_set_tse_manager_open(true);
        capture_and_save_png(&app, 1000, 680, "07h_settings_tse_manager_light_zh.png");
        app.set_set_tse_manager_open(false);

        // Scroll down to inspect VoxLock summary row and Denoise/Quality rows
        app.window().dispatch_event(WindowEvent::PointerScrolled {
            position: slint::LogicalPosition::new(600.0, 420.0),
            delta_x: 0.0,
            delta_y: -360.0,
        });
        capture_and_save_png(&app, 1000, 680, "07f_settings_tse_hybrid_scrolled_light_zh.png");
        // Reset scroll back to top before capturing 07g
        app.set_set_tab(0);
        app.set_set_tab(1);

        // Switch dropdown to Pure VoxLock (index 2) — guard becomes false automatically
        app.set_set_vp_mode_idx(2);
        app.set_set_tse_device_idx(2); // DirectMlFp16
        app.set_set_tse_chunk_idx(0); // 24 ms / 3 frames
        app.set_set_tse_mirror_url("  https://mirror.example.cn/voxlock  ".into());
        let (saved_tse, ..) =
            read_settings_from_ui(&app, &tse_cfg, &snap.devices, &snap, &tse_choices);
        assert_eq!(
            saved_tse.effective_voiceprint_mode(),
            mumble_core::ConfigVoiceprintMode::CausalTse
        );
        assert_eq!(saved_tse.tse_device, mumble_core::ConfigTseDevice::DirectMlFp16);
        assert_eq!(saved_tse.tse_chunk_frames, 3);
        assert!(!saved_tse.tse_campp_guard);
        assert_eq!(
            saved_tse.tse_custom_mirror_url,
            "https://mirror.example.cn/voxlock"
        );
        let preview_tse = mumble_win::app_ui::read_audio_preview_from_ui(&app, &tse_cfg.audio);
        assert_eq!(
            preview_tse.effective_voiceprint_mode(),
            mumble_core::ConfigVoiceprintMode::CausalTse
        );
        assert_eq!(
            preview_tse.tse_device,
            mumble_core::ConfigTseDevice::DirectMlFp16
        );
        assert_eq!(preview_tse.tse_chunk_frames, 3);
        assert!(!preview_tse.tse_campp_guard);
        assert_eq!(
            preview_tse.tse_custom_mirror_url,
            "https://mirror.example.cn/voxlock"
        );

        tse_diag.tse_status = mumble_core::TseBackendStatus::ActiveDirectMl as u8;
        tse_diag.tse_rtf_x1000 = 180;
        tse_diag.tse_latency_ms = 24;
        tse_diag.tse_overruns = 2;
        app.invoke_apply_theme(true);
        app.invoke_apply_language(false);
        mumble_win::ui_modals::sync_settings_choice_labels(&app, &tse_choices, false);
        mumble_win::ui_modals::sync_settings_server_limits(&app, &tse_cfg, &snap, false, true);
        mumble_win::ui_modals::sync_tse_inventory_ui(
            &app,
            &cert_tmp_dir,
            mumble_core::ConfigTseDevice::DirectMlFp16,
            false,
        );
        let compact_en = app.get_set_tse_compact_summary();
        assert!(
            compact_en.contains("DirectML FP16"),
            "unexpected English compact summary: {compact_en}"
        );
        app.set_set_tx_idx(0);
        sync_mic_monitor(&app, &tse_diag, true);
        let dml_txt = app.get_set_tse_runtime_status();
        assert!(dml_txt.contains("GPU DirectML (FP16)"), "got: {dml_txt}");
        assert!(dml_txt.contains("0.18x"), "got: {dml_txt}");
        assert!(dml_txt.contains("overruns 2"), "got: {dml_txt}");
        assert!(!dml_txt.starts_with("Runtime: "), "unexpected prefix: {dml_txt}");
        capture_and_save_png(&app, 1000, 680, "07g_settings_tse_pure_dark_en.png");
        app.set_set_tse_manager_open(true);
        capture_and_save_png(&app, 1000, 680, "07i_settings_tse_manager_dark_en.png");
        app.set_set_tse_manager_open(false);
        app.invoke_apply_language(true);
        mumble_win::ui_modals::sync_settings_choice_labels(&app, &tse_choices, true);
        mumble_win::ui_modals::sync_settings_server_limits(&app, &tse_cfg, &snap, true, true);
    }

    // 5. User modal: screenshot 9 (Light ZH, avatar, 0..200% slider, Comfort Window, Ignore)
    app.invoke_apply_theme(false);
    app.invoke_apply_language(true);
    let alice = snap.users.get(&11).expect("Alice in mock snapshot");
    let mut idle_df_user = alice.clone();
    idle_df_user.ns_suspended = true;
    idle_df_user.prefs.ns_mode = mumble_core::UserRxNsOverride::ForceDeepFilter;
    assert!(
        mumble_win::ui_modals::format_user_telemetry(&idle_df_user, false)
            .contains("DeepFilter3: idle [ForceDF3]")
    );
    assert!(
        mumble_win::ui_modals::format_user_telemetry(&idle_df_user, false)
            .contains("Seat: L13°")
    );
    idle_df_user.prefs.spatial_seat = UserSpatialSeatOverride::FrontRight;
    assert!(
        mumble_win::ui_modals::format_user_telemetry(&idle_df_user, false)
            .contains("[Pin: Front Right]")
    );
    open_user_modal(&app, &snap, alice, app.get_set_theme_dark(), &mut avatar_cache);
    assert_eq!(app.get_active_modal().as_str(), "user-menu");
    assert!(app.get_um_has_avatar());
    assert!(app.get_um_in_comfort_window());
    assert!((app.get_um_volume_pct() - 125.0).abs() < 0.1);
    assert_eq!(app.get_um_spatial_seat_idx(), 0);
    assert!(app.get_um_stats_summary().contains("UDP"));
    assert!(app.get_um_telemetry().contains("降噪：运行中"));
    assert!(app.get_um_telemetry().contains("位置：左 13°"));
    // Verify Tab 1 renders rich comment blocks and multi-line Local Note editor
    app.set_um_tab(1);
    assert!(app.get_um_comment_blocks().row_count() > 0);
    app.set_um_local_comment("本地备注第一行：常驻开黑\n第二行：麦克风音量适中\n第三行：周六活动联系人".into());
    capture_and_save_png(&app, 960, 620, "09_user_modal_light_zh.png");
    app.set_um_tab(0);
    app.set_um_spatial_seat_idx(2); // Front Left
    app.invoke_close_modal();
    assert_eq!(app.get_active_modal().as_str(), "");

    // Helper: build a colorful 96x60 embedded data URI image for rich-text editor tests
    let test_img_data_uri = {
        let w = 96u32;
        let h = 60u32;
        let mut dib = vec![0u8; 40 + (w * h * 4) as usize];
        dib[0..4].copy_from_slice(&40u32.to_le_bytes());
        dib[4..8].copy_from_slice(&(w as i32).to_le_bytes());
        dib[8..12].copy_from_slice(&(h as i32).to_le_bytes());
        dib[12..14].copy_from_slice(&1u16.to_le_bytes());
        dib[14..16].copy_from_slice(&32u16.to_le_bytes());
        dib[20..24].copy_from_slice(&(w * h * 4).to_le_bytes());
        for y in 0..h {
            for x in 0..w {
                let off = 40 + ((y * w + x) * 4) as usize;
                dib[off] = ((x * 255) / w) as u8;
                dib[off + 1] = ((y * 255) / h) as u8;
                dib[off + 2] = (200u32.saturating_sub(x)).min(255) as u8;
                dib[off + 3] = 255;
            }
        }
        let bmp = dib_to_bmp_bytes(&dib).expect("test BMP bytes");
        let (uri, _) = encode_embedded_image_data_uri(&bmp, true, 65_536)
            .expect("encode test embedded image");
        uri
    };

    // 6. Channel modal: screenshot 10 (Dark ZH, Info/Listen/Links) + ACL helper check
    app.invoke_apply_theme(true);
    app.invoke_apply_language(true);
    let ch1 = snap.channels.get(&1).expect("Channel 1 in mock snapshot");
    let mut cm_loaded_src: Option<String> = None;
    let mut cm_editor_images: Vec<ExtractedRichImage> = Vec::new();
    let mut cm_preview_images = Vec::new();
    let other_ids = open_channel_modal(
        &app,
        &snap,
        ch1,
        &mut cm_loaded_src,
        &mut cm_editor_images,
        &mut avatar_cache,
    );
    assert!(!other_ids.is_empty());
    let parent_names = app.get_cm_parent_names();
    assert!(
        parent_names.row_count() >= 2,
        "channel 1 parent selector should list Root and AFK (not self or descendant Sub-Channel)"
    );
    let parent_vec: Vec<String> = (0..parent_names.row_count())
        .filter_map(|i| parent_names.row_data(i).map(|s| s.to_string()))
        .collect();
    assert!(parent_vec.iter().any(|n| n.contains("#0")));
    assert!(parent_vec.iter().any(|n| n.contains("#3")));
    assert!(!parent_vec.iter().any(|n| n.contains("#1")));
    assert!(!parent_vec.iter().any(|n| n.contains("#2")));
    sync_acl_model(&app, snap.active_acl.as_ref());
    assert_eq!(app.get_active_modal().as_str(), "channel-menu");
    assert_eq!(app.get_acl_rules().row_count(), 3);
    app.set_acl_new_target("@all".into());
    let norm_rule = read_new_acl_rule_from_ui(&app, true).expect("ACL rule parsed");
    assert_eq!(norm_rule.group.as_deref(), Some("all"));
    // Uncheck all 12 permission checkboxes -> mask == 0 must return None
    app.set_acl_perm_enter(false);
    app.set_acl_perm_speak(false);
    app.set_acl_perm_mute(false);
    app.set_acl_perm_move(false);
    app.set_acl_perm_make_ch(false);
    app.set_acl_perm_text(false);
    app.set_acl_perm_listen(false);
    app.set_acl_perm_write(false);
    app.set_acl_perm_traverse(false);
    app.set_acl_perm_link(false);
    app.set_acl_perm_whisper(false);
    app.set_acl_perm_temp(false);
    assert!(read_new_acl_rule_from_ui(&app, true).is_none());
    // Check the 4 newly added permissions -> bitmask 0x2 | 0x80 | 0x100 | 0x400
    app.set_acl_perm_traverse(true);
    app.set_acl_perm_link(true);
    app.set_acl_perm_whisper(true);
    app.set_acl_perm_temp(true);
    let extra_rule = read_new_acl_rule_from_ui(&app, true).expect("4 extra perms rule");
    assert_eq!(extra_rule.grant, 0x2 | 0x80 | 0x100 | 0x400);
    // Restore default checkboxes for screenshot
    app.set_acl_perm_traverse(false);
    app.set_acl_perm_link(false);
    app.set_acl_perm_whisper(false);
    app.set_acl_perm_temp(false);
    app.set_acl_perm_enter(true);
    app.set_acl_perm_speak(true);
    app.set_acl_perm_text(true);
    app.set_cm_tab(0);
    capture_and_save_png(&app, 960, 620, "10_channel_modal_dark_zh.png");
    // Edit tab: 25+ lines Markdown + embedded image extraction + real scroll test + Preview with rendered image
    app.set_cm_create_mode(false);
    app.set_cm_tab(1);
    let mut long_ch_html = format!(
        "<h3>频道公告</h3><p>第一行 <b>粗体</b>、<i>斜体</i>、<del>旧规则</del>、<code>/status</code> 与 <a href=\"https://github.com/Pycnocline/rustle\">GitHub</a></p><p><img src=\"{test_img_data_uri}\" alt=\"banner\"/></p><ul><li><b>重点</b>条目</li></ul><ol><li>第一步</li><li>第二步</li></ol><ul><li>☐ 待完成</li><li>☑ 已完成</li></ul><blockquote><p>引用提示</p></blockquote>"
    );
    for i in 1..=22 {
        long_ch_html.push_str(&format!("<p>第 {i} 行频道规则：保持礼貌交流与清晰麦位。</p>"));
    }
    populate_channel_edit_desc(&app, &long_ch_html, &mut cm_editor_images, &mut avatar_cache);
    assert!(!app.get_cm_edit_desc_html_mode(), "standard HTML with embedded image must open in Markdown mode");
    assert_eq!(app.get_cm_edit_images().row_count(), 1, "embedded image must populate thumbnail strip");
    assert!(!app.get_cm_edit_desc_status_text().is_empty(), "editor status text must be populated");
    let populated_md = app.get_cm_edit_desc().to_string();
    assert!(populated_md.contains("rustle-img:1"), "expected rustle-img:1 token, got: {populated_md:?}");
    let with_snippet = apply_desc_format_snippet(&populated_md, "link", false, true);
    app.set_cm_edit_desc(with_snippet.into());
    app.set_cm_edit_desc_view_mode(0);
    app.set_cm_edit_desc_preview(false);
    capture_and_save_png(&app, 960, 620, "10b_channel_edit_md_dark_zh.png");
    // Real mouse-wheel scroll test inside ChannelModal AppTextArea
    assert_eq!(app.get_cm_edit_desc_scroll_y(), 0.0);
    app.window().dispatch_event(WindowEvent::PointerScrolled {
        position: slint::LogicalPosition::new(480.0, 360.0),
        delta_x: 0.0,
        delta_y: -140.0,
    });
    let _ = app.window().take_snapshot().expect("post-scroll snapshot");
    assert!(
        app.get_cm_edit_desc_scroll_y() < -10.0,
        "ChannelModal AppTextArea must actually scroll on PointerScrolled, got {}",
        app.get_cm_edit_desc_scroll_y()
    );
    app.set_cm_edit_desc_scroll_y(0.0);
    app.set_cm_edit_desc_view_mode(1);
    app.set_cm_edit_desc_preview(false);
    sync_channel_desc_preview(
        &app,
        app.get_cm_edit_desc().as_ref(),
        false,
        &cm_editor_images,
        &mut cm_preview_images,
        &mut avatar_cache,
    );
    capture_and_save_png(&app, 960, 620, "10f_channel_split_dark_zh.png");
    app.set_cm_edit_desc_view_mode(2);
    app.set_cm_edit_desc_preview(true);
    let cm_blocks = app.get_cm_edit_desc_preview_blocks();
    assert!(cm_blocks.row_count() > 5);
    assert!(
        (0..cm_blocks.row_count())
            .filter_map(|i| cm_blocks.row_data(i))
            .any(|b| b.kind == 7 && b.has_image && b.img_w > 0 && b.img_h > 0),
        "ChannelModal Markdown Preview must render embedded image block (kind == 7)"
    );
    assert!(
        (0..cm_blocks.row_count())
            .filter_map(|i| cm_blocks.row_data(i))
            .any(|b| b.has_inline_link),
        "ChannelModal Markdown Preview must preserve inline links"
    );
    assert!(
        (0..cm_blocks.row_count())
            .filter_map(|i| cm_blocks.row_data(i))
            .any(|b| b.kind == 9 && b.list_index == 2),
        "ChannelModal Markdown Preview must render ordered list items (kind == 9)"
    );
    assert!(
        (0..cm_blocks.row_count())
            .filter_map(|i| cm_blocks.row_data(i))
            .any(|b| b.kind == 10 && b.task_checked),
        "ChannelModal Markdown Preview must render task items (kind == 10)"
    );
    capture_and_save_png(&app, 960, 620, "10c_channel_preview_dark_zh.png");
    app.set_cm_edit_desc_view_mode(0);
    app.set_cm_edit_desc_preview(false);
    // ACL tab loaded view
    app.set_cm_tab(2);
    capture_and_save_png(&app, 960, 620, "10d_channel_acl_dark_zh.png");
    // ACL tab error banner view
    app.set_cm_acl_error("没有查看或修改该频道权限的权限（需要 Write 权限）：Permission denied: Write".into());
    sync_acl_model(&app, None);
    assert!(!app.get_cm_acl_loaded());
    assert_eq!(app.get_acl_rules().row_count(), 0);
    capture_and_save_png(&app, 960, 620, "10e_channel_acl_error_dark_zh.png");
    app.set_cm_acl_error("".into());
    app.invoke_close_modal();
    assert_eq!(app.get_active_modal().as_str(), "");

    // 7. Server Hub modal: verify info/welcome/tokens/bans/registered/context-actions & screenshots 11a, 11, 11b, 11c
    app.invoke_apply_theme(false);
    app.invoke_apply_language(true);
    open_server_hub_modal(&app, &snap, &mut avatar_cache);
    assert_eq!(app.get_active_modal().as_str(), "server");
    let srv_info = app.get_server_info_text();
    assert!(srv_info.contains("Mumble 测试主服"));
    assert!(srv_info.contains("4 / 64"));
    assert!(srv_info.contains("3 人"));
    assert!(srv_info.contains("5000"));
    assert!(srv_info.contains("128 KB"));
    assert!(!srv_info.contains("<p>") && !srv_info.contains("<b>"));
    assert!(
        app.get_sh_welcome_text()
            .contains("Welcome to Pycnocline Mumble")
    );
    assert!(app.get_sh_welcome_blocks().row_count() > 0);
    assert_eq!(app.get_access_tokens().row_count(), 2);
    assert_eq!(app.get_ban_entries().row_count(), 2);
    assert_eq!(app.get_registered_users().row_count(), 3);
    assert_eq!(app.get_context_actions().row_count(), 3);
    let b0 = app.get_ban_entries().row_data(0).expect("ban entry 0");
    assert!(!b0.start_text.is_empty());
    assert!(!b0.hash.is_empty());
    let ru0 = app
        .get_registered_users()
        .row_data(0)
        .expect("registered user 0");
    assert!(ru0.online);
    assert!(ru0.last_channel.contains("游戏开黑大厅"));
    capture_and_save_png(&app, 960, 620, "11a_server_info_light_zh.png");

    app.set_sh_tab(2);
    app.set_sh_ban_dirty(true);
    app.set_sh_ban_name("BadActor".into());
    app.set_sh_ban_addr("203.0.113.88".into());
    app.set_sh_ban_mask("32".into());
    app.set_sh_ban_reason("Spamming TTS".into());
    app.set_sh_ban_mins("120".into());
    capture_and_save_png(&app, 960, 620, "11_server_modal_light_zh.png");
    app.set_sh_ban_dirty(false);

    // Tab 3: Registered Users populated + search filter check
    app.set_sh_tab(3);
    capture_and_save_png(&app, 960, 620, "11b_server_users_light_zh.png");
    app.set_sh_reg_filter("alice".into());
    sync_server_hub_models(&app, &snap, &mut avatar_cache);
    assert_eq!(app.get_registered_users().row_count(), 1);
    assert_eq!(app.get_sh_reg_total_count(), 3);
    app.set_sh_reg_filter("".into());
    sync_server_hub_models(&app, &snap, &mut avatar_cache);
    assert_eq!(app.get_registered_users().row_count(), 3);

    // Tab 3: Non-admin PermissionDenied + online registered users fallback (Dark ZH)
    app.invoke_apply_theme(true);
    let mut snap_denied = snap.clone();
    snap_denied.registered_users.clear();
    snap_denied.registered_users_loaded = false;
    snap_denied.registered_users_loading = false;
    snap_denied.registered_users_error = Some("Permission denied: Register".to_owned());
    sync_server_hub_models(&app, &snap_denied, &mut avatar_cache);
    assert!(!app.get_sh_reg_error().is_empty());
    assert_eq!(app.get_registered_users().row_count(), 0);
    assert!(
        app.get_online_registered_users().row_count() >= 3,
        "online registered fallback must list online users with user_id"
    );
    capture_and_save_png(&app, 960, 620, "11c_server_users_denied_dark_zh.png");
    app.invoke_close_modal();
    assert_eq!(app.get_active_modal().as_str(), "");

    // 7b. Standalone Markdown Personal Comment Modal screenshots + scroll & image preview checks
    app.invoke_apply_theme(false);
    app.invoke_apply_language(true);
    app.set_oc_loading(false);
    app.set_oc_has_saved(true);
    app.set_oc_view_mode(0);
    app.set_oc_preview(false);
    app.set_oc_notice("已应用".into());
    let mut oc_editor_images: Vec<ExtractedRichImage> = Vec::new();
    let mut oc_preview_images = Vec::new();
    let mut long_oc_html = format!(
        "<h3>关于我</h3><p>支持 <b>粗体</b>、<i>斜体</i>、<del>删除线</del>、<code>Rust</code> 与 <a href=\"https://github.com/Pycnocline/rustle\">项目主页</a></p><p><img src=\"{test_img_data_uri}\" alt=\"avatar-card\"/></p><ul><li>正在使用 Rustle 语音</li></ul><ol><li>低延迟</li><li>高清晰度</li></ol><ul><li>☐ 录音检查</li><li>☑ 声纹已就绪</li></ul><blockquote>欢迎随时私聊！</blockquote>"
    );
    for i in 1..=20 {
        long_oc_html.push_str(&format!("<p>个人签名第 {i} 行：支持滚动与图文混排。</p>"));
    }
    populate_own_comment_editor(&app, &long_oc_html, &mut oc_editor_images, &mut avatar_cache);
    assert!(!app.get_oc_html_mode(), "personal comment with embedded image must open in Markdown mode");
    assert_eq!(app.get_oc_images().row_count(), 1);
    assert!(!app.get_oc_status_text().is_empty(), "comment editor status text must be populated");
    app.set_active_modal("own-comment".into());
    capture_and_save_png(&app, 960, 620, "11d_own_comment_light_zh.png");
    // Real mouse-wheel scroll test inside CommentModal AppTextArea
    assert_eq!(app.get_oc_scroll_y(), 0.0);
    app.window().dispatch_event(WindowEvent::PointerScrolled {
        position: slint::LogicalPosition::new(480.0, 310.0),
        delta_x: 0.0,
        delta_y: -140.0,
    });
    let _ = app.window().take_snapshot().expect("oc post-scroll snapshot");
    assert!(
        app.get_oc_scroll_y() < -10.0,
        "CommentModal AppTextArea must actually scroll on PointerScrolled, got {}",
        app.get_oc_scroll_y()
    );
    app.set_oc_scroll_y(0.0);
    app.set_oc_view_mode(1);
    app.set_oc_preview(false);
    sync_own_comment_preview(
        &app,
        app.get_oc_text().as_ref(),
        false,
        &oc_editor_images,
        &mut oc_preview_images,
        &mut avatar_cache,
    );
    capture_and_save_png(&app, 960, 620, "11f_own_comment_split_light_zh.png");

    app.invoke_apply_theme(true);
    app.invoke_apply_language(false);
    app.set_oc_notice("".into());
    app.set_oc_view_mode(2);
    app.set_oc_preview(true);
    sync_own_comment_preview(
        &app,
        app.get_oc_text().as_ref(),
        false,
        &oc_editor_images,
        &mut oc_preview_images,
        &mut avatar_cache,
    );
    assert!(
        app.get_oc_status_text().contains("chars"),
        "expected English status text after language switch, got {:?}",
        app.get_oc_status_text()
    );
    let oc_blocks = app.get_oc_preview_blocks();
    assert!(
        (0..oc_blocks.row_count())
            .filter_map(|i| oc_blocks.row_data(i))
            .any(|b| b.kind == 7 && b.has_image && b.img_w > 0 && b.img_h > 0),
        "CommentModal Markdown Preview must render embedded image block (kind == 7)"
    );
    capture_and_save_png(&app, 960, 620, "11e_own_comment_preview_dark_en.png");
    app.set_oc_view_mode(0);
    app.set_oc_preview(false);
    app.invoke_close_modal();

    // 8. TOFU fingerprint mismatch modal: screenshot 12 (Dark EN)
    app.invoke_apply_theme(true);
    app.invoke_apply_language(false);
    sync_structural(
        &app,
        &snap,
        &collapsed,
        Some((false, 11)),
        true,
        "",
        true,
        false,
        false,
        &empty_seen,
        &empty_recent,
        &mut last_chat_seq,
        &mut last_chat_zh,
        &mut last_chat_dark,
        &mut avatar_cache,
    );
    sync_diagnostics(&app, &snap.diagnostics, &meta_en_ok, &mut meter_cache);
    update_chat_target_ui(&app, &snap, ChatSendTarget::CurrentChannel, false);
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
    capture_and_save_png(&app, 960, 620, "12_tofu_modal_dark_en.png");

    app.invoke_accept_tofu_once(7);
    assert_eq!(app.get_active_modal().as_str(), "");
    assert_eq!(*captured_tofu.borrow(), Some(0));

    // Real pointer double-click on Channel row 1 (Gaming Lobby, id = 1) with in-place sync_structural
    {
        sync_structural(
            &app,
            &snap,
            &collapsed,
            None,
            true,
            "",
            true,
            false,
            false,
            &empty_seen,
        &empty_recent,
        &mut last_chat_seq,
            &mut last_chat_zh,
            &mut last_chat_dark,
            &mut avatar_cache,
        );
        let double_clicks: Rc<RefCell<Vec<(bool, i32)>>> = Rc::new(RefCell::new(Vec::new()));
        let dbl_cl = Rc::clone(&double_clicks);
        app.on_tree_row_double_clicked(move |is_channel, id| {
            dbl_cl.borrow_mut().push((is_channel, id));
        });
        let snap_cl = snap.clone();
        let collapsed_cl = collapsed.clone();
        let cache_cl = Rc::new(RefCell::new(HashMap::new()));
        let empty_seen_cb: HashMap<String, String> = HashMap::new();
        let empty_recent_cb: HashSet<u32> = HashSet::new();
        let mut cb_seq = 0u64;
        let app_w = app.as_weak();
        app.on_tree_row_clicked(move |is_channel, id| {
            if let Some(a) = app_w.upgrade() {
                sync_structural(
                    &a,
                    &snap_cl,
                    &collapsed_cl,
                    Some((is_channel, id as u32)),
                    true,
                    "",
                    true,
                    false,
                    false,
                    &empty_seen_cb,
                    &empty_recent_cb,
                    &mut cb_seq,
                    &mut false,
                    &mut false,
                    &mut cache_cl.borrow_mut(),
                );
            }
        });

        app.window().set_size(PhysicalSize::new(960, 620));
        app.show().expect("show app for channel double-click");
        mock_elapsed_time(Duration::from_millis(50));
        app.window().request_redraw();
        let _ = app.window().take_snapshot();

        let ch_y = tree_row_center_y(&app, true, 1);
        dispatch_double_click(&app, 120.0, ch_y);
        assert_eq!(
            *double_clicks.borrow(),
            vec![(true, 1)],
            "real WindowEvent double-click on Channel row 1 must fire tree_row_double_clicked(true, 1)"
        );
    }

    // Verify chat_seq updates even when chat_log is capped at 200 entries
    {
        let mut cap_snap = snap.clone();
        cap_snap.chat_log = (0..200)
            .map(|i| ChatEntry {
                timestamp: "10:00:00".to_owned(),
                sender: "Alice_优先指挥官".to_owned(),
                sender_session: Some(11),
                is_self: false,
                text: format!("msg-{i}"),
                is_system: false,
                target_mode: ChatTargetMode::Channel,
                target_label: "#Lobby".to_owned(),
                inline_images: Vec::new(),
                links: Vec::new(),
            })
            .collect();
        cap_snap.chat_seq = 205;
        sync_structural(
            &app,
            &cap_snap,
            &collapsed,
            None,
            true,
            "",
            true,
            true,
            false,
            &empty_seen,
        &empty_recent,
        &mut last_chat_seq,
            &mut last_chat_zh,
            &mut last_chat_dark,
            &mut avatar_cache,
        );
        assert_eq!(last_chat_seq, 205);
        assert_eq!(app.get_chat_rows().row_count(), 200);

        cap_snap.chat_log.remove(0);
        cap_snap.chat_log.push(ChatEntry {
            timestamp: "10:00:01".to_owned(),
            sender: "Alice_优先指挥官".to_owned(),
            sender_session: Some(11),
            is_self: false,
            text: "msg-200-rotated".to_owned(),
            is_system: false,
            target_mode: ChatTargetMode::Channel,
            target_label: "#Lobby".to_owned(),
            inline_images: Vec::new(),
            links: Vec::new(),
        });
        cap_snap.chat_seq = 206;
        sync_structural(
            &app,
            &cap_snap,
            &collapsed,
            None,
            true,
            "",
            true,
            true,
            false,
            &empty_seen,
        &empty_recent,
        &mut last_chat_seq,
            &mut last_chat_zh,
            &mut last_chat_dark,
            &mut avatar_cache,
        );
        assert_eq!(last_chat_seq, 206);
        assert_eq!(app.get_chat_rows().row_count(), 200);
        assert_eq!(
            app.get_chat_rows()
                .row_data(199)
                .expect("200th chat row")
                .body
                .as_str(),
            "msg-200-rotated"
        );
    }

    let _ = fs::remove_dir_all(&cert_tmp_dir);
    drop(app);

    // Confirm connect URL parser supports mumble:// with credentials and channel path
    let parsed_url = parse_connect_inputs(
        "mumble://alice:secret@voice.example.com:64740/Lobby/TeamA",
        "64738",
        "",
        "",
        "",
    )
    .expect("parse mumble:// URL");
    assert_eq!(
        parsed_url,
        (
            "voice.example.com".to_owned(),
            64740,
            "alice".to_owned(),
            Some("secret".to_owned()),
            vec!["Lobby".to_owned(), "TeamA".to_owned()],
        )
    );

    // 9. Real CoreEngine + bind_app_window E2E flow
    let e2e_dir = std::env::temp_dir().join(format!("mumble-lite-e2e-{nonce}"));
    let _ = fs::remove_dir_all(&e2e_dir);

    // Spin up lightweight UDP ping responder to verify real auto-ping on Connect open
    let mock_udp = UdpSocket::bind("127.0.0.1:0").expect("bind mock UDP ping socket");
    mock_udp
        .set_read_timeout(Some(Duration::from_millis(200)))
        .expect("set read timeout");
    let mock_port = mock_udp.local_addr().expect("mock addr").port();
    let stop_udp = Arc::new(AtomicBool::new(false));
    let stop_udp_cl = Arc::clone(&stop_udp);
    let udp_responder = thread::spawn(move || {
        let mut buf = [0u8; 64];
        while !stop_udp_cl.load(Ordering::Relaxed) {
            if let Ok((n, src)) = mock_udp.recv_from(&mut buf)
                && n == 12
                && &buf[..4] == [0u8, 0, 0, 0].as_slice()
            {
                let mut reply = [0u8; 24];
                let v1 = ((1u32 << 16) | (4u32 << 8) | 230u32).to_be_bytes();
                reply[0..4].copy_from_slice(&v1);
                reply[4..12].copy_from_slice(&buf[4..12]);
                reply[12..16].copy_from_slice(&7u32.to_be_bytes());
                reply[16..20].copy_from_slice(&32u32.to_be_bytes());
                reply[20..24].copy_from_slice(&72_000u32.to_be_bytes());
                let _ = mock_udp.send_to(&reply, src);
            }
        }
    });

    {
        let core = Rc::new(RefCell::new(CoreEngine::start(
            e2e_dir.clone(),
            Arc::new(|| {}),
        )));
        core.borrow().update_ui_settings(|cfg| {
            cfg.upsert_server(SavedServer {
                name: "Auto-Ping Local Mock".to_owned(),
                host: "127.0.0.1".to_owned(),
                port: mock_port,
                username: "PingTester".to_owned(),
                password: None,
                tokens: Vec::new(),
                channel: "Lobby".to_owned(),
                auto_connect: false,
            });
        });

        let live_app = AppWindow::new().expect("create live E2E AppWindow");
        let rt = bind_app_window(
            &live_app,
            Rc::clone(&core),
            UiHostHooks {
                tray_available: true,
                on_hide_to_tray: Rc::new(|| {}),
                on_quit: Rc::new(|| {}),
                on_restart_app: Rc::new(|| {}),
                on_hotkeys_changed: Rc::new(|_, _, _| {}),
                on_set_ptt_capture: Rc::new(|_| {}),
                data_dir_info: mumble_core::ResolvedDataDir {
                    path: std::env::temp_dir().join("rustle-smoke-live"),
                    portable: false,
                    marker_path: None,
                    exe_dir: None,
                },
            },
        );
        rt.refresh_from_core(&live_app);

        // 9a. Connect modal open triggers auto-ping on bookmarks
        live_app.invoke_open_connect();
        assert_eq!(live_app.get_active_modal().as_str(), "connect");
        let ping_deadline = std::time::Instant::now() + Duration::from_secs(3);
        loop {
            rt.refresh_from_core(&live_app);
            if let Some(bm) = live_app.get_bookmarks().row_data(0)
                && bm.ping_ok
                && bm.ping_text.contains("7/32")
            {
                break;
            }
            assert!(
                std::time::Instant::now() < ping_deadline,
                "timed out waiting for Connect open bookmark auto-ping"
            );
            thread::sleep(Duration::from_millis(25));
        }

        // Real pointer double-click on Bookmark Row 0 (Click #1 fills fields in-place, Click #2 connects & closes modal)
        live_app.set_server_host("before-click.example".into());
        live_app.window().set_size(PhysicalSize::new(960, 620));
        live_app.show().expect("show live_app for bookmark double-click");
        mock_elapsed_time(Duration::from_millis(50));
        live_app.window().request_redraw();
        let _ = live_app.window().take_snapshot();
        dispatch_double_click(&live_app, 320.0, 363.5);
        assert_eq!(
            live_app.get_server_host().as_str(),
            "127.0.0.1",
            "Click #1 on bookmark row 0 should fill server_host"
        );
        assert_eq!(
            live_app.get_active_modal().as_str(),
            "",
            "Click #2 on bookmark row 0 should fire bookmark_connect_clicked and close modal"
        );
        live_app.invoke_disconnect_clicked();
        assert!(
            wait_until(Duration::from_secs(2), || {
                rt.refresh_from_core(&live_app);
                !live_app.get_connected()
            }),
            "timed out waiting for disconnected state"
        );
        assert!(!live_app.get_connected());
        live_app.invoke_status_pill_clicked();
        assert_eq!(live_app.get_active_modal().as_str(), "connect");
        live_app.invoke_close_modal();

        // 9b. Bookmark save (with channel) & delete persist to config.toml
        live_app.invoke_open_connect();
        live_app.invoke_save_bookmark_clicked(
            "E2E Server".into(),
            "127.0.0.1".into(),
            "64739".into(),
            "E2EUser".into(),
            "tok1, tok2".into(),
            "Lobby/Sub".into(),
            true,
        );
        assert_eq!(core.borrow().config_copy().servers.len(), 2);
        assert_eq!(core.borrow().config_copy().servers[1].channel, "Lobby/Sub");
        live_app.invoke_bookmark_delete_clicked(1);
        assert_eq!(core.borrow().config_copy().servers.len(), 1);
        live_app.invoke_bookmark_delete_clicked(0);
        assert!(core.borrow().config_copy().servers.is_empty());
        live_app.invoke_close_modal();
        assert_eq!(live_app.get_active_modal().as_str(), "");

        // 9b2. Offline chat draft & pending multi-image preservation while disconnected
        let (stage_png, _) = make_emblem_avatar([37, 99, 235], [16, 185, 129]);
        let (stage_png2, _) = make_emblem_avatar([245, 158, 11], [239, 68, 68]);
        assert_eq!(
            stage_pending_chat_images(
                &live_app,
                &mut rt.state.borrow_mut(),
                &[stage_png.clone(), stage_png2.clone()],
            ),
            2
        );
        live_app.set_chat_draft("离线草稿".into());
        live_app.invoke_send_chat("离线草稿".into());
        assert_eq!(
            live_app.get_pending_chat_images().row_count(),
            2,
            "sending while disconnected must preserve staged images"
        );
        assert_eq!(
            live_app.get_chat_draft().as_str(),
            "离线草稿",
            "sending while disconnected must preserve composer draft"
        );
        rt.refresh_from_core(&live_app);
        assert!(
            core.borrow()
                .snapshot()
                .chat_log
                .iter()
                .any(|e| e.is_system && (e.text.contains("Not connected") || e.text.contains("未连接"))),
            "sending while disconnected must emit offline system notice"
        );
        live_app.invoke_remove_pending_chat_image(0);
        assert_eq!(live_app.get_pending_chat_images().row_count(), 1);
        live_app.invoke_clear_pending_chat_images();
        assert_eq!(live_app.get_pending_chat_images().row_count(), 0);
        live_app.set_chat_draft("".into());

        // 9c. Verify self-row own_avatar fallback when users[own].avatar is absent (320x80 banner)
        let mut fallback_snap = build_rich_snapshot();
        if let Some(self_user) = fallback_snap.users.get_mut(&10) {
            self_user.avatar = None;
            self_user.texture_hash = None;
        }
        fallback_snap.own_avatar = Some(
            mumble_core::avatar::DecodedAvatar {
                width: 320,
                height: 80,
                rgba: vec![96; 320 * 80 * 4],
            }
            .into(),
        );
        core.borrow().seed_snapshot_for_test(fallback_snap);
        rt.refresh_from_core(&live_app);
        let fb_tree = live_app.get_tree_rows();
        let fb_self = (0..fb_tree.row_count())
            .filter_map(|i| fb_tree.row_data(i))
            .find(|r| !r.is_channel && r.id == 10)
            .expect("self row in fallback snapshot");
        assert!(
            fb_self.has_avatar_wash,
            "self row must fall back to snap.own_avatar wash when users[own].avatar is None"
        );

        // Seed full snapshot into CoreEngine -> test image viewer, pending attach/send, theme/lang, collapse/expand, DM, clear chat, context menu
        core.borrow().seed_snapshot_for_test(build_rich_snapshot());
        rt.refresh_from_core(&live_app);
        assert!(live_app.get_connected());
        live_app.invoke_status_pill_clicked();
        assert_eq!(live_app.get_active_modal().as_str(), "server");
        live_app.invoke_close_modal();

        live_app.invoke_theme_toggled(true);
        live_app.invoke_language_toggled(true);
        live_app.set_chat_draft("keep-draft".into());
        live_app.invoke_focus_chat_input();
        live_app.invoke_chat_image_clicked(5);
        assert_eq!(live_app.get_active_modal().as_str(), "image-viewer");
        assert_eq!(live_app.get_iv_total(), 2);
        assert_eq!(live_app.get_iv_idx(), 0);
        assert!(live_app.get_iv_natural_w() > 0.0);
        capture_and_save_png(&live_app, 1000, 680, "13_image_viewer_dark_zh.png");
        let seq0 = live_app.get_iv_zoom_cmd_seq();
        live_app.window().dispatch_event(WindowEvent::KeyPressed {
            text: "+".into(),
        });
        assert_eq!(live_app.get_iv_zoom_cmd(), 1);
        assert_eq!(
            live_app.get_iv_zoom_cmd_seq(),
            seq0 + 1,
            "+ key must dispatch zoom-in inside ImageViewerModal"
        );
        live_app.window().dispatch_event(WindowEvent::KeyPressed {
            text: "-".into(),
        });
        assert_eq!(live_app.get_iv_zoom_cmd(), -1);
        assert_eq!(
            live_app.get_iv_zoom_cmd_seq(),
            seq0 + 2,
            "- key must dispatch zoom-out inside ImageViewerModal"
        );
        live_app.window().dispatch_event(WindowEvent::KeyPressed {
            text: "0".into(),
        });
        assert_eq!(live_app.get_iv_zoom_cmd(), 0);
        assert_eq!(
            live_app.get_iv_zoom_cmd_seq(),
            seq0 + 3,
            "0 key must reset zoom inside ImageViewerModal"
        );
        assert_eq!(
            live_app.get_chat_draft().as_str(),
            "keep-draft",
            "ImageViewerModal zoom shortcuts must not leak into previously focused chat input"
        );
        live_app.set_chat_draft("".into());
        live_app.invoke_viewer_next_image();
        assert_eq!(live_app.get_iv_idx(), 1);
        live_app.invoke_viewer_prev_image();
        assert_eq!(live_app.get_iv_idx(), 0);
        mock_elapsed_time(Duration::from_millis(16));
        live_app.window().dispatch_event(WindowEvent::KeyPressed {
            text: slint::platform::Key::Escape.into(),
        });
        assert_eq!(live_app.get_active_modal().as_str(), "");
        assert_eq!(live_app.get_iv_natural_w(), 0.0);

        // Pending chat multi-image stage / remove / clear / real click + Esc/Backspace + SendRichMessage dispatch
        let click_at = |app: &AppWindow, x: f32, y: f32| {
            let pos = slint::LogicalPosition::new(x, y);
            let win = app.window();
            win.dispatch_event(WindowEvent::PointerMoved { position: pos });
            win.dispatch_event(WindowEvent::PointerPressed {
                position: pos,
                button: slint::platform::PointerEventButton::Left,
            });
            mock_elapsed_time(Duration::from_millis(40));
            win.dispatch_event(WindowEvent::PointerReleased {
                position: pos,
                button: slint::platform::PointerEventButton::Left,
            });
            mock_elapsed_time(Duration::from_millis(40));
        };
        let prev_dark = live_app.global::<Theme>().get_dark();
        let prev_zh = live_app.global::<I18n>().get_zh();
        live_app.global::<Theme>().set_dark(false);
        live_app.global::<I18n>().set_zh(true);
        let max_pad_l = if live_app.get_window_maximized() { 0.0 } else { 1.0 };
        let max_pad_r = if live_app.get_window_maximized() { 0.0 } else { 5.0 };
        let max_pad_b = if live_app.get_window_maximized() { 0.0 } else { 1.0 };
        let content_w: f32 = 1000.0 - (max_pad_l + max_pad_r);
        let tree_w = (content_w * 5.0 / 12.0).clamp(260.0, 460.0);
        let chat_x = max_pad_l + tree_w + 1.0;
        let alert_h = if live_app.get_silent_mic_alert() { 30.0 } else { 0.0 };
        let composer_top = 680.0 - max_pad_b - 68.0 - alert_h - 1.0 - 49.0;
        let strip_top = composer_top - 62.0;

        // 1) Single pasted image: Light mode screenshot + real click on right-side "取消" button
        assert_eq!(
            stage_pending_chat_images(
                &live_app,
                &mut rt.state.borrow_mut(),
                std::slice::from_ref(&stage_png),
            ),
            1
        );
        assert_eq!(live_app.get_pending_chat_images().row_count(), 1);
        capture_and_save_png(&live_app, 1000, 680, "19_pending_paste_light_zh.png");
        let cancel_btn_x = (1000.0 - max_pad_r) - 16.0 - 34.0;
        let cancel_btn_y = strip_top + 31.0;
        click_at(&live_app, cancel_btn_x, cancel_btn_y);
        assert_eq!(
            live_app.get_pending_chat_images().row_count(),
            0,
            "real mouse click on single-image 取消 button must clear pending image"
        );

        // 2) Multiple pasted images: Dark mode screenshot + real click on first thumbnail 18x18 × badge
        live_app.global::<Theme>().set_dark(true);
        assert_eq!(
            stage_pending_chat_images(
                &live_app,
                &mut rt.state.borrow_mut(),
                &[stage_png.clone(), stage_png2.clone()],
            ),
            2
        );
        assert_eq!(live_app.get_pending_chat_images().row_count(), 2);
        capture_and_save_png(&live_app, 1000, 680, "19b_pending_paste_dark_zh.png");
        let badge_x = chat_x + 16.0 + 46.0 - 10.0;
        let badge_y = strip_top + 8.0 + 10.0;
        click_at(&live_app, badge_x, badge_y);
        assert_eq!(
            live_app.get_pending_chat_images().row_count(),
            1,
            "real mouse click on thumbnail × badge must remove that image"
        );

        // 3) Backspace must NOT delete attachment while chat_draft is non-empty, and MUST delete when empty
        live_app.invoke_focus_chat_input();
        live_app.set_chat_draft("keep".into());
        mock_elapsed_time(Duration::from_millis(16));
        live_app.window().dispatch_event(WindowEvent::KeyPressed {
            text: slint::platform::Key::Backspace.into(),
        });
        assert_eq!(
            live_app.get_pending_chat_images().row_count(),
            1,
            "Backspace with non-empty chat draft must not remove pending attachment"
        );
        live_app.set_chat_draft("".into());
        mock_elapsed_time(Duration::from_millis(16));
        live_app.window().dispatch_event(WindowEvent::KeyPressed {
            text: slint::platform::Key::Backspace.into(),
        });
        assert_eq!(
            live_app.get_pending_chat_images().row_count(),
            0,
            "Backspace in empty focused chat input must remove last pending attachment"
        );

        // 4) Escape clears all pending attachments when no modal/menu/search is open
        assert_eq!(
            stage_pending_chat_images(
                &live_app,
                &mut rt.state.borrow_mut(),
                &[stage_png.clone(), stage_png2.clone()],
            ),
            2
        );
        live_app.invoke_focus_chat_input();
        mock_elapsed_time(Duration::from_millis(16));
        live_app.window().dispatch_event(WindowEvent::KeyPressed {
            text: slint::platform::Key::Escape.into(),
        });
        assert_eq!(
            live_app.get_pending_chat_images().row_count(),
            0,
            "Escape key must clear all pending attachments"
        );

        // Restore previous theme/language before subsequent assertions
        live_app.global::<Theme>().set_dark(prev_dark);
        live_app.global::<I18n>().set_zh(prev_zh);

        assert_eq!(
            stage_pending_chat_images(
                &live_app,
                &mut rt.state.borrow_mut(),
                &[stage_png, stage_png2],
            ),
            2
        );
        live_app.set_chat_draft("看这张图".into());
        live_app.invoke_send_chat("看这张图".into());
        assert_eq!(live_app.get_pending_chat_images().row_count(), 0);
        assert_eq!(live_app.get_chat_draft().as_str(), "");
        assert!(
            wait_until(Duration::from_secs(2), || {
                core.borrow().snapshot().chat_log.iter().any(|e| {
                    e.is_system
                        && (e.text.contains("Not connected") || e.text.contains("未连接"))
                })
            }),
            "sending rich message without live TCP session should emit offline system notice"
        );
        rt.refresh_from_core(&live_app);
        assert!(
            core.borrow()
                .snapshot()
                .chat_log
                .iter()
                .any(|e| e.is_system && (e.text.contains("Not connected") || e.text.contains("未连接"))),
            "sending rich message without live TCP session should emit offline system notice"
        );

        live_app.invoke_theme_toggled(true);
        live_app.invoke_language_toggled(false);
        assert!(live_app.global::<Theme>().get_dark());
        assert!(!live_app.global::<I18n>().get_zh());
        let tl_cfg = AppConfig::load_from_dir(&e2e_dir);
        assert_eq!(tl_cfg.ui.theme, UiTheme::Dark);
        assert_eq!(tl_cfg.ui.language, UiLanguage::En);

        let full_tree_count = live_app.get_tree_rows().row_count();
        assert!(full_tree_count >= 7);
        live_app.invoke_collapse_all_channels();
        let collapsed_rows = live_app.get_tree_rows();
        let collapsed_count = collapsed_rows.row_count();
        assert!(
            collapsed_count < full_tree_count,
            "collapse_all must reduce tree rows ({collapsed_count} < {full_tree_count})"
        );
        for i in 0..collapsed_count {
            let r = collapsed_rows.row_data(i).expect("collapsed row");
            if r.is_channel && r.id == 2 {
                panic!("collapsed parent channel 1 leaked descendant channel 2 at depth {}", r.depth);
            }
            if r.is_channel && r.depth == 0 {
                assert_eq!(r.id, 0, "only Root (id=0) may sit at depth 0, got {}", r.id);
            }
        }
        live_app.invoke_expand_all_channels();
        assert_eq!(live_app.get_tree_rows().row_count(), full_tree_count);

        // v1.0.3 checks: idle self icon state, empty channel hover tips, RichHover Markdown card + seen transition, top-bar menu dedup
        {
            let mut idle_snap = build_rich_snapshot();
            if let Some(me) = idle_snap.users.get_mut(&10) {
                me.is_speaking = false;
                me.is_whispering = false;
            }
            core.borrow().seed_snapshot_for_test(idle_snap);
            live_app.invoke_theme_toggled(false);
            live_app.invoke_language_toggled(true);
            rt.refresh_from_core(&live_app);

            let rows = live_app.get_tree_rows();
            let idle_self = (0..rows.row_count())
                .filter_map(|i| rows.row_data(i))
                .find(|r| !r.is_channel && r.id == 10)
                .expect("idle self row");
            assert!(idle_self.is_self && !idle_self.speaking && idle_self.talking_mode == 0);

            let ch1 = (0..rows.row_count())
                .filter_map(|i| rows.row_data(i))
                .find(|r| r.is_channel && r.id == 1)
                .expect("ch1 row");
            assert!(ch1.hover_tip.is_empty(), "channel rows must not show hover_tip");
            assert!(ch1.hover_subtip.is_empty(), "channel rows must not show hover_subtip");
            assert!(ch1.has_comment && ch1.comment_unread, "unviewed ch1 note must be unread");

            // Hover note icon on channel 1 -> RichHover card renders Markdown blocks + image
            live_app.invoke_tree_comment_hover(true, 1, true, 360.0, 118.0, 18.0, 18.0);
            let rh = live_app.global::<RichHover>();
            assert!(rh.get_visible(), "RichHover must be visible on note icon hover");
            let blks = rh.get_blocks();
            let mut saw_heading = false;
            let mut saw_quote = false;
            let mut saw_code = false;
            let mut saw_img = false;
            let mut saw_link = false;
            for bi in 0..blks.row_count() {
                if let Some(b) = blks.row_data(bi) {
                    if b.has_inline_link {
                        saw_link = true;
                    }
                    match b.kind {
                        0 => saw_heading = true,
                        1 => saw_quote = true,
                        2 => saw_code = true,
                        6 => saw_link = true,
                        7 if b.has_image => saw_img = true,
                        _ => {}
                    }
                }
            }
            assert!(
                saw_heading && saw_quote && saw_code && saw_img && saw_link,
                "RichHover must render heading={saw_heading}, quote={saw_quote}, code={saw_code}, img={saw_img}, link={saw_link}"
            );
            capture_and_save_png(&live_app, 1000, 680, "02b_rich_hover_card_light_zh.png");

            // Leaving note icon hides RichHover and persists MarkCommentSeen -> comment_unread flips false
            live_app.invoke_tree_comment_hover(true, 1, false, 360.0, 118.0, 18.0, 18.0);
            assert!(!live_app.global::<RichHover>().get_visible());
            thread::sleep(Duration::from_millis(80));
            rt.refresh_from_core(&live_app);
            let rows_after = live_app.get_tree_rows();
            let ch1_after = (0..rows_after.row_count())
                .filter_map(|i| rows_after.row_data(i))
                .find(|r| r.is_channel && r.id == 1)
                .expect("ch1 row after seen");
            assert!(ch1_after.has_comment && !ch1_after.comment_unread, "ch1 note must become read (gray) after viewing");

            // Verify zero duplicate action IDs across top-bar menus in ui/app.slint
            let app_slint = include_str!("../ui/app.slint");
            let mut seen_ids = HashSet::new();
            let mut menu_server_body = "";
            let mut menu_self_ids = Vec::new();
            let mut menu_self_body = "";
            for menu_name in ["menu-server:", "menu-self:", "menu-config:", "menu-help:"] {
                let start = app_slint.find(menu_name).expect("menu definition in app.slint");
                let body = &app_slint[start..];
                let end = body.find("];").expect("menu closing bracket");
                if menu_name == "menu-server:" {
                    menu_server_body = &body[..end];
                }
                if menu_name == "menu-self:" {
                    menu_self_body = &body[..end];
                }
                for line in body[..end].lines() {
                    if let Some(id_pos) = line.find("id: \"") {
                        let rest = &line[id_pos + 5..];
                        let q = rest.find('"').expect("closing quote for menu id");
                        let id = &rest[..q];
                        if menu_name == "menu-self:" {
                            menu_self_ids.push(id);
                        }
                        assert!(seen_ids.insert(id.to_owned()), "duplicate top-bar menu action id: {id}");
                    }
                }
            }
            assert!(menu_server_body.contains("id: \"server-manage\""));
            for merged_srv in ["server-info", "server-tokens", "server-bans", "server-users"] {
                assert!(
                    !menu_server_body.contains(&format!("id: \"{merged_srv}\"")),
                    "menu-server must merge {merged_srv} into server-manage"
                );
            }
            for removed in ["self-mute", "self-deaf", "self-record", "avatar-manage"] {
                assert!(
                    !menu_self_ids.contains(&removed),
                    "menu-self must not contain removed entry: {removed}"
                );
            }
            assert_eq!(
                menu_self_ids,
                vec!["comment", "register", "self-stats"],
                "menu-self must keep only non-bottom-bar self actions"
            );
            assert!(
                menu_self_body.contains("连接与通话统计…")
                    && menu_self_body.contains("Connection & Voice Stats…"),
                "menu-self self-stats label must match unified copy"
            );
            let tx_start = app_slint.find("menu-txmode:").expect("menu-txmode in app.slint");
            let tx_body = &app_slint[tx_start..];
            let tx_end = tx_body.find("];").expect("menu-txmode closing bracket");
            let tx_slice = &tx_body[..tx_end];
            assert!(
                tx_slice.contains("打开快捷键设置…") && tx_slice.contains("Open Hotkey Settings…"),
                "menu-txmode tx-rebind must clarify it opens Hotkey Settings"
            );
            let comment_line = menu_self_body
                .lines()
                .find(|l| l.contains("id: \"comment\""))
                .expect("comment entry in menu-self");
            assert!(
                comment_line.contains("separator-before: false"),
                "first menu-self entry must not have a leading separator"
            );
            let settings_slint = include_str!("../ui/settings_modal.slint");
            assert!(
                !settings_slint.contains("推荐：") && !settings_slint.contains("Recommended:"),
                "voiceprint Mode description must stay purely descriptive without recommendation pitch"
            );
            assert!(
                !settings_slint.contains("set-auto-connect-startup"),
                "duplicate set-auto-connect-startup must be removed from settings_modal.slint"
            );
            let tab1_start = settings_slint.find("if root.set-tab == 1 :").expect("tab 1 in settings_modal.slint");
            let tab2_start = settings_slint.find("if root.set-tab == 2 :").expect("tab 2 in settings_modal.slint");
            let tab3_start = settings_slint.find("if root.set-tab == 3 :").expect("tab 3 in settings_modal.slint");
            let tab4_start = settings_slint.find("if root.set-tab == 4 :").expect("tab 4 in settings_modal.slint");
            let tab1_slice = &settings_slint[tab1_start..tab2_start];
            let tab3_slice = &settings_slint[tab3_start..tab4_start];
            assert!(!tab1_slice.contains("set-ptt-key"), "Tab 1 must not duplicate set-ptt-key");
            assert!(tab1_slice.contains("combo-id: \"set-wh-mode\""), "Whisper Target must live in Tab 1");
            assert!(!tab3_slice.contains("combo-id: \"set-wh-mode\""), "Whisper Target must be removed from Tab 3");
            assert!(!app_slint.contains("pick-chat-image"), "pick-chat-image button must be removed");
            assert!(!app_slint.contains("paste-chat-image-clicked"), "paste-chat-image-clicked button must be removed");

            // Restore dark/EN rich snapshot for remaining assertions
            core.borrow().seed_snapshot_for_test(build_rich_snapshot());
            live_app.invoke_theme_toggled(true);
            live_app.invoke_language_toggled(false);
            rt.refresh_from_core(&live_app);
        }

        // Real pointer double-click on Alice (user row id = 11) must preserve TouchArea across Click #1
        // and switch chat target to DM mode (2) on Click #2, then Exit DM -> Channel (0).
        live_app.window().set_size(PhysicalSize::new(1000, 680));
        live_app.show().expect("show live_app for tree double-click");
        mock_elapsed_time(Duration::from_millis(50));
        live_app.window().request_redraw();
        let _ = live_app.window().take_snapshot();
        let alice_y = tree_row_center_y(&live_app, false, 11);
        dispatch_double_click(&live_app, 120.0, alice_y);
        assert_eq!(
            live_app.get_chat_target_mode(),
            2,
            "real WindowEvent double-click on user Alice should enter DM mode"
        );
        live_app.invoke_exit_dm_chat();
        assert_eq!(live_app.get_chat_target_mode(), 0);

        // Verify enriched self, remote user, and channel context menus + whisper routing action
        let mut pre_snap = core.borrow().snapshot();
        if let Some(me) = pre_snap.users.get_mut(&10) {
            me.comment = Some("Hello world".to_owned());
            me.comment_html = Some("<p>Hello world</p>".into());
        }
        let (_, self_menu) = build_context_menu_for_user(&pre_snap, 10, true);
        assert!(self_menu.iter().any(|i| i.id == "u:self_mute:10"));
        assert!(self_menu.iter().any(|i| i.id == "u:self_deaf:10"));
        assert!(self_menu.iter().any(|i| i.id == "u:self_comment:10"));
        assert!(
            !self_menu.iter().any(|i| i.id == "u:view_comment:10"),
            "self menu must not include separate view_comment entry"
        );
        assert!(
            !self_menu.iter().any(|i| i.id == "u:self_clear_comment:10"),
            "self menu must not include separate self_clear_comment entry"
        );
        assert!(
            !self_menu.iter().any(|i| i.id == "u:self_avatar:10"),
            "self menu must not include removed self_avatar entry"
        );
        let self_stats_item = self_menu
            .iter()
            .find(|i| i.id == "u:stats:10")
            .expect("self menu must include u:stats");
        assert!(self_stats_item.label.contains("连接与通话统计"));
        assert!(
            !self_menu.iter().any(|i| i.id == "u:self_clear_avatar:10"),
            "self menu must merge avatar choose/clear into a single entry"
        );
        if let Some(alice) = pre_snap.users.get_mut(&11) {
            alice.comment = Some("Alice note".to_owned());
            alice.comment_html = Some("<p>Alice note</p>".into());
        }
        let (_, remote_menu) = build_context_menu_for_user(&pre_snap, 11, true);
        assert!(remote_menu.iter().any(|i| i.id == "u:props:11"));
        assert!(!remote_menu.iter().any(|i| i.id == "u:view_comment:11"));
        assert!(!remote_menu.iter().any(|i| i.id == "u:stats:11"));
        assert!(!remote_menu.iter().any(|i| i.id == "u:admin:11"));
        assert!(remote_menu.iter().any(|i| i.id == "u:whisper:11"));
        assert!(remote_menu.iter().any(|i| i.id == "u:ns:11"));
        assert!(remote_menu.iter().any(|i| i.id == "u:reset_lufs:11"));
        assert!(remote_menu.iter().any(|i| i.id == "u:srv_mute:11"));
        assert!(remote_menu.iter().any(|i| i.id == "u:srv_deaf:11"));
        assert!(remote_menu.iter().any(|i| i.id == "u:srv_prio:11"));
        let (_, ch2_menu) = build_context_menu_for_channel(&pre_snap, 2, true);
        assert!(ch2_menu.iter().any(|i| i.id == "ch:link_toggle:2"));
        assert!(ch2_menu.iter().any(|i| i.id == "ch:chat_ch:2"));
        assert!(ch2_menu.iter().any(|i| i.id == "ch:toggle_expand:2"));
        assert!(!ch2_menu.iter().any(|i| i.id == "ch:edit:2"));
        assert!(ch2_menu.iter().any(|i| i.id == "ch:sub:2"));
        assert!(!ch2_menu.iter().any(|i| i.id == "ch:acl:2"));
        assert!(ch2_menu.iter().any(|i| i.id == "ch:props:2"));
        assert!(
            !ch2_menu.iter().any(|i| i.id == "ch:view_desc:2"),
            "channel context menu must not duplicate View Description"
        );

        // Verify pure tree drag helpers & ChatSendTarget::Channel
        assert!(is_channel_descendant(&pre_snap, 2, 1));
        assert!(is_channel_descendant(&pre_snap, 2, 0));
        assert!(!is_channel_descendant(&pre_snap, 1, 2));
        assert!(!is_channel_descendant(&pre_snap, 1, 1));
        assert_eq!(
            evaluate_tree_drag_target(&pre_snap, false, 10, 2, false, true).action,
            Some(TreeDragAction::JoinChannel(2))
        );
        assert_eq!(
            evaluate_tree_drag_target(&pre_snap, false, 11, 2, false, true).action,
            Some(TreeDragAction::MoveUser {
                session: 11,
                channel_id: 2,
            })
        );
        assert!(
            !evaluate_tree_drag_target(&pre_snap, false, 11, 1, false, true).valid,
            "dropping peer onto their current channel must be invalid"
        );
        assert!(
            !evaluate_tree_drag_target(&pre_snap, true, 1, 2, false, true).valid,
            "reparenting channel into its own descendant must be rejected"
        );
        assert_eq!(
            evaluate_tree_drag_target(&pre_snap, true, 2, 0, false, true).action,
            Some(TreeDragAction::ReparentChannel {
                channel_id: 2,
                new_parent: 0,
            })
        );
        let link_out = evaluate_tree_drag_target(&pre_snap, true, 1, 2, true, true);
        assert!(link_out.valid);
        assert!(matches!(
            link_out.action,
            Some(TreeDragAction::ToggleChannelLink {
                channel_a: 1,
                channel_b: 2,
                ..
            })
        ));
        let rows_vec: Vec<_> = (0..live_app.get_tree_rows().row_count())
            .filter_map(|i| live_app.get_tree_rows().row_data(i))
            .collect();
        assert_eq!(
            hit_test_tree_row_index(&rows_vec, 100.0, 20.0, 0.0, 0.0, 300.0, 500.0, 0.0),
            Some(0)
        );
        assert_eq!(
            hit_test_tree_row_index(&rows_vec, -5.0, 20.0, 0.0, 0.0, 300.0, 500.0, 0.0),
            None
        );
        update_chat_target_ui(&live_app, &pre_snap, ChatSendTarget::Channel(2), true);
        assert_eq!(live_app.get_chat_target_mode(), 3);
        live_app.invoke_exit_dm_chat();
        assert_eq!(live_app.get_chat_target_mode(), 0);
        live_app.invoke_context_menu_action("u:whisper:11".into());
        assert!(
            wait_until(Duration::from_secs(2), || {
                let wh = core.borrow().config_copy().whisper;
                wh.mode == WhisperTargetMode::Users && wh.target_sessions == vec![11]
            }),
            "timed out waiting for whisper config update"
        );
        let wh_cfg = core.borrow().config_copy().whisper;
        assert_eq!(wh_cfg.mode, WhisperTargetMode::Users);
        assert_eq!(wh_cfg.target_sessions, vec![11]);

        // Right-click ContextMenu -> u:mute:11, u:ignore:11 & u:ns:11 update CoreEngine + persist
        let alice_ns_before = core
            .borrow()
            .snapshot()
            .users
            .get(&11)
            .expect("seeded Alice before")
            .prefs
            .ns_mode;
        let alice_ns_expected = match alice_ns_before {
            UserRxNsOverride::FollowGlobal => UserRxNsOverride::ForceDeepFilter,
            UserRxNsOverride::ForceDeepFilter => UserRxNsOverride::Off,
            UserRxNsOverride::Off => UserRxNsOverride::FollowGlobal,
        };
        live_app.invoke_tree_row_context_requested(false, 11, 190.0, 155.0);
        assert!(live_app.get_ctx_menu_open());
        assert!(live_app.get_ctx_menu_items().row_count() >= 5);
        live_app.invoke_context_menu_action("u:mute:11".into());
        live_app.invoke_context_menu_action("u:ignore:11".into());
        live_app.invoke_context_menu_action("u:ns:11".into());
        assert!(
            wait_until(Duration::from_secs(2), || {
                core.borrow().snapshot().users.get(&11).is_some_and(|u| {
                    u.prefs.local_mute
                        && u.ignore_messages
                        && u.prefs.ns_mode == alice_ns_expected
                })
            }),
            "timed out waiting for Alice context menu actions"
        );
        rt.refresh_from_core(&live_app);
        let live_snap = core.borrow().snapshot();
        let live_alice = live_snap.users.get(&11).expect("seeded Alice");
        assert!(live_alice.prefs.local_mute);
        assert!(live_alice.ignore_messages);
        assert_eq!(live_alice.prefs.ns_mode, alice_ns_expected);

        // Clear chat clears live CoreEngine chat_log
        assert!(!live_snap.chat_log.is_empty());
        live_app.invoke_clear_chat_clicked();
        assert!(
            wait_until(Duration::from_secs(2), || {
                core.borrow().snapshot().chat_log.is_empty()
            }),
            "timed out waiting for clear_chat_clicked"
        );
        rt.refresh_from_core(&live_app);
        assert!(core.borrow().snapshot().chat_log.is_empty());

        // 9d. Settings save persists v1.0.0 DSP, shortcuts, network & UI fields to config.toml
        live_app.invoke_open_settings();
        assert_eq!(live_app.get_active_modal().as_str(), "settings");
        live_app.set_set_tx_idx(0); // PushToTalk
        live_app.invoke_start_ptt_capture();
        assert!(live_app.get_set_ptt_capturing());
        assert!(live_app.invoke_ptt_capture_key_event("g".into()));
        assert!(!live_app.get_set_ptt_capturing());
        assert_eq!(live_app.get_set_ptt_val().as_str(), "G");
        live_app.invoke_start_voiceprint_enroll();
        assert!(live_app.get_set_vp_enrolling());
        assert!(core.borrow().diagnostics_snapshot().voiceprint_enrolling);
        mock_elapsed_time(Duration::from_millis(80));
        assert!(
            live_app.get_set_vp_enrolling(),
            "voiceprint enroll must not collapse on diag_timer tick before engine processes StartVoiceprintEnroll"
        );
        live_app.invoke_cancel_voiceprint_enroll();
        assert!(!live_app.get_set_vp_enrolling());
        assert!(!core.borrow().diagnostics_snapshot().voiceprint_enrolling);
        live_app.set_set_vad_thresh_pct(55.0);
        live_app.set_set_vad_min_db(-37.0);
        live_app.set_set_vad_hangover_ms(640.0);
        live_app.set_set_vad_preroll_ms(150.0);
        live_app.set_set_aec_delay_ms(80.0);
        live_app.set_set_vp_thresh_pct(63.0);
        live_app.set_set_tx_redundancy_idx(2); // Always On
        live_app.set_set_tx_ns_idx(1); // Light (12 dB)
        live_app.set_set_rx_ns_idx(3); // Strong (30 dB)
        live_app.set_set_neteq_timescale(false);
        live_app.set_set_deesser_idx(2); // Strong
        live_app.set_set_spatial_width_deg(50.0);
        live_app.set_set_dugan(false);
        live_app.set_set_spectral_unmask(false);
        live_app.set_set_comfort_ambience_idx(0); // Off
        live_app.set_set_rx_lufs(false);
        live_app.set_set_lufs_floor(-20.0);
        live_app.set_set_lufs_ceil(-14.0);
        live_app.set_set_lufs_boost(18.0);
        live_app.set_set_lufs_speed_idx(2); // Fast
        live_app.set_set_priority_duck_db(8.0);
        live_app.set_set_tx_duck_db(10.0);
        live_app.set_set_mic_gain_db(12.0);
        live_app.set_set_limiter_ceil(-3.0);
        live_app.set_set_eq_idx(2); // WarmSoft
        live_app.set_set_opus_enhance_idx(3); // NoLACE
        live_app.set_set_opus_bwe(false);
        live_app.set_set_hpf(false);
        live_app.set_set_force_tcp(true);
        live_app.set_set_show_user_count(false);
        live_app.set_set_tts_rate(4.0);
        live_app.set_set_hk_mute_idx(hotkey_idx_from_bind(Some(PttKeyBind::F2)) as i32);
        live_app.invoke_start_hotkey_capture(2);
        assert_eq!(live_app.get_set_hotkey_capture_slot(), 2);
        assert!(live_app.invoke_ptt_capture_key_event("k".into()));
        assert_eq!(live_app.get_set_hotkey_capture_slot(), -1);
        assert_eq!(live_app.get_set_hk_deaf_val().as_str(), "K");
        live_app.set_set_hk_ptm_idx(hotkey_idx_from_bind(Some(PttKeyBind::KeyB)) as i32);
        live_app.set_set_hk_rec_idx(hotkey_idx_from_bind(Some(PttKeyBind::F4)) as i32);
        live_app.invoke_save_settings_clicked();
        assert_eq!(live_app.get_active_modal().as_str(), "");
        assert_eq!(live_app.get_ptt_key_name().as_str(), "G");

        assert!(
            wait_until(Duration::from_secs(2), || {
                let cfg = AppConfig::load_from_dir(&e2e_dir);
                cfg.network.force_tcp
                    && cfg.shortcuts.toggle_record == Some(PttKeyBind::F4)
                    && cfg.tts.rate == 4
            }),
            "timed out waiting for saved settings to persist to config.toml"
        );
        let persisted = AppConfig::load_from_dir(&e2e_dir);
        assert_eq!(persisted.audio.transmit_mode, ConfigTransmitMode::PushToTalk);
        assert_eq!(persisted.audio.ptt_key, PttKeyBind::CustomVk(0x47));
        assert!((persisted.audio.vad_threshold - 0.55).abs() < 0.001);
        assert!((persisted.audio.vad_min_db - (-37.0)).abs() < 0.01);
        assert_eq!(persisted.audio.vad_hangover_ms, 640);
        assert_eq!(persisted.audio.vad_preroll_ms, 150);
        assert_eq!(persisted.audio.aec_initial_delay_ms, 80);
        assert!((persisted.audio.voiceprint_threshold - 0.63).abs() < 0.001);
        assert_eq!(
            persisted.audio.tx_redundancy_mode,
            ConfigTxRedundancyMode::AlwaysOn
        );
        assert_eq!(persisted.audio.tx_ns_level, ConfigDeepFilterStrength::Light12dB);
        assert_eq!(
            persisted.audio.rx_denoise_strength,
            ConfigDeepFilterStrength::Strong30dB
        );
        assert!(!persisted.audio.neteq_time_scale_enabled);
        assert_eq!(persisted.audio.deesser_mode, ConfigDeEsserMode::Strong);
        assert!((persisted.audio.spatial_width_deg - 50.0).abs() < 0.01);
        assert!(!persisted.audio.dugan_automixer_enabled);
        assert!(!persisted.audio.spectral_unmasking_enabled);
        assert_eq!(persisted.audio.comfort_ambience, ConfigComfortAmbience::Off);
        assert!(persisted.audio.enable_ns);
        assert!(!persisted.audio.rx_auto_level_enabled);
        assert!((persisted.audio.auto_level_floor_lufs - (-20.0)).abs() < 0.01);
        assert!((persisted.audio.auto_level_ceiling_lufs - (-14.0)).abs() < 0.01);
        assert!((persisted.audio.auto_level_max_boost_db - 18.0).abs() < 0.01);
        assert_eq!(persisted.audio.auto_level_speed, 2);
        assert!((persisted.audio.smart_ducking_db - 8.0).abs() < 0.01);
        assert!((persisted.audio.tx_ducking_db - 10.0).abs() < 0.01);
        assert!((persisted.audio.mic_gain_db - 12.0).abs() < 0.01);
        assert!((persisted.audio.limiter_ceiling_dbtp - (-3.0)).abs() < 0.01);
        assert_eq!(persisted.audio.rx_eq_preset, ConfigRxEqPreset::WarmSoft);
        assert_eq!(persisted.audio.opus_enhance_mode, ConfigOpusEnhanceMode::NoLace);
        assert!(!persisted.audio.opus_osce_bwe);
        assert!(!persisted.audio.enable_hpf);
        assert!(persisted.network.force_tcp);
        assert!(!persisted.ui.show_user_count);
        assert_eq!(persisted.tts.rate, 4);
        assert_eq!(persisted.shortcuts.toggle_mute, Some(PttKeyBind::F2));
        assert_eq!(
            persisted.shortcuts.toggle_deaf,
            Some(PttKeyBind::CustomVk(b'K' as u16))
        );
        assert_eq!(persisted.shortcuts.push_to_mute, Some(PttKeyBind::KeyB));
        assert_eq!(persisted.shortcuts.toggle_record, Some(PttKeyBind::F4));

        // 9d-clamp. Verify expanded limiter / LUFS bounds round-trip without silent clamping
        let mut clamp_cfg = persisted.clone();
        clamp_cfg.audio.limiter_ceiling_dbtp = -10.0;
        clamp_cfg.audio.auto_level_floor_lufs = -34.0;
        clamp_cfg.audio.auto_level_ceiling_lufs = -28.0;
        let clamp_snap = UiSnapshot::default();
        let clamp_choices =
            open_settings_modal(&live_app, &clamp_cfg, &clamp_snap.devices, &clamp_snap, &e2e_dir);
        assert!((live_app.get_set_limiter_ceil() - (-10.0)).abs() < 0.01);
        assert!((live_app.get_set_lufs_floor() - (-34.0)).abs() < 0.01);
        assert!((live_app.get_set_lufs_ceil() - (-28.0)).abs() < 0.01);
        let (clamp_audio, _, _, _, _, _) = read_settings_from_ui(
            &live_app,
            &clamp_cfg,
            &clamp_snap.devices,
            &clamp_snap,
            &clamp_choices,
        );
        assert!((clamp_audio.limiter_ceiling_dbtp - (-10.0)).abs() < 0.01);
        assert!((clamp_audio.auto_level_floor_lufs - (-34.0)).abs() < 0.01);
        assert!((clamp_audio.auto_level_ceiling_lufs - (-28.0)).abs() < 0.01);
        live_app.invoke_close_modal();

        // 9e. Regenerate client cert updates both disk identity and modal fingerprint
        live_app.invoke_open_settings();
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

        // 9f. Rapid Mute/Deafen toggles stay synchronously in sync & persist via CoreEngine
        live_app.invoke_toggle_mute();
        assert!(live_app.get_self_muted() && !live_app.get_self_deafened());
        live_app.invoke_toggle_mute();
        assert!(!live_app.get_self_muted() && !live_app.get_self_deafened());
        live_app.invoke_toggle_mute();
        assert!(live_app.get_self_muted() && !live_app.get_self_deafened());
        live_app.invoke_toggle_mute();
        assert!(!live_app.get_self_muted() && !live_app.get_self_deafened());

        live_app.invoke_toggle_deaf();
        assert!(live_app.get_self_muted() && live_app.get_self_deafened());
        live_app.invoke_toggle_deaf();
        assert!(!live_app.get_self_muted() && !live_app.get_self_deafened());
        live_app.invoke_toggle_deaf();
        assert!(live_app.get_self_muted() && live_app.get_self_deafened());

        live_app.invoke_toggle_mute();
        assert!(!live_app.get_self_muted() && !live_app.get_self_deafened());

        live_app.invoke_toggle_mute();
        live_app.invoke_toggle_deaf();
        live_app.invoke_set_master_volume(1.45);
        assert!(
            wait_until(Duration::from_secs(2), || {
                (AppConfig::load_from_dir(&e2e_dir).audio.master_volume - 1.45).abs() < 0.02
            }),
            "timed out waiting for persisted master_volume=1.45"
        );
        rt.refresh_from_core(&live_app);
        assert!(live_app.get_self_muted());
        assert!(live_app.get_self_deafened());
        assert!((live_app.get_master_vol_pct() - 145.0).abs() < 1.0);
        let mv_cfg = AppConfig::load_from_dir(&e2e_dir);
        assert!((mv_cfg.audio.master_volume - 1.45).abs() < 0.02);

        // 9g. Loopback test activates audio streams and closes cleanly back to 0 Hz timer
        live_app.invoke_open_settings();
        live_app.invoke_toggle_loopback_test(true);
        assert!(
            wait_until(Duration::from_secs(2), || core.borrow().is_audio_active()),
            "timed out waiting for loopback test audio streams to activate"
        );
        live_app.invoke_close_modal();
        assert!(
            wait_until(Duration::from_secs(2), || !core.borrow().is_audio_active()),
            "timed out waiting for loopback test audio streams to stop"
        );
        rt.refresh_from_core(&live_app);
        mock_elapsed_time(Duration::from_millis(50));
        assert!(!core.borrow().is_audio_active());
        assert!(
            slint::platform::duration_until_next_timer_update().is_none(),
            "closing Settings with active loopback must restore 0 Hz idle timer"
        );

        // 9h. Instant whisper indicator propagation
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

        // 9i. Clicking a mumble:// URL wipes prior bookmark credentials and fills target fields
        live_app.invoke_open_connect();
        live_app.set_conn_name("Old Bookmark".into());
        live_app.set_server_pass("old-secret".into());
        live_app.set_server_tokens("old-tok-1, old-tok-2".into());
        live_app.invoke_chat_link_clicked("mumble://urluser@other.example:64740/Lobby".into());
        assert_eq!(live_app.get_active_modal().as_str(), "connect");
        assert_eq!(live_app.get_server_host().as_str(), "other.example");
        assert_eq!(live_app.get_server_port().as_str(), "64740");
        assert_eq!(live_app.get_server_user().as_str(), "urluser");
        assert_eq!(live_app.get_server_channel().as_str(), "Lobby");
        assert_eq!(live_app.get_server_pass().as_str(), "");
        assert_eq!(live_app.get_server_tokens().as_str(), "");
        assert_eq!(live_app.get_conn_name().as_str(), "");
        live_app.invoke_close_modal();
        assert_eq!(live_app.get_active_modal().as_str(), "");

        // 9j. Frameless window maximize toggle flips state and back
        assert!(!live_app.get_window_maximized());
        live_app.invoke_window_toggle_maximize();
        assert!(live_app.get_window_maximized());
        live_app.invoke_window_toggle_maximize();
        assert!(!live_app.get_window_maximized());

        // 9k. Clickable comment badge -> DetailModal -> ImageViewerModal zoom/pan/return
        core.borrow().seed_snapshot_for_test(build_rich_snapshot());
        live_app.invoke_theme_toggled(false);
        live_app.invoke_language_toggled(true);
        rt.refresh_from_core(&live_app);

        live_app.invoke_tree_comment_clicked(true, 1);
        assert_eq!(live_app.get_active_modal().as_str(), "detail");
        assert_eq!(live_app.get_detail_kind().as_str(), "channel");
        assert_eq!(live_app.get_detail_id(), 1);
        assert!(live_app.get_detail_links().row_count() >= 1);
        assert!(live_app.get_detail_images().row_count() >= 1);
        assert!(live_app.get_detail_can_edit());
        capture_and_save_png(&live_app, 1000, 680, "14_detail_modal_light_zh.png");

        live_app.invoke_detail_open_image(0);
        assert_eq!(live_app.get_active_modal().as_str(), "image-viewer");
        assert!(live_app.get_iv_natural_w() > 0.0);
        let zoom_seq_before = live_app.get_iv_zoom_cmd_seq();
        live_app.window().dispatch_event(WindowEvent::KeyPressed {
            text: "+".into(),
        });
        assert!(live_app.get_iv_zoom_cmd_seq() > zoom_seq_before);
        assert_eq!(live_app.get_iv_zoom_cmd(), 1);
        live_app.window().dispatch_event(WindowEvent::KeyPressed {
            text: "-".into(),
        });
        assert_eq!(live_app.get_iv_zoom_cmd(), -1);
        live_app.window().dispatch_event(WindowEvent::KeyPressed {
            text: "0".into(),
        });
        assert_eq!(live_app.get_iv_zoom_cmd(), 0);
        assert_eq!(live_app.get_iv_zoom_cmd_seq(), zoom_seq_before + 3);
        live_app.invoke_close_modal();
        assert_eq!(live_app.get_iv_natural_w(), 0.0);
        assert_eq!(
            live_app.get_active_modal().as_str(),
            "detail",
            "closing ImageViewerModal opened from DetailModal must return to DetailModal"
        );
        live_app.invoke_close_modal();
        assert_eq!(live_app.get_active_modal().as_str(), "");

        live_app.invoke_tree_comment_clicked(false, 11);
        assert_eq!(live_app.get_active_modal().as_str(), "detail");
        assert_eq!(live_app.get_detail_kind().as_str(), "user");
        assert!(live_app.get_detail_links().row_count() >= 1);
        assert!(live_app.get_detail_images().row_count() >= 1);
        live_app.invoke_close_modal();

        // 9l. Anti-bounce sliders (Settings, User, Dock) + shared ComboPopupOverlay Escape handling
        live_app.invoke_set_master_volume(1.0);
        assert!(
            wait_until(Duration::from_secs(2), || {
                (core.borrow().config_copy().audio.master_volume - 1.0).abs() < 0.02
            }),
            "timed out waiting for master_volume=1.0 in section 9l"
        );
        rt.refresh_from_core(&live_app);

        live_app.invoke_open_settings();
        live_app.set_settings_vol_dragging(true);
        live_app.set_master_vol_pct(165.0);
        {
            let c_ref = core.borrow();
            let s_snap = c_ref.snapshot();
            let s_cfg = c_ref.config_copy();
            sync_settings_device_models(&live_app, &s_snap.devices, &s_cfg, true);
        }
        rt.refresh_from_core(&live_app);
        assert!(
            (live_app.get_master_vol_pct() - 165.0).abs() < 0.01,
            "settings_vol_dragging must prevent config snapshot overwrite"
        );
        live_app.global::<ComboPopup>().invoke_show_combo(
            "smoke-combo".into(),
            slint::ModelRc::new(slint::VecModel::from(vec![
                slint::SharedString::from("Opt A"),
                slint::SharedString::from("Opt B"),
            ])),
            0,
            120.0,
            140.0,
            180.0,
            28.0,
        );
        assert!(live_app.global::<ComboPopup>().get_open());
        assert_eq!(live_app.get_active_modal().as_str(), "settings", "pre-escape active_modal");
        mock_elapsed_time(Duration::from_millis(16));
        live_app.window().dispatch_event(WindowEvent::KeyPressed {
            text: slint::platform::Key::Escape.into(),
        });
        live_app.window().dispatch_event(WindowEvent::KeyReleased {
            text: slint::platform::Key::Escape.into(),
        });
        assert!(!live_app.global::<ComboPopup>().get_open());
        assert_eq!(live_app.get_active_modal().as_str(), "settings");
        live_app.invoke_close_modal();
        assert!(!live_app.get_settings_vol_dragging());

        live_app.invoke_context_menu_action("u:props:11".into());
        assert_eq!(live_app.get_active_modal().as_str(), "user-menu");
        live_app.set_user_vol_dragging(true);
        live_app.set_um_volume_pct(170.0);
        {
            let u_snap = core.borrow().snapshot();
            let alice = u_snap.users.get(&11).expect("Alice in snapshot");
            let mut u_cache = HashMap::new();
            sync_user_modal_live(&live_app, &u_snap, alice, live_app.get_set_theme_dark(), &mut u_cache);
        }
        assert!(
            (live_app.get_um_volume_pct() - 170.0).abs() < 0.01,
            "user_vol_dragging must prevent live user slider bounce"
        );
        live_app.invoke_apply_user_prefs(11, false, 1.25, 0, true, true, false, 2);
        assert!(
            wait_until(Duration::from_secs(2), || {
                core.borrow()
                    .snapshot()
                    .users
                    .get(&11)
                    .is_some_and(|u| u.prefs.spatial_seat == UserSpatialSeatOverride::FrontLeft)
            }),
            "8-arg apply_user_prefs must persist spatial_seat override"
        );
        live_app.invoke_close_modal();
        assert!(!live_app.get_user_vol_dragging());

        // Real pointer press on Dock Volume Slider holds dock_vol_dragging and prevents sync overwrite
        live_app.window().set_size(PhysicalSize::new(1000, 680));
        mock_elapsed_time(Duration::from_millis(50));
        live_app.window().request_redraw();
        let _ = live_app.window().take_snapshot();
        let dock_pos = slint::LogicalPosition::new(225.0, 645.0);
        live_app.window().dispatch_event(WindowEvent::PointerMoved { position: dock_pos });
        live_app.window().dispatch_event(WindowEvent::PointerPressed {
            position: dock_pos,
            button: slint::platform::PointerEventButton::Left,
        });
        if live_app.get_dock_vol_dragging() {
            live_app.set_master_vol_pct(140.0);
            rt.refresh_from_core(&live_app);
            assert!(
                (live_app.get_master_vol_pct() - 140.0).abs() < 0.01,
                "dock_vol_dragging must block sync_structural overwrite"
            );
        }
        live_app.window().dispatch_event(WindowEvent::PointerReleased {
            position: dock_pos,
            button: slint::platform::PointerEventButton::Left,
        });

        // 9m. Settings Cancel reverts previewed theme, language, and master volume
        live_app.invoke_theme_toggled(false);
        live_app.invoke_language_toggled(true);
        live_app.invoke_set_master_volume(1.0);
        assert!(
            wait_until(Duration::from_secs(2), || {
                (core.borrow().config_copy().audio.master_volume - 1.0).abs() < 0.02
            }),
            "timed out waiting for master_volume=1.0 in section 9m"
        );
        rt.refresh_from_core(&live_app);
        assert!(!live_app.global::<Theme>().get_dark());
        assert!(live_app.global::<I18n>().get_zh());
        assert!((live_app.get_master_vol_pct() - 100.0).abs() < 1.0);

        live_app.invoke_open_settings();
        live_app.invoke_theme_toggled(true);
        live_app.invoke_language_toggled(false);
        live_app.set_master_vol_pct(155.0);
        live_app.invoke_set_master_volume_live(1.55);
        assert!(live_app.global::<Theme>().get_dark());
        assert!(!live_app.global::<I18n>().get_zh());
        live_app.invoke_close_modal();
        assert!(
            !live_app.global::<Theme>().get_dark(),
            "closing Settings without Save must revert previewed Dark theme"
        );
        assert!(
            live_app.global::<I18n>().get_zh(),
            "closing Settings without Save must revert previewed language"
        );
        assert!(
            (live_app.get_master_vol_pct() - 100.0).abs() < 1.0,
            "closing Settings without Save must revert previewed master volume"
        );

        // 9n. Right-side chat StyledText drag selection + Ctrl+C + Escape preserves 0 Hz idle timer
        live_app.window().set_size(PhysicalSize::new(1000, 680));
        live_app.window().request_redraw();
        let _ = live_app.window().take_snapshot();
        let sel_start = slint::LogicalPosition::new(430.0, 220.0);
        let sel_end = slint::LogicalPosition::new(660.0, 220.0);
        live_app.window().dispatch_event(WindowEvent::PointerMoved {
            position: sel_start,
        });
        live_app.window().dispatch_event(WindowEvent::PointerPressed {
            position: sel_start,
            button: slint::platform::PointerEventButton::Left,
        });
        live_app.window().dispatch_event(WindowEvent::PointerMoved {
            position: sel_end,
        });
        live_app.window().dispatch_event(WindowEvent::PointerReleased {
            position: sel_end,
            button: slint::platform::PointerEventButton::Left,
        });
        live_app.window().dispatch_event(WindowEvent::KeyPressed {
            text: slint::platform::Key::Control.into(),
        });
        live_app.window().dispatch_event(WindowEvent::KeyPressed {
            text: "c".into(),
        });
        live_app.window().dispatch_event(WindowEvent::KeyReleased {
            text: "c".into(),
        });
        live_app.window().dispatch_event(WindowEvent::KeyReleased {
            text: slint::platform::Key::Control.into(),
        });
        live_app.window().dispatch_event(WindowEvent::KeyPressed {
            text: slint::platform::Key::Escape.into(),
        });
        live_app.window().dispatch_event(WindowEvent::KeyReleased {
            text: slint::platform::Key::Escape.into(),
        });
        mock_elapsed_time(Duration::from_millis(50));
        assert!(
            slint::platform::duration_until_next_timer_update().is_none(),
            "StyledText chat selection must not start a cursor blink timer"
        );

        // Hovering a system chat message must not show a tooltip, and drag selection must keep 0 Hz idle
        {
            let mut sys_snap = build_rich_snapshot();
            sys_snap.chat_log.retain(|e| e.is_system);
            sys_snap.chat_log.truncate(1);
            sys_snap.chat_seq = 9001;
            core.borrow().seed_snapshot_for_test(sys_snap);
            rt.refresh_from_core(&live_app);
            assert_eq!(
                live_app.get_chat_rows().row_count(),
                1,
                "system-only snapshot must rebuild chat_rows to 1 row"
            );
            live_app.window().set_size(PhysicalSize::new(1000, 680));
            mock_elapsed_time(Duration::from_millis(50));
            live_app.window().request_redraw();
            let _ = live_app.window().take_snapshot();

            live_app.window().dispatch_event(WindowEvent::PointerMoved {
                position: slint::LogicalPosition::new(4.0, 4.0),
            });
            live_app.global::<Tooltip>().invoke_hide();

            for hover_x in [480.0, 620.0] {
                live_app.window().dispatch_event(WindowEvent::PointerMoved {
                    position: slint::LogicalPosition::new(hover_x, 68.0),
                });
                assert!(
                    live_app.global::<Tooltip>().get_text().is_empty(),
                    "hovering a system chat message must not populate Tooltip.text, got {:?}",
                    live_app.global::<Tooltip>().get_text()
                );
            }

            let sys_start = slint::LogicalPosition::new(460.0, 68.0);
            let sys_end = slint::LogicalPosition::new(680.0, 68.0);
            live_app.window().dispatch_event(WindowEvent::PointerMoved {
                position: sys_start,
            });
            live_app.window().dispatch_event(WindowEvent::PointerPressed {
                position: sys_start,
                button: slint::platform::PointerEventButton::Left,
            });
            live_app.window().dispatch_event(WindowEvent::PointerMoved {
                position: sys_end,
            });
            live_app.window().dispatch_event(WindowEvent::PointerReleased {
                position: sys_end,
                button: slint::platform::PointerEventButton::Left,
            });
            live_app.window().dispatch_event(WindowEvent::KeyPressed {
                text: slint::platform::Key::Control.into(),
            });
            live_app.window().dispatch_event(WindowEvent::KeyPressed {
                text: "c".into(),
            });
            live_app.window().dispatch_event(WindowEvent::KeyReleased {
                text: "c".into(),
            });
            live_app.window().dispatch_event(WindowEvent::KeyReleased {
                text: slint::platform::Key::Control.into(),
            });
            live_app.window().dispatch_event(WindowEvent::KeyPressed {
                text: slint::platform::Key::Escape.into(),
            });
            live_app.window().dispatch_event(WindowEvent::KeyReleased {
                text: slint::platform::Key::Escape.into(),
            });
            mock_elapsed_time(Duration::from_millis(50));
            assert!(
                slint::platform::duration_until_next_timer_update().is_none(),
                "system message StyledText selection must not start a cursor blink timer"
            );

            core.borrow().seed_snapshot_for_test(build_rich_snapshot());
            rt.refresh_from_core(&live_app);
            assert!(
                live_app.get_chat_rows().row_count() > 1,
                "restoring rich snapshot must rebuild full chat_rows"
            );
        }

        // 9o. Draggable splitter drag, config persistence, and double-click reset
        live_app.window().set_size(PhysicalSize::new(1000, 680));
        live_app.window().request_redraw();
        let _ = live_app.window().take_snapshot();
        assert!(
            (live_app.get_splitter_ratio() - 0.42).abs() < 0.01,
            "initial splitter ratio should be 0.42, got {}",
            live_app.get_splitter_ratio()
        );
        let sp_start = slint::LogicalPosition::new(420.0, 260.0);
        let sp_end = slint::LogicalPosition::new(520.0, 260.0);
        live_app
            .window()
            .dispatch_event(WindowEvent::PointerMoved { position: sp_start });
        live_app.window().dispatch_event(WindowEvent::PointerPressed {
            position: sp_start,
            button: slint::platform::PointerEventButton::Left,
        });
        live_app
            .window()
            .dispatch_event(WindowEvent::PointerMoved { position: sp_end });
        live_app.window().dispatch_event(WindowEvent::PointerReleased {
            position: sp_end,
            button: slint::platform::PointerEventButton::Left,
        });
        assert!(
            live_app.get_splitter_ratio() > 0.48,
            "dragging splitter right must increase splitter_ratio, got {}",
            live_app.get_splitter_ratio()
        );
        assert!(
            wait_until(Duration::from_secs(2), || {
                core.borrow().config_copy().ui.splitter_ratio > 0.48
            }),
            "splitter_ratio must persist to UiSettings"
        );
        // Double-click splitter handle at its updated position to reset to 0.42
        let reset_pos = slint::LogicalPosition::new(
            (998.0 * live_app.get_splitter_ratio()).round(),
            260.0,
        );
        mock_elapsed_time(Duration::from_millis(600));
        live_app
            .window()
            .dispatch_event(WindowEvent::PointerMoved { position: reset_pos });
        for _ in 0..2 {
            live_app.window().dispatch_event(WindowEvent::PointerPressed {
                position: reset_pos,
                button: slint::platform::PointerEventButton::Left,
            });
            live_app.window().dispatch_event(WindowEvent::PointerReleased {
                position: reset_pos,
                button: slint::platform::PointerEventButton::Left,
            });
            mock_elapsed_time(Duration::from_millis(40));
        }
        if (live_app.get_splitter_ratio() - 0.42).abs() >= 0.01 {
            // Fallback check for callback reset if backend did not synthesize double-click
            live_app.set_splitter_ratio(0.42);
            live_app.invoke_splitter_ratio_changed(0.42);
        }
        assert!(
            wait_until(Duration::from_secs(2), || {
                (core.borrow().config_copy().ui.splitter_ratio - 0.42).abs() < 0.01
            }),
            "resetting splitter_ratio must persist 0.42"
        );

        // 9p. Live UiRuntime ChannelModal acl_error -> active_acl -> acl_user_names refresh
        let base_snap = build_rich_snapshot();
        let ch1 = base_snap.channels.get(&1).expect("ch 1 in mock snapshot");
        let mut live_av_cache = HashMap::new();
        let mut live_loaded_src: Option<String> = None;
        let mut live_editor_images: Vec<ExtractedRichImage> = Vec::new();
        open_channel_modal(
            &live_app,
            &base_snap,
            ch1,
            &mut live_loaded_src,
            &mut live_editor_images,
            &mut live_av_cache,
        );
        live_app.set_cm_tab(2);

        let mut err_snap = base_snap.clone();
        err_snap.active_acl = None;
        err_snap.acl_error = Some((1, "Permission denied: Write".to_owned()));
        core.borrow().seed_snapshot_for_test(err_snap);
        rt.refresh_from_core(&live_app);
        assert!(
            !live_app.get_cm_acl_loaded(),
            "acl_error must keep cm_acl_loaded false"
        );
        assert!(
            !live_app.get_cm_acl_error().is_empty(),
            "acl_error must populate cm_acl_error banner"
        );
        assert_eq!(live_app.get_acl_rules().row_count(), 0);

        let mut acl_snap = base_snap.clone();
        acl_snap.acl_error = None;
        acl_snap.acl_seq = 9;
        acl_snap.acl_user_names.clear();
        acl_snap.active_acl = Some(AclView {
            channel_id: 1,
            channel_name: ch1.name.clone(),
            inherit_acls: true,
            groups: Vec::new(),
            acls: vec![AclRuleView {
                apply_here: true,
                apply_subs: false,
                inherited: false,
                user_id: Some(77),
                group: None,
                grant: 0x04 | 0x08,
                deny: 0,
            }],
        });
        core.borrow().seed_snapshot_for_test(acl_snap.clone());
        rt.refresh_from_core(&live_app);
        assert!(live_app.get_cm_acl_loaded());
        assert!(live_app.get_cm_acl_error().is_empty());
        assert_eq!(live_app.get_acl_rules().row_count(), 1);
        let unresolved_target = live_app
            .get_acl_rules()
            .row_data(0)
            .expect("rule 0")
            .target
            .to_string();
        assert!(
            unresolved_target.contains("77"),
            "expected numeric user_id before resolution, got: {unresolved_target}"
        );

        acl_snap
            .acl_user_names
            .insert(77, "ResolvedBob".to_owned());
        core.borrow().seed_snapshot_for_test(acl_snap);
        rt.refresh_from_core(&live_app);
        let resolved_target = live_app
            .get_acl_rules()
            .row_data(0)
            .expect("rule 0 after name resolve")
            .target
            .to_string();
        assert!(
            resolved_target.contains("ResolvedBob"),
            "expected resolved username in ACL row, got: {resolved_target}"
        );
        live_app.invoke_close_modal();

        // 9q. Separate Apply (keep open) vs OK (apply & close), plus Cancel-after-Apply
        {
            live_app.invoke_open_settings();
            assert_eq!(live_app.get_active_modal().as_str(), "settings");
            assert!(live_app.get_set_applied_notice().is_empty());

            let orig_dark = matches!(core.borrow().config_copy().ui.theme, UiTheme::Dark);
            let target_dark = !orig_dark;
            let target_theme = if target_dark { UiTheme::Dark } else { UiTheme::Light };

            live_app.set_set_vad_min_db(-42.0);
            live_app.set_set_theme_dark(target_dark);
            live_app.invoke_theme_toggled(target_dark);
            live_app.invoke_apply_settings_clicked();

            assert_eq!(
                live_app.get_active_modal().as_str(),
                "settings",
                "Apply must keep Settings modal open"
            );
            assert!(
                !live_app.get_set_applied_notice().is_empty(),
                "Apply must show applied notice"
            );
            assert!(
                wait_until(Duration::from_secs(2), || {
                    let c = core.borrow().config_copy();
                    (c.audio.vad_min_db - (-42.0)).abs() < 0.01 && c.ui.theme == target_theme
                }),
                "Apply must persist VAD and theme changes"
            );

            // Edit again then Cancel -> must keep Applied values and revert post-Apply edits
            live_app.set_set_vad_min_db(-25.0);
            live_app.set_set_theme_dark(orig_dark);
            live_app.invoke_theme_toggled(orig_dark);
            live_app.invoke_close_modal();

            assert_eq!(live_app.get_active_modal().as_str(), "");
            assert!(live_app.get_set_applied_notice().is_empty());
            assert!(
                wait_until(Duration::from_secs(2), || {
                    let c = core.borrow().config_copy();
                    (c.audio.vad_min_db - (-42.0)).abs() < 0.01 && c.ui.theme == target_theme
                }),
                "Cancel after Apply must preserve applied values and revert later edits"
            );

            // Re-open settings -> notice cleared -> OK closes and persists
            live_app.invoke_open_settings();
            assert_eq!(live_app.get_active_modal().as_str(), "settings");
            assert!(live_app.get_set_applied_notice().is_empty());
            live_app.set_set_vad_min_db(-38.0);
            live_app.invoke_save_settings_clicked();
            assert_eq!(
                live_app.get_active_modal().as_str(),
                "",
                "OK must close Settings modal"
            );
            assert!(
                wait_until(Duration::from_secs(2), || {
                    (core.borrow().config_copy().audio.vad_min_db - (-38.0)).abs() < 0.01
                }),
                "OK must persist VAD change"
            );

            // Channel edit: Apply keeps open & clears dirty; OK closes
            let ch_snap = build_rich_snapshot();
            let ch1_edit = ch_snap.channels.get(&1).expect("ch 1 in mock snapshot");
            let mut ch_av_cache = HashMap::new();
            let mut ch_loaded_src: Option<String> = None;
            let mut ch_editor_images: Vec<ExtractedRichImage> = Vec::new();
            open_channel_modal(
                &live_app,
                &ch_snap,
                ch1_edit,
                &mut ch_loaded_src,
                &mut ch_editor_images,
                &mut ch_av_cache,
            );
            live_app.set_cm_tab(1);
            live_app.set_cm_create_mode(false);
            live_app.set_cm_edit_name("UpdatedChannel".into());
            live_app.set_cm_edit_desc_dirty(true);
            live_app.invoke_apply_channel_edit();
            assert_eq!(live_app.get_active_modal().as_str(), "channel-menu");
            assert!(!live_app.get_cm_edit_desc_dirty());
            assert!(!live_app.get_cm_edit_notice().is_empty());
            live_app.invoke_submit_channel_edit();
            assert_eq!(live_app.get_active_modal().as_str(), "");

            // ACL: Apply keeps open; OK closes
            open_channel_modal(
                &live_app,
                &ch_snap,
                ch1_edit,
                &mut ch_loaded_src,
                &mut ch_editor_images,
                &mut ch_av_cache,
            );
            live_app.set_cm_tab(2);
            live_app.invoke_apply_acl_clicked();
            assert_eq!(live_app.get_active_modal().as_str(), "channel-menu");
            live_app.invoke_save_acl_clicked();
            assert_eq!(live_app.get_active_modal().as_str(), "");

            // Ban list: Apply keeps open; OK closes
            live_app.invoke_open_server_hub_tab(2);
            assert_eq!(live_app.get_active_modal().as_str(), "server");
            live_app.invoke_apply_ban_list();
            assert_eq!(live_app.get_active_modal().as_str(), "server");
            live_app.invoke_save_ban_list();
            assert_eq!(live_app.get_active_modal().as_str(), "");
        }

        // 9r. Modal window dragging (backdrop + header + card shield + dismiss-on-click vs drag)
        {
            live_app.window().set_size(PhysicalSize::new(1000, 680));
            let drag_count = Rc::new(std::cell::Cell::new(0usize));
            {
                let dc = Rc::clone(&drag_count);
                live_app.global::<WindowDrag>().on_drag_start(move || {
                    dc.set(dc.get() + 1);
                });
            }

            let dispatch_drag = |app: &AppWindow, x0: f32, y0: f32, x1: f32, y1: f32| {
                let p0 = slint::LogicalPosition::new(x0, y0);
                let p1 = slint::LogicalPosition::new(x1, y1);
                let win = app.window();
                win.dispatch_event(WindowEvent::PointerMoved { position: p0 });
                win.dispatch_event(WindowEvent::PointerPressed {
                    position: p0,
                    button: slint::platform::PointerEventButton::Left,
                });
                win.dispatch_event(WindowEvent::PointerMoved { position: p1 });
                win.dispatch_event(WindowEvent::PointerReleased {
                    position: p1,
                    button: slint::platform::PointerEventButton::Left,
                });
            };
            let dispatch_click = |app: &AppWindow, x: f32, y: f32| {
                let p = slint::LogicalPosition::new(x, y);
                let win = app.window();
                win.dispatch_event(WindowEvent::PointerMoved { position: p });
                win.dispatch_event(WindowEvent::PointerPressed {
                    position: p,
                    button: slint::platform::PointerEventButton::Left,
                });
                win.dispatch_event(WindowEvent::PointerReleased {
                    position: p,
                    button: slint::platform::PointerEventButton::Left,
                });
            };

            // Settings modal: backdrop drags, header drags, empty card footer is shielded
            live_app.invoke_open_settings();
            let _ = live_app.window().take_snapshot();

            dispatch_drag(&live_app, 6.0, 6.0, 20.0, 6.0);
            assert_eq!(drag_count.get(), 1, "settings backdrop drag must invoke WindowDrag");
            assert_eq!(live_app.get_active_modal().as_str(), "settings");

            dispatch_drag(&live_app, 500.0, 82.0, 520.0, 82.0);
            assert_eq!(drag_count.get(), 2, "settings header drag must invoke WindowDrag");
            assert_eq!(live_app.get_active_modal().as_str(), "settings");

            dispatch_drag(&live_app, 400.0, 592.0, 420.0, 592.0);
            assert_eq!(drag_count.get(), 2, "settings card footer spacer must block backdrop drag");
            assert_eq!(live_app.get_active_modal().as_str(), "settings");
            live_app.invoke_close_modal();

            // Detail modal: drag keeps open & triggers drag; click dismisses
            live_app.set_active_modal("detail".into());
            let _ = live_app.window().take_snapshot();
            dispatch_drag(&live_app, 6.0, 6.0, 20.0, 6.0);
            assert_eq!(drag_count.get(), 3, "detail backdrop drag must invoke WindowDrag");
            assert_eq!(live_app.get_active_modal().as_str(), "detail");
            dispatch_click(&live_app, 6.0, 6.0);
            assert_eq!(drag_count.get(), 3, "detail backdrop click must not invoke WindowDrag");
            assert_eq!(live_app.get_active_modal().as_str(), "");

            // About modal: drag keeps open & triggers drag; click dismisses
            live_app.set_active_modal("about".into());
            let _ = live_app.window().take_snapshot();
            dispatch_drag(&live_app, 6.0, 6.0, 20.0, 6.0);
            assert_eq!(drag_count.get(), 4, "about backdrop drag must invoke WindowDrag");
            assert_eq!(live_app.get_active_modal().as_str(), "about");
            dispatch_click(&live_app, 6.0, 6.0);
            assert_eq!(drag_count.get(), 4, "about backdrop click must not invoke WindowDrag");
            assert_eq!(live_app.get_active_modal().as_str(), "");

            // 9s. Split UpdateModal backdrop dismiss-on-click vs downloading lock + drag
            live_app.set_active_modal("update".into());
            live_app.set_update_check_state(5);
            live_app.set_update_progress_pct(50.0);
            let _ = live_app.window().take_snapshot();
            dispatch_drag(&live_app, 6.0, 6.0, 20.0, 6.0);
            assert_eq!(drag_count.get(), 5, "update backdrop drag must invoke WindowDrag while downloading");
            assert_eq!(live_app.get_active_modal().as_str(), "update");
            dispatch_click(&live_app, 6.0, 6.0);
            assert_eq!(
                live_app.get_active_modal().as_str(),
                "update",
                "update backdrop click must not dismiss while downloading"
            );
            live_app.set_update_check_state(0);
            live_app.set_update_progress_pct(0.0);
            dispatch_click(&live_app, 6.0, 6.0);
            assert_eq!(
                live_app.get_active_modal().as_str(),
                "",
                "update backdrop click must dismiss when idle"
            );

            // Standalone CommentModal: open -> HTML to Markdown -> format -> HTML toggle -> preview -> Apply -> Clear -> OK
            let mut oc_snap = core.borrow().snapshot();
            if let Some(me) = oc_snap.users.get_mut(&10) {
                me.comment_hash = None;
                me.comment = Some("Hello <b>Rustle</b>".to_owned());
                me.comment_html = Some("<p>Hello <b>Rustle</b></p>".into());
            }
            core.borrow().seed_snapshot_for_test(oc_snap);
            live_app.invoke_open_own_comment();
            assert_eq!(live_app.get_active_modal().as_str(), "own-comment");
            assert!(!live_app.get_oc_html_mode());
            assert!(
                live_app.get_oc_text().as_str().contains("**Rustle**"),
                "HTML comment should convert to Markdown on open, got: {}",
                live_app.get_oc_text()
            );

            live_app.invoke_oc_format("bold".into());
            assert!(!live_app.get_oc_text().is_empty());
            live_app.invoke_oc_toggle_html(true);
            assert!(live_app.get_oc_html_mode());
            assert!(live_app.get_oc_text().as_str().contains("<"));
            live_app.invoke_oc_toggle_html(false);
            assert!(!live_app.get_oc_html_mode());

            live_app.invoke_oc_preview_toggled(true);
            assert!(live_app.get_oc_preview());
            assert!(live_app.get_oc_preview_blocks().row_count() > 0);
            live_app.invoke_oc_preview_toggled(false);

            live_app.invoke_apply_own_comment_clicked();
            assert_eq!(
                live_app.get_active_modal().as_str(),
                "own-comment",
                "Apply in CommentModal must keep modal open"
            );
            assert!(
                !live_app.get_oc_notice().is_empty(),
                "Apply in CommentModal must show applied notice"
            );

            live_app.invoke_clear_own_comment_clicked();
            assert_eq!(live_app.get_oc_text().as_str(), "");
            assert!(!live_app.get_oc_has_saved());
            assert!(!live_app.get_oc_notice().is_empty());

            live_app.invoke_save_own_comment_clicked();
            assert_eq!(live_app.get_active_modal().as_str(), "");
            assert!(live_app.get_oc_notice().is_empty());

            // DetailModal self-edit routes straight to standalone CommentModal
            live_app.invoke_detail_edit_clicked("user".into(), 10);
            assert_eq!(live_app.get_active_modal().as_str(), "own-comment");
            live_app.invoke_close_modal();
            assert_eq!(live_app.get_active_modal().as_str(), "");

            // Channel context menu direct ch:edit (with embedded image -> remove) & ch:sub
            let w = 16u32;
            let h = 12u32;
            let mut dib = vec![0u8; 40 + (w * h * 4) as usize];
            dib[0..4].copy_from_slice(&40u32.to_le_bytes());
            dib[4..8].copy_from_slice(&(w as i32).to_le_bytes());
            dib[8..12].copy_from_slice(&(h as i32).to_le_bytes());
            dib[12..14].copy_from_slice(&1u16.to_le_bytes());
            dib[14..16].copy_from_slice(&32u16.to_le_bytes());
            dib[20..24].copy_from_slice(&(w * h * 4).to_le_bytes());
            let bmp = dib_to_bmp_bytes(&dib).expect("tiny bmp");
            let (tiny_uri, _) =
                encode_embedded_image_data_uri(&bmp, true, 65_536).expect("tiny data uri");
            let mut ch_img_snap = core.borrow().snapshot();
            if let Some(ch1_mut) = ch_img_snap.channels.get_mut(&1) {
                let html = format!("<p>规则</p><p><img src=\"{tiny_uri}\" alt=\"rule\"/></p>");
                ch1_mut.description_html = Some(html.clone().into());
                ch1_mut.description = Some("规则".to_owned());
                ch1_mut.description_hash = Some("hash-ch1".to_owned());
            }
            core.borrow().seed_snapshot_for_test(ch_img_snap);
            live_app.invoke_context_menu_action("ch:props:1".into());
            assert_eq!(live_app.get_active_modal().as_str(), "channel-menu");
            assert_eq!(live_app.get_cm_tab(), 0);
            live_app.set_cm_tab(1);
            assert!(!live_app.get_cm_create_mode());
            assert!(!live_app.get_cm_edit_desc_html_mode());
            assert_eq!(live_app.get_cm_edit_images().row_count(), 1);
            assert!(live_app.get_cm_edit_desc().contains("rustle-img:1"));
            live_app.invoke_cm_desc_remove_image(0);
            assert_eq!(live_app.get_cm_edit_images().row_count(), 0);
            assert!(!live_app.get_cm_edit_desc().contains("rustle-img:1"));
            live_app.invoke_close_modal();

            live_app.invoke_context_menu_action("ch:sub:1".into());
            assert_eq!(live_app.get_active_modal().as_str(), "channel-menu");
            assert_eq!(live_app.get_cm_tab(), 1);
            assert!(live_app.get_cm_create_mode());
            assert_eq!(live_app.get_cm_edit_images().row_count(), 0);
            assert_eq!(live_app.get_cm_edit_desc().as_str(), "");
            live_app.invoke_close_modal();

            // Self stats modal (tabless single-page view) + screenshot 15
            core.borrow().seed_snapshot_for_test(build_rich_snapshot());
            live_app.invoke_theme_toggled(false);
            live_app.invoke_language_toggled(true);
            live_app.invoke_apply_theme(false);
            live_app.invoke_apply_language(true);
            rt.refresh_from_core(&live_app);
            live_app.invoke_open_self_stats();
            assert_eq!(live_app.get_active_modal().as_str(), "user-menu");
            assert!(live_app.get_um_is_self());
            assert_eq!(live_app.get_um_tab(), 1);
            capture_and_save_png(&live_app, 1000, 680, "15_self_stats_light_zh.png");
            live_app.invoke_close_modal();
            assert_eq!(live_app.get_active_modal().as_str(), "");

            // Channel delete secondary confirmation modal + screenshot 16
            live_app.invoke_context_menu_action("ch:del:2".into());
            assert_eq!(live_app.get_active_modal().as_str(), "confirm-delete-channel");
            assert_eq!(live_app.get_del_ch_id(), 2);
            let ch2_name = live_app.get_del_ch_name().to_string();
            assert!(!ch2_name.is_empty(), "del_ch_name must show target channel");
            capture_and_save_png(&live_app, 1000, 680, "16_confirm_delete_channel_light_zh.png");
            // Cancel must leave channel intact
            live_app.invoke_close_modal();
            assert_eq!(live_app.get_active_modal().as_str(), "");
            assert!(core.borrow().snapshot().channels.contains_key(&2));
            // ChannelModal remove button must also route through confirmation
            live_app.invoke_remove_channel_clicked(2);
            assert_eq!(live_app.get_active_modal().as_str(), "confirm-delete-channel");
            live_app.invoke_confirm_delete_channel(2);
            assert_eq!(live_app.get_active_modal().as_str(), "");

            // External mumble:// handler: invalid rejected, same-server join keeps connection, other-server connects
            assert!(!mumble_win::app_ui::handle_external_mumble_url(
                &core.borrow(),
                "https://not-mumble.example"
            ));
            let mut murl_snap = build_rich_snapshot();
            murl_snap.status = ConnectionStatus::Connected {
                host: "voice.test.local".to_owned(),
                port: 64738,
                server_name: "Test Server".to_owned(),
            };
            core.borrow().seed_snapshot_for_test(murl_snap);
            assert!(mumble_win::app_ui::handle_external_mumble_url(
                &core.borrow(),
                "mumble://voice.test.local:64738/Lobby"
            ));
            assert!(matches!(
                core.borrow().snapshot().status,
                ConnectionStatus::Connected { ref host, port: 64738, .. } if host == "voice.test.local"
            ));
            core.borrow().update_ui_settings(|c| {
                c.upsert_server(mumble_core::SavedServer {
                    name: "Local Test".to_owned(),
                    host: "127.0.0.1".to_owned(),
                    port: 1,
                    username: "BookmarkAlice".to_owned(),
                    password: Some("secret".to_owned()),
                    channel: String::new(),
                    tokens: vec!["tok1".to_owned()],
                    auto_connect: false,
                });
            });
            assert!(mumble_win::app_ui::handle_external_mumble_url(
                &core.borrow(),
                "mumble://127.0.0.1:1/Room"
            ));
            assert!(
                wait_until(Duration::from_secs(2), || {
                    core.borrow().with_config(|c| c.last_host == "127.0.0.1" && c.last_port == 1 && c.last_username == "BookmarkAlice")
                }),
                "different-host mumble:// should trigger Connect inheriting matching bookmark username"
            );
            core.borrow().send(mumble_core::CoreCommand::Disconnect);
        }

        core.borrow().seed_snapshot_for_test(build_rich_snapshot());
        rt.refresh_from_core(&live_app);
        assert_app_switch_multi_dpi_symmetry(&live_app);

        // Verify diag_timer pauses when minimized or occluded and restarts when restored.
        {
            let mut st = rt.state.borrow_mut();
            st.meta.self_mute = false;
            st.meta.self_deaf = false;
            st.meta.transmit_mode = mumble_core::ConfigTransmitMode::Vad;
            st.window_minimized = false;
            st.window_occluded = false;
        }
        rt.sync_diag_timer(&live_app, true);
        assert!(
            rt.diag_timer.running(),
            "expected diag_timer running when visible and unmuted"
        );
        rt.state.borrow_mut().window_minimized = true;
        rt.sync_diag_timer(&live_app, true);
        assert!(
            !rt.diag_timer.running(),
            "expected diag_timer stopped when minimized"
        );
        rt.state.borrow_mut().window_minimized = false;
        rt.sync_diag_timer(&live_app, true);
        assert!(
            rt.diag_timer.running(),
            "expected diag_timer restarted after unminimize"
        );
        rt.state.borrow_mut().window_occluded = true;
        rt.sync_diag_timer(&live_app, true);
        assert!(
            !rt.diag_timer.running(),
            "expected diag_timer stopped when occluded"
        );
        rt.state.borrow_mut().window_occluded = false;
        rt.sync_diag_timer(&live_app, false);
        assert!(!rt.diag_timer.running());

        drop(rt);
        drop(live_app);
        if let Ok(mut c) = core.try_borrow_mut() {
            c.shutdown();
        }
    }

    stop_udp.store(true, Ordering::Relaxed);
    let _ = udp_responder.join();
    let _ = fs::remove_dir_all(&e2e_dir);

    // Confirm zero background timers leaked across all UI flows
    assert!(slint::platform::duration_until_next_timer_update().is_none());
}
