use mumble_core::{ConnectionStatus, UiSnapshot};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TrayBaseState {
    Disconnected,
    Connecting,
    ConnectionError,
    MicIdle,
    MicSpeaking,
    MicWhispering,
    MicMuted,
    Deafened,
    SilentAlert,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TrayIconState {
    pub base: TrayBaseState,
    pub recording: bool,
}

impl TrayIconState {
    pub const ALL_REACHABLE: [Self; 15] = [
        Self {
            base: TrayBaseState::Disconnected,
            recording: false,
        },
        Self {
            base: TrayBaseState::Connecting,
            recording: false,
        },
        Self {
            base: TrayBaseState::ConnectionError,
            recording: false,
        },
        Self {
            base: TrayBaseState::MicIdle,
            recording: false,
        },
        Self {
            base: TrayBaseState::MicIdle,
            recording: true,
        },
        Self {
            base: TrayBaseState::MicSpeaking,
            recording: false,
        },
        Self {
            base: TrayBaseState::MicSpeaking,
            recording: true,
        },
        Self {
            base: TrayBaseState::MicWhispering,
            recording: false,
        },
        Self {
            base: TrayBaseState::MicWhispering,
            recording: true,
        },
        Self {
            base: TrayBaseState::MicMuted,
            recording: false,
        },
        Self {
            base: TrayBaseState::MicMuted,
            recording: true,
        },
        Self {
            base: TrayBaseState::Deafened,
            recording: false,
        },
        Self {
            base: TrayBaseState::Deafened,
            recording: true,
        },
        Self {
            base: TrayBaseState::SilentAlert,
            recording: false,
        },
        Self {
            base: TrayBaseState::SilentAlert,
            recording: true,
        },
    ];
}

pub fn compute_tray_state(
    snap: &UiSnapshot,
    audio_active: bool,
    push_to_mute: bool,
    zh: bool,
) -> (TrayIconState, String) {
    let me = snap.own_session.and_then(|sid| snap.users.get(&sid));
    let server_deaf = me.is_some_and(|u| u.server_deaf);
    let server_mute = me.is_some_and(|u| u.server_mute);
    let suppressed = me.is_some_and(|u| u.suppressed);
    let is_deaf = snap.self_deaf || server_deaf;
    let is_muted = snap.self_mute || push_to_mute || server_mute || suppressed;
    let is_speaking = me.is_some_and(|u| u.is_speaking);
    let is_whispering = me.is_some_and(|u| u.is_whispering) || (is_speaking && snap.whisper_active);

    match &snap.status {
        ConnectionStatus::Disconnected => {
            let mut tip = if zh {
                "Rustle · 未连接"
            } else {
                "Rustle · Disconnected"
            }
            .to_owned();
            if snap.self_deaf {
                tip.push_str(if zh { " (已拒听)" } else { " (Deafened)" });
            } else if snap.self_mute {
                tip.push_str(if zh { " (已静音)" } else { " (Muted)" });
            }
            (
                TrayIconState {
                    base: TrayBaseState::Disconnected,
                    recording: false,
                },
                tip,
            )
        }
        ConnectionStatus::Connecting { host, port } => {
            let tip = if snap.pending_tofu.is_some() {
                if zh {
                    format!("Rustle · 待验证证书 ({host}:{port})")
                } else {
                    format!("Rustle · Certificate Check ({host}:{port})")
                }
            } else if zh {
                format!("Rustle · 连接中 ({host}:{port})")
            } else {
                format!("Rustle · Connecting ({host}:{port})")
            };
            (
                TrayIconState {
                    base: TrayBaseState::Connecting,
                    recording: false,
                },
                tip,
            )
        }
        ConnectionStatus::Error(_) => (
            TrayIconState {
                base: TrayBaseState::ConnectionError,
                recording: false,
            },
            if zh {
                "Rustle · 连接异常"
            } else {
                "Rustle · Connection Error"
            }
            .to_owned(),
        ),
        ConnectionStatus::Connected { host, port, .. } => {
            let (base, state_label) = if is_deaf {
                let lbl = if server_deaf && !snap.self_deaf {
                    if zh {
                        "已被服务器拒听"
                    } else {
                        "Server Deafened"
                    }
                } else if zh {
                    "已拒听"
                } else {
                    "Deafened"
                };
                (TrayBaseState::Deafened, lbl)
            } else if is_muted {
                let lbl = if server_mute && !snap.self_mute {
                    if zh {
                        "已被服务器静音"
                    } else {
                        "Server Muted"
                    }
                } else if suppressed && !snap.self_mute {
                    if zh {
                        "当前频道禁言"
                    } else {
                        "Suppressed"
                    }
                } else if push_to_mute && !snap.self_mute {
                    if zh {
                        "按住静音中"
                    } else {
                        "Push-to-Mute"
                    }
                } else if zh {
                    "麦克风已关闭"
                } else {
                    "Mic Muted"
                };
                (TrayBaseState::MicMuted, lbl)
            } else if audio_active && snap.diagnostics.capture_silent_alert {
                (
                    TrayBaseState::SilentAlert,
                    if zh {
                        "检测到麦克风无声"
                    } else {
                        "Silent Mic Detected"
                    },
                )
            } else if is_whispering {
                (
                    TrayBaseState::MicWhispering,
                    if zh { "耳语说话中" } else { "Whispering" },
                )
            } else if is_speaking {
                (
                    TrayBaseState::MicSpeaking,
                    if zh { "正在说话" } else { "Speaking" },
                )
            } else {
                (
                    TrayBaseState::MicIdle,
                    if zh { "麦克风已开启" } else { "Mic Ready" },
                )
            };

            let recording = snap.recording_active;
            let mut tip = format!("Rustle · {state_label} ({host}:{port})");
            if recording {
                tip.push_str(if zh { " · 录音中" } else { " · Recording" });
            }
            (TrayIconState { base, recording }, tip)
        }
    }
}

/// Signed distance to a rounded box centered at origin with half-size `(hx, hy)` and corner `rad`.
#[inline]
fn sd_rounded_box(px: f32, py: f32, hx: f32, hy: f32, rad: f32) -> f32 {
    let qx = px.abs() - hx + rad;
    let qy = py.abs() - hy + rad;
    let ox = qx.max(0.0);
    let oy = qy.max(0.0);
    (ox * ox + oy * oy).sqrt() + qx.max(qy).min(0.0) - rad
}

/// Distance from point `(px, py)` to vertical capsule at `cx` spanning `y0..=y1`.
#[inline]
fn sd_v_capsule(px: f32, py: f32, cx: f32, y0: f32, y1: f32, rad: f32) -> f32 {
    let cy = py.clamp(y0, y1);
    let dx = px - cx;
    let dy = py - cy;
    (dx * dx + dy * dy).sqrt() - rad
}

/// Distance from point `(px, py)` to line segment `(x0, y0) -> (x1, y1)`.
#[inline]
fn sd_segment(px: f32, py: f32, x0: f32, y0: f32, x1: f32, y1: f32) -> f32 {
    let vx = x1 - x0;
    let vy = y1 - y0;
    let wx = px - x0;
    let wy = py - y0;
    let len_sq = vx * vx + vy * vy;
    let t = if len_sq > 1e-6 {
        ((wx * vx + wy * vy) / len_sq).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let dx = wx - vx * t;
    let dy = wy - vy * t;
    (dx * dx + dy * dy).sqrt()
}

#[inline]
fn blend(dst: &mut [f32; 4], sr: f32, sg: f32, sb: f32, sa: f32) {
    let inv = 1.0 - sa;
    let out_a = sa + dst[3] * inv;
    if out_a > 1e-6 {
        dst[0] = (sr * sa + dst[0] * dst[3] * inv) / out_a;
        dst[1] = (sg * sa + dst[1] * dst[3] * inv) / out_a;
        dst[2] = (sb * sa + dst[2] * dst[3] * inv) / out_a;
        dst[3] = out_a;
    }
}

/// Core 4x SSAA renderer sampling in 64x64 normalized viewBox space.
/// Returns premultiplied `[r, g, b, a]` in `0..=255` for every pixel (`size * size`).
fn sample_tray_icon(state: TrayIconState, size: usize) -> Vec<[u8; 4]> {
    let sz = size.clamp(16, 64);
    const SS: usize = 4;
    let mut out = vec![[0u8; 4]; sz * sz];
    let deg = 10.0f32.to_radians();
    let cos_t = deg.cos();
    let sin_t = deg.sin();
    let scale = 64.0 / sz as f32;

    let (top_rgb, bot_rgb, bar_rgb, bar_alpha_scale, bar_hw, rim_rgb) = match state.base {
        TrayBaseState::Disconnected => (
            [0x5C as f32, 0x63 as f32, 0x70 as f32],
            [0x3A as f32, 0x3F as f32, 0x47 as f32],
            [0xE2 as f32, 0xE8 as f32, 0xF0 as f32],
            0.55f32,
            3.8f32,
            None,
        ),
        TrayBaseState::Connecting => (
            [0x35 as f32, 0x42 as f32, 0x52 as f32],
            [0x18 as f32, 0x20 as f32, 0x29 as f32],
            [0xF5 as f32, 0xF7 as f32, 0xFA as f32],
            0.95f32,
            3.8f32,
            None,
        ),
        TrayBaseState::ConnectionError => (
            [0x5C as f32, 0x1D as f32, 0x24 as f32],
            [0x2E as f32, 0x0F as f32, 0x14 as f32],
            [0xFA as f32, 0xE8 as f32, 0xEA as f32],
            0.55f32,
            3.8f32,
            Some([0xB9 as f32, 0x1C as f32, 0x1C as f32]),
        ),
        TrayBaseState::MicIdle => (
            [0x35 as f32, 0x42 as f32, 0x52 as f32],
            [0x18 as f32, 0x20 as f32, 0x29 as f32],
            [0xF5 as f32, 0xF7 as f32, 0xFA as f32],
            1.0f32,
            3.8f32,
            None,
        ),
        TrayBaseState::MicSpeaking => (
            [0x22 as f32, 0xC5 as f32, 0x5E as f32],
            [0x15 as f32, 0x80 as f32, 0x3D as f32],
            [0xFF as f32, 0xFF as f32, 0xFF as f32],
            1.0f32,
            4.2f32,
            Some([0x4A as f32, 0xDE as f32, 0x80 as f32]),
        ),
        TrayBaseState::MicWhispering => (
            [0xF5 as f32, 0x9E as f32, 0x0B as f32],
            [0xB4 as f32, 0x53 as f32, 0x09 as f32],
            [0xFF as f32, 0xFF as f32, 0xFF as f32],
            1.0f32,
            4.2f32,
            Some([0xFC as f32, 0xD3 as f32, 0x4D as f32]),
        ),
        TrayBaseState::MicMuted => (
            [0x2D as f32, 0x34 as f32, 0x40 as f32],
            [0x18 as f32, 0x1C as f32, 0x23 as f32],
            [0xE2 as f32, 0xE8 as f32, 0xF0 as f32],
            0.40f32,
            3.8f32,
            None,
        ),
        TrayBaseState::Deafened => (
            [0x88 as f32, 0x1B as f32, 0x22 as f32],
            [0x4A as f32, 0x0D as f32, 0x12 as f32],
            [0xFF as f32, 0xE4 as f32, 0xE6 as f32],
            0.28f32,
            3.8f32,
            Some([0xEF as f32, 0x44 as f32, 0x44 as f32]),
        ),
        TrayBaseState::SilentAlert => (
            [0x35 as f32, 0x42 as f32, 0x52 as f32],
            [0x18 as f32, 0x20 as f32, 0x29 as f32],
            [0xFC as f32, 0xD3 as f32, 0x4D as f32],
            0.55f32,
            3.8f32,
            None,
        ),
    };

    let n = (SS * SS) as f32;
    for y in 0..sz {
        for x in 0..sz {
            let mut acc = [0.0f32; 4];
            for sy in 0..SS {
                for sx in 0..SS {
                    let vx = (x as f32 + (sx as f32 + 0.5) / SS as f32) * scale;
                    let vy = (y as f32 + (sy as f32 + 0.5) / SS as f32) * scale;

                    let mut col = [0.0f32; 4];
                    let sq = sd_rounded_box(vx - 32.0, vy - 32.0, 30.0, 30.0, 15.0);
                    if sq <= 0.0 {
                        let t = ((vx - 6.0) + (vy - 6.0)).clamp(0.0, 104.0) / 104.0;
                        let br = top_rgb[0] + (bot_rgb[0] - top_rgb[0]) * t;
                        let bg = top_rgb[1] + (bot_rgb[1] - top_rgb[1]) * t;
                        let bb = top_rgb[2] + (bot_rgb[2] - top_rgb[2]) * t;
                        col = [br, bg, bb, 1.0];

                        // Subtle inner rim for active speaking / whisper / deafened states
                        if let Some(rim) = rim_rgb
                            && sq >= -2.4
                        {
                            blend(&mut col, rim[0], rim[1], rim[2], 0.55);
                        }

                        // Subtle top highlight for vibrant speaking/whispering squircle
                        if matches!(
                            state.base,
                            TrayBaseState::MicSpeaking | TrayBaseState::MicWhispering
                        ) && vy < 24.0
                        {
                            let h = ((24.0 - vy) / 22.0).clamp(0.0, 1.0) * 0.16;
                            blend(&mut col, 255.0, 255.0, 255.0, h);
                        }

                        // Inverse-rotated Rustle 3-bar waveform glyph centered at (32, 32)
                        let dx = vx - 32.0;
                        let dy = vy - 32.0;
                        let gx = 32.0 + dx * cos_t + dy * sin_t;
                        let gy = 32.0 - dx * sin_t + dy * cos_t;

                        let glyph_a = if sd_v_capsule(gx, gy, 18.0, 27.0, 37.0, bar_hw) <= 0.0 {
                            0.84
                        } else if sd_v_capsule(gx, gy, 32.0, 15.0, 49.0, bar_hw) <= 0.0 {
                            1.0
                        } else if sd_v_capsule(gx, gy, 46.0, 23.0, 41.0, bar_hw) <= 0.0 {
                            0.92
                        } else {
                            0.0
                        };
                        if glyph_a > 0.0 {
                            blend(
                                &mut col,
                                bar_rgb[0],
                                bar_rgb[1],
                                bar_rgb[2],
                                glyph_a * bar_alpha_scale,
                            );
                        }

                        // Center slash (\) for MicMuted or double cross (×) for Deafened
                        match state.base {
                            TrayBaseState::MicMuted => {
                                let d = sd_segment(vx, vy, 13.0, 13.0, 51.0, 51.0);
                                if d <= 5.6 {
                                    if d <= 3.3 {
                                        blend(&mut col, 0xF5 as f32, 0x9E as f32, 0x0B as f32, 1.0);
                                    } else {
                                        blend(&mut col, 0x12 as f32, 0x16 as f32, 0x1C as f32, 1.0);
                                    }
                                }
                            }
                            TrayBaseState::Deafened => {
                                let d1 = sd_segment(vx, vy, 15.0, 15.0, 49.0, 49.0);
                                let d2 = sd_segment(vx, vy, 49.0, 15.0, 15.0, 49.0);
                                let d = d1.min(d2);
                                if d <= 5.6 {
                                    if d <= 3.2 {
                                        blend(&mut col, 0xFF as f32, 0xF1 as f32, 0xF2 as f32, 1.0);
                                    } else {
                                        blend(&mut col, 0x3B as f32, 0x0A as f32, 0x0E as f32, 1.0);
                                    }
                                }
                            }
                            _ => {}
                        }
                    }

                    // Bottom-right status indicator badge (reserved for non-recording state cues)
                    match state.base {
                        TrayBaseState::MicIdle => {
                            let dist = ((vx - 50.0).powi(2) + (vy - 50.0).powi(2)).sqrt();
                            if dist <= 13.4 {
                                if dist <= 9.8 {
                                    blend(&mut col, 0x22 as f32, 0xC5 as f32, 0x5E as f32, 1.0);
                                } else {
                                    blend(&mut col, 0x10 as f32, 0x14 as f32, 0x18 as f32, 1.0);
                                }
                            }
                        }
                        TrayBaseState::Connecting => {
                            let dist = ((vx - 50.0).powi(2) + (vy - 50.0).powi(2)).sqrt();
                            if dist <= 13.4 {
                                if dist <= 9.8 {
                                    blend(&mut col, 0xF5 as f32, 0x9E as f32, 0x0B as f32, 1.0);
                                } else {
                                    blend(&mut col, 0x10 as f32, 0x14 as f32, 0x18 as f32, 1.0);
                                }
                            }
                        }
                        TrayBaseState::MicMuted => {
                            let dist = ((vx - 50.0).powi(2) + (vy - 50.0).powi(2)).sqrt();
                            if dist <= 12.6 {
                                if dist <= 9.0 {
                                    blend(&mut col, 0xF5 as f32, 0x9E as f32, 0x0B as f32, 1.0);
                                } else {
                                    blend(&mut col, 0x10 as f32, 0x14 as f32, 0x18 as f32, 1.0);
                                }
                            }
                        }
                        TrayBaseState::SilentAlert | TrayBaseState::ConnectionError => {
                            let cx = 47.0;
                            let cy = 47.0;
                            let dist = ((vx - cx).powi(2) + (vy - cy).powi(2)).sqrt();
                            if dist <= 16.0 {
                                if dist <= 13.0 {
                                    blend(&mut col, 0xEF as f32, 0x44 as f32, 0x44 as f32, 1.0);
                                    let stem = sd_v_capsule(vx, vy, cx, 39.2, 46.8, 2.15);
                                    let dot = ((vx - cx).powi(2) + (vy - 52.8).powi(2)).sqrt() - 2.25;
                                    if stem <= 0.0 || dot <= 0.0 {
                                        blend(&mut col, 255.0, 255.0, 255.0, 1.0);
                                    }
                                } else {
                                    blend(&mut col, 0x10 as f32, 0x14 as f32, 0x18 as f32, 1.0);
                                }
                            }
                        }
                        _ => {}
                    }

                    // Orthogonal TOP-RIGHT recording overlay (vivid red dot with white + dark cutout rings)
                    if state.recording {
                        let dist = ((vx - 50.0).powi(2) + (vy - 14.0).powi(2)).sqrt();
                        if dist <= 13.8 {
                            if dist <= 8.4 {
                                blend(&mut col, 0xFF as f32, 0x24 as f32, 0x24 as f32, 1.0);
                            } else if dist <= 11.2 {
                                blend(&mut col, 255.0, 255.0, 255.0, 1.0);
                            } else {
                                blend(&mut col, 0x10 as f32, 0x14 as f32, 0x18 as f32, 1.0);
                            }
                        }
                    }

                    acc[0] += col[0] * col[3];
                    acc[1] += col[1] * col[3];
                    acc[2] += col[2] * col[3];
                    acc[3] += col[3];
                }
            }
            let a = (acc[3] / n).clamp(0.0, 1.0);
            if a > 0.0 {
                let pa = (a * 255.0).round().clamp(0.0, 255.0) as u8;
                let pr = (acc[0] / n).round().clamp(0.0, f32::from(pa)) as u8;
                let pg = (acc[1] / n).round().clamp(0.0, f32::from(pa)) as u8;
                let pb = (acc[2] / n).round().clamp(0.0, f32::from(pa)) as u8;
                out[y * sz + x] = [pr, pg, pb, pa];
            }
        }
    }
    out
}

/// Renders a crisp tray icon as premultiplied BGRA packed into little-endian `0xAARRGGBB` `u32`
/// pixels suitable for Win32 `CreateBitmap(size, size, 1, 32, ...)`.
pub fn render_tray_icon_bgra_premul(state: TrayIconState, size: usize) -> Vec<u32> {
    sample_tray_icon(state, size)
        .into_iter()
        .map(|[pr, pg, pb, pa]| {
            (u32::from(pa) << 24) | (u32::from(pr) << 16) | (u32::from(pg) << 8) | u32::from(pb)
        })
        .collect()
}

/// Renders a crisp tray icon as straight RGBA8 bytes (`size * size * 4`) for PNG inspection/tests.
pub fn render_tray_icon_rgba(state: TrayIconState, size: usize) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(size.clamp(16, 64) * size.clamp(16, 64) * 4);
    for [pr, pg, pb, pa] in sample_tray_icon(state, size) {
        if pa == 0 {
            bytes.extend_from_slice(&[0, 0, 0, 0]);
        } else {
            let a = f32::from(pa) / 255.0;
            let r = (f32::from(pr) / a).round().clamp(0.0, 255.0) as u8;
            let g = (f32::from(pg) / a).round().clamp(0.0, 255.0) as u8;
            let b = (f32::from(pb) / a).round().clamp(0.0, 255.0) as u8;
            bytes.extend_from_slice(&[r, g, b, pa]);
        }
    }
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;
    use mumble_core::{AudioDiagnosticsSnapshot, UserRxPrefs, UserView};

    fn connected_snapshot() -> UiSnapshot {
        let mut snap = UiSnapshot {
            status: ConnectionStatus::Connected {
                host: "voice.example".to_owned(),
                port: 64738,
                server_name: "Hub".to_owned(),
            },
            own_session: Some(7),
            ..UiSnapshot::default()
        };
        snap.users.insert(
            7,
            UserView {
                session: 7,
                name: "Me".to_owned(),
                channel_id: 0,
                is_self: true,
                self_mute: false,
                self_deaf: false,
                server_mute: false,
                server_deaf: false,
                suppressed: false,
                server_priority: false,
                recording: false,
                cert_hash: None,
                user_id: None,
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
                lufs_frozen: false,
                in_comfort_window: false,
                ns_active: false,
                ns_suspended: false,
                spatial_pan: 0.0,
                prefs: UserRxPrefs::default(),
            },
        );
        snap
    }

    #[test]
    fn compute_tray_state_covers_all_base_states_and_priorities() {
        let mut disc = UiSnapshot::default();
        let (st, tip) = compute_tray_state(&disc, false, false, true);
        assert_eq!(st.base, TrayBaseState::Disconnected);
        assert!(!st.recording);
        assert!(tip.contains("未连接"));

        disc.self_mute = true;
        let (st, tip) = compute_tray_state(&disc, false, false, true);
        assert_eq!(st.base, TrayBaseState::Disconnected);
        assert!(tip.contains("已静音"));

        let conn = UiSnapshot {
            status: ConnectionStatus::Connecting {
                host: "h".to_owned(),
                port: 1,
            },
            ..UiSnapshot::default()
        };
        assert_eq!(
            compute_tray_state(&conn, false, false, false).0.base,
            TrayBaseState::Connecting
        );

        let err = UiSnapshot {
            status: ConnectionStatus::Error("boom".to_owned()),
            ..UiSnapshot::default()
        };
        assert_eq!(
            compute_tray_state(&err, false, false, true).0.base,
            TrayBaseState::ConnectionError
        );

        // Connected: MicIdle -> MicSpeaking -> MicWhispering
        let mut snap = connected_snapshot();
        assert_eq!(
            compute_tray_state(&snap, true, false, true).0.base,
            TrayBaseState::MicIdle
        );

        snap.users.get_mut(&7).unwrap().is_speaking = true;
        let (st, tip) = compute_tray_state(&snap, true, false, true);
        assert_eq!(st.base, TrayBaseState::MicSpeaking);
        assert!(tip.contains("正在说话"));

        snap.whisper_active = true;
        let (st, tip) = compute_tray_state(&snap, true, false, true);
        assert_eq!(st.base, TrayBaseState::MicWhispering);
        assert!(tip.contains("耳语"));

        // SilentAlert triggers when mic open and capture reports silent frames
        snap.whisper_active = false;
        snap.users.get_mut(&7).unwrap().is_speaking = false;
        snap.diagnostics = AudioDiagnosticsSnapshot {
            capture_silent_alert: true,
            ..AudioDiagnosticsSnapshot::default()
        };
        assert_eq!(
            compute_tray_state(&snap, true, false, true).0.base,
            TrayBaseState::SilentAlert
        );

        // MicMuted variants (push-to-mute, suppressed, server_mute, self_mute) override SilentAlert & Speaking
        snap.users.get_mut(&7).unwrap().is_speaking = true;
        assert_eq!(
            compute_tray_state(&snap, true, true, true).0.base,
            TrayBaseState::MicMuted
        );
        snap.users.get_mut(&7).unwrap().suppressed = true;
        assert_eq!(
            compute_tray_state(&snap, true, false, true).0.base,
            TrayBaseState::MicMuted
        );
        snap.users.get_mut(&7).unwrap().suppressed = false;
        snap.users.get_mut(&7).unwrap().server_mute = true;
        assert_eq!(
            compute_tray_state(&snap, true, false, true).0.base,
            TrayBaseState::MicMuted
        );
        snap.users.get_mut(&7).unwrap().server_mute = false;
        snap.self_mute = true;
        let (st, tip) = compute_tray_state(&snap, true, false, true);
        assert_eq!(st.base, TrayBaseState::MicMuted);
        assert!(tip.contains("麦克风已关闭"));

        // Deafened (self or server) overrides MicMuted, Speaking, and SilentAlert
        snap.users.get_mut(&7).unwrap().server_deaf = true;
        let (st, tip) = compute_tray_state(&snap, true, false, true);
        assert_eq!(st.base, TrayBaseState::Deafened);
        assert!(tip.contains("服务器拒听"));

        snap.users.get_mut(&7).unwrap().server_deaf = false;
        snap.self_deaf = true;
        let (st, tip) = compute_tray_state(&snap, true, false, false);
        assert_eq!(st.base, TrayBaseState::Deafened);
        assert!(tip.contains("Deafened"));
    }

    #[test]
    fn compute_tray_state_combines_recording_orthogonally_with_every_connected_state() {
        let mut snap = connected_snapshot();
        snap.recording_active = true;

        // 1. MicIdle + Rec
        let (st, tip) = compute_tray_state(&snap, true, false, true);
        assert_eq!(
            st,
            TrayIconState {
                base: TrayBaseState::MicIdle,
                recording: true
            }
        );
        assert!(tip.contains("录音中"));

        // 2. MicSpeaking + Rec
        snap.users.get_mut(&7).unwrap().is_speaking = true;
        let (st, tip) = compute_tray_state(&snap, true, false, false);
        assert_eq!(
            st,
            TrayIconState {
                base: TrayBaseState::MicSpeaking,
                recording: true
            }
        );
        assert!(tip.contains("Recording"));

        // 3. MicWhispering + Rec
        snap.users.get_mut(&7).unwrap().is_whispering = true;
        assert_eq!(
            compute_tray_state(&snap, true, false, true).0,
            TrayIconState {
                base: TrayBaseState::MicWhispering,
                recording: true
            }
        );

        // 4. SilentAlert + Rec
        snap.users.get_mut(&7).unwrap().is_speaking = false;
        snap.users.get_mut(&7).unwrap().is_whispering = false;
        snap.diagnostics.capture_silent_alert = true;
        assert_eq!(
            compute_tray_state(&snap, true, false, true).0,
            TrayIconState {
                base: TrayBaseState::SilentAlert,
                recording: true
            }
        );

        // 5. MicMuted + Rec
        snap.self_mute = true;
        assert_eq!(
            compute_tray_state(&snap, true, false, true).0,
            TrayIconState {
                base: TrayBaseState::MicMuted,
                recording: true
            }
        );

        // 6. Deafened + Rec
        snap.self_deaf = true;
        assert_eq!(
            compute_tray_state(&snap, true, false, true).0,
            TrayIconState {
                base: TrayBaseState::Deafened,
                recording: true
            }
        );

        // Disconnected suppresses recording badge
        snap.status = ConnectionStatus::Disconnected;
        assert!(!compute_tray_state(&snap, false, false, true).0.recording);
    }

    #[test]
    fn rendered_tray_icons_are_pairwise_distinct_at_16px_and_32px() {
        for size in [16usize, 32usize] {
            let mut rendered = Vec::new();
            for state in TrayIconState::ALL_REACHABLE {
                let bgra = render_tray_icon_bgra_premul(state, size);
                assert_eq!(bgra.len(), size * size);
                let mut opaque_count = 0usize;
                for &px in &bgra {
                    let a = (px >> 24) & 0xFF;
                    let r = (px >> 16) & 0xFF;
                    let g = (px >> 8) & 0xFF;
                    let b = px & 0xFF;
                    assert!(
                        r <= a && g <= a && b <= a,
                        "invalid premultiplied pixel {px:#010x} for {state:?} @ {size}px"
                    );
                    if a > 200 {
                        opaque_count += 1;
                    }
                }
                assert!(
                    opaque_count > (size * size) / 2,
                    "icon {state:?} @ {size}px unexpectedly sparse ({opaque_count} opaque px)"
                );
                rendered.push((state, bgra));
            }

            for i in 0..rendered.len() {
                for j in (i + 1)..rendered.len() {
                    let (sa, ref a) = rendered[i];
                    let (sb, ref b) = rendered[j];
                    let mut diff_energy = 0u64;
                    for (&pa, &pb) in a.iter().zip(b.iter()) {
                        for shift in [0, 8, 16, 24] {
                            let ca = ((pa >> shift) & 0xFF) as i32;
                            let cb = ((pb >> shift) & 0xFF) as i32;
                            diff_energy += (ca - cb).unsigned_abs() as u64;
                        }
                    }
                    let mean_diff = diff_energy as f64 / ((size * size * 4) as f64);
                    assert!(
                        mean_diff > 1.2,
                        "icons {sa:?} and {sb:?} @ {size}px look too similar (mean_diff={mean_diff:.3})"
                    );
                }
            }
        }
    }

    #[test]
    fn recording_overlay_modifies_top_right_quadrant_without_erasing_other_quadrants() {
        let bases = [
            TrayBaseState::MicIdle,
            TrayBaseState::MicSpeaking,
            TrayBaseState::MicWhispering,
            TrayBaseState::MicMuted,
            TrayBaseState::Deafened,
            TrayBaseState::SilentAlert,
        ];
        let size = 32usize;
        for base in bases {
            let off = render_tray_icon_rgba(TrayIconState { base, recording: false }, size);
            let on = render_tray_icon_rgba(TrayIconState { base, recording: true }, size);
            let mut tr_diff = 0u64;
            let mut bl_diff = 0u64;
            for y in 0..size {
                for x in 0..size {
                    let idx = (y * size + x) * 4;
                    let d = (0..4)
                        .map(|c| (off[idx + c] as i32 - on[idx + c] as i32).unsigned_abs() as u64)
                        .sum::<u64>();
                    if x >= size / 2 && y < size / 2 {
                        tr_diff += d;
                    } else if x < size / 2 && y >= size / 2 {
                        bl_diff += d;
                    }
                }
            }
            assert!(
                tr_diff > 5_000,
                "recording overlay missing in top-right quadrant for {base:?}: tr_diff={tr_diff}"
            );
            assert_eq!(
                bl_diff, 0,
                "recording overlay must not alter bottom-left quadrant for {base:?}: bl_diff={bl_diff}"
            );
        }
    }

    #[test]
    #[ignore = "exports tray icon preview raw RGBA blobs when RUSTLE_TRAY_PREVIEW_RAW is set"]
    fn export_tray_preview_raw() {
        let out_path = std::env::var("RUSTLE_TRAY_PREVIEW_RAW")
            .expect("RUSTLE_TRAY_PREVIEW_RAW env var must be set");
        let mut buf = Vec::new();
        for state in TrayIconState::ALL_REACHABLE {
            buf.extend_from_slice(&render_tray_icon_rgba(state, 16));
            buf.extend_from_slice(&render_tray_icon_rgba(state, 32));
        }
        std::fs::write(&out_path, buf).expect("write tray preview raw");
    }
}
