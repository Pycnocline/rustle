use std::collections::HashSet;
use std::ops::Deref;

use mumble_core::{ConnectionStatus, TransportKind, TreeRow, UiSnapshot};
use windows::Win32::Foundation::{HMODULE, HWND};
use windows::Win32::Graphics::Direct2D::Common::{
    D2D_RECT_F, D2D1_ALPHA_MODE_PREMULTIPLIED, D2D1_COLOR_F, D2D1_PIXEL_FORMAT,
};
use windows_numerics::Vector2;
use windows::Win32::Graphics::Direct2D::{
    D2D1_BITMAP_OPTIONS_CANNOT_DRAW, D2D1_BITMAP_OPTIONS_TARGET, D2D1_BITMAP_PROPERTIES1,
    D2D1_DEVICE_CONTEXT_OPTIONS_NONE, D2D1_DRAW_TEXT_OPTIONS_CLIP, D2D1_ELLIPSE,
    D2D1_FACTORY_TYPE_SINGLE_THREADED, D2D1_ROUNDED_RECT, D2D1CreateFactory, ID2D1Bitmap1,
    ID2D1Device, ID2D1DeviceContext, ID2D1Factory1, ID2D1RenderTarget, ID2D1SolidColorBrush,
};
use windows::Win32::Graphics::Direct3D::{D3D_DRIVER_TYPE_HARDWARE, D3D_DRIVER_TYPE_WARP};
use windows::Win32::Graphics::Direct3D11::{
    D3D11_CREATE_DEVICE_BGRA_SUPPORT, D3D11_SDK_VERSION, D3D11CreateDevice, ID3D11Device,
    ID3D11DeviceContext,
};
use windows::Win32::Graphics::DirectWrite::{
    DWRITE_FACTORY_TYPE_SHARED, DWRITE_FONT_STRETCH_NORMAL, DWRITE_FONT_STYLE_NORMAL,
    DWRITE_FONT_WEIGHT_NORMAL, DWRITE_FONT_WEIGHT_SEMI_BOLD, DWRITE_MEASURING_MODE_NATURAL,
    DWRITE_PARAGRAPH_ALIGNMENT_CENTER, DWRITE_TEXT_ALIGNMENT_CENTER,
    DWRITE_TEXT_ALIGNMENT_LEADING, DWRITE_TEXT_ALIGNMENT_TRAILING, DWriteCreateFactory,
    IDWriteFactory, IDWriteTextFormat,
};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_ALPHA_MODE_IGNORE, DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_SAMPLE_DESC,
};
use windows::Win32::Graphics::Dxgi::{
    DXGI_MWA_NO_ALT_ENTER, DXGI_PRESENT, DXGI_SWAP_CHAIN_DESC1, DXGI_SWAP_EFFECT_FLIP_DISCARD,
    DXGI_USAGE_RENDER_TARGET_OUTPUT, IDXGIDevice, IDXGIFactory2, IDXGISurface, IDXGISwapChain1,
};
use windows::core::{Interface, Result, w};

use crate::layout::{LayoutMetrics, RectF, ToolbarAction};

#[derive(Default)]
pub struct UiInteractionState {
    pub collapsed_channels: HashSet<u32>,
    pub selected_channel: Option<u32>,
    pub selected_user: Option<u32>,
    pub hover_toolbar: Option<ToolbarAction>,
    pub tree_scroll_y: f32,
    pub chat_scroll_lines: usize,
}

/// Self-contained GPU Direct2D/D3D11 renderer.
/// Dropping this struct releases the SwapChain, D2D target bitmap, and flushes D3D11 context
/// so minimizing to tray reduces application VRAM usage to zero.
pub struct D2DRenderer {
    _d3d_device: ID3D11Device,
    d3d_context: ID3D11DeviceContext,
    swap_chain: Option<IDXGISwapChain1>,
    _d2d_factory: ID2D1Factory1,
    _d2d_device: ID2D1Device,
    d2d_context: ID2D1DeviceContext,
    target_bitmap: Option<ID2D1Bitmap1>,
    _dwrite_factory: IDWriteFactory,
    font_normal: IDWriteTextFormat,
    font_bold: IDWriteTextFormat,
    font_small: IDWriteTextFormat,
    brush_cache: ID2D1SolidColorBrush,
    dpi: f32,
}

impl D2DRenderer {
    pub fn new(hwnd: HWND, pixel_w: u32, pixel_h: u32, dpi: f32) -> Result<Self> {
        let mut d3d_device: Option<ID3D11Device> = None;
        let mut d3d_context: Option<ID3D11DeviceContext> = None;

        let hw_res = unsafe {
            D3D11CreateDevice(
                None,
                D3D_DRIVER_TYPE_HARDWARE,
                HMODULE::default(),
                D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                None,
                D3D11_SDK_VERSION,
                Some(&mut d3d_device),
                None,
                Some(&mut d3d_context),
            )
        };
        if hw_res.is_err() {
            unsafe {
                D3D11CreateDevice(
                    None,
                    D3D_DRIVER_TYPE_WARP,
                    HMODULE::default(),
                    D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                    None,
                    D3D11_SDK_VERSION,
                    Some(&mut d3d_device),
                    None,
                    Some(&mut d3d_context),
                )?;
            }
        }
        let d3d_device = d3d_device.unwrap();
        let d3d_context = d3d_context.unwrap();

        let dxgi_device: IDXGIDevice = d3d_device.cast()?;
        let d2d_factory: ID2D1Factory1 =
            unsafe { D2D1CreateFactory(D2D1_FACTORY_TYPE_SINGLE_THREADED, None)? };
        let d2d_device = unsafe { d2d_factory.CreateDevice(&dxgi_device)? };
        let d2d_context = unsafe { d2d_device.CreateDeviceContext(D2D1_DEVICE_CONTEXT_OPTIONS_NONE)? };

        let adapter = unsafe { dxgi_device.GetAdapter()? };
        let dxgi_factory: IDXGIFactory2 = unsafe { adapter.GetParent()? };
        unsafe {
            let _ = dxgi_factory.MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER);
        }

        let desc = DXGI_SWAP_CHAIN_DESC1 {
            Width: pixel_w.max(1),
            Height: pixel_h.max(1),
            Format: DXGI_FORMAT_B8G8R8A8_UNORM,
            Stereo: false.into(),
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
            BufferCount: 2,
            Scaling: windows::Win32::Graphics::Dxgi::DXGI_SCALING_STRETCH,
            SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
            AlphaMode: DXGI_ALPHA_MODE_IGNORE,
            Flags: 0,
        };
        let swap_chain = unsafe {
            dxgi_factory.CreateSwapChainForHwnd(&d3d_device, hwnd, &desc, None, None)?
        };

        let dwrite_factory: IDWriteFactory =
            unsafe { DWriteCreateFactory(DWRITE_FACTORY_TYPE_SHARED)? };
        let font_normal = unsafe {
            dwrite_factory.CreateTextFormat(
                w!("Segoe UI"),
                None,
                DWRITE_FONT_WEIGHT_NORMAL,
                DWRITE_FONT_STYLE_NORMAL,
                DWRITE_FONT_STRETCH_NORMAL,
                13.0,
                w!("en-us"),
            )?
        };
        let font_bold = unsafe {
            dwrite_factory.CreateTextFormat(
                w!("Segoe UI"),
                None,
                DWRITE_FONT_WEIGHT_SEMI_BOLD,
                DWRITE_FONT_STYLE_NORMAL,
                DWRITE_FONT_STRETCH_NORMAL,
                13.0,
                w!("en-us"),
            )?
        };
        let font_small = unsafe {
            dwrite_factory.CreateTextFormat(
                w!("Segoe UI"),
                None,
                DWRITE_FONT_WEIGHT_NORMAL,
                DWRITE_FONT_STYLE_NORMAL,
                DWRITE_FONT_STRETCH_NORMAL,
                11.5,
                w!("en-us"),
            )?
        };

        let rt: &ID2D1RenderTarget = d2d_context.deref();
        let brush_cache = unsafe { rt.CreateSolidColorBrush(&rgba(0, 0, 0, 1.0), None)? };

        let mut renderer = Self {
            _d3d_device: d3d_device,
            d3d_context,
            swap_chain: Some(swap_chain),
            _d2d_factory: d2d_factory,
            _d2d_device: d2d_device,
            d2d_context,
            target_bitmap: None,
            _dwrite_factory: dwrite_factory,
            font_normal,
            font_bold,
            font_small,
            brush_cache,
            dpi,
        };
        renderer.attach_backbuffer(dpi)?;
        Ok(renderer)
    }

    fn attach_backbuffer(&mut self, dpi: f32) -> Result<()> {
        self.dpi = dpi;
        let sc = self.swap_chain.as_ref().unwrap();
        let surface: IDXGISurface = unsafe { sc.GetBuffer(0)? };
        let props = D2D1_BITMAP_PROPERTIES1 {
            pixelFormat: D2D1_PIXEL_FORMAT {
                format: DXGI_FORMAT_B8G8R8A8_UNORM,
                alphaMode: D2D1_ALPHA_MODE_PREMULTIPLIED,
            },
            dpiX: dpi,
            dpiY: dpi,
            bitmapOptions: D2D1_BITMAP_OPTIONS_TARGET | D2D1_BITMAP_OPTIONS_CANNOT_DRAW,
            colorContext: std::mem::ManuallyDrop::new(None),
        };
        let bmp = unsafe {
            self.d2d_context
                .CreateBitmapFromDxgiSurface(&surface, Some(&props))?
        };
        unsafe {
            self.d2d_context.SetTarget(&bmp);
            self.d2d_context.SetDpi(dpi, dpi);
        }
        self.target_bitmap = Some(bmp);
        Ok(())
    }

    pub fn resize(&mut self, pixel_w: u32, pixel_h: u32, dpi: f32) -> Result<()> {
        if pixel_w == 0 || pixel_h == 0 {
            return Ok(());
        }
        unsafe {
            self.d2d_context.SetTarget(None);
        }
        self.target_bitmap = None;
        if let Some(sc) = &self.swap_chain {
            unsafe {
                sc.ResizeBuffers(2, pixel_w, pixel_h, DXGI_FORMAT_B8G8R8A8_UNORM, Default::default())?;
            }
        }
        self.attach_backbuffer(dpi)
    }

    pub fn render(
        &mut self,
        snap: &UiSnapshot,
        rows: &[TreeRow],
        ui: &UiInteractionState,
        layout: &LayoutMetrics,
    ) -> Result<()> {
        let rt: &ID2D1RenderTarget = self.d2d_context.deref();
        unsafe {
            rt.BeginDraw();
            rt.Clear(Some(&rgba(247, 248, 250, 1.0)));

            // 1. Top Toolbar
            self.fill_rect(layout.toolbar_rect, rgba(238, 241, 246, 1.0));
            self.draw_line(
                0.0,
                layout.toolbar_rect.bottom,
                layout.width,
                layout.toolbar_rect.bottom,
                rgba(212, 218, 228, 1.0),
                1.0,
            );

            let is_connected = matches!(snap.status, ConnectionStatus::Connected { .. });
            for btn in &layout.toolbar_buttons {
                let (label, active_bg) = match btn.action {
                    ToolbarAction::ConnectToggle => {
                        if is_connected {
                            ("Disconnect", Some(rgba(220, 238, 226, 1.0)))
                        } else {
                            ("Connect", None)
                        }
                    }
                    ToolbarAction::MuteToggle => (
                        "Mute",
                        if snap.self_mute {
                            Some(rgba(254, 226, 226, 1.0))
                        } else {
                            None
                        },
                    ),
                    ToolbarAction::DeafToggle => (
                        "Deafen",
                        if snap.self_deaf {
                            Some(rgba(254, 226, 226, 1.0))
                        } else {
                            None
                        },
                    ),
                    ToolbarAction::Settings => ("Settings", None),
                    ToolbarAction::MinimizeToTray => ("To Tray", None),
                };

                let bg = if let Some(c) = active_bg {
                    c
                } else if ui.hover_toolbar == Some(btn.action) {
                    rgba(225, 231, 240, 1.0)
                } else {
                    rgba(255, 255, 255, 1.0)
                };
                self.fill_round_rect(btn.rect, 4.0, bg);
                self.draw_round_rect(btn.rect, 4.0, rgba(196, 204, 216, 1.0), 1.0);
                self.draw_text_center(label, btn.rect, &self.font_normal, rgba(30, 35, 44, 1.0));
            }

            // Right connection summary badge in toolbar
            let status_text = match &snap.status {
                ConnectionStatus::Disconnected => "Offline".to_owned(),
                ConnectionStatus::Connecting { host, port } => format!("Connecting {host}:{port}..."),
                ConnectionStatus::Connected { server_name, .. } => format!("Connected: {server_name}"),
                ConnectionStatus::Error(e) => format!("Error: {e}"),
            };
            let badge_rect = RectF::new(
                layout.toolbar_buttons[4].rect.right + 10.0,
                4.0,
                layout.width - 10.0,
                layout.toolbar_rect.bottom - 4.0,
            );
            if badge_rect.width() > 60.0 {
                let text_col = if is_connected {
                    rgba(22, 101, 52, 1.0)
                } else if matches!(snap.status, ConnectionStatus::Error(_)) {
                    rgba(185, 28, 28, 1.0)
                } else {
                    rgba(85, 95, 110, 1.0)
                };
                self.draw_text_right(&status_text, badge_rect, &self.font_small, text_col);
            }

            // 2. Left Channel Tree Pane
            self.fill_rect(layout.tree_rect, rgba(255, 255, 255, 1.0));
            rt.PushAxisAlignedClip(&d2d_rect(layout.tree_rect), Default::default());
            let mut y = layout.tree_rect.top + 4.0 - ui.tree_scroll_y;
            for row in rows {
                if y + layout.row_height >= layout.tree_rect.top && y <= layout.tree_rect.bottom {
                    match *row {
                        TreeRow::Channel {
                            id,
                            depth,
                            has_children,
                            collapsed,
                        } => {
                            if let Some(ch) = snap.channels.get(&id) {
                                let row_r = RectF::new(
                                    layout.tree_rect.left + 2.0,
                                    y,
                                    layout.tree_rect.right - 2.0,
                                    y + layout.row_height,
                                );
                                if ui.selected_channel == Some(id) {
                                    self.fill_round_rect(row_r, 3.0, rgba(232, 240, 254, 1.0));
                                }
                                let indent = layout.tree_rect.left + 8.0 + depth as f32 * 16.0;
                                if has_children {
                                    let chev = if collapsed { "▸" } else { "▾" };
                                    self.draw_text_left(
                                        chev,
                                        RectF::new(indent, y, indent + 14.0, y + layout.row_height),
                                        &self.font_small,
                                        rgba(110, 118, 129, 1.0),
                                    );
                                }
                                let label = if ch.user_count > 0 {
                                    format!("{} ({})", ch.name, ch.user_count)
                                } else {
                                    ch.name.clone()
                                };
                                let is_mine = snap.own_channel_id == Some(id);
                                self.draw_text_left(
                                    &label,
                                    RectF::new(
                                        indent + 14.0,
                                        y,
                                        layout.tree_rect.right - 6.0,
                                        y + layout.row_height,
                                    ),
                                    if is_mine { &self.font_bold } else { &self.font_normal },
                                    rgba(31, 35, 40, 1.0),
                                );
                            }
                        }
                        TreeRow::User { session, depth } => {
                            if let Some(u) = snap.users.get(&session) {
                                let row_r = RectF::new(
                                    layout.tree_rect.left + 2.0,
                                    y,
                                    layout.tree_rect.right - 2.0,
                                    y + layout.row_height,
                                );
                                if ui.selected_user == Some(session) {
                                    self.fill_round_rect(row_r, 3.0, rgba(232, 240, 254, 1.0));
                                }
                                let indent = layout.tree_rect.left + 14.0 + depth as f32 * 16.0;
                                // Classic Mumble speaking lip/dot indicator
                                let lip_col = if u.is_speaking {
                                    rgba(34, 197, 94, 1.0)
                                } else if u.self_deaf || u.server_deaf || u.prefs.local_mute {
                                    rgba(220, 38, 38, 1.0)
                                } else if u.self_mute || u.server_mute {
                                    rgba(217, 119, 6, 1.0)
                                } else {
                                    rgba(176, 184, 196, 1.0)
                                };
                                self.fill_circle(
                                    indent + 5.0,
                                    y + layout.row_height * 0.5,
                                    4.5,
                                    lip_col,
                                );

                                // Build compact status suffix ([P] priority, [NS], [Mute], [Gain])
                                let mut tags = String::new();
                                if u.server_priority || u.prefs.local_priority {
                                    tags.push_str(" ★");
                                }
                                match u.prefs.ns_mode {
                                    mumble_core::RxNoiseSuppressionMode::LightWebRtc => {
                                        tags.push_str(if u.ns_suspended { " [NS·z]" } else { " [NS]" });
                                    }
                                    mumble_core::RxNoiseSuppressionMode::HeavyDeepFilter => {
                                        tags.push_str(if u.ns_suspended { " [DF·z]" } else { " [DF]" });
                                    }
                                    mumble_core::RxNoiseSuppressionMode::Off => {}
                                }
                                if u.prefs.local_mute {
                                    tags.push_str(" [LM]");
                                } else if u.self_deaf || u.server_deaf {
                                    tags.push_str(" [Deaf]");
                                } else if u.self_mute || u.server_mute {
                                    tags.push_str(" [Mute]");
                                }

                                let name_text = format!("{}{}", u.name, tags);
                                self.draw_text_left(
                                    &name_text,
                                    RectF::new(
                                        indent + 14.0,
                                        y,
                                        layout.tree_rect.right - 6.0,
                                        y + layout.row_height,
                                    ),
                                    if u.is_self || u.is_speaking {
                                        &self.font_bold
                                    } else {
                                        &self.font_normal
                                    },
                                    if u.is_speaking {
                                        rgba(20, 83, 45, 1.0)
                                    } else {
                                        rgba(45, 52, 64, 1.0)
                                    },
                                );
                            }
                        }
                    }
                }
                y += layout.row_height;
            }
            rt.PopAxisAlignedClip();

            // 3. Splitter
            self.fill_rect(layout.splitter_rect, rgba(226, 230, 238, 1.0));

            // 4. Right Chat Log Area
            self.fill_rect(layout.chat_log_rect, rgba(252, 253, 255, 1.0));
            rt.PushAxisAlignedClip(&d2d_rect(layout.chat_log_rect), Default::default());
            let line_h = 19.0f32;
            let visible_lines = ((layout.chat_log_rect.height() - 10.0) / line_h).floor().max(1.0) as usize;
            let total_msgs = snap.chat_log.len();
            let end_idx = total_msgs.saturating_sub(ui.chat_scroll_lines);
            let start_idx = end_idx.saturating_sub(visible_lines);
            let mut cy = layout.chat_log_rect.top + 6.0;
            for entry in &snap.chat_log[start_idx..end_idx] {
                let line = format!("[{}] {}: {}", entry.timestamp, entry.sender, entry.text);
                let col = if entry.is_system {
                    rgba(95, 106, 122, 1.0)
                } else {
                    rgba(31, 35, 40, 1.0)
                };
                self.draw_text_left(
                    &line,
                    RectF::new(
                        layout.chat_log_rect.left + 8.0,
                        cy,
                        layout.chat_log_rect.right - 8.0,
                        cy + line_h,
                    ),
                    &self.font_small,
                    col,
                );
                cy += line_h;
            }
            rt.PopAxisAlignedClip();

            // 5. Bottom Real-Time Audio Level Meter & Fault Diagnostics Bar
            self.fill_rect(layout.status_rect, rgba(238, 241, 246, 1.0));
            self.draw_line(
                0.0,
                layout.status_rect.top,
                layout.width,
                layout.status_rect.top,
                rgba(212, 218, 228, 1.0),
                1.0,
            );

            // Mic level bar (-60 dBFS .. 0 dBFS)
            self.fill_round_rect(layout.meter_rect, 3.0, rgba(215, 220, 228, 1.0));
            let rms_norm = ((snap.diagnostics.input_rms_db + 60.0) / 60.0).clamp(0.0, 1.0);
            if rms_norm > 0.01 {
                let fill_w = layout.meter_rect.width() * rms_norm;
                let bar_col = if snap.diagnostics.tx_active {
                    rgba(34, 197, 94, 1.0)
                } else if snap.self_mute {
                    rgba(156, 163, 175, 1.0)
                } else {
                    rgba(59, 130, 246, 1.0)
                };
                self.fill_round_rect(
                    RectF::new(
                        layout.meter_rect.left,
                        layout.meter_rect.top,
                        layout.meter_rect.left + fill_w,
                        layout.meter_rect.bottom,
                    ),
                    3.0,
                    bar_col,
                );
            }
            let peak_norm = ((snap.diagnostics.input_peak_db + 60.0) / 60.0).clamp(0.0, 1.0);
            let peak_x = layout.meter_rect.left + layout.meter_rect.width() * peak_norm;
            self.draw_line(
                peak_x,
                layout.meter_rect.top,
                peak_x,
                layout.meter_rect.bottom,
                rgba(30, 41, 59, 0.8),
                1.5,
            );

            // Status diagnostics text line
            let tr_label = match snap.transport {
                TransportKind::None => "No Voice",
                TransportKind::Udp => "UDP",
                TransportKind::TcpTunnel => "TCP Tunnel",
            };
            let rtt_str = snap
                .udp_rtt_ms
                .map(|m| format!("{m} ms"))
                .unwrap_or_else(|| "-".to_owned());
            let diag_line = format!(
                "Mic {:>4.0} dB | VAD {:>2.0}%{} | {} | RTT {} | Loss {:.1}% | In {}Hz / Out {}Hz | XRun {}/{}",
                snap.diagnostics.input_rms_db,
                snap.diagnostics.vad_probability * 100.0,
                if snap.diagnostics.tx_active { " [TX]" } else { "" },
                tr_label,
                rtt_str,
                snap.packet_loss_pct,
                snap.diagnostics.capture_sample_rate,
                snap.diagnostics.playback_sample_rate,
                snap.diagnostics.capture_xruns,
                snap.diagnostics.playback_xruns,
            );
            self.draw_text_left(
                &diag_line,
                RectF::new(
                    layout.meter_rect.right + 10.0,
                    layout.status_rect.top + 4.0,
                    layout.width - 8.0,
                    layout.status_rect.top + 32.0,
                ),
                &self.font_small,
                rgba(55, 65, 81, 1.0),
            );

            // Prominent Capture Silent-Pitfall Alert Banner!
            if snap.diagnostics.capture_silent_alert {
                let alert_r = RectF::new(
                    8.0,
                    layout.status_rect.bottom - 24.0,
                    layout.width - 8.0,
                    layout.status_rect.bottom - 4.0,
                );
                self.fill_round_rect(alert_r, 4.0, rgba(220, 38, 38, 1.0));
                self.draw_text_center(
                    "⚠ 检测到连续全零静音帧：硬件静音 / 系统静音 / Windows 麦克风隐私权限未开",
                    alert_r,
                    &self.font_bold,
                    rgba(255, 255, 255, 1.0),
                );
            }

            rt.EndDraw(None, None)?;
        }

        if let Some(sc) = &self.swap_chain {
            unsafe {
                sc.Present(1, DXGI_PRESENT(0)).ok()?;
            }
        }
        Ok(())
    }

    unsafe fn set_brush(&self, col: D2D1_COLOR_F) {
        unsafe {
            self.brush_cache.SetColor(&col);
        }
    }

    unsafe fn fill_rect(&self, r: RectF, col: D2D1_COLOR_F) {
        let rt: &ID2D1RenderTarget = self.d2d_context.deref();
        unsafe {
            self.set_brush(col);
            rt.FillRectangle(&d2d_rect(r), &self.brush_cache);
        }
    }

    unsafe fn fill_round_rect(&self, r: RectF, radius: f32, col: D2D1_COLOR_F) {
        let rt: &ID2D1RenderTarget = self.d2d_context.deref();
        let rr = D2D1_ROUNDED_RECT {
            rect: d2d_rect(r),
            radiusX: radius,
            radiusY: radius,
        };
        unsafe {
            self.set_brush(col);
            rt.FillRoundedRectangle(&rr, &self.brush_cache);
        }
    }

    unsafe fn draw_round_rect(&self, r: RectF, radius: f32, col: D2D1_COLOR_F, stroke: f32) {
        let rt: &ID2D1RenderTarget = self.d2d_context.deref();
        let rr = D2D1_ROUNDED_RECT {
            rect: d2d_rect(r),
            radiusX: radius,
            radiusY: radius,
        };
        unsafe {
            self.set_brush(col);
            rt.DrawRoundedRectangle(&rr, &self.brush_cache, stroke, None);
        }
    }

    unsafe fn draw_line(&self, x0: f32, y0: f32, x1: f32, y1: f32, col: D2D1_COLOR_F, width: f32) {
        let rt: &ID2D1RenderTarget = self.d2d_context.deref();
        unsafe {
            self.set_brush(col);
            rt.DrawLine(
                Vector2 { X: x0, Y: y0 },
                Vector2 { X: x1, Y: y1 },
                &self.brush_cache,
                width,
                None,
            );
        }
    }

    unsafe fn fill_circle(&self, cx: f32, cy: f32, r: f32, col: D2D1_COLOR_F) {
        let rt: &ID2D1RenderTarget = self.d2d_context.deref();
        let el = D2D1_ELLIPSE {
            point: Vector2 { X: cx, Y: cy },
            radiusX: r,
            radiusY: r,
        };
        unsafe {
            self.set_brush(col);
            rt.FillEllipse(&el, &self.brush_cache);
        }
    }

    unsafe fn draw_text_left(
        &self,
        text: &str,
        r: RectF,
        fmt: &IDWriteTextFormat,
        col: D2D1_COLOR_F,
    ) {
        let wide: Vec<u16> = text.encode_utf16().collect();
        let rt: &ID2D1RenderTarget = self.d2d_context.deref();
        unsafe {
            let _ = fmt.SetTextAlignment(DWRITE_TEXT_ALIGNMENT_LEADING);
            let _ = fmt.SetParagraphAlignment(DWRITE_PARAGRAPH_ALIGNMENT_CENTER);
            self.set_brush(col);
            rt.DrawText(
                &wide,
                fmt,
                &d2d_rect(r),
                &self.brush_cache,
                D2D1_DRAW_TEXT_OPTIONS_CLIP,
                DWRITE_MEASURING_MODE_NATURAL,
            );
        }
    }

    unsafe fn draw_text_center(
        &self,
        text: &str,
        r: RectF,
        fmt: &IDWriteTextFormat,
        col: D2D1_COLOR_F,
    ) {
        let wide: Vec<u16> = text.encode_utf16().collect();
        let rt: &ID2D1RenderTarget = self.d2d_context.deref();
        unsafe {
            let _ = fmt.SetTextAlignment(DWRITE_TEXT_ALIGNMENT_CENTER);
            let _ = fmt.SetParagraphAlignment(DWRITE_PARAGRAPH_ALIGNMENT_CENTER);
            self.set_brush(col);
            rt.DrawText(
                &wide,
                fmt,
                &d2d_rect(r),
                &self.brush_cache,
                D2D1_DRAW_TEXT_OPTIONS_CLIP,
                DWRITE_MEASURING_MODE_NATURAL,
            );
        }
    }

    unsafe fn draw_text_right(
        &self,
        text: &str,
        r: RectF,
        fmt: &IDWriteTextFormat,
        col: D2D1_COLOR_F,
    ) {
        let wide: Vec<u16> = text.encode_utf16().collect();
        let rt: &ID2D1RenderTarget = self.d2d_context.deref();
        unsafe {
            let _ = fmt.SetTextAlignment(DWRITE_TEXT_ALIGNMENT_TRAILING);
            let _ = fmt.SetParagraphAlignment(DWRITE_PARAGRAPH_ALIGNMENT_CENTER);
            self.set_brush(col);
            rt.DrawText(
                &wide,
                fmt,
                &d2d_rect(r),
                &self.brush_cache,
                D2D1_DRAW_TEXT_OPTIONS_CLIP,
                DWRITE_MEASURING_MODE_NATURAL,
            );
        }
    }
}

impl Drop for D2DRenderer {
    fn drop(&mut self) {
        // Strictly unbind render target, drop SwapChain, and flush GPU state -> zero VRAM in tray!
        unsafe {
            self.d2d_context.SetTarget(None);
        }
        self.target_bitmap = None;
        self.swap_chain = None;
        unsafe {
            self.d3d_context.ClearState();
            self.d3d_context.Flush();
        }
    }
}

#[inline]
const fn rgba(r: u8, g: u8, b: u8, a: f32) -> D2D1_COLOR_F {
    D2D1_COLOR_F {
        r: r as f32 / 255.0,
        g: g as f32 / 255.0,
        b: b as f32 / 255.0,
        a,
    }
}

#[inline]
const fn d2d_rect(r: RectF) -> D2D_RECT_F {
    D2D_RECT_F {
        left: r.left,
        top: r.top,
        right: r.right,
        bottom: r.bottom,
    }
}
