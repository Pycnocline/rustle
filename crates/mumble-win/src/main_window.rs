use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicIsize, Ordering};

use mumble_core::{ConnectionStatus, CoreCommand, CoreEngine, RxNoiseSuppressionMode, build_tree_rows};
use windows::Win32::Foundation::{HWND, LPARAM, LRESULT, POINT, RECT, WPARAM};
use windows::Win32::Graphics::Gdi::{DEFAULT_GUI_FONT, GetStockObject, HFONT, ValidateRect};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::HiDpi::GetDpiForWindow;
use windows::Win32::UI::Input::KeyboardAndMouse::{ReleaseCapture, SetCapture};
use windows::Win32::UI::WindowsAndMessaging::{
    AppendMenuW, CW_USEDEFAULT, CreatePopupMenu, CreateWindowExW, DefWindowProcW, DestroyMenu,
    DestroyWindow, ES_AUTOHSCROLL, GWLP_USERDATA, GetClientRect, GetCursorPos, GetWindowLongPtrW,
    GetWindowTextW, HMENU, IDC_ARROW, IDC_SIZEWE, KillTimer, LoadCursorW, MF_CHECKED, MF_POPUP,
    MF_SEPARATOR, MF_STRING, MF_UNCHECKED, PostThreadMessageW, RegisterClassW, SC_MINIMIZE,
    SW_SHOW, SWP_NOZORDER, SendMessageW, SetCursor, SetTimer, SetWindowLongPtrW, SetWindowPos,
    SetWindowTextW, ShowWindow, TPM_LEFTALIGN, TPM_RETURNCMD, TPM_TOPALIGN, TrackPopupMenu,
    WM_CLOSE, WM_DESTROY, WM_LBUTTONDBLCLK, WM_LBUTTONDOWN, WM_LBUTTONUP, WM_MOUSEMOVE,
    WM_MOUSEWHEEL, WM_PAINT, WM_RBUTTONUP, WM_SETFONT, WM_SIZE, WM_SYSCOMMAND, WM_TIMER,
    WNDCLASSW, WS_BORDER, WS_CHILD, WS_CLIPCHILDREN, WS_OVERLAPPEDWINDOW, WS_VISIBLE,
};
use windows::core::{PCWSTR, w};

use crate::d2d_renderer::{D2DRenderer, UiInteractionState};
use crate::layout::{HitTarget, LayoutMetrics, ToolbarAction, hit_test};
use crate::tray_host::{
    WM_APP_CORE_UPDATE, WM_APP_HIDE_TO_TRAY, WM_APP_OPEN_CONNECT, WM_APP_OPEN_SETTINGS,
    WM_APP_QUIT_APP,
};

const TIMER_METER_ID: usize = 1;
const IDC_CHAT_INPUT: isize = 500;

const IDM_USR_MUTE: usize = 2001;
const IDM_USR_PRIO: usize = 2002;
const IDM_USR_LUFS_RESET: usize = 2003;
const IDM_USR_VOL_50: usize = 2010;
const IDM_USR_VOL_75: usize = 2011;
const IDM_USR_VOL_100: usize = 2012;
const IDM_USR_VOL_125: usize = 2013;
const IDM_USR_VOL_150: usize = 2014;
const IDM_USR_VOL_200: usize = 2015;
const IDM_USR_NS_OFF: usize = 2020;
const IDM_USR_NS_LIGHT: usize = 2021;
const IDM_USR_NS_HEAVY: usize = 2022;

struct WindowInner {
    core: Arc<CoreEngine>,
    minimize_to_tray: Arc<AtomicBool>,
    ui_thread_id: u32,
    renderer: Option<D2DRenderer>,
    ui_state: UiInteractionState,
    splitter_ratio: f32,
    dragging_splitter: bool,
    chat_input: HWND,
    last_silent_alert: bool,
}

/// Transient main window owning the Win32 `HWND`, native IME `EDIT` chat input,
/// and the GPU `D2DRenderer`. Destroyed completely when minimized to tray -> zero VRAM.
pub struct MainWindow {
    hwnd: HWND,
    inner_ptr: *mut WindowInner,
    ui_hwnd_raw: Arc<AtomicIsize>,
}

impl MainWindow {
    pub fn create(
        core: Arc<CoreEngine>,
        minimize_to_tray: Arc<AtomicBool>,
        ui_hwnd_raw: Arc<AtomicIsize>,
        ui_thread_id: u32,
        width: i32,
        height: i32,
        splitter_ratio: f32,
    ) -> Result<Self, String> {
        let hinst = unsafe { GetModuleHandleW(None) }
            .map_err(|e| format!("GetModuleHandleW failed: {e}"))?
            .into();
        let class = w!("MumbleLiteMainWindowClass");
        let wc = WNDCLASSW {
            lpfnWndProc: Some(main_wnd_proc),
            hInstance: hinst,
            hCursor: unsafe { LoadCursorW(None, IDC_ARROW).unwrap_or_default() },
            lpszClassName: class,
            ..Default::default()
        };
        unsafe {
            RegisterClassW(&wc);
        }

        let inner = Box::new(WindowInner {
            core: Arc::clone(&core),
            minimize_to_tray,
            ui_thread_id,
            renderer: None,
            ui_state: UiInteractionState::default(),
            splitter_ratio: splitter_ratio.clamp(0.22, 0.72),
            dragging_splitter: false,
            chat_input: HWND::default(),
            last_silent_alert: false,
        });
        let inner_ptr = Box::into_raw(inner);

        let hwnd = unsafe {
            CreateWindowExW(
                Default::default(),
                class,
                w!("Mumble Lite"),
                WS_OVERLAPPEDWINDOW | WS_CLIPCHILDREN | WS_VISIBLE,
                CW_USEDEFAULT,
                CW_USEDEFAULT,
                width.max(480),
                height.max(340),
                None,
                None,
                Some(hinst),
                None,
            )
        }
        .map_err(|e| {
            unsafe { drop(Box::from_raw(inner_ptr)) };
            format!("CreateWindowExW failed: {e}")
        })?;

        unsafe {
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, inner_ptr as isize);
        }

        // Create native Win32 EDIT control for zero-overhead IME chat input.
        let mut edit_style = WS_CHILD | WS_VISIBLE | WS_BORDER;
        edit_style.0 |= ES_AUTOHSCROLL as u32;
        let chat_input = unsafe {
            CreateWindowExW(
                Default::default(),
                w!("EDIT"),
                w!(""),
                edit_style,
                0,
                0,
                100,
                24,
                Some(hwnd),
                Some(HMENU(IDC_CHAT_INPUT as *mut _)),
                Some(hinst),
                None,
            )
        }
        .unwrap_or_default();

        unsafe {
            let font = HFONT(GetStockObject(DEFAULT_GUI_FONT).0);
            let _ = SendMessageW(chat_input, WM_SETFONT, Some(WPARAM(font.0 as usize)), Some(LPARAM(1)));
        }

        let (px_w, px_h, dpi) = client_size_and_dpi(hwnd);
        let renderer = D2DRenderer::new(hwnd, px_w, px_h, dpi)
            .map_err(|e| format!("D2DRenderer init failed: {e}"))?;

        unsafe {
            let st = &mut *inner_ptr;
            st.chat_input = chat_input;
            st.renderer = Some(renderer);
            reposition_chat_input(hwnd, st);
            let _ = ShowWindow(hwnd, SW_SHOW);
            let _ = SetTimer(Some(hwnd), TIMER_METER_ID, 33, None);
        }

        ui_hwnd_raw.store(hwnd.0 as isize, Ordering::Release);

        Ok(Self {
            hwnd,
            inner_ptr,
            ui_hwnd_raw,
        })
    }

    pub fn hwnd(&self) -> HWND {
        self.hwnd
    }

    pub fn chat_input_hwnd(&self) -> HWND {
        unsafe { (*self.inner_ptr).chat_input }
    }

    pub fn splitter_ratio(&self) -> f32 {
        unsafe { (*self.inner_ptr).splitter_ratio }
    }

    pub fn send_chat_input(&self) {
        let chat_hwnd = self.chat_input_hwnd();
        if chat_hwnd.is_invalid() {
            return;
        }
        let mut buf = [0u16; 1024];
        let len = unsafe { GetWindowTextW(chat_hwnd, &mut buf) };
        if len > 0 {
            let msg = String::from_utf16_lossy(&buf[..len as usize]);
            unsafe {
                let _ = SetWindowTextW(chat_hwnd, w!(""));
            }
            let core = unsafe { &(*self.inner_ptr).core };
            core.send(CoreCommand::SendText {
                channel_id: None,
                message: msg,
            });
        }
    }

    /// Destroys the main window and drops the Direct2D/D3D11 SwapChain completely -> 0 VRAM!
    pub fn destroy_for_tray(mut self) {
        self.cleanup();
    }

    fn cleanup(&mut self) {
        self.ui_hwnd_raw.store(0, Ordering::Release);
        if !self.hwnd.is_invalid() {
            unsafe {
                let _ = KillTimer(Some(self.hwnd), TIMER_METER_ID);
            }
            if !self.inner_ptr.is_null() {
                unsafe {
                    // Explicitly drop D2DRenderer + SwapChain + flush D3D11 BEFORE DestroyWindow!
                    (*self.inner_ptr).renderer = None;
                }
            }
            unsafe {
                let _ = DestroyWindow(self.hwnd);
            }
            self.hwnd = HWND::default();
        }
        if !self.inner_ptr.is_null() {
            unsafe {
                drop(Box::from_raw(self.inner_ptr));
            }
            self.inner_ptr = std::ptr::null_mut();
        }
    }
}

impl Drop for MainWindow {
    fn drop(&mut self) {
        self.cleanup();
    }
}

unsafe extern "system" fn main_wnd_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    let ptr = unsafe { GetWindowLongPtrW(hwnd, GWLP_USERDATA) as *mut WindowInner };
    if ptr.is_null() {
        return unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) };
    }
    let st = unsafe { &mut *ptr };

    match msg {
        WM_SIZE => {
            let (px_w, px_h, dpi) = client_size_and_dpi(hwnd);
            if let Some(r) = st.renderer.as_mut() {
                let _ = r.resize(px_w, px_h, dpi);
            }
            reposition_chat_input(hwnd, st);
            render_window(hwnd, st);
            LRESULT(0)
        }
        WM_TIMER | WM_APP_CORE_UPDATE => {
            render_window(hwnd, st);
            LRESULT(0)
        }
        WM_PAINT => {
            render_window(hwnd, st);
            unsafe {
                let _ = ValidateRect(Some(hwnd), None);
            }
            LRESULT(0)
        }
        WM_LBUTTONDOWN => {
            let (x, y) = mouse_dip(hwnd, lparam);
            let snap = st.core.snapshot();
            let rows = build_tree_rows(&snap, &st.ui_state.collapsed_channels);
            let layout = compute_layout(hwnd, st, snap.diagnostics.capture_silent_alert);
            match hit_test(x, y, &layout, &rows, st.ui_state.tree_scroll_y) {
                HitTarget::Toolbar(action) => handle_toolbar(st, &snap, action),
                HitTarget::Splitter => {
                    st.dragging_splitter = true;
                    unsafe {
                        SetCapture(hwnd);
                    }
                }
                HitTarget::ChannelChevron { id } => {
                    if !st.ui_state.collapsed_channels.remove(&id) {
                        st.ui_state.collapsed_channels.insert(id);
                    }
                    render_window(hwnd, st);
                }
                HitTarget::ChannelRow { id } => {
                    st.ui_state.selected_channel = Some(id);
                    st.ui_state.selected_user = None;
                    render_window(hwnd, st);
                }
                HitTarget::UserRow { session } => {
                    st.ui_state.selected_user = Some(session);
                    st.ui_state.selected_channel = None;
                    render_window(hwnd, st);
                }
                _ => {}
            }
            LRESULT(0)
        }
        WM_LBUTTONDBLCLK => {
            let (x, y) = mouse_dip(hwnd, lparam);
            let snap = st.core.snapshot();
            let rows = build_tree_rows(&snap, &st.ui_state.collapsed_channels);
            let layout = compute_layout(hwnd, st, snap.diagnostics.capture_silent_alert);
            if let HitTarget::ChannelRow { id } =
                hit_test(x, y, &layout, &rows, st.ui_state.tree_scroll_y)
            {
                st.core.send(CoreCommand::JoinChannel(id));
            }
            LRESULT(0)
        }
        WM_RBUTTONUP => {
            let (x, y) = mouse_dip(hwnd, lparam);
            let snap = st.core.snapshot();
            let rows = build_tree_rows(&snap, &st.ui_state.collapsed_channels);
            let layout = compute_layout(hwnd, st, snap.diagnostics.capture_silent_alert);
            if let HitTarget::UserRow { session } =
                hit_test(x, y, &layout, &rows, st.ui_state.tree_scroll_y)
            {
                st.ui_state.selected_user = Some(session);
                show_user_context_menu(hwnd, st, &snap, session);
            }
            LRESULT(0)
        }
        WM_MOUSEMOVE => {
            let (x, y) = mouse_dip(hwnd, lparam);
            let layout = compute_layout(hwnd, st, st.last_silent_alert);
            if st.dragging_splitter {
                st.splitter_ratio = (x / layout.width.max(1.0)).clamp(0.22, 0.72);
                reposition_chat_input(hwnd, st);
                render_window(hwnd, st);
                return LRESULT(0);
            }
            let rows = Vec::new();
            let hit = hit_test(x, y, &layout, &rows, st.ui_state.tree_scroll_y);
            let new_hover = match hit {
                HitTarget::Toolbar(a) => Some(a),
                _ => None,
            };
            if matches!(hit, HitTarget::Splitter) {
                unsafe {
                    let _ = SetCursor(Some(LoadCursorW(None, IDC_SIZEWE).unwrap_or_default()));
                }
            }
            if st.ui_state.hover_toolbar != new_hover {
                st.ui_state.hover_toolbar = new_hover;
                render_window(hwnd, st);
            }
            LRESULT(0)
        }
        WM_LBUTTONUP => {
            if st.dragging_splitter {
                st.dragging_splitter = false;
                let ratio = st.splitter_ratio;
                st.core.update_ui_settings(|c| c.ui.splitter_ratio = ratio);
                unsafe {
                    let _ = ReleaseCapture();
                }
            }
            LRESULT(0)
        }
        WM_MOUSEWHEEL => {
            let delta = ((wparam.0 >> 16) as i16) as f32 / 120.0;
            let mut pt = POINT {
                x: (lparam.0 & 0xFFFF) as i16 as i32,
                y: ((lparam.0 >> 16) & 0xFFFF) as i16 as i32,
            };
            unsafe {
                let _ = windows::Win32::Graphics::Gdi::ScreenToClient(hwnd, &mut pt);
            }
            let dpi = unsafe { GetDpiForWindow(hwnd).max(96) as f32 };
            let x = pt.x as f32 * 96.0 / dpi;
            let y = pt.y as f32 * 96.0 / dpi;
            let layout = compute_layout(hwnd, st, st.last_silent_alert);
            if layout.tree_rect.contains(x, y) {
                st.ui_state.tree_scroll_y = (st.ui_state.tree_scroll_y - delta * 24.0).max(0.0);
                render_window(hwnd, st);
            } else if layout.chat_log_rect.contains(x, y) {
                if delta > 0.0 {
                    st.ui_state.chat_scroll_lines = st.ui_state.chat_scroll_lines.saturating_add(2);
                } else {
                    st.ui_state.chat_scroll_lines = st.ui_state.chat_scroll_lines.saturating_sub(2);
                }
                render_window(hwnd, st);
            }
            LRESULT(0)
        }
        WM_SYSCOMMAND => {
            if (wparam.0 & 0xFFF0) == SC_MINIMIZE as usize && st.minimize_to_tray.load(Ordering::Relaxed)
            {
                unsafe {
                    let _ = PostThreadMessageW(st.ui_thread_id, WM_APP_HIDE_TO_TRAY, WPARAM(0), LPARAM(0));
                }
                return LRESULT(0);
            }
            unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
        }
        WM_CLOSE => {
            let msg_to_post = if st.minimize_to_tray.load(Ordering::Relaxed) {
                WM_APP_HIDE_TO_TRAY
            } else {
                WM_APP_QUIT_APP
            };
            unsafe {
                let _ = PostThreadMessageW(st.ui_thread_id, msg_to_post, WPARAM(0), LPARAM(0));
            }
            LRESULT(0)
        }
        WM_DESTROY => LRESULT(0),
        _ => unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) },
    }
}

fn handle_toolbar(st: &WindowInner, snap: &mumble_core::UiSnapshot, action: ToolbarAction) {
    match action {
        ToolbarAction::ConnectToggle => {
            if matches!(snap.status, ConnectionStatus::Connected { .. } | ConnectionStatus::Connecting { .. }) {
                st.core.send(CoreCommand::Disconnect);
            } else {
                unsafe {
                    let _ = PostThreadMessageW(st.ui_thread_id, WM_APP_OPEN_CONNECT, WPARAM(0), LPARAM(0));
                }
            }
        }
        ToolbarAction::MuteToggle => {
            st.core.send(CoreCommand::SetSelfMute(!snap.self_mute));
        }
        ToolbarAction::DeafToggle => {
            st.core.send(CoreCommand::SetSelfDeaf(!snap.self_deaf));
        }
        ToolbarAction::Settings => {
            unsafe {
                let _ = PostThreadMessageW(st.ui_thread_id, WM_APP_OPEN_SETTINGS, WPARAM(0), LPARAM(0));
            }
        }
        ToolbarAction::MinimizeToTray => {
            unsafe {
                let _ = PostThreadMessageW(st.ui_thread_id, WM_APP_HIDE_TO_TRAY, WPARAM(0), LPARAM(0));
            }
        }
    }
}

fn show_user_context_menu(
    hwnd: HWND,
    st: &WindowInner,
    snap: &mumble_core::UiSnapshot,
    session: u32,
) {
    let Some(user) = snap.users.get(&session) else {
        return;
    };
    if user.is_self {
        return;
    }

    unsafe {
        let Ok(menu) = CreatePopupMenu() else { return };
        let Ok(vol_menu) = CreatePopupMenu() else {
            let _ = DestroyMenu(menu);
            return;
        };
        let Ok(ns_menu) = CreatePopupMenu() else {
            let _ = DestroyMenu(vol_menu);
            let _ = DestroyMenu(menu);
            return;
        };

        let _ = AppendMenuW(
            menu,
            MF_STRING | if user.prefs.local_mute { MF_CHECKED } else { MF_UNCHECKED },
            IDM_USR_MUTE,
            w!("Local Mute"),
        );
        let _ = AppendMenuW(
            menu,
            MF_STRING | if user.prefs.local_priority { MF_CHECKED } else { MF_UNCHECKED },
            IDM_USR_PRIO,
            w!("Priority Speaker (Smart Ducking)"),
        );

        let vols = [
            (IDM_USR_VOL_50, 0.50, w!("50%")),
            (IDM_USR_VOL_75, 0.75, w!("75%")),
            (IDM_USR_VOL_100, 1.00, w!("100%")),
            (IDM_USR_VOL_125, 1.25, w!("125%")),
            (IDM_USR_VOL_150, 1.50, w!("150%")),
            (IDM_USR_VOL_200, 2.00, w!("200%")),
        ];
        for (id, v, label) in vols {
            let chk = (user.prefs.volume - v).abs() < 0.05;
            let _ = AppendMenuW(
                vol_menu,
                MF_STRING | if chk { MF_CHECKED } else { MF_UNCHECKED },
                id,
                label,
            );
        }
        let _ = AppendMenuW(menu, MF_POPUP, vol_menu.0 as usize, w!("Local Volume"));

        let ns = user.prefs.ns_mode;
        let _ = AppendMenuW(
            ns_menu,
            MF_STRING | if ns == RxNoiseSuppressionMode::Off { MF_CHECKED } else { MF_UNCHECKED },
            IDM_USR_NS_OFF,
            w!("Off"),
        );
        let _ = AppendMenuW(
            ns_menu,
            MF_STRING | if ns == RxNoiseSuppressionMode::LightWebRtc { MF_CHECKED } else { MF_UNCHECKED },
            IDM_USR_NS_LIGHT,
            w!("Light (WebRTC NS)"),
        );
        let _ = AppendMenuW(
            ns_menu,
            MF_STRING | if ns == RxNoiseSuppressionMode::HeavyDeepFilter { MF_CHECKED } else { MF_UNCHECKED },
            IDM_USR_NS_HEAVY,
            w!("Heavy (DeepFilterNet3)"),
        );
        let _ = AppendMenuW(
            menu,
            MF_POPUP,
            ns_menu.0 as usize,
            w!("Noise Suppression (Lazy)"),
        );

        let _ = AppendMenuW(menu, MF_SEPARATOR, 0, PCWSTR::null());
        let _ = AppendMenuW(menu, MF_STRING, IDM_USR_LUFS_RESET, w!("Reset Gated LUFS"));

        let mut pt = POINT::default();
        let _ = GetCursorPos(&mut pt);
        let cmd = TrackPopupMenu(
            menu,
            TPM_RETURNCMD | TPM_LEFTALIGN | TPM_TOPALIGN,
            pt.x,
            pt.y,
            Some(0),
            hwnd,
            None,
        );
        let _ = DestroyMenu(menu);

        match cmd.0 as usize {
            IDM_USR_MUTE => st.core.send(CoreCommand::SetUserLocalMute {
                session,
                muted: !user.prefs.local_mute,
            }),
            IDM_USR_PRIO => st.core.send(CoreCommand::SetUserLocalPriority {
                session,
                priority: !user.prefs.local_priority,
            }),
            IDM_USR_LUFS_RESET => st.core.send(CoreCommand::ResetUserLufs { session }),
            IDM_USR_VOL_50 => st.core.send(CoreCommand::SetUserVolume { session, volume: 0.50 }),
            IDM_USR_VOL_75 => st.core.send(CoreCommand::SetUserVolume { session, volume: 0.75 }),
            IDM_USR_VOL_100 => st.core.send(CoreCommand::SetUserVolume { session, volume: 1.00 }),
            IDM_USR_VOL_125 => st.core.send(CoreCommand::SetUserVolume { session, volume: 1.25 }),
            IDM_USR_VOL_150 => st.core.send(CoreCommand::SetUserVolume { session, volume: 1.50 }),
            IDM_USR_VOL_200 => st.core.send(CoreCommand::SetUserVolume { session, volume: 2.00 }),
            IDM_USR_NS_OFF => st.core.send(CoreCommand::SetUserNsMode {
                session,
                mode: RxNoiseSuppressionMode::Off,
            }),
            IDM_USR_NS_LIGHT => st.core.send(CoreCommand::SetUserNsMode {
                session,
                mode: RxNoiseSuppressionMode::LightWebRtc,
            }),
            IDM_USR_NS_HEAVY => st.core.send(CoreCommand::SetUserNsMode {
                session,
                mode: RxNoiseSuppressionMode::HeavyDeepFilter,
            }),
            _ => {}
        }
    }
}

fn render_window(hwnd: HWND, st: &mut WindowInner) {
    let snap = st.core.snapshot();
    let silent_changed = st.last_silent_alert != snap.diagnostics.capture_silent_alert;
    st.last_silent_alert = snap.diagnostics.capture_silent_alert;
    if silent_changed {
        reposition_chat_input(hwnd, st);
    }

    let layout = compute_layout(hwnd, st, snap.diagnostics.capture_silent_alert);
    let rows = build_tree_rows(&snap, &st.ui_state.collapsed_channels);

    let need_recreate = if let Some(renderer) = st.renderer.as_mut() {
        renderer.render(&snap, &rows, &st.ui_state, &layout).is_err()
    } else {
        true
    };

    if need_recreate {
        st.renderer = None;
        let (px_w, px_h, dpi) = client_size_and_dpi(hwnd);
        if let Ok(mut fresh) = D2DRenderer::new(hwnd, px_w, px_h, dpi) {
            let _ = fresh.render(&snap, &rows, &st.ui_state, &layout);
            st.renderer = Some(fresh);
        }
    }
}

fn compute_layout(hwnd: HWND, st: &WindowInner, silent_alert: bool) -> LayoutMetrics {
    let (px_w, px_h, dpi) = client_size_and_dpi(hwnd);
    let scale = 96.0 / dpi;
    LayoutMetrics::compute(
        px_w as f32 * scale,
        px_h as f32 * scale,
        st.splitter_ratio,
        silent_alert,
    )
}

fn reposition_chat_input(hwnd: HWND, st: &WindowInner) {
    if st.chat_input.is_invalid() {
        return;
    }
    let (px_w, px_h, dpi) = client_size_and_dpi(hwnd);
    let dip_scale = dpi / 96.0;
    let layout = LayoutMetrics::compute(
        px_w as f32 / dip_scale,
        px_h as f32 / dip_scale,
        st.splitter_ratio,
        st.last_silent_alert,
    );
    let r = layout.chat_input_rect;
    let x = (r.left * dip_scale).round() as i32;
    let y = (r.top * dip_scale).round() as i32;
    let w = (r.width() * dip_scale).round().max(40.0) as i32;
    let h = (r.height() * dip_scale).round().max(20.0) as i32;
    unsafe {
        let _ = SetWindowPos(st.chat_input, None, x, y, w, h, SWP_NOZORDER);
    }
}

fn client_size_and_dpi(hwnd: HWND) -> (u32, u32, f32) {
    let mut rc = RECT::default();
    unsafe {
        let _ = GetClientRect(hwnd, &mut rc);
    }
    let w = (rc.right - rc.left).max(1) as u32;
    let h = (rc.bottom - rc.top).max(1) as u32;
    let dpi = unsafe { GetDpiForWindow(hwnd).max(96) as f32 };
    (w, h, dpi)
}

fn mouse_dip(hwnd: HWND, lparam: LPARAM) -> (f32, f32) {
    let x_px = (lparam.0 & 0xFFFF) as i16 as f32;
    let y_px = ((lparam.0 >> 16) & 0xFFFF) as i16 as f32;
    let dpi = unsafe { GetDpiForWindow(hwnd).max(96) as f32 };
    let scale = 96.0 / dpi;
    (x_px * scale, y_px * scale)
}
