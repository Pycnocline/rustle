use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicIsize, AtomicU16, Ordering};

use mumble_core::PttKeyBind;
use windows::Win32::Foundation::{HINSTANCE, HWND, LPARAM, LRESULT, POINT, WPARAM};
use windows::Win32::Graphics::Gdi::{CreateBitmap, DeleteObject};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::System::Threading::GetCurrentThreadId;
use windows::Win32::UI::Input::{
    GetRawInputData, HRAWINPUT, RAWINPUT, RAWINPUTDEVICE, RAWINPUTHEADER,
    RegisterRawInputDevices, RID_INPUT, RIDEV_INPUTSINK, RIM_TYPEKEYBOARD, RIM_TYPEMOUSE,
};
use windows::Win32::UI::Shell::{
    NIF_ICON, NIF_MESSAGE, NIF_TIP, NIM_ADD, NIM_DELETE, NIM_MODIFY, NOTIFYICONDATAW,
    Shell_NotifyIconW,
};
use windows::Win32::UI::WindowsAndMessaging::{
    AppendMenuW, CreateIconIndirect, CreatePopupMenu, CreateWindowExW, DefWindowProcW, DestroyIcon,
    DestroyMenu, DestroyWindow, GWLP_USERDATA, GetCursorPos, GetWindowLongPtrW, HICON, HWND_MESSAGE,
    ICONINFO, IDC_ARROW, LoadCursorW, MF_CHECKED, MF_SEPARATOR, MF_STRING, MF_UNCHECKED,
    PostThreadMessageW, RegisterClassW, SetForegroundWindow, SetWindowLongPtrW, TPM_BOTTOMALIGN,
    TPM_LEFTALIGN, TPM_RETURNCMD, TrackPopupMenu, WM_APP, WM_DESTROY, WM_INPUT, WM_LBUTTONDBLCLK,
    WM_LBUTTONUP, WM_RBUTTONUP, WNDCLASSW,
};
use windows::core::{PCWSTR, w};

pub const WM_APP_TRAY_CALLBACK: u32 = WM_APP + 10;
pub const WM_APP_SHOW_MAIN: u32 = WM_APP + 11;
pub const WM_APP_TOGGLE_MUTE: u32 = WM_APP + 12;
pub const WM_APP_TOGGLE_DEAF: u32 = WM_APP + 13;
pub const WM_APP_QUIT_APP: u32 = WM_APP + 14;
pub const WM_APP_CORE_UPDATE: u32 = WM_APP + 15;
pub const WM_APP_HIDE_TO_TRAY: u32 = WM_APP + 16;
pub const WM_APP_OPEN_CONNECT: u32 = WM_APP + 17;
pub const WM_APP_OPEN_SETTINGS: u32 = WM_APP + 18;

const TRAY_ICON_ID: u32 = 1;
const IDM_SHOW: usize = 1001;
const IDM_MUTE: usize = 1002;
const IDM_DEAF: usize = 1003;
const IDM_EXIT: usize = 1004;

// Raw input mouse button bitmasks
const RI_MOUSE_BUTTON_4_DOWN: u16 = 0x0040;
const RI_MOUSE_BUTTON_4_UP: u16 = 0x0080;
const RI_MOUSE_BUTTON_5_DOWN: u16 = 0x0100;
const RI_MOUSE_BUTTON_5_UP: u16 = 0x0200;
const RI_KEY_BREAK: u16 = 0x0001;
const RI_KEY_E0: u16 = 0x0002;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrayStatusKind {
    Disconnected,
    Connected,
    Muted,
    SilentAlert,
}

/// Shared lock-free PTT configuration updated from settings and read on WM_INPUT.
pub struct RawPttConfig {
    pub bind_kind: AtomicU16,
}

impl RawPttConfig {
    pub fn new(bind: PttKeyBind) -> Self {
        Self {
            bind_kind: AtomicU16::new(encode_bind(bind)),
        }
    }

    pub fn set(&self, bind: PttKeyBind) {
        self.bind_kind.store(encode_bind(bind), Ordering::Relaxed);
    }

    pub fn get(&self) -> PttKeyBind {
        decode_bind(self.bind_kind.load(Ordering::Relaxed))
    }
}

fn encode_bind(b: PttKeyBind) -> u16 {
    match b {
        PttKeyBind::RightCtrl => 0x8001,
        PttKeyBind::LeftAlt => 0x8002,
        PttKeyBind::RightAlt => 0x8003,
        PttKeyBind::CapsLock => 0x8004,
        PttKeyBind::KeyV => 0x8005,
        PttKeyBind::KeyB => 0x8006,
        PttKeyBind::F1 => 0x8007,
        PttKeyBind::F2 => 0x8008,
        PttKeyBind::F3 => 0x8009,
        PttKeyBind::F4 => 0x800A,
        PttKeyBind::MouseX1 => 0x800B,
        PttKeyBind::MouseX2 => 0x800C,
        PttKeyBind::CustomVk(vk) => vk & 0x00FF,
    }
}

fn decode_bind(code: u16) -> PttKeyBind {
    match code {
        0x8001 => PttKeyBind::RightCtrl,
        0x8002 => PttKeyBind::LeftAlt,
        0x8003 => PttKeyBind::RightAlt,
        0x8004 => PttKeyBind::CapsLock,
        0x8005 => PttKeyBind::KeyV,
        0x8006 => PttKeyBind::KeyB,
        0x8007 => PttKeyBind::F1,
        0x8008 => PttKeyBind::F2,
        0x8009 => PttKeyBind::F3,
        0x800A => PttKeyBind::F4,
        0x800B => PttKeyBind::MouseX1,
        0x800C => PttKeyBind::MouseX2,
        vk => PttKeyBind::CustomVk(vk),
    }
}

struct TrayState {
    ptt_flag: Arc<AtomicBool>,
    ptt_bind: Arc<RawPttConfig>,
    ui_thread_id: u32,
    is_muted: Arc<AtomicBool>,
    is_deaf: Arc<AtomicBool>,
}

/// Persistent zero-VRAM `HWND_MESSAGE` window hosting:
/// 1) System tray icon (`Shell_NotifyIconW`)
/// 2) Global Raw Input PTT (`RIDEV_INPUTSINK`) even when main UI window is destroyed!
pub struct TrayHost {
    hwnd: HWND,
    icons: [HICON; 4],
    current_status: TrayStatusKind,
    state_ptr: *mut TrayState,
    is_muted: Arc<AtomicBool>,
    is_deaf: Arc<AtomicBool>,
    ui_hwnd_raw: Arc<AtomicIsize>,
}

impl TrayHost {
    pub fn create(
        ptt_flag: Arc<AtomicBool>,
        ptt_bind: Arc<RawPttConfig>,
        ui_hwnd_raw: Arc<AtomicIsize>,
    ) -> Result<Self, String> {
        let hinstance: HINSTANCE = unsafe { GetModuleHandleW(None) }
            .map_err(|e| format!("GetModuleHandleW failed: {e}"))?
            .into();

        let class_name = w!("MumbleLiteTrayHostClass");
        let wc = WNDCLASSW {
            lpfnWndProc: Some(tray_wnd_proc),
            hInstance: hinstance,
            hCursor: unsafe { LoadCursorW(None, IDC_ARROW).unwrap_or_default() },
            lpszClassName: class_name,
            ..Default::default()
        };
        unsafe {
            RegisterClassW(&wc);
        }

        let is_muted = Arc::new(AtomicBool::new(false));
        let is_deaf = Arc::new(AtomicBool::new(false));
        let ui_thread_id = unsafe { GetCurrentThreadId() };

        let state = Box::new(TrayState {
            ptt_flag,
            ptt_bind,
            ui_thread_id,
            is_muted: Arc::clone(&is_muted),
            is_deaf: Arc::clone(&is_deaf),
        });
        let state_ptr = Box::into_raw(state);

        let hwnd = unsafe {
            CreateWindowExW(
                Default::default(),
                class_name,
                w!("MumbleLiteTrayHost"),
                Default::default(),
                0,
                0,
                0,
                0,
                Some(HWND_MESSAGE),
                None,
                Some(hinstance),
                Some(state_ptr as *const _),
            )
        }
        .map_err(|e| format!("CreateWindowExW(HWND_MESSAGE) failed: {e}"))?;

        unsafe {
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, state_ptr as isize);
        }

        register_global_raw_input(hwnd)?;

        let icons = [
            create_status_icon(0x78, 0x82, 0x90), // Disconnected gray
            create_status_icon(0x2E, 0xA0, 0x43), // Connected green
            create_status_icon(0xD9, 0x77, 0x06), // Muted amber
            create_status_icon(0xDC, 0x26, 0x26), // Silent mic alert red
        ];

        let mut nid = NOTIFYICONDATAW {
            cbSize: std::mem::size_of::<NOTIFYICONDATAW>() as u32,
            hWnd: hwnd,
            uID: TRAY_ICON_ID,
            uFlags: NIF_MESSAGE | NIF_ICON | NIF_TIP,
            uCallbackMessage: WM_APP_TRAY_CALLBACK,
            hIcon: icons[0],
            ..Default::default()
        };
        write_tip(&mut nid.szTip, "Mumble Lite — Disconnected");
        unsafe {
            let _ = Shell_NotifyIconW(NIM_ADD, &nid);
        }

        Ok(Self {
            hwnd,
            icons,
            current_status: TrayStatusKind::Disconnected,
            state_ptr,
            is_muted,
            is_deaf,
            ui_hwnd_raw,
        })
    }

    pub fn set_main_window(&self, hwnd: Option<HWND>) {
        let raw = hwnd.map(|h| h.0 as isize).unwrap_or(0);
        self.ui_hwnd_raw.store(raw, Ordering::Release);
    }

    pub fn update_status(
        &mut self,
        status: TrayStatusKind,
        muted: bool,
        deaf: bool,
        tooltip: &str,
    ) {
        self.is_muted.store(muted, Ordering::Relaxed);
        self.is_deaf.store(deaf, Ordering::Relaxed);
        self.current_status = status;

        let icon_idx = match status {
            TrayStatusKind::Disconnected => 0,
            TrayStatusKind::Connected => 1,
            TrayStatusKind::Muted => 2,
            TrayStatusKind::SilentAlert => 3,
        };
        let mut nid = NOTIFYICONDATAW {
            cbSize: std::mem::size_of::<NOTIFYICONDATAW>() as u32,
            hWnd: self.hwnd,
            uID: TRAY_ICON_ID,
            uFlags: NIF_ICON | NIF_TIP,
            hIcon: self.icons[icon_idx],
            ..Default::default()
        };
        write_tip(&mut nid.szTip, tooltip);
        unsafe {
            let _ = Shell_NotifyIconW(NIM_MODIFY, &nid);
        }
    }
}

impl Drop for TrayHost {
    fn drop(&mut self) {
        let nid = NOTIFYICONDATAW {
            cbSize: std::mem::size_of::<NOTIFYICONDATAW>() as u32,
            hWnd: self.hwnd,
            uID: TRAY_ICON_ID,
            ..Default::default()
        };
        unsafe {
            let _ = Shell_NotifyIconW(NIM_DELETE, &nid);
            let _ = DestroyWindow(self.hwnd);
        }
        for icon in self.icons {
            if !icon.is_invalid() {
                unsafe {
                    let _ = DestroyIcon(icon);
                }
            }
        }
        if !self.state_ptr.is_null() {
            unsafe {
                drop(Box::from_raw(self.state_ptr));
            }
            self.state_ptr = std::ptr::null_mut();
        }
    }
}

fn register_global_raw_input(hwnd: HWND) -> Result<(), String> {
    let devices = [
        // Keyboard
        RAWINPUTDEVICE {
            usUsagePage: 0x01,
            usUsage: 0x06,
            dwFlags: RIDEV_INPUTSINK,
            hwndTarget: hwnd,
        },
        // Mouse (for X1/X2 side buttons)
        RAWINPUTDEVICE {
            usUsagePage: 0x01,
            usUsage: 0x02,
            dwFlags: RIDEV_INPUTSINK,
            hwndTarget: hwnd,
        },
    ];
    unsafe {
        RegisterRawInputDevices(&devices, std::mem::size_of::<RAWINPUTDEVICE>() as u32)
            .map_err(|e| format!("RegisterRawInputDevices failed: {e}"))
    }
}

unsafe extern "system" fn tray_wnd_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    let ptr = unsafe { GetWindowLongPtrW(hwnd, GWLP_USERDATA) as *const TrayState };

    match msg {
        WM_INPUT if !ptr.is_null() => {
            let state = unsafe { &*ptr };
            handle_raw_input(HRAWINPUT(lparam.0 as *mut _), state);
            LRESULT(0)
        }
        WM_APP_TRAY_CALLBACK if !ptr.is_null() => {
            let ev = (lparam.0 as u32) & 0xFFFF;
            let state = unsafe { &*ptr };
            match ev {
                WM_LBUTTONDBLCLK | WM_LBUTTONUP => {
                    post_ui_thread(state.ui_thread_id, WM_APP_SHOW_MAIN);
                }
                WM_RBUTTONUP => {
                    show_tray_menu(hwnd, state);
                }
                _ => {}
            }
            LRESULT(0)
        }
        WM_DESTROY => LRESULT(0),
        _ => unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) },
    }
}

fn post_ui_thread(thread_id: u32, msg: u32) {
    unsafe {
        let _ = PostThreadMessageW(thread_id, msg, WPARAM(0), LPARAM(0));
    }
}

fn show_tray_menu(tray_hwnd: HWND, state: &TrayState) {
    unsafe {
        let Ok(menu) = CreatePopupMenu() else { return };
        let muted = state.is_muted.load(Ordering::Relaxed);
        let deaf = state.is_deaf.load(Ordering::Relaxed);

        let _ = AppendMenuW(menu, MF_STRING, IDM_SHOW, w!("Show Mumble Lite"));
        let _ = AppendMenuW(menu, MF_SEPARATOR, 0, PCWSTR::null());
        let _ = AppendMenuW(
            menu,
            MF_STRING | if muted { MF_CHECKED } else { MF_UNCHECKED },
            IDM_MUTE,
            w!("Mute Microphone"),
        );
        let _ = AppendMenuW(
            menu,
            MF_STRING | if deaf { MF_CHECKED } else { MF_UNCHECKED },
            IDM_DEAF,
            w!("Deafen Audio"),
        );
        let _ = AppendMenuW(menu, MF_SEPARATOR, 0, PCWSTR::null());
        let _ = AppendMenuW(menu, MF_STRING, IDM_EXIT, w!("Exit"));

        let mut pt = POINT::default();
        let _ = GetCursorPos(&mut pt);
        let _ = SetForegroundWindow(tray_hwnd);
        let cmd = TrackPopupMenu(
            menu,
            TPM_RETURNCMD | TPM_LEFTALIGN | TPM_BOTTOMALIGN,
            pt.x,
            pt.y,
            Some(0),
            tray_hwnd,
            None,
        );
        let _ = DestroyMenu(menu);

        match cmd.0 as usize {
            IDM_SHOW => post_ui_thread(state.ui_thread_id, WM_APP_SHOW_MAIN),
            IDM_MUTE => post_ui_thread(state.ui_thread_id, WM_APP_TOGGLE_MUTE),
            IDM_DEAF => post_ui_thread(state.ui_thread_id, WM_APP_TOGGLE_DEAF),
            IDM_EXIT => post_ui_thread(state.ui_thread_id, WM_APP_QUIT_APP),
            _ => {}
        }
    }
}

#[inline]
fn handle_raw_input(hraw: HRAWINPUT, state: &TrayState) {
    // Fixed stack buffer: ZERO heap allocation on Raw Input events.
    let mut stack_buf = [0u8; 64];
    let mut size = stack_buf.len() as u32;
    let hdr_size = std::mem::size_of::<RAWINPUTHEADER>() as u32;
    let copied = unsafe {
        GetRawInputData(
            hraw,
            RID_INPUT,
            Some(stack_buf.as_mut_ptr() as *mut _),
            &mut size,
            hdr_size,
        )
    };
    if copied == u32::MAX || (copied as usize) < std::mem::size_of::<RAWINPUTHEADER>() {
        return;
    }

    let raw = unsafe { &*(stack_buf.as_ptr() as *const RAWINPUT) };
    let bind = state.ptt_bind.get();

    if raw.header.dwType == RIM_TYPEKEYBOARD.0 {
        let kb = unsafe { raw.data.keyboard };
        let is_up = (kb.Flags & RI_KEY_BREAK) != 0;
        let is_e0 = (kb.Flags & RI_KEY_E0) != 0;
        let vkey = kb.VKey;

        let matched = match bind {
            PttKeyBind::RightCtrl => vkey == 0x11 && is_e0,
            PttKeyBind::LeftAlt => vkey == 0x12 && !is_e0,
            PttKeyBind::RightAlt => vkey == 0x12 && is_e0,
            PttKeyBind::CapsLock => vkey == 0x14,
            PttKeyBind::KeyV => vkey == 0x56,
            PttKeyBind::KeyB => vkey == 0x42,
            PttKeyBind::F1 => vkey == 0x70,
            PttKeyBind::F2 => vkey == 0x71,
            PttKeyBind::F3 => vkey == 0x72,
            PttKeyBind::F4 => vkey == 0x73,
            PttKeyBind::CustomVk(vk) => vkey == vk,
            PttKeyBind::MouseX1 | PttKeyBind::MouseX2 => false,
        };
        if matched {
            state.ptt_flag.store(!is_up, Ordering::Relaxed);
        }
    } else if raw.header.dwType == RIM_TYPEMOUSE.0 {
        let mouse = unsafe { raw.data.mouse };
        let btn_flags = unsafe { mouse.Anonymous.Anonymous.usButtonFlags };
        match bind {
            PttKeyBind::MouseX1 => {
                if (btn_flags & RI_MOUSE_BUTTON_4_DOWN) != 0 {
                    state.ptt_flag.store(true, Ordering::Relaxed);
                } else if (btn_flags & RI_MOUSE_BUTTON_4_UP) != 0 {
                    state.ptt_flag.store(false, Ordering::Relaxed);
                }
            }
            PttKeyBind::MouseX2 => {
                if (btn_flags & RI_MOUSE_BUTTON_5_DOWN) != 0 {
                    state.ptt_flag.store(true, Ordering::Relaxed);
                } else if (btn_flags & RI_MOUSE_BUTTON_5_UP) != 0 {
                    state.ptt_flag.store(false, Ordering::Relaxed);
                }
            }
            _ => {}
        }
    }
}

fn write_tip(dst: &mut [u16; 128], text: &str) {
    dst.fill(0);
    for (i, unit) in text.encode_utf16().take(127).enumerate() {
        dst[i] = unit;
    }
}

/// Generates a crisp 16x16 32-bpp tray icon purely in memory (no .ico resource needed).
fn create_status_icon(r: u8, g: u8, b: u8) -> HICON {
    let mut pixels = [0u32; 16 * 16];
    let cx = 7.5f32;
    let cy = 7.5f32;
    for y in 0..16 {
        for x in 0..16 {
            let dx = x as f32 - cx;
            let dy = y as f32 - cy;
            let dist = (dx * dx + dy * dy).sqrt();
            if dist <= 6.2 {
                let inner = dist <= 4.6;
                let (cr, cg, cb, ca) = if inner {
                    (r, g, b, 255)
                } else {
                    (245, 247, 250, 255)
                };
                let dot = (dx * dx + dy * dy).sqrt() <= 1.8;
                let (fr, fg, fb) = if dot { (255, 255, 255) } else { (cr, cg, cb) };
                pixels[y * 16 + x] =
                    ((ca as u32) << 24) | ((fr as u32) << 16) | ((fg as u32) << 8) | (fb as u32);
            }
        }
    }
    let mask_bits = [0u8; 16 * 4];
    unsafe {
        let color_bmp = CreateBitmap(16, 16, 1, 32, Some(pixels.as_ptr() as *const _));
        let mask_bmp = CreateBitmap(16, 16, 1, 1, Some(mask_bits.as_ptr() as *const _));
        let info = ICONINFO {
            fIcon: true.into(),
            xHotspot: 0,
            yHotspot: 0,
            hbmMask: mask_bmp,
            hbmColor: color_bmp,
        };
        let hicon = CreateIconIndirect(&info).unwrap_or_default();
        let _ = DeleteObject(color_bmp.into());
        let _ = DeleteObject(mask_bmp.into());
        hicon
    }
}
