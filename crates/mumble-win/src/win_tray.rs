#![cfg(windows)]

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicIsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::{self, JoinHandle};

use mumble_core::PttKeyBind;
use windows::Win32::Foundation::{HINSTANCE, HWND, LPARAM, LRESULT, POINT, WPARAM};
use windows::Win32::Graphics::Gdi::{CreateBitmap, DeleteObject};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::Input::{
    GetRawInputData, HRAWINPUT, RAWINPUT, RAWINPUTDEVICE, RAWINPUTHEADER, RAWKEYBOARD, RAWMOUSE,
    RegisterRawInputDevices, RID_INPUT, RIDEV_INPUTSINK, RIDEV_REMOVE, RIM_TYPEKEYBOARD,
    RIM_TYPEMOUSE,
};
use windows::Win32::UI::Shell::{
    NIF_ICON, NIF_MESSAGE, NIF_TIP, NIM_ADD, NIM_DELETE, NIM_MODIFY, NOTIFYICONDATAW,
    Shell_NotifyIconW,
};
use windows::Win32::UI::WindowsAndMessaging::{
    AppendMenuW, CreateIconIndirect, CreatePopupMenu, CreateWindowExW, DefWindowProcW, DestroyIcon,
    DestroyMenu, DestroyWindow, DispatchMessageW, GetCursorPos, GetMessageW, GetSystemMetrics,
    GetWindowLongPtrW, GWLP_USERDATA, HICON, HWND_MESSAGE, ICONINFO, IDC_ARROW, LoadCursorW,
    MF_CHECKED, MF_GRAYED, MF_SEPARATOR, MF_STRING, MF_UNCHECKED, MSG, PostMessageW,
    PostQuitMessage, RegisterClassW, SetForegroundWindow, SetWindowLongPtrW, SM_CXSMICON,
    TPM_BOTTOMALIGN, TPM_LEFTALIGN, TPM_RETURNCMD, TrackPopupMenu, TranslateMessage, WM_APP,
    WM_DESTROY, WM_INPUT, WM_LBUTTONDBLCLK, WM_LBUTTONUP, WM_NULL, WM_RBUTTONUP, WNDCLASSW,
};
use windows::core::{PCWSTR, w};

use crate::tray_icon::{TrayBaseState, TrayIconState, render_tray_icon_bgra_premul};

const WM_APP_TRAY_CALLBACK: u32 = WM_APP + 10;
const WM_APP_TRAY_SYNC: u32 = WM_APP + 11;
const WM_APP_TRAY_QUIT: u32 = WM_APP + 12;

const TRAY_ICON_ID: u32 = 1;
const IDM_SHOW: usize = 1001;
const IDM_MUTE: usize = 1002;
const IDM_DEAF: usize = 1003;
const IDM_EXIT: usize = 1004;
const IDM_RECORD: usize = 1005;

const RI_MOUSE_MIDDLE_BUTTON_DOWN: u16 = 0x0010;
const RI_MOUSE_MIDDLE_BUTTON_UP: u16 = 0x0020;
const RI_MOUSE_BUTTON_4_DOWN: u16 = 0x0040;
const RI_MOUSE_BUTTON_4_UP: u16 = 0x0080;
const RI_MOUSE_BUTTON_5_DOWN: u16 = 0x0100;
const RI_MOUSE_BUTTON_5_UP: u16 = 0x0200;
const RI_KEY_BREAK: u16 = 0x0001;
const RI_KEY_E0: u16 = 0x0002;

#[repr(C, align(8))]
struct AlignedRawInputBuf([u8; 64]);

const _: () = assert!(std::mem::size_of::<RAWINPUT>() <= 64);
const _: () = assert!(std::mem::align_of::<RAWINPUT>() <= 8);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HotkeyConfig {
    pub ptt_enabled: bool,
    pub ptt_bind: PttKeyBind,
    pub toggle_mute: Option<PttKeyBind>,
    pub toggle_deaf: Option<PttKeyBind>,
    pub whisper: Option<PttKeyBind>,
    pub push_to_mute: Option<PttKeyBind>,
    pub toggle_record: Option<PttKeyBind>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrayAction {
    ShowMain,
    ToggleMute,
    ToggleDeaf,
    ToggleRecord,
    PttChanged(bool),
    WhisperChanged(bool),
    PushToMuteChanged(bool),
    PttKeyCaptured(Option<PttKeyBind>),
    QuitApp,
}

#[derive(Clone, PartialEq, Eq)]
struct TrayDesiredState {
    state: TrayIconState,
    connected: bool,
    muted: bool,
    deaf: bool,
    recording: bool,
    zh: bool,
    tooltip: String,
    hotkeys: HotkeyConfig,
}

pub type TrayActionCallback = Arc<dyn Fn(TrayAction) + Send + Sync>;

/// Dedicated zero-VRAM `HWND_MESSAGE` tray & conditional Raw Input hotkey host.
/// Communicates strictly via `PostMessageW(hwnd, ...)` — never `PostThreadMessageW`.
pub struct WinTray {
    hwnd_raw: AtomicIsize,
    desired: Arc<Mutex<TrayDesiredState>>,
    capture_ptt: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl WinTray {
    pub fn start(
        ptt_flag: Arc<AtomicBool>,
        whisper_flag: Arc<AtomicBool>,
        push_to_mute_flag: Arc<AtomicBool>,
        hotkeys: HotkeyConfig,
        initial_zh: bool,
        on_action: TrayActionCallback,
    ) -> Result<Self, String> {
        let desired = Arc::new(Mutex::new(TrayDesiredState {
            state: TrayIconState {
                base: TrayBaseState::Disconnected,
                recording: false,
            },
            connected: false,
            muted: false,
            deaf: false,
            recording: false,
            zh: initial_zh,
            tooltip: if initial_zh {
                "Rustle · 未连接".to_owned()
            } else {
                "Rustle · Disconnected".to_owned()
            },
            hotkeys,
        }));
        let capture_ptt = Arc::new(AtomicBool::new(false));
        let desired_thr = Arc::clone(&desired);
        let capture_thr = Arc::clone(&capture_ptt);
        let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<isize, String>>(1);

        let thread = thread::Builder::new()
            .name("rustle-tray".to_owned())
            .spawn(move || {
                tray_thread_main(
                    ptt_flag,
                    whisper_flag,
                    push_to_mute_flag,
                    capture_thr,
                    desired_thr,
                    on_action,
                    ready_tx,
                );
            })
            .map_err(|e| format!("failed to spawn tray thread: {e}"))?;

        let hwnd_raw = ready_rx
            .recv()
            .map_err(|_| "tray thread exited before initializing".to_owned())??;

        Ok(Self {
            hwnd_raw: AtomicIsize::new(hwnd_raw),
            desired,
            capture_ptt,
            thread: Some(thread),
        })
    }

    pub fn set_capture_ptt(&self, active: bool) {
        self.capture_ptt.store(active, Ordering::Release);
        self.post_msg(WM_APP_TRAY_SYNC);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn update_status(
        &self,
        state: TrayIconState,
        connected: bool,
        muted: bool,
        deaf: bool,
        recording: bool,
        zh: bool,
        tooltip: &str,
    ) {
        let changed = {
            let mut d = self.desired.lock().unwrap_or_else(|e| e.into_inner());
            if d.state == state
                && d.connected == connected
                && d.muted == muted
                && d.deaf == deaf
                && d.recording == recording
                && d.zh == zh
                && d.tooltip == tooltip
            {
                false
            } else {
                d.state = state;
                d.connected = connected;
                d.muted = muted;
                d.deaf = deaf;
                d.recording = recording;
                d.zh = zh;
                d.tooltip.clear();
                d.tooltip.push_str(tooltip);
                true
            }
        };
        if changed {
            self.post_msg(WM_APP_TRAY_SYNC);
        }
    }

    pub fn update_hotkeys(&self, hotkeys: HotkeyConfig) {
        let changed = {
            let mut d = self.desired.lock().unwrap_or_else(|e| e.into_inner());
            if d.hotkeys == hotkeys {
                false
            } else {
                d.hotkeys = hotkeys;
                true
            }
        };
        if changed {
            self.post_msg(WM_APP_TRAY_SYNC);
        }
    }

    fn post_msg(&self, msg: u32) {
        let raw = self.hwnd_raw.load(Ordering::Acquire);
        if raw != 0 {
            unsafe {
                let _ = PostMessageW(Some(HWND(raw as *mut _)), msg, WPARAM(0), LPARAM(0));
            }
        }
    }
}

impl Drop for WinTray {
    fn drop(&mut self) {
        let raw = self.hwnd_raw.swap(0, Ordering::AcqRel);
        if raw != 0 {
            unsafe {
                let _ = PostMessageW(
                    Some(HWND(raw as *mut _)),
                    WM_APP_TRAY_QUIT,
                    WPARAM(0),
                    LPARAM(0),
                );
            }
        }
        if let Some(jh) = self.thread.take() {
            let _ = jh.join();
        }
    }
}

struct TrayWndData {
    ptt_flag: Arc<AtomicBool>,
    whisper_flag: Arc<AtomicBool>,
    push_to_mute_flag: Arc<AtomicBool>,
    capture_ptt: Arc<AtomicBool>,
    desired: Arc<Mutex<TrayDesiredState>>,
    on_action: TrayActionCallback,
    icon_size: usize,
    icon_cache: RefCell<HashMap<TrayIconState, HICON>>,
    applied_state: Cell<TrayIconState>,
    applied_connected: Cell<bool>,
    applied_muted: Cell<bool>,
    applied_deaf: Cell<bool>,
    applied_recording: Cell<bool>,
    applied_zh: Cell<bool>,
    applied_tip: Mutex<String>,
    applied_hotkeys: Cell<HotkeyConfig>,
    applied_capture: Cell<bool>,
    ptt_held: Cell<bool>,
    whisper_held: Cell<bool>,
    ptm_held: Cell<bool>,
    mute_held: Cell<bool>,
    deaf_held: Cell<bool>,
    rec_held: Cell<bool>,
}

impl TrayWndData {
    fn get_or_create_icon(&self, state: TrayIconState) -> HICON {
        let mut cache = self.icon_cache.borrow_mut();
        *cache
            .entry(state)
            .or_insert_with(|| create_tray_hicon(state, self.icon_size))
    }
}

fn tray_thread_main(
    ptt_flag: Arc<AtomicBool>,
    whisper_flag: Arc<AtomicBool>,
    push_to_mute_flag: Arc<AtomicBool>,
    capture_ptt: Arc<AtomicBool>,
    desired: Arc<Mutex<TrayDesiredState>>,
    on_action: TrayActionCallback,
    ready_tx: mpsc::SyncSender<Result<isize, String>>,
) {
    let hinstance: HINSTANCE = match unsafe { GetModuleHandleW(None) } {
        Ok(h) => h.into(),
        Err(e) => {
            let _ = ready_tx.send(Err(format!("GetModuleHandleW failed: {e}")));
            return;
        }
    };

    let class_name = w!("RustleSlintTrayHost");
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

    let init_desired = desired.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let icon_size = (unsafe { GetSystemMetrics(SM_CXSMICON) }).clamp(16, 64) as usize;
    let init_icon = create_tray_hicon(init_desired.state, icon_size);
    let mut initial_cache = HashMap::new();
    initial_cache.insert(init_desired.state, init_icon);

    let data = Box::new(TrayWndData {
        ptt_flag,
        whisper_flag,
        push_to_mute_flag,
        capture_ptt,
        desired,
        on_action,
        icon_size,
        icon_cache: RefCell::new(initial_cache),
        applied_state: Cell::new(init_desired.state),
        applied_connected: Cell::new(init_desired.connected),
        applied_muted: Cell::new(init_desired.muted),
        applied_deaf: Cell::new(init_desired.deaf),
        applied_recording: Cell::new(init_desired.recording),
        applied_zh: Cell::new(init_desired.zh),
        applied_tip: Mutex::new(init_desired.tooltip.clone()),
        applied_hotkeys: Cell::new(init_desired.hotkeys),
        applied_capture: Cell::new(false),
        ptt_held: Cell::new(false),
        whisper_held: Cell::new(false),
        ptm_held: Cell::new(false),
        mute_held: Cell::new(false),
        deaf_held: Cell::new(false),
        rec_held: Cell::new(false),
    });
    let data_ptr = Box::into_raw(data);

    let hwnd = match unsafe {
        CreateWindowExW(
            Default::default(),
            class_name,
            w!("RustleTrayHost"),
            Default::default(),
            0,
            0,
            0,
            0,
            Some(HWND_MESSAGE),
            None,
            Some(hinstance),
            None,
        )
    } {
        Ok(h) => h,
        Err(e) => {
            unsafe {
                let boxed = Box::from_raw(data_ptr);
                destroy_icon_cache(boxed.icon_cache.into_inner());
            }
            let _ = ready_tx.send(Err(format!("CreateWindowExW(HWND_MESSAGE) failed: {e}")));
            return;
        }
    };

    unsafe {
        SetWindowLongPtrW(hwnd, GWLP_USERDATA, data_ptr as isize);
    }

    sync_raw_input_registration(hwnd, init_desired.hotkeys, false);

    let mut nid = NOTIFYICONDATAW {
        cbSize: std::mem::size_of::<NOTIFYICONDATAW>() as u32,
        hWnd: hwnd,
        uID: TRAY_ICON_ID,
        uFlags: NIF_MESSAGE | NIF_ICON | NIF_TIP,
        uCallbackMessage: WM_APP_TRAY_CALLBACK,
        hIcon: init_icon,
        ..Default::default()
    };
    write_tip(&mut nid.szTip, &init_desired.tooltip);
    unsafe {
        let _ = Shell_NotifyIconW(NIM_ADD, &nid);
    }

    let _ = ready_tx.send(Ok(hwnd.0 as isize));

    let mut msg = MSG::default();
    while unsafe { GetMessageW(&mut msg, None, 0, 0) }.0 > 0 {
        unsafe {
            let _ = TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
    }

    // Ensure clean teardown even if terminated via WM_QUIT externally
    let _ = sync_raw_input_registration(
        hwnd,
        HotkeyConfig {
            ptt_enabled: false,
            ptt_bind: PttKeyBind::RightCtrl,
            toggle_mute: None,
            toggle_deaf: None,
            whisper: None,
            push_to_mute: None,
            toggle_record: None,
        },
        false,
    );
    let del = NOTIFYICONDATAW {
        cbSize: std::mem::size_of::<NOTIFYICONDATAW>() as u32,
        hWnd: hwnd,
        uID: TRAY_ICON_ID,
        ..Default::default()
    };
    unsafe {
        let _ = Shell_NotifyIconW(NIM_DELETE, &del);
        SetWindowLongPtrW(hwnd, GWLP_USERDATA, 0);
        let _ = DestroyWindow(hwnd);
        let boxed = Box::from_raw(data_ptr);
        destroy_icon_cache(boxed.icon_cache.into_inner());
    }
}

unsafe extern "system" fn tray_wnd_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    let ptr = unsafe { GetWindowLongPtrW(hwnd, GWLP_USERDATA) as *const TrayWndData };
    if ptr.is_null() {
        return unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) };
    }
    let st = unsafe { &*ptr };

    match msg {
        WM_INPUT => {
            let cfg = st.applied_hotkeys.get();
            if st.capture_ptt.load(Ordering::Relaxed)
                || cfg.ptt_enabled
                || cfg.toggle_mute.is_some()
                || cfg.toggle_deaf.is_some()
                || cfg.whisper.is_some()
                || cfg.push_to_mute.is_some()
                || cfg.toggle_record.is_some()
            {
                handle_raw_input(hwnd, HRAWINPUT(lparam.0 as *mut _), st);
            }
            LRESULT(0)
        }
        WM_APP_TRAY_CALLBACK => {
            let ev = (lparam.0 as u32) & 0xFFFF;
            match ev {
                WM_LBUTTONDBLCLK | WM_LBUTTONUP => {
                    (st.on_action)(TrayAction::ShowMain);
                }
                WM_RBUTTONUP => {
                    show_tray_menu(hwnd, st);
                }
                _ => {}
            }
            LRESULT(0)
        }
        WM_APP_TRAY_SYNC => {
            let next = st.desired.lock().unwrap_or_else(|e| e.into_inner()).clone();
            let cap_now = st.capture_ptt.load(Ordering::Acquire);
            let hk_changed = next.hotkeys != st.applied_hotkeys.get();
            let cap_changed = cap_now != st.applied_capture.get();
            if hk_changed || cap_changed {
                let prev_hk = st.applied_hotkeys.get();
                st.applied_hotkeys.set(next.hotkeys);
                st.applied_capture.set(cap_now);
                if hk_changed {
                    if !next.hotkeys.ptt_enabled || next.hotkeys.ptt_bind != prev_hk.ptt_bind {
                        st.ptt_flag.store(false, Ordering::Relaxed);
                        st.ptt_held.set(false);
                    }
                    if next.hotkeys.whisper != prev_hk.whisper {
                        let was_on = st.whisper_flag.swap(false, Ordering::Relaxed);
                        let was_held = st.whisper_held.replace(false);
                        if was_on || was_held {
                            (st.on_action)(TrayAction::WhisperChanged(false));
                        }
                    }
                    if next.hotkeys.push_to_mute != prev_hk.push_to_mute {
                        let was_on = st.push_to_mute_flag.swap(false, Ordering::Relaxed);
                        let was_held = st.ptm_held.replace(false);
                        if was_on || was_held {
                            (st.on_action)(TrayAction::PushToMuteChanged(false));
                        }
                    }
                    st.mute_held.set(false);
                    st.deaf_held.set(false);
                    st.rec_held.set(false);
                }
                sync_raw_input_registration(hwnd, next.hotkeys, cap_now);
            }
            st.applied_connected.set(next.connected);
            st.applied_muted.set(next.muted);
            st.applied_deaf.set(next.deaf);
            st.applied_recording.set(next.recording);
            st.applied_zh.set(next.zh);

            let mut tip_guard = st.applied_tip.lock().unwrap_or_else(|e| e.into_inner());
            if st.applied_state.get() != next.state || *tip_guard != next.tooltip {
                st.applied_state.set(next.state);
                *tip_guard = next.tooltip.clone();
                let mut nid = NOTIFYICONDATAW {
                    cbSize: std::mem::size_of::<NOTIFYICONDATAW>() as u32,
                    hWnd: hwnd,
                    uID: TRAY_ICON_ID,
                    uFlags: NIF_ICON | NIF_TIP,
                    hIcon: st.get_or_create_icon(next.state),
                    ..Default::default()
                };
                write_tip(&mut nid.szTip, &next.tooltip);
                unsafe {
                    let _ = Shell_NotifyIconW(NIM_MODIFY, &nid);
                }
            }
            LRESULT(0)
        }
        WM_APP_TRAY_QUIT => {
            unsafe {
                PostQuitMessage(0);
            }
            LRESULT(0)
        }
        WM_DESTROY => LRESULT(0),
        _ => unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) },
    }
}

fn sync_raw_input_registration(hwnd: HWND, cfg: HotkeyConfig, capture_active: bool) -> bool {
    let binds = [
        cfg.ptt_enabled.then_some(cfg.ptt_bind),
        cfg.toggle_mute,
        cfg.toggle_deaf,
        cfg.whisper,
        cfg.push_to_mute,
        cfg.toggle_record,
    ];
    let want_mouse = capture_active
        || binds
            .iter()
            .flatten()
            .any(|b| matches!(b, PttKeyBind::MouseX1 | PttKeyBind::MouseX2 | PttKeyBind::CustomVk(0x04)));
    let want_kbd = capture_active
        || binds
            .iter()
            .flatten()
            .any(|b| !matches!(b, PttKeyBind::MouseX1 | PttKeyBind::MouseX2 | PttKeyBind::CustomVk(0x04)));

    let devices = [
        RAWINPUTDEVICE {
            usUsagePage: 0x01,
            usUsage: 0x06, // Keyboard
            dwFlags: if want_kbd { RIDEV_INPUTSINK } else { RIDEV_REMOVE },
            hwndTarget: if want_kbd { hwnd } else { HWND::default() },
        },
        RAWINPUTDEVICE {
            usUsagePage: 0x01,
            usUsage: 0x02, // Mouse
            dwFlags: if want_mouse { RIDEV_INPUTSINK } else { RIDEV_REMOVE },
            hwndTarget: if want_mouse { hwnd } else { HWND::default() },
        },
    ];
    unsafe {
        RegisterRawInputDevices(&devices, std::mem::size_of::<RAWINPUTDEVICE>() as u32).is_ok()
    }
}

fn show_tray_menu(tray_hwnd: HWND, st: &TrayWndData) {
    unsafe {
        let Ok(menu) = CreatePopupMenu() else { return };
        let connected = st.applied_connected.get();
        let muted = st.applied_muted.get();
        let deaf = st.applied_deaf.get();
        let recording = st.applied_recording.get();
        let zh = st.applied_zh.get();

        let _ = AppendMenuW(
            menu,
            MF_STRING,
            IDM_SHOW,
            if zh { w!("显示 Rustle") } else { w!("Show Rustle") },
        );
        let _ = AppendMenuW(menu, MF_SEPARATOR, 0, PCWSTR::null());
        let _ = AppendMenuW(
            menu,
            MF_STRING | if muted { MF_CHECKED } else { MF_UNCHECKED },
            IDM_MUTE,
            if zh { w!("静音麦克风") } else { w!("Mute Microphone") },
        );
        let _ = AppendMenuW(
            menu,
            MF_STRING | if deaf { MF_CHECKED } else { MF_UNCHECKED },
            IDM_DEAF,
            if zh { w!("拒听") } else { w!("Deafen") },
        );
        let mut rec_flags = MF_STRING | if recording { MF_CHECKED } else { MF_UNCHECKED };
        if !connected {
            rec_flags |= MF_GRAYED;
        }
        let _ = AppendMenuW(
            menu,
            rec_flags,
            IDM_RECORD,
            if zh { w!("录音") } else { w!("Recording") },
        );
        let _ = AppendMenuW(menu, MF_SEPARATOR, 0, PCWSTR::null());
        let _ = AppendMenuW(
            menu,
            MF_STRING,
            IDM_EXIT,
            if zh { w!("退出") } else { w!("Exit") },
        );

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
        let _ = PostMessageW(Some(tray_hwnd), WM_NULL, WPARAM(0), LPARAM(0));
        let _ = DestroyMenu(menu);

        match cmd.0 as usize {
            IDM_SHOW => (st.on_action)(TrayAction::ShowMain),
            IDM_MUTE => (st.on_action)(TrayAction::ToggleMute),
            IDM_DEAF => (st.on_action)(TrayAction::ToggleDeaf),
            IDM_RECORD => (st.on_action)(TrayAction::ToggleRecord),
            IDM_EXIT => (st.on_action)(TrayAction::QuitApp),
            _ => {}
        }
    }
}

#[inline]
fn matches_keyboard(bind: PttKeyBind, vkey: u16, make_code: u16, is_e0: bool) -> bool {
    match bind {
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
        PttKeyBind::CustomVk(0xA0) => vkey == 0x10 && make_code != 0x36,
        PttKeyBind::CustomVk(0xA1) => vkey == 0x10 && make_code == 0x36,
        PttKeyBind::CustomVk(0xA2) => vkey == 0x11 && !is_e0,
        PttKeyBind::CustomVk(0xA3) => vkey == 0x11 && is_e0,
        PttKeyBind::CustomVk(0xA4) => vkey == 0x12 && !is_e0,
        PttKeyBind::CustomVk(0xA5) => vkey == 0x12 && is_e0,
        PttKeyBind::CustomVk(0x04) => false,
        PttKeyBind::CustomVk(vk) => vkey == vk,
        PttKeyBind::MouseX1 | PttKeyBind::MouseX2 => false,
    }
}

#[inline]
fn raw_keyboard_to_bind(vkey: u16, make_code: u16, is_e0: bool) -> Option<PttKeyBind> {
    match vkey {
        0x00 | 0x1B | 0xFF => None,
        0x10 => Some(PttKeyBind::CustomVk(if make_code == 0x36 { 0xA1 } else { 0xA0 })),
        0x11 => Some(if is_e0 { PttKeyBind::RightCtrl } else { PttKeyBind::CustomVk(0xA2) }),
        0x12 => Some(if is_e0 { PttKeyBind::RightAlt } else { PttKeyBind::LeftAlt }),
        0x14 => Some(PttKeyBind::CapsLock),
        0x42 => Some(PttKeyBind::KeyB),
        0x56 => Some(PttKeyBind::KeyV),
        0x70 => Some(PttKeyBind::F1),
        0x71 => Some(PttKeyBind::F2),
        0x72 => Some(PttKeyBind::F3),
        0x73 => Some(PttKeyBind::F4),
        vk => Some(PttKeyBind::CustomVk(vk)),
    }
}

#[inline]
fn matches_mouse(bind: PttKeyBind, btn_flags: u16) -> Option<bool> {
    match bind {
        PttKeyBind::MouseX1 => {
            if (btn_flags & RI_MOUSE_BUTTON_4_DOWN) != 0 {
                Some(true)
            } else if (btn_flags & RI_MOUSE_BUTTON_4_UP) != 0 {
                Some(false)
            } else {
                None
            }
        }
        PttKeyBind::MouseX2 => {
            if (btn_flags & RI_MOUSE_BUTTON_5_DOWN) != 0 {
                Some(true)
            } else if (btn_flags & RI_MOUSE_BUTTON_5_UP) != 0 {
                Some(false)
            } else {
                None
            }
        }
        PttKeyBind::CustomVk(0x04) => {
            if (btn_flags & RI_MOUSE_MIDDLE_BUTTON_DOWN) != 0 {
                Some(true)
            } else if (btn_flags & RI_MOUSE_MIDDLE_BUTTON_UP) != 0 {
                Some(false)
            } else {
                None
            }
        }
        _ => None,
    }
}

#[inline]
fn dispatch_hotkey_edge(bind_down: bool, held_cell: &Cell<bool>, flag: Option<&AtomicBool>, edge_cb: impl FnOnce(bool)) {
    if let Some(f) = flag {
        f.store(bind_down, Ordering::Relaxed);
    }
    let prev = held_cell.replace(bind_down);
    if prev != bind_down {
        edge_cb(bind_down);
    }
}

#[inline]
fn is_modifier_bind(bind: PttKeyBind) -> bool {
    matches!(
        bind,
        PttKeyBind::RightCtrl
            | PttKeyBind::LeftAlt
            | PttKeyBind::RightAlt
            | PttKeyBind::CustomVk(0x10..=0x12 | 0x5B..=0x5C | 0xA0..=0xA5)
    )
}

#[inline]
fn any_modifier_key_held() -> bool {
    use windows::Win32::UI::Input::KeyboardAndMouse::GetAsyncKeyState;
    unsafe {
        GetAsyncKeyState(0x11) < 0
            || GetAsyncKeyState(0x12) < 0
            || GetAsyncKeyState(0x5B) < 0
            || GetAsyncKeyState(0x5C) < 0
    }
}

#[inline]
fn handle_raw_input(hwnd: HWND, hraw: HRAWINPUT, st: &TrayWndData) {
    let mut stack_buf = AlignedRawInputBuf([0u8; 64]);
    let mut size = stack_buf.0.len() as u32;
    let hdr_len = std::mem::size_of::<RAWINPUTHEADER>();
    let hdr_size = hdr_len as u32;
    let copied = unsafe {
        GetRawInputData(
            hraw,
            RID_INPUT,
            Some(stack_buf.0.as_mut_ptr() as *mut _),
            &mut size,
            hdr_size,
        )
    };
    if copied == u32::MAX || (copied as usize) < hdr_len {
        return;
    }

    let cfg = st.applied_hotkeys.get();
    let capturing = st.capture_ptt.load(Ordering::Relaxed);
    let raw = unsafe { &*(stack_buf.0.as_ptr() as *const RAWINPUT) };
    if raw.header.dwType == RIM_TYPEKEYBOARD.0 {
        if (copied as usize) < hdr_len + std::mem::size_of::<RAWKEYBOARD>() {
            return;
        }
        let kb = unsafe { raw.data.keyboard };
        let down = (kb.Flags & RI_KEY_BREAK) == 0;
        let is_e0 = (kb.Flags & RI_KEY_E0) != 0;
        let make_code = kb.MakeCode;
        let vkey = kb.VKey;

        if capturing {
            if down && vkey != 0xFF {
                st.capture_ptt.store(false, Ordering::Release);
                st.applied_capture.set(false);
                sync_raw_input_registration(hwnd, cfg, false);
                let captured = if vkey == 0x1B {
                    None
                } else {
                    raw_keyboard_to_bind(vkey, make_code, is_e0)
                };
                (st.on_action)(TrayAction::PttKeyCaptured(captured));
            }
            return;
        }

        let allow_non_mod_down = !down || !any_modifier_key_held();

        if cfg.ptt_enabled
            && matches_keyboard(cfg.ptt_bind, vkey, make_code, is_e0)
            && (is_modifier_bind(cfg.ptt_bind) || allow_non_mod_down)
        {
            dispatch_hotkey_edge(down, &st.ptt_held, Some(&st.ptt_flag), |d| {
                (st.on_action)(TrayAction::PttChanged(d));
            });
        }
        if let Some(w) = cfg.whisper
            && matches_keyboard(w, vkey, make_code, is_e0)
            && (is_modifier_bind(w) || allow_non_mod_down)
        {
            dispatch_hotkey_edge(down, &st.whisper_held, Some(&st.whisper_flag), |d| {
                (st.on_action)(TrayAction::WhisperChanged(d));
            });
        }
        if let Some(m) = cfg.toggle_mute
            && matches_keyboard(m, vkey, make_code, is_e0)
            && (is_modifier_bind(m) || allow_non_mod_down)
        {
            dispatch_hotkey_edge(down, &st.mute_held, None, |d| {
                if d {
                    (st.on_action)(TrayAction::ToggleMute);
                }
            });
        }
        if let Some(df) = cfg.toggle_deaf
            && matches_keyboard(df, vkey, make_code, is_e0)
            && (is_modifier_bind(df) || allow_non_mod_down)
        {
            dispatch_hotkey_edge(down, &st.deaf_held, None, |d| {
                if d {
                    (st.on_action)(TrayAction::ToggleDeaf);
                }
            });
        }
        if let Some(ptm) = cfg.push_to_mute
            && matches_keyboard(ptm, vkey, make_code, is_e0)
            && (is_modifier_bind(ptm) || allow_non_mod_down)
        {
            dispatch_hotkey_edge(down, &st.ptm_held, Some(&st.push_to_mute_flag), |d| {
                (st.on_action)(TrayAction::PushToMuteChanged(d));
            });
        }
        if let Some(rec) = cfg.toggle_record
            && matches_keyboard(rec, vkey, make_code, is_e0)
            && (is_modifier_bind(rec) || allow_non_mod_down)
        {
            dispatch_hotkey_edge(down, &st.rec_held, None, |d| {
                if d {
                    (st.on_action)(TrayAction::ToggleRecord);
                }
            });
        }
    } else if raw.header.dwType == RIM_TYPEMOUSE.0 {
        if (copied as usize) < hdr_len + std::mem::size_of::<RAWMOUSE>() {
            return;
        }
        let mouse = unsafe { raw.data.mouse };
        let btn_flags = unsafe { mouse.Anonymous.Anonymous.usButtonFlags };

        if capturing {
            let captured = if (btn_flags & RI_MOUSE_BUTTON_4_DOWN) != 0 {
                Some(PttKeyBind::MouseX1)
            } else if (btn_flags & RI_MOUSE_BUTTON_5_DOWN) != 0 {
                Some(PttKeyBind::MouseX2)
            } else if (btn_flags & RI_MOUSE_MIDDLE_BUTTON_DOWN) != 0 {
                Some(PttKeyBind::CustomVk(0x04))
            } else {
                None
            };
            if let Some(bind) = captured {
                st.capture_ptt.store(false, Ordering::Release);
                st.applied_capture.set(false);
                sync_raw_input_registration(hwnd, cfg, false);
                (st.on_action)(TrayAction::PttKeyCaptured(Some(bind)));
            }
            return;
        }

        if cfg.ptt_enabled
            && let Some(down) = matches_mouse(cfg.ptt_bind, btn_flags)
        {
            dispatch_hotkey_edge(down, &st.ptt_held, Some(&st.ptt_flag), |d| {
                (st.on_action)(TrayAction::PttChanged(d));
            });
        }
        if let Some(w) = cfg.whisper
            && let Some(down) = matches_mouse(w, btn_flags)
        {
            dispatch_hotkey_edge(down, &st.whisper_held, Some(&st.whisper_flag), |d| {
                (st.on_action)(TrayAction::WhisperChanged(d));
            });
        }
        if let Some(m) = cfg.toggle_mute
            && let Some(down) = matches_mouse(m, btn_flags)
        {
            dispatch_hotkey_edge(down, &st.mute_held, None, |d| {
                if d {
                    (st.on_action)(TrayAction::ToggleMute);
                }
            });
        }
        if let Some(df) = cfg.toggle_deaf
            && let Some(down) = matches_mouse(df, btn_flags)
        {
            dispatch_hotkey_edge(down, &st.deaf_held, None, |d| {
                if d {
                    (st.on_action)(TrayAction::ToggleDeaf);
                }
            });
        }
        if let Some(ptm) = cfg.push_to_mute
            && let Some(down) = matches_mouse(ptm, btn_flags)
        {
            dispatch_hotkey_edge(down, &st.ptm_held, Some(&st.push_to_mute_flag), |d| {
                (st.on_action)(TrayAction::PushToMuteChanged(d));
            });
        }
        if let Some(rec) = cfg.toggle_record
            && let Some(down) = matches_mouse(rec, btn_flags)
        {
            dispatch_hotkey_edge(down, &st.rec_held, None, |d| {
                if d {
                    (st.on_action)(TrayAction::ToggleRecord);
                }
            });
        }
    }
}

fn destroy_icon_cache(cache: HashMap<TrayIconState, HICON>) {
    for icon in cache.into_values() {
        if !icon.is_invalid() {
            unsafe {
                let _ = DestroyIcon(icon);
            }
        }
    }
}

fn write_tip(dst: &mut [u16; 128], text: &str) {
    dst.fill(0);
    for (i, unit) in text.encode_utf16().take(127).enumerate() {
        dst[i] = unit;
    }
}

/// Builds a native-DPI 32-bpp premultiplied BGRA `HICON` from `crate::tray_icon`.
fn create_tray_hicon(state: TrayIconState, size: usize) -> HICON {
    let sz = size.clamp(16, 64);
    let pixels = render_tray_icon_bgra_premul(state, sz);
    let stride = sz.div_ceil(16) * 2;
    let mask_bits = vec![0u8; stride * sz];
    unsafe {
        let color_bmp = CreateBitmap(
            sz as i32,
            sz as i32,
            1,
            32,
            Some(pixels.as_ptr() as *const _),
        );
        let mask_bmp = CreateBitmap(
            sz as i32,
            sz as i32,
            1,
            1,
            Some(mask_bits.as_ptr() as *const _),
        );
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
