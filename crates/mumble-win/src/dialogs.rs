use mumble_core::{
    AppConfig, AudioDeviceList, AudioSettings, ConfigTransmitMode, PttKeyBind, TofuDecision,
    TofuPrompt, TofuReason, UiSnapshot,
};
use windows::Win32::Foundation::{HWND, LPARAM, LRESULT, RECT, WPARAM};
use windows::Win32::Graphics::Gdi::{
    COLOR_BTNFACE, DEFAULT_GUI_FONT, GetStockObject, HBRUSH, HFONT,
};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::Input::KeyboardAndMouse::{EnableWindow, SetFocus};
use windows::Win32::UI::WindowsAndMessaging::{
    BM_GETCHECK, BM_SETCHECK, BS_AUTOCHECKBOX, BS_DEFPUSHBUTTON, BS_PUSHBUTTON, CB_ADDSTRING,
    CB_GETCURSEL, CB_SETCURSEL, CBS_DROPDOWNLIST, CreateWindowExW, DefWindowProcW, DestroyWindow,
    DispatchMessageW, ES_AUTOHSCROLL, ES_PASSWORD, GWLP_USERDATA, GetMessageW, GetWindowLongPtrW,
    GetWindowRect, GetWindowTextW, HMENU, IDC_ARROW, IDNO, IDYES, IsDialogMessageW, LoadCursorW,
    MB_ICONWARNING, MB_YESNOCANCEL, MSG, MessageBoxW, RegisterClassW, SW_SHOW, SendMessageW,
    SetForegroundWindow, SetWindowLongPtrW, ShowWindow, TranslateMessage, WM_CLOSE, WM_COMMAND,
    WM_DESTROY, WM_SETFONT, WNDCLASSW, WS_BORDER, WS_CAPTION, WS_CHILD, WS_EX_DLGMODALFRAME,
    WS_OVERLAPPED, WS_SYSMENU, WS_TABSTOP, WS_VISIBLE, WS_VSCROLL,
};
use windows::core::{HSTRING, PCWSTR, w};

const IDC_HOST: isize = 201;
const IDC_PORT: isize = 202;
const IDC_USER: isize = 203;
const IDC_PASS: isize = 204;
const IDC_OK: isize = 1;
const IDC_CANCEL: isize = 2;

const IDC_IN_DEV: isize = 301;
const IDC_OUT_DEV: isize = 302;
const IDC_TX_MODE: isize = 303;
const IDC_PTT_KEY: isize = 304;
const IDC_CHK_HPF: isize = 305;
const IDC_CHK_AEC: isize = 306;
const IDC_CHK_NS: isize = 307;
const IDC_CHK_AGC: isize = 308;
const IDC_CHK_PAN: isize = 309;
const IDC_CHK_TRAY: isize = 310;
const IDC_LUFS_TARGET: isize = 311;
const IDC_DUCK_DB: isize = 312;

#[derive(Debug, Clone)]
pub struct ConnectResult {
    pub host: String,
    pub port: u16,
    pub username: String,
    pub password: Option<String>,
}

struct ModalState {
    done: bool,
    accepted: bool,
}

pub fn show_tofu_dialog(parent: HWND, prompt: &TofuPrompt) -> TofuDecision {
    let header = match &prompt.reason {
        TofuReason::FirstConnect => format!(
            "First time connecting to {}:{} — verify server certificate:",
            prompt.host, prompt.port
        ),
        TofuReason::FingerprintMismatch {
            expected_sha256,
            expected_sha1,
        } => format!(
            "WARNING: Server certificate CHANGED for {}:{}!\n\nExpected SHA-256: {}\nExpected SHA-1: {}\n",
            prompt.host, prompt.port, expected_sha256, expected_sha1
        ),
    };

    let msg = format!(
        "{header}\n\nIssuer: {}\nValid: {} -> {}\nSHA-1: {}\nSHA-256: {}\n\nYes = Trust & Pin | No = Trust Once | Cancel = Disconnect",
        prompt.issuer, prompt.valid_from, prompt.valid_until, prompt.sha1_hex, prompt.sha256_hex
    );
    let w_msg = HSTRING::from(msg);
    let w_title = w!("Mumble Lite — Certificate Verification (TOFU)");

    let res = unsafe {
        MessageBoxW(
            Some(parent),
            &w_msg,
            w_title,
            MB_YESNOCANCEL | MB_ICONWARNING,
        )
    };
    if res == IDYES {
        TofuDecision::TrustAndPin
    } else if res == IDNO {
        TofuDecision::TrustOnce
    } else {
        TofuDecision::Reject
    }
}

pub fn show_connect_dialog(parent: HWND, cfg: &AppConfig) -> Option<ConnectResult> {
    let hinst = unsafe { GetModuleHandleW(None).ok()?.into() };
    let class = w!("MumbleLiteModalDialog");
    register_modal_class(class, hinst);

    let mut state = Box::new(ModalState {
        done: false,
        accepted: false,
    });
    let state_ptr = &mut *state as *mut ModalState as isize;

    let (px, py) = center_pos(parent, 380, 225);
    let hwnd = unsafe {
        CreateWindowExW(
            WS_EX_DLGMODALFRAME,
            class,
            w!("Connect to Mumble Server"),
            WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_VISIBLE,
            px,
            py,
            380,
            225,
            Some(parent),
            None,
            Some(hinst),
            None,
        )
    }
    .ok()?;
    unsafe {
        SetWindowLongPtrW(hwnd, GWLP_USERDATA, state_ptr);
    }

    let font = default_gui_font();
    add_label(hwnd, hinst, font, "Server Host:", 16, 18, 95, 22);
    let h_host = add_edit(hwnd, hinst, font, IDC_HOST, &cfg.last_host, 118, 16, 232, 24, false);

    add_label(hwnd, hinst, font, "Port:", 16, 52, 95, 22);
    let h_port = add_edit(
        hwnd,
        hinst,
        font,
        IDC_PORT,
        &cfg.last_port.to_string(),
        118,
        50,
        100,
        24,
        false,
    );

    add_label(hwnd, hinst, font, "Username:", 16, 86, 95, 22);
    let h_user = add_edit(
        hwnd,
        hinst,
        font,
        IDC_USER,
        &cfg.last_username,
        118,
        84,
        232,
        24,
        false,
    );

    add_label(hwnd, hinst, font, "Password:", 16, 120, 95, 22);
    let h_pass = add_edit(hwnd, hinst, font, IDC_PASS, "", 118, 118, 232, 24, true);

    add_button(hwnd, hinst, font, IDC_OK, "Connect", 178, 156, 82, 26, true);
    add_button(hwnd, hinst, font, IDC_CANCEL, "Cancel", 268, 156, 82, 26, false);

    unsafe {
        let _ = SetFocus(Some(h_host));
    }

    run_modal_loop(parent, hwnd, &mut state);

    let out = if state.accepted {
        let host = get_text(h_host).trim().to_owned();
        let port = get_text(h_port).trim().parse::<u16>().unwrap_or(64738);
        let username = get_text(h_user).trim().to_owned();
        let pass_raw = get_text(h_pass);
        if host.is_empty() || username.is_empty() {
            None
        } else {
            Some(ConnectResult {
                host,
                port,
                username,
                password: if pass_raw.is_empty() { None } else { Some(pass_raw) },
            })
        }
    } else {
        None
    };

    unsafe {
        let _ = DestroyWindow(hwnd);
    }
    out
}

pub fn show_settings_dialog(
    parent: HWND,
    snap: &UiSnapshot,
    minimize_to_tray: bool,
) -> Option<(AudioSettings, bool)> {
    let hinst = unsafe { GetModuleHandleW(None).ok()?.into() };
    let class = w!("MumbleLiteModalDialog");
    register_modal_class(class, hinst);

    let mut state = Box::new(ModalState {
        done: false,
        accepted: false,
    });
    let state_ptr = &mut *state as *mut ModalState as isize;

    let (px, py) = center_pos(parent, 470, 425);
    let hwnd = unsafe {
        CreateWindowExW(
            WS_EX_DLGMODALFRAME,
            class,
            w!("Mumble Lite — Audio & System Settings"),
            WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_VISIBLE,
            px,
            py,
            470,
            425,
            Some(parent),
            None,
            Some(hinst),
            None,
        )
    }
    .ok()?;
    unsafe {
        SetWindowLongPtrW(hwnd, GWLP_USERDATA, state_ptr);
    }

    let font = default_gui_font();
    let audio = &snap.audio_settings;
    let devs: &AudioDeviceList = &snap.devices;

    add_label(hwnd, hinst, font, "Input Device:", 16, 18, 115, 22);
    let c_in = add_combo(hwnd, hinst, font, IDC_IN_DEV, 136, 15, 304, 180);
    combo_add(c_in, "Default Device (Automatic Stream Routing)");
    let mut in_sel = 0usize;
    for (idx, d) in devs.inputs.iter().enumerate() {
        let label = if d.is_default {
            format!("{} [Default]", d.name)
        } else {
            d.name.clone()
        };
        combo_add(c_in, &label);
        if audio.input_device_id.as_deref() == Some(d.id.as_str()) {
            in_sel = idx + 1;
        }
    }
    combo_set_sel(c_in, in_sel);

    add_label(hwnd, hinst, font, "Output Device:", 16, 52, 115, 22);
    let c_out = add_combo(hwnd, hinst, font, IDC_OUT_DEV, 136, 49, 304, 180);
    combo_add(c_out, "Default Device (Automatic Stream Routing)");
    let mut out_sel = 0usize;
    for (idx, d) in devs.outputs.iter().enumerate() {
        let label = if d.is_default {
            format!("{} [Default]", d.name)
        } else {
            d.name.clone()
        };
        combo_add(c_out, &label);
        if audio.output_device_id.as_deref() == Some(d.id.as_str()) {
            out_sel = idx + 1;
        }
    }
    combo_set_sel(c_out, out_sel);

    add_label(hwnd, hinst, font, "Transmit Mode:", 16, 86, 115, 22);
    let c_tx = add_combo(hwnd, hinst, font, IDC_TX_MODE, 136, 83, 304, 140);
    combo_add(c_tx, "Earshot 2.0 AI VAD (Zero-Calibration)");
    combo_add(c_tx, "Push-To-Talk (Windows Raw Input)");
    combo_add(c_tx, "Continuous");
    combo_set_sel(
        c_tx,
        match audio.transmit_mode {
            ConfigTransmitMode::Vad => 0,
            ConfigTransmitMode::PushToTalk => 1,
            ConfigTransmitMode::Continuous => 2,
        },
    );

    add_label(hwnd, hinst, font, "PTT Key / Mouse:", 16, 120, 115, 22);
    let c_ptt = add_combo(hwnd, hinst, font, IDC_PTT_KEY, 136, 117, 304, 220);
    let mut ptt_sel = 0usize;
    for (idx, preset) in PttKeyBind::PRESETS.iter().enumerate() {
        combo_add(c_ptt, &preset.label());
        if *preset == audio.ptt_key {
            ptt_sel = idx;
        }
    }
    combo_set_sel(c_ptt, ptt_sel);

    let chk_hpf = add_checkbox(hwnd, hinst, font, IDC_CHK_HPF, "High-Pass Filter (HPF)", 16, 156, 200, 22, audio.enable_hpf);
    let chk_aec = add_checkbox(hwnd, hinst, font, IDC_CHK_AEC, "AEC3 + Loopback Echo Cancel", 226, 156, 220, 22, audio.enable_aec3 && audio.loopback_aec_enabled);
    let chk_ns = add_checkbox(hwnd, hinst, font, IDC_CHK_NS, "TX WebRTC Noise Suppress", 16, 184, 200, 22, audio.enable_ns);
    let chk_agc = add_checkbox(hwnd, hinst, font, IDC_CHK_AGC, "TX AGC2 Leveling", 226, 184, 220, 22, audio.enable_agc2);
    let chk_pan = add_checkbox(hwnd, hinst, font, IDC_CHK_PAN, "Multi-User Stereo Pan (±20%)", 16, 212, 205, 22, audio.spatial_pan_enabled);
    let chk_tray = add_checkbox(hwnd, hinst, font, IDC_CHK_TRAY, "Zero-VRAM Minimize to Tray", 226, 212, 220, 22, minimize_to_tray);

    add_label(hwnd, hinst, font, "Gated LUFS Target:", 16, 250, 120, 22);
    let c_lufs = add_combo(hwnd, hinst, font, IDC_LUFS_TARGET, 140, 247, 130, 140);
    let lufs_choices = [-23.0f32, -20.0, -18.0, -16.0];
    let mut lufs_sel = 1usize;
    for (i, &v) in lufs_choices.iter().enumerate() {
        combo_add(c_lufs, &format!("{v:.0} LUFS"));
        if (audio.target_lufs - v).abs() < 1.1 {
            lufs_sel = i;
        }
    }
    combo_set_sel(c_lufs, lufs_sel);

    add_label(hwnd, hinst, font, "Priority Ducking:", 16, 286, 120, 22);
    let c_duck = add_combo(hwnd, hinst, font, IDC_DUCK_DB, 140, 283, 130, 140);
    let duck_choices = [6.0f32, 7.0, 8.0];
    let mut duck_sel = 1usize;
    for (i, &v) in duck_choices.iter().enumerate() {
        combo_add(c_duck, &format!("-{v:.0} dB"));
        if (audio.smart_ducking_db - v).abs() < 0.6 {
            duck_sel = i;
        }
    }
    combo_set_sel(c_duck, duck_sel);

    add_button(hwnd, hinst, font, IDC_OK, "Save & Apply", 244, 344, 100, 28, true);
    add_button(hwnd, hinst, font, IDC_CANCEL, "Cancel", 352, 344, 88, 28, false);

    run_modal_loop(parent, hwnd, &mut state);

    let result = if state.accepted {
        let mut next = audio.clone();
        let in_idx = combo_get_sel(c_in);
        next.input_device_id = if in_idx == 0 {
            None
        } else {
            devs.inputs.get(in_idx - 1).map(|d| d.id.clone())
        };
        let out_idx = combo_get_sel(c_out);
        next.output_device_id = if out_idx == 0 {
            None
        } else {
            devs.outputs.get(out_idx - 1).map(|d| d.id.clone())
        };
        next.transmit_mode = match combo_get_sel(c_tx) {
            1 => ConfigTransmitMode::PushToTalk,
            2 => ConfigTransmitMode::Continuous,
            _ => ConfigTransmitMode::Vad,
        };
        next.ptt_key = PttKeyBind::PRESETS
            .get(combo_get_sel(c_ptt))
            .copied()
            .unwrap_or(PttKeyBind::RightCtrl);
        next.enable_hpf = get_checked(chk_hpf);
        let aec = get_checked(chk_aec);
        next.enable_aec3 = aec;
        next.loopback_aec_enabled = aec;
        next.enable_ns = get_checked(chk_ns);
        next.enable_agc2 = get_checked(chk_agc);
        next.spatial_pan_enabled = get_checked(chk_pan);
        next.target_lufs = lufs_choices
            .get(combo_get_sel(c_lufs))
            .copied()
            .unwrap_or(-20.0);
        next.smart_ducking_db = duck_choices
            .get(combo_get_sel(c_duck))
            .copied()
            .unwrap_or(7.0);
        Some((next, get_checked(chk_tray)))
    } else {
        None
    };

    unsafe {
        let _ = DestroyWindow(hwnd);
    }
    result
}

fn run_modal_loop(parent: HWND, dialog: HWND, state: &mut ModalState) {
    unsafe {
        let _ = EnableWindow(parent, false);
        let _ = ShowWindow(dialog, SW_SHOW);
        let mut msg = MSG::default();
        while !state.done && GetMessageW(&mut msg, None, 0, 0).as_bool() {
            if !IsDialogMessageW(dialog, &msg).as_bool() {
                let _ = TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
        }
        let _ = EnableWindow(parent, true);
        let _ = SetForegroundWindow(parent);
    }
}

fn register_modal_class(class: PCWSTR, hinst: windows::Win32::Foundation::HINSTANCE) {
    let wc = WNDCLASSW {
        lpfnWndProc: Some(modal_wnd_proc),
        hInstance: hinst,
        hCursor: unsafe { LoadCursorW(None, IDC_ARROW).unwrap_or_default() },
        hbrBackground: HBRUSH((COLOR_BTNFACE.0 + 1) as isize as *mut _),
        lpszClassName: class,
        ..Default::default()
    };
    unsafe {
        RegisterClassW(&wc);
    }
}

unsafe extern "system" fn modal_wnd_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    let state_ptr = unsafe { GetWindowLongPtrW(hwnd, GWLP_USERDATA) as *mut ModalState };
    match msg {
        WM_COMMAND if !state_ptr.is_null() => {
            let id = (wparam.0 & 0xFFFF) as isize;
            if id == IDC_OK {
                let st = unsafe { &mut *state_ptr };
                st.accepted = true;
                st.done = true;
                return LRESULT(0);
            } else if id == IDC_CANCEL {
                let st = unsafe { &mut *state_ptr };
                st.accepted = false;
                st.done = true;
                return LRESULT(0);
            }
        }
        WM_CLOSE if !state_ptr.is_null() => {
            let st = unsafe { &mut *state_ptr };
            st.accepted = false;
            st.done = true;
            return LRESULT(0);
        }
        WM_DESTROY => return LRESULT(0),
        _ => {}
    }
    unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
}

fn default_gui_font() -> HFONT {
    unsafe { HFONT(GetStockObject(DEFAULT_GUI_FONT).0) }
}

fn set_font(hwnd: HWND, font: HFONT) {
    unsafe {
        let _ = SendMessageW(hwnd, WM_SETFONT, Some(WPARAM(font.0 as usize)), Some(LPARAM(1)));
    }
}

#[allow(clippy::too_many_arguments)]
fn add_label(
    parent: HWND,
    hinst: windows::Win32::Foundation::HINSTANCE,
    font: HFONT,
    text: &str,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
) {
    let wtext = HSTRING::from(text);
    if let Ok(ctl) = unsafe {
        CreateWindowExW(
            Default::default(),
            w!("STATIC"),
            &wtext,
            WS_CHILD | WS_VISIBLE,
            x,
            y,
            w,
            h,
            Some(parent),
            None,
            Some(hinst),
            None,
        )
    } {
        set_font(ctl, font);
    }
}

#[allow(clippy::too_many_arguments)]
fn add_edit(
    parent: HWND,
    hinst: windows::Win32::Foundation::HINSTANCE,
    font: HFONT,
    id: isize,
    text: &str,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    password: bool,
) -> HWND {
    let wtext = HSTRING::from(text);
    let mut style = WS_CHILD | WS_VISIBLE | WS_BORDER | WS_TABSTOP;
    style.0 |= ES_AUTOHSCROLL as u32;
    if password {
        style.0 |= ES_PASSWORD as u32;
    }
    let ctl = unsafe {
        CreateWindowExW(
            Default::default(),
            w!("EDIT"),
            &wtext,
            style,
            x,
            y,
            w,
            h,
            Some(parent),
            Some(HMENU(id as *mut _)),
            Some(hinst),
            None,
        )
    }
    .unwrap_or_default();
    set_font(ctl, font);
    ctl
}

#[allow(clippy::too_many_arguments)]
fn add_button(
    parent: HWND,
    hinst: windows::Win32::Foundation::HINSTANCE,
    font: HFONT,
    id: isize,
    text: &str,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    is_default: bool,
) -> HWND {
    let wtext = HSTRING::from(text);
    let mut style = WS_CHILD | WS_VISIBLE | WS_TABSTOP;
    style.0 |= if is_default {
        BS_DEFPUSHBUTTON as u32
    } else {
        BS_PUSHBUTTON as u32
    };
    let ctl = unsafe {
        CreateWindowExW(
            Default::default(),
            w!("BUTTON"),
            &wtext,
            style,
            x,
            y,
            w,
            h,
            Some(parent),
            Some(HMENU(id as *mut _)),
            Some(hinst),
            None,
        )
    }
    .unwrap_or_default();
    set_font(ctl, font);
    ctl
}

#[allow(clippy::too_many_arguments)]
fn add_checkbox(
    parent: HWND,
    hinst: windows::Win32::Foundation::HINSTANCE,
    font: HFONT,
    id: isize,
    text: &str,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    checked: bool,
) -> HWND {
    let wtext = HSTRING::from(text);
    let mut style = WS_CHILD | WS_VISIBLE | WS_TABSTOP;
    style.0 |= BS_AUTOCHECKBOX as u32;
    let ctl = unsafe {
        CreateWindowExW(
            Default::default(),
            w!("BUTTON"),
            &wtext,
            style,
            x,
            y,
            w,
            h,
            Some(parent),
            Some(HMENU(id as *mut _)),
            Some(hinst),
            None,
        )
    }
    .unwrap_or_default();
    set_font(ctl, font);
    if checked {
        unsafe {
            let _ = SendMessageW(ctl, BM_SETCHECK, Some(WPARAM(1)), Some(LPARAM(0)));
        }
    }
    ctl
}

#[allow(clippy::too_many_arguments)]
fn add_combo(
    parent: HWND,
    hinst: windows::Win32::Foundation::HINSTANCE,
    font: HFONT,
    id: isize,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
) -> HWND {
    let mut style = WS_CHILD | WS_VISIBLE | WS_TABSTOP | WS_VSCROLL;
    style.0 |= CBS_DROPDOWNLIST as u32;
    let ctl = unsafe {
        CreateWindowExW(
            Default::default(),
            w!("COMBOBOX"),
            PCWSTR::null(),
            style,
            x,
            y,
            w,
            h,
            Some(parent),
            Some(HMENU(id as *mut _)),
            Some(hinst),
            None,
        )
    }
    .unwrap_or_default();
    set_font(ctl, font);
    ctl
}

fn combo_add(ctl: HWND, text: &str) {
    let wtext = HSTRING::from(text);
    unsafe {
        let _ = SendMessageW(
            ctl,
            CB_ADDSTRING,
            Some(WPARAM(0)),
            Some(LPARAM(wtext.as_ptr() as isize)),
        );
    }
}

fn combo_set_sel(ctl: HWND, idx: usize) {
    unsafe {
        let _ = SendMessageW(ctl, CB_SETCURSEL, Some(WPARAM(idx)), Some(LPARAM(0)));
    }
}

fn combo_get_sel(ctl: HWND) -> usize {
    let r = unsafe { SendMessageW(ctl, CB_GETCURSEL, Some(WPARAM(0)), Some(LPARAM(0))) };
    if r.0 < 0 { 0 } else { r.0 as usize }
}

fn get_checked(ctl: HWND) -> bool {
    let r = unsafe { SendMessageW(ctl, BM_GETCHECK, Some(WPARAM(0)), Some(LPARAM(0))) };
    r.0 == 1
}

fn get_text(ctl: HWND) -> String {
    let mut buf = [0u16; 512];
    let len = unsafe { GetWindowTextW(ctl, &mut buf) };
    if len <= 0 {
        String::new()
    } else {
        String::from_utf16_lossy(&buf[..len as usize])
    }
}

fn center_pos(parent: HWND, w: i32, h: i32) -> (i32, i32) {
    let mut r = RECT::default();
    if !parent.is_invalid() && unsafe { GetWindowRect(parent, &mut r) }.is_ok() {
        let x = r.left + ((r.right - r.left) - w) / 2;
        let y = r.top + ((r.bottom - r.top) - h) / 2;
        (x.max(20), y.max(20))
    } else {
        (160, 120)
    }
}
