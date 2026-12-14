#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod layout;

#[cfg(windows)]
mod d2d_renderer;
#[cfg(windows)]
mod dialogs;
#[cfg(windows)]
mod main_window;
#[cfg(windows)]
mod tray_host;

#[cfg(not(windows))]
fn main() {
    println!("mumble-lite targets Windows (Win32 API + Direct2D + WASAPI).");
    println!("Build with: cargo build --target x86_64-pc-windows-gnu --bin mumble-lite");
}

#[cfg(windows)]
fn main() {
    windows_app::run();
}

#[cfg(windows)]
mod windows_app {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicIsize, Ordering};

    use mumble_core::{AppConfig, ConnectionStatus, CoreCommand, CoreEngine};
    use windows::Win32::Foundation::{HWND, LPARAM, WPARAM};
    use windows::Win32::System::Threading::GetCurrentThreadId;
    use windows::Win32::UI::HiDpi::{
        DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, SetProcessDpiAwarenessContext,
    };
    use windows::Win32::UI::Input::KeyboardAndMouse::{GetKeyState, VK_CONTROL, VK_RETURN};
    use windows::Win32::UI::WindowsAndMessaging::{
        DispatchMessageW, GetMessageW, MSG, PostMessageW, PostThreadMessageW, SetForegroundWindow,
        TranslateMessage, WM_KEYDOWN, WM_QUIT,
    };

    use crate::dialogs::{show_connect_dialog, show_settings_dialog, show_tofu_dialog};
    use crate::main_window::MainWindow;
    use crate::tray_host::{
        RawPttConfig, TrayHost, TrayStatusKind, WM_APP_CORE_UPDATE, WM_APP_HIDE_TO_TRAY,
        WM_APP_OPEN_CONNECT, WM_APP_OPEN_SETTINGS, WM_APP_QUIT_APP, WM_APP_SHOW_MAIN,
        WM_APP_TOGGLE_DEAF, WM_APP_TOGGLE_MUTE,
    };

    pub fn run() {
        unsafe {
            let _ = SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
        }

        let _ = tracing_subscriber::fmt()
            .with_env_filter(
                tracing_subscriber::EnvFilter::try_from_default_env()
                    .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
            )
            .try_init();

        let ui_thread_id = unsafe { GetCurrentThreadId() };
        let ui_hwnd_raw = Arc::new(AtomicIsize::new(0));
        let hwnd_for_cb = Arc::clone(&ui_hwnd_raw);

        let notify = Arc::new(move || {
            let raw = hwnd_for_cb.load(Ordering::Acquire);
            if raw != 0 {
                unsafe {
                    let _ = PostMessageW(
                        Some(HWND(raw as *mut _)),
                        WM_APP_CORE_UPDATE,
                        WPARAM(0),
                        LPARAM(0),
                    );
                }
            } else {
                unsafe {
                    let _ = PostThreadMessageW(
                        ui_thread_id,
                        WM_APP_CORE_UPDATE,
                        WPARAM(0),
                        LPARAM(0),
                    );
                }
            }
        });

        let config_dir = AppConfig::default_config_dir();
        let mut core = Arc::new(CoreEngine::start(config_dir, notify));
        let cfg = core.config_copy();

        let minimize_to_tray = Arc::new(AtomicBool::new(cfg.ui.minimize_to_tray));
        let ptt_bind = Arc::new(RawPttConfig::new(cfg.audio.ptt_key));

        let mut tray = TrayHost::create(
            Arc::clone(core.ptt_flag()),
            Arc::clone(&ptt_bind),
            Arc::clone(&ui_hwnd_raw),
        )
        .expect("failed to initialize TrayHost & Raw Input");

        let mut main_win: Option<MainWindow> = MainWindow::create(
            Arc::clone(&core),
            Arc::clone(&minimize_to_tray),
            Arc::clone(&ui_hwnd_raw),
            ui_thread_id,
            cfg.ui.window_width,
            cfg.ui.window_height,
            cfg.ui.splitter_ratio,
        )
        .ok();
        tray.set_main_window(main_win.as_ref().map(|w| w.hwnd()));

        let mut handling_tofu_id: Option<u64> = None;
        let mut msg = MSG::default();

        while unsafe { GetMessageW(&mut msg, None, 0, 0) }.as_bool() {
            // Handle Enter in chat input EDIT and global Ctrl+O shortcut cleanly.
            if msg.message == WM_KEYDOWN
                && let Some(win) = &main_win {
                    if msg.wParam.0 == VK_RETURN.0 as usize && msg.hwnd == win.chat_input_hwnd() {
                        win.send_chat_input();
                        continue;
                    }
                    let ctrl_down = unsafe { GetKeyState(VK_CONTROL.0 as i32) } < 0;
                    if ctrl_down && msg.wParam.0 == b'O' as usize {
                        unsafe {
                            let _ = PostThreadMessageW(
                                ui_thread_id,
                                WM_APP_OPEN_CONNECT,
                                WPARAM(0),
                                LPARAM(0),
                            );
                        }
                        continue;
                    }
                }

            match msg.message {
                WM_APP_SHOW_MAIN => {
                    if main_win.is_none() {
                        let c = core.config_copy();
                        if let Ok(win) = MainWindow::create(
                            Arc::clone(&core),
                            Arc::clone(&minimize_to_tray),
                            Arc::clone(&ui_hwnd_raw),
                            ui_thread_id,
                            c.ui.window_width,
                            c.ui.window_height,
                            c.ui.splitter_ratio,
                        ) {
                            tray.set_main_window(Some(win.hwnd()));
                            main_win = Some(win);
                        }
                    }
                    if let Some(win) = &main_win {
                        unsafe {
                            let _ = SetForegroundWindow(win.hwnd());
                        }
                    }
                    continue;
                }
                WM_APP_HIDE_TO_TRAY => {
                    if let Some(win) = main_win.take() {
                        let ratio = win.splitter_ratio();
                        core.update_ui_settings(|c| c.ui.splitter_ratio = ratio);
                        tray.set_main_window(None);
                        win.destroy_for_tray();
                    }
                    continue;
                }
                WM_APP_TOGGLE_MUTE => {
                    let s = core.snapshot();
                    core.send(CoreCommand::SetSelfMute(!s.self_mute));
                    continue;
                }
                WM_APP_TOGGLE_DEAF => {
                    let s = core.snapshot();
                    core.send(CoreCommand::SetSelfDeaf(!s.self_deaf));
                    continue;
                }
                WM_APP_OPEN_CONNECT => {
                    if let Some(win) = &main_win {
                        let c = core.config_copy();
                        if let Some(res) = show_connect_dialog(win.hwnd(), &c) {
                            core.send(CoreCommand::Connect {
                                host: res.host,
                                port: res.port,
                                username: res.username,
                                password: res.password,
                                tokens: Vec::new(),
                            });
                        }
                    }
                    continue;
                }
                WM_APP_OPEN_SETTINGS => {
                    core.send(CoreCommand::RefreshDevices);
                    if let Some(win) = &main_win {
                        let snap = core.snapshot();
                        let min_tray = minimize_to_tray.load(Ordering::Relaxed);
                        if let Some((audio, next_min_tray)) =
                            show_settings_dialog(win.hwnd(), &snap, min_tray)
                        {
                            ptt_bind.set(audio.ptt_key);
                            minimize_to_tray.store(next_min_tray, Ordering::Relaxed);
                            core.update_ui_settings(|c| c.ui.minimize_to_tray = next_min_tray);
                            core.send(CoreCommand::UpdateAudioSettings(audio));
                        }
                    }
                    continue;
                }
                WM_APP_QUIT_APP => {
                    break;
                }
                WM_APP_CORE_UPDATE => {
                    // Falls through to sync tray status & pending TOFU prompt below.
                }
                _ => {}
            }

            if msg.message == WM_QUIT {
                break;
            }

            unsafe {
                let _ = TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }

            // Sync tray icon & check TOFU certificate prompts after core updates.
            let snap = core.snapshot();
            let tray_kind = if snap.diagnostics.capture_silent_alert {
                TrayStatusKind::SilentAlert
            } else if snap.self_mute || snap.self_deaf {
                TrayStatusKind::Muted
            } else if matches!(snap.status, ConnectionStatus::Connected { .. }) {
                TrayStatusKind::Connected
            } else {
                TrayStatusKind::Disconnected
            };
            let tip = match &snap.status {
                ConnectionStatus::Connected { server_name, .. } => {
                    if snap.diagnostics.capture_silent_alert {
                        format!("Mumble Lite ({server_name}) — MIC SILENT WARNING!")
                    } else {
                        format!("Mumble Lite — {server_name}")
                    }
                }
                ConnectionStatus::Connecting { host, port } => {
                    format!("Mumble Lite — Connecting {host}:{port}")
                }
                _ => "Mumble Lite — Disconnected".to_owned(),
            };
            tray.update_status(tray_kind, snap.self_mute, snap.self_deaf, &tip);

            if let Some(prompt) = &snap.pending_tofu {
                if handling_tofu_id != Some(prompt.id) {
                    handling_tofu_id = Some(prompt.id);
                    let parent = main_win.as_ref().map(|w| w.hwnd()).unwrap_or_default();
                    let decision = show_tofu_dialog(parent, prompt);
                    core.send(CoreCommand::RespondTofu {
                        prompt_id: prompt.id,
                        decision,
                    });
                }
            } else {
                handling_tofu_id = None;
            }
        }

        if let Some(win) = main_win.take() {
            tray.set_main_window(None);
            win.destroy_for_tray();
        }
        drop(tray);

        if let Some(engine) = Arc::get_mut(&mut core) {
            engine.shutdown();
        } else {
            core.send(CoreCommand::Shutdown);
        }
    }
}
