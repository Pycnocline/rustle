#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use mumble_core::{AppConfig, CoreCommand, CoreEngine};
#[cfg(windows)]
use mumble_core::{ConfigTransmitMode, ConnectionStatus, CueKind};
#[cfg(windows)]
use mumble_win::i18n::is_zh;
#[cfg(windows)]
use mumble_win::win_tray::{HotkeyConfig, TrayAction, TrayStatusKind, WinTray};
use mumble_win::{
    AppWindow,
    app_ui::{UiHostHooks, UiRuntime, bind_app_window},
    crash_log,
};
use slint::ComponentHandle;

struct LiveWindow {
    app: AppWindow,
    runtime: Rc<UiRuntime>,
}

struct AppController {
    core: Rc<RefCell<CoreEngine>>,
    live: RefCell<Option<Rc<LiveWindow>>>,
    quitting: Cell<bool>,
    hide_gen: Cell<u64>,
    tray_available: bool,
    #[cfg(windows)]
    tray: RefCell<Option<WinTray>>,
}

thread_local! {
    static UI_CONTROLLER: RefCell<Option<Rc<AppController>>> = const { RefCell::new(None) };
}

fn with_controller<F: FnOnce(&Rc<AppController>)>(f: F) {
    let ctrl = UI_CONTROLLER.with(|slot| slot.borrow().clone());
    if let Some(ctrl) = ctrl {
        f(&ctrl);
    }
}

impl AppController {
    fn build_hooks(self: &Rc<Self>) -> UiHostHooks {
        let ctrl_hide = Rc::downgrade(self);
        let ctrl_quit = Rc::downgrade(self);
        let ctrl_hotkeys = Rc::downgrade(self);

        UiHostHooks {
            tray_available: self.tray_available,
            on_hide_to_tray: Rc::new(move || {
                let Some(ctrl) = ctrl_hide.upgrade() else { return };
                ctrl.schedule_hide_to_tray();
            }),
            on_quit: Rc::new(move || {
                let Some(ctrl) = ctrl_quit.upgrade() else { return };
                ctrl.request_quit();
            }),
            on_hotkeys_changed: Rc::new(move |_enabled, _bind, _shortcuts| {
                #[cfg(windows)]
                if let Some(ctrl) = ctrl_hotkeys.upgrade()
                    && let Some(ref tray) = *ctrl.tray.borrow()
                {
                    tray.update_hotkeys(HotkeyConfig {
                        ptt_enabled: _enabled,
                        ptt_bind: _bind,
                        toggle_mute: _shortcuts.toggle_mute,
                        toggle_deaf: _shortcuts.toggle_deaf,
                        whisper: _shortcuts.whisper,
                        push_to_mute: _shortcuts.push_to_mute,
                        toggle_record: _shortcuts.toggle_record,
                    });
                }
                #[cfg(not(windows))]
                let _ = (&ctrl_hotkeys, _shortcuts);
            }),
            on_set_ptt_capture: {
                let ctrl_cap = Rc::downgrade(self);
                Rc::new(move |_active| {
                    #[cfg(windows)]
                    if let Some(ctrl) = ctrl_cap.upgrade()
                        && let Some(ref tray) = *ctrl.tray.borrow()
                    {
                        tray.set_capture_ptt(_active);
                    }
                    #[cfg(not(windows))]
                    let _ = &ctrl_cap;
                })
            },
        }
    }

    fn bind_existing_window(self: &Rc<Self>, app: AppWindow) {
        let hooks = self.build_hooks();
        let runtime = bind_app_window(&app, Rc::clone(&self.core), hooks);
        runtime.refresh_from_core(&app);
        *self.live.borrow_mut() = Some(Rc::new(LiveWindow {
            app: app.clone_strong(),
            runtime,
        }));
        if let Err(err) = app.show() {
            tracing::error!(error = %err, "failed to show AppWindow");
        }
    }

    fn ensure_window_visible(self: &Rc<Self>) {
        if self.quitting.get() {
            return;
        }
        self.hide_gen.set(self.hide_gen.get().wrapping_add(1));
        let existing = self.live.borrow().clone();
        if let Some(live) = existing {
            live.app.window().set_minimized(false);
            if let Err(err) = live.app.show() {
                tracing::error!(error = %err, "failed to show AppWindow");
            }
            live.runtime.refresh_from_core(&live.app);
            return;
        }

        match AppWindow::new() {
            Ok(app) => {
                self.bind_existing_window(app);
            }
            Err(err) => {
                tracing::error!(error = %err, "failed to recreate Slint AppWindow");
            }
        }
    }

    fn schedule_hide_to_tray(self: &Rc<Self>) {
        let hide_token = self.hide_gen.get().wrapping_add(1);
        self.hide_gen.set(hide_token);
        if let Some(live) = self.live.borrow().clone() {
            let _ = live.app.hide();
        }
        let _ = slint::invoke_from_event_loop(move || {
            with_controller(|ctrl| {
                if ctrl.hide_gen.get() == hide_token {
                    ctrl.destroy_live_window();
                }
            });
        });
    }

    fn destroy_live_window(&self) {
        if let Some(live) = self.live.borrow_mut().take() {
            live.runtime.stop_timers_and_preview();
            let _ = live.app.hide();
            drop(live);
        }
        mumble_core::trim_process_memory_now();
    }

    fn request_quit(&self) {
        if self.quitting.replace(true) {
            return;
        }
        if let Some(live) = self.live.borrow().clone() {
            live.runtime.stop_timers_and_preview();
            let _ = live.app.hide();
        }
        let _ = slint::invoke_from_event_loop(|| {
            with_controller(|ctrl| {
                ctrl.destroy_live_window();
            });
            let _ = slint::quit_event_loop();
        });
    }

    fn on_core_notify(self: &Rc<Self>) {
        if self.quitting.get() {
            return;
        }

        if self.live.borrow().is_none() {
            let need_show = self
                .core
                .borrow()
                .with_snapshot(|snap| snap.pending_tofu.is_some());
            if need_show {
                self.ensure_window_visible();
            } else {
                #[cfg(windows)]
                if let Some(ref tray) = *self.tray.borrow() {
                    let c = self.core.borrow();
                    let audio_active = c.is_audio_active();
                    let zh = c.with_config(|cfg| is_zh(cfg.ui.language));
                    let (kind, self_mute, self_deaf, tooltip) = c.with_snapshot(|snap| {
                        let (k, mut tip) = Self::compute_tray_status(snap, audio_active, zh);
                        if snap.recording_active {
                            tip.push_str(if zh { " (录音中)" } else { " (Recording)" });
                        }
                        if snap.whisper_active {
                            tip.push_str(if zh { " (耳语)" } else { " (Whispering)" });
                        }
                        (k, snap.self_mute, snap.self_deaf, tip)
                    });
                    tray.update_status(kind, self_mute, self_deaf, zh, &tooltip);
                }
                return;
            }
        }

        let live_opt = self.live.borrow().clone();
        if let Some(live) = live_opt {
            let cur_ver = self.core.borrow().snapshot_version();
            if !live.runtime.is_synced_version(cur_ver) {
                let (ver, snap, cfg, audio_active, cfg_dir) = {
                    let c = self.core.borrow();
                    let ver = c.snapshot_version();
                    (
                        ver,
                        c.snapshot(),
                        c.config_copy(),
                        c.is_audio_active(),
                        c.config_dir().to_path_buf(),
                    )
                };
                live.runtime
                    .refresh_from_core_with(&live.app, &snap, &cfg, audio_active, &cfg_dir);
                live.runtime.mark_synced_version(ver);

                #[cfg(windows)]
                if let Some(ref tray) = *self.tray.borrow() {
                    let zh = is_zh(cfg.ui.language);
                    let (kind, mut tooltip) = Self::compute_tray_status(&snap, audio_active, zh);
                    if snap.recording_active {
                        tooltip.push_str(if zh { " (录音中)" } else { " (Recording)" });
                    }
                    if snap.whisper_active {
                        tooltip.push_str(if zh { " (耳语)" } else { " (Whispering)" });
                    }
                    tray.update_status(kind, snap.self_mute, snap.self_deaf, zh, &tooltip);
                }

                #[cfg(not(windows))]
                let _ = audio_active;
            } else {
                #[cfg(windows)]
                if let Some(ref tray) = *self.tray.borrow() {
                    let c = self.core.borrow();
                    let audio_active = c.is_audio_active();
                    let zh = c.with_config(|cfg| is_zh(cfg.ui.language));
                    let (kind, self_mute, self_deaf, tooltip) = c.with_snapshot(|snap| {
                        let (k, mut tip) = Self::compute_tray_status(snap, audio_active, zh);
                        if snap.recording_active {
                            tip.push_str(if zh { " (录音中)" } else { " (Recording)" });
                        }
                        if snap.whisper_active {
                            tip.push_str(if zh { " (耳语)" } else { " (Whispering)" });
                        }
                        (k, snap.self_mute, snap.self_deaf, tip)
                    });
                    tray.update_status(kind, self_mute, self_deaf, zh, &tooltip);
                }
            }
        }
    }

    #[cfg(windows)]
    fn compute_tray_status(
        snap: &mumble_core::UiSnapshot,
        audio_active: bool,
        zh: bool,
    ) -> (TrayStatusKind, String) {
        if audio_active
            && snap.diagnostics.capture_silent_alert
            && !snap.self_mute
            && !snap.self_deaf
        {
            (
                TrayStatusKind::SilentAlert,
                if zh {
                    "Rustle · 检测到麦克风无声"
                } else {
                    "Rustle · Silent microphone detected"
                }
                .to_owned(),
            )
        } else if snap.self_deaf {
            (
                TrayStatusKind::Muted,
                if zh {
                    "Rustle · 已拒听"
                } else {
                    "Rustle · Deafened"
                }
                .to_owned(),
            )
        } else if snap.self_mute {
            (
                TrayStatusKind::Muted,
                if zh {
                    "Rustle · 已静音"
                } else {
                    "Rustle · Muted"
                }
                .to_owned(),
            )
        } else {
            match &snap.status {
                ConnectionStatus::Connected { host, port, .. } => (
                    TrayStatusKind::Connected,
                    if zh {
                        format!("Rustle · 已连接 ({host}:{port})")
                    } else {
                        format!("Rustle · Connected ({host}:{port})")
                    },
                ),
                ConnectionStatus::Connecting { host, port } => (
                    TrayStatusKind::Disconnected,
                    if snap.pending_tofu.is_some() {
                        if zh {
                            format!("Rustle · 待验证证书 ({host}:{port})")
                        } else {
                            format!("Rustle · Certificate Check ({host}:{port})")
                        }
                    } else if zh {
                        format!("Rustle · 连接中 ({host}:{port})")
                    } else {
                        format!("Rustle · Connecting ({host}:{port})")
                    },
                ),
                ConnectionStatus::Error(_) => (
                    TrayStatusKind::SilentAlert,
                    if zh {
                        "Rustle · 连接异常"
                    } else {
                        "Rustle · Connection Error"
                    }
                    .to_owned(),
                ),
                ConnectionStatus::Disconnected => (
                    TrayStatusKind::Disconnected,
                    if zh {
                        "Rustle · 未连接"
                    } else {
                        "Rustle · Disconnected"
                    }
                    .to_owned(),
                ),
            }
        }
    }

    #[cfg(windows)]
    fn handle_tray_action(self: &Rc<Self>, action: TrayAction) {
        if self.quitting.get() {
            return;
        }
        match action {
            TrayAction::ShowMain => {
                self.ensure_window_visible();
            }
            TrayAction::ToggleMute => {
                {
                    self.core.borrow().toggle_self_mute();
                }
                self.on_core_notify();
            }
            TrayAction::ToggleDeaf => {
                {
                    self.core.borrow().toggle_self_deaf();
                }
                self.on_core_notify();
            }
            TrayAction::ToggleRecord => {
                self.core.borrow().send(CoreCommand::ToggleRecording);
            }
            TrayAction::PttChanged(down) => {
                let audio_active = {
                    let c = self.core.borrow();
                    let active = c.is_audio_active();
                    let (self_mute, self_deaf, connected) = c.with_snapshot(|snap| {
                        (
                            snap.self_mute,
                            snap.self_deaf,
                            matches!(snap.status, ConnectionStatus::Connected { .. }),
                        )
                    });
                    let (cues_enabled, cue_ptt_beep) =
                        c.with_config(|cfg| (cfg.audio.audio_cues_enabled, cfg.audio.cue_ptt_beep));
                    if cues_enabled
                        && cue_ptt_beep
                        && active
                        && !self_mute
                        && !self_deaf
                        && connected
                    {
                        c.send(CoreCommand::PlayCue(if down {
                            CueKind::PttOn
                        } else {
                            CueKind::PttOff
                        }));
                    }
                    active
                };
                if let Some(live) = self.live.borrow().clone() {
                    live.runtime.sync_diag_timer(&live.app, audio_active);
                }
            }
            TrayAction::WhisperChanged(_down) => {
                let audio_active = {
                    let c = self.core.borrow();
                    c.notify_whisper_changed();
                    c.is_audio_active()
                };
                if let Some(live) = self.live.borrow().clone() {
                    live.runtime.sync_diag_timer(&live.app, audio_active);
                }
            }
            TrayAction::PttKeyCaptured(captured) => {
                if let Some(live) = self.live.borrow().clone() {
                    live.runtime.apply_captured_ptt_key(&live.app, captured);
                }
            }
            TrayAction::QuitApp => {
                self.request_quit();
            }
        }
    }
}

fn main() {
    let config_dir = AppConfig::default_config_dir();
    crash_log::install_crash_handlers(&config_dir);
    mumble_win::update_check::cleanup_old_executable_on_startup();

    let _ = tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .try_init();

    #[cfg(windows)]
    {
        use slint::winit_030::winit::platform::windows::{CornerPreference, WindowAttributesExtWindows};
        let _ = slint::BackendSelector::new()
            .backend_name("winit".into())
            .with_winit_window_attributes_hook(|attrs| {
                attrs.with_corner_preference(CornerPreference::Round)
            })
            .select();
    }

    // Instantiate the initial Slint window before CoreEngine::start so Slint's
    // event-loop wakeup handle is ready for background engine notifications.
    let init_app = AppWindow::new().expect("failed to initialize Rustle window");

    let pending_notify = Arc::new(AtomicBool::new(false));
    let ui_notify = {
        let pending = Arc::clone(&pending_notify);
        Arc::new(move || {
            if !pending.swap(true, Ordering::AcqRel) {
                let pending_inner = Arc::clone(&pending);
                if slint::invoke_from_event_loop(move || {
                    pending_inner.store(false, Ordering::Release);
                    with_controller(|ctrl| ctrl.on_core_notify());
                })
                .is_err()
                {
                    pending.store(false, Ordering::Release);
                }
            }
        })
    };

    let core = Rc::new(RefCell::new(CoreEngine::start(config_dir, ui_notify)));

    #[cfg(windows)]
    let tray = {
        let cfg = core.borrow().config_copy();
        let ptt_flag = Arc::clone(core.borrow().ptt_flag());
        let whisper_flag = Arc::clone(core.borrow().whisper_flag());
        let ptm_flag = Arc::clone(core.borrow().push_to_mute_flag());
        let hotkeys = HotkeyConfig {
            ptt_enabled: cfg.audio.transmit_mode == ConfigTransmitMode::PushToTalk,
            ptt_bind: cfg.audio.ptt_key,
            toggle_mute: cfg.shortcuts.toggle_mute,
            toggle_deaf: cfg.shortcuts.toggle_deaf,
            whisper: cfg.shortcuts.whisper,
            push_to_mute: cfg.shortcuts.push_to_mute,
            toggle_record: cfg.shortcuts.toggle_record,
        };
        match WinTray::start(
            ptt_flag,
            whisper_flag,
            ptm_flag,
            hotkeys,
            is_zh(cfg.ui.language),
            Arc::new(|action| {
                let _ = slint::invoke_from_event_loop(move || {
                    with_controller(|ctrl| ctrl.handle_tray_action(action));
                });
            }),
        ) {
            Ok(t) => Some(t),
            Err(err) => {
                tracing::warn!(error = %err, "tray initialization failed; running without tray");
                None
            }
        }
    };

    #[cfg(windows)]
    let tray_available = tray.is_some();
    #[cfg(not(windows))]
    let tray_available = false;

    let controller = Rc::new(AppController {
        core: Rc::clone(&core),
        live: RefCell::new(None),
        quitting: Cell::new(false),
        hide_gen: Cell::new(0),
        tray_available,
        #[cfg(windows)]
        tray: RefCell::new(tray),
    });

    UI_CONTROLLER.with(|slot| {
        *slot.borrow_mut() = Some(Rc::clone(&controller));
    });

    controller.bind_existing_window(init_app);
    slint::Timer::single_shot(std::time::Duration::from_millis(1800), || {
        mumble_core::trim_process_memory();
    });

    let cfg = core.borrow().config_copy();
    let ping_targets: Vec<(String, u16)> =
        cfg.servers.iter().map(|s| (s.host.clone(), s.port)).collect();
    if !ping_targets.is_empty() {
        core.borrow().send(CoreCommand::PingServers(ping_targets));
    }
    if let Some(bookmark) = cfg
        .servers
        .iter()
        .find(|s| s.auto_connect)
        .or_else(|| {
            cfg.network
                .auto_connect_first_bookmark
                .then(|| cfg.servers.first())
                .flatten()
        })
    {
        let initial_channel: Vec<String> = bookmark
            .channel
            .split('/')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .collect();
        core.borrow().send(CoreCommand::Connect {
            host: bookmark.host.clone(),
            port: bookmark.port,
            username: bookmark.username.clone(),
            password: bookmark.password.clone(),
            tokens: bookmark.tokens.clone(),
            initial_channel,
        });
    }

    if let Err(err) = slint::run_event_loop_until_quit() {
        tracing::error!(error = %err, "Slint event loop exited with error");
    }

    controller.destroy_live_window();
    #[cfg(windows)]
    {
        *controller.tray.borrow_mut() = None;
    }
    UI_CONTROLLER.with(|slot| {
        *slot.borrow_mut() = None;
    });
    drop(controller);

    if let Ok(mut c) = core.try_borrow_mut() {
        c.shutdown();
    }
}
