#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use mumble_core::{CoreCommand, CoreEngine, ResolvedDataDir, resolve_app_data_dir};
#[cfg(windows)]
use mumble_core::{ConfigTransmitMode, ConnectionStatus, CueKind};
#[cfg(windows)]
use mumble_win::i18n::is_zh;
#[cfg(windows)]
use mumble_win::tray_icon::compute_tray_state;
#[cfg(windows)]
use mumble_win::win_tray::{HotkeyConfig, TrayAction, WinTray};
use mumble_win::{
    AppWindow,
    app_ui::{UiHostHooks, UiRuntime, bind_app_window, handle_external_mumble_url},
    crash_log, platform_os,
    single_instance::{
        InstanceMessage, SingleInstanceGuard, SingleInstanceOutcome, acquire_single_instance,
        parse_cli_args,
    },
};
use slint::ComponentHandle;
use slint::winit_030::WinitWindowAccessor;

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
    data_dir_info: ResolvedDataDir,
    single_instance: RefCell<Option<SingleInstanceGuard>>,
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
        let ctrl_restart = Rc::downgrade(self);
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
            on_restart_app: Rc::new(move || {
                let Some(ctrl) = ctrl_restart.upgrade() else { return };
                ctrl.request_restart();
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
            data_dir_info: self.data_dir_info.clone(),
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
            live.app.window().with_winit_window(|w| {
                w.set_minimized(false);
                w.focus_window();
            });
            if let Err(err) = live.app.show() {
                tracing::error!(error = %err, "failed to show AppWindow");
            }
            live.runtime.refresh_from_core(&live.app);
            return;
        }

        match AppWindow::new() {
            Ok(app) => {
                self.bind_existing_window(app);
                if let Some(live) = self.live.borrow().clone() {
                    live.app.window().with_winit_window(|w| {
                        w.set_minimized(false);
                        w.focus_window();
                    });
                }
            }
            Err(err) => {
                tracing::error!(error = %err, "failed to recreate Slint AppWindow");
            }
        }
    }

    fn handle_instance_message(self: &Rc<Self>, msg: InstanceMessage) {
        if self.quitting.get() {
            return;
        }
        self.ensure_window_visible();
        if let InstanceMessage::OpenMumbleUrl(url) = msg {
            handle_external_mumble_url(&self.core.borrow(), &url);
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
        *self.single_instance.borrow_mut() = None;
        let _ = slint::invoke_from_event_loop(|| {
            with_controller(|ctrl| {
                ctrl.destroy_live_window();
            });
            let _ = slint::quit_event_loop();
        });
    }

    fn request_restart(&self) {
        if self.quitting.replace(true) {
            return;
        }
        let _ = self.core.borrow().save_config_now();
        if let Some(live) = self.live.borrow().clone() {
            live.runtime.stop_timers_and_preview();
            let _ = live.app.hide();
        }
        *self.single_instance.borrow_mut() = None;
        if let Err(err) = platform_os::spawn_self_relaunch() {
            tracing::error!(error = %err, "failed to relaunch Rustle");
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
                self.sync_tray_from_core();
                return;
            }
        }

        let live_opt = self.live.borrow().clone();
        if let Some(live) = live_opt {
            let cur_ver = self.core.borrow().snapshot_version();
            if !live.runtime.is_synced_version(cur_ver) {
                let (ver, snap, cfg, audio_active, push_to_mute, cfg_dir) = {
                    let c = self.core.borrow();
                    let ver = c.snapshot_version();
                    (
                        ver,
                        c.snapshot(),
                        c.config_copy(),
                        c.is_audio_active(),
                        c.push_to_mute_flag().load(Ordering::Relaxed),
                        c.config_dir().to_path_buf(),
                    )
                };
                live.runtime
                    .refresh_from_core_with(&live.app, &snap, &cfg, audio_active, &cfg_dir);
                live.runtime.mark_synced_version(ver);

                #[cfg(windows)]
                self.sync_tray_with(&snap, audio_active, push_to_mute, is_zh(cfg.ui.language));

                #[cfg(not(windows))]
                let _ = (audio_active, push_to_mute);
            } else {
                #[cfg(windows)]
                self.sync_tray_from_core();
            }
        }
    }

    #[cfg(windows)]
    fn sync_tray_with(
        &self,
        snap: &mumble_core::UiSnapshot,
        audio_active: bool,
        push_to_mute: bool,
        zh: bool,
    ) {
        if let Some(ref tray) = *self.tray.borrow() {
            let (state, tooltip) = compute_tray_state(snap, audio_active, push_to_mute, zh);
            let connected = matches!(snap.status, ConnectionStatus::Connected { .. });
            tray.update_status(
                state,
                connected,
                snap.self_mute,
                snap.self_deaf,
                snap.recording_active,
                zh,
                &tooltip,
            );
        }
    }

    #[cfg(windows)]
    fn sync_tray_from_core(&self) {
        let (zh, state, connected, self_mute, self_deaf, recording, tooltip) = {
            let c = self.core.borrow();
            let audio_active = c.is_audio_active();
            let zh = c.with_config(|cfg| is_zh(cfg.ui.language));
            let push_to_mute = c.push_to_mute_flag().load(Ordering::Relaxed);
            let (state, connected, self_mute, self_deaf, recording, tooltip) =
                c.with_snapshot(|snap| {
                    let (state, tooltip) = compute_tray_state(snap, audio_active, push_to_mute, zh);
                    let connected = matches!(snap.status, ConnectionStatus::Connected { .. });
                    (
                        state,
                        connected,
                        snap.self_mute,
                        snap.self_deaf,
                        snap.recording_active,
                        tooltip,
                    )
                });
            (zh, state, connected, self_mute, self_deaf, recording, tooltip)
        };
        if let Some(ref tray) = *self.tray.borrow() {
            tray.update_status(state, connected, self_mute, self_deaf, recording, zh, &tooltip);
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
                self.sync_tray_from_core();
            }
            TrayAction::PushToMuteChanged(_down) => {
                self.sync_tray_from_core();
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
    let cli = parse_cli_args(std::env::args().skip(1));
    let data_dir_info = resolve_app_data_dir(cli.force_portable);
    let config_dir = data_dir_info.path.clone();
    crash_log::install_crash_handlers(&config_dir);
    mumble_win::update_check::cleanup_old_executable_on_startup();

    let _ = tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .try_init();

    let incoming_msg = cli
        .mumble_url
        .as_ref()
        .map(|u| InstanceMessage::OpenMumbleUrl(u.clone()))
        .unwrap_or(InstanceMessage::Wake);
    let single_instance = match acquire_single_instance(cli.wait_old_pid.is_some(), incoming_msg) {
        SingleInstanceOutcome::Primary(guard) => guard,
        SingleInstanceOutcome::Secondary { forwarded } => {
            tracing::info!(forwarded, "Existing Rustle instance detected; exiting secondary process");
            return;
        }
    };

    #[cfg(windows)]
    {
        use slint::winit_030::winit::platform::windows::{CornerPreference, WindowAttributesExtWindows};
        let _ = slint::BackendSelector::new()
            .backend_name("winit".into())
            .renderer_name("software".into())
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
        data_dir_info,
        single_instance: RefCell::new(Some(single_instance)),
        #[cfg(windows)]
        tray: RefCell::new(tray),
    });

    UI_CONTROLLER.with(|slot| {
        *slot.borrow_mut() = Some(Rc::clone(&controller));
    });

    if let Some(ref guard) = *controller.single_instance.borrow() {
        guard.set_handler(|msg| {
            let _ = slint::invoke_from_event_loop(move || {
                with_controller(|ctrl| ctrl.handle_instance_message(msg));
            });
        });
    }

    let cfg = core.borrow().config_copy();
    let start_hidden = tray_available
        && cli.mumble_url.is_none()
        && (cli.start_minimized || cfg.ui.start_minimized_to_tray);
    if start_hidden {
        let _ = init_app.hide();
        drop(init_app);
        mumble_core::trim_process_memory_now();
    } else {
        controller.bind_existing_window(init_app);
    }
    #[cfg(windows)]
    controller.sync_tray_from_core();
    slint::Timer::single_shot(std::time::Duration::from_millis(1800), || {
        mumble_core::trim_process_memory();
    });

    let ping_targets: Vec<(String, u16)> =
        cfg.servers.iter().map(|s| (s.host.clone(), s.port)).collect();
    if !ping_targets.is_empty() {
        core.borrow().send(CoreCommand::PingServers(ping_targets));
    }
    if let Some(url) = cli.mumble_url.as_deref() {
        handle_external_mumble_url(&core.borrow(), url);
    } else if let Some(bookmark) = cfg.servers.iter().find(|s| s.auto_connect) {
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
    *controller.single_instance.borrow_mut() = None;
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
