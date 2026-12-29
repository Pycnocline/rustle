slint::include_modules!();

pub mod app_ui;
pub mod crash_log;
pub mod file_dialog;
pub mod i18n;
pub mod platform_os;
pub mod single_instance;
pub mod tray_icon;
pub mod tse_assets;
pub mod ui_modals;
pub mod update_check;
#[cfg(windows)]
pub mod win_tray;
