use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::{SystemTime, UNIX_EPOCH};

static CRASH_LOG_PATH: OnceLock<PathBuf> = OnceLock::new();

pub fn install_crash_handlers(config_dir: &Path) {
    let _ = fs::create_dir_all(config_dir);
    let log_path = config_dir.join("crash.log");
    let _ = CRASH_LOG_PATH.set(log_path);

    let prev_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let thread_name = std::thread::current()
            .name()
            .unwrap_or("unnamed")
            .to_owned();
        let loc = info
            .location()
            .map(|l| format!("{}:{}:{}", l.file(), l.line(), l.column()))
            .unwrap_or_else(|| "<unknown>".to_owned());
        let payload = if let Some(s) = info.payload().downcast_ref::<&str>() {
            (*s).to_owned()
        } else if let Some(s) = info.payload().downcast_ref::<String>() {
            s.clone()
        } else {
            "<non-string panic payload>".to_owned()
        };

        let entry = format!(
            "[unix:{}] PANIC on thread '{thread_name}' at {loc}: {payload}\n",
            unix_secs()
        );
        append_crash_line(&entry);
        eprintln!("{entry}");

        #[cfg(windows)]
        show_windows_fatal_box(&format!(
            "Mumble Lite encountered an unexpected error:\n\n{payload}\nLocation: {loc}\n\nDetails appended to crash.log"
        ));

        prev_hook(info);
    }));

    #[cfg(windows)]
    unsafe {
        windows::Win32::System::Diagnostics::Debug::SetUnhandledExceptionFilter(Some(
            win_unhandled_exception_filter,
        ));
    }
}

fn append_crash_line(text: &str) {
    let Some(path) = CRASH_LOG_PATH.get() else {
        return;
    };
    if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(path) {
        let _ = file.write_all(text.as_bytes());
        let _ = file.flush();
    }
}

fn unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

#[cfg(windows)]
fn show_windows_fatal_box(msg: &str) {
    use std::sync::atomic::{AtomicBool, Ordering};
    use windows::Win32::UI::WindowsAndMessaging::{MB_ICONERROR, MB_OK, MessageBoxW};
    use windows::core::{HSTRING, w};

    static FATAL_BOX_SHOWN: AtomicBool = AtomicBool::new(false);
    if FATAL_BOX_SHOWN.swap(true, Ordering::SeqCst) {
        return;
    }

    let text = HSTRING::from(msg);
    unsafe {
        let _ = MessageBoxW(None, &text, w!("Mumble Lite — Crash Report"), MB_OK | MB_ICONERROR);
    }
}

#[cfg(windows)]
unsafe extern "system" fn win_unhandled_exception_filter(
    info: *const windows::Win32::System::Diagnostics::Debug::EXCEPTION_POINTERS,
) -> i32 {
    if !info.is_null() {
        let rec_ptr = unsafe { (*info).ExceptionRecord };
        if !rec_ptr.is_null() {
            let rec = unsafe { &*rec_ptr };
            let entry = format!(
                "[unix:{}] WIN32 EXCEPTION code=0x{:08X} addr=0x{:X} thread='{}'\n",
                unix_secs(),
                rec.ExceptionCode.0 as u32,
                rec.ExceptionAddress as usize,
                std::thread::current().name().unwrap_or("unnamed"),
            );
            append_crash_line(&entry);
        }
    }
    0 // EXCEPTION_CONTINUE_SEARCH
}
