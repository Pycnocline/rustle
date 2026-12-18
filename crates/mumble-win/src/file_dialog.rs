use std::path::PathBuf;

const CHAT_IMG_EXTS: &[&str] = &["png", "jpg", "jpeg", "gif", "webp", "bmp"];

/// Opens a native OS file picker dialog filtered to PNG/JPEG/GIF/WebP/BMP images.
/// Returns `None` if canceled or running headless without a desktop file portal.
#[cfg(windows)]
pub fn pick_image_file(title: &str) -> Option<PathBuf> {
    use windows::Win32::UI::Controls::Dialogs::{
        GetOpenFileNameW, OFN_FILEMUSTEXIST, OFN_NOCHANGEDIR, OFN_PATHMUSTEXIST, OPENFILENAMEW,
    };
    use windows::core::PWSTR;

    let mut title_w: Vec<u16> = title.encode_utf16().chain(std::iter::once(0)).collect();
    // Double-null-terminated Win32 filter string.
    let filter_w: Vec<u16> =
        "Images (*.png;*.jpg;*.jpeg;*.gif;*.webp;*.bmp)\0*.png;*.jpg;*.jpeg;*.gif;*.webp;*.bmp\0All Files (*.*)\0*.*\0\0"
            .encode_utf16()
            .collect();
    let mut file_buf = vec![0u16; 1024];

    let mut ofn = OPENFILENAMEW {
        lStructSize: std::mem::size_of::<OPENFILENAMEW>() as u32,
        lpstrFilter: windows::core::PCWSTR(filter_w.as_ptr()),
        lpstrFile: PWSTR(file_buf.as_mut_ptr()),
        nMaxFile: file_buf.len() as u32,
        lpstrTitle: windows::core::PCWSTR(title_w.as_mut_ptr()),
        Flags: OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR,
        ..Default::default()
    };

    let accepted = unsafe { GetOpenFileNameW(&mut ofn) }.as_bool();
    // Keep title_w and filter_w alive past GetOpenFileNameW return.
    let _ = (&mut title_w, &filter_w);
    if !accepted {
        return None;
    }
    let nul_pos = file_buf.iter().position(|&c| c == 0).unwrap_or(file_buf.len());
    if nul_pos == 0 {
        return None;
    }
    let path = String::from_utf16_lossy(&file_buf[..nul_pos]);
    Some(PathBuf::from(path))
}

#[cfg(not(windows))]
pub fn pick_image_file(title: &str) -> Option<PathBuf> {
    if let Ok(out) = std::process::Command::new("zenity")
        .args([
            "--file-selection",
            "--title",
            title,
            "--file-filter=Images | *.png *.jpg *.jpeg *.gif *.webp *.bmp",
        ])
        .output()
        && out.status.success()
    {
        let p = String::from_utf8_lossy(&out.stdout).trim().to_owned();
        if !p.is_empty() {
            return Some(PathBuf::from(p));
        }
    }
    None
}

/// Opens a native OS Save dialog for saving a received/viewed chat image to disk.
#[cfg(windows)]
pub fn save_image_file(title: &str, default_name: &str, ext: &str) -> Option<PathBuf> {
    use windows::Win32::UI::Controls::Dialogs::{
        GetSaveFileNameW, OFN_NOCHANGEDIR, OFN_OVERWRITEPROMPT, OFN_PATHMUSTEXIST, OPENFILENAMEW,
    };
    use windows::core::PWSTR;

    let clean_ext = if ext.trim().is_empty() { "png" } else { ext.trim() };
    let title_w: Vec<u16> = title.encode_utf16().chain(std::iter::once(0)).collect();
    let def_ext_w: Vec<u16> = clean_ext.encode_utf16().chain(std::iter::once(0)).collect();
    let filter_str = format!(
        "{} Image (*.{clean_ext})\0*.{clean_ext}\0All Files (*.*)\0*.*\0\0",
        clean_ext.to_ascii_uppercase()
    );
    let filter_w: Vec<u16> = filter_str.encode_utf16().collect();

    let mut file_buf = vec![0u16; 1024];
    for (i, u) in default_name.encode_utf16().take(file_buf.len() - 1).enumerate() {
        file_buf[i] = u;
    }

    let mut ofn = OPENFILENAMEW {
        lStructSize: std::mem::size_of::<OPENFILENAMEW>() as u32,
        lpstrFilter: windows::core::PCWSTR(filter_w.as_ptr()),
        lpstrFile: PWSTR(file_buf.as_mut_ptr()),
        nMaxFile: file_buf.len() as u32,
        lpstrTitle: windows::core::PCWSTR(title_w.as_ptr()),
        lpstrDefExt: windows::core::PCWSTR(def_ext_w.as_ptr()),
        Flags: OFN_OVERWRITEPROMPT | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR,
        ..Default::default()
    };

    let accepted = unsafe { GetSaveFileNameW(&mut ofn) }.as_bool();
    let _ = (&title_w, &def_ext_w, &filter_w);
    if !accepted {
        return None;
    }
    let nul_pos = file_buf.iter().position(|&c| c == 0).unwrap_or(file_buf.len());
    if nul_pos == 0 {
        return None;
    }
    Some(PathBuf::from(String::from_utf16_lossy(&file_buf[..nul_pos])))
}

#[cfg(not(windows))]
pub fn save_image_file(title: &str, default_name: &str, _ext: &str) -> Option<PathBuf> {
    if let Ok(out) = std::process::Command::new("zenity")
        .args([
            "--file-selection",
            "--save",
            "--confirm-overwrite",
            "--title",
            title,
            "--filename",
            default_name,
        ])
        .output()
        && out.status.success()
    {
        let p = String::from_utf8_lossy(&out.stdout).trim().to_owned();
        if !p.is_empty() {
            return Some(PathBuf::from(p));
        }
    }
    None
}

/// Reads an image (copied file path or raw bitmap) from the OS clipboard, if present.
#[cfg(windows)]
pub fn read_clipboard_image_bytes() -> Option<Vec<u8>> {
    use windows::Win32::Foundation::HGLOBAL;
    use windows::Win32::System::DataExchange::{
        CloseClipboard, GetClipboardData, IsClipboardFormatAvailable, OpenClipboard,
        RegisterClipboardFormatW,
    };
    use windows::Win32::System::Memory::{GlobalLock, GlobalSize, GlobalUnlock};
    use windows::Win32::UI::Shell::{DragQueryFileW, HDROP};
    use windows::core::w;

    const CF_DIB: u32 = 8;
    const CF_HDROP: u32 = 15;
    const MAX_CLIP_FILE_BYTES: u64 = 16 * 1024 * 1024;
    const MAX_CLIP_DIB_BYTES: usize = 32 * 1024 * 1024;

    struct ClipboardGuard;
    impl Drop for ClipboardGuard {
        fn drop(&mut self) {
            unsafe {
                let _ = CloseClipboard();
            }
        }
    }

    if unsafe { OpenClipboard(None) }.is_err() {
        return None;
    }
    let _guard = ClipboardGuard;

    // 1. Copied image file(s) from Explorer
    if unsafe { IsClipboardFormatAvailable(CF_HDROP) }.is_ok()
        && let Ok(handle) = unsafe { GetClipboardData(CF_HDROP) }
        && !handle.0.is_null()
    {
        let hdrop = HDROP(handle.0);
        let len = unsafe { DragQueryFileW(hdrop, 0, None) };
        if len > 0 && len < 4096 {
            let mut buf = vec![0u16; (len as usize) + 1];
            let written = unsafe { DragQueryFileW(hdrop, 0, Some(&mut buf)) };
            if written > 0 {
                let path_str = String::from_utf16_lossy(&buf[..written as usize]);
                let path = PathBuf::from(path_str);
                let is_supported = path
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| CHAT_IMG_EXTS.contains(&e.to_ascii_lowercase().as_str()));
                if is_supported
                    && let Ok(meta) = std::fs::metadata(&path)
                    && meta.len() > 0
                    && meta.len() <= MAX_CLIP_FILE_BYTES
                    && let Ok(bytes) = std::fs::read(&path)
                {
                    return Some(bytes);
                }
            }
        }
    }

    // 2. Registered "PNG" clipboard format (preserves transparency and skips BMP transcode)
    let png_fmt = unsafe { RegisterClipboardFormatW(w!("PNG")) };
    if png_fmt != 0
        && unsafe { IsClipboardFormatAvailable(png_fmt) }.is_ok()
        && let Ok(handle) = unsafe { GetClipboardData(png_fmt) }
        && !handle.0.is_null()
    {
        let hglobal = HGLOBAL(handle.0);
        let size = unsafe { GlobalSize(hglobal) };
        if (8..=MAX_CLIP_DIB_BYTES).contains(&size) {
            let ptr = unsafe { GlobalLock(hglobal) } as *const u8;
            if !ptr.is_null() {
                let bytes = unsafe { std::slice::from_raw_parts(ptr, size) }.to_vec();
                unsafe {
                    let _ = GlobalUnlock(hglobal);
                }
                if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
                    return Some(bytes);
                }
            }
        }
    }

    // 3. Raw clipboard bitmap fallback (screenshots, Snipping Tool, browser Copy Image)
    if unsafe { IsClipboardFormatAvailable(CF_DIB) }.is_ok()
        && let Ok(handle) = unsafe { GetClipboardData(CF_DIB) }
        && !handle.0.is_null()
    {
        let hglobal = HGLOBAL(handle.0);
        let size = unsafe { GlobalSize(hglobal) };
        if (12..=MAX_CLIP_DIB_BYTES).contains(&size) {
            let ptr = unsafe { GlobalLock(hglobal) } as *const u8;
            if !ptr.is_null() {
                let dib = unsafe { std::slice::from_raw_parts(ptr, size) }.to_vec();
                unsafe {
                    let _ = GlobalUnlock(hglobal);
                }
                return mumble_core::dib_to_bmp_bytes(&dib);
            }
        }
    }

    None
}

#[cfg(not(windows))]
pub fn read_clipboard_image_bytes() -> Option<Vec<u8>> {
    let _ = CHAT_IMG_EXTS;
    if let Ok(out) = std::process::Command::new("wl-paste")
        .args(["--no-newline", "--type", "image/png"])
        .output()
        && out.status.success()
        && !out.stdout.is_empty()
    {
        return Some(out.stdout);
    }
    if let Ok(out) = std::process::Command::new("xclip")
        .args(["-selection", "clipboard", "-t", "image/png", "-o"])
        .output()
        && out.status.success()
        && !out.stdout.is_empty()
    {
        return Some(out.stdout);
    }
    None
}
