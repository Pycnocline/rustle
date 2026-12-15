use std::path::PathBuf;

/// Opens a native OS file picker dialog filtered to PNG/JPEG images for avatar upload.
/// Returns `None` if canceled or running headless without a desktop file portal.
#[cfg(windows)]
pub fn pick_image_file(title: &str) -> Option<PathBuf> {
    use windows::Win32::UI::Controls::Dialogs::{
        GetOpenFileNameW, OFN_FILEMUSTEXIST, OFN_NOCHANGEDIR, OFN_PATHMUSTEXIST, OPENFILENAMEW,
    };
    use windows::core::PWSTR;

    let mut title_w: Vec<u16> = title.encode_utf16().chain(std::iter::once(0)).collect();
    // Double-null-terminated Win32 filter string.
    let filter_w: Vec<u16> = "Images (*.png;*.jpg;*.jpeg)\0*.png;*.jpg;*.jpeg\0All Files (*.*)\0*.*\0\0"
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
    // Keep title_w alive past GetOpenFileNameW return.
    let _ = &mut title_w;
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
            "--file-filter=Images | *.png *.jpg *.jpeg",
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
