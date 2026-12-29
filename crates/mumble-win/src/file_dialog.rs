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

/// Opens a native OS file picker dialog filtered to WAV audio files for custom sound cues.
#[cfg(windows)]
pub fn pick_audio_file(title: &str) -> Option<PathBuf> {
    use windows::Win32::UI::Controls::Dialogs::{
        GetOpenFileNameW, OFN_FILEMUSTEXIST, OFN_NOCHANGEDIR, OFN_PATHMUSTEXIST, OPENFILENAMEW,
    };
    use windows::core::PWSTR;

    let mut title_w: Vec<u16> = title.encode_utf16().chain(std::iter::once(0)).collect();
    let filter_w: Vec<u16> = "WAV Audio (*.wav)\0*.wav\0All Files (*.*)\0*.*\0\0"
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
    let _ = (&mut title_w, &filter_w);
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
pub fn pick_audio_file(title: &str) -> Option<PathBuf> {
    if let Ok(out) = std::process::Command::new("zenity")
        .args([
            "--file-selection",
            "--title",
            title,
            "--file-filter=WAV Audio | *.wav *.WAV",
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

/// Opens a native OS file picker dialog for offline Causal TSE asset files (`.onnx`, `.nupkg`, `.zip`, `.dll`).
#[cfg(windows)]
pub fn pick_tse_asset_file(title: &str) -> Option<PathBuf> {
    use windows::Win32::UI::Controls::Dialogs::{
        GetOpenFileNameW, OFN_FILEMUSTEXIST, OFN_NOCHANGEDIR, OFN_PATHMUSTEXIST, OPENFILENAMEW,
    };
    use windows::core::PWSTR;

    let mut title_w: Vec<u16> = title.encode_utf16().chain(std::iter::once(0)).collect();
    let filter_w: Vec<u16> =
        "ONNX / Runtime (*.onnx;*.nupkg;*.zip;*.dll)\0*.onnx;*.nupkg;*.zip;*.dll\0All Files (*.*)\0*.*\0\0"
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
    let _ = (&mut title_w, &filter_w);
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
pub fn pick_tse_asset_file(title: &str) -> Option<PathBuf> {
    if let Ok(out) = std::process::Command::new("zenity")
        .args([
            "--file-selection",
            "--title",
            title,
            "--file-filter=ONNX / Runtime | *.onnx *.nupkg *.zip *.dll *.so",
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

/// Opens a native OS Save dialog for exporting the client identity PEM backup.
#[cfg(windows)]
pub fn save_cert_pem_file(title: &str, default_name: &str) -> Option<PathBuf> {
    use windows::Win32::UI::Controls::Dialogs::{
        GetSaveFileNameW, OFN_NOCHANGEDIR, OFN_OVERWRITEPROMPT, OFN_PATHMUSTEXIST, OPENFILENAMEW,
    };
    use windows::core::PWSTR;

    let title_w: Vec<u16> = title.encode_utf16().chain(std::iter::once(0)).collect();
    let def_ext_w: Vec<u16> = "pem".encode_utf16().chain(std::iter::once(0)).collect();
    let filter_w: Vec<u16> = "PEM Certificate Backup (*.pem)\0*.pem\0All Files (*.*)\0*.*\0\0"
        .encode_utf16()
        .collect();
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
pub fn save_cert_pem_file(title: &str, default_name: &str) -> Option<PathBuf> {
    if let Ok(out) = std::process::Command::new("zenity")
        .args([
            "--file-selection",
            "--save",
            "--confirm-overwrite",
            "--title",
            title,
            "--filename",
            default_name,
            "--file-filter=PEM Certificate | *.pem *.crt *.key",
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

/// Opens a native OS Open dialog for importing a client identity PEM backup.
#[cfg(windows)]
pub fn pick_cert_pem_file(title: &str) -> Option<PathBuf> {
    use windows::Win32::UI::Controls::Dialogs::{
        GetOpenFileNameW, OFN_FILEMUSTEXIST, OFN_NOCHANGEDIR, OFN_PATHMUSTEXIST, OPENFILENAMEW,
    };
    use windows::core::PWSTR;

    let mut title_w: Vec<u16> = title.encode_utf16().chain(std::iter::once(0)).collect();
    let filter_w: Vec<u16> =
        "PEM Certificate Backup (*.pem;*.crt;*.cer)\0*.pem;*.crt;*.cer\0All Files (*.*)\0*.*\0\0"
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
    let _ = (&mut title_w, &filter_w);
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
pub fn pick_cert_pem_file(title: &str) -> Option<PathBuf> {
    if let Ok(out) = std::process::Command::new("zenity")
        .args([
            "--file-selection",
            "--title",
            title,
            "--file-filter=PEM Certificate | *.pem *.PEM *.crt *.cer",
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

/// Ensures `dir` exists and opens it in the OS file manager.
pub fn open_directory_in_explorer(dir: &std::path::Path) {
    let _ = std::fs::create_dir_all(dir);
    #[cfg(windows)]
    {
        let _ = std::process::Command::new("explorer.exe").arg(dir).spawn();
    }
    #[cfg(not(windows))]
    {
        let _ = std::process::Command::new("xdg-open").arg(dir).spawn();
    }
}

/// Extracted multimedia payload from OS clipboard paste (never intercepts ordinary plain text).
#[derive(Debug, Clone, Default)]
pub struct ClipboardMedia {
    pub images: Vec<Vec<u8>>,
    pub text: Option<String>,
}

const MAX_CLIP_FILE_BYTES: u64 = 16 * 1024 * 1024;
const MAX_CLIP_TEXT_FILE_BYTES: u64 = 2048;
pub const MAX_CLIP_IMAGES: usize = 4;

pub fn is_supported_image_ext(path: &std::path::Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| CHAT_IMG_EXTS.contains(&e.to_ascii_lowercase().as_str()))
}

pub fn parse_dropped_shortcut_url(path: &std::path::Path) -> Option<String> {
    let ext = path.extension()?.to_str()?;
    if !ext.eq_ignore_ascii_case("url") {
        return None;
    }
    let meta = std::fs::metadata(path).ok()?;
    if meta.len() == 0 || meta.len() > 8192 {
        return None;
    }
    let raw = std::fs::read_to_string(path).ok()?;
    parse_url_shortcut_str(&raw)
}

fn parse_url_shortcut_str(raw: &str) -> Option<String> {
    for line in raw.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed
            .strip_prefix("URL=")
            .or_else(|| trimmed.strip_prefix("url="))
            .or_else(|| {
                trimmed
                    .get(..4)
                    .filter(|p| p.eq_ignore_ascii_case("URL="))
                    .map(|_| &trimmed[4..])
            })
        {
            let url = rest.trim();
            let lower = url.to_ascii_lowercase();
            if lower.starts_with("https://")
                || lower.starts_with("http://")
                || lower.starts_with("mumble://")
            {
                return Some(url.to_owned());
            }
        }
    }
    None
}

fn b64_decode_val(b: u8) -> Option<u8> {
    match b {
        b'A'..=b'Z' => Some(b - b'A'),
        b'a'..=b'z' => Some(b - b'a' + 26),
        b'0'..=b'9' => Some(b - b'0' + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

fn decode_data_uri_image_bytes(input: &str) -> Vec<Vec<u8>> {
    const MAX_ENCODED: usize = 22 * 1024 * 1024;
    const MAX_DECODED: usize = 16 * 1024 * 1024;
    let lower = input.to_ascii_lowercase();
    let mut out_imgs = Vec::new();
    let mut cursor = 0usize;
    while out_imgs.len() < MAX_CLIP_IMAGES
        && let Some(rel) = lower[cursor..].find("data:image/")
    {
        let start = cursor + rel;
        let prev = input[..start].chars().next_back();
        let rest = &input[start..];
        let end_rel = match prev {
            Some('"') => rest.find('"'),
            Some('\'') => rest.find('\''),
            _ => rest.find(|c: char| c.is_whitespace() || c == '>'),
        }
        .unwrap_or(rest.len());
        let uri = &input[start..start + end_rel];
        let uri_l = &lower[start..start + end_rel];
        if let Some(marker) = uri_l.find(";base64,") {
            let mut b64 = uri[marker + 8..].replace("&amp;", "&");
            if b64.contains('%') {
                let raw = b64.as_bytes();
                let mut out_b = Vec::with_capacity(raw.len());
                let mut k = 0;
                while k < raw.len() {
                    if raw[k] == b'%'
                        && k + 2 < raw.len()
                        && let Ok(h) = std::str::from_utf8(&raw[k + 1..k + 3])
                        && let Ok(v) = u8::from_str_radix(h, 16)
                    {
                        out_b.push(v);
                        k += 3;
                        continue;
                    }
                    out_b.push(raw[k]);
                    k += 1;
                }
                if let Ok(s) = String::from_utf8(out_b) {
                    b64 = s;
                }
            }
            if b64.len() <= MAX_ENCODED {
                let mut decoded = Vec::with_capacity((b64.len() / 4) * 3);
                let mut q = [0u8; 4];
                let mut qlen = 0usize;
                let mut pad = 0usize;
                let mut ok = true;
                for b in b64.bytes() {
                    if b.is_ascii_whitespace() {
                        continue;
                    }
                    if b == b'=' {
                        pad += 1;
                        q[qlen] = 0;
                        qlen += 1;
                    } else if pad > 0 {
                        ok = false;
                        break;
                    } else if let Some(v) = b64_decode_val(b) {
                        q[qlen] = v;
                        qlen += 1;
                    } else {
                        ok = false;
                        break;
                    }
                    if qlen == 4 {
                        if pad > 2 {
                            ok = false;
                            break;
                        }
                        decoded.push((q[0] << 2) | (q[1] >> 4));
                        if pad < 2 {
                            decoded.push((q[1] << 4) | (q[2] >> 2));
                        }
                        if pad == 0 {
                            decoded.push((q[2] << 6) | q[3]);
                        }
                        if decoded.len() > MAX_DECODED {
                            ok = false;
                            break;
                        }
                        qlen = 0;
                        pad = 0;
                    }
                }
                if ok && qlen == 0 && !decoded.is_empty() {
                    out_imgs.push(decoded);
                }
            }
        }
        cursor = start + 11;
    }
    out_imgs
}

fn read_text_media_from_path(path: &std::path::Path) -> Option<String> {
    if let Some(url) = parse_dropped_shortcut_url(path) {
        return Some(url);
    }
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    if ext == "txt" || ext == "md" {
        let meta = std::fs::metadata(path).ok()?;
        if meta.len() > 0 && meta.len() <= MAX_CLIP_TEXT_FILE_BYTES {
            let text = std::fs::read_to_string(path).ok()?;
            let trimmed = text.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_owned());
            }
        }
    }
    None
}

fn load_image_paths_as_bytes(paths: &[PathBuf]) -> ClipboardMedia {
    let mut media = ClipboardMedia::default();
    for path in paths {
        if media.images.len() >= MAX_CLIP_IMAGES {
            break;
        }
        if is_supported_image_ext(path)
            && let Ok(meta) = std::fs::metadata(path)
            && meta.len() > 0
            && meta.len() <= MAX_CLIP_FILE_BYTES
            && let Ok(bytes) = std::fs::read(path)
        {
            media.images.push(bytes);
        } else if media.text.is_none()
            && let Some(t) = read_text_media_from_path(path)
        {
            media.text = Some(t);
        }
    }
    media
}

fn parse_file_uri_list(list: &str) -> Vec<PathBuf> {
    let mut paths = Vec::new();
    for line in list.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        if let Some(rest) = t.strip_prefix("file://") {
            let p_raw = rest.strip_prefix("localhost").unwrap_or(rest);
            let mut bytes = Vec::with_capacity(p_raw.len());
            let b = p_raw.as_bytes();
            let mut i = 0;
            while i < b.len() {
                if b[i] == b'%'
                    && i + 2 < b.len()
                    && let Ok(hex_str) = std::str::from_utf8(&b[i + 1..i + 3])
                    && let Ok(val) = u8::from_str_radix(hex_str, 16)
                {
                    bytes.push(val);
                    i += 3;
                    continue;
                }
                bytes.push(b[i]);
                i += 1;
            }
            if let Ok(decoded) = String::from_utf8(bytes) {
                paths.push(PathBuf::from(decoded));
            }
        }
    }
    paths
}

fn check_magic_image(bytes: &[u8], kind: &str) -> bool {
    match kind {
        "png" => bytes.starts_with(b"\x89PNG\r\n\x1a\n"),
        "jpeg" => bytes.len() >= 3 && bytes[0] == 0xFF && bytes[1] == 0xD8 && bytes[2] == 0xFF,
        "gif" => bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a"),
        "webp" => bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP",
        "bmp" => bytes.len() >= 2 && &bytes[0..2] == b"BM",
        _ => !bytes.is_empty(),
    }
}

#[cfg(windows)]
fn parse_local_image_path_from_text(text: &str) -> Option<PathBuf> {
    let mut trimmed = text.trim();
    if trimmed.len() >= 2
        && ((trimmed.starts_with('"') && trimmed.ends_with('"'))
            || (trimmed.starts_with('\'') && trimmed.ends_with('\'')))
    {
        trimmed = &trimmed[1..trimmed.len() - 1];
    }
    if trimmed.is_empty() || trimmed.contains('\n') || trimmed.len() > 1024 {
        return None;
    }
    let path = if let Some(first) = parse_file_uri_list(trimmed).into_iter().next() {
        first
    } else {
        PathBuf::from(trimmed)
    };
    if is_supported_image_ext(&path) && path.is_file() {
        Some(path)
    } else {
        None
    }
}

/// Reads multimedia content (images up to 4, `.url`, `.txt`/`.md` <= 2 KB, HTML/text `data:image/`,
/// or copied local image path) from the OS clipboard. Returns `None` for ordinary plain text.
#[cfg(windows)]
pub fn read_clipboard_media() -> Option<ClipboardMedia> {
    use windows::Win32::Foundation::HGLOBAL;
    use windows::Win32::System::DataExchange::{
        CloseClipboard, GetClipboardData, IsClipboardFormatAvailable, OpenClipboard,
        RegisterClipboardFormatW,
    };
    use windows::Win32::System::Memory::{GlobalLock, GlobalSize, GlobalUnlock};
    use windows::Win32::UI::Shell::{DragQueryFileW, HDROP};
    use windows::core::w;

    const CF_DIB: u32 = 8;
    const CF_UNICODETEXT: u32 = 13;
    const CF_HDROP: u32 = 15;
    const CF_DIBV5: u32 = 17;
    const MAX_CLIP_DIB_BYTES: usize = 36 * 1024 * 1024;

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

    let read_hglobal_bytes = |fmt: u32, min_len: usize, max_len: usize| -> Option<Vec<u8>> {
        if unsafe { IsClipboardFormatAvailable(fmt) }.is_err() {
            return None;
        }
        let handle = unsafe { GetClipboardData(fmt) }.ok()?;
        if handle.0.is_null() {
            return None;
        }
        let hglobal = HGLOBAL(handle.0);
        let size = unsafe { GlobalSize(hglobal) };
        if size < min_len || size > max_len {
            return None;
        }
        let ptr = unsafe { GlobalLock(hglobal) } as *const u8;
        if ptr.is_null() {
            return None;
        }
        let bytes = unsafe { std::slice::from_raw_parts(ptr, size) }.to_vec();
        unsafe {
            let _ = GlobalUnlock(hglobal);
        }
        Some(bytes)
    };

    // 1. Copied file(s) from Explorer (CF_HDROP)
    if unsafe { IsClipboardFormatAvailable(CF_HDROP) }.is_ok()
        && let Ok(handle) = unsafe { GetClipboardData(CF_HDROP) }
        && !handle.0.is_null()
    {
        let hdrop = HDROP(handle.0);
        let count = unsafe { DragQueryFileW(hdrop, u32::MAX, None) };
        let mut paths = Vec::new();
        for idx in 0..count.min(16) {
            let len = unsafe { DragQueryFileW(hdrop, idx, None) };
            if len == 0 || len >= 4096 {
                continue;
            }
            let mut buf = vec![0u16; (len as usize) + 1];
            let written = unsafe { DragQueryFileW(hdrop, idx, Some(&mut buf)) };
            if written > 0 {
                paths.push(PathBuf::from(String::from_utf16_lossy(&buf[..written as usize])));
            }
        }
        let media = load_image_paths_as_bytes(&paths);
        if !media.images.is_empty() || media.text.is_some() {
            return Some(media);
        }
    }

    // 2. Registered encoded image formats (preserves PNG alpha, animated GIF, WebP, JPEG)
    let encoded_formats = [
        (unsafe { RegisterClipboardFormatW(w!("PNG")) }, "png"),
        (unsafe { RegisterClipboardFormatW(w!("image/png")) }, "png"),
        (unsafe { RegisterClipboardFormatW(w!("JFIF")) }, "jpeg"),
        (unsafe { RegisterClipboardFormatW(w!("image/jpeg")) }, "jpeg"),
        (unsafe { RegisterClipboardFormatW(w!("GIF")) }, "gif"),
        (unsafe { RegisterClipboardFormatW(w!("image/gif")) }, "gif"),
        (unsafe { RegisterClipboardFormatW(w!("image/webp")) }, "webp"),
    ];
    for (fmt, kind) in encoded_formats {
        if fmt != 0
            && let Some(bytes) = read_hglobal_bytes(fmt, 8, MAX_CLIP_DIB_BYTES)
            && check_magic_image(&bytes, kind)
        {
            return Some(ClipboardMedia {
                images: vec![bytes],
                text: None,
            });
        }
    }

    // 3. Raw clipboard bitmap (CF_DIBV5 preserves alpha better than CF_DIB)
    for fmt in [CF_DIBV5, CF_DIB] {
        if let Some(dib) = read_hglobal_bytes(fmt, 12, MAX_CLIP_DIB_BYTES)
            && let Some(bmp) = mumble_core::dib_to_bmp_bytes(&dib)
        {
            return Some(ClipboardMedia {
                images: vec![bmp],
                text: None,
            });
        }
    }

    // 4. HTML Format containing inline data:image/... URIs
    let html_fmt = unsafe { RegisterClipboardFormatW(w!("HTML Format")) };
    if html_fmt != 0
        && let Some(bytes) = read_hglobal_bytes(html_fmt, 8, MAX_CLIP_DIB_BYTES)
    {
        let slice = bytes.split(|&b| b == 0).next().unwrap_or(&bytes);
        let html = String::from_utf8_lossy(slice);
        let imgs = decode_data_uri_image_bytes(&html);
        if !imgs.is_empty() {
            return Some(ClipboardMedia {
                images: imgs,
                text: None,
            });
        }
    }

    // 5. Selective CF_UNICODETEXT only for data:image/... URIs or existing local image paths
    if let Some(bytes) = read_hglobal_bytes(CF_UNICODETEXT, 2, MAX_CLIP_DIB_BYTES) {
        let u16s: Vec<u16> = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes(*c))
            .take_while(|&c| c != 0)
            .collect();
        let text = String::from_utf16_lossy(&u16s);
        let imgs = decode_data_uri_image_bytes(&text);
        if !imgs.is_empty() {
            return Some(ClipboardMedia {
                images: imgs,
                text: None,
            });
        }
        if let Some(path) = parse_local_image_path_from_text(&text) {
            let media = load_image_paths_as_bytes(&[path]);
            if !media.images.is_empty() {
                return Some(media);
            }
        }
    }

    None
}

#[cfg(not(windows))]
fn run_clip_cmd(program: &str, args: &[&str]) -> Option<Vec<u8>> {
    let out = std::process::Command::new(program).args(args).output().ok()?;
    (out.status.success() && !out.stdout.is_empty()).then_some(out.stdout)
}

#[cfg(not(windows))]
pub fn read_clipboard_media() -> Option<ClipboardMedia> {
    let uri_raw = run_clip_cmd("wl-paste", &["--no-newline", "--type", "text/uri-list"])
        .or_else(|| run_clip_cmd("xclip", &["-selection", "clipboard", "-t", "text/uri-list", "-o"]));
    if let Some(raw) = uri_raw
        && let Ok(list) = std::str::from_utf8(&raw)
    {
        let paths = parse_file_uri_list(list);
        if !paths.is_empty() {
            let media = load_image_paths_as_bytes(&paths);
            if !media.images.is_empty() || media.text.is_some() {
                return Some(media);
            }
        }
    }

    for (mime, kind) in [
        ("image/png", "png"),
        ("image/jpeg", "jpeg"),
        ("image/gif", "gif"),
        ("image/webp", "webp"),
        ("image/bmp", "bmp"),
    ] {
        let img = run_clip_cmd("wl-paste", &["--no-newline", "--type", mime])
            .or_else(|| run_clip_cmd("xclip", &["-selection", "clipboard", "-t", mime, "-o"]));
        if let Some(bytes) = img
            && check_magic_image(&bytes, kind)
        {
            return Some(ClipboardMedia {
                images: vec![bytes],
                text: None,
            });
        }
    }

    let html_raw = run_clip_cmd("wl-paste", &["--no-newline", "--type", "text/html"])
        .or_else(|| run_clip_cmd("xclip", &["-selection", "clipboard", "-t", "text/html", "-o"]));
    if let Some(raw) = html_raw
        && let Ok(html) = std::str::from_utf8(&raw)
    {
        let imgs = decode_data_uri_image_bytes(html);
        if !imgs.is_empty() {
            return Some(ClipboardMedia {
                images: imgs,
                text: None,
            });
        }
    }

    None
}

#[cfg(windows)]
pub fn write_clipboard_text(text: &str) -> bool {
    use windows::Win32::Foundation::{GlobalFree, HANDLE};
    use windows::Win32::System::DataExchange::{
        CloseClipboard, EmptyClipboard, OpenClipboard, SetClipboardData,
    };
    use windows::Win32::System::Memory::{GMEM_MOVEABLE, GlobalAlloc, GlobalLock, GlobalUnlock};

    const CF_UNICODETEXT: u32 = 13;

    let wide: Vec<u16> = text.encode_utf16().chain(std::iter::once(0)).collect();
    let byte_len = wide.len() * std::mem::size_of::<u16>();
    unsafe {
        if OpenClipboard(None).is_err() {
            return false;
        }
        let ok = (|| {
            if EmptyClipboard().is_err() {
                return false;
            }
            let Ok(hmem) = GlobalAlloc(GMEM_MOVEABLE, byte_len) else {
                return false;
            };
            let ptr = GlobalLock(hmem);
            if ptr.is_null() {
                let _ = GlobalFree(Some(hmem));
                return false;
            }
            std::ptr::copy_nonoverlapping(wide.as_ptr().cast::<u8>(), ptr.cast::<u8>(), byte_len);
            let _ = GlobalUnlock(hmem);
            if SetClipboardData(CF_UNICODETEXT, Some(HANDLE(hmem.0))).is_err() {
                let _ = GlobalFree(Some(hmem));
                return false;
            }
            true
        })();
        let _ = CloseClipboard();
        ok
    }
}

#[cfg(not(windows))]
pub fn write_clipboard_text(text: &str) -> bool {
    use std::io::Write;
    use std::process::{Command, Stdio};

    for (prog, args) in [
        ("wl-copy", &[][..]),
        ("xclip", &["-selection", "clipboard", "-in"][..]),
    ] {
        if let Ok(mut child) = Command::new(prog)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
        {
            if let Some(mut stdin) = child.stdin.take() {
                let _ = stdin.write_all(text.as_bytes());
            }
            if child.wait().is_ok_and(|s| s.success()) {
                return true;
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_url_shortcut_and_file_uris() {
        let ini = "[InternetShortcut]\r\nURL=https://mumble.info/docs?a=1\r\nIconIndex=0\r\n";
        assert_eq!(
            parse_url_shortcut_str(ini).as_deref(),
            Some("https://mumble.info/docs?a=1")
        );
        assert!(parse_url_shortcut_str("[InternetShortcut]\nURL=javascript:alert(1)").is_none());

        let uris = "# comment\nfile:///tmp/my%20photo.png\nfile://localhost/tmp/b.jpg\n";
        let paths = parse_file_uri_list(uris);
        assert_eq!(paths.len(), 2);
        assert_eq!(paths[0], PathBuf::from("/tmp/my photo.png"));
        assert_eq!(paths[1], PathBuf::from("/tmp/b.jpg"));
    }

    #[test]
    fn decodes_data_uri_image_bytes_from_html() {
        let html = r#"<p><img src="data:image/png;base64,iVBORw0KGgo="/></p>"#;
        let imgs = decode_data_uri_image_bytes(html);
        assert_eq!(imgs.len(), 1);
        assert_eq!(&imgs[0], b"\x89PNG\r\n\x1a\n");
    }
}
