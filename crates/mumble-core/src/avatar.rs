use std::fs;
use std::path::{Path, PathBuf};

use image::codecs::png::PngEncoder;
use image::imageops::FilterType;
use image::{ExtendedColorType, GenericImageView, ImageEncoder};

/// Decoded RGBA8 square avatar bitmap safe to upload to Slint (`Image::from_rgba8`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedAvatar {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

/// Decodes arbitrary PNG/JPEG bytes, center-crops to square, and scales to `target_dim × target_dim` RGBA8.
pub fn decode_avatar_rgba(bytes: &[u8], target_dim: u32) -> Option<DecodedAvatar> {
    const MAX_RAW_BYTES: usize = 4 * 1024 * 1024;
    if bytes.is_empty() || bytes.len() > MAX_RAW_BYTES || target_dim == 0 {
        return None;
    }

    let img = image::load_from_memory(bytes).ok()?;
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 || w > 4096 || h > 4096 {
        return None;
    }

    let side = w.min(h);
    let x = (w - side) / 2;
    let y = (h - side) / 2;
    let cropped = img.crop_imm(x, y, side, side);
    let resized = cropped.resize_exact(target_dim, target_dim, FilterType::Triangle);
    let rgba = resized.to_rgba8();
    Some(DecodedAvatar {
        width: target_dim,
        height: target_dim,
        rgba: rgba.into_raw(),
    })
}

/// Reads an image file from `path`, crops/resizes to a compact square PNG within `max_bytes`.
pub fn prepare_upload_avatar_png(path: &Path, max_bytes: usize) -> Result<Vec<u8>, String> {
    const MAX_FILE_BYTES: u64 = 8 * 1024 * 1024;
    let meta = fs::metadata(path).map_err(|e| format!("Failed to inspect file: {e}"))?;
    if meta.len() == 0 {
        return Err("Avatar file is empty.".to_owned());
    }
    if meta.len() > MAX_FILE_BYTES {
        return Err("Avatar source file exceeds 8 MB limit.".to_owned());
    }
    let raw = fs::read(path).map_err(|e| format!("Failed to read image: {e}"))?;
    let img = image::load_from_memory(&raw).map_err(|e| format!("Unsupported image format: {e}"))?;
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 || w > 4096 || h > 4096 {
        return Err("Invalid image dimensions.".to_owned());
    }

    let side = w.min(h);
    let cropped = img.crop_imm((w - side) / 2, (h - side) / 2, side, side);
    let budget = max_bytes.max(16 * 1024);

    let mut smallest_err = String::from("Failed to encode avatar PNG");
    for dim in [128u32, 96, 64, 48] {
        let resized = cropped.resize_exact(dim, dim, FilterType::Triangle);
        let rgba = resized.to_rgba8();
        let mut buf = Vec::with_capacity(16 * 1024);
        match PngEncoder::new(&mut buf).write_image(
            rgba.as_raw(),
            dim,
            dim,
            ExtendedColorType::Rgba8,
        ) {
            Ok(()) => {
                if buf.len() <= budget {
                    return Ok(buf);
                }
                smallest_err = format!(
                    "Encoded PNG ({} bytes at {dim}x{dim}) exceeds {budget} byte limit",
                    buf.len()
                );
            }
            Err(e) => {
                smallest_err = format!("PNG encode failed: {e}");
            }
        }
    }

    Err(smallest_err)
}

pub fn own_avatar_path(config_dir: &Path) -> PathBuf {
    config_dir.join("avatar.png")
}

pub fn load_own_avatar(config_dir: &Path) -> Option<Vec<u8>> {
    let bytes = fs::read(own_avatar_path(config_dir)).ok()?;
    if bytes.is_empty() || bytes.len() > 2 * 1024 * 1024 {
        return None;
    }
    Some(bytes)
}

pub fn save_own_avatar(config_dir: &Path, png: &[u8]) -> std::io::Result<()> {
    fs::create_dir_all(config_dir)?;
    fs::write(own_avatar_path(config_dir), png)
}

pub fn clear_own_avatar(config_dir: &Path) {
    let _ = fs::remove_file(own_avatar_path(config_dir));
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedMumbleUrl {
    pub host: String,
    pub port: u16,
    pub username: Option<String>,
    pub password: Option<String>,
    pub channel_path: Vec<String>,
}

/// Parses a `mumble://[user[:pass]@]host[:port][/chan/sub][?query]` link into connection parts.
pub fn parse_mumble_url(input: &str) -> Option<ParsedMumbleUrl> {
    let trimmed = input.trim();
    if trimmed.len() < 9 || !trimmed[..9].eq_ignore_ascii_case("mumble://") {
        return None;
    }
    let after_scheme = &trimmed[9..];
    // Strip query / fragment
    let without_frag = after_scheme.split('#').next().unwrap_or(after_scheme);
    let without_query = without_frag.split('?').next().unwrap_or(without_frag);

    let (authority, raw_path) = match without_query.find('/') {
        Some(pos) => (&without_query[..pos], &without_query[pos + 1..]),
        None => (without_query, ""),
    };
    if authority.is_empty() {
        return None;
    }

    let (userinfo, hostport) = match authority.rfind('@') {
        Some(pos) => (Some(&authority[..pos]), &authority[pos + 1..]),
        None => (None, authority),
    };
    if hostport.is_empty() {
        return None;
    }

    let (username, password) = match userinfo {
        Some(ui) if !ui.is_empty() => match ui.split_once(':') {
            Some((u, p)) => (
                Some(percent_decode(u)).filter(|s| !s.is_empty()),
                Some(percent_decode(p)).filter(|s| !s.is_empty()),
            ),
            None => (Some(percent_decode(ui)).filter(|s| !s.is_empty()), None),
        },
        _ => (None, None),
    };

    let (host, port) = if let Some(rest) = hostport.strip_prefix('[') {
        let close = rest.find(']')?;
        let ipv6 = rest[..close].trim();
        if ipv6.is_empty() {
            return None;
        }
        let after_bracket = &rest[close + 1..];
        let port = if after_bracket.is_empty() {
            64738
        } else {
            let port_str = after_bracket.strip_prefix(':')?;
            port_str.parse::<u16>().ok().filter(|&p| p > 0)?
        };
        (ipv6.to_owned(), port)
    } else if let Some((h, p)) = hostport.rsplit_once(':') {
        let host = h.trim();
        if host.is_empty() || host.contains(':') {
            return None;
        }
        let port = p.parse::<u16>().ok().filter(|&v| v > 0)?;
        (host.to_owned(), port)
    } else {
        (hostport.trim().to_owned(), 64738)
    };

    if host.is_empty() {
        return None;
    }

    let channel_path: Vec<String> = raw_path
        .split('/')
        .filter(|s| !s.is_empty())
        .map(percent_decode)
        .filter(|s| !s.is_empty())
        .collect();

    Some(ParsedMumbleUrl {
        host,
        port,
        username,
        password,
        channel_path,
    })
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2]))
        {
            out.push((hi << 4) | lo);
            i += 3;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn b64_val(b: u8) -> Option<u8> {
    match b {
        b'A'..=b'Z' => Some(b - b'A'),
        b'a'..=b'z' => Some(b - b'a' + 26),
        b'0'..=b'9' => Some(b - b'0' + 52),
        b'+' | b'-' => Some(62),
        b'/' | b'_' => Some(63),
        _ => None,
    }
}

fn decode_base64_ascii(input: &str, max_encoded_bytes: usize) -> Option<Vec<u8>> {
    if input.len() > max_encoded_bytes {
        return None;
    }
    let mut out = Vec::with_capacity((input.len() / 4) * 3);
    let mut quartet = [0u8; 4];
    let mut qlen = 0usize;
    let mut seen_pad = false;
    let mut pad_count = 0usize;

    for b in input.bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        if b == b'=' {
            seen_pad = true;
            pad_count += 1;
            quartet[qlen] = 0;
            qlen += 1;
        } else {
            if seen_pad {
                return None;
            }
            let val = b64_val(b)?;
            quartet[qlen] = val;
            qlen += 1;
        }
        if qlen == 4 {
            if pad_count > 2 || (pad_count == 2 && quartet[2] != 0) {
                return None;
            }
            out.push((quartet[0] << 2) | (quartet[1] >> 4));
            if pad_count < 2 {
                out.push((quartet[1] << 4) | (quartet[2] >> 2));
            }
            if pad_count == 0 {
                out.push((quartet[2] << 6) | quartet[3]);
            }
            if out.len() > 512 * 1024 {
                return None;
            }
            qlen = 0;
            pad_count = 0;
        }
    }

    if qlen != 0 {
        return None;
    }
    (!out.is_empty()).then_some(out)
}

/// Extracts and decodes the first `<img src="data:image/...;base64,...">` thumbnail from Mumble HTML text.
pub fn extract_inline_data_uri_image(html: &str) -> Option<std::sync::Arc<DecodedAvatar>> {
    const MAX_ENCODED_BYTES: usize = 700_000;
    let lower = html.to_ascii_lowercase();
    let mut search_from = 0usize;

    while let Some(rel_idx) = lower[search_from..].find("data:image/") {
        let start = search_from + rel_idx;
        let rest_lower = &lower[start..];
        let rest_orig = &html[start..];

        // Determine delimiter around the src URI if quoted, otherwise whitespace/'>'.
        let prev_char = html[..start].chars().next_back();
        let end_rel = match prev_char {
            Some('"') => rest_orig.find('"'),
            Some('\'') => rest_orig.find('\''),
            _ => rest_orig.find(|c: char| c.is_whitespace() || c == '>'),
        }
        .unwrap_or(rest_orig.len());

        let uri_lower = &rest_lower[..end_rel];
        let uri_orig = &rest_orig[..end_rel];
        if let Some(b64_marker) = uri_lower.find(";base64,") {
            let b64_payload = &uri_orig[b64_marker + ";base64,".len()..];
            if let Some(bytes) = decode_base64_ascii(b64_payload, MAX_ENCODED_BYTES)
                && let Some(decoded) = decode_avatar_rgba(&bytes, 240)
            {
                return Some(std::sync::Arc::new(decoded));
            }
        }
        search_from = start + "data:image/".len();
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn avatar_prepare_upload_and_decode_roundtrip() {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("mumble_avatar_test_{nonce}"));
        fs::create_dir_all(&dir).unwrap();
        let src_path = dir.join("raw.png");

        // Build non-square 200x120 RGBA image to test center-crop + encode + decode
        let mut rgba = vec![0u8; 200 * 120 * 4];
        for px in rgba.as_chunks_mut::<4>().0 {
            px.copy_from_slice(&[30, 140, 220, 255]);
        }
        let mut raw_png = Vec::new();
        PngEncoder::new(&mut raw_png)
            .write_image(&rgba, 200, 120, ExtendedColorType::Rgba8)
            .unwrap();
        fs::write(&src_path, raw_png).unwrap();

        let prepared = prepare_upload_avatar_png(&src_path, 128 * 1024).unwrap();
        assert!(prepared.len() <= 128 * 1024);

        let decoded = decode_avatar_rgba(&prepared, 32).unwrap();
        assert_eq!(decoded.width, 32);
        assert_eq!(decoded.height, 32);
        assert_eq!(decoded.rgba.len(), 32 * 32 * 4);

        // Corrupted or empty bytes return None cleanly
        assert!(decode_avatar_rgba(&[], 32).is_none());
        assert!(decode_avatar_rgba(&[1, 2, 3, 4], 32).is_none());

        save_own_avatar(&dir, &prepared).unwrap();
        assert_eq!(load_own_avatar(&dir).as_deref(), Some(prepared.as_slice()));
        clear_own_avatar(&dir);
        assert!(load_own_avatar(&dir).is_none());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn parses_mumble_urls_with_auth_ipv6_and_utf8_channels() {
        let u1 = parse_mumble_url("mumble://Alice:secret@voice.example.com:64740/Main%20Lobby/Squad%201?version=1.2.0").unwrap();
        assert_eq!(u1.host, "voice.example.com");
        assert_eq!(u1.port, 64740);
        assert_eq!(u1.username.as_deref(), Some("Alice"));
        assert_eq!(u1.password.as_deref(), Some("secret"));
        assert_eq!(u1.channel_path, vec!["Main Lobby", "Squad 1"]);

        let u2 = parse_mumble_url("MUMBLE://[2001:db8::1]/AFK").unwrap();
        assert_eq!(u2.host, "2001:db8::1");
        assert_eq!(u2.port, 64738);
        assert_eq!(u2.username, None);
        assert_eq!(u2.channel_path, vec!["AFK"]);

        assert!(parse_mumble_url("https://example.com").is_none());
        assert!(parse_mumble_url("mumble://:64738").is_none());
    }

    #[test]
    fn extracts_inline_base64_image_data_uri_safely() {
        let mut rgba = vec![0u8; 32 * 32 * 4];
        for px in rgba.as_chunks_mut::<4>().0 {
            px.copy_from_slice(&[59, 130, 246, 255]);
        }
        let mut png = Vec::new();
        PngEncoder::new(&mut png)
            .write_image(&rgba, 32, 32, ExtendedColorType::Rgba8)
            .unwrap();
        let b64 = encode_base64_for_test(&png);
        let html = format!(
            "<p>Check this screenshot: <img src=\"data:image/png;base64,{b64}\" /></p>"
        );

        let decoded = extract_inline_data_uri_image(&html).expect("valid inline PNG data URI");
        assert_eq!(decoded.width, 240);
        assert_eq!(decoded.height, 240);

        assert!(extract_inline_data_uri_image("<img src=\"https://example.com/a.png\"/>").is_none());
        assert!(extract_inline_data_uri_image("<img src=\"data:image/png;base64,!!!not-b64!!!\"/>").is_none());
    }

    fn encode_base64_for_test(input: &[u8]) -> String {
        const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::new();
        let mut i = 0;
        while i < input.len() {
            let b0 = input[i];
            let b1 = if i + 1 < input.len() { input[i + 1] } else { 0 };
            let b2 = if i + 2 < input.len() { input[i + 2] } else { 0 };
            let triple = (u32::from(b0) << 16) | (u32::from(b1) << 8) | u32::from(b2);
            out.push(TABLE[((triple >> 18) & 0x3f) as usize] as char);
            out.push(TABLE[((triple >> 12) & 0x3f) as usize] as char);
            out.push(if i + 1 < input.len() { TABLE[((triple >> 6) & 0x3f) as usize] as char } else { '=' });
            out.push(if i + 2 < input.len() { TABLE[(triple & 0x3f) as usize] as char } else { '=' });
            i += 3;
        }
        out
    }
}
