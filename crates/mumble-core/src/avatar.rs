use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};

use flate2::read::ZlibDecoder;
use image::codecs::jpeg::JpegEncoder;
use image::codecs::png::{
    CompressionType as PngCompressionType, FilterType as PngFilterType, PngEncoder,
};
use image::imageops::FilterType;
use image::{DynamicImage, ExtendedColorType, GenericImageView, ImageEncoder, RgbaImage};

/// Decoded RGBA8 avatar/nameplate bitmap safe to upload to Slint (`Image::from_rgba8`), preserving aspect ratio.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedAvatar {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

fn decode_qcompress_mumble_texture(bytes: &[u8]) -> Option<DynamicImage> {
    const LEGACY_W: u32 = 600;
    const LEGACY_H: u32 = 60;
    const LEGACY_BYTES: usize = (LEGACY_W * LEGACY_H * 4) as usize;
    if bytes.len() <= 6 {
        return None;
    }
    let expected = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    if expected != LEGACY_BYTES as u32 {
        return None;
    }
    let mut decoder = ZlibDecoder::new(&bytes[4..]).take((LEGACY_BYTES + 1) as u64);
    let mut raw = Vec::with_capacity(LEGACY_BYTES);
    if decoder.read_to_end(&mut raw).is_err() || raw.len() != LEGACY_BYTES {
        return None;
    }
    // Legacy Qt QImage::Format_ARGB32 on little-endian stores bytes as B, G, R, A.
    for px in raw.as_chunks_mut::<4>().0 {
        px.swap(0, 2);
    }
    RgbaImage::from_raw(LEGACY_W, LEGACY_H, raw).map(DynamicImage::ImageRgba8)
}

/// Decodes arbitrary PNG/JPEG/GIF/WebP/BMP or legacy Qt `qCompress` 600×60 BGRA avatar bytes
/// while preserving aspect ratio within `target_dim × target_dim`.
pub fn decode_avatar_rgba(bytes: &[u8], target_dim: u32) -> Option<DecodedAvatar> {
    const MAX_RAW_BYTES: usize = 4 * 1024 * 1024;
    if bytes.is_empty() || bytes.len() > MAX_RAW_BYTES || target_dim == 0 {
        return None;
    }

    let img = image::load_from_memory(bytes)
        .ok()
        .or_else(|| decode_qcompress_mumble_texture(bytes))?;
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 || w > 4096 || h > 4096 {
        return None;
    }

    let bounded = if w > target_dim || h > target_dim {
        img.resize(target_dim, target_dim, FilterType::CatmullRom)
    } else {
        img
    };
    let rgba = bounded.to_rgba8();
    let (rw, rh) = rgba.dimensions();
    Some(DecodedAvatar {
        width: rw,
        height: rh,
        rgba: rgba.into_raw(),
    })
}

/// Scales and encodes raw image bytes (preserving aspect ratio) as compact PNG or JPEG within `max_bytes`.
pub fn prepare_upload_avatar_bytes(raw: &[u8], max_bytes: usize) -> Result<Vec<u8>, String> {
    const MAX_RAW_BYTES: usize = 8 * 1024 * 1024;
    if raw.is_empty() {
        return Err("Avatar file is empty.".to_owned());
    }
    if raw.len() > MAX_RAW_BYTES {
        return Err("Avatar source file exceeds 8 MB limit.".to_owned());
    }
    let img = image::load_from_memory(raw).map_err(|e| format!("Unsupported image format: {e}"))?;
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 || w > 4096 || h > 4096 {
        return Err("Invalid image dimensions.".to_owned());
    }

    let budget = if max_bytes == 0 {
        512 * 1024
    } else {
        max_bytes.clamp(1024, 4 * 1024 * 1024)
    };
    let has_alpha = img.color().has_alpha() && img.to_rgba8().pixels().any(|p| p[3] < 255);
    let dims: &[u32] = if budget > 160 * 1024 {
        &[512, 384, 320, 256, 192, 160, 128, 96, 64, 48]
    } else {
        &[320, 256, 192, 160, 128, 96, 64, 48]
    };

    let mut smallest_err = String::from("Failed to encode avatar image");
    for &dim in dims {
        let resized = if w > dim || h > dim {
            img.resize(dim, dim, FilterType::Lanczos3)
        } else {
            img.clone()
        };
        if has_alpha {
            let rgba = resized.to_rgba8();
            let (rw, rh) = rgba.dimensions();
            let mut buf = Vec::with_capacity(16 * 1024);
            match PngEncoder::new(&mut buf).write_image(
                rgba.as_raw(),
                rw,
                rh,
                ExtendedColorType::Rgba8,
            ) {
                Ok(()) => {
                    if buf.len() <= budget {
                        return Ok(buf);
                    }
                    smallest_err = format!(
                        "Encoded PNG ({} bytes at {rw}x{rh}) exceeds {budget} byte limit",
                        buf.len()
                    );
                }
                Err(e) => {
                    smallest_err = format!("PNG encode failed: {e}");
                }
            }
            if budget < 64 * 1024 && dim <= 96 {
                let rgb = composite_rgba_on_white(&resized);
                let (jrw, jrh) = rgb.dimensions();
                for &quality in &[82u8, 68, 52] {
                    let mut jbuf = Vec::with_capacity(8 * 1024);
                    if JpegEncoder::new_with_quality(&mut jbuf, quality)
                        .write_image(rgb.as_raw(), jrw, jrh, ExtendedColorType::Rgb8)
                        .is_ok()
                        && jbuf.len() <= budget
                    {
                        return Ok(jbuf);
                    }
                }
            }
        } else {
            let rgb = resized.to_rgb8();
            let (rw, rh) = rgb.dimensions();
            let mut buf = Vec::with_capacity(16 * 1024);
            if PngEncoder::new(&mut buf)
                .write_image(rgb.as_raw(), rw, rh, ExtendedColorType::Rgb8)
                .is_ok()
                && buf.len() <= budget
            {
                return Ok(buf);
            }
            for &quality in &[88u8, 76, 64, 52] {
                let mut jbuf = Vec::with_capacity(16 * 1024);
                match JpegEncoder::new_with_quality(&mut jbuf, quality).write_image(
                    rgb.as_raw(),
                    rw,
                    rh,
                    ExtendedColorType::Rgb8,
                ) {
                    Ok(()) => {
                        if jbuf.len() <= budget {
                            return Ok(jbuf);
                        }
                        smallest_err = format!(
                            "Encoded JPEG ({} bytes at {rw}x{rh}) exceeds {budget} byte limit",
                            jbuf.len()
                        );
                    }
                    Err(e) => {
                        smallest_err = format!("JPEG encode failed: {e}");
                    }
                }
            }
        }
    }

    Err(smallest_err)
}

/// Reads an image file from `path` and scales/encodes it (preserving aspect ratio) as compact PNG or JPEG within `max_bytes`.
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
    prepare_upload_avatar_bytes(&raw, max_bytes)
}

pub fn own_avatar_path(config_dir: &Path) -> PathBuf {
    config_dir.join("avatar.png")
}

pub fn load_own_avatar(config_dir: &Path) -> Option<Vec<u8>> {
    let bytes = fs::read(own_avatar_path(config_dir)).ok()?;
    if bytes.is_empty() || bytes.len() > 4 * 1024 * 1024 {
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
    if !trimmed
        .get(..9)
        .is_some_and(|p| p.eq_ignore_ascii_case("mumble://"))
    {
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

fn percent_encode_path_segment(seg: &str) -> String {
    let mut out = String::with_capacity(seg.len());
    for &b in seg.as_bytes() {
        let unreserved = b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~');
        if unreserved {
            out.push(b as char);
        } else {
            use std::fmt::Write as _;
            let _ = write!(out, "%{b:02X}");
        }
    }
    out
}

/// Builds a `mumble://host[:port][/chan/sub]` link with properly encoded path segments.
pub fn build_mumble_url(host: &str, port: u16, channel_path: &[&str]) -> String {
    let trimmed = host.trim();
    let host_part = if trimmed.contains(':') && !trimmed.starts_with('[') {
        format!("[{trimmed}]")
    } else {
        trimmed.to_owned()
    };
    let mut url = if port == 0 || port == 64738 {
        format!("mumble://{host_part}")
    } else {
        format!("mumble://{host_part}:{port}")
    };
    for seg in channel_path {
        if !seg.is_empty() {
            url.push('/');
            url.push_str(&percent_encode_path_segment(seg));
        }
    }
    url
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

static NEXT_CHAT_IMAGE_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// Maximum decoded thumbnail dimension (~1.48x supersampled for the 260px logical chat box).
pub const CHAT_THUMB_MAX_DIM: u32 = 384;

/// Decoded aspect-preserving chat image bitmap safe for Slint display and saving to disk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatImage {
    pub id: u64,
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    pub orig_width: u32,
    pub orig_height: u32,
    pub raw_bytes: Vec<u8>,
    pub ext: String,
}

/// Downscales an already-decoded thumbnail's RGBA buffer to fit `max_dim × max_dim` and assigns
/// a fresh `id` so UI caches drop the older, larger bitmap automatically. Returns `None` if already small.
pub fn compact_chat_image_rgba(img: &ChatImage, max_dim: u32) -> Option<ChatImage> {
    if max_dim == 0 || (img.width <= max_dim && img.height <= max_dim) {
        return None;
    }
    let rgba_buf = RgbaImage::from_raw(img.width, img.height, img.rgba.clone())?;
    let resized = DynamicImage::ImageRgba8(rgba_buf)
        .resize(max_dim, max_dim, FilterType::Triangle)
        .to_rgba8();
    let (width, height) = resized.dimensions();
    Some(ChatImage {
        id: NEXT_CHAT_IMAGE_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
        width,
        height,
        rgba: resized.into_raw(),
        orig_width: img.orig_width,
        orig_height: img.orig_height,
        raw_bytes: img.raw_bytes.clone(),
        ext: img.ext.clone(),
    })
}

fn format_extension(fmt: image::ImageFormat) -> Option<&'static str> {
    match fmt {
        image::ImageFormat::Png => Some("png"),
        image::ImageFormat::Jpeg => Some("jpg"),
        image::ImageFormat::Gif => Some("gif"),
        image::ImageFormat::WebP => Some("webp"),
        image::ImageFormat::Bmp => Some("bmp"),
        _ => None,
    }
}

fn normalize_mime_ext(hint: Option<&str>) -> String {
    match hint.unwrap_or("png").to_ascii_lowercase().as_str() {
        "jpeg" | "jpg" => "jpg".to_owned(),
        "png" => "png".to_owned(),
        "gif" => "gif".to_owned(),
        "webp" => "webp".to_owned(),
        "bmp" | "x-ms-bmp" => "bmp".to_owned(),
        _ => "png".to_owned(),
    }
}

/// Decodes PNG/JPEG/GIF/WebP/BMP chat media bytes while preserving aspect ratio (no square cropping).
pub fn decode_chat_image(bytes: &[u8], max_dim: u32, mime_hint: Option<&str>) -> Option<ChatImage> {
    const MAX_RAW_BYTES: usize = 36 * 1024 * 1024;
    if bytes.is_empty() || bytes.len() > MAX_RAW_BYTES || max_dim == 0 {
        return None;
    }

    let guessed_ext = image::guess_format(bytes).ok().and_then(format_extension);
    let ext = guessed_ext
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| normalize_mime_ext(mime_hint));

    let img = image::load_from_memory(bytes).ok()?;
    let (orig_width, orig_height) = img.dimensions();
    if orig_width == 0 || orig_height == 0 || orig_width > 8192 || orig_height > 8192 {
        return None;
    }

    let scaled = if orig_width > max_dim || orig_height > max_dim {
        img.resize(max_dim, max_dim, FilterType::CatmullRom)
    } else {
        img
    };
    let rgba_img = scaled.to_rgba8();
    let (width, height) = rgba_img.dimensions();

    Some(ChatImage {
        id: NEXT_CHAT_IMAGE_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
        width,
        height,
        rgba: rgba_img.into_raw(),
        orig_width,
        orig_height,
        raw_bytes: bytes.to_vec(),
        ext,
    })
}

/// Decodes full-resolution RGBA pixel buffer from `ChatImage.raw_bytes` for the zoomable viewer.
pub fn decode_chat_image_full_rgba(img: &ChatImage) -> Option<(u32, u32, Vec<u8>)> {
    if img.width == img.orig_width
        && img.height == img.orig_height
        && !img.rgba.is_empty()
        && img.rgba.len() == (img.width as usize).saturating_mul(img.height as usize).saturating_mul(4)
    {
        return Some((img.width, img.height, img.rgba.clone()));
    }
    if !img.raw_bytes.is_empty()
        && let Ok(decoded) = image::load_from_memory(&img.raw_bytes)
    {
        let (w, h) = decoded.dimensions();
        if w > 0 && h > 0 {
            let bounded = if w > 2560 || h > 2560 {
                decoded.resize(2560, 2560, FilterType::Lanczos3)
            } else {
                decoded
            };
            let rgba = bounded.to_rgba8();
            let (rw, rh) = rgba.dimensions();
            return Some((rw, rh, rgba.into_raw()));
        }
    }
    (!img.rgba.is_empty()).then(|| (img.width, img.height, img.rgba.clone()))
}

fn unescape_basic_html_entities(input: &str) -> String {
    if !input.contains('&') {
        return input.to_owned();
    }
    crate::model::decode_html_entities(input)
}

fn strip_html_tags_inline(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut in_tag = false;
    for ch in input.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if !in_tag => out.push(ch),
            _ => {}
        }
    }
    unescape_basic_html_entities(out.trim())
}

fn is_supported_link_url(url: &str) -> bool {
    let lower = url.to_ascii_lowercase();
    (lower.starts_with("http://") && url.len() > 7)
        || (lower.starts_with("https://") && url.len() > 8)
        || (lower.starts_with("mumble://") && url.len() > 9)
}

fn extract_tag_attr(tag_orig: &str, tag_lower: &str, attr_name: &str) -> Option<String> {
    let mut search_from = 0usize;
    while let Some(rel) = tag_lower[search_from..].find(attr_name) {
        let idx = search_from + rel;
        let preceded_ok = idx == 0 || tag_orig.as_bytes()[idx - 1].is_ascii_whitespace();
        let after_name = idx + attr_name.len();
        search_from = after_name;
        if !preceded_ok {
            continue;
        }
        let rest_orig = &tag_orig[after_name..];
        let ws_eq = rest_orig.len() - rest_orig.trim_start().len();
        let after_ws = &rest_orig[ws_eq..];
        let Some(after_eq) = after_ws.strip_prefix('=') else {
            continue;
        };
        let after_eq = after_eq.trim_start();
        let raw_val = if let Some(q) = after_eq.strip_prefix('"') {
            q.split('"').next().unwrap_or("")
        } else if let Some(q) = after_eq.strip_prefix('\'') {
            q.split('\'').next().unwrap_or("")
        } else {
            after_eq
                .split(|c: char| c.is_whitespace() || c == '>' || c == '/')
                .next()
                .unwrap_or("")
        };
        return Some(unescape_basic_html_entities(raw_val.trim()));
    }
    None
}

fn is_bare_url_stop(c: char) -> bool {
    !c.is_ascii() || c.is_ascii_whitespace() || c.is_ascii_control() || matches!(c, '<' | '>' | '"' | '\'')
}

/// Extracts clickable HTTP/HTTPS/Mumble links and external `<img src="https://...">` URLs from Mumble HTML or plain text.
pub fn extract_rich_links(input: &str) -> Vec<crate::model::RichLink> {
    const MAX_LINKS: usize = 16;
    if input.is_empty() {
        return Vec::new();
    }

    let lower = input.to_ascii_lowercase();
    let mut links = Vec::new();
    let mut seen = std::collections::HashSet::new();

    // Pass 1: Extract explicit <a href="...">label</a> and external <img src="http(s)://...">.
    let mut cursor = 0usize;
    while links.len() < MAX_LINKS
        && let Some(rel_lt) = lower[cursor..].find('<')
    {
        let tag_start = cursor + rel_lt;
        let Some(rel_gt) = lower[tag_start..].find('>') else {
            break;
        };
        let tag_end = tag_start + rel_gt;
        let tag_orig = &input[tag_start..=tag_end];
        let tag_lower = &lower[tag_start..=tag_end];

        if tag_lower.starts_with("<a")
            && tag_lower.as_bytes().get(2).is_some_and(|b| b.is_ascii_whitespace())
            && let Some(url) = extract_tag_attr(tag_orig, tag_lower, "href")
            && is_supported_link_url(&url)
        {
            let label = if let Some(rel_close) = lower[tag_end + 1..].find("</a>") {
                let inner = strip_html_tags_inline(&input[tag_end + 1..tag_end + 1 + rel_close]);
                if inner.is_empty() { url.clone() } else { inner }
            } else {
                url.clone()
            };
            let dedup_key = url.to_ascii_lowercase();
            if seen.insert(dedup_key) {
                links.push(crate::model::RichLink { label, url });
            }
        } else if tag_lower.starts_with("<img")
            && tag_lower.as_bytes().get(4).is_some_and(|b| b.is_ascii_whitespace())
            && let Some(url) = extract_tag_attr(tag_orig, tag_lower, "src")
        {
            let url_lower = url.to_ascii_lowercase();
            if (url_lower.starts_with("http://") && url.len() > 7)
                || (url_lower.starts_with("https://") && url.len() > 8)
            {
                let alt = extract_tag_attr(tag_orig, tag_lower, "alt").unwrap_or_default();
                let label = if alt.is_empty() {
                    format!("[IMG] {url}")
                } else {
                    format!("[IMG] {alt}")
                };
                if seen.insert(url_lower) {
                    links.push(crate::model::RichLink { label, url });
                }
            }
        }

        cursor = tag_end + 1;
    }

    // Pass 2: Extract bare URLs outside HTML tags (handling CJK characters adjacent to https://).
    let mut in_tag = false;
    let mut idx = 0usize;
    let bytes = lower.as_bytes();
    while links.len() < MAX_LINKS && idx < bytes.len() {
        if bytes[idx] == b'<'
            && bytes
                .get(idx + 1)
                .is_some_and(|&b| b.is_ascii_alphabetic() || b == b'/' || b == b'!')
            && lower[idx + 1..].contains('>')
        {
            in_tag = true;
            idx += 1;
            continue;
        }
        if bytes[idx] == b'>' {
            in_tag = false;
            idx += 1;
            continue;
        }
        if in_tag {
            idx += 1;
            continue;
        }

        let rest_lower = &lower[idx..];
        let matched_scheme = rest_lower.starts_with("https://")
            || rest_lower.starts_with("http://")
            || rest_lower.starts_with("mumble://");
        if matched_scheme {
            let prev_is_alnum = idx > 0
                && input[..idx]
                    .chars()
                    .next_back()
                    .is_some_and(|c| c.is_ascii_alphanumeric());
            if !prev_is_alnum {
                let raw_end = input[idx..]
                    .char_indices()
                    .find(|&(_, c)| is_bare_url_stop(c))
                    .map_or(input.len(), |(rel, _)| idx + rel);
                let slice = &input[idx..raw_end];
                let trimmed_len = slice
                    .char_indices()
                    .rev()
                    .find(|&(_, c)| !matches!(c, '.' | ',' | '!' | '?' | ':' | ';' | ')' | ']'))
                    .map_or(0, |(rel, c)| rel + c.len_utf8());
                let clean = unescape_basic_html_entities(&slice[..trimmed_len]);
                if is_supported_link_url(&clean) && seen.insert(clean.to_ascii_lowercase()) {
                    links.push(crate::model::RichLink {
                        label: clean.clone(),
                        url: clean,
                    });
                }
                idx = raw_end.max(idx + 1);
                continue;
            }
        }

        let step = input[idx..].chars().next().map_or(1, char::len_utf8);
        idx += step;
    }

    links
}

pub fn encode_base64_ascii(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    let mut i = 0usize;
    while i < input.len() {
        let b0 = input[i];
        let b1 = if i + 1 < input.len() { input[i + 1] } else { 0 };
        let b2 = if i + 2 < input.len() { input[i + 2] } else { 0 };
        let triple = (u32::from(b0) << 16) | (u32::from(b1) << 8) | u32::from(b2);
        out.push(TABLE[((triple >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3f) as usize] as char);
        out.push(if i + 1 < input.len() {
            TABLE[((triple >> 6) & 0x3f) as usize] as char
        } else {
            '='
        });
        out.push(if i + 2 < input.len() {
            TABLE[(triple & 0x3f) as usize] as char
        } else {
            '='
        });
        i += 3;
    }
    out
}

fn decode_base64_ascii(
    input: &str,
    max_encoded_bytes: usize,
    max_decoded_bytes: usize,
) -> Option<Vec<u8>> {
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
            if out.len() > max_decoded_bytes {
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

fn find_data_uri_end(html: &str, start: usize) -> usize {
    let rest_orig = &html[start..];
    let prev_char = html[..start].chars().next_back();
    match prev_char {
        Some('"') => rest_orig.find('"'),
        Some('\'') => rest_orig.find('\''),
        _ => rest_orig.find(|c: char| c.is_whitespace() || c == '>'),
    }
    .unwrap_or(rest_orig.len())
}

/// Extracts and decodes all inline `<img src="data:image/...;base64,...">` images (up to 8),
/// including Qt `QUrl::toEncoded()` percent-escaped base64 payloads used by official Mumble clients.
pub fn extract_inline_chat_images(html: &str) -> Vec<std::sync::Arc<ChatImage>> {
    const MAX_IMAGES: usize = 8;
    const MAX_ENCODED_BYTES: usize = 7_500_000;
    const MAX_DECODED_BYTES: usize = 5_600_000;

    let lower = html.to_ascii_lowercase();
    let mut images = Vec::new();
    let mut search_from = 0usize;

    while images.len() < MAX_IMAGES
        && let Some(rel_idx) = lower[search_from..].find("data:image/")
    {
        let start = search_from + rel_idx;
        let end_rel = find_data_uri_end(html, start);
        let uri_lower = &lower[start..start + end_rel];
        let uri_orig = &html[start..start + end_rel];

        if let Some(b64_marker) = uri_lower.find(";base64,") {
            let mime_subtype = uri_lower[..b64_marker]
                .strip_prefix("data:image/")
                .and_then(|s| s.split(';').next());
            let raw_b64 = &uri_orig[b64_marker + ";base64,".len()..];
            let unescaped = if raw_b64.contains('%') || raw_b64.contains("&amp;") {
                std::borrow::Cow::Owned(percent_decode(&raw_b64.replace("&amp;", "&")))
            } else {
                std::borrow::Cow::Borrowed(raw_b64)
            };

            if let Some(bytes) =
                decode_base64_ascii(unescaped.as_ref(), MAX_ENCODED_BYTES, MAX_DECODED_BYTES)
                && let Some(decoded) = decode_chat_image(&bytes, CHAT_THUMB_MAX_DIM, mime_subtype)
            {
                images.push(std::sync::Arc::new(decoded));
            }
        }

        search_from = start + "data:image/".len();
    }

    images
}

/// Extracts and decodes the first `<img src="data:image/...;base64,...">` thumbnail from Mumble HTML text.
pub fn extract_inline_data_uri_image(html: &str) -> Option<std::sync::Arc<DecodedAvatar>> {
    const MAX_ENCODED_BYTES: usize = 700_000;
    const MAX_DECODED_BYTES: usize = 512 * 1024;
    let lower = html.to_ascii_lowercase();
    let mut search_from = 0usize;

    while let Some(rel_idx) = lower[search_from..].find("data:image/") {
        let start = search_from + rel_idx;
        let end_rel = find_data_uri_end(html, start);
        let uri_lower = &lower[start..start + end_rel];
        let uri_orig = &html[start..start + end_rel];

        if let Some(b64_marker) = uri_lower.find(";base64,") {
            let raw_b64 = &uri_orig[b64_marker + ";base64,".len()..];
            let unescaped = if raw_b64.contains('%') || raw_b64.contains("&amp;") {
                std::borrow::Cow::Owned(percent_decode(&raw_b64.replace("&amp;", "&")))
            } else {
                std::borrow::Cow::Borrowed(raw_b64)
            };
            if let Some(bytes) =
                decode_base64_ascii(unescaped.as_ref(), MAX_ENCODED_BYTES, MAX_DECODED_BYTES)
                && let Some(decoded) = decode_avatar_rgba(&bytes, 240)
            {
                return Some(std::sync::Arc::new(decoded));
            }
        }
        search_from = start + "data:image/".len();
    }

    None
}

fn escape_html_text(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + 8);
    for ch in input.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\r' => {}
            _ => out.push(ch),
        }
    }
    out
}

/// Converts plain outgoing chat text into safe Mumble HTML (escaping HTML, turning newlines into `<br/>`,
/// and wrapping `http://`/`https://`/`mumble://` URLs in clickable `<a>` anchors when `allow_html` is true).
pub fn format_outgoing_text_html(plain: &str, allow_html: bool) -> String {
    if !allow_html {
        return plain.to_owned();
    }

    let mut out = String::with_capacity(plain.len() + 32);
    let lines: Vec<&str> = plain.split('\n').collect();
    for (li, line) in lines.iter().enumerate() {
        if li > 0 {
            out.push_str("<br/>");
        }
        let line = line.trim_end_matches('\r');
        let line_lower = line.to_ascii_lowercase();
        let mut cursor = 0usize;
        while cursor < line.len() {
            let rest_lower = &line_lower[cursor..];
            let scheme_rel = ["https://", "http://", "mumble://"]
                .iter()
                .filter_map(|s| rest_lower.find(s))
                .min();
            let Some(rel) = scheme_rel else {
                out.push_str(&escape_html_text(&line[cursor..]));
                break;
            };
            let url_start = cursor + rel;
            let prev_is_alnum = url_start > cursor
                && line[..url_start]
                    .chars()
                    .next_back()
                    .is_some_and(|c| c.is_ascii_alphanumeric());
            if prev_is_alnum {
                let end_span = url_start + 1;
                out.push_str(&escape_html_text(&line[cursor..end_span]));
                cursor = end_span;
                continue;
            }
            out.push_str(&escape_html_text(&line[cursor..url_start]));
            let raw_end = line[url_start..]
                .char_indices()
                .find(|&(_, c)| is_bare_url_stop(c))
                .map_or(line.len(), |(r, _)| url_start + r);
            let slice = &line[url_start..raw_end];
            let trimmed_len = slice
                .char_indices()
                .rev()
                .find(|&(_, c)| !matches!(c, '.' | ',' | ';' | ')' | ']' | '>'))
                .map_or(0, |(r, c)| r + c.len_utf8());
            let core = &slice[..trimmed_len];
            let trail = &slice[trimmed_len..];
            if is_supported_link_url(core) {
                let esc_url = escape_html_text(core);
                out.push_str("<a href=\"");
                out.push_str(&esc_url);
                out.push_str("\">");
                out.push_str(&esc_url);
                out.push_str("</a>");
                out.push_str(&escape_html_text(trail));
            } else {
                out.push_str(&escape_html_text(slice));
            }
            cursor = raw_end;
        }
    }
    out
}

fn max_payload_bytes_for_tag(max_tag_bytes: usize, mime: &str) -> usize {
    let overhead = "<img src=\"data:image/".len() + mime.len() + ";base64,\"/>".len();
    let avail = max_tag_bytes.saturating_sub(overhead);
    (avail / 4) * 3
}

fn dedup_dims_le(orig_max: u32, tiers: &[u32]) -> Vec<u32> {
    if orig_max == 0 || tiers.is_empty() {
        return Vec::new();
    }
    let first = orig_max.min(tiers[0]);
    let mut out = Vec::with_capacity(tiers.len());
    out.push(first);
    for &d in tiers {
        if d < orig_max && out.last().copied() != Some(d) {
            out.push(d);
        }
    }
    out
}

fn composite_rgba_on_white(img: &DynamicImage) -> image::RgbImage {
    if !img.color().has_alpha() {
        return img.to_rgb8();
    }
    let rgba = img.to_rgba8();
    let (w, h) = rgba.dimensions();
    let mut dst = Vec::with_capacity((w as usize).saturating_mul(h as usize).saturating_mul(3));
    for px in rgba.as_raw().as_chunks::<4>().0 {
        let a = px[3] as u16;
        let inv_a = 255 - a;
        dst.push(((px[0] as u16 * a + 255 * inv_a + 127) / 255) as u8);
        dst.push(((px[1] as u16 * a + 255 * inv_a + 127) / 255) as u8);
        dst.push(((px[2] as u16 * a + 255 * inv_a + 127) / 255) as u8);
    }
    image::RgbImage::from_raw(w, h, dst).expect("RGB buffer matches image dimensions")
}

fn encode_png_bytes(
    img: &DynamicImage,
    has_real_alpha: bool,
    compression: PngCompressionType,
) -> Option<Vec<u8>> {
    let mut buf = Vec::with_capacity(64 * 1024);
    if has_real_alpha {
        let rgba = img.to_rgba8();
        let (rw, rh) = rgba.dimensions();
        PngEncoder::new_with_quality(&mut buf, compression, PngFilterType::Adaptive)
            .write_image(rgba.as_raw(), rw, rh, ExtendedColorType::Rgba8)
            .ok()?;
    } else {
        let rgb = img.to_rgb8();
        let (rw, rh) = rgb.dimensions();
        PngEncoder::new_with_quality(&mut buf, compression, PngFilterType::Adaptive)
            .write_image(rgb.as_raw(), rw, rh, ExtendedColorType::Rgb8)
            .ok()?;
    }
    Some(buf)
}

fn encode_jpeg_bytes(rgb: &image::RgbImage, quality: u8) -> Option<Vec<u8>> {
    let (rw, rh) = rgb.dimensions();
    let mut buf = Vec::with_capacity(64 * 1024);
    JpegEncoder::new_with_quality(&mut buf, quality)
        .write_image(rgb.as_raw(), rw, rh, ExtendedColorType::Rgb8)
        .ok()?;
    Some(buf)
}

fn encode_single_chat_img_tag(
    raw_bytes: &[u8],
    max_tag_bytes: usize,
) -> Result<(String, std::sync::Arc<ChatImage>), String> {
    const MAX_SOURCE_BYTES: usize = 36 * 1024 * 1024;
    if raw_bytes.is_empty() {
        return Err("Image payload is empty.".to_owned());
    }
    if raw_bytes.len() > MAX_SOURCE_BYTES {
        return Err("Source image exceeds 36 MB limit.".to_owned());
    }

    let img = image::load_from_memory(raw_bytes)
        .map_err(|e| format!("Unsupported image format: {e}"))?;
    let (orig_w, orig_h) = img.dimensions();
    if orig_w == 0 || orig_h == 0 || orig_w > 8192 || orig_h > 8192 {
        return Err("Invalid image dimensions.".to_owned());
    }

    let wrap_img = |mime: &str, payload: &[u8]| -> String {
        format!(
            "<img src=\"data:image/{mime};base64,{}\"/>",
            encode_base64_ascii(payload)
        )
    };

    let guessed_fmt = image::guess_format(raw_bytes).ok();
    if let Some(fmt) = guessed_fmt
        && orig_w <= 4096
        && orig_h <= 4096
    {
        let mime = match fmt {
            image::ImageFormat::Png => Some(("png", "png")),
            image::ImageFormat::Jpeg => Some(("jpeg", "jpg")),
            image::ImageFormat::Gif => Some(("gif", "gif")),
            image::ImageFormat::WebP => Some(("webp", "webp")),
            _ => None,
        };
        if let Some((mime_str, ext_str)) = mime
            && raw_bytes.len() <= max_payload_bytes_for_tag(max_tag_bytes, mime_str)
        {
            let candidate_tag = wrap_img(mime_str, raw_bytes);
            if candidate_tag.len() <= max_tag_bytes
                && let Some(decoded) = decode_chat_image(raw_bytes, CHAT_THUMB_MAX_DIM, Some(ext_str))
            {
                return Ok((candidate_tag, std::sync::Arc::new(decoded)));
            }
        }
    }

    let is_png_source = matches!(guessed_fmt, Some(image::ImageFormat::Png));
    let is_jpeg_source = matches!(guessed_fmt, Some(image::ImageFormat::Jpeg));
    let has_real_alpha = img.color().has_alpha() && img.to_rgba8().pixels().any(|p| p[3] < 255);
    let orig_max = orig_w.max(orig_h);

    let png_budget = max_payload_bytes_for_tag(max_tag_bytes, "png");
    let finalize_png = |buf: &[u8]| -> Option<(String, std::sync::Arc<ChatImage>)> {
        let tag = wrap_img("png", buf);
        if tag.len() <= max_tag_bytes {
            decode_chat_image(buf, CHAT_THUMB_MAX_DIM, Some("png"))
                .map(|decoded| (tag, std::sync::Arc::new(decoded)))
        } else {
            None
        }
    };

    if has_real_alpha {
        let mut prev_try: Option<(u32, usize)> =
            is_png_source.then_some((orig_max, raw_bytes.len()));
        for dim in dedup_dims_le(orig_max, &[2048, 1600, 1280, 960, 800, 640]) {
            if let Some((prev_dim, prev_len)) = prev_try {
                let est = ((prev_len as u128) * (dim as u128) * (dim as u128))
                    / ((prev_dim as u128) * (prev_dim as u128));
                if est > (png_budget as u128) * 14 / 10 {
                    continue;
                }
            }
            let resized_owned = (orig_w > dim || orig_h > dim)
                .then(|| img.resize(dim, dim, FilterType::Lanczos3));
            let src_ref = resized_owned.as_ref().unwrap_or(&img);
            if is_png_source && dim == orig_max {
                if raw_bytes.len() <= png_budget.saturating_mul(115) / 100
                    && let Some(best_buf) =
                        encode_png_bytes(src_ref, true, PngCompressionType::Best)
                    && best_buf.len() <= png_budget
                    && let Some(done) = finalize_png(&best_buf)
                {
                    return Ok(done);
                }
                continue;
            }
            if let Some(buf) = encode_png_bytes(src_ref, true, PngCompressionType::Default) {
                let buf_len = buf.len();
                if buf_len <= png_budget
                    && let Some(done) = finalize_png(&buf)
                {
                    return Ok(done);
                }
                if buf_len <= png_budget.saturating_mul(115) / 100
                    && let Some(best_buf) =
                        encode_png_bytes(src_ref, true, PngCompressionType::Best)
                    && best_buf.len() <= png_budget
                    && let Some(done) = finalize_png(&best_buf)
                {
                    return Ok(done);
                }
                prev_try = Some((dim, buf_len));
            }
        }
    } else if !is_jpeg_source {
        let dim = orig_max.min(2560);
        let skip_reencode = is_png_source
            && dim == orig_max
            && raw_bytes.len() > png_budget.saturating_mul(16) / 10;
        if !skip_reencode {
            let resized_owned = (orig_w > dim || orig_h > dim)
                .then(|| img.resize(dim, dim, FilterType::Lanczos3));
            let src_ref = resized_owned.as_ref().unwrap_or(&img);
            if let Some(buf) = encode_png_bytes(src_ref, false, PngCompressionType::Default) {
                let buf_len = buf.len();
                if buf_len <= png_budget
                    && let Some(done) = finalize_png(&buf)
                {
                    return Ok(done);
                }
                if buf_len <= png_budget.saturating_mul(115) / 100
                    && let Some(best_buf) =
                        encode_png_bytes(src_ref, false, PngCompressionType::Best)
                    && best_buf.len() <= png_budget
                    && let Some(done) = finalize_png(&best_buf)
                {
                    return Ok(done);
                }
            }
        }
    }

    let jpg_budget = max_payload_bytes_for_tag(max_tag_bytes, "jpeg");
    const Q_MAX: u8 = 92;

    for dim in dedup_dims_le(orig_max, &[2560, 1920, 1600, 1280, 1024, 800, 640, 480, 320, 240]) {
        let q_floor: u8 = if dim >= 1600 {
            76
        } else if dim >= 1280 {
            74
        } else if dim >= 1024 {
            72
        } else if dim >= 640 {
            66
        } else {
            48
        };

        let resized_owned = (orig_w > dim || orig_h > dim)
            .then(|| img.resize(dim, dim, FilterType::Lanczos3));
        let src_ref = resized_owned.as_ref().unwrap_or(&img);
        let rgb = composite_rgba_on_white(src_ref);

        let best_buf = if jpg_budget > 190_000 {
            if let Some(hi_buf) = encode_jpeg_bytes(&rgb, Q_MAX)
                && hi_buf.len() <= jpg_budget
            {
                Some(hi_buf)
            } else if let Some(lo_buf) = encode_jpeg_bytes(&rgb, q_floor)
                && lo_buf.len() <= jpg_budget
            {
                let mut best = lo_buf;
                let mut lo = q_floor;
                let mut hi = Q_MAX - 1;
                while hi - lo > 2 {
                    let mid = lo + (hi - lo) / 2;
                    if let Some(mid_buf) = encode_jpeg_bytes(&rgb, mid)
                        && mid_buf.len() <= jpg_budget
                    {
                        best = mid_buf;
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                Some(best)
            } else {
                None
            }
        } else if let Some(lo_buf) = encode_jpeg_bytes(&rgb, q_floor)
            && lo_buf.len() <= jpg_budget
        {
            if let Some(hi_buf) = encode_jpeg_bytes(&rgb, Q_MAX)
                && hi_buf.len() <= jpg_budget
            {
                Some(hi_buf)
            } else {
                let mut best = lo_buf;
                let mut lo = q_floor;
                let mut hi = Q_MAX - 1;
                while hi - lo > 2 {
                    let mid = lo + (hi - lo) / 2;
                    if let Some(mid_buf) = encode_jpeg_bytes(&rgb, mid)
                        && mid_buf.len() <= jpg_budget
                    {
                        best = mid_buf;
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                Some(best)
            }
        } else {
            None
        };

        if let Some(buf) = best_buf {
            let tag = wrap_img("jpeg", &buf);
            if tag.len() <= max_tag_bytes
                && let Some(decoded) = decode_chat_image(&buf, CHAT_THUMB_MAX_DIM, Some("jpg"))
            {
                return Ok((tag, std::sync::Arc::new(decoded)));
            }
        }
    }

    Err(format!(
        "Image exceeds server message limit ({max_tag_bytes} bytes) even after compression."
    ))
}

/// Encodes up to 4 images + optional text caption into a Mumble HTML payload guaranteed to fit
/// within `max_html_bytes`, returning the wire HTML and decoded preview `ChatImage` thumbnails.
pub fn encode_chat_images_html(
    images: &[Vec<u8>],
    caption_plain: &str,
    allow_html: bool,
    max_html_bytes: usize,
) -> Result<(String, Vec<std::sync::Arc<ChatImage>>), String> {
    if !allow_html {
        return Err("Server does not allow HTML or image messages.".to_owned());
    }
    if images.is_empty() {
        return Err("Image payload is empty.".to_owned());
    }
    let slice = &images[..images.len().min(4)];
    let effective_limit = if max_html_bytes == 0 {
        1_900_000
    } else {
        max_html_bytes.min(7 * 1024 * 1024)
    };

    let trimmed_cap = caption_plain.trim();
    let mut html = if trimmed_cap.is_empty() {
        String::new()
    } else {
        format!("{}<br/>", format_outgoing_text_html(trimmed_cap, true))
    };
    if html.len() >= effective_limit {
        return Err(format!(
            "Message caption exceeds server limit ({effective_limit} bytes)."
        ));
    }

    let mut remaining_bytes = effective_limit - html.len();
    let mut decoded_images = Vec::with_capacity(slice.len());

    for (idx, raw) in slice.iter().enumerate() {
        let sep_bytes = if idx > 0 { "<br/>".len() } else { 0 };
        let remaining_count = slice.len() - idx;
        let per_img_budget = remaining_bytes
            .saturating_sub(sep_bytes)
            / remaining_count;
        if per_img_budget < 128 {
            return Err(format!(
                "Images exceed server message limit ({effective_limit} bytes)."
            ));
        }
        let (tag, decoded) = encode_single_chat_img_tag(raw, per_img_budget)?;
        if idx > 0 {
            html.push_str("<br/>");
            remaining_bytes = remaining_bytes.saturating_sub(sep_bytes);
        }
        remaining_bytes = remaining_bytes.saturating_sub(tag.len());
        html.push_str(&tag);
        decoded_images.push(decoded);
    }

    Ok((html, decoded_images))
}

/// Encodes an arbitrary image + optional text caption into a Mumble `<img src="data:image/...;base64,..."/>` HTML payload
/// guaranteed to fit within `max_html_bytes`, returning the wire HTML and decoded preview `ChatImage`.
pub fn encode_chat_image_html(
    raw_bytes: &[u8],
    caption_plain: &str,
    allow_html: bool,
    max_html_bytes: usize,
) -> Result<(String, std::sync::Arc<ChatImage>), String> {
    if !allow_html {
        return Err("Server does not allow HTML or image messages.".to_owned());
    }
    let effective_limit = if max_html_bytes == 0 {
        1_900_000
    } else {
        max_html_bytes.min(7 * 1024 * 1024)
    };
    let trimmed_cap = caption_plain.trim();
    let mut html = if trimmed_cap.is_empty() {
        String::new()
    } else {
        format!("{}<br/>", format_outgoing_text_html(trimmed_cap, true))
    };
    let budget = effective_limit
        .checked_sub(html.len())
        .filter(|&b| b >= 128)
        .ok_or_else(|| {
            format!("Image exceeds server message limit ({effective_limit} bytes) even after compression.")
        })?;
    let (tag, decoded) = encode_single_chat_img_tag(raw_bytes, budget)?;
    html.push_str(&tag);
    Ok((html, decoded))
}

/// Converts a Windows `CF_DIB` clipboard payload into a self-contained BMP file buffer by prepending a `BITMAPFILEHEADER`.
pub fn dib_to_bmp_bytes(dib: &[u8]) -> Option<Vec<u8>> {
    if dib.len() < 12 {
        return None;
    }
    let bi_size = u32::from_le_bytes([dib[0], dib[1], dib[2], dib[3]]);
    if bi_size < 12 || (bi_size as usize) > dib.len() {
        return None;
    }

    let (palette_bytes, mask_bytes) = if bi_size >= 40 && dib.len() >= 40 {
        let bit_count = u16::from_le_bytes([dib[14], dib[15]]);
        let compression = u32::from_le_bytes([dib[16], dib[17], dib[18], dib[19]]);
        let clr_used = u32::from_le_bytes([dib[32], dib[33], dib[34], dib[35]]);
        let palette = if clr_used > 0 {
            clr_used.min(256).saturating_mul(4)
        } else if bit_count <= 8 {
            (1u32 << bit_count).saturating_mul(4)
        } else {
            0
        };
        let masks = if bi_size == 40 && compression == 3 {
            12u32
        } else {
            0
        };
        (palette, masks)
    } else if bi_size == 12 {
        let bit_count = u16::from_le_bytes([dib[10], dib[11]]);
        let palette = if bit_count <= 8 {
            (1u32 << bit_count).saturating_mul(3)
        } else {
            0
        };
        (palette, 0u32)
    } else {
        (0u32, 0u32)
    };

    let pixel_offset = 14u32.checked_add(bi_size)?.checked_add(palette_bytes)?.checked_add(mask_bytes)?;
    let total_size = u32::try_from(14usize.checked_add(dib.len())?).ok()?;
    if (pixel_offset as usize) > (total_size as usize) {
        return None;
    }

    let mut bmp = Vec::with_capacity(total_size as usize);
    bmp.extend_from_slice(b"BM");
    bmp.extend_from_slice(&total_size.to_le_bytes());
    bmp.extend_from_slice(&[0u8; 4]); // bfReserved1 + bfReserved2
    bmp.extend_from_slice(&pixel_offset.to_le_bytes());
    bmp.extend_from_slice(dib);
    Some(bmp)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RichBlockKind {
    Heading,
    Quote,
    Code,
    ListItem,
    OrderedListItem,
    TaskItem,
    Paragraph,
    Rule,
    Link,
    Image,
    MediaLink,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RichBlock {
    pub kind: RichBlockKind,
    pub text: String,
    pub inline_md: Option<String>,
    pub url: Option<String>,
    pub image_index: Option<usize>,
    pub heading_level: u8,
    pub list_index: u32,
    pub task_checked: bool,
    pub has_inline_link: bool,
}

const MAX_RICH_BLOCKS: usize = 120;

impl RichBlock {
    fn simple(kind: RichBlockKind, text: String) -> Self {
        Self {
            kind,
            text,
            inline_md: None,
            url: None,
            image_index: None,
            heading_level: 0,
            list_index: 0,
            task_checked: false,
            has_inline_link: false,
        }
    }
}

fn escape_styled_md_plain(s: &str, at_start: bool) -> String {
    let mut out = String::with_capacity(s.len());
    let mut first = at_start;
    for ch in s.chars() {
        if matches!(ch, '\\' | '*' | '~' | '`' | '[' | ']' | '<' | '>' | '_')
            || (first && matches!(ch, '#' | '-' | '+' | '='))
        {
            out.push('\\');
        }
        out.push(ch);
        if !ch.is_whitespace() {
            first = false;
        }
    }
    out
}

fn escape_styled_link_label(label: &str) -> String {
    let mut out = String::with_capacity(label.len());
    for ch in label.chars() {
        if matches!(ch, '\\' | '*' | '~' | '`' | '[' | ']' | '<' | '>' | '_') {
            out.push('\\');
        }
        out.push(ch);
    }
    out
}

fn escape_styled_link_url(url: &str) -> String {
    let mut out = String::with_capacity(url.len());
    for ch in url.chars() {
        match ch {
            '(' => out.push_str("%28"),
            ')' => out.push_str("%29"),
            ' ' => out.push_str("%20"),
            _ => out.push(ch),
        }
    }
    out
}

fn strip_task_prefix(s: &str) -> Option<(bool, &str)> {
    if let Some(rest) = s.strip_prefix("[ ] ").or_else(|| s.strip_prefix("☐ ")) {
        Some((false, rest))
    } else if let Some(rest) = s
        .strip_prefix("[x] ")
        .or_else(|| s.strip_prefix("[X] "))
        .or_else(|| s.strip_prefix("☑ "))
    {
        Some((true, rest))
    } else {
        None
    }
}

fn find_closing_underline_tag(s: &str) -> Option<(usize, usize)> {
    let lower = s.to_ascii_lowercase();
    let idx = lower.find("</u>")?;
    Some((idx, idx + 4))
}

fn convert_md_inline_for_display(
    raw: &str,
    emitted_urls: &mut std::collections::HashSet<String>,
    at_start: bool,
) -> (String, String, bool) {
    let mut plain = String::with_capacity(raw.len());
    let mut md = String::with_capacity(raw.len() + 16);
    let mut has_inline_link = false;
    let mut i = 0usize;
    let bytes = raw.as_bytes();
    let mut start_flag = at_start;

    while i < raw.len() {
        // Inline code: `...`
        if bytes[i] == b'`'
            && let Some(rel_end) = raw[i + 1..].find('`')
            && rel_end > 0
        {
            let code = &raw[i + 1..i + 1 + rel_end];
            plain.push_str(code);
            md.push('`');
            md.push_str(code);
            md.push('`');
            i += rel_end + 2;
            start_flag = false;
            continue;
        }
        // Embedded/remote markdown image token inline — keep alt text only
        if raw[i..].starts_with("![")
            && let Some(close_bracket_rel) = raw[i + 2..].find("](")
        {
            let alt_start = i + 2;
            let alt_end = alt_start + close_bracket_rel;
            let src_start = alt_end + 2;
            if let Some(close_paren_rel) = raw[src_start..].find(')') {
                let alt = raw[alt_start..alt_end].trim();
                let src = raw[src_start..src_start + close_paren_rel].trim();
                if is_supported_image_src(src) {
                    if !alt.is_empty() {
                        plain.push_str(alt);
                        md.push_str(&escape_styled_md_plain(alt, start_flag));
                        start_flag = false;
                    }
                    i = src_start + close_paren_rel + 1;
                    continue;
                }
            }
        }
        // Markdown link: [label](url)
        if bytes[i] == b'['
            && let Some(close_bracket_rel) = raw[i + 1..].find("](")
        {
            let label_start = i + 1;
            let label_end = label_start + close_bracket_rel;
            let url_start = label_end + 2;
            if let Some(close_paren_rel) = raw[url_start..].find(')') {
                let raw_label = raw[label_start..label_end].trim();
                let raw_url = raw[url_start..url_start + close_paren_rel].trim();
                if is_supported_link_url(raw_url) {
                    let display = if raw_label.is_empty() {
                        raw_url
                    } else {
                        raw_label
                    };
                    plain.push_str(display);
                    md.push('[');
                    md.push_str(&escape_styled_link_label(display));
                    md.push_str("](");
                    md.push_str(&escape_styled_link_url(raw_url));
                    md.push(')');
                    emitted_urls.insert(raw_url.to_ascii_lowercase());
                    has_inline_link = true;
                    i = url_start + close_paren_rel + 1;
                    start_flag = false;
                    continue;
                }
            }
        }
        // Safe underline: <u>...</u>
        if bytes[i] == b'<'
            && raw.len() - i >= 7
            && bytes[i..i + 3].eq_ignore_ascii_case(b"<u>")
            && let Some((close_rel, end_rel)) = find_closing_underline_tag(&raw[i + 3..])
        {
            let inner = &raw[i + 3..i + 3 + close_rel];
            let (ip, im, il) = convert_md_inline_for_display(inner, emitted_urls, false);
            plain.push_str(&ip);
            md.push_str("<u>");
            md.push_str(&im);
            md.push_str("</u>");
            has_inline_link |= il;
            i += 3 + end_rel;
            start_flag = false;
            continue;
        }
        // Strikethrough: ~~...~~
        if raw[i..].starts_with("~~")
            && let Some(rel_end) = raw[i + 2..].find("~~")
            && rel_end > 0
        {
            let inner = &raw[i + 2..i + 2 + rel_end];
            let (ip, im, il) = convert_md_inline_for_display(inner, emitted_urls, false);
            plain.push_str(&ip);
            md.push_str("~~");
            md.push_str(&im);
            md.push_str("~~");
            has_inline_link |= il;
            i += rel_end + 4;
            start_flag = false;
            continue;
        }
        // Bold: **...**
        if raw[i..].starts_with("**")
            && let Some(rel_end) = raw[i + 2..].find("**")
            && rel_end > 0
        {
            let inner = &raw[i + 2..i + 2 + rel_end];
            let (ip, im, il) = convert_md_inline_for_display(inner, emitted_urls, false);
            plain.push_str(&ip);
            md.push_str("**");
            md.push_str(&im);
            md.push_str("**");
            has_inline_link |= il;
            i += rel_end + 4;
            start_flag = false;
            continue;
        }
        // Italic: *...*
        if bytes[i] == b'*'
            && !raw[i + 1..].starts_with(' ')
            && let Some(rel_end) = raw[i + 1..].find('*')
            && rel_end > 0
            && !raw[i + 1..i + 1 + rel_end].ends_with(' ')
        {
            let inner = &raw[i + 1..i + 1 + rel_end];
            let (ip, im, il) = convert_md_inline_for_display(inner, emitted_urls, false);
            plain.push_str(&ip);
            md.push('*');
            md.push_str(&im);
            md.push('*');
            has_inline_link |= il;
            i += rel_end + 2;
            start_flag = false;
            continue;
        }
        // Bare URL auto-link
        let rest_lower = raw[i..].to_ascii_lowercase();
        let at_scheme = rest_lower.starts_with("https://")
            || rest_lower.starts_with("http://")
            || rest_lower.starts_with("mumble://");
        let prev_is_alnum = i > 0
            && raw[..i]
                .chars()
                .next_back()
                .is_some_and(|c| c.is_ascii_alphanumeric());
        if at_scheme && !prev_is_alnum {
            let raw_end = raw[i..]
                .char_indices()
                .find(|&(_, c)| is_bare_url_stop(c))
                .map_or(raw.len(), |(r, _)| i + r);
            let slice = &raw[i..raw_end];
            let trimmed_len = slice
                .char_indices()
                .rev()
                .find(|&(_, c)| !matches!(c, '.' | ',' | '!' | '?' | ':' | ';' | ')' | ']'))
                .map_or(0, |(r, c)| r + c.len_utf8());
            let core = &slice[..trimmed_len];
            let trail = &slice[trimmed_len..];
            if is_supported_link_url(core) {
                plain.push_str(core);
                md.push('[');
                md.push_str(&escape_styled_link_label(core));
                md.push_str("](");
                md.push_str(&escape_styled_link_url(core));
                md.push(')');
                emitted_urls.insert(core.to_ascii_lowercase());
                has_inline_link = true;
                if !trail.is_empty() {
                    plain.push_str(trail);
                    md.push_str(&escape_styled_md_plain(trail, false));
                }
                i = raw_end;
                start_flag = false;
                continue;
            }
        }
        let Some(ch) = raw[i..].chars().next() else {
            break;
        };
        plain.push(ch);
        if matches!(ch, '\\' | '*' | '~' | '`' | '[' | ']' | '<' | '>' | '_')
            || (start_flag && matches!(ch, '#' | '-' | '+' | '='))
        {
            md.push('\\');
        }
        md.push(ch);
        if !ch.is_whitespace() {
            start_flag = false;
        }
        i += ch.len_utf8();
    }
    (plain, md, has_inline_link)
}

fn parse_standalone_md_link(trimmed: &str) -> Option<(String, String)> {
    if trimmed.starts_with('[')
        && !trimmed.starts_with("![")
        && let Some(mid_rel) = trimmed[1..].find("](")
        && trimmed.ends_with(')')
    {
        let mid_idx = 1 + mid_rel;
        let label = trimmed[1..mid_idx].trim();
        let url = trimmed[mid_idx + 2..trimmed.len() - 1].trim();
        if !url.is_empty() && !url.contains(')') && is_supported_link_url(url) {
            let text = if label.is_empty() {
                url.to_owned()
            } else {
                label.to_owned()
            };
            return Some((text, url.to_owned()));
        }
    }
    let lower = trimmed.to_ascii_lowercase();
    if (lower.starts_with("https://")
        || lower.starts_with("http://")
        || lower.starts_with("mumble://"))
        && !trimmed.chars().any(char::is_whitespace)
        && is_supported_link_url(trimmed)
    {
        return Some((trimmed.to_owned(), trimmed.to_owned()));
    }
    None
}

fn find_html_tag_end(rest: &str) -> Option<usize> {
    let first = rest.as_bytes().first().copied()?;
    if !(first.is_ascii_alphabetic() || first == b'/' || first == b'!') {
        return None;
    }
    let mut quote: Option<u8> = None;
    for (idx, b) in rest.bytes().enumerate() {
        match quote {
            Some(q) => {
                if b == q {
                    quote = None;
                }
            }
            None => match b {
                b'"' | b'\'' => quote = Some(b),
                b'<' => return None,
                b'>' => return Some(idx),
                _ => {}
            },
        }
    }
    None
}

fn html_tag_is(tag_lower: &str, name: &str) -> bool {
    tag_lower == name
        || tag_lower
            .strip_prefix(name)
            .is_some_and(|r| r.starts_with(char::is_whitespace) || r.starts_with('/'))
}

fn push_bare_links_for_text(
    text: &str,
    out: &mut Vec<RichBlock>,
    already_emitted: &mut std::collections::HashSet<String>,
) {
    let lower = text.to_ascii_lowercase();
    let mut cursor = 0usize;
    while cursor < text.len() && out.len() < MAX_RICH_BLOCKS {
        let rest_lower = &lower[cursor..];
        let Some(rel) = ["https://", "http://", "mumble://"]
            .iter()
            .filter_map(|s| rest_lower.find(s))
            .min()
        else {
            break;
        };
        let url_start = cursor + rel;
        let prev_is_alnum = url_start > cursor
            && text[..url_start]
                .chars()
                .next_back()
                .is_some_and(|c| c.is_ascii_alphanumeric());
        if prev_is_alnum {
            cursor = url_start + 1;
            continue;
        }
        let raw_end = text[url_start..]
            .char_indices()
            .find(|&(_, c)| is_bare_url_stop(c))
            .map_or(text.len(), |(r, _)| url_start + r);
        let slice = &text[url_start..raw_end];
        let trimmed_len = slice
            .char_indices()
            .rev()
            .find(|&(_, c)| !matches!(c, '.' | ',' | '!' | '?' | ':' | ';' | ')' | ']'))
            .map_or(0, |(r, c)| r + c.len_utf8());
        let url = &slice[..trimmed_len];
        if is_supported_link_url(url) && already_emitted.insert(url.to_ascii_lowercase()) {
            let mut blk = RichBlock::simple(RichBlockKind::Link, url.to_owned());
            blk.url = Some(url.to_owned());
            out.push(blk);
        }
        cursor = raw_end.max(url_start + 1);
    }
}

fn parse_markdown_plain_into(
    input: &str,
    out: &mut Vec<RichBlock>,
    already_emitted: &mut std::collections::HashSet<String>,
) {
    let mut in_fence = false;
    let mut code_lines: Vec<&str> = Vec::new();
    for raw_line in input.lines() {
        if out.len() >= MAX_RICH_BLOCKS {
            break;
        }
        let line = raw_line.trim_end_matches('\r');
        let trimmed = line.trim();
        if trimmed.starts_with("```") {
            if in_fence {
                if !code_lines.is_empty() {
                    out.push(RichBlock::simple(RichBlockKind::Code, code_lines.join("\n")));
                    code_lines.clear();
                }
                in_fence = false;
            } else {
                in_fence = true;
            }
            continue;
        }
        if in_fence {
            code_lines.push(line);
            continue;
        }
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.len() >= 3
            && (trimmed.chars().all(|c| c == '-' || c == ' ')
                || trimmed.chars().all(|c| c == '*' || c == ' ')
                || trimmed.chars().all(|c| c == '_' || c == ' '))
            && trimmed.chars().filter(|c| !c.is_whitespace()).count() >= 3
        {
            out.push(RichBlock::simple(RichBlockKind::Rule, String::new()));
            continue;
        }
        let hash_count = trimmed.bytes().take_while(|&b| b == b'#').count();
        if (1..=6).contains(&hash_count) && trimmed.as_bytes().get(hash_count) == Some(&b' ') {
            let body = trimmed[hash_count + 1..].trim();
            if !body.is_empty() {
                let (plain, md, has_inline_link) =
                    convert_md_inline_for_display(body, already_emitted, true);
                let mut blk = RichBlock::simple(RichBlockKind::Heading, plain);
                blk.inline_md = Some(md);
                blk.heading_level = hash_count as u8;
                blk.has_inline_link = has_inline_link;
                out.push(blk);
                continue;
            }
        }
        if let Some(q) = trimmed.strip_prefix("> ").or_else(|| (trimmed == ">").then_some("")) {
            let qt = q.trim();
            if !qt.is_empty() {
                let (plain, md, has_inline_link) =
                    convert_md_inline_for_display(qt, already_emitted, true);
                let mut blk = RichBlock::simple(RichBlockKind::Quote, plain);
                blk.inline_md = Some(md);
                blk.has_inline_link = has_inline_link;
                out.push(blk);
                continue;
            }
        }
        if let Some(item) = trimmed
            .strip_prefix("- ")
            .or_else(|| trimmed.strip_prefix("* "))
        {
            let it = item.trim();
            if !it.is_empty() {
                if let Some((checked, task_body)) = strip_task_prefix(it) {
                    let (plain, md, has_inline_link) =
                        convert_md_inline_for_display(task_body.trim(), already_emitted, true);
                    let mut blk = RichBlock::simple(RichBlockKind::TaskItem, plain);
                    blk.inline_md = Some(md);
                    blk.task_checked = checked;
                    blk.has_inline_link = has_inline_link;
                    out.push(blk);
                    continue;
                }
                if let Some((label, url)) = parse_standalone_md_link(it)
                    && already_emitted.insert(url.to_ascii_lowercase())
                {
                    let mut blk = RichBlock::simple(RichBlockKind::Link, label);
                    blk.url = Some(url);
                    out.push(blk);
                    continue;
                }
                let (plain, md, has_inline_link) =
                    convert_md_inline_for_display(it, already_emitted, true);
                let mut blk = RichBlock::simple(RichBlockKind::ListItem, plain);
                blk.inline_md = Some(md);
                blk.has_inline_link = has_inline_link;
                out.push(blk);
                continue;
            }
        }
        let digits = trimmed.bytes().take_while(|b| b.is_ascii_digit()).count();
        if digits > 0 && digits <= 4 && trimmed[digits..].starts_with(". ") {
            let num = trimmed[..digits].parse::<u32>().unwrap_or(1);
            let it = trimmed[digits + 2..].trim();
            if !it.is_empty() {
                let (plain, md, has_inline_link) =
                    convert_md_inline_for_display(it, already_emitted, true);
                let mut blk = RichBlock::simple(RichBlockKind::OrderedListItem, plain);
                blk.inline_md = Some(md);
                blk.list_index = num;
                blk.has_inline_link = has_inline_link;
                out.push(blk);
                continue;
            }
        }
        if trimmed.starts_with("![")
            && let Some(mid_rel) = trimmed[2..].find("](")
            && trimmed.ends_with(')')
        {
            let mid_idx = 2 + mid_rel;
            let url_start = mid_idx + 2;
            let url_end = trimmed.len() - 1;
            let url = trimmed[url_start..url_end].trim();
            if url_end > url_start && !url.contains(')') && is_supported_link_url(url) {
                let url_lower = url.to_ascii_lowercase();
                if url_lower.starts_with("http://") || url_lower.starts_with("https://") {
                    let alt = trimmed[2..mid_idx].trim();
                    if already_emitted.insert(url_lower) {
                        let label = if alt.is_empty() {
                            format!("[IMG] {url}")
                        } else {
                            format!("[IMG] {alt}")
                        };
                        let mut blk = RichBlock::simple(RichBlockKind::MediaLink, label);
                        blk.url = Some(url.to_owned());
                        out.push(blk);
                    }
                    continue;
                }
            }
        }
        if let Some((label, url)) = parse_standalone_md_link(trimmed) {
            if already_emitted.insert(url.to_ascii_lowercase()) {
                let mut blk = RichBlock::simple(RichBlockKind::Link, label);
                blk.url = Some(url);
                out.push(blk);
            }
            continue;
        }
        let (plain, md, has_inline_link) =
            convert_md_inline_for_display(trimmed, already_emitted, true);
        let mut blk = RichBlock::simple(RichBlockKind::Paragraph, plain);
        blk.inline_md = Some(md);
        blk.has_inline_link = has_inline_link;
        out.push(blk);
    }
    if in_fence && !code_lines.is_empty() && out.len() < MAX_RICH_BLOCKS {
        out.push(RichBlock::simple(RichBlockKind::Code, code_lines.join("\n")));
    }
}

struct HtmlBlockState {
    text_buf: String,
    md_buf: String,
    heading_level: u8,
    in_quote: bool,
    in_pre: bool,
    in_li: bool,
    li_order: u32,
    link_count: u32,
    has_nonlink_text: bool,
    last_link: Option<(String, String)>,
}

impl HtmlBlockState {
    fn new() -> Self {
        Self {
            text_buf: String::new(),
            md_buf: String::new(),
            heading_level: 0,
            in_quote: false,
            in_pre: false,
            in_li: false,
            li_order: 0,
            link_count: 0,
            has_nonlink_text: false,
            last_link: None,
        }
    }

    fn push_raw_text(&mut self, raw: &str) {
        let decoded = unescape_basic_html_entities(raw);
        if self.in_pre {
            self.text_buf.push_str(&decoded);
            return;
        }
        if decoded.chars().any(|c| !c.is_whitespace()) {
            self.has_nonlink_text = true;
        }
        let at_start = self.md_buf.is_empty();
        self.text_buf.push_str(&decoded);
        self.md_buf.push_str(&escape_styled_md_plain(&decoded, at_start));
    }

    fn flush(
        &mut self,
        out: &mut Vec<RichBlock>,
        emitted_urls: &mut std::collections::HashSet<String>,
    ) {
        if out.len() >= MAX_RICH_BLOCKS {
            self.text_buf.clear();
            self.md_buf.clear();
            self.link_count = 0;
            self.has_nonlink_text = false;
            self.last_link = None;
            return;
        }
        let text_raw = std::mem::take(&mut self.text_buf);
        let md_raw = std::mem::take(&mut self.md_buf);
        let link_count = std::mem::take(&mut self.link_count);
        let has_nonlink_text = std::mem::take(&mut self.has_nonlink_text);
        let last_link = self.last_link.take();

        let trimmed = if self.in_pre {
            text_raw.trim_matches('\n').to_owned()
        } else {
            text_raw.trim().to_owned()
        };
        if trimmed.is_empty() {
            return;
        }

        // Standalone link (entire paragraph or list item contains only one link)
        if !self.in_pre
            && self.heading_level == 0
            && !self.in_quote
            && link_count == 1
            && !has_nonlink_text
            && let Some((url, label)) = last_link
        {
            let clean_label = label.trim();
            let mut blk = RichBlock::simple(
                RichBlockKind::Link,
                if clean_label.is_empty() {
                    url.clone()
                } else {
                    clean_label.to_owned()
                },
            );
            blk.url = Some(url);
            out.push(blk);
            return;
        }

        if !self.in_pre && self.heading_level == 0 && !self.in_quote && !self.in_li && link_count == 0
        {
            let first_line = trimmed.lines().next().unwrap_or("");
            if first_line.starts_with('#')
                || first_line.starts_with("> ")
                || first_line.starts_with("- ")
                || first_line.starts_with("* ")
                || first_line.starts_with("```")
            {
                parse_markdown_plain_into(&trimmed, out, emitted_urls);
                return;
            }
        }

        if self.in_pre {
            out.push(RichBlock::simple(RichBlockKind::Code, trimmed));
            return;
        }

        let mut md_trimmed = md_raw.trim().to_owned();
        if self.in_li {
            if let Some((checked, task_text)) = strip_task_prefix(&trimmed) {
                let md_body = strip_task_prefix(&md_trimmed)
                    .map_or_else(|| escape_styled_md_plain(task_text, true), |(_, rest)| rest.to_owned());
                let mut blk = RichBlock::simple(RichBlockKind::TaskItem, task_text.trim().to_owned());
                blk.inline_md = Some(md_body.trim().to_owned());
                blk.task_checked = checked;
                blk.has_inline_link = link_count > 0;
                out.push(blk);
                return;
            }
            if self.li_order > 0 {
                let mut blk = RichBlock::simple(RichBlockKind::OrderedListItem, trimmed.clone());
                blk.inline_md = Some(md_trimmed);
                blk.list_index = self.li_order;
                blk.has_inline_link = link_count > 0;
                out.push(blk);
                return;
            }
        }

        // Convert bare URLs inside plain HTML text nodes when no explicit <a> tag was present.
        let mut has_inline_link = link_count > 0;
        if link_count == 0 {
            let lower = trimmed.to_ascii_lowercase();
            if lower.contains("https://") || lower.contains("http://") || lower.contains("mumble://")
            {
                if let Some((label, url)) = parse_standalone_md_link(&trimmed)
                    && emitted_urls.insert(url.to_ascii_lowercase())
                {
                    let mut blk = RichBlock::simple(RichBlockKind::Link, label);
                    blk.url = Some(url);
                    out.push(blk);
                    return;
                }
                let mut out_md = String::new();
                let mut cursor = 0usize;
                let mut found_bare = false;
                while cursor < trimmed.len() {
                    let rest_lower = &lower[cursor..];
                    let Some(rel) = ["https://", "http://", "mumble://"]
                        .iter()
                        .filter_map(|s| rest_lower.find(s))
                        .min()
                    else {
                        out_md.push_str(&escape_styled_md_plain(&trimmed[cursor..], cursor == 0));
                        break;
                    };
                    let url_start = cursor + rel;
                    let prev_is_alnum = url_start > cursor
                        && trimmed[..url_start]
                            .chars()
                            .next_back()
                            .is_some_and(|c| c.is_ascii_alphanumeric());
                    if prev_is_alnum {
                        out_md.push_str(&escape_styled_md_plain(&trimmed[cursor..url_start + 1], cursor == 0));
                        cursor = url_start + 1;
                        continue;
                    }
                    let raw_end = trimmed[url_start..]
                        .char_indices()
                        .find(|&(_, c)| is_bare_url_stop(c))
                        .map_or(trimmed.len(), |(r, _)| url_start + r);
                    let slice = &trimmed[url_start..raw_end];
                    let trimmed_len = slice
                        .char_indices()
                        .rev()
                        .find(|&(_, c)| !matches!(c, '.' | ',' | '!' | '?' | ':' | ';' | ')' | ']'))
                        .map_or(0, |(r, c)| r + c.len_utf8());
                    let core = &slice[..trimmed_len];
                    let trail = &slice[trimmed_len..];
                    out_md.push_str(&escape_styled_md_plain(&trimmed[cursor..url_start], cursor == 0));
                    if is_supported_link_url(core) {
                        out_md.push('[');
                        out_md.push_str(&escape_styled_link_label(core));
                        out_md.push_str("](");
                        out_md.push_str(&escape_styled_link_url(core));
                        out_md.push(')');
                        emitted_urls.insert(core.to_ascii_lowercase());
                        found_bare = true;
                        has_inline_link = true;
                    } else {
                        out_md.push_str(&escape_styled_md_plain(core, false));
                    }
                    if !trail.is_empty() {
                        out_md.push_str(&escape_styled_md_plain(trail, false));
                    }
                    cursor = raw_end.max(url_start + 1);
                }
                if found_bare && !md_raw.contains("**") && !md_raw.contains('*') && !md_raw.contains('`') && !md_raw.contains("~~") && !md_raw.contains("<u>") {
                    md_trimmed = out_md;
                } else if found_bare {
                    push_bare_links_for_text(&trimmed, out, emitted_urls);
                }
            }
        }

        let kind = if self.heading_level > 0 {
            RichBlockKind::Heading
        } else if self.in_quote {
            RichBlockKind::Quote
        } else if self.in_li {
            RichBlockKind::ListItem
        } else {
            RichBlockKind::Paragraph
        };
        let mut blk = RichBlock::simple(kind, trimmed);
        blk.inline_md = Some(md_trimmed);
        blk.heading_level = self.heading_level;
        blk.has_inline_link = has_inline_link;
        out.push(blk);
    }
}

/// Parses Mumble HTML (or plain Markdown-like notes) into ordered display blocks
/// suitable for both the hover preview card and the full detail modal.
pub fn parse_rich_markdown_blocks(
    html: &str,
    local_note: Option<&str>,
    image_count: usize,
) -> Vec<RichBlock> {
    let mut out = Vec::new();
    let mut emitted_urls = std::collections::HashSet::new();
    let mut next_img_idx = 0usize;

    let input = html.trim();
    let looks_like_html = input.contains('<') && input.contains('>');
    if !input.is_empty() && !looks_like_html {
        parse_markdown_plain_into(input, &mut out, &mut emitted_urls);
    } else if !input.is_empty() {
        let mut st = HtmlBlockState::new();
        let mut skip_block: Option<&'static str> = None;
        let mut list_stack: Vec<Option<u32>> = Vec::new();
        let mut active_link: Option<(String, String)> = None;

        let mut i = 0usize;
        while i < input.len() && out.len() < MAX_RICH_BLOCKS {
            if let Some(rel_lt) = input[i..].find('<') {
                if skip_block.is_none() && rel_lt > 0 {
                    let chunk = &input[i..i + rel_lt];
                    if let Some((_, ref mut label)) = active_link {
                        label.push_str(&unescape_basic_html_entities(chunk));
                    } else {
                        st.push_raw_text(chunk);
                    }
                }
                let lt_idx = i + rel_lt;
                let after_lt = &input[lt_idx + 1..];
                if let Some(end_rel) = find_html_tag_end(after_lt) {
                    let tag_raw = &after_lt[..end_rel];
                    let tag_orig = &input[lt_idx..=lt_idx + 1 + end_rel];
                    let t = tag_raw.trim().to_ascii_lowercase();
                    let tag_orig_lower = tag_orig.to_ascii_lowercase();
                    i = lt_idx + 1 + end_rel + 1;

                    if let Some(end_tag) = skip_block {
                        if html_tag_is(&t, end_tag) {
                            skip_block = None;
                        }
                        continue;
                    }

                    if html_tag_is(&t, "style") && !t.ends_with('/') {
                        st.flush(&mut out, &mut emitted_urls);
                        skip_block = Some("/style");
                    } else if html_tag_is(&t, "script") && !t.ends_with('/') {
                        st.flush(&mut out, &mut emitted_urls);
                        skip_block = Some("/script");
                    } else if let Some(lvl) = ["h1", "h2", "h3", "h4", "h5", "h6"]
                        .iter()
                        .position(|h| html_tag_is(&t, h))
                    {
                        st.flush(&mut out, &mut emitted_urls);
                        st.heading_level = (lvl + 1) as u8;
                    } else if ["/h1", "/h2", "/h3", "/h4", "/h5", "/h6"]
                        .iter()
                        .any(|h| html_tag_is(&t, h))
                    {
                        st.flush(&mut out, &mut emitted_urls);
                        st.heading_level = 0;
                    } else if html_tag_is(&t, "blockquote") {
                        st.flush(&mut out, &mut emitted_urls);
                        st.in_quote = true;
                    } else if html_tag_is(&t, "/blockquote") {
                        st.flush(&mut out, &mut emitted_urls);
                        st.in_quote = false;
                    } else if html_tag_is(&t, "pre") {
                        st.flush(&mut out, &mut emitted_urls);
                        st.in_pre = true;
                    } else if html_tag_is(&t, "/pre") {
                        st.flush(&mut out, &mut emitted_urls);
                        st.in_pre = false;
                    } else if html_tag_is(&t, "ul") {
                        st.flush(&mut out, &mut emitted_urls);
                        list_stack.push(None);
                    } else if html_tag_is(&t, "/ul") {
                        st.flush(&mut out, &mut emitted_urls);
                        list_stack.pop();
                    } else if html_tag_is(&t, "ol") {
                        st.flush(&mut out, &mut emitted_urls);
                        list_stack.push(Some(1));
                    } else if html_tag_is(&t, "/ol") {
                        st.flush(&mut out, &mut emitted_urls);
                        list_stack.pop();
                    } else if html_tag_is(&t, "li") {
                        st.flush(&mut out, &mut emitted_urls);
                        st.in_li = true;
                        st.li_order = match list_stack.last_mut() {
                            Some(Some(n)) => {
                                let cur = *n;
                                *n += 1;
                                cur
                            }
                            _ => 0,
                        };
                    } else if html_tag_is(&t, "/li") {
                        st.flush(&mut out, &mut emitted_urls);
                        st.in_li = false;
                        st.li_order = 0;
                    } else if html_tag_is(&t, "hr") {
                        st.flush(&mut out, &mut emitted_urls);
                        if out.len() < MAX_RICH_BLOCKS {
                            out.push(RichBlock::simple(RichBlockKind::Rule, String::new()));
                        }
                    } else if html_tag_is(&t, "br") {
                        if st.in_pre {
                            st.text_buf.push('\n');
                        } else {
                            st.flush(&mut out, &mut emitted_urls);
                        }
                    } else if html_tag_is(&t, "p")
                        || html_tag_is(&t, "/p")
                        || html_tag_is(&t, "div")
                        || html_tag_is(&t, "/div")
                    {
                        st.flush(&mut out, &mut emitted_urls);
                    } else if (html_tag_is(&t, "b")
                        || html_tag_is(&t, "/b")
                        || html_tag_is(&t, "strong")
                        || html_tag_is(&t, "/strong"))
                        && !st.in_pre
                        && active_link.is_none()
                    {
                        st.md_buf.push_str("**");
                    } else if (html_tag_is(&t, "i")
                        || html_tag_is(&t, "/i")
                        || html_tag_is(&t, "em")
                        || html_tag_is(&t, "/em"))
                        && !st.in_pre
                        && active_link.is_none()
                    {
                        st.md_buf.push('*');
                    } else if (html_tag_is(&t, "del")
                        || html_tag_is(&t, "/del")
                        || html_tag_is(&t, "s")
                        || html_tag_is(&t, "/s")
                        || html_tag_is(&t, "strike")
                        || html_tag_is(&t, "/strike"))
                        && !st.in_pre
                        && active_link.is_none()
                    {
                        st.md_buf.push_str("~~");
                    } else if html_tag_is(&t, "u") && !st.in_pre && active_link.is_none() {
                        st.md_buf.push_str("<u>");
                    } else if html_tag_is(&t, "/u") && !st.in_pre && active_link.is_none() {
                        st.md_buf.push_str("</u>");
                    } else if (html_tag_is(&t, "code") || html_tag_is(&t, "/code"))
                        && !st.in_pre
                        && active_link.is_none()
                    {
                        st.md_buf.push('`');
                    } else if html_tag_is(&t, "a") {
                        if let Some(url) = extract_tag_attr(tag_orig, &tag_orig_lower, "href")
                            && is_supported_link_url(&url)
                        {
                            active_link = Some((url, String::new()));
                        }
                    } else if html_tag_is(&t, "/a") {
                        if let Some((url, label)) = active_link.take()
                            && emitted_urls.insert(url.to_ascii_lowercase())
                        {
                            let clean_label = label.trim();
                            let display = if clean_label.is_empty() {
                                url.clone()
                            } else {
                                clean_label.to_owned()
                            };
                            st.text_buf.push_str(&display);
                            st.md_buf.push('[');
                            st.md_buf.push_str(&escape_styled_link_label(&display));
                            st.md_buf.push_str("](");
                            st.md_buf.push_str(&escape_styled_link_url(&url));
                            st.md_buf.push(')');
                            st.link_count += 1;
                            st.last_link = Some((url, display));
                        }
                    } else if html_tag_is(&t, "img") {
                        st.flush(&mut out, &mut emitted_urls);
                        if let Some(src) = extract_tag_attr(tag_orig, &tag_orig_lower, "src") {
                            let src_lower = src.to_ascii_lowercase();
                            if src_lower.starts_with("data:image/") {
                                if next_img_idx < image_count && out.len() < MAX_RICH_BLOCKS {
                                    let alt = extract_tag_attr(tag_orig, &tag_orig_lower, "alt")
                                        .unwrap_or_default();
                                    let mut blk = RichBlock::simple(RichBlockKind::Image, alt);
                                    blk.image_index = Some(next_img_idx);
                                    out.push(blk);
                                }
                                next_img_idx += 1;
                            } else if ((src_lower.starts_with("http://") && src.len() > 7)
                                || (src_lower.starts_with("https://") && src.len() > 8))
                                && out.len() < MAX_RICH_BLOCKS
                                && emitted_urls.insert(src_lower)
                            {
                                let alt = extract_tag_attr(tag_orig, &tag_orig_lower, "alt")
                                    .unwrap_or_default();
                                let label = if alt.is_empty() {
                                    format!("[IMG] {src}")
                                } else {
                                    format!("[IMG] {alt}")
                                };
                                let mut blk = RichBlock::simple(RichBlockKind::MediaLink, label);
                                blk.url = Some(src);
                                out.push(blk);
                            }
                        }
                    } else if html_tag_is(&t, "video")
                        || html_tag_is(&t, "audio")
                        || html_tag_is(&t, "source")
                    {
                        st.flush(&mut out, &mut emitted_urls);
                        if let Some(src) = extract_tag_attr(tag_orig, &tag_orig_lower, "src") {
                            let src_lower = src.to_ascii_lowercase();
                            if ((src_lower.starts_with("http://") && src.len() > 7)
                                || (src_lower.starts_with("https://") && src.len() > 8))
                                && out.len() < MAX_RICH_BLOCKS
                                && emitted_urls.insert(src_lower)
                            {
                                let mut blk = RichBlock::simple(
                                    RichBlockKind::MediaLink,
                                    format!("[Media] {src}"),
                                );
                                blk.url = Some(src);
                                out.push(blk);
                            }
                        }
                    }
                } else {
                    if skip_block.is_none() {
                        if let Some((_, ref mut label)) = active_link {
                            label.push('<');
                        } else {
                            st.push_raw_text("<");
                        }
                    }
                    i = lt_idx + 1;
                }
            } else {
                if skip_block.is_none() {
                    if let Some((_, ref mut label)) = active_link {
                        label.push_str(&unescape_basic_html_entities(&input[i..]));
                    } else {
                        st.push_raw_text(&input[i..]);
                    }
                }
                break;
            }
        }
        if let Some((url, label)) = active_link.take()
            && emitted_urls.insert(url.to_ascii_lowercase())
        {
            let clean_label = label.trim();
            let display = if clean_label.is_empty() {
                url.clone()
            } else {
                clean_label.to_owned()
            };
            st.text_buf.push_str(&display);
            st.md_buf.push('[');
            st.md_buf.push_str(&escape_styled_link_label(&display));
            st.md_buf.push_str("](");
            st.md_buf.push_str(&escape_styled_link_url(&url));
            st.md_buf.push(')');
            st.link_count += 1;
            st.last_link = Some((url, display));
        }
        st.flush(&mut out, &mut emitted_urls);
    }

    while next_img_idx < image_count && out.len() < MAX_RICH_BLOCKS {
        let mut blk = RichBlock::simple(RichBlockKind::Image, String::new());
        blk.image_index = Some(next_img_idx);
        out.push(blk);
        next_img_idx += 1;
    }

    if let Some(note) = local_note.map(str::trim).filter(|s| !s.is_empty()) {
        if !out.is_empty() && out.len() < MAX_RICH_BLOCKS {
            out.push(RichBlock::simple(RichBlockKind::Rule, String::new()));
        }
        parse_markdown_plain_into(note, &mut out, &mut emitted_urls);
    }

    out
}

/// Returns true if an HTML snippet contains embedded media, tables, inline styles, or styled spans
/// that would lose fidelity if converted into plain Markdown for editing.
pub fn html_has_complex_markup(html: &str) -> bool {
    let lower = html.to_ascii_lowercase();
    lower.contains("<img")
        || lower.contains("<table")
        || lower.contains("style=")
        || lower.contains("<font")
        || lower.contains("<span")
        || lower.contains("<iframe")
        || lower.contains("<div ")
}

/// Returns true if tokenized editor HTML contains layout/style markup that should stay in raw HTML mode.
/// Unlike [`html_has_complex_markup`], `<img src="rustle-img:N"/>` and remote `<img>` tags are allowed
/// in Markdown mode because the editor converts them cleanly to `![alt](src)`.
pub fn html_has_complex_markup_for_editor(tokenized_html: &str) -> bool {
    let lower = tokenized_html.to_ascii_lowercase();
    lower.contains("<table")
        || lower.contains("style=")
        || lower.contains("<font")
        || lower.contains("<span")
        || lower.contains("<iframe")
        || lower.contains("<div ")
}

/// An inline embedded `data:image/...` image extracted from a rich-text editor payload and replaced
/// with a short `rustle-img:{id}` token while editing.
#[derive(Clone, Debug)]
pub struct ExtractedRichImage {
    pub id: u32,
    pub data_uri: String,
    pub alt: String,
    pub decoded: std::sync::Arc<ChatImage>,
}

fn is_supported_image_src(src: &str) -> bool {
    let s = src.trim();
    if s.is_empty()
        || s.chars()
            .any(|c| c.is_whitespace() || matches!(c, '"' | '\'' | '<' | '>'))
    {
        return false;
    }
    let lower = s.to_ascii_lowercase();
    if let Some(id_part) = lower.strip_prefix("rustle-img:") {
        return !id_part.is_empty() && id_part.bytes().all(|b| b.is_ascii_digit());
    }
    if let Some(rest) = lower.strip_prefix("data:image/") {
        if let Some((subtype, b64)) = rest.split_once(";base64,") {
            let mime = subtype.split(';').next().unwrap_or("");
            return !mime.is_empty()
                && mime
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'+' || b == b'.')
                && !b64.is_empty();
        }
        return false;
    }
    if let Some(rest) = lower.strip_prefix("https://") {
        return !rest.is_empty();
    }
    if let Some(rest) = lower.strip_prefix("http://") {
        return !rest.is_empty();
    }
    false
}

/// Encodes raw image bytes into a normalized `data:image/...;base64,...` URI guaranteed to fit
/// within `max_html_bytes` (including `<img src="..."/>` tag framing).
pub fn encode_embedded_image_data_uri(
    raw_bytes: &[u8],
    allow_html: bool,
    max_html_bytes: usize,
) -> Result<(String, std::sync::Arc<ChatImage>), String> {
    if !allow_html {
        return Err("Server does not allow HTML or embedded images.".to_owned());
    }
    if raw_bytes.is_empty() {
        return Err("Image payload is empty.".to_owned());
    }
    let budget = if max_html_bytes == 0 {
        1_900_000
    } else {
        max_html_bytes.min(7 * 1024 * 1024)
    };
    if budget < 256 {
        return Err(format!(
            "Image exceeds server limit ({budget} bytes)."
        ));
    }
    let (tag, decoded) = encode_single_chat_img_tag(raw_bytes, budget)?;
    let uri = tag
        .strip_prefix("<img src=\"")
        .and_then(|s| s.strip_suffix("\"/>"))
        .ok_or_else(|| "Unexpected encoded image tag format.".to_owned())?
        .to_owned();
    Ok((uri, decoded))
}

fn find_tag_end_respecting_quotes(html: &str, open_lt: usize) -> Option<usize> {
    let mut quote: Option<u8> = None;
    let bytes = html.as_bytes();
    let mut i = open_lt + 1;
    while i < bytes.len() {
        let b = bytes[i];
        if let Some(q) = quote {
            if b == q {
                quote = None;
            }
        } else if b == b'"' || b == b'\'' {
            quote = Some(b);
        } else if b == b'>' {
            return Some(i);
        }
        i += 1;
    }
    None
}

fn escape_html_attr(input: &str) -> String {
    escape_html_text(input).replace('\n', " ")
}

fn sanitize_md_alt(input: &str) -> String {
    input
        .replace(['[', ']', '\r', '\n'], " ")
        .trim()
        .to_owned()
}

/// Replaces embedded `<img src="data:image/...;base64,...">` tags (up to 8, including Qt
/// percent-encoded base64 payloads) with short `<img src="rustle-img:{id}" .../>` placeholders and
/// returns the decoded preview images for editor thumbnail strips and re-expansion on preview/save.
pub fn extract_rich_editor_images(html: &str) -> (String, Vec<ExtractedRichImage>) {
    const MAX_EDITOR_IMAGES: usize = 8;
    const MAX_ENCODED_BYTES: usize = 7_500_000;
    const MAX_DECODED_BYTES: usize = 5_600_000;

    let mut out = String::with_capacity(html.len().min(4096));
    let mut extracted = Vec::new();
    let mut cursor = 0usize;

    while cursor < html.len() {
        let Some(rel_lt) = html[cursor..].find('<') else {
            out.push_str(&html[cursor..]);
            break;
        };
        let lt = cursor + rel_lt;
        out.push_str(&html[cursor..lt]);
        let Some(gt) = find_tag_end_respecting_quotes(html, lt) else {
            out.push_str(&html[lt..]);
            break;
        };
        let raw_tag = &html[lt..=gt];
        let inner = html[lt + 1..gt].trim();
        let inner_trimmed = inner.trim_end_matches('/').trim();
        let tag_name_end = inner_trimmed
            .find(|c: char| c.is_ascii_whitespace() || c == '/')
            .unwrap_or(inner_trimmed.len());
        let tag_name_is_img = inner_trimmed[..tag_name_end].eq_ignore_ascii_case("img");

        if tag_name_is_img && extracted.len() < MAX_EDITOR_IMAGES {
            let inner_lower = inner_trimmed.to_ascii_lowercase();
            if let Some(raw_src) = extract_tag_attr(inner_trimmed, &inner_lower, "src") {
                let src_unesc = unescape_basic_html_entities(raw_src.trim());
                let src_lower = src_unesc.to_ascii_lowercase();
                if src_lower.starts_with("data:image/")
                    && let Some(b64_marker) = src_lower.find(";base64,")
                {
                    let raw_subtype = src_lower[..b64_marker]
                        .strip_prefix("data:image/")
                        .and_then(|s| s.split(';').next())
                        .unwrap_or("png");
                    let mime_subtype = if !raw_subtype.is_empty()
                        && raw_subtype
                            .bytes()
                            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'+')
                    {
                        raw_subtype
                    } else {
                        "png"
                    };
                    let raw_b64 = &src_unesc[b64_marker + ";base64,".len()..];
                    let unescaped = if raw_b64.contains('%') || raw_b64.contains("&amp;") {
                        std::borrow::Cow::Owned(percent_decode(&raw_b64.replace("&amp;", "&")))
                    } else {
                        std::borrow::Cow::Borrowed(raw_b64)
                    };
                    let clean_b64: String = unescaped
                        .chars()
                        .filter(|c| !c.is_ascii_whitespace())
                        .collect();
                    if let Some(bytes) =
                        decode_base64_ascii(&clean_b64, MAX_ENCODED_BYTES, MAX_DECODED_BYTES)
                        && let Some(decoded) =
                            decode_chat_image(&bytes, CHAT_THUMB_MAX_DIM, Some(mime_subtype))
                    {
                        let alt = extract_tag_attr(inner_trimmed, &inner_lower, "alt")
                            .map(|a| unescape_basic_html_entities(a.trim()))
                            .unwrap_or_default();
                        let id = (extracted.len() as u32) + 1;
                        let data_uri = format!("data:image/{mime_subtype};base64,{clean_b64}");
                        extracted.push(ExtractedRichImage {
                            id,
                            data_uri,
                            alt: alt.clone(),
                            decoded: std::sync::Arc::new(decoded),
                        });
                        if alt.is_empty() {
                            out.push_str(&format!("<img src=\"rustle-img:{id}\"/>"));
                        } else {
                            out.push_str(&format!(
                                "<img src=\"rustle-img:{id}\" alt=\"{}\"/>",
                                escape_html_attr(&alt)
                            ));
                        }
                        cursor = gt + 1;
                        continue;
                    }
                }
            }
        }

        out.push_str(raw_tag);
        cursor = gt + 1;
    }

    (out, extracted)
}

/// Expands `rustle-img:{id}` tokens in HTML back into their full `data:image/...` URIs, matching
/// exact numeric boundaries so `rustle-img:1` never collides with `rustle-img:10`.
pub fn expand_rich_editor_images(html: &str, images: &[ExtractedRichImage]) -> String {
    if images.is_empty() || !html.contains("rustle-img:") {
        return html.to_owned();
    }
    const PREFIX: &str = "rustle-img:";
    let mut out = String::with_capacity(html.len() + 256);
    let mut cursor = 0usize;
    let bytes = html.as_bytes();
    while cursor < html.len() {
        let Some(rel) = html[cursor..].find(PREFIX) else {
            out.push_str(&html[cursor..]);
            break;
        };
        let start = cursor + rel;
        let id_start = start + PREFIX.len();
        let mut id_end = id_start;
        while id_end < bytes.len() && bytes[id_end].is_ascii_digit() {
            id_end += 1;
        }
        if id_end > id_start
            && let Ok(id) = html[id_start..id_end].parse::<u32>()
            && let Some(found) = images.iter().find(|im| im.id == id)
        {
            out.push_str(&html[cursor..start]);
            out.push_str(&found.data_uri);
            cursor = id_end;
        } else {
            out.push_str(&html[cursor..id_end.max(id_start)]);
            cursor = id_end.max(id_start);
        }
    }
    out
}

/// Removes Markdown `![...](rustle-img:{id})` and HTML `<img ... src="rustle-img:{id}" ...>`
/// references matching `image_id` exactly, collapsing resulting excess blank lines.
pub fn strip_rich_editor_image_refs(text: &str, image_id: u32) -> String {
    let target = format!("rustle-img:{image_id}");
    let mut stage1 = String::with_capacity(text.len());
    let mut cursor = 0usize;

    // Pass 1: strip Markdown ![...](rustle-img:{id})
    while cursor < text.len() {
        let Some(rel) = text[cursor..].find("![") else {
            stage1.push_str(&text[cursor..]);
            break;
        };
        let start = cursor + rel;
        stage1.push_str(&text[cursor..start]);
        if let Some(mid_rel) = text[start + 2..].find("](") {
            let url_start = start + 2 + mid_rel + 2;
            if let Some(close_rel) = text[url_start..].find(')') {
                let url_end = url_start + close_rel;
                if text[url_start..url_end].trim() == target {
                    cursor = url_end + 1;
                    continue;
                }
            }
        }
        stage1.push_str("![");
        cursor = start + 2;
    }

    // Pass 2: strip HTML <img ... src="rustle-img:{id}" ...>
    let mut stage2 = String::with_capacity(stage1.len());
    cursor = 0;
    while cursor < stage1.len() {
        let Some(rel_lt) = stage1[cursor..].find('<') else {
            stage2.push_str(&stage1[cursor..]);
            break;
        };
        let lt = cursor + rel_lt;
        stage2.push_str(&stage1[cursor..lt]);
        let Some(gt) = find_tag_end_respecting_quotes(&stage1, lt) else {
            stage2.push_str(&stage1[lt..]);
            break;
        };
        let inner_trimmed = stage1[lt + 1..gt].trim().trim_end_matches('/').trim();
        let tag_name_end = inner_trimmed
            .find(|c: char| c.is_ascii_whitespace() || c == '/')
            .unwrap_or(inner_trimmed.len());
        if inner_trimmed[..tag_name_end].eq_ignore_ascii_case("img") {
            let inner_lower = inner_trimmed.to_ascii_lowercase();
            if let Some(src) = extract_tag_attr(inner_trimmed, &inner_lower, "src")
                && unescape_basic_html_entities(src.trim()) == target
            {
                cursor = gt + 1;
                continue;
            }
        }
        stage2.push_str(&stage1[lt..=gt]);
        cursor = gt + 1;
    }

    // Collapse runs of >= 3 newlines down to 2, and trim trailing spaces left on blank lines.
    let lines: Vec<&str> = stage2
        .lines()
        .map(|l| l.trim_end_matches([' ', '\t']))
        .collect();
    let mut cleaned_lines: Vec<&str> = Vec::with_capacity(lines.len());
    let mut blank_run = 0usize;
    for l in lines {
        if l.is_empty() {
            blank_run += 1;
            if blank_run <= 1 {
                cleaned_lines.push("");
            }
        } else {
            blank_run = 0;
            cleaned_lines.push(l);
        }
    }
    cleaned_lines.join("\n").trim().to_owned()
}

/// Converts standard Mumble HTML into readable multi-line Markdown for editing.
/// Already-plain/Markdown inputs pass through with normalized line endings.
pub fn html_to_rich_markdown(html: &str) -> String {
    let trimmed = html.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    if !(trimmed.contains('<') && trimmed.contains('>')) {
        return trimmed.replace("\r\n", "\n").replace('\r', "\n");
    }

    let mut out = String::with_capacity(trimmed.len());
    let mut skip_tag: Option<&'static str> = None;
    let mut link_href: Option<String> = None;
    let mut link_text = String::new();
    let mut list_stack: Vec<Option<usize>> = Vec::new(); // None = ul, Some(n) = ol counter
    let mut in_pre = false;
    let mut in_quote = false;
    let mut line_start = true;
    let mut chars = trimmed.char_indices().peekable();

    let push_newline = |out: &mut String, line_start: &mut bool, double: bool| {
        if double {
            while out.ends_with(' ') || out.ends_with('\t') {
                out.pop();
            }
            if !out.is_empty() && !out.ends_with("\n\n") {
                if !out.ends_with('\n') {
                    out.push('\n');
                }
                out.push('\n');
            }
        } else if !out.is_empty() && !out.ends_with('\n') {
            out.push('\n');
        }
        *line_start = true;
    };

    let ensure_quote_prefix = |out: &mut String, line_start: &mut bool, in_quote: bool, in_pre: bool| {
        if *line_start && in_quote && !in_pre {
            out.push_str("> ");
            *line_start = false;
        }
    };

    while let Some((idx, ch)) = chars.next() {
        if ch == '<' {
            let mut end_idx = None;
            for (j, c2) in chars.by_ref() {
                if c2 == '>' {
                    end_idx = Some(j);
                    break;
                }
            }
            let Some(gt) = end_idx else {
                break;
            };
            let raw_tag = trimmed[idx + 1..gt].trim();
            if raw_tag.is_empty() || raw_tag.starts_with('!') {
                continue;
            }
            let is_close = raw_tag.starts_with('/');
            let body = if is_close {
                raw_tag[1..].trim()
            } else {
                raw_tag.trim_end_matches('/').trim()
            };
            let tag_name = body
                .split(|c: char| c.is_ascii_whitespace() || c == '/')
                .next()
                .unwrap_or("")
                .to_ascii_lowercase();

            if let Some(skip) = skip_tag {
                if is_close && tag_name == skip {
                    skip_tag = None;
                }
                continue;
            }
            if !is_close && matches!(tag_name.as_str(), "script" | "style" | "head") {
                skip_tag = match tag_name.as_str() {
                    "script" => Some("script"),
                    "style" => Some("style"),
                    _ => Some("head"),
                };
                continue;
            }

            match tag_name.as_str() {
                "br" => {
                    if link_href.is_some() {
                        link_text.push(' ');
                    } else {
                        push_newline(&mut out, &mut line_start, false);
                    }
                }
                "hr" => {
                    push_newline(&mut out, &mut line_start, true);
                    out.push_str("---");
                    push_newline(&mut out, &mut line_start, true);
                }
                "h1" | "h2" | "h3" | "h4" | "h5" | "h6" => {
                    if is_close {
                        push_newline(&mut out, &mut line_start, true);
                    } else {
                        let lvl = tag_name[1..].parse::<usize>().unwrap_or(1).clamp(1, 6);
                        push_newline(&mut out, &mut line_start, true);
                        for _ in 0..lvl {
                            out.push('#');
                        }
                        out.push(' ');
                        line_start = false;
                    }
                }
                "p" | "div" => {
                    if is_close || (!out.is_empty() && !out.ends_with('\n')) {
                        push_newline(&mut out, &mut line_start, true);
                    }
                }
                "blockquote" => {
                    if is_close {
                        in_quote = false;
                        push_newline(&mut out, &mut line_start, true);
                    } else {
                        push_newline(&mut out, &mut line_start, true);
                        in_quote = true;
                    }
                }
                "pre" => {
                    if is_close {
                        in_pre = false;
                        if !out.ends_with('\n') {
                            out.push('\n');
                        }
                        out.push_str("```");
                        push_newline(&mut out, &mut line_start, true);
                    } else {
                        push_newline(&mut out, &mut line_start, true);
                        out.push_str("```");
                        push_newline(&mut out, &mut line_start, false);
                        in_pre = true;
                    }
                }
                "code" => {
                    if !in_pre {
                        if link_href.is_some() {
                            link_text.push('`');
                        } else {
                            ensure_quote_prefix(&mut out, &mut line_start, in_quote, false);
                            out.push('`');
                        }
                    }
                }
                "b" | "strong" => {
                    if link_href.is_some() {
                        link_text.push_str("**");
                    } else {
                        ensure_quote_prefix(&mut out, &mut line_start, in_quote, in_pre);
                        out.push_str("**");
                    }
                }
                "i" | "em" => {
                    if link_href.is_some() {
                        link_text.push('*');
                    } else {
                        ensure_quote_prefix(&mut out, &mut line_start, in_quote, in_pre);
                        out.push('*');
                    }
                }
                "del" | "s" | "strike" => {
                    if link_href.is_some() {
                        link_text.push_str("~~");
                    } else {
                        ensure_quote_prefix(&mut out, &mut line_start, in_quote, in_pre);
                        out.push_str("~~");
                    }
                }
                "u" => {
                    let tag = if is_close { "</u>" } else { "<u>" };
                    if link_href.is_some() {
                        link_text.push_str(tag);
                    } else {
                        ensure_quote_prefix(&mut out, &mut line_start, in_quote, in_pre);
                        out.push_str(tag);
                    }
                }
                "ul" => {
                    if is_close {
                        list_stack.pop();
                        push_newline(&mut out, &mut line_start, true);
                    } else {
                        push_newline(&mut out, &mut line_start, false);
                        list_stack.push(None);
                    }
                }
                "ol" => {
                    if is_close {
                        list_stack.pop();
                        push_newline(&mut out, &mut line_start, true);
                    } else {
                        push_newline(&mut out, &mut line_start, false);
                        list_stack.push(Some(1));
                    }
                }
                "li" => {
                    if is_close {
                        push_newline(&mut out, &mut line_start, false);
                    } else {
                        push_newline(&mut out, &mut line_start, false);
                        if let Some(last) = list_stack.last_mut() {
                            match last {
                                None => out.push_str("- "),
                                Some(n) => {
                                    out.push_str(&format!("{n}. "));
                                    *n += 1;
                                }
                            }
                        } else {
                            out.push_str("- ");
                        }
                        line_start = false;
                    }
                }
                "a" => {
                    if is_close {
                        if let Some(href) = link_href.take() {
                            let label = link_text.trim();
                            ensure_quote_prefix(&mut out, &mut line_start, in_quote, in_pre);
                            if label.is_empty() || label == href {
                                out.push_str(&href);
                            } else {
                                out.push('[');
                                out.push_str(label);
                                out.push_str("](");
                                out.push_str(&href);
                                out.push(')');
                            }
                            link_text.clear();
                        }
                    } else {
                        let body_lower = body.to_ascii_lowercase();
                        let href = extract_tag_attr(body, &body_lower, "href")
                            .map(|h| unescape_basic_html_entities(&h))
                            .filter(|h| is_supported_link_url(h.trim()));
                        link_href = href.map(|h| h.trim().to_owned());
                        link_text.clear();
                    }
                }
                "img" if !is_close => {
                    let body_lower = body.to_ascii_lowercase();
                    if let Some(src_raw) = extract_tag_attr(body, &body_lower, "src") {
                        let src = unescape_basic_html_entities(src_raw.trim());
                        let src_trim = src.trim();
                        if is_supported_image_src(src_trim) {
                            let alt = extract_tag_attr(body, &body_lower, "alt")
                                .map(|a| sanitize_md_alt(&unescape_basic_html_entities(a.trim())))
                                .unwrap_or_default();
                            let md_img = format!("![{alt}]({src_trim})");
                            if link_href.is_some() {
                                if !link_text.is_empty() && !link_text.ends_with(' ') {
                                    link_text.push(' ');
                                }
                                link_text.push_str(&md_img);
                            } else {
                                ensure_quote_prefix(
                                    &mut out,
                                    &mut line_start,
                                    in_quote,
                                    in_pre,
                                );
                                out.push_str(&md_img);
                                line_start = false;
                            }
                        }
                    }
                }
                _ => {}
            }
            continue;
        }

        if skip_tag.is_some() {
            continue;
        }
        if ch == '\r' {
            continue;
        }
        if ch == '\n' {
            if in_pre {
                out.push('\n');
                line_start = true;
            } else if link_href.is_some() {
                link_text.push(' ');
            }
            continue;
        }
        if link_href.is_some() {
            link_text.push(ch);
        } else {
            ensure_quote_prefix(&mut out, &mut line_start, in_quote, in_pre);
            out.push(ch);
            line_start = false;
        }
    }

    if let Some(href) = link_href.take() {
        let label = link_text.trim();
        if label.is_empty() || label == href {
            out.push_str(&href);
        } else {
            out.push('[');
            out.push_str(label);
            out.push_str("](");
            out.push_str(&href);
            out.push(')');
        }
    }

    let mut in_fence_post = false;
    unescape_basic_html_entities(&out)
        .lines()
        .map(|raw_l| {
            let l = raw_l.trim_end_matches([' ', '\t']);
            if l.trim_start().starts_with("```") {
                in_fence_post = !in_fence_post;
                return l.to_owned();
            }
            if !in_fence_post {
                if let Some(rest) = l.strip_prefix("- ☐ ") {
                    return format!("- [ ] {rest}");
                }
                if let Some(rest) = l.strip_prefix("- ☑ ") {
                    return format!("- [x] {rest}");
                }
            }
            l.to_owned()
        })
        .collect::<Vec<_>>()
        .join("\n")
        .trim()
        .to_owned()
}

fn format_markdown_inline_html(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 16);
    let mut i = 0usize;
    let bytes = text.as_bytes();
    while i < text.len() {
        // Inline code: `...`
        if bytes[i] == b'`'
            && let Some(rel_end) = text[i + 1..].find('`')
            && rel_end > 0
        {
            out.push_str("<code>");
            out.push_str(&escape_html_text(&text[i + 1..i + 1 + rel_end]));
            out.push_str("</code>");
            i += rel_end + 2;
            continue;
        }
        // Safe underline: <u>...</u>
        if bytes[i] == b'<'
            && text.len() - i >= 7
            && bytes[i..i + 3].eq_ignore_ascii_case(b"<u>")
            && let Some((close_rel, end_rel)) = find_closing_underline_tag(&text[i + 3..])
        {
            out.push_str("<u>");
            out.push_str(&format_markdown_inline_html(&text[i + 3..i + 3 + close_rel]));
            out.push_str("</u>");
            i += 3 + end_rel;
            continue;
        }
        // Strikethrough: ~~...~~
        if text[i..].starts_with("~~")
            && let Some(rel_end) = text[i + 2..].find("~~")
            && rel_end > 0
        {
            out.push_str("<del>");
            out.push_str(&format_markdown_inline_html(&text[i + 2..i + 2 + rel_end]));
            out.push_str("</del>");
            i += rel_end + 4;
            continue;
        }
        // Markdown image: ![alt](src)
        if text[i..].starts_with("![")
            && let Some(close_bracket_rel) = text[i + 2..].find("](")
        {
            let alt_start = i + 2;
            let alt_end = alt_start + close_bracket_rel;
            let src_start = alt_end + 2;
            if let Some(close_paren_rel) = text[src_start..].find(')') {
                let raw_alt = text[alt_start..alt_end].trim();
                let raw_src = text[src_start..src_start + close_paren_rel].trim();
                if is_supported_image_src(raw_src) {
                    let esc_src = escape_html_attr(raw_src);
                    if raw_alt.is_empty() {
                        out.push_str("<img src=\"");
                        out.push_str(&esc_src);
                        out.push_str("\"/>");
                    } else {
                        out.push_str("<img src=\"");
                        out.push_str(&esc_src);
                        out.push_str("\" alt=\"");
                        out.push_str(&escape_html_attr(raw_alt));
                        out.push_str("\"/>");
                    }
                    i = src_start + close_paren_rel + 1;
                    continue;
                }
            }
        }
        // Markdown link: [label](url)
        if bytes[i] == b'['
            && let Some(close_bracket_rel) = text[i + 1..].find("](")
        {
            let label_start = i + 1;
            let label_end = label_start + close_bracket_rel;
            let url_start = label_end + 2;
            if let Some(close_paren_rel) = text[url_start..].find(')') {
                let raw_label = &text[label_start..label_end];
                let raw_url = text[url_start..url_start + close_paren_rel].trim();
                if is_supported_link_url(raw_url) {
                    let esc_url = escape_html_text(raw_url);
                    out.push_str("<a href=\"");
                    out.push_str(&esc_url);
                    out.push_str("\">");
                    if raw_label.is_empty() {
                        out.push_str(&esc_url);
                    } else {
                        out.push_str(&format_markdown_inline_html(raw_label));
                    }
                    out.push_str("</a>");
                    i = url_start + close_paren_rel + 1;
                    continue;
                }
            }
        }
        // Bold: **...**
        if text[i..].starts_with("**")
            && let Some(rel_end) = text[i + 2..].find("**")
            && rel_end > 0
        {
            out.push_str("<b>");
            out.push_str(&format_markdown_inline_html(&text[i + 2..i + 2 + rel_end]));
            out.push_str("</b>");
            i += rel_end + 4;
            continue;
        }
        // Italic: *...*
        if bytes[i] == b'*'
            && !text[i + 1..].starts_with(' ')
            && let Some(rel_end) = text[i + 1..].find('*')
            && rel_end > 0
            && !text[i + 1..i + 1 + rel_end].ends_with(' ')
        {
            out.push_str("<i>");
            out.push_str(&format_markdown_inline_html(&text[i + 1..i + 1 + rel_end]));
            out.push_str("</i>");
            i += rel_end + 2;
            continue;
        }
        // Bare URL auto-link
        let rest_lower = text[i..].to_ascii_lowercase();
        let at_scheme = rest_lower.starts_with("https://")
            || rest_lower.starts_with("http://")
            || rest_lower.starts_with("mumble://");
        let prev_is_alnum = i > 0
            && text[..i]
                .chars()
                .next_back()
                .is_some_and(|c| c.is_ascii_alphanumeric());
        if at_scheme && !prev_is_alnum {
            let raw_end = text[i..]
                .char_indices()
                .find(|&(_, c)| is_bare_url_stop(c))
                .map_or(text.len(), |(r, _)| i + r);
            let slice = &text[i..raw_end];
            let trimmed_len = slice
                .char_indices()
                .rev()
                .find(|&(_, c)| !matches!(c, '.' | ',' | ';' | ')' | ']' | '>'))
                .map_or(0, |(r, c)| r + c.len_utf8());
            let core = &slice[..trimmed_len];
            let trail = &slice[trimmed_len..];
            if is_supported_link_url(core) {
                let esc_url = escape_html_text(core);
                out.push_str("<a href=\"");
                out.push_str(&esc_url);
                out.push_str("\">");
                out.push_str(&esc_url);
                out.push_str("</a>");
                out.push_str(&escape_html_text(trail));
                i = raw_end;
                continue;
            }
        }

        let Some(ch) = text[i..].chars().next() else {
            break;
        };
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\r' => {}
            _ => out.push(ch),
        }
        i += ch.len_utf8();
    }
    out
}

/// Converts multi-line Markdown into clean, safe Mumble HTML suitable for channel descriptions
/// and comments. Empty or whitespace-only input returns an empty string.
pub fn rich_markdown_to_mumble_html(input: &str) -> String {
    let normalized = input.replace("\r\n", "\n").replace('\r', "\n");
    if normalized.trim().is_empty() {
        return String::new();
    }

    let mut out = String::with_capacity(normalized.len() + 64);
    let mut in_fence = false;
    let mut code_lines: Vec<&str> = Vec::new();
    let mut para_lines: Vec<&str> = Vec::new();
    let mut quote_lines: Vec<&str> = Vec::new();
    let mut ul_items: Vec<&str> = Vec::new();
    let mut ol_items: Vec<&str> = Vec::new();

    let flush_para = |para: &mut Vec<&str>, out: &mut String| {
        if para.is_empty() {
            return;
        }
        out.push_str("<p>");
        for (i, line) in para.iter().enumerate() {
            if i > 0 {
                out.push_str("<br/>");
            }
            out.push_str(&format_markdown_inline_html(line));
        }
        out.push_str("</p>");
        para.clear();
    };
    let flush_quote = |quote: &mut Vec<&str>, out: &mut String| {
        if quote.is_empty() {
            return;
        }
        out.push_str("<blockquote>");
        for (i, line) in quote.iter().enumerate() {
            if i > 0 {
                out.push_str("<br/>");
            }
            out.push_str(&format_markdown_inline_html(line));
        }
        out.push_str("</blockquote>");
        quote.clear();
    };
    let flush_ul = |items: &mut Vec<&str>, out: &mut String| {
        if items.is_empty() {
            return;
        }
        out.push_str("<ul>");
        for item in items.drain(..) {
            out.push_str("<li>");
            if let Some(rest) = item.strip_prefix("[ ] ") {
                out.push_str("☐ ");
                out.push_str(&format_markdown_inline_html(rest));
            } else if let Some(rest) = item
                .strip_prefix("[x] ")
                .or_else(|| item.strip_prefix("[X] "))
            {
                out.push_str("☑ ");
                out.push_str(&format_markdown_inline_html(rest));
            } else {
                out.push_str(&format_markdown_inline_html(item));
            }
            out.push_str("</li>");
        }
        out.push_str("</ul>");
    };
    let flush_ol = |items: &mut Vec<&str>, out: &mut String| {
        if items.is_empty() {
            return;
        }
        out.push_str("<ol>");
        for item in items.drain(..) {
            out.push_str("<li>");
            out.push_str(&format_markdown_inline_html(item));
            out.push_str("</li>");
        }
        out.push_str("</ol>");
    };
    let flush_all = |para: &mut Vec<&str>,
                     quote: &mut Vec<&str>,
                     ul: &mut Vec<&str>,
                     ol: &mut Vec<&str>,
                     out: &mut String| {
        flush_para(para, out);
        flush_quote(quote, out);
        flush_ul(ul, out);
        flush_ol(ol, out);
    };

    for raw_line in normalized.lines() {
        let trimmed = raw_line.trim();
        if trimmed.starts_with("```") {
            if in_fence {
                out.push_str("<pre><code>");
                out.push_str(&escape_html_text(&code_lines.join("\n")));
                out.push_str("</code></pre>");
                code_lines.clear();
                in_fence = false;
            } else {
                flush_all(
                    &mut para_lines,
                    &mut quote_lines,
                    &mut ul_items,
                    &mut ol_items,
                    &mut out,
                );
                in_fence = true;
            }
            continue;
        }
        if in_fence {
            code_lines.push(raw_line);
            continue;
        }
        if trimmed.is_empty() {
            flush_all(
                &mut para_lines,
                &mut quote_lines,
                &mut ul_items,
                &mut ol_items,
                &mut out,
            );
            continue;
        }
        if trimmed.len() >= 3
            && (trimmed.chars().all(|c| c == '-' || c == ' ')
                || trimmed.chars().all(|c| c == '*' || c == ' ')
                || trimmed.chars().all(|c| c == '_' || c == ' '))
            && trimmed.chars().filter(|c| !c.is_whitespace()).count() >= 3
        {
            flush_all(
                &mut para_lines,
                &mut quote_lines,
                &mut ul_items,
                &mut ol_items,
                &mut out,
            );
            out.push_str("<hr/>");
            continue;
        }
        let hash_count = trimmed.bytes().take_while(|&b| b == b'#').count();
        if (1..=6).contains(&hash_count) && trimmed.as_bytes().get(hash_count) == Some(&b' ') {
            flush_all(
                &mut para_lines,
                &mut quote_lines,
                &mut ul_items,
                &mut ol_items,
                &mut out,
            );
            let body = trimmed[hash_count + 1..].trim();
            out.push_str(&format!("<h{hash_count}>"));
            out.push_str(&format_markdown_inline_html(body));
            out.push_str(&format!("</h{hash_count}>"));
            continue;
        }
        if let Some(q) = trimmed.strip_prefix("> ").or_else(|| (trimmed == ">").then_some("")) {
            flush_para(&mut para_lines, &mut out);
            flush_ul(&mut ul_items, &mut out);
            flush_ol(&mut ol_items, &mut out);
            quote_lines.push(q.trim());
            continue;
        }
        if let Some(item) = trimmed
            .strip_prefix("- ")
            .or_else(|| trimmed.strip_prefix("* "))
        {
            flush_para(&mut para_lines, &mut out);
            flush_quote(&mut quote_lines, &mut out);
            flush_ol(&mut ol_items, &mut out);
            ul_items.push(item.trim());
            continue;
        }
        let digits = trimmed.bytes().take_while(|b| b.is_ascii_digit()).count();
        if digits > 0 && digits <= 3 && trimmed[digits..].starts_with(". ") {
            flush_para(&mut para_lines, &mut out);
            flush_quote(&mut quote_lines, &mut out);
            flush_ul(&mut ul_items, &mut out);
            ol_items.push(trimmed[digits + 2..].trim());
            continue;
        }
        flush_quote(&mut quote_lines, &mut out);
        flush_ul(&mut ul_items, &mut out);
        flush_ol(&mut ol_items, &mut out);
        para_lines.push(trimmed);
    }

    if in_fence {
        out.push_str("<pre><code>");
        out.push_str(&escape_html_text(&code_lines.join("\n")));
        out.push_str("</code></pre>");
    } else {
        flush_all(
            &mut para_lines,
            &mut quote_lines,
            &mut ul_items,
            &mut ol_items,
            &mut out,
        );
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn avatar_prepare_upload_and_decode_roundtrip() {
        use flate2::Compression;
        use flate2::write::ZlibEncoder;
        use std::io::Write;

        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("mumble_avatar_test_{nonce}"));
        fs::create_dir_all(&dir).unwrap();
        let src_path = dir.join("raw.png");

        // Build non-square 320x80 RGBA banner image to test aspect preservation + strict byte limit
        let mut rgba = vec![0u8; 320 * 80 * 4];
        for px in rgba.as_chunks_mut::<4>().0 {
            px.copy_from_slice(&[30, 140, 220, 255]);
        }
        let mut raw_png = Vec::new();
        PngEncoder::new(&mut raw_png)
            .write_image(&rgba, 320, 80, ExtendedColorType::Rgba8)
            .unwrap();
        fs::write(&src_path, raw_png).unwrap();

        let prepared = prepare_upload_avatar_png(&src_path, 4096).unwrap();
        assert!(prepared.len() <= 4096);

        let decoded = decode_avatar_rgba(&prepared, 160).unwrap();
        assert_eq!(decoded.width, 160);
        assert_eq!(decoded.height, 40);
        assert_eq!(decoded.rgba.len(), 160 * 40 * 4);

        // Legacy Mumble qCompress 600x60 BGRA banner decodes & swizzles to RGBA cleanly
        let mut bgra = vec![0u8; 600 * 60 * 4];
        for px in bgra.as_chunks_mut::<4>().0 {
            px.copy_from_slice(&[20, 120, 240, 255]);
        }
        let mut qcomp = (bgra.len() as u32).to_be_bytes().to_vec();
        {
            let mut enc = ZlibEncoder::new(&mut qcomp, Compression::fast());
            enc.write_all(&bgra).unwrap();
            enc.finish().unwrap();
        }
        let legacy = decode_avatar_rgba(&qcomp, 300).expect("legacy qCompress banner decodes");
        assert_eq!((legacy.width, legacy.height), (300, 30));
        assert_eq!(&legacy.rgba[..4], &[240, 120, 20, 255]);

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
    fn builds_and_round_trips_mumble_urls() {
        assert_eq!(
            build_mumble_url("voice.example.com", 64738, &[]),
            "mumble://voice.example.com"
        );
        let custom = build_mumble_url("127.0.0.1", 64740, &["Lobby A", "语音/频道?1#x"]);
        assert_eq!(
            custom,
            "mumble://127.0.0.1:64740/Lobby%20A/%E8%AF%AD%E9%9F%B3%2F%E9%A2%91%E9%81%93%3F1%23x"
        );
        let parsed = parse_mumble_url(&custom).unwrap();
        assert_eq!(parsed.host, "127.0.0.1");
        assert_eq!(parsed.port, 64740);
        assert_eq!(parsed.channel_path, vec!["Lobby A", "语音/频道?1#x"]);

        let v6 = build_mumble_url("2001:db8::1", 64738, &["Squad 1"]);
        assert_eq!(v6, "mumble://[2001:db8::1]/Squad%201");
        let parsed_v6 = parse_mumble_url(&v6).unwrap();
        assert_eq!(parsed_v6.host, "2001:db8::1");
        assert_eq!(parsed_v6.port, 64738);
        assert_eq!(parsed_v6.channel_path, vec!["Squad 1"]);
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
        let b64 = encode_base64_ascii(&png);
        let html = format!(
            "<p>Check this screenshot: <img src=\"data:image/png;base64,{b64}\" /></p>"
        );

        let decoded = extract_inline_data_uri_image(&html).expect("valid inline PNG data URI");
        assert_eq!(decoded.width, 32);
        assert_eq!(decoded.height, 32);

        assert!(extract_inline_data_uri_image("<img src=\"https://example.com/a.png\"/>").is_none());
        assert!(extract_inline_data_uri_image("<img src=\"data:image/png;base64,!!!not-b64!!!\"/>").is_none());
    }

    #[test]
    fn extracts_percent_encoded_official_mumble_images_preserving_aspect_ratio() {
        let mut rgba = vec![0u8; 160 * 80 * 4];
        for (i, px) in rgba.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            px.copy_from_slice(&[((i * 17) & 0xff) as u8, 120, 220, 255]);
        }
        let mut png = Vec::new();
        PngEncoder::new(&mut png)
            .write_image(&rgba, 160, 80, ExtendedColorType::Rgba8)
            .unwrap();
        let b64 = encode_base64_ascii(&png);
        // Qt QUrl::toEncoded() escapes +, /, = and may inject %0A newlines
        let qt_b64 = b64
            .replace('+', "%2B")
            .replace('/', "%2F")
            .replace('=', "%3D");
        let split_at = qt_b64.len() / 2;
        let qt_with_nl = format!("{}%0A{}", &qt_b64[..split_at], &qt_b64[split_at..]);
        let html = format!("<p><img src=\"data:image/png;base64,{qt_with_nl}\"/></p>");

        let imgs = extract_inline_chat_images(&html);
        assert_eq!(imgs.len(), 1);
        assert_eq!(imgs[0].width, 160);
        assert_eq!(imgs[0].height, 80);
        assert_eq!(imgs[0].orig_width, 160);
        assert_eq!(imgs[0].orig_height, 80);
        assert_eq!(imgs[0].ext, "png");
        assert!(extract_inline_data_uri_image(&html).is_some());
    }

    #[test]
    fn extracts_multiple_inline_images_from_single_message() {
        let mut png1 = Vec::new();
        PngEncoder::new(&mut png1)
            .write_image(&vec![255u8; 40 * 20 * 4], 40, 20, ExtendedColorType::Rgba8)
            .unwrap();
        let mut png2 = Vec::new();
        PngEncoder::new(&mut png2)
            .write_image(&vec![128u8; 20 * 50 * 4], 20, 50, ExtendedColorType::Rgba8)
            .unwrap();
        let html = format!(
            "<img src=\"data:image/png;base64,{}\"/> and <img src='data:image/png;base64,{}'/>",
            encode_base64_ascii(&png1),
            encode_base64_ascii(&png2)
        );
        let imgs = extract_inline_chat_images(&html);
        assert_eq!(imgs.len(), 2);
        assert_eq!((imgs[0].width, imgs[0].height), (40, 20));
        assert_eq!((imgs[1].width, imgs[1].height), (20, 50));
    }

    #[test]
    fn encodes_and_compresses_chat_image_within_server_limit_and_roundtrips() {
        let mut rgb = vec![0u8; 1600 * 900 * 3];
        for (i, px) in rgb.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            px.copy_from_slice(&[((i * 7) & 0xff) as u8, ((i * 13) & 0xff) as u8, 190]);
        }
        let mut huge_png = Vec::new();
        PngEncoder::new(&mut huge_png)
            .write_image(&rgb, 1600, 900, ExtendedColorType::Rgb8)
            .unwrap();

        let (html, preview) =
            encode_chat_image_html(&huge_png, "Look <now> & https://mumble.info", true, 131_072)
                .expect("large image should compress to fit server limit");
        assert!(html.len() <= 131_072);
        assert!(html.contains("&lt;now&gt; &amp; <a href=\"https://mumble.info\">"));
        assert!(preview.width <= 720 && preview.height <= 720);
        assert!(preview.width > preview.height);

        let re_extracted = extract_inline_chat_images(&html);
        assert_eq!(re_extracted.len(), 1);
        assert_eq!(re_extracted[0].width, preview.width);
        assert_eq!(re_extracted[0].height, preview.height);
    }

    #[test]
    fn converts_cf_dib_bytes_to_decodable_bmp() {
        let mut rgba = vec![0u8; 16 * 12 * 4];
        for px in rgba.as_chunks_mut::<4>().0 {
            px.copy_from_slice(&[20, 180, 90, 255]);
        }
        let mut bmp_file = Vec::new();
        image::codecs::bmp::BmpEncoder::new(&mut bmp_file)
            .write_image(&rgba, 16, 12, ExtendedColorType::Rgba8)
            .unwrap();
        // Strip the 14-byte BITMAPFILEHEADER to simulate Windows CF_DIB clipboard payload
        let dib = &bmp_file[14..];
        let rebuilt = dib_to_bmp_bytes(dib).expect("CF_DIB converts back to BMP");
        let decoded = decode_chat_image(&rebuilt, 720, Some("bmp")).expect("BMP decodes");
        assert_eq!((decoded.width, decoded.height), (16, 12));
        assert_eq!(decoded.ext, "bmp");
    }

    #[test]
    fn formats_outgoing_text_html_escapes_and_autolinks() {
        let out = format_outgoing_text_html("hi <b> & (https://mumble.info/docs).\nline 2", true);
        assert_eq!(
            out,
            "hi &lt;b&gt; &amp; (<a href=\"https://mumble.info/docs\">https://mumble.info/docs</a>).<br/>line 2"
        );
        assert_eq!(
            format_outgoing_text_html("raw <tag>", false),
            "raw <tag>"
        );
    }

    #[test]
    fn unicode_whitespace_multibyte_urls_and_unlimited_image_size_do_not_hang_or_panic() {
        let html = format_outgoing_text_html(
            "你好\u{3000}https://example.com/?a=1&b=2\u{00A0}世界",
            true,
        );
        assert_eq!(
            html,
            "你好\u{3000}<a href=\"https://example.com/?a=1&amp;b=2\">https://example.com/?a=1&amp;b=2</a>\u{00A0}世界"
        );

        assert!(parse_mumble_url("你好世界测试").is_none());
        assert!(parse_mumble_url("   中文链接 ").is_none());

        let mut png = Vec::new();
        PngEncoder::new(&mut png)
            .write_image(&[42u8; 8 * 8 * 4], 8, 8, ExtendedColorType::Rgba8)
            .unwrap();
        let (img_html, decoded) = encode_chat_image_html(&png, "test", true, 0)
            .expect("max_html_bytes == 0 means unlimited in Murmur");
        assert!(img_html.contains("data:image/png;base64,"));
        assert!(decoded.id > 0);
    }

    #[test]
    fn decode_chat_image_full_rgba_restores_full_dimensions_from_raw_bytes() {
        let mut rgba = vec![0u8; 640 * 320 * 4];
        for px in rgba.as_chunks_mut::<4>().0 {
            px.copy_from_slice(&[10, 120, 220, 255]);
        }
        let mut png = Vec::new();
        PngEncoder::new(&mut png)
            .write_image(&rgba, 640, 320, ExtendedColorType::Rgba8)
            .unwrap();

        let thumb = decode_chat_image(&png, 260, Some("png")).expect("thumbnail decodes");
        assert!(thumb.width <= 260 && thumb.height <= 260);
        assert_eq!((thumb.orig_width, thumb.orig_height), (640, 320));

        let (fw, fh, full_rgba) = decode_chat_image_full_rgba(&thumb).expect("full image decodes");
        assert_eq!((fw, fh), (640, 320));
        assert_eq!(full_rgba.len(), 640 * 320 * 4);
    }

    #[test]
    fn extract_rich_links_handles_anchors_external_images_cjk_and_punctuation() {
        let html = concat!(
            "<p>官网：<a href=\"https://mumble.info/docs?a=1&amp;b=2\">Mumble 文档</a>，",
            "看图：<img src=\"https://cdn.example.com/pic.png\" alt=\"Banner\"/>，",
            "直接链接https://example.org/path_(1).png），还有 mumble://voice.example.org/Room！</p>"
        );
        let links = extract_rich_links(html);
        assert_eq!(links.len(), 4);
        assert_eq!(links[0].label, "Mumble 文档");
        assert_eq!(links[0].url, "https://mumble.info/docs?a=1&b=2");
        assert_eq!(links[1].label, "[IMG] Banner");
        assert_eq!(links[1].url, "https://cdn.example.com/pic.png");
        assert_eq!(links[2].url, "https://example.org/path_(1).png");
        assert_eq!(links[3].url, "mumble://voice.example.org/Room");

        // '<3' emoticon must NOT swallow subsequent bare URLs
        let heart = extract_rich_links("I <3 https://mumble.info and &amp;lt;foo");
        assert_eq!(heart.len(), 1);
        assert_eq!(heart[0].url, "https://mumble.info");

        // Single-pass unescaping must keep '&amp;lt;' literal '&lt;' rather than '<'
        let no_double = extract_rich_links("<a href=\"https://x.test/?a=1\">A&amp;lt;B</a>");
        assert_eq!(no_double[0].label, "A&lt;B");

        // Outgoing text with CJK directly adjacent to URL autolinks cleanly
        let out_cjk = format_outgoing_text_html("看https://example.com/demo?a=1吧", true);
        assert!(out_cjk.contains("<a href=\"https://example.com/demo?a=1\">https://example.com/demo?a=1</a>"));
    }

    #[test]
    fn dib_to_bmp_handles_cf_dibv5_header() {
        let mut dib = vec![0u8; 124 + 16];
        dib[0..4].copy_from_slice(&124u32.to_le_bytes()); // biSize = BITMAPV5HEADER
        dib[4..8].copy_from_slice(&2u32.to_le_bytes()); // width = 2
        dib[8..12].copy_from_slice(&2u32.to_le_bytes()); // height = 2
        dib[12..14].copy_from_slice(&1u16.to_le_bytes()); // planes = 1
        dib[14..16].copy_from_slice(&32u16.to_le_bytes()); // bpp = 32
        dib[16..20].copy_from_slice(&3u32.to_le_bytes()); // BI_BITFIELDS (masks already inside 124-byte header)
        let bmp = dib_to_bmp_bytes(&dib).expect("CF_DIBV5 should convert cleanly");
        assert_eq!(&bmp[0..2], b"BM");
        let pixel_offset = u32::from_le_bytes([bmp[10], bmp[11], bmp[12], bmp[13]]);
        assert_eq!(pixel_offset, 14 + 124);
        assert_eq!(bmp.len(), 14 + dib.len());
    }

    #[test]
    fn encode_chat_images_html_packs_multiple_images_and_parses_blocks() {
        let img1 = RgbaImage::from_pixel(32, 24, image::Rgba([220, 40, 40, 255]));
        let img2 = RgbaImage::from_pixel(24, 32, image::Rgba([40, 120, 220, 255]));
        let mut p1 = Vec::new();
        let mut p2 = Vec::new();
        PngEncoder::new(&mut p1)
            .write_image(img1.as_raw(), 32, 24, ExtendedColorType::Rgba8)
            .unwrap();
        PngEncoder::new(&mut p2)
            .write_image(img2.as_raw(), 24, 32, ExtendedColorType::Rgba8)
            .unwrap();

        let (html, thumbs) = encode_chat_images_html(&[p1, p2], "dual preview", true, 131_072)
            .expect("multi-image encoding succeeds");
        assert_eq!(thumbs.len(), 2);
        let blocks = parse_rich_markdown_blocks(&html, None, thumbs.len());
        assert_eq!(
            blocks.iter().filter(|b| b.kind == RichBlockKind::Image).count(),
            2
        );

        let md = "# Title\n> Quote line\n- Item 1\n```\nlet x = 1;\n```\n[Docs](https://mumble.info)";
        let md_blocks = parse_rich_markdown_blocks(md, Some("local note"), 0);
        assert!(md_blocks.iter().any(|b| b.kind == RichBlockKind::Heading && b.text == "Title"));
        assert!(md_blocks.iter().any(|b| b.kind == RichBlockKind::Quote));
        assert!(md_blocks.iter().any(|b| b.kind == RichBlockKind::ListItem));
        assert!(md_blocks.iter().any(|b| b.kind == RichBlockKind::Code));
        assert!(md_blocks.iter().any(|b| b.kind == RichBlockKind::Link && b.url.as_deref() == Some("https://mumble.info")));
        assert!(md_blocks.iter().any(|b| b.kind == RichBlockKind::Rule));
        assert!(md_blocks.iter().any(|b| b.kind == RichBlockKind::Paragraph && b.text == "local note"));
    }

    fn rgba_to_32bit_bmp(img: &RgbaImage) -> Vec<u8> {
        let (w, h) = img.dimensions();
        let pixel_bytes = (w as usize) * (h as usize) * 4;
        let mut dib = Vec::with_capacity(40 + pixel_bytes);
        dib.extend_from_slice(&40u32.to_le_bytes()); // BITMAPINFOHEADER
        dib.extend_from_slice(&(w as i32).to_le_bytes());
        dib.extend_from_slice(&(-(h as i32)).to_le_bytes()); // top-down
        dib.extend_from_slice(&1u16.to_le_bytes()); // planes
        dib.extend_from_slice(&32u16.to_le_bytes()); // bpp
        dib.extend_from_slice(&0u32.to_le_bytes()); // BI_RGB
        dib.extend_from_slice(&(pixel_bytes as u32).to_le_bytes());
        dib.extend_from_slice(&[0u8; 16]);
        for px in img.as_raw().as_chunks::<4>().0 {
            dib.extend_from_slice(&[px[2], px[1], px[0], px[3]]); // BGRA
        }
        dib_to_bmp_bytes(&dib).expect("32-bit BMP builds")
    }

    fn make_ui_screenshot(w: u32, h: u32) -> RgbaImage {
        RgbaImage::from_fn(w, h, |x, y| {
            if y < 48 {
                image::Rgba([242, 244, 248, 255])
            } else if x < 360 {
                let row = (y - 48) / 40;
                if row % 2 == 0 && (y - 48) % 40 < 28 && x > 24 && x < 300 {
                    image::Rgba([227, 238, 250, 255])
                } else {
                    image::Rgba([246, 247, 250, 255])
                }
            } else if y % 64 < 6 && x > 420 && x < 1400 {
                image::Rgba([31, 36, 45, 255])
            } else {
                image::Rgba([255, 255, 255, 255])
            }
        })
    }

    fn make_photo_like_rgba(w: u32, h: u32, transparent_corner: bool) -> RgbaImage {
        let mut seed: u32 = 0x1357_9BDF;
        let mut next_noise = || -> i32 {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            ((seed & 0x07) as i32) - 3
        };
        RgbaImage::from_fn(w, h, |x, y| {
            if transparent_corner && x < 120 && y < 120 {
                return image::Rgba([0, 0, 0, 0]);
            }
            let fx = x as f32 / w.max(1) as f32;
            let fy = y as f32 / h.max(1) as f32;
            let wave = ((fx * 28.0).sin() * (fy * 19.0).cos() * 48.0) as i32;
            let n = next_noise();
            let r = (fx * 210.0 + 20.0 + wave as f32 + n as f32).clamp(0.0, 255.0) as u8;
            let g = (fy * 190.0 + 30.0 - wave as f32 * 0.5 + n as f32).clamp(0.0, 255.0) as u8;
            let b = ((1.0 - fx) * 180.0 + fy * 60.0 + n as f32).clamp(0.0, 255.0) as u8;
            image::Rgba([r, g, b, 255])
        })
    }

    #[test]
    fn encode_chat_image_preserves_full_hd_opaque_rgba_screenshot_as_lossless_png() {
        let img = make_ui_screenshot(1920, 1080);
        let bmp = rgba_to_32bit_bmp(&img);
        assert!(bmp.len() > 7 * 1024 * 1024);

        let (html, decoded) = encode_chat_image_html(&bmp, "", true, 131_072)
            .expect("1080p opaque screenshot encodes within 128 KiB");
        assert!(html.len() <= 131_072, "html len {} exceeds limit", html.len());
        assert!(
            html.contains("data:image/png;base64,"),
            "expected lossless PNG for crisp UI screenshot"
        );
        assert_eq!((decoded.orig_width, decoded.orig_height), (1920, 1080));
        assert_eq!(decoded.width, CHAT_THUMB_MAX_DIM);
    }

    #[test]
    fn encode_chat_image_passthrough_keeps_1080p_png_verbatim() {
        let img = make_ui_screenshot(1920, 1080);
        let mut png = Vec::new();
        PngEncoder::new_with_quality(
            &mut png,
            PngCompressionType::Default,
            PngFilterType::Adaptive,
        )
        .write_image(img.as_raw(), 1920, 1080, ExtendedColorType::Rgba8)
        .unwrap();
        assert!(png.len() < 90_000, "test png unexpectedly large: {}", png.len());

        let (html, decoded) = encode_chat_image_html(&png, "", true, 131_072)
            .expect("1080p PNG passes through verbatim");
        assert!(html.len() <= 131_072);
        assert_eq!(decoded.raw_bytes, png);
        assert_eq!((decoded.orig_width, decoded.orig_height), (1920, 1080));
    }

    #[test]
    fn encode_chat_image_adaptive_jpeg_preserves_high_res_and_quality() {
        let img = make_photo_like_rgba(1920, 1080, false);
        let mut png = Vec::new();
        PngEncoder::new_with_quality(&mut png, PngCompressionType::Fast, PngFilterType::Sub)
            .write_image(img.as_raw(), 1920, 1080, ExtendedColorType::Rgba8)
            .unwrap();

        let (html_128k, dec_128k) = encode_chat_image_html(&png, "", true, 131_072)
            .expect("photo-like 1080p encodes within 128 KiB");
        assert!(html_128k.len() <= 131_072);
        assert!(html_128k.contains("data:image/jpeg;base64,"));
        assert!(
            dec_128k.orig_width >= 1024,
            "expected >=1024px wide JPEG under 128 KiB, got {}x{} ({} B)",
            dec_128k.orig_width,
            dec_128k.orig_height,
            dec_128k.raw_bytes.len()
        );

        let (html_unlim, dec_unlim) = encode_chat_image_html(&png, "", true, 0)
            .expect("photo-like 1080p encodes on unlimited server");
        assert!(html_unlim.len() <= 1_900_000);
        assert!(html_unlim.contains("data:image/jpeg;base64,"));
        assert_eq!((dec_unlim.orig_width, dec_unlim.orig_height), (1920, 1080));

        let (html_512k, dec_512k) = encode_chat_image_html(&png, "", true, 524_288)
            .expect("photo-like 1080p encodes within 512 KiB");
        assert!(html_512k.len() <= 524_288);
        assert!(html_512k.contains("data:image/jpeg;base64,"));
        assert_eq!((dec_512k.orig_width, dec_512k.orig_height), (1920, 1080));
    }

    #[test]
    fn encode_chat_image_transparent_jpeg_fallback_composites_over_white() {
        let mut seed: u32 = 0xCAFE_BABE;
        let mut next_byte = || -> u8 {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed & 0xFF) as u8
        };
        let img = RgbaImage::from_fn(1200, 800, |x, y| {
            if x < 120 && y < 120 {
                image::Rgba([0, 0, 0, 0])
            } else {
                image::Rgba([next_byte(), next_byte(), next_byte(), 255])
            }
        });
        let mut png = Vec::new();
        PngEncoder::new_with_quality(&mut png, PngCompressionType::Fast, PngFilterType::Sub)
            .write_image(img.as_raw(), 1200, 800, ExtendedColorType::Rgba8)
            .unwrap();

        let (html, decoded) = encode_chat_image_html(&png, "", true, 45_000)
            .expect("transparent noisy image falls back to JPEG under tight budget");
        assert!(html.len() <= 45_000);
        assert!(html.contains("data:image/jpeg;base64,"));

        let out_jpg = image::load_from_memory(&decoded.raw_bytes)
            .expect("emitted JPEG decodes")
            .to_rgb8();
        let px = out_jpg.get_pixel(0, 0);
        assert!(
            px[0] >= 245 && px[1] >= 245 && px[2] >= 245,
            "transparent corner should composite onto white, got {:?}",
            px
        );
    }

    #[test]
    fn decode_chat_image_accepts_large_uncompressed_bmp_over_4mb() {
        let img = RgbaImage::from_pixel(1600, 900, image::Rgba([30, 90, 180, 255]));
        let bmp = rgba_to_32bit_bmp(&img);
        assert!(bmp.len() > 5 * 1024 * 1024);

        let decoded = decode_chat_image(&bmp, CHAT_THUMB_MAX_DIM, Some("bmp"))
            .expect("5.76 MB BMP should decode cleanly");
        assert_eq!((decoded.orig_width, decoded.orig_height), (1600, 900));
        assert_eq!(decoded.width, CHAT_THUMB_MAX_DIM);
    }

    #[test]
    fn rich_markdown_html_roundtrip_and_xss_safety() {
        assert!(rich_markdown_to_mumble_html("   \n\t ").is_empty());
        assert!(!html_has_complex_markup("<h3>Title</h3><p>Hello</p>"));
        assert!(html_has_complex_markup("<p><img src=\"data:image/png;base64,abc\"/></p>"));
        assert!(html_has_complex_markup("<span style=\"color:red\">hi</span>"));

        let md = "# 频道公告\n\n第一行 <script>alert(1)</script>\n第二行 **加粗** *斜体* `code`\n\n> 引用提示\n\n- 条目 A\n- [文档](https://mumble.info/docs)\n\n---\n\n```\nfn main() {}\n```";
        let html = rich_markdown_to_mumble_html(md);
        assert!(html.contains("<h1>频道公告</h1>"));
        assert!(html.contains("&lt;script&gt;alert(1)&lt;/script&gt;"));
        assert!(html.contains("<br/>"));
        assert!(html.contains("<b>加粗</b>"));
        assert!(html.contains("<i>斜体</i>"));
        assert!(html.contains("<code>code</code>"));
        assert!(html.contains("<blockquote>引用提示</blockquote>"));
        assert!(html.contains("<ul><li>条目 A</li><li><a href=\"https://mumble.info/docs\">文档</a></li></ul>"));
        assert!(html.contains("<hr/>"));
        assert!(html.contains("<pre><code>fn main() {}</code></pre>"));

        let back = html_to_rich_markdown(&html);
        assert!(back.contains("# 频道公告"));
        assert!(back.contains("> 引用提示"));
        assert!(back.contains("- 条目 A"));
        assert!(back.contains("[文档](https://mumble.info/docs)"));
        assert!(back.contains("---"));
        assert!(back.contains("```\nfn main() {}\n```"));

        let blocks = parse_rich_markdown_blocks(&html, None, 0);
        assert!(blocks.iter().any(|b| b.kind == RichBlockKind::Heading && b.text == "频道公告"));
        assert!(blocks.iter().any(|b| b.kind == RichBlockKind::Quote));
        assert!(blocks.iter().any(|b| b.kind == RichBlockKind::ListItem));
        assert!(blocks.iter().any(|b| b.kind == RichBlockKind::Code));
        assert!(blocks.iter().any(|b| b.kind == RichBlockKind::Link && b.url.as_deref() == Some("https://mumble.info/docs")));
    }

    #[test]
    fn rich_editor_image_roundtrip_qt_escape_and_xss_safety() {
        let img = RgbaImage::from_pixel(16, 12, image::Rgba([220, 80, 40, 255]));
        let mut png = Vec::new();
        PngEncoder::new_with_quality(&mut png, PngCompressionType::Fast, PngFilterType::NoFilter)
            .write_image(img.as_raw(), 16, 12, ExtendedColorType::Rgba8)
            .unwrap();

        let (uri, decoded) = encode_embedded_image_data_uri(&png, true, 65_536)
            .expect("valid PNG encodes to data URI");
        assert!(uri.starts_with("data:image/png;base64,"));
        assert_eq!((decoded.orig_width, decoded.orig_height), (16, 12));
        assert!(encode_embedded_image_data_uri(&png, false, 65_536).is_err());

        // Simulate Qt percent-escaped base64 payload (+, /, = escaped)
        let b64 = uri.split_once(";base64,").unwrap().1;
        let qt_b64 = b64
            .replace('+', "%2B")
            .replace('/', "%2F")
            .replace('=', "%3D");
        let html_in = format!(
            "<h3>Title</h3><p><img src=\"data:image/png;base64,{qt_b64}\" alt=\"banner\"/></p><p><img src=\"https://example.com/a.png\" alt=\"remote\"/></p>"
        );

        let (tokenized, extracted) = extract_rich_editor_images(&html_in);
        assert_eq!(extracted.len(), 1);
        assert_eq!(extracted[0].id, 1);
        assert_eq!(extracted[0].alt, "banner");
        assert!(tokenized.contains("rustle-img:1"));
        assert!(!tokenized.contains("data:image/"));
        assert!(!html_has_complex_markup_for_editor(&tokenized));

        let md = html_to_rich_markdown(&tokenized);
        assert!(md.contains("![banner](rustle-img:1)"));
        assert!(md.contains("![remote](https://example.com/a.png)"));

        // Plain Markdown standalone remote image becomes MediaLink without raw paragraph dupe
        let plain_blocks = parse_rich_markdown_blocks("![remote](https://example.com/a.png)", None, 0);
        assert_eq!(plain_blocks.len(), 1);
        assert_eq!(plain_blocks[0].kind, RichBlockKind::MediaLink);
        assert_eq!(plain_blocks[0].url.as_deref(), Some("https://example.com/a.png"));

        let html_out = rich_markdown_to_mumble_html(&md);
        assert!(html_out.contains("<img src=\"rustle-img:1\" alt=\"banner\"/>"));
        assert!(html_out.contains("<img src=\"https://example.com/a.png\" alt=\"remote\"/>"));

        let expanded = expand_rich_editor_images(&html_out, &extracted);
        assert!(expanded.contains("data:image/png;base64,"));
        let decoded_imgs = extract_inline_chat_images(&expanded);
        assert_eq!(decoded_imgs.len(), 1);
        let blocks = parse_rich_markdown_blocks(&expanded, None, decoded_imgs.len());
        assert!(blocks.iter().any(|b| b.kind == RichBlockKind::Image && b.image_index == Some(0)));
        assert!(blocks.iter().any(|b| b.kind == RichBlockKind::MediaLink && b.url.as_deref() == Some("https://example.com/a.png")));

        // XSS rejection
        let unsafe_html = rich_markdown_to_mumble_html(
            "![x](javascript:alert(1)) ![y](data:text/html;base64,PHNjcmlwdD4=)",
        );
        assert!(!unsafe_html.contains("<img"));

        // Exact numeric ID boundary for expand and strip
        let mut im10 = extracted[0].clone();
        im10.id = 10;
        im10.data_uri = "data:image/png;base64,TEN".to_owned();
        let multi = "![a](rustle-img:1)\n\n![b](rustle-img:10)";
        let stripped = strip_rich_editor_image_refs(multi, 1);
        assert!(!stripped.contains("rustle-img:1)"));
        assert!(stripped.contains("![b](rustle-img:10)"));

        let multi_html = "<img src=\"rustle-img:1\"/><img src=\"rustle-img:10\"/>";
        let expanded_multi = expand_rich_editor_images(multi_html, &[extracted[0].clone(), im10]);
        assert!(expanded_multi.contains(&extracted[0].data_uri));
        assert!(expanded_multi.contains("data:image/png;base64,TEN"));
        let stripped_html = strip_rich_editor_image_refs(multi_html, 1);
        assert_eq!(stripped_html, "<img src=\"rustle-img:10\"/>");
    }

    #[test]
    fn rich_markdown_extended_syntax_and_inline_links_work() {
        let md = "## Checklist\n\nIntro with **bold**, ~~old~~, <u>note</u>, and [Docs](https://mumble.info/docs).\n\n- [ ] Todo item\n- [x] Done item\n\n1. First step\n2. Second step\n\n[Standalone](https://github.com/Pycnocline/rustle)";
        let html = rich_markdown_to_mumble_html(md);
        assert!(html.contains("<h2>Checklist</h2>"));
        assert!(html.contains("<del>old</del>"));
        assert!(html.contains("<u>note</u>"));
        assert!(html.contains("<li>☐ Todo item</li>"));
        assert!(html.contains("<li>☑ Done item</li>"));
        assert!(html.contains("<ol><li>First step</li><li>Second step</li></ol>"));

        let back = html_to_rich_markdown(&html);
        assert!(back.contains("~~old~~"));
        assert!(back.contains("<u>note</u>"));
        assert!(back.contains("- [ ] Todo item"));
        assert!(back.contains("- [x] Done item"));
        assert!(back.contains("1. First step"));
        assert!(back.contains("2. Second step"));

        let blocks = parse_rich_markdown_blocks(&html, None, 0);
        let para = blocks
            .iter()
            .find(|b| b.kind == RichBlockKind::Paragraph)
            .expect("intro paragraph");
        assert!(para.has_inline_link);
        let imd = para.inline_md.as_deref().unwrap_or("");
        assert!(imd.contains("**bold**"), "got: {imd}");
        assert!(imd.contains("~~old~~"), "got: {imd}");
        assert!(imd.contains("<u>note</u>"), "got: {imd}");
        assert!(imd.contains("[Docs](https://mumble.info/docs)"), "got: {imd}");
        assert!(blocks.iter().any(|b| b.kind == RichBlockKind::TaskItem && !b.task_checked && b.text == "Todo item"));
        assert!(blocks.iter().any(|b| b.kind == RichBlockKind::TaskItem && b.task_checked && b.text == "Done item"));
        assert!(blocks.iter().any(|b| b.kind == RichBlockKind::OrderedListItem && b.list_index == 1 && b.text == "First step"));
        assert!(blocks.iter().any(|b| b.kind == RichBlockKind::OrderedListItem && b.list_index == 2 && b.text == "Second step"));
        assert!(blocks.iter().any(|b| b.kind == RichBlockKind::Link && b.url.as_deref() == Some("https://github.com/Pycnocline/rustle")));

        // Plain Markdown parsing matches HTML parsing for inline/task/ordered blocks
        let plain_blocks = parse_rich_markdown_blocks(md, None, 0);
        assert!(plain_blocks.iter().any(|b| b.kind == RichBlockKind::Paragraph && b.has_inline_link));
        assert!(plain_blocks.iter().any(|b| b.kind == RichBlockKind::TaskItem && b.task_checked));
        assert!(plain_blocks.iter().any(|b| b.kind == RichBlockKind::OrderedListItem && b.list_index == 2));
        assert!(plain_blocks.iter().any(|b| b.kind == RichBlockKind::Link && b.url.as_deref() == Some("https://github.com/Pycnocline/rustle")));
    }
}
