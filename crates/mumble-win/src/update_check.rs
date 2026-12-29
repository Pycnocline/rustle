use std::path::PathBuf;

pub const REPO_URL: &str = "https://github.com/Pycnocline/rustle";
pub const RELEASES_URL: &str = "https://github.com/Pycnocline/rustle/releases";
const DOWNLOAD_URL_PREFIX: &str = "https://github.com/Pycnocline/rustle/releases/download/";
const LATEST_API_URL: &str = "https://api.github.com/repos/Pycnocline/rustle/releases/latest";
const LATEST_WEB_URL: &str = "https://github.com/Pycnocline/rustle/releases/latest";
const MAX_RESPONSE_BYTES: usize = 256 * 1024;
const MAX_CHECKSUMS_BYTES: usize = 64 * 1024;
const MAX_UPDATE_BYTES: usize = 128 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReleaseAssetInfo {
    pub name: String,
    pub download_url: String,
    pub size: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UpdateCheckOutcome {
    UpToDate {
        current: String,
        latest: String,
    },
    UpdateAvailable {
        current: String,
        latest: String,
        url: String,
        zip_asset: Option<ReleaseAssetInfo>,
        checksums_asset: Option<ReleaseAssetInfo>,
    },
    Failed(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UpdateProgress {
    FetchingChecksums,
    Downloading { downloaded: u64, total: u64 },
    Verifying,
    Extracting,
    Applying,
}

#[derive(Debug, Clone)]
pub struct StagedUpdate {
    pub version: String,
    pub exe_bytes: Vec<u8>,
    pub zip_name: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UpdateApplyResult {
    Restarting,
    DownloadedToDir(PathBuf),
}

/// Parses `v1.2.3` or `1.2.3-rc1` into `(major, minor, patch, is_stable)`.
pub fn parse_semver(raw: &str) -> Option<(u32, u32, u32, bool)> {
    let trimmed = raw.trim();
    let stripped = trimmed
        .strip_prefix('v')
        .or_else(|| trimmed.strip_prefix('V'))
        .unwrap_or(trimmed);
    let (core, pre) = match stripped.split_once('-') {
        Some((c, p)) => (c, Some(p)),
        None => (stripped, None),
    };
    let core = core.split_once('+').map_or(core, |(c, _)| c);
    let mut parts = core.split('.');
    let major = parts.next()?.parse::<u32>().ok()?;
    let minor = parts.next()?.parse::<u32>().ok()?;
    let patch = parts.next().map_or(Ok(0), |s| s.parse::<u32>()).ok()?;
    if parts.next().is_some() {
        return None;
    }
    Some((major, minor, patch, pre.is_none()))
}

fn parse_json_string_literal(s: &str) -> Option<(String, usize)> {
    let bytes = s.as_bytes();
    if bytes.first() != Some(&b'"') {
        return None;
    }
    let mut out = String::new();
    let mut i = 1usize;
    while i < bytes.len() {
        let ch = s[i..].chars().next()?;
        i += ch.len_utf8();
        match ch {
            '"' => return Some((out, i)),
            '\\' => {
                let esc = s[i..].chars().next()?;
                i += esc.len_utf8();
                match esc {
                    '"' => out.push('"'),
                    '\\' => out.push('\\'),
                    '/' => out.push('/'),
                    'b' => out.push('\x08'),
                    'f' => out.push('\x0c'),
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    'u' => {
                        let hex = s.get(i..i + 4)?;
                        let code = u32::from_str_radix(hex, 16).ok()?;
                        i += 4;
                        if let Some(c) = char::from_u32(code) {
                            out.push(c);
                        }
                    }
                    other => out.push(other),
                }
            }
            other => out.push(other),
        }
    }
    None
}

fn parse_json_u64(s: &str) -> Option<(u64, usize)> {
    let end = s.bytes().take_while(|b| b.is_ascii_digit()).count();
    if end == 0 {
        return None;
    }
    let val = s[..end].parse::<u64>().ok()?;
    Some((val, end))
}

fn skip_json_value(s: &str) -> Option<usize> {
    let trimmed = s.trim_start();
    let lead = s.len() - trimmed.len();
    let first = trimmed.as_bytes().first()?;
    match first {
        b'"' => {
            let (_, used) = parse_json_string_literal(trimmed)?;
            Some(lead + used)
        }
        b'{' | b'[' => {
            let mut depth = 0usize;
            let mut i = 0usize;
            let mut in_str = false;
            let mut esc = false;
            while i < trimmed.len() {
                let b = trimmed.as_bytes()[i];
                if in_str {
                    if esc {
                        esc = false;
                    } else if b == b'\\' {
                        esc = true;
                    } else if b == b'"' {
                        in_str = false;
                    }
                } else {
                    match b {
                        b'"' => in_str = true,
                        b'{' | b'[' => depth += 1,
                        b'}' | b']' => {
                            depth = depth.checked_sub(1)?;
                            if depth == 0 {
                                return Some(lead + i + 1);
                            }
                        }
                        _ => {}
                    }
                }
                i += 1;
            }
            None
        }
        _ => {
            let end = trimmed
                .find([',', '}', ']', '\n', '\r', ' ', '\t'])
                .unwrap_or(trimmed.len());
            (end > 0).then_some(lead + end)
        }
    }
}

fn find_top_level_field_slice<'a>(json: &'a str, key: &str) -> Option<&'a str> {
    let mut s = json.trim_start().strip_prefix('{')?;
    loop {
        s = s.trim_start();
        if s.starts_with('}') || s.is_empty() {
            return None;
        }
        let (field_name, used) = parse_json_string_literal(s)?;
        s = s[used..].trim_start().strip_prefix(':')?.trim_start();
        let val_used = skip_json_value(s)?;
        if field_name == key {
            return Some(&s[..val_used]);
        }
        s = s[val_used..].trim_start();
        s = s.strip_prefix(',')?;
    }
}

/// Extracts a top-level JSON string field (ignoring matching keys inside nested objects/arrays).
pub fn extract_json_string_field(json: &str, key: &str) -> Option<String> {
    let val = find_top_level_field_slice(json, key)?;
    let (parsed, _) = parse_json_string_literal(val.trim_start())?;
    Some(parsed)
}

fn parse_single_asset_object(obj: &str) -> Option<ReleaseAssetInfo> {
    let mut s = obj.trim_start().strip_prefix('{')?;
    let mut name: Option<String> = None;
    let mut download_url: Option<String> = None;
    let mut size: u64 = 0;

    loop {
        s = s.trim_start();
        if s.starts_with('}') || s.is_empty() {
            break;
        }
        let (field, used) = parse_json_string_literal(s)?;
        s = s[used..].trim_start().strip_prefix(':')?.trim_start();
        match field.as_str() {
            "name" => {
                let (v, n) = parse_json_string_literal(s)?;
                name = Some(v);
                s = s[n..].trim_start();
            }
            "browser_download_url" => {
                let (v, n) = parse_json_string_literal(s)?;
                download_url = Some(v);
                s = s[n..].trim_start();
            }
            "size" => {
                if let Some((v, n)) = parse_json_u64(s) {
                    size = v;
                    s = s[n..].trim_start();
                } else {
                    let n = skip_json_value(s)?;
                    s = s[n..].trim_start();
                }
            }
            _ => {
                let n = skip_json_value(s)?;
                s = s[n..].trim_start();
            }
        }
        if let Some(rest) = s.strip_prefix(',') {
            s = rest;
        } else {
            break;
        }
    }

    let name = name?;
    let download_url = download_url?;
    if !download_url.starts_with(DOWNLOAD_URL_PREFIX) {
        return None;
    }
    Some(ReleaseAssetInfo {
        name,
        download_url,
        size,
    })
}

/// Extracts GitHub release assets whose download URL strictly points to this repository's releases.
pub fn extract_release_assets(json: &str) -> Vec<ReleaseAssetInfo> {
    let Some(arr_slice) = find_top_level_field_slice(json, "assets") else {
        return Vec::new();
    };
    let Some(mut s) = arr_slice.trim_start().strip_prefix('[') else {
        return Vec::new();
    };
    let mut out = Vec::new();
    loop {
        s = s.trim_start();
        if s.starts_with(']') || s.is_empty() {
            break;
        }
        let Some(used) = skip_json_value(s) else {
            break;
        };
        let elem = &s[..used];
        if elem.trim_start().starts_with('{')
            && let Some(asset) = parse_single_asset_object(elem)
        {
            out.push(asset);
        }
        s = s[used..].trim_start();
        if let Some(rest) = s.strip_prefix(',') {
            s = rest;
        } else {
            break;
        }
    }
    out
}

pub fn sanitize_release_url(url: Option<&str>) -> String {
    match url.map(str::trim) {
        Some(u) if u.starts_with("https://github.com/Pycnocline/rustle/releases/") => u.to_owned(),
        _ => RELEASES_URL.to_owned(),
    }
}

pub fn parse_https_url(url: &str) -> Result<(String, u16, String), String> {
    let trimmed = url.trim();
    if trimmed.chars().any(|c| c.is_control() || c.is_whitespace()) {
        return Err("invalid characters in URL".to_owned());
    }
    let rest = trimmed
        .strip_prefix("https://")
        .ok_or_else(|| "only https:// URLs are allowed".to_owned())?;
    let (authority, path) = match rest.find('/') {
        Some(i) => (&rest[..i], rest[i..].to_owned()),
        None => (rest, "/".to_owned()),
    };
    if authority.is_empty() || authority.contains('@') {
        return Err("invalid URL authority".to_owned());
    }
    let (host, port) = if let Some((h, p_str)) = authority.rsplit_once(':') {
        if h.is_empty() || h.contains(':') {
            return Err("invalid URL host".to_owned());
        }
        let port = p_str
            .parse::<u16>()
            .map_err(|_| "invalid URL port".to_owned())?;
        (h.to_owned(), port)
    } else {
        (authority.to_owned(), 443u16)
    };
    if host.is_empty() {
        return Err("empty URL host".to_owned());
    }
    Ok((host, port, path))
}

pub fn parse_sha256sums(text: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let split = trimmed
            .split_once("  ")
            .or_else(|| trimmed.split_once(" *"))
            .or_else(|| trimmed.split_once(' '));
        let Some((hash_raw, file_raw)) = split else {
            continue;
        };
        let hash = hash_raw.trim().to_ascii_lowercase();
        let file = file_raw.trim().trim_start_matches('*').trim();
        if hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_hexdigit()) && !file.is_empty() {
            out.push((file.to_owned(), hash));
        }
    }
    out
}

pub fn find_expected_sha256<'a>(sums: &'a [(String, String)], filename: &str) -> Option<&'a str> {
    let target_lower = filename.to_ascii_lowercase();
    for (name, hash) in sums {
        let base = name.rsplit(['/', '\\']).next().unwrap_or(name);
        if name.eq_ignore_ascii_case(&target_lower) || base.eq_ignore_ascii_case(&target_lower) {
            return Some(hash.as_str());
        }
    }
    None
}

pub fn parse_release_response(current_version: &str, body: &str) -> UpdateCheckOutcome {
    let Some(raw_tag) = extract_json_string_field(body, "tag_name") else {
        return UpdateCheckOutcome::Failed("missing tag_name".to_owned());
    };
    let latest_clean = raw_tag
        .trim()
        .strip_prefix('v')
        .or_else(|| raw_tag.trim().strip_prefix('V'))
        .unwrap_or(raw_tag.trim())
        .to_owned();
    let current_clean = current_version
        .trim()
        .strip_prefix('v')
        .or_else(|| current_version.trim().strip_prefix('V'))
        .unwrap_or(current_version.trim())
        .to_owned();

    let (Some(cur_ver), Some(lat_ver)) = (parse_semver(&current_clean), parse_semver(&latest_clean))
    else {
        return UpdateCheckOutcome::Failed(format!("invalid version tag: {raw_tag}"));
    };
    if lat_ver > cur_ver {
        let html_url = extract_json_string_field(body, "html_url");
        let assets = extract_release_assets(body);
        let zip_asset = assets
            .iter()
            .find(|a| {
                let n = a.name.to_ascii_lowercase();
                n.starts_with("rustle-") && n.ends_with("-windows-x86_64.zip")
            })
            .cloned();
        let checksums_asset = assets
            .iter()
            .find(|a| a.name.eq_ignore_ascii_case("SHA256SUMS.txt"))
            .cloned();
        UpdateCheckOutcome::UpdateAvailable {
            current: current_clean,
            latest: latest_clean,
            url: sanitize_release_url(html_url.as_deref()),
            zip_asset,
            checksums_asset,
        }
    } else {
        UpdateCheckOutcome::UpToDate {
            current: current_clean,
            latest: latest_clean,
        }
    }
}

/// Parses the lightweight JSON returned by `https://github.com/<owner>/<repo>/releases/latest`
/// when requested with `Accept: application/json` (avoids REST API 60/hr unauthenticated rate limits).
pub fn parse_web_release_response(current_version: &str, body: &str) -> UpdateCheckOutcome {
    let Some(raw_tag_raw) = extract_json_string_field(body, "tag_name") else {
        return UpdateCheckOutcome::Failed("missing tag_name".to_owned());
    };
    let raw_tag = raw_tag_raw.trim();
    if raw_tag.is_empty()
        || raw_tag
            .chars()
            .any(|c| matches!(c, '/' | '\\' | '?' | '#') || c.is_whitespace() || c.is_control())
    {
        return UpdateCheckOutcome::Failed(format!("invalid version tag: {raw_tag}"));
    }
    let latest_clean = raw_tag
        .strip_prefix('v')
        .or_else(|| raw_tag.strip_prefix('V'))
        .unwrap_or(raw_tag)
        .to_owned();
    let current_clean = current_version
        .trim()
        .strip_prefix('v')
        .or_else(|| current_version.trim().strip_prefix('V'))
        .unwrap_or(current_version.trim())
        .to_owned();

    let (Some(cur_ver), Some(lat_ver)) = (parse_semver(&current_clean), parse_semver(&latest_clean))
    else {
        return UpdateCheckOutcome::Failed(format!("invalid version tag: {raw_tag}"));
    };
    if lat_ver > cur_ver {
        let zip_name = format!("rustle-v{latest_clean}-windows-x86_64.zip");
        UpdateCheckOutcome::UpdateAvailable {
            current: current_clean,
            latest: latest_clean,
            url: format!("https://github.com/Pycnocline/rustle/releases/tag/{raw_tag}"),
            zip_asset: Some(ReleaseAssetInfo {
                download_url: format!("{DOWNLOAD_URL_PREFIX}{raw_tag}/{zip_name}"),
                name: zip_name,
                size: 0,
            }),
            checksums_asset: Some(ReleaseAssetInfo {
                name: "SHA256SUMS.txt".to_owned(),
                download_url: format!("{DOWNLOAD_URL_PREFIX}{raw_tag}/SHA256SUMS.txt"),
                size: 0,
            }),
        }
    } else {
        UpdateCheckOutcome::UpToDate {
            current: current_clean,
            latest: latest_clean,
        }
    }
}

#[cfg(windows)]
enum WinHttpFailure {
    Transport(String),
    Fatal(String),
}

#[cfg(windows)]
fn download_https_once_with_access_type(
    access_type: windows::Win32::Networking::WinHttp::WINHTTP_ACCESS_TYPE,
    url: &str,
    accept: &str,
    expected_size: u64,
    max_bytes: usize,
    cancel: Option<&std::sync::atomic::AtomicBool>,
    mut on_progress: impl FnMut(u64, u64),
) -> Result<Vec<u8>, WinHttpFailure> {
    use std::ffi::c_void;
    use std::sync::atomic::Ordering;
    use windows::Win32::Foundation::GetLastError;
    use windows::Win32::Networking::WinHttp::{
        WINHTTP_FLAG_SECURE, WINHTTP_OPTION_REDIRECT_POLICY, WINHTTP_OPTION_REDIRECT_POLICY_NEVER,
        WINHTTP_QUERY_CONTENT_LENGTH, WINHTTP_QUERY_FLAG_NUMBER, WINHTTP_QUERY_LOCATION,
        WINHTTP_QUERY_STATUS_CODE, WinHttpCloseHandle, WinHttpConnect, WinHttpOpen,
        WinHttpOpenRequest, WinHttpQueryHeaders, WinHttpReadData, WinHttpReceiveResponse,
        WinHttpSendRequest, WinHttpSetOption, WinHttpSetTimeouts,
    };
    use windows::core::PCWSTR;

    struct WinHttpHandle(*mut c_void);
    impl Drop for WinHttpHandle {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    let _ = WinHttpCloseHandle(self.0);
                }
            }
        }
    }

    let is_cancelled = || cancel.is_some_and(|c| c.load(Ordering::Relaxed));
    let to_wide = |s: &str| -> Vec<u16> { s.encode_utf16().chain(std::iter::once(0)).collect() };
    let ua = to_wide(&format!("Rustle/{}", env!("CARGO_PKG_VERSION")));
    let verb = to_wide("GET");
    let accept_hdr = to_wide(&format!("Accept: {accept}\r\n"));

    unsafe {
        let session_raw = WinHttpOpen(
            PCWSTR(ua.as_ptr()),
            access_type,
            PCWSTR::null(),
            PCWSTR::null(),
            0,
        );
        if session_raw.is_null() {
            return Err(WinHttpFailure::Transport(format!(
                "WinHttpOpen({})",
                GetLastError().0
            )));
        }
        let session = WinHttpHandle(session_raw);
        let _ = WinHttpSetTimeouts(session.0, 15_000, 15_000, 15_000, 60_000);

        let mut current_url = url.to_owned();
        let mut redirects = 0u8;
        loop {
            if is_cancelled() {
                return Err(WinHttpFailure::Fatal("cancelled".to_owned()));
            }
            let (host_str, port, path_str) =
                parse_https_url(&current_url).map_err(WinHttpFailure::Fatal)?;
            let host = to_wide(&host_str);
            let path = to_wide(&path_str);

            let conn_raw = WinHttpConnect(session.0, PCWSTR(host.as_ptr()), port, 0);
            if conn_raw.is_null() {
                return Err(WinHttpFailure::Transport(format!(
                    "WinHttpConnect({})",
                    GetLastError().0
                )));
            }
            let conn = WinHttpHandle(conn_raw);

            let req_raw = WinHttpOpenRequest(
                conn.0,
                PCWSTR(verb.as_ptr()),
                PCWSTR(path.as_ptr()),
                PCWSTR::null(),
                PCWSTR::null(),
                std::ptr::null(),
                WINHTTP_FLAG_SECURE,
            );
            if req_raw.is_null() {
                return Err(WinHttpFailure::Transport(format!(
                    "WinHttpOpenRequest({})",
                    GetLastError().0
                )));
            }
            let req = WinHttpHandle(req_raw);

            let policy_bytes = WINHTTP_OPTION_REDIRECT_POLICY_NEVER.to_ne_bytes();
            let _ = WinHttpSetOption(
                Some(req.0 as *const c_void),
                WINHTTP_OPTION_REDIRECT_POLICY,
                Some(&policy_bytes),
            );

            if let Err(err) = WinHttpSendRequest(
                req.0,
                Some(&accept_hdr[..accept_hdr.len() - 1]),
                None,
                0,
                0,
                0,
            ) {
                return Err(WinHttpFailure::Transport(format!(
                    "WinHttpSendRequest({:#x})",
                    err.code().0
                )));
            }
            if let Err(err) = WinHttpReceiveResponse(req.0, std::ptr::null_mut()) {
                return Err(WinHttpFailure::Transport(format!(
                    "WinHttpReceiveResponse({:#x})",
                    err.code().0
                )));
            }

            let mut status_code: u32 = 0;
            let mut status_size = std::mem::size_of::<u32>() as u32;
            if let Err(err) = WinHttpQueryHeaders(
                req.0,
                WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                PCWSTR::null(),
                Some((&mut status_code as *mut u32).cast::<c_void>()),
                &mut status_size,
                std::ptr::null_mut(),
            ) {
                return Err(WinHttpFailure::Transport(format!(
                    "WinHttpQueryHeaders({:#x})",
                    err.code().0
                )));
            }

            if matches!(status_code, 301 | 302 | 307 | 308) {
                redirects += 1;
                if redirects > 6 {
                    return Err(WinHttpFailure::Fatal("too many HTTP redirects".to_owned()));
                }
                let mut needed_bytes: u32 = 0;
                let _ = WinHttpQueryHeaders(
                    req.0,
                    WINHTTP_QUERY_LOCATION,
                    PCWSTR::null(),
                    None,
                    &mut needed_bytes,
                    std::ptr::null_mut(),
                );
                if needed_bytes == 0 || needed_bytes > 16_384 {
                    return Err(WinHttpFailure::Fatal(format!(
                        "HTTP {status_code} redirect missing Location"
                    )));
                }
                let mut loc_buf = vec![0u16; (needed_bytes as usize).div_ceil(2)];
                if let Err(err) = WinHttpQueryHeaders(
                    req.0,
                    WINHTTP_QUERY_LOCATION,
                    PCWSTR::null(),
                    Some(loc_buf.as_mut_ptr().cast::<c_void>()),
                    &mut needed_bytes,
                    std::ptr::null_mut(),
                ) {
                    return Err(WinHttpFailure::Fatal(format!(
                        "HTTP {status_code} Location({:#x})",
                        err.code().0
                    )));
                }
                let nul_pos = loc_buf
                    .iter()
                    .position(|&c| c == 0)
                    .unwrap_or(loc_buf.len());
                let loc = String::from_utf16_lossy(&loc_buf[..nul_pos]);
                let loc_trimmed = loc.trim();
                current_url = if loc_trimmed.starts_with('/') {
                    let port_suffix = if port == 443 {
                        String::new()
                    } else {
                        format!(":{port}")
                    };
                    format!("https://{host_str}{port_suffix}{loc_trimmed}")
                } else {
                    loc_trimmed.to_owned()
                };
                // Refuse non-HTTPS redirect downgrades.
                let _ = parse_https_url(&current_url).map_err(WinHttpFailure::Fatal)?;
                continue;
            }

            if status_code != 200 {
                return Err(WinHttpFailure::Fatal(format!("HTTP {status_code}")));
            }

            let mut content_len: u32 = 0;
            let mut cl_size = std::mem::size_of::<u32>() as u32;
            let total = if WinHttpQueryHeaders(
                req.0,
                WINHTTP_QUERY_CONTENT_LENGTH | WINHTTP_QUERY_FLAG_NUMBER,
                PCWSTR::null(),
                Some((&mut content_len as *mut u32).cast::<c_void>()),
                &mut cl_size,
                std::ptr::null_mut(),
            )
            .is_ok()
                && content_len > 0
            {
                u64::from(content_len)
            } else {
                expected_size
            };

            if total > max_bytes as u64 {
                return Err(WinHttpFailure::Fatal(format!(
                    "download exceeds size limit ({total} > {max_bytes})"
                )));
            }

            let mut body = Vec::with_capacity((total as usize).min(max_bytes).min(4 * 1024 * 1024));
            let mut buf = vec![0u8; 64 * 1024];
            loop {
                if is_cancelled() {
                    return Err(WinHttpFailure::Fatal("cancelled".to_owned()));
                }
                let mut read: u32 = 0;
                let remaining = max_bytes.saturating_sub(body.len());
                if remaining == 0 {
                    return Err(WinHttpFailure::Fatal(
                        "download exceeds maximum allowed size".to_owned(),
                    ));
                }
                let want = buf.len().min(remaining) as u32;
                if let Err(err) = WinHttpReadData(
                    req.0,
                    buf.as_mut_ptr().cast::<c_void>(),
                    want,
                    &mut read,
                ) {
                    return Err(WinHttpFailure::Transport(format!(
                        "WinHttpReadData({:#x})",
                        err.code().0
                    )));
                }
                if read == 0 {
                    break;
                }
                body.extend_from_slice(&buf[..read as usize]);
                on_progress(body.len() as u64, total.max(body.len() as u64));
            }
            return Ok(body);
        }
    }
}

#[cfg(windows)]
pub(crate) fn download_https_bytes_cancellable(
    url: &str,
    accept: &str,
    expected_size: u64,
    max_bytes: usize,
    cancel: Option<&std::sync::atomic::AtomicBool>,
    mut on_progress: impl FnMut(u64, u64),
) -> Result<Vec<u8>, String> {
    use windows::Win32::Networking::WinHttp::{
        WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, WINHTTP_ACCESS_TYPE_NO_PROXY,
    };

    match download_https_once_with_access_type(
        WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY,
        url,
        accept,
        expected_size,
        max_bytes,
        cancel,
        &mut on_progress,
    ) {
        Ok(bytes) => Ok(bytes),
        Err(WinHttpFailure::Fatal(err)) => Err(err),
        Err(WinHttpFailure::Transport(auto_err)) => match download_https_once_with_access_type(
            WINHTTP_ACCESS_TYPE_NO_PROXY,
            url,
            accept,
            expected_size,
            max_bytes,
            cancel,
            &mut on_progress,
        ) {
            Ok(bytes) => Ok(bytes),
            Err(WinHttpFailure::Transport(direct_err) | WinHttpFailure::Fatal(direct_err)) => {
                Err(format!("{auto_err}; direct: {direct_err}"))
            }
        },
    }
}

#[cfg(not(windows))]
pub(crate) fn download_https_bytes_cancellable(
    url: &str,
    accept: &str,
    expected_size: u64,
    max_bytes: usize,
    cancel: Option<&std::sync::atomic::AtomicBool>,
    mut on_progress: impl FnMut(u64, u64),
) -> Result<Vec<u8>, String> {
    use std::io::Read;
    use std::process::{Command, Stdio};
    use std::sync::atomic::Ordering;

    let _ = parse_https_url(url)?;
    let ua_header = format!("User-Agent: Rustle/{}", env!("CARGO_PKG_VERSION"));
    let accept_header = format!("Accept: {accept}");
    let mut child = Command::new("curl")
        .args([
            "-fsSL",
            "--proto",
            "=https",
            "--max-redirs",
            "6",
            "--connect-timeout",
            "15",
            "--max-time",
            "300",
            "-H",
            &accept_header,
            "-H",
            &ua_header,
            url,
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("curl spawn failed: {e}"))?;

    let mut stdout = child.stdout.take().ok_or("failed to capture curl stdout")?;
    let mut body = Vec::with_capacity((expected_size as usize).min(max_bytes).min(4 * 1024 * 1024));
    let mut buf = vec![0u8; 64 * 1024];
    loop {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            let _ = child.kill();
            let _ = child.wait();
            return Err("cancelled".to_owned());
        }
        let n = stdout
            .read(&mut buf)
            .map_err(|e| format!("curl read failed: {e}"))?;
        if n == 0 {
            break;
        }
        if body.len().saturating_add(n) > max_bytes {
            let _ = child.kill();
            let _ = child.wait();
            return Err("download exceeds maximum allowed size".to_owned());
        }
        body.extend_from_slice(&buf[..n]);
        on_progress(body.len() as u64, expected_size.max(body.len() as u64));
    }

    let status = child
        .wait()
        .map_err(|e| format!("curl wait failed: {e}"))?;
    if !status.success() {
        return Err(format!("HTTP/curl exit {:?}", status.code()));
    }
    Ok(body)
}

#[cfg(windows)]
fn probe_https_once_with_access_type(
    access_type: windows::Win32::Networking::WinHttp::WINHTTP_ACCESS_TYPE,
    url: &str,
    timeout_ms: u32,
    cancel: Option<&std::sync::atomic::AtomicBool>,
) -> Result<std::time::Duration, WinHttpFailure> {
    use std::ffi::c_void;
    use std::sync::atomic::Ordering;
    use std::time::Instant;
    use windows::Win32::Foundation::GetLastError;
    use windows::Win32::Networking::WinHttp::{
        WINHTTP_FLAG_SECURE, WINHTTP_OPTION_REDIRECT_POLICY, WINHTTP_OPTION_REDIRECT_POLICY_NEVER,
        WINHTTP_QUERY_FLAG_NUMBER, WINHTTP_QUERY_LOCATION, WINHTTP_QUERY_STATUS_CODE,
        WinHttpCloseHandle, WinHttpConnect, WinHttpOpen, WinHttpOpenRequest, WinHttpQueryHeaders,
        WinHttpReceiveResponse, WinHttpSendRequest, WinHttpSetOption, WinHttpSetTimeouts,
    };
    use windows::core::PCWSTR;

    struct WinHttpHandle(*mut c_void);
    impl Drop for WinHttpHandle {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    let _ = WinHttpCloseHandle(self.0);
                }
            }
        }
    }

    let is_cancelled = || cancel.is_some_and(|c| c.load(Ordering::Relaxed));
    let to_wide = |s: &str| -> Vec<u16> { s.encode_utf16().chain(std::iter::once(0)).collect() };
    let ua = to_wide(&format!("Rustle/{}", env!("CARGO_PKG_VERSION")));
    let verb = to_wide("HEAD");
    let t = timeout_ms.clamp(500, 15_000) as i32;
    let start = Instant::now();

    unsafe {
        let session_raw = WinHttpOpen(
            PCWSTR(ua.as_ptr()),
            access_type,
            PCWSTR::null(),
            PCWSTR::null(),
            0,
        );
        if session_raw.is_null() {
            return Err(WinHttpFailure::Transport(format!(
                "WinHttpOpen({})",
                GetLastError().0
            )));
        }
        let session = WinHttpHandle(session_raw);
        let _ = WinHttpSetTimeouts(session.0, t, t, t, t);

        let mut current_url = url.to_owned();
        let mut redirects = 0u8;
        loop {
            if is_cancelled() {
                return Err(WinHttpFailure::Fatal("cancelled".to_owned()));
            }
            let (host_str, port, path_str) =
                parse_https_url(&current_url).map_err(WinHttpFailure::Fatal)?;
            let host = to_wide(&host_str);
            let path = to_wide(&path_str);

            let conn_raw = WinHttpConnect(session.0, PCWSTR(host.as_ptr()), port, 0);
            if conn_raw.is_null() {
                return Err(WinHttpFailure::Transport(format!(
                    "WinHttpConnect({})",
                    GetLastError().0
                )));
            }
            let conn = WinHttpHandle(conn_raw);

            let req_raw = WinHttpOpenRequest(
                conn.0,
                PCWSTR(verb.as_ptr()),
                PCWSTR(path.as_ptr()),
                PCWSTR::null(),
                PCWSTR::null(),
                std::ptr::null(),
                WINHTTP_FLAG_SECURE,
            );
            if req_raw.is_null() {
                return Err(WinHttpFailure::Transport(format!(
                    "WinHttpOpenRequest({})",
                    GetLastError().0
                )));
            }
            let req = WinHttpHandle(req_raw);

            let policy_bytes = WINHTTP_OPTION_REDIRECT_POLICY_NEVER.to_ne_bytes();
            let _ = WinHttpSetOption(
                Some(req.0 as *const c_void),
                WINHTTP_OPTION_REDIRECT_POLICY,
                Some(&policy_bytes),
            );

            if let Err(err) = WinHttpSendRequest(req.0, None, None, 0, 0, 0) {
                return Err(WinHttpFailure::Transport(format!(
                    "WinHttpSendRequest({:#x})",
                    err.code().0
                )));
            }
            if let Err(err) = WinHttpReceiveResponse(req.0, std::ptr::null_mut()) {
                return Err(WinHttpFailure::Transport(format!(
                    "WinHttpReceiveResponse({:#x})",
                    err.code().0
                )));
            }

            let mut status_code: u32 = 0;
            let mut status_size = std::mem::size_of::<u32>() as u32;
            if let Err(err) = WinHttpQueryHeaders(
                req.0,
                WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                PCWSTR::null(),
                Some((&mut status_code as *mut u32).cast::<c_void>()),
                &mut status_size,
                std::ptr::null_mut(),
            ) {
                return Err(WinHttpFailure::Transport(format!(
                    "WinHttpQueryHeaders({:#x})",
                    err.code().0
                )));
            }

            if matches!(status_code, 301 | 302 | 307 | 308) {
                redirects += 1;
                if redirects > 6 {
                    return Err(WinHttpFailure::Fatal("too many HTTP redirects".to_owned()));
                }
                let mut needed_bytes: u32 = 0;
                let _ = WinHttpQueryHeaders(
                    req.0,
                    WINHTTP_QUERY_LOCATION,
                    PCWSTR::null(),
                    None,
                    &mut needed_bytes,
                    std::ptr::null_mut(),
                );
                if needed_bytes == 0 || needed_bytes > 16_384 {
                    return Err(WinHttpFailure::Fatal(format!(
                        "HTTP {status_code} redirect missing Location"
                    )));
                }
                let mut loc_buf = vec![0u16; (needed_bytes as usize).div_ceil(2)];
                if let Err(err) = WinHttpQueryHeaders(
                    req.0,
                    WINHTTP_QUERY_LOCATION,
                    PCWSTR::null(),
                    Some(loc_buf.as_mut_ptr().cast::<c_void>()),
                    &mut needed_bytes,
                    std::ptr::null_mut(),
                ) {
                    return Err(WinHttpFailure::Fatal(format!(
                        "HTTP {status_code} Location({:#x})",
                        err.code().0
                    )));
                }
                let nul_pos = loc_buf
                    .iter()
                    .position(|&c| c == 0)
                    .unwrap_or(loc_buf.len());
                let loc = String::from_utf16_lossy(&loc_buf[..nul_pos]);
                let loc_trimmed = loc.trim();
                current_url = if loc_trimmed.starts_with('/') {
                    let port_suffix = if port == 443 {
                        String::new()
                    } else {
                        format!(":{port}")
                    };
                    format!("https://{host_str}{port_suffix}{loc_trimmed}")
                } else {
                    loc_trimmed.to_owned()
                };
                // Refuse non-HTTPS redirect downgrades.
                let _ = parse_https_url(&current_url).map_err(WinHttpFailure::Fatal)?;
                continue;
            }

            return if matches!(status_code, 200 | 206) {
                Ok(start.elapsed())
            } else {
                Err(WinHttpFailure::Fatal(format!("HTTP {status_code}")))
            };
        }
    }
}

#[cfg(windows)]
pub(crate) fn probe_https_url_latency(
    url: &str,
    timeout_ms: u32,
    cancel: Option<&std::sync::atomic::AtomicBool>,
) -> Result<std::time::Duration, String> {
    use windows::Win32::Networking::WinHttp::{
        WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, WINHTTP_ACCESS_TYPE_NO_PROXY,
    };

    match probe_https_once_with_access_type(
        WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY,
        url,
        timeout_ms,
        cancel,
    ) {
        Ok(d) => Ok(d),
        Err(WinHttpFailure::Fatal(err)) => Err(err),
        Err(WinHttpFailure::Transport(auto_err)) => match probe_https_once_with_access_type(
            WINHTTP_ACCESS_TYPE_NO_PROXY,
            url,
            timeout_ms,
            cancel,
        ) {
            Ok(d) => Ok(d),
            Err(WinHttpFailure::Transport(direct_err) | WinHttpFailure::Fatal(direct_err)) => {
                Err(format!("{auto_err}; direct: {direct_err}"))
            }
        },
    }
}

#[cfg(not(windows))]
pub(crate) fn probe_https_url_latency(
    url: &str,
    timeout_ms: u32,
    cancel: Option<&std::sync::atomic::AtomicBool>,
) -> Result<std::time::Duration, String> {
    use std::process::{Command, Stdio};
    use std::sync::atomic::Ordering;
    use std::time::{Duration, Instant};

    let _ = parse_https_url(url)?;
    let secs = timeout_ms.clamp(500, 15_000).div_ceil(1000).to_string();
    let ua_header = format!("User-Agent: Rustle/{}", env!("CARGO_PKG_VERSION"));
    let start = Instant::now();
    let mut child = Command::new("curl")
        .args([
            "-fsSL",
            "-I",
            "--proto",
            "=https",
            "--max-redirs",
            "6",
            "--connect-timeout",
            &secs,
            "--max-time",
            &secs,
            "-H",
            &ua_header,
            "-o",
            "/dev/null",
            url,
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("curl spawn failed: {e}"))?;

    loop {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            let _ = child.kill();
            let _ = child.wait();
            return Err("cancelled".to_owned());
        }
        match child.try_wait() {
            Ok(Some(status)) => {
                return if status.success() {
                    Ok(start.elapsed())
                } else {
                    Err(format!("HTTP/curl exit {:?}", status.code()))
                };
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(15)),
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("curl wait failed: {e}"));
            }
        }
    }
}

fn download_https_bytes(
    url: &str,
    accept: &str,
    expected_size: u64,
    max_bytes: usize,
    on_progress: impl FnMut(u64, u64),
) -> Result<Vec<u8>, String> {
    download_https_bytes_cancellable(url, accept, expected_size, max_bytes, None, on_progress)
}

pub fn check_latest_release(current_version: &str) -> UpdateCheckOutcome {
    let api_outcome = match download_https_bytes(
        LATEST_API_URL,
        "application/vnd.github+json",
        0,
        MAX_RESPONSE_BYTES,
        |_, _| {},
    ) {
        Ok(body) => match std::str::from_utf8(&body) {
            Ok(text) => parse_release_response(current_version, text),
            Err(_) => UpdateCheckOutcome::Failed("invalid UTF-8 response".to_owned()),
        },
        Err(e) => UpdateCheckOutcome::Failed(e),
    };
    let UpdateCheckOutcome::Failed(api_err) = api_outcome else {
        return api_outcome;
    };

    // Fall back to github.com/releases/latest JSON when api.github.com is rate-limited (HTTP 403)
    // or unreachable.
    let web_outcome = match download_https_bytes(
        LATEST_WEB_URL,
        "application/json",
        0,
        MAX_RESPONSE_BYTES,
        |_, _| {},
    ) {
        Ok(body) => match std::str::from_utf8(&body) {
            Ok(text) => parse_web_release_response(current_version, text),
            Err(_) => UpdateCheckOutcome::Failed("invalid UTF-8 response".to_owned()),
        },
        Err(e) => UpdateCheckOutcome::Failed(e),
    };
    match web_outcome {
        UpdateCheckOutcome::Failed(web_err) => {
            UpdateCheckOutcome::Failed(format!("API: {api_err}; web: {web_err}"))
        }
        other => other,
    }
}

/// Downloads the release ZIP (plus optional `SHA256SUMS.txt`), verifies SHA-256 digests,
/// extracts `rustle.exe`, and verifies its PE header.
pub fn download_and_stage_update(
    version: &str,
    zip_asset: &ReleaseAssetInfo,
    checksums_asset: Option<&ReleaseAssetInfo>,
    mut on_progress: impl FnMut(UpdateProgress),
) -> Result<StagedUpdate, String> {
    if !zip_asset.download_url.starts_with(DOWNLOAD_URL_PREFIX) {
        return Err("refusing untrusted update download URL".to_owned());
    }

    let sums = if let Some(cs) = checksums_asset {
        if !cs.download_url.starts_with(DOWNLOAD_URL_PREFIX) {
            return Err("refusing untrusted checksums URL".to_owned());
        }
        on_progress(UpdateProgress::FetchingChecksums);
        let bytes = download_https_bytes(
            &cs.download_url,
            "application/octet-stream",
            cs.size,
            MAX_CHECKSUMS_BYTES,
            |_, _| {},
        )?;
        let text = std::str::from_utf8(&bytes)
            .map_err(|_| "SHA256SUMS.txt is not valid UTF-8".to_owned())?;
        parse_sha256sums(text)
    } else {
        Vec::new()
    };

    let zip_bytes = download_https_bytes(
        &zip_asset.download_url,
        "application/octet-stream",
        zip_asset.size,
        MAX_UPDATE_BYTES,
        |downloaded, total| on_progress(UpdateProgress::Downloading { downloaded, total }),
    )?;

    on_progress(UpdateProgress::Verifying);
    if let Some(expected_zip) = find_expected_sha256(&sums, &zip_asset.name) {
        let actual_zip = mumble_core::sha256_hex(&zip_bytes);
        if actual_zip != expected_zip {
            return Err(format!(
                "ZIP SHA-256 mismatch (got {actual_zip}, expected {expected_zip})"
            ));
        }
    }

    on_progress(UpdateProgress::Extracting);
    let exe_bytes = mumble_core::extract_zip_entry(&zip_bytes, "rustle.exe", MAX_UPDATE_BYTES)?;
    if !exe_bytes.starts_with(b"MZ") {
        return Err("extracted rustle.exe is missing PE MZ signature".to_owned());
    }
    if let Some(expected_exe) = find_expected_sha256(&sums, "rustle.exe") {
        let actual_exe = mumble_core::sha256_hex(&exe_bytes);
        if actual_exe != expected_exe {
            return Err(format!(
                "rustle.exe SHA-256 mismatch (got {actual_exe}, expected {expected_exe})"
            ));
        }
    }

    Ok(StagedUpdate {
        version: version.to_owned(),
        exe_bytes,
        zip_name: zip_asset.name.clone(),
    })
}

/// Applies a verified staged update. On Windows, atomically swaps the running executable in-place
/// (with rollback on failure) and spawns the new process; if the install directory is read-only,
/// saves the extracted binary into `%TEMP%\RustleUpdate\v<version>\`.
pub fn apply_staged_update(staged: &StagedUpdate) -> Result<UpdateApplyResult, String> {
    #[cfg(windows)]
    {
        use std::fs;
        use std::process::Command;

        let current_exe = std::env::current_exe()
            .map_err(|e| format!("failed to locate current executable: {e}"))?;
        let Some(exe_dir) = current_exe.parent() else {
            return Err("current executable has no parent directory".to_owned());
        };
        let new_exe = exe_dir.join("rustle.exe.new");
        let write_attempt = fs::write(&new_exe, &staged.exe_bytes);
        if write_attempt.is_ok() {
            let mut old_exe = exe_dir.join("rustle.exe.old");
            if old_exe.exists() && fs::remove_file(&old_exe).is_err() {
                old_exe = exe_dir.join(format!("rustle.exe.old.{}", std::process::id()));
            }
            if let Err(err) = fs::rename(&current_exe, &old_exe) {
                let _ = fs::remove_file(&new_exe);
                tracing::warn!(error = %err, "in-place exe rename failed; falling back to temp folder");
            } else if let Err(err) = fs::rename(&new_exe, &current_exe) {
                let _ = fs::rename(&old_exe, &current_exe);
                let _ = fs::remove_file(&new_exe);
                return Err(format!("failed to replace executable: {err}"));
            } else {
                match Command::new(&current_exe)
                    .args(["--wait-old-pid", &std::process::id().to_string()])
                    .spawn()
                {
                    Ok(_) => return Ok(UpdateApplyResult::Restarting),
                    Err(err) => {
                        let _ = fs::rename(&current_exe, &new_exe);
                        let _ = fs::rename(&old_exe, &current_exe);
                        let _ = fs::remove_file(&new_exe);
                        return Err(format!("failed to launch updated executable: {err}"));
                    }
                }
            }
        }

        let fallback_dir = std::env::temp_dir()
            .join("RustleUpdate")
            .join(format!("v{}", staged.version));
        fs::create_dir_all(&fallback_dir)
            .map_err(|e| format!("failed to create update directory: {e}"))?;
        let fallback_exe = fallback_dir.join("rustle.exe");
        fs::write(&fallback_exe, &staged.exe_bytes)
            .map_err(|e| format!("failed to save update binary: {e}"))?;
        let _ = Command::new("explorer.exe").arg(&fallback_dir).spawn();
        Ok(UpdateApplyResult::DownloadedToDir(fallback_dir))
    }

    #[cfg(not(windows))]
    {
        let fallback_dir = std::env::temp_dir().join(format!("rustle-update-v{}", staged.version));
        std::fs::create_dir_all(&fallback_dir)
            .map_err(|e| format!("failed to create update directory: {e}"))?;
        let fallback_exe = fallback_dir.join("rustle.exe");
        std::fs::write(&fallback_exe, &staged.exe_bytes)
            .map_err(|e| format!("failed to save update binary: {e}"))?;
        Ok(UpdateApplyResult::DownloadedToDir(fallback_dir))
    }
}

/// Cleans up leftover `rustle.exe.old*` / `rustle.exe.new` files after an in-place self-update.
/// Zero overhead when no leftover files exist next to the current executable.
pub fn cleanup_old_executable_on_startup() {
    #[cfg(windows)]
    {
        let Ok(current_exe) = std::env::current_exe() else {
            return;
        };
        let Some(exe_dir) = current_exe.parent().map(PathBuf::from) else {
            return;
        };
        let Ok(entries) = std::fs::read_dir(&exe_dir) else {
            return;
        };
        let stale: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| {
                        let lower = n.to_ascii_lowercase();
                        lower == "rustle.exe.new"
                            || lower == "rustle.exe.old"
                            || lower.starts_with("rustle.exe.old.")
                    })
            })
            .collect();
        if stale.is_empty() {
            return;
        }
        std::thread::spawn(move || {
            for _ in 0..8 {
                let mut any_left = false;
                for p in &stale {
                    if p.exists() && std::fs::remove_file(p).is_err() {
                        any_left = true;
                    }
                }
                if !any_left {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(500));
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_semver_and_comparison_work() {
        assert_eq!(parse_semver("v1.2.1"), Some((1, 2, 1, true)));
        assert_eq!(parse_semver("1.2.1"), Some((1, 2, 1, true)));
        assert_eq!(parse_semver("V1.2.3-rc.1"), Some((1, 2, 3, false)));
        assert_eq!(parse_semver("2.0"), Some((2, 0, 0, true)));
        assert!(parse_semver("1.2.2") > parse_semver("1.2.1"));
        assert!(parse_semver("1.2.1") > parse_semver("1.2.1-rc1"));
        assert!(parse_semver("1.2.1") == parse_semver("v1.2.1"));
        assert!(parse_semver("bad").is_none());
    }

    #[test]
    fn extract_json_string_field_handles_escapes_and_nested_objects() {
        let json = r#"{
            "author": { "tag_name": "wrong-nested", "html_url": "https://evil.example/x" },
            "assets": [ { "tag_name": "wrong-array" } ],
            "tag_name": "v1.3.0",
            "html_url": "https:\/\/github.com\/Pycnocline\/rustle\/releases\/tag\/v1.3.0",
            "name": "Rustle \"Fast\" v1.3.0"
        }"#;
        assert_eq!(extract_json_string_field(json, "tag_name").as_deref(), Some("v1.3.0"));
        assert_eq!(
            extract_json_string_field(json, "html_url").as_deref(),
            Some("https://github.com/Pycnocline/rustle/releases/tag/v1.3.0")
        );
        assert_eq!(
            extract_json_string_field(json, "name").as_deref(),
            Some("Rustle \"Fast\" v1.3.0")
        );
    }

    #[test]
    fn extract_assets_and_sanitization_work() {
        let json = r#"{
            "tag_name": "v1.2.2",
            "html_url": "https://github.com/Pycnocline/rustle/releases/tag/v1.2.2",
            "assets": [
                {
                    "name": "rustle-v1.2.2-windows-x86_64.zip",
                    "size": 28166594,
                    "browser_download_url": "https://github.com/Pycnocline/rustle/releases/download/v1.2.2/rustle-v1.2.2-windows-x86_64.zip"
                },
                {
                    "name": "SHA256SUMS.txt",
                    "size": 176,
                    "browser_download_url": "https://github.com/Pycnocline/rustle/releases/download/v1.2.2/SHA256SUMS.txt"
                },
                {
                    "name": "spoofed.zip",
                    "size": 100,
                    "browser_download_url": "https://evil.example/spoofed.zip"
                }
            ]
        }"#;
        let assets = extract_release_assets(json);
        assert_eq!(assets.len(), 2);
        assert_eq!(assets[0].size, 28_166_594);
        assert_eq!(assets[1].name, "SHA256SUMS.txt");

        let outcome = parse_release_response("1.2.1", json);
        match outcome {
            UpdateCheckOutcome::UpdateAvailable {
                latest,
                zip_asset,
                checksums_asset,
                ..
            } => {
                assert_eq!(latest, "1.2.2");
                assert!(zip_asset.is_some());
                assert!(checksums_asset.is_some());
            }
            other => panic!("expected UpdateAvailable, got {other:?}"),
        }
    }

    #[test]
    fn parse_release_response_detects_up_to_date_update_and_sanitizes_url() {
        let same = r#"{"tag_name":"v1.2.1","html_url":"https://github.com/Pycnocline/rustle/releases/tag/v1.2.1"}"#;
        assert_eq!(
            parse_release_response("1.2.1", same),
            UpdateCheckOutcome::UpToDate {
                current: "1.2.1".to_owned(),
                latest: "1.2.1".to_owned(),
            }
        );

        let spoofed = r#"{"tag_name":"v2.0.0","html_url":"https://attacker.example/rustle.exe"}"#;
        assert_eq!(
            parse_release_response("1.2.1", spoofed),
            UpdateCheckOutcome::UpdateAvailable {
                current: "1.2.1".to_owned(),
                latest: "2.0.0".to_owned(),
                url: RELEASES_URL.to_owned(),
                zip_asset: None,
                checksums_asset: None,
            }
        );
    }

    #[test]
    fn parse_https_url_and_sha256sums_work() {
        assert_eq!(
            parse_https_url("https://github.com/Pycnocline/rustle/releases/latest").unwrap(),
            ("github.com".to_owned(), 443, "/Pycnocline/rustle/releases/latest".to_owned())
        );
        assert!(parse_https_url("http://github.com/foo").is_err());
        assert!(parse_https_url("https://user@github.com/foo").is_err());

        let sums = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa  rustle-v1.2.2-windows-x86_64.zip\n\
                    bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb *rustle.exe\n";
        let parsed = parse_sha256sums(sums);
        assert_eq!(
            find_expected_sha256(&parsed, "rustle-v1.2.2-windows-x86_64.zip"),
            Some("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")
        );
        assert_eq!(
            find_expected_sha256(&parsed, "RUSTLE.EXE"),
            Some("bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb")
        );
    }

    #[test]
    fn parse_real_v141_api_and_web_responses_work() {
        let api_json = r#"{"url":"https://api.github.com/repos/Pycnocline/rustle/releases/499581784","html_url":"https://github.com/Pycnocline/rustle/releases/tag/v1.4.1","tag_name":"v1.4.1","name":"Rustle v1.4.1","assets":[{"name":"rustle-v1.4.1-windows-x86_64.zip","size":35048556,"digest":"sha256:efa69355fa6ea815ca8dfcf9d6229b6555e4a573abc1e317c1bc7ef78ef1df1e","browser_download_url":"https://github.com/Pycnocline/rustle/releases/download/v1.4.1/rustle-v1.4.1-windows-x86_64.zip"},{"name":"SHA256SUMS.txt","size":176,"digest":"sha256:cb2cc86bf298d247ae6d311ca9fda5369c7d5b0126d0c5c6382a5c4798c4dbc8","browser_download_url":"https://github.com/Pycnocline/rustle/releases/download/v1.4.1/SHA256SUMS.txt"}],"body":"- **声纹模式推荐纯 VoxLock**\n- **自动直连 / 镜像选源**"}"#;
        match parse_release_response("1.4.0", api_json) {
            UpdateCheckOutcome::UpdateAvailable {
                current,
                latest,
                url,
                zip_asset: Some(zip),
                checksums_asset: Some(cs),
            } => {
                assert_eq!(current, "1.4.0");
                assert_eq!(latest, "1.4.1");
                assert_eq!(url, "https://github.com/Pycnocline/rustle/releases/tag/v1.4.1");
                assert_eq!(zip.name, "rustle-v1.4.1-windows-x86_64.zip");
                assert_eq!(zip.size, 35_048_556);
                assert_eq!(cs.name, "SHA256SUMS.txt");
            }
            other => panic!("unexpected API parse result: {other:?}"),
        }

        let web_json = r#"{"id":499581784,"tag_name":"v1.4.1","update_url":"/Pycnocline/rustle/releases/tag/v1.4.1"}"#;
        match parse_web_release_response("1.4.0", web_json) {
            UpdateCheckOutcome::UpdateAvailable {
                current,
                latest,
                url,
                zip_asset: Some(zip),
                checksums_asset: Some(cs),
            } => {
                assert_eq!(current, "1.4.0");
                assert_eq!(latest, "1.4.1");
                assert_eq!(url, "https://github.com/Pycnocline/rustle/releases/tag/v1.4.1");
                assert_eq!(
                    zip.download_url,
                    "https://github.com/Pycnocline/rustle/releases/download/v1.4.1/rustle-v1.4.1-windows-x86_64.zip"
                );
                assert_eq!(
                    cs.download_url,
                    "https://github.com/Pycnocline/rustle/releases/download/v1.4.1/SHA256SUMS.txt"
                );
            }
            other => panic!("unexpected web parse result: {other:?}"),
        }
        assert_eq!(
            parse_web_release_response("1.4.1", web_json),
            UpdateCheckOutcome::UpToDate {
                current: "1.4.1".to_owned(),
                latest: "1.4.1".to_owned(),
            }
        );
        assert!(matches!(
            parse_web_release_response("1.4.0", r#"{"tag_name":"v1.4.1/evil"}"#),
            UpdateCheckOutcome::Failed(_)
        ));
    }

    #[test]
    #[ignore]
    fn live_github_latest_release_check() {
        let res = check_latest_release(env!("CARGO_PKG_VERSION"));
        println!("live update check result: {res:?}");
        assert!(
            matches!(
                res,
                UpdateCheckOutcome::UpToDate { .. } | UpdateCheckOutcome::UpdateAvailable { .. }
            ),
            "unexpected live update check failure: {res:?}"
        );
    }

    #[test]
    #[ignore]
    fn live_github_download_and_verify_latest_zip() {
        let res = check_latest_release("0.0.1");
        let UpdateCheckOutcome::UpdateAvailable {
            latest,
            zip_asset: Some(zip_asset),
            checksums_asset,
            ..
        } = res
        else {
            panic!("expected UpdateAvailable with zip asset, got {res:?}");
        };
        let mut last_pct = 0u64;
        let staged = download_and_stage_update(&latest, &zip_asset, checksums_asset.as_ref(), |p| {
            if let UpdateProgress::Downloading { downloaded, total } = p
                && total > 0
            {
                let pct = downloaded * 100 / total;
                if pct >= last_pct + 25 || pct == 100 {
                    println!("download progress: {pct}% ({downloaded}/{total})");
                    last_pct = pct;
                }
            }
        })
        .expect("live release download & verification failed");
        println!(
            "verified {} v{} -> rustle.exe {} bytes (MZ header ok)",
            staged.zip_name,
            staged.version,
            staged.exe_bytes.len()
        );
        assert!(staged.exe_bytes.starts_with(b"MZ"));
        assert!(staged.exe_bytes.len() > 1_000_000);
    }
}
