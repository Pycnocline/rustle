pub const REPO_URL: &str = "https://github.com/Pycnocline/rustle";
pub const RELEASES_URL: &str = "https://github.com/Pycnocline/rustle/releases";
#[cfg(windows)]
const LATEST_API_HOST: &str = "api.github.com";
#[cfg(windows)]
const LATEST_API_PATH: &str = "/repos/Pycnocline/rustle/releases/latest";
#[cfg(not(windows))]
const LATEST_API_URL: &str = "https://api.github.com/repos/Pycnocline/rustle/releases/latest";
const MAX_RESPONSE_BYTES: usize = 64 * 1024;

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
    },
    Failed(String),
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

/// Extracts a top-level JSON string field (ignoring matching keys inside nested objects/arrays).
pub fn extract_json_string_field(json: &str, key: &str) -> Option<String> {
    let mut s = json.trim_start();
    s = s.strip_prefix('{')?;
    loop {
        s = s.trim_start();
        if s.starts_with('}') || s.is_empty() {
            return None;
        }
        let (field_name, used) = parse_json_string_literal(s)?;
        s = s[used..].trim_start().strip_prefix(':')?.trim_start();
        if field_name == key {
            let (val, _) = parse_json_string_literal(s)?;
            return Some(val);
        }
        let val_used = skip_json_value(s)?;
        s = s[val_used..].trim_start();
        if let Some(rest) = s.strip_prefix(',') {
            s = rest;
        } else {
            return None;
        }
    }
}

pub fn sanitize_release_url(url: Option<&str>) -> String {
    match url.map(str::trim) {
        Some(u) if u.starts_with("https://github.com/Pycnocline/rustle/releases/") => u.to_owned(),
        _ => RELEASES_URL.to_owned(),
    }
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
        UpdateCheckOutcome::UpdateAvailable {
            current: current_clean,
            latest: latest_clean,
            url: sanitize_release_url(html_url.as_deref()),
        }
    } else {
        UpdateCheckOutcome::UpToDate {
            current: current_clean,
            latest: latest_clean,
        }
    }
}

#[cfg(windows)]
pub fn check_latest_release(current_version: &str) -> UpdateCheckOutcome {
    use std::ffi::c_void;
    use windows::Win32::Networking::WinHttp::{
        WINHTTP_ACCESS_TYPE_DEFAULT_PROXY, WINHTTP_FLAG_SECURE, WINHTTP_QUERY_FLAG_NUMBER,
        WINHTTP_QUERY_STATUS_CODE, WinHttpCloseHandle, WinHttpConnect, WinHttpOpen,
        WinHttpOpenRequest, WinHttpQueryHeaders, WinHttpReadData, WinHttpReceiveResponse,
        WinHttpSendRequest, WinHttpSetTimeouts,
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

    let to_wide = |s: &str| -> Vec<u16> { s.encode_utf16().chain(std::iter::once(0)).collect() };
    let ua = to_wide(&format!("Rustle/{}", current_version.trim()));
    let host = to_wide(LATEST_API_HOST);
    let verb = to_wide("GET");
    let path = to_wide(LATEST_API_PATH);
    let accept_hdr = to_wide("Accept: application/vnd.github+json\r\n");

    unsafe {
        let session_raw = WinHttpOpen(
            PCWSTR(ua.as_ptr()),
            WINHTTP_ACCESS_TYPE_DEFAULT_PROXY,
            PCWSTR::null(),
            PCWSTR::null(),
            0,
        );
        if session_raw.is_null() {
            return UpdateCheckOutcome::Failed("WinHttpOpen failed".to_owned());
        }
        let session = WinHttpHandle(session_raw);
        let _ = WinHttpSetTimeouts(session.0, 5_000, 5_000, 5_000, 8_000);

        let conn_raw = WinHttpConnect(session.0, PCWSTR(host.as_ptr()), 443, 0);
        if conn_raw.is_null() {
            return UpdateCheckOutcome::Failed("WinHttpConnect failed".to_owned());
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
            return UpdateCheckOutcome::Failed("WinHttpOpenRequest failed".to_owned());
        }
        let req = WinHttpHandle(req_raw);

        if WinHttpSendRequest(
            req.0,
            Some(&accept_hdr[..accept_hdr.len() - 1]),
            None,
            0,
            0,
            0,
        )
        .is_err()
        {
            return UpdateCheckOutcome::Failed("WinHttpSendRequest failed".to_owned());
        }
        if WinHttpReceiveResponse(req.0, std::ptr::null_mut()).is_err() {
            return UpdateCheckOutcome::Failed("WinHttpReceiveResponse failed".to_owned());
        }

        let mut status_code: u32 = 0;
        let mut status_size = std::mem::size_of::<u32>() as u32;
        if WinHttpQueryHeaders(
            req.0,
            WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
            PCWSTR::null(),
            Some((&mut status_code as *mut u32).cast::<c_void>()),
            &mut status_size,
            std::ptr::null_mut(),
        )
        .is_err()
        {
            return UpdateCheckOutcome::Failed("WinHttpQueryHeaders failed".to_owned());
        }
        if status_code != 200 {
            return UpdateCheckOutcome::Failed(format!("HTTP {status_code}"));
        }

        let mut body = Vec::new();
        let mut buf = [0u8; 4096];
        while body.len() < MAX_RESPONSE_BYTES {
            let mut read: u32 = 0;
            let want = buf.len().min(MAX_RESPONSE_BYTES - body.len()) as u32;
            if WinHttpReadData(
                req.0,
                buf.as_mut_ptr().cast::<c_void>(),
                want,
                &mut read,
            )
            .is_err()
            {
                return UpdateCheckOutcome::Failed("WinHttpReadData failed".to_owned());
            }
            if read == 0 {
                break;
            }
            body.extend_from_slice(&buf[..read as usize]);
        }
        let Ok(text) = std::str::from_utf8(&body) else {
            return UpdateCheckOutcome::Failed("invalid UTF-8 response".to_owned());
        };
        parse_release_response(current_version, text)
    }
}

#[cfg(not(windows))]
pub fn check_latest_release(current_version: &str) -> UpdateCheckOutcome {
    let ua_header = format!("User-Agent: Rustle/{}", current_version.trim());
    let out = match std::process::Command::new("curl")
        .args([
            "-fsSL",
            "--max-time",
            "8",
            "-H",
            "Accept: application/vnd.github+json",
            "-H",
            &ua_header,
            LATEST_API_URL,
        ])
        .output()
    {
        Ok(o) => o,
        Err(e) => return UpdateCheckOutcome::Failed(format!("curl failed: {e}")),
    };
    if !out.status.success() {
        return UpdateCheckOutcome::Failed(format!("HTTP/curl exit {:?}", out.status.code()));
    }
    if out.stdout.len() > MAX_RESPONSE_BYTES {
        return UpdateCheckOutcome::Failed("response too large".to_owned());
    }
    let Ok(text) = std::str::from_utf8(&out.stdout) else {
        return UpdateCheckOutcome::Failed("invalid UTF-8 response".to_owned());
    };
    parse_release_response(current_version, text)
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
    fn parse_release_response_detects_up_to_date_update_and_sanitizes_url() {
        let same = r#"{"tag_name":"v1.2.1","html_url":"https://github.com/Pycnocline/rustle/releases/tag/v1.2.1"}"#;
        assert_eq!(
            parse_release_response("1.2.1", same),
            UpdateCheckOutcome::UpToDate {
                current: "1.2.1".to_owned(),
                latest: "1.2.1".to_owned(),
            }
        );

        let newer = r#"{"tag_name":"v1.2.2","html_url":"https://github.com/Pycnocline/rustle/releases/tag/v1.2.2"}"#;
        assert_eq!(
            parse_release_response("1.2.1", newer),
            UpdateCheckOutcome::UpdateAvailable {
                current: "1.2.1".to_owned(),
                latest: "1.2.2".to_owned(),
                url: "https://github.com/Pycnocline/rustle/releases/tag/v1.2.2".to_owned(),
            }
        );

        let spoofed = r#"{"tag_name":"v2.0.0","html_url":"https://attacker.example/rustle.exe"}"#;
        assert_eq!(
            parse_release_response("1.2.1", spoofed),
            UpdateCheckOutcome::UpdateAvailable {
                current: "1.2.1".to_owned(),
                latest: "2.0.0".to_owned(),
                url: RELEASES_URL.to_owned(),
            }
        );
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
}
