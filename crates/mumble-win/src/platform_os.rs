use std::path::Path;
#[cfg(not(windows))]
use std::path::PathBuf;

/// Builds a quoted startup command line suitable for Windows Run keys or XDG autostart entries.
pub fn format_autostart_command(exe_path: &Path, start_minimized: bool) -> String {
    let exe = exe_path.to_string_lossy().replace('"', "\\\"");
    if start_minimized {
        format!("\"{exe}\" --autostart --minimized")
    } else {
        format!("\"{exe}\" --autostart")
    }
}

/// Builds a quoted `mumble://` protocol handler command line for the current platform.
pub fn format_mumble_protocol_command(exe_path: &Path) -> String {
    let exe = exe_path.to_string_lossy().replace('"', "\\\"");
    #[cfg(windows)]
    {
        format!("\"{exe}\" \"%1\"")
    }
    #[cfg(not(windows))]
    {
        format!("\"{exe}\" %u")
    }
}

/// Returns whether launch-at-startup is currently registered for the signed-in user.
pub fn is_autostart_enabled() -> bool {
    #[cfg(windows)]
    {
        win_reg_read_sz(
            r"Software\Microsoft\Windows\CurrentVersion\Run",
            Some("Rustle"),
        )
        .is_some_and(|v| !v.trim().is_empty())
    }
    #[cfg(not(windows))]
    {
        xdg_autostart_path().is_some_and(|p| p.is_file())
    }
}

/// Enables or disables launch-at-startup for the signed-in user.
pub fn set_autostart_enabled(enabled: bool, start_minimized: bool) -> Result<(), String> {
    let exe = std::env::current_exe().map_err(|e| format!("cannot locate executable: {e}"))?;
    #[cfg(windows)]
    {
        const RUN_KEY: &str = r"Software\Microsoft\Windows\CurrentVersion\Run";
        if enabled {
            let cmd = format_autostart_command(&exe, start_minimized);
            win_reg_write_sz(RUN_KEY, Some("Rustle"), &cmd)
        } else {
            win_reg_delete_value(RUN_KEY, "Rustle")
        }
    }
    #[cfg(not(windows))]
    {
        let path = xdg_autostart_path()
            .ok_or_else(|| "cannot resolve XDG autostart directory".to_owned())?;
        set_xdg_autostart_at(&path, &exe, enabled, start_minimized)
    }
}

/// Returns whether `mumble://` links are currently associated with Rustle for this user.
pub fn is_mumble_url_handler_registered() -> bool {
    #[cfg(windows)]
    {
        win_reg_read_sz(r"Software\Classes\mumble\shell\open\command", None)
            .is_some_and(|v| v.to_ascii_lowercase().contains("rustle"))
    }
    #[cfg(not(windows))]
    {
        xdg_desktop_entry_path().is_some_and(|p| {
            std::fs::read_to_string(p)
                .is_ok_and(|s| s.contains("x-scheme-handler/mumble"))
        })
    }
}

/// Registers or removes the per-user `mumble://` URL protocol association.
pub fn set_mumble_url_handler(enabled: bool) -> Result<(), String> {
    let exe = std::env::current_exe().map_err(|e| format!("cannot locate executable: {e}"))?;
    #[cfg(windows)]
    {
        if enabled {
            let cmd = format_mumble_protocol_command(&exe);
            let icon = format!("\"{}\",0", exe.to_string_lossy());
            win_reg_write_sz(r"Software\Classes\mumble", None, "URL:Mumble Protocol")?;
            win_reg_write_sz(r"Software\Classes\mumble", Some("URL Protocol"), "")?;
            win_reg_write_sz(r"Software\Classes\mumble\DefaultIcon", None, &icon)?;
            win_reg_write_sz(r"Software\Classes\mumble\shell\open\command", None, &cmd)?;
            Ok(())
        } else {
            win_reg_delete_tree(r"Software\Classes\mumble")
        }
    }
    #[cfg(not(windows))]
    {
        let path = xdg_desktop_entry_path()
            .ok_or_else(|| "cannot resolve XDG applications directory".to_owned())?;
        if enabled {
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("cannot create applications dir: {e}"))?;
            }
            let cmd = format_mumble_protocol_command(&exe);
            let entry = format!(
                "[Desktop Entry]\nType=Application\nName=Rustle\nExec={cmd}\nTerminal=false\nMimeType=x-scheme-handler/mumble;\n"
            );
            std::fs::write(&path, entry)
                .map_err(|e| format!("cannot write desktop entry: {e}"))?;
            let _ = std::process::Command::new("xdg-mime")
                .args(["default", "rustle.desktop", "x-scheme-handler/mumble"])
                .status();
            Ok(())
        } else {
            match std::fs::remove_file(&path) {
                Ok(()) => Ok(()),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
                Err(e) => Err(format!("cannot remove desktop entry: {e}")),
            }
        }
    }
}

/// Spawns a fresh instance of the current executable instructing it to wait briefly
/// for the current PID to release the single-instance lock.
pub fn spawn_self_relaunch() -> Result<(), String> {
    let exe = std::env::current_exe().map_err(|e| format!("cannot locate executable: {e}"))?;
    let pid = std::process::id().to_string();
    std::process::Command::new(&exe)
        .args(["--wait-old-pid", &pid])
        .spawn()
        .map(|_| ())
        .map_err(|e| format!("failed to relaunch Rustle: {e}"))
}

#[cfg(not(windows))]
fn xdg_autostart_path() -> Option<PathBuf> {
    if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME")
        && !xdg.is_empty()
    {
        return Some(PathBuf::from(xdg).join("autostart").join("rustle.desktop"));
    }
    std::env::var_os("HOME")
        .map(|h| PathBuf::from(h).join(".config").join("autostart").join("rustle.desktop"))
}

#[cfg(not(windows))]
fn xdg_desktop_entry_path() -> Option<PathBuf> {
    if let Some(xdg) = std::env::var_os("XDG_DATA_HOME")
        && !xdg.is_empty()
    {
        return Some(PathBuf::from(xdg).join("applications").join("rustle.desktop"));
    }
    std::env::var_os("HOME")
        .map(|h| PathBuf::from(h).join(".local").join("share").join("applications").join("rustle.desktop"))
}

/// Writes or removes an XDG autostart `.desktop` file at an explicit path (test-friendly).
pub fn set_xdg_autostart_at(
    path: &Path,
    exe_path: &Path,
    enabled: bool,
    start_minimized: bool,
) -> Result<(), String> {
    if enabled {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("cannot create autostart directory: {e}"))?;
        }
        let cmd = format_autostart_command(exe_path, start_minimized);
        let body = format!(
            "[Desktop Entry]\nType=Application\nName=Rustle\nExec={cmd}\nTerminal=false\nX-GNOME-Autostart-enabled=true\n"
        );
        std::fs::write(path, body)
            .map_err(|e| format!("cannot write autostart file '{}': {e}", path.display()))
    } else {
        match std::fs::remove_file(path) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(format!("cannot remove autostart file '{}': {e}", path.display())),
        }
    }
}

#[cfg(windows)]
fn to_wide_z(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

#[cfg(windows)]
fn win_reg_write_sz(subkey: &str, value_name: Option<&str>, data: &str) -> Result<(), String> {
    use windows::Win32::System::Registry::{
        HKEY, HKEY_CURRENT_USER, KEY_WRITE, REG_OPTION_NON_VOLATILE, REG_SZ, RegCloseKey,
        RegCreateKeyExW, RegSetValueExW,
    };
    use windows::core::PCWSTR;

    let subkey_w = to_wide_z(subkey);
    let name_w = value_name.map(to_wide_z);
    let data_w = to_wide_z(data);
    let data_bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(data_w.as_ptr() as *const u8, data_w.len() * 2)
    };

    let mut hkey = HKEY::default();
    let res = unsafe {
        RegCreateKeyExW(
            HKEY_CURRENT_USER,
            PCWSTR(subkey_w.as_ptr()),
            Some(0),
            None,
            REG_OPTION_NON_VOLATILE,
            KEY_WRITE,
            None,
            &mut hkey,
            None,
        )
    };
    if res.is_err() {
        return Err(format!("RegCreateKeyExW failed for {subkey}: {res:?}"));
    }
    let set_res = unsafe {
        RegSetValueExW(
            hkey,
            name_w
                .as_ref()
                .map_or(PCWSTR::null(), |w| PCWSTR(w.as_ptr())),
            Some(0),
            REG_SZ,
            Some(data_bytes),
        )
    };
    unsafe {
        let _ = RegCloseKey(hkey);
    }
    if set_res.is_err() {
        return Err(format!("RegSetValueExW failed for {subkey}: {set_res:?}"));
    }
    Ok(())
}

#[cfg(windows)]
fn win_reg_read_sz(subkey: &str, value_name: Option<&str>) -> Option<String> {
    use windows::Win32::System::Registry::{
        HKEY, HKEY_CURRENT_USER, KEY_READ, REG_SZ, REG_VALUE_TYPE, RegCloseKey, RegOpenKeyExW,
        RegQueryValueExW,
    };
    use windows::core::PCWSTR;

    let subkey_w = to_wide_z(subkey);
    let name_w = value_name.map(to_wide_z);
    let mut hkey = HKEY::default();
    let open_res = unsafe {
        RegOpenKeyExW(
            HKEY_CURRENT_USER,
            PCWSTR(subkey_w.as_ptr()),
            Some(0),
            KEY_READ,
            &mut hkey,
        )
    };
    if open_res.is_err() {
        return None;
    }
    let mut val_type = REG_VALUE_TYPE(0);
    let mut buf = vec![0u8; 2048];
    let mut len = buf.len() as u32;
    let q_res = unsafe {
        RegQueryValueExW(
            hkey,
            name_w
                .as_ref()
                .map_or(PCWSTR::null(), |w| PCWSTR(w.as_ptr())),
            None,
            Some(&mut val_type),
            Some(buf.as_mut_ptr()),
            Some(&mut len),
        )
    };
    unsafe {
        let _ = RegCloseKey(hkey);
    }
    if q_res.is_err() || val_type != REG_SZ {
        return None;
    }
    let u16_len = (len as usize) / 2;
    let words: Vec<u16> = buf[..u16_len * 2]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_le_bytes(*c))
        .take_while(|&w| w != 0)
        .collect();
    Some(String::from_utf16_lossy(&words))
}

#[cfg(windows)]
fn win_reg_delete_value(subkey: &str, value_name: &str) -> Result<(), String> {
    use windows::Win32::Foundation::ERROR_FILE_NOT_FOUND;
    use windows::Win32::System::Registry::{
        HKEY, HKEY_CURRENT_USER, KEY_SET_VALUE, RegCloseKey, RegDeleteValueW, RegOpenKeyExW,
    };
    use windows::core::PCWSTR;

    let subkey_w = to_wide_z(subkey);
    let name_w = to_wide_z(value_name);
    let mut hkey = HKEY::default();
    let open_res = unsafe {
        RegOpenKeyExW(
            HKEY_CURRENT_USER,
            PCWSTR(subkey_w.as_ptr()),
            Some(0),
            KEY_SET_VALUE,
            &mut hkey,
        )
    };
    if open_res == ERROR_FILE_NOT_FOUND {
        return Ok(());
    }
    if open_res.is_err() {
        return Err(format!("RegOpenKeyExW failed for {subkey}: {open_res:?}"));
    }
    let del_res = unsafe { RegDeleteValueW(hkey, PCWSTR(name_w.as_ptr())) };
    unsafe {
        let _ = RegCloseKey(hkey);
    }
    if del_res.is_ok() || del_res == ERROR_FILE_NOT_FOUND {
        Ok(())
    } else {
        Err(format!("RegDeleteValueW failed for {value_name}: {del_res:?}"))
    }
}

#[cfg(windows)]
fn win_reg_delete_tree(subkey: &str) -> Result<(), String> {
    use windows::Win32::Foundation::ERROR_FILE_NOT_FOUND;
    use windows::Win32::System::Registry::{HKEY_CURRENT_USER, RegDeleteTreeW};
    use windows::core::PCWSTR;

    let subkey_w = to_wide_z(subkey);
    let res = unsafe { RegDeleteTreeW(HKEY_CURRENT_USER, PCWSTR(subkey_w.as_ptr())) };
    if res.is_ok() || res == ERROR_FILE_NOT_FOUND {
        Ok(())
    } else {
        Err(format!("RegDeleteTreeW failed for {subkey}: {res:?}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_quoted_autostart_and_protocol_commands_with_spaces() {
        let exe = Path::new("/opt/My Apps/rustle.exe");
        let cmd_normal = format_autostart_command(exe, false);
        assert_eq!(cmd_normal, "\"/opt/My Apps/rustle.exe\" --autostart");
        let cmd_min = format_autostart_command(exe, true);
        assert_eq!(cmd_min, "\"/opt/My Apps/rustle.exe\" --autostart --minimized");

        let proto = format_mumble_protocol_command(exe);
        assert!(proto.starts_with("\"/opt/My Apps/rustle.exe\" "));
    }

    #[test]
    fn xdg_autostart_desktop_entry_creates_reads_and_removes() {
        let dir = std::env::temp_dir().join(format!(
            "rustle-xdg-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        let desktop = dir.join("autostart").join("rustle.desktop");
        let exe = Path::new("/usr/local/bin/my rustle");

        set_xdg_autostart_at(&desktop, exe, true, true).expect("create desktop entry");
        let text = std::fs::read_to_string(&desktop).expect("read desktop entry");
        assert!(text.contains("Exec=\"/usr/local/bin/my rustle\" --autostart --minimized"));
        assert!(text.contains("X-GNOME-Autostart-enabled=true"));

        set_xdg_autostart_at(&desktop, exe, false, false).expect("remove desktop entry");
        assert!(!desktop.exists());
        // Removing again must be idempotent.
        set_xdg_autostart_at(&desktop, exe, false, false).expect("idempotent remove");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
