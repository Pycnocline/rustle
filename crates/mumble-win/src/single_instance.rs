#[cfg(unix)]
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

const MAX_IPC_PAYLOAD_BYTES: usize = 4096;
const WAIT_OLD_PID_TIMEOUT: Duration = Duration::from_secs(5);

#[cfg(windows)]
const MUTEX_NAME: &str = "Local\\RustleSingleInstanceMutex_v1\0";
#[cfg(windows)]
const PIPE_NAME: &str = "\\\\.\\pipe\\RustleSingleInstancePipe_v1\0";

/// Parsed command-line arguments passed to Rustle on startup.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CliArgs {
    pub mumble_url: Option<String>,
    pub start_minimized: bool,
    pub autostart: bool,
    pub force_portable: bool,
    pub wait_old_pid: Option<u32>,
}

/// Parses raw process arguments (excluding argv[0]).
pub fn parse_cli_args<I, S>(args: I) -> CliArgs
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut out = CliArgs::default();
    let mut iter = args.into_iter();
    while let Some(raw) = iter.next() {
        let arg = raw.as_ref().trim();
        if arg.is_empty() {
            continue;
        }
        if arg == "--minimized" || arg == "--start-minimized" {
            out.start_minimized = true;
        } else if arg == "--autostart" {
            out.autostart = true;
        } else if arg == "--portable" {
            out.force_portable = true;
        } else if arg == "--wait-old-pid" {
            if let Some(val) = iter.next()
                && let Ok(pid) = val.as_ref().trim().parse::<u32>()
                && pid > 0
            {
                out.wait_old_pid = Some(pid);
            }
        } else if let Some(rest) = arg.strip_prefix("--wait-old-pid=") {
            if let Ok(pid) = rest.trim().parse::<u32>()
                && pid > 0
            {
                out.wait_old_pid = Some(pid);
            }
        } else if out.mumble_url.is_none()
            && arg.get(..9).is_some_and(|p| p.eq_ignore_ascii_case("mumble://"))
        {
            let clean = sanitize_ipc_url(arg);
            if !clean.is_empty() {
                out.mumble_url = Some(clean);
            }
        }
    }
    out
}

/// IPC message forwarded from a secondary Rustle instance to the existing primary instance.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InstanceMessage {
    Wake,
    OpenMumbleUrl(String),
}

fn sanitize_ipc_url(raw: &str) -> String {
    let trimmed = raw.trim();
    if !trimmed
        .get(..9)
        .is_some_and(|p| p.eq_ignore_ascii_case("mumble://"))
    {
        return String::new();
    }
    let filtered: String = trimmed
        .chars()
        .filter(|c| !c.is_control() && *c != '\n' && *c != '\r')
        .collect();
    // Bound encoded payload cleanly below MAX_IPC_PAYLOAD_BYTES.
    let mut out = String::new();
    for ch in filtered.chars() {
        if out.len() + ch.len_utf8() > MAX_IPC_PAYLOAD_BYTES - 16 {
            break;
        }
        out.push(ch);
    }
    out
}

/// Serializes an IPC message into a bounded single-line wire frame.
pub fn encode_instance_message(msg: &InstanceMessage) -> Vec<u8> {
    match msg {
        InstanceMessage::Wake => b"WAKE\n".to_vec(),
        InstanceMessage::OpenMumbleUrl(url) => {
            let clean = sanitize_ipc_url(url);
            if clean.is_empty() {
                b"WAKE\n".to_vec()
            } else {
                format!("URL:{clean}\n").into_bytes()
            }
        }
    }
}

/// Parses a single-line IPC wire frame, rejecting oversized or malformed payloads.
pub fn decode_instance_message(bytes: &[u8]) -> Option<InstanceMessage> {
    if bytes.is_empty() || bytes.len() > MAX_IPC_PAYLOAD_BYTES {
        return None;
    }
    let text = std::str::from_utf8(bytes).ok()?;
    let line = text.lines().next()?.trim();
    if line == "WAKE" {
        Some(InstanceMessage::Wake)
    } else if let Some(raw_url) = line.strip_prefix("URL:") {
        let clean = sanitize_ipc_url(raw_url);
        if clean.is_empty() {
            None
        } else {
            Some(InstanceMessage::OpenMumbleUrl(clean))
        }
    } else {
        None
    }
}

type MessageHandler = Box<dyn Fn(InstanceMessage) + Send + 'static>;

#[derive(Default)]
struct DispatchState {
    handler: Option<MessageHandler>,
    pending: Vec<InstanceMessage>,
}

/// Holds the OS-level single-instance lock and background IPC listener thread.
pub struct SingleInstanceGuard {
    stop: Arc<AtomicBool>,
    dispatch: Arc<Mutex<DispatchState>>,
    listener: Option<JoinHandle<()>>,
    #[cfg(unix)]
    sock_path: PathBuf,
    #[cfg(windows)]
    mutex_handle: Option<usize>,
}

impl SingleInstanceGuard {
    /// Installs the UI callback for incoming IPC messages and flushes any messages
    /// received while the primary instance was still initializing.
    pub fn set_handler<F>(&self, handler: F)
    where
        F: Fn(InstanceMessage) + Send + 'static,
    {
        let pending = {
            let mut st = self.dispatch.lock().unwrap_or_else(|e| e.into_inner());
            st.handler = Some(Box::new(handler));
            std::mem::take(&mut st.pending)
        };
        if !pending.is_empty() {
            let st = self.dispatch.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(cb) = st.handler.as_ref() {
                for msg in pending {
                    cb(msg);
                }
            }
        }
    }

    fn deliver(dispatch: &Arc<Mutex<DispatchState>>, msg: InstanceMessage) {
        let mut st = dispatch.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(cb) = st.handler.as_ref() {
            cb(msg);
        } else if st.pending.len() < 16 {
            st.pending.push(msg);
        }
    }
}

impl Drop for SingleInstanceGuard {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        #[cfg(unix)]
        {
            let _ = std::os::unix::net::UnixStream::connect(&self.sock_path);
            if let Some(jh) = self.listener.take() {
                let _ = jh.join();
            }
            let _ = std::fs::remove_file(&self.sock_path);
        }
        #[cfg(windows)]
        {
            send_pipe_payload(b"WAKE\n", 1);
            if let Some(jh) = self.listener.take() {
                let _ = jh.join();
            }
            if let Some(raw) = self.mutex_handle.take() {
                unsafe {
                    let _ = windows::Win32::Foundation::CloseHandle(
                        windows::Win32::Foundation::HANDLE(raw as *mut core::ffi::c_void),
                    );
                }
            }
        }
    }
}

pub enum SingleInstanceOutcome {
    Primary(SingleInstanceGuard),
    Secondary { forwarded: bool },
}

pub fn acquire_single_instance(
    wait_for_exit: bool,
    incoming_msg: InstanceMessage,
) -> SingleInstanceOutcome {
    #[cfg(windows)]
    {
        acquire_windows(wait_for_exit, incoming_msg)
    }
    #[cfg(unix)]
    {
        let sock_path = default_unix_socket_path();
        match acquire_unix_at(&sock_path, wait_for_exit, incoming_msg) {
            Ok(outcome) => outcome,
            Err(err) => {
                tracing::warn!("Single-instance socket unavailable ({err}); continuing without lock");
                SingleInstanceOutcome::Primary(SingleInstanceGuard {
                    stop: Arc::new(AtomicBool::new(false)),
                    dispatch: Arc::new(Mutex::new(DispatchState::default())),
                    listener: None,
                    sock_path,
                })
            }
        }
    }
}

#[cfg(unix)]
fn default_unix_socket_path() -> PathBuf {
    if let Some(dir) = std::env::var_os("XDG_RUNTIME_DIR")
        && !dir.is_empty()
    {
        return PathBuf::from(dir).join("rustle-ipc.sock");
    }
    std::env::temp_dir().join(format!("rustle-ipc-{}.sock", std::env::var("USER").unwrap_or_else(|_| "user".to_owned())))
}

#[cfg(unix)]
pub fn acquire_unix_at(
    sock_path: &std::path::Path,
    wait_for_exit: bool,
    incoming_msg: InstanceMessage,
) -> Result<SingleInstanceOutcome, String> {
    use std::io::{Read, Write};
    use std::os::unix::net::{UnixListener, UnixStream};

    if let Some(parent) = sock_path.parent()
        && !parent.as_os_str().is_empty()
    {
        let _ = std::fs::create_dir_all(parent);
    }

    let deadline = Instant::now() + WAIT_OLD_PID_TIMEOUT;
    loop {
        if sock_path.exists() {
            match UnixStream::connect(sock_path) {
                Ok(mut stream) => {
                    if wait_for_exit && Instant::now() < deadline {
                        drop(stream);
                        std::thread::sleep(Duration::from_millis(50));
                        continue;
                    }
                    let _ = stream.set_write_timeout(Some(Duration::from_millis(500)));
                    let payload = encode_instance_message(&incoming_msg);
                    let ok = stream.write_all(&payload).is_ok() && stream.flush().is_ok();
                    return Ok(SingleInstanceOutcome::Secondary { forwarded: ok });
                }
                Err(_) => {
                    // Stale socket from a crashed previous instance.
                    let _ = std::fs::remove_file(sock_path);
                }
            }
        }

        match UnixListener::bind(sock_path) {
            Ok(listener) => {
                let stop = Arc::new(AtomicBool::new(false));
                let dispatch = Arc::new(Mutex::new(DispatchState::default()));
                let stop_bg = Arc::clone(&stop);
                let dispatch_bg = Arc::clone(&dispatch);
                let jh = std::thread::Builder::new()
                    .name("rustle-ipc".to_owned())
                    .spawn(move || {
                        for stream in listener.incoming() {
                            if stop_bg.load(Ordering::Acquire) {
                                break;
                            }
                            let Ok(mut stream) = stream else {
                                continue;
                            };
                            let _ = stream.set_read_timeout(Some(Duration::from_millis(500)));
                            let mut buf = [0u8; MAX_IPC_PAYLOAD_BYTES];
                            if let Ok(n) = stream.read(&mut buf)
                                && n > 0
                                && !stop_bg.load(Ordering::Acquire)
                                && let Some(msg) = decode_instance_message(&buf[..n])
                            {
                                SingleInstanceGuard::deliver(&dispatch_bg, msg);
                            }
                        }
                    })
                    .map_err(|e| format!("failed to spawn IPC thread: {e}"))?;
                return Ok(SingleInstanceOutcome::Primary(SingleInstanceGuard {
                    stop,
                    dispatch,
                    listener: Some(jh),
                    sock_path: sock_path.to_path_buf(),
                }));
            }
            Err(e) if wait_for_exit && Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(50));
                let _ = e;
            }
            Err(e) => return Err(format!("failed to bind IPC socket: {e}")),
        }
    }
}

#[cfg(windows)]
fn send_pipe_payload(payload: &[u8], max_attempts: usize) -> bool {
    use windows::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows::Win32::Storage::FileSystem::{
        CreateFileW, FILE_FLAGS_AND_ATTRIBUTES, FILE_GENERIC_WRITE, FILE_SHARE_NONE, OPEN_EXISTING,
        WriteFile,
    };
    use windows::core::PCWSTR;

    let name_w: Vec<u16> = PIPE_NAME.encode_utf16().collect();
    for attempt in 0..max_attempts {
        let handle = unsafe {
            CreateFileW(
                PCWSTR(name_w.as_ptr()),
                FILE_GENERIC_WRITE.0,
                FILE_SHARE_NONE,
                None,
                OPEN_EXISTING,
                FILE_FLAGS_AND_ATTRIBUTES(0),
                None,
            )
        };
        if let Ok(h) = handle
            && h != INVALID_HANDLE_VALUE
        {
            let mut written = 0u32;
            let ok = unsafe { WriteFile(h, Some(payload), Some(&mut written), None) }.is_ok()
                && written as usize == payload.len();
            unsafe {
                let _ = CloseHandle(h);
            }
            return ok;
        }
        if attempt + 1 < max_attempts {
            std::thread::sleep(Duration::from_millis(50));
        }
    }
    false
}

#[cfg(windows)]
fn acquire_windows(wait_for_exit: bool, incoming_msg: InstanceMessage) -> SingleInstanceOutcome {
    use windows::Win32::Foundation::{
        CloseHandle, ERROR_ALREADY_EXISTS, ERROR_PIPE_CONNECTED, GetLastError, INVALID_HANDLE_VALUE,
    };
    use windows::Win32::Storage::FileSystem::{PIPE_ACCESS_INBOUND, ReadFile};
    use windows::Win32::System::Pipes::{
        ConnectNamedPipe, CreateNamedPipeW, DisconnectNamedPipe, PIPE_READMODE_BYTE,
        PIPE_TYPE_BYTE, PIPE_UNLIMITED_INSTANCES, PIPE_WAIT,
    };
    use windows::Win32::System::Threading::CreateMutexW;
    use windows::core::PCWSTR;

    let mutex_w: Vec<u16> = MUTEX_NAME.encode_utf16().collect();
    let deadline = Instant::now() + WAIT_OLD_PID_TIMEOUT;

    let mutex_handle = loop {
        match unsafe { CreateMutexW(None, false, PCWSTR(mutex_w.as_ptr())) } {
            Ok(h) => {
                let already = unsafe { GetLastError() } == ERROR_ALREADY_EXISTS;
                if already {
                    unsafe {
                        let _ = CloseHandle(h);
                    }
                    if wait_for_exit && Instant::now() < deadline {
                        std::thread::sleep(Duration::from_millis(50));
                        continue;
                    }
                    let payload = encode_instance_message(&incoming_msg);
                    let forwarded = send_pipe_payload(&payload, 20);
                    return SingleInstanceOutcome::Secondary { forwarded };
                }
                break h;
            }
            Err(err) => {
                tracing::warn!("CreateMutexW failed ({err}); continuing without single-instance lock");
                return SingleInstanceOutcome::Primary(SingleInstanceGuard {
                    stop: Arc::new(AtomicBool::new(false)),
                    dispatch: Arc::new(Mutex::new(DispatchState::default())),
                    listener: None,
                    mutex_handle: None,
                });
            }
        }
    };

    let stop = Arc::new(AtomicBool::new(false));
    let dispatch = Arc::new(Mutex::new(DispatchState::default()));
    let stop_bg = Arc::clone(&stop);
    let dispatch_bg = Arc::clone(&dispatch);
    let listener = std::thread::Builder::new()
        .name("rustle-ipc".to_owned())
        .spawn(move || {
            let name_w: Vec<u16> = PIPE_NAME.encode_utf16().collect();
            while !stop_bg.load(Ordering::Acquire) {
                let pipe = unsafe {
                    CreateNamedPipeW(
                        PCWSTR(name_w.as_ptr()),
                        PIPE_ACCESS_INBOUND,
                        PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT,
                        PIPE_UNLIMITED_INSTANCES,
                        0,
                        MAX_IPC_PAYLOAD_BYTES as u32,
                        0,
                        None,
                    )
                };
                if pipe == INVALID_HANDLE_VALUE || pipe.is_invalid() {
                    std::thread::sleep(Duration::from_millis(100));
                    continue;
                }
                let connected = match unsafe { ConnectNamedPipe(pipe, None) } {
                    Ok(()) => true,
                    Err(_) => unsafe { GetLastError() == ERROR_PIPE_CONNECTED },
                };
                if connected && !stop_bg.load(Ordering::Acquire) {
                    let mut buf = [0u8; MAX_IPC_PAYLOAD_BYTES];
                    let mut read = 0u32;
                    let ok = unsafe { ReadFile(pipe, Some(&mut buf), Some(&mut read), None) }.is_ok();
                    if ok
                        && read > 0
                        && let Some(msg) = decode_instance_message(&buf[..read as usize])
                    {
                        SingleInstanceGuard::deliver(&dispatch_bg, msg);
                    }
                }
                unsafe {
                    let _ = DisconnectNamedPipe(pipe);
                    let _ = CloseHandle(pipe);
                }
            }
        })
        .ok();

    SingleInstanceOutcome::Primary(SingleInstanceGuard {
        stop,
        dispatch,
        listener,
        mutex_handle: Some(mutex_handle.0 as usize),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_cli_args_handles_mumble_url_flags_and_wait_pid() {
        let parsed = parse_cli_args([
            "--minimized",
            "--autostart",
            "--portable",
            "--wait-old-pid",
            "4321",
            "MUMBLE://alice@voice.example.org:64738/Lobby?version=1.2.0",
        ]);
        assert!(parsed.start_minimized);
        assert!(parsed.autostart);
        assert!(parsed.force_portable);
        assert_eq!(parsed.wait_old_pid, Some(4321));
        assert_eq!(
            parsed.mumble_url.as_deref(),
            Some("MUMBLE://alice@voice.example.org:64738/Lobby?version=1.2.0")
        );

        let eq_form = parse_cli_args([
            "--wait-old-pid=9876",
            "中文参数测试",
            "https://ignored.example",
        ]);
        assert_eq!(eq_form.wait_old_pid, Some(9876));
        assert!(eq_form.mumble_url.is_none());
    }

    #[test]
    fn encode_decode_instance_message_roundtrips_and_sanitizes() {
        assert_eq!(
            decode_instance_message(&encode_instance_message(&InstanceMessage::Wake)),
            Some(InstanceMessage::Wake)
        );
        let url_msg = InstanceMessage::OpenMumbleUrl("mumble://host/Room\r\nINJECT".to_owned());
        assert_eq!(
            decode_instance_message(&encode_instance_message(&url_msg)),
            Some(InstanceMessage::OpenMumbleUrl("mumble://host/RoomINJECT".to_owned()))
        );
        assert!(decode_instance_message(b"").is_none());
        assert!(decode_instance_message(&vec![b'A'; MAX_IPC_PAYLOAD_BYTES + 1]).is_none());
        assert!(decode_instance_message(b"URL:https://evil.example\n").is_none());
    }

    #[cfg(unix)]
    #[test]
    fn unix_single_instance_forwards_wake_and_mumble_url_and_releases_on_drop() {
        use std::sync::mpsc;

        let sock = std::env::temp_dir().join(format!(
            "rustle-ipc-test-{}-{}.sock",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));

        let primary = match acquire_unix_at(&sock, false, InstanceMessage::Wake).unwrap() {
            SingleInstanceOutcome::Primary(g) => g,
            SingleInstanceOutcome::Secondary { .. } => panic!("expected primary"),
        };

        // Message received before set_handler should be buffered and flushed cleanly.
        match acquire_unix_at(&sock, false, InstanceMessage::Wake).unwrap() {
            SingleInstanceOutcome::Secondary { forwarded } => assert!(forwarded),
            SingleInstanceOutcome::Primary(_) => panic!("expected secondary"),
        }
        std::thread::sleep(Duration::from_millis(80));

        let (tx, rx) = mpsc::channel();
        primary.set_handler(move |msg| {
            let _ = tx.send(msg);
        });
        assert_eq!(rx.recv_timeout(Duration::from_secs(1)).unwrap(), InstanceMessage::Wake);

        let url = "mumble://voice.example.org/General".to_owned();
        match acquire_unix_at(&sock, false, InstanceMessage::OpenMumbleUrl(url.clone())).unwrap() {
            SingleInstanceOutcome::Secondary { forwarded } => assert!(forwarded),
            SingleInstanceOutcome::Primary(_) => panic!("expected secondary"),
        }
        assert_eq!(
            rx.recv_timeout(Duration::from_secs(1)).unwrap(),
            InstanceMessage::OpenMumbleUrl(url)
        );

        drop(primary);
        assert!(!sock.exists());

        // Re-acquiring after Drop must succeed as Primary again.
        match acquire_unix_at(&sock, false, InstanceMessage::Wake).unwrap() {
            SingleInstanceOutcome::Primary(_) => {}
            SingleInstanceOutcome::Secondary { .. } => panic!("expected primary after drop"),
        }
        let _ = std::fs::remove_file(&sock);
    }
}
