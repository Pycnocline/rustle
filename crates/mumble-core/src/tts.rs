use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};

use crossbeam_channel::{Sender, bounded};

#[derive(Debug)]
#[cfg_attr(not(windows), allow(dead_code))]
enum TtsCommand {
    Speak {
        text: String,
        volume: u8,
        rate: i8,
        interrupt: bool,
    },
    Shutdown,
}

/// Optional lazy TTS engine. Zero threads, zero COM state, and zero memory are allocated
/// until `speak` is called for the first time. On Windows it uses built-in SAPI (`ISpVoice`)
/// and unloads automatically after 60 s of idle time or on `stop_and_unload`.
pub struct TtsEngine {
    tx: Option<Sender<TtsCommand>>,
    worker: Option<JoinHandle<()>>,
    running: Arc<AtomicBool>,
}

impl Default for TtsEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl TtsEngine {
    pub fn new() -> Self {
        Self {
            tx: None,
            worker: None,
            running: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn is_worker_running(&self) -> bool {
        self.running.load(Ordering::Acquire) && self.worker.is_some()
    }

    pub fn speak(&mut self, text: String, volume: u8, rate: i8, interrupt: bool) {
        let trimmed = text.trim();
        if trimmed.is_empty() || volume == 0 {
            return;
        }
        // Clean up worker handle if it already exited due to idle timeout.
        if self.worker.is_some() && !self.running.load(Ordering::Acquire) {
            if let Some(jh) = self.worker.take() {
                let _ = jh.join();
            }
            self.tx = None;
        }
        if self.tx.is_none() {
            let (tx, rx) = bounded::<TtsCommand>(8);
            let running = Arc::clone(&self.running);
            running.store(true, Ordering::Release);
            let spawned = thread::Builder::new()
                .name("rustle-tts".to_owned())
                .spawn(move || {
                    tts_worker_main(rx);
                    running.store(false, Ordering::Release);
                    crate::trim_process_memory();
                });
            match spawned {
                Ok(jh) => {
                    self.tx = Some(tx);
                    self.worker = Some(jh);
                }
                Err(e) => {
                    self.running.store(false, Ordering::Release);
                    tracing::warn!(error = %e, "failed to spawn TTS worker");
                    return;
                }
            }
        }
        if let Some(tx) = &self.tx {
            let _ = tx.try_send(TtsCommand::Speak {
                text: trimmed.to_owned(),
                volume: volume.min(100),
                rate: rate.clamp(-10, 10),
                interrupt,
            });
        }
    }

    pub fn stop_and_unload(&mut self) {
        if let Some(tx) = self.tx.take() {
            let _ = tx.try_send(TtsCommand::Shutdown);
        }
        if let Some(jh) = self.worker.take() {
            let _ = jh.join();
        }
        self.running.store(false, Ordering::Release);
        crate::trim_process_memory();
    }
}

impl Drop for TtsEngine {
    fn drop(&mut self) {
        self.stop_and_unload();
    }
}

#[cfg(windows)]
fn tts_worker_main(rx: crossbeam_channel::Receiver<TtsCommand>) {
    use std::time::Duration;
    use windows::Win32::Media::Speech::{
        ISpVoice, SPF_ASYNC, SPF_IS_NOT_XML, SPF_PURGEBEFORESPEAK, SpVoice,
    };
    use windows::Win32::System::Com::{
        CLSCTX_ALL, COINIT_APARTMENTTHREADED, CoCreateInstance, CoInitializeEx, CoUninitialize,
    };
    use windows::core::PCWSTR;

    let hr = unsafe { CoInitializeEx(None, COINIT_APARTMENTTHREADED) };
    let need_uninit = hr.is_ok();
    let voice: Option<ISpVoice> =
        unsafe { CoCreateInstance(&SpVoice, None, CLSCTX_ALL).ok() };
    let Some(voice) = voice else {
        tracing::warn!("SAPI ISpVoice unavailable on this system");
        if need_uninit {
            unsafe {
                CoUninitialize();
            }
        }
        return;
    };

    loop {
        match rx.recv_timeout(Duration::from_secs(60)) {
            Ok(TtsCommand::Speak {
                text,
                volume,
                rate,
                interrupt,
            }) => {
                let wide: Vec<u16> = text.encode_utf16().chain(std::iter::once(0)).collect();
                let mut flags = SPF_ASYNC.0 | SPF_IS_NOT_XML.0;
                if interrupt {
                    flags |= SPF_PURGEBEFORESPEAK.0;
                }
                unsafe {
                    let _ = voice.SetVolume(volume.min(100) as u16);
                    let _ = voice.SetRate(rate.clamp(-10, 10) as i32);
                    let _ = voice.Speak(PCWSTR(wide.as_ptr()), flags as u32, None);
                }
            }
            Ok(TtsCommand::Shutdown)
            | Err(crossbeam_channel::RecvTimeoutError::Timeout)
            | Err(crossbeam_channel::RecvTimeoutError::Disconnected) => {
                let purge_flags = (SPF_ASYNC.0 | SPF_PURGEBEFORESPEAK.0) as u32;
                let empty: [u16; 1] = [0];
                unsafe {
                    let _ = voice.Speak(PCWSTR(empty.as_ptr()), purge_flags, None);
                }
                break;
            }
        }
    }

    drop(voice);
    if need_uninit {
        unsafe {
            CoUninitialize();
        }
    }
}

#[cfg(not(windows))]
fn tts_worker_main(rx: crossbeam_channel::Receiver<TtsCommand>) {
    use std::time::Duration;
    loop {
        match rx.recv_timeout(Duration::from_secs(60)) {
            Ok(TtsCommand::Speak { .. }) => {}
            Ok(TtsCommand::Shutdown)
            | Err(crossbeam_channel::RecvTimeoutError::Timeout)
            | Err(crossbeam_channel::RecvTimeoutError::Disconnected) => break,
        }
    }
}

const MAX_TTS_CHARS: usize = 120;

/// Replaces URLs with a spoken placeholder, collapses whitespace, and caps length to 120 chars.
pub fn sanitize_tts_text(raw: &str, zh: bool) -> String {
    let url_word = if zh { "链接" } else { "link" };
    let mut out = String::with_capacity(raw.len().min(MAX_TTS_CHARS * 4));
    let mut prev_space = true;

    for token in raw.split_whitespace() {
        let lower = token.to_ascii_lowercase();
        let is_url = lower.starts_with("http://")
            || lower.starts_with("https://")
            || lower.starts_with("mumble://");
        let piece = if is_url { url_word } else { token };
        if !prev_space && !out.is_empty() {
            out.push(' ');
        }
        out.push_str(piece);
        prev_space = false;
        if out.chars().count() >= MAX_TTS_CHARS {
            break;
        }
    }

    let count = out.chars().count();
    if count > MAX_TTS_CHARS {
        let truncated: String = out.chars().take(MAX_TTS_CHARS).collect();
        return truncated.trim_end().to_owned();
    }
    out.trim().to_owned()
}

pub fn format_tts_connected(server: &str, zh: bool) -> String {
    let s = sanitize_tts_text(server, zh);
    if zh {
        if s.is_empty() {
            "已连接服务器".to_owned()
        } else {
            format!("已连接到 {s}")
        }
    } else if s.is_empty() {
        "Connected".to_owned()
    } else {
        format!("Connected to {s}")
    }
}

pub fn format_tts_disconnected(zh: bool) -> String {
    if zh {
        "已断开连接".to_owned()
    } else {
        "Disconnected".to_owned()
    }
}

pub fn format_tts_user_join(user: &str, zh: bool) -> String {
    let u = sanitize_tts_text(user, zh);
    if zh {
        format!("{u} 进入频道")
    } else {
        format!("{u} joined")
    }
}

pub fn format_tts_user_leave(user: &str, zh: bool) -> String {
    let u = sanitize_tts_text(user, zh);
    if zh {
        format!("{u} 离开频道")
    } else {
        format!("{u} left")
    }
}

pub fn format_tts_channel_switch(channel: &str, zh: bool) -> String {
    let c = sanitize_tts_text(channel, zh);
    if zh {
        format!("已进入 {c}")
    } else {
        format!("Moved to {c}")
    }
}

pub fn format_tts_mute(muted: bool, zh: bool) -> String {
    match (muted, zh) {
        (true, true) => "已静音".to_owned(),
        (false, true) => "取消静音".to_owned(),
        (true, false) => "Muted".to_owned(),
        (false, false) => "Unmuted".to_owned(),
    }
}

pub fn format_tts_deaf(deaf: bool, zh: bool) -> String {
    match (deaf, zh) {
        (true, true) => "已拒听".to_owned(),
        (false, true) => "取消拒听".to_owned(),
        (true, false) => "Deafened".to_owned(),
        (false, false) => "Undeafened".to_owned(),
    }
}

pub fn format_tts_text_message(sender: &str, body: &str, zh: bool) -> String {
    let s = sanitize_tts_text(sender, zh);
    let b = sanitize_tts_text(body, zh);
    if b.is_empty() {
        return if zh {
            format!("{s} 发来消息")
        } else {
            format!("Message from {s}")
        };
    }
    let combined = if zh {
        format!("{s} 说：{b}")
    } else {
        format!("{s}: {b}")
    };
    combined.chars().take(MAX_TTS_CHARS).collect()
}

pub fn format_tts_sample(zh: bool) -> String {
    if zh {
        "语音播报测试".to_owned()
    } else {
        "Voice announcement test".to_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_replaces_urls_collapses_spaces_and_truncates() {
        assert_eq!(
            sanitize_tts_text("hello   https://example.com/a/b   world", true),
            "hello 链接 world"
        );
        assert_eq!(
            sanitize_tts_text("open mumble://voice.local:64738/room", false),
            "open link"
        );
        let long = "a ".repeat(100);
        let out = sanitize_tts_text(&long, false);
        assert!(out.chars().count() <= MAX_TTS_CHARS);
    }

    #[test]
    fn phrase_formatters_produce_concise_localized_text() {
        assert_eq!(format_tts_user_join("Alice", true), "Alice 进入频道");
        assert_eq!(format_tts_user_leave("Alice", false), "Alice left");
        assert_eq!(format_tts_mute(true, true), "已静音");
        assert_eq!(format_tts_deaf(true, true), "已拒听");
        assert_eq!(format_tts_channel_switch("Lobby", true), "已进入 Lobby");
        assert_eq!(
            format_tts_text_message("Bob", "https://example.com", true),
            "Bob 说：链接"
        );
    }

    #[test]
    fn engine_stays_lazy_and_unloads_cleanly() {
        let mut engine = TtsEngine::new();
        assert!(!engine.is_worker_running());
        engine.speak("   ".to_owned(), 85, 0, true);
        assert!(!engine.is_worker_running());
        engine.speak("test".to_owned(), 0, 0, true);
        assert!(!engine.is_worker_running());
        engine.speak("hello".to_owned(), 80, 1, true);
        engine.stop_and_unload();
        assert!(!engine.is_worker_running());
    }
}
