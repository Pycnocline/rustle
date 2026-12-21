use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;

use mumble_dsp::AtomicAudioDiagnostics;

use crate::model::AudioDeviceList;

#[cfg(not(windows))]
mod null_backend;
#[cfg(windows)]
mod wasapi_backend;

/// Wait-free `rtrb` endpoints bridging WASAPI real-time threads and DSP threads.
pub struct AudioStreamChannels {
    pub capture_rx: rtrb::Consumer<f32>,
    pub render_rx: rtrb::Consumer<f32>,
    pub playback_tx: rtrb::Producer<f32>,
    pub playback_ready: Arc<AtomicBool>,
}

/// Lifecycle owner for the background audio I/O threads.
pub struct AudioStreamController {
    shutdown: Arc<AtomicBool>,
    threads: Vec<JoinHandle<()>>,
}

impl AudioStreamController {
    pub(crate) fn new(shutdown: Arc<AtomicBool>, threads: Vec<JoinHandle<()>>) -> Self {
        Self { shutdown, threads }
    }

    pub fn shutdown_and_join(&mut self) {
        self.shutdown.store(true, Ordering::Release);
        for handle in self.threads.drain(..) {
            let _ = handle.join();
        }
    }
}

impl Drop for AudioStreamController {
    fn drop(&mut self) {
        self.shutdown_and_join();
    }
}

#[cfg(windows)]
pub(crate) use wasapi_backend::HighResTimerGuard;

#[cfg(not(windows))]
pub(crate) struct HighResTimerGuard;

#[cfg(not(windows))]
impl HighResTimerGuard {
    #[inline]
    pub(crate) fn enter() -> Self {
        Self
    }
}

/// Shared atomic gate letting the capture thread skip DSP pushing/unparking when muted or PTT-idle.
#[derive(Debug, Clone, Default)]
pub struct CaptureWakeGate {
    pub session_connected: Arc<AtomicBool>,
    pub ptt_active: Arc<AtomicBool>,
    pub whisper_active: Arc<AtomicBool>,
    pub push_to_mute: Arc<AtomicBool>,
    pub server_tx_blocked: Arc<AtomicBool>,
    pub self_muted: Arc<AtomicBool>,
    pub ptt_mode: Arc<AtomicBool>,
    pub loopback_active: Arc<AtomicBool>,
    pub tx_in_flight: Arc<AtomicBool>,
    pub mic_preview: Arc<AtomicBool>,
    pub enroll_active: Arc<AtomicBool>,
}

impl CaptureWakeGate {
    #[inline]
    pub fn needs_tx_dsp(&self) -> bool {
        if self.loopback_active.load(Ordering::Relaxed)
            || self.tx_in_flight.load(Ordering::Relaxed)
            || self.enroll_active.load(Ordering::Relaxed)
            || self.mic_preview.load(Ordering::Relaxed)
        {
            return true;
        }
        if !self.session_connected.load(Ordering::Relaxed) {
            return false;
        }
        let muted = self.self_muted.load(Ordering::Relaxed)
            || self.push_to_mute.load(Ordering::Relaxed)
            || self.server_tx_blocked.load(Ordering::Relaxed);
        if muted {
            return false;
        }
        if self.ptt_mode.load(Ordering::Relaxed) {
            self.ptt_active.load(Ordering::Relaxed) || self.whisper_active.load(Ordering::Relaxed)
        } else {
            true
        }
    }

    #[inline]
    pub fn needs_meter(&self) -> bool {
        self.mic_preview.load(Ordering::Relaxed) || self.enroll_active.load(Ordering::Relaxed)
    }
}

#[derive(Debug, Clone, Default)]
pub struct AudioStreamConfig {
    pub input_device_id: Option<String>,
    pub output_device_id: Option<String>,
    pub loopback_enabled: bool,
    pub tx_wake: Option<std::thread::Thread>,
    pub wake_gate: Option<CaptureWakeGate>,
}

pub fn enumerate_audio_devices() -> AudioDeviceList {
    #[cfg(windows)]
    {
        wasapi_backend::enumerate_audio_devices()
    }
    #[cfg(not(windows))]
    {
        null_backend::enumerate_audio_devices()
    }
}

pub fn start_audio_streams(
    cfg: AudioStreamConfig,
    diagnostics: Arc<AtomicAudioDiagnostics>,
) -> (AudioStreamController, AudioStreamChannels) {
    #[cfg(windows)]
    {
        wasapi_backend::start_wasapi_streams(cfg, diagnostics)
    }
    #[cfg(not(windows))]
    {
        null_backend::start_null_streams(cfg, diagnostics)
    }
}
