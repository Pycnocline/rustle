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

#[derive(Debug, Clone, Default)]
pub struct AudioStreamConfig {
    pub input_device_id: Option<String>,
    pub output_device_id: Option<String>,
    pub loopback_enabled: bool,
    pub tx_wake: Option<std::thread::Thread>,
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
