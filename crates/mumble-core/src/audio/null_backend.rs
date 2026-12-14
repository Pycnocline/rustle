use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use mumble_dsp::AtomicAudioDiagnostics;

use super::{AudioStreamChannels, AudioStreamConfig, AudioStreamController};
use crate::model::{AudioDeviceInfo, AudioDeviceList};

pub fn enumerate_audio_devices() -> AudioDeviceList {
    AudioDeviceList {
        inputs: vec![AudioDeviceInfo {
            id: String::new(),
            name: "Default System Capture (Null Mock)".to_owned(),
            is_default: true,
        }],
        outputs: vec![AudioDeviceInfo {
            id: String::new(),
            name: "Default System Playback (Null Mock)".to_owned(),
            is_default: true,
        }],
    }
}

pub fn start_null_streams(
    _cfg: AudioStreamConfig,
    diagnostics: Arc<AtomicAudioDiagnostics>,
) -> (AudioStreamController, AudioStreamChannels) {
    diagnostics.set_capture_format(48_000, 1);
    diagnostics.set_render_format(48_000, 1);
    diagnostics.set_playback_format(48_000, 2);

    let (_cap_tx, capture_rx) = rtrb::RingBuffer::<f32>::new(48_000);
    let (_ren_tx, render_rx) = rtrb::RingBuffer::<f32>::new(48_000);
    let (playback_tx, _play_rx) = rtrb::RingBuffer::<f32>::new(96_000);

    (
        AudioStreamController::new(Arc::new(AtomicBool::new(false)), Vec::new()),
        AudioStreamChannels {
            capture_rx,
            render_rx,
            playback_tx,
        },
    )
}
