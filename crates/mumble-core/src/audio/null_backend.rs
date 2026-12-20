use std::f32::consts::TAU;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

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
    cfg: AudioStreamConfig,
    diagnostics: Arc<AtomicAudioDiagnostics>,
) -> (AudioStreamController, AudioStreamChannels) {
    diagnostics.set_capture_format(48_000, 1);
    diagnostics.set_render_format(48_000, 1);
    diagnostics.set_playback_format(48_000, 2);

    let (mut cap_tx, capture_rx) = rtrb::RingBuffer::<f32>::new(8_192);
    let (_ren_tx, render_rx) = rtrb::RingBuffer::<f32>::new(8_192);
    let (playback_tx, mut play_rx) = rtrb::RingBuffer::<f32>::new(16_384);

    let shutdown = Arc::new(AtomicBool::new(false));
    let mut threads = Vec::new();

    let mode = std::env::var("MUMBLE_LITE_TEST_AUDIO").ok();
    let emit_tone = mode.as_deref() == Some("tone");
    let drain_playback = emit_tone || mode.as_deref() == Some("drain");
    if drain_playback {
        let shut = Arc::clone(&shutdown);
        let diag = Arc::clone(&diagnostics);
        let tx_wake = cfg.tx_wake;
        if let Ok(jh) = thread::Builder::new()
            .name("null-test-audio".to_owned())
            .spawn(move || {
                let mut phase = 0usize;
                let mut tone = [0.0f32; 480];
                let mut next_tick = Instant::now() + Duration::from_millis(10);
                while !shut.load(Ordering::Acquire) {
                    let avail = play_rx.slots();
                    if avail > 0
                        && let Ok(chunk) = play_rx.read_chunk(avail)
                    {
                        chunk.commit_all();
                    }
                    if emit_tone {
                        for s in tone.iter_mut() {
                            *s = (TAU * 440.0 * (phase as f32) / 48_000.0).sin() * 0.25;
                            phase = (phase + 1) % 48_000;
                        }
                        diag.observe_capture_samples(&tone, false);
                        let cap_avail = cap_tx.slots().min(tone.len());
                        if cap_avail > 0
                            && let Ok(mut chunk) = cap_tx.write_chunk(cap_avail)
                        {
                            let (s1, s2) = chunk.as_mut_slices();
                            let n1 = s1.len();
                            s1.copy_from_slice(&tone[..n1]);
                            if !s2.is_empty() {
                                s2.copy_from_slice(&tone[n1..cap_avail]);
                            }
                            chunk.commit_all();
                        }
                        if let Some(t) = tx_wake.as_ref() {
                            t.unpark();
                        }
                    }
                    let now = Instant::now();
                    if next_tick > now {
                        thread::sleep(next_tick - now);
                    }
                    next_tick += Duration::from_millis(10);
                }
            })
        {
            threads.push(jh);
        }
    }

    (
        AudioStreamController::new(shutdown, threads),
        AudioStreamChannels {
            capture_rx,
            render_rx,
            playback_tx,
            playback_ready: Arc::new(AtomicBool::new(true)),
        },
    )
}
