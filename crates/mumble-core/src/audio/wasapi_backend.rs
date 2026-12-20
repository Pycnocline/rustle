use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use mumble_dsp::AtomicAudioDiagnostics;
use wasapi::{
    AudioClient, DeviceCollection, DeviceEnumerator, Direction, SampleType, StreamMode,
    WasapiError, WaveFormat, deinitialize, initialize_mta,
};
use windows::Win32::Foundation::HANDLE;
use windows::Win32::System::Threading::{
    AvRevertMmThreadCharacteristics, AvSetMmThreadCharacteristicsW,
};
use windows::core::w;

use super::{AudioStreamChannels, AudioStreamConfig, AudioStreamController, CaptureWakeGate};
use crate::model::{AudioDeviceInfo, AudioDeviceList};

#[link(name = "winmm")]
unsafe extern "system" {
    fn timeBeginPeriod(uPeriod: u32) -> u32;
    fn timeEndPeriod(uPeriod: u32) -> u32;
}

pub(crate) struct HighResTimerGuard(bool);

impl HighResTimerGuard {
    pub(crate) fn enter() -> Self {
        let ok = unsafe { timeBeginPeriod(1) } == 0;
        Self(ok)
    }
}

impl Drop for HighResTimerGuard {
    fn drop(&mut self) {
        if self.0 {
            unsafe {
                timeEndPeriod(1);
            }
        }
    }
}

struct ComMtaGuard(bool);

impl ComMtaGuard {
    fn enter() -> Self {
        Self(initialize_mta().is_ok())
    }
}

impl Drop for ComMtaGuard {
    fn drop(&mut self) {
        if self.0 {
            unsafe {
                deinitialize();
            }
        }
    }
}

struct MmcssProAudioGuard(Option<HANDLE>);

impl MmcssProAudioGuard {
    fn enter() -> Self {
        let mut task_index = 0u32;
        let handle = unsafe { AvSetMmThreadCharacteristicsW(w!("Pro Audio"), &mut task_index) }.ok();
        Self(handle)
    }
}

impl Drop for MmcssProAudioGuard {
    fn drop(&mut self) {
        if let Some(h) = self.0.take() {
            unsafe {
                let _ = AvRevertMmThreadCharacteristics(h);
            }
        }
    }
}

#[derive(Clone, Copy)]
struct FormatInfo {
    sample_rate: u32,
    channels: usize,
    bits_per_sample: u16,
    valid_bits: u16,
    sample_type: SampleType,
    block_align: usize,
}

impl FormatInfo {
    fn from_wave_format(wf: &WaveFormat) -> Result<Self, String> {
        let sample_type = wf
            .get_subformat()
            .map_err(|e| format!("unsupported WASAPI sample subformat: {e}"))?;
        Ok(Self {
            sample_rate: wf.get_samplespersec().max(8_000),
            channels: usize::from(wf.get_nchannels().max(1)),
            bits_per_sample: wf.get_bitspersample(),
            valid_bits: wf.get_validbitspersample(),
            sample_type,
            block_align: (wf.get_blockalign() as usize).max(1),
        })
    }
}

pub fn enumerate_audio_devices() -> AudioDeviceList {
    match thread::Builder::new()
        .name("wasapi-enum".to_owned())
        .spawn(enumerate_audio_devices_mta)
    {
        Ok(jh) => jh.join().unwrap_or_default(),
        Err(_) => AudioDeviceList::default(),
    }
}

fn enumerate_audio_devices_mta() -> AudioDeviceList {
    let _com = ComMtaGuard::enter();
    let mut list = AudioDeviceList::default();
    let Ok(enumerator) = DeviceEnumerator::new() else {
        return list;
    };

    let default_in_id = enumerator
        .get_default_device(Direction::Capture)
        .ok()
        .and_then(|d| d.get_id().ok());
    let default_out_id = enumerator
        .get_default_device(Direction::Render)
        .ok()
        .and_then(|d| d.get_id().ok());

    if let Ok(col) = enumerator.get_device_collection(Direction::Capture) {
        collect_devices(&col, default_in_id.as_deref(), &mut list.inputs);
    }
    if let Ok(col) = enumerator.get_device_collection(Direction::Render) {
        collect_devices(&col, default_out_id.as_deref(), &mut list.outputs);
    }
    list
}

fn collect_devices(
    collection: &DeviceCollection,
    default_id: Option<&str>,
    out: &mut Vec<AudioDeviceInfo>,
) {
    for dev in collection.into_iter().flatten() {
        let Ok(id) = dev.get_id() else { continue };
        let name = dev
            .get_friendlyname()
            .unwrap_or_else(|_| "Audio Device".to_owned());
        let is_default = default_id == Some(id.as_str());
        out.push(AudioDeviceInfo {
            id,
            name,
            is_default,
        });
    }
}

pub fn start_wasapi_streams(
    cfg: AudioStreamConfig,
    diagnostics: Arc<AtomicAudioDiagnostics>,
) -> (AudioStreamController, AudioStreamChannels) {
    let shutdown = Arc::new(AtomicBool::new(false));
    // Compact SPSC ring buffers allocated once up front (~256 KB total).
    let (cap_tx, capture_rx) = rtrb::RingBuffer::<f32>::new(16_384);
    let (ren_tx, render_rx) = rtrb::RingBuffer::<f32>::new(16_384);
    let (playback_tx, play_rx) = rtrb::RingBuffer::<f32>::new(65_536);

    let mut threads = Vec::with_capacity(3);

    {
        let shutdown_c = Arc::clone(&shutdown);
        let diag_c = Arc::clone(&diagnostics);
        let dev_id = cfg.input_device_id.clone();
        let tx_wake = cfg.tx_wake.clone();
        let wake_gate = cfg.wake_gate.clone();
        if let Ok(jh) = thread::Builder::new()
            .name("wasapi-capture".to_owned())
            .spawn(move || {
                capture_thread_main(dev_id, cap_tx, diag_c, tx_wake, wake_gate, shutdown_c)
            })
        {
            threads.push(jh);
        }
    }

    if cfg.loopback_enabled {
        let shutdown_l = Arc::clone(&shutdown);
        let diag_l = Arc::clone(&diagnostics);
        let dev_id = cfg.output_device_id.clone();
        if let Ok(jh) = thread::Builder::new()
            .name("wasapi-loopback".to_owned())
            .spawn(move || loopback_thread_main(dev_id, ren_tx, diag_l, shutdown_l))
        {
            threads.push(jh);
        }
    } else {
        drop(ren_tx);
    }

    let playback_ready = Arc::new(AtomicBool::new(false));
    {
        let shutdown_p = Arc::clone(&shutdown);
        let diag_p = Arc::clone(&diagnostics);
        let dev_id = cfg.output_device_id;
        let ready_p = Arc::clone(&playback_ready);
        if let Ok(jh) = thread::Builder::new()
            .name("wasapi-playback".to_owned())
            .spawn(move || playback_thread_main(dev_id, play_rx, diag_p, ready_p, shutdown_p))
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
            playback_ready,
        },
    )
}

fn open_client_for_device(device_id: Option<&str>, direction: Direction) -> Result<AudioClient, String> {
    if let Some(id) = device_id.filter(|id| !id.is_empty()) {
        if let Ok(enumerator) = DeviceEnumerator::new()
            && let Ok(dev) = enumerator.get_device(id)
            && let Ok(client) = dev.get_iaudioclient()
        {
            return Ok(client);
        }
        tracing::warn!("WASAPI device '{id}' unavailable; falling back to default {direction:?} device");
    }
    // Automatic Stream Routing on default Windows device!
    AudioClient::new_default_device_client(direction)
        .map_err(|e| format!("new_default_device_client failed: {e}"))
}

fn open_loopback_client(device_id: Option<&str>) -> Result<AudioClient, String> {
    if let Some(id) = device_id.filter(|id| !id.is_empty()) {
        if let Ok(enumerator) = DeviceEnumerator::new()
            && let Ok(dev) = enumerator.get_device(id)
            && let Ok(client) = dev.get_iaudioclient()
        {
            return Ok(client);
        }
        tracing::warn!("WASAPI loopback device '{id}' unavailable; falling back to default render device");
    }
    AudioClient::new_default_device_client(Direction::Render)
        .map_err(|e| format!("loopback new_default_device_client failed: {e}"))
}

fn capture_thread_main(
    device_id: Option<String>,
    mut prod: rtrb::Producer<f32>,
    diagnostics: Arc<AtomicAudioDiagnostics>,
    tx_wake: Option<thread::Thread>,
    wake_gate: Option<CaptureWakeGate>,
    shutdown: Arc<AtomicBool>,
) {
    let _com = ComMtaGuard::enter();
    let _mmcss = MmcssProAudioGuard::enter();

    while !shutdown.load(Ordering::Acquire) {
        if let Err(err) = run_capture_session(
            device_id.as_deref(),
            &mut prod,
            &diagnostics,
            tx_wake.as_ref(),
            wake_gate.as_ref(),
            &shutdown,
        ) {
            tracing::warn!("WASAPI capture session ended: {err}");
            if !shutdown.load(Ordering::Acquire) {
                thread::sleep(Duration::from_millis(250));
            }
        }
    }
}

fn run_capture_session(
    device_id: Option<&str>,
    prod: &mut rtrb::Producer<f32>,
    diagnostics: &AtomicAudioDiagnostics,
    tx_wake: Option<&thread::Thread>,
    wake_gate: Option<&CaptureWakeGate>,
    shutdown: &AtomicBool,
) -> Result<(), String> {
    let mut client = open_client_for_device(device_id, Direction::Capture)?;
    // Always query device native MixFormat in Shared Event-Driven mode (never exclusive by default).
    let mix_fmt = client
        .get_mixformat()
        .map_err(|e| format!("get_mixformat failed: {e}"))?;
    let info = FormatInfo::from_wave_format(&mix_fmt)?;
    let (def_period, _min_period) = client
        .get_device_period()
        .map_err(|e| format!("get_device_period failed: {e}"))?;
    let buf_hns = (def_period * 4).max(400_000);

    client
        .initialize_client(
            &mix_fmt,
            Direction::Capture,
            StreamMode::EventsShared {
                autoconvert: false,
                buffer_duration_hns: buf_hns,
            },
            None,
        )
        .map_err(|e| format!("initialize_client capture failed: {e}"))?;

    let h_event = client
        .set_get_eventhandle()
        .map_err(|e| format!("set_get_eventhandle failed: {e}"))?;
    let cap_client = client
        .get_audiocaptureclient()
        .map_err(|e| format!("get_audiocaptureclient failed: {e}"))?;
    let buf_frames = client.get_buffer_size().unwrap_or(2048) as usize;

    diagnostics.set_capture_format(info.sample_rate, info.channels as u16);

    // Pre-allocate ALL scratch buffers BEFORE entering the real-time audio loop.
    let cap_capacity_frames = buf_frames.max(2048) * 2;
    let mut raw_buf = vec![0u8; cap_capacity_frames * info.block_align];
    let mut mono_buf = vec![0.0f32; cap_capacity_frames];

    client
        .start_stream()
        .map_err(|e| format!("start_stream capture failed: {e}"))?;

    let mut result = Ok(());
    while !shutdown.load(Ordering::Acquire) {
        if let Err(err) = h_event.wait_for_event(50)
            && !matches!(err, WasapiError::EventTimeout)
        {
            result = Err(format!("capture wait_for_event failed: {err}"));
            break;
        }

        let active_tx = wake_gate.is_none_or(CaptureWakeGate::needs_tx_dsp);
        let need_meter = active_tx || wake_gate.is_some_and(CaptureWakeGate::needs_meter);

        // Drain all ready packets with ZERO allocation, ZERO Mutex, ZERO I/O.
        let mut pushed_any = false;
        loop {
            match cap_client.read_from_device(&mut raw_buf) {
                Ok((0, _)) => break,
                Ok((frames_read, buf_info)) => {
                    let frames = (frames_read as usize).min(mono_buf.len());
                    if frames == 0 {
                        break;
                    }
                    if !need_meter {
                        continue;
                    }
                    let byte_len = frames * info.block_align;
                    decode_pcm_to_mono_f32(
                        &raw_buf[..byte_len],
                        info,
                        buf_info.flags.silent,
                        &mut mono_buf[..frames],
                    );
                    diagnostics.observe_capture_samples(&mono_buf[..frames], buf_info.flags.silent);
                    if active_tx {
                        push_rtrb_slice(prod, &mono_buf[..frames], Some(diagnostics), true);
                        pushed_any = true;
                    }
                }
                Err(e) => {
                    result = Err(format!("read_from_device failed: {e}"));
                    break;
                }
            }
        }
        if pushed_any && let Some(t) = tx_wake {
            t.unpark();
        }
        if result.is_err() {
            break;
        }
    }

    let _ = client.stop_stream();
    result
}

fn loopback_thread_main(
    device_id: Option<String>,
    mut prod: rtrb::Producer<f32>,
    diagnostics: Arc<AtomicAudioDiagnostics>,
    shutdown: Arc<AtomicBool>,
) {
    let _com = ComMtaGuard::enter();
    let _mmcss = MmcssProAudioGuard::enter();

    while !shutdown.load(Ordering::Acquire) {
        if let Err(err) =
            run_loopback_session(device_id.as_deref(), &mut prod, &diagnostics, &shutdown)
        {
            tracing::warn!("WASAPI loopback session ended: {err}");
            if !shutdown.load(Ordering::Acquire) {
                thread::sleep(Duration::from_millis(250));
            }
        }
    }
}

fn run_loopback_session(
    device_id: Option<&str>,
    prod: &mut rtrb::Producer<f32>,
    diagnostics: &AtomicAudioDiagnostics,
    shutdown: &AtomicBool,
) -> Result<(), String> {
    // Open render endpoint in capture direction -> wasapi automatically sets AUDCLNT_STREAMFLAGS_LOOPBACK.
    let mut client = open_loopback_client(device_id)?;
    let mut mix_fmt = client
        .get_mixformat()
        .map_err(|e| format!("loopback get_mixformat failed: {e}"))?;
    let mut info = FormatInfo::from_wave_format(&mix_fmt)?;
    let (def_period, _min_period) = client
        .get_device_period()
        .map_err(|e| format!("loopback get_device_period failed: {e}"))?;
    let buf_hns = (def_period * 4).max(400_000);

    let event_handle = match client.initialize_client(
        &mix_fmt,
        Direction::Capture,
        StreamMode::EventsShared {
            autoconvert: false,
            buffer_duration_hns: buf_hns,
        },
        None,
    ) {
        Ok(()) => Some(
            client
                .set_get_eventhandle()
                .map_err(|e| format!("loopback set_get_eventhandle failed: {e}"))?,
        ),
        Err(ev_err) => {
            tracing::warn!(
                "WASAPI loopback EventsShared failed ({ev_err}); retrying with PollingShared"
            );
            client = open_loopback_client(device_id)?;
            mix_fmt = client
                .get_mixformat()
                .map_err(|e| format!("loopback get_mixformat failed: {e}"))?;
            info = FormatInfo::from_wave_format(&mix_fmt)?;
            client
                .initialize_client(
                    &mix_fmt,
                    Direction::Capture,
                    StreamMode::PollingShared {
                        autoconvert: false,
                        buffer_duration_hns: buf_hns,
                    },
                    None,
                )
                .map_err(|e| format!("initialize_client loopback PollingShared failed: {e}"))?;
            None
        }
    };

    let cap_client = client
        .get_audiocaptureclient()
        .map_err(|e| format!("loopback get_audiocaptureclient failed: {e}"))?;
    let buf_frames = client.get_buffer_size().unwrap_or(2048) as usize;

    diagnostics.set_render_format(info.sample_rate, info.channels as u16);

    let cap_capacity_frames = buf_frames.max(2048) * 2;
    let mut raw_buf = vec![0u8; cap_capacity_frames * info.block_align];
    let mut mono_buf = vec![0.0f32; cap_capacity_frames];

    client
        .start_stream()
        .map_err(|e| format!("loopback start_stream failed: {e}"))?;

    let mut result = Ok(());
    let mut last_audio_time = Instant::now();
    while !shutdown.load(Ordering::Acquire) {
        let mut got_packet = false;
        let timed_out = if let Some(h_event) = event_handle.as_ref() {
            match h_event.wait_for_event(15) {
                Ok(()) => false,
                Err(WasapiError::EventTimeout) => true,
                Err(err) => {
                    result = Err(format!("loopback wait_for_event failed: {err}"));
                    break;
                }
            }
        } else {
            thread::sleep(Duration::from_millis(10));
            true
        };

        loop {
            match cap_client.read_from_device(&mut raw_buf) {
                Ok((0, _)) => break,
                Ok((frames_read, buf_info)) => {
                    got_packet = true;
                    let frames = (frames_read as usize).min(mono_buf.len());
                    if frames == 0 {
                        break;
                    }
                    let byte_len = frames * info.block_align;
                    decode_pcm_to_mono_f32(
                        &raw_buf[..byte_len],
                        info,
                        buf_info.flags.silent,
                        &mut mono_buf[..frames],
                    );
                    push_rtrb_slice(prod, &mono_buf[..frames], None, false);
                }
                Err(e) => {
                    result = Err(format!("loopback read_from_device failed: {e}"));
                    break;
                }
            }
        }

        if result.is_err() {
            break;
        }

        if got_packet {
            last_audio_time = Instant::now();
        } else if timed_out {
            // Keep render clock locked to nanosecond wall time when no system audio is playing.
            let elapsed_ns = last_audio_time.elapsed().as_nanos();
            let silence_frames =
                ((elapsed_ns * u128::from(info.sample_rate)) / 1_000_000_000) as usize;
            let n = silence_frames.min(cap_capacity_frames);
            if n > 0 {
                mono_buf[..n].fill(0.0);
                push_rtrb_slice(prod, &mono_buf[..n], None, false);
                let advanced_ns = (n as u128 * 1_000_000_000) / u128::from(info.sample_rate);
                last_audio_time += Duration::from_nanos(advanced_ns as u64);
                if last_audio_time.elapsed() > Duration::from_millis(200) {
                    last_audio_time = Instant::now();
                }
            }
        }
    }

    let _ = client.stop_stream();
    result
}

fn playback_thread_main(
    device_id: Option<String>,
    mut cons: rtrb::Consumer<f32>,
    diagnostics: Arc<AtomicAudioDiagnostics>,
    playback_ready: Arc<AtomicBool>,
    shutdown: Arc<AtomicBool>,
) {
    let _com = ComMtaGuard::enter();
    let _mmcss = MmcssProAudioGuard::enter();

    while !shutdown.load(Ordering::Acquire) {
        if let Err(err) = run_playback_session(
            device_id.as_deref(),
            &mut cons,
            &diagnostics,
            &playback_ready,
            &shutdown,
        ) {
            playback_ready.store(false, Ordering::Release);
            tracing::warn!("WASAPI playback session ended: {err}");
            if !shutdown.load(Ordering::Acquire) {
                thread::sleep(Duration::from_millis(250));
            }
        }
    }
    playback_ready.store(false, Ordering::Release);
}

fn run_playback_session(
    device_id: Option<&str>,
    cons: &mut rtrb::Consumer<f32>,
    diagnostics: &AtomicAudioDiagnostics,
    playback_ready: &AtomicBool,
    shutdown: &AtomicBool,
) -> Result<(), String> {
    let mut client = open_client_for_device(device_id, Direction::Render)?;
    let mix_fmt = client
        .get_mixformat()
        .map_err(|e| format!("playback get_mixformat failed: {e}"))?;
    let info = FormatInfo::from_wave_format(&mix_fmt)?;
    let (def_period, _min_period) = client
        .get_device_period()
        .map_err(|e| format!("playback get_device_period failed: {e}"))?;
    let buf_hns = (def_period * 4).max(400_000);

    client
        .initialize_client(
            &mix_fmt,
            Direction::Render,
            StreamMode::EventsShared {
                autoconvert: false,
                buffer_duration_hns: buf_hns,
            },
            None,
        )
        .map_err(|e| format!("initialize_client playback failed: {e}"))?;

    if let Ok(session_ctrl) = client.get_audiosessioncontrol() {
        let _ = session_ctrl.set_display_name("Rustle");
    }

    let h_event = client
        .set_get_eventhandle()
        .map_err(|e| format!("playback set_get_eventhandle failed: {e}"))?;
    let render_client = client
        .get_audiorenderclient()
        .map_err(|e| format!("playback get_audiorenderclient failed: {e}"))?;
    let buf_frames = client.get_buffer_size().unwrap_or(2048) as usize;

    diagnostics.set_playback_format(info.sample_rate, info.channels as u16);

    // Pre-allocate ALL playback scratch buffers before entering RT loop.
    let cap_frames = buf_frames.max(2048) * 2;
    let mut stereo_in = vec![0.0f32; cap_frames * 2];
    let mut out_bytes = vec![0u8; cap_frames * info.block_align];

    // Pre-fill initial buffer with silence so event-driven render starts cleanly.
    if let Ok(avail) = client.get_available_space_in_frames() {
        let frames = (avail as usize).min(cap_frames);
        if frames > 0 {
            let bytes = frames * info.block_align;
            out_bytes[..bytes].fill(0);
            let _ = render_client.write_to_device(&out_bytes[..bytes], None);
        }
    }

    client
        .start_stream()
        .map_err(|e| format!("playback start_stream failed: {e}"))?;
    playback_ready.store(true, Ordering::Release);

    let mut result = Ok(());
    let mut last_stereo = [0.0f32; 2];
    let mut was_underrun = false;
    while !shutdown.load(Ordering::Acquire) {
        if let Err(err) = h_event.wait_for_event(50)
            && !matches!(err, WasapiError::EventTimeout)
        {
            result = Err(format!("playback wait_for_event failed: {err}"));
            break;
        }

        let avail = match client.get_available_space_in_frames() {
            Ok(n) => (n as usize).min(cap_frames),
            Err(e) => {
                result = Err(format!("get_available_space_in_frames failed: {e}"));
                break;
            }
        };
        if avail == 0 {
            continue;
        }

        let out_byte_len = avail * info.block_align;
        let needed_stereo = avail * 2;
        let read_samples = pop_rtrb_slice(cons, &mut stereo_in[..needed_stereo]);

        if read_samples == 0 {
            if last_stereo[0].abs() > 1e-6 || last_stereo[1].abs() > 1e-6 {
                let ramp_frames = avail.min(96);
                let inv_ramp = 1.0 / ramp_frames.max(1) as f32;
                for f in 0..ramp_frames {
                    let g = 1.0 - (f + 1) as f32 * inv_ramp;
                    stereo_in[f * 2] = last_stereo[0] * g;
                    stereo_in[f * 2 + 1] = last_stereo[1] * g;
                }
                stereo_in[ramp_frames * 2..needed_stereo].fill(0.0);
                last_stereo = [0.0, 0.0];
                encode_stereo_f32_to_pcm(
                    &stereo_in[..needed_stereo],
                    info,
                    &mut out_bytes[..out_byte_len],
                );
            } else {
                // Fast-path: zero output bytes directly without float->PCM conversion loops
                out_bytes[..out_byte_len].fill(0);
            }
            was_underrun = true;
        } else {
            let read_frames = read_samples / 2;
            if was_underrun {
                let fade_in_frames = read_frames.min(96);
                let inv_ramp = 1.0 / fade_in_frames.max(1) as f32;
                for f in 0..fade_in_frames {
                    let g = (f + 1) as f32 * inv_ramp;
                    stereo_in[f * 2] *= g;
                    stereo_in[f * 2 + 1] *= g;
                }
                was_underrun = false;
            }
            if read_samples < needed_stereo {
                // Only count a glitch if playback cut out mid-signal rather than a faded talkspurt/cue tail
                let tail_peak = if read_samples >= 2 {
                    stereo_in[read_samples - 2]
                        .abs()
                        .max(stereo_in[read_samples - 1].abs())
                } else {
                    last_stereo[0].abs().max(last_stereo[1].abs())
                };
                if tail_peak > 0.002 {
                    diagnostics.inc_playback_xrun();
                }
                let rem_frames = avail - read_frames;
                if read_frames > 0 && rem_frames > 0 {
                    let tail_l = stereo_in[read_samples - 2];
                    let tail_r = stereo_in[read_samples - 1];
                    let ramp_frames = rem_frames.min(96);
                    let inv_ramp = 1.0 / ramp_frames as f32;
                    for f in 0..ramp_frames {
                        let g = 1.0 - (f + 1) as f32 * inv_ramp;
                        stereo_in[(read_frames + f) * 2] = tail_l * g;
                        stereo_in[(read_frames + f) * 2 + 1] = tail_r * g;
                    }
                    if ramp_frames < rem_frames {
                        stereo_in[(read_frames + ramp_frames) * 2..needed_stereo].fill(0.0);
                    }
                } else {
                    stereo_in[read_samples..needed_stereo].fill(0.0);
                }
                last_stereo = [0.0, 0.0];
                was_underrun = true;
            } else {
                last_stereo = [stereo_in[needed_stereo - 2], stereo_in[needed_stereo - 1]];
            }
            encode_stereo_f32_to_pcm(
                &stereo_in[..needed_stereo],
                info,
                &mut out_bytes[..out_byte_len],
            );
        }

        if let Err(e) = render_client.write_to_device(&out_bytes[..out_byte_len], None) {
            result = Err(format!("write_to_device failed: {e}"));
            break;
        }
    }

    let _ = client.stop_stream();
    result
}

#[inline]
fn push_rtrb_slice(
    prod: &mut rtrb::Producer<f32>,
    data: &[f32],
    diag: Option<&AtomicAudioDiagnostics>,
    count_xrun: bool,
) {
    let avail = prod.slots();
    let to_write = data.len().min(avail);
    if to_write < data.len() && count_xrun && let Some(d) = diag {
        d.inc_capture_xrun();
    }
    if to_write == 0 {
        return;
    }
    if let Ok(mut chunk) = prod.write_chunk(to_write) {
        let (s1, s2) = chunk.as_mut_slices();
        let n1 = s1.len();
        s1.copy_from_slice(&data[..n1]);
        if !s2.is_empty() {
            s2.copy_from_slice(&data[n1..to_write]);
        }
        chunk.commit_all();
    }
}

#[inline]
fn pop_rtrb_slice(cons: &mut rtrb::Consumer<f32>, dst: &mut [f32]) -> usize {
    let avail = cons.slots();
    // Keep stereo sample pairs aligned
    let to_read = (avail.min(dst.len()) / 2) * 2;
    if to_read == 0 {
        return 0;
    }
    if let Ok(chunk) = cons.read_chunk(to_read) {
        let (s1, s2) = chunk.as_slices();
        let n1 = s1.len();
        dst[..n1].copy_from_slice(s1);
        if !s2.is_empty() {
            dst[n1..to_read].copy_from_slice(s2);
        }
        chunk.commit_all();
        return to_read;
    }
    0
}

#[inline]
fn decode_sample_f32(raw: &[u8], off: usize, info: FormatInfo) -> f32 {
    match (info.sample_type, info.bits_per_sample) {
        (SampleType::Float, 32) => {
            let s = f32::from_le_bytes(raw[off..off + 4].try_into().unwrap());
            if s.is_finite() { s } else { 0.0 }
        }
        (SampleType::Float, 64) => {
            let s = f64::from_le_bytes(raw[off..off + 8].try_into().unwrap()) as f32;
            if s.is_finite() { s } else { 0.0 }
        }
        (SampleType::Int, 16) => {
            let v = i16::from_le_bytes(raw[off..off + 2].try_into().unwrap());
            v as f32 / 32768.0
        }
        (SampleType::Int, 24) => {
            let b0 = raw[off] as i32;
            let b1 = (raw[off + 1] as i32) << 8;
            let b2 = ((raw[off + 2] as i8) as i32) << 16;
            (b0 | b1 | b2) as f32 / 8_388_608.0
        }
        (SampleType::Int, 32) => {
            let v = i32::from_le_bytes(raw[off..off + 4].try_into().unwrap());
            if info.valid_bits == 24 {
                (v >> 8) as f32 / 8_388_608.0
            } else {
                (v as f64 / 2_147_483_648.0) as f32
            }
        }
        _ => 0.0,
    }
}

fn decode_pcm_to_mono_f32(raw: &[u8], info: FormatInfo, silent: bool, out: &mut [f32]) {
    if silent {
        out.fill(0.0);
        return;
    }
    let ch = info.channels;
    let bps = (info.bits_per_sample as usize / 8).max(1);

    for (frame_idx, dst) in out.iter_mut().enumerate() {
        let base = frame_idx * info.block_align;
        let mut sum = 0.0f32;
        for c in 0..ch {
            let off = base + c * bps;
            if off + bps > raw.len() {
                break;
            }
            let sample = decode_sample_f32(raw, off, info);
            let weight = match ch {
                1 => 1.0,
                2 => 0.5,
                4 => {
                    if c < 2 {
                        0.5
                    } else {
                        0.35
                    }
                }
                _ => match c {
                    0 | 1 => 0.5,
                    2 => 0.707,
                    3 => 0.0,
                    _ => 0.35,
                },
            };
            sum += sample * weight;
        }
        *dst = sum.clamp(-1.0, 1.0);
    }
}

#[inline]
fn encode_stereo_f32_to_pcm(stereo: &[f32], info: FormatInfo, out: &mut [u8]) {
    let ch = info.channels;
    let bps = (info.bits_per_sample as usize / 8).max(1);
    let frames = stereo.len() / 2;

    for frame_idx in 0..frames {
        let l = stereo[frame_idx * 2].clamp(-1.0, 1.0);
        let r = stereo[frame_idx * 2 + 1].clamp(-1.0, 1.0);
        let base = frame_idx * info.block_align;

        for c in 0..ch {
            let s = match (ch, c) {
                (1, _) => 0.5 * (l + r),
                (_, 0) => l,
                (_, 1) => r,
                _ => 0.0,
            };
            let off = base + c * bps;
            if off + bps > out.len() {
                break;
            }
            match (info.sample_type, info.bits_per_sample) {
                (SampleType::Float, 32) => {
                    out[off..off + 4].copy_from_slice(&s.to_le_bytes());
                }
                (SampleType::Float, 64) => {
                    out[off..off + 8].copy_from_slice(&(s as f64).to_le_bytes());
                }
                (SampleType::Int, 16) => {
                    let v = (s * 32767.0).round().clamp(-32768.0, 32767.0) as i16;
                    out[off..off + 2].copy_from_slice(&v.to_le_bytes());
                }
                (SampleType::Int, 24) => {
                    let v = (s * 8_388_607.0).round().clamp(-8_388_608.0, 8_388_607.0) as i32;
                    out[off] = (v & 0xFF) as u8;
                    out[off + 1] = ((v >> 8) & 0xFF) as u8;
                    out[off + 2] = ((v >> 16) & 0xFF) as u8;
                }
                (SampleType::Int, 32) => {
                    let v = (s as f64 * 2_147_483_647.0)
                        .round()
                        .clamp(-2_147_483_648.0, 2_147_483_647.0) as i32;
                    out[off..off + 4].copy_from_slice(&v.to_le_bytes());
                }
                _ => out[off..off + bps].fill(0),
            }
        }
    }
}
