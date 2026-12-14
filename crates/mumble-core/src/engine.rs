use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crossbeam_channel::{Receiver, Sender, unbounded};
use mumble_client_protocol::{
    ConnectConfig, ConnectError, DisconnectReason, Event, Handle, OutgoingAudio, ServerCert,
    ServerState, TextTarget, Transport, VoiceEvent, VoicePacket, VoiceTransport, connect,
    set_client_release,
};
use mumble_dsp::{
    AtomicAudioDiagnostics, AudioDiagnosticsSnapshot, FRAME_SAMPLES_10MS, FRAME_SAMPLES_20MS,
    INTERNAL_SAMPLE_RATE, MixerConfig, RxTrackTelemetry, SpatialMixer, StreamingResampler,
    TransmitMode, TxConfig, TxEncodedPacket, TxPipeline, UserRxPrefs,
};
use tokio::sync::mpsc as tokio_mpsc;

use crate::audio::{
    AudioStreamConfig, AudioStreamController, enumerate_audio_devices, start_audio_streams,
};
use crate::cert::{
    TofuCheckResult, TofuDecision, TofuPrompt, check_tofu, load_or_generate_identity,
    pinned_from_cert,
};
use crate::config::{AppConfig, AudioSettings, SavedServer, SavedUserPrefs};
use crate::model::{
    ChannelView, ChatEntry, ConnectionStatus, CoreCommand, TransportKind, UiSnapshot, UserView,
    strip_html_basic,
};

pub type UiNotifyCallback = Arc<dyn Fn() + Send + Sync>;

enum MixerMessage {
    Packet(VoicePacket),
    RemoveUser(u32),
    ClearAllTracks,
    SetServerPriority(u32, bool),
    SetUserPrefs(u32, UserRxPrefs),
    ResetUserLufs(u32),
    UpdateConfig(MixerConfig),
    SwapPlayback(Option<rtrb::Producer<f32>>),
    Shutdown,
}

#[derive(Clone)]
struct PendingConnect {
    host: String,
    port: u16,
    username: String,
    password: Option<String>,
    tokens: Vec<String>,
    once_trusted_sha256: Option<String>,
}

struct PendingTofuState {
    prompt_id: u64,
    cert: ServerCert,
    connect: PendingConnect,
}

#[inline]
fn notify_structural(version: &AtomicU64, ui_notify: &UiNotifyCallback) {
    version.fetch_add(1, Ordering::Release);
    (ui_notify)();
}

/// UI-independent headless Mumble client core:
/// manages Tokio control/voice transport, TX DSP thread, RX SpatialMixer thread, and lazy WASAPI audio.
pub struct CoreEngine {
    config_dir: PathBuf,
    config: Arc<Mutex<AppConfig>>,
    snapshot: Arc<RwLock<UiSnapshot>>,
    snapshot_version: Arc<AtomicU64>,
    diagnostics: Arc<AtomicAudioDiagnostics>,
    ptt_active: Arc<AtomicBool>,
    audio_active: Arc<AtomicBool>,
    cmd_tx: tokio_mpsc::UnboundedSender<CoreCommand>,
    mixer_tx: Sender<MixerMessage>,
    tx_thread: Option<thread::Thread>,
    ui_notify: UiNotifyCallback,
    threads: Vec<JoinHandle<()>>,
    shutdown: Arc<AtomicBool>,
}

impl CoreEngine {
    pub fn start(config_dir: PathBuf, ui_notify: UiNotifyCallback) -> Self {
        set_client_release("Mumble Lite 0.2");

        let config = AppConfig::load_from_dir(&config_dir);
        let initial_audio = config.audio.clone();

        let init_snap = UiSnapshot {
            audio_settings: initial_audio.clone(),
            chat_log: vec![ChatEntry {
                timestamp: now_hms(),
                sender: "System".to_owned(),
                text: "Mumble Lite ready. Click Connect to join a server.".to_owned(),
                is_system: true,
            }],
            ..Default::default()
        };

        let config = Arc::new(Mutex::new(config));
        let snapshot = Arc::new(RwLock::new(init_snap));
        let snapshot_version = Arc::new(AtomicU64::new(1));
        let diagnostics = Arc::new(AtomicAudioDiagnostics::new());
        let ptt_active = Arc::new(AtomicBool::new(false));
        let audio_active = Arc::new(AtomicBool::new(false));
        let shutdown = Arc::new(AtomicBool::new(false));

        let (cmd_tx, cmd_rx) = tokio_mpsc::unbounded_channel::<CoreCommand>();
        let (tx_opus_tx, tx_opus_rx) = tokio_mpsc::channel::<TxEncodedPacket>(64);
        let (mixer_tx, mixer_rx) = unbounded::<MixerMessage>();
        let (tx_cfg_tx, tx_cfg_rx) = unbounded::<(TxConfig, bool)>();
        let (tx_swap_tx, tx_swap_rx) =
            unbounded::<Option<(rtrb::Consumer<f32>, rtrb::Consumer<f32>)>>();

        let mut threads = Vec::with_capacity(3);
        let mut tx_thread: Option<thread::Thread> = None;

        // 1. TX DSP Thread (starts parked with no streams until connected/previewing)
        {
            let diag = Arc::clone(&diagnostics);
            let ptt = Arc::clone(&ptt_active);
            let shut = Arc::clone(&shutdown);
            let tx_cfg = initial_audio.to_tx_config();
            if let Ok(jh) = thread::Builder::new()
                .name("mumble-tx-dsp".to_owned())
                .spawn(move || {
                    tx_dsp_thread_main(
                        tx_swap_rx,
                        tx_cfg_rx,
                        tx_opus_tx,
                        diag,
                        ptt,
                        tx_cfg,
                        shut,
                    )
                })
            {
                tx_thread = Some(jh.thread().clone());
                threads.push(jh);
            }
        }

        // 2. RX Spatial Mixer Thread (blocks on channel when idle -> 0% CPU)
        {
            let diag = Arc::clone(&diagnostics);
            let snap = Arc::clone(&snapshot);
            let snap_ver = Arc::clone(&snapshot_version);
            let notify = Arc::clone(&ui_notify);
            let shut = Arc::clone(&shutdown);
            let mixer_cfg = MixerConfig {
                master_volume: initial_audio.master_volume,
                target_lufs: initial_audio.target_lufs,
                spatial_pan_enabled: initial_audio.spatial_pan_enabled,
                ducking_db: initial_audio.smart_ducking_db,
                self_deaf: false,
            };
            if let Ok(jh) = thread::Builder::new()
                .name("mumble-rx-mixer".to_owned())
                .spawn(move || {
                    rx_mixer_thread_main(
                        mixer_rx,
                        diag,
                        snap,
                        snap_ver,
                        notify,
                        mixer_cfg,
                        shut,
                    )
                })
            {
                threads.push(jh);
            }
        }

        // 3. Single-threaded Tokio Network & Control Loop
        {
            let cfg_dir = config_dir.clone();
            let cfg = Arc::clone(&config);
            let snap = Arc::clone(&snapshot);
            let snap_ver = Arc::clone(&snapshot_version);
            let diag = Arc::clone(&diagnostics);
            let audio_act = Arc::clone(&audio_active);
            let notify = Arc::clone(&ui_notify);
            let shut = Arc::clone(&shutdown);
            let mixer_tx_net = mixer_tx.clone();
            let tx_wake_net = tx_thread.clone();
            if let Ok(jh) = thread::Builder::new()
                .name("mumble-net".to_owned())
                .spawn(move || {
                    let rt = tokio::runtime::Builder::new_current_thread()
                        .enable_all()
                        .build()
                        .expect("failed to build Tokio runtime");

                    rt.block_on(network_control_loop(
                        cfg_dir,
                        cfg,
                        snap,
                        snap_ver,
                        diag,
                        audio_act,
                        notify,
                        cmd_rx,
                        tx_opus_rx,
                        mixer_tx_net,
                        tx_cfg_tx,
                        tx_swap_tx,
                        tx_wake_net,
                        shut,
                    ));
                })
            {
                threads.push(jh);
            }
        }

        Self {
            config_dir,
            config,
            snapshot,
            snapshot_version,
            diagnostics,
            ptt_active,
            audio_active,
            cmd_tx,
            mixer_tx,
            tx_thread,
            ui_notify,
            threads,
            shutdown,
        }
    }

    pub fn send(&self, cmd: CoreCommand) {
        let _ = self.cmd_tx.send(cmd);
    }

    pub fn snapshot(&self) -> UiSnapshot {
        let mut s = self
            .snapshot
            .read()
            .map(|g| g.clone())
            .unwrap_or_default();
        s.diagnostics = self.diagnostics.snapshot();
        s
    }

    pub fn snapshot_version(&self) -> u64 {
        self.snapshot_version.load(Ordering::Acquire)
    }

    pub fn diagnostics_snapshot(&self) -> AudioDiagnosticsSnapshot {
        self.diagnostics.snapshot()
    }

    pub fn is_audio_active(&self) -> bool {
        self.audio_active.load(Ordering::Acquire)
    }

    pub fn diagnostics(&self) -> &Arc<AtomicAudioDiagnostics> {
        &self.diagnostics
    }

    pub fn ptt_flag(&self) -> &Arc<AtomicBool> {
        &self.ptt_active
    }

    pub fn config_copy(&self) -> AppConfig {
        self.config
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub fn update_ui_settings<F: FnOnce(&mut AppConfig)>(&self, f: F) {
        if let Ok(mut cfg) = self.config.lock() {
            f(&mut cfg);
            let _ = cfg.save_to_dir(&self.config_dir);
        }
    }

    pub fn notify_ui(&self) {
        (self.ui_notify)();
    }

    pub fn shutdown(&mut self) {
        if !self.shutdown.swap(true, Ordering::AcqRel) {
            let _ = self.cmd_tx.send(CoreCommand::Shutdown);
            let _ = self.mixer_tx.send(MixerMessage::Shutdown);
            if let Some(t) = &self.tx_thread {
                t.unpark();
            }
        }
        for jh in self.threads.drain(..) {
            let _ = jh.join();
        }
    }
}

impl Drop for CoreEngine {
    fn drop(&mut self) {
        self.shutdown();
    }
}

// =========================================================================
// TX DSP Thread
// =========================================================================
#[allow(clippy::too_many_arguments)]
fn tx_dsp_thread_main(
    swap_rx: Receiver<Option<(rtrb::Consumer<f32>, rtrb::Consumer<f32>)>>,
    cfg_rx: Receiver<(TxConfig, bool)>,
    opus_tx: tokio_mpsc::Sender<TxEncodedPacket>,
    diagnostics: Arc<AtomicAudioDiagnostics>,
    ptt_active: Arc<AtomicBool>,
    mut tx_cfg: TxConfig,
    shutdown: Arc<AtomicBool>,
) {
    let mut pipeline = match TxPipeline::new(tx_cfg) {
        Ok(p) => p,
        Err(e) => {
            tracing::error!("TX pipeline init error: {e}");
            return;
        }
    };

    let mut streams: Option<(rtrb::Consumer<f32>, rtrb::Consumer<f32>)> = None;
    let mut self_muted = false;
    let mut cap_rate = diagnostics.capture_sample_rate();
    let mut ren_rate = diagnostics.render_sample_rate();
    let mut cap_resampler = StreamingResampler::new(cap_rate, INTERNAL_SAMPLE_RATE, 1, 2048);
    let mut ren_resampler = StreamingResampler::new(ren_rate, INTERNAL_SAMPLE_RATE, 1, 2048);

    let mut frame_cap = [0.0f32; FRAME_SAMPLES_10MS];
    let mut frame_ren = [0.0f32; FRAME_SAMPLES_10MS];

    while !shutdown.load(Ordering::Acquire) {
        while let Ok(next_streams) = swap_rx.try_recv() {
            streams = next_streams;
            cap_resampler.reset();
            ren_resampler.reset();
        }

        while let Ok((new_cfg, muted)) = cfg_rx.try_recv() {
            tx_cfg = new_cfg;
            self_muted = muted;
            pipeline.update_config(tx_cfg);
        }

        let Some((capture_rx, render_rx)) = streams.as_mut() else {
            // Parked until WASAPI streams start or shutdown arrives (~0% CPU offline)
            thread::park_timeout(Duration::from_millis(250));
            continue;
        };

        // Adapt dynamically if WASAPI Automatic Stream Routing changed native device sample rate
        let cur_cap_rate = diagnostics.capture_sample_rate();
        if cur_cap_rate != cap_rate && cur_cap_rate >= 8_000 {
            cap_rate = cur_cap_rate;
            cap_resampler = StreamingResampler::new(cap_rate, INTERNAL_SAMPLE_RATE, 1, 2048);
        }
        let cur_ren_rate = diagnostics.render_sample_rate();
        if cur_ren_rate != ren_rate && cur_ren_rate >= 8_000 {
            ren_rate = cur_ren_rate;
            ren_resampler = StreamingResampler::new(ren_rate, INTERNAL_SAMPLE_RATE, 1, 2048);
        }

        let ptt_down = ptt_active.load(Ordering::Relaxed);
        let ptt_idle = tx_cfg.transmit_mode == TransmitMode::PushToTalk && !ptt_down;

        // Drain loopback render reference (only resample/feed AEC3 when TX pipeline actually runs it)
        let ren_avail = render_rx.slots().min(2048);
        if ren_avail > 0
            && let Ok(chunk) = render_rx.read_chunk(ren_avail)
        {
            if tx_cfg.enable_aec3 && !self_muted && !ptt_idle {
                let (s1, s2) = chunk.as_slices();
                ren_resampler.push_interleaved(s1);
                if !s2.is_empty() {
                    ren_resampler.push_interleaved(s2);
                }
            } else {
                ren_resampler.reset();
            }
            chunk.commit_all();
        }
        while ren_resampler.pop_exact(&mut frame_ren) {
            pipeline.feed_render_10ms(&frame_ren);
        }

        // Drain capture microphone input
        let cap_avail = capture_rx.slots().min(2048);
        if cap_avail > 0
            && let Ok(chunk) = capture_rx.read_chunk(cap_avail)
        {
            let (s1, s2) = chunk.as_slices();
            cap_resampler.push_interleaved(s1);
            if !s2.is_empty() {
                cap_resampler.push_interleaved(s2);
            }
            chunk.commit_all();
        }

        let mut processed_any = false;
        while cap_resampler.pop_exact(&mut frame_cap) {
            processed_any = true;
            let ptt = ptt_active.load(Ordering::Relaxed);
            if let Some(pkt) =
                pipeline.process_capture_10ms(&frame_cap, ptt, self_muted, Some(&diagnostics))
            {
                let _ = opus_tx.try_send(pkt);
            }
        }

        if !processed_any {
            // Unparked immediately by WASAPI capture thread on incoming frames
            thread::park_timeout(Duration::from_millis(15));
        }
    }
}

// =========================================================================
// RX Spatial Mixer Thread
// =========================================================================
fn apply_mixer_message(
    msg: MixerMessage,
    mixer: &mut SpatialMixer,
    playback_tx: &mut Option<rtrb::Producer<f32>>,
    out_resampler: &mut StreamingResampler,
    telemetry_scratch: &mut Vec<RxTrackTelemetry>,
) -> bool {
    match msg {
        MixerMessage::Packet(pkt) => {
            mixer.push_voice_packet(pkt.session, pkt.seq, pkt.payload, pkt.is_last);
        }
        MixerMessage::RemoveUser(sid) => mixer.remove_user(sid),
        MixerMessage::ClearAllTracks => {
            telemetry_scratch.clear();
            mixer.collect_telemetry(telemetry_scratch);
            let sids: Vec<u32> = telemetry_scratch.iter().map(|t| t.session_id).collect();
            for sid in sids {
                mixer.remove_user(sid);
            }
        }
        MixerMessage::SetServerPriority(sid, p) => mixer.set_server_priority(sid, p),
        MixerMessage::SetUserPrefs(sid, prefs) => mixer.set_user_prefs(sid, prefs),
        MixerMessage::ResetUserLufs(sid) => mixer.reset_user_lufs(sid),
        MixerMessage::UpdateConfig(cfg) => mixer.update_config(cfg),
        MixerMessage::SwapPlayback(next) => {
            *playback_tx = next;
            out_resampler.reset();
        }
        MixerMessage::Shutdown => return false,
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn rx_mixer_thread_main(
    msg_rx: Receiver<MixerMessage>,
    diagnostics: Arc<AtomicAudioDiagnostics>,
    snapshot: Arc<RwLock<UiSnapshot>>,
    snapshot_version: Arc<AtomicU64>,
    ui_notify: UiNotifyCallback,
    initial_cfg: MixerConfig,
    shutdown: Arc<AtomicBool>,
) {
    let mut mixer = SpatialMixer::new(initial_cfg);
    let mut playback_tx: Option<rtrb::Producer<f32>> = None;
    let mut play_rate = diagnostics.playback_sample_rate();
    let mut out_resampler = StreamingResampler::new(INTERNAL_SAMPLE_RATE, play_rate, 2, 2048);

    let mut stereo_48k = [0.0f32; FRAME_SAMPLES_20MS];
    let mut out_scratch = [0.0f32; 4096];
    let mut telemetry_scratch: Vec<RxTrackTelemetry> = Vec::with_capacity(32);
    let mut tick_count: u64 = 0;

    while !shutdown.load(Ordering::Acquire) {
        if playback_tx.is_none() || !mixer.has_pending_work() {
            match msg_rx.recv_timeout(Duration::from_millis(250)) {
                Ok(msg) => {
                    if !apply_mixer_message(
                        msg,
                        &mut mixer,
                        &mut playback_tx,
                        &mut out_resampler,
                        &mut telemetry_scratch,
                    ) {
                        break;
                    }
                }
                Err(crossbeam_channel::RecvTimeoutError::Timeout) => continue,
                Err(crossbeam_channel::RecvTimeoutError::Disconnected) => break,
            }
        }

        while let Ok(msg) = msg_rx.try_recv() {
            if !apply_mixer_message(
                msg,
                &mut mixer,
                &mut playback_tx,
                &mut out_resampler,
                &mut telemetry_scratch,
            ) {
                return;
            }
        }

        let cur_play_rate = diagnostics.playback_sample_rate();
        if cur_play_rate != play_rate && cur_play_rate >= 8_000 {
            play_rate = cur_play_rate;
            out_resampler = StreamingResampler::new(INTERNAL_SAMPLE_RATE, play_rate, 2, 2048);
        }

        let Some(play_tx) = playback_tx.as_mut() else {
            continue;
        };
        if !mixer.has_pending_work() {
            continue;
        }

        // Keep ~35 ms target fill in playback rtrb
        let target_buffer_samples = ((play_rate as usize * 35) / 1000) * 2;
        let current_queued = play_tx.buffer().capacity().saturating_sub(play_tx.slots());

        if current_queued < target_buffer_samples {
            mixer.mix_10ms(&mut stereo_48k);
            diagnostics.observe_output_stereo(&stereo_48k);

            out_resampler.push_interleaved(&stereo_48k);
            let popped = out_resampler.pop_available(&mut out_scratch);
            if popped > 0 {
                let writable = popped.min(play_tx.slots());
                let aligned = (writable / 2) * 2;
                if aligned > 0
                    && let Ok(mut chunk) = play_tx.write_chunk(aligned)
                {
                    let (s1, s2) = chunk.as_mut_slices();
                    let n1 = s1.len();
                    s1.copy_from_slice(&out_scratch[..n1]);
                    if !s2.is_empty() {
                        s2.copy_from_slice(&out_scratch[n1..aligned]);
                    }
                    chunk.commit_all();
                }
            }

            tick_count = tick_count.wrapping_add(1);
            if tick_count.is_multiple_of(5) || !mixer.has_pending_work() {
                mixer.collect_telemetry(&mut telemetry_scratch);
                let mut changed = false;
                if let Ok(mut snap) = snapshot.write() {
                    for u in snap.users.values_mut() {
                        if let Some(t) =
                            telemetry_scratch.iter().find(|t| t.session_id == u.session)
                        {
                            if u.is_speaking != t.is_speaking
                                || (u.lufs_gain_db - t.lufs_gain_db).abs() > 0.2
                                || u.ns_suspended != t.ns_suspended
                            {
                                changed = true;
                            }
                            u.is_speaking = t.is_speaking;
                            u.rms_db = t.rms_db;
                            u.lufs_gain_db = t.lufs_gain_db;
                            u.lufs_frozen = t.lufs_frozen;
                            u.ns_suspended = t.ns_suspended;
                        } else if u.is_speaking {
                            u.is_speaking = false;
                            u.rms_db = -96.0;
                            changed = true;
                        }
                    }
                }
                if changed {
                    notify_structural(&snapshot_version, &ui_notify);
                }
            }
        } else {
            thread::sleep(Duration::from_millis(5));
        }
    }
}

// =========================================================================
// Tokio Network & Control Loop
// =========================================================================
struct ActiveSession {
    handle: Handle,
    voice: Option<VoiceTransport>,
}

#[allow(clippy::too_many_arguments)]
fn sync_audio_streams(
    want_audio: bool,
    force_restart: bool,
    stream_ctrl: &mut Option<AudioStreamController>,
    audio: &AudioSettings,
    diagnostics: &Arc<AtomicAudioDiagnostics>,
    audio_active: &Arc<AtomicBool>,
    tx_swap_tx: &Sender<Option<(rtrb::Consumer<f32>, rtrb::Consumer<f32>)>>,
    tx_wake: &Option<thread::Thread>,
    mixer_tx: &Sender<MixerMessage>,
    snapshot_version: &Arc<AtomicU64>,
    ui_notify: &UiNotifyCallback,
) {
    if want_audio && (stream_ctrl.is_none() || force_restart) {
        if let Some(mut old) = stream_ctrl.take() {
            let _ = tx_swap_tx.send(None);
            if let Some(t) = tx_wake {
                t.unpark();
            }
            let _ = mixer_tx.send(MixerMessage::SwapPlayback(None));
            old.shutdown_and_join();
        }
        let (new_ctrl, new_ch) = start_audio_streams(
            AudioStreamConfig {
                input_device_id: audio.input_device_id.clone(),
                output_device_id: audio.output_device_id.clone(),
                loopback_enabled: audio.enable_aec3 && audio.loopback_aec_enabled,
                tx_wake: tx_wake.clone(),
            },
            Arc::clone(diagnostics),
        );
        let _ = tx_swap_tx.send(Some((new_ch.capture_rx, new_ch.render_rx)));
        if let Some(t) = tx_wake {
            t.unpark();
        }
        let _ = mixer_tx.send(MixerMessage::SwapPlayback(Some(new_ch.playback_tx)));
        *stream_ctrl = Some(new_ctrl);
        if !audio_active.swap(true, Ordering::AcqRel) {
            notify_structural(snapshot_version, ui_notify);
        }
    } else if !want_audio && stream_ctrl.is_some() {
        let _ = tx_swap_tx.send(None);
        if let Some(t) = tx_wake {
            t.unpark();
        }
        let _ = mixer_tx.send(MixerMessage::SwapPlayback(None));
        if let Some(mut old) = stream_ctrl.take() {
            old.shutdown_and_join();
        }
        diagnostics.reset_silent_monitor();
        diagnostics.set_tx_state(0.0, false, false, false);
        audio_active.store(false, Ordering::Release);
        notify_structural(snapshot_version, ui_notify);
    }
}

#[allow(clippy::too_many_arguments)]
async fn network_control_loop(
    config_dir: PathBuf,
    config: Arc<Mutex<AppConfig>>,
    snapshot: Arc<RwLock<UiSnapshot>>,
    snapshot_version: Arc<AtomicU64>,
    diagnostics: Arc<AtomicAudioDiagnostics>,
    audio_active: Arc<AtomicBool>,
    ui_notify: UiNotifyCallback,
    mut cmd_rx: tokio_mpsc::UnboundedReceiver<CoreCommand>,
    mut tx_opus_rx: tokio_mpsc::Receiver<TxEncodedPacket>,
    mixer_tx: Sender<MixerMessage>,
    tx_cfg_tx: Sender<(TxConfig, bool)>,
    tx_swap_tx: Sender<Option<(rtrb::Consumer<f32>, rtrb::Consumer<f32>)>>,
    tx_wake: Option<thread::Thread>,
    shutdown: Arc<AtomicBool>,
) {
    let mut active: Option<ActiveSession> = None;
    let mut proto_events: Option<tokio_mpsc::UnboundedReceiver<Event>> = None;
    let mut voice_events: Option<tokio_mpsc::UnboundedReceiver<VoiceEvent>> = None;
    let mut pending_tofu: Option<PendingTofuState> = None;
    let mut next_prompt_id: u64 = 1;
    let mut self_muted = false;
    let mut self_deaf = false;
    let mut audio_preview = false;
    let mut stream_ctrl: Option<AudioStreamController> = None;

    let mut stats_interval = tokio::time::interval(Duration::from_millis(1000));
    stats_interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

    // Enumerate WASAPI/audio devices off the caller/UI thread so startup never touches GUI COM STA.
    let init_devs = enumerate_audio_devices();
    if let Ok(mut s) = snapshot.write() {
        s.devices = init_devs;
    }
    notify_structural(&snapshot_version, &ui_notify);

    loop {
        if shutdown.load(Ordering::Acquire) {
            break;
        }

        tokio::select! {
            maybe_cmd = cmd_rx.recv() => {
                let Some(cmd) = maybe_cmd else { break };
                match cmd {
                    CoreCommand::Shutdown => {
                        if let Some(sess) = active.take() {
                            sess.handle.disconnect();
                        }
                        break;
                    }
                    CoreCommand::Connect { host, port, username, password, tokens } => {
                        if let Some(sess) = active.take() {
                            sess.handle.disconnect();
                        }
                        proto_events = None;
                        voice_events = None;
                        let _ = mixer_tx.send(MixerMessage::ClearAllTracks);

                        let audio_cfg = {
                            let mut cfg = config.lock().unwrap_or_else(|e| e.into_inner());
                            cfg.last_host = host.clone();
                            cfg.last_port = port;
                            cfg.last_username = username.clone();
                            if !cfg.servers.iter().any(|s| s.host == host && s.port == port) {
                                cfg.servers.insert(0, SavedServer {
                                    name: format!("{host}:{port}"),
                                    host: host.clone(),
                                    port,
                                    username: username.clone(),
                                    password: password.clone(),
                                    tokens: tokens.clone(),
                                });
                                cfg.servers.truncate(16);
                            }
                            let _ = cfg.save_to_dir(&config_dir);
                            cfg.audio.clone()
                        };

                        sync_audio_streams(
                            true,
                            false,
                            &mut stream_ctrl,
                            &audio_cfg,
                            &diagnostics,
                            &audio_active,
                            &tx_swap_tx,
                            &tx_wake,
                            &mixer_tx,
                            &snapshot_version,
                            &ui_notify,
                        );

                        let req = PendingConnect {
                            host,
                            port,
                            username,
                            password,
                            tokens,
                            once_trusted_sha256: None,
                        };
                        attempt_connect(
                            req,
                            &config_dir,
                            &config,
                            &snapshot,
                            &snapshot_version,
                            &ui_notify,
                            &mixer_tx,
                            &mut active,
                            &mut proto_events,
                            &mut voice_events,
                            &mut pending_tofu,
                            &mut next_prompt_id,
                            self_muted,
                            self_deaf,
                        ).await;

                        sync_audio_streams(
                            active.is_some() || audio_preview,
                            false,
                            &mut stream_ctrl,
                            &audio_cfg,
                            &diagnostics,
                            &audio_active,
                            &tx_swap_tx,
                            &tx_wake,
                            &mixer_tx,
                            &snapshot_version,
                            &ui_notify,
                        );
                    }
                    CoreCommand::Disconnect => {
                        if let Some(sess) = active.take() {
                            sess.handle.disconnect();
                        }
                        proto_events = None;
                        voice_events = None;
                        let _ = mixer_tx.send(MixerMessage::ClearAllTracks);
                        if let Ok(mut s) = snapshot.write() {
                            s.status = ConnectionStatus::Disconnected;
                            s.own_session = None;
                            s.own_channel_id = None;
                            s.transport = TransportKind::None;
                            s.udp_rtt_ms = None;
                            s.channels.clear();
                            s.users.clear();
                        }
                        let audio_cfg = config.lock().unwrap_or_else(|e| e.into_inner()).audio.clone();
                        sync_audio_streams(
                            audio_preview,
                            false,
                            &mut stream_ctrl,
                            &audio_cfg,
                            &diagnostics,
                            &audio_active,
                            &tx_swap_tx,
                            &tx_wake,
                            &mixer_tx,
                            &snapshot_version,
                            &ui_notify,
                        );
                        push_system_log(&snapshot, "Disconnected.");
                        notify_structural(&snapshot_version, &ui_notify);
                    }
                    CoreCommand::JoinChannel(channel_id) => {
                        if let Some(sess) = &active {
                            let _ = sess.handle.join_channel(channel_id);
                        }
                    }
                    CoreCommand::SendText { channel_id, message } => {
                        let trimmed = message.trim();
                        if !trimmed.is_empty()
                            && let Some(sess) = &active {
                                let target_ch = channel_id.unwrap_or_else(|| {
                                    snapshot.read().ok().and_then(|s| s.own_channel_id).unwrap_or(0)
                                });
                                if sess.handle.send_text(&TextTarget::channel(target_ch), trimmed).is_ok() {
                                    let own_name = config
                                        .lock()
                                        .unwrap_or_else(|e| e.into_inner())
                                        .last_username
                                        .clone();
                                    if let Ok(mut s) = snapshot.write() {
                                        s.chat_log.push(ChatEntry {
                                            timestamp: now_hms(),
                                            sender: own_name,
                                            text: trimmed.to_owned(),
                                            is_system: false,
                                        });
                                        if s.chat_log.len() > 200 {
                                            s.chat_log.remove(0);
                                        }
                                    }
                                    notify_structural(&snapshot_version, &ui_notify);
                                }
                            }
                    }
                    CoreCommand::SetSelfMute(mute) => {
                        self_muted = mute;
                        if !mute && self_deaf {
                            self_deaf = false;
                            if let Some(sess) = &active {
                                let _ = sess.handle.set_self_deaf(false);
                            }
                        }
                        if let Some(sess) = &active {
                            let _ = sess.handle.set_self_mute(self_muted);
                        }
                        let audio_cfg = config.lock().unwrap_or_else(|e| e.into_inner()).audio.clone();
                        let _ = tx_cfg_tx.send((audio_cfg.to_tx_config(), self_muted));
                        if let Some(t) = &tx_wake {
                            t.unpark();
                        }
                        let _ = mixer_tx.send(MixerMessage::UpdateConfig(mixer_cfg_from(&audio_cfg, self_deaf)));
                        if let Ok(mut s) = snapshot.write() {
                            s.self_mute = self_muted;
                            s.self_deaf = self_deaf;
                        }
                        notify_structural(&snapshot_version, &ui_notify);
                    }
                    CoreCommand::SetSelfDeaf(deaf) => {
                        self_deaf = deaf;
                        if deaf {
                            self_muted = true;
                        }
                        if let Some(sess) = &active {
                            let _ = sess.handle.set_self_deaf(self_deaf);
                            let _ = sess.handle.set_self_mute(self_muted);
                        }
                        let audio_cfg = config.lock().unwrap_or_else(|e| e.into_inner()).audio.clone();
                        let _ = tx_cfg_tx.send((audio_cfg.to_tx_config(), self_muted));
                        if let Some(t) = &tx_wake {
                            t.unpark();
                        }
                        let _ = mixer_tx.send(MixerMessage::UpdateConfig(mixer_cfg_from(&audio_cfg, self_deaf)));
                        if let Ok(mut s) = snapshot.write() {
                            s.self_mute = self_muted;
                            s.self_deaf = self_deaf;
                        }
                        notify_structural(&snapshot_version, &ui_notify);
                    }
                    CoreCommand::SetUserVolume { session, volume } => {
                        update_user_pref(session, &config_dir, &config, &snapshot, &mixer_tx, |p| {
                            p.volume = volume.clamp(0.0, 2.5);
                        });
                        notify_structural(&snapshot_version, &ui_notify);
                    }
                    CoreCommand::SetUserLocalMute { session, muted } => {
                        update_user_pref(session, &config_dir, &config, &snapshot, &mixer_tx, |p| {
                            p.local_mute = muted;
                        });
                        notify_structural(&snapshot_version, &ui_notify);
                    }
                    CoreCommand::SetUserLocalPriority { session, priority } => {
                        update_user_pref(session, &config_dir, &config, &snapshot, &mixer_tx, |p| {
                            p.local_priority = priority;
                        });
                        notify_structural(&snapshot_version, &ui_notify);
                    }
                    CoreCommand::SetUserNsMode { session, mode } => {
                        update_user_pref(session, &config_dir, &config, &snapshot, &mixer_tx, |p| {
                            p.ns_mode = mode;
                        });
                        notify_structural(&snapshot_version, &ui_notify);
                    }
                    CoreCommand::SetUserGatedLufs { session, enabled } => {
                        update_user_pref(session, &config_dir, &config, &snapshot, &mixer_tx, |p| {
                            p.gated_lufs_enabled = enabled;
                        });
                        notify_structural(&snapshot_version, &ui_notify);
                    }
                    CoreCommand::ResetUserLufs { session } => {
                        let _ = mixer_tx.send(MixerMessage::ResetUserLufs(session));
                    }
                    CoreCommand::UpdateAudioSettings(new_audio) => {
                        let old_audio = config.lock().unwrap_or_else(|e| e.into_inner()).audio.clone();
                        let need_stream_restart = old_audio.input_device_id != new_audio.input_device_id
                            || old_audio.output_device_id != new_audio.output_device_id
                            || old_audio.enable_aec3 != new_audio.enable_aec3
                            || old_audio.loopback_aec_enabled != new_audio.loopback_aec_enabled;

                        {
                            let mut cfg = config.lock().unwrap_or_else(|e| e.into_inner());
                            cfg.audio = new_audio.clone();
                            let _ = cfg.save_to_dir(&config_dir);
                        }
                        let _ = tx_cfg_tx.send((new_audio.to_tx_config(), self_muted));
                        if let Some(t) = &tx_wake {
                            t.unpark();
                        }
                        let _ = mixer_tx.send(MixerMessage::UpdateConfig(mixer_cfg_from(&new_audio, self_deaf)));

                        let want_audio = active.is_some() || audio_preview;
                        if stream_ctrl.is_some() && need_stream_restart {
                            sync_audio_streams(
                                want_audio,
                                true,
                                &mut stream_ctrl,
                                &new_audio,
                                &diagnostics,
                                &audio_active,
                                &tx_swap_tx,
                                &tx_wake,
                                &mixer_tx,
                                &snapshot_version,
                                &ui_notify,
                            );
                        }

                        if let Ok(mut s) = snapshot.write() {
                            s.audio_settings = new_audio;
                        }
                        notify_structural(&snapshot_version, &ui_notify);
                    }
                    CoreCommand::SetAudioPreview(preview) => {
                        audio_preview = preview;
                        let audio_cfg = config.lock().unwrap_or_else(|e| e.into_inner()).audio.clone();
                        sync_audio_streams(
                            active.is_some() || audio_preview,
                            false,
                            &mut stream_ctrl,
                            &audio_cfg,
                            &diagnostics,
                            &audio_active,
                            &tx_swap_tx,
                            &tx_wake,
                            &mixer_tx,
                            &snapshot_version,
                            &ui_notify,
                        );
                    }
                    CoreCommand::RefreshDevices => {
                        let devs = enumerate_audio_devices();
                        if let Ok(mut s) = snapshot.write() {
                            s.devices = devs;
                        }
                        notify_structural(&snapshot_version, &ui_notify);
                    }
                    CoreCommand::RespondTofu { prompt_id, decision } => {
                        if let Some(pending) = pending_tofu.take()
                            && pending.prompt_id == prompt_id {
                                if let Ok(mut s) = snapshot.write() {
                                    s.pending_tofu = None;
                                }
                                let audio_cfg = config.lock().unwrap_or_else(|e| e.into_inner()).audio.clone();
                                match decision {
                                    TofuDecision::Reject => {
                                        if let Ok(mut s) = snapshot.write() {
                                            s.status = ConnectionStatus::Disconnected;
                                        }
                                        push_system_log(&snapshot, "Certificate rejected by user.");
                                        notify_structural(&snapshot_version, &ui_notify);
                                    }
                                    TofuDecision::TrustAndPin => {
                                        {
                                            let mut cfg = config.lock().unwrap_or_else(|e| e.into_inner());
                                            let key = AppConfig::cert_key(&pending.connect.host, pending.connect.port);
                                            cfg.known_certs.insert(key, pinned_from_cert(&pending.cert));
                                            let _ = cfg.save_to_dir(&config_dir);
                                        }
                                        sync_audio_streams(
                                            true,
                                            false,
                                            &mut stream_ctrl,
                                            &audio_cfg,
                                            &diagnostics,
                                            &audio_active,
                                            &tx_swap_tx,
                                            &tx_wake,
                                            &mixer_tx,
                                            &snapshot_version,
                                            &ui_notify,
                                        );
                                        attempt_connect(
                                            pending.connect,
                                            &config_dir,
                                            &config,
                                            &snapshot,
                                            &snapshot_version,
                                            &ui_notify,
                                            &mixer_tx,
                                            &mut active,
                                            &mut proto_events,
                                            &mut voice_events,
                                            &mut pending_tofu,
                                            &mut next_prompt_id,
                                            self_muted,
                                            self_deaf,
                                        ).await;
                                        sync_audio_streams(
                                            active.is_some() || audio_preview,
                                            false,
                                            &mut stream_ctrl,
                                            &audio_cfg,
                                            &diagnostics,
                                            &audio_active,
                                            &tx_swap_tx,
                                            &tx_wake,
                                            &mixer_tx,
                                            &snapshot_version,
                                            &ui_notify,
                                        );
                                    }
                                    TofuDecision::TrustOnce => {
                                        let mut req = pending.connect;
                                        req.once_trusted_sha256 = Some(pending.cert.sha256_hex.clone());
                                        sync_audio_streams(
                                            true,
                                            false,
                                            &mut stream_ctrl,
                                            &audio_cfg,
                                            &diagnostics,
                                            &audio_active,
                                            &tx_swap_tx,
                                            &tx_wake,
                                            &mixer_tx,
                                            &snapshot_version,
                                            &ui_notify,
                                        );
                                        attempt_connect(
                                            req,
                                            &config_dir,
                                            &config,
                                            &snapshot,
                                            &snapshot_version,
                                            &ui_notify,
                                            &mixer_tx,
                                            &mut active,
                                            &mut proto_events,
                                            &mut voice_events,
                                            &mut pending_tofu,
                                            &mut next_prompt_id,
                                            self_muted,
                                            self_deaf,
                                        ).await;
                                        sync_audio_streams(
                                            active.is_some() || audio_preview,
                                            false,
                                            &mut stream_ctrl,
                                            &audio_cfg,
                                            &diagnostics,
                                            &audio_active,
                                            &tx_swap_tx,
                                            &tx_wake,
                                            &mixer_tx,
                                            &snapshot_version,
                                            &ui_notify,
                                        );
                                    }
                                }
                            }
                    }
                }
            }

            maybe_ev = recv_opt(&mut proto_events) => {
                match maybe_ev {
                    Some(ev) => {
                        let was_active = active.is_some();
                        handle_protocol_event(
                            ev,
                            &mut active,
                            &mut proto_events,
                            &mut voice_events,
                            &config,
                            &snapshot,
                            &snapshot_version,
                            &mixer_tx,
                            &ui_notify,
                        );
                        if was_active && active.is_none() {
                            let audio_cfg = config.lock().unwrap_or_else(|e| e.into_inner()).audio.clone();
                            sync_audio_streams(
                                audio_preview,
                                false,
                                &mut stream_ctrl,
                                &audio_cfg,
                                &diagnostics,
                                &audio_active,
                                &tx_swap_tx,
                                &tx_wake,
                                &mixer_tx,
                                &snapshot_version,
                                &ui_notify,
                            );
                        }
                    }
                    None => {
                        proto_events = None;
                    }
                }
            }

            maybe_vev = recv_opt(&mut voice_events) => {
                match maybe_vev {
                    Some(VoiceEvent::Packet(pkt)) => {
                        let _ = mixer_tx.send(MixerMessage::Packet(pkt));
                    }
                    Some(VoiceEvent::TransportChanged(tr)) => {
                        if let Ok(mut s) = snapshot.write() {
                            s.transport = map_transport(tr);
                        }
                        notify_structural(&snapshot_version, &ui_notify);
                    }
                    None => {
                        voice_events = None;
                    }
                }
            }

            Some(first_pkt) = tx_opus_rx.recv() => {
                if let Some(sess) = &active && let Some(vt) = &sess.voice {
                    vt.send_audio(OutgoingAudio::new(first_pkt.payload, first_pkt.frames_10ms, first_pkt.is_last));
                    while let Ok(pkt) = tx_opus_rx.try_recv() {
                        vt.send_audio(OutgoingAudio::new(pkt.payload, pkt.frames_10ms, pkt.is_last));
                    }
                }
            }

            _ = tick_if_active(&mut stats_interval, active.is_some()) => {
                if let Some(sess) = &active
                    && let Some(vt) = &sess.voice {
                        let st = vt.stats();
                        let tr = map_transport(st.transport);
                        let rtt = st.rtt.map(|d| d.as_millis() as u32);
                        let loss = st.loss * 100.0;
                        let mut changed = false;
                        if let Ok(mut s) = snapshot.write()
                            && (s.transport != tr || s.udp_rtt_ms != rtt || (s.packet_loss_pct - loss).abs() > 0.2) {
                                s.transport = tr;
                                s.udp_rtt_ms = rtt;
                                s.packet_loss_pct = loss;
                                changed = true;
                            }
                        if changed {
                            notify_structural(&snapshot_version, &ui_notify);
                        }
                    }
            }
        }
    }

    if let Some(mut ctrl) = stream_ctrl.take() {
        let _ = tx_swap_tx.send(None);
        if let Some(t) = &tx_wake {
            t.unpark();
        }
        let _ = mixer_tx.send(MixerMessage::SwapPlayback(None));
        ctrl.shutdown_and_join();
    }
    audio_active.store(false, Ordering::Release);
}

async fn recv_opt<T>(rx: &mut Option<tokio_mpsc::UnboundedReceiver<T>>) -> Option<T> {
    match rx {
        Some(r) => r.recv().await,
        None => std::future::pending().await,
    }
}

async fn tick_if_active(interval: &mut tokio::time::Interval, active: bool) -> tokio::time::Instant {
    if active {
        interval.tick().await
    } else {
        std::future::pending().await
    }
}

#[allow(clippy::too_many_arguments)]
async fn attempt_connect(
    req: PendingConnect,
    config_dir: &Path,
    config: &Arc<Mutex<AppConfig>>,
    snapshot: &Arc<RwLock<UiSnapshot>>,
    snapshot_version: &Arc<AtomicU64>,
    ui_notify: &UiNotifyCallback,
    mixer_tx: &Sender<MixerMessage>,
    active: &mut Option<ActiveSession>,
    proto_events: &mut Option<tokio_mpsc::UnboundedReceiver<Event>>,
    voice_events: &mut Option<tokio_mpsc::UnboundedReceiver<VoiceEvent>>,
    pending_tofu: &mut Option<PendingTofuState>,
    next_prompt_id: &mut u64,
    self_muted: bool,
    self_deaf: bool,
) {
    if let Ok(mut s) = snapshot.write() {
        s.status = ConnectionStatus::Connecting {
            host: req.host.clone(),
            port: req.port,
        };
        s.pending_tofu = None;
    }
    push_system_log(snapshot, &format!("Connecting to {}:{}...", req.host, req.port));
    notify_structural(snapshot_version, ui_notify);

    let identity = load_or_generate_identity(config_dir);
    let cfg_clone = config.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let host_c = req.host.clone();
    let port_c = req.port;
    let once_hash = req.once_trusted_sha256.clone();

    let verify_cert = Arc::new(move |cert: &ServerCert| -> bool {
        if once_hash.as_deref() == Some(cert.sha256_hex.as_str()) {
            return true;
        }
        matches!(
            check_tofu(&cfg_clone, 0, &host_c, port_c, cert),
            TofuCheckResult::Trusted
        )
    });

    let connect_cfg = ConnectConfig {
        host: req.host.clone(),
        port: req.port,
        username: req.username.clone(),
        password: req.password.clone(),
        tokens: req.tokens.clone(),
        identity,
        verify_cert,
        login_timeout: Duration::from_secs(15),
    };

    match connect(connect_cfg).await {
        Ok(conn) => {
            let handle = conn.handle;
            let state = handle.state();
            sync_server_state(&state, config, snapshot, mixer_tx);

            let server_name = state
                .channels
                .get(&0)
                .map(|c| c.name.clone())
                .filter(|n| !n.is_empty())
                .unwrap_or_else(|| format!("{}:{}", req.host, req.port));

            if let Some(welcome) = &state.server.welcome_text {
                let clean = strip_html_basic(welcome);
                if !clean.is_empty() {
                    push_system_log(snapshot, &clean);
                }
            }

            if self_deaf {
                let _ = handle.set_self_deaf(true);
            }
            if self_muted {
                let _ = handle.set_self_mute(true);
            }

            let voice = match resolve_socket_addr(&req.host, req.port).await {
                Ok(addr) => match VoiceTransport::start(handle.clone(), addr).await {
                    Ok((vt, vev)) => {
                        *voice_events = Some(vev);
                        Some(vt)
                    }
                    Err(e) => {
                        tracing::warn!("VoiceTransport start failed: {e}");
                        None
                    }
                },
                Err(e) => {
                    tracing::warn!("UDP lookup failed: {e}");
                    None
                }
            };

            if let Ok(mut s) = snapshot.write() {
                s.status = ConnectionStatus::Connected {
                    host: req.host.clone(),
                    port: req.port,
                    server_name,
                };
                s.transport = voice
                    .as_ref()
                    .map(|v| map_transport(v.transport()))
                    .unwrap_or(TransportKind::None);
            }

            *proto_events = Some(conn.events);
            *active = Some(ActiveSession { handle, voice });
            notify_structural(snapshot_version, ui_notify);
        }
        Err(ConnectError::CertificateRejected(cert)) => {
            let pid = *next_prompt_id;
            *next_prompt_id += 1;

            let cfg_snap = config.lock().unwrap_or_else(|e| e.into_inner()).clone();
            let prompt = match check_tofu(&cfg_snap, pid, &req.host, req.port, &cert) {
                TofuCheckResult::NeedsPrompt(p) => *p,
                TofuCheckResult::Trusted => TofuPrompt {
                    id: pid,
                    host: req.host.clone(),
                    port: req.port,
                    sha256_hex: cert.sha256_hex.clone(),
                    sha1_hex: cert.sha1_hex.clone(),
                    issuer: cert.issuer.clone().unwrap_or_default(),
                    valid_from: cert.valid_from.clone().unwrap_or_default(),
                    valid_until: cert.valid_until.clone().unwrap_or_default(),
                    reason: crate::cert::TofuReason::FirstConnect,
                },
            };

            *pending_tofu = Some(PendingTofuState {
                prompt_id: pid,
                cert: *cert,
                connect: req,
            });
            if let Ok(mut s) = snapshot.write() {
                s.status = ConnectionStatus::Disconnected;
                s.pending_tofu = Some(prompt);
            }
            push_system_log(snapshot, "Certificate verification required.");
            notify_structural(snapshot_version, ui_notify);
        }
        Err(err) => {
            let msg = err.to_string();
            if let Ok(mut s) = snapshot.write() {
                s.status = ConnectionStatus::Error(msg.clone());
            }
            push_system_log(snapshot, &format!("Connect failed: {msg}"));
            notify_structural(snapshot_version, ui_notify);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_protocol_event(
    ev: Event,
    active: &mut Option<ActiveSession>,
    proto_events: &mut Option<tokio_mpsc::UnboundedReceiver<Event>>,
    voice_events: &mut Option<tokio_mpsc::UnboundedReceiver<VoiceEvent>>,
    config: &Arc<Mutex<AppConfig>>,
    snapshot: &Arc<RwLock<UiSnapshot>>,
    snapshot_version: &Arc<AtomicU64>,
    mixer_tx: &Sender<MixerMessage>,
    ui_notify: &UiNotifyCallback,
) {
    match ev {
        Event::ChannelUpdated(_) | Event::ChannelRemoved(_) => {
            if let Some(sess) = active {
                let state = sess.handle.state();
                sync_server_state(&state, config, snapshot, mixer_tx);
                notify_structural(snapshot_version, ui_notify);
            }
        }
        Event::UserUpdated(change) => {
            if let Some(sess) = active {
                let state = sess.handle.state();
                sync_server_state(&state, config, snapshot, mixer_tx);
                let _ = mixer_tx.send(MixerMessage::SetServerPriority(
                    change.user.session,
                    change.user.priority_speaker,
                ));
                notify_structural(snapshot_version, ui_notify);
            }
        }
        Event::UserRemoved { user, reason, .. } => {
            let _ = mixer_tx.send(MixerMessage::RemoveUser(user.session));
            if let Some(sess) = active {
                let state = sess.handle.state();
                sync_server_state(&state, config, snapshot, mixer_tx);
            }
            if let Some(r) = reason {
                push_system_log(snapshot, &format!("{} left: {r}", user.name));
            }
            notify_structural(snapshot_version, ui_notify);
        }
        Event::TextMessage(tm) => {
            let sender = tm
                .sender
                .as_ref()
                .map(|u| u.name.clone())
                .unwrap_or_else(|| "Server".to_owned());
            let text = strip_html_basic(&tm.message);
            if !text.is_empty() {
                if let Ok(mut s) = snapshot.write() {
                    s.chat_log.push(ChatEntry {
                        timestamp: now_hms(),
                        sender,
                        text,
                        is_system: tm.actor.is_none(),
                    });
                    if s.chat_log.len() > 200 {
                        s.chat_log.remove(0);
                    }
                }
                notify_structural(snapshot_version, ui_notify);
            }
        }
        Event::PermissionDenied(pd) => {
            push_system_log(snapshot, &format!("Permission denied: {pd:?}"));
            notify_structural(snapshot_version, ui_notify);
        }
        Event::CryptSetup(setup) => {
            if let Some(sess) = active
                && let Some(vt) = &sess.voice {
                    vt.on_crypt_setup(setup);
                }
        }
        Event::UdpTunnel(bytes) => {
            if let Some(sess) = active
                && let Some(vt) = &sess.voice {
                    vt.on_tunnel(bytes);
                }
        }
        Event::Disconnected(reason) => {
            let msg = match reason {
                DisconnectReason::Requested => "Disconnected.".to_owned(),
                DisconnectReason::Closed => "Server closed connection.".to_owned(),
                DisconnectReason::Timeout => "Connection timed out.".to_owned(),
                DisconnectReason::Kicked { reason, ban, .. } => {
                    format!(
                        "{}: {}",
                        if ban { "Banned" } else { "Kicked" },
                        reason.unwrap_or_default()
                    )
                }
                DisconnectReason::Error(e) => format!("Connection error: {e}"),
            };
            *active = None;
            *proto_events = None;
            *voice_events = None;
            let _ = mixer_tx.send(MixerMessage::ClearAllTracks);
            if let Ok(mut s) = snapshot.write() {
                s.status = ConnectionStatus::Disconnected;
                s.own_session = None;
                s.own_channel_id = None;
                s.transport = TransportKind::None;
                s.udp_rtt_ms = None;
                s.channels.clear();
                s.users.clear();
            }
            push_system_log(snapshot, &msg);
            notify_structural(snapshot_version, ui_notify);
        }
        _ => {}
    }
}

fn sync_server_state(
    state: &ServerState,
    config: &Arc<Mutex<AppConfig>>,
    snapshot: &Arc<RwLock<UiSnapshot>>,
    mixer_tx: &Sender<MixerMessage>,
) {
    let cfg_guard = config.lock().unwrap_or_else(|e| e.into_inner());

    let mut channels = BTreeMap::new();
    for (&cid, ch) in &state.channels {
        let user_count = state.users.values().filter(|u| u.channel_id == cid).count();
        channels.insert(
            cid,
            ChannelView {
                id: cid,
                parent: ch.parent,
                name: ch.name.clone(),
                position: ch.position,
                temporary: ch.temporary,
                user_count,
            },
        );
    }

    let mut users = BTreeMap::new();
    let old_users = snapshot
        .read()
        .map(|s| s.users.clone())
        .unwrap_or_default();

    for (&sid, u) in &state.users {
        let pref_key = pref_key_for(u.cert_hash.as_deref(), &u.name);
        let prefs = cfg_guard
            .per_user_prefs
            .get(&pref_key)
            .map(|saved| UserRxPrefs {
                volume: saved.volume,
                local_mute: saved.local_mute,
                local_priority: saved.local_priority,
                ns_mode: saved.ns_mode.into(),
                gated_lufs_enabled: saved.gated_lufs_enabled,
            })
            .unwrap_or_default();

        let _ = mixer_tx.send(MixerMessage::SetServerPriority(sid, u.priority_speaker));
        let _ = mixer_tx.send(MixerMessage::SetUserPrefs(sid, prefs));

        let prev = old_users.get(&sid);
        users.insert(
            sid,
            UserView {
                session: sid,
                name: u.name.clone(),
                channel_id: u.channel_id,
                is_self: state.session == Some(sid),
                self_mute: u.self_mute,
                self_deaf: u.self_deaf,
                server_mute: u.mute,
                server_deaf: u.deaf,
                suppressed: u.suppress,
                server_priority: u.priority_speaker,
                recording: u.recording,
                cert_hash: u.cert_hash.clone(),
                is_speaking: prev.is_some_and(|p| p.is_speaking),
                rms_db: prev.map_or(-96.0, |p| p.rms_db),
                lufs_gain_db: prev.map_or(0.0, |p| p.lufs_gain_db),
                lufs_frozen: prev.is_none_or(|p| p.lufs_frozen),
                ns_suspended: prev.is_none_or(|p| p.ns_suspended),
                prefs,
            },
        );
    }

    drop(cfg_guard);

    if let Ok(mut s) = snapshot.write() {
        s.own_session = state.session;
        s.own_channel_id = state.own_user().map(|u| u.channel_id);
        s.channels = channels;
        s.users = users;
    }
}

fn update_user_pref<F: FnOnce(&mut UserRxPrefs)>(
    session: u32,
    config_dir: &Path,
    config: &Arc<Mutex<AppConfig>>,
    snapshot: &Arc<RwLock<UiSnapshot>>,
    mixer_tx: &Sender<MixerMessage>,
    mutate: F,
) {
    let mut updated_prefs = None;
    let mut pref_key = None;

    if let Ok(mut s) = snapshot.write()
        && let Some(u) = s.users.get_mut(&session) {
            mutate(&mut u.prefs);
            updated_prefs = Some(u.prefs);
            pref_key = Some(pref_key_for(u.cert_hash.as_deref(), &u.name));
        }

    if let (Some(prefs), Some(key)) = (updated_prefs, pref_key) {
        let _ = mixer_tx.send(MixerMessage::SetUserPrefs(session, prefs));
        if let Ok(mut cfg) = config.lock() {
            cfg.per_user_prefs.insert(
                key,
                SavedUserPrefs {
                    volume: prefs.volume,
                    local_mute: prefs.local_mute,
                    local_priority: prefs.local_priority,
                    ns_mode: prefs.ns_mode.into(),
                    gated_lufs_enabled: prefs.gated_lufs_enabled,
                },
            );
            let _ = cfg.save_to_dir(config_dir);
        }
    }
}

fn pref_key_for(cert_hash: Option<&str>, name: &str) -> String {
    match cert_hash {
        Some(h) if !h.is_empty() => format!("cert:{h}"),
        _ => format!("name:{name}"),
    }
}

fn mixer_cfg_from(audio: &AudioSettings, self_deaf: bool) -> MixerConfig {
    MixerConfig {
        master_volume: audio.master_volume,
        target_lufs: audio.target_lufs,
        spatial_pan_enabled: audio.spatial_pan_enabled,
        ducking_db: audio.smart_ducking_db,
        self_deaf,
    }
}

fn map_transport(t: Transport) -> TransportKind {
    match t {
        Transport::Udp => TransportKind::Udp,
        Transport::Tcp => TransportKind::TcpTunnel,
    }
}

async fn resolve_socket_addr(host: &str, port: u16) -> std::io::Result<SocketAddr> {
    if let Ok(ip) = host.parse::<std::net::IpAddr>() {
        return Ok(SocketAddr::new(ip, port));
    }
    let mut addrs = tokio::net::lookup_host((host, port)).await?;
    addrs
        .next()
        .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::NotFound, "no address"))
}

fn push_system_log(snapshot: &Arc<RwLock<UiSnapshot>>, text: &str) {
    if let Ok(mut s) = snapshot.write() {
        s.chat_log.push(ChatEntry {
            timestamp: now_hms(),
            sender: "System".to_owned(),
            text: text.to_owned(),
            is_system: true,
        });
        if s.chat_log.len() > 200 {
            s.chat_log.remove(0);
        }
    }
}

fn now_hms() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
        % 86_400;
    let h = secs / 3600;
    let m = (secs % 3600) / 60;
    let s = secs % 60;
    format!("{h:02}:{m:02}:{s:02}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn headless_core_starts_and_shuts_down_cleanly() {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("mumble_core_test_{nonce}"));
        let calls = Arc::new(AtomicUsize::new(0));
        let calls_c = Arc::clone(&calls);
        let mut engine = CoreEngine::start(
            dir.clone(),
            Arc::new(move || {
                calls_c.fetch_add(1, Ordering::Relaxed);
            }),
        );

        assert!(!engine.is_audio_active());
        let v0 = engine.snapshot_version();

        engine.send(CoreCommand::SetSelfMute(true));
        thread::sleep(Duration::from_millis(60));
        let snap = engine.snapshot();
        assert!(snap.self_mute);
        assert!(calls.load(Ordering::Relaxed) >= 1);
        assert!(engine.snapshot_version() > v0);

        engine.send(CoreCommand::SetAudioPreview(true));
        thread::sleep(Duration::from_millis(60));
        assert!(engine.is_audio_active());

        engine.send(CoreCommand::SetAudioPreview(false));
        thread::sleep(Duration::from_millis(60));
        assert!(!engine.is_audio_active());

        engine.shutdown();
        let _ = std::fs::remove_dir_all(&dir);
    }
}
