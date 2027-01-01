use std::collections::{BTreeMap, HashMap};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime};

use crossbeam_channel::{Receiver, Sender, unbounded};
use mumble_client_protocol::{
    ConnectConfig, ConnectError, DisconnectReason, Event, Handle, OutgoingAudio, ServerCert,
    ServerState, TextTarget, Transport, UdpPing, VoiceEvent, VoicePacket, VoiceTransport,
    cert_hash, connect, set_client_release,
};
use mumble_dsp::{
    AtomicAudioDiagnostics, AudioDiagnosticsSnapshot, FRAME_SAMPLES_10MS, FRAME_SAMPLES_20MS,
    INTERNAL_SAMPLE_RATE, MixerConfig, RxTrackTelemetry, SpatialMixer, StreamingResampler,
    TransmitMode, TxConfig, TxEncodedPacket, TxPipeline, UserRxPrefs,
};
use tokio::sync::mpsc as tokio_mpsc;

use crate::audio::{
    AudioStreamConfig, AudioStreamController, CaptureWakeGate, HighResTimerGuard,
    enumerate_audio_devices, start_audio_streams,
};
use crate::avatar::{
    ChatImage, DecodedAvatar, clear_own_avatar, compact_chat_image_rgba, decode_avatar_rgba,
    encode_chat_images_html, extract_inline_chat_images, extract_rich_links,
    format_outgoing_text_html, load_own_avatar, prepare_upload_avatar_bytes, save_own_avatar,
};
use crate::cert::{
    TofuCheckResult, TofuDecision, TofuPrompt, check_tofu, load_or_generate_identity,
    pinned_from_cert, sha256_digest,
};
use crate::config::{AppConfig, AudioSettings, SavedServer, SavedUserPrefs, TtsSettings, UiLanguage};
use crate::model::{
    ChannelView, ChatEntry, ChatMessageTarget, ConnectionStatus, ContextActionScope,
    ContextActionView, CoreCommand, RichLink, ServerInfoView, TransportKind, UiSnapshot, UserView,
    strip_chat_html_for_display,
};

pub type UiNotifyCallback = Arc<dyn Fn() + Send + Sync>;

const MAX_CHAT_LOG_ENTRIES: usize = 120;
const MAX_CHAT_RAW_BYTES_BUDGET: usize = 8 * 1024 * 1024;
const MAX_CHAT_RGBA_BYTES_BUDGET: usize = 10 * 1024 * 1024;
const CHAT_COMPACT_THUMB_DIM: u32 = 160;
const MAX_RICH_CACHE_ENTRIES: usize = 32;
const MAX_RICH_CACHE_BYTES: usize = 4 * 1024 * 1024;
const MAX_RICH_SINGLE_RAW_BYTES: usize = 3 * 1024 * 1024;

#[derive(Clone)]
struct RichParsedCacheEntry {
    raw_len: usize,
    raw_sha256: [u8; 32],
    clean_text: String,
    images: Vec<Arc<ChatImage>>,
    links: Vec<RichLink>,
    approx_bytes: usize,
    last_used: u64,
}

#[derive(Default)]
struct RichParsedCache {
    map: HashMap<u64, RichParsedCacheEntry>,
    tick: u64,
    total_bytes: usize,
}

impl RichParsedCache {
    fn new() -> Self {
        Self::default()
    }

    fn clear(&mut self) {
        self.map.clear();
        self.total_bytes = 0;
        self.tick = 0;
    }

    fn evict_lru_one(&mut self) {
        let Some(victim_key) = self
            .map
            .iter()
            .min_by_key(|(_, e)| e.last_used)
            .map(|(&k, _)| k)
        else {
            return;
        };
        if let Some(removed) = self.map.remove(&victim_key) {
            self.total_bytes = self.total_bytes.saturating_sub(removed.approx_bytes);
        }
    }

    fn insert_entry(&mut self, key: u64, mut entry: RichParsedCacheEntry) {
        if let Some(old) = self.map.remove(&key) {
            self.total_bytes = self.total_bytes.saturating_sub(old.approx_bytes);
        }
        while !self.map.is_empty()
            && (self.map.len() >= MAX_RICH_CACHE_ENTRIES
                || self.total_bytes.saturating_add(entry.approx_bytes) > MAX_RICH_CACHE_BYTES)
        {
            self.evict_lru_one();
        }
        if entry.approx_bytes > MAX_RICH_CACHE_BYTES {
            return;
        }
        self.tick = self.tick.wrapping_add(1);
        entry.last_used = self.tick;
        self.total_bytes = self.total_bytes.saturating_add(entry.approx_bytes);
        self.map.insert(key, entry);
    }
}

fn rich_entry_bytes(clean_text: &str, images: &[Arc<ChatImage>], links: &[RichLink]) -> usize {
    let img_bytes: usize = images
        .iter()
        .map(|i| i.rgba.len().saturating_add(i.raw_bytes.len()).saturating_add(64))
        .sum();
    let link_bytes: usize = links
        .iter()
        .map(|l| l.label.len().saturating_add(l.url.len()))
        .sum();
    clean_text
        .len()
        .saturating_add(img_bytes)
        .saturating_add(link_bytes)
        .saturating_add(128)
}

fn parse_rich_cached(
    raw: &str,
    cache: &mut RichParsedCache,
) -> (String, Vec<Arc<ChatImage>>, Vec<RichLink>) {
    if raw.is_empty() {
        return (String::new(), Vec::new(), Vec::new());
    }
    let key = fnv1a64(raw.as_bytes());
    let raw_sha256 = sha256_digest(raw.as_bytes());
    if let Some(hit) = cache.map.get_mut(&key)
        && hit.raw_len == raw.len()
        && hit.raw_sha256 == raw_sha256
    {
        cache.tick = cache.tick.wrapping_add(1);
        hit.last_used = cache.tick;
        return (hit.clean_text.clone(), hit.images.clone(), hit.links.clone());
    }
    let images = extract_inline_chat_images(raw);
    let links = extract_rich_links(raw);
    let has_media = !images.is_empty();
    let clean_text = strip_chat_html_for_display(raw, has_media);
    let single_raw_total: usize = images.iter().map(|i| i.raw_bytes.len()).sum();
    let cached_images: Vec<Arc<ChatImage>> = if single_raw_total > MAX_RICH_SINGLE_RAW_BYTES {
        images.iter().map(strip_image_raw_bytes).collect()
    } else {
        images.clone()
    };
    let approx_bytes = rich_entry_bytes(&clean_text, &cached_images, &links);
    cache.insert_entry(
        key,
        RichParsedCacheEntry {
            raw_len: raw.len(),
            raw_sha256,
            clean_text: clean_text.clone(),
            images: cached_images,
            links: links.clone(),
            approx_bytes,
            last_used: 0,
        },
    );
    (clean_text, images, links)
}

fn strip_image_raw_bytes(img: &Arc<ChatImage>) -> Arc<ChatImage> {
    if img.raw_bytes.is_empty() {
        return Arc::clone(img);
    }
    Arc::new(ChatImage {
        id: img.id,
        width: img.width,
        height: img.height,
        rgba: img.rgba.clone(),
        orig_width: img.orig_width,
        orig_height: img.orig_height,
        raw_bytes: Vec::new(),
        ext: img.ext.clone(),
    })
}

fn enforce_chat_raw_bytes_budget(chat_log: &mut [ChatEntry], max_bytes: usize) {
    let mut total: usize = chat_log
        .iter()
        .flat_map(|e| e.inline_images.iter())
        .map(|img| img.raw_bytes.len())
        .sum();
    if total <= max_bytes {
        return;
    }
    for entry in chat_log.iter_mut() {
        if total <= max_bytes {
            break;
        }
        for img in &mut entry.inline_images {
            if total <= max_bytes {
                break;
            }
            let raw_len = img.raw_bytes.len();
            if raw_len > 0 {
                *img = strip_image_raw_bytes(img);
                total = total.saturating_sub(raw_len);
            }
        }
    }
}

fn enforce_chat_rgba_bytes_budget(chat_log: &mut [ChatEntry], max_bytes: usize) {
    let mut total: usize = chat_log
        .iter()
        .flat_map(|e| e.inline_images.iter())
        .map(|img| img.rgba.len())
        .sum();
    if total <= max_bytes {
        return;
    }
    for entry in chat_log.iter_mut() {
        if total <= max_bytes {
            break;
        }
        for img in &mut entry.inline_images {
            if total <= max_bytes {
                break;
            }
            let old_len = img.rgba.len();
            if let Some(compacted) = compact_chat_image_rgba(img, CHAT_COMPACT_THUMB_DIM) {
                let new_len = compacted.rgba.len();
                *img = Arc::new(compacted);
                total = total.saturating_sub(old_len.saturating_sub(new_len));
            }
        }
    }
}

fn trim_chat_log(chat_log: &mut Vec<ChatEntry>) {
    if chat_log.len() > MAX_CHAT_LOG_ENTRIES {
        let drop_count = chat_log.len() - MAX_CHAT_LOG_ENTRIES;
        chat_log.drain(0..drop_count);
    }
    enforce_chat_raw_bytes_budget(chat_log, MAX_CHAT_RAW_BYTES_BUDGET);
    enforce_chat_rgba_bytes_budget(chat_log, MAX_CHAT_RGBA_BYTES_BUDGET);
}

enum MixerMessage {
    Packet(VoicePacket, f32),
    RemoveUser(u32),
    ClearAllTracks,
    SetServerPriority(u32, bool),
    SetUserPrefs(u32, UserRxPrefs),
    SyncChannelRoster(Vec<u32>),
    ResetUserLufs(u32),
    UpdateConfig(MixerConfig),
    SwapPlayback(Option<(rtrb::Producer<f32>, Arc<AtomicBool>)>),
    PlayCue(mumble_dsp::CueKind),
    SetCueVolume(f32),
    SetCustomCue(mumble_dsp::CueKind, Option<Vec<f32>>),
    PlayCueOneshot(Vec<f32>, f32),
    StartRecording(Box<mumble_dsp::WavRecorder>),
    StopRecording,
    LoopbackPacket {
        seq: u64,
        payload: bytes::Bytes,
        is_last: bool,
    },
    StopLoopback,
    Shutdown,
}

#[derive(Clone)]
struct PendingConnect {
    host: String,
    port: u16,
    username: String,
    password: Option<String>,
    tokens: Vec<String>,
    initial_channel: Vec<String>,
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

#[inline]
fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

#[cfg(test)]
#[inline]
fn effective_tx_config(
    audio: &AudioSettings,
    max_bandwidth_bps: Option<u32>,
    force_tcp: bool,
) -> TxConfig {
    let mut cfg = audio.to_tx_config();
    let (min_bps, max_bps) = crate::config::mumble_bitrate_bounds(max_bandwidth_bps, force_tcp);
    cfg.bitrate_bps = cfg.bitrate_bps.clamp(min_bps, max_bps);
    cfg
}

#[inline]
fn effective_tx_config_with_dir(
    audio: &AudioSettings,
    config_dir: &Path,
    cached_ref_pcm: Option<Arc<Vec<f32>>>,
    max_bandwidth_bps: Option<u32>,
    force_tcp: bool,
) -> TxConfig {
    let mut cfg = audio.to_tx_config_with_dir(config_dir, cached_ref_pcm);
    let (min_bps, max_bps) = crate::config::mumble_bitrate_bounds(max_bandwidth_bps, force_tcp);
    cfg.bitrate_bps = cfg.bitrate_bps.clamp(min_bps, max_bps);
    cfg
}

#[derive(Debug, Clone, Copy, Default)]
struct SelfVoiceState {
    self_muted: bool,
    self_deaf: bool,
    muted_before_deaf: bool,
    generation: u64,
}

impl SelfVoiceState {
    fn set_mute(&mut self, mute: bool) -> (bool, bool, u64) {
        self.self_muted = mute;
        if !mute && self.self_deaf {
            self.self_deaf = false;
            self.muted_before_deaf = false;
        }
        self.generation = self.generation.wrapping_add(1);
        (self.self_muted, self.self_deaf, self.generation)
    }

    fn toggle_mute(&mut self) -> (bool, bool, u64) {
        self.set_mute(!self.self_muted)
    }

    fn set_deaf(&mut self, deaf: bool) -> (bool, bool, u64) {
        if deaf {
            if !self.self_deaf {
                self.muted_before_deaf = self.self_muted;
            }
            self.self_deaf = true;
            self.self_muted = true;
        } else {
            self.self_deaf = false;
            self.self_muted = self.muted_before_deaf;
        }
        self.generation = self.generation.wrapping_add(1);
        (self.self_muted, self.self_deaf, self.generation)
    }

    fn toggle_deaf(&mut self) -> (bool, bool, u64) {
        self.set_deaf(!self.self_deaf)
    }
}

enum TxThreadMsg {
    UpdateConfig(Box<TxConfig>, bool),
    StartEnroll,
    CancelEnroll,
}

#[allow(clippy::large_enum_variant)]
enum EngineCmd {
    Public(CoreCommand),
    SyncSelfVoice {
        self_muted: bool,
        self_deaf: bool,
        is_deaf_action: bool,
        generation: u64,
    },
    VoiceprintEnrolled {
        profile: Box<mumble_dsp::SpeakerVoiceprint>,
        ref_pcm_16k: Option<Vec<f32>>,
    },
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
    whisper_active: Arc<AtomicBool>,
    push_to_mute: Arc<AtomicBool>,
    audio_active: Arc<AtomicBool>,
    effective_deaf: Arc<AtomicBool>,
    server_rx_deaf: Arc<AtomicBool>,
    recording_flag: Arc<AtomicBool>,
    self_voice: Arc<Mutex<SelfVoiceState>>,
    live_preview_audio: Arc<Mutex<Option<AudioSettings>>>,
    wake_gate: CaptureWakeGate,
    cmd_tx: tokio_mpsc::UnboundedSender<EngineCmd>,
    mixer_tx: Sender<MixerMessage>,
    tx_thread: Option<thread::Thread>,
    ui_notify: UiNotifyCallback,
    threads: Vec<JoinHandle<()>>,
    shutdown: Arc<AtomicBool>,
}

impl CoreEngine {
    pub fn start(config_dir: PathBuf, ui_notify: UiNotifyCallback) -> Self {
        set_client_release(concat!("Rustle ", env!("CARGO_PKG_VERSION")));

        let config = AppConfig::load_from_dir(&config_dir);
        let initial_audio = config.audio.clone();
        let own_avatar_bytes = load_own_avatar(&config_dir);
        let own_avatar_bytes_len = own_avatar_bytes.as_ref().map_or(0, Vec::len);
        let own_avatar = own_avatar_bytes
            .as_deref()
            .and_then(|b| decode_avatar_rgba(b, 128))
            .map(Arc::new);

        let init_snap = UiSnapshot {
            audio_settings: initial_audio.clone(),
            own_avatar,
            own_avatar_bytes_len,
            chat_log: vec![ChatEntry {
                timestamp: now_hms(),
                sender: "System".to_owned(),
                sender_session: None,
                is_self: false,
                text: "Ready. Open Server -> Connect to join a server.".to_owned(),
                is_system: true,
                target_mode: crate::model::ChatTargetMode::System,
                target_label: "System".to_owned(),
                inline_images: Vec::new(),
                links: Vec::new(),
            }],
            chat_seq: 1,
            ..Default::default()
        };

        let config = Arc::new(Mutex::new(config));
        let snapshot = Arc::new(RwLock::new(init_snap));
        let snapshot_version = Arc::new(AtomicU64::new(1));
        let diagnostics = Arc::new(AtomicAudioDiagnostics::new());
        let ptt_active = Arc::new(AtomicBool::new(false));
        let whisper_active = Arc::new(AtomicBool::new(false));
        let push_to_mute = Arc::new(AtomicBool::new(false));
        let server_tx_blocked = Arc::new(AtomicBool::new(false));
        let server_rx_deaf = Arc::new(AtomicBool::new(false));
        let recording_flag = Arc::new(AtomicBool::new(false));
        let server_max_bw = Arc::new(AtomicU32::new(0));
        let audio_active = Arc::new(AtomicBool::new(false));
        let effective_deaf = Arc::new(AtomicBool::new(false));
        let self_voice = Arc::new(Mutex::new(SelfVoiceState::default()));
        let live_preview_audio: Arc<Mutex<Option<AudioSettings>>> = Arc::new(Mutex::new(None));
        let loopback_active = Arc::new(AtomicBool::new(false));
        let tx_loss_hint = Arc::new(AtomicI32::new(0));
        let net_tx_active = Arc::new(AtomicBool::new(false));
        let shutdown = Arc::new(AtomicBool::new(false));
        let initial_vp_ref_pcm = crate::config::load_voiceprint_ref_wav(&config_dir).map(Arc::new);
        let tx_cfg_initial = initial_audio.to_tx_config_with_dir(&config_dir, initial_vp_ref_pcm);
        let wake_gate = CaptureWakeGate {
            session_connected: Arc::new(AtomicBool::new(false)),
            ptt_active: Arc::clone(&ptt_active),
            whisper_active: Arc::clone(&whisper_active),
            push_to_mute: Arc::clone(&push_to_mute),
            server_tx_blocked: Arc::clone(&server_tx_blocked),
            self_muted: Arc::new(AtomicBool::new(false)),
            ptt_mode: Arc::new(AtomicBool::new(
                tx_cfg_initial.transmit_mode == TransmitMode::PushToTalk,
            )),
            loopback_active: Arc::clone(&loopback_active),
            tx_in_flight: Arc::new(AtomicBool::new(false)),
            mic_preview: Arc::new(AtomicBool::new(false)),
            enroll_active: Arc::new(AtomicBool::new(false)),
        };

        let (cmd_tx, cmd_rx) = tokio_mpsc::unbounded_channel::<EngineCmd>();
        let (tx_opus_tx, tx_opus_rx) = tokio_mpsc::channel::<TxEncodedPacket>(64);
        let (mixer_tx, mixer_rx) = unbounded::<MixerMessage>();
        let (tx_cfg_tx, tx_cfg_rx) = unbounded::<TxThreadMsg>();
        let (tx_swap_tx, tx_swap_rx) =
            unbounded::<Option<(rtrb::Consumer<f32>, rtrb::Consumer<f32>)>>();
        let (rec_tx_prod, rec_tx_cons) = rtrb::RingBuffer::<f32>::new(8_192);

        let mut threads = Vec::with_capacity(3);
        let mut tx_thread: Option<thread::Thread> = None;

        // 1. TX DSP Thread (starts parked with no streams until connected/previewing)
        {
            let diag = Arc::clone(&diagnostics);
            let ptt = Arc::clone(&ptt_active);
            let whisper = Arc::clone(&whisper_active);
            let ptm = Arc::clone(&push_to_mute);
            let srv_block = Arc::clone(&server_tx_blocked);
            let loop_act = Arc::clone(&loopback_active);
            let net_tx_act = Arc::clone(&net_tx_active);
            let rec_flag = Arc::clone(&recording_flag);
            let loss_hint = Arc::clone(&tx_loss_hint);
            let gate_tx = wake_gate.clone();
            let snap = Arc::clone(&snapshot);
            let snap_ver = Arc::clone(&snapshot_version);
            let notify = Arc::clone(&ui_notify);
            let shut = Arc::clone(&shutdown);
            let engine_tx = cmd_tx.clone();
            let tx_cfg = tx_cfg_initial;
            if let Ok(jh) = thread::Builder::new()
                .name("mumble-tx-dsp".to_owned())
                .spawn(move || {
                    tx_dsp_thread_main(
                        tx_swap_rx,
                        tx_cfg_rx,
                        tx_opus_tx,
                        engine_tx,
                        rec_tx_prod,
                        rec_flag,
                        diag,
                        ptt,
                        whisper,
                        ptm,
                        srv_block,
                        loop_act,
                        net_tx_act,
                        gate_tx,
                        loss_hint,
                        snap,
                        snap_ver,
                        notify,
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
            let rec_flag = Arc::clone(&recording_flag);
            let diag = Arc::clone(&diagnostics);
            let net_tx_act = Arc::clone(&net_tx_active);
            let snap = Arc::clone(&snapshot);
            let snap_ver = Arc::clone(&snapshot_version);
            let notify = Arc::clone(&ui_notify);
            let shut = Arc::clone(&shutdown);
            let mixer_cfg = mixer_cfg_from(&initial_audio, false);
            let initial_cue_vol = initial_audio.cue_volume;
            if let Ok(jh) = thread::Builder::new()
                .name("mumble-rx-mixer".to_owned())
                .spawn(move || {
                    rx_mixer_thread_main(
                        mixer_rx,
                        rec_tx_cons,
                        rec_flag,
                        diag,
                        net_tx_act,
                        snap,
                        snap_ver,
                        notify,
                        mixer_cfg,
                        initial_cue_vol,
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
            let eff_deaf = Arc::clone(&effective_deaf);
            let loop_act = Arc::clone(&loopback_active);
            let whisper_net = Arc::clone(&whisper_active);
            let srv_block = Arc::clone(&server_tx_blocked);
            let srv_deaf = Arc::clone(&server_rx_deaf);
            let rec_flag = Arc::clone(&recording_flag);
            let max_bw = Arc::clone(&server_max_bw);
            let loss_hint = Arc::clone(&tx_loss_hint);
            let gate_net = wake_gate.clone();
            let notify = Arc::clone(&ui_notify);
            let shut = Arc::clone(&shutdown);
            let mixer_tx_net = mixer_tx.clone();
            let tx_wake_net = tx_thread.clone();
            let self_voice_net = Arc::clone(&self_voice);
            let shared_preview_audio = Arc::clone(&live_preview_audio);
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
                        eff_deaf,
                        self_voice_net,
                        shared_preview_audio,
                        loop_act,
                        whisper_net,
                        srv_block,
                        srv_deaf,
                        rec_flag,
                        max_bw,
                        loss_hint,
                        gate_net,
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
            whisper_active,
            push_to_mute,
            audio_active,
            effective_deaf,
            server_rx_deaf,
            recording_flag,
            self_voice,
            live_preview_audio,
            wake_gate,
            cmd_tx,
            mixer_tx,
            tx_thread,
            ui_notify,
            threads,
            shutdown,
        }
    }

    fn apply_self_voice(
        &self,
        is_deaf_action: bool,
        f: impl FnOnce(&mut SelfVoiceState) -> (bool, bool, u64),
    ) -> (bool, bool) {
        {
            let mut st = self.self_voice.lock().unwrap_or_else(|e| e.into_inner());
            let (m, d, generation) = f(&mut st);
            self.wake_gate.self_muted.store(m, Ordering::Release);
            let eff_deaf = d || self.server_rx_deaf.load(Ordering::Acquire);
            self.effective_deaf.store(eff_deaf, Ordering::Release);
            let _ = self.cmd_tx.send(EngineCmd::SyncSelfVoice {
                self_muted: m,
                self_deaf: d,
                is_deaf_action,
                generation,
            });
        }
        if let Some(t) = &self.tx_thread {
            t.unpark();
        }
        let (cur_m, cur_d) = {
            let mut s = self.snapshot.write().unwrap_or_else(|e| e.into_inner());
            let st = self.self_voice.lock().unwrap_or_else(|e| e.into_inner());
            let (m, d) = (st.self_muted, st.self_deaf);
            drop(st);
            s.self_mute = m;
            s.self_deaf = d;
            if let Some(sid) = s.own_session
                && let Some(me) = s.users.get_mut(&sid)
            {
                me.self_mute = m;
                me.self_deaf = d;
                if m {
                    me.is_speaking = false;
                    me.is_whispering = false;
                }
            }
            (m, d)
        };
        notify_structural(&self.snapshot_version, &self.ui_notify);
        (cur_m, cur_d)
    }

    pub fn toggle_self_mute(&self) -> (bool, bool) {
        self.apply_self_voice(false, SelfVoiceState::toggle_mute)
    }

    pub fn toggle_self_deaf(&self) -> (bool, bool) {
        self.apply_self_voice(true, SelfVoiceState::toggle_deaf)
    }

    pub fn set_self_mute(&self, mute: bool) -> (bool, bool) {
        self.apply_self_voice(false, |st| st.set_mute(mute))
    }

    pub fn set_self_deaf(&self, deaf: bool) -> (bool, bool) {
        self.apply_self_voice(true, |st| st.set_deaf(deaf))
    }

    pub fn send(&self, cmd: CoreCommand) {
        match cmd {
            CoreCommand::SetSelfMute(mute) => {
                self.set_self_mute(mute);
            }
            CoreCommand::SetSelfDeaf(deaf) => {
                self.set_self_deaf(deaf);
            }
            CoreCommand::ToggleSelfMute => {
                self.toggle_self_mute();
            }
            CoreCommand::ToggleSelfDeaf => {
                self.toggle_self_deaf();
            }
            CoreCommand::StartVoiceprintEnroll => {
                self.diagnostics.set_voiceprint_enroll_state(true, 0);
                let _ = self
                    .cmd_tx
                    .send(EngineCmd::Public(CoreCommand::StartVoiceprintEnroll));
            }
            CoreCommand::CancelVoiceprintEnroll => {
                self.diagnostics.set_voiceprint_enroll_state(false, 0);
                let _ = self
                    .cmd_tx
                    .send(EngineCmd::Public(CoreCommand::CancelVoiceprintEnroll));
            }
            other => {
                let _ = self.cmd_tx.send(EngineCmd::Public(other));
            }
        }
    }

    pub fn snapshot(&self) -> UiSnapshot {
        let mut s = self
            .snapshot
            .read()
            .map(|g| g.clone())
            .unwrap_or_default();
        s.diagnostics = self.diagnostics.snapshot();
        s.whisper_active = self.whisper_active.load(Ordering::Relaxed);
        s
    }

    pub fn with_snapshot<R>(&self, f: impl FnOnce(&UiSnapshot) -> R) -> R {
        let guard = self.snapshot.read().unwrap_or_else(|e| e.into_inner());
        f(&guard)
    }

    pub fn with_config<R>(&self, f: impl FnOnce(&AppConfig) -> R) -> R {
        let guard = self.config.lock().unwrap_or_else(|e| e.into_inner());
        f(&guard)
    }

    pub fn is_zh(&self) -> bool {
        self.config
            .lock()
            .is_ok_and(|c| c.ui.language == UiLanguage::Zh)
    }

    pub fn is_connected(&self) -> bool {
        self.snapshot
            .read()
            .is_ok_and(|s| matches!(s.status, ConnectionStatus::Connected { .. }))
    }

    pub fn set_master_volume_live(&self, volume: f32) {
        let clamped = volume.clamp(0.0, 2.0);
        let (snap_changed, snap_audio) = {
            let mut s = self.snapshot.write().unwrap_or_else(|e| e.into_inner());
            let changed = (s.audio_settings.master_volume - clamped).abs() >= 1e-4;
            if changed {
                s.audio_settings.master_volume = clamped;
            }
            (changed, s.audio_settings.clone())
        };
        let (preview_changed, audio) = {
            let mut prev_slot = self
                .live_preview_audio
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(prev) = prev_slot.as_mut() {
                let changed = (prev.master_volume - clamped).abs() >= 1e-4;
                if changed {
                    prev.master_volume = clamped;
                }
                (changed, prev.clone())
            } else {
                (false, snap_audio)
            }
        };
        if !snap_changed && !preview_changed {
            return;
        }
        let eff_deaf = self.effective_deaf.load(Ordering::Acquire);
        let _ = self
            .mixer_tx
            .send(MixerMessage::UpdateConfig(mixer_cfg_from(&audio, eff_deaf)));
    }

    #[cfg(test)]
    pub(crate) fn live_preview_audio_for_test(&self) -> Option<AudioSettings> {
        self.live_preview_audio
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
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

    pub fn whisper_flag(&self) -> &Arc<AtomicBool> {
        &self.whisper_active
    }

    pub fn push_to_mute_flag(&self) -> &Arc<AtomicBool> {
        &self.push_to_mute
    }

    pub fn notify_whisper_changed(&self) {
        let w = self.whisper_active.load(Ordering::Relaxed);
        if let Ok(mut s) = self.snapshot.write() {
            s.whisper_active = w;
            if let Some(sid) = s.own_session
                && let Some(me) = s.users.get_mut(&sid)
            {
                me.is_whispering = me.is_speaking && w;
            }
        }
        notify_structural(&self.snapshot_version, &self.ui_notify);
    }

    #[doc(hidden)]
    pub fn seed_snapshot_for_test(&self, snap: UiSnapshot) {
        let (m, d, rec) = (snap.self_mute, snap.self_deaf, snap.recording_active);
        if let Ok(mut g) = self.snapshot.write() {
            *g = snap;
            let mut st = self.self_voice.lock().unwrap_or_else(|e| e.into_inner());
            st.self_muted = m;
            st.self_deaf = d;
            st.muted_before_deaf = m && !d;
            st.generation = st.generation.wrapping_add(1);
        }
        self.wake_gate.self_muted.store(m, Ordering::Release);
        self.effective_deaf.store(
            d || self.server_rx_deaf.load(Ordering::Acquire),
            Ordering::Release,
        );
        self.recording_flag.store(rec, Ordering::Release);
        notify_structural(&self.snapshot_version, &self.ui_notify);
    }

    pub fn config_dir(&self) -> &Path {
        &self.config_dir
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
            self.snapshot_version.fetch_add(1, Ordering::Release);
        }
    }

    pub fn save_config_now(&self) -> std::io::Result<()> {
        let cfg = self.config.lock().unwrap_or_else(|e| e.into_inner()).clone();
        cfg.save_to_dir(&self.config_dir)
    }

    pub fn update_audio_config(&self, audio: AudioSettings) {
        if let Ok(mut cfg) = self.config.lock() {
            cfg.audio = audio.clone();
        }
        if let Ok(mut s) = self.snapshot.write() {
            s.audio_settings = audio.clone();
        }
        self.snapshot_version.fetch_add(1, Ordering::Release);
        self.send(CoreCommand::UpdateAudioSettings(audio));
    }

    pub fn notify_ui(&self) {
        notify_structural(&self.snapshot_version, &self.ui_notify);
    }

    pub fn push_system_notice(&self, msg: &str) {
        push_system_log(&self.snapshot, msg);
        notify_structural(&self.snapshot_version, &self.ui_notify);
    }

    pub fn shutdown(&mut self) {
        if !self.shutdown.swap(true, Ordering::AcqRel) {
            let _ = self.cmd_tx.send(EngineCmd::Public(CoreCommand::Shutdown));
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
    cfg_rx: Receiver<TxThreadMsg>,
    opus_tx: tokio_mpsc::Sender<TxEncodedPacket>,
    engine_tx: tokio_mpsc::UnboundedSender<EngineCmd>,
    mut rec_tx_prod: rtrb::Producer<f32>,
    recording_flag: Arc<AtomicBool>,
    diagnostics: Arc<AtomicAudioDiagnostics>,
    ptt_active: Arc<AtomicBool>,
    whisper_active: Arc<AtomicBool>,
    push_to_mute: Arc<AtomicBool>,
    server_tx_blocked: Arc<AtomicBool>,
    loopback_active: Arc<AtomicBool>,
    net_tx_active: Arc<AtomicBool>,
    wake_gate: CaptureWakeGate,
    tx_loss_hint: Arc<AtomicI32>,
    snapshot: Arc<RwLock<UiSnapshot>>,
    snapshot_version: Arc<AtomicU64>,
    ui_notify: UiNotifyCallback,
    mut tx_cfg: TxConfig,
    shutdown: Arc<AtomicBool>,
) {
    let mut pipeline: Option<TxPipeline> = None;

    let mut streams: Option<(rtrb::Consumer<f32>, rtrb::Consumer<f32>)> = None;
    let mut last_loss_hint = tx_loss_hint.load(Ordering::Relaxed);
    let mut cap_rate = diagnostics.capture_sample_rate();
    let mut ren_rate = diagnostics.render_sample_rate();
    let mut cap_resampler = StreamingResampler::new(
        cap_rate,
        INTERNAL_SAMPLE_RATE,
        1,
        ((cap_rate as usize) / 10).max(2048),
    );
    let mut ren_resampler = StreamingResampler::new(
        ren_rate,
        INTERNAL_SAMPLE_RATE,
        1,
        ((ren_rate as usize) / 10).max(2048),
    );

    let mut frame_cap = [0.0f32; FRAME_SAMPLES_10MS];
    let mut frame_ren = [0.0f32; FRAME_SAMPLES_10MS];
    let mut prev_self_speaking = false;
    let mut prev_self_whispering = false;
    let mut prev_silent_alert = false;
    let mut tx_cleared = true;
    let mut muted_idle_since: Option<Instant> = None;
    let mut pending_enroll = false;
    let mut post_enroll_hold_frames: u32 = 0;
    let mut prev_suppressed_tx = false;
    let mut prev_loopback_tx = false;

    while !shutdown.load(Ordering::Acquire) {
        while let Ok(next_streams) = swap_rx.try_recv() {
            streams = next_streams;
            cap_resampler.reset();
            ren_resampler.reset();
        }

        while let Ok(msg) = cfg_rx.try_recv() {
            match msg {
                TxThreadMsg::UpdateConfig(new_cfg, _muted) => {
                    tx_cfg = *new_cfg;
                    wake_gate.ptt_mode.store(
                        tx_cfg.transmit_mode == TransmitMode::PushToTalk,
                        Ordering::Release,
                    );
                    if let Some(p) = pipeline.as_mut() {
                        p.update_config(tx_cfg.clone());
                    }
                }
                TxThreadMsg::StartEnroll => {
                    post_enroll_hold_frames = 0;
                    pending_enroll = true;
                    if let Some(p) = pipeline.as_mut() {
                        p.start_voiceprint_enroll();
                        pending_enroll = false;
                    }
                }
                TxThreadMsg::CancelEnroll => {
                    pending_enroll = false;
                    post_enroll_hold_frames = 0;
                    if let Some(p) = pipeline.as_mut() {
                        p.cancel_voiceprint_enroll();
                    }
                    diagnostics.set_voiceprint_enroll_state(false, 0);
                }
            }
        }

        let loss_hint = tx_loss_hint.load(Ordering::Relaxed);
        if loss_hint != last_loss_hint {
            last_loss_hint = loss_hint;
            if let Some(p) = pipeline.as_mut() {
                p.set_packet_loss_hint(loss_hint);
            }
        }

        let Some((capture_rx, render_rx)) = streams.as_mut() else {
            if !tx_cleared {
                diagnostics.set_tx_state(0.0, false, false, false);
                diagnostics.clear_tx_processed();
                tx_cleared = true;
            }
            net_tx_active.store(false, Ordering::Release);
            prev_silent_alert = false;
            prev_suppressed_tx = false;
            prev_loopback_tx = false;
            post_enroll_hold_frames = 0;
            muted_idle_since = None;
            if prev_self_speaking || prev_self_whispering {
                prev_self_speaking = false;
                prev_self_whispering = false;
                if let Ok(mut s) = snapshot.write()
                    && let Some(sid) = s.own_session
                    && let Some(me) = s.users.get_mut(&sid)
                {
                    me.is_speaking = false;
                    me.is_whispering = false;
                }
                notify_structural(&snapshot_version, &ui_notify);
            }
            // Release DeepFilterNet3 / AEC3 / Silero VAD allocations while offline.
            if pipeline.take().is_some() {
                wake_gate.tx_in_flight.store(false, Ordering::Release);
                crate::trim_process_memory();
            }
            // Parked indefinitely until WASAPI streams start or shutdown arrives (~0% CPU offline)
            if !shutdown.load(Ordering::Acquire) {
                thread::park();
            }
            continue;
        };

        // Adapt dynamically if WASAPI Automatic Stream Routing changed native device sample rate
        let cur_cap_rate = diagnostics.capture_sample_rate();
        if cur_cap_rate != cap_rate && cur_cap_rate >= 8_000 {
            cap_rate = cur_cap_rate;
            cap_resampler = StreamingResampler::new(
                cap_rate,
                INTERNAL_SAMPLE_RATE,
                1,
                ((cap_rate as usize) / 10).max(2048),
            );
        }
        let cur_ren_rate = diagnostics.render_sample_rate();
        if cur_ren_rate != ren_rate && cur_ren_rate >= 8_000 {
            ren_rate = cur_ren_rate;
            ren_resampler = StreamingResampler::new(
                ren_rate,
                INTERNAL_SAMPLE_RATE,
                1,
                ((ren_rate as usize) / 10).max(2048),
            );
        }

        let session_now = wake_gate.session_connected.load(Ordering::Acquire);
        let whisper_down = whisper_active.load(Ordering::Relaxed);
        let ptt_down = ptt_active.load(Ordering::Relaxed) || whisper_down;
        let ptt_idle = tx_cfg.transmit_mode == TransmitMode::PushToTalk && !ptt_down;
        let effective_muted = wake_gate.self_muted.load(Ordering::Acquire)
            || push_to_mute.load(Ordering::Relaxed)
            || server_tx_blocked.load(Ordering::Relaxed);
        let loopback_now = loopback_active.load(Ordering::Relaxed);
        let mic_preview_now = wake_gate.mic_preview.load(Ordering::Acquire);
        let enroll_now = wake_gate.enroll_active.load(Ordering::Acquire) || pending_enroll;
        let pipe_transmitting = pipeline.as_ref().is_some_and(TxPipeline::is_transmitting);
        let idle_skip = (!session_now || effective_muted || ptt_idle)
            && !pipe_transmitting
            && !loopback_now
            && !mic_preview_now
            && !enroll_now
            && post_enroll_hold_frames == 0;

        if (!session_now || effective_muted)
            && !loopback_now
            && !mic_preview_now
            && !enroll_now
            && post_enroll_hold_frames == 0
            && !pipe_transmitting
        {
            if pipeline.is_some()
                && muted_idle_since.get_or_insert_with(Instant::now).elapsed()
                    >= Duration::from_secs(15)
            {
                pipeline = None;
                wake_gate.tx_in_flight.store(false, Ordering::Release);
                crate::trim_process_memory();
            }
        } else {
            muted_idle_since = None;
        }

        // Drain loopback render reference (only resample/feed AEC3 when TX pipeline actually runs it)
        let ren_avail = render_rx.slots().min(2048);
        if ren_avail > 0
            && let Ok(chunk) = render_rx.read_chunk(ren_avail)
        {
            if tx_cfg.enable_aec3
                && ((session_now && !effective_muted && !ptt_idle)
                    || loopback_now
                    || mic_preview_now
                    || enroll_now)
            {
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

        // Drain capture microphone input (skip resampling and DSP entirely while offline/muted/PTT-idle)
        let cap_avail = capture_rx.slots().min(2048);
        if cap_avail > 0
            && let Ok(chunk) = capture_rx.read_chunk(cap_avail)
        {
            if idle_skip {
                cap_resampler.reset();
            } else {
                let (s1, s2) = chunk.as_slices();
                cap_resampler.push_interleaved(s1);
                if !s2.is_empty() {
                    cap_resampler.push_interleaved(s2);
                }
            }
            chunk.commit_all();
        }

        if idle_skip && !tx_cleared {
            diagnostics.set_tx_state(0.0, false, false, false);
            diagnostics.clear_tx_processed();
            net_tx_active.store(false, Ordering::Release);
            tx_cleared = true;
        }

        let mut processed_any = false;
        if pipeline.is_some() || !idle_skip {
            let pipe = match pipeline.as_mut() {
                Some(p) => p,
                None => match TxPipeline::new(tx_cfg.clone()) {
                    Ok(mut p) => {
                        p.set_packet_loss_hint(last_loss_hint);
                        if pending_enroll || wake_gate.enroll_active.load(Ordering::Acquire) {
                            p.start_voiceprint_enroll();
                            pending_enroll = false;
                        }
                        if tx_cfg.denoise_strength.is_enabled() {
                            crate::trim_process_memory();
                        }
                        pipeline.insert(p)
                    }
                    Err(e) => {
                        tracing::error!("TX pipeline init error: {e}");
                        return;
                    }
                },
            };

            if (pending_enroll || wake_gate.enroll_active.load(Ordering::Acquire))
                && !pipe.is_voiceprint_enrolling()
                && post_enroll_hold_frames == 0
            {
                pipe.start_voiceprint_enroll();
                pending_enroll = false;
            }

            // Lock render reference 1:1 with each 10 ms capture frame for tight AEC3 alignment
            while cap_resampler.pop_exact(&mut frame_cap) {
                processed_any = true;
                let sess_live = wake_gate.session_connected.load(Ordering::Acquire);
                let whisper_now = whisper_active.load(Ordering::Relaxed);
                let ptt = ptt_active.load(Ordering::Relaxed) || whisper_now;
                let muted_now = wake_gate.self_muted.load(Ordering::Acquire)
                    || push_to_mute.load(Ordering::Relaxed)
                    || server_tx_blocked.load(Ordering::Relaxed);
                let preview_now = wake_gate.mic_preview.load(Ordering::Acquire);
                let loop_now = loopback_active.load(Ordering::Relaxed);
                if (pending_enroll || wake_gate.enroll_active.load(Ordering::Acquire))
                    && !pipe.is_voiceprint_enrolling()
                    && post_enroll_hold_frames == 0
                {
                    pipe.start_voiceprint_enroll();
                    pending_enroll = false;
                }
                let enrolling_now = pipe.is_voiceprint_enrolling();
                let hold_now = post_enroll_hold_frames > 0;
                if hold_now {
                    post_enroll_hold_frames -= 1;
                }
                let ptt_is_idle = tx_cfg.transmit_mode == TransmitMode::PushToTalk && !ptt;
                let frame_idle = (!sess_live || muted_now || ptt_is_idle)
                    && !loop_now
                    && !preview_now
                    && !enrolling_now
                    && !hold_now;
                if frame_idle && !pipe.is_transmitting() {
                    cap_resampler.reset();
                    prev_suppressed_tx = false;
                    prev_loopback_tx = false;
                    break;
                }
                tx_cleared = false;
                if tx_cfg.enable_aec3
                    && ((sess_live && !muted_now && !ptt_is_idle)
                        || loop_now
                        || preview_now
                        || enrolling_now
                        || hold_now)
                    && ren_resampler.pop_exact(&mut frame_ren)
                {
                    pipe.feed_render_10ms(&frame_ren);
                }
                let target_now = if whisper_now { 1u8 } else { 0u8 };
                let suppress_net_tx = !loop_now
                    && (!sess_live || muted_now || enrolling_now || hold_now || (preview_now && ptt_is_idle));
                let pipe_ptt = ptt || loop_now || (preview_now && ptt_is_idle);
                let pipe_muted = (muted_now || !sess_live) && !loop_now && !preview_now;
                let skip_encode = !loop_now && suppress_net_tx;
                let allow_exit_term = !prev_suppressed_tx && !prev_loopback_tx && sess_live;
                if let Some(pkt) = pipe.process_capture_10ms_ex(
                    &frame_cap,
                    pipe_ptt,
                    pipe_muted,
                    target_now,
                    skip_encode,
                    Some(&diagnostics),
                ) {
                    let send_pkt =
                        loop_now || !suppress_net_tx || (pkt.is_last && allow_exit_term);
                    if send_pkt {
                        let _ = opus_tx.try_send(pkt);
                    }
                    while let Some(extra) = pipe.take_pending_packet() {
                        if loop_now || !suppress_net_tx {
                            let _ = opus_tx.try_send(extra);
                        }
                    }
                } else {
                    while pipe.take_pending_packet().is_some() {}
                }
                prev_suppressed_tx = suppress_net_tx;
                prev_loopback_tx = loop_now;
                if let Some(vp) = pipe.take_completed_voiceprint() {
                    let ref_pcm_16k = pipe.take_completed_voiceprint_ref_pcm();
                    post_enroll_hold_frames = 35; // Keep TX muted for 350 ms after enroll finishes
                    wake_gate.enroll_active.store(false, Ordering::Release);
                    let _ = engine_tx.send(EngineCmd::VoiceprintEnrolled {
                        profile: Box::new(vp),
                        ref_pcm_16k,
                    });
                }
                if recording_flag.load(Ordering::Relaxed)
                    && sess_live
                    && !loop_now
                    && !muted_now
                    && !enrolling_now
                    && !hold_now
                    && !ptt_is_idle
                    && diagnostics.is_tx_active()
                    && rec_tx_prod.slots() >= FRAME_SAMPLES_10MS
                    && let Ok(mut chunk) = rec_tx_prod.write_chunk(FRAME_SAMPLES_10MS)
                {
                    let proc_samples = pipe.last_processed_10ms();
                    let (s1, s2) = chunk.as_mut_slices();
                    let n1 = s1.len();
                    s1.copy_from_slice(&proc_samples[..n1]);
                    if !s2.is_empty() {
                        s2.copy_from_slice(&proc_samples[n1..]);
                    }
                    chunk.commit_all();
                }
            }
            if tx_cfg.enable_aec3
                && ((session_now && !effective_muted && !ptt_idle)
                    || loopback_now
                    || mic_preview_now
                    || enroll_now)
            {
                while ren_resampler.available_samples() > FRAME_SAMPLES_10MS * 2
                    && ren_resampler.pop_exact(&mut frame_ren)
                {
                    pipe.feed_render_10ms(&frame_ren);
                }
            }
            wake_gate
                .tx_in_flight
                .store(pipe.is_transmitting(), Ordering::Release);
        } else {
            wake_gate.tx_in_flight.store(false, Ordering::Release);
        }

        let silent_alert_now = diagnostics.capture_silent_alert();
        if silent_alert_now != prev_silent_alert {
            prev_silent_alert = silent_alert_now;
            notify_structural(&snapshot_version, &ui_notify);
        }

        let sess_now = wake_gate.session_connected.load(Ordering::Acquire);
        let whisper_now = whisper_active.load(Ordering::Relaxed);
        let ptt_now = ptt_active.load(Ordering::Relaxed) || whisper_now;
        let muted_now = wake_gate.self_muted.load(Ordering::Acquire)
            || push_to_mute.load(Ordering::Relaxed)
            || server_tx_blocked.load(Ordering::Relaxed);
        let enrolling_now = wake_gate.enroll_active.load(Ordering::Acquire);
        let preview_now = wake_gate.mic_preview.load(Ordering::Acquire);
        let loop_now = loopback_active.load(Ordering::Relaxed);
        let ptt_is_idle = tx_cfg.transmit_mode == TransmitMode::PushToTalk && !ptt_now;
        let speaking_now = sess_now
            && !muted_now
            && !enrolling_now
            && !loop_now
            && post_enroll_hold_frames == 0
            && !(preview_now && ptt_is_idle)
            && !ptt_is_idle
            && diagnostics.is_tx_active();
        net_tx_active.store(speaking_now, Ordering::Release);
        let whispering_now = speaking_now && whisper_now;
        if speaking_now != prev_self_speaking || whispering_now != prev_self_whispering {
            prev_self_speaking = speaking_now;
            prev_self_whispering = whispering_now;
            if let Ok(mut s) = snapshot.write() {
                s.whisper_active = whisper_now;
                if let Some(sid) = s.own_session
                    && let Some(me) = s.users.get_mut(&sid)
                {
                    me.is_speaking = speaking_now;
                    me.is_whispering = whispering_now;
                }
            }
            notify_structural(&snapshot_version, &ui_notify);
        }

        if !processed_any {
            let sleep_ms = if pipeline.is_none() && idle_skip {
                500
            } else if idle_skip {
                100
            } else {
                15
            };
            // Unparked immediately by WASAPI capture thread or config/control changes
            thread::park_timeout(Duration::from_millis(sleep_ms));
        }
    }
}

// =========================================================================
// RX Spatial Mixer Thread
// =========================================================================
#[allow(clippy::too_many_arguments)]
fn apply_mixer_message(
    msg: MixerMessage,
    mixer: &mut SpatialMixer,
    playback_tx: &mut Option<rtrb::Producer<f32>>,
    playback_ready: &mut Option<Arc<AtomicBool>>,
    playback_wait_since: &mut Option<Instant>,
    cue_stall_since: &mut Option<Instant>,
    tail_flush_frames: &mut u8,
    out_resampler: &mut StreamingResampler,
    cue_player: &mut mumble_dsp::CuePlayer,
    cue_volume: &mut f32,
    recorder: &mut Option<mumble_dsp::WavRecorder>,
    recording_flag: &Arc<AtomicBool>,
    snapshot: &Arc<RwLock<UiSnapshot>>,
    snapshot_version: &Arc<AtomicU64>,
    ui_notify: &UiNotifyCallback,
) -> bool {
    match msg {
        MixerMessage::Packet(pkt, listener_gain) => {
            mixer.push_voice_packet_ex(
                pkt.session,
                pkt.seq,
                pkt.payload,
                pkt.is_last,
                u8::from(pkt.whisper.is_some()),
                listener_gain,
            );
        }
        MixerMessage::RemoveUser(sid) => mixer.remove_user(sid),
        MixerMessage::ClearAllTracks => {
            let had_tracks = mixer.has_warm_tracks();
            mixer.clear_all();
            if had_tracks {
                crate::trim_process_memory();
            }
        }
        MixerMessage::SetServerPriority(sid, p) => mixer.set_server_priority(sid, p),
        MixerMessage::SetUserPrefs(sid, prefs) => mixer.set_user_prefs(sid, prefs),
        MixerMessage::SyncChannelRoster(sessions) => mixer.set_channel_roster(&sessions),
        MixerMessage::ResetUserLufs(sid) => mixer.reset_user_lufs(sid),
        MixerMessage::UpdateConfig(cfg) => mixer.update_config(cfg),
        MixerMessage::SetCueVolume(vol) => {
            *cue_volume = vol.clamp(0.0, 1.5);
        }
        MixerMessage::SetCustomCue(kind, samples) => {
            cue_player.set_custom_clip(kind, samples);
        }
        MixerMessage::PlayCue(kind) => {
            if playback_tx.is_some() && *cue_volume > 0.001 {
                cue_player.trigger(kind, *cue_volume);
            }
        }
        MixerMessage::PlayCueOneshot(samples, vol) => {
            if playback_tx.is_some() && vol > 0.001 {
                cue_player.trigger_oneshot(samples, vol.clamp(0.0, 1.5));
            }
        }
        MixerMessage::StartRecording(rec) => {
            if let Some(prev) = recorder.take() {
                let _ = prev.stop();
            }
            *recorder = Some(*rec);
            recording_flag.store(true, Ordering::Release);
        }
        MixerMessage::StopRecording => {
            let stopped_path = if let Some(rec) = recorder.take() {
                let p = rec.path().display().to_string();
                let _ = rec.stop();
                Some(p)
            } else {
                None
            };
            if let Some(ref stopped) = stopped_path {
                if let Ok(mut s) = snapshot.write()
                    && s.recording_active
                    && s.recording_path.as_deref() == Some(stopped.as_str())
                {
                    s.recording_active = false;
                    recording_flag.store(false, Ordering::Release);
                }
                push_system_log(snapshot, "Recording saved.");
                notify_structural(snapshot_version, ui_notify);
            }
        }
        MixerMessage::LoopbackPacket { seq, payload, is_last } => {
            mixer.push_voice_packet(mumble_dsp::LOOPBACK_SESSION_ID, seq, payload, is_last);
        }
        MixerMessage::StopLoopback => mixer.remove_user(mumble_dsp::LOOPBACK_SESSION_ID),
        MixerMessage::SwapPlayback(next) => {
            match next {
                Some((tx, ready)) => {
                    *playback_tx = Some(tx);
                    *playback_ready = Some(ready);
                }
                None => {
                    cue_player.clear();
                    *playback_tx = None;
                    *playback_ready = None;
                }
            }
            *playback_wait_since = None;
            *cue_stall_since = None;
            *tail_flush_frames = 0;
            out_resampler.reset();
        }
        MixerMessage::Shutdown => {
            if let Some(rec) = recorder.take() {
                let _ = rec.stop();
            }
            return false;
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn rx_mixer_thread_main(
    msg_rx: Receiver<MixerMessage>,
    mut rec_tx_cons: rtrb::Consumer<f32>,
    recording_flag: Arc<AtomicBool>,
    diagnostics: Arc<AtomicAudioDiagnostics>,
    net_tx_active: Arc<AtomicBool>,
    snapshot: Arc<RwLock<UiSnapshot>>,
    snapshot_version: Arc<AtomicU64>,
    ui_notify: UiNotifyCallback,
    initial_cfg: MixerConfig,
    initial_cue_volume: f32,
    shutdown: Arc<AtomicBool>,
) {
    let mut mixer = SpatialMixer::new(initial_cfg);
    let mut playback_tx: Option<rtrb::Producer<f32>> = None;
    let mut playback_ready: Option<Arc<AtomicBool>> = None;
    let mut playback_wait_since: Option<Instant> = None;
    let mut cue_stall_since: Option<Instant> = None;
    let mut tail_flush_frames: u8 = 0;
    let mut play_rate = diagnostics.playback_sample_rate();
    let mut out_resampler = StreamingResampler::new(INTERNAL_SAMPLE_RATE, play_rate, 2, 4_096);
    let mut cue_player = mumble_dsp::CuePlayer::new();
    let mut cue_volume = initial_cue_volume.clamp(0.0, 1.5);
    let mut recorder: Option<mumble_dsp::WavRecorder> = None;

    let mut stereo_48k = [0.0f32; FRAME_SAMPLES_20MS];
    let mut rec_stereo = [0.0f32; FRAME_SAMPLES_20MS];
    let mut tx_rec_mono = [0.0f32; FRAME_SAMPLES_10MS];
    let mut out_scratch = [0.0f32; 16_384];
    let mut telemetry_scratch: Vec<RxTrackTelemetry> = Vec::with_capacity(32);
    let mut had_remote_telemetry = false;
    let mut tick_count: u64 = 0;
    let mut was_idle = true;
    let mut hi_res_timer: Option<HighResTimerGuard> = None;
    let mut next_tick = Instant::now();

    while !shutdown.load(Ordering::Acquire) {
        let has_audio_work = mixer.has_pending_work() || cue_player.is_active();
        let playback_need_work = playback_tx.is_some() && (has_audio_work || tail_flush_frames > 0);
        if !playback_need_work && recorder.is_none() {
            let stale = rec_tx_cons.slots();
            if stale > 0
                && let Ok(chunk) = rec_tx_cons.read_chunk(stale)
            {
                chunk.commit_all();
            }
            was_idle = true;
            hi_res_timer = None;
            let wait_res = if playback_tx.is_none() || !mixer.has_warm_tracks() {
                msg_rx
                    .recv()
                    .map_err(|_| crossbeam_channel::RecvTimeoutError::Disconnected)
            } else {
                msg_rx.recv_timeout(Duration::from_secs(5))
            };
            match wait_res {
                Ok(msg) => {
                    if !apply_mixer_message(
                        msg,
                        &mut mixer,
                        &mut playback_tx,
                        &mut playback_ready,
                        &mut playback_wait_since,
                        &mut cue_stall_since,
                        &mut tail_flush_frames,
                        &mut out_resampler,
                        &mut cue_player,
                        &mut cue_volume,
                        &mut recorder,
                        &recording_flag,
                        &snapshot,
                        &snapshot_version,
                        &ui_notify,
                    ) {
                        break;
                    }
                }
                Err(crossbeam_channel::RecvTimeoutError::Timeout) => {
                    let had_tracks = mixer.has_warm_tracks();
                    mixer.sweep_idle_tracks();
                    if had_tracks && !mixer.has_warm_tracks() {
                        crate::trim_process_memory();
                    }
                    continue;
                }
                Err(crossbeam_channel::RecvTimeoutError::Disconnected) => break,
            }
        }

        while let Ok(msg) = msg_rx.try_recv() {
            if !apply_mixer_message(
                msg,
                &mut mixer,
                &mut playback_tx,
                &mut playback_ready,
                &mut playback_wait_since,
                &mut cue_stall_since,
                &mut tail_flush_frames,
                &mut out_resampler,
                &mut cue_player,
                &mut cue_volume,
                &mut recorder,
                &recording_flag,
                &snapshot,
                &snapshot_version,
                &ui_notify,
            ) {
                return;
            }
        }

        let has_audio_work = mixer.has_pending_work() || cue_player.is_active();
        let playback_need_work = playback_tx.is_some() && (has_audio_work || tail_flush_frames > 0);
        if !playback_need_work && recorder.is_none() {
            was_idle = true;
            hi_res_timer = None;
            continue;
        }

        // Wait until WASAPI playback thread finishes COM/device init and publishes its real sample rate
        // before mixing sample 0 of any cue or voice stream (prevents cold-start cue truncation).
        if playback_tx.as_ref().is_some_and(|p| !p.is_abandoned())
            && playback_ready
                .as_ref()
                .is_some_and(|r| !r.load(Ordering::Acquire))
            && has_audio_work
            && playback_wait_since
                .get_or_insert_with(Instant::now)
                .elapsed()
                < Duration::from_millis(800)
        {
            match msg_rx.recv_timeout(Duration::from_millis(5)) {
                Ok(msg) => {
                    if !apply_mixer_message(
                        msg,
                        &mut mixer,
                        &mut playback_tx,
                        &mut playback_ready,
                        &mut playback_wait_since,
                        &mut cue_stall_since,
                        &mut tail_flush_frames,
                        &mut out_resampler,
                        &mut cue_player,
                        &mut cue_volume,
                        &mut recorder,
                        &recording_flag,
                        &snapshot,
                        &snapshot_version,
                        &ui_notify,
                    ) {
                        return;
                    }
                }
                Err(crossbeam_channel::RecvTimeoutError::Timeout) => {}
                Err(crossbeam_channel::RecvTimeoutError::Disconnected) => return,
            }
            continue;
        }
        playback_wait_since = None;

        let cur_play_rate = diagnostics.playback_sample_rate();
        if cur_play_rate != play_rate && cur_play_rate >= 8_000 {
            play_rate = cur_play_rate;
            out_resampler = StreamingResampler::new(INTERNAL_SAMPLE_RATE, play_rate, 2, 4_096);
        }

        if was_idle {
            was_idle = false;
            if hi_res_timer.is_none() {
                hi_res_timer = Some(HighResTimerGuard::enter());
            }
            tick_count = 0;
            next_tick = Instant::now();
            // Pre-fill 20 ms silence lead-in directly so WASAPI starts smoothly without draining jitter cushion
            if let Some(play_tx) = playback_tx.as_mut()
                && !play_tx.is_abandoned()
            {
                let lead_in_samples = ((play_rate as usize * 20) / 1000) * 2;
                let current_queued = play_tx.buffer().capacity().saturating_sub(play_tx.slots());
                let missing = lead_in_samples.saturating_sub(current_queued);
                let to_fill = (missing.min(play_tx.slots()).min(out_scratch.len()) / 2) * 2;
                if to_fill > 0 {
                    out_scratch[..to_fill].fill(0.0);
                    if let Ok(mut chunk) = play_tx.write_chunk(to_fill) {
                        let (s1, s2) = chunk.as_mut_slices();
                        let n1 = s1.len();
                        s1.copy_from_slice(&out_scratch[..n1]);
                        if !s2.is_empty() {
                            s2.copy_from_slice(&out_scratch[n1..to_fill]);
                        }
                        chunk.commit_all();
                    }
                }
            }
        }

        // Wait until next 10 ms tick while continuing to ingest arriving network/control messages immediately
        while Instant::now() < next_tick {
            match msg_rx.recv_deadline(next_tick) {
                Ok(msg) => {
                    if !apply_mixer_message(
                        msg,
                        &mut mixer,
                        &mut playback_tx,
                        &mut playback_ready,
                        &mut playback_wait_since,
                        &mut cue_stall_since,
                        &mut tail_flush_frames,
                        &mut out_resampler,
                        &mut cue_player,
                        &mut cue_volume,
                        &mut recorder,
                        &recording_flag,
                        &snapshot,
                        &snapshot_version,
                        &ui_notify,
                    ) {
                        return;
                    }
                }
                Err(crossbeam_channel::RecvTimeoutError::Timeout) => break,
                Err(crossbeam_channel::RecvTimeoutError::Disconnected) => return,
            }
        }

        let cur_play_rate = diagnostics.playback_sample_rate();
        if cur_play_rate != play_rate && cur_play_rate >= 8_000 {
            play_rate = cur_play_rate;
            out_resampler = StreamingResampler::new(INTERNAL_SAMPLE_RATE, play_rate, 2, 16_384);
        }

        if playback_tx.is_none() && recorder.is_none() {
            was_idle = true;
            hi_res_timer = None;
            continue;
        }
        if playback_tx.is_some()
            && !mixer.has_pending_work()
            && !cue_player.is_active()
            && tail_flush_frames == 0
            && recorder.is_none()
        {
            was_idle = true;
            hi_res_timer = None;
            continue;
        }

        let low_water = ((play_rate as usize * 18) / 1000) * 2;
        let high_water = ((play_rate as usize * 48) / 1000) * 2;
        let overflow_water = ((play_rate as usize * 80) / 1000) * 2;
        let (abandoned, current_queued, play_cap) = match playback_tx.as_ref() {
            Some(play_tx) => {
                let cap = play_tx.buffer().capacity();
                (
                    play_tx.is_abandoned(),
                    cap.saturating_sub(play_tx.slots()),
                    cap,
                )
            }
            None => (true, 0, 0),
        };
        let cue_overflow = (((play_rate as usize * 350) / 1000) * 2)
            .min(play_cap.saturating_mul(3) / 4)
            .max(overflow_water);
        let active_cue_or_tail = cue_player.is_active() || tail_flush_frames > 0;
        let effective_overflow = if active_cue_or_tail {
            cue_overflow
        } else {
            overflow_water
        };

        if !abandoned && current_queued > effective_overflow && active_cue_or_tail {
            if cue_stall_since
                .get_or_insert_with(Instant::now)
                .elapsed()
                < Duration::from_millis(500)
            {
                let step = Duration::from_millis(10);
                next_tick += step;
                if Instant::now().saturating_duration_since(next_tick) > Duration::from_millis(50) {
                    next_tick = Instant::now() + step;
                }
                continue;
            }
        } else if current_queued <= effective_overflow {
            cue_stall_since = None;
        }

        if abandoned || mixer.has_pending_work() || cue_player.is_active() || recorder.is_some() {
            if mixer.has_pending_work() || cue_player.is_active() {
                tail_flush_frames = 4;
            }
            mixer.set_self_tx_active(net_tx_active.load(Ordering::Relaxed));
            mixer.mix_10ms(&mut stereo_48k);

            if let Some(rec) = recorder.as_mut() {
                rec_stereo.copy_from_slice(&stereo_48k);
                let avail_tx = rec_tx_cons.slots();
                let pop_tx = avail_tx.min(FRAME_SAMPLES_10MS);
                if pop_tx > 0
                    && let Ok(chunk) = rec_tx_cons.read_chunk(pop_tx)
                {
                    let (s1, s2) = chunk.as_slices();
                    let n1 = s1.len();
                    tx_rec_mono[..n1].copy_from_slice(s1);
                    if !s2.is_empty() {
                        tx_rec_mono[n1..pop_tx].copy_from_slice(s2);
                    }
                    chunk.commit_all();
                    for (i, &m) in tx_rec_mono[..pop_tx].iter().enumerate() {
                        rec_stereo[i * 2] = (rec_stereo[i * 2] + m).clamp(-1.0, 1.0);
                        rec_stereo[i * 2 + 1] = (rec_stereo[i * 2 + 1] + m).clamp(-1.0, 1.0);
                    }
                }
                if let Err(err) = rec.write_stereo_f32(&rec_stereo) {
                    tracing::warn!("WAV recording write failed: {err}");
                    recorder = None;
                    recording_flag.store(false, Ordering::Release);
                    if let Ok(mut s) = snapshot.write() {
                        s.recording_active = false;
                    }
                    push_system_log(&snapshot, &format!("Recording stopped on write error: {err}"));
                    notify_structural(&snapshot_version, &ui_notify);
                }
            } else {
                let stale = rec_tx_cons.slots();
                if stale > 0
                    && let Ok(chunk) = rec_tx_cons.read_chunk(stale)
                {
                    chunk.commit_all();
                }
            }

            // Mix local UI sound cues ONLY after recording so cues stay out of saved WAV files.
            cue_player.mix_into_stereo_10ms(&mut stereo_48k);
            diagnostics.observe_output_stereo(&stereo_48k);

            if let Some(play_tx) = playback_tx.as_mut()
                && !abandoned
                && current_queued <= effective_overflow
            {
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
            } else if !abandoned && current_queued > effective_overflow {
                out_resampler.reset();
            }

            tick_count = tick_count.wrapping_add(1);
            if tick_count == 1
                || tick_count.is_multiple_of(4)
                || (!mixer.has_pending_work() && !cue_player.is_active())
            {
                mixer.collect_telemetry(&mut telemetry_scratch);
                let has_tele = !telemetry_scratch.is_empty();
                if has_tele || had_remote_telemetry {
                    had_remote_telemetry = has_tele;
                    let mut changed = false;
                    if let Ok(mut snap) = snapshot.write() {
                        for u in snap.users.values_mut() {
                            if u.is_self {
                                continue;
                            }
                            if let Some(t) =
                                telemetry_scratch.iter().find(|t| t.session_id == u.session)
                            {
                                if u.is_speaking != t.is_speaking
                                    || u.is_whispering != t.is_whispering
                                {
                                    changed = true;
                                }
                                u.is_speaking = t.is_speaking;
                                u.is_whispering = t.is_whispering;
                                u.rms_db = t.rms_db;
                                u.lufs_gain_db = t.lufs_gain_db;
                                u.lufs_frozen = t.lufs_frozen;
                                u.in_comfort_window = t.in_comfort_window;
                                u.ns_active = t.ns_active;
                                u.ns_suspended = t.ns_suspended;
                                u.spatial_pan = t.spatial_pan;
                            } else if u.is_speaking
                                || u.is_whispering
                                || u.rms_db > -95.0
                                || u.ns_active
                                || !u.ns_suspended
                                || u.spatial_pan.abs() > 0.005
                                || !u.lufs_frozen
                            {
                                if u.is_speaking || u.is_whispering {
                                    changed = true;
                                }
                                u.is_speaking = false;
                                u.is_whispering = false;
                                u.rms_db = -96.0;
                                u.lufs_frozen = true;
                                u.ns_active = false;
                                u.ns_suspended = true;
                                u.spatial_pan = 0.0;
                                u.in_comfort_window = true;
                            }
                        }
                    }
                    if changed {
                        notify_structural(&snapshot_version, &ui_notify);
                    }
                }
            }
        } else if tail_flush_frames > 0 {
            tail_flush_frames -= 1;
            stereo_48k.fill(0.0);
            if let Some(play_tx) = playback_tx.as_mut()
                && !abandoned
                && current_queued <= effective_overflow
            {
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
            } else if !abandoned && current_queued > effective_overflow {
                out_resampler.reset();
            }
        }

        let step = if !abandoned && playback_tx.is_some() && current_queued < low_water {
            Duration::from_micros(9_000)
        } else if !abandoned && playback_tx.is_some() && current_queued > high_water {
            Duration::from_micros(11_000)
        } else {
            Duration::from_millis(10)
        };
        next_tick += step;
        if Instant::now().saturating_duration_since(next_tick) > Duration::from_millis(50) {
            next_tick = Instant::now() + step;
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
    wake_gate: &CaptureWakeGate,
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
                wake_gate: Some(wake_gate.clone()),
            },
            Arc::clone(diagnostics),
        );
        let _ = tx_swap_tx.send(Some((new_ch.capture_rx, new_ch.render_rx)));
        if let Some(t) = tx_wake {
            t.unpark();
        }
        let _ = mixer_tx.send(MixerMessage::SwapPlayback(Some((
            new_ch.playback_tx,
            new_ch.playback_ready,
        ))));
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
        diagnostics.clear_tx_processed();
        audio_active.store(false, Ordering::Release);
        notify_structural(snapshot_version, ui_notify);
    }
}

enum AsyncTaskResult {
    RichImageEncoded {
        target: ChatMessageTarget,
        clean_text: String,
        res: Result<(String, Vec<Arc<ChatImage>>), String>,
    },
    DevicesRefreshed(crate::model::AudioDeviceList),
}

fn resolve_outgoing_target(
    target: ChatMessageTarget,
    st: &ServerState,
    config: &Arc<Mutex<AppConfig>>,
    snapshot: &Arc<RwLock<UiSnapshot>>,
) -> (String, Option<u32>, TextTarget, crate::model::ChatTargetMode, String) {
    let own_name = st.own_user().map(|u| u.name.clone()).unwrap_or_else(|| {
        config
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .last_username
            .clone()
    });
    let (text_target, target_mode, target_label) = match target {
        ChatMessageTarget::Channel(channel_id) => {
            let target_ch = channel_id.unwrap_or_else(|| {
                snapshot
                    .read()
                    .ok()
                    .and_then(|s| s.own_channel_id)
                    .unwrap_or(0)
            });
            let ch_label = st
                .channels
                .get(&target_ch)
                .map(|c| format!("#{}", c.name))
                .unwrap_or_else(|| format!("#Channel {target_ch}"));
            (
                TextTarget::channel(target_ch),
                crate::model::ChatTargetMode::Channel,
                ch_label,
            )
        }
        ChatMessageTarget::Tree(channel_id) => {
            let ch_name = st
                .channels
                .get(&channel_id)
                .map(|c| c.name.clone())
                .unwrap_or_else(|| format!("Channel {channel_id}"));
            (
                TextTarget {
                    sessions: Vec::new(),
                    channels: Vec::new(),
                    trees: vec![channel_id],
                },
                crate::model::ChatTargetMode::Tree,
                format!("Tree: #{ch_name}"),
            )
        }
        ChatMessageTarget::DirectUser(session) => {
            let peer_name = st
                .users
                .get(&session)
                .map(|u| u.name.clone())
                .unwrap_or_else(|| format!("Session {session}"));
            (
                TextTarget {
                    sessions: vec![session],
                    channels: Vec::new(),
                    trees: Vec::new(),
                },
                crate::model::ChatTargetMode::DirectUser,
                format!("DM -> {peer_name}"),
            )
        }
    };
    (own_name, st.session, text_target, target_mode, target_label)
}

#[allow(clippy::too_many_arguments)]
fn send_preencoded_rich_image(
    target: ChatMessageTarget,
    clean_text: &str,
    wire_html: &str,
    decoded_imgs: Vec<Arc<ChatImage>>,
    active: Option<&ActiveSession>,
    config: &Arc<Mutex<AppConfig>>,
    snapshot: &Arc<RwLock<UiSnapshot>>,
    snapshot_version: &Arc<AtomicU64>,
    ui_notify: &UiNotifyCallback,
) {
    let Some(sess) = active else {
        push_system_log(snapshot, "Not connected to a server.");
        notify_structural(snapshot_version, ui_notify);
        return;
    };
    let st = sess.handle.state();
    let (own_name, own_session, text_target, target_mode, target_label) =
        resolve_outgoing_target(target, &st, config, snapshot);
    let out_links = extract_rich_links(clean_text);
    match sess.handle.send_text(&text_target, wire_html) {
        Ok(()) => {
            if let Ok(mut s) = snapshot.write() {
                s.chat_log.push(ChatEntry {
                    timestamp: now_hms(),
                    sender: own_name,
                    sender_session: own_session,
                    is_self: true,
                    text: clean_text.to_owned(),
                    is_system: false,
                    target_mode,
                    target_label,
                    inline_images: decoded_imgs,
                    links: out_links,
                });
                trim_chat_log(&mut s.chat_log);
                s.chat_seq = s.chat_seq.saturating_add(1);
            }
            notify_structural(snapshot_version, ui_notify);
        }
        Err(e) => {
            tracing::warn!("Failed to send image message: {e}");
            push_system_log(snapshot, &format!("Failed to send image: {e}"));
            notify_structural(snapshot_version, ui_notify);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_send_rich_message(
    target: ChatMessageTarget,
    text: String,
    images: Vec<Vec<u8>>,
    active: Option<&ActiveSession>,
    config: &Arc<Mutex<AppConfig>>,
    snapshot: &Arc<RwLock<UiSnapshot>>,
    snapshot_version: &Arc<AtomicU64>,
    ui_notify: &UiNotifyCallback,
) {
    let clean_text = text.trim();
    if clean_text.is_empty() && images.is_empty() {
        return;
    }
    let Some(sess) = active else {
        if !images.is_empty() {
            push_system_log(snapshot, "Not connected to a server.");
            notify_structural(snapshot_version, ui_notify);
        }
        return;
    };

    let (allow_html, max_msg_len, max_img_len) = snapshot
        .read()
        .ok()
        .and_then(|s| {
            s.server_info.as_ref().map(|si| {
                (
                    si.allow_html,
                    si.max_message_length,
                    si.max_image_message_length.unwrap_or(131_072),
                )
            })
        })
        .unwrap_or((true, None, 131_072));

    let st = sess.handle.state();
    let (own_name, own_session, text_target, target_mode, target_label) =
        resolve_outgoing_target(target, &st, config, snapshot);
    let out_links = extract_rich_links(clean_text);

    if !images.is_empty() {
        match encode_chat_images_html(&images, clean_text, allow_html, max_img_len as usize) {
            Err(reason) => {
                push_system_log(snapshot, &format!("Image not sent: {reason}"));
                notify_structural(snapshot_version, ui_notify);
            }
            Ok((wire_html, decoded_imgs)) => {
                send_preencoded_rich_image(
                    target,
                    clean_text,
                    &wire_html,
                    decoded_imgs,
                    Some(sess),
                    config,
                    snapshot,
                    snapshot_version,
                    ui_notify,
                );
            }
        }
    } else {
        let mut wire_html = format_outgoing_text_html(clean_text, allow_html);
        if let Some(limit) = max_msg_len.filter(|&l| l > 0) {
            if wire_html.chars().count() > limit as usize
                && allow_html
                && clean_text.chars().count() <= limit as usize
            {
                wire_html = clean_text.to_owned();
            }
            let char_len = wire_html.chars().count();
            if char_len > limit as usize {
                push_system_log(
                    snapshot,
                    &format!(
                        "Message not sent: exceeds server length limit ({char_len} / {limit} chars)."
                    ),
                );
                notify_structural(snapshot_version, ui_notify);
                return;
            }
        }
        match sess.handle.send_text(&text_target, &wire_html) {
            Ok(()) => {
                if let Ok(mut s) = snapshot.write() {
                    s.chat_log.push(ChatEntry {
                        timestamp: now_hms(),
                        sender: own_name,
                        sender_session: own_session,
                        is_self: true,
                        text: clean_text.to_owned(),
                        is_system: false,
                        target_mode,
                        target_label,
                        inline_images: Vec::new(),
                        links: out_links,
                    });
                    trim_chat_log(&mut s.chat_log);
                    s.chat_seq = s.chat_seq.saturating_add(1);
                }
                notify_structural(snapshot_version, ui_notify);
            }
            Err(e) => {
                tracing::warn!("Failed to send text message: {e}");
                push_system_log(snapshot, &format!("Failed to send message: {e}"));
                notify_structural(snapshot_version, ui_notify);
            }
        }
    }
}

fn send_own_recording_state(sess: &ActiveSession, recording: bool) {
    if let Some(sid) = sess.handle.with_state(|s| s.session) {
        let _ = sess.handle.send_admin_user_state(
            mumble_client_protocol::proto::UserState {
                session: Some(sid),
                recording: Some(recording),
                ..Default::default()
            },
        );
    }
}

enum ConnectOutcome {
    Connected {
        req: PendingConnect,
        handle: Handle,
        proto_events: tokio_mpsc::UnboundedReceiver<Event>,
        voice_events: Option<tokio_mpsc::UnboundedReceiver<VoiceEvent>>,
        voice: Option<VoiceTransport>,
        seen_cert: Option<Box<ServerCert>>,
        used_force_tcp: bool,
    },
    CertificateRejected {
        req: PendingConnect,
        cert: Box<ServerCert>,
    },
    Failed {
        error: String,
        retryable: bool,
    },
}

#[allow(clippy::too_many_arguments)]
fn reset_session_state(
    active: &mut Option<ActiveSession>,
    proto_events: &mut Option<tokio_mpsc::UnboundedReceiver<Event>>,
    voice_events: &mut Option<tokio_mpsc::UnboundedReceiver<VoiceEvent>>,
    pending_tofu: &mut Option<PendingTofuState>,
    avatar_cache: &mut AvatarCacheMap,
    requested_avatar_hashes: &mut HashMap<String, Instant>,
    listener_volumes: &mut HashMap<u32, f32>,
    pending_listener_volumes: &mut HashMap<u32, (f32, Instant)>,
    pending_listening: &mut HashMap<u32, (bool, Instant)>,
    last_sent_mixer_prefs: &mut HashMap<u32, (UserRxPrefs, bool)>,
    live_volume_overrides: &mut HashMap<u32, (f32, Instant)>,
    session_channels: &mut HashMap<u32, u32>,
    last_channel_roster: &mut Vec<u32>,
    rich_cache: &mut RichParsedCache,
    recording_active: &mut bool,
    recording_flag: &AtomicBool,
    self_deaf: bool,
    effective_deaf: &AtomicBool,
    server_tx_blocked: &AtomicBool,
    server_rx_deaf: &AtomicBool,
    server_max_bw: &AtomicU32,
    tx_loss_hint: &AtomicI32,
    audio_cfg: &AudioSettings,
    mixer_tx: &Sender<MixerMessage>,
    snapshot: &Arc<RwLock<UiSnapshot>>,
    tx_wake: &Option<thread::Thread>,
    send_remote_rec_stop: bool,
) {
    if *recording_active {
        *recording_active = false;
        recording_flag.store(false, Ordering::Release);
        let _ = mixer_tx.send(MixerMessage::StopRecording);
        if send_remote_rec_stop && let Some(sess) = active.as_ref() {
            send_own_recording_state(sess, false);
        }
    } else {
        recording_flag.store(false, Ordering::Release);
    }
    if let Some(sess) = active.take() {
        sess.handle.disconnect();
    }
    *proto_events = None;
    *voice_events = None;
    *pending_tofu = None;
    avatar_cache.clear();
    requested_avatar_hashes.clear();
    listener_volumes.clear();
    pending_listener_volumes.clear();
    pending_listening.clear();
    last_sent_mixer_prefs.clear();
    live_volume_overrides.clear();
    session_channels.clear();
    last_channel_roster.clear();
    rich_cache.clear();
    server_tx_blocked.store(false, Ordering::Release);
    server_rx_deaf.store(false, Ordering::Release);
    effective_deaf.store(self_deaf, Ordering::Release);
    server_max_bw.store(0, Ordering::Release);
    tx_loss_hint.store(0, Ordering::Relaxed);
    if let Some(t) = tx_wake {
        t.unpark();
    }
    let _ = mixer_tx.send(MixerMessage::ClearAllTracks);
    let _ = mixer_tx.send(MixerMessage::UpdateConfig(mixer_cfg_from(audio_cfg, self_deaf)));
    if let Ok(mut s) = snapshot.write() {
        s.own_session = None;
        s.own_channel_id = None;
        s.root_permissions = None;
        s.transport = TransportKind::None;
        s.udp_rtt_ms = None;
        s.packet_loss_pct = 0.0;
        s.channels.clear();
        s.users.clear();
        s.server_info = None;
        s.user_stats = None;
        s.active_acl = None;
        s.acl_error = None;
        s.acl_user_names.clear();
        s.ban_list.clear();
        s.ban_list_seq = 0;
        s.ban_list_loaded = false;
        s.ban_list_loading = false;
        s.ban_list_error = None;
        s.registered_users.clear();
        s.registered_users_seq = 0;
        s.registered_users_loaded = false;
        s.registered_users_loading = false;
        s.registered_users_error = None;
        s.access_tokens.clear();
        s.context_actions.clear();
        s.pending_tofu = None;
        s.recording_active = false;
        for entry in &mut s.chat_log {
            for img in &mut entry.inline_images {
                if !img.raw_bytes.is_empty() {
                    *img = strip_image_raw_bytes(img);
                }
            }
        }
        enforce_chat_rgba_bytes_budget(&mut s.chat_log, 3 * 1024 * 1024);
    }
    crate::trim_process_memory();
}

#[derive(Debug, Default)]
struct ServerListQueryState {
    pending_user_list: bool,
    reg_mutation_in_flight: bool,
    preserve_reg_err_once: bool,
    pending_ban_list: bool,
    ban_mutation_in_flight: bool,
    preserve_ban_err_once: bool,
}

#[inline]
fn current_lang_zh(config: &Arc<Mutex<AppConfig>>) -> bool {
    matches!(
        config.lock().unwrap_or_else(|e| e.into_inner()).ui.language,
        crate::config::UiLanguage::Zh
    )
}

#[inline]
fn cue_hold_ms(clip_ms: u64, cold_start: bool) -> u64 {
    let margin = if cold_start { 420 } else { 260 };
    clip_ms.saturating_add(margin).clamp(420, 5_600)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChannelPresenceCue {
    Join,
    Leave,
}

fn channel_presence_cue_for_user_update(
    own_session: Option<u32>,
    own_channel_id: Option<u32>,
    user_session: u32,
    user_channel_id: u32,
    joined: bool,
    moved_from: Option<u32>,
) -> Option<ChannelPresenceCue> {
    if own_session == Some(user_session) {
        return None;
    }
    let own_ch = own_channel_id?;
    if joined {
        return (user_channel_id == own_ch).then_some(ChannelPresenceCue::Join);
    }
    if let Some(from_ch) = moved_from
        && from_ch != user_channel_id
    {
        if user_channel_id == own_ch {
            return Some(ChannelPresenceCue::Join);
        }
        if from_ch == own_ch {
            return Some(ChannelPresenceCue::Leave);
        }
    }
    None
}

fn channel_presence_cue_for_user_removed(
    own_session: Option<u32>,
    own_channel_id: Option<u32>,
    removed_session: u32,
    removed_channel_id: u32,
) -> Option<ChannelPresenceCue> {
    if own_session == Some(removed_session) {
        return None;
    }
    (own_channel_id == Some(removed_channel_id)).then_some(ChannelPresenceCue::Leave)
}

#[allow(clippy::too_many_arguments)]
async fn network_control_loop(
    config_dir: PathBuf,
    config: Arc<Mutex<AppConfig>>,
    snapshot: Arc<RwLock<UiSnapshot>>,
    snapshot_version: Arc<AtomicU64>,
    diagnostics: Arc<AtomicAudioDiagnostics>,
    audio_active: Arc<AtomicBool>,
    effective_deaf: Arc<AtomicBool>,
    self_voice: Arc<Mutex<SelfVoiceState>>,
    shared_preview_audio: Arc<Mutex<Option<AudioSettings>>>,
    loopback_active: Arc<AtomicBool>,
    whisper_active: Arc<AtomicBool>,
    server_tx_blocked: Arc<AtomicBool>,
    server_rx_deaf: Arc<AtomicBool>,
    recording_flag: Arc<AtomicBool>,
    server_max_bw: Arc<AtomicU32>,
    tx_loss_hint: Arc<AtomicI32>,
    wake_gate: CaptureWakeGate,
    ui_notify: UiNotifyCallback,
    mut cmd_rx: tokio_mpsc::UnboundedReceiver<EngineCmd>,
    mut tx_opus_rx: tokio_mpsc::Receiver<TxEncodedPacket>,
    mixer_tx: Sender<MixerMessage>,
    tx_cfg_tx: Sender<TxThreadMsg>,
    tx_swap_tx: Sender<Option<(rtrb::Consumer<f32>, rtrb::Consumer<f32>)>>,
    tx_wake: Option<thread::Thread>,
    shutdown: Arc<AtomicBool>,
) {
    let mut active: Option<ActiveSession> = None;
    let mut proto_events: Option<tokio_mpsc::UnboundedReceiver<Event>> = None;
    let mut voice_events: Option<tokio_mpsc::UnboundedReceiver<VoiceEvent>> = None;
    let mut in_flight_connect: Option<tokio::task::JoinHandle<ConnectOutcome>> = None;
    let mut pending_tofu: Option<PendingTofuState> = None;
    let mut next_prompt_id: u64 = 1;
    let read_self_voice = || {
        let st = self_voice.lock().unwrap_or_else(|e| e.into_inner());
        (st.self_muted, st.self_deaf)
    };
    let mut audio_preview = false;
    let mut enroll_active = false;
    let mut active_preview_audio: Option<AudioSettings> = None;
    let sync_live_preview = |preview: &Option<AudioSettings>| {
        if let Ok(mut slot) = shared_preview_audio.lock() {
            *slot = preview.clone();
        }
    };
    let mut stream_ctrl: Option<AudioStreamController> = None;
    let mut loopback_test = false;
    let mut loopback_seq: u64 = 0;
    let mut recording_active = false;
    let mut last_connect_req: Option<PendingConnect> = None;
    let mut user_requested_disconnect = false;
    let mut reconnect_deadline: Option<tokio::time::Instant> = None;
    let mut reconnect_attempts: u32 = 0;
    let mut cue_audio_deadline: Option<tokio::time::Instant> = None;
    let mut avatar_cache: AvatarCacheMap = HashMap::new();
    let mut avatar_cache_tick: u64 = 0;
    let mut requested_avatar_hashes: HashMap<String, Instant> = HashMap::new();
    let mut listener_volumes: HashMap<u32, f32> = HashMap::new();
    let mut pending_listener_volumes: HashMap<u32, (f32, Instant)> = HashMap::new();
    let mut pending_listening: HashMap<u32, (bool, Instant)> = HashMap::new();
    let mut last_sent_mixer_prefs: HashMap<u32, (UserRxPrefs, bool)> = HashMap::new();
    let mut live_volume_overrides: HashMap<u32, (f32, Instant)> = HashMap::new();
    let mut session_channels: HashMap<u32, u32> = HashMap::new();
    let mut last_channel_roster: Vec<u32> = Vec::new();
    let mut rich_cache = RichParsedCache::new();
    let mut last_rtt_notify = Instant::now();
    let mut pending_acl_channel: Option<u32> = None;
    let mut list_state = ServerListQueryState::default();
    let (mut applied_audio, mut applied_tts, mut applied_force_tcp) = {
        let cfg = config.lock().unwrap_or_else(|e| e.into_inner());
        (cfg.audio.clone(), cfg.tts.clone(), cfg.network.force_tcp)
    };
    let mut cached_vp_ref_pcm: Option<Arc<Vec<f32>>> =
        crate::config::load_voiceprint_ref_wav(&config_dir).map(Arc::new);
    let mut tts_engine = crate::tts::TtsEngine::new();
    let mut cue_durations_ms: [u64; mumble_dsp::CueKind::COUNT] = std::array::from_fn(|i| {
        mumble_dsp::builtin_cue_duration_ms(mumble_dsp::CueKind::from_index(i).unwrap())
    });
    let _ = mixer_tx.send(MixerMessage::SetCueVolume(applied_audio.cue_volume));
    if !applied_audio.custom_cue_paths.is_empty() {
        for (key, path) in &applied_audio.custom_cue_paths {
            let trimmed = path.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Some(kind) = mumble_dsp::CueKind::from_config_key(key) {
                match mumble_dsp::decode_wav_cue_48k(std::path::Path::new(trimmed)) {
                    Ok(samples) => {
                        let ms = ((samples.len() as u64) * 1000)
                            / u64::from(mumble_dsp::INTERNAL_SAMPLE_RATE);
                        cue_durations_ms[kind as usize] = ms;
                        let _ = mixer_tx.send(MixerMessage::SetCustomCue(kind, Some(samples)));
                    }
                    Err(e) => {
                        push_system_log(
                            &snapshot,
                            &format!("Custom cue '{key}' ignored: {e}"),
                        );
                    }
                }
            }
        }
    }
    let (async_res_tx, mut async_res_rx) = tokio_mpsc::unbounded_channel::<AsyncTaskResult>();

    let mut stats_interval = tokio::time::interval(Duration::from_millis(1000));
    stats_interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

    // Enumerate WASAPI/audio devices off the caller/UI thread so startup never touches GUI COM STA.
    let init_devs = enumerate_audio_devices();
    if let Ok(mut s) = snapshot.write() {
        s.devices = init_devs;
    }
    notify_structural(&snapshot_version, &ui_notify);

    let begin_connect = |req: PendingConnect,
                         in_flight: &mut Option<tokio::task::JoinHandle<ConnectOutcome>>,
                         stream_ctrl: &mut Option<AudioStreamController>,
                         applied_audio: &AudioSettings| {
        if let Some(prev) = in_flight.take() {
            prev.abort();
        }
        if let Ok(mut s) = snapshot.write() {
            s.status = ConnectionStatus::Connecting {
                host: req.host.clone(),
                port: req.port,
            };
            s.pending_tofu = None;
        }
        push_system_log(&snapshot, &format!("Connecting to {}:{}...", req.host, req.port));
        sync_audio_streams(
            true,
            false,
            stream_ctrl,
            applied_audio,
            &diagnostics,
            &audio_active,
            &tx_swap_tx,
            &tx_wake,
            &wake_gate,
            &mixer_tx,
            &snapshot_version,
            &ui_notify,
        );
        notify_structural(&snapshot_version, &ui_notify);
        let cfg_snap = config.lock().unwrap_or_else(|e| e.into_inner()).clone();
        *in_flight = Some(spawn_connect_task(
            req,
            config_dir.clone(),
            cfg_snap.known_certs,
            cfg_snap.network.force_tcp,
        ));
    };

    loop {
        if shutdown.load(Ordering::Acquire) {
            break;
        }

        tokio::select! {
            maybe_cmd = cmd_rx.recv() => {
                let Some(engine_cmd) = maybe_cmd else { break };
                match engine_cmd {
                    EngineCmd::SyncSelfVoice {
                        self_muted,
                        self_deaf,
                        is_deaf_action,
                        generation,
                    } => {
                        if generation != self_voice.lock().unwrap_or_else(|e| e.into_inner()).generation {
                            continue;
                        }
                        if let Some(sess) = &active {
                            if let Some(sid) = sess.handle.with_state(|s| s.session) {
                                let _ = sess.handle.send_admin_user_state(
                                    mumble_client_protocol::proto::UserState {
                                        session: Some(sid),
                                        self_mute: Some(self_muted),
                                        self_deaf: Some(self_deaf),
                                        ..Default::default()
                                    },
                                );
                            } else {
                                let _ = sess.handle.set_self_deaf(self_deaf);
                                let _ = sess.handle.set_self_mute(self_muted);
                            }
                        }
                        if applied_audio.audio_cues_enabled && applied_audio.cue_mute_deaf {
                            let kind = if is_deaf_action {
                                if self_deaf {
                                    mumble_dsp::CueKind::DeafOn
                                } else {
                                    mumble_dsp::CueKind::DeafOff
                                }
                            } else if self_muted {
                                mumble_dsp::CueKind::MuteOn
                            } else {
                                mumble_dsp::CueKind::MuteOff
                            };
                            let _ = mixer_tx.send(MixerMessage::PlayCue(kind));
                        }
                        if applied_tts.enabled && applied_tts.announce_mute_deaf {
                            let zh = current_lang_zh(&config);
                            let msg = if is_deaf_action {
                                crate::tts::format_tts_deaf(self_deaf, zh)
                            } else {
                                crate::tts::format_tts_mute(self_muted, zh)
                            };
                            tts_engine.speak(msg, applied_tts.volume, applied_tts.rate, true);
                        }
                        let eff_audio = active_preview_audio.as_ref().unwrap_or(&applied_audio);
                        let bw = server_max_bw.load(Ordering::Acquire);
                        let _ = tx_cfg_tx.send(TxThreadMsg::UpdateConfig(
                            Box::new(effective_tx_config_with_dir(
                                eff_audio,
                                &config_dir,
                                cached_vp_ref_pcm.clone(),
                                (bw > 0).then_some(bw),
                                applied_force_tcp,
                            )),
                            self_muted,
                        ));
                        if let Some(t) = &tx_wake {
                            t.unpark();
                        }
                        let eff_deaf = self_deaf || server_rx_deaf.load(Ordering::Acquire);
                        effective_deaf.store(eff_deaf, Ordering::Release);
                        let _ = mixer_tx.send(MixerMessage::UpdateConfig(mixer_cfg_from(
                            eff_audio,
                            eff_deaf,
                        )));
                    }
                    EngineCmd::VoiceprintEnrolled {
                        profile: vp,
                        ref_pcm_16k,
                    } => {
                        if !enroll_active {
                            continue;
                        }
                        enroll_active = false;
                        wake_gate.enroll_active.store(false, Ordering::Release);
                        if let Some(pcm) = ref_pcm_16k
                            && crate::config::save_voiceprint_ref_wav(&config_dir, &pcm).is_ok()
                        {
                            cached_vp_ref_pcm = Some(Arc::new(pcm));
                        }
                        let next_mode = if applied_audio.effective_voiceprint_mode()
                            == crate::config::ConfigVoiceprintMode::CausalTse
                        {
                            crate::config::ConfigVoiceprintMode::CausalTse
                        } else {
                            crate::config::ConfigVoiceprintMode::Gate
                        };
                        let reset_thresh = applied_audio
                            .speaker_profile
                            .as_ref()
                            .is_some_and(crate::config::ConfigSpeakerVoiceprint::is_legacy)
                            || applied_audio.voiceprint_calib_version
                                < crate::config::VOICEPRINT_CALIB_VERSION;
                        let profile = Some(crate::config::ConfigSpeakerVoiceprint::from(*vp));
                        applied_audio.speaker_profile = profile.clone();
                        applied_audio.set_voiceprint_mode(next_mode);
                        if reset_thresh {
                            applied_audio.voiceprint_threshold =
                                mumble_dsp::DEFAULT_VOICEPRINT_THRESHOLD;
                            applied_audio.voiceprint_calib_version =
                                crate::config::VOICEPRINT_CALIB_VERSION;
                        }
                        if let Some(prev) = active_preview_audio.as_mut() {
                            prev.speaker_profile = profile.clone();
                            prev.set_voiceprint_mode(next_mode);
                            if reset_thresh {
                                prev.voiceprint_threshold =
                                    mumble_dsp::DEFAULT_VOICEPRINT_THRESHOLD;
                                prev.voiceprint_calib_version =
                                    crate::config::VOICEPRINT_CALIB_VERSION;
                            }
                        }
                        {
                            let mut cfg = config.lock().unwrap_or_else(|e| e.into_inner());
                            cfg.audio.speaker_profile = profile.clone();
                            cfg.audio.set_voiceprint_mode(next_mode);
                            if reset_thresh {
                                cfg.audio.voiceprint_threshold =
                                    mumble_dsp::DEFAULT_VOICEPRINT_THRESHOLD;
                                cfg.audio.voiceprint_calib_version =
                                    crate::config::VOICEPRINT_CALIB_VERSION;
                            }
                            let _ = cfg.save_to_dir(&config_dir);
                        }
                        if !audio_preview
                            && !loopback_test
                            && active.is_none()
                            && in_flight_connect.is_none()
                        {
                            active_preview_audio = None;
                        }
                        sync_live_preview(&active_preview_audio);
                        let eff_audio = active_preview_audio.as_ref().unwrap_or(&applied_audio);
                        let (cur_self_muted, _) = read_self_voice();
                        let bw = server_max_bw.load(Ordering::Relaxed);
                        let _ = tx_cfg_tx.send(TxThreadMsg::UpdateConfig(
                            Box::new(effective_tx_config_with_dir(
                                eff_audio,
                                &config_dir,
                                cached_vp_ref_pcm.clone(),
                                (bw > 0).then_some(bw),
                                applied_force_tcp,
                            )),
                            cur_self_muted,
                        ));
                        if let Some(t) = &tx_wake {
                            t.unpark();
                        }
                        if let Ok(mut s) = snapshot.write() {
                            s.audio_settings.speaker_profile = profile;
                            s.audio_settings.set_voiceprint_mode(next_mode);
                            if reset_thresh {
                                s.audio_settings.voiceprint_threshold =
                                    mumble_dsp::DEFAULT_VOICEPRINT_THRESHOLD;
                                s.audio_settings.voiceprint_calib_version =
                                    crate::config::VOICEPRINT_CALIB_VERSION;
                            }
                        }
                        // Clear enrolling AFTER config & snapshot commit so UI never sees
                        // enrolling=false before speaker_profile is readable.
                        diagnostics.set_voiceprint_enroll_state(false, 100);
                        sync_audio_streams(
                            active.is_some()
                                || in_flight_connect.is_some()
                                || audio_preview
                                || loopback_test
                                || enroll_active
                                || cue_audio_deadline.is_some(),
                            false,
                            &mut stream_ctrl,
                            eff_audio,
                            &diagnostics,
                            &audio_active,
                            &tx_swap_tx,
                            &tx_wake,
                            &wake_gate,
                            &mixer_tx,
                            &snapshot_version,
                            &ui_notify,
                        );
                        notify_structural(&snapshot_version, &ui_notify);
                    }
                    EngineCmd::Public(cmd) => match cmd {
                    CoreCommand::Shutdown => {
                        if let Some(jh) = in_flight_connect.take() {
                            jh.abort();
                        }
                        if recording_active {
                            recording_flag.store(false, Ordering::Release);
                            let _ = mixer_tx.send(MixerMessage::StopRecording);
                        }
                        if let Some(sess) = active.take() {
                            sess.handle.disconnect();
                        }
                        tts_engine.stop_and_unload();
                        break;
                    }
                    CoreCommand::Connect { host, port, username, password, tokens, initial_channel } => {
                        user_requested_disconnect = false;
                        reconnect_deadline = None;
                        reconnect_attempts = 0;

                        let audio_cfg = {
                            let mut cfg = config.lock().unwrap_or_else(|e| e.into_inner());
                            cfg.last_host = host.clone();
                            cfg.last_port = port;
                            cfg.last_username = username.clone();
                            if !cfg
                                .servers
                                .iter()
                                .any(|s| s.host.eq_ignore_ascii_case(&host) && s.port == port)
                            {
                                cfg.servers.insert(0, SavedServer {
                                    name: format!("{host}:{port}"),
                                    host: host.clone(),
                                    port,
                                    username: username.clone(),
                                    password: None,
                                    channel: initial_channel.join("/"),
                                    tokens: tokens.clone(),
                                    auto_connect: false,
                                });
                                cfg.servers.truncate(64);
                            }
                            let _ = cfg.save_to_dir(&config_dir);
                            cfg.audio.clone()
                        };
                        applied_audio = audio_cfg.clone();

                        reset_session_state(
                            &mut active,
                            &mut proto_events,
                            &mut voice_events,
                            &mut pending_tofu,
                            &mut avatar_cache,
                            &mut requested_avatar_hashes,
                            &mut listener_volumes,
                            &mut pending_listener_volumes,
                            &mut pending_listening,
                            &mut last_sent_mixer_prefs,
                            &mut live_volume_overrides,
                            &mut session_channels,
                            &mut last_channel_roster,
                            &mut rich_cache,
                            &mut recording_active,
                            &recording_flag,
                            read_self_voice().1,
                            &effective_deaf,
                            &server_tx_blocked,
                            &server_rx_deaf,
                            &server_max_bw,
                            &tx_loss_hint,
                            active_preview_audio.as_ref().unwrap_or(&audio_cfg),
                            &mixer_tx,
                            &snapshot,
                            &tx_wake,
                            true,
                        );
                        wake_gate.session_connected.store(false, Ordering::Release);
                        pending_acl_channel = None;
                        list_state = ServerListQueryState::default();

                        let req = PendingConnect {
                            host,
                            port,
                            username,
                            password,
                            tokens,
                            initial_channel,
                            once_trusted_sha256: None,
                        };
                        last_connect_req = Some(req.clone());
                        begin_connect(req, &mut in_flight_connect, &mut stream_ctrl, &applied_audio);
                    }
                    CoreCommand::Disconnect => {
                        user_requested_disconnect = true;
                        reconnect_deadline = None;
                        reconnect_attempts = 0;
                        if let Some(jh) = in_flight_connect.take() {
                            jh.abort();
                        }
                        let audio_cfg = active_preview_audio
                            .as_ref()
                            .unwrap_or(&applied_audio)
                            .clone();
                        let (cur_self_muted, cur_self_deaf) = read_self_voice();
                        reset_session_state(
                            &mut active,
                            &mut proto_events,
                            &mut voice_events,
                            &mut pending_tofu,
                            &mut avatar_cache,
                            &mut requested_avatar_hashes,
                            &mut listener_volumes,
                            &mut pending_listener_volumes,
                            &mut pending_listening,
                            &mut last_sent_mixer_prefs,
                            &mut live_volume_overrides,
                            &mut session_channels,
                            &mut last_channel_roster,
                            &mut rich_cache,
                            &mut recording_active,
                            &recording_flag,
                            cur_self_deaf,
                            &effective_deaf,
                            &server_tx_blocked,
                            &server_rx_deaf,
                            &server_max_bw,
                            &tx_loss_hint,
                            &audio_cfg,
                            &mixer_tx,
                            &snapshot,
                            &tx_wake,
                            true,
                        );
                        wake_gate.session_connected.store(false, Ordering::Release);
                        pending_acl_channel = None;
                        list_state = ServerListQueryState::default();
                        if let Ok(mut s) = snapshot.write() {
                            s.status = ConnectionStatus::Disconnected;
                        }
                        let _ = tx_cfg_tx.send(TxThreadMsg::UpdateConfig(
                            Box::new(audio_cfg.to_tx_config()),
                            cur_self_muted,
                        ));
                        if stream_ctrl.is_some()
                            && audio_cfg.audio_cues_enabled
                            && audio_cfg.cue_connect_disconnect
                        {
                            let _ = mixer_tx.send(MixerMessage::PlayCue(mumble_dsp::CueKind::Disconnected));
                            let dur = cue_hold_ms(
                                cue_durations_ms[mumble_dsp::CueKind::Disconnected as usize],
                                false,
                            );
                            cue_audio_deadline =
                                Some(tokio::time::Instant::now() + Duration::from_millis(dur));
                        }
                        if applied_tts.enabled
                            && applied_tts.announce_connect_disconnect
                            && !cur_self_deaf
                        {
                            let zh = current_lang_zh(&config);
                            tts_engine.speak(
                                crate::tts::format_tts_disconnected(zh),
                                applied_tts.volume,
                                applied_tts.rate,
                                false,
                            );
                        }
                        sync_audio_streams(
                            audio_preview
                                || loopback_test
                                || enroll_active
                                || cue_audio_deadline.is_some(),
                            false,
                            &mut stream_ctrl,
                            &audio_cfg,
                            &diagnostics,
                            &audio_active,
                            &tx_swap_tx,
                            &tx_wake,
                            &wake_gate,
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
                        handle_send_rich_message(
                            ChatMessageTarget::Channel(channel_id),
                            message,
                            Vec::new(),
                            active.as_ref(),
                            &config,
                            &snapshot,
                            &snapshot_version,
                            &ui_notify,
                        );
                    }
                    CoreCommand::SendTreeText { channel_id, message } => {
                        handle_send_rich_message(
                            ChatMessageTarget::Tree(channel_id),
                            message,
                            Vec::new(),
                            active.as_ref(),
                            &config,
                            &snapshot,
                            &snapshot_version,
                            &ui_notify,
                        );
                    }
                    CoreCommand::SendDirectText { session, message } => {
                        handle_send_rich_message(
                            ChatMessageTarget::DirectUser(session),
                            message,
                            Vec::new(),
                            active.as_ref(),
                            &config,
                            &snapshot,
                            &snapshot_version,
                            &ui_notify,
                        );
                    }
                    CoreCommand::SendRichMessage {
                        target,
                        text,
                        images,
                    } => {
                        if !images.is_empty() {
                            if active.is_none() {
                                push_system_log(&snapshot, "Not connected to a server.");
                                notify_structural(&snapshot_version, &ui_notify);
                            } else {
                                let (allow_html, max_img_len) = snapshot
                                    .read()
                                    .ok()
                                    .and_then(|s| {
                                        s.server_info.as_ref().map(|si| {
                                            (si.allow_html, si.max_image_message_length.unwrap_or(131_072))
                                        })
                                    })
                                    .unwrap_or((true, 131_072));
                                let clean_text = text.trim().to_owned();
                                let clean_text_out = clean_text.clone();
                                let tx = async_res_tx.clone();
                                tokio::spawn(async move {
                                    let res = tokio::task::spawn_blocking(move || {
                                        encode_chat_images_html(
                                            &images,
                                            &clean_text,
                                            allow_html,
                                            max_img_len as usize,
                                        )
                                    })
                                    .await
                                    .unwrap_or_else(|e| Err(format!("Image encode task failed: {e}")));
                                    let _ = tx.send(AsyncTaskResult::RichImageEncoded {
                                        target,
                                        clean_text: clean_text_out,
                                        res,
                                    });
                                });
                            }
                        } else {
                            handle_send_rich_message(
                                target,
                                text,
                                Vec::new(),
                                active.as_ref(),
                                &config,
                                &snapshot,
                                &snapshot_version,
                                &ui_notify,
                            );
                        }
                    }
                    CoreCommand::RequestUserStats { session, stats_only } => {
                        if let Some(sess) = &active {
                            let _ = sess.handle.request_user_stats(session, stats_only);
                        }
                    }
                    CoreCommand::RequestBlobs { texture_sessions, comment_sessions, channel_descriptions } => {
                        if let Some(sess) = &active {
                            let _ = sess.handle.request_blobs(&texture_sessions, &comment_sessions, &channel_descriptions);
                        }
                    }
                    CoreCommand::SetOwnComment(comment) => {
                        if let Some(sess) = &active {
                            let (max_msg_len, max_img_len) = snapshot
                                .read()
                                .ok()
                                .and_then(|s| {
                                    s.server_info
                                        .as_ref()
                                        .map(|si| (si.max_message_length, si.max_image_message_length))
                                })
                                .unwrap_or((None, None));
                            let has_img = comment.to_ascii_lowercase().contains("<img");
                            let active_limit = if has_img { max_img_len } else { max_msg_len };
                            if let Some(limit) = active_limit.filter(|&l| l > 0)
                                && comment.chars().count() > limit as usize
                            {
                                push_system_log(
                                    &snapshot,
                                    &format!(
                                        "Comment not saved: exceeds server length limit ({} / {limit} chars).",
                                        comment.chars().count()
                                    ),
                                );
                                notify_structural(&snapshot_version, &ui_notify);
                                continue;
                            }
                            let _ = sess.handle.set_comment(comment);
                        }
                    }
                    CoreCommand::SetOwnAvatar(opt_bytes) => {
                        match opt_bytes {
                            Some(bytes) => {
                                let max_img = snapshot
                                    .read()
                                    .ok()
                                    .and_then(|s| s.server_info.as_ref().and_then(|si| si.max_image_message_length))
                                    .unwrap_or(0);
                                let decoded = decode_avatar_rgba(&bytes, 128).map(Arc::new);
                                if let Some(av) = decoded {
                                    let _ = save_own_avatar(&config_dir, &bytes);
                                    let bytes_len = bytes.len();
                                    let sha1_hex = cert_hash(&bytes);
                                    cache_insert_avatar(
                                        &mut avatar_cache,
                                        &mut avatar_cache_tick,
                                        sha1_hex.clone(),
                                        Some(Arc::clone(&av)),
                                    );
                                    if let Some(sess) = &active {
                                        if max_img > 0 && bytes_len > max_img as usize {
                                            match prepare_upload_avatar_bytes(&bytes, max_img as usize) {
                                                Ok(adapted) => {
                                                    let adapted_len = adapted.len();
                                                    let _ = sess.handle.set_texture(adapted);
                                                    push_system_log(
                                                        &snapshot,
                                                        &format!(
                                                            "Avatar auto-compressed for server limit ({:.1} KB -> {:.1} KB / {:.1} KB max).",
                                                            bytes_len as f64 / 1024.0,
                                                            adapted_len as f64 / 1024.0,
                                                            max_img as f64 / 1024.0
                                                        ),
                                                    );
                                                }
                                                Err(_) => {
                                                    push_system_log(
                                                        &snapshot,
                                                        &format!(
                                                            "Saved avatar locally, but size ({:.1} KB) exceeds server limit ({:.1} KB).",
                                                            bytes_len as f64 / 1024.0,
                                                            max_img as f64 / 1024.0
                                                        ),
                                                    );
                                                }
                                            }
                                        } else {
                                            let _ = sess.handle.set_texture(bytes);
                                            push_system_log(&snapshot, "Avatar updated.");
                                        }
                                    } else {
                                        push_system_log(&snapshot, "Avatar updated.");
                                    }
                                    if let Ok(mut s) = snapshot.write() {
                                        s.own_avatar = Some(Arc::clone(&av));
                                        s.own_avatar_bytes_len = bytes_len;
                                        if let Some(sid) = s.own_session
                                            && let Some(me) = s.users.get_mut(&sid)
                                        {
                                            me.avatar = Some(av);
                                            me.texture_hash = Some(sha1_hex);
                                        }
                                    }
                                } else {
                                    push_system_log(&snapshot, "Failed to decode avatar image.");
                                }
                            }
                            None => {
                                clear_own_avatar(&config_dir);
                                if let Some(sess) = &active {
                                    let _ = sess.handle.set_texture(Vec::new());
                                }
                                if let Ok(mut s) = snapshot.write() {
                                    s.own_avatar = None;
                                    s.own_avatar_bytes_len = 0;
                                    if let Some(sid) = s.own_session
                                        && let Some(me) = s.users.get_mut(&sid)
                                    {
                                        me.avatar = None;
                                        me.texture_hash = None;
                                    }
                                }
                                push_system_log(&snapshot, "Avatar cleared.");
                            }
                        }
                        notify_structural(&snapshot_version, &ui_notify);
                    }
                    CoreCommand::SetLocalUserComment { key, comment } => {
                        if let Ok(mut cfg) = config.lock() {
                            let trimmed = comment.trim();
                            if trimmed.is_empty() {
                                cfg.local_comments.remove(&key);
                            } else {
                                cfg.local_comments.insert(key, trimmed.to_owned());
                            }
                            let _ = cfg.save_to_dir(&config_dir);
                        }
                        if let Some(sess) = &active {
                            let state = sess.handle.state();
                            sync_server_state(
                                &state,
                                &config,
                                &snapshot,
                                &mixer_tx,
                                &avatar_cache,
                                &mut listener_volumes,
                                &mut pending_listener_volumes,
                                &mut pending_listening,
                                &mut last_sent_mixer_prefs,
                                &mut live_volume_overrides,
                                &mut session_channels,
                                &mut last_channel_roster,
                                &mut rich_cache,
                                &self_voice,
                                &recording_flag,
                                &effective_deaf,
                                &server_tx_blocked,
                                &server_rx_deaf,
                                &tx_wake,
                            );
                            notify_structural(&snapshot_version, &ui_notify);
                        }
                    }
                    CoreCommand::MarkCommentSeen { key, signature } => {
                        let changed = if let Ok(mut cfg) = config.lock() {
                            if cfg.seen_comments.get(&key).map(String::as_str) == Some(signature.as_str()) {
                                false
                            } else {
                                cfg.mark_comment_seen(key, signature);
                                let _ = cfg.save_to_dir(&config_dir);
                                true
                            }
                        } else {
                            false
                        };
                        if changed {
                            notify_structural(&snapshot_version, &ui_notify);
                        }
                    }
                    CoreCommand::SetUserIgnoreMessages { session, ignored } => {
                        let pref_key = if let Ok(mut s) = snapshot.write()
                            && let Some(u) = s.users.get_mut(&session)
                        {
                            u.ignore_messages = ignored;
                            Some(pref_key_for(u.cert_hash.as_deref(), &u.name))
                        } else {
                            None
                        };
                        if let Some(key) = pref_key
                            && let Ok(mut cfg) = config.lock()
                        {
                            let entry = cfg.per_user_prefs.entry(key).or_default();
                            entry.ignore_messages = ignored;
                            let _ = cfg.save_to_dir(&config_dir);
                        }
                        notify_structural(&snapshot_version, &ui_notify);
                    }
                    CoreCommand::RegisterSelf => {
                        if let Some(sess) = &active {
                            let _ = sess.handle.register_self();
                        }
                    }
                    CoreCommand::RegisterUser(session) => {
                        if let Some(sess) = &active {
                            let _ = sess.handle.send_admin_user_state(
                                mumble_client_protocol::proto::UserState {
                                    session: Some(session),
                                    user_id: Some(0),
                                    ..Default::default()
                                },
                            );
                        }
                    }
                    CoreCommand::ResetUserComment(session) => {
                        if let Some(sess) = &active {
                            let _ = sess.handle.send_admin_user_state(
                                mumble_client_protocol::proto::UserState {
                                    session: Some(session),
                                    comment: Some(String::new()),
                                    ..Default::default()
                                },
                            );
                        }
                    }
                    CoreCommand::RemoveUserAvatar(session) => {
                        if let Some(sess) = &active {
                            let _ = sess.handle.send_admin_user_state(
                                mumble_client_protocol::proto::UserState {
                                    session: Some(session),
                                    texture: Some(Vec::new()),
                                    ..Default::default()
                                },
                            );
                        }
                    }
                    CoreCommand::AdminSetUserState {
                        session,
                        mute,
                        deaf,
                        suppress,
                        priority_speaker,
                    } => {
                        if let Some(sess) = &active {
                            let _ = sess.handle.send_admin_user_state(
                                mumble_client_protocol::proto::UserState {
                                    session: Some(session),
                                    mute,
                                    deaf,
                                    suppress,
                                    priority_speaker,
                                    ..Default::default()
                                },
                            );
                        }
                    }
                    CoreCommand::MoveUser { session, channel_id } => {
                        if let Some(sess) = &active {
                            let _ = sess.handle.move_user(session, channel_id);
                        }
                    }
                    CoreCommand::KickBanUser { session, reason, ban } => {
                        if let Some(sess) = &active {
                            let _ = sess.handle.remove_user(session, reason.as_deref(), ban);
                        }
                    }
                    CoreCommand::ListenChannel { channel_id, listen } => {
                        if let Some(sess) = &active {
                            pending_listening.insert(channel_id, (listen, Instant::now()));
                            let res = if listen {
                                sess.handle.listen(&[channel_id])
                            } else {
                                listener_volumes.remove(&channel_id);
                                pending_listener_volumes.remove(&channel_id);
                                sess.handle.unlisten(&[channel_id])
                            };
                            if let Err(err) = res {
                                pending_listening.remove(&channel_id);
                                push_system_log(&snapshot, &format!("Channel listen error: {err}"));
                            } else {
                                let state = sess.handle.state();
                                sync_server_state(
                                    &state,
                                    &config,
                                    &snapshot,
                                    &mixer_tx,
                                    &avatar_cache,
                                    &mut listener_volumes,
                                    &mut pending_listener_volumes,
                                    &mut pending_listening,
                                    &mut last_sent_mixer_prefs,
                                    &mut live_volume_overrides,
                                    &mut session_channels,
                                    &mut last_channel_roster,
                                    &mut rich_cache,
                                    &self_voice,
                                    &recording_flag,
                                    &effective_deaf,
                                    &server_tx_blocked,
                                    &server_rx_deaf,
                                    &tx_wake,
                                );
                            }
                            notify_structural(&snapshot_version, &ui_notify);
                        }
                    }
                    CoreCommand::SetListenerVolume { channel_id, volume } => {
                        let clamped = volume.clamp(0.0, 2.5);
                        listener_volumes.insert(channel_id, clamped);
                        pending_listener_volumes.insert(channel_id, (clamped, Instant::now()));
                        if let Some(sess) = &active {
                            let _ = sess.handle.set_listener_volume(channel_id, clamped);
                            if let Ok(mut s) = snapshot.write()
                                && let Some(ch) = s.channels.get_mut(&channel_id)
                            {
                                ch.listener_volume = clamped;
                            }
                            notify_structural(&snapshot_version, &ui_notify);
                        }
                    }
                    CoreCommand::CreateChannel {
                        parent,
                        name,
                        description,
                        temporary,
                        position,
                        max_users,
                    } => {
                        if let Some(sess) = &active {
                            let _ = sess.handle.send_channel_state(
                                mumble_client_protocol::proto::ChannelState {
                                    channel_id: None,
                                    parent: Some(parent),
                                    name: Some(name),
                                    description: (!description.is_empty()).then_some(description),
                                    temporary: temporary.then_some(true),
                                    position: Some(position),
                                    max_users: (max_users > 0).then_some(max_users),
                                    ..Default::default()
                                },
                            );
                        }
                    }
                    CoreCommand::EditChannel {
                        channel_id,
                        parent,
                        name,
                        description,
                        position,
                        max_users,
                        add_links,
                        remove_links,
                    } => {
                        if let Some(sess) = &active {
                            let safe_parent = parent.filter(|&pid| {
                                if channel_id == 0 || pid == channel_id {
                                    return false;
                                }
                                !sess.handle.with_state(|st| {
                                    st.ancestry(pid).any(|c| c.id == channel_id)
                                })
                            });
                            let _ = sess.handle.send_channel_state(
                                mumble_client_protocol::proto::ChannelState {
                                    channel_id: Some(channel_id),
                                    parent: safe_parent,
                                    name,
                                    description,
                                    position,
                                    max_users,
                                    links_add: add_links,
                                    links_remove: remove_links,
                                    ..Default::default()
                                },
                            );
                        }
                    }
                    CoreCommand::RemoveChannel(channel_id) => {
                        if let Some(sess) = &active {
                            let _ = sess.handle.send_channel_remove(channel_id);
                        }
                    }
                    CoreCommand::QueryPermissions(channel_id) => {
                        if let Some(sess) = &active {
                            let _ = sess.handle.query_permissions(channel_id);
                        }
                    }
                    CoreCommand::QueryAcl(channel_id) => {
                        if let Ok(mut s) = snapshot.write() {
                            s.acl_error = None;
                        }
                        if let Some(sess) = &active {
                            pending_acl_channel = Some(channel_id);
                            if let Err(err) = sess.handle.query_acl(channel_id) {
                                pending_acl_channel = None;
                                if let Ok(mut s) = snapshot.write() {
                                    s.acl_error = Some((channel_id, err.to_string()));
                                }
                                notify_structural(&snapshot_version, &ui_notify);
                            }
                        } else {
                            pending_acl_channel = None;
                            if let Ok(mut s) = snapshot.write() {
                                s.acl_error = Some((channel_id, "Not connected".to_owned()));
                            }
                            notify_structural(&snapshot_version, &ui_notify);
                        }
                    }
                    CoreCommand::SendAcl(acl) => {
                        let cid = acl.channel_id;
                        if let Ok(mut s) = snapshot.write() {
                            s.acl_error = None;
                        }
                        if let Some(sess) = &active {
                            pending_acl_channel = Some(cid);
                            if let Err(err) = sess.handle.send_acl(to_proto_acl(&acl)) {
                                pending_acl_channel = None;
                                if let Ok(mut s) = snapshot.write() {
                                    s.acl_error = Some((cid, err.to_string()));
                                }
                                notify_structural(&snapshot_version, &ui_notify);
                            }
                        } else {
                            pending_acl_channel = None;
                            if let Ok(mut s) = snapshot.write() {
                                s.acl_error = Some((cid, "Not connected".to_owned()));
                            }
                            notify_structural(&snapshot_version, &ui_notify);
                        }
                    }
                    CoreCommand::QueryBanList => {
                        if let Ok(mut s) = snapshot.write() {
                            s.ban_list_loading = true;
                            if !list_state.ban_mutation_in_flight {
                                s.ban_list_error = None;
                            }
                        }
                        if let Some(sess) = &active {
                            list_state.pending_ban_list = true;
                            if let Err(err) = sess.handle.query_ban_list() {
                                list_state.pending_ban_list = false;
                                if let Ok(mut s) = snapshot.write() {
                                    s.ban_list_loading = false;
                                    s.ban_list_error = Some(err.to_string());
                                }
                            }
                        } else {
                            list_state.pending_ban_list = false;
                            if let Ok(mut s) = snapshot.write() {
                                s.ban_list_loading = false;
                                s.ban_list_error = Some("Not connected".to_owned());
                            }
                        }
                        notify_structural(&snapshot_version, &ui_notify);
                    }
                    CoreCommand::SendBanList(bans) => {
                        list_state.preserve_ban_err_once = false;
                        if let Ok(mut s) = snapshot.write() {
                            s.ban_list_error = None;
                        }
                        if let Some(sess) = &active {
                            let mut out = Vec::with_capacity(bans.len());
                            for b in bans {
                                if let Ok(ip) = b.address.trim().parse::<std::net::IpAddr>() {
                                    let wire_start = if !b.raw_start.is_empty() {
                                        Some(b.raw_start)
                                    } else if chrono::DateTime::parse_from_rfc3339(b.start.trim()).is_ok() {
                                        Some(b.start.trim().to_owned())
                                    } else {
                                        None
                                    };
                                    out.push(mumble_client_protocol::Ban {
                                        address: ip,
                                        mask: b.mask,
                                        name: (!b.name.is_empty()).then_some(b.name),
                                        hash: (!b.hash.is_empty()).then_some(b.hash),
                                        reason: (!b.reason.is_empty()).then_some(b.reason),
                                        start: wire_start,
                                        duration: b.duration,
                                    });
                                } else {
                                    push_system_log(&snapshot, &format!("Skipped invalid ban IP: {}", b.address));
                                }
                            }
                            list_state.ban_mutation_in_flight = true;
                            if let Err(err) = sess.handle.send_ban_list(&out) {
                                list_state.ban_mutation_in_flight = false;
                                if let Ok(mut s) = snapshot.write() {
                                    s.ban_list_error = Some(err.to_string());
                                }
                                notify_structural(&snapshot_version, &ui_notify);
                            }
                        } else {
                            list_state.ban_mutation_in_flight = false;
                            if let Ok(mut s) = snapshot.write() {
                                s.ban_list_error = Some("Not connected".to_owned());
                            }
                            notify_structural(&snapshot_version, &ui_notify);
                        }
                    }
                    CoreCommand::QueryUserList => {
                        if let Ok(mut s) = snapshot.write() {
                            s.registered_users_loading = true;
                            if !list_state.reg_mutation_in_flight {
                                s.registered_users_error = None;
                            }
                        }
                        if let Some(sess) = &active {
                            list_state.pending_user_list = true;
                            if let Err(err) = sess.handle.query_user_list() {
                                list_state.pending_user_list = false;
                                if let Ok(mut s) = snapshot.write() {
                                    s.registered_users_loading = false;
                                    s.registered_users_error = Some(err.to_string());
                                }
                            }
                        } else {
                            list_state.pending_user_list = false;
                            if let Ok(mut s) = snapshot.write() {
                                s.registered_users_loading = false;
                                s.registered_users_error = Some("Not connected".to_owned());
                            }
                        }
                        notify_structural(&snapshot_version, &ui_notify);
                    }
                    CoreCommand::ChangeRegisteredUser { user_id, name } => {
                        list_state.preserve_reg_err_once = false;
                        if let Ok(mut s) = snapshot.write() {
                            s.registered_users_error = None;
                        }
                        if let Some(sess) = &active {
                            list_state.reg_mutation_in_flight = true;
                            if let Err(err) = sess.handle.change_registered_user(user_id, name.as_deref()) {
                                list_state.reg_mutation_in_flight = false;
                                if let Ok(mut s) = snapshot.write() {
                                    s.registered_users_error = Some(err.to_string());
                                }
                                notify_structural(&snapshot_version, &ui_notify);
                            }
                        } else {
                            list_state.reg_mutation_in_flight = false;
                            if let Ok(mut s) = snapshot.write() {
                                s.registered_users_error = Some("Not connected".to_owned());
                            }
                            notify_structural(&snapshot_version, &ui_notify);
                        }
                    }
                    CoreCommand::SetAccessTokens(tokens) => {
                        if let Some(sess) = &active {
                            let _ = sess.handle.set_access_tokens(tokens.clone());
                        }
                        if let Some(req) = last_connect_req.as_mut() {
                            req.tokens = tokens.clone();
                        }
                        if let Ok(mut s) = snapshot.write() {
                            s.access_tokens = tokens;
                        }
                        notify_structural(&snapshot_version, &ui_notify);
                    }
                    CoreCommand::TriggerContextAction { action, target } => {
                        if let Some(sess) = &active {
                            use mumble_client_protocol::context_action::ContextActionTarget;
                            let proto_target = match target {
                                ContextActionScope::Server => ContextActionTarget::Server,
                                ContextActionScope::Channel(cid) => ContextActionTarget::Channel(cid),
                                ContextActionScope::User(sid) => ContextActionTarget::User(sid),
                            };
                            let _ = sess.handle.send_context_action(&action, proto_target);
                        }
                    }
                    CoreCommand::ClearChatLog => {
                        if let Ok(mut s) = snapshot.write() {
                            s.chat_log.clear();
                            s.chat_seq = s.chat_seq.saturating_add(1);
                        }
                        notify_structural(&snapshot_version, &ui_notify);
                    }
                    CoreCommand::UpdateShortcutsConfig(sc) => {
                        if let Ok(mut cfg) = config.lock() {
                            cfg.shortcuts = sc;
                            let _ = cfg.save_to_dir(&config_dir);
                        }
                        notify_structural(&snapshot_version, &ui_notify);
                    }
                    CoreCommand::UpdateWhisperConfig(w) => {
                        if let Ok(mut cfg) = config.lock() {
                            cfg.whisper = w.clone();
                            let _ = cfg.save_to_dir(&config_dir);
                        }
                        if let Some(sess) = &active {
                            let state = sess.handle.state();
                            send_whisper_target(&sess.handle, &w, &state);
                        }
                        notify_structural(&snapshot_version, &ui_notify);
                    }
                    CoreCommand::UpdateNetworkConfig(net) => {
                        if !net.auto_reconnect {
                            reconnect_deadline = None;
                            reconnect_attempts = 0;
                        }
                        let force_tcp_changed = applied_force_tcp != net.force_tcp;
                        {
                            let mut cfg = config.lock().unwrap_or_else(|e| e.into_inner());
                            cfg.network = net.clone();
                            let _ = cfg.save_to_dir(&config_dir);
                        }
                        applied_force_tcp = net.force_tcp;
                        if force_tcp_changed {
                            let bw = server_max_bw.load(Ordering::Acquire);
                            let cur_muted = read_self_voice().0;
                            let _ = tx_cfg_tx.send(TxThreadMsg::UpdateConfig(
                                Box::new(effective_tx_config_with_dir(
                                    &applied_audio,
                                    &config_dir,
                                    cached_vp_ref_pcm.clone(),
                                    (bw > 0).then_some(bw),
                                    applied_force_tcp,
                                )),
                                cur_muted,
                            ));
                            if let Some(t) = &tx_wake {
                                t.unpark();
                            }
                        }
                        if force_tcp_changed && let Some(sess) = active.as_mut() {
                            sess.voice = None;
                            voice_events = None;
                            let (host, port) = last_connect_req
                                .as_ref()
                                .map(|r| (r.host.clone(), r.port))
                                .unwrap_or_else(|| ("127.0.0.1".to_owned(), 64738));
                            let addr = if net.force_tcp {
                                push_system_log(&snapshot, "TCP voice tunnel forced by network settings.");
                                SocketAddr::from(([127, 0, 0, 1], 1))
                            } else {
                                resolve_socket_addr(&host, port)
                                    .await
                                    .unwrap_or_else(|_| SocketAddr::from(([127, 0, 0, 1], 1)))
                            };
                            match VoiceTransport::start(sess.handle.clone(), addr).await {
                                Ok((vt, vev)) => {
                                    if let Ok(mut s) = snapshot.write() {
                                        s.transport = map_transport(vt.transport());
                                    }
                                    sess.voice = Some(vt);
                                    voice_events = Some(vev);
                                }
                                Err(e) => {
                                    tracing::warn!("VoiceTransport restart failed: {e}");
                                    if let Ok(mut s) = snapshot.write() {
                                        s.transport = TransportKind::None;
                                    }
                                }
                            }
                        }
                        notify_structural(&snapshot_version, &ui_notify);
                    }
                    CoreCommand::SetLoopbackTest(enabled) => {
                        loopback_test = enabled;
                        loopback_active.store(enabled, Ordering::Release);
                        if !enabled {
                            while tx_opus_rx.try_recv().is_ok() {}
                            let _ = mixer_tx.send(MixerMessage::StopLoopback);
                            if !audio_preview
                                && !enroll_active
                                && active.is_none()
                                && in_flight_connect.is_none()
                            {
                                active_preview_audio = None;
                                sync_live_preview(&active_preview_audio);
                            }
                        }
                        if let Some(t) = &tx_wake {
                            t.unpark();
                        }
                        sync_audio_streams(
                            active.is_some()
                                || in_flight_connect.is_some()
                                || audio_preview
                                || loopback_test
                                || enroll_active
                                || cue_audio_deadline.is_some(),
                            false,
                            &mut stream_ctrl,
                            active_preview_audio.as_ref().unwrap_or(&applied_audio),
                            &diagnostics,
                            &audio_active,
                            &tx_swap_tx,
                            &tx_wake,
                            &wake_gate,
                            &mixer_tx,
                            &snapshot_version,
                            &ui_notify,
                        );
                        if let Ok(mut s) = snapshot.write() {
                            s.loopback_test_active = enabled;
                        }
                        notify_structural(&snapshot_version, &ui_notify);
                    }
                    CoreCommand::StartRecording
                    | CoreCommand::StopRecording
                    | CoreCommand::ToggleRecording => {
                        let cur_rec = recording_flag.load(Ordering::Acquire);
                        let want_start = match cmd {
                            CoreCommand::StartRecording => true,
                            CoreCommand::StopRecording => false,
                            CoreCommand::ToggleRecording => !cur_rec,
                            _ => unreachable!(),
                        };
                        if want_start && !cur_rec {
                            if active.is_none() && !loopback_test {
                                push_system_log(&snapshot, "Recording requires an active connection or audio loopback.");
                                notify_structural(&snapshot_version, &ui_notify);
                                continue;
                            }
                            let allowed = snapshot
                                .read()
                                .ok()
                                .and_then(|s| s.server_info.as_ref().map(|i| i.recording_allowed))
                                .unwrap_or(true);
                            if !allowed {
                                push_system_log(&snapshot, "Recording is disabled by the server.");
                                notify_structural(&snapshot_version, &ui_notify);
                            } else {
                                let rec_dir = config
                                    .lock()
                                    .unwrap_or_else(|e| e.into_inner())
                                    .effective_recording_dir(&config_dir);
                                let stamp = now_local_filename_stamp();
                                let mut path = rec_dir.join(format!("rustle-{stamp}.wav"));
                                if path.exists() {
                                    for seq in 2..=999 {
                                        let candidate = rec_dir.join(format!("rustle-{stamp}-{seq}.wav"));
                                        if !candidate.exists() {
                                            path = candidate;
                                            break;
                                        }
                                    }
                                }
                                match std::fs::create_dir_all(&rec_dir).and_then(|()| mumble_dsp::WavRecorder::start(path.clone())) {
                                    Ok(rec) => {
                                        recording_active = true;
                                        recording_flag.store(true, Ordering::Release);
                                        let path_str = path.display().to_string();
                                        let _ = mixer_tx.send(MixerMessage::StartRecording(Box::new(rec)));
                                        if let Some(sess) = &active {
                                            send_own_recording_state(sess, true);
                                        }
                                        if applied_audio.audio_cues_enabled && applied_audio.cue_recording {
                                            let _ = mixer_tx.send(MixerMessage::PlayCue(
                                                mumble_dsp::CueKind::RecordingStart,
                                            ));
                                        }
                                        if let Ok(mut s) = snapshot.write() {
                                            s.recording_active = true;
                                            s.recording_path = Some(path_str.clone());
                                            if let Some(sid) = s.own_session
                                                && let Some(me) = s.users.get_mut(&sid)
                                            {
                                                me.recording = true;
                                            }
                                        }
                                        push_system_log(&snapshot, &format!("Recording to {path_str}"));
                                        notify_structural(&snapshot_version, &ui_notify);
                                    }
                                    Err(e) => {
                                        push_system_log(&snapshot, &format!("Recording start error: {e}"));
                                        notify_structural(&snapshot_version, &ui_notify);
                                    }
                                }
                            }
                        } else if !want_start && cur_rec {
                            recording_active = false;
                            recording_flag.store(false, Ordering::Release);
                            if let Ok(mut s) = snapshot.write() {
                                s.recording_active = false;
                                if let Some(sid) = s.own_session
                                    && let Some(me) = s.users.get_mut(&sid)
                                {
                                    me.recording = false;
                                }
                            }
                            notify_structural(&snapshot_version, &ui_notify);
                            let _ = mixer_tx.send(MixerMessage::StopRecording);
                            if let Some(sess) = &active {
                                send_own_recording_state(sess, false);
                            }
                            if applied_audio.audio_cues_enabled && applied_audio.cue_recording {
                                let _ = mixer_tx.send(MixerMessage::PlayCue(mumble_dsp::CueKind::RecordingStop));
                            }
                        } else {
                            recording_active = cur_rec;
                        }
                    }
                    CoreCommand::PlayCue(kind) => {
                        let is_ptt_cue = matches!(kind, mumble_dsp::CueKind::PttOn | mumble_dsp::CueKind::PttOff);
                        if is_ptt_cue && active.is_none() && !audio_preview && !loopback_test {
                            continue;
                        }
                        if applied_audio.audio_cues_enabled {
                            let was_cold = stream_ctrl.is_none();
                            if was_cold {
                                sync_audio_streams(
                                    true,
                                    false,
                                    &mut stream_ctrl,
                                    &applied_audio,
                                    &diagnostics,
                                    &audio_active,
                                    &tx_swap_tx,
                                    &tx_wake,
                                    &wake_gate,
                                    &mixer_tx,
                                    &snapshot_version,
                                    &ui_notify,
                                );
                            }
                            if active.is_none() && !audio_preview && !loopback_test {
                                let hold = cue_hold_ms(cue_durations_ms[kind as usize], was_cold);
                                let next = tokio::time::Instant::now() + Duration::from_millis(hold);
                                cue_audio_deadline = Some(match cue_audio_deadline {
                                    Some(cur) if cur > next => cur,
                                    _ => next,
                                });
                            }
                            let _ = mixer_tx.send(MixerMessage::PlayCue(kind));
                        }
                    }
                    CoreCommand::PreviewCue {
                        kind,
                        custom_path,
                        volume,
                    } => {
                        let samples = match custom_path.as_deref().filter(|p| !p.trim().is_empty()) {
                            Some(path_str) => match mumble_dsp::decode_wav_cue_48k(Path::new(path_str)) {
                                Ok(pcm) => pcm,
                                Err(err) => {
                                    push_system_log(
                                        &snapshot,
                                        &format!("Cue preview failed: {err}"),
                                    );
                                    notify_structural(&snapshot_version, &ui_notify);
                                    continue;
                                }
                            },
                            None => mumble_dsp::render_builtin_cue(kind),
                        };
                        let dur_ms = ((samples.len() as u64) * 1000) / (INTERNAL_SAMPLE_RATE as u64);
                        let was_cold = stream_ctrl.is_none();
                        if was_cold {
                            sync_audio_streams(
                                true,
                                false,
                                &mut stream_ctrl,
                                &applied_audio,
                                &diagnostics,
                                &audio_active,
                                &tx_swap_tx,
                                &tx_wake,
                                &wake_gate,
                                &mixer_tx,
                                &snapshot_version,
                                &ui_notify,
                            );
                        }
                        if active.is_none() && !audio_preview && !loopback_test {
                            let hold = cue_hold_ms(dur_ms, was_cold);
                            let next = tokio::time::Instant::now() + Duration::from_millis(hold);
                            cue_audio_deadline = Some(match cue_audio_deadline {
                                Some(cur) if cur > next => cur,
                                _ => next,
                            });
                        }
                        let _ = mixer_tx.send(MixerMessage::PlayCueOneshot(
                            samples,
                            volume.clamp(0.0, 1.5),
                        ));
                    }
                    CoreCommand::PreviewTts { text, volume, rate } => {
                        tts_engine.speak(text, volume, rate, true);
                    }
                    CoreCommand::PingServers(targets) => {
                        tokio::spawn(ping_servers_task(
                            targets,
                            Arc::clone(&snapshot),
                            Arc::clone(&snapshot_version),
                            Arc::clone(&ui_notify),
                        ));
                    }
                    CoreCommand::DeleteKnownCert(key) => {
                        if let Ok(mut cfg) = config.lock() {
                            cfg.known_certs.remove(&key);
                            let _ = cfg.save_to_dir(&config_dir);
                        }
                    }
                    CoreCommand::ClearKnownCerts => {
                        if let Ok(mut cfg) = config.lock() {
                            cfg.known_certs.clear();
                            let _ = cfg.save_to_dir(&config_dir);
                        }
                    }
                    CoreCommand::SetSelfMute(_)
                    | CoreCommand::SetSelfDeaf(_)
                    | CoreCommand::ToggleSelfMute
                    | CoreCommand::ToggleSelfDeaf => {}
                    CoreCommand::SetMasterVolume(volume) => {
                        let clamped = volume.clamp(0.0, 2.0);
                        applied_audio.master_volume = clamped;
                        if let Some(prev) = active_preview_audio.as_mut() {
                            prev.master_volume = clamped;
                        }
                        if active_preview_audio.as_ref() == Some(&applied_audio) {
                            active_preview_audio = None;
                        }
                        sync_live_preview(&active_preview_audio);
                        let mut snapshot_audio = applied_audio.clone();
                        if let Ok(mut s) = snapshot.write() {
                            s.audio_settings.master_volume = clamped;
                            snapshot_audio = s.audio_settings.clone();
                        }
                        let eff_audio = active_preview_audio.as_ref().unwrap_or(&snapshot_audio);
                        let eff_deaf = read_self_voice().1 || server_rx_deaf.load(Ordering::Relaxed);
                        effective_deaf.store(eff_deaf, Ordering::Release);
                        let _ = mixer_tx.send(MixerMessage::UpdateConfig(mixer_cfg_from(eff_audio, eff_deaf)));
                        if let Ok(mut cfg) = config.lock() {
                            cfg.audio.master_volume = clamped;
                            let _ = cfg.save_to_dir(&config_dir);
                        }
                        notify_structural(&snapshot_version, &ui_notify);
                    }
                    CoreCommand::SetUserVolume { session, volume } => {
                        live_volume_overrides.remove(&session);
                        update_user_pref(
                            session,
                            &config_dir,
                            &config,
                            &snapshot,
                            &mixer_tx,
                            &mut last_sent_mixer_prefs,
                            |p| {
                                p.volume = volume.clamp(0.0, 2.5);
                            },
                        );
                        notify_structural(&snapshot_version, &ui_notify);
                    }
                    CoreCommand::SetUserVolumeLive { session, volume } => {
                        let clamped = volume.clamp(0.0, 2.5);
                        let mut server_prio = false;
                        let updated_prefs = if let Ok(mut s) = snapshot.write()
                            && let Some(u) = s.users.get_mut(&session)
                        {
                            u.prefs.volume = clamped;
                            server_prio = u.server_priority;
                            Some(u.prefs)
                        } else {
                            None
                        };
                        if let Some(prefs) = updated_prefs {
                            live_volume_overrides.insert(session, (clamped, Instant::now()));
                            let entry = last_sent_mixer_prefs
                                .entry(session)
                                .or_insert((prefs, server_prio));
                            entry.0 = prefs;
                            let _ = mixer_tx.send(MixerMessage::SetUserPrefs(session, prefs));
                        }
                    }
                    CoreCommand::UpdateUserPrefs {
                        session,
                        prefs,
                        ignore_messages,
                    } => {
                        live_volume_overrides.remove(&session);
                        let mut cleaned = prefs;
                        cleaned.volume = cleaned.volume.clamp(0.0, 2.5);
                        let mut server_prio = false;
                        let pref_key = if let Ok(mut s) = snapshot.write()
                            && let Some(u) = s.users.get_mut(&session)
                        {
                            u.prefs = cleaned;
                            u.ignore_messages = ignore_messages;
                            server_prio = u.server_priority;
                            Some(pref_key_for(u.cert_hash.as_deref(), &u.name))
                        } else {
                            None
                        };
                        if let Some(key) = pref_key {
                            let entry = last_sent_mixer_prefs
                                .entry(session)
                                .or_insert((cleaned, server_prio));
                            entry.0 = cleaned;
                            let _ = mixer_tx.send(MixerMessage::SetUserPrefs(session, cleaned));
                            if let Ok(mut cfg) = config.lock() {
                                cfg.per_user_prefs.insert(
                                    key,
                                    SavedUserPrefs {
                                        volume: cleaned.volume,
                                        local_mute: cleaned.local_mute,
                                        local_priority: cleaned.local_priority,
                                        ns_mode: cleaned.ns_mode.into(),
                                        gated_lufs_enabled: cleaned.gated_lufs_enabled,
                                        spatial_seat: cleaned.spatial_seat.into(),
                                        ignore_messages,
                                    },
                                );
                                let _ = cfg.save_to_dir(&config_dir);
                            }
                        }
                        notify_structural(&snapshot_version, &ui_notify);
                    }
                    CoreCommand::SetUserLocalMute { session, muted } => {
                        update_user_pref(
                            session,
                            &config_dir,
                            &config,
                            &snapshot,
                            &mixer_tx,
                            &mut last_sent_mixer_prefs,
                            |p| {
                                p.local_mute = muted;
                            },
                        );
                        notify_structural(&snapshot_version, &ui_notify);
                    }
                    CoreCommand::SetUserLocalPriority { session, priority } => {
                        update_user_pref(
                            session,
                            &config_dir,
                            &config,
                            &snapshot,
                            &mixer_tx,
                            &mut last_sent_mixer_prefs,
                            |p| {
                                p.local_priority = priority;
                            },
                        );
                        notify_structural(&snapshot_version, &ui_notify);
                    }
                    CoreCommand::SetUserNsMode { session, mode } => {
                        update_user_pref(
                            session,
                            &config_dir,
                            &config,
                            &snapshot,
                            &mixer_tx,
                            &mut last_sent_mixer_prefs,
                            |p| {
                                p.ns_mode = mode;
                            },
                        );
                        notify_structural(&snapshot_version, &ui_notify);
                    }
                    CoreCommand::SetUserGatedLufs { session, enabled } => {
                        update_user_pref(
                            session,
                            &config_dir,
                            &config,
                            &snapshot,
                            &mixer_tx,
                            &mut last_sent_mixer_prefs,
                            |p| {
                                p.gated_lufs_enabled = enabled;
                            },
                        );
                        notify_structural(&snapshot_version, &ui_notify);
                    }
                    CoreCommand::ResetUserLufs { session } => {
                        let _ = mixer_tx.send(MixerMessage::ResetUserLufs(session));
                    }
                    CoreCommand::UpdateAudioSettings(new_audio) => {
                        let prev_aec =
                            applied_audio.enable_aec3 && applied_audio.loopback_aec_enabled;
                        let next_aec = new_audio.enable_aec3 && new_audio.loopback_aec_enabled;
                        let need_stream_restart = applied_audio.input_device_id != new_audio.input_device_id
                            || applied_audio.output_device_id != new_audio.output_device_id
                            || prev_aec != next_aec;
                        if (applied_audio.cue_volume - new_audio.cue_volume).abs() > 1e-4 {
                            let _ = mixer_tx.send(MixerMessage::SetCueVolume(new_audio.cue_volume));
                        }
                        for k in applied_audio.custom_cue_paths.keys() {
                            if !new_audio.custom_cue_paths.contains_key(k)
                                && let Some(kind) = mumble_dsp::CueKind::from_config_key(k)
                            {
                                cue_durations_ms[kind as usize] =
                                    mumble_dsp::builtin_cue_duration_ms(kind);
                                let _ = mixer_tx.send(MixerMessage::SetCustomCue(kind, None));
                            }
                        }
                        for (k, p) in &new_audio.custom_cue_paths {
                            if applied_audio.custom_cue_paths.get(k) != Some(p)
                                && let Some(kind) = mumble_dsp::CueKind::from_config_key(k)
                            {
                                match mumble_dsp::decode_wav_cue_48k(Path::new(p)) {
                                    Ok(samples) => {
                                        let ms = ((samples.len() as u64) * 1000)
                                            / (INTERNAL_SAMPLE_RATE as u64);
                                        cue_durations_ms[kind as usize] = ms;
                                        let _ = mixer_tx
                                            .send(MixerMessage::SetCustomCue(kind, Some(samples)));
                                    }
                                    Err(err) => {
                                        tracing::warn!(cue = k, path = p, error = %err, "custom cue WAV load failed");
                                        push_system_log(
                                            &snapshot,
                                            &format!("Custom sound cue '{k}' failed to load: {err}"),
                                        );
                                        cue_durations_ms[kind as usize] =
                                            mumble_dsp::builtin_cue_duration_ms(kind);
                                        let _ = mixer_tx.send(MixerMessage::SetCustomCue(kind, None));
                                    }
                                }
                            }
                        }
                        applied_audio = new_audio.clone();
                        active_preview_audio = None;
                        sync_live_preview(&active_preview_audio);

                        {
                            let mut cfg = config.lock().unwrap_or_else(|e| e.into_inner());
                            cfg.audio = new_audio.clone();
                            let _ = cfg.save_to_dir(&config_dir);
                        }
                        let (cur_self_muted, cur_self_deaf) = read_self_voice();
                        let bw = server_max_bw.load(Ordering::Relaxed);
                        let eff_tx = effective_tx_config_with_dir(
                            &new_audio,
                            &config_dir,
                            cached_vp_ref_pcm.clone(),
                            (bw > 0).then_some(bw),
                            applied_force_tcp,
                        );
                        wake_gate.ptt_mode.store(
                            eff_tx.transmit_mode == TransmitMode::PushToTalk,
                            Ordering::Release,
                        );
                        let _ = tx_cfg_tx.send(TxThreadMsg::UpdateConfig(Box::new(eff_tx), cur_self_muted));
                        if let Some(t) = &tx_wake {
                            t.unpark();
                        }
                        let eff_deaf = cur_self_deaf || server_rx_deaf.load(Ordering::Relaxed);
                        let _ = mixer_tx.send(MixerMessage::UpdateConfig(mixer_cfg_from(&new_audio, eff_deaf)));

                        let want_audio = active.is_some()
                            || in_flight_connect.is_some()
                            || audio_preview
                            || loopback_test
                            || enroll_active
                            || cue_audio_deadline.is_some();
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
                                &wake_gate,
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
                    CoreCommand::PreviewAudioSettings(preview_audio) => {
                        active_preview_audio = if preview_audio == applied_audio {
                            None
                        } else {
                            Some(preview_audio.clone())
                        };
                        sync_live_preview(&active_preview_audio);
                        let (cur_self_muted, cur_self_deaf) = read_self_voice();
                        let bw = server_max_bw.load(Ordering::Relaxed);
                        let eff_tx = effective_tx_config_with_dir(
                            &preview_audio,
                            &config_dir,
                            cached_vp_ref_pcm.clone(),
                            (bw > 0).then_some(bw),
                            applied_force_tcp,
                        );
                        wake_gate.ptt_mode.store(
                            eff_tx.transmit_mode == TransmitMode::PushToTalk,
                            Ordering::Release,
                        );
                        let _ = tx_cfg_tx.send(TxThreadMsg::UpdateConfig(Box::new(eff_tx), cur_self_muted));
                        if let Some(t) = &tx_wake {
                            t.unpark();
                        }
                        let eff_deaf = cur_self_deaf || server_rx_deaf.load(Ordering::Relaxed);
                        let _ = mixer_tx.send(MixerMessage::UpdateConfig(mixer_cfg_from(
                            &preview_audio,
                            eff_deaf,
                        )));
                    }
                    CoreCommand::StartVoiceprintEnroll => {
                        enroll_active = true;
                        wake_gate.enroll_active.store(true, Ordering::Release);
                        diagnostics.set_voiceprint_enroll_state(true, 0);
                        // Enqueue StartEnroll BEFORE spinning up/unparking capture streams so the
                        // very first capture frame cannot overwrite voiceprint_enrolling to false.
                        let _ = tx_cfg_tx.send(TxThreadMsg::StartEnroll);
                        sync_audio_streams(
                            true,
                            false,
                            &mut stream_ctrl,
                            active_preview_audio.as_ref().unwrap_or(&applied_audio),
                            &diagnostics,
                            &audio_active,
                            &tx_swap_tx,
                            &tx_wake,
                            &wake_gate,
                            &mixer_tx,
                            &snapshot_version,
                            &ui_notify,
                        );
                        if let Some(t) = &tx_wake {
                            t.unpark();
                        }
                    }
                    CoreCommand::CancelVoiceprintEnroll => {
                        enroll_active = false;
                        wake_gate.enroll_active.store(false, Ordering::Release);
                        diagnostics.set_voiceprint_enroll_state(false, 0);
                        if !audio_preview
                            && !loopback_test
                            && active.is_none()
                            && in_flight_connect.is_none()
                        {
                            active_preview_audio = None;
                            sync_live_preview(&active_preview_audio);
                        }
                        let _ = tx_cfg_tx.send(TxThreadMsg::CancelEnroll);
                        if let Some(t) = &tx_wake {
                            t.unpark();
                        }
                        sync_audio_streams(
                            active.is_some()
                                || in_flight_connect.is_some()
                                || audio_preview
                                || loopback_test
                                || cue_audio_deadline.is_some(),
                            false,
                            &mut stream_ctrl,
                            active_preview_audio.as_ref().unwrap_or(&applied_audio),
                            &diagnostics,
                            &audio_active,
                            &tx_swap_tx,
                            &tx_wake,
                            &wake_gate,
                            &mixer_tx,
                            &snapshot_version,
                            &ui_notify,
                        );
                    }
                    CoreCommand::ClearVoiceprint => {
                        crate::config::clear_voiceprint_ref_wav(&config_dir);
                        cached_vp_ref_pcm = None;
                        applied_audio.speaker_profile = None;
                        applied_audio.set_voiceprint_mode(crate::config::ConfigVoiceprintMode::Off);
                        if let Some(prev) = active_preview_audio.as_mut() {
                            prev.speaker_profile = None;
                            prev.set_voiceprint_mode(crate::config::ConfigVoiceprintMode::Off);
                        }
                        sync_live_preview(&active_preview_audio);
                        {
                            let mut cfg = config.lock().unwrap_or_else(|e| e.into_inner());
                            cfg.audio.speaker_profile = None;
                            cfg.audio
                                .set_voiceprint_mode(crate::config::ConfigVoiceprintMode::Off);
                            let _ = cfg.save_to_dir(&config_dir);
                        }
                        let eff_audio = active_preview_audio.as_ref().unwrap_or(&applied_audio);
                        let (cur_self_muted, _) = read_self_voice();
                        let bw = server_max_bw.load(Ordering::Relaxed);
                        let _ = tx_cfg_tx.send(TxThreadMsg::UpdateConfig(
                            Box::new(effective_tx_config_with_dir(
                                eff_audio,
                                &config_dir,
                                cached_vp_ref_pcm.clone(),
                                (bw > 0).then_some(bw),
                                applied_force_tcp,
                            )),
                            cur_self_muted,
                        ));
                        if let Some(t) = &tx_wake {
                            t.unpark();
                        }
                        if let Ok(mut s) = snapshot.write() {
                            s.audio_settings.speaker_profile = None;
                            s.audio_settings
                                .set_voiceprint_mode(crate::config::ConfigVoiceprintMode::Off);
                        }
                        notify_structural(&snapshot_version, &ui_notify);
                    }
                    CoreCommand::ReloadTseAssets => {
                        cached_vp_ref_pcm =
                            crate::config::load_voiceprint_ref_wav(&config_dir).map(Arc::new);
                        let eff_audio = active_preview_audio.as_ref().unwrap_or(&applied_audio);
                        let (cur_self_muted, _) = read_self_voice();
                        let bw = server_max_bw.load(Ordering::Relaxed);
                        let _ = tx_cfg_tx.send(TxThreadMsg::UpdateConfig(
                            Box::new(effective_tx_config_with_dir(
                                eff_audio,
                                &config_dir,
                                cached_vp_ref_pcm.clone(),
                                (bw > 0).then_some(bw),
                                applied_force_tcp,
                            )),
                            cur_self_muted,
                        ));
                        if let Some(t) = &tx_wake {
                            t.unpark();
                        }
                        notify_structural(&snapshot_version, &ui_notify);
                    }
                    CoreCommand::UpdateTtsSettings(new_tts) => {
                        {
                            let mut cfg = config.lock().unwrap_or_else(|e| e.into_inner());
                            cfg.tts = new_tts.clone();
                            let _ = cfg.save_to_dir(&config_dir);
                        }
                        applied_tts = new_tts;
                        if !applied_tts.enabled {
                            tts_engine.stop_and_unload();
                        }
                        notify_structural(&snapshot_version, &ui_notify);
                    }
                    CoreCommand::SetAudioPreview(preview) => {
                        audio_preview = preview;
                        wake_gate.mic_preview.store(preview, Ordering::Release);
                        if !preview
                            && !loopback_test
                            && !enroll_active
                            && active.is_none()
                            && in_flight_connect.is_none()
                        {
                            active_preview_audio = None;
                            sync_live_preview(&active_preview_audio);
                        }
                        if let Some(t) = &tx_wake {
                            t.unpark();
                        }
                        sync_audio_streams(
                            active.is_some()
                                || in_flight_connect.is_some()
                                || audio_preview
                                || loopback_test
                                || enroll_active
                                || cue_audio_deadline.is_some(),
                            false,
                            &mut stream_ctrl,
                            active_preview_audio.as_ref().unwrap_or(&applied_audio),
                            &diagnostics,
                            &audio_active,
                            &tx_swap_tx,
                            &tx_wake,
                            &wake_gate,
                            &mixer_tx,
                            &snapshot_version,
                            &ui_notify,
                        );
                    }
                    CoreCommand::RefreshDevices => {
                        let tx = async_res_tx.clone();
                        tokio::spawn(async move {
                            if let Ok(devs) = tokio::task::spawn_blocking(enumerate_audio_devices).await {
                                let _ = tx.send(AsyncTaskResult::DevicesRefreshed(devs));
                            }
                        });
                    }
                    CoreCommand::RespondTofu { prompt_id, decision } => {
                        if let Some(pending) = pending_tofu.take()
                            && pending.prompt_id == prompt_id
                        {
                            if let Ok(mut s) = snapshot.write() {
                                s.pending_tofu = None;
                            }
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
                                    begin_connect(
                                        pending.connect,
                                        &mut in_flight_connect,
                                        &mut stream_ctrl,
                                        &applied_audio,
                                    );
                                }
                                TofuDecision::TrustOnce => {
                                    let mut req = pending.connect;
                                    req.once_trusted_sha256 = Some(pending.cert.sha256_hex.clone());
                                    begin_connect(
                                        req,
                                        &mut in_flight_connect,
                                        &mut stream_ctrl,
                                        &applied_audio,
                                    );
                                }
                            }
                        }
                    }
                }
                }
            }

            conn_res = poll_connect_task(&mut in_flight_connect) => {
                in_flight_connect = None;
                let cfg_now = config.lock().unwrap_or_else(|e| e.into_inner()).clone();
                match conn_res {
                    Ok(ConnectOutcome::Connected {
                        req,
                        handle,
                        proto_events: next_proto,
                        voice_events: next_voice,
                        voice,
                        seen_cert,
                        used_force_tcp,
                    }) => {
                        if used_force_tcp {
                            push_system_log(&snapshot, "TCP voice tunnel forced by network settings.");
                        }
                        let state = handle.state();
                        let own_png_opt = load_own_avatar(&config_dir);
                        let own_sha1_opt = own_png_opt.as_deref().map(cert_hash);
                        if let (Some(own_png), Some(own_sha1)) = (&own_png_opt, &own_sha1_opt)
                            && !avatar_cache.contains_key(own_sha1)
                        {
                            let decoded_own = decode_avatar_rgba(own_png, 128).map(Arc::new);
                            cache_insert_avatar(
                                &mut avatar_cache,
                                &mut avatar_cache_tick,
                                own_sha1.clone(),
                                decoded_own,
                            );
                        }
                        sync_avatars_and_request_missing(
                            &handle,
                            &state,
                            &mut avatar_cache,
                            &mut avatar_cache_tick,
                            &mut requested_avatar_hashes,
                        );
                        sync_server_state(
                            &state,
                            &config,
                            &snapshot,
                            &mixer_tx,
                            &avatar_cache,
                            &mut listener_volumes,
                            &mut pending_listener_volumes,
                            &mut pending_listening,
                            &mut last_sent_mixer_prefs,
                            &mut live_volume_overrides,
                            &mut session_channels,
                            &mut last_channel_roster,
                            &mut rich_cache,
                            &self_voice,
                            &recording_flag,
                            &effective_deaf,
                            &server_tx_blocked,
                            &server_rx_deaf,
                            &tx_wake,
                        );
                        let (cur_self_muted, cur_self_deaf) = read_self_voice();
                        let eff_deaf = cur_self_deaf || server_rx_deaf.load(Ordering::Relaxed);
                        let _ = mixer_tx.send(MixerMessage::UpdateConfig(mixer_cfg_from(
                            &cfg_now.audio,
                            eff_deaf,
                        )));

                        let max_img = state.server.image_message_length.unwrap_or(0);
                        if let (Some(own_png), Some(own_sha1)) = (own_png_opt, own_sha1_opt) {
                            let server_matches = state
                                .own_user()
                                .and_then(|u| u.texture_hash.as_deref())
                                .map(bytes_to_hex)
                                .as_deref()
                                == Some(own_sha1.as_str());
                            if !server_matches {
                                if max_img > 0 && own_png.len() > max_img as usize {
                                    match prepare_upload_avatar_bytes(&own_png, max_img as usize) {
                                        Ok(adapted) => {
                                            let adapted_len = adapted.len();
                                            let _ = handle.set_texture(adapted);
                                            push_system_log(
                                                &snapshot,
                                                &format!(
                                                    "Auto-compressed avatar for server limit ({:.1} KB -> {:.1} KB / {:.1} KB max).",
                                                    own_png.len() as f32 / 1024.0,
                                                    adapted_len as f32 / 1024.0,
                                                    max_img as f32 / 1024.0
                                                ),
                                            );
                                        }
                                        Err(_) => {
                                            push_system_log(
                                                &snapshot,
                                                &format!(
                                                    "Skipped auto avatar upload ({:.1} KB exceeds server {:.1} KB limit).",
                                                    own_png.len() as f32 / 1024.0,
                                                    max_img as f32 / 1024.0
                                                ),
                                            );
                                        }
                                    }
                                } else {
                                    let _ = handle.set_texture(own_png);
                                }
                            }
                        }

                        if !req.initial_channel.is_empty() {
                            let mut cur_cid = 0u32;
                            let mut found_all = true;
                            for seg in &req.initial_channel {
                                if let Some(child) = state
                                    .channels
                                    .values()
                                    .find(|c| c.parent == Some(cur_cid) && c.id != cur_cid && c.name == *seg)
                                {
                                    cur_cid = child.id;
                                } else {
                                    found_all = false;
                                    break;
                                }
                            }
                            if found_all && cur_cid != 0 {
                                let _ = handle.join_channel(cur_cid);
                            }
                        }

                        let server_name = state
                            .channels
                            .get(&0)
                            .map(|c| c.name.clone())
                            .filter(|n| !n.is_empty())
                            .unwrap_or_else(|| format!("{}:{}", req.host, req.port));

                        let (welcome_text, welcome_images, welcome_links) =
                            match state.server.welcome_text.as_deref() {
                                Some(welcome) => {
                                    let (clean, imgs, lnks) = parse_rich_cached(welcome, &mut rich_cache);
                                    if !clean.is_empty() {
                                        push_system_log(&snapshot, &clean);
                                    }
                                    ((!clean.is_empty()).then_some(clean), imgs, lnks)
                                }
                                None => (None, Vec::new(), Vec::new()),
                            };

                        if cur_self_deaf {
                            let _ = handle.set_self_deaf(true);
                        } else if cur_self_muted {
                            let _ = handle.set_self_mute(true);
                        }
                        send_whisper_target(&handle, &cfg_now.whisper, &state);

                        let max_bw = state.server.max_bandwidth;
                        server_max_bw.store(max_bw.unwrap_or(0), Ordering::Release);
                        let _ = tx_cfg_tx.send(TxThreadMsg::UpdateConfig(
                            Box::new(effective_tx_config_with_dir(
                                &cfg_now.audio,
                                &config_dir,
                                cached_vp_ref_pcm.clone(),
                                max_bw,
                                cfg_now.network.force_tcp,
                            )),
                            cur_self_muted,
                        ));
                        if let Some(t) = &tx_wake {
                            t.unpark();
                        }

                        let info_view = ServerInfoView {
                            version: state.server.version.map(|v| v.to_string()),
                            release: state.server.release.clone(),
                            os: state.server.os.clone(),
                            host: req.host.clone(),
                            port: req.port,
                            max_bandwidth_bps: max_bw,
                            max_users: state.server.max_users,
                            allow_html: state.server.allow_html.unwrap_or(true),
                            max_message_length: state.server.message_length,
                            max_image_message_length: state.server.image_message_length,
                            recording_allowed: state.server.recording_allowed.unwrap_or(true),
                            welcome_text,
                            welcome_images,
                            welcome_links,
                            cert_sha256: seen_cert.as_ref().map(|c| c.sha256_hex.clone()),
                            cert_sha1: seen_cert.as_ref().map(|c| c.sha1_hex.clone()),
                            cert_issuer: seen_cert.and_then(|c| c.issuer),
                        };
                        let tokens = handle.access_tokens();
                        let server_name_tts = server_name.clone();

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
                            s.server_info = Some(info_view);
                            s.root_permissions = state.permissions.get(&0).copied();
                            s.access_tokens = tokens;
                            s.user_stats = None;
                            s.active_acl = None;
                            s.acl_error = None;
                            s.acl_user_names.clear();
                            s.ban_list.clear();
                            s.ban_list_seq = 0;
                            s.ban_list_loaded = false;
                            s.ban_list_loading = false;
                            s.ban_list_error = None;
                            s.registered_users.clear();
                            s.registered_users_seq = 0;
                            s.registered_users_loaded = false;
                            s.registered_users_loading = false;
                            s.registered_users_error = None;
                            s.context_actions.clear();
                        }
                        pending_acl_channel = None;
                        list_state = ServerListQueryState::default();
                        reconnect_attempts = 0;

                        proto_events = Some(next_proto);
                        voice_events = next_voice;
                        active = Some(ActiveSession { handle, voice });
                        wake_gate.session_connected.store(true, Ordering::Release);
                        sync_audio_streams(
                            true,
                            false,
                            &mut stream_ctrl,
                            &applied_audio,
                            &diagnostics,
                            &audio_active,
                            &tx_swap_tx,
                            &tx_wake,
                            &wake_gate,
                            &mixer_tx,
                            &snapshot_version,
                            &ui_notify,
                        );
                        if applied_audio.audio_cues_enabled && applied_audio.cue_connect_disconnect {
                            let _ = mixer_tx.send(MixerMessage::PlayCue(mumble_dsp::CueKind::Connected));
                        }
                        if applied_tts.enabled
                            && applied_tts.announce_connect_disconnect
                            && !read_self_voice().1
                        {
                            let zh = current_lang_zh(&config);
                            tts_engine.speak(
                                crate::tts::format_tts_connected(&server_name_tts, zh),
                                applied_tts.volume,
                                applied_tts.rate,
                                true,
                            );
                        }
                        notify_structural(&snapshot_version, &ui_notify);
                    }
                    Ok(ConnectOutcome::CertificateRejected { req, cert }) => {
                        let pid = next_prompt_id;
                        next_prompt_id += 1;
                        let prompt = match check_tofu(&cfg_now, pid, &req.host, req.port, &cert) {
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
                        pending_tofu = Some(PendingTofuState {
                            prompt_id: pid,
                            cert: *cert,
                            connect: req,
                        });
                        if let Ok(mut s) = snapshot.write() {
                            s.status = ConnectionStatus::Disconnected;
                            s.pending_tofu = Some(prompt);
                        }
                        sync_audio_streams(
                            audio_preview || loopback_test || enroll_active || cue_audio_deadline.is_some(),
                            false,
                            &mut stream_ctrl,
                            &cfg_now.audio,
                            &diagnostics,
                            &audio_active,
                            &tx_swap_tx,
                            &tx_wake,
                            &wake_gate,
                            &mixer_tx,
                            &snapshot_version,
                            &ui_notify,
                        );
                        push_system_log(&snapshot, "Certificate verification required.");
                        notify_structural(&snapshot_version, &ui_notify);
                    }
                    Ok(ConnectOutcome::Failed { error, retryable }) => {
                        if let Ok(mut s) = snapshot.write() {
                            s.status = ConnectionStatus::Error(error.clone());
                        }
                        push_system_log(&snapshot, &format!("Connect failed: {error}"));
                        sync_audio_streams(
                            audio_preview || loopback_test || enroll_active || cue_audio_deadline.is_some(),
                            false,
                            &mut stream_ctrl,
                            &cfg_now.audio,
                            &diagnostics,
                            &audio_active,
                            &tx_swap_tx,
                            &tx_wake,
                            &wake_gate,
                            &mixer_tx,
                            &snapshot_version,
                            &ui_notify,
                        );
                        notify_structural(&snapshot_version, &ui_notify);
                        if retryable && cfg_now.network.auto_reconnect && !user_requested_disconnect {
                            let delay = crate::config::compute_reconnect_backoff_secs(
                                cfg_now.network.reconnect_delay_secs,
                                reconnect_attempts,
                                cfg_now.network.reconnect_max_delay_secs,
                            );
                            reconnect_attempts = reconnect_attempts.saturating_add(1);
                            reconnect_deadline =
                                Some(tokio::time::Instant::now() + Duration::from_secs(delay));
                            let zh = current_lang_zh(&config);
                            let msg = if zh {
                                format!("第 {reconnect_attempts} 次自动重连将在 {delay} 秒后进行...")
                            } else {
                                format!("Auto-reconnecting in {delay}s (attempt {reconnect_attempts})...")
                            };
                            push_system_log(&snapshot, &msg);
                            notify_structural(&snapshot_version, &ui_notify);
                        }
                    }
                    Err(join_err) if join_err.is_cancelled() => {}
                    Err(join_err) => {
                        let msg = format!("Connect task error: {join_err}");
                        if let Ok(mut s) = snapshot.write() {
                            s.status = ConnectionStatus::Error(msg.clone());
                        }
                        sync_audio_streams(
                            audio_preview || loopback_test || enroll_active || cue_audio_deadline.is_some(),
                            false,
                            &mut stream_ctrl,
                            &cfg_now.audio,
                            &diagnostics,
                            &audio_active,
                            &tx_swap_tx,
                            &tx_wake,
                            &wake_gate,
                            &mixer_tx,
                            &snapshot_version,
                            &ui_notify,
                        );
                        push_system_log(&snapshot, &msg);
                        notify_structural(&snapshot_version, &ui_notify);
                    }
                }
            }

            Some(task_res) = async_res_rx.recv() => {
                match task_res {
                    AsyncTaskResult::RichImageEncoded { target, clean_text, res } => {
                        match res {
                            Err(reason) => {
                                push_system_log(&snapshot, &format!("Image not sent: {reason}"));
                                notify_structural(&snapshot_version, &ui_notify);
                            }
                            Ok((wire_html, decoded_imgs)) => {
                                send_preencoded_rich_image(
                                    target,
                                    &clean_text,
                                    &wire_html,
                                    decoded_imgs,
                                    active.as_ref(),
                                    &config,
                                    &snapshot,
                                    &snapshot_version,
                                    &ui_notify,
                                );
                            }
                        }
                    }
                    AsyncTaskResult::DevicesRefreshed(devs) => {
                        if let Ok(mut s) = snapshot.write() {
                            s.devices = devs;
                        }
                        notify_structural(&snapshot_version, &ui_notify);
                    }
                }
            }

            maybe_ev = recv_opt(&mut proto_events) => {
                match maybe_ev {
                    Some(ev) => {
                        let was_active = active.is_some();
                        let disconnected_reason = handle_protocol_event(
                            ev,
                            &mut active,
                            &mut proto_events,
                            &mut voice_events,
                            &mut pending_tofu,
                            &config,
                            &snapshot,
                            &snapshot_version,
                            &mixer_tx,
                            &tx_cfg_tx,
                            &tx_wake,
                            &ui_notify,
                            &mut avatar_cache,
                            &mut avatar_cache_tick,
                            &mut requested_avatar_hashes,
                            &mut listener_volumes,
                            &mut pending_listener_volumes,
                            &mut pending_listening,
                            &mut last_sent_mixer_prefs,
                            &mut live_volume_overrides,
                            &mut session_channels,
                            &mut last_channel_roster,
                            &mut rich_cache,
                            &mut recording_active,
                            &recording_flag,
                            &self_voice,
                            &effective_deaf,
                            &server_tx_blocked,
                            &server_rx_deaf,
                            &server_max_bw,
                            &tx_loss_hint,
                            active_preview_audio.as_ref().unwrap_or(&applied_audio),
                            applied_force_tcp,
                            &applied_tts,
                            &mut tts_engine,
                            &config_dir,
                            cached_vp_ref_pcm.as_ref(),
                            &mut pending_acl_channel,
                            &mut list_state,
                        );
                        if was_active && active.is_none() {
                            wake_gate.session_connected.store(false, Ordering::Release);
                            let eff_audio = active_preview_audio.as_ref().unwrap_or(&applied_audio);
                            let _ = tx_cfg_tx.send(TxThreadMsg::UpdateConfig(
                                Box::new(effective_tx_config_with_dir(
                                    eff_audio,
                                    &config_dir,
                                    cached_vp_ref_pcm.clone(),
                                    None,
                                    applied_force_tcp,
                                )),
                                read_self_voice().0,
                            ));
                            if let Some(t) = &tx_wake {
                                t.unpark();
                            }
                            if stream_ctrl.is_some()
                                && applied_audio.audio_cues_enabled
                                && applied_audio.cue_connect_disconnect
                            {
                                let _ = mixer_tx.send(MixerMessage::PlayCue(mumble_dsp::CueKind::Disconnected));
                                let dur = cue_hold_ms(
                                    cue_durations_ms[mumble_dsp::CueKind::Disconnected as usize],
                                    false,
                                );
                                let next = tokio::time::Instant::now() + Duration::from_millis(dur);
                                cue_audio_deadline = Some(match cue_audio_deadline {
                                    Some(cur) if cur > next => cur,
                                    _ => next,
                                });
                            }
                            if applied_tts.enabled
                                && applied_tts.announce_connect_disconnect
                                && !read_self_voice().1
                            {
                                let zh = current_lang_zh(&config);
                                tts_engine.speak(
                                    crate::tts::format_tts_disconnected(zh),
                                    applied_tts.volume,
                                    applied_tts.rate,
                                    true,
                                );
                            }
                            sync_audio_streams(
                                audio_preview || loopback_test || enroll_active || cue_audio_deadline.is_some(),
                                false,
                                &mut stream_ctrl,
                                eff_audio,
                                &diagnostics,
                                &audio_active,
                                &tx_swap_tx,
                                &tx_wake,
                                &wake_gate,
                                &mixer_tx,
                                &snapshot_version,
                                &ui_notify,
                            );
                            if let Some(reason) = disconnected_reason
                                && !user_requested_disconnect
                                && !matches!(reason, DisconnectReason::Requested | DisconnectReason::Kicked { .. })
                                && last_connect_req.is_some()
                            {
                                let (auto_rec, base_delay, max_delay, zh) = {
                                    let cfg = config.lock().unwrap_or_else(|e| e.into_inner());
                                    (
                                        cfg.network.auto_reconnect,
                                        cfg.network.reconnect_delay_secs,
                                        cfg.network.reconnect_max_delay_secs,
                                        cfg.ui.language == crate::config::UiLanguage::Zh,
                                    )
                                };
                                if auto_rec {
                                    let delay_s = crate::config::compute_reconnect_backoff_secs(
                                        base_delay,
                                        reconnect_attempts,
                                        max_delay,
                                    );
                                    reconnect_attempts = reconnect_attempts.saturating_add(1);
                                    reconnect_deadline =
                                        Some(tokio::time::Instant::now() + Duration::from_secs(delay_s));
                                    let msg = if zh {
                                        format!("第 {reconnect_attempts} 次自动重连将在 {delay_s} 秒后进行...")
                                    } else {
                                        format!("Auto-reconnecting in {delay_s}s (attempt {reconnect_attempts})...")
                                    };
                                    push_system_log(&snapshot, &msg);
                                    notify_structural(&snapshot_version, &ui_notify);
                                }
                            }
                        }
                    }
                    None => {
                        let was_active = active.is_some();
                        proto_events = None;
                        if was_active {
                            wake_gate.session_connected.store(false, Ordering::Release);
                            let cfg_now = config.lock().unwrap_or_else(|e| e.into_inner()).clone();
                            let eff_audio = active_preview_audio.as_ref().unwrap_or(&cfg_now.audio);
                            let (cur_self_muted, cur_self_deaf) = read_self_voice();
                            reset_session_state(
                                &mut active,
                                &mut proto_events,
                                &mut voice_events,
                                &mut pending_tofu,
                                &mut avatar_cache,
                                &mut requested_avatar_hashes,
                                &mut listener_volumes,
                                &mut pending_listener_volumes,
                                &mut pending_listening,
                                &mut last_sent_mixer_prefs,
                                &mut live_volume_overrides,
                                &mut session_channels,
                                &mut last_channel_roster,
                                &mut rich_cache,
                                &mut recording_active,
                                &recording_flag,
                                cur_self_deaf,
                                &effective_deaf,
                                &server_tx_blocked,
                                &server_rx_deaf,
                                &server_max_bw,
                                &tx_loss_hint,
                                eff_audio,
                                &mixer_tx,
                                &snapshot,
                                &tx_wake,
                                false,
                            );
                            pending_acl_channel = None;
                            list_state = ServerListQueryState::default();
                            let _ = tx_cfg_tx.send(TxThreadMsg::UpdateConfig(
                                Box::new(effective_tx_config_with_dir(
                                    eff_audio,
                                    &config_dir,
                                    cached_vp_ref_pcm.clone(),
                                    None,
                                    applied_force_tcp,
                                )),
                                cur_self_muted,
                            ));
                            if let Some(t) = &tx_wake {
                                t.unpark();
                            }
                            if let Ok(mut s) = snapshot.write() {
                                s.status = ConnectionStatus::Disconnected;
                            }
                            sync_audio_streams(
                                audio_preview || loopback_test || enroll_active || cue_audio_deadline.is_some(),
                                false,
                                &mut stream_ctrl,
                                eff_audio,
                                &diagnostics,
                                &audio_active,
                                &tx_swap_tx,
                                &tx_wake,
                                &wake_gate,
                                &mixer_tx,
                                &snapshot_version,
                                &ui_notify,
                            );
                            push_system_log(&snapshot, "Control connection closed.");
                            notify_structural(&snapshot_version, &ui_notify);
                            if !user_requested_disconnect
                                && cfg_now.network.auto_reconnect
                                && last_connect_req.is_some()
                            {
                                let delay = crate::config::compute_reconnect_backoff_secs(
                                    cfg_now.network.reconnect_delay_secs,
                                    reconnect_attempts,
                                    cfg_now.network.reconnect_max_delay_secs,
                                );
                                reconnect_attempts = reconnect_attempts.saturating_add(1);
                                reconnect_deadline =
                                    Some(tokio::time::Instant::now() + Duration::from_secs(delay));
                                let zh = cfg_now.ui.language == crate::config::UiLanguage::Zh;
                                let msg = if zh {
                                    format!("第 {reconnect_attempts} 次自动重连将在 {delay} 秒后进行...")
                                } else {
                                    format!("Auto-reconnecting in {delay}s (attempt {reconnect_attempts})...")
                                };
                                push_system_log(&snapshot, &msg);
                                notify_structural(&snapshot_version, &ui_notify);
                            }
                        }
                    }
                }
            }

            maybe_vev = recv_opt(&mut voice_events) => {
                match maybe_vev {
                    Some(VoiceEvent::Packet(pkt)) => {
                        let listener_gain = if pkt.via_listener {
                            session_channels
                                .get(&pkt.session)
                                .and_then(|cid| listener_volumes.get(cid).copied())
                                .unwrap_or(1.0)
                        } else {
                            1.0
                        };
                        let _ = mixer_tx.send(MixerMessage::Packet(pkt, listener_gain));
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
                let mut route_pkt = |pkt: TxEncodedPacket| {
                    if loopback_test {
                        let seq = loopback_seq;
                        loopback_seq = loopback_seq.wrapping_add(u64::from(pkt.frames_10ms.max(1)));
                        let _ = mixer_tx.send(MixerMessage::LoopbackPacket {
                            seq,
                            payload: pkt.payload,
                            is_last: pkt.is_last,
                        });
                    } else if let Some(sess) = &active
                        && let Some(vt) = &sess.voice
                        && ((!wake_gate.self_muted.load(Ordering::Relaxed)
                            && !server_tx_blocked.load(Ordering::Relaxed))
                            || pkt.is_last)
                    {
                        vt.send_audio(
                            OutgoingAudio::new(pkt.payload, pkt.frames_10ms, pkt.is_last)
                                .to_target(pkt.target),
                        );
                    }
                };
                route_pkt(first_pkt);
                while let Ok(pkt) = tx_opus_rx.try_recv() {
                    route_pkt(pkt);
                }
            }

            _ = tick_if_active(&mut stats_interval, active.is_some()) => {
                if let Some(sess) = &active
                    && let Some(vt) = &sess.voice
                {
                    let st = vt.stats();
                    let udp_ping = st.rtt.map(|d| UdpPing {
                        avg_ms: d.as_secs_f32() * 1000.0,
                        packets: st.audio_received.min(u64::from(u32::MAX)) as u32,
                    });
                    sess.handle.report_voice_link(udp_ping, st.crypt);

                    let tr = map_transport(st.transport);
                    let rtt = st.rtt.map(|d| d.as_millis() as u32);
                    let loss = st.loss * 100.0;
                    let loss_hint = if loss.is_finite() {
                        (loss.round() as i32).clamp(0, 40)
                    } else {
                        0
                    };
                    tx_loss_hint.store(loss_hint, Ordering::Relaxed);
                    let whisper_now = whisper_active.load(Ordering::Relaxed);
                    let mut changed = false;
                    if let Ok(mut s) = snapshot.write() {
                        let rtt_sig = s.udp_rtt_ms != rtt
                            && match (s.udp_rtt_ms, rtt) {
                                (Some(a), Some(b)) => {
                                    a.abs_diff(b) >= 5
                                        || last_rtt_notify.elapsed() >= Duration::from_secs(5)
                                }
                                _ => true,
                            };
                        let non_rtt_changed = s.transport != tr
                            || (s.packet_loss_pct - loss).abs() > 0.2
                            || s.whisper_active != whisper_now;
                        if non_rtt_changed || rtt_sig {
                            s.transport = tr;
                            s.udp_rtt_ms = rtt;
                            s.packet_loss_pct = loss;
                            s.whisper_active = whisper_now;
                            if rtt_sig {
                                last_rtt_notify = Instant::now();
                            }
                            changed = true;
                        }
                    }
                    if changed {
                        notify_structural(&snapshot_version, &ui_notify);
                    }
                }
            }

            _ = sleep_until_some_instant(reconnect_deadline) => {
                reconnect_deadline = None;
                let cfg_now = config.lock().unwrap_or_else(|e| e.into_inner()).clone();
                if active.is_none()
                    && in_flight_connect.is_none()
                    && !user_requested_disconnect
                    && cfg_now.network.auto_reconnect
                    && let Some(req) = last_connect_req.clone()
                {
                    begin_connect(req, &mut in_flight_connect, &mut stream_ctrl, &applied_audio);
                }
            }

            _ = sleep_until_some_instant(cue_audio_deadline) => {
                cue_audio_deadline = None;
                sync_audio_streams(
                    active.is_some() || in_flight_connect.is_some() || audio_preview || loopback_test || enroll_active,
                    false,
                    &mut stream_ctrl,
                    &applied_audio,
                    &diagnostics,
                    &audio_active,
                    &tx_swap_tx,
                    &tx_wake,
                    &wake_gate,
                    &mixer_tx,
                    &snapshot_version,
                    &ui_notify,
                );
            }
        }
    }

    tts_engine.stop_and_unload();
    if let Some(jh) = in_flight_connect.take() {
        jh.abort();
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

async fn poll_connect_task(
    task: &mut Option<tokio::task::JoinHandle<ConnectOutcome>>,
) -> Result<ConnectOutcome, tokio::task::JoinError> {
    match task {
        Some(jh) => jh.await,
        None => std::future::pending().await,
    }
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

async fn sleep_until_some_instant(deadline: Option<tokio::time::Instant>) {
    match deadline {
        Some(t) => tokio::time::sleep_until(t).await,
        None => std::future::pending().await,
    }
}

fn spawn_connect_task(
    req: PendingConnect,
    config_dir: PathBuf,
    known_certs: HashMap<String, crate::config::PinnedCert>,
    force_tcp: bool,
) -> tokio::task::JoinHandle<ConnectOutcome> {
    tokio::spawn(async move {
        let identity = load_or_generate_identity(&config_dir);
        let host_c = req.host.clone();
        let port_c = req.port;
        let once_hash = req.once_trusted_sha256.clone();
        let seen_cert_slot: Arc<Mutex<Option<ServerCert>>> = Arc::new(Mutex::new(None));
        let seen_cert_c = Arc::clone(&seen_cert_slot);

        let verify_cfg = AppConfig {
            known_certs,
            ..Default::default()
        };

        let verify_cert = Arc::new(move |cert: &ServerCert| -> bool {
            if let Ok(mut slot) = seen_cert_c.lock() {
                *slot = Some(cert.clone());
            }
            if once_hash.as_deref() == Some(cert.sha256_hex.as_str()) {
                return true;
            }
            matches!(
                check_tofu(&verify_cfg, 0, &host_c, port_c, cert),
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
                let seen_cert = seen_cert_slot
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .take()
                    .map(Box::new);
                let voice_addr = if force_tcp {
                    SocketAddr::from(([127, 0, 0, 1], 1))
                } else {
                    resolve_socket_addr(&req.host, req.port)
                        .await
                        .unwrap_or_else(|_| SocketAddr::from(([127, 0, 0, 1], 1)))
                };
                let (voice, voice_events) = match VoiceTransport::start(handle.clone(), voice_addr).await {
                    Ok((vt, vev)) => (Some(vt), Some(vev)),
                    Err(e) => {
                        tracing::warn!("VoiceTransport start failed: {e}");
                        (None, None)
                    }
                };
                ConnectOutcome::Connected {
                    req,
                    handle,
                    proto_events: conn.events,
                    voice_events,
                    voice,
                    seen_cert,
                    used_force_tcp: force_tcp,
                }
            }
            Err(ConnectError::CertificateRejected(cert)) => {
                ConnectOutcome::CertificateRejected { req, cert }
            }
            Err(err) => {
                let retryable = !matches!(
                    err,
                    ConnectError::Rejected { .. } | ConnectError::InvalidAddress(_)
                );
                ConnectOutcome::Failed {
                    error: err.to_string(),
                    retryable,
                }
            }
        }
    })
}

#[allow(clippy::too_many_arguments)]
fn handle_protocol_event(
    ev: Event,
    active: &mut Option<ActiveSession>,
    proto_events: &mut Option<tokio_mpsc::UnboundedReceiver<Event>>,
    voice_events: &mut Option<tokio_mpsc::UnboundedReceiver<VoiceEvent>>,
    pending_tofu: &mut Option<PendingTofuState>,
    config: &Arc<Mutex<AppConfig>>,
    snapshot: &Arc<RwLock<UiSnapshot>>,
    snapshot_version: &Arc<AtomicU64>,
    mixer_tx: &Sender<MixerMessage>,
    tx_cfg_tx: &Sender<TxThreadMsg>,
    tx_wake: &Option<thread::Thread>,
    ui_notify: &UiNotifyCallback,
    avatar_cache: &mut AvatarCacheMap,
    avatar_cache_tick: &mut u64,
    requested_avatar_hashes: &mut HashMap<String, Instant>,
    listener_volumes: &mut HashMap<u32, f32>,
    pending_listener_volumes: &mut HashMap<u32, (f32, Instant)>,
    pending_listening: &mut HashMap<u32, (bool, Instant)>,
    last_sent_mixer_prefs: &mut HashMap<u32, (UserRxPrefs, bool)>,
    live_volume_overrides: &mut HashMap<u32, (f32, Instant)>,
    session_channels: &mut HashMap<u32, u32>,
    last_channel_roster: &mut Vec<u32>,
    rich_cache: &mut RichParsedCache,
    recording_active: &mut bool,
    recording_flag: &AtomicBool,
    self_voice: &Arc<Mutex<SelfVoiceState>>,
    effective_deaf: &AtomicBool,
    server_tx_blocked: &AtomicBool,
    server_rx_deaf: &AtomicBool,
    server_max_bw: &AtomicU32,
    tx_loss_hint: &AtomicI32,
    audio_cfg: &AudioSettings,
    force_tcp: bool,
    tts_cfg: &TtsSettings,
    tts_engine: &mut crate::tts::TtsEngine,
    config_dir: &Path,
    cached_vp_ref_pcm: Option<&Arc<Vec<f32>>>,
    pending_acl_channel: &mut Option<u32>,
    list_state: &mut ServerListQueryState,
) -> Option<DisconnectReason> {
    let (self_muted, self_deaf) = {
        let st = self_voice.lock().unwrap_or_else(|e| e.into_inner());
        (st.self_muted, st.self_deaf)
    };
    match ev {
        Event::ChannelUpdated(_) | Event::ChannelRemoved(_) => {
            if let Some(sess) = active {
                let state = sess.handle.state();
                sync_avatars_and_request_missing(
                    &sess.handle,
                    &state,
                    avatar_cache,
                    avatar_cache_tick,
                    requested_avatar_hashes,
                );
                sync_server_state(
                    &state,
                    config,
                    snapshot,
                    mixer_tx,
                    avatar_cache,
                    listener_volumes,
                    pending_listener_volumes,
                    pending_listening,
                    last_sent_mixer_prefs,
                    live_volume_overrides,
                    session_channels,
                    last_channel_roster,
                    rich_cache,
                    self_voice,
                    recording_flag,
                    effective_deaf,
                    server_tx_blocked,
                    server_rx_deaf,
                    tx_wake,
                );
                notify_structural(snapshot_version, ui_notify);
            }
        }
        Event::PermissionsUpdated { flush, .. } => {
            if let Some(sess) = active {
                let state = sess.handle.state();
                if flush {
                    let _ = sess.handle.query_permissions(0);
                    if let Some(own_ch) = state.own_user().map(|u| u.channel_id)
                        && own_ch != 0
                    {
                        let _ = sess.handle.query_permissions(own_ch);
                    }
                }
                sync_avatars_and_request_missing(
                    &sess.handle,
                    &state,
                    avatar_cache,
                    avatar_cache_tick,
                    requested_avatar_hashes,
                );
                sync_server_state(
                    &state,
                    config,
                    snapshot,
                    mixer_tx,
                    avatar_cache,
                    listener_volumes,
                    pending_listener_volumes,
                    pending_listening,
                    last_sent_mixer_prefs,
                    live_volume_overrides,
                    session_channels,
                    last_channel_roster,
                    rich_cache,
                    self_voice,
                    recording_flag,
                    effective_deaf,
                    server_tx_blocked,
                    server_rx_deaf,
                    tx_wake,
                );
                notify_structural(snapshot_version, ui_notify);
            }
        }
        Event::UserUpdated(change) => {
            if let Some(sess) = active {
                let prev_own_ch = snapshot.read().ok().and_then(|s| s.own_channel_id);
                let state = sess.handle.state();
                sync_avatars_and_request_missing(
                    &sess.handle,
                    &state,
                    avatar_cache,
                    avatar_cache_tick,
                    requested_avatar_hashes,
                );
                sync_server_state(
                    &state,
                    config,
                    snapshot,
                    mixer_tx,
                    avatar_cache,
                    listener_volumes,
                    pending_listener_volumes,
                    pending_listening,
                    last_sent_mixer_prefs,
                    live_volume_overrides,
                    session_channels,
                    last_channel_roster,
                    rich_cache,
                    self_voice,
                    recording_flag,
                    effective_deaf,
                    server_tx_blocked,
                    server_rx_deaf,
                    tx_wake,
                );
                let new_own_ch = state.own_user().map(|u| u.channel_id);
                if new_own_ch != prev_own_ch {
                    if let Some(cid) = new_own_ch {
                        let _ = sess.handle.query_permissions(cid);
                        if state.channels.get(&cid).is_some_and(|c| {
                            c.description.is_none()
                                && c.description_hash
                                    .as_deref()
                                    .is_some_and(|h| !h.is_empty())
                        }) {
                            let _ = sess.handle.request_blobs(&[], &[], &[cid]);
                        }
                        if prev_own_ch.is_some()
                            && tts_cfg.enabled
                            && tts_cfg.announce_channel_switch
                            && !self_deaf
                        {
                            let zh = current_lang_zh(config);
                            let ch_name = state
                                .channels
                                .get(&cid)
                                .map(|c| c.name.as_str())
                                .unwrap_or("");
                            if !ch_name.is_empty() {
                                tts_engine.speak(
                                    crate::tts::format_tts_channel_switch(ch_name, zh),
                                    tts_cfg.volume,
                                    tts_cfg.rate,
                                    true,
                                );
                            }
                        }
                    }
                    let whisper_cfg = config
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .whisper
                        .clone();
                    if whisper_cfg.mode == crate::config::WhisperTargetMode::ChannelTree
                        && whisper_cfg.channel_id.is_none()
                    {
                        send_whisper_target(&sess.handle, &whisper_cfg, &state);
                    }
                }
                if let Some(cue) = channel_presence_cue_for_user_update(
                    state.session,
                    new_own_ch,
                    change.user.session,
                    change.user.channel_id,
                    change.joined,
                    change.moved_from,
                ) {
                    match cue {
                        ChannelPresenceCue::Join => {
                            if audio_cfg.audio_cues_enabled && audio_cfg.cue_user_join_leave {
                                let _ = mixer_tx
                                    .send(MixerMessage::PlayCue(mumble_dsp::CueKind::UserJoin));
                            }
                            if tts_cfg.enabled && tts_cfg.announce_user_join_leave && !self_deaf {
                                let zh = current_lang_zh(config);
                                tts_engine.speak(
                                    crate::tts::format_tts_user_join(&change.user.name, zh),
                                    tts_cfg.volume,
                                    tts_cfg.rate,
                                    false,
                                );
                            }
                            push_system_log(
                                snapshot,
                                &format!("{} entered your channel.", change.user.name),
                            );
                        }
                        ChannelPresenceCue::Leave => {
                            if audio_cfg.audio_cues_enabled && audio_cfg.cue_user_join_leave {
                                let _ = mixer_tx
                                    .send(MixerMessage::PlayCue(mumble_dsp::CueKind::UserLeave));
                            }
                            if tts_cfg.enabled && tts_cfg.announce_user_join_leave && !self_deaf {
                                let zh = current_lang_zh(config);
                                tts_engine.speak(
                                    crate::tts::format_tts_user_leave(&change.user.name, zh),
                                    tts_cfg.volume,
                                    tts_cfg.rate,
                                    false,
                                );
                            }
                            push_system_log(
                                snapshot,
                                &format!("{} left your channel.", change.user.name),
                            );
                        }
                    }
                }
                notify_structural(snapshot_version, ui_notify);
            }
        }
        Event::UserRemoved { user, reason, ban, .. } => {
            let _ = mixer_tx.send(MixerMessage::RemoveUser(user.session));
            last_sent_mixer_prefs.remove(&user.session);
            live_volume_overrides.remove(&user.session);
            session_channels.remove(&user.session);
            let (own_session, own_ch) = if let Some(sess) = active {
                let state = sess.handle.state();
                sync_server_state(
                    &state,
                    config,
                    snapshot,
                    mixer_tx,
                    avatar_cache,
                    listener_volumes,
                    pending_listener_volumes,
                    pending_listening,
                    last_sent_mixer_prefs,
                    live_volume_overrides,
                    session_channels,
                    last_channel_roster,
                    rich_cache,
                    self_voice,
                    recording_flag,
                    effective_deaf,
                    server_tx_blocked,
                    server_rx_deaf,
                    tx_wake,
                );
                (state.session, state.own_user().map(|u| u.channel_id))
            } else {
                (None, None)
            };
            if channel_presence_cue_for_user_removed(
                own_session,
                own_ch,
                user.session,
                user.channel_id,
            ) == Some(ChannelPresenceCue::Leave)
            {
                if audio_cfg.audio_cues_enabled && audio_cfg.cue_user_join_leave {
                    let _ = mixer_tx.send(MixerMessage::PlayCue(mumble_dsp::CueKind::UserLeave));
                }
                if tts_cfg.enabled && tts_cfg.announce_user_join_leave && !self_deaf {
                    let zh = current_lang_zh(config);
                    tts_engine.speak(
                        crate::tts::format_tts_user_leave(&user.name, zh),
                        tts_cfg.volume,
                        tts_cfg.rate,
                        false,
                    );
                }
            }
            let detail = match reason.as_deref() {
                Some(r) if !r.trim().is_empty() => format!(" ({r})"),
                _ => String::new(),
            };
            let verb = if ban { "was banned" } else { "disconnected" };
            push_system_log(snapshot, &format!("{} {verb}{detail}", user.name));
            notify_structural(snapshot_version, ui_notify);
        }
        Event::TextMessage(tm) => {
            let sender_ignored = if let Some(ref su) = tm.sender {
                let key = pref_key_for(su.cert_hash.as_deref(), &su.name);
                config
                    .lock()
                    .ok()
                    .and_then(|c| c.per_user_prefs.get(&key).map(|p| p.ignore_messages))
                    .unwrap_or(false)
            } else if let Some(actor_sid) = tm.actor {
                snapshot
                    .read()
                    .ok()
                    .and_then(|s| s.users.get(&actor_sid).map(|u| u.ignore_messages))
                    .unwrap_or(false)
            } else {
                false
            };
            if sender_ignored {
                return None;
            }

            let sender = tm
                .sender
                .as_ref()
                .map(|u| u.name.clone())
                .unwrap_or_else(|| "Server".to_owned());
            let inline_images = extract_inline_chat_images(&tm.message);
            let links = extract_rich_links(&tm.message);
            let has_media = !inline_images.is_empty();
            let text = strip_chat_html_for_display(&tm.message, has_media);
            if !text.is_empty() || !inline_images.is_empty() || !links.is_empty() {
                let (own_session, target_mode, target_label) = if let Some(sess) = active {
                    let st = sess.handle.state();
                    let (mode, label) = if !tm.target.sessions.is_empty() {
                        (crate::model::ChatTargetMode::DirectUser, "Direct".to_owned())
                    } else if let Some(cid) = tm.target.trees.first() {
                        let ch_name = st
                            .channels
                            .get(cid)
                            .map(|c| c.name.clone())
                            .unwrap_or_else(|| format!("Channel {cid}"));
                        (crate::model::ChatTargetMode::Tree, format!("Tree: #{ch_name}"))
                    } else if let Some(cid) = tm.target.channels.first() {
                        let ch_name = st
                            .channels
                            .get(cid)
                            .map(|c| c.name.clone())
                            .unwrap_or_else(|| format!("Channel {cid}"));
                        (crate::model::ChatTargetMode::Channel, format!("#{ch_name}"))
                    } else {
                        (crate::model::ChatTargetMode::System, "Server".to_owned())
                    };
                    (st.session, mode, label)
                } else {
                    (None, crate::model::ChatTargetMode::System, "Server".to_owned())
                };

                let is_self = tm.actor.is_some() && tm.actor == own_session;
                if tm.actor.is_some() && !is_self {
                    if audio_cfg.audio_cues_enabled && audio_cfg.cue_text_message {
                        let _ = mixer_tx.send(MixerMessage::PlayCue(mumble_dsp::CueKind::TextMessage));
                    }
                    if tts_cfg.enabled && tts_cfg.announce_text_message && !self_deaf {
                        let zh = current_lang_zh(config);
                        tts_engine.speak(
                            crate::tts::format_tts_text_message(&sender, &text, zh),
                            tts_cfg.volume,
                            tts_cfg.rate,
                            false,
                        );
                    }
                }

                if let Ok(mut s) = snapshot.write() {
                    s.chat_log.push(ChatEntry {
                        timestamp: now_hms(),
                        sender,
                        sender_session: tm.actor,
                        is_self,
                        text,
                        is_system: tm.actor.is_none(),
                        target_mode,
                        target_label,
                        inline_images,
                        links,
                    });
                    trim_chat_log(&mut s.chat_log);
                    s.chat_seq = s.chat_seq.saturating_add(1);
                }
                notify_structural(snapshot_version, ui_notify);
            }
        }
        Event::ContextAction(change) => {
            use mumble_client_protocol::ContextActionChange;
            if let Ok(mut s) = snapshot.write() {
                match change {
                    ContextActionChange::Added {
                        action,
                        text,
                        context,
                    } => {
                        if let Some(existing) =
                            s.context_actions.iter_mut().find(|a| a.action == action)
                        {
                            existing.text = text;
                            existing.context = context;
                        } else {
                            s.context_actions.push(ContextActionView {
                                action,
                                text,
                                context,
                            });
                        }
                    }
                    ContextActionChange::Removed { action } => {
                        s.context_actions.retain(|a| a.action != action);
                    }
                }
            }
            notify_structural(snapshot_version, ui_notify);
        }
        Event::Acl(acl) => {
            *pending_acl_channel = None;
            let ch_name = active
                .as_ref()
                .and_then(|s| s.handle.with_state(|st| st.channels.get(&acl.channel_id).map(|c| c.name.clone())))
                .unwrap_or_else(|| format!("Channel {}", acl.channel_id));
            let view = convert_proto_acl(&acl, ch_name);
            let mut missing_ids = Vec::new();
            if let Ok(mut s) = snapshot.write() {
                let mut seen = std::collections::HashSet::new();
                for r in &view.acls {
                    if let Some(uid) = r.user_id
                        && !s.acl_user_names.contains_key(&uid)
                        && seen.insert(uid)
                    {
                        missing_ids.push(uid);
                    }
                }
                for g in &view.groups {
                    for &uid in g
                        .add
                        .iter()
                        .chain(g.remove.iter())
                        .chain(g.inherited_members.iter())
                    {
                        if !s.acl_user_names.contains_key(&uid) && seen.insert(uid) {
                            missing_ids.push(uid);
                        }
                    }
                }
                s.active_acl = Some(view);
                s.acl_error = None;
                s.acl_seq = s.acl_seq.saturating_add(1);
            }
            if !missing_ids.is_empty()
                && let Some(sess) = active.as_ref()
            {
                let _ = sess.handle.query_users(missing_ids);
            }
            notify_structural(snapshot_version, ui_notify);
        }
        Event::UsersQueried(q) => {
            let mut changed = false;
            if let Ok(mut s) = snapshot.write() {
                for (id, name) in q.ids.into_iter().zip(q.names) {
                    if !name.is_empty() && s.acl_user_names.get(&id) != Some(&name) {
                        s.acl_user_names.insert(id, name);
                        changed = true;
                    }
                }
            }
            if changed {
                notify_structural(snapshot_version, ui_notify);
            }
        }
        Event::BanList(bans) => {
            list_state.pending_ban_list = false;
            list_state.ban_mutation_in_flight = false;
            let views: Vec<crate::model::BanView> = bans
                .iter()
                .map(|b| crate::model::BanView {
                    address: b.address.to_string(),
                    mask: b.mask,
                    name: b.name.clone().unwrap_or_default(),
                    hash: b.hash.clone().unwrap_or_default(),
                    reason: b.reason.clone().unwrap_or_default(),
                    raw_start: b.start.clone().unwrap_or_default(),
                    start: b
                        .start
                        .as_deref()
                        .map(format_rfc3339_to_local)
                        .unwrap_or_default(),
                    duration: b.duration,
                })
                .collect();
            if let Ok(mut s) = snapshot.write() {
                s.ban_list = views;
                s.ban_list_loading = false;
                s.ban_list_loaded = true;
                s.ban_list_seq = s.ban_list_seq.saturating_add(1);
                if list_state.preserve_ban_err_once {
                    list_state.preserve_ban_err_once = false;
                } else {
                    s.ban_list_error = None;
                }
            }
            notify_structural(snapshot_version, ui_notify);
        }
        Event::UserList(users) => {
            list_state.pending_user_list = false;
            list_state.reg_mutation_in_flight = false;
            let views: Vec<crate::model::RegisteredUserView> = users
                .iter()
                .map(|u| crate::model::RegisteredUserView {
                    user_id: u.user_id,
                    name: u.name.clone().unwrap_or_default(),
                    last_seen: u
                        .last_seen
                        .map(format_system_time_local)
                        .unwrap_or_default(),
                    last_channel: u.last_channel,
                })
                .collect();
            if let Ok(mut s) = snapshot.write() {
                s.registered_users = views;
                s.registered_users_loading = false;
                s.registered_users_loaded = true;
                s.registered_users_seq = s.registered_users_seq.saturating_add(1);
                if list_state.preserve_reg_err_once {
                    list_state.preserve_reg_err_once = false;
                } else {
                    s.registered_users_error = None;
                }
            }
            notify_structural(snapshot_version, ui_notify);
        }
        Event::UserStats(stats) => {
            let user_name = stats
                .session
                .and_then(|sid| {
                    snapshot
                        .read()
                        .ok()
                        .and_then(|s| s.users.get(&sid).map(|u| u.name.clone()))
                })
                .unwrap_or_default();
            let view = convert_user_stats(&stats, user_name);
            if let Ok(mut s) = snapshot.write() {
                s.user_stats = Some(view);
            }
            notify_structural(snapshot_version, ui_notify);
        }
        Event::ServerConfigUpdated(info) => {
            if let Some(bw) = info.max_bandwidth {
                server_max_bw.store(bw, Ordering::Release);
                let _ = tx_cfg_tx.send(TxThreadMsg::UpdateConfig(
                    Box::new(effective_tx_config_with_dir(
                        audio_cfg,
                        config_dir,
                        cached_vp_ref_pcm.cloned(),
                        (bw > 0).then_some(bw),
                        force_tcp,
                    )),
                    self_muted,
                ));
                if let Some(t) = tx_wake {
                    t.unpark();
                }
            }
            let welcome_parsed = info
                .welcome_text
                .as_deref()
                .map(|w| parse_rich_cached(w, rich_cache));
            if let Ok(mut s) = snapshot.write()
                && let Some(si) = s.server_info.as_mut()
            {
                si.max_bandwidth_bps = info.max_bandwidth.or(si.max_bandwidth_bps);
                si.max_users = info.max_users.or(si.max_users);
                si.allow_html = info.allow_html.unwrap_or(si.allow_html);
                si.max_message_length = info.message_length.or(si.max_message_length);
                si.max_image_message_length =
                    info.image_message_length.or(si.max_image_message_length);
                si.recording_allowed = info.recording_allowed.unwrap_or(si.recording_allowed);
                if let Some((clean, imgs, lnks)) = welcome_parsed {
                    si.welcome_text = (!clean.is_empty()).then_some(clean);
                    si.welcome_images = imgs;
                    si.welcome_links = lnks;
                }
            }
            notify_structural(snapshot_version, ui_notify);
        }
        Event::PermissionDenied(pd) => {
            let msg = format_permission_denied(&pd);
            push_system_log(snapshot, &msg);
            if let Some(cid) = *pending_acl_channel {
                let matches_ch = pd.channel_id == Some(cid) || pd.channel_id.is_none();
                let matches_kind = pd.permission.is_none_or(|p| (p & 0x1) != 0)
                    || matches!(
                        pd.kind,
                        mumble_client_protocol::DenyKind::Permission
                            | mumble_client_protocol::DenyKind::SuperUser
                            | mumble_client_protocol::DenyKind::Text
                    );
                if matches_ch && matches_kind {
                    *pending_acl_channel = None;
                    if let Ok(mut s) = snapshot.write() {
                        s.acl_error = Some((cid, msg.clone()));
                        if s.active_acl.as_ref().is_some_and(|a| a.channel_id == cid) {
                            s.active_acl = None;
                        }
                    }
                }
            }
            let is_root_or_none = matches!(pd.channel_id, None | Some(0));
            let reg_match = pd.permission.is_some_and(|p| (p & 0x40000) != 0)
                || (is_root_or_none
                    && matches!(
                        pd.kind,
                        mumble_client_protocol::DenyKind::Permission
                            | mumble_client_protocol::DenyKind::SuperUser
                            | mumble_client_protocol::DenyKind::UserName
                            | mumble_client_protocol::DenyKind::Text
                    ));
            if reg_match {
                if list_state.reg_mutation_in_flight {
                    list_state.reg_mutation_in_flight = false;
                    list_state.preserve_reg_err_once = true;
                    if let Ok(mut s) = snapshot.write() {
                        s.registered_users_error = Some(msg.clone());
                    }
                } else if list_state.pending_user_list {
                    list_state.pending_user_list = false;
                    if let Ok(mut s) = snapshot.write() {
                        s.registered_users_loading = false;
                        s.registered_users_loaded = false;
                        s.registered_users_error = Some(msg.clone());
                    }
                }
            }
            let ban_match = pd.permission.is_some_and(|p| (p & 0x20000) != 0)
                || (is_root_or_none
                    && matches!(
                        pd.kind,
                        mumble_client_protocol::DenyKind::Permission
                            | mumble_client_protocol::DenyKind::SuperUser
                            | mumble_client_protocol::DenyKind::Text
                    ));
            if ban_match {
                if list_state.ban_mutation_in_flight {
                    list_state.ban_mutation_in_flight = false;
                    list_state.preserve_ban_err_once = true;
                    if let Ok(mut s) = snapshot.write() {
                        s.ban_list_error = Some(msg.clone());
                    }
                } else if list_state.pending_ban_list {
                    list_state.pending_ban_list = false;
                    if let Ok(mut s) = snapshot.write() {
                        s.ban_list_loading = false;
                        s.ban_list_loaded = false;
                        s.ban_list_error = Some(msg.clone());
                    }
                }
            }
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
            let msg = match &reason {
                DisconnectReason::Requested => "Disconnected.".to_owned(),
                DisconnectReason::Closed => "Server closed connection.".to_owned(),
                DisconnectReason::Timeout => "Connection timed out.".to_owned(),
                DisconnectReason::Kicked { reason, ban, .. } => {
                    let verb = if *ban { "Banned" } else { "Kicked" };
                    match reason.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                        Some(r) => format!("{verb}: {r}"),
                        None => format!("{verb}."),
                    }
                }
                DisconnectReason::Error(e) => format!("Connection error: {e}"),
            };
            reset_session_state(
                active,
                proto_events,
                voice_events,
                pending_tofu,
                avatar_cache,
                requested_avatar_hashes,
                listener_volumes,
                pending_listener_volumes,
                pending_listening,
                last_sent_mixer_prefs,
                live_volume_overrides,
                session_channels,
                last_channel_roster,
                rich_cache,
                recording_active,
                recording_flag,
                self_deaf,
                effective_deaf,
                server_tx_blocked,
                server_rx_deaf,
                server_max_bw,
                tx_loss_hint,
                audio_cfg,
                mixer_tx,
                snapshot,
                tx_wake,
                false,
            );
            *pending_acl_channel = None;
            *list_state = ServerListQueryState::default();
            if let Ok(mut s) = snapshot.write() {
                s.status = ConnectionStatus::Disconnected;
            }
            push_system_log(snapshot, &msg);
            notify_structural(snapshot_version, ui_notify);
            return Some(reason);
        }
        _ => {}
    }
    None
}

type AvatarCacheMap = HashMap<String, (Option<Arc<DecodedAvatar>>, u64)>;

fn cache_insert_avatar(
    cache: &mut AvatarCacheMap,
    tick: &mut u64,
    key: String,
    val: Option<Arc<DecodedAvatar>>,
) {
    *tick = tick.wrapping_add(1);
    let stamp = *tick;
    cache.insert(key, (val, stamp));
    if cache.len() > 32 {
        let mut entries: Vec<(String, u64)> =
            cache.iter().map(|(k, (_, t))| (k.clone(), *t)).collect();
        let evict_count = entries.len().saturating_sub(24).max(1);
        let idx = evict_count.saturating_sub(1);
        entries.select_nth_unstable_by_key(idx, |&(_, t)| t);
        for (old_k, _) in entries.into_iter().take(evict_count) {
            cache.remove(&old_k);
        }
    }
}

fn sync_avatars_and_request_missing(
    handle: &Handle,
    state: &ServerState,
    avatar_cache: &mut AvatarCacheMap,
    avatar_cache_tick: &mut u64,
    requested_avatar_hashes: &mut HashMap<String, Instant>,
) {
    let now = Instant::now();
    let own_user = state.own_user();
    let own_ch = own_user.map(|u| u.channel_id);
    let mut priority_missing_sids = Vec::new();
    let mut other_missing_sids = Vec::new();
    for (&sid, u) in &state.users {
        let hash_hex = u
            .texture_hash
            .as_deref()
            .filter(|h| !h.is_empty())
            .map(bytes_to_hex);
        if let Some(bytes) = &u.texture
            && !bytes.is_empty()
        {
            let key = hash_hex.clone().unwrap_or_else(|| cert_hash(bytes));
            if let Some((_, t)) = avatar_cache.get_mut(&key) {
                *avatar_cache_tick = avatar_cache_tick.wrapping_add(1);
                *t = *avatar_cache_tick;
            } else {
                let decoded = decode_avatar_rgba(bytes, 128).map(Arc::new);
                cache_insert_avatar(avatar_cache, avatar_cache_tick, key.clone(), decoded);
            }
            requested_avatar_hashes.remove(&key);
            if let Some(h) = &hash_hex {
                requested_avatar_hashes.remove(h);
            }
        } else if let Some(ref key) = hash_hex {
            if let Some((_, t)) = avatar_cache.get_mut(key) {
                *avatar_cache_tick = avatar_cache_tick.wrapping_add(1);
                *t = *avatar_cache_tick;
                requested_avatar_hashes.remove(key);
            } else {
                let should_req = requested_avatar_hashes
                    .get(key)
                    .is_none_or(|ts| now.duration_since(*ts) >= Duration::from_secs(30));
                if should_req {
                    let is_priority = own_ch == Some(u.channel_id)
                        || own_user.is_some_and(|ou| ou.listening.contains(&u.channel_id));
                    if is_priority {
                        requested_avatar_hashes.insert(key.clone(), now);
                        priority_missing_sids.push(sid);
                    } else {
                        other_missing_sids.push((sid, key.clone()));
                    }
                }
            }
        }
    }
    let mut missing_sids = priority_missing_sids;
    for (sid, key) in other_missing_sids {
        if avatar_cache.len().saturating_add(missing_sids.len()) >= 32 {
            break;
        }
        requested_avatar_hashes.insert(key, now);
        missing_sids.push(sid);
    }
    if !missing_sids.is_empty() {
        let _ = handle.request_blobs(&missing_sids, &[], &[]);
    }
}

#[allow(clippy::too_many_arguments)]
fn sync_server_state(
    state: &ServerState,
    config: &Arc<Mutex<AppConfig>>,
    snapshot: &Arc<RwLock<UiSnapshot>>,
    mixer_tx: &Sender<MixerMessage>,
    avatar_cache: &AvatarCacheMap,
    listener_volumes: &mut HashMap<u32, f32>,
    pending_listener_volumes: &mut HashMap<u32, (f32, Instant)>,
    pending_listening: &mut HashMap<u32, (bool, Instant)>,
    last_sent_mixer_prefs: &mut HashMap<u32, (UserRxPrefs, bool)>,
    live_volume_overrides: &mut HashMap<u32, (f32, Instant)>,
    session_channels: &mut HashMap<u32, u32>,
    last_channel_roster: &mut Vec<u32>,
    rich_cache: &mut RichParsedCache,
    self_voice: &Arc<Mutex<SelfVoiceState>>,
    recording_flag: &AtomicBool,
    effective_deaf: &AtomicBool,
    server_tx_blocked: &AtomicBool,
    server_rx_deaf: &AtomicBool,
    tx_wake: &Option<thread::Thread>,
) {
    let cfg_guard = config.lock().unwrap_or_else(|e| e.into_inner());
    let own_user = state.own_user();

    let new_tx_blocked = own_user.is_some_and(|ou| ou.mute || ou.suppress);
    let new_rx_deaf = own_user.is_some_and(|ou| ou.deaf);
    if server_tx_blocked.swap(new_tx_blocked, Ordering::AcqRel) != new_tx_blocked
        && let Some(t) = tx_wake
    {
        t.unpark();
    }
    let self_deaf = self_voice.lock().unwrap_or_else(|e| e.into_inner()).self_deaf;
    let eff_deaf = self_deaf || new_rx_deaf;
    effective_deaf.store(eff_deaf, Ordering::Release);
    if server_rx_deaf.swap(new_rx_deaf, Ordering::AcqRel) != new_rx_deaf {
        let _ = mixer_tx.send(MixerMessage::UpdateConfig(mixer_cfg_from(
            &cfg_guard.audio,
            eff_deaf,
        )));
    }

    type CachedRichTuple = (Option<String>, Arc<str>, Vec<Arc<ChatImage>>, Vec<RichLink>);
    let (prev_ch_rich, prev_u_rich): (HashMap<u32, CachedRichTuple>, HashMap<u32, CachedRichTuple>) =
        snapshot
            .read()
            .ok()
            .map(|s| {
                let ch = s
                    .channels
                    .iter()
                    .filter_map(|(&id, c)| {
                        c.description_html.clone().map(|h| {
                            (
                                id,
                                (
                                    c.description.clone(),
                                    h,
                                    c.description_images.clone(),
                                    c.description_links.clone(),
                                ),
                            )
                        })
                    })
                    .collect();
                let u = s
                    .users
                    .iter()
                    .filter_map(|(&id, u)| {
                        u.comment_html.clone().map(|h| {
                            (
                                id,
                                (
                                    u.comment.clone(),
                                    h,
                                    u.comment_images.clone(),
                                    u.comment_links.clone(),
                                ),
                            )
                        })
                    })
                    .collect();
                (ch, u)
            })
            .unwrap_or_default();

    listener_volumes.retain(|cid, _| state.channels.contains_key(cid));
    pending_listener_volumes.retain(|cid, _| state.channels.contains_key(cid));
    pending_listening.retain(|cid, _| state.channels.contains_key(cid));

    let mut user_counts: HashMap<u32, usize> = HashMap::with_capacity(state.channels.len());
    for u in state.users.values() {
        *user_counts.entry(u.channel_id).or_insert(0) += 1;
    }

    let mut channels = BTreeMap::new();
    for (&cid, ch) in &state.channels {
        let user_count = user_counts.get(&cid).copied().unwrap_or(0);
        let server_listening = own_user.is_some_and(|ou| ou.listening.contains(&cid));
        let is_listening = if let Some(&(pend_val, ts)) = pending_listening.get(&cid) {
            if server_listening == pend_val || ts.elapsed() >= Duration::from_secs(2) {
                pending_listening.remove(&cid);
                server_listening
            } else {
                pend_val
            }
        } else {
            server_listening
        };
        let server_vol = own_user.and_then(|ou| ou.listening_volume.get(&cid).copied());
        let listener_volume = if !is_listening {
            listener_volumes.remove(&cid);
            pending_listener_volumes.remove(&cid);
            1.0
        } else if let Some(&(pend_vol, ts)) = pending_listener_volumes.get(&cid) {
            if ts.elapsed() >= Duration::from_secs(2)
                || server_vol.is_some_and(|sv| (sv - pend_vol).abs() < 0.01)
            {
                pending_listener_volumes.remove(&cid);
                let resolved = server_vol
                    .or_else(|| listener_volumes.get(&cid).copied())
                    .unwrap_or(1.0);
                listener_volumes.insert(cid, resolved);
                resolved
            } else {
                pend_vol
            }
        } else {
            if let Some(sv) = server_vol {
                listener_volumes.insert(cid, sv);
            }
            server_vol
                .or_else(|| listener_volumes.get(&cid).copied())
                .unwrap_or(1.0)
        };
        let desc_cleared = ch.description.as_deref() == Some("");
        let (description, description_html, description_images, description_links) =
            match ch.description.as_deref() {
                Some("") | None => (None, None, Vec::new(), Vec::new()),
                Some(raw) => {
                    if let Some((prev_clean, prev_html, prev_imgs, prev_lnks)) =
                        prev_ch_rich.get(&cid)
                        && prev_html.as_ref() == raw
                    {
                        (
                            prev_clean.clone(),
                            Some(Arc::clone(prev_html)),
                            prev_imgs.clone(),
                            prev_lnks.clone(),
                        )
                    } else {
                        let (clean, imgs, lnks) = parse_rich_cached(raw, rich_cache);
                        (
                            (!clean.is_empty()).then_some(clean),
                            Some(Arc::<str>::from(raw)),
                            imgs,
                            lnks,
                        )
                    }
                }
            };
        let description_hash = if desc_cleared {
            None
        } else {
            ch.description_hash
                .as_deref()
                .filter(|h| !h.is_empty())
                .map(bytes_to_hex)
        };
        channels.insert(
            cid,
            ChannelView {
                id: cid,
                parent: ch.parent,
                name: ch.name.clone(),
                position: ch.position,
                temporary: ch.temporary,
                user_count,
                description,
                description_html,
                description_images,
                description_links,
                description_hash,
                is_listening,
                listener_volume,
                max_users: ch.max_users,
                links: ch.links.iter().copied().collect(),
                permissions: state.permissions.get(&cid).copied(),
                is_enter_restricted: ch.is_enter_restricted,
                can_enter: ch.can_enter.unwrap_or(true),
            },
        );
    }

    last_sent_mixer_prefs.retain(|sid, _| state.users.contains_key(sid));
    live_volume_overrides.retain(|sid, (_, ts)| {
        state.users.contains_key(sid) && ts.elapsed() < Duration::from_secs(10)
    });
    session_channels.clear();

    let mut users = BTreeMap::new();
    for (&sid, u) in &state.users {
        session_channels.insert(sid, u.channel_id);
        let pref_key = pref_key_for(u.cert_hash.as_deref(), &u.name);
        let saved_pref = cfg_guard.per_user_prefs.get(&pref_key);
        let mut prefs = saved_pref
            .map(|saved| UserRxPrefs {
                volume: saved.volume,
                local_mute: saved.local_mute,
                local_priority: saved.local_priority,
                ns_mode: saved.ns_mode.into(),
                gated_lufs_enabled: saved.gated_lufs_enabled,
                spatial_seat: saved.spatial_seat.into(),
            })
            .unwrap_or_default();
        if let Some(&(live_vol, _)) = live_volume_overrides.get(&sid) {
            prefs.volume = live_vol;
        }
        let ignore_messages = saved_pref.is_some_and(|saved| saved.ignore_messages);
        let local_comment = cfg_guard.local_comments.get(&pref_key).cloned();
        let texture_hash = u
            .texture_hash
            .as_deref()
            .filter(|h| !h.is_empty())
            .map(bytes_to_hex);
        let avatar = texture_hash
            .as_deref()
            .and_then(|h| avatar_cache.get(h).and_then(|(av, _)| av.clone()))
            .or_else(|| {
                u.texture
                    .as_deref()
                    .filter(|b| !b.is_empty())
                    .and_then(|b| {
                        avatar_cache
                            .get(&cert_hash(b))
                            .and_then(|(av, _)| av.clone())
                    })
            });

        match last_sent_mixer_prefs.get(&sid) {
            Some(&(prev_prefs, prev_prio)) => {
                if prev_prio != u.priority_speaker {
                    let _ = mixer_tx.send(MixerMessage::SetServerPriority(sid, u.priority_speaker));
                }
                if prev_prefs != prefs {
                    let _ = mixer_tx.send(MixerMessage::SetUserPrefs(sid, prefs));
                }
            }
            None => {
                let _ = mixer_tx.send(MixerMessage::SetServerPriority(sid, u.priority_speaker));
                let _ = mixer_tx.send(MixerMessage::SetUserPrefs(sid, prefs));
            }
        }
        last_sent_mixer_prefs.insert(sid, (prefs, u.priority_speaker));

        let is_self = state.session == Some(sid);
        let comment_cleared = u.comment.as_deref() == Some("");
        let (comment, comment_html, comment_images, comment_links) = match u.comment.as_deref() {
            Some("") | None => (None, None, Vec::new(), Vec::new()),
            Some(raw) => {
                if let Some((prev_clean, prev_html, prev_imgs, prev_lnks)) = prev_u_rich.get(&sid)
                    && prev_html.as_ref() == raw
                {
                    (
                        prev_clean.clone(),
                        Some(Arc::clone(prev_html)),
                        prev_imgs.clone(),
                        prev_lnks.clone(),
                    )
                } else {
                    let (clean, imgs, lnks) = parse_rich_cached(raw, rich_cache);
                    (
                        (!clean.is_empty()).then_some(clean),
                        Some(Arc::<str>::from(raw)),
                        imgs,
                        lnks,
                    )
                }
            }
        };
        let comment_hash = if comment_cleared {
            None
        } else {
            u.comment_hash
                .as_deref()
                .filter(|h| !h.is_empty())
                .map(bytes_to_hex)
        };
        users.insert(
            sid,
            UserView {
                session: sid,
                name: u.name.clone(),
                channel_id: u.channel_id,
                is_self,
                self_mute: u.self_mute,
                self_deaf: u.self_deaf,
                server_mute: u.mute,
                server_deaf: u.deaf,
                suppressed: u.suppress,
                server_priority: u.priority_speaker,
                recording: u.recording,
                cert_hash: u.cert_hash.clone(),
                user_id: u.user_id,
                comment,
                comment_html,
                comment_images,
                comment_links,
                local_comment,
                comment_hash,
                texture_hash,
                avatar,
                ignore_messages,
                is_speaking: false,
                is_whispering: false,
                rms_db: -96.0,
                lufs_gain_db: 0.0,
                lufs_frozen: true,
                in_comfort_window: true,
                ns_active: false,
                ns_suspended: true,
                spatial_pan: 0.0,
                prefs,
            },
        );
    }

    drop(cfg_guard);

    let own_ch = own_user.map(|ou| ou.channel_id);
    let mut roster: Vec<u32> = if let Some(cid) = own_ch {
        state
            .users
            .iter()
            .filter(|&(&sid, u)| u.channel_id == cid && state.session != Some(sid))
            .map(|(&sid, _)| sid)
            .collect()
    } else {
        Vec::new()
    };
    roster.sort_unstable();
    if roster != *last_channel_roster {
        *last_channel_roster = roster.clone();
        let _ = mixer_tx.send(MixerMessage::SyncChannelRoster(roster));
    }

    let root_name_opt = channels
        .get(&0)
        .map(|c| c.name.as_str())
        .filter(|n| !n.is_empty())
        .map(ToOwned::to_owned);

    if let Ok(mut s) = snapshot.write() {
        let (cur_self_mute, cur_self_deaf) = {
            let st = self_voice.lock().unwrap_or_else(|e| e.into_inner());
            (st.self_muted, st.self_deaf)
        };
        let cur_recording = recording_flag.load(Ordering::Acquire);
        let own_avatar_fallback = s.own_avatar.clone();
        for (&sid, u) in &mut users {
            if u.is_self {
                u.self_mute = cur_self_mute;
                u.self_deaf = cur_self_deaf;
                u.recording = cur_recording;
                if u.avatar.is_none() && own_avatar_fallback.is_some() {
                    u.avatar = own_avatar_fallback.clone();
                }
            }
            if let Some(prev) = s.users.get(&sid) {
                let own_muted = u.is_self && (new_tx_blocked || cur_self_mute);
                u.is_speaking = !own_muted && prev.is_speaking;
                u.is_whispering = !own_muted && prev.is_whispering;
                u.rms_db = prev.rms_db;
                u.lufs_gain_db = prev.lufs_gain_db;
                u.lufs_frozen = prev.lufs_frozen;
                u.in_comfort_window = prev.in_comfort_window;
                u.ns_active = prev.ns_active;
                u.ns_suspended = prev.ns_suspended;
                u.spatial_pan = prev.spatial_pan;
            } else if u.is_self && (new_tx_blocked || cur_self_mute) {
                u.is_speaking = false;
                u.is_whispering = false;
            }
        }
        if let Some(root_name) = root_name_opt
            && let ConnectionStatus::Connected { server_name, .. } = &mut s.status
            && *server_name != root_name
        {
            *server_name = root_name;
        }
        if s.active_acl
            .as_ref()
            .is_some_and(|acl| !channels.contains_key(&acl.channel_id))
        {
            s.active_acl = None;
        }
        s.self_mute = cur_self_mute;
        s.self_deaf = cur_self_deaf;
        s.own_session = state.session;
        s.own_channel_id = state.own_user().map(|u| u.channel_id);
        s.root_permissions = state.permissions.get(&0).copied();
        s.channels = channels;
        s.users = users;
    }
}

fn send_whisper_target(handle: &Handle, whisper: &crate::config::WhisperConfig, state: &ServerState) {
    use mumble_client_protocol::proto;
    let target = match whisper.mode {
        crate::config::WhisperTargetMode::ChannelTree => {
            let cid = whisper
                .channel_id
                .or_else(|| state.own_user().map(|u| u.channel_id))
                .unwrap_or(0);
            proto::voice_target::Target {
                session: Vec::new(),
                channel_id: Some(cid),
                group: None,
                links: Some(whisper.include_linked),
                children: Some(whisper.include_subchannels),
            }
        }
        crate::config::WhisperTargetMode::Users => {
            let valid_sessions: Vec<u32> = whisper
                .target_sessions
                .iter()
                .copied()
                .filter(|sid| state.users.contains_key(sid))
                .collect();
            if valid_sessions.is_empty() {
                let vt = proto::VoiceTarget {
                    id: Some(1),
                    targets: Vec::new(),
                };
                let _ = handle.send_voice_target(&vt);
                return;
            }
            proto::voice_target::Target {
                session: valid_sessions,
                channel_id: None,
                group: None,
                links: None,
                children: None,
            }
        }
    };
    let vt = proto::VoiceTarget {
        id: Some(1),
        targets: vec![target],
    };
    let _ = handle.send_voice_target(&vt);
}

fn convert_proto_acl(acl: &mumble_client_protocol::proto::Acl, channel_name: String) -> crate::model::AclView {
    crate::model::AclView {
        channel_id: acl.channel_id,
        channel_name,
        inherit_acls: acl.inherit_acls.unwrap_or(true),
        groups: acl
            .groups
            .iter()
            .map(|g| crate::model::AclGroupView {
                name: g.name.clone(),
                inherited: g.inherited.unwrap_or(true),
                inherit: g.inherit.unwrap_or(true),
                inheritable: g.inheritable.unwrap_or(true),
                add: g.add.clone(),
                remove: g.remove.clone(),
                inherited_members: g.inherited_members.clone(),
            })
            .collect(),
        acls: acl
            .acls
            .iter()
            .map(|r| crate::model::AclRuleView {
                apply_here: r.apply_here.unwrap_or(true),
                apply_subs: r.apply_subs.unwrap_or(true),
                inherited: r.inherited.unwrap_or(true),
                user_id: r.user_id,
                group: r.group.clone(),
                grant: r.grant.unwrap_or(0),
                deny: r.deny.unwrap_or(0),
            })
            .collect(),
    }
}

fn to_proto_acl(view: &crate::model::AclView) -> mumble_client_protocol::proto::Acl {
    use mumble_client_protocol::proto;
    proto::Acl {
        channel_id: view.channel_id,
        inherit_acls: Some(view.inherit_acls),
        groups: view
            .groups
            .iter()
            .filter(|g| {
                !g.inherited
                    || !g.add.is_empty()
                    || !g.remove.is_empty()
                    || !g.inherit
                    || !g.inheritable
            })
            .map(|g| proto::acl::ChanGroup {
                name: g.name.clone(),
                inherited: Some(false),
                inherit: Some(g.inherit),
                inheritable: Some(g.inheritable),
                add: g.add.clone(),
                remove: g.remove.clone(),
                inherited_members: Vec::new(),
            })
            .collect(),
        acls: view
            .acls
            .iter()
            .filter(|r| !r.inherited)
            .map(|r| proto::acl::ChanAcl {
                apply_here: Some(r.apply_here),
                apply_subs: Some(r.apply_subs),
                inherited: Some(false),
                user_id: r.user_id,
                group: r.group.clone(),
                grant: Some(r.grant),
                deny: Some(r.deny),
            })
            .collect(),
        query: Some(false),
    }
}

fn convert_user_stats(
    stats: &mumble_client_protocol::proto::UserStats,
    name: String,
) -> crate::model::UserStatsView {
    let version = stats.version.as_ref().map(|v| {
        if let Some(rel) = &v.release {
            rel.clone()
        } else if let Some(v2) = v.version_v2 {
            let maj = (v2 >> 48) & 0xFFFF;
            let min = (v2 >> 32) & 0xFFFF;
            let pat = (v2 >> 16) & 0xFFFF;
            format!("{maj}.{min}.{pat}")
        } else if let Some(v1) = v.version_v1 {
            let maj = (v1 >> 16) & 0xFFFF;
            let min = (v1 >> 8) & 0xFF;
            let pat = v1 & 0xFF;
            format!("{maj}.{min}.{pat}")
        } else {
            "Unknown".to_owned()
        }
    });
    let os = stats.version.as_ref().and_then(|v| {
        match (v.os.as_deref(), v.os_version.as_deref()) {
            (Some(o), Some(ov)) if !ov.is_empty() => Some(format!("{o} {ov}")),
            (Some(o), _) => Some(o.to_owned()),
            _ => None,
        }
    });
    let address = stats.address.as_deref().and_then(|bytes| {
        if bytes.len() == 4 {
            Some(std::net::Ipv4Addr::new(bytes[0], bytes[1], bytes[2], bytes[3]).to_string())
        } else if bytes.len() == 16 {
            let mut arr = [0u8; 16];
            arr.copy_from_slice(bytes);
            let v6 = std::net::Ipv6Addr::from(arr);
            Some(v6.to_ipv4_mapped().map_or_else(|| v6.to_string(), |v4| v4.to_string()))
        } else {
            None
        }
    });
    let fc = stats.from_client.as_ref();
    let fs = stats.from_server.as_ref();
    let cert_sha1_hex = stats
        .certificates
        .iter()
        .map(|der| mumble_client_protocol::cert_hash(der))
        .collect();
    crate::model::UserStatsView {
        session: stats.session.unwrap_or(0),
        name,
        version,
        os,
        address,
        opus: stats.opus.unwrap_or(false),
        strong_certificate: stats.strong_certificate.unwrap_or(false),
        online_secs: stats.onlinesecs.unwrap_or(0),
        idle_secs: stats.idlesecs.unwrap_or(0),
        bandwidth_bps: stats.bandwidth,
        udp_packets: stats.udp_packets.unwrap_or(0),
        tcp_packets: stats.tcp_packets.unwrap_or(0),
        udp_ping_ms: stats.udp_ping_avg,
        tcp_ping_ms: stats.tcp_ping_avg,
        from_client_good: fc.and_then(|s| s.good).unwrap_or(0),
        from_client_late: fc.and_then(|s| s.late).unwrap_or(0),
        from_client_lost: fc.and_then(|s| s.lost).unwrap_or(0),
        from_client_resync: fc.and_then(|s| s.resync).unwrap_or(0),
        from_server_good: fs.and_then(|s| s.good).unwrap_or(0),
        from_server_late: fs.and_then(|s| s.late).unwrap_or(0),
        from_server_lost: fs.and_then(|s| s.lost).unwrap_or(0),
        from_server_resync: fs.and_then(|s| s.resync).unwrap_or(0),
        cert_sha1_hex,
    }
}

fn format_permission_denied(pd: &mumble_client_protocol::PermissionDenied) -> String {
    let base = match &pd.reason {
        Some(r) if !r.trim().is_empty() => r.trim().to_owned(),
        _ => format!("{:?}", pd.kind),
    };
    format!("Permission denied: {base}")
}

async fn ping_servers_task(
    targets: Vec<(String, u16)>,
    snapshot: Arc<RwLock<UiSnapshot>>,
    snapshot_version: Arc<AtomicU64>,
    ui_notify: UiNotifyCallback,
) {
    for (idx, (host, port)) in targets.into_iter().enumerate() {
        let snap = Arc::clone(&snapshot);
        let ver = Arc::clone(&snapshot_version);
        let notify = Arc::clone(&ui_notify);
        tokio::spawn(async move {
            ping_single_server(idx, host, port, snap, ver, notify).await;
        });
    }
}

async fn recv_ping_from(
    sock: &tokio::net::UdpSocket,
    expected_addr: SocketAddr,
    buf: &mut [u8],
    timeout_dur: Duration,
) -> Result<usize, Result<(), String>> {
    let deadline = tokio::time::Instant::now() + timeout_dur;
    loop {
        let rem = deadline.saturating_duration_since(tokio::time::Instant::now());
        if rem.is_zero() {
            return Err(Ok(()));
        }
        match tokio::time::timeout(rem, sock.recv_from(buf)).await {
            Ok(Ok((n, src))) => {
                if src == expected_addr {
                    return Ok(n);
                }
            }
            Ok(Err(e)) => return Err(Err(format!("Recv error: {e}"))),
            Err(_) => return Err(Ok(())),
        }
    }
}

async fn ping_single_server(
    idx: usize,
    host: String,
    port: u16,
    snapshot: Arc<RwLock<UiSnapshot>>,
    snapshot_version: Arc<AtomicU64>,
    ui_notify: UiNotifyCallback,
) {
    use mumble_client_protocol::query;
    let key = AppConfig::cert_key(&host, port);
    let res: Result<crate::model::ServerPingView, String> = async {
        let addr = resolve_socket_addr(&host, port)
            .await
            .map_err(|e| format!("DNS error: {e}"))?;
        let bind_addr = if addr.is_ipv6() { "[::]:0" } else { "0.0.0.0:0" };
        let sock = tokio::net::UdpSocket::bind(bind_addr)
            .await
            .map_err(|e| format!("UDP bind error: {e}"))?;
        let modern_echo = ((idx as u64).wrapping_add(1) << 1) ^ 0x4D55_4D42_4C45_0000;
        let legacy_echo = modern_echo ^ 1;
        let mut buf = [0u8; 64];

        let pkt = query::encode_query(modern_echo);
        let started = std::time::Instant::now();
        sock.send_to(&pkt, addr)
            .await
            .map_err(|e| format!("Send error: {e}"))?;

        let (n, legacy_started) =
            match recv_ping_from(&sock, addr, &mut buf, Duration::from_millis(600)).await {
                Ok(n) => (n, None),
                Err(Err(e)) => return Err(e),
                Err(Ok(())) => {
                    let legacy_pkt = query::encode_legacy_query(legacy_echo);
                    let ls = std::time::Instant::now();
                    sock.send_to(&legacy_pkt, addr)
                        .await
                        .map_err(|e| format!("Send error: {e}"))?;
                    match recv_ping_from(&sock, addr, &mut buf, Duration::from_millis(800)).await {
                        Ok(n) => (n, Some(ls)),
                        Err(Err(e)) => return Err(e),
                        Err(Ok(())) => return Err("Timeout".to_owned()),
                    }
                }
            };

        let ans = query::decode_answer(&buf[..n])
            .filter(|a| a.echo == modern_echo || (legacy_started.is_some() && a.echo == legacy_echo))
            .ok_or_else(|| "Invalid query reply".to_owned())?;
        let rtt_ms = if ans.echo == modern_echo {
            started.elapsed().as_millis() as u32
        } else {
            legacy_started.unwrap_or(started).elapsed().as_millis() as u32
        };
        Ok(crate::model::ServerPingView {
            key: key.clone(),
            online: true,
            rtt_ms: Some(rtt_ms),
            users: Some(ans.users),
            max_users: Some(ans.max_users),
            version: Some(ans.version.to_string()),
            error: None,
        })
    }
    .await;

    let entry = match res {
        Ok(v) => v,
        Err(err) => crate::model::ServerPingView {
            key: key.clone(),
            online: false,
            rtt_ms: None,
            users: None,
            max_users: None,
            version: None,
            error: Some(err),
        },
    };
    if let Ok(mut s) = snapshot.write() {
        s.server_pings.insert(key, entry);
    }
    notify_structural(&snapshot_version, &ui_notify);
}

fn bytes_to_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(out, "{b:02x}");
    }
    out
}

fn update_user_pref<F: FnOnce(&mut UserRxPrefs)>(
    session: u32,
    config_dir: &Path,
    config: &Arc<Mutex<AppConfig>>,
    snapshot: &Arc<RwLock<UiSnapshot>>,
    mixer_tx: &Sender<MixerMessage>,
    last_sent_mixer_prefs: &mut HashMap<u32, (UserRxPrefs, bool)>,
    mutate: F,
) {
    let mut updated_prefs = None;
    let mut server_prio = false;
    let mut pref_key = None;

    if let Ok(mut s) = snapshot.write()
        && let Some(u) = s.users.get_mut(&session) {
            mutate(&mut u.prefs);
            updated_prefs = Some(u.prefs);
            server_prio = u.server_priority;
            pref_key = Some(pref_key_for(u.cert_hash.as_deref(), &u.name));
        }

    if let (Some(prefs), Some(key)) = (updated_prefs, pref_key) {
        let _ = mixer_tx.send(MixerMessage::SetUserPrefs(session, prefs));
        let entry = last_sent_mixer_prefs
            .entry(session)
            .or_insert((prefs, server_prio));
        entry.0 = prefs;
        if let Ok(mut cfg) = config.lock() {
            let prev_ignore = cfg
                .per_user_prefs
                .get(&key)
                .is_some_and(|p| p.ignore_messages);
            cfg.per_user_prefs.insert(
                key,
                SavedUserPrefs {
                    volume: prefs.volume,
                    local_mute: prefs.local_mute,
                    local_priority: prefs.local_priority,
                    ns_mode: prefs.ns_mode.into(),
                    gated_lufs_enabled: prefs.gated_lufs_enabled,
                    spatial_seat: prefs.spatial_seat.into(),
                    ignore_messages: prev_ignore,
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
    audio.to_mixer_config(self_deaf)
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
    let addrs: Vec<SocketAddr> = tokio::net::lookup_host((host, port)).await?.collect();
    addrs
        .iter()
        .find(|a| a.is_ipv4())
        .copied()
        .or_else(|| addrs.into_iter().next())
        .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::NotFound, "no address"))
}

fn push_system_log(snapshot: &Arc<RwLock<UiSnapshot>>, text: &str) {
    if let Ok(mut s) = snapshot.write() {
        s.chat_log.push(ChatEntry {
            timestamp: now_hms(),
            sender: "System".to_owned(),
            sender_session: None,
            is_self: false,
            text: text.to_owned(),
            is_system: true,
            target_mode: crate::model::ChatTargetMode::System,
            target_label: "System".to_owned(),
            inline_images: Vec::new(),
            links: if text.contains("http") || text.contains("mumble://") {
                extract_rich_links(text)
            } else {
                Vec::new()
            },
        });
        trim_chat_log(&mut s.chat_log);
        s.chat_seq = s.chat_seq.saturating_add(1);
    }
}

fn now_hms() -> String {
    chrono::Local::now().format("%H:%M:%S").to_string()
}

fn now_local_filename_stamp() -> String {
    chrono::Local::now().format("%Y%m%d-%H%M%S").to_string()
}

fn format_system_time_local(t: SystemTime) -> String {
    chrono::DateTime::<chrono::Local>::from(t)
        .format("%Y-%m-%d %H:%M")
        .to_string()
}

fn format_rfc3339_to_local(raw: &str) -> String {
    let trimmed = raw.trim();
    if let Ok(dt) = chrono::DateTime::parse_from_rfc3339(trimmed) {
        return dt
            .with_timezone(&chrono::Local)
            .format("%Y-%m-%d %H:%M")
            .to_string();
    }
    if let Some(sys_time) = mumble_client_protocol::ban::parse_iso(trimmed) {
        return format_system_time_local(sys_time);
    }
    if let Ok(naive) = chrono::NaiveDateTime::parse_from_str(trimmed, "%Y-%m-%d %H:%M:%S") {
        let utc_dt = naive.and_utc();
        return utc_dt
            .with_timezone(&chrono::Local)
            .format("%Y-%m-%d %H:%M")
            .to_string();
    }
    raw.to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use std::time::UNIX_EPOCH;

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

    #[test]
    fn headless_core_supports_recording_loopback_and_bookmarks() {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("mumble_core_feat_{nonce}"));
        let mut engine = CoreEngine::start(dir.clone(), Arc::new(|| {}));

        engine.send(CoreCommand::PlayCue(mumble_dsp::CueKind::Connected));
        thread::sleep(Duration::from_millis(60));
        assert!(engine.is_audio_active());
        // Built-in Connected cue is 360 ms; cold-start hold must not cut off its tail early.
        thread::sleep(Duration::from_millis(300));
        assert!(engine.is_audio_active());
        let deadline = Instant::now() + Duration::from_millis(1_000);
        while engine.is_audio_active() && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(25));
        }
        assert!(!engine.is_audio_active());

        engine
            .whisper_flag()
            .store(true, std::sync::atomic::Ordering::Relaxed);
        engine.notify_whisper_changed();
        assert!(engine.snapshot().whisper_active);
        engine
            .whisper_flag()
            .store(false, std::sync::atomic::Ordering::Relaxed);
        engine.notify_whisper_changed();
        assert!(!engine.snapshot().whisper_active);

        engine.send(CoreCommand::SetLoopbackTest(true));
        thread::sleep(Duration::from_millis(60));
        assert!(engine.snapshot().loopback_test_active);
        assert!(engine.is_audio_active());

        engine.send(CoreCommand::StartRecording);
        thread::sleep(Duration::from_millis(80));
        let snap = engine.snapshot();
        assert!(snap.recording_active);
        let rec_path = snap.recording_path.expect("recording path set");
        assert!(std::path::Path::new(&rec_path).exists());

        engine.send(CoreCommand::StopRecording);
        engine.send(CoreCommand::SetLoopbackTest(false));
        thread::sleep(Duration::from_millis(80));
        let snap2 = engine.snapshot();
        assert!(!snap2.recording_active);
        assert!(!snap2.loopback_test_active);
        assert!(!engine.is_audio_active());

        engine.update_ui_settings(|cfg| {
            cfg.upsert_server(SavedServer {
                name: "Dev".into(),
                host: "localhost".into(),
                port: 64738,
                username: "Tester".into(),
                password: None,
                channel: String::new(),
                tokens: Vec::new(),
                auto_connect: false,
            });
        });
        assert_eq!(engine.config_copy().servers.len(), 1);
        engine.update_ui_settings(|cfg| {
            cfg.remove_server(0);
        });
        assert!(engine.config_copy().servers.is_empty());

        engine.shutdown();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn udp_server_ping_decodes_legacy_reply_and_handles_offline() {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("mumble_core_ping_{nonce}"));
        let mut engine = CoreEngine::start(dir.clone(), Arc::new(|| {}));

        let offline_sock = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
        let offline_port = offline_sock.local_addr().unwrap().port();
        drop(offline_sock);

        let mock_sock = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
        mock_sock
            .set_read_timeout(Some(Duration::from_millis(200)))
            .unwrap();
        let mock_port = mock_sock.local_addr().unwrap().port();

        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stop_clone = Arc::clone(&stop);
        let responder = thread::spawn(move || {
            let mut buf = [0u8; 64];
            while !stop_clone.load(std::sync::atomic::Ordering::Relaxed) {
                if let Ok((n, src)) = mock_sock.recv_from(&mut buf)
                    && n == 12
                    && &buf[..4] == [0u8, 0, 0, 0].as_slice()
                {
                    let mut reply = [0u8; 24];
                    let v1 = mumble_client_protocol::MumbleVersion::new(1, 4, 230)
                        .to_v1()
                        .to_be_bytes();
                    reply[0..4].copy_from_slice(&v1);
                    reply[4..12].copy_from_slice(&buf[4..12]);
                    reply[12..16].copy_from_slice(&7u32.to_be_bytes());
                    reply[16..20].copy_from_slice(&32u32.to_be_bytes());
                    reply[20..24].copy_from_slice(&72_000u32.to_be_bytes());
                    let _ = mock_sock.send_to(&reply, src);
                }
            }
        });

        engine.send(CoreCommand::PingServers(vec![
            ("127.0.0.1".into(), mock_port),
            ("127.0.0.1".into(), offline_port),
        ]));

        let mock_key = format!("127.0.0.1:{mock_port}");
        let offline_key = format!("127.0.0.1:{offline_port}");
        let deadline = std::time::Instant::now() + Duration::from_secs(3);
        let pings = loop {
            let snap = engine.snapshot();
            if snap.server_pings.contains_key(&mock_key)
                && snap.server_pings.contains_key(&offline_key)
            {
                break snap.server_pings;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "timed out waiting for UDP server pings: {:?}",
                snap.server_pings
            );
            thread::sleep(Duration::from_millis(20));
        };

        let mock_ping = &pings[&mock_key];
        assert!(mock_ping.online);
        assert_eq!(mock_ping.users, Some(7));
        assert_eq!(mock_ping.max_users, Some(32));
        assert_eq!(mock_ping.version.as_deref(), Some("1.4.230"));
        assert!(mock_ping.rtt_ms.is_some());

        let offline_ping = &pings[&offline_key];
        assert!(!offline_ping.online);

        stop.store(true, std::sync::atomic::Ordering::Relaxed);
        let _ = responder.join();
        engine.shutdown();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn headless_core_handles_avatar_clear_chat_and_push_to_mute() {
        use image::ImageEncoder;

        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("mumble_core_avatar_{nonce}"));
        let mut engine = CoreEngine::start(dir.clone(), Arc::new(|| {}));

        assert!(!engine.push_to_mute_flag().load(Ordering::Relaxed));
        engine.push_to_mute_flag().store(true, Ordering::Relaxed);
        assert!(engine.push_to_mute_flag().load(Ordering::Relaxed));
        engine.push_to_mute_flag().store(false, Ordering::Relaxed);

        let mut seed = UiSnapshot {
            own_session: Some(10),
            ..Default::default()
        };
        seed.users.insert(
            10,
            UserView {
                session: 10,
                name: "SelfUser".into(),
                channel_id: 0,
                is_self: true,
                self_mute: false,
                self_deaf: false,
                server_mute: false,
                server_deaf: false,
                suppressed: false,
                server_priority: false,
                recording: false,
                cert_hash: None,
                user_id: None,
                comment: None,
                comment_html: None,
                comment_images: Vec::new(),
                comment_links: Vec::new(),
                local_comment: None,
                comment_hash: None,
                texture_hash: None,
                avatar: None,
                ignore_messages: false,
                is_speaking: false,
                is_whispering: false,
                rms_db: -96.0,
                lufs_gain_db: 0.0,
                lufs_frozen: true,
                in_comfort_window: true,
                ns_active: false,
                ns_suspended: true,
                spatial_pan: 0.0,
                prefs: UserRxPrefs::default(),
            },
        );
        engine.seed_snapshot_for_test(seed);

        let mut png = Vec::new();
        image::codecs::png::PngEncoder::new(&mut png)
            .write_image(&vec![200u8; 400 * 100 * 4], 400, 100, image::ExtendedColorType::Rgba8)
            .unwrap();
        let expected_len = png.len();
        let expected_sha1 = cert_hash(&png);

        let wait_for_snap = |eng: &CoreEngine, pred: fn(&UiSnapshot) -> bool, what: &str| -> UiSnapshot {
            let deadline = std::time::Instant::now() + Duration::from_secs(3);
            loop {
                let s = eng.snapshot();
                if pred(&s) {
                    return s;
                }
                assert!(std::time::Instant::now() < deadline, "timed out waiting for {what}");
                thread::sleep(Duration::from_millis(10));
            }
        };

        engine.send(CoreCommand::SetOwnAvatar(Some(png)));
        let snap = wait_for_snap(&engine, |s| s.own_avatar.is_some(), "own_avatar decoded");
        let own_av = snap.own_avatar.as_ref().expect("own_avatar decoded");
        assert_eq!((own_av.width, own_av.height), (128, 32));
        assert_eq!(snap.own_avatar_bytes_len, expected_len);
        let self_user = &snap.users[&10];
        let user_av = self_user
            .avatar
            .as_ref()
            .expect("users[own_session].avatar synced optimistically");
        assert_eq!((user_av.width, user_av.height), (128, 32));
        assert_eq!(self_user.texture_hash.as_deref(), Some(expected_sha1.as_str()));
        assert!(dir.join("avatar.png").exists());
        assert!(!snap.chat_log.is_empty());

        engine.send(CoreCommand::ClearChatLog);
        let cleared = wait_for_snap(&engine, |s| s.chat_log.is_empty(), "chat_log cleared");
        assert!(cleared.chat_log.is_empty());

        engine.shutdown();

        // Reloading from disk initializes own_avatar at 128px wide automatically
        let mut engine2 = CoreEngine::start(dir.clone(), Arc::new(|| {}));
        let snap2 = engine2.snapshot();
        let av2 = snap2.own_avatar.as_ref().expect("reloaded own_avatar");
        assert_eq!((av2.width, av2.height), (128, 32));
        assert_eq!(snap2.own_avatar_bytes_len, expected_len);

        let mut seed2 = snap2.clone();
        seed2.own_session = Some(10);
        seed2.users.insert(
            10,
            UserView {
                session: 10,
                name: "SelfUser".into(),
                channel_id: 0,
                is_self: true,
                self_mute: false,
                self_deaf: false,
                server_mute: false,
                server_deaf: false,
                suppressed: false,
                server_priority: false,
                recording: false,
                cert_hash: None,
                user_id: None,
                comment: None,
                comment_html: None,
                comment_images: Vec::new(),
                comment_links: Vec::new(),
                local_comment: None,
                comment_hash: None,
                texture_hash: Some(expected_sha1),
                avatar: snap2.own_avatar.clone(),
                ignore_messages: false,
                is_speaking: false,
                is_whispering: false,
                rms_db: -96.0,
                lufs_gain_db: 0.0,
                lufs_frozen: true,
                in_comfort_window: true,
                ns_active: false,
                ns_suspended: true,
                spatial_pan: 0.0,
                prefs: UserRxPrefs::default(),
            },
        );
        engine2.seed_snapshot_for_test(seed2);

        engine2.send(CoreCommand::SetOwnAvatar(None));
        thread::sleep(Duration::from_millis(80));
        let snap3 = engine2.snapshot();
        assert!(snap3.own_avatar.is_none());
        assert_eq!(snap3.own_avatar_bytes_len, 0);
        assert!(snap3.users[&10].avatar.is_none());
        assert!(snap3.users[&10].texture_hash.is_none());
        assert!(!dir.join("avatar.png").exists());

        engine2.shutdown();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn headless_core_updates_master_volume_and_whisper_ring_state() {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("mumble_core_master_{nonce}"));
        let mut engine = CoreEngine::start(dir.clone(), Arc::new(|| {}));

        let mut snap = UiSnapshot {
            own_session: Some(10),
            ..Default::default()
        };
        snap.users.insert(
            10,
            UserView {
                session: 10,
                name: "Self".into(),
                channel_id: 0,
                is_self: true,
                self_mute: false,
                self_deaf: false,
                server_mute: false,
                server_deaf: false,
                suppressed: false,
                server_priority: false,
                recording: false,
                cert_hash: None,
                user_id: None,
                comment: None,
                comment_html: None,
                comment_images: Vec::new(),
                comment_links: Vec::new(),
                local_comment: None,
                comment_hash: None,
                texture_hash: None,
                avatar: None,
                ignore_messages: false,
                is_speaking: true,
                is_whispering: false,
                rms_db: -20.0,
                lufs_gain_db: 0.0,
                lufs_frozen: true,
                in_comfort_window: true,
                ns_active: false,
                ns_suspended: true,
                spatial_pan: 0.0,
                prefs: UserRxPrefs::default(),
            },
        );
        engine.seed_snapshot_for_test(snap);

        engine.whisper_flag().store(true, Ordering::Relaxed);
        engine.notify_whisper_changed();
        let after_wh = engine.snapshot();
        assert!(after_wh.whisper_active);
        assert!(after_wh.users[&10].is_whispering);

        engine.send(CoreCommand::SetMasterVolume(1.65));
        thread::sleep(Duration::from_millis(60));
        assert!((engine.snapshot().audio_settings.master_volume - 1.65).abs() < 0.001);
        assert!((engine.config_copy().audio.master_volume - 1.65).abs() < 0.001);

        engine.shutdown();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn now_hms_matches_local_clock_format() {
        let local_before = chrono::Local::now();
        let hms = now_hms();
        let local_after = chrono::Local::now();
        let valid = hms == local_before.format("%H:%M:%S").to_string()
            || hms == local_after.format("%H:%M:%S").to_string();
        assert!(valid, "expected local HH:MM:SS clock time, got {hms}");
    }

    #[test]
    fn formats_rfc3339_and_system_time_in_local_timezone() {
        let rfc = "2026-12-17T12:34:56Z";
        let expected_rfc = chrono::DateTime::parse_from_rfc3339(rfc)
            .unwrap()
            .with_timezone(&chrono::Local)
            .format("%Y-%m-%d %H:%M")
            .to_string();
        assert_eq!(format_rfc3339_to_local(rfc), expected_rfc);
        assert_eq!(format_rfc3339_to_local("not-a-timestamp"), "not-a-timestamp");

        let sys = UNIX_EPOCH + Duration::from_secs(1_765_974_896);
        let expected_sys = chrono::DateTime::<chrono::Local>::from(sys)
            .format("%Y-%m-%d %H:%M")
            .to_string();
        assert_eq!(format_system_time_local(sys), expected_sys);
    }

    #[test]
    fn headless_core_logs_notice_when_sending_rich_image_offline() {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("mumble_core_rich_{nonce}"));
        let mut engine = CoreEngine::start(dir.clone(), Arc::new(|| {}));

        engine.send(CoreCommand::SendRichMessage {
            target: ChatMessageTarget::Channel(None),
            text: "screenshot".to_owned(),
            images: vec![vec![1, 2, 3, 4]],
        });
        thread::sleep(Duration::from_millis(60));
        let snap = engine.snapshot();
        assert!(
            snap.chat_log
                .iter()
                .any(|e| e.is_system && e.text.contains("Not connected")),
            "expected offline notice in system log, got {:?}",
            snap.chat_log
                .iter()
                .map(|e| &e.text)
                .collect::<Vec<_>>()
        );

        engine.shutdown();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn live_volumes_atomic_prefs_deaf_restore_and_guards_work() {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("mumble_core_v8_{nonce}"));
        let notifies = Arc::new(AtomicU64::new(0));
        let notifies_c = Arc::clone(&notifies);
        let mut engine = CoreEngine::start(
            dir.clone(),
            Arc::new(move || {
                notifies_c.fetch_add(1, Ordering::Relaxed);
            }),
        );

        // Seed a peer user so SetUserVolumeLive / UpdateUserPrefs can mutate it
        let mut snap = UiSnapshot::default();
        snap.users.insert(
            20,
            UserView {
                session: 20,
                name: "Peer".into(),
                channel_id: 0,
                is_self: false,
                self_mute: false,
                self_deaf: false,
                server_mute: false,
                server_deaf: false,
                suppressed: false,
                server_priority: false,
                recording: false,
                cert_hash: Some("deadbeef".into()),
                user_id: None,
                comment: None,
                comment_html: None,
                comment_images: Vec::new(),
                comment_links: Vec::new(),
                local_comment: None,
                comment_hash: None,
                texture_hash: None,
                avatar: None,
                ignore_messages: false,
                is_speaking: false,
                is_whispering: false,
                rms_db: -96.0,
                lufs_gain_db: 0.0,
                lufs_frozen: true,
                in_comfort_window: true,
                ns_active: false,
                ns_suspended: true,
                spatial_pan: 0.0,
                prefs: UserRxPrefs::default(),
            },
        );
        engine.seed_snapshot_for_test(snap);
        thread::sleep(Duration::from_millis(250));

        let before_live = notifies.load(Ordering::Relaxed);
        engine.set_master_volume_live(1.42);
        assert!((engine.snapshot().audio_settings.master_volume - 1.42).abs() < 0.001);
        assert_eq!(notifies.load(Ordering::Relaxed), before_live);

        engine.send(CoreCommand::SetUserVolumeLive {
            session: 20,
            volume: 1.75,
        });
        thread::sleep(Duration::from_millis(40));
        assert!((engine.snapshot().users[&20].prefs.volume - 1.75).abs() < 0.001);
        assert_eq!(notifies.load(Ordering::Relaxed), before_live);

        let new_prefs = UserRxPrefs {
            volume: 1.35,
            local_mute: true,
            local_priority: true,
            ns_mode: mumble_dsp::UserRxNsOverride::ForceDeepFilter,
            gated_lufs_enabled: true,
            spatial_seat: mumble_dsp::UserSpatialSeatOverride::FrontLeft,
        };
        engine.send(CoreCommand::UpdateUserPrefs {
            session: 20,
            prefs: new_prefs,
            ignore_messages: true,
        });
        thread::sleep(Duration::from_millis(60));
        let peer = engine.snapshot().users[&20].clone();
        assert_eq!(peer.prefs, new_prefs);
        assert_eq!(
            peer.prefs.spatial_seat,
            mumble_dsp::UserSpatialSeatOverride::FrontLeft
        );
        assert!(peer.ignore_messages);
        assert!(engine.config_copy().per_user_prefs.contains_key("cert:deadbeef"));

        // Deafen while unmuted, then undeafen -> restores unmuted
        engine.send(CoreCommand::SetSelfMute(false));
        engine.send(CoreCommand::SetSelfDeaf(true));
        thread::sleep(Duration::from_millis(50));
        assert!(engine.snapshot().self_deaf && engine.snapshot().self_mute);
        engine.send(CoreCommand::SetSelfDeaf(false));
        thread::sleep(Duration::from_millis(50));
        assert!(!engine.snapshot().self_deaf && !engine.snapshot().self_mute);

        // Deafen while already muted, then undeafen -> preserves muted
        engine.send(CoreCommand::SetSelfMute(true));
        engine.send(CoreCommand::SetSelfDeaf(true));
        thread::sleep(Duration::from_millis(50));
        engine.send(CoreCommand::SetSelfDeaf(false));
        thread::sleep(Duration::from_millis(50));
        assert!(!engine.snapshot().self_deaf && engine.snapshot().self_mute);

        // Offline StartRecording rejected when !loopback_test
        engine.send(CoreCommand::StartRecording);
        thread::sleep(Duration::from_millis(50));
        assert!(!engine.snapshot().recording_active);

        // Ad-hoc Connect omits plaintext password in MRU server entry and preserves channel
        engine.send(CoreCommand::Connect {
            host: "127.0.0.1".to_owned(),
            port: 1,
            username: "Tester".to_owned(),
            password: Some("secret-pass".to_owned()),
            tokens: Vec::new(),
            initial_channel: vec!["Lobby".to_owned(), "Sub".to_owned()],
        });
        thread::sleep(Duration::from_millis(70));
        engine.send(CoreCommand::Disconnect);
        let cfg = engine.config_copy();
        assert_eq!(cfg.servers.len(), 1);
        assert!(cfg.servers[0].password.is_none());
        assert_eq!(cfg.servers[0].channel, "Lobby/Sub");

        engine.shutdown();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn trim_chat_log_caps_entries_and_strips_old_raw_bytes() {
        let mut log = Vec::new();
        for i in 0..135usize {
            log.push(ChatEntry {
                timestamp: "12:00:00".to_owned(),
                sender: "A".to_owned(),
                sender_session: Some(1),
                is_self: false,
                text: format!("msg {i}"),
                is_system: false,
                target_mode: crate::model::ChatTargetMode::Channel,
                target_label: "#Root".to_owned(),
                inline_images: Vec::new(),
                links: Vec::new(),
            });
        }
        trim_chat_log(&mut log);
        assert_eq!(log.len(), MAX_CHAT_LOG_ENTRIES);
        assert_eq!(log[0].text, "msg 15");

        let mut img_log = vec![
            ChatEntry {
                timestamp: "12:00:01".to_owned(),
                sender: "A".to_owned(),
                sender_session: Some(1),
                is_self: false,
                text: "old".to_owned(),
                is_system: false,
                target_mode: crate::model::ChatTargetMode::Channel,
                target_label: "#Root".to_owned(),
                inline_images: vec![Arc::new(ChatImage {
                    id: 1,
                    width: 4,
                    height: 4,
                    rgba: vec![0; 64],
                    orig_width: 4,
                    orig_height: 4,
                    raw_bytes: vec![1u8; 7 * 1024 * 1024],
                    ext: "png".to_owned(),
                })],
                links: Vec::new(),
            },
            ChatEntry {
                timestamp: "12:00:02".to_owned(),
                sender: "A".to_owned(),
                sender_session: Some(1),
                is_self: false,
                text: "new".to_owned(),
                is_system: false,
                target_mode: crate::model::ChatTargetMode::Channel,
                target_label: "#Root".to_owned(),
                inline_images: vec![Arc::new(ChatImage {
                    id: 2,
                    width: 4,
                    height: 4,
                    rgba: vec![0; 64],
                    orig_width: 4,
                    orig_height: 4,
                    raw_bytes: vec![2u8; 7 * 1024 * 1024],
                    ext: "png".to_owned(),
                })],
                links: Vec::new(),
            },
        ];
        trim_chat_log(&mut img_log);
        assert!(img_log[0].inline_images[0].raw_bytes.is_empty());
        assert_eq!(img_log[0].inline_images[0].rgba.len(), 64);
        assert_eq!(img_log[1].inline_images[0].raw_bytes.len(), 7 * 1024 * 1024);
    }

    #[test]
    fn mark_comment_seen_persists_to_config() {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("mumble_core_seen_{nonce}"));
        let mut engine = CoreEngine::start(dir.clone(), Arc::new(|| {}));
        engine.send(CoreCommand::MarkCommentSeen {
            key: "ch:2".to_owned(),
            signature: "abc123".to_owned(),
        });
        thread::sleep(Duration::from_millis(60));
        assert_eq!(
            engine.config_copy().seen_comments.get("ch:2").map(String::as_str),
            Some("abc123")
        );
        let reloaded = AppConfig::load_from_dir(&dir);
        assert_eq!(
            reloaded.seen_comments.get("ch:2").map(String::as_str),
            Some("abc123")
        );
        engine.shutdown();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sync_server_state_clears_empty_desc_and_sets_entry_flags() {
        let mut state = ServerState::default();
        state.channels.insert(
            0,
            mumble_client_protocol::state::Channel {
                id: 0,
                name: "Renamed Root".to_owned(),
                ..Default::default()
            },
        );
        state.channels.insert(
            5,
            mumble_client_protocol::state::Channel {
                id: 5,
                parent: Some(0),
                name: "Locked".to_owned(),
                description: Some("".to_owned()),
                description_hash: Some(vec![0xDE, 0xAD]),
                is_enter_restricted: true,
                can_enter: Some(false),
                ..Default::default()
            },
        );
        let cfg = Arc::new(Mutex::new(AppConfig::default()));
        let snap = Arc::new(RwLock::new(UiSnapshot {
            status: ConnectionStatus::Connected {
                host: "127.0.0.1".to_owned(),
                port: 64738,
                server_name: "Old Root".to_owned(),
            },
            active_acl: Some(crate::model::AclView {
                channel_id: 999,
                channel_name: "Gone".to_owned(),
                inherit_acls: false,
                groups: Vec::new(),
                acls: Vec::new(),
            }),
            ..Default::default()
        }));
        let (mixer_tx, _mixer_rx) = unbounded();
        let avatar_cache = HashMap::new();
        let mut listener_volumes = HashMap::from([(999u32, 1.5f32)]);
        let mut pending_listener_volumes = HashMap::new();
        let mut pending_listening = HashMap::from([(5u32, (true, Instant::now()))]);
        let mut last_sent_mixer_prefs = HashMap::new();
        let mut live_volume_overrides = HashMap::new();
        let mut session_channels = HashMap::new();
        let mut last_channel_roster = Vec::new();
        let mut rich_cache = RichParsedCache::new();
        let self_voice = Arc::new(Mutex::new(SelfVoiceState::default()));
        let recording_flag = AtomicBool::new(false);
        let effective_deaf = AtomicBool::new(false);
        let server_tx_blocked = AtomicBool::new(false);
        let server_rx_deaf = AtomicBool::new(false);

        sync_server_state(
            &state,
            &cfg,
            &snap,
            &mixer_tx,
            &avatar_cache,
            &mut listener_volumes,
            &mut pending_listener_volumes,
            &mut pending_listening,
            &mut last_sent_mixer_prefs,
            &mut live_volume_overrides,
            &mut session_channels,
            &mut last_channel_roster,
            &mut rich_cache,
            &self_voice,
            &recording_flag,
            &effective_deaf,
            &server_tx_blocked,
            &server_rx_deaf,
            &None,
        );

        assert!(!listener_volumes.contains_key(&999));
        let s = snap.read().unwrap();
        assert!(s.active_acl.is_none());
        match &s.status {
            ConnectionStatus::Connected { server_name, .. } => {
                assert_eq!(server_name, "Renamed Root");
            }
            other => panic!("unexpected status: {other:?}"),
        }
        let ch5 = &s.channels[&5];
        assert!(ch5.description.is_none());
        assert!(ch5.description_html.is_none());
        assert!(ch5.description_hash.is_none());
        assert!(ch5.is_enter_restricted);
        assert!(!ch5.can_enter);
        assert!(ch5.is_listening);
    }

    #[test]
    fn sync_server_state_preserves_authoritative_local_self_voice_over_stale_server_echo() {
        let mut state = ServerState {
            session: Some(1),
            ..Default::default()
        };
        state.channels.insert(
            0,
            mumble_client_protocol::state::Channel {
                id: 0,
                name: "Root".to_owned(),
                ..Default::default()
            },
        );
        state.users.insert(
            1,
            mumble_client_protocol::state::User {
                session: 1,
                name: "Self".to_owned(),
                channel_id: 0,
                self_mute: false,
                self_deaf: false,
                recording: false,
                ..Default::default()
            },
        );
        let cfg = Arc::new(Mutex::new(AppConfig::default()));
        let snap = Arc::new(RwLock::new(UiSnapshot::default()));
        let (mixer_tx, _mixer_rx) = unbounded();
        let avatar_cache = HashMap::new();
        let mut listener_volumes = HashMap::new();
        let mut pending_listener_volumes = HashMap::new();
        let mut pending_listening = HashMap::new();
        let mut last_sent_mixer_prefs = HashMap::new();
        let mut live_volume_overrides = HashMap::new();
        let mut session_channels = HashMap::new();
        let mut last_channel_roster = Vec::new();
        let mut rich_cache = RichParsedCache::new();
        let self_voice = Arc::new(Mutex::new(SelfVoiceState {
            self_muted: true,
            self_deaf: true,
            muted_before_deaf: false,
            generation: 3,
        }));
        let recording_flag = AtomicBool::new(true);
        let effective_deaf = AtomicBool::new(false);
        let server_tx_blocked = AtomicBool::new(false);
        let server_rx_deaf = AtomicBool::new(false);

        sync_server_state(
            &state,
            &cfg,
            &snap,
            &mixer_tx,
            &avatar_cache,
            &mut listener_volumes,
            &mut pending_listener_volumes,
            &mut pending_listening,
            &mut last_sent_mixer_prefs,
            &mut live_volume_overrides,
            &mut session_channels,
            &mut last_channel_roster,
            &mut rich_cache,
            &self_voice,
            &recording_flag,
            &effective_deaf,
            &server_tx_blocked,
            &server_rx_deaf,
            &None,
        );

        let s = snap.read().unwrap();
        assert!(s.self_mute);
        assert!(s.self_deaf);
        assert!(effective_deaf.load(Ordering::Acquire));
        let me = &s.users[&1];
        assert!(me.self_mute);
        assert!(me.self_deaf);
        assert!(me.recording);
        assert!(!me.is_speaking);
        assert!(!me.is_whispering);
    }

    #[test]
    fn rapid_consecutive_mute_deaf_and_recording_toggles_stay_in_sync() {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("rustle_rapid_toggle_{nonce}"));
        let mut engine = CoreEngine::start(dir.clone(), Arc::new(|| {}));

        // Seed own user so me.self_mute/self_deaf/recording parity is verified too.
        let mut seeded = engine.snapshot();
        seeded.own_session = Some(1);
        seeded.users.insert(
            1,
            crate::model::UserView {
                session: 1,
                name: "Self".to_owned(),
                channel_id: 0,
                is_self: true,
                self_mute: false,
                self_deaf: false,
                server_mute: false,
                server_deaf: false,
                suppressed: false,
                server_priority: false,
                recording: false,
                cert_hash: None,
                user_id: None,
                comment: None,
                comment_html: None,
                comment_images: Vec::new(),
                comment_links: Vec::new(),
                local_comment: None,
                comment_hash: None,
                texture_hash: None,
                avatar: None,
                ignore_messages: false,
                is_speaking: true,
                is_whispering: false,
                rms_db: -20.0,
                lufs_gain_db: 0.0,
                lufs_frozen: true,
                in_comfort_window: true,
                ns_active: false,
                ns_suspended: true,
                spatial_pan: 0.0,
                prefs: UserRxPrefs::default(),
            },
        );
        engine.seed_snapshot_for_test(seeded);

        // Rapid consecutive mute toggles with zero sleep must strictly alternate.
        assert_eq!(engine.toggle_self_mute(), (true, false));
        assert!(engine.snapshot().self_mute);
        assert!(!engine.snapshot().users[&1].is_speaking);
        assert_eq!(engine.toggle_self_mute(), (false, false));
        assert!(!engine.snapshot().self_mute);
        assert_eq!(engine.toggle_self_mute(), (true, false));
        assert_eq!(engine.toggle_self_mute(), (false, false));
        assert!(!engine.snapshot().self_mute && !engine.snapshot().self_deaf);

        // Rapid deafen while unmuted -> deaf+muted -> undeafen -> unmuted -> deafen.
        assert_eq!(engine.toggle_self_deaf(), (true, true));
        assert_eq!(engine.toggle_self_deaf(), (false, false));
        assert_eq!(engine.toggle_self_deaf(), (true, true));
        // Unmute while deafened clears both deaf and mute immediately.
        assert_eq!(engine.toggle_self_mute(), (false, false));
        assert!(!engine.snapshot().self_mute && !engine.snapshot().self_deaf);

        // Deafen while already muted -> undeafen preserves muted_before_deaf.
        assert_eq!(engine.toggle_self_mute(), (true, false));
        assert_eq!(engine.toggle_self_deaf(), (true, true));
        assert_eq!(engine.toggle_self_deaf(), (true, false));
        thread::sleep(Duration::from_millis(80));
        let settled = engine.snapshot();
        assert!(settled.self_mute && !settled.self_deaf);
        assert!(settled.users[&1].self_mute && !settled.users[&1].self_deaf);

        // Same-second ToggleRecording start -> stop -> start yields unique WAV paths and instant stop.
        engine.send(CoreCommand::SetLoopbackTest(true));
        thread::sleep(Duration::from_millis(60));
        engine.send(CoreCommand::ToggleRecording);
        thread::sleep(Duration::from_millis(80));
        let rec1 = engine.snapshot();
        assert!(rec1.recording_active);
        assert!(rec1.users[&1].recording);
        let path1 = rec1.recording_path.clone().expect("first recording path");
        engine.send(CoreCommand::ToggleRecording);
        thread::sleep(Duration::from_millis(20));
        let stopped = engine.snapshot();
        assert!(!stopped.recording_active);
        assert!(!stopped.users[&1].recording);
        engine.send(CoreCommand::ToggleRecording);
        thread::sleep(Duration::from_millis(80));
        let rec2 = engine.snapshot();
        assert!(rec2.recording_active);
        let path2 = rec2.recording_path.clone().expect("second recording path");
        assert_ne!(path1, path2, "rapid same-second recordings must not collide");
        assert!(std::path::Path::new(&path1).exists());
        assert!(std::path::Path::new(&path2).exists());
        engine.send(CoreCommand::ToggleRecording);
        engine.send(CoreCommand::SetLoopbackTest(false));
        thread::sleep(Duration::from_millis(80));
        assert!(!engine.snapshot().recording_active);

        engine.shutdown();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn trim_chat_log_compacts_old_rgba_within_budget_with_fresh_id() {
        let make_img = |id: u64, w: u32, h: u32| {
            Arc::new(ChatImage {
                id,
                width: w,
                height: h,
                rgba: vec![128u8; (w * h * 4) as usize],
                orig_width: w * 2,
                orig_height: h * 2,
                raw_bytes: Vec::new(),
                ext: "png".to_owned(),
            })
        };
        let make_entry = |id: u64, w: u32, h: u32| ChatEntry {
            timestamp: "12:00:00".to_owned(),
            sender: "A".to_owned(),
            sender_session: Some(1),
            is_self: false,
            text: format!("img {id}"),
            is_system: false,
            target_mode: crate::model::ChatTargetMode::Channel,
            target_label: "#Root".to_owned(),
            inline_images: vec![make_img(id, w, h)],
            links: Vec::new(),
        };

        // 24 x (384x384x4 = 589,824 B) = ~14.16 MiB > 10 MiB budget
        let mut log: Vec<ChatEntry> = (0..24u64).map(|i| make_entry(1000 + i, 384, 384)).collect();
        trim_chat_log(&mut log);

        let total_rgba: usize = log
            .iter()
            .flat_map(|e| e.inline_images.iter())
            .map(|i| i.rgba.len())
            .sum();
        assert!(
            total_rgba <= MAX_CHAT_RGBA_BYTES_BUDGET,
            "expected total RGBA <= {MAX_CHAT_RGBA_BYTES_BUDGET}, got {total_rgba}"
        );
        // Oldest image must be compacted with a fresh id and preserved original dims.
        let oldest = &log[0].inline_images[0];
        assert!(oldest.width <= CHAT_COMPACT_THUMB_DIM && oldest.height <= CHAT_COMPACT_THUMB_DIM);
        assert_ne!(oldest.id, 1000);
        assert_eq!(oldest.orig_width, 768);
        assert_eq!(oldest.orig_height, 768);
        // Newest image must remain at full thumbnail resolution.
        let newest = &log.last().unwrap().inline_images[0];
        assert_eq!(newest.width, 384);
        assert_eq!(newest.height, 384);
        assert_eq!(newest.id, 1023);
    }

    #[test]
    fn rich_cache_enforces_entry_and_byte_budget() {
        let mut cache = RichParsedCache::new();
        for i in 0..48u64 {
            let entry = RichParsedCacheEntry {
                raw_len: 10,
                raw_sha256: [i as u8; 32],
                clean_text: format!("entry-{i}"),
                images: Vec::new(),
                links: Vec::new(),
                approx_bytes: 1024,
                last_used: 0,
            };
            cache.insert_entry(i, entry);
            assert!(cache.map.len() <= MAX_RICH_CACHE_ENTRIES);
            assert!(cache.total_bytes <= MAX_RICH_CACHE_BYTES);
        }
        assert_eq!(cache.map.len(), MAX_RICH_CACHE_ENTRIES);
        assert!(!cache.map.contains_key(&0), "oldest LRU entry must be evicted");
        assert!(cache.map.contains_key(&47), "newest entry must be kept");

        // Large entries exceeding byte budget must evict older entries cleanly.
        for i in 100..105u64 {
            let entry = RichParsedCacheEntry {
                raw_len: 10,
                raw_sha256: [i as u8; 32],
                clean_text: format!("big-{i}"),
                images: Vec::new(),
                links: Vec::new(),
                approx_bytes: 2 * 1024 * 1024,
                last_used: 0,
            };
            cache.insert_entry(i, entry);
            assert!(cache.total_bytes <= MAX_RICH_CACHE_BYTES);
        }
        assert_eq!(cache.map.len(), 2);
        cache.clear();
        assert!(cache.map.is_empty());
        assert_eq!(cache.total_bytes, 0);
    }

    #[test]
    fn effective_tx_config_respects_mumble_server_bandwidth_and_tcp_overhead() {
        let mut audio = AudioSettings {
            opus_bitrate_bps: 192_000,
            ..Default::default()
        };
        assert_eq!(effective_tx_config(&audio, None, false).bitrate_bps, 192_000);
        assert_eq!(effective_tx_config(&audio, Some(0), true).bitrate_bps, 192_000);
        assert_eq!(effective_tx_config(&audio, Some(128_000), false).bitrate_bps, 112_000);
        assert_eq!(effective_tx_config(&audio, Some(128_000), true).bitrate_bps, 108_000);
        assert_eq!(effective_tx_config(&audio, Some(72_000), false).bitrate_bps, 56_000);

        audio.opus_bitrate_bps = 320_000;
        assert_eq!(effective_tx_config(&audio, None, false).bitrate_bps, 320_000);
        audio.opus_bitrate_bps = 4_000;
        assert_eq!(effective_tx_config(&audio, None, false).bitrate_bps, 6_000);
    }

    #[test]
    fn preview_audio_and_voiceprint_commands_behave_cleanly() {
        let dir = std::env::temp_dir().join(format!(
            "rustle-vp-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        let _ = std::fs::create_dir_all(&dir);
        let mut engine = CoreEngine::start(dir.clone(), Arc::new(|| {}));

        // Seed a saved voiceprint profile + reference WAV via UpdateAudioSettings
        let ref_pcm = vec![0.1f32; mumble_dsp::TSE_ENROLL_SAMPLES];
        crate::config::save_voiceprint_ref_wav(&dir, &ref_pcm).unwrap();
        assert!(crate::config::voiceprint_ref_wav_path(&dir).is_file());
        let mut seeded = engine.config_copy().audio;
        seeded.vad_min_db = -40.0;
        seeded.set_voiceprint_mode(crate::config::ConfigVoiceprintMode::CausalTse);
        let inv_sqrt_dim = 1.0 / (mumble_dsp::VOICEPRINT_EMBED_DIM as f32).sqrt();
        seeded.speaker_profile = Some(crate::config::ConfigSpeakerVoiceprint {
            version: mumble_dsp::VOICEPRINT_PROFILE_VERSION,
            embedding: vec![inv_sqrt_dim; mumble_dsp::VOICEPRINT_EMBED_DIM],
            enroll_self_sim: 0.90,
            sample_frames: 400,
        });
        engine.update_audio_config(seeded.clone());
        thread::sleep(Duration::from_millis(80));
        assert!(engine.snapshot().audio_settings.speaker_profile.is_some());
        assert_eq!(
            engine.snapshot().audio_settings.effective_voiceprint_mode(),
            crate::config::ConfigVoiceprintMode::CausalTse
        );

        // PreviewAudioSettings must NOT write to config.toml or overwrite applied audio
        let mut preview = seeded.clone();
        preview.vad_min_db = -22.0;
        preview.mic_gain_db = 16.0;
        engine.send(CoreCommand::PreviewAudioSettings(preview));
        thread::sleep(Duration::from_millis(80));
        let reloaded = AppConfig::load_from_dir(&dir);
        assert!((reloaded.audio.vad_min_db - (-40.0)).abs() < 0.01);
        assert!(reloaded.audio.mic_gain_db.abs() < 0.01);
        assert!((engine.snapshot().audio_settings.vad_min_db - (-40.0)).abs() < 0.01);

        // Start & cancel enrollment toggles diagnostics flag cleanly
        engine.send(CoreCommand::StartVoiceprintEnroll);
        thread::sleep(Duration::from_millis(80));
        assert!(engine.diagnostics_snapshot().voiceprint_enrolling);
        engine.send(CoreCommand::CancelVoiceprintEnroll);
        thread::sleep(Duration::from_millis(80));
        assert!(!engine.diagnostics_snapshot().voiceprint_enrolling);

        // ReloadTseAssets runs cleanly without mutating config
        engine.send(CoreCommand::ReloadTseAssets);
        thread::sleep(Duration::from_millis(40));

        // ClearVoiceprint clears snapshot, disk config, mode, and reference WAV
        engine.send(CoreCommand::ClearVoiceprint);
        thread::sleep(Duration::from_millis(80));
        assert!(engine.snapshot().audio_settings.speaker_profile.is_none());
        assert!(!engine.snapshot().audio_settings.voiceprint_enabled);
        assert_eq!(
            engine.snapshot().audio_settings.effective_voiceprint_mode(),
            crate::config::ConfigVoiceprintMode::Off
        );
        assert!(!crate::config::voiceprint_ref_wav_path(&dir).exists());
        let reloaded2 = AppConfig::load_from_dir(&dir);
        assert!(reloaded2.audio.speaker_profile.is_none());
        assert!(!reloaded2.audio.voiceprint_enabled);
        assert_eq!(
            reloaded2.audio.effective_voiceprint_mode(),
            crate::config::ConfigVoiceprintMode::Off
        );

        engine.shutdown();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn formats_murmur_and_rfc3339_timestamps() {
        let expected = chrono::DateTime::parse_from_rfc3339("2026-12-25T13:30:00Z")
            .unwrap()
            .with_timezone(&chrono::Local)
            .format("%Y-%m-%d %H:%M")
            .to_string();
        assert_eq!(format_rfc3339_to_local("2026-12-25T13:30:00Z"), expected);
        assert_eq!(
            format_rfc3339_to_local("2026-12-25T13:30:00.000000"),
            expected
        );
        assert_eq!(format_rfc3339_to_local("20261225T133000"), expected);
        assert_eq!(format_rfc3339_to_local("2026-12-25 13:30:00"), expected);
        assert_eq!(format_rfc3339_to_local("not-a-timestamp"), "not-a-timestamp");
    }

    #[test]
    fn channel_presence_cue_only_fires_for_own_channel() {
        // 1. Server join into different channel -> None
        assert_eq!(
            channel_presence_cue_for_user_update(Some(1), Some(5), 2, 0, true, None),
            None
        );
        // 2. Server join directly into own channel -> Some(Join)
        assert_eq!(
            channel_presence_cue_for_user_update(Some(1), Some(5), 2, 5, true, None),
            Some(ChannelPresenceCue::Join)
        );
        // 3. Move into own channel -> Some(Join)
        assert_eq!(
            channel_presence_cue_for_user_update(Some(1), Some(5), 2, 5, false, Some(0)),
            Some(ChannelPresenceCue::Join)
        );
        // 4. Move out of own channel -> Some(Leave)
        assert_eq!(
            channel_presence_cue_for_user_update(Some(1), Some(5), 2, 0, false, Some(5)),
            Some(ChannelPresenceCue::Leave)
        );
        // 5. Move between two other channels -> None
        assert_eq!(
            channel_presence_cue_for_user_update(Some(1), Some(5), 2, 3, false, Some(0)),
            None
        );
        // 6. Disconnect from different channel -> None
        assert_eq!(
            channel_presence_cue_for_user_removed(Some(1), Some(5), 2, 0),
            None
        );
        // 7. Disconnect from own channel -> Some(Leave)
        assert_eq!(
            channel_presence_cue_for_user_removed(Some(1), Some(5), 2, 5),
            Some(ChannelPresenceCue::Leave)
        );
        // 8. Self join / move / remove -> None
        assert_eq!(
            channel_presence_cue_for_user_update(Some(1), Some(5), 1, 5, true, None),
            None
        );
        assert_eq!(
            channel_presence_cue_for_user_update(Some(1), Some(5), 1, 5, false, Some(0)),
            None
        );
        assert_eq!(
            channel_presence_cue_for_user_removed(Some(1), Some(5), 1, 5),
            None
        );
    }

    #[test]
    fn preview_audio_settings_persists_across_master_volume_updates() {
        use crate::config::ConfigDeepFilterStrength;

        let dir = std::env::temp_dir().join(format!(
            "rustle-preview-persist-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::create_dir_all(&dir);
        let mut engine = CoreEngine::start(dir.clone(), Arc::new(|| {}));

        let applied = engine.config_copy().audio;
        assert_eq!(applied.rx_denoise_strength, ConfigDeepFilterStrength::Off);
        assert!(engine.live_preview_audio_for_test().is_none());

        // Preview RX denoise without enabling mic preview or loopback test.
        let mut preview = applied.clone();
        preview.rx_denoise_strength = ConfigDeepFilterStrength::Strong30dB;
        engine.send(CoreCommand::PreviewAudioSettings(preview));
        thread::sleep(Duration::from_millis(80));

        let live = engine
            .live_preview_audio_for_test()
            .expect("preview should persist even without mic preview/loopback");
        assert_eq!(live.rx_denoise_strength, ConfigDeepFilterStrength::Strong30dB);
        assert_eq!(
            engine.snapshot().audio_settings.rx_denoise_strength,
            ConfigDeepFilterStrength::Off
        );

        // Live and queued master volume adjustments must keep previewed RX denoise intact.
        engine.set_master_volume_live(1.25);
        engine.send(CoreCommand::SetMasterVolume(1.25));
        thread::sleep(Duration::from_millis(80));

        let live_after_vol = engine
            .live_preview_audio_for_test()
            .expect("master volume update must not drop active preview");
        assert_eq!(
            live_after_vol.rx_denoise_strength,
            ConfigDeepFilterStrength::Strong30dB
        );
        assert!((live_after_vol.master_volume - 1.25).abs() < 1e-4);
        assert_eq!(
            AppConfig::load_from_dir(&dir).audio.rx_denoise_strength,
            ConfigDeepFilterStrength::Off
        );

        // Reverting preview back to applied audio clears active preview.
        let mut revert = applied;
        revert.master_volume = 1.25;
        engine.send(CoreCommand::PreviewAudioSettings(revert.clone()));
        thread::sleep(Duration::from_millis(80));
        assert!(engine.live_preview_audio_for_test().is_none());

        // UpdateAudioSettings also clears active preview and persists to disk.
        let mut preview2 = revert.clone();
        preview2.rx_denoise_strength = ConfigDeepFilterStrength::Max;
        engine.send(CoreCommand::PreviewAudioSettings(preview2.clone()));
        thread::sleep(Duration::from_millis(60));
        assert!(engine.live_preview_audio_for_test().is_some());

        engine.update_audio_config(preview2);
        thread::sleep(Duration::from_millis(80));
        assert!(engine.live_preview_audio_for_test().is_none());
        assert_eq!(
            AppConfig::load_from_dir(&dir).audio.rx_denoise_strength,
            ConfigDeepFilterStrength::Max
        );

        engine.shutdown();
        let _ = std::fs::remove_dir_all(&dir);
    }
}
