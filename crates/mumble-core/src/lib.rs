pub mod audio;
pub mod avatar;
pub mod cert;
pub mod config;
pub mod engine;
pub mod mem_trim;
pub mod model;
pub mod tts;
pub mod zip_extract;

pub use avatar::{
    ChatImage, DecodedAvatar, ExtractedRichImage, ParsedMumbleUrl, RichBlock, RichBlockKind,
    build_mumble_url, decode_avatar_rgba, decode_chat_image, decode_chat_image_full_rgba,
    dib_to_bmp_bytes, encode_chat_image_html, encode_chat_images_html,
    encode_embedded_image_data_uri, expand_rich_editor_images, extract_inline_chat_images,
    extract_rich_editor_images, extract_rich_links, format_outgoing_text_html,
    html_has_complex_markup, html_has_complex_markup_for_editor, html_to_rich_markdown,
    parse_mumble_url, parse_rich_markdown_blocks, prepare_upload_avatar_bytes,
    prepare_upload_avatar_png, rich_markdown_to_mumble_html, strip_rich_editor_image_refs,
};
pub use cert::{
    ClientCertSummary, TofuDecision, TofuPrompt, TofuReason, export_client_identity_pem,
    import_client_identity_pem, inspect_client_identity, regenerate_client_identity, sha256_hex,
};
pub use config::{
    AppConfig, AudioSettings, ConfigComfortAmbience, ConfigDeEsserMode, ConfigDeepFilterStrength,
    ConfigNsMode, ConfigOpusEnhanceMode, ConfigRxEqPreset, ConfigSpatialSeatMode,
    ConfigSpatialStrength, ConfigSpeakerVoiceprint, ConfigTransmitMode, ConfigTseDevice,
    ConfigTxNsLevel, ConfigTxRedundancyMode, ConfigUserNsOverride, ConfigUserSpatialSeat,
    ConfigVoiceprintMode, MAX_RECONNECT_BACKOFF_SECS, MUMBLE_TCP_OVERHEAD_20MS_BPS,
    MUMBLE_UDP_OVERHEAD_20MS_BPS, NetworkSettings, PORTABLE_DATA_DIR_NAME, PORTABLE_MARKER_FILE,
    PinnedCert, PttKeyBind, ResolvedDataDir, SavedServer, SavedUserPrefs, ShortcutsConfig,
    TtsSettings, UiLanguage, UiSettings, UiTheme, VOICEPRINT_CALIB_VERSION, WhisperConfig,
    WhisperTargetMode, check_dir_writable, clear_voiceprint_ref_wav,
    compute_reconnect_backoff_secs, has_voxlock_model_pair, load_voiceprint_ref_wav,
    mumble_bitrate_bounds, resolve_app_data_dir, resolve_data_dir_for_exe,
    sanitize_tse_chunk_frames, save_voiceprint_ref_wav, switch_portable_mode, tse_dir,
    tse_runtime_dir, tse_runtime_lib_path, tse_voxlock_model_dir, voiceprint_ref_wav_path,
};
pub use engine::{CoreEngine, UiNotifyCallback};
pub use mem_trim::{trim_process_memory, trim_process_memory_now};
pub use model::{
    AclGroupView, AclRuleView, AclView, AudioDeviceInfo, AudioDeviceList, BanView, ChannelView,
    ChatEntry, ChatMessageTarget, ChatTargetMode, ConnectionStatus, ContextActionScope,
    ContextActionView, CoreCommand, RegisteredUserView, RichLink, ServerInfoView, ServerPingView,
    TransportKind, TreeRow, UiSnapshot, UserStatsView, UserView, build_tree_rows,
    normalize_acl_group_target, strip_chat_html_for_display, strip_html_basic,
};
pub use zip_extract::extract_zip_entry;
pub use mumble_dsp::{
    AtomicAudioDiagnostics, AudioDiagnosticsSnapshot, AutoLevelConfig, ComfortAmbienceMode,
    CueKind, DEFAULT_PREROLL_MS, DEFAULT_VOICEPRINT_THRESHOLD, DeEsserMode, DeepFilterStrength,
    MAX_SPATIAL_ANGLE_DEG, MUMBLE_20MS_MAX_BITRATE_BPS, MixerConfig, OPUS_MAX_BITRATE_BPS,
    OPUS_MIN_BITRATE_BPS, OpusDecoderConfig, OpusDecoderEnhanceMode, RxEqPreset,
    RxNoiseSuppressionMode, SpatialConfig, SpatialSeatMode, SpatialStrength, SpeakerVoiceprint,
    TSE_DEFAULT_CHUNK_FRAMES, TSE_ENROLL_SAMPLES, TSE_SAMPLE_RATE, TransmitMode, TseBackendStatus,
    TseDevicePreference, TxNsLevel, TxRedundancyMode, UserRxNsOverride, UserRxPrefs,
    UserSpatialSeatOverride, VOICEPRINT_EMBED_DIM, VOICEPRINT_ENROLL_TARGET_FRAMES,
    VOICEPRINT_MAX_THRESHOLD, VOICEPRINT_MIN_THRESHOLD, VOICEPRINT_PROFILE_VERSION, VadGateReason,
    VoiceprintMode, effective_onset_threshold, opus_backend_label, opus_supports_neural_decoder,
};
