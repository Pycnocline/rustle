pub mod audio;
pub mod avatar;
pub mod cert;
pub mod config;
pub mod engine;
pub mod mem_trim;
pub mod model;
pub mod tts;

pub use avatar::{
    ChatImage, DecodedAvatar, ParsedMumbleUrl, RichBlock, RichBlockKind, decode_avatar_rgba,
    decode_chat_image, decode_chat_image_full_rgba, dib_to_bmp_bytes, encode_chat_image_html,
    encode_chat_images_html, extract_inline_chat_images, extract_rich_links,
    format_outgoing_text_html, parse_mumble_url, parse_rich_markdown_blocks,
    prepare_upload_avatar_png,
};
pub use cert::{
    ClientCertSummary, TofuDecision, TofuPrompt, TofuReason, inspect_client_identity,
    regenerate_client_identity,
};
pub use config::{
    AppConfig, AudioSettings, ConfigComfortAmbience, ConfigDeEsserMode, ConfigDeepFilterStrength,
    ConfigNsMode, ConfigOpusEnhanceMode, ConfigRxEqPreset, ConfigSpatialSeatMode,
    ConfigSpatialStrength, ConfigTransmitMode, ConfigTxNsLevel, ConfigTxRedundancyMode,
    ConfigUserNsOverride, ConfigUserSpatialSeat, NetworkSettings, PinnedCert, PttKeyBind,
    SavedServer, SavedUserPrefs, ShortcutsConfig, TtsSettings, UiLanguage, UiSettings, UiTheme,
    WhisperConfig, WhisperTargetMode,
};
pub use engine::{CoreEngine, UiNotifyCallback};
pub use mem_trim::{trim_process_memory, trim_process_memory_now};
pub use model::{
    AclGroupView, AclRuleView, AclView, AudioDeviceInfo, AudioDeviceList, BanView, ChannelView,
    ChatEntry, ChatMessageTarget, ChatTargetMode, ConnectionStatus, ContextActionScope,
    ContextActionView, CoreCommand, RegisteredUserView, RichLink, ServerInfoView, ServerPingView,
    TransportKind, TreeRow, UiSnapshot, UserStatsView, UserView, build_tree_rows,
    strip_chat_html_for_display, strip_html_basic,
};
pub use mumble_dsp::{
    AtomicAudioDiagnostics, AudioDiagnosticsSnapshot, AutoLevelConfig, ComfortAmbienceMode,
    CueKind, DEFAULT_PREROLL_MS, DeEsserMode, DeepFilterStrength, MAX_SPATIAL_ANGLE_DEG,
    MixerConfig, OpusDecoderConfig, OpusDecoderEnhanceMode, RxEqPreset, RxNoiseSuppressionMode,
    SpatialConfig, SpatialSeatMode, SpatialStrength, TransmitMode, TxNsLevel, TxRedundancyMode,
    UserRxNsOverride, UserRxPrefs, UserSpatialSeatOverride, opus_backend_label,
    opus_supports_neural_decoder,
};
