use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;

use mumble_dsp::{AudioDiagnosticsSnapshot, CueKind, RxNoiseSuppressionMode, UserRxPrefs};

use crate::avatar::{ChatImage, DecodedAvatar};
use crate::cert::{TofuDecision, TofuPrompt};
use crate::config::{AudioSettings, NetworkSettings, ShortcutsConfig, TtsSettings, WhisperConfig};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContextActionView {
    pub action: String,
    pub text: String,
    pub context: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContextActionScope {
    Server,
    Channel(u32),
    User(u32),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConnectionStatus {
    Disconnected,
    Connecting { host: String, port: u16 },
    Connected { host: String, port: u16, server_name: String },
    Error(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TransportKind {
    #[default]
    None,
    Udp,
    TcpTunnel,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ChatTargetMode {
    #[default]
    Channel,
    Tree,
    DirectUser,
    System,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RichLink {
    pub label: String,
    pub url: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ChannelView {
    pub id: u32,
    pub parent: Option<u32>,
    pub name: String,
    pub position: i32,
    pub temporary: bool,
    pub user_count: usize,
    pub description: Option<String>,
    pub description_html: Option<Arc<str>>,
    pub description_images: Vec<Arc<ChatImage>>,
    pub description_links: Vec<RichLink>,
    pub description_hash: Option<String>,
    pub is_listening: bool,
    pub listener_volume: f32,
    pub max_users: Option<u32>,
    pub links: Vec<u32>,
    pub permissions: Option<u32>,
    pub is_enter_restricted: bool,
    pub can_enter: bool,
}

impl Default for ChannelView {
    fn default() -> Self {
        Self {
            id: 0,
            parent: None,
            name: String::new(),
            position: 0,
            temporary: false,
            user_count: 0,
            description: None,
            description_html: None,
            description_images: Vec::new(),
            description_links: Vec::new(),
            description_hash: None,
            is_listening: false,
            listener_volume: 0.0,
            max_users: None,
            links: Vec::new(),
            permissions: None,
            is_enter_restricted: false,
            can_enter: true,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct UserView {
    pub session: u32,
    pub name: String,
    pub channel_id: u32,
    pub is_self: bool,
    pub self_mute: bool,
    pub self_deaf: bool,
    pub server_mute: bool,
    pub server_deaf: bool,
    pub suppressed: bool,
    pub server_priority: bool,
    pub recording: bool,
    pub cert_hash: Option<String>,
    pub user_id: Option<u32>,
    pub comment: Option<String>,
    pub comment_html: Option<Arc<str>>,
    pub comment_images: Vec<Arc<ChatImage>>,
    pub comment_links: Vec<RichLink>,
    pub local_comment: Option<String>,
    pub comment_hash: Option<String>,
    pub texture_hash: Option<String>,
    pub avatar: Option<Arc<DecodedAvatar>>,
    pub ignore_messages: bool,
    // Local audio / DSP state
    pub is_speaking: bool,
    pub is_whispering: bool,
    pub rms_db: f32,
    pub lufs_gain_db: f32,
    pub lufs_frozen: bool,
    pub in_comfort_window: bool,
    pub ns_active: bool,
    pub ns_suspended: bool,
    pub spatial_pan: f32,
    pub prefs: UserRxPrefs,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatEntry {
    pub timestamp: String,
    pub sender: String,
    pub sender_session: Option<u32>,
    pub is_self: bool,
    pub text: String,
    pub is_system: bool,
    pub target_mode: ChatTargetMode,
    pub target_label: String,
    pub inline_images: Vec<Arc<ChatImage>>,
    pub links: Vec<RichLink>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AudioDeviceInfo {
    pub id: String,
    pub name: String,
    pub is_default: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AudioDeviceList {
    pub inputs: Vec<AudioDeviceInfo>,
    pub outputs: Vec<AudioDeviceInfo>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ServerInfoView {
    pub version: Option<String>,
    pub release: Option<String>,
    pub os: Option<String>,
    pub host: String,
    pub port: u16,
    pub max_bandwidth_bps: Option<u32>,
    pub max_users: Option<u32>,
    pub allow_html: bool,
    pub max_message_length: Option<u32>,
    pub max_image_message_length: Option<u32>,
    pub recording_allowed: bool,
    pub welcome_text: Option<String>,
    pub welcome_images: Vec<Arc<ChatImage>>,
    pub welcome_links: Vec<RichLink>,
    pub cert_sha256: Option<String>,
    pub cert_sha1: Option<String>,
    pub cert_issuer: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct UserStatsView {
    pub session: u32,
    pub name: String,
    pub version: Option<String>,
    pub os: Option<String>,
    pub address: Option<String>,
    pub opus: bool,
    pub strong_certificate: bool,
    pub online_secs: u32,
    pub idle_secs: u32,
    pub bandwidth_bps: Option<u32>,
    pub udp_packets: u32,
    pub tcp_packets: u32,
    pub udp_ping_ms: Option<f32>,
    pub tcp_ping_ms: Option<f32>,
    pub from_client_good: u32,
    pub from_client_late: u32,
    pub from_client_lost: u32,
    pub from_client_resync: u32,
    pub from_server_good: u32,
    pub from_server_late: u32,
    pub from_server_lost: u32,
    pub from_server_resync: u32,
    pub cert_sha1_hex: Vec<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AclGroupView {
    pub name: String,
    pub inherited: bool,
    pub inherit: bool,
    pub inheritable: bool,
    pub add: Vec<u32>,
    pub remove: Vec<u32>,
    pub inherited_members: Vec<u32>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AclRuleView {
    pub apply_here: bool,
    pub apply_subs: bool,
    pub inherited: bool,
    pub user_id: Option<u32>,
    pub group: Option<String>,
    pub grant: u32,
    pub deny: u32,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AclView {
    pub channel_id: u32,
    pub channel_name: String,
    pub inherit_acls: bool,
    pub groups: Vec<AclGroupView>,
    pub acls: Vec<AclRuleView>,
}

/// Normalizes a user-entered ACL group name for Mumble's wire protocol by stripping a single
/// leading `@` (e.g. `"@all"` -> `"all"`, `"@~in"` -> `"~in"`, `"admin"` -> `"admin"`).
pub fn normalize_acl_group_target(raw: &str) -> String {
    let trimmed = raw.trim();
    trimmed.strip_prefix('@').unwrap_or(trimmed).trim().to_owned()
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BanView {
    pub address: String,
    pub mask: u32,
    pub name: String,
    pub hash: String,
    pub reason: String,
    pub start: String,
    pub raw_start: String,
    pub duration: u32,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RegisteredUserView {
    pub user_id: u32,
    pub name: String,
    pub last_seen: String,
    pub last_channel: Option<u32>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ServerPingView {
    pub key: String,
    pub online: bool,
    pub rtt_ms: Option<u32>,
    pub users: Option<u32>,
    pub max_users: Option<u32>,
    pub version: Option<String>,
    pub error: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct UiSnapshot {
    pub status: ConnectionStatus,
    pub own_session: Option<u32>,
    pub own_channel_id: Option<u32>,
    pub root_permissions: Option<u32>,
    pub self_mute: bool,
    pub self_deaf: bool,
    pub transport: TransportKind,
    pub udp_rtt_ms: Option<u32>,
    pub packet_loss_pct: f32,
    pub channels: BTreeMap<u32, ChannelView>,
    pub users: BTreeMap<u32, UserView>,
    pub chat_log: Vec<ChatEntry>,
    pub chat_seq: u64,
    pub diagnostics: AudioDiagnosticsSnapshot,
    pub pending_tofu: Option<TofuPrompt>,
    pub audio_settings: AudioSettings,
    pub devices: AudioDeviceList,
    pub server_info: Option<ServerInfoView>,
    pub user_stats: Option<UserStatsView>,
    pub active_acl: Option<AclView>,
    pub acl_seq: u64,
    pub acl_error: Option<(u32, String)>,
    pub acl_user_names: BTreeMap<u32, String>,
    pub ban_list: Vec<BanView>,
    pub ban_list_seq: u64,
    pub ban_list_loaded: bool,
    pub ban_list_loading: bool,
    pub ban_list_error: Option<String>,
    pub registered_users: Vec<RegisteredUserView>,
    pub registered_users_seq: u64,
    pub registered_users_loaded: bool,
    pub registered_users_loading: bool,
    pub registered_users_error: Option<String>,
    pub server_pings: BTreeMap<String, ServerPingView>,
    pub context_actions: Vec<ContextActionView>,
    pub own_avatar: Option<Arc<DecodedAvatar>>,
    pub own_avatar_bytes_len: usize,
    pub recording_active: bool,
    pub recording_path: Option<String>,
    pub loopback_test_active: bool,
    pub whisper_active: bool,
    pub access_tokens: Vec<String>,
}

impl Default for UiSnapshot {
    fn default() -> Self {
        Self {
            status: ConnectionStatus::Disconnected,
            own_session: None,
            own_channel_id: None,
            root_permissions: None,
            self_mute: false,
            self_deaf: false,
            transport: TransportKind::None,
            udp_rtt_ms: None,
            packet_loss_pct: 0.0,
            channels: BTreeMap::new(),
            users: BTreeMap::new(),
            chat_log: Vec::new(),
            chat_seq: 0,
            diagnostics: AudioDiagnosticsSnapshot::default(),
            pending_tofu: None,
            audio_settings: AudioSettings::default(),
            devices: AudioDeviceList::default(),
            server_info: None,
            user_stats: None,
            active_acl: None,
            acl_seq: 0,
            acl_error: None,
            acl_user_names: BTreeMap::new(),
            ban_list: Vec::new(),
            ban_list_seq: 0,
            ban_list_loaded: false,
            ban_list_loading: false,
            ban_list_error: None,
            registered_users: Vec::new(),
            registered_users_seq: 0,
            registered_users_loaded: false,
            registered_users_loading: false,
            registered_users_error: None,
            server_pings: BTreeMap::new(),
            context_actions: Vec::new(),
            own_avatar: None,
            own_avatar_bytes_len: 0,
            recording_active: false,
            recording_path: None,
            loopback_test_active: false,
            whisper_active: false,
            access_tokens: Vec::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub enum TreeRow {
    Channel {
        id: u32,
        depth: usize,
        has_children: bool,
        collapsed: bool,
    },
    User {
        session: u32,
        depth: usize,
    },
}

/// Flattens the channel + user tree in classic Mumble order (users first inside each channel or
/// channels/users cleanly sorted by position/name).
pub fn build_tree_rows(snapshot: &UiSnapshot, collapsed: &HashSet<u32>) -> Vec<TreeRow> {
    let mut rows = Vec::with_capacity(snapshot.channels.len() + snapshot.users.len());
    if snapshot.channels.is_empty() {
        return rows;
    }

    let mut children_by_parent: std::collections::HashMap<Option<u32>, Vec<&ChannelView>> =
        std::collections::HashMap::with_capacity(snapshot.channels.len());
    let mut users_by_channel: std::collections::HashMap<u32, Vec<&UserView>> =
        std::collections::HashMap::with_capacity(snapshot.channels.len());
    let mut roots = Vec::new();
    for ch in snapshot.channels.values() {
        if ch.parent.is_none_or(|pid| !snapshot.channels.contains_key(&pid)) {
            roots.push(ch);
        } else if ch.parent != Some(ch.id) {
            children_by_parent.entry(ch.parent).or_default().push(ch);
        }
    }
    for u in snapshot.users.values() {
        users_by_channel.entry(u.channel_id).or_default().push(u);
    }
    roots.sort_by(|a, b| a.position.cmp(&b.position).then_with(|| a.name.cmp(&b.name)));
    for list in children_by_parent.values_mut() {
        list.sort_by(|a, b| a.position.cmp(&b.position).then_with(|| a.name.cmp(&b.name)));
    }
    for list in users_by_channel.values_mut() {
        list.sort_by_key(|a| a.name.to_lowercase());
    }

    let mut visited = HashSet::with_capacity(snapshot.channels.len());
    for root in roots {
        append_channel_rows(
            &children_by_parent,
            &users_by_channel,
            collapsed,
            root.id,
            0,
            &mut visited,
            &mut rows,
        );
    }
    rows
}

fn append_channel_rows(
    children_by_parent: &std::collections::HashMap<Option<u32>, Vec<&ChannelView>>,
    users_by_channel: &std::collections::HashMap<u32, Vec<&UserView>>,
    collapsed: &HashSet<u32>,
    channel_id: u32,
    depth: usize,
    visited: &mut HashSet<u32>,
    out: &mut Vec<TreeRow>,
) {
    if !visited.insert(channel_id) {
        return;
    }
    let child_channels = children_by_parent
        .get(&Some(channel_id))
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let users_here = users_by_channel
        .get(&channel_id)
        .map(Vec::as_slice)
        .unwrap_or(&[]);

    let has_children = !child_channels.is_empty() || !users_here.is_empty();
    let is_collapsed = collapsed.contains(&channel_id);

    out.push(TreeRow::Channel {
        id: channel_id,
        depth,
        has_children,
        collapsed: is_collapsed,
    });

    if is_collapsed {
        return;
    }

    for user in users_here {
        out.push(TreeRow::User {
            session: user.session,
            depth: depth + 1,
        });
    }
    for sub in child_channels {
        append_channel_rows(
            children_by_parent,
            users_by_channel,
            collapsed,
            sub.id,
            depth + 1,
            visited,
            out,
        );
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatMessageTarget {
    Channel(Option<u32>),
    Tree(u32),
    DirectUser(u32),
}

#[derive(Debug, Clone)]
pub enum CoreCommand {
    Connect {
        host: String,
        port: u16,
        username: String,
        password: Option<String>,
        tokens: Vec<String>,
        initial_channel: Vec<String>,
    },
    Disconnect,
    JoinChannel(u32),
    SendText {
        channel_id: Option<u32>,
        message: String,
    },
    SendTreeText {
        channel_id: u32,
        message: String,
    },
    SendDirectText {
        session: u32,
        message: String,
    },
    SendRichMessage {
        target: ChatMessageTarget,
        text: String,
        images: Vec<Vec<u8>>,
    },
    SetSelfMute(bool),
    SetSelfDeaf(bool),
    ToggleSelfMute,
    ToggleSelfDeaf,
    SetMasterVolume(f32),
    SetUserVolume {
        session: u32,
        volume: f32,
    },
    SetUserVolumeLive {
        session: u32,
        volume: f32,
    },
    UpdateUserPrefs {
        session: u32,
        prefs: UserRxPrefs,
        ignore_messages: bool,
    },
    SetUserLocalMute {
        session: u32,
        muted: bool,
    },
    SetUserLocalPriority {
        session: u32,
        priority: bool,
    },
    SetUserNsMode {
        session: u32,
        mode: RxNoiseSuppressionMode,
    },
    SetUserGatedLufs {
        session: u32,
        enabled: bool,
    },
    SetUserIgnoreMessages {
        session: u32,
        ignored: bool,
    },
    ResetUserLufs {
        session: u32,
    },
    RequestUserStats {
        session: u32,
        stats_only: bool,
    },
    RequestBlobs {
        texture_sessions: Vec<u32>,
        comment_sessions: Vec<u32>,
        channel_descriptions: Vec<u32>,
    },
    SetOwnComment(String),
    SetOwnAvatar(Option<Vec<u8>>),
    SetLocalUserComment {
        key: String,
        comment: String,
    },
    MarkCommentSeen {
        key: String,
        signature: String,
    },
    RegisterSelf,
    RegisterUser(u32),
    ResetUserComment(u32),
    RemoveUserAvatar(u32),
    AdminSetUserState {
        session: u32,
        mute: Option<bool>,
        deaf: Option<bool>,
        suppress: Option<bool>,
        priority_speaker: Option<bool>,
    },
    MoveUser {
        session: u32,
        channel_id: u32,
    },
    KickBanUser {
        session: u32,
        reason: Option<String>,
        ban: bool,
    },
    ListenChannel {
        channel_id: u32,
        listen: bool,
    },
    SetListenerVolume {
        channel_id: u32,
        volume: f32,
    },
    CreateChannel {
        parent: u32,
        name: String,
        description: String,
        temporary: bool,
        position: i32,
        max_users: u32,
    },
    EditChannel {
        channel_id: u32,
        parent: Option<u32>,
        name: Option<String>,
        description: Option<String>,
        position: Option<i32>,
        max_users: Option<u32>,
        add_links: Vec<u32>,
        remove_links: Vec<u32>,
    },
    RemoveChannel(u32),
    QueryPermissions(u32),
    QueryAcl(u32),
    SendAcl(AclView),
    QueryBanList,
    SendBanList(Vec<BanView>),
    QueryUserList,
    ChangeRegisteredUser {
        user_id: u32,
        name: Option<String>,
    },
    SetAccessTokens(Vec<String>),
    TriggerContextAction {
        action: String,
        target: ContextActionScope,
    },
    ClearChatLog,
    UpdateAudioSettings(AudioSettings),
    /// Live DSP preview while Settings modal is open (never writes config.toml or restarts devices).
    PreviewAudioSettings(AudioSettings),
    StartVoiceprintEnroll,
    CancelVoiceprintEnroll,
    ClearVoiceprint,
    ReloadTseAssets,
    UpdateShortcutsConfig(ShortcutsConfig),
    UpdateWhisperConfig(WhisperConfig),
    UpdateNetworkConfig(NetworkSettings),
    UpdateTtsSettings(TtsSettings),
    SetAudioPreview(bool),
    SetLoopbackTest(bool),
    StartRecording,
    StopRecording,
    ToggleRecording,
    PlayCue(CueKind),
    PreviewCue {
        kind: CueKind,
        custom_path: Option<String>,
        volume: f32,
    },
    PreviewTts {
        text: String,
        volume: u8,
        rate: i8,
    },
    PingServers(Vec<(String, u16)>),
    DeleteKnownCert(String),
    ClearKnownCerts,
    RefreshDevices,
    RespondTofu {
        prompt_id: u64,
        decision: TofuDecision,
    },
    Shutdown,
}

fn extract_attr(tag: &str, attr_name: &str) -> Option<String> {
    let lower = tag.to_ascii_lowercase();
    let needle = attr_name.to_ascii_lowercase();
    let mut search_from = 0usize;
    let found_eq = loop {
        let rel = lower[search_from..].find(&needle)?;
        let pos = search_from + rel;
        let boundary_ok = pos == 0 || lower[..pos].ends_with(char::is_whitespace);
        let after = tag[pos + needle.len()..].trim_start();
        if boundary_ok && let Some(rest) = after.strip_prefix('=') {
            break rest.trim_start();
        }
        search_from = pos + needle.len();
    };
    let url = if let Some(rest) = found_eq.strip_prefix('"') {
        rest.split('"').next()?
    } else if let Some(rest) = found_eq.strip_prefix('\'') {
        rest.split('\'').next()?
    } else {
        found_eq.split(|c: char| c.is_whitespace() || c == '/').next()?
    };
    Some(url.trim().to_owned())
}

fn is_http_or_mumble_url(url: &str) -> bool {
    let lc = url.to_ascii_lowercase();
    lc.starts_with("http://") || lc.starts_with("https://") || lc.starts_with("mumble://")
}

fn is_http_url(url: &str) -> bool {
    let lc = url.to_ascii_lowercase();
    lc.starts_with("http://") || lc.starts_with("https://")
}

pub(crate) fn decode_html_entities(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        let after = &rest[amp + 1..];
        if let Some(semi) = after.find(';').filter(|&i| i > 0 && i <= 12) {
            let entity = &after[..semi];
            let decoded: Option<char> = match entity {
                "amp" => Some('&'),
                "lt" => Some('<'),
                "gt" => Some('>'),
                "quot" => Some('"'),
                "apos" => Some('\''),
                "nbsp" => Some(' '),
                _ if entity.starts_with("#x") || entity.starts_with("#X") => {
                    u32::from_str_radix(&entity[2..], 16)
                        .ok()
                        .and_then(char::from_u32)
                }
                _ if entity.starts_with('#') => entity[1..]
                    .parse::<u32>()
                    .ok()
                    .and_then(char::from_u32),
                _ => None,
            };
            if let Some(ch) = decoded {
                out.push(ch);
                rest = &after[semi + 1..];
                continue;
            }
        }
        out.push('&');
        rest = after;
    }
    out.push_str(rest);
    out
}

fn find_tag_end(rest: &str) -> Option<usize> {
    let first = rest.as_bytes().first().copied()?;
    if !(first.is_ascii_alphabetic() || first == b'/' || first == b'!') {
        return None;
    }
    let mut quote: Option<u8> = None;
    for (idx, b) in rest.bytes().enumerate() {
        match quote {
            Some(q) => {
                if b == q {
                    quote = None;
                }
            }
            None => match b {
                b'"' | b'\'' => quote = Some(b),
                b'<' => return None,
                b'>' => return Some(idx),
                _ => {}
            },
        }
    }
    None
}

fn tag_name_matches(t: &str, name: &str) -> bool {
    t == name
        || t.strip_prefix(name)
            .is_some_and(|rest| rest.starts_with(char::is_whitespace) || rest.starts_with('/'))
}

/// Converts Mumble HTML messages into readable plain text, preserving clickable HTTP(S)/mumble URLs,
/// external media links, and HTML entities, while optionally omitting redundant `[Image]` tags when
/// inline data-URI images are rendered separately in the UI.
pub fn strip_chat_html_for_display(input: &str, suppress_data_img_placeholder: bool) -> String {
    let mut out = String::with_capacity(input.len());
    let mut text_buf = String::new();
    let mut active_href: Option<(usize, String)> = None;
    let mut skip_block: Option<&'static str> = None;

    let flush_text = |text_buf: &mut String, out: &mut String| {
        if !text_buf.is_empty() {
            out.push_str(&decode_html_entities(text_buf));
            text_buf.clear();
        }
    };

    let mut i = 0usize;
    while i < input.len() {
        if let Some(rel_lt) = input[i..].find('<') {
            if skip_block.is_none() && rel_lt > 0 {
                text_buf.push_str(&input[i..i + rel_lt]);
            }
            let lt_idx = i + rel_lt;
            let after_lt = &input[lt_idx + 1..];
            if let Some(end_rel) = find_tag_end(after_lt) {
                let tag_raw = &after_lt[..end_rel];
                let t = tag_raw.trim().to_ascii_lowercase();
                i = lt_idx + 1 + end_rel + 1;

                if let Some(end_tag) = skip_block {
                    if tag_name_matches(&t, end_tag) {
                        skip_block = None;
                    }
                    continue;
                }

                if tag_name_matches(&t, "style") && !t.ends_with('/') {
                    flush_text(&mut text_buf, &mut out);
                    skip_block = Some("/style");
                } else if tag_name_matches(&t, "script") && !t.ends_with('/') {
                    flush_text(&mut text_buf, &mut out);
                    skip_block = Some("/script");
                } else if tag_name_matches(&t, "img") {
                    flush_text(&mut text_buf, &mut out);
                    let src = extract_attr(tag_raw, "src").map(|s| decode_html_entities(&s));
                    match src {
                        Some(url) if is_http_url(&url) => {
                            if !out.is_empty() && !out.ends_with(char::is_whitespace) {
                                out.push(' ');
                            }
                            out.push_str("[Image] (");
                            out.push_str(&url);
                            out.push(')');
                        }
                        _ => {
                            if !suppress_data_img_placeholder {
                                out.push_str("[Image]");
                            }
                        }
                    }
                } else if tag_name_matches(&t, "video")
                    || tag_name_matches(&t, "audio")
                    || tag_name_matches(&t, "source")
                {
                    flush_text(&mut text_buf, &mut out);
                    if let Some(src) = extract_attr(tag_raw, "src").map(|s| decode_html_entities(&s))
                        && is_http_url(&src)
                    {
                        if !out.is_empty() && !out.ends_with(char::is_whitespace) {
                            out.push(' ');
                        }
                        out.push_str("[Media] (");
                        out.push_str(&src);
                        out.push(')');
                    }
                } else if tag_name_matches(&t, "a") {
                    flush_text(&mut text_buf, &mut out);
                    active_href = extract_attr(tag_raw, "href")
                        .map(|u| decode_html_entities(&u))
                        .filter(|u| is_http_or_mumble_url(u))
                        .map(|url| (out.len(), url));
                } else if tag_name_matches(&t, "/a") {
                    flush_text(&mut text_buf, &mut out);
                    if let Some((start_idx, url)) = active_href.take() {
                        let text_slice = &out[start_idx..];
                        if !text_slice.contains(&url) {
                            out.push_str(" (");
                            out.push_str(&url);
                            out.push(')');
                        }
                    }
                } else if tag_name_matches(&t, "br")
                    || tag_name_matches(&t, "/p")
                    || tag_name_matches(&t, "/div")
                    || tag_name_matches(&t, "/li")
                {
                    flush_text(&mut text_buf, &mut out);
                    if !out.ends_with('\n') && !out.is_empty() {
                        out.push('\n');
                    }
                }
            } else {
                if skip_block.is_none() {
                    text_buf.push('<');
                }
                i = lt_idx + 1;
            }
        } else {
            if skip_block.is_none() {
                text_buf.push_str(&input[i..]);
            }
            break;
        }
    }

    flush_text(&mut text_buf, &mut out);
    out.trim().to_owned()
}

/// Converts simple Mumble HTML messages into readable plain text for the minimalist chat log.
pub fn strip_html_basic(input: &str) -> String {
    strip_chat_html_for_display(input, false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tree_rows_respect_hierarchy_and_collapse() {
        let mut snap = UiSnapshot::default();
        snap.channels.insert(
            0,
            ChannelView {
                id: 0,
                parent: None,
                name: "Root".into(),
                position: 0,
                temporary: false,
                user_count: 1,
                ..Default::default()
            },
        );
        snap.channels.insert(
            1,
            ChannelView {
                id: 1,
                parent: Some(0),
                name: "Lobby".into(),
                position: 0,
                temporary: false,
                user_count: 1,
                ..Default::default()
            },
        );
        snap.users.insert(
            10,
            UserView {
                session: 10,
                name: "Alice".into(),
                channel_id: 1,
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

        let collapsed = HashSet::new();
        let rows = build_tree_rows(&snap, &collapsed);
        assert_eq!(rows.len(), 3);
        assert!(matches!(rows[0], TreeRow::Channel { id: 0, depth: 0, .. }));
        assert!(matches!(rows[1], TreeRow::Channel { id: 1, depth: 1, .. }));
        assert!(matches!(rows[2], TreeRow::User { session: 10, depth: 2 }));

        let mut collapsed_root = HashSet::new();
        collapsed_root.insert(0);
        assert_eq!(build_tree_rows(&snap, &collapsed_root).len(), 1);
    }

    #[test]
    fn strips_basic_mumble_html() {
        assert_eq!(
            strip_html_basic("<p>Hello &amp; <b>world</b><br/>Line 2</p>"),
            "Hello & world\nLine 2"
        );
        assert_eq!(
            strip_html_basic("Look: <img src=\"data:image/png;base64,AAA\"/> and <a href=\"https://mumble.info\">site</a>"),
            "Look: [Image] and site (https://mumble.info)"
        );
        assert_eq!(
            strip_html_basic("<a href=\"mumble://voice.example.org/Lobby\">mumble://voice.example.org/Lobby</a>"),
            "mumble://voice.example.org/Lobby"
        );
        assert_eq!(
            strip_html_basic("Emoji &#128512; &#x1F680; &apos;ok&apos; <img src=\"https://cdn.example.com/pic.png\"/> <video src=\"https://cdn.example.com/clip.mp4\"></video>"),
            "Emoji 😀 🚀 'ok' [Image] (https://cdn.example.com/pic.png) [Media] (https://cdn.example.com/clip.mp4)"
        );
        assert_eq!(
            strip_chat_html_for_display("<img src=\"data:image/png;base64,AAA\"/>", true),
            ""
        );
        assert_eq!(
            strip_chat_html_for_display("<p>Caption</p><img src=\"data:image/png;base64,AAA\"/>", true),
            "Caption"
        );
        assert_eq!(
            strip_html_basic("I <3 Rust and a < b"),
            "I <3 Rust and a < b"
        );
        assert_eq!(
            strip_html_basic("<style type=\"text/css\">body { color: red; }</style><p>Hello</p>"),
            "Hello"
        );
        assert_eq!(
            strip_html_basic("<a href=\"https://example.com/?a=1&amp;b=2\">https://example.com/?a=1&amp;b=2</a>"),
            "https://example.com/?a=1&b=2"
        );
        assert_eq!(
            strip_html_basic("<a href=\"https://example.com/?a=1&amp;amp;b=2\">click</a>"),
            "click (https://example.com/?a=1&amp;b=2)"
        );
    }
}
