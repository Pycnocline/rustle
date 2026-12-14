use std::collections::{BTreeMap, HashSet};

use mumble_dsp::{AudioDiagnosticsSnapshot, CueKind, RxNoiseSuppressionMode, UserRxPrefs};

use crate::cert::{TofuDecision, TofuPrompt};
use crate::config::{AudioSettings, NetworkSettings, ShortcutsConfig, WhisperConfig};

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

#[derive(Debug, Clone, Default, PartialEq)]
pub struct ChannelView {
    pub id: u32,
    pub parent: Option<u32>,
    pub name: String,
    pub position: i32,
    pub temporary: bool,
    pub user_count: usize,
    pub description: Option<String>,
    pub is_listening: bool,
    pub listener_volume: f32,
    pub max_users: Option<u32>,
    pub links: Vec<u32>,
    pub permissions: Option<u32>,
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
    pub local_comment: Option<String>,
    pub comment_hash: Option<String>,
    // Local audio / DSP state
    pub is_speaking: bool,
    pub rms_db: f32,
    pub lufs_gain_db: f32,
    pub lufs_frozen: bool,
    pub ns_suspended: bool,
    pub prefs: UserRxPrefs,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatEntry {
    pub timestamp: String,
    pub sender: String,
    pub text: String,
    pub is_system: bool,
    pub target_mode: ChatTargetMode,
    pub target_label: String,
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
    pub recording_allowed: bool,
    pub welcome_text: Option<String>,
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

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BanView {
    pub address: String,
    pub mask: u32,
    pub name: String,
    pub hash: String,
    pub reason: String,
    pub start: String,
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
    pub diagnostics: AudioDiagnosticsSnapshot,
    pub pending_tofu: Option<TofuPrompt>,
    pub audio_settings: AudioSettings,
    pub devices: AudioDeviceList,
    pub server_info: Option<ServerInfoView>,
    pub user_stats: Option<UserStatsView>,
    pub active_acl: Option<AclView>,
    pub ban_list: Vec<BanView>,
    pub registered_users: Vec<RegisteredUserView>,
    pub server_pings: BTreeMap<String, ServerPingView>,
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
            diagnostics: AudioDiagnosticsSnapshot::default(),
            pending_tofu: None,
            audio_settings: AudioSettings::default(),
            devices: AudioDeviceList::default(),
            server_info: None,
            user_stats: None,
            active_acl: None,
            ban_list: Vec::new(),
            registered_users: Vec::new(),
            server_pings: BTreeMap::new(),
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

    // Find roots (channels whose parent is None or missing)
    let mut roots: Vec<&ChannelView> = snapshot
        .channels
        .values()
        .filter(|c| c.parent.is_none_or(|pid| !snapshot.channels.contains_key(&pid)))
        .collect();
    roots.sort_by(|a, b| a.position.cmp(&b.position).then_with(|| a.name.cmp(&b.name)));

    for root in roots {
        append_channel_rows(snapshot, collapsed, root.id, 0, &mut rows);
    }
    rows
}

fn append_channel_rows(
    snapshot: &UiSnapshot,
    collapsed: &HashSet<u32>,
    channel_id: u32,
    depth: usize,
    out: &mut Vec<TreeRow>,
) {
    let mut child_channels: Vec<&ChannelView> = snapshot
        .channels
        .values()
        .filter(|c| c.parent == Some(channel_id) && c.id != channel_id)
        .collect();
    child_channels.sort_by(|a, b| a.position.cmp(&b.position).then_with(|| a.name.cmp(&b.name)));

    let mut users_here: Vec<&UserView> = snapshot
        .users
        .values()
        .filter(|u| u.channel_id == channel_id)
        .collect();
    users_here.sort_by_key(|a| a.name.to_lowercase());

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
        append_channel_rows(snapshot, collapsed, sub.id, depth + 1, out);
    }
}

#[derive(Debug, Clone)]
pub enum CoreCommand {
    Connect {
        host: String,
        port: u16,
        username: String,
        password: Option<String>,
        tokens: Vec<String>,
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
    SetSelfMute(bool),
    SetSelfDeaf(bool),
    SetUserVolume {
        session: u32,
        volume: f32,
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
    ResetUserLufs {
        session: u32,
    },
    RequestUserStats {
        session: u32,
        stats_only: bool,
    },
    RequestBlobs {
        comment_sessions: Vec<u32>,
        channel_descriptions: Vec<u32>,
    },
    SetOwnComment(String),
    SetLocalUserComment {
        key: String,
        comment: String,
    },
    RegisterSelf,
    RegisterUser(u32),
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
    UpdateAudioSettings(AudioSettings),
    UpdateShortcutsConfig(ShortcutsConfig),
    UpdateWhisperConfig(WhisperConfig),
    UpdateNetworkConfig(NetworkSettings),
    SetAudioPreview(bool),
    SetLoopbackTest(bool),
    StartRecording,
    StopRecording,
    PlayCue(CueKind),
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

/// Converts simple Mumble HTML messages into readable plain text for the minimalist chat log.
pub fn strip_html_basic(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut in_tag = false;
    let mut tag_buf = String::new();

    for ch in input.chars() {
        match ch {
            '<' => {
                in_tag = true;
                tag_buf.clear();
            }
            '>' if in_tag => {
                in_tag = false;
                let t = tag_buf.trim().to_ascii_lowercase();
                if (t == "br" || t == "br/" || t == "br /" || t == "/p" || t == "/div" || t == "/li")
                    && !out.ends_with('\n') && !out.is_empty() {
                        out.push('\n');
                    }
            }
            _ if in_tag => tag_buf.push(ch),
            _ => out.push(ch),
        }
    }

    out.replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&nbsp;", " ")
        .trim()
        .to_owned()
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
                local_comment: None,
                comment_hash: None,
                is_speaking: false,
                rms_db: -96.0,
                lufs_gain_db: 0.0,
                lufs_frozen: true,
                ns_suspended: true,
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
    }
}
