use std::collections::{BTreeMap, HashSet};

use mumble_dsp::{AudioDiagnosticsSnapshot, RxNoiseSuppressionMode, UserRxPrefs};

use crate::cert::{TofuDecision, TofuPrompt};
use crate::config::AudioSettings;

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

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChannelView {
    pub id: u32,
    pub parent: Option<u32>,
    pub name: String,
    pub position: i32,
    pub temporary: bool,
    pub user_count: usize,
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

#[derive(Debug, Clone, PartialEq)]
pub struct UiSnapshot {
    pub status: ConnectionStatus,
    pub own_session: Option<u32>,
    pub own_channel_id: Option<u32>,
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
}

impl Default for UiSnapshot {
    fn default() -> Self {
        Self {
            status: ConnectionStatus::Disconnected,
            own_session: None,
            own_channel_id: None,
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
    UpdateAudioSettings(AudioSettings),
    SetAudioPreview(bool),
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
