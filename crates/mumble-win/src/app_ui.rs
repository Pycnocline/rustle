use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use mumble_core::cert::{
    export_client_identity_pem, import_client_identity_pem, regenerate_client_identity,
};
use mumble_core::{
    AclView, AppConfig, AudioDiagnosticsSnapshot, AudioSettings, BanView, ChannelView, ChatEntry,
    ChatImage, ChatMessageTarget, ChatTargetMode, ConfigTransmitMode, ConfigVoiceprintMode,
    ContextActionScope, ConnectionStatus, CoreCommand, CoreEngine, CueKind, DecodedAvatar,
    ExtractedRichImage,
    PttKeyBind, SavedServer, ShortcutsConfig, TofuDecision, UiLanguage, UiSnapshot, UiTheme,
    UserRxNsOverride, UserRxPrefs, UserSpatialSeatOverride, UserView, WhisperTargetMode,
    build_mumble_url, decode_chat_image, decode_chat_image_full_rgba,
    encode_embedded_image_data_uri, expand_rich_editor_images, parse_mumble_url,
    prepare_upload_avatar_png, strip_rich_editor_image_refs, switch_portable_mode, tse_dir,
};
use slint::winit_030::{EventResult, WinitWindowAccessor, winit};
use slint::{
    CloseRequestResponse, ComponentHandle, Model, ModelRc, Rgba8Pixel, SharedPixelBuffer,
    SharedString, Timer, TimerMode, VecModel,
};

use crate::file_dialog::{
    MAX_CLIP_IMAGES, is_supported_image_ext, open_directory_in_explorer,
    parse_dropped_shortcut_url, pick_audio_file, pick_cert_pem_file, pick_image_file,
    pick_tse_asset_file, read_clipboard_media, save_cert_pem_file, save_image_file,
    write_clipboard_text,
};
use crate::i18n::{
    format_connection_status, format_connection_tooltip, format_diag_line, format_diag_tooltip,
    format_silent_mic_reason, format_welcome_banner, is_zh, tr,
};
use crate::{
    AppWindow, ChatRowModel, ContextMenuItemModel, PendingChatImageModel, RichHover, TreeRowModel,
    WindowDrag,
};

pub fn sync_model_rc<T: Clone + PartialEq + 'static>(
    current: &ModelRc<T>,
    next: Vec<T>,
    setter: impl FnOnce(ModelRc<T>),
) {
    if let Some(vm) = current.as_any().downcast_ref::<VecModel<T>>() {
        let old_len = vm.row_count();
        let common = old_len.min(next.len());
        for (i, item) in next.iter().take(common).enumerate() {
            if vm.row_data(i).as_ref() != Some(item) {
                vm.set_row_data(i, item.clone());
            }
        }
        if next.len() > old_len {
            for item in &next[old_len..] {
                vm.push(item.clone());
            }
        } else {
            while vm.row_count() > next.len() {
                vm.remove(vm.row_count() - 1);
            }
        }
    } else {
        setter(ModelRc::new(VecModel::from(next)));
    }
}

pub use crate::ui_modals::{
    COMFORT_CHOICES, DEESSER_CHOICES, LUFS_SPEED_CHOICES, MicMonitorCache, RX_EQ_CHOICES,
    RX_NS_CHOICES, SHORTCUT_KEY_CHOICES, SPATIAL_COOLDOWN_CHOICES, SPATIAL_MODE_CHOICES,
    SPATIAL_STRENGTH_CHOICES, TSE_CHUNK_CHOICES, TSE_DEVICE_CHOICES, TX_MODE_LABELS, TX_NS_CHOICES,
    TX_REDUNDANCY_CHOICES, USER_NS_LABELS, USER_SPATIAL_SEAT_CHOICES, USER_VOL_CHOICES,
    VP_MODE_LABELS, apply_audio_preset_to_ui, apply_captured_shortcut_bind,
    apply_markdown_format_at_selection, apply_smart_enter, bind_from_hotkey_idx,
    build_rich_block_models, chat_image_to_slint,
    child_channel_ids, decoded_avatar_to_slint, fill_connect_fields_from_bookmark,
    format_acl_rule_model, format_ban_duration, format_tse_runtime_status,
    format_user_badges_summary, format_user_badges_summary_i18n, format_user_stats,
    format_user_telemetry, format_user_telemetry_i18n, hotkey_idx_from_bind,
    is_channel_descendant, localize_server_list_error, name_initial, open_channel_modal,
    open_connect_modal, open_server_hub_modal, open_server_hub_modal_tab, open_settings_modal,
    open_tofu_modal, open_user_modal, ordered_channels, parse_ban_inputs, parse_channel_path,
    parse_connect_inputs, parse_tokens_csv, perm_mask_labels, populate_channel_edit_desc,
    populate_own_comment_editor, read_audio_preview_from_ui, read_new_acl_rule_from_ui,
    read_settings_from_ui, rich_editor_images_model, rich_images_to_model, rich_links_to_model,
    selection_range_from_i32, sync_acl_model, sync_acl_model_with_names, sync_ban_list_model,
    sync_bookmarks_model, sync_channel_desc_preview, sync_channel_desc_status,
    sync_channel_modal_live, sync_channel_modal_other_list, sync_channel_modal_parent_list,
    sync_cue_rows, sync_detail_modal, sync_known_certs_model, sync_mic_monitor,
    sync_mic_monitor_cached, sync_own_comment_preview, sync_own_comment_status,
    sync_server_hub_models, sync_settings_channel_list, sync_settings_choice_labels,
    sync_settings_device_models, sync_settings_server_limits, sync_troubleshooting_summary,
    sync_tse_inventory_ui, sync_user_modal_channel_list, sync_user_modal_live,
    sync_user_stats_text, tse_chunk_from_idx, tse_chunk_to_idx, tse_device_from_idx,
    tse_device_to_idx,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatSendTarget {
    CurrentChannel,
    Channel(u32),
    ChannelTree(u32),
    DirectUser(u32),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContextMenuTarget {
    Channel(u32),
    User(u32),
    Bookmark(usize),
}

#[derive(Debug, Clone)]
pub struct DiagBarMeta {
    pub transmit_mode: ConfigTransmitMode,
    pub ptt_key: PttKeyBind,
    pub aec_enabled: bool,
    pub is_audio_active: bool,
    pub self_mute: bool,
    pub self_deaf: bool,
    pub rx_active_count: usize,
    pub zh: bool,
}

impl Default for DiagBarMeta {
    fn default() -> Self {
        Self {
            transmit_mode: ConfigTransmitMode::Vad,
            ptt_key: PttKeyBind::RightCtrl,
            aec_enabled: false,
            is_audio_active: false,
            self_mute: false,
            self_deaf: false,
            rx_active_count: 0,
            zh: true,
        }
    }
}

impl DiagBarMeta {
    pub fn from_snapshot(snap: &UiSnapshot, is_audio_active: bool) -> Self {
        let rx_active_count = snap
            .users
            .values()
            .filter(|u| !u.is_self && u.is_speaking && !u.prefs.local_mute)
            .count();
        Self {
            transmit_mode: snap.audio_settings.transmit_mode,
            ptt_key: snap.audio_settings.ptt_key,
            aec_enabled: snap.audio_settings.enable_aec3
                && snap.audio_settings.loopback_aec_enabled,
            is_audio_active,
            self_mute: snap.self_mute,
            self_deaf: snap.self_deaf,
            rx_active_count,
            zh: true,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DiagTipKey {
    pub zh: bool,
    pub is_audio_active: bool,
    pub aec_enabled: bool,
    pub capture_sample_rate: u32,
    pub capture_channels: u16,
    pub playback_sample_rate: u32,
    pub playback_channels: u16,
    pub aec_erle_x10: i32,
    pub aec_delay_ms: i32,
    pub ns_int: i32,
    pub vad_bucket: u32,
    pub rx_active_count: usize,
    pub playback_xruns: u64,
    pub capture_xruns: u64,
}

#[derive(Debug, Clone, Default)]
pub struct MeterCache {
    pub initialized: bool,
    pub level_norm: f32,
    pub peak_norm: f32,
    pub zone: i32,
    pub silent_alert: bool,
    pub db_int: Option<i32>,
    pub diag_line_key: Option<DiagLineKey>,
    pub diag_tip_key: Option<DiagTipKey>,
    pub db_text: String,
    pub diag_text: String,
    pub diag_tooltip: String,
}

pub type DiagLineKey = (bool, bool, bool, u32, u32, i32, usize, u64, u64);

pub struct UiHostHooks {
    pub tray_available: bool,
    pub on_hide_to_tray: Rc<dyn Fn()>,
    pub on_quit: Rc<dyn Fn()>,
    pub on_restart_app: Rc<dyn Fn()>,
    pub on_hotkeys_changed: Rc<dyn Fn(bool, PttKeyBind, ShortcutsConfig)>,
    pub on_set_ptt_capture: Rc<dyn Fn(bool)>,
    pub data_dir_info: mumble_core::ResolvedDataDir,
}

/// Handles an incoming `mumble://` URL from CLI launch or single-instance IPC.
/// Joins the target channel directly if already connected to the same host and port;
/// otherwise connects using matching bookmark credentials when available.
pub fn handle_external_mumble_url(core: &CoreEngine, raw_url: &str) -> bool {
    let Some(parsed) = parse_mumble_url(raw_url.trim()) else {
        tracing::warn!(url = %raw_url, "Ignoring invalid mumble:// URL");
        return false;
    };
    let cfg = core.config_copy();
    let snap = core.snapshot();

    if let ConnectionStatus::Connected { host, port, .. } = &snap.status
        && host.eq_ignore_ascii_case(&parsed.host)
        && *port == parsed.port
    {
        if !parsed.channel_path.is_empty() {
            let mut cur_cid = 0u32;
            let mut found_all = true;
            for seg in &parsed.channel_path {
                let next = snap
                    .channels
                    .values()
                    .find(|c| c.parent == Some(cur_cid) && c.id != cur_cid && c.name == *seg)
                    .or_else(|| {
                        snap.channels.values().find(|c| {
                            c.parent == Some(cur_cid)
                                && c.id != cur_cid
                                && c.name.eq_ignore_ascii_case(seg)
                        })
                    });
                if let Some(child) = next {
                    cur_cid = child.id;
                } else {
                    found_all = false;
                    break;
                }
            }
            if found_all && cur_cid != 0 {
                core.send(CoreCommand::JoinChannel(cur_cid));
            }
        }
        return true;
    }

    let matched = cfg
        .servers
        .iter()
        .find(|s| s.host.eq_ignore_ascii_case(&parsed.host) && s.port == parsed.port);
    let username = parsed
        .username
        .filter(|u| !u.trim().is_empty())
        .or_else(|| matched.map(|s| s.username.clone()).filter(|u| !u.trim().is_empty()))
        .unwrap_or_else(|| cfg.last_username.clone());
    let password = parsed
        .password
        .or_else(|| matched.and_then(|s| s.password.clone()));
    let tokens = matched.map(|s| s.tokens.clone()).unwrap_or_default();

    core.send(CoreCommand::Connect {
        host: parsed.host,
        port: parsed.port,
        username,
        password,
        tokens,
        initial_channel: parsed.channel_path,
    });
    true
}

#[derive(Debug, Clone)]
pub struct SettingsOpenSnapshot {
    pub theme: UiTheme,
    pub language: UiLanguage,
    pub audio: AudioSettings,
    pub launch_at_startup: bool,
    pub start_minimized_to_tray: bool,
    pub mumble_url_handler: bool,
}

#[derive(Clone)]
struct PendingUpdate {
    version: String,
    zip_asset: Option<crate::update_check::ReleaseAssetInfo>,
    checksums_asset: Option<crate::update_check::ReleaseAssetInfo>,
}

pub struct UiState {
    pub selected: Option<(bool, u32)>,
    pub selected_bookmark: Option<usize>,
    pub collapsed_channels: HashSet<u32>,
    pub chat_target: ChatSendTarget,
    pub meta: DiagBarMeta,
    pub meter_cache: MeterCache,
    pub tree_filter: String,
    pub move_channel_ids: Vec<u32>,
    pub link_other_ids: Vec<u32>,
    pub edit_parent_ids: Vec<u32>,
    pub editing_acl: Option<AclView>,
    pub last_acl_snapshot: Option<AclView>,
    pub last_acl_seq: u64,
    pub last_acl_names_len: usize,
    pub editing_bans: Vec<BanView>,
    pub last_ban_snapshot: Vec<BanView>,
    pub last_ban_seq: u64,
    pub bans_dirty: bool,
    pub own_comment_dirty: bool,
    pub own_comment_loaded_src: Option<String>,
    pub cm_desc_loaded_src: Option<String>,
    pub cm_desc_images: Vec<ExtractedRichImage>,
    pub cm_preview_images: Vec<Arc<ChatImage>>,
    pub oc_images: Vec<ExtractedRichImage>,
    pub oc_preview_images: Vec<Arc<ChatImage>>,
    pub pending_tofu_id: Option<u64>,
    pub answered_tofu_id: Option<u64>,
    pub last_chat_seq: u64,
    pub last_chat_zh: bool,
    pub last_chat_dark: bool,
    pub settings_choices: crate::ui_modals::SettingsModalChoices,
    pub pending_custom_cues: BTreeMap<String, String>,
    pub settings_snapshot_before_open: Option<SettingsOpenSnapshot>,
    pub portable_pending_mode: Option<bool>,
    pub last_preview_audio: Option<AudioSettings>,
    pub mic_monitor_cache: MicMonitorCache,
    pub vp_enroll_seen_active: bool,
    pub tse_download_cancel: Option<Arc<AtomicBool>>,
    pub last_um_telemetry: String,
    pub last_um_in_comfort: bool,
    pub last_settings_devices: (Vec<String>, Vec<String>),
    pub mic_preview: bool,
    pub loopback_test: bool,
    pub context_target: Option<ContextMenuTarget>,
    pub detail_target: Option<(String, u32)>,
    pub viewer_return_modal: String,
    pub avatar_cache: HashMap<String, slint::Image>,
    pub requested_textures: HashSet<u32>,
    pub pending_chat_images: Vec<Arc<ChatImage>>,
    pub viewer_images: Vec<Arc<ChatImage>>,
    pub viewer_index: usize,
    pub viewer_title: String,
    pub hover_note: Option<(bool, u32, String, String, bool)>, // (is_channel, id, key, sig, loaded)
    pub recently_created_channels: HashSet<u32>,
    pub prev_channel_ids: HashSet<u32>,
    pub was_connected: bool,
    pub window_minimized: bool,
    pub window_occluded: bool,
}

impl Default for UiState {
    fn default() -> Self {
        Self {
            selected: None,
            selected_bookmark: Some(0),
            collapsed_channels: HashSet::new(),
            chat_target: ChatSendTarget::CurrentChannel,
            meta: DiagBarMeta::default(),
            meter_cache: MeterCache::default(),
            tree_filter: String::new(),
            move_channel_ids: Vec::new(),
            link_other_ids: Vec::new(),
            edit_parent_ids: Vec::new(),
            editing_acl: None,
            last_acl_snapshot: None,
            last_acl_seq: 0,
            last_acl_names_len: 0,
            editing_bans: Vec::new(),
            last_ban_snapshot: Vec::new(),
            last_ban_seq: 0,
            bans_dirty: false,
            own_comment_dirty: false,
            own_comment_loaded_src: None,
            cm_desc_loaded_src: None,
            cm_desc_images: Vec::new(),
            cm_preview_images: Vec::new(),
            oc_images: Vec::new(),
            oc_preview_images: Vec::new(),
            pending_tofu_id: None,
            answered_tofu_id: None,
            last_chat_seq: 0,
            last_chat_zh: true,
            last_chat_dark: false,
            settings_choices: crate::ui_modals::SettingsModalChoices::default(),
            pending_custom_cues: BTreeMap::new(),
            settings_snapshot_before_open: None,
            portable_pending_mode: None,
            last_preview_audio: None,
            mic_monitor_cache: MicMonitorCache::default(),
            vp_enroll_seen_active: false,
            tse_download_cancel: None,
            last_um_telemetry: String::new(),
            last_um_in_comfort: false,
            last_settings_devices: (Vec::new(), Vec::new()),
            mic_preview: false,
            loopback_test: false,
            context_target: None,
            detail_target: None,
            viewer_return_modal: String::new(),
            avatar_cache: HashMap::new(),
            requested_textures: HashSet::new(),
            pending_chat_images: Vec::new(),
            viewer_images: Vec::new(),
            viewer_index: 0,
            viewer_title: String::new(),
            hover_note: None,
            recently_created_channels: HashSet::new(),
            prev_channel_ids: HashSet::new(),
            was_connected: false,
            window_minimized: false,
            window_occluded: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TreeDragAction {
    JoinChannel(u32),
    MoveUser { session: u32, channel_id: u32 },
    ReparentChannel { channel_id: u32, new_parent: u32 },
    ToggleChannelLink {
        channel_a: u32,
        channel_b: u32,
        link: bool,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TreeDragOutcome {
    pub valid: bool,
    pub action: Option<TreeDragAction>,
    pub label: String,
}

#[allow(clippy::too_many_arguments)]
pub fn hit_test_tree_row_index(
    rows: &[TreeRowModel],
    ptr_x: f32,
    ptr_y: f32,
    scroll_abs_x: f32,
    scroll_abs_y: f32,
    scroll_w: f32,
    scroll_h: f32,
    content_y: f32,
) -> Option<usize> {
    let rel_x = ptr_x - scroll_abs_x;
    let rel_y = ptr_y - scroll_abs_y;
    if rel_x < 0.0 || rel_x > scroll_w || rel_y < 0.0 || rel_y > scroll_h {
        return None;
    }
    let y_in_content = rel_y - content_y;
    let mut y = 8.0f32;
    for (idx, row) in rows.iter().enumerate() {
        let is_active_ch = row.is_channel && (row.is_current_channel || row.is_active_channel);
        let h = if is_active_ch { 40.0 } else { 38.0 };
        if y_in_content >= y && y_in_content < y + h {
            return Some(idx);
        }
        y += h;
    }
    None
}

pub fn evaluate_tree_drag_target(
    snap: &UiSnapshot,
    src_is_channel: bool,
    src_id: u32,
    target_channel_id: u32,
    link_modifier: bool,
    zh: bool,
) -> TreeDragOutcome {
    let Some(target_ch) = snap.channels.get(&target_channel_id) else {
        return TreeDragOutcome {
            valid: false,
            action: None,
            label: tr(zh, "目标频道不存在", "Target channel not found").to_owned(),
        };
    };
    if !src_is_channel {
        let Some(u) = snap.users.get(&src_id) else {
            return TreeDragOutcome {
                valid: false,
                action: None,
                label: tr(zh, "源成员不存在", "User not found").to_owned(),
            };
        };
        if u.channel_id == target_channel_id {
            return TreeDragOutcome {
                valid: false,
                action: None,
                label: if zh {
                    format!("已在「{}」中", target_ch.name)
                } else {
                    format!("Already in {}", target_ch.name)
                },
            };
        }
        if u.is_self {
            return TreeDragOutcome {
                valid: true,
                action: Some(TreeDragAction::JoinChannel(target_channel_id)),
                label: if zh {
                    format!("切换到：{}", target_ch.name)
                } else {
                    format!("Join: {}", target_ch.name)
                },
            };
        }
        return TreeDragOutcome {
            valid: true,
            action: Some(TreeDragAction::MoveUser {
                session: src_id,
                channel_id: target_channel_id,
            }),
            label: if zh {
                format!("移动 {} → {}", u.name, target_ch.name)
            } else {
                format!("Move {} → {}", u.name, target_ch.name)
            },
        };
    }

    let Some(src_ch) = snap.channels.get(&src_id) else {
        return TreeDragOutcome {
            valid: false,
            action: None,
            label: tr(zh, "源频道不存在", "Channel not found").to_owned(),
        };
    };
    if src_id == 0 {
        return TreeDragOutcome {
            valid: false,
            action: None,
            label: tr(zh, "根频道不可拖动", "Root channel cannot be moved").to_owned(),
        };
    }
    if src_id == target_channel_id {
        return TreeDragOutcome {
            valid: false,
            action: None,
            label: tr(zh, "无法拖到自身", "Cannot drop on itself").to_owned(),
        };
    }
    if link_modifier {
        let already_linked =
            src_ch.links.contains(&target_channel_id) || target_ch.links.contains(&src_id);
        let label = if already_linked {
            if zh {
                format!("断开链接：{} ⇄ {}", src_ch.name, target_ch.name)
            } else {
                format!("Unlink: {} ⇄ {}", src_ch.name, target_ch.name)
            }
        } else if zh {
            format!("链接频道：{} ⇄ {}", src_ch.name, target_ch.name)
        } else {
            format!("Link: {} ⇄ {}", src_ch.name, target_ch.name)
        };
        return TreeDragOutcome {
            valid: true,
            action: Some(TreeDragAction::ToggleChannelLink {
                channel_a: src_id,
                channel_b: target_channel_id,
                link: !already_linked,
            }),
            label,
        };
    }
    if is_channel_descendant(snap, target_channel_id, src_id) {
        return TreeDragOutcome {
            valid: false,
            action: None,
            label: tr(zh, "无法移入自身子频道", "Cannot move into descendant").to_owned(),
        };
    }
    if src_ch.parent == Some(target_channel_id) {
        return TreeDragOutcome {
            valid: false,
            action: None,
            label: if zh {
                format!("已在「{}」下", target_ch.name)
            } else {
                format!("Already under {}", target_ch.name)
            },
        };
    }
    TreeDragOutcome {
        valid: true,
        action: Some(TreeDragAction::ReparentChannel {
            channel_id: src_id,
            new_parent: target_channel_id,
        }),
        label: if zh {
            format!("移入：{}", target_ch.name)
        } else {
            format!("Move into: {}", target_ch.name)
        },
    }
}

pub fn channel_ancestry_path(snap: &UiSnapshot, cid: u32) -> Vec<String> {
    if cid == 0 {
        return Vec::new();
    }
    let mut path = Vec::new();
    let mut cur = cid;
    let mut seen = HashSet::new();
    while let Some(ch) = snap.channels.get(&cur) {
        if !seen.insert(cur) || cur == 0 {
            break;
        }
        path.push(ch.name.clone());
        match ch.parent {
            Some(pid) if pid != cur => cur = pid,
            _ => break,
        }
    }
    path.reverse();
    path
}

pub struct UiRuntime {
    pub core: Rc<RefCell<CoreEngine>>,
    pub state: Rc<RefCell<UiState>>,
    pub diag_timer: Rc<Timer>,
    pub last_synced_version: std::cell::Cell<u64>,
    pub on_set_ptt_capture: Rc<dyn Fn(bool)>,
    pub app_weak: slint::Weak<AppWindow>,
}

pub(crate) fn build_avatar_wash_slint(
    av: &DecodedAvatar,
    dark: bool,
    is_self: bool,
) -> slint::Image {
    const DST_W: u32 = 160;
    const DST_H: u32 = 36;
    if av.width == 0 || av.height == 0 || av.rgba.len() < (av.width * av.height * 4) as usize {
        return slint::Image::default();
    }
    let src_w = av.width as f32;
    let src_h = av.height as f32;
    let scale = (DST_W as f32 / src_w).max(DST_H as f32 / src_h);
    let crop_w = DST_W as f32 / scale;
    let crop_h = DST_H as f32 / scale;
    let ox = (src_w - crop_w).max(0.0);
    let oy = ((src_h - crop_h) * 0.5).max(0.0);
    let row_opacity = match (dark, is_self) {
        (false, true) => 0.60_f32,
        (false, false) => 0.55_f32,
        (true, true) => 0.65_f32,
        (true, false) => 0.60_f32,
    };
    let max_x = (av.width - 1) as f32;
    let max_y = (av.height - 1) as f32;
    let w_usize = av.width as usize;

    let mut buf = SharedPixelBuffer::<Rgba8Pixel>::new(DST_W, DST_H);
    let dst = buf.make_mut_slice();
    for y in 0..DST_H {
        let fy = (oy + (y as f32 + 0.5) / scale - 0.5).clamp(0.0, max_y);
        let y0 = fy.floor() as u32;
        let y1 = (y0 + 1).min(av.height - 1);
        let wy = fy - y0 as f32;
        for x in 0..DST_W {
            let fx = (ox + (x as f32 + 0.5) / scale - 0.5).clamp(0.0, max_x);
            let x0 = fx.floor() as u32;
            let x1 = (x0 + 1).min(av.width - 1);
            let wx = fx - x0 as f32;

            let i00 = ((y0 as usize) * w_usize + (x0 as usize)) * 4;
            let i10 = ((y0 as usize) * w_usize + (x1 as usize)) * 4;
            let i01 = ((y1 as usize) * w_usize + (x0 as usize)) * 4;
            let i11 = ((y1 as usize) * w_usize + (x1 as usize)) * 4;

            let w00 = (1.0 - wx) * (1.0 - wy);
            let w10 = wx * (1.0 - wy);
            let w01 = (1.0 - wx) * wy;
            let w11 = wx * wy;

            let a00 = av.rgba[i00 + 3] as f32 / 255.0;
            let a10 = av.rgba[i10 + 3] as f32 / 255.0;
            let a01 = av.rgba[i01 + 3] as f32 / 255.0;
            let a11 = av.rgba[i11 + 3] as f32 / 255.0;

            let src_a = a00 * w00 + a10 * w10 + a01 * w01 + a11 * w11;
            let sample_ch = |c: usize| -> f32 {
                let p00 = (av.rgba[i00 + c] as f32 / 255.0) * a00;
                let p10 = (av.rgba[i10 + c] as f32 / 255.0) * a10;
                let p01 = (av.rgba[i01 + c] as f32 / 255.0) * a01;
                let p11 = (av.rgba[i11 + c] as f32 / 255.0) * a11;
                p00 * w00 + p10 * w10 + p01 * w01 + p11 * w11
            };
            let (mut r, mut g, mut b) = if src_a > 1e-4 {
                (
                    (sample_ch(0) / src_a).clamp(0.0, 1.0),
                    (sample_ch(1) / src_a).clamp(0.0, 1.0),
                    (sample_ch(2) / src_a).clamp(0.0, 1.0),
                )
            } else {
                (0.0, 0.0, 0.0)
            };

            if dark {
                r = (r * 0.42).clamp(0.0, 1.0);
                g = (g * 0.42).clamp(0.0, 1.0);
                b = (b * 0.42).clamp(0.0, 1.0);

                r = ((r - 0.5) * 1.28 + 0.5).clamp(0.0, 1.0);
                g = ((g - 0.5) * 1.28 + 0.5).clamp(0.0, 1.0);
                b = ((b - 0.5) * 1.28 + 0.5).clamp(0.0, 1.0);

                let lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                r = (lum + (r - lum) * 0.85).clamp(0.0, 1.0);
                g = (lum + (g - lum) * 0.85).clamp(0.0, 1.0);
                b = (lum + (b - lum) * 0.85).clamp(0.0, 1.0);
            }

            let t = x as f32 / (DST_W - 1) as f32;
            let mask = if t < 0.45 {
                0.35 * (t / 0.45)
            } else if t < 0.90 {
                0.35 + (0.90 - 0.35) * ((t - 0.45) / (0.90 - 0.45))
            } else {
                0.90
            };

            let a = (src_a * mask * row_opacity * 255.0)
                .round()
                .clamp(0.0, 255.0) as u8;
            dst[(y * DST_W + x) as usize] = Rgba8Pixel::new(
                (r * 255.0).round().clamp(0.0, 255.0) as u8,
                (g * 255.0).round().clamp(0.0, 255.0) as u8,
                (b * 255.0).round().clamp(0.0, 255.0) as u8,
                a,
            );
        }
    }
    slint::Image::from_rgba8(buf)
}

fn resolve_user_avatar_and_wash(
    user: &UserView,
    own_avatar: Option<&std::sync::Arc<DecodedAvatar>>,
    own_avatar_bytes_len: usize,
    dark: bool,
    cache: &mut HashMap<String, slint::Image>,
    active_keys: &mut HashSet<String>,
) -> (slint::Image, bool, slint::Image, bool) {
    let (av, fallback_own): (&DecodedAvatar, bool) = if let Some(av) = user.avatar.as_ref() {
        (av, false)
    } else if user.is_self {
        if let Some(own) = own_avatar {
            (own, true)
        } else {
            return (slint::Image::default(), false, slint::Image::default(), false);
        }
    } else {
        return (slint::Image::default(), false, slint::Image::default(), false);
    };
    let tex_id = if !fallback_own {
        user.texture_hash
            .as_deref()
            .filter(|h| !h.is_empty())
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| format!("sess:{}:{}x{}", user.session, av.width, av.height))
    } else {
        format!("own:{own_avatar_bytes_len}:{}x{}", av.width, av.height)
    };
    let wash_key = format!(
        "wash:{}:{}:{}:{}x{}",
        if dark { "d" } else { "l" },
        if user.is_self { "s" } else { "p" },
        tex_id,
        av.width,
        av.height
    );
    active_keys.insert(wash_key.clone());
    if !cache.contains_key(&wash_key) && cache.len() >= 64 {
        let evict: Vec<String> = cache
            .keys()
            .filter(|k| k.starts_with("wash:") && !active_keys.contains(*k))
            .take(16)
            .cloned()
            .collect();
        for k in evict {
            cache.remove(&k);
        }
    }
    let wash_img = cache
        .entry(wash_key)
        .or_insert_with(|| build_avatar_wash_slint(av, dark, user.is_self))
        .clone();
    (slint::Image::default(), false, wash_img, true)
}

fn channel_badge_text(ch: &ChannelView, show_user_count: bool) -> String {
    if show_user_count && ch.user_count > 0 {
        ch.user_count.to_string()
    } else {
        String::new()
    }
}

fn request_missing_channel_desc(c: &CoreEngine, snap: &UiSnapshot, cid: u32) {
    if let Some(ch) = snap.channels.get(&cid)
        && ch.description_hash.is_some()
        && ch.description_html.is_none()
    {
        c.send(CoreCommand::RequestBlobs {
            texture_sessions: Vec::new(),
            comment_sessions: Vec::new(),
            channel_descriptions: vec![cid],
        });
    }
}

fn request_missing_user_comment(c: &CoreEngine, snap: &UiSnapshot, sid: u32) {
    if let Some(u) = snap.users.get(&sid)
        && u.comment_hash.is_some()
        && u.comment_html.is_none()
    {
        c.send(CoreCommand::RequestBlobs {
            texture_sessions: Vec::new(),
            comment_sessions: vec![sid],
            channel_descriptions: Vec::new(),
        });
    }
}

fn snapshot_own_channel_id(snap: &UiSnapshot) -> Option<u32> {
    snap.own_channel_id.or_else(|| {
        snap.own_session
            .and_then(|sid| snap.users.get(&sid))
            .map(|u| u.channel_id)
    })
}

fn fnv1a64_hex(s: &str) -> String {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for b in s.bytes() {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}")
}

pub fn channel_comment_key_sig(ch: &ChannelView) -> Option<(String, String)> {
    let has_any = ch.description.is_some()
        || ch.description_html.is_some()
        || !ch.description_images.is_empty()
        || !ch.description_links.is_empty()
        || ch.description_hash.as_deref().is_some_and(|h| !h.is_empty());
    if !has_any {
        return None;
    }
    let sig = if let Some(h) = ch.description_hash.as_deref().filter(|s| !s.is_empty()) {
        format!("h:{h}")
    } else {
        let body = ch
            .description_html
            .as_deref()
            .or(ch.description.as_deref())
            .unwrap_or_default();
        format!(
            "t:{}:{}:{}",
            fnv1a64_hex(body),
            ch.description_images.len(),
            ch.description_links.len()
        )
    };
    Some((format!("ch:{}", ch.id), sig))
}

pub fn user_comment_key_sig(u: &UserView) -> Option<(String, String)> {
    let has_any = u.comment.is_some()
        || u.comment_html.is_some()
        || !u.comment_images.is_empty()
        || !u.comment_links.is_empty()
        || u.comment_hash.as_deref().is_some_and(|h| !h.is_empty())
        || u.local_comment.as_deref().is_some_and(|s| !s.trim().is_empty());
    if !has_any {
        return None;
    }
    let key = match u.user_id {
        Some(uid) => format!("u:id:{uid}"),
        None => format!("u:name:{}", u.name.trim().to_lowercase()),
    };
    let remote = if let Some(h) = u.comment_hash.as_deref().filter(|s| !s.is_empty()) {
        format!("h:{h}")
    } else if u.comment.is_some()
        || u.comment_html.is_some()
        || !u.comment_images.is_empty()
        || !u.comment_links.is_empty()
    {
        let body = u
            .comment_html
            .as_deref()
            .or(u.comment.as_deref())
            .unwrap_or_default();
        format!(
            "t:{}:{}:{}",
            fnv1a64_hex(body),
            u.comment_images.len(),
            u.comment_links.len()
        )
    } else {
        "none".to_owned()
    };
    let local = u
        .local_comment
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(fnv1a64_hex)
        .unwrap_or_default();
    let sig = if local.is_empty() {
        remote
    } else {
        format!("{remote}|l:{local}")
    };
    Some((key, sig))
}

fn sync_rich_hover_from_snapshot(
    app: &AppWindow,
    snap: &UiSnapshot,
    is_channel: bool,
    id: u32,
    zh: bool,
    avatar_cache: &mut HashMap<String, slint::Image>,
) -> Option<(String, String, bool)> {
    let rh = app.global::<RichHover>();
    if is_channel {
        let ch = snap.channels.get(&id)?;
        let (key, sig) = channel_comment_key_sig(ch)?;
        let loading = ch.description_hash.is_some() && ch.description_html.is_none();
        let subtitle = if let Some(max_u) = ch.max_users.filter(|&m| m > 0) {
            format!("#{id} · {}/{} {}", ch.user_count, max_u, tr(zh, "成员", "users"))
        } else {
            format!("#{id} · {} {}", ch.user_count, tr(zh, "成员", "users"))
        };
        let raw_src = ch
            .description_html
            .as_deref()
            .or(ch.description.as_deref())
            .unwrap_or_default();
        let blocks = if loading {
            Vec::new()
        } else {
            build_rich_block_models(raw_src, None, &ch.description_images, avatar_cache)
        };
        rh.set_key(SharedString::from(key.as_str()));
        rh.set_title(SharedString::from(ch.name.as_str()));
        rh.set_subtitle(SharedString::from(subtitle));
        rh.set_loading(loading);
        sync_model_rc(&rh.get_blocks(), blocks, |m| rh.set_blocks(m));
        Some((key, sig, !loading))
    } else {
        let u = snap.users.get(&id)?;
        let (key, sig) = user_comment_key_sig(u)?;
        let loading = u.comment_hash.is_some() && u.comment_html.is_none();
        let ch_name = snap
            .channels
            .get(&u.channel_id)
            .map(|c| c.name.as_str())
            .unwrap_or("");
        let subtitle = if u.is_self {
            format!("{} · #{ch_name}", tr(zh, "我自己", "Self"))
        } else if u.user_id.is_some() {
            format!("{} · #{ch_name}", tr(zh, "已注册", "Registered"))
        } else {
            format!("#{ch_name}")
        };
        let raw_src = u
            .comment_html
            .as_deref()
            .or(u.comment.as_deref())
            .unwrap_or_default();
        let blocks = if loading {
            build_rich_block_models("", u.local_comment.as_deref(), &[], avatar_cache)
        } else {
            build_rich_block_models(
                raw_src,
                u.local_comment.as_deref(),
                &u.comment_images,
                avatar_cache,
            )
        };
        rh.set_key(SharedString::from(key.as_str()));
        rh.set_title(SharedString::from(u.name.as_str()));
        rh.set_subtitle(SharedString::from(subtitle));
        rh.set_loading(loading);
        sync_model_rc(&rh.get_blocks(), blocks, |m| rh.set_blocks(m));
        Some((key, sig, !loading))
    }
}

#[allow(clippy::too_many_arguments)]
pub fn build_filtered_tree_rows(
    snap: &UiSnapshot,
    collapsed: &HashSet<u32>,
    selected: Option<(bool, u32)>,
    filter: &str,
    show_user_count: bool,
    hide_empty_channels: bool,
    zh: bool,
    dark: bool,
    seen_comments: &HashMap<String, String>,
    recently_created: &HashSet<u32>,
    avatar_cache: &mut HashMap<String, slint::Image>,
    active_keys: &mut HashSet<String>,
) -> Vec<TreeRowModel> {
    let needle = filter.trim().to_lowercase();
    let filtering = !needle.is_empty();

    let own_channel_id = snapshot_own_channel_id(snap);
    let mut linked_to_current: HashSet<u32> = HashSet::new();
    if let Some(root_cid) = own_channel_id {
        let mut queue = VecDeque::new();
        let mut visited = HashSet::new();
        visited.insert(root_cid);
        queue.push_back(root_cid);
        while let Some(cid) = queue.pop_front() {
            if let Some(ch) = snap.channels.get(&cid) {
                for &lnk in &ch.links {
                    if visited.insert(lnk) {
                        linked_to_current.insert(lnk);
                        queue.push_back(lnk);
                    }
                }
            }
        }
    }

    let mut users_by_ch: HashMap<u32, Vec<&UserView>> = HashMap::new();
    for u in snap.users.values() {
        users_by_ch.entry(u.channel_id).or_default().push(u);
    }
    for list in users_by_ch.values_mut() {
        list.sort_by_key(|a| a.name.to_lowercase());
    }

    // Channels that contain a user anywhere in their subtree (walk each user's channel up).
    let mut non_empty: HashSet<u32> = HashSet::new();
    let mark_ancestors = |start: u32, set: &mut HashSet<u32>| {
        let mut cur = Some(start);
        let mut guard = 0usize;
        while let Some(id) = cur {
            if guard > 64 || !set.insert(id) {
                break;
            }
            cur = snap.channels.get(&id).and_then(|c| c.parent);
            guard += 1;
        }
    };
    for u in snap.users.values() {
        mark_ancestors(u.channel_id, &mut non_empty);
    }

    let mut keep_when_hiding: HashSet<u32> = non_empty.clone();
    if snap.channels.contains_key(&0) {
        keep_when_hiding.insert(0);
    }
    if let Some(own_cid) = own_channel_id {
        mark_ancestors(own_cid, &mut keep_when_hiding);
    }
    for &rcid in recently_created {
        if snap.channels.contains_key(&rcid) {
            mark_ancestors(rcid, &mut keep_when_hiding);
        }
    }
    match selected {
        Some((true, sel_cid)) => mark_ancestors(sel_cid, &mut keep_when_hiding),
        Some((false, sel_sid)) => {
            if let Some(u) = snap.users.get(&sel_sid) {
                mark_ancestors(u.channel_id, &mut keep_when_hiding);
            }
        }
        None => {}
    }

    let mut force_show_channel: HashSet<u32> = HashSet::new();
    if filtering {
        for ch in snap.channels.values() {
            let ch_matches = ch.name.to_lowercase().contains(&needle);
            let any_user_matches = users_by_ch
                .get(&ch.id)
                .is_some_and(|v| v.iter().any(|u| u.name.to_lowercase().contains(&needle)));
            if ch_matches || any_user_matches {
                mark_ancestors(ch.id, &mut force_show_channel);
            }
        }
    }

    let mut children_by_parent: HashMap<u32, Vec<u32>> =
        HashMap::with_capacity(snap.channels.len());
    for ch in snap.channels.values() {
        if let Some(pid) = ch.parent
            && pid != ch.id
        {
            children_by_parent.entry(pid).or_default().push(ch.id);
        }
    }
    for bucket in children_by_parent.values_mut() {
        bucket.sort_by(|a, b| {
            let ca = &snap.channels[a];
            let cb = &snap.channels[b];
            ca.position
                .cmp(&cb.position)
                .then_with(|| ca.name.cmp(&cb.name))
        });
    }

    fn mark_subtree_seen(
        cid: u32,
        children_by_parent: &HashMap<u32, Vec<u32>>,
        seen: &mut HashSet<u32>,
    ) {
        let mut stack = vec![cid];
        while let Some(cur) = stack.pop() {
            if let Some(children) = children_by_parent.get(&cur) {
                for &child in children {
                    if seen.insert(child) {
                        stack.push(child);
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn push_channel(
        snap: &UiSnapshot,
        children_by_parent: &HashMap<u32, Vec<u32>>,
        cid: u32,
        depth: usize,
        collapsed: &HashSet<u32>,
        selected: Option<(bool, u32)>,
        own_channel_id: Option<u32>,
        linked_to_current: &HashSet<u32>,
        filtering: bool,
        needle: &str,
        force_show: &HashSet<u32>,
        hide_active: bool,
        keep_when_hiding: &HashSet<u32>,
        non_empty: &HashSet<u32>,
        users_by_ch: &HashMap<u32, Vec<&UserView>>,
        own_avatar: Option<&Arc<DecodedAvatar>>,
        own_avatar_bytes_len: usize,
        show_user_count: bool,
        zh: bool,
        dark: bool,
        seen_comments: &HashMap<String, String>,
        avatar_cache: &mut HashMap<String, slint::Image>,
        active_keys: &mut HashSet<String>,
        seen_ch: &mut HashSet<u32>,
        out: &mut Vec<TreeRowModel>,
    ) {
        if !seen_ch.insert(cid) {
            return;
        }
        let Some(ch) = snap.channels.get(&cid) else {
            return;
        };
        if filtering && !force_show.contains(&cid) {
            mark_subtree_seen(cid, children_by_parent, seen_ch);
            return;
        }
        if hide_active && !keep_when_hiding.contains(&cid) {
            mark_subtree_seen(cid, children_by_parent, seen_ch);
            return;
        }

        let children: Vec<u32> = children_by_parent
            .get(&cid)
            .map(|list| {
                list.iter()
                    .copied()
                    .filter(|child_id| {
                        (!hide_active || keep_when_hiding.contains(child_id))
                            && (!filtering || force_show.contains(child_id))
                    })
                    .collect()
            })
            .unwrap_or_default();
        let ch_matches = !filtering || ch.name.to_lowercase().contains(needle);
        let users_here: Vec<&UserView> = users_by_ch
            .get(&cid)
            .map(|v| {
                v.iter()
                    .copied()
                    .filter(|u| !filtering || ch_matches || u.name.to_lowercase().contains(needle))
                    .collect()
            })
            .unwrap_or_default();
        let has_children = !children.is_empty() || !users_here.is_empty();
        let is_collapsed = !filtering && collapsed.contains(&cid);
        let badges = channel_badge_text(ch, show_user_count);
        let is_root = cid == 0;
        let is_current_channel = own_channel_id == Some(cid);
        let is_linked_cur = linked_to_current.contains(&cid);
        let has_links = !ch.links.is_empty();
        let has_lock = !is_root
            && (ch.is_enter_restricted
                || !ch.can_enter
                || ch.permissions.is_some_and(|p| (p & 0x04) == 0));
        let is_group = !is_root && users_here.is_empty() && !children.is_empty() && !is_current_channel;
        let is_active_channel = is_current_channel;

        let ch_sig = channel_comment_key_sig(ch);
        let has_comment = ch_sig.is_some();
        let comment_unread = ch_sig.as_ref().is_some_and(|(k, s)| {
            seen_comments.get(k).map(String::as_str) != Some(s.as_str())
        });

        out.push(TreeRowModel {
            is_channel: true,
            id: cid as i32,
            name: SharedString::from(ch.name.as_str()),
            depth: depth as i32,
            selected: selected == Some((true, cid)),
            expanded: !is_collapsed,
            has_children,
            is_root,
            is_group,
            is_active_channel,
            user_count: ch.user_count as i32,
            has_lock,
            speaking: false,
            talking_mode: 0,
            is_current_channel,
            linked_to_current: is_linked_cur,
            is_listening: ch.is_listening,
            has_links,
            self_muted: false,
            self_deaf: false,
            server_muted: false,
            server_deaf: false,
            suppressed: false,
            recording: false,
            has_comment,
            comment_unread,
            is_self: false,
            registered: false,
            priority: false,
            local_muted: false,
            badges: SharedString::from(badges),
            initial: SharedString::from("#"),
            avatar: slint::Image::default(),
            has_avatar: false,
            avatar_wash: slint::Image::default(),
            has_avatar_wash: false,
            ignore_messages: false,
            in_comfort_window: false,
            hover_tip: SharedString::default(),
            hover_subtip: SharedString::default(),
            empty_subtree: !non_empty.contains(&cid),
        });

        if is_collapsed {
            mark_subtree_seen(cid, children_by_parent, seen_ch);
            return;
        }

        for u in users_here {
            let (av_img, has_av, wash_img, has_wash) = resolve_user_avatar_and_wash(
                u,
                own_avatar,
                own_avatar_bytes_len,
                dark,
                avatar_cache,
                active_keys,
            );
            let active_talk =
                u.is_speaking && !u.self_mute && !u.server_mute && !u.prefs.local_mute;
            let talking_mode = if !active_talk {
                0
            } else if u.is_whispering {
                2
            } else {
                1
            };

            let mut title_tags = Vec::new();
            if u.is_self {
                title_tags.push(tr(zh, "我自己", "Self"));
            }
            if talking_mode == 2 {
                title_tags.push(tr(zh, "耳语中", "Whispering"));
            } else if talking_mode == 1 {
                title_tags.push(tr(zh, "发言中", "Speaking"));
            }
            if u.prefs.local_mute {
                title_tags.push(tr(zh, "已本地静音", "Local Muted"));
            } else if u.self_deaf || u.server_deaf {
                title_tags.push(tr(zh, "已拒听", "Deafened"));
            } else if u.self_mute || u.server_mute {
                title_tags.push(tr(zh, "已静音", "Muted"));
            }
            let hover_tip = if title_tags.is_empty() {
                u.name.clone()
            } else {
                format!("{} ({})", u.name, title_tags.join(", "))
            };

            let mut u_sub = Vec::new();
            if u.is_self {
                if u.recording {
                    u_sub.push(tr(zh, "录音中", "Recording").to_owned());
                }
                u_sub.push(
                    tr(
                        zh,
                        "双击查看资料 · 拖动切换频道 · 右键菜单",
                        "Double-click profile · Drag to join · Right-click",
                    )
                    .to_owned(),
                );
            } else {
                u_sub.push(format!("{} {:.0}%", tr(zh, "音量", "Vol"), u.prefs.volume * 100.0));
                if u.prefs.local_priority || u.server_priority {
                    u_sub.push(tr(zh, "优先发言人", "Priority").to_owned());
                }
                if u.user_id.is_some() {
                    u_sub.push(tr(zh, "已注册", "Registered").to_owned());
                }
                u_sub.push(
                    tr(
                        zh,
                        "双击私聊 · 拖动可移动频道 · 右键菜单",
                        "Double-click DM · Drag to move · Right-click",
                    )
                    .to_owned(),
                );
            }

            let u_sig = user_comment_key_sig(u);
            let has_comment = u_sig.is_some();
            let comment_unread = u_sig.as_ref().is_some_and(|(k, s)| {
                seen_comments.get(k).map(String::as_str) != Some(s.as_str())
            });

            out.push(TreeRowModel {
                is_channel: false,
                id: u.session as i32,
                name: SharedString::from(u.name.as_str()),
                depth: (depth + 1) as i32,
                selected: selected == Some((false, u.session)),
                expanded: false,
                has_children: false,
                is_root: false,
                is_group: false,
                is_active_channel: false,
                user_count: 0,
                has_lock: false,
                speaking: active_talk,
                talking_mode,
                is_current_channel: false,
                linked_to_current: false,
                is_listening: false,
                has_links: false,
                self_muted: u.self_mute,
                self_deaf: u.self_deaf,
                server_muted: u.server_mute,
                server_deaf: u.server_deaf,
                suppressed: u.suppressed,
                recording: u.recording,
                has_comment,
                comment_unread,
                is_self: u.is_self,
                registered: u.user_id.is_some(),
                priority: u.prefs.local_priority || u.server_priority,
                local_muted: u.prefs.local_mute,
                badges: SharedString::from(format_user_badges_summary_i18n(u, zh)),
                initial: name_initial(&u.name),
                avatar: av_img,
                has_avatar: has_av,
                avatar_wash: wash_img,
                has_avatar_wash: has_wash,
                ignore_messages: u.ignore_messages,
                in_comfort_window: u.in_comfort_window,
                hover_tip: SharedString::from(hover_tip),
                hover_subtip: SharedString::from(u_sub.join(" · ")),
                empty_subtree: false,
            });
        }

        for child_id in children {
            push_channel(
                snap,
                children_by_parent,
                child_id,
                depth + 1,
                collapsed,
                selected,
                own_channel_id,
                linked_to_current,
                filtering,
                needle,
                force_show,
                hide_active,
                keep_when_hiding,
                non_empty,
                users_by_ch,
                own_avatar,
                own_avatar_bytes_len,
                show_user_count,
                zh,
                dark,
                seen_comments,
                avatar_cache,
                active_keys,
                seen_ch,
                out,
            );
        }
    }

    let own_avatar = snap.own_avatar.as_ref();
    let own_avatar_bytes_len = snap.own_avatar_bytes_len;
    let hide_active = hide_empty_channels && !filtering;
    let mut out = Vec::new();
    let mut seen_ch = HashSet::new();
    if snap.channels.contains_key(&0) {
        push_channel(
            snap,
            &children_by_parent,
            0,
            0,
            collapsed,
            selected,
            own_channel_id,
            &linked_to_current,
            filtering,
            &needle,
            &force_show_channel,
            hide_active,
            &keep_when_hiding,
            &non_empty,
            &users_by_ch,
            own_avatar,
            own_avatar_bytes_len,
            show_user_count,
            zh,
            dark,
            seen_comments,
            avatar_cache,
            active_keys,
            &mut seen_ch,
            &mut out,
        );
    }
    let mut orphans: Vec<u32> = snap
        .channels
        .keys()
        .copied()
        .filter(|id| !seen_ch.contains(id))
        .collect();
    orphans.sort_by(|a, b| {
        let ca = &snap.channels[a];
        let cb = &snap.channels[b];
        ca.position
            .cmp(&cb.position)
            .then_with(|| ca.name.to_lowercase().cmp(&cb.name.to_lowercase()))
            .then_with(|| a.cmp(b))
    });
    for oid in orphans {
        push_channel(
            snap,
            &children_by_parent,
            oid,
            0,
            collapsed,
            selected,
            own_channel_id,
            &linked_to_current,
            filtering,
            &needle,
            &force_show_channel,
            hide_active,
            &keep_when_hiding,
            &non_empty,
            &users_by_ch,
            own_avatar,
            own_avatar_bytes_len,
            show_user_count,
            zh,
            dark,
            seen_comments,
            avatar_cache,
            active_keys,
            &mut seen_ch,
            &mut out,
        );
    }
    out
}

fn chat_target_badge(zh: bool, mode: ChatTargetMode) -> SharedString {
    match mode {
        ChatTargetMode::Channel => SharedString::from(tr(zh, "频道", "Channel")),
        ChatTargetMode::Tree => SharedString::from(tr(zh, "子树", "Tree")),
        ChatTargetMode::DirectUser => SharedString::from(tr(zh, "私聊", "DM")),
        ChatTargetMode::System => SharedString::from(tr(zh, "系统", "System")),
    }
}

fn fit_chat_thumb_dims(w: u32, h: u32) -> (f32, f32) {
    let fw = w.max(1) as f32;
    let fh = h.max(1) as f32;
    let down = (260.0 / fw).min(180.0 / fh).min(1.0);
    let mut sw = fw * down;
    let mut sh = fh * down;
    if sw < 36.0 && sh < 36.0 {
        let up = (36.0 / sw).min(36.0 / sh);
        sw *= up;
        sh *= up;
    }
    (sw.round().max(36.0), sh.round().max(36.0))
}

pub fn format_chat_image_info(img: &ChatImage) -> String {
    format!(
        "{}×{} · {} · {} KB",
        img.orig_width,
        img.orig_height,
        img.ext.to_ascii_uppercase(),
        img.raw_bytes.len().div_ceil(1024)
    )
}

pub fn sync_pending_chat_images_ui(app: &AppWindow, pending: &[Arc<ChatImage>]) {
    let models: Vec<PendingChatImageModel> = pending
        .iter()
        .map(|img| PendingChatImageModel {
            img: chat_image_to_slint(img),
            label: SharedString::from(format!("{}×{}", img.orig_width, img.orig_height)),
        })
        .collect();
    app.set_pending_chat_images(ModelRc::new(VecModel::from(models)));
}

pub fn stage_pending_chat_images(
    app: &AppWindow,
    state: &mut UiState,
    raw_list: &[Vec<u8>],
) -> usize {
    let mut added = 0usize;
    for raw in raw_list {
        if state.pending_chat_images.len() >= MAX_CLIP_IMAGES {
            break;
        }
        if let Some(decoded) = decode_chat_image(raw, 240, None) {
            state.pending_chat_images.push(Arc::new(decoded));
            added += 1;
        }
    }
    if added > 0 {
        sync_pending_chat_images_ui(app, &state.pending_chat_images);
    }
    added
}

pub fn remove_pending_chat_image_at(app: &AppWindow, state: &mut UiState, idx: usize) {
    if idx < state.pending_chat_images.len() {
        state.pending_chat_images.remove(idx);
        sync_pending_chat_images_ui(app, &state.pending_chat_images);
    }
}

pub fn clear_pending_chat_images_ui(app: &AppWindow, state: &mut UiState) {
    state.pending_chat_images.clear();
    sync_pending_chat_images_ui(app, &[]);
}

fn append_draft_text(app: &AppWindow, text: &str) {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return;
    }
    let cur = app.get_chat_draft().to_string();
    let next = if cur.trim().is_empty() {
        trimmed.to_owned()
    } else if cur.ends_with(' ') || cur.ends_with('\n') {
        format!("{cur}{trimmed}")
    } else {
        format!("{cur} {trimmed}")
    };
    app.set_chat_draft(next.into());
}

fn rich_editor_server_limits(core: &Rc<RefCell<CoreEngine>>) -> (bool, usize) {
    core.borrow().with_snapshot(|snap| match &snap.server_info {
        Some(si) => {
            let max_img = si.max_image_message_length.unwrap_or(131_072);
            let total_limit = if max_img == 0 {
                1_900_000
            } else {
                (max_img as usize).min(7 * 1024 * 1024)
            };
            (si.allow_html, total_limit)
        }
        None => (true, 131_072),
    })
}

fn validate_rich_editor_payload(
    expanded_html: &str,
    allow_html: bool,
    total_limit: usize,
    zh: bool,
) -> Result<(), String> {
    if !expanded_html.to_ascii_lowercase().contains("<img") {
        return Ok(());
    }
    if !allow_html {
        return Err(tr(
            zh,
            "当前服务器禁止 HTML 或嵌入图片。",
            "This server does not allow HTML or embedded images.",
        )
        .to_owned());
    }
    if total_limit > 0 && expanded_html.len() > total_limit {
        return Err(if zh {
            format!(
                "包含图片的内容超过服务器大小限制（{} / {} 字节）。",
                expanded_html.len(),
                total_limit
            )
        } else {
            format!(
                "Content with images exceeds server limit ({} / {} bytes).",
                expanded_html.len(),
                total_limit
            )
        });
    }
    Ok(())
}

fn append_rich_image_token(current: &str, id: u32, html_mode: bool) -> String {
    let token = if html_mode {
        format!("<img src=\"rustle-img:{id}\"/>")
    } else {
        format!("![](rustle-img:{id})")
    };
    let mut out = current.to_owned();
    if !out.trim().is_empty() {
        if !out.ends_with('\n') {
            out.push('\n');
        }
        if !out.ends_with("\n\n") {
            out.push('\n');
        }
    }
    out.push_str(&token);
    out.push('\n');
    out
}

fn insert_rich_editor_image(
    app: &AppWindow,
    core: &Rc<RefCell<CoreEngine>>,
    rt: &Rc<UiRuntime>,
    is_channel: bool,
    raw_bytes: &[u8],
) -> bool {
    const MAX_EDITOR_IMAGES: usize = 8;
    let zh = app.global::<crate::I18n>().get_zh();
    let set_err = |msg: String| {
        if is_channel {
            app.set_cm_edit_error(msg.into());
        } else {
            app.set_oc_error(msg.into());
        }
    };
    let (cur_text, html_mode, preview_open, count) = {
        let st = rt.state.borrow();
        if is_channel {
            (
                app.get_cm_edit_desc().to_string(),
                app.get_cm_edit_desc_html_mode(),
                app.get_cm_edit_desc_preview(),
                st.cm_desc_images.len(),
            )
        } else {
            (
                app.get_oc_text().to_string(),
                app.get_oc_html_mode(),
                app.get_oc_preview(),
                st.oc_images.len(),
            )
        }
    };
    if count >= MAX_EDITOR_IMAGES {
        set_err(
            tr(
                zh,
                "最多只能嵌入 8 张图片。",
                "Maximum 8 embedded images allowed.",
            )
            .to_owned(),
        );
        return false;
    }

    let (allow_html, total_limit) = rich_editor_server_limits(core);
    let cur_html = if html_mode {
        cur_text.clone()
    } else {
        mumble_core::rich_markdown_to_mumble_html(&cur_text)
    };
    let used_bytes = {
        let st = rt.state.borrow();
        let imgs = if is_channel {
            &st.cm_desc_images
        } else {
            &st.oc_images
        };
        expand_rich_editor_images(&cur_html, imgs).len() + 64
    };
    if !allow_html {
        set_err(
            tr(
                zh,
                "当前服务器禁止 HTML 或嵌入图片。",
                "This server does not allow HTML or embedded images.",
            )
            .to_owned(),
        );
        return false;
    }
    let remaining_budget = total_limit.saturating_sub(used_bytes);
    let (data_uri, decoded) =
        match encode_embedded_image_data_uri(raw_bytes, allow_html, remaining_budget) {
            Ok(v) => v,
            Err(e) => {
                set_err(if zh {
                    format!("无法嵌入图片：{e}")
                } else {
                    format!("Failed to embed image: {e}")
                });
                return false;
            }
        };

    let mut st = rt.state.borrow_mut();
    let UiState {
        ref mut cm_desc_images,
        ref mut cm_preview_images,
        ref mut oc_images,
        ref mut oc_preview_images,
        ref mut own_comment_dirty,
        ref mut avatar_cache,
        ..
    } = *st;
    let images = if is_channel {
        cm_desc_images
    } else {
        oc_images
    };
    let next_id = images.iter().map(|i| i.id).max().unwrap_or(0) + 1;
    images.push(ExtractedRichImage {
        id: next_id,
        data_uri,
        alt: String::new(),
        decoded,
    });
    let next_text = append_rich_image_token(&cur_text, next_id, html_mode);
    let strip_model = rich_editor_images_model(images, avatar_cache);
    if is_channel {
        app.set_cm_edit_desc(next_text.clone().into());
        app.set_cm_edit_desc_dirty(true);
        app.set_cm_edit_error("".into());
        app.set_cm_edit_notice("".into());
        sync_model_rc(&app.get_cm_edit_images(), strip_model, |m| {
            app.set_cm_edit_images(m)
        });
        sync_channel_desc_status(app, images.len(), zh);
        if app.get_cm_edit_desc_view_mode() != 0 || preview_open {
            sync_channel_desc_preview(
                app,
                &next_text,
                html_mode,
                images,
                cm_preview_images,
                avatar_cache,
            );
        }
    } else {
        app.set_oc_text(next_text.clone().into());
        app.set_oc_error("".into());
        app.set_oc_notice("".into());
        *own_comment_dirty = true;
        sync_model_rc(&app.get_oc_images(), strip_model, |m| {
            app.set_oc_images(m)
        });
        sync_own_comment_status(app, images.len(), zh);
        if app.get_oc_view_mode() != 0 || preview_open {
            sync_own_comment_preview(
                app,
                &next_text,
                html_mode,
                images,
                oc_preview_images,
                avatar_cache,
            );
        }
    }
    true
}

pub fn handle_dropped_file(
    app: &AppWindow,
    core: &Rc<RefCell<CoreEngine>>,
    rt: &Rc<UiRuntime>,
    path: &std::path::Path,
) {
    app.set_drop_overlay_active(false);
    let zh = core.borrow().is_zh();
    if let Some(url) = parse_dropped_shortcut_url(path) {
        append_draft_text(app, &url);
        app.invoke_focus_chat_input();
        return;
    }
    if is_supported_image_ext(path) {
        const MAX_DROP_IMAGE_BYTES: u64 = 16 * 1024 * 1024;
        let active_modal = app.get_active_modal();
        let target_editor: Option<bool> =
            if active_modal == "channel-menu" && app.get_cm_tab() == 1 && !app.get_cm_edit_desc_preview()
            {
                Some(true)
            } else if active_modal == "own-comment" && !app.get_oc_preview() {
                Some(false)
            } else {
                None
            };
        if let Some(is_channel) = target_editor {
            if std::fs::metadata(path).is_ok_and(|m| m.len() > MAX_DROP_IMAGE_BYTES) {
                let msg = tr(zh, "图片文件超过 16 MB 上限，无法加载。", "Image file exceeds 16 MB limit.");
                if is_channel {
                    app.set_cm_edit_error(msg.into());
                } else {
                    app.set_oc_error(msg.into());
                }
                return;
            }
            match std::fs::read(path) {
                Ok(raw) if (raw.len() as u64) <= MAX_DROP_IMAGE_BYTES => {
                    insert_rich_editor_image(app, core, rt, is_channel, &raw);
                }
                Ok(_) => {
                    let msg = tr(zh, "图片文件超过 16 MB 上限，无法加载。", "Image file exceeds 16 MB limit.");
                    if is_channel {
                        app.set_cm_edit_error(msg.into());
                    } else {
                        app.set_oc_error(msg.into());
                    }
                }
                Err(e) => {
                    let msg = format!("{}: {e}", tr(zh, "读取拖入文件失败", "Failed to read dropped file"));
                    if is_channel {
                        app.set_cm_edit_error(msg.into());
                    } else {
                        app.set_oc_error(msg.into());
                    }
                }
            }
            return;
        }
        if std::fs::metadata(path).is_ok_and(|m| m.len() > MAX_DROP_IMAGE_BYTES) {
            core.borrow().push_system_notice(tr(
                zh,
                "图片文件超过 16 MB 上限，无法加载。",
                "Image file exceeds 16 MB limit.",
            ));
            return;
        }
        let already_full = rt.state.borrow().pending_chat_images.len() >= MAX_CLIP_IMAGES;
        if already_full {
            core.borrow().push_system_notice(tr(
                zh,
                "单条消息最多附加 4 张图片。",
                "Maximum 4 images per message.",
            ));
            return;
        }
        match std::fs::read(path) {
            Ok(raw) => {
                if raw.len() as u64 > MAX_DROP_IMAGE_BYTES {
                    core.borrow().push_system_notice(tr(
                        zh,
                        "图片文件超过 16 MB 上限，无法加载。",
                        "Image file exceeds 16 MB limit.",
                    ));
                    return;
                }
                let added = {
                    let mut st = rt.state.borrow_mut();
                    stage_pending_chat_images(app, &mut st, &[raw])
                };
                if added > 0 {
                    app.invoke_focus_chat_input();
                } else {
                    core.borrow().push_system_notice(tr(
                        zh,
                        "无法解码拖入的图片文件。",
                        "Failed to decode dropped image file.",
                    ));
                }
            }
            Err(e) => {
                core.borrow().push_system_notice(&format!(
                    "{}: {e}",
                    tr(zh, "读取拖入文件失败", "Failed to read dropped file")
                ));
            }
        }
        return;
    }
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase());
    if matches!(ext.as_deref(), Some("txt" | "md"))
        && let Ok(meta) = std::fs::metadata(path)
        && meta.len() > 0
        && meta.len() <= 2048
        && let Ok(text) = std::fs::read_to_string(path)
    {
        append_draft_text(app, &text);
        app.invoke_focus_chat_input();
    }
}

pub fn sync_image_viewer_ui(app: &AppWindow, state: &UiState, reset_zoom: bool) {
    let total = state.viewer_images.len();
    let idx = if total == 0 {
        0
    } else {
        state.viewer_index.min(total - 1)
    };
    if let Some(img) = state.viewer_images.get(idx) {
        if let Some((w, h, rgba)) = decode_chat_image_full_rgba(img)
            && rgba.len() == (w as usize).saturating_mul(h as usize).saturating_mul(4)
        {
            let mut buf = SharedPixelBuffer::<Rgba8Pixel>::new(w, h);
            buf.make_mut_bytes().copy_from_slice(&rgba);
            app.set_iv_image(slint::Image::from_rgba8(buf));
            app.set_iv_natural_w(w as f32);
            app.set_iv_natural_h(h as f32);
        } else {
            app.set_iv_image(chat_image_to_slint(img));
            app.set_iv_natural_w(img.width.max(1) as f32);
            app.set_iv_natural_h(img.height.max(1) as f32);
        }
        app.set_iv_meta(format_chat_image_info(img).into());
    } else {
        app.set_iv_image(slint::Image::default());
        app.set_iv_natural_w(0.0);
        app.set_iv_natural_h(0.0);
        app.set_iv_meta("".into());
    }
    app.set_iv_title(state.viewer_title.clone().into());
    app.set_iv_idx(idx as i32);
    app.set_iv_total(total.max(1) as i32);
    if reset_zoom {
        app.set_iv_open_seq(app.get_iv_open_seq().wrapping_add(1));
    }
}

fn format_system_chat_line(text: &str) -> String {
    text.lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect::<Vec<_>>()
        .join(" · ")
}

pub fn build_chat_rows(
    snap: &UiSnapshot,
    zh: bool,
    avatar_cache: &mut HashMap<String, slint::Image>,
) -> Vec<ChatRowModel> {
    let self_name = snap
        .own_session
        .and_then(|sid| snap.users.get(&sid))
        .map(|u| u.name.as_str());
    let mut active_chat_img_keys: HashSet<String> = HashSet::new();

    let rows: Vec<ChatRowModel> = snap
        .chat_log
        .iter()
        .map(|e: &ChatEntry| {
            let sender_session = e.sender_session.map(|s| s as i32).unwrap_or_else(|| {
                snap.users
                    .values()
                    .find(|u| u.name == e.sender)
                    .map_or(-1, |u| u.session as i32)
            });
            let is_self = !e.is_system && (e.is_self || self_name == Some(e.sender.as_str()));
            let effective_links = if !e.links.is_empty() {
                rich_links_to_model(&e.links)
            } else if e.text.contains("http") || e.text.contains("mumble://") {
                let extracted = mumble_core::extract_rich_links(&e.text);
                rich_links_to_model(&extracted)
            } else {
                ModelRc::default()
            };
            let has_links = effective_links.row_count() > 0;
            let (
                has_inline_image,
                inline_image,
                inline_image_w,
                inline_image_h,
                inline_image_info,
                extra_image_count,
            ) = if let Some(img) = e.inline_images.first() {
                let key = format!("chatimg:{}", img.id);
                active_chat_img_keys.insert(key.clone());
                let cached = avatar_cache
                    .entry(key)
                    .or_insert_with(|| chat_image_to_slint(img))
                    .clone();
                let (w, h) = fit_chat_thumb_dims(
                    img.orig_width.max(img.width),
                    img.orig_height.max(img.height),
                );
                let info = format_chat_image_info(img);
                let extra = e.inline_images.len().saturating_sub(1) as i32;
                (true, cached, w, h, info, extra)
            } else {
                (false, slint::Image::default(), 0.0, 0.0, String::new(), 0)
            };
            let target_badge = chat_target_badge(zh, e.target_mode);
            let has_target_badge = !e.is_system
                && matches!(e.target_mode, ChatTargetMode::Tree | ChatTargetMode::DirectUser);
            let body = if e.is_system {
                format_system_chat_line(&e.text)
            } else {
                e.text.clone()
            };
            ChatRowModel {
                chat_index: 0,
                sender: SharedString::from(e.sender.as_str()),
                sender_session,
                time: SharedString::from(e.timestamp.as_str()),
                body: SharedString::from(body),
                target: target_badge.clone(),
                target_badge,
                has_target_badge,
                is_system: e.is_system,
                is_self,
                links: effective_links,
                has_links,
                has_inline_image,
                inline_image,
                inline_image_w,
                inline_image_h,
                inline_image_info: SharedString::from(inline_image_info),
                extra_image_count,
            }
        })
        .collect();
    avatar_cache.retain(|k, _| !k.starts_with("chatimg:") || active_chat_img_keys.contains(k));
    rows
}

fn links_model_eq(
    a: &ModelRc<crate::RichLinkModel>,
    b: &ModelRc<crate::RichLinkModel>,
) -> bool {
    let len = a.row_count();
    if len != b.row_count() {
        return false;
    }
    for i in 0..len {
        if a.row_data(i) != b.row_data(i) {
            return false;
        }
    }
    true
}

fn chat_row_eq(a: &ChatRowModel, b: &ChatRowModel) -> bool {
    a.chat_index == b.chat_index
        && a.sender == b.sender
        && a.sender_session == b.sender_session
        && a.time == b.time
        && a.body == b.body
        && a.target == b.target
        && a.target_badge == b.target_badge
        && a.has_target_badge == b.has_target_badge
        && a.is_system == b.is_system
        && a.is_self == b.is_self
        && a.has_links == b.has_links
        && a.has_inline_image == b.has_inline_image
        && a.inline_image == b.inline_image
        && a.inline_image_w == b.inline_image_w
        && a.inline_image_h == b.inline_image_h
        && a.inline_image_info == b.inline_image_info
        && a.extra_image_count == b.extra_image_count
        && links_model_eq(&a.links, &b.links)
}

fn sync_chat_model_rc(
    current: &ModelRc<ChatRowModel>,
    next: Vec<ChatRowModel>,
    setter: impl FnOnce(ModelRc<ChatRowModel>),
) {
    if let Some(vm) = current.as_any().downcast_ref::<VecModel<ChatRowModel>>() {
        let mut old_len = vm.row_count();
        if old_len >= 2 && !next.is_empty() {
            let max_shift = 8.min(old_len - 1);
            if !vm
                .row_data(0)
                .is_some_and(|existing| chat_row_eq(&existing, &next[0]))
            {
                for k in 1..=max_shift {
                    if vm
                        .row_data(k)
                        .is_some_and(|existing| chat_row_eq(&existing, &next[0]))
                    {
                        for _ in 0..k {
                            vm.remove(0);
                        }
                        old_len = vm.row_count();
                        break;
                    }
                }
            }
        }
        let common = old_len.min(next.len());
        for (i, item) in next.iter().take(common).enumerate() {
            if !vm
                .row_data(i)
                .is_some_and(|existing| chat_row_eq(&existing, item))
            {
                vm.set_row_data(i, item.clone());
            }
        }
        if next.len() > old_len {
            for item in &next[old_len..] {
                vm.push(item.clone());
            }
        } else {
            while vm.row_count() > next.len() {
                vm.remove(vm.row_count() - 1);
            }
        }
    } else {
        setter(ModelRc::new(VecModel::from(next)));
    }
}

pub fn update_chat_target_ui(app: &AppWindow, snap: &UiSnapshot, target: ChatSendTarget, zh: bool) {
    match target {
        ChatSendTarget::CurrentChannel => {
            let ch_name = snap
                .own_session
                .and_then(|sid| snap.users.get(&sid))
                .and_then(|u| snap.channels.get(&u.channel_id))
                .map_or_else(|| tr(zh, "当前频道", "Current Channel").to_owned(), |c| {
                    format!("# {}", c.name)
                });
            app.set_chat_target_label(ch_name.into());
            app.set_chat_target_sublabel(tr(zh, "发送到所在频道", "To current channel").into());
            app.set_chat_target_mode(0);
        }
        ChatSendTarget::Channel(cid) => {
            let name = snap
                .channels
                .get(&cid)
                .map_or_else(|| format!("#{cid}"), |c| c.name.clone());
            app.set_chat_target_label(format!("# {name}").into());
            app.set_chat_target_sublabel(tr(zh, "发送到指定频道", "To specific channel").into());
            app.set_chat_target_mode(3);
        }
        ChatSendTarget::ChannelTree(cid) => {
            let name = snap
                .channels
                .get(&cid)
                .map_or_else(|| format!("#{cid}"), |c| c.name.clone());
            app.set_chat_target_label(format!("# {name}").into());
            app.set_chat_target_sublabel(tr(zh, "含所有子频道广播", "Including subchannels").into());
            app.set_chat_target_mode(1);
        }
        ChatSendTarget::DirectUser(sid) => {
            let name = snap
                .users
                .get(&sid)
                .map_or_else(|| format!("Session #{sid}"), |u| u.name.clone());
            app.set_chat_target_label(format!("@{name}").into());
            app.set_chat_target_sublabel(tr(zh, "私密直聊 (DM)", "Direct message").into());
            app.set_chat_target_mode(2);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn sync_structural(
    app: &AppWindow,
    snap: &UiSnapshot,
    collapsed: &HashSet<u32>,
    selected: Option<(bool, u32)>,
    tray_available: bool,
    filter: &str,
    show_user_count: bool,
    zh: bool,
    dark: bool,
    seen_comments: &HashMap<String, String>,
    recently_created: &HashSet<u32>,
    last_chat_seq: &mut u64,
    last_chat_zh: &mut bool,
    last_chat_dark: &mut bool,
    avatar_cache: &mut HashMap<String, slint::Image>,
) {
    app.set_tray_available(tray_available);

    let (status_text, status_tone, connected, in_progress) = format_connection_status(
        zh,
        &snap.status,
        snap.transport,
        snap.udp_rtt_ms,
        snap.pending_tofu.is_some(),
    );
    app.set_status_text(status_text.into());
    app.set_status_tooltip(format_connection_tooltip(zh, snap).into());
    app.set_status_tone(status_tone);
    app.set_connected(connected);
    app.set_connecting(in_progress);
    app.set_server_summary(format_welcome_banner(zh, snap).into());

    app.set_self_muted(snap.self_mute);
    app.set_self_deafened(snap.self_deaf);
    app.set_recording(snap.recording_active);
    app.set_whisper_active(snap.whisper_active);
    if !app.get_dock_vol_dragging() && !app.get_settings_vol_dragging() {
        app.set_master_vol_pct((snap.audio_settings.master_volume.clamp(0.0, 2.0) * 100.0).round());
    }

    if let Some(sid) = snap.own_session
        && let Some(me) = snap.users.get(&sid)
    {
        app.set_self_initial(name_initial(&me.name));
        app.set_self_registered(me.user_id.is_some());
        app.set_self_server_muted(me.server_mute);
        app.set_self_server_deafened(me.server_deaf);
        app.set_self_suppressed(me.suppressed);
    } else {
        app.set_self_registered(false);
        app.set_self_server_muted(false);
        app.set_self_server_deafened(false);
        app.set_self_suppressed(false);
    }

    let mut active_tree_keys: HashSet<String> = HashSet::new();
    if let Some(av) = &snap.own_avatar {
        let key = format!("own:{}:{}x{}", snap.own_avatar_bytes_len, av.width, av.height);
        active_tree_keys.insert(key.clone());
        let img = avatar_cache
            .entry(key)
            .or_insert_with(|| decoded_avatar_to_slint(av))
            .clone();
        let wash_key = format!(
            "ownwash:{}:{}:{}x{}",
            if dark { "d" } else { "l" },
            snap.own_avatar_bytes_len,
            av.width,
            av.height
        );
        active_tree_keys.insert(wash_key.clone());
        let wash_img = avatar_cache
            .entry(wash_key)
            .or_insert_with(|| build_avatar_wash_slint(av, dark, true))
            .clone();
        app.set_own_avatar(img);
        app.set_has_own_avatar(true);
        app.set_own_avatar_wash(wash_img);
        app.set_own_avatar_kb((snap.own_avatar_bytes_len.saturating_add(1023) / 1024) as i32);
    } else {
        app.set_own_avatar(slint::Image::default());
        app.set_has_own_avatar(false);
        app.set_own_avatar_wash(slint::Image::default());
        app.set_own_avatar_kb(0);
    }

    let hide_empty = app.get_hide_empty_channels();
    let tree_rows = build_filtered_tree_rows(
        snap,
        collapsed,
        selected,
        filter,
        show_user_count,
        hide_empty,
        zh,
        dark,
        seen_comments,
        recently_created,
        avatar_cache,
        &mut active_tree_keys,
    );
    sync_model_rc(&app.get_tree_rows(), tree_rows, |m| app.set_tree_rows(m));

    let keep_rich_imgs =
        !app.get_active_modal().is_empty() || app.global::<RichHover>().get_visible();
    avatar_cache.retain(|k, _| {
        active_tree_keys.contains(k)
            || k.starts_with("chatimg:")
            || (keep_rich_imgs && (k.starts_with("richimg:") || k.starts_with("av:")))
    });
    if keep_rich_imgs {
        for prefix in ["richimg:", "av:"] {
            let mut count = 0usize;
            avatar_cache.retain(|k, _| {
                if !active_tree_keys.contains(k) && k.starts_with(prefix) {
                    count += 1;
                    count <= 32
                } else {
                    true
                }
            });
        }
    }

    let prev_chat_len = app.get_chat_rows().row_count();
    let need_rebuild_chat = snap.chat_seq != *last_chat_seq
        || zh != *last_chat_zh
        || dark != *last_chat_dark
        || (!snap.chat_log.is_empty() && prev_chat_len == 0);
    if need_rebuild_chat {
        let was_near_bottom = prev_chat_len == 0 || app.invoke_is_chat_near_bottom();
        let chat_rows = build_chat_rows(snap, zh, avatar_cache);
        let new_chat_len = chat_rows.len();
        let newest_is_self = chat_rows.last().is_some_and(|r| r.is_self && !r.is_system);
        sync_chat_model_rc(&app.get_chat_rows(), chat_rows, |m| app.set_chat_rows(m));
        if (snap.chat_seq != *last_chat_seq || new_chat_len > prev_chat_len)
            && (was_near_bottom || newest_is_self)
        {
            app.invoke_scroll_chat_to_bottom();
        }
        *last_chat_seq = snap.chat_seq;
        *last_chat_zh = zh;
        *last_chat_dark = dark;
    }
}

pub fn sync_diagnostics(
    app: &AppWindow,
    diag: &AudioDiagnosticsSnapshot,
    meta: &DiagBarMeta,
    cache: &mut MeterCache,
) {
    let muted = meta.self_mute || meta.self_deaf;
    let level_norm = if muted || !meta.is_audio_active || diag.input_rms_db <= -54.0 {
        0.0
    } else {
        let raw = ((diag.input_rms_db + 60.0) / 60.0).clamp(0.0, 1.0);
        (raw * 50.0).round() / 50.0
    };
    let peak_norm = if muted || !meta.is_audio_active || diag.input_peak_db <= -54.0 {
        0.0
    } else {
        let raw = ((diag.input_peak_db + 60.0) / 60.0).clamp(0.0, 1.0);
        (raw * 50.0).round() / 50.0
    };
    let zone = if muted || !meta.is_audio_active {
        3
    } else if diag.input_rms_db >= -6.0 {
        2
    } else if diag.input_rms_db >= -20.0 {
        1
    } else {
        0
    };
    let silent_alert = meta.is_audio_active && diag.capture_silent_alert && !muted;

    let db_int = if muted || !meta.is_audio_active || diag.input_rms_db <= -54.0 {
        None
    } else {
        Some(diag.input_rms_db.clamp(-60.0, 0.0).round() as i32)
    };
    let diag_line_key = (
        meta.zh,
        meta.is_audio_active,
        meta.aec_enabled,
        diag.capture_sample_rate,
        diag.playback_sample_rate,
        diag.aec_erle_db.round() as i32,
        meta.rx_active_count,
        diag.playback_xruns,
        diag.capture_xruns,
    );
    let raw_vad_pct = (diag.vad_probability.clamp(0.0, 1.0) * 100.0).round() as u32;
    let vad_bucket = ((raw_vad_pct + 2) / 5) * 5;
    let ns_int = if diag.tx_ns_reduction_db >= 1.0 {
        diag.tx_ns_reduction_db.round() as i32
    } else {
        0
    };
    let diag_tip_key = DiagTipKey {
        zh: meta.zh,
        is_audio_active: meta.is_audio_active,
        aec_enabled: meta.aec_enabled,
        capture_sample_rate: diag.capture_sample_rate,
        capture_channels: diag.capture_channels,
        playback_sample_rate: diag.playback_sample_rate,
        playback_channels: diag.playback_channels,
        aec_erle_x10: (diag.aec_erle_db * 10.0).round() as i32,
        aec_delay_ms: diag.aec_delay_ms,
        ns_int,
        vad_bucket,
        rx_active_count: meta.rx_active_count,
        playback_xruns: diag.playback_xruns,
        capture_xruns: diag.capture_xruns,
    };

    let first = !cache.initialized;
    cache.initialized = true;

    if first || (cache.level_norm - level_norm).abs() > 0.001 {
        cache.level_norm = level_norm;
        app.set_level_norm(level_norm);
    }
    if first || (cache.peak_norm - peak_norm).abs() > 0.001 {
        cache.peak_norm = peak_norm;
        app.set_peak_norm(peak_norm);
    }
    if first || cache.zone != zone {
        cache.zone = zone;
        app.set_meter_zone(zone);
    }
    if first || cache.db_int != db_int {
        cache.db_int = db_int;
        let db_text = match db_int {
            None => "-∞ dB".to_owned(),
            Some(v) => format!("{v} dB"),
        };
        if cache.db_text != db_text {
            cache.db_text = db_text.clone();
            app.set_level_db_text(db_text.into());
        }
    }
    if first || cache.diag_line_key != Some(diag_line_key) {
        cache.diag_line_key = Some(diag_line_key);
        let diag_text = format_diag_line(
            meta.zh,
            meta.is_audio_active,
            meta.aec_enabled,
            diag,
            meta.rx_active_count,
        );
        if cache.diag_text != diag_text {
            cache.diag_text = diag_text.clone();
            app.set_diag_text(diag_text.into());
        }
    }
    if first || cache.diag_tip_key != Some(diag_tip_key) {
        cache.diag_tip_key = Some(diag_tip_key);
        let diag_tooltip = format_diag_tooltip(
            meta.zh,
            meta.is_audio_active,
            meta.aec_enabled,
            diag,
            meta.rx_active_count,
        );
        if cache.diag_tooltip != diag_tooltip {
            cache.diag_tooltip = diag_tooltip.clone();
            app.set_diag_tooltip(diag_tooltip.into());
        }
    }
    if first || cache.silent_alert != silent_alert {
        cache.silent_alert = silent_alert;
        app.set_silent_mic_alert(silent_alert);
        if silent_alert {
            app.set_silent_mic_reason(
                format_silent_mic_reason(meta.zh, diag.capture_silent_ms).into(),
            );
        } else {
            app.set_silent_mic_reason("".into());
        }
    }
}

pub fn build_context_menu_for_channel(
    snap: &UiSnapshot,
    cid: u32,
    zh: bool,
) -> (String, Vec<ContextMenuItemModel>) {
    let ch = snap.channels.get(&cid);
    let ch_name = ch.map_or_else(|| format!("#{cid}"), |c| c.name.clone());
    let listening = ch.is_some_and(|c| c.is_listening);
    let own_cid = snapshot_own_channel_id(snap);
    let mut items = vec![
        ContextMenuItemModel {
            id: SharedString::from(format!("ch:join:{cid}")),
            label: SharedString::from(tr(zh, "进入此频道", "Join Channel")),
            icon: SharedString::from("channel"),
            separator_before: false,
            checked: false,
            danger: false,
            disabled: false,
        },
        ContextMenuItemModel {
            id: SharedString::from(format!("ch:listen:{cid}")),
            label: SharedString::from(if listening {
                tr(zh, "停止旁听此频道", "Stop Listening")
            } else {
                tr(zh, "同时旁听此频道", "Listen to Channel")
            }),
            icon: SharedString::from("headset"),
            separator_before: false,
            checked: listening,
            danger: false,
            disabled: false,
        },
    ];

    if let Some(own) = own_cid
        && own != cid
    {
        let already_linked = snap
            .channels
            .get(&own)
            .is_some_and(|cur| cur.links.contains(&cid))
            || ch.is_some_and(|c| c.links.contains(&own));
        items.push(ContextMenuItemModel {
            id: SharedString::from(format!("ch:link_toggle:{cid}")),
            label: SharedString::from(if already_linked {
                tr(zh, "取消与当前频道链接", "Unlink from Current Channel")
            } else {
                tr(zh, "链接到当前频道", "Link with Current Channel")
            }),
            icon: SharedString::from("link"),
            separator_before: false,
            checked: already_linked,
            danger: false,
            disabled: false,
        });
    }

    if ch.is_some_and(|c| !c.links.is_empty()) {
        items.push(ContextMenuItemModel {
            id: SharedString::from(format!("ch:unlink_all:{cid}")),
            label: SharedString::from(tr(zh, "断开全部频道链接", "Unlink All Channels")),
            icon: SharedString::from("clear"),
            separator_before: false,
            checked: false,
            danger: true,
            disabled: false,
        });
    }

    items.extend([
        ContextMenuItemModel {
            id: SharedString::from(format!("ch:chat_ch:{cid}")),
            label: SharedString::from(tr(zh, "发消息到此频道", "Message Channel")),
            icon: SharedString::from("send"),
            separator_before: true,
            checked: false,
            danger: false,
            disabled: false,
        },
        ContextMenuItemModel {
            id: SharedString::from(format!("ch:chat_tree:{cid}")),
            label: SharedString::from(tr(zh, "发消息到子树", "Message Subtree")),
            icon: SharedString::from("expand-all"),
            separator_before: false,
            checked: false,
            danger: false,
            disabled: false,
        },
        ContextMenuItemModel {
            id: SharedString::from(format!("ch:whisper:{cid}")),
            label: SharedString::from(tr(zh, "设为耳语目标", "Set Whisper Target")),
            icon: SharedString::from("whisper"),
            separator_before: false,
            checked: false,
            danger: false,
            disabled: false,
        },
    ]);

    if snap.server_info.is_some() {
        items.push(ContextMenuItemModel {
            id: SharedString::from(format!("ch:copy_url:{cid}")),
            label: SharedString::from(tr(zh, "复制频道链接", "Copy Channel URL")),
            icon: SharedString::from("link"),
            separator_before: false,
            checked: false,
            danger: false,
            disabled: false,
        });
    }
    let has_children = snap
        .channels
        .values()
        .any(|c| c.parent == Some(cid) && c.id != cid)
        || snap.users.values().any(|u| u.channel_id == cid);
    if has_children && cid != 0 {
        items.push(ContextMenuItemModel {
            id: SharedString::from(format!("ch:toggle_expand:{cid}")),
            label: SharedString::from(tr(zh, "展开 / 收起子项", "Expand / Collapse")),
            icon: SharedString::from("expand-all"),
            separator_before: false,
            checked: false,
            danger: false,
            disabled: false,
        });
    }

    items.extend([
        ContextMenuItemModel {
            id: SharedString::from(format!("ch:props:{cid}")),
            label: SharedString::from(tr(zh, "频道属性与权限...", "Channel Properties & ACL...")),
            icon: SharedString::from("settings"),
            separator_before: true,
            checked: false,
            danger: false,
            disabled: false,
        },
        ContextMenuItemModel {
            id: SharedString::from(format!("ch:sub:{cid}")),
            label: SharedString::from(tr(zh, "新建子频道...", "Create Subchannel...")),
            icon: SharedString::from("expand-all"),
            separator_before: false,
            checked: false,
            danger: false,
            disabled: false,
        },
    ]);

    let mut added_ca_sep = false;
    for ca in &snap.context_actions {
        if (ca.context & 0x02) != 0 {
            items.push(ContextMenuItemModel {
                id: SharedString::from(format!("ca:ch:{cid}:{}", ca.action)),
                label: SharedString::from(ca.text.as_str()),
                icon: SharedString::from("server"),
                separator_before: !added_ca_sep,
                checked: false,
                danger: false,
                disabled: false,
            });
            added_ca_sep = true;
        }
    }

    if cid != 0 {
        items.push(ContextMenuItemModel {
            id: SharedString::from(format!("ch:del:{cid}")),
            label: SharedString::from(tr(zh, "删除频道", "Delete Channel")),
            icon: SharedString::from("clear"),
            separator_before: true,
            checked: false,
            danger: true,
            disabled: false,
        });
    }

    (format!("# {ch_name}"), items)
}

pub fn build_context_menu_for_user(
    snap: &UiSnapshot,
    sid: u32,
    zh: bool,
) -> (String, Vec<ContextMenuItemModel>) {
    let user = snap.users.get(&sid);
    let name = user.map_or_else(|| format!("Session #{sid}"), |u| u.name.clone());
    let is_self = user.is_some_and(|u| u.is_self);
    let own_cid = snapshot_own_channel_id(snap);
    let mut items = Vec::new();

    if is_self {
        let self_muted = snap.self_mute || user.is_some_and(|u| u.self_mute);
        let self_deaf = snap.self_deaf || user.is_some_and(|u| u.self_deaf);
        items.push(ContextMenuItemModel {
            id: SharedString::from(format!("u:self_mute:{sid}")),
            label: SharedString::from(tr(zh, "静音麦克风", "Mute Self")),
            icon: SharedString::from(if self_muted { "mic-off" } else { "mic" }),
            separator_before: false,
            checked: self_muted,
            danger: false,
            disabled: false,
        });
        items.push(ContextMenuItemModel {
            id: SharedString::from(format!("u:self_deaf:{sid}")),
            label: SharedString::from(tr(zh, "拒听音频", "Deafen Self")),
            icon: SharedString::from(if self_deaf { "headset-off" } else { "headset" }),
            separator_before: false,
            checked: self_deaf,
            danger: false,
            disabled: false,
        });
        items.push(ContextMenuItemModel {
            id: SharedString::from(format!("u:self_comment:{sid}")),
            label: SharedString::from(tr(zh, "个人签名...", "Personal Comment...")),
            icon: SharedString::from("note"),
            separator_before: true,
            checked: false,
            danger: false,
            disabled: false,
        });
        if user.is_some_and(|u| u.user_id.is_none()) {
            items.push(ContextMenuItemModel {
                id: SharedString::from(format!("u:self_register:{sid}")),
                label: SharedString::from(tr(zh, "向服务器注册账号", "Register Self")),
                icon: SharedString::from("check"),
                separator_before: false,
                checked: false,
                danger: false,
                disabled: false,
            });
        }
        items.push(ContextMenuItemModel {
            id: SharedString::from(format!("u:stats:{sid}")),
            label: SharedString::from(tr(zh, "连接与通话统计...", "Connection & Voice Stats...")),
            icon: SharedString::from("server"),
            separator_before: true,
            checked: false,
            danger: false,
            disabled: false,
        });
        return (name, items);
    }

    items.push(ContextMenuItemModel {
        id: SharedString::from(format!("u:dm:{sid}")),
        label: SharedString::from(tr(zh, "发送私聊消息 (DM)", "Send Direct Message")),
        icon: SharedString::from("send"),
        separator_before: false,
        checked: false,
        danger: false,
        disabled: false,
    });
    items.push(ContextMenuItemModel {
        id: SharedString::from(format!("u:whisper:{sid}")),
        label: SharedString::from(tr(zh, "向此人耳语 (Whisper)", "Whisper to User")),
        icon: SharedString::from("whisper"),
        separator_before: false,
        checked: false,
        danger: false,
        disabled: false,
    });
    items.push(ContextMenuItemModel {
        id: SharedString::from(format!("u:props:{sid}")),
        label: SharedString::from(tr(zh, "用户属性与管理...", "User Properties & Admin...")),
        icon: SharedString::from("user"),
        separator_before: false,
        checked: false,
        danger: false,
        disabled: false,
    });

    if let Some(u) = user {
        if let Some(oc) = own_cid
            && oc != u.channel_id
        {
            items.push(ContextMenuItemModel {
                id: SharedString::from(format!("u:pull_here:{sid}")),
                label: SharedString::from(tr(zh, "拉到当前频道", "Move to My Channel")),
                icon: SharedString::from("channel"),
                separator_before: true,
                checked: false,
                danger: false,
                disabled: false,
            });
            items.push(ContextMenuItemModel {
                id: SharedString::from(format!("u:join_their_ch:{sid}")),
                label: SharedString::from(tr(zh, "进入所在频道", "Join User's Channel")),
                icon: SharedString::from("connect"),
                separator_before: false,
                checked: false,
                danger: false,
                disabled: false,
            });
        }
        items.push(ContextMenuItemModel {
            id: SharedString::from(format!("u:mute:{sid}")),
            label: SharedString::from(tr(zh, "本地静音", "Local Mute")),
            icon: SharedString::from("volume-off"),
            separator_before: true,
            checked: u.prefs.local_mute,
            danger: false,
            disabled: false,
        });
        items.push(ContextMenuItemModel {
            id: SharedString::from(format!("u:prio:{sid}")),
            label: SharedString::from(tr(zh, "优先发言人 (压低他人)", "Priority Speaker")),
            icon: SharedString::from("star"),
            separator_before: false,
            checked: u.prefs.local_priority,
            danger: false,
            disabled: false,
        });
        items.push(ContextMenuItemModel {
            id: SharedString::from(format!("u:lufs:{sid}")),
            label: SharedString::from(tr(zh, "舒适自动均衡 (LUFS)", "Comfort Auto-Level")),
            icon: SharedString::from("check"),
            separator_before: false,
            checked: u.prefs.gated_lufs_enabled,
            danger: false,
            disabled: false,
        });
        let ns_mode_name = match u.prefs.ns_mode {
            UserRxNsOverride::FollowGlobal => tr(zh, "跟随全局", "Follow Global"),
            UserRxNsOverride::ForceDeepFilter => tr(zh, "DeepFilterNet3 (AI)", "DeepFilterNet3 (AI)"),
            UserRxNsOverride::Off => tr(zh, "强制关闭", "Force Off"),
        };
        items.push(ContextMenuItemModel {
            id: SharedString::from(format!("u:ns:{sid}")),
            label: SharedString::from(if zh {
                format!("接收降噪: {ns_mode_name}")
            } else {
                format!("RX Noise Supp: {ns_mode_name}")
            }),
            icon: SharedString::from("mic"),
            separator_before: false,
            checked: u.prefs.ns_mode == UserRxNsOverride::ForceDeepFilter,
            danger: false,
            disabled: false,
        });
        items.push(ContextMenuItemModel {
            id: SharedString::from(format!("u:ignore:{sid}")),
            label: SharedString::from(tr(zh, "屏蔽文字消息", "Ignore Messages")),
            icon: SharedString::from("block"),
            separator_before: false,
            checked: u.ignore_messages,
            danger: false,
            disabled: false,
        });
        items.push(ContextMenuItemModel {
            id: SharedString::from(format!("u:reset_lufs:{sid}")),
            label: SharedString::from(tr(zh, "重置 LUFS 自适应增益", "Reset LUFS Gain")),
            icon: SharedString::from("refresh"),
            separator_before: false,
            checked: false,
            danger: false,
            disabled: false,
        });
    }

    if let Some(u) = user {
        items.push(ContextMenuItemModel {
            id: SharedString::from(format!("u:srv_mute:{sid}")),
            label: SharedString::from(tr(zh, "服务器静音", "Server Mute")),
            icon: SharedString::from("mic-off"),
            separator_before: true,
            checked: u.server_mute,
            danger: false,
            disabled: false,
        });
        items.push(ContextMenuItemModel {
            id: SharedString::from(format!("u:srv_deaf:{sid}")),
            label: SharedString::from(tr(zh, "服务器拒听", "Server Deafen")),
            icon: SharedString::from("headset-off"),
            separator_before: false,
            checked: u.server_deaf,
            danger: false,
            disabled: false,
        });
        items.push(ContextMenuItemModel {
            id: SharedString::from(format!("u:srv_prio:{sid}")),
            label: SharedString::from(tr(zh, "服务器优先发言", "Server Priority Speaker")),
            icon: SharedString::from("star"),
            separator_before: false,
            checked: u.server_priority,
            danger: false,
            disabled: false,
        });
        if u.user_id.is_none() {
            items.push(ContextMenuItemModel {
                id: SharedString::from(format!("u:register:{sid}")),
                label: SharedString::from(tr(zh, "注册此成员", "Register User")),
                icon: SharedString::from("shield"),
                separator_before: false,
                checked: false,
                danger: false,
                disabled: false,
            });
        }
        if user_comment_key_sig(u).is_some() {
            items.push(ContextMenuItemModel {
                id: SharedString::from(format!("u:reset_comment:{sid}")),
                label: SharedString::from(tr(zh, "清空对方签名", "Reset Comment")),
                icon: SharedString::from("clear"),
                separator_before: false,
                checked: false,
                danger: true,
                disabled: false,
            });
        }
        if u.avatar.is_some() || u.texture_hash.is_some() {
            items.push(ContextMenuItemModel {
                id: SharedString::from(format!("u:remove_avatar:{sid}")),
                label: SharedString::from(tr(zh, "清除对方头像", "Remove Avatar")),
                icon: SharedString::from("clear"),
                separator_before: false,
                checked: false,
                danger: true,
                disabled: false,
            });
        }
    }

    let mut added_ca_sep = false;
    for ca in &snap.context_actions {
        if (ca.context & 0x04) != 0 {
            items.push(ContextMenuItemModel {
                id: SharedString::from(format!("ca:u:{sid}:{}", ca.action)),
                label: SharedString::from(ca.text.as_str()),
                icon: SharedString::from("server"),
                separator_before: !added_ca_sep,
                checked: false,
                danger: false,
                disabled: false,
            });
            added_ca_sep = true;
        }
    }

    (name, items)
}

fn build_context_menu_for_bookmark(
    cfg: &AppConfig,
    idx: usize,
    zh: bool,
) -> (String, Vec<ContextMenuItemModel>) {
    let title = cfg
        .servers
        .get(idx)
        .map_or_else(|| format!("Bookmark #{idx}"), |s| s.name.clone());
    let items = vec![
        ContextMenuItemModel {
            id: SharedString::from(format!("bm:connect:{idx}")),
            label: SharedString::from(tr(zh, "立即连接此服务器", "Connect Now")),
            icon: SharedString::from("connect"),
            separator_before: false,
            checked: false,
            danger: false,
            disabled: false,
        },
        ContextMenuItemModel {
            id: SharedString::from(format!("bm:fill:{idx}")),
            label: SharedString::from(tr(zh, "填充到连接表单", "Edit in Form")),
            icon: SharedString::from("settings"),
            separator_before: false,
            checked: false,
            danger: false,
            disabled: false,
        },
        ContextMenuItemModel {
            id: SharedString::from(format!("bm:ping:{idx}")),
            label: SharedString::from(tr(zh, "重新测试延迟", "Ping Server")),
            icon: SharedString::from("refresh"),
            separator_before: true,
            checked: false,
            danger: false,
            disabled: false,
        },
        ContextMenuItemModel {
            id: SharedString::from(format!("bm:del:{idx}")),
            label: SharedString::from(tr(zh, "删除书签", "Delete Bookmark")),
            icon: SharedString::from("clear"),
            separator_before: true,
            checked: false,
            danger: true,
            disabled: false,
        },
    ];
    (title, items)
}

impl UiRuntime {
    pub fn is_synced_version(&self, ver: u64) -> bool {
        self.last_synced_version.get() == ver
    }

    pub fn mark_synced_version(&self, ver: u64) {
        self.last_synced_version.set(ver);
    }

    pub fn apply_captured_ptt_key(&self, app: &AppWindow, captured: Option<PttKeyBind>) {
        let slot = app.get_set_hotkey_capture_slot();
        if let Some(bind) = captured {
            let zh = app.global::<crate::I18n>().get_zh();
            let mut st = self.state.borrow_mut();
            if (1..=5).contains(&slot) {
                apply_captured_shortcut_bind(app, &mut st.settings_choices, slot, bind, zh);
            } else {
                crate::ui_modals::apply_captured_ptt_bind(app, &mut st.settings_choices, bind);
            }
        } else {
            app.set_set_ptt_capturing(false);
            app.set_set_hotkey_capture_slot(-1);
        }
    }

    pub fn refresh_from_core(&self, app: &AppWindow) {
        let (ver, snap, cfg, active, cfg_dir) = {
            let c = self.core.borrow();
            let ver = c.snapshot_version();
            (
                ver,
                c.snapshot(),
                c.config_copy(),
                c.is_audio_active(),
                c.config_dir().to_path_buf(),
            )
        };
        self.refresh_from_core_with(app, &snap, &cfg, active, &cfg_dir);
        self.mark_synced_version(ver);
    }

    pub fn refresh_from_core_with(
        &self,
        app: &AppWindow,
        snap: &UiSnapshot,
        cfg: &AppConfig,
        active: bool,
        cfg_dir: &std::path::Path,
    ) {
        let zh = is_zh(cfg.ui.language);
        let dark = matches!(cfg.ui.theme, UiTheme::Dark);
        if app.get_set_theme_dark() != dark {
            app.invoke_apply_theme(dark);
        }
        if app.get_set_lang_zh() != zh {
            app.invoke_apply_language(zh);
        }
        if app.get_set_minimize_tray() != cfg.ui.minimize_to_tray {
            app.set_set_minimize_tray(cfg.ui.minimize_to_tray);
        }
        // Footer speaking-mode dropdown + About dialog
        let tx_idx = match cfg.audio.transmit_mode {
            ConfigTransmitMode::PushToTalk => 0,
            ConfigTransmitMode::Continuous => 2,
            _ => 1,
        };
        if app.get_tx_mode_idx() != tx_idx {
            app.set_tx_mode_idx(tx_idx);
        }
        let ptt_name = crate::ui_modals::ptt_key_label(cfg.audio.ptt_key);
        if app.get_ptt_key_name().as_str() != ptt_name.as_str() {
            app.set_ptt_key_name(ptt_name.into());
        }
        if app.get_app_version().is_empty() {
            app.set_app_version(env!("CARGO_PKG_VERSION").into());
        }

        let mut missing_tex = Vec::new();
        {
            let mut st = self.state.borrow_mut();
            for u in snap.users.values() {
                if u.texture_hash.is_some()
                    && u.avatar.is_none()
                    && st.requested_textures.insert(u.session)
                {
                    missing_tex.push(u.session);
                }
            }
        }
        if !missing_tex.is_empty() {
            self.core.borrow().send(CoreCommand::RequestBlobs {
                texture_sessions: missing_tex,
                comment_sessions: Vec::new(),
                channel_descriptions: Vec::new(),
            });
        }

        if let Some(prompt) = &snap.pending_tofu {
            let need_open = {
                let mut st = self.state.borrow_mut();
                if st.answered_tofu_id != Some(prompt.id) && st.pending_tofu_id != Some(prompt.id) {
                    st.pending_tofu_id = Some(prompt.id);
                    true
                } else {
                    false
                }
            };
            if need_open {
                open_tofu_modal(app, prompt);
            }
        } else {
            {
                let mut st = self.state.borrow_mut();
                st.pending_tofu_id = None;
                st.answered_tofu_id = None;
            }
            if app.get_active_modal() == "tofu" {
                app.set_active_modal("".into());
            }
        }

        let connected_now = matches!(snap.status, mumble_core::ConnectionStatus::Connected { .. });
        let (collapsed, selected, filter, chat_target, recently_created, mut meta) = {
            let mut st = self.state.borrow_mut();
            if !connected_now {
                if st.was_connected {
                    st.collapsed_channels.clear();
                    st.selected = None;
                    st.requested_textures.clear();
                    st.recently_created_channels.clear();
                    st.prev_channel_ids.clear();
                    st.hover_note = None;
                    st.context_target = None;
                    st.last_acl_snapshot = None;
                    st.last_acl_seq = 0;
                    st.last_acl_names_len = 0;
                    st.editing_acl = None;
                    st.last_ban_seq = 0;
                    st.bans_dirty = false;
                    st.own_comment_dirty = false;
                    st.own_comment_loaded_src = None;
                    st.edit_parent_ids.clear();
                    app.set_ctx_menu_open(false);
                    app.set_tree_drag_active(false);
                    app.set_tree_drag_target_channel_id(-1);
                    app.set_tree_drag_valid(false);
                    app.set_tree_drag_action_text("".into());
                    app.global::<RichHover>().invoke_hide();
                }
                st.was_connected = false;
            } else {
                st.collapsed_channels
                    .retain(|cid| snap.channels.contains_key(cid));
                st.recently_created_channels
                    .retain(|cid| snap.channels.contains_key(cid));
                if let Some((is_ch, id)) = st.selected {
                    let exists = if is_ch {
                        snap.channels.contains_key(&id)
                    } else {
                        snap.users.contains_key(&id)
                    };
                    if !exists {
                        st.selected = None;
                    }
                }
                if st.was_connected && !st.prev_channel_ids.is_empty() {
                    for (&cid, ch) in &snap.channels {
                        if !st.prev_channel_ids.contains(&cid) && ch.user_count == 0 {
                            st.recently_created_channels.insert(cid);
                        }
                    }
                }
                st.prev_channel_ids = snap.channels.keys().copied().collect();
                st.was_connected = true;
            }

            if app.get_ctx_menu_open()
                && let Some(tgt) = st.context_target
            {
                let stale_ctx = match tgt {
                    ContextMenuTarget::Channel(cid) => !snap.channels.contains_key(&cid),
                    ContextMenuTarget::User(sid) => !snap.users.contains_key(&sid),
                    ContextMenuTarget::Bookmark(_) => false,
                };
                if stale_ctx {
                    app.set_ctx_menu_open(false);
                    st.context_target = None;
                }
            }

            st.meta = DiagBarMeta::from_snapshot(snap, active);
            st.meta.zh = zh;
            let stale_target = !connected_now
                || match st.chat_target {
                    ChatSendTarget::CurrentChannel => false,
                    ChatSendTarget::Channel(cid) => !snap.channels.contains_key(&cid),
                    ChatSendTarget::ChannelTree(cid) => !snap.channels.contains_key(&cid),
                    ChatSendTarget::DirectUser(sid) => !snap.users.contains_key(&sid),
                };
            if stale_target {
                st.chat_target = ChatSendTarget::CurrentChannel;
            }
            (
                st.collapsed_channels.clone(),
                st.selected,
                st.tree_filter.clone(),
                st.chat_target,
                st.recently_created_channels.clone(),
                st.meta.clone(),
            )
        };
        meta.zh = zh;

        let tray_avail = app.get_tray_available();
        let dark = matches!(cfg.ui.theme, UiTheme::Dark);
        {
            let mut st = self.state.borrow_mut();
            let mut last_seq = st.last_chat_seq;
            let mut last_zh = st.last_chat_zh;
            let mut last_dark = st.last_chat_dark;
            sync_structural(
                app,
                snap,
                &collapsed,
                selected,
                tray_avail,
                &filter,
                cfg.ui.show_user_count,
                zh,
                dark,
                &cfg.seen_comments,
                &recently_created,
                &mut last_seq,
                &mut last_zh,
                &mut last_dark,
                &mut st.avatar_cache,
            );
            st.last_chat_seq = last_seq;
            st.last_chat_zh = last_zh;
            st.last_chat_dark = last_dark;
            let diag = snap.diagnostics;
            let cache = &mut st.meter_cache;
            sync_diagnostics(app, &diag, &meta, cache);
        }
        update_chat_target_ui(app, snap, chat_target, zh);

        // Live refresh active RichHover card if visible
        let active_hover = {
            let st = self.state.borrow();
            st.hover_note
                .as_ref()
                .map(|(is_ch, id, _, _, _)| (*is_ch, *id))
        };
        if let Some((is_ch, hid)) = active_hover
            && app.global::<RichHover>().get_visible()
        {
            let updated = {
                let mut st = self.state.borrow_mut();
                sync_rich_hover_from_snapshot(app, snap, is_ch, hid, zh, &mut st.avatar_cache)
            };
            if let Some((key, sig, loaded)) = updated {
                self.state.borrow_mut().hover_note = Some((is_ch, hid, key, sig, loaded));
            } else {
                self.state.borrow_mut().hover_note = None;
                app.global::<RichHover>().invoke_hide();
            }
        }

        let hotkey_suffix = |bind: Option<PttKeyBind>| -> String {
            bind.map(|b| format!(" ({})", crate::ui_modals::ptt_key_label(b)))
                .unwrap_or_default()
        };
        let mic_tip = if snap.self_mute {
            tr(zh, "取消麦克风静音", "Unmute Microphone")
        } else {
            tr(zh, "静音麦克风", "Mute Microphone")
        }
        .to_owned()
            + &hotkey_suffix(cfg.shortcuts.toggle_mute);
        let deaf_tip = if snap.self_deaf {
            tr(zh, "取消拒听", "Undeafen")
        } else {
            tr(zh, "拒听（关闭麦克风和声音）", "Deafen (Mute Mic & Audio)")
        }
        .to_owned()
            + &hotkey_suffix(cfg.shortcuts.toggle_deaf);
        let rec_tip = if snap.recording_active {
            tr(zh, "停止本地 WAV 录音", "Stop WAV Recording").to_owned()
                + &hotkey_suffix(cfg.shortcuts.toggle_record)
        } else if snap.server_info.as_ref().is_some_and(|si| !si.recording_allowed) {
            tr(zh, "当前服务器已禁止录音", "Recording disabled by server").to_owned()
        } else {
            tr(zh, "开始本地 WAV 录音", "Start WAV Recording").to_owned()
                + &hotkey_suffix(cfg.shortcuts.toggle_record)
        };
        let wh_summary = match cfg.whisper.mode {
            WhisperTargetMode::ChannelTree => {
                let cid = cfg
                    .whisper
                    .channel_id
                    .or_else(|| snapshot_own_channel_id(snap))
                    .unwrap_or(0);
                let cname = snap
                    .channels
                    .get(&cid)
                    .map_or_else(|| format!("#{cid}"), |c| c.name.clone());
                let mut extras = Vec::new();
                if cfg.whisper.include_subchannels {
                    extras.push(tr(zh, "含子频道", "+subs"));
                }
                if cfg.whisper.include_linked {
                    extras.push(tr(zh, "含链接频道", "+linked"));
                }
                if extras.is_empty() {
                    format!("# {cname}")
                } else {
                    format!("# {cname} ({})", extras.join(", "))
                }
            }
            WhisperTargetMode::Users => {
                if cfg.whisper.target_sessions.is_empty() {
                    tr(zh, "未指定用户目标", "No user targets").to_owned()
                } else {
                    let names: Vec<String> = cfg
                        .whisper
                        .target_sessions
                        .iter()
                        .map(|sid| {
                            snap.users
                                .get(sid)
                                .map_or_else(|| format!("#{sid}"), |u| u.name.clone())
                        })
                        .collect();
                    format!("@ {}", names.join(", "))
                }
            }
        };
        app.set_dock_mic_tip(mic_tip.into());
        app.set_dock_deaf_tip(deaf_tip.into());
        app.set_dock_rec_tip(rec_tip.into());
        app.set_whisper_summary(wh_summary.into());

        let modal = app.get_active_modal();
        if modal == "connect" {
            let sel_bm = self.state.borrow().selected_bookmark;
            sync_bookmarks_model(app, cfg, snap, sel_bm);
        } else if modal == "settings" {
            let in_ids: Vec<String> = snap.devices.inputs.iter().map(|d| d.id.clone()).collect();
            let out_ids: Vec<String> = snap.devices.outputs.iter().map(|d| d.id.clone()).collect();
            let devs_changed = {
                let mut st = self.state.borrow_mut();
                let had_prev = !st.last_settings_devices.0.is_empty()
                    || !st.last_settings_devices.1.is_empty();
                let changed = had_prev
                    && (st.last_settings_devices.0 != in_ids
                        || st.last_settings_devices.1 != out_ids);
                if changed || !had_prev {
                    st.last_settings_devices = (in_ids, out_ids);
                }
                changed
            };
            if devs_changed {
                app.invoke_dismiss_overlays();
            }
            sync_settings_device_models(app, &snap.devices, cfg, true);
            sync_settings_server_limits(app, cfg, snap, zh, true);
            let tse_device = tse_device_from_idx(app.get_set_tse_device_idx());
            let tse_inv = sync_tse_inventory_ui(app, cfg_dir, tse_device, zh);
            let prev_has = app.get_set_vp_has_profile();
            let has_vp = cfg
                .audio
                .speaker_profile
                .as_ref()
                .is_some_and(mumble_core::ConfigSpeakerVoiceprint::is_valid);
            let legacy_vp = cfg
                .audio
                .speaker_profile
                .as_ref()
                .is_some_and(mumble_core::ConfigSpeakerVoiceprint::is_legacy);
            let frames = if has_vp {
                cfg.audio
                    .speaker_profile
                    .as_ref()
                    .map_or(0, |p| p.sample_frames as i32)
            } else {
                0
            };
            app.set_set_vp_has_profile(has_vp);
            app.set_set_vp_legacy(legacy_vp);
            app.set_set_vp_frames(frames);
            let vp_just_finished = {
                let mut st = self.state.borrow_mut();
                let enrolling_now = snap.diagnostics.voiceprint_enrolling;
                let finished = st.vp_enroll_seen_active && !enrolling_now;
                st.vp_enroll_seen_active = enrolling_now;
                finished
            };
            if (!prev_has || vp_just_finished) && has_vp {
                if app.get_set_vp_mode_idx() == 0 {
                    if tse_inv.is_ready_for_device(tse_device) && tse_inv.ref_wav_installed {
                        app.set_set_vp_mode_idx(2);
                        app.set_set_tse_campp_guard(false);
                    } else {
                        app.set_set_vp_mode_idx(1);
                    }
                    let choices = self.state.borrow().settings_choices.clone();
                    sync_settings_choice_labels(app, &choices, zh);
                }
                app.set_set_vp_enabled(app.get_set_vp_mode_idx() != 0);
            } else if !has_vp && app.get_set_vp_mode_idx() == 1 {
                app.set_set_vp_mode_idx(0);
                app.set_set_vp_enabled(false);
                let choices = self.state.borrow().settings_choices.clone();
                sync_settings_choice_labels(app, &choices, zh);
            }
            if vp_just_finished && has_vp {
                app.set_set_vp_thresh_pct(
                    (cfg.audio.voiceprint_threshold.clamp(
                        mumble_core::VOICEPRINT_MIN_THRESHOLD,
                        mumble_core::VOICEPRINT_MAX_THRESHOLD,
                    ) * 100.0)
                        .round(),
                );
            }
            let set_tab = app.get_set_tab();
            let mut st = self.state.borrow_mut();
            if set_tab == 1 || app.get_set_vp_enrolling() {
                sync_mic_monitor_cached(app, &snap.diagnostics, active, &mut st.mic_monitor_cache);
            }
            if set_tab == 6 {
                sync_troubleshooting_summary(app, &snap.diagnostics, active, snap, zh);
            }
            sync_settings_channel_list(app, snap, &mut st.settings_choices);
        } else if modal == "user-menu" {
            let sid = app.get_um_session() as u32;
            if let Some(u) = snap.users.get(&sid) {
                {
                    let mut st = self.state.borrow_mut();
                    sync_user_modal_live(app, snap, u, dark, &mut st.avatar_cache);
                    sync_user_modal_channel_list(app, snap, &mut st.move_channel_ids);
                }
                if u.comment_hash.is_some() && u.comment_html.is_none() {
                    request_missing_user_comment(&self.core.borrow(), snap, sid);
                }
            } else {
                app.set_active_modal("".into());
            }
        } else if modal == "channel-menu" {
            let cid = app.get_cm_id() as u32;
            if let Some(ch) = snap.channels.get(&cid) {
                {
                    let mut st = self.state.borrow_mut();
                    let UiState {
                        ref mut cm_desc_loaded_src,
                        ref mut cm_desc_images,
                        ref mut avatar_cache,
                        ref mut link_other_ids,
                        ref mut edit_parent_ids,
                        ..
                    } = *st;
                    sync_channel_modal_live(
                        app,
                        snap,
                        ch,
                        cm_desc_loaded_src,
                        cm_desc_images,
                        avatar_cache,
                    );
                    sync_channel_modal_other_list(app, snap, cid, link_other_ids);
                    sync_channel_modal_parent_list(app, snap, cid, edit_parent_ids, true);
                }
                if ch.description_hash.is_some() && ch.description_html.is_none() {
                    request_missing_channel_desc(&self.core.borrow(), snap, cid);
                }
                if let Some((_, err_msg)) = snap.acl_error.as_ref().filter(|(ecid, _)| *ecid == cid)
                {
                    let display_err = if err_msg.contains("Not connected") {
                        tr(
                            zh,
                            "未连接到服务器，无法加载权限规则。",
                            "Not connected to server; cannot load ACL rules.",
                        )
                        .to_owned()
                    } else if err_msg.contains("Write") || err_msg.contains("Permission") {
                        if zh {
                            format!("没有查看或修改该频道权限的权限（需要 Write 权限）：{err_msg}")
                        } else {
                            format!(
                                "Insufficient permission to inspect/edit ACL (Write required): {err_msg}"
                            )
                        }
                    } else if zh {
                        format!("加载权限规则失败：{err_msg}")
                    } else {
                        format!("Failed to load ACL rules: {err_msg}")
                    };
                    app.set_cm_acl_error(display_err.into());
                    {
                        let mut st = self.state.borrow_mut();
                        st.editing_acl = None;
                        st.last_acl_snapshot = None;
                    }
                    sync_acl_model_with_names(app, None, Some(snap));
                } else if let Some(acl) = snap.active_acl.as_ref().filter(|a| a.channel_id == cid) {
                    let sync_target: Option<AclView> = {
                        let mut st = self.state.borrow_mut();
                        if st.last_acl_seq != snap.acl_seq
                            || st.last_acl_snapshot.as_ref() != Some(acl)
                            || !app.get_cm_acl_loaded()
                        {
                            st.last_acl_seq = snap.acl_seq;
                            st.last_acl_snapshot = Some(acl.clone());
                            st.editing_acl = Some(acl.clone());
                            st.last_acl_names_len = snap.acl_user_names.len();
                            Some(acl.clone())
                        } else if st.last_acl_names_len != snap.acl_user_names.len() {
                            st.last_acl_names_len = snap.acl_user_names.len();
                            Some(st.editing_acl.clone().unwrap_or_else(|| acl.clone()))
                        } else {
                            None
                        }
                    };
                    if let Some(to_show) = sync_target {
                        sync_acl_model_with_names(app, Some(&to_show), Some(snap));
                    }
                }
            } else {
                app.set_active_modal("".into());
            }
        } else if modal == "server" || modal == "server-hub" {
            let (editing_bans, dirty) = {
                let mut st = self.state.borrow_mut();
                if !st.bans_dirty
                    && (st.last_ban_seq != snap.ban_list_seq
                        || st.last_ban_snapshot != snap.ban_list)
                {
                    st.last_ban_seq = snap.ban_list_seq;
                    st.last_ban_snapshot = snap.ban_list.clone();
                    st.editing_bans = snap.ban_list.clone();
                    if snap.ban_list_error.is_none() {
                        app.set_sh_ban_error("".into());
                    }
                }
                let bans = st.editing_bans.clone();
                let bans_dirty = st.bans_dirty;
                sync_server_hub_models(app, snap, &mut st.avatar_cache);
                (bans, bans_dirty)
            };
            app.set_sh_ban_dirty(dirty);
            sync_ban_list_model(app, &editing_bans);
        } else if modal == "own-comment" {
            let own_user = snap.own_session.and_then(|sid| snap.users.get(&sid));
            let loading = own_user
                .is_some_and(|u| u.comment_hash.is_some() && u.comment_html.is_none());
            let has_saved = own_user.is_some_and(|u| user_comment_key_sig(u).is_some());
            app.set_oc_loading(loading);
            app.set_oc_has_saved(has_saved);
            if let Some(own_sid) = snap.own_session
                && loading
            {
                request_missing_user_comment(&self.core.borrow(), snap, own_sid);
            } else if !loading {
                let raw_src = own_user
                    .and_then(|u| u.comment_html.as_deref().or(u.comment.as_deref()))
                    .unwrap_or_default()
                    .to_owned();
                let should_load = {
                    let mut st = self.state.borrow_mut();
                    if !st.own_comment_dirty
                        && st.own_comment_loaded_src.as_deref() != Some(raw_src.as_str())
                    {
                        st.own_comment_loaded_src = Some(raw_src.clone());
                        true
                    } else {
                        false
                    }
                };
                if should_load {
                    let mut st = self.state.borrow_mut();
                    let UiState {
                        ref mut oc_images,
                        ref mut oc_preview_images,
                        ref mut avatar_cache,
                        ..
                    } = *st;
                    populate_own_comment_editor(app, &raw_src, oc_images, avatar_cache);
                    if app.get_oc_view_mode() != 0 || app.get_oc_preview() {
                        let raw_ed = app.get_oc_text().to_string();
                        let html_mode = app.get_oc_html_mode();
                        sync_own_comment_preview(
                            app,
                            &raw_ed,
                            html_mode,
                            oc_images,
                            oc_preview_images,
                            avatar_cache,
                        );
                    }
                }
            }
        } else if modal == "detail" {
            let detail_tgt = self.state.borrow().detail_target.clone();
            if let Some((kind, id)) = detail_tgt {
                let exists = match kind.as_str() {
                    "channel" => snap.channels.contains_key(&id),
                    "user" => snap.users.contains_key(&id),
                    _ => true,
                };
                if !exists {
                    self.state.borrow_mut().detail_target = None;
                    app.set_active_modal("".into());
                } else {
                    {
                        let mut st = self.state.borrow_mut();
                        sync_detail_modal(app, snap, &kind, id, zh, &mut st.avatar_cache);
                    }
                    let c = self.core.borrow();
                    match kind.as_str() {
                        "channel" => {
                            if let Some(ch) = snap.channels.get(&id) {
                                if ch.description_hash.is_some() && ch.description_html.is_none() {
                                    request_missing_channel_desc(&c, snap, id);
                                } else if let Some((k, s)) = channel_comment_key_sig(ch)
                                    && cfg.seen_comments.get(&k).map(String::as_str)
                                        != Some(s.as_str())
                                {
                                    c.send(CoreCommand::MarkCommentSeen {
                                        key: k,
                                        signature: s,
                                    });
                                }
                            }
                        }
                        "user" => {
                            if let Some(u) = snap.users.get(&id) {
                                if u.comment_hash.is_some() && u.comment_html.is_none() {
                                    request_missing_user_comment(&c, snap, id);
                                } else if let Some((k, s)) = user_comment_key_sig(u)
                                    && cfg.seen_comments.get(&k).map(String::as_str)
                                        != Some(s.as_str())
                                {
                                    c.send(CoreCommand::MarkCommentSeen {
                                        key: k,
                                        signature: s,
                                    });
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        if app.window().is_visible() {
            let unminimized = app
                .window()
                .with_winit_window(|w| !w.is_minimized().unwrap_or(false))
                .unwrap_or(false);
            if unminimized {
                self.state.borrow_mut().window_minimized = false;
            }
        }

        self.sync_diag_timer(app, active);
    }

    pub fn sync_diag_timer(&self, app: &AppWindow, audio_active: bool) {
        let diag_now = self.core.borrow().diagnostics_snapshot();
        let (muted, mic_preview, ptt_idle, hidden_or_bg) = {
            let st = self.state.borrow();
            let idle = st.meta.transmit_mode == ConfigTransmitMode::PushToTalk
                && !diag_now.ptt_active
                && !diag_now.tx_active;
            (
                st.meta.self_mute || st.meta.self_deaf,
                st.mic_preview,
                idle,
                st.window_minimized || st.window_occluded,
            )
        };
        let modal = app.get_active_modal();
        let user_modal = modal.as_str() == "user-menu";
        let in_settings = modal.as_str() == "settings";
        let enrolling = app.get_set_vp_enrolling();
        let need_timer = (!hidden_or_bg
            && audio_active
            && ((!muted && !ptt_idle) || mic_preview || user_modal || in_settings))
            || enrolling;

        if need_timer && !self.diag_timer.running() {
            let core_tick = Rc::clone(&self.core);
            let state_tick = Rc::clone(&self.state);
            let timer_tick = Rc::clone(&self.diag_timer);
            let app_weak = app.as_weak();
            let mut tick_n: u32 = 0;
            self.diag_timer.start(
                TimerMode::Repeated,
                std::time::Duration::from_millis(60),
                move || {
                    let Some(app) = app_weak.upgrade() else {
                        timer_tick.stop();
                        return;
                    };
                    let enrolling = app.get_set_vp_enrolling();
                    let hidden_or_bg = {
                        let st = state_tick.borrow();
                        st.window_minimized || st.window_occluded
                    };
                    if hidden_or_bg && !enrolling {
                        timer_tick.stop();
                        return;
                    }
                    tick_n = tick_n.wrapping_add(1);
                    let cur_modal = app.get_active_modal();
                    let in_user_modal = cur_modal.as_str() == "user-menu";
                    let in_settings = cur_modal.as_str() == "settings";
                    let set_tab = app.get_set_tab();
                    let in_mic_tab = in_settings && set_tab == 1;
                    let in_diag_tab = in_settings && set_tab == 6;
                    let zh = app.global::<crate::I18n>().get_zh();
                    let (active, diag, user_tele, vp_profile) = {
                        let c = core_tick.borrow();
                        let active = c.is_audio_active();
                        let diag = c.diagnostics_snapshot();
                        let user_tele = if tick_n.is_multiple_of(4) && in_user_modal {
                            let sid = app.get_um_session() as u32;
                            c.with_snapshot(|snap| {
                                let global_rx_ns = snap.audio_settings.rx_denoise_strength
                                    != mumble_core::ConfigDeepFilterStrength::Off;
                                snap.users.get(&sid).map(|u| {
                                    (
                                        format_user_telemetry_i18n(u, global_rx_ns, zh),
                                        u.in_comfort_window,
                                    )
                                })
                            })
                        } else {
                            None
                        };
                        if tick_n.is_multiple_of(4) && in_diag_tab {
                            c.with_snapshot(|snap| {
                                sync_troubleshooting_summary(&app, &diag, active, snap, zh);
                            });
                        }
                        let vp_profile = if in_settings {
                            Some((
                                c.config_dir().to_path_buf(),
                                c.with_config(|cfg| {
                                    cfg.audio
                                        .speaker_profile
                                        .as_ref()
                                        .filter(|p| p.is_valid())
                                        .map(|p| {
                                            (p.sample_frames as i32, cfg.audio.voiceprint_threshold)
                                        })
                                }),
                            ))
                        } else {
                            None
                        };
                        (active, diag, user_tele, vp_profile)
                    };
                    if let Some((cfg_dir, frames_opt)) = vp_profile {
                        let finished = {
                            let mut st = state_tick.borrow_mut();
                            let prev = st.vp_enroll_seen_active;
                            st.vp_enroll_seen_active = diag.voiceprint_enrolling;
                            prev && !diag.voiceprint_enrolling
                        };
                        if finished && let Some((frames, thresh)) = frames_opt {
                            let tse_device = tse_device_from_idx(app.get_set_tse_device_idx());
                            let tse_inv = sync_tse_inventory_ui(&app, &cfg_dir, tse_device, zh);
                            app.set_set_vp_has_profile(true);
                            app.set_set_vp_legacy(false);
                            app.set_set_vp_frames(frames);
                            if app.get_set_vp_mode_idx() == 0 {
                                if tse_inv.is_ready_for_device(tse_device)
                                    && tse_inv.ref_wav_installed
                                {
                                    app.set_set_vp_mode_idx(2);
                                    app.set_set_tse_campp_guard(false);
                                } else {
                                    app.set_set_vp_mode_idx(1);
                                }
                                let choices = state_tick.borrow().settings_choices.clone();
                                sync_settings_choice_labels(&app, &choices, zh);
                            }
                            app.set_set_vp_enabled(app.get_set_vp_mode_idx() != 0);
                            app.set_set_vp_thresh_pct(
                                (thresh.clamp(
                                    mumble_core::VOICEPRINT_MIN_THRESHOLD,
                                    mumble_core::VOICEPRINT_MAX_THRESHOLD,
                                ) * 100.0)
                                    .round(),
                            );
                            if active {
                                let c = core_tick.borrow();
                                let base_audio = c.with_config(|cfg| cfg.audio.clone());
                                let audio = read_audio_preview_from_ui(&app, &base_audio);
                                state_tick.borrow_mut().last_preview_audio = Some(audio.clone());
                                c.send(CoreCommand::PreviewAudioSettings(audio));
                            } else {
                                state_tick.borrow_mut().last_preview_audio = None;
                            }
                        }
                    }
                    if in_mic_tab || enrolling {
                        let mut st = state_tick.borrow_mut();
                        sync_mic_monitor_cached(&app, &diag, active, &mut st.mic_monitor_cache);
                    }
                    if let Some((tele_str, in_window)) = user_tele {
                        let mut st = state_tick.borrow_mut();
                        if st.last_um_telemetry != tele_str {
                            st.last_um_telemetry = tele_str.clone();
                            app.set_um_telemetry(tele_str.into());
                        }
                        if st.last_um_in_comfort != in_window {
                            st.last_um_in_comfort = in_window;
                            app.set_um_in_comfort_window(in_window);
                        }
                    }
                    let update_main_diag =
                        in_mic_tab || in_user_modal || in_diag_tab || enrolling || tick_n.is_multiple_of(2);
                    let keep_running = {
                        let mut st = state_tick.borrow_mut();
                        st.meta.is_audio_active = active;
                        let meta = st.meta.clone();
                        if update_main_diag {
                            sync_diagnostics(&app, &diag, &meta, &mut st.meter_cache);
                        }
                        let is_muted = meta.self_mute || meta.self_deaf;
                        let ptt_idle = meta.transmit_mode == ConfigTransmitMode::PushToTalk
                            && !diag.ptt_active
                            && !diag.tx_active;
                        (!(st.window_minimized || st.window_occluded)
                            && active
                            && ((!is_muted && !ptt_idle)
                                || st.mic_preview
                                || in_user_modal
                                || in_settings))
                            || app.get_set_vp_enrolling()
                    };
                    if !keep_running {
                        timer_tick.stop();
                    }
                },
            );
        } else if !need_timer && self.diag_timer.running() {
            {
                let mut st = self.state.borrow_mut();
                st.meta.is_audio_active = audio_active;
                if !hidden_or_bg {
                    let meta = st.meta.clone();
                    sync_diagnostics(app, &diag_now, &meta, &mut st.meter_cache);
                }
            }
            self.diag_timer.stop();
        }
    }

    pub fn cleanup_settings_modal_on_dismiss(&self, app: Option<&AppWindow>) {
        if let Some(a) = app {
            a.set_set_applied_notice("".into());
            if a.get_set_ptt_capturing() || a.get_set_hotkey_capture_slot() >= 0 {
                a.set_set_ptt_capturing(false);
                a.set_set_hotkey_capture_slot(-1);
                (self.on_set_ptt_capture)(false);
            }
        } else {
            (self.on_set_ptt_capture)(false);
        }
        let ui_enrolling = app.is_some_and(|a| a.get_set_vp_enrolling());
        let core_enrolling = self.core.borrow().diagnostics_snapshot().voiceprint_enrolling;
        if ui_enrolling || core_enrolling {
            if let Some(a) = app {
                a.set_set_vp_enrolling(false);
                a.set_set_vp_enroll_pct(0.0);
            }
            self.core.borrow().send(CoreCommand::CancelVoiceprintEnroll);
        }
        let (was_preview, was_loopback, orig_snap) = {
            let mut st = self.state.borrow_mut();
            let p = st.mic_preview;
            let l = st.loopback_test;
            st.mic_preview = false;
            st.loopback_test = false;
            st.last_preview_audio = None;
            st.vp_enroll_seen_active = false;
            st.pending_custom_cues.clear();
            (p, l, st.settings_snapshot_before_open.take())
        };
        if was_preview {
            if let Some(a) = app {
                a.set_set_mic_preview(false);
            }
            self.core.borrow().send(CoreCommand::SetAudioPreview(false));
        }
        if was_loopback {
            if let Some(a) = app {
                a.set_set_loopback_test(false);
            }
            self.core.borrow().send(CoreCommand::SetLoopbackTest(false));
        }
        if let Some(prev) = orig_snap {
            let c = self.core.borrow();
            let cur_cfg = c.config_copy();
            if cur_cfg.ui.theme != prev.theme || cur_cfg.ui.language != prev.language {
                c.update_ui_settings(|cfg_mut| {
                    cfg_mut.ui.theme = prev.theme;
                    cfg_mut.ui.language = prev.language;
                });
            }
            let profile_changed = cur_cfg.audio.speaker_profile != prev.audio.speaker_profile;
            let mut revert_audio = prev.audio;
            revert_audio.speaker_profile = cur_cfg.audio.speaker_profile.clone();
            revert_audio.voiceprint_calib_version = cur_cfg.audio.voiceprint_calib_version;
            if profile_changed {
                revert_audio.voiceprint_threshold = cur_cfg.audio.voiceprint_threshold;
            }
            let eff_mode = cur_cfg.audio.effective_voiceprint_mode();
            if cur_cfg
                .audio
                .speaker_profile
                .as_ref()
                .is_some_and(mumble_core::ConfigSpeakerVoiceprint::is_valid)
            {
                revert_audio.set_voiceprint_mode(eff_mode);
            } else if eff_mode == ConfigVoiceprintMode::CausalTse {
                revert_audio.set_voiceprint_mode(ConfigVoiceprintMode::CausalTse);
            } else {
                revert_audio.set_voiceprint_mode(ConfigVoiceprintMode::Off);
            }
            let orig_vol = revert_audio.master_volume;
            c.send(CoreCommand::PreviewAudioSettings(revert_audio));
            let orig_pct = (orig_vol * 100.0).round();
            let ui_vol_diff = app.is_some_and(|a| (a.get_master_vol_pct() - orig_pct).abs() > 0.5);
            if (cur_cfg.audio.master_volume - orig_vol).abs() > f32::EPSILON || ui_vol_diff {
                c.set_master_volume_live(orig_vol);
                c.send(CoreCommand::SetMasterVolume(orig_vol));
                if let Some(a) = app {
                    a.set_master_vol_pct(orig_pct);
                }
            }
            drop(c);
            if let Some(a) = app {
                self.refresh_from_core(a);
            }
        }
    }

    pub fn stop_timers_and_preview(&self) {
        self.diag_timer.stop();
        if let Some(flag) = self.state.borrow().tse_download_cancel.as_ref() {
            flag.store(true, Ordering::Relaxed);
        }
        let app_opt = self.app_weak.upgrade();
        self.cleanup_settings_modal_on_dismiss(app_opt.as_ref());
    }
}

fn open_own_comment_modal(
    app: &AppWindow,
    core: &Rc<RefCell<CoreEngine>>,
    rt: &Rc<UiRuntime>,
) {
    let c = core.borrow();
    c.with_snapshot(|snap| {
        let own_user = snap.own_session.and_then(|sid| snap.users.get(&sid));
        let loading = own_user
            .is_some_and(|u| u.comment_hash.is_some() && u.comment_html.is_none());
        let has_saved = own_user.is_some_and(|u| user_comment_key_sig(u).is_some());
        if let Some(sid) = snap.own_session
            && loading
        {
            request_missing_user_comment(&c, snap, sid);
        }
        app.set_oc_loading(loading);
        app.set_oc_has_saved(has_saved);
        app.set_oc_view_mode(0);
        app.set_oc_preview(false);
        app.set_oc_notice("".into());
        app.set_oc_error("".into());
        app.set_oc_scroll_y(0.0);
        sync_model_rc(&app.get_oc_preview_blocks(), Vec::new(), |m| {
            app.set_oc_preview_blocks(m)
        });
        let mut st = rt.state.borrow_mut();
        st.own_comment_dirty = false;
        st.oc_preview_images.clear();
        if loading {
            st.own_comment_loaded_src = None;
            st.oc_images.clear();
            sync_model_rc(&app.get_oc_images(), Vec::new(), |m| app.set_oc_images(m));
            app.set_oc_html_mode(false);
            app.set_oc_text("".into());
            let zh = app.global::<crate::I18n>().get_zh();
            sync_own_comment_status(app, 0, zh);
        } else {
            let raw_src = own_user
                .and_then(|u| u.comment_html.as_deref().or(u.comment.as_deref()))
                .unwrap_or_default();
            st.own_comment_loaded_src = Some(raw_src.to_owned());
            let UiState {
                ref mut oc_images,
                ref mut avatar_cache,
                ..
            } = *st;
            populate_own_comment_editor(app, raw_src, oc_images, avatar_cache);
        }
    });
    app.invoke_dismiss_overlays();
    app.set_active_modal("own-comment".into());
}

fn open_server_hub_at_tab(
    app: &AppWindow,
    core: &Rc<RefCell<CoreEngine>>,
    rt: &Rc<UiRuntime>,
    tab: i32,
) {
    let clamped = tab.clamp(0, 4);
    let c = core.borrow();
    c.with_snapshot(|snap| {
        {
            let mut st = rt.state.borrow_mut();
            st.bans_dirty = false;
            st.last_ban_snapshot = snap.ban_list.clone();
            st.last_ban_seq = if clamped == 2 { 0 } else { snap.ban_list_seq };
            st.editing_bans = snap.ban_list.clone();
            open_server_hub_modal_tab(app, snap, clamped, &mut st.avatar_cache);
        }
        if clamped == 2 {
            c.send(CoreCommand::QueryBanList);
        } else if clamped == 3
            || (clamped == 0
                && snap.root_permissions.is_some_and(|p| (p & 0x4_0000) != 0)
                && !snap.registered_users_loaded
                && !snap.registered_users_loading)
        {
            c.send(CoreCommand::QueryUserList);
        }
    });
}

fn copy_server_url_from_snap(snap: &UiSnapshot) -> Option<String> {
    let si = snap.server_info.as_ref()?;
    let url = build_mumble_url(&si.host, si.port, &[]);
    let _ = write_clipboard_text(&url);
    Some(url)
}

fn copy_channel_url_from_snap(snap: &UiSnapshot, cid: u32) -> Option<String> {
    let si = snap.server_info.as_ref()?;
    let path_owned = channel_ancestry_path(snap, cid);
    let path_refs: Vec<&str> = path_owned.iter().map(String::as_str).collect();
    let url = build_mumble_url(&si.host, si.port, &path_refs);
    let _ = write_clipboard_text(&url);
    Some(url)
}

pub fn bind_app_window(
    app: &AppWindow,
    core: Rc<RefCell<CoreEngine>>,
    hooks: UiHostHooks,
) -> Rc<UiRuntime> {
    let runtime = Rc::new(UiRuntime {
        core: Rc::clone(&core),
        state: Rc::new(RefCell::new(UiState::default())),
        diag_timer: Rc::new(Timer::default()),
        last_synced_version: std::cell::Cell::new(u64::MAX),
        on_set_ptt_capture: Rc::clone(&hooks.on_set_ptt_capture),
        app_weak: app.as_weak(),
    });

    app.set_tray_available(hooks.tray_available);
    {
        let cfg = core.borrow().config_copy();
        app.invoke_apply_theme(matches!(cfg.ui.theme, UiTheme::Dark));
        app.invoke_apply_language(is_zh(cfg.ui.language));
        app.set_compact_mode(cfg.ui.compact_mode);
        app.set_hide_empty_channels(cfg.ui.hide_empty_channels);
        app.set_splitter_ratio(cfg.ui.splitter_ratio.clamp(0.15, 0.85));
    }

    {
        let core = Rc::clone(&core);
        app.on_splitter_ratio_changed(move |ratio| {
            let r = ratio.clamp(0.15, 0.85);
            core.borrow().update_ui_settings(|cfg| {
                cfg.ui.splitter_ratio = r;
            });
        });
    }

    // ---- Top Bar & Theme / Language / Tray ----
    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_open_connect(move || {
            let Some(app) = app_w.upgrade() else { return };
            let cfg = {
                let c = core.borrow();
                let cfg = c.config_copy();
                let targets: Vec<(String, u16)> =
                    cfg.servers.iter().map(|s| (s.host.clone(), s.port)).collect();
                if !targets.is_empty() {
                    c.send(CoreCommand::PingServers(targets));
                }
                cfg
            };
            rt.state.borrow_mut().selected_bookmark = (!cfg.servers.is_empty()).then_some(0);
            core.borrow().with_snapshot(|snap| {
                open_connect_modal(&app, &cfg, snap);
            });
        });
    }

    {
        let core = Rc::clone(&core);
        app.on_disconnect_clicked(move || {
            core.borrow().send(CoreCommand::Disconnect);
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        let data_info_open = hooks.data_dir_info.clone();
        app.on_open_settings(move || {
            let Some(app) = app_w.upgrade() else { return };
            let c = core.borrow();
            let cfg = c.config_copy();
            let diag = c.diagnostics_snapshot();
            let active = c.is_audio_active();
            let cfg_dir = c.config_dir().to_path_buf();
            let (choices, dev_sig) = c.with_snapshot(|snap| {
                let choices = open_settings_modal(&app, &cfg, &snap.devices, snap, &cfg_dir);
                sync_troubleshooting_summary(&app, &diag, active, snap, is_zh(cfg.ui.language));
                let sig = (
                    snap.devices.inputs.iter().map(|d| d.id.clone()).collect(),
                    snap.devices.outputs.iter().map(|d| d.id.clone()).collect(),
                );
                (choices, sig)
            });
            let data_info = data_info_open.clone();
            let zh_cur = is_zh(cfg.ui.language);
            let mut st = rt.state.borrow_mut();
            let eff_portable = st.portable_pending_mode.unwrap_or(data_info.portable);
            let needs_restart = st
                .portable_pending_mode
                .is_some_and(|p| p != data_info.portable);
            app.set_set_data_dir_path(data_info.path.display().to_string().into());
            app.set_set_portable_mode(eff_portable);
            app.set_set_portable_can_switch(data_info.exe_dir.is_some());
            app.set_set_portable_needs_restart(needs_restart);
            if !needs_restart {
                app.set_set_portable_status("".into());
                app.set_set_portable_status_error(false);
            } else {
                app.set_set_portable_status(
                    tr(
                        zh_cur,
                        "已切换并完成数据迁移，重启 Rustle 后生效。",
                        "Switched and migrated data. Restart Rustle to apply.",
                    )
                    .into(),
                );
                app.set_set_portable_status_error(false);
            }
            let prev_mumble_handler = app.get_set_mumble_url_handler();
            st.settings_choices = choices;
            st.pending_custom_cues = cfg.audio.custom_cue_paths.clone();
            st.mic_monitor_cache = MicMonitorCache::default();
            st.last_preview_audio = None;
            st.vp_enroll_seen_active = diag.voiceprint_enrolling;
            st.last_settings_devices = dev_sig;
            st.settings_snapshot_before_open = Some(SettingsOpenSnapshot {
                theme: cfg.ui.theme,
                language: cfg.ui.language,
                audio: cfg.audio.clone(),
                launch_at_startup: cfg.ui.launch_at_startup,
                start_minimized_to_tray: cfg.ui.start_minimized_to_tray,
                mumble_url_handler: prev_mumble_handler,
            });
            drop(st);
            drop(c);
            rt.sync_diag_timer(&app, active);
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_open_server_hub(move || {
            let Some(app) = app_w.upgrade() else { return };
            open_server_hub_at_tab(&app, &core, &rt, 0);
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_open_server_hub_tab(move |tab| {
            let Some(app) = app_w.upgrade() else { return };
            open_server_hub_at_tab(&app, &core, &rt, tab);
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_status_pill_clicked(move || {
            let Some(app) = app_w.upgrade() else { return };
            if app.get_connected() {
                open_server_hub_at_tab(&app, &core, &rt, 0);
            } else {
                app.invoke_open_connect();
            }
        });
    }

    {
        let rt = Rc::clone(&runtime);
        let hide_cb = Rc::clone(&hooks.on_hide_to_tray);
        app.on_minimize_to_tray(move || {
            rt.stop_timers_and_preview();
            hide_cb();
        });
    }

    {
        let rt = Rc::clone(&runtime);
        let quit_cb = Rc::clone(&hooks.on_quit);
        app.on_quit_app(move || {
            rt.stop_timers_and_preview();
            quit_cb();
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_open_self_stats(move || {
            let Some(app) = app_w.upgrade() else { return };
            let active = {
                let c = core.borrow();
                let dark = c.with_config(|cfg| matches!(cfg.ui.theme, UiTheme::Dark));
                let active = c.is_audio_active();
                c.with_snapshot(|snap| {
                    if let Some(sid) = snap.own_session
                        && let Some(u) = snap.users.get(&sid)
                    {
                        let move_ids = {
                            let mut st = rt.state.borrow_mut();
                            open_user_modal(&app, snap, u, dark, &mut st.avatar_cache)
                        };
                        rt.state.borrow_mut().move_channel_ids = move_ids;
                        app.set_um_tab(1);
                        request_missing_user_comment(&c, snap, sid);
                        c.send(CoreCommand::RequestUserStats {
                            session: sid,
                            stats_only: false,
                        });
                    }
                });
                active
            };
            rt.sync_diag_timer(&app, active);
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_theme_toggled(move |dark| {
            core.borrow().update_ui_settings(|cfg| {
                cfg.ui.theme = if dark { UiTheme::Dark } else { UiTheme::Light };
            });
            if let Some(app) = app_w.upgrade() {
                rt.refresh_from_core(&app);
            }
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_language_toggled(move |zh| {
            core.borrow().update_ui_settings(|cfg| {
                cfg.ui.language = if zh { UiLanguage::Zh } else { UiLanguage::En };
            });
            if let Some(app) = app_w.upgrade() {
                if app.get_active_modal().as_str() == "settings" {
                    app.invoke_dismiss_overlays();
                    let (choices, custom_cues) = {
                        let st = rt.state.borrow();
                        (st.settings_choices.clone(), st.pending_custom_cues.clone())
                    };
                    let c = core.borrow();
                    let cfg = c.config_copy();
                    let diag = c.diagnostics_snapshot();
                    let active = c.is_audio_active();
                    sync_settings_choice_labels(&app, &choices, zh);
                    sync_tse_inventory_ui(
                        &app,
                        c.config_dir(),
                        tse_device_from_idx(app.get_set_tse_device_idx()),
                        zh,
                    );
                    c.with_snapshot(|snap| {
                        sync_settings_device_models(&app, &snap.devices, &cfg, true);
                        sync_settings_server_limits(&app, &cfg, snap, zh, true);
                        sync_troubleshooting_summary(&app, &diag, active, snap, zh);
                    });
                    sync_cue_rows(&app, &custom_cues, zh);
                }
                {
                    let (cm_len, oc_len) = {
                        let st = rt.state.borrow();
                        (st.cm_desc_images.len(), st.oc_images.len())
                    };
                    sync_channel_desc_status(&app, cm_len, zh);
                    sync_own_comment_status(&app, oc_len, zh);
                }
                rt.refresh_from_core(&app);
            }
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_compact_mode_toggled(move |compact| {
            core.borrow().update_ui_settings(|cfg| {
                cfg.ui.compact_mode = compact;
            });
            if let Some(app) = app_w.upgrade() {
                rt.refresh_from_core(&app);
            }
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_hide_empty_toggled(move |hide_empty| {
            core.borrow().update_ui_settings(|cfg| {
                cfg.ui.hide_empty_channels = hide_empty;
            });
            if let Some(app) = app_w.upgrade() {
                rt.refresh_from_core(&app);
            }
        });
    }

    // ---- Audio Quick Controls (Bottom Dock) ----
    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_toggle_mute(move || {
            let (muted, deaf) = core.borrow().toggle_self_mute();
            if let Some(app) = app_w.upgrade() {
                app.set_self_muted(muted);
                app.set_self_deafened(deaf);
                rt.refresh_from_core(&app);
            }
        });
    }
    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_toggle_deaf(move || {
            let (muted, deaf) = core.borrow().toggle_self_deaf();
            if let Some(app) = app_w.upgrade() {
                app.set_self_muted(muted);
                app.set_self_deafened(deaf);
                rt.refresh_from_core(&app);
            }
        });
    }
    {
        let core = Rc::clone(&core);
        app.on_toggle_record(move || {
            core.borrow().send(CoreCommand::ToggleRecording);
        });
    }
    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_toggle_whisper(move || {
            let c = core.borrow();
            let flag = c.whisper_flag();
            let _ = flag.try_update(
                std::sync::atomic::Ordering::AcqRel,
                std::sync::atomic::Ordering::Acquire,
                |v| Some(!v),
            );
            c.notify_whisper_changed();
            drop(c);
            if let Some(app) = app_w.upgrade() {
                rt.refresh_from_core(&app);
            }
        });
    }
    {
        let core = Rc::clone(&core);
        app.on_set_master_volume_live(move |vol| {
            core.borrow().set_master_volume_live(vol.clamp(0.0, 2.0));
        });
    }
    {
        let core = Rc::clone(&core);
        let app_w = app.as_weak();
        app.on_set_master_volume(move |vol| {
            let clamped = vol.clamp(0.0, 2.0);
            if let Some(app) = app_w.upgrade() {
                app.set_master_vol_pct((clamped * 100.0).round());
            }
            core.borrow().send(CoreCommand::SetMasterVolume(clamped));
        });
    }
    {
        let core = Rc::clone(&core);
        app.on_refresh_devices_clicked(move || {
            core.borrow().send(CoreCommand::RefreshDevices);
        });
    }

    // ---- Tree Actions (Search, Expand/Collapse, Click, Double-Click, Right-Click) ----
    {
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_tree_filter_changed(move |txt| {
            rt.state.borrow_mut().tree_filter = txt.to_string();
            if let Some(app) = app_w.upgrade() {
                rt.refresh_from_core(&app);
            }
        });
    }

    {
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_expand_all_channels(move || {
            rt.state.borrow_mut().collapsed_channels.clear();
            if let Some(app) = app_w.upgrade() {
                rt.refresh_from_core(&app);
            }
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_collapse_all_channels(move || {
            let snap = core.borrow().snapshot();
            {
                let mut st = rt.state.borrow_mut();
                st.collapsed_channels.clear();
                for &cid in snap.channels.keys() {
                    if cid != 0 {
                        st.collapsed_channels.insert(cid);
                    }
                }
            }
            if let Some(app) = app_w.upgrade() {
                rt.refresh_from_core(&app);
            }
        });
    }

    {
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_tree_row_expand_toggled(move |cid| {
            {
                let mut st = rt.state.borrow_mut();
                let id = cid as u32;
                if !st.collapsed_channels.remove(&id) {
                    st.collapsed_channels.insert(id);
                }
            }
            if let Some(app) = app_w.upgrade() {
                rt.refresh_from_core(&app);
            }
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_tree_row_clicked(move |is_channel, raw_id| {
            let id = raw_id as u32;
            rt.state.borrow_mut().selected = Some((is_channel, id));
            let c = core.borrow();
            c.with_snapshot(|snap| {
                if is_channel {
                    if let Some(ch) = snap.channels.get(&id)
                        && ch.description_hash.is_some()
                        && ch.description_html.is_none()
                    {
                        c.send(CoreCommand::RequestBlobs {
                            texture_sessions: Vec::new(),
                            comment_sessions: Vec::new(),
                            channel_descriptions: vec![id],
                        });
                    }
                } else if let Some(u) = snap.users.get(&id) {
                    let tex = (u.texture_hash.is_some() && u.avatar.is_none())
                        .then_some(id)
                        .into_iter()
                        .collect::<Vec<_>>();
                    let cmt = (u.comment_hash.is_some() && u.comment_html.is_none())
                        .then_some(id)
                        .into_iter()
                        .collect::<Vec<_>>();
                    if !tex.is_empty() || !cmt.is_empty() {
                        c.send(CoreCommand::RequestBlobs {
                            texture_sessions: tex,
                            comment_sessions: cmt,
                            channel_descriptions: Vec::new(),
                        });
                    }
                }
            });
            drop(c);
            if let Some(app) = app_w.upgrade() {
                rt.refresh_from_core(&app);
            }
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_tree_comment_clicked(move |is_channel, raw_id| {
            let id = raw_id as u32;
            let Some(app) = app_w.upgrade() else { return };
            app.global::<RichHover>().invoke_hide();
            let c = core.borrow();
            let snap = c.snapshot();
            let cfg = c.config_copy();
            let zh = is_zh(cfg.ui.language);
            let kind = if is_channel {
                if let Some(ch) = snap.channels.get(&id) {
                    if ch.description_hash.is_some() && ch.description_html.is_none() {
                        request_missing_channel_desc(&c, &snap, id);
                    } else if let Some((k, s)) = channel_comment_key_sig(ch)
                        && cfg.seen_comments.get(&k).map(String::as_str) != Some(s.as_str())
                    {
                        c.send(CoreCommand::MarkCommentSeen {
                            key: k,
                            signature: s,
                        });
                    }
                }
                "channel"
            } else {
                if let Some(u) = snap.users.get(&id) {
                    if u.comment_hash.is_some() && u.comment_html.is_none() {
                        request_missing_user_comment(&c, &snap, id);
                    } else if let Some((k, s)) = user_comment_key_sig(u)
                        && cfg.seen_comments.get(&k).map(String::as_str) != Some(s.as_str())
                    {
                        c.send(CoreCommand::MarkCommentSeen {
                            key: k,
                            signature: s,
                        });
                    }
                }
                "user"
            };
            {
                let mut st = rt.state.borrow_mut();
                st.hover_note = None;
                st.detail_target = Some((kind.to_owned(), id));
                sync_detail_modal(&app, &snap, kind, id, zh, &mut st.avatar_cache);
            }
            app.invoke_dismiss_overlays();
            app.set_active_modal("detail".into());
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_tree_comment_hover(move |is_channel, raw_id, entered, ax, ay, aw, ah| {
            let id = raw_id.max(0) as u32;
            let Some(app) = app_w.upgrade() else { return };
            if !entered {
                let prev = {
                    let mut st = rt.state.borrow_mut();
                    if st
                        .hover_note
                        .as_ref()
                        .is_some_and(|(h_ch, h_id, ..)| *h_ch == is_channel && *h_id == id)
                    {
                        let p = st.hover_note.take();
                        if app.get_active_modal().is_empty() {
                            st.avatar_cache.retain(|k, _| !k.starts_with("richimg:"));
                        }
                        p
                    } else {
                        None
                    }
                };
                if let Some((_, _, key, sig, loaded)) = prev {
                    app.global::<RichHover>().invoke_hide();
                    if loaded {
                        let c = core.borrow();
                        let already_seen = c.with_config(|cfg| {
                            cfg.seen_comments.get(&key).map(String::as_str) == Some(sig.as_str())
                        });
                        if !already_seen {
                            c.send(CoreCommand::MarkCommentSeen {
                                key,
                                signature: sig,
                            });
                        }
                    }
                }
                return;
            }
            let c = core.borrow();
            let zh = c.with_config(|cfg| is_zh(cfg.ui.language));
            let res = c.with_snapshot(|snap| {
                if is_channel {
                    request_missing_channel_desc(&c, snap, id);
                } else {
                    request_missing_user_comment(&c, snap, id);
                }
                let mut st = rt.state.borrow_mut();
                sync_rich_hover_from_snapshot(&app, snap, is_channel, id, zh, &mut st.avatar_cache)
            });
            if let Some((key, sig, loaded)) = res {
                let rh = app.global::<RichHover>();
                rh.set_anchor_x(ax);
                rh.set_anchor_y(ay);
                rh.set_anchor_w(aw);
                rh.set_anchor_h(ah);
                rh.set_visible(true);
                rt.state.borrow_mut().hover_note = Some((is_channel, id, key, sig, loaded));
            }
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_tree_row_double_clicked(move |is_channel, raw_id| {
            let id = raw_id as u32;
            let Some(app) = app_w.upgrade() else { return };
            let c = core.borrow();
            let snap = c.snapshot();
            let ui_cfg = c.config_copy().ui;
            let zh = is_zh(ui_cfg.language);
            let dark = matches!(ui_cfg.theme, UiTheme::Dark);
            if is_channel {
                c.send(CoreCommand::JoinChannel(id));
            } else if let Some(u) = snap.users.get(&id) {
                if u.is_self {
                    let move_ids = {
                        let mut st = rt.state.borrow_mut();
                        open_user_modal(&app, &snap, u, dark, &mut st.avatar_cache)
                    };
                    rt.state.borrow_mut().move_channel_ids = move_ids;
                    app.set_um_tab(1);
                    rt.sync_diag_timer(&app, c.is_audio_active());
                    request_missing_user_comment(&c, &snap, id);
                    c.send(CoreCommand::RequestUserStats {
                        session: id,
                        stats_only: false,
                    });
                } else {
                    let target = ChatSendTarget::DirectUser(id);
                    rt.state.borrow_mut().chat_target = target;
                    update_chat_target_ui(&app, &snap, target, zh);
                }
            }
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_tree_row_context_requested(move |is_channel, raw_id, ax, ay| {
            let id = raw_id as u32;
            let Some(app) = app_w.upgrade() else { return };
            let c = core.borrow();
            let snap = c.snapshot();
            let zh = c.is_zh();
            let (title, items) = if is_channel {
                rt.state.borrow_mut().context_target = Some(ContextMenuTarget::Channel(id));
                build_context_menu_for_channel(&snap, id, zh)
            } else {
                rt.state.borrow_mut().context_target = Some(ContextMenuTarget::User(id));
                build_context_menu_for_user(&snap, id, zh)
            };
            app.set_ctx_menu_title(title.into());
            app.set_ctx_menu_items(ModelRc::new(VecModel::from(items)));
            app.set_ctx_menu_x(ax);
            app.set_ctx_menu_y(ay);
            app.set_ctx_menu_open(true);
        });
    }

    {
        let core = Rc::clone(&core);
        let app_w = app.as_weak();
        app.on_tree_drag_hover(
            move |src_is_ch, src_id, ptr_x, ptr_y, sx, sy, sw, sh, content_y, link_mod| {
                let Some(app) = app_w.upgrade() else { return };
                if src_id < 0 {
                    app.set_tree_drag_target_channel_id(-1);
                    app.set_tree_drag_valid(false);
                    return;
                }
                let rows_rc = app.get_tree_rows();
                let rows: Vec<TreeRowModel> =
                    (0..rows_rc.row_count()).filter_map(|i| rows_rc.row_data(i)).collect();
                let Some(idx) = hit_test_tree_row_index(&rows, ptr_x, ptr_y, sx, sy, sw, sh, content_y)
                else {
                    app.set_tree_drag_target_channel_id(-1);
                    app.set_tree_drag_valid(false);
                    app.set_tree_drag_action_text(app.get_tree_drag_src_name());
                    return;
                };
                let row = &rows[idx];
                let c = core.borrow();
                let snap = c.snapshot();
                let zh = c.is_zh();
                let target_cid = if row.is_channel {
                    Some(row.id.max(0) as u32)
                } else {
                    snap.users
                        .get(&(row.id.max(0) as u32))
                        .map(|u| u.channel_id)
                };
                let Some(tcid) = target_cid else {
                    app.set_tree_drag_target_channel_id(-1);
                    app.set_tree_drag_valid(false);
                    app.set_tree_drag_action_text(app.get_tree_drag_src_name());
                    return;
                };
                let outcome = evaluate_tree_drag_target(
                    &snap,
                    src_is_ch,
                    src_id as u32,
                    tcid,
                    link_mod,
                    zh,
                );
                app.set_tree_drag_target_channel_id(tcid as i32);
                app.set_tree_drag_valid(outcome.valid);
                app.set_tree_drag_action_text(outcome.label.into());
            },
        );
    }

    {
        let core = Rc::clone(&core);
        app.on_tree_drag_drop(move |src_is_ch, src_id, tgt_cid, link_mod| {
            if src_id < 0 || tgt_cid < 0 {
                return;
            }
            let c = core.borrow();
            let snap = c.snapshot();
            let zh = c.is_zh();
            let outcome = evaluate_tree_drag_target(
                &snap,
                src_is_ch,
                src_id as u32,
                tgt_cid as u32,
                link_mod,
                zh,
            );
            if !outcome.valid {
                return;
            }
            if let Some(action) = outcome.action {
                match action {
                    TreeDragAction::JoinChannel(cid) => c.send(CoreCommand::JoinChannel(cid)),
                    TreeDragAction::MoveUser {
                        session,
                        channel_id,
                    } => c.send(CoreCommand::MoveUser {
                        session,
                        channel_id,
                    }),
                    TreeDragAction::ReparentChannel {
                        channel_id,
                        new_parent,
                    } => c.send(CoreCommand::EditChannel {
                        channel_id,
                        parent: Some(new_parent),
                        name: None,
                        description: None,
                        position: None,
                        max_users: None,
                        add_links: Vec::new(),
                        remove_links: Vec::new(),
                    }),
                    TreeDragAction::ToggleChannelLink {
                        channel_a,
                        channel_b,
                        link,
                    } => c.send(CoreCommand::EditChannel {
                        channel_id: channel_a,
                        parent: None,
                        name: None,
                        description: None,
                        position: None,
                        max_users: None,
                        add_links: if link { vec![channel_b] } else { Vec::new() },
                        remove_links: if link { Vec::new() } else { vec![channel_b] },
                    }),
                }
            }
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_bookmark_context_requested(move |idx, ax, ay| {
            let i = idx.max(0) as usize;
            let Some(app) = app_w.upgrade() else { return };
            let cfg = core.borrow().config_copy();
            let zh = is_zh(cfg.ui.language);
            let (title, items) = build_context_menu_for_bookmark(&cfg, i, zh);
            rt.state.borrow_mut().context_target = Some(ContextMenuTarget::Bookmark(i));
            app.set_ctx_menu_title(title.into());
            app.set_ctx_menu_items(ModelRc::new(VecModel::from(items)));
            app.set_ctx_menu_x(ax);
            app.set_ctx_menu_y(ay);
            app.set_ctx_menu_open(true);
        });
    }

    {
        let rt = Rc::clone(&runtime);
        app.on_context_menu_closed(move || {
            rt.state.borrow_mut().context_target = None;
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_context_menu_action(move |action_id| {
            let Some(app) = app_w.upgrade() else { return };
            app.set_ctx_menu_open(false);
            let act = action_id.as_str();
            let c = core.borrow();
            let snap = c.snapshot();
            let cfg = c.config_copy();
            let zh = is_zh(cfg.ui.language);

            if let Some(rest) = act.strip_prefix("ch:") {
                let mut parts = rest.splitn(2, ':');
                let op = parts.next().unwrap_or("");
                let cid = parts.next().and_then(|s| s.parse::<u32>().ok()).unwrap_or(0);
                match op {
                    "join" => c.send(CoreCommand::JoinChannel(cid)),
                    "listen" => {
                        let cur = snap.channels.get(&cid).is_some_and(|ch| ch.is_listening);
                        c.send(CoreCommand::ListenChannel {
                            channel_id: cid,
                            listen: !cur,
                        });
                    }
                    "link_toggle" => {
                        if let Some(own) = snapshot_own_channel_id(&snap)
                            && own != cid
                        {
                            let already_linked = snap
                                .channels
                                .get(&own)
                                .is_some_and(|cur| cur.links.contains(&cid))
                                || snap
                                    .channels
                                    .get(&cid)
                                    .is_some_and(|ch| ch.links.contains(&own));
                            c.send(CoreCommand::EditChannel {
                                channel_id: own,
                                parent: None,
                                name: None,
                                description: None,
                                position: None,
                                max_users: None,
                                add_links: if already_linked {
                                    Vec::new()
                                } else {
                                    vec![cid]
                                },
                                remove_links: if already_linked {
                                    vec![cid]
                                } else {
                                    Vec::new()
                                },
                            });
                        }
                    }
                    "unlink_all" => {
                        if let Some(ch) = snap.channels.get(&cid)
                            && !ch.links.is_empty()
                        {
                            c.send(CoreCommand::EditChannel {
                                channel_id: cid,
                                parent: None,
                                name: None,
                                description: None,
                                position: None,
                                max_users: None,
                                add_links: Vec::new(),
                                remove_links: ch.links.clone(),
                            });
                        }
                    }
                    "chat_ch" => {
                        let target = ChatSendTarget::Channel(cid);
                        rt.state.borrow_mut().chat_target = target;
                        update_chat_target_ui(&app, &snap, target, zh);
                    }
                    "chat_tree" => {
                        let target = ChatSendTarget::ChannelTree(cid);
                        rt.state.borrow_mut().chat_target = target;
                        update_chat_target_ui(&app, &snap, target, zh);
                    }
                    "whisper" => {
                        let mut wh = cfg.whisper;
                        wh.mode = WhisperTargetMode::ChannelTree;
                        wh.channel_id = Some(cid);
                        c.send(CoreCommand::UpdateWhisperConfig(wh));
                    }
                    "view_desc" => {
                        if let Some(ch) = snap.channels.get(&cid) {
                            if ch.description_hash.is_some() && ch.description_html.is_none() {
                                request_missing_channel_desc(&c, &snap, cid);
                            } else if let Some((k, s)) = channel_comment_key_sig(ch)
                                && cfg.seen_comments.get(&k).map(String::as_str) != Some(s.as_str())
                            {
                                c.send(CoreCommand::MarkCommentSeen {
                                    key: k,
                                    signature: s,
                                });
                            }
                            {
                                let mut st = rt.state.borrow_mut();
                                st.hover_note = None;
                                st.detail_target = Some(("channel".to_owned(), cid));
                                sync_detail_modal(
                                    &app,
                                    &snap,
                                    "channel",
                                    cid,
                                    zh,
                                    &mut st.avatar_cache,
                                );
                            }
                            app.invoke_dismiss_overlays();
                            app.set_active_modal("detail".into());
                        }
                    }
                    "copy_url" => {
                        if let Some(url) = copy_channel_url_from_snap(&snap, cid) {
                            let msg = if zh {
                                format!("已复制频道链接：{url}")
                            } else {
                                format!("Copied channel URL: {url}")
                            };
                            c.push_system_notice(&msg);
                        }
                    }
                    "toggle_expand" => {
                        {
                            let mut st = rt.state.borrow_mut();
                            if !st.collapsed_channels.remove(&cid) {
                                st.collapsed_channels.insert(cid);
                            }
                        }
                        drop(c);
                        rt.refresh_from_core(&app);
                    }
                    "props" => {
                        if let Some(ch) = snap.channels.get(&cid) {
                            let others = {
                                let mut st = rt.state.borrow_mut();
                                st.last_acl_snapshot = None;
                                st.last_acl_seq = 0;
                                st.editing_acl = None;
                                let UiState {
                                    ref mut cm_desc_loaded_src,
                                    ref mut cm_desc_images,
                                    ref mut avatar_cache,
                                    ref mut edit_parent_ids,
                                    ..
                                } = *st;
                                let o = open_channel_modal(
                                    &app,
                                    &snap,
                                    ch,
                                    cm_desc_loaded_src,
                                    cm_desc_images,
                                    avatar_cache,
                                );
                                sync_channel_modal_parent_list(
                                    &app,
                                    &snap,
                                    cid,
                                    edit_parent_ids,
                                    false,
                                );
                                o
                            };
                            rt.state.borrow_mut().link_other_ids = others;
                            app.set_cm_tab(0);
                            app.set_cm_create_mode(false);
                            app.set_cm_acl_error("".into());
                            request_missing_channel_desc(&c, &snap, cid);
                            c.send(CoreCommand::QueryAcl(cid));
                        }
                    }
                    "sub" => {
                        if let Some(ch) = snap.channels.get(&cid) {
                            let others = {
                                let mut st = rt.state.borrow_mut();
                                st.last_acl_snapshot = None;
                                st.last_acl_seq = 0;
                                st.editing_acl = None;
                                let UiState {
                                    ref mut cm_desc_loaded_src,
                                    ref mut cm_desc_images,
                                    ref mut cm_preview_images,
                                    ref mut avatar_cache,
                                    ref mut edit_parent_ids,
                                    ..
                                } = *st;
                                let o = open_channel_modal(
                                    &app,
                                    &snap,
                                    ch,
                                    cm_desc_loaded_src,
                                    cm_desc_images,
                                    avatar_cache,
                                );
                                *cm_desc_loaded_src = None;
                                cm_desc_images.clear();
                                cm_preview_images.clear();
                                sync_channel_modal_parent_list(
                                    &app,
                                    &snap,
                                    cid,
                                    edit_parent_ids,
                                    false,
                                );
                                o
                            };
                            rt.state.borrow_mut().link_other_ids = others;
                            app.set_cm_tab(1);
                            app.set_cm_create_mode(true);
                            app.set_cm_edit_name("".into());
                            app.set_cm_edit_desc_html_mode(false);
                            app.set_cm_edit_desc("".into());
                            app.set_cm_edit_desc_dirty(false);
                            app.set_cm_edit_desc_preview(false);
                            app.set_cm_edit_error("".into());
                            app.set_cm_edit_notice("".into());
                            app.set_cm_edit_desc_scroll_y(0.0);
                            sync_model_rc(&app.get_cm_edit_images(), Vec::new(), |m| {
                                app.set_cm_edit_images(m)
                            });
                            app.set_cm_edit_pos("0".into());
                            app.set_cm_edit_max_users("0".into());
                            app.set_cm_edit_temp(false);
                            app.set_cm_acl_error("".into());
                            c.send(CoreCommand::QueryAcl(cid));
                        }
                    }
                    "del" if cid != 0 => {
                        let ch_name = snap
                            .channels
                            .get(&cid)
                            .map(|ch| ch.name.clone())
                            .unwrap_or_else(|| format!("#{cid}"));
                        app.invoke_dismiss_overlays();
                        app.set_del_ch_id(cid as i32);
                        app.set_del_ch_name(ch_name.into());
                        app.set_active_modal("confirm-delete-channel".into());
                    }
                    _ => {}
                }
            } else if let Some(rest) = act.strip_prefix("u:") {
                let mut parts = rest.splitn(2, ':');
                let op = parts.next().unwrap_or("");
                let sid = parts.next().and_then(|s| s.parse::<u32>().ok()).unwrap_or(0);
                match op {
                    "dm" => {
                        let target = ChatSendTarget::DirectUser(sid);
                        rt.state.borrow_mut().chat_target = target;
                        update_chat_target_ui(&app, &snap, target, zh);
                    }
                    "whisper" => {
                        let mut wh = cfg.whisper;
                        wh.mode = WhisperTargetMode::Users;
                        wh.target_sessions = vec![sid];
                        c.send(CoreCommand::UpdateWhisperConfig(wh));
                    }
                    "pull_here" => {
                        if let Some(own_cid) = snapshot_own_channel_id(&snap) {
                            c.send(CoreCommand::MoveUser {
                                session: sid,
                                channel_id: own_cid,
                            });
                        }
                    }
                    "join_their_ch" => {
                        if let Some(u) = snap.users.get(&sid) {
                            c.send(CoreCommand::JoinChannel(u.channel_id));
                        }
                    }
                    "props" => {
                        if let Some(u) = snap.users.get(&sid) {
                            let dark = matches!(cfg.ui.theme, UiTheme::Dark);
                            let move_ids = {
                                let mut st = rt.state.borrow_mut();
                                open_user_modal(&app, &snap, u, dark, &mut st.avatar_cache)
                            };
                            rt.state.borrow_mut().move_channel_ids = move_ids;
                            rt.sync_diag_timer(&app, c.is_audio_active());
                            request_missing_user_comment(&c, &snap, sid);
                            c.send(CoreCommand::RequestUserStats {
                                session: sid,
                                stats_only: false,
                            });
                        }
                    }
                    "stats" => {
                        if let Some(u) = snap.users.get(&sid) {
                            let dark = matches!(cfg.ui.theme, UiTheme::Dark);
                            let move_ids = {
                                let mut st = rt.state.borrow_mut();
                                open_user_modal(&app, &snap, u, dark, &mut st.avatar_cache)
                            };
                            rt.state.borrow_mut().move_channel_ids = move_ids;
                            app.set_um_tab(1);
                            rt.sync_diag_timer(&app, c.is_audio_active());
                            request_missing_user_comment(&c, &snap, sid);
                            c.send(CoreCommand::RequestUserStats {
                                session: sid,
                                stats_only: false,
                            });
                        }
                    }
                    "srv_mute" => {
                        if let Some(u) = snap.users.get(&sid) {
                            c.send(CoreCommand::AdminSetUserState {
                                session: sid,
                                mute: Some(!u.server_mute),
                                deaf: None,
                                suppress: None,
                                priority_speaker: None,
                            });
                        }
                    }
                    "srv_deaf" => {
                        if let Some(u) = snap.users.get(&sid) {
                            c.send(CoreCommand::AdminSetUserState {
                                session: sid,
                                mute: None,
                                deaf: Some(!u.server_deaf),
                                suppress: None,
                                priority_speaker: None,
                            });
                        }
                    }
                    "srv_prio" => {
                        if let Some(u) = snap.users.get(&sid) {
                            c.send(CoreCommand::AdminSetUserState {
                                session: sid,
                                mute: None,
                                deaf: None,
                                suppress: None,
                                priority_speaker: Some(!u.server_priority),
                            });
                        }
                    }
                    "register" => {
                        c.send(CoreCommand::RegisterUser(sid));
                    }
                    "reset_comment" => {
                        c.send(CoreCommand::ResetUserComment(sid));
                    }
                    "remove_avatar" => {
                        c.send(CoreCommand::RemoveUserAvatar(sid));
                    }
                    "mute" => {
                        if let Some(u) = snap.users.get(&sid) {
                            c.send(CoreCommand::SetUserLocalMute {
                                session: sid,
                                muted: !u.prefs.local_mute,
                            });
                        }
                    }
                    "prio" => {
                        if let Some(u) = snap.users.get(&sid) {
                            c.send(CoreCommand::SetUserLocalPriority {
                                session: sid,
                                priority: !u.prefs.local_priority,
                            });
                        }
                    }
                    "lufs" => {
                        if let Some(u) = snap.users.get(&sid) {
                            c.send(CoreCommand::SetUserGatedLufs {
                                session: sid,
                                enabled: !u.prefs.gated_lufs_enabled,
                            });
                        }
                    }
                    "ns" => {
                        if let Some(u) = snap.users.get(&sid) {
                            let next_mode = match u.prefs.ns_mode {
                                UserRxNsOverride::FollowGlobal => UserRxNsOverride::ForceDeepFilter,
                                UserRxNsOverride::ForceDeepFilter => UserRxNsOverride::Off,
                                UserRxNsOverride::Off => UserRxNsOverride::FollowGlobal,
                            };
                            c.send(CoreCommand::SetUserNsMode {
                                session: sid,
                                mode: next_mode,
                            });
                        }
                    }
                    "ignore" => {
                        if let Some(u) = snap.users.get(&sid) {
                            c.send(CoreCommand::SetUserIgnoreMessages {
                                session: sid,
                                ignored: !u.ignore_messages,
                            });
                        }
                    }
                    "reset_lufs" => {
                        c.send(CoreCommand::ResetUserLufs { session: sid });
                    }
                    "self_comment" => {
                        drop(c);
                        open_own_comment_modal(&app, &core, &rt);
                    }
                    "self_clear_avatar" => {
                        c.send(CoreCommand::SetOwnAvatar(None));
                    }
                    "self_register" => {
                        c.send(CoreCommand::RegisterSelf);
                    }
                    "self_mute" => {
                        let (m, d) = c.toggle_self_mute();
                        drop(c);
                        app.set_self_muted(m);
                        app.set_self_deafened(d);
                        rt.refresh_from_core(&app);
                    }
                    "self_deaf" => {
                        let (m, d) = c.toggle_self_deaf();
                        drop(c);
                        app.set_self_muted(m);
                        app.set_self_deafened(d);
                        rt.refresh_from_core(&app);
                    }
                    _ => {}
                }
            } else if let Some(rest) = act.strip_prefix("ca:") {
                let mut parts = rest.splitn(3, ':');
                let scope_tag = parts.next().unwrap_or("ch");
                let id = parts.next().and_then(|s| s.parse::<u32>().ok()).unwrap_or(0);
                let action_name = parts.next().unwrap_or("").to_owned();
                if !action_name.is_empty() {
                    let target = if scope_tag == "u" {
                        ContextActionScope::User(id)
                    } else {
                        ContextActionScope::Channel(id)
                    };
                    c.send(CoreCommand::TriggerContextAction {
                        action: action_name,
                        target,
                    });
                }
            } else if let Some(rest) = act.strip_prefix("bm:") {
                let mut parts = rest.splitn(2, ':');
                let op = parts.next().unwrap_or("");
                let idx = parts.next().and_then(|s| s.parse::<usize>().ok()).unwrap_or(0);
                match op {
                    "connect" => {
                        if let Some(srv) = cfg.servers.get(idx) {
                            app.set_active_modal("".into());
                            c.send(CoreCommand::Connect {
                                host: srv.host.clone(),
                                port: srv.port,
                                username: srv.username.clone(),
                                password: srv.password.clone(),
                                tokens: srv.tokens.clone(),
                                initial_channel: parse_channel_path(&srv.channel),
                            });
                        }
                    }
                    "fill" => {
                        rt.state.borrow_mut().selected_bookmark = Some(idx);
                        sync_bookmarks_model(&app, &cfg, &snap, Some(idx));
                        if let Some(srv) = cfg.servers.get(idx) {
                            fill_connect_fields_from_bookmark(&app, srv);
                        }
                    }
                    "ping" => {
                        if let Some(srv) = cfg.servers.get(idx) {
                            c.send(CoreCommand::PingServers(vec![(srv.host.clone(), srv.port)]));
                        }
                    }
                    "del" => {
                        c.update_ui_settings(|cfg_m| {
                            cfg_m.remove_server(idx);
                        });
                        let new_cfg = c.config_copy();
                        rt.state.borrow_mut().selected_bookmark = None;
                        sync_bookmarks_model(&app, &new_cfg, &snap, None);
                    }
                    _ => {}
                }
            }
        });
    }

    // ---- Chat Panel Callbacks ----
    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_set_chat_mode(move |mode| {
            let Some(app) = app_w.upgrade() else { return };
            let c = core.borrow();
            let snap = c.snapshot();
            let zh = c.is_zh();
            let target = if mode == 1 {
                let cid = match rt.state.borrow().selected {
                    Some((true, id)) => id,
                    _ => snap
                        .own_session
                        .and_then(|sid| snap.users.get(&sid))
                        .map_or(0, |u| u.channel_id),
                };
                ChatSendTarget::ChannelTree(cid)
            } else {
                ChatSendTarget::CurrentChannel
            };
            rt.state.borrow_mut().chat_target = target;
            update_chat_target_ui(&app, &snap, target, zh);
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_exit_dm_chat(move || {
            let Some(app) = app_w.upgrade() else { return };
            rt.state.borrow_mut().chat_target = ChatSendTarget::CurrentChannel;
            let c = core.borrow();
            let snap = c.snapshot();
            let zh = c.is_zh();
            update_chat_target_ui(&app, &snap, ChatSendTarget::CurrentChannel, zh);
        });
    }

    {
        let core = Rc::clone(&core);
        app.on_clear_chat_clicked(move || {
            core.borrow().send(CoreCommand::ClearChatLog);
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_chat_sender_clicked(move |sess| {
            if sess < 0 {
                return;
            }
            let Some(app) = app_w.upgrade() else { return };
            let sid = sess as u32;
            let c = core.borrow();
            let snap = c.snapshot();
            if snap.users.contains_key(&sid) {
                let zh = c.is_zh();
                let target = ChatSendTarget::DirectUser(sid);
                rt.state.borrow_mut().chat_target = target;
                update_chat_target_ui(&app, &snap, target, zh);
            }
        });
    }

    {
        let core = Rc::clone(&core);
        let app_w = app.as_weak();
        app.on_chat_link_clicked(move |url| {
            let raw = url.trim();
            if let Some(parsed) = parse_mumble_url(raw) {
                if let Some(app) = app_w.upgrade() {
                    let c = core.borrow();
                    let cfg = c.config_copy();
                    let snap = c.snapshot();
                    open_connect_modal(&app, &cfg, &snap);
                    app.set_conn_name("".into());
                    app.set_server_pass("".into());
                    app.set_server_tokens("".into());
                    app.set_conn_auto_connect(false);
                    app.set_connect_error("".into());
                    app.set_server_host(parsed.host.into());
                    app.set_server_port(parsed.port.to_string().into());
                    if let Some(u) = parsed.username {
                        app.set_server_user(u.into());
                    }
                    if let Some(p) = parsed.password {
                        app.set_server_pass(p.into());
                    }
                    app.set_server_channel(parsed.channel_path.join("/").into());
                }
            } else if raw.get(..8).is_some_and(|s| s.eq_ignore_ascii_case("https://"))
                || raw.get(..7).is_some_and(|s| s.eq_ignore_ascii_case("http://"))
            {
                #[cfg(windows)]
                {
                    use windows::Win32::UI::Shell::ShellExecuteW;
                    use windows::Win32::UI::WindowsAndMessaging::SW_SHOWNORMAL;
                    use windows::core::PCWSTR;
                    let op_w: Vec<u16> = "open\0".encode_utf16().collect();
                    let url_w: Vec<u16> = raw.encode_utf16().chain(std::iter::once(0)).collect();
                    unsafe {
                        let res = ShellExecuteW(
                            None,
                            PCWSTR(op_w.as_ptr()),
                            PCWSTR(url_w.as_ptr()),
                            PCWSTR::null(),
                            PCWSTR::null(),
                            SW_SHOWNORMAL,
                        );
                        if (res.0 as isize) <= 32 {
                            tracing::warn!(
                                "ShellExecuteW failed for URL ({raw}): code={}",
                                res.0 as isize
                            );
                        }
                    }
                }
                #[cfg(not(windows))]
                {
                    if let Err(e) = std::process::Command::new("xdg-open").arg(raw).spawn() {
                        tracing::warn!("xdg-open failed for URL ({raw}): {e}");
                    }
                }
            }
        });
    }

    {
        app.on_copy_text(move |text| {
            let _ = write_clipboard_text(text.as_str());
        });
    }

    {
        let app_w = app.as_weak();
        let in_flight = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let in_flight_install = Arc::clone(&in_flight);
        let pending_update_arc = Arc::new(std::sync::Mutex::new(None::<PendingUpdate>));
        let pending_for_check = Arc::clone(&pending_update_arc);
        let pending_for_install = Arc::clone(&pending_update_arc);
        app.on_check_for_updates(move || {
            let Some(app) = app_w.upgrade() else { return };
            if in_flight.swap(true, std::sync::atomic::Ordering::AcqRel) {
                return;
            }
            let zh = app.global::<crate::I18n>().get_zh();
            if let Ok(mut guard) = pending_for_check.lock() {
                *guard = None;
            }
            app.set_update_can_install(false);
            app.set_update_latest_version("".into());
            app.set_update_progress_pct(0.0);
            app.set_update_check_state(1);
            app.set_update_check_text(tr(zh, "正在检查更新…", "Checking for updates…").into());

            let in_flight_done = Arc::clone(&in_flight);
            let app_w_bg = app.as_weak();
            let pending_bg = Arc::clone(&pending_for_check);
            let current_ver = env!("CARGO_PKG_VERSION");
            std::thread::spawn(move || {
                let outcome = crate::update_check::check_latest_release(current_ver);
                if let crate::update_check::UpdateCheckOutcome::UpdateAvailable {
                    ref latest,
                    ref zip_asset,
                    ref checksums_asset,
                    ..
                } = outcome
                    && let Ok(mut guard) = pending_bg.lock()
                {
                    *guard = Some(PendingUpdate {
                        version: latest.clone(),
                        zip_asset: zip_asset.clone(),
                        checksums_asset: checksums_asset.clone(),
                    });
                }
                in_flight_done.store(false, std::sync::atomic::Ordering::Release);
                let _ = slint::invoke_from_event_loop(move || {
                    let Some(app) = app_w_bg.upgrade() else {
                        return;
                    };
                    let zh = app.global::<crate::I18n>().get_zh();
                    match outcome {
                        crate::update_check::UpdateCheckOutcome::UpToDate { latest, .. } => {
                            app.set_update_can_install(false);
                            app.set_update_latest_version(latest.clone().into());
                            app.set_update_check_state(2);
                            app.set_update_check_text(
                                if zh {
                                    format!("已是最新版本（v{latest}）")
                                } else {
                                    format!("Up to date (v{latest})")
                                }
                                .into(),
                            );
                        }
                        crate::update_check::UpdateCheckOutcome::UpdateAvailable {
                            latest,
                            url,
                            zip_asset,
                            ..
                        } => {
                            let can_install = zip_asset.is_some();
                            app.set_update_download_url(url.into());
                            app.set_update_latest_version(latest.clone().into());
                            app.set_update_can_install(can_install);
                            app.set_update_progress_pct(0.0);
                            app.set_update_check_state(3);
                            app.set_update_check_text(
                                if zh {
                                    if can_install {
                                        format!("发现新版本 v{latest}，点击“立即更新”自动下载并校验。")
                                    } else {
                                        format!("发现新版本 v{latest}，可前往 Releases 下载。")
                                    }
                                } else if can_install {
                                    format!("Update available: v{latest}. Click Update Now.")
                                } else {
                                    format!("Update available: v{latest}")
                                }
                                .into(),
                            );
                        }
                        crate::update_check::UpdateCheckOutcome::Failed(err) => {
                            tracing::warn!("update check failed: {err}");
                            let short_err: String = {
                                let clean = err.trim().replace(['\r', '\n'], " ");
                                if clean.chars().count() > 96 {
                                    let mut s: String = clean.chars().take(95).collect();
                                    s.push('…');
                                    s
                                } else {
                                    clean
                                }
                            };
                            app.set_update_can_install(false);
                            app.set_update_check_state(4);
                            app.set_update_check_text(
                                if zh {
                                    format!("检查更新失败（{short_err}），请稍后重试或打开 Releases 页面。")
                                } else {
                                    format!("Update check failed ({short_err}). Try again or open Releases.")
                                }
                                .into(),
                            );
                        }
                    }
                });
            });
        });

        let app_w2 = app.as_weak();
        app.on_install_update(move || {
            let Some(app) = app_w2.upgrade() else { return };
            if in_flight_install.swap(true, std::sync::atomic::Ordering::AcqRel) {
                return;
            }
            let pending = pending_for_install.lock().ok().and_then(|g| g.clone());
            let zh = app.global::<crate::I18n>().get_zh();
            app.set_update_progress_pct(0.0);
            app.set_update_check_state(5);
            app.set_update_check_text(tr(zh, "正在获取更新信息…", "Fetching update info…").into());

            let in_flight_done = Arc::clone(&in_flight_install);
            let app_w_bg = app.as_weak();
            let current_ver = env!("CARGO_PKG_VERSION");
            std::thread::spawn(move || {
                let resolved = match pending.and_then(|p| p.zip_asset.map(|z| (p.version, z, p.checksums_asset))) {
                    Some(tuple) => Ok(tuple),
                    None => match crate::update_check::check_latest_release(current_ver) {
                        crate::update_check::UpdateCheckOutcome::UpdateAvailable {
                            latest,
                            zip_asset: Some(z),
                            checksums_asset,
                            ..
                        } => Ok((latest, z, checksums_asset)),
                        crate::update_check::UpdateCheckOutcome::UpdateAvailable { .. } => {
                            Err("release archive asset not found".to_owned())
                        }
                        crate::update_check::UpdateCheckOutcome::UpToDate { latest, .. } => {
                            Err(format!("already up to date (v{latest})"))
                        }
                        crate::update_check::UpdateCheckOutcome::Failed(e) => Err(e),
                    },
                };

                let last_pct = std::cell::Cell::new(-1i32);
                let result = resolved.and_then(|(version, zip_asset, checksums_asset)| {
                    let app_w_prog = app_w_bg.clone();
                    let staged = crate::update_check::download_and_stage_update(
                        &version,
                        &zip_asset,
                        checksums_asset.as_ref(),
                        |prog| {
                            let (pct, zh_msg, en_msg) = match prog {
                                crate::update_check::UpdateProgress::FetchingChecksums => {
                                    (2.0f32, "正在下载校验文件…".to_owned(), "Downloading checksums…".to_owned())
                                }
                                crate::update_check::UpdateProgress::Downloading { downloaded, total } => {
                                    let p = if total > 0 {
                                        ((downloaded as f64 / total as f64) * 90.0).clamp(2.0, 92.0) as f32
                                    } else {
                                        25.0
                                    };
                                    let p_int = p as i32;
                                    if p_int == last_pct.get() && downloaded < total {
                                        return;
                                    }
                                    last_pct.set(p_int);
                                    let dl_mb = downloaded as f64 / (1024.0 * 1024.0);
                                    let tot_mb = total as f64 / (1024.0 * 1024.0);
                                    if total > 0 {
                                        (
                                            p,
                                            format!("正在下载更新… {dl_mb:.1} / {tot_mb:.1} MB"),
                                            format!("Downloading update… {dl_mb:.1} / {tot_mb:.1} MB"),
                                        )
                                    } else {
                                        (
                                            p,
                                            format!("正在下载更新… {dl_mb:.1} MB"),
                                            format!("Downloading update… {dl_mb:.1} MB"),
                                        )
                                    }
                                }
                                crate::update_check::UpdateProgress::Verifying => (
                                    94.0,
                                    "正在校验 SHA-256 完整性…".to_owned(),
                                    "Verifying SHA-256 checksum…".to_owned(),
                                ),
                                crate::update_check::UpdateProgress::Extracting => (
                                    97.0,
                                    "正在解压安装包…".to_owned(),
                                    "Extracting update…".to_owned(),
                                ),
                                crate::update_check::UpdateProgress::Applying => (
                                    99.0,
                                    "正在应用更新…".to_owned(),
                                    "Applying update…".to_owned(),
                                ),
                            };
                            let app_w_u = app_w_prog.clone();
                            let _ = slint::invoke_from_event_loop(move || {
                                if let Some(app) = app_w_u.upgrade() {
                                    let zh = app.global::<crate::I18n>().get_zh();
                                    app.set_update_progress_pct(pct);
                                    app.set_update_check_state(5);
                                    app.set_update_check_text(
                                        if zh { zh_msg } else { en_msg }.into(),
                                    );
                                }
                            });
                        },
                    )?;
                    let app_w_apply = app_w_bg.clone();
                    let _ = slint::invoke_from_event_loop(move || {
                        if let Some(app) = app_w_apply.upgrade() {
                            let zh = app.global::<crate::I18n>().get_zh();
                            app.set_update_progress_pct(99.0);
                            app.set_update_check_text(
                                tr(zh, "正在应用更新…", "Applying update…").into(),
                            );
                        }
                    });
                    crate::update_check::apply_staged_update(&staged)
                });

                in_flight_done.store(false, std::sync::atomic::Ordering::Release);
                let _ = slint::invoke_from_event_loop(move || {
                    let Some(app) = app_w_bg.upgrade() else {
                        return;
                    };
                    let zh = app.global::<crate::I18n>().get_zh();
                    match result {
                        Ok(crate::update_check::UpdateApplyResult::Restarting) => {
                            app.set_update_progress_pct(100.0);
                            app.set_update_check_state(6);
                            app.set_update_check_text(
                                tr(zh, "更新完成，正在重启…", "Update installed, restarting…")
                                    .into(),
                            );
                            let app_q = app.as_weak();
                            slint::Timer::single_shot(
                                std::time::Duration::from_millis(300),
                                move || {
                                    if let Some(a) = app_q.upgrade() {
                                        a.invoke_quit_app();
                                    }
                                },
                            );
                        }
                        Ok(crate::update_check::UpdateApplyResult::DownloadedToDir(dir)) => {
                            app.set_update_progress_pct(100.0);
                            app.set_update_check_state(6);
                            let p = dir.display().to_string();
                            app.set_update_check_text(
                                if zh {
                                    format!("已下载并校验至：{p}（目录无写入权限，请手动替换）")
                                } else {
                                    format!("Verified update saved to: {p}")
                                }
                                .into(),
                            );
                        }
                        Err(err) => {
                            tracing::warn!("update install failed: {err}");
                            app.set_update_progress_pct(0.0);
                            app.set_update_check_state(4);
                            app.set_update_check_text(
                                if zh {
                                    format!("自动更新失败：{err}。可打开 Releases 手动下载。")
                                } else {
                                    format!("Update failed: {err}. Open Releases to download.")
                                }
                                .into(),
                            );
                        }
                    }
                });
            });
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_send_chat(move |message| {
            let body = message.trim();
            let has_pending = !rt.state.borrow().pending_chat_images.is_empty();
            if body.is_empty() && !has_pending {
                return;
            }
            let c = core.borrow();
            let cfg = c.config_copy();
            if !c.is_connected() {
                let zh = is_zh(cfg.ui.language);
                c.push_system_notice(tr(
                    zh,
                    "当前未连接服务器，消息草稿已保留。",
                    "Not connected to a server; draft preserved.",
                ));
                return;
            }
            let pending_bytes: Vec<Vec<u8>> = {
                let mut st = rt.state.borrow_mut();
                let bytes: Vec<Vec<u8>> = st
                    .pending_chat_images
                    .drain(..)
                    .map(|img| img.raw_bytes.clone())
                    .collect();
                if !bytes.is_empty()
                    && let Some(app) = app_w.upgrade()
                {
                    sync_pending_chat_images_ui(&app, &[]);
                }
                bytes
            };
            let snap = c.snapshot();
            let target = rt.state.borrow().chat_target;
            if !pending_bytes.is_empty() {
                let cmd_target = match target {
                    ChatSendTarget::CurrentChannel => {
                        let cid = snap
                            .own_session
                            .and_then(|sid| snap.users.get(&sid))
                            .map(|u| u.channel_id);
                        ChatMessageTarget::Channel(cid)
                    }
                    ChatSendTarget::Channel(cid) => ChatMessageTarget::Channel(Some(cid)),
                    ChatSendTarget::ChannelTree(cid) => ChatMessageTarget::Tree(cid),
                    ChatSendTarget::DirectUser(sid) => ChatMessageTarget::DirectUser(sid),
                };
                c.send(CoreCommand::SendRichMessage {
                    target: cmd_target,
                    text: body.to_owned(),
                    images: pending_bytes,
                });
            } else {
                match target {
                    ChatSendTarget::CurrentChannel => {
                        let cid = snap
                            .own_session
                            .and_then(|sid| snap.users.get(&sid))
                            .map(|u| u.channel_id);
                        c.send(CoreCommand::SendText {
                            channel_id: cid,
                            message: body.to_owned(),
                        });
                    }
                    ChatSendTarget::Channel(cid) => {
                        c.send(CoreCommand::SendText {
                            channel_id: Some(cid),
                            message: body.to_owned(),
                        });
                    }
                    ChatSendTarget::ChannelTree(cid) => {
                        c.send(CoreCommand::SendTreeText {
                            channel_id: cid,
                            message: body.to_owned(),
                        });
                    }
                    ChatSendTarget::DirectUser(sid) => {
                        c.send(CoreCommand::SendDirectText {
                            session: sid,
                            message: body.to_owned(),
                        });
                    }
                }
            }
            if let Some(app) = app_w.upgrade() {
                app.set_chat_draft("".into());
            }
        });
    }

    {
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_try_paste_chat_image(move || {
            let Some(media) = read_clipboard_media() else {
                return false;
            };
            let Some(app) = app_w.upgrade() else {
                return false;
            };
            let mut consumed = false;
            if !media.images.is_empty() {
                let added = {
                    let mut st = rt.state.borrow_mut();
                    stage_pending_chat_images(&app, &mut st, &media.images)
                };
                if added > 0 {
                    consumed = true;
                }
            }
            if let Some(txt) = media.text
                && !txt.trim().is_empty()
            {
                append_draft_text(&app, &txt);
                consumed = true;
            }
            if consumed {
                app.invoke_focus_chat_input();
            }
            consumed
        });
    }

    {
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_remove_pending_chat_image(move |idx| {
            if idx >= 0
                && let Some(app) = app_w.upgrade()
            {
                let mut st = rt.state.borrow_mut();
                remove_pending_chat_image_at(&app, &mut st, idx as usize);
            }
        });
    }

    {
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_clear_pending_chat_images(move || {
            if let Some(app) = app_w.upgrade() {
                let mut st = rt.state.borrow_mut();
                clear_pending_chat_images_ui(&app, &mut st);
            }
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_chat_image_clicked(move |chat_idx| {
            if chat_idx < 0 {
                return;
            }
            let Some(app) = app_w.upgrade() else { return };
            let snap = core.borrow().snapshot();
            let Some(entry) = snap.chat_log.get(chat_idx as usize) else {
                return;
            };
            if entry.inline_images.is_empty() {
                return;
            }
            let title = format!("{} · {}", entry.sender, entry.timestamp);
            let mut st = rt.state.borrow_mut();
            st.viewer_return_modal.clear();
            st.viewer_images = entry.inline_images.clone();
            st.viewer_index = 0;
            st.viewer_title = title;
            sync_image_viewer_ui(&app, &st, true);
            app.invoke_dismiss_overlays();
            app.set_active_modal("image-viewer".into());
        });
    }

    {
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_viewer_prev_image(move || {
            let Some(app) = app_w.upgrade() else { return };
            let mut st = rt.state.borrow_mut();
            if st.viewer_index > 0 {
                st.viewer_index -= 1;
                sync_image_viewer_ui(&app, &st, true);
            }
        });
    }

    {
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_viewer_next_image(move || {
            let Some(app) = app_w.upgrade() else { return };
            let mut st = rt.state.borrow_mut();
            if st.viewer_index + 1 < st.viewer_images.len() {
                st.viewer_index += 1;
                sync_image_viewer_ui(&app, &st, true);
            }
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        app.on_viewer_save_image(move || {
            let img_opt = {
                let st = rt.state.borrow();
                st.viewer_images.get(st.viewer_index).cloned()
            };
            let Some(img) = img_opt else { return };
            let zh = core.borrow().is_zh();
            let title = tr(zh, "保存聊天图片", "Save Chat Image");
            let ext = if img.ext.is_empty() {
                "png"
            } else {
                img.ext.as_str()
            };
            let stamp = chrono::Local::now().format("%Y%m%d-%H%M%S").to_string();
            let default_name = format!("rustle-image-{stamp}.{ext}");
            if let Some(path) = save_image_file(title, &default_name, ext) {
                let _ = std::fs::write(&path, &img.raw_bytes);
            }
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_detail_open_image(move |img_idx| {
            if img_idx < 0 {
                return;
            }
            let Some(app) = app_w.upgrade() else { return };
            let snap = core.borrow().snapshot();
            let mut st = rt.state.borrow_mut();
            let (kind, id) = st
                .detail_target
                .clone()
                .unwrap_or_else(|| (app.get_detail_kind().to_string(), app.get_detail_id().max(0) as u32));
            let resolved = match kind.as_str() {
                "channel" => snap
                    .channels
                    .get(&id)
                    .map(|ch| (ch.name.clone(), ch.description_images.clone())),
                "user" => snap
                    .users
                    .get(&id)
                    .map(|u| (u.name.clone(), u.comment_images.clone())),
                "server" => snap
                    .server_info
                    .as_ref()
                    .map(|si| (format!("{}:{}", si.host, si.port), si.welcome_images.clone())),
                _ => None,
            };
            let Some((title, images)) = resolved else { return };
            let idx = img_idx as usize;
            if idx >= images.len() {
                return;
            }
            st.viewer_return_modal = "detail".to_owned();
            st.viewer_images = images;
            st.viewer_index = idx;
            st.viewer_title = title;
            sync_image_viewer_ui(&app, &st, true);
            app.invoke_dismiss_overlays();
            app.set_active_modal("image-viewer".into());
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_detail_edit_clicked(move |kind, raw_id| {
            let Some(app) = app_w.upgrade() else { return };
            let id = raw_id.max(0) as u32;
            let c = core.borrow();
            let snap = c.snapshot();
            match kind.as_str() {
                "channel" => {
                    if let Some(ch) = snap.channels.get(&id) {
                        let others = {
                            let mut st = rt.state.borrow_mut();
                            st.detail_target = None;
                            st.last_acl_snapshot = None;
                            st.last_acl_seq = 0;
                            st.editing_acl = None;
                            let UiState {
                                ref mut cm_desc_loaded_src,
                                ref mut cm_desc_images,
                                ref mut avatar_cache,
                                ref mut edit_parent_ids,
                                ..
                            } = *st;
                            let o = open_channel_modal(
                                &app,
                                &snap,
                                ch,
                                cm_desc_loaded_src,
                                cm_desc_images,
                                avatar_cache,
                            );
                            sync_channel_modal_parent_list(
                                &app,
                                &snap,
                                id,
                                edit_parent_ids,
                                false,
                            );
                            o
                        };
                        rt.state.borrow_mut().link_other_ids = others;
                        app.set_cm_tab(1);
                        app.set_cm_create_mode(false);
                        app.set_cm_acl_error("".into());
                        request_missing_channel_desc(&c, &snap, id);
                        c.send(CoreCommand::QueryAcl(id));
                    }
                }
                "user" if snap.users.get(&id).is_some_and(|u| u.is_self) => {
                    rt.state.borrow_mut().detail_target = None;
                    drop(c);
                    open_own_comment_modal(&app, &core, &rt);
                }
                _ => {}
            }
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_open_channel_desc_image(move |img_idx| {
            if img_idx < 0 {
                return;
            }
            let Some(app) = app_w.upgrade() else { return };
            let cid = app.get_cm_id().max(0) as u32;
            let idx = img_idx as usize;
            let found = core.borrow().with_snapshot(|snap| {
                let ch = snap.channels.get(&cid)?;
                if idx >= ch.description_images.len() {
                    return None;
                }
                Some((ch.description_images.clone(), ch.name.clone()))
            });
            let Some((images, title)) = found else { return };
            let mut st = rt.state.borrow_mut();
            st.viewer_return_modal = "channel-menu".to_owned();
            st.viewer_images = images;
            st.viewer_index = idx;
            st.viewer_title = title;
            sync_image_viewer_ui(&app, &st, true);
            app.invoke_dismiss_overlays();
            app.set_active_modal("image-viewer".into());
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_open_user_comment_image(move |img_idx| {
            if img_idx < 0 {
                return;
            }
            let Some(app) = app_w.upgrade() else { return };
            let sid = app.get_um_session().max(0) as u32;
            let idx = img_idx as usize;
            let found = core.borrow().with_snapshot(|snap| {
                let u = snap.users.get(&sid)?;
                if idx >= u.comment_images.len() {
                    return None;
                }
                Some((u.comment_images.clone(), u.name.clone()))
            });
            let Some((images, title)) = found else { return };
            let mut st = rt.state.borrow_mut();
            st.viewer_return_modal = "user-menu".to_owned();
            st.viewer_images = images;
            st.viewer_index = idx;
            st.viewer_title = title;
            sync_image_viewer_ui(&app, &st, true);
            app.invoke_dismiss_overlays();
            app.set_active_modal("image-viewer".into());
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_open_server_welcome_image(move |img_idx| {
            if img_idx < 0 {
                return;
            }
            let Some(app) = app_w.upgrade() else { return };
            let idx = img_idx as usize;
            let found = core.borrow().with_snapshot(|snap| {
                let si = snap.server_info.as_ref()?;
                if idx >= si.welcome_images.len() {
                    return None;
                }
                Some((si.welcome_images.clone(), format!("{}:{}", si.host, si.port)))
            });
            let Some((images, title)) = found else { return };
            let mut st = rt.state.borrow_mut();
            st.viewer_return_modal = "server".to_owned();
            st.viewer_images = images;
            st.viewer_index = idx;
            st.viewer_title = title;
            sync_image_viewer_ui(&app, &st, true);
            app.invoke_dismiss_overlays();
            app.set_active_modal("image-viewer".into());
        });
    }

    // ---- Connect & Bookmarks ----
    {
        let core = Rc::clone(&core);
        app.on_ping_bookmarks_clicked(move || {
            let c = core.borrow();
            let targets: Vec<(String, u16)> = c
                .config_copy()
                .servers
                .into_iter()
                .map(|s| (s.host, s.port))
                .collect();
            if !targets.is_empty() {
                c.send(CoreCommand::PingServers(targets));
            }
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_bookmark_fill_clicked(move |idx| {
            let Some(app) = app_w.upgrade() else { return };
            let i = idx.max(0) as usize;
            let (cfg, snap) = {
                let c = core.borrow();
                (c.config_copy(), c.snapshot())
            };
            rt.state.borrow_mut().selected_bookmark = Some(i);
            sync_bookmarks_model(&app, &cfg, &snap, Some(i));
            if let Some(srv) = cfg.servers.get(i) {
                fill_connect_fields_from_bookmark(&app, srv);
            }
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_bookmark_connect_clicked(move |idx| {
            let Some(app) = app_w.upgrade() else { return };
            let i = idx.max(0) as usize;
            let c = core.borrow();
            let cfg = c.config_copy();
            if let Some(srv) = cfg.servers.get(i) {
                rt.state.borrow_mut().selected_bookmark = Some(i);
                app.set_active_modal("".into());
                c.send(CoreCommand::Connect {
                    host: srv.host.clone(),
                    port: srv.port,
                    username: srv.username.clone(),
                    password: srv.password.clone(),
                    tokens: srv.tokens.clone(),
                    initial_channel: parse_channel_path(&srv.channel),
                });
            }
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_bookmark_delete_clicked(move |idx| {
            let Some(app) = app_w.upgrade() else { return };
            let i = idx.max(0) as usize;
            let c = core.borrow();
            c.update_ui_settings(|cfg| {
                cfg.remove_server(i);
            });
            let cfg = c.config_copy();
            let snap = c.snapshot();
            rt.state.borrow_mut().selected_bookmark = None;
            sync_bookmarks_model(&app, &cfg, &snap, None);
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_save_bookmark_clicked(move |label, host, port, user, tokens_csv, channel, auto_conn| {
            let Some(app) = app_w.upgrade() else { return };
            let pass = app.get_server_pass();
            match parse_connect_inputs(&host, &port, &user, &pass, &channel) {
                Ok((h, p, u, pw, _ch)) => {
                    app.set_connect_error("".into());
                    let nm_trim = label.trim().to_owned();
                    let name = if nm_trim.is_empty() {
                        format!("{h}:{p}")
                    } else {
                        nm_trim
                    };
                    let tokens = parse_tokens_csv(&tokens_csv);
                    let c = core.borrow();
                    c.update_ui_settings(|cfg| {
                        cfg.upsert_server(SavedServer {
                            name,
                            host: h,
                            port: p,
                            username: u,
                            password: pw,
                            tokens,
                            channel: channel.trim().to_owned(),
                            auto_connect: auto_conn,
                        });
                    });
                    let cfg = c.config_copy();
                    let snap = c.snapshot();
                    let sel = rt.state.borrow().selected_bookmark;
                    sync_bookmarks_model(&app, &cfg, &snap, sel);
                }
                Err(msg) => app.set_connect_error(msg.into()),
            }
        });
    }

    {
        let core = Rc::clone(&core);
        let app_w = app.as_weak();
        app.on_connect_submitted(move |host, port, user, pass, tokens_csv, channel| {
            let Some(app) = app_w.upgrade() else { return };
            match parse_connect_inputs(&host, &port, &user, &pass, &channel) {
                Ok((h, p, u, pw, ch_path)) => {
                    let tokens = parse_tokens_csv(&tokens_csv);
                    app.set_connect_error("".into());
                    app.set_active_modal("".into());
                    let c = core.borrow();
                    c.update_ui_settings(|cfg| {
                        cfg.last_host = h.clone();
                        cfg.last_port = p;
                        cfg.last_username = u.clone();
                    });
                    c.send(CoreCommand::Connect {
                        host: h,
                        port: p,
                        username: u,
                        password: pw,
                        tokens,
                        initial_channel: ch_path,
                    });
                }
                Err(msg) => app.set_connect_error(msg.into()),
            }
        });
    }

    // ---- Settings ----
    fn commit_settings_from_ui(
        app: &AppWindow,
        core: &Rc<RefCell<CoreEngine>>,
        rt: &Rc<UiRuntime>,
        hotkeys_cb: &Rc<dyn Fn(bool, PttKeyBind, ShortcutsConfig)>,
        capture_cb: &Rc<dyn Fn(bool)>,
        close_after: bool,
    ) {
        if app.get_set_hotkey_capture_slot() >= 0 || app.get_set_ptt_capturing() {
            app.set_set_hotkey_capture_slot(-1);
            app.set_set_ptt_capturing(false);
            capture_cb(false);
        }
        if close_after
            && (app.get_set_vp_enrolling()
                || core.borrow().diagnostics_snapshot().voiceprint_enrolling)
        {
            app.set_set_vp_enrolling(false);
            app.set_set_vp_enroll_pct(0.0);
            core.borrow().send(CoreCommand::CancelVoiceprintEnroll);
        }
        let (cfg, snap) = {
            let c = core.borrow();
            (c.config_copy(), c.snapshot())
        };
        let choices = rt.state.borrow().settings_choices.clone();
        let (mut new_audio, new_shortcuts, new_whisper, new_network, new_ui, new_tts) =
            read_settings_from_ui(app, &cfg, &snap.devices, &snap, &choices);
        new_audio.custom_cue_paths = rt.state.borrow().pending_custom_cues.clone();

        let saved_theme = new_ui.theme;
        let saved_lang = new_ui.language;
        let new_launch = new_ui.launch_at_startup;
        let new_start_min = new_ui.start_minimized_to_tray;
        let new_proto = app.get_set_mumble_url_handler();
        let (prev_launch, prev_start_min, prev_proto) = rt
            .state
            .borrow()
            .settings_snapshot_before_open
            .as_ref()
            .map(|s| (s.launch_at_startup, s.start_minimized_to_tray, s.mumble_url_handler))
            .unwrap_or((new_launch, new_start_min, new_proto));
        {
            let c = core.borrow();
            c.update_ui_settings(|cfg_mut| {
                cfg_mut.ui = new_ui;
                cfg_mut.audio = new_audio.clone();
                cfg_mut.tts = new_tts.clone();
                cfg_mut.shortcuts = new_shortcuts;
                cfg_mut.whisper = new_whisper.clone();
                cfg_mut.network = new_network.clone();
            });
            c.update_audio_config(new_audio.clone());
            c.send(CoreCommand::UpdateTtsSettings(new_tts));
            c.send(CoreCommand::UpdateShortcutsConfig(new_shortcuts));
            c.send(CoreCommand::UpdateWhisperConfig(new_whisper));
            c.send(CoreCommand::UpdateNetworkConfig(new_network));
        }

        if (new_launch != prev_launch || (new_launch && new_start_min != prev_start_min))
            && let Err(e) = crate::platform_os::set_autostart_enabled(new_launch, new_start_min)
        {
            tracing::warn!(error = %e, "failed to update launch-at-startup setting");
            let msg = if is_zh(saved_lang) {
                format!("开机自启设置失败：{e}")
            } else {
                format!("Failed to update launch-at-startup: {e}")
            };
            core.borrow().push_system_notice(&msg);
        }
        if new_proto != prev_proto
            && let Err(e) = crate::platform_os::set_mumble_url_handler(new_proto)
        {
            tracing::warn!(error = %e, "failed to update mumble:// handler");
            let msg = if is_zh(saved_lang) {
                format!("mumble:// 协议关联设置失败：{e}")
            } else {
                format!("Failed to update mumble:// handler: {e}")
            };
            core.borrow().push_system_notice(&msg);
        }

        let (was_preview, was_loopback) = {
            let mut st = rt.state.borrow_mut();
            let p = st.mic_preview;
            let l = st.loopback_test;
            if close_after {
                st.mic_preview = false;
                st.loopback_test = false;
                st.last_preview_audio = None;
                st.vp_enroll_seen_active = false;
                st.pending_custom_cues.clear();
                st.settings_snapshot_before_open = None;
            } else {
                if p || l || app.get_set_vp_enrolling() {
                    st.last_preview_audio = Some(new_audio.clone());
                }
                st.settings_snapshot_before_open = Some(SettingsOpenSnapshot {
                    theme: saved_theme,
                    language: saved_lang,
                    audio: new_audio.clone(),
                    launch_at_startup: new_launch,
                    start_minimized_to_tray: new_start_min,
                    mumble_url_handler: new_proto,
                });
            }
            st.meta.transmit_mode = new_audio.transmit_mode;
            st.meta.ptt_key = new_audio.ptt_key;
            st.meta.aec_enabled = new_audio.enable_aec3 && new_audio.loopback_aec_enabled;
            (p, l)
        };
        app.set_settings_vol_dragging(false);
        app.set_set_bitrate_edited(false);
        if close_after {
            if was_preview {
                app.set_set_mic_preview(false);
                core.borrow().send(CoreCommand::SetAudioPreview(false));
            }
            if was_loopback {
                app.set_set_loopback_test(false);
                core.borrow().send(CoreCommand::SetLoopbackTest(false));
            }
        }
        hotkeys_cb(
            new_audio.transmit_mode == ConfigTransmitMode::PushToTalk,
            new_audio.ptt_key,
            new_shortcuts,
        );
        if close_after {
            app.set_set_applied_notice("".into());
            app.set_active_modal("".into());
            rt.refresh_from_core(app);
        } else {
            rt.refresh_from_core(app);
            app.set_set_applied_notice(
                if is_zh(saved_lang) {
                    "已应用"
                } else {
                    "Applied"
                }
                .into(),
            );
        }
    }
    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        let hotkeys_cb = Rc::clone(&hooks.on_hotkeys_changed);
        let capture_cb = Rc::clone(&hooks.on_set_ptt_capture);
        app.on_save_settings_clicked(move || {
            let Some(app) = app_w.upgrade() else { return };
            commit_settings_from_ui(&app, &core, &rt, &hotkeys_cb, &capture_cb, true);
        });
    }
    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        let hotkeys_cb = Rc::clone(&hooks.on_hotkeys_changed);
        let capture_cb = Rc::clone(&hooks.on_set_ptt_capture);
        app.on_apply_settings_clicked(move || {
            let Some(app) = app_w.upgrade() else { return };
            commit_settings_from_ui(&app, &core, &rt, &hotkeys_cb, &capture_cb, false);
        });
    }

    {
        let app_w = app.as_weak();
        let capture_cb = Rc::clone(&hooks.on_set_ptt_capture);
        app.on_start_ptt_capture(move || {
            let Some(app) = app_w.upgrade() else { return };
            app.set_set_hotkey_capture_slot(0);
            app.set_set_ptt_capturing(true);
            capture_cb(true);
        });
    }
    {
        let app_w = app.as_weak();
        let capture_cb = Rc::clone(&hooks.on_set_ptt_capture);
        app.on_cancel_ptt_capture(move || {
            let Some(app) = app_w.upgrade() else { return };
            app.set_set_hotkey_capture_slot(-1);
            app.set_set_ptt_capturing(false);
            capture_cb(false);
        });
    }
    {
        let app_w = app.as_weak();
        let capture_cb = Rc::clone(&hooks.on_set_ptt_capture);
        app.on_start_hotkey_capture(move |slot| {
            let Some(app) = app_w.upgrade() else { return };
            if !(0..=5).contains(&slot) {
                return;
            }
            app.set_set_hotkey_capture_slot(slot);
            app.set_set_ptt_capturing(slot == 0);
            capture_cb(true);
        });
    }
    {
        let app_w = app.as_weak();
        let capture_cb = Rc::clone(&hooks.on_set_ptt_capture);
        app.on_cancel_hotkey_capture(move || {
            let Some(app) = app_w.upgrade() else { return };
            app.set_set_hotkey_capture_slot(-1);
            app.set_set_ptt_capturing(false);
            capture_cb(false);
        });
    }
    {
        let core = Rc::clone(&core);
        let app_w = app.as_weak();
        app.on_force_tcp_toggled(move |v| {
            let Some(app) = app_w.upgrade() else { return };
            app.set_set_force_tcp(v);
            let c = core.borrow();
            c.with_snapshot(|snap| {
                let cfg = c.config_copy();
                sync_settings_server_limits(&app, &cfg, snap, app.get_set_lang_zh(), true);
            });
        });
    }
    {
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        let capture_cb = Rc::clone(&hooks.on_set_ptt_capture);
        let tray_avail = hooks.tray_available;
        app.on_ptt_capture_key_event(move |text| {
            let Some(app) = app_w.upgrade() else { return false };
            if cfg!(windows) && tray_avail {
                // Let WinTray Raw Input capture with full L/R modifier and Mouse 3/4/5 precision.
                return false;
            }
            let captured = crate::ui_modals::ptt_bind_from_slint_key_text(text.as_str());
            rt.apply_captured_ptt_key(&app, captured);
            capture_cb(false);
            true
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_apply_audio_preset(move |preset_id| {
            let Some(app) = app_w.upgrade() else { return };
            let zh = app.get_set_lang_zh();
            app.set_set_applied_notice("".into());
            apply_audio_preset_to_ui(&app, preset_id, zh);
            let c = core.borrow();
            if !(app.get_set_mic_preview()
                || app.get_set_loopback_test()
                || app.get_set_vp_enrolling()
                || c.is_audio_active())
            {
                return;
            }
            let base_audio = c.with_config(|cfg| cfg.audio.clone());
            let audio = read_audio_preview_from_ui(&app, &base_audio);
            let changed = {
                let mut st = rt.state.borrow_mut();
                if st.last_preview_audio.as_ref() != Some(&audio) {
                    st.last_preview_audio = Some(audio.clone());
                    true
                } else {
                    false
                }
            };
            if changed {
                c.send(CoreCommand::PreviewAudioSettings(audio));
            }
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_preview_audio_changed(move || {
            let Some(app) = app_w.upgrade() else { return };
            let c = core.borrow();
            if app.get_active_modal().as_str() == "settings" {
                let zh = app.global::<crate::I18n>().get_zh();
                sync_tse_inventory_ui(
                    &app,
                    c.config_dir(),
                    tse_device_from_idx(app.get_set_tse_device_idx()),
                    zh,
                );
            }
            if !(app.get_set_mic_preview()
                || app.get_set_loopback_test()
                || app.get_set_vp_enrolling()
                || c.is_audio_active())
            {
                return;
            }
            let base_audio = c.with_config(|cfg| cfg.audio.clone());
            let audio = read_audio_preview_from_ui(&app, &base_audio);
            let changed = {
                let mut st = rt.state.borrow_mut();
                if st.last_preview_audio.as_ref() != Some(&audio) {
                    st.last_preview_audio = Some(audio.clone());
                    true
                } else {
                    false
                }
            };
            if changed {
                c.send(CoreCommand::PreviewAudioSettings(audio));
            }
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_start_voiceprint_enroll(move || {
            let Some(app) = app_w.upgrade() else { return };
            {
                let c = core.borrow();
                let base_audio = c.with_config(|cfg| cfg.audio.clone());
                let audio = read_audio_preview_from_ui(&app, &base_audio);
                let changed = {
                    let mut st = rt.state.borrow_mut();
                    st.vp_enroll_seen_active = true;
                    st.mic_monitor_cache.enrolling = Some(true);
                    if st.last_preview_audio.as_ref() != Some(&audio) {
                        st.last_preview_audio = Some(audio.clone());
                        true
                    } else {
                        false
                    }
                };
                c.send(CoreCommand::StartVoiceprintEnroll);
                if changed {
                    c.send(CoreCommand::PreviewAudioSettings(audio));
                }
            }
            app.set_set_vp_enrolling(true);
            app.set_set_vp_enroll_pct(0.0);
            rt.sync_diag_timer(&app, true);
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_cancel_voiceprint_enroll(move || {
            let Some(app) = app_w.upgrade() else { return };
            {
                let mut st = rt.state.borrow_mut();
                st.last_preview_audio = None;
                st.vp_enroll_seen_active = false;
            }
            core.borrow().send(CoreCommand::CancelVoiceprintEnroll);
            app.set_set_vp_enrolling(false);
            app.set_set_vp_enroll_pct(0.0);
            let active = core.borrow().is_audio_active();
            rt.sync_diag_timer(&app, active);
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_clear_voiceprint(move || {
            let Some(app) = app_w.upgrade() else { return };
            let choices = {
                let mut st = rt.state.borrow_mut();
                st.last_preview_audio = None;
                st.settings_choices.clone()
            };
            let zh = app.global::<crate::I18n>().get_zh();
            let c = core.borrow();
            c.send(CoreCommand::ClearVoiceprint);
            app.set_set_vp_has_profile(false);
            app.set_set_vp_has_ref_wav(false);
            app.set_set_vp_legacy(false);
            app.set_set_vp_frames(0);
            app.set_set_vp_mode_idx(0);
            app.set_set_vp_enabled(false);
            sync_settings_choice_labels(&app, &choices, zh);
            sync_tse_inventory_ui(
                &app,
                c.config_dir(),
                tse_device_from_idx(app.get_set_tse_device_idx()),
                zh,
            );
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_refresh_tse_assets(move || {
            let Some(app) = app_w.upgrade() else { return };
            if !app.get_set_tse_downloading() {
                rt.state.borrow_mut().tse_download_cancel = None;
            }
            let zh = app.global::<crate::I18n>().get_zh();
            let c = core.borrow();
            sync_tse_inventory_ui(
                &app,
                c.config_dir(),
                tse_device_from_idx(app.get_set_tse_device_idx()),
                zh,
            );
            c.send(CoreCommand::ReloadTseAssets);
        });
    }

    {
        let core = Rc::clone(&core);
        app.on_open_tse_dir(move || {
            open_directory_in_explorer(&tse_dir(core.borrow().config_dir()));
        });
    }

    {
        let rt = Rc::clone(&runtime);
        app.on_cancel_tse_download(move || {
            if let Some(flag) = rt.state.borrow().tse_download_cancel.as_ref() {
                flag.store(true, Ordering::Relaxed);
            }
        });
    }

    {
        let core = Rc::clone(&core);
        let app_w = app.as_weak();
        app.on_import_tse_asset(move || {
            let Some(app) = app_w.upgrade() else { return };
            if app.get_set_tse_downloading() {
                return;
            }
            let zh = app.global::<crate::I18n>().get_zh();
            let title = tr(
                zh,
                "选择因果声纹模型或运行库文件",
                "Select Causal TSE Model or Runtime File",
            );
            let Some(path) = pick_tse_asset_file(title) else {
                return;
            };
            let cfg_dir = core.borrow().config_dir().to_path_buf();
            match crate::tse_assets::import_local_tse_asset(&cfg_dir, &path) {
                Ok(files) => {
                    let list = files.join(", ");
                    app.set_set_tse_download_error("".into());
                    app.set_set_tse_download_status(
                        if zh {
                            format!("已校验并导入：{list}")
                        } else {
                            format!("Verified and imported: {list}")
                        }
                        .into(),
                    );
                    app.invoke_refresh_tse_assets();
                }
                Err(err) => {
                    app.set_set_tse_download_status("".into());
                    app.set_set_tse_download_error(
                        if zh {
                            format!("导入失败：{err}")
                        } else {
                            format!("Import failed: {err}")
                        }
                        .into(),
                    );
                }
            }
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_download_tse_assets(move || {
            let Some(app) = app_w.upgrade() else { return };
            if app.get_set_tse_downloading() {
                return;
            }
            let zh = app.global::<crate::I18n>().get_zh();
            let cfg_dir = core.borrow().config_dir().to_path_buf();
            let device = tse_device_from_idx(app.get_set_tse_device_idx());
            let custom_mirror = app.get_set_tse_mirror_url().trim().to_owned();
            let cancel = Arc::new(AtomicBool::new(false));
            rt.state.borrow_mut().tse_download_cancel = Some(Arc::clone(&cancel));
            app.set_set_tse_downloading(true);
            app.set_set_tse_download_pct(0.0);
            app.set_set_tse_download_error("".into());
            app.set_set_tse_download_status(tr(zh, "准备下载组件…", "Preparing download…").into());

            let app_w_bg = app.as_weak();
            let _ = std::thread::Builder::new()
                .name("rustle-tse-dl".to_owned())
                .spawn(move || {
                    let last_pct = std::cell::Cell::new(-1i32);
                    let app_w_prog = app_w_bg.clone();
                    let result = crate::tse_assets::download_missing_tse_assets(
                        &cfg_dir,
                        device,
                        &custom_mirror,
                        &cancel,
                        |prog| {
                            let (pct_opt, zh_msg, en_msg) = match prog {
                                crate::tse_assets::TseDownloadProgress::Probing { item_label } => {
                                    last_pct.set(-1);
                                    (
                                        None,
                                        format!("正在测速选择最佳下载源 ({item_label})…"),
                                        format!("Selecting fastest download source ({item_label})…"),
                                    )
                                }
                                crate::tse_assets::TseDownloadProgress::Starting {
                                    item_label,
                                    mirror_host,
                                } => {
                                    last_pct.set(-1);
                                    (
                                        None,
                                        format!("正在连接 {mirror_host} 下载 {item_label}…"),
                                        format!("Connecting to {mirror_host} for {item_label}…"),
                                    )
                                }
                                crate::tse_assets::TseDownloadProgress::Downloading {
                                    item_label,
                                    mirror_host,
                                    downloaded,
                                    total,
                                    overall_pct,
                                } => {
                                    let p_int = i32::from(overall_pct);
                                    if p_int == last_pct.get() && (total == 0 || downloaded < total)
                                    {
                                        return;
                                    }
                                    last_pct.set(p_int);
                                    let dl_mb = downloaded as f64 / (1024.0 * 1024.0);
                                    let tot_mb = total as f64 / (1024.0 * 1024.0);
                                    let (zm, em) = if total > 0 {
                                        (
                                            format!(
                                                "正在下载 {item_label} ({mirror_host})… {dl_mb:.1} / {tot_mb:.1} MB"
                                            ),
                                            format!(
                                                "Downloading {item_label} ({mirror_host})… {dl_mb:.1} / {tot_mb:.1} MB"
                                            ),
                                        )
                                    } else {
                                        (
                                            format!(
                                                "正在下载 {item_label} ({mirror_host})… {dl_mb:.1} MB"
                                            ),
                                            format!(
                                                "Downloading {item_label} ({mirror_host})… {dl_mb:.1} MB"
                                            ),
                                        )
                                    };
                                    (Some(f32::from(overall_pct)), zm, em)
                                }
                                crate::tse_assets::TseDownloadProgress::Verifying { item_label } => {
                                    last_pct.set(-1);
                                    (
                                        None,
                                        format!("正在校验 {item_label} SHA-256…"),
                                        format!("Verifying {item_label} SHA-256…"),
                                    )
                                }
                                crate::tse_assets::TseDownloadProgress::Extracting { item_label } => {
                                    last_pct.set(-1);
                                    (
                                        None,
                                        format!("正在解压 {item_label}…"),
                                        format!("Extracting {item_label}…"),
                                    )
                                }
                            };
                            let app_w_u = app_w_prog.clone();
                            let _ = slint::invoke_from_event_loop(move || {
                                if let Some(app) = app_w_u.upgrade() {
                                    let zh = app.global::<crate::I18n>().get_zh();
                                    if let Some(p) = pct_opt {
                                        app.set_set_tse_download_pct(p);
                                    }
                                    app.set_set_tse_download_status(
                                        if zh { zh_msg } else { en_msg }.into(),
                                    );
                                }
                            });
                        },
                    );

                    let _ = slint::invoke_from_event_loop(move || {
                        if let Some(app) = app_w_bg.upgrade() {
                            let zh = app.global::<crate::I18n>().get_zh();
                            app.set_set_tse_downloading(false);
                            match result {
                                Ok(_) => {
                                    app.set_set_tse_download_pct(100.0);
                                    app.set_set_tse_download_error("".into());
                                    app.set_set_tse_download_status(
                                        tr(
                                            zh,
                                            "组件下载并校验完成",
                                            "Assets downloaded and verified",
                                        )
                                        .into(),
                                    );
                                }
                                Err(err) if err == "cancelled" => {
                                    app.set_set_tse_download_pct(0.0);
                                    app.set_set_tse_download_error("".into());
                                    app.set_set_tse_download_status(
                                        tr(zh, "已取消下载", "Download cancelled").into(),
                                    );
                                }
                                Err(err) => {
                                    app.set_set_tse_download_pct(0.0);
                                    app.set_set_tse_download_status("".into());
                                    app.set_set_tse_download_error(
                                        if zh {
                                            format!("下载失败：{err}")
                                        } else {
                                            format!("Download failed: {err}")
                                        }
                                        .into(),
                                    );
                                }
                            }
                            app.invoke_refresh_tse_assets();
                        }
                    });
                });
        });
    }

    // Footer speaking-mode dropdown: switch PTT / VAD / Continuous without opening Settings.
    app.set_app_version(env!("CARGO_PKG_VERSION").into());
    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        let hotkeys_cb = Rc::clone(&hooks.on_hotkeys_changed);
        app.on_quick_tx_mode(move |idx| {
            let Some(app) = app_w.upgrade() else { return };
            let cfg = core.borrow().config_copy();
            let mode = match idx {
                0 => ConfigTransmitMode::PushToTalk,
                2 => ConfigTransmitMode::Continuous,
                _ => ConfigTransmitMode::Vad,
            };
            let mut new_audio = cfg.audio.clone();
            new_audio.transmit_mode = mode;
            core.borrow().update_audio_config(new_audio.clone());
            rt.state.borrow_mut().meta.transmit_mode = mode;
            hotkeys_cb(
                mode == ConfigTransmitMode::PushToTalk,
                new_audio.ptt_key,
                cfg.shortcuts,
            );
            // Keep the Settings modal combobox in sync.
            let modes = app.get_set_tx_modes();
            if let Some(label) = modes.row_data(idx.max(0) as usize) {
                app.set_set_tx_idx(idx);
                app.set_set_tx_val(label);
            }
            app.set_tx_mode_idx(idx);
            rt.refresh_from_core(&app);
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_toggle_mic_preview(move |enabled| {
            let in_settings = {
                rt.state.borrow_mut().mic_preview = enabled;
                app_w
                    .upgrade()
                    .is_some_and(|a| a.get_active_modal().as_str() == "settings")
            };
            let (diag, active) = {
                let c = core.borrow();
                c.send(CoreCommand::SetAudioPreview(enabled));
                if enabled && in_settings && let Some(app) = app_w.upgrade() {
                    let base_audio = c.with_config(|cfg| cfg.audio.clone());
                    let audio = read_audio_preview_from_ui(&app, &base_audio);
                    let changed = {
                        let mut st = rt.state.borrow_mut();
                        if st.last_preview_audio.as_ref() != Some(&audio) {
                            st.last_preview_audio = Some(audio.clone());
                            true
                        } else {
                            false
                        }
                    };
                    if changed {
                        c.send(CoreCommand::PreviewAudioSettings(audio));
                    }
                }
                (c.diagnostics_snapshot(), enabled || c.is_audio_active())
            };
            if let Some(app) = app_w.upgrade() {
                app.set_set_mic_preview(enabled);
                if app.get_active_modal().as_str() == "settings" {
                    let tab = app.get_set_tab();
                    if tab == 1 {
                        let mut st = rt.state.borrow_mut();
                        sync_mic_monitor_cached(&app, &diag, active, &mut st.mic_monitor_cache);
                    } else if tab == 6 {
                        let zh = app.global::<crate::I18n>().get_zh();
                        core.borrow().with_snapshot(|snap| {
                            sync_troubleshooting_summary(&app, &diag, active, snap, zh);
                        });
                    }
                }
                rt.sync_diag_timer(&app, active);
            }
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_toggle_loopback_test(move |enabled| {
            let in_settings = {
                rt.state.borrow_mut().loopback_test = enabled;
                app_w
                    .upgrade()
                    .is_some_and(|a| a.get_active_modal().as_str() == "settings")
            };
            let (diag, active) = {
                let c = core.borrow();
                c.send(CoreCommand::SetLoopbackTest(enabled));
                if enabled && in_settings && let Some(app) = app_w.upgrade() {
                    let base_audio = c.with_config(|cfg| cfg.audio.clone());
                    let audio = read_audio_preview_from_ui(&app, &base_audio);
                    let changed = {
                        let mut st = rt.state.borrow_mut();
                        if st.last_preview_audio.as_ref() != Some(&audio) {
                            st.last_preview_audio = Some(audio.clone());
                            true
                        } else {
                            false
                        }
                    };
                    if changed {
                        c.send(CoreCommand::PreviewAudioSettings(audio));
                    }
                }
                (c.diagnostics_snapshot(), enabled || c.is_audio_active())
            };
            if let Some(app) = app_w.upgrade() {
                app.set_set_loopback_test(enabled);
                if app.get_active_modal().as_str() == "settings" {
                    let tab = app.get_set_tab();
                    if tab == 1 {
                        let mut st = rt.state.borrow_mut();
                        sync_mic_monitor_cached(&app, &diag, active, &mut st.mic_monitor_cache);
                    } else if tab == 6 {
                        let zh = app.global::<crate::I18n>().get_zh();
                        core.borrow().with_snapshot(|snap| {
                            sync_troubleshooting_summary(&app, &diag, active, snap, zh);
                        });
                    }
                }
                rt.sync_diag_timer(&app, active);
            }
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_test_cue_clicked(move || {
            let Some(app) = app_w.upgrade() else { return };
            let custom_path = rt
                .state
                .borrow()
                .pending_custom_cues
                .get(CueKind::Connected.config_key())
                .cloned();
            let volume = (app.get_set_cue_vol_pct() / 100.0).clamp(0.0, 1.5);
            core.borrow().send(CoreCommand::PreviewCue {
                kind: CueKind::Connected,
                custom_path,
                volume,
            });
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_preview_cue_clicked(move |idx| {
            let Some(app) = app_w.upgrade() else { return };
            let Some(kind) = CueKind::from_index(idx.max(0) as usize) else {
                return;
            };
            let custom_path = rt
                .state
                .borrow()
                .pending_custom_cues
                .get(kind.config_key())
                .cloned();
            let volume = (app.get_set_cue_vol_pct() / 100.0).clamp(0.0, 1.5);
            core.borrow().send(CoreCommand::PreviewCue {
                kind,
                custom_path,
                volume,
            });
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_pick_custom_cue(move |idx| {
            let Some(app) = app_w.upgrade() else { return };
            let Some(kind) = CueKind::from_index(idx.max(0) as usize) else {
                return;
            };
            let zh = app.global::<crate::I18n>().get_zh();
            let title = tr(zh, "选择提示音文件 (WAV)", "Choose Cue Sound (WAV)");
            if let Some(path) = pick_audio_file(title) {
                match mumble_dsp::decode_wav_cue_48k(&path) {
                    Ok(_) => {
                        let path_str = path.display().to_string();
                        let snapshot_paths = {
                            let mut st = rt.state.borrow_mut();
                            st.pending_custom_cues
                                .insert(kind.config_key().to_owned(), path_str.clone());
                            st.pending_custom_cues.clone()
                        };
                        app.set_set_cue_error("".into());
                        sync_cue_rows(&app, &snapshot_paths, zh);
                        let volume = (app.get_set_cue_vol_pct() / 100.0).clamp(0.0, 1.5);
                        core.borrow().send(CoreCommand::PreviewCue {
                            kind,
                            custom_path: Some(path_str),
                            volume,
                        });
                    }
                    Err(e) => {
                        let msg = if zh {
                            format!("无法读取音频：{e}")
                        } else {
                            format!("Invalid WAV file: {e}")
                        };
                        app.set_set_cue_error(msg.into());
                    }
                }
            }
        });
    }

    {
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_reset_custom_cue(move |idx| {
            let Some(app) = app_w.upgrade() else { return };
            let Some(kind) = CueKind::from_index(idx.max(0) as usize) else {
                return;
            };
            let zh = app.global::<crate::I18n>().get_zh();
            let snapshot_paths = {
                let mut st = rt.state.borrow_mut();
                st.pending_custom_cues.remove(kind.config_key());
                st.pending_custom_cues.clone()
            };
            app.set_set_cue_error("".into());
            sync_cue_rows(&app, &snapshot_paths, zh);
        });
    }

    {
        let core = Rc::clone(&core);
        let app_w = app.as_weak();
        app.on_test_tts_clicked(move || {
            let Some(app) = app_w.upgrade() else { return };
            let zh = app.global::<crate::I18n>().get_zh();
            let volume = app.get_set_tts_vol_pct().round().clamp(0.0, 100.0) as u8;
            let rate = app.get_set_tts_rate().round().clamp(-10.0, 10.0) as i8;
            core.borrow().send(CoreCommand::PreviewTts {
                text: mumble_core::tts::format_tts_sample(zh),
                volume,
                rate,
            });
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_pick_own_avatar(move || {
            let (zh, avatar_budget) = {
                let c = core.borrow();
                let budget = c.with_snapshot(|snap| {
                    match snap
                        .server_info
                        .as_ref()
                        .and_then(|si| si.max_image_message_length)
                    {
                        Some(0) => 512 * 1024,
                        Some(n) => n as usize,
                        None => 128 * 1024,
                    }
                });
                (c.is_zh(), budget)
            };
            let title = tr(zh, "选择头像图片", "Choose Avatar");
            if let Some(path) = pick_image_file(title) {
                match prepare_upload_avatar_png(&path, avatar_budget) {
                    Ok(png) => {
                        core.borrow().send(CoreCommand::SetOwnAvatar(Some(png)));
                        if let Some(app) = app_w.upgrade() {
                            app.set_set_avatar_error("".into());
                            rt.refresh_from_core(&app);
                        }
                    }
                    Err(e) => {
                        core.borrow()
                            .push_system_notice(&format!("Avatar upload failed: {e}"));
                        if let Some(app) = app_w.upgrade() {
                            app.set_set_avatar_error(e.into());
                        }
                    }
                }
            }
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_clear_own_avatar(move || {
            core.borrow().send(CoreCommand::SetOwnAvatar(None));
            if let Some(app) = app_w.upgrade() {
                app.set_set_avatar_error("".into());
                rt.refresh_from_core(&app);
            }
        });
    }

    {
        let core = Rc::clone(&core);
        let app_w = app.as_weak();
        app.on_export_client_cert(move || {
            let Some(app) = app_w.upgrade() else { return };
            let zh = app.global::<crate::I18n>().get_zh();
            let title = tr(zh, "导出身份证书备份 (PEM)", "Export Identity Certificate Backup (PEM)");
            let Some(dest) = save_cert_pem_file(title, "rustle-identity.pem") else {
                return;
            };
            let cfg_dir = core.borrow().config_dir().to_path_buf();
            match export_client_identity_pem(&cfg_dir, &dest) {
                Ok(_) => {
                    let msg = if zh {
                        format!("已导出备份至：{}", dest.display())
                    } else {
                        format!("Exported backup to: {}", dest.display())
                    };
                    app.set_cert_status(msg.into());
                    app.set_cert_status_error(false);
                }
                Err(e) => {
                    let msg = if zh {
                        format!("导出失败：{e}")
                    } else {
                        format!("Export failed: {e}")
                    };
                    app.set_cert_status(msg.into());
                    app.set_cert_status_error(true);
                }
            }
        });
    }

    {
        let core = Rc::clone(&core);
        let app_w = app.as_weak();
        app.on_import_client_cert(move || {
            let Some(app) = app_w.upgrade() else { return };
            let zh = app.global::<crate::I18n>().get_zh();
            let title = tr(zh, "导入身份证书备份 (PEM)", "Import Identity Certificate Backup (PEM)");
            let Some(src) = pick_cert_pem_file(title) else {
                return;
            };
            let cfg_dir = core.borrow().config_dir().to_path_buf();
            match import_client_identity_pem(&cfg_dir, &src) {
                Ok(summary) => {
                    app.set_cert_path(summary.cert_path.into());
                    app.set_cert_sha1(summary.sha1_hex.into());
                    app.set_cert_sha256(summary.sha256_hex.into());
                    app.set_cert_status(
                        tr(
                            zh,
                            "已导入身份证书，下次重连生效。",
                            "Certificate imported; takes effect on next reconnect.",
                        )
                        .into(),
                    );
                    app.set_cert_status_error(false);
                }
                Err(e) => {
                    let msg = if zh {
                        format!("导入失败：{e}")
                    } else {
                        format!("Import failed: {e}")
                    };
                    app.set_cert_status(msg.into());
                    app.set_cert_status_error(true);
                }
            }
        });
    }

    {
        let core = Rc::clone(&core);
        let app_w = app.as_weak();
        app.on_regenerate_client_cert(move || {
            let Some(app) = app_w.upgrade() else { return };
            let zh = app.global::<crate::I18n>().get_zh();
            let cfg_dir = core.borrow().config_dir().to_path_buf();
            match regenerate_client_identity(&cfg_dir) {
                Ok(summary) => {
                    app.set_cert_path(summary.cert_path.into());
                    app.set_cert_sha1(summary.sha1_hex.into());
                    app.set_cert_sha256(summary.sha256_hex.into());
                    app.set_cert_status(
                        tr(
                            zh,
                            "已重新生成身份证书，下次重连生效。",
                            "Generated new client certificate; takes effect on next reconnect.",
                        )
                        .into(),
                    );
                    app.set_cert_status_error(false);
                }
                Err(e) => {
                    let msg = if zh {
                        format!("生成失败：{e}")
                    } else {
                        format!("Failed: {e}")
                    };
                    app.set_cert_status(msg.into());
                    app.set_cert_status_error(true);
                }
            }
        });
    }

    {
        let core = Rc::clone(&core);
        app.on_open_data_dir(move || {
            let dir = core.borrow().config_dir().to_path_buf();
            open_directory_in_explorer(&dir);
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        let data_info = hooks.data_dir_info.clone();
        app.on_toggle_portable_mode(move || {
            let Some(app) = app_w.upgrade() else { return };
            let zh = app.global::<crate::I18n>().get_zh();
            let Some(exe_dir) = data_info.exe_dir.as_deref() else {
                app.set_set_portable_status(
                    tr(zh, "无法定位程序目录，无法切换便携模式。", "Cannot locate executable directory.").into(),
                );
                app.set_set_portable_status_error(true);
                return;
            };
            let _ = core.borrow().save_config_now();
            let cur_dir = core.borrow().config_dir().to_path_buf();
            let eff_portable = rt
                .state
                .borrow()
                .portable_pending_mode
                .unwrap_or(data_info.portable);
            let target_portable = !eff_portable;
            let std_dir = AppConfig::default_config_dir();
            match switch_portable_mode(&cur_dir, exe_dir, &std_dir, target_portable) {
                Ok(dest_dir) => {
                    let needs_restart = target_portable != data_info.portable;
                    rt.state.borrow_mut().portable_pending_mode = Some(target_portable);
                    app.set_set_portable_mode(target_portable);
                    app.set_set_portable_needs_restart(needs_restart);
                    app.set_set_portable_status_error(false);
                    let msg = if needs_restart {
                        if zh {
                            format!("已迁移数据至 {}，请重启 Rustle 生效。", dest_dir.display())
                        } else {
                            format!("Migrated data to {}. Restart Rustle to apply.", dest_dir.display())
                        }
                    } else if zh {
                        "已恢复为当前运行模式。".to_owned()
                    } else {
                        "Restored current running mode.".to_owned()
                    };
                    app.set_set_portable_status(msg.into());
                }
                Err(e) => {
                    let msg = if zh {
                        format!("切换便携模式失败：{e}")
                    } else {
                        format!("Failed to switch portable mode: {e}")
                    };
                    app.set_set_portable_status(msg.into());
                    app.set_set_portable_status_error(true);
                }
            }
        });
    }

    {
        let restart_cb = Rc::clone(&hooks.on_restart_app);
        app.on_restart_app_clicked(move || {
            restart_cb();
        });
    }

    {
        let core = Rc::clone(&core);
        let app_w = app.as_weak();
        app.on_delete_known_cert(move |key| {
            let Some(app) = app_w.upgrade() else { return };
            let c = core.borrow();
            c.send(CoreCommand::DeleteKnownCert(key.to_string()));
            c.update_ui_settings(|cfg| {
                cfg.known_certs.remove(key.as_str());
            });
            let cfg = c.config_copy();
            sync_known_certs_model(&app, &cfg);
        });
    }

    {
        let core = Rc::clone(&core);
        let app_w = app.as_weak();
        app.on_clear_known_certs(move || {
            let Some(app) = app_w.upgrade() else { return };
            let c = core.borrow();
            c.send(CoreCommand::ClearKnownCerts);
            c.update_ui_settings(|cfg| {
                cfg.known_certs.clear();
            });
            let cfg = c.config_copy();
            sync_known_certs_model(&app, &cfg);
        });
    }

    // ---- TOFU ----
    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_accept_tofu_once(move |_id| {
            let took = {
                let mut st = rt.state.borrow_mut();
                let id = st.pending_tofu_id.take();
                if let Some(pid) = id {
                    st.answered_tofu_id = Some(pid);
                }
                id
            };
            if let Some(id) = took {
                core.borrow().send(CoreCommand::RespondTofu {
                    prompt_id: id,
                    decision: TofuDecision::TrustOnce,
                });
            }
            if let Some(app) = app_w.upgrade() {
                app.set_active_modal("".into());
            }
        });
    }
    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_trust_tofu_forever(move |_id| {
            let took = {
                let mut st = rt.state.borrow_mut();
                let id = st.pending_tofu_id.take();
                if let Some(pid) = id {
                    st.answered_tofu_id = Some(pid);
                }
                id
            };
            if let Some(id) = took {
                core.borrow().send(CoreCommand::RespondTofu {
                    prompt_id: id,
                    decision: TofuDecision::TrustAndPin,
                });
            }
            if let Some(app) = app_w.upgrade() {
                app.set_active_modal("".into());
            }
        });
    }
    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_reject_tofu_cert(move |_id| {
            let took = {
                let mut st = rt.state.borrow_mut();
                let id = st.pending_tofu_id.take();
                if let Some(pid) = id {
                    st.answered_tofu_id = Some(pid);
                }
                id
            };
            if let Some(id) = took {
                core.borrow().send(CoreCommand::RespondTofu {
                    prompt_id: id,
                    decision: TofuDecision::Reject,
                });
            }
            if let Some(app) = app_w.upgrade() {
                app.set_active_modal("".into());
            }
        });
    }

    // ---- User Modal ----
    {
        let core = Rc::clone(&core);
        app.on_set_user_volume_live(move |sid, vol| {
            core.borrow().send(CoreCommand::SetUserVolumeLive {
                session: sid as u32,
                volume: vol.clamp(0.0, 2.0),
            });
        });
    }

    {
        let core = Rc::clone(&core);
        app.on_apply_user_prefs(move |sid, local_mute, vol, ns_idx, prio, gated_lufs, ignore_msg, seat_idx| {
            let session = sid as u32;
            let ns_mode = match ns_idx {
                1 => UserRxNsOverride::Off,
                2 => UserRxNsOverride::ForceDeepFilter,
                _ => UserRxNsOverride::FollowGlobal,
            };
            let spatial_seat = USER_SPATIAL_SEAT_CHOICES
                .get(seat_idx.max(0) as usize)
                .map(|(seat, _)| *seat)
                .unwrap_or(UserSpatialSeatOverride::Auto);
            core.borrow().send(CoreCommand::UpdateUserPrefs {
                session,
                prefs: UserRxPrefs {
                    volume: vol.clamp(0.0, 2.0),
                    local_mute,
                    local_priority: prio,
                    ns_mode,
                    gated_lufs_enabled: gated_lufs,
                    spatial_seat,
                },
                ignore_messages: ignore_msg,
            });
        });
    }

    {
        let core = Rc::clone(&core);
        app.on_reset_user_lufs(move |session| {
            core.borrow().send(CoreCommand::ResetUserLufs {
                session: session as u32,
            });
        });
    }

    {
        let core = Rc::clone(&core);
        app.on_save_local_comment(move |session, comment| {
            let c = core.borrow();
            let snap = c.snapshot();
            if let Some(u) = snap.users.get(&(session as u32)) {
                let key = match u.cert_hash.as_deref() {
                    Some(h) if !h.is_empty() => format!("cert:{h}"),
                    _ => format!("name:{}", u.name),
                };
                c.send(CoreCommand::SetLocalUserComment {
                    key,
                    comment: comment.to_string(),
                });
            }
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_send_dm_target(move |session| {
            let Some(app) = app_w.upgrade() else { return };
            let c = core.borrow();
            let snap = c.snapshot();
            let zh = c.is_zh();
            let target = ChatSendTarget::DirectUser(session as u32);
            rt.state.borrow_mut().chat_target = target;
            update_chat_target_ui(&app, &snap, target, zh);
            app.set_active_modal("".into());
        });
    }

    {
        let core = Rc::clone(&core);
        app.on_refresh_user_stats(move |session| {
            core.borrow().send(CoreCommand::RequestUserStats {
                session: session as u32,
                stats_only: false,
            });
        });
    }

    {
        let core = Rc::clone(&core);
        let app_w = app.as_weak();
        app.on_kick_user(move |session, reason| {
            let r = reason.trim();
            core.borrow().send(CoreCommand::KickBanUser {
                session: session as u32,
                reason: (!r.is_empty()).then(|| r.to_owned()),
                ban: false,
            });
            if let Some(app) = app_w.upgrade() {
                app.set_active_modal("".into());
            }
        });
    }

    {
        let core = Rc::clone(&core);
        let app_w = app.as_weak();
        app.on_ban_user(move |session, reason| {
            let r = reason.trim();
            core.borrow().send(CoreCommand::KickBanUser {
                session: session as u32,
                reason: (!r.is_empty()).then(|| r.to_owned()),
                ban: true,
            });
            if let Some(app) = app_w.upgrade() {
                app.set_active_modal("".into());
            }
        });
    }

    {
        let core = Rc::clone(&core);
        app.on_apply_admin_user_state(move |sid, m, d, s, p| {
            core.borrow().send(CoreCommand::AdminSetUserState {
                session: sid as u32,
                mute: Some(m),
                deaf: Some(d),
                suppress: Some(s),
                priority_speaker: Some(p),
            });
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        app.on_move_user_to_channel(move |session, ch_idx| {
            let cid = rt
                .state
                .borrow()
                .move_channel_ids
                .get(ch_idx.max(0) as usize)
                .copied();
            if let Some(channel_id) = cid {
                core.borrow().send(CoreCommand::MoveUser {
                    session: session as u32,
                    channel_id,
                });
            }
        });
    }

    {
        let core = Rc::clone(&core);
        app.on_register_other_user(move |session| {
            core.borrow().send(CoreCommand::RegisterUser(session as u32));
        });
    }

    {
        let core = Rc::clone(&core);
        app.on_reset_user_comment(move |session| {
            core.borrow()
                .send(CoreCommand::ResetUserComment(session as u32));
        });
    }

    {
        let core = Rc::clone(&core);
        app.on_remove_user_avatar(move |session| {
            core.borrow()
                .send(CoreCommand::RemoveUserAvatar(session as u32));
        });
    }

    // ---- Channel Modal ----
    {
        let core = Rc::clone(&core);
        let app_w = app.as_weak();
        app.on_join_channel_clicked(move |cid| {
            core.borrow().send(CoreCommand::JoinChannel(cid as u32));
            if let Some(app) = app_w.upgrade() {
                app.set_active_modal("".into());
            }
        });
    }

    {
        let core = Rc::clone(&core);
        app.on_toggle_listen_channel(move |cid, listen| {
            core.borrow().send(CoreCommand::ListenChannel {
                channel_id: cid as u32,
                listen,
            });
        });
    }

    {
        let core = Rc::clone(&core);
        app.on_set_listener_volume(move |cid, vol_idx| {
            let idx = vol_idx.clamp(0, (USER_VOL_CHOICES.len() - 1) as i32) as usize;
            core.borrow().send(CoreCommand::SetListenerVolume {
                channel_id: cid as u32,
                volume: USER_VOL_CHOICES[idx].0,
            });
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_set_chat_tree(move |cid| {
            let Some(app) = app_w.upgrade() else { return };
            let target = ChatSendTarget::ChannelTree(cid as u32);
            rt.state.borrow_mut().chat_target = target;
            let c = core.borrow();
            let snap = c.snapshot();
            let zh = c.is_zh();
            update_chat_target_ui(&app, &snap, target, zh);
            app.set_active_modal("".into());
        });
    }

    {
        let core = Rc::clone(&core);
        app.on_set_whisper_channel(move |cid| {
            let c = core.borrow();
            let mut next_whisper = c.config_copy().whisper;
            next_whisper.mode = WhisperTargetMode::ChannelTree;
            next_whisper.channel_id = Some(cid as u32);
            c.send(CoreCommand::UpdateWhisperConfig(next_whisper));
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        app.on_link_channel(move |cid, other_idx, is_link| {
            let target = rt
                .state
                .borrow()
                .link_other_ids
                .get(other_idx.max(0) as usize)
                .copied();
            if let Some(other_id) = target {
                core.borrow().send(CoreCommand::EditChannel {
                    channel_id: cid as u32,
                    parent: None,
                    name: None,
                    description: None,
                    position: None,
                    max_users: None,
                    add_links: if is_link { vec![other_id] } else { Vec::new() },
                    remove_links: if is_link { Vec::new() } else { vec![other_id] },
                });
            }
        });
    }

    {
        let core = Rc::clone(&core);
        app.on_unlink_all_channels(move |cid| {
            let cid = cid as u32;
            let c = core.borrow();
            let links = c.with_snapshot(|snap| {
                snap.channels
                    .get(&cid)
                    .map(|ch| ch.links.clone())
                    .unwrap_or_default()
            });
            if !links.is_empty() {
                c.send(CoreCommand::EditChannel {
                    channel_id: cid,
                    parent: None,
                    name: None,
                    description: None,
                    position: None,
                    max_users: None,
                    add_links: Vec::new(),
                    remove_links: links,
                });
            }
        });
    }

    {
        let core = Rc::clone(&core);
        app.on_copy_channel_url(move |cid| {
            let c = core.borrow();
            let snap = c.snapshot();
            let zh = c.is_zh();
            if let Some(url) = copy_channel_url_from_snap(&snap, cid as u32) {
                let msg = if zh {
                    format!("已复制频道链接：{url}")
                } else {
                    format!("Copied channel URL: {url}")
                };
                c.push_system_notice(&msg);
            }
        });
    }

    {
        let core = Rc::clone(&core);
        let app_w = app.as_weak();
        app.on_remove_channel_clicked(move |cid| {
            let cid = cid as u32;
            if cid == 0 {
                return;
            }
            if let Some(app) = app_w.upgrade() {
                let ch_name = core
                    .borrow()
                    .with_snapshot(|snap| {
                        snap.channels
                            .get(&cid)
                            .map(|ch| ch.name.clone())
                            .unwrap_or_else(|| format!("#{cid}"))
                    });
                app.invoke_dismiss_overlays();
                app.set_del_ch_id(cid as i32);
                app.set_del_ch_name(ch_name.into());
                app.set_active_modal("confirm-delete-channel".into());
            }
        });
    }

    {
        let core = Rc::clone(&core);
        let app_w = app.as_weak();
        app.on_confirm_delete_channel(move |cid| {
            let cid = cid as u32;
            if cid != 0 {
                core.borrow().send(CoreCommand::RemoveChannel(cid));
            }
            if let Some(app) = app_w.upgrade() {
                app.set_active_modal("".into());
            }
        });
    }

    fn submit_channel_edit_inner(
        app: &AppWindow,
        core: &Rc<RefCell<CoreEngine>>,
        rt: &Rc<UiRuntime>,
        close_after: bool,
    ) {
        let zh = app.global::<crate::I18n>().get_zh();
        let cid = app.get_cm_id() as u32;
        let name = app.get_cm_edit_name().trim().to_owned();
        if name.is_empty() {
            return;
        }
        let raw_desc = app.get_cm_edit_desc().to_string();
        let html_desc = if app.get_cm_edit_desc_html_mode() {
            raw_desc
        } else {
            mumble_core::rich_markdown_to_mumble_html(&raw_desc)
        };
        let desc = {
            let st = rt.state.borrow();
            expand_rich_editor_images(&html_desc, &st.cm_desc_images)
        };
        let (allow_html, total_limit) = rich_editor_server_limits(core);
        if (app.get_cm_create_mode() || app.get_cm_edit_desc_dirty())
            && let Err(msg) = validate_rich_editor_payload(&desc, allow_html, total_limit, zh)
        {
            app.set_cm_edit_error(msg.into());
            return;
        }
        app.set_cm_edit_error("".into());
        let pos = app.get_cm_edit_pos().trim().parse::<i32>().unwrap_or(0);
        let max_u = app.get_cm_edit_max_users().trim().parse::<u32>().unwrap_or(0);
        if app.get_cm_create_mode() {
            core.borrow().send(CoreCommand::CreateChannel {
                parent: cid,
                name,
                description: desc.clone(),
                temporary: app.get_cm_edit_temp(),
                position: pos,
                max_users: max_u,
            });
        } else {
            let new_parent = if cid != 0 {
                let sel_pid = rt
                    .state
                    .borrow()
                    .edit_parent_ids
                    .get(app.get_cm_parent_idx().max(0) as usize)
                    .copied();
                let cur_parent = core
                    .borrow()
                    .with_snapshot(|s| s.channels.get(&cid).and_then(|c| c.parent));
                sel_pid.filter(|&pid| Some(pid) != cur_parent)
            } else {
                None
            };
            let send_desc = app.get_cm_edit_desc_dirty().then(|| desc.clone());
            core.borrow().send(CoreCommand::EditChannel {
                channel_id: cid,
                parent: new_parent,
                name: Some(name),
                description: send_desc,
                position: Some(pos),
                max_users: Some(max_u),
                add_links: Vec::new(),
                remove_links: Vec::new(),
            });
        }
        if close_after {
            app.set_cm_edit_notice("".into());
            app.set_active_modal("".into());
            let mut st = rt.state.borrow_mut();
            st.cm_desc_loaded_src = None;
            st.cm_desc_images.clear();
            st.cm_preview_images.clear();
            sync_model_rc(&app.get_cm_edit_images(), Vec::new(), |m| {
                app.set_cm_edit_images(m)
            });
            sync_model_rc(&app.get_cm_edit_desc_preview_blocks(), Vec::new(), |m| {
                app.set_cm_edit_desc_preview_blocks(m)
            });
        } else {
            app.set_cm_edit_desc_dirty(false);
            app.set_cm_edit_notice(tr(zh, "已应用", "Applied").into());
            rt.state.borrow_mut().cm_desc_loaded_src = Some(desc);
        }
    }
    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_submit_channel_edit(move || {
            let Some(app) = app_w.upgrade() else { return };
            submit_channel_edit_inner(&app, &core, &rt, true);
        });
    }
    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_apply_channel_edit(move || {
            let Some(app) = app_w.upgrade() else { return };
            submit_channel_edit_inner(&app, &core, &rt, false);
        });
    }

    {
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_cm_desc_format(move |op| {
            let Some(app) = app_w.upgrade() else { return };
            let zh = app.global::<crate::I18n>().get_zh();
            let html_mode = app.get_cm_edit_desc_html_mode();
            let cur = app.get_cm_edit_desc().to_string();
            let res = apply_markdown_format_at_selection(&cur, cur.len(), cur.len(), op.as_str(), html_mode, zh);
            app.set_cm_edit_desc(res.text.clone().into());
            app.set_cm_edit_desc_dirty(true);
            app.set_cm_edit_desc_sel_start(res.sel_start as i32);
            app.set_cm_edit_desc_sel_end(res.sel_end as i32);
            app.set_cm_edit_desc_sel_seq(app.get_cm_edit_desc_sel_seq().wrapping_add(1).max(1));
            let mut st = rt.state.borrow_mut();
            let UiState {
                ref cm_desc_images,
                ref mut cm_preview_images,
                ref mut avatar_cache,
                ..
            } = *st;
            sync_channel_desc_status(&app, cm_desc_images.len(), zh);
            if app.get_cm_edit_desc_view_mode() != 0 || app.get_cm_edit_desc_preview() {
                sync_channel_desc_preview(
                    &app,
                    &res.text,
                    html_mode,
                    cm_desc_images,
                    cm_preview_images,
                    avatar_cache,
                );
            }
        });
    }

    {
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_cm_desc_format_at(move |op, anchor, cursor| {
            let Some(app) = app_w.upgrade() else { return };
            let zh = app.global::<crate::I18n>().get_zh();
            let html_mode = app.get_cm_edit_desc_html_mode();
            let cur = app.get_cm_edit_desc().to_string();
            let (a, c) = selection_range_from_i32(&cur, anchor, cursor);
            let res = apply_markdown_format_at_selection(&cur, a, c, op.as_str(), html_mode, zh);
            app.set_cm_edit_desc(res.text.clone().into());
            app.set_cm_edit_desc_dirty(true);
            app.set_cm_edit_desc_sel_start(res.sel_start as i32);
            app.set_cm_edit_desc_sel_end(res.sel_end as i32);
            app.set_cm_edit_desc_sel_seq(app.get_cm_edit_desc_sel_seq().wrapping_add(1).max(1));
            let mut st = rt.state.borrow_mut();
            let UiState {
                ref cm_desc_images,
                ref mut cm_preview_images,
                ref mut avatar_cache,
                ..
            } = *st;
            sync_channel_desc_status(&app, cm_desc_images.len(), zh);
            if app.get_cm_edit_desc_view_mode() != 0 || app.get_cm_edit_desc_preview() {
                sync_channel_desc_preview(
                    &app,
                    &res.text,
                    html_mode,
                    cm_desc_images,
                    cm_preview_images,
                    avatar_cache,
                );
            }
        });
    }

    {
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_cm_desc_smart_enter(move |anchor, cursor| {
            let Some(app) = app_w.upgrade() else { return false };
            let html_mode = app.get_cm_edit_desc_html_mode();
            let cur = app.get_cm_edit_desc().to_string();
            let (a, c) = selection_range_from_i32(&cur, anchor, cursor);
            let Some(res) = apply_smart_enter(&cur, a, c, html_mode) else {
                return false;
            };
            let zh = app.global::<crate::I18n>().get_zh();
            app.set_cm_edit_desc(res.text.clone().into());
            app.set_cm_edit_desc_dirty(true);
            app.set_cm_edit_desc_sel_start(res.sel_start as i32);
            app.set_cm_edit_desc_sel_end(res.sel_end as i32);
            app.set_cm_edit_desc_sel_seq(app.get_cm_edit_desc_sel_seq().wrapping_add(1).max(1));
            let mut st = rt.state.borrow_mut();
            let UiState {
                ref cm_desc_images,
                ref mut cm_preview_images,
                ref mut avatar_cache,
                ..
            } = *st;
            sync_channel_desc_status(&app, cm_desc_images.len(), zh);
            if app.get_cm_edit_desc_view_mode() != 0 || app.get_cm_edit_desc_preview() {
                sync_channel_desc_preview(
                    &app,
                    &res.text,
                    html_mode,
                    cm_desc_images,
                    cm_preview_images,
                    avatar_cache,
                );
            }
            true
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_cm_desc_pick_image(move || {
            let Some(app) = app_w.upgrade() else { return };
            let zh = app.global::<crate::I18n>().get_zh();
            let Some(path) = pick_image_file(tr(zh, "选择要插入的图片", "Choose Image to Insert"))
            else {
                return;
            };
            const MAX_PICK_IMAGE_BYTES: u64 = 16 * 1024 * 1024;
            if std::fs::metadata(&path).is_ok_and(|m| m.len() > MAX_PICK_IMAGE_BYTES) {
                app.set_cm_edit_error(
                    tr(zh, "图片文件超过 16 MB 上限，无法加载。", "Image file exceeds 16 MB limit.")
                        .into(),
                );
                return;
            }
            match std::fs::read(&path) {
                Ok(raw) if (raw.len() as u64) <= MAX_PICK_IMAGE_BYTES => {
                    insert_rich_editor_image(&app, &core, &rt, true, &raw);
                }
                Ok(_) => {
                    app.set_cm_edit_error(
                        tr(zh, "图片文件超过 16 MB 上限，无法加载。", "Image file exceeds 16 MB limit.")
                            .into(),
                    );
                }
                Err(e) => {
                    app.set_cm_edit_error(
                        format!("{}: {e}", tr(zh, "读取图片文件失败", "Failed to read image file"))
                            .into(),
                    );
                }
            }
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_try_paste_cm_desc_image(move || {
            let Some(media) = read_clipboard_media() else {
                return false;
            };
            if media.images.is_empty() {
                return false;
            }
            let Some(app) = app_w.upgrade() else {
                return false;
            };
            for raw in &media.images {
                if !insert_rich_editor_image(&app, &core, &rt, true, raw) {
                    break;
                }
            }
            true
        });
    }

    {
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_cm_desc_remove_image(move |idx| {
            if idx < 0 {
                return;
            }
            let Some(app) = app_w.upgrade() else { return };
            let zh = app.global::<crate::I18n>().get_zh();
            let mut st = rt.state.borrow_mut();
            let i = idx as usize;
            if i >= st.cm_desc_images.len() {
                return;
            }
            let removed = st.cm_desc_images.remove(i);
            let cur = app.get_cm_edit_desc().to_string();
            let next = strip_rich_editor_image_refs(&cur, removed.id);
            let html_mode = app.get_cm_edit_desc_html_mode();
            app.set_cm_edit_desc(next.clone().into());
            app.set_cm_edit_desc_dirty(true);
            app.set_cm_edit_error("".into());
            let UiState {
                ref cm_desc_images,
                ref mut cm_preview_images,
                ref mut avatar_cache,
                ..
            } = *st;
            sync_model_rc(
                &app.get_cm_edit_images(),
                rich_editor_images_model(cm_desc_images, avatar_cache),
                |m| app.set_cm_edit_images(m),
            );
            sync_channel_desc_status(&app, cm_desc_images.len(), zh);
            if app.get_cm_edit_desc_view_mode() != 0 || app.get_cm_edit_desc_preview() {
                sync_channel_desc_preview(
                    &app,
                    &next,
                    html_mode,
                    cm_desc_images,
                    cm_preview_images,
                    avatar_cache,
                );
            }
        });
    }

    {
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_cm_desc_open_embedded_image(move |idx| {
            if idx < 0 {
                return;
            }
            let Some(app) = app_w.upgrade() else { return };
            let mut st = rt.state.borrow_mut();
            let i = idx as usize;
            if i >= st.cm_desc_images.len() {
                return;
            }
            st.viewer_return_modal = "channel-menu".to_owned();
            st.viewer_images = st.cm_desc_images.iter().map(|im| im.decoded.clone()).collect();
            st.viewer_index = i;
            st.viewer_title = app.get_cm_edit_name().to_string();
            sync_image_viewer_ui(&app, &st, true);
            app.invoke_dismiss_overlays();
            app.set_active_modal("image-viewer".into());
        });
    }

    {
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_cm_desc_open_preview_image(move |idx| {
            if idx < 0 {
                return;
            }
            let Some(app) = app_w.upgrade() else { return };
            let mut st = rt.state.borrow_mut();
            let i = idx as usize;
            if i >= st.cm_preview_images.len() {
                return;
            }
            st.viewer_return_modal = "channel-menu".to_owned();
            st.viewer_images = st.cm_preview_images.clone();
            st.viewer_index = i;
            st.viewer_title = app.get_cm_edit_name().to_string();
            sync_image_viewer_ui(&app, &st, true);
            app.invoke_dismiss_overlays();
            app.set_active_modal("image-viewer".into());
        });
    }

    {
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_cm_desc_toggle_html(move |to_html| {
            let Some(app) = app_w.upgrade() else { return };
            let zh = app.global::<crate::I18n>().get_zh();
            let cur = app.get_cm_edit_desc().to_string();
            let converted = if to_html {
                mumble_core::rich_markdown_to_mumble_html(&cur)
            } else {
                mumble_core::html_to_rich_markdown(&cur)
            };
            app.set_cm_edit_desc_html_mode(to_html);
            app.set_cm_edit_desc(converted.clone().into());
            let mut st = rt.state.borrow_mut();
            let UiState {
                ref cm_desc_images,
                ref mut cm_preview_images,
                ref mut avatar_cache,
                ..
            } = *st;
            sync_channel_desc_status(&app, cm_desc_images.len(), zh);
            if app.get_cm_edit_desc_view_mode() != 0 || app.get_cm_edit_desc_preview() {
                sync_channel_desc_preview(
                    &app,
                    &converted,
                    to_html,
                    cm_desc_images,
                    cm_preview_images,
                    avatar_cache,
                );
            }
        });
    }

    {
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_cm_desc_preview_toggled(move |show_preview| {
            let Some(app) = app_w.upgrade() else { return };
            app.set_cm_edit_desc_preview(show_preview);
            if show_preview && app.get_cm_edit_desc_view_mode() != 2 {
                app.set_cm_edit_desc_view_mode(2);
            } else if !show_preview && app.get_cm_edit_desc_view_mode() == 2 {
                app.set_cm_edit_desc_view_mode(0);
            }
            if app.get_cm_edit_desc_view_mode() != 0 || show_preview {
                let raw = app.get_cm_edit_desc().to_string();
                let html_mode = app.get_cm_edit_desc_html_mode();
                let mut st = rt.state.borrow_mut();
                let UiState {
                    ref cm_desc_images,
                    ref mut cm_preview_images,
                    ref mut avatar_cache,
                    ..
                } = *st;
                sync_channel_desc_preview(
                    &app,
                    &raw,
                    html_mode,
                    cm_desc_images,
                    cm_preview_images,
                    avatar_cache,
                );
            }
        });
    }

    {
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_cm_desc_view_mode_changed(move |mode| {
            let Some(app) = app_w.upgrade() else { return };
            let m = mode.clamp(0, 2);
            app.set_cm_edit_desc_view_mode(m);
            app.set_cm_edit_desc_preview(m == 2);
            if m != 0 {
                let raw = app.get_cm_edit_desc().to_string();
                let html_mode = app.get_cm_edit_desc_html_mode();
                let mut st = rt.state.borrow_mut();
                let UiState {
                    ref cm_desc_images,
                    ref mut cm_preview_images,
                    ref mut avatar_cache,
                    ..
                } = *st;
                sync_channel_desc_preview(
                    &app,
                    &raw,
                    html_mode,
                    cm_desc_images,
                    cm_preview_images,
                    avatar_cache,
                );
            }
        });
    }

    {
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_cm_desc_changed(move |txt| {
            let Some(app) = app_w.upgrade() else { return };
            let zh = app.global::<crate::I18n>().get_zh();
            let mut st = rt.state.borrow_mut();
            let UiState {
                ref cm_desc_images,
                ref mut cm_preview_images,
                ref mut avatar_cache,
                ..
            } = *st;
            sync_channel_desc_status(&app, cm_desc_images.len(), zh);
            if app.get_cm_edit_desc_view_mode() != 0 || app.get_cm_edit_desc_preview() {
                let html_mode = app.get_cm_edit_desc_html_mode();
                sync_channel_desc_preview(
                    &app,
                    txt.as_str(),
                    html_mode,
                    cm_desc_images,
                    cm_preview_images,
                    avatar_cache,
                );
            }
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_channel_create_mode_toggled(move |create_mode| {
            let Some(app) = app_w.upgrade() else { return };
            let zh = app.global::<crate::I18n>().get_zh();
            app.set_cm_edit_desc_dirty(false);
            app.set_cm_edit_desc_view_mode(0);
            app.set_cm_edit_desc_preview(false);
            app.set_cm_edit_error("".into());
            app.set_cm_edit_notice("".into());
            app.set_cm_edit_desc_scroll_y(0.0);
            sync_model_rc(&app.get_cm_edit_desc_preview_blocks(), Vec::new(), |m| {
                app.set_cm_edit_desc_preview_blocks(m)
            });
            if create_mode {
                let mut st = rt.state.borrow_mut();
                st.cm_desc_loaded_src = None;
                st.cm_desc_images.clear();
                st.cm_preview_images.clear();
                sync_model_rc(&app.get_cm_edit_images(), Vec::new(), |m| {
                    app.set_cm_edit_images(m)
                });
                app.set_cm_edit_name("".into());
                app.set_cm_edit_desc_html_mode(false);
                app.set_cm_edit_desc("".into());
                sync_channel_desc_status(&app, 0, zh);
                app.set_cm_edit_pos("0".into());
                app.set_cm_edit_max_users("0".into());
                app.set_cm_edit_temp(false);
            } else {
                let cid = app.get_cm_id() as u32;
                {
                    let mut st = rt.state.borrow_mut();
                    st.last_acl_snapshot = None;
                    st.last_acl_seq = 0;
                    st.editing_acl = None;
                }
                let c = core.borrow();
                let snap = c.snapshot();
                let mut st = rt.state.borrow_mut();
                let UiState {
                    ref mut edit_parent_ids,
                    ref mut cm_desc_loaded_src,
                    ref mut cm_desc_images,
                    ref mut avatar_cache,
                    ..
                } = *st;
                sync_channel_modal_parent_list(&app, &snap, cid, edit_parent_ids, false);
                if let Some(ch) = snap.channels.get(&cid) {
                    app.set_cm_edit_name(ch.name.clone().into());
                    let raw_src = ch
                        .description_html
                        .as_deref()
                        .or(ch.description.as_deref())
                        .unwrap_or_default();
                    *cm_desc_loaded_src = Some(raw_src.to_owned());
                    populate_channel_edit_desc(&app, raw_src, cm_desc_images, avatar_cache);
                    app.set_cm_edit_pos(ch.position.to_string().into());
                    app.set_cm_edit_max_users(ch.max_users.unwrap_or(0).to_string().into());
                    app.set_cm_edit_temp(false);
                }
                request_missing_channel_desc(&c, &snap, cid);
                app.set_cm_acl_error("".into());
                sync_acl_model(&app, None);
                c.send(CoreCommand::QueryAcl(cid));
            }
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_channel_tab_changed(move |tab| {
            if tab == 2
                && let Some(app) = app_w.upgrade()
                && !app.get_cm_acl_loaded()
            {
                let cid = app.get_cm_id() as u32;
                {
                    let mut st = rt.state.borrow_mut();
                    st.last_acl_seq = 0;
                    st.last_acl_snapshot = None;
                    st.editing_acl = None;
                }
                app.set_cm_acl_error("".into());
                core.borrow().send(CoreCommand::QueryAcl(cid));
            }
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_refresh_acl(move |cid| {
            {
                let mut st = rt.state.borrow_mut();
                st.last_acl_snapshot = None;
                st.last_acl_seq = 0;
                st.editing_acl = None;
            }
            if let Some(app) = app_w.upgrade() {
                app.set_cm_acl_error("".into());
                sync_acl_model(&app, None);
            }
            core.borrow().send(CoreCommand::QueryAcl(cid as u32));
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_remove_acl_rule(move |idx| {
            let Some(app) = app_w.upgrade() else { return };
            let cid = app.get_cm_id() as u32;
            let snap = core.borrow().snapshot();
            let mut st = rt.state.borrow_mut();
            if st.editing_acl.as_ref().is_some_and(|a| a.channel_id != cid) {
                st.editing_acl = None;
            }
            if let Some(acl) = st.editing_acl.as_mut() {
                let i = idx.max(0) as usize;
                if i < acl.acls.len() && !acl.acls[i].inherited {
                    acl.acls.remove(i);
                }
                sync_acl_model_with_names(&app, Some(acl), Some(&snap));
            }
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_add_acl_rule(move |is_grant| {
            let Some(app) = app_w.upgrade() else { return };
            if let Some(rule) = read_new_acl_rule_from_ui(&app, is_grant) {
                let cid = app.get_cm_id() as u32;
                let cname = app.get_cm_name().to_string();
                let snap = core.borrow().snapshot();
                let mut st = rt.state.borrow_mut();
                if st.editing_acl.as_ref().is_some_and(|a| a.channel_id != cid) {
                    st.editing_acl = None;
                }
                let acl = st.editing_acl.get_or_insert_with(|| AclView {
                    channel_id: cid,
                    channel_name: cname,
                    inherit_acls: app.get_cm_acl_inherit(),
                    groups: Vec::new(),
                    acls: Vec::new(),
                });
                acl.inherit_acls = app.get_cm_acl_inherit();
                acl.acls.push(rule);
                sync_acl_model_with_names(&app, Some(acl), Some(&snap));
            }
        });
    }

    fn submit_acl_inner(
        app: &AppWindow,
        core: &Rc<RefCell<CoreEngine>>,
        rt: &Rc<UiRuntime>,
        close_after: bool,
    ) {
        let cid = app.get_cm_id() as u32;
        let cname = app.get_cm_name().to_string();
        let mut acl = rt
            .state
            .borrow()
            .editing_acl
            .clone()
            .filter(|a| a.channel_id == cid)
            .unwrap_or(AclView {
                channel_id: cid,
                channel_name: cname,
                inherit_acls: true,
                groups: Vec::new(),
                acls: Vec::new(),
            });
        acl.channel_id = cid;
        acl.inherit_acls = app.get_cm_acl_inherit();
        {
            let mut st = rt.state.borrow_mut();
            st.last_acl_snapshot = None;
            st.last_acl_seq = 0;
        }
        app.set_cm_acl_error("".into());
        let c = core.borrow();
        c.send(CoreCommand::SendAcl(acl));
        c.send(CoreCommand::QueryAcl(cid));
        if close_after {
            app.set_active_modal("".into());
        }
    }
    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_save_acl_clicked(move || {
            let Some(app) = app_w.upgrade() else { return };
            submit_acl_inner(&app, &core, &rt, true);
        });
    }
    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_apply_acl_clicked(move || {
            let Some(app) = app_w.upgrade() else { return };
            submit_acl_inner(&app, &core, &rt, false);
        });
    }

    // ---- Standalone Personal Comment Modal ----
    fn submit_own_comment_inner(
        app: &AppWindow,
        core: &Rc<RefCell<CoreEngine>>,
        rt: &Rc<UiRuntime>,
        close_after: bool,
    ) {
        let zh = app.global::<crate::I18n>().get_zh();
        let raw = app.get_oc_text().to_string();
        let html_payload = if raw.trim().is_empty() {
            String::new()
        } else if app.get_oc_html_mode() {
            raw.clone()
        } else {
            mumble_core::rich_markdown_to_mumble_html(&raw)
        };
        let payload = {
            let st = rt.state.borrow();
            expand_rich_editor_images(&html_payload, &st.oc_images)
        };
        let (allow_html, total_limit) = rich_editor_server_limits(core);
        if let Err(msg) = validate_rich_editor_payload(&payload, allow_html, total_limit, zh) {
            app.set_oc_error(msg.into());
            return;
        }
        app.set_oc_error("".into());
        {
            let mut st = rt.state.borrow_mut();
            st.own_comment_dirty = false;
            st.own_comment_loaded_src = Some(payload.clone());
        }
        app.set_oc_has_saved(!payload.is_empty());
        core.borrow().send(CoreCommand::SetOwnComment(payload));
        if close_after {
            app.set_oc_notice("".into());
            app.set_active_modal("".into());
            let mut st = rt.state.borrow_mut();
            st.oc_images.clear();
            st.oc_preview_images.clear();
            sync_model_rc(&app.get_oc_images(), Vec::new(), |m| app.set_oc_images(m));
            sync_model_rc(&app.get_oc_preview_blocks(), Vec::new(), |m| {
                app.set_oc_preview_blocks(m)
            });
        } else {
            app.set_oc_notice(tr(zh, "已应用", "Applied").into());
            if app.get_oc_view_mode() != 0 || app.get_oc_preview() {
                let html_mode = app.get_oc_html_mode();
                let mut st = rt.state.borrow_mut();
                let UiState {
                    ref oc_images,
                    ref mut oc_preview_images,
                    ref mut avatar_cache,
                    ..
                } = *st;
                sync_own_comment_preview(
                    app,
                    &raw,
                    html_mode,
                    oc_images,
                    oc_preview_images,
                    avatar_cache,
                );
            }
        }
    }
    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_open_own_comment(move || {
            let Some(app) = app_w.upgrade() else { return };
            open_own_comment_modal(&app, &core, &rt);
        });
    }
    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_save_own_comment_clicked(move || {
            let Some(app) = app_w.upgrade() else { return };
            submit_own_comment_inner(&app, &core, &rt, true);
        });
    }
    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_apply_own_comment_clicked(move || {
            let Some(app) = app_w.upgrade() else { return };
            submit_own_comment_inner(&app, &core, &rt, false);
        });
    }
    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_clear_own_comment_clicked(move || {
            let Some(app) = app_w.upgrade() else { return };
            let zh = app.global::<crate::I18n>().get_zh();
            app.set_oc_text("".into());
            app.set_oc_html_mode(false);
            app.set_oc_has_saved(false);
            app.set_oc_error("".into());
            app.set_oc_scroll_y(0.0);
            sync_own_comment_status(&app, 0, zh);
            sync_model_rc(&app.get_oc_images(), Vec::new(), |m| app.set_oc_images(m));
            sync_model_rc(&app.get_oc_preview_blocks(), Vec::new(), |m| {
                app.set_oc_preview_blocks(m)
            });
            {
                let mut st = rt.state.borrow_mut();
                st.own_comment_dirty = false;
                st.own_comment_loaded_src = Some(String::new());
                st.oc_images.clear();
                st.oc_preview_images.clear();
            }
            core.borrow().send(CoreCommand::SetOwnComment(String::new()));
            app.set_oc_notice(tr(zh, "已清空", "Cleared").into());
        });
    }
    {
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_oc_format(move |op| {
            let Some(app) = app_w.upgrade() else { return };
            let zh = app.global::<crate::I18n>().get_zh();
            let html_mode = app.get_oc_html_mode();
            let cur = app.get_oc_text().to_string();
            let res = apply_markdown_format_at_selection(&cur, cur.len(), cur.len(), op.as_str(), html_mode, zh);
            app.set_oc_text(res.text.clone().into());
            app.set_oc_notice("".into());
            app.set_oc_sel_start(res.sel_start as i32);
            app.set_oc_sel_end(res.sel_end as i32);
            app.set_oc_sel_seq(app.get_oc_sel_seq().wrapping_add(1).max(1));
            let mut st = rt.state.borrow_mut();
            st.own_comment_dirty = true;
            let UiState {
                ref oc_images,
                ref mut oc_preview_images,
                ref mut avatar_cache,
                ..
            } = *st;
            sync_own_comment_status(&app, oc_images.len(), zh);
            if app.get_oc_view_mode() != 0 || app.get_oc_preview() {
                sync_own_comment_preview(
                    &app,
                    &res.text,
                    html_mode,
                    oc_images,
                    oc_preview_images,
                    avatar_cache,
                );
            }
        });
    }
    {
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_oc_format_at(move |op, anchor, cursor| {
            let Some(app) = app_w.upgrade() else { return };
            let zh = app.global::<crate::I18n>().get_zh();
            let html_mode = app.get_oc_html_mode();
            let cur = app.get_oc_text().to_string();
            let (a, c) = selection_range_from_i32(&cur, anchor, cursor);
            let res = apply_markdown_format_at_selection(&cur, a, c, op.as_str(), html_mode, zh);
            app.set_oc_text(res.text.clone().into());
            app.set_oc_notice("".into());
            app.set_oc_sel_start(res.sel_start as i32);
            app.set_oc_sel_end(res.sel_end as i32);
            app.set_oc_sel_seq(app.get_oc_sel_seq().wrapping_add(1).max(1));
            let mut st = rt.state.borrow_mut();
            st.own_comment_dirty = true;
            let UiState {
                ref oc_images,
                ref mut oc_preview_images,
                ref mut avatar_cache,
                ..
            } = *st;
            sync_own_comment_status(&app, oc_images.len(), zh);
            if app.get_oc_view_mode() != 0 || app.get_oc_preview() {
                sync_own_comment_preview(
                    &app,
                    &res.text,
                    html_mode,
                    oc_images,
                    oc_preview_images,
                    avatar_cache,
                );
            }
        });
    }
    {
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_oc_smart_enter(move |anchor, cursor| {
            let Some(app) = app_w.upgrade() else { return false };
            let html_mode = app.get_oc_html_mode();
            let cur = app.get_oc_text().to_string();
            let (a, c) = selection_range_from_i32(&cur, anchor, cursor);
            let Some(res) = apply_smart_enter(&cur, a, c, html_mode) else {
                return false;
            };
            let zh = app.global::<crate::I18n>().get_zh();
            app.set_oc_text(res.text.clone().into());
            app.set_oc_notice("".into());
            app.set_oc_sel_start(res.sel_start as i32);
            app.set_oc_sel_end(res.sel_end as i32);
            app.set_oc_sel_seq(app.get_oc_sel_seq().wrapping_add(1).max(1));
            let mut st = rt.state.borrow_mut();
            st.own_comment_dirty = true;
            let UiState {
                ref oc_images,
                ref mut oc_preview_images,
                ref mut avatar_cache,
                ..
            } = *st;
            sync_own_comment_status(&app, oc_images.len(), zh);
            if app.get_oc_view_mode() != 0 || app.get_oc_preview() {
                sync_own_comment_preview(
                    &app,
                    &res.text,
                    html_mode,
                    oc_images,
                    oc_preview_images,
                    avatar_cache,
                );
            }
            true
        });
    }
    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_oc_pick_image(move || {
            let Some(app) = app_w.upgrade() else { return };
            let zh = app.global::<crate::I18n>().get_zh();
            let Some(path) = pick_image_file(tr(zh, "选择要插入的图片", "Choose Image to Insert"))
            else {
                return;
            };
            const MAX_PICK_IMAGE_BYTES: u64 = 16 * 1024 * 1024;
            if std::fs::metadata(&path).is_ok_and(|m| m.len() > MAX_PICK_IMAGE_BYTES) {
                app.set_oc_error(
                    tr(zh, "图片文件超过 16 MB 上限，无法加载。", "Image file exceeds 16 MB limit.")
                        .into(),
                );
                return;
            }
            match std::fs::read(&path) {
                Ok(raw) if (raw.len() as u64) <= MAX_PICK_IMAGE_BYTES => {
                    insert_rich_editor_image(&app, &core, &rt, false, &raw);
                }
                Ok(_) => {
                    app.set_oc_error(
                        tr(zh, "图片文件超过 16 MB 上限，无法加载。", "Image file exceeds 16 MB limit.")
                            .into(),
                    );
                }
                Err(e) => {
                    app.set_oc_error(
                        format!("{}: {e}", tr(zh, "读取图片文件失败", "Failed to read image file"))
                            .into(),
                    );
                }
            }
        });
    }
    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_try_paste_oc_image(move || {
            let Some(media) = read_clipboard_media() else {
                return false;
            };
            if media.images.is_empty() {
                return false;
            }
            let Some(app) = app_w.upgrade() else {
                return false;
            };
            for raw in &media.images {
                if !insert_rich_editor_image(&app, &core, &rt, false, raw) {
                    break;
                }
            }
            true
        });
    }
    {
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_oc_remove_image(move |idx| {
            if idx < 0 {
                return;
            }
            let Some(app) = app_w.upgrade() else { return };
            let zh = app.global::<crate::I18n>().get_zh();
            let mut st = rt.state.borrow_mut();
            let i = idx as usize;
            if i >= st.oc_images.len() {
                return;
            }
            let removed = st.oc_images.remove(i);
            let cur = app.get_oc_text().to_string();
            let next = strip_rich_editor_image_refs(&cur, removed.id);
            let html_mode = app.get_oc_html_mode();
            app.set_oc_text(next.clone().into());
            app.set_oc_error("".into());
            app.set_oc_notice("".into());
            st.own_comment_dirty = true;
            let UiState {
                ref oc_images,
                ref mut oc_preview_images,
                ref mut avatar_cache,
                ..
            } = *st;
            sync_model_rc(
                &app.get_oc_images(),
                rich_editor_images_model(oc_images, avatar_cache),
                |m| app.set_oc_images(m),
            );
            sync_own_comment_status(&app, oc_images.len(), zh);
            if app.get_oc_view_mode() != 0 || app.get_oc_preview() {
                sync_own_comment_preview(
                    &app,
                    &next,
                    html_mode,
                    oc_images,
                    oc_preview_images,
                    avatar_cache,
                );
            }
        });
    }
    {
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_oc_open_embedded_image(move |idx| {
            if idx < 0 {
                return;
            }
            let Some(app) = app_w.upgrade() else { return };
            let zh = app.global::<crate::I18n>().get_zh();
            let mut st = rt.state.borrow_mut();
            let i = idx as usize;
            if i >= st.oc_images.len() {
                return;
            }
            st.viewer_return_modal = "own-comment".to_owned();
            st.viewer_images = st.oc_images.iter().map(|im| im.decoded.clone()).collect();
            st.viewer_index = i;
            st.viewer_title = tr(zh, "个人签名", "Personal Comment").to_owned();
            sync_image_viewer_ui(&app, &st, true);
            app.invoke_dismiss_overlays();
            app.set_active_modal("image-viewer".into());
        });
    }
    {
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_oc_open_preview_image(move |idx| {
            if idx < 0 {
                return;
            }
            let Some(app) = app_w.upgrade() else { return };
            let zh = app.global::<crate::I18n>().get_zh();
            let mut st = rt.state.borrow_mut();
            let i = idx as usize;
            if i >= st.oc_preview_images.len() {
                return;
            }
            st.viewer_return_modal = "own-comment".to_owned();
            st.viewer_images = st.oc_preview_images.clone();
            st.viewer_index = i;
            st.viewer_title = tr(zh, "个人签名", "Personal Comment").to_owned();
            sync_image_viewer_ui(&app, &st, true);
            app.invoke_dismiss_overlays();
            app.set_active_modal("image-viewer".into());
        });
    }
    {
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_oc_toggle_html(move |to_html| {
            let Some(app) = app_w.upgrade() else { return };
            let zh = app.global::<crate::I18n>().get_zh();
            let cur = app.get_oc_text().to_string();
            let converted = if to_html {
                mumble_core::rich_markdown_to_mumble_html(&cur)
            } else {
                mumble_core::html_to_rich_markdown(&cur)
            };
            app.set_oc_html_mode(to_html);
            app.set_oc_text(converted.clone().into());
            app.set_oc_notice("".into());
            let mut st = rt.state.borrow_mut();
            let UiState {
                ref oc_images,
                ref mut oc_preview_images,
                ref mut avatar_cache,
                ..
            } = *st;
            sync_own_comment_status(&app, oc_images.len(), zh);
            if app.get_oc_view_mode() != 0 || app.get_oc_preview() {
                sync_own_comment_preview(
                    &app,
                    &converted,
                    to_html,
                    oc_images,
                    oc_preview_images,
                    avatar_cache,
                );
            }
        });
    }
    {
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_oc_preview_toggled(move |show_preview| {
            let Some(app) = app_w.upgrade() else { return };
            app.set_oc_preview(show_preview);
            if show_preview && app.get_oc_view_mode() != 2 {
                app.set_oc_view_mode(2);
            } else if !show_preview && app.get_oc_view_mode() == 2 {
                app.set_oc_view_mode(0);
            }
            if app.get_oc_view_mode() != 0 || show_preview {
                let raw = app.get_oc_text().to_string();
                let html_mode = app.get_oc_html_mode();
                let mut st = rt.state.borrow_mut();
                let UiState {
                    ref oc_images,
                    ref mut oc_preview_images,
                    ref mut avatar_cache,
                    ..
                } = *st;
                sync_own_comment_preview(
                    &app,
                    &raw,
                    html_mode,
                    oc_images,
                    oc_preview_images,
                    avatar_cache,
                );
            }
        });
    }
    {
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_oc_view_mode_changed(move |mode| {
            let Some(app) = app_w.upgrade() else { return };
            let m = mode.clamp(0, 2);
            app.set_oc_view_mode(m);
            app.set_oc_preview(m == 2);
            if m != 0 {
                let raw = app.get_oc_text().to_string();
                let html_mode = app.get_oc_html_mode();
                let mut st = rt.state.borrow_mut();
                let UiState {
                    ref oc_images,
                    ref mut oc_preview_images,
                    ref mut avatar_cache,
                    ..
                } = *st;
                sync_own_comment_preview(
                    &app,
                    &raw,
                    html_mode,
                    oc_images,
                    oc_preview_images,
                    avatar_cache,
                );
            }
        });
    }
    {
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_oc_changed(move |txt| {
            let Some(app) = app_w.upgrade() else { return };
            let zh = app.global::<crate::I18n>().get_zh();
            let mut st = rt.state.borrow_mut();
            st.own_comment_dirty = true;
            let UiState {
                ref oc_images,
                ref mut oc_preview_images,
                ref mut avatar_cache,
                ..
            } = *st;
            sync_own_comment_status(&app, oc_images.len(), zh);
            if app.get_oc_view_mode() != 0 || app.get_oc_preview() {
                let html_mode = app.get_oc_html_mode();
                sync_own_comment_preview(
                    &app,
                    txt.as_str(),
                    html_mode,
                    oc_images,
                    oc_preview_images,
                    avatar_cache,
                );
            }
        });
    }

    // ---- Server Hub Modal ----

    {
        let core = Rc::clone(&core);
        app.on_copy_server_url(move || {
            let c = core.borrow();
            let snap = c.snapshot();
            let zh = c.is_zh();
            if let Some(url) = copy_server_url_from_snap(&snap) {
                let msg = if zh {
                    format!("已复制服务器链接：{url}")
                } else {
                    format!("Copied server URL: {url}")
                };
                c.push_system_notice(&msg);
            }
        });
    }

    {
        let core = Rc::clone(&core);
        app.on_copy_server_cert(move || {
            let c = core.borrow();
            let snap = c.snapshot();
            let zh = c.is_zh();
            if let Some(si) = &snap.server_info
                && let Some(fp) = si.cert_sha256.as_deref().or(si.cert_sha1.as_deref())
            {
                let _ = write_clipboard_text(fp);
                let msg = if zh {
                    "已复制服务器证书指纹到剪贴板。"
                } else {
                    "Copied server certificate fingerprint to clipboard."
                };
                c.push_system_notice(msg);
            }
        });
    }

    {
        let core = Rc::clone(&core);
        app.on_register_self(move || {
            core.borrow().send(CoreCommand::RegisterSelf);
        });
    }

    {
        let core = Rc::clone(&core);
        app.on_add_access_token(move |token| {
            let t = token.trim();
            if t.is_empty() {
                return;
            }
            let c = core.borrow();
            let mut tokens = c.with_snapshot(|s| s.access_tokens.clone());
            if !tokens.iter().any(|existing| existing == t) {
                tokens.push(t.to_owned());
                c.send(CoreCommand::SetAccessTokens(tokens));
            }
        });
    }

    {
        let core = Rc::clone(&core);
        app.on_remove_access_token(move |idx| {
            let i = idx.max(0) as usize;
            let c = core.borrow();
            let mut tokens = c.with_snapshot(|s| s.access_tokens.clone());
            if i < tokens.len() {
                tokens.remove(i);
                c.send(CoreCommand::SetAccessTokens(tokens));
            }
        });
    }

    {
        let core = Rc::clone(&core);
        app.on_sync_access_tokens(move || {
            let c = core.borrow();
            let tokens = c.with_snapshot(|s| s.access_tokens.clone());
            c.send(CoreCommand::SetAccessTokens(tokens));
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_refresh_ban_list(move || {
            {
                let mut st = rt.state.borrow_mut();
                st.bans_dirty = false;
                st.last_ban_seq = 0;
                st.last_ban_snapshot.clear();
            }
            if let Some(app) = app_w.upgrade() {
                app.set_sh_ban_dirty(false);
                app.set_sh_ban_error("".into());
            }
            core.borrow().send(CoreCommand::QueryBanList);
        });
    }

    {
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_remove_ban_at(move |idx| {
            let Some(app) = app_w.upgrade() else { return };
            let i = idx.max(0) as usize;
            let mut st = rt.state.borrow_mut();
            if i < st.editing_bans.len() {
                st.editing_bans.remove(i);
                st.bans_dirty = true;
            }
            app.set_sh_ban_dirty(st.bans_dirty);
            app.set_sh_ban_error("".into());
            sync_ban_list_model(&app, &st.editing_bans);
        });
    }

    {
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_add_ban_clicked(move |name, addr, mask, reason, mins| {
            let Some(app) = app_w.upgrade() else { return };
            match parse_ban_inputs(&name, &addr, &mask, &reason, &mins) {
                Ok(ban) => {
                    let mut st = rt.state.borrow_mut();
                    st.editing_bans.push(ban);
                    st.bans_dirty = true;
                    sync_ban_list_model(&app, &st.editing_bans);
                    app.set_sh_ban_dirty(true);
                    app.set_sh_ban_name("".into());
                    app.set_sh_ban_addr("".into());
                    app.set_sh_ban_reason("".into());
                    app.set_sh_ban_error("".into());
                }
                Err(msg) => {
                    app.set_sh_ban_error(msg.into());
                }
            }
        });
    }

    fn submit_ban_list_inner(
        app: Option<&AppWindow>,
        core: &Rc<RefCell<CoreEngine>>,
        rt: &Rc<UiRuntime>,
        close_after: bool,
    ) {
        let bans = {
            let mut st = rt.state.borrow_mut();
            st.bans_dirty = false;
            st.last_ban_seq = 0;
            st.editing_bans.clone()
        };
        if let Some(app) = app {
            app.set_sh_ban_dirty(false);
            app.set_sh_ban_error("".into());
        }
        let c = core.borrow();
        c.send(CoreCommand::SendBanList(bans));
        c.send(CoreCommand::QueryBanList);
        if close_after && let Some(app) = app {
            app.set_active_modal("".into());
        }
    }
    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_save_ban_list(move || {
            let app = app_w.upgrade();
            submit_ban_list_inner(app.as_ref(), &core, &rt, true);
        });
    }
    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_apply_ban_list(move || {
            let app = app_w.upgrade();
            submit_ban_list_inner(app.as_ref(), &core, &rt, false);
        });
    }

    {
        let core = Rc::clone(&core);
        app.on_refresh_registered_users(move || {
            core.borrow().send(CoreCommand::QueryUserList);
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_reg_filter_changed(move |_filter| {
            let Some(app) = app_w.upgrade() else { return };
            let c = core.borrow();
            c.with_snapshot(|snap| {
                let mut st = rt.state.borrow_mut();
                sync_server_hub_models(&app, snap, &mut st.avatar_cache);
            });
        });
    }

    {
        let core = Rc::clone(&core);
        app.on_rename_registered_user(move |uid, new_name| {
            let clean = new_name.trim();
            if uid >= 0 && !clean.is_empty() {
                let c = core.borrow();
                c.send(CoreCommand::ChangeRegisteredUser {
                    user_id: uid as u32,
                    name: Some(clean.to_owned()),
                });
                c.send(CoreCommand::QueryUserList);
            }
        });
    }

    {
        let core = Rc::clone(&core);
        app.on_delete_registered_user(move |uid| {
            if uid >= 0 {
                let c = core.borrow();
                c.send(CoreCommand::ChangeRegisteredUser {
                    user_id: uid as u32,
                    name: None,
                });
                c.send(CoreCommand::QueryUserList);
            }
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        app.on_trigger_context_action(move |action| {
            let act = action.trim();
            if !act.is_empty() {
                let c = core.borrow();
                let snap = c.snapshot();
                let mask = snap
                    .context_actions
                    .iter()
                    .find(|ca| ca.action == act)
                    .map_or(0x01, |ca| ca.context);
                let selected = rt.state.borrow().selected;
                let target = if (mask & 0x04) != 0 && matches!(selected, Some((false, _))) {
                    let Some((_, sid)) = selected else { unreachable!() };
                    ContextActionScope::User(sid)
                } else if (mask & 0x02) != 0 && matches!(selected, Some((true, _))) {
                    let Some((_, cid)) = selected else { unreachable!() };
                    ContextActionScope::Channel(cid)
                } else if (mask & 0x01) != 0 || mask == 0 {
                    ContextActionScope::Server
                } else if (mask & 0x02) != 0 {
                    let cid = snapshot_own_channel_id(&snap).unwrap_or(0);
                    ContextActionScope::Channel(cid)
                } else if (mask & 0x04) != 0 {
                    let sid = snap.own_session.unwrap_or(0);
                    ContextActionScope::User(sid)
                } else {
                    ContextActionScope::Server
                };
                c.send(CoreCommand::TriggerContextAction {
                    action: act.to_owned(),
                    target,
                });
            }
        });
    }

    // ---- Modal Close & Window Close ----
    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_close_modal(move || {
            let Some(app) = app_w.upgrade() else { return };
            app.invoke_dismiss_overlays();
            app.set_settings_vol_dragging(false);
            app.set_user_vol_dragging(false);
            let current = app.get_active_modal();
            app.set_active_modal("".into());
            if current == "settings" {
                rt.cleanup_settings_modal_on_dismiss(Some(&app));
            } else if current == "tofu" {
                let took = {
                    let mut st = rt.state.borrow_mut();
                    let id = st.pending_tofu_id.take();
                    if let Some(pid) = id {
                        st.answered_tofu_id = Some(pid);
                    }
                    id
                };
                if let Some(id) = took {
                    core.borrow().send(CoreCommand::RespondTofu {
                        prompt_id: id,
                        decision: TofuDecision::Reject,
                    });
                }
            } else if current == "image-viewer" {
                app.set_iv_image(slint::Image::default());
                app.set_iv_natural_w(0.0);
                app.set_iv_natural_h(0.0);
                app.set_iv_meta("".into());
                let ret = {
                    let mut st = rt.state.borrow_mut();
                    st.viewer_images.clear();
                    st.viewer_index = 0;
                    st.viewer_title.clear();
                    std::mem::take(&mut st.viewer_return_modal)
                };
                if !ret.is_empty() {
                    app.set_active_modal(ret.into());
                    rt.refresh_from_core(&app);
                }
                mumble_core::trim_process_memory();
            } else if current == "user-menu" {
                rt.sync_diag_timer(&app, core.borrow().is_audio_active());
            } else if current == "detail" {
                rt.state.borrow_mut().detail_target = None;
            }
            if app.get_active_modal().is_empty() {
                app.set_um_avatar(slint::Image::default());
                app.set_um_has_avatar(false);
                app.set_um_avatar_wash(slint::Image::default());
                app.set_um_has_avatar_wash(false);
                sync_model_rc(&app.get_um_comment_images(), Vec::new(), |m| {
                    app.set_um_comment_images(m)
                });
                sync_model_rc(&app.get_um_comment_blocks(), Vec::new(), |m| {
                    app.set_um_comment_blocks(m)
                });
                sync_model_rc(&app.get_cm_desc_images(), Vec::new(), |m| {
                    app.set_cm_desc_images(m)
                });
                sync_model_rc(&app.get_cm_desc_blocks(), Vec::new(), |m| {
                    app.set_cm_desc_blocks(m)
                });
                sync_model_rc(&app.get_cm_edit_desc_preview_blocks(), Vec::new(), |m| {
                    app.set_cm_edit_desc_preview_blocks(m)
                });
                sync_model_rc(&app.get_cm_edit_images(), Vec::new(), |m| {
                    app.set_cm_edit_images(m)
                });
                sync_model_rc(&app.get_sh_welcome_images(), Vec::new(), |m| {
                    app.set_sh_welcome_images(m)
                });
                sync_model_rc(&app.get_sh_welcome_blocks(), Vec::new(), |m| {
                    app.set_sh_welcome_blocks(m)
                });
                sync_model_rc(&app.get_detail_images(), Vec::new(), |m| {
                    app.set_detail_images(m)
                });
                sync_model_rc(&app.get_detail_blocks(), Vec::new(), |m| {
                    app.set_detail_blocks(m)
                });
                sync_model_rc(&app.get_ban_entries(), Vec::new(), |m| {
                    app.set_ban_entries(m)
                });
                sync_model_rc(&app.get_registered_users(), Vec::new(), |m| {
                    app.set_registered_users(m)
                });
                sync_model_rc(&app.get_online_registered_users(), Vec::new(), |m| {
                    app.set_online_registered_users(m)
                });
                sync_model_rc(&app.get_acl_rules(), Vec::new(), |m| {
                    app.set_acl_rules(m)
                });
                {
                    let mut st = rt.state.borrow_mut();
                    st.own_comment_dirty = false;
                    st.own_comment_loaded_src = None;
                    st.cm_desc_loaded_src = None;
                    st.cm_desc_images.clear();
                    st.cm_preview_images.clear();
                    st.oc_images.clear();
                    st.oc_preview_images.clear();
                }
                app.set_cm_edit_error("".into());
                app.set_cm_edit_notice("".into());
                app.set_oc_error("".into());
                app.set_oc_notice("".into());
                sync_model_rc(&app.get_oc_images(), Vec::new(), |m| app.set_oc_images(m));
                sync_model_rc(&app.get_oc_preview_blocks(), Vec::new(), |m| {
                    app.set_oc_preview_blocks(m)
                });
                app.set_iv_image(slint::Image::default());
                if !app.global::<RichHover>().get_visible() {
                    let mut st = rt.state.borrow_mut();
                    let before = st.avatar_cache.len();
                    st.avatar_cache
                        .retain(|k, _| !k.starts_with("av:") && !k.starts_with("richimg:"));
                    if st.avatar_cache.len() < before {
                        drop(st);
                        mumble_core::trim_process_memory();
                    }
                }
            }
        });
    }

    // ---- Frameless Custom Window Controls & Close ----
    {
        let app_w = app.as_weak();
        app.on_window_drag_start(move || {
            let Some(app) = app_w.upgrade() else { return };
            app.window().with_winit_window(|w| {
                let _ = w.drag_window();
            });
        });
    }

    {
        let app_w = app.as_weak();
        app.on_window_show_system_menu(move |x, y| {
            let Some(app) = app_w.upgrade() else { return };
            app.window().with_winit_window(|w| {
                w.show_window_menu(winit::dpi::LogicalPosition::new(f64::from(x), f64::from(y)));
            });
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.on_window_minimize(move || {
            let Some(app) = app_w.upgrade() else { return };
            rt.state.borrow_mut().window_minimized = true;
            rt.sync_diag_timer(&app, core.borrow().is_audio_active());
            app.window().set_minimized(true);
        });
    }

    {
        let app_w = app.as_weak();
        app.on_window_toggle_maximize(move || {
            let Some(app) = app_w.upgrade() else { return };
            let cur = app
                .window()
                .with_winit_window(|w| w.is_maximized())
                .unwrap_or_else(|| app.get_window_maximized());
            let next = !cur;
            app.window().set_maximized(next);
            app.set_window_maximized(next);
        });
    }

    {
        let app_w = app.as_weak();
        app.global::<WindowDrag>().on_drag_start(move || {
            let Some(app) = app_w.upgrade() else { return };
            app.window().with_winit_window(|w| {
                let _ = w.drag_window();
            });
        });
    }
    {
        let app_w = app.as_weak();
        app.global::<WindowDrag>().on_show_system_menu(move |x, y| {
            let Some(app) = app_w.upgrade() else { return };
            app.window().with_winit_window(|w| {
                w.show_window_menu(winit::dpi::LogicalPosition::new(f64::from(x), f64::from(y)));
            });
        });
    }
    {
        let app_w = app.as_weak();
        app.global::<WindowDrag>().on_toggle_maximize(move || {
            let Some(app) = app_w.upgrade() else { return };
            let cur = app
                .window()
                .with_winit_window(|w| w.is_maximized())
                .unwrap_or_else(|| app.get_window_maximized());
            let next = !cur;
            app.window().set_maximized(next);
            app.set_window_maximized(next);
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let app_w = app.as_weak();
        app.window().on_winit_window_event(move |win, ev| {
            if let Some(app) = app_w.upgrade() {
                match ev {
                    winit::event::WindowEvent::Occluded(occluded) => {
                        let changed = {
                            let mut st = rt.state.borrow_mut();
                            let prev = st.window_occluded;
                            st.window_occluded = *occluded;
                            prev != *occluded
                        };
                        if changed {
                            rt.sync_diag_timer(&app, core.borrow().is_audio_active());
                        }
                    }
                    winit::event::WindowEvent::Resized(_)
                    | winit::event::WindowEvent::Moved(_) => {
                        let (max, minimized) = win
                            .with_winit_window(|w| {
                                (w.is_maximized(), w.is_minimized().unwrap_or(false))
                            })
                            .unwrap_or_else(|| (win.is_maximized(), false));
                        if app.get_window_maximized() != max {
                            app.set_window_maximized(max);
                        }
                        let changed = {
                            let mut st = rt.state.borrow_mut();
                            let prev = st.window_minimized;
                            st.window_minimized = minimized;
                            prev != minimized
                        };
                        if changed {
                            rt.sync_diag_timer(&app, core.borrow().is_audio_active());
                        }
                    }
                    winit::event::WindowEvent::Focused(focused) => {
                        if app.get_window_focused() != *focused {
                            app.set_window_focused(*focused);
                        }
                        let (max, minimized) = win
                            .with_winit_window(|w| {
                                (w.is_maximized(), w.is_minimized().unwrap_or(false))
                            })
                            .unwrap_or_else(|| (win.is_maximized(), false));
                        if app.get_window_maximized() != max {
                            app.set_window_maximized(max);
                        }
                        let changed = {
                            let mut st = rt.state.borrow_mut();
                            let prev_min = st.window_minimized;
                            let prev_occ = st.window_occluded;
                            st.window_minimized = minimized;
                            if *focused {
                                st.window_occluded = false;
                            }
                            prev_min != st.window_minimized || prev_occ != st.window_occluded
                        };
                        if changed {
                            rt.sync_diag_timer(&app, core.borrow().is_audio_active());
                        }
                    }
                    winit::event::WindowEvent::HoveredFile(path) => {
                        let zh = core.borrow().is_zh();
                        let fname = path
                            .file_name()
                            .and_then(|n| n.to_str())
                            .unwrap_or("file");
                        let label = if zh {
                            format!("松开以添加到消息：{fname}")
                        } else {
                            format!("Drop to attach: {fname}")
                        };
                        app.set_drop_overlay_label(label.into());
                        app.set_drop_overlay_active(true);
                    }
                    winit::event::WindowEvent::HoveredFileCancelled => {
                        app.set_drop_overlay_active(false);
                    }
                    winit::event::WindowEvent::DroppedFile(path) => {
                        handle_dropped_file(&app, &core, &rt, path);
                    }
                    _ => {}
                }
            }
            EventResult::Propagate
        });
    }

    {
        let core = Rc::clone(&core);
        let rt = Rc::clone(&runtime);
        let hide_cb = Rc::clone(&hooks.on_hide_to_tray);
        let quit_cb = Rc::clone(&hooks.on_quit);
        let tray_avail = hooks.tray_available;
        let perform_close = Rc::new(move || {
            rt.stop_timers_and_preview();
            let minimize = core.borrow().with_config(|cfg| cfg.ui.minimize_to_tray);
            if minimize && tray_avail {
                hide_cb();
            } else {
                quit_cb();
            }
        });

        let close_btn_cb = Rc::clone(&perform_close);
        app.on_window_close(move || {
            close_btn_cb();
        });

        app.window().on_close_requested(move || {
            perform_close();
            CloseRequestResponse::HideWindow
        });
    }

    runtime
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sync_chat_model_rc_rolling_shift_avoids_full_rewrite() {
        let make_row = |i: usize| -> ChatRowModel {
            let link_vm = VecModel::from(vec![crate::RichLinkModel {
                label: SharedString::from(format!("L{i}")),
                url: SharedString::from(format!("https://example.com/{i}")),
            }]);
            ChatRowModel {
                chat_index: 0,
                sender: SharedString::from("User"),
                sender_session: 1,
                time: SharedString::from("12:00:00"),
                body: SharedString::from(format!("msg-{i}")),
                target: SharedString::from("频道"),
                target_badge: SharedString::from("频道"),
                has_target_badge: false,
                is_system: false,
                is_self: false,
                links: ModelRc::new(link_vm),
                has_links: true,
                has_inline_image: false,
                inline_image: slint::Image::default(),
                inline_image_w: 0.0,
                inline_image_h: 0.0,
                inline_image_info: SharedString::default(),
                extra_image_count: 0,
            }
        };

        let initial: Vec<ChatRowModel> = (0..120).map(make_row).collect();
        let initial_ptrs: Vec<*const VecModel<crate::RichLinkModel>> = initial
            .iter()
            .map(|r| {
                r.links
                    .as_any()
                    .downcast_ref::<VecModel<crate::RichLinkModel>>()
                    .unwrap() as *const _
            })
            .collect();

        let mut model = ModelRc::new(VecModel::from(initial));
        // Simulate rolling window dropping oldest 1 entry and appending 120.
        let rolled: Vec<ChatRowModel> = (1..121).map(make_row).collect();
        let current = model.clone();
        sync_chat_model_rc(&current, rolled, |m| model = m);

        assert_eq!(model.row_count(), 120);
        for i in 0..119 {
            let row = model.row_data(i).unwrap();
            assert_eq!(row.body.as_str(), format!("msg-{}", i + 1));
            let ptr = row
                .links
                .as_any()
                .downcast_ref::<VecModel<crate::RichLinkModel>>()
                .unwrap() as *const _;
            // Exact same inner VecModel proves row i was shifted via remove(0), NOT rewritten via set_row_data!
            assert_eq!(ptr, initial_ptrs[i + 1], "row {i} was unnecessarily rewritten");
        }
        assert_eq!(model.row_data(119).unwrap().body.as_str(), "msg-120");
    }

    #[test]
    fn format_system_chat_line_collapses_multiline_and_keeps_single_line() {
        assert_eq!(
            format_system_chat_line("  Connected via UDP.  "),
            "Connected via UDP."
        );
        assert_eq!(
            format_system_chat_line("Welcome line 1\n\n  Line 2  \r\nLine 3"),
            "Welcome line 1 · Line 2 · Line 3"
        );
    }
}
