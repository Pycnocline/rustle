use mumble_core::TreeRow;

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RectF {
    pub left: f32,
    pub top: f32,
    pub right: f32,
    pub bottom: f32,
}

#[cfg_attr(not(windows), allow(dead_code))]
impl RectF {
    pub const fn new(left: f32, top: f32, right: f32, bottom: f32) -> Self {
        Self {
            left,
            top,
            right,
            bottom,
        }
    }

    pub fn width(self) -> f32 {
        (self.right - self.left).max(0.0)
    }

    pub fn height(self) -> f32 {
        (self.bottom - self.top).max(0.0)
    }

    pub fn contains(self, x: f32, y: f32) -> bool {
        x >= self.left && x <= self.right && y >= self.top && y <= self.bottom
    }
}

#[cfg_attr(not(windows), allow(dead_code))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolbarAction {
    ConnectToggle,
    MuteToggle,
    DeafToggle,
    Settings,
    MinimizeToTray,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ToolbarButtonRect {
    pub action: ToolbarAction,
    pub rect: RectF,
    pub label: &'static str,
}

#[cfg_attr(not(windows), allow(dead_code))]
#[derive(Debug, Clone)]
pub struct LayoutMetrics {
    pub width: f32,
    #[allow(dead_code)]
    pub height: f32,
    pub toolbar_rect: RectF,
    pub toolbar_buttons: [ToolbarButtonRect; 5],
    pub tree_rect: RectF,
    pub splitter_rect: RectF,
    pub chat_log_rect: RectF,
    pub chat_input_rect: RectF,
    pub status_rect: RectF,
    pub meter_rect: RectF,
    pub row_height: f32,
}

#[cfg_attr(not(windows), allow(dead_code))]
impl LayoutMetrics {
    pub const TOOLBAR_HEIGHT: f32 = 34.0;
    pub const SPLITTER_WIDTH: f32 = 5.0;
    pub const CHAT_INPUT_HEIGHT: f32 = 28.0;
    pub const ROW_HEIGHT: f32 = 23.0;

    pub fn compute(width: f32, height: f32, splitter_ratio: f32, silent_alert: bool) -> Self {
        let w = width.max(360.0);
        let h = height.max(260.0);
        let status_h = if silent_alert { 60.0 } else { 40.0 };

        let toolbar_rect = RectF::new(0.0, 0.0, w, Self::TOOLBAR_HEIGHT);
        let status_rect = RectF::new(0.0, h - status_h, w, h);

        let body_top = Self::TOOLBAR_HEIGHT;
        let body_bottom = status_rect.top;
        let split_x = (w * splitter_ratio.clamp(0.22, 0.72))
            .clamp(170.0, (w - 180.0).max(170.0));

        let tree_rect = RectF::new(0.0, body_top, split_x, body_bottom);
        let splitter_rect = RectF::new(split_x, body_top, split_x + Self::SPLITTER_WIDTH, body_bottom);

        let right_left = splitter_rect.right;
        let chat_input_rect = RectF::new(
            right_left + 6.0,
            body_bottom - Self::CHAT_INPUT_HEIGHT - 6.0,
            w - 6.0,
            body_bottom - 6.0,
        );
        let chat_log_rect = RectF::new(right_left, body_top, w, chat_input_rect.top - 4.0);

        let meter_rect = RectF::new(10.0, status_rect.top + 8.0, 210.0, status_rect.top + 22.0);

        let mut x = 8.0;
        let by0 = 5.0;
        let by1 = 29.0;

        let b0 = ToolbarButtonRect {
            action: ToolbarAction::ConnectToggle,
            rect: RectF::new(x, by0, x + 78.0, by1),
            label: "Connect",
        };
        x += 84.0;
        let b1 = ToolbarButtonRect {
            action: ToolbarAction::MuteToggle,
            rect: RectF::new(x, by0, x + 68.0, by1),
            label: "Mute",
        };
        x += 74.0;
        let b2 = ToolbarButtonRect {
            action: ToolbarAction::DeafToggle,
            rect: RectF::new(x, by0, x + 74.0, by1),
            label: "Deafen",
        };
        x += 80.0;
        let b3 = ToolbarButtonRect {
            action: ToolbarAction::Settings,
            rect: RectF::new(x, by0, x + 72.0, by1),
            label: "Settings",
        };
        x += 78.0;
        let b4 = ToolbarButtonRect {
            action: ToolbarAction::MinimizeToTray,
            rect: RectF::new(x, by0, x + 64.0, by1),
            label: "Tray",
        };

        Self {
            width: w,
            height: h,
            toolbar_rect,
            toolbar_buttons: [b0, b1, b2, b3, b4],
            tree_rect,
            splitter_rect,
            chat_log_rect,
            chat_input_rect,
            status_rect,
            meter_rect,
            row_height: Self::ROW_HEIGHT,
        }
    }
}

#[cfg_attr(not(windows), allow(dead_code))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HitTarget {
    None,
    Toolbar(ToolbarAction),
    Splitter,
    ChannelChevron { id: u32 },
    ChannelRow { id: u32 },
    UserRow { session: u32 },
    ChatArea,
    StatusBar,
}

#[cfg_attr(not(windows), allow(dead_code))]
pub fn hit_test(
    x: f32,
    y: f32,
    layout: &LayoutMetrics,
    rows: &[TreeRow],
    tree_scroll_y: f32,
) -> HitTarget {
    for btn in &layout.toolbar_buttons {
        if btn.rect.contains(x, y) {
            return HitTarget::Toolbar(btn.action);
        }
    }
    if layout.splitter_rect.contains(x, y) {
        return HitTarget::Splitter;
    }
    if layout.tree_rect.contains(x, y) {
        let local_y = (y - layout.tree_rect.top - 4.0) + tree_scroll_y;
        if local_y >= 0.0 {
            let idx = (local_y / layout.row_height) as usize;
            if let Some(row) = rows.get(idx) {
                match *row {
                    TreeRow::Channel { id, depth, has_children, .. } => {
                        let indent = 8.0 + depth as f32 * 16.0;
                        if has_children && x >= indent && x <= indent + 18.0 {
                            return HitTarget::ChannelChevron { id };
                        }
                        return HitTarget::ChannelRow { id };
                    }
                    TreeRow::User { session, .. } => {
                        return HitTarget::UserRow { session };
                    }
                }
            }
        }
        return HitTarget::None;
    }
    if layout.chat_log_rect.contains(x, y) {
        return HitTarget::ChatArea;
    }
    if layout.status_rect.contains(x, y) {
        return HitTarget::StatusBar;
    }
    HitTarget::None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_expands_status_bar_on_silent_alert_and_hits_rows() {
        let normal = LayoutMetrics::compute(800.0, 540.0, 0.4, false);
        let alert = LayoutMetrics::compute(800.0, 540.0, 0.4, true);
        assert!(alert.status_rect.height() > normal.status_rect.height());

        let rows = vec![
            TreeRow::Channel {
                id: 0,
                depth: 0,
                has_children: true,
                collapsed: false,
            },
            TreeRow::User {
                session: 42,
                depth: 1,
            },
        ];
        assert_eq!(
            hit_test(14.0, LayoutMetrics::TOOLBAR_HEIGHT + 10.0, &normal, &rows, 0.0),
            HitTarget::ChannelChevron { id: 0 }
        );
        assert_eq!(
            hit_test(80.0, LayoutMetrics::TOOLBAR_HEIGHT + 10.0, &normal, &rows, 0.0),
            HitTarget::ChannelRow { id: 0 }
        );
        assert_eq!(
            hit_test(80.0, LayoutMetrics::TOOLBAR_HEIGHT + 32.0, &normal, &rows, 0.0),
            HitTarget::UserRow { session: 42 }
        );
    }
}
