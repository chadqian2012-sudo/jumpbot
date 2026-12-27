//! Parent surface and owner-drawn controls. All geometry is in logical pixels.
use crate::{
    console::{
        activity_header_layout, controls_layout, metrics_body_layout, parse_jump_log,
        parse_shortcuts, status_header_layout, ActivityHeaderLayout, BlockShape, ControlsLayout,
        Jump, JumpSample, LogicalRect, MetricsBodyLayout, NoticeTone, ParsedJumpLog, Pose, StatusHeaderLayout,
        TileSpecs, CADENCE_HISTORY_CAP, MAX_BLOCK_REL_SIZE, MIN_BLOCK_REL_SIZE,
    },
    motion::{
        breath_wave, button_label_crossfade, charge_coil, cylinder_shade_factor, ease_out_cubic,
        hover_lift_px, impact_ring_curve, platform_rise_curve, ribbon_retract_alpha,
        roller_handoff_alpha, rubber_band, safe_powf, scroll_rubber_band, smootherstep,
        spring_curve, volume_squash_scale, Roller, Slot, Spring, Spring2D,
    },
    native::{wide, Id},
};
use std::{
    cell::RefCell,
    collections::{HashMap, VecDeque},
    ptr::{null, null_mut},
    time::{Duration, Instant},
};
use windows_sys::Win32::{
    Foundation::*,
    Graphics::Gdi::*,
    UI::{
        Controls::{DRAWITEMSTRUCT, ODS_DISABLED, ODS_FOCUS, ODS_SELECTED},
        WindowsAndMessaging::*,
    },
};

pub fn rect(x: i32, y: i32, w: i32, h: i32) -> RECT {
    RECT {
        left: x,
        top: y,
        right: x + w,
        bottom: y + h,
    }
}
fn logical_rect(r: LogicalRect) -> RECT {
    rect(r.x, r.y, r.w, r.h)
}
fn rgb(hex: u32) -> u32 {
    ((hex & 255) << 16) | (hex & 0xff00) | (hex >> 16)
}
pub fn lerp_color(a: u32, b: u32, t: f32) -> u32 {
    let t = if t.is_finite() {
        t.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let mix = |shift: u32| -> u32 {
        let ca = ((a >> shift) & 0xff) as f32;
        let cb = ((b >> shift) & 0xff) as f32;
        (ca + (cb - ca) * t).round().clamp(0.0, 255.0) as u32
    };
    mix(0) | (mix(8) << 8) | (mix(16) << 16)
}
pub const AMBER: u32 = 0x1fb3ff;
pub const ALERT: u32 = 0x475ae0; // rgb(0xe05a47)
pub const SAGE: u32 = 0x80a668; // rgb(0x68a680)
pub const DEFAULT_RATIOS: [f32; 3] = [0.58, 0.66, 0.66];
#[inline]
fn is_dark_colors(c: Colors) -> bool {
    (c.panel & 0xff) < 0x80
}
fn accent_amber(c: Colors) -> u32 {
    // Richer burnished gold on cream light panels for crisp fine-line & typography contrast.
    if is_dark_colors(c) {
        AMBER
    } else {
        rgb(0xd48200)
    }
}
fn accent_sage(c: Colors) -> u32 {
    if is_dark_colors(c) {
        SAGE
    } else {
        rgb(0x3f845c)
    }
}
fn accent_alert(c: Colors) -> u32 {
    if is_dark_colors(c) {
        ALERT
    } else {
        rgb(0xc94230)
    }
}

/// RAII wrapper around a GDI pen ensuring `SelectObject` restore + `DeleteObject` (0 handle leaks).
struct PenGuard {
    dc: HDC,
    pen: HPEN,
    old: HGDIOBJ,
}

impl PenGuard {
    unsafe fn round_solid(dc: HDC, width: i32, color: u32) -> Option<Self> {
        let w = width.max(1);
        let pen = if w >= 2 {
            let lb = LOGBRUSH {
                lbStyle: BS_SOLID,
                lbColor: color,
                lbHatch: 0,
            };
            let ext = ExtCreatePen(
                (PS_GEOMETRIC | PS_SOLID | PS_ENDCAP_ROUND | PS_JOIN_ROUND) as u32,
                w as u32,
                &lb,
                0,
                null(),
            );
            if ext.is_null() {
                CreatePen(PS_SOLID, w, color)
            } else {
                ext
            }
        } else {
            CreatePen(PS_SOLID, w, color)
        };
        if pen.is_null() {
            return None;
        }
        let old = SelectObject(dc, pen);
        Some(Self { dc, pen, old })
    }
}

impl Drop for PenGuard {
    fn drop(&mut self) {
        unsafe {
            SelectObject(self.dc, self.old);
            DeleteObject(self.pen);
        }
    }
}

#[derive(Clone, Copy)]
pub struct Colors {
    pub paper: u32,
    pub panel: u32,
    pub ink: u32,
    pub muted: u32,
    pub rule: u32,
    pub chip: u32,
    pub header: u32,
    pub track: u32,
}
impl Colors {
    pub fn new(dark: bool) -> Self {
        let [paper, panel, ink, muted, rule, chip, header, track] = if dark {
            [
                0x161512, 0x211f1b, 0xf5f1e8, 0xa9a499, 0x3b3830, 0x2d2a24, 0x12110f, 0x191814,
            ]
        } else {
            [
                0xf1eee6, 0xfefcf7, 0x181714, 0x5c5950, 0xd7d1c3, 0xeae5da, 0xfcfaf4, 0xe3ded2,
            ]
        };
        Self {
            paper: rgb(paper),
            panel: rgb(panel),
            ink: rgb(ink),
            muted: rgb(muted),
            rule: rgb(rule),
            chip: rgb(chip),
            header: rgb(header),
            track: rgb(track),
        }
    }
}
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ConnState {
    Disconnected,
    Waiting,
    Connected,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Divider {
    Columns,
    LeftRow,
    RightRow,
}

impl Divider {
    const ALL: [Self; 3] = [Self::Columns, Self::LeftRow, Self::RightRow];

    pub fn axis(self, x: i32, y: i32) -> i32 {
        if self == Self::Columns {
            x
        } else {
            y
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
pub struct Layout {
    pub scale: f32,
    pub w: i32,
    pub h: i32,
    pub top: i32,
    pub ratios: [f32; 3],
    pub stretch: [i32; 3],
}

impl Layout {
    pub fn new(
        width: i32,
        height: i32,
        dpi: u32,
        top: i32,
        ratios: [f32; 3],
        stretch: [i32; 3],
    ) -> Self {
        // Keep a full logical canvas even on a small display or with the notice visible.
        let scale = (dpi as f32 / 96.)
            .min(width as f32 / 860.)
            .min(height as f32 / 640.);
        Self {
            scale,
            w: (width as f32 / scale).round() as i32,
            h: (height as f32 / scale).round() as i32,
            top,
            ratios,
            stretch,
        }
    }
    // Origin, usable span, minimum and maximum divider center in logical pixels.
    fn track(self, d: Divider) -> (i32, i32, i32, i32) {
        match d {
            Divider::Columns => (32, self.w - 64, 32 + 380, self.w - 32 - 304),
            Divider::LeftRow => (
                self.top,
                self.h - 24 - self.top,
                self.top + 210,
                self.h - 194,
            ),
            Divider::RightRow => (
                self.top,
                self.h - 24 - self.top,
                self.top + 272,
                self.h - 154,
            ),
        }
    }
    fn base_position(self, d: Divider) -> i32 {
        let (start, span, lo, hi) = self.track(d);
        (start + (span as f32 * self.ratios[d as usize]).round() as i32).clamp(lo, hi)
    }
    pub fn position(self, d: Divider) -> i32 {
        self.base_position(d)
    }
    pub fn move_to(&mut self, d: Divider, pos: i32, rubber: bool) -> bool {
        let (start, span, lo, hi) = self.track(d);
        let clamped = pos.clamp(lo, hi);
        let next_stretch = if rubber {
            rubber_band((pos - clamped) as f32, 5.0)
                .round()
                .clamp(-5.0, 5.0) as i32
        } else {
            0
        };
        let old_pos = self.position(d);
        let old_stretch = self.stretch[d as usize];
        self.ratios[d as usize] = (clamped - start) as f32 / span as f32;
        self.stretch[d as usize] = next_stretch;
        self.position(d) != old_pos || self.stretch[d as usize] != old_stretch
    }
    fn left(self) -> i32 {
        self.position(Divider::Columns) - 32
    }
    fn right(self) -> i32 {
        self.position(Divider::Columns) + 8
    }
    pub fn band(self, d: Divider) -> RECT {
        let pos = self.position(d);
        match d {
            Divider::Columns => rect(pos - 8, self.top, 16, self.h - 24 - self.top),
            Divider::LeftRow => rect(24, pos - 8, self.left(), 16),
            Divider::RightRow => rect(self.right(), pos - 8, self.w - 24 - self.right(), 16),
        }
    }
    pub fn hit(self, x: i32, y: i32) -> Option<Divider> {
        Divider::ALL.into_iter().find(|&d| {
            let r = self.pixels(self.band(d));
            x >= r.left && x < r.right && y >= r.top && y < r.bottom
        })
    }
    pub fn logical_axis(self, d: Divider, x: i32, y: i32) -> i32 {
        (d.axis(x, y) as f32 / self.scale).round() as i32
    }
    pub fn px(self, v: i32) -> i32 {
        (v as f32 * self.scale).round() as i32
    }
    fn status_layout(self) -> StatusHeaderLayout {
        status_header_layout(self.left(), self.top, self.position(Divider::LeftRow))
    }
    fn metrics_layout(self) -> MetricsBodyLayout {
        let right = self.right();
        let right_width = self.w - right - 24;
        metrics_body_layout(right, right_width, self.top, self.position(Divider::RightRow))
    }
    fn controls_layout(self) -> ControlsLayout {
        controls_layout(self.left(), self.position(Divider::LeftRow), self.h)
    }
    fn activity_layout(self) -> ActivityHeaderLayout {
        let right = self.right();
        let right_width = self.w - right - 24;
        activity_header_layout(right, right_width, self.position(Divider::RightRow), self.h)
    }
    fn pixels_logical(self, r: LogicalRect) -> RECT {
        self.pixels(logical_rect(r))
    }
    fn diagram(self) -> RECT {
        logical_rect(self.status_layout().diagram)
    }
    pub fn diagram_pixels(self) -> RECT {
        self.pixels(self.diagram())
    }
    pub fn top_stripe_pixels(self) -> RECT {
        self.pixels(rect(0, 0, self.w + 2, 4))
    }
    pub fn top_pill_pixels(self) -> RECT {
        self.pixels(rect(192, 13, 98, 30))
    }
    fn card_logical_rect(self, idx: usize) -> RECT {
        let left_split = self.position(Divider::LeftRow);
        let right_split = self.position(Divider::RightRow);
        let right_width = self.w - self.right() - 24;
        match idx {
            0 => rect(24, self.top, self.left(), left_split - self.top - 10),
            1 => rect(
                self.right(),
                self.top,
                right_width,
                right_split - self.top - 10,
            ),
            2 => rect(24, left_split + 12, self.left(), self.h - left_split - 36),
            3 => rect(
                self.right(),
                right_split + 12,
                right_width,
                self.h - right_split - 36,
            ),
            _ => RECT::default(),
        }
    }
    pub fn card_index_at(self, x: i32, y: i32) -> Option<usize> {
        (0..4).find(|&idx| {
            let r = self.pixels(self.card_logical_rect(idx));
            x >= r.left && x < r.right && y >= r.top && y < r.bottom
        })
    }
    pub fn card_frame_dirty_rects(self, idx: usize) -> [RECT; 4] {
        if idx >= 4 {
            return [RECT::default(); 4];
        }
        let c = self.pixels(self.card_logical_rect(idx));
        let t = self.px(3).max(3);
        [
            RECT {
                left: c.left,
                top: c.top,
                right: c.right,
                bottom: (c.top + t).min(c.bottom),
            },
            RECT {
                left: c.left,
                top: (c.bottom - t).max(c.top),
                right: c.right,
                bottom: c.bottom + 3,
            },
            RECT {
                left: c.left,
                top: c.top,
                right: (c.left + t).min(c.right),
                bottom: c.bottom,
            },
            RECT {
                left: (c.right - t).max(c.left),
                top: c.top,
                right: c.right,
                bottom: c.bottom,
            },
        ]
    }
    pub fn sparkline_pixels(self) -> RECT {
        self.pixels_logical(self.metrics_layout().sparkline)
    }
    pub fn metric_row_pixels(self, row_idx: usize) -> RECT {
        if row_idx >= 4 {
            return RECT::default();
        }
        let ml = self.metrics_layout();
        let right_width = self.w - self.right() - 24;
        let row_top = ml.rows_top + row_idx as i32 * ml.row_step;
        self.pixels(rect(
            self.right() + 10,
            row_top + 1,
            (right_width - 20).max(4),
            (ml.row_step - 2).max(16),
        ))
    }
    pub fn metric_row_at(self, x: i32, y: i32) -> Option<usize> {
        (0..4).find(|&idx| {
            let r = self.metric_row_pixels(idx);
            x >= r.left && x < r.right && y >= r.top && y < r.bottom
        })
    }
    pub fn entry_bar_pixels(self) -> [RECT; 6] {
        let left_split = self.position(Divider::LeftRow);
        let right_split = self.position(Divider::RightRow);
        let act = self.activity_layout();
        let right_width = self.w - self.right() - 24;
        let act_top = right_split + 12;
        [
            self.top_stripe_pixels(),
            self.pixels(rect(24, 130, self.w - 48, 4)),
            self.pixels(rect(24, self.top, 80, 5)),
            self.pixels(rect(self.right(), self.top, 80, 5)),
            self.pixels(rect(24, left_split + 12, 80, 5)),
            self.pixels(rect(
                self.right(),
                act_top,
                right_width.max(4),
                (act.rule_y + 2 - act_top).max(4),
            )),
        ]
    }
    pub fn conn_dot_pixels(self) -> RECT {
        self.pixels_logical(self.status_layout().conn_dot)
    }
    pub fn footer_telemetry_pixels(self) -> RECT {
        self.pixels_logical(self.status_layout().telemetry)
    }
    pub fn activity_header_pixels(self) -> RECT {
        self.pixels_logical(self.activity_layout().subtitle)
    }
    pub fn metric_gauge_pixels(self, id: Id) -> RECT {
        let ml = self.metrics_layout();
        let row_idx = if id == Id::Hit { 2 } else { 3 };
        let ry = self.px(ml.rows_top + row_idx * ml.row_step);
        let right_width = self.w - self.right() - 24;
        rect(
            self.px(self.right() + 18),
            ry - self.px(3).max(3),
            self.px((right_width - 36).max(4)),
            self.px(6).max(6),
        )
    }
    pub fn divider_dirty_pixels(self, d: Divider) -> RECT {
        let r = match d {
            Divider::Columns => rect(24, self.top, self.w - 48, self.h - 24 - self.top),
            Divider::LeftRow => rect(24, self.top, self.left(), self.h - 24 - self.top),
            Divider::RightRow => rect(
                self.right(),
                self.top,
                self.w - 24 - self.right(),
                self.h - 24 - self.top,
            ),
        };
        self.pixels(r)
    }
    pub fn pixels(self, b: RECT) -> RECT {
        RECT {
            left: self.px(b.left),
            top: self.px(b.top),
            right: self.px(b.right),
            bottom: self.px(b.bottom),
        }
    }
    pub fn bounds(self, id: Id) -> RECT {
        use Id::*;
        let Self { w, .. } = self;
        let b = match id {
            Theme => rect(w - 158, 11, 134, 32),
            Shortcuts => rect(w - 336, 95, 312, 30),
            Notice => rect(24, 140, w - 48, 30),
            Phase => logical_rect(self.status_layout().phase_badge),
            PhaseNote => logical_rect(self.status_layout().phase_note),
            Window => logical_rect(self.status_layout().window_label),
            Countdown => logical_rect(self.status_layout().countdown),
            Score => logical_rect(self.metrics_layout().score_value),
            Jumps | Hit | Land | Elapsed => {
                let ml = self.metrics_layout();
                let i = match id {
                    Jumps => 0,
                    Hit => 1,
                    Land => 2,
                    _ => 3,
                };
                rect(
                    ml.row_value_x,
                    ml.rows_top + i * ml.row_step + 3,
                    ml.row_value_w,
                    (ml.row_step - 5).max(16),
                )
            }
            ActualBackend => logical_rect(self.metrics_layout().footer.backend_chip),
            Kernel => logical_rect(self.metrics_layout().footer.kernel_chip),
            Backend => {
                // Win32 CBS_DROPDOWNLIST window height governs the dropdown popup list height.
                let cb = self.controls_layout().backend_combo;
                rect(cb.x, cb.y, cb.w, cb.h.max(180))
            }
            Daemon => logical_rect(self.controls_layout().daemon_check),
            Primary => logical_rect(self.controls_layout().primary_btn),
            Stop => logical_rect(self.controls_layout().stop_btn),
            Check => logical_rect(self.controls_layout().check_btn),
            LogCopy => logical_rect(self.activity_layout().copy_btn),
            LogSmaller => logical_rect(self.activity_layout().smaller_btn),
            LogLarger => logical_rect(self.activity_layout().larger_btn),
            Ledger | Empty => logical_rect(self.activity_layout().ledger),
        };
        self.pixels(b)
    }
}
/// Include all selectable log sizes and the combo row so later edits can reuse the scale.
pub fn font_pixel_heights_differ(a: f32, b: f32) -> bool {
    if !a.is_finite() || !b.is_finite() || a <= 0.0 || b <= 0.0 {
        return true;
    }
    let px_at = |h: i32, s: f32| (h as f32 * s).round() as i32;
    (10..=21).chain([28, 34, 42]).any(|h| px_at(h, a) != px_at(h, b))
}

pub struct Fonts {
    pub body: HFONT,
    pub log: HFONT,
    pub small: HFONT,
    pub strong: HFONT,
    pub latin: HFONT,
    pub score: HFONT,
    pub title: HFONT,
    pub section: HFONT,
    pub keycap: HFONT,
    score_digit_w: i32,
    latin_digit_w: i32,
}
impl Fonts {
    unsafe fn make(l: Layout, face: &str, height: i32, weight: i32) -> HFONT {
        CreateFontW(
            -l.px(height),
            0,
            0,
            0,
            weight,
            0,
            0,
            0,
            1,
            0,
            0,
            5,
            0,
            wide(face).as_ptr(),
        )
    }
    unsafe fn measure_max_digit_width(dc: HDC, font: HFONT, pad: i32) -> i32 {
        if dc.is_null() || font.is_null() {
            return 0;
        }
        let old = SelectObject(dc, font);
        let max_w = ('0'..='9').map(|d| char_width(dc, d)).max().unwrap_or(0);
        SelectObject(dc, old);
        if max_w > 0 { max_w + pad } else { 0 }
    }
    pub unsafe fn log(l: Layout, size: i32) -> HFONT {
        Self::make(l, "Microsoft YaHei UI", size, 400)
    }
    pub unsafe fn new(l: Layout, log_size: i32) -> Self {
        let f = |face, height, weight| Self::make(l, face, height, weight);
        let latin = f("Saira", 15, 700);
        let score = f("Saira", 42, 800);
        let pad = l.px(1);
        let dc = GetDC(null_mut());
        let (score_digit_w, latin_digit_w) = if !dc.is_null() {
            let sw = Self::measure_max_digit_width(dc, score, pad);
            let lw = Self::measure_max_digit_width(dc, latin, pad);
            ReleaseDC(null_mut(), dc);
            (sw, lw)
        } else {
            (0, 0)
        };
        Self {
            body: f("Microsoft YaHei UI", 15, 400),
            log: Self::log(l, log_size),
            small: f("Microsoft YaHei UI", 13, 400),
            strong: f("Microsoft YaHei UI", 16, 700),
            latin,
            score,
            title: f("Microsoft YaHei UI", 34, 800),
            section: f("Microsoft YaHei UI", 21, 700),
            keycap: f("Saira", 12, 700),
            score_digit_w,
            latin_digit_w,
        }
    }
    fn cached_digit_width(&self, id: Id) -> i32 {
        match id {
            Id::Score => self.score_digit_w,
            Id::Jumps | Id::Hit | Id::Land | Id::Elapsed | Id::Countdown => self.latin_digit_w,
            _ => 0,
        }
    }
    pub fn control(&self, id: Id) -> HFONT {
        match id {
            Id::Ledger | Id::Empty => self.log,
            Id::Score => self.score,
            Id::Phase | Id::Primary | Id::Check | Id::Stop => self.strong,
            Id::Jumps | Id::Hit | Id::Land | Id::Elapsed | Id::Countdown => self.latin,
            Id::Shortcuts | Id::Window | Id::Kernel | Id::ActualBackend => self.small,
            _ => self.body,
        }
    }
}
impl Drop for Fonts {
    fn drop(&mut self) {
        unsafe {
            for h in [
                self.body,
                self.log,
                self.small,
                self.strong,
                self.latin,
                self.score,
                self.title,
                self.section,
                self.keycap,
            ] {
                DeleteObject(h);
            }
        }
    }
}
#[derive(Clone, Copy, Debug)]
pub struct ButtonAnim {
    pub hover: Spring,
    pub press: Spring,
    pub flash: Spring,
    pub enabled_t: Spring,
    pub cursor_u: f32,
}

impl Default for ButtonAnim {
    fn default() -> Self {
        Self {
            hover: Spring::hover(0.0),
            press: Spring::press(0.0),
            flash: Spring::pulse(0.0),
            enabled_t: Spring::snappy(1.0),
            cursor_u: 0.5,
        }
    }
}

impl ButtonAnim {
    pub fn active(&self) -> bool {
        !self.hover.settled()
            || !self.press.settled()
            || !self.flash.settled()
            || !self.enabled_t.settled()
    }
    pub fn step(&mut self, dt: f32) {
        self.hover.step(dt);
        self.press.step(dt);
        self.flash.step(dt);
        self.enabled_t.step(dt);
    }
    pub fn snap(&mut self) {
        self.hover.snap(self.hover.target);
        self.press.snap(self.press.target);
        self.flash.snap(self.flash.target);
        self.enabled_t.snap(self.enabled_t.target);
    }
    pub fn trigger_flash(&mut self, motion: bool) {
        if motion {
            self.flash.snap(1.0);
            self.flash.set_target(0.0);
        } else {
            self.flash.snap(0.0);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PhaseTone {
    Idle,
    Active,
    Warm,
    Alert,
}

impl PhaseTone {
    pub fn for_phase(phase: &str, has_notice: bool) -> Self {
        match phase {
            "playing" | "landing" | "acquiring" | "selftest" | "starting" => Self::Active,
            "waiting_window" | "countdown" | "resuming" | "paused" | "pausing" => Self::Warm,
            "capture_blocked" | "unrecognized_dark" | "blocked_modal" | "dead" => Self::Alert,
            "stopped" if has_notice => Self::Alert,
            _ => Self::Idle,
        }
    }
    pub fn colors(self, c: Colors) -> (u32, u32, u32, u32) {
        // (bg, border, left_bar, text)
        let warm_accent = accent_amber(c);
        match self {
            Self::Idle => (
                c.chip,
                lerp_color(c.rule, c.muted, 0.26),
                lerp_color(c.rule, c.muted, 0.58),
                c.ink,
            ),
            Self::Active => (
                AMBER,
                lerp_color(AMBER, rgb(0xc47d00), 0.24),
                AMBER,
                rgb(0x171714),
            ),
            Self::Warm => (
                lerp_color(c.chip, AMBER, if is_dark_colors(c) { 0.22 } else { 0.26 }),
                warm_accent,
                warm_accent,
                c.ink,
            ),
            Self::Alert => (
                ALERT,
                lerp_color(ALERT, rgb(0x8e2418), 0.22),
                ALERT,
                rgb(0xfffefa),
            ),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LogTone {
    Normal,
    Alert,
    Landed,
    Info,
}

impl LogTone {
    pub fn classify(text: &str) -> Self {
        if text.contains("本局结束")
            || text.contains("失败")
            || text.contains("退出")
            || text.contains("无法")
            || text.contains("遮挡")
            || text.contains("断开")
        {
            Self::Alert
        } else if text.starts_with("第 ") && text.contains("已落地") {
            Self::Landed
        } else if text.contains("已找到") || text.contains("通过") || text.contains("识别后端") {
            Self::Info
        } else {
            Self::Normal
        }
    }

    fn bar_color(self, c: Colors) -> u32 {
        match self {
            Self::Alert => accent_alert(c),
            Self::Landed => accent_amber(c),
            Self::Info => accent_sage(c),
            Self::Normal => c.rule,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct CadenceBar {
    pub height: Spring,
    pub bullseye: bool,
    pub dead: bool,
}

impl Default for CadenceBar {
    fn default() -> Self {
        Self {
            height: Spring::pop(0.0),
            bullseye: false,
            dead: false,
        }
    }
}

pub struct Scene {
    pub layout: Layout,
    pub colors: Colors,
    pub fonts: Fonts,
    pub log_size: i32,
    pub motion: bool,
    pub transition: Instant,
    pub frame_time: Instant,
    pub landing: Option<Jump>,
    pub notice: bool,
    pub drag: Option<(Divider, i32)>,
    pub hovered_divider: Option<Divider>,
    pub divider_hover: [Spring; 3],
    pub rollers: HashMap<Id, Roller>,
    pub buttons: HashMap<Id, ButtonAnim>,
    pub theme_thumb: Spring,
    pub charging: Spring,
    pub charge_started: Option<Instant>,
    pub daemon_check: Spring,
    pub phase_tone: PhaseTone,
    pub phase_prev_colors: (u32, u32, u32, u32),
    pub phase_target_colors: (u32, u32, u32, u32),
    pub phase_blend: Spring,
    pub phase_slide: Spring,
    pub phase_note_slide: Spring,
    pub phase_beacon_active: bool,
    pub top_sheen_active: bool,
    pub primary_live: bool,
    pub primary_slide: Spring,
    pub primary_prev_text: String,
    pub conn_state: ConnState,
    pub log_count: usize,
    pub countdown_ratio: Option<f32>,
    pub countdown_spring: Spring,
    pub hit_gauge: Spring,
    pub land_gauge: Spring,
    pub score_flash: Spring,
    pub score_flash_strong: bool,
    pub jumps_flash: Spring,
    pub copy_flash: Spring,
    pub combo_open: Spring,
    pub notice_anim: Spring,
    pub backend_fade: Spring,
    pub kernel_fade: Spring,
    pub log_items: VecDeque<(u64, Instant, LogTone)>,
    pub fast_resize: bool,
    pub font_scale: f32,
    pub combo_streak: u32,
    pub combo_badge: Spring,
    pub stage_spot: Spring2D,
    pub footer_telemetry: String,
    pub conn_pulse_active: bool,
    pub stage_alert: bool,
    pub card_hover: [Spring; 4],
    pub hovered_card: Option<usize>,
    pub hovered_metric_row: Option<usize>,
    pub metric_row_flash: [Spring; 4],
    pub cadence_bars: [CadenceBar; CADENCE_HISTORY_CAP],
    pub cadence_len: usize,
    pub cadence_seq: u64,
    pub last_sample: JumpSample,
    pub sparkline_flash: Spring,
    pub combo_sheen: Spring,
    pub phase_pill_w: Spring,
    pub phase_prev_text: String,
    pub ledger_scroll: Spring,
    pub ledger_sb_alpha: Spring,
    pub ledger_sb_hover: Spring,
    pub ledger_sb_dragging: bool,
    pub tile_specs: TileSpecs,
    pub target_spec_tile: i32,
    pub target_size_spring: Spring,
}
thread_local! {pub static SCENE:RefCell<Option<Scene>>=const{RefCell::new(None)};}
pub const ENTRY_DURATION: Duration = Duration::from_millis(540);
pub const LOG_ENTRY_DURATION: Duration = Duration::from_millis(300);
fn animation_frame(
    motion: bool,
    now: Instant,
    transition: Instant,
    landing: Option<Jump>,
) -> (f32, Pose) {
    if !motion {
        return (1., landing.map_or_else(Pose::default, Jump::rest));
    }
    let entry = (now.saturating_duration_since(transition).as_secs_f32()
        / ENTRY_DURATION.as_secs_f32())
    .min(1.);
    (
        entry,
        landing.map_or_else(Pose::default, |jump| jump.pose(now)),
    )
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BlockStyle {
    SteppedPlinth,
    TieredMonument,
    MachinedDrum,
    InlaidCourtyard,
    MilestonePillar,
}

fn block_style(k: i32) -> BlockStyle {
    if k <= 0 {
        return BlockStyle::SteppedPlinth;
    }
    if k % 5 == 0 {
        return BlockStyle::MilestonePillar;
    }
    let h = (((k as u32).wrapping_add(1)).wrapping_mul(0x9e37_79b1) >> 29) & 3;
    match h {
        0 => BlockStyle::SteppedPlinth,
        1 => BlockStyle::TieredMonument,
        2 => BlockStyle::MachinedDrum,
        _ => BlockStyle::InlaidCourtyard,
    }
}

fn block_width_scale(k: i32) -> f32 {
    if k <= 0 {
        return 0.98;
    }
    match block_style(k) {
        BlockStyle::MilestonePillar => 1.02,
        BlockStyle::MachinedDrum => 0.94,
        BlockStyle::TieredMonument => 1.04,
        BlockStyle::InlaidCourtyard => 0.96,
        BlockStyle::SteppedPlinth => {
            let h = ((k as u32).wrapping_mul(0x045d_9f3b) & 7) as f32;
            (0.92 + h * 0.015).clamp(0.90, 1.06)
        }
    }
}

fn charge_kinetics(motion: bool, charge_t: f32, hold_s: f32, phase_s: f32) -> (f32, f32, f32, f32) {
    if !motion || charge_t <= 0.01 {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let pulse = breath_wave(phase_s, 1.25);
    let coil = charge_coil(hold_s);
    let crouch = charge_t * (0.17 * coil + 0.02 * pulse * coil);
    let lean = charge_t * coil * 0.11;
    let tile_comp_norm = charge_t * coil;
    (pulse, crouch, lean, tile_comp_norm)
}

fn metric_row_bg_tint(s: &Scene, row_idx: usize) -> u32 {
    if row_idx >= 4 {
        return s.colors.panel;
    }
    let c = s.colors;
    let is_dark = is_dark_colors(c);
    let hov = if s.hovered_metric_row == Some(row_idx) {
        1.0_f32
    } else {
        0.0
    };
    let flash = if s.motion {
        s.metric_row_flash[row_idx].value.clamp(0.0, 1.0)
    } else {
        0.0
    };
    if hov <= 0.0 && flash <= 0.02 {
        return c.panel;
    }
    let mut bg = c.panel;
    if hov > 0.0 {
        bg = lerp_color(bg, c.chip, if is_dark { 0.42 } else { 0.46 } * hov);
    }
    if flash > 0.02 {
        bg = lerp_color(
            bg,
            accent_amber(c),
            (if is_dark { 0.14 } else { 0.065 }) * flash,
        );
    }
    bg
}

impl Scene {
    pub fn bg(&self, id: Option<Id>) -> u32 {
        match id {
            Some(Id::Shortcuts) => self.colors.paper,
            Some(Id::Theme) => self.colors.header,
            Some(Id::Phase | Id::Notice) => AMBER,
            _ => self.colors.panel,
        }
    }
    pub fn current_phase_colors(&self) -> (u32, u32, u32, u32) {
        let t = self.phase_blend.value.clamp(0.0, 1.0);
        let (b0, r0, l0, t0) = self.phase_prev_colors;
        let (b1, r1, l1, t1) = self.phase_target_colors;
        (
            lerp_color(b0, b1, t),
            lerp_color(r0, r1, t),
            lerp_color(l0, l1, t),
            lerp_color(t0, t1, t),
        )
    }
    fn resolve_tile_geometry(&self, k: i32, target_tile: i32) -> (BlockStyle, BlockShape, f32) {
        if let Some(spec) = self.tile_specs.get(k) {
            let style = match spec.shape {
                BlockShape::Round => BlockStyle::MachinedDrum,
                BlockShape::Square => {
                    if k > 0 && k % 5 == 0 {
                        BlockStyle::MilestonePillar
                    } else if (k & 1) == 0 {
                        BlockStyle::SteppedPlinth
                    } else {
                        BlockStyle::InlaidCourtyard
                    }
                }
            };
            let rel = if k == target_tile
                && k == self.target_spec_tile
                && self.motion
                && self.target_size_spring.value.is_finite()
            {
                self.target_size_spring
                    .value
                    .clamp(MIN_BLOCK_REL_SIZE, MAX_BLOCK_REL_SIZE)
            } else {
                spec.rel_size
            };
            (style, spec.shape, rel)
        } else {
            let style = block_style(k);
            let shape = if style == BlockStyle::MachinedDrum {
                BlockShape::Round
            } else {
                BlockShape::Square
            };
            (style, shape, block_width_scale(k))
        }
    }
    pub fn theme_segment_center(&self, dark_segment: bool) -> POINT {
        let r = self.layout.bounds(Id::Theme);
        let pad = self.layout.px(3);
        let inner_w = (r.right - r.left) - 2 * pad;
        let cx = if dark_segment {
            r.left + pad + 3 * inner_w / 4
        } else {
            r.left + pad + inner_w / 4
        };
        POINT {
            x: cx,
            y: (r.top + r.bottom) / 2,
        }
    }
    fn stage_frame(&self) -> (f32, f32, Pose) {
        let (t, pose) = animation_frame(self.motion, self.frame_time, self.transition, self.landing);
        let entry_s = t * ENTRY_DURATION.as_secs_f32();
        let amount = if self.motion { spring_curve(entry_s, 0.36, 0.80) } else { 1.0 };
        (entry_s, amount, pose)
    }
    unsafe fn draw(&self, dc: HDC, dirty: RECT) {
        let l = self.layout;
        let board = l.diagram_pixels();
        let (entry_s, amount, pose) = self.stage_frame();
        if dirty.left >= board.left
            && dirty.top >= board.top
            && dirty.right <= board.right
            && dirty.bottom <= board.bottom
        {
            fill(dc, dirty, self.colors.panel);
        } else {
            self.draw_panels(dc, dirty, entry_s);
        }
        if IntersectRect(&mut RECT::default(), &board, &dirty) != 0 {
            self.draw_diagram_aa(dc, amount, pose, false);
        }
    }
    unsafe fn draw_panels(&self, dc: HDC, dirty: RECT, entry_s: f32) {
        let l = self.layout;
        let c = self.colors;
        let f = &self.fonts;
        let is_dark = is_dark_colors(c);
        let amber = accent_amber(c);
        let sage = accent_sage(c);
        let alert_col = accent_alert(c);
        let hits = |r: RECT| IntersectRect(&mut RECT::default(), &r, &dirty) != 0;
        let box_at = |x, y, w, h, color| fill(dc, rect(l.px(x), l.px(y), l.px(w), l.px(h)), color);
        let text = |x, y, w, h, font, color, s: &str| {
            let r = rect(l.px(x), l.px(y), l.px(w), l.px(h));
            if hits(r) {
                label(dc, r, font, color, s, DT_LEFT);
            }
        };
        let draw_eyebrow = |x: i32, y: i32, w: i32, h: i32, s: &str| {
            let r = rect(l.px(x), l.px(y), l.px(w), l.px(h));
            if !hits(r) {
                return;
            }
            if self.fast_resize {
                label(dc, r, f.latin, c.muted, s, DT_LEFT);
                return;
            }
            if let Some(rest) = s.strip_prefix("//") {
                let slash_col = lerp_color(c.muted, amber, if is_dark { 0.72 } else { 0.80 });
                let slash = [b'/' as u16, b'/' as u16, 0];
                let sz = text_size(dc, f.latin, &slash);
                let slash_w = sz.cx.min(r.right - r.left).max(1);
                label_wide(
                    dc,
                    rect(r.left, r.top, slash_w, r.bottom - r.top),
                    f.latin,
                    slash_col,
                    &slash,
                    DT_LEFT,
                );
                let rest_x = r.left + slash_w;
                if rest_x < r.right {
                    label(
                        dc,
                        rect(rest_x, r.top, r.right - rest_x, r.bottom - r.top),
                        f.latin,
                        c.muted,
                        rest,
                        DT_LEFT,
                    );
                }
            } else {
                label(dc, r, f.latin, c.muted, s, DT_LEFT);
            }
        };

        fill(dc, dirty, c.paper);
        let stripe_px = l.top_stripe_pixels();
        if hits(stripe_px) {
            box_at(0, 0, l.w, 3, c.header);
            let stripe_p = if self.motion {
                spring_curve(entry_s, 0.36, 0.88).clamp(0.0, 1.0)
            } else {
                1.0
            };
            let max_x = ((l.w as f32) * stripe_p).round() as i32;
            let segs = [0xe2a4bc_u32, 0xffb31f, 0xa2c7af];
            for (i, hex) in segs.into_iter().enumerate() {
                let sx = i as i32 * l.w / 3;
                let sw = (l.w / 3 + 1).min((max_x - sx).max(0));
                if sw > 0 {
                    box_at(sx, 0, sw, 3, rgb(hex));
                    // 1px luminous underside chromatic glow onto top edge of header bar.
                    fill(
                        dc,
                        rect(l.px(sx), l.px(3), l.px(sw), 1),
                        lerp_color(c.header, rgb(hex), if is_dark { 0.22 } else { 0.26 }),
                    );
                }
            }
            if self.motion
                && self.top_sheen_active
                && entry_s >= ENTRY_DURATION.as_secs_f32() - 1e-3
                && l.w > 24
            {
                let cycle = 2.8_f32;
                let phase = (self
                    .frame_time
                    .saturating_duration_since(self.transition)
                    .as_secs_f32()
                    % cycle)
                    / cycle;
                let center_u = -0.14 + phase * 1.28;
                let half_u = 0.095_f32;
                let sheen_tint = rgb(0xfffefa);
                const STEPS: i32 = 15;
                for s in 0..STEPS {
                    let u0 = center_u - half_u + (2.0 * half_u) * (s as f32 / STEPS as f32);
                    let u1 = center_u - half_u + (2.0 * half_u) * ((s + 1) as f32 / STEPS as f32);
                    let um = (u0 + u1) * 0.5;
                    if um <= 0.0 || um >= 1.0 {
                        continue;
                    }
                    let dist = ((um - center_u) / half_u).abs().clamp(0.0, 1.0);
                    let bell = (1.0 - dist * dist).powi(2);
                    let seg_idx = ((um * 3.0).floor() as usize).min(2);
                    let col = lerp_color(rgb(segs[seg_idx]), sheen_tint, 0.58 * bell);
                    let x0 = (u0.clamp(0.0, 1.0) * l.w as f32).floor() as i32;
                    let x1 = (u1.clamp(0.0, 1.0) * l.w as f32).ceil() as i32;
                    if x1 > x0 {
                        box_at(x0, 0, x1 - x0, 3, col);
                    }
                }
            }
        }
        if hits(l.pixels(rect(0, 3, l.w + 2, 134))) {
            box_at(0, 3, l.w, 50, c.header);
            // Re-apply subtle 1px chromatic underside glow below the 3-segment top stripe.
            let segs_glow = [0xe2a4bc_u32, 0xffb31f, 0xa2c7af];
            for (i, hex) in segs_glow.into_iter().enumerate() {
                let sx = i as i32 * l.w / 3;
                let sw = l.w / 3 + 1;
                fill(
                    dc,
                    rect(l.px(sx), l.px(3), l.px(sw), 1),
                    lerp_color(c.header, rgb(hex), if is_dark { 0.22 } else { 0.26 }),
                );
            }
            fill(dc, rect(0, l.px(52), l.px(l.w + 2), 1), c.rule);
            fill(
                dc,
                rect(0, l.px(52) + 1, l.px(l.w + 2), 1),
                if is_dark {
                    rgb(0x0c0b09)
                } else {
                    lerp_color(c.paper, rgb(0x6e6658), 0.06)
                },
            );

            // Precision chamfered J monogram with subtle shadow lip & top specular highlight.
            let mono_r = l.pixels(rect(24, 14, 26, 26));
            let mono_cut = l.px(5).max(3);
            let hdr_shadow = if is_dark {
                rgb(0x070605)
            } else {
                lerp_color(c.header, rgb(0x6e6658), 0.16)
            };
            fill(
                dc,
                rect(mono_r.left + 1, mono_r.bottom, (mono_r.right - mono_r.left - mono_cut).max(2), 1),
                hdr_shadow,
            );
            chamfered_polygon(
                dc,
                mono_r,
                mono_cut,
                AMBER,
                lerp_color(AMBER, rgb(0xb87300), 0.28),
            );
            fill(
                dc,
                rect(mono_r.left + 1, mono_r.top + 1, (mono_r.right - mono_r.left - 3).max(1), 1),
                lerp_color(AMBER, rgb(0xfffefa), 0.42),
            );
            label(dc, mono_r, f.latin, rgb(0x171714), "J", DT_CENTER);

            text(59, 11, 132, 33, f.latin, c.ink, "J U M P B O T");

            // Refined studio chamfered "运行控制" nav chip (calm surface, subtle amber rim & beacon).
            let pill_r = l.pixels(rect(192, 13, 98, 29));
            let pill_cut = l.px(6).max(3);
            let pill_w = (pill_r.right - pill_r.left).max(1);
            let pill_h = (pill_r.bottom - pill_r.top).max(1);
            fill(
                dc,
                rect(
                    pill_r.left + 1,
                    pill_r.bottom,
                    (pill_w - pill_cut).max(2),
                    1,
                ),
                hdr_shadow,
            );
            let pill_bg = c.chip;
            let pill_border = if self.primary_live {
                lerp_color(c.rule, amber, 0.72)
            } else {
                lerp_color(c.rule, c.muted, 0.35)
            };
            chamfered_polygon(dc, pill_r, pill_cut, pill_bg, pill_border);
            if pill_w > 4 && pill_h > 6 {
                fill(
                    dc,
                    rect(pill_r.left + 1, pill_r.top + 1, (pill_w - 3).max(1), 1),
                    lerp_color(pill_bg, rgb(0xfffefa), if is_dark { 0.14 } else { 0.75 }),
                );
            }
            // Active breathing beacon dot inside the calm "运行控制" chip.
            let bx = pill_r.left + l.px(11);
            let by = (pill_r.top + pill_r.bottom) / 2;
            let bd_r = l.px(2).max(2);
            SelectObject(dc, GetStockObject(DC_PEN));
            SelectObject(dc, GetStockObject(DC_BRUSH));
            if self.primary_live {
                let elapsed = self
                    .frame_time
                    .saturating_duration_since(self.transition)
                    .as_secs_f32();
                let pulse = if self.motion {
                    breath_wave(elapsed, 1.55)
                } else {
                    0.75
                };
                let ring_r = bd_r + l.px(2).max(1);
                let ring_col = lerp_color(pill_bg, amber, 0.28 + 0.36 * pulse);
                SelectObject(dc, GetStockObject(HOLLOW_BRUSH));
                SetDCPenColor(dc, ring_col);
                Ellipse(dc, bx - ring_r, by - ring_r, bx + ring_r + 1, by + ring_r + 1);
                SelectObject(dc, GetStockObject(DC_BRUSH));
                let dot_col = lerp_color(amber, rgb(0xfff6dc), 0.18 * pulse);
                SetDCPenColor(dc, dot_col);
                SetDCBrushColor(dc, dot_col);
                Ellipse(dc, bx - bd_r, by - bd_r, bx + bd_r + 1, by + bd_r + 1);
            } else {
                let rest_dot = lerp_color(pill_bg, c.muted, 0.65);
                SelectObject(dc, GetStockObject(HOLLOW_BRUSH));
                SetDCPenColor(dc, rest_dot);
                Ellipse(dc, bx - bd_r, by - bd_r, bx + bd_r + 1, by + bd_r + 1);
                SelectObject(dc, GetStockObject(DC_BRUSH));
            }
            let pill_tr = rect(
                pill_r.left + l.px(17),
                pill_r.top,
                (pill_w - l.px(21)).max(1),
                pill_h,
            );
            label(dc, pill_tr, f.strong, c.ink, "运行控制", DT_CENTER);

            draw_eyebrow(24, 60, 310, 24, "//  JUMP CONSOLE");
            text(22, 82, 430, 48, f.title, c.ink, "跳一跳控制台");

            // Two-tone editorial hero rule: full subtle base track + animated amber-anchored rule.
            let full_hero_w = (l.w - 48).max(0);
            if full_hero_w > 0 {
                let rule_y = l.px(132);
                fill(
                    dc,
                    rect(l.px(24), rule_y, l.px(full_hero_w), 1),
                    lerp_color(c.paper, c.rule, 0.72),
                );
                let hero_p = if self.motion {
                    spring_curve((entry_s - 0.04).max(0.0), 0.36, 0.88).clamp(0.0, 1.0)
                } else {
                    1.0
                };
                let rule_w = (full_hero_w as f32 * hero_p).round() as i32;
                if rule_w > 0 {
                    let accent_w = rule_w.min(68);
                    let rest_w = (rule_w - accent_w).max(0);
                    let bar_h = l.px(2).max(2);
                    fill(
                        dc,
                        rect(l.px(24), rule_y - bar_h + 1, l.px(accent_w), bar_h),
                        amber,
                    );
                    if rest_w > 0 {
                        let rest_col = lerp_color(c.rule, c.ink, if is_dark { 0.42 } else { 0.68 });
                        fill(
                            dc,
                            rect(l.px(24 + accent_w), rule_y, l.px(rest_w), 1),
                            rest_col,
                        );
                    }
                }
            }
        }
        let active_drag = self.drag.map(|(d, _)| d);
        for d in Divider::ALL {
            let band_px = l.pixels(l.band(d));
            if !hits(band_px) {
                continue;
            }
            let mut line = band_px;
            let stretch = l.stretch[d as usize];
            let center = l.px(l.position(d) + stretch);
            let hover_t = self.divider_hover[d as usize].value.clamp(0.0, 1.0);
            let active = active_drag == Some(d) || stretch != 0;
            let t = if active { 1.0 } else { hover_t };
            let thickness = if stretch != 0 { 2 } else { 1 };
            if d == Divider::Columns {
                line.left = center;
                line.right = center + thickness;
            } else {
                line.top = center;
                line.bottom = center + thickness;
            }
            let rest_line = lerp_color(c.paper, c.rule, if is_dark { 0.72 } else { 0.82 });
            fill(dc, line, lerp_color(rest_line, amber, t));
            if t > 0.02 {
                let half_len = (l.px(16) as f32 * (0.55 + 0.45 * t)).round() as i32;
                let pill_thick = l.px(3).max(2);
                let pill = if d == Divider::Columns {
                    let mid_y = (band_px.top + band_px.bottom) / 2;
                    RECT {
                        left: center - pill_thick / 2,
                        top: mid_y - half_len,
                        right: center + (pill_thick + 1) / 2 + 1,
                        bottom: mid_y + half_len,
                    }
                } else {
                    let mid_x = (band_px.left + band_px.right) / 2;
                    RECT {
                        left: mid_x - half_len,
                        top: center - pill_thick / 2,
                        right: mid_x + half_len,
                        bottom: center + (pill_thick + 1) / 2 + 1,
                    }
                };
                fill(dc, pill, lerp_color(c.muted, amber, t));
            }
        }
        let right_width = l.w - l.right() - 24;
        // True layered obsidian / warm-stone ambient drop shadows & 1px top specular highlights.
        let card_shadow_near = if is_dark {
            rgb(0x0a0908)
        } else {
            lerp_color(c.paper, rgb(0x6e6658), 0.16)
        };
        let card_shadow_far = if is_dark {
            lerp_color(c.paper, rgb(0x060505), 0.65)
        } else {
            lerp_color(c.paper, rgb(0x6e6658), 0.07)
        };
        let card_inner_spec = if is_dark {
            lerp_color(c.panel, rgb(0xfffefa), 0.075)
        } else {
            rgb(0xffffff)
        };
        let card_inner_shade = if is_dark {
            lerp_color(c.panel, rgb(0x0c0b09), 0.24)
        } else {
            lerp_color(c.panel, c.rule, 0.14)
        };
        let card_top_base = if is_dark {
            lerp_color(c.rule, rgb(0xfffefa), 0.07)
        } else {
            lerp_color(c.rule, rgb(0xffffff), 0.16)
        };
        let card_edge_base = lerp_color(c.panel, c.rule, if is_dark { 0.80 } else { 0.88 });

        let col_hover = if active_drag == Some(Divider::Columns) {
            1.0
        } else {
            self.divider_hover[Divider::Columns as usize]
                .value
                .clamp(0.0, 1.0)
        };
        let lrow_hover = if active_drag == Some(Divider::LeftRow) {
            1.0
        } else {
            self.divider_hover[Divider::LeftRow as usize]
                .value
                .clamp(0.0, 1.0)
        };
        let rrow_hover = if active_drag == Some(Divider::RightRow) {
            1.0
        } else {
            self.divider_hover[Divider::RightRow as usize]
                .value
                .clamp(0.0, 1.0)
        };
        for (idx, (en, cn)) in [
            ("//  RUN STATUS", "当前状态"),
            ("//  LIVE METRICS", "本轮读数"),
            ("//  CONTROLS", "运行设置"),
            ("//  ACTIVITY", "运行日志"),
        ]
        .into_iter()
        .enumerate()
        {
            let card_log = l.card_logical_rect(idx);
            let (x, y, w) = (
                card_log.left,
                card_log.top,
                card_log.right - card_log.left,
            );
            let card_px = l.pixels(card_log);
            let mut with_shadow = card_px;
            with_shadow.bottom += 3;
            let mut visible = RECT::default();
            if IntersectRect(&mut visible, &with_shadow, &dirty) == 0 {
                continue;
            }
            let chov = if self.motion {
                self.card_hover[idx].value.clamp(0.0, 1.0)
            } else if self.hovered_card == Some(idx) {
                1.0
            } else {
                0.0
            };
            let cw = (card_px.right - card_px.left).max(1);
            let ch = (card_px.bottom - card_px.top).max(1);
            if visible.top < card_px.bottom {
                visible.bottom = visible.bottom.min(card_px.bottom);
                fill(dc, visible, c.panel);
            }
            fill_card_softbox_apron(dc, card_px, dirty, l, c, idx == 3);
            let hov_top = lerp_color(
                lerp_color(card_top_base, rgb(0xfffefa), if is_dark { 0.10 } else { 0.25 }),
                amber,
                if is_dark { 0.30 } else { 0.24 },
            );
            let hov_edge = lerp_color(
                card_edge_base,
                if is_dark { rgb(0x61594b) } else { rgb(0xb8ad98) },
                0.55,
            );
            let top_with_hov = lerp_color(card_top_base, hov_top, chov);
            let edge_with_hov = lerp_color(card_edge_base, hov_edge, chov);
            let top_col = match idx {
                2 => lerp_color(top_with_hov, amber, 0.40 * lrow_hover),
                3 => lerp_color(top_with_hov, amber, 0.40 * rrow_hover),
                _ => top_with_hov,
            };
            let bot_col = match idx {
                0 => lerp_color(edge_with_hov, amber, 0.40 * lrow_hover),
                1 => lerp_color(edge_with_hov, amber, 0.40 * rrow_hover),
                _ => edge_with_hov,
            };
            let left_col = if idx == 1 || idx == 3 {
                lerp_color(edge_with_hov, amber, 0.40 * col_hover)
            } else {
                edge_with_hov
            };
            let right_col = if idx == 0 || idx == 2 {
                lerp_color(edge_with_hov, amber, 0.40 * col_hover)
            } else {
                edge_with_hov
            };
            // Crisp 1px outer frame.
            fill(dc, rect(card_px.left, card_px.top, cw, 1), top_col);
            fill(dc, rect(card_px.left, card_px.bottom - 1, cw, 1), bot_col);
            fill(
                dc,
                rect(card_px.left, card_px.top + 1, 1, (ch - 2).max(1)),
                left_col,
            );
            fill(
                dc,
                rect(card_px.right - 1, card_px.top + 1, 1, (ch - 2).max(1)),
                right_col,
            );
            // 1px top inner specular highlight (brightens subtly on hover) & subtle bottom grounding edge.
            if cw > 4 && ch > 4 {
                let spec_col = lerp_color(
                    card_inner_spec,
                    rgb(0xfffefa),
                    (if is_dark { 0.08 } else { 0.30 }) * chov,
                );
                fill(
                    dc,
                    rect(card_px.left + 1, card_px.top + 1, cw - 2, 1),
                    spec_col,
                );
                fill(
                    dc,
                    rect(card_px.left + 1, card_px.bottom - 2, cw - 2, 1),
                    card_inner_shade,
                );
            }
            // Soft 2px ambient drop shadow beneath every card (deepens subtly on hover lift).
            if cw > 3 {
                let sh_near = if is_dark {
                    lerp_color(card_shadow_near, rgb(0x050404), 0.35 * chov)
                } else {
                    lerp_color(card_shadow_near, rgb(0x524b3f), 0.14 * chov)
                };
                let sh_far = if is_dark {
                    lerp_color(card_shadow_far, rgb(0x050404), 0.35 * chov)
                } else {
                    lerp_color(card_shadow_far, rgb(0x524b3f), 0.10 * chov)
                };
                fill(dc, rect(card_px.left + 1, card_px.bottom, cw - 2, 1), sh_near);
                fill(
                    dc,
                    rect(card_px.left + 2, card_px.bottom + 1, (cw - 4).max(1), 1),
                    sh_far,
                );
            }

            if idx == 3 {
                let act = l.activity_layout();
                let act_p = if self.motion {
                    spring_curve((entry_s - 0.135).max(0.0), 0.34, 0.86).clamp(0.0, 1.0)
                } else {
                    1.0
                };
                // Restrained 48x2px top accent bar unifying ACTIVITY with cards 0..2 without competing.
                let act_bar_w = (48.0 * act_p).round() as i32;
                if act_bar_w > 0 {
                    let act_bar_h = l.px(2).max(2);
                    fill(
                        dc,
                        rect(card_px.left, card_px.top, l.px(act_bar_w), act_bar_h),
                        lerp_color(c.rule, c.ink, if is_dark { 0.62 } else { 0.72 }),
                    );
                }
                let title_px = l.pixels_logical(act.title);
                if hits(title_px) {
                    label(dc, title_px, f.strong, c.ink, cn, DT_LEFT);
                }
                let sub_px = l.pixels_logical(act.subtitle);
                if hits(sub_px) {
                    let act_label = if self.log_count > 0 && act.subtitle.w >= 96 {
                        format!("// ACTIVITY · {}", self.log_count)
                    } else {
                        "// ACTIVITY".to_owned()
                    };
                    if self.fast_resize {
                        label(dc, sub_px, f.small, c.muted, &act_label, DT_LEFT);
                    } else {
                        let slash_col =
                            lerp_color(c.muted, amber, if is_dark { 0.72 } else { 0.80 });
                        let slash = [b'/' as u16, b'/' as u16, 0];
                        let sz = text_size(dc, f.small, &slash);
                        let slash_w = sz.cx.min(sub_px.right - sub_px.left).max(1);
                        label_wide(
                            dc,
                            rect(sub_px.left, sub_px.top, slash_w, sub_px.bottom - sub_px.top),
                            f.small,
                            slash_col,
                            &slash,
                            DT_LEFT,
                        );
                        let rest_x = sub_px.left + slash_w;
                        if rest_x < sub_px.right {
                            label(
                                dc,
                                rect(
                                    rest_x,
                                    sub_px.top,
                                    sub_px.right - rest_x,
                                    sub_px.bottom - sub_px.top,
                                ),
                                f.small,
                                c.muted,
                                &act_label[2..],
                                DT_LEFT,
                            );
                        }
                    }
                }
                let rw = ((w - 36).max(0) as f32 * act_p).round() as i32;
                if rw > 0 {
                    fill(
                        dc,
                        rect(l.px(x + 18), l.px(act.rule_y), l.px(rw), 1),
                        c.rule,
                    );
                }
                continue;
            }
            let bar_amount = if self.motion {
                spring_curve((entry_s - idx as f32 * 0.045).max(0.0), 0.34, 0.84).clamp(0.0, 1.0)
            } else {
                1.0
            };
            let bar_w = (68. * bar_amount).round() as i32;
            if bar_w > 0 {
                let bar_h = l.px(3).max(3);
                fill(dc, rect(card_px.left, card_px.top, l.px(bar_w), bar_h), c.ink);
                if idx == 0
                    && bar_w >= 14
                    && (self.stage_alert
                        || self.phase_tone != PhaseTone::Idle
                        || self.charging.value > 0.02
                        || self.combo_streak >= 2)
                {
                    let tip_col = if self.stage_alert { alert_col } else { amber };
                    let tip_w = 12.min(bar_w / 2);
                    fill(
                        dc,
                        rect(
                            card_px.left + l.px(bar_w - tip_w),
                            card_px.top,
                            l.px(tip_w),
                            bar_h,
                        ),
                        tip_col,
                    );
                }
            }
            draw_eyebrow(x + 18, y + 8, w - 36, 19, en);
            text(x + 16, y + 26, w - 34, 30, f.section, c.ink, cn);
            match idx {
                0 => {
                    let st = l.status_layout();
                    fill(
                        dc,
                        rect(
                            l.px(st.diagram.x),
                            l.px(st.footer_rule_y),
                            l.px(st.diagram.w),
                            1,
                        ),
                        c.rule,
                    );
                    // Crisp live connection indicator dot centered in status_layout().conn_dot.
                    let dot_r_px = l.pixels_logical(st.conn_dot);
                    let cx = (dot_r_px.left + dot_r_px.right) / 2;
                    let cy = (dot_r_px.top + dot_r_px.bottom) / 2;
                    let r_dot = l.px(3).max(2);
                    let r_halo = (r_dot + l.px(2).max(1)).min(l.px(5).max(r_dot + 1));
                    let elapsed = self
                        .frame_time
                        .saturating_duration_since(self.transition)
                        .as_secs_f32();
                    SelectObject(dc, GetStockObject(DC_PEN));
                    SelectObject(dc, GetStockObject(DC_BRUSH));
                    match self.conn_state {
                        ConnState::Connected => {
                            let pulse = if self.motion && self.conn_pulse_active {
                                breath_wave(elapsed, 2.1)
                            } else {
                                0.5
                            };
                            let halo = lerp_color(c.panel, sage, 0.18 + 0.24 * pulse);
                            SetDCPenColor(dc, halo);
                            SetDCBrushColor(dc, halo);
                            Ellipse(
                                dc,
                                cx - r_halo,
                                cy - r_halo,
                                cx + r_halo + 1,
                                cy + r_halo + 1,
                            );
                            SetDCPenColor(dc, sage);
                            SetDCBrushColor(dc, sage);
                            Ellipse(dc, cx - r_dot, cy - r_dot, cx + r_dot + 1, cy + r_dot + 1);
                        }
                        ConnState::Waiting => {
                            let pulse = if self.motion && self.conn_pulse_active {
                                breath_wave(elapsed, 1.5)
                            } else {
                                0.65
                            };
                            let ring_col = lerp_color(c.panel, amber, 0.22 + 0.46 * pulse);
                            SelectObject(dc, GetStockObject(HOLLOW_BRUSH));
                            SetDCPenColor(dc, ring_col);
                            Ellipse(
                                dc,
                                cx - r_halo,
                                cy - r_halo,
                                cx + r_halo + 1,
                                cy + r_halo + 1,
                            );
                            SelectObject(dc, GetStockObject(DC_BRUSH));
                            SetDCPenColor(dc, amber);
                            SetDCBrushColor(dc, amber);
                            Ellipse(dc, cx - r_dot, cy - r_dot, cx + r_dot + 1, cy + r_dot + 1);
                        }
                        ConnState::Disconnected => {
                            SetDCPenColor(dc, lerp_color(c.rule, c.muted, 0.42));
                            SelectObject(dc, GetStockObject(HOLLOW_BRUSH));
                            Ellipse(dc, cx - r_dot, cy - r_dot, cx + r_dot + 1, cy + r_dot + 1);
                            SelectObject(dc, GetStockObject(DC_BRUSH));
                        }
                    }
                    if st.show_telemetry && !self.footer_telemetry.is_empty() {
                        let tel_r = l.pixels_logical(st.telemetry);
                        if hits(tel_r) {
                            with_wide_scratch(&self.footer_telemetry, |wtext| {
                                let sz = text_size(dc, f.small, wtext);
                                let pad_r = l.px(2);
                                let max_w = (tel_r.right - tel_r.left - pad_r).max(8);
                                let dot_r = l.px(2).max(1);
                                let dot_gap = l.px(6).max(4);
                                if sz.cx + dot_gap + dot_r * 2 <= max_w {
                                    let d_cx = tel_r.right - pad_r - sz.cx - dot_gap;
                                    let d_cy = (tel_r.top + tel_r.bottom) / 2;
                                    let dot_col = if self.stage_alert { alert_col } else { amber };
                                    SetDCPenColor(dc, dot_col);
                                    SetDCBrushColor(dc, dot_col);
                                    Ellipse(
                                        dc,
                                        d_cx - dot_r,
                                        d_cy - dot_r,
                                        d_cx + dot_r + 1,
                                        d_cy + dot_r + 1,
                                    );
                                }
                                let tr = RECT {
                                    left: tel_r.left,
                                    top: tel_r.top,
                                    right: (tel_r.right - pad_r).max(tel_r.left + 1),
                                    bottom: tel_r.bottom,
                                };
                                label_wide(dc, tr, f.small, c.muted, wtext, DT_RIGHT);
                            });
                        }
                    }
                }
                1 => {
                    let ml = l.metrics_layout();
                    let cap_px = l.pixels_logical(ml.score_caption);
                    if hits(cap_px) {
                        label(dc, cap_px, f.small, c.muted, "当前分数", DT_LEFT);
                    }
                    // Recent Jump Cadence Sparkline occupying the right half of the hero score stage.
                    if ml.sparkline.w >= 48 {
                        let sp_px = l.pixels_logical(ml.sparkline);
                        if hits(sp_px) {
                            let sp_w = (sp_px.right - sp_px.left).max(1);
                            let sp_h = (sp_px.bottom - sp_px.top).max(1);
                            let hdr_h = l.px(16).min(sp_h / 2).max(12);
                            let sflash = if self.motion {
                                self.sparkline_flash.value.clamp(0.0, 1.0)
                            } else {
                                0.0
                            };
                            // Header row: "节奏" eyebrow + right-aligned delta/streak/hold mini-tag.
                            let lbl_w = l.px(32).min(sp_w / 2);
                            label(
                                dc,
                                rect(sp_px.left, sp_px.top, lbl_w, hdr_h),
                                f.small,
                                c.muted,
                                "节奏",
                                DT_LEFT,
                            );
                            let JumpSample { score_delta, hold_ms, .. } = self.last_sample;
                            let (tag_text, tag_col) = if score_delta > 0 && self.combo_streak >= 2 {
                                (
                                    format!("+{score_delta} · ×{}", self.combo_streak),
                                    lerp_color(amber, rgb(0xfff6dc), 0.30 * sflash),
                                )
                            } else if score_delta > 0 {
                                let text = if hold_ms > 0.0 && sp_w >= l.px(130) {
                                    format!("+{score_delta} · {hold_ms:.0}ms")
                                } else {
                                    format!("+{score_delta}")
                                };
                                (text, lerp_color(amber, rgb(0xfff6dc), 0.25 * sflash))
                            } else if hold_ms > 0.0 {
                                (format!("{hold_ms:.0} ms"), c.muted)
                            } else {
                                ("等待首跳".to_owned(), lerp_color(c.panel, c.muted, 0.72))
                            };
                            if sp_w > lbl_w + 8 {
                                label(
                                    dc,
                                    rect(sp_px.left + lbl_w, sp_px.top, sp_w - lbl_w, hdr_h),
                                    f.small,
                                    tag_col,
                                    &tag_text,
                                    DT_RIGHT,
                                );
                            }
                            // Recessed sparkline well with 12 right-aligned spring-popping cadence bars.
                            let well_top = sp_px.top + hdr_h + l.px(5).max(3);
                            let well_h = (sp_px.bottom - well_top).max(8);
                            let well_r = rect(sp_px.left, well_top, sp_w, well_h);
                            let well_bg = if is_dark {
                                lerp_color(c.panel, c.track, 0.72)
                            } else {
                                lerp_color(c.panel, c.paper, 0.62)
                            };
                            let well_border = lerp_color(c.panel, c.rule, if is_dark { 0.72 } else { 0.80 });
                            fill(dc, well_r, well_bg);
                            fill(dc, rect(well_r.left, well_r.top, sp_w, 1), well_border);
                            fill(dc, rect(well_r.left, well_r.bottom - 1, sp_w, 1), well_border);
                            fill(
                                dc,
                                rect(well_r.left, well_r.top + 1, 1, (well_h - 2).max(1)),
                                well_border,
                            );
                            fill(
                                dc,
                                rect(well_r.right - 1, well_r.top + 1, 1, (well_h - 2).max(1)),
                                well_border,
                            );
                            let pad_x = l.px(6).max(4);
                            let pad_y = l.px(5).max(3);
                            let inner_w = (sp_w - 2 * pad_x).max(12);
                            let inner_h = (well_h - 2 * pad_y).max(4);
                            let base_y = well_r.bottom - pad_y;
                            // Whisper-subtle 50% mid-reference hairline inside sparkline well.
                            if inner_h >= 14 {
                                let mid_y = well_r.top + pad_y + inner_h / 2;
                                fill(
                                    dc,
                                    rect(well_r.left + pad_x, mid_y, inner_w, 1),
                                    lerp_color(well_bg, c.rule, 0.35),
                                );
                            }
                            let n_slots = CADENCE_HISTORY_CAP;
                            let gap = l.px(3).max(2);
                            let bar_w =
                                ((inner_w - gap * (n_slots as i32 - 1)) / n_slots as i32).max(2);
                            let total_bars_w =
                                bar_w * n_slots as i32 + gap * (n_slots as i32 - 1);
                            let start_x = well_r.left + pad_x + (inner_w - total_bars_w) / 2;
                            let count = self.cadence_len.min(n_slots);
                            let offset = n_slots - count;
                            let pip_h = l.px(2).max(2);
                            let pip_col = lerp_color(well_bg, c.rule, if is_dark { 0.72 } else { 0.85 });
                            for slot in 0..n_slots {
                                let bx = start_x + slot as i32 * (bar_w + gap);
                                if slot < offset {
                                    fill(
                                        dc,
                                        rect(bx, base_y - pip_h - l.px(2), bar_w, pip_h),
                                        pip_col,
                                    );
                                } else {
                                    let idx_bar = slot - offset;
                                    let bar = self.cadence_bars[idx_bar];
                                    let hv = if self.motion && bar.height.value.is_finite() {
                                        bar.height.value.clamp(0.0, 1.16)
                                    } else {
                                        bar.height.target.clamp(0.0, 1.0)
                                    };
                                    let bh = ((inner_h as f32) * hv)
                                        .round()
                                        .clamp(pip_h as f32, inner_h as f32)
                                        as i32;
                                    let recency = (idx_bar as f32 + 1.0) / (count.max(1) as f32);
                                    let is_latest = idx_bar + 1 == count;
                                    let mut bar_col = if bar.dead {
                                        alert_col
                                    } else if bar.bullseye {
                                        AMBER
                                    } else {
                                        lerp_color(
                                            lerp_color(c.rule, c.muted, 0.72),
                                            amber,
                                            0.18 + 0.42 * recency,
                                        )
                                    };
                                    if is_latest && sflash > 0.02 {
                                        bar_col = lerp_color(bar_col, rgb(0xfff6dc), 0.34 * sflash);
                                    }
                                    let by = base_y - bh;
                                    fill(dc, rect(bx, by, bar_w, bh), bar_col);
                                    if bh >= 3 {
                                        let cap_col = lerp_color(
                                            bar_col,
                                            rgb(0xfffefa),
                                            if bar.bullseye {
                                                0.55
                                            } else if is_dark {
                                                0.24
                                            } else {
                                                0.32
                                            },
                                        );
                                        fill(dc, rect(bx, by, bar_w, 1), cap_col);
                                    }
                                }
                            }
                        }
                    }

                    let full_rule_w = l.px((right_width - 36).max(4));
                    let row_left = l.px(l.right() + 18);
                    let row_label_w = l.px(ml.row_label_w);
                    for (i, s_lbl) in [
                        (0usize, "跳跃次数"),
                        (1, "中心命中"),
                        (2, "落地率"),
                        (3, "有效运行"),
                    ] {
                        let ry = l.px(ml.rows_top + i as i32 * ml.row_step);
                        let rule_r = rect(row_left, ry, full_rule_w, 1);
                        if hits(rule_r) {
                            fill(dc, rule_r, c.rule);
                        }
                        let row_bg_r = l.metric_row_pixels(i);
                        let row_tint = metric_row_bg_tint(self, i);
                        if row_tint != c.panel && hits(row_bg_r) {
                            fill(dc, row_bg_r, row_tint);
                            let pip_h = (row_bg_r.bottom - row_bg_r.top - l.px(8)).max(4);
                            let pip_y = row_bg_r.top + (row_bg_r.bottom - row_bg_r.top - pip_h) / 2;
                            let rf = if self.motion {
                                self.metric_row_flash[i].value.clamp(0.0, 1.0)
                            } else {
                                0.0
                            };
                            let pip_alpha =
                                (if self.hovered_metric_row == Some(i) { 0.55 } else { 0.0_f32 })
                                    .max(0.85 * rf);
                            if pip_alpha > 0.06 {
                                fill(
                                    dc,
                                    rect(row_bg_r.left, pip_y, l.px(2).max(2), pip_h),
                                    lerp_color(row_tint, amber, pip_alpha),
                                );
                            }
                        }
                        let row_r = rect(
                            row_left,
                            l.px(ml.rows_top + i as i32 * ml.row_step + 3),
                            row_label_w,
                            l.px((ml.row_step - 5).max(16)),
                        );
                        if hits(row_r) {
                            let lbl_col = if self.hovered_metric_row == Some(i) {
                                lerp_color(c.muted, c.ink, 0.45)
                            } else {
                                c.muted
                            };
                            label(dc, row_r, f.small, lbl_col, s_lbl, DT_LEFT);
                        }
                    }
                    // Precision recessed 3-4px micro-progress gauges with 25/50/75% notches,
                    // 6-stop tonal horizontal gradient, luminous tip cap & soft trailing glow.
                    let draw_gauge = |row_idx: i32, val: f32, bar_col: u32, start_col: u32| {
                        let val = val.clamp(0.0, 1.0);
                        let ry = l.px(ml.rows_top + row_idx * ml.row_step);
                        let gh = l.px(4).clamp(3, 5);
                        let top_y = ry - gh / 2;
                        let track_r = rect(row_left, top_y, full_rule_w, gh);
                        if !hits(track_r) {
                            return;
                        }
                        if val <= 0.004 {
                            // Subtle 25/50/75% micro-notches on resting rule.
                            let notch_col = lerp_color(c.rule, c.muted, 0.32);
                            for q in 1..=3 {
                                let nx = row_left + full_rule_w * q / 4;
                                fill(dc, rect(nx, ry - 1, 1, 3), notch_col);
                            }
                            return;
                        }
                        let track_bg = if is_dark {
                            c.track
                        } else {
                            lerp_color(c.panel, c.track, 0.90)
                        };
                        fill(dc, track_r, track_bg);
                        fill(
                            dc,
                            rect(row_left, top_y, full_rule_w, 1),
                            lerp_color(track_bg, c.rule, if is_dark { 0.48 } else { 0.56 }),
                        );
                        let gw = ((full_rule_w as f32) * val)
                            .round()
                            .clamp(3.0, full_rule_w as f32) as i32;
                        // 6-stop tonal horizontal gradient across the active gauge fill.
                        const STOPS: i32 = 6;
                        let end_hi = lerp_color(
                            bar_col,
                            rgb(0xfff4d0),
                            if is_dark { 0.28 } else { 0.22 },
                        );
                        for st_i in 0..STOPS {
                            let sx0 = row_left + gw * st_i / STOPS;
                            let sx1 = row_left + gw * (st_i + 1) / STOPS;
                            if sx1 > sx0 {
                                let t = (st_i as f32 + 0.5) / STOPS as f32;
                                let seg_col = if t < 0.65 {
                                    lerp_color(start_col, bar_col, t / 0.65)
                                } else {
                                    lerp_color(bar_col, end_hi, (t - 0.65) / 0.35)
                                };
                                fill(dc, rect(sx0, top_y, sx1 - sx0, gh), seg_col);
                                let top_hi = lerp_color(
                                    seg_col,
                                    rgb(0xfffefa),
                                    if is_dark { 0.26 } else { 0.22 },
                                );
                                fill(dc, rect(sx0, top_y, sx1 - sx0, 1), top_hi);
                            }
                        }
                        // Subtle trailing luminous glow + bright leading tip cap.
                        let glow_w = l.px(8).max(4).min(gw);
                        if glow_w > 3 {
                            fill(
                                dc,
                                rect(row_left + gw - glow_w, top_y, glow_w, gh),
                                lerp_color(bar_col, rgb(0xfff6dc), if is_dark { 0.32 } else { 0.24 }),
                            );
                        }
                        let cap_w = l.px(3).max(2).min(gw);
                        let cap_col = lerp_color(
                            bar_col,
                            rgb(0xfffefa),
                            if is_dark { 0.68 } else { 0.52 },
                        );
                        fill(dc, rect(row_left + gw - cap_w, top_y, cap_w, gh), cap_col);
                        // Delicate 25/50/75% micro-notches etched cleanly across the gauge track.
                        for q in 1..=3 {
                            let nx = row_left + full_rule_w * q / 4;
                            let inside = nx < row_left + gw - cap_w;
                            let notch_col = if inside {
                                lerp_color(bar_col, c.panel, if is_dark { 0.42 } else { 0.32 })
                            } else {
                                lerp_color(track_bg, c.muted, 0.38)
                            };
                            fill(dc, rect(nx, top_y + 1, 1, (gh - 1).max(1)), notch_col);
                        }
                    };
                    let amber_deep = lerp_color(amber, rgb(0x8a5200), if is_dark { 0.36 } else { 0.22 });
                    draw_gauge(2, self.hit_gauge.value, amber, amber_deep);
                    let land_v = self.land_gauge.value.clamp(0.0, 1.0);
                    let land_col = if land_v >= 0.70 {
                        sage
                    } else {
                        let warn = ((0.70 - land_v) / 0.35).clamp(0.0, 1.0);
                        lerp_color(sage, alert_col, warn)
                    };
                    let land_deep = lerp_color(land_col, c.panel, if is_dark { 0.28 } else { 0.18 });
                    draw_gauge(3, land_v, land_col, land_deep);

                    let mf = ml.footer;
                    let f_rule = rect(row_left, l.px(mf.rule_y), full_rule_w, 1);
                    if hits(f_rule) {
                        fill(dc, f_rule, c.rule);
                    }
                    let bl_px = l.pixels_logical(mf.backend_label);
                    if hits(bl_px) {
                        label(dc, bl_px, f.small, c.muted, "识别后端", DT_LEFT);
                    }
                    let kl_px = l.pixels_logical(mf.kernel_label);
                    if hits(kl_px) {
                        label(dc, kl_px, f.small, c.muted, "背景取样", DT_LEFT);
                    }
                }
                2 => {
                    let ctrl = l.controls_layout();
                    let bl_px = l.pixels_logical(ctrl.backend_label);
                    if hits(bl_px) {
                        label(dc, bl_px, f.small, c.muted, "识别后端", DT_LEFT);
                    }
                }
                _ => {}
            }
        }
    }
    unsafe fn draw_diagram_aa(&self, dc: HDC, entry: f32, pose: Pose, prewarm_only: bool) {
        let bounds = self.layout.diagram();
        let now = self.frame_time;
        let clip = self.layout.pixels(bounds);
        let px_w = clip.right - clip.left;
        let px_h = clip.bottom - clip.top;
        if px_w <= 0 || px_h <= 0 {
            return;
        }
        let (spot_raw_x, spot_raw_y) = self.stage_spot.value();
        let spot_fx = if spot_raw_x.is_finite() {
            spot_raw_x.clamp(0.05, 0.95)
        } else {
            (0.23 + 0.54 * pose.along).clamp(0.05, 0.95)
        };
        let spot_fy = if spot_raw_y.is_finite() {
            spot_raw_y.clamp(0.10, 0.95)
        } else {
            (0.72 - 0.17 * pose.along + (1.0 - entry) * 0.025).clamp(0.10, 0.95)
        };
        let spot_active = !self.stage_spot.settled()
            || !self.combo_badge.settled()
            || !self.combo_sheen.settled()
            || !self.target_size_spring.settled();
        let is_dark_theme = is_dark_colors(self.colors);
        if self.fast_resize {
            let mut stretched = false;
            DIAGRAM_BUF.with(|cell| {
                if let Ok(mut buf) = cell.try_borrow_mut() {
                    if self.drag.is_some() {
                        buf.release_scratch();
                    }
                    if !buf.out.dc.is_null()
                        && buf.out_w > 0
                        && buf.out_h > 0
                        && buf.last_dark == is_dark_theme
                    {
                        let (sw, sh) = (buf.out_w, buf.out_h);
                        let old_mode = SetStretchBltMode(dc, COLORONCOLOR);
                        let (sx, sy, sw_src, sh_src, dx, dy, dw, dh) =
                            if sw > 6 && sh > 6 && px_w >= 6 && px_h >= 6 {
                                (1, 2, sw - 2, sh - 4, clip.left + 1, clip.top + 2, px_w - 2, px_h - 4)
                            } else {
                                (0, 0, sw, sh, clip.left, clip.top, px_w, px_h)
                            };
                        stretched = StretchBlt(
                            dc,
                            dx,
                            dy,
                            dw,
                            dh,
                            buf.out.dc,
                            sx,
                            sy,
                            sw_src,
                            sh_src,
                            SRCCOPY,
                        ) != 0;
                        if old_mode != 0 {
                            SetStretchBltMode(dc, old_mode);
                        }
                    }
                }
            });
            if stretched {
                self.draw_stage_frame(dc, clip);
                return;
            }
        }
        if !self.fast_resize && px_w <= 1600 && px_h <= 1200 {
            let ripple_active = self.motion && self.landing.is_some_and(|j| now < j.visual_end());
            let tile_specs_fp = self.tile_specs.fingerprint();
            let target_size_bits = self.target_size_spring.value.to_bits();
            let cache_key = build_diagram_cache_key(
                px_w,
                px_h,
                self.layout.scale,
                self.colors,
                entry,
                pose,
                self.motion,
                self.stage_alert,
                self.combo_streak,
                self.combo_badge.value,
                self.charging.value,
                (spot_fx, spot_fy),
                tile_specs_fp,
                self.target_size_spring.value,
                ripple_active || spot_active,
            );
            let jump_age = self
                .landing
                .filter(|_| self.motion)
                .map(|j| (j, now.saturating_duration_since(j.started)));
            let mid_flight = jump_age.is_some_and(|(j, age)| age < j.flight_duration());
            let charge_t = if !mid_flight {
                self.charging.value.clamp(0.0, 1.0)
            } else {
                0.0
            };
            let bullseye_bloom = jump_age
                .and_then(|(j, _)| {
                    let b_start = j.bullseye_ripple_start()?;
                    if now < b_start {
                        return None;
                    }
                    let bs = now.saturating_duration_since(b_start).as_secs_f32();
                    let dur = Jump::BULLSEYE_DURATION.as_secs_f32();
                    (bs < dur).then(|| (1.0 - bs / dur).clamp(0.0, 1.0))
                })
                .unwrap_or(0.0);
            let landing_bloom = (pose.landing_energy.clamp(0.0, 1.0) * 0.45).clamp(0.0, 0.45);
            let bloom_strength = charge_t.max(bullseye_bloom).max(landing_bloom);
            let prewarm_tag = (now, px_w, px_h, is_dark_theme, tile_specs_fp, target_size_bits);
            let ready = DIAGRAM_BUF.with(|cell| {
                let Ok(mut buf) = cell.try_borrow_mut() else { return false };
                let prewarmed = buf.prewarmed_frame == Some(prewarm_tag);
                if !prewarmed && (cache_key.is_none() || buf.cache != cache_key) {
                    let Some((ss_dc, out_dc)) = buf.ensure(dc, px_w, px_h) else {
                        return false;
                    };
                    buf.shade_backdrop(
                        px_w, px_h, self.colors, spot_fx, spot_fy, bloom_strength, self.stage_alert,
                    );
                    let local = rect(0, 0, bounds.right - bounds.left, bounds.bottom - bounds.top);
                    self.diagram_scaled(ss_dc, local, self.layout.scale * 2.0, entry, pose, now);
                    buf.downsample_2x();
                    self.draw_stage_frame(out_dc, rect(0, 0, px_w, px_h));
                    self.draw_stage_overlays(out_dc, local, self.layout.scale, entry, pose, now);
                    buf.cache = cache_key;
                    buf.last_dark = is_dark_theme;
                }
                if prewarm_only {
                    buf.prewarmed_frame = Some(prewarm_tag);
                    true
                } else {
                    BitBlt(dc, clip.left, clip.top, px_w, px_h, buf.out.dc, 0, 0, SRCCOPY) != 0
                }
            });
            if ready {
                return;
            }
        }
        if prewarm_only {
            return;
        }
        let saved_clip = SaveDC(dc);
        IntersectClipRect(dc, clip.left, clip.top, clip.right, clip.bottom);
        let fast_bg = if is_dark_colors(self.colors) {
            rgb(0x1b1916)
        } else {
            rgb(0xf4f0e5)
        };
        fill(dc, clip, fast_bg);
        self.diagram_scaled(dc, bounds, self.layout.scale, entry, pose, now);
        self.draw_stage_frame(dc, clip);
        self.draw_stage_overlays(dc, bounds, self.layout.scale, entry, pose, now);
        RestoreDC(dc, saved_clip);
    }
    unsafe fn draw_stage_frame(&self, dc: HDC, r: RECT) {
        let w = r.right - r.left;
        let h = r.bottom - r.top;
        if w < 6 || h < 6 {
            return;
        }
        let c = self.colors;
        let is_dark = is_dark_colors(c);
        let border_col = if self.stage_alert {
            lerp_color(c.rule, accent_alert(c), if is_dark { 0.58 } else { 0.45 })
        } else {
            lerp_color(c.panel, c.rule, if is_dark { 0.72 } else { 0.85 })
        };
        let top_inset = if is_dark {
            rgb(0x0c0b09)
        } else {
            lerp_color(c.paper, rgb(0x6e6658), 0.14)
        };
        let bot_catch = if is_dark {
            lerp_color(c.panel, rgb(0xfffefa), 0.05)
        } else {
            rgb(0xffffff)
        };
        fill(dc, rect(r.left, r.top, w, 1), border_col);
        fill(dc, rect(r.left, r.bottom - 1, w, 1), border_col);
        fill(dc, rect(r.left, r.top + 1, 1, h - 2), border_col);
        fill(dc, rect(r.right - 1, r.top + 1, 1, h - 2), border_col);
        fill(dc, rect(r.left + 1, r.top + 1, w - 2, 1), top_inset);
        fill(dc, rect(r.left + 1, r.bottom - 2, w - 2, 1), bot_catch);
    }
    unsafe fn draw_stage_overlays(
        &self,
        dc: HDC,
        bounds: RECT,
        scale: f32,
        entry: f32,
        pose: Pose,
        now: Instant,
    ) {
        self.draw_combo_pill(dc, bounds, scale);
        self.draw_bullseye_pop(dc, bounds, scale, entry, pose, now);
    }
    unsafe fn draw_combo_pill(&self, dc: HDC, bounds: RECT, scale: f32) {
        if self.combo_streak < 2 {
            return;
        }
        let w = (bounds.right - bounds.left) as f32;
        let h = (bounds.bottom - bounds.top) as f32;
        if w < 180.0 || h < 64.0 {
            return;
        }
        let c = self.colors;
        let is_dark = is_dark_colors(c);
        let amber = accent_amber(c);
        let badge_raw = if self.motion && self.combo_badge.value.is_finite() {
            self.combo_badge.value
        } else {
            1.0
        };
        let alpha = badge_raw.clamp(0.0, 1.0);
        if alpha <= 0.02 {
            return;
        }
        let pop_scale = (0.86 + 0.14 * badge_raw).clamp(0.76, 1.24);
        let overshoot = (badge_raw - 1.0).max(0.0).clamp(0.0, 0.35);
        let margin = 10.0;
        let base_w = 94.0;
        let base_h = 23.0;
        let cx = (bounds.right as f32 - margin - base_w * 0.5) * scale;
        let cy = (bounds.top as f32 + margin + base_h * 0.5) * scale;
        let pw = (base_w * pop_scale * scale).round().max(38.0) as i32;
        let ph = (base_h * pop_scale * scale).round().max(16.0) as i32;
        let pr = rect(
            (cx - pw as f32 * 0.5).round() as i32,
            (cy - ph as f32 * 0.5).round() as i32,
            pw,
            ph,
        );
        let cut = (5.0 * scale).round().max(3.0) as i32;
        let pill_bg = lerp_color(
            c.panel,
            lerp_color(c.chip, AMBER, if is_dark { 0.09 } else { 0.12 } + overshoot * 0.45),
            0.94 * alpha,
        );
        let pill_border = lerp_color(
            c.panel,
            lerp_color(amber, rgb(0xfffefa), overshoot * 0.8),
            alpha,
        );
        let shadow_col = if is_dark {
            rgb(0x090807)
        } else {
            lerp_color(c.paper, rgb(0x6e6658), 0.18 * alpha)
        };
        fill(
            dc,
            rect(pr.left + 1, pr.bottom, (pw - cut).max(2), 1),
            shadow_col,
        );
        chamfered_polygon(dc, pr, cut, pill_bg, pill_border);
        if pw > 6 && ph > 6 {
            fill(
                dc,
                rect(pr.left + 1, pr.top + 1, pw - 3, 1),
                lerp_color(pill_bg, rgb(0xfffefa), if is_dark { 0.18 } else { 0.65 } * alpha),
            );
            // Sweeping metallic gold sheen across COMBO pill when combo increments.
            let sheen_v = self.combo_sheen.value;
            if self.motion && sheen_v.is_finite() && sheen_v > 0.01 && sheen_v < 0.99 {
                let sweep_w = (pw as f32 * 0.34).round().max(8.0) as i32;
                let sx = pr.left + 1 + ((pw + sweep_w) as f32 * sheen_v - sweep_w as f32).round() as i32;
                let cl = sx.max(pr.left + 1);
                let cr = (sx + sweep_w).min(pr.right - cut.min(pw / 2) - 1);
                if cr > cl {
                    let bell = (std::f32::consts::PI * sheen_v).sin().clamp(0.0, 1.0);
                    let sheen_col = lerp_color(
                        pill_bg,
                        rgb(0xfff6dc),
                        (if is_dark { 0.32 } else { 0.45 }) * bell * alpha,
                    );
                    fill(dc, rect(cl, pr.top + 1, cr - cl, (ph - 2).max(1)), sheen_col);
                }
            }
        }
        let bar_w = (3.0 * scale).round().max(2.0) as i32;
        fill(
            dc,
            rect(pr.left + 1, pr.top + 1, bar_w, (ph - 2).max(1)),
            lerp_color(pill_bg, amber, alpha),
        );
        let text = format!("COMBO ×{}", self.combo_streak);
        let tr = rect(
            pr.left + bar_w + 2,
            pr.top,
            (pw - bar_w - cut / 2 - 2).max(1),
            ph,
        );
        label(
            dc,
            tr,
            self.fonts.small,
            lerp_color(pill_bg, amber, alpha),
            &text,
            DT_CENTER,
        );
    }
    unsafe fn draw_bullseye_pop(
        &self,
        dc: HDC,
        bounds: RECT,
        scale: f32,
        entry: f32,
        pose: Pose,
        now: Instant,
    ) {
        if !self.motion {
            return;
        }
        let Some(jump) = self.landing.filter(|j| j.bullseye && j.score_delta >= 2) else {
            return;
        };
        let Some(b_start) = jump.bullseye_ripple_start() else {
            return;
        };
        if now < b_start {
            return;
        }
        let bs = now.saturating_duration_since(b_start).as_secs_f32();
        let b_dur = Jump::BULLSEYE_DURATION.as_secs_f32();
        if bs >= b_dur {
            return;
        }
        let w = (bounds.right - bounds.left) as f32;
        let h = (bounds.bottom - bounds.top) as f32;
        if h < 24.0 {
            return;
        }
        let rp = (bs / b_dur).clamp(0.0, 1.0);
        let rise = ease_out_cubic(rp);
        let alpha = if rp < 0.14 {
            smootherstep(0.0, 0.14, rp)
        } else if rp > 0.58 {
            1.0 - smootherstep(0.58, 1.0, rp)
        } else {
            1.0
        }
        .clamp(0.0, 1.0);
        if alpha <= 0.02 {
            return;
        }
        let tile = (w * 0.14).min(h * 0.40);
        let k_size = (tile * 0.155).min(h * 0.064).min(15.0);
        let along = jump.to as f32 - pose.camera;
        let gx = w * (0.23 + 0.54 * along);
        let gy = h * (0.72 - 0.17 * along + (1.0 - entry) * 0.025);
        let cx = ((bounds.left as f32 + gx) * scale).round() as i32;
        let cy = ((bounds.top as f32 + gy - k_size * 3.55 - 26.0 * rise) * scale).round() as i32;
        let pop_k = 0.90 + 0.10 * spring_curve(bs, 0.24, 0.68).clamp(0.0, 1.18);
        let bw = ((if jump.combo >= 2 { 86.0 } else { 54.0 }) * pop_k * scale).round() as i32;
        let bh = (23.0 * pop_k * scale).round() as i32;
        let text = if jump.combo >= 2 {
            format!("+{} ×{}", jump.score_delta, jump.combo)
        } else {
            format!("+{}", jump.score_delta)
        };
        let pill_r = rect(cx - bw / 2, cy - bh / 2, bw, bh);
        let is_dark = is_dark_colors(self.colors);
        let amber = accent_amber(self.colors);
        let (pill_bg, pill_border, text_target) = if is_dark {
            (
                lerp_color(self.colors.panel, self.colors.chip, 0.96 * alpha),
                lerp_color(
                    self.colors.panel,
                    lerp_color(AMBER, self.colors.ink, 0.22),
                    alpha,
                ),
                lerp_color(AMBER, self.colors.ink, 0.22),
            )
        } else {
            (
                lerp_color(self.colors.panel, rgb(0xfffdf7), 0.96 * alpha),
                lerp_color(self.colors.panel, amber, 0.90 * alpha),
                amber,
            )
        };
        let cut = (5.0 * scale).round().max(3.0) as i32;
        fill(
            dc,
            rect(pill_r.left + 1, pill_r.bottom, (bw - cut).max(2), 1),
            if is_dark {
                rgb(0x090807)
            } else {
                lerp_color(self.colors.paper, rgb(0x6e6658), 0.20 * alpha)
            },
        );
        chamfered_polygon(dc, pill_r, cut, pill_bg, pill_border);
        if bw > 6 && bh > 6 {
            fill(
                dc,
                rect(pill_r.left + 1, pill_r.top + 1, bw - 3, 1),
                lerp_color(pill_bg, rgb(0xfffefa), if is_dark { 0.20 } else { 0.75 } * alpha),
            );
        }
        let col = lerp_color(pill_bg, text_target, alpha);
        label(dc, pill_r, self.fonts.latin, col, &text, DT_CENTER);
    }
    unsafe fn diagram_scaled(
        &self,
        dc: HDC,
        bounds: RECT,
        scale: f32,
        entry: f32,
        pose: Pose,
        now: Instant,
    ) {
        let w = (bounds.right - bounds.left) as f32;
        let h = (bounds.bottom - bounds.top) as f32;
        if h < 24. {
            return;
        }
        let c = self.colors;
        let is_dark = is_dark_colors(c);
        let amber_accent = accent_amber(c);
        let stage_floor = if is_dark { rgb(0x1b1916) } else { rgb(0xf4f0e5) };
        let shadow_ink = if is_dark { rgb(0x070605) } else { rgb(0x4c4539) };
        let pt_f = |x: f32, y: f32| {
            (
                (bounds.left as f32 + x) * scale,
                (bounds.top as f32 + y) * scale,
            )
        };
        let pt = |x: f32, y: f32| {
            let (px, py) = pt_f(x, y);
            POINT {
                x: px.round() as i32,
                y: py.round() as i32,
            }
        };
        let ground = |along: f32| {
            (
                w * (0.23 + 0.54 * along),
                h * (0.72 - 0.17 * along + (1. - entry) * 0.025),
            )
        };
        let feet = |pose: Pose| {
            let (x, y) = ground(pose.along);
            (x, y - pose.lift * h)
        };
        SelectObject(dc, GetStockObject(DC_PEN));
        SelectObject(dc, GetStockObject(DC_BRUSH));
        // Subtle architectural corner registration marks & horizon rule framing the diorama.
        if w > 90.0 && h > 60.0 {
            let tick_col = lerp_color(stage_floor, c.rule, if is_dark { 0.58 } else { 0.72 });
            let t_px = (scale / self.layout.scale.max(0.5)).round().clamp(1.0, 2.0) as i32;
            let len_px = (6.0 * scale).round().max(3.0) as i32;
            let p_tl = pt(5.0, 5.0);
            let p_br = pt(w - 5.0, h - 5.0);
            fill(dc, rect(p_tl.x, p_tl.y, len_px, t_px), tick_col);
            fill(dc, rect(p_tl.x, p_tl.y, t_px, len_px), tick_col);
            fill(dc, rect(p_br.x - len_px, p_tl.y, len_px, t_px), tick_col);
            fill(dc, rect(p_br.x - t_px, p_tl.y, t_px, len_px), tick_col);
            fill(dc, rect(p_tl.x, p_br.y - t_px, len_px, t_px), tick_col);
            fill(dc, rect(p_tl.x, p_br.y - len_px, t_px, len_px), tick_col);
            fill(dc, rect(p_br.x - len_px, p_br.y - t_px, len_px, t_px), tick_col);
            fill(dc, rect(p_br.x - t_px, p_br.y - len_px, t_px, len_px), tick_col);

            let hy = h * 0.30;
            let h_col = if self.stage_alert {
                lerp_color(stage_floor, ALERT, if is_dark { 0.36 } else { 0.28 })
            } else {
                lerp_color(stage_floor, c.rule, if is_dark { 0.42 } else { 0.56 })
            };
            let h_l = pt(w * 0.04, hy);
            let h_r = pt(w * 0.96, hy);
            SetDCPenColor(dc, h_col);
            MoveToEx(dc, h_l.x, h_l.y, null_mut());
            LineTo(dc, h_r.x, h_r.y);
            for tx in [w * 0.04, w * 0.50, w * 0.96] {
                let t0 = pt(tx, hy - 2.5);
                let t1 = pt(tx, hy + 2.5);
                MoveToEx(dc, t0.x, t0.y, null_mut());
                LineTo(dc, t1.x, t1.y);
            }
        }
        let face = |points: &[POINT], color| {
            SetDCPenColor(dc, color);
            SetDCBrushColor(dc, color);
            Polygon(dc, points.as_ptr(), points.len() as i32);
        };
        let stroke_diamond = |cx: f32, cy: f32, r: f32, color: u32, thick: i32| {
            let pts = [
                pt(cx - r, cy),
                pt(cx, cy - r * 0.36),
                pt(cx + r, cy),
                pt(cx, cy + r * 0.36),
            ];
            SelectObject(dc, GetStockObject(HOLLOW_BRUSH));
            if thick > 1 {
                if let Some(_guard) = PenGuard::round_solid(dc, thick, color) {
                    Polygon(dc, pts.as_ptr(), 4);
                }
            } else {
                SetDCPenColor(dc, color);
                Polygon(dc, pts.as_ptr(), 4);
            }
            SelectObject(dc, GetStockObject(DC_BRUSH));
        };
        let stroke_ellipse = |cx: f32, cy: f32, rx: f32, color: u32, thick: i32| {
            let ry = rx * 0.36;
            let tl = pt(cx - rx, cy - ry);
            let br = pt(cx + rx, cy + ry);
            SelectObject(dc, GetStockObject(HOLLOW_BRUSH));
            if thick > 1 {
                if let Some(_guard) = PenGuard::round_solid(dc, thick, color) {
                    Ellipse(dc, tl.x, tl.y, br.x + 1, br.y + 1);
                }
            } else {
                SetDCPenColor(dc, color);
                Ellipse(dc, tl.x, tl.y, br.x + 1, br.y + 1);
            }
            SelectObject(dc, GetStockObject(DC_BRUSH));
        };
        let stroke_shape_ring =
            |shape: BlockShape, cx: f32, cy: f32, r: f32, color: u32, thick: i32| match shape {
                BlockShape::Round => stroke_ellipse(cx, cy, r, color, thick),
                BlockShape::Square => stroke_diamond(cx, cy, r, color, thick),
            };
        let oval = |a: POINT, b: POINT, color| {
            SetDCPenColor(dc, color);
            SetDCBrushColor(dc, color);
            Ellipse(dc, a.x, a.y, b.x + 1, b.y + 1);
        };

        // Keep the tiles and the pawn in proportion even in a shallow window.
        let tile = (w * 0.14).min(h * 0.40);
        let rim = tile * 0.36;
        let depth = tile * 0.22;
        let cam = pose.camera;
        let base = cam.floor() as i32;
        let aa_stroke = (scale / self.layout.scale.max(0.5)).round().clamp(1.0, 3.0) as i32;

        // World-space receding isometric floor grid (+1, +0.36) and (+1, -0.36) anchored to pose.camera.
        if w > 120.0 && h > 70.0 {
            let edge_fade = |px: f32, py: f32| -> f32 {
                let fx = (px / (w * 0.13)).clamp(0.0, 1.0)
                    * ((w - px) / (w * 0.13)).clamp(0.0, 1.0);
                let fy = ((py - h * 0.31) / (h * 0.15)).clamp(0.0, 1.0)
                    * ((h - py) / (h * 0.11)).clamp(0.0, 1.0);
                (fx * fy).clamp(0.0, 1.0)
            };

            let segs: usize = if self.fast_resize { 3 } else { 4 };
            let world_step = if self.fast_resize { 1.0_f32 } else { 0.5_f32 };
            let mut prev_grid_col = u32::MAX;
            let i_min = ((cam - 0.8) / world_step).floor() as i32;
            let i_max = ((cam + 2.3) / world_step).ceil() as i32;
            for i in i_min..=i_max {
                let s = i as f32 * world_step - cam;
                if !(-0.8..=2.3).contains(&s) {
                    continue;
                }
                let (gx, gy) = ground(s);
                let fy = gy + depth;
                for seg in 0..segs {
                    let u0 = -2.4 + 4.8 * (seg as f32 / segs as f32);
                    let u1 = -2.4 + 4.8 * ((seg + 1) as f32 / segs as f32);
                    let um = 0.5 * (u0 + u1);
                    let mx = gx + um * tile;
                    let my = fy + um * tile * 0.36;
                    let vis = edge_fade(mx, my);
                    if vis > 0.03 {
                        let col = lerp_color(
                            stage_floor,
                            c.rule,
                            (if is_dark { 0.32 } else { 0.44 }) * vis,
                        );
                        if col != prev_grid_col {
                            SetDCPenColor(dc, col);
                            prev_grid_col = col;
                        }
                        let p0 = pt(gx + u0 * tile, fy + u0 * tile * 0.36);
                        let p1 = pt(gx + u1 * tile, fy + u1 * tile * 0.36);
                        MoveToEx(dc, p0.x, p0.y, null_mut());
                        LineTo(dc, p1.x, p1.y);
                    }
                }
            }

            // (+1, -0.36) family locked to camera shift along ground(s).
            let (gx0, gy0) = ground(0.0);
            let step_x = 0.54 * w;
            let step_y = -0.17 * h;
            let dk = step_y + 0.36 * step_x;
            let k_step = (tile * if self.fast_resize { 1.04 } else { 0.52 }).max(12.0);
            let k_anchor = (gy0 + depth) + 0.36 * gx0 - (cam * dk).rem_euclid(k_step);
            let k_min = (h * 0.30 + 0.36 * w * 0.04) - k_step;
            let k_max = (h + 0.36 * w * 0.96) + k_step;
            let m_start = ((k_min - k_anchor) / k_step).floor() as i32;
            let m_end = ((k_max - k_anchor) / k_step).ceil() as i32;
            for m in m_start..=m_end {
                let k_val = k_anchor + m as f32 * k_step;
                for seg in 0..segs {
                    let x0 = w * (0.04 + 0.92 * (seg as f32 / segs as f32));
                    let x1 = w * (0.04 + 0.92 * ((seg + 1) as f32 / segs as f32));
                    let xm = 0.5 * (x0 + x1);
                    let ym = k_val - 0.36 * xm;
                    let vis = edge_fade(xm, ym);
                    if vis > 0.03 {
                        let col = lerp_color(
                            stage_floor,
                            c.rule,
                            (if is_dark { 0.28 } else { 0.38 }) * vis,
                        );
                        if col != prev_grid_col {
                            SetDCPenColor(dc, col);
                            prev_grid_col = col;
                        }
                        let p0 = pt(x0, k_val - 0.36 * x0);
                        let p1 = pt(x1, k_val - 0.36 * x1);
                        MoveToEx(dc, p0.x, p0.y, null_mut());
                        LineTo(dc, p1.x, p1.y);
                    }
                }
            }

            if !self.fast_resize {
                for k in (base - 2)..=(base + 3) {
                    for d in [0.34_f32, 0.50, 0.66] {
                        let s0 = (k as f32 + d - 0.045) - cam;
                        let s1 = (k as f32 + d + 0.045) - cam;
                        let sm = 0.5 * (s0 + s1);
                        if !(-0.45..=1.85).contains(&sm) {
                            continue;
                        }
                        let (mx, my) = ground(sm);
                        let vis = edge_fade(mx, my + depth * 0.85);
                        if vis > 0.03 {
                            let (x0, y0) = ground(s0);
                            let (x1, y1) = ground(s1);
                            let p0 = pt(x0, y0 + depth * 0.85);
                            let p1 = pt(x1, y1 + depth * 0.85);
                            SetDCPenColor(dc, lerp_color(stage_floor, c.rule, 0.52 * vis));
                            MoveToEx(dc, p0.x, p0.y, null_mut());
                            LineTo(dc, p1.x, p1.y);
                        }
                    }

                    let tick_sz = (tile * 0.08).clamp(2.5, 5.5);
                    let s_mid = (k as f32 + 0.5) - cam;
                    if (-0.45..=1.65).contains(&s_mid) {
                        let (mx, my) = ground(s_mid);
                        let gy_off = my + depth + rim * 0.45;
                        let vis = edge_fade(mx, gy_off);
                        if vis > 0.03 {
                            let t_col = lerp_color(stage_floor, c.rule, 0.48 * vis);
                            SetDCPenColor(dc, t_col);
                            let a0 = pt(mx - tick_sz, gy_off + tick_sz * 0.36);
                            let a1 = pt(mx + tick_sz, gy_off - tick_sz * 0.36);
                            let b0 = pt(mx - tick_sz * 0.7, gy_off - tick_sz * 0.25);
                            let b1 = pt(mx + tick_sz * 0.7, gy_off + tick_sz * 0.25);
                            MoveToEx(dc, a0.x, a0.y, null_mut());
                            LineTo(dc, a1.x, a1.y);
                            MoveToEx(dc, b0.x, b0.y, null_mut());
                            LineTo(dc, b1.x, b1.y);
                        }
                    }
                }
            }
        }

        let jump_age = self
            .landing
            .filter(|_| self.motion)
            .map(|j| (j, now.saturating_duration_since(j.started)));
        let mid_flight = jump_age.is_some_and(|(j, age)| age < j.flight_duration());
        let charge_t = if !mid_flight {
            self.charging.value.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let phase_s = now.saturating_duration_since(self.transition).as_secs_f32();
        let hold_s = if self.motion {
            self.charge_started
                .map_or(0.35, |t| now.saturating_duration_since(t).as_secs_f32())
        } else {
            0.0
        };
        let (charge_pulse, charge_crouch, charge_lean, charge_comp_norm) =
            charge_kinetics(self.motion, charge_t, hold_s, phase_s);
        let charge_tile_comp = charge_comp_norm * depth * 0.14;

        let dip_px = if self.motion {
            pose.tile_dip * depth * 0.56
        } else {
            0.0
        };
        let depressed_tile = jump_age.and_then(|(j, age)| {
            if age >= j.flight_duration() {
                Some(j.to)
            } else if pose.tile_dip.abs() > 1e-4 {
                Some(j.to - 1)
            } else {
                None
            }
        });

        for k in (base - 1..=base + 3).rev() {
            let side = k as f32 - cam;
            if side >= 2.0 {
                continue;
            }
            let fade = if side < 0.0 {
                smootherstep(0.0, 0.92, -side)
            } else if side > 1.35 {
                smootherstep(1.35, 2.40, side)
            } else {
                0.0
            };
            if fade >= 0.985 {
                continue;
            }
            let (style, shape, w_scale) = self.resolve_tile_geometry(k, pose.target_tile);
            let tw = tile * w_scale;
            let trim = tw * 0.36;
            let base_depth = depth * (0.86 + 0.14 * w_scale);
            let b_depth = if style == BlockStyle::MilestonePillar {
                base_depth * 1.24
            } else {
                base_depth
            };

            let (rise_y, rise_opacity) =
                if k == pose.target_tile && side > 1.0 && self.motion {
                    let enter_p = (2.0 - side).clamp(0.0, 1.0);
                    let (elev_off, op) = platform_rise_curve(enter_p);
                    (elev_off * h * 0.16, op)
                } else {
                    (0.0, 1.0)
                };
            let fade = (1.0 - (1.0 - fade) * rise_opacity).clamp(0.0, 1.0);
            if fade >= 0.985 {
                continue;
            }
            let standing_comp = if side.abs() < 0.18 {
                charge_tile_comp
            } else {
                0.0
            };
            let tile_dip = if depressed_tile == Some(k) {
                dip_px
            } else {
                0.0
            } + standing_comp;
            let (x, base_y) = ground(side);
            // Deeper two-tier directional soft floor contact AO shadow beneath every tile.
            let ao_scale = (0.78 + 0.22 * rise_opacity).clamp(0.75, 1.0);
            let ao_y = base_y + tile_dip + rise_y.max(0.0) * 0.30 + b_depth + 2.6;
            let ao1_col = lerp_color(
                stage_floor,
                shadow_ink,
                (if is_dark { 0.44 } else { 0.13 }) * (1.0 - fade),
            );
            let ao2_col = lerp_color(
                stage_floor,
                shadow_ink,
                (if is_dark { 0.76 } else { 0.27 }) * (1.0 - fade),
            );
            if style == BlockStyle::MachinedDrum {
                let r2x = tw * 0.96 * ao_scale;
                let r2y = trim * 0.96 * ao_scale;
                if !self.fast_resize {
                    let r1x = tw * 1.12 * ao_scale;
                    let r1y = trim * 1.12 * ao_scale;
                    oval(
                        pt(x - r1x + 2.4, ao_y + 1.5 - r1y),
                        pt(x + r1x + 2.4, ao_y + 1.5 + r1y),
                        ao1_col,
                    );
                }
                oval(
                    pt(x - r2x + 0.6, ao_y - 0.5 - r2y),
                    pt(x + r2x + 0.6, ao_y - 0.5 + r2y),
                    ao2_col,
                );
            } else {
                let r2 = tw * 1.02 * ao_scale;
                if !self.fast_resize {
                    let r1 = tw * 1.16 * ao_scale;
                    face(
                        &[
                            pt(x + 2.6 - r1, ao_y + 1.5),
                            pt(x + 2.6, ao_y + 1.5 - r1 * 0.36),
                            pt(x + 2.6 + r1, ao_y + 1.5),
                            pt(x + 2.6, ao_y + 1.5 + r1 * 0.36),
                        ],
                        ao1_col,
                    );
                }
                face(
                    &[
                        pt(x + 0.6 - r2, ao_y - 0.5),
                        pt(x + 0.6, ao_y - 0.5 - r2 * 0.36),
                        pt(x + 0.6 + r2, ao_y - 0.5),
                        pt(x + 0.6, ao_y - 0.5 + r2 * 0.36),
                    ],
                    ao2_col,
                );
            }

            let y = base_y + rise_y + tile_dip;
            // Rich studio 3-face ceramic/architectural stone contrast (distinct light & dark materials).
            let (base_top, base_left, base_right) = if is_dark {
                (rgb(0x3a362e), rgb(0x2a2721), rgb(0x181613))
            } else {
                (rgb(0xfefcf8), rgb(0xdfd7c7), rgb(0xb9af9b))
            };

            let col_left = lerp_color(base_left, stage_floor, fade);
            let col_right = lerp_color(base_right, stage_floor, fade);
            let mut col_top = lerp_color(base_top, stage_floor, fade);

            if charge_t > 0.02 && side.abs() < 0.18 {
                col_top = lerp_color(
                    col_top,
                    AMBER,
                    0.13 * charge_t * (0.72 + 0.28 * charge_pulse),
                );
            }
            let mut land_flash = 0.0_f32;
            if let Some((j, age)) = jump_age {
                if k == j.to && age >= j.flight_duration() {
                    let post_s = (age - j.flight_duration()).as_secs_f32();
                    if post_s < 0.34 {
                        let k_flash = (1.0 - post_s / 0.34).powi(2);
                        land_flash = k_flash;
                        let boost = if j.bullseye { 0.28 } else { 0.11 };
                        col_top = lerp_color(col_top, AMBER, boost * k_flash);
                    }
                    if let Some(b_start) = j.bullseye_ripple_start() {
                        if now >= b_start {
                            let bs = now.saturating_duration_since(b_start).as_secs_f32();
                            if bs < 0.38 {
                                let bf = (1.0 - bs / 0.38).powi(2);
                                land_flash = land_flash.max(bf);
                                col_top = lerp_color(col_top, AMBER, 0.24 * bf);
                            }
                        }
                    }
                }
            }

            let base_bevel = lerp_color(
                col_top,
                rgb(0xfffdf8),
                (if is_dark { 0.28 } else { 0.85 }) * (1.0 - fade),
            );
            let bevel_col = if land_flash > 0.01 {
                lerp_color(base_bevel, rgb(0xfff6dc), 0.42 * land_flash * (1.0 - fade))
            } else {
                base_bevel
            };
            let back_bevel = lerp_color(
                col_top,
                rgb(0xfffdf8),
                (if is_dark { 0.16 } else { 0.55 }) * (1.0 - fade),
            );
            let rim_outline = lerp_color(
                rgb(0xb5ab97),
                stage_floor,
                if is_dark { 0.72 } else { 0.16 + 0.84 * fade },
            );

            match style {
                BlockStyle::MachinedDrum => {
                    let dr = tw * 0.96;
                    let dr_y = dr * 0.36;
                    let base_ring_col = lerp_color(col_right, shadow_ink, if is_dark { 0.35 } else { 0.16 });
                    oval(
                        pt(x - dr * 1.02, y + b_depth - dr_y * 1.02),
                        pt(x + dr * 1.02, y + b_depth + dr_y * 1.02),
                        base_ring_col,
                    );
                    // Smooth studio-lit cylindrical wall strips conforming to the elliptical base arc.
                    let strips: usize = if self.fast_resize { 3 } else { 7 };
                    let spec_target = lerp_color(
                        col_top,
                        rgb(0xfffdf8),
                        (if is_dark { 0.12 } else { 0.30 }) * (1.0 - fade),
                    );
                    let spec_gain = if is_dark { 0.52 } else { 0.62 };
                    for i in 0..strips {
                        let t0 = -std::f32::consts::PI
                            + std::f32::consts::PI * (i as f32 / strips as f32);
                        let t1 = -std::f32::consts::PI
                            + std::f32::consts::PI * ((i + 1) as f32 / strips as f32);
                        let tm = 0.5 * (t0 + t1);
                        let (diff, spec) = cylinder_shade_factor(tm);
                        let wall_col = lerp_color(col_right, col_left, diff);
                        let strip_col = lerp_color(wall_col, spec_target, spec * spec_gain);
                        let x0 = x + dr * t0.cos();
                        let xm = x + dr * tm.cos();
                        let x1 = x + dr * t1.cos();
                        let y0_b = y + b_depth - dr_y * t0.sin();
                        let ym_b = y + b_depth - dr_y * tm.sin();
                        let y1_b = y + b_depth - dr_y * t1.sin();
                        face(
                            &[
                                pt(x0, y),
                                pt(x1, y),
                                pt(x1, y1_b),
                                pt(xm, ym_b),
                                pt(x0, y0_b),
                            ],
                            strip_col,
                        );
                    }
                    oval(pt(x - dr, y - dr_y), pt(x + dr, y + dr_y), col_top);
                    if !self.fast_resize {
                        SelectObject(dc, GetStockObject(HOLLOW_BRUSH));
                        if !is_dark {
                            SetDCPenColor(dc, rim_outline);
                            let o_tl = pt(x - dr, y - dr_y);
                            let o_br = pt(x + dr, y + dr_y);
                            Ellipse(dc, o_tl.x, o_tl.y, o_br.x + 1, o_br.y + 1);
                        }
                        let inner_r = dr * 0.84;
                        let inner_ry = dr_y * 0.84;
                        SetDCPenColor(dc, bevel_col);
                        let p_tl = pt(x - inner_r, y - inner_ry);
                        let p_br = pt(x + inner_r, y + inner_ry);
                        Ellipse(dc, p_tl.x, p_tl.y, p_br.x + 1, p_br.y + 1);
                        SelectObject(dc, GetStockObject(DC_BRUSH));
                    }
                }
                BlockStyle::TieredMonument => {
                    let lower_tw = tw * 1.04;
                    let lower_rim = lower_tw * 0.36;
                    let lower_top_y = y + b_depth * 0.48;
                    let lower_bot_y = y + b_depth;
                    let l_left = pt(x - lower_tw, lower_top_y);
                    let l_front = pt(x, lower_top_y + lower_rim);
                    let l_right = pt(x + lower_tw, lower_top_y);
                    face(
                        &[
                            l_left,
                            l_front,
                            pt(x, lower_bot_y + lower_rim),
                            pt(x - lower_tw, lower_bot_y),
                        ],
                        lerp_color(col_left, col_right, 0.25),
                    );
                    face(
                        &[
                            l_front,
                            l_right,
                            pt(x + lower_tw, lower_bot_y),
                            pt(x, lower_bot_y + lower_rim),
                        ],
                        lerp_color(col_right, shadow_ink, if is_dark { 0.16 } else { 0.08 }),
                    );
                    face(
                        &[l_left, pt(x, lower_top_y - lower_rim), l_right, l_front],
                        lerp_color(col_top, col_left, 0.36),
                    );

                    let up_tw = tw * 0.86;
                    let up_rim = up_tw * 0.36;
                    let up_h = b_depth * 0.62;
                    let u_left = pt(x - up_tw, y);
                    let u_front = pt(x, y + up_rim);
                    let u_right = pt(x + up_tw, y);
                    let u_back = pt(x, y - up_rim);
                    let u_bot = pt(x, y + up_rim + up_h);
                    face(
                        &[u_left, u_front, u_bot, pt(x - up_tw, y + up_h)],
                        col_left,
                    );
                    face(
                        &[u_front, u_right, pt(x + up_tw, y + up_h), u_bot],
                        col_right,
                    );
                    face(&[u_left, u_back, u_right, u_front], col_top);
                    if !self.fast_resize && !is_dark {
                        SetDCPenColor(dc, rim_outline);
                        MoveToEx(dc, u_left.x, u_left.y, null_mut());
                        LineTo(dc, u_back.x, u_back.y);
                        LineTo(dc, u_right.x, u_right.y);
                        LineTo(dc, u_front.x, u_front.y);
                        LineTo(dc, u_left.x, u_left.y);
                    }
                    SetDCPenColor(dc, bevel_col);
                    MoveToEx(dc, u_left.x, u_left.y, null_mut());
                    LineTo(dc, u_front.x, u_front.y);
                    LineTo(dc, u_right.x, u_right.y);
                    if !self.fast_resize {
                        let key_col = lerp_color(
                            col_top,
                            rgb(0xffffff),
                            (if is_dark { 0.56 } else { 0.96 }) * (1.0 - fade),
                        );
                        let kr = (scale * 1.1).round().max(1.0) as i32;
                        fill(dc, rect(u_front.x - kr, u_front.y - kr, kr * 2, kr * 2), key_col);
                        if is_dark {
                            SetDCPenColor(dc, back_bevel);
                            MoveToEx(dc, u_left.x, u_left.y, null_mut());
                            LineTo(dc, u_back.x, u_back.y);
                        }
                    }
                }
                _ => {
                    let left = pt(x - tw, y);
                    let front = pt(x, y + trim);
                    let right = pt(x + tw, y);
                    let back = pt(x, y - trim);
                    let bottom = pt(x, y + trim + b_depth);
                    face(&[left, front, bottom, pt(x - tw, y + b_depth)], col_left);
                    face(&[front, right, pt(x + tw, y + b_depth), bottom], col_right);
                    face(&[left, back, right, front], col_top);

                    if style == BlockStyle::SteppedPlinth && !self.fast_resize {
                        let foot_y0 = y + b_depth * 0.68;
                        let foot_col_l = lerp_color(col_left, col_right, 0.36);
                        let foot_col_r = lerp_color(col_right, shadow_ink, if is_dark { 0.18 } else { 0.08 });
                        face(
                            &[
                                pt(x - tw, foot_y0),
                                pt(x, foot_y0 + trim),
                                bottom,
                                pt(x - tw, y + b_depth),
                            ],
                            foot_col_l,
                        );
                        face(
                            &[
                                pt(x, foot_y0 + trim),
                                pt(x + tw, foot_y0),
                                pt(x + tw, y + b_depth),
                                bottom,
                            ],
                            foot_col_r,
                        );
                    } else if style == BlockStyle::InlaidCourtyard && !self.fast_resize {
                        let inset = tw * 0.72;
                        let inset_col = lerp_color(col_top, col_left, 0.42);
                        let frame_col = lerp_color(col_top, c.rule, 0.48);
                        face(
                            &[
                                pt(x - inset, y),
                                pt(x, y - inset * 0.36),
                                pt(x + inset, y),
                                pt(x, y + inset * 0.36),
                            ],
                            inset_col,
                        );
                        stroke_diamond(x, y, inset, frame_col, 1);
                        let band_y0 = y + b_depth * 0.42;
                        let band_y1 = y + b_depth * 0.62;
                        let stripe_l = lerp_color(col_left, col_top, 0.42);
                        let stripe_r = lerp_color(col_right, col_left, 0.35);
                        face(
                            &[
                                pt(x - tw, band_y0),
                                pt(x, band_y0 + trim),
                                pt(x, band_y1 + trim),
                                pt(x - tw, band_y1),
                            ],
                            stripe_l,
                        );
                        face(
                            &[
                                pt(x, band_y0 + trim),
                                pt(x + tw, band_y0),
                                pt(x + tw, band_y1),
                                pt(x, band_y1 + trim),
                            ],
                            stripe_r,
                        );
                    } else if style == BlockStyle::MilestonePillar {
                        let band_y0 = y + b_depth * 0.38;
                        let band_y1 = y + b_depth * 0.56;
                        let band_l = lerp_color(amber_accent, stage_floor, fade);
                        let band_r = lerp_color(
                            lerp_color(amber_accent, col_right, 0.44),
                            stage_floor,
                            fade,
                        );
                        face(
                            &[
                                pt(x - tw, band_y0),
                                pt(x, band_y0 + trim),
                                pt(x, band_y1 + trim),
                                pt(x - tw, band_y1),
                            ],
                            band_l,
                        );
                        face(
                            &[
                                pt(x, band_y0 + trim),
                                pt(x + tw, band_y0),
                                pt(x + tw, band_y1),
                                pt(x, band_y1 + trim),
                            ],
                            band_r,
                        );
                    }

                    if !self.fast_resize && !is_dark {
                        SetDCPenColor(dc, rim_outline);
                        MoveToEx(dc, left.x, left.y, null_mut());
                        LineTo(dc, back.x, back.y);
                        LineTo(dc, right.x, right.y);
                        LineTo(dc, front.x, front.y);
                        LineTo(dc, left.x, left.y);
                    }
                    SetDCPenColor(dc, bevel_col);
                    MoveToEx(dc, left.x, left.y, null_mut());
                    LineTo(dc, front.x, front.y);
                    LineTo(dc, right.x, right.y);
                    if !self.fast_resize {
                        // Crisp 2px front-corner specular keystone catchlight (flashes warmly on landing).
                        let key_col = lerp_color(
                            col_top,
                            if land_flash > 0.02 { rgb(0xfff6dc) } else { rgb(0xffffff) },
                            ((if is_dark { 0.56 } else { 0.96 }) + 0.24 * land_flash)
                                .clamp(0.0, 1.0)
                                * (1.0 - fade),
                        );
                        let kr = (scale * (1.1 + 0.35 * land_flash)).round().max(1.0) as i32;
                        fill(dc, rect(front.x - kr, front.y - kr, kr * 2, kr * 2), key_col);
                        if is_dark {
                            SetDCPenColor(dc, back_bevel);
                            MoveToEx(dc, left.x, left.y, null_mut());
                            LineTo(dc, back.x, back.y);
                        }
                    }
                }
            }

            if k == pose.target_tile {
                let seat_ping = if self.motion && (1.0..=1.18).contains(&side) {
                    let sp = ((1.18 - side) / 0.18).clamp(0.0, 1.0);
                    (std::f32::consts::PI * sp).sin()
                } else {
                    0.0
                };
                let ret_pulse = if self.motion && charge_t > 0.04 {
                    1.0 + 0.16 * charge_pulse
                } else {
                    1.0
                };
                let col_mark = lerp_color(AMBER, stage_floor, fade);
                let ret_col = lerp_color(
                    col_top,
                    amber_accent,
                    (if is_dark {
                        0.54 + 0.34 * charge_t
                    } else {
                        0.44 + 0.38 * charge_t
                    }) * (1.0 - fade),
                );
                match shape {
                    BlockShape::Round => {
                        let dr = tw * 0.96;
                        // Machined recessed elliptical inlay cradling the circular target dot.
                        if !self.fast_resize && fade < 0.72 {
                            let inlay_rx = dr * 0.58;
                            let inlay_ry = inlay_rx * 0.36;
                            let well_col = lerp_color(
                                col_top,
                                if is_dark { shadow_ink } else { col_left },
                                (if is_dark { 0.24 } else { 0.32 }) * (1.0 - fade),
                            );
                            oval(
                                pt(x - inlay_rx, y - inlay_ry),
                                pt(x + inlay_rx, y + inlay_ry),
                                well_col,
                            );
                            if !is_dark {
                                // Crisp front-lip inner catchlight bevel in light theme.
                                stroke_ellipse(
                                    x,
                                    y + 0.65,
                                    inlay_rx * 0.95,
                                    lerp_color(col_top, rgb(0xffffff), 0.78 * (1.0 - fade)),
                                    1,
                                );
                            }
                            stroke_ellipse(
                                x,
                                y,
                                inlay_rx,
                                lerp_color(
                                    col_top,
                                    if is_dark { shadow_ink } else { rim_outline },
                                    (if is_dark { 0.44 } else { 0.48 }) * (1.0 - fade),
                                ),
                                1,
                            );
                        }
                        let mark = dr * 0.14 * (1.0 + 0.28 * seat_ping);
                        oval(
                            pt(x - mark, y - mark * 0.36),
                            pt(x + mark, y + mark * 0.36),
                            col_mark,
                        );
                        // 4 radial reticle ticks at cardinal ellipse axes.
                        let ret_r = dr * 0.34 * ret_pulse;
                        let tick_in = ret_r * 0.68;
                        SetDCPenColor(dc, ret_col);
                        for (ox, oy, ix, iy) in [
                            (x - ret_r, y, x - tick_in, y),
                            (x + ret_r, y, x + tick_in, y),
                            (x, y - ret_r * 0.36, x, y - tick_in * 0.36),
                            (x, y + ret_r * 0.36, x, y + tick_in * 0.36),
                        ] {
                            let p0 = pt(ox, oy);
                            let p1 = pt(ix, iy);
                            MoveToEx(dc, p0.x, p0.y, null_mut());
                            LineTo(dc, p1.x, p1.y);
                        }
                        if charge_t > 0.04 && fade < 0.2 {
                            let target_ring = mark * (1.60 + 0.55 * charge_pulse);
                            stroke_ellipse(
                                x,
                                y,
                                target_ring,
                                lerp_color(
                                    col_top,
                                    amber_accent,
                                    0.62 * charge_t * (1.0 - 0.35 * charge_pulse),
                                ),
                                1,
                            );
                        }
                    }
                    BlockShape::Square => {
                        // Subtle CNC-machined recessed diamond inlay cradling the target reticle.
                        if !self.fast_resize && fade < 0.72 {
                            let inlay_r = tw * 0.56;
                            let i_l = pt(x - inlay_r, y);
                            let i_b = pt(x, y - inlay_r * 0.36);
                            let i_r = pt(x + inlay_r, y);
                            let i_f = pt(x, y + inlay_r * 0.36);
                            let well_col = lerp_color(
                                col_top,
                                if is_dark { shadow_ink } else { col_left },
                                (if is_dark { 0.24 } else { 0.32 }) * (1.0 - fade),
                            );
                            face(&[i_l, i_b, i_r, i_f], well_col);
                            // Top-left recessed inner shadow + bottom-right inner catchlight bevel.
                            SetDCPenColor(
                                dc,
                                lerp_color(
                                    col_top,
                                    shadow_ink,
                                    (if is_dark { 0.42 } else { 0.26 }) * (1.0 - fade),
                                ),
                            );
                            MoveToEx(dc, i_l.x, i_l.y, null_mut());
                            LineTo(dc, i_b.x, i_b.y);
                            LineTo(dc, i_r.x, i_r.y);
                            SetDCPenColor(
                                dc,
                                lerp_color(
                                    col_top,
                                    rgb(0xffffff),
                                    (if is_dark { 0.26 } else { 0.82 }) * (1.0 - fade),
                                ),
                            );
                            MoveToEx(dc, i_l.x, i_l.y, null_mut());
                            LineTo(dc, i_f.x, i_f.y);
                            LineTo(dc, i_r.x, i_r.y);
                        }
                        let mark = tw * 0.135 * (1.0 + 0.28 * seat_ping);
                        face(
                            &[
                                pt(x - mark, y),
                                pt(x, y - mark * 0.36),
                                pt(x + mark, y),
                                pt(x, y + mark * 0.36),
                            ],
                            col_mark,
                        );
                        let ret_r = tw * 0.31 * ret_pulse;
                        SetDCPenColor(dc, ret_col);
                        let seg = ret_r * 0.28;
                        for (vx, vy, dx1, dy1, dx2, dy2) in [
                            (x - ret_r, y, seg, -seg * 0.36, seg, seg * 0.36),
                            (x + ret_r, y, -seg, -seg * 0.36, -seg, seg * 0.36),
                            (x, y - ret_r * 0.36, -seg, seg * 0.36, seg, seg * 0.36),
                            (x, y + ret_r * 0.36, -seg, -seg * 0.36, seg, -seg * 0.36),
                        ] {
                            let pv = pt(vx, vy);
                            let p1 = pt(vx + dx1, vy + dy1);
                            let p2 = pt(vx + dx2, vy + dy2);
                            MoveToEx(dc, p1.x, p1.y, null_mut());
                            LineTo(dc, pv.x, pv.y);
                            LineTo(dc, p2.x, p2.y);
                        }
                        if charge_t > 0.04 && fade < 0.2 {
                            let target_ring = mark * (1.55 + 0.55 * charge_pulse);
                            stroke_diamond(
                                x,
                                y,
                                target_ring,
                                lerp_color(
                                    col_top,
                                    amber_accent,
                                    0.62 * charge_t * (1.0 - 0.35 * charge_pulse),
                                ),
                                1,
                            );
                        }
                    }
                }
            }
        }

        let k_size = (tile * 0.155).min(h * 0.064).min(15.);

        // 9-pearl progressive parabolic luminous aim trajectory arc while charging.
        if charge_t > 0.04 {
            const AIM_PEARLS: usize = 9;
            let coil_arc = if self.motion {
                charge_coil(hold_s)
            } else {
                1.0
            };
            for i in 0..AIM_PEARLS {
                let frac = i as f32 / (AIM_PEARLS - 1) as f32;
                let pearl_pos = (i as f32 + 0.45) / AIM_PEARLS as f32;
                let prog_reveal = smootherstep(
                    pearl_pos - 0.22,
                    pearl_pos + 0.06,
                    0.18 + coil_arc * 1.04,
                );
                if prog_reveal <= 0.04 {
                    continue;
                }
                let wavefront = (1.0 - ((coil_arc * 1.05 - pearl_pos).abs() / 0.18).clamp(0.0, 1.0))
                    * if self.motion { 0.45 } else { 0.0 };
                let u = 0.14 + frac * 0.72;
                let (dx, dy) = ground(u);
                let arc_lift = 4.0 * u * (1.0 - u) * h * 0.16 * (0.35 + 0.65 * charge_t);
                let wave = if self.motion {
                    0.5 + 0.5 * (phase_s * 6.4 - i as f32 * 0.70).sin()
                } else {
                    0.68
                };
                let arch_env = 0.62 + 0.38 * (1.0 - (frac - 0.5).abs() * 2.0);
                let strength = (charge_t * prog_reveal * (0.30 + 0.42 * wave + wavefront) * arch_env)
                    .clamp(0.0, 1.0);
                let p = pt(dx, dy - arc_lift);
                let halo_r = ((scale * (2.2 + 0.65 * wave + 0.5 * wavefront)).round().max(2.0)) as i32;
                let core_r = ((scale * (1.25 + 0.35 * wave + 0.3 * wavefront)).round().max(1.0)) as i32;
                let halo_col = lerp_color(stage_floor, amber_accent, strength * 0.38);
                let core_col = lerp_color(stage_floor, amber_accent, strength);
                oval(
                    POINT { x: p.x - halo_r, y: p.y - halo_r },
                    POINT { x: p.x + halo_r, y: p.y + halo_r },
                    halo_col,
                );
                oval(
                    POINT { x: p.x - core_r, y: p.y - core_r },
                    POINT { x: p.x + core_r, y: p.y + core_r },
                    core_col,
                );
                if core_r >= 2 && (wave > 0.50 || wavefront > 0.15) {
                    let spec_col = lerp_color(core_col, rgb(0xfffefa), (0.55 * wave + wavefront).clamp(0.0, 0.92));
                    oval(
                        POINT { x: p.x - 1, y: p.y - 1 },
                        POINT { x: p.x, y: p.y },
                        spec_col,
                    );
                }
            }
        }

        // 16-sample dual-pass glowing flight ribbon, leading spark, weighted ripples & ember motes.
        if let Some((jump, age)) = jump_age {
            let flight = jump.flight_duration();
            if age < flight {
                let age_s = age.as_secs_f32();
                if age_s < 0.19 {
                    let mp = (age_s / 0.19).clamp(0.0, 1.0);
                    let mease = ease_out_cubic(mp);
                    let (ox, oy) = ground((jump.to - 1) as f32 - cam);
                    let mote_col = lerp_color(
                        lerp_color(c.muted, amber_accent, 0.45),
                        stage_floor,
                        mp * mp,
                    );
                    for (dx_dir, dy_dir) in [
                        (-1.0_f32, 0.30_f32),
                        (-0.45, -0.35),
                        (0.35, 0.42),
                        (0.82, -0.18),
                    ] {
                        let mx = ox + dx_dir * tile * (0.14 + 0.28 * mease);
                        let my = oy + dy_dir * tile * (0.09 + 0.15 * mease) - mease * 4.5;
                        let mr = ((1.0 - 0.55 * mp) * scale * 1.35).max(1.0).round() as i32;
                        let mp_pt = pt(mx, my);
                        oval(
                            POINT { x: mp_pt.x - mr, y: mp_pt.y - mr },
                            POINT { x: mp_pt.x + mr, y: mp_pt.y + mr },
                            mote_col,
                        );
                    }
                }
                const RIBBON_N: usize = 16;
                let samples = [
                    160u64, 149, 138, 127, 116, 105, 94, 83, 72, 61, 50, 39, 28, 18, 9, 0,
                ];
                let mut pts_ribbon = [(0.0_f32, 0.0_f32); RIBBON_N];
                for (idx, ms) in samples.into_iter().enumerate() {
                    let past = if ms == 0 {
                        pose
                    } else {
                        jump.pose(jump.started + age.saturating_sub(Duration::from_millis(ms)))
                    };
                    let past_along = past.camera + past.along - pose.camera;
                    let (gx, gy) = ground(past_along);
                    pts_ribbon[idx] = pt_f(gx, gy - past.lift * h);
                }
                let aa_f = (scale / self.layout.scale.max(0.5)).clamp(1.0, 3.0);
                // Zero-handle tapered outer glow + inner core flight ribbon (stock DC_BRUSH/DC_PEN).
                fill_tapered_ribbon(
                    dc,
                    &pts_ribbon,
                    amber_accent,
                    rgb(0xfff6dc),
                    stage_floor,
                    aa_f * 0.75,
                    aa_f * 2.15,
                    0.44,
                    0.0,
                    1.65,
                    0.0,
                );
                fill_tapered_ribbon(
                    dc,
                    &pts_ribbon,
                    amber_accent,
                    rgb(0xfff6dc),
                    stage_floor,
                    aa_f * 0.35,
                    aa_f * 1.15,
                    1.0,
                    0.16,
                    1.65,
                    0.38,
                );
                // 5 lightweight anti-aliased spark motes trailing gently along the flight arc.
                if !self.fast_resize && pose.flight_progress > 0.06 {
                    for (m_idx, (ms_off, perp_y, drift_x)) in [
                        (26u64, -3.2_f32, -1.2_f32),
                        (52, 2.8, 0.8),
                        (78, -4.0, -0.6),
                        (104, 3.6, 1.4),
                        (132, -2.4, -1.0),
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        if age.as_millis() < ms_off as u128 {
                            continue;
                        }
                        let past = jump.pose(jump.started + age.saturating_sub(Duration::from_millis(ms_off)));
                        if past.lift < 0.02 {
                            continue;
                        }
                        let m_along = past.camera + past.along - pose.camera;
                        let (mx0, my0) = ground(m_along);
                        let life = 1.0 - (m_idx as f32 / 5.0);
                        let mp = pt(
                            mx0 + drift_x * (1.2 - life * 0.5),
                            my0 - past.lift * h + perp_y * (1.15 - life * 0.35),
                        );
                        let mr_h = (scale * (1.9 * life + 0.9)).round().max(2.0) as i32;
                        let mr_c = (scale * (0.95 * life + 0.55)).round().max(1.0) as i32;
                        oval(
                            POINT { x: mp.x - mr_h, y: mp.y - mr_h },
                            POINT { x: mp.x + mr_h, y: mp.y + mr_h },
                            lerp_color(stage_floor, amber_accent, (0.34 * life * life).clamp(0.0, 1.0)),
                        );
                        oval(
                            POINT { x: mp.x - mr_c, y: mp.y - mr_c },
                            POINT { x: mp.x + mr_c, y: mp.y + mr_c },
                            lerp_color(
                                stage_floor,
                                lerp_color(amber_accent, rgb(0xfff6dc), 0.50 * life),
                                (0.78 * life).clamp(0.0, 1.0),
                            ),
                        );
                    }
                }
                // Warm radial glow + luminous leading spark beneath the airborne pawn.
                if pose.flight_progress > 0.04 && pose.flight_progress < 0.96 {
                    let lead = POINT {
                        x: pts_ribbon[RIBBON_N - 1].0.round() as i32,
                        y: pts_ribbon[RIBBON_N - 1].1.round() as i32,
                    };
                    let glow_outer = (scale * 6.4).round().max(4.0) as i32;
                    let glow_mid = (scale * 3.6).round().max(2.0) as i32;
                    let spark_core = (scale * 1.6).round().max(1.0) as i32;
                    oval(
                        POINT { x: lead.x - glow_outer, y: lead.y - glow_outer },
                        POINT { x: lead.x + glow_outer, y: lead.y + glow_outer },
                        lerp_color(stage_floor, amber_accent, if is_dark { 0.20 } else { 0.16 }),
                    );
                    oval(
                        POINT { x: lead.x - glow_mid, y: lead.y - glow_mid },
                        POINT { x: lead.x + glow_mid, y: lead.y + glow_mid },
                        lerp_color(stage_floor, amber_accent, if is_dark { 0.48 } else { 0.38 }),
                    );
                    oval(
                        POINT { x: lead.x - spark_core, y: lead.y - spark_core },
                        POINT { x: lead.x + spark_core, y: lead.y + spark_core },
                        rgb(0xfff8e2),
                    );
                }
            } else {
                let (lx, base_ly) = ground(jump.to as f32 - cam);
                let ly = base_ly + if depressed_tile == Some(jump.to) { dip_px } else { 0.0 };
                let post_s = (age - flight).as_secs_f32();
                let impact_boost = 1.0 + 0.16 * pose.landing_energy.clamp(0.0, 1.5);
                let (_, land_shape, land_rel) = self.resolve_tile_geometry(jump.to, pose.target_tile);
                let land_tw = tile * land_rel;
                // Graceful 0.16s post-touchdown flight ribbon tail absorption into (lx, ly), zero handle allocs.
                const RETRACT_DUR: f32 = 0.16;
                let retract_a = ribbon_retract_alpha(post_s, RETRACT_DUR);
                if retract_a > 0.02 {
                    const RETRACT_N: usize = 12;
                    let rp = (post_s / RETRACT_DUR).clamp(0.0, 1.0);
                    let tail_span = (155.0 * (1.0 - 0.62 * rp)).max(26.0);
                    let mut pts_ret = [(0.0_f32, 0.0_f32); RETRACT_N];
                    for (idx, dst) in pts_ret.iter_mut().enumerate() {
                        if idx == RETRACT_N - 1 {
                            *dst = pt_f(lx, ly);
                        } else {
                            let u = 1.0 - idx as f32 / (RETRACT_N - 1) as f32;
                            let ms_back = (u * tail_span).round() as u64;
                            let past = jump.pose(
                                jump.started + flight.saturating_sub(Duration::from_millis(ms_back)),
                            );
                            let past_along = past.camera + past.along - pose.camera;
                            let (px, py) = ground(past_along);
                            *dst = pt_f(px, py - past.lift * h);
                        }
                    }
                    let aa_f = (scale / self.layout.scale.max(0.5)).clamp(1.0, 3.0);
                    let thick_scale = 0.58 + 0.42 * retract_a;
                    fill_tapered_ribbon(
                        dc,
                        &pts_ret,
                        amber_accent,
                        rgb(0xfff6dc),
                        stage_floor,
                        aa_f * 0.65 * thick_scale,
                        aa_f * 1.95 * thick_scale,
                        0.48 * retract_a,
                        0.0,
                        1.35,
                        0.0,
                    );
                    fill_tapered_ribbon(
                        dc,
                        &pts_ret,
                        amber_accent,
                        rgb(0xfff6dc),
                        stage_floor,
                        aa_f * 0.32 * thick_scale,
                        aa_f * 1.10 * thick_scale,
                        retract_a,
                        0.14,
                        1.35,
                        0.42,
                    );
                }
                // Outward touchdown dust motes scaled to landed block width.
                if post_s < 0.26 {
                    let mp = (post_s / 0.26).clamp(0.0, 1.0);
                    let mease = ease_out_cubic(mp);
                    let dust_col = lerp_color(c.muted, stage_floor, mp);
                    for (dx_dir, dy_dir) in [
                        (-1.0_f32, 0.36_f32),
                        (1.0, 0.36),
                        (-0.85, -0.31),
                        (0.85, -0.31),
                    ] {
                        let mx = lx + dx_dir * land_tw * (0.18 + 0.26 * mease) * impact_boost;
                        let my = ly + dy_dir * land_tw * (0.18 + 0.26 * mease) - (1.0 - mp) * 1.8;
                        let mr = ((1.0 - 0.55 * mp) * scale * 1.2).max(1.0).round() as i32;
                        let mp_pt = pt(mx, my);
                        oval(
                            POINT { x: mp_pt.x - mr, y: mp_pt.y - mr },
                            POINT { x: mp_pt.x + mr, y: mp_pt.y + mr },
                            dust_col,
                        );
                    }
                }
                if jump.bullseye_ripple_start().is_none_or(|t| now < t) {
                    let (r_ease, alpha) = impact_ring_curve(post_s, 0.46);
                    if alpha > 0.01 {
                        stroke_shape_ring(
                            land_shape,
                            lx,
                            ly,
                            land_tw * (0.16 + 0.76 * r_ease) * impact_boost,
                            lerp_color(c.chip, c.muted, alpha),
                            aa_stroke,
                        );
                    }
                }
                if let Some(b_start) = jump.bullseye_ripple_start() {
                    if now >= b_start {
                        let bs = now.saturating_duration_since(b_start).as_secs_f32();
                        let b_dur = Jump::BULLSEYE_DURATION.as_secs_f32();
                        // Staggered multi-wave bullseye rings matching landed block shape & width.
                        let waves: &[(f32, f32, f32, i32, f32)] = if jump.combo >= 2 {
                            &[
                                (0.00, 0.16, 0.84, (aa_stroke + 1).min(3), 1.00),
                                (0.065, 0.12, 0.64, aa_stroke, 0.85),
                                (0.130, 0.20, 0.98, 1, 0.62),
                            ]
                        } else {
                            &[
                                (0.00, 0.16, 0.80, (aa_stroke + 1).min(3), 1.00),
                                (0.070, 0.10, 0.54, aa_stroke, 0.82),
                            ]
                        };
                        for &(delay, r0, r_span, thick, w_alpha) in waves {
                            let ws = bs - delay;
                            if ws <= 0.0 {
                                continue;
                            }
                            let (r_ease, alpha) = impact_ring_curve(ws, (b_dur - delay).max(0.15));
                            if alpha > 0.01 {
                                stroke_shape_ring(
                                    land_shape,
                                    lx,
                                    ly,
                                    land_tw * (r0 + r_span * r_ease),
                                    lerp_color(
                                        c.chip,
                                        amber_accent,
                                        (alpha * w_alpha).clamp(0.0, 1.0),
                                    ),
                                    thick,
                                );
                            }
                        }
                        // Radiating geometric spark ticks (8 on combo streak).
                        if bs < 0.44 {
                            let sp = (bs / 0.44).clamp(0.0, 1.0);
                            let se = ease_out_cubic(sp);
                            let spark_col = lerp_color(amber_accent, stage_floor, sp * sp);
                            let spark_count = if jump.combo >= 2 { 8 } else { 6 };
                            let r_in = land_tw * (0.24 + 0.58 * se);
                            let r_out = land_tw * (0.36 + 0.72 * se - 0.14 * sp);
                            if let Some(_guard) = PenGuard::round_solid(dc, aa_stroke, spark_col) {
                                for i in 0..spark_count {
                                    let ang = i as f32
                                        * (std::f32::consts::TAU / spark_count as f32)
                                        + 0.22;
                                    let ca = ang.cos();
                                    let sa = ang.sin() * 0.42;
                                    let p0 = pt(lx + ca * r_in, ly + sa * r_in - se * 3.0);
                                    let p1 = pt(lx + ca * r_out, ly + sa * r_out - se * 4.5);
                                    MoveToEx(dc, p0.x, p0.y, null_mut());
                                    LineTo(dc, p1.x, p1.y);
                                }
                            }
                        }
                        // Delicate rising golden ember motes drifting upward from the bullseye.
                        if bs < b_dur {
                            let ep = (bs / b_dur).clamp(0.0, 1.0);
                            let ee = ease_out_cubic(ep);
                            let ember_alpha = (1.0 - smootherstep(0.45, 1.0, ep)).clamp(0.0, 1.0);
                            if ember_alpha > 0.03 {
                                let ember_col = lerp_color(
                                    stage_floor,
                                    lerp_color(amber_accent, rgb(0xfff6dc), 0.30),
                                    ember_alpha,
                                );
                                let count = if jump.combo >= 2 { 6 } else { 4 };
                                for i in 0..count {
                                    let fi = i as f32;
                                    let ang = fi * (std::f32::consts::TAU / count as f32) + 0.6;
                                    let drift_x = ang.cos() * land_tw * (0.14 + 0.22 * ee);
                                    let rise_y = (10.0 + (i % 3) as f32 * 7.0) * ee;
                                    let wobble = (bs * 8.0 + fi * 1.7).sin() * 1.4;
                                    let ep_pt = pt(lx + drift_x + wobble, ly - rise_y - 4.0);
                                    let er = ((1.0 - 0.45 * ep) * scale * 1.45)
                                        .max(1.0)
                                        .round() as i32;
                                    oval(
                                        POINT { x: ep_pt.x - er, y: ep_pt.y - er },
                                        POINT { x: ep_pt.x + er, y: ep_pt.y + er },
                                        ember_col,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }

        let (gx, base_gy) = ground(pose.along);
        let standing_dip = if !mid_flight
            && depressed_tile.is_some_and(|tk| ((tk as f32 - cam) - pose.along).abs() < 0.25)
        {
            dip_px
        } else {
            0.0
        };
        let gy = base_gy + standing_dip + charge_tile_comp;
        if charge_t > 0.02 {
            let stand_k = (cam + pose.along).round() as i32;
            let (_, stand_shape, stand_rel) = self.resolve_tile_geometry(stand_k, pose.target_tile);
            let stand_tw = tile * stand_rel;
            let ring_r = stand_tw * (0.26 + 0.11 * charge_t + 0.048 * charge_pulse * charge_t);
            stroke_shape_ring(
                stand_shape,
                gx,
                gy,
                ring_r,
                lerp_color(c.chip, amber_accent, 0.84 * charge_t),
                aa_stroke,
            );
            // Two staggered contracting concentric energy rings pulling inward while coiling.
            if self.motion && charge_t > 0.12 {
                for r_i in 0..2 {
                    let cyc = (phase_s * 1.45 + r_i as f32 * 0.50).fract();
                    let env = smootherstep(0.0, 0.22, cyc) * (1.0 - smootherstep(0.68, 1.0, cyc));
                    if env > 0.04 {
                        let c_rad = stand_tw * (0.56 - 0.38 * ease_out_cubic(cyc));
                        stroke_shape_ring(
                            stand_shape,
                            gx,
                            gy,
                            c_rad,
                            lerp_color(c.chip, amber_accent, (0.62 * charge_t * env).clamp(0.0, 1.0)),
                            1,
                        );
                    }
                }
            } else if charge_t > 0.22 {
                stroke_shape_ring(
                    stand_shape,
                    gx,
                    gy,
                    ring_r * (0.66 + 0.09 * (1.0 - charge_pulse)),
                    lerp_color(c.chip, amber_accent, 0.46 * charge_t),
                    1,
                );
            }
        }

        // Organic pre-jump charge crouch + flight stretch + damped touchdown squash (volume-preserving).
        let eff_squash = (pose.squash + charge_crouch).clamp(-0.32, 0.95);
        let (sq_x, sq_y) = volume_squash_scale(eff_squash);

        // Velocity-coupled altitude-responsive soft ground shadow beneath the pawn (boosted on impact).
        let impact_shadow = 1.0 + 0.16 * pose.landing_energy.clamp(0.0, 1.5);
        let shadow_fade = (pose.lift / 0.35).clamp(0.0, 0.88);
        let sr = k_size * 0.96 * (1.0 - 0.38 * shadow_fade) * sq_x;
        let on_tile = pose.along.abs() < 0.35 || (pose.along - 1.0).abs() < 0.35;
        let shadow_surface = if on_tile {
            if is_dark { rgb(0x3a362e) } else { rgb(0xfefcf8) }
        } else {
            stage_floor
        };
        if charge_t > 0.04 && pose.lift < 0.02 {
            let br = sr * (1.32 + 0.12 * charge_pulse);
            oval(
                pt(gx - br, gy - br * 0.36),
                pt(gx + br, gy + br * 0.36),
                lerp_color(shadow_surface, amber_accent, 0.26 * charge_t),
            );
        }
        let vel_shift = if self.motion && pose.lean.is_finite() {
            pose.lean * k_size * 0.26
        } else {
            0.0
        };
        let cast_dx = sr * (0.20 + 0.24 * shadow_fade) + vel_shift;
        let cast_dy = sr * (0.09 + 0.09 * shadow_fade);
        let cast_alpha = (if is_dark { 0.42 } else { 0.20 }) * (1.0 - 0.72 * shadow_fade);
        let contact_alpha = (if is_dark { 0.72 } else { 0.36 })
            * (1.0 - 0.78 * shadow_fade)
            * impact_shadow;
        let contact_rx = sr * 0.92 * (1.0 + 0.06 * pose.landing_energy.clamp(0.0, 1.5));
        oval(
            pt(gx + cast_dx - sr * 1.14, gy + cast_dy - sr * 0.38),
            pt(gx + cast_dx + sr * 1.14, gy + cast_dy + sr * 0.38),
            lerp_color(shadow_surface, shadow_ink, cast_alpha.clamp(0.0, 1.0)),
        );
        oval(
            pt(gx - contact_rx, gy - contact_rx * 0.35),
            pt(gx + contact_rx, gy + contact_rx * 0.35),
            lerp_color(shadow_surface, shadow_ink, contact_alpha.clamp(0.0, 0.92)),
        );

        let (x, raw_y) = feet(pose);
        let y = raw_y + standing_dip + charge_tile_comp;
        let width = k_size * sq_x;
        let height = k_size * sq_y;
        let lean = if self.motion && pose.lean.is_finite() {
            pose.lean + charge_lean
        } else {
            0.0
        };
        let tilt = if self.motion && pose.tilt.is_finite() {
            pose.tilt.clamp(-0.42, 0.42)
        } else {
            0.0
        };
        let (sin_t, cos_t) = tilt.sin_cos();
        let pawn = |a: f32, b: f32| {
            let lx = (a + lean * b * 0.32) * width;
            let ly = b * height;
            let rx = lx * cos_t + ly * sin_t;
            let ry = -lx * sin_t + ly * cos_t;
            pt(x + rx, y - ry)
        };

        // Pedestal base collar ring at contact point.
        let pawn_body = if is_dark { rgb(0xf4efe4) } else { rgb(0x211f1b) };
        let base_ring_col = if is_dark {
            lerp_color(pawn_body, rgb(0x9a9181), 0.35)
        } else {
            lerp_color(pawn_body, rgb(0x524d44), 0.35)
        };
        let base_c = pawn(0.0, 0.04);
        let base_rx = (width * 0.86 * scale).round().max(2.0) as i32;
        let base_ry = (height * 0.12 * scale).round().max(1.0) as i32;
        oval(
            POINT { x: base_c.x - base_rx, y: base_c.y - base_ry },
            POINT { x: base_c.x + base_rx, y: base_c.y + base_ry },
            base_ring_col,
        );

        // Sculpted multi-tone ceramic Bezier body.
        BeginPath(dc);
        let top = pawn(-0.32, 1.84);
        MoveToEx(dc, top.x, top.y, null_mut());
        let contour = [
            pawn(-0.32, 2.06),
            pawn(0.32, 2.06),
            pawn(0.32, 1.84),
            pawn(0.33, 1.25),
            pawn(0.65, 0.62),
            pawn(0.77, 0.28),
            pawn(0.92, -0.09),
            pawn(-0.92, -0.09),
            pawn(-0.77, 0.28),
            pawn(-0.65, 0.62),
            pawn(-0.33, 1.25),
            top,
        ];
        PolyBezierTo(dc, contour.as_ptr(), contour.len() as u32);
        CloseFigure(dc);
        EndPath(dc);
        SetDCBrushColor(dc, pawn_body);
        FillPath(dc);

        // Left-side glossy ceramic rim highlight crescent.
        let rim_hi = lerp_color(pawn_body, rgb(0xffffff), if is_dark { 0.62 } else { 0.32 });
        BeginPath(dc);
        let rim_start = pawn(-0.30, 1.80);
        MoveToEx(dc, rim_start.x, rim_start.y, null_mut());
        let rim_curve = [
            pawn(-0.31, 1.25),
            pawn(-0.61, 0.62),
            pawn(-0.74, 0.28),
            pawn(-0.82, -0.02),
            pawn(-0.62, -0.02),
            pawn(-0.52, -0.02),
            pawn(-0.46, 0.28),
            pawn(-0.34, 0.62),
            pawn(-0.14, 1.25),
        ];
        PolyBezierTo(dc, rim_curve.as_ptr(), rim_curve.len() as u32);
        let p_in_top = pawn(-0.14, 1.80);
        LineTo(dc, p_in_top.x, p_in_top.y);
        CloseFigure(dc);
        EndPath(dc);
        SetDCBrushColor(dc, rim_hi);
        FillPath(dc);

        // Right-side form shadow crescent.
        let shadow_cres = if is_dark {
            lerp_color(pawn_body, rgb(0x6b6458), 0.30)
        } else {
            lerp_color(pawn_body, rgb(0x0c0b09), 0.45)
        };
        BeginPath(dc);
        let sh_start = pawn(0.30, 1.80);
        MoveToEx(dc, sh_start.x, sh_start.y, null_mut());
        let sh_curve = [
            pawn(0.31, 1.25),
            pawn(0.61, 0.62),
            pawn(0.74, 0.28),
            pawn(0.82, -0.02),
            pawn(0.62, -0.02),
            pawn(0.50, -0.02),
            pawn(0.45, 0.28),
            pawn(0.33, 0.62),
            pawn(0.14, 1.25),
        ];
        PolyBezierTo(dc, sh_curve.as_ptr(), sh_curve.len() as u32);
        let sh_in_top = pawn(0.14, 1.80);
        LineTo(dc, sh_in_top.x, sh_in_top.y);
        CloseFigure(dc);
        EndPath(dc);
        SetDCBrushColor(dc, shadow_cres);
        FillPath(dc);

        // Warm lower-skirt ambient amber bounce reflection while charging or on a combo streak.
        let bounce_t = charge_t.max(if self.combo_streak >= 2 { 0.45 } else { 0.0 });
        if bounce_t > 0.04 {
            let bounce_col = lerp_color(
                pawn_body,
                AMBER,
                (if is_dark { 0.34 } else { 0.42 }) * bounce_t,
            );
            let b_pts = [
                pawn(-0.74, 0.02),
                pawn(0.74, 0.02),
                pawn(0.64, 0.22),
                pawn(-0.64, 0.22),
            ];
            face(&b_pts, bounce_col);
        }

        // Precision metallic neck collar ring with specular highlight.
        let collar_col = if charge_t > 0.05 || self.combo_streak >= 2 {
            amber_accent
        } else if is_dark {
            rgb(0xa49c8d)
        } else {
            rgb(0x6e695e)
        };
        let collar_pts = [
            pawn(-0.36, 1.83),
            pawn(0.36, 1.83),
            pawn(0.33, 1.99),
            pawn(-0.33, 1.99),
        ];
        face(&collar_pts, collar_col);
        let collar_hi = [
            pawn(-0.33, 1.85),
            pawn(-0.04, 1.85),
            pawn(-0.04, 1.96),
            pawn(-0.30, 1.96),
        ];
        face(&collar_hi, lerp_color(collar_col, rgb(0xfffefa), 0.42));

        // Spherical ceramic head with bottom-right crescent shadow & dual specular glints.
        let head_c = pawn(0.0, 2.62);
        let head_r = (0.48 * k_size * (1.0 - 0.05 * eff_squash) * scale).round() as i32;
        oval(
            POINT { x: head_c.x - head_r, y: head_c.y - head_r },
            POINT { x: head_c.x + head_r, y: head_c.y + head_r },
            shadow_cres,
        );
        let lit_r = (head_r as f32 * 0.88).round().max(1.0) as i32;
        let lit_off = (head_r as f32 * 0.09).round() as i32;
        oval(
            POINT {
                x: head_c.x - lit_off - lit_r,
                y: head_c.y - lit_off - lit_r,
            },
            POINT {
                x: head_c.x - lit_off + lit_r,
                y: head_c.y - lit_off + lit_r,
            },
            pawn_body,
        );
        if head_r >= 4 {
            // Primary upper-left studio catchlight.
            let gr = (head_r as f32 * 0.24).round().max(1.0) as i32;
            let gx_off = -(head_r as f32 * 0.30).round() as i32;
            let gy_off = -(head_r as f32 * 0.30).round() as i32;
            let glint_col = lerp_color(pawn_body, rgb(0xffffff), if is_dark { 0.72 } else { 0.44 });
            oval(
                POINT {
                    x: head_c.x + gx_off - gr,
                    y: head_c.y + gy_off - gr,
                },
                POINT {
                    x: head_c.x + gx_off + gr,
                    y: head_c.y + gy_off + gr,
                },
                glint_col,
            );
            // Secondary pinpoint ceramic glint + subtle warm rim-bounce.
            if head_r >= 7 {
                let g2 = (head_r as f32 * 0.11).round().max(1.0) as i32;
                let g2x = -(head_r as f32 * 0.06).round() as i32;
                let g2y = -(head_r as f32 * 0.48).round() as i32;
                oval(
                    POINT {
                        x: head_c.x + g2x - g2,
                        y: head_c.y + g2y - g2,
                    },
                    POINT {
                        x: head_c.x + g2x + g2,
                        y: head_c.y + g2y + g2,
                    },
                    lerp_color(pawn_body, rgb(0xffffff), if is_dark { 0.88 } else { 0.62 }),
                );
            }
        }
    }
}
fn ribbon_normal(pts: &[(f32, f32)], idx: usize) -> Option<(f32, f32)> {
    let n = pts.len();
    if n < 2 || idx >= n {
        return None;
    }
    let (tx, ty) = if idx == 0 {
        (pts[1].0 - pts[0].0, pts[1].1 - pts[0].1)
    } else if idx + 1 == n {
        (pts[n - 1].0 - pts[n - 2].0, pts[n - 1].1 - pts[n - 2].1)
    } else {
        let ax = pts[idx + 1].0 - pts[idx - 1].0;
        let ay = pts[idx + 1].1 - pts[idx - 1].1;
        if ax * ax + ay * ay > 1e-4 {
            (ax, ay)
        } else {
            (pts[idx].0 - pts[idx - 1].0, pts[idx].1 - pts[idx - 1].1)
        }
    };
    let len = tx.hypot(ty);
    if !len.is_finite() || len < 1e-4 {
        None
    } else {
        Some((-ty / len, tx / len))
    }
}

/// Renders a smoothly tapered anti-aliased ribbon using stock `DC_BRUSH`/`DC_PEN` quad strips
/// plus circular joint caps (0 GDI pen allocations per frame).
#[allow(clippy::too_many_arguments)]
unsafe fn fill_tapered_ribbon(
    dc: HDC,
    pts: &[(f32, f32)],
    base_col: u32,
    tip_col: u32,
    stage_floor: u32,
    half_w_start: f32,
    half_w_end: f32,
    alpha_scale: f32,
    alpha_floor: f32,
    power: f32,
    tip_warm_boost: f32,
) {
    let n = pts.len();
    if n < 2 || !alpha_scale.is_finite() || alpha_scale <= 0.005 {
        return;
    }
    SelectObject(dc, GetStockObject(DC_PEN));
    SelectObject(dc, GetStockObject(DC_BRUSH));
    let inv_n = 1.0 / (n - 1) as f32;
    let mut drew_first = false;
    for idx in 1..n {
        let p0 = pts[idx - 1];
        let p1 = pts[idx];
        if !p0.0.is_finite() || !p0.1.is_finite() || !p1.0.is_finite() || !p1.1.is_finite() {
            continue;
        }
        let dx = p1.0 - p0.0;
        let dy = p1.1 - p0.1;
        let seg_len = dx.hypot(dy);
        if !seg_len.is_finite() || seg_len < 0.25 {
            continue;
        }
        let seg_n = (-dy / seg_len, dx / seg_len);
        let n0 = ribbon_normal(pts, idx - 1)
            .filter(|&(nx, ny)| nx * seg_n.0 + ny * seg_n.1 > 0.15)
            .unwrap_or(seg_n);
        let n1 = ribbon_normal(pts, idx)
            .filter(|&(nx, ny)| nx * seg_n.0 + ny * seg_n.1 > 0.15)
            .unwrap_or(seg_n);

        let frac0 = (idx - 1) as f32 * inv_n;
        let frac1 = idx as f32 * inv_n;
        let frac_mid = 0.5 * (frac0 + frac1);
        let r0 = (half_w_start + (half_w_end - half_w_start) * frac0).max(0.35);
        let r1 = (half_w_start + (half_w_end - half_w_start) * frac1).max(0.35);

        let f_pow = safe_powf(frac_mid, power);
        let target = if tip_warm_boost > 0.0 {
            lerp_color(base_col, tip_col, (tip_warm_boost * frac_mid * frac_mid).clamp(0.0, 1.0))
        } else {
            base_col
        };
        let blend = ((alpha_floor + (1.0 - alpha_floor) * f_pow) * alpha_scale).clamp(0.0, 1.0);
        let col = lerp_color(stage_floor, target, blend);
        SetDCPenColor(dc, col);
        SetDCBrushColor(dc, col);

        if !drew_first {
            drew_first = true;
            let cap0 = r0.round() as i32;
            if cap0 >= 1 {
                let c0x = p0.0.round() as i32;
                let c0y = p0.1.round() as i32;
                Ellipse(dc, c0x - cap0, c0y - cap0, c0x + cap0 + 1, c0y + cap0 + 1);
            }
        }
        let quad = [
            POINT {
                x: (p0.0 + n0.0 * r0).round() as i32,
                y: (p0.1 + n0.1 * r0).round() as i32,
            },
            POINT {
                x: (p1.0 + n1.0 * r1).round() as i32,
                y: (p1.1 + n1.1 * r1).round() as i32,
            },
            POINT {
                x: (p1.0 - n1.0 * r1).round() as i32,
                y: (p1.1 - n1.1 * r1).round() as i32,
            },
            POINT {
                x: (p0.0 - n0.0 * r0).round() as i32,
                y: (p0.1 - n0.1 * r0).round() as i32,
            },
        ];
        Polygon(dc, quad.as_ptr(), 4);
        let cap1 = r1.round() as i32;
        if cap1 >= 1 {
            let c1x = p1.0.round() as i32;
            let c1y = p1.1.round() as i32;
            Ellipse(dc, c1x - cap1, c1y - cap1, c1x + cap1 + 1, c1y + cap1 + 1);
        }
    }
}

fn with_wide_scratch<R>(s: &str, f: impl FnOnce(&[u16]) -> R) -> R {
    let mut buf = WIDE_SCRATCH.take();
    buf.clear();
    buf.extend(s.encode_utf16());
    buf.push(0);
    let result = f(&buf);
    WIDE_SCRATCH.set(buf);
    result
}

pub unsafe fn fill(dc: HDC, r: RECT, color: u32) {
    SetDCBrushColor(dc, color);
    FillRect(dc, &r, GetStockObject(DC_BRUSH));
}
unsafe fn text_size(dc: HDC, font: HFONT, text: &[u16]) -> SIZE {
    let old = SelectObject(dc, font);
    let mut size = SIZE::default();
    GetTextExtentPoint32W(dc, text.as_ptr(), (text.len() - 1) as i32, &mut size);
    SelectObject(dc, old);
    size
}

unsafe fn label(dc: HDC, r: RECT, font: HFONT, color: u32, s: &str, align: u32) {
    with_wide_scratch(s, |w| label_wide(dc, r, font, color, w, align));
}

unsafe fn label_wide(dc: HDC, mut r: RECT, font: HFONT, color: u32, s: &[u16], align: u32) {
    let old = SelectObject(dc, font);
    SetBkMode(dc, TRANSPARENT as i32);
    SetTextColor(dc, color);
    DrawTextW(
        dc,
        s.as_ptr(),
        (s.len() - 1) as i32,
        &mut r,
        align | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS | DT_NOPREFIX,
    );
    SelectObject(dc, old);
}

// Own the bitmap and its selection in the memory DC as a single resource.
#[derive(Default)]
pub(crate) struct Surface {
    pub(crate) dc: HDC,
    bmp: HBITMAP,
    old: HGDIOBJ,
    pub(crate) bits: *mut u32,
    pub(crate) w: i32,
    pub(crate) h: i32,
}

impl Drop for Surface {
    fn drop(&mut self) {
        unsafe {
            if !self.old.is_null() {
                SelectObject(self.dc, self.old);
            }
            if !self.dc.is_null() {
                DeleteDC(self.dc);
            }
            if !self.bmp.is_null() {
                DeleteObject(self.bmp);
            }
        }
    }
}

impl Surface {
    unsafe fn allocate(
        &mut self,
        ref_dc: HDC,
        w: i32,
        h: i32,
        bitmap: impl FnOnce(HDC, &mut *mut u32) -> HBITMAP,
    ) -> bool {
        *self = Self::default();
        let mut next = Self {
            dc: CreateCompatibleDC(ref_dc),
            w,
            h,
            ..Self::default()
        };
        if next.dc.is_null() {
            return false;
        }
        next.bmp = bitmap(next.dc, &mut next.bits);
        if next.bmp.is_null() {
            return false;
        }
        let old = SelectObject(next.dc, next.bmp);
        if old.is_null() || old as isize == -1 {
            return false;
        }
        next.old = old;
        *self = next;
        true
    }

    unsafe fn backbuffer(&mut self, dc: HDC, w: i32, h: i32) -> Option<HDC> {
        if w > self.w || h > self.h {
            // One scratch surface also serves all the smaller child controls.
            let w = self.w.max((w + 127) & !127);
            let h = self.h.max((h + 127) & !127);
            self.allocate(dc, w, h, |_, _| CreateCompatibleBitmap(dc, w, h));
        }
        (!self.dc.is_null()).then_some(self.dc)
    }

    pub(crate) unsafe fn ensure(&mut self, dc: HDC, w: i32, h: i32) -> bool {
        if (self.w, self.h) == (w, h) {
            return true;
        }
        // Live resizing uses the previous output, so only allocate the settled size.
        let bmi = BITMAPINFO {
            bmiHeader: BITMAPINFOHEADER {
                biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                biWidth: w,
                biHeight: -h,
                biPlanes: 1,
                biBitCount: 32,
                biCompression: BI_RGB,
                ..Default::default()
            },
            ..Default::default()
        };
        self.allocate(dc, w, h, |mem, pixels| {
            let mut bits = null_mut();
            let bmp = CreateDIBSection(mem, &bmi, DIB_RGB_COLORS, &mut bits, null_mut(), 0);
            *pixels = bits.cast();
            if bits.is_null() && !bmp.is_null() {
                DeleteObject(bmp);
                return null_mut();
            }
            bmp
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct DiagramCacheKey {
    w: i32,
    h: i32,
    scale: u32,
    panel: u32,
    ink: u32,
    entry: u32,
    along: u32,
    lift: u32,
    squash: u32,
    lean: u32,
    tilt: u32,
    tile_dip: u32,
    camera: u32,
    target_tile: i32,
    flight_progress: u32,
    landing_energy: u32,
    motion: bool,
    stage_alert: bool,
    combo_streak: u32,
    combo_badge: u32,
    charging: u32,
    spot_x: u32,
    spot_y: u32,
    tile_specs_fp: u64,
    target_size_bits: u32,
}

#[allow(clippy::too_many_arguments)]
fn build_diagram_cache_key(
    px_w: i32,
    px_h: i32,
    scale: f32,
    colors: Colors,
    entry: f32,
    pose: Pose,
    motion: bool,
    stage_alert: bool,
    combo_streak: u32,
    combo_badge: f32,
    charging: f32,
    stage_spot: (f32, f32),
    tile_specs_fp: u64,
    target_size: f32,
    ripple_active: bool,
) -> Option<DiagramCacheKey> {
    let charge_active = charging > 0.02;
    let bypass = motion && (ripple_active || charge_active);
    (!bypass).then_some(DiagramCacheKey {
        w: px_w,
        h: px_h,
        scale: scale.to_bits(),
        panel: colors.panel,
        ink: colors.ink,
        entry: entry.to_bits(),
        along: pose.along.to_bits(),
        lift: pose.lift.to_bits(),
        squash: pose.squash.to_bits(),
        lean: pose.lean.to_bits(),
        tilt: pose.tilt.to_bits(),
        tile_dip: pose.tile_dip.to_bits(),
        camera: pose.camera.to_bits(),
        target_tile: pose.target_tile,
        flight_progress: pose.flight_progress.to_bits(),
        landing_energy: pose.landing_energy.to_bits(),
        motion,
        stage_alert,
        combo_streak,
        combo_badge: combo_badge.to_bits(),
        charging: charging.to_bits(),
        spot_x: stage_spot.0.to_bits(),
        spot_y: stage_spot.1.to_bits(),
        tile_specs_fp,
        target_size_bits: target_size.to_bits(),
    })
}

#[inline]
fn colorref_to_dib_rgb(c: u32) -> (i32, i32, i32) {
    let r = (c & 0xff) as i32;
    let g = ((c >> 8) & 0xff) as i32;
    let b = ((c >> 16) & 0xff) as i32;
    (r, g, b)
}

const BAYER4: [i32; 16] = [0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5];

#[derive(Clone, Copy, PartialEq, Eq)]
struct BackdropKey {
    w: i32,
    h: i32,
    panel: u32,
    stage_alert: bool,
}

#[derive(Default)]
struct DiagramBuffer {
    ss: Surface,
    out: Surface,
    out_w: i32,
    out_h: i32,
    cache: Option<DiagramCacheKey>,
    prewarmed_frame: Option<(Instant, i32, i32, bool, u64, u32)>,
    last_dark: bool,
    backdrop_key: Option<BackdropKey>,
    backdrop_1x: Vec<u32>,
}

#[inline]
fn expand_2x_row_scalar(src: &[u32], dst0: &mut [u32], dst1: &mut [u32]) {
    let (d0, _) = dst0.as_chunks_mut::<2>();
    let (d1, _) = dst1.as_chunks_mut::<2>();
    for (&px, (o0, o1)) in src.iter().zip(d0.iter_mut().zip(d1.iter_mut())) {
        *o0 = [px, px];
        *o1 = [px, px];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn expand_2x_row_avx2(src: &[u32], dst0: &mut [u32], dst1: &mut [u32]) {
    use std::arch::x86_64::*;
    let w = src.len();
    let mut x = 0usize;
    while x + 8 <= w {
        let v = _mm256_loadu_si256(src.as_ptr().add(x).cast());
        let lo = _mm256_unpacklo_epi32(v, v);
        let hi = _mm256_unpackhi_epi32(v, v);
        let out0 = _mm256_permute2x128_si256::<0x20>(lo, hi);
        let out1 = _mm256_permute2x128_si256::<0x31>(lo, hi);
        let x2 = 2 * x;
        _mm256_storeu_si256(dst0.as_mut_ptr().add(x2).cast(), out0);
        _mm256_storeu_si256(dst0.as_mut_ptr().add(x2 + 8).cast(), out1);
        _mm256_storeu_si256(dst1.as_mut_ptr().add(x2).cast(), out0);
        _mm256_storeu_si256(dst1.as_mut_ptr().add(x2 + 8).cast(), out1);
        x += 8;
    }
    if x < w {
        expand_2x_row_scalar(&src[x..], &mut dst0[2 * x..], &mut dst1[2 * x..]);
    }
}

#[inline]
fn expand_2x_row(src: &[u32], dst0: &mut [u32], dst1: &mut [u32]) {
    let need = src.len() * 2;
    assert!(dst0.len() >= need && dst1.len() >= need);
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 support and slice bounds verified above.
        unsafe {
            expand_2x_row_avx2(src, dst0, dst1);
        }
        return;
    }
    expand_2x_row_scalar(src, dst0, dst1);
}

#[inline]
fn downsample_2x_row_scalar(r0: &[u32], r1: &[u32], dst: &mut [u32]) {
    let (c0s, _) = r0.as_chunks::<2>();
    let (c1s, _) = r1.as_chunks::<2>();
    for ((c0, c1), out) in c0s.iter().zip(c1s.iter()).zip(dst.iter_mut()) {
        let p00 = c0[0];
        let p01 = c0[1];
        let p10 = c1[0];
        let p11 = c1[1];
        let rb = ((p00 & 0x00ff_00ff)
            + (p01 & 0x00ff_00ff)
            + (p10 & 0x00ff_00ff)
            + (p11 & 0x00ff_00ff)
            + 0x0002_0002)
            >> 2;
        let g = (((p00 >> 8) & 0x0000_00ff)
            + ((p01 >> 8) & 0x0000_00ff)
            + ((p10 >> 8) & 0x0000_00ff)
            + ((p11 >> 8) & 0x0000_00ff)
            + 2)
            >> 2;
        *out = (rb & 0x00ff_00ff) | ((g & 0x0000_00ff) << 8);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn downsample_2x_row_avx2(r0: &[u32], r1: &[u32], dst: &mut [u32]) {
    use std::arch::x86_64::*;
    // Pair neighboring B, G and R bytes. The two ignored alpha bytes contribute zero.
    let pairs = _mm256_setr_epi8(
        0, 4, 1, 5, 2, 6, -1, -1, 8, 12, 9, 13, 10, 14, -1, -1,
        0, 4, 1, 5, 2, 6, -1, -1, 8, 12, 9, 13, 10, 14, -1, -1,
    );
    let sum = |src: *const u32| {
        let pixels = _mm256_loadu_si256(src.cast());
        _mm256_maddubs_epi16(_mm256_shuffle_epi8(pixels, pairs), _mm256_set1_epi8(1))
    };
    let average = |i: usize| {
        let total = _mm256_add_epi16(sum(r0.as_ptr().add(i)), sum(r1.as_ptr().add(i)));
        _mm256_srli_epi16::<2>(_mm256_add_epi16(total, _mm256_set1_epi16(2)))
    };
    let mut x = 0;
    while x + 8 <= dst.len() {
        let packed = _mm256_packus_epi16(average(2 * x), average(2 * x + 8));
        let pixels = _mm256_permute4x64_epi64::<0xd8>(packed);
        _mm256_storeu_si256(dst.as_mut_ptr().add(x).cast(), pixels);
        x += 8;
    }
    if x < dst.len() {
        downsample_2x_row_scalar(&r0[2 * x..], &r1[2 * x..], &mut dst[x..]);
    }
}

#[inline]
fn downsample_2x_row(r0: &[u32], r1: &[u32], dst: &mut [u32]) {
    let need = dst.len() * 2;
    assert!(r0.len() >= need && r1.len() >= need);
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 support and slice bounds verified above.
        unsafe {
            downsample_2x_row_avx2(r0, r1, dst);
        }
        return;
    }
    downsample_2x_row_scalar(r0, r1, dst);
}

/// Pre-aligned stage capacity so `ss` (2x) is 1024-aligned width, 512-aligned height (min 1024x512).
fn grow_capacity_stage(w: i32, h: i32) -> (i32, i32) {
    ((w + 511) & !511, (h + 255) & !255)
}

impl DiagramBuffer {
    fn release_scratch(&mut self) {
        self.ss = Surface::default();
        self.backdrop_1x = Vec::new();
        self.backdrop_key = None;
    }

    unsafe fn ensure(&mut self, dc: HDC, w: i32, h: i32) -> Option<(HDC, HDC)> {
        self.cache = None;
        self.prewarmed_frame = None;
        let area_req = (w as i64) * (h as i64);
        let area_cap = (self.out.w as i64) * (self.out.h as i64);
        let (cw, ch) = if w > self.out.w || h > self.out.h || area_req * 4 < area_cap {
            grow_capacity_stage(w, h)
        } else {
            (self.out.w, self.out.h)
        };
        if !self.ss.ensure(dc, cw * 2, ch * 2) || !self.out.ensure(dc, cw, ch) {
            self.out_w = 0;
            self.out_h = 0;
            return None;
        }
        self.out_w = w;
        self.out_h = h;
        Some((self.ss.dc, self.out.dc))
    }

    fn build_static_backdrop_1x(&mut self, px_w: i32, px_h: i32, c: Colors, stage_alert: bool) {
        let w_u = px_w as usize;
        let h_u = px_h as usize;
        self.backdrop_1x.clear();
        // A notice animates the height by a few rows. Leave room for that motion
        // on growth without doubling a full backdrop or zeroing pixels we replace.
        let capacity = self.backdrop_1x.capacity();
        if w_u * h_u > capacity {
            self.backdrop_1x.reserve_exact((w_u * h_u).max(capacity + capacity / 8));
        }

        let is_dark = is_dark_colors(c);
        // Studio cyclorama: recessed warm obsidian in dark mode, warm vellum-to-alabaster in light mode.
        let (br, bg, bb) = if is_dark {
            colorref_to_dib_rgb(rgb(0x1b1916))
        } else {
            colorref_to_dib_rgb(rgb(0xf3efe4))
        };
        let (sr, sg, sb) = if is_dark {
            colorref_to_dib_rgb(lerp_color(c.chip, AMBER, 0.14))
        } else {
            colorref_to_dib_rgb(rgb(0xfffef8))
        };
        let (vr, vg, vb) = if is_dark {
            colorref_to_dib_rgb(rgb(0x0c0b09))
        } else {
            colorref_to_dib_rgb(rgb(0xd9d1bf))
        };
        let (hr, hg, hb) = if is_dark {
            colorref_to_dib_rgb(rgb(0x12110f))
        } else {
            colorref_to_dib_rgb(rgb(0xe6dfd0))
        };
        let (alr, alg, alb) = colorref_to_dib_rgb(ALERT);

        let spot_peak = if is_dark { 104 } else { 88 };
        let vig_peak = if is_dark { 118 } else { 96 };
        let alert_peak = if stage_alert {
            if is_dark { 24 } else { 16 }
        } else {
            0
        };

        let spot_cx = (px_w as f32 * if is_dark { 0.44 } else { 0.42 }).round() as i64;
        let spot_cy = (px_h as f32 * if is_dark { 0.48 } else { 0.44 }).round() as i64;
        let spot_rx = (px_w as f32 * 0.50).max(8.0);
        let spot_ry = (px_h as f32 * 0.54).max(8.0);
        let spot_inv_rx2 = ((256.0 * 65536.0) / (spot_rx * spot_rx)).round().max(1.0) as i64;
        let spot_inv_ry2 = ((256.0 * 65536.0) / (spot_ry * spot_ry)).round().max(1.0) as i64;

        let vig_cx = (px_w / 2) as i64;
        let vig_cy = (px_h / 2) as i64;
        let vig_rx = (px_w as f32 * 0.56).max(8.0);
        let vig_ry = (px_h as f32 * 0.56).max(8.0);
        let vig_inv_rx2 = ((256.0 * 65536.0) / (vig_rx * vig_rx)).round().max(1.0) as i64;
        let vig_inv_ry2 = ((256.0 * 65536.0) / (vig_ry * vig_ry)).round().max(1.0) as i64;

        let horizon_y = (px_h as f32 * 0.30).round() as i64;
        let horizon_span = (px_h as f32 * 0.10).max(4.0) as i64;

        for y in 0..h_u {
            let yi = y as i64;
            let row_bayer = (y & 3) * 4;

            let dy_s = yi - spot_cy;
            let sy_term = dy_s * dy_s * spot_inv_ry2;

            let dy_v = yi - vig_cy;
            let vy_term = dy_v * dy_v * vig_inv_ry2;

            let upper_w = if yi < horizon_y && horizon_y > 0 {
                let f = ((horizon_y - yi) * 256 / horizon_y).clamp(0, 256) as i32;
                (f * if is_dark { 155 } else { 138 }) >> 8
            } else {
                0
            };

            let alert_h_w = if alert_peak > 0 {
                let dist = (yi - horizon_y).abs();
                if dist < horizon_span {
                    let f = ((horizon_span - dist) * 256 / horizon_span).clamp(0, 256) as i32;
                    (((f * f) >> 8) * alert_peak) >> 8
                } else {
                    0
                }
            } else {
                0
            };

            let base_r = (br << 8) + (hr - br) * upper_w;
            let base_g = (bg << 8) + (hg - bg) * upper_w;
            let base_b = (bb << 8) + (hb - bb) * upper_w;

            self.backdrop_1x.extend((0..w_u).map(|x| {
                let xi = x as i64;
                let mut r_q8 = base_r;
                let mut g_q8 = base_g;
                let mut b_q8 = base_b;

                let dx_s = xi - spot_cx;
                let s_u2 = ((dx_s * dx_s * spot_inv_rx2 + sy_term) >> 16) as i32;
                if s_u2 < 256 {
                    let f = 256 - s_u2;
                    let sw_val = (((f * f) >> 8) * spot_peak) >> 8;
                    r_q8 += (sr - br) * sw_val;
                    g_q8 += (sg - bg) * sw_val;
                    b_q8 += (sb - bb) * sw_val;
                }

                let dx_v = xi - vig_cx;
                let v_u2 = ((dx_v * dx_v * vig_inv_rx2 + vy_term) >> 16) as i32;
                if v_u2 > 90 {
                    let vt = ((v_u2 - 90).min(320) * 205) >> 8;
                    let vw = (((vt * vt) >> 8) * vig_peak) >> 8;
                    r_q8 += (vr - br) * vw;
                    g_q8 += (vg - bg) * vw;
                    b_q8 += (vb - bb) * vw;
                }

                if alert_peak > 0 {
                    let rim_w = if v_u2 > 140 {
                        let rt = ((v_u2 - 140).min(270) * 243) >> 8;
                        (rt * alert_peak) >> 8
                    } else {
                        0
                    };
                    let aw = alert_h_w.max(rim_w);
                    if aw > 0 {
                        r_q8 += (alr - br) * aw;
                        g_q8 += (alg - bg) * aw;
                        b_q8 += (alb - bb) * aw;
                    }
                }

                let dither = BAYER4[row_bayer + (x & 3)] << 4;
                let rr = ((r_q8 + dither) >> 8) as u32;
                let gg = ((g_q8 + dither) >> 8) as u32;
                let bb_u = ((b_q8 + dither) >> 8) as u32;
                (rr << 16) | (gg << 8) | bb_u
            }));
        }

        self.backdrop_key = Some(BackdropKey {
            w: px_w,
            h: px_h,
            panel: c.panel,
            stage_alert,
        });
    }
    #[allow(clippy::too_many_arguments)]
    unsafe fn shade_backdrop(
        &mut self,
        px_w: i32,
        px_h: i32,
        c: Colors,
        pawn_fx: f32,
        pawn_fy: f32,
        bloom_strength: f32,
        stage_alert: bool,
    ) {
        let key = BackdropKey {
            w: px_w,
            h: px_h,
            panel: c.panel,
            stage_alert,
        };
        if self.backdrop_key != Some(key) {
            self.build_static_backdrop_1x(px_w, px_h, c, stage_alert);
        }

        let w_u = px_w as usize;
        let h_u = px_h as usize;
        let stride = self.ss.w as usize;
        let is_dark = is_dark_colors(c);
        let (br, bg, bb) = if is_dark {
            colorref_to_dib_rgb(rgb(0x1b1916))
        } else {
            colorref_to_dib_rgb(rgb(0xf3efe4))
        };
        let (blr, blg, blb) = if is_dark {
            colorref_to_dib_rgb(AMBER)
        } else {
            colorref_to_dib_rgb(lerp_color(accent_amber(c), rgb(0xffd27a), 0.35))
        };
        let dr_b = blr - br;
        let dg_b = blg - bg;
        let db_b = blb - bb;

        let eff_bloom = bloom_strength
            .clamp(0.0, 1.0)
            .max(if is_dark { 0.22 } else { 0.16 });
        let bloom_peak = ((if is_dark { 42.0 } else { 28.0 }) * eff_bloom).round() as i32;

        let bloom_cx = (pawn_fx * px_w as f32).round() as i32;
        let bloom_cy = (pawn_fy * px_h as f32).round() as i32;
        let bloom_rx = (px_w as f32 * 0.18).max(6.0);
        let bloom_ry = (px_h as f32 * 0.20).max(6.0);
        let bloom_inv_rx2 = ((256.0 * 65536.0) / (bloom_rx * bloom_rx)).round() as i32;
        let bloom_inv_ry2 = ((256.0 * 65536.0) / (bloom_ry * bloom_ry)).round() as i32;
        let bloom_rx_i = bloom_rx.ceil() as i32;
        let bloom_ry_i = bloom_ry.ceil() as i32;

        let by0 = (bloom_cy - bloom_ry_i).clamp(0, px_h) as usize;
        let by1 = (bloom_cy + bloom_ry_i + 1).clamp(0, px_h) as usize;
        let bx0 = (bloom_cx - bloom_rx_i).clamp(0, px_w) as usize;
        let bx1 = (bloom_cx + bloom_rx_i + 1).clamp(0, px_w) as usize;
        // Both palettes leave room for the peak tint in each channel, so a signed
        // RGB offset can be added to each pixel without carrying into its neighbor.
        let light = std::array::from_fn::<_, 257, _>(|u2| {
            let f = 256 - u2 as i32;
            let bw = (((f * f) >> 8) * bloom_peak) >> 8;
            let dr = (dr_b * bw + 128) >> 8;
            let dg = (dg_b * bw + 128) >> 8;
            let db = (db_b * bw + 128) >> 8;
            (dr << 16) + (dg << 8) + db
        });

        let pixels = std::slice::from_raw_parts_mut(self.ss.bits, 2 * stride * h_u);
        let rows = self.backdrop_1x.chunks_exact(w_u).zip(pixels.chunks_exact_mut(2 * stride));
        for (y, (src, pair)) in rows.enumerate() {
            let (dst0, dst1) = pair.split_at_mut(stride);
            if (by0..by1).contains(&y) {
                expand_2x_row(&src[..bx0], &mut dst0[..2 * bx0], &mut dst1[..2 * bx0]);
                let dy = y as i32 - bloom_cy;
                let y2 = dy * dy * bloom_inv_ry2;
                let (top, _) = dst0[2 * bx0..2 * bx1].as_chunks_mut::<2>();
                let (bottom, _) = dst1[2 * bx0..2 * bx1].as_chunks_mut::<2>();
                for (i, (&px, (a, b))) in src[bx0..bx1]
                    .iter()
                    .zip(top.iter_mut().zip(bottom))
                    .enumerate()
                {
                    let dx = (bx0 + i) as i32 - bloom_cx;
                    let u2 = (dx * dx * bloom_inv_rx2 + y2) >> 16;
                    let lit = px.wrapping_add_signed(light[u2.min(256) as usize]);
                    *a = [lit; 2];
                    *b = [lit; 2];
                }
                expand_2x_row(
                    &src[bx1..],
                    &mut dst0[2 * bx1..2 * w_u],
                    &mut dst1[2 * bx1..2 * w_u],
                );
            } else {
                expand_2x_row(src, &mut dst0[..2 * w_u], &mut dst1[..2 * w_u]);
            }
        }
    }

    unsafe fn downsample_2x(&mut self) {
        let (w, h) = (self.out_w as usize, self.out_h as usize);
        let out_stride = self.out.w as usize;
        let ss_stride = self.ss.w as usize;
        if w == 0 || h == 0 || w > out_stride || 2 * w > ss_stride || h > self.out.h as usize {
            return;
        }
        GdiFlush();
        let src = std::slice::from_raw_parts(self.ss.bits, 2 * ss_stride * h);
        let dst = std::slice::from_raw_parts_mut(self.out.bits, out_stride * h);
        for (pair, row) in src
            .chunks_exact(2 * ss_stride)
            .zip(dst.chunks_exact_mut(out_stride))
        {
            let (r0, r1) = pair.split_at(ss_stride);
            downsample_2x_row(&r0[..2 * w], &r1[..2 * w], &mut row[..w]);
        }
    }
}

thread_local! {
    static BACKBUF: RefCell<Surface> = RefCell::default();
    static DIAGRAM_BUF: RefCell<DiagramBuffer> = RefCell::default();
    static LEDGER_WBUF: RefCell<Vec<u16>> = const { RefCell::new(Vec::new()) };
    static WIDE_SCRATCH: RefCell<Vec<u16>> = const { RefCell::new(Vec::new()) };
}

pub fn release_buffers() {
    BACKBUF.take();
    DIAGRAM_BUF.take();
    WIDE_SCRATCH.take();
}

// The last rendered image remains available for drag and resize.
pub fn idle() {
    BACKBUF.take();
    DIAGRAM_BUF.with_borrow_mut(DiagramBuffer::release_scratch);
}

/// Render the animated stage before waiting for the next compositor tick.
pub unsafe fn prewarm_diagram(hwnd: HWND) {
    SCENE.with_borrow(|s| {
        let Some(s) = s else { return };
        if s.fast_resize {
            return;
        }
        let dc = GetDC(hwnd);
        if dc.is_null() {
            return;
        }
        let (_, amount, pose) = s.stage_frame();
        s.draw_diagram_aa(dc, amount, pose, true);
        ReleaseDC(hwnd, dc);
    });
}

unsafe fn fill_card_softbox_apron(
    dc: HDC,
    card_px: RECT,
    clip_r: RECT,
    layout: Layout,
    c: Colors,
    is_activity: bool,
) {
    let cw = (card_px.right - card_px.left).max(1);
    let ch = (card_px.bottom - card_px.top).max(1);
    if cw <= 8 || ch <= 24 {
        return;
    }
    let is_dark = is_dark_colors(c);
    let apron_h = layout.px(if is_activity { 32 } else { 48 }).min((ch - 6).max(4));
    let band_h = (apron_h / 4).max(1);
    let top_lift = if is_dark { 0.032 } else { 0.50 };
    for b in 0..4 {
        let frac = (4 - b) as f32 / 4.0;
        let by = card_px.top + 2 + b * band_h;
        let bh = if b == 3 {
            (card_px.top + 2 + apron_h - by).max(0)
        } else {
            band_h
        };
        if bh > 0 {
            let band_r = rect(card_px.left + 1, by, (cw - 2).max(1), bh);
            let mut clipped = RECT::default();
            if IntersectRect(&mut clipped, &band_r, &clip_r) != 0 {
                let col = lerp_color(c.panel, rgb(0xfffefa), top_lift * frac * frac);
                fill(dc, clipped, col);
            }
        }
    }
}

unsafe fn with_backbuffer(dc: HDC, r: RECT, mut draw: impl FnMut(HDC)) {
    let (w, h) = (r.right - r.left, r.bottom - r.top);
    if w <= 0 || h <= 0 {
        return;
    }
    let mut copied = false;
    BACKBUF.with(|cell| {
        if let Ok(mut buf) = cell.try_borrow_mut() {
            if let Some(mem) = buf.backbuffer(dc, w, h) {
                let saved = SaveDC(mem);
                if SetWindowOrgEx(mem, r.left, r.top, null_mut()) != 0 {
                    draw(mem);
                    copied = BitBlt(dc, r.left, r.top, w, h, mem, r.left, r.top, SRCCOPY) != 0;
                }
                RestoreDC(mem, saved);
            }
        }
    });
    if !copied {
        draw(dc);
    }
}

unsafe fn paint_region(scene: &Scene, dc: HDC, dirty: RECT) {
    let board = scene.layout.diagram_pixels();
    let diagram_only = !scene.fast_resize
        && dirty.left >= board.left
        && dirty.top >= board.top
        && dirty.right <= board.right
        && dirty.bottom <= board.bottom
        && (board.right - board.left) <= 1600
        && (board.bottom - board.top) <= 1200;
    if diagram_only {
        // DiagramBuffer already renders into its own offscreen DIB and BitBlts atomically;
        // avoid a redundant BACKBUF clear + double BitBlt on every jump/charging frame.
        let (_, amount, pose) = scene.stage_frame();
        let saved = SaveDC(dc);
        IntersectClipRect(dc, dirty.left, dirty.top, dirty.right, dirty.bottom);
        scene.draw_diagram_aa(dc, amount, pose, false);
        RestoreDC(dc, saved);
        return;
    }
    with_backbuffer(dc, dirty, |target| scene.draw(target, dirty));
}

pub unsafe fn paint(hwnd: HWND) {
    // RGNDATA stores an aligned header followed by a variable-length RECT array.
    #[repr(C)]
    #[derive(Default)]
    struct PaintRegion {
        header: RGNDATAHEADER,
        rects: [RECT; 16],
    }
    let mut region = PaintRegion::default();
    let mut disjoint = &[][..];
    let rgn = CreateRectRgn(0, 0, 0, 0);
    if !rgn.is_null() {
        if GetUpdateRgn(hwnd, rgn, 0) == COMPLEXREGION
            && GetRegionData(
                rgn,
                std::mem::size_of::<PaintRegion>() as u32,
                std::ptr::from_mut(&mut region).cast(),
            ) != 0
        {
            let count = (region.header.nCount as usize).min(region.rects.len());
            if count >= 2 {
                disjoint = &region.rects[..count];
            }
        }
        DeleteObject(rgn);
    }
    let mut ps = PAINTSTRUCT::default();
    let dc = BeginPaint(hwnd, &mut ps);
    SCENE.with_borrow(|s| {
        if let Some(s) = s {
            paint_regions(s, dc, ps.rcPaint, disjoint);
        }
    });
    EndPaint(hwnd, &ps);
}

// All rectangles in one paint share the same prepared animation frame.
unsafe fn paint_regions(scene: &Scene, dc: HDC, dirty: RECT, disjoint: &[RECT]) {
    if disjoint.is_empty() {
        paint_region(scene, dc, dirty);
    } else {
        for &r in disjoint {
            let mut clipped = RECT::default();
            if IntersectRect(&mut clipped, &r, &dirty) != 0 {
                paint_region(scene, dc, clipped);
            }
        }
    }
    DIAGRAM_BUF.with_borrow_mut(|buf| buf.prewarmed_frame = None);
}

unsafe fn chamfered_polygon(dc: HDC, r: RECT, cut: i32, fill_color: u32, stroke_color: u32) {
    let pts = [
        POINT {
            x: r.left,
            y: r.top,
        },
        POINT {
            x: r.right - 1,
            y: r.top,
        },
        POINT {
            x: r.right - 1,
            y: r.bottom - cut,
        },
        POINT {
            x: r.right - cut,
            y: r.bottom - 1,
        },
        POINT {
            x: r.left,
            y: r.bottom - 1,
        },
    ];
    SelectObject(dc, GetStockObject(DC_PEN));
    SelectObject(dc, GetStockObject(DC_BRUSH));
    SetDCBrushColor(dc, fill_color);
    SetDCPenColor(dc, stroke_color);
    Polygon(dc, pts.as_ptr(), 5);
}

unsafe fn chamfered_outline(dc: HDC, r: RECT, cut: i32, stroke_color: u32) {
    if r.right - r.left < 3 || r.bottom - r.top < 3 {
        return;
    }
    let cut = cut
        .min((r.right - r.left) / 3)
        .min((r.bottom - r.top) / 3)
        .max(1);
    let pts = [
        POINT { x: r.left, y: r.top },
        POINT { x: r.right - 1, y: r.top },
        POINT { x: r.right - 1, y: r.bottom - cut },
        POINT { x: r.right - cut, y: r.bottom - 1 },
        POINT { x: r.left, y: r.bottom - 1 },
    ];
    SelectObject(dc, GetStockObject(DC_PEN));
    SelectObject(dc, GetStockObject(HOLLOW_BRUSH));
    SetDCPenColor(dc, stroke_color);
    Polygon(dc, pts.as_ptr(), 5);
    SelectObject(dc, GetStockObject(DC_BRUSH));
}

const ODS_NOFOCUSRECT: u32 = 0x0200;

unsafe fn draw_top_specular(
    dc: HDC,
    r: RECT,
    base: u32,
    is_dark: bool,
    hover: f32,
    cursor_u: f32,
    strength: f32,
) {
    let span = r.right - r.left - 3;
    if span <= 2 || r.bottom - r.top <= 4 || strength <= 0.01 {
        return;
    }
    let base_alpha = (strength * if is_dark { 0.14 + 0.14 * hover } else { 0.56 + 0.16 * hover })
        .clamp(0.0, 0.92);
    let top_hi = lerp_color(base, rgb(0xfffefa), base_alpha);
    fill(dc, rect(r.left + 1, r.top + 1, span, 1), top_hi);
    if hover > 0.02 && span >= 16 {
        let cu = if cursor_u.is_finite() {
            cursor_u.clamp(0.0, 1.0)
        } else {
            0.5
        };
        let half_u = 0.26_f32;
        const STEPS: i32 = 9;
        let peak_tint = if is_dark { rgb(0xffe09a) } else { rgb(0xffffff) };
        let peak_strength = (strength * hover * if is_dark { 0.56 } else { 0.48 }).clamp(0.0, 0.92);
        for i in 0..STEPS {
            let u0 = cu - half_u + (2.0 * half_u) * (i as f32 / STEPS as f32);
            let u1 = cu - half_u + (2.0 * half_u) * ((i + 1) as f32 / STEPS as f32);
            let um = 0.5 * (u0 + u1);
            if um <= 0.0 || um >= 1.0 {
                continue;
            }
            let dist = ((um - cu) / half_u).abs().clamp(0.0, 1.0);
            let bell = (1.0 - dist * dist).powi(2);
            let x0 = r.left + 1 + (u0.clamp(0.0, 1.0) * span as f32).floor() as i32;
            let x1 = r.left + 1 + (u1.clamp(0.0, 1.0) * span as f32).ceil() as i32;
            if x1 > x0 {
                let col = lerp_color(top_hi, peak_tint, peak_strength * bell);
                fill(dc, rect(x0, r.top + 1, x1 - x0, 1), col);
                // Soft cursor-tracking upper glass sheen directly beneath the 1px specular edge.
                if r.bottom - r.top >= 14 {
                    let glass_a = (strength * hover * bell * if is_dark { 0.14 } else { 0.22 })
                        .clamp(0.0, 0.36);
                    if glass_a > 0.02 {
                        let gcol = lerp_color(base, peak_tint, glass_a);
                        fill(dc, rect(x0, r.top + 2, x1 - x0, 2), gcol);
                    }
                }
            }
        }
    }
}

unsafe fn draw_sun_icon(dc: HDC, cx: i32, cy: i32, scale: f32, fg: u32) {
    let core_r = (2.3 * scale).round().max(2.0) as i32;
    let r_in = 3.4 * scale;
    let r_out = 5.0 * scale;
    SelectObject(dc, GetStockObject(DC_PEN));
    SelectObject(dc, GetStockObject(DC_BRUSH));
    SetDCPenColor(dc, fg);
    SetDCBrushColor(dc, fg);
    Ellipse(
        dc,
        cx - core_r,
        cy - core_r,
        cx + core_r + 1,
        cy + core_r + 1,
    );
    for i in 0..8 {
        let ang = i as f32 * (std::f32::consts::FRAC_PI_4);
        let (sa, ca) = ang.sin_cos();
        let x0 = cx + (ca * r_in).round() as i32;
        let y0 = cy + (sa * r_in).round() as i32;
        let x1 = cx + (ca * r_out).round() as i32;
        let y1 = cy + (sa * r_out).round() as i32;
        MoveToEx(dc, x0, y0, null_mut());
        LineTo(dc, x1, y1);
    }
}

unsafe fn draw_moon_icon(dc: HDC, cx: i32, cy: i32, scale: f32, fg: u32, bg_cut: u32) {
    let mr = (4.2 * scale).round().max(3.0) as i32;
    let cut_r = (3.6 * scale).round().max(2.0) as i32;
    let ox = (2.2 * scale).round().max(2.0) as i32;
    let oy = -(1.4 * scale).round().max(1.0) as i32;
    SelectObject(dc, GetStockObject(DC_PEN));
    SelectObject(dc, GetStockObject(DC_BRUSH));
    SetDCPenColor(dc, fg);
    SetDCBrushColor(dc, fg);
    Ellipse(dc, cx - mr, cy - mr, cx + mr + 1, cy + mr + 1);
    SetDCPenColor(dc, bg_cut);
    SetDCBrushColor(dc, bg_cut);
    Ellipse(
        dc,
        cx + ox - cut_r,
        cy + oy - cut_r,
        cx + ox + cut_r + 1,
        cy + oy + cut_r + 1,
    );
}

unsafe fn draw_theme_slider(
    dc: HDC,
    r: RECT,
    s: &Scene,
    off: bool,
    focus: bool,
    input: (f32, f32, f32),
) {
    let (hover, press, cursor_u) = input;
    let c = s.colors;
    let is_dark = is_dark_colors(c);
    let amber = accent_amber(c);
    fill(dc, r, c.header);
    let cut = s.layout.px(10);
    let rest_border = lerp_color(c.rule, c.muted, if is_dark { 0.36 } else { 0.40 });
    let border = if off {
        c.rule
    } else if focus {
        amber
    } else {
        lerp_color(rest_border, amber, 0.72 * hover)
    };
    chamfered_polygon(dc, r, cut, c.track, border);
    // Recessed channel top inner shadow & subtle bottom rim highlight.
    let track_w = r.right - r.left;
    let track_h = r.bottom - r.top;
    if track_w > 6 && track_h > 6 {
        let top_recess = if is_dark {
            rgb(0x0b0a09)
        } else {
            lerp_color(c.track, rgb(0x6e6658), 0.16)
        };
        let bot_catch = if is_dark {
            lerp_color(c.track, rgb(0xfffefa), 0.05)
        } else {
            rgb(0xfffef9)
        };
        fill(dc, rect(r.left + 1, r.top + 1, track_w - 3, 1), top_recess);
        fill(
            dc,
            rect(r.left + 1, r.bottom - 2, (track_w - cut - 1).max(2), 1),
            bot_catch,
        );
    }

    let pad = s.layout.px(3);
    let inner_w = track_w - 2 * pad;
    let inner_h = track_h - 2 * pad;
    if inner_w <= 4 || inner_h <= 4 {
        return;
    }

    let base_tw = inner_w / 2;
    let cx0 = r.left + pad + inner_w / 4;
    let cx1 = r.left + pad + 3 * inner_w / 4;
    let vel = if s.theme_thumb.velocity.is_finite() {
        s.theme_thumb.velocity.abs()
    } else {
        0.0
    };
    let stretch = 1.0 + (vel * 0.055).min(0.24);
    let tw = ((base_tw as f32) * stretch)
        .round()
        .clamp(4.0, inner_w as f32) as i32;
    let thumb_val = if s.theme_thumb.value.is_finite() {
        s.theme_thumb.value
    } else {
        0.0
    };
    let cx = cx0 as f32 + (cx1 - cx0) as f32 * thumb_val;
    let min_x = r.left + pad;
    let max_x = r.right - pad;
    let mut tl = (cx - tw as f32 * 0.5).round() as i32;
    let mut tr = tl + tw;
    if tl < min_x {
        let shift = min_x - tl;
        tl += shift;
        tr = (tr + shift).min(max_x);
    }
    if tr > max_x {
        let shift = tr - max_x;
        tr -= shift;
        tl = (tl - shift).max(min_x);
    }
    let v_inset = (press * s.layout.px(1) as f32).round() as i32;
    let thumb_rect = RECT {
        left: tl,
        top: r.top + pad + v_inset,
        right: tr,
        bottom: r.bottom - pad - v_inset,
    };
    // Concentrically match the outer chamfer when resting on the right ("深色") side.
    let right_cut = (cut - pad).max(3);
    let left_cut = s.layout.px(4).max(2);
    let blend = thumb_val.clamp(0.0, 1.0);
    let thumb_cut = (left_cut as f32 + (right_cut - left_cut) as f32 * blend)
        .round()
        .clamp(1.0, ((thumb_rect.bottom - thumb_rect.top).max(3) / 2) as f32) as i32;
    // Soft thumb shadow inside track.
    if !off && thumb_rect.right - thumb_rect.left > 4 {
        let sh_col = if is_dark {
            rgb(0x090807)
        } else {
            lerp_color(c.track, rgb(0x6e6658), 0.24)
        };
        fill(
            dc,
            rect(
                thumb_rect.left + 1,
                thumb_rect.bottom,
                (thumb_rect.right - thumb_rect.left - thumb_cut).max(2),
                1,
            ),
            sh_col,
        );
    }
    let thumb_color = if off {
        c.chip
    } else {
        lerp_color(AMBER, rgb(0xffc34d), 0.14 * hover)
    };
    let thumb_border = if off {
        c.rule
    } else {
        lerp_color(AMBER, rgb(0xb87300), 0.22)
    };
    chamfered_polygon(dc, thumb_rect, thumb_cut, thumb_color, thumb_border);
    if !off && thumb_rect.right - thumb_rect.left > 4 {
        draw_top_specular(dc, thumb_rect, thumb_color, false, hover, cursor_u, 0.72);
    }

    let left_rect = RECT {
        left: r.left + pad,
        top: r.top + pad,
        right: r.left + pad + base_tw,
        bottom: r.bottom - pad,
    };
    let right_rect = RECT {
        left: r.left + pad + base_tw,
        top: r.top + pad,
        right: r.right - pad,
        bottom: r.bottom - pad,
    };
    let base_text = if off {
        c.muted
    } else {
        lerp_color(c.muted, c.ink, 0.58)
    };
    let draw_segment = |seg_r: RECT, is_moon: bool, fg: u32, cut_bg: u32, text_s: &str| {
        let seg_w = seg_r.right - seg_r.left;
        let show_icon = seg_w >= s.layout.px(48);
        if show_icon {
            let icon_w = s.layout.px(11).max(9);
            let gap = s.layout.px(4).max(3);
            let text_w = s.layout.px(26).max(20);
            let group_w = icon_w + gap + text_w;
            let gx = seg_r.left + ((seg_w - group_w) / 2).max(2);
            let icx = gx + icon_w / 2;
            let icy = (seg_r.top + seg_r.bottom) / 2;
            if is_moon {
                draw_moon_icon(dc, icx, icy, s.layout.scale, fg, cut_bg);
            } else {
                draw_sun_icon(dc, icx, icy, s.layout.scale, fg);
            }
            let tr = rect(
                gx + icon_w + gap,
                seg_r.top,
                (seg_r.right - (gx + icon_w + gap) - 1).max(1),
                seg_r.bottom - seg_r.top,
            );
            label(dc, tr, s.fonts.small, fg, text_s, DT_LEFT);
        } else {
            label(dc, seg_r, s.fonts.small, fg, text_s, DT_CENTER);
        }
    };
    draw_segment(left_rect, false, base_text, c.track, "浅色");
    draw_segment(right_rect, true, base_text, c.track, "深色");

    let saved = SaveDC(dc);
    IntersectClipRect(
        dc,
        thumb_rect.left,
        thumb_rect.top,
        thumb_rect.right,
        thumb_rect.bottom,
    );
    let active_text = if off { c.muted } else { rgb(0x171714) };
    draw_segment(left_rect, false, active_text, thumb_color, "浅色");
    draw_segment(right_rect, true, active_text, thumb_color, "深色");
    RestoreDC(dc, saved);
}

pub unsafe fn button(d: &DRAWITEMSTRUCT) {
    SCENE.with_borrow(|s| {
        let Some(s) = s else { return };
        let Some(id) = Id::from_raw(d.CtlID as usize) else {
            return;
        };
        let off = d.itemState & ODS_DISABLED != 0;
        let focus = (d.itemState & ODS_FOCUS != 0) && (d.itemState & ODS_NOFOCUSRECT == 0);
        let selected = d.itemState & ODS_SELECTED != 0;
        let anim = s.buttons.get(&id).copied().unwrap_or_default();
        let hover = if off {
            0.0
        } else {
            anim.hover.value.clamp(0.0, 1.0)
        };
        let press = if off {
            0.0
        } else if s.motion {
            anim.press.value.clamp(-0.18, 1.25)
        } else if selected {
            1.0
        } else {
            0.0
        };
        let press_pos = press.clamp(0.0, 1.0);
        let flash = if off || !s.motion {
            0.0
        } else {
            anim.flash.value.clamp(0.0, 1.0)
        };
        let en = if s.motion {
            anim.enabled_t.value.clamp(0.0, 1.0)
        } else if off {
            0.0
        } else {
            1.0
        };
        let cursor_u = if anim.cursor_u.is_finite() {
            anim.cursor_u.clamp(0.0, 1.0)
        } else {
            0.5
        };
        let r = d.rcItem;
        with_backbuffer(d.hDC, r, |dc| {
            if id == Id::Theme {
                draw_theme_slider(dc, r, s, off, focus, (hover, press, cursor_u));
                return;
            }
            let c = s.colors;
            let is_dark_theme = is_dark_colors(c);
            let amber = accent_amber(c);
            let dark_hero = id == Id::Primary;
            let is_stop = id == Id::Stop;
            let zoom = matches!(id, Id::LogSmaller | Id::LogLarger | Id::LogCopy);
            fill(dc, r, c.panel);

            // Optical hover elevation lift & spring press 1.5px compression dip + rebound.
            let is_seg_left = id == Id::LogSmaller;
            let is_seg_right = id == Id::LogLarger;
            let shadow_room = if zoom { 1 } else { s.layout.px(2).clamp(1, 2) };
            let lift_f = (hover * (1.0 - press_pos)).clamp(0.0, 1.0);
            let dip_y = if zoom {
                (press * s.layout.px(1) as f32).round().clamp(0.0, 1.0) as i32
            } else {
                (press * (1.5 * s.layout.scale)).round().clamp(-1.0, 2.0) as i32
            };
            let shrink_x = if is_seg_left || is_seg_right {
                0
            } else {
                (press_pos * s.layout.px(1) as f32)
                    .round()
                    .clamp(0.0, 2.0) as i32
            };
            let lift_px = if en > 0.25 && !(is_seg_left || is_seg_right) {
                hover_lift_px(hover, press_pos, s.layout.scale)
                    .round()
                    .clamp(-1.0, if zoom { 1.0 } else { 2.0 }) as i32
            } else {
                0
            };
            let rest_drop = if zoom { 0 } else { 1 };
            let br = RECT {
                left: r.left + shrink_x,
                top: (r.top + rest_drop - lift_px + dip_y).max(r.top),
                right: (r.right - shrink_x).max(r.left + shrink_x + 4),
                bottom: (r.bottom - shadow_room + rest_drop - lift_px + dip_y - if zoom { dip_y } else { 0 })
                    .min(r.bottom)
                    .max(r.top + 4),
            };
            let cut = if is_seg_left {
                0
            } else if is_seg_right {
                s.layout.px(5).max(3)
            } else {
                s.layout.px(if zoom { 4 } else { 10 })
            };

            // Grounded shadow lip beneath enabled tactile buttons (compresses smoothly on dip).
            if en > 0.15 && press_pos < 0.85 && br.right - br.left > cut + 2 && br.bottom < r.bottom {
                let sh_alpha = en * (1.0 - press_pos);
                let sh_col = if is_dark_theme {
                    lerp_color(c.panel, rgb(0x070605), (0.65 + 0.25 * lift_f) * sh_alpha)
                } else {
                    lerp_color(c.panel, rgb(0x6e6658), (0.14 + 0.10 * lift_f) * sh_alpha)
                };
                let sh_w = (br.right - br.left - cut).max(2);
                fill(dc, rect(br.left + 1, br.bottom, sh_w, 1), sh_col);
                if !zoom && lift_f > 0.35 && br.bottom + 1 < r.bottom {
                    let sh2 = if is_dark_theme {
                        lerp_color(c.panel, rgb(0x070605), 0.35 * lift_f * sh_alpha)
                    } else {
                        lerp_color(c.panel, rgb(0x6e6658), 0.08 * lift_f * sh_alpha)
                    };
                    fill(dc, rect(br.left + 2, br.bottom + 1, (sh_w - 2).max(1), 1), sh2);
                }
            }

            let mut buf = [0u16; 128];
            let n = GetWindowTextW(d.hwndItem, buf.as_mut_ptr(), 128);
            let text = String::from_utf16_lossy(&buf[..n.max(0) as usize]);
            let copy_t = if id == Id::LogCopy {
                if s.motion {
                    s.copy_flash.value.clamp(0.0, 1.0)
                } else if text == "已复制" {
                    1.0
                } else {
                    0.0
                }
            } else {
                0.0
            };

            let stop_cue = lerp_color(accent_alert(c), amber, 0.34);
            let disabled_fill = lerp_color(c.panel, c.chip, if is_dark_theme { 0.52 } else { 0.58 });
            let disabled_border = lerp_color(c.panel, c.rule, if is_dark_theme { 0.68 } else { 0.72 });
            let disabled_text = lerp_color(c.muted, c.ink, if is_dark_theme { 0.14 } else { 0.08 });

            let active_rest_fill = if dark_hero {
                if is_dark_theme { rgb(0x2d2a24) } else { rgb(0x1f1d19) }
            } else {
                lerp_color(c.chip, AMBER, copy_t)
            };
            let hover_fill = if dark_hero {
                if is_dark_theme { rgb(0x423b2f) } else { rgb(0x2f2b24) }
            } else if is_stop {
                lerp_color(c.chip, stop_cue, if is_dark_theme { 0.14 } else { 0.11 })
            } else {
                lerp_color(
                    lerp_color(c.chip, c.ink, if is_dark_theme { 0.07 } else { 0.05 }),
                    AMBER,
                    copy_t,
                )
            };
            let press_target = if is_stop { stop_cue } else { AMBER };
            let enabled_base = lerp_color(
                lerp_color(active_rest_fill, hover_fill, hover),
                press_target,
                (press_pos + 0.16 * flash).clamp(0.0, 1.0),
            );
            let base = lerp_color(disabled_fill, enabled_base, en);

            let active_border = if dark_hero {
                if is_dark_theme {
                    lerp_color(c.rule, amber, 0.24)
                } else {
                    rgb(0x171613)
                }
            } else if zoom {
                lerp_color(c.rule, amber, copy_t)
            } else {
                lerp_color(c.rule, c.muted, if is_dark_theme { 0.36 } else { 0.42 })
            };
            let hover_border_target = if is_stop { stop_cue } else if dark_hero { AMBER } else { amber };
            let hover_border_blend = if dark_hero {
                0.92 * hover
            } else if zoom {
                0.80 * hover
            } else {
                0.72 * hover
            };
            let enabled_border = lerp_color(
                lerp_color(active_border, hover_border_target, hover_border_blend),
                hover_border_target,
                (press_pos + flash).clamp(0.0, 1.0),
            );
            let border = lerp_color(disabled_border, enabled_border, en);
            if is_seg_left {
                // Flush left segment of unified A-/A+ pill (clean square right seam).
                fill(dc, br, base);
                let bw = (br.right - br.left).max(1);
                let bh = (br.bottom - br.top).max(1);
                fill(dc, rect(br.left, br.top, bw, 1), border);
                fill(dc, rect(br.left, br.bottom - 1, bw, 1), border);
                fill(dc, rect(br.left, br.top + 1, 1, (bh - 2).max(1)), border);
                fill(
                    dc,
                    rect(br.right - 1, br.top + 1, 1, (bh - 2).max(1)),
                    lerp_color(c.rule, border, hover.max(press_pos)),
                );
            } else {
                chamfered_polygon(dc, br, cut, base, border);
            }

            // Cursor-tracking top inner specular highlight (boosted on hero Primary hover).
            if en > 0.05 {
                let spec_strength = if dark_hero {
                    en * (1.0 + 0.65 * hover)
                } else {
                    en
                };
                draw_top_specular(
                    dc,
                    br,
                    base,
                    dark_hero || is_dark_theme,
                    hover,
                    cursor_u,
                    spec_strength,
                );
            }
            // Crisp left-to-right amber sheen sweep on click release.
            if flash > 0.03 && en > 0.5 && br.right - br.left > 12 {
                let bw = br.right - br.left - 2;
                let bh = (br.bottom - br.top - 2).max(1);
                let sweep_w = (bw as f32 * 0.28).round().max(6.0) as i32;
                let prog = 1.0 - flash;
                let sx =
                    br.left + 1 + ((bw + sweep_w) as f32 * prog - sweep_w as f32).round() as i32;
                let clamped_l = sx.max(br.left + 1);
                let clamped_r = (sx + sweep_w).min(br.right - cut.min(bw / 2) - 1);
                if clamped_r > clamped_l {
                    let sheen_col = lerp_color(base, press_target, 0.26 * flash);
                    fill(
                        dc,
                        rect(clamped_l, br.top + 1, clamped_r - clamped_l, bh),
                        sheen_col,
                    );
                }
            }
            if id == Id::Primary && en > 0.05 {
                let bar_w = s.layout.px(5) + (hover * s.layout.px(4) as f32).round() as i32;
                let bar_col = if s.motion && s.primary_live {
                    let phase_s = s
                        .frame_time
                        .saturating_duration_since(s.transition)
                        .as_secs_f32();
                    let pulse = 0.5 + 0.5 * (phase_s * 3.8).sin();
                    lerp_color(AMBER, rgb(0xffe096), 0.36 * pulse)
                } else {
                    AMBER
                };
                fill(
                    dc,
                    rect(
                        br.left + 1,
                        br.top + 1,
                        bar_w,
                        (br.bottom - br.top - 2).max(1),
                    ),
                    lerp_color(base, bar_col, en),
                );
            } else if is_stop && en > 0.35 && hover > 0.03 {
                // Warm coral-amber hover cue strip on enabled Stop button.
                let bar_w = s.layout.px(3).max(2);
                fill(
                    dc,
                    rect(
                        br.left + 1,
                        br.top + 1,
                        bar_w,
                        (br.bottom - br.top - 2).max(1),
                    ),
                    lerp_color(base, stop_cue, hover * en),
                );
            }
            let enabled_text_rest = if dark_hero {
                rgb(0xfffefa)
            } else if is_stop {
                lerp_color(c.ink, stop_cue, 0.25 * hover)
            } else {
                lerp_color(c.ink, rgb(0x171714), copy_t)
            };
            let press_text = if is_stop {
                rgb(0xfffefa)
            } else {
                rgb(0x181815)
            };
            let enabled_text = lerp_color(
                enabled_text_rest,
                press_text,
                (press_pos + 0.22 * flash).clamp(0.0, 1.0),
            );
            let text_color = lerp_color(disabled_text, enabled_text, en);
            let font = if zoom { s.fonts.small } else { s.fonts.strong };
            let btn_w = br.right - br.left;
            let btn_h = br.bottom - br.top;
            let show_copy_check = id == Id::LogCopy && (copy_t > 0.08 || text == "已复制");
            let has_vector_icon = matches!(id, Id::Primary | Id::Stop | Id::Check)
                && btn_w >= s.layout.px(74)
                || (show_copy_check && btn_w >= s.layout.px(44));
            let draw_btn_label = |tr: RECT, align: u32| {
                let t = s.primary_slide.value;
                if id == Id::Primary
                    && s.motion
                    && t.is_finite()
                    && t < 0.99
                    && !s.primary_prev_text.is_empty()
                    && s.primary_prev_text != text
                {
                    // A live button must show the action it will take, even on the first frame.
                    let (out_a, in_a) = if off { button_label_crossfade(t) } else { (0.0, 1.0) };
                    let shift = s.layout.px(4) as f32;
                    let saved_lbl = SaveDC(dc);
                    IntersectClipRect(dc, tr.left, tr.top, tr.right, tr.bottom);
                    if out_a > 0.02 {
                        let out_dy = -(t.clamp(0.0, 1.0) * shift).round() as i32;
                        let out_r = rect(tr.left, tr.top + out_dy, tr.right - tr.left, tr.bottom - tr.top);
                        label(dc, out_r, font, lerp_color(base, text_color, out_a), &s.primary_prev_text, align);
                    }
                    if in_a > 0.02 {
                        let in_dy = ((1.0 - t) * shift).round() as i32;
                        let in_r = rect(tr.left, tr.top + in_dy, tr.right - tr.left, tr.bottom - tr.top);
                        label(dc, in_r, font, lerp_color(base, text_color, in_a), &text, align);
                    }
                    RestoreDC(dc, saved_lbl);
                } else {
                    label(dc, tr, font, text_color, &text, align);
                }
            };
            if has_vector_icon {
                let sz = with_wide_scratch(&text, |wtxt| text_size(dc, font, wtxt));
                let icon_w = if show_copy_check {
                    s.layout.px(9).max(7)
                } else {
                    s.layout.px(11).max(8)
                };
                let gap = if show_copy_check {
                    s.layout.px(4).max(3)
                } else {
                    s.layout.px(7).max(5)
                };
                let left_pad = if id == Id::Primary {
                    s.layout.px(6)
                } else {
                    s.layout.px(2)
                };
                let group_w = icon_w + gap + sz.cx;
                let gx = br.left + left_pad + ((btn_w - left_pad - group_w) / 2).max(2);
                let icx = gx + icon_w / 2;
                let icy = (br.top + br.bottom) / 2;
                SelectObject(dc, GetStockObject(DC_PEN));
                SelectObject(dc, GetStockObject(DC_BRUSH));
                match id {
                    Id::Primary => {
                        let icon_col = if press_pos > 0.45 {
                            text_color
                        } else if en > 0.5 {
                            lerp_color(text_color, AMBER, 0.72)
                        } else {
                            text_color
                        };
                        SetDCPenColor(dc, icon_col);
                        SetDCBrushColor(dc, icon_col);
                        if text.contains("暂停") {
                            let bw_bar = s.layout.px(2).max(2);
                            let bh_bar = s.layout.px(9).max(7);
                            let b_gap = s.layout.px(3).max(2);
                            fill(
                                dc,
                                rect(icx - b_gap / 2 - bw_bar, icy - bh_bar / 2, bw_bar, bh_bar),
                                icon_col,
                            );
                            fill(
                                dc,
                                rect(icx + (b_gap + 1) / 2, icy - bh_bar / 2, bw_bar, bh_bar),
                                icon_col,
                            );
                        } else {
                            let half_h = s.layout.px(5).max(4);
                            let half_w = s.layout.px(4).max(3);
                            let tri = [
                                POINT { x: icx - half_w + 1, y: icy - half_h },
                                POINT { x: icx + half_w + 1, y: icy },
                                POINT { x: icx - half_w + 1, y: icy + half_h },
                            ];
                            Polygon(dc, tri.as_ptr(), 3);
                        }
                    }
                    Id::Stop => {
                        let sq = s.layout.px(8).max(6);
                        let icon_col = if en > 0.5 && press_pos < 0.45 {
                            lerp_color(text_color, stop_cue, 0.35 + 0.50 * hover)
                        } else {
                            text_color
                        };
                        fill(dc, rect(icx - sq / 2, icy - sq / 2, sq, sq), icon_col);
                    }
                    Id::Check => {
                        let pw = s.layout.px(5).max(4);
                        let ph = s.layout.px(4).max(3);
                        let icon_col = if en > 0.5 && press_pos < 0.45 {
                            lerp_color(text_color, amber, 0.25 + 0.55 * hover)
                        } else {
                            text_color
                        };
                        if let Some(_g) = PenGuard::round_solid(dc, s.layout.px(2).max(2), icon_col) {
                            MoveToEx(dc, icx - pw, icy, null_mut());
                            LineTo(dc, icx - pw / 2, icy);
                            LineTo(dc, icx - pw / 6, icy - ph);
                            LineTo(dc, icx + pw / 4, icy + ph);
                            LineTo(dc, icx + pw / 2 + 1, icy);
                            LineTo(dc, icx + pw, icy);
                        }
                    }
                    Id::LogCopy => {
                        let ck = copy_t.max(if text == "已复制" { 1.0 } else { 0.0 });
                        let sz_c = s.layout.px(4).max(3);
                        let p0 = POINT { x: icx - sz_c, y: icy };
                        let p1 = POINT { x: icx - sz_c / 3, y: icy + sz_c * 2 / 3 };
                        let p2 = POINT { x: icx + sz_c, y: icy - sz_c * 2 / 3 };
                        if let Some(_g) = PenGuard::round_solid(dc, s.layout.px(2).max(2), text_color) {
                            MoveToEx(dc, p0.x, p0.y, null_mut());
                            let s1 = (ck * 2.0).clamp(0.0, 1.0);
                            let mx = p0.x + ((p1.x - p0.x) as f32 * s1).round() as i32;
                            let my = p0.y + ((p1.y - p0.y) as f32 * s1).round() as i32;
                            LineTo(dc, mx, my);
                            if ck > 0.5 {
                                let s2 = ((ck - 0.5) * 2.0).clamp(0.0, 1.0);
                                let ex = p1.x + ((p2.x - p1.x) as f32 * s2).round() as i32;
                                let ey = p1.y + ((p2.y - p1.y) as f32 * s2).round() as i32;
                                LineTo(dc, ex, ey);
                            }
                        }
                    }
                    _ => {}
                }
                let tr = rect(
                    gx + icon_w + gap,
                    br.top,
                    (br.right - (gx + icon_w + gap) - s.layout.px(2)).max(1),
                    btn_h.max(1),
                );
                draw_btn_label(tr, DT_LEFT);
            } else {
                draw_btn_label(br, DT_CENTER);
            }
            if focus {
                let inset = s.layout.px(if zoom { 2 } else { 3 });
                let w = (br.right - br.left - 2 * inset).max(4);
                let h = (br.bottom - br.top - 2 * inset).max(4);
                chamfered_outline(
                    dc,
                    rect(br.left + inset, br.top + inset, w, h),
                    (cut - inset).max(if is_seg_left { 1 } else { 2 }),
                    amber,
                );
            }
        });
    });
}

/// Owner-drawn beveled miniature chamfered keycap chips (`[Alt+P] 暂停 · [F8] 停止`).
pub unsafe fn shortcuts_bar(hwnd: HWND, dc: HDC) {
    SCENE.with_borrow(|s| {
        let Some(s) = s else { return };
        let mut r = RECT::default();
        GetClientRect(hwnd, &mut r);
        let mut buf = [0u16; 256];
        let n = GetWindowTextW(hwnd, buf.as_mut_ptr(), 256);
        let text = String::from_utf16_lossy(&buf[..n.max(0) as usize]);
        let c = s.colors;
        let is_dark = is_dark_colors(c);
        with_backbuffer(dc, r, |mem| {
            fill(mem, r, c.paper);
            let pairs = parse_shortcuts(&text);
            if pairs.is_empty() {
                label(mem, r, s.fonts.small, c.muted, &text, DT_RIGHT);
                return;
            }
            let cap_pad_x = s.layout.px(7).max(5);
            let key_action_gap = s.layout.px(6).max(4);
            let sep_w = s.layout.px(18).max(12);
            let mut item_metrics = Vec::with_capacity(pairs.len());
            let mut total_w = 0;
            for (idx, p) in pairs.into_iter().enumerate() {
                let key = wide(p.key);
                let action = wide(p.action);
                let size = text_size(mem, s.fonts.keycap, &key);
                let cap_w = (size.cx + 2 * cap_pad_x).max(s.layout.px(24));
                let aw = text_size(mem, s.fonts.small, &action).cx;
                if idx > 0 {
                    total_w += sep_w;
                }
                total_w += cap_w;
                if aw > 0 {
                    total_w += key_action_gap + aw;
                }
                // Capital runs in custom chords can carry kerning (e.g. the LT in ALT).
                let plain = p.key.split('+').all(|part| {
                    part.bytes().skip(1).all(|c| c.is_ascii_lowercase() || c.is_ascii_digit())
                });
                item_metrics.push((key, size, cap_w, action, aw, plain));
            }
            let mut x = (r.right - total_w).max(r.left);
            let cap_h = s
                .layout
                .px(22)
                .clamp(16, (r.bottom - r.top - 3).max(16));
            let cap_y = r.top + ((r.bottom - r.top) - cap_h - 1) / 2;
            let cut = s.layout.px(4).max(2);
            let cap_bg = if is_dark {
                lerp_color(c.panel, c.chip, 0.85)
            } else {
                c.panel
            };
            let cap_border = lerp_color(c.rule, c.muted, if is_dark { 0.30 } else { 0.28 });
            let cap_spec = lerp_color(cap_bg, rgb(0xfffefa), if is_dark { 0.14 } else { 0.88 });
            let cap_lip = if is_dark {
                rgb(0x090807)
            } else {
                lerp_color(c.paper, rgb(0x6e6658), 0.20)
            };
            let dot_col = lerp_color(c.rule, c.muted, 0.55);

            let old = SelectObject(mem, s.fonts.keycap);
            SetBkMode(mem, TRANSPARENT as i32);
            for (idx, (key, size, cap_w, action, aw, plain)) in item_metrics.into_iter().enumerate() {
                if idx > 0 {
                    let d_cx = x + sep_w / 2;
                    let d_cy = cap_y + cap_h / 2;
                    let dr = s.layout.px(1).max(1);
                    SelectObject(mem, GetStockObject(DC_PEN));
                    SelectObject(mem, GetStockObject(DC_BRUSH));
                    SetDCPenColor(mem, dot_col);
                    SetDCBrushColor(mem, dot_col);
                    Ellipse(mem, d_cx - dr, d_cy - dr, d_cx + dr + 1, d_cy + dr + 1);
                    x += sep_w;
                }
                let cap_r = rect(x, cap_y, cap_w, cap_h);
                // 1px bottom keycap shadow lip for sculpted tactile keycap elevation.
                fill(
                    mem,
                    rect(cap_r.left + 1, cap_r.bottom, (cap_w - cut).max(2), 1),
                    cap_lip,
                );
                chamfered_polygon(mem, cap_r, cut, cap_bg, cap_border);
                if cap_w > 4 && cap_h > 4 {
                    fill(mem, rect(cap_r.left + 1, cap_r.top + 1, cap_w - 3, 1), cap_spec);
                }
                if plain {
                    SetTextColor(mem, c.ink);
                    ExtTextOutW(
                        mem,
                        x + (cap_w - size.cx) / 2,
                        cap_y + (cap_h - size.cy) / 2,
                        ETO_CLIPPED,
                        &cap_r,
                        key.as_ptr(),
                        (key.len() - 1) as u32,
                        null(),
                    );
                } else {
                    label_wide(mem, cap_r, s.fonts.keycap, c.ink, &key, DT_CENTER);
                }
                x += cap_w;
                if aw > 0 {
                    x += key_action_gap;
                    let act_r = rect(x, r.top, (r.right - x).min(aw + 2).max(1), r.bottom - r.top);
                    label_wide(mem, act_r, s.fonts.small, c.muted, &action, DT_LEFT);
                    x += aw;
                }
            }
            SelectObject(mem, old);
        });
    });
}

unsafe fn char_width(dc: HDC, ch: char) -> i32 {
    let mut utf16 = [0u16; 2];
    let slice = ch.encode_utf16(&mut utf16);
    let mut size = SIZE::default();
    GetTextExtentPoint32W(dc, slice.as_ptr(), slice.len() as i32, &mut size);
    size.cx
}

unsafe fn draw_idle_score_bar(dc: HDC, r: RECT, s: &Scene) {
    let c = s.colors;
    let is_dark = is_dark_colors(c);
    let bar_w = s.layout.px(38).min((r.right - r.left - 4).max(8));
    let bar_h = s.layout.px(3).max(2);
    let bx = r.left + s.layout.px(2);
    let by = r.top + (r.bottom - r.top - bar_h) / 2;
    let body_col = lerp_color(c.muted, c.rule, if is_dark { 0.30 } else { 0.36 });
    fill(dc, rect(bx, by, bar_w, bar_h), body_col);
    if bar_h >= 2 {
        fill(
            dc,
            rect(bx, by, bar_w, 1),
            lerp_color(body_col, rgb(0xfffefa), if is_dark { 0.14 } else { 0.48 }),
        );
    }
}

fn leading_materialize_alpha(id: Id, roller: &Roller) -> Option<f32> {
    if id == Id::Elapsed || !matches!(roller.slots.get(1), Some(Slot::Digit(_))) {
        return None;
    }
    let Some(Slot::Digit(sp0)) = roller.slots.first() else {
        return None;
    };
    let v0 = if sp0.value.is_finite() { sp0.value } else { sp0.target };
    if !sp0.settled() && (-0.002..0.998).contains(&v0) && sp0.target >= 0.99 {
        let frac0 = v0.clamp(0.0, 1.0);
        Some(smootherstep(0.0, 0.72, frac0))
    } else {
        None
    }
}

unsafe fn draw_roller(dc: HDC, r: RECT, id: Id, hwnd_item: HWND, s: &Scene) {
    let c = s.colors;
    let bg = match id {
        Id::Jumps => metric_row_bg_tint(s, 0),
        Id::Hit => metric_row_bg_tint(s, 1),
        Id::Land => metric_row_bg_tint(s, 2),
        Id::Elapsed => metric_row_bg_tint(s, 3),
        _ => s.bg(Some(id)),
    };
    fill(dc, r, bg);
    let font = s.fonts.control(id);
    let old_font = SelectObject(dc, font);
    SetBkMode(dc, TRANSPARENT as i32);

    let mut tm = TEXTMETRICW::default();
    let line_h = if GetTextMetricsW(dc, &mut tm) != 0 && tm.tmHeight > 0 {
        tm.tmHeight
    } else {
        (r.bottom - r.top).max(1)
    };
    let right_align = matches!(
        id,
        Id::Jumps | Id::Hit | Id::Land | Id::Elapsed | Id::Countdown
    );

    let Some(roller) = s.rollers.get(&id).filter(|rl| !rl.slots.is_empty()) else {
        let mut buf = [0u16; 128];
        let n = GetWindowTextW(hwnd_item, buf.as_mut_ptr(), 128);
        let fallback = String::from_utf16_lossy(&buf[..n.max(0) as usize]);
        let trimmed = fallback.trim();
        if id == Id::Countdown && (trimmed.is_empty() || trimmed == "—") {
            SelectObject(dc, old_font);
            return;
        }
        if id == Id::Score && trimmed == "—" {
            draw_idle_score_bar(dc, r, s);
        } else {
            let fg = if trimmed == "—" {
                c.muted
            } else if id == Id::Countdown {
                accent_amber(c)
            } else {
                c.ink
            };
            label(
                dc,
                r,
                font,
                fg,
                &fallback,
                if right_align { DT_RIGHT } else { DT_LEFT },
            );
        }
        SelectObject(dc, old_font);
        return;
    };

    let is_idle_dash =
        roller.slots.len() == 1 && matches!(roller.slots[0], Slot::Static('—'));
    if id == Id::Countdown && is_idle_dash {
        SelectObject(dc, old_font);
        return;
    }
    // Sleek slender editorial bar for idle Score == "—" instead of a chunky 42px brick.
    if id == Id::Score && is_idle_dash {
        draw_idle_score_bar(dc, r, s);
        SelectObject(dc, old_font);
        return;
    }

    let cached_dw = s.fonts.cached_digit_width(id);
    let digit_w = if cached_dw > 0 {
        cached_dw
    } else {
        ('0'..='9').map(|d| char_width(dc, d)).max().unwrap_or(0) + s.layout.px(1)
    };
    let mut stack_widths = [0i32; 32];
    let mut heap_widths = Vec::new();
    let widths: &[i32] = if roller.slots.len() <= stack_widths.len() {
        for (dst, slot) in stack_widths.iter_mut().zip(&roller.slots) {
            *dst = match slot {
                Slot::Digit(_) => digit_w,
                Slot::Static(ch) => char_width(dc, *ch),
            };
        }
        &stack_widths[..roller.slots.len()]
    } else {
        heap_widths.extend(roller.slots.iter().map(|slot| match slot {
            Slot::Digit(_) => digit_w,
            Slot::Static(ch) => char_width(dc, *ch),
        }));
        &heap_widths
    };
    let total_w: i32 = widths.iter().sum();
    let mut slot_x = if right_align {
        r.right - total_w
    } else {
        r.left
    };
    let box_h = (r.bottom - r.top).max(1);
    let base_y = r.top + (box_h - line_h) / 2;
    let clip_top = if id == Id::Score {
        (r.top + s.layout.px(2)).min(r.bottom - 1)
    } else {
        r.top
    };
    let clip_bottom = r.bottom;
    let cap_h = (tm.tmAscent - tm.tmInternalLeading).max(line_h * 2 / 3);
    // Clean separation travel paired with mid-point dissolve eliminates digit stacking & caption crowding.
    let travel = if id == Id::Score {
        ((cap_h as f32) * 1.02).min((box_h as f32 * 0.64).max(10.0))
    } else {
        ((cap_h as f32) * 0.94).min((box_h as f32 * 0.56).max(8.0))
    };
    let flash_t = if s.motion {
        match id {
            Id::Score => {
                let strength = if s.score_flash_strong { 0.80 } else { 0.42 };
                s.score_flash.value.clamp(0.0, 1.0) * strength
            }
            Id::Jumps => s.jumps_flash.value.clamp(0.0, 1.0) * 0.32,
            _ => 0.0,
        }
    } else {
        0.0
    };
    let spin_t = if s.motion {
        roller.velocity_energy().clamp(0.0, 1.0) * if id == Id::Score { 0.28 } else { 0.20 }
    } else {
        0.0
    };
    let is_dark = is_dark_colors(c);
    let tint = flash_t.max(spin_t);
    let base_ink = if id == Id::Countdown {
        accent_amber(c)
    } else {
        c.ink
    };
    let active_ink = if tint > 0.01 {
        if !is_dark && id == Id::Score {
            // Keep rolling Score digits crisp on cream paper via deep burnished amber cap.
            lerp_color(base_ink, rgb(0x9a5600), tint.min(0.45))
        } else {
            lerp_color(base_ink, accent_amber(c), tint)
        }
    } else {
        base_ink
    };

    let bar_h = s.layout.px(2).max(2);
    let bar_inset = s.layout.px(3).max(3);
    let bar_y = (clip_bottom - bar_inset - bar_h).max(r.top);
    let digit_clip_bottom = if id == Id::Score {
        (bar_y - s.layout.px(1).max(1)).max(clip_top + 1)
    } else {
        clip_bottom
    };
    if id == Id::Score && flash_t > 0.08 && total_w > 4 {
        let norm_flash = ((flash_t - 0.08) / 0.72).clamp(0.0, 1.0);
        let full_w = total_w.max(s.layout.px(32)).min((r.right - r.left).max(4));
        let draw_w = ((full_w as f32) * (0.24 + 0.76 * ease_out_cubic(norm_flash)))
            .round()
            .clamp(4.0, full_w as f32) as i32;
        let amber = accent_amber(c);
        let alpha = (norm_flash * 1.12).clamp(0.0, 1.0);
        let bar_col = lerp_color(bg, amber, (if is_dark { 0.74 } else { 0.68 }) * alpha);
        fill(dc, rect(r.left, bar_y, draw_w, bar_h), bar_col);
        let tip_w = s.layout.px(4).max(2).min(draw_w);
        fill(
            dc,
            rect(r.left + draw_w - tip_w, bar_y, tip_w, bar_h),
            lerp_color(bar_col, rgb(0xfffefa), 0.45 * alpha),
        );
    }

    // Detect newly appearing leading digit (e.g. "0.0%" -> "100.0%" or "9" -> "10"),
    // including frame-0 at v0 == 0.0 before the first spring step, so phantom leading zeros never flash.
    let leading_materialize_vis = leading_materialize_alpha(id, roller);

    for (slot_idx, (slot, &slot_w)) in roller.slots.iter().zip(widths).enumerate() {
        match slot {
            Slot::Static(ch) => {
                let mut utf16 = [0u16; 2];
                let slice = ch.encode_utf16(&mut utf16);
                SetTextColor(
                    dc,
                    if *ch == '—' {
                        lerp_color(c.muted, c.rule, 0.25)
                    } else {
                        active_ink
                    },
                );
                let mut sr = rect(slot_x, base_y, slot_w, line_h);
                DrawTextW(
                    dc,
                    slice.as_ptr(),
                    slice.len() as i32,
                    &mut sr,
                    DT_CENTER | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX,
                );
            }
            Slot::Digit(spring) => {
                let draw_digit = |ch: char, y: i32, color: u32| {
                    let mut utf16 = [0u16; 2];
                    let slice = ch.encode_utf16(&mut utf16);
                    SetTextColor(dc, color);
                    let mut dr = rect(slot_x, y, slot_w, line_h);
                    DrawTextW(
                        dc,
                        slice.as_ptr(),
                        slice.len() as i32,
                        &mut dr,
                        DT_CENTER | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX,
                    );
                };

                let saved = SaveDC(dc);
                IntersectClipRect(dc, slot_x, clip_top, slot_x + slot_w, digit_clip_bottom);

                let v = if spring.value.is_finite() {
                    spring.value
                } else {
                    spring.target
                };
                let suppress_leading_zero = slot_idx == 0 && leading_materialize_vis.is_some();
                if !suppress_leading_zero && (spring.settled() || (v - v.round()).abs() < 0.002) {
                    let d_val = (v.round() as i32).rem_euclid(10);
                    let d = char::from_digit(d_val as u32, 10).unwrap_or('0');
                    // In jumps like "0.0%" -> "100.0%", materialize the newly inserted tens '0'
                    // alongside the materializing leading '1' so "00.0%" never flashes.
                    if let Some(vis) = leading_materialize_vis {
                        if slot_idx == 1
                            && d_val == 0
                            && matches!(roller.slots.get(2), Some(Slot::Digit(_)))
                        {
                            if vis > 0.02 {
                                draw_digit(d, base_y, lerp_color(bg, active_ink, vis));
                            }
                        } else {
                            draw_digit(d, base_y, active_ink);
                        }
                    } else {
                        draw_digit(d, base_y, active_ink);
                    }
                } else {
                    let lo = v.floor();
                    let frac = (v - lo).clamp(0.0, 1.0);
                    let rem = (1.0 - frac).clamp(0.0, 1.0);
                    let lo_i = lo as i32;
                    let d0 = char::from_digit(lo_i.rem_euclid(10) as u32, 10).unwrap_or('0');
                    let d1 = char::from_digit((lo_i + 1).rem_euclid(10) as u32, 10).unwrap_or('0');

                    let y0 = base_y - (frac * travel).round() as i32;
                    let y1 = base_y + (rem * travel).round() as i32;

                    if suppress_leading_zero {
                        let in_vis = leading_materialize_vis.unwrap_or(1.0);
                        if in_vis > 0.02 {
                            draw_digit(d1, y1, lerp_color(bg, active_ink, in_vis));
                        }
                    } else {
                        // Non-colliding quintic digit handoff via motion::roller_handoff_alpha.
                        let (out_alpha, in_alpha) = roller_handoff_alpha(frac);
                        if out_alpha > 0.02 {
                            draw_digit(d0, y0, lerp_color(bg, active_ink, out_alpha));
                        }
                        if in_alpha > 0.02 {
                            draw_digit(d1, y1, lerp_color(bg, active_ink, in_alpha));
                        }
                    }
                }

                RestoreDC(dc, saved);
            }
        }
        slot_x += slot_w;
    }

    SelectObject(dc, old_font);
}

pub unsafe fn roller(d: &DRAWITEMSTRUCT) {
    SCENE.with_borrow(|s| {
        let Some(s) = s else { return };
        let Some(id) = Id::from_raw(d.CtlID as usize) else {
            return;
        };
        let r = d.rcItem;
        with_backbuffer(d.hDC, r, |dc| draw_roller(dc, r, id, d.hwndItem, s));
    });
}

pub unsafe fn measure_phase_pill_width(fonts: &Fonts, layout: Layout, text: &str) -> f32 {
    let dc = GetDC(null_mut());
    if dc.is_null() {
        return 116.0;
    }
    let sz = with_wide_scratch(text, |wtxt| text_size(dc, fonts.strong, wtxt));
    ReleaseDC(null_mut(), dc);
    let logical_text_w = sz.cx as f32 / layout.scale.max(0.25);
    (logical_text_w + 52.0).clamp(88.0, 154.0)
}

pub unsafe fn phase_badge(hwnd: HWND, dc: HDC) {
    SCENE.with_borrow(|s| {
        let Some(s) = s else { return };
        let mut r = RECT::default();
        GetClientRect(hwnd, &mut r);
        let mut buf = [0u16; 128];
        let n = GetWindowTextW(hwnd, buf.as_mut_ptr(), 128);
        let text = &buf[..=n.max(0) as usize];
        let (bg, border, left_bar, fg) = s.current_phase_colors();
        let slide_t = if s.motion {
            s.phase_slide.value.clamp(0.0, 1.0)
        } else {
            1.0
        };
        let cut = s.layout.px(8);
        let is_dark = is_dark_colors(s.colors);
        let amber = accent_amber(s.colors);
        let target_logical_w = s.phase_pill_w.value.clamp(88.0, 154.0);
        let slot_w = (r.right - r.left).max(1);
        let pill_w_px = s
            .layout
            .px(target_logical_w.round() as i32)
            .clamp(s.layout.px(72).min(slot_w), slot_w);
        with_backbuffer(dc, r, |mem| {
            fill(mem, r, s.colors.panel);
            let card0 = s.layout.pixels(s.layout.card_logical_rect(0));
            let phase_b = s.layout.bounds(Id::Phase);
            let card0_local = RECT {
                left: card0.left - phase_b.left,
                top: card0.top - phase_b.top,
                right: card0.right - phase_b.left,
                bottom: card0.bottom - phase_b.top,
            };
            fill_card_softbox_apron(mem, card0_local, r, s.layout, s.colors, false);
            // Dynamic-Island flush-right optical width morphing inside the 154px slot.
            let br = RECT {
                left: (r.right - pill_w_px).max(r.left),
                top: r.top,
                right: r.right,
                bottom: (r.bottom - 1).max(r.top + 4),
            };
            let sh_col = if is_dark {
                rgb(0x0b0a09)
            } else {
                lerp_color(s.colors.panel, rgb(0x6e6658), 0.14)
            };
            if br.right - br.left > cut + 2 {
                fill(
                    mem,
                    rect(br.left + 1, br.bottom, (br.right - br.left - cut).max(2), 1),
                    sh_col,
                );
            }
            chamfered_polygon(mem, br, cut, bg, border);
            if br.right - br.left > 6 && br.bottom - br.top > 6 {
                let spec_alpha = if is_dark {
                    0.18
                } else if matches!(s.phase_tone, PhaseTone::Active | PhaseTone::Alert) {
                    0.36
                } else {
                    0.65
                };
                let top_hi = lerp_color(bg, rgb(0xfffefa), spec_alpha);
                fill(
                    mem,
                    rect(br.left + 1, br.top + 1, (br.right - br.left - 3).max(1), 1),
                    top_hi,
                );
            }
            if left_bar != bg {
                fill(
                    mem,
                    rect(
                        br.left + 1,
                        br.top + 1,
                        s.layout.px(3).max(2),
                        (br.bottom - br.top - 2).max(1),
                    ),
                    left_bar,
                );
            }
            if s.countdown_ratio.is_some() {
                let ratio = if s.motion {
                    s.countdown_spring.value.clamp(0.0, 1.0)
                } else {
                    s.countdown_ratio.unwrap_or(0.0).clamp(0.0, 1.0)
                };
                let bar_h = s.layout.px(3).max(2);
                let span = ((br.right - br.left - cut - s.layout.px(2)) as f32 * ratio).round()
                    as i32;
                if span > 0 {
                    fill(
                        mem,
                        rect(br.left + 1, br.bottom - 1 - bar_h, span, bar_h),
                        amber,
                    );
                }
            }
            let show_beacon = (br.right - br.left) >= s.layout.px(74);
            if show_beacon {
                let cx = br.left + s.layout.px(15);
                let cy = (br.top + br.bottom) / 2;
                let dot_r = s.layout.px(3).max(2);
                let max_ring_r = ((br.bottom - br.top) / 2 - s.layout.px(2)).max(dot_r + 1);
                let elapsed = s
                    .frame_time
                    .saturating_duration_since(s.transition)
                    .as_secs_f32();
                SelectObject(mem, GetStockObject(DC_PEN));
                SelectObject(mem, GetStockObject(DC_BRUSH));
                match s.phase_tone {
                    PhaseTone::Active => {
                        let breath = if s.phase_beacon_active && s.motion {
                            breath_wave(elapsed, 1.45)
                        } else {
                            0.72
                        };
                        let halo_r = (dot_r + s.layout.px(2).max(1)).min(max_ring_r);
                        let halo_col = lerp_color(bg, fg, 0.18 + 0.20 * breath);
                        SetDCPenColor(mem, halo_col);
                        SetDCBrushColor(mem, halo_col);
                        Ellipse(
                            mem,
                            cx - halo_r,
                            cy - halo_r,
                            cx + halo_r + 1,
                            cy + halo_r + 1,
                        );
                        if s.phase_beacon_active && s.motion {
                            let (ease, alpha) = impact_ring_curve(elapsed % 1.45, 1.45);
                            if alpha > 0.02 {
                                let ring_r = ((dot_r as f32 * (1.20 + 1.35 * ease)).round() as i32)
                                    .min(max_ring_r);
                                let ring_col = lerp_color(bg, fg, 0.72 * alpha);
                                SelectObject(mem, GetStockObject(HOLLOW_BRUSH));
                                SetDCPenColor(mem, ring_col);
                                Ellipse(
                                    mem,
                                    cx - ring_r,
                                    cy - ring_r,
                                    cx + ring_r + 1,
                                    cy + ring_r + 1,
                                );
                                SelectObject(mem, GetStockObject(DC_BRUSH));
                            }
                        }
                        SetDCPenColor(mem, fg);
                        SetDCBrushColor(mem, fg);
                        Ellipse(mem, cx - dot_r, cy - dot_r, cx + dot_r + 1, cy + dot_r + 1);
                    }
                    PhaseTone::Warm => {
                        let breath = if s.motion && s.phase_beacon_active {
                            0.45 + 0.55 * breath_wave(elapsed, 1.65)
                        } else {
                            0.90
                        };
                        let dot_col = lerp_color(bg, amber, breath);
                        let ring_r = (dot_r + s.layout.px(2).max(1)).min(max_ring_r);
                        SelectObject(mem, GetStockObject(HOLLOW_BRUSH));
                        SetDCPenColor(mem, lerp_color(bg, amber, 0.45 * breath));
                        Ellipse(mem, cx - ring_r, cy - ring_r, cx + ring_r + 1, cy + ring_r + 1);
                        SelectObject(mem, GetStockObject(DC_BRUSH));
                        SetDCPenColor(mem, dot_col);
                        SetDCBrushColor(mem, dot_col);
                        Ellipse(mem, cx - dot_r, cy - dot_r, cx + dot_r + 1, cy + dot_r + 1);
                    }
                    PhaseTone::Alert => {
                        let ring_r = (dot_r + s.layout.px(2).max(1)).min(max_ring_r);
                        SelectObject(mem, GetStockObject(HOLLOW_BRUSH));
                        SetDCPenColor(mem, lerp_color(bg, fg, 0.58));
                        Ellipse(mem, cx - ring_r, cy - ring_r, cx + ring_r + 1, cy + ring_r + 1);
                        SelectObject(mem, GetStockObject(DC_BRUSH));
                        SetDCPenColor(mem, fg);
                        SetDCBrushColor(mem, fg);
                        Ellipse(mem, cx - dot_r, cy - dot_r, cx + dot_r + 1, cy + dot_r + 1);
                    }
                    PhaseTone::Idle => {
                        let ring_col = lerp_color(bg, s.colors.muted, 0.72);
                        SelectObject(mem, GetStockObject(HOLLOW_BRUSH));
                        SetDCPenColor(mem, ring_col);
                        Ellipse(mem, cx - dot_r, cy - dot_r, cx + dot_r + 1, cy + dot_r + 1);
                        SelectObject(mem, GetStockObject(DC_BRUSH));
                        let pip_r = (dot_r / 2).max(1);
                        let pip_col = lerp_color(bg, s.colors.muted, 0.48);
                        SetDCPenColor(mem, pip_col);
                        SetDCBrushColor(mem, pip_col);
                        Ellipse(mem, cx - pip_r, cy - pip_r, cx + pip_r + 1, cy + pip_r + 1);
                    }
                }
            }
            let text_left = if show_beacon {
                br.left + s.layout.px(22)
            } else {
                br.left + s.layout.px(6)
            };
            let text_pad_r = if show_beacon {
                s.layout.px(10)
            } else {
                s.layout.px(6)
            };
            let tw = (br.right - text_left - text_pad_r).max(1);
            let th = (br.bottom - br.top).max(1);
            let saved_txt = SaveDC(mem);
            IntersectClipRect(mem, text_left, br.top + 1, br.right - text_pad_r, br.bottom - 1);
            if s.motion
                && slide_t < 0.98
                && !s.phase_prev_text.is_empty()
                && !s.phase_prev_text.encode_utf16().eq(text[..text.len() - 1].iter().copied())
            {
                let out_dy = -(slide_t * s.layout.px(7) as f32).round() as i32;
                let out_alpha = (1.0 - slide_t).powi(2).clamp(0.0, 1.0);
                if out_alpha > 0.03 {
                    let prev_col = lerp_color(bg, fg, out_alpha);
                    label(
                        mem,
                        rect(text_left, br.top + out_dy, tw, th),
                        s.fonts.strong,
                        prev_col,
                        &s.phase_prev_text,
                        DT_CENTER,
                    );
                }
                let in_dy = ((1.0 - slide_t) * s.layout.px(7) as f32).round() as i32;
                let in_alpha = smootherstep(0.12, 1.0, slide_t).clamp(0.0, 1.0);
                let in_col = lerp_color(bg, fg, in_alpha);
                label_wide(
                    mem,
                    rect(text_left, br.top + in_dy, tw, th),
                    s.fonts.strong,
                    in_col,
                    text,
                    DT_CENTER,
                );
            } else {
                let dy = ((1.0 - slide_t) * s.layout.px(3) as f32).round() as i32;
                let fg_fade = lerp_color(bg, fg, 0.45 + 0.55 * slide_t);
                label_wide(
                    mem,
                    rect(text_left, br.top + dy, tw, th),
                    s.fonts.strong,
                    fg_fade,
                    text,
                    DT_CENTER,
                );
            }
            RestoreDC(mem, saved_txt);
        });
    });
}

pub unsafe fn phase_note(hwnd: HWND, dc: HDC) {
    SCENE.with_borrow(|s| {
        let Some(s) = s else { return };
        let mut r = RECT::default();
        GetClientRect(hwnd, &mut r);
        let mut buf = [0u16; 256];
        let n = GetWindowTextW(hwnd, buf.as_mut_ptr(), 256);
        let text = &buf[..=n.max(0) as usize];
        let slide = if s.motion {
            ease_out_cubic(s.phase_note_slide.value.clamp(0.0, 1.0))
        } else {
            1.0
        };
        let c = s.colors;
        with_backbuffer(dc, r, |mem| {
            fill(mem, r, c.panel);
            let dy = ((1.0 - slide) * s.layout.px(3) as f32).round() as i32;
            let fg = lerp_color(c.panel, c.ink, 0.30 + 0.70 * slide);
            let tr = rect(
                r.left,
                r.top + dy,
                (r.right - r.left).max(1),
                (r.bottom - r.top).max(1),
            );
            label_wide(mem, tr, s.fonts.body, fg, text, DT_LEFT);
        });
    });
}

pub unsafe fn metric_chip(hwnd: HWND, dc: HDC, id: Id) {
    SCENE.with_borrow(|s| {
        let Some(s) = s else { return };
        let mut r = RECT::default();
        GetClientRect(hwnd, &mut r);
        let mut buf = [0u16; 128];
        let n = GetWindowTextW(hwnd, buf.as_mut_ptr(), 128).max(0) as usize;
        let text = String::from_utf16_lossy(&buf[..n]);
        let wtext = &buf[..=n];
        let c = s.colors;
        let is_dark = is_dark_colors(c);
        let amber = accent_amber(c);
        let sage = accent_sage(c);
        let fade = if s.motion {
            let sp = if id == Id::ActualBackend {
                s.backend_fade
            } else {
                s.kernel_fade
            };
            sp.value.clamp(0.0, 1.0)
        } else {
            1.0
        };
        let right_align = id == Id::Kernel;
        with_backbuffer(dc, r, |mem| {
            fill(mem, r, c.panel);
            if text.is_empty() || text == "—" {
                label_wide(
                    mem,
                    r,
                    s.fonts.small,
                    c.muted,
                    wtext,
                    if right_align { DT_RIGHT } else { DT_LEFT },
                );
                return;
            }
            let sz = text_size(mem, s.fonts.small, wtext);
            let is_gpu = matches!(text.as_str(), "CUDA" | "OpenCL");
            let is_pending = text == "等待首帧";
            let is_active_cpu = matches!(text.as_str(), "CPU" | "CPU SIMD" | "Rust");
            let show_dot = is_gpu || is_active_cpu || is_pending;
            let pad_x = s.layout.px(6).max(4);
            let dot_extra = if show_dot { s.layout.px(9).max(7) } else { 0 };
            let chip_w = (sz.cx + 2 * pad_x + dot_extra).min((r.right - r.left).max(8));
            let chip_h = (r.bottom - r.top - s.layout.px(2)).max(15);
            let chip_y = r.top + ((r.bottom - r.top) - chip_h) / 2;
            let chip_x = if right_align {
                (r.right - chip_w).max(r.left)
            } else {
                r.left
            };
            let chip_r = rect(chip_x, chip_y, chip_w, chip_h);
            let target_bg = if is_pending {
                lerp_color(c.panel, c.chip, 0.72)
            } else {
                c.chip
            };
            let target_border = if is_gpu {
                lerp_color(c.rule, amber, 0.52)
            } else if is_active_cpu {
                lerp_color(c.rule, sage, 0.50)
            } else {
                c.rule
            };
            let bg = lerp_color(c.panel, target_bg, fade);
            let border = lerp_color(c.panel, target_border, fade);
            chamfered_polygon(mem, chip_r, s.layout.px(4).max(2), bg, border);
            if chip_w > 6 && chip_h > 4 {
                fill(
                    mem,
                    rect(chip_r.left + 1, chip_r.top + 1, chip_w - 3, 1),
                    lerp_color(bg, rgb(0xfffefa), (if is_dark { 0.12 } else { 0.65 }) * fade),
                );
            }
            let mut text_x = chip_r.left + pad_x;
            if show_dot && chip_w > dot_extra + pad_x + 4 {
                let d_r = s.layout.px(2).max(2);
                let d_cx = chip_r.left + pad_x + d_r;
                let d_cy = (chip_r.top + chip_r.bottom) / 2;
                SelectObject(mem, GetStockObject(DC_PEN));
                if is_pending {
                    let ring_col = lerp_color(bg, c.muted, 0.75 * fade);
                    SelectObject(mem, GetStockObject(HOLLOW_BRUSH));
                    SetDCPenColor(mem, ring_col);
                    Ellipse(mem, d_cx - d_r, d_cy - d_r, d_cx + d_r + 1, d_cy + d_r + 1);
                    SelectObject(mem, GetStockObject(DC_BRUSH));
                } else {
                    let dot_target = if is_gpu { amber } else { sage };
                    let d_col = lerp_color(bg, dot_target, fade);
                    SelectObject(mem, GetStockObject(DC_BRUSH));
                    SetDCPenColor(mem, d_col);
                    SetDCBrushColor(mem, d_col);
                    Ellipse(mem, d_cx - d_r, d_cy - d_r, d_cx + d_r + 1, d_cy + d_r + 1);
                }
                text_x += dot_extra;
            }
            let fg_target = if is_pending { c.muted } else { c.ink };
            let fg = lerp_color(bg, fg_target, 0.35 + 0.65 * fade);
            let tr = rect(
                text_x,
                chip_r.top,
                (chip_r.right - text_x - s.layout.px(3)).max(1),
                chip_r.bottom - chip_r.top,
            );
            label_wide(mem, tr, s.fonts.small, fg, wtext, DT_LEFT);
        });
    });
}

pub unsafe fn notice_banner(hwnd: HWND, dc: HDC) {
    SCENE.with_borrow(|s| {
        let Some(s) = s else { return };
        let mut r = RECT::default();
        GetClientRect(hwnd, &mut r);
        let mut buf = [0u16; 512];
        let n = GetWindowTextW(hwnd, buf.as_mut_ptr(), 512);
        let text = String::from_utf16_lossy(&buf[..n.max(0) as usize]);
        let tone = NoticeTone::classify(&text);
        let c = s.colors;
        let is_dark = is_dark_colors(c);
        let amber = accent_amber(c);
        let sage = accent_sage(c);
        let alert_col = accent_alert(c);
        let cut = s.layout.px(8);
        let anim_t = if s.motion {
            s.notice_anim.value.clamp(0.0, 1.0)
        } else {
            1.0
        };
        let (accent, target_bg, target_border) = match tone {
            NoticeTone::Success => (
                sage,
                lerp_color(c.panel, SAGE, if is_dark { 0.18 } else { 0.16 }),
                lerp_color(c.rule, sage, if is_dark { 0.72 } else { 0.65 }),
            ),
            NoticeTone::Alert => (
                alert_col,
                lerp_color(c.panel, ALERT, if is_dark { 0.22 } else { 0.14 }),
                lerp_color(c.rule, alert_col, if is_dark { 0.80 } else { 0.72 }),
            ),
            NoticeTone::Info => (
                amber,
                lerp_color(c.panel, AMBER, if is_dark { 0.19 } else { 0.17 }),
                lerp_color(c.rule, amber, if is_dark { 0.78 } else { 0.72 }),
            ),
        };
        with_backbuffer(dc, r, |mem| {
            fill(mem, r, c.paper);
            let br = RECT {
                left: r.left,
                top: r.top,
                right: r.right,
                bottom: (r.bottom - 1).max(r.top + 4),
            };
            let banner_bg = lerp_color(c.paper, target_bg, 0.35 + 0.65 * anim_t);
            let banner_border = lerp_color(c.paper, target_border, 0.35 + 0.65 * anim_t);
            if br.right - br.left > cut + 2 {
                let sh_col = if is_dark {
                    rgb(0x0a0908)
                } else {
                    lerp_color(c.paper, rgb(0x6e6658), 0.14 * anim_t)
                };
                fill(
                    mem,
                    rect(br.left + 1, br.bottom, (br.right - br.left - cut).max(2), 1),
                    sh_col,
                );
            }
            chamfered_polygon(mem, br, cut, banner_bg, banner_border);
            if br.right - br.left > 6 && br.bottom - br.top > 6 {
                fill(
                    mem,
                    rect(br.left + 1, br.top + 1, (br.right - br.left - 3).max(1), 1),
                    lerp_color(
                        banner_bg,
                        rgb(0xfffefa),
                        (if is_dark { 0.12 } else { 0.68 }) * anim_t,
                    ),
                );
            }
            let full_h = (br.bottom - br.top - 2).max(1);
            let bar_h = ((full_h as f32) * (0.25 + 0.75 * anim_t)).round().max(1.0) as i32;
            let bar_y = br.top + 1 + (full_h - bar_h) / 2;
            let bar_w = s.layout.px(4).max(3);
            fill(
                mem,
                rect(br.left + 1, bar_y, bar_w, bar_h),
                lerp_color(banner_bg, accent, anim_t),
            );
            // Semantic status icon (stroked checkmark for Success, luminous dot for Alert/Info).
            let icon_cx = br.left + bar_w + s.layout.px(14);
            let icon_cy = (br.top + br.bottom) / 2;
            let icon_col = lerp_color(banner_bg, accent, anim_t);
            if tone == NoticeTone::Success {
                let sz = s.layout.px(4).max(3);
                if let Some(_guard) = PenGuard::round_solid(mem, s.layout.px(2).max(2), icon_col) {
                    MoveToEx(mem, icon_cx - sz, icon_cy, null_mut());
                    LineTo(mem, icon_cx - sz / 3, icon_cy + sz * 2 / 3);
                    LineTo(mem, icon_cx + sz, icon_cy - sz * 2 / 3);
                }
            } else {
                let dot_r = s.layout.px(3).max(2);
                let halo_r = dot_r + s.layout.px(2).max(1);
                SelectObject(mem, GetStockObject(DC_PEN));
                SelectObject(mem, GetStockObject(DC_BRUSH));
                let halo_col = lerp_color(banner_bg, accent, 0.28 * anim_t);
                SetDCPenColor(mem, halo_col);
                SetDCBrushColor(mem, halo_col);
                Ellipse(
                    mem,
                    icon_cx - halo_r,
                    icon_cy - halo_r,
                    icon_cx + halo_r + 1,
                    icon_cy + halo_r + 1,
                );
                SetDCPenColor(mem, icon_col);
                SetDCBrushColor(mem, icon_col);
                Ellipse(
                    mem,
                    icon_cx - dot_r,
                    icon_cy - dot_r,
                    icon_cx + dot_r + 1,
                    icon_cy + dot_r + 1,
                );
            }
            let dx = ((1.0 - anim_t) * s.layout.px(8) as f32).round() as i32;
            let text_left = icon_cx + s.layout.px(10) + dx;
            let tr = rect(
                text_left,
                br.top,
                (br.right - text_left - s.layout.px(14)).max(1),
                (br.bottom - br.top).max(1),
            );
            let text_col = lerp_color(banner_bg, c.ink, 0.35 + 0.65 * anim_t);
            label(mem, tr, s.fonts.body, text_col, &text, DT_LEFT);
        });
    });
}

pub unsafe fn daemon_checkbox(hwnd: HWND, dc: HDC, focused: bool, disabled: bool) {
    SCENE.with_borrow(|s| {
        let Some(s) = s else { return };
        let mut r = RECT::default();
        GetClientRect(hwnd, &mut r);
        let mut buf = [0u16; 128];
        let n = GetWindowTextW(hwnd, buf.as_mut_ptr(), 128);
        let text = String::from_utf16_lossy(&buf[..n.max(0) as usize]);
        let anim = s.buttons.get(&Id::Daemon).copied().unwrap_or_default();
        let hover = if disabled {
            0.0
        } else {
            anim.hover.value.clamp(0.0, 1.0)
        };
        let press = if disabled {
            0.0
        } else {
            anim.press.value.clamp(0.0, 1.0)
        };
        let chk_raw = s.daemon_check.value;
        let chk = chk_raw.clamp(0.0, 1.0);
        let c = s.colors;
        let is_dark = is_dark_colors(c);
        let amber = accent_amber(c);
        with_backbuffer(dc, r, |mem| {
            fill(mem, r, c.panel);
            let box_sz = s.layout.px(18).max(12);
            let pop = if s.motion && !disabled {
                ((chk_raw - 1.0).max(0.0) * s.layout.px(2) as f32 * 4.0)
                    .round()
                    .clamp(0.0, 2.0) as i32
            } else {
                0
            };
            let shrink = (press * s.layout.px(1) as f32).round() as i32 - pop;
            let opt_y = s.layout.px(1);
            let bx = (r.left + s.layout.px(3) + shrink).max(r.left + 1);
            let by = (r.top + (r.bottom - r.top - box_sz) / 2 - opt_y + shrink).max(r.top + 1);
            let sz = (box_sz - 2 * shrink).max(8);
            let box_r = rect(bx, by, sz, sz);
            // Warm hover halo around checkbox when hovered.
            if hover > 0.03 && !disabled {
                let pad = s.layout.px(2).max(2);
                let halo_r = rect(
                    (bx - pad).max(r.left),
                    (by - pad).max(r.top),
                    sz + 2 * pad,
                    sz + 2 * pad,
                );
                let halo_col = lerp_color(
                    c.panel,
                    amber,
                    (if is_dark { 0.22 } else { 0.18 }) * hover,
                );
                chamfered_polygon(mem, halo_r, s.layout.px(5).max(3), halo_col, halo_col);
            }
            let box_fill = if disabled {
                lerp_color(c.panel, c.chip, 0.60)
            } else {
                lerp_color(c.chip, AMBER, chk)
            };
            let rest_border = lerp_color(c.rule, c.muted, if is_dark { 0.42 } else { 0.46 });
            let box_border = if disabled {
                c.rule
            } else {
                lerp_color(lerp_color(rest_border, amber, hover * 0.85), amber, chk)
            };
            chamfered_polygon(mem, box_r, s.layout.px(4).max(2), box_fill, box_border);
            if !disabled && sz > 6 {
                fill(
                    mem,
                    rect(box_r.left + 1, box_r.top + 1, sz - 3, 1),
                    lerp_color(
                        box_fill,
                        rgb(0xfffefa),
                        if chk > 0.5 { 0.40 } else if is_dark { 0.12 } else { 0.65 },
                    ),
                );
            }
            if chk > 0.05 {
                let p0 = POINT {
                    x: bx + sz * 24 / 100,
                    y: by + sz * 52 / 100,
                };
                let p1 = POINT {
                    x: bx + sz * 44 / 100,
                    y: by + sz * 72 / 100,
                };
                let p2 = POINT {
                    x: bx + sz * 78 / 100,
                    y: by + sz * 28 / 100,
                };
                if let Some(_guard) = PenGuard::round_solid(
                    mem,
                    s.layout.px(2).max(2),
                    if disabled { c.muted } else { rgb(0x171714) },
                ) {
                    MoveToEx(mem, p0.x, p0.y, null_mut());
                    let seg1 = (chk * 2.0).clamp(0.0, 1.0);
                    let mx = p0.x + ((p1.x - p0.x) as f32 * seg1).round() as i32;
                    let my = p0.y + ((p1.y - p0.y) as f32 * seg1).round() as i32;
                    LineTo(mem, mx, my);
                    if chk > 0.5 {
                        let seg2 = ((chk - 0.5) * 2.0).clamp(0.0, 1.0);
                        let ex = p1.x + ((p2.x - p1.x) as f32 * seg2).round() as i32;
                        let ey = p1.y + ((p2.y - p1.y) as f32 * seg2).round() as i32;
                        LineTo(mem, ex, ey);
                    }
                }
            }
            let tx = bx + sz + s.layout.px(9);
            let tr = rect(
                tx,
                (r.top - opt_y).max(r.top - 1),
                (r.right - tx - s.layout.px(4)).max(1),
                (r.bottom - r.top).max(1),
            );
            label(
                mem,
                tr,
                s.fonts.body,
                if disabled { c.muted } else { c.ink },
                &text,
                DT_LEFT,
            );
            if focused {
                let inset = s.layout.px(2);
                chamfered_outline(
                    mem,
                    rect(
                        tx - inset,
                        r.top + inset,
                        (r.right - tx).max(4),
                        (r.bottom - r.top - 2 * inset).max(4),
                    ),
                    s.layout.px(4),
                    amber,
                );
            }
        });
    });
}

pub unsafe fn backend_combo(hwnd: HWND, dc: HDC, focused: bool, disabled: bool) {
    SCENE.with_borrow(|s| {
        let Some(s) = s else { return };
        let mut r = RECT::default();
        GetClientRect(hwnd, &mut r);
        let sel = SendMessageW(hwnd, CB_GETCURSEL, 0, 0);
        let dropped = SendMessageW(hwnd, CB_GETDROPPEDSTATE, 0, 0) != 0;
        let mut buf = [0u16; 128];
        let text = if sel >= 0 {
            let len = SendMessageW(hwnd, CB_GETLBTEXTLEN, sel as usize, 0);
            if len > 0 && (len as usize) < buf.len() {
                let got = SendMessageW(hwnd, CB_GETLBTEXT, sel as usize, buf.as_mut_ptr() as isize);
                if got > 0 {
                    String::from_utf16_lossy(&buf[..got as usize])
                } else {
                    String::new()
                }
            } else {
                String::new()
            }
        } else {
            String::new()
        };
        let anim = s.buttons.get(&Id::Backend).copied().unwrap_or_default();
        let hover = if disabled {
            0.0
        } else {
            anim.hover.value.clamp(0.0, 1.0)
        };
        let press = if disabled {
            0.0
        } else {
            anim.press.value.clamp(0.0, 1.0)
        };
        let cursor_u = if anim.cursor_u.is_finite() {
            anim.cursor_u.clamp(0.0, 1.0)
        } else {
            0.5
        };
        let open_t = if s.motion {
            s.combo_open.value.clamp(0.0, 1.0)
        } else if dropped {
            1.0
        } else {
            0.0
        };
        let c = s.colors;
        let is_dark = is_dark_colors(c);
        let amber = accent_amber(c);
        with_backbuffer(dc, r, |mem| {
            fill(mem, r, c.panel);
            let hover_fill = lerp_color(c.chip, c.ink, if is_dark { 0.06 } else { 0.04 });
            let bg = if disabled {
                lerp_color(c.panel, c.chip, 0.58)
            } else {
                lerp_color(c.chip, hover_fill, hover.max(open_t))
            };
            let rest_border = lerp_color(c.rule, c.muted, if is_dark { 0.36 } else { 0.42 });
            let border = if disabled {
                lerp_color(c.panel, c.rule, 0.72)
            } else {
                lerp_color(
                    rest_border,
                    amber,
                    (hover * 0.72 + press * 0.35).max(open_t).clamp(0.0, 1.0),
                )
            };
            let lift_f = if disabled {
                0.0
            } else {
                (hover.max(open_t) * (1.0 - press)).clamp(0.0, 1.0)
            };
            let lift_px = if disabled {
                0
            } else {
                hover_lift_px(hover.max(open_t), press, s.layout.scale)
                    .round()
                    .clamp(-1.0, 2.0) as i32
            };
            let rest_drop = 1;
            let br = RECT {
                left: r.left,
                top: (r.top + rest_drop - lift_px).max(r.top),
                right: r.right,
                bottom: (r.bottom - 2 + rest_drop - lift_px).max(r.top + 4),
            };
            let cut = s.layout.px(8);
            if !disabled && br.right - br.left > cut + 2 && br.bottom < r.bottom {
                let sh = if is_dark {
                    lerp_color(c.panel, rgb(0x070605), 0.70 + 0.25 * lift_f)
                } else {
                    lerp_color(c.panel, rgb(0x6e6658), 0.14 + 0.08 * lift_f)
                };
                let sh_w = (br.right - br.left - cut).max(2);
                fill(mem, rect(br.left + 1, br.bottom, sh_w, 1), sh);
                if lift_f > 0.35 && br.bottom + 1 < r.bottom {
                    let sh2 = if is_dark {
                        lerp_color(c.panel, rgb(0x070605), 0.35 * lift_f)
                    } else {
                        lerp_color(c.panel, rgb(0x6e6658), 0.07 * lift_f)
                    };
                    fill(mem, rect(br.left + 2, br.bottom + 1, (sh_w - 2).max(1), 1), sh2);
                }
            }
            chamfered_polygon(mem, br, cut, bg, border);
            if !disabled {
                draw_top_specular(mem, br, bg, is_dark, hover.max(open_t * 0.5), cursor_u, 1.0);
            }
            let arrow_zone = s.layout.px(26);
            let div_x = br.right - arrow_zone;
            if div_x > br.left + 16 && br.bottom - br.top > 12 {
                let pad_v = s.layout.px(6).max(4);
                fill(
                    mem,
                    rect(
                        div_x,
                        br.top + pad_v,
                        1,
                        (br.bottom - br.top - 2 * pad_v).max(2),
                    ),
                    lerp_color(bg, c.rule, 0.78),
                );
            }
            let tr = rect(
                br.left + s.layout.px(10),
                br.top,
                (div_x - br.left - s.layout.px(14)).max(1),
                (br.bottom - br.top).max(1),
            );
            label(
                mem,
                tr,
                s.fonts.body,
                if disabled { c.muted } else { c.ink },
                &text,
                DT_LEFT,
            );
            // Crisp stroked rotating V-chevron via RAII PenGuard (0 GDI leaks).
            let cx = div_x + arrow_zone / 2;
            let cy = (br.top + br.bottom) / 2;
            let aw = s.layout.px(4).max(3);
            let ah = s.layout.px(3).max(2);
            let dir = 1.0 - 2.0 * open_t;
            let wing_y = (cy as f32 - (ah as f32 * 0.55) * dir).round() as i32;
            let tip_y = (cy as f32 + (ah as f32 * 0.85) * dir).round() as i32;
            let arrow_col = if disabled {
                c.muted
            } else {
                lerp_color(c.muted, amber, (0.30 + 0.70 * hover).max(open_t).clamp(0.0, 1.0))
            };
            if let Some(_guard) = PenGuard::round_solid(mem, s.layout.px(2).max(2), arrow_col) {
                MoveToEx(mem, cx - aw, wing_y, null_mut());
                LineTo(mem, cx, tip_y);
                LineTo(mem, cx + aw, wing_y);
            }
            if focused {
                let inset = s.layout.px(2);
                let w = (br.right - br.left - 2 * inset).max(4);
                let h = (br.bottom - br.top - 2 * inset).max(4);
                chamfered_outline(
                    mem,
                    rect(br.left + inset, br.top + inset, w, h),
                    s.layout.px(6),
                    amber,
                );
            }
        });
    });
}

pub unsafe fn combo_item(d: &DRAWITEMSTRUCT) {
    if d.itemID == u32::MAX {
        return;
    }
    SCENE.with_borrow(|s| {
        let Some(s) = s else { return };
        let mut buf = [0u16; 128];
        let len = SendMessageW(d.hwndItem, CB_GETLBTEXTLEN, d.itemID as usize, 0);
        let text = if len > 0 && (len as usize) < buf.len() {
            let got = SendMessageW(
                d.hwndItem,
                CB_GETLBTEXT,
                d.itemID as usize,
                buf.as_mut_ptr() as isize,
            );
            if got > 0 {
                String::from_utf16_lossy(&buf[..got as usize])
            } else {
                String::new()
            }
        } else {
            String::new()
        };
        let r = d.rcItem;
        let selected = d.itemState & ODS_SELECTED != 0;
        let current = SendMessageW(d.hwndItem, CB_GETCURSEL, 0, 0) == d.itemID as isize;
        let c = s.colors;
        let amber = accent_amber(c);
        with_backbuffer(d.hDC, r, |mem| {
            let bg = if selected {
                AMBER
            } else if current {
                lerp_color(c.panel, c.chip, 0.55)
            } else {
                c.panel
            };
            let fg = if selected { rgb(0x171714) } else { c.ink };
            fill(mem, r, bg);
            if selected || current {
                let bar_w = s.layout.px(3).max(2);
                let pad_y = s.layout.px(4).max(2);
                fill(
                    mem,
                    rect(
                        r.left + s.layout.px(2),
                        r.top + pad_y,
                        bar_w,
                        (r.bottom - r.top - 2 * pad_y).max(1),
                    ),
                    if selected { rgb(0x171714) } else { amber },
                );
            }
            let check_space = if current { s.layout.px(24) } else { s.layout.px(10) };
            let tr = rect(
                r.left + s.layout.px(11),
                r.top,
                (r.right - r.left - s.layout.px(11) - check_space).max(1),
                (r.bottom - r.top).max(1),
            );
            label(mem, tr, s.fonts.body, fg, &text, DT_LEFT);
            if current {
                let cx = r.right - s.layout.px(12);
                let cy = (r.top + r.bottom) / 2;
                let sz = s.layout.px(4).max(3);
                let chk_col = if selected { rgb(0x171714) } else { amber };
                if let Some(_guard) = PenGuard::round_solid(mem, s.layout.px(2).max(2), chk_col) {
                    MoveToEx(mem, cx - sz, cy, null_mut());
                    LineTo(mem, cx - sz / 3, cy + sz * 2 / 3);
                    LineTo(mem, cx + sz, cy - sz * 2 / 3);
                }
            }
            if !selected && r.bottom - r.top > 4 {
                fill(
                    mem,
                    rect(r.left + s.layout.px(8), r.bottom - 1, (r.right - r.left - s.layout.px(16)).max(1), 1),
                    lerp_color(bg, c.rule, 0.30),
                );
            }
        });
    });
}

pub unsafe fn ledger_scrollbar_geometry(
    hwnd: HWND,
    layout: Layout,
    scroll_val: f32,
) -> Option<(i32, i32, i32, f32)> {
    let count = SendMessageW(hwnd, LB_GETCOUNT, 0, 0).max(0) as i32;
    let item_h = (SendMessageW(hwnd, LB_GETITEMHEIGHT, 0, 0) as i32).max(1);
    let mut r = RECT::default();
    GetClientRect(hwnd, &mut r);
    let view_h = (r.bottom - r.top).max(0);
    let content_h = count.saturating_mul(item_h);
    let max_scroll = (content_h - view_h).max(0) as f32;
    let pad_y = layout.px(4).max(3);
    let track_top = r.top + pad_y;
    let track_h = view_h - 2 * pad_y;
    if max_scroll <= 0.5 || track_h < 12 {
        return None;
    }
    let base_thumb = ((view_h as f32 / content_h as f32) * track_h as f32)
        .round()
        .max(layout.px(24).max(18) as f32)
        .min(track_h as f32);
    let eff = scroll_rubber_band(scroll_val, max_scroll, view_h as f32);
    let over = if eff < 0.0 {
        -eff
    } else if eff > max_scroll {
        eff - max_scroll
    } else {
        0.0
    };
    let thumb_h = (base_thumb - over * 0.45)
        .round()
        .max(layout.px(14).max(12) as f32)
        .min(track_h as f32) as i32;
    let ratio = (eff / max_scroll).clamp(0.0, 1.0);
    let thumb_y = track_top + ((track_h - thumb_h) as f32 * ratio).round() as i32;
    Some((track_top, thumb_y, thumb_h, max_scroll))
}

#[allow(clippy::too_many_arguments)]
unsafe fn draw_parsed_jump_row(
    mem: HDC,
    s: &Scene,
    left_x: i32,
    right_x: i32,
    top_y: i32,
    row_h: i32,
    row_bg: u32,
    fg: u32,
    ease: f32,
    vis_fade: f32,
    selected: bool,
    tabular_idx_w: i32,
    parsed: ParsedJumpLog<'_>,
) {
    let c = s.colors;
    let is_dark = is_dark_colors(c);
    let usable_w = (right_x - left_x).max(1);
    let hold_w = s.layout.px(78).min(usable_w * 35 / 100);
    let col_alpha = ((0.25 + 0.75 * ease) * vis_fade).clamp(0.0, 1.0);
    let muted_fg = lerp_color(row_bg, c.muted, col_alpha);
    let outcome_col = if parsed.outcome.contains("结束") || parsed.outcome.contains("失败") {
        lerp_color(row_bg, accent_alert(c), col_alpha)
    } else if parsed.outcome.contains("落地") {
        let landed_col = if is_dark {
            lerp_color(accent_sage(c), rgb(0xd8f3e2), 0.28)
        } else {
            accent_sage(c)
        };
        lerp_color(row_bg, landed_col, col_alpha)
    } else {
        fg
    };
    let score_col = if selected {
        fg
    } else {
        lerp_color(row_bg, lerp_color(c.ink, accent_amber(c), 0.28), col_alpha)
    };
    if usable_w >= s.layout.px(248) {
        let idx_w = s.layout.px(54).max(tabular_idx_w + s.layout.px(2)).min(usable_w / 4);
        let out_w = s.layout.px(56).min(usable_w / 4);
        let gap = s.layout.px(6).max(4);
        let mut x = left_x;
        label(mem, rect(x, top_y, idx_w, row_h), s.fonts.small, muted_fg, parsed.index, DT_LEFT);
        x += idx_w + gap;
        label(mem, rect(x, top_y, out_w, row_h), s.fonts.log, outcome_col, parsed.outcome, DT_LEFT);
        x += out_w + gap;
        let score_w = (right_x - hold_w - gap - x).max(16);
        label(mem, rect(x, top_y, score_w, row_h), s.fonts.log, score_col, parsed.score, DT_LEFT);
        label(
            mem,
            rect(right_x - hold_w, top_y, hold_w, row_h),
            s.fonts.small,
            muted_fg,
            parsed.hold,
            DT_RIGHT,
        );
    } else if usable_w >= s.layout.px(168) {
        let gap = s.layout.px(5).max(3);
        let compact_hold_w = s.layout.px(66).min(usable_w * 36 / 100);
        let left_limit = (right_x - compact_hold_w - gap).max(left_x + 20);
        let left_w = left_limit - left_x;
        let idx_w = s
            .layout
            .px(48)
            .max(tabular_idx_w + s.layout.px(2))
            .min(left_w * 42 / 100);
        let out_w = s.layout.px(44).min((left_w - idx_w - gap).max(12));
        let mut x = left_x;
        label(mem, rect(x, top_y, idx_w, row_h), s.fonts.small, muted_fg, parsed.index, DT_LEFT);
        x += idx_w + gap;
        let rem_after_idx = (left_limit - x).max(0);
        if rem_after_idx > out_w + gap + 18 {
            label(mem, rect(x, top_y, out_w, row_h), s.fonts.log, outcome_col, parsed.outcome, DT_LEFT);
            x += out_w + gap;
            label(
                mem,
                rect(x, top_y, (left_limit - x).max(12), row_h),
                s.fonts.log,
                score_col,
                parsed.score,
                DT_LEFT,
            );
        } else if rem_after_idx > 10 {
            let tail = format!("{}  {}", parsed.outcome, parsed.score);
            label(mem, rect(x, top_y, rem_after_idx, row_h), s.fonts.log, fg, &tail, DT_LEFT);
        }
        label(
            mem,
            rect(right_x - compact_hold_w, top_y, compact_hold_w, row_h),
            s.fonts.small,
            muted_fg,
            parsed.hold,
            DT_RIGHT,
        );
    } else {
        let full = format!(
            "{} {} {} {}",
            parsed.index, parsed.outcome, parsed.score, parsed.hold
        );
        label(mem, rect(left_x, top_y, usable_w, row_h), s.fonts.log, fg, &full, DT_LEFT);
    }
}

pub unsafe fn ledger_view(hwnd: HWND, dc: HDC) {
    SCENE.with_borrow(|s| {
        let Some(s) = s else { return };
        let mut r = RECT::default();
        GetClientRect(hwnd, &mut r);
        let w = r.right - r.left;
        let h = r.bottom - r.top;
        if w <= 0 || h <= 0 {
            return;
        }
        let count = SendMessageW(hwnd, LB_GETCOUNT, 0, 0).max(0) as i32;
        let item_h = (SendMessageW(hwnd, LB_GETITEMHEIGHT, 0, 0) as i32).max(1);
        let sel = SendMessageW(hwnd, LB_GETCURSEL, 0, 0);
        let content_h = count.saturating_mul(item_h);
        let max_scroll = (content_h - h).max(0) as f32;
        let raw_scroll = if s.ledger_scroll.value.is_finite() {
            s.ledger_scroll.value
        } else {
            s.ledger_scroll.target
        };
        let eff_scroll = if s.motion {
            scroll_rubber_band(raw_scroll, max_scroll, h as f32)
        } else {
            raw_scroll.clamp(0.0, max_scroll)
        };
        let scroll_px = eff_scroll.round() as i32;
        let sb_geom = ledger_scrollbar_geometry(hwnd, s.layout, raw_scroll);
        let right_margin = if sb_geom.is_some() {
            s.layout.px(15).max(13)
        } else {
            s.layout.px(8).max(6)
        };
        let c = s.colors;
        let is_dark_theme = is_dark_colors(c);
        let amber = accent_amber(c);

        with_backbuffer(dc, r, |mem| {
            fill(mem, r, c.panel);
            if count > 0 {
                let first = (scroll_px / item_h - 1).clamp(0, count);
                let last = ((scroll_px + h) / item_h + 2).clamp(0, count);
                // Hoist tabular jump-index measurement once per paint instead of per visible row.
                let tabular_idx_w =
                    with_wide_scratch("第 99 跳", |wt| text_size(mem, s.fonts.small, wt).cx);
                LEDGER_WBUF.with_borrow_mut(|buf| {
                    for idx in first..last {
                        let row_top = r.top + idx * item_h - scroll_px;
                        let row_bot = row_top + item_h;
                        if row_bot <= r.top || row_top >= r.bottom {
                            continue;
                        }
                        // Dissolve partially clipped rows symmetrically at both top & bottom edges
                        // so <58%-visible decapitated glyphs or slivers never appear during scroll.
                        let vis_fade = if row_top < r.top || row_bot > r.bottom {
                            let vis_px = (row_bot.min(r.bottom) - row_top.max(r.top)).max(0);
                            let vis_frac = vis_px as f32 / item_h.max(1) as f32;
                            smootherstep(0.58, 0.95, vis_frac)
                        } else {
                            1.0
                        };
                        if vis_fade <= 0.02 {
                            continue;
                        }
                        let len = SendMessageW(hwnd, LB_GETTEXTLEN, idx as usize, 0);
                        if !(0..=4096).contains(&len) {
                            continue;
                        }
                        let needed = len as usize + 1;
                        if buf.len() < needed {
                            buf.resize(needed, 0);
                        }
                        let got = SendMessageW(
                            hwnd,
                            LB_GETTEXT,
                            idx as usize,
                            buf.as_mut_ptr() as isize,
                        );
                        if got < 0 {
                            continue;
                        }
                        let got_len = (got as usize).min(len as usize);
                        let row_r = rect(r.left, row_top, w, item_h);
                        let selected = sel == idx as isize;
                        let even = (idx as u32).is_multiple_of(2);
                        let zebra = if even {
                            c.panel
                        } else {
                            lerp_color(c.panel, c.paper, if is_dark_theme { 0.42 } else { 0.38 })
                        };
                        let bg = if selected {
                            lerp_color(zebra, AMBER, 0.22)
                        } else {
                            zebra
                        };
                        let entry = s.log_items.get(idx as usize).copied();
                        let mut bar_col = if selected {
                            AMBER
                        } else {
                            entry
                                .map(|(_, _, tone)| tone)
                                .unwrap_or(LogTone::Normal)
                                .bar_color(c)
                        };
                        let mut row_bg = bg;
                        let mut fg = c.ink;
                        let mut slide_x = 0;
                        let mut bar_grow = 1.0_f32;
                        let mut ease = 1.0_f32;
                        if s.motion {
                            if let Some((_, added_at, _)) = entry {
                                let age = s.frame_time.saturating_duration_since(added_at);
                                if age < LOG_ENTRY_DURATION {
                                    let p = age.as_secs_f32() / LOG_ENTRY_DURATION.as_secs_f32();
                                    ease = ease_out_cubic(p);
                                    slide_x =
                                        ((1.0 - ease) * s.layout.px(11) as f32).round() as i32;
                                    row_bg = lerp_color(bg, bar_col, 0.16 * (1.0 - ease));
                                    fg = lerp_color(row_bg, c.ink, 0.25 + 0.75 * ease);
                                    bar_col = lerp_color(row_bg, bar_col, ease);
                                    bar_grow = 0.15 + 0.85 * ease;
                                }
                            }
                        }
                        if vis_fade < 0.999 {
                            row_bg = lerp_color(c.panel, row_bg, vis_fade);
                            bar_col = lerp_color(c.panel, bar_col, vis_fade);
                            fg = lerp_color(c.panel, fg, vis_fade);
                        }

                        fill(mem, row_r, row_bg);
                        let bar_w = s.layout.px(3).max(2);
                        let pad_y = s.layout.px(3).max(2);
                        let full_bar_h = (item_h - 2 * pad_y).max(1);
                        let bar_h = ((full_bar_h as f32) * bar_grow).round().max(1.0) as i32;
                        fill(
                            mem,
                            rect(row_r.left + s.layout.px(2), row_top + pad_y, bar_w, bar_h),
                            bar_col,
                        );

                        let text_l = row_r.left + s.layout.px(11) + slide_x;
                        let text_r = (row_r.right - right_margin).max(text_l + 4);
                        let line_str = String::from_utf16_lossy(&buf[..got_len]);
                        if let Some(parsed) = parse_jump_log(&line_str) {
                            draw_parsed_jump_row(
                                mem, s, text_l, text_r, row_top, item_h, row_bg, fg, ease,
                                vis_fade, selected, tabular_idx_w, parsed,
                            );
                        } else {
                            let mut tr = rect(text_l, row_top, (text_r - text_l).max(1), item_h);
                            let old_font = SelectObject(mem, s.fonts.log);
                            SetBkMode(mem, TRANSPARENT as i32);
                            SetTextColor(mem, fg);
                            DrawTextW(
                                mem,
                                buf.as_ptr(),
                                got_len as i32,
                                &mut tr,
                                DT_LEFT
                                    | DT_VCENTER
                                    | DT_SINGLELINE
                                    | DT_END_ELLIPSIS
                                    | DT_NOPREFIX,
                            );
                            SelectObject(mem, old_font);
                        }
                        if item_h > 4 {
                            fill(
                                mem,
                                rect(
                                    row_r.left + s.layout.px(10),
                                    row_bot - 1,
                                    (row_r.right - row_r.left - right_margin - s.layout.px(10))
                                        .max(1),
                                    1,
                                ),
                                lerp_color(row_bg, c.rule, 0.24 * vis_fade),
                            );
                        }
                    }
                });
            }

            // Sleek thin minimalist Apple-style custom scrollbar overlay (3px -> 5px on hover/drag).
            if let Some((track_top, thumb_y, thumb_h, _)) = sb_geom {
                let hover = if s.ledger_sb_dragging {
                    1.0
                } else if s.motion {
                    s.ledger_sb_hover.value.clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let alpha = if s.motion {
                    s.ledger_sb_alpha.value.clamp(0.0, 1.0)
                } else {
                    0.65
                };
                let eff_alpha = 0.32 + 0.68 * alpha.max(hover);
                let base_w = s.layout.px(3).max(3) as f32;
                let extra_w = s.layout.px(2).max(2) as f32;
                let thumb_w = (base_w + hover * extra_w).round() as i32;
                let right_pad = s.layout.px(3).max(2);
                let thumb_x = (r.right - right_pad - thumb_w).max(r.left + 1);
                let track_h = (r.bottom - track_top - s.layout.px(4).max(3)).max(8);

                // Subtle whisper-quiet track groove when hovered or dragging.
                if hover > 0.05 {
                    let track_col = lerp_color(
                        c.panel,
                        c.track,
                        (if is_dark_theme { 0.65 } else { 0.72 }) * hover,
                    );
                    fill(mem, rect(thumb_x, track_top, thumb_w, track_h), track_col);
                }
                let thumb_target = lerp_color(
                    c.muted,
                    amber,
                    (0.28 * hover + if s.ledger_sb_dragging { 0.68 } else { 0.0 }).clamp(0.0, 1.0),
                );
                let thumb_col = lerp_color(c.panel, thumb_target, eff_alpha);
                fill(mem, rect(thumb_x + 1, thumb_y, thumb_w - 2, 1), thumb_col);
                fill(mem, rect(thumb_x, thumb_y + 1, thumb_w, thumb_h - 2), thumb_col);
                fill(mem, rect(thumb_x + 1, thumb_y + thumb_h - 1, thumb_w - 2, 1), thumb_col);
            }
        });
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reduced_motion_is_static_and_normal_motion_finishes() {
        let start = Instant::now();
        let jump = Jump::next(None, start);
        let during = start + std::time::Duration::from_millis(100);
        let frame = animation_frame(true, during, start, Some(jump));
        assert!(frame.0 > 0. && frame.0 < 1. && frame.1.lift > 0.);
        assert_eq!(
            animation_frame(false, during, start, Some(jump)),
            (1., jump.rest())
        );
        assert_eq!(
            animation_frame(
                true,
                start + std::time::Duration::from_secs(1),
                start,
                Some(jump)
            ),
            (1., jump.rest())
        );
    }

    #[test]
    fn phase_tone_and_color_interpolation_match_semantics() {
        let light = Colors::new(false);
        let dark = Colors::new(true);
        assert_eq!(SAGE, rgb(0x68a680));
        assert!(is_dark_colors(dark));
        assert!(!is_dark_colors(light));
        assert_eq!(
            PhaseTone::for_phase("playing", false),
            PhaseTone::Active
        );
        assert_eq!(
            PhaseTone::for_phase("capture_blocked", false),
            PhaseTone::Alert
        );
        assert_eq!(
            PhaseTone::for_phase("stopped", true),
            PhaseTone::Alert
        );
        assert_eq!(
            PhaseTone::for_phase("stopped", false),
            PhaseTone::Idle
        );
        assert_eq!(lerp_color(light.paper, light.ink, 0.0), light.paper);
        assert_eq!(lerp_color(light.paper, light.ink, 1.0), light.ink);
        assert_eq!(lerp_color(dark.paper, dark.ink, f32::NAN), dark.paper);
        assert_eq!(lerp_color(dark.paper, dark.ink, f32::INFINITY), dark.paper);
    }

    #[test]
    fn downsample_2x_avx2_matches_scalar_bit_exact() {
        for w in [0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 63, 64, 65] {
            let r0: Vec<u32> = (0..w * 2)
                .map(|i| {
                    let b = ((i * 73 + 17) & 0xff) as u32;
                    let g = ((i * 131 + 29) & 0xff) as u32;
                    let r = ((i * 197 + 53) & 0xff) as u32;
                    let a = ((i * 41) & 0xff) as u32;
                    b | (g << 8) | (r << 16) | (a << 24)
                })
                .collect();
            let r1: Vec<u32> = (0..w * 2)
                .map(|i| {
                    let b = ((i * 59 + 211) & 0xff) as u32;
                    let g = ((i * 89 + 11) & 0xff) as u32;
                    let r = ((i * 23 + 251) & 0xff) as u32;
                    let a = 0xff;
                    b | (g << 8) | (r << 16) | (a << 24)
                })
                .collect();
            let mut expected = vec![0u32; w];
            let mut actual = vec![0u32; w];
            downsample_2x_row_scalar(&r0, &r1, &mut expected);
            downsample_2x_row(&r0, &r1, &mut actual);
            assert_eq!(actual, expected, "width={w}");
        }
    }

    #[test]
    fn expand_2x_avx2_matches_scalar_bit_exact_and_round_trips() {

        for w in [0usize, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 67] {
            let src: Vec<u32> = (0..w)
                .map(|i| {
                    let b = ((i * 73 + 17) & 0xff) as u32;
                    let g = ((i * 131 + 29) & 0xff) as u32;
                    let r = ((i * 197 + 53) & 0xff) as u32;
                    b | (g << 8) | (r << 16)
                })
                .collect();
            let mut exp0 = vec![0u32; w * 2];
            let mut exp1 = vec![0u32; w * 2];
            let mut act0 = vec![0u32; w * 2];
            let mut act1 = vec![0u32; w * 2];
            expand_2x_row_scalar(&src, &mut exp0, &mut exp1);
            expand_2x_row(&src, &mut act0, &mut act1);
            assert_eq!(act0, exp0, "row0 width={w}");
            assert_eq!(act1, exp1, "row1 width={w}");

            // 2x2 downsample of an expanded 1x row recovers the exact 1x pixels bit-for-bit.
            let mut round = vec![0u32; w];
            downsample_2x_row(&act0, &act1, &mut round);
            assert_eq!(round, src, "round-trip width={w}");
        }
    }

    #[test]
    fn log_tone_classification_matches_semantics() {
        assert_eq!(
            LogTone::classify("第 3 跳　已落地　分数 12　蓄力 420 ms"),
            LogTone::Landed
        );
        assert_eq!(
            LogTone::classify("第 4 跳　本局结束　分数 12　蓄力 510 ms"),
            LogTone::Alert
        );
        assert_eq!(LogTone::classify("本轮实际识别后端：simd"), LogTone::Info);
        assert_eq!(LogTone::classify("已暂停，可以切换窗口。"), LogTone::Normal);
    }

    #[test]
    fn block_style_is_deterministic_and_respects_anchor_and_milestones() {
        assert_eq!(block_style(0), BlockStyle::SteppedPlinth);
        assert_eq!(block_style(-2), BlockStyle::SteppedPlinth);
        assert_eq!(block_style(5), BlockStyle::MilestonePillar);
        assert_eq!(block_style(10), BlockStyle::MilestonePillar);
        assert_eq!(block_style(25), BlockStyle::MilestonePillar);

        let mut seen = [false; 5];
        for k in 0..=20 {
            let s0 = block_style(k);
            let s1 = block_style(k);
            assert_eq!(s0, s1);
            let idx = match s0 {
                BlockStyle::SteppedPlinth => 0,
                BlockStyle::TieredMonument => 1,
                BlockStyle::MachinedDrum => 2,
                BlockStyle::InlaidCourtyard => 3,
                BlockStyle::MilestonePillar => 4,
            };
            seen[idx] = true;
            let ws = block_width_scale(k);
            assert!((0.90..=1.06).contains(&ws), "k={k} width_scale={ws}");
        }
        assert!(seen.into_iter().all(|v| v), "expected all 5 block archetypes");
    }

    #[test]
    fn diagram_cache_key_tracks_motion_alert_combo_spot_and_charging() {
        let dark = Colors::new(true);
        let pose = Pose::default();
        let spot = (0.23, 0.72);
        let base = build_diagram_cache_key(
            600, 320, 1.0, dark, 1.0, pose, false, false, 0, 1.0, 0.0, spot, 0, 1.0, false,
        )
        .expect("reduced motion idle caches");
        let with_alert = build_diagram_cache_key(
            600, 320, 1.0, dark, 1.0, pose, false, true, 0, 1.0, 0.0, spot, 0, 1.0, false,
        )
        .unwrap();
        let with_combo = build_diagram_cache_key(
            600, 320, 1.0, dark, 1.0, pose, false, false, 3, 1.0, 0.0, spot, 0, 1.0, false,
        )
        .unwrap();
        let with_badge = build_diagram_cache_key(
            600, 320, 1.0, dark, 1.0, pose, false, false, 3, 1.12, 0.0, spot, 0, 1.0, false,
        )
        .unwrap();
        let with_spot = build_diagram_cache_key(
            600, 320, 1.0, dark, 1.0, pose, false, false, 0, 1.0, 0.0, (0.55, 0.62), 0, 1.0, false,
        )
        .unwrap();
        let with_tile_fp = build_diagram_cache_key(
            600, 320, 1.0, dark, 1.0, pose, false, false, 0, 1.0, 0.0, spot, 42, 1.0, false,
        )
        .unwrap();
        let with_target_sz = build_diagram_cache_key(
            600, 320, 1.0, dark, 1.0, pose, false, false, 0, 1.0, 0.0, spot, 0, 0.58, false,
        )
        .unwrap();
        let mut tilted = pose;
        tilted.tilt = 0.22;
        let with_tilt = build_diagram_cache_key(
            600, 320, 1.0, dark, 1.0, tilted, false, false, 0, 1.0, 0.0, spot, 0, 1.0, false,
        )
        .unwrap();
        let with_charge_rm = build_diagram_cache_key(
            600, 320, 1.0, dark, 1.0, pose, false, false, 0, 1.0, 0.85, spot, 0, 1.0, true,
        )
        .expect("reduced motion caches even during charging/ripple");
        let with_motion = build_diagram_cache_key(
            600, 320, 1.0, dark, 1.0, pose, true, false, 0, 1.0, 0.0, spot, 0, 1.0, false,
        )
        .unwrap();

        assert_ne!(base, with_alert);
        assert_ne!(base, with_combo);
        assert_ne!(with_combo, with_badge);
        assert_ne!(base, with_spot);
        assert_ne!(base, with_tile_fp);
        assert_ne!(base, with_target_sz);
        assert_ne!(base, with_tilt);
        assert_ne!(base, with_charge_rm);
        assert_ne!(base, with_motion);

        assert!(build_diagram_cache_key(
            600, 320, 1.0, dark, 1.0, pose, true, false, 0, 1.0, 0.50, spot, 0, 1.0, false,
        )
        .is_none());
        assert!(build_diagram_cache_key(
            600, 320, 1.0, dark, 1.0, pose, true, false, 0, 1.0, 0.0, spot, 0, 1.0, true,
        )
        .is_none());
    }

    #[test]
    fn footer_telemetry_pixels_and_window_bounds_do_not_overlap() {
        for (w, h, top) in [
            (720, 560, 144),
            (720, 560, 178),
            (1200, 830, 144),
            (1200, 830, 178),
            (1440, 860, 144),
            (1440, 860, 178),
        ] {
            let l = Layout::new(w, h, 96, top, DEFAULT_RATIOS, [0; 3]);
            let win = l.bounds(Id::Window);
            let tel = l.footer_telemetry_pixels();
            let dot = l.conn_dot_pixels();
            let cd = l.bounds(Id::Countdown);
            assert!(dot.right <= win.left, "({w}x{h}) dot vs win");
            assert!(
                win.right <= cd.left,
                "({w}x{h}) Window right ({}) must not overlap Countdown left ({})",
                win.right,
                cd.left
            );
            if l.status_layout().show_telemetry {
                assert!(tel.right > tel.left && tel.bottom > tel.top);
                assert!(
                    cd.right <= tel.left,
                    "({w}x{h}) Countdown right ({}) must not overlap telemetry left ({})",
                    cd.right,
                    tel.left
                );
            }
            // Verify metrics footer chips stay strictly disjoint.
            let ab = l.bounds(Id::ActualBackend);
            let kr = l.bounds(Id::Kernel);
            assert!(ab.right > ab.left && kr.right > kr.left);
            assert!(ab.right < kr.left, "({w}x{h}) ActualBackend overlaps Kernel");
            // Verify controls buttons stay strictly disjoint & non-empty.
            let p = l.bounds(Id::Primary);
            let st = l.bounds(Id::Stop);
            let ck = l.bounds(Id::Check);
            assert!(p.right < st.left && st.right < ck.left, "({w}x{h}) buttons overlap");
            // Verify card 0 frame hover dirty strips never intersect the 2x SSAA diorama.
            let board = l.diagram_pixels();
            for strip in l.card_frame_dirty_rects(0) {
                assert_eq!(
                    unsafe { IntersectRect(&mut RECT::default(), &strip, &board) },
                    0,
                    "({w}x{h}) card 0 hover frame strip must not invalidate diorama"
                );
            }
            // Verify hero score & sparkline stay strictly disjoint when sparkline is visible.
            let sc = l.bounds(Id::Score);
            let sp = l.sparkline_pixels();
            if sp.right > sp.left {
                assert!(sc.right <= sp.left, "({w}x{h}) Score overlaps sparkline");
            }
            // Verify card_index_at & metric_row_at hit test accurately.
            let c0 = l.pixels(l.card_logical_rect(0));
            assert_eq!(l.card_index_at(c0.left + 4, c0.top + 4), Some(0));
            let mr1 = l.metric_row_pixels(1);
            assert_eq!(l.metric_row_at(mr1.left + 4, mr1.top + 4), Some(1));
            let tp = l.top_pill_pixels();
            assert!(tp.right > tp.left && tp.bottom > tp.top);
        }

        let narrow = Layout::new(700, 550, 96, 144, [0.45, 0.66, 0.66], [0; 3]);
        let narrow_win = narrow.bounds(Id::Window);
        assert!(narrow_win.right - narrow_win.left >= 30);
    }

    #[test]
    fn phase_pill_width_is_bounded_and_optical() {
        unsafe {
            let l = Layout::new(1200, 830, 96, 144, DEFAULT_RATIOS, [0; 3]);
            let fonts = Fonts::new(l, 12);
            let w_idle = measure_phase_pill_width(&fonts, l, "待机");
            let w_run = measure_phase_pill_width(&fonts, l, "自动连跳中");
            let w_long = measure_phase_pill_width(&fonts, l, "非常长的一段状态文字标签测试");
            assert!((88.0..=154.0).contains(&w_idle), "w_idle={w_idle}");
            assert!((88.0..=154.0).contains(&w_run), "w_run={w_run}");
            assert_eq!(w_long, 154.0);
            assert!(w_idle <= w_run, "idle={w_idle} run={w_run}");
        }
    }

    #[test]
    fn reduced_motion_freezes_charge_kinetics_and_pose() {
        let static_k = charge_kinetics(false, 1.0, 2.5, 1.23);
        assert_eq!(static_k, (0.0, 0.0, 0.0, 0.0));

        let (pulse, crouch, lean, comp) = charge_kinetics(true, 1.0, 1.2, 0.4);
        assert!((0.0..=1.0).contains(&pulse));
        assert!(crouch > 0.0 && crouch <= 0.20);
        assert!(lean > 0.0 && lean <= 0.12);
        assert!(comp > 0.0 && comp <= 1.0);
    }

    #[test]
    fn offscreen_scene_renders_dark_light_diorama_and_releases_cleanly() {
        unsafe {
            let screen = GetDC(null_mut());
            assert!(!screen.is_null());
            let mut dib = Surface::default();
            assert!(dib.ensure(screen, 1040, 720));
            ReleaseDC(null_mut(), screen);

            let now = Instant::now();
            let make_scene = |dark: bool, fast_resize: bool, charging: f32, alert: bool| -> Scene {
                let layout = Layout::new(1040, 720, 96, 144, DEFAULT_RATIOS, [0; 3]);
                let colors = Colors::new(dark);
                let tone = if alert {
                    PhaseTone::Alert
                } else if charging > 0.0 {
                    PhaseTone::Active
                } else {
                    PhaseTone::Idle
                };
                let tc = tone.colors(colors);
                let mut jump = Jump::next(None, now - Duration::from_millis(420)).with_bullseye(true);
                jump.combo = 3;
                Scene {
                    layout,
                    colors,
                    fonts: Fonts::new(layout, 12),
                    log_size: 12,
                    motion: true,
                    transition: now - Duration::from_secs(2),
                    frame_time: now,
                    landing: Some(jump),
                    notice: false,
                    drag: None,
                    hovered_divider: None,
                    divider_hover: [Spring::hover(0.0); 3],
                    rollers: HashMap::new(),
                    buttons: HashMap::new(),
                    theme_thumb: Spring::bouncy(if dark { 1.0 } else { 0.0 }),
                    charging: Spring::smooth(charging),
                    charge_started: (charging > 0.0).then_some(now - Duration::from_millis(320)),
                    daemon_check: Spring::elastic(1.0),
                    phase_tone: tone,
                    phase_prev_colors: tc,
                    phase_target_colors: tc,
                    phase_blend: Spring::snappy(1.0),
                    phase_slide: Spring::snappy(1.0),
                    phase_note_slide: Spring::snappy(1.0),
                    phase_beacon_active: charging > 0.0,
                    top_sheen_active: charging > 0.0,
                    primary_live: charging > 0.0,
                    primary_slide: Spring::snappy(1.0),
                    primary_prev_text: String::new(),
                    conn_state: ConnState::Connected,
                    log_count: 4,
                    countdown_ratio: None,
                    countdown_spring: Spring::pulse(0.0),
                    hit_gauge: Spring::smooth(0.75),
                    land_gauge: Spring::smooth(0.92),
                    score_flash: Spring::pulse(0.0),
                    score_flash_strong: false,
                    jumps_flash: Spring::pulse(0.0),
                    copy_flash: Spring::snappy(0.0),
                    combo_open: Spring::snappy(0.0),
                    notice_anim: Spring::reveal(1.0),
                    backend_fade: Spring::snappy(1.0),
                    kernel_fade: Spring::snappy(1.0),
                    log_items: VecDeque::new(),
                    fast_resize,
                    font_scale: layout.scale,
                    combo_streak: 3,
                    combo_badge: Spring::pop(1.0),
                    stage_spot: Spring2D::new(0.45, 0.66, 0.34, 0.90),
                    footer_telemetry: "蓄力 420 ms · 连击 ×3".into(),
                    conn_pulse_active: true,
                    stage_alert: alert,
                    card_hover: [Spring::card(0.0); 4],
                    hovered_card: None,
                    hovered_metric_row: None,
                    metric_row_flash: [Spring::pulse(0.0); 4],
                    cadence_bars: {
                        let mut bars = [CadenceBar::default(); CADENCE_HISTORY_CAP];
                        for (i, b) in bars.iter_mut().take(6).enumerate() {
                            b.height = Spring::pop(0.35 + 0.11 * i as f32);
                            b.bullseye = i == 5;
                        }
                        bars
                    },
                    cadence_len: 6,
                    cadence_seq: 6,
                    last_sample: JumpSample {
                        score_delta: 4,
                        hold_ms: 420.0,
                        bullseye: true,
                        dead: false,
                    },
                    sparkline_flash: Spring::pulse(0.0),
                    combo_sheen: Spring::sheen(0.5),
                    phase_pill_w: Spring::snappy(108.0),
                    phase_prev_text: String::new(),
                    ledger_scroll: Spring::scroll(0.0),
                    ledger_sb_alpha: Spring::smooth(0.0),
                    ledger_sb_hover: Spring::hover(0.0),
                    ledger_sb_dragging: false,
                    tile_specs: {
                        let mut ts = TileSpecs::new();
                        ts.set(
                            1,
                            crate::console::BlockSpec {
                                shape: BlockShape::Round,
                                rel_size: 0.58,
                                from_telemetry: true,
                            },
                        );
                        ts.set(
                            2,
                            crate::console::BlockSpec {
                                shape: BlockShape::Square,
                                rel_size: 1.30,
                                from_telemetry: true,
                            },
                        );
                        ts
                    },
                    target_spec_tile: 2,
                    target_size_spring: Spring::snappy(1.30),
                }
            };

            let avg_luma = |buf: &Surface, w: usize, h: usize| -> f64 {
                GdiFlush();
                let stride = buf.w as usize;
                let mut sum = 0u64;
                for y in (0..h).step_by(4) {
                    let row = std::slice::from_raw_parts(buf.bits.add(y * stride), w);
                    for &px in row.iter().step_by(4) {
                        let b = (px & 0xff) as u64;
                        let g = ((px >> 8) & 0xff) as u64;
                        let r = ((px >> 16) & 0xff) as u64;
                        sum += r + g + b;
                    }
                }
                sum as f64 / (((w / 4) * (h / 4) * 3).max(1) as f64)
            };

            let full = rect(0, 0, 1040, 720);
            let dark_scene = make_scene(true, false, 0.85, false);
            assert!(
                dark_scene.fonts.cached_digit_width(Id::Score) > 0
                    && dark_scene.fonts.cached_digit_width(Id::Jumps) > 0,
                "precomputed font digit widths must be positive"
            );
            // Verify telemetry tile_specs resolve Round -> MachinedDrum (0.58) & Square -> full-width prism (1.30).
            let (st1, sh1, rel1) = dark_scene.resolve_tile_geometry(1, 2);
            assert_eq!((st1, sh1), (BlockStyle::MachinedDrum, BlockShape::Round));
            assert!((rel1 - 0.58).abs() < 1e-4, "rel1={rel1}");
            let (st2, sh2, rel2) = dark_scene.resolve_tile_geometry(2, 2);
            assert_eq!(sh2, BlockShape::Square);
            assert_ne!(st2, BlockStyle::TieredMonument);
            assert!((rel2 - 1.30).abs() < 1e-4, "rel2={rel2}");
            // The prepared frame is consumed by one WM_PAINT, even for a split region.
            let (_, dark_pose) = animation_frame(
                dark_scene.motion,
                dark_scene.frame_time,
                dark_scene.transition,
                dark_scene.landing,
            );
            dark_scene.draw_diagram_aa(dib.dc, 1.0, dark_pose, true);
            assert!(
                DIAGRAM_BUF.with_borrow(|b| b.prewarmed_frame.is_some()),
                "prewarming should mark the buffered frame"
            );
            paint_regions(&dark_scene, dib.dc, full, &[]);
            assert!(
                DIAGRAM_BUF.with_borrow(|b| b.prewarmed_frame.is_none()),
                "a complete paint should consume the prewarmed frame"
            );
            let dark_luma = avg_luma(&dib, 1040, 720);

            let light_scene = make_scene(false, false, 0.0, false);
            light_scene.draw(dib.dc, full);
            let light_luma = avg_luma(&dib, 1040, 720);

            // Fast resize matching cached theme exercises the StretchBlt fast path.
            let mut light_fast = make_scene(false, true, 0.0, false);
            light_fast.layout = Layout::new(920, 660, 96, 144, DEFAULT_RATIOS, [0; 3]);
            light_fast.draw(dib.dc, rect(0, 0, 920, 660));

            // Fast resize with mismatched theme + alert exercises the fallback path cleanly.
            let alert_fast = make_scene(true, true, 0.0, true);
            alert_fast.draw(dib.dc, full);

            // Exercise zero-handle midflight ribbon & 0.06s post-touchdown retraction + 7-strip MachinedDrum.
            let mut midflight_scene = make_scene(true, false, 0.0, false);
            midflight_scene.landing = Some(Jump::next(None, now - Duration::from_millis(160)));
            midflight_scene.draw(dib.dc, full);
            let mut retract_scene = make_scene(false, false, 0.0, false);
            retract_scene.landing = Some(Jump::next(None, now - Duration::from_millis(380)).with_bullseye(true));
            retract_scene.draw(dib.dc, full);

            assert!(
                light_luma > dark_luma + 100.0,
                "light_luma={light_luma:.1} dark_luma={dark_luma:.1}"
            );

            drop(dib);
            release_buffers();
        }
    }

    #[test]
    fn v4_metric_row_gutter_wide_scratch_and_ribbon_normal_invariants() {
        for dpi in [96u32, 120, 144, 192] {
            let l = Layout::new(1200, 830, dpi, 144, DEFAULT_RATIOS, [0; 3]);
            let label_left = l.px(l.right() + 18);
            let pip_w = l.px(2).max(2);
            for row in 0..4 {
                let r = l.metric_row_pixels(row);
                let gutter = label_left - (r.left + pip_w);
                assert!(
                    gutter >= l.px(5),
                    "dpi={dpi} row={row} gutter={gutter}px must keep clean separation from label"
                );
            }
        }

        // WIDE_SCRATCH matches wide() bit-for-bit and reuses its allocation across repeated calls.
        let mut first_ptr = std::ptr::null();
        with_wide_scratch("蓄力 420 ms · 连击 ×3", |buf| {
            assert_eq!(buf, wide("蓄力 420 ms · 连击 ×3").as_slice());
            first_ptr = buf.as_ptr();
        });
        with_wide_scratch("// RUN STATUS", |buf| {
            assert_eq!(buf, wide("// RUN STATUS").as_slice());
            assert_eq!(
                buf.as_ptr(),
                first_ptr,
                "WIDE_SCRATCH should reuse existing buffer without reallocating"
            );
        });
        release_buffers();

        // ribbon_normal returns unit perpendicular normals and guards degenerate points.
        assert_eq!(ribbon_normal(&[], 0), None);
        assert_eq!(ribbon_normal(&[(1.0, 2.0)], 0), None);
        assert_eq!(ribbon_normal(&[(5.0, 5.0), (5.0, 5.0)], 0), None);
        let arc = [(0.0_f32, 0.0_f32), (10.0, -4.0), (20.0, 0.0)];
        for idx in 0..arc.len() {
            let (nx, ny) = ribbon_normal(&arc, idx).expect("valid arc normal");
            let len = nx.hypot(ny);
            assert!((len - 1.0).abs() < 1e-4, "idx={idx} len={len}");
        }
        let mid_n = ribbon_normal(&arc, 1).unwrap();
        assert!(mid_n.0.abs() < 1e-4 && (mid_n.1 - 1.0).abs() < 1e-4, "mid_n={mid_n:?}");
    }

    #[test]
    fn v5_hig_notice_symmetry_entry_bar_and_activity_grid_invariants() {
        for (w, h, dpi) in [(720, 560, 96u32), (1200, 830, 96), (1440, 860, 144)] {
            let l = Layout::new(w, h, dpi, 178, DEFAULT_RATIOS, [0; 3]);
            let nb = l.bounds(Id::Notice);
            let hero_rule_y = l.px(132);
            let cards_top = l.px(178);
            let gap_above = nb.top - hero_rule_y;
            let gap_below = cards_top - nb.bottom;
            assert!(
                (gap_above - gap_below).abs() <= 1,
                "({w}x{h} dpi={dpi}) Notice vertical symmetry broken: above={gap_above} below={gap_below}"
            );
            let board = l.diagram_pixels();
            let act_entry = l.entry_bar_pixels()[5];
            assert!(act_entry.right > act_entry.left && act_entry.bottom > act_entry.top);
            assert_eq!(
                unsafe { IntersectRect(&mut RECT::default(), &act_entry, &board) },
                0,
                "({w}x{h} dpi={dpi}) ACTIVITY entry bar must not intersect diorama"
            );
        }

        // Frame-0 of "0.0%" -> "100.0%" (sp0.value == 0.0 before first spring step) must suppress phantom "000.0%".
        let mut r = Roller::default();
        r.set("0.0%", false);
        r.set("100.0%", true);
        assert_eq!(leading_materialize_alpha(Id::Land, &r), Some(0.0));
        assert_eq!(leading_materialize_alpha(Id::Elapsed, &r), None);
        r.step(0.04);
        let mid = leading_materialize_alpha(Id::Land, &r).expect("mid-roll leading materialize");
        assert!(mid > 0.0 && mid <= 1.0, "mid={mid}");
        r.snap();
        assert_eq!(leading_materialize_alpha(Id::Land, &r), None);
    }

    #[test]
    fn v6_diagram_buffer_grows_with_headroom_and_shortcuts_baseline_aligned() {
        let l = Layout::new(1200, 830, 96, 144, DEFAULT_RATIOS, [0; 3]);
        let sc = l.bounds(Id::Shortcuts);
        assert_eq!((sc.top, sc.bottom - sc.top), (95, 30));

        // font_pixel_heights_differ skips redundant Fonts::new when rounded pixel sizes match.
        assert!(!font_pixel_heights_differ(1.0, 1.005));
        assert!(font_pixel_heights_differ(1.0, 1.5));
        assert!(font_pixel_heights_differ(1133.0 / 860.0, 1134.0 / 860.0));
        assert!(font_pixel_heights_differ(1151.0 / 860.0, 1152.0 / 860.0));
        assert!(font_pixel_heights_differ(f32::NAN, 1.0));

        // grow_capacity_stage aligns 2x ss to 1024x512 min and keeps 1200x830 -> 1440x860 -> 1080p-150% in one bucket.
        assert_eq!(grow_capacity_stage(350, 180), (512, 256));
        assert_eq!(grow_capacity_stage(620, 270), (1024, 512));
        assert_eq!(grow_capacity_stage(762, 311), (1024, 512));
        assert_eq!(grow_capacity_stage(1004, 327), (1024, 512));

        unsafe {
            let screen = GetDC(null_mut());
            assert!(!screen.is_null());
            let mut db = DiagramBuffer::default();
            assert!(db.ensure(screen, 620, 270).is_some());
            let (cap_w0, cap_h0) = (db.out.w, db.out.h);
            let bits0 = db.out.bits;
            assert_eq!((cap_w0, cap_h0), (1024, 512));
            assert_eq!((db.ss.w, db.ss.h), (2048, 1024));
            assert_eq!((db.out_w, db.out_h), (620, 270));

            // Resizing 1200x830 -> 1440x860 -> 1920x1080@150% must reuse the exact same DIBs (0 reallocs).
            assert!(db.ensure(screen, 762, 311).is_some());
            assert_eq!(db.out.bits, bits0, "1200x830 -> 1440x860 must not reallocate DIB");
            assert!(db.ensure(screen, 1004, 327).is_some());
            assert_eq!(db.out.bits, bits0, "1440x860 -> 1080p-150% must not reallocate DIB");

            db.release_scratch();
            assert!(db.ensure(screen, 762, 311).is_some());
            assert_eq!(db.out.bits, bits0);

            // Large shrink dropping active area < 25% of capacity shrinks cleanly to min bucket.
            assert!(db.ensure(screen, 320, 160).is_some());
            assert_eq!((db.out.w, db.out.h), (512, 256));
            ReleaseDC(null_mut(), screen);
        }
    }
}
