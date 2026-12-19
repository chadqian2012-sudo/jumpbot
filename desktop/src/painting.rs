//! Parent surface and owner-drawn controls. All geometry is in logical pixels.
use crate::{
    console::{Jump, Pose},
    motion::{rubber_band, spring_curve, Roller, Slot, Spring},
    native::{wide, Id},
};
use std::{
    cell::RefCell,
    collections::{HashMap, VecDeque},
    ptr::null_mut,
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
fn rgb(hex: u32) -> u32 {
    ((hex & 255) << 16) | (hex & 0xff00) | (hex >> 16)
}
pub fn lerp_color(a: u32, b: u32, t: f32) -> u32 {
    let t = t.clamp(0.0, 1.0);
    let mix = |shift: u32| -> u32 {
        let ca = ((a >> shift) & 0xff) as f32;
        let cb = ((b >> shift) & 0xff) as f32;
        (ca + (cb - ca) * t).round().clamp(0.0, 255.0) as u32
    };
    mix(0) | (mix(8) << 8) | (mix(16) << 16)
}
pub const AMBER: u32 = 0x1fb3ff;
pub const ALERT: u32 = 0x475ae0; // rgb(0xe05a47)
pub const DEFAULT_RATIOS: [f32; 3] = [0.58, 0.66, 0.66];
fn accent_amber(c: Colors) -> u32 {
    // Richer burnished gold on cream light panels for crisp fine-line & typography contrast.
    if (c.panel & 0xff) < 0x80 {
        AMBER
    } else {
        rgb(0xd98700)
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
                0x1b1a17, 0x24221e, 0xf3f0e7, 0xc0bdb3, 0x46433a, 0x39362e, 0x191815, 0x292824,
            ]
        } else {
            [
                0xf3f1ea, 0xfffefa, 0x181815, 0x56564e, 0xdcd8cc, 0xe7e3d8, 0xfffefa, 0xe7e3d8,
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

#[derive(Clone, Copy)]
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
    fn diagram(self) -> RECT {
        let top = self.top + 86;
        let bottom = self.position(Divider::LeftRow) - 49 - 8; // Leave a gap above the footer rule.
        rect(42, top, self.left() - 36, bottom - top)
    }
    pub fn diagram_pixels(self) -> RECT {
        self.pixels(self.diagram())
    }
    pub fn top_stripe_pixels(self) -> RECT {
        self.pixels(rect(0, 0, self.w + 2, 3))
    }
    pub fn entry_bar_pixels(self) -> [RECT; 6] {
        let left_split = self.position(Divider::LeftRow);
        let right_split = self.position(Divider::RightRow);
        let right_width = self.w - self.right() - 24;
        [
            self.top_stripe_pixels(),
            self.pixels(rect(24, 131, self.w - 48, 3)),
            self.pixels(rect(24, self.top, 80, 5)),
            self.pixels(rect(self.right(), self.top, 80, 5)),
            self.pixels(rect(24, left_split + 12, 80, 5)),
            self.pixels(rect(
                self.right() + 16,
                right_split + 50,
                (right_width - 32).max(4),
                3,
            )),
        ]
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
        let Self { w, h, top, .. } = self;
        let left = self.left();
        let right = self.right();
        let split = self.position(Divider::RightRow);
        let left_split = self.position(Divider::LeftRow);
        let right_width = w - right - 24;
        let m = top + ((split - top) * 39 / 100).max(138);
        let step = ((split - 48 - m) / 4).max(20);
        let footer = left_split - 45;
        let body = left_split + 12;
        let b = match id {
            Theme => rect(w - 140, 11, 116, 32),
            Shortcuts => rect(w - 310, 93, 286, 30),
            Notice => rect(24, 138, w - 48, 30),
            Phase => rect(24 + left - 161, top + 14, 143, 30),
            PhaseNote => rect(44, top + 58, left - 40, 25),
            Window => rect(126, footer, left - 118, 27),
            Countdown => rect(45, footer, 76, 27),
            Score => rect(
                right + 18,
                top + 77,
                right_width - 36,
                (m - top - 82).max(40),
            ),
            Jumps | Hit | Land | Elapsed => {
                let i = match id {
                    Jumps => 0,
                    Hit => 1,
                    Land => 2,
                    _ => 3,
                };
                rect(
                    right + right_width / 2,
                    m + i * step + 2,
                    right_width / 2 - 19,
                    (step - 3).max(16),
                )
            }
            ActualBackend => rect(right + 84, split - 43, (right_width / 2 - 74).max(36), 23),
            Kernel => rect(
                right + right_width / 2 + 80,
                split - 43,
                right_width / 2 - 81,
                23,
            ),
            Backend => rect(42, body + 74, (left / 3).clamp(128, 186), 180),
            Daemon => rect(
                55 + (left / 3).clamp(128, 186),
                body + 74,
                left - (left / 3).clamp(128, 186) - 50,
                32,
            ),
            Primary | Stop | Check => {
                let available = left - 36;
                let secondary = ((available - 16) / 3).min(146);
                let first = available - 16 - 2 * secondary;
                let (x, width) = match id {
                    Primary => (42, first),
                    Stop => (50 + first, secondary),
                    _ => (58 + first + secondary, secondary),
                };
                rect(x, body + 115, width, 41)
            }
            LogCopy => rect(w - 24 - 134, split + 19, 44, 26),
            LogSmaller | LogLarger => {
                let inset = if id == LogSmaller { 84 } else { 48 };
                rect(w - 24 - inset, split + 19, 32, 26)
            }
            Ledger | Empty => rect(right + 16, split + 57, right_width - 32, h - split - 85),
        };
        self.pixels(b)
    }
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
    pub unsafe fn log(l: Layout, size: i32) -> HFONT {
        Self::make(l, "Microsoft YaHei UI", size, 400)
    }
    pub unsafe fn new(l: Layout, log_size: i32) -> Self {
        let f = |face, height, weight| Self::make(l, face, height, weight);
        Self {
            body: f("Microsoft YaHei UI", 15, 400),
            log: Self::log(l, log_size),
            small: f("Microsoft YaHei UI", 13, 400),
            strong: f("Microsoft YaHei UI", 16, 700),
            latin: f("Saira", 15, 700),
            score: f("Saira", 50, 800),
            title: f("Microsoft YaHei UI", 34, 800),
            section: f("Microsoft YaHei UI", 21, 700),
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
}

impl Default for ButtonAnim {
    fn default() -> Self {
        Self {
            hover: Spring::hover(0.0),
            press: Spring::press(0.0),
            flash: Spring::pulse(0.0),
        }
    }
}

impl ButtonAnim {
    pub fn active(&self) -> bool {
        !self.hover.settled() || !self.press.settled() || !self.flash.settled()
    }
    pub fn step(&mut self, dt: f32) {
        self.hover.step(dt);
        self.press.step(dt);
        self.flash.step(dt);
    }
    pub fn snap(&mut self) {
        self.hover.snap(self.hover.target);
        self.press.snap(self.press.target);
        self.flash.snap(self.flash.target);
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
        match self {
            Self::Idle => (c.chip, c.rule, c.muted, c.ink),
            Self::Active => (AMBER, AMBER, AMBER, rgb(0x171714)),
            Self::Warm => (lerp_color(c.chip, AMBER, 0.30), AMBER, AMBER, c.ink),
            Self::Alert => (ALERT, ALERT, ALERT, rgb(0xfffefa)),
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
        } else if text.contains("已找到") || text.contains("通过") || text.contains("识别后端")
        {
            Self::Info
        } else {
            Self::Normal
        }
    }

    fn bar_color(self, rule: u32) -> u32 {
        match self {
            Self::Alert => ALERT,
            Self::Landed => AMBER,
            Self::Info => rgb(0x6e9e82),
            Self::Normal => rule,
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
    pub phase_beacon_active: bool,
    pub top_sheen_active: bool,
    pub primary_live: bool,
    pub countdown_ratio: Option<f32>,
    pub countdown_spring: Spring,
    pub score_flash: Spring,
    pub score_flash_strong: bool,
    pub jumps_flash: Spring,
    pub copy_flash: Spring,
    pub combo_open: Spring,
    pub notice_anim: Spring,
    pub log_items: VecDeque<(u64, Instant, LogTone)>,
    pub fast_resize: bool,
    pub font_scale: f32,
}
thread_local! {pub static SCENE:RefCell<Option<Scene>>=const{RefCell::new(None)};}
pub const ENTRY_DURATION: Duration = Duration::from_millis(540);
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
    pub fn theme_thumb_center(&self) -> POINT {
        let r = self.layout.bounds(Id::Theme);
        let pad = self.layout.px(3);
        let inner_w = (r.right - r.left) - 2 * pad;
        let cx0 = r.left + pad + inner_w / 4;
        let cx1 = r.left + pad + 3 * inner_w / 4;
        let cx = cx0 as f32 + (cx1 - cx0) as f32 * self.theme_thumb.value;
        POINT {
            x: cx.round() as i32,
            y: (r.top + r.bottom) / 2,
        }
    }
    unsafe fn draw(&self, dc: HDC, dirty: RECT) {
        let l = self.layout;
        let board = l.diagram_pixels();
        let (t, pose) =
            animation_frame(self.motion, self.frame_time, self.transition, self.landing);
        let entry_s = t * ENTRY_DURATION.as_secs_f32();
        let amount = if self.motion {
            spring_curve(entry_s, 0.36, 0.80)
        } else {
            1.
        };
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
            self.draw_diagram_aa(dc, l.diagram(), amount, pose, self.frame_time);
        }
    }
    unsafe fn draw_panels(&self, dc: HDC, dirty: RECT, entry_s: f32) {
        let l = self.layout;
        let c = self.colors;
        let f = &self.fonts;
        let hits = |r: RECT| IntersectRect(&mut RECT::default(), &r, &dirty) != 0;
        let box_at = |x, y, w, h, color| fill(dc, rect(l.px(x), l.px(y), l.px(w), l.px(h)), color);
        let text = |x, y, w, h, font, color, s: &str| {
            label(
                dc,
                rect(l.px(x), l.px(y), l.px(w), l.px(h)),
                font,
                color,
                s,
                DT_LEFT,
            )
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
                const STEPS: i32 = 11;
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
                    let col = lerp_color(rgb(segs[seg_idx]), sheen_tint, 0.56 * bell);
                    let x0 = (u0.clamp(0.0, 1.0) * l.w as f32).floor() as i32;
                    let x1 = (u1.clamp(0.0, 1.0) * l.w as f32).ceil() as i32;
                    if x1 > x0 {
                        box_at(x0, 0, x1 - x0, 3, col);
                    }
                }
            }
        }
        if hits(l.pixels(rect(0, 3, l.w + 2, 133))) {
            box_at(0, 3, l.w, 50, c.header);
            box_at(0, 52, l.w, 1, c.rule);
            box_at(24, 15, 25, 25, AMBER);
            label(
                dc,
                l.pixels(rect(24, 15, 25, 25)),
                f.latin,
                rgb(0x171714),
                "J",
                DT_CENTER,
            );
            text(59, 11, 132, 33, f.latin, c.ink, "J U M P B O T");
            box_at(192, 13, 91, 29, AMBER);
            label(
                dc,
                l.pixels(rect(192, 13, 91, 29)),
                f.strong,
                rgb(0x171714),
                "运行控制",
                DT_CENTER,
            );
            text(24, 60, 310, 24, f.latin, c.muted, "//  JUMP CONSOLE");
            text(22, 82, 430, 48, f.title, c.ink, "跳一跳控制台");
            let hero_p = if self.motion {
                spring_curve((entry_s - 0.04).max(0.0), 0.36, 0.88).clamp(0.0, 1.0)
            } else {
                1.0
            };
            let rule_w = ((l.w - 48).max(0) as f32 * hero_p).round() as i32;
            if rule_w > 0 {
                box_at(24, 132, rule_w, 1, c.ink);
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
            fill(dc, line, lerp_color(c.rule, AMBER, t));
            if t > 0.02 {
                let half_len = (l.px(14) as f32 * (0.55 + 0.45 * t)).round() as i32;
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
                fill(dc, pill, lerp_color(c.muted, AMBER, t));
            }
        }
        let left_split = l.position(Divider::LeftRow);
        let right_split = l.position(Divider::RightRow);
        let right_width = l.w - l.right() - 24;
        for (idx, (x, y, w, h, en, cn)) in [
            (
                24,
                l.top,
                l.left(),
                left_split - l.top - 10,
                "//  RUN STATUS",
                "当前状态",
            ),
            (
                l.right(),
                l.top,
                right_width,
                right_split - l.top - 10,
                "//  LIVE METRICS",
                "本轮读数",
            ),
            (
                24,
                left_split + 12,
                l.left(),
                l.h - left_split - 36,
                "//  CONTROLS",
                "运行设置",
            ),
            (
                l.right(),
                right_split + 12,
                right_width,
                l.h - right_split - 36,
                "//  ACTIVITY",
                "运行日志",
            ),
        ]
        .into_iter()
        .enumerate()
        {
            if !hits(l.pixels(rect(x, y, w, h))) {
                continue;
            }
            box_at(x, y, w, h, c.panel);
            let card_edge = lerp_color(c.paper, c.rule, 0.55);
            box_at(x, y, w, 1, c.rule);
            box_at(x, y + h - 1, w, 1, card_edge);
            box_at(x, y + 1, 1, (h - 2).max(1), card_edge);
            box_at(x + w - 1, y + 1, 1, (h - 2).max(1), card_edge);
            if idx == 3 {
                text(x + 16, y + 6, 120, 29, f.strong, c.ink, cn);
                text(
                    x + 96,
                    y + 8,
                    (w - 238).max(20),
                    25,
                    f.small,
                    c.muted,
                    "ACTIVITY",
                );
                let act_p = if self.motion {
                    spring_curve((entry_s - 0.135).max(0.0), 0.34, 0.86).clamp(0.0, 1.0)
                } else {
                    1.0
                };
                let rw = ((w - 32).max(0) as f32 * act_p).round() as i32;
                if rw > 0 {
                    box_at(x + 16, y + 39, rw, 1, c.rule);
                }
                continue;
            }
            let bar_amount = if self.motion {
                spring_curve((entry_s - idx as f32 * 0.045).max(0.0), 0.34, 0.84).clamp(0.0, 1.0)
            } else {
                1.0
            };
            box_at(x, y, (68. * bar_amount).round() as i32, 4, c.ink);
            text(x + 17, y + 8, w - 34, 19, f.latin, c.muted, en);
            text(x + 16, y + 26, w - 34, 30, f.section, c.ink, cn);
            match idx {
                0 => {
                    let foot = left_split - 49;
                    box_at(42, foot, l.left() - 36, 1, c.rule);
                }
                1 => {
                    text(
                        l.right() + 18,
                        l.top + 59,
                        right_width - 30,
                        18,
                        f.small,
                        c.muted,
                        "当前分数",
                    );
                    for (id, s) in [
                        (Id::Jumps, "跳跃次数"),
                        (Id::Hit, "中心命中"),
                        (Id::Land, "落地率"),
                        (Id::Elapsed, "有效运行"),
                    ] {
                        let mut r = l.bounds(id);
                        let ry = r.top - l.px(2).max(1);
                        r.left = l.px(l.right() + 18);
                        r.right = l.px(l.right() + right_width / 2);
                        fill(dc, rect(r.left, ry, l.px(right_width - 36), 1), c.rule);
                        label(dc, r, f.small, c.muted, s, DT_LEFT);
                    }
                    box_at(
                        l.right() + 18,
                        right_split - 49,
                        right_width - 36,
                        1,
                        c.rule,
                    );
                    text(
                        l.right() + 18,
                        right_split - 43,
                        64,
                        23,
                        f.small,
                        c.muted,
                        "识别后端",
                    );
                    text(
                        l.right() + right_width / 2 + 14,
                        right_split - 43,
                        60,
                        23,
                        f.small,
                        c.muted,
                        "背景取样",
                    );
                }
                2 => {
                    text(42, left_split + 68, 130, 15, f.small, c.muted, "识别后端");
                }
                _ => {}
            }
        }
    }
    unsafe fn draw_diagram_aa(&self, dc: HDC, bounds: RECT, entry: f32, pose: Pose, now: Instant) {
        let clip = self.layout.pixels(bounds);
        let px_w = clip.right - clip.left;
        let px_h = clip.bottom - clip.top;
        if px_w <= 0 || px_h <= 0 {
            return;
        }
        if !self.fast_resize && px_w <= 1600 && px_h <= 1200 {
            let ripple_active = self.motion && self.landing.is_some_and(|j| now < j.visual_end());
            let charge_active = self.charging.value > 0.02;
            let cache_key = (!ripple_active && !charge_active).then_some(DiagramCacheKey {
                w: px_w,
                h: px_h,
                scale: self.layout.scale.to_bits(),
                panel: self.colors.panel,
                ink: self.colors.ink,
                entry: entry.to_bits(),
                along: pose.along.to_bits(),
                lift: pose.lift.to_bits(),
                squash: pose.squash.to_bits(),
                lean: pose.lean.to_bits(),
                tile_dip: pose.tile_dip.to_bits(),
                camera: pose.camera.to_bits(),
                target_tile: pose.target_tile,
            });
            let mut copied = false;
            DIAGRAM_BUF.with(|cell| {
                if let Ok(mut buf) = cell.try_borrow_mut() {
                    if let Some((ss_dc, out_dc)) = buf.ensure(dc, px_w, px_h) {
                        let hit = cache_key.is_some() && buf.cache == cache_key;
                        if !hit {
                            fill(ss_dc, rect(0, 0, px_w * 2, px_h * 2), self.colors.panel);
                            let local =
                                rect(0, 0, bounds.right - bounds.left, bounds.bottom - bounds.top);
                            self.diagram_scaled(
                                ss_dc,
                                local,
                                self.layout.scale * 2.0,
                                entry,
                                pose,
                                now,
                            );
                            buf.downsample_2x(px_w, px_h);
                            self.draw_bullseye_pop(
                                out_dc,
                                local,
                                self.layout.scale,
                                entry,
                                pose,
                                now,
                            );
                            buf.cache = cache_key;
                        }
                        copied =
                            BitBlt(dc, clip.left, clip.top, px_w, px_h, out_dc, 0, 0, SRCCOPY) != 0;
                    }
                }
            });
            if copied {
                return;
            }
        }
        let saved_clip = SaveDC(dc);
        IntersectClipRect(dc, clip.left, clip.top, clip.right, clip.bottom);
        fill(dc, clip, self.colors.panel);
        self.diagram_scaled(dc, bounds, self.layout.scale, entry, pose, now);
        self.draw_bullseye_pop(dc, bounds, self.layout.scale, entry, pose, now);
        RestoreDC(dc, saved_clip);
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
        let rise = 1.0 - (1.0 - rp).powi(3);
        let alpha = if rp < 0.14 {
            rp / 0.14
        } else if rp > 0.56 {
            1.0 - ((rp - 0.56) / 0.44).powi(2)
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
        let cy = ((bounds.top as f32 + gy - k_size * 3.55 - 24.0 * rise) * scale).round() as i32;
        let bw = (48.0 * scale).round() as i32;
        let bh = (22.0 * scale).round() as i32;
        let text = format!("+{}", jump.score_delta);
        let col = lerp_color(self.colors.panel, accent_amber(self.colors), alpha);
        label(
            dc,
            rect(cx - bw / 2, cy - bh / 2, bw, bh),
            self.fonts.latin,
            col,
            &text,
            DT_CENTER,
        );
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
        let amber_accent = accent_amber(c);
        let pt = |x: f32, y: f32| POINT {
            x: ((bounds.left as f32 + x) * scale).round() as i32,
            y: ((bounds.top as f32 + y) * scale).round() as i32,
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
                let pen = CreatePen(PS_SOLID, thick, color);
                if !pen.is_null() {
                    let old_pen = SelectObject(dc, pen);
                    Polygon(dc, pts.as_ptr(), 4);
                    SelectObject(dc, old_pen);
                    DeleteObject(pen);
                }
            } else {
                SetDCPenColor(dc, color);
                Polygon(dc, pts.as_ptr(), 4);
            }
            SelectObject(dc, GetStockObject(DC_BRUSH));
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
        let charge_pulse = 0.5 + 0.5 * (phase_s * 5.0).sin();

        let dip_px = if self.motion {
            pose.tile_dip * depth * 0.52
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

        for k in (base - 1..=base + 2).rev() {
            let side = k as f32 - cam;
            if !(-0.95..=2.2).contains(&side) {
                continue;
            }
            let fade = if side < 0.0 {
                (-side * 1.15).clamp(0.0, 1.0)
            } else if side > 1.0 {
                ((side - 1.45) / 0.65).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let drop_y = if k == pose.target_tile && side > 1.0 && self.motion {
                let enter_p = (2.0 - side).clamp(0.0, 1.0);
                let settle = spring_curve(enter_p * 0.44, 0.32, 0.70);
                -(1.0 - settle) * h * 0.14
            } else {
                0.0
            };
            let tile_dip = if depressed_tile == Some(k) {
                dip_px
            } else {
                0.0
            };
            let (x, base_y) = ground(side);
            if drop_y < -1.0 {
                let drop_frac = (-drop_y / (h * 0.14)).clamp(0.0, 1.0);
                let sr = tile * (0.88 - 0.24 * drop_frac);
                let s_col = lerp_color(c.panel, c.rule, 0.34 * (1.0 - fade) * drop_frac);
                face(
                    &[
                        pt(x - sr, base_y + depth * 0.45),
                        pt(x, base_y + depth * 0.45 - sr * 0.36),
                        pt(x + sr, base_y + depth * 0.45),
                        pt(x, base_y + depth * 0.45 + sr * 0.36),
                    ],
                    s_col,
                );
            }
            let y = base_y + drop_y + tile_dip;
            let left = pt(x - tile, y);
            let front = pt(x, y + rim);
            let right = pt(x + tile, y);
            let bottom = pt(x, y + rim + depth);
            let col_rule = lerp_color(c.rule, c.panel, fade);
            let col_paper = lerp_color(c.paper, c.panel, fade);
            let mut col_chip = lerp_color(c.chip, c.panel, fade);
            // Warm amber under-glow on the standing tile while charging.
            if charge_t > 0.02 && side.abs() < 0.18 {
                col_chip = lerp_color(
                    col_chip,
                    AMBER,
                    0.11 * charge_t * (0.72 + 0.28 * charge_pulse),
                );
            }
            // Brief impact highlight on the landed tile upon touchdown / bullseye.
            if let Some((j, age)) = jump_age {
                if k == j.to && age >= j.flight_duration() {
                    let post_s = (age - j.flight_duration()).as_secs_f32();
                    if post_s < 0.32 {
                        let k_flash = (1.0 - post_s / 0.32).powi(2);
                        let boost = if j.bullseye { 0.26 } else { 0.09 };
                        col_chip = lerp_color(col_chip, AMBER, boost * k_flash);
                    }
                    if let Some(b_start) = j.bullseye_ripple_start() {
                        if now >= b_start {
                            let bs = now.saturating_duration_since(b_start).as_secs_f32();
                            if bs < 0.36 {
                                let bf = (1.0 - bs / 0.36).powi(2);
                                col_chip = lerp_color(col_chip, AMBER, 0.22 * bf);
                            }
                        }
                    }
                }
            }
            face(&[left, front, bottom, pt(x - tile, y + depth)], col_rule);
            face(&[front, right, pt(x + tile, y + depth), bottom], col_paper);
            face(&[left, pt(x, y - rim), right, front], col_chip);
            if k == pose.target_tile {
                let seat_ping = if self.motion && (1.0..=1.18).contains(&side) {
                    let sp = ((1.18 - side) / 0.18).clamp(0.0, 1.0);
                    (std::f32::consts::PI * sp).sin()
                } else {
                    0.0
                };
                let mark = tile * 0.13 * (1.0 + 0.28 * seat_ping);
                let col_mark = lerp_color(AMBER, c.panel, fade);
                face(
                    &[
                        pt(x - mark, y),
                        pt(x, y - mark * 0.36),
                        pt(x + mark, y),
                        pt(x, y + mark * 0.36),
                    ],
                    col_mark,
                );
                if charge_t > 0.04 && fade < 0.2 {
                    let target_ring = mark * (1.55 + 0.55 * charge_pulse);
                    stroke_diamond(
                        x,
                        y,
                        target_ring,
                        lerp_color(
                            col_chip,
                            amber_accent,
                            0.58 * charge_t * (1.0 - 0.35 * charge_pulse),
                        ),
                        1,
                    );
                }
            }
        }

        let k_size = (tile * 0.155).min(h * 0.064).min(15.);

        // Subtle isometric aim sightline dots while charging.
        if charge_t > 0.05 && self.motion {
            let dot_r = (scale * 1.45).max(1.2);
            for i in 0..5 {
                let u = 0.24 + i as f32 * 0.13;
                let (dx, dy) = ground(u);
                let wave = 0.5 + 0.5 * (phase_s * 6.0 - i as f32 * 0.85).sin();
                let dot_col = lerp_color(c.panel, amber_accent, charge_t * (0.22 + 0.34 * wave));
                let p = pt(dx, dy);
                let r = dot_r.round() as i32;
                oval(
                    POINT {
                        x: p.x - r,
                        y: p.y - r,
                    },
                    POINT {
                        x: p.x + r,
                        y: p.y + r,
                    },
                    dot_col,
                );
            }
        }

        // Landing ripple, geometric bullseye burst, and tapered parabolic flight ribbon.
        if let Some((jump, age)) = jump_age {
            let flight = jump.flight_duration();
            if age < flight {
                // Takeoff motes gently dispersing from the launch pad.
                let age_s = age.as_secs_f32();
                if age_s < 0.18 {
                    let mp = (age_s / 0.18).clamp(0.0, 1.0);
                    let mease = 1.0 - (1.0 - mp).powi(2);
                    let (ox, oy) = ground((jump.to - 1) as f32 - cam);
                    let mote_col =
                        lerp_color(lerp_color(c.muted, amber_accent, 0.38), c.chip, mp * mp);
                    for (dx_dir, dy_dir) in [(-1.0_f32, 0.30_f32), (-0.45, -0.35), (0.35, 0.42)] {
                        let mx = ox + dx_dir * tile * (0.14 + 0.26 * mease);
                        let my = oy + dy_dir * tile * (0.09 + 0.14 * mease) - mease * 4.0;
                        let mr = ((1.0 - 0.55 * mp) * scale * 1.3).max(1.0).round() as i32;
                        let mp_pt = pt(mx, my);
                        oval(
                            POINT {
                                x: mp_pt.x - mr,
                                y: mp_pt.y - mr,
                            },
                            POINT {
                                x: mp_pt.x + mr,
                                y: mp_pt.y + mr,
                            },
                            mote_col,
                        );
                    }
                }
                // 14-sample tapered flight ribbon following the pawn's airborne trajectory.
                let samples = [
                    145u64, 134, 123, 112, 101, 90, 79, 68, 57, 46, 35, 24, 12, 0,
                ];
                let mut prev_pt: Option<POINT> = None;
                for (idx, ms) in samples.into_iter().enumerate() {
                    let past = if ms == 0 {
                        pose
                    } else {
                        jump.pose(jump.started + age.saturating_sub(Duration::from_millis(ms)))
                    };
                    let past_along = past.camera + past.along - pose.camera;
                    let (gx, gy) = ground(past_along);
                    let p = pt(gx, gy - past.lift * h);
                    if let Some(prev) = prev_pt {
                        let frac = idx as f32 / (samples.len() - 1) as f32;
                        let col = lerp_color(
                            c.panel,
                            lerp_color(c.muted, amber_accent, 0.35 + 0.65 * frac),
                            frac * frac,
                        );
                        let thick =
                            ((aa_stroke as f32) * (0.65 + 1.35 * frac)).round().max(1.0) as i32;
                        if thick <= 1 {
                            SelectObject(dc, GetStockObject(DC_PEN));
                            SetDCPenColor(dc, col);
                            MoveToEx(dc, prev.x, prev.y, null_mut());
                            LineTo(dc, p.x, p.y);
                        } else {
                            let pen = CreatePen(PS_SOLID, thick, col);
                            if !pen.is_null() {
                                let old_pen = SelectObject(dc, pen);
                                MoveToEx(dc, prev.x, prev.y, null_mut());
                                LineTo(dc, p.x, p.y);
                                SelectObject(dc, old_pen);
                                DeleteObject(pen);
                            }
                        }
                    }
                    prev_pt = Some(p);
                }
            } else {
                let (lx, base_ly) = ground(jump.to as f32 - cam);
                let ly = base_ly
                    + if depressed_tile == Some(jump.to) {
                        dip_px
                    } else {
                        0.0
                    };
                let post_s = (age - flight).as_secs_f32();
                if post_s < 0.44 && jump.bullseye_ripple_start().is_none_or(|t| now < t) {
                    let rp = (post_s / 0.44).clamp(0.0, 1.0);
                    let ease = 1.0 - (1.0 - rp).powi(3);
                    stroke_diamond(
                        lx,
                        ly,
                        tile * (0.16 + 0.72 * ease),
                        lerp_color(c.muted, c.chip, rp * rp),
                        aa_stroke,
                    );
                }
                if let Some(b_start) = jump.bullseye_ripple_start() {
                    if now >= b_start {
                        let bs = now.saturating_duration_since(b_start).as_secs_f32();
                        let b_dur = Jump::BULLSEYE_DURATION.as_secs_f32();
                        if bs < b_dur {
                            let rp = (bs / b_dur).clamp(0.0, 1.0);
                            let ease = 1.0 - (1.0 - rp).powi(3);
                            stroke_diamond(
                                lx,
                                ly,
                                tile * (0.16 + 0.78 * ease),
                                lerp_color(amber_accent, c.chip, rp * rp),
                                (aa_stroke + 1).min(3),
                            );
                            stroke_diamond(
                                lx,
                                ly,
                                tile * (0.10 + 0.50 * ease),
                                lerp_color(amber_accent, c.chip, rp),
                                aa_stroke,
                            );
                            // 6 minimal geometric spark ticks radiating cleanly in isometric space.
                            if bs < 0.44 {
                                let sp = (bs / 0.44).clamp(0.0, 1.0);
                                let se = 1.0 - (1.0 - sp).powi(3);
                                let spark_col = lerp_color(amber_accent, c.panel, sp * sp);
                                let r_in = tile * (0.24 + 0.58 * se);
                                let r_out = tile * (0.36 + 0.68 * se - 0.14 * sp);
                                let pen = CreatePen(PS_SOLID, aa_stroke, spark_col);
                                if !pen.is_null() {
                                    let old_pen = SelectObject(dc, pen);
                                    for i in 0..6 {
                                        let ang = i as f32 * (std::f32::consts::TAU / 6.0) + 0.22;
                                        let ca = ang.cos();
                                        let sa = ang.sin() * 0.42;
                                        let p0 = pt(lx + ca * r_in, ly + sa * r_in - se * 3.0);
                                        let p1 = pt(lx + ca * r_out, ly + sa * r_out - se * 4.5);
                                        MoveToEx(dc, p0.x, p0.y, null_mut());
                                        LineTo(dc, p1.x, p1.y);
                                    }
                                    SelectObject(dc, old_pen);
                                    DeleteObject(pen);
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
        let gy = base_gy + standing_dip;
        if charge_t > 0.02 {
            let ring_r = tile * (0.26 + 0.10 * charge_t + 0.045 * charge_pulse * charge_t);
            stroke_diamond(
                gx,
                gy,
                ring_r,
                lerp_color(c.chip, amber_accent, 0.80 * charge_t),
                aa_stroke,
            );
            if charge_t > 0.25 {
                stroke_diamond(
                    gx,
                    gy,
                    ring_r * (0.68 + 0.08 * (1.0 - charge_pulse)),
                    lerp_color(c.chip, amber_accent, 0.42 * charge_t),
                    1,
                );
            }
        }

        // Organic pre-jump charge crouch + flight stretch + damped touchdown squash.
        let charge_crouch = if charge_t > 0.01 && self.motion {
            let hold_s = self
                .charge_started
                .map_or(0.35, |t| now.saturating_duration_since(t).as_secs_f32());
            let build = 1.0 - (-hold_s * 2.2).exp();
            charge_t * (0.15 * build + 0.025 * charge_pulse)
        } else {
            0.0
        };
        let eff_squash = (pose.squash + charge_crouch).clamp(-0.32, 0.95);

        // Ground shadow beneath the pawn (locked to the depressing tile surface).
        let shadow_fade = (pose.lift / 0.35).clamp(0.0, 0.85);
        let sr = k_size * 0.96 * (1.0 - 0.38 * shadow_fade) * (1.0 + 0.09 * eff_squash);
        let shadow_bg = if pose.along.abs() < 0.35 || (pose.along - 1.0).abs() < 0.35 {
            c.chip
        } else {
            c.panel
        };
        oval(
            pt(gx - sr, gy - sr * 0.34),
            pt(gx + sr, gy + sr * 0.34),
            lerp_color(c.muted, shadow_bg, 0.50 + 0.48 * shadow_fade),
        );

        let (x, raw_y) = feet(pose);
        let y = raw_y + standing_dip;
        let width = k_size * (1.0 + 0.14 * eff_squash);
        let height = k_size * (1.0 - 0.18 * eff_squash);
        let lean = if self.motion { pose.lean } else { 0.0 };
        let pawn = |a: f32, b: f32| pt(x + (a + lean * b * 0.42) * width, y - b * height);
        // A rounded base and a lightly tapered neck, with the foot anchored on contact.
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
        SetDCBrushColor(dc, c.ink);
        FillPath(dc);
        let head_c = pawn(0.0, 2.62);
        let head_r = (0.48 * k_size * (1.0 - 0.05 * eff_squash) * scale).round() as i32;
        oval(
            POINT {
                x: head_c.x - head_r,
                y: head_c.y - head_r,
            },
            POINT {
                x: head_c.x + head_r,
                y: head_c.y + head_r,
            },
            c.ink,
        );
    }
}
pub unsafe fn fill(dc: HDC, r: RECT, color: u32) {
    SetDCBrushColor(dc, color);
    FillRect(dc, &r, GetStockObject(DC_BRUSH));
}
unsafe fn label(dc: HDC, mut r: RECT, font: HFONT, color: u32, s: &str, align: u32) {
    let old = SelectObject(dc, font);
    SetBkMode(dc, TRANSPARENT as i32);
    SetTextColor(dc, color);
    let s = wide(s);
    DrawTextW(
        dc,
        s.as_ptr(),
        (s.len() - 1) as i32,
        &mut r,
        align | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS | DT_NOPREFIX,
    );
    SelectObject(dc, old);
}
struct BackBuffer {
    dc: HDC,
    bmp: HBITMAP,
    old: HGDIOBJ,
    w: i32,
    h: i32,
}

fn grow_capacity(needed: i32, current: i32) -> i32 {
    if needed <= current {
        current
    } else {
        ((needed + 511) & !511).max(current)
    }
}

impl BackBuffer {
    const fn empty() -> Self {
        Self {
            dc: null_mut(),
            bmp: null_mut(),
            old: null_mut(),
            w: 0,
            h: 0,
        }
    }
    unsafe fn release(&mut self) {
        if !self.dc.is_null() {
            if !self.old.is_null() && self.old as isize != -1 {
                SelectObject(self.dc, self.old);
            }
            DeleteDC(self.dc);
        }
        if !self.bmp.is_null() {
            DeleteObject(self.bmp);
        }
        *self = Self::empty();
    }
    unsafe fn ensure(&mut self, ref_dc: HDC, w: i32, h: i32) -> Option<HDC> {
        if self.dc.is_null() || w > self.w || h > self.h {
            let nw = grow_capacity(w, self.w);
            let nh = grow_capacity(h, self.h);
            self.release();
            let dc = CreateCompatibleDC(ref_dc);
            let bmp = CreateCompatibleBitmap(ref_dc, nw, nh);
            if dc.is_null() || bmp.is_null() {
                if !bmp.is_null() {
                    DeleteObject(bmp);
                }
                if !dc.is_null() {
                    DeleteDC(dc);
                }
                return None;
            }
            let old = SelectObject(dc, bmp);
            if old.is_null() || old as isize == -1 {
                DeleteObject(bmp);
                DeleteDC(dc);
                return None;
            }
            self.dc = dc;
            self.bmp = bmp;
            self.old = old;
            self.w = nw;
            self.h = nh;
        }
        Some(self.dc)
    }
}

struct DibSurface {
    dc: HDC,
    bmp: HBITMAP,
    old: HGDIOBJ,
    bits: *mut u32,
    w: i32,
    h: i32,
}

impl DibSurface {
    const fn empty() -> Self {
        Self {
            dc: null_mut(),
            bmp: null_mut(),
            old: null_mut(),
            bits: null_mut(),
            w: 0,
            h: 0,
        }
    }
    unsafe fn release(&mut self) {
        if !self.dc.is_null() {
            if !self.old.is_null() && self.old as isize != -1 {
                SelectObject(self.dc, self.old);
            }
            DeleteDC(self.dc);
        }
        if !self.bmp.is_null() {
            DeleteObject(self.bmp);
        }
        *self = Self::empty();
    }
    unsafe fn ensure(&mut self, ref_dc: HDC, w: i32, h: i32) -> bool {
        if self.dc.is_null() || w > self.w || h > self.h {
            let nw = grow_capacity(w, self.w);
            let nh = grow_capacity(h, self.h);
            self.release();
            let dc = CreateCompatibleDC(ref_dc);
            if dc.is_null() {
                return false;
            }
            let bmi = BITMAPINFO {
                bmiHeader: BITMAPINFOHEADER {
                    biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                    biWidth: nw,
                    biHeight: -nh,
                    biPlanes: 1,
                    biBitCount: 32,
                    biCompression: BI_RGB,
                    ..Default::default()
                },
                ..Default::default()
            };
            let mut bits: *mut std::ffi::c_void = null_mut();
            let bmp = CreateDIBSection(dc, &bmi, DIB_RGB_COLORS, &mut bits, null_mut(), 0);
            if bmp.is_null() || bits.is_null() {
                if !bmp.is_null() {
                    DeleteObject(bmp);
                }
                DeleteDC(dc);
                return false;
            }
            let old = SelectObject(dc, bmp);
            if old.is_null() || old as isize == -1 {
                DeleteObject(bmp);
                DeleteDC(dc);
                return false;
            }
            self.dc = dc;
            self.bmp = bmp;
            self.old = old;
            self.bits = bits.cast();
            self.w = nw;
            self.h = nh;
        }
        true
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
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
    tile_dip: u32,
    camera: u32,
    target_tile: i32,
}

struct DiagramBuffer {
    ss: DibSurface,
    out: DibSurface,
    cache: Option<DiagramCacheKey>,
}

#[inline]
fn downsample_2x_row_scalar(r0: &[u32], r1: &[u32], dst: &mut [u32]) {
    for (x, out) in dst.iter_mut().enumerate() {
        let x2 = 2 * x;
        let p00 = r0[x2];
        let p01 = r0[x2 + 1];
        let p10 = r1[x2];
        let p11 = r1[x2 + 1];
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
    let w = dst.len();
    let mask_rb = _mm256_set1_epi32(0x00ff_00ffu32 as i32);
    let mask_g = _mm256_set1_epi32(0x0000_00ff);
    let two_rb = _mm256_set1_epi32(0x0002_0002);
    let two_g = _mm256_set1_epi32(2);
    let even_idx = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
    let mut x = 0usize;
    while x + 4 <= w {
        let x2 = 2 * x;
        let a = _mm256_loadu_si256(r0.as_ptr().add(x2).cast());
        let b = _mm256_loadu_si256(r1.as_ptr().add(x2).cast());

        let rb_v = _mm256_add_epi16(_mm256_and_si256(a, mask_rb), _mm256_and_si256(b, mask_rb));
        let rb_swap = _mm256_shuffle_epi32::<0b10_11_00_01>(rb_v);
        let rb_sum = _mm256_add_epi16(_mm256_add_epi16(rb_v, rb_swap), two_rb);
        let rb = _mm256_and_si256(_mm256_srli_epi16::<2>(rb_sum), mask_rb);

        let ga = _mm256_and_si256(_mm256_srli_epi32::<8>(a), mask_g);
        let gb = _mm256_and_si256(_mm256_srli_epi32::<8>(b), mask_g);
        let g_v = _mm256_add_epi32(ga, gb);
        let g_swap = _mm256_shuffle_epi32::<0b10_11_00_01>(g_v);
        let g = _mm256_slli_epi32::<8>(_mm256_srli_epi32::<2>(_mm256_add_epi32(
            _mm256_add_epi32(g_v, g_swap),
            two_g,
        )));

        let combined = _mm256_or_si256(rb, g);
        let packed = _mm256_permutevar8x32_epi32(combined, even_idx);
        _mm_storeu_si128(
            dst.as_mut_ptr().add(x).cast(),
            _mm256_castsi256_si128(packed),
        );
        x += 4;
    }
    if x < w {
        downsample_2x_row_scalar(&r0[2 * x..], &r1[2 * x..], &mut dst[x..]);
    }
}

fn downsample_2x_row(r0: &[u32], r1: &[u32], dst: &mut [u32], avx2: bool) {
    let need = dst.len() * 2;
    assert!(r0.len() >= need && r1.len() >= need);
    #[cfg(target_arch = "x86_64")]
    if avx2 && is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 support and slice bounds verified above.
        unsafe {
            downsample_2x_row_avx2(r0, r1, dst);
        }
        return;
    }
    let _ = avx2;
    downsample_2x_row_scalar(r0, r1, dst);
}

impl DiagramBuffer {
    const fn empty() -> Self {
        Self {
            ss: DibSurface::empty(),
            out: DibSurface::empty(),
            cache: None,
        }
    }
    unsafe fn release(&mut self) {
        self.ss.release();
        self.out.release();
        self.cache = None;
    }
    unsafe fn ensure(&mut self, ref_dc: HDC, w: i32, h: i32) -> Option<(HDC, HDC)> {
        let prev_ss = (self.ss.w, self.ss.h);
        let prev_out = (self.out.w, self.out.h);
        if self.ss.ensure(ref_dc, w * 2, h * 2) && self.out.ensure(ref_dc, w, h) {
            if (self.ss.w, self.ss.h) != prev_ss || (self.out.w, self.out.h) != prev_out {
                self.cache = None;
            }
            Some((self.ss.dc, self.out.dc))
        } else {
            self.cache = None;
            None
        }
    }
    unsafe fn downsample_2x(&self, w: i32, h: i32) {
        if w <= 0
            || h <= 0
            || self.ss.w < w * 2
            || self.ss.h < h * 2
            || self.out.w < w
            || self.out.h < h
        {
            return;
        }
        let ss_stride = self.ss.w as usize;
        let out_stride = self.out.w as usize;
        let w = w as usize;
        let h = h as usize;
        #[cfg(target_arch = "x86_64")]
        let avx2 = is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let avx2 = false;
        GdiFlush();
        for y in 0..h {
            let r0 = std::slice::from_raw_parts(self.ss.bits.add((2 * y) * ss_stride), w * 2);
            let r1 = std::slice::from_raw_parts(self.ss.bits.add((2 * y + 1) * ss_stride), w * 2);
            let dst = std::slice::from_raw_parts_mut(self.out.bits.add(y * out_stride), w);
            downsample_2x_row(r0, r1, dst, avx2);
        }
    }
}

thread_local! {
    static BACKBUF: RefCell<BackBuffer> = const { RefCell::new(BackBuffer::empty()) };
    static DIAGRAM_BUF: RefCell<DiagramBuffer> = const { RefCell::new(DiagramBuffer::empty()) };
    static LEDGER_WBUF: RefCell<Vec<u16>> = const { RefCell::new(Vec::new()) };
}

pub unsafe fn release_buffers() {
    BACKBUF.with_borrow_mut(|buf| buf.release());
    DIAGRAM_BUF.with_borrow_mut(|buf| buf.release());
}

unsafe fn with_backbuffer(dc: HDC, r: RECT, mut draw: impl FnMut(HDC)) {
    let (w, h) = (r.right - r.left, r.bottom - r.top);
    if w <= 0 || h <= 0 {
        return;
    }
    let mut copied = false;
    BACKBUF.with(|cell| {
        if let Ok(mut buf) = cell.try_borrow_mut() {
            if let Some(mem) = buf.ensure(dc, w, h) {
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
        let (t, pose) = animation_frame(
            scene.motion,
            scene.frame_time,
            scene.transition,
            scene.landing,
        );
        let amount = if scene.motion {
            spring_curve(t * ENTRY_DURATION.as_secs_f32(), 0.36, 0.80)
        } else {
            1.
        };
        let saved = SaveDC(dc);
        IntersectClipRect(dc, dirty.left, dirty.top, dirty.right, dirty.bottom);
        scene.draw_diagram_aa(dc, scene.layout.diagram(), amount, pose, scene.frame_time);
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
            disjoint = &region.rects[..region.header.nCount as usize];
        }
        DeleteObject(rgn);
    }
    let mut ps = PAINTSTRUCT::default();
    let dc = BeginPaint(hwnd, &mut ps);
    SCENE.with_borrow(|s| {
        if let Some(s) = s {
            if disjoint.is_empty() {
                paint_region(s, dc, ps.rcPaint);
            } else {
                for &r in disjoint {
                    let mut clipped = RECT::default();
                    if IntersectRect(&mut clipped, &r, &ps.rcPaint) != 0 {
                        paint_region(s, dc, clipped);
                    }
                }
            }
        }
    });
    EndPaint(hwnd, &ps);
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
    SelectObject(dc, GetStockObject(HOLLOW_BRUSH));
    SetDCPenColor(dc, stroke_color);
    Polygon(dc, pts.as_ptr(), 5);
    SelectObject(dc, GetStockObject(DC_BRUSH));
}

const ODS_NOFOCUSRECT: u32 = 0x0200;

unsafe fn draw_theme_slider(
    dc: HDC,
    r: RECT,
    s: &Scene,
    off: bool,
    focus: bool,
    hover: f32,
    press: f32,
) {
    let c = s.colors;
    fill(dc, r, c.header);
    let cut = s.layout.px(10);
    let border = if off {
        c.rule
    } else if focus {
        AMBER
    } else {
        lerp_color(c.ink, AMBER, 0.55 * hover)
    };
    chamfered_polygon(dc, r, cut, c.track, border);

    let pad = s.layout.px(3);
    let inner_w = (r.right - r.left) - 2 * pad;
    let inner_h = (r.bottom - r.top) - 2 * pad;
    if inner_w <= 4 || inner_h <= 4 {
        return;
    }

    let base_tw = inner_w / 2;
    let cx0 = r.left + pad + inner_w / 4;
    let cx1 = r.left + pad + 3 * inner_w / 4;
    let stretch = 1.0 + (s.theme_thumb.velocity.abs() * 0.06).min(0.22);
    let tw = ((base_tw as f32) * stretch)
        .round()
        .clamp(4.0, inner_w as f32) as i32;
    let cx = cx0 as f32 + (cx1 - cx0) as f32 * s.theme_thumb.value;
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
    let blend = s.theme_thumb.value.clamp(0.0, 1.0);
    let thumb_cut = (left_cut as f32 + (right_cut - left_cut) as f32 * blend)
        .round()
        .clamp(
            1.0,
            ((thumb_rect.bottom - thumb_rect.top).max(3) / 2) as f32,
        ) as i32;
    let thumb_color = if off { c.chip } else { AMBER };
    chamfered_polygon(
        dc,
        thumb_rect,
        thumb_cut,
        thumb_color,
        if off { c.rule } else { AMBER },
    );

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
    let base_text = if off { c.muted } else { c.ink };
    label(dc, left_rect, s.fonts.small, base_text, "浅色", DT_CENTER);
    label(dc, right_rect, s.fonts.small, base_text, "深色", DT_CENTER);

    let saved = SaveDC(dc);
    IntersectClipRect(
        dc,
        thumb_rect.left,
        thumb_rect.top,
        thumb_rect.right,
        thumb_rect.bottom,
    );
    let active_text = if off { c.muted } else { rgb(0x171714) };
    label(dc, left_rect, s.fonts.small, active_text, "浅色", DT_CENTER);
    label(
        dc,
        right_rect,
        s.fonts.small,
        active_text,
        "深色",
        DT_CENTER,
    );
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
            anim.press.value.clamp(0.0, 1.15)
        } else if selected {
            1.0
        } else {
            0.0
        };
        let flash = if off || !s.motion {
            0.0
        } else {
            anim.flash.value.clamp(0.0, 1.0)
        };
        let r = d.rcItem;
        with_backbuffer(d.hDC, r, |dc| {
            if id == Id::Theme {
                draw_theme_slider(dc, r, s, off, focus, hover, press);
                return;
            }
            let c = s.colors;
            let dark = id == Id::Primary;
            let zoom = matches!(id, Id::LogSmaller | Id::LogLarger | Id::LogCopy);
            fill(dc, r, c.panel);

            let shrink = (press * s.layout.px(if zoom { 1 } else { 2 }) as f32)
                .round()
                .clamp(0.0, 3.0) as i32;
            let br = RECT {
                left: r.left + shrink,
                top: r.top + shrink,
                right: (r.right - shrink).max(r.left + shrink + 4),
                bottom: (r.bottom - shrink).max(r.top + shrink + 4),
            };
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
            let rest_fill = if off {
                c.chip
            } else if dark {
                rgb(0x292824)
            } else {
                lerp_color(c.chip, AMBER, copy_t)
            };
            let hover_fill = if dark {
                rgb(0x36342e)
            } else {
                lerp_color(lerp_color(c.chip, c.ink, 0.08), AMBER, copy_t)
            };
            let base = if off {
                c.chip
            } else {
                let hovered = lerp_color(rest_fill, hover_fill, hover);
                lerp_color(hovered, AMBER, (press + 0.24 * flash).clamp(0.0, 1.0))
            };
            let rest_border = if off || zoom {
                lerp_color(c.rule, AMBER, copy_t)
            } else {
                c.ink
            };
            let border = if off {
                c.rule
            } else {
                let hb = lerp_color(
                    rest_border,
                    AMBER,
                    if zoom { 0.8 * hover } else { 0.5 * hover },
                );
                lerp_color(hb, AMBER, (press + flash).clamp(0.0, 1.0))
            };
            let cut = s.layout.px(if zoom { 4 } else { 10 });
            chamfered_polygon(dc, br, cut, base, border);
            if id == Id::Primary && !off {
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
                    bar_col,
                );
            }
            let rest_text = if off {
                c.muted
            } else if dark {
                rgb(0xfffefa)
            } else {
                lerp_color(c.ink, rgb(0x171714), copy_t)
            };
            let text_color = if off {
                c.muted
            } else {
                lerp_color(
                    rest_text,
                    rgb(0x181815),
                    (press + 0.25 * flash).clamp(0.0, 1.0),
                )
            };
            let font = if zoom { s.fonts.small } else { s.fonts.strong };
            label(dc, br, font, text_color, &text, DT_CENTER);
            if focus {
                let inset = s.layout.px(if zoom { 2 } else { 3 }) + shrink;
                let w = (r.right - r.left - 2 * inset).max(4);
                let h = (r.bottom - r.top - 2 * inset).max(4);
                chamfered_outline(
                    dc,
                    rect(r.left + inset, r.top + inset, w, h),
                    (cut - inset).max(2),
                    AMBER,
                );
            }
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

unsafe fn draw_roller(dc: HDC, r: RECT, id: Id, hwnd_item: HWND, s: &Scene) {
    let c = s.colors;
    let bg = s.bg(Some(id));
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
    let right_align = matches!(id, Id::Jumps | Id::Hit | Id::Land | Id::Elapsed);

    let Some(roller) = s.rollers.get(&id).filter(|rl| !rl.slots.is_empty()) else {
        let mut buf = [0u16; 128];
        let n = GetWindowTextW(hwnd_item, buf.as_mut_ptr(), 128);
        label(
            dc,
            r,
            font,
            c.ink,
            &String::from_utf16_lossy(&buf[..n.max(0) as usize]),
            if right_align { DT_RIGHT } else { DT_LEFT },
        );
        SelectObject(dc, old_font);
        return;
    };

    let mut digit_widths = [0i32; 10];
    let digit_w = if GetCharWidth32W(dc, '0' as u32, '9' as u32, digit_widths.as_mut_ptr()) != 0 {
        digit_widths.iter().copied().max().unwrap_or(0)
    } else {
        ('0'..='9').map(|d| char_width(dc, d)).max().unwrap_or(0)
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
    let base_y = r.top + (r.bottom - r.top - line_h) / 2;
    let clip_top = base_y.max(r.top);
    let clip_bottom = (base_y + line_h).min(r.bottom);
    let pitch = line_h + s.layout.px(2).max(2);
    let flash_t = if s.motion {
        match id {
            Id::Score => {
                let strength = if s.score_flash_strong { 0.78 } else { 0.38 };
                s.score_flash.value.clamp(0.0, 1.0) * strength
            }
            Id::Jumps => s.jumps_flash.value.clamp(0.0, 1.0) * 0.30,
            _ => 0.0,
        }
    } else {
        0.0
    };
    let active_ink = if flash_t > 0.01 {
        lerp_color(c.ink, accent_amber(c), flash_t)
    } else {
        c.ink
    };

    for (slot, &slot_w) in roller.slots.iter().zip(widths) {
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
                IntersectClipRect(dc, slot_x, clip_top, slot_x + slot_w, clip_bottom);

                let v = spring.value;
                if spring.settled() || (v - v.round()).abs() < 0.002 {
                    let d = char::from_digit((v.round() as i32).rem_euclid(10) as u32, 10)
                        .unwrap_or('0');
                    draw_digit(d, base_y, active_ink);
                } else {
                    let lo = v.floor();
                    let frac = v - lo;
                    let lo_i = lo as i32;
                    let d0 = char::from_digit(lo_i.rem_euclid(10) as u32, 10).unwrap_or('0');
                    let d1 = char::from_digit((lo_i + 1).rem_euclid(10) as u32, 10).unwrap_or('0');

                    let fade0 = (frac * frac).min(0.82);
                    let rem = 1.0 - frac;
                    let fade1 = (rem * rem).min(0.82);

                    let y0 = base_y - (frac * pitch as f32).round() as i32;
                    let y1 = base_y + (rem * pitch as f32).round() as i32;
                    draw_digit(d0, y0, lerp_color(active_ink, bg, fade0));
                    draw_digit(d1, y1, lerp_color(active_ink, bg, fade1));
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

pub unsafe fn phase_badge(hwnd: HWND, dc: HDC) {
    SCENE.with_borrow(|s| {
        let Some(s) = s else { return };
        let mut r = RECT::default();
        GetClientRect(hwnd, &mut r);
        let mut buf = [0u16; 128];
        let n = GetWindowTextW(hwnd, buf.as_mut_ptr(), 128);
        let text = String::from_utf16_lossy(&buf[..n.max(0) as usize]);
        let (bg, border, left_bar, fg) = s.current_phase_colors();
        let slide_t = if s.motion {
            s.phase_slide.value.clamp(0.0, 1.0)
        } else {
            1.0
        };
        let cut = s.layout.px(8);
        with_backbuffer(dc, r, |mem| {
            fill(mem, r, s.colors.panel);
            chamfered_polygon(mem, r, cut, bg, border);
            if left_bar != bg {
                fill(
                    mem,
                    rect(
                        r.left + 1,
                        r.top + 1,
                        s.layout.px(3).max(2),
                        (r.bottom - r.top - 2).max(1),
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
                let span =
                    ((r.right - r.left - cut - s.layout.px(2)) as f32 * ratio).round() as i32;
                if span > 0 {
                    fill(
                        mem,
                        rect(r.left + 1, r.bottom - 1 - bar_h, span, bar_h),
                        AMBER,
                    );
                }
            }
            let show_beacon = s.phase_beacon_active && (r.right - r.left) >= s.layout.px(110);
            if show_beacon {
                let cx = r.left + s.layout.px(14);
                let cy = (r.top + r.bottom) / 2;
                let dot_r = s.layout.px(3).max(2);
                let elapsed = s
                    .frame_time
                    .saturating_duration_since(s.transition)
                    .as_secs_f32();
                SelectObject(mem, GetStockObject(DC_PEN));
                SelectObject(mem, GetStockObject(DC_BRUSH));
                if s.phase_tone == PhaseTone::Active {
                    if s.motion {
                        let cyc = (elapsed % 1.45) / 1.45;
                        let ease = 1.0 - (1.0 - cyc).powi(2);
                        let ring_r = (dot_r as f32 * (1.1 + 1.35 * ease)).round() as i32;
                        let ring_col = lerp_color(fg, bg, 0.28 + 0.72 * cyc);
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
                    SetDCPenColor(mem, fg);
                    SetDCBrushColor(mem, fg);
                    Ellipse(mem, cx - dot_r, cy - dot_r, cx + dot_r + 1, cy + dot_r + 1);
                } else {
                    let breath = if s.motion {
                        0.45 + 0.55 * (0.5 + 0.5 * (elapsed * 3.6).sin())
                    } else {
                        1.0
                    };
                    let dot_col = lerp_color(bg, AMBER, breath);
                    SetDCPenColor(mem, dot_col);
                    SetDCBrushColor(mem, dot_col);
                    Ellipse(mem, cx - dot_r, cy - dot_r, cx + dot_r + 1, cy + dot_r + 1);
                }
            }
            let dy = ((1.0 - slide_t) * s.layout.px(3) as f32).round() as i32;
            let text_left = if show_beacon {
                r.left + s.layout.px(20)
            } else {
                r.left + s.layout.px(6)
            };
            let text_pad_r = if show_beacon {
                s.layout.px(10)
            } else {
                s.layout.px(6)
            };
            let tr = rect(
                text_left,
                r.top + dy,
                (r.right - text_left - text_pad_r).max(1),
                (r.bottom - r.top).max(1),
            );
            let fg_fade = lerp_color(bg, fg, 0.45 + 0.55 * slide_t);
            label(mem, tr, s.fonts.strong, fg_fade, &text, DT_CENTER);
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
        let is_alert = text.contains("失败")
            || text.contains("缺少")
            || text.contains("退出")
            || text.contains("无法")
            || text.contains("断开");
        let cut = s.layout.px(8);
        let anim_t = if s.motion {
            s.notice_anim.value.clamp(0.0, 1.0)
        } else {
            1.0
        };
        with_backbuffer(dc, r, |mem| {
            fill(mem, r, s.colors.paper);
            let banner_bg = lerp_color(s.colors.paper, AMBER, 0.55 + 0.45 * anim_t);
            chamfered_polygon(mem, r, cut, banner_bg, banner_bg);
            let full_h = (r.bottom - r.top - 2).max(1);
            let bar_h = ((full_h as f32) * (0.25 + 0.75 * anim_t)).round().max(1.0) as i32;
            let bar_y = r.top + 1 + (full_h - bar_h) / 2;
            fill(
                mem,
                rect(r.left + 1, bar_y, s.layout.px(5).max(3), bar_h),
                if is_alert { ALERT } else { rgb(0x171714) },
            );
            let dx = ((1.0 - anim_t) * s.layout.px(8) as f32).round() as i32;
            let tr = rect(
                r.left + s.layout.px(14) + dx,
                r.top,
                (r.right - r.left - s.layout.px(24) - dx).max(1),
                (r.bottom - r.top).max(1),
            );
            let text_col = lerp_color(banner_bg, rgb(0x171714), 0.35 + 0.65 * anim_t);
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
            let bx = (r.left + s.layout.px(2) + shrink).max(r.left);
            let by = (r.top + (r.bottom - r.top - box_sz) / 2 + shrink).max(r.top);
            let sz = (box_sz - 2 * shrink).max(8);
            let box_r = rect(bx, by, sz, sz);
            let box_fill = if disabled {
                c.chip
            } else {
                lerp_color(c.chip, AMBER, chk)
            };
            let box_border = if disabled {
                c.rule
            } else {
                lerp_color(lerp_color(c.ink, AMBER, hover * 0.7), AMBER, chk)
            };
            chamfered_polygon(mem, box_r, s.layout.px(4).max(2), box_fill, box_border);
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
                let pen = CreatePen(
                    PS_SOLID,
                    s.layout.px(2).max(2),
                    if disabled { c.muted } else { rgb(0x171714) },
                );
                if !pen.is_null() {
                    let old_pen = SelectObject(mem, pen);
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
                    SelectObject(mem, old_pen);
                    DeleteObject(pen);
                }
            }
            let tx = bx + sz + s.layout.px(9);
            let tr = rect(
                tx,
                r.top,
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
                    AMBER,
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
        let open_t = if s.motion {
            s.combo_open.value.clamp(0.0, 1.0)
        } else if dropped {
            1.0
        } else {
            0.0
        };
        let c = s.colors;
        with_backbuffer(dc, r, |mem| {
            fill(mem, r, c.panel);
            let hover_fill = lerp_color(c.chip, c.ink, 0.06);
            let bg = if disabled {
                c.chip
            } else {
                lerp_color(c.chip, hover_fill, hover.max(open_t))
            };
            let border = if disabled {
                c.rule
            } else {
                lerp_color(
                    c.ink,
                    AMBER,
                    (hover * 0.65 + press * 0.35).max(open_t).clamp(0.0, 1.0),
                )
            };
            chamfered_polygon(mem, r, s.layout.px(8), bg, border);
            let arrow_zone = s.layout.px(24);
            let tr = rect(
                r.left + s.layout.px(10),
                r.top,
                (r.right - r.left - arrow_zone - s.layout.px(12)).max(1),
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
            let cx = r.right - arrow_zone / 2 - s.layout.px(2);
            let cy = (r.top + r.bottom) / 2;
            let aw = s.layout.px(4).max(3);
            let ah = s.layout.px(3).max(2);
            let dir = 1.0 - 2.0 * open_t;
            let base_y = (cy as f32 - (ah as f32 * 0.5) * dir).round() as i32;
            let tip_y = (cy as f32 + (ah as f32) * dir).round() as i32;
            let tri = [
                POINT {
                    x: cx - aw,
                    y: base_y,
                },
                POINT {
                    x: cx + aw,
                    y: base_y,
                },
                POINT { x: cx, y: tip_y },
            ];
            let arrow_col = if disabled {
                c.muted
            } else {
                lerp_color(c.ink, AMBER, (hover * 0.7).max(open_t).clamp(0.0, 1.0))
            };
            SelectObject(mem, GetStockObject(DC_PEN));
            SelectObject(mem, GetStockObject(DC_BRUSH));
            SetDCPenColor(mem, arrow_col);
            SetDCBrushColor(mem, arrow_col);
            Polygon(mem, tri.as_ptr(), 3);
            if focused {
                let inset = s.layout.px(2);
                let w = (r.right - r.left - 2 * inset).max(4);
                let h = (r.bottom - r.top - 2 * inset).max(4);
                chamfered_outline(
                    mem,
                    rect(r.left + inset, r.top + inset, w, h),
                    s.layout.px(6),
                    AMBER,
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
        with_backbuffer(d.hDC, r, |mem| {
            let bg = if selected { AMBER } else { c.panel };
            let fg = if selected { rgb(0x171714) } else { c.ink };
            fill(mem, r, bg);
            if selected || current {
                let bar_w = s.layout.px(3).max(2);
                let pad_y = s.layout.px(3).max(2);
                fill(
                    mem,
                    rect(
                        r.left + s.layout.px(2),
                        r.top + pad_y,
                        bar_w,
                        (r.bottom - r.top - 2 * pad_y).max(1),
                    ),
                    if selected { rgb(0x171714) } else { AMBER },
                );
            }
            let tr = rect(
                r.left + s.layout.px(11),
                r.top,
                (r.right - r.left - s.layout.px(18)).max(1),
                (r.bottom - r.top).max(1),
            );
            label(mem, tr, s.fonts.body, fg, &text, DT_LEFT);
        });
    });
}

pub unsafe fn ledger_item(d: &DRAWITEMSTRUCT) {
    if d.itemID == u32::MAX {
        return;
    }
    SCENE.with_borrow(|s| {
        let Some(s) = s else { return };
        let len = SendMessageW(d.hwndItem, LB_GETTEXTLEN, d.itemID as usize, 0);
        if !(0..=4096).contains(&len) {
            return;
        }
        LEDGER_WBUF.with_borrow_mut(|buf| {
            let needed = len as usize + 1;
            if buf.len() < needed {
                buf.resize(needed, 0);
            }
            let got = SendMessageW(
                d.hwndItem,
                LB_GETTEXT,
                d.itemID as usize,
                buf.as_mut_ptr() as isize,
            );
            if got < 0 {
                return;
            }
            let got_len = (got as usize).min(len as usize);
            let r = d.rcItem;
            let c = s.colors;
            let selected = d.itemState & ODS_SELECTED != 0;
            let even = d.itemID.is_multiple_of(2);
            let zebra = if even {
                c.panel
            } else {
                lerp_color(c.panel, c.paper, 0.36)
            };
            let bg = if selected {
                lerp_color(zebra, AMBER, 0.22)
            } else {
                zebra
            };
            let entry = s.log_items.get(d.itemID as usize).copied();
            let mut bar_col = if selected {
                AMBER
            } else {
                entry
                    .map(|(_, _, tone)| tone)
                    .unwrap_or(LogTone::Normal)
                    .bar_color(c.rule)
            };
            let mut row_bg = bg;
            let mut fg = c.ink;
            let mut slide_x = 0;
            let mut bar_grow = 1.0_f32;
            if s.motion {
                if let Some((_, added_at, _)) = entry {
                    let age = s
                        .frame_time
                        .saturating_duration_since(added_at)
                        .as_secs_f32();
                    if age < 0.28 {
                        let p = age / 0.28;
                        let ease = 1.0 - (1.0 - p).powi(3);
                        slide_x = ((1.0 - ease) * s.layout.px(10) as f32).round() as i32;
                        row_bg = lerp_color(bg, bar_col, 0.13 * (1.0 - ease));
                        fg = lerp_color(row_bg, c.ink, 0.25 + 0.75 * ease);
                        bar_col = lerp_color(row_bg, bar_col, ease);
                        bar_grow = 0.15 + 0.85 * ease;
                    }
                }
            }
            with_backbuffer(d.hDC, r, |mem| {
                fill(mem, r, row_bg);
                let bar_w = s.layout.px(3).max(2);
                let pad_y = s.layout.px(2).max(1);
                let full_bar_h = (r.bottom - r.top - 2 * pad_y).max(1);
                let bar_h = ((full_bar_h as f32) * bar_grow).round().max(1.0) as i32;
                fill(
                    mem,
                    rect(r.left + s.layout.px(2), r.top + pad_y, bar_w, bar_h),
                    bar_col,
                );
                let mut tr = rect(
                    r.left + s.layout.px(11) + slide_x,
                    r.top,
                    (r.right - r.left - s.layout.px(15) - slide_x).max(1),
                    (r.bottom - r.top).max(1),
                );
                let old_font = SelectObject(mem, s.fonts.log);
                SetBkMode(mem, TRANSPARENT as i32);
                SetTextColor(mem, fg);
                DrawTextW(
                    mem,
                    buf.as_ptr(),
                    got_len as i32,
                    &mut tr,
                    DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX,
                );
                SelectObject(mem, old_font);
            });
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
        assert_eq!(PhaseTone::for_phase("playing", false), PhaseTone::Active);
        assert_eq!(
            PhaseTone::for_phase("capture_blocked", false),
            PhaseTone::Alert
        );
        assert_eq!(PhaseTone::for_phase("stopped", true), PhaseTone::Alert);
        assert_eq!(PhaseTone::for_phase("stopped", false), PhaseTone::Idle);
        assert_eq!(lerp_color(light.paper, light.ink, 0.0), light.paper);
        assert_eq!(lerp_color(light.paper, light.ink, 1.0), light.ink);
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
            #[cfg(target_arch = "x86_64")]
            let avx2 = is_x86_feature_detected!("avx2");
            #[cfg(not(target_arch = "x86_64"))]
            let avx2 = false;
            downsample_2x_row(&r0, &r1, &mut actual, avx2);
            assert_eq!(actual, expected, "width={w}");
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
}
