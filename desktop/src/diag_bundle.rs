use crate::{Frame, Result};
use serde::{Deserialize, Serialize};
use std::{
    f64::consts::TAU,
    fs,
    path::{Path, PathBuf},
};

/// 5x7 column-major bitmap font for printable ASCII 32..=126 (95 glyphs).
/// Each `[u8; 5]` stores 5 columns (left to right), where bit 0 is the top row
/// and bit 6 is the bottom row.
static FONT_5X7: [[u8; 5]; 95] = [
    [0x00, 0x00, 0x00, 0x00, 0x00], // 32 ' '
    [0x00, 0x00, 0x5F, 0x00, 0x00], // 33 '!'
    [0x00, 0x07, 0x00, 0x07, 0x00], // 34 '"'
    [0x14, 0x7F, 0x14, 0x7F, 0x14], // 35 '#'
    [0x24, 0x2A, 0x7F, 0x2A, 0x12], // 36 '$'
    [0x23, 0x13, 0x08, 0x64, 0x62], // 37 '%'
    [0x36, 0x49, 0x55, 0x22, 0x50], // 38 '&'
    [0x00, 0x05, 0x03, 0x00, 0x00], // 39 '\''
    [0x00, 0x1C, 0x22, 0x41, 0x00], // 40 '('
    [0x00, 0x41, 0x22, 0x1C, 0x00], // 41 ')'
    [0x14, 0x08, 0x3E, 0x08, 0x14], // 42 '*'
    [0x08, 0x08, 0x3E, 0x08, 0x08], // 43 '+'
    [0x00, 0x50, 0x30, 0x00, 0x00], // 44 ','
    [0x08, 0x08, 0x08, 0x08, 0x08], // 45 '-'
    [0x00, 0x60, 0x60, 0x00, 0x00], // 46 '.'
    [0x20, 0x10, 0x08, 0x04, 0x02], // 47 '/'
    [0x3E, 0x51, 0x49, 0x45, 0x3E], // 48 '0'
    [0x00, 0x42, 0x7F, 0x40, 0x00], // 49 '1'
    [0x42, 0x61, 0x51, 0x49, 0x46], // 50 '2'
    [0x21, 0x41, 0x45, 0x4B, 0x31], // 51 '3'
    [0x18, 0x14, 0x12, 0x7F, 0x10], // 52 '4'
    [0x27, 0x45, 0x45, 0x45, 0x39], // 53 '5'
    [0x3C, 0x4A, 0x49, 0x49, 0x30], // 54 '6'
    [0x01, 0x71, 0x09, 0x05, 0x03], // 55 '7'
    [0x36, 0x49, 0x49, 0x49, 0x36], // 56 '8'
    [0x06, 0x49, 0x49, 0x29, 0x1E], // 57 '9'
    [0x00, 0x36, 0x36, 0x00, 0x00], // 58 ':'
    [0x00, 0x56, 0x36, 0x00, 0x00], // 59 ';'
    [0x08, 0x14, 0x22, 0x41, 0x00], // 60 '<'
    [0x14, 0x14, 0x14, 0x14, 0x14], // 61 '='
    [0x00, 0x41, 0x22, 0x14, 0x08], // 62 '>'
    [0x02, 0x01, 0x51, 0x09, 0x06], // 63 '?'
    [0x32, 0x49, 0x79, 0x41, 0x3E], // 64 '@'
    [0x7E, 0x11, 0x11, 0x11, 0x7E], // 65 'A'
    [0x7F, 0x49, 0x49, 0x49, 0x36], // 66 'B'
    [0x3E, 0x41, 0x41, 0x41, 0x22], // 67 'C'
    [0x7F, 0x41, 0x41, 0x22, 0x1C], // 68 'D'
    [0x7F, 0x49, 0x49, 0x49, 0x41], // 69 'E'
    [0x7F, 0x09, 0x09, 0x09, 0x01], // 70 'F'
    [0x3E, 0x41, 0x49, 0x49, 0x7A], // 71 'G'
    [0x7F, 0x08, 0x08, 0x08, 0x7F], // 72 'H'
    [0x00, 0x41, 0x7F, 0x41, 0x00], // 73 'I'
    [0x20, 0x40, 0x41, 0x3F, 0x01], // 74 'J'
    [0x7F, 0x08, 0x14, 0x22, 0x41], // 75 'K'
    [0x7F, 0x40, 0x40, 0x40, 0x40], // 76 'L'
    [0x7F, 0x02, 0x0C, 0x02, 0x7F], // 77 'M'
    [0x7F, 0x04, 0x08, 0x10, 0x7F], // 78 'N'
    [0x3E, 0x41, 0x41, 0x41, 0x3E], // 79 'O'
    [0x7F, 0x09, 0x09, 0x09, 0x06], // 80 'P'
    [0x3E, 0x41, 0x51, 0x21, 0x5E], // 81 'Q'
    [0x7F, 0x09, 0x19, 0x29, 0x46], // 82 'R'
    [0x46, 0x49, 0x49, 0x49, 0x31], // 83 'S'
    [0x01, 0x01, 0x7F, 0x01, 0x01], // 84 'T'
    [0x3F, 0x40, 0x40, 0x40, 0x3F], // 85 'U'
    [0x1F, 0x20, 0x40, 0x20, 0x1F], // 86 'V'
    [0x3F, 0x40, 0x38, 0x40, 0x3F], // 87 'W'
    [0x63, 0x14, 0x08, 0x14, 0x63], // 88 'X'
    [0x07, 0x08, 0x70, 0x08, 0x07], // 89 'Y'
    [0x61, 0x51, 0x49, 0x45, 0x43], // 90 'Z'
    [0x00, 0x7F, 0x41, 0x41, 0x00], // 91 '['
    [0x02, 0x04, 0x08, 0x10, 0x20], // 92 '\'
    [0x00, 0x41, 0x41, 0x7F, 0x00], // 93 ']'
    [0x04, 0x02, 0x01, 0x02, 0x04], // 94 '^'
    [0x40, 0x40, 0x40, 0x40, 0x40], // 95 '_'
    [0x00, 0x01, 0x02, 0x04, 0x00], // 96 '`'
    [0x20, 0x54, 0x54, 0x54, 0x78], // 97 'a'
    [0x7F, 0x48, 0x44, 0x44, 0x38], // 98 'b'
    [0x38, 0x44, 0x44, 0x44, 0x20], // 99 'c'
    [0x38, 0x44, 0x44, 0x48, 0x7F], // 100 'd'
    [0x38, 0x54, 0x54, 0x54, 0x18], // 101 'e'
    [0x08, 0x7E, 0x09, 0x01, 0x02], // 102 'f'
    [0x0C, 0x52, 0x52, 0x52, 0x3E], // 103 'g'
    [0x7F, 0x08, 0x04, 0x04, 0x78], // 104 'h'
    [0x00, 0x44, 0x7D, 0x40, 0x00], // 105 'i'
    [0x20, 0x40, 0x44, 0x3D, 0x00], // 106 'j'
    [0x7F, 0x10, 0x28, 0x44, 0x00], // 107 'k'
    [0x00, 0x41, 0x7F, 0x40, 0x00], // 108 'l'
    [0x7C, 0x04, 0x18, 0x04, 0x78], // 109 'm'
    [0x7C, 0x08, 0x04, 0x04, 0x78], // 110 'n'
    [0x38, 0x44, 0x44, 0x44, 0x38], // 111 'o'
    [0x7C, 0x14, 0x14, 0x14, 0x08], // 112 'p'
    [0x08, 0x14, 0x14, 0x18, 0x7C], // 113 'q'
    [0x7C, 0x08, 0x04, 0x04, 0x08], // 114 'r'
    [0x48, 0x54, 0x54, 0x54, 0x20], // 115 's'
    [0x04, 0x3F, 0x44, 0x40, 0x20], // 116 't'
    [0x3C, 0x40, 0x40, 0x20, 0x7C], // 117 'u'
    [0x1C, 0x20, 0x40, 0x20, 0x1C], // 118 'v'
    [0x3C, 0x40, 0x30, 0x40, 0x3C], // 119 'w'
    [0x44, 0x28, 0x10, 0x28, 0x44], // 120 'x'
    [0x0C, 0x50, 0x50, 0x50, 0x3C], // 121 'y'
    [0x44, 0x64, 0x54, 0x4C, 0x44], // 122 'z'
    [0x00, 0x08, 0x36, 0x41, 0x00], // 123 '{'
    [0x00, 0x00, 0x7F, 0x00, 0x00], // 124 '|'
    [0x00, 0x41, 0x36, 0x08, 0x00], // 125 '}'
    [0x08, 0x04, 0x08, 0x10, 0x08], // 126 '~'
];

#[inline]
fn valid_bgr_buf(buf: &[u8], w: usize, h: usize) -> bool {
    w > 0
        && h > 0
        && w.checked_mul(h)
            .and_then(|n| n.checked_mul(3))
            .is_some_and(|need| buf.len() >= need)
}

#[inline]
pub(crate) fn set_pixel(buf: &mut [u8], w: usize, h: usize, x: i32, y: i32, bgr: [u8; 3]) {
    if x < 0 || y < 0 {
        return;
    }
    let (xu, yu) = (x as usize, y as usize);
    if xu >= w || yu >= h {
        return;
    }
    let idx = (yu * w + xu) * 3;
    if idx + 2 < buf.len() {
        buf[idx..idx + 3].copy_from_slice(&bgr);
    }
}

fn stamp_disc(buf: &mut [u8], w: usize, h: usize, cx: i32, cy: i32, bgr: [u8; 3], thickness: i32) {
    let t = thickness.max(1);
    if t == 1 {
        set_pixel(buf, w, h, cx, cy, bgr);
        return;
    }
    let r = t / 2;
    let r2 = r * r;
    for dy in -r..=r {
        for dx in -r..=r {
            if dx * dx + dy * dy <= r2 {
                set_pixel(buf, w, h, cx.saturating_add(dx), cy.saturating_add(dy), bgr);
            }
        }
    }
}

pub(crate) fn draw_filled_rect(
    buf: &mut [u8],
    w: usize,
    h: usize,
    rect: [i32; 4],
    bgr: [u8; 3],
) {
    if !valid_bgr_buf(buf, w, h) {
        return;
    }
    let [x, y, rw, rh] = rect;
    if rw <= 0 || rh <= 0 {
        return;
    }
    let x0 = i64::from(x).clamp(0, w as i64) as usize;
    let y0 = i64::from(y).clamp(0, h as i64) as usize;
    let x1 = (i64::from(x) + i64::from(rw)).clamp(0, w as i64) as usize;
    let y1 = (i64::from(y) + i64::from(rh)).clamp(0, h as i64) as usize;
    if x0 >= x1 || y0 >= y1 {
        return;
    }
    for row in y0..y1 {
        let start = (row * w + x0) * 3;
        let end = (row * w + x1) * 3;
        for px in buf[start..end].as_chunks_mut::<3>().0 {
            px.copy_from_slice(&bgr);
        }
    }
}

pub(crate) fn blend_filled_rect(
    buf: &mut [u8],
    w: usize,
    h: usize,
    rect: [i32; 4],
    bgr: [u8; 3],
    alpha: f64,
) {
    if !valid_bgr_buf(buf, w, h) {
        return;
    }
    let a = alpha.clamp(0.0, 1.0);
    if a >= 1.0 {
        draw_filled_rect(buf, w, h, rect, bgr);
        return;
    }
    if a <= 0.0 {
        return;
    }
    let [x, y, rw, rh] = rect;
    if rw <= 0 || rh <= 0 {
        return;
    }
    let x0 = i64::from(x).clamp(0, w as i64) as usize;
    let y0 = i64::from(y).clamp(0, h as i64) as usize;
    let x1 = (i64::from(x) + i64::from(rw)).clamp(0, w as i64) as usize;
    let y1 = (i64::from(y) + i64::from(rh)).clamp(0, h as i64) as usize;
    if x0 >= x1 || y0 >= y1 {
        return;
    }
    let inv = 1.0 - a;
    for row in y0..y1 {
        let start = (row * w + x0) * 3;
        let end = (row * w + x1) * 3;
        for px in buf[start..end].as_chunks_mut::<3>().0 {
            px[0] = (f64::from(px[0]) * inv + f64::from(bgr[0]) * a).round() as u8;
            px[1] = (f64::from(px[1]) * inv + f64::from(bgr[1]) * a).round() as u8;
            px[2] = (f64::from(px[2]) * inv + f64::from(bgr[2]) * a).round() as u8;
        }
    }
}

pub(crate) fn draw_rect(
    buf: &mut [u8],
    w: usize,
    h: usize,
    rect: [i32; 4],
    bgr: [u8; 3],
    thickness: i32,
) {
    if !valid_bgr_buf(buf, w, h) {
        return;
    }
    let [x, y, rw, rh] = rect;
    if rw <= 0 || rh <= 0 {
        return;
    }
    let t = thickness.max(1);
    let top_h = t.min(rh);
    let bot_y = y.saturating_add(rh - top_h).max(y);
    let left_w = t.min(rw);
    let right_x = x.saturating_add(rw - left_w).max(x);

    draw_filled_rect(buf, w, h, [x, y, rw, top_h], bgr);
    draw_filled_rect(buf, w, h, [x, bot_y, rw, top_h], bgr);
    draw_filled_rect(buf, w, h, [x, y, left_w, rh], bgr);
    draw_filled_rect(buf, w, h, [right_x, y, left_w, rh], bgr);
}

pub(crate) fn draw_line(
    buf: &mut [u8],
    w: usize,
    h: usize,
    p0: (i32, i32),
    p1: (i32, i32),
    bgr: [u8; 3],
    thickness: i32,
) {
    if !valid_bgr_buf(buf, w, h) {
        return;
    }
    let (mut x0, mut y0) = (i64::from(p0.0), i64::from(p0.1));
    let (x1, y1) = (i64::from(p1.0), i64::from(p1.1));
    let dx = (x1 - x0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let dy = -(y1 - y0).abs();
    let sy = if y0 < y1 { 1 } else { -1 };
    let mut err = dx + dy;
    let t = thickness.max(1);

    loop {
        if let (Ok(xi), Ok(yi)) = (i32::try_from(x0), i32::try_from(y0)) {
            stamp_disc(buf, w, h, xi, yi, bgr, t);
        }
        if x0 == x1 && y0 == y1 {
            break;
        }
        let e2 = 2 * err;
        if e2 >= dy {
            if x0 == x1 {
                break;
            }
            err += dy;
            x0 += sx;
        }
        if e2 <= dx {
            if y0 == y1 {
                break;
            }
            err += dx;
            y0 += sy;
        }
    }
}

pub(crate) fn draw_cross(
    buf: &mut [u8],
    w: usize,
    h: usize,
    center: (i32, i32),
    arm: i32,
    bgr: [u8; 3],
    thickness: i32,
) {
    if !valid_bgr_buf(buf, w, h) || arm < 0 {
        return;
    }
    let (cx, cy) = center;
    let t = thickness.max(1);
    draw_line(
        buf,
        w,
        h,
        (cx.saturating_sub(arm), cy),
        (cx.saturating_add(arm), cy),
        bgr,
        t,
    );
    draw_line(
        buf,
        w,
        h,
        (cx, cy.saturating_sub(arm)),
        (cx, cy.saturating_add(arm)),
        bgr,
        t,
    );
}

pub(crate) fn draw_ellipse(
    buf: &mut [u8],
    w: usize,
    h: usize,
    center: (f64, f64),
    radii: (f64, f64),
    bgr: [u8; 3],
    thickness: i32,
) {
    if !valid_bgr_buf(buf, w, h) {
        return;
    }
    let (cx, cy) = center;
    let (rx, ry) = radii;
    if !cx.is_finite() || !cy.is_finite() || !rx.is_finite() || !ry.is_finite() {
        return;
    }
    if rx <= 0.0 || ry <= 0.0 {
        return;
    }
    let steps = ((rx.max(ry) * TAU).ceil() as usize).clamp(36, 1024);
    let t = thickness.max(1);
    let pt = |i: usize| {
        let theta = (i as f64 / steps as f64) * TAU;
        (
            (cx + rx * theta.cos()).round() as i32,
            (cy + ry * theta.sin()).round() as i32,
        )
    };
    let mut prev = pt(0);
    for i in 1..=steps {
        let curr = pt(i % steps);
        draw_line(buf, w, h, prev, curr, bgr, t);
        prev = curr;
    }
}

pub(crate) fn draw_polyline(
    buf: &mut [u8],
    w: usize,
    h: usize,
    pts: &[(f64, f64)],
    closed: bool,
    bgr: [u8; 3],
    thickness: i32,
) {
    if !valid_bgr_buf(buf, w, h) || pts.is_empty() {
        return;
    }
    let t = thickness.max(1);
    let finite: Vec<(i32, i32)> = pts
        .iter()
        .filter(|(x, y)| x.is_finite() && y.is_finite())
        .map(|(x, y)| (x.round() as i32, y.round() as i32))
        .collect();
    if finite.is_empty() {
        return;
    }
    if finite.len() == 1 {
        stamp_disc(buf, w, h, finite[0].0, finite[0].1, bgr, t);
        return;
    }
    for pair in finite.windows(2) {
        draw_line(buf, w, h, pair[0], pair[1], bgr, t);
    }
    if closed && finite.len() >= 3 {
        draw_line(buf, w, h, finite[finite.len() - 1], finite[0], bgr, t);
    }
}

pub(crate) fn draw_text_5x7(
    buf: &mut [u8],
    w: usize,
    h: usize,
    origin: (i32, i32),
    text: &str,
    bgr: [u8; 3],
    scale: i32,
) {
    if !valid_bgr_buf(buf, w, h) || text.is_empty() {
        return;
    }
    let s = scale.max(1);
    let mut cursor_x = origin.0;
    let mut cursor_y = origin.1;
    let adv_x = 6_i32.saturating_mul(s);
    let adv_y = 9_i32.saturating_mul(s);

    for ch in text.chars() {
        if ch == '\n' {
            cursor_x = origin.0;
            cursor_y = cursor_y.saturating_add(adv_y);
            continue;
        }
        if ch == '\r' {
            continue;
        }
        let idx = if ch == '\t' {
            0usize
        } else if ch.is_ascii() && (32..=126).contains(&(ch as u32)) {
            (ch as u8 - 32) as usize
        } else {
            (b'?' - 32) as usize
        };
        let glyph = FONT_5X7[idx];
        for (col, &bits) in glyph.iter().enumerate() {
            for row in 0..7 {
                if (bits >> row) & 1 != 0 {
                    let px = cursor_x.saturating_add((col as i32) * s);
                    let py = cursor_y.saturating_add(row * s);
                    if s == 1 {
                        set_pixel(buf, w, h, px, py, bgr);
                    } else {
                        draw_filled_rect(buf, w, h, [px, py, s, s], bgr);
                    }
                }
            }
        }
        cursor_x = cursor_x.saturating_add(adv_x);
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct DotCandidateDiag {
    pub cx: f64,
    pub cy: f64,
    #[serde(default)]
    pub bbox: [i32; 4],
    pub area: i32,
    pub aspect: f64,
    pub fill_rate: f64,
    pub outer_ring_dv: f64,
    pub outer_ring_min_dc: f64,
    pub midline_dy: f64,
    pub accepted: bool,
    pub reject_reason: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct WhiteBlockDiag {
    pub is_white_block: bool,
    pub white_ratio: f64,
    pub median_bg_dist: f64,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct TopFaceDiag {
    pub model: String,
    #[serde(default)]
    pub center_x: f64,
    #[serde(default)]
    pub center_y: f64,
    pub top_y: f64,
    pub top_width: f64,
    #[serde(default)]
    pub bbox: [i32; 4],
    #[serde(default)]
    pub contour_pts: Vec<(f64, f64)>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct PieceDiag {
    pub x: f64,
    pub y: f64,
    pub foot_bottom_y: f64,
    #[serde(default)]
    pub bbox: [i32; 4],
    pub source: String,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct ClosedLoopDiag {
    pub along_err_px: f64,
    pub cross_err_px: f64,
    pub reg_trusted: bool,
    pub method: String,
    #[serde(default)]
    pub c1_x: Option<f64>,
    #[serde(default)]
    pub c1_y: Option<f64>,
    #[serde(default)]
    pub p1_x: Option<f64>,
    #[serde(default)]
    pub p1_y: Option<f64>,
    #[serde(default)]
    pub p1_foot_bottom_y: Option<f64>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct TimingDiag {
    pub requested_hold_ms: f64,
    pub actual_hold_ms: f64,
    pub jitter_ms: f64,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct JumpDiagReport {
    pub tag: String,
    pub id: String,
    #[serde(default)]
    pub jump_index: u64,
    #[serde(default)]
    pub result: String,
    #[serde(default)]
    pub dot_candidates: Vec<DotCandidateDiag>,
    pub white_block: Option<WhiteBlockDiag>,
    pub top_face: Option<TopFaceDiag>,
    pub piece: Option<PieceDiag>,
    pub closed_loop: Option<ClosedLoopDiag>,
    pub ripple_score: f64,
    pub timing: TimingDiag,
    #[serde(default)]
    pub notes: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DiagBundlePaths {
    pub before_png: PathBuf,
    pub after_png: Option<PathBuf>,
    pub json: PathBuf,
}

fn candidate_box(cand: &DotCandidateDiag) -> [i32; 4] {
    if cand.bbox[2] > 0 && cand.bbox[3] > 0 {
        return cand.bbox;
    }
    let aspect = if cand.aspect.is_finite() && cand.aspect > 0.2 {
        cand.aspect.clamp(0.4, 4.0)
    } else {
        1.5
    };
    let area = f64::from(cand.area.max(9));
    let bw = (area * aspect).sqrt().round().max(6.0) as i32;
    let bh = (f64::from(bw) / aspect).round().max(4.0) as i32;
    let bx = (cand.cx - f64::from(bw) * 0.5).round() as i32;
    let by = (cand.cy - f64::from(bh) * 0.5).round() as i32;
    [bx, by, bw, bh]
}

pub(crate) fn annotate_before_frame(before: &Frame, report: &JumpDiagReport) -> Result<Frame> {
    if !before.valid() {
        return Err("diag_bundle: invalid before frame".into());
    }
    let mut out = before.clone();
    let (w, h) = (out.width, out.height);
    let buf = &mut out.bgr;

    const COL_GREEN: [u8; 3] = [0, 255, 0];
    const COL_RED: [u8; 3] = [0, 0, 255];
    const COL_CYAN: [u8; 3] = [255, 255, 0];
    const COL_TEAL: [u8; 3] = [220, 180, 0];
    const COL_YELLOW: [u8; 3] = [0, 255, 255];
    const COL_ORANGE: [u8; 3] = [0, 165, 255];
    const COL_MAGENTA: [u8; 3] = [255, 0, 255];
    const COL_WHITE: [u8; 3] = [255, 255, 255];

    // 1. Target bounding box and top-face contour/ellipse.
    if let Some(tf) = &report.top_face {
        if tf.bbox[2] > 0 && tf.bbox[3] > 0 {
            draw_rect(buf, w, h, tf.bbox, COL_TEAL, 1);
        }
        if !tf.contour_pts.is_empty() {
            let closed = tf.model != "ellipse" && tf.contour_pts.len() >= 3;
            draw_polyline(buf, w, h, &tf.contour_pts, closed, COL_CYAN, 2);
        }
        let cx = if tf.center_x > 0.0 {
            tf.center_x
        } else if tf.bbox[2] > 0 {
            f64::from(tf.bbox[0]) + 0.5 * f64::from(tf.bbox[2])
        } else {
            0.0
        };
        let cy = if tf.center_y > 0.0 {
            tf.center_y
        } else if tf.top_width > 0.0 {
            tf.top_y + 0.5 * tf.top_width * 0.577_35
        } else {
            0.0
        };
        if tf.model == "ellipse" && tf.top_width > 2.0 && cx > 0.0 && cy > 0.0 {
            let rx = 0.5 * tf.top_width;
            let ry = rx * 0.577_35;
            draw_ellipse(buf, w, h, (cx, cy), (rx, ry), COL_CYAN, 1);
        }
        if cx > 0.0 && cy > 0.0 {
            draw_cross(buf, w, h, (cx.round() as i32, cy.round() as i32), 7, COL_GREEN, 1);
        }
    }

    // 2. Dot candidate boxes with accept (green) / reject (red) color coding.
    for (idx, cand) in report.dot_candidates.iter().enumerate() {
        let color = if cand.accepted { COL_GREEN } else { COL_RED };
        let cbox = candidate_box(cand);
        draw_rect(buf, w, h, cbox, color, 1);
        draw_cross(
            buf,
            w,
            h,
            (cand.cx.round() as i32, cand.cy.round() as i32),
            3,
            color,
            1,
        );
        let tag = if cand.accepted {
            format!("D{idx}:OK")
        } else {
            format!("D{idx}:NO")
        };
        let label_y = if cbox[1] >= 46 {
            cbox[1] - 9
        } else {
            cbox[1].saturating_add(cbox[3]).saturating_add(2)
        };
        draw_text_5x7(buf, w, h, (cbox[0], label_y), &tag, color, 1);
    }

    // 3. Piece contact center vs foot bottom + aim vector line.
    if let Some(p) = &report.piece {
        if p.bbox[2] > 0 && p.bbox[3] > 0 {
            draw_rect(buf, w, h, p.bbox, COL_MAGENTA, 1);
        }
        let px = p.x.round() as i32;
        let py = p.y.round() as i32;
        let fy = p.foot_bottom_y.round() as i32;
        if let Some(tf) = &report.top_face {
            if tf.center_x > 0.0 && tf.center_y > 0.0 {
                draw_line(
                    buf,
                    w,
                    h,
                    (px, py),
                    (tf.center_x.round() as i32, tf.center_y.round() as i32),
                    [200, 200, 200],
                    1,
                );
            }
        }
        draw_line(buf, w, h, (px, py), (px, fy), [0, 210, 255], 1);
        draw_cross(buf, w, h, (px, fy), 6, COL_ORANGE, 1);
        draw_text_5x7(buf, w, h, (px + 8, fy - 3), "F", COL_ORANGE, 1);
        draw_cross(buf, w, h, (px, py), 7, COL_YELLOW, 2);
        draw_text_5x7(buf, w, h, (px + 9, py - 3), "P", COL_YELLOW, 1);
    }

    // 4. Top HUD text strip with timing, ripple, residuals, and white-block badge.
    let hud_h = 36_i32.min(h as i32);
    blend_filled_rect(buf, w, h, [0, 0, w as i32, hud_h], [16, 16, 16], 0.78);

    let line1 = format!(
        "[{}] {} #{} rip={:.2} req={:.1} act={:.1} jit={:+.2}ms",
        report.tag,
        report.id,
        report.jump_index,
        report.ripple_score,
        report.timing.requested_hold_ms,
        report.timing.actual_hold_ms,
        report.timing.jitter_ms
    );
    draw_text_5x7(buf, w, h, (4, 4), &line1, COL_WHITE, 1);

    let line2 = match &report.closed_loop {
        Some(cl) => format!(
            "along={:+.1} cross={:+.1} trust={} ({})",
            cl.along_err_px,
            cl.cross_err_px,
            if cl.reg_trusted { "Y" } else { "N" },
            cl.method
        ),
        None => "closed_loop=none".to_string(),
    };
    draw_text_5x7(buf, w, h, (4, 14), &line2, COL_CYAN, 1);

    let accepted_dots = report.dot_candidates.iter().filter(|d| d.accepted).count();
    let piece_str = match &report.piece {
        Some(p) => format!("P({:.0},{:.0},f={:.0},{})", p.x, p.y, p.foot_bottom_y, p.source),
        None => "P(none)".to_string(),
    };
    let top_str = match &report.top_face {
        Some(tf) => format!("T({},w={:.0})", tf.model, tf.top_width),
        None => "T(none)".to_string(),
    };
    let line3 = format!(
        "{piece_str} {top_str} dots={accepted_dots}/{}",
        report.dot_candidates.len()
    );
    draw_text_5x7(buf, w, h, (4, 24), &line3, COL_YELLOW, 1);

    // 5. White-block badge.
    if let Some(wb) = &report.white_block {
        let (badge_bg, badge_fg, badge_text) = if wb.is_white_block {
            (
                [0, 60, 210],
                COL_WHITE,
                format!("WB:DENY {:.0}% d={:.0}", wb.white_ratio * 100.0, wb.median_bg_dist),
            )
        } else {
            (
                [35, 95, 35],
                [215, 255, 215],
                format!("WB:NO {:.0}% d={:.0}", wb.white_ratio * 100.0, wb.median_bg_dist),
            )
        };
        let badge_w = ((badge_text.len() as i32) * 6 + 6).min(w as i32 - 4).max(16);
        let bx = (w as i32 - badge_w - 4).max(2);
        let by = if hud_h + 14 <= h as i32 { hud_h + 2 } else { 2 };
        draw_filled_rect(buf, w, h, [bx, by, badge_w, 11], badge_bg);
        draw_text_5x7(buf, w, h, (bx + 3, by + 2), &badge_text, badge_fg, 1);
    }

    Ok(out)
}

pub(crate) fn annotate_after_frame(after: &Frame, report: &JumpDiagReport) -> Result<Frame> {
    if !after.valid() {
        return Err("diag_bundle: invalid after frame".into());
    }
    let mut out = after.clone();
    let (w, h) = (out.width, out.height);
    let buf = &mut out.bgr;

    const COL_CYAN: [u8; 3] = [255, 255, 0];
    const COL_YELLOW: [u8; 3] = [0, 255, 255];
    const COL_ORANGE: [u8; 3] = [0, 165, 255];
    const COL_MAGENTA: [u8; 3] = [255, 0, 255];
    const COL_WHITE: [u8; 3] = [255, 255, 255];

    let hud_h = 24_i32.min(h as i32);
    blend_filled_rect(buf, w, h, [0, 0, w as i32, hud_h], [16, 16, 16], 0.78);

    if let Some(cl) = &report.closed_loop {
        let header = format!(
            "[{}] AFTER {} trust={} along={:+.1} cross={:+.1}",
            report.tag,
            cl.method,
            if cl.reg_trusted { "Y" } else { "N" },
            cl.along_err_px,
            cl.cross_err_px
        );
        draw_text_5x7(buf, w, h, (4, 4), &header, COL_WHITE, 1);

        if let (Some(cx), Some(cy), Some(px), Some(py)) = (cl.c1_x, cl.c1_y, cl.p1_x, cl.p1_y) {
            draw_line(
                buf,
                w,
                h,
                (cx.round() as i32, cy.round() as i32),
                (px.round() as i32, py.round() as i32),
                COL_MAGENTA,
                1,
            );
        }
        if let (Some(cx), Some(cy)) = (cl.c1_x, cl.c1_y) {
            let (xi, yi) = (cx.round() as i32, cy.round() as i32);
            draw_cross(buf, w, h, (xi, yi), 9, COL_CYAN, 2);
            draw_rect(buf, w, h, [xi - 11, yi - 11, 23, 23], COL_CYAN, 1);
            draw_text_5x7(buf, w, h, (xi + 13, yi - 4), "C1", COL_CYAN, 1);
        }
        if let (Some(px), Some(py)) = (cl.p1_x, cl.p1_y) {
            let (xi, yi) = (px.round() as i32, py.round() as i32);
            if let Some(fy) = cl.p1_foot_bottom_y {
                let fyi = fy.round() as i32;
                draw_line(buf, w, h, (xi, yi), (xi, fyi), COL_ORANGE, 1);
                draw_cross(buf, w, h, (xi, fyi), 5, COL_ORANGE, 1);
            }
            draw_cross(buf, w, h, (xi, yi), 8, COL_YELLOW, 2);
            draw_text_5x7(buf, w, h, (xi + 10, yi - 4), "P1", COL_YELLOW, 1);
        }
    } else {
        let header = format!("[{}] AFTER {} (no closed-loop)", report.tag, report.id);
        draw_text_5x7(buf, w, h, (4, 4), &header, COL_WHITE, 1);
    }

    Ok(out)
}

pub(crate) fn export_diag_bundle(
    dir: &Path,
    tag: &str,
    id: &str,
    before: &Frame,
    after: Option<&Frame>,
    report: &JumpDiagReport,
) -> Result<DiagBundlePaths> {
    if !before.valid() {
        return Err("diag_bundle: invalid before frame".into());
    }
    if let Some(af) = after {
        if !af.valid() {
            return Err("diag_bundle: invalid after frame".into());
        }
    }
    fs::create_dir_all(dir).map_err(|e| e.to_string())?;

    let stem = format!("{tag}_{id}");
    let before_png = dir.join(format!("{stem}_diag_before.png"));
    let json_path = dir.join(format!("{stem}_diag.json"));

    let annotated_before = annotate_before_frame(before, report)?;
    annotated_before.write(&before_png)?;

    let after_png = if let Some(af) = after {
        let path = dir.join(format!("{stem}_diag_after.png"));
        let annotated_after = annotate_after_frame(af, report)?;
        annotated_after.write(&path)?;
        Some(path)
    } else {
        None
    };

    let mut json_text = serde_json::to_string_pretty(report).map_err(|e| e.to_string())?;
    json_text.push('\n');
    fs::write(&json_path, json_text).map_err(|e| e.to_string())?;

    Ok(DiagBundlePaths {
        before_png,
        after_png,
        json: json_path,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn blank_bgr(w: usize, h: usize, fill: [u8; 3]) -> Vec<u8> {
        let mut buf = Vec::with_capacity(w * h * 3);
        for _ in 0..(w * h) {
            buf.extend_from_slice(&fill);
        }
        buf
    }

    fn pixel_at(buf: &[u8], w: usize, x: usize, y: usize) -> [u8; 3] {
        let i = (y * w + x) * 3;
        [buf[i], buf[i + 1], buf[i + 2]]
    }

    #[test]
    fn overlay_primitives_mutate_expected_pixels_and_clip_safely() {
        let (w, h) = (64, 48);
        let mut buf = blank_bgr(w, h, [10, 20, 30]);

        // Filled rect
        draw_filled_rect(&mut buf, w, h, [4, 6, 8, 5], [1, 2, 3]);
        assert_eq!(pixel_at(&buf, w, 4, 6), [1, 2, 3]);
        assert_eq!(pixel_at(&buf, w, 11, 10), [1, 2, 3]);
        assert_eq!(pixel_at(&buf, w, 3, 6), [10, 20, 30]);
        assert_eq!(pixel_at(&buf, w, 12, 6), [10, 20, 30]);

        // Outline rect
        draw_rect(&mut buf, w, h, [20, 10, 10, 8], [0, 255, 0], 1);
        assert_eq!(pixel_at(&buf, w, 20, 10), [0, 255, 0]);
        assert_eq!(pixel_at(&buf, w, 29, 17), [0, 255, 0]);
        assert_eq!(pixel_at(&buf, w, 25, 14), [10, 20, 30]);

        // Cross
        draw_cross(&mut buf, w, h, (40, 24), 4, [0, 0, 255], 1);
        assert_eq!(pixel_at(&buf, w, 40, 24), [0, 0, 255]);
        assert_eq!(pixel_at(&buf, w, 36, 24), [0, 0, 255]);
        assert_eq!(pixel_at(&buf, w, 44, 24), [0, 0, 255]);
        assert_eq!(pixel_at(&buf, w, 40, 20), [0, 0, 255]);
        assert_eq!(pixel_at(&buf, w, 40, 28), [0, 0, 255]);
        assert_eq!(pixel_at(&buf, w, 45, 24), [10, 20, 30]);

        // Ellipse
        draw_ellipse(&mut buf, w, h, (48.0, 36.0), (10.0, 6.0), [255, 255, 0], 1);
        assert_eq!(pixel_at(&buf, w, 58, 36), [255, 255, 0]);
        assert_eq!(pixel_at(&buf, w, 38, 36), [255, 255, 0]);
        assert_eq!(pixel_at(&buf, w, 48, 30), [255, 255, 0]);
        assert_eq!(pixel_at(&buf, w, 48, 42), [255, 255, 0]);
        assert_eq!(pixel_at(&buf, w, 48, 36), [10, 20, 30]);

        // Polyline (closed triangle)
        draw_polyline(
            &mut buf,
            w,
            h,
            &[(2.0, 40.0), (14.0, 40.0), (8.0, 30.0)],
            true,
            [255, 0, 255],
            1,
        );
        assert_eq!(pixel_at(&buf, w, 8, 40), [255, 0, 255]);
        assert_eq!(pixel_at(&buf, w, 8, 30), [255, 0, 255]);

        // Out-of-bounds coordinates must not panic.
        draw_rect(&mut buf, w, h, [-20, -20, 30, 30], [9, 9, 9], 2);
        draw_cross(&mut buf, w, h, (-5, 500), 10, [9, 9, 9], 3);
        draw_ellipse(&mut buf, w, h, (0.0, 0.0), (f64::NAN, 5.0), [9, 9, 9], 1);
        draw_polyline(&mut buf, w, h, &[(f64::INFINITY, 1.0), (1.0, 1.0)], false, [9, 9, 9], 1);
    }

    #[test]
    fn font_5x7_covers_all_printable_ascii_and_renders_text() {
        assert_eq!(FONT_5X7.len(), 95);
        for code in 33_u8..=126 {
            let glyph = FONT_5X7[(code - 32) as usize];
            assert!(
                glyph.iter().any(|&col| col != 0),
                "printable ASCII {} ({}) must have non-empty glyph",
                code,
                code as char
            );
            assert!(
                glyph.iter().all(|&col| col < 0x80),
                "glyph {} must fit in 7 rows",
                code as char
            );
        }

        let (w, h) = (180, 32);
        let mut buf = blank_bgr(w, h, [0, 0, 0]);
        let msg = "AB09!?+-.,:=()[]{}~";
        draw_text_5x7(&mut buf, w, h, (4, 6), msg, [255, 255, 255], 1);

        // Verify 'A' (first glyph) top/side pixels at (4..9, 6..13).
        assert_eq!(pixel_at(&buf, w, 4, 7), [255, 255, 255]);
        assert_eq!(pixel_at(&buf, w, 6, 6), [255, 255, 255]);
        assert_eq!(pixel_at(&buf, w, 4, 6), [0, 0, 0]);
        // Verify 1-px inter-character gap column after 'A' (x = 9) is untouched.
        for y in 6..13 {
            assert_eq!(pixel_at(&buf, w, 9, y), [0, 0, 0]);
        }
        // Verify non-empty foreground pixel count across rendered text.
        let lit = buf
            .as_chunks::<3>()
            .0
            .iter()
            .filter(|px| **px == [255, 255, 255])
            .count();
        assert!(lit > 100, "expected >100 lit pixels, got {lit}");
    }

    #[test]
    fn export_diag_bundle_writes_valid_pngs_and_parseable_json() {
        let dir = tempfile::tempdir().unwrap();
        let (w, h) = (320, 240);
        let before = Frame {
            width: w,
            height: h,
            bgr: blank_bgr(w, h, [180, 190, 200]),
        };
        let after = Frame {
            width: w,
            height: h,
            bgr: blank_bgr(w, h, [175, 185, 195]),
        };

        let report = JumpDiagReport {
            tag: "miss".into(),
            id: "20261206_001234_0001".into(),
            jump_index: 42,
            result: "miss".into(),
            dot_candidates: vec![
                DotCandidateDiag {
                    cx: 210.5,
                    cy: 92.25,
                    bbox: [204, 88, 13, 9],
                    area: 84,
                    aspect: 1.44,
                    fill_rate: 0.72,
                    outer_ring_dv: 18.5,
                    outer_ring_min_dc: 16.2,
                    midline_dy: 1.5,
                    accepted: true,
                    reject_reason: None,
                },
                DotCandidateDiag {
                    cx: 212.0,
                    cy: 145.0,
                    bbox: [207, 140, 10, 10],
                    area: 72,
                    aspect: 1.0,
                    fill_rate: 0.72,
                    outer_ring_dv: 14.0,
                    outer_ring_min_dc: 9.0,
                    midline_dy: 54.0,
                    accepted: false,
                    reject_reason: Some("midline_dy > 20".into()),
                },
            ],
            white_block: Some(WhiteBlockDiag {
                is_white_block: true,
                white_ratio: 0.81,
                median_bg_dist: 32.0,
            }),
            top_face: Some(TopFaceDiag {
                model: "ellipse".into(),
                center_x: 210.0,
                center_y: 92.0,
                top_y: 66.0,
                top_width: 90.0,
                bbox: [160, 66, 100, 110],
                contour_pts: vec![(165.0, 92.0), (210.0, 66.0), (255.0, 92.0)],
            }),
            piece: Some(PieceDiag {
                x: 96.0,
                y: 172.2,
                foot_bottom_y: 186.0,
                bbox: [82, 130, 28, 56],
                source: "skin-shape".into(),
            }),
            closed_loop: Some(ClosedLoopDiag {
                along_err_px: 14.3,
                cross_err_px: -2.1,
                reg_trusted: true,
                method: "bg_ncc".into(),
                c1_x: Some(155.0),
                c1_y: Some(120.0),
                p1_x: Some(167.4),
                p1_y: Some(112.9),
                p1_foot_bottom_y: Some(126.7),
            }),
            ripple_score: 0.12,
            timing: TimingDiag {
                requested_hold_ms: 412.5,
                actual_hold_ms: 412.8,
                jitter_ms: 0.3,
            },
            notes: Some("white_block_denial_active".into()),
        };

        let paths = export_diag_bundle(
            dir.path(),
            &report.tag,
            &report.id,
            &before,
            Some(&after),
            &report,
        )
        .unwrap();

        assert_eq!(
            paths.before_png.file_name().unwrap().to_str().unwrap(),
            "miss_20261206_001234_0001_diag_before.png"
        );
        assert_eq!(
            paths
                .after_png
                .as_ref()
                .unwrap()
                .file_name()
                .unwrap()
                .to_str()
                .unwrap(),
            "miss_20261206_001234_0001_diag_after.png"
        );
        assert_eq!(
            paths.json.file_name().unwrap().to_str().unwrap(),
            "miss_20261206_001234_0001_diag.json"
        );

        let before_bytes = fs::read(&paths.before_png).unwrap();
        assert!(before_bytes.starts_with(b"\x89PNG\r\n\x1a\n"));
        let decoded_before = Frame::read(&paths.before_png).unwrap();
        assert_eq!((decoded_before.width, decoded_before.height), (w, h));
        assert_ne!(decoded_before.bgr, before.bgr);

        let after_png = paths.after_png.as_ref().unwrap();
        let after_bytes = fs::read(after_png).unwrap();
        assert!(after_bytes.starts_with(b"\x89PNG\r\n\x1a\n"));
        let decoded_after = Frame::read(after_png).unwrap();
        assert_eq!((decoded_after.width, decoded_after.height), (w, h));
        assert_ne!(decoded_after.bgr, after.bgr);

        let json_raw = fs::read_to_string(&paths.json).unwrap();
        let parsed: JumpDiagReport = serde_json::from_str(&json_raw).unwrap();
        assert_eq!(parsed, report);
    }

    #[test]
    fn export_diag_bundle_handles_missing_after_and_invalid_frames() {
        let dir = tempfile::tempdir().unwrap();
        let before = Frame {
            width: 80,
            height: 60,
            bgr: blank_bgr(80, 60, [50, 60, 70]),
        };
        let report = JumpDiagReport {
            tag: "unknown".into(),
            id: "0002".into(),
            ripple_score: 0.27,
            timing: TimingDiag {
                requested_hold_ms: 300.0,
                actual_hold_ms: 300.1,
                jitter_ms: 0.1,
            },
            ..JumpDiagReport::default()
        };
        let paths = export_diag_bundle(dir.path(), "unknown", "0002", &before, None, &report).unwrap();
        assert!(paths.before_png.is_file());
        assert!(paths.after_png.is_none());
        assert!(paths.json.is_file());

        let bad = Frame {
            width: 10,
            height: 10,
            bgr: vec![0; 12],
        };
        assert!(export_diag_bundle(dir.path(), "bad", "0003", &bad, None, &report).is_err());
        assert!(export_diag_bundle(dir.path(), "bad", "0004", &before, Some(&bad), &report).is_err());
    }

    #[test]
    fn blend_and_scaled_multiline_text_work_as_expected() {
        let (w, h) = (120, 64);
        let mut buf = blank_bgr(w, h, [100, 100, 100]);
        blend_filled_rect(&mut buf, w, h, [0, 0, 40, 20], [0, 0, 0], 0.5);
        assert_eq!(pixel_at(&buf, w, 10, 10), [50, 50, 50]);
        assert_eq!(pixel_at(&buf, w, 45, 10), [100, 100, 100]);

        draw_text_5x7(&mut buf, w, h, (4, 4), "HI\n\u{4E2D}", [0, 255, 0], 2);
        // Second line starts at y = 4 + 9*2 = 22 and renders '?' fallback for non-ASCII.
        let line2_lit = (22..36)
            .flat_map(|yy| (4..16).map(move |xx| (xx, yy)))
            .filter(|&(xx, yy)| pixel_at(&buf, w, xx, yy) == [0, 255, 0])
            .count();
        assert!(line2_lit > 0);
    }
}
