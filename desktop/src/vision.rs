use crate::regions::{Mask, RegionScratch, Regions};
use crate::special_blocks::{bg_dist, PaymentRoof};
use crate::{Config, Frame};
use serde::Serialize;

#[derive(Clone, Debug, Serialize)]
pub struct Piece {
    pub x: f64,
    pub y: f64,
    pub bbox: [i32; 4],
    pub area: i32,
    pub tpl_score: f64,
    pub source: &'static str,
    pub shape_score: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct Block {
    pub x: f64,
    pub y: f64,
    pub bbox: [i32; 4],
    pub area: i32,
    pub top_y: f64,
    pub top_width: f64,
    pub dot: Option<(f64, f64, i32)>,
}

#[derive(Clone, Default)]
pub struct Detection {
    pub piece: Option<Piece>,
    pub target: Option<Block>,
    pub ambiguous_target: bool,
    pub piece_mask: Vec<u8>,
    pub block_mask: Vec<u8>,
    pub(crate) row_bg: Vec<u8>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct DotCandidateDiagnostics {
    pub cx: f64,
    pub cy: f64,
    pub bbox: [i32; 4],
    pub area: i32,
    pub aspect: f64,
    pub fill_rate: f64,
    pub outer_ring_dv: f64,
    pub outer_ring_min_dc: f64,
    pub midline_dy: f64,
    pub accepted: bool,
    pub reject_reason: Option<&'static str>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WhiteBlockCheck {
    pub is_white_block: bool,
    pub white_ratio: f64,
    pub median_bg_dist: f64,
}

#[derive(Clone, Debug, Default)]
pub struct TargetDiagnostics {
    pub dot_candidates: Vec<DotCandidateDiagnostics>,
    pub white_block: Option<WhiteBlockCheck>,
    pub top_face_model: &'static str,
    pub contour_pts: Vec<(f64, f64)>,
    pub shadow_stripped: bool,
    pub special_kind: Option<crate::special_blocks::SpecialKind>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Aim {
    pub piece: (f64, f64),
    pub target: (f64, f64),
}

impl Detection {
    pub(crate) fn aim(&self) -> Option<Aim> {
        let (piece, target) = self.piece.as_ref().zip(self.target.as_ref())?;
        Some(Aim {
            piece: (piece.x, piece.y),
            target: (target.x, target.y),
        })
    }
}

pub(crate) fn points_close((x, y): (f64, f64), (u, v): (f64, f64), tolerance: f64) -> bool {
    (x - u).abs() <= tolerance && (y - v).abs() <= tolerance
}

impl Aim {
    pub(crate) fn confirmed(self, previous: Option<Self>, cfg: &Config) -> bool {
        previous.is_some_and(|old| {
            points_close(old.piece, self.piece, cfg.f("settle_anchor_tol_px"))
                && points_close(old.target, self.target, cfg.f("target_consistency_px"))
        })
    }

    #[allow(dead_code)]
    pub(crate) fn vector_stable(self, previous: Self, tol_px: f64) -> bool {
        let vx0 = previous.target.0 - previous.piece.0;
        let vy0 = previous.target.1 - previous.piece.1;
        let vx1 = self.target.0 - self.piece.0;
        let vy1 = self.target.1 - self.piece.1;
        (vx1 - vx0).abs() <= tol_px && (vy1 - vy0).abs() <= tol_px
    }
}

fn check_frame(frame: &Frame) -> Result<(), String> {
    let area = frame.width.checked_mul(frame.height);
    if !frame.valid() || area.is_none_or(|n| n > i32::MAX as usize) {
        return Err("Invalid packed BGR frame dimensions".into());
    }
    Ok(())
}

pub fn axis_components(dx: f64, dy: f64, slope: f64) -> ((f64, f64), f64, f64) {
    let norm = (1.0 + slope * slope).sqrt();
    let ux = if dx >= 0.0 { 1.0 / norm } else { -1.0 / norm };
    let uy = -slope / norm;
    ((ux, uy), dx * ux + dy * uy, (dx * -uy + dy * ux).abs())
}

/// Called only after an unknown dark frame has a readable HUD. Require evidence
/// from this frame even when the piece and target match an earlier detection.
pub(crate) fn clear_dark_board(f: &Frame, d: &Detection, cfg: &Config) -> bool {
    let (Some(p), Some(t)) = (&d.piece, &d.target) else {
        return false;
    };
    if !f.valid() || !crate::landing::foot(f, d) {
        return false;
    }
    let (w, h) = (f.width as f64, f.height as f64);
    let [px, py, pw, ph] = p.bbox.map(f64::from);
    let foot_bottom_y = if ph > 0.0 { py + ph } else { p.y };
    let [tx, ty, tw, th] = t.bbox.map(f64::from);
    let trusted_piece = match p.source {
        "legacy" => p.tpl_score >= cfg.f("piece_template_min_score").max(0.52),
        "skin-shape" => p.shape_score >= 0.86,
        _ => false,
    };
    let (_, along, cross) = axis_components(t.x - p.x, t.y - p.y, cfg.f("axis_slope"));
    if !(trusted_piece
        && (0.5 * h..=0.76 * h).contains(&foot_bottom_y)
        && (0.03 * w..=0.12 * w).contains(&pw)
        && (1.4 * pw..=3.8 * pw).contains(&ph)
        && (0.08 * w..=0.58 * w).contains(&tw)
        && (0.25 * tw..=1.8 * tw).contains(&th)
        && (0.40 * tw..=tw + 1.).contains(&t.top_width)
        && (tx..tx + tw).contains(&t.x)
        && (ty..ty + th).contains(&t.y)
        && t.y < foot_bottom_y - cfg.f("target_min_up_ratio") * h
        && (cfg.f("min_jump_dist_ratio") * w..=cfg.f("max_jump_dist_ratio") * w).contains(&along)
        && cross <= cfg.f("axis_max_cross_ratio").min(0.30) * along)
    {
        return false;
    }

    // A playfield exposes the same slowly changing colour on both margins and
    // between the two platforms. A fixed panel can leave a real pawn visible
    // underneath and its text can even pass score recognition.
    let pixels = f.bgr.as_chunks::<3>().0;
    let pixel = |x: usize, y: usize| pixels[y * f.width + x];
    let left = f.width * 3 / 100;
    let right = f.width - 1 - left;
    let gap = (p.x + t.x) * 0.5;
    let mut previous = pixel(left, f.height / 4);
    for y in (f.height / 4..(foot_bottom_y as usize + 10).max(f.height * 65 / 100).min(f.height))
        .step_by((f.height / 160).max(1))
    {
        let bg = pixel(left, y);
        if bg_dist(bg, pixel(right, y)) > 12 || bg_dist(bg, previous) > 8 {
            return false;
        }
        previous = bg;
        for x in (left..=right).step_by((f.width / 160).max(1)) {
            if bg_dist(pixel(x, y), bg) <= 12 {
                continue;
            }
            let (x, y) = (x as f64, y as f64);
            // Allow the pawn's head above the legacy colour mask, its footing,
            // and the target with its leftward shadow. Keep the gap exposed.
            let pawn = (px - 3. ..=px + pw + 3.).contains(&x)
                && y >= py - 0.55 * ph
                && y <= foot_bottom_y;
            let footing = (x - p.x).abs() <= 0.22 * w && y >= foot_bottom_y - 0.60 * ph;
            let target = (tx - 0.40 * tw..=tx + tw + 3.).contains(&x)
                && (ty - 3. ..=ty + th + 3.).contains(&y);
            if (x - gap).abs() < 0.025 * w || !(pawn || footing || target) {
                return false;
            }
        }
    }
    // Flat/black capture data cannot substantiate even a plausible detection.
    [
        (p.x, foot_bottom_y - ph * 0.25),
        (p.x, foot_bottom_y + pw * 0.25),
        (t.x, t.y),
    ]
        .into_iter()
        .all(|(x, y)| {
            if x < 0.0 || y < 0.0 {
                return false;
            }
            let (x, y) = (x as usize, y as usize);
            x < f.width && y < f.height && bg_dist(pixel(x, y), pixel(left, y)) >= 20
        })
}

pub(crate) fn segments(row: &[u8]) -> impl Iterator<Item = (usize, usize)> + '_ {
    let mut offset = 0;
    std::iter::from_fn(move || {
        while row[offset..].starts_with(&[0; 16]) {
            offset += 16;
        }
        let l = offset + row[offset..].iter().position(|v| *v != 0)?;
        offset = l;
        while row[offset..].starts_with(&[row[l]; 16]) {
            offset += 16;
        }
        offset += row[offset..].iter().position(|v| *v == 0).unwrap_or(row.len() - offset);
        Some((l, offset - 1))
    })
}

static SAT_DIV: std::sync::LazyLock<[i32; 256]> = std::sync::LazyLock::new(|| {
    let mut table = [0; 256];
    for (v, slot) in table.iter_mut().enumerate().skip(1) {
        *slot = ((255 << 12) as f64 / v as f64).round_ties_even() as i32;
    }
    table
});

const TOPFACE_GAP: usize = 6;

pub(crate) fn scaled_topface_gap(frame_width: usize) -> usize {
    ((TOPFACE_GAP as f64) * (frame_width as f64 / 553.0))
        .round()
        .max(3.0) as usize
}

pub(crate) fn segments_bridged(row: &[u8], max_gap: usize, out: &mut Vec<(usize, usize)>) {
    out.clear();
    for (l, r) in segments(row) {
        if let Some(last) = out.last_mut() {
            if l.saturating_sub(last.1 + 1) <= max_gap {
                last.1 = r;
                continue;
            }
        }
        out.push((l, r));
    }
}

pub(crate) fn median_bin(bins: &[i32; 256], count: i32) -> f64 {
    let mut cumulative = 0;
    let mut lower = None;
    for (v, n) in bins.iter().enumerate() {
        cumulative += n;
        if cumulative > (count - 1) / 2 {
            lower.get_or_insert(v);
        }
        if cumulative > count / 2 {
            return (lower.unwrap() + v) as f64 * 0.5;
        }
    }
    unreachable!("histogram count mismatch")
}

fn median_f64(values: &mut [f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    values.sort_unstable_by(f64::total_cmp);
    let mid = values.len() / 2;
    if values.len().is_multiple_of(2) {
        Some((values[mid - 1] + values[mid]) * 0.5)
    } else {
        Some(values[mid])
    }
}

fn solve_2x2(a: [[f64; 2]; 2], b: [f64; 2]) -> Option<[f64; 2]> {
    let det = a[0][0] * a[1][1] - a[0][1] * a[1][0];
    if det.abs() < 1e-12 || !det.is_finite() {
        return None;
    }
    let x0 = (b[0] * a[1][1] - b[1] * a[0][1]) / det;
    let x1 = (a[0][0] * b[1] - a[1][0] * b[0]) / det;
    (x0.is_finite() && x1.is_finite()).then_some([x0, x1])
}

fn solve_3x3(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> Option<[f64; 3]> {
    for col in 0..3 {
        let mut piv = col;
        let mut max_v = a[col][col].abs();
        for (r, row) in a.iter().enumerate().skip(col + 1) {
            if row[col].abs() > max_v {
                max_v = row[col].abs();
                piv = r;
            }
        }
        if max_v < 1e-12 || !max_v.is_finite() {
            return None;
        }
        if piv != col {
            a.swap(col, piv);
            b.swap(col, piv);
        }
        let diag = a[col][col];
        for r in (col + 1)..3 {
            let factor = a[r][col] / diag;
            for c in col..3 {
                a[r][c] -= factor * a[col][c];
            }
            b[r] -= factor * b[col];
        }
    }
    let x2 = b[2] / a[2][2];
    let x1 = (b[1] - a[1][2] * x2) / a[1][1];
    let x0 = (b[0] - a[0][1] * x1 - a[0][2] * x2) / a[0][0];
    (x0.is_finite() && x1.is_finite() && x2.is_finite()).then_some([x0, x1, x2])
}

struct FaceCenterResult {
    x: f64,
    y: f64,
    top_width: f64,
    model: &'static str,
}

fn fit_upper_half_ellipse(
    rows: &[(usize, usize, usize)],
    w: usize,
    bw: usize,
    bh: usize,
    slope: f64,
) -> Option<(f64, f64, f64, f64)> {
    let slope = slope.max(0.2);
    let y_cap = if bh as f64 > 0.65 * bw as f64 {
        ((0.35 * bw as f64).ceil() as usize).max(12).min(bh)
    } else {
        bh.min((0.60 * bw as f64 * slope).ceil() as usize + 6)
    };
    let mut active: Vec<(f64, f64, f64)> = Vec::new();
    let mut active_lr: Vec<(usize, usize)> = Vec::new();
    let mut max_span = 0.0f64;
    let mut plateau = 0usize;
    let mut shrink = 0usize;
    for &(y, l, r) in rows {
        if y >= y_cap {
            break;
        }
        let span = (r - l + 1) as f64;
        if l > 1 && r + 2 < w {
            active.push((y as f64, (l + r) as f64 * 0.5, span * 0.5));
            active_lr.push((l, r));
        }
        if bh as f64 > 0.65 * bw as f64 && max_span >= (0.20 * bw as f64).max(24.0) {
            if span <= max_span + 1.0 {
                plateau += 1;
                if plateau >= 4 {
                    break;
                }
            } else {
                plateau = 0;
            }
        } else if max_span >= 0.45 * bw as f64 {
            if span + 0.5 < max_span {
                shrink += 1;
                if shrink >= 3 {
                    break;
                }
            } else {
                shrink = 0;
            }
        }
        max_span = max_span.max(span);
    }
    if active.len() < 4 {
        return None;
    }
    let mut mids: Vec<f64> = active.iter().map(|p| p.1).collect();
    let cx = median_f64(&mut mids)?;
    let mean_asym = active_lr
        .iter()
        .map(|&(l, r)| ((cx - l as f64) - (r as f64 - cx)).abs())
        .sum::<f64>()
        / active_lr.len() as f64;
    if mean_asym > 6.0 {
        return None;
    }
    let max_cy = 0.65 * bw as f64;

    // 1. Unconstrained 3-param LS: hw^2 = c2*y^2 + c1*y + c0
    let mut best: Option<(f64, f64, f64, f64)> = None;
    if active.len() >= 5 {
        let mut mat = [[0.0f64; 3]; 3];
        let mut rhs = [0.0f64; 3];
        for &(y, _, hw) in &active {
            let phi = [1.0, y, y * y];
            let z = hw * hw;
            for i in 0..3 {
                rhs[i] += phi[i] * z;
                for j in 0..3 {
                    mat[i][j] += phi[i] * phi[j];
                }
            }
        }
        if let Some([c0, c1, c2]) = solve_3x3(mat, rhs) {
            if c2 < -0.15 {
                let cy = -c1 / (2.0 * c2);
                let a2 = c0 - c2 * cy * cy;
                let b_over_a = (-1.0 / c2).sqrt();
                if a2 > 0.0
                    && (0.45..=0.70).contains(&b_over_a)
                    && (0.0..=max_cy).contains(&cy)
                {
                    let a = a2.sqrt();
                    let b = a * b_over_a;
                    if 2.0 * a >= (0.20 * bw as f64).max(20.0) && 2.0 * a <= 1.25 * bw as f64 {
                        let mse = active
                            .iter()
                            .map(|&(y, _, hw)| {
                                let dy_n = (y - cy) / b;
                                let pred = (a2 * (1.0 - dy_n * dy_n).max(0.0)).sqrt();
                                (hw - pred).powi(2)
                            })
                            .sum::<f64>()
                            / active.len() as f64;
                        let rms = mse.sqrt();
                        if rms < 3.5 {
                            best = Some((cx, cy, 2.0 * a, rms));
                        }
                    }
                }
            }
        }
    }

    // 2. Constrained isometric ellipse LS (b = a * slope): hw^2 + (y/slope)^2 = k0 + k1*y
    let mut mat2 = [[0.0f64; 2]; 2];
    let mut rhs2 = [0.0f64; 2];
    for &(y, _, hw) in &active {
        let z = hw * hw + (y / slope).powi(2);
        mat2[0][0] += 1.0;
        mat2[0][1] += y;
        mat2[1][0] += y;
        mat2[1][1] += y * y;
        rhs2[0] += z;
        rhs2[1] += y * z;
    }
    if let Some([k0, k1]) = solve_2x2(mat2, rhs2) {
        let cy = 0.5 * k1 * slope * slope;
        let a2 = k0 + (cy / slope).powi(2);
        if a2 > 0.0 && (0.0..=max_cy).contains(&cy) {
            let a = a2.sqrt();
            if 2.0 * a >= (0.20 * bw as f64).max(20.0) && 2.0 * a <= 1.25 * bw as f64 {
                let mse = active
                    .iter()
                    .map(|&(y, _, hw)| {
                        let pred = (a2 - ((y - cy) / slope).powi(2)).max(0.0).sqrt();
                        (hw - pred).powi(2)
                    })
                    .sum::<f64>()
                    / active.len() as f64;
                let rms = mse.sqrt();
                if rms < 3.5 && best.is_none_or(|b| rms <= b.3 + 0.35) {
                    best = Some((cx, cy, 2.0 * a, rms));
                }
            }
        }
    }
    best
}

fn extrapolate_missing_edge_diamond(
    rows: &[(usize, usize, usize)],
    w: usize,
    by: usize,
    bw: usize,
    bh: usize,
    slope: f64,
    piece_pos: Option<(f64, f64)>,
) -> Option<FaceCenterResult> {
    let dx_per_dy = 1.0 / slope.max(1e-6);
    let tol = (0.035 * bw as f64).max(3.5);
    let y_cap = bh.min((0.75 * bw as f64 * slope).ceil() as usize + 8);
    let sub = &rows[..rows.partition_point(|r| r.0 < y_cap)];
    if sub.len() < 6 {
        return None;
    }

    // Find leftmost and rightmost contour turning points (equator candidates).
    let unclipped_l: Vec<(usize, f64)> = sub
        .iter()
        .filter(|&&(_, l, _)| l > 1)
        .map(|&(y, l, _)| (y, l as f64))
        .collect();
    let unclipped_r: Vec<(usize, f64)> = sub
        .iter()
        .filter(|&&(_, _, r)| r + 2 < w)
        .map(|&(y, _, r)| (y, r as f64))
        .collect();

    let fit_one_side = |pts: &[(usize, f64)], is_right: bool| -> Option<(FaceCenterResult, f64)> {
        if pts.len() < 6 {
            return None;
        }
        let eq_idx = if is_right {
            pts.iter()
                .enumerate()
                .max_by(|a, b| a.1 .1.total_cmp(&b.1 .1))?
                .0
        } else {
            pts.iter()
                .enumerate()
                .min_by(|a, b| a.1 .1.total_cmp(&b.1 .1))?
                .0
        };
        if eq_idx < 3 || eq_idx + 3 > pts.len() {
            return None;
        }
        let (y_eq, _x_eq) = pts[eq_idx];
        let y_eq_f = y_eq as f64;
        let sign = if is_right { 1.0 } else { -1.0 };

        // Upper edge: x(y) = x_top + sign * y * dx_per_dy
        let mut x_tops: Vec<f64> = pts[..=eq_idx]
            .iter()
            .map(|&(y, x)| x - sign * (y as f64) * dx_per_dy)
            .collect();
        let x_top = median_f64(&mut x_tops)?;
        let upper_inliers = pts[..=eq_idx]
            .iter()
            .filter(|&&(y, x)| (x - (x_top + sign * (y as f64) * dx_per_dy)).abs() <= tol)
            .count();

        // A missing flank stays by the apex while the visible one expands.
        // Rows past the reflected tip belong to the base or a joined platform.
        let (_, l, r) = sub[0];
        let tip = (l + r) as f64 * 0.5;
        let upper = &sub[..sub.partition_point(|row| row.0 <= y_eq)];
        let partial = upper.iter().filter(|&&(_, left, right)| {
            let edge = if is_right { left } else { right };
            (edge as f64 - tip).abs() <= tol
        }).count() * 2 >= upper.len();
        let mut lower = &pts[eq_idx..];
        if partial {
            lower = &lower[..lower.partition_point(|row| row.0 <= 2 * y_eq)];
        }

        // Lower edge: x(y) = x_eq - sign * (y - y_eq) * dx_per_dy
        let mut bot_offsets: Vec<f64> = lower
            .iter()
            .map(|&(y, x)| x + sign * (y as f64 - y_eq_f) * dx_per_dy)
            .collect();
        let x_eq_med = median_f64(&mut bot_offsets)?;
        let lower_inliers = lower
            .iter()
            .filter(|&&(y, x)| (x - (x_eq_med - sign * (y as f64 - y_eq_f) * dx_per_dy)).abs() <= tol)
            .count();

        if upper_inliers < 4
            || lower_inliers < 4
            || upper_inliers * 2 < pts[..=eq_idx].len()
            || lower_inliers * 2 < lower.len()
        {
            return None;
        }
        // The extreme column can span several rows. Intersect the fitted
        // slopes instead of taking the first or last row as the exact turn.
        let height = (x_eq_med - x_top) / dx_per_dy;
        let cy_rel = if partial { (y_eq_f + sign * height) * 0.5 } else { height.abs() };
        let tw = 2.0 * cy_rel * dx_per_dy;
        if tw < 0.25 * bw as f64 || tw > 1.35 * bw as f64 || x_top <= 4.0 || x_top >= w as f64 - 4.0 {
            return None;
        }
        let x = if partial {
            // A real return edge exposes symmetric chords below the notch.
            // Reject a lone slope or a center that misses the visible tip.
            let mut mids = Vec::new();
            for &(row, left, right) in sub {
                let mid = (left + right) as f64 * 0.5;
                let half = (2.0 * cy_rel - row as f64) * dx_per_dy;
                if row as f64 >= cy_rel && half > 0. && (mid - x_top).abs() <= tol
                    && ((right - left) as f64 * 0.5 - half).abs() <= tol
                {
                    mids.push(mid);
                }
            }
            if mids.len() < 4 {
                return None;
            }
            let x = median_f64(&mut mids)?;
            // A half-pixel tie belongs to the visible end on either flank.
            let tip_x = x.clamp(l as f64, r as f64);
            if (tip_x - x).abs() > 0.5 {
                return None;
            }
            tip_x
        } else {
            x_top
        };
        let y = by as f64 + cy_rel;
        let cross = piece_pos.map_or(0., |(px, py)| axis_components(x - px, y - py, slope).2);
        let support = upper_inliers + lower_inliers + usize::from(is_right);
        let model = if partial { "partial-diamond" } else { "single-edge" };
        Some((FaceCenterResult { x, y, top_width: tw, model }, support as f64 - 0.35 * cross))
    };

    [fit_one_side(&unclipped_l, false), fit_one_side(&unclipped_r, true)]
        .into_iter().flatten()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(face, _)| face)
}

fn face_center_on_mask_ext(
    mask: &[u8],
    w: usize,
    by: usize,
    bw: usize,
    bh: usize,
    slope: f64,
    piece_pos: Option<(f64, f64)>,
) -> Option<FaceCenterResult> {
    if bh == 0 || bw == 0 || w == 0 {
        return None;
    }
    let gap = scaled_topface_gap(w);
    let band = |row: usize| &mask[row * w..][..w];
    let mut seg_buf = Vec::with_capacity(8);

    let fallback = |corner: f64| {
        let row = ((by as f64 + 0.2887 * bw as f64).round_ties_even() as usize) - by;
        if row >= bh {
            return None;
        }
        let mut row_segs = Vec::new();
        segments_bridged(band(row), gap, &mut row_segs);
        let (l, r) = row_segs
            .into_iter()
            .min_by_key(|(l, r)| std::cmp::Reverse(r - l + 1))?;
        let width = (r - l + 1) as f64;
        if width < 20.0 {
            return None;
        }
        let left = l <= 1;
        let right = r >= w.saturating_sub(2);
        let x = match (left, right) {
            (true, false) => r as f64 - width * 0.5,
            (false, true) => l as f64 + width * 0.5,
            _ => corner,
        };
        Some(FaceCenterResult {
            x,
            y: by as f64 + 0.2887 * width,
            top_width: width,
            model: "diamond",
        })
    };

    // Collect bridged row spans for C2/C3/C5 analysis.
    let mut row_spans: Vec<(usize, usize, usize)> = Vec::with_capacity(bh);
    for row in 0..bh {
        segments_bridged(band(row), gap, &mut seg_buf);
        if let Some(&(l, r)) = seg_buf.iter().max_by_key(|(l, r)| r - l + 1) {
            row_spans.push((row, l, r));
        }
    }

    let narrow = (0.30 * bw as f64).max(8.0);
    segments_bridged(band(0), gap, &mut seg_buf);
    let first_row_width = seg_buf
        .iter()
        .map(|&(l, r)| (r - l + 1) as f64)
        .fold(0.0f64, f64::max);
    let corners = seg_buf
        .iter()
        .copied()
        .filter(|&(l, r)| (r - l + 1) as f64 <= narrow);
    let first = corners.clone().next().map(|(l, r)| (l + r) as f64 * 0.5);

    let dx_per_dy = 1.0 / slope.max(1e-6);
    let tolerance = (0.025 * bw as f64).max(3.0);
    let limit = (bh - 1).min((0.6 * bw as f64 * dx_per_dy) as usize + 4);
    let chord_center = |width: f64, half: f64, last: usize| {
        let mut mids = Vec::new();
        let chord_tol = (0.08 * width).max(4.0);
        let offset = width - 2.0 * half * dx_per_dy;
        for &(y, l, r) in &row_spans {
            if y > last {
                break;
            }
            let dy = (y as f64).min(2.0 * half - y as f64);
            let expected = 2.0 * dy * dx_per_dy + offset;
            if l > 1
                && r + 2 < w
                && expected >= 4.0
                && ((r - l + 1) as f64 - expected).abs() <= chord_tol
            {
                mids.push((l + r) as f64 * 0.5);
            }
        }
        if mids.len() < 4 {
            return None;
        }
        median_f64(&mut mids)
    };
    let mut best_fit: Option<(f64, f64, f64)> = None;
    for (l, r) in corners {
        let corner = (l + r) as f64 * 0.5;
        if corner <= 10.0 || corner >= w as f64 - 10.0 {
            if let Some(el) = fit_upper_half_ellipse(&row_spans, w, bw, bh, slope) {
                return Some(FaceCenterResult {
                    x: el.0,
                    y: by as f64 + el.1,
                    top_width: el.2,
                    model: "ellipse",
                });
            }
            return extrapolate_missing_edge_diamond(&row_spans, w, by, bw, bh, slope, piece_pos)
                .or_else(|| fallback(corner));
        }
        // The row range is inclusive and fits in the initialized mask.
        let fit = |x| jumpbot_vision::fit_vertex(mask, w, 0, limit, x, dx_per_dy, tolerance);
        let mut row = fit(corner);
        let mut width = 2.0 * row as f64 * dx_per_dy;
        // A finite top chord can stop the point fit before either lateral vertex.
        // Accept its endpoints only when both edges trace continuously to the full observed width.
        let projected_span = (r - l + 1) as f64 + width;
        if row >= 0 && l < r && projected_span + 2.0 * tolerance < bw as f64 {
            for (i, &(y, left, right)) in row_spans.iter().enumerate() {
                let delta = y as f64 * dx_per_dy;
                if y != i
                    || y > limit
                    || left <= 1
                    || right + 2 >= w
                    || (left as f64 - (l as f64 - delta)).abs() > tolerance
                    || (right as f64 - (r as f64 + delta)).abs() > tolerance
                {
                    break;
                }
                if right - left + 1 == bw {
                    row = y as isize;
                    width = bw as f64;
                    break;
                }
            }
        }
        // A compressed tip on a joined face can be several columns off.
        // Refit both edges from the upper chords and still require the full vertex fit.
        if width < narrow
            && piece_pos.is_some_and(|(_, y)| (by as f64..(by + bh) as f64).contains(&y))
        {
            let half = 0.5 * narrow * slope;
            if let Some(x) = chord_center(narrow, half, half as usize)
                .filter(|&x| x != corner && (x - corner).abs() <= gap as f64)
            {
                row = row.max(fit(x));
                width = 2.0 * row as f64 * dx_per_dy;
            }
        }
        if row >= 0 && width >= 0.30 * bw as f64 && best_fit.is_none_or(|(_, _, best)| width > best)
        {
            best_fit = Some((corner, by as f64 + row as f64, width));
        }
    }

    // Check C2 upper half-ellipse fit when curved/flat-top or merged sidewall indicators hold.
    let ellipse_fit = if first_row_width > 0.25 * bw as f64
        || bh as f64 > 0.65 * bw as f64
        || best_fit.is_none()
    {
        fit_upper_half_ellipse(&row_spans, w, bw, bh, slope)
    } else {
        None
    };

    if let Some((cx_d, cy_d_abs, tw_d)) = best_fit {
        let cy_d_rel = cy_d_abs - by as f64;
        let span_offset = tw_d - 2.0 * cy_d_rel * dx_per_dy;
        if let Some((cx_e, cy_e_rel, tw_e, rms_e)) = ellipse_fit {
            // Compare chord-width RMS of diamond vs ellipse on the active upper arc.
            let mut d_err = 0.0;
            let mut d_cnt = 0usize;
            for &(y, l, r) in &row_spans {
                let yf = y as f64;
                if yf > cy_d_rel {
                    break;
                }
                if l > 1 && r + 2 < w {
                    let hw = (r - l + 1) as f64 * 0.5;
                    let pred = yf * dx_per_dy + 0.5 * span_offset;
                    d_err += (hw - pred).powi(2);
                    d_cnt += 1;
                }
            }
            let rms_d = if d_cnt > 0 {
                (d_err / d_cnt as f64).sqrt()
            } else {
                f64::INFINITY
            };
            if first_row_width > 0.25 * bw as f64 || (rms_d > 2.2 && rms_e + 0.5 < rms_d) {
                return Some(FaceCenterResult {
                    x: cx_e,
                    y: by as f64 + cy_e_rel,
                    top_width: tw_e,
                    model: "ellipse",
                });
            }
        }
        let max_row = (tw_d * slope).round() as usize;
        let final_cx = chord_center(tw_d, cy_d_rel, max_row).unwrap_or(cx_d);
        return Some(FaceCenterResult {
            x: final_cx,
            y: cy_d_abs,
            top_width: tw_d,
            model: "diamond",
        });
    }

    if let Some((cx_e, cy_e_rel, tw_e, _)) = ellipse_fit {
        return Some(FaceCenterResult {
            x: cx_e,
            y: by as f64 + cy_e_rel,
            top_width: tw_e,
            model: "ellipse",
        });
    }

    // C3 missing-edge diamond dual-slope extrapolation & shadowless right-contour fallback.
    if let Some(face) = extrapolate_missing_edge_diamond(&row_spans, w, by, bw, bh, slope, piece_pos) {
        // On a joined silhouette the long edge may belong to the starting platform.
        let origin = piece_pos.is_some_and(|(px, py)| {
            (by as f64..(by + bh) as f64).contains(&py)
                && first.is_some_and(|x| (face.x - px).abs() < (face.x - x).abs())
        });
        if !origin {
            return Some(face);
        }
    }

    let Some(first) = first else {
        let (sum, n) = seg_buf.iter().fold((0.0, 0), |(sum, n), &(l, r)| {
            let count = r - l + 1;
            (sum + (l + r) as f64 * 0.5 * count as f64, n + count)
        });
        if n == 0 {
            return None;
        }
        return fallback(sum / n as f64);
    };

    let (mut width, mut best_row, mut growth) = (0.0, 0, 0);
    let row_limit = bh.min(((0.45 * bh as f64) as usize).max(8));
    for row in 0..row_limit {
        if width > 0.0 && row - growth >= 8 {
            return Some(FaceCenterResult {
                x: first,
                y: (by + best_row) as f64,
                top_width: width,
                model: "diamond",
            });
        }
        segments_bridged(band(row), gap, &mut seg_buf);
        for &(l, r) in seg_buf
            .iter()
            .filter(|&&(l, r)| l as f64 - 2.0 <= first && first <= r as f64 + 2.0)
        {
            let span = (r - l + 1) as f64;
            if ((first - l as f64) - (r as f64 - first)).abs() > (0.045 * span).max(3.0) {
                return (width > 0.0).then_some(FaceCenterResult {
                    x: first,
                    y: (by + best_row) as f64,
                    top_width: width,
                    model: "diamond",
                });
            }
            if span > width {
                if span > width + 1.5 || row - best_row >= 8 {
                    best_row = row;
                }
                growth = row;
                width = span;
            }
        }
    }
    if width <= 0.0 || width < 0.15 * bw as f64 {
        return fallback(first);
    }
    Some(FaceCenterResult {
        x: first,
        y: (by + best_row) as f64,
        top_width: width,
        model: "diamond",
    })
}

fn face_center_on_mask(
    mask: &[u8],
    w: usize,
    by: usize,
    bw: usize,
    bh: usize,
    slope: f64,
) -> Option<(f64, f64, f64)> {
    face_center_on_mask_ext(mask, w, by, bw, bh, slope, None)
        .map(|r| (r.x, r.y, r.top_width))
}

struct FaceMask<'a> {
    parts: &'a crate::regions::BlockRegionsRef<'a>,
    id: usize,
    by: usize,
    mask: &'a mut [u8],
    shadow_stripped: bool,
}

impl Drop for FaceMask<'_> {
    fn drop(&mut self) {
        if self.shadow_stripped {
            self.mask.fill(0);
        } else {
            self.parts.fill_component(self.id, self.by, 0, self.mask);
        }
    }
}

fn face_mask<'a>(
    parts: &'a crate::regions::BlockRegionsRef<'a>,
    id: usize,
    scratch: &'a mut Vec<u8>,
) -> FaceMask<'a> {
    let [_, by, _, bh, _] = parts.stats[id].map(|v| v as usize);
    let n = parts.width * bh;
    if n > scratch.len() {
        crate::resize_plane(scratch, n, 0);
    }
    let mask = &mut scratch[..n];
    parts.fill_component(id, by, 1, mask);
    FaceMask { parts, id, by, mask, shadow_stripped: false }
}

fn face_center_with_spans(
    parts: &crate::regions::BlockRegionsRef<'_>,
    id: usize,
    slope: f64,
    mask: &mut Vec<u8>,
) -> Option<FaceCenterResult> {
    let [_, by, bw, bh, _] = parts.stats[id].map(|v| v as usize);
    let w = parts.width;
    let guard = face_mask(parts, id, mask);
    face_center_on_mask_ext(guard.mask, w, by, bw, bh, slope, None)
}

pub(crate) fn face_center(
    parts: &Regions,
    id: usize,
    stats: [i32; 5],
    slope: f64,
) -> Option<(f64, f64, f64)> {
    let [bx, by, bw, bh, _] = stats.map(|v| v as usize);
    let w = parts.width;
    let mut mask = vec![0u8; w * bh];
    for (row, band) in mask.chunks_exact_mut(w).enumerate() {
        let start = (by + row) * w + bx;
        for (dst, &label) in band[bx..bx + bw]
            .iter_mut()
            .zip(&parts.labels[start..start + bw])
        {
            *dst = u8::from(label == id as i32);
        }
    }
    face_center_on_mask(&mask, w, by, bw, bh, slope)
}

// Half coverage between the game's neutral marker (245) and white (255).
const INK_WHITE_MIDPOINT: u8 = 250;

enum DotInk {
    Bright,
    Neutral,
    OnFace { blend_floor: Option<u8> },
    Pedestal,
}

struct DotQuery {
    cx: f64,
    cy: f64,
    radius: f64,
    ink: DotInk,
}

struct TargetScratch<'a> {
    region: &'a mut RegionScratch,
    face_mask: &'a mut Vec<u8>,
    dot_mask: &'a mut Vec<u8>,
    piece_bits: &'a mut Vec<u64>,
    block_bits: &'a mut Vec<u64>,
}

#[inline]
fn row_bg_bgr_at(frame: &Frame, row_bg: &[u8], y: usize) -> [u8; 3] {
    if row_bg.len() >= (y + 1) * 3 {
        [row_bg[y * 3], row_bg[y * 3 + 1], row_bg[y * 3 + 2]]
    } else if frame.width >= 6 {
        let pixels = frame.bgr.as_chunks::<3>().0;
        let l = pixels[y * frame.width + 2];
        let r = pixels[y * frame.width + frame.width - 3];
        [
            ((u16::from(l[0]) + u16::from(r[0])) / 2) as u8,
            ((u16::from(l[1]) + u16::from(r[1])) / 2) as u8,
            ((u16::from(l[2]) + u16::from(r[2])) / 2) as u8,
        ]
    } else {
        let idx = (y * frame.width) * 3;
        [frame.bgr[idx], frame.bgr[idx + 1], frame.bgr[idx + 2]]
    }
}

#[inline]
fn hsv_sat_255(p: [u8; 3]) -> i32 {
    let v = i32::from(p[0].max(p[1]).max(p[2]));
    let mn = i32::from(p[0].min(p[1]).min(p[2]));
    if v == 0 {
        0
    } else {
        (255 * (v - mn)) / v
    }
}

/// R2 (B1): Explicit white-block classification before white-dot aiming.
pub(crate) fn classify_white_block(
    frame: &Frame,
    chosen: &Block,
    row_bg: &[u8],
    cfg: &Config,
) -> WhiteBlockCheck {
    if !frame.valid() {
        return WhiteBlockCheck::default();
    }
    let [bx_i, by_i, bw_i, bh_i] = chosen.bbox;
    if bw_i <= 0 || bh_i <= 0 {
        return WhiteBlockCheck::default();
    }
    let scale_x = frame.width as f64 / 553.0;
    let slope = cfg.f("axis_slope").max(0.2);
    let width = bw_i as f64;
    let tw = chosen.top_width.min(width);
    let est_ty = chosen.top_y + 0.5 * tw * slope;
    let val_min = cfg.f("block_white_val_min").min(238.0).round() as u8;
    let sat_max = cfg.f("block_white_sat_max").round() as i32;

    let bx = bx_i.max(0) as usize;
    let by = by_i.max(0) as usize;
    let x_end = (bx_i + bw_i).min(frame.width as i32).max(0) as usize;
    let y_end = (by_i + bh_i).min(frame.height as i32).max(0) as usize;
    if x_end <= bx || y_end <= by {
        return WhiteBlockCheck::default();
    }

    let pixels = frame.bgr.as_chunks::<3>().0;
    let mut white_count = 0;
    let mut distances = [0; 256];
    let sample = |p: [u8; 3], bg: [u8; 3], bins: &mut [i32; 256]| {
        let distance = bg_dist(p, bg);
        bins[distance as usize] += 1;
        let v = p[0].max(p[1]).max(p[2]);
        if v < val_min || distance < 12 {
            return 0;
        }
        i32::from(hsv_sat_255(p) <= sat_max)
    };

    if tw >= 20.0 * scale_x {
        let rx = 0.42 * tw;
        let ry = (rx * slope).max(2.0);
        let sx0 = ((chosen.x - rx).floor() as isize).max(bx as isize) as usize;
        let sx1 = ((chosen.x + rx).ceil() as isize + 1).min(x_end as isize) as usize;
        let sy0 = ((est_ty - ry).floor() as isize).max(by as isize) as usize;
        let sy1 = ((est_ty + ry).ceil() as isize + 1).min(y_end as isize) as usize;
        for y in sy0..sy1 {
            let bg = row_bg_bgr_at(frame, row_bg, y);
            let dy_out = (y as f64 - est_ty) / ry;
            let dy_in = (y as f64 - est_ty) / (0.35 * ry);
            let in_outer = |&x: &usize| ((x as f64 - chosen.x) / rx).hypot(dy_out) <= 1.0;
            let in_hole = |x: usize| ((x as f64 - chosen.x) / (0.35 * rx)).hypot(dy_in) < 1.0;
            let mut row = sx0..sx1;
            let Some(left) = row.find(in_outer) else { continue };
            let right = row.rfind(in_outer).unwrap_or(left) + 1;
            let mut a = (chosen.x.ceil() as usize).clamp(left, right);
            let mut b = a;
            while a > left && in_hole(a - 1) {
                a -= 1;
            }
            while b < right && in_hole(b) {
                b += 1;
            }
            for x in (left..a).chain(b..right) {
                white_count += sample(pixels[y * frame.width + x], bg, &mut distances);
            }
        }
    }

    // Degenerate top_width fallback (< 20*scale_x or < 16 valid samples).
    let mut valid_samples: i32 = distances.iter().sum();
    if valid_samples < 16 {
        white_count = 0;
        distances.fill(0);
        let band_h = (0.35 * width).round().max(12.0) as usize;
        let sy0 = by;
        let sy1 = (by + band_h).min(y_end);
        let sx0 = (bx + (0.15 * width) as usize).min(x_end);
        let sx1 = (bx + (0.85 * width) as usize).min(x_end);
        let excl_r = 10.0 * scale_x;
        for y in sy0..sy1 {
            let bg = row_bg_bgr_at(frame, row_bg, y);
            for x in sx0..sx1 {
                if (x as f64 - chosen.x).hypot(y as f64 - est_ty) > excl_r {
                    white_count += sample(pixels[y * frame.width + x], bg, &mut distances);
                }
            }
        }
        valid_samples = distances.iter().sum();
    }

    if valid_samples == 0 {
        return WhiteBlockCheck::default();
    }
    let white_ratio = white_count as f64 / valid_samples as f64;
    let median_bg_dist = median_bin(&distances, valid_samples);
    let is_white_block = valid_samples >= 16 && white_ratio >= 0.55 && median_bg_dist >= 12.0;
    WhiteBlockCheck {
        is_white_block,
        white_ratio,
        median_bg_dist,
    }
}

enum ShadowStripOutcome {
    ShadowOnly,
    Unchanged,
    Stripped {
        bx: usize,
        by: usize,
        bw: usize,
        bh: usize,
        area: usize,
        bottle_shadow: bool,
    },
}

// Resolve a pixel into background attenuation and the remaining color difference.
fn shadow_mix(p: [u8; 3], b: [u8; 3]) -> (f64, f64) {
    let pf = p.map(f64::from);
    let bf = b.map(f64::from);
    let bb = (bf[0] * bf[0] + bf[1] * bf[1] + bf[2] * bf[2]).max(1.0);
    let alpha = (pf[0] * bf[0] + pf[1] * bf[1] + pf[2] * bf[2]) / bb;
    let orth = ((pf[0] - alpha * bf[0]).powi(2)
        + (pf[1] - alpha * bf[1]).powi(2)
        + (pf[2] - alpha * bf[2]).powi(2))
    .sqrt();
    (alpha, orth)
}

fn solid_sidewall(p: [u8; 3], b: [u8; 3]) -> bool {
    if bg_dist(p, b) <= 18 {
        return false;
    }
    let (alpha, orth) = shadow_mix(p, b);
    !(0.58..=0.96).contains(&alpha) || orth > 14.
}

/// R3 (C4): General ground shadow proportional attenuation stripping with bottom-edge
/// downward solid sidewall support probe, gray-background adaptation, and 35% area abort guard.
#[allow(clippy::too_many_arguments)]
fn strip_ground_shadow(
    frame: &Frame,
    row_bg: &[u8],
    mask: &mut [u8],
    bx: usize,
    by: usize,
    bw: usize,
    bh: usize,
    orig_area: usize,
    min_area: f64,
    piece_mask: &[u8],
    piece_bbox: [i32; 4],
) -> ShadowStripOutcome {
    if row_bg.len() < (by + bh) * 3 || bw < 12 || bh < 8 {
        return ShadowStripOutcome::Unchanged;
    }
    let w = frame.width;
    let pixels = frame.bgr.as_chunks::<3>().0;

    // A raised left shadow can itself form the top-left corner. Only scan
    // from the right for an isolated face with an inset apex and a thinner right tip.
    // Resampling can leave just one pixel deciding the extreme column.
    let inset = scaled_topface_gap(w).min(bw / 4);
    let edge_rows = |x: usize| (0..bh).filter(|&y| mask[y * w + x] != 0).count();
    let foot_x = piece_bbox[0] + piece_bbox[2] / 2;
    let from_right = mask[bx] == 0
        && !(bx..bx + bw).contains(&(foot_x as usize))
        && mask[bx + bw / 2..bx + bw].iter().all(|&v| v == 0)
        && edge_rows(bx + bw - 1 - inset) < edge_rows(bx + inset);
    // One connected component spans every column of its bounding box.
    let mut rem_area = orig_area;
    let mut stripped = 0usize;
    let mut core_shadow_cols = 0usize;
    for offset in 0..bw {
        let x = if from_right {
            bx + bw - 1 - offset
        } else {
            bx + offset
        };
        let mut fg_rows = 0usize;
        let mut shadow_rows = 0usize;
        let mut core_shadow_rows = 0usize;
        let mut max_r = 0usize;
        let mut s_bg_sum = 0i32;

        for r in 0..bh {
            if mask[r * w + x] == 0 {
                continue;
            }
            let y = by + r;
            let p = pixels[y * w + x];
            let b = row_bg_bgr_at(frame, row_bg, y);
            let s_bg = hsv_sat_255(b);
            s_bg_sum += s_bg;
            let (alpha, orth) = shadow_mix(p, b);
            let orth_lim = if s_bg <= 18 { 9.0 } else { 14.0 };
            fg_rows += 1;
            max_r = r;
            if (0.62..=0.78).contains(&alpha) && orth <= orth_lim {
                shadow_rows += 1;
                core_shadow_rows += 1;
            } else if (offset < 3 || (from_right && fg_rows == 1))
                && (0.56..=0.95).contains(&alpha)
                && orth <= orth_lim
            {
                shadow_rows += 1;
            }
        }
        let shadow_frac = shadow_rows as f64 / fg_rows as f64;
        let avg_s_bg = s_bg_sum / fg_rows as i32;

        // Bottom-edge multi-column downward solid sidewall support probe.
        // Only count pixels that are genuinely solid non-shadow (dark <0.58, bright >0.96, or colored orth>14),
        // so a shadow's own 1-px anti-aliased boundary (alpha in [0.60, 0.95], low orth) is not misread.
        let y_bot = by + max_r;
        let probe_y0 = y_bot.saturating_sub(3);
        let probe_y1 = (y_bot + 8).min(frame.height - 1);
        let mut solid_support_cols = 0usize;
        for cx in x.saturating_sub(2)..=(x + 2).min(w - 1) {
            let mut col_solid = false;
            for py in probe_y0..=probe_y1 {
                let p = pixels[py * w + cx];
                let b = row_bg_bgr_at(frame, row_bg, py);
                if solid_sidewall(p, b) {
                    col_solid = true;
                    break;
                }
            }
            if col_solid {
                solid_support_cols += 1;
            }
        }

        let is_shadow_col = if avg_s_bg <= 18 {
            shadow_frac >= 0.80 && solid_support_cols <= 1
        } else {
            shadow_frac >= 0.65 && solid_support_cols == 0
        };
        if is_shadow_col {
            rem_area -= fg_rows;
            if core_shadow_rows > 0 {
                core_shadow_cols += 1;
            }
            stripped += 1;
        } else {
            break;
        }
    }

    if stripped == bw && core_shadow_cols + 2 >= bw {
        // A detached left cast shadow ends on a descending diagonal; a flat
        // rectangular patch of the same shade alone cannot establish that.
        let lower_edge = |x: usize| (0..bh).rfind(|&r| mask[r * w + x] != 0);
        if let (Some(left), Some(right)) = (lower_edge(bx + bw / 4), lower_edge(bx + 3 * bw / 4)) {
            if right.saturating_sub(left) > bw / 6 {
                return ShadowStripOutcome::ShadowOnly;
            }
        }
    }
    if stripped == bw || core_shadow_cols == 0 {
        return ShadowStripOutcome::Unchanged;
    }
    let rem_bw = bw - stripped;
    let start = if from_right { bx } else { bx + stripped };
    let end = start + rem_bw;

    // Check for an upright bottle on either side of the cast shadow.
    let max_bottle_bw = 120.0 * (frame.width as f64 / 553.0);
    let bottle_shadow = if piece_mask.len() == frame.width * frame.height
        && bh > rem_bw
        && (rem_bw as f64) <= max_bottle_bw
    {
        let [px, py, pw, ph] = piece_bbox;
        let has_piece_overlap = pw > 0 && ph > 0;
        let skip_x0 = px.saturating_sub(2).max(0) as usize;
        let skip_y0 = py.saturating_sub(2).max(0) as usize;
        let skip_x1 = px.saturating_add(pw).saturating_add(2).max(0) as usize;
        let skip_y1 = py.saturating_add(ph).saturating_add(2).max(0) as usize;
        (1..=3).any(|quarter| {
            let y = by + bh * quarter / 4;
            let row_off = y * frame.width;
            let scan_l = start.saturating_sub(2).max(bx);
            let scan_r = (end + 2).min(bx + bw);
            let in_piece_y = has_piece_overlap && y >= skip_y0 && y <= skip_y1;
            // A single blended edge pixel cannot establish a label.
            let label = |x| !(in_piece_y && x >= skip_x0 && x <= skip_x1)
                && piece_mask[row_off + x] != 0;
            (scan_l + 1..scan_r).any(|x| label(x - 1) && label(x))
        })
    } else {
        false
    };

    // Abort guard: preserve detached cast shadows so bottle/shadow detectors still fire.
    if !bottle_shadow
        && ((rem_area as f64) < 0.35 * orig_area as f64 || (rem_area as f64) < min_area * 0.4)
    {
        return ShadowStripOutcome::Unchanged;
    }

    // Only the vertical bounds can shrink further after cutting whole columns.
    let mut rows = (0..bh).filter(|&r| mask[r * w + start..r * w + end].iter().any(|&p| p != 0));
    let rel_y0 = rows.next().unwrap();
    let n_bh = rows.next_back().unwrap_or(rel_y0) - rel_y0 + 1;
    let cut = if from_right { end..bx + bw } else { bx..start };
    for row in mask.chunks_exact_mut(w).take(bh) {
        row[cut.clone()].fill(0);
    }
    if rel_y0 > 0 {
        mask.copy_within(rel_y0 * w..(rel_y0 + n_bh) * w, 0);
        mask[n_bh * w..bh * w].fill(0);
    }

    ShadowStripOutcome::Stripped {
        bx: start,
        by: by + rel_y0,
        bw: rem_bw,
        bh: n_bh,
        area: rem_area,
        bottle_shadow,
    }
}

fn dot_roi_bounds(frame: &Frame, cx: f64, cy: f64, radius: f64) -> Option<[i32; 4]> {
    if !cx.is_finite() || !cy.is_finite() || !radius.is_finite() || radius <= 0.0 {
        return None;
    }
    let fw = frame.width as f64;
    let fh = frame.height as f64;
    let x0 = (cx - radius).round_ties_even().clamp(0.0, fw) as i32;
    let y0 = (cy - radius).round_ties_even().clamp(0.0, fh) as i32;
    let x1 = ((cx + radius).round_ties_even() + 1.0).clamp(0.0, fw) as i32;
    let y1 = ((cy + radius).round_ties_even() + 1.0).clamp(0.0, fh) as i32;
    let bounds = [x0, y0, x1 - x0, y1 - y0];
    (bounds[2] >= 6 && bounds[3] >= 6).then_some(bounds)
}

fn find_dot_if(
    frame: &Frame,
    query: DotQuery,
    cfg: &Config,
    region_scratch: &mut RegionScratch,
    mask: &mut Vec<u8>,
    accept: impl Fn(f64, f64) -> bool,
) -> Result<Option<(f64, f64, i32)>, String> {
    let Some(bounds) = dot_roi_bounds(frame, query.cx, query.cy, query.radius) else {
        return Ok(None);
    };
    let [x0, y0, bw_roi, bh_roi] = bounds;
    let (w, h) = (bw_roi as usize, bh_roi as usize);
    let min_value = cfg.f("center_dot_val_min").ceil() as i32;
    let max_sat = cfg.f("center_dot_sat_max").floor() as i32;
    let min_dot_area = cfg.f("center_dot_min_area");
    if !matches!(query.ink, DotInk::Bright) && (min_value > 245 || max_sat < 0) {
        return Ok(None);
    }
    mask.clear();
    mask.reserve(w * h);
    let sat_div = &*SAT_DIV;
    let mut fg_count = 0usize;
    for row in y0..y0 + bh_roi {
        let start = (row as usize * frame.width + x0 as usize) * 3;
        for &p in frame.bgr[start..start + w * 3].as_chunks::<3>().0 {
            let high = i32::from(p[0].max(p[1]).max(p[2]));
            let low = i32::from(p[0].min(p[1]).min(p[2]));
            let hit = match query.ink {
                DotInk::Neutral | DotInk::Pedestal | DotInk::OnFace { blend_floor: None } => p == [245; 3],
                // At half coverage the dimmest channel is midway between ink and face.
                DotInk::OnFace { blend_floor: Some(floor) } => {
                    high >= min_value && low <= i32::from(INK_WHITE_MIDPOINT)
                        && 2 * low >= 245 + i32::from(floor)
                }
                DotInk::Bright => {
                    let d = high - low;
                    let sat = (d * sat_div[high as usize] + 2048) >> 12;
                    high >= min_value && sat <= max_sat && d <= 12
                }
            };
            fg_count += usize::from(hit);
            mask.push(u8::from(hit));
        }
    }
    let scale_area = if frame.width >= 200 && frame.height >= 200 {
        (frame.width as f64 / 553.0) * (frame.height as f64 / 1050.0)
    } else {
        1.0
    };
    let min_fg = if min_dot_area > 0.0 {
        (min_dot_area * scale_area).ceil().max(1.0) as usize
    } else {
        1
    };
    if fg_count < min_fg {
        return Ok(None);
    }
    Ok(find_dot_on_mask(
        frame,
        query,
        bounds,
        cfg,
        region_scratch,
        mask,
        &accept,
        |_, _, _, _| {},
    ))
}

#[derive(Clone, Copy)]
struct DotCandidate {
    dot: (f64, f64, i32),
    primary: bool,
    projected_only: bool,
    contrast_margin: f64,
    fill_rate: f64,
    aspect: f64,
}

// The ring is the two-pixel Chebyshev dilation of this component, clipped to its search ROI.
fn visit_dot_ring(
    frame: &Frame,
    bounds: [i32; 4],
    labels: &[i32],
    id: usize,
    [x, y, bw, bh]: [i32; 4],
    mut visit: impl FnMut(i32, i32, [u8; 3]),
) {
    let [x0, y0, width, _] = bounds;
    let w = width as usize;
    let pixels = frame.bgr.as_chunks::<3>().0;
    for yy in (y - 2).max(0)..(y + bh + 2).min(bounds[3]) {
        let label_row = &labels[yy as usize * w..][..w];
        let ry0 = (yy - 2).max(0);
        let ry1 = (yy + 2).min(bounds[3] - 1);
        let frame_row_start = (yy + y0) as usize * frame.width + x0 as usize;
        for xx in (x - 2).max(0)..(x + bw + 2).min(bounds[2]) {
            if label_row[xx as usize] == id as i32 {
                continue;
            }
            let rx0 = (xx - 2).max(0) as usize;
            let rx1 = (xx + 2).min(bounds[2] - 1) as usize;
            if (ry0..=ry1).any(|ry| labels[ry as usize * w..][rx0..=rx1].contains(&(id as i32)))
            {
                let p = pixels[frame_row_start + xx as usize];
                visit(xx + x0, yy + y0, p);
            }
        }
    }
}

// Measure the diagonal between actual end rows. A blended side pixel can
// widen the box by one column without changing either end of the sticker.
fn rectangular_mark(regions: &crate::regions::RegionsRef<'_>, width: usize, id: usize) -> bool {
    let [x, y, w, h, area] = regions.stats[id];
    if area == w * h {
        return true;
    }
    let ends = |row: i32| {
        let start = row as usize * width;
        let mut cols = (x..x + w).filter(|&col| regions.labels[start + col as usize] == id as i32);
        let left = cols.next().unwrap();
        (left, cols.next_back().unwrap_or(left))
    };
    let (tl, tr) = ends(y);
    let (bl, br) = ends(y + h - 1);
    let across = (tr - bl).max(br - tl) + 1;
    // Retain tapered ends and half a pixel of rounding per ellipse edge.
    let span = |d: i32| (f64::from(d - 1) / f64::from(d + 1)).powi(2);
    across + 1 >= w && span(across) + span(h) > 1.
}

fn filled_ellipse(
    labels: &[i32], w: usize, id: i32, [x, y, bw, bh]: [i32; 4], cx: f64, cy: f64,
) -> bool {
    let (rx, ry) = (f64::from(bw) * 0.5, f64::from(bh) * 0.5);
    let matches = |emx: f64, emy: f64| {
        (y..y + bh).all(|yy| {
            let dy_n = (f64::from(yy) - emy) / ry;
            (x..x + bw).all(|xx| {
                let radial = ((f64::from(xx) - emx) / rx).hypot(dy_n);
                let filled = labels[yy as usize * w + xx as usize] == id;
                filled == (radial <= 1.) || (radial - 1.).abs() * ry <= 1.
            })
        })
    };
    let (mx, my) = (f64::from(x) + rx - 0.5, f64::from(y) + ry - 0.5);
    matches(mx, my) || ((cx, cy) != (mx, my) && matches(cx, cy))
}

// Recover the footprint lost when a neutral disc is resampled onto a colored face.
// The two-pixel rim is the same one used below for the contrast measurement.
fn blended_marker(
    frame: &Frame, [x, y, w, h]: [i32; 4], cx: f64, cy: f64,
    level: u8, peak: u8, observed: i32,
) -> Option<(f64, f64, i32, i32)> {
    let (l, t, r, b) = (x - 2, y - 2, x + w + 1, y + h + 1);
    if l < 0 || t < 0 || r >= frame.width as i32 || b >= frame.height as i32 {
        return None;
    }
    let pixels = frame.bgr.as_chunks::<3>().0;
    let at = |x: i32, y: i32| pixels[y as usize * frame.width + x as usize];
    let corners = [at(l, t), at(r, t), at(l, b), at(r, b)];
    let face = std::array::from_fn(|i| {
        let mut values = corners.map(|p| p[i]);
        values.sort_unstable();
        values[1]
    });
    if face.iter().any(|&v| v >= level) {
        return None;
    }
    let base = face.map(|v| level - v);
    let radius = (scaled_topface_gap(frame.width) / 3) as f64;
    let mut mixed_outlier = false;
    let (mut area, mut sx, mut sy, mut xx, mut yy) = (0., 0., 0., 0., 0.);
    for row in t..=b {
        for col in l..=r {
            let p = at(col, row);
            let (u, v) = (f64::from(col) - cx, f64::from(row) - cy);
            // A colored fringe must surround a solid, neutral core.
            if u.abs() <= radius && v.abs() <= radius
                && (p != [p[0]; 3] || p[0].abs_diff(peak) > 1)
            {
                return None;
            }
            if bg_dist(p, face) <= 8 {
                continue;
            }
            let high = p[0].max(p[1]).max(p[2]);
            let low = p[0].min(p[1]).min(p[2]);
            let (shade, error) = shadow_mix(p.map(|v| level.saturating_sub(v)), base);
            if high > peak || error > 2. || shade >= 1. {
                return None;
            }
            // A darker neutral band is ink, not an antialiased edge.
            // Allow at most one rounding outlier with a residual tint.
            if high - low <= 1 && level.saturating_sub(high) > 1 && error > 1. {
                if high == low || mixed_outlier {
                    return None;
                }
                mixed_outlier = true;
            }
            let weight = 1. - shade;
            area += weight;
            sx += weight * u;
            sy += weight * v;
            xx += weight * u * u;
            yy += weight * v * v;
        }
    }
    // Only recover a fringe that actually extends the detected component.
    if area <= f64::from(observed) {
        return None;
    }
    // A filled ellipse spans four standard deviations. Include partially covered end pixels.
    let diameter = |first: f64, second: f64| (4. * (second / area - (first / area).powi(2)).sqrt()).ceil() as i32;
    Some((cx + sx / area, cy + sy / area, diameter(sx, xx), diameter(sy, yy)))
}

#[allow(clippy::too_many_arguments)]
fn eval_bright_dot_candidates(
    frame: &Frame,
    bounds: [i32; 4],
    cfg: &Config,
    region_scratch: &mut RegionScratch,
    mask: &[u8],
    min_dot_area: f64,
    max_dot_area: f64,
    axis_pixel: Option<(i32, i32)>,
    aim: Option<Aim>,
    accept: &impl Fn(f64, f64, bool) -> bool,
    projected_marker: &impl Fn(f64, f64, i32, i32) -> bool,
    diags: Option<&mut Vec<DotCandidateDiagnostics>>,
) -> Vec<DotCandidate> {
    let [x0, y0, bw_roi, bh_roi] = bounds;
    let (w, h) = (bw_roi as usize, bh_roi as usize);
    let regions = Mask::from_pixels(mask, w, h).regions_with(region_scratch);
    let labels = &regions.labels;
    let axis_label = axis_pixel.and_then(|(x, y)| {
        ((x0..x0 + bw_roi).contains(&x) && (y0..y0 + bh_roi).contains(&y))
            .then(|| labels[(y - y0) as usize * w + (x - x0) as usize])
    });
    let bright_delta = cfg.f("center_dot_bright_delta");
    let pixels = frame.bgr.as_chunks::<3>().0;
    let mut out = Vec::new();
    let mut diag_sink = diags;

    for (id, &[x, y, bw, bh, area]) in regions.stats.iter().enumerate().skip(1) {
        let aspect = f64::from(bw) / f64::from(bh.max(1));
        let fill_rate = f64::from(area) / f64::from((bw * bh).max(1));
        if (area as f64) < min_dot_area || (area as f64) > max_dot_area {
            continue;
        }
        let (mut sx, mut sy) = (0i64, 0i64);
        let mut dot_sum = [0i64; 3];
        let mut dot_v_sum = 0i64;
        let (mut min_v, mut max_v, mut level) = (u8::MAX, 0u8, 0u8);
        for yy in y..y + bh {
            let label_row = &labels[yy as usize * w..][..w];
            let frame_row_start = (yy + y0) as usize * frame.width + x0 as usize;
            for xx in x..x + bw {
                if label_row[xx as usize] == id as i32 {
                    sx += xx as i64;
                    sy += yy as i64;
                    let p = pixels[frame_row_start + xx as usize];
                    dot_sum[0] += i64::from(p[0]);
                    dot_sum[1] += i64::from(p[1]);
                    dot_sum[2] += i64::from(p[2]);
                    let v = p[0].max(p[1]).max(p[2]);
                    min_v = min_v.min(v);
                    // Ignore a single brightness spike when estimating ink.
                    level = level.max(v.min(max_v));
                    max_v = max_v.max(v);
                    dot_v_sum += i64::from(v);
                }
            }
        }
        let dx = sx as f64 / f64::from(area) + f64::from(x0);
        let dy = sy as f64 / f64::from(area) + f64::from(y0);
        let bbox = [x + x0, y + y0, bw, bh];

        let mut push_diag = |accepted: bool, dv: f64, min_dc: f64, reason: Option<&'static str>| {
            if let Some(d) = diag_sink.as_deref_mut() {
                d.push(DotCandidateDiagnostics {
                    cx: dx,
                    cy: dy,
                    bbox,
                    area,
                    aspect,
                    fill_rate,
                    outer_ring_dv: dv,
                    outer_ring_min_dc: min_dc,
                    midline_dy: 0.0,
                    accepted,
                    reject_reason: reason,
                });
            }
        };

        if !(1.10..=2.90).contains(&aspect) || fill_rate < 0.48 || rectangular_mark(&regions, w, id) {
            push_diag(false, 0.0, 0.0, Some("shape"));
            continue;
        }
        // Edge pixels pick up the face color. Measure brightness with the same
        // value channel as the mask, so a colored fringe cannot hide white ink.
        let overbright = dot_v_sum > i64::from(area) * i64::from(INK_WHITE_MIDPOINT);
        let neutral = dot_sum == [dot_v_sum; 3];
        let blended = aim.filter(|_| overbright && !neutral && max_v < 255)
            .and_then(|a| blended_marker(frame, bbox, dx, dy, level, max_v, area)
                .filter(|&(x, y, w, h)| points_close((x, y), a.target, 1.) && projected_marker(x, y, w, h)));
        let on_projection = blended.is_some() || projected_marker(dx, dy, bw, bh);
        if overbright && blended.is_none() {
            let lit_marker = on_projection && aim.is_some_and(|aim| {
                if neutral && max_v < 255 && max_v - min_v <= 1 && points_close((dx, dy), aim.target, 1.)
                {
                    return true;
                }
                // Otherwise a ripple must also light the opposite background.
                let mirror = (2.0 * aim.piece.0 - dx).round() as usize;
                let y = dy.round() as usize;
                if mirror == 0 || mirror >= frame.width - 1 || y == 0 || y >= frame.height - 1 {
                    return false;
                }
                let core = pixels[y * frame.width + dx.round() as usize];
                core == [core[0]; 3] && core[0] < 255
                    && dot_v_sum <= i64::from(area) * i64::from(core[0])
                    && (y - 1..=y + 1).all(|row| {
                        let bg = row_bg_bgr_at(frame, &[], row);
                        let left = row * frame.width + mirror - 1;
                        pixels[left..left + 3].iter().all(|arc| {
                            (0..3).all(|c| {
                                let span = u16::from(255 - bg[c]);
                                let remaining = u16::from(255 - arc[c]);
                                remaining < span
                                    && ((255 - 245) * remaining + span / 2) / span == u16::from(255 - core[0])
                            })
                        })
                    })
            });
            if !lit_marker {
                push_diag(false, 0.0, 0.0, Some("white_print"));
                continue;
            }
        }
        let primary = accept(dx, dy, false);
        let regular = primary || (axis_label == Some(id as i32) && accept(dx, dy, true));
        if !regular && !on_projection {
            push_diag(false, 0.0, 0.0, Some("bounds_or_midline"));
            continue;
        }

        // B3: 4-neighbor outer-ring contrast verification (2-px Chebyshev dilation ring)
        let rx_q = 0.45 * f64::from(bw);
        let ry_q = 0.45 * f64::from(bh);
        let (mut q_left, mut q_right, mut q_top, mut q_bot) = (0usize, 0usize, 0usize, 0usize);
        let mut ring_sum = [0i64; 3];
        let mut ring_v_sum = 0f64;
        let mut ring_v_sq = 0f64;
        let mut ring_count = 0usize;

        visit_dot_ring(frame, bounds, labels, id, [x, y, bw, bh], |fx, fy, p| {
            let v = f64::from(p[0].max(p[1]).max(p[2]));
            ring_sum[0] += i64::from(p[0]);
            ring_sum[1] += i64::from(p[1]);
            ring_sum[2] += i64::from(p[2]);
            ring_v_sum += v;
            ring_v_sq += v * v;
            ring_count += 1;
            let fx = f64::from(fx);
            if fx < dx - rx_q {
                q_left += 1;
            }
            if fx > dx + rx_q {
                q_right += 1;
            }
            let fy = f64::from(fy);
            if fy < dy - ry_q {
                q_top += 1;
            }
            if fy > dy + ry_q {
                q_bot += 1;
            }
        });

        if ring_count < 8 || q_left < 2 || q_right < 2 || q_top < 2 || q_bot < 2 {
            push_diag(false, 0.0, 0.0, Some("ring_quadrant"));
            continue;
        }
        let rc = ring_count as f64;
        let area_f = f64::from(area);
        let mean_v_dot = dot_v_sum as f64 / area_f;
        let mean_v_ring = ring_v_sum / rc;
        let ring_var = (ring_v_sq / rc - mean_v_ring * mean_v_ring).max(0.0);
        let ring_std = ring_var.sqrt();
        let dv = mean_v_dot - mean_v_ring;
        let channel_delta = (0..3).map(|c| dot_sum[c] as f64 / area_f - ring_sum[c] as f64 / rc);
        let min_dc = channel_delta.clone().fold(f64::INFINITY, f64::min);

        // A saturated face can match the white dot in its brightest channel.
        if dv < bright_delta && !(on_projection && channel_delta.sum::<f64>() >= 3.0 * bright_delta) {
            push_diag(false, dv, min_dc, Some("low_contrast"));
            continue;
        }
        if ring_std >= 12.0 && min_dc < 16.0 {
            push_diag(false, dv, min_dc, Some("patterned_channel_contrast"));
            continue;
        }

        let projected_only = overbright || !regular || dv < bright_delta;
        if projected_only && !filled_ellipse(
            labels, w, id as i32, [x, y, bw, bh], sx as f64 / area_f, sy as f64 / area_f,
        ) {
            push_diag(false, dv, min_dc, Some("shape"));
            continue;
        }
        push_diag(true, dv, min_dc, None);
        // A hollow marker's peak sits on its rim. Keep the original center
        // for the surface check instead of refining away from the hole.
        let center = (dy.round() as i32 - y0) as usize * w + (dx.round() as i32 - x0) as usize;
        let (x, y) = blended.map_or((dx, dy), |(x, y, _, _)| (x, y));
        out.push(DotCandidate {
            dot: (x, y, area),
            primary: primary && !projected_only && labels[center] == id as i32,
            projected_only,
            contrast_margin: dv - bright_delta,
            fill_rate,
            aspect,
        });
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn find_dot_on_mask(
    frame: &Frame,
    query: DotQuery,
    bounds: [i32; 4],
    cfg: &Config,
    region_scratch: &mut RegionScratch,
    mask: &[u8],
    accept: &impl Fn(f64, f64) -> bool,
    on_painted: impl FnOnce((f64, f64, i32), [i32; 4], usize, &[i32]),
) -> Option<(f64, f64, i32)> {
    let DotQuery {
        cx,
        cy,
        radius,
        ink,
    } = query;
    let [x0, y0, bw_roi, bh_roi] = bounds;
    let (w, h) = (bw_roi as usize, bh_roi as usize);
    let scale_area = if frame.width >= 200 && frame.height >= 200 {
        (frame.width as f64 / 553.0) * (frame.height as f64 / 1050.0)
    } else {
        1.0
    };
    let min_dot_area = (cfg.f("center_dot_min_area") * scale_area).max(1.0);
    let max_dot_area = (cfg.f("center_dot_max_area") * scale_area).max(min_dot_area);

    if matches!(ink, DotInk::Bright) {
        let cands = eval_bright_dot_candidates(
            frame,
            bounds,
            cfg,
            region_scratch,
            mask,
            min_dot_area,
            max_dot_area,
            None,
            None,
            &|x, y, _| accept(x, y),
            &|_, _, _, _| false,
            None,
        );
        return cands
            .into_iter()
            .filter(|c| (c.dot.0 - cx).hypot(c.dot.1 - cy) <= radius)
            .min_by(|a, b| {
                let da = (a.dot.0 - cx).hypot(a.dot.1 - cy);
                let db = (b.dot.0 - cx).hypot(b.dot.1 - cy);
                da.total_cmp(&db)
            })
            .map(|c| c.dot);
    }

    let regions = Mask::from_pixels(mask, w, h).regions_with(region_scratch);
    let labels = &regions.labels;
    let mut nearest = None;
    for (id, &[x, y, bw, bh, area]) in regions.stats.iter().enumerate().skip(1) {
        if (area as f64) < min_dot_area || area as f64 > max_dot_area {
            continue;
        }
        let (rx, ry) = (f64::from(bw) / 2., f64::from(bh) / 2.);
        let slope = cfg.f("axis_slope");
        let scale = frame.width as f64 / 553.;
        if !matches!(ink, DotInk::Neutral) && !marker_size(rx, ry, scale, slope) {
            // A one-level contrast can round a fractional edge into the core on
            // resampling. Only discount an incomplete, unpaired tangent column.
            let nominal = 9. * scale;
            if !matches!(ink, DotInk::Pedestal) || rx <= nominal + 1.
                || !marker_size(rx - 1., ry, scale, slope) || !marker_size(nominal, ry, scale, slope)
            {
                continue;
            }
            let (l, r) = (x, x + bw - 1);
            let hit = |u: i32, v: i32| labels[v as usize * w + u as usize] == id as i32;
            let height = |u| (y..y + bh).filter(|&v| hit(u, v)).count();
            let (a, b) = (height(l), height(r));
            let edge = if a < b { l } else { r };
            if a == b || (y + 1..y + bh - 1).any(|v| (v - 1..=v + 1).all(|j| hit(edge, j))) {
                continue;
            }
            // A second half-pixel needs a lone spur and both end rows filled
            // across half the corrected diameter, balanced to a raster pixel.
            if !marker_size(rx - 0.5, ry, scale, slope) {
                let chord = |v| (l..=r).filter(|&u| hit(u, v)).count();
                let (top, bottom) = (chord(y), chord(y + bh - 1));
                if a.min(b) != 1 || height(if a < b { l + 1 } else { r - 1 }) >= a.max(b)
                    || (top.min(bottom) as f64) < rx - 1. || top.abs_diff(bottom) > 1
                {
                    continue;
                }
            }
            let pixels = frame.bgr.as_chunks::<3>().0;
            if !(y..y + bh).all(|yy| {
                let row = (y0 + yy) as usize * frame.width + x0 as usize;
                pixels[row + l as usize..=row + r as usize].iter().all(|&p| bg_dist(p, [245; 3]) <= 1)
            }) {
                continue;
            }
        }
        let (mx, my) = (f64::from(x) + rx - 0.5, f64::from(y) + ry - 0.5);
        let (mut sx_acc, mut sy_acc) = (0_i64, 0_i64);
        for yy in y..y + bh {
            for xx in x..x + bw {
                if labels[yy as usize * w + xx as usize] == id as i32 {
                    sx_acc += i64::from(xx);
                    sy_acc += i64::from(yy);
                }
            }
        }
        let dx = sx_acc as f64 / f64::from(area) + f64::from(x0);
        let dy = sy_acc as f64 / f64::from(area) + f64::from(y0);
        // A projected disc must be complete, near the face estimate, and filled
        // like an ellipse. Allow one raster pixel at the antialiased boundary.
        if rectangular_mark(&regions, w, id)
            || x == 0
            || y == 0
            || x + bw == bounds[2]
            || y + bh == bounds[3]
            || (dx - cx).hypot(dy - cy) > radius.min(f64::from(bw))
            || !accept(dx, dy)
        {
            continue;
        }
        if (ry - rx * slope).abs() > 1. {
            // Resizing can erode both ends of the exact-245 core vertically.
            let pad = 4;
            let (left, right, top, bottom) = (x - pad, x + bw + pad, y - pad, y + bh + pad);
            if ry >= rx * slope
                || left < 0
                || top < 0
                || right > bounds[2]
                || bottom > bounds[3]
            {
                continue;
            }
            let pixels = frame.bgr.as_chunks::<3>().0;
            let pixel = |xx: i32, yy: i32| {
                pixels[(y0 + yy) as usize * frame.width + (x0 + xx) as usize]
            };
            if ![top, bottom - 1]
                .into_iter()
                .all(|yy| pixel(left, yy) == [255; 3] && pixel(right - 1, yy) == [255; 3])
            {
                continue;
            }
            let diameter = (left..right)
                .filter(|&xx| pixel(xx, my.round() as i32).into_iter().all(|v| v <= INK_WHITE_MIDPOINT))
                .count() as f64;
            let outer_ry = diameter * 0.5 * slope;
            if diameter <= f64::from(bw) || outer_ry >= ry + f64::from(pad) - 0.5 {
                continue;
            }
            // The same measured center must explain the entire contour, within
            // half a raster row. A straight cut or a bright fringe alone cannot.
            let matches = (top..bottom).all(|yy| {
                (left..right).all(|xx| {
                    let [b, g, r] = pixel(xx, yy);
                    let (lo, hi) = (b.min(g).min(r), b.max(g).max(r));
                    let distance = ((f64::from(xx) - mx) * slope).hypot(f64::from(yy) - my);
                    lo >= 245
                        && hi - lo <= 1
                        && ((hi <= INK_WHITE_MIDPOINT) == (distance <= outer_ry)
                            || (distance - outer_ry).abs() <= 0.5)
                })
            });
            if !matches {
                continue;
            }
        }
        if filled_ellipse(
            labels, w, id as i32, [x, y, bw, bh], sx_acc as f64 / f64::from(area), sy_acc as f64 / f64::from(area),
        ) {
            if nearest.is_some() {
                return None;
            }
            nearest = Some(((dx, dy, area), id));
        }
    }
    let (dot, id) = nearest?;
    let [x, y, bw, bh, _] = regions.stats[id];
    on_painted(dot, [x, y, bw, bh], id, labels);
    Some(dot)
}

/// R2 (B6): Multi-scale photometric bandwidth + elliptical kernel/ring soft-argmax subpixel refinement.
pub(crate) fn refine_dot_soft_argmax(
    frame: &Frame,
    cx0: f64,
    cy0: f64,
    slope: f64,
    scale_x: f64,
    accept: &impl Fn(f64, f64) -> bool,
) -> (f64, f64) {
    if !frame.valid() || !cx0.is_finite() || !cy0.is_finite() {
        return (cx0, cy0);
    }
    let slope = slope.max(0.2);
    let rx_list = [5.0 * scale_x, 7.0 * scale_x, 9.0 * scale_x];
    let max_outer = (2.0 * rx_list[2]).ceil() as isize;
    let gx_half = 12isize;
    let gy_half = 8isize;
    let cx_i = cx0.round() as isize;
    let cy_i = cy0.round() as isize;

    let px_min = cx_i - gx_half - max_outer;
    let px_max = cx_i + gx_half + max_outer;
    let py_min = cy_i - gy_half - (max_outer as f64 * slope).ceil() as isize - 1;
    let py_max = cy_i + gy_half + (max_outer as f64 * slope).ceil() as isize + 1;
    if px_min < 0
        || py_min < 0
        || (px_max as usize) >= frame.width
        || (py_max as usize) >= frame.height
    {
        return (cx0, cy0);
    }

    let pixels = frame.bgr.as_chunks::<3>().0;
    let gw = (2 * gx_half + 1) as usize;
    let gh = (2 * gy_half + 1) as usize;
    let mut resp = vec![f64::NEG_INFINITY; gw * gh];
    // Each grid position uses the same three ellipses. Compute their exact
    // inclusive/exclusive chords once, and sum each chord from row prefixes.
    let stride = (px_max - px_min + 2) as usize;
    let mut prefix = Vec::with_capacity(stride * (py_max - py_min + 1) as usize);
    for y in py_min..=py_max {
        let start = y as usize * frame.width + px_min as usize;
        let mut sum = 0u64;
        prefix.push(sum);
        for &[b, g, r] in &pixels[start..start + stride - 1] {
            sum += u64::from(b.max(g).max(r));
            prefix.push(sum);
        }
    }
    let kernels = rx_list.map(|rx| {
        let dy_lim = (2.0 * rx * slope).ceil() as isize;
        let mut chords = Vec::with_capacity((2 * dy_lim + 1) as usize);
        let (mut inside, mut ring) = (0, 0);
        for oy in -dy_lim..=dy_lim {
            let row = (cy_i - gy_half + oy - py_min) as usize * stride + max_outer as usize;
            let dy = oy as f64 / slope;
            let (mut inner, mut skip, mut outer) = (0, 0, 0);
            for dx in 0..=(2.0 * rx).ceil() as usize {
                let r = (dx as f64).hypot(dy);
                inner += usize::from(r <= rx);
                skip += usize::from(r < 1.3 * rx);
                outer += usize::from(r <= 2.0 * rx);
            }
            let width = |n: usize| (2 * n).saturating_sub(1);
            inside += width(inner);
            ring += width(outer) - width(skip);
            chords.push((row, inner, skip, outer));
        }
        (rx, chords, inside, ring)
    });
    let (mut p1_idx, mut p1_val, mut rx_best) = (None, f64::NEG_INFINITY, rx_list[0]);

    for gy in 0..gh {
        let py = cy_i - gy_half + gy as isize;
        for gx in 0..gw {
            let px = cx_i - gx_half + gx as isize;
            let p = pixels[py as usize * frame.width + px as usize];
            let v = i32::from(p[0].max(p[1]).max(p[2]));
            let mn = i32::from(p[0].min(p[1]).min(p[2]));
            let s = if v == 0 { 0 } else { (255 * (v - mn)) / v };
            if s > 20 || (v - mn) > 14 {
                continue;
            }
            let idx = gy * gw + gx;
            for &(rx, ref chords, inside, ring) in &kernels {
                if ring == 0 {
                    continue;
                }
                let (mut in_sum, mut out_sum) = (0u64, 0u64);
                for &(row, inner, skip, outer) in chords {
                    let c = row + gy * stride + gx;
                    let sum = |n: usize| if n == 0 { 0 } else { prefix[c + n] - prefix[c + 1 - n] };
                    in_sum += sum(inner);
                    out_sum += sum(outer) - sum(skip);
                }
                let score = in_sum as f64 / inside as f64 - out_sum as f64 / ring as f64;
                resp[idx] = resp[idx].max(score);
                if score > p1_val {
                    p1_idx = Some(idx);
                    p1_val = score;
                    rx_best = rx;
                }
            }
        }
    }
    let Some(i1) = p1_idx else {
        return (cx0, cy0);
    };
    if p1_val < 10.0 {
        return (cx0, cy0);
    }
    let gx1 = (i1 % gw) as isize - gx_half;
    let gy1 = (i1 / gw) as isize - gy_half;

    // Secondary peak outside 1.5 * rx_best.
    let mut p2_val = None::<f64>;
    for (i, &r) in resp.iter().enumerate() {
        if !r.is_finite() {
            continue;
        }
        let gx = (i % gw) as isize - gx_half;
        let gy = (i / gw) as isize - gy_half;
        if ((gx - gx1) as f64).hypot((gy - gy1) as f64) > 1.5 * rx_best {
            p2_val = Some(p2_val.map_or(r, |cur| cur.max(r)));
        }
    }
    if let Some(r2) = p2_val {
        if (p1_val - r2) / p1_val < 0.15 {
            return (cx0, cy0);
        }
    }

    // Soft-argmax over pixels within r <= 3.0 of P1 with R(q) >= 0.5 * R(P1).
    let mut w_sum = 0.0;
    let mut x_sum = 0.0;
    let mut y_sum = 0.0;
    for gy in 0..gh {
        let dy = (gy as isize - gy_half - gy1) as f64;
        if dy.abs() > 3.0 {
            continue;
        }
        for gx in 0..gw {
            let dx = (gx as isize - gx_half - gx1) as f64;
            if dx.hypot(dy) > 3.0 {
                continue;
            }
            let r = resp[gy * gw + gx];
            if r.is_finite() && r >= 0.5 * p1_val {
                let wq = (0.35 * (r - p1_val)).exp();
                w_sum += wq;
                x_sum += wq * (cx_i + gx as isize - gx_half) as f64;
                y_sum += wq * (cy_i + gy as isize - gy_half) as f64;
            }
        }
    }
    if w_sum <= 0.0 {
        return (cx0, cy0);
    }
    let x_ref = x_sum / w_sum;
    let y_ref = y_sum / w_sum;
    if (x_ref - cx0).hypot(y_ref - cy0) / scale_x.max(1e-6) <= 15.0 && accept(x_ref, y_ref) {
        (x_ref, y_ref)
    } else {
        (cx0, cy0)
    }
}

#[allow(clippy::too_many_arguments)]
fn find_target_dot(
    frame: &Frame,
    chosen: &Block,
    aim: Aim,
    radius: f64,
    min_dot_area: f64,
    max_dot_area: f64,
    ty_est: f64,
    cfg: &Config,
    region_scratch: &mut RegionScratch,
    mask: &mut Vec<u8>,
    axis_pixel: Option<(i32, i32)>,
    accepts_position: Option<&dyn Fn(f64, f64, bool) -> bool>,
    projected_marker: &impl Fn(f64, f64, i32, i32) -> bool,
    diags: &mut Vec<DotCandidateDiagnostics>,
) -> Option<(f64, f64, i32)> {
    let regular = |x, y, on_axis| accepts_position.is_some_and(|test| test(x, y, on_axis));
    let accept = &|x, y| regular(x, y, false);
    let bounds = dot_roi_bounds(frame, chosen.x, chosen.y, radius)?;
    let [x0, y0, bw_roi, bh_roi] = bounds;
    let (w, h) = (bw_roi as usize, bh_roi as usize);
    let min_value = cfg.f("center_dot_val_min").ceil() as i32;
    let max_sat = cfg.f("center_dot_sat_max").floor() as i32;
    let min_fg = min_dot_area.ceil().max(1.0) as usize;
    let check_painted = accepts_position.is_some() && min_value <= 245 && max_sat >= 0;
    let slope = cfg.f("axis_slope").max(0.2);
    let scale_x = frame.width as f64 / 553.0;

    mask.clear();
    mask.reserve(w * h);
    let sat_div = &*SAT_DIV;
    let (mut bright_fg, mut painted_fg) = (0usize, 0usize);
    for row in y0..y0 + bh_roi {
        let start = (row as usize * frame.width + x0 as usize) * 3;
        for pixel in frame.bgr[start..start + w * 3].as_chunks::<3>().0 {
            let v = i32::from(pixel[0].max(pixel[1]).max(pixel[2]));
            let mn = i32::from(pixel[0].min(pixel[1]).min(pixel[2]));
            let d = v - mn;
            let hit =
                v >= min_value && ((d * sat_div[v as usize] + 2048) >> 12) <= max_sat && d <= 12;
            bright_fg += usize::from(hit);
            if check_painted && v == 245 && d == 0 {
                painted_fg += 1;
            }
            mask.push(u8::from(hit));
        }
    }

    if check_painted && painted_fg >= min_fg {
        let mut painted_mask = Vec::with_capacity(w * h);
        for row in y0..y0 + bh_roi {
            let start = (row as usize * frame.width + x0 as usize) * 3;
            for pixel in frame.bgr[start..start + w * 3].as_chunks::<3>().0 {
                painted_mask.push(u8::from(*pixel == [245; 3]));
            }
        }
        let painted_q = DotQuery {
            cx: chosen.x,
            cy: chosen.y,
            radius,
            ink: DotInk::Neutral,
        };
        if let Some(dot) = find_dot_on_mask(
            frame,
            painted_q,
            bounds,
            cfg,
            region_scratch,
            &painted_mask,
            accept,
            |dot, bbox, id, labels| {
                // The ink decision is already final. Measure its ring for the report only.
                let mut count = 0usize;
                let mut sum_v = 0i64;
                let mut sum = [0i64; 3];
                visit_dot_ring(frame, bounds, labels, id, bbox, |_, _, p| {
                    count += 1;
                    sum_v += i64::from(p[0].max(p[1]).max(p[2]));
                    for c in 0..3 {
                        sum[c] += i64::from(p[c]);
                    }
                });
                // Accepted ink lies strictly inside the search ROI, so the ring is nonempty.
                let contrast = |sum: i64| 245.0 - sum as f64 / count as f64;
                let [x, y, bw, bh] = bbox;
                diags.push(DotCandidateDiagnostics {
                    cx: dot.0,
                    cy: dot.1,
                    bbox: [x0 + x, y0 + y, bw, bh],
                    area: dot.2,
                    aspect: f64::from(bw) / f64::from(bh),
                    fill_rate: f64::from(dot.2) / (f64::from(bw) * f64::from(bh)),
                    outer_ring_dv: contrast(sum_v),
                    outer_ring_min_dc: contrast(*sum.iter().max().unwrap()),
                    midline_dy: dot.1 - ty_est,
                    accepted: true,
                    reject_reason: None,
                });
            },
        ) {
            return Some(dot);
        }
    }

    if bright_fg < min_fg {
        return None;
    }

    let cands = eval_bright_dot_candidates(
        frame,
        bounds,
        cfg,
        region_scratch,
        mask,
        min_dot_area,
        max_dot_area,
        axis_pixel,
        Some(aim),
        &regular,
        projected_marker,
        Some(diags),
    );
    for d in diags.iter_mut() {
        d.midline_dy = d.cy - ty_est;
    }

    // B5: 30-degree perspective-axis multi-candidate selection.
    let in_range = cands.iter().filter(|c| (c.dot.0 - chosen.x).hypot(c.dot.1 - chosen.y) <= radius);
    let best = in_range.clone().filter(|c| !c.projected_only)
        .max_by(|a, b| {
            let score = |c: &DotCandidate| {
                let cross_to_piece_axis =
                    axis_components(c.dot.0 - aim.piece.0, c.dot.1 - aim.piece.1, slope).2;
                c.contrast_margin + 8.0 * c.fill_rate
                    - 4.0 * (c.aspect - 1.0 / slope).abs()
                    - 0.6 * cross_to_piece_axis
                    - 0.25 * (c.dot.1 - ty_est).abs()
            };
            a.primary.cmp(&b.primary).then_with(|| score(a).total_cmp(&score(b)))
        })
        .or_else(|| {
            // No regular dot qualified. Two projected discs are ambiguous.
            let mut projected = in_range;
            let only = projected.next()?;
            projected.next().is_none().then_some(only)
        })?;

    // B6: Multi-scale photometric bandwidth + elliptical ring soft-argmax refinement.
    let (rx, ry) = if best.primary {
        refine_dot_soft_argmax(frame, best.dot.0, best.dot.1, slope, scale_x, accept)
    } else {
        (best.dot.0, best.dot.1)
    };
    Some((rx, ry, best.dot.2))
}

/// A bright fragment is not a displacement reference. Only accept a unique
/// filled marker in the original ink, using the same shape check as takeoff.
pub(crate) fn landing_marker(frame: &Frame, p: &Piece, cfg: &Config) -> Option<(f64, f64)> {
    let query = DotQuery {
        cx: p.x,
        cy: p.y,
        radius: cfg.f("center_dot_landing_radius_px"),
        ink: DotInk::Neutral,
    };
    let (x, y, _) = find_dot_if(
        frame, query, cfg, &mut RegionScratch::default(), &mut Vec::new(),
        |_, y| y > cfg.f("top_bar_ratio") * frame.height as f64,
    ).ok()??;
    Some((x, y))
}

pub fn find_dot_near(
    frame: &Frame,
    x: f64,
    y: f64,
    radius: f64,
    cfg: &Config,
) -> Result<Option<(f64, f64, i32)>, String> {
    check_frame(frame)?;
    find_dot_if(
        frame,
        DotQuery {
            cx: x,
            cy: y,
            radius,
            ink: DotInk::Bright,
        },
        cfg,
        &mut RegionScratch::default(),
        &mut Vec::new(),
        |_, _| true,
    )
}

struct TargetCandidate {
    block: Block,
    marker_chord: Option<(usize, usize)>,
    strict: bool,
    small: bool,
    degenerate: bool,
    tip_isolated: bool,
    along: f64,
    cross_ratio: f64,
    model: &'static str,
    shadow_stripped: bool,
    bottle_shadow: bool,
    joined_body: Option<(f64, f64)>,
}

// A shadow can locate the bottle but supplies no pixels on its landing surface.
fn visible_bottle_lid(
    frame: &Frame, bg: &[u8], b: &Block, slope: f64, dot: Option<(f64, f64, i32)>,
    scratch: &mut TargetScratch<'_>,
) -> Option<(f64, f64)> {
    let expected_y = b.top_y + 0.5 * b.top_width * slope;
    let [left, top, w, h] = dot_roi_bounds(frame, b.x, expected_y, 0.8 * b.top_width)?;
    let ink = dot.map(|(x, y, area)| {
        let radius = (f64::from(area) / (std::f64::consts::PI * slope)).sqrt() + 3.;
        (x, y, radius)
    });
    let pixels = frame.bgr.as_chunks::<3>().0;
    let mask = &mut *scratch.dot_mask;
    mask.clear();
    for y in top..top + h {
        for x in left..left + w {
            let pixel = |row: i32| pixels[row as usize * frame.width + x as usize];
            let p = pixel(y);
            let light = *p.iter().min().unwrap();
            let lid = light >= 253 || (light >= 245 && p.iter().all(|&v| v - light <= 2)
                && ink.is_some_and(|(cx, cy, radius)| {
                    let dy = f64::from(y) - cy;
                    let inside = |row: f64| (f64::from(x) - cx).hypot(row / slope) <= radius;
                    // A resampled row can straddle the disc. Count its inner half
                    // only between the grey core and an intact white lid.
                    let step = if dy > 0. { 1 } else { -1 };
                    inside(dy) || (light > INK_WHITE_MIDPOINT && inside(dy.abs() - 0.5)
                        && y > top && y + 1 < top + h
                        && pixel(y - step).iter().all(|v| (245..=INK_WHITE_MIDPOINT).contains(v))
                        && pixel(y + step).iter().all(|&v| v >= 253))
                }));
            mask.push(u8::from(lid));
        }
    }
    let regions = Mask::from_pixels(mask, w as usize, h as usize).regions_with(scratch.region);
    for (id, &[x, y, bw, bh, area]) in regions.stats.iter().enumerate().skip(1) {
        let width = f64::from(bw);
        let cx = f64::from(x) + (width - 1.) * 0.5;
        let cy = f64::from(y) + f64::from(bh - 1) * 0.5;
        let center = (f64::from(left) + cx, f64::from(top) + cy);
        if x == 0 || y == 0 || x + bw >= w || y + bh >= h
            || (width - b.top_width).abs() > 0.16 * width + 1.
            || !points_close(center, (b.x, expected_y), 0.10 * width)
        {
            continue;
        }
        let (mx, my, aspect_error) = if dot.is_none() {
            // A resampled rim can lose a whole row. Measure the solid lid's
            // centroid and diameters (four standard deviations) over the same pixels.
            let (mut sx, mut sy, mut xx, mut yy) = (0., 0., 0., 0.);
            for row in y..y + bh {
                for col in x..x + bw {
                    if regions.labels[(row * w + col) as usize] == id as i32 {
                        let (u, v) = (f64::from(col) - cx, f64::from(row) - cy);
                        sx += u;
                        sy += v;
                        xx += u * u;
                        yy += v * v;
                    }
                }
            }
            let n = f64::from(area);
            let diameter = |s: f64, q: f64| 4. * (q / n - (s / n).powi(2)).sqrt();
            (cx + sx / n, cy + sy / n, diameter(sy, yy) - slope * diameter(sx, xx))
        } else {
            (cx, cy, f64::from(bh) - slope * width)
        };
        if aspect_error.abs() <= 2.
            && filled_ellipse(regions.labels, w as usize, id as i32, [x, y, bw, bh], mx, my)
            && crate::special_blocks::supports_bottle_lid(frame, bg, center, width)
        {
            return Some(center);
        }
    }
    None
}

// A horizontal break wider than the first chord of an intact ellipse
// exposes the wall or cuts through the landing surface. Keep solid, unclipped flat tops.
fn has_cut_face(frame: &Frame, mask: &[u8], row_bg: &[u8], block: &Block, slope: f64, partial: bool) -> bool {
    let [left, top, width, height] = block.bbox.map(|v| v as usize);
    let right = left + width;
    let depth = (2. * frame.height as f64 / 1050.).round().max(1.) as usize;
    let max_chord = 2. * (width as f64 * (depth + 1) as f64 / slope).sqrt();
    let step = scaled_topface_gap(frame.width);
    let pixels = frame.bgr.as_chunks::<3>().0;
    // A notch below the equator of a diamond can expose its intact lower half.
    // Only scan rows with room for a projected half-face underneath.
    // Only a confirmed return slope measures the missing part of the width.
    let span = if partial { block.top_width } else { block.top_width.min(width as f64) };
    let half_face = (0.5 * span * slope).floor() as usize;
    let end = height.saturating_sub(half_face).min((width as f64 * slope).ceil() as usize);
    for y in top.max(depth)..top + end {
        let row = y * frame.width;
        let above = row - depth * frame.width;
        let sky = row_bg_bgr_at(frame, row_bg, y - depth);
        let mut start = left;
        for x in (left..right).step_by(step) {
            // The mask alone also breaks on highlights and low-contrast artwork.
            if mask[above + x] != 0 || mask[row + x] == 0
                || bg_dist(pixels[above + x], sky) > 8
                || bg_dist(pixels[above + x], pixels[row + x]) <= 8
            {
                start = x + step;
            } else if (x - start) as f64 > max_chord
                && (y > top + depth
                    || left == 0
                    || right == frame.width
                    || bg_dist(pixels[row + x], pixels[row + start]) > 8)
            {
                return true;
            }
        }
    }
    false
}

fn marker_size(rx: f64, ry: f64, scale_x: f64, slope: f64) -> bool {
    (rx - 9.0 * scale_x).abs() <= 1.0 && (ry - rx * slope).abs() <= 1.0
}

// A provisional box can exclude the marker. Recheck only the fitted disc,
// with or without its label. Keep the fit unless one complete marker agrees.
fn align_record_marker(
    frame: &Frame,
    piece: &Piece,
    face: &mut Block,
    cfg: &Config,
    scratch: &mut TargetScratch<'_>,
    diag: &mut TargetDiagnostics,
) {
    let scale = frame.width as f64 / 553.0;
    let area = scale * frame.height as f64 / 1050.0;
    let slope = cfg.f("axis_slope");
    let tolerance = cfg.f("target_consistency_px");
    let radius = (cfg.f("center_dot_max_offset_px").min(18.0) * scale).min(face.top_width * 0.5);
    let marker = |x: f64, y: f64, w: i32, h: i32| {
        let rx = f64::from(w) * 0.5;
        let ry = f64::from(h) * 0.5;
        if !marker_size(rx, ry, scale, slope)
            || (x - face.x).hypot(y - face.y) > tolerance
            || (x - face.x).abs() + rx >= radius || (y - face.y).abs() + ry >= radius
            || axis_components(x - piece.x, y - piece.y, slope).2 > tolerance
            || y >= piece.y - cfg.f("target_min_up_ratio") * frame.height as f64
        {
            return false;
        }
        // Ignore the same one-pixel fringe as filled_ellipse. Scaling can
        // blend the core, but the original ink must dominate each quadrant.
        let pixels = frame.bgr.as_chunks::<3>().0;
        let mut ink_balance = [0; 4];
        for row in (y - ry).ceil() as usize..((y + ry).ceil() as usize).min(frame.height) {
            let dy = row as f64 - y;
            for col in (x - rx).ceil() as usize..((x + rx).ceil() as usize).min(frame.width) {
                let dx = col as f64 - x;
                if (dx * ry / rx).hypot(dy) > ry - 1.0 {
                    continue;
                }
                let delta = bg_dist(pixels[row * frame.width + col], [245; 3]);
                if delta > 4 {
                    return false;
                }
                let quadrant = 2 * usize::from(dy >= 0.) + usize::from(dx >= 0.);
                ink_balance[quadrant] += if delta == 0 { 1 } else { -1 };
            }
        }
        ink_balance.iter().all(|&balance| balance > 0)
    };
    // Use only the unique projected ellipse path, never the generic best match.
    let mut candidates = Vec::new();
    if let Some(dot) = find_target_dot(
        frame, face, Aim { piece: (piece.x, piece.y), target: (face.x, face.y) }, radius,
        cfg.f("center_dot_min_area") * area, cfg.f("center_dot_max_area") * area,
        face.y, cfg, scratch.region, scratch.dot_mask, None,
        None, &marker, &mut candidates,
    ) {
        (face.x, face.y, face.dot) = (dot.0, dot.1, Some(dot));
        diag.dot_candidates = candidates;
    }
}

// A missing label can leave a narrow apex, or a cabinet whose top corner
// is off the spindle. In either case measure the visible rim before moving.
fn inset_disc(
    frame: &Frame,
    row_bg: &[u8],
    piece: &Piece,
    block: &Block,
    cfg: &Config,
) -> Option<(Block, bool)> {
    if block.dot.is_some() {
        return None;
    }
    let [left, top, width, height] = block.bbox.map(|v| v as usize);
    let slope = cfg.f("axis_slope");
    let gate = cfg.f("low_ratio_gate");
    let gap = scaled_topface_gap(frame.width);
    let cabinet = block.top_width >= gate * width as f64;
    let axis_y = piece.y - (piece.x - block.x).abs() * slope;
    let (row, span, inset) = if cabinet {
        // The box includes shadow. Sample inside the visible top instead.
        (block.y, block.top_width, gap as f64)
    } else {
        if axis_y - block.y <= gap as f64 {
            return None;
        }
        (axis_y, width as f64, 0.)
    };
    let min_width = gate * span;
    let sy = row.round() as usize;
    let reach = 0.5 * min_width - inset;
    let l = (block.x - reach).round() as usize;
    let r = (block.x + reach).round() as usize;
    let bottom = top + height.min((width as f64 * slope).ceil() as usize);
    if !(top..bottom).contains(&sy) || l < left || l >= r || r >= left + width {
        return None;
    }
    let pixels = frame.bgr.as_chunks::<3>().0;
    let ink = pixels[sy * frame.width + l];
    let on_rim = |p: &[u8; 3]| bg_dist(*p, ink) <= 4;
    if !on_rim(&pixels[sy * frame.width + r]) {
        return None;
    }
    let (anchor, chord) = if cabinet {
        // A light neutral ring must enclose a darker hub. Use the hub width
        // as the minimum solid run so lettering cannot extend a rim chord.
        if bg_dist(ink, [ink[1]; 3]) > 4 {
            return None;
        }
        let band = &pixels[sy * frame.width + l..=sy * frame.width + r];
        let dark = |p: &[u8; 3]| p.iter().all(|&v| v < ink[1].saturating_sub(4));
        let a = band.iter().position(dark)?;
        let b = band.iter().rposition(dark)?;
        if b - a < gap {
            return None;
        }
        // A slot can split the rim before an ellipse can be fitted. Do not
        // fall back to the cabinet corner when the visible hub lacks support.
        let x = l as f64 + (a + b) as f64 * 0.5;
        let hub = Block { x, ..block.clone() };
        if !landing_supported(frame, row_bg, &hub, piece.y - (piece.x - x).abs() * slope) {
            return Some((hub, true));
        }
        (x, b - a + 1)
    } else {
        (block.x, 1)
    };
    let solid = |run: &[[u8; 3]]| run.iter().all(on_rim);
    let mut spans = Vec::new();
    let mut first = top;
    for y in top..bottom {
        let band = &pixels[y * frame.width + left..][..width];
        if let Some(l) = band.windows(chord).position(solid) {
            let r = band.windows(chord).rposition(solid)? + chord - 1;
            spans.push((spans.len(), left + l, left + r));
        } else if y <= sy {
            spans.clear();
            first = y + 1;
        } else {
            break;
        }
    }
    let (x, cy, diameter, error) = fit_upper_half_ellipse(&spans, frame.width, width, height, slope)?;
    let y = first as f64 + cy;
    let (_, _, cross) = axis_components(x - piece.x, y - piece.y, slope);
    if diameter <= min_width || diameter >= width as f64 || error > 1.5
        || (x - anchor).abs() > gap as f64
        || cross > cfg.f("target_consistency_px")
        || (cy * 2. - spans.len() as f64).abs() >= gap as f64
        || (!cabinet && cross >= axis_components(block.x - piece.x, block.y - piece.y, slope).2)
    {
        return None;
    }
    // A resized slit may no longer match the background. Unlike a spindle
    // highlight, it splits a column even if one row blends into a flank.
    let split = || {
        let (cx, cy) = (x.round() as usize, y.round() as usize);
        let l = cx.saturating_sub(gap);
        let r = (cx + gap).min(frame.width - 1);
        (x.floor() as usize..=x.ceil() as usize).any(|col| {
            (cy.saturating_sub(gap)..=(cy + gap).min(frame.height - 1))
                .filter(|&row| {
                    let line = &pixels[row * frame.width..];
                    bg_dist(line[col], line[l]) <= 4 || bg_dist(line[col], line[r]) <= 4
                })
                .nth(1).is_none()
        })
    };
    let obscured = cabinet && (!landing_supported(frame, row_bg, block, axis_y) || split());
    Some((Block {
        x,
        y,
        top_y: first as f64,
        top_width: diameter,
        ..block.clone()
    }, obscured))
}

enum TargetSelection {
    SilverPillar(Block),
    UnmarkedBottle(Block),
    Found {
        block: Block,
        strict: bool,
    },
    Missing {
        detached: Option<[Option<[i32; 4]>; 2]>,
        pedestal: Option<Block>,
    },
    Ambiguous,
}

fn median_pixel(frame: &Frame, x: usize, y: usize) -> [u8; 3] {
    let i = y * frame.width + x;
    let row = &frame.bgr.as_chunks::<3>().0[i - 1..=i + 1];
    std::array::from_fn(|ch| {
        let mut channel = [row[0][ch], row[1][ch], row[2][ch]];
        channel.sort_unstable();
        channel[1]
    })
}

fn matches_background(frame: &Frame, row_bg: &[u8], y: usize, matches: impl Fn([u8; 3]) -> bool) -> bool {
    matches(row_bg_bgr_at(frame, row_bg, y))
        || (matches(median_pixel(frame, 2, y)) && matches(median_pixel(frame, frame.width - 3, y)))
}

fn landing_supported(frame: &Frame, row_bg: &[u8], b: &Block, axis_y: f64) -> bool {
    let (cx, cy) = (b.x.round() as usize, b.y.round() as usize);
    let gap = scaled_topface_gap(frame.width);
    let r = gap / 3;
    let pixels = frame.bgr.as_chunks::<3>().0;
    // A slit through the aim can leave solid pixels on both sides.
    let xs = cx.saturating_sub(r)..(cx + r + 1).min(frame.width);
    let ys = cy.saturating_sub(r)..(cy + r + 1).min(frame.height);
    let solid = |x, y| bg_dist(pixels[y * frame.width + x], row_bg_bgr_at(frame, row_bg, y)) > 6;
    // A broken marker can leave a valid-looking fitted point on its rim.
    // Reject an enclosed opening between the fitted and projected centers.
    let reach = 3 * gap;
    let (axis, inset) = if b.dot.is_some() {
        // A visible fragment localizes the search but cannot fill a break in the ink.
        (cy, r)
    } else {
        (axis_y.round() as usize, reach.min((b.top_width * 0.25).round() as usize))
    };
    let left = cx.saturating_sub(inset).max(reach);
    let right = (cx + inset + 1).min(frame.width.saturating_sub(reach));
    let dy = 2 * gap;
    let top = cy.min(axis).saturating_sub(gap).max(dy);
    let end = (cy.max(axis) + gap + 1).min(frame.height.saturating_sub(dy));
    let sky = |x: usize, y: usize| {
        let p = pixels[y * frame.width + x];
        matches_background(frame, row_bg, y, |bg| {
            if b.dot.is_some() || x.abs_diff(cx) > r {
                // A blended rim may match the sky. A break through the mark
                // has matching foreground on both sides of the missing row.
                return bg_dist(p, bg) <= 2 && (b.dot.is_none() || (
                    solid(x, y - 1) && bg_dist(pixels[(y - 1) * frame.width + x],
                                                pixels[(y + 1) * frame.width + x]) <= 2
                ));
            }
            // White edges can brighten a gap during resizing. Limit
            // darkening to the same tolerance as a change in hue.
            let mut delta = [0, 1, 2].map(|c| i32::from(p[c]) - i32::from(bg[c]));
            delta.sort_unstable();
            if delta[1] <= 8 {
                return delta[2].max(0) - delta[0] <= 6;
            }
            // A slit can straddle two rows after scaling. Both must be
            // closer to the background than to the surrounding bright disc.
            let dip = |&c: &usize| {
                let edge = |yy: usize| pixels[yy * frame.width + x][c];
                let rim = edge(y - 2).min(edge(y + 2));
                let pair = p[c].max(edge(y - 1).min(edge(y + 1)));
                2 * u16::from(pair) < u16::from(rim) + u16::from(bg[c])
            };
            delta[2] <= 2 * delta[0] && (0..3).filter(dip).count() >= 2
        })
    };
    // A resampled vertical slit retains two adjacent blends between the
    // same surface and the sky. Check the mixing fraction in every channel.
    let slit = |x: usize, y: usize| {
        let row = &pixels[y * frame.width..][..frame.width];
        let face = row[x - gap];
        bg_dist(face, row[x + 1 + gap]) <= 6 && matches_background(frame, row_bg, y, |bg| {
            let span = bg_dist(face, bg);
            span > 18 && row[x..=x + 1].iter().all(|&p| {
                let level = bg_dist(p, bg);
                2 * level < span && (0..3).all(|c| {
                    let delta = |v: u8| i32::from(v) - i32::from(bg[c]);
                    (delta(p[c]) * span - delta(face[c]) * level).abs() <= 2 * span
                })
            })
        })
    };
    for y in top..end {
        if (left..right).any(|x| {
            // A split spanning the whole face leaves only the lower
            // fragment in the box. Check the projected center above it.
            let split = x == cx && axis_y < b.top_y && y + 1 >= axis && (y as f64) < b.top_y;
            ((sky(x, y) && (sky(x + 1, y) || sky(x, y + 1)))
                || (b.dot.is_none() && x.abs_diff(cx) <= gap
                    && (y - r..=y + r).all(|v| slit(x, v))))
                && (split || (solid(x - reach, y) && solid(x + reach, y)))
                && solid(x, y - dy) && solid(x, y + dy)
        }) {
            return false;
        }
    }
    // Check the columns straddling a subpixel center. Resizing can shrink a
    // gap to two adjacent background pixels inside the larger patch.
    let core = cy.saturating_sub(1)..(cy + 2).min(frame.height);
    ys.clone().all(|y| xs.clone().filter(|&x| solid(x, y)).count() > r)
        && (b.x.floor() as usize..=b.x.ceil() as usize).all(|x| {
            x < frame.width && ys.clone().filter(|&y| solid(x, y)).count() > r
                && core.clone().filter(|&y| solid(x, y)).count() > 1
        })
}

#[allow(clippy::too_many_arguments)]
fn find_target(
    frame: &Frame,
    block_mask: &[u8],
    piece: &Piece,
    piece_mask: &[u8],
    row_bg: &[u8],
    streak: i32,
    cfg: &Config,
    scratch: &mut TargetScratch<'_>,
    diag: &mut TargetDiagnostics,
) -> Result<TargetSelection, String> {
    let (w, h) = (frame.width as f64, frame.height as f64);
    let scale_x = w / 553.0;
    let scale_y = h / 1050.0;
    let median = |x, y| median_pixel(frame, x, y);
    let background = |p, y| matches_background(frame, row_bg, y, |bg| bg_dist(p, bg) <= 6);
    let spread = |[b, g, r]: [i32; 3]| b.max(g).max(r) - b.min(g).min(r);
    let neutral = |p: [u8; 3]| spread(p.map(i32::from)) <= 2;
    let through_stem = |p: [u8; 3], y| {
        if background(p, y) {
            return true;
        }
        // The sky fraction is tint / span. Removing it must leave a possible
        // grey level, allowing one unit of tint rounding across the 8-bit range.
        let bg = row_bg_bgr_at(frame, row_bg, y).map(i32::from);
        let p = p.map(i32::from);
        let (span, tint) = (spread(bg), spread(p));
        let grey = std::array::from_fn(|i| p[i] * span - bg[i] * tint);
        tint > 2 && tint <= span + 1 && spread(grey) <= span
            && grey.into_iter().all(|v| (-255..=255 * (span - tint + 1)).contains(&v))
    };
    let mut block_mask_packed =
        Mask::from_pixels_into(block_mask, frame.width, frame.height, scratch.block_bits);
    let mut piece_mask_packed =
        Mask::from_pixels_into(piece_mask, frame.width, frame.height, scratch.piece_bits);
    let parts = block_mask_packed.blocks_spans_with(&mut piece_mask_packed, scratch.region);
    piece_mask_packed.recycle(scratch.piece_bits);
    block_mask_packed.recycle(scratch.block_bits);
    let slope = cfg.f("axis_slope");
    let min_area = cfg.f("block_min_area_ratio") * (w * h);
    let max_area = cfg.f("block_max_area_ratio") * (w * h);
    let low_gate = cfg.f("low_ratio_gate");
    let foot_bottom_y = if piece.bbox[3] > 0 {
        f64::from(piece.bbox[1] + piece.bbox[3])
    } else {
        piece.y
    };
    let gap = scaled_topface_gap(frame.width);
    let min_dist = cfg.f("min_jump_dist_ratio") * w;
    let pixel = |x: usize, y: usize| frame.bgr.as_chunks::<3>().0[y * frame.width + x];
    let brighter = |x, y| {
        pixel(x, y).iter().zip(row_bg_bgr_at(frame, row_bg, y)).all(|(&v, bg)| v > bg)
    };
    let mut origin = None;
    let mut bright_tip = None;
    let mut candidates = Vec::new();
    for (id, &stats) in parts.stats.iter().enumerate().skip(1) {
        let [mut bx, mut by, mut bw, mut bh, mut area] = stats;
        let (width, height, a) = (bw as f64, bh as f64, area as f64);
        if a > max_area {
            continue;
        }
        let strict = a >= min_area
            && width >= cfg.f("block_min_width_ratio") * w
            && height >= cfg.f("block_min_height_ratio") * h;
        let small = a >= cfg.f("block_min_area_ratio") * 0.4 * (w * h)
            && width >= 0.05 * w
            && height >= 0.05 * h;
        if !(strict || small) {
            continue;
        }

        let mut guard = face_mask(&parts, id, scratch.face_mask);

        let mut bottle_shadow = false;
        if !row_bg.is_empty() {
            match strip_ground_shadow(
                frame,
                row_bg,
                guard.mask,
                bx as usize,
                by as usize,
                bw as usize,
                bh as usize,
                area as usize,
                min_area,
                piece_mask,
                piece.bbox,
            ) {
                ShadowStripOutcome::ShadowOnly => continue,
                ShadowStripOutcome::Unchanged => {}
                ShadowStripOutcome::Stripped {
                    bx: nbx,
                    by: nby,
                    bw: nbw,
                    bh: nbh,
                    area: narea,
                    bottle_shadow: is_bottle,
                } => {
                    bx = nbx as i32;
                    by = nby as i32;
                    bw = nbw as i32;
                    bh = nbh as i32;
                    area = narea as i32;
                    bottle_shadow = is_bottle;
                    guard.shadow_stripped = true;
                }
            }
        }

        // The pawn's platform or halo can rise above a nearby tip in the same component.
        let mut mask = &mut *guard.mask;
        let original_area = area;
        if f64::from(by) < piece.y && foot_bottom_y < f64::from(by + bh)
            && (bx as f64..(bx + bw) as f64).contains(&piece.x)
        {
            let near = |x: usize| (x as f64 - piece.x).abs() < min_dist;
            let mut removed = 0;
            'rows: for i in 0..gap.min(bh as usize) {
                let y = by as usize + i;
                let mut tip = None;
                let mut halo = i == 0 && by < piece.bbox[1];
                for (l, r) in segments(&mask[i * parts.width..][..parts.width]) {
                    if near(l) && near(r) {
                        // At equal height only a bright halo can be peeled off safely.
                        let inset = usize::from(r - l >= 2);
                        halo = halo && (l + inset..=r - inset).all(|x| brighter(x, y));
                        removed += (r - l + 1) as i32;
                    } else if !near(l) && !near(r) && tip.is_none() {
                        tip = Some((l, r));
                    } else {
                        break 'rows;
                    }
                }
                if let Some((l, r)) = tip {
                    let x = (l + r) / 2;
                    if brighter(x, y) {
                        // Never peel a possible halo. Revisit only a separate lower tip
                        // if no ordinary target or isolated column can be found.
                        bright_tip = (i > 0).then_some((x, y));
                    } else if removed > 0 && (i > 0 || halo) {
                        mask = &mut mask[i * parts.width..];
                        mask[..l].fill(0);
                        mask[r + 1..parts.width].fill(0);
                        by += i as i32;
                        bh -= i as i32;
                        area -= removed;
                    }
                    break;
                }
            }
        }
        let Some(face) = face_center_on_mask_ext(
            mask,
            parts.width,
            by as usize,
            bw as usize,
            bh as usize,
            slope,
            Some((piece.x, piece.y)),
        ) else {
            continue;
        };
        let (x, mut y, top_width) = (face.x, face.y, face.top_width);
        let eff_width = bw as f64;
        let eff_height = bh as f64;
        let top_y = by as f64;
        if cfg.s("aim_center_mode") == "geometric"
            && top_width >= low_gate * eff_width
            && top_width <= eff_width
        {
            let cy = top_y + 0.5 * top_width * slope;
            if (top_y..=top_y + eff_height).contains(&cy) {
                y = cy;
            }
        }
        // A threshold cut inside a translucent ring has no visible edge above the apparent face.
        let top = &mask[..parts.width];
        let foot_x = piece.x.round();
        let aim_x = x.round();
        let mirror_x = (2.0 * piece.x - x).round();
        if by > 0
            && [foot_x, aim_x, mirror_x].into_iter().all(|v| (0.0..w).contains(&v))
            && (top_y..top_y + eff_height).contains(&foot_bottom_y)
        {
            let (fx, ax, mx) = (foot_x as usize, aim_x as usize, mirror_x as usize);
            let ty = by as usize;
            let glow: [u8; 3] = pixel(ax, ty);
            let threshold_edge = y == top_y
                && block_mask[ty * parts.width + ax] != 0
                && block_mask[(ty - 1) * parts.width + ax] == 0;
            if top[fx] == 0
                && top[ax] != 0
                && brighter(ax, ty)
                && glow.iter().zip(pixel(ax, ty - 1)).all(|(&v, above)| v.abs_diff(above) <= 1)
                && (threshold_edge
                    || (top[mx] != 0
                        && (foot_bottom_y as usize..(by + bh) as usize)
                            .take_while(|&row| block_mask[row * parts.width + fx] != 0)
                            .any(|row| mask[(row - ty) * parts.width + fx] != 0)))
            {
                origin = Some([bx, by, bw, bh]);
                continue;
            }
        }
        let (_, along, cross) = axis_components(x - piece.x, y - piece.y, slope);
        // An isolated tip on a joined platform still needs an independent marker.
        let tip_isolated = area < original_area;
        let degenerate = tip_isolated
            || top_width < (cfg.f("block_degenerate_top_ratio") * eff_width).max(12.0);
        // Measure only the component span beneath the visible apex. It never enters target ranking.
        let marker_chord = if degenerate && top.get(x.round() as usize) == Some(&1) {
            let row = ((top_y + 0.2887 * eff_width).round_ties_even() - top_y) as usize;
            mask.chunks_exact(parts.width).nth(row).and_then(|band| {
                segments(band).find(|&(l, r)| l as f64 <= x && x <= r as f64)
            })
        } else {
            None
        };
        // If the bottle touches the pawn's platform, measure the far flank and
        // the base beneath the lid in this component, excluding other platforms.
        let flank = (x - bx as f64).min((bx + bw - 1) as f64 - x);
        let joined_body = if (bx as f64..(bx + bw) as f64).contains(&piece.x)
            && (top_y..(by + bh) as f64).contains(&foot_bottom_y)
            && flank > 0.
            && (x - piece.x).abs() > flank
            && top_width < low_gate * eff_width
        {
            mask.chunks_exact(parts.width)
                .rposition(|row| row[x.round() as usize] != 0)
                .map(|dy| (2. * flank + 1., top_y + dy as f64))
        } else {
            None
        };
        candidates.push(TargetCandidate {
            joined_body,
            block: Block {
                x,
                y,
                bbox: [bx, by, bw, bh],
                area,
                top_y,
                top_width,
                dot: None,
            },
            strict: strict && !bottle_shadow,
            small,
            degenerate,
            tip_isolated,
            marker_chord,
            along,
            cross_ratio: cross / along.abs().max(1.0),
            model: face.model,
            shadow_stripped: guard.shadow_stripped,
            bottle_shadow,
        });
    }
    let max_dist = cfg.f("max_jump_dist_ratio") * w;
    let cross_limit = cfg.f("axis_max_cross_ratio");
    let max_y = foot_bottom_y - cfg.f("target_min_up_ratio") * h;
    // Prefer a face whose bounding rectangle meets the jump axis, then the nearer candidate.
    let misses_axis = |b: &Block| {
        let axis_y = piece.y - (b.x - piece.x).abs() * slope;
        (b.y - axis_y).abs() > (b.y - b.top_y) + 0.5 * b.top_width * slope
    };
    let choose = |tier: u8, min: f64, ratio: f64| {
        candidates
            .iter()
            .filter(|c| {
                let size_ok = match tier {
                    0 => c.strict && !c.degenerate,
                    1 => c.small && !c.degenerate,
                    _ => c.small,
                };
                size_ok
                    && c.block.y < max_y
                    && (min..=max_dist).contains(&c.along)
                    && c.cross_ratio <= ratio
            })
            .min_by(|a, b| {
                a.degenerate
                    .cmp(&b.degenerate)
                    .then_with(|| misses_axis(&a.block).cmp(&misses_axis(&b.block)))
                    .then_with(|| a.along.total_cmp(&b.along))
            })
    };
    let near_min = min_dist * 0.5;
    let (mut lower, mut ratio) = (min_dist, cross_limit);
    let selected = choose(0, lower, ratio)
        .or_else(|| choose(1, lower, ratio))
        .or_else(|| {
            lower = near_min;
            ratio = 0.60;
            choose(2, lower, ratio)
        });
    let Some(selected) = selected else {
        let detached = origin.map(|bbox| crate::special_blocks::detached_regions(
            frame, row_bg, piece, bbox, &parts.stats[1..], cfg,
        ));
        // The connected outline of a narrow column can have too little filled area
        // even when its full elliptical face and the stem below it are visible.
        if detached.is_some() {
            return Ok(TargetSelection::Missing { detached, pedestal: None });
        }
        let reachable = |x, y| {
            let (_, along, cross) = axis_components(x - piece.x, y - piece.y, slope);
            y < max_y && (min_dist..=max_dist).contains(&along) && cross <= cross_limit * along
        };
        let mut faces = parts.stats.iter().enumerate().skip(1).filter_map(|(id, &stats)| {
            let [bx, by, bw, bh, area] = stats;
            let width = f64::from(bw);
            let axis_y = piece.y - (f64::from(bx) + width * 0.5 - piece.x).abs() * slope;
            if f64::from(area) >= 0.4 * min_area || bh <= bw
                || width < (0.05 * w).max(cfg.f("center_dot_min_block_width") * scale_x)
                || f64::from(bh) < 0.05 * h || width * f64::from(bh) < 0.4 * min_area
                || !(f64::from(by)..=f64::from(by) + width * slope).contains(&axis_y)
            {
                return None;
            }
            let face = face_center_with_spans(&parts, id, slope, scratch.face_mask)?;
            (face.model == "ellipse" && face.top_width >= low_gate * width
                && face.top_width <= cfg.f("center_dot_ratio_gate") * width + 2.0 * scale_x
                && reachable(face.x, face.y)).then_some(Block {
                x: face.x, y: face.y, top_width: face.top_width, top_y: f64::from(by),
                bbox: [bx, by, bw, bh], area, dot: None,
            })
        });
        let mut pedestal = None;
        if let Some(mut face) = faces.next() {
            let radius = (0.5 * face.top_width).min(cfg.f("center_dot_max_offset_px") * scale_x);
            if faces.next().is_none() && radius > 0.0
                && !classify_white_block(frame, &face, row_bg, cfg).is_white_block
            {
                // A glare or an off-center decoration must not promote a sparse column.
                // Confirm the ink disc and its local contrast at the fitted face center.
                if let Some((bx, by, _)) = find_dot_near(frame, face.x, face.y, radius, cfg)? {
                    let query = DotQuery { cx: face.x, cy: face.y, radius, ink: DotInk::Neutral };
                    if let Some(dot) = find_dot_if(
                        frame, query, cfg, scratch.region, scratch.dot_mask,
                        |x, y| (x - bx).hypot(y - by) <= 2.0 * scale_x
                            && (x - face.x).hypot(y - face.y) <= 3.0 * scale_x
                            && reachable(x, y),
                    )? {
                        (face.x, face.y, face.dot) = (dot.0, dot.1, Some(dot));
                        pedestal = Some(face);
                    }
                }
            }
        } else if let Some((col, tip)) = bright_tip {
            // The stem can touch the pawn's platform. Require a complete grey
            // mark on the jump axis, enclosed by a separate solid white disc.
            let cx = col as f64;
            let cy = piece.y - (cx - piece.x).abs() * slope;
            let radius = cfg.f("center_dot_max_offset_px") * scale_x;
            let query = DotQuery {
                cx, cy, radius: radius.min(18. * scale_x), ink: DotInk::Pedestal,
            };
            if let Some((dot, [left, top, cols, rows])) = find_dot_if(
                frame, query, cfg, scratch.region, scratch.dot_mask,
                |x, y| (x - cx).hypot(y - cy) <= gap as f64 && reachable(x, y),
            )?.zip(dot_roi_bounds(frame, cx, cy, radius)) {
                let mask = &mut *scratch.dot_mask;
                mask.clear();
                for row in top..top + rows {
                    for x in left..left + cols {
                        let p = pixel(x as usize, row as usize);
                        mask.push(u8::from(neutral(p) && p.into_iter().all(|v| v >= 245)));
                    }
                }
                let disc = Mask::from_pixels_into(mask, cols as usize, rows as usize, scratch.block_bits);
                let regions = disc.regions_with(scratch.region);
                disc.recycle(scratch.block_bits);
                let (x, y) = (dot.0.round() as i32, dot.1.round() as i32);
                let id = regions.labels[((y - top) * cols + x - left) as usize];
                let x = x as usize;
                let [l, t, w, h, area] = regions.stats[id as usize];
                let mx = f64::from(l) + f64::from(w - 1) * 0.5;
                let my = f64::from(t) + f64::from(h - 1) * 0.5;
                let bottom = (top + t + h) as usize;
                if l > 0 && t > 0 && l + w < cols && t + h < rows
                    && f64::from(w) >= cfg.f("center_dot_min_block_width") * scale_x
                    && (f64::from(h) - f64::from(w) * slope).abs() <= 2.
                    && tip.abs_diff((top + t) as usize) <= gap
                    && (mx + f64::from(left) - dot.0).abs() <= scale_x
                    && (mx + f64::from(left) - dot.0).hypot(my + f64::from(top) - dot.1) <= 3. * scale_x
                    && filled_ellipse(regions.labels, cols as usize, id, [l, t, w, h], mx, my)
                    // Follow the neutral material from the face into the stem.
                    // Sampling only below the fitted rim misses a sliced-off rim.
                    && x > gap && x + gap + 1 < frame.width
                    && bottom + 2 * gap <= frame.height && (y as usize..bottom + 2 * gap).all(|row| {
                        let mid = median(x, row);
                        !through_stem(mid, row) && [x - gap, x + gap].into_iter().any(|u| {
                            let side = median(u, row);
                            neutral(side) && !background(side, row)
                                && (neutral(mid) || bg_dist(mid, side) <= 6)
                        })
                    })
                {
                    pedestal = Some(Block {
                        x: dot.0, y: dot.1, dot: Some(dot), area, bbox: [left + l, top + t, w, h],
                        top_y: f64::from(top + t), top_width: f64::from(w),
                    });
                }
            }
        }
        return Ok(TargetSelection::Missing { detached, pedestal });
    };
    // A wider search can still find the old platform while the pawn is airborne.
    // A shadow below a clear strip of sky cannot establish contact.
    if selected.cross_ratio > cross_limit && piece.source == "legacy" {
        let x = piece.x.round() as usize;
        let foot = foot_bottom_y as usize;
        // Leave the mixed edge row at either end out of the test.
        if x >= gap && x + gap < frame.width && foot + gap <= frame.height
            && (foot + 2..foot + gap).all(|y| (x - gap..=x + gap).all(|u| background(pixel(u, y), y)))
        {
            return Ok(TargetSelection::Ambiguous);
        }
    }
    let mut chosen = selected.block.clone();
    let chosen_strict = selected.strict;
    let partial = selected.model == "partial-diamond";
    let shape = |c: &TargetCandidate| if c.model == "ellipse" { "ellipse" } else { "diamond" };
    let model = shape(selected);
    diag.top_face_model = model;
    diag.shadow_stripped = selected.shadow_stripped;

    let mut aim_bottle_cap = |b: &Block, strict: bool| -> Result<TargetSelection, String> {
        let radius = (b.top_width * 0.5).min(cfg.f("center_dot_max_offset_px"));
        let on_face = |x, y| {
            let (_, along, cross) = axis_components(x - piece.x, y - piece.y, slope);
            (b.top_y..=b.top_y + b.top_width * slope).contains(&y)
                && y < max_y
                && (lower..=max_dist).contains(&along)
                && cross <= ratio * along
        };
        let face_dot = find_dot_if(
            frame,
            DotQuery {
                cx: b.x,
                cy: b.y,
                radius: if radius > 0. { radius } else { b.top_width * 0.5 },
                ink: DotInk::Neutral,
            },
            cfg, scratch.region, scratch.dot_mask, on_face,
        )?;
        let Some((cx, cy)) = visible_bottle_lid(frame, row_bg, b, slope, face_dot, scratch)
            .filter(|&(x, y)| on_face(x, y))
        else {
            return Ok(TargetSelection::Ambiguous);
        };
        let dot = face_dot.filter(|_| radius > 0.);
        let (x, y) = dot.map_or((cx, cy), |(x, y, _)| (x, y));
        let block = Block { x, y, dot, ..b.clone() };
        if face_dot.is_some() {
            diag.special_kind = Some(crate::special_blocks::SpecialKind::MedicineBottle);
            Ok(TargetSelection::Found { block, strict })
        } else {
            Ok(TargetSelection::UnmarkedBottle(block))
        }
    };
    if selected.bottle_shadow {
        return aim_bottle_cap(&chosen, false);
    }

    if let Some((cy, lid_width)) = crate::special_blocks::bottle_lid_from_body(
        frame, row_bg, &chosen, selected.joined_body, slope,
    ) {
        if cy < chosen.top_y {
            return Ok(TargetSelection::Ambiguous);
        }
        chosen.top_width = lid_width;
        chosen.y = cy;
        return aim_bottle_cap(&chosen, chosen_strict);
    }
    if has_cut_face(frame, block_mask, row_bg, &chosen, slope, partial) {
        return Ok(TargetSelection::Ambiguous);
    }
    // Detached left cast shadow of a bottle.
    let [bx, by, bw, bh] = chosen.bbox.map(|v| v as usize);
    let width = bw as f64;
    if !selected.strict && bx >= 3 && by >= 3 {
        let x = bx + bw / 2;
        let above: [u8; 3] = pixel(x, by - 3);
        let shadow = (1..=3).all(|quarter| {
            let y = by + bh * quarter / 4;
            let bg: [u8; 3] = pixel(bx - 3, y);
            let shade: [u8; 3] = pixel(x, y);
            let base = i32::from(*bg.iter().max().unwrap());
            let value = i32::from(*shade.iter().max().unwrap());
            let right = bx + bw;
            piece_mask[y * frame.width + right..y * frame.width + (right + bw / 2).min(frame.width)]
                .iter()
                .any(|&v| v != 0)
                && 2 * value > base
                && f64::from(base - value) > cfg.f("block_dark_delta")
                && (0..3).all(|i| {
                    bg[i].abs_diff(above[i]) <= 8
                        && (i32::from(shade[i]) * base - i32::from(bg[i]) * value).abs() <= 6 * base
                })
        });
        if shadow {
            let edge = (bx + bw) as f64;
            let mut caps = candidates.iter().filter(|c| {
                let b = &c.block;
                let [left, top, cw, ch] = b.bbox.map(f64::from);
                !c.degenerate
                    && ch > cw
                    && left > 0.
                    && left + cw < frame.width as f64
                    && b.top_width >= low_gate * cw
                    && (left - edge).abs() <= 0.25 * width
                    && (top + ch - (by + bh) as f64).abs() <= 0.5 * bh as f64
                    && b.y < chosen.top_y.min(max_y)
                    && (lower..=max_dist).contains(&c.along)
                    && c.cross_ratio <= ratio
            });
            if let Some(cap) = caps.next().filter(|_| caps.next().is_none()) {
                return aim_bottle_cap(&cap.block, cap.strict);
            }
            return Ok(TargetSelection::Ambiguous);
        }
    }
    let aspect = cfg.f("item_rescue_min_aspect");
    if aspect > 0.0 && chosen.bbox[3] as f64 > aspect * width {
        let min_alt_area = (3.0 * chosen.area as f64).max(min_area);
        let alt = candidates
            .iter()
            .filter(|c| {
                !c.degenerate
                    && c.block.area as f64 >= min_alt_area
                    && (min_dist..=max_dist).contains(&c.along)
                    && c.cross_ratio <= 0.30
            })
            .min_by(|a, b| a.along.total_cmp(&b.along).then(b.strict.cmp(&a.strict)));
        if let Some(alt) = alt {
            diag.top_face_model = shape(alt);
            diag.shadow_stripped = alt.shadow_stripped;
            return Ok(TargetSelection::Found {
                block: alt.block.clone(),
                strict: alt.strict,
            });
        }
    }

    // A wall can fit one apparent slope. If the mask lost the roof, trace
    // both edges in the source pixels before accepting an unmarked face.
    let apex = chosen.x.round() as usize;
    let flank = (chosen.x - bx as f64).min((bx + bw - 1) as f64 - chosen.x);
    // The coordinates address pixel centers, half a pixel inside each bound.
    let flank_y = chosen.top_y + (flank + 0.5) * slope;
    let overhang = 0.5 * chosen.top_width - (flank + 0.5);
    let top = &block_mask[by * frame.width..][..frame.width];
    let missing_tip = top[apex] == 0;
    let dx = (chosen.x - piece.x).abs();
    let axis_y = piece.y - dx * slope;
    // A wall spans the first row even with small mask gaps. For a shallow
    // remnant, project the whole panel's midpoint instead of a fitted corner.
    let tall_wall = bh > bw && chosen.y <= chosen.top_y + gap as f64 && misses_axis(&chosen);
    let mid_x = bx as f64 + (width - 1.) * 0.5;
    let shallow_wall = width * slope > bh as f64
        && piece.y - (mid_x - piece.x).abs() * slope + (gap as f64) < by as f64;
    let flat_wall = (tall_wall || shallow_wall)
        && top[bx..bx + bw].iter().filter(|&&v| v == 0).count() <= gap;
    let separate = !(bx as f64..(bx + bw) as f64).contains(&piece.x);
    let centered_column = bh > bw && !missing_tip && 2. * flank + 2. >= width;
    let one_sided = chosen.top_width + (gap as f64) < width && (overhang > 0. || missing_tip);
    let overwide = model == "diamond" && chosen.top_width > width + gap as f64;
    let mut needs_marker = selected.degenerate || flat_wall
        || (one_sided && misses_axis(&chosen))
        // A shallow fit on a separate platform may be just a stripe or the rim of a gap.
        || (separate && (model == "ellipse" || centered_column)
            && chosen.top_width < low_gate * width && chosen.y <= chosen.top_y + gap as f64)
        || (one_sided && overhang > (0.035 * width).max(3.5) && (chosen.y - axis_y).abs() > gap as f64)
        // Recheck a one-edge extrapolation wider than the component if even
        // the nearer flank projects the center below the jump axis.
        || (overwide && flank_y > axis_y + gap as f64)
        || (missing_tip && bg_dist(pixel(apex, by), row_bg_bgr_at(frame, row_bg, by)) <= 8);
    // The vertex fit measures rows. Compare the pawn edge in those same units
    // before rounding a single row can change the apparent horizontal span.
    let diamond = !needs_marker && model == "diamond";
    let pawn_cut = diamond && dx < flank && chosen.y >= f64::from(piece.bbox[1])
        && chosen.y + (gap as f64) < axis_y
        && (dx - 0.5 * (chosen.top_width + f64::from(piece.bbox[2]))).abs() * slope <= gap as f64
        && dx.hypot(axis_y - piece.y) < min_dist;
    // On a joined face the near edge can pull the fit off the jump axis
    // in either direction. Only use the original, unobstructed far flank.
    let joined = diamond && dx > flank && !separate
        && (chosen.y - axis_y).abs() > gap as f64 && (flank_y - axis_y).abs() <= gap as f64;
    let visible = |x, y| bg_dist(pixel(x, y), row_bg_bgr_at(frame, row_bg, y)) > 6;
    // Stripping a shadow may also cut into a pale flank. Where the fitted
    // edge span disagrees with the mask, prefer two visible edges to one.
    if needs_marker || (selected.model == "single-edge" && separate
        && (selected.shadow_stripped || missing_tip)
        && (chosen.top_width - width).abs() * slope > gap as f64)
    {
        let start = by.saturating_sub((width * slope).ceil() as usize);
        let tip = (start..=by).find_map(|y| {
            let mut row = (bx..bx + bw).filter(|&x| visible(x, y));
            let l = row.next()?;
            Some((y, (l + row.next_back().unwrap_or(l)) as f64 * 0.5))
        });
        if let Some((top, cx)) = tip {
            let follows_edge = |&x: &usize| {
                let y = (top as f64 + (x as f64 - cx).abs() * slope).round() as usize;
                // A disconnected rim above the projected edge cannot support the face below.
                y > gap && y < frame.height.saturating_sub(gap)
                    && (y.saturating_sub(gap + 2)..y - gap).any(|row| !visible(x, row))
                    && (y..=y + gap).any(|row| visible(x, row))
            };
            let x = cx.round() as usize;
            let left = (0..=x).rev().take_while(follows_edge).last().unwrap_or(x);
            let right = (x..frame.width).take_while(follows_edge).last().unwrap_or(x);
            let span = (right - left + 1) as f64;
            let center = (left + right) as f64 * 0.5;
            let y = top as f64 + 0.5 * span * slope;
            let axis_y = piece.y - (center - piece.x).abs() * slope;
            let (_, along, _) = axis_components(center - piece.x, y - piece.y, slope);
            if span >= low_gate * width && (center - cx).abs() <= gap as f64
                && (y - axis_y).abs() <= gap as f64 && y < max_y && (lower..=max_dist).contains(&along)
            {
                let l = left.min(bx);
                let r = (right + 1).max(bx + bw);
                chosen.bbox = [l as i32, top as i32, (r - l) as i32, (by + bh - top) as i32];
                (chosen.x, chosen.y, chosen.top_y, chosen.top_width) = (center, y, top as f64, span);
                diag.top_face_model = "diamond";
                needs_marker = false;
            }
        }
    }
    // A fit can exceed the entire component width before the height error
    // reaches a row gap. Verify both pairs of slopes on the original face.
    if (needs_marker || (diamond && (overwide || (chosen.y - flank_y).abs() > gap as f64)))
        && selected.model == "diamond" && !selected.degenerate
        && bx > 0 && bx + bw < frame.width && flank > 6. * gap as f64
    {
        let row = flank_y.round() as usize;
        let midpoint = || {
            if !(by..by + bh).contains(&row) {
                return None;
            }
            let mut total = 0;
            let ink = median(apex + (flank / 3.).round() as usize, row);
            for d in [flank / 3., 2. * flank / 3.] {
                let delta = d.round() as usize;
                let depth = ((flank - delta as f64) * slope).round() as usize;
                for x in [apex - delta, apex + delta] {
                    let on_face = |y| bg_dist(median(x, y), ink) <= 8;
                    let top = (by..=row).rev().take_while(|&y| on_face(y)).last()?;
                    let end = (row..by + bh).take_while(|&y| on_face(y)).last()?;
                    if (row - top).abs_diff(depth) > gap || (end - row).abs_diff(depth) > gap
                        || end + gap >= by + bh
                        || background(median(x, end + gap), end + gap)
                    {
                        return None;
                    }
                    total += top + end;
                }
            }
            Some(total as f64 / 8.)
        };
        if let Some(y) = midpoint().filter(|&y| {
            let (_, along, _) = axis_components(chosen.x - piece.x, y - piece.y, slope);
            y < max_y && (y - axis_y).abs() <= cfg.f("target_consistency_px")
                && (lower..=max_dist).contains(&along)
        }) {
            chosen.y = y;
            chosen.top_width = 2. * (y - chosen.top_y) / slope;
            needs_marker = false;
        }
    }
    // A detached cap can fit entirely above the labelled body and its shadow.
    // Use the nearer flank to exclude the shadow, then require the same intact neck.
    if chosen.top_y + chosen.top_width * slope < by as f64 {
        let flank = (chosen.x - bx as f64).min((bx + bw - 1) as f64 - chosen.x);
        let body = (2. * flank + 1., (by + bh - 1) as f64);
        if flank > 0. && crate::special_blocks::bottle_lid_from_body(
            frame, row_bg, &chosen, Some(body), slope,
        ).is_some() {
            return aim_bottle_cap(&chosen, chosen_strict);
        }
    }
    let [bx, by, bw, bh] = chosen.bbox.map(|v| v as usize);
    let width = bw as f64;

    let limit = cfg.f("center_dot_ratio_gate") * width + 2.0 * scale_x;
    let marker_row = chosen.y.round() as usize;
    let trimmed = chosen.top_width > limit && !(diamond && centered_column);
    let full_chord = || {
        if !trimmed {
            return (bx..bx + bw).all(|x| visible(x, marker_row));
        }
        // Stripping a cast shadow can trim a real rim. Verify the full fitted
        // chord in the source, including the columns outside the remaining box.
        let half = 0.5 * chosen.top_width;
        let left = (chosen.x - half).ceil();
        let right = (chosen.x + half).floor();
        let bg = row_bg_bgr_at(frame, row_bg, marker_row);
        separate && selected.shadow_stripped && !needs_marker && !missing_tip
            && left > 0. && right + 1. < w
            && (left as usize..=right as usize).all(|x| solid_sidewall(pixel(x, marker_row), bg))
    };
    let norm_bw = width / scale_x;
    let mut radius = cfg.f("center_dot_max_offset_px") * scale_x;
    if radius > 0.0 && norm_bw >= cfg.f("center_dot_min_block_width")
        && (chosen.top_width <= limit
            || (width <= limit && (by..by + bh).contains(&marker_row)
                && full_chord() && landing_supported(frame, row_bg, &chosen, axis_y)))
    {
        let wb = classify_white_block(frame, &chosen, row_bg, cfg);
        diag.white_block = Some(wb);
        let projected_only = pawn_cut && !wb.is_white_block;
        // A break exposes the background, even when the fit itself is in the gap.
        needs_marker |= projected_only
            && (chosen.y.round() as usize..=(axis_y.round() as usize).min(by + bh - 1))
                .any(|y| !visible(apex, y));
        let lower = if projected_only { near_min } else { lower };
        let reachable = |dx: f64, dy: f64| {
            let (_, along, cross) = axis_components(dx - piece.x, dy - piece.y, slope);
            dy < max_y && (lower..=max_dist).contains(&along) && cross / along.abs().max(1.0) <= ratio
        };
        let roof_pixel = |x: usize, y| median(x.clamp(bx + 1, bx + bw - 2), y);
        let on_roof = |x, y, ink, mixed| bg_dist(pixel(x, y), ink) <= 8
            || (mixed && bg_dist(roof_pixel(x, y), ink) <= 8);
        let roof_midpoint = |apex: usize, top: f64, bottom: usize, ink, mixed: bool| {
            let mut end = bottom.saturating_sub(gap);
            while end < bottom + gap && on_roof(apex, end + 1, ink, mixed) {
                end += 1;
            }
            (top + end as f64) * 0.5
        };
        let mut roof_y = None;
        let mut covered_center = None;
        let bottom = (2. * flank_y - chosen.top_y).round() as usize;
        let at_border = bx == 0 || bx + bw == frame.width;
        if wb.is_white_block || (at_border && separate && !needs_marker && selected.model == "diamond") {
            // Follow the top surface itself. Clipping can shorten its fitted
            // width, while protruding sides can extend it beyond both corners.
            let dx = piece.x - chosen.x;
            let clipped = at_border && (!wb.is_white_block
                || chosen.x.min(w - 1. - chosen.x) <= 0.5 * chosen.top_width + gap as f64);
            let left = if clipped { chosen.x > w * 0.5 } else { dx > 0. };
            if chosen.top_width <= limit && model == "diamond" && bw > gap && bh > gap {
                let apex = chosen.x.round() as usize;
                let ink = roof_pixel(apex, by + gap);
                let colored = !wb.is_white_block && f64::from(hsv_sat_255(ink)) >= cfg.f("block_hue_sat_min");
                let sample = |x, y| if colored { roof_pixel(x, y) } else { pixel(x, y) };
                let on_face = |x, y| bg_dist(sample(x, y), ink) <= 8;
                let off_face = |&x: &usize| {
                    let y = (chosen.top_y + (x as f64 - chosen.x).abs() * slope).round() as usize;
                    // Cross a short, brighter reflection only if the face resumes
                    // underneath it. A background gap or a darker side ends the scan.
                    for row in y..(y + 2 * gap + 1).min(by + bh) {
                        if on_face(x, row) {
                            return false;
                        }
                        if row >= y + gap {
                            let p = sample(x, row);
                            if p.iter().min() <= ink.iter().max()
                                || bg_dist(p, row_bg_bgr_at(frame, row_bg, row)) <= 8
                            {
                                break;
                            }
                        }
                    }
                    true
                };
                let corner = |left: bool| if left {
                    (bx..=apex).rev().find(off_face)
                } else {
                    (apex..bx + bw).find(off_face)
                };
                let bound = if left { bx } else { bx + bw - 1 };
                let edge = corner(left);
                let far = edge.unwrap_or(bound);
                let reach = (chosen.x - far as f64).abs();
                let mid = chosen.top_y + reach * slope;
                let bottom = (mid + reach * slope).round() as usize;
                let shortened = chosen.y < mid
                    && (clipped || dx.abs() < (chosen.x - bound as f64).abs());
                // A side wall can reach the frame while both top corners remain visible.
                let near = corner(!left);
                let opposite = 2. * chosen.x - far as f64;
                let paired = edge.is_some() && near.is_some_and(|near| {
                    (opposite - near as f64).abs() <= gap as f64
                });
                let extended = chosen.y > mid && chosen.top_width > 2. * reach + gap as f64;
                let row = mid.round() as usize;
                let lower_edge = |x, y: usize| y + gap < by + bh
                    && on_face(x, y.saturating_sub(gap)) && !on_face(x, y + gap);
                let closed = lower_edge(apex, bottom);
                // A pawn can hide the near corner while its center stays outside.
                // Use the closed face only to verify ink, never to move an unmarked aim.
                let col = opposite.round() as usize;
                if wb.is_white_block && !clipped && !separate && closed && by + 2 * gap <= bottom
                    && (bx..bx + bw).contains(&col) && piece_mask[row * frame.width + col] != 0
                {
                    let cy = roof_midpoint(apex, chosen.top_y, bottom, ink, false);
                    let center = cy.round() as usize;
                    if apex >= gap && apex + gap < frame.width && center >= gap {
                        // A slit blended with neutral ink retains the background's channel order.
                        let loss = |p: [u8; 3]| std::array::from_fn(|c| ink[c].saturating_sub(p[c]));
                        let exposed = |x, y| {
                            let p = pixel(x, y);
                            matches_background(frame, row_bg, y, |bg| {
                                if bg_dist(p, bg) <= 6 {
                                    return true;
                                }
                                let mut order = [0, 1, 2];
                                order.sort_unstable_by_key(|&c| bg[c]);
                                let [lo, mid, hi] = order;
                                let (mix, error) = shadow_mix(loss(p), loss(bg));
                                bg[hi] > bg[lo] && p[hi] > p[lo] && (p[lo]..=p[hi]).contains(&p[mid])
                                    && mix > 0. && mix < 1. && error <= 6.
                            })
                        };
                        // Both ends must be exposed. Bridge only one interior outlier.
                        let split = |x: usize, y: usize, dx: usize, dy: usize| {
                            let mut bridged = false;
                            let mut distinct = false;
                            for i in 0..=2 * gap {
                                let (u, v) = (x + i * dx, y + i * dy);
                                if exposed(u, v) {
                                    distinct |= !on_face(u, v);
                                } else if bridged || i == 0 || i == 2 * gap {
                                    return false;
                                } else {
                                    bridged = true;
                                }
                            }
                            distinct
                        };
                        if split(apex, center - gap, 0, 1)
                            || (center - gap..=center + gap).any(|y| split(apex - gap, y, 1, 0))
                        {
                            return Ok(TargetSelection::Ambiguous);
                        }
                    }
                    if (by + gap..bottom - gap).all(|y| on_face(apex, y)) {
                        covered_center = Some(cy);
                    }
                }
                // Require the colored surface itself to reach the screen edge.
                // A bounding box touching it may include a shadow or a sign.
                let cropped = colored && near.is_none();
                if cropped || (wb.is_white_block && far.abs_diff(apex) > gap && row < by + bh
                    && (shortened || (paired && (extended || !visible(apex, row)))))
                {
                    // The visible flank must extend at least as far as the cropped
                    // one, and its projected front must meet a solid side wall.
                    if cropped && (reach < flank || !closed
                        || bg_dist(roof_pixel(apex, bottom + gap), row_bg_bgr_at(frame, row_bg, bottom + gap)) <= 6)
                    {
                        return Ok(TargetSelection::Ambiguous);
                    }
                    roof_y = Some(if closed {
                        roof_midpoint(apex, chosen.top_y, bottom, ink, cropped)
                    } else {
                        // A curved front can hide the tip. Off axis, require both corners,
                        // a continuous lower slope and solid pixels down the center.
                        let inward = |d| if left { far + d } else { far - d };
                        let half = far.abs_diff(apex) / 2;
                        let supported = (mid - (piece.y - dx.abs() * slope)).abs() <= gap as f64
                            || (paired && half > gap && bottom < by + bh
                                && (row..=bottom).all(|y| visible(apex, y))
                                && (gap..=half).all(|d| {
                                    let y = (mid + d as f64 * slope).round() as usize;
                                    let x = inward(d);
                                    lower_edge(x, y) && visible(x, y + gap)
                                }));
                        if !supported || !on_face(inward(gap), row) {
                            return Ok(TargetSelection::Ambiguous);
                        }
                        mid
                    });
                }
            }
        }
        // A trimmed rim only corroborates a local ink core, not a remote highlight.
        let allow_bright = !wb.is_white_block && !trimmed;
        if allow_bright {
            // B5: Streak-aware & adaptive large-block / degenerate radius.
            let scale_area = scale_x * scale_y;
            let mut min_dot_area = (cfg.f("center_dot_min_area") * scale_area).max(1.0);
            let max_dot_area = (cfg.f("center_dot_max_area") * scale_area).max(min_dot_area);
            if streak >= 1 {
                radius *= 1.25;
                min_dot_area *= 0.85;
            }
            if chosen.top_width < cfg.f("center_dot_degenerate_ratio") * width {
                radius = radius.max(cfg.f("center_dot_degenerate_radius_px") * scale_x);
            } else if chosen.bbox[3] as f64 > 0.65 * width || norm_bw > 180.0 {
                radius = radius.max(
                    (0.50 * chosen.top_width.min(width))
                        .min(cfg.f("center_dot_degenerate_radius_px") * scale_x),
                );
            }

            // B4: Vertical / perspective midline gating.
            let ty_est = chosen.top_y + 0.5 * chosen.top_width.min(width) * slope;
            let horiz_lim = (0.45 * chosen.top_width).max(16.0 * scale_x);
            let observed = selected.marker_chord.and_then(|(l, r)| {
                let span = (r - l + 1) as f64;
                let axis_y = piece.y - (chosen.x - piece.x).abs() * slope;
                let probe = Block { top_width: span, ..chosen.clone() };
                (span > chosen.top_width
                    && span <= limit
                    && (chosen.top_y..=chosen.top_y + 0.5 * width * slope).contains(&axis_y)
                    && !classify_white_block(frame, &probe, row_bg, cfg).is_white_block)
                    .then_some((l, r, span, axis_y))
            });
            let valid = |dx: f64, dy: f64, at_axis: bool| {
                let span = if at_axis {
                    let Some((l, r, span, _)) = observed else { return false };
                    if !(l as f64..=r as f64).contains(&dx) {
                        return false;
                    }
                    span
                } else {
                    chosen.top_width.min(width)
                };
                let midline = chosen.top_y + 0.5 * span * slope;
                if (dy - midline).abs() / scale_y > 20.0 {
                    return false;
                }
                if dy < chosen.top_y - 4.0 * scale_y {
                    return false;
                }
                if dy > chosen.top_y + span * slope + 8.0 * scale_y {
                    return false;
                }
                if (dx - chosen.x).abs() > horiz_lim {
                    return false;
                }
                reachable(dx, dy)
            };
            // The rendered landing disc is 18 px wide at reference scale. The jump
            // diagonal must cross that disc on the upper face of the selected block.
            let projected_marker = |x: f64, y: f64, dot_w: i32, dot_h: i32| {
                let rx = 0.5 * f64::from(dot_w);
                let ry = 0.5 * f64::from(dot_h);
                let axis_y = piece.y - (x - piece.x).abs() * slope;
                let projected_radius = ry.hypot(rx * slope);
                // Only a clipped face can use its opposite edge to recover the missing half.
                let edge_depth = match (bx == 0, bx + bw == frame.width) {
                    (true, false) => (width - 1.0 - chosen.x) * slope + projected_radius,
                    (false, true) => (chosen.x - bx as f64) * slope + projected_radius,
                    _ => 0.0,
                };
                let face_depth = (0.5 * width * slope).max(edge_depth);
                marker_size(rx, ry, scale_x, slope)
                    && (y - axis_y).abs() <= projected_radius
                    && (x - chosen.x).abs() <= horiz_lim.min(2.0 * rx)
                    && (chosen.top_y..=chosen.top_y + face_depth).contains(&y)
                    && reachable(x, y)
            };

            // For bright ink compare against both visible ends of the face.
            // The first mask row can sit on either side of a resampled tip.
            let mut marker_y = None;
            if by + 2 * gap <= bottom && bottom + gap < by + bh {
                let ink = roof_pixel(apex, by + gap);
                if bg_dist(roof_pixel(apex, bottom - gap), ink) <= 8
                    && bg_dist(roof_pixel(apex, bottom + gap), ink) > 8
                {
                    let mut first = by + gap;
                    let center = chosen.x.floor() as usize..=chosen.x.ceil() as usize;
                    while first > by.saturating_sub(gap)
                        && center.clone().any(|x| on_roof(x, first - 1, ink, true))
                    {
                        first -= 1;
                    }
                    marker_y = Some(roof_midpoint(apex, first as f64, bottom, ink, true));
                }
            }
            let mut marker = find_target_dot(
                frame,
                &chosen,
                Aim { piece: (piece.x, piece.y), target: (chosen.x, marker_y.unwrap_or(flank_y)) },
                radius,
                min_dot_area,
                max_dot_area,
                ty_est,
                cfg,
                scratch.region,
                scratch.dot_mask,
                observed.map(|(_, _, _, y)| (chosen.x.round() as i32, y.round() as i32)),
                if projected_only { None } else { Some(&valid) },
                &projected_marker,
                &mut diag.dot_candidates,
            );
            // An inset disc can sit off the apex. Reject a displaced print only
            // when both spans below it put the platform center outside the ink.
            let rim = 9.0 * scale_x + 1.0;
            if let Some((x, y, _)) = marker.filter(|m| separate && !at_border && (m.0 - chosen.x).abs() > rim) {
                let row = y.round() as usize;
                let mut spans = Vec::new();
                if row + 2 * gap < by + bh && [row + gap, row + 2 * gap].into_iter().all(|v| {
                    segments_bridged(&block_mask[v * frame.width..][..frame.width], gap, &mut spans);
                    spans.iter().any(|&(l, r)| {
                        let mid = (l + r) as f64 * 0.5;
                        l > 0 && r + 1 < frame.width && (l as f64..=r as f64).contains(&x)
                            && (mid - chosen.x).abs() <= gap as f64 && (mid - x).abs() > rim
                    })
                }) {
                    // Check the fitted column against the unprinted side.
                    let far = if x < chosen.x { apex + gap } else { apex.saturating_sub(gap) };
                    if (row..row + gap).all(|v| {
                        let p = roof_pixel(apex, v);
                        bg_dist(p, row_bg_bgr_at(frame, row_bg, v)) < bg_dist(p, roof_pixel(far, v))
                    }) {
                        return Ok(TargetSelection::Ambiguous);
                    }
                    marker = None;
                }
            }
            if let Some(dot) = marker {
                chosen.y = dot.1;
                if !separate && (selected.tip_isolated || dx > flank) {
                    // A surviving mark on a joined face cannot establish the lower half.
                    let end = (2. * dot.1 - chosen.top_y).round() as usize;
                    let x = dot.0.round() as usize;
                    if end >= by + bh
                        || (dot.1.round() as usize..end)
                            .any(|y| (y..=y + 1).all(|r| background(roof_pixel(x, r), r)))
                    {
                        return Ok(TargetSelection::Ambiguous);
                    }
                }
                if selected.tip_isolated {
                    // A residual arc can pull the centroid away from a gap.
                    // Check the strip between the face midpoint and the mark.
                    let mid = marker_y.unwrap_or(dot.1);
                    let mut core = mid.min(dot.1).round() as usize..=mid.max(dot.1).round() as usize;
                    let min_value = cfg.f("center_dot_val_min");
                    if core.any(|y| roof_pixel(apex, y).iter().any(|&v| f64::from(v) < min_value))
                        || !landing_supported(frame, row_bg, &chosen, axis_y)
                    {
                        return Ok(TargetSelection::Ambiguous);
                    }
                }
                chosen.x = dot.0;
                chosen.dot = Some(dot);
            }
        }

        if joined && roof_y.is_none() && chosen.dot.is_none()
            && by + 2 * gap <= bottom && bottom + gap < frame.height
        {
            // A printed stripe changes color. Only a break exposes the background.
            // Check before refitting so a blended rim cannot restore the old aim.
            if (by + gap..=bottom - gap).any(|y| background(roof_pixel(apex, y), y)) {
                return Ok(TargetSelection::Ambiguous);
            }
            let far = if piece.x < chosen.x { bx + bw - 1 - gap } else { bx + gap };
            let ink = roof_pixel(apex, bottom - gap);
            let front = roof_pixel(apex, bottom + gap);
            if bg_dist(roof_pixel(far, flank_y.round() as usize), ink) <= 8
                && !background(front, bottom + gap) && (0..3).all(|c| front[c] < ink[c])
            {
                roof_y = Some(roof_midpoint(apex, chosen.top_y, bottom, ink, false));
            }
        }
        if let Some(y) = roof_y.filter(|_| chosen.dot.is_none()) {
            if !reachable(chosen.x, y) {
                return Ok(TargetSelection::Ambiguous);
            }
            chosen.y = y;
            chosen.top_width = 2. * (y - chosen.top_y) / slope;
        }
        // A neutral disc on a pale top can be darker than the surface.
        // On a saturated one the brightest channel may not change at all.
        let x = chosen.x.round() as usize;
        // Project the measured face center onto the jump line. Sampling the
        // diagonal at the apex's x instead overstates the distance to the line.
        let probe = match covered_center {
            Some(cy) if (axis_y - cy).abs() < (chosen.y - cy).abs() => {
                let ((ux, uy), along, _) = axis_components(chosen.x - piece.x, cy - piece.y, slope);
                (piece.x + ux * along, piece.y + uy * along)
            }
            _ => (chosen.x, chosen.y),
        };
        let y = probe.1.round() as usize;
        let pad = 2 * gap;
        if !needs_marker && chosen.dot.is_none() && x > pad && x + pad + 1 < frame.width
            && y >= pad + gap && y + pad + gap < frame.height
        {
            let face = median(x - pad, y - gap);
            // At a covered corner the fit can sample the pawn's shadow.
            // Check the same four patches at the actual ink row instead.
            let uniform = |y: usize| [x - pad, x + pad].into_iter().all(|u| {
                [y - gap, y + gap].into_iter().all(|v| {
                    let sample = median(u, v);
                    bg_dist(sample, face) <= 8 && sample != [245; 3]
                })
            });
            let saturated = face.iter().any(|&p| p >= 245)
                && f64::from(hsv_sat_255(face)) >= cfg.f("block_hue_sat_min");
            if (!allow_bright || saturated) && (covered_center.is_some() || uniform(y)) {
                let blend_floor = allow_bright.then(|| *face.iter().min().unwrap());
                let ink = DotInk::OnFace { blend_floor };
                let query = DotQuery { cx: chosen.x, cy: probe.1, radius: radius.min(18. * scale_x), ink };
                let accept = |u: f64, v: f64| {
                    let (col, row) = (u.round() as usize, v.round() as usize);
                    // On pale faces a printed band can border a grey ellipse.
                    // The plain surface must continue past both ends of the disc.
                    (u - probe.0).hypot(v - probe.1) <= gap as f64 && reachable(u, v)
                        && covered_center.is_none_or(|cy| {
                            (u - chosen.x).hypot(v - cy) <= gap as f64 && uniform(row)
                        })
                        && bg_dist(pixel(col, row), [245; 3]) <= 8
                        && (!wb.is_white_block || (gap + 1..=pad).all(|d| {
                            [row - d, row + d].into_iter().all(|v| bg_dist(median(col, v), face) <= 8)
                        }))
                };
                if let Some(dot) = find_dot_if(frame, query, cfg, scratch.region, scratch.dot_mask, accept)?
                    .filter(|_| landing_supported(frame, row_bg, &chosen, axis_y))
                {
                    (chosen.x, chosen.y, chosen.dot) = (dot.0, dot.1, Some(dot));
                }
            }
        }
        // Locate the narrow neck once. The stem widens into its own shadow,
        // so check for sky between solid rows down to the base of the block.
        let x = chosen.x.round() as usize;
        let r = gap / 2;
        if model == "ellipse" && bh > bw && wb.is_white_block && x > pad && x + pad + 1 < frame.width
            && bottom >= r && bottom + pad + r <= by + bh
        {
            let neck = (bottom..bottom + pad).find(|&y| {
                [x - pad, x + pad].into_iter().all(|u| background(median(u, y), y))
            });
            let cols = [x - gap, x, x + gap];
            let solid = |v| cols.into_iter().all(|u| neutral(median(u, v)));
            if neck.is_some_and(|start| (start..by + bh - r).any(|y| {
                let supported = |d: usize| solid(y - d) && solid(y + d);
                cols.into_iter().all(|u| through_stem(median(u, y), y))
                    // A shorter span needs an unbroken gap, not isolated flecks.
                    && (supported(r) || (x - gap..=x + gap).all(|u| background(median(u, y), y))
                        && (1..r).any(supported))
            })) {
                return Ok(TargetSelection::Ambiguous);
            }
        }
    }
    if needs_marker && chosen.dot.is_none() {
        // A clipped rim can leave a tip too narrow to overhang the near flank.
        // Only test the rings if that flank falls short of the projected center.
        let clipped_rim = selected.degenerate && !selected.tip_isolated
            && flank_y + (gap as f64) < axis_y;
        if (one_sided || clipped_rim) && bh > bw && !missing_tip {
            let roi = [apex as i32 - bw as i32, by as i32 - gap as i32, 2 * bw as i32, bh as i32];
            if let Some(ring) = crate::special_blocks::refine_silver_pillar(frame, row_bg, piece, &chosen, roi, cfg)
                .filter(|r| !r.obscured && points_close((r.x, r.y), (chosen.x, axis_y), gap as f64)
                    && (r.top_y - chosen.top_y).abs() <= gap as f64)
            {
                diag.special_kind = Some(ring.kind);
                diag.top_face_model = "special";
                diag.contour_pts = ring.contour;
                return Ok(TargetSelection::SilverPillar(Block {
                    x: ring.x, y: ring.y, top_y: ring.top_y, top_width: ring.top_width, ..chosen
                }));
            }
        }
        return Ok(TargetSelection::Ambiguous);
    }
    // A lifted block exposes the ground shadow below its lower corner. On
    // joined platforms two overlapping shadows multiply their attenuation.
    let center = chosen.x.round() as usize;
    let shared = (bx as f64..(bx + bw) as f64).contains(&piece.x);
    let raised = if shared { axis_y - chosen.y > gap as f64 } else { bh > bw };
    if diamond && chosen.dot.is_none() && raised && center >= bx + gap && center + gap < bx + bw {
        let edge = |x| {
            let bg = |y| row_bg_bgr_at(frame, row_bg, y);
            let mix = |y| shadow_mix(pixel(x, y), bg(y));
            let shade = |y, overlap| {
                let (a, error) = mix(y);
                let level = if overlap { a.sqrt() } else { a };
                error <= 9. && (0.62..=0.78).contains(&level)
            };
            let mut rows = chosen.y.round() as usize..by + bh;
            let base = if shared {
                // A second block may continue below this one. Require the
                // colored wall, overlap and single shadow to be contiguous.
                let y = rows.find(|&v| shade(v, true))?;
                if mix(y.checked_sub(2)?).1 <= 14.
                    || !rows.skip_while(|&v| shade(v, true)).take(2).any(|v| shade(v, false))
                {
                    return None;
                }
                y - 1
            } else {
                rows.rfind(|&y| solid_sidewall(pixel(x, y), bg(y)))?
            };
            // Leave one blended row at the lower edge.
            if base + 1 + gap >= by + bh {
                return None;
            }
            let count = (base + 2..=base + 1 + gap).filter(|&y| shade(y, shared)).count();
            Some((base, count))
        };
        let samples = [center - gap, center, center + gap].map(edge);
        if let [Some((l, left)), Some((c, middle)), Some((r, right))] = samples {
            // Permit one mixed pixel over the three strips together.
            if l.max(r) < c && c - l.min(r) <= gap && left + middle + right + 1 >= 3 * gap {
                return Ok(TargetSelection::Ambiguous);
            }
        }
    }
    Ok(TargetSelection::Found {
        block: chosen,
        strict: chosen_strict,
    })
}

fn ring_tint(p: [u8; 3], bg: [u8; 3]) -> bool {
    let span = bg_dist(bg, [255; 3]);
    let lift = bg_dist(p, bg);
    lift > 2 && lift < span && 8 * lift >= span
        && p.into_iter().zip(bg).all(|(v, b)| {
            v > b && (i32::from(v - b) * span - i32::from(255 - b) * lift).abs() <= 2 * span
        })
}

// A white pulse can join the pawn to a second face and truncate its fitted edges.
// Look for a curved band of brightened sky on the unobstructed side of the pawn.
fn visible_ring(frame: &Frame, row_bg: &[u8], piece: &Piece, target_x: f64, gap: usize) -> bool {
    let x = piece.x.round() as usize;
    let y = piece.y.round() as usize;
    if x >= frame.width || y < gap || y + gap >= frame.height {
        return false;
    }
    let left = target_x > piece.x;
    let reach = if left { x + 1 } else { frame.width - x };
    let band = |row| {
        let bg = row_bg_bgr_at(frame, row_bg, row);
        let pixel = |d| frame.bgr.as_chunks::<3>().0[row * frame.width + if left { x - d } else { x + d }];
        let sky = |d| bg_dist(pixel(d), bg) <= 2;
        let mut n = 0;
        for d in (1..reach).rev() {
            if ring_tint(pixel(d), bg) {
                n += 1;
            } else {
                // Each edge may have one antialiased pixel.
                let far = d + n + 1;
                if n >= gap && far + 1 < reach && (sky(d) || sky(d - 1)) && (sky(far) || sky(far + 1)) {
                    return Some((d, far));
                }
                n = 0;
            }
        }
        None
    };
    band(y - gap).zip(band(y + gap)).is_some_and(|((a, b), (c, d))| {
        a >= c && b >= d && (a, b) != (c, d) && a - c <= gap && b - d <= gap
    })
}

/// R4 (D1): Pre-jump combo ripple ring dissipation score in [0.0, 1.0].
#[allow(dead_code)]
pub(crate) fn ripple_ring_score(
    prev_frame: Option<&Frame>,
    curr_frame: &Frame,
    piece: &Piece,
    target: Option<&Block>,
    row_bg: &[u8],
    slope: f64,
) -> f64 {
    if !curr_frame.valid() {
        return 0.0;
    }
    let w = curr_frame.width;
    let h = curr_frame.height;
    let scale_x = w as f64 / 553.0;
    let slope = slope.max(0.2);
    let curr_px = curr_frame.bgr.as_chunks::<3>().0;
    let prev_px = prev_frame
        .filter(|pf| pf.valid() && pf.width == w && pf.height == h)
        .map(|pf| pf.bgr.as_chunks::<3>().0);

    let [px0, py0, pw, ph] = piece.bbox;
    let p_x0 = (px0 - 2) as f64;
    let p_y0 = (py0 - 2) as f64;
    let p_x1 = (px0 + pw + 2) as f64;
    let p_y1 = (py0 + ph + 2) as f64;

    let value = |p: [u8; 3]| p[0].max(p[1]).max(p[2]);
    let is_bright_neutral = |p, bg| {
        value(p) >= 232 && hsv_sat_255(p) <= 22 && bg_dist(p, bg) >= 12
    };

    let tgt_dir = target.map(|t| {
        let dx = t.x - piece.x;
        let dy = t.y - piece.y;
        let n = dx.hypot(dy).max(1.0);
        (dx / n, dy / n)
    });

    let mut max_score = 0.0f64;
    const N_ANG: usize = 36;
    let directions: [_; N_ANG] = std::array::from_fn(|k| {
        let theta = std::f64::consts::TAU * (k as f64) / (N_ANG as f64);
        (theta.cos(), theta.sin())
    });
    for r_base in (24..=128).step_by(4) {
        let rx = r_base as f64 * scale_x;
        let ry = rx * slope;
        let mut valid_samples = 0usize;
        let mut static_hits = 0usize;
        let mut temporal_hits = 0usize;
        let mut sector_valid = 0usize;
        let mut sector_hits = 0usize;
        let mut facing_hit = false;

        for &(ca, sa) in &directions {
            let fx = piece.x + rx * ca;
            let fy = piece.y + ry * sa;
            if fx < 1.0 || fy < 1.0 || fx >= (w - 1) as f64 || fy >= (h - 1) as f64 {
                continue;
            }
            if (p_x0..=p_x1).contains(&fx) && (p_y0..=p_y1).contains(&fy) {
                continue;
            }
            let xi = fx.round() as usize;
            let yi = fy.round() as usize;
            if xi >= w || yi >= h {
                continue;
            }
            valid_samples += 1;

            let p = curr_px[yi * w + xi];
            let bg = row_bg_bgr_at(curr_frame, row_bg, yi);
            let radial = |r: f64| {
                let x = (piece.x + r * ca).round() as isize;
                let y = (piece.y + r * slope * sa).round() as isize;
                if x < 0 || y < 0 || x as usize >= w || y as usize >= h {
                    return None;
                }
                Some((curr_px[y as usize * w + x as usize], row_bg_bgr_at(curr_frame, row_bg, y as usize)))
            };
            let bright = is_bright_neutral(p, bg);
            let is_arc = bright && [-6., 6.].into_iter().any(|dr| {
                radial(rx + dr * scale_x).is_none_or(|(q, sky)| !is_bright_neutral(q, sky))
            });
            // A wide, translucent ring mixes the local sky with white. Check
            // the same opacity in all channels and a return to sky on this ray.
            let glow = !bright && ring_tint(p, bg)
                && [rx - rx / 3., rx + rx / 3.].into_iter().any(|r| {
                    radial(r).is_some_and(|(q, sky)| bg_dist(q, sky) <= 2)
                });
            // A broad tint needs support around the ellipse, not just in one sector.
            static_hits += usize::from(is_arc || glow);

            let is_temporal = prev_px.is_some_and(|prev| {
                value(p) >= 220 && hsv_sat_255(p) <= 25
                    && value(p).abs_diff(value(prev[yi * w + xi])) >= 22
            });
            temporal_hits += usize::from(is_temporal);

            if let Some((tx_u, ty_u)) = tgt_dir {
                let dot = ca * tx_u + (sa * slope) * ty_u;
                if dot >= 0.3 {
                    sector_valid += 1;
                    if is_arc || is_temporal {
                        sector_hits += 1;
                        // A fixed highlight below the pawn can lie inside the sector.
                        facing_hit |= is_temporal || (yi as f64 - piece.y.round()) * ty_u >= 0.;
                    }
                }
            }
        }

        if valid_samples >= 8 {
            let static_ratio = static_hits as f64 / valid_samples as f64;
            let temporal_ratio = temporal_hits as f64 / valid_samples as f64;
            let sector_ratio = if sector_valid >= 4 && facing_hit {
                sector_hits as f64 / sector_valid as f64
            } else {
                0.0
            };
            max_score = max_score.max(static_ratio).max(temporal_ratio).max(sector_ratio);
            if max_score == 1.0 {
                return max_score;
            }
        }
    }
    max_score
}

fn piece_templates() -> Result<Vec<crate::template::PieceTemplate>, String> {
    use std::{ffi::OsStr, fs, io::ErrorKind};
    let dir = crate::asset_dir().join("templates");
    let entries = match fs::read_dir(&dir) {
        Ok(entries) => entries,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(format!("{}: {e}", dir.display())),
    };
    let mut paths = Vec::new();
    for entry in entries {
        let path = entry.map_err(|e| e.to_string())?.path();
        let png = path
            .extension()
            .and_then(OsStr::to_str)
            .is_some_and(|s| s.eq_ignore_ascii_case("png"));
        if png
            && path
                .file_stem()
                .and_then(OsStr::to_str)
                .is_some_and(|s| s.to_ascii_lowercase().starts_with("piece"))
        {
            paths.push(path);
        }
    }
    paths.sort_by_key(|p| p.as_os_str().to_string_lossy().to_ascii_lowercase());
    let mut templates = Vec::new();
    for path in paths {
        // The source loader skips unreadable PNGs and keeps the other templates.
        if let Ok(template) = Frame::read(&path) {
            check_frame(&template)?;
            templates
                .extend(crate::template::PieceTemplate::new(template).map_err(|e| e.to_string())?);
        }
    }
    Ok(templates)
}

fn template_score(
    frame: &Frame,
    bbox: [i32; 4],
    templates: &[crate::template::PieceTemplate],
) -> Result<f64, String> {
    if bbox[2].min(bbox[3]) < 6 {
        return Ok(0.0);
    }
    let mut best: f64 = 0.0;
    for tpl in templates {
        let score = crate::template::score(frame, bbox, tpl).map_err(|e| e.to_string())?;
        best = best.max(score);
    }
    Ok(best)
}

fn template_scan(frame: &Frame, tpl: &Frame, cfg: &Config) -> Result<Option<Piece>, String> {
    let first_foot = (cfg.f("piece_min_y_ratio") * frame.height as f64).ceil() as usize;
    let top =
        ((0.30 * frame.height as f64) as usize).max(first_foot.saturating_sub(tpl.height - 1));
    if tpl.height > frame.height.saturating_sub(top) || tpl.width >= frame.width {
        return Ok(None);
    }
    let (x, y, score) = crate::template::scan(frame, top, tpl).map_err(|e| e.to_string())?;
    let foot_bottom_y = (y + tpl.height as i32) as f64;
    let contact_offset_px = cfg.f("piece_anchor_dy_ratio").abs() * frame.height as f64;
    if score < cfg.f("piece_scan_min_score") {
        return Ok(None);
    }
    Ok(Some(Piece {
        x: x as f64 + tpl.width as f64 / 2.0,
        y: foot_bottom_y - contact_offset_px,
        bbox: [x, y, tpl.width as i32, tpl.height as i32],
        area: (tpl.width * tpl.height) as i32,
        tpl_score: score,
        source: "legacy",
        shape_score: 0.0,
    }))
}

fn accept_skin(
    m: crate::skin::SkinMatch,
    stride: usize,
    contact_offset_px: f64,
    pm: &mut [u8],
    bm: &mut [u8],
) -> Piece {
    let (x, y, w, h) = m.bbox;
    for (dy, row) in m.mask.chunks_exact(w).enumerate() {
        let start = (y + dy) * stride + x;
        for (dst, &pixel) in pm[start..start + w].iter_mut().zip(row) {
            *dst |= pixel;
        }
    }
    for (px, py) in m.support_points {
        bm[py * stride + px] = 255;
    }
    Piece {
        x: m.x,
        y: m.y - contact_offset_px,
        bbox: [x as i32, y as i32, w as i32, h as i32],
        area: m.mask.iter().filter(|p| **p != 0).count() as i32,
        tpl_score: 0.0,
        source: "skin-shape",
        shape_score: m.score,
    }
}

// Keep the two edges separate. A change along just one side of a stationary
// object can shift every row midpoint without any camera motion.
const BOTTLE_ROWS: usize = 11;

#[derive(Clone, Copy)]
struct BottleView {
    aim: Aim,
    edges: Option<[[f64; BOTTLE_ROWS * 2]; 2]>,
}

impl BottleView {
    fn new(frame: &Frame, bg: &[u8], p: &Piece, b: &Block) -> Self {
        let profile = |x: f64, y: f64, width: f64| {
            let (cx, cy) = (x.round() as usize, y.round() as usize);
            let radius = (width / 2.).ceil() as usize + 3;
            let pixels = frame.bgr.as_chunks::<3>().0;
            let mut edges = [0.; BOTTLE_ROWS * 2];
            for (i, pair) in edges.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                let y = cy.checked_sub(BOTTLE_ROWS / 2)? + i;
                let start = y * frame.width;
                let row = pixels.get(start..start + frame.width)?;
                let band = row.get(cx.checked_sub(radius)?..=cx + radius)?;
                let sky = row_bg_bgr_at(frame, bg, y);
                let contrast = |&pixel: &[u8; 3]| f64::from(bg_dist(pixel, sky));
                // Interpolate each edge at half contrast. Background noise outside
                // the edges must not shift the center of a stationary object.
                let half = band.iter().map(contrast).fold(0., f64::max) * 0.5;
                let inside = |pixel: &[u8; 3]| contrast(pixel) >= half;
                let left = band.iter().position(inside)?;
                let right = band.iter().rposition(inside)?;
                let edge = |inner: usize, outer: usize| {
                    let a = contrast(&band[inner]);
                    let t = (a - half) / (a - contrast(band.get(outer)?));
                    Some((cx - radius + inner) as f64 + t * (outer as f64 - inner as f64))
                };
                pair[0] = edge(left, left.checked_sub(1)?)?;
                pair[1] = edge(right, right + 1)?;
            }
            Some(edges)
        };
        let head = profile(p.x, f64::from(p.bbox[1] + p.bbox[3] / 7), f64::from(p.bbox[2]));
        let lid = profile(b.x, b.y, b.top_width);
        Self {
            aim: Aim { piece: (p.x, p.y), target: (b.x, b.y) },
            edges: head.zip(lid).map(|(h, l)| [h, l]),
        }
    }

    fn moved_with(&self, old: Self, cfg: &Config) -> bool {
        let aim = self.aim;
        if !aim.confirmed(Some(old.aim), cfg) || !aim.vector_stable(old.aim, 1.) {
            return false;
        }
        let pawn_still = points_close(aim.piece, old.aim.piece, 0.5);
        let lid_still = points_close(aim.target, old.aim.target, 0.5);
        if pawn_still && lid_still {
            let Some((edges, prior)) = self.edges.zip(old.edges) else { return false };
            let [head, lid] = [0, 1].map(|i| {
                let mut dx: [f64; BOTTLE_ROWS * 2] = std::array::from_fn(|j| edges[i][j] - prior[i][j]);
                let shift = median_f64(&mut dx).unwrap();
                // An even split between moving and stationary edges is insufficient.
                if dx.iter().filter(|&&d| d * shift > 0.).count() > BOTTLE_ROWS { shift } else { 0. }
            });
            let smaller = head.abs().min(lid.abs());
            return smaller >= 1. / 32.
                && head.abs().max(lid.abs()) <= 0.5
                && (head - lid).abs() <= smaller;
        }
        let old = old.aim;
        let pawn = (aim.piece.0 - old.piece.0, aim.piece.1 - old.piece.1);
        let lid = (aim.target.0 - old.target.0, aim.target.1 - old.target.1);
        !pawn_still && !lid_still && pawn.0 * lid.0 + pawn.1 * lid.1 > 0.5
    }
}

pub struct Vision {
    cfg: Config,
    pub masks: crate::masks::Masks,
    templates: Vec<crate::template::PieceTemplate>,
    prior: Option<Piece>,
    unmarked_bottle: Option<BottleView>,
    streak: i32,
    last_target_diag: Option<TargetDiagnostics>,
    region_scratch: RegionScratch,
    face_mask: Vec<u8>,
    dot_mask: Vec<u8>,
    piece_bits: Vec<u64>,
    block_bits: Vec<u64>,
    outline_frame: Frame,
    skin_scratch: crate::skin::SkinScratch,
}

impl Vision {
    pub fn new(cfg: &Config, backend: &str) -> Result<Self, String> {
        #[cfg(not(test))]
        {
            let threads_cfg = cfg.i("cv2_threads");
            let threads = if threads_cfg <= 0 {
                1
            } else {
                threads_cfg as i32
            };
            let _ = crate::screen::configure_opencv_threads(threads);
        }
        let mut masks = crate::masks::Masks::new(cfg, backend);
        let mut skin_scratch = crate::skin::SkinScratch::default();
        skin_scratch.set_shared_pool(masks.shared_pool());
        Ok(Self {
            cfg: cfg.clone(),
            masks,
            templates: piece_templates()?,
            prior: None,
            unmarked_bottle: None,
            streak: 0,
            last_target_diag: None,
            region_scratch: RegionScratch::default(),
            face_mask: Vec::new(),
            dot_mask: Vec::new(),
            piece_bits: Vec::new(),
            block_bits: Vec::new(),
            outline_frame: Frame {
                width: 0,
                height: 0,
                bgr: Vec::new(),
            },
            skin_scratch,
        })
    }

    pub fn backend(&self) -> &str {
        self.masks.backend()
    }

    #[allow(dead_code)]
    pub(crate) fn set_streak(&mut self, streak: i32) {
        self.streak = streak;
    }

    pub fn last_target_bonus_points(&self) -> Option<i32> {
        self.last_target_diag.as_ref()?.special_kind?.bonus_points()
    }

    #[allow(dead_code)]
    pub fn last_target_diag(&self) -> Option<&TargetDiagnostics> {
        self.last_target_diag.as_ref()
    }

    pub(crate) fn shared_pool(&mut self) -> Option<std::sync::Arc<crate::screen::WorkPool>> {
        self.masks.shared_pool()
    }

    pub fn reset_prior(&mut self) {
        self.unmarked_bottle = None;
        self.retry_piece();
    }

    pub(crate) fn retry_piece(&mut self) {
        self.prior = None;
    }

    pub fn detect(&mut self, frame: &Frame) -> Result<Detection, String> {
        self.detect_frame(frame, true, false)
    }

    pub fn detect_piece_only(&mut self, frame: &Frame) -> Result<Detection, String> {
        self.detect_frame(frame, false, false)
    }

    pub(crate) fn detect_with_outline_cleaned(
        &mut self,
        frame: &Frame,
        outline_cleaned: bool,
    ) -> Result<Detection, String> {
        self.detect_frame(frame, true, outline_cleaned)
    }

    pub(crate) fn detect_into_with_outline_cleaned(
        &mut self,
        frame: &Frame,
        outline_cleaned: bool,
        out: &mut Detection,
    ) -> Result<(), String> {
        self.detect_frame_into(frame, true, outline_cleaned, out)
    }

    fn detect_frame(
        &mut self,
        frame: &Frame,
        want_target: bool,
        outline_cleaned: bool,
    ) -> Result<Detection, String> {
        let mut out = Detection::default();
        self.detect_frame_into(frame, want_target, outline_cleaned, &mut out)?;
        Ok(out)
    }

    pub(crate) fn detect_frame_into(
        &mut self,
        frame: &Frame,
        want_target: bool,
        outline_cleaned: bool,
        out: &mut Detection,
    ) -> Result<(), String> {
        check_frame(frame)?;
        self.last_target_diag = None;
        // Direct callers also supply native-size frames that never enter the resizer.
        let (source, border) = match (!outline_cleaned).then(|| frame.capture_outline()).flatten() {
            Some([0, 0, top, bottom]) if self.masks.is_cpu_only_path() => (frame, [top, bottom]),
            Some(outline) => {
                frame.clean_capture_outline_into(outline, &mut self.outline_frame);
                (&self.outline_frame, [0, 0])
            }
            None => (frame, [0, 0]),
        };
        self.masks.compute_into_tb(
            source,
            border,
            &mut out.piece_mask,
            &mut out.block_mask,
            &mut out.row_bg,
        )?;
        let expected = frame.width * frame.height;
        if out.piece_mask.len() != expected || out.block_mask.len() != expected {
            return Err("Mask dimensions differ from the BGR frame".into());
        }
        let parts = Mask::from_pixels_into(&out.piece_mask, frame.width, frame.height, &mut self.piece_bits)
            .piece_with(&mut self.region_scratch);
        let piece = self.find_piece(frame, &parts, &mut out.piece_mask, &mut out.block_mask);
        parts.recycle(&mut self.piece_bits);
        out.piece = piece?;
        out.target = None;
        out.ambiguous_target = false;
        if want_target {
            self.complete_target(frame, out)?;
        }
        if let Some(p) = &out.piece {
            self.prior = Some(p.clone());
        }
        Ok(())
    }

    /// Complete a piece-only detection from this same frame.
    pub(crate) fn complete_target(
        &mut self,
        frame: &Frame,
        d: &mut Detection,
    ) -> Result<(), String> {
        self.last_target_diag = None;
        let prior_lid = self.unmarked_bottle.take();
        if let Some(p) = &d.piece {
            let row_bg = &d.row_bg;
            let mut diag = TargetDiagnostics::default();
            let mut scratch = TargetScratch {
                region: &mut self.region_scratch,
                face_mask: &mut self.face_mask,
                dot_mask: &mut self.dot_mask,
                piece_bits: &mut self.piece_bits,
                block_bits: &mut self.block_bits,
            };
            let selection = find_target(
                frame,
                &d.block_mask,
                p,
                &d.piece_mask,
                row_bg,
                self.streak,
                &self.cfg,
                &mut scratch,
                &mut diag,
            )?;
            let top_y = (self.cfg.f("top_bar_ratio") * frame.height as f64).ceil() as i32;
            let foot_bottom_y = if p.bbox[3] > 0 {
                f64::from(p.bbox[1] + p.bbox[3])
            } else {
                p.y
            };
            let max_y = (foot_bottom_y - self.cfg.f("target_min_up_ratio") * frame.height as f64)
                .floor()
                .max(0.0) as i32;
            let x0 = (frame.width * 3 / 100) as i32;
            let search_roi = [
                x0,
                top_y,
                (frame.width as i32 - 2 * x0).max(8),
                (max_y - top_y).max(8),
            ];
            match selection {
                _ if prior_lid.is_some_and(|old| {
                    let same_board = points_close(old.aim.piece, (p.x, p.y), self.cfg.f("settle_anchor_tol_px"));
                    let lid = match &selection {
                        TargetSelection::UnmarkedBottle(block) => Some(block),
                        TargetSelection::Found { block, .. }
                            if diag.special_kind == Some(crate::special_blocks::SpecialKind::MedicineBottle) => Some(block),
                        _ => None,
                    };
                    same_board && !lid.is_some_and(|b| {
                        points_close(old.aim.target, (b.x, b.y), self.cfg.f("target_consistency_px"))
                    })
                }) => {
                    // On the same board another object cannot replace the obscured cap.
                    self.unmarked_bottle = prior_lid;
                    d.ambiguous_target = true;
                    d.target = None;
                }
                TargetSelection::UnmarkedBottle(block) => {
                    // A single erased marker can be pixel-identical to an unmarked lid.
                    let view = BottleView::new(frame, row_bg, p, &block);
                    let corroborated = prior_lid.is_some_and(|old| view.moved_with(old, &self.cfg));
                    self.unmarked_bottle = if corroborated { prior_lid } else { Some(view) };
                    d.ambiguous_target = !corroborated;
                    d.target = corroborated.then_some(block);
                    if corroborated {
                        diag.special_kind = Some(crate::special_blocks::SpecialKind::MedicineBottle);
                        diag.top_face_model = "ellipse";
                    }
                }
                TargetSelection::SilverPillar(block) => d.target = Some(block),
                TargetSelection::Ambiguous => {
                    d.ambiguous_target = true;
                    d.target = None;
                }
                TargetSelection::Missing { detached, pedestal } => {
                    let regions = detached.unwrap_or([Some(search_roi), None]);
                    let special = regions.into_iter().flatten().filter_map(|roi| {
                        let hit = crate::special_blocks::recover_special_target(
                            frame, row_bg, &d.block_mask, p, None, roi, &self.cfg,
                        )?;
                        let [x, y, w, h] = hit.block.bbox;
                        (detached.is_none() || (x >= roi[0] && y >= roi[1]
                            && x + w <= roi[0] + roi[2] && y + h <= roi[1] + roi[3])).then_some(hit)
                    }).min_by(|a, b| b.confidence.total_cmp(&a.confidence));
                    if let Some(spec) = special {
                        diag.special_kind = spec.kind;
                        diag.top_face_model = if spec.kind.is_some() { "special" } else { "center-dot" };
                        diag.contour_pts = spec.contour;
                        d.target = Some(spec.block);
                    } else {
                        d.target = pedestal;
                        if d.target.is_some() {
                            diag.top_face_model = "ellipse";
                        }
                    }
                    d.ambiguous_target = detached.is_some() && d.target.is_none();
                }
                TargetSelection::Found {
                    block: mut chosen,
                    strict: chosen_strict,
                    ..
                } => {
                    d.ambiguous_target = false;
                    let scale_x = frame.width as f64 / 553.0;
                    // Fragment recovery if target is small/fragmented (e.g. single cube sticker/awning stripe).
                    let fragmented = !chosen_strict
                        || chosen.top_width < 20.0 * scale_x
                        || (chosen.bbox[2] as f64)
                            < self.cfg.f("block_min_width_ratio") * frame.width as f64;
                    let mut recovered = false;
                    if fragmented && chosen.dot.is_none() {
                        if let Some(spec) = crate::special_blocks::recover_special_target(
                            frame,
                            row_bg,
                            &d.block_mask,
                            p,
                            Some(&chosen),
                            search_roi,
                            &self.cfg,
                        ) {
                            let [cx, cy, cw, ch] = chosen.bbox;
                            let [sx, sy, sw, sh] = spec.block.bbox;
                            recovered = cx < sx + sw && cx + cw > sx && cy < sy + sh && cy + ch > sy;
                            d.ambiguous_target = recovered && spec.obscured;
                            if recovered && !spec.obscured {
                                diag.special_kind = spec.kind;
                                diag.top_face_model = if spec.kind.is_some() { "special" } else { "center-dot" };
                                diag.contour_pts = spec.contour;
                                chosen = spec.block;
                            }
                        }
                    }
                    if !recovered {
                        if let Some(roof) = crate::special_blocks::detect_wechat_pay(frame, p, &chosen, &self.cfg) {
                            match roof {
                                PaymentRoof::Confirmed(x, y) => {
                                    diag.special_kind = Some(crate::special_blocks::SpecialKind::WeChatPay);
                                    if chosen.dot.is_none() {
                                        (chosen.x, chosen.y) = (x, y);
                                        diag.top_face_model = "special";
                                    }
                                }
                                PaymentRoof::Ordinary(y) => chosen.y = y,
                                PaymentRoof::Obscured => d.ambiguous_target = true,
                            }
                        } else if let Some(refined) = crate::special_blocks::refine_and_classify_target(
                            frame,
                            row_bg,
                            p,
                            &chosen,
                            &self.cfg,
                        ) {
                            d.ambiguous_target = refined.obscured;
                            diag.special_kind = (!refined.obscured).then_some(refined.kind);
                            if !refined.obscured && chosen.dot.is_none()
                                && (refined.kind != crate::special_blocks::SpecialKind::MedicineBottle
                                    || chosen.top_width
                                        < self.cfg.f("low_ratio_gate") * (chosen.bbox[2] as f64))
                                && refined.y < foot_bottom_y - self.cfg.f("target_min_up_ratio") * frame.height as f64
                                && refined.x > 4.0
                                && refined.x < frame.width as f64 - 4.0
                            {
                                chosen.x = refined.x;
                                chosen.y = refined.y;
                                chosen.top_y = refined.top_y;
                                chosen.top_width = refined.top_width;
                                diag.top_face_model = "special";
                                if refined.kind == crate::special_blocks::SpecialKind::VinylRecord {
                                    align_record_marker(frame, p, &mut chosen, &self.cfg, &mut scratch, &mut diag);
                                }
                                if !refined.contour.is_empty() {
                                    diag.contour_pts = refined.contour;
                                }
                            }
                        } else if let Some((face, obscured)) = inset_disc(frame, row_bg, p, &chosen, &self.cfg)
                            .filter(|(face, _)| face.y < f64::from(max_y))
                        {
                            d.ambiguous_target = obscured;
                            if !obscured {
                                chosen = face;
                                align_record_marker(frame, p, &mut chosen, &self.cfg, &mut scratch, &mut diag);
                                diag.top_face_model = "ellipse";
                            }
                        }
                    }
                    d.target = (!d.ambiguous_target).then_some(chosen);
                }
            }
            // Contours fill holes and refinement can move the aim. Check the
            // raw surface around the final point, including marked and bonus tiles.
            if d.target.as_ref().is_some_and(|b| {
                let axis_y = p.y - (b.x - p.x).abs() * self.cfg.f("axis_slope");
                // A recovered marker or a special platform can resolve the fit despite the ring.
                !landing_supported(frame, row_bg, b, axis_y)
                    || (b.dot.is_none() && diag.top_face_model == "diamond"
                        && axis_y - b.y > self.cfg.f("target_consistency_px")
                        && (b.bbox[0] as f64..(b.bbox[0] + b.bbox[2]) as f64).contains(&p.x)
                        && visible_ring(frame, row_bg, p, b.x, scaled_topface_gap(frame.width)))
            }) {
                d.target = None;
                d.ambiguous_target = true;
                diag.special_kind = None;
            }
            self.last_target_diag = Some(diag);
        }
        Ok(())
    }

    fn find_piece(
        &mut self,
        frame: &Frame,
        parts: &crate::regions::PieceRegions,
        pm: &mut [u8],
        bm: &mut [u8],
    ) -> Result<Option<Piece>, String> {
        let (w, h) = (frame.width as f64, frame.height as f64);
        let cfg = &self.cfg;
        let contact_offset_px = cfg.f("piece_anchor_dy_ratio").abs() * h;
        let min_area = cfg.f("piece_min_area_ratio") * (w * h);
        let max_area = cfg.f("piece_max_area_ratio") * (w * h);
        let foot_ratio = cfg.f("piece_min_y_ratio");
        let score_min = cfg.f("piece_template_min_score");
        let auto_skin = cfg.b("piece_skin_shape_enabled");
        let mut candidates = Vec::new();
        let mut horizontal = false;
        for &[x, y, bw, bh, area] in &parts.stats[1..] {
            let foot_bottom_y = (y + bh) as f64;
            if !(min_area..=max_area).contains(&(area as f64)) || foot_bottom_y < foot_ratio * h {
                continue;
            }
            horizontal |= bw as f64 > bh as f64 * 1.25;
            if (bw as f64) < cfg.f("piece_min_width_ratio") * w
                || (bh as f64) < bw as f64 * cfg.f("piece_aspect_min")
                || (y as f64) < cfg.f("top_bar_ratio") * h
                || x <= 1
                || (x + bw) as f64 >= w - 1.0
            {
                continue;
            }
            let bbox = [x, y, bw, bh];
            candidates.push(Piece {
                x: x as f64 + bw as f64 / 2.0,
                y: foot_bottom_y - contact_offset_px,
                bbox,
                area,
                tpl_score: template_score(frame, bbox, &self.templates)?,
                source: "legacy",
                shape_score: 0.0,
            });
        }
        let mut skin = None;
        if auto_skin {
            candidates.retain(|p| p.tpl_score >= score_min);
            if candidates.is_empty() {
                skin = crate::skin::detect_skin_with(
                    frame,
                    Some(bm),
                    foot_ratio,
                    !horizontal,
                    &mut self.skin_scratch,
                );
                if let Some(m) = &skin {
                    let (x, y, bw, bh) = m.bbox;
                    let covered = parts
                        .foreground_in([x as i32, y as i32, bw as i32, bh as i32], &m.mask);
                    let total = m.mask.iter().filter(|p| **p != 0).count().max(1);
                    if (covered as f64) < 0.4 * total as f64 {
                        return Ok(skin.map(|m| {
                            accept_skin(m, frame.width, contact_offset_px, pm, bm)
                        }));
                    }
                } else if horizontal {
                    return Ok(None);
                }
            }
        }
        if candidates.is_empty() || !cfg.b("piece_scan_only_when_needed") {
            let top = (0.30 * frame.height as f64) as i32;
            for tpl in &self.templates {
                // A detached head and a truncated torso can jointly fill a body template.
                // Require the same coverage within one component's overlap with the hit.
                let min_body = 0.4 * (tpl.frame.width * tpl.frame.height) as f64;
                let mut bodies = parts.stats.iter().enumerate().skip(1)
                    .filter(|(_, s)| s[1] + s[3] > top && f64::from(s[4]) >= min_body)
                    .peekable();
                if auto_skin && bodies.peek().is_none() {
                    continue;
                }
                let Some(hit) = template_scan(frame, &tpl.frame, cfg)? else {
                    continue;
                };
                if auto_skin && !bodies.any(|(id, _)| {
                    self.region_scratch.component_overlap(id, hit.bbox) as f64 >= min_body
                }) {
                    continue;
                }
                if let Some(old) = candidates
                    .iter_mut()
                    .find(|p| (p.x - hit.x).hypot(p.y - hit.y) < 0.05 * w)
                {
                    if hit.tpl_score > old.tpl_score {
                        *old = hit;
                    }
                } else {
                    candidates.push(hit);
                }
            }
        }
        if candidates.is_empty() {
            return Ok(skin.map(|m| accept_skin(m, frame.width, contact_offset_px, pm, bm)));
        }
        if !self.templates.is_empty() && candidates.iter().any(|p| p.tpl_score >= score_min) {
            candidates.retain(|p| p.tpl_score >= score_min);
        }
        if let Some(previous) = &self.prior {
            let distance = |p: &Piece| (p.x - previous.x).hypot(p.y - previous.y);
            if let Some(near) = candidates
                .iter()
                .filter(|p| distance(p) <= cfg.f("piece_prior_radius") * w)
                .min_by(|a, b| {
                    b.tpl_score
                        .total_cmp(&a.tpl_score)
                        .then(distance(a).total_cmp(&distance(b)))
                })
            {
                return Ok(Some(near.clone()));
            }
        }
        Ok(candidates.into_iter().min_by(|a, b| {
            b.tpl_score
                .total_cmp(&a.tpl_score)
                .then(b.area.cmp(&a.area))
        }))
    }
}

#[cfg(test)]
mod dark_board_tests {
    use super::*;
    use crate::screen::{Screen, ScreenState};
    use std::path::Path;

    #[test]
    fn dark_background_still_requires_an_exposed_supported_board() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let cfg = Config::default();
        let screen = Screen::new(&root.join("templates"), &cfg).unwrap();
        let mut vision = Vision::new(&cfg, "cpu").unwrap();
        let source = Frame::read(&root.join("tests/fixtures/skin-gold-narrow-pylon.png")).unwrap();
        for tint in [[104, 99, 95], [74, 83, 95]] {
            let mut f = source.clone();
            // The right margin is clear in this fixture. Preserve the HUD and
            // foreground pixels, recolouring only the matching row background.
            for (y, row) in f
                .bgr
                .chunks_exact_mut(f.width * 3)
                .enumerate()
                .skip(f.height * 6 / 100)
            {
                let pixels = row.as_chunks_mut::<3>().0;
                let edge = pixels[f.width - 5];
                let shade = (18 * y / f.height) as u8;
                for (x, pixel) in pixels.iter_mut().enumerate() {
                    let hud = (f.height * 13 / 100..f.height * 24 / 100).contains(&y)
                        && (f.width * 8 / 100..f.width * 80 / 100).contains(&x);
                    if !hud && (0..3).all(|i| pixel[i].abs_diff(edge[i]) <= 8) {
                        *pixel = tint.map(|channel| channel - shade);
                    }
                }
            }
            assert_eq!(screen.state(&f, &cfg).unwrap(), ScreenState::UnknownDark);
            assert_eq!(screen.score(&f, &cfg), Some(3458));
            vision.reset_prior();
            let mut d = vision.detect(&f).unwrap();
            vision.reset_prior();
            let mut sampled = vision.detect_piece_only(&f).unwrap();
            // A score reread may process another frame before target completion.
            let reread = vision.detect(&source).unwrap();
            assert_ne!(sampled.row_bg, reread.row_bg);
            vision.complete_target(&f, &mut sampled).unwrap();
            assert_eq!(sampled.piece_mask, d.piece_mask);
            assert_eq!(sampled.block_mask, d.block_mask);
            assert_eq!(serde_json::json!(sampled.piece), serde_json::json!(d.piece));
            assert_eq!(
                serde_json::json!(sampled.target),
                serde_json::json!(d.target)
            );
            assert_eq!(sampled.ambiguous_target, d.ambiguous_target);
            assert_eq!(screen.dark_board_score(&f, &cfg, &sampled), Some(3458));
            assert!(
                clear_dark_board(&f, &d, &cfg),
                "{tint:?}: {:?} {:?}",
                d.piece,
                d.target
            );

            // A stable overlay in the gap must veto even the previously good pair.
            let mut covered = f.clone();
            for row in covered
                .bgr
                .chunks_exact_mut(f.width * 3)
                .skip(f.height / 2)
                .take(f.height / 12)
            {
                row[f.width * 43 / 100 * 3..f.width * 57 / 100 * 3].fill(38);
            }
            assert!(!clear_dark_board(&covered, &d, &cfg));
            // Preserve both detections, but erase the actual surface under the foot.
            covered = f.clone();
            let pawn = d.piece.as_ref().unwrap();
            for row in covered
                .bgr
                .chunks_exact_mut(f.width * 3)
                .skip(pawn.y as usize + 1)
                .take(pawn.bbox[2] as usize)
            {
                let pixels = row.as_chunks_mut::<3>().0;
                let bg = pixels[f.width * 3 / 100];
                pixels[pawn.bbox[0] as usize..(pawn.bbox[0] + pawn.bbox[2]) as usize].fill(bg);
            }
            assert!(!clear_dark_board(&covered, &d, &cfg));
            covered.bgr.fill(0);
            assert!(!clear_dark_board(&covered, &d, &cfg));
            let black = vision.detect(&covered).unwrap();
            assert!(!clear_dark_board(&covered, &black, &cfg));
            let mut target = d.target.take().unwrap();
            assert!(!clear_dark_board(&f, &d, &cfg));
            let width = target.bbox[2];
            target.bbox[2] = f.width as i32;
            d.target = Some(target);
            assert!(!clear_dark_board(&f, &d, &cfg));
            d.target.as_mut().unwrap().bbox[2] = width;
            d.block_mask.fill(0);
            assert!(!clear_dark_board(&f, &d, &cfg));
        }
    }

    #[test]
    #[ignore = "requires original capture archive in JUMPBOT_CAPTURE_ARCHIVE"]
    fn original_skin_dialog_and_score_cards_never_clear() {
        let root = std::path::PathBuf::from(std::env::var_os("JUMPBOT_CAPTURE_ARCHIVE").unwrap());
        let cfg = Config::default();
        let mut vision = Vision::new(&cfg, "cpu").unwrap();
        for name in [
            "state_now6/probe.png",
            "gameover/probe.png",
            "run_20260930_194646/jump_003_raw.png",
            "run_20261008_214654/jump_379_raw_after.png",
        ] {
            let f = Frame::read(&root.join(name)).unwrap();
            vision.reset_prior();
            let d = vision.detect(&f).unwrap();
            if name == "state_now6/probe.png" {
                assert!(
                    d.piece.is_some() && d.target.is_some(),
                    "dialog exposes both"
                );
            }
            assert!(!clear_dark_board(&f, &d, &cfg), "{name}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn template_scan_ranks_only_positions_with_an_eligible_foot() {
        let flat = Frame {
            width: 4,
            height: 4,
            bgr: [9, 30, 100].repeat(16),
        };
        assert!(crate::template::PieceTemplate::new(flat.clone())
            .unwrap()
            .is_none());
        let mut tpl = flat;
        tpl.bgr[..3].fill(230);
        tpl.bgr[9..12].fill(0);
        let mut frame = Frame {
            width: 24,
            height: 48,
            bgr: vec![125; 24 * 48 * 3],
        };
        for (x, y) in [(2, 15), (13, 21)] {
            for (row, src) in tpl.bgr.as_chunks::<12>().0.iter().enumerate() {
                let start = ((y + row) * frame.width + x) * 3;
                frame.bgr[start..start + 12].copy_from_slice(src);
            }
        }
        // The upper decoy is exact. The lower piece's foot is on the first allowed row.
        frame.bgr[(21 * frame.width + 13) * 3] -= 20;
        let mut cfg = Config::default();
        let found = template_scan(&frame, &tpl, &cfg).unwrap().unwrap();
        assert_eq!(found.bbox, [13, 21, 4, 4]);
        cfg.0["piece_min_y_ratio"] = serde_json::json!(1.0);
        assert!(template_scan(&frame, &tpl, &cfg).unwrap().is_none());
    }

    #[test]
    fn white_cap_requires_a_complete_blended_disc_around_a_flat_ink_core() {
        let cfg = Config::default();
        let slope = cfg.f("axis_slope");
        let (cx, cy) = (20.5, 18.);
        let mut frame = Frame {
            width: 42,
            height: 37,
            bgr: vec![255; 42 * 37 * 3],
        };
        for (i, p) in frame.bgr.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            let (x, y) = ((i % 42) as f64 - cx, (i / 42) as f64 - cy);
            let value = if (x / 8.).hypot(y / 3.5) <= 1. {
                245
            } else if (x * slope).hypot(y) <= 10. * slope {
                248
            } else {
                255
            };
            *p = [value; 3];
        }
        let read = |f: &Frame| {
            find_dot_if(
                f,
                DotQuery {
                    cx,
                    cy,
                    radius: 17.,
                    ink: DotInk::Neutral,
                },
                &cfg,
                &mut RegionScratch::default(),
                &mut Vec::new(),
                |_, _| true,
            )
            .unwrap()
            .map(|(x, y, _)| (x, y))
        };
        assert_eq!(read(&frame), Some((cx, cy)));
        // Keep the exact same ink; remove only the lower antialiased edge.
        for p in frame.bgr[19 * 42 * 3..].as_chunks_mut::<3>().0 {
            if *p == [248; 3] {
                *p = [255; 3];
            }
        }
        assert_eq!(read(&frame), None);
    }

    #[test]
    fn thin_capture_edges_leave_the_gold_piece_and_platform_visible() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../tests/fixtures/skin-gold-play.png");
        let original = Frame::read(&path).unwrap();
        let mut vision = Vision::new(&Config::default(), "cpu").unwrap();
        for (sides, width, color) in [
            ("LTRB", 3, [115, 204, 24]), // QQ green, BGR
            ("LRB", 2, [255; 3]),
            ("L", 1, [0, 0, 255]),
            ("R", 2, [0; 3]),
            ("T", 3, [128, 32, 64]),
            ("B", 3, [128, 32, 64]),
        ] {
            let mut frame = original.clone();
            let (w, h) = (frame.width, frame.height);
            for (i, pixel) in frame.bgr.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                let (x, y) = (i % w, i / w);
                if sides.contains('L') && x < width
                    || sides.contains('R') && x >= w - width
                    || sides.contains('T') && y < width
                    || sides.contains('B') && y >= h - width
                {
                    *pixel = color;
                }
            }
            vision.reset_prior();
            let d = vision.detect(&frame).unwrap();
            let aim = d.aim().expect("aim");
            assert!((aim.piece.0 - 173.).abs() <= 0.5, "{sides} {width}px {color:?}");
            assert!(
                (aim.piece.1 - (645. - 0.01314 * frame.height as f64)).abs() <= 0.5,
                "{sides} {width}px {color:?}: {:?}",
                aim.piece
            );
            assert!(
                (aim.target.0 - 404.5).abs() <= 1.0 && (aim.target.1 - 500.).abs() <= 1.0,
                "{sides} {width}px {color:?}: {:?}",
                aim.target
            );
        }
    }

    #[test]
    fn physical_capture_outline_survives_resizing_and_fixed_toolbars() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../tests/fixtures/skin-gold-play.png");
        let source = Frame::read(&path).unwrap();
        let cfg = Config::default();
        let mut vision = Vision::new(&cfg, "cpu").unwrap();
        let mut recognize = |capture: &Frame| {
            let (frame, rows) = capture.resized_for_recognition(&cfg).unwrap();
            vision.reset_prior();
            let aim = vision.detect(&frame.unwrap()).unwrap().aim().unwrap();
            (aim.piece, aim.target, rows.capture_y(66.))
        };
        for (w, h, bar) in [
            (415, 788, 0),
            (415, 788, 66),
            (830, 1575, 0),
            (830, 1575, 66),
        ] {
            let mut capture = Frame {
                width: w,
                height: h,
                bgr: Vec::with_capacity(w * h * 3),
            };
            for y in 0..h {
                let sy = if y < bar {
                    y
                } else {
                    bar + (y - bar) * (source.height - bar) / (h - bar)
                };
                for x in 0..w {
                    let i = (sy * source.width + x * source.width / w) * 3;
                    capture.bgr.extend_from_slice(&source.bgr[i..i + 3]);
                }
            }
            let expected = recognize(&capture);
            for width in 1..=3 {
                for (i, pixel) in capture.bgr.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                    let (x, y) = (i % w, i / w);
                    if x < width || x >= w - width || y < width || y >= h - width {
                        *pixel = [115, 204, 24];
                    }
                }
                assert_eq!(
                    recognize(&capture),
                    expected,
                    "{w}x{h}, bar={bar}, edge={width}"
                );
            }
        }
    }

    #[test]
    fn nearby_highlight_does_not_override_the_face_center() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../tests/fixtures/skin-gold-red-platform.png");
        let mut frame = Frame::read(&path).unwrap();
        // Replace the center marker with the platform's own dark face colour (no mask hole)
        // and place a vertical off-midline [248; 3] highlight (rejected by B2/B4).
        let face_bgr = {
            let idx = (520 * frame.width + 215) * 3;
            [frame.bgr[idx], frame.bgr[idx + 1], frame.bgr[idx + 2]]
        };
        for y in 526..536 {
            let start = (y * frame.width + 219) * 3;
            for pixel in frame.bgr[start..start + 18 * 3].as_chunks_mut::<3>().0 {
                let v = pixel[0].max(pixel[1]).max(pixel[2]);
                let mn = pixel[0].min(pixel[1]).min(pixel[2]);
                if v >= 220 && v - mn <= 25 {
                    *pixel = face_bgr;
                }
            }
        }
        // Vertical 4x8 highlight (aspect 0.5 < 1.10) below the midline (dy > 20).
        for y in 558..566 {
            let start = (y * frame.width + 206) * 3;
            for pixel in frame.bgr[start..start + 4 * 3].as_chunks_mut::<3>().0 {
                *pixel = [248; 3];
            }
        }
        let mut vision = Vision::new(&Config::default(), "cpu").unwrap();
        let target = vision.detect(&frame).unwrap().target.unwrap();
        assert_eq!(target.dot, None);
        assert!(
            (target.x - 227.5).abs() <= 1.0 && (target.y - 530.5).abs() <= 3.0,
            "got ({}, {})",
            target.x,
            target.y
        );
    }

    #[test]
    fn unmarked_bottle_needs_two_views_of_the_whole_lid_and_body() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/fixtures/bottle-shadow");
        let arriving = Frame::read(&dir.join("unmarked-arriving.png")).unwrap();
        let settled = Frame::read(&dir.join("unmarked-settled.png")).unwrap();
        let mut vision = Vision::new(&Config::default(), "cpu").unwrap();
        for _ in 0..2 {
            let d = vision.detect(&arriving).unwrap();
            assert!(d.ambiguous_target && d.target.is_none());
        }
        for _ in 0..2 {
            let d = vision.detect(&settled).unwrap();
            let lid = d.target.expect("unmarked lid observed as the camera settles");
            assert!(lid.dot.is_none() && (lid.x - 154.76).hypot(lid.y - 490.43) < 1.);
        }
        for (name, [x0, y0, x1, y1]) in [
            ("entire top", [127, 475, 183, 506]),
            ("cut rim", [162, 476, 189, 514]),
            ("gap between lid and labelled body", [128, 509, 181, 516]),
            ("only the labelled body survives", [122, 475, 189, 536]),
        ] {
            let mut covered = settled.clone();
            for y in y0..y1 {
                let row = &mut covered.bgr.as_chunks_mut::<3>().0[y * settled.width..][..settled.width];
                let background = row[43];
                row[x0..x1].fill(background);
            }
            vision.reset_prior();
            vision.detect(&arriving).unwrap();
            for _ in 0..2 {
                let d = vision.detect(&covered).unwrap();
                assert!(d.piece.is_some() && d.target.is_none(), "{name}: {:?}", d.target);
            }
        }
        let mut other = settled.clone();
        for y in 470..600 {
            let row = &mut other.bgr.as_chunks_mut::<3>().0[y * settled.width..][..settled.width];
            let background = row[43];
            row[60..200].fill(background);
        }
        draw_diamond_for_test(&mut other, 272., 555., 45., 0.5774, [64, 133, 211], [45, 95, 160]);
        vision.reset_prior();
        assert!(vision.detect(&other).unwrap().target.is_some());
        vision.reset_prior();
        vision.detect(&arriving).unwrap();
        for _ in 0..2 {
            assert!(vision.detect(&other).unwrap().target.is_none());
        }
        vision.reset_prior();
        assert!(vision.detect(&settled).unwrap().target.is_none());

        // Shift by 1/8 pixel. The lid alone cannot establish camera motion.
        let mut shifted = settled.clone();
        for row in shifted.bgr.chunks_exact_mut(settled.width * 3) {
            for x in (3..row.len()).rev() {
                row[x] = ((7 * u16::from(row[x]) + u16::from(row[x - 3]) + 4) / 8) as u8;
            }
        }
        let mut lid_only = settled.clone();
        for y in 470..600 {
            let band = (y * settled.width + 60) * 3..(y * settled.width + 200) * 3;
            lid_only.bgr[band.clone()].copy_from_slice(&shifted.bgr[band]);
        }
        assert!(vision.detect(&lid_only).unwrap().target.is_none());
        vision.reset_prior();
        assert!(vision.detect(&settled).unwrap().target.is_none());
        let lid = vision.detect(&shifted).unwrap().target.unwrap();
        assert!(lid.dot.is_none() && (lid.x - 154.76).hypot(lid.y - 490.43) < 1.);
    }

    #[test]
    fn a_blended_lid_row_needs_ink_inside_and_white_outside() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../tests/fixtures/bottle-shadow/holdout.png");
        let mut frame = Frame::read(&path).unwrap();
        let mut vision = Vision::new(&Config::default(), "cpu").unwrap();
        let dot = vision.detect(&frame).unwrap().target.unwrap().dot.unwrap();
        // The fixture's vertical transition is 255, 253, 249 from outside in.
        for (outer, edge, inner, intact) in [(255, 252, 249, true), (252, 252, 249, false),
                                             (255, 252, 255, false), (255, 220, 249, false)] {
            for (row, value) in (498..).zip([outer, edge, inner]) {
                frame.bgr.as_chunks_mut::<3>().0[row * frame.width + 388] = [value; 3];
            }
            vision.reset_prior();
            let target = vision.detect(&frame).unwrap().target;
            assert_eq!(target.map(|t| t.dot), intact.then_some(Some(dot)));
        }
    }

    #[test]
    fn bottle_shadow_requires_a_supported_top() {
        let images = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../tests/fixtures/bottle-shadow");
        // The painted disc sits slightly above the white face center. For the
        // unmarked geometry, opposite vertical rim chords give its midpoint.
        for (name, x, mark_y, face_y) in [
            ("development.png", 400usize, 501usize, 503usize),
            ("holdout.png", 393, 505, 507),
            ("wide-shadow.png", 385, 510, 512),
        ] {
            let frame = Frame::read(&images.join(name)).unwrap();
            for dots in [true, false] {
                let y = if dots { mark_y } else { face_y };
                let mut cfg = Config::default();
                if !dots {
                    cfg.0["center_dot_max_offset_px"] = 0.into();
                }
                let mut vision = Vision::new(&cfg, "cpu").unwrap();
                let seen = vision.detect(&frame).unwrap();
                let cap = seen.target.unwrap();
                assert!(cap.area <= cap.bbox[2] * cap.bbox[3], "{name}: area exceeds bounds");
                assert!(
                    !seen.ambiguous_target && cap.dot.is_some() == dots,
                    "{name}, dots={dots}"
                );
                assert!((cap.x - x as f64).hypot(cap.y - y as f64) <= 2.);

                // Keep the bottle and its cast shadow, covering the marker when
                // enabled, or the independently checked bright top when disabled.
                let mut covered = frame.clone();
                let tint = if dots { [255; 3] } else { [160, 180, 200] };
                for yy in y - 7..=y + 7 {
                    for xx in x - 19..=x + 19 {
                        covered.bgr.as_chunks_mut::<3>().0[yy * frame.width + xx] = tint;
                    }
                }
                vision.reset_prior();
                let rejected = vision.detect(&covered).unwrap();
                assert!(
                    rejected.piece.is_some()
                        && rejected.target.is_none()
                        && rejected.ambiguous_target,
                    "{name}, dots={dots}"
                );
                covered.bgr.fill(200);
                let [px, py, w, h] = seen.piece.unwrap().bbox.map(|v| v as usize);
                for row in py..py + h {
                    let start = (row * frame.width + px) * 3;
                    covered.bgr[start..start + 3 * w]
                        .copy_from_slice(&frame.bgr[start..start + 3 * w]);
                }
                vision.reset_prior();
                let missing = vision.detect(&covered).unwrap();
                assert!(
                    missing.piece.is_some()
                        && missing.target.is_none()
                        && !missing.ambiguous_target
                );
            }
        }
    }

    #[test]
    fn sat_div_table_matches_f64_formula_for_all_bytes() {
        for (v, &actual) in SAT_DIV.iter().enumerate() {
            let expected = if v == 0 {
                0
            } else {
                ((255 << 12) as f64 / v as f64).round_ties_even() as i32
            };
            assert_eq!(actual, expected, "v={v}");
        }
    }

    #[test]
    fn face_center_with_scratch_preserves_both_centers_and_resets_buffer() {
        let (w, h) = (224, 120);
        let mut pixels = vec![0u8; w * h];
        // Draw two diamonds in different components.
        for &(cx, cy, half_h) in &[(40isize, 20isize, 22isize), (145isize, 10isize, 35isize)] {
            for dy in 0..=2 * half_h {
                let span = if dy <= half_h { dy } else { 2 * half_h - dy };
                let dx_max = (span as f64 / 0.5774).round() as isize;
                let y = (cy + dy) as usize;
                for x in (cx - dx_max)..=(cx + dx_max) {
                    pixels[y * w + x as usize] = 255;
                }
            }
        }
        let mask = Mask::from_pixels(&pixels, w, h);
        let regions = mask.regions();
        let mut region_scratch = RegionScratch::default();
        let spans = mask.spans_with(&mut region_scratch);
        let diamonds = [(145., 45., 35.), (40., 42., 22.)];
        assert_eq!(spans.stats.len() - 1, diamonds.len());
        let mut scratch = Vec::new();
        for (i, (x, y, half_height)) in diamonds.into_iter().enumerate() {
            let id = i + 1;
            let actual = face_center_with_spans(&spans, id, 0.5774, &mut scratch)
                .map(|face| (face.x, face.y, face.top_width));
            let reference = face_center(&regions, id, regions.stats[id], 0.5774);
            let width = 2. * half_height * (1. / 0.5774);
            assert_eq!(actual, Some((x, y, width)), "component {id}");
            assert_eq!(actual, reference, "spans vs labels component {id}");
            assert!(
                scratch.iter().all(|&b| b == 0),
                "scratch not cleared after component {id}"
            );
        }
    }

    #[test]
    fn find_dot_near_rejects_nan_and_extreme_bounds() {
        let cfg = Config::default();
        let frame = Frame {
            width: 32,
            height: 32,
            bgr: vec![245u8; 32 * 32 * 3],
        };
        assert_eq!(
            find_dot_near(&frame, f64::NAN, 16.0, 10.0, &cfg).unwrap(),
            None
        );
        assert_eq!(
            find_dot_near(&frame, 16.0, f64::INFINITY, 10.0, &cfg).unwrap(),
            None
        );
        assert_eq!(
            find_dot_near(&frame, 16.0, 16.0, -5.0, &cfg).unwrap(),
            None
        );
        assert_eq!(
            find_dot_near(&frame, -1e9, -1e9, 2e9, &cfg).unwrap(),
            None
        );
    }

    fn make_synthetic_frame(w: usize, h: usize, bg: [u8; 3]) -> Frame {
        let mut bgr = Vec::with_capacity(w * h * 3);
        for _ in 0..(w * h) {
            bgr.extend_from_slice(&bg);
        }
        Frame {
            width: w,
            height: h,
            bgr,
        }
    }

    fn draw_pawn_for_test(frame: &mut Frame, cx: i32, foot_y: i32) {
        // Upright purple pawn matching piece_hue_min..max (100..155), sat>=55, val<=160.
        for y in (foot_y - 72)..foot_y {
            for x in (cx - 18)..(cx + 18) {
                if x >= 0 && y >= 0 && (x as usize) < frame.width && (y as usize) < frame.height {
                    let idx = (y as usize * frame.width + x as usize) * 3;
                    frame.bgr[idx..idx + 3].copy_from_slice(&[130, 50, 55]);
                }
            }
        }
    }

    fn draw_diamond_for_test(
        frame: &mut Frame,
        cx: f64,
        cy: f64,
        half_w: f64,
        slope: f64,
        top_bgr: [u8; 3],
        side_bgr: [u8; 3],
    ) {
        let half_h = half_w * slope;
        let top_y = (cy - half_h).floor() as i32;
        let bot_y = (cy + half_h + half_w * 0.7).ceil() as i32;
        for y in top_y..=bot_y {
            let dy = f64::from(y) - cy;
            if dy.abs() <= half_h {
                let hw = (1.0 - dy.abs() / half_h) * half_w;
                let x0 = (cx - hw).round() as i32;
                let x1 = (cx + hw).round() as i32;
                for x in x0..=x1 {
                    if x >= 0 && y >= 0 && (x as usize) < frame.width && (y as usize) < frame.height
                    {
                        let idx = (y as usize * frame.width + x as usize) * 3;
                        frame.bgr[idx..idx + 3].copy_from_slice(&top_bgr);
                    }
                }
            } else if dy > half_h {
                let extra = dy - half_h;
                let hw = (half_w - extra / slope).max(0.0);
                if hw > 1.0 {
                    let x0 = (cx - hw).round() as i32;
                    let x1 = (cx + hw).round() as i32;
                    for x in x0..=x1 {
                        if x >= 0
                            && y >= 0
                            && (x as usize) < frame.width
                            && (y as usize) < frame.height
                        {
                            let idx = (y as usize * frame.width + x as usize) * 3;
                            frame.bgr[idx..idx + 3].copy_from_slice(&side_bgr);
                        }
                    }
                }
            }
        }
    }

    fn draw_dot_ellipse(frame: &mut Frame, cx: f64, cy: f64, rx: f64, ry: f64, bgr: [u8; 3]) {
        for y in (cy - ry - 1.0).floor() as i32..=(cy + ry + 1.0).ceil() as i32 {
            for x in (cx - rx - 1.0).floor() as i32..=(cx + rx + 1.0).ceil() as i32 {
                if ((f64::from(x) - cx) / rx).hypot((f64::from(y) - cy) / ry) <= 1.0
                    && x >= 0
                    && y >= 0
                    && (x as usize) < frame.width
                    && (y as usize) < frame.height
                {
                    let idx = (y as usize * frame.width + x as usize) * 3;
                    frame.bgr[idx..idx + 3].copy_from_slice(&bgr);
                }
            }
        }
    }

    #[test]
    fn white_block_denial_falls_back_to_geometry() {
        let cfg = Config::default();
        let slope = cfg.f("axis_slope");
        let (w, h) = (553, 1050);

        // 1. White-top block ([248; 3]) on [180, 190, 200] bg with a [255; 3] glare highlight off-center:
        //    must classify as white block, forbid dot aiming (dot == None), and keep geometric center.
        let mut frame = make_synthetic_frame(w, h, [180, 190, 200]);
        draw_pawn_for_test(&mut frame, 160, 640);
        draw_diamond_for_test(&mut frame, 360.0, 520.0, 75.0, slope, [248; 3], [210; 3]);
        draw_dot_ellipse(&mut frame, 372.0, 522.0, 7.0, 4.0, [255; 3]);
        let mut vision = Vision::new(&cfg, "cpu").unwrap();
        let det = vision.detect(&frame).unwrap();
        let target = det.target.expect("white block should still be detected");
        assert_eq!(target.dot, None, "white block must forbid dot aiming");
        let diag = vision.last_target_diag().expect("diag present");
        assert!(diag.white_block.is_some_and(|wb| wb.is_white_block));
        assert!((target.x - 360.0).abs() <= 2.0 && (target.y - 520.0).abs() <= 2.5);

        // An intact perimeter must not hide a missing landing surface.
        for rx in [18.0, 2.5] {
            let mut covered = frame.clone();
            draw_dot_ellipse(&mut covered, 360.0, 520.0, rx, 13.0, [180, 190, 200]);
            let hidden = vision.detect(&covered).unwrap();
            assert!(hidden.piece.is_some() && hidden.target.is_none());
            assert_eq!(vision.last_target_bonus_points(), None);
            let restored = vision.detect(&frame).unwrap().target.unwrap();
            assert_eq!((restored.x, restored.y), (target.x, target.y));
        }

        // Both vertical tips remain visible when one lateral corner is off screen.
        for (cx, pawn, glint_x) in [(68., 392, 148.), (484., 160, 404.)] {
            let mut edge = make_synthetic_frame(w, h, [180, 190, 200]);
            draw_pawn_for_test(&mut edge, pawn, 672);
            draw_diamond_for_test(&mut edge, cx, 470., 104., slope, [248; 3], [210; 3]);
            let t = vision.detect(&edge).unwrap().target.unwrap();
            assert!((t.x - cx).hypot(t.y - 470.) <= 2. && t.dot.is_none());
            draw_dot_ellipse(&mut edge, cx, 470., 2.5, 13., [180, 190, 200]);
            assert!(vision.detect(&edge).unwrap().target.is_none());

            draw_diamond_for_test(&mut edge, cx, 470., 104., slope, [246; 3], [210; 3]);
            draw_dot_ellipse(&mut edge, glint_x, 459., 2., 3., [255; 3]);
            let lit = vision.detect(&edge).unwrap().target.unwrap();
            assert_eq!((lit.x, lit.y, lit.dot), (t.x, t.y, t.dot));
        }

        // 2. Pale-cream background ([242, 244, 246]) with [248; 3] top (white_dist = 6 < 12):
        //    must NOT falsely classify as white block (median_bg_dist < 12).
        let row_bg = [242u8, 244, 246].repeat(h);
        let mut cream_frame = make_synthetic_frame(w, h, [242, 244, 246]);
        draw_diamond_for_test(
            &mut cream_frame,
            360.0,
            520.0,
            75.0,
            slope,
            [248; 3],
            [210; 3],
        );
        let wb_cream = classify_white_block(&cream_frame, &target, &row_bg, &cfg);
        assert!(!wb_cream.is_white_block);
        assert!(wb_cream.median_bg_dist < 12.0);

        // 3. White-book fixture (yellow-green top face): must NOT trigger white-block denial.
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../tests/fixtures/skin-gold-white-book.png");
        let book_frame = Frame::read(&path).unwrap();
        vision.reset_prior();
        let book_det = vision.detect(&book_frame).unwrap();
        let book_tgt = book_det.target.expect("white book target");
        assert!(
            book_tgt.dot.is_some(),
            "yellow-green top face must keep its white center dot"
        );
        assert!(vision
            .last_target_diag()
            .and_then(|d| d.white_block)
            .is_some_and(|wb| !wb.is_white_block));
    }

    #[test]
    fn painted_marker_report_matches_ink_on_a_brighter_face() -> Result<(), String> {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../tests/fixtures/skin-gold-cardboard-bonus.png");
        let before = Frame::read(&path)?;
        let mut vision = Vision::new(&Config::default(), "cpu")?;
        let det = vision.detect(&before)?;
        let report = vision.last_target_diag().unwrap();
        let [marker] = report.dot_candidates.as_slice() else {
            panic!("expected one painted marker");
        };
        assert!(marker.accepted);
        assert_eq!(
            det.target.unwrap().dot,
            Some((marker.cx, marker.cy, marker.area))
        );
        assert_eq!((marker.bbox, marker.area), ([369, 509, 18, 10], 145));
        assert_eq!(marker.aspect, 18.0 / 10.0);
        assert_eq!(marker.fill_rate, 145.0 / 180.0);
        // The two-pixel ring has 128 pixels. Red is the brightest channel throughout.
        assert_eq!(marker.outer_ring_dv, 245.0 - 32051.0 / 128.0);
        assert_eq!(marker.outer_ring_min_dc, marker.outer_ring_dv);
        Ok(())
    }

    #[test]
    fn narrow_and_full_width_diamond_dots_unlocked() {
        let cfg = Config::default();
        let slope = cfg.f("axis_slope");
        let mut vision = Vision::new(&cfg, "cpu").unwrap();

        // 1. Narrow pylon fixture (bw = 91 < 120): unlocked by center_dot_min_block_width = 40.
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../tests/fixtures/skin-gold-narrow-pylon.png");
        let mut narrow_frame = Frame::read(&path).unwrap();
        let narrow_det = vision.detect(&narrow_frame).unwrap();
        let narrow_tgt = narrow_det.target.expect("narrow pylon target");
        assert!(narrow_tgt.bbox[2] < 120);
        assert!(
            narrow_tgt.dot.is_some(),
            "narrow block (bw={}) must unlock white dot",
            narrow_tgt.bbox[2]
        );
        assert!(
            (narrow_tgt.x - 415.3).abs() <= 1.5 && (narrow_tgt.y - 492.4).abs() <= 1.5,
            "got ({}, {})",
            narrow_tgt.x,
            narrow_tgt.y
        );

        // A nearer upright decoration misses the jump axis. Keep the narrow pylon's marker.
        draw_dot_ellipse(&mut narrow_frame, 330.0, 622.0, 44.0, 55.0, [140, 160, 75]);
        vision.reset_prior();
        let competing = vision.detect(&narrow_frame).unwrap().target.unwrap();
        assert_eq!(competing.dot, narrow_tgt.dot);

        // The taller starting block and the marked target share a silhouette.
        // The second apex is visible on either side, but a cut under the ink is not safe.
        for (x, origin) in [(190., 288.), (362., 264.), (190., 276.)] {
            let bg = [220, 227, 209];
            let mut joined = make_synthetic_frame(553, 1050, bg);
            draw_diamond_for_test(&mut joined, x, 540., 32., slope, [109, 148, 111], [80; 3]);
            draw_dot_ellipse(&mut joined, x, 539., 9., 5., [245; 3]);
            draw_diamond_for_test(&mut joined, origin, 597., 136., slope, [175; 3], [153; 3]);
            draw_pawn_for_test(&mut joined, 276, 601);
            vision.reset_prior();
            let aim = vision.detect(&joined).unwrap().target.expect("second apex");
            assert!(aim.dot.is_some() && points_close((aim.x, aim.y), (x, 539.), 1.));
            for row in joined.bgr.chunks_exact_mut(joined.width * 3).skip(546).take(5) {
                row.as_chunks_mut::<3>().0[x as usize - 8..=x as usize + 8].fill(bg);
            }
            vision.reset_prior();
            assert!(vision.detect(&joined).unwrap().target.is_none());
        }

        // 2. Full-width diamond (top_width >= bw): unlocked by ratio <= 1.0 + 2*scale_x.
        let mut full_frame = make_synthetic_frame(553, 1050, [195, 200, 210]);
        draw_pawn_for_test(&mut full_frame, 160, 640);
        draw_diamond_for_test(
            &mut full_frame,
            360.0,
            520.0,
            65.0,
            slope,
            [70, 95, 190],
            [50, 70, 145],
        );
        draw_dot_ellipse(&mut full_frame, 362.0, 521.0, 7.0, 4.0, [244, 244, 244]);
        vision.reset_prior();
        let full_det = vision.detect(&full_frame).unwrap();
        let full_tgt = full_det.target.expect("full-width diamond target");
        assert!(
            full_tgt.dot.is_some(),
            "full-width diamond must unlock white center dot"
        );
        assert!(
            (full_tgt.x - 362.0).abs() <= 2.0 && (full_tgt.y - 521.0).abs() <= 2.0,
            "got ({}, {})",
            full_tgt.x,
            full_tgt.y
        );
    }

    #[test]
    fn saturated_face_uses_only_a_unique_projected_dot() {
        let cfg = Config::default();
        let mut vision = Vision::new(&cfg, "cpu").unwrap();
        let mut platform = make_synthetic_frame(553, 1050, [200, 205, 210]);
        draw_pawn_for_test(&mut platform, 160, 640);
        // Red is nearly as bright as the white dots, so ordinary brightness contrast is low.
        draw_diamond_for_test(
            &mut platform, 360.0, 520.0, 70.0, cfg.f("axis_slope"), [70, 145, 245], [50, 80, 140],
        );

        let dots = [(350.0, 516.0), (370.0, 505.0)];
        for visible in [&dots[..1], &dots[1..], &dots[..]] {
            let mut frame = platform.clone();
            for &(x, y) in visible {
                draw_dot_ellipse(&mut frame, x, y, 9.0, 5.0, [249; 3]);
            }
            vision.reset_prior();
            let target = vision.detect(&frame).unwrap().target.expect("diamond target");
            let expected = (visible.len() == 1).then_some(visible[0]);
            assert_eq!(target.dot.map(|_| (target.x, target.y)), expected, "visible {visible:?}");
        }
    }

    #[test]
    fn dot_gates_retain_small_shift_and_reject_patterned_low_contrast_and_eye_dots() {
        let cfg = Config::default();
        let slope = cfg.f("axis_slope");
        let mut vision = Vision::new(&cfg, "cpu").unwrap();

        // 1. Small <= 3.0 px refinement is retained (B2 removal of > 3.0 px discard filter).
        let mut f_small = make_synthetic_frame(553, 1050, [200, 205, 210]);
        draw_pawn_for_test(&mut f_small, 160, 640);
        draw_diamond_for_test(
            &mut f_small,
            360.0,
            520.0,
            70.0,
            slope,
            [90, 110, 180],
            [65, 80, 140],
        );
        // A sticker can match either the bright mask or the exact marker ink.
        for shade in [240, 245] {
            let mut sticker = f_small.clone();
            for row in sticker.bgr.chunks_exact_mut(sticker.width * 3).skip(517).take(7) {
                row[355 * 3..365 * 3].fill(shade);
            }
            assert!(vision.detect(&sticker).unwrap().target.unwrap().dot.is_none());
            vision.reset_prior();
            let corner = (517 * sticker.width + 355) * 3;
            sticker.bgr[corner..corner + 3].copy_from_slice(&f_small.bgr[corner..corner + 3]);
            assert!(vision.detect(&sticker).unwrap().target.unwrap().dot.is_none());
            vision.reset_prior();
        }
        draw_dot_ellipse(&mut f_small, 361.5, 521.0, 7.0, 4.0, [243, 243, 243]);
        let d_small = vision.detect(&f_small).unwrap();
        let t_small = d_small.target.unwrap();
        assert!(t_small.dot.is_some(), "<= 3 px dot shift must be retained");
        assert!((t_small.x - 361.5).abs() <= 1.0 && (t_small.y - 521.0).abs() <= 1.0);

        // 2. Decorative front-face vertical eye dot below top face is rejected by B4 midline gate.
        let mut f_eye = make_synthetic_frame(553, 1050, [200, 205, 210]);
        draw_pawn_for_test(&mut f_eye, 160, 640);
        draw_diamond_for_test(
            &mut f_eye,
            360.0,
            520.0,
            70.0,
            slope,
            [90, 110, 180],
            [65, 80, 140],
        );
        // Eye dot 32 px below ty_est (520 + 32 = 552) on front sidewall.
        draw_dot_ellipse(&mut f_eye, 360.0, 552.0, 6.0, 4.0, [248, 248, 248]);
        vision.reset_prior();
        let d_eye = vision.detect(&f_eye).unwrap();
        assert_eq!(
            d_eye.target.unwrap().dot,
            None,
            "front-face eye dot below midline must be rejected"
        );

        // 3. Patterned ring (high ring_std >= 12) where one channel lacks >= 16 contrast fails B3.
        let mut f_pat = make_synthetic_frame(100, 80, [180, 180, 180]);
        for y in 20..60 {
            for x in 20..80 {
                // Alternating dark blue-red vs bright yellow-red stripes (ring_std >= 12, R=232 high)
                let col = if (x + y) % 2 == 0 {
                    [100, 100, 232]
                } else {
                    [200, 200, 238]
                };
                let idx = (y * 100 + x) * 3;
                f_pat.bgr[idx..idx + 3].copy_from_slice(&col);
            }
        }
        // Center dot [244, 244, 244] has mean R = 244 vs ring R ≈ 235 -> dR = 9 < 16!
        draw_dot_ellipse(&mut f_pat, 50.0, 40.0, 6.0, 4.0, [244, 244, 244]);
        assert_eq!(find_dot_near(&f_pat, 50.0, 40.0, 25.0, &cfg).unwrap(), None);
    }

    #[test]
    fn dot_b5_streak_and_b6_soft_argmax_refine_subpixel() {
        let cfg = Config::default();
        let slope = cfg.f("axis_slope");
        let mut frame = make_synthetic_frame(553, 1050, [200, 205, 210]);
        draw_pawn_for_test(&mut frame, 160, 640);
        draw_diamond_for_test(
            &mut frame,
            360.0,
            520.0,
            80.0,
            slope,
            [70, 95, 160],
            [50, 70, 120],
        );
        // Smooth Gaussian-like neutral-white dot centered at (364.3, 521.4)
        for y in 513..=530 {
            for x in 352..=377 {
                let r2 = ((x as f64 - 364.3) / 7.5).powi(2)
                    + ((y as f64 - 521.4) / (7.5 * slope)).powi(2);
                let alpha = (-r2 * 1.1).exp();
                let idx = (y * 553 + x) * 3;
                for c in 0..3 {
                    let base = f64::from(frame.bgr[idx + c]);
                    frame.bgr[idx + c] = (base * (1.0 - alpha) + 250.0 * alpha).round() as u8;
                }
            }
        }
        let (rx, ry) = refine_dot_soft_argmax(&frame, 363.0, 520.5, slope, 1.0, &|_, _| true);
        assert!(
            (rx - 364.3).abs() <= 1.0 && (ry - 521.4).abs() <= 1.0,
            "soft_argmax refined to ({rx}, {ry})"
        );

        let mut vision = Vision::new(&cfg, "cpu").unwrap();
        vision.set_streak(3);
        let det = vision.detect(&frame).unwrap();
        let tgt = det.target.unwrap();
        assert!(tgt.dot.is_some());
        assert!((tgt.x - 364.3).abs() <= 1.5 && (tgt.y - 521.4).abs() <= 1.5);
    }

    #[test]
    fn finite_top_chord_requires_both_edges_to_reach_full_width() {
        let (w, h, bw) = (128, 32, 107);
        for notch in [0, 8] {
            let mut mask = vec![0u8; w * h];
            for y in 0..h {
                // A seven-pixel top widens by just over two pixels per side per row.
                let half = 3 + 25 * y.min(24) / 12;
                let left = 64 - half + if y == 18 { notch } else { 0 };
                mask[y * w + left..=y * w + 64 + half].fill(1);
            }
            let face = face_center_on_mask_ext(&mask, w, 0, bw, h, 0.5, None).unwrap();
            if notch == 0 {
                assert_eq!(
                    (face.model, face.x, face.y, face.top_width),
                    ("diamond", 64.0, 24.0, bw as f64)
                );
            } else {
                // The right edge and widest row still match, but the left edge breaks early.
                assert!(face.y < 24.0 && face.top_width < bw as f64);
            }
        }
    }

    #[test]
    fn c2_upper_half_ellipse_and_flat_top_fit_recovers_cylinder_center() {
        let slope = 0.5774;
        let (w, bw, bh) = (320usize, 120usize, 140usize); // bh > 0.65 * bw merged sidewall
        let cx = 160.0f64;
        let cy = 34.0f64;
        let a = 60.0f64;
        let b = a * slope;
        let mut mask = vec![0u8; w * bh];

        // Flat-top truncated ellipse starting 6 px below top apex (w0 > 0) + vertical sidewalls below cy.
        let y_crop = 6usize;
        for row in 0..(bh - y_crop) {
            let y_ell = (row + y_crop) as f64;
            let hw = if y_ell <= cy {
                let dy_n = (y_ell - cy) / b;
                a * (1.0 - dy_n * dy_n).max(0.0).sqrt()
            } else {
                a
            };
            let x0 = (cx - hw).round() as usize;
            let x1 = (cx + hw).round() as usize;
            mask[row * w + x0..=row * w + x1].fill(1);
        }

        let res = face_center_on_mask_ext(&mask, w, 400, bw, bh - y_crop, slope, None)
            .expect("ellipse fit should succeed");
        assert_eq!(res.model, "ellipse");
        assert!((res.x - cx).abs() <= 1.5, "got x={}", res.x);
        assert!(
            (res.y - (400.0 + cy - y_crop as f64)).abs() <= 2.0,
            "got y={}, expected {}",
            res.y,
            400.0 + cy - y_crop as f64
        );
        assert!(
            (res.top_width - 2.0 * a).abs() <= 4.0,
            "got tw={}",
            res.top_width
        );
    }

    #[test]
    fn c3_missing_edge_diamond_extrapolates_from_clean_right_contour() {
        let slope = 0.5774;
        let dx_per_dy = 1.0 / slope;
        let (w, bw, bh) = (320usize, 160usize, 96usize);
        let cx = 160.0f64;
        let half_h = 36usize;
        let mut mask = vec![0u8; w * bh];
        for y in 0..=2 * half_h {
            let span = if y <= half_h { y } else { 2 * half_h - y };
            let r = (cx + span as f64 * dx_per_dy).round() as usize;
            // Corrupt left boundary (asymmetric leftward shadow / bulge).
            let l = if (4..=50).contains(&y) {
                (cx - span as f64 * dx_per_dy - 24.0).max(2.0).round() as usize
            } else {
                (cx - span as f64 * dx_per_dy).round() as usize
            };
            mask[y * w + l..=y * w + r].fill(1);
        }
        let res = face_center_on_mask_ext(&mask, w, 450, bw, bh, slope, Some((80.0, 620.0)))
            .expect("right-contour diamond extrapolation");
        assert!((res.x - cx).abs() <= 2.5, "got x={}", res.x);
        assert!(
            (res.y - (450.0 + half_h as f64)).abs() <= 2.5,
            "got y={}",
            res.y
        );
    }

    #[test]
    fn c4_ground_shadow_stripping_colored_and_gray_bg_with_abort_guard() {
        // 1. Colored background with attached left ground shadow (alpha = 0.70): must strip shadow.
        let (w, h) = (300usize, 300usize);
        let bg = [180u8, 200, 150];
        let mut frame = make_synthetic_frame(w, h, bg);
        let row_bg = bg.repeat(h);
        let mut mask = vec![0u8; w * 60];
        let mut orig_area = 0usize;
        for r in 0..60 {
            let y = 100 + r;
            for x in 80..115 {
                let idx = (y * w + x) * 3;
                frame.bgr[idx..idx + 3].copy_from_slice(&[126, 140, 105]); // 0.70 * bg
                mask[r * w + x] = 1;
                orig_area += 1;
            }
            for x in 115..195 {
                let idx = (y * w + x) * 3;
                frame.bgr[idx..idx + 3].copy_from_slice(&[60, 90, 210]); // solid red block
                mask[r * w + x] = 1;
                orig_area += 1;
            }
        }
        let out = strip_ground_shadow(
            &frame,
            &row_bg,
            &mut mask,
            80,
            100,
            115,
            60,
            orig_area,
            500.0,
            &[],
            [0; 4],
        );
        assert!(
            matches!(out, ShadowStripOutcome::Stripped { bx, .. } if bx >= 113),
            "expected left shadow to be stripped"
        );

        // 2. Gray background (S_bg <= 18) with solid sidewall support below: must NOT strip.
        let gray_bg = [200u8, 200, 200];
        let mut gray_frame = make_synthetic_frame(w, h, gray_bg);
        let gray_row_bg = gray_bg.repeat(h);
        let mut gray_mask = vec![0u8; w * 40];
        for r in 0..40 {
            let y = 100 + r;
            for x in 100..180 {
                let idx = (y * w + x) * 3;
                gray_frame.bgr[idx..idx + 3].copy_from_slice(&[140, 140, 140]); // 0.70 * gray_bg
                gray_mask[r * w + x] = 1;
            }
        }
        // Solid sidewall pixels immediately below y_bot = 139 across all columns.
        for y in 140..146 {
            for x in 100..180 {
                let idx = (y * w + x) * 3;
                gray_frame.bgr[idx..idx + 3].copy_from_slice(&[80, 80, 80]); // alpha = 0.40 solid
            }
        }
        let gray_out = strip_ground_shadow(
            &gray_frame,
            &gray_row_bg,
            &mut gray_mask,
            100,
            100,
            80,
            40,
            80 * 40,
            500.0,
            &[],
            [0; 4],
        );
        assert!(
            matches!(gray_out, ShadowStripOutcome::Unchanged),
            "solid sidewall on gray bg must not be stripped"
        );

        // 3. Detached cast shadow (remaining area < 35%): must abort stripping.
        let mut det_frame = make_synthetic_frame(w, h, bg);
        let mut det_mask = vec![0u8; w * 40];
        for r in 0..40 {
            let y = 100 + r;
            for x in 90..140 {
                let idx = (y * w + x) * 3;
                det_frame.bgr[idx..idx + 3].copy_from_slice(&[126, 140, 105]);
                det_mask[r * w + x] = 1;
            }
        }
        let det_out = strip_ground_shadow(
            &det_frame,
            &row_bg,
            &mut det_mask,
            90,
            100,
            50,
            40,
            50 * 40,
            500.0,
            &[],
            [0; 4],
        );
        assert!(
            matches!(det_out, ShadowStripOutcome::Unchanged),
            "detached shadow (<35% remaining) must abort stripping"
        );
    }

    #[test]
    fn c5_topface_gap_bridges_small_seams_and_truncates_large_gaps() {
        let mut row = vec![0u8; 64];
        row[10..=18].fill(1);
        row[23..=31].fill(1); // gap = 4 <= 6 -> bridged
        row[42..=50].fill(1); // gap = 10 > 6 -> truncated (separate)
        let mut out = Vec::new();
        segments_bridged(&row, TOPFACE_GAP, &mut out);
        assert_eq!(out, vec![(10, 31), (42, 50)]);
    }

    #[test]
    fn starting_ring_cannot_become_the_next_platform() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../tests/fixtures/skin-gold-narrow-pylon.png");
        let mut frame = Frame::read(&path).unwrap();
        let mut vision = Vision::new(&Config::default(), "cpu").unwrap();
        let clean = vision.detect(&frame).unwrap().target.unwrap();
        let mut left_arc = frame.clone();
        // Draw the translucent elliptical band measured on a landed pawn.
        for (i, pixel) in frame.bgr.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            let x = (i % frame.width) as f64 - 166.0;
            let y = (i / frame.width) as f64 - 622.0;
            if (x / 134.0).powi(2) + (y / 77.0).powi(2) <= 1.0
                && (x / 98.0).powi(2) + (y / 57.0).powi(2) >= 1.0
            {
                for c in pixel.iter_mut() {
                    *c = (0.57 * f64::from(*c) + 0.43 * 255.0).round_ties_even() as u8;
                }
                if x <= -78.0 {
                    left_arc.bgr[i * 3..i * 3 + 3].copy_from_slice(pixel);
                }
            }
        }
        for input in [&frame, &left_arc] {
            vision.reset_prior();
            let with_ring = vision.detect(input).unwrap().target.unwrap();
            assert_eq!((with_ring.x, with_ring.y), (clean.x, clean.y));
        }

        // Leave the starting platform and its ring visible, but remove the remote target.
        for row in frame.bgr.chunks_exact_mut(frame.width * 3).skip(410).take(230) {
            let background = [row[0], row[1], row[2]];
            row[315 * 3..].as_chunks_mut::<3>().0.fill(background);
        }
        let small_capture = |source: &Frame| {
            let mut small = Config::default();
            small.0["window_ref_width"] = 360.into();
            small.0["window_ref_height"] = 684.into();
            source.resized_for_recognition(&small).unwrap().0.unwrap()
                .for_recognition(&Config::default()).unwrap()
        };
        for input in [&frame, &small_capture(&frame)] {
            vision.reset_prior();
            let alone = vision.detect(input).unwrap();
            assert!(alone.piece.is_some() && alone.target.is_none() && alone.ambiguous_target,
                "empty ring: {:?}, ambiguous={}", alone.target, alone.ambiguous_target);
        }

        // Three disconnected awning stripes are too small for the ordinary block pass.
        for y in 495..513 {
            for (x, color) in [(354, [35, 35, 235]), (366, [35, 225, 245]), (378, [35, 35, 235])] {
                frame.bgr[(y * frame.width + x) * 3..][..8 * 3]
                    .as_chunks_mut::<3>().0.fill(color);
            }
        }
        for input in [&frame, &small_capture(&frame)] {
            vision.reset_prior();
            let with_store = vision.detect(input).unwrap();
            assert!(!with_store.ambiguous_target);
            let store = with_store.target.unwrap();
            assert!(points_close((store.x, store.y), (370.0, 504.0), 2.0));
            assert_eq!(vision.last_target_bonus_points(), Some(15));
        }

        // A one-level antialiased lip crosses the same mask threshold on a real platform.
        let mut pale = make_synthetic_frame(553, 1050, [200; 3]);
        draw_pawn_for_test(&mut pale, 160, 640);
        for (cy, shade) in [(567.0, 215), (568.0, 216)] {
            draw_diamond_for_test(&mut pale, 265.0, cy, 82.0, 0.5774, [shade; 3], [170; 3]);
        }
        vision.reset_prior();
        let platform = vision.detect(&pale).unwrap().target.expect("pale diamond");
        assert!(points_close((platform.x, platform.y), (265.0, 568.0), 2.0));
    }

    #[test]
    fn d1_ripple_ring_detection_and_vector_stable() {
        let cfg = Config::default();
        let slope = cfg.f("axis_slope");
        let (w, h) = (553usize, 1050usize);
        let bg = [180u8, 195, 205];
        let mut frame = make_synthetic_frame(w, h, bg);
        let row_bg = bg.repeat(h);
        let piece = Piece {
            x: 160.0,
            y: 630.0,
            bbox: [142, 570, 36, 74],
            area: 2000,
            tpl_score: 0.9,
            source: "legacy",
            shape_score: 0.0,
        };
        assert!(
            ripple_ring_score(None, &frame, &piece, None, &row_bg, slope) <= 0.18,
            "clean frame must have low ripple score"
        );

        // Draw a 3-px thin white ripple ring at r = 56 around (piece.x, piece.y).
        for y in 580..680 {
            for x in 90..230 {
                let dx = x as f64 - piece.x;
                let dy = (y as f64 - piece.y) / slope;
                let r = dx.hypot(dy);
                if (54.5..=57.5).contains(&r) {
                    let idx = (y * w + x) * 3;
                    frame.bgr[idx..idx + 3].copy_from_slice(&[246, 246, 246]);
                }
            }
        }
        let score = ripple_ring_score(None, &frame, &piece, None, &row_bg, slope);
        assert!(score > 0.18, "thin white ripple ring must trigger: {score}");

        let a1 = Aim {
            piece: (160.0, 630.0),
            target: (360.0, 515.0),
        };
        let a2 = Aim {
            piece: (165.0, 632.0),
            target: (365.8, 516.9),
        };
        assert!(a2.vector_stable(a1, 1.0));
        let a3 = Aim {
            piece: (160.0, 630.0),
            target: (361.5, 515.0),
        };
        assert!(!a3.vector_stable(a1, 1.0));
    }

    #[test]
    fn neighboring_pink_block_does_not_give_a_yellow_target_a_bonus() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../tests/fixtures/skin-gold-cardboard-bonus.png");
        let mut frame = Frame::read(&path).unwrap();
        let mut vision = Vision::new(&Config::default(), "cpu").unwrap();
        let yellow = vision.detect(&frame).unwrap().target.unwrap();
        assert!(yellow.dot.is_some());

        // The cardboard under the pawn shares the yellow target's component bounds.
        // Recolour only the cardboard, leaving the selected face and its marker intact.
        for row in frame.bgr.chunks_exact_mut(frame.width * 3).take(696).skip(640) {
            row[128 * 3..268 * 3].as_chunks_mut::<3>().0.fill([185, 145, 235]);
        }
        vision.reset_prior();
        let target = vision.detect(&frame).unwrap().target.unwrap();
        assert_eq!((target.x, target.y, target.dot), (yellow.x, yellow.y, yellow.dot));
        assert_eq!(vision.last_target_diag().unwrap().special_kind, None);
        assert_eq!(vision.last_target_bonus_points(), None);
    }

    #[test]
    fn scaled_pedestal_requires_a_centered_marker() {
        use opencv::{core::{Mat, Size}, imgproc, prelude::*};

        let cfg = Config::default();
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../tests/fixtures/special-blocks/marked-pedestal.png");
        let original = Frame::read(&path).unwrap();
        // Match the archived capture: rounding the dimensions first samples different pixels.
        let mut small = Mat::default();
        imgproc::resize(&crate::template::bgr(&original).unwrap(), &mut small,
            Size::default(), 0.75, 0.75, imgproc::INTER_AREA).unwrap();
        let mut capture = Frame {
            width: small.cols() as usize, height: small.rows() as usize,
            bgr: small.data_bytes().unwrap().to_vec(),
        };
        let mut vision = Vision::new(&cfg, "cpu").unwrap();
        let detect = |v: &mut Vision, f: &Frame| {
            v.reset_prior();
            v.detect(&f.clone().for_recognition(&cfg).unwrap()).unwrap()
        };
        let target = detect(&mut vision, &capture).target.expect("marked green pedestal");
        assert!(points_close((target.x, target.y), (383.5, 510.6), 1.0));
        assert!(target.dot.is_some());
        assert_eq!(vision.last_target_diag().unwrap().special_kind, None);
        assert_eq!(vision.last_target_bonus_points(), None);

        // Erase only the mark with the adjacent face color, then add a displaced spot.
        let face_color = capture.bgr.as_chunks::<3>().0[383 * capture.width + 277];
        for row in capture.bgr.chunks_exact_mut(capture.width * 3).skip(378).take(11) {
            row[279 * 3..297 * 3].as_chunks_mut::<3>().0.fill(face_color);
        }
        assert!(detect(&mut vision, &capture).target.is_none());
        draw_dot_ellipse(&mut capture, 295.0, 383.0, 6.0, 3.5, [245; 3]);
        assert!(detect(&mut vision, &capture).target.is_none());
    }

    #[test]
    fn covered_faces_cannot_fall_back_to_the_facade() {
        use crate::special_blocks::SpecialKind::{VinylRecord, WeChatPay};
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/fixtures");
        let mut vision = Vision::new(&Config::default(), "cpu").unwrap();
        for (name, cx, cy, kind) in [
            ("special-blocks/payment-target.png", 383usize, 511usize, WeChatPay),
            ("payment-roof/clipped-right.png", 461, 466, WeChatPay),
            ("special-blocks/record-target.png", 148, 490, VinylRecord),
        ] {
            let source = Frame::read(&root.join(name)).unwrap();
            let mut plain = source.clone();
            // Remove the sign/record label without changing the landing surface outline.
            for row in plain.bgr.chunks_exact_mut(plain.width * 3).skip(cy - 32).take(145) {
                for pixel in row.as_chunks_mut::<3>().0 {
                    let [b, g, r] = pixel.map(i32::from);
                    if kind == VinylRecord && r > g + 35 && r > b + 35 {
                        *pixel = [118; 3];
                    } else if kind == WeChatPay && g > r + 30 && g > b + 20 {
                        *pixel = [170; 3];
                    }
                }
            }
            if name.contains("clipped") {
                let mut mirrored = plain.clone();
                for row in mirrored.bgr.chunks_exact_mut(mirrored.width * 3) {
                    row.as_chunks_mut::<3>().0.reverse();
                }
                let target = vision.detect(&mirrored).unwrap().target.expect(name);
                let center = ((mirrored.width - 1 - cx) as f64, cy as f64);
                assert!(points_close((target.x, target.y), center, 2.), "{target:?}");
                assert!(vision.last_target_diag().unwrap().special_kind.is_none());
            }
            for (original, expected) in [(&source, Some(kind)), (&plain, None)] {
                let intact = vision.detect(original).unwrap().target.expect(name);
                let center = (cx as f64, cy as f64);
                assert!(points_close((intact.x, intact.y), center, 2.), "{name}: {intact:?}");
                assert_eq!(vision.last_target_diag().unwrap().special_kind, expected, "{name}");
                assert_eq!(vision.last_target_bonus_points(), expected.and_then(|k| k.bonus_points()));
                if kind == VinylRecord {
                    // Exercise both the provisional search and the fitted disc.
                    for marker_y in [cy - 6, cy + 1] {
                        let mut marked = original.clone();
                        let (x, y) = (cx as f64, marker_y as f64);
                        draw_dot_ellipse(&mut marked, x, y, 9., 5., [255; 3]);
                        assert!(vision.detect(&marked).unwrap().target.expect(name).dot.is_none());
                        for row in marked.bgr.chunks_exact_mut(marked.width * 3).skip(marker_y - 1).take(3) {
                            row.as_chunks_mut::<3>().0[cx - 1..=cx + 1].fill([245; 3]);
                        }
                        let print = vision.detect(&marked).unwrap().target.expect(name);
                        assert!(print.dot.is_none());
                        assert_eq!((print.x, print.y), (intact.x, intact.y));
                        draw_dot_ellipse(&mut marked, x, y, 9., 5., [245; 3]);
                        let aim = vision.detect(&marked).unwrap().target.expect(name);
                        assert!(aim.dot.is_some() && points_close((aim.x, aim.y), (x, y), 2.), "{aim:?}");
                        assert_eq!(vision.last_target_diag().unwrap().special_kind, expected);
                        assert_eq!(vision.last_target_bonus_points(), None);
                        let restored = vision.detect(original).unwrap().target.expect(name);
                        assert!(restored.dot.is_none());
                        assert_eq!((restored.x, restored.y), (intact.x, intact.y));
                    }
                }
                let left = cx.saturating_sub(148);
                for (start, end, top, bottom, slope) in [
                    (left, cx + 148, cy - 76, cy + 9, 0.),
                    (cx + 8, cx + 105, cy - 75, cy + 26, 0.),
                    (left, cx + 1, cy - 86, cy + 150, 0.),
                    (cx, cx + 148, cy - 86, cy + 150, 0.),
                    // Follow the front edges so both walls and the sign stay visible.
                    (left, cx + 148, cy - 86, cy + 83, vision.cfg.f("axis_slope")),
                ] {
                    let mut cut = original.clone();
                    let rows = cut.bgr.chunks_exact_mut(cut.width * 3);
                    for (y, row) in rows.enumerate().take(bottom).skip(top) {
                        let pixels = row.as_chunks_mut::<3>().0;
                        let background = pixels[13];
                        for (x, p) in pixels.iter_mut().enumerate().take(end).skip(start) {
                            if (x.abs_diff(cx) as f64) * slope < (bottom - y) as f64 {
                                *p = background;
                            }
                        }
                    }
                    for _ in 0..2 {
                        let seen = vision.detect(&cut).unwrap();
                        assert!(seen.piece.is_some() && seen.target.is_none(), "{name}: {:?}", seen.target);
                        assert!(vision.last_target_diag().unwrap().special_kind.is_none());
                        assert!(vision.last_target_bonus_points().is_none());
                    }
                    let restored = vision.detect(original).unwrap().target.expect(name);
                    assert_eq!((restored.x, restored.y), (intact.x, intact.y));
                }
            }
        }

        // A detached front panel below the jump axis has a solid rim but no roof.
        let mut panel = make_synthetic_frame(553, 1050, [215; 3]);
        draw_pawn_for_test(&mut panel, 160, 640);
        for row in panel.bgr.chunks_exact_mut(panel.width * 3).skip(554).take(74) {
            row[334 * 3..390 * 3].as_chunks_mut::<3>().0.fill([140, 160, 75]);
        }
        vision.reset_prior();
        let seen = vision.detect(&panel).unwrap();
        assert!(seen.piece.is_some() && seen.ambiguous_target && seen.target.is_none());
    }

    #[test]
    fn historical_special_blocks_verify_the_next_platform() {
        use crate::special_blocks::SpecialKind::*;
        let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/fixtures");
        let mut vision = Vision::new(&Config::default(), "cpu").unwrap();
        for (file, kind, bonus, center) in [
            ("special-blocks/payment-target.png", Some(WeChatPay), Some(5), (383.0, 511.0)),
            ("special-blocks/payment-under-piece.png", None, None, (366.0, 521.0)),
            ("special-blocks/record-target.png", Some(VinylRecord), None, (147.5, 490.1)),
            ("special-blocks/record-under-piece.png", None, None, (368.4, 519.4)),
            ("special-blocks/orange-eye-block.png", None, None, (404.0, 502.0)),
            ("special-blocks/turntable-with-arm.png", None, None, (402.6, 499.5)),
            ("special-blocks/marked-pedestal.png", None, None, (383.5, 510.6)),
            ("bottle-shadow/holdout.png", Some(MedicineBottle), None, (393.0, 504.9)),
            ("skin-gold-narrow-pylon.png", Some(SilverPillar), None, (415.3, 492.4)),
        ] {
            let frame = Frame::read(&fixtures.join(file)).unwrap();
            vision.reset_prior();
            let result = vision.detect(&frame).unwrap();
            let target = result.target.unwrap_or_else(|| panic!("no landing on {file}"));
            assert_eq!(vision.last_target_diag().unwrap().special_kind, kind, "{file}");
            assert_eq!(vision.last_target_bonus_points(), bonus, "{file}");
            assert!((target.x - center.0).hypot(target.y - center.1) < 4.0, "{file}: {target:?}");
            if file.ends_with("marked-pedestal.png") {
                assert!(target.dot.is_some(), "ordinary recovery requires a visible marker");
            }
        }
    }

    #[test]
    fn g1_vision_integrates_special_blocks_recovery_and_bonus() {
        let cfg = Config::default();
        let mut vision = Vision::new(&cfg, "cpu").unwrap();
        let (w, h) = (553usize, 1050usize);

        // WeChatPay (+5) block detected via Vision::detect -> confirms the five-point reward.
        let mut wx = make_synthetic_frame(w, h, [215, 210, 205]);
        draw_pawn_for_test(&mut wx, 160, 640);
        // White platform + WeChat green logo + white inner mark.
        for y in 470..560 {
            for x in 310..410 {
                let idx = (y * w + x) * 3;
                wx.bgr[idx..idx + 3].copy_from_slice(&[245, 245, 245]);
            }
        }
        draw_dot_ellipse(&mut wx, 360.0, 502.0, 24.0, 15.0, [45, 195, 35]);
        draw_dot_ellipse(&mut wx, 360.0, 502.0, 9.0, 5.5, [250, 250, 250]);

        let det = vision.detect(&wx).unwrap();
        assert!(det.target.is_some());
        assert_eq!(vision.last_target_bonus_points(), Some(5));
        assert_eq!(
            vision.last_target_diag().and_then(|d| d.special_kind),
            Some(crate::special_blocks::SpecialKind::WeChatPay)
        );
    }

    #[test]
    fn strip_ground_shadow_row_shift_clears_full_face_mask_on_drop() {
        let cfg = Config::default();
        let slope = cfg.f("axis_slope");
        let (w, h) = (553usize, 1050usize);
        let bg = [180u8, 200, 150];
        let mut frame = make_synthetic_frame(w, h, bg);
        let row_bg = bg.repeat(h);
        let piece = Piece {
            x: 160.0,
            y: 630.0,
            bbox: [142, 558, 36, 72],
            area: 2000,
            tpl_score: 0.9,
            source: "legacy",
            shape_score: 0.0,
        };
        // Diamond centered at (360, 500) with a taller left ground shadow starting at y = 435
        // (rel_y0 > 0) so strip_ground_shadow shifts rows upward via copy_within.
        let mut block_mask = vec![0u8; w * h];
        draw_diamond_for_test(&mut frame, 360.0, 500.0, 75.0, slope, [60, 90, 210], [45, 70, 165]);
        for y in 435..590 {
            for x in 245..285 {
                let idx = (y * w + x) * 3;
                frame.bgr[idx..idx + 3].copy_from_slice(&[126, 140, 105]);
                block_mask[y * w + x] = 1;
            }
            for x in 285..436 {
                let idx = (y * w + x) * 3;
                if frame.bgr[idx..idx + 3] != bg {
                    block_mask[y * w + x] = 1;
                }
            }
        }
        let piece_mask = vec![0u8; w * h];
        let mut region_scratch = RegionScratch::default();
        let mut face_mask = Vec::new();
        let mut dot_mask = Vec::new();
        let mut piece_bits = Vec::new();
        let mut block_bits = Vec::new();
        let mut scratch = TargetScratch {
            region: &mut region_scratch,
            face_mask: &mut face_mask,
            dot_mask: &mut dot_mask,
            piece_bits: &mut piece_bits,
            block_bits: &mut block_bits,
        };
        let mut diag = TargetDiagnostics::default();
        let sel = find_target(
            &frame,
            &block_mask,
            &piece,
            &piece_mask,
            &row_bg,
            0,
            &cfg,
            &mut scratch,
            &mut diag,
        )
        .unwrap();
        assert!(matches!(sel, TargetSelection::Found { .. }));
        assert!(diag.shadow_stripped, "ground shadow should be stripped");
        assert!(
            face_mask.iter().all(|&b| b == 0),
            "FaceMask must clear shifted rows in face_mask"
        );
    }

    #[test]
    fn purple_cylinder_stall_denies_white_dot_without_bottle_shadow_false_positive() {
        let cfg = Config::default();
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let frame = Frame::read(&root.join("tests/fixtures/purple-cylinder-stall.png")).unwrap();
        let mut painted_over = frame.clone();
        for y in 540..=560 {
            for x in 295..=331 {
                let idx = (y * painted_over.width + x) * 3;
                if painted_over.bgr[idx..idx + 3] == [245, 245, 245] {
                    painted_over.bgr[idx..idx + 3].copy_from_slice(&[246, 246, 246]);
                }
            }
        }
        let mut vision = Vision::new(&cfg, "cpu").unwrap();
        for (label, f) in [("original", &frame), ("dot_painted_over", &painted_over)] {
            vision.reset_prior();
            let det = vision.detect(f).unwrap();
            assert!(
                !det.ambiguous_target,
                "{label}: must not trigger unresolved BottleShadow"
            );
            let tgt = det.target.expect("target must remain detected");
            assert_eq!(tgt.dot, None, "{label}: white block must deny dot aiming");
            let diag = vision.last_target_diag().expect("diag present");
            assert!(
                diag.white_block.is_some_and(|wb| wb.is_white_block),
                "{label}: expected is_white_block == true, got {:?}",
                diag.white_block
            );
            assert!(
                (tgt.x - 313.0).abs() <= 2.5 && (tgt.y - 550.0).abs() <= 2.5,
                "{label}: got ({}, {})",
                tgt.x,
                tgt.y
            );
        }
    }
}
