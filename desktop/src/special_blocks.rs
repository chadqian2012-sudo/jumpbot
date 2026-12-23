use crate::vision::{axis_components, Block, Piece};
use crate::{Config, Frame};
mod catalog;
use catalog::CATALOG;
pub use catalog::SpecialKind;

type Surface = (f64, f64, f64, f64, [i32; 4], f64, Vec<(f64, f64)>);

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComponentStats {
    pub id: u32,
    pub bbox: [usize; 4], // [x, y, bw, bh]
    pub area: usize,
    pub sum_x: u64,
    pub sum_y: u64,
}

impl ComponentStats {
    pub fn centroid(&self) -> (f64, f64) {
        let a = self.area.max(1) as f64;
        (self.sum_x as f64 / a, self.sum_y as f64 / a)
    }
}

#[derive(Clone, Debug)]
#[allow(dead_code)]
pub struct CclResult {
    pub width: usize,
    pub height: usize,
    pub labels: Vec<u32>,
    pub stats: Vec<ComponentStats>,
}

#[derive(Clone, Debug)]
#[allow(dead_code)]
pub struct SpecialDetection {
    pub obscured: bool,
    pub kind: Option<SpecialKind>,
    pub block: Block,
    pub confidence: f64,
    pub contour: Vec<(f64, f64)>,
}

#[derive(Clone, Debug)]
#[allow(dead_code)]
pub struct SpecialRefinement {
    pub obscured: bool,
    pub kind: SpecialKind,
    pub x: f64,
    pub y: f64,
    pub top_y: f64,
    pub top_width: f64,
    pub confidence: f64,
    pub contour: Vec<(f64, f64)>,
}

fn uf_find(parent: &mut [u32], mut x: u32) -> u32 {
    let mut root = x;
    while parent[root as usize] != root {
        root = parent[root as usize];
    }
    while parent[x as usize] != root {
        let next = parent[x as usize];
        parent[x as usize] = root;
        x = next;
    }
    root
}

fn uf_union(parent: &mut [u32], a: u32, b: u32) -> u32 {
    let ra = uf_find(parent, a);
    let rb = uf_find(parent, b);
    if ra == rb {
        return ra;
    }
    if ra < rb {
        parent[rb as usize] = ra;
        ra
    } else {
        parent[ra as usize] = rb;
        rb
    }
}

/// Pure-Rust 8-connected two-pass connected-component labeling with union-find equivalence resolution.
pub fn two_pass_ccl(mask: &[u8], w: usize, h: usize) -> CclResult {
    let Some(total) = w.checked_mul(h) else {
        return CclResult {
            width: w,
            height: h,
            labels: Vec::new(),
            stats: Vec::new(),
        };
    };
    if w == 0 || h == 0 || mask.len() < total {
        return CclResult {
            width: w,
            height: h,
            labels: Vec::new(),
            stats: Vec::new(),
        };
    }

    let mut labels = vec![0u32; total];
    let mut parent = Vec::with_capacity(64);
    parent.push(0u32);

    // Pass 1: provisional labels & equivalence recording.
    for y in 0..h {
        let row_off = y * w;
        for x in 0..w {
            let idx = row_off + x;
            if mask[idx] == 0 {
                continue;
            }
            // With eight-way connectivity, a filled pixel above already connects
            // all occupied neighbours in the previous row and on the left.
            if y > 0 && labels[idx - w] != 0 {
                labels[idx] = labels[idx - w];
                continue;
            }
            let left = if x > 0 { labels[idx - 1] } else { 0 };
            let left_group = if left == 0 && x > 0 && y > 0 {
                labels[idx - w - 1]
            } else {
                left
            };
            let upper_right = if y > 0 && x + 1 < w {
                labels[idx - w + 1]
            } else {
                0
            };
            labels[idx] = match (left_group, upper_right) {
                (0, 0) => {
                    let id = parent.len() as u32;
                    parent.push(id);
                    id
                }
                (id, 0) | (0, id) => id,
                (a, b) => uf_union(&mut parent, a, b),
            };
        }
    }

    // Unions always point at a smaller label. In this order every non-root
    // can reuse its parent's final component ID.
    let mut count = 0u32;
    for i in 1..parent.len() {
        let ancestor = parent[i] as usize;
        parent[i] = if ancestor == i {
            count += 1;
            count
        } else {
            parent[ancestor]
        };
    }

    let mut min_x = vec![usize::MAX; count as usize];
    let mut min_y = vec![usize::MAX; count as usize];
    let mut max_x = vec![0usize; count as usize];
    let mut max_y = vec![0usize; count as usize];
    let mut area = vec![0usize; count as usize];
    let mut sum_x = vec![0u64; count as usize];
    let mut sum_y = vec![0u64; count as usize];

    // Pass 2: relabel & accumulate stats.
    for y in 0..h {
        let row_off = y * w;
        for x in 0..w {
            let lbl = labels[row_off + x];
            if lbl == 0 {
                continue;
            }
            let new_id = parent[lbl as usize];
            labels[row_off + x] = new_id;
            let k = (new_id - 1) as usize;
            area[k] += 1;
            sum_x[k] += x as u64;
            sum_y[k] += y as u64;
            if x < min_x[k] {
                min_x[k] = x;
            }
            if x > max_x[k] {
                max_x[k] = x;
            }
            if y < min_y[k] {
                min_y[k] = y;
            }
            if y > max_y[k] {
                max_y[k] = y;
            }
        }
    }

    let mut stats = Vec::with_capacity(count as usize);
    for k in 0..count as usize {
        stats.push(ComponentStats {
            id: (k + 1) as u32,
            bbox: [
                min_x[k],
                min_y[k],
                max_x[k] - min_x[k] + 1,
                max_y[k] - min_y[k] + 1,
            ],
            area: area[k],
            sum_x: sum_x[k],
            sum_y: sum_y[k],
        });
    }

    CclResult {
        width: w,
        height: h,
        labels,
        stats,
    }
}

fn cross_2d(o: (f64, f64), a: (f64, f64), b: (f64, f64)) -> f64 {
    (a.0 - o.0) * (b.1 - o.1) - (a.1 - o.1) * (b.0 - o.0)
}

/// Pure-Rust 2D convex hull (Andrew's monotone chain) returning CCW vertices.
pub fn convex_hull_2d(pts: &[(f64, f64)]) -> Vec<(f64, f64)> {
    let mut clean: Vec<(f64, f64)> = pts
        .iter()
        .copied()
        .filter(|(x, y)| x.is_finite() && y.is_finite())
        .collect();
    if clean.is_empty() {
        return Vec::new();
    }
    clean.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
    let mut uniq: Vec<(f64, f64)> = Vec::with_capacity(clean.len());
    for p in clean {
        if uniq
            .last()
            .is_none_or(|q| (p.0 - q.0).abs() > 1e-9 || (p.1 - q.1).abs() > 1e-9)
        {
            uniq.push(p);
        }
    }
    if uniq.len() <= 2 {
        return uniq;
    }

    let mut lower: Vec<(f64, f64)> = Vec::with_capacity(uniq.len());
    for &p in &uniq {
        while lower.len() >= 2 && cross_2d(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 1e-12 {
            lower.pop();
        }
        lower.push(p);
    }

    let mut upper: Vec<(f64, f64)> = Vec::with_capacity(uniq.len());
    for &p in uniq.iter().rev() {
        while upper.len() >= 2 && cross_2d(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 1e-12 {
            upper.pop();
        }
        upper.push(p);
    }

    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

fn hull_summary(hull: &[(f64, f64)]) -> Option<(f64, f64, f64, f64, [i32; 4])> {
    if hull.is_empty() {
        return None;
    }
    let (mut min_x, mut min_y, mut max_x, mut max_y) = (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    for &(x, y) in hull {
        min_x = min_x.min(x);
        min_y = min_y.min(y);
        max_x = max_x.max(x);
        max_y = max_y.max(y);
    }
    let top_width = (max_x - min_x).max(1.0);
    let mut area2 = 0.0;
    let (mut cx_acc, mut cy_acc) = (0.0, 0.0);
    if hull.len() >= 3 {
        for i in 0..hull.len() {
            let (x0, y0) = hull[i];
            let (x1, y1) = hull[(i + 1) % hull.len()];
            let c = x0 * y1 - x1 * y0;
            area2 += c;
            cx_acc += (x0 + x1) * c;
            cy_acc += (y0 + y1) * c;
        }
    }
    let (cx, cy) = if area2.abs() > 1e-6 {
        (cx_acc / (3.0 * area2), cy_acc / (3.0 * area2))
    } else {
        let n = hull.len() as f64;
        let sx: f64 = hull.iter().map(|p| p.0).sum();
        let sy: f64 = hull.iter().map(|p| p.1).sum();
        (sx / n, sy / n)
    };
    let bx = min_x.floor() as i32;
    let by = min_y.floor() as i32;
    let bw = (max_x.ceil() as i32 - bx).max(1);
    let bh = (max_y.ceil() as i32 - by).max(1);
    Some((cx, cy, min_y, top_width, [bx, by, bw, bh]))
}

#[inline]
fn bgr_at(frame: &Frame, x: usize, y: usize) -> [u8; 3] {
    let idx = (y * frame.width + x) * 3;
    [frame.bgr[idx], frame.bgr[idx + 1], frame.bgr[idx + 2]]
}

fn row_bg_at(frame: &Frame, bg: &[u8], y: usize) -> [u8; 3] {
    if bg.len() >= (y + 1) * 3 {
        [bg[y * 3], bg[y * 3 + 1], bg[y * 3 + 2]]
    } else if frame.width >= 6 {
        let l = bgr_at(frame, 2, y);
        let r = bgr_at(frame, frame.width - 3, y);
        [
            ((u16::from(l[0]) + u16::from(r[0])) / 2) as u8,
            ((u16::from(l[1]) + u16::from(r[1])) / 2) as u8,
            ((u16::from(l[2]) + u16::from(r[2])) / 2) as u8,
        ]
    } else {
        bgr_at(frame, 0, y)
    }
}

/// OpenCV-compatible integer HSV: H in [0, 179], S in [0, 255], V in [0, 255].
#[inline]
fn bgr_to_hsv(p: [u8; 3]) -> (i32, i32, i32, i32) {
    let (b, g, r) = (i32::from(p[0]), i32::from(p[1]), i32::from(p[2]));
    let v = b.max(g).max(r);
    let mn = b.min(g).min(r);
    let d = v - mn;
    let s = if v == 0 { 0 } else { (d * 255 + v / 2) / v };
    let h = if d == 0 {
        0
    } else {
        let raw = if v == r {
            (30 * (g - b)) / d
        } else if v == g {
            60 + (30 * (b - r)) / d
        } else {
            120 + (30 * (r - g)) / d
        };
        if raw < 0 {
            raw + 180
        } else {
            raw % 180
        }
    };
    (h, s, v, mn)
}

#[inline]
pub(crate) fn bg_dist(p: [u8; 3], bg: [u8; 3]) -> i32 {
    p[0].abs_diff(bg[0])
        .max(p[1].abs_diff(bg[1]))
        .max(p[2].abs_diff(bg[2])) as i32
}

fn scale_factors(frame: &Frame, cfg: &Config) -> (f64, f64, f64) {
    let rw = cfg.f("window_ref_width");
    let rh = cfg.f("window_ref_height");
    let sx = frame.width as f64 / if rw > 1.0 { rw } else { 553.0 };
    let sy = frame.height as f64 / if rh > 1.0 { rh } else { 1050.0 };
    (sx, sy, 0.5 * (sx + sy))
}

fn score_bounds(frame: &Frame, cfg: &Config) -> [i32; 4] {
    [0, 1, 2, 3].map(|i| {
        (cfg.at("score_roi", i) * if i % 2 == 0 { frame.width } else { frame.height } as f64) as i32
    })
}

fn contains_bbox([l, t, r, b]: [i32; 4], [x, y, w, h]: [i32; 4]) -> bool {
    x >= l && y >= t && x + w <= r && y + h <= b
}

fn clamp_roi(frame: &Frame, roi: [i32; 4]) -> Option<[usize; 4]> {
    let x0 = roi[0].max(0) as usize;
    let y0 = roi[1].max(0) as usize;
    let x1 = roi[0].saturating_add(roi[2]).min(frame.width as i32).max(0) as usize;
    let y1 = roi[1].saturating_add(roi[3]).min(frame.height as i32).max(0) as usize;
    if x1 <= x0 + 4 || y1 <= y0 + 4 {
        return None;
    }
    Some([x0, y0, x1 - x0, y1 - y0])
}

fn valid_target_geometry(frame: &Frame, piece: &Piece, cx: f64, cy: f64, cfg: &Config) -> bool {
    let w = frame.width as f64;
    let h = frame.height as f64;
    let slope = cfg.f("axis_slope");
    let max_y = piece.y - cfg.f("target_min_up_ratio") * h;
    if cy >= max_y || cy < cfg.f("top_bar_ratio") * h || cx <= 4.0 || cx >= w - 4.0 {
        return false;
    }
    let [px, py, pw, ph] = piece.bbox.map(f64::from);
    if (px - 2.0..=px + pw + 2.0).contains(&cx) && (py - 2.0..=py + ph + 2.0).contains(&cy) {
        return false;
    }
    let (_, along, cross) = axis_components(cx - piece.x, cy - piece.y, slope);
    let min_d = cfg.f("min_jump_dist_ratio") * 0.45 * w;
    let max_d = cfg.f("max_jump_dist_ratio") * w;
    let max_cross = cfg.f("axis_max_cross_ratio").max(0.55);
    (min_d..=max_d).contains(&along) && cross / along.abs().max(1.0) <= max_cross
}

// -----------------------------------------------------------------------------
// 1. SilverPillar (concentric neutral metallic elliptical rings via two-pass CCL)
// -----------------------------------------------------------------------------
fn detect_silver_pillar(
    frame: &Frame,
    bg: &[u8],
    roi: [usize; 4],
    face_x: Option<f64>,
    cfg: &Config,
) -> Option<(Surface, bool)> {
    let [rx0, ry0, rw, rh] = roi;
    let (sx, sy, _) = scale_factors(frame, cfg);
    let s_area = sx * sy;
    let mut mask = vec![0u8; rw * rh];
    let mut fg_count = 0usize;

    for ly in 0..rh {
        let y = ry0 + ly;
        let bg_y = row_bg_at(frame, bg, y);
        for lx in 0..rw {
            let x = rx0 + lx;
            let p = bgr_at(frame, x, y);
            let (_, s, v, mn) = bgr_to_hsv(p);
            if s <= 32 && v >= 175 && (v - mn) <= 24 {
                let d_bg = bg_dist(p, bg_y);
                let mut local_dark = false;
                if d_bg < 10 {
                    for &(dx, dy) in &[(-4isize, 0isize), (4, 0), (0, -3), (0, 3)] {
                        let nx = (x as isize + dx).clamp(0, frame.width as isize - 1) as usize;
                        let ny = (y as isize + dy).clamp(0, frame.height as isize - 1) as usize;
                        let np = bgr_at(frame, nx, ny);
                        let nv = i32::from(np[0].max(np[1]).max(np[2]));
                        if v - nv >= 18 {
                            local_dark = true;
                            break;
                        }
                    }
                }
                if d_bg >= 10 || local_dark {
                    mask[ly * rw + lx] = mn as u8;
                    fg_count += 1;
                }
            }
        }
    }

    let min_area = (14.0 * s_area).round().max(6.0) as usize;
    if fg_count < min_area * 2 {
        return None;
    }

    // Resampling can join the rim to a vertical wall through a one- or
    // two-pixel fringe. Separate those slivers before labelling the rings.
    for row in mask.chunks_exact_mut(rw) {
        for run in row.split_mut(|&v| v == 0).filter(|run| run.len() <= 2) {
            run.fill(0);
        }
    }

    let match_rings = |mask: &[u8], highlights_only| {
        silver_ring_pair(frame, roi, face_x, sx, sy, min_area, mask, highlights_only)
    };
    match_rings(&mask, false).or_else(|| {
        // A pale glow or a light grey groove can join both rings at the first level.
        // Split the highlights only on an already selected face with bright support.
        const HIGHLIGHT: u8 = 235;
        let x = (face_x?.floor() as usize).checked_sub(rx0)?;
        if x >= rw || !mask.chunks_exact(rw).any(|row| row[x] >= HIGHLIGHT) {
            return None;
        }
        for value in &mut mask {
            *value = u8::from(*value >= HIGHLIGHT);
        }
        match_rings(&mask, true)
    })
}

pub(crate) fn refine_silver_pillar(
    frame: &Frame,
    bg: &[u8],
    piece: &Piece,
    chosen: &Block,
    roi: [i32; 4],
    cfg: &Config,
) -> Option<SpecialRefinement> {
    let ((x, y, top_y, top_width, _, confidence, contour), obscured) =
        detect_silver_pillar(frame, bg, clamp_roi(frame, roi)?, Some(chosen.x), cfg)?;
    valid_target_geometry(frame, piece, x, y, cfg).then_some(SpecialRefinement {
        kind: SpecialKind::SilverPillar,
        obscured,
        x, y, top_y, top_width, confidence, contour,
    })
}

fn silver_ring_pair(
    frame: &Frame,
    roi: [usize; 4],
    face_x: Option<f64>,
    sx: f64,
    sy: f64,
    min_area: usize,
    mask: &[u8],
    highlights_only: bool,
) -> Option<(Surface, bool)> {
    let profile = &CATALOG.silver_pillar;
    let [rx0, ry0, rw, rh] = roi;
    let ccl = two_pass_ccl(mask, rw, rh);
    let min_bw = (10.0 * sx).round().max(5.0) as usize;
    let min_bh = (5.0 * sy).round().max(3.0) as usize;

    let candidates: Vec<&ComponentStats> = ccl
        .stats
        .iter()
        .filter(|st| {
            let [_, _, bw, bh] = st.bbox;
            let aspect = bw as f64 / bh.max(1) as f64;
            st.area >= min_area && bw >= min_bw && bh >= min_bh && profile.ring_width_to_height.contains(&aspect)
        })
        .collect();

    if candidates.len() < 2 {
        return None;
    }

    let mut best: Option<(Surface, bool)> = None;
    let tol_x = (4.0 * sx).max(2.5);
    let tol_y = (4.0 * sy).max(2.5);
    let pad = 3usize;

    for &outer in &candidates {
        let [ox, oy, obw, obh] = outer.bbox;
        // A merged bounding box can also contain the combo ring around the starting platform.
        let left = (rx0 + ox) as f64;
        if face_x.is_some_and(|x| !(left..left + obw as f64).contains(&x)) {
            continue;
        }
        let (ocx_local, ocy_local) = outer.centroid();
        let o_bbox_cx = ox as f64 + (obw - 1) as f64 * 0.5;
        let o_bbox_cy = oy as f64 + (obh - 1) as f64 * 0.5;

        for &inner in &candidates {
            if outer.id == inner.id {
                continue;
            }
            let [ix, iy, ibw, ibh] = inner.bbox;
            // Coplanar circular rings shrink equally on both screen axes.
            // A disc surrounded by a square deck fails this comparison.
            let rx = ibw as f64 / obw as f64;
            let ry = ibh as f64 / obh as f64;
            if !profile.inner_diameter_fraction.contains(&rx)
                || !profile.inner_diameter_fraction.contains(&ry)
            {
                continue;
            }
            if ix + pad < ox
                || iy + pad < oy
                || ix + ibw > ox + obw + pad
                || iy + ibh > oy + obh + pad
            {
                continue;
            }
            let (icx_local, icy_local) = inner.centroid();
            let i_bbox_cx = ix as f64 + (ibw - 1) as f64 * 0.5;
            let i_bbox_cy = iy as f64 + (ibh - 1) as f64 * 0.5;

            let dx_c = (ocx_local - icx_local)
                .abs()
                .min((o_bbox_cx - i_bbox_cx).abs());
            let dy_c = (ocy_local - icy_local)
                .abs()
                .min((o_bbox_cy - i_bbox_cy).abs());
            if dx_c > tol_x || dy_c > tol_y {
                continue;
            }

            // Inspect the middle half of the disc. A cut beside the rounded
            // center can miss both center lines, especially after mirroring.
            let on_disc = |x, y| ccl.labels[y * rw + x] == inner.id;
            let pixel = |x, y| bgr_at(frame, rx0 + x, ry0 + y);
            let light = |x, y| pixel(x, y).into_iter().map(i32::from).sum::<i32>();
            let mut gaps = (iy + ibh / 4..iy + ibh - ibh / 4)
                .flat_map(|y| (ix + ibw / 4..ix + ibw - ibw / 4).map(move |x| (x, y)))
                .filter(|&(x, y)| !on_disc(x, y));
            let darkest = gaps.clone().min_by_key(|&(x, y)| light(x, y));
            let obscured = darkest.is_some_and(|(x, y)| {
                // Only the highlight pass can split a surface at a dim sample.
                // Require a single compact dip enclosed by the same component.
                if !highlights_only || x < 2 || y < 2 || x + 2 >= rw || y + 2 >= rh
                    || gaps.any(|(a, b)| a.abs_diff(x) > 1 || b.abs_diff(y) > 1)
                    || (0..5).any(|i| !on_disc(x - 2 + i, y - 2) || !on_disc(x - 2 + i, y + 2)
                        || !on_disc(x - 2, y - 2 + i) || !on_disc(x + 2, y - 2 + i))
                {
                    return true;
                }
                // An unscaled speck leaves all eight adjacent pixels intact.
                let face = pixel(x - 1, y);
                if (y - 1..=y + 1).all(|b| (x - 1..=x + 1).all(|a| {
                    (a, b) == (x, y) || (on_disc(a, b) && pixel(a, b) == face)
                })) {
                    return false;
                }
                // A straight cut can be separable too. Exclude plateaus and
                // elongated profiles in each channel before testing the corners.
                let bg = row_bg_at(frame, &[], ry0 + y);
                if (0..3).any(|c| {
                    let at = |x, y| i32::from(pixel(x, y)[c]);
                    // Estimate the undisturbed level from opposite ends of each axis.
                    // A shaded edge must not set the reference for the other axis.
                    let center = at(x, y);
                    let mixed = center - i32::from(bg[c]);
                    let mut loss = [(1, 0), (0, 1)].map(|(dx, dy)| {
                        let (lo, hi) = (at(x - 2 * dx, y - 2 * dy), at(x + 2 * dx, y + 2 * dy));
                        let (a, b) = (at(x - dx, y - dy), at(x + dx, y + dy));
                        let rim = (lo + hi + 1) / 2;
                        (2 * rim - a - b, a.max(b) - lo.min(hi), rim - center)
                    });
                    loss.sort_unstable();
                    let [(weak, edge, low), (strong, _, high)] = loss;
                    edge >= 0 || weak >= low || strong >= high || mixed >= strong || mixed <= strong - weak
                }) {
                    return true;
                }
                // Bilinear weights separate along the two axes. A corner's
                // loss times the peak must equal the product of the axial
                // losses, within one rounding level per channel. A missing
                // quadrant can otherwise look like two plausible profiles.
                let surface = light(x - 2, y).min(light(x + 2, y))
                    .min(light(x, y - 2)).min(light(x, y + 2));
                [x - 1, x + 1].into_iter().any(|a| [y - 1, y + 1].into_iter().any(|b| {
                    // Estimate the local surface from the enclosing rim.
                    let rim = (light(2 * a - x, b) + light(a, 2 * b - y)) / 2;
                    let peak = rim - light(x, y);
                    let corner = light(a, b);
                    let (h, v) = (light(a, y), light(x, b));
                    let product = (rim - h) * (rim - v);
                    let shoulder = h.max(v);
                    peak <= 0 || (peak * (rim - corner) - product).abs() > 3 * peak
                        || (shoulder < surface && !(shoulder < corner && corner < rim))
                }))
            });
            // A cut can distort the inner bounds. Only a rejection may survive
            // that distortion, and it still requires the concentric dark groove.
            if !obscured && rx.min(ry) < profile.min_axis_ratio_agreement * rx.max(ry) {
                continue;
            }

            // Compute outer mean V and verify there is an intermediate darker metallic groove.
            let mut o_v_sum = 0u64;
            let mut o_cnt = 0u64;
            for ly in oy..oy + obh {
                for lx in ox..ox + obw {
                    if ccl.labels[ly * rw + lx] == outer.id {
                        let p = bgr_at(frame, rx0 + lx, ry0 + ly);
                        o_v_sum += u64::from(p[0].max(p[1]).max(p[2]));
                        o_cnt += 1;
                    }
                }
            }
            let outer_mean_v = o_v_sum as f64 / o_cnt.max(1) as f64;

            let mid_cx = 0.5 * (o_bbox_cx + i_bbox_cx);
            let mid_cy = 0.5 * (o_bbox_cy + i_bbox_cy);
            let r_in_x = 0.5 * ibw as f64;
            let r_in_y = 0.5 * ibh as f64;
            let r_out_x = 0.5 * obw as f64;
            let r_out_y = 0.5 * obh as f64;
            let mut groove_rays_with_gap = 0usize;
            let mut groove_dark_rays = 0usize;
            let mut groove_v_min_sum = 0.0;
            for k in 0..16 {
                let ang = std::f64::consts::TAU * (k as f64) / 16.0;
                let ca = ang.cos();
                let sa = ang.sin();
                let mut ray_min_v = f64::INFINITY;
                let mut found_gap = false;
                for frac in [0.22, 0.38, 0.54, 0.70] {
                    let rx_s = r_in_x + frac * (r_out_x - r_in_x);
                    let ry_s = r_in_y + frac * (r_out_y - r_in_y);
                    let gx = (mid_cx + rx_s * ca).round() as isize;
                    let gy = (mid_cy + ry_s * sa).round() as isize;
                    if gx >= 0 && gy >= 0 && (gx as usize) < rw && (gy as usize) < rh {
                        let g_lbl = ccl.labels[gy as usize * rw + gx as usize];
                        if g_lbl != outer.id && g_lbl != inner.id {
                            let p = bgr_at(frame, rx0 + gx as usize, ry0 + gy as usize);
                            let gv = f64::from(p[0].max(p[1]).max(p[2]));
                            found_gap = true;
                            if gv < ray_min_v {
                                ray_min_v = gv;
                            }
                        }
                    }
                }
                if found_gap {
                    groove_rays_with_gap += 1;
                    groove_v_min_sum += ray_min_v;
                    if ray_min_v <= outer_mean_v - 10.0 {
                        groove_dark_rays += 1;
                    }
                }
            }
            if groove_rays_with_gap < 6 {
                continue;
            }
            let groove_mean_v = groove_v_min_sum / groove_rays_with_gap as f64;
            let groove_frac = groove_dark_rays as f64 / groove_rays_with_gap as f64;
            if groove_frac < profile.min_dark_groove_fraction || outer_mean_v - groove_mean_v < profile.min_groove_contrast {
                continue;
            }

            // The outer highlight may include the lit sidewall; the inner disc lies on the face.
            let (center_x, center_y) = if highlights_only {
                (icx_local, icy_local)
            } else {
                (0.5 * (ocx_local + icx_local), 0.5 * (ocy_local + icy_local))
            };
            let cx = rx0 as f64 + center_x;
            let cy = ry0 as f64 + center_y;
            let top_y = (ry0 + oy) as f64;
            let top_width = obw as f64;
            let bbox = [
                (rx0 + ox) as i32,
                (ry0 + oy) as i32,
                obw as i32,
                obh as i32,
            ];
            let score = (outer.area + inner.area) as f64 + 25.0 * groove_frac - 5.0 * (dx_c + dy_c);
            let conf = (0.65 + 0.35 * groove_frac).clamp(0.0, 1.0);
            let mut contour = Vec::with_capacity(16);
            for k in 0..16 {
                let ang = std::f64::consts::TAU * (k as f64) / 16.0;
                contour.push((
                    cx + 0.5 * obw as f64 * ang.cos(),
                    cy + 0.5 * obh as f64 * ang.sin(),
                ));
            }
            if best.as_ref().is_none_or(|(b, _)| score > b.5) {
                best = Some(((cx, cy, top_y, top_width, bbox, score.max(conf), contour), obscured));
            }
        }
    }

    best.map(|((cx, cy, top_y, tw, bbox, score, contour), obscured)| {
        let conf = (0.7 + (score / 1000.0).min(0.28)).clamp(0.0, 0.99);
        ((cx, cy, top_y, tw, bbox, conf, contour), obscured)
    })
}

// -----------------------------------------------------------------------------
// 2. VinylRecord (dark disc + saturated red label CCL + dy_comp = -1.5 * scale_y)
// -----------------------------------------------------------------------------
fn detect_vinyl_record(
    frame: &Frame,
    bg: &[u8],
    piece: &Piece,
    chosen: &Block,
    cfg: &Config,
) -> Option<SpecialRefinement> {
    let profile = &CATALOG.vinyl_record;
    let [bx_i, by_i, bw_i, bh_i] = chosen.bbox;
    if bw_i < 16 || bh_i < 10 {
        return None;
    }
    let (sx, sy, _) = scale_factors(frame, cfg);
    let s_area = sx * sy;
    let x0 = bx_i.max(0) as usize;
    let y0 = by_i.max(0) as usize;
    let x1 = (bx_i + bw_i).min(frame.width as i32).max(0) as usize;
    let max_disc_h = ((0.85 * bw_i as f64).ceil() as usize).min(bh_i as usize);
    let y1 = (y0 + max_disc_h).min(frame.height);
    if x1 <= x0 + 8 || y1 <= y0 + 6 {
        return None;
    }
    let rw = x1 - x0;
    let rh = y1 - y0;

    let mut red_mask = vec![0u8; rw * rh];
    let mut dark_mask = vec![0u8; rw * rh];
    let mut red_cnt = 0usize;
    let mut dark_cnt = 0usize;

    for ly in 0..rh {
        let y = y0 + ly;
        let bg_y = row_bg_at(frame, bg, y);
        for lx in 0..rw {
            let x = x0 + lx;
            let p = bgr_at(frame, x, y);
            let (h, s, v, _) = bgr_to_hsv(p);
            let (b, g, r) = (i32::from(p[0]), i32::from(p[1]), i32::from(p[2]));
            if (h <= 14 || h >= 165) && s >= 90 && r > g + 35 && r > b + 35 {
                red_mask[ly * rw + lx] = 255;
                red_cnt += 1;
            }
            // The record can be charcoal or lit grey. Compare the neutral disc
            // with the local backdrop; the enclosed red label identifies it.
            let bg_value = i32::from(*bg_y.iter().max().unwrap());
            if (v <= 75 && (bg_dist(p, bg_y) >= 12 || v <= 60))
                || (s <= 18 && bg_value - v >= 50)
            {
                dark_mask[ly * rw + lx] = 255;
                dark_cnt += 1;
            }
        }
    }

    let min_red_area = (10.0 * s_area).round().max(6.0) as usize;
    let min_disc_area = (60.0 * s_area).round().max(30.0) as usize;
    if red_cnt < min_red_area || dark_cnt < min_disc_area {
        return None;
    }

    let red_ccl = two_pass_ccl(&red_mask, rw, rh);
    let best_red = red_ccl
        .stats
        .iter()
        .filter(|st| {
            let [_, _, rbw, rbh] = st.bbox;
            let aspect = rbw as f64 / rbh.max(1) as f64;
            let (rcx_l, rcy_l) = st.centroid();
            let rcx = x0 as f64 + rcx_l;
            st.area >= min_red_area
                && profile.label_width_to_height.contains(&aspect)
                && (rcx - chosen.x).abs() <= 0.35 * bw_i as f64
                && valid_target_geometry(frame, piece, rcx, y0 as f64 + rcy_l, cfg)
        })
        .max_by_key(|st| st.area)?;

    let dark_ccl = two_pass_ccl(&dark_mask, rw, rh);
    let [rlx, rly, rlbw, rlbh] = best_red.bbox;
    let pad = 4usize;
    let disc = dark_ccl
        .stats
        .iter()
        .filter(|st| {
            let [dx, dy, dbw, dbh] = st.bbox;
            let aspect = dbw as f64 / dbh.max(1) as f64;
            st.area >= min_disc_area
                && profile.disc_width_to_height.contains(&aspect)
                && dbw as f64 >= rlbw as f64 * profile.min_disc_to_label_width
                && (dx as f64 + dbw as f64 * 0.5 - (rlx as f64 + rlbw as f64 * 0.5)).abs()
                    <= profile.max_label_offset_x_fraction * dbw as f64
                && (dy as f64 + dbh as f64 * 0.5 - (rly as f64 + rlbh as f64 * 0.5)).abs()
                    <= profile.max_label_offset_y_fraction * dbh as f64
                && dx <= rlx + pad
                && dy <= rly + pad
                && dx + dbw + pad >= rlx + rlbw
                && dy + dbh + pad >= rly + rlbh
        })
        .max_by_key(|st| st.area)?;

    let (rl_cx, rl_cy) = best_red.centroid();
    let (dc_cx, dc_cy) = disc.centroid();
    let label_cx = x0 as f64 + rl_cx;
    let label_cy = y0 as f64 + rl_cy;
    let disc_cx = x0 as f64 + dc_cx;
    let disc_cy = y0 as f64 + dc_cy;

    let dy_comp = -1.5 * sy;
    let cx = 0.65 * label_cx + 0.35 * disc_cx;
    let top_y = (y0 + disc.bbox[1]) as f64;
    let cy = (0.65 * label_cy + 0.35 * disc_cy + dy_comp).max(top_y + 1.0);
    let top_width = disc.bbox[2] as f64;

    let contour = vec![
        ((x0 + disc.bbox[0]) as f64, top_y),
        ((x0 + disc.bbox[0] + disc.bbox[2]) as f64, top_y),
        (
            (x0 + disc.bbox[0] + disc.bbox[2]) as f64,
            (y0 + disc.bbox[1] + disc.bbox[3]) as f64,
        ),
        (
            (x0 + disc.bbox[0]) as f64,
            (y0 + disc.bbox[1] + disc.bbox[3]) as f64,
        ),
    ];

    Some(SpecialRefinement {
        obscured: false,
        kind: SpecialKind::VinylRecord,
        x: cx,
        y: cy,
        top_y,
        top_width,
        confidence: 0.92,
        contour,
    })
}

// -----------------------------------------------------------------------------
// 3. RubiksCube (top sticker lattice and projected side columns, +10)
// -----------------------------------------------------------------------------
// A top face has two diagonal sticker axes. The adjacent faces continue
// downwards with vertical columns, a projection absent from flat patterns.
fn detect_rubiks_cube(
    frame: &Frame,
    bg: &[u8],
    roi: [usize; 4],
    piece: &Piece,
    chosen: Option<&Block>,
    cfg: &Config,
) -> Option<Surface> {
    let profile = &CATALOG.rubiks_cube;
    let [rx, ry, rw, search_height] = roi;
    let (sx, _, _) = scale_factors(frame, cfg);
    let slope = cfg.f("axis_slope");
    // The target-center search may end at the pawn's feet. Its side
    // stickers can extend below that line even for a valid short jump.
    let rh = (search_height + (130.0 * sx).ceil() as usize).min(frame.height - ry);
    let mut mask = vec![0u8; rw * rh];
    // Separate sticker interiors across both light and dark seams, including
    // adjacent stickers of the same hue. A central dot can leave a hole.
    for ly in 1..rh - 1 {
        let y = ry + ly;
        let background = row_bg_at(frame, bg, y);
        for lx in 1..rw - 1 {
            let x = rx + lx;
            let p = bgr_at(frame, x, y);
            if bg_dist(p, background) >= 16
                && [(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)]
                    .iter()
                    .all(|&(nx, ny)| bg_dist(p, bgr_at(frame, nx, ny)) < 9)
            {
                mask[ly * rw + lx] = 1;
            }
        }
    }
    let components = two_pass_ccl(&mask, rw, rh);
    let top_tiles: Vec<_> = components
        .stats
        .iter()
        .filter(|s| {
            let [_, _, w, h] = s.bbox;
            (8.0 * sx..=85.0 * sx).contains(&(w as f64))
                && (h as f64 - w as f64 * slope).abs() <= 0.25 * w as f64
                && s.area >= w * h / 4
        })
        .collect();
    let at = |x: f64, y: f64| -> Option<&ComponentStats> {
        let (ix, iy) = (x.round() as isize, y.round() as isize);
        if !(0..rw as isize).contains(&ix) || !(0..rh as isize).contains(&iy) {
            return None;
        }
        let id = components.labels[iy as usize * rw + ix as usize];
        id.checked_sub(1).map(|i| &components.stats[i as usize])
    };
    let mut best = None;
    let mut best_support = 0;
    // Opposite stickers locate the center even if a pawn obscures one
    // corner, or a painted center mark breaks the middle sticker.
    for first in &top_tiles {
        let (ax, ay) = first.centroid();
        for second in &top_tiles {
            let (bx, by) = second.centroid();
            let span_x = bx - ax;
            let span_y = (by - ay) / slope;
            let (span, offset) = if span_x > span_y {
                (span_x, span_y)
            } else {
                (span_y, span_x)
            };
            let dx = span / 4.0;
            let dy = dx * slope;
            if offset.abs() > 0.3 * dx
                || !(0.45 * dx..=2.0 * dx).contains(&(first.bbox[2] as f64))
                || !(0.45 * dx..=2.0 * dx).contains(&(second.bbox[2] as f64))
            {
                continue;
            }
            let (mx, my) = ((bx + ax) * 0.5, (by + ay) * 0.5);
            let (cx, cy) = (mx + rx as f64, my + ry as f64);
            let half_width = 3.0 * dx;
            let half_height = 3.0 * dy;
            let face_distance = |x: f64, y: f64| (x - cx).abs() + (y - cy).abs() / slope;
            if my >= search_height as f64
                || !valid_target_geometry(frame, piece, cx, cy, cfg)
                || face_distance(piece.x, piece.y) <= half_width
                || chosen.is_some_and(|b| {
                    (b.x - cx).abs() > half_width
                        || (b.top_y - (cy - half_height)).abs() > half_height
                })
            {
                continue;
            }
            let supports = |x: f64, y: f64, side: bool| {
                // Try either side of a center mark as well as the center itself.
                [0.0, -0.35, 0.35].into_iter().any(|offset| {
                    at(x + offset * dx, y).is_some_and(|s| {
                        let (tx, ty) = s.centroid();
                        let [_, _, w, h] = s.bbox;
                        let shape = if side {
                            h > w && (0.45 * dx..=1.1 * dx).contains(&(w as f64))
                        } else {
                            w > h && (0.45 * dx..=2.0 * dx).contains(&(w as f64))
                        };
                        shape && (tx - x).abs() <= 0.25 * dx && (ty - y).abs() <= 0.35 * dy
                    })
                })
            };
            let top = (-1..=1)
                .flat_map(|u| (-1..=1).map(move |v| (u, v)))
                .filter(|&(u, v)| {
                    supports(
                        mx + f64::from(u - v) * dx,
                        my + f64::from(u + v) * dy,
                        false,
                    )
                })
                .count();
            if top < profile.min_top_tiles {
                continue;
            }
            // A projected vertical sticker pitch is about 1.5 times the
            // diagonal step's vertical component on the rendered cube.
            let pitch = 1.5 * dy;
            let columns = [-1.0, 1.0]
                .into_iter()
                .flat_map(|sign| {
                    [0.5, 1.5, 2.5].map(|col| (mx + sign * col * dx, my + (3.0 - col) * dy))
                })
                .filter(|&(x, edge)| {
                    supports(x, edge + 0.5 * pitch, true) && supports(x, edge + 1.5 * pitch, true)
                })
                .count();
            if columns < profile.min_side_columns || top + columns <= best_support {
                continue;
            }
            best_support = top + columns;
            let hull = vec![
                (cx, cy - half_height),
                (cx + half_width, cy),
                (cx, cy + half_height),
                (cx - half_width, cy),
            ];
            let (_, _, top_y, width, bbox) = hull_summary(&hull)?;
            best = Some((
                cx,
                cy,
                top_y,
                width,
                bbox,
                0.90 + 0.005 * columns as f64,
                hull,
            ));
        }
    }
    best
}

// -----------------------------------------------------------------------------
// 4. ConvenienceStore (red/yellow stripe clustering + convex hull, +15)
// -----------------------------------------------------------------------------
#[derive(Clone, Copy)]
struct StripeFrag {
    bbox: [usize; 4], // frame coords
    cx: f64,
    cy: f64,
    area: usize,
    is_red: bool,
}

fn bbox_gap(a: [usize; 4], b: [usize; 4]) -> f64 {
    let ax1 = a[0] + a[2];
    let ay1 = a[1] + a[3];
    let bx1 = b[0] + b[2];
    let by1 = b[1] + b[3];
    let dx = if ax1 < b[0] {
        b[0] - ax1
    } else if bx1 < a[0] {
        a[0] - bx1
    } else {
        0
    };
    let dy = if ay1 < b[1] {
        b[1] - ay1
    } else if by1 < a[1] {
        a[1] - by1
    } else {
        0
    };
    (dx as f64).hypot(dy as f64)
}

fn detect_convenience_store(
    frame: &Frame,
    bg: &[u8],
    roi: [usize; 4],
    chosen: Option<&Block>,
    cfg: &Config,
) -> Option<Surface> {
    let profile = &CATALOG.convenience_store;
    let [rx0, ry0, rw, rh] = roi;
    let (sx, sy, _) = scale_factors(frame, cfg);
    let s_area = sx * sy;

    let mut red_mask = vec![0u8; rw * rh];
    let mut yel_mask = vec![0u8; rw * rh];
    let (mut red_cnt, mut yel_cnt) = (0usize, 0usize);

    for ly in 0..rh {
        let y = ry0 + ly;
        let bg_y = row_bg_at(frame, bg, y);
        for lx in 0..rw {
            let x = rx0 + lx;
            let p = bgr_at(frame, x, y);
            if bg_dist(p, bg_y) < 15 {
                continue;
            }
            let (h, s, v, _) = bgr_to_hsv(p);
            let (b, g, r) = (i32::from(p[0]), i32::from(p[1]), i32::from(p[2]));
            if (h <= 14 || h >= 165)
                && s >= 110
                && v >= 75
                && r > g + 50
                && r > b + 55
                && b * 10 <= r * 5
            {
                red_mask[ly * rw + lx] = 255;
                red_cnt += 1;
            } else if (15..=35).contains(&h) && s >= 75 && v >= 95 && r > b + 25 && g > b + 15 {
                yel_mask[ly * rw + lx] = 255;
                yel_cnt += 1;
            }
        }
    }

    let min_frag_area = (8.0 * s_area).round().max(4.0) as usize;
    if red_cnt < min_frag_area || yel_cnt < min_frag_area {
        return None;
    }

    let red_ccl = two_pass_ccl(&red_mask, rw, rh);
    let yel_ccl = two_pass_ccl(&yel_mask, rw, rh);
    let mut frags: Vec<StripeFrag> = Vec::new();

    let min_stripe_width = profile.min_stripe_thickness_at_reference * sx;
    for (ccl, is_red) in [(&red_ccl, true), (&yel_ccl, false)] {
        for st in &ccl.stats {
            // Antialiased edges on a single orange face can be red and yellow.
            if st.area >= min_frag_area && st.area as f64 >= min_stripe_width * st.bbox[3] as f64 {
                let (cx_l, cy_l) = st.centroid();
                frags.push(StripeFrag {
                    bbox: [rx0 + st.bbox[0], ry0 + st.bbox[1], st.bbox[2], st.bbox[3]],
                    cx: rx0 as f64 + cx_l,
                    cy: ry0 as f64 + cy_l,
                    area: st.area,
                    is_red,
                });
            }
        }
    }
    if frags.len() < 2 {
        return None;
    }

    let est_w = chosen.map_or(0.0, |b| f64::from(b.bbox[2]));
    let prox_gap = if est_w > 1.0 {
        (0.35 * est_w).max(12.0 * sx)
    } else {
        (48.0 * sx).max(16.0)
    };
    let max_span = if est_w > 1.0 {
        (1.35 * est_w).max(60.0 * sx)
    } else {
        260.0 * sx
    };

    let mut visited = vec![false; frags.len()];
    let mut best_cluster: Option<(Vec<usize>, usize)> = None;
    let min_color_area = (12.0 * s_area).round().max(6.0) as usize;

    for i in 0..frags.len() {
        if visited[i] {
            continue;
        }
        visited[i] = true;
        let mut queue = vec![i];
        let mut head = 0usize;
        while head < queue.len() {
            let cur = queue[head];
            head += 1;
            for j in 0..frags.len() {
                if visited[j] {
                    continue;
                }
                let gap = bbox_gap(frags[cur].bbox, frags[j].bbox);
                let cdist = (frags[cur].cx - frags[j].cx).hypot(frags[cur].cy - frags[j].cy);
                if gap <= prox_gap && cdist <= max_span {
                    visited[j] = true;
                    queue.push(j);
                }
            }
        }

        // An awning repeats its stripes across one band. Two adjacent
        // single-colour cube faces can supply both colours but no such band.
        let alternating = queue.iter().any(|&middle| {
            let m = &frags[middle];
            let [mx, _, mw, mh] = m.bbox;
            if mh <= mw {
                return false;
            }
            let mut left = false;
            let mut right = false;
            for &j in &queue {
                let f = &frags[j];
                let [x, y, w, h] = f.bbox;
                if f.is_red != m.is_red && h > w
                    && (y as f64..(y + h) as f64).contains(&m.cy)
                {
                    left |= x + w <= mx;
                    right |= x >= mx + mw;
                }
            }
            left && right
        });
        if !alternating {
            continue;
        }
        let mut r_area = 0usize;
        let mut y_area = 0usize;
        let (mut min_x, mut max_x, mut min_y, mut max_y) = (usize::MAX, 0usize, usize::MAX, 0usize);
        for &idx in &queue {
            let f = &frags[idx];
            if f.is_red {
                r_area += f.area;
            } else {
                y_area += f.area;
            }
            min_x = min_x.min(f.bbox[0]);
            min_y = min_y.min(f.bbox[1]);
            max_x = max_x.max(f.bbox[0] + f.bbox[2]);
            max_y = max_y.max(f.bbox[1] + f.bbox[3]);
        }
        let span_w = (max_x - min_x) as f64;
        let span_h = (max_y - min_y).max(1) as f64;
        let aspect = span_w / span_h;
        let cx = (min_x + max_x) as f64 * 0.5;
        let cy = (min_y + max_y) as f64 * 0.5;
        if chosen.is_some_and(|b| (cx - b.x).abs() + (cy - b.y).abs() / cfg.f("axis_slope")
            > 0.5 * b.top_width)
        {
            continue;
        }
        if r_area >= min_color_area
            && y_area >= min_color_area
            && span_w >= 28.0 * sx
            && span_w <= 260.0 * sx
            && profile.stripe_band_width_to_height.contains(&aspect)
        {
            let total_area = r_area + y_area;
            if best_cluster.as_ref().is_none_or(|b| total_area > b.1) {
                best_cluster = Some((queue, total_area));
            }
        }
    }

    let (cluster, total_area) = best_cluster?;
    let mut pts = Vec::with_capacity(cluster.len() * 4);
    for idx in cluster {
        let [x, y, w, h] = frags[idx].bbox;
        pts.push((x as f64, y as f64));
        pts.push(((x + w) as f64, y as f64));
        pts.push(((x + w) as f64, (y + h) as f64));
        pts.push((x as f64, (y + h) as f64));
    }
    let hull = convex_hull_2d(&pts);
    let (cx, cy, top_y, top_width, bbox) = hull_summary(&hull)?;
    let conf = (0.76 + (total_area as f64 / (1500.0 * s_area)).min(0.22)).clamp(0.0, 0.99);
    Some((cx, cy, top_y, top_width, bbox, conf, hull))
}

// -----------------------------------------------------------------------------
// 5. MedicineBottle (tall bottle top ellipse ring enhancement in upper 0.35*bw band)
// -----------------------------------------------------------------------------
fn enhance_bottle_cap_in_bbox(
    frame: &Frame,
    bg: &[u8],
    bbox: [i32; 4],
    expected_cx: f64,
    cfg: &Config,
) -> Option<Surface> {
    let profile = &CATALOG.medicine_bottle;
    let [bx, by, bw, bh] = bbox;
    if bw < 14 || bh <= 0 || (bh as f64) <= profile.min_body_height_to_width * (bw as f64) {
        return None;
    }
    let (sx, sy, _) = scale_factors(frame, cfg);
    let s_area = sx * sy;

    let pad_x = (4.0 * sx).round() as i32;
    let ext_up = (0.50 * bw as f64).round() as i32;
    let band_h = ((0.35 * bw as f64).ceil() as i32).max(10);

    let x0 = (bx - pad_x).max(0) as usize;
    let x1 = (bx + bw + pad_x).min(frame.width as i32).max(0) as usize;
    let y0 = (by - ext_up).max(0) as usize;
    let y1 = (by + band_h).min(frame.height as i32).max(0) as usize;
    if x1 <= x0 + 6 || y1 <= y0 + 4 {
        return None;
    }
    let rw = x1 - x0;
    let rh = y1 - y0;

    let is_cap_material = |p| {
        let (_, s, v, _) = bgr_to_hsv(p);
        v >= 195 && s <= 55
    };
    let mut mask = vec![0u8; rw * rh];
    let mut fg_cnt = 0usize;
    for ly in 0..rh {
        let y = y0 + ly;
        let bg_y = row_bg_at(frame, bg, y);
        for lx in 0..rw {
            let x = x0 + lx;
            let p = bgr_at(frame, x, y);
            if is_cap_material(p) {
                let d_bg = bg_dist(p, bg_y);
                let mut grad = 0i32;
                if x > 0 && x + 1 < frame.width && y > 0 && y + 1 < frame.height {
                    let pl = bgr_at(frame, x - 1, y);
                    let pr = bgr_at(frame, x + 1, y);
                    let pu = bgr_at(frame, x, y - 1);
                    let pd = bgr_at(frame, x, y + 1);
                    let vl = i32::from(pl[0].max(pl[1]).max(pl[2]));
                    let vr = i32::from(pr[0].max(pr[1]).max(pr[2]));
                    let vu = i32::from(pu[0].max(pu[1]).max(pu[2]));
                    let vd = i32::from(pd[0].max(pd[1]).max(pd[2]));
                    grad = (vr - vl).abs() + (vd - vu).abs();
                }
                if d_bg >= 8 || grad >= 12 {
                    mask[ly * rw + lx] = 255;
                    fg_cnt += 1;
                }
            }
        }
    }

    let min_area = (18.0 * s_area).round().max(10.0) as usize;
    if fg_cnt < min_area {
        return None;
    }

    let ccl = two_pass_ccl(&mask, rw, rh);
    let in_score = contains_bbox(score_bounds(frame, cfg), bbox);
    let cap = ccl
        .stats
        .iter()
        .filter(|st| {
            let [_, cy_l, cbw, cbh] = st.bbox;
            let aspect = cbw as f64 / cbh.max(1) as f64;
            let (ccx_l, ccy_l) = st.centroid();
            let ccx = x0 as f64 + ccx_l;
            let cap_bot = (y0 + cy_l + cbh) as i32;
            st.area >= min_area
                && cap_bot >= by - 4
                && (cbw as f64) >= profile.min_cap_to_body_width * (bw as f64)
                && (cbw as f64) <= profile.max_cap_to_body_width * (bw as f64) + 4.0
                && profile.cap_width_to_height.contains(&aspect)
                && (ccx - expected_cx).abs() <= 0.28 * (bw as f64)
                // A hollow score digit can supply a bright rim around a dark center.
                && (!in_score || is_cap_material(bgr_at(
                    frame, x0 + ccx_l.round() as usize, y0 + ccy_l.round() as usize,
                )))
        })
        .max_by_key(|st| st.area)?;

    let (cx_l, cy_l) = cap.centroid();
    let cx = x0 as f64 + cx_l;
    let cy = y0 as f64 + cy_l;
    let top_y = (y0 + cap.bbox[1]) as f64;
    let top_width = cap.bbox[2] as f64;
    let cap_bbox = [
        (x0 + cap.bbox[0]) as i32,
        (y0 + cap.bbox[1]) as i32,
        cap.bbox[2] as i32,
        cap.bbox[3] as i32,
    ];
    let mut contour = Vec::with_capacity(12);
    for k in 0..12 {
        let ang = std::f64::consts::TAU * (k as f64) / 12.0;
        contour.push((
            cx + 0.5 * cap.bbox[2] as f64 * ang.cos(),
            cy + 0.5 * cap.bbox[3] as f64 * ang.sin(),
        ));
    }
    Some((cx, cy, top_y, top_width, cap_bbox, 0.86, contour))
}

// A bright cap also occurs on ordinary columns. Measure the blue label below
// it relative to cap width, excluding the colour of the backdrop on each row.
fn has_blue_bottle_label(frame: &Frame, bg: &[u8], cx: f64, cy: f64, width: f64) -> bool {
    let mut blue = 0;
    for row in 0..5 {
        let y = (cy + (0.90 + 0.10 * row as f64) * width).round() as i32;
        if !(0..frame.height as i32).contains(&y) {
            continue;
        }
        let bg_y = row_bg_at(frame, bg, y as usize);
        for col in -2..=2 {
            let x = (cx + 0.14 * col as f64 * width).round() as i32;
            if !(0..frame.width as i32).contains(&x) {
                continue;
            }
            let pixel = bgr_at(frame, x as usize, y as usize);
            let [b, g, r] = pixel.map(i32::from);
            if b - r >= 32 && g - r >= 15 && b - g >= 12 && bg_dist(pixel, bg_y) >= 16 {
                blue += 1;
            }
        }
    }
    blue as f64 >= 25.0 * CATALOG.medicine_bottle.min_blue_label_fraction
}

pub(super) fn supports_bottle_lid(
    frame: &Frame, bg: &[u8], (cx, cy): (f64, f64), width: f64,
) -> bool {
    if !has_blue_bottle_label(frame, bg, cx, cy, width) {
        return false;
    }
    // Follow the pale neck from the front rim down towards the label.
    let top = (cy + 0.31 * width).round() as usize;
    let bottom = (cy + 0.54 * width).round() as usize;
    bottom < frame.height && (top..=bottom).all(|y| {
        let backdrop = row_bg_at(frame, bg, y);
        [-0.18, 0., 0.18].into_iter().filter(|offset| {
            let x = (cx + offset * width).round() as usize;
            let p = bgr_at(frame, x, y);
            let light = *p.iter().min().unwrap();
            light >= 216 && p.iter().all(|&v| v - light <= 8) && bg_dist(p, backdrop) >= 12
        }).count() >= 2
    })
}

// The label and rounded base locate a possible lid, never an aim.
pub(super) fn bottle_lid_from_body(
    frame: &Frame, bg: &[u8], block: &Block, joined: Option<(f64, f64)>, slope: f64,
) -> Option<(f64, f64)> {
    let [x, y, w, h] = block.bbox.map(f64::from);
    let (cx, w, bottom) = match joined {
        Some((width, base)) => (block.x, width, base),
        None => (x + (w - 1.) * 0.5, w, y + h - 1.),
    };
    let profile = &CATALOG.medicine_bottle;
    let width = profile.lid_to_body_width * w;
    let lid_y = bottom - profile.lid_to_base_in_body_widths * w;
    // A joined flank locates the lid even with a covered base if the visible
    // top is within one projected body radius. A blue face alone is insufficient.
    let aligned = joined.is_some() && (y - lid_y).abs() <= 0.5 * w * slope;
    let base_y = (bottom - 0.10 * w).round().clamp(y, bottom) as usize;
    ((joined.is_some() || y > lid_y + 0.5 * width * slope)
        && has_blue_bottle_label(frame, bg, cx, lid_y, width)
        && (aligned || [-0.18, 0., 0.18].into_iter().all(|offset| {
            let p = bgr_at(frame, (cx + w * offset).round() as usize, base_y);
            let light = *p.iter().min().unwrap();
            light >= 216 && p.iter().all(|&v| v - light <= 3)
        }))).then_some((lid_y, width))
}

fn recover_capped_target(
    frame: &Frame,
    bg: &[u8],
    block_mask: &[u8],
    roi: [usize; 4],
    cfg: &Config,
) -> Option<(Surface, Option<(f64, f64, i32)>)> {
    let total = frame.width.checked_mul(frame.height)?;
    if block_mask.len() < total {
        return None;
    }
    let [rx0, ry0, rw, rh] = roi;
    let (sx, sy, _) = scale_factors(frame, cfg);
    let mut sub_mask = vec![0u8; rw * rh];
    for ly in 0..rh {
        let src_off = (ry0 + ly) * frame.width + rx0;
        sub_mask[ly * rw..ly * rw + rw].copy_from_slice(&block_mask[src_off..src_off + rw]);
    }
    let ccl = two_pass_ccl(&sub_mask, rw, rh);
    let min_bw = (16.0 * sx).round().max(8.0) as usize;
    let min_bh = (28.0 * sy).round().max(14.0) as usize;

    let mut best = None;
    for st in &ccl.stats {
        let [lx, ly, bw, bh] = st.bbox;
        if bw < min_bw || bh < min_bh {
            continue;
        }
        let bbox = [
            (rx0 + lx) as i32,
            (ry0 + ly) as i32,
            bw as i32,
            bh as i32,
        ];
        let expected_cx = (rx0 + lx) as f64 + bw as f64 * 0.5;
        if let Some(hit) = enhance_bottle_cap_in_bbox(frame, bg, bbox, expected_cx, cfg) {
            let [cx, cy, cw, ch] = hit.4;
            let left = bbox[0].min(cx);
            let top = bbox[1].min(cy);
            let full_bbox = [
                left,
                top,
                (bbox[0] + bbox[2]).max(cx + cw) - left,
                (bbox[1] + bbox[3]).max(cy + ch) - top,
            ];
            let marker = if has_blue_bottle_label(frame, bg, hit.0, hit.1, hit.3) {
                None
            } else {
                // An ordinary narrow pedestal may have a clear centre marker.
                // Confirm it independently before using this cap-shaped fragment.
                let radius = (hit.3 * 0.65).max(14.0 * sx);
                let Ok(Some(dot)) = crate::vision::find_dot_near(frame, hit.0, hit.1, radius, cfg) else {
                    continue;
                };
                if (dot.0 - hit.0).hypot(dot.1 - hit.1) > hit.3 * 0.28 {
                    continue;
                }
                Some(dot)
            };
            let (x, y) = marker.map_or((hit.0, hit.1), |(x, y, _)| (x, y));
            let candidate = (x, y, hit.2, hit.3, full_bbox, hit.5, hit.6);
            if best.as_ref().is_none_or(|(b, _): &(Surface, _)| candidate.3 > b.3) {
                best = Some((candidate, marker));
            }
        }
    }
    best
}

// -----------------------------------------------------------------------------
// 6. WeChatPay (+5: green WeChat Pay logo + white inner mark)
// -----------------------------------------------------------------------------
pub(crate) enum PaymentRoof {
    Confirmed(f64, f64),
    Ordinary(f64),
    Obscured,
}

pub(crate) fn detect_wechat_pay(
    frame: &Frame,
    piece: &Piece,
    chosen: &Block,
    cfg: &Config,
) -> Option<PaymentRoof> {
    let profile = &CATALOG.wechat_pay;
    let [bx_i, by_i, bw_i, bh_i] = chosen.bbox;
    if bw_i < 16 || bh_i < 12 {
        return None;
    }
    let (sx, sy, _) = scale_factors(frame, cfg);
    let s_area = sx * sy;
    let x0 = bx_i.max(0) as usize;
    let y0 = by_i.max(0) as usize;
    let x1 = (bx_i + bw_i).min(frame.width as i32).max(0) as usize;
    let y1 = (by_i + bh_i).min(frame.height as i32).max(0) as usize;
    if x1 <= x0 + 8 || y1 <= y0 + 8 {
        return None;
    }
    let rw = x1 - x0;
    let rh = y1 - y0;

    let mut green_mask = vec![0u8; rw * rh];
    let mut green_cnt = 0usize;
    for ly in 0..rh {
        let y = y0 + ly;
        for lx in 0..rw {
            let x = x0 + lx;
            let p = bgr_at(frame, x, y);
            let (h, s, _, _) = bgr_to_hsv(p);
            let (b, g, r) = (i32::from(p[0]), i32::from(p[1]), i32::from(p[2]));
            if profile.green_hue.contains(&h) && s >= 90 && g > r + 35 && g > b + 25 {
                green_mask[ly * rw + lx] = 255;
                green_cnt += 1;
            }
        }
    }

    let min_green_area = (profile.min_green_area_at_reference * s_area).round().max(16.0) as usize;
    if green_cnt < min_green_area {
        return None;
    }

    let ccl = two_pass_ccl(&green_mask, rw, rh);
    let min_gw = (10.0 * sx).round().max(6.0) as usize;
    let min_gh = (8.0 * sy).round().max(5.0) as usize;
    let min_white = (profile.min_white_area_at_reference * s_area).round().max(3.0) as usize;

    for st in &ccl.stats {
        let [gx, gy, gw, gh] = st.bbox;
        if st.area < min_green_area || gw < min_gw || gh < min_gh {
            continue;
        }
        // The whole sign must belong to the selected platform. It can be on
        // the facade below the roof, where a top-face diamond would exclude it.
        let hw = gw as f64 * 0.5;
        let hh = gh as f64 * 0.5;
        let dx = (x0 + gx) as f64 + hw - chosen.x;
        let dy = (y0 + gy) as f64 + hh - chosen.y;
        if !profile.logo_width_to_height.contains(&(gw as f64 / gh as f64)) {
            continue;
        }
        let enclosed = dx.abs() + hw <= 0.5 * chosen.top_width
            && dy.abs() + hh <= 0.5 * chosen.top_width;
        let [offset_x, offset_y] = profile.roof_from_facade_sign;
        let roof_x = (x0 + gx) as f64 + hw + offset_x * gw as f64;
        let roof_y = (y0 + gy) as f64 + hh + offset_y * gh as f64;
        // A clipped roof can underestimate its width. A tall facade sign
        // predicts where to look for a separately visible roof marker.
        let nearby_roof = gh > gw && (roof_x - chosen.x).hypot(roof_y - chosen.y) <= 0.60 * gw as f64;
        // Clipping or contact with the piece can shorten the apex fit. The
        // sign must agree with the independent jump axis before tracing the roof.
        let slope = cfg.f("axis_slope");
        let axis_y = piece.y - (chosen.x - piece.x).abs() * slope;
        let gap = crate::vision::scaled_topface_gap(frame.width) as f64;
        let short = gh > gw && chosen.dot.is_none() && chosen.y + gap < axis_y
            && (roof_x - chosen.x).hypot(roof_y - axis_y) <= gap;
        if !enclosed && !nearby_roof && !short {
            continue;
        }
        // Check for a white inner mark inside the green logo bounding box.
        let mut white_in_logo = 0usize;
        for ly in (gy + 1)..(gy + gh).saturating_sub(1) {
            let mut row_left_green = false;
            let mut row_white_pending = 0usize;
            for lx in gx..gx + gw {
                let lbl = ccl.labels[ly * rw + lx];
                if lbl == st.id {
                    if row_left_green && row_white_pending > 0 {
                        white_in_logo += row_white_pending;
                        row_white_pending = 0;
                    }
                    row_left_green = true;
                } else if row_left_green {
                    let p = bgr_at(frame, x0 + lx, y0 + ly);
                    let (_, s, v, mn) = bgr_to_hsv(p);
                    if v >= profile.min_inner_brightness && s <= 35 && (v - mn) <= 32 {
                        row_white_pending += 1;
                    }
                }
            }
        }
        if white_in_logo < min_white || white_in_logo > (st.area * 2) / 3 {
            continue;
        }
        if enclosed {
            return Some(PaymentRoof::Confirmed(chosen.x, chosen.y));
        }
        if nearby_roof {
            let marker = chosen.dot.or_else(|| {
                crate::vision::find_dot_near(frame, roof_x, roof_y, 0.45 * gw as f64, cfg)
                    .ok().flatten()
            });
            if let Some((x, y, _)) = marker {
                if (x - roof_x).hypot(y - roof_y) <= 0.25 * gw as f64
                    && valid_target_geometry(frame, piece, x, y, cfg)
                {
                    return Some(PaymentRoof::Confirmed(x, y));
                }
                continue;
            }
        }
        if short {
            // Trace the uninterrupted surface on both sides of the jump axis.
            // Project each column's two edges back to the apex. A cut or a
            // covered center breaks the opposing slopes of the roof.
            let cx = chosen.x.round() as usize;
            let cy = axis_y.round() as usize;
            let radius = gw / 4;
            if cx < x0 + radius || cx + radius >= x1 || !(y0..y1).contains(&cy) {
                return Some(PaymentRoof::Obscured);
            }
            let color = bgr_at(frame, cx, cy);
            let mut rear_min = y1 as f64;
            let mut rear_max = 0.0_f64;
            let mut front_min = y1 as f64;
            let mut front_max = 0.0_f64;
            for x in cx - radius..=cx + radius {
                let outside = |&y: &usize| bg_dist(bgr_at(frame, x, y), color) > 4;
                let (Some(back), Some(front)) = ((y0..cy).rev().find(outside), (cy..y1).find(outside))
                else { return Some(PaymentRoof::Obscured) };
                let rise = (x as f64 - chosen.x).abs() * slope;
                rear_min = rear_min.min(back as f64 - rise);
                rear_max = rear_max.max(back as f64 - rise);
                front_min = front_min.min(front as f64 + rise);
                front_max = front_max.max(front as f64 + rise);
            }
            // The top of the rear lip and the inner front edge bound the deck.
            let y = (chosen.top_y + (front_min + front_max) * 0.5) * 0.5;
            if rear_max - rear_min <= 2.0 && front_max - front_min <= 2.0
                && rear_max - chosen.top_y <= 2.0 * gap && (y - axis_y).abs() <= gap
                && valid_target_geometry(frame, piece, chosen.x, y, cfg)
            {
                return Some(PaymentRoof::Ordinary(y));
            }
            return Some(PaymentRoof::Obscured);
        }
    }

    None
}

// -----------------------------------------------------------------------------
// 7. MusicBox (+30: ornate pastel pink/lavender + gold gramophone signature)
// -----------------------------------------------------------------------------
fn detect_music_box(
    frame: &Frame,
    bg: &[u8],
    chosen: &Block,
    cfg: &Config,
) -> Option<SpecialRefinement> {
    const MIN_WIDTH: usize = 20;
    const MIN_HEIGHT: usize = 16;
    let [x0, y0, width, height] = clamp_roi(frame, chosen.bbox)?;
    if width < MIN_WIDTH || height < MIN_HEIGHT {
        return None;
    }

    let profile = &CATALOG.music_box;
    let slope = cfg.f("axis_slope");
    let signature = |face_only: bool| {
        let mut sampled = 0usize;
        let mut foreground = 0usize;
        let mut pink = 0usize;
        let mut gold = 0usize;
        let mut cream = 0usize;
        for y in y0..y0 + height {
            let columns = if face_only {
                let half_span = 0.5 * chosen.top_width - (y as f64 - chosen.y).abs() / slope;
                let left = (chosen.x - half_span).ceil() as usize;
                let right = ((chosen.x + half_span).floor() + 1.0) as usize;
                x0.max(left)..(x0 + width).min(right)
            } else {
                x0..x0 + width
            };
            sampled += columns.len();
            let bg_y = row_bg_at(frame, bg, y);
            for x in columns {
                let p = bgr_at(frame, x, y);
                if bg_dist(p, bg_y) < 15 {
                    continue;
                }
                foreground += 1;
                let (h, s, v, _) = bgr_to_hsv(p);
                let (b, g, r) = (i32::from(p[0]), i32::from(p[1]), i32::from(p[2]));
                if (h >= 138 || h <= 10)
                    && (30..=165).contains(&s)
                    && v >= 145
                    && r >= g + 15
                    && (b >= g + 10 || s <= 135)
                {
                    pink += 1;
                } else if (14..=34).contains(&h) && s >= 55 && v >= 150 && r > b + 25 && g > b + 12 {
                    gold += 1;
                } else if v >= 225 && s <= 28 {
                    cream += 1;
                }
            }
        }

        // Even a narrow face needs the colour support required by the smallest eligible box.
        let denom = foreground.max(sampled.max(MIN_WIDTH * MIN_HEIGHT) / 3) as f64;
        let pink_frac = pink as f64 / denom;
        let gold_frac = gold as f64 / denom;
        let ornate_frac = (gold + cream) as f64 / denom;
        (pink_frac >= profile.min_pink_fraction
            && gold_frac >= profile.min_gold_fraction
            && pink_frac + ornate_frac >= profile.min_pink_gold_cream_fraction)
            .then_some((0.75 + (pink_frac + gold_frac).min(0.24)).clamp(0.0, 0.99))
    };

    let confidence = signature(false)?;
    // A merged component can borrow either colour from another platform.
    signature(true)?;
    Some(SpecialRefinement {
        obscured: false,
        kind: SpecialKind::MusicBox,
        x: chosen.x,
        y: chosen.y,
        top_y: chosen.top_y,
        top_width: chosen.top_width,
        confidence,
        contour: Vec::new(),
    })
}

// -----------------------------------------------------------------------------
// Public Hooks for M3 vision.rs
// -----------------------------------------------------------------------------

/// Bound the search by independent foreground evidence already labelled by the block pass.
pub(super) fn detached_regions(
    frame: &Frame,
    bg: &[u8],
    piece: &Piece,
    [ox, oy, ow, oh]: [i32; 4],
    parts: &[[i32; 5]],
    cfg: &Config,
) -> [Option<[i32; 4]>; 2] {
    let clear = |x, y| bg_dist(bgr_at(frame, x, y), row_bg_at(frame, bg, y)) < 8;
    let clear_border = |l, t, r, b| {
        (l..=r).all(|x| clear(x, t) && clear(x, b))
            && (t..=b).all(|y| clear(l, y) && clear(r, y))
    };
    let score = score_bounds(frame, cfg);
    let mut sides: [Option<[usize; 4]>; 2] = [None, None];
    for &[x, y, w, h, _] in parts {
        let cx = f64::from(x) + 0.5 * f64::from(w);
        let cy = f64::from(y) + 0.5 * f64::from(h);
        if (x < ox + ow && x + w > ox && y < oy + oh && y + h > oy)
            || contains_bbox(score, [x, y, w, h])
            || !valid_target_geometry(frame, piece, cx, cy, cfg)
        {
            continue;
        }
        // A thresholded arc can look detached. Check the raw background just
        // outside the component before combining fragments on the same side.
        let Some([l, t, rw, rh]) = clamp_roi(frame, [x - 2, y - 2, w + 4, h + 4]) else {
            continue;
        };
        let (r, b) = (l + rw - 1, t + rh - 1);
        if clear_border(l, t, r, b) {
            let side = sides[usize::from(cx >= piece.x)].get_or_insert([l, t, r, b]);
            *side = [side[0].min(l), side[1].min(t), side[2].max(r), side[3].max(b)];
        }
    }
    sides.map(|side| {
        let [l, t, r, b] = side?;
        let [x, y, w, h] = [l, t, r - l + 1, b - t + 1].map(|v| v as i32);
        ((x + w <= ox || x >= ox + ow || y + h <= oy || y >= oy + oh)
            && clear_border(l, t, r, b)).then_some([x, y, w, h])
    })
}

/// Fragment-recovery pass invoked when standard `find_target` yields `Missing` or fragmented blocks.
pub fn recover_special_target(
    frame: &Frame,
    bg: &[u8],
    block_mask: &[u8],
    piece: &Piece,
    chosen: Option<&Block>,
    search_roi: [i32; 4],
    cfg: &Config,
) -> Option<SpecialDetection> {
    if !frame.valid() {
        return None;
    }
    let roi = clamp_roi(frame, search_roi)?;

    let mut best: Option<SpecialDetection> = None;
    let mut consider = |kind: Option<SpecialKind>, cand: Option<Surface>, dot, obscured| {
        if let Some((cx, cy, top_y, top_width, bbox, conf, contour)) = cand {
            if !valid_target_geometry(frame, piece, cx, cy, cfg) {
                return;
            }
            let det = SpecialDetection {
                obscured,
                kind,
                block: Block {
                    x: cx,
                    y: cy,
                    bbox,
                    area: (bbox[2].max(1) * bbox[3].max(1)),
                    top_y,
                    top_width,
                    dot,
                },
                confidence: conf,
                contour,
            };
            if best.as_ref().is_none_or(|b| det.confidence > b.confidence) {
                best = Some(det);
            }
        }
    };

    consider(
        Some(SpecialKind::RubiksCube),
        detect_rubiks_cube(frame, bg, roi, piece, chosen, cfg),
        None,
        false,
    );
    consider(
        Some(SpecialKind::ConvenienceStore),
        detect_convenience_store(frame, bg, roi, chosen, cfg),
        None,
        false,
    );
    if let Some((ring, obscured)) = detect_silver_pillar(frame, bg, roi, None, cfg) {
        if !obscured || chosen.is_some_and(|b| {
            let [x, y, w, h] = b.bbox.map(f64::from);
            (x..x + w).contains(&ring.0) && (y..y + h).contains(&ring.1)
        }) {
            consider(Some(SpecialKind::SilverPillar), Some(ring), None, obscured);
        }
    }
    if let Some((cap, dot)) = recover_capped_target(frame, bg, block_mask, roi, cfg) {
        consider(dot.is_none().then_some(SpecialKind::MedicineBottle), Some(cap), dot, false);
    }

    best
}

/// Refinement & bonus-classification pass on an already-selected target `Block`.
pub fn refine_and_classify_target(
    frame: &Frame,
    bg: &[u8],
    piece: &Piece,
    chosen: &Block,
    cfg: &Config,
) -> Option<SpecialRefinement> {
    if !frame.valid() {
        return None;
    }

    let bounds = clamp_roi(frame, chosen.bbox)?.map(|v| v as i32);
    let chosen = &Block {
        bbox: bounds,
        ..chosen.clone()
    };

    // Build padded upper-face ROI for structural/bonus recognizers.
    let [bx, by, bw, bh] = chosen.bbox;
    let (sx, _, _) = scale_factors(frame, cfg);
    let pad = (6.0 * sx).round() as i32;
    let upper_h = ((0.78 * bw as f64).ceil() as i32).min(bh.max(1));
    if let Some(roi) = clamp_roi(frame, [bx - pad, by - pad, bw + 2 * pad, upper_h + 2 * pad]) {
        // Match the cube before evaluating the less specific awning colours.
        if let Some((cx, cy, top_y, top_width, _, conf, contour)) =
            detect_rubiks_cube(frame, bg, roi, piece, Some(chosen), cfg)
        {
            return Some(SpecialRefinement {
                obscured: false,
                kind: SpecialKind::RubiksCube,
                x: cx,
                y: cy,
                top_y,
                top_width,
                confidence: conf,
                contour,
            });
        }

        // ConvenienceStore (+15): alternating roof stripes on the selected face.
        if let Some((cx, cy, top_y, top_width, _, conf, contour)) =
            detect_convenience_store(frame, bg, roi, Some(chosen), cfg)
        {
            return Some(SpecialRefinement {
                obscured: false,
                kind: SpecialKind::ConvenienceStore,
                x: cx,
                y: cy,
                top_y,
                top_width,
                confidence: conf,
                contour,
            });
        }
    }

    // 4. MusicBox (+30): ornate pastel pink/lavender + gold gramophone signature
    if let Some(res) = detect_music_box(frame, bg, chosen, cfg) {
        return Some(res);
    }

    // 5. VinylRecord: dark disc + saturated red label CCL + empirical dy_comp
    if let Some(res) = detect_vinyl_record(frame, bg, piece, chosen, cfg) {
        return Some(res);
    }

    // 6. SilverPillar: concentric metallic rings in upper face ROI (check before MedicineBottle)
    if let Some(pillar) = refine_silver_pillar(
        frame, bg, piece, chosen, [bx - pad, by - pad, bw + 2 * pad, upper_h + 2 * pad], cfg,
    ) {
        return Some(pillar);
    }

    // 7. MedicineBottle: tall upright bottle top-ring enhancement in upper 0.35*bw band
    if let Some((cx, cy, top_y, top_width, _, conf, contour)) =
        enhance_bottle_cap_in_bbox(frame, bg, chosen.bbox, chosen.x, cfg)
            .filter(|hit| has_blue_bottle_label(frame, bg, hit.0, hit.1, hit.3))
    {
        return Some(SpecialRefinement {
            obscured: false,
            kind: SpecialKind::MedicineBottle,
            x: cx,
            y: cy,
            top_y,
            top_width,
            confidence: conf,
            contour,
        });
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_frame(w: usize, h: usize, bg: [u8; 3]) -> (Frame, Vec<u8>) {
        let mut bgr = Vec::with_capacity(w * h * 3);
        for _ in 0..(w * h) {
            bgr.extend_from_slice(&bg);
        }
        let mut row_bg = Vec::with_capacity(h * 3);
        for _ in 0..h {
            row_bg.extend_from_slice(&bg);
        }
        (
            Frame {
                width: w,
                height: h,
                bgr,
            },
            row_bg,
        )
    }

    fn set_px(frame: &mut Frame, x: i32, y: i32, color: [u8; 3]) {
        if x >= 0 && y >= 0 && (x as usize) < frame.width && (y as usize) < frame.height {
            let idx = (y as usize * frame.width + x as usize) * 3;
            frame.bgr[idx..idx + 3].copy_from_slice(&color);
        }
    }

    fn fill_ellipse(frame: &mut Frame, cx: f64, cy: f64, rx: f64, ry: f64, color: [u8; 3]) {
        let x0 = (cx - rx - 1.0).floor() as i32;
        let x1 = (cx + rx + 1.0).ceil() as i32;
        let y0 = (cy - ry - 1.0).floor() as i32;
        let y1 = (cy + ry + 1.0).ceil() as i32;
        for y in y0..=y1 {
            for x in x0..=x1 {
                let nx = (f64::from(x) - cx) / rx;
                let ny = (f64::from(y) - cy) / ry;
                if nx * nx + ny * ny <= 1.0 {
                    set_px(frame, x, y, color);
                }
            }
        }
    }

    fn fill_rect(frame: &mut Frame, x: i32, y: i32, w: i32, h: i32, color: [u8; 3]) {
        for yy in y..y + h {
            for xx in x..x + w {
                set_px(frame, xx, yy, color);
            }
        }
    }

    fn default_piece() -> Piece {
        Piece {
            x: 160.0,
            y: 650.0,
            bbox: [142, 590, 36, 74],
            area: 1800,
            tpl_score: 0.9,
            source: "legacy",
            shape_score: 0.0,
        }
    }

    #[test]
    fn bonus_block_points_mapping() {
        assert_eq!(SpecialKind::MusicBox.bonus_points(), Some(30));
        assert_eq!(SpecialKind::ConvenienceStore.bonus_points(), Some(15));
        assert_eq!(SpecialKind::RubiksCube.bonus_points(), Some(10));
        assert_eq!(SpecialKind::WeChatPay.bonus_points(), Some(5));
        assert_eq!(SpecialKind::SilverPillar.bonus_points(), None);
        assert_eq!(SpecialKind::VinylRecord.bonus_points(), None);
        assert_eq!(SpecialKind::MedicineBottle.bonus_points(), None);
    }

    #[test]
    fn two_pass_ccl_merges_u_shape_and_diagonal_components() {
        // 8x6 mask with a U-shape (requires equivalence union) and a separate diagonal line.
        #[rustfmt::skip]
        let mask = [
            1, 0, 1, 0, 0, 0, 0, 0,
            1, 0, 1, 0, 0, 1, 0, 0,
            1, 1, 1, 0, 0, 0, 1, 0,
            0, 0, 0, 0, 0, 0, 0, 1,
            0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 1, 1, 0, 0, 0, 0,
        ];
        let res = two_pass_ccl(&mask, 8, 6);
        assert_eq!(res.stats.len(), 3);
        assert_eq!(res.stats[0].area, 7);
        assert_eq!(res.stats[0].bbox, [0, 0, 3, 3]);
        assert_eq!(res.stats[1].area, 3);
        assert_eq!(res.stats[1].bbox, [5, 1, 3, 3]);
        assert_eq!(res.stats[2].area, 2);
        assert_eq!(res.stats[2].bbox, [2, 5, 2, 1]);
        // All pixels in the U-shape must share label 1.
        assert_eq!(res.labels[0], 1);
        assert_eq!(res.labels[2], 1);
        assert_eq!(res.labels[2 * 8 + 1], 1);
    }

    #[test]
    fn convex_hull_2d_discards_interior_and_collinear_points() {
        let pts = [
            (0.0, 0.0),
            (2.0, 0.0),
            (4.0, 0.0),
            (4.0, 3.0),
            (2.0, 1.5),
            (1.0, 1.0),
            (0.0, 3.0),
            (0.0, 0.0),
        ];
        let hull = convex_hull_2d(&pts);
        assert_eq!(hull.len(), 4);
        assert_eq!(hull, vec![(0.0, 0.0), (4.0, 0.0), (4.0, 3.0), (0.0, 3.0)]);
    }

    #[test]
    fn silver_pillar_concentric_rings_recognized() {
        let cfg = Config::default();
        let (mut frame, bg) = make_frame(553, 1050, [195, 195, 195]);
        let piece = default_piece();
        let (tx, ty) = (350.0, 420.0);
        // Pillar body + concentric bright metallic elliptical rings with dark metallic groove.
        fill_rect(&mut frame, 300, 420, 100, 140, [155, 155, 155]);
        fill_ellipse(&mut frame, tx, ty, 50.0, 29.0, [225, 225, 225]);
        fill_ellipse(&mut frame, tx, ty, 38.0, 22.0, [120, 120, 120]);
        fill_ellipse(&mut frame, tx, ty, 24.0, 14.0, [222, 222, 222]);

        let det = recover_special_target(&frame, &bg, &[], &piece, None, [270, 360, 160, 220], &cfg)
            .expect("SilverPillar should be recovered");
        for roi in [[0, 0, 0, 0], [347, 417, 4, 4], [560, 410, 30, 30]] {
            assert!(recover_special_target(&frame, &bg, &[], &piece, None, roi, &cfg).is_none());
        }
        assert_eq!(det.kind, Some(SpecialKind::SilverPillar));
        assert_eq!(det.kind.and_then(SpecialKind::bonus_points), None);
        assert!((det.block.x - tx).abs() <= 2.5, "got x={}", det.block.x);
        assert!((det.block.y - ty).abs() <= 2.5, "got y={}", det.block.y);
    }

    #[test]
    fn vinyl_record_refines_center_with_dy_compensation() {
        let cfg = Config::default();
        let (mut frame, bg) = make_frame(553, 1050, [215, 210, 200]);
        let (tx, ty) = (340.0, 430.0);
        // Dark vinyl disc + saturated red center label.
        fill_ellipse(&mut frame, tx, ty, 58.0, 34.0, [35, 35, 38]);
        fill_ellipse(&mut frame, tx, ty, 18.0, 10.5, [30, 35, 220]);

        let chosen = Block {
            x: tx + 4.0,
            y: ty + 6.0,
            bbox: [280, 394, 120, 74],
            area: 6500,
            top_y: 396.0,
            top_width: 116.0,
            dot: None,
        };
        let refined = refine_and_classify_target(&frame, &bg, &default_piece(), &chosen, &cfg)
            .expect("VinylRecord should be refined");
        assert_eq!(refined.kind, SpecialKind::VinylRecord);
        assert_eq!(refined.kind.bonus_points(), None);
        assert!((refined.x - tx).abs() <= 2.0);
        // Expected cy includes empirical dy_comp = -1.5 * scale_y (-1.5 px at h=1050).
        assert!((refined.y - (ty - 1.5)).abs() <= 2.0, "got y={}", refined.y);
    }

    #[test]
    fn rubiks_cube_isometric_lattice_recovery_and_bonus() {
        let cfg = Config::default();
        let (mut frame, bg) = make_frame(553, 1050, [220, 215, 210]);
        let piece = default_piece();
        let slope = cfg.f("axis_slope");
        let (cx0, cy0) = (360.0, 430.0);
        let step_u = 22.0;
        let step_v = 22.0;
        // Dark cube base
        fill_ellipse(&mut frame, cx0, cy0 + 25.0, 66.0, 42.0, [40, 40, 40]);

        // Draw 3x3 isometric stickers in (u, v) coordinates.
        let colors = [
            [40, 40, 230],   // red
            [35, 150, 240],  // orange
            [40, 225, 240],  // yellow
            [50, 195, 60],   // green
            [230, 130, 40],  // blue
            [240, 240, 240], // white
            [40, 40, 230],
            [40, 225, 240],
            [50, 195, 60],
        ];
        for iu in -1..=1 {
            for iv in -1..=1 {
                let du = f64::from(iu) * step_u;
                let dv = f64::from(iv) * step_v;
                // Invert u = x*slope + y, v = -x*slope + y => dx = (du - dv)/(2*slope), dy = (du + dv)/2
                let sx = cx0 + (du - dv) / (2.0 * slope);
                let sy = cy0 + (du + dv) * 0.5;
                let idx = ((iu + 1) * 3 + (iv + 1)) as usize;
                fill_rect(
                    &mut frame,
                    (sx - 6.0).round() as i32,
                    (sy - 4.0).round() as i32,
                    12,
                    8,
                    colors[idx],
                );
            }
        }

        let roi = [270, 360, 180, 150];
        assert!(
            detect_rubiks_cube(&frame, &bg, roi, &piece, None, &cfg).is_none(),
            "a complete flat printed lattice is insufficient"
        );
        let dx = step_u / (2.0 * slope);
        let dy = step_u * 0.5;
        for side in [-1.0, 1.0] {
            for col in [0.5, 1.5, 2.5] {
                for row in [0.5, 1.5, 2.5] {
                    let x = cx0 + side * col * dx;
                    let y = cy0 + (3.0 - col) * dy + row * 1.5 * dy;
                    fill_rect(
                        &mut frame, x.round() as i32 - 6, y.round() as i32 - 7,
                        13, 15, [80, 180, 80],
                    );
                }
            }
        }
        let standing = Piece {
            x: cx0 - 2.1 * dx,
            y: cy0 + 0.6 * dy,
            bbox: [302, 380, 36, 70],
            ..default_piece()
        };
        assert!(detect_rubiks_cube(&frame, &bg, roi, &standing, None, &cfg).is_none());

        let det = recover_special_target(&frame, &bg, &[], &piece, None, [270, 360, 180, 150], &cfg)
            .expect("RubiksCube should be recovered");
        assert_eq!(det.kind, Some(SpecialKind::RubiksCube));
        assert_eq!(det.kind.and_then(SpecialKind::bonus_points), Some(10));

        assert!((det.block.x - cx0).abs() <= 4.0, "got x={}", det.block.x);
        assert!((det.block.y - cy0).abs() <= 4.0, "got y={}", det.block.y);
    }

    #[test]
    fn convenience_store_red_yellow_stripe_hull_and_bonus() {
        let cfg = Config::default();
        let (mut frame, bg) = make_frame(553, 1050, [225, 220, 210]);
        let piece = default_piece();
        // Alternating red and yellow roof awning stripes separated by white gaps.
        let (x0, y0) = (300, 400);
        for i in 0..6 {
            let color = if i % 2 == 0 {
                [35, 35, 235] // red
            } else {
                [35, 225, 245] // yellow
            };
            fill_rect(&mut frame, x0 + i * 18, y0, 14, 28, color);
        }

        let det = recover_special_target(&frame, &bg, &[], &piece, None, [280, 380, 150, 80], &cfg)
            .expect("ConvenienceStore should be recovered");
        assert_eq!(det.kind, Some(SpecialKind::ConvenienceStore));
        assert_eq!(det.block.bbox, [300, 400, 104, 28]);
        assert_eq!(det.kind.and_then(SpecialKind::bonus_points), Some(15));

        assert!((det.block.x - 352.0).abs() <= 4.0, "got x={}", det.block.x);
        assert!((det.block.y - 414.0).abs() <= 4.0, "got y={}", det.block.y);
    }

    #[test]
    fn medicine_bottle_checks_cap_center_only_in_score_roi() {
        let mut cfg = Config::default();
        cfg.0["score_roi"] = serde_json::json!([0.25, 0.25, 0.75, 0.5]);
        let (mut frame, bg) = make_frame(128, 128, [80; 3]);
        let cap = |frame: &Frame, height| {
            enhance_bottle_cap_in_bbox(frame, &bg, [40, 36, 20, height], 50.0, &cfg).is_some()
        };

        fill_ellipse(&mut frame, 50.0, 36.0, 9.0, 4.0, [235; 3]);
        assert!(cap(&frame, 28), "bright cap inside the score area");
        fill_ellipse(&mut frame, 50.0, 36.0, 5.0, 2.0, [80; 3]);
        assert!(!cap(&frame, 28), "hollow glyph inside the score area");
        assert!(cap(&frame, 29), "body extends one pixel past the score area");
    }

    #[test]
    fn medicine_bottle_recovers_faint_top_cap_ring() {
        let cfg = Config::default();
        let (mut frame, bg) = make_frame(553, 1050, [205, 200, 195]);
        let piece = default_piece();
        let (tx, ty) = (350.0, 395.0);
        // Tall cyan/pastel bottle body (bh > 1.2 * bw) and pale white top cap close to bg.
        fill_rect(&mut frame, 315, 408, 70, 120, [220, 195, 140]);
        fill_ellipse(&mut frame, tx, ty, 32.0, 16.0, [238, 236, 234]);

        let mut block_mask = vec![0u8; 553 * 1050];
        for y in 408..528 {
            for x in 315..385 {
                block_mask[y * 553 + x] = 255;
            }
        }

        let det = recover_special_target(
            &frame,
            &bg,
            &block_mask,
            &piece,
            None,
            [295, 375, 110, 165],
            &cfg,
        )
        .expect("MedicineBottle should be recovered");
        assert_eq!(det.kind, Some(SpecialKind::MedicineBottle));
        assert!(det.block.bbox[1] <= 379);
        assert_eq!(det.block.bbox[1] + det.block.bbox[3], 528);
        assert_eq!(det.kind.and_then(SpecialKind::bonus_points), None);
        assert!((det.block.x - tx).abs() <= 3.0);
        assert!((det.block.y - ty).abs() <= 3.0);
    }

    #[test]
    fn partial_payment_roofs_require_a_separate_visible_landing_mark() {
        let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../tests/fixtures/payment-roof");
        let mut vision = crate::vision::Vision::new(&Config::default(), "cpu").unwrap();
        for (name, x, y) in [("clipped-right.png", 461, 466), ("behind-piece.png", 244, 540)] {
            let mut frame = Frame::read(&fixtures.join(name)).unwrap();
            vision.reset_prior();
            let target = vision.detect(&frame).unwrap().target.unwrap();
            assert!((target.x - x as f64).hypot(target.y - y as f64) < 2.0, "{name}");
            assert_eq!(vision.last_target_diag().unwrap().special_kind, Some(SpecialKind::WeChatPay));
            assert_eq!(vision.last_target_bonus_points(), Some(5));

            let roof = bgr_at(&frame, x, y - 9);
            for row in frame.bgr.chunks_exact_mut(frame.width * 3).skip(y - 8).take(17) {
                for pixel in row[(x - 12) * 3..(x + 13) * 3].chunks_exact_mut(3) {
                    if pixel.iter().any(|value| *value > 227) {
                        pixel.copy_from_slice(&roof);
                    }
                }
            }
            vision.reset_prior();
            let plain = vision.detect(&frame).unwrap().target.expect(name);
            assert!((plain.x - target.x).hypot(plain.y - target.y) < 2.0, "{name}: {plain:?}");
            assert_eq!(vision.last_target_diag().unwrap().special_kind, None, "{name}");
            assert_eq!(vision.last_target_bonus_points(), None, "{name}");

            // Keep the sign and both outer edges but interrupt the landing surface.
            let sky = bgr_at(&frame, 0, y);
            for row in frame.bgr.chunks_exact_mut(frame.width * 3).skip(y - 8).take(17) {
                row.as_chunks_mut::<3>().0[x - 12..=x + 12].fill(sky);
            }
            let covered = vision.detect(&frame).unwrap();
            assert!(covered.piece.is_some() && covered.target.is_none(), "{name}");
            assert_eq!(vision.last_target_bonus_points(), None, "{name}");
        }
    }

    #[test]
    fn music_box_and_wechat_pay_bonus_classification() {
        let cfg = Config::default();

        // 1. MusicBox (+30): pastel pink body + ornate gold horn
        let (mut mb_frame, mb_bg) = make_frame(553, 1050, [210, 215, 220]);
        fill_rect(&mut mb_frame, 290, 380, 110, 90, [185, 145, 235]); // pastel pink
        fill_ellipse(&mut mb_frame, 345.0, 415.0, 24.0, 15.0, [55, 190, 235]); // gold horn
        let mb_block = Block {
            x: 345.0,
            y: 415.0,
            bbox: [290, 380, 110, 90],
            area: 9900,
            top_y: 380.0,
            top_width: 110.0,
            dot: None,
        };
        let mb_ref = refine_and_classify_target(&mb_frame, &mb_bg, &default_piece(), &mb_block, &cfg)
            .expect("MusicBox should be classified");
        assert_eq!(mb_ref.kind, SpecialKind::MusicBox);
        assert_eq!(mb_ref.kind.bonus_points(), Some(30));

        // A tall pink body dilutes the horn in the whole-box check, but never in the face check.
        for (height, expected) in [(180, Some(30)), (360, None)] {
            let (mut tall, bg) = make_frame(553, 1050, [210, 215, 220]);
            fill_rect(&mut tall, 315, 380, 60, height, [185, 145, 235]);
            fill_ellipse(&mut tall, 345.0, 397.0, 13.0, 8.0, [55, 190, 235]);
            let block = Block {
                y: 397.0,
                bbox: [315, 380, 60, height],
                area: 60 * height,
                top_width: 60.0,
                ..mb_block.clone()
            };
            let hit = refine_and_classify_target(&tall, &bg, &default_piece(), &block, &cfg);
            assert_eq!(hit.and_then(|r| r.kind.bonus_points()), expected, "height {height}");
        }

        // 2. WeChatPay (+5): WeChat green logo + white inner mark
        let (mut wx_frame, _) = make_frame(553, 1050, [225, 220, 215]);
        fill_rect(&mut wx_frame, 290, 380, 100, 90, [245, 245, 245]); // white block body
        fill_ellipse(&mut wx_frame, 340.0, 412.0, 26.0, 16.0, [45, 195, 35]); // WeChat green
        fill_ellipse(&mut wx_frame, 340.0, 412.0, 10.0, 6.0, [250, 250, 250]); // white inner mark
        let wx_block = Block {
            x: 340.0,
            y: 412.0,
            bbox: [290, 380, 100, 90],
            area: 9000,
            top_y: 380.0,
            top_width: 100.0,
            dot: None,
        };
        assert!(matches!(
            detect_wechat_pay(&wx_frame, &default_piece(), &wx_block, &cfg),
            Some(PaymentRoof::Confirmed(340.0, 412.0))
        ));


        // 3. Ordinary plain block must NOT be misclassified as any special/bonus block
        let (mut plain_frame, plain_bg) = make_frame(553, 1050, [220, 220, 220]);
        fill_rect(&mut plain_frame, 290, 380, 100, 90, [180, 140, 100]);
        let plain_block = Block {
            x: 340.0,
            y: 412.0,
            bbox: [290, 380, 100, 90],
            area: 9000,
            top_y: 380.0,
            top_width: 100.0,
            dot: None,
        };
        assert!(refine_and_classify_target(&plain_frame, &plain_bg, &default_piece(), &plain_block, &cfg).is_none());
        let outside = Block {
            bbox: [i32::MAX, 0, 100, 100],
            ..plain_block.clone()
        };
        assert!(refine_and_classify_target(&plain_frame, &plain_bg, &default_piece(), &outside, &cfg).is_none());

        // 4. Plain white block with white center dot must NOT trigger SilverPillar
        let (mut white_frame, white_bg) = make_frame(553, 1050, [180, 185, 190]);
        fill_ellipse(&mut white_frame, 340.0, 412.0, 50.0, 29.0, [242, 242, 242]);
        fill_ellipse(&mut white_frame, 340.0, 412.0, 8.0, 4.6, [255, 255, 255]);
        assert!(refine_and_classify_target(&white_frame, &white_bg, &default_piece(), &plain_block, &cfg).is_none());
    }

    #[test]
    fn refine_and_classify_handles_store_cube_pillar_and_bottle() {
        let cfg = Config::default();

        // ConvenienceStore refinement (+15)
        let (mut store_frame, store_bg) = make_frame(553, 1050, [225, 220, 210]);
        for i in 0..6 {
            let color = if i % 2 == 0 {
                [35, 35, 235]
            } else {
                [35, 225, 245]
            };
            fill_rect(&mut store_frame, 300 + i * 18, 400, 14, 28, color);
        }
        let store_block = Block {
            x: 350.0,
            y: 414.0,
            bbox: [298, 398, 112, 80],
            area: 8000,
            top_y: 398.0,
            top_width: 112.0,
            dot: None,
        };
        let store_ref = refine_and_classify_target(&store_frame, &store_bg, &default_piece(), &store_block, &cfg)
            .expect("ConvenienceStore refinement");
        assert_eq!(store_ref.kind, SpecialKind::ConvenienceStore);
        assert_eq!(store_ref.kind.bonus_points(), Some(15));

        // SilverPillar refinement
        let (mut sp_frame, sp_bg) = make_frame(553, 1050, [195, 195, 195]);
        fill_ellipse(&mut sp_frame, 350.0, 420.0, 50.0, 29.0, [225, 225, 225]);
        fill_ellipse(&mut sp_frame, 350.0, 420.0, 36.0, 21.0, [120, 120, 120]);
        fill_ellipse(&mut sp_frame, 350.0, 420.0, 22.0, 13.0, [222, 222, 222]);
        let sp_block = Block {
            x: 344.0,
            y: 425.0,
            bbox: [298, 390, 104, 140],
            area: 10000,
            top_y: 390.0,
            top_width: 100.0,
            dot: None,
        };
        let sp_ref = refine_and_classify_target(&sp_frame, &sp_bg, &default_piece(), &sp_block, &cfg)
            .expect("SilverPillar refinement");
        assert_eq!(sp_ref.kind, SpecialKind::SilverPillar);
        assert!((sp_ref.x - 350.0).abs() <= 2.5);
        assert!((sp_ref.y - 420.0).abs() <= 2.5);

        // A larger set of rings inside the same component bounds belongs to another face.
        fill_ellipse(&mut sp_frame, 225.0, 430.0, 58.0, 33.0, [225; 3]);
        fill_ellipse(&mut sp_frame, 225.0, 430.0, 40.0, 23.0, [120; 3]);
        fill_ellipse(&mut sp_frame, 225.0, 430.0, 25.0, 14.0, [222; 3]);
        let merged = Block { bbox: [164, 390, 240, 140], ..sp_block };
        let refined = refine_and_classify_target(&sp_frame, &sp_bg, &default_piece(), &merged, &cfg)
            .expect("selected silver pillar");
        assert_eq!(refined.kind, SpecialKind::SilverPillar);
        assert_eq!((refined.x, refined.y), (sp_ref.x, sp_ref.y));

        // MedicineBottle refinement
        let (mut mb_frame, mb_bg) = make_frame(553, 1050, [205, 200, 195]);
        fill_rect(&mut mb_frame, 315, 408, 70, 120, [220, 195, 140]);
        fill_ellipse(&mut mb_frame, 350.0, 395.0, 32.0, 16.0, [238, 236, 234]);
        let mb_block = Block {
            x: 350.0,
            y: 420.0,
            bbox: [315, 408, 70, 120],
            area: 8400,
            top_y: 408.0,
            top_width: 70.0,
            dot: None,
        };
        let mb_ref = refine_and_classify_target(&mb_frame, &mb_bg, &default_piece(), &mb_block, &cfg)
            .expect("MedicineBottle refinement");
        assert_eq!(mb_ref.kind, SpecialKind::MedicineBottle);
        assert!((mb_ref.x - 350.0).abs() <= 3.0);
        assert!((mb_ref.y - 395.0).abs() <= 3.0);
    }
}
