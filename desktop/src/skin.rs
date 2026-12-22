use crate::Frame;
use opencv::{
    core::{Mat, Point, Rect, Vec3b},
    imgproc, Result as CvResult,
};

mod contours;
mod material;
type Contour = Vec<Point>;

struct Shape {
    bounds: Rect,
    contour: Contour,
    solidity: f64,
}
struct Head {
    bounds: Rect,
    hull: Contour,
    roundness: f64,
}
struct Platform {
    bounds: Rect,
    hull: Contour,
    area: f64,
}

fn diameter(b: Rect) -> f64 {
    f64::from(b.width + b.height) * 0.5
}
fn center_x(b: Rect) -> f64 {
    f64::from(b.x) + f64::from(b.width) * 0.5
}
fn round(n: f64) -> i32 {
    n.round_ties_even() as i32
}

#[derive(Debug, Clone)]
pub struct SkinMatch {
    pub x: f64,
    pub y: f64,
    pub score: f64,
    /// Left, top, width, height in the input frame.
    pub bbox: (usize, usize, usize, usize),
    /// Packed one-byte silhouette, local to bbox. Set pixels are 255.
    pub mask: Vec<u8>,
    /// Extra platform evidence in full-frame coordinates.
    pub support_points: Vec<(usize, usize)>,
}

#[derive(Default)]
struct Selection {
    height: i32,
    min_foot_ratio: f64,
    matches: Vec<(Rect, SkinMatch)>,
}

const HEAD_SOLIDITY: f64 = 0.72;

fn head_kind(width: i32, b: Rect, circularity: f64) -> i32 {
    let aspect = f64::from(b.width) / f64::from(b.height);
    if !(8f64.max(f64::from(width) * 0.018)..=f64::from(width) * 0.10).contains(&f64::from(b.width))
    {
        return 0;
    }
    if (0.80..=1.25).contains(&aspect) && circularity >= 0.84 {
        return 1;
    }
    // A flattened edge can seed a fresh material contour. That contour must
    // independently qualify as a complete head before it can seed a body.
    if (0.65..=1.55).contains(&aspect) && circularity >= 0.78 {
        return 2;
    }
    0
}

fn can_have_upright_body(height: i32, min_foot_ratio: f64, h: Rect) -> bool {
    let d = diameter(h);
    let max_bh = (height - 3) - (h.br().y - 2);
    if max_bh <= 0 || f64::from(max_bh) / d < 1.15 {
        return false;
    }
    let max_gap = (d * 0.35 + 1e-9).floor() as i32;
    let max_body_h = (d * 3.8 + 1e-9).floor() as i32;
    let max_foot_y = h.br().y + max_gap + max_body_h;
    f64::from(max_foot_y) >= f64::from(height) * min_foot_ratio
}

fn upright_bounds(height: i32, min_foot_ratio: f64, h: Rect, b: Rect) -> bool {
    let diameter = diameter(h);
    let gap = f64::from(b.y - h.br().y);
    let width = h.br().x.max(b.br().x) - h.x.min(b.x);
    let aspect = f64::from(b.br().y - h.y) / f64::from(width);
    (0.55..=1.65).contains(&(f64::from(b.width) / diameter))
        && (1.15..=3.8).contains(&(f64::from(b.height) / diameter))
        && f64::from(b.height) / f64::from(b.width) >= 1.15
        && (-2.0..=diameter * 0.35).contains(&gap)
        && (center_x(b) - center_x(h)).abs() <= diameter * 0.25
        && f64::from(b.br().y) >= f64::from(height) * min_foot_ratio
        && b.br().y < height - 2
        && (1.5..=4.8).contains(&aspect)
}

fn median_with(values: &[i32], scratch: &mut Vec<i32>) -> f64 {
    scratch.clear();
    scratch.extend_from_slice(values);
    scratch.sort_unstable();
    f64::from(scratch[scratch.len() / 2] + scratch[(scratch.len() - 1) / 2]) * 0.5
}

fn has_waist(rows: &[i32], scratch: &mut Vec<i32>) -> bool {
    // A body aligned to a qualifying head has at least six rows.
    let h = rows.len();
    let neck = median_with(&rows[1.max(h / 8)..2.max(h / 3)], scratch);
    let base = median_with(&rows[h / 2..(h / 2 + 1).max(h * 7 / 8)], scratch);
    if neck >= 3.0 && base >= neck * 1.15 {
        return true;
    }
    let band = 3.max(h / 10);
    let collar = median_with(&rows[1.max(h / 12)..2.max(h / 6)], scratch);
    let waist = (h / 4..=(h / 2).min(h - band))
        .map(|y| median_with(&rows[y..y + band], scratch))
        .fold(f64::INFINITY, f64::min);
    let lower = (h / 2..=(h / 2).max(h * 7 / 8 - band))
        .map(|y| median_with(&rows[y..y + band], scratch))
        .fold(0.0, f64::max);
    (neck >= 3.0 && lower >= neck * 1.15)
        || (waist >= 3.0 && waist < collar && lower >= waist * 1.15)
}

fn nested(a: &(Rect, SkinMatch), b: &(Rect, SkinMatch)) -> bool {
    let (h, k) = (a.0, b.0);
    let overlap = (h.br().x.min(k.br().x) - h.x.max(k.x)).max(0)
        * (h.br().y.min(k.br().y) - h.y.max(k.y)).max(0);
    if f64::from(overlap) / f64::from(h.area() + k.area() - overlap) < 0.85 {
        return false;
    }
    let (mut small, mut large) = (&a.1, &b.1);
    if small.mask.len() > large.mask.len() {
        std::mem::swap(&mut small, &mut large);
    }
    let (x, y, w, h) = small.bbox;
    let (lx, ly, lw, lh) = large.bbox;
    if x < lx || y < ly || x + w > lx + lw || y + h > ly + lh {
        return false;
    }
    let mut occupied = 0;
    let mut covered = 0;
    for (dy, row) in small.mask.chunks_exact(w).enumerate() {
        let start = (y - ly + dy) * lw + x - lx;
        for (&p, &q) in row.iter().zip(&large.mask[start..start + w]) {
            if p != 0 {
                occupied += 1;
                covered += i32::from(q != 0);
            }
        }
    }
    occupied > 0 && f64::from(covered) >= 0.95 * f64::from(occupied)
}

fn consider(selection: &mut Selection, new: (Rect, SkinMatch)) {
    for old in &mut selection.matches {
        let enclosed = nested(old, &new);
        let close = (old.1.x - new.1.x).hypot(old.1.y - new.1.y) < diameter(new.0) * 0.35;
        if !enclosed && !close {
            continue;
        }
        // A longer complete outline wins over a high-scoring interior fragment.
        if (enclosed && new.1.y > old.1.y)
            || (new.1.score > old.1.score && (!enclosed || new.1.y == old.1.y))
        {
            *old = new;
        }
        return;
    }
    selection.matches.push(new);
}

#[derive(Default)]
pub(super) struct HullScratch {
    sorted: Vec<Point>,
    lower: Vec<Point>,
    upper: Vec<Point>,
}

#[derive(Default)]
struct CannyRowScratch {
    dx: Vec<i16>,
    dy: Vec<i16>,
    next_dx: Vec<i16>,
    next_dy: Vec<i16>,
    mag_rows: [Vec<u16>; 3],
}

#[derive(Default)]
struct CannyScratch {
    map: Vec<u8>,
    band_seeds: Vec<Vec<usize>>,
    stack: Vec<usize>,
}

#[derive(Default)]
pub(crate) struct WorkerScratch {
    widths: Vec<i32>,
    median_buf: Vec<i32>,
    morph_scratch: Vec<u64>,
    region_scratch: crate::regions::RegionScratch,
    mat_scratch: material::MaterialScratch,
    hull_scratch: HullScratch,
    canny_row: CannyRowScratch,
    fill_scratch: contours::FillScratch,
    fill_buf: Vec<u8>,
    contour_pts: Vec<Point>,
}

#[derive(Default)]
pub(crate) struct SkinScratch {
    lab_buf: Vec<u8>,
    gray_buf: Vec<u8>,
    ch_bufs: [Vec<u8>; 3],
    edge_padded: Vec<i8>,
    #[cfg(test)]
    edge_snapshot: Vec<u8>,
    canny_scratch: [CannyScratch; 4],
    pool: Option<std::sync::Arc<crate::screen::WorkPool>>,
    workers: Vec<WorkerScratch>,
}

impl SkinScratch {
    pub(crate) fn set_shared_pool(&mut self, pool: Option<std::sync::Arc<crate::screen::WorkPool>>) {
        if self.pool.is_none() {
            self.pool = pool;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
unsafe fn split_lab_3ch_ssse3(src: &[u8], ch0: &mut [u8], ch1: &mut [u8], ch2: &mut [u8]) {
    use std::arch::x86_64::*;
    let n = ch0.len();
    let m0a = _mm_setr_epi8(0, 3, 6, 9, 12, 15, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    let m0b = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, 2, 5, 8, 11, 14, -1, -1, -1, -1, -1);
    let m0c = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 1, 4, 7, 10, 13);
    let m1a = _mm_setr_epi8(1, 4, 7, 10, 13, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    let m1b = _mm_setr_epi8(-1, -1, -1, -1, -1, 0, 3, 6, 9, 12, 15, -1, -1, -1, -1, -1);
    let m1c = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 2, 5, 8, 11, 14);
    let m2a = _mm_setr_epi8(2, 5, 8, 11, 14, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    let m2b = _mm_setr_epi8(-1, -1, -1, -1, -1, 1, 4, 7, 10, 13, -1, -1, -1, -1, -1, -1);
    let m2c = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 3, 6, 9, 12, 15);
    let mut i = 0usize;
    while i + 16 <= n {
        let p = src.as_ptr().add(i * 3);
        let a = _mm_loadu_si128(p.cast());
        let b = _mm_loadu_si128(p.add(16).cast());
        let c = _mm_loadu_si128(p.add(32).cast());
        let c0 = _mm_or_si128(
            _mm_or_si128(_mm_shuffle_epi8(a, m0a), _mm_shuffle_epi8(b, m0b)),
            _mm_shuffle_epi8(c, m0c),
        );
        let c1 = _mm_or_si128(
            _mm_or_si128(_mm_shuffle_epi8(a, m1a), _mm_shuffle_epi8(b, m1b)),
            _mm_shuffle_epi8(c, m1c),
        );
        let c2 = _mm_or_si128(
            _mm_or_si128(_mm_shuffle_epi8(a, m2a), _mm_shuffle_epi8(b, m2b)),
            _mm_shuffle_epi8(c, m2c),
        );
        _mm_storeu_si128(ch0.as_mut_ptr().add(i).cast(), c0);
        _mm_storeu_si128(ch1.as_mut_ptr().add(i).cast(), c1);
        _mm_storeu_si128(ch2.as_mut_ptr().add(i).cast(), c2);
        i += 16;
    }
    while i < n {
        let p = i * 3;
        ch0[i] = src[p];
        ch1[i] = src[p + 1];
        ch2[i] = src[p + 2];
        i += 1;
    }
}

fn split_lab_3ch(src: &[u8], ch0: &mut [u8], ch1: &mut [u8], ch2: &mut [u8]) {
    let n = ch0.len().min(ch1.len()).min(ch2.len()).min(src.len() / 3);
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("ssse3") && n >= 16 {
        // SAFETY: SSSE3 support verified and all output slices have length `n` with `src.len() >= 3 * n`.
        unsafe { split_lab_3ch_ssse3(&src[..n * 3], &mut ch0[..n], &mut ch1[..n], &mut ch2[..n]) };
        return;
    }
    for (((p, d0), d1), d2) in src[..n * 3]
        .as_chunks::<3>()
        .0
        .iter()
        .zip(&mut ch0[..n])
        .zip(&mut ch1[..n])
        .zip(&mut ch2[..n])
    {
        *d0 = p[0];
        *d1 = p[1];
        *d2 = p[2];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sobel_3x3_l1_row_avx2(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    dx: &mut [i16],
    dy: &mut [i16],
    mag: &mut [u16],
    low: i32,
) -> bool {
    use std::arch::x86_64::*;
    let w = r1.len();
    let mut vmax = _mm256_setzero_si256();
    let mut x = 1usize;
    while x + 16 < w {
        let p0l = _mm256_cvtepu8_epi16(_mm_loadu_si128(r0.as_ptr().add(x - 1).cast()));
        let p0c = _mm256_cvtepu8_epi16(_mm_loadu_si128(r0.as_ptr().add(x).cast()));
        let p0r = _mm256_cvtepu8_epi16(_mm_loadu_si128(r0.as_ptr().add(x + 1).cast()));
        let p1l = _mm256_cvtepu8_epi16(_mm_loadu_si128(r1.as_ptr().add(x - 1).cast()));
        let p1r = _mm256_cvtepu8_epi16(_mm_loadu_si128(r1.as_ptr().add(x + 1).cast()));
        let p2l = _mm256_cvtepu8_epi16(_mm_loadu_si128(r2.as_ptr().add(x - 1).cast()));
        let p2c = _mm256_cvtepu8_epi16(_mm_loadu_si128(r2.as_ptr().add(x).cast()));
        let p2r = _mm256_cvtepu8_epi16(_mm_loadu_si128(r2.as_ptr().add(x + 1).cast()));

        let d0 = _mm256_sub_epi16(p0r, p0l);
        let d1 = _mm256_sub_epi16(p1r, p1l);
        let d2 = _mm256_sub_epi16(p2r, p2l);
        let vdx = _mm256_add_epi16(_mm256_add_epi16(d0, d2), _mm256_slli_epi16::<1>(d1));

        let v0 = _mm256_sub_epi16(p2l, p0l);
        let v1 = _mm256_sub_epi16(p2c, p0c);
        let v2 = _mm256_sub_epi16(p2r, p0r);
        let vdy = _mm256_add_epi16(_mm256_add_epi16(v0, v2), _mm256_slli_epi16::<1>(v1));

        let vmag = _mm256_add_epi16(_mm256_abs_epi16(vdx), _mm256_abs_epi16(vdy));
        vmax = _mm256_max_epi16(vmax, vmag);
        _mm256_storeu_si256(dx.as_mut_ptr().add(x).cast(), vdx);
        _mm256_storeu_si256(dy.as_mut_ptr().add(x).cast(), vdy);
        _mm256_storeu_si256(mag.as_mut_ptr().add(x + 1).cast(), vmag);
        x += 16;
    }
    let mut any_gt = if low < 0 {
        true
    } else if low < i16::MAX as i32 {
        _mm256_movemask_epi8(_mm256_cmpgt_epi16(vmax, _mm256_set1_epi16(low as i16))) != 0
    } else {
        false
    };
    while x + 1 < w {
        let vx = (i16::from(r0[x + 1]) - i16::from(r0[x - 1]))
            + ((i16::from(r1[x + 1]) - i16::from(r1[x - 1])) << 1)
            + (i16::from(r2[x + 1]) - i16::from(r2[x - 1]));
        let vy = (i16::from(r2[x - 1]) - i16::from(r0[x - 1]))
            + ((i16::from(r2[x]) - i16::from(r0[x])) << 1)
            + (i16::from(r2[x + 1]) - i16::from(r0[x + 1]));
        let m = vx.unsigned_abs() + vy.unsigned_abs();
        dx[x] = vx;
        dy[x] = vy;
        mag[x + 1] = m;
        any_gt |= i32::from(m) > low;
        x += 1;
    }
    any_gt
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn canny_nms_row_avx2(
    w: usize,
    cur_dx: &[i16],
    cur_dy: &[i16],
    mag_prev: &[u16],
    mag_cur: &[u16],
    mag_next: &[u16],
    low: i16,
    high: i16,
    map_row: &mut [u8],
    global_row_off: usize,
    seeds: &mut Vec<usize>,
) -> usize {
    use std::arch::x86_64::*;
    let v_low = _mm256_set1_epi16(low);
    let v_high = _mm256_set1_epi16(high);
    let v_tg22 = _mm256_set1_epi32(13573);
    let zero = _mm256_setzero_si256();
    let ones128 = _mm_set1_epi8(1);
    let twos128 = _mm_set1_epi8(2);
    let mut x = 0usize;
    while x + 16 <= w {
        let vm = _mm256_loadu_si256(mag_cur.as_ptr().add(x + 1).cast());
        let gt_low = _mm256_cmpgt_epi16(vm, v_low);
        if _mm256_testz_si256(gt_low, gt_low) != 0 {
            _mm_storeu_si128(map_row.as_mut_ptr().add(x + 1).cast(), ones128);
            x += 16;
            continue;
        }
        let ml = _mm256_loadu_si256(mag_cur.as_ptr().add(x).cast());
        let mr = _mm256_loadu_si256(mag_cur.as_ptr().add(x + 2).cast());
        let mu = _mm256_loadu_si256(mag_prev.as_ptr().add(x + 1).cast());
        let md = _mm256_loadu_si256(mag_next.as_ptr().add(x + 1).cast());
        let mul = _mm256_loadu_si256(mag_prev.as_ptr().add(x).cast());
        let mur = _mm256_loadu_si256(mag_prev.as_ptr().add(x + 2).cast());
        let mdl = _mm256_loadu_si256(mag_next.as_ptr().add(x).cast());
        let mdr = _mm256_loadu_si256(mag_next.as_ptr().add(x + 2).cast());

        let k_horiz =
            _mm256_andnot_si256(_mm256_cmpgt_epi16(mr, vm), _mm256_cmpgt_epi16(vm, ml));
        let k_vert =
            _mm256_andnot_si256(_mm256_cmpgt_epi16(md, vm), _mm256_cmpgt_epi16(vm, mu));
        let k_diag1 =
            _mm256_and_si256(_mm256_cmpgt_epi16(vm, mur), _mm256_cmpgt_epi16(vm, mdl));
        let k_diag2 =
            _mm256_and_si256(_mm256_cmpgt_epi16(vm, mul), _mm256_cmpgt_epi16(vm, mdr));

        let vdx = _mm256_loadu_si256(cur_dx.as_ptr().add(x).cast());
        let vdy = _mm256_loadu_si256(cur_dy.as_ptr().add(x).cast());
        let is_neg = _mm256_cmpgt_epi16(zero, _mm256_xor_si256(vdx, vdy));
        let vax = _mm256_abs_epi16(vdx);
        let vay = _mm256_abs_epi16(vdy);

        // Exact 32-bit OpenCV angle classification for low 8 and high 8 lanes.
        let ax_lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(vax));
        let ay_lo = _mm256_slli_epi32::<15>(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(vay)));
        let tg22_lo = _mm256_madd_epi16(ax_lo, v_tg22);
        let tg67_lo = _mm256_add_epi32(tg22_lo, _mm256_slli_epi32::<16>(ax_lo));
        let h_lo = _mm256_cmpgt_epi32(tg22_lo, ay_lo);
        let v_lo = _mm256_cmpgt_epi32(ay_lo, tg67_lo);

        let ax_hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(vax));
        let ay_hi =
            _mm256_slli_epi32::<15>(_mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(vay)));
        let tg22_hi = _mm256_madd_epi16(ax_hi, v_tg22);
        let tg67_hi = _mm256_add_epi32(tg22_hi, _mm256_slli_epi32::<16>(ax_hi));
        let h_hi = _mm256_cmpgt_epi32(tg22_hi, ay_hi);
        let v_hi = _mm256_cmpgt_epi32(ay_hi, tg67_hi);

        let is_horiz = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packs_epi32(h_lo, h_hi));
        let is_vert = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packs_epi32(v_lo, v_hi));

        let k_diag = _mm256_blendv_epi8(k_diag2, k_diag1, is_neg);
        let k_hv = _mm256_blendv_epi8(k_diag, k_vert, is_vert);
        let keep16 = _mm256_and_si256(gt_low, _mm256_blendv_epi8(k_hv, k_horiz, is_horiz));
        let strong16 = _mm256_and_si256(keep16, _mm256_cmpgt_epi16(vm, v_high));

        let keep8 = _mm_packs_epi16(
            _mm256_castsi256_si128(keep16),
            _mm256_extracti128_si256::<1>(keep16),
        );
        let strong8 = _mm_packs_epi16(
            _mm256_castsi256_si128(strong16),
            _mm256_extracti128_si256::<1>(strong16),
        );
        let map_bytes = _mm_or_si128(
            _mm_andnot_si128(keep8, ones128),
            _mm_and_si128(strong8, twos128),
        );
        _mm_storeu_si128(map_row.as_mut_ptr().add(x + 1).cast(), map_bytes);

        let mut strong_mask = _mm_movemask_epi8(strong8) as u32;
        while strong_mask != 0 {
            let lane = strong_mask.trailing_zeros() as usize;
            strong_mask &= strong_mask - 1;
            seeds.push(global_row_off + x + lane + 1);
        }
        x += 16;
    }
    x
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn finalize_or4_row_i8_avx2(
    m0: &[u8],
    m1: &[u8],
    m2: &[u8],
    m3: &[u8],
    dst_row: &mut [i8],
) {
    use std::arch::x86_64::*;
    let two = _mm256_set1_epi8(2);
    let one = _mm256_set1_epi8(1);
    let w = dst_row.len();
    let mut x = 0usize;
    while x + 32 <= w {
        let e0 = _mm256_cmpeq_epi8(_mm256_loadu_si256(m0.as_ptr().add(x).cast()), two);
        let e1 = _mm256_cmpeq_epi8(_mm256_loadu_si256(m1.as_ptr().add(x).cast()), two);
        let e2 = _mm256_cmpeq_epi8(_mm256_loadu_si256(m2.as_ptr().add(x).cast()), two);
        let e3 = _mm256_cmpeq_epi8(_mm256_loadu_si256(m3.as_ptr().add(x).cast()), two);
        let merged = _mm256_or_si256(_mm256_or_si256(e0, e1), _mm256_or_si256(e2, e3));
        _mm256_storeu_si256(dst_row.as_mut_ptr().add(x).cast(), _mm256_and_si256(merged, one));
        x += 32;
    }
    while x < w {
        dst_row[x] = i8::from(m0[x] == 2 || m1[x] == 2 || m2[x] == 2 || m3[x] == 2);
        x += 1;
    }
}

/// Bit-exact Sobel 3x3 L1 + NMS for horizontal row band `y0..y1` of a `w x h` channel.
/// Writes flags (`1`=non-edge, `0`=weak candidate, `2`=strong seed) into `map_band`
/// (which covers rows `y0..y1` of `sc.map` with stride `w + 2`) and records strong seed
/// positions (in full `sc.map` coordinates) in `seeds`.
#[allow(clippy::too_many_arguments)]
fn canny_sobel_nms_band(
    src: &[u8],
    w: usize,
    h: usize,
    y0: usize,
    y1: usize,
    low: i32,
    high: i32,
    map_band: &mut [u8],
    seeds: &mut Vec<usize>,
    row_sc: &mut CannyRowScratch,
    avx2: bool,
) {
    seeds.clear();
    if w == 0 || h == 0 || y0 >= y1 {
        return;
    }
    let mapstep = w + 2;
    row_sc.dx.resize(w, 0);
    row_sc.dy.resize(w, 0);
    row_sc.next_dx.resize(w, 0);
    row_sc.next_dy.resize(w, 0);
    for m in &mut row_sc.mag_rows {
        m.resize(w + 2, 0);
    }

    let compute_row = |y: usize, dx: &mut [i16], dy: &mut [i16], mag: &mut [u16]| -> bool {
        let r0 = &src[y.saturating_sub(1) * w..][..w];
        let r1 = &src[y * w..][..w];
        let r2 = &src[(y + 1).min(h - 1) * w..][..w];
        mag[0] = 0;
        mag[w + 1] = 0;
        if w == 1 {
            let vy = (i16::from(r2[0]) - i16::from(r0[0])) * 4;
            dx[0] = 0;
            dy[0] = vy;
            let m = vy.unsigned_abs();
            mag[1] = m;
            return i32::from(m) > low;
        }
        let mut any_gt = false;
        {
            let vx = (i16::from(r0[1]) - i16::from(r0[0]))
                + ((i16::from(r1[1]) - i16::from(r1[0])) << 1)
                + (i16::from(r2[1]) - i16::from(r2[0]));
            let vy = (i16::from(r2[0]) - i16::from(r0[0])) * 3
                + (i16::from(r2[1]) - i16::from(r0[1]));
            let m = vx.unsigned_abs() + vy.unsigned_abs();
            dx[0] = vx;
            dy[0] = vy;
            mag[1] = m;
            any_gt |= i32::from(m) > low;
        }
        {
            let last = w - 1;
            let vx = (i16::from(r0[last]) - i16::from(r0[last - 1]))
                + ((i16::from(r1[last]) - i16::from(r1[last - 1])) << 1)
                + (i16::from(r2[last]) - i16::from(r2[last - 1]));
            let vy = (i16::from(r2[last - 1]) - i16::from(r0[last - 1]))
                + (i16::from(r2[last]) - i16::from(r0[last])) * 3;
            let m = vx.unsigned_abs() + vy.unsigned_abs();
            dx[last] = vx;
            dy[last] = vy;
            mag[w] = m;
            any_gt |= i32::from(m) > low;
        }
        #[cfg(target_arch = "x86_64")]
        if avx2 && w >= 3 {
            // SAFETY: AVX2 support verified by caller and slices have length w / w+2.
            return any_gt | unsafe { sobel_3x3_l1_row_avx2(r0, r1, r2, dx, dy, mag, low) };
        }
        for x in 1..w.saturating_sub(1) {
            let vx = (i16::from(r0[x + 1]) - i16::from(r0[x - 1]))
                + ((i16::from(r1[x + 1]) - i16::from(r1[x - 1])) << 1)
                + (i16::from(r2[x + 1]) - i16::from(r2[x - 1]));
            let vy = (i16::from(r2[x - 1]) - i16::from(r0[x - 1]))
                + ((i16::from(r2[x]) - i16::from(r0[x])) << 1)
                + (i16::from(r2[x + 1]) - i16::from(r0[x + 1]));
            let m = vx.unsigned_abs() + vy.unsigned_abs();
            dx[x] = vx;
            dy[x] = vy;
            mag[x + 1] = m;
            any_gt |= i32::from(m) > low;
        }
        any_gt
    };

    let mut cur_dx = std::mem::take(&mut row_sc.dx);
    let mut cur_dy = std::mem::take(&mut row_sc.dy);
    let mut next_dx = std::mem::take(&mut row_sc.next_dx);
    let mut next_dy = std::mem::take(&mut row_sc.next_dy);
    if y0 == 0 {
        row_sc.mag_rows[0].fill(0);
    } else {
        compute_row(y0 - 1, &mut next_dx, &mut next_dy, &mut row_sc.mag_rows[0]);
    }
    let mut cur_has_gt = compute_row(y0, &mut cur_dx, &mut cur_dy, &mut row_sc.mag_rows[1]);
    let mut idx_prev = 0usize;
    let mut idx_cur = 1usize;
    let mut idx_next = 2usize;

    const TG22: i32 = 13573;
    let use_avx2_nms =
        avx2 && (0..i16::MAX as i32).contains(&low) && (0..i16::MAX as i32).contains(&high);
    for y in y0..y1 {
        let next_has_gt = if y + 1 < h {
            compute_row(
                y + 1,
                &mut next_dx,
                &mut next_dy,
                &mut row_sc.mag_rows[idx_next],
            )
        } else {
            row_sc.mag_rows[idx_next].fill(0);
            false
        };
        let band_row_off = (y - y0) * mapstep;
        let map_row = &mut map_band[band_row_off..band_row_off + mapstep];
        if !cur_has_gt {
            map_row.fill(1);
        } else {
            map_row[0] = 1;
            map_row[w + 1] = 1;
            let global_row_off = (y + 1) * mapstep;
            let mag_prev = row_sc.mag_rows[idx_prev].as_slice();
            let mag_cur = row_sc.mag_rows[idx_cur].as_slice();
            let mag_next = row_sc.mag_rows[idx_next].as_slice();
            let mut x = 0usize;
            #[cfg(target_arch = "x86_64")]
            if use_avx2_nms && w >= 16 {
                // SAFETY: AVX2 support verified; `mag_*` have length `w + 2`, `cur_d*` length `w`,
                // `map_row` length `w + 2`, and `low`/`high` fit in `0..i16::MAX`.
                x = unsafe {
                    canny_nms_row_avx2(
                        w,
                        &cur_dx,
                        &cur_dy,
                        mag_prev,
                        mag_cur,
                        mag_next,
                        low as i16,
                        high as i16,
                        map_row,
                        global_row_off,
                        seeds,
                    )
                };
            }
            while x < w {
                let m = i32::from(mag_cur[x + 1]);
                if m <= low {
                    map_row[x + 1] = 1;
                    x += 1;
                    continue;
                }
                let xs = i32::from(cur_dx[x]);
                let ys = i32::from(cur_dy[x]);
                let ax = xs.abs();
                let ay = ys.abs() << 15;
                let tg22x = ax * TG22;
                let keep = if ay < tg22x {
                    m > i32::from(mag_cur[x]) && m >= i32::from(mag_cur[x + 2])
                } else {
                    let tg67x = tg22x + (ax << 16);
                    if ay > tg67x {
                        m > i32::from(mag_prev[x + 1]) && m >= i32::from(mag_next[x + 1])
                    } else if (xs ^ ys) < 0 {
                        m > i32::from(mag_prev[x + 2]) && m > i32::from(mag_next[x])
                    } else {
                        m > i32::from(mag_prev[x]) && m > i32::from(mag_next[x + 2])
                    }
                };
                if keep {
                    if m > high {
                        map_row[x + 1] = 2;
                        seeds.push(global_row_off + x + 1);
                    } else {
                        map_row[x + 1] = 0;
                    }
                } else {
                    map_row[x + 1] = 1;
                }
                x += 1;
            }
        }
        cur_has_gt = next_has_gt;
        std::mem::swap(&mut cur_dx, &mut next_dx);
        std::mem::swap(&mut cur_dy, &mut next_dy);
        let tmp = idx_prev;
        idx_prev = idx_cur;
        idx_cur = idx_next;
        idx_next = tmp;
    }
    row_sc.dx = cur_dx;
    row_sc.dy = cur_dy;
    row_sc.next_dx = next_dx;
    row_sc.next_dy = next_dy;
}

fn canny_hysteresis(w: usize, sc: &mut CannyScratch) {
    let mapstep = w + 2;
    sc.stack.clear();
    for band in &mut sc.band_seeds {
        sc.stack.append(band);
    }
    let map = sc.map.as_mut_slice();
    while let Some(pos) = sc.stack.pop() {
        let offsets = [
            pos - mapstep - 1,
            pos - mapstep,
            pos - mapstep + 1,
            pos - 1,
            pos + 1,
            pos + mapstep - 1,
            pos + mapstep,
            pos + mapstep + 1,
        ];
        for nb in offsets {
            if map[nb] == 0 {
                map[nb] = 2;
                sc.stack.push(nb);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn count_nonzero_avx2(bytes: &[u8]) -> (usize, usize) {
    use std::arch::x86_64::*;
    let zero = _mm256_setzero_si256();
    let mut offset = 0usize;
    let mut active = 0usize;
    for chunk in bytes.as_chunks::<32>().0 {
        let v = _mm256_loadu_si256(chunk.as_ptr().cast());
        let eq = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, zero)) as u32;
        active += eq.count_zeros() as usize;
        offset += 32;
    }
    (active, offset)
}

fn count_nonzero_bytes(bytes: &[u8]) -> usize {
    let mut offset = 0usize;
    let mut active = 0usize;
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 support is verified above.
        (active, offset) = unsafe { count_nonzero_avx2(bytes) };
    }
    active + bytes[offset..].iter().filter(|&&b| b != 0).count()
}

#[cfg(all(test, target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn or_assign_avx2(dst: &mut [u8], src: &[u8]) -> usize {
    use std::arch::x86_64::*;
    let n = dst.len().min(src.len());
    let mut offset = 0usize;
    for (d, s) in dst[..n]
        .as_chunks_mut::<32>()
        .0
        .iter_mut()
        .zip(src[..n].as_chunks::<32>().0)
    {
        // SAFETY: AVX2 support is verified by caller and 32-byte slices stay in bounds.
        unsafe {
            let va = _mm256_loadu_si256(d.as_ptr().cast());
            let vb = _mm256_loadu_si256(s.as_ptr().cast());
            _mm256_storeu_si256(d.as_mut_ptr().cast(), _mm256_or_si256(va, vb));
        }
        offset += 32;
    }
    offset
}

#[cfg(test)]
fn or_assign_bytes(dst: &mut [u8], src: &[u8]) {
    let n = dst.len().min(src.len());
    let mut offset = 0usize;
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 support is verified above.
        offset = unsafe { or_assign_avx2(dst, src) };
    }
    let (dst_words, dst_tail) = dst[offset..n].as_chunks_mut::<8>();
    let (src_words, src_tail) = src[offset..n].as_chunks::<8>();
    for (d, s) in dst_words.iter_mut().zip(src_words) {
        let a = u64::from_ne_bytes(*d);
        let b = u64::from_ne_bytes(*s);
        *d = (a | b).to_ne_bytes();
    }
    for (d, &s) in dst_tail.iter_mut().zip(src_tail) {
        *d |= s;
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn or4_avx2(dst: &mut [u8], a: &[u8], b: &[u8], c: &[u8]) -> usize {
    use std::arch::x86_64::*;
    let n = dst.len().min(a.len()).min(b.len()).min(c.len());
    let mut offset = 0usize;
    for (((d, sa), sb), sc) in dst[..n]
        .as_chunks_mut::<32>()
        .0
        .iter_mut()
        .zip(a[..n].as_chunks::<32>().0)
        .zip(b[..n].as_chunks::<32>().0)
        .zip(c[..n].as_chunks::<32>().0)
    {
        // SAFETY: AVX2 support is verified by caller and 32-byte slices stay in bounds.
        unsafe {
            let vd = _mm256_loadu_si256(d.as_ptr().cast());
            let va = _mm256_loadu_si256(sa.as_ptr().cast());
            let vb = _mm256_loadu_si256(sb.as_ptr().cast());
            let vc = _mm256_loadu_si256(sc.as_ptr().cast());
            let merged = _mm256_or_si256(_mm256_or_si256(vd, va), _mm256_or_si256(vb, vc));
            _mm256_storeu_si256(d.as_mut_ptr().cast(), merged);
        }
        offset += 32;
    }
    offset
}

#[cfg(test)]
fn or4_bytes(dst: &mut [u8], a: &[u8], b: &[u8], c: &[u8]) {
    let n = dst.len().min(a.len()).min(b.len()).min(c.len());
    let mut offset = 0usize;
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 support is verified above.
        offset = unsafe { or4_avx2(dst, a, b, c) };
    }
    let (d_words, d_tail) = dst[offset..n].as_chunks_mut::<8>();
    let (a_words, a_tail) = a[offset..n].as_chunks::<8>();
    let (b_words, b_tail) = b[offset..n].as_chunks::<8>();
    let (c_words, c_tail) = c[offset..n].as_chunks::<8>();
    for (((d, sa), sb), sc) in d_words.iter_mut().zip(a_words).zip(b_words).zip(c_words) {
        let merged = u64::from_ne_bytes(*d)
            | u64::from_ne_bytes(*sa)
            | u64::from_ne_bytes(*sb)
            | u64::from_ne_bytes(*sc);
        *d = merged.to_ne_bytes();
    }
    for (((d, &sa), &sb), &sc) in d_tail.iter_mut().zip(a_tail).zip(b_tail).zip(c_tail) {
        *d |= sa | sb | sc;
    }
}

/// An absent support mask requests shape-only recognition. With a mask,
/// even a geometrically valid person must have evidence of a platform.
#[cfg(test)]
pub fn detect_skin(
    frame: &Frame,
    support: Option<&[u8]>,
    min_foot_ratio: f64,
    allow_backdrop: bool,
) -> Option<SkinMatch> {
    detect_skin_with(
        frame,
        support,
        min_foot_ratio,
        allow_backdrop,
        &mut SkinScratch::default(),
    )
}

pub(crate) fn detect_skin_with(
    frame: &Frame,
    support: Option<&[u8]>,
    min_foot_ratio: f64,
    allow_backdrop: bool,
    scratch: &mut SkinScratch,
) -> Option<SkinMatch> {
    let width = i32::try_from(frame.width).ok()?;
    let height = i32::try_from(frame.height).ok()?;
    let pixels = frame.width.checked_mul(frame.height)?;
    if width.min(height) < 32
        || pixels > i32::MAX as usize
        || !frame.valid()
        || support.is_some_and(|mask| mask.len() != pixels)
        || !min_foot_ratio.is_finite()
    {
        return None;
    }
    let mut selection = Selection {
        height,
        min_foot_ratio,
        ..Selection::default()
    };
    visit(frame, support, allow_backdrop, &mut selection, scratch).ok()?;
    if selection.matches.len() != 1 {
        return None;
    }
    selection.matches.pop().map(|(_, m)| m)
}

#[inline]
fn bounds_of(pts: &[Point]) -> Rect {
    let (mut min_x, mut max_x) = (pts[0].x, pts[0].x);
    let (mut min_y, mut max_y) = (pts[0].y, pts[0].y);
    for &p in &pts[1..] {
        min_x = min_x.min(p.x);
        max_x = max_x.max(p.x);
        min_y = min_y.min(p.y);
        max_y = max_y.max(p.y);
    }
    Rect::new(min_x, min_y, max_x - min_x + 1, max_y - min_y + 1)
}

#[inline]
fn cross(o: Point, a: Point, b: Point) -> i64 {
    i64::from(a.x - o.x) * i64::from(b.y - o.y) - i64::from(a.y - o.y) * i64::from(b.x - o.x)
}

fn contour_area_pts(pts: &[Point]) -> f64 {
    let n = pts.len();
    if n < 3 {
        return 0.0;
    }
    let mut a00 = 0.0f64;
    let mut prev = pts[n - 1];
    for &cur in pts {
        a00 += f64::from(prev.x) * f64::from(cur.y) - f64::from(prev.y) * f64::from(cur.x);
        prev = cur;
    }
    (a00 * 0.5).abs()
}

fn convex_hull_into<'a>(pts: &[Point], scratch: &'a mut HullScratch) -> &'a [Point] {
    scratch.lower.clear();
    if pts.len() <= 1 {
        scratch.lower.extend_from_slice(pts);
        return &scratch.lower;
    }
    scratch.sorted.clear();
    scratch.sorted.extend_from_slice(pts);
    scratch
        .sorted
        .sort_unstable_by(|a, b| a.x.cmp(&b.x).then(a.y.cmp(&b.y)));
    scratch.sorted.dedup();
    if scratch.sorted.len() <= 2 {
        scratch.lower.extend_from_slice(&scratch.sorted);
        return &scratch.lower;
    }
    for &p in &scratch.sorted {
        while scratch.lower.len() >= 2
            && cross(
                scratch.lower[scratch.lower.len() - 2],
                scratch.lower[scratch.lower.len() - 1],
                p,
            ) <= 0
        {
            scratch.lower.pop();
        }
        scratch.lower.push(p);
    }
    scratch.upper.clear();
    for &p in scratch.sorted.iter().rev() {
        while scratch.upper.len() >= 2
            && cross(
                scratch.upper[scratch.upper.len() - 2],
                scratch.upper[scratch.upper.len() - 1],
                p,
            ) <= 0
        {
            scratch.upper.pop();
        }
        scratch.upper.push(p);
    }
    scratch.lower.pop();
    scratch.upper.pop();
    scratch.lower.extend_from_slice(&scratch.upper);
    &scratch.lower
}

pub(super) fn hull_area_with(pts: &[Point], scratch: &mut HullScratch) -> f64 {
    let h = convex_hull_into(pts, scratch);
    contour_area_pts(h)
}

fn circularity(h: &[Point], area: f64) -> f64 {
    let n = h.len();
    let mut p = 0.0f64;
    if n >= 2 {
        let mut prev = h[n - 1];
        for &cur in h {
            let dx = (cur.x - prev.x) as f32;
            let dy = (cur.y - prev.y) as f32;
            p += f64::from((dx * dx + dy * dy).sqrt());
            prev = cur;
        }
    }
    4. * std::f64::consts::PI * area / (p * p).max(1.)
}

#[inline]
fn point_in_convex_polygon(hull: &[Point], px: i32, py: i32) -> bool {
    let n = hull.len();
    if n < 3 {
        return false;
    }
    let p = Point::new(px, py);
    let mut prev = hull[n - 1];
    for &cur in hull {
        if cross(prev, cur, p) < 0 {
            return false;
        }
        prev = cur;
    }
    true
}

fn erode_bytes(mask: &[u8], w: usize, h: usize, scratch: &mut Vec<u64>) -> Vec<u8> {
    let mut m = crate::regions::Mask::from_pixels(mask, w, h);
    m.erode_rect(1, scratch);
    let mut out = vec![0u8; w * h];
    m.write_bytes(&mut out);
    out
}

fn gold_material(sample: &material::Material) -> bool {
    // In OpenCV Lab, neutral a/b are 128. Require a yellow head outside its own colour spread.
    sample.colour[2] - 128. > sample.tolerance
        && (sample.colour[1] - 128.).abs() <= sample.tolerance
}

const LAB_NOISE: u8 = 2;

fn same_lab(p: &[u8; 3], q: &[u8; 3]) -> bool {
    (0..3).all(|i| p[i].abs_diff(q[i]) <= LAB_NOISE)
}

struct Scene<'a> {
    lab: material::LabView<'a>,
    lab_l: &'a [u8],
    lab_a: &'a [u8],
    lab_b: &'a [u8],
    platforms: Vec<Platform>,
    support: Option<&'a [u8]>,
    width: i32,
    height: i32,
    top: i32,
}

impl Scene<'_> {
    fn support_under(
        &self,
        x: i32,
        body: Rect,
        diameter: f64,
        gold: bool,
    ) -> Option<Vec<(usize, usize)>> {
        let offsets = [6, 10, 14, 18, 24];
        let left = (x - 4).max(0);
        let right = (x + 5).min(self.width);
        let y = body.br().y + self.top;
        if gold {
            // Check through the second support row even if the contour ends short.
            let end = (body.br().y + offsets[1]).min(self.lab.rows as i32);
            let mut empty = 0;
            for row in body.y + body.height / 4..end {
                let start = row as usize * self.lab.cols;
                let line = &self.lab.pixels[start..][..self.lab.cols];
                let strip = &line[left as usize..right as usize];
                let far = line.len() - 3;
                let agree = same_lab(&line[2], &line[far]);
                let near_foot = row.abs_diff(body.br().y) <= 3;
                let mut exposed = false;
                for edge in [2, far] {
                    // An object may cover one margin. Never pool votes across sides.
                    let index = (row + self.top) as usize * self.lab.cols + edge;
                    if !agree && self.support.is_some_and(|mask| mask[index] != 0) {
                        continue;
                    }
                    let bg = &line[edge];
                    let visible =
                        strip.iter().filter(|p| same_lab(p, bg)).count() > strip.len() / 2;
                    exposed |= visible;
                    // Check to the first support probe, even if the gold
                    // contour ends short. One noisy pixel cannot bridge a gap.
                    if (-3..=offsets[0]).contains(&(row - body.br().y))
                        && (body.x..body.br().x)
                            .filter(|&col| {
                                let p = &line[col as usize];
                                if same_lab(p, bg) {
                                    return false;
                                }
                                // Between two gold surfaces the gap can be blended
                                // on both edges. Its entire width must be closer
                                // to the background than the loss of yellow.
                                if row < 3 || row as usize + 3 >= self.lab.rows {
                                    return true;
                                }
                                let i = start + col as usize;
                                let above = self.lab_b[i - 3 * self.lab.cols];
                                let below = self.lab_b[i + 3 * self.lab.cols];
                                let loss = above.min(below).saturating_sub(p[2]);
                                (0..3).any(|c| {
                                    p[c].abs_diff(bg[c]).saturating_add(LAB_NOISE) >= loss
                                })
                            })
                            .take(2)
                            .count()
                            <= 1
                    {
                        return None;
                    }

                    // At a resampled foot, a thin gap can lose all exact background
                    // pixels. Require open flanks and a continuous break wider than
                    // half the support strip, allowing the contour to shift sideways.
                    if near_foot
                        && row >= 3
                        && row as usize + 3 < self.lab.rows
                        // The right edge is exclusive. Skip the first blended
                        // exterior column on each side before sampling three.
                        && body.x >= 4
                        && body.br().x + 3 < self.width
                        && (1..=3).all(|d| {
                            same_lab(&line[(body.x - 1 - d) as usize], bg)
                                && same_lab(&line[(body.br().x + d) as usize], bg)
                        })
                    {
                        let mut run = 0;
                        let (mut rise_sum, mut bright_count) = (0u16, 0u16);
                        for (dx, p) in strip.iter().enumerate() {
                            let i = start + left as usize + dx;
                            let above = self.lab.pixels[i - 3 * self.lab.cols];
                            let below = self.lab.pixels[i + 3 * self.lab.cols];
                            // A direct gold-to-platform blend has no lightness
                            // extremum towards the background as the yellow fades.
                            let rise = p[0].saturating_sub(above[0].max(below[0]));
                            let brighter =
                                rise >= LAB_NOISE && p[0].saturating_sub(bg[0]) <= LAB_NOISE;
                            let darker = above[0].min(below[0]).saturating_sub(p[0])
                                > 2 * LAB_NOISE
                                && bg[0].saturating_sub(p[0]) <= LAB_NOISE;
                            if above[2].saturating_sub(p[2]) > 2 * LAB_NOISE
                                && bg[2].saturating_sub(p[2]) <= LAB_NOISE
                                && (brighter
                                    || darker
                                    || (same_lab(p, bg) && !same_lab(&below, bg)))
                            {
                                run += 1;
                                // Resampling redistributes a bright crest across columns.
                                // Require the same contrast on average within this run.
                                if brighter {
                                    rise_sum += u16::from(rise);
                                    bright_count += 1;
                                }
                                if run > strip.len() / 2
                                    && (bright_count == 0
                                        || rise_sum > u16::from(2 * LAB_NOISE) * bright_count)
                                {
                                    return None;
                                }
                            } else {
                                run = 0;
                                (rise_sum, bright_count) = (0, 0);
                            }
                        }
                    }
                    if line[2] == line[far] {
                        break;
                    }
                }
                if exposed {
                    empty += 1;
                    if empty >= 3 {
                        return None;
                    }
                } else {
                    empty = 0;
                }
            }
        }
        let Some(mask) = self.support else {
            return Some(Vec::new());
        };
        let rows: Vec<_> = offsets
            .into_iter()
            .map(|d| y + d)
            .filter(|&py| py < self.height)
            .collect();
        let hits = rows
            .iter()
            .filter(|&&py| {
                let row = py as usize * self.width as usize;
                mask[row + left as usize..row + right as usize]
                    .iter()
                    .any(|&v| v != 0)
            })
            .count();
        if hits >= 2 {
            return Some(Vec::new());
        }
        let mut best = Vec::new();
        for p in &self.platforms {
            if f64::from(p.bounds.width) < diameter * 2.
                || f64::from(p.bounds.height) < diameter
                || p.area < diameter * diameter * 2.
            {
                continue;
            }
            let mut points = Vec::new();
            let mut supported = 0;
            for &py in &rows {
                let start = points.len();
                let local_y = py - self.top;
                for px in left..right {
                    if point_in_convex_polygon(&p.hull, px, local_y) {
                        points.push((px as usize, py as usize));
                    }
                }
                if points.len() - start >= 5 {
                    supported += 1;
                } else {
                    points.truncate(start);
                }
            }
            if supported >= 2 && points.len() > best.len() {
                best = points;
            }
        }
        (!best.is_empty()).then_some(best)
    }

    #[allow(clippy::too_many_arguments)]
    fn measure(
        &self,
        sel_height: i32,
        sel_min_foot_ratio: f64,
        out: &mut Vec<(Rect, SkinMatch)>,
        head: &Head,
        sample: &material::Material,
        body: &Shape,
        widths: &mut Vec<i32>,
        median_buf: &mut Vec<i32>,
        morph_scratch: &mut Vec<u64>,
        fill_scratch: &mut contours::FillScratch,
        fill_buf: &mut Vec<u8>,
    ) -> bool {
        let origin = Point::new(0, self.top);
        let mut b = body.bounds;
        let h = head.bounds;
        if body.solidity < 0.86
            || !upright_bounds(sel_height, sel_min_foot_ratio, h + origin, b + origin)
        {
            return false;
        }
        contours::fill_poly_into(&body.contour, b, fill_scratch, fill_buf);
        let mask_bytes = fill_buf.as_slice();
        widths.clear();
        widths.extend(
            mask_bytes
                .chunks_exact(b.width as usize)
                .map(|row| count_nonzero_bytes(row) as i32),
        );
        if !has_waist(widths, median_buf) {
            return false;
        }
        let core = erode_bytes(mask_bytes, b.width as usize, b.height as usize, morph_scratch);
        let Some(colour) = material::median_colour_roi_slice(
            self.lab,
            b,
            &core,
            b.width as usize,
            Rect::new(0, 0, b.width, b.height),
        )
        else {
            return false;
        };
        if material::distance(colour, sample.colour) > 35. {
            return false;
        }
        let rows = (round(diameter(h) * 0.25).max(3)).min(b.height);
        let Some(base) = material::median_colour_roi_slice(
            self.lab,
            Rect::new(b.x, b.y + b.height - rows, b.width, rows),
            &core,
            b.width as usize,
            Rect::new(0, b.height - rows, b.width, rows),
        )
        else {
            return false;
        };
        if material::distance(base, sample.colour) > 35.
            && (base[1] - sample.colour[1]).hypot(base[2] - sample.colour[2]) > sample.tolerance
        {
            return false;
        }
        let gold = gold_material(sample);
        let mut foot_x = center_x(b);
        if gold {
            // Allow one mixed row next to the gold body. Sampling beyond the
            // contour can mistake an entire strip of tape for the foot.
            let cx = round(center_x(h));
            let left = (cx - rows).max(b.x) as usize;
            let right = (cx + rows + 1).min(b.br().x) as usize;
            let band = |y: i32| {
                let offset = y as usize * self.lab.cols;
                &self.lab_b[offset + left..offset + right]
            };
            let body = colour[2] - f64::from(LAB_NOISE);
            let heel = (b.y + b.height / 2..b.br().y).rev().find(|&y| {
                band(y)
                    .iter()
                    .zip(band(y + 1))
                    .zip(band(y - 1))
                    .filter(|&((&v, &below), &above)| {
                        f64::from(v) >= body
                            || (f64::from(above) >= body
                                && 2. * f64::from(v) >= colour[2] + f64::from(below))
                    })
                    .count()
                    > (right - left) / 2
            });
            // A narrow fragment can end inside the shaded body. Retry the full
            // contour only when the same material continues below the tip.
            if widths[b.height as usize - 1] < rows && heel == Some(b.br().y - 1) {
                let last = (b.br().y - 1) as usize * self.lab.cols;
                let continues = (left..right).filter(|&x| {
                    let p = &self.lab.pixels[last + x];
                    (1..=2).all(|dy| same_lab(p, &self.lab.pixels[last + x + dy * self.lab.cols]))
                });
                // A flat platform can share the foot colour. Only a continuing
                // body has shading across the same strip below the contour.
                if continues.count() > (right - left) / 2
                    && (1..=2).any(|dy| {
                        let start = last + dy * self.lab.cols;
                        let row = &self.lab.pixels[start + left..start + right];
                        row.iter().any(|p| !same_lab(p, &row[row.len() / 2]))
                    })
                {
                    return false;
                }
            }
            let tail = heel.map_or(0, |y| b.br().y - y - 1);
            if tail > 1 {
                b.height -= tail;
                if !upright_bounds(sel_height, sel_min_foot_ratio, h + origin, b + origin) {
                    return false;
                }
            }
            // A seam can join or cut one side of the foot. Check the upright
            // torso above it when the box and the head disagree.
            if center_x(h) != foot_x {
                widths.clear();
                widths.extend(
                    mask_bytes
                        .chunks_exact(b.width as usize)
                        .take(b.height as usize / 2)
                        .filter_map(|row| {
                            let left = row.iter().position(|&v| v != 0)?;
                            let right = row.iter().rposition(|&v| v != 0)?;
                            Some((left + right + 1) as i32)
                        }),
                );
                let axis = f64::from(b.x) + median_with(widths, median_buf) * 0.5;
                // Do not move the foot for subpixel edge rounding.
                if (axis - foot_x).abs() >= 1. {
                    foot_x = axis;
                }
            }
        }
        let foot_y = b.br().y + self.top;
        let Some(points) = self.support_under(round(foot_x), b, diameter(h), gold) else {
            return false;
        };
        let bounds = h | b;
        let mut silhouette = vec![0; bounds.area() as usize];
        let mask_bytes = &mask_bytes[..b.area() as usize];
        for (part, pixels) in [(h, sample.mask.as_slice()), (b, mask_bytes)] {
            for (dy, row) in pixels.chunks_exact(part.width as usize).enumerate() {
                let start = ((part.y - bounds.y) as usize + dy) * bounds.width as usize
                    + (part.x - bounds.x) as usize;
                for (dst, &v) in silhouette[start..].iter_mut().zip(row) {
                    *dst |= v;
                }
            }
        }
        out.push((
            h + origin,
            SkinMatch {
                x: foot_x,
                y: f64::from(foot_y),
                score: head.roundness.min(body.solidity),
                bbox: (
                    bounds.x as usize,
                    (bounds.y + self.top) as usize,
                    bounds.width as usize,
                    bounds.height as usize,
                ),
                mask: silhouette,
                support_points: points,
            },
        ));
        true
    }
}

fn visit(
    frame: &Frame,
    support: Option<&[u8]>,
    allow_backdrop: bool,
    selection: &mut Selection,
    scratch: &mut SkinScratch,
) -> CvResult<()> {
    let (width, height) = (frame.width as i32, frame.height as i32);
    if let Some(m) = support {
        let active = count_nonzero_bytes(m);
        if active == 0 || active as f64 / m.len() as f64 > 0.90 {
            return Ok(());
        }
    }
    let top = (f64::from(height) * 0.35) as i32;
    let crop_rows = height - top;
    let crop_cols = width;
    let crop_rows_u = crop_rows as usize;
    let crop_cols_u = crop_cols as usize;
    let crop_len = crop_rows_u * crop_cols_u;
    scratch.lab_buf.resize(crop_len * 3, 0);
    scratch.gray_buf.resize(crop_len, 0);
    for ch in &mut scratch.ch_bufs {
        ch.resize(crop_len, 0);
    }
    let mapstep = crop_cols_u + 2;
    scratch.edge_padded.resize(mapstep * (crop_rows_u + 2), 0);
    let bgr_crop =
        &frame.bgr[top as usize * crop_cols_u * 3..height as usize * crop_cols_u * 3];
    let use_pool = crop_len >= 32_768;
    if use_pool && scratch.pool.is_none() {
        let workers = std::thread::available_parallelism()
            .map_or(1, |n| n.get().min(4))
            .saturating_sub(1);
        if workers > 0 {
            scratch.pool = Some(std::sync::Arc::new(crate::screen::WorkPool::new(workers)));
        }
    }
    let pool_threads = if use_pool {
        scratch
            .pool
            .as_deref()
            .map_or(1, crate::screen::WorkPool::max_threads)
    } else {
        1
    };
    if scratch.workers.len() < pool_threads {
        scratch.workers.resize_with(pool_threads, WorkerScratch::default);
    }
    #[cfg(target_arch = "x86_64")]
    let avx2 = is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let avx2 = false;
    {
        struct ColorBand<'a> {
            rows: i32,
            bgr: &'a [u8],
            lab: &'a mut [u8],
            gray: &'a mut [u8],
            ch0: &'a mut [u8],
            ch1: &'a mut [u8],
            ch2: &'a mut [u8],
            err: Option<opencv::Error>,
        }
        let n_bands = pool_threads.min(crop_rows_u).max(1);
        let [c0, c1, c2] = &mut scratch.ch_bufs;
        let mut bands = Vec::with_capacity(n_bands);
        let mut rem_bgr = bgr_crop;
        let mut rem_lab = scratch.lab_buf.as_mut_slice();
        let mut rem_gray = scratch.gray_buf.as_mut_slice();
        let mut rem_c0 = c0.as_mut_slice();
        let mut rem_c1 = c1.as_mut_slice();
        let mut rem_c2 = c2.as_mut_slice();
        for b in 0..n_bands {
            let y0 = b * crop_rows_u / n_bands;
            let y1 = (b + 1) * crop_rows_u / n_bands;
            let rows = y1 - y0;
            let px = rows * crop_cols_u;
            let (bgr, rb) = rem_bgr.split_at(px * 3);
            rem_bgr = rb;
            let (lab, rl) = rem_lab.split_at_mut(px * 3);
            rem_lab = rl;
            let (gray, rg) = rem_gray.split_at_mut(px);
            rem_gray = rg;
            let (ch0, rc0) = rem_c0.split_at_mut(px);
            rem_c0 = rc0;
            let (ch1, rc1) = rem_c1.split_at_mut(px);
            rem_c1 = rc1;
            let (ch2, rc2) = rem_c2.split_at_mut(px);
            rem_c2 = rc2;
            bands.push(ColorBand {
                rows: rows as i32,
                bgr,
                lab,
                gray,
                ch0,
                ch1,
                ch2,
                err: None,
            });
        }
        let run_color = |_i: usize, band: &mut ColorBand<'_>| {
            let res = (|| -> CvResult<()> {
                let src_mat =
                    Mat::new_rows_cols_with_bytes::<Vec3b>(band.rows, crop_cols, band.bgr)?;
                let mut lab_mat =
                    Mat::new_rows_cols_with_bytes_mut::<Vec3b>(band.rows, crop_cols, band.lab)?;
                imgproc::cvt_color_def(&src_mat, &mut lab_mat, imgproc::COLOR_BGR2Lab)?;
                crate::screen::bgr_row_to_gray(band.bgr, band.gray, false, avx2);
                split_lab_3ch(band.lab, band.ch0, band.ch1, band.ch2);
                Ok(())
            })();
            if let Err(e) = res {
                band.err = Some(e);
            }
        };
        if n_bands > 1 {
            scratch.pool.as_ref().unwrap().for_each_mut(&mut bands, run_color);
        } else {
            run_color(0, &mut bands[0]);
        }
        for band in bands {
            if let Some(e) = band.err {
                return Err(e);
            }
        }
    }
    {
        let mapstep = crop_cols_u + 2;
        let map_total = mapstep * (crop_rows_u + 2);
        let n_row_bands = if use_pool && pool_threads > 1 {
            pool_threads.min(crop_rows_u).max(1)
        } else {
            1
        };
        for cs in &mut scratch.canny_scratch {
            cs.map.resize(map_total, 1);
            cs.map[..mapstep].fill(1);
            cs.map[(crop_rows_u + 1) * mapstep..].fill(1);
            if cs.band_seeds.len() < n_row_bands {
                cs.band_seeds.resize_with(n_row_bands, Vec::new);
            } else {
                cs.band_seeds.truncate(n_row_bands);
            }
        }
        if n_row_bands > 1 {
            struct CannyBandTask<'a> {
                src: &'a [u8],
                y0: usize,
                y1: usize,
                low: i32,
                high: i32,
                map_band: &'a mut [u8],
                seeds: &'a mut Vec<usize>,
            }
            let [cs0, cs1, cs2, cs3] = &mut scratch.canny_scratch;
            let ordered = [
                (scratch.ch_bufs[0].as_slice(), 20, 60, cs1),
                (scratch.gray_buf.as_slice(), 25, 70, cs0),
                (scratch.ch_bufs[1].as_slice(), 20, 60, cs2),
                (scratch.ch_bufs[2].as_slice(), 20, 60, cs3),
            ];
            let mut tasks: Vec<std::sync::Mutex<CannyBandTask<'_>>> =
                Vec::with_capacity(4 * n_row_bands);
            // Push L and gray first so denser bands start immediately under work-stealing.
            for (src, low, high, cs) in ordered {
                let mut rem_map = &mut cs.map[mapstep..(crop_rows_u + 1) * mapstep];
                let mut rem_seeds = cs.band_seeds.as_mut_slice();
                for b in 0..n_row_bands {
                    let y0 = b * crop_rows_u / n_row_bands;
                    let y1 = (b + 1) * crop_rows_u / n_row_bands;
                    let (map_band, rm) = rem_map.split_at_mut((y1 - y0) * mapstep);
                    rem_map = rm;
                    let (sb, rs) = rem_seeds.split_at_mut(1);
                    rem_seeds = rs;
                    tasks.push(std::sync::Mutex::new(CannyBandTask {
                        src,
                        y0,
                        y1,
                        low,
                        high,
                        map_band,
                        seeds: &mut sb[0],
                    }));
                }
            }
            let next_task = std::sync::atomic::AtomicUsize::new(0);
            let n_tasks = tasks.len();
            let run_sobel_nms = |_i: usize, worker: &mut WorkerScratch| loop {
                let idx = next_task.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if idx >= n_tasks {
                    break;
                }
                let mut guard = tasks[idx].lock().unwrap_or_else(|e| e.into_inner());
                let t = &mut *guard;
                canny_sobel_nms_band(
                    t.src,
                    crop_cols_u,
                    crop_rows_u,
                    t.y0,
                    t.y1,
                    t.low,
                    t.high,
                    t.map_band,
                    t.seeds,
                    &mut worker.canny_row,
                    avx2,
                );
            };
            scratch
                .pool
                .as_ref()
                .unwrap()
                .for_each_mut(&mut scratch.workers[..pool_threads], run_sobel_nms);
            drop(tasks);
            scratch
                .pool
                .as_ref()
                .unwrap()
                .for_each_mut(&mut scratch.canny_scratch, |_i, cs| {
                    canny_hysteresis(crop_cols_u, cs);
                });
        } else {
            let channels: [(&[u8], i32, i32); 4] = [
                (scratch.gray_buf.as_slice(), 25, 70),
                (scratch.ch_bufs[0].as_slice(), 20, 60),
                (scratch.ch_bufs[1].as_slice(), 20, 60),
                (scratch.ch_bufs[2].as_slice(), 20, 60),
            ];
            let row_sc = &mut scratch.workers[0].canny_row;
            for ((src, low, high), cs) in channels.into_iter().zip(&mut scratch.canny_scratch) {
                canny_sobel_nms_band(
                    src,
                    crop_cols_u,
                    crop_rows_u,
                    0,
                    crop_rows_u,
                    low,
                    high,
                    &mut cs.map[mapstep..(crop_rows_u + 1) * mapstep],
                    &mut cs.band_seeds[0],
                    row_sc,
                    avx2,
                );
                canny_hysteresis(crop_cols_u, cs);
            }
        }
    }
    {
        let mapstep = crop_cols_u + 2;
        let m0 = scratch.canny_scratch[0].map.as_slice();
        let m1 = scratch.canny_scratch[1].map.as_slice();
        let m2 = scratch.canny_scratch[2].map.as_slice();
        let m3 = scratch.canny_scratch[3].map.as_slice();
        scratch.edge_padded[..mapstep].fill(0);
        scratch.edge_padded[(crop_rows_u + 1) * mapstep..].fill(0);
        struct MergeBand<'a> {
            y0: usize,
            rows: usize,
            dst_padded: &'a mut [i8],
        }
        let n_bands = pool_threads.min(crop_rows_u).max(1);
        let mut bands = Vec::with_capacity(n_bands);
        let mut rem_dst = &mut scratch.edge_padded[mapstep..(crop_rows_u + 1) * mapstep];
        for b in 0..n_bands {
            let y0 = b * crop_rows_u / n_bands;
            let y1 = (b + 1) * crop_rows_u / n_bands;
            let rows = y1 - y0;
            let (dst_padded, rest) = rem_dst.split_at_mut(rows * mapstep);
            rem_dst = rest;
            bands.push(MergeBand {
                y0,
                rows,
                dst_padded,
            });
        }
        let run_merge = |_i: usize, band: &mut MergeBand<'_>| {
            for dy in 0..band.rows {
                let off = (band.y0 + dy + 1) * mapstep + 1;
                let r0 = &m0[off..off + crop_cols_u];
                let r1 = &m1[off..off + crop_cols_u];
                let r2 = &m2[off..off + crop_cols_u];
                let r3 = &m3[off..off + crop_cols_u];
                let padded_row = &mut band.dst_padded[dy * mapstep..(dy + 1) * mapstep];
                padded_row[0] = 0;
                padded_row[crop_cols_u + 1] = 0;
                let dst_row = &mut padded_row[1..1 + crop_cols_u];
                #[cfg(target_arch = "x86_64")]
                if avx2 {
                    // SAFETY: AVX2 support verified and slices have length `crop_cols_u`.
                    unsafe { finalize_or4_row_i8_avx2(r0, r1, r2, r3, dst_row) };
                    continue;
                }
                for ((((d, &a), &b), &c), &e) in dst_row
                    .iter_mut()
                    .zip(r0)
                    .zip(r1)
                    .zip(r2)
                    .zip(r3)
                {
                    *d = i8::from(a == 2 || b == 2 || c == 2 || e == 2);
                }
            }
        };
        if n_bands > 1 {
            scratch.pool.as_ref().unwrap().for_each_mut(&mut bands, run_merge);
        } else {
            run_merge(0, &mut bands[0]);
        }
        #[cfg(test)]
        {
            scratch.edge_snapshot.resize(crop_len, 0);
            for y in 0..crop_rows_u {
                let src_row = &scratch.edge_padded[(y + 1) * mapstep + 1..(y + 1) * mapstep + 1 + crop_cols_u];
                let dst_row = &mut scratch.edge_snapshot[y * crop_cols_u..(y + 1) * crop_cols_u];
                for (&s, d) in src_row.iter().zip(dst_row.iter_mut()) {
                    *d = if s != 0 { 255 } else { 0 };
                }
            }
        }
    }
    let lab_view = material::LabView {
        pixels: scratch.lab_buf.as_chunks::<3>().0,
        cols: crop_cols_u,
        rows: crop_rows_u,
    };
    struct Fragment {
        hull: Contour,
        bounds: Rect,
        gold_only: bool,
        recovered: Vec<Head>,
    }
    enum HeadSlot {
        Direct(Head),
        Recover(Fragment),
    }
    let (mut head_slots, mut shapes, mut platforms) = (Vec::new(), Vec::new(), Vec::new());
    let h_min = 8f64.max(f64::from(width) * 0.018);
    let h_max = f64::from(width) * 0.10;
    let d_min = 0.9 * h_min;
    let d_max = 1.125 * h_max;
    let min_platform_w = f64::from(width) * 0.08;
    let min_platform_area = f64::from(width) * f64::from(height) * 0.003;
    let min_foot_y = f64::from(height) * selection.min_foot_ratio;
    let origin = Point::new(0, top);
    let sel_height = selection.height;
    let sel_min_foot = selection.min_foot_ratio;
    {
        let WorkerScratch {
            hull_scratch: hull_sc,
            contour_pts,
            ..
        } = &mut scratch.workers[0];
        let mut consider_head = |b: Rect, h: &[Point], area: f64, solid: bool| {
            let roundness = circularity(h, area);
            match (head_kind(width, b, roundness), solid) {
                (1, true) => {
                    if can_have_upright_body(sel_height, sel_min_foot, b + origin) {
                        head_slots.push(HeadSlot::Direct(Head {
                            bounds: b,
                            hull: h.to_vec(),
                            roundness,
                        }));
                    }
                }
                // A distant horizontal shape can block backdrop recovery, but
                // a broken edge still needs a complete gold head and upright body.
                (2, true) | (1, false) => {
                    let duplicate = head_slots.iter().position(|slot| {
                        matches!(slot, HeadSlot::Recover(f) if f.bounds == b && f.hull == h)
                    });
                    if let Some(index) = duplicate {
                        // The last discovery is first in OpenCV's reversed contour order.
                        head_slots[index..].rotate_left(1);
                    } else {
                        head_slots.push(HeadSlot::Recover(Fragment {
                            hull: h.to_vec(),
                            bounds: b,
                            gold_only: !solid,
                            recovered: Vec::new(),
                        }));
                    }
                }
                _ => {}
            }
        };
        contours::find_contours_padded_i8(
            &mut scratch.edge_padded,
            crop_cols_u,
            crop_rows_u,
            false,
            Point::default(),
            contour_pts,
            |pts, b| {
                if pts.len() < 2 {
                    return;
                }
                if b.x <= 1
                    || b.br().x >= width - 1
                    || b.width < 5
                    || b.height < 5
                    || b.width * b.height < 20
                {
                    return;
                }
                let bw = f64::from(b.width);
                let bh = f64::from(b.height);
                let maybe_platform = bw >= min_platform_w && bw * bh >= min_platform_area;
                let maybe_head =
                    (h_min..=h_max).contains(&bw) && (0.65..=1.55).contains(&(bw / bh));
                let foot_y = b.br().y + top;
                let maybe_body = bh >= 1.15 * bw
                    && f64::from(foot_y) >= min_foot_y
                    && foot_y < height - 2
                    && (0.54 * d_min..=1.66 * d_max).contains(&bw)
                    && (1.14 * d_min..=3.81 * d_max).contains(&bh);
                if !(maybe_platform || maybe_head || maybe_body) {
                    return;
                }
                let h = convex_hull_into(pts, hull_sc);
                let area = contour_area_pts(h);
                if area < 20. {
                    return;
                }
                let solidity = contour_area_pts(pts) / area;
                if maybe_body && solidity >= 0.86 {
                    shapes.push(Shape {
                        bounds: b,
                        contour: pts.to_vec(),
                        solidity,
                    });
                }
                if maybe_platform && area >= min_platform_area {
                    platforms.push(Platform {
                        bounds: b,
                        hull: h.to_vec(),
                        area,
                    });
                }
                let solid = solidity >= HEAD_SOLIDITY;
                if maybe_head && (solid || allow_backdrop || support.is_some()) {
                    consider_head(b, h, area, solid);
                } else if maybe_platform && !solid && support.is_some() {
                    // A neutral platform edge can join the head. Split where
                    // no tolerance in gold_material can accept the colour.
                    // Each arc still has to yield a complete, separate head.
                    for arc in pts.split(|p| {
                        let lab = lab_view.pixels[p.y as usize * crop_cols_u + p.x as usize];
                        lab[2].saturating_sub(128) <= lab[1].abs_diff(128)
                    }) {
                        if arc.len() < 3 {
                            continue;
                        }
                        let b = bounds_of(arc);
                        if !(h_min..=h_max).contains(&f64::from(b.width)) {
                            continue;
                        }
                        let h = convex_hull_into(arc, hull_sc);
                        let area = contour_area_pts(h);
                        if area >= 20. {
                            consider_head(b, h, area, false);
                        }
                    }
                }
            },
        );
    }
    // Match OpenCV `find_contours(RETR_LIST)` exact reverse discovery order for deterministic ties.
    head_slots.reverse();
    shapes.reverse();
    platforms.reverse();
    let fragments: Vec<_> = head_slots
        .iter_mut()
        .filter_map(|slot| match slot {
            HeadSlot::Recover(f) => Some(f),
            HeadSlot::Direct(_) => None,
        })
        .collect();
    let recover = |f: &mut Fragment, worker: &mut WorkerScratch| {
        for rec in material::recover_heads(
            lab_view,
            &f.hull,
            f.bounds,
            f.gold_only,
            &mut worker.morph_scratch,
            &mut worker.region_scratch,
            &mut worker.mat_scratch,
        ) {
            let h = convex_hull_into(&rec, &mut worker.hull_scratch);
            let area = contour_area_pts(h);
            if area < 20. || contour_area_pts(&rec) / area < HEAD_SOLIDITY {
                continue;
            }
            let bounds = bounds_of(&rec);
            let roundness = circularity(h, area);
            if head_kind(width, bounds, roundness) == 1
                && can_have_upright_body(sel_height, sel_min_foot, bounds + origin)
            {
                f.recovered.push(Head {
                    bounds,
                    hull: h.to_vec(),
                    roundness,
                });
            }
        }
    };
    let n_rec_threads = pool_threads.min(fragments.len());
    if use_pool && n_rec_threads > 1 {
        let slots: Vec<_> = fragments.into_iter().map(std::sync::Mutex::new).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        let run_rec = |_i: usize, worker: &mut WorkerScratch| loop {
            let idx = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let Some(slot) = slots.get(idx) else {
                break;
            };
            let mut f = slot.lock().unwrap_or_else(|e| e.into_inner());
            recover(&mut f, worker);
        };
        scratch
            .pool
            .as_ref()
            .unwrap()
            .for_each_mut(&mut scratch.workers[..n_rec_threads], run_rec);
    } else {
        for f in fragments {
            recover(f, &mut scratch.workers[0]);
        }
    }
    let mut heads: Vec<Head> = Vec::with_capacity(head_slots.len());
    let mut push_unique_head = |h: Head| {
        if !heads
            .iter()
            .any(|prev| prev.bounds == h.bounds && prev.hull == h.hull)
        {
            heads.push(h);
        }
    };
    for slot in head_slots {
        match slot {
            HeadSlot::Direct(h) => push_unique_head(h),
            HeadSlot::Recover(f) => {
                for h in f.recovered {
                    push_unique_head(h);
                }
            }
        }
    }
    let SkinScratch {
        ch_bufs,
        pool,
        workers,
        ..
    } = scratch;
    let scene = Scene {
        lab: lab_view,
        lab_l: &ch_bufs[0],
        lab_a: &ch_bufs[1],
        lab_b: &ch_bufs[2],
        platforms,
        support,
        width,
        height,
        top,
    };
    struct HeadWork {
        head: Head,
        sample: Option<material::Material>,
        cached_mat: Option<material::CachedMaterial>,
        matches: Vec<(Rect, SkinMatch)>,
    }
    let mut work: Vec<std::sync::Mutex<HeadWork>> = heads
        .into_iter()
        .map(|head| {
            std::sync::Mutex::new(HeadWork {
                head,
                sample: None,
                cached_mat: None,
                matches: Vec::new(),
            })
        })
        .collect();
    for (backdrop, shade) in [(false, false), (true, false), (false, true)] {
        let restricted = !allow_backdrop || !selection.matches.is_empty();
        if shade || (backdrop && restricted) {
            // Restricted recovery needs a separate gold head and platform support.
            if selection.matches.len() > 1 || (restricted && support.is_none()) {
                break;
            }
            work.retain_mut(|slot| {
                let item = slot.get_mut().unwrap();
                let head = item.head.bounds + origin;
                item.sample.as_ref().is_some_and(gold_material)
                    && selection
                        .matches
                        .iter()
                        .all(|(h, _)| (*h & head).area() == 0)
            });
            if work.is_empty() {
                break;
            }
        }
        let n_head_threads = if use_pool {
            pool_threads.min(work.len()).max(1)
        } else {
            1
        };
        let process_one = |item: &mut HeadWork, w: &mut WorkerScratch| {
            item.matches.clear();
            if !backdrop && !shade {
                item.sample = material::sample_head(
                    scene.lab,
                    &item.head.hull,
                    item.head.bounds,
                    &mut w.morph_scratch,
                    &mut w.fill_scratch,
                );
            }
            let Some(sample) = item.sample.as_mut() else {
                return;
            };
            let mut original_found = false;
            if shade {
                // Downsampling can erase the shaded flank of a metallic pawn.
                // Resample only luminance on the shaded half of the same head.
                let h = item.head.bounds;
                let lower = Rect::new(h.width / 4, h.height / 2, h.width / 2, h.height * 3 / 8);
                let Some(dark) = material::median_colour_roi_slice(
                    scene.lab,
                    lower + h.tl(),
                    &sample.mask,
                    h.width as usize,
                    lower,
                ) else {
                    return;
                };
                if dark[0] >= sample.colour[0] || material::distance(dark, sample.colour) > 35. {
                    return;
                }
                sample.colour[0] = dark[0];
            } else if !backdrop {
                for body in &shapes {
                    original_found |= scene.measure(
                        sel_height,
                        sel_min_foot,
                        &mut item.matches,
                        &item.head,
                        sample,
                        body,
                        &mut w.widths,
                        &mut w.median_buf,
                        &mut w.morph_scratch,
                        &mut w.fill_scratch,
                        &mut w.fill_buf,
                    );
                }
            }
            let head_global = item.head.bounds + origin;
            material::visit_bodies(
                scene.lab,
                scene.lab_l,
                scene.lab_a,
                scene.lab_b,
                item.head.bounds,
                sample,
                &mut item.cached_mat,
                backdrop,
                shade,
                original_found,
                sel_height,
                sel_min_foot,
                scene.top,
                &mut w.morph_scratch,
                &mut w.region_scratch,
                &mut w.mat_scratch,
                &mut w.hull_scratch,
                |b| upright_bounds(sel_height, sel_min_foot, head_global, b + origin),
                |body, ms| {
                    scene.measure(
                        sel_height,
                        sel_min_foot,
                        &mut item.matches,
                        &item.head,
                        sample,
                        body,
                        &mut w.widths,
                        &mut w.median_buf,
                        ms,
                        &mut w.fill_scratch,
                        &mut w.fill_buf,
                    )
                },
            );
        };
        if n_head_threads > 1 {
            let next_head = std::sync::atomic::AtomicUsize::new(0);
            let total = work.len();
            let run_heads = |_i: usize, worker: &mut WorkerScratch| loop {
                let idx = next_head.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if idx >= total {
                    break;
                }
                let mut item = work[idx].lock().unwrap_or_else(|e| e.into_inner());
                process_one(&mut item, worker);
            };
            pool.as_ref()
                .unwrap()
                .for_each_mut(&mut workers[..n_head_threads], run_heads);
            for slot_mtx in &mut work {
                let item = slot_mtx.get_mut().unwrap_or_else(|e| e.into_inner());
                for m in item.matches.drain(..) {
                    consider(selection, m);
                }
            }
        } else {
            let w = &mut workers[0];
            for slot_mtx in &mut work {
                let item = slot_mtx.get_mut().unwrap_or_else(|e| e.into_inner());
                process_one(item, w);
                for m in item.matches.drain(..) {
                    consider(selection, m);
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use opencv::{
        core::{self, Vector},
        prelude::*,
    };
    use std::path::Path;

    fn fixture(name: &str) -> Frame {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../tests/fixtures")
            .join(format!("{name}.png"));
        Frame::read(&path).unwrap()
    }

    #[test]
    fn standing_feet_stay_on_the_labelled_character() {
        // Foot labels from the existing real-image regressions (pixel units).
        for (name, x, y, tolerance) in [
            ("skin-gold-play", 173., 647., 2.),
            ("skin-gold-red-platform", 350., 613., 2.),
            ("skin-gold-green-platform", 407., 657., 2.),
            ("skin-gold-cardboard", 391., 643., 3.),
            ("skin-gold-white-book", 150., 659., 3.),
            ("skin-gold-start-texture", 173., 645., 2.),
            ("skin-gold-round-platform", 232., 611., 2.),
            ("skin-gold-yellow-platform", 356., 618., 2.),
            ("skin-gold-tan-background", 175., 646., 2.),
            ("skin-gold-narrow-pylon", 165., 650., 2.),
            ("skin-gold-yellow-badge", 364., 626., 2.),
            ("skin-gold-cardboard-seam", 338., 606., 1.),
            ("skin-gold-cardboard-bonus", 200., 630., 1.),
            ("purple-cylinder-stall", 264., 593., 2.),
        ] {
            let m = detect_skin(&fixture(name), None, 0.5, true).expect(name);
            assert!(
                (m.x - x).abs() <= tolerance && (m.y - y).abs() <= tolerance,
                "{name}: foot ({}, {})",
                m.x,
                m.y
            );
            let (_, top, width, height) = m.bbox;
            assert_eq!(m.mask.len(), width * height, "{name}");
            assert_eq!(top + height, m.y as usize, "{name}");
            assert!(
                m.mask[..width].contains(&255) && m.mask[(height - 1) * width..].contains(&255)
            );
            assert!((0.84..=1.).contains(&m.score), "{name}: {}", m.score);
        }
    }

    #[test]
    fn a_brightened_seam_does_not_pull_the_gold_axis_sideways() {
        let mut frame = fixture("skin-gold-cardboard-seam");
        for v in &mut frame.bgr {
            *v = v.saturating_add(2);
        }
        let m = detect_skin(&frame, None, 0.5, true).unwrap();
        assert!((m.x - 338.).abs() <= 1. && m.y == 606., "({}, {})", m.x, m.y);
    }

    #[test]
    fn a_dark_shadow_touching_the_gold_foot_stays_off_the_silhouette() {
        let mut frame = fixture("skin-gold-play");
        for dx in 0..77 {
            let start = 645 + dx / 4;
            for y in start..start + 4 {
                let i = (y * frame.width + 172 + dx) * 3;
                frame.bgr[i..i + 3].copy_from_slice(&[60, 63, 65]);
            }
        }
        let m = detect_skin(&frame, None, 0.5, true).unwrap();
        assert_eq!((m.x, m.y), (173., 646.));
        assert_eq!(m.bbox, (153, 538, 40, 108));
    }

    #[test]
    fn incomplete_or_competing_silhouettes_have_no_winner() {
        let mut frame = fixture("skin-gold-yellow-badge");
        for row in 518..628 {
            let start = (row * frame.width + 345) * 3;
            frame
                .bgr
                .copy_within(start..start + 40 * 3, (row * frame.width + 145) * 3);
        }
        assert!(
            detect_skin(&frame, None, 0.5, true).is_none(),
            "two complete people"
        );
        let mut frame = fixture("skin-gold-yellow-badge");
        let background = frame.bgr[(100 * frame.width + 460) * 3..][..3].to_vec();
        for row in 575..611 {
            for x in 345..385 {
                frame.bgr[(row * frame.width + x) * 3..][..3].copy_from_slice(&background);
            }
        }
        assert!(
            detect_skin(&frame, None, 0.5, true).is_none(),
            "missing body"
        );
    }

    #[test]
    fn support_requires_a_valid_mask_and_two_rows_under_one_foot() {
        let frame = fixture("skin-gold-narrow-pylon");
        let mut support = vec![0; frame.width * frame.height];
        assert!(detect_skin(&frame, Some(&support), 0.5, true).is_none());
        support.fill(255);
        assert!(detect_skin(&frame, Some(&support), 0.5, true).is_none());
        support.fill(0);
        support[(649 + 6) * frame.width + 166] = 255;
        assert!(detect_skin(&frame, Some(&support), 0.5, true).is_none());
        support[(649 + 10) * frame.width + 166] = 255;
        let m = detect_skin(&frame, Some(&support), 0.5, true).unwrap();
        // The two off-centre support pixels do not move the upright axis.
        assert_eq!((m.x, m.y), (164.5, 649.));
        assert!(m.support_points.is_empty());

        // The same two support samples must not bridge a one-row break.
        let mut gap = frame;
        let start = m.y as usize * gap.width * 3;
        let pixels = gap.bgr[start..start + gap.width * 3].as_chunks_mut::<3>().0;
        pixels.fill(pixels[2]);
        assert!(detect_skin(&gap, Some(&support), 0.5, true).is_none());

        // A broad outlined platform can fill in precisely the missing rows.
        let mut frame = fixture("skin-gold-play");
        let mut outside = vec![0; frame.width * frame.height];
        outside[0] = 255;
        let m = detect_skin(&frame, Some(&outside), 0.5, true).unwrap();
        let xs = m.x.round_ties_even() as usize;
        let ys = m.y as usize;
        let expected: Vec<_> = [6, 10, 14, 18, 24]
            .into_iter()
            .flat_map(|dy| (xs - 4..=xs + 4).map(move |x| (x, ys + dy)))
            .collect();
        assert_eq!(m.support_points, expected);

        // A platform pixel inside a real gap must not connect the foot to the hull.
        for y in ys + 4..ys + 9 {
            for x in xs - 10..=xs + 10 {
                if x != xs || y != ys + 6 {
                    let start = (y * frame.width + 2) * 3;
                    frame
                        .bgr
                        .copy_within(start..start + 3, (y * frame.width + x) * 3);
                }
            }
        }
        assert!(detect_skin(&frame, Some(&outside), 0.5, true).is_none());
    }

    #[test]
    fn resampled_skins_keep_their_feet_and_reject_falls() {
        let reference = crate::Config::default();
        let mut vision = crate::vision::Vision::new(&reference, "simd").unwrap();
        for (name, width, height, foot) in [
            ("skin-gold-cardboard-bonus", 360, 684, Some((200., 630.))),
            ("skin-gold-cardboard-seam", 360, 684, Some((338., 606.))),
            ("skin-gold-cardboard", 360, 684, Some((391., 643.))),
            ("skin-gold-yellow-badge", 830, 1575, Some((364., 626.))),
            ("skin-gold-falling", 360, 684, None),
            ("purple-horizontal-fall", 830, 1575, None),
        ] {
            let mut capture_size = reference.clone();
            capture_size.0["window_ref_width"] = width.into();
            capture_size.0["window_ref_height"] = height.into();
            let capture = fixture(name).for_recognition(&capture_size).unwrap();
            let frame = capture.for_recognition(&reference).unwrap();
            vision.reset_prior();
            let result = vision.detect(&frame).unwrap();
            if let Some((x, y)) = foot {
                let piece = result.piece.expect(name);
                assert_eq!(piece.source, "skin-shape", "{name}");
                let foot_bottom_y = f64::from(piece.bbox[1] + piece.bbox[3]);
                let contact_offset =
                    reference.f("piece_anchor_dy_ratio").abs() * frame.height as f64;
                assert!(
                    (piece.x - x).hypot(foot_bottom_y - y) <= 4.,
                    "{name}: {piece:?}"
                );
                assert!(
                    (piece.y - (foot_bottom_y - contact_offset)).abs() <= 1e-6,
                    "{name}: {piece:?}"
                );
                assert!(result.target.is_some(), "{name}");
            } else {
                assert!(result.piece.is_none() && result.target.is_none(), "{name}");
            }
        }
    }

    #[test]
    fn backdrop_recovery_keeps_the_complete_resampled_cardboard_silhouette() {
        let cfg = crate::Config::default();
        let mut small = cfg.clone();
        small.0["window_ref_width"] = 360.into();
        small.0["window_ref_height"] = 684.into();
        // Preserve the original masks except for tape at rows 606–608 of the seam.
        for (name, foot, bounds, crc) in [
            (
                "skin-gold-cardboard-bonus",
                (200., 631.),
                (180, 523, 40, 108),
                0xc1377bc2,
            ),
            (
                "skin-gold-cardboard-seam",
                (338., 606.),
                (318, 499, 40, 107),
                0xf7712a50,
            ),
        ] {
            let frame = fixture(name)
                .for_recognition(&small)
                .unwrap()
                .for_recognition(&cfg)
                .unwrap();
            assert!(detect_skin(&frame, None, 0.5, false).is_none(), "{name}");
            let m = detect_skin(&frame, None, 0.5, true).expect(name);
            assert_eq!(
                ((m.x, m.y), m.bbox, crc32fast::hash(&m.mask)),
                (foot, bounds, crc),
                "{name}"
            );
        }
    }

    #[test]
    fn falling_frames_cannot_confirm_a_landing_after_an_upright_piece() {
        let mut vision = crate::vision::Vision::new(&crate::Config::default(), "cpu").unwrap();
        for (standing, falling) in [
            ("purple-cylinder-stall", "purple-horizontal-fall"),
            ("skin-gold-play", "skin-gold-falling"),
        ] {
            assert!(
                vision
                    .detect_piece_only(&fixture(standing))
                    .unwrap()
                    .piece
                    .is_some(),
                "{standing}"
            );
            assert!(
                vision
                    .detect_piece_only(&fixture(falling))
                    .unwrap()
                    .piece
                    .is_none(),
                "{falling}"
            );
        }
    }

    #[test]
    fn count_nonzero_bytes_matches_scalar_across_tail_lengths() {
        for len in [0usize, 1, 15, 31, 32, 33, 63, 64, 65, 100] {
            let bytes: Vec<u8> = (0..len)
                .map(|i| if i % 3 == 0 { 255 } else { 0 })
                .collect();
            let expected = bytes.iter().filter(|&&b| b != 0).count();
            assert_eq!(count_nonzero_bytes(&bytes), expected, "len={len}");
        }
    }

    #[test]
    fn or_assign_bytes_matches_scalar_across_tail_lengths() {
        for len in [0usize, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 65] {
            let mut dst: Vec<u8> = (0..len).map(|i| ((i * 19) % 256) as u8).collect();
            let src: Vec<u8> = (0..len).map(|i| ((i * 41 + 7) % 256) as u8).collect();
            let expected: Vec<u8> = dst.iter().zip(&src).map(|(&a, &b)| a | b).collect();
            or_assign_bytes(&mut dst, &src);
            assert_eq!(dst, expected, "len={len}");
        }
    }

    #[test]
    fn parallel_canny_or4_matches_sequential_canny_edges() {
        for len in [0usize, 1, 7, 8, 15, 31, 32, 33, 63, 64, 65, 99] {
            let mut dst: Vec<u8> = (0..len).map(|i| ((i * 13) % 256) as u8).collect();
            let a: Vec<u8> = (0..len).map(|i| ((i * 29 + 3) % 256) as u8).collect();
            let b: Vec<u8> = (0..len).map(|i| ((i * 37 + 11) % 256) as u8).collect();
            let c: Vec<u8> = (0..len).map(|i| ((i * 53 + 19) % 256) as u8).collect();
            let expected: Vec<u8> = (0..len).map(|i| dst[i] | a[i] | b[i] | c[i]).collect();
            or4_bytes(&mut dst, &a, &b, &c);
            assert_eq!(dst, expected, "or4 len={len}");
        }

        let frames = [
            fixture("skin-gold-play"),
            Frame {
                width: 243,
                height: 301,
                bgr: (0..243 * 301)
                    .flat_map(|i| {
                        let v = ((i * 29 + (i / 243) * 17) % 220 + 15) as u8;
                        [v, v.wrapping_mul(3), 255 - v]
                    })
                    .collect(),
            },
        ];
        let mut scratch = SkinScratch::default();
        for frame in &frames {
            let (width, height) = (frame.width as i32, frame.height as i32);
            let top = (f64::from(height) * 0.35) as i32;
            let borrowed = crate::template::bgr(frame).unwrap();
            let crop = borrowed.roi(Rect::new(0, top, width, height - top)).unwrap();
            let (mut seq_lab, mut seq_gray, mut seq_edges, mut seq_edge) =
                (Mat::default(), Mat::default(), Mat::default(), Mat::default());
            let mut seq_channels = Vector::<Mat>::new();
            imgproc::cvt_color_def(&crop, &mut seq_lab, imgproc::COLOR_BGR2Lab).unwrap();
            imgproc::cvt_color_def(&crop, &mut seq_gray, imgproc::COLOR_BGR2GRAY).unwrap();
            imgproc::canny_def(&seq_gray, &mut seq_edges, 25., 70.).unwrap();
            core::split(&seq_lab, &mut seq_channels).unwrap();
            let combined = seq_edges.data_bytes_mut().unwrap();
            for i in 0..seq_channels.len() {
                imgproc::canny_def(&seq_channels.get(i).unwrap(), &mut seq_edge, 20., 60.).unwrap();
                or_assign_bytes(combined, seq_edge.data_bytes().unwrap());
            }

            let mut selection = Selection {
                height,
                min_foot_ratio: 0.5,
                ..Selection::default()
            };
            visit(frame, None, true, &mut selection, &mut scratch).unwrap();
            let seq_g = seq_gray.data_bytes().unwrap();
            let bgr_crop = &frame.bgr[top as usize * frame.width * 3..];
            let g_diffs: Vec<_> = scratch
                .gray_buf
                .iter()
                .zip(seq_g)
                .enumerate()
                .filter(|(_, (a, b))| a != b)
                .take(10)
                .map(|(i, (&a, &b))| (i, [bgr_crop[3 * i], bgr_crop[3 * i + 1], bgr_crop[3 * i + 2]], a, b))
                .collect();
            assert!(
                g_diffs.is_empty(),
                "gray mismatch {}x{}: count={} first={g_diffs:?}",
                frame.width,
                frame.height,
                scratch.gray_buf.iter().zip(seq_g).filter(|(a, b)| a != b).count()
            );
            let seq_e = seq_edges.data_bytes().unwrap();
            let e_diffs: Vec<_> = scratch
                .edge_snapshot
                .iter()
                .zip(seq_e)
                .enumerate()
                .filter(|(_, (a, b))| a != b)
                .take(10)
                .map(|(i, (&a, &b))| (i, a, b))
                .collect();
            assert!(
                e_diffs.is_empty(),
                "edge mismatch {}x{}: count={} first={e_diffs:?}",
                frame.width,
                frame.height,
                scratch.edge_snapshot.iter().zip(seq_e).filter(|(a, b)| a != b).count()
            );
        }
    }
}
