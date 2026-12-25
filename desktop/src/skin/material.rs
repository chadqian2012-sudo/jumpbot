//! Frame-local Lab colour and texture proposals for one validated head.
use super::*;
use crate::vision::median_bin;
use crate::regions::{Mask, RegionScratch};
use opencv::core::Size;

#[derive(Default)]
pub(super) struct MaterialScratch {
    raw_plane: Vec<u8>,
    contour_padded: Vec<i8>,
    contour_pts: Vec<Point>,
    fill_scratch: contours::FillScratch,
    fill_buf: Vec<u8>,
    detail_ring: [Vec<u16>; 3],
    head_detail: Vec<u8>,
    body_detail: Vec<u8>,
    flecks: Vec<u8>,
    masked: Vec<u8>,
    horiz_u16: Vec<u16>,
    col_sum_u16: Vec<u16>,
    horiz_u32: Vec<u32>,
    col_sum_u32: Vec<u32>,
    mask_bits: Vec<u64>,
    remaining: Vec<u8>,
    border_colors: Vec<u32>,
    bg_colors: Vec<[u8; 3]>,
}

pub(super) struct CachedMaterial {
    mat: Vec<u8>,
    can_have_substantial: bool,
}

#[derive(Clone, Copy)]
pub(super) struct LabView<'a> {
    pub planes: &'a [Vec<u8>; 3],
    pub cols: usize,
    pub rows: usize,
}

impl LabView<'_> {
    pub(super) fn pixel(&self, i: usize) -> [u8; 3] {
        self.planes.each_ref().map(|ch| ch[i])
    }

    pub(super) fn pixels(
        &self,
        start: usize,
        len: usize,
    ) -> impl ExactSizeIterator<Item = [u8; 3]> + Clone + '_ {
        let [l, a, b] = self.planes.each_ref().map(|ch| &ch[start..][..len]);
        l.iter().zip(a).zip(b).map(|((&l, &a), &b)| [l, a, b])
    }
}

pub(super) struct Material {
    pub mask: Vec<u8>,
    core: Vec<u8>,
    core_count: usize,
    pub colour: [f64; 3],
    pub tolerance: f64,
}

pub(super) fn median_colour_roi_slice(
    lab: LabView<'_>,
    lab_roi: Rect,
    core: &[u8],
    core_cols: usize,
    core_roi: Rect,
) -> Option<[f64; 3]> {
    let lab_cols = lab.cols;
    let ox = lab_roi.x as usize;
    let oy = lab_roi.y as usize;
    let w = lab_roi.width as usize;
    let h = lab_roi.height as usize;
    let mut bins = [[0; 256]; 3];
    let mut count = 0;
    for dy in 0..h {
        let lab_start = (oy + dy) * lab_cols + ox;
        let core_start = (core_roi.y as usize + dy) * core_cols + core_roi.x as usize;
        for (p, &selected) in lab.pixels(lab_start, w)
            .zip(&core[core_start..core_start + w])
        {
            if selected == 0 {
                continue;
            }
            count += 1;
            for c in 0..3 {
                bins[c][usize::from(p[c])] += 1;
            }
        }
    }
    (count != 0).then(|| bins.map(|hist| median_bin(&hist, count)))
}

pub(super) fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

pub(super) fn sample_head(
    lab: LabView<'_>,
    head: &[Point],
    b: Rect,
    morph_scratch: &mut Vec<u64>,
    fill_scratch: &mut contours::FillScratch,
) -> Option<Material> {
    let (w, h) = (b.width as usize, b.height as usize);
    let mut mask = Vec::with_capacity(w * h);
    contours::fill_poly_into(head, b, fill_scratch, &mut mask);
    let core = erode_bytes(&mask, w, h, morph_scratch);
    let colour = median_colour_roi_slice(lab, b, &core, w, Rect::new(0, 0, b.width, b.height))?;
    let mut chroma = Vec::with_capacity(w * h);
    let (lab_cols, ox, oy) = (lab.cols, b.x as usize, b.y as usize);
    for dy in 0..h {
        let lab_start = (oy + dy) * lab_cols + ox;
        let core_start = dy * w;
        for (p, &selected) in lab.pixels(lab_start, w)
            .zip(&core[core_start..core_start + w])
        {
            if selected != 0 {
                chroma.push(
                    (f64::from(p[1]) - colour[1]).hypot(f64::from(p[2]) - colour[2]) as f32,
                );
            }
        }
    }
    let core_count = chroma.len();
    let rank = (core_count - 1) as f64 * 0.8;
    let (_, lo, upper) = chroma.select_nth_unstable_by(rank as usize, f32::total_cmp);
    let lo = *lo;
    let hi = if rank.fract() == 0. {
        lo
    } else {
        upper.iter().copied().fold(f32::INFINITY, f32::min)
    };
    let spread = f64::from(lo) + rank.fract() * f64::from(hi - lo);
    Some(Material {
        mask,
        core,
        core_count,
        colour,
        tolerance: (spread + 6.).clamp(12., 20.),
    })
}

fn material_plane_roi_into(lab: LabView<'_>, roi: Rect, sample: &Material, plane: &mut Vec<u8>) {
    let (w, h) = (roi.width as usize, roi.height as usize);
    plane.resize(w * h, 0);
    plane.fill(0);
    let (lab_cols, ox, oy) = (lab.cols, roi.x as usize, roi.y as usize);
    let dl2: [f64; 256] = std::array::from_fn(|v| {
        let d = f64::from(v as u8) - sample.colour[0];
        d * d
    });
    let da2: [f64; 256] = std::array::from_fn(|v| {
        let d = f64::from(v as u8) - sample.colour[1];
        d * d
    });
    let db2: [f64; 256] = std::array::from_fn(|v| {
        let d = f64::from(v as u8) - sample.colour[2];
        d * d
    });
    let tol_f32 = sample.tolerance as f32;
    let tol_lo = f64::from(tol_f32.next_down());
    let tol_hi = f64::from(tol_f32.next_up());
    let tol_lo2 = tol_lo * tol_lo;
    let tol_hi2 = tol_hi * tol_hi;
    let l_min = (sample.colour[0] - 35.0).floor().clamp(0.0, 255.0) as u8;
    let l_max = (sample.colour[0] + 35.0).ceil().clamp(0.0, 255.0) as u8;
    let a_min = (sample.colour[1] - tol_hi).floor().clamp(0.0, 255.0) as u8;
    let a_max = (sample.colour[1] + tol_hi).ceil().clamp(0.0, 255.0) as u8;
    let b_min = (sample.colour[2] - tol_hi).floor().clamp(0.0, 255.0) as u8;
    let b_max = (sample.colour[2] + tol_hi).ceil().clamp(0.0, 255.0) as u8;
    let l_span = l_max.saturating_sub(l_min);
    let a_span = a_max.saturating_sub(a_min);
    let b_span = b_max.saturating_sub(b_min);
    for dy in 0..h {
        let lab_start = (oy + dy) * lab_cols + ox;
        let dst_start = dy * w;
        for (p, dst) in lab.pixels(lab_start, w)
            .zip(&mut plane[dst_start..dst_start + w])
        {
            if p[1].wrapping_sub(a_min) > a_span
                || p[2].wrapping_sub(b_min) > b_span
                || p[0].wrapping_sub(l_min) > l_span
            {
                continue;
            }
            let l2 = dl2[usize::from(p[0])];
            if l2 > 35. * 35. {
                continue;
            }
            let a2 = da2[usize::from(p[1])];
            if a2 > tol_hi2 {
                continue;
            }
            let chroma2 = a2 + db2[usize::from(p[2])];
            if l2 + chroma2 > 35. * 35. || chroma2 > tol_hi2 {
                continue;
            }
            if chroma2 <= tol_lo2 || f64::from((chroma2 as f32).sqrt()) <= sample.tolerance {
                *dst = 255;
            }
        }
    }
}

fn material_width(head: Rect) -> i32 {
    (round(diameter(head) * 0.14) | 1).max(3)
}

fn substantial_mask(src: &[u8], w: usize, h: usize, width: i32, scratch: &mut Vec<u64>) -> Mask {
    let r = (width as usize) / 2;
    let mut m = Mask::from_pixels(src, w, h);
    if !m.is_empty() {
        m.close_rect(1, scratch);
        m.open_rect(r, scratch);
        m.close_rect(r, scratch);
    }
    m
}

#[cfg(test)]
fn material_plane_roi_bytes(lab: LabView<'_>, roi: Rect, sample: &Material) -> Vec<u8> {
    let mut out = Vec::new();
    material_plane_roi_into(lab, roi, sample, &mut out);
    out
}

#[cfg(test)]
fn close_bytes(src: &[u8], w: usize, h: usize, width: i32, scratch: &mut Vec<u64>) -> Vec<u8> {
    let mut m = Mask::from_pixels(src, w, h);
    m.close_rect((width as usize) / 2, scratch);
    let mut out = vec![0u8; w * h];
    m.write_bytes(&mut out);
    out
}

#[cfg(test)]
fn substantial_bytes(src: &[u8], w: usize, h: usize, width: i32, scratch: &mut Vec<u64>) -> Vec<u8> {
    let m = substantial_mask(src, w, h, width, scratch);
    let mut out = vec![0u8; w * h];
    m.write_bytes(&mut out);
    out
}

fn inside(b: Rect, size: Size) -> bool {
    b.x > 0 && b.y > 0 && b.br().x < size.width && b.br().y < size.height
}

pub(super) fn recover_heads(
    lab: LabView<'_>,
    fragment: &[Point],
    b: Rect,
    gold_only: bool,
    morph_scratch: &mut Vec<u64>,
    region_scratch: &mut RegionScratch,
    mat_scratch: &mut MaterialScratch,
) -> Vec<Contour> {
    let Some(sample) = sample_head(lab, fragment, b, morph_scratch, &mut mat_scratch.fill_scratch)
    else {
        return Vec::new();
    };
    if gold_only && !gold_material(&sample) {
        return Vec::new();
    }
    let pad = (f64::from(b.width.max(b.height)) * 0.4).ceil() as i32;
    let roi = Rect::new(b.x - pad, b.y - pad, b.width + 2 * pad, b.height + 2 * pad)
        & Rect::new(0, 0, lab.cols as i32, lab.rows as i32);
    let (roi_w, roi_h) = (roi.width as usize, roi.height as usize);
    material_plane_roi_into(lab, roi, &sample, &mut mat_scratch.raw_plane);
    let mut mask = Mask::from_pixels_into(
        &mat_scratch.raw_plane,
        roi_w,
        roi_h,
        &mut mat_scratch.mask_bits,
    );
    mask.close_rect(1, morph_scratch);
    if mask.is_empty() {
        mask.recycle(&mut mat_scratch.mask_bits);
        return Vec::new();
    }
    let (sub_x, sub_y, b_w, b_h) = (
        (b.x - roi.x) as usize,
        (b.y - roi.y) as usize,
        b.width as usize,
        b.height as usize,
    );
    let sub_x0 = sub_x as i32;
    let sub_y0 = sub_y as i32;
    let sub_x1 = (sub_x + b_w) as i32;
    let sub_y1 = (sub_y + b_h) as i32;
    let has_interior_candidate = {
        let spans = mask.spans_with(region_scratch);
        spans.stats.iter().skip(1).any(|&[bx, by, bw, bh, _]| {
            inside(Rect::new(bx, by, bw, bh), roi.size())
                && bx < sub_x1
                && bx + bw > sub_x0
                && by < sub_y1
                && by + bh > sub_y0
        })
    };
    if !has_interior_candidate {
        mask.recycle(&mut mat_scratch.mask_bits);
        if !gold_only {
            return Vec::new();
        }
        // Compression can bridge a broken gold head to the neck. Separate
        // the raw material before tracing, retaining all original head checks.
        mask = Mask::from_pixels_into(
            &mat_scratch.raw_plane, roi_w, roi_h, &mut mat_scratch.mask_bits,
        );
        mask.open_rect(material_width(b) as usize / 2, morph_scratch);
    }
    contours::mask_to_padded_i8(&mask, &mut mat_scratch.contour_padded);
    mask.recycle(&mut mat_scratch.mask_bits);
    let core_total = sample.core_count as f64;
    let min_hits = 0.6 * core_total;
    let mut heads = Vec::new();
    let MaterialScratch {
        contour_padded,
        contour_pts,
        fill_scratch,
        fill_buf,
        ..
    } = mat_scratch;
    contours::find_contours_padded_i8(
        contour_padded,
        roi_w,
        roi_h,
        true,
        roi.tl(),
        contour_pts,
        |pts, cb| {
            if pts.is_empty() || !inside(cb - roi.tl(), roi.size()) {
                return;
            }
            let ix = (cb.br().x.min(b.br().x) - cb.x.max(b.x)).max(0) as usize;
            let iy = (cb.br().y.min(b.br().y) - cb.y.max(b.y)).max(0) as usize;
            if ((ix * iy) as f64) < min_hits {
                return;
            }
            contours::fill_poly_into(pts, roi, fill_scratch, fill_buf);
            let mut hits = 0usize;
            for dy in 0..b_h {
                let comp_start = (sub_y + dy) * roi_w + sub_x;
                let core_start = dy * b_w;
                hits += fill_buf[comp_start..comp_start + b_w]
                    .iter()
                    .zip(&sample.core[core_start..core_start + b_w])
                    .filter(|(&a, &b)| a != 0 && b != 0)
                    .count();
            }
            if (hits as f64) >= min_hits {
                heads.push(pts.to_vec());
            }
        },
    );
    heads.reverse();
    heads
}

// Repair each component independently. Padding prevents a close from filling
// a neighbouring seam and moving the apparent foot down the platform.
#[allow(clippy::too_many_arguments)]
fn repaired_contours(
    plane: &Mask,
    w: usize,
    h: usize,
    width: i32,
    origin: Point,
    morph_scratch: &mut Vec<u64>,
    region_scratch: &mut RegionScratch,
    mat_scratch: &mut MaterialScratch,
    accept_bounds: &impl Fn(Rect) -> bool,
) -> Vec<Contour> {
    let regions = plane.spans_with(region_scratch);
    let size = Size::new(w as i32, h as i32);
    let pad = width as usize;
    let radius = (width as usize) / 2;
    let mut out = Vec::new();
    for (i, &[bx, by, bw, bh, area]) in regions.stats.iter().enumerate().skip(1) {
        let b = Rect::new(bx, by, bw, bh);
        if area < 20 || !inside(b, size) || !accept_bounds(b + origin) {
            continue;
        }
        let (bw_u, bh_u) = (bw as usize, bh as usize);
        let (pw, ph) = (bw_u + 2 * pad, bh_u + 2 * pad);
        let mut m = Mask::zeros_into(pw, ph, &mut mat_scratch.mask_bits);
        regions.paint_component_into_mask(i, bx as usize, by as usize, pad, &mut m);
        m.close_rect(radius, morph_scratch);
        m.write_subrect_padded_i8(pad, pad, bw_u, bh_u, &mut mat_scratch.contour_padded);
        m.recycle(&mut mat_scratch.mask_bits);
        let start_len = out.len();
        contours::find_contours_padded_i8(
            &mut mat_scratch.contour_padded,
            bw_u,
            bh_u,
            true,
            b.tl() + origin,
            &mut mat_scratch.contour_pts,
            |pts, _| {
                out.push(pts.to_vec());
            },
        );
        out[start_len..].reverse();
    }
    out
}

#[inline]
fn reflect101(mut i: isize, len: isize) -> usize {
    if len <= 1 {
        return 0;
    }
    while i < 0 || i >= len {
        if i < 0 {
            i = -i;
        } else {
            i = 2 * len - 2 - i;
        }
    }
    i as usize
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn detail_horiz_row_avx2(row: &[u8], dst: &mut [u16]) {
    use std::arch::x86_64::*;
    let w = row.len();
    dst[0] = u16::from(row[0]) * 2 + u16::from(row[1]) * 2;
    let mut x = 1usize;
    while x + 16 < w {
        let l = _mm256_cvtepu8_epi16(_mm_loadu_si128(row.as_ptr().add(x - 1).cast()));
        let c = _mm256_cvtepu8_epi16(_mm_loadu_si128(row.as_ptr().add(x).cast()));
        let r = _mm256_cvtepu8_epi16(_mm_loadu_si128(row.as_ptr().add(x + 1).cast()));
        let sum = _mm256_add_epi16(_mm256_add_epi16(l, r), _mm256_slli_epi16::<1>(c));
        _mm256_storeu_si256(dst.as_mut_ptr().add(x).cast(), sum);
        x += 16;
    }
    while x + 1 < w {
        dst[x] = u16::from(row[x - 1]) + u16::from(row[x]) * 2 + u16::from(row[x + 1]);
        x += 1;
    }
    dst[w - 1] = u16::from(row[w - 2]) * 2 + u16::from(row[w - 1]) * 2;
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn detail_vert_row_avx2(
    r_u: &[u16],
    r_c: &[u16],
    r_d: &[u16],
    s_row: &[u8],
    o_row: &mut [u8],
    max_into: bool,
) {
    use std::arch::x86_64::*;
    let w = o_row.len();
    let eight = _mm256_set1_epi16(8);
    let mut x = 0usize;
    while x + 16 <= w {
        let u = _mm256_loadu_si256(r_u.as_ptr().add(x).cast());
        let c = _mm256_loadu_si256(r_c.as_ptr().add(x).cast());
        let d = _mm256_loadu_si256(r_d.as_ptr().add(x).cast());
        let sum = _mm256_add_epi16(
            _mm256_add_epi16(_mm256_add_epi16(u, d), _mm256_slli_epi16::<1>(c)),
            eight,
        );
        let blur16 = _mm256_srli_epi16::<4>(sum);
        let blur8 = _mm_packus_epi16(
            _mm256_castsi256_si128(blur16),
            _mm256_extracti128_si256::<1>(blur16),
        );
        let s8 = _mm_loadu_si128(s_row.as_ptr().add(x).cast());
        let diff = _mm_or_si128(_mm_subs_epu8(s8, blur8), _mm_subs_epu8(blur8, s8));
        if max_into {
            let prev = _mm_loadu_si128(o_row.as_ptr().add(x).cast());
            _mm_storeu_si128(o_row.as_mut_ptr().add(x).cast(), _mm_max_epu8(prev, diff));
        } else {
            _mm_storeu_si128(o_row.as_mut_ptr().add(x).cast(), diff);
        }
        x += 16;
    }
    if max_into {
        while x < w {
            let blur = ((r_u[x] + r_c[x] * 2 + r_d[x] + 8) >> 4) as u8;
            o_row[x] = o_row[x].max(s_row[x].abs_diff(blur));
            x += 1;
        }
    } else {
        while x < w {
            let blur = ((r_u[x] + r_c[x] * 2 + r_d[x] + 8) >> 4) as u8;
            o_row[x] = s_row[x].abs_diff(blur);
            x += 1;
        }
    }
}

/// Bit-exact 3x3 GaussianBlur(sigma=0, BORDER_REFLECT_101 | BORDER_ISOLATED) + absdiff
/// for a 1-channel u8 ROI. When `max_into` is true, takes elementwise max with existing `out`.
fn detail_1ch_roi_into(
    src: &[u8],
    src_stride: usize,
    roi: Rect,
    ring: &mut [Vec<u16>; 3],
    out: &mut Vec<u8>,
    max_into: bool,
) {
    let (w, h) = (roi.width as usize, roi.height as usize);
    let (ox, oy) = (roi.x as usize, roi.y as usize);
    if !max_into {
        out.resize(w * h, 0);
    } else {
        debug_assert_eq!(out.len(), w * h);
    }
    if w == 0 || h == 0 {
        return;
    }
    for r in ring.iter_mut() {
        r.resize(w, 0);
    }
    #[cfg(target_arch = "x86_64")]
    let avx2 = is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let avx2 = false;
    let horiz_row = |dy: usize, dst: &mut [u16]| {
        let row = &src[(oy + dy) * src_stride + ox..][..w];
        if w == 1 {
            dst[0] = u16::from(row[0]) * 4;
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if avx2 && w >= 18 {
            // SAFETY: AVX2 support verified and `row.len() == dst.len() == w >= 18`.
            unsafe { detail_horiz_row_avx2(row, dst) };
            return;
        }
        dst[0] = u16::from(row[0]) * 2 + u16::from(row[1]) * 2;
        for x in 1..w - 1 {
            dst[x] = u16::from(row[x - 1]) + u16::from(row[x]) * 2 + u16::from(row[x + 1]);
        }
        dst[w - 1] = u16::from(row[w - 2]) * 2 + u16::from(row[w - 1]) * 2;
    };
    horiz_row(0, &mut ring[0]);
    if h > 1 {
        horiz_row(1, &mut ring[1]);
    }
    for dy in 0..h {
        if dy + 1 < h && dy + 1 >= 2 {
            horiz_row(dy + 1, &mut ring[(dy + 1) % 3]);
        }
        let y_u = if h == 1 {
            0
        } else if dy == 0 {
            1
        } else {
            dy - 1
        };
        let y_d = if h == 1 {
            0
        } else if dy + 1 == h {
            h - 2
        } else {
            dy + 1
        };
        let r_u = ring[y_u % 3].as_slice();
        let r_c = ring[dy % 3].as_slice();
        let r_d = ring[y_d % 3].as_slice();
        let s_row = &src[(oy + dy) * src_stride + ox..][..w];
        let o_row = &mut out[dy * w..][..w];
        #[cfg(target_arch = "x86_64")]
        if avx2 && w >= 16 {
            // SAFETY: AVX2 support verified and all slices have length `w`.
            unsafe { detail_vert_row_avx2(r_u, r_c, r_d, s_row, o_row, max_into) };
            continue;
        }
        if max_into {
            for x in 0..w {
                let blur = ((r_u[x] + r_c[x] * 2 + r_d[x] + 8) >> 4) as u8;
                o_row[x] = o_row[x].max(s_row[x].abs_diff(blur));
            }
        } else {
            for x in 0..w {
                let blur = ((r_u[x] + r_c[x] * 2 + r_d[x] + 8) >> 4) as u8;
                o_row[x] = s_row[x].abs_diff(blur);
            }
        }
    }
}

#[cfg(test)]
fn detail_1ch_roi(src: &[u8], src_stride: usize, roi: Rect) -> Vec<u8> {
    let mut ring = Default::default();
    let mut out = Vec::new();
    detail_1ch_roi_into(src, src_stride, roi, &mut ring, &mut out, false);
    out
}

#[cfg(test)]
fn detail_3ch_planar_roi(
    lab_l: &[u8],
    lab_a: &[u8],
    lab_b: &[u8],
    src_stride: usize,
    roi: Rect,
) -> Vec<u8> {
    let mut ring = Default::default();
    let mut out = Vec::new();
    detail_1ch_roi_into(lab_l, src_stride, roi, &mut ring, &mut out, false);
    detail_1ch_roi_into(lab_a, src_stride, roi, &mut ring, &mut out, true);
    detail_1ch_roi_into(lab_b, src_stride, roi, &mut ring, &mut out, true);
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_u16_row_avx2(acc: &mut [u16], src: &[u16]) {
    use std::arch::x86_64::*;
    let w = acc.len();
    let mut x = 0usize;
    while x + 16 <= w {
        let a = _mm256_loadu_si256(acc.as_ptr().add(x).cast());
        let b = _mm256_loadu_si256(src.as_ptr().add(x).cast());
        _mm256_storeu_si256(acc.as_mut_ptr().add(x).cast(), _mm256_add_epi16(a, b));
        x += 16;
    }
    while x < w {
        acc[x] += src[x];
        x += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn density_pack_and_step_u16_avx2(
    mat_row: &[u8],
    col_sum: &mut [u16],
    row_words: &mut [u64],
    min_sum: u16,
    next_rows: Option<(&[u16], &[u16])>,
) {
    use std::arch::x86_64::*;
    let w = mat_row.len();
    let v_thresh_m1 = _mm256_set1_epi16((min_sum - 1) as i16);
    let zero128 = _mm_setzero_si128();
    let mut x = 0usize;
    if let Some((row_out, row_in)) = next_rows {
        while x + 16 <= w {
            let vsum = _mm256_loadu_si256(col_sum.as_ptr().add(x).cast());
            let ge16 = _mm256_cmpgt_epi16(vsum, v_thresh_m1);
            let ge8 = _mm_packs_epi16(
                _mm256_castsi256_si128(ge16),
                _mm256_extracti128_si256::<1>(ge16),
            );
            let vm = _mm_loadu_si128(mat_row.as_ptr().add(x).cast());
            let kept = _mm_andnot_si128(_mm_cmpeq_epi8(vm, zero128), ge8);
            let bits16 = _mm_movemask_epi8(kept) as u16;
            if bits16 != 0 {
                row_words[x / 64] |= u64::from(bits16) << (x % 64);
            }
            let vout = _mm256_loadu_si256(row_out.as_ptr().add(x).cast());
            let vin = _mm256_loadu_si256(row_in.as_ptr().add(x).cast());
            let updated = _mm256_sub_epi16(_mm256_add_epi16(vsum, vin), vout);
            _mm256_storeu_si256(col_sum.as_mut_ptr().add(x).cast(), updated);
            x += 16;
        }
        while x < w {
            if mat_row[x] != 0 && col_sum[x] >= min_sum {
                row_words[x / 64] |= 1u64 << (x % 64);
            }
            col_sum[x] = col_sum[x] + row_in[x] - row_out[x];
            x += 1;
        }
    } else {
        while x + 16 <= w {
            let vsum = _mm256_loadu_si256(col_sum.as_ptr().add(x).cast());
            let ge16 = _mm256_cmpgt_epi16(vsum, v_thresh_m1);
            let ge8 = _mm_packs_epi16(
                _mm256_castsi256_si128(ge16),
                _mm256_extracti128_si256::<1>(ge16),
            );
            let vm = _mm_loadu_si128(mat_row.as_ptr().add(x).cast());
            let kept = _mm_andnot_si128(_mm_cmpeq_epi8(vm, zero128), ge8);
            let bits16 = _mm_movemask_epi8(kept) as u16;
            if bits16 != 0 {
                row_words[x / 64] |= u64::from(bits16) << (x % 64);
            }
            x += 16;
        }
        while x < w {
            if mat_row[x] != 0 && col_sum[x] >= min_sum {
                row_words[x / 64] |= 1u64 << (x % 64);
            }
            x += 1;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn density_region_mask(
    material: &[u8],
    flecks: &[u8],
    w: usize,
    h: usize,
    coverage: f64,
    width: i32,
    morph_scratch: &mut Vec<u64>,
    mat_scratch: &mut MaterialScratch,
) -> Mask {
    let r = (width as isize) / 2;
    let ru = r as usize;
    let wi = w as isize;
    let hi = h as isize;
    let ww = (width as u32) * (width as u32);
    let scale = 1.0f32 / ww as f32;
    let threshold = (coverage * 0.6).clamp(0.25, 0.5) as f32;
    // Exact integer threshold matching `(sum as f32) * scale >= threshold` for all `sum in 0..=ww`.
    let mut min_sum = (threshold * ww as f32).floor().max(0.0) as u32;
    while min_sum > 0 && ((min_sum - 1) as f32) * scale >= threshold {
        min_sum -= 1;
    }
    while min_sum <= ww && (min_sum as f32) * scale < threshold {
        min_sum += 1;
    }
    if min_sum > ww || w == 0 || h == 0 {
        return Mask::zeros(w, h);
    }
    if width <= 181 && min_sum > 0 {
        let min_sum_u16 = min_sum as u16;
        mat_scratch.horiz_u16.resize(w * h, 0);
        for y in 0..h {
            let row = &flecks[y * w..][..w];
            let dst = &mut mat_scratch.horiz_u16[y * w..][..w];
            if w > 2 * ru + 1 {
                for (x, slot) in dst.iter_mut().enumerate().take(ru + 1) {
                    let xi = x as isize;
                    let mut sum = 0u16;
                    for dx in -r..=r {
                        sum += u16::from(row[reflect101(xi + dx, wi)] != 0);
                    }
                    *slot = sum;
                }
                let mut sum = dst[ru];
                for x in (ru + 1)..(w - ru) {
                    sum = sum + u16::from(row[x + ru] != 0) - u16::from(row[x - ru - 1] != 0);
                    dst[x] = sum;
                }
                for (x, slot) in dst.iter_mut().enumerate().skip(w - ru) {
                    let xi = x as isize;
                    let mut sum = 0u16;
                    for dx in -r..=r {
                        sum += u16::from(row[reflect101(xi + dx, wi)] != 0);
                    }
                    *slot = sum;
                }
            } else {
                for (x, slot) in dst.iter_mut().enumerate() {
                    let xi = x as isize;
                    let mut sum = 0u16;
                    for dx in -r..=r {
                        sum += u16::from(row[reflect101(xi + dx, wi)] != 0);
                    }
                    *slot = sum;
                }
            }
        }
        #[cfg(target_arch = "x86_64")]
        let avx2 = is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let avx2 = false;
        mat_scratch.col_sum_u16.resize(w, 0);
        mat_scratch.col_sum_u16.fill(0);
        for dy in -r..=r {
            let row = &mat_scratch.horiz_u16[reflect101(dy, hi) * w..][..w];
            #[cfg(target_arch = "x86_64")]
            if avx2 && w >= 16 {
                // SAFETY: AVX2 support verified and slices have length `w`.
                unsafe { add_u16_row_avx2(&mut mat_scratch.col_sum_u16, row) };
                continue;
            }
            for (acc, &v) in mat_scratch.col_sum_u16.iter_mut().zip(row) {
                *acc += v;
            }
        }
        let mut mask = Mask::zeros(w, h);
        for y in 0..h {
            let mat_row = &material[y * w..][..w];
            let row_words = mask.row_words_mut(y);
            let next_rows = if y + 1 < h {
                let yi = y as isize;
                let row_out = &mat_scratch.horiz_u16[reflect101(yi - r, hi) * w..][..w];
                let row_in = &mat_scratch.horiz_u16[reflect101(yi + r + 1, hi) * w..][..w];
                Some((row_out, row_in))
            } else {
                None
            };
            #[cfg(target_arch = "x86_64")]
            if avx2 && w >= 16 {
                // SAFETY: AVX2 support verified, slices have length `w`, `min_sum_u16 >= 1`,
                // and `width <= 181` guarantees `col_sum <= 32761 < i16::MAX`.
                unsafe {
                    density_pack_and_step_u16_avx2(
                        mat_row,
                        &mut mat_scratch.col_sum_u16,
                        row_words,
                        min_sum_u16,
                        next_rows,
                    );
                }
                continue;
            }
            for (x, (&m, &sum)) in mat_row
                .iter()
                .zip(mat_scratch.col_sum_u16.iter())
                .enumerate()
            {
                if m != 0 && sum >= min_sum_u16 {
                    row_words[x / 64] |= 1u64 << (x % 64);
                }
            }
            if let Some((row_out, row_in)) = next_rows {
                for ((acc, &vo), &vi) in mat_scratch
                    .col_sum_u16
                    .iter_mut()
                    .zip(row_out)
                    .zip(row_in)
                {
                    *acc = *acc + vi - vo;
                }
            }
        }
        if !mask.is_empty() {
            mask.close_rect(1, morph_scratch);
            mask.open_rect(ru, morph_scratch);
            mask.close_rect(ru, morph_scratch);
        }
        return mask;
    }

    // Large-kernel fallback (`width > 181`).
    mat_scratch.horiz_u32.resize(w * h, 0);
    for y in 0..h {
        let row = &flecks[y * w..][..w];
        let dst = &mut mat_scratch.horiz_u32[y * w..][..w];
        for (x, slot) in dst.iter_mut().enumerate() {
            let xi = x as isize;
            let mut sum = 0u32;
            for dx in -r..=r {
                sum += u32::from(row[reflect101(xi + dx, wi)] != 0);
            }
            *slot = sum;
        }
    }
    mat_scratch.col_sum_u32.resize(w, 0);
    mat_scratch.col_sum_u32.fill(0);
    for dy in -r..=r {
        let row = &mat_scratch.horiz_u32[reflect101(dy, hi) * w..][..w];
        for (acc, &v) in mat_scratch.col_sum_u32.iter_mut().zip(row) {
            *acc += v;
        }
    }
    let mut mask = Mask::zeros(w, h);
    for y in 0..h {
        let mat_row = &material[y * w..][..w];
        let row_words = mask.row_words_mut(y);
        for (x, (&m, &sum)) in mat_row
            .iter()
            .zip(mat_scratch.col_sum_u32.iter())
            .enumerate()
        {
            if m != 0 && sum >= min_sum {
                row_words[x / 64] |= 1u64 << (x % 64);
            }
        }
        if y + 1 < h {
            let yi = y as isize;
            let row_out = &mat_scratch.horiz_u32[reflect101(yi - r, hi) * w..][..w];
            let row_in = &mat_scratch.horiz_u32[reflect101(yi + r + 1, hi) * w..][..w];
            for ((acc, &vo), &vi) in mat_scratch
                .col_sum_u32
                .iter_mut()
                .zip(row_out)
                .zip(row_in)
            {
                *acc = *acc + vi - vo;
            }
        }
    }
    if !mask.is_empty() {
        mask.close_rect(1, morph_scratch);
        mask.open_rect(ru, morph_scratch);
        mask.close_rect(ru, morph_scratch);
    }
    mask
}

#[cfg(test)]
fn density_region_bytes(
    material: &[u8],
    flecks: &[u8],
    w: usize,
    h: usize,
    coverage: f64,
    width: i32,
    morph_scratch: &mut Vec<u64>,
) -> Vec<u8> {
    let mut ms = MaterialScratch::default();
    let m = density_region_mask(
        material,
        flecks,
        w,
        h,
        coverage,
        width,
        morph_scratch,
        &mut ms,
    );
    let mut out = vec![0u8; w * h];
    m.write_bytes(&mut out);
    out
}

#[allow(clippy::too_many_arguments)]
fn texture_planes(
    lab: LabView<'_>,
    head: Rect,
    roi: Rect,
    sample: &Material,
    mat: &[u8],
    width: i32,
    morph_scratch: &mut Vec<u64>,
    mat_scratch: &mut MaterialScratch,
    planes: &mut Vec<Mask>,
) {
    let (rw, rh) = (roi.width as usize, roi.height as usize);
    let lab_cols = lab.cols;
    let [lab_l, lab_a, lab_b] = lab.planes;
    detail_1ch_roi_into(
        lab_l,
        lab_cols,
        head,
        &mut mat_scratch.detail_ring,
        &mut mat_scratch.head_detail,
        false,
    );
    let mut bins = [0; 256];
    for (&v, &selected) in mat_scratch.head_detail.iter().zip(&sample.core) {
        if selected != 0 {
            bins[usize::from(v)] += 1;
        }
    }
    let core_size = sample.core_count as f64;
    let coverage = |detail: &[u8], threshold: u8| -> f64 {
        let hits = detail
            .iter()
            .zip(&sample.core)
            .filter(|(&d, &c)| c != 0 && d >= threshold)
            .count();
        hits as f64 / core_size
    };
    let grain = median_bin(&bins, sample.core_count as i32);
    let mut computed_roi_l = false;
    if grain >= 1. {
        let threshold_f = (grain * 0.5).clamp(2., 4.);
        let threshold_u8 = threshold_f.ceil() as u8;
        let cov = coverage(&mat_scratch.head_detail, threshold_u8);
        detail_1ch_roi_into(
            lab_l,
            lab_cols,
            roi,
            &mut mat_scratch.detail_ring,
            &mut mat_scratch.body_detail,
            false,
        );
        computed_roi_l = true;
        mat_scratch.flecks.resize(rw * rh, 0);
        mat_scratch.masked.resize(rw * rh, 0);
        for ((&d, &m), (fl, mk)) in mat_scratch
            .body_detail
            .iter()
            .zip(mat)
            .zip(
                mat_scratch
                    .flecks
                    .iter_mut()
                    .zip(mat_scratch.masked.iter_mut()),
            )
        {
            if d >= threshold_u8 {
                *fl = 255;
                *mk = if m != 0 { 255 } else { 0 };
            } else {
                *fl = 0;
                *mk = 0;
            }
        }
        planes.push(substantial_mask(
            &mat_scratch.masked,
            rw,
            rh,
            width,
            morph_scratch,
        ));
        let flecks = std::mem::take(&mut mat_scratch.flecks);
        let density_mask = density_region_mask(
            mat,
            &flecks,
            rw,
            rh,
            cov,
            width,
            morph_scratch,
            mat_scratch,
        );
        mat_scratch.flecks = flecks;
        planes.push(density_mask);
    }
    // `head_detail` already contains L-channel detail; accumulate a and b via elementwise max.
    detail_1ch_roi_into(
        lab_a,
        lab_cols,
        head,
        &mut mat_scratch.detail_ring,
        &mut mat_scratch.head_detail,
        true,
    );
    detail_1ch_roi_into(
        lab_b,
        lab_cols,
        head,
        &mut mat_scratch.detail_ring,
        &mut mat_scratch.head_detail,
        true,
    );
    let fine = coverage(&mat_scratch.head_detail, 1);
    if fine >= 0.6 {
        if !computed_roi_l {
            detail_1ch_roi_into(
                lab_l,
                lab_cols,
                roi,
                &mut mat_scratch.detail_ring,
                &mut mat_scratch.body_detail,
                false,
            );
        }
        detail_1ch_roi_into(
            lab_a,
            lab_cols,
            roi,
            &mut mat_scratch.detail_ring,
            &mut mat_scratch.body_detail,
            true,
        );
        detail_1ch_roi_into(
            lab_b,
            lab_cols,
            roi,
            &mut mat_scratch.detail_ring,
            &mut mat_scratch.body_detail,
            true,
        );
        mat_scratch.flecks.resize(rw * rh, 0);
        for (&d, fl) in mat_scratch
            .body_detail
            .iter()
            .zip(mat_scratch.flecks.iter_mut())
        {
            *fl = 255 * u8::from(d >= 1);
        }
        let flecks = std::mem::take(&mut mat_scratch.flecks);
        let density_mask = density_region_mask(
            mat,
            &flecks,
            rw,
            rh,
            fine,
            width,
            morph_scratch,
            mat_scratch,
        );
        mat_scratch.flecks = flecks;
        planes.push(density_mask);
    }
}

// Interpolation can join the body to a flat platform. Repeated colours at the
// corridor's left and right edges describe that backdrop, even for new skins.
fn remove_backdrop(
    lab: LabView<'_>,
    roi: Rect,
    material: &[u8],
    width: i32,
    mat_scratch: &mut MaterialScratch,
) {
    let (w, h) = (roi.width as usize, roi.height as usize);
    let (lab_cols, ox, oy) = (lab.cols, roi.x as usize, roi.y as usize);
    mat_scratch.border_colors.clear();
    mat_scratch.border_colors.reserve(h * 4);
    for dy in 0..h {
        let start = (oy + dy) * lab_cols + ox;
        for x in [0, 1, w - 2, w - 1] {
            let p = lab.pixel(start + x);
            mat_scratch
                .border_colors
                .push(u32::from_le_bytes([p[0], p[1], p[2], 0]));
        }
    }
    mat_scratch.border_colors.sort_unstable();
    mat_scratch.bg_colors.clear();
    let len = mat_scratch.border_colors.len();
    let mut idx = 0;
    while idx < len {
        let c = mat_scratch.border_colors[idx];
        let mut end = idx + 1;
        while end < len && mat_scratch.border_colors[end] == c {
            end += 1;
        }
        if (end - idx) as i32 >= width {
            let [l, a, b, _] = c.to_le_bytes();
            mat_scratch.bg_colors.push([l, a, b]);
        }
        idx = end;
    }
    mat_scratch.remaining.clear();
    mat_scratch.remaining.extend_from_slice(material);
    if !mat_scratch.bg_colors.is_empty() {
        let bg_colors = mat_scratch.bg_colors.as_slice();
        for dy in 0..h {
            let lab_row = lab.pixels((oy + dy) * lab_cols + ox, w);
            let rem_row = &mut mat_scratch.remaining[dy * w..][..w];
            for (p, dst) in lab_row.zip(rem_row) {
                if *dst != 0 && bg_colors.iter().any(|bg| same_lab(&p, bg)) {
                    *dst = 0;
                }
            }
        }
    }
}

#[cfg(test)]
fn without_backdrop_roi(
    lab: LabView<'_>,
    roi: Rect,
    material: &[u8],
    width: i32,
    morph_scratch: &mut Vec<u64>,
) -> Vec<u8> {
    let mut ms = MaterialScratch::default();
    remove_backdrop(lab, roi, material, width, &mut ms);
    let m = substantial_mask(
        &ms.remaining,
        roi.width as usize,
        roi.height as usize,
        width,
        morph_scratch,
    );
    let mut out = vec![0u8; (roi.width * roi.height) as usize];
    m.write_bytes(&mut out);
    out
}

#[allow(clippy::too_many_arguments)]
pub(super) fn visit_bodies(
    lab: LabView<'_>,
    head: Rect,
    sample: &Material,
    cached_mat: &mut Option<CachedMaterial>,
    backdrop: bool,
    shade: bool,
    mut original_found: bool,
    sel_height: i32,
    sel_min_foot: f64,
    origin_y: i32,
    morph_scratch: &mut Vec<u64>,
    region_scratch: &mut RegionScratch,
    mat_scratch: &mut MaterialScratch,
    hull_scratch: &mut HullScratch,
    accept_bounds: impl Fn(Rect) -> bool,
    mut measure: impl FnMut(&Shape, &mut Vec<u64>) -> bool,
) {
    let d = diameter(head);
    let cx = center_x(head);
    let left = ((cx - d * 0.85).floor() as i32 - 2).max(0);
    let right = ((cx + d * 0.85).ceil() as i32 + 2).min(lab.cols as i32);
    let top = head.br().y;
    let bottom = ((f64::from(top) + d * 4.15).ceil() as i32 + 2).min(lab.rows as i32);
    if top >= bottom || left >= right {
        return;
    }
    let roi = Rect::new(left, top, right - left, bottom - top);
    let (rw, rh) = (roi.width as usize, roi.height as usize);
    let cap = (round(f64::from(lab.cols as i32) * 7. / 553.) | 1).max(3);
    let repair = (round(d * 0.20) | 1).clamp(3, cap);
    let width = material_width(head);
    let mut planes = Vec::new();
    let mut material_count = 0;
    let mut shaded_body = None;
    let mut lit = None;
    if backdrop {
        let Some(cache) = cached_mat.as_ref() else {
            return;
        };
        if !cache.can_have_substantial {
            return;
        }
        let mat = cache.mat.as_slice();
        let edge_has_fg = (0..rh).any(|dy| {
            let row = &mat[dy * rw..][..rw];
            row[0] != 0 || row[1] != 0 || row[rw - 2] != 0 || row[rw - 1] != 0
        });
        if !edge_has_fg {
            return;
        }
        remove_backdrop(lab, roi, mat, width, mat_scratch);
        planes.push(substantial_mask(
            &mat_scratch.remaining,
            rw,
            rh,
            width,
            morph_scratch,
        ));
    } else {
        let mut mat = Vec::new();
        material_plane_roi_into(lab, roi, sample, &mut mat);
        // The final gold pass resamples the same head in shadow.
        lit = cached_mat.replace(CachedMaterial {
            mat,
            can_have_substantial: false,
        });
        let cache = cached_mat.as_mut().unwrap();
        let mat = cache.mat.as_slice();
        let base_mask = Mask::from_pixels(mat, rw, rh);
        if base_mask.is_empty() {
            return;
        }
        let mut m3 = base_mask.clone();
        m3.close_rect(1, morph_scratch);
        // Every texture and backdrop plane has the form `substantial(X)` with `X ⊆ mat`,
        // so by morphological monotonicity every component of any texture/backdrop plane is
        // contained in a component of `sub = substantial(mat, width)`.
        let r_sub = (width as usize) / 2;
        let mut sub = m3.clone();
        sub.open_rect(r_sub, morph_scratch);
        sub.close_rect(r_sub, morph_scratch);
        let min_foot_y = f64::from(sel_height) * sel_min_foot;
        let can_have_substantial = !sub.is_empty() && {
            let spans = sub.spans_with(region_scratch);
            spans.stats.iter().skip(1).any(|&[bx, by, bw, bh, _]| {
                f64::from(bw) / d >= 0.55
                    && f64::from(bh) / d >= 1.15
                    && f64::from(by) <= d * 0.35
                    && f64::from(by + bh + roi.y + origin_y) >= min_foot_y
                    && f64::from(bx + roi.x) <= cx
                    && f64::from(bx + bw + roi.x) >= cx
            })
        };
        cache.can_have_substantial = can_have_substantial;
        planes.push(m3);
        if repair > 3 {
            let mut mr = base_mask;
            mr.close_rect((repair as usize) / 2, morph_scratch);
            planes.push(mr);
        }
        material_count = planes.len();
        if can_have_substantial {
            shaded_body = shade.then_some(sub);
            texture_planes(
                lab,
                head,
                roi,
                sample,
                mat,
                width,
                morph_scratch,
                mat_scratch,
                &mut planes,
            );
        }
    }
    let mut visit = |pts: &[Point], b: Rect, ms: &mut Vec<u64>, hs: &mut HullScratch| -> bool {
        if pts.is_empty() {
            return false;
        }
        if inside(b - roi.tl(), roi.size()) && accept_bounds(b) {
            let area = hull_area_with(pts, hs);
            if area >= 20. {
                let solidity = contour_area_pts(pts) / area;
                return measure(
                    &Shape {
                        bounds: b,
                        contour: pts.to_vec(),
                        solidity,
                    },
                    ms,
                );
            }
        }
        false
    };
    for (idx, plane) in planes.iter().enumerate() {
        if plane.is_empty() || planes[..idx].iter().any(|prev| prev == plane) {
            continue;
        }
        let has_candidate = {
            let spans = plane.spans_with(region_scratch);
            spans.stats.iter().skip(1).any(|&[bx, by, bw, bh, _]| {
                let b = Rect::new(bx, by, bw, bh);
                inside(b, roi.size()) && accept_bounds(b + roi.tl())
            })
        };
        if !has_candidate {
            continue;
        }
        contours::mask_to_padded_i8(plane, &mut mat_scratch.contour_padded);
        let mut accepted: Vec<(Contour, Rect)> = Vec::new();
        contours::find_contours_padded_i8(
            &mut mat_scratch.contour_padded,
            rw,
            rh,
            true,
            roi.tl(),
            &mut mat_scratch.contour_pts,
            |pts, b| {
                if !pts.is_empty() && inside(b - roi.tl(), roi.size()) && accept_bounds(b) {
                    accepted.push((pts.to_vec(), b));
                }
            },
        );
        for (pts, b) in accepted.into_iter().rev() {
            original_found |= visit(&pts, b, morph_scratch, hull_scratch);
        }
    }
    // An accepted original rules out all repairs for this head. Still visit
    // every original above so competing silhouettes keep their usual order.
    if repair > 3 && !original_found {
        // A flat gold flank can lack texture. Repair its existing material
        // component in isolation so the platform edge cannot join it.
        planes.extend(shaded_body);
        if (backdrop || lit.is_some()) && gold_material(sample) {
            if let Some(mut lit) = lit {
                // Keep the highlight while recovering the shaded flank.
                for (pixel, &dark) in lit.mat.iter_mut().zip(&cached_mat.as_ref().unwrap().mat) {
                    *pixel |= dark;
                }
                remove_backdrop(lab, roi, &lit.mat, width, mat_scratch);
            }
            // Compression can vary a tape colour from row to row. Remove its
            // local border samples before opening the isolated gold core.
            for (dy, row) in mat_scratch.remaining.chunks_exact_mut(rw).enumerate() {
                let start = (roi.y as usize + dy) * lab.cols + roi.x as usize;
                let edges = [0, 1, rw - 2, rw - 1].map(|x| lab.pixel(start + x));
                for (dst, p) in row.iter_mut().zip(lab.pixels(start, rw)) {
                    if *dst != 0 && edges.iter().any(|edge| same_lab(&p, edge)) {
                        *dst = 0;
                    }
                }
            }
            let mut core = Mask::from_pixels(&mat_scratch.remaining, rw, rh);
            core.open_rect(width as usize / 2, morph_scratch);
            planes.push(core);
        }
        for (rel_idx, plane) in planes[material_count..].iter().enumerate() {
            if plane.is_empty()
                || planes[material_count..material_count + rel_idx]
                    .iter()
                    .any(|prev| prev == plane)
            {
                continue;
            }
            for c in repaired_contours(
                plane,
                rw,
                rh,
                repair,
                roi.tl(),
                morph_scratch,
                region_scratch,
                mat_scratch,
                &accept_bounds,
            ) {
                if !c.is_empty() {
                    let b = bounds_of(&c);
                    visit(&c, b, morph_scratch, hull_scratch);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use opencv::{
        core::{self, Scalar, ToInputArray},
        prelude::*,
    };
    use std::collections::BTreeMap;

    fn reference_morph(src: &impl ToInputArray, op: i32, width: i32) -> CvResult<Mat> {
        let mut out = Mat::default();
        let kernel =
            imgproc::get_structuring_element_def(imgproc::MORPH_RECT, Size::new(width, width))?;
        imgproc::morphology_ex_def(src, &mut out, op, &kernel)?;
        Ok(out)
    }

    fn reference_substantial(region: &impl ToInputArray, width: i32) -> CvResult<Mat> {
        reference_morph(
            &reference_morph(
                &reference_morph(region, imgproc::MORPH_CLOSE, 3)?,
                imgproc::MORPH_OPEN,
                width,
            )?,
            imgproc::MORPH_CLOSE,
            width,
        )
    }

    fn reference_detail(src: &(impl MatTraitConst + ToInputArray)) -> CvResult<Mat> {
        let (mut blurred, mut diff) = (Mat::default(), Mat::default());
        imgproc::gaussian_blur(
            src,
            &mut blurred,
            Size::new(3, 3),
            0.,
            0.,
            core::BORDER_DEFAULT | core::BORDER_ISOLATED,
            core::AlgorithmHint::ALGO_HINT_DEFAULT,
        )?;
        core::absdiff(src, &blurred, &mut diff)?;
        if src.channels() == 1 {
            return Ok(diff);
        }
        let mut out = Mat::zeros(diff.rows(), diff.cols(), core::CV_8U)?.to_mat()?;
        for (dst, p) in out
            .data_bytes_mut()?
            .iter_mut()
            .zip(diff.data_typed::<Vec3b>()?)
        {
            *dst = p[0].max(p[1]).max(p[2]);
        }
        Ok(out)
    }

    fn reference_density_region(
        material: &impl ToInputArray,
        flecks: &impl MatTraitConst,
        coverage: f64,
        width: i32,
    ) -> CvResult<Mat> {
        let (mut binary, mut density, mut dense, mut and_out) =
            (Mat::default(), Mat::default(), Mat::default(), Mat::default());
        flecks.convert_to(&mut binary, core::CV_32F, 1. / 255., 0.)?;
        imgproc::blur_def(&binary, &mut density, Size::new(width, width))?;
        core::compare(
            &density,
            &Scalar::all((coverage * 0.6).clamp(0.25, 0.5)),
            &mut dense,
            core::CMP_GE,
        )?;
        core::bitwise_and_def(material, &dense, &mut and_out)?;
        reference_substantial(&and_out, width)
    }

    fn lab_view<'a>(mat: &Mat, planes: &'a mut [Vec<u8>; 3]) -> CvResult<LabView<'a>> {
        let pixels = mat.data_bytes()?.as_chunks::<3>().0;
        *planes = [0, 1, 2].map(|i| pixels.iter().map(|p| p[i]).collect());
        Ok(LabView {
            planes,
            cols: mat.cols() as usize,
            rows: mat.rows() as usize,
        })
    }

    fn reference_without_backdrop(patch: &Mat, material: &Mat, width: i32) -> CvResult<Mat> {
        let mut counts = BTreeMap::new();
        for row in patch
            .data_typed::<Vec3b>()?
            .chunks_exact(patch.cols() as usize)
        {
            for x in [0, 1, row.len() - 2, row.len() - 1] {
                *counts.entry(row[x].0).or_insert(0) += 1;
            }
        }
        let mut remaining = material.try_clone()?;
        for ([l, a, b], count) in counts {
            if count < width {
                continue;
            }
            let bound = |delta: f64| {
                Scalar::new(
                    f64::from(l) + delta,
                    f64::from(a) + delta,
                    f64::from(b) + delta,
                    0.,
                )
            };
            let mut same = Mat::default();
            core::in_range(patch, &bound(-2.), &bound(2.), &mut same)?;
            remaining.set_to(&Scalar::all(0.), &same)?;
        }
        reference_substantial(&remaining, width)
    }

    #[test]
    fn without_backdrop_roi_matches_opencv_in_range_at_byte_boundaries() -> CvResult<()> {
        let (full_w, full_h) = (28i32, 20i32);
        let roi = Rect::new(4, 3, 20, 14);
        let mut lab = Mat::zeros(full_h, full_w, core::CV_8UC3)?.to_mat()?;
        let lab_pixels = lab.data_typed_mut::<Vec3b>()?;
        for y in 0..full_h as usize {
            for x in 0..full_w as usize {
                lab_pixels[y * full_w as usize + x] = Vec3b::from([120, 128, 128]);
            }
        }
        for dy in 0..roi.height as usize {
            let y = roi.y as usize + dy;
            let row = &mut lab_pixels[y * full_w as usize..];
            let edge_color = if dy < 5 {
                [0, 255, 128]
            } else if dy < 10 {
                [255, 0, 128]
            } else {
                [120, 128, 128]
            };
            for &dx in &[0usize, 1, roi.width as usize - 2, roi.width as usize - 1] {
                row[roi.x as usize + dx] = Vec3b::from(edge_color);
            }
            if dy < 10 {
                row[roi.x as usize + 6] = Vec3b::from([2, 253, 130]);
                row[roi.x as usize + 7] = Vec3b::from([3, 253, 130]);
                row[roi.x as usize + 8] = Vec3b::from([253, 2, 126]);
                row[roi.x as usize + 9] = Vec3b::from([252, 2, 126]);
                row[roi.x as usize + 10] = Vec3b::from([60, 60, 60]);
            }
        }
        let mut material = Mat::zeros(roi.height, roi.width, core::CV_8U)?.to_mat()?;
        material.data_bytes_mut()?.fill(255);
        let patch = lab.roi(roi)?.try_clone()?;
        let expected = reference_without_backdrop(&patch, &material, 3)?;
        let mut ms = Vec::new();
        let actual = without_backdrop_roi(
            lab_view(&lab, &mut Default::default())?,
            roi,
            material.data_bytes()?,
            3,
            &mut ms,
        );
        assert_eq!(actual.as_slice(), expected.data_bytes()?);
        Ok(())
    }

    #[test]
    fn material_plane_roi_lut_matches_direct_formula() -> CvResult<()> {
        let (full_w, full_h) = (24i32, 16i32);
        let roi = Rect::new(3, 2, 18, 12);
        let mut lab = Mat::zeros(full_h, full_w, core::CV_8UC3)?.to_mat()?;
        let data = lab.data_typed_mut::<Vec3b>()?;
        let colour = [120.4, 130.7, 145.2];
        let tolerance = 14.5;
        for (idx, p) in data.iter_mut().enumerate() {
            let l = ((idx * 17) % 256) as u8;
            let a = (110 + ((idx * 7) % 45)) as u8;
            let b = (125 + ((idx * 11) % 45)) as u8;
            *p = Vec3b::from([l, a, b]);
        }
        let r0 = roi.y as usize * full_w as usize + roi.x as usize;
        data[r0] = Vec3b::from([120, 131, 145]);
        data[r0 + 1] = Vec3b::from([156, 131, 145]);
        data[r0 + 2] = Vec3b::from([85, 131, 145]);
        data[r0 + 3] = Vec3b::from([120, 145, 145]);
        data[r0 + 4] = Vec3b::from([120, 146, 145]);
        data[r0 + 5] = Vec3b::from([120, 145, 148]);
        data[r0 + 6] = Vec3b::from([120, 144, 151]);
        data[r0 + 7] = Vec3b::from([120, 116, 145]);
        let sample = Material {
            mask: Vec::new(),
            core: Vec::new(),
            core_count: 0,
            colour,
            tolerance,
        };
        let actual = material_plane_roi_bytes(lab_view(&lab, &mut Default::default())?, roi, &sample);
        let data = lab.data_typed::<Vec3b>()?;
        let mut expected = Vec::with_capacity((roi.width * roi.height) as usize);
        for dy in 0..roi.height as usize {
            for dx in 0..roi.width as usize {
                let p = data[(roi.y as usize + dy) * full_w as usize + (roi.x as usize + dx)];
                let [l, a, b] = std::array::from_fn(|i| f64::from(p[i]) - colour[i]);
                let chroma2 = a * a + b * b;
                expected.push(
                    255 * u8::from(
                        l * l + chroma2 <= 35. * 35.
                            && f64::from((chroma2 as f32).sqrt()) <= tolerance,
                    ),
                );
            }
        }
        assert_eq!(actual, expected);
        Ok(())
    }

    #[test]
    fn bit_packed_morph_detail_and_density_match_opencv() -> CvResult<()> {
        let mut ms = Vec::new();
        for &(full_w, full_h, rx, ry, rw, rh) in &[
            (20i32, 16i32, 2, 1, 15, 13),
            (24, 18, 2, 1, 16, 14),
            (26, 18, 2, 1, 18, 14),
            (72, 34, 3, 2, 64, 29),
            (72, 34, 3, 2, 65, 29),
            (92, 34, 3, 2, 81, 27),
            (10, 10, 4, 4, 1, 1),
            (10, 10, 3, 3, 2, 2),
        ] {
            let roi = Rect::new(rx, ry, rw, rh);
            let mut lab = Mat::zeros(full_h, full_w, core::CV_8UC3)?.to_mat()?;
            let mut lab_l = vec![0u8; (full_w * full_h) as usize];
            let mut lab_a = vec![0u8; (full_w * full_h) as usize];
            let mut lab_b = vec![0u8; (full_w * full_h) as usize];
            let data = lab.data_typed_mut::<Vec3b>()?;
            for (i, p) in data.iter_mut().enumerate() {
                let l = ((i * 53 + i / 7) % 256) as u8;
                let a = ((i * 29 + 41) % 256) as u8;
                let b = ((i * 97 + 13) % 256) as u8;
                *p = Vec3b::from([l, a, b]);
                lab_l[i] = l;
                lab_a[i] = a;
                lab_b[i] = b;
            }
            let lab_roi = lab.roi(roi)?;
            let mut l_ch = Mat::default();
            core::extract_channel(&lab_roi, &mut l_ch, 0)?;
            assert_eq!(
                detail_1ch_roi(&lab_l, full_w as usize, roi).as_slice(),
                reference_detail(&l_ch)?.data_bytes()?,
                "detail_1ch {rw}x{rh}"
            );
            assert_eq!(
                detail_3ch_planar_roi(&lab_l, &lab_a, &lab_b, full_w as usize, roi).as_slice(),
                reference_detail(&lab_roi)?.data_bytes()?,
                "detail_3ch {rw}x{rh}"
            );
            if rw >= 3 && rh >= 3 {
                let n = (rw * rh) as usize;
                let mat_bytes: Vec<u8> = (0..n)
                    .map(|i| 255 * u8::from((i * 7 + i / 11) % 3 != 0))
                    .collect();
                let fleck_bytes: Vec<u8> = (0..n)
                    .map(|i| 255 * u8::from((i * 13 + i / 5) % 2 == 0))
                    .collect();
                let mat_cv = Mat::new_rows_cols_with_bytes::<u8>(rh, rw, &mat_bytes)?;
                let fleck_cv = Mat::new_rows_cols_with_bytes::<u8>(rh, rw, &fleck_bytes)?;
                for width in [3, 5, 7] {
                    assert_eq!(
                        close_bytes(&mat_bytes, rw as usize, rh as usize, width, &mut ms)
                            .as_slice(),
                        reference_morph(&mat_cv, imgproc::MORPH_CLOSE, width)?.data_bytes()?,
                        "close {rw}x{rh} w={width}"
                    );
                    assert_eq!(
                        substantial_bytes(&mat_bytes, rw as usize, rh as usize, width, &mut ms)
                            .as_slice(),
                        reference_substantial(&mat_cv, width)?.data_bytes()?,
                        "substantial {rw}x{rh} w={width}"
                    );
                    assert_eq!(
                        density_region_bytes(
                            &mat_bytes,
                            &fleck_bytes,
                            rw as usize,
                            rh as usize,
                            0.72,
                            width,
                            &mut ms,
                        )
                        .as_slice(),
                        reference_density_region(&mat_cv, &fleck_cv, 0.72, width)?.data_bytes()?,
                        "density {rw}x{rh} w={width}"
                    );
                }
            }
        }
        Ok(())
    }
}
