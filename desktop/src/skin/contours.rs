//! Bit-exact pure-Rust Suzuki-Abe 8-connected contour tracer (`CHAIN_APPROX_SIMPLE`,
//! `RETR_LIST` and `RETR_EXTERNAL`) and `LINE_8` `FILLED` polygon rasterizer.
use opencv::core::{Point, Rect};

const DX: [i32; 8] = [1, 1, 0, -1, -1, -1, 0, 1];
const DY: [i32; 8] = [0, -1, -1, -1, 0, 1, 1, 1];

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn find_nonzero_i8_avx2(row: &[i8], mut x: usize, end: usize) -> usize {
    use std::arch::x86_64::*;
    let zero = _mm256_setzero_si256();
    while x + 32 <= end {
        let v = _mm256_loadu_si256(row.as_ptr().add(x).cast());
        if _mm256_testz_si256(v, v) != 0 {
            x += 32;
            continue;
        }
        let eq = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, zero)) as u32;
        return x + (!eq).trailing_zeros() as usize;
    }
    while x < end && row[x] == 0 {
        x += 1;
    }
    x
}

#[inline]
fn find_nonzero_i8(row: &[i8], mut x: usize, end: usize, avx2: bool) -> usize {
    #[cfg(target_arch = "x86_64")]
    if avx2 && x + 32 <= end {
        // SAFETY: AVX2 support verified and `end <= row.len()`.
        return unsafe { find_nonzero_i8_avx2(row, x, end) };
    }
    let _ = avx2;
    while x < end && row[x] == 0 {
        x += 1;
    }
    x
}

#[allow(clippy::too_many_arguments)]
fn trace_border(
    img: &mut [i8],
    start_pos: usize,
    start_x: i32,
    start_y: i32,
    delta: &[isize; 8],
    is_hole: bool,
    offset: Point,
    pts: &mut Vec<Point>,
) -> Rect {
    pts.clear();
    let s0 = if is_hole { 0usize } else { 4usize };
    let mut dir = s0;
    let mut found = false;
    for _ in 0..8 {
        let nb = (start_pos as isize + delta[dir]) as usize;
        if img[nb] != 0 {
            found = true;
            break;
        }
        dir = (dir + 7) & 7;
    }
    let p0x = start_x - 1 + offset.x;
    let p0y = start_y - 1 + offset.y;
    if !found {
        img[start_pos] = -2;
        pts.push(Point::new(p0x, p0y));
        return Rect::new(p0x, p0y, 1, 1);
    }
    let i1_pos = (start_pos as isize + delta[dir]) as usize;
    let mut cur = start_pos;
    let (mut cx, mut cy) = (start_x, start_y);
    let mut prev_back_dir = dir;
    // Match OpenCV `icvFetchContourEx`: initialize previous step direction to `i1 -> start`,
    // so `start` is skipped if the closing step and opening step are collinear.
    let mut prev_emit_dir = (dir + 4) & 7;
    let (mut min_x, mut max_x, mut min_y, mut max_y) = (i32::MAX, i32::MIN, i32::MAX, i32::MIN);

    loop {
        let s_start = (prev_back_dir + 1) & 7;
        let mut s_next = s_start;
        let next_pos = loop {
            let nb = (cur as isize + delta[s_next]) as usize;
            if img[nb] != 0 {
                break nb;
            }
            s_next = (s_next + 1) & 7;
        };
        // Suzuki-Abe rule 3.4: mark negative iff East (dir 0) was examined and zero.
        let steps = s_next.wrapping_sub(s_start) & 7;
        let dist0 = 0usize.wrapping_sub(s_start) & 7;
        if steps > dist0 {
            img[cur] = -2;
        } else if img[cur] == 1 {
            img[cur] = 2;
        }
        if s_next != prev_emit_dir {
            let px = cx - 1 + offset.x;
            let py = cy - 1 + offset.y;
            pts.push(Point::new(px, py));
            min_x = min_x.min(px);
            max_x = max_x.max(px);
            min_y = min_y.min(py);
            max_y = max_y.max(py);
            prev_emit_dir = s_next;
        }
        if next_pos == start_pos && cur == i1_pos {
            break;
        }
        prev_back_dir = (s_next + 4) & 7;
        cur = next_pos;
        cx += DX[s_next];
        cy += DY[s_next];
    }
    Rect::new(min_x, min_y, max_x - min_x + 1, max_y - min_y + 1)
}

/// Traces 8-connected contours (`CHAIN_APPROX_SIMPLE`) on a 1-pixel zero-padded `i8` image
/// of size `(w + 2) * (h + 2)` where foreground pixels are `1` and background/border pixels are `0`.
/// Mutates `img` in place with Suzuki-Abe border marks (`2` / `-2`).
pub(super) fn find_contours_padded_i8(
    img: &mut [i8],
    w: usize,
    h: usize,
    external_only: bool,
    offset: Point,
    pts_scratch: &mut Vec<Point>,
    mut on_contour: impl FnMut(&[Point], Rect),
) {
    if w == 0 || h == 0 {
        return;
    }
    let stride = w + 2;
    debug_assert_eq!(img.len(), stride * (h + 2));
    let s = stride as isize;
    let delta = [1, 1 - s, -s, -1 - s, -1, -1 + s, s, 1 + s];
    #[cfg(target_arch = "x86_64")]
    let avx2 = is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let avx2 = false;
    let end_x = if external_only { w + 1 } else { w + 2 };

    for y in 1..=h {
        let row_off = y * stride;
        let mut prev: i8 = 0;
        let mut inside_outer = false;
        let mut x = 1usize;
        while x < end_x {
            if prev == 0 {
                let nx = find_nonzero_i8(&img[row_off..row_off + stride], x, end_x, avx2);
                if nx >= end_x {
                    break;
                }
                x = nx;
            }
            let p = img[row_off + x];
            if p != prev {
                if prev == 0 && p == 1 {
                    if !external_only || !inside_outer {
                        let bounds = trace_border(
                            img,
                            row_off + x,
                            x as i32,
                            y as i32,
                            &delta,
                            false,
                            offset,
                            pts_scratch,
                        );
                        on_contour(pts_scratch, bounds);
                    }
                } else if !external_only && p == 0 && prev >= 1 {
                    let bounds = trace_border(
                        img,
                        row_off + x - 1,
                        (x - 1) as i32,
                        y as i32,
                        &delta,
                        true,
                        offset,
                        pts_scratch,
                    );
                    on_contour(pts_scratch, bounds);
                }
                let updated = img[row_off + x];
                if external_only {
                    if updated == 2 {
                        inside_outer = true;
                    } else if updated == -2 {
                        inside_outer = false;
                    }
                }
                prev = updated;
            }
            x += 1;
        }
    }
}

/// Writes a `Mask` directly into a 1-pixel zero-padded `i8` buffer (`1` = fg, `0` = bg)
/// suitable for `find_contours_padded_i8`.
pub(super) fn mask_to_padded_i8(mask: &crate::regions::Mask, out: &mut Vec<i8>) {
    let (w, h) = mask.dims();
    let stride = w + 2;
    let total = stride * (h + 2);
    out.resize(total, 0);
    out.fill(0);
    mask.write_padded_i8_interior(out, stride);
}

#[derive(Clone, Copy)]
struct PolyEdge {
    y0: i32,
    y1: i32,
    x: i64,
    dx: i64,
}

#[derive(Default)]
pub(super) struct FillScratch {
    edges: Vec<PolyEdge>,
    active: Vec<PolyEdge>,
}

/// Draws an 8-connected line matching OpenCV `Line` / `LineIterator(connectivity=8, leftToRight=true)`.
fn draw_line8_opencv(out: &mut [u8], w: i32, h: i32, mut p0: Point, mut p1: Point) {
    if (p0.x < 0 && p1.x < 0)
        || (p0.x >= w && p1.x >= w)
        || (p0.y < 0 && p1.y < 0)
        || (p0.y >= h && p1.y >= h)
    {
        return;
    }
    // OpenCV `Line` normalizes left-to-right (`leftToRight = true`).
    if p0.x > p1.x || (p0.x == p1.x && p0.y > p1.y) {
        std::mem::swap(&mut p0, &mut p1);
    }
    let dx = p1.x - p0.x;
    let mut dy = p1.y - p0.y;
    let wu = w as usize;
    if dx == 0 && dy == 0 {
        if p0.x >= 0 && p0.x < w && p0.y >= 0 && p0.y < h {
            out[p0.y as usize * wu + p0.x as usize] = 255;
        }
        return;
    }
    if dy == 0 {
        if p0.y < 0 || p0.y >= h {
            return;
        }
        let x0 = p0.x.max(0) as usize;
        let x1 = p1.x.min(w - 1) as usize;
        if x0 <= x1 {
            let row = p0.y as usize * wu;
            out[row + x0..=row + x1].fill(255);
        }
        return;
    }
    let sy = if dy < 0 {
        dy = -dy;
        -1i32
    } else {
        1i32
    };
    // Match OpenCV `LineIterator`: `err = major - 2*minor`, step minor iff `err < 0`
    // (equivalently `2*minor - major > 0`, strict `>`).
    if dx >= dy {
        let mut err = 2 * dy - dx;
        for _ in 0..=dx {
            if p0.x >= 0 && p0.x < w && p0.y >= 0 && p0.y < h {
                out[p0.y as usize * wu + p0.x as usize] = 255;
            }
            if err > 0 {
                p0.y += sy;
                err -= 2 * dx;
            }
            p0.x += 1;
            err += 2 * dy;
        }
    } else {
        let mut err = 2 * dx - dy;
        for _ in 0..=dy {
            if p0.x >= 0 && p0.x < w && p0.y >= 0 && p0.y < h {
                out[p0.y as usize * wu + p0.x as usize] = 255;
            }
            if err > 0 {
                p0.x += 1;
                err -= 2 * dy;
            }
            p0.y += sy;
            err += 2 * dx;
        }
    }
}

/// Bit-exact OpenCV `draw_contours(..., FILLED, LINE_8, offset = -bounds.tl())` rasterizer
/// into `out` (`bounds.width * bounds.height` bytes, `255` = filled, `0` = empty).
pub(super) fn fill_poly_into(
    pts: &[Point],
    bounds: Rect,
    scratch: &mut FillScratch,
    out: &mut Vec<u8>,
) {
    let (w, h) = (bounds.width, bounds.height);
    if w <= 0 || h <= 0 {
        out.clear();
        return;
    }
    let (wu, hu) = (w as usize, h as usize);
    out.resize(wu * hu, 0);
    out.fill(0);
    if pts.is_empty() {
        return;
    }
    if pts.len() == 1 {
        let x = pts[0].x - bounds.x;
        let y = pts[0].y - bounds.y;
        if x >= 0 && x < w && y >= 0 && y < h {
            out[y as usize * wu + x as usize] = 255;
        }
        return;
    }

    // Match OpenCV `CollectPolyEdges` + `FillEdgeCollection` (XY_SHIFT = 16, delta = 0 for shift=0).
    const XY_SHIFT: i32 = 16;
    const XY_ONE: i64 = 1 << XY_SHIFT;
    scratch.edges.clear();
    let mut pt0 = Point::new(pts[pts.len() - 1].x - bounds.x, pts[pts.len() - 1].y - bounds.y);
    for &raw_pt1 in pts {
        let pt1 = Point::new(raw_pt1.x - bounds.x, raw_pt1.y - bounds.y);
        if pt0.y == pt1.y {
            // Horizontal edge: drawn directly (matching OpenCV `CollectPolyEdges`).
            draw_line8_opencv(out, w, h, pt0, pt1);
            pt0 = pt1;
            continue;
        }
        let (mut p0, mut p1) = (pt0, pt1);
        if p0.y > p1.y {
            std::mem::swap(&mut p0, &mut p1);
        }
        if p0.y < h && p1.y >= 0 {
            let x0 = i64::from(p0.x) << XY_SHIFT;
            let x1 = i64::from(p1.x) << XY_SHIFT;
            let dy = i64::from(p1.y - p0.y);
            let dx = (x1 - x0) / dy;
            let mut y0 = p0.y;
            let mut x = x0;
            if y0 < 0 {
                x += dx * i64::from(-y0);
                y0 = 0;
            }
            let y1 = p1.y.min(h);
            if y0 < y1 {
                scratch.edges.push(PolyEdge { y0, y1, x, dx });
            }
            draw_line8_opencv(out, w, h, pt0, pt1);
        }
        pt0 = pt1;
    }

    if scratch.edges.is_empty() {
        return;
    }
    scratch
        .edges
        .sort_unstable_by(|a, b| a.y0.cmp(&b.y0).then(a.x.cmp(&b.x)).then(a.dx.cmp(&b.dx)));

    scratch.active.clear();
    let y_min = scratch.edges[0].y0;
    let y_max = scratch.edges.iter().map(|e| e.y1).max().unwrap_or(0).min(h);
    let mut edge_idx = 0usize;
    let n_edges = scratch.edges.len();

    for y in y_min..y_max {
        // Drop finished edges (y >= y1) and advance remaining active edges?
        // Advance happens at end of previous row; here just prune and insert new edges.
        scratch.active.retain(|e| y < e.y1);
        while edge_idx < n_edges && scratch.edges[edge_idx].y0 == y {
            scratch.active.push(scratch.edges[edge_idx]);
            edge_idx += 1;
        }
        scratch
            .active
            .sort_unstable_by(|a, b| a.x.cmp(&b.x).then(a.dx.cmp(&b.dx)));
        let row = y as usize * wu;
        let mut i = 0usize;
        while i + 1 < scratch.active.len() {
            let xa = ((scratch.active[i].x + XY_ONE - 1) >> XY_SHIFT) as i32;
            let xb = (scratch.active[i + 1].x >> XY_SHIFT) as i32;
            let x0 = xa.max(0);
            let x1 = xb.min(w - 1);
            if x0 <= x1 {
                out[row + x0 as usize..=row + x1 as usize].fill(255);
            }
            i += 2;
        }
        for e in &mut scratch.active {
            e.x += e.dx;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use opencv::{
        core::{self, Mat, Scalar, Vector},
        imgproc,
        prelude::*,
    };
    use std::path::Path;

    fn opencv_find_contours(bin: &[u8], w: i32, h: i32, mode: i32, offset: Point) -> Vec<Vec<Point>> {
        let m = Mat::new_rows_cols_with_bytes::<u8>(h, w, bin).unwrap();
        let mut found = Vector::<Vector<Point>>::new();
        imgproc::find_contours(&m, &mut found, mode, imgproc::CHAIN_APPROX_SIMPLE, offset).unwrap();
        found.into_iter().map(|c| c.to_vec()).collect()
    }

    fn rust_find_contours(bin: &[u8], w: usize, h: usize, external_only: bool, offset: Point) -> Vec<Vec<Point>> {
        let stride = w + 2;
        let mut padded = vec![0i8; stride * (h + 2)];
        for y in 0..h {
            let src = &bin[y * w..(y + 1) * w];
            let dst = &mut padded[(y + 1) * stride + 1..(y + 1) * stride + 1 + w];
            for (&s, d) in src.iter().zip(dst.iter_mut()) {
                *d = i8::from(s != 0);
            }
        }
        let mut pts = Vec::new();
        let mut out = Vec::new();
        find_contours_padded_i8(&mut padded, w, h, external_only, offset, &mut pts, |c, b| {
            assert_eq!(b, crate::skin::bounds_of(c));
            out.push(c.to_vec());
        });
        out
    }

    fn opencv_fill(pts: &[Point], bounds: Rect) -> Vec<u8> {
        let mut mask = Mat::zeros(bounds.height, bounds.width, core::CV_8U)
            .unwrap()
            .to_mat()
            .unwrap();
        imgproc::draw_contours(
            &mut mask,
            &Vector::<Vector<Point>>::from_iter([Vector::<Point>::from_slice(pts)]),
            0,
            Scalar::all(255.),
            imgproc::FILLED,
            imgproc::LINE_8,
            &core::no_array(),
            0,
            Point::new(-bounds.x, -bounds.y),
        )
        .unwrap();
        mask.data_bytes().unwrap().to_vec()
    }

    #[test]
    fn suzuki_abe_matches_opencv_on_synthetic_torture_cases() {
        // Test 1-px ring with island, inverted-U with island, C-shape, backwards-C, isolated px,
        // diagonal touching, checkerboard, image-border touching.
        let cases: &[(&str, usize, usize, &[&str])] = &[
            (
                "ring_with_island",
                9,
                9,
                &[
                    ".........",
                    ".#######.",
                    ".#.....#.",
                    ".#..#..#.",
                    ".#.###.#.",
                    ".#..#..#.",
                    ".#.....#.",
                    ".#######.",
                    ".........",
                ],
            ),
            (
                "inverted_u_with_island",
                9,
                7,
                &[
                    ".........",
                    ".#######.",
                    ".#.....#.",
                    ".#..#..#.",
                    ".#.###.#.",
                    ".#.....#.",
                    ".........",
                ],
            ),
            (
                "thick_u_and_c_and_isolated",
                12,
                8,
                &[
                    "#..####...#.",
                    "...##.##....",
                    ".#.##..##.#.",
                    ".#.##.....#.",
                    ".#.######.#.",
                    ".#........#.",
                    ".##########.",
                    "............",
                ],
            ),
            (
                "border_touching_and_checker",
                8,
                6,
                &[
                    "###..#.#",
                    "#.#.#.#.",
                    "###..#.#",
                    "....#...",
                    "#.#.###.",
                    ".#..#.#.",
                ],
            ),
        ];
        for &(name, w, h, rows) in cases {
            let mut bin = vec![0u8; w * h];
            for (y, row) in rows.iter().enumerate() {
                for (x, ch) in row.bytes().enumerate() {
                    if ch == b'#' {
                        bin[y * w + x] = 255;
                    }
                }
            }
            for (external, mode) in [(false, imgproc::RETR_LIST), (true, imgproc::RETR_EXTERNAL)] {
                let off = Point::new(3, 5);
                let mut got = rust_find_contours(&bin, w, h, external, off);
                let exp = opencv_find_contours(&bin, w as i32, h as i32, mode, off);
                // OpenCV prepends contours to a linked list, emitting exact reverse discovery order.
                got.reverse();
                assert_eq!(got, exp, "case={name} external={external}");
            }
        }
    }

    #[test]
    fn suzuki_abe_and_fill_match_opencv_on_real_fixture_edges() {
        let mut hull_sc = crate::skin::HullScratch::default();
        let mut fill_sc = FillScratch::default();
        let mut got_fill = Vec::new();
        let mut checked = 0usize;
        for name in [
            "skin-gold-play",
            "skin-gold-cardboard-seam",
            "skin-gold-yellow-badge",
            "skin-gold-cardboard-bonus",
            "skin-gold-tan-background",
        ] {
            let path = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../tests/fixtures")
                .join(format!("{name}.png"));
            let frame = crate::Frame::read(&path).unwrap();
            let (w, h) = (frame.width as i32, frame.height as i32);
            let top = (f64::from(h) * 0.35) as i32;
            let borrowed = crate::template::bgr(&frame).unwrap();
            let crop = borrowed.roi(Rect::new(0, top, w, h - top)).unwrap();
            let mut gray = Mat::default();
            let mut edges = Mat::default();
            imgproc::cvt_color_def(&crop, &mut gray, imgproc::COLOR_BGR2GRAY).unwrap();
            imgproc::canny_def(&gray, &mut edges, 25., 70.).unwrap();
            let bin = edges.data_bytes().unwrap();
            let (cw, ch) = (w as usize, (h - top) as usize);

            for (external, mode) in [(false, imgproc::RETR_LIST), (true, imgproc::RETR_EXTERNAL)] {
                let mut got = rust_find_contours(bin, cw, ch, external, Point::default());
                let exp = opencv_find_contours(bin, w, h - top, mode, Point::default());
                got.reverse();
                assert_eq!(got, exp, "{name} real fixture contours external={external}");
            }

            let contours = rust_find_contours(bin, cw, ch, false, Point::default());
            for c in &contours {
                if c.len() < 3 {
                    continue;
                }
                let b = crate::skin::bounds_of(c);
                fill_poly_into(c, b, &mut fill_sc, &mut got_fill);
                let exp_fill = opencv_fill(c, b);
                if got_fill != exp_fill {
                    let w = b.width as usize;
                    let diffs: Vec<_> = got_fill
                        .iter()
                        .zip(&exp_fill)
                        .enumerate()
                        .filter(|(_, (g, e))| g != e)
                        .take(10)
                        .map(|(i, (&g, &e))| (i % w, i / w, g, e))
                        .collect();
                    let local: Vec<_> = c.iter().map(|p| (p.x - b.x, p.y - b.y)).collect();
                    panic!("{name} contour fill len={} b={b:?} diffs={diffs:?}\n  pts={local:?}", c.len());
                }

                let h_pts = crate::skin::convex_hull_into(c, &mut hull_sc);
                fill_poly_into(h_pts, b, &mut fill_sc, &mut got_fill);
                let exp_hull = opencv_fill(h_pts, b);
                if got_fill != exp_hull {
                    let w = b.width as usize;
                    let diffs: Vec<_> = got_fill
                        .iter()
                        .zip(&exp_hull)
                        .enumerate()
                        .filter(|(_, (g, e))| g != e)
                        .take(10)
                        .map(|(i, (&g, &e))| (i % w, i / w, g, e))
                        .collect();
                    let local: Vec<_> = h_pts.iter().map(|p| (p.x - b.x, p.y - b.y)).collect();
                    panic!("{name} hull fill len={} b={b:?} diffs={diffs:?}\n  hull={local:?}", h_pts.len());
                }
                checked += 1;
            }
        }
        assert!(checked >= 50, "checked={checked}");
    }
}
