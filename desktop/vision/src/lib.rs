fn slice_median(values: &mut [u8]) -> f32 {
    let mid = values.len() / 2;
    let even = values.len().is_multiple_of(2);
    let (lower, upper, _) = values.select_nth_unstable(mid);
    if even {
        (f32::from(*lower.iter().max().unwrap()) + f32::from(*upper)) * 0.5
    } else {
        f32::from(*upper)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn median_batch32_avx2(
    lanes: &[[u8; 32]; 32],
    n: usize,
    out_lo: &mut [u8; 32],
    out_hi: &mut [u8; 32],
) {
    use std::arch::x86_64::*;
    let mut v = [_mm256_setzero_si256(); 32];
    for i in 0..n {
        v[i] = _mm256_loadu_si256(lanes[i].as_ptr().cast());
    }
    // Batcher odd-even mergesort network for any 1 <= n <= 32 (dropping no-op j >= n pairs).
    let mut p = 1usize;
    while p < n {
        let mut k = p;
        while k >= 1 {
            let mut j = k % p;
            while j + k < n {
                let limit = k.min(n - j - k);
                for i in 0..limit {
                    let a = i + j;
                    let b = a + k;
                    if a / (2 * p) == b / (2 * p) {
                        let lo = _mm256_min_epu8(v[a], v[b]);
                        let hi = _mm256_max_epu8(v[a], v[b]);
                        v[a] = lo;
                        v[b] = hi;
                    }
                }
                j += 2 * k;
            }
            k /= 2;
        }
        p *= 2;
    }
    let mid = n / 2;
    _mm256_storeu_si256(out_hi.as_mut_ptr().cast(), v[mid]);
    if n.is_multiple_of(2) {
        _mm256_storeu_si256(out_lo.as_mut_ptr().cast(), v[mid - 1]);
    }
}

#[cfg(target_arch = "x86_64")]
fn edge_side_avx2(
    frame: &[u8],
    row_bytes: usize,
    height: usize,
    byte_start: usize,
    band_width: usize,
    output: &mut [f32],
) {
    let byte_end = byte_start + band_width * 3;
    let even = band_width.is_multiple_of(2);
    let mut lanes_b = [[0u8; 32]; 32];
    let mut lanes_g = [[0u8; 32]; 32];
    let mut lanes_r = [[0u8; 32]; 32];
    let mut dirty_y = [0usize; 32];
    let mut dirty = 0usize;
    let mut lo_b = [0u8; 32];
    let mut hi_b = [0u8; 32];
    let mut lo_g = [0u8; 32];
    let mut hi_g = [0u8; 32];
    let mut lo_r = [0u8; 32];
    let mut hi_r = [0u8; 32];

    let flush = |count: usize,
                 dirty_y: &[usize; 32],
                 lanes_b: &[[u8; 32]; 32],
                 lanes_g: &[[u8; 32]; 32],
                 lanes_r: &[[u8; 32]; 32],
                 lo_b: &mut [u8; 32],
                 hi_b: &mut [u8; 32],
                 lo_g: &mut [u8; 32],
                 hi_g: &mut [u8; 32],
                 lo_r: &mut [u8; 32],
                 hi_r: &mut [u8; 32],
                 output: &mut [f32]| {
        if count == 0 {
            return;
        }
        // SAFETY: Caller verified AVX2 support and 1 <= band_width <= 32.
        unsafe {
            median_batch32_avx2(lanes_b, band_width, lo_b, hi_b);
            median_batch32_avx2(lanes_g, band_width, lo_g, hi_g);
            median_batch32_avx2(lanes_r, band_width, lo_r, hi_r);
        }
        if even {
            for r in 0..count {
                let out = &mut output[dirty_y[r] * 3..][..3];
                out[0] = (f32::from(lo_b[r]) + f32::from(hi_b[r])) * 0.5;
                out[1] = (f32::from(lo_g[r]) + f32::from(hi_g[r])) * 0.5;
                out[2] = (f32::from(lo_r[r]) + f32::from(hi_r[r])) * 0.5;
            }
        } else {
            for r in 0..count {
                let out = &mut output[dirty_y[r] * 3..][..3];
                out[0] = f32::from(hi_b[r]);
                out[1] = f32::from(hi_g[r]);
                out[2] = f32::from(hi_r[r]);
            }
        }
    };

    for y in 0..height {
        let band = &frame[y * row_bytes + byte_start..y * row_bytes + byte_end];
        let pixels = band.as_chunks::<3>().0;
        if pixels[1..] == pixels[..band_width - 1] {
            output[y * 3..][..3].copy_from_slice(&pixels[0].map(f32::from));
            continue;
        }
        for (i, p) in pixels.iter().enumerate() {
            lanes_b[i][dirty] = p[0];
            lanes_g[i][dirty] = p[1];
            lanes_r[i][dirty] = p[2];
        }
        dirty_y[dirty] = y;
        dirty += 1;
        if dirty == 32 {
            flush(
                dirty,
                &dirty_y,
                &lanes_b,
                &lanes_g,
                &lanes_r,
                &mut lo_b,
                &mut hi_b,
                &mut lo_g,
                &mut hi_g,
                &mut lo_r,
                &mut hi_r,
                output,
            );
            dirty = 0;
        }
    }
    flush(
        dirty,
        &dirty_y,
        &lanes_b,
        &lanes_g,
        &lanes_r,
        &mut lo_b,
        &mut hi_b,
        &mut lo_g,
        &mut hi_g,
        &mut lo_r,
        &mut hi_r,
        output,
    );
}

/// Compute the BGR median on each side of every row.
pub fn edge_medians(
    frame: &[u8],
    width: usize,
    left_width: usize,
    right_start: usize,
    left: &mut [f32],
    right: &mut [f32],
) {
    if width == 0 {
        return;
    }
    let left_width = left_width.min(width);
    let right_start = right_start.min(width);
    let height = frame.len() / (width * 3);
    if height == 0 {
        return;
    }
    let right_width = width - right_start;
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2")
        && (1..=32).contains(&left_width)
        && (1..=32).contains(&right_width)
        && left.len() >= height * 3
        && right.len() >= height * 3
    {
        let row_bytes = width * 3;
        edge_side_avx2(frame, row_bytes, height, 0, left_width, left);
        edge_side_avx2(frame, row_bytes, height, right_start * 3, right_width, right);
        return;
    }
    let mut fallback: [Vec<u8>; 3] = Default::default();
    for (y, row) in frame.chunks_exact(width * 3).enumerate() {
        for (band, output) in [
            (&row[..left_width * 3], &mut left[y * 3..][..3]),
            (&row[right_start * 3..], &mut right[y * 3..][..3]),
        ] {
            let pixels = band.as_chunks::<3>().0;
            let n = pixels.len();
            if n == 0 {
                output.fill(0.0);
                continue;
            }
            // Equal slices shifted by one pixel mean the entire band has one BGR color.
            if pixels[1..] == pixels[..n - 1] {
                output.copy_from_slice(&pixels[0].map(f32::from));
                continue;
            }
            if n <= 32 {
                let mut buf = [[0u8; 32]; 3];
                for (i, p) in pixels.iter().enumerate() {
                    buf[0][i] = p[0];
                    buf[1][i] = p[1];
                    buf[2][i] = p[2];
                }
                for (c, median) in output.iter_mut().enumerate() {
                    *median = slice_median(&mut buf[c][..n]);
                }
            } else {
                for buf in &mut fallback {
                    buf.clear();
                    buf.reserve(n);
                }
                for p in pixels {
                    fallback[0].push(p[0]);
                    fallback[1].push(p[1]);
                    fallback[2].push(p[2]);
                }
                for (c, median) in output.iter_mut().enumerate() {
                    *median = slice_median(&mut fallback[c]);
                }
            }
        }
    }
}

/// Return the lowest fitting vertex, or -1 when neither edge fits.
pub fn fit_vertex(
    mask: &[u8],
    width: usize,
    top: usize,
    limit: usize,
    corner_x: f64,
    dx_per_dy: f64,
    tolerance: f64,
) -> isize {
    if width == 0
        || !corner_x.is_finite()
        || !dx_per_dy.is_finite()
        || !tolerance.is_finite()
        || corner_x + 2.0 < 0.0
        || corner_x - 2.0 > (width - 1) as f64
    {
        return -1;
    }
    let height = mask.len() / width;
    let limit = limit.min(height.saturating_sub(1));
    if top >= limit {
        return -1;
    }
    let start = (corner_x - 2.0).ceil().max(0.0) as usize;
    let end = ((corner_x + 2.0).floor().max(0.0) as usize).min(width - 1);
    if start > end {
        return -1;
    }
    let mut last_edge = None;
    let mut last_growth = None;
    let mut previous = None;
    let mut misses = 0;
    for y in top + 1..=limit {
        let row = &mask[y * width..][..width];
        // The first occupied pixel inside the tolerance belongs to the first
        // segment accepted by the Python scan. Expand to find its true edges.
        let Some(seed) = (start..=end).find(|&x| row[x] != 0) else {
            break;
        };
        let mut left = seed;
        let mut right = seed;
        while left > 0 && row[left - 1] != 0 {
            left -= 1;
        }
        while right + 1 < width && row[right + 1] != 0 {
            right += 1;
        }
        let span = (y - top) as f64 * dx_per_dy;
        if (left as f64 - (corner_x - span)).abs() <= tolerance
            && (right as f64 - (corner_x + span)).abs() <= tolerance
        {
            last_edge = Some(y);
            misses = 0;
            let distance = if right >= width.saturating_sub(2) {
                corner_x - left as f64
            } else {
                right as f64 - corner_x
            };
            if previous.is_some_and(|value| distance > value) {
                last_growth = Some(y);
            }
            previous = Some(distance);
        } else {
            misses += 1;
            if misses >= 3 {
                break;
            }
        }
    }
    match last_edge {
        Some(y) if y - top >= 6 => last_growth.unwrap_or(y) as isize,
        _ => -1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference_edge_medians(
        frame: &[u8],
        width: usize,
        left_width: usize,
        right_start: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        let height = frame.len() / (width * 3);
        let mut left = vec![0.0f32; height * 3];
        let mut right = vec![0.0f32; height * 3];
        let mut channel = Vec::with_capacity(left_width.max(width - right_start));
        for (y, row) in frame.chunks_exact(width * 3).enumerate() {
            for (band, output) in [
                (&row[..left_width * 3], &mut left[y * 3..][..3]),
                (&row[right_start * 3..], &mut right[y * 3..][..3]),
            ] {
                for (c, median) in output.iter_mut().enumerate() {
                    channel.clear();
                    channel.extend(band[c..].iter().step_by(3).copied());
                    let mid = channel.len() / 2;
                    let even = channel.len() % 2 == 0;
                    let (lower, upper, _) = channel.select_nth_unstable(mid);
                    *median = if even {
                        (f32::from(*lower.iter().max().unwrap()) + f32::from(*upper)) * 0.5
                    } else {
                        f32::from(*upper)
                    };
                }
            }
        }
        (left, right)
    }

    #[test]
    fn edge_medians_matches_scalar_reference_for_small_and_large_bands() {
        for band in 1..=32 {
            let width = (band * 2).max(32);
            let height = 37; // exercises both full 32-row AVX2 batch and 5-row tail
            let mut frame: Vec<u8> = (0..width * height * 3)
                .map(|i| ((i * 73 + i / 11 + band * 19 + 7) % 256) as u8)
                .collect();
            for (y, row) in frame.chunks_exact_mut(width * 3).enumerate().take(6) {
                for p in row.as_chunks_mut::<3>().0 {
                    p.copy_from_slice(&[11, y as u8, 231]);
                }
                if y % 2 == 1 {
                    row[band * 3 - 1] ^= 0xff;
                }
            }
            let (exp_left, exp_right) = reference_edge_medians(&frame, width, band, width - band);
            let mut left = vec![0.0f32; height * 3];
            let mut right = vec![0.0f32; height * 3];
            edge_medians(&frame, width, band, width - band, &mut left, &mut right);
            assert_eq!(
                left.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                exp_left.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "left mismatch band={band}"
            );
            assert_eq!(
                right.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                exp_right.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "right mismatch band={band}"
            );
        }
        for (width, band) in [(1, 1), (17, 3), (40, 4), (553, 17), (1066, 32), (1200, 36)] {
            let height = 9;
            let mut frame: Vec<u8> = (0..width * height * 3)
                .map(|i| ((i * 73 + i / 11 + 19) % 256) as u8)
                .collect();
            for (y, row) in frame.chunks_exact_mut(width * 3).enumerate().take(4) {
                for p in row.as_chunks_mut::<3>().0 {
                    p.copy_from_slice(&[11, y as u8, 231]);
                }
                if y % 2 == 1 {
                    row[band * 3 - 1] ^= 0xff;
                }
            }
            let (exp_left, exp_right) = reference_edge_medians(&frame, width, band, width - band);
            let mut left = vec![0.0f32; height * 3];
            let mut right = vec![0.0f32; height * 3];
            edge_medians(&frame, width, band, width - band, &mut left, &mut right);
            assert_eq!(
                left.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                exp_left.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "left mismatch w={width} band={band}"
            );
            assert_eq!(
                right.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                exp_right.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "right mismatch w={width} band={band}"
            );
        }
    }

    #[test]
    fn edge_medians_and_fit_vertex_guard_degenerate_inputs() {
        let mut left = [1.0f32; 6];
        let mut right = [1.0f32; 6];
        edge_medians(&[], 0, 0, 0, &mut left, &mut right);
        let frame = vec![42u8; 8 * 2 * 3];
        edge_medians(&frame, 8, 0, 8, &mut left, &mut right);
        assert_eq!(left, [0.0; 6]);
        assert_eq!(right, [0.0; 6]);

        assert_eq!(fit_vertex(&[], 0, 0, 10, 0.0, 0.5, 2.0), -1);
        let mask = vec![1u8; 10 * 20];
        assert_eq!(fit_vertex(&mask, 10, 0, 19, -5.0, 0.5, 2.0), -1);
        assert_eq!(fit_vertex(&mask, 10, 0, 19, f64::NAN, 0.5, 2.0), -1);
        assert_eq!(fit_vertex(&mask, 10, 0, 19, 20.0, 0.5, 2.0), -1);
    }
}
