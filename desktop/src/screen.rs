use crate::{Config, Frame, Result};
use image::{
    codecs::png::PngEncoder, DynamicImage, ExtendedColorType, GrayImage, ImageDecoder,
    ImageEncoder, ImageReader,
};
use opencv::{
    core::{self, Mat, Rect, Size, Vec3b},
    imgcodecs, imgproc,
    prelude::*,
};
use rustfft::{num_complex::Complex32, Fft, FftPlanner};
use std::{
    any::Any,
    cell::{RefCell, UnsafeCell},
    fs,
    panic::{catch_unwind, resume_unwind, AssertUnwindSafe},
    path::Path,
    sync::{
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
        Arc, Condvar, Mutex,
    },
    thread::{self, JoinHandle},
};

#[inline]
fn gray(p: &[u8]) -> u8 {
    ((3735 * u32::from(p[0]) + 19235 * u32::from(p[1]) + 9798 * u32::from(p[2]) + 16384) >> 15)
        as u8
}

#[inline]
fn gray_cv(p: &[u8]) -> u8 {
    ((1868 * u32::from(p[0]) + 9617 * u32::from(p[1]) + 4899 * u32::from(p[2]) + 8192) >> 14)
        as u8
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn bgr_row_to_gray_avx2(row: &[u8], out: &mut [u8], cv_weights: bool) {
    use std::arch::x86_64::*;
    let w = out.len();
    // Both 128-bit lanes have 4 BGR pixels starting at lane byte 0.
    let shuf_bg0 = _mm256_setr_epi8(
        0, -1, 1, -1, 3, -1, 4, -1, 6, -1, 7, -1, 9, -1, 10, -1, //
        0, -1, 1, -1, 3, -1, 4, -1, 6, -1, 7, -1, 9, -1, 10, -1,
    );
    let shuf_r0 = _mm256_setr_epi8(
        2, -1, -1, -1, 5, -1, -1, -1, 8, -1, -1, -1, 11, -1, -1, -1, //
        2, -1, -1, -1, 5, -1, -1, -1, 8, -1, -1, -1, 11, -1, -1, -1,
    );
    // Low lane has 4 pixels at offset 0; high lane has 4 pixels at offset 4 (avoids over-read).
    let shuf_bg1 = _mm256_setr_epi8(
        0, -1, 1, -1, 3, -1, 4, -1, 6, -1, 7, -1, 9, -1, 10, -1, //
        4, -1, 5, -1, 7, -1, 8, -1, 10, -1, 11, -1, 13, -1, 14, -1,
    );
    let shuf_r1 = _mm256_setr_epi8(
        2, -1, -1, -1, 5, -1, -1, -1, 8, -1, -1, -1, 11, -1, -1, -1, //
        6, -1, -1, -1, 9, -1, -1, -1, 12, -1, -1, -1, 15, -1, -1, -1,
    );
    let (w_bg, w_r, round) = if cv_weights {
        (
            _mm256_set1_epi32((9617 << 16) | 1868),
            _mm256_set1_epi32(4899),
            _mm256_set1_epi32(8192),
        )
    } else {
        (
            _mm256_set1_epi32((19235 << 16) | 3735),
            _mm256_set1_epi32(9798),
            _mm256_set1_epi32(16384),
        )
    };
    let mut x = 0usize;
    while x + 16 <= w {
        let p = row.as_ptr().add(3 * x);
        let v0 = _mm256_inserti128_si256::<1>(
            _mm256_castsi128_si256(_mm_loadu_si128(p.cast())),
            _mm_loadu_si128(p.add(12).cast()),
        );
        let v1 = _mm256_inserti128_si256::<1>(
            _mm256_castsi128_si256(_mm_loadu_si128(p.add(24).cast())),
            _mm_loadu_si128(p.add(32).cast()),
        );
        let s0 = _mm256_add_epi32(
            _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_shuffle_epi8(v0, shuf_bg0), w_bg),
                _mm256_madd_epi16(_mm256_shuffle_epi8(v0, shuf_r0), w_r),
            ),
            round,
        );
        let s1 = _mm256_add_epi32(
            _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_shuffle_epi8(v1, shuf_bg1), w_bg),
                _mm256_madd_epi16(_mm256_shuffle_epi8(v1, shuf_r1), w_r),
            ),
            round,
        );
        let (g0, g1) = if cv_weights {
            (_mm256_srli_epi32::<14>(s0), _mm256_srli_epi32::<14>(s1))
        } else {
            (_mm256_srli_epi32::<15>(s0), _mm256_srli_epi32::<15>(s1))
        };
        let w01 = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packus_epi32(g0, g1));
        let bytes = _mm_packus_epi16(
            _mm256_castsi256_si128(w01),
            _mm256_extracti128_si256::<1>(w01),
        );
        _mm_storeu_si128(out.as_mut_ptr().add(x).cast(), bytes);
        x += 16;
    }
    if x + 8 <= w {
        let p = row.as_ptr().add(3 * x);
        let v = _mm256_inserti128_si256::<1>(
            _mm256_castsi128_si256(_mm_loadu_si128(p.cast())),
            _mm_loadu_si128(p.add(8).cast()),
        );
        let sum = _mm256_add_epi32(
            _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_shuffle_epi8(v, shuf_bg1), w_bg),
                _mm256_madd_epi16(_mm256_shuffle_epi8(v, shuf_r1), w_r),
            ),
            round,
        );
        let g32 = if cv_weights {
            _mm256_srli_epi32::<14>(sum)
        } else {
            _mm256_srli_epi32::<15>(sum)
        };
        let words = _mm_packus_epi32(
            _mm256_castsi256_si128(g32),
            _mm256_extracti128_si256::<1>(g32),
        );
        let bytes = _mm_packus_epi16(words, words);
        _mm_storel_epi64(out.as_mut_ptr().add(x).cast(), bytes);
        x += 8;
    }
    if cv_weights {
        for (p, dst) in row[3 * x..].as_chunks::<3>().0.iter().zip(&mut out[x..]) {
            *dst = gray_cv(p);
        }
    } else {
        for (p, dst) in row[3 * x..].as_chunks::<3>().0.iter().zip(&mut out[x..]) {
            *dst = gray(p);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn bgr_row_add_gray_cv_u32_avx2(row: &[u8], acc: &mut [u32]) {
    use std::arch::x86_64::*;
    let w = acc.len();
    let shuf_bg0 = _mm256_setr_epi8(
        0, -1, 1, -1, 3, -1, 4, -1, 6, -1, 7, -1, 9, -1, 10, -1, //
        0, -1, 1, -1, 3, -1, 4, -1, 6, -1, 7, -1, 9, -1, 10, -1,
    );
    let shuf_r0 = _mm256_setr_epi8(
        2, -1, -1, -1, 5, -1, -1, -1, 8, -1, -1, -1, 11, -1, -1, -1, //
        2, -1, -1, -1, 5, -1, -1, -1, 8, -1, -1, -1, 11, -1, -1, -1,
    );
    let shuf_bg1 = _mm256_setr_epi8(
        0, -1, 1, -1, 3, -1, 4, -1, 6, -1, 7, -1, 9, -1, 10, -1, //
        4, -1, 5, -1, 7, -1, 8, -1, 10, -1, 11, -1, 13, -1, 14, -1,
    );
    let shuf_r1 = _mm256_setr_epi8(
        2, -1, -1, -1, 5, -1, -1, -1, 8, -1, -1, -1, 11, -1, -1, -1, //
        6, -1, -1, -1, 9, -1, -1, -1, 12, -1, -1, -1, 15, -1, -1, -1,
    );
    let w_bg = _mm256_set1_epi32((9617 << 16) | 1868);
    let w_r = _mm256_set1_epi32(4899);
    let round = _mm256_set1_epi32(8192);
    let mut x = 0usize;
    while x + 16 <= w {
        let p = row.as_ptr().add(3 * x);
        let v0 = _mm256_inserti128_si256::<1>(
            _mm256_castsi128_si256(_mm_loadu_si128(p.cast())),
            _mm_loadu_si128(p.add(12).cast()),
        );
        let v1 = _mm256_inserti128_si256::<1>(
            _mm256_castsi128_si256(_mm_loadu_si128(p.add(24).cast())),
            _mm_loadu_si128(p.add(32).cast()),
        );
        let g0 = _mm256_srli_epi32::<14>(_mm256_add_epi32(
            _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_shuffle_epi8(v0, shuf_bg0), w_bg),
                _mm256_madd_epi16(_mm256_shuffle_epi8(v0, shuf_r0), w_r),
            ),
            round,
        ));
        let g1 = _mm256_srli_epi32::<14>(_mm256_add_epi32(
            _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_shuffle_epi8(v1, shuf_bg1), w_bg),
                _mm256_madd_epi16(_mm256_shuffle_epi8(v1, shuf_r1), w_r),
            ),
            round,
        ));
        let dst0 = acc.as_mut_ptr().add(x).cast();
        let dst1 = acc.as_mut_ptr().add(x + 8).cast();
        _mm256_storeu_si256(dst0, _mm256_add_epi32(_mm256_loadu_si256(dst0), g0));
        _mm256_storeu_si256(dst1, _mm256_add_epi32(_mm256_loadu_si256(dst1), g1));
        x += 16;
    }
    if x + 8 <= w {
        let p = row.as_ptr().add(3 * x);
        let v = _mm256_inserti128_si256::<1>(
            _mm256_castsi128_si256(_mm_loadu_si128(p.cast())),
            _mm_loadu_si128(p.add(8).cast()),
        );
        let g32 = _mm256_srli_epi32::<14>(_mm256_add_epi32(
            _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_shuffle_epi8(v, shuf_bg1), w_bg),
                _mm256_madd_epi16(_mm256_shuffle_epi8(v, shuf_r1), w_r),
            ),
            round,
        ));
        let dst = acc.as_mut_ptr().add(x).cast();
        _mm256_storeu_si256(dst, _mm256_add_epi32(_mm256_loadu_si256(dst), g32));
        x += 8;
    }
    for (p, dst) in row[3 * x..].as_chunks::<3>().0.iter().zip(&mut acc[x..]) {
        *dst += u32::from(gray_cv(p));
    }
}

fn bgr_row_add_gray_cv_u32(row: &[u8], acc: &mut [u32], avx2: bool) {
    let n = acc.len().min(row.len() / 3);
    #[cfg(target_arch = "x86_64")]
    if avx2 && is_x86_feature_detected!("avx2") && n >= 8 {
        // SAFETY: AVX2 support and slice bounds verified (`row.len() >= n * 3`, `acc.len() >= n`).
        unsafe {
            bgr_row_add_gray_cv_u32_avx2(&row[..n * 3], &mut acc[..n]);
        }
        return;
    }
    let _ = avx2;
    for (p, dst) in row[..n * 3].as_chunks::<3>().0.iter().zip(&mut acc[..n]) {
        *dst += u32::from(gray_cv(p));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn blend_vertical_avx2(
    v_int: &[u32],
    top_g: &[u8],
    wt: f32,
    bot_g: &[u8],
    wb: f32,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let w = out.len();
    let vwt = _mm256_set1_ps(wt);
    let vwb = _mm256_set1_ps(wb);
    let mut x = 0usize;
    while x + 8 <= w {
        let vi = _mm256_cvtepi32_ps(_mm256_loadu_si256(v_int.as_ptr().add(x).cast()));
        let vt = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(
            top_g.as_ptr().add(x).cast(),
        )));
        let vb = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(
            bot_g.as_ptr().add(x).cast(),
        )));
        let sum = _mm256_add_ps(
            vi,
            _mm256_add_ps(_mm256_mul_ps(vt, vwt), _mm256_mul_ps(vb, vwb)),
        );
        _mm256_storeu_ps(out.as_mut_ptr().add(x), sum);
        x += 8;
    }
    while x < w {
        out[x] = v_int[x] as f32 + f32::from(top_g[x]) * wt + f32::from(bot_g[x]) * wb;
        x += 1;
    }
}

fn blend_vertical(
    v_int: &[u32],
    top_g: &[u8],
    wt: f32,
    bot_g: &[u8],
    wb: f32,
    out: &mut [f32],
    avx2: bool,
) {
    let n = out.len().min(v_int.len()).min(top_g.len()).min(bot_g.len());
    #[cfg(target_arch = "x86_64")]
    if avx2 && is_x86_feature_detected!("avx2") && n >= 8 {
        // SAFETY: AVX2 support and equal slice lengths `n` verified.
        unsafe {
            blend_vertical_avx2(&v_int[..n], &top_g[..n], wt, &bot_g[..n], wb, &mut out[..n]);
        }
        return;
    }
    let _ = avx2;
    for (((&vi, &tg), &bg), dst) in v_int[..n]
        .iter()
        .zip(&top_g[..n])
        .zip(&bot_g[..n])
        .zip(&mut out[..n])
    {
        *dst = vi as f32 + f32::from(tg) * wt + f32::from(bg) * wb;
    }
}

pub(crate) fn bgr_row_to_gray(row: &[u8], out: &mut [u8], cv_weights: bool, avx2: bool) {
    let n = out.len().min(row.len() / 3);
    #[cfg(target_arch = "x86_64")]
    if avx2 && is_x86_feature_detected!("avx2") && n >= 8 {
        // SAFETY: AVX2 support and slice bounds verified (`row.len() >= n * 3`, `out.len() >= n`).
        unsafe {
            bgr_row_to_gray_avx2(&row[..n * 3], &mut out[..n], cv_weights);
        }
        return;
    }
    let _ = avx2;
    if cv_weights {
        for (p, dst) in row[..n * 3].as_chunks::<3>().0.iter().zip(&mut out[..n]) {
            *dst = gray_cv(p);
        }
    } else {
        for (p, dst) in row[..n * 3].as_chunks::<3>().0.iter().zip(&mut out[..n]) {
            *dst = gray(p);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn count_bright_gray_cv_row_avx2(row: &[u8], threshold: i32) -> usize {
    use std::arch::x86_64::*;
    let w = row.len() / 3;
    let shuf_bg0 = _mm256_setr_epi8(
        0, -1, 1, -1, 3, -1, 4, -1, 6, -1, 7, -1, 9, -1, 10, -1, //
        0, -1, 1, -1, 3, -1, 4, -1, 6, -1, 7, -1, 9, -1, 10, -1,
    );
    let shuf_r0 = _mm256_setr_epi8(
        2, -1, -1, -1, 5, -1, -1, -1, 8, -1, -1, -1, 11, -1, -1, -1, //
        2, -1, -1, -1, 5, -1, -1, -1, 8, -1, -1, -1, 11, -1, -1, -1,
    );
    let shuf_bg1 = _mm256_setr_epi8(
        0, -1, 1, -1, 3, -1, 4, -1, 6, -1, 7, -1, 9, -1, 10, -1, //
        4, -1, 5, -1, 7, -1, 8, -1, 10, -1, 11, -1, 13, -1, 14, -1,
    );
    let shuf_r1 = _mm256_setr_epi8(
        2, -1, -1, -1, 5, -1, -1, -1, 8, -1, -1, -1, 11, -1, -1, -1, //
        6, -1, -1, -1, 9, -1, -1, -1, 12, -1, -1, -1, 15, -1, -1, -1,
    );
    let w_bg = _mm256_set1_epi32((9617 << 16) | 1868);
    let w_r = _mm256_set1_epi32(4899);
    let round = _mm256_set1_epi32(8192);
    let v_tm1 = _mm256_set1_epi32(threshold - 1);
    let mut acc = _mm256_setzero_si256();
    let mut x = 0usize;
    while x + 16 <= w {
        let p = row.as_ptr().add(3 * x);
        let v0 = _mm256_inserti128_si256::<1>(
            _mm256_castsi128_si256(_mm_loadu_si128(p.cast())),
            _mm_loadu_si128(p.add(12).cast()),
        );
        let v1 = _mm256_inserti128_si256::<1>(
            _mm256_castsi128_si256(_mm_loadu_si128(p.add(24).cast())),
            _mm_loadu_si128(p.add(32).cast()),
        );
        let g0 = _mm256_srli_epi32::<14>(_mm256_add_epi32(
            _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_shuffle_epi8(v0, shuf_bg0), w_bg),
                _mm256_madd_epi16(_mm256_shuffle_epi8(v0, shuf_r0), w_r),
            ),
            round,
        ));
        let g1 = _mm256_srli_epi32::<14>(_mm256_add_epi32(
            _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_shuffle_epi8(v1, shuf_bg1), w_bg),
                _mm256_madd_epi16(_mm256_shuffle_epi8(v1, shuf_r1), w_r),
            ),
            round,
        ));
        acc = _mm256_sub_epi32(acc, _mm256_cmpgt_epi32(g0, v_tm1));
        acc = _mm256_sub_epi32(acc, _mm256_cmpgt_epi32(g1, v_tm1));
        x += 16;
    }
    if x + 8 <= w {
        let p = row.as_ptr().add(3 * x);
        let v = _mm256_inserti128_si256::<1>(
            _mm256_castsi128_si256(_mm_loadu_si128(p.cast())),
            _mm_loadu_si128(p.add(8).cast()),
        );
        let g = _mm256_srli_epi32::<14>(_mm256_add_epi32(
            _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_shuffle_epi8(v, shuf_bg1), w_bg),
                _mm256_madd_epi16(_mm256_shuffle_epi8(v, shuf_r1), w_r),
            ),
            round,
        ));
        acc = _mm256_sub_epi32(acc, _mm256_cmpgt_epi32(g, v_tm1));
        x += 8;
    }
    let mut lanes = [0i32; 8];
    _mm256_storeu_si256(lanes.as_mut_ptr().cast(), acc);
    let mut count = lanes.iter().map(|&v| v as usize).sum::<usize>();
    for p in row[3 * x..].as_chunks::<3>().0 {
        let g = (1868 * p[0] as i32 + 9617 * p[1] as i32 + 4899 * p[2] as i32 + 8192) >> 14;
        count += usize::from(g >= threshold);
    }
    count
}

#[inline]
fn count_bright_gray_cv_row(row: &[u8], threshold: i32, avx2: bool) -> usize {
    let w = row.len() / 3;
    #[cfg(target_arch = "x86_64")]
    if avx2 && is_x86_feature_detected!("avx2") && (8..=(1 << 28)).contains(&w) {
        // SAFETY: AVX2 support and slice bounds verified (`row.len() >= w * 3`, no i32 overflow).
        return unsafe { count_bright_gray_cv_row_avx2(&row[..w * 3], threshold) };
    }
    let _ = avx2;
    let mut count = 0usize;
    for p in row[..w * 3].as_chunks::<3>().0 {
        let g = (1868 * p[0] as i32 + 9617 * p[1] as i32 + 4899 * p[2] as i32 + 8192) >> 14;
        count += usize::from(g >= threshold);
    }
    count
}

fn encode_png(pixels: &[u8], w: u32, h: u32, color: ExtendedColorType) -> Result<Vec<u8>> {
    let mut png = Vec::new();
    PngEncoder::new(&mut png)
        .write_image(pixels, w, h, color)
        .map_err(|e| e.to_string())?;
    Ok(png)
}

pub(super) fn glyph_png(glyph: &GrayImage) -> Result<Vec<u8>> {
    encode_png(glyph, glyph.width(), glyph.height(), ExtendedColorType::L8)
}

fn decode_mat(bytes: &[u8], mode: i32) -> Result<Mat> {
    let src = Mat::from_slice(bytes).map_err(|e| e.to_string())?;
    let decoded = imgcodecs::imdecode(&src, mode).map_err(|e| e.to_string())?;
    if decoded.empty() {
        return Err("图像解码失败".into());
    }
    Ok(decoded)
}

/// Maps recognition rows back to the captured client. WeChat's toolbar and the
/// game canvas can resize independently. Both intervals use pixel-edge coordinates.
#[derive(Clone, Copy)]
pub(crate) struct CaptureRows {
    source: usize,
    destination: usize,
    source_top: usize,
    destination_top: usize,
    outline_cleaned: bool,
}

impl CaptureRows {
    pub(crate) fn outline_cleaned(self) -> bool {
        self.outline_cleaned
    }

    pub(crate) fn board_scale(self) -> f64 {
        (self.source - self.source_top) as f64 / (self.destination - self.destination_top) as f64
    }

    pub(crate) fn capture_y(self, y: f64) -> f64 {
        if y < self.destination_top as f64 && self.destination_top > 0 {
            return y * self.source_top as f64 / self.destination_top as f64;
        }
        self.source_top as f64 + (y - self.destination_top as f64) * self.board_scale()
    }

    pub(crate) fn fraction(self, y: f64) -> f64 {
        self.capture_y(y) / self.source as f64
    }
}

impl Frame {
    pub(crate) fn background_band(&self) -> usize {
        (0.03 * self.width as f64).round_ties_even().max(3.) as usize
    }

    pub(crate) fn capture_outline(&self) -> Option<[usize; 4]> {
        let (w, h) = (self.width, self.height);
        if w == 0 || h == 0 || !self.valid() {
            return None;
        }
        let pixels = self.bgr.as_chunks::<3>().0;
        let v_edge = |right: bool| {
            let col_from_edge = |i| if right { w - 1 - i } else { i };
            let mid = h / 2;
            let corner = 3.min((h - 1) / 2);
            let x0 = col_from_edge(0);
            let color = pixels[mid * w + x0];
            if pixels[corner * w + x0] != color || pixels[(h - 1 - corner) * w + x0] != color {
                return 0;
            }
            // A full-height border can occupy most of a background sample.
            (0..w.min(self.background_band() + 1))
                .find(|&i| {
                    let x = col_from_edge(i);
                    (corner..h - corner).any(|y| pixels[y * w + x] != color)
                })
                .unwrap_or(0)
        };
        fn h_edge(
            pixels: &[[u8; 3]],
            w: usize,
            h: usize,
            row_from_edge: impl Fn(usize) -> usize,
        ) -> usize {
            let mid = w / 2;
            let corner = 3.min((w - 1) / 2);
            let y0 = row_from_edge(0);
            let row0 = &pixels[y0 * w..(y0 + 1) * w];
            let color = row0[mid];
            if row0[corner] != color || row0[w - 1 - corner] != color {
                return 0;
            }
            (0..h.min(4))
                .find(|&i| {
                    let y = row_from_edge(i);
                    pixels[y * w + corner..y * w + (w - corner)]
                        .iter()
                        .any(|&p| p != color)
                })
                .unwrap_or(0)
        }
        let left = v_edge(false);
        let right = v_edge(true);
        let top = h_edge(pixels, w, h, |i| i);
        let bottom = h_edge(pixels, w, h, |i| h - 1 - i);
        if left + right + top + bottom == 0 || left + right >= w || top + bottom >= h {
            return None;
        }
        Some([left, right, top, bottom])
    }

    pub(crate) fn clean_capture_outline_into(&self, [left, right, top, bottom]: [usize; 4], out: &mut Self) {
        let (w, h) = (self.width, self.height);
        out.width = w;
        out.height = h;
        out.bgr.clear();
        out.bgr.extend_from_slice(&self.bgr);
        let rows = out.bgr.as_chunks_mut::<3>().0;
        if left + right > 0 {
            for row in rows[top * w..(h - bottom) * w].chunks_exact_mut(w) {
                let (prefix, rest) = row.split_at_mut(left);
                let (inside, suffix) = rest.split_at_mut(w - left - right);
                prefix.fill(inside[0]);
                suffix.fill(inside[inside.len() - 1]);
            }
        }
        for y in 0..top {
            rows.copy_within(top * w..(top + 1) * w, y * w);
        }
        for y in h - bottom..h {
            rows.copy_within((h - bottom - 1) * w..(h - bottom) * w, y * w);
        }
    }

    fn toolbar_end(&self) -> Option<usize> {
        // The left-middle of the white WeChat toolbar is clear of its title and buttons.
        // Require both the white band and a common transition into the canvas.
        let probes = [15, 22, 29, 36].map(|percent| self.width * percent / 100);
        let band = |y: usize, white: bool| {
            probes.iter().all(|&x| {
                let i = (y * self.width + x) * 3;
                self.bgr[i..i + 3].iter().all(|&v| v >= 250) == white
            })
        };
        let start = (1..self.height / 20).find(|&y| band(y, true))?;
        let end = (start + 1..self.height / 4).find(|&y| !band(y, true))?;
        if end - start < 8 || !(end..end + 3).all(|y| band(y, false)) {
            return None;
        }
        // A white sky alone is not window chrome. Look for the dark title/controls.
        (start + (end - start) / 4..end - (end - start) / 4)
            .any(|y| {
                let row =
                    &self.bgr[(y * self.width + self.width / 2) * 3..(y + 1) * self.width * 3];
                row.as_chunks::<3>()
                    .0
                    .iter()
                    .any(|p| p.iter().all(|&v| v < 90))
            })
            .then_some(end)
    }

    pub(crate) fn resized_for_recognition_into(
        &self,
        cfg: &Config,
        clean_scratch: &mut Self,
        out: &mut Self,
    ) -> Result<(bool, CaptureRows)> {
        let (width, height) = (
            cfg.i("window_ref_width") as usize,
            cfg.i("window_ref_height") as usize,
        );
        if !self.valid() || width == 0 || height == 0 {
            return Err("截图像素无效".into());
        }
        let tolerance = cfg.i("window_size_tol_px") as usize;
        let mut rows = CaptureRows {
            source: self.height,
            destination: self.height,
            source_top: 0,
            destination_top: 0,
            outline_cleaned: false,
        };
        if self.width.abs_diff(width) <= tolerance && self.height.abs_diff(height) <= tolerance {
            return Ok((false, rows));
        }
        let source = if let Some(outline) = self.capture_outline() {
            self.clean_capture_outline_into(outline, clean_scratch);
            &*clean_scratch
        } else {
            self
        };
        rows.outline_cleaned = true;
        rows.destination = height;
        // In the retained 553 × 1050 clients the first canvas row is 64–66.
        // Keep a proportional capture intact when its boundary fits that range.
        let unit = height as f64 / 1050.;
        let scaled_y = height as f64 / self.height as f64;
        if let Some(top) = source.toolbar_end() {
            let projected = top as f64 * scaled_y;
            let reference = projected.clamp(64. * unit, 66. * unit);
            if (projected - reference).abs() > scaled_y.max(1.) {
                let boundary = (top as f64).clamp(64. * unit, 66. * unit).round() as usize;
                if (1..height).contains(&boundary) {
                    rows.source_top = top;
                    rows.destination_top = boundary;
                }
            }
        }
        let len = width
            .checked_mul(height)
            .and_then(|n| n.checked_mul(3))
            .ok_or("目标尺寸过大")?;
        out.width = width;
        out.height = height;
        out.bgr.resize(len, 0);
        let mut resize = || -> opencv::Result<()> {
            let src = crate::template::bgr(source)?;
            let mut dst = Mat::new_rows_cols_with_bytes_mut::<Vec3b>(
                height as i32,
                width as i32,
                &mut out.bgr,
            )?;
            for (sy, sh, dy, dh) in [
                (0, rows.source_top, 0, rows.destination_top),
                (
                    rows.source_top,
                    self.height - rows.source_top,
                    rows.destination_top,
                    height - rows.destination_top,
                ),
            ] {
                if dh == 0 {
                    continue;
                }
                let from = Mat::roi(&src, Rect::new(0, sy as i32, self.width as i32, sh as i32))?;
                let mut to =
                    Mat::roi_mut(&mut dst, Rect::new(0, dy as i32, width as i32, dh as i32))?;
                let interp = if width <= self.width && dh <= sh {
                    imgproc::INTER_AREA
                } else {
                    imgproc::INTER_LINEAR
                };
                imgproc::resize(
                    &from,
                    &mut to,
                    Size::new(width as i32, dh as i32),
                    0.,
                    0.,
                    interp,
                )?;
            }
            Ok(())
        };
        resize().map_err(|e| e.to_string())?;
        Ok((true, rows))
    }

    pub(crate) fn resized_for_recognition(
        &self,
        cfg: &Config,
    ) -> Result<(Option<Self>, CaptureRows)> {
        let mut clean = Self::default();
        let mut out = Self::default();
        let (resized, rows) = self.resized_for_recognition_into(cfg, &mut clean, &mut out)?;
        Ok((resized.then_some(out), rows))
    }

    pub(crate) fn mapped_for_recognition(self, cfg: &Config) -> Result<(Self, CaptureRows)> {
        let (resized, rows) = self.resized_for_recognition(cfg)?;
        Ok((resized.unwrap_or(self), rows))
    }

    pub(crate) fn for_recognition(self, cfg: &Config) -> Result<Self> {
        Ok(self.mapped_for_recognition(cfg)?.0)
    }
    pub fn read(path: &Path) -> Result<Self> {
        let fail = |e: String| format!("{}: {e}", path.display());
        let bytes = fs::read(path).map_err(|e| fail(e.to_string()))?;
        if !bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
            let decoded = decode_mat(&bytes, imgcodecs::IMREAD_COLOR).map_err(fail)?;
            return Ok(Self {
                width: decoded.cols() as usize,
                height: decoded.rows() as usize,
                bgr: decoded
                    .data_bytes()
                    .map_err(|e| fail(e.to_string()))?
                    .to_vec(),
            });
        }
        let reader = ImageReader::with_format(std::io::Cursor::new(bytes), image::ImageFormat::Png);
        let mut decoder = reader.into_decoder().map_err(|e| fail(e.to_string()))?;
        let orientation = decoder.orientation().map_err(|e| fail(e.to_string()))?;
        let mut decoded = DynamicImage::from_decoder(decoder).map_err(|e| fail(e.to_string()))?;
        decoded.apply_orientation(orientation);
        let (width, height) = (decoded.width() as usize, decoded.height() as usize);
        let mut bgr = if decoded.color().bits_per_pixel()
            / u16::from(decoded.color().channel_count())
            == 16
        {
            decoded
                .into_rgb16()
                .into_raw()
                .into_iter()
                .map(|v| (v >> 8) as u8)
                .collect()
        } else {
            decoded.into_rgb8().into_raw()
        };
        for pixel in bgr.as_chunks_mut::<3>().0 {
            pixel.swap(0, 2)
        }
        Ok(Self { width, height, bgr })
    }
    pub fn write(&self, path: &Path) -> Result<()> {
        if !self.valid() {
            return Err("PNG 编码失败".into());
        }
        let mut rgb = self.bgr.clone();
        for p in rgb.as_chunks_mut::<3>().0 {
            p.swap(0, 2)
        }
        fs::write(
            path,
            encode_png(
                &rgb,
                self.width as u32,
                self.height as u32,
                ExtendedColorType::Rgb8,
            )?,
        )
        .map_err(|e| e.to_string())
    }
    pub fn motion_sample(&self, cfg: &Config) -> Result<Vec<u8>> {
        let mut out = Vec::with_capacity(96 * 176);
        self.motion_sample_into(cfg, &mut out)?;
        Ok(out)
    }
    pub(crate) fn motion_sample_into(&self, cfg: &Config, out: &mut Vec<u8>) -> Result<()> {
        const DST_W: usize = 96;
        const DST_H: usize = 176;
        let top = (cfg.f("top_bar_ratio") * self.height as f64).round_ties_even() as isize;
        if !self.valid() || !(0..self.height as isize).contains(&top) {
            return Err("无法计算画面变化".into());
        }
        let src_w = self.width;
        let src_h = self.height - top as usize;
        if src_w < DST_W || src_h < DST_H {
            let sample = || -> opencv::Result<Vec<u8>> {
                let src = crate::template::bgr(self)?;
                let roi = Mat::roi(
                    &src,
                    Rect::new(0, top as i32, src.cols(), src.rows() - top as i32),
                )?;
                let mut mono = Mat::default();
                imgproc::cvt_color_def(&roi, &mut mono, imgproc::COLOR_BGR2GRAY)?;
                let mut small = Mat::default();
                imgproc::resize(
                    &mono,
                    &mut small,
                    Size::new(DST_W as i32, DST_H as i32),
                    0.,
                    0.,
                    imgproc::INTER_AREA,
                )?;
                Ok(small.data_bytes()?.to_vec())
            };
            let bytes = sample().map_err(|e| e.to_string())?;
            out.clear();
            out.extend_from_slice(&bytes);
            return Ok(());
        }
        // Vertical-first fused AVX2 BGR->gray + INTER_AREA box filter (src_w >= 96, src_h >= 176).
        let scale_x = src_w as f64 / DST_W as f64;
        let scale_y = src_h as f64 / DST_H as f64;
        let inv_area = (1.0 / (scale_x * scale_y)) as f32;
        let mut x_spans = [(0usize, 0usize, 0.0f32, 0.0f32); DST_W];
        for (dx, span) in x_spans.iter_mut().enumerate() {
            let fx0 = dx as f64 * scale_x;
            let fx1 = (dx + 1) as f64 * scale_x;
            let sx0 = fx0.floor() as usize;
            let sx1 = (fx1.ceil() as usize).min(src_w);
            let wl = if sx0 + 1 >= sx1 {
                (fx1 - fx0) as f32
            } else {
                ((sx0 + 1) as f64 - fx0) as f32
            };
            let wr = if sx0 + 1 >= sx1 {
                0.0
            } else {
                (fx1 - (sx1 - 1) as f64) as f32
            };
            *span = (sx0, sx1, wl, wr);
        }
        #[cfg(target_arch = "x86_64")]
        let avx2 = is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let avx2 = false;
        const STACK_W: usize = 1024;
        let mut stack_int = [0u32; STACK_W];
        let mut stack_a = [0u8; STACK_W];
        let mut stack_b = [0u8; STACK_W];
        let mut stack_f32 = [0.0f32; STACK_W];
        let mut heap_int = Vec::new();
        let mut heap_a = Vec::new();
        let mut heap_b = Vec::new();
        let mut heap_f32 = Vec::new();
        let (v_int, mut buf_a, mut buf_b, v_f32): (&mut [u32], &mut [u8], &mut [u8], &mut [f32]) =
            if src_w <= STACK_W {
                (
                    &mut stack_int[..src_w],
                    &mut stack_a[..src_w],
                    &mut stack_b[..src_w],
                    &mut stack_f32[..src_w],
                )
            } else {
                heap_int.resize(src_w, 0);
                heap_a.resize(src_w, 0);
                heap_b.resize(src_w, 0);
                heap_f32.resize(src_w, 0.0);
                (
                    heap_int.as_mut_slice(),
                    heap_a.as_mut_slice(),
                    heap_b.as_mut_slice(),
                    heap_f32.as_mut_slice(),
                )
            };
        let row_bytes = src_w * 3;
        let base_y = top as usize;
        let mut cached_sy: Option<usize> = None;
        out.resize(DST_W * DST_H, 0);
        for dy in 0..DST_H {
            let fy0 = dy as f64 * scale_y;
            let fy1 = (dy + 1) as f64 * scale_y;
            let sy0 = fy0.floor() as usize;
            let sy1 = (fy1.ceil() as usize).min(src_h);
            if sy0 + 1 >= sy1 {
                let w0 = (fy1 - fy0) as f32;
                if cached_sy != Some(sy0) {
                    let row = &self.bgr[(base_y + sy0) * row_bytes..(base_y + sy0 + 1) * row_bytes];
                    bgr_row_to_gray(row, buf_a, true, avx2);
                    cached_sy = Some(sy0);
                }
                for (&g, dst) in buf_a.iter().zip(v_f32.iter_mut()) {
                    *dst = f32::from(g) * w0;
                }
            } else {
                let wt = ((sy0 + 1) as f64 - fy0) as f32;
                let wb = (fy1 - (sy1 - 1) as f64) as f32;
                if cached_sy != Some(sy0) {
                    let row = &self.bgr[(base_y + sy0) * row_bytes..(base_y + sy0 + 1) * row_bytes];
                    bgr_row_to_gray(row, buf_a, true, avx2);
                }
                v_int.fill(0);
                for sy in (sy0 + 1)..(sy1 - 1) {
                    let row = &self.bgr[(base_y + sy) * row_bytes..(base_y + sy + 1) * row_bytes];
                    bgr_row_add_gray_cv_u32(row, v_int, avx2);
                }
                let bot_sy = sy1 - 1;
                let bot_row =
                    &self.bgr[(base_y + bot_sy) * row_bytes..(base_y + bot_sy + 1) * row_bytes];
                bgr_row_to_gray(bot_row, buf_b, true, avx2);
                blend_vertical(v_int, buf_a, wt, buf_b, wb, v_f32, avx2);
                std::mem::swap(&mut buf_a, &mut buf_b);
                cached_sy = Some(bot_sy);
            }
            let out_row = &mut out[dy * DST_W..(dy + 1) * DST_W];
            for (dst, &(sx0, sx1, wl, wr)) in out_row.iter_mut().zip(&x_spans) {
                let h = if sx0 + 1 >= sx1 {
                    v_f32[sx0] * wl
                } else {
                    let mut mid = 0.0f32;
                    for &v in &v_f32[sx0 + 1..sx1 - 1] {
                        mid += v;
                    }
                    v_f32[sx0] * wl + mid + v_f32[sx1 - 1] * wr
                };
                *dst = (h * inv_area).round_ties_even().clamp(0.0, 255.0) as u8;
            }
        }
        Ok(())
    }
    pub fn has_dark_center(&self, cfg: &Config) -> bool {
        if !self.valid() {
            return false;
        }
        let y_range = self.height / 4..self.height.saturating_mul(65) / 100;
        let x_range = self.width.saturating_mul(15) / 100..self.width.saturating_mul(85) / 100;
        let total = y_range.len() * x_range.len();
        if total == 0 {
            return false;
        }
        let max_bright = (15 * total - 1) / 100;
        let threshold = cfg.f("modal_dark_threshold") as i32;
        if threshold <= 0 {
            return false;
        }
        if threshold > 255 {
            return true;
        }
        #[cfg(target_arch = "x86_64")]
        let avx2 = is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let avx2 = false;
        let mut bright = 0usize;
        let row_bytes = self.width * 3;
        let x0 = x_range.start * 3;
        let x1 = x_range.end * 3;
        for y in y_range {
            bright += count_bright_gray_cv_row(
                &self.bgr[y * row_bytes + x0..y * row_bytes + x1],
                threshold,
                avx2,
            );
            if bright > max_bright {
                return false;
            }
        }
        true
    }
    pub fn shift(&self, after: &Frame, min_response: f64) -> Option<(f64, f64)> {
        if !self.valid()
            || !after.valid()
            || (self.width, self.height) != (after.width, after.height)
            || self.width < 2
            || self.height < 2
        {
            return None;
        }
        let grid = Fourier::new(self.width, self.height);
        let hann = |n: usize| {
            (0..n)
                .map(|i| {
                    (0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / (n - 1) as f64).cos()).sqrt()
                        as f32
                })
                .collect::<Vec<_>>()
        };
        let wx = hann(self.width);
        let wy = hann(self.height);
        let spectrum = |f: &Frame| {
            grid.spectrum(f.width, f.height, |x, y| {
                f32::from(gray(&f.bgr[(y * f.width + x) * 3..])) * wx[x] * wy[y]
            })
        };
        let mut cross = spectrum(self);
        for (a, b) in cross.iter_mut().zip(spectrum(after)) {
            let p = *a * b.conj();
            let mag = p.norm();
            *a = p * (mag / (mag * mag + f32::EPSILON));
        }
        grid.transform(&mut cross, true);
        let (w, h) = (grid.width, grid.height);
        let shifted = |x: usize, y: usize| {
            cross[((y + h.div_ceil(2)) % h) * w + (x + w.div_ceil(2)) % w].re as f64
        };
        let mut peak = (0, 0);
        let mut max = f64::NEG_INFINITY;
        for y in 0..h {
            for x in 0..w {
                let v = shifted(x, y);
                if v > max {
                    max = v;
                    peak = (x, y);
                }
            }
        }
        let (mut sx, mut sy, mut sum) = (0., 0., 0.);
        for y in peak.1.saturating_sub(2)..=(peak.1 + 2).min(h - 1) {
            for x in peak.0.saturating_sub(2)..=(peak.0 + 2).min(w - 1) {
                let v = shifted(x, y);
                sum += v;
                sx += x as f64 * v;
                sy += y as f64 * v;
            }
        }
        (sum / (w * h) as f64 >= min_response).then(|| {
            (
                w as f64 * 0.5 - sx / (sum + f64::EPSILON),
                h as f64 * 0.5 - sy / (sum + f64::EPSILON),
            )
        })
    }
}

fn transpose_blocked(src: &[Complex32], dst: &mut [Complex32], rows: usize, cols: usize) {
    const BLOCK: usize = 32;
    assert_eq!(src.len(), rows * cols);
    assert_eq!(dst.len(), rows * cols);
    for r0 in (0..rows).step_by(BLOCK) {
        let r1 = (r0 + BLOCK).min(rows);
        for c0 in (0..cols).step_by(BLOCK) {
            let c1 = (c0 + BLOCK).min(cols);
            for r in r0..r1 {
                let src_row = &src[r * cols..];
                for c in c0..c1 {
                    dst[c * rows + r] = src_row[c];
                }
            }
        }
    }
}

struct Fourier {
    width: usize,
    height: usize,
    rows: [Arc<dyn Fft<f32>>; 2],
    columns: [Arc<dyn Fft<f32>>; 2],
}
impl Fourier {
    fn new(w: usize, h: usize) -> Self {
        fn optimal(n: usize) -> usize {
            (n..)
                .find(|&size| {
                    let mut k = size;
                    for p in [2, 3, 5] {
                        while k.is_multiple_of(p) {
                            k /= p
                        }
                    }
                    k == 1
                })
                .unwrap()
        }
        let (width, height) = (optimal(w), optimal(h));
        let mut p = FftPlanner::new();
        Self {
            width,
            height,
            rows: [p.plan_fft_forward(width), p.plan_fft_inverse(width)],
            columns: [p.plan_fft_forward(height), p.plan_fft_inverse(height)],
        }
    }
    fn scratch_len(&self) -> usize {
        self.rows
            .iter()
            .chain(self.columns.iter())
            .map(|fft| fft.get_inplace_scratch_len())
            .max()
            .unwrap_or(0)
    }
    fn transform_forward_transposed(
        &self,
        data: &mut [Complex32],
        transposed: &mut [Complex32],
        scratch: &mut [Complex32],
    ) {
        self.rows[0].process_with_scratch(data, scratch);
        transpose_blocked(data, transposed, self.height, self.width);
        self.columns[0].process_with_scratch(transposed, scratch);
    }
    fn transform_with_buffers(
        &self,
        data: &mut [Complex32],
        transposed: &mut [Complex32],
        scratch: &mut [Complex32],
        inverse: bool,
    ) {
        let row = &self.rows[inverse as usize];
        let col = &self.columns[inverse as usize];
        row.process_with_scratch(data, scratch);
        transpose_blocked(data, transposed, self.height, self.width);
        col.process_with_scratch(transposed, scratch);
        transpose_blocked(transposed, data, self.width, self.height);
    }
    fn transform(&self, data: &mut [Complex32], inverse: bool) {
        let mut transposed = vec![Complex32::default(); self.width * self.height];
        let mut scratch = vec![Complex32::default(); self.scratch_len()];
        self.transform_with_buffers(data, &mut transposed, &mut scratch, inverse);
    }
    fn fill_grid(
        &self,
        w: usize,
        h: usize,
        data: &mut [Complex32],
        mut value: impl FnMut(usize, usize) -> f32,
    ) {
        data.fill(Complex32::default());
        for (y, row) in data.chunks_exact_mut(self.width).take(h).enumerate() {
            for (x, p) in row.iter_mut().take(w).enumerate() {
                p.re = value(x, y);
            }
        }
    }
    fn spectrum(
        &self,
        w: usize,
        h: usize,
        value: impl FnMut(usize, usize) -> f32,
    ) -> Vec<Complex32> {
        let mut data = vec![Complex32::default(); self.width * self.height];
        self.fill_grid(w, h, &mut data, value);
        self.transform(&mut data, false);
        data
    }
}

pub(super) fn segment_glyphs(
    frame: &Frame,
    [l, t, r, b]: [usize; 4],
) -> opencv::Result<Vec<GrayImage>> {
    let src = crate::template::bgr(frame)?;
    let roi = Mat::roi(
        &src,
        Rect::new(l as i32, t as i32, (r - l) as i32, (b - t) as i32),
    )?;
    let mut mono = Mat::default();
    imgproc::cvt_color_def(&roi, &mut mono, imgproc::COLOR_BGR2GRAY)?;
    let mut binary = Mat::default();
    imgproc::threshold(
        &mono,
        &mut binary,
        0.,
        255.,
        imgproc::THRESH_BINARY_INV | imgproc::THRESH_OTSU,
    )?;
    let mut closed = Mat::default();
    imgproc::morphology_ex_def(&binary, &mut closed, imgproc::MORPH_CLOSE, &Mat::default())?;
    let mut stats = Mat::default();
    imgproc::connected_components_with_stats(
        &closed,
        &mut Mat::default(),
        &mut stats,
        &mut Mat::default(),
        8,
        core::CV_32S,
    )?;
    let min_height = 6.max((0.35 * (b - t) as f64) as i32);
    let mut boxes: Vec<_> = stats
        .data_typed::<i32>()?
        .as_chunks::<5>()
        .0
        .iter()
        .skip(1)
        .filter(|s| s[3] >= min_height && s[4] >= 25)
        .map(|s| Rect::new(s[0], s[1], s[2], s[3]))
        .collect();
    boxes.sort_by_key(|s| s.x);
    let stride = r - l;
    let pixels = closed.data_bytes()?;
    Ok(boxes
        .into_iter()
        .map(|rect| {
            GrayImage::from_fn(rect.width as u32, rect.height as u32, |x, y| {
                image::Luma([
                    pixels[(rect.y as usize + y as usize) * stride + rect.x as usize + x as usize]
                ])
            })
        })
        .collect())
}

pub(super) fn glyph_feature(glyph: &GrayImage) -> opencv::Result<Vec<f32>> {
    let (w, h) = (glyph.width(), glyph.height());
    // Fit both axes: a full-width panel edge must stay a strip in the digit feature.
    let scale = (24. / f64::from(w)).min(32. / f64::from(h));
    let width = (f64::from(w) * scale).round_ties_even().max(1.) as usize;
    let height = (f64::from(h) * scale).round_ties_even().max(1.) as usize;
    let raw = Mat::new_rows_cols_with_data(h as i32, w as i32, glyph.as_raw())?;
    let mut scaled = Mat::default();
    imgproc::resize(
        &raw,
        &mut scaled,
        Size::new(width as i32, height as i32),
        0.,
        0.,
        imgproc::INTER_AREA,
    )?;
    let mut out = vec![0.; 24 * 32];
    for (src, row) in scaled
        .data_bytes()?
        .chunks_exact(width)
        .zip(out.as_chunks_mut::<24>().0.iter_mut().skip((32 - height) / 2))
    {
        for (&p, v) in src.iter().zip(&mut row[(24 - width) / 2..]) {
            *v = f32::from(p) / 255.
        }
    }
    Ok(out)
}
fn normalized(glyph: &GrayImage) -> opencv::Result<Vec<f32>> {
    let mut v = glyph_feature(glyph)?;
    let length = v.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt() + 1e-6;
    for x in &mut v {
        *x = (*x as f64 / length) as f32
    }
    Ok(v)
}

#[derive(Clone, Copy)]
struct Dispatch {
    func: *const (),
    items: *mut u8,
    count: usize,
    call: unsafe fn(*const (), *mut u8, usize),
}

// SAFETY: `WorkPool::for_each_mut` enforces `F: Sync`, `T: Send`, disjoint per-index access,
// and blocks until every worker finishes before returning or resuming any panic.
unsafe impl Send for Dispatch {}

struct PoolState {
    shutdown: bool,
    panic: Option<Box<dyn Any + Send>>,
}

#[repr(align(64))]
struct WorkerSlot {
    ready_gen: AtomicU64,
    sleeping: AtomicBool,
    dispatch: UnsafeCell<Option<Dispatch>>,
}

struct PoolShared {
    /// Each slot is written solely under `WorkPool::dispatch_lock` while the worker is idle
    /// (`remaining == 0`), published via `slot.ready_gen` (`SeqCst`), and read strictly before
    /// `remaining.fetch_sub(1, SeqCst)`.
    slots: Vec<WorkerSlot>,
    remaining: AtomicUsize,
    main_waiting: AtomicBool,
    has_panic: AtomicBool,
    shutdown_flag: AtomicBool,
    state: Mutex<PoolState>,
    cvar_work: Condvar,
    cvar_done: Condvar,
}

// SAFETY: Each `WorkerSlot::dispatch` follows strict single-writer / single-reader phase
// separation enforced by `dispatch_lock` and the `ready_gen` -> `remaining` happens-before barrier.
unsafe impl Sync for PoolShared {}

/// Persistent lock-free-fast-path thread pool shared by `Screen`, `Masks`, and `Skin`
/// (joined deterministically on Drop).
pub(crate) struct WorkPool {
    dispatch_lock: Mutex<()>,
    shared: Arc<PoolShared>,
    workers: Vec<JoinHandle<()>>,
}

impl WorkPool {
    pub(crate) fn new(n_workers: usize) -> Self {
        let slots = (0..n_workers)
            .map(|_| WorkerSlot {
                ready_gen: AtomicU64::new(0),
                sleeping: AtomicBool::new(false),
                dispatch: UnsafeCell::new(None),
            })
            .collect();
        let shared = Arc::new(PoolShared {
            slots,
            remaining: AtomicUsize::new(0),
            main_waiting: AtomicBool::new(false),
            has_panic: AtomicBool::new(false),
            shutdown_flag: AtomicBool::new(false),
            state: Mutex::new(PoolState {
                shutdown: false,
                panic: None,
            }),
            cvar_work: Condvar::new(),
            cvar_done: Condvar::new(),
        });
        let mut workers = Vec::with_capacity(n_workers);
        for worker_idx in 0..n_workers {
            let shared = Arc::clone(&shared);
            let worker = thread::Builder::new().spawn(move || {
                let slot = &shared.slots[worker_idx];
                let mut seen_gen = 0u64;
                loop {
                    // Short spin (~5 us) bridges immediate phase transitions without triggering
                    // hybrid-CPU low-IPC E-core demotion, while keeping idle CPU at 0%.
                    let mut gen = slot.ready_gen.load(Ordering::Acquire);
                    if gen == seen_gen && !shared.shutdown_flag.load(Ordering::Acquire) {
                        for _ in 0..128 {
                            std::hint::spin_loop();
                            gen = slot.ready_gen.load(Ordering::Acquire);
                            if gen != seen_gen || shared.shutdown_flag.load(Ordering::Acquire) {
                                break;
                            }
                        }
                    }
                    if gen == seen_gen {
                        if shared.shutdown_flag.load(Ordering::Acquire) {
                            return;
                        }
                        let mut st = shared.state.lock().unwrap_or_else(|e| e.into_inner());
                        slot.sleeping.store(true, Ordering::SeqCst);
                        while !st.shutdown {
                            gen = slot.ready_gen.load(Ordering::SeqCst);
                            if gen != seen_gen {
                                break;
                            }
                            st = shared
                                .cvar_work
                                .wait(st)
                                .unwrap_or_else(|e| e.into_inner());
                        }
                        slot.sleeping.store(false, Ordering::SeqCst);
                        if st.shutdown {
                            return;
                        }
                    } else if shared.shutdown_flag.load(Ordering::Acquire) {
                        return;
                    }
                    seen_gen = gen;
                    // SAFETY: `slot.ready_gen` Acquire/SeqCst synchronizes-with writer's SeqCst store;
                    // writer will not mutate this slot until `remaining` reaches 0 below.
                    let dispatch = unsafe { *slot.dispatch.get() };
                    if let Some(d) = dispatch {
                        let idx = worker_idx + 1;
                        if idx < d.count {
                            let res = catch_unwind(AssertUnwindSafe(|| unsafe {
                                (d.call)(d.func, d.items, idx);
                            }));
                            if let Err(payload) = res {
                                let mut st =
                                    shared.state.lock().unwrap_or_else(|e| e.into_inner());
                                if st.panic.is_none() {
                                    st.panic = Some(payload);
                                }
                                shared.has_panic.store(true, Ordering::Release);
                            }
                        }
                    }
                    if shared.remaining.fetch_sub(1, Ordering::SeqCst) == 1
                        && shared.main_waiting.load(Ordering::SeqCst)
                    {
                        let _st = shared.state.lock().unwrap_or_else(|e| e.into_inner());
                        shared.cvar_done.notify_one();
                    }
                }
            });
            match worker {
                Ok(handle) => workers.push(handle),
                Err(_) => break,
            }
        }
        Self {
            dispatch_lock: Mutex::new(()),
            shared,
            workers,
        }
    }

    pub(crate) fn max_threads(&self) -> usize {
        self.workers.len() + 1
    }

    pub(crate) fn for_each_mut<T: Send, F: Fn(usize, &mut T) + Sync>(&self, items: &mut [T], f: F) {
        if items.len() <= 1 || self.workers.is_empty() {
            for (idx, item) in items.iter_mut().enumerate() {
                f(idx, item);
            }
            return;
        }
        let max = self.workers.len() + 1;
        let _serial = self.dispatch_lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut offset = 0;
        while offset < items.len() {
            let end = (offset + max).min(items.len());
            self.dispatch_batch(&mut items[offset..end], offset, &f);
            offset = end;
        }
    }

    fn dispatch_batch<T: Send, F: Fn(usize, &mut T) + Sync>(
        &self,
        items: &mut [T],
        base: usize,
        f: &F,
    ) {
        if items.len() <= 1 {
            if let Some(item) = items.first_mut() {
                f(base, item);
            }
            return;
        }
        struct Env<'a, F> {
            f: &'a F,
            base: usize,
        }
        let env = Env { f, base };
        unsafe fn invoke<T, F: Fn(usize, &mut T) + Sync>(
            func: *const (),
            items: *mut u8,
            idx: usize,
        ) {
            // SAFETY: `func` points to a live `Env<F>` (`F: Sync`), `items` points to a disjoint `&mut T` slot.
            let env = unsafe { &*(func as *const Env<'_, F>) };
            let item = unsafe { &mut *(items as *mut T).add(idx) };
            (env.f)(env.base + idx, item);
        }
        let active_workers = items.len() - 1;
        let dispatch = Dispatch {
            func: (&env as *const Env<'_, F>) as *const (),
            items: items.as_mut_ptr() as *mut u8,
            count: items.len(),
            call: invoke::<T, F>,
        };
        self.shared.has_panic.store(false, Ordering::Relaxed);
        self.shared.remaining.store(active_workers, Ordering::Relaxed);
        let mut any_sleeping = false;
        for slot in &self.shared.slots[..active_workers] {
            // SAFETY: `dispatch_lock` serializes callers and previous batch completed with `remaining == 0`.
            unsafe {
                *slot.dispatch.get() = Some(dispatch);
            }
            let next_gen = slot.ready_gen.load(Ordering::Relaxed).wrapping_add(1);
            slot.ready_gen.store(next_gen, Ordering::SeqCst);
            if slot.sleeping.load(Ordering::SeqCst) {
                any_sleeping = true;
            }
        }
        if any_sleeping {
            let _st = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            self.shared.cvar_work.notify_all();
        }
        let main_res = catch_unwind(AssertUnwindSafe(|| f(base, &mut items[0])));
        if self.shared.remaining.load(Ordering::Acquire) > 0 {
            for _ in 0..32 {
                std::hint::spin_loop();
                if self.shared.remaining.load(Ordering::Acquire) == 0 {
                    break;
                }
            }
            if self.shared.remaining.load(Ordering::Acquire) > 0 {
                let mut st = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
                self.shared.main_waiting.store(true, Ordering::SeqCst);
                while self.shared.remaining.load(Ordering::SeqCst) > 0 {
                    st = self
                        .shared
                        .cvar_done
                        .wait(st)
                        .unwrap_or_else(|e| e.into_inner());
                }
                self.shared.main_waiting.store(false, Ordering::Relaxed);
            }
        }
        // SAFETY: `remaining == 0` (Acquire/SeqCst) guarantees all active workers finished reading `dispatch`.
        for slot in &self.shared.slots[..active_workers] {
            unsafe {
                *slot.dispatch.get() = None;
            }
        }
        let worker_panic = if self.shared.has_panic.load(Ordering::Acquire) {
            let mut st = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            st.panic.take()
        } else {
            None
        };
        if let Err(payload) = main_res {
            resume_unwind(payload);
        }
        if let Some(payload) = worker_panic {
            resume_unwind(payload);
        }
    }
}

impl Drop for WorkPool {
    fn drop(&mut self) {
        {
            let mut st = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            st.shutdown = true;
            self.shared.shutdown_flag.store(true, Ordering::SeqCst);
            self.shared.cvar_work.notify_all();
        }
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_u8_rect_avx2(
    img: &[u8],
    img_w: usize,
    x: usize,
    y: usize,
    tpl: &[u8],
    tw: usize,
    th: usize,
) -> u64 {
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_si256();
    let mut tail = 0u64;
    for ty in 0..th {
        let irow = &img[(y + ty) * img_w + x..][..tw];
        let trow = &tpl[ty * tw..][..tw];
        let mut tx = 0usize;
        while tx + 16 <= tw {
            let vi = _mm256_cvtepu8_epi16(_mm_loadu_si128(irow.as_ptr().add(tx).cast()));
            let vt = _mm256_cvtepu8_epi16(_mm_loadu_si128(trow.as_ptr().add(tx).cast()));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(vi, vt));
            tx += 16;
        }
        for (&a, &b) in irow[tx..].iter().zip(&trow[tx..]) {
            tail += u64::from(a) * u64::from(b);
        }
    }
    let mut lanes = [0i32; 8];
    _mm256_storeu_si256(lanes.as_mut_ptr().cast(), acc);
    tail + lanes.iter().map(|&v| v as u64).sum::<u64>()
}

#[allow(clippy::too_many_arguments)]
fn dot_u8_rect(
    img: &[u8],
    img_w: usize,
    x: usize,
    y: usize,
    tpl: &[u8],
    tw: usize,
    th: usize,
    avx2: bool,
) -> u64 {
    #[cfg(target_arch = "x86_64")]
    if avx2 && tw.saturating_mul(th) <= 260_000 {
        // SAFETY: AVX2 support verified by caller, slice bounds hold, and i32 lane sum cannot overflow.
        return unsafe { dot_u8_rect_avx2(img, img_w, x, y, tpl, tw, th) };
    }
    let _ = avx2;
    let mut sum = 0u64;
    for ty in 0..th {
        let irow = &img[(y + ty) * img_w + x..][..tw];
        let trow = &tpl[ty * tw..][..tw];
        for (&a, &b) in irow.iter().zip(trow) {
            sum += u64::from(a) * u64::from(b);
        }
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn bgr_row_to_gray_and_integral_u32_avx2(
    row: &[u8],
    gray: &mut [u8],
    prev_s: Option<&[u32]>,
    dst_s: &mut [u32],
    prev_s2: Option<&[u32]>,
    dst_s2: &mut [u32],
) {
    use std::arch::x86_64::*;
    let w = gray.len();
    dst_s[0] = 0;
    dst_s2[0] = 0;
    let shuf_bg0 = _mm256_setr_epi8(
        0, -1, 1, -1, 3, -1, 4, -1, 6, -1, 7, -1, 9, -1, 10, -1, //
        0, -1, 1, -1, 3, -1, 4, -1, 6, -1, 7, -1, 9, -1, 10, -1,
    );
    let shuf_r0 = _mm256_setr_epi8(
        2, -1, -1, -1, 5, -1, -1, -1, 8, -1, -1, -1, 11, -1, -1, -1, //
        2, -1, -1, -1, 5, -1, -1, -1, 8, -1, -1, -1, 11, -1, -1, -1,
    );
    let shuf_bg1 = _mm256_setr_epi8(
        0, -1, 1, -1, 3, -1, 4, -1, 6, -1, 7, -1, 9, -1, 10, -1, //
        4, -1, 5, -1, 7, -1, 8, -1, 10, -1, 11, -1, 13, -1, 14, -1,
    );
    let shuf_r1 = _mm256_setr_epi8(
        2, -1, -1, -1, 5, -1, -1, -1, 8, -1, -1, -1, 11, -1, -1, -1, //
        6, -1, -1, -1, 9, -1, -1, -1, 12, -1, -1, -1, 15, -1, -1, -1,
    );
    let w_bg = _mm256_set1_epi32((19235 << 16) | 3735);
    let w_r = _mm256_set1_epi32(9798);
    let round = _mm256_set1_epi32(16384);
    let zero = _mm256_setzero_si256();
    let mut carry_s = zero;
    let mut carry_s2 = zero;

    macro_rules! push_integral_8 {
        ($v:expr, $off:expr) => {{
            let v = $v;
            let v2 = _mm256_mullo_epi32(v, v);

            let s1 = _mm256_add_epi32(v, _mm256_slli_si256::<4>(v));
            let s2 = _mm256_add_epi32(s1, _mm256_slli_si256::<8>(s1));
            let s_lo = _mm256_shuffle_epi32::<0xFF>(s2);
            let s_cross = _mm256_inserti128_si256::<1>(zero, _mm256_castsi256_si128(s_lo));
            let ps = _mm256_add_epi32(_mm256_add_epi32(s2, s_cross), carry_s);
            let ps_hi = _mm256_permute2x128_si256::<0x11>(ps, ps);
            carry_s = _mm256_shuffle_epi32::<0xFF>(ps_hi);

            let q1 = _mm256_add_epi32(v2, _mm256_slli_si256::<4>(v2));
            let q2 = _mm256_add_epi32(q1, _mm256_slli_si256::<8>(q1));
            let q_lo = _mm256_shuffle_epi32::<0xFF>(q2);
            let q_cross = _mm256_inserti128_si256::<1>(zero, _mm256_castsi256_si128(q_lo));
            let pq = _mm256_add_epi32(_mm256_add_epi32(q2, q_cross), carry_s2);
            let pq_hi = _mm256_permute2x128_si256::<0x11>(pq, pq);
            carry_s2 = _mm256_shuffle_epi32::<0xFF>(pq_hi);

            let out_s = if let Some(p) = prev_s {
                _mm256_add_epi32(ps, _mm256_loadu_si256(p.as_ptr().add($off).cast()))
            } else {
                ps
            };
            let out_q = if let Some(p2) = prev_s2 {
                _mm256_add_epi32(pq, _mm256_loadu_si256(p2.as_ptr().add($off).cast()))
            } else {
                pq
            };
            _mm256_storeu_si256(dst_s.as_mut_ptr().add($off).cast(), out_s);
            _mm256_storeu_si256(dst_s2.as_mut_ptr().add($off).cast(), out_q);
        }};
    }

    let mut x = 0usize;
    while x + 16 <= w {
        let p = row.as_ptr().add(3 * x);
        let v0 = _mm256_inserti128_si256::<1>(
            _mm256_castsi128_si256(_mm_loadu_si128(p.cast())),
            _mm_loadu_si128(p.add(12).cast()),
        );
        let v1 = _mm256_inserti128_si256::<1>(
            _mm256_castsi128_si256(_mm_loadu_si128(p.add(24).cast())),
            _mm_loadu_si128(p.add(32).cast()),
        );
        let g0 = _mm256_srli_epi32::<15>(_mm256_add_epi32(
            _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_shuffle_epi8(v0, shuf_bg0), w_bg),
                _mm256_madd_epi16(_mm256_shuffle_epi8(v0, shuf_r0), w_r),
            ),
            round,
        ));
        let g1 = _mm256_srli_epi32::<15>(_mm256_add_epi32(
            _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_shuffle_epi8(v1, shuf_bg1), w_bg),
                _mm256_madd_epi16(_mm256_shuffle_epi8(v1, shuf_r1), w_r),
            ),
            round,
        ));
        push_integral_8!(g0, x + 1);
        push_integral_8!(g1, x + 9);
        let w01 = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packus_epi32(g0, g1));
        let bytes = _mm_packus_epi16(
            _mm256_castsi256_si128(w01),
            _mm256_extracti128_si256::<1>(w01),
        );
        _mm_storeu_si128(gray.as_mut_ptr().add(x).cast(), bytes);
        x += 16;
    }
    if x + 8 <= w {
        let p = row.as_ptr().add(3 * x);
        let v = _mm256_inserti128_si256::<1>(
            _mm256_castsi128_si256(_mm_loadu_si128(p.cast())),
            _mm_loadu_si128(p.add(8).cast()),
        );
        let g32 = _mm256_srli_epi32::<15>(_mm256_add_epi32(
            _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_shuffle_epi8(v, shuf_bg1), w_bg),
                _mm256_madd_epi16(_mm256_shuffle_epi8(v, shuf_r1), w_r),
            ),
            round,
        ));
        push_integral_8!(g32, x + 1);
        let words = _mm_packus_epi32(
            _mm256_castsi256_si128(g32),
            _mm256_extracti128_si256::<1>(g32),
        );
        let bytes = _mm_packus_epi16(words, words);
        _mm_storel_epi64(gray.as_mut_ptr().add(x).cast(), bytes);
        x += 8;
    }
    let mut rs = _mm_cvtsi128_si32(_mm256_castsi256_si128(carry_s)) as u32;
    let mut rs2 = _mm_cvtsi128_si32(_mm256_castsi256_si128(carry_s2)) as u32;
    while x < w {
        let g = gray_scalar(&row[3 * x..]);
        gray[x] = g;
        let v = u32::from(g);
        rs = rs.wrapping_add(v);
        rs2 = rs2.wrapping_add(v * v);
        dst_s[x + 1] = prev_s.map_or(rs, |p| p[x + 1].wrapping_add(rs));
        dst_s2[x + 1] = prev_s2.map_or(rs2, |p2| p2[x + 1].wrapping_add(rs2));
        x += 1;
    }
}

#[inline]
fn gray_scalar(p: &[u8]) -> u8 {
    gray(p)
}

#[inline]
fn bgr_row_to_gray_and_integral_u32(
    row: &[u8],
    gray_out: &mut [u8],
    prev_s: Option<&[u32]>,
    dst_s: &mut [u32],
    prev_s2: Option<&[u32]>,
    dst_s2: &mut [u32],
    avx2: bool,
) {
    let w = gray_out.len();
    assert!(row.len() >= w * 3 && dst_s.len() > w && dst_s2.len() > w);
    if let Some(p) = prev_s {
        assert!(p.len() > w);
    }
    if let Some(p2) = prev_s2 {
        assert!(p2.len() > w);
    }
    #[cfg(target_arch = "x86_64")]
    if avx2 && is_x86_feature_detected!("avx2") && w >= 8 {
        // SAFETY: AVX2 support and slice bounds verified above.
        unsafe {
            bgr_row_to_gray_and_integral_u32_avx2(
                &row[..w * 3],
                gray_out,
                prev_s,
                dst_s,
                prev_s2,
                dst_s2,
            );
        }
        return;
    }
    let _ = avx2;
    dst_s[0] = 0;
    dst_s2[0] = 0;
    let (mut rs, mut rs2) = (0u32, 0u32);
    for (x, (p, g_dst)) in row[..w * 3]
        .as_chunks::<3>()
        .0
        .iter()
        .zip(gray_out.iter_mut())
        .enumerate()
    {
        let g = gray(p);
        *g_dst = g;
        let v = u32::from(g);
        rs = rs.wrapping_add(v);
        rs2 = rs2.wrapping_add(v * v);
        dst_s[x + 1] = prev_s.map_or(rs, |pr| pr[x + 1].wrapping_add(rs));
        dst_s2[x + 1] = prev_s2.map_or(rs2, |pr2| pr2[x + 1].wrapping_add(rs2));
    }
}

#[inline]
fn integral_row_u64(
    gray: &[u8],
    prev_s: Option<&[u32]>,
    dst_s: &mut [u32],
    prev_s2: Option<&[u64]>,
    dst_s2: &mut [u64],
) {
    dst_s[0] = 0;
    dst_s2[0] = 0;
    let (mut rs, mut rs2) = (0u32, 0u64);
    for (x, &b) in gray.iter().enumerate() {
        let v = u32::from(b);
        rs = rs.wrapping_add(v);
        rs2 += u64::from(v * v);
        dst_s[x + 1] = prev_s.map_or(rs, |p| p[x + 1].wrapping_add(rs));
        dst_s2[x + 1] = prev_s2.map_or(rs2, |p2| p2[x + 1] + rs2);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn pack_2x2_pair_avx2(
    g0: &[u8],
    g1: &[u8],
    g2: Option<(&[u8], &[u8])>,
    dst: &mut [Complex32],
) {
    use std::arch::x86_64::*;
    let bw = dst.len();
    let ones = _mm256_set1_epi16(1);
    let c512 = _mm256_set1_ps(512.0);
    let c05 = _mm256_set1_ps(0.5);
    let zero_ps = _mm256_setzero_ps();
    let mut bx = 0usize;
    while bx + 8 <= bw {
        let px = 2 * bx;
        let a0 = _mm256_cvtepu8_epi16(_mm_loadu_si128(g0.as_ptr().add(px).cast()));
        let a1 = _mm256_cvtepu8_epi16(_mm_loadu_si128(g1.as_ptr().add(px).cast()));
        let re_i32 = _mm256_madd_epi16(_mm256_add_epi16(a0, a1), ones);
        let re_ps = _mm256_mul_ps(_mm256_sub_ps(_mm256_cvtepi32_ps(re_i32), c512), c05);
        let im_ps = if let Some((h0, h1)) = g2 {
            let b0 = _mm256_cvtepu8_epi16(_mm_loadu_si128(h0.as_ptr().add(px).cast()));
            let b1 = _mm256_cvtepu8_epi16(_mm_loadu_si128(h1.as_ptr().add(px).cast()));
            let im_i32 = _mm256_madd_epi16(_mm256_add_epi16(b0, b1), ones);
            _mm256_mul_ps(_mm256_sub_ps(_mm256_cvtepi32_ps(im_i32), c512), c05)
        } else {
            zero_ps
        };
        let lo = _mm256_unpacklo_ps(re_ps, im_ps);
        let hi = _mm256_unpackhi_ps(re_ps, im_ps);
        let c0 = _mm256_permute2f128_ps::<0x20>(lo, hi);
        let c1 = _mm256_permute2f128_ps::<0x31>(lo, hi);
        let ptr = dst.as_mut_ptr().add(bx).cast::<f32>();
        _mm256_storeu_ps(ptr, c0);
        _mm256_storeu_ps(ptr.add(8), c1);
        bx += 8;
    }
    while bx < bw {
        let px = 2 * bx;
        let re = (u32::from(g0[px])
            + u32::from(g0[px + 1])
            + u32::from(g1[px])
            + u32::from(g1[px + 1])) as f32;
        let im = g2.map_or(0.0, |(h0, h1)| {
            ((u32::from(h0[px])
                + u32::from(h0[px + 1])
                + u32::from(h1[px])
                + u32::from(h1[px + 1])) as f32
                - 512.0)
                * 0.5
        });
        dst[bx] = Complex32::new((re - 512.0) * 0.5, im);
        bx += 1;
    }
}

#[inline]
fn pack_2x2_pair(
    g0: &[u8],
    g1: &[u8],
    g2: Option<(&[u8], &[u8])>,
    dst: &mut [Complex32],
    avx2: bool,
) {
    let need = dst.len() * 2;
    assert!(g0.len() >= need && g1.len() >= need);
    if let Some((h0, h1)) = g2 {
        assert!(h0.len() >= need && h1.len() >= need);
    }
    #[cfg(target_arch = "x86_64")]
    if avx2 && is_x86_feature_detected!("avx2") && dst.len() >= 8 {
        // SAFETY: AVX2 support and slice bounds verified above.
        unsafe { pack_2x2_pair_avx2(g0, g1, g2, dst) };
        return;
    }
    let _ = avx2;
    for (bx, slot) in dst.iter_mut().enumerate() {
        let px = 2 * bx;
        let re = (u32::from(g0[px])
            + u32::from(g0[px + 1])
            + u32::from(g1[px])
            + u32::from(g1[px + 1])) as f32;
        let im = g2.map_or(0.0, |(h0, h1)| {
            ((u32::from(h0[px])
                + u32::from(h0[px + 1])
                + u32::from(h1[px])
                + u32::from(h1[px + 1])) as f32
                - 512.0)
                * 0.5
        });
        *slot = Complex32::new((re - 512.0) * 0.5, im);
    }
}

/// Two-stage exact contiguous-row Cauchy-Schwarz cascade over the template's highest-energy rows.
/// Survivors accumulate directly into the full exact `dot_u8_rect` with zero wasted work.
#[derive(Default)]
struct PartialRowCascade {
    enabled: bool,
    s1_y0: usize,
    s1_y1: usize,
    s1_sum_t: f64,
    s1_n: f64,
    s1_rem_sq: f64,
    s2_y0: usize,
    s2_y1: usize,
    s2_sum_t: f64,
    s2_n: f64,
    s2_rem_sq: f64,
}

impl PartialRowCascade {
    fn build(w: usize, h: usize, pixels: &[u8], mean: f64, norm_sq: f64) -> Self {
        if h < 12 || w == 0 || norm_sq <= f64::EPSILON {
            return Self::default();
        }
        let mut row_e = Vec::with_capacity(h);
        let mut row_t = Vec::with_capacity(h);
        for y in 0..h {
            let mut e = 0.0f64;
            let mut t = 0.0f64;
            for &p in &pixels[y * w..(y + 1) * w] {
                let d = f64::from(p) - mean;
                e += d * d;
                t += d;
            }
            row_e.push(e);
            row_t.push(t);
        }
        let h2 = (h * 3 / 8).clamp(8, 24).min(h - 4);
        let mut s2_y0 = 0usize;
        let mut e2 = -1.0f64;
        for y0 in 0..=h - h2 {
            let s: f64 = row_e[y0..y0 + h2].iter().sum();
            if s > e2 {
                e2 = s;
                s2_y0 = y0;
            }
        }
        let s2_y1 = s2_y0 + h2;
        let h1 = (h2 * 2 / 3).clamp(4, 16).min(h2);
        let mut s1_y0 = s2_y0;
        let mut e1 = -1.0f64;
        for y0 in s2_y0..=s2_y1 - h1 {
            let s: f64 = row_e[y0..y0 + h1].iter().sum();
            if s > e1 {
                e1 = s;
                s1_y0 = y0;
            }
        }
        let s1_y1 = s1_y0 + h1;
        let s1_sum_t: f64 = row_t[s1_y0..s1_y1].iter().sum();
        let s2_sum_t: f64 = row_t[s2_y0..s2_y1].iter().sum();
        Self {
            enabled: true,
            s1_y0,
            s1_y1,
            s1_sum_t,
            s1_n: (h1 * w) as f64,
            s1_rem_sq: (norm_sq - e1).max(0.0) * (1.0 + 1e-6) + 1e-3,
            s2_y0,
            s2_y1,
            s2_sum_t,
            s2_n: (h2 * w) as f64,
            s2_rem_sq: (norm_sq - e2).max(0.0) * (1.0 + 1e-6) + 1e-3,
        }
    }
}

/// Rank-1 SVD projection of all 4 half-cell shifts onto the interior 2x2 cell grid.
struct Coarse2x2 {
    nx: usize,
    ny: usize,
    /// Unit-norm, zero-mean 2D filter (size ny * nx) in pixel-L2 scaling.
    filter: Vec<f32>,
    /// Exact projections <T_{dx,dy}, filter> for si = dy * 2 + dx.
    alphas: [f64; 4],
    /// Conservative upper bound on ||T_{dx,dy} - alpha * filter||^2.
    rem_sq: [f64; 4],
    alpha_hi: f64,
    alpha_lo: f64,
    alpha_abs_max: f64,
    rem_sq_max: f64,
}

impl Coarse2x2 {
    fn build(w: usize, h: usize, pixels: &[u8], mean: f64, norm_sq: f64) -> Option<Self> {
        if w < 4 || h < 4 || norm_sq <= f64::EPSILON {
            return None;
        }
        let (cx0, cy0) = (1usize, 1usize);
        let (cx1, cy1) = (w / 2, h / 2);
        let (nx, ny) = (cx1 - cx0, cy1 - cy0);
        let n = nx * ny;
        if n == 0 {
            return None;
        }
        let mut vecs = [
            vec![0.0f64; n],
            vec![0.0f64; n],
            vec![0.0f64; n],
            vec![0.0f64; n],
        ];
        for dy in 0..2 {
            for dx in 0..2 {
                let v = &mut vecs[dy * 2 + dx];
                let mut sum = 0.0f64;
                for my in 0..ny {
                    let py = 2 * (cy0 + my) - dy;
                    let row0 = &pixels[py * w..(py + 1) * w];
                    let row1 = &pixels[(py + 1) * w..(py + 2) * w];
                    for mx in 0..nx {
                        let px = 2 * (cx0 + mx) - dx;
                        let cell = (f64::from(row0[px])
                            + f64::from(row0[px + 1])
                            + f64::from(row1[px])
                            + f64::from(row1[px + 1])
                            - 4.0 * mean)
                            * 0.5;
                        v[my * nx + mx] = cell;
                        sum += cell;
                    }
                }
                let cmean = sum / n as f64;
                for val in v.iter_mut() {
                    *val -= cmean;
                }
            }
        }
        // Dominant right singular vector of the 4 x N matrix via 4x4 Gram matrix power iteration.
        let mut gram = [[0.0f64; 4]; 4];
        for i in 0..4 {
            for j in i..4 {
                let d: f64 = vecs[i].iter().zip(&vecs[j]).map(|(&a, &b)| a * b).sum();
                gram[i][j] = d;
                gram[j][i] = d;
            }
        }
        let mut u = [0.5f64; 4];
        for _ in 0..32 {
            let mut next = [0.0f64; 4];
            for i in 0..4 {
                next[i] = (0..4).map(|j| gram[i][j] * u[j]).sum();
            }
            let len = next.iter().map(|v| v * v).sum::<f64>().sqrt();
            if len <= f64::EPSILON {
                return None;
            }
            for i in 0..4 {
                u[i] = next[i] / len;
            }
        }
        let mut m = vec![0.0f64; n];
        for k in 0..4 {
            for (dst, &src) in m.iter_mut().zip(&vecs[k]) {
                *dst += u[k] * src;
            }
        }
        let m_mean = m.iter().sum::<f64>() / n as f64;
        for val in &mut m {
            *val -= m_mean;
        }
        let m_norm = m.iter().map(|v| v * v).sum::<f64>().sqrt();
        if m_norm <= f64::EPSILON {
            return None;
        }
        for val in &mut m {
            *val /= m_norm;
        }
        let mut alphas = [0.0f64; 4];
        for k in 0..4 {
            alphas[k] = vecs[k].iter().zip(&m).map(|(&a, &b)| a * b).sum();
        }
        if alphas.iter().sum::<f64>() < 0.0 {
            for val in &mut m {
                *val = -*val;
            }
            for a in &mut alphas {
                *a = -*a;
            }
        }
        let max_cap = alphas.iter().map(|a| a * a).fold(0.0f64, f64::max);
        if max_cap < 0.25 * norm_sq {
            return None;
        }
        let mut rem_sq = [0.0f64; 4];
        for k in 0..4 {
            rem_sq[k] = (norm_sq - alphas[k] * alphas[k]).max(0.0) * (1.0 + 1e-4) + 1.0;
        }
        let alpha_hi = alphas.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let alpha_lo = alphas.iter().copied().fold(f64::INFINITY, f64::min);
        let alpha_abs_max = alphas.iter().map(|a| a.abs()).fold(0.0, f64::max);
        let rem_sq_max = rem_sq.iter().copied().fold(0.0, f64::max);
        let filter: Vec<f32> = m.into_iter().map(|v| v as f32).collect();
        Some(Self {
            nx,
            ny,
            filter,
            alphas,
            rem_sq,
            alpha_hi,
            alpha_lo,
            alpha_abs_max,
            rem_sq_max,
        })
    }
}

struct ButtonTemplate {
    w: usize,
    h: usize,
    pixels: Vec<u8>,
    mean: f64,
    norm: f64,
    coarse: Option<Coarse2x2>,
    cascade: PartialRowCascade,
}

impl ButtonTemplate {
    fn new(w: usize, h: usize, pixels: Vec<u8>) -> Self {
        if w == 0 || h == 0 || pixels.len() != w.saturating_mul(h) {
            return Self {
                w: 0,
                h: 0,
                pixels: Vec::new(),
                mean: 0.0,
                norm: 0.0,
                coarse: None,
                cascade: PartialRowCascade::default(),
            };
        }
        let mean = pixels.iter().map(|p| f64::from(*p)).sum::<f64>() / pixels.len() as f64;
        let norm_sq: f64 = pixels
            .iter()
            .map(|p| (f64::from(*p) - mean).powi(2))
            .sum();
        let coarse = Coarse2x2::build(w, h, &pixels, mean, norm_sq);
        let cascade = PartialRowCascade::build(w, h, &pixels, mean, norm_sq);
        Self {
            w,
            h,
            pixels,
            mean,
            norm: norm_sq.sqrt(),
            coarse,
            cascade,
        }
    }

    fn is_active(&self, w: usize, h: usize) -> bool {
        self.w < w && self.h < h && self.norm > f64::EPSILON
    }

    fn coarse_fits(&self, w: usize, h: usize) -> bool {
        self.is_active(w, h)
            && self
                .coarse
                .as_ref()
                .is_some_and(|c| w / 2 > c.nx && h / 2 > c.ny)
    }
}

fn band_range(b: usize, n_threads: usize, total: usize) -> std::ops::Range<usize> {
    let start = b * total / n_threads;
    let end = (b + 1) * total / n_threads;
    start..end
}

#[derive(Clone, Copy)]
struct BandBest {
    score: f64,
    at: (usize, usize),
}

impl Default for BandBest {
    fn default() -> Self {
        Self {
            score: f64::NEG_INFINITY,
            at: (0, 0),
        }
    }
}

#[inline]
fn update_shared_min(shared: &AtomicU64, sim: f64) {
    let target = (sim - 1e-7).max(0.70);
    let target_bits = target.to_bits();
    let mut cur = shared.load(Ordering::Relaxed);
    while target > f64::from_bits(cur) {
        match shared.compare_exchange_weak(cur, target_bits, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => break,
            Err(next) => cur = next,
        }
    }
}

struct CoarseScan<'a> {
    tpl: &'a ButtonTemplate,
    coarse: &'a Coarse2x2,
    use_imag: bool,
    scale: f64,
    w: usize,
    h: usize,
    ist: usize,
    t_bx: usize,
    t_by: usize,
    inv_area: f64,
    inv_core: f64,
    inv_union: f64,
    gray: &'a [u8],
    int_sum: &'a [u32],
    int_sum2_u32: &'a [u32],
    int_sum2_u64: &'a [u64],
    row_band: &'a [u8],
    band_prefix_sum: &'a [u32],
    band_prefix_sum2_u32: &'a [u32],
    band_prefix_sum2_u64: &'a [u64],
    shared_min: &'a AtomicU64,
    use_u32_sq: bool,
    avx2: bool,
}

impl CoarseScan<'_> {
    #[inline]
    fn rect_sum_and_sq(&self, x0: usize, y0: usize, x1: usize, y1: usize) -> (f64, f64) {
        let r0 = y0 * self.ist;
        let r1 = y1 * self.ist;
        let b0 = usize::from(self.row_band[y0]);
        let b1 = usize::from(self.row_band[y1]);
        let mut s_u32 = self.int_sum[r1 + x1]
            .wrapping_sub(self.int_sum[r0 + x1])
            .wrapping_sub(self.int_sum[r1 + x0].wrapping_sub(self.int_sum[r0 + x0]));
        if b0 != b1 {
            let p0 = b0 * self.ist;
            let p1 = b1 * self.ist;
            let ds = self.band_prefix_sum[p1 + x1]
                .wrapping_sub(self.band_prefix_sum[p0 + x1])
                .wrapping_sub(
                    self.band_prefix_sum[p1 + x0].wrapping_sub(self.band_prefix_sum[p0 + x0]),
                );
            s_u32 = s_u32.wrapping_add(ds);
        }
        let s = f64::from(s_u32);
        let s2 = if self.use_u32_sq {
            let mut s2_u32 = self.int_sum2_u32[r1 + x1]
                .wrapping_sub(self.int_sum2_u32[r0 + x1])
                .wrapping_sub(
                    self.int_sum2_u32[r1 + x0].wrapping_sub(self.int_sum2_u32[r0 + x0]),
                );
            if b0 != b1 {
                let p0 = b0 * self.ist;
                let p1 = b1 * self.ist;
                let ds2 = self.band_prefix_sum2_u32[p1 + x1]
                    .wrapping_sub(self.band_prefix_sum2_u32[p0 + x1])
                    .wrapping_sub(
                        self.band_prefix_sum2_u32[p1 + x0]
                            .wrapping_sub(self.band_prefix_sum2_u32[p0 + x0]),
                    );
                s2_u32 = s2_u32.wrapping_add(ds2);
            }
            f64::from(s2_u32)
        } else {
            let top = self.int_sum2_u64[r0 + x1] - self.int_sum2_u64[r0 + x0];
            let mut bottom = self.int_sum2_u64[r1 + x1] - self.int_sum2_u64[r1 + x0];
            if b0 != b1 {
                let p0 = b0 * self.ist;
                let p1 = b1 * self.ist;
                // Bring both row sums to the same band origin before subtracting.
                bottom += (self.band_prefix_sum2_u64[p1 + x1] - self.band_prefix_sum2_u64[p1 + x0])
                    - (self.band_prefix_sum2_u64[p0 + x1] - self.band_prefix_sum2_u64[p0 + x0]);
            }
            (bottom - top) as f64
        };
        (s, s2)
    }

    #[inline]
    fn rect_sum_var(&self, x0: usize, y0: usize, x1: usize, y1: usize, inv_n: f64) -> (f64, f64) {
        let (s, s2) = self.rect_sum_and_sq(x0, y0, x1, y1);
        (s, s2 - s * s * inv_n)
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn eval_exact_ncc(
        &self,
        x: usize,
        y: usize,
        a_val: f64,
        si: usize,
        best: &mut BandBest,
        min_needed: &mut f64,
        min_factor: &mut f64,
    ) {
        let (tw, th) = (self.tpl.w, self.tpl.h);
        let (s, variance) = self.rect_sum_var(x, y, x + tw, y + th, self.inv_area);
        if variance <= 0.0 {
            return;
        }
        let sqrt_v = variance.sqrt();
        // Exact-V 2x2 Cauchy-Schwarz pruning with conservative 0.25 FFT rounding slack (>8x observed max error).
        {
            let alpha = self.coarse.alphas[si];
            let dot_upper = a_val * alpha + 0.25 * alpha.abs();
            let t_sqrt_v = (*min_needed * self.tpl.norm * (1.0 - 1e-4)) * sqrt_v;
            let rhs = t_sqrt_v - dot_upper;
            if rhs > 0.0 {
                let a_lo = (a_val.abs() - 0.25).max(0.0);
                let rem_v = (variance - a_lo * a_lo).max(0.0);
                if rem_v * self.coarse.rem_sq[si] < rhs * rhs {
                    return;
                }
            }
        }
        // Two-stage exact contiguous-row AVX2 dot cascade accumulating directly into full `dot_it`.
        let dot_it = if self.tpl.cascade.enabled {
            let cas = &self.tpl.cascade;
            let need = (*min_needed * self.tpl.norm * (1.0 - 1e-5)) * sqrt_v;
            let mu_i = s * self.inv_area;
            let dot1 = dot_u8_rect(
                self.gray,
                self.w,
                x,
                y + cas.s1_y0,
                &self.tpl.pixels[cas.s1_y0 * tw..],
                tw,
                cas.s1_y1 - cas.s1_y0,
                self.avx2,
            );
            let (s1, s2_1) = self.rect_sum_and_sq(x, y + cas.s1_y0, x + tw, y + cas.s1_y1);
            let c1 = dot1 as f64 - self.tpl.mean * s1 - mu_i * cas.s1_sum_t;
            let rhs1 = need - c1;
            if rhs1 > 0.0 {
                let v1 = (s2_1 - 2.0 * mu_i * s1 + cas.s1_n * mu_i * mu_i).max(0.0);
                let rem_v1 = (variance - v1).max(0.0) + 1e-2;
                if rem_v1 * cas.s1_rem_sq < rhs1 * rhs1 {
                    return;
                }
            }
            let mut dot2 = dot1;
            if cas.s2_y0 < cas.s1_y0 || cas.s1_y1 < cas.s2_y1 {
                if cas.s2_y0 < cas.s1_y0 {
                    dot2 += dot_u8_rect(
                        self.gray,
                        self.w,
                        x,
                        y + cas.s2_y0,
                        &self.tpl.pixels[cas.s2_y0 * tw..],
                        tw,
                        cas.s1_y0 - cas.s2_y0,
                        self.avx2,
                    );
                }
                if cas.s1_y1 < cas.s2_y1 {
                    dot2 += dot_u8_rect(
                        self.gray,
                        self.w,
                        x,
                        y + cas.s1_y1,
                        &self.tpl.pixels[cas.s1_y1 * tw..],
                        tw,
                        cas.s2_y1 - cas.s1_y1,
                        self.avx2,
                    );
                }
                let (s2_sum, s2_sq) = self.rect_sum_and_sq(x, y + cas.s2_y0, x + tw, y + cas.s2_y1);
                let c2 = dot2 as f64 - self.tpl.mean * s2_sum - mu_i * cas.s2_sum_t;
                let rhs2 = need - c2;
                if rhs2 > 0.0 {
                    let v2 = (s2_sq - 2.0 * mu_i * s2_sum + cas.s2_n * mu_i * mu_i).max(0.0);
                    let rem_v2 = (variance - v2).max(0.0) + 1e-2;
                    if rem_v2 * cas.s2_rem_sq < rhs2 * rhs2 {
                        return;
                    }
                }
            }
            let mut total_dot = dot2;
            if cas.s2_y0 > 0 {
                total_dot += dot_u8_rect(
                    self.gray,
                    self.w,
                    x,
                    y,
                    &self.tpl.pixels,
                    tw,
                    cas.s2_y0,
                    self.avx2,
                );
            }
            if cas.s2_y1 < th {
                total_dot += dot_u8_rect(
                    self.gray,
                    self.w,
                    x,
                    y + cas.s2_y1,
                    &self.tpl.pixels[cas.s2_y1 * tw..],
                    tw,
                    th - cas.s2_y1,
                    self.avx2,
                );
            }
            total_dot as f64
        } else {
            dot_u8_rect(
                self.gray,
                self.w,
                x,
                y,
                &self.tpl.pixels,
                tw,
                th,
                self.avx2,
            ) as f64
        };
        let c_val = dot_it - self.tpl.mean * s;
        if c_val <= 0.0 || c_val * c_val < *min_factor * variance {
            return;
        }
        let sim = (c_val / (self.tpl.norm * sqrt_v)).clamp(-1., 1.);
        if sim > best.score || (sim == best.score && (y, x) < (best.at.1, best.at.0)) {
            best.score = sim;
            best.at = (x, y);
            if sim > *min_needed {
                *min_needed = sim;
                *min_factor = (sim * self.tpl.norm).powi(2) * (1.0 - 1e-12);
                update_shared_min(self.shared_min, sim);
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn scan_coarse_blocks_avx2<const SEAM: bool>(
        &self,
        corr_row: &[Complex32],
        by: usize,
        best: &mut BandBest,
        min_needed: &mut f64,
        min_factor: &mut f64,
    ) -> usize {
        use std::arch::x86_64::*;
        let c = self.coarse;
        let (tw, th) = (self.tpl.w, self.tpl.h);
        let y_u0 = 2 * by;
        let y_c0 = y_u0 + 1;
        let y_c1 = y_u0 + th;
        let y_u1 = y_c1 + 1;
        let ut = self.int_sum.as_ptr().add(y_u0 * self.ist);
        let ub = self.int_sum.as_ptr().add(y_u1 * self.ist);
        let ct = self.int_sum.as_ptr().add(y_c0 * self.ist);
        let cb = self.int_sum.as_ptr().add(y_c1 * self.ist);
        let ut2 = self.int_sum2_u32.as_ptr().add(y_u0 * self.ist);
        let ub2 = self.int_sum2_u32.as_ptr().add(y_u1 * self.ist);
        let ct2 = self.int_sum2_u32.as_ptr().add(y_c0 * self.ist);
        let cb2 = self.int_sum2_u32.as_ptr().add(y_c1 * self.ist);

        let bu0 = usize::from(self.row_band[y_u0]);
        let bu1 = usize::from(self.row_band[y_u1]);
        let bc0 = usize::from(self.row_band[y_c0]);
        let bc1 = usize::from(self.row_band[y_c1]);
        let pu0 = self.band_prefix_sum.as_ptr().add(bu0 * self.ist);
        let pu1 = self.band_prefix_sum.as_ptr().add(bu1 * self.ist);
        let pu0_2 = self.band_prefix_sum2_u32.as_ptr().add(bu0 * self.ist);
        let pu1_2 = self.band_prefix_sum2_u32.as_ptr().add(bu1 * self.ist);
        let pc0 = self.band_prefix_sum.as_ptr().add(bc0 * self.ist);
        let pc1 = self.band_prefix_sum.as_ptr().add(bc1 * self.ist);
        let pc0_2 = self.band_prefix_sum2_u32.as_ptr().add(bc0 * self.ist);
        let pc1_2 = self.band_prefix_sum2_u32.as_ptr().add(bc1 * self.ist);
        let core_seam = SEAM && bc0 != bc1;

        let perm_eo = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);
        let zero_pd = _mm256_setzero_pd();
        let sign_mask = _mm256_set1_pd(-0.0);
        let v_inv_union = _mm256_set1_pd(self.inv_union);
        let v_inv_core = _mm256_set1_pd(self.inv_core);
        let v_scale = _mm256_set1_pd(self.scale);
        let v_alpha_hi = _mm256_set1_pd(c.alpha_hi);
        let v_alpha_lo = _mm256_set1_pd(c.alpha_lo);
        let v_slack_alpha = _mm256_set1_pd(0.25 * c.alpha_abs_max);
        let v_slack = _mm256_set1_pd(0.25);
        let v_rem_sq_max = _mm256_set1_pd(c.rem_sq_max);
        let mut v_min_norm = _mm256_set1_pd(*min_needed * self.tpl.norm * (1.0 - 1e-4));

        // Ensure 8-u32 load at `2*bx + tw + 1` stays within row length `w + 1`.
        let mut bx = 0usize;
        while bx + 4 <= self.t_bx && 2 * bx + tw + 8 <= self.w {
            let x_u0 = 2 * bx;
            let xr_u = x_u0 + tw + 1;
            let mut su_8 = _mm256_sub_epi32(
                _mm256_sub_epi32(
                    _mm256_loadu_si256(ub.add(xr_u).cast()),
                    _mm256_loadu_si256(ut.add(xr_u).cast()),
                ),
                _mm256_sub_epi32(
                    _mm256_loadu_si256(ub.add(x_u0).cast()),
                    _mm256_loadu_si256(ut.add(x_u0).cast()),
                ),
            );
            let mut su2_8 = _mm256_sub_epi32(
                _mm256_sub_epi32(
                    _mm256_loadu_si256(ub2.add(xr_u).cast()),
                    _mm256_loadu_si256(ut2.add(xr_u).cast()),
                ),
                _mm256_sub_epi32(
                    _mm256_loadu_si256(ub2.add(x_u0).cast()),
                    _mm256_loadu_si256(ut2.add(x_u0).cast()),
                ),
            );
            if SEAM {
                let dsu = _mm256_sub_epi32(
                    _mm256_sub_epi32(
                        _mm256_loadu_si256(pu1.add(xr_u).cast()),
                        _mm256_loadu_si256(pu0.add(xr_u).cast()),
                    ),
                    _mm256_sub_epi32(
                        _mm256_loadu_si256(pu1.add(x_u0).cast()),
                        _mm256_loadu_si256(pu0.add(x_u0).cast()),
                    ),
                );
                let dsu2 = _mm256_sub_epi32(
                    _mm256_sub_epi32(
                        _mm256_loadu_si256(pu1_2.add(xr_u).cast()),
                        _mm256_loadu_si256(pu0_2.add(xr_u).cast()),
                    ),
                    _mm256_sub_epi32(
                        _mm256_loadu_si256(pu1_2.add(x_u0).cast()),
                        _mm256_loadu_si256(pu0_2.add(x_u0).cast()),
                    ),
                );
                su_8 = _mm256_add_epi32(su_8, dsu);
                su2_8 = _mm256_add_epi32(su2_8, dsu2);
            }
            let su = _mm256_cvtepi32_pd(_mm256_castsi256_si128(
                _mm256_permutevar8x32_epi32(su_8, perm_eo),
            ));
            let su2 = _mm256_cvtepi32_pd(_mm256_castsi256_si128(
                _mm256_permutevar8x32_epi32(su2_8, perm_eo),
            ));
            let v_union = _mm256_sub_pd(su2, _mm256_mul_pd(_mm256_mul_pd(su, su), v_inv_union));
            let pos_union = _mm256_cmp_pd::<_CMP_GT_OQ>(v_union, zero_pd);
            if _mm256_movemask_pd(pos_union) == 0 {
                bx += 4;
                continue;
            }

            let xc_l = x_u0 + 1;
            let xc_r = x_u0 + tw;
            let mut sc_8 = _mm256_sub_epi32(
                _mm256_sub_epi32(
                    _mm256_loadu_si256(cb.add(xc_r).cast()),
                    _mm256_loadu_si256(ct.add(xc_r).cast()),
                ),
                _mm256_sub_epi32(
                    _mm256_loadu_si256(cb.add(xc_l).cast()),
                    _mm256_loadu_si256(ct.add(xc_l).cast()),
                ),
            );
            let mut sc2_8 = _mm256_sub_epi32(
                _mm256_sub_epi32(
                    _mm256_loadu_si256(cb2.add(xc_r).cast()),
                    _mm256_loadu_si256(ct2.add(xc_r).cast()),
                ),
                _mm256_sub_epi32(
                    _mm256_loadu_si256(cb2.add(xc_l).cast()),
                    _mm256_loadu_si256(ct2.add(xc_l).cast()),
                ),
            );
            if core_seam {
                let dsc = _mm256_sub_epi32(
                    _mm256_sub_epi32(
                        _mm256_loadu_si256(pc1.add(xc_r).cast()),
                        _mm256_loadu_si256(pc0.add(xc_r).cast()),
                    ),
                    _mm256_sub_epi32(
                        _mm256_loadu_si256(pc1.add(xc_l).cast()),
                        _mm256_loadu_si256(pc0.add(xc_l).cast()),
                    ),
                );
                let dsc2 = _mm256_sub_epi32(
                    _mm256_sub_epi32(
                        _mm256_loadu_si256(pc1_2.add(xc_r).cast()),
                        _mm256_loadu_si256(pc0_2.add(xc_r).cast()),
                    ),
                    _mm256_sub_epi32(
                        _mm256_loadu_si256(pc1_2.add(xc_l).cast()),
                        _mm256_loadu_si256(pc0_2.add(xc_l).cast()),
                    ),
                );
                sc_8 = _mm256_add_epi32(sc_8, dsc);
                sc2_8 = _mm256_add_epi32(sc2_8, dsc2);
            }
            let sc = _mm256_cvtepi32_pd(_mm256_castsi256_si128(
                _mm256_permutevar8x32_epi32(sc_8, perm_eo),
            ));
            let sc2 = _mm256_cvtepi32_pd(_mm256_castsi256_si128(
                _mm256_permutevar8x32_epi32(sc2_8, perm_eo),
            ));
            let v_core = _mm256_max_pd(
                zero_pd,
                _mm256_sub_pd(sc2, _mm256_mul_pd(_mm256_mul_pd(sc, sc), v_inv_core)),
            );

            let corr_raw = _mm256_loadu_si256(corr_row.as_ptr().add(bx + 1).cast());
            let corr_eo = _mm256_permutevar8x32_epi32(corr_raw, perm_eo);
            let corr_f32 = if self.use_imag {
                _mm_castsi128_ps(_mm256_extracti128_si256::<1>(corr_eo))
            } else {
                _mm_castsi128_ps(_mm256_castsi256_si128(corr_eo))
            };
            let a_val = _mm256_mul_pd(_mm256_cvtps_pd(corr_f32), v_scale);
            let t_sqrt_vc = _mm256_mul_pd(v_min_norm, _mm256_sqrt_pd(v_core));
            let dot_hi = _mm256_add_pd(
                _mm256_max_pd(
                    _mm256_mul_pd(a_val, v_alpha_hi),
                    _mm256_mul_pd(a_val, v_alpha_lo),
                ),
                v_slack_alpha,
            );
            let rhs = _mm256_sub_pd(t_sqrt_vc, dot_hi);
            let abs_a = _mm256_andnot_pd(sign_mask, a_val);
            let a_lo = _mm256_max_pd(zero_pd, _mm256_sub_pd(abs_a, v_slack));
            let rem_v = _mm256_max_pd(zero_pd, _mm256_sub_pd(v_union, _mm256_mul_pd(a_lo, a_lo)));
            let rhs_le_0 = _mm256_cmp_pd::<_CMP_LE_OQ>(rhs, zero_pd);
            let cs_pass = _mm256_cmp_pd::<_CMP_GE_OQ>(
                _mm256_mul_pd(rem_v, v_rem_sq_max),
                _mm256_mul_pd(rhs, rhs),
            );
            let keep = _mm256_and_pd(pos_union, _mm256_or_pd(rhs_le_0, cs_pass));
            let mut mask = _mm256_movemask_pd(keep) as u32;
            if mask != 0 {
                let mut a_arr = [0.0f64; 4];
                let mut t_arr = [0.0f64; 4];
                let mut rv_arr = [0.0f64; 4];
                _mm256_storeu_pd(a_arr.as_mut_ptr(), a_val);
                _mm256_storeu_pd(t_arr.as_mut_ptr(), t_sqrt_vc);
                _mm256_storeu_pd(rv_arr.as_mut_ptr(), rem_v);
                while mask != 0 {
                    let lane = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let bxi = bx + lane;
                    let av = a_arr[lane];
                    let tsv = t_arr[lane];
                    let rv = rv_arr[lane];
                    let old_min = *min_needed;
                    for si in 0..4 {
                        let alpha = c.alphas[si];
                        let rhs_s = tsv - (av * alpha + 0.25 * alpha.abs());
                        if rhs_s <= 0.0 || rv * c.rem_sq[si] >= rhs_s * rhs_s {
                            let (dx, dy) = (si & 1, si >> 1);
                            self.eval_exact_ncc(
                                2 * bxi + dx,
                                y_u0 + dy,
                                av,
                                si,
                                best,
                                min_needed,
                                min_factor,
                            );
                        }
                    }
                    if *min_needed > old_min {
                        v_min_norm = _mm256_set1_pd(*min_needed * self.tpl.norm * (1.0 - 1e-4));
                    }
                }
            }
            bx += 4;
        }
        bx
    }

    #[allow(clippy::too_many_arguments)]
    fn scan_coarse_row_tail(
        &self,
        corr_row: &[Complex32],
        by: usize,
        bx_start: usize,
        best: &mut BandBest,
        min_needed: &mut f64,
        min_factor: &mut f64,
    ) {
        let c = self.coarse;
        let (tw, th) = (self.tpl.w, self.tpl.h);
        let y_u0 = 2 * by;
        let y_c0 = y_u0 + 1;
        let y_c1 = y_u0 + th;
        let y_u1 = y_c1 + 1;
        for bx in bx_start..self.t_bx {
            let raw = if self.use_imag {
                corr_row[bx + 1].im
            } else {
                corr_row[bx + 1].re
            };
            let a_val = f64::from(raw) * self.scale;
            let x_u0 = 2 * bx;
            let (_, v_union) = self.rect_sum_var(x_u0, y_u0, x_u0 + tw + 1, y_u1, self.inv_union);
            if v_union <= 0.0 {
                continue;
            }
            let (_, v_core_raw) =
                self.rect_sum_var(x_u0 + 1, y_c0, x_u0 + tw, y_c1, self.inv_core);
            let v_core = v_core_raw.max(0.0);
            let t_sqrt_vc = (*min_needed * self.tpl.norm * (1.0 - 1e-4)) * v_core.sqrt();
            let a_lo = (a_val.abs() - 0.25).max(0.0);
            let rem_v = (v_union - a_lo * a_lo).max(0.0);
            for si in 0..4 {
                let alpha = c.alphas[si];
                let rhs = t_sqrt_vc - (a_val * alpha + 0.25 * alpha.abs());
                if rhs <= 0.0 || rem_v * c.rem_sq[si] >= rhs * rhs {
                    let (dx, dy) = (si & 1, si >> 1);
                    self.eval_exact_ncc(
                        x_u0 + dx,
                        y_u0 + dy,
                        a_val,
                        si,
                        best,
                        min_needed,
                        min_factor,
                    );
                }
            }
        }
        // Right-edge tail column (0 or 1 column where 2*t_bx <= w - tw).
        let x_start = 2 * self.t_bx;
        let max_x = self.w - tw;
        let max_y = self.h - th;
        if x_start <= max_x {
            for x in x_start..=max_x {
                let (bx, dx) = (x / 2, x & 1);
                let raw = if self.use_imag {
                    corr_row[bx + 1].im
                } else {
                    corr_row[bx + 1].re
                };
                let a_val = f64::from(raw) * self.scale;
                for dy in 0..2 {
                    let y = y_u0 + dy;
                    if y > max_y {
                        continue;
                    }
                    self.eval_exact_ncc(x, y, a_val, dy * 2 + dx, best, min_needed, min_factor);
                }
            }
        }
    }

    fn scan_coarse_row(
        &self,
        corr_row: &[Complex32],
        by: usize,
        best: &mut BandBest,
        min_needed: &mut f64,
        min_factor: &mut f64,
    ) {
        let (tw, th) = (self.tpl.w, self.tpl.h);
        let y_u0 = 2 * by;
        let y_u1 = y_u0 + th + 1;
        let mut bx = 0usize;
        #[cfg(target_arch = "x86_64")]
        if self.avx2 && self.use_u32_sq && (tw + 1) * (th + 1) <= 33_025 && self.w >= tw + 8 {
            // SAFETY: AVX2 support verified, sum/sum2 fit in signed i32, and loads stay within w + 1.
            bx = if self.row_band[y_u0] == self.row_band[y_u1] {
                unsafe {
                    self.scan_coarse_blocks_avx2::<false>(corr_row, by, best, min_needed, min_factor)
                }
            } else {
                unsafe {
                    self.scan_coarse_blocks_avx2::<true>(corr_row, by, best, min_needed, min_factor)
                }
            };
        }
        self.scan_coarse_row_tail(corr_row, by, bx, best, min_needed, min_factor);
    }

    fn scan_bottom_tail_row(
        &self,
        corr_row: &[Complex32],
        by: usize,
        best: &mut BandBest,
        min_needed: &mut f64,
        min_factor: &mut f64,
    ) {
        let max_x = self.w - self.tpl.w;
        let max_y = self.h - self.tpl.h;
        for dy in 0..2 {
            let y = 2 * by + dy;
            if y < 2 * self.t_by || y > max_y {
                continue;
            }
            for x in 0..=max_x {
                let (bx, dx) = (x / 2, x & 1);
                let raw = if self.use_imag {
                    corr_row[bx + 1].im
                } else {
                    corr_row[bx + 1].re
                };
                let a_val = f64::from(raw) * self.scale;
                self.eval_exact_ncc(x, y, a_val, dy * 2 + dx, best, min_needed, min_factor);
            }
        }
    }
}

/// Fused AVX2 coarse block scan for paired templates (`tw0 == tw1`, `th1 == th0 + 1`) on band-interior rows.
/// Shares 3 of 4 integral rows (`2*by`, `2*by+1`, `2*by+th0+1`) and loads `corr_row` (Re + Im) once.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn scan_coarse_pair_avx2(
    s0: &CoarseScan<'_>,
    s1: &CoarseScan<'_>,
    corr_row: &[Complex32],
    by: usize,
    best: &mut [BandBest; 2],
    min_needed: &mut [f64; 2],
    min_factor: &mut [f64; 2],
) -> usize {
    use std::arch::x86_64::*;
    let (tw, th0) = (s0.tpl.w, s0.tpl.h);
    let c0 = s0.coarse;
    let c1 = s1.coarse;
    let ist = s0.ist;
    let y_u0 = 2 * by;
    let y_c0 = y_u0 + 1;
    let y_c1_0 = y_u0 + th0;
    let y_mid = y_c1_0 + 1; // union bottom of s0 AND core bottom of s1
    let y_u1_1 = y_mid + 1; // union bottom of s1

    let ut = s0.int_sum.as_ptr().add(y_u0 * ist);
    let ct = s0.int_sum.as_ptr().add(y_c0 * ist);
    let cb0 = s0.int_sum.as_ptr().add(y_c1_0 * ist);
    let mid = s0.int_sum.as_ptr().add(y_mid * ist);
    let ub1 = s0.int_sum.as_ptr().add(y_u1_1 * ist);

    let ut2 = s0.int_sum2_u32.as_ptr().add(y_u0 * ist);
    let ct2 = s0.int_sum2_u32.as_ptr().add(y_c0 * ist);
    let cb0_2 = s0.int_sum2_u32.as_ptr().add(y_c1_0 * ist);
    let mid2 = s0.int_sum2_u32.as_ptr().add(y_mid * ist);
    let ub1_2 = s0.int_sum2_u32.as_ptr().add(y_u1_1 * ist);

    let perm_eo = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);
    let zero_pd = _mm256_setzero_pd();
    let sign_mask = _mm256_set1_pd(-0.0);
    let v_scale = _mm256_set1_pd(s0.scale);
    let v_slack = _mm256_set1_pd(0.25);

    let v_inv_u0 = _mm256_set1_pd(s0.inv_union);
    let v_inv_c0 = _mm256_set1_pd(s0.inv_core);
    let v_ahi0 = _mm256_set1_pd(c0.alpha_hi);
    let v_alo0 = _mm256_set1_pd(c0.alpha_lo);
    let v_sa0 = _mm256_set1_pd(0.25 * c0.alpha_abs_max);
    let v_rem0 = _mm256_set1_pd(c0.rem_sq_max);
    let mut v_min0 = _mm256_set1_pd(min_needed[0] * s0.tpl.norm * (1.0 - 1e-4));

    let v_inv_u1 = _mm256_set1_pd(s1.inv_union);
    let v_inv_c1 = _mm256_set1_pd(s1.inv_core);
    let v_ahi1 = _mm256_set1_pd(c1.alpha_hi);
    let v_alo1 = _mm256_set1_pd(c1.alpha_lo);
    let v_sa1 = _mm256_set1_pd(0.25 * c1.alpha_abs_max);
    let v_rem1 = _mm256_set1_pd(c1.rem_sq_max);
    let mut v_min1 = _mm256_set1_pd(min_needed[1] * s1.tpl.norm * (1.0 - 1e-4));

    let mut bx = 0usize;
    while bx + 4 <= s0.t_bx && 2 * bx + tw + 8 <= s0.w {
        let x_u0 = 2 * bx;
        let xr_u = x_u0 + tw + 1;
        let ut_dx = _mm256_sub_epi32(
            _mm256_loadu_si256(ut.add(xr_u).cast()),
            _mm256_loadu_si256(ut.add(x_u0).cast()),
        );
        let ut2_dx = _mm256_sub_epi32(
            _mm256_loadu_si256(ut2.add(xr_u).cast()),
            _mm256_loadu_si256(ut2.add(x_u0).cast()),
        );
        let su0_8 = _mm256_sub_epi32(
            _mm256_sub_epi32(
                _mm256_loadu_si256(mid.add(xr_u).cast()),
                _mm256_loadu_si256(mid.add(x_u0).cast()),
            ),
            ut_dx,
        );
        let su0_2_8 = _mm256_sub_epi32(
            _mm256_sub_epi32(
                _mm256_loadu_si256(mid2.add(xr_u).cast()),
                _mm256_loadu_si256(mid2.add(x_u0).cast()),
            ),
            ut2_dx,
        );
        let su0 = _mm256_cvtepi32_pd(_mm256_castsi256_si128(_mm256_permutevar8x32_epi32(
            su0_8, perm_eo,
        )));
        let su0_2 = _mm256_cvtepi32_pd(_mm256_castsi256_si128(_mm256_permutevar8x32_epi32(
            su0_2_8, perm_eo,
        )));
        let vu0 = _mm256_sub_pd(su0_2, _mm256_mul_pd(_mm256_mul_pd(su0, su0), v_inv_u0));
        let pos0 = _mm256_cmp_pd::<_CMP_GT_OQ>(vu0, zero_pd);
        let m_pos0 = _mm256_movemask_pd(pos0);

        let su1_8 = _mm256_sub_epi32(
            _mm256_sub_epi32(
                _mm256_loadu_si256(ub1.add(xr_u).cast()),
                _mm256_loadu_si256(ub1.add(x_u0).cast()),
            ),
            ut_dx,
        );
        let su1_2_8 = _mm256_sub_epi32(
            _mm256_sub_epi32(
                _mm256_loadu_si256(ub1_2.add(xr_u).cast()),
                _mm256_loadu_si256(ub1_2.add(x_u0).cast()),
            ),
            ut2_dx,
        );
        let su1 = _mm256_cvtepi32_pd(_mm256_castsi256_si128(_mm256_permutevar8x32_epi32(
            su1_8, perm_eo,
        )));
        let su1_2 = _mm256_cvtepi32_pd(_mm256_castsi256_si128(_mm256_permutevar8x32_epi32(
            su1_2_8, perm_eo,
        )));
        let vu1 = _mm256_sub_pd(su1_2, _mm256_mul_pd(_mm256_mul_pd(su1, su1), v_inv_u1));
        let pos1 = _mm256_cmp_pd::<_CMP_GT_OQ>(vu1, zero_pd);
        let m_pos1 = _mm256_movemask_pd(pos1);

        if (m_pos0 | m_pos1) == 0 {
            bx += 4;
            continue;
        }

        let xc_l = x_u0 + 1;
        let xc_r = x_u0 + tw;
        let ct_dx = _mm256_sub_epi32(
            _mm256_loadu_si256(ct.add(xc_r).cast()),
            _mm256_loadu_si256(ct.add(xc_l).cast()),
        );
        let ct2_dx = _mm256_sub_epi32(
            _mm256_loadu_si256(ct2.add(xc_r).cast()),
            _mm256_loadu_si256(ct2.add(xc_l).cast()),
        );
        let corr_eo = _mm256_permutevar8x32_epi32(
            _mm256_loadu_si256(corr_row.as_ptr().add(bx + 1).cast()),
            perm_eo,
        );

        if m_pos0 != 0 {
            let sc0_8 = _mm256_sub_epi32(
                _mm256_sub_epi32(
                    _mm256_loadu_si256(cb0.add(xc_r).cast()),
                    _mm256_loadu_si256(cb0.add(xc_l).cast()),
                ),
                ct_dx,
            );
            let sc0_2_8 = _mm256_sub_epi32(
                _mm256_sub_epi32(
                    _mm256_loadu_si256(cb0_2.add(xc_r).cast()),
                    _mm256_loadu_si256(cb0_2.add(xc_l).cast()),
                ),
                ct2_dx,
            );
            let sc0 = _mm256_cvtepi32_pd(_mm256_castsi256_si128(_mm256_permutevar8x32_epi32(
                sc0_8, perm_eo,
            )));
            let sc0_2 = _mm256_cvtepi32_pd(_mm256_castsi256_si128(_mm256_permutevar8x32_epi32(
                sc0_2_8, perm_eo,
            )));
            let vc0 = _mm256_max_pd(
                zero_pd,
                _mm256_sub_pd(sc0_2, _mm256_mul_pd(_mm256_mul_pd(sc0, sc0), v_inv_c0)),
            );
            let a0 = _mm256_mul_pd(
                _mm256_cvtps_pd(_mm_castsi128_ps(_mm256_castsi256_si128(corr_eo))),
                v_scale,
            );
            let tsv0 = _mm256_mul_pd(v_min0, _mm256_sqrt_pd(vc0));
            let dot_hi0 = _mm256_add_pd(
                _mm256_max_pd(_mm256_mul_pd(a0, v_ahi0), _mm256_mul_pd(a0, v_alo0)),
                v_sa0,
            );
            let rhs0 = _mm256_sub_pd(tsv0, dot_hi0);
            let a_lo0 = _mm256_max_pd(
                zero_pd,
                _mm256_sub_pd(_mm256_andnot_pd(sign_mask, a0), v_slack),
            );
            let rv0 = _mm256_max_pd(zero_pd, _mm256_sub_pd(vu0, _mm256_mul_pd(a_lo0, a_lo0)));
            let keep0 = _mm256_and_pd(
                pos0,
                _mm256_or_pd(
                    _mm256_cmp_pd::<_CMP_LE_OQ>(rhs0, zero_pd),
                    _mm256_cmp_pd::<_CMP_GE_OQ>(_mm256_mul_pd(rv0, v_rem0), _mm256_mul_pd(rhs0, rhs0)),
                ),
            );
            let mut mask0 = _mm256_movemask_pd(keep0) as u32;
            if mask0 != 0 {
                let mut a_arr = [0.0f64; 4];
                let mut t_arr = [0.0f64; 4];
                let mut rv_arr = [0.0f64; 4];
                _mm256_storeu_pd(a_arr.as_mut_ptr(), a0);
                _mm256_storeu_pd(t_arr.as_mut_ptr(), tsv0);
                _mm256_storeu_pd(rv_arr.as_mut_ptr(), rv0);
                while mask0 != 0 {
                    let lane = mask0.trailing_zeros() as usize;
                    mask0 &= mask0 - 1;
                    let bxi = bx + lane;
                    let (av, tsv, rv) = (a_arr[lane], t_arr[lane], rv_arr[lane]);
                    let old_min = min_needed[0];
                    for si in 0..4 {
                        let alpha = c0.alphas[si];
                        let rhs_s = tsv - (av * alpha + 0.25 * alpha.abs());
                        if rhs_s <= 0.0 || rv * c0.rem_sq[si] >= rhs_s * rhs_s {
                            let (dx, dy) = (si & 1, si >> 1);
                            s0.eval_exact_ncc(
                                2 * bxi + dx,
                                y_u0 + dy,
                                av,
                                si,
                                &mut best[0],
                                &mut min_needed[0],
                                &mut min_factor[0],
                            );
                        }
                    }
                    if min_needed[0] > old_min {
                        v_min0 = _mm256_set1_pd(min_needed[0] * s0.tpl.norm * (1.0 - 1e-4));
                    }
                }
            }
        }

        if m_pos1 != 0 {
            let sc1_8 = _mm256_sub_epi32(
                _mm256_sub_epi32(
                    _mm256_loadu_si256(mid.add(xc_r).cast()),
                    _mm256_loadu_si256(mid.add(xc_l).cast()),
                ),
                ct_dx,
            );
            let sc1_2_8 = _mm256_sub_epi32(
                _mm256_sub_epi32(
                    _mm256_loadu_si256(mid2.add(xc_r).cast()),
                    _mm256_loadu_si256(mid2.add(xc_l).cast()),
                ),
                ct2_dx,
            );
            let sc1 = _mm256_cvtepi32_pd(_mm256_castsi256_si128(_mm256_permutevar8x32_epi32(
                sc1_8, perm_eo,
            )));
            let sc1_2 = _mm256_cvtepi32_pd(_mm256_castsi256_si128(_mm256_permutevar8x32_epi32(
                sc1_2_8, perm_eo,
            )));
            let vc1 = _mm256_max_pd(
                zero_pd,
                _mm256_sub_pd(sc1_2, _mm256_mul_pd(_mm256_mul_pd(sc1, sc1), v_inv_c1)),
            );
            let a1 = _mm256_mul_pd(
                _mm256_cvtps_pd(_mm_castsi128_ps(_mm256_extracti128_si256::<1>(corr_eo))),
                v_scale,
            );
            let tsv1 = _mm256_mul_pd(v_min1, _mm256_sqrt_pd(vc1));
            let dot_hi1 = _mm256_add_pd(
                _mm256_max_pd(_mm256_mul_pd(a1, v_ahi1), _mm256_mul_pd(a1, v_alo1)),
                v_sa1,
            );
            let rhs1 = _mm256_sub_pd(tsv1, dot_hi1);
            let a_lo1 = _mm256_max_pd(
                zero_pd,
                _mm256_sub_pd(_mm256_andnot_pd(sign_mask, a1), v_slack),
            );
            let rv1 = _mm256_max_pd(zero_pd, _mm256_sub_pd(vu1, _mm256_mul_pd(a_lo1, a_lo1)));
            let keep1 = _mm256_and_pd(
                pos1,
                _mm256_or_pd(
                    _mm256_cmp_pd::<_CMP_LE_OQ>(rhs1, zero_pd),
                    _mm256_cmp_pd::<_CMP_GE_OQ>(_mm256_mul_pd(rv1, v_rem1), _mm256_mul_pd(rhs1, rhs1)),
                ),
            );
            let mut mask1 = _mm256_movemask_pd(keep1) as u32;
            if mask1 != 0 {
                let mut a_arr = [0.0f64; 4];
                let mut t_arr = [0.0f64; 4];
                let mut rv_arr = [0.0f64; 4];
                _mm256_storeu_pd(a_arr.as_mut_ptr(), a1);
                _mm256_storeu_pd(t_arr.as_mut_ptr(), tsv1);
                _mm256_storeu_pd(rv_arr.as_mut_ptr(), rv1);
                while mask1 != 0 {
                    let lane = mask1.trailing_zeros() as usize;
                    mask1 &= mask1 - 1;
                    let bxi = bx + lane;
                    let (av, tsv, rv) = (a_arr[lane], t_arr[lane], rv_arr[lane]);
                    let old_min = min_needed[1];
                    for si in 0..4 {
                        let alpha = c1.alphas[si];
                        let rhs_s = tsv - (av * alpha + 0.25 * alpha.abs());
                        if rhs_s <= 0.0 || rv * c1.rem_sq[si] >= rhs_s * rhs_s {
                            let (dx, dy) = (si & 1, si >> 1);
                            s1.eval_exact_ncc(
                                2 * bxi + dx,
                                y_u0 + dy,
                                av,
                                si,
                                &mut best[1],
                                &mut min_needed[1],
                                &mut min_factor[1],
                            );
                        }
                    }
                    if min_needed[1] > old_min {
                        v_min1 = _mm256_set1_pd(min_needed[1] * s1.tpl.norm * (1.0 - 1e-4));
                    }
                }
            }
        }
        bx += 4;
    }
    bx
}

fn direct_ncc_fallback(gray: &[u8], w: usize, h: usize, tpl: &ButtonTemplate, avx2: bool) -> BandBest {
    let (tw, th) = (tpl.w, tpl.h);
    let area = (tw * th) as f64;
    let mut best = BandBest::default();
    let mut min_needed = 0.70f64;
    let mut min_factor = (0.70 * tpl.norm).powi(2) * (1.0 - 1e-12);
    for y in 0..=h - th {
        for x in 0..=w - tw {
            let (mut s, mut s2) = (0u64, 0u64);
            for ty in 0..th {
                for &b in &gray[(y + ty) * w + x..][..tw] {
                    let v = u64::from(b);
                    s += v;
                    s2 += v * v;
                }
            }
            let sf = s as f64;
            let var = s2 as f64 - sf * sf / area;
            if var <= 0.0 {
                continue;
            }
            let dot_it = dot_u8_rect(gray, w, x, y, &tpl.pixels, tw, th, avx2) as f64;
            let c_val = dot_it - tpl.mean * sf;
            if c_val <= 0.0 || c_val * c_val < min_factor * var {
                continue;
            }
            let sim = (c_val / (tpl.norm * var.sqrt())).clamp(-1., 1.);
            if sim > best.score {
                best.score = sim;
                best.at = (x, y);
                if sim > min_needed {
                    min_needed = sim;
                    min_factor = (sim * tpl.norm).powi(2) * (1.0 - 1e-12);
                }
            }
        }
    }
    best
}

struct ButtonWorkspace {
    size: (usize, usize),
    bw: usize,
    bh: usize,
    max_threads: usize,
    grid: Option<Fourier>,
    half_fw: usize,
    active: [bool; 2],
    coarse_ok: [bool; 2],
    valid_by: usize,
    use_u32_sq: bool,
    combined: Vec<Complex32>,
    gray: Vec<u8>,
    row_packed: Vec<Complex32>,
    spec_half: Vec<Complex32>,
    corr_col: Vec<Complex32>,
    int_sum: Vec<u32>,
    int_sum2_u32: Vec<u32>,
    int_sum2_u64: Vec<u64>,
    row_band: Vec<u8>,
    band_prefix_sum: Vec<u32>,
    band_prefix_sum2_u32: Vec<u32>,
    band_prefix_sum2_u64: Vec<u64>,
    thread_scratch: Vec<Vec<Complex32>>,
    thread_tiles: Vec<Vec<Complex32>>,
}

impl ButtonWorkspace {
    fn new(buttons: &[ButtonTemplate], w: usize, h: usize, max_threads: usize) -> Self {
        let (bw, bh) = (w / 2, h / 2);
        let active = [buttons[0].is_active(w, h), buttons[1].is_active(w, h)];
        let coarse_ok = [buttons[0].coarse_fits(w, h), buttons[1].coarse_fits(w, h)];
        let any_coarse = coarse_ok[0] || coarse_ok[1];
        let valid_by = (0..2)
            .filter(|&i| coarse_ok[i])
            .map(|i| (h - buttons[i].h) / 2 + 1)
            .max()
            .unwrap_or(0);
        let max_union_px = (0..2)
            .filter(|&i| coarse_ok[i])
            .map(|i| (buttons[i].w + 1) * (buttons[i].h + 1))
            .max()
            .unwrap_or(0);
        let use_u32_sq = max_union_px <= 66_050;
        let (
            grid,
            half_fw,
            combined,
            row_packed,
            spec_half,
            corr_col,
            int_sum,
            int_sum2_u32,
            int_sum2_u64,
            row_band,
            band_prefix_sum,
            band_prefix_sum2_u32,
            band_prefix_sum2_u64,
            thread_scratch,
            thread_tiles,
        ) = if any_coarse {
            let grid = Fourier::new(bw, bh);
            let (fw, fh) = (grid.width, grid.height);
            let half_fw = fw / 2 + 1;
            let fft_len = fw * fh;
            let mut work = vec![Complex32::default(); fft_len];
            let mut scratch = vec![Complex32::default(); grid.scratch_len()];
            let mut specs = [Vec::new(), Vec::new()];
            for i in 0..2 {
                if !coarse_ok[i] {
                    continue;
                }
                let c = buttons[i].coarse.as_ref().unwrap();
                let mut out = vec![Complex32::default(); fft_len];
                grid.fill_grid(c.nx, c.ny, &mut work, |mx, my| c.filter[my * c.nx + mx]);
                grid.transform_forward_transposed(&mut work, &mut out, &mut scratch);
                specs[i] = out;
            }
            let mut combined = vec![Complex32::default(); fft_len];
            for idx in 0..fft_len {
                let a = if coarse_ok[0] {
                    specs[0][idx].conj()
                } else {
                    Complex32::default()
                };
                let b = if coarse_ok[1] {
                    specs[1][idx].conj()
                } else {
                    Complex32::default()
                };
                combined[idx] = a + Complex32::new(0., 1.) * b;
            }
            let n_pairs = bh.div_ceil(2);
            let ist = w + 1;
            let scratch_len = grid.scratch_len();
            let prefix_len = max_threads.max(1) * ist;
            (
                Some(grid),
                half_fw,
                combined,
                vec![Complex32::default(); n_pairs * fw],
                vec![Complex32::default(); half_fw * fh],
                vec![Complex32::default(); fft_len],
                vec![0u32; ist * (h + 1)],
                if use_u32_sq {
                    vec![0u32; ist * (h + 1)]
                } else {
                    Vec::new()
                },
                if use_u32_sq {
                    Vec::new()
                } else {
                    vec![0u64; ist * (h + 1)]
                },
                vec![0u8; h + 1],
                vec![0u32; prefix_len],
                if use_u32_sq {
                    vec![0u32; prefix_len]
                } else {
                    Vec::new()
                },
                if use_u32_sq {
                    Vec::new()
                } else {
                    vec![0u64; prefix_len]
                },
                (0..max_threads)
                    .map(|_| vec![Complex32::default(); scratch_len])
                    .collect(),
                (0..max_threads)
                    .map(|_| vec![Complex32::default(); 4 * fw])
                    .collect(),
            )
        } else {
            (
                None,
                0,
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            )
        };
        Self {
            size: (w, h),
            bw,
            bh,
            max_threads,
            grid,
            half_fw,
            active,
            coarse_ok,
            valid_by,
            use_u32_sq,
            combined,
            gray: vec![0u8; w * h],
            row_packed,
            spec_half,
            corr_col,
            int_sum,
            int_sum2_u32,
            int_sum2_u64,
            row_band,
            band_prefix_sum,
            band_prefix_sum2_u32,
            band_prefix_sum2_u64,
            thread_scratch,
            thread_tiles,
        }
    }

    fn run_ncc(
        &mut self,
        f: &Frame,
        buttons: &[ButtonTemplate],
        pool: Option<&WorkPool>,
        avx2: bool,
    ) -> [BandBest; 2] {
        let (w, h) = self.size;
        let row_bytes = w * 3;
        if !(self.coarse_ok[0] || self.coarse_ok[1]) {
            for y in 0..h {
                bgr_row_to_gray(
                    &f.bgr[y * row_bytes..(y + 1) * row_bytes],
                    &mut self.gray[y * w..(y + 1) * w],
                    false,
                    avx2,
                );
            }
            let mut acc = [BandBest::default(); 2];
            for id in 0..2 {
                if self.active[id] {
                    acc[id] = direct_ncc_fallback(&self.gray, w, h, &buttons[id], avx2);
                }
            }
            return acc;
        }

        let (bw, bh) = (self.bw, self.bh);
        let grid = self.grid.as_ref().unwrap();
        let (fw, fh) = (grid.width, grid.height);
        let half_fw = self.half_fw;
        let n_pairs = bh.div_ceil(2);
        let ist = w + 1;
        let pool_threads = pool.map_or(1, WorkPool::max_threads);
        let n_threads = if w * h >= 65_536 {
            pool_threads
                .min(n_pairs)
                .min(half_fw)
                .min(self.valid_by.max(1))
                .max(1)
        } else {
            1
        };

        // Phase 1: Parallel fused AVX2 BGR->gray + band-local integral sum/sum2, 2x2 downsample, and 2-row forward FFT.
        self.int_sum[..ist].fill(0);
        if self.use_u32_sq {
            self.int_sum2_u32[..ist].fill(0);
        } else {
            self.int_sum2_u64[..ist].fill(0);
        }
        {
            struct Band1<'a> {
                by0: usize,
                by1: usize,
                pairs: usize,
                y0: usize,
                y1: usize,
                gray: &'a mut [u8],
                packed: &'a mut [Complex32],
                sum: &'a mut [u32],
                sum2_u32: &'a mut [u32],
                sum2_u64: &'a mut [u64],
                scratch: &'a mut [Complex32],
            }
            let mut bands = Vec::with_capacity(n_threads);
            let mut rem_gray = self.gray.as_mut_slice();
            let mut rem_packed = self.row_packed.as_mut_slice();
            let mut rem_sum = &mut self.int_sum[ist..];
            let mut rem_sum2_u32 = if self.use_u32_sq {
                &mut self.int_sum2_u32[ist..]
            } else {
                &mut [][..]
            };
            let mut rem_sum2_u64 = if self.use_u32_sq {
                &mut [][..]
            } else {
                &mut self.int_sum2_u64[ist..]
            };
            let mut rem_scratch = self.thread_scratch.as_mut_slice();
            for b in 0..n_threads {
                let pr = band_range(b, n_threads, n_pairs);
                let pairs = pr.len();
                let by0 = pr.start * 2;
                let by1 = (pr.end * 2).min(bh);
                let y0 = by0 * 2;
                let y1 = if b + 1 == n_threads { h } else { by1 * 2 };
                let rows = y1 - y0;
                let (gray, rest_g) = rem_gray.split_at_mut(rows * w);
                rem_gray = rest_g;
                let (packed, rest_p) = rem_packed.split_at_mut(pairs * fw);
                rem_packed = rest_p;
                let (sum, rest_s) = rem_sum.split_at_mut(rows * ist);
                rem_sum = rest_s;
                let (sum2_u32, rest_s2_32) = if self.use_u32_sq {
                    rem_sum2_u32.split_at_mut(rows * ist)
                } else {
                    (&mut [][..], &mut [][..])
                };
                rem_sum2_u32 = rest_s2_32;
                let (sum2_u64, rest_s2_64) = if self.use_u32_sq {
                    (&mut [][..], &mut [][..])
                } else {
                    rem_sum2_u64.split_at_mut(rows * ist)
                };
                rem_sum2_u64 = rest_s2_64;
                let (scratch_slot, rest_sc) = rem_scratch.split_at_mut(1);
                rem_scratch = rest_sc;
                bands.push(Band1 {
                    by0,
                    by1,
                    pairs,
                    y0,
                    y1,
                    gray,
                    packed,
                    sum,
                    sum2_u32,
                    sum2_u64,
                    scratch: &mut scratch_slot[0],
                });
            }
            let row_fft = &grid.rows[0];
            let bgr = &f.bgr;
            let use_u32_sq = self.use_u32_sq;
            let phase1 = |_, band: &mut Band1<'_>| {
                let process_row = |ly: usize,
                                       gray_slice: &mut [u8],
                                       sum_slice: &mut [u32],
                                       sum2_u32_slice: &mut [u32],
                                       sum2_u64_slice: &mut [u64]| {
                    let y = band.y0 + ly;
                    let src_row = &bgr[y * row_bytes..(y + 1) * row_bytes];
                    let g_row = &mut gray_slice[ly * w..(ly + 1) * w];
                    let (prev_s, cur_s) = sum_slice.split_at_mut(ly * ist);
                    let prev_s_opt = (ly > 0).then(|| &prev_s[(ly - 1) * ist..]);
                    let dst_s = &mut cur_s[..ist];
                    if use_u32_sq {
                        let (prev_s2, cur_s2) = sum2_u32_slice.split_at_mut(ly * ist);
                        let prev_s2_opt = (ly > 0).then(|| &prev_s2[(ly - 1) * ist..]);
                        let dst_s2 = &mut cur_s2[..ist];
                        bgr_row_to_gray_and_integral_u32(
                            src_row, g_row, prev_s_opt, dst_s, prev_s2_opt, dst_s2, avx2,
                        );
                    } else {
                        bgr_row_to_gray(src_row, g_row, false, avx2);
                        let (prev_s2, cur_s2) = sum2_u64_slice.split_at_mut(ly * ist);
                        let prev_s2_opt = (ly > 0).then(|| &prev_s2[(ly - 1) * ist..]);
                        let dst_s2 = &mut cur_s2[..ist];
                        integral_row_u64(g_row, prev_s_opt, dst_s, prev_s2_opt, dst_s2);
                    }
                };
                for lr in 0..band.pairs {
                    let lby = lr * 2;
                    let ly0 = 2 * lby;
                    process_row(
                        ly0,
                        band.gray,
                        band.sum,
                        band.sum2_u32,
                        band.sum2_u64,
                    );
                    process_row(
                        ly0 + 1,
                        band.gray,
                        band.sum,
                        band.sum2_u32,
                        band.sum2_u64,
                    );
                    let has_odd = band.by0 + lby + 1 < band.by1;
                    if has_odd {
                        process_row(
                            ly0 + 2,
                            band.gray,
                            band.sum,
                            band.sum2_u32,
                            band.sum2_u64,
                        );
                        process_row(
                            ly0 + 3,
                            band.gray,
                            band.sum,
                            band.sum2_u32,
                            band.sum2_u64,
                        );
                    }
                    let fft_row = &mut band.packed[lr * fw..(lr + 1) * fw];
                    let g0 = &band.gray[ly0 * w..(ly0 + 1) * w];
                    let g1 = &band.gray[(ly0 + 1) * w..(ly0 + 2) * w];
                    let odd = has_odd.then(|| {
                        (
                            &band.gray[(ly0 + 2) * w..(ly0 + 3) * w],
                            &band.gray[(ly0 + 3) * w..(ly0 + 4) * w],
                        )
                    });
                    pack_2x2_pair(g0, g1, odd, &mut fft_row[..bw], avx2);
                    fft_row[bw..].fill(Complex32::default());
                    row_fft.process_with_scratch(fft_row, band.scratch);
                }
                // Trailing odd image row (when h is odd) is absorbed into the last band.
                let done_rows = (band.by1 - band.by0) * 2;
                let total_rows = band.y1 - band.y0;
                for ly in done_rows..total_rows {
                    process_row(ly, band.gray, band.sum, band.sum2_u32, band.sum2_u64);
                }
            };
            if n_threads > 1 {
                if let Some(p) = pool {
                    p.for_each_mut(&mut bands, phase1);
                } else {
                    phase1(0, &mut bands[0]);
                }
            } else {
                phase1(0, &mut bands[0]);
            }
        }

        // Build compact L1-resident band-prefix rows (~8 KB) instead of sweeping the full integral image.
        self.row_band[0] = 0;
        self.band_prefix_sum[..ist].fill(0);
        if self.use_u32_sq {
            self.band_prefix_sum2_u32[..ist].fill(0);
        } else {
            self.band_prefix_sum2_u64[..ist].fill(0);
        }
        let mut prev_end = 0usize;
        for b in 0..n_threads {
            let pr = band_range(b, n_threads, n_pairs);
            let y0 = pr.start * 4;
            let y1 = if b + 1 == n_threads {
                h
            } else {
                (pr.end * 2).min(bh) * 2
            };
            self.row_band[y0 + 1..=y1].fill(b as u8);
            if b > 0 {
                let prev_row_s = &self.int_sum[prev_end * ist..(prev_end + 1) * ist];
                let (lo_s, hi_s) = self.band_prefix_sum.split_at_mut(b * ist);
                let prev_p_s = &lo_s[(b - 1) * ist..];
                let cur_p_s = &mut hi_s[..ist];
                cur_p_s[0] = 0;
                for x in 1..ist {
                    cur_p_s[x] = prev_p_s[x].wrapping_add(prev_row_s[x]);
                }
                if self.use_u32_sq {
                    let prev_row_s2 = &self.int_sum2_u32[prev_end * ist..(prev_end + 1) * ist];
                    let (lo_s2, hi_s2) = self.band_prefix_sum2_u32.split_at_mut(b * ist);
                    let prev_p_s2 = &lo_s2[(b - 1) * ist..];
                    let cur_p_s2 = &mut hi_s2[..ist];
                    cur_p_s2[0] = 0;
                    for x in 1..ist {
                        cur_p_s2[x] = prev_p_s2[x].wrapping_add(prev_row_s2[x]);
                    }
                } else {
                    let prev_row_s2 = &self.int_sum2_u64[prev_end * ist..(prev_end + 1) * ist];
                    let (lo_s2, hi_s2) = self.band_prefix_sum2_u64.split_at_mut(b * ist);
                    let prev_p_s2 = &lo_s2[(b - 1) * ist..];
                    let cur_p_s2 = &mut hi_s2[..ist];
                    cur_p_s2[0] = 0;
                    for x in 1..ist {
                        cur_p_s2[x] = prev_p_s2[x] + prev_row_s2[x];
                    }
                }
            }
            prev_end = y1;
        }

        // Phase 2: Blocked unpack-transpose for columns 0..half_fw + forward column FFT (coarse grid).
        {
            struct Band2<'a> {
                c0: usize,
                c1: usize,
                spec: &'a mut [Complex32],
                scratch: &'a mut [Complex32],
            }
            let mut bands = Vec::with_capacity(n_threads);
            let mut rem_spec = self.spec_half.as_mut_slice();
            let mut rem_scratch = self.thread_scratch.as_mut_slice();
            for b in 0..n_threads {
                let cr = band_range(b, n_threads, half_fw);
                let (spec, rest_sp) = rem_spec.split_at_mut(cr.len() * fh);
                rem_spec = rest_sp;
                let (scratch_slot, rest_sc) = rem_scratch.split_at_mut(1);
                rem_scratch = rest_sc;
                bands.push(Band2 {
                    c0: cr.start,
                    c1: cr.end,
                    spec,
                    scratch: &mut scratch_slot[0],
                });
            }
            let row_packed = &self.row_packed;
            let col_fft = &grid.columns[0];
            let phase2 = |_, band: &mut Band2<'_>| {
                for r0 in (0..n_pairs).step_by(16) {
                    let r1 = (r0 + 16).min(n_pairs);
                    for k0 in (band.c0..band.c1).step_by(32) {
                        let k1 = (k0 + 32).min(band.c1);
                        for k in k0..k1 {
                            let k_neg = if k == 0 { 0 } else { fw - k };
                            let col = &mut band.spec[(k - band.c0) * fh..(k - band.c0 + 1) * fh];
                            for r in r0..r1 {
                                let a = row_packed[r * fw + k];
                                let b = row_packed[r * fw + k_neg];
                                col[2 * r] =
                                    Complex32::new(0.5 * (a.re + b.re), 0.5 * (a.im - b.im));
                                if 2 * r + 1 < bh {
                                    col[2 * r + 1] =
                                        Complex32::new(0.5 * (a.im + b.im), 0.5 * (b.re - a.re));
                                }
                            }
                        }
                    }
                }
                for col in band.spec.chunks_exact_mut(fh) {
                    col[bh..fh].fill(Complex32::default());
                }
                col_fft.process_with_scratch(band.spec, band.scratch);
            };
            if n_threads > 1 {
                if let Some(p) = pool {
                    p.for_each_mut(&mut bands, phase2);
                } else {
                    phase2(0, &mut bands[0]);
                }
            } else {
                phase2(0, &mut bands[0]);
            }
        }

        // Phase 3: Conjugate-mirrored multiply against M0* + i*M1* and inverse column FFT.
        {
            struct Band3<'a> {
                c0: usize,
                c1: usize,
                corr: &'a mut [Complex32],
                scratch: &'a mut [Complex32],
            }
            let mut bands = Vec::with_capacity(n_threads);
            let mut rem_corr = self.corr_col.as_mut_slice();
            let mut rem_scratch = self.thread_scratch.as_mut_slice();
            for b in 0..n_threads {
                let cr = band_range(b, n_threads, fw);
                let (corr, rest_c) = rem_corr.split_at_mut(cr.len() * fh);
                rem_corr = rest_c;
                let (scratch_slot, rest_sc) = rem_scratch.split_at_mut(1);
                rem_scratch = rest_sc;
                bands.push(Band3 {
                    c0: cr.start,
                    c1: cr.end,
                    corr,
                    scratch: &mut scratch_slot[0],
                });
            }
            let spec_half = &self.spec_half;
            let combined = &self.combined;
            let col_fft_inv = &grid.columns[1];
            let phase3 = |_, band: &mut Band3<'_>| {
                for k in band.c0..band.c1 {
                    let dst = &mut band.corr[(k - band.c0) * fh..(k - band.c0 + 1) * fh];
                    let comb = &combined[k * fh..(k + 1) * fh];
                    if k < half_fw {
                        let src = &spec_half[k * fh..(k + 1) * fh];
                        for ((d, &s), &c) in dst.iter_mut().zip(src).zip(comb) {
                            *d = s * c;
                        }
                    } else {
                        let mk = fw - k;
                        let src = &spec_half[mk * fh..(mk + 1) * fh];
                        dst[0] = src[0].conj() * comb[0];
                        for ky in 1..fh {
                            dst[ky] = src[fh - ky].conj() * comb[ky];
                        }
                    }
                }
                col_fft_inv.process_with_scratch(band.corr, band.scratch);
            };
            if n_threads > 1 {
                if let Some(p) = pool {
                    p.for_each_mut(&mut bands, phase3);
                } else {
                    phase3(0, &mut bands[0]);
                }
            } else {
                phase3(0, &mut bands[0]);
            }
        }

        // Phase 4: Dynamic 4-row work-stealing strips for L1-hot tiled transpose, inverse row FFT, and AVX2 pruning.
        let mut acc = [BandBest::default(); 2];
        {
            const STRIP: usize = 4;
            let n_strips = self.valid_by.div_ceil(STRIP);
            let p4_threads = n_threads.min(n_strips.max(1));
            struct Band4<'a> {
                tile: &'a mut [Complex32],
                scratch: &'a mut [Complex32],
                best: [BandBest; 2],
            }
            let mut bands = Vec::with_capacity(p4_threads);
            let mut rem_tiles = self.thread_tiles.as_mut_slice();
            let mut rem_scratch = self.thread_scratch.as_mut_slice();
            for _ in 0..p4_threads {
                let (tile_slot, rest_t) = rem_tiles.split_at_mut(1);
                rem_tiles = rest_t;
                let (scratch_slot, rest_sc) = rem_scratch.split_at_mut(1);
                rem_scratch = rest_sc;
                bands.push(Band4 {
                    tile: &mut tile_slot[0],
                    scratch: &mut scratch_slot[0],
                    best: [BandBest::default(); 2],
                });
            }
            let shared_min = [
                AtomicU64::new(0.70f64.to_bits()),
                AtomicU64::new(0.70f64.to_bits()),
            ];
            let scale = 1.0 / (fw * fh) as f64;
            let make_scan = |id: usize, use_imag: bool| {
                self.coarse_ok[id].then(|| {
                    let tpl = &buttons[id];
                    let c = tpl.coarse.as_ref().unwrap();
                    (
                        (h - tpl.h) / 2,
                        CoarseScan {
                            tpl,
                            coarse: c,
                            use_imag,
                            scale,
                            w,
                            h,
                            ist,
                            t_bx: (w - tpl.w).div_ceil(2),
                            t_by: (h - tpl.h).div_ceil(2),
                            inv_area: 1.0 / (tpl.w * tpl.h) as f64,
                            inv_core: 1.0 / ((tpl.w - 1) * (tpl.h - 1)) as f64,
                            inv_union: 1.0 / ((tpl.w + 1) * (tpl.h + 1)) as f64,
                            gray: &self.gray,
                            int_sum: &self.int_sum,
                            int_sum2_u32: &self.int_sum2_u32,
                            int_sum2_u64: &self.int_sum2_u64,
                            row_band: &self.row_band,
                            band_prefix_sum: &self.band_prefix_sum,
                            band_prefix_sum2_u32: &self.band_prefix_sum2_u32,
                            band_prefix_sum2_u64: &self.band_prefix_sum2_u64,
                            shared_min: &shared_min[id],
                            use_u32_sq: self.use_u32_sq,
                            avx2,
                        },
                    )
                })
            };
            let scans = [make_scan(0, false), make_scan(1, true)];
            let pair_avx2_ok = avx2
                && self.use_u32_sq
                && match (&scans[0], &scans[1]) {
                    (Some((_, s0)), Some((_, s1))) => {
                        s0.tpl.w == s1.tpl.w
                            && s1.tpl.h == s0.tpl.h + 1
                            && (s1.tpl.w + 1) * (s1.tpl.h + 1) <= 33_025
                            && w >= s0.tpl.w + 8
                    }
                    _ => false,
                };
            let corr_col = &self.corr_col;
            let row_fft_inv = &grid.rows[1];
            let valid_by = self.valid_by;
            let next_strip = AtomicUsize::new(0);
            let phase4 = |_, band: &mut Band4<'_>| {
                let mut min_needed = [0.70f64; 2];
                let mut min_factor = [
                    scans[0]
                        .as_ref()
                        .map_or(0., |(_, s)| (0.70 * s.tpl.norm).powi(2) * (1.0 - 1e-12)),
                    scans[1]
                        .as_ref()
                        .map_or(0., |(_, s)| (0.70 * s.tpl.norm).powi(2) * (1.0 - 1e-12)),
                ];
                loop {
                    let strip = next_strip.fetch_add(1, Ordering::Relaxed);
                    if strip >= n_strips {
                        break;
                    }
                    for id in 0..2 {
                        if let Some((_, s)) = &scans[id] {
                            let global_min = f64::from_bits(shared_min[id].load(Ordering::Relaxed));
                            if global_min > min_needed[id] {
                                min_needed[id] = global_min;
                                min_factor[id] = (global_min * s.tpl.norm).powi(2) * (1.0 - 1e-12);
                            }
                        }
                    }
                    let ry0 = strip * STRIP;
                    let ry1 = (ry0 + STRIP).min(valid_by);
                    let strip_h = ry1 - ry0;
                    let src_y0 = ry0 + 1;
                    let src_y1 = ry1 + 1;
                    let tile = &mut band.tile[..strip_h * fw];
                    for k0 in (0..fw).step_by(32) {
                        let k1 = (k0 + 32).min(fw);
                        for k in k0..k1 {
                            let col = &corr_col[k * fh + src_y0..k * fh + src_y1];
                            for (dy, &val) in col.iter().enumerate() {
                                tile[dy * fw + k] = val;
                            }
                        }
                    }
                    row_fft_inv.process_with_scratch(tile, band.scratch);
                    for dy in 0..strip_h {
                        let by = ry0 + dy;
                        let corr_row = &tile[dy * fw..dy * fw + bw];
                        #[cfg(target_arch = "x86_64")]
                        if pair_avx2_ok {
                            let (_, s0) = scans[0].as_ref().unwrap();
                            let (_, s1) = scans[1].as_ref().unwrap();
                            let y_u0 = 2 * by;
                            if by < s0.t_by
                                && by < s1.t_by
                                && s0.row_band[y_u0] == s0.row_band[y_u0 + s1.tpl.h + 1]
                            {
                                // SAFETY: AVX2 support, u32 bounds, interior-band invariant, and dims verified.
                                let bx = unsafe {
                                    scan_coarse_pair_avx2(
                                        s0,
                                        s1,
                                        corr_row,
                                        by,
                                        &mut band.best,
                                        &mut min_needed,
                                        &mut min_factor,
                                    )
                                };
                                s0.scan_coarse_row_tail(
                                    corr_row,
                                    by,
                                    bx,
                                    &mut band.best[0],
                                    &mut min_needed[0],
                                    &mut min_factor[0],
                                );
                                s1.scan_coarse_row_tail(
                                    corr_row,
                                    by,
                                    bx,
                                    &mut band.best[1],
                                    &mut min_needed[1],
                                    &mut min_factor[1],
                                );
                                continue;
                            }
                        }
                        for (id, scan) in scans.iter().enumerate() {
                            if let Some((max_by, s)) = scan {
                                if by < s.t_by {
                                    s.scan_coarse_row(
                                        corr_row,
                                        by,
                                        &mut band.best[id],
                                        &mut min_needed[id],
                                        &mut min_factor[id],
                                    );
                                } else if by <= *max_by {
                                    s.scan_bottom_tail_row(
                                        corr_row,
                                        by,
                                        &mut band.best[id],
                                        &mut min_needed[id],
                                        &mut min_factor[id],
                                    );
                                }
                            }
                        }
                    }
                }
            };
            if p4_threads > 1 {
                if let Some(p) = pool {
                    p.for_each_mut(&mut bands, phase4);
                } else {
                    phase4(0, &mut bands[0]);
                }
            } else {
                phase4(0, &mut bands[0]);
            }
            for band in bands {
                for id in 0..2 {
                    let cand = band.best[id];
                    let better = cand.score > acc[id].score
                        || (cand.score == acc[id].score
                            && (cand.at.1, cand.at.0) < (acc[id].at.1, acc[id].at.0));
                    if better {
                        acc[id] = cand;
                    }
                }
            }
        }
        // Handle any active template that didn't qualify for 2x2 coarse path (e.g. tiny or high-freq custom template).
        for id in 0..2 {
            if self.active[id] && !self.coarse_ok[id] {
                acc[id] = direct_ncc_fallback(&self.gray, w, h, &buttons[id], avx2);
            }
        }
        acc
    }
}

#[derive(Default)]
struct HudScratch {
    gray: Vec<u8>,
    mask_bits: Vec<u64>,
    morph_scratch: Vec<u64>,
    cc_scratch: crate::regions::RegionScratch,
    boxes: Vec<[usize; 4]>,
    area_row: Vec<f32>,
}

#[derive(Default)]
struct BgrIntegral {
    stride: usize,
    sum_b: Vec<u32>,
    sum_g: Vec<u32>,
    sum_r: Vec<u32>,
    sum2_u32: Vec<u32>,
    sum2_u64: Vec<u64>,
}

impl BgrIntegral {
    fn build_from_bgr(
        &mut self,
        src: &[u8],
        src_stride: usize,
        w: usize,
        h: usize,
        need_u64_sq: bool,
    ) {
        let stride = w + 1;
        let len = stride * (h + 1);
        self.stride = stride;
        self.sum_b.resize(len, 0);
        self.sum_g.resize(len, 0);
        self.sum_r.resize(len, 0);
        self.sum_b[..stride].fill(0);
        self.sum_g[..stride].fill(0);
        self.sum_r[..stride].fill(0);
        if need_u64_sq {
            self.sum2_u64.resize(len, 0);
            self.sum2_u64[..stride].fill(0);
        } else {
            self.sum2_u32.resize(len, 0);
            self.sum2_u32[..stride].fill(0);
        }
        for ry in 0..h {
            let row = &src[ry * src_stride..][..w * 3];
            let prev_off = ry * stride;
            let cur_off = (ry + 1) * stride;
            let (pb, cb) = self.sum_b.split_at_mut(cur_off);
            let prev_b = &pb[prev_off..];
            let dst_b = &mut cb[..stride];
            let (pg, cg) = self.sum_g.split_at_mut(cur_off);
            let prev_g = &pg[prev_off..];
            let dst_g = &mut cg[..stride];
            let (pr, cr) = self.sum_r.split_at_mut(cur_off);
            let prev_r = &pr[prev_off..];
            let dst_r = &mut cr[..stride];
            dst_b[0] = 0;
            dst_g[0] = 0;
            dst_r[0] = 0;
            if need_u64_sq {
                let (p2, c2) = self.sum2_u64.split_at_mut(cur_off);
                let prev_2 = &p2[prev_off..];
                let dst_2 = &mut c2[..stride];
                dst_2[0] = 0;
                let (mut rb, mut rg, mut rr, mut r2) = (0u32, 0u32, 0u32, 0u64);
                for (rx, p) in row.as_chunks::<3>().0.iter().enumerate() {
                    let (b, g, r) = (u32::from(p[0]), u32::from(p[1]), u32::from(p[2]));
                    rb = rb.wrapping_add(b);
                    rg = rg.wrapping_add(g);
                    rr = rr.wrapping_add(r);
                    r2 += u64::from(b * b + g * g + r * r);
                    dst_b[rx + 1] = prev_b[rx + 1].wrapping_add(rb);
                    dst_g[rx + 1] = prev_g[rx + 1].wrapping_add(rg);
                    dst_r[rx + 1] = prev_r[rx + 1].wrapping_add(rr);
                    dst_2[rx + 1] = prev_2[rx + 1] + r2;
                }
            } else {
                let (p2, c2) = self.sum2_u32.split_at_mut(cur_off);
                let prev_2 = &p2[prev_off..];
                let dst_2 = &mut c2[..stride];
                dst_2[0] = 0;
                let (mut rb, mut rg, mut rr, mut r2) = (0u32, 0u32, 0u32, 0u32);
                for (rx, p) in row.as_chunks::<3>().0.iter().enumerate() {
                    let (b, g, r) = (u32::from(p[0]), u32::from(p[1]), u32::from(p[2]));
                    rb = rb.wrapping_add(b);
                    rg = rg.wrapping_add(g);
                    rr = rr.wrapping_add(r);
                    r2 = r2.wrapping_add(b * b + g * g + r * r);
                    dst_b[rx + 1] = prev_b[rx + 1].wrapping_add(rb);
                    dst_g[rx + 1] = prev_g[rx + 1].wrapping_add(rg);
                    dst_r[rx + 1] = prev_r[rx + 1].wrapping_add(rr);
                    dst_2[rx + 1] = prev_2[rx + 1].wrapping_add(r2);
                }
            }
        }
    }
}

#[inline]
fn otsu_threshold_u8(gray: &[u8]) -> u8 {
    if gray.is_empty() {
        return 0;
    }
    let mut h = [0u32; 256];
    for &p in gray {
        h[usize::from(p)] += 1;
    }
    let scale = 1.0 / (gray.len() as f64);
    let mut mu = 0.0f64;
    for (i, &c) in h.iter().enumerate() {
        mu += (i as f64) * f64::from(c);
    }
    mu *= scale;
    let eps = f64::from(f32::EPSILON);
    let mut mu1 = 0.0f64;
    let mut q1 = 0.0f64;
    let mut max_sigma = 0.0f64;
    let mut max_val = 0u8;
    for (i, &c) in h.iter().enumerate() {
        let p_i = f64::from(c) * scale;
        mu1 *= q1;
        q1 += p_i;
        let q2 = 1.0 - q1;
        if q1.min(q2) < eps || q1.max(q2) > 1.0 - eps {
            continue;
        }
        mu1 = (mu1 + (i as f64) * p_i) / q1;
        let mu2 = (mu - q1 * mu1) / q2;
        let sigma = q1 * q2 * (mu1 - mu2) * (mu1 - mu2);
        if sigma > max_sigma {
            max_sigma = sigma;
            max_val = i as u8;
        }
    }
    max_val
}

#[allow(clippy::too_many_arguments)]
fn mask_glyph_feature_downscale(
    mask: &crate::regions::Mask,
    bx: usize,
    by: usize,
    bw: usize,
    bh: usize,
    dst_w: usize,
    dst_h: usize,
    area_row: &mut Vec<f32>,
    out: &mut [f32; 24 * 32],
) {
    out.fill(0.0);
    let scale_x = bw as f64 / dst_w as f64;
    let scale_y = bh as f64 / dst_h as f64;
    let inv_area = (255.0 / (scale_x * scale_y)) as f32;
    let mut x_spans = [(0usize, 0usize, 0.0f32, 0.0f32); 24];
    for (dx, span) in x_spans[..dst_w].iter_mut().enumerate() {
        let fx0 = dx as f64 * scale_x;
        let fx1 = (dx + 1) as f64 * scale_x;
        let sx0 = fx0.floor() as usize;
        let sx1 = (fx1.ceil() as usize).min(bw);
        let wl = if sx0 + 1 >= sx1 {
            (fx1 - fx0) as f32
        } else {
            ((sx0 + 1) as f64 - fx0) as f32
        };
        let wr = if sx0 + 1 >= sx1 {
            0.0
        } else {
            (fx1 - (sx1 - 1) as f64) as f32
        };
        *span = (sx0, sx1, wl, wr);
    }
    area_row.resize(bw, 0.0);
    let off_x = (24 - dst_w) / 2;
    let off_y = (32 - dst_h) / 2;
    for dy in 0..dst_h {
        let fy0 = dy as f64 * scale_y;
        let fy1 = (dy + 1) as f64 * scale_y;
        let sy0 = fy0.floor() as usize;
        let sy1 = (fy1.ceil() as usize).min(bh);
        if sy0 + 1 >= sy1 {
            let w0 = (fy1 - fy0) as f32;
            for (sx, slot) in area_row[..bw].iter_mut().enumerate() {
                *slot = if mask.has(bx + sx, by + sy0) { w0 } else { 0.0 };
            }
        } else {
            let wt = ((sy0 + 1) as f64 - fy0) as f32;
            let wb = (fy1 - (sy1 - 1) as f64) as f32;
            for (sx, slot) in area_row[..bw].iter_mut().enumerate() {
                let mut v = if mask.has(bx + sx, by + sy0) { wt } else { 0.0 };
                for sy in (sy0 + 1)..(sy1 - 1) {
                    if mask.has(bx + sx, by + sy) {
                        v += 1.0;
                    }
                }
                if mask.has(bx + sx, by + sy1 - 1) {
                    v += wb;
                }
                *slot = v;
            }
        }
        let dst_row = &mut out[(off_y + dy) * 24 + off_x..][..dst_w];
        for (dst, &(sx0, sx1, wl, wr)) in dst_row.iter_mut().zip(&x_spans[..dst_w]) {
            let h = if sx0 + 1 >= sx1 {
                area_row[sx0] * wl
            } else {
                let mut mid = 0.0f32;
                for &v in &area_row[sx0 + 1..sx1 - 1] {
                    mid += v;
                }
                area_row[sx0] * wl + mid + area_row[sx1 - 1] * wr
            };
            let p = (h * inv_area).round_ties_even().clamp(0.0, 255.0) as u8;
            *dst = f32::from(p) / 255.0;
        }
    }
}

#[derive(Default)]
struct ButtonCache {
    pool: Option<Arc<WorkPool>>,
    workspace: Option<ButtonWorkspace>,
    hud: HudScratch,
    text_union: BgrIntegral,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum ScreenState {
    Board,
    Start([f64; 2]),
    Restart([f64; 2]),
    ResultPending,
    SkinModal,
    UnknownDark,
}

impl ScreenState {
    pub(crate) fn is_result(&self) -> bool {
        matches!(self, Self::Restart(_) | Self::ResultPending)
    }

    pub(crate) fn playable(
        &self,
        f: &Frame,
        cfg: &Config,
        screen: &Screen,
        d: &crate::vision::Detection,
    ) -> bool {
        match self {
            Self::Board => true,
            Self::UnknownDark => screen.dark_board_score(f, cfg, d).is_some(),
            _ => false,
        }
    }
}

#[derive(Clone, Copy)]
struct BgrHaarWavelet {
    lx0: usize,
    ly0: usize,
    lx1: usize,
    ly1: usize,
    rx0: usize,
    ry0: usize,
    rx1: usize,
    ry1: usize,
    inv_al: f32,
    inv_ar: f32,
    scale: f32,
    ct: [f32; 3],
}

#[derive(Clone, Copy)]
struct BgrCheckpoint {
    end_idx: usize,
    rem_norm_sq: f32,
}

fn build_bgr_wavelets(
    bytes: &[u8],
    w: usize,
    h: usize,
    mean: [f64; 3],
    norm_sq: f64,
) -> (Vec<BgrHaarWavelet>, Vec<BgrCheckpoint>) {
    if norm_sq <= f64::EPSILON || w * h < 16 {
        return (Vec::new(), Vec::new());
    }
    let ps_stride = w + 1;
    let mut ps = vec![[0.0f64; 3]; ps_stride * (h + 1)];
    for y in 0..h {
        let mut rs = [0.0f64; 3];
        let row = &bytes[y * w * 3..(y + 1) * w * 3];
        for (x, p) in row.as_chunks::<3>().0.iter().enumerate() {
            for c in 0..3 {
                rs[c] += f64::from(p[c]) - mean[c];
                ps[(y + 1) * ps_stride + x + 1][c] = ps[y * ps_stride + x + 1][c] + rs[c];
            }
        }
    }
    let rect_sum = |x0: usize, y0: usize, x1: usize, y1: usize| -> [f64; 3] {
        let a = ps[y1 * ps_stride + x1];
        let b = ps[y0 * ps_stride + x1];
        let c = ps[y1 * ps_stride + x0];
        let d = ps[y0 * ps_stride + x0];
        [
            a[0] - b[0] - c[0] + d[0],
            a[1] - b[1] - c[1] + d[1],
            a[2] - b[2] - c[2] + d[2],
        ]
    };
    let sq3 = |v: [f64; 3]| v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    let best_split = |x0: usize, y0: usize, x1: usize, y1: usize| -> (f64, bool, usize) {
        let s_all = rect_sum(x0, y0, x1, y1);
        let area_all = ((x1 - x0) * (y1 - y0)) as f64;
        let base = sq3(s_all) / area_all;
        let mut best_gain = 0.0f64;
        let mut split_x = true;
        let mut best_pos = 0usize;
        for xm in x0 + 1..x1 {
            let sl = rect_sum(x0, y0, xm, y1);
            let sr = [s_all[0] - sl[0], s_all[1] - sl[1], s_all[2] - sl[2]];
            let al = ((xm - x0) * (y1 - y0)) as f64;
            let ar = area_all - al;
            let gain = sq3(sl) / al + sq3(sr) / ar - base;
            if gain > best_gain {
                best_gain = gain;
                split_x = true;
                best_pos = xm;
            }
        }
        for ym in y0 + 1..y1 {
            let sl = rect_sum(x0, y0, x1, ym);
            let sr = [s_all[0] - sl[0], s_all[1] - sl[1], s_all[2] - sl[2]];
            let al = ((x1 - x0) * (ym - y0)) as f64;
            let ar = area_all - al;
            let gain = sq3(sl) / al + sq3(sr) / ar - base;
            if gain > best_gain {
                best_gain = gain;
                split_x = false;
                best_pos = ym;
            }
        }
        (best_gain, split_x, best_pos)
    };
    let max_wavelets = 31usize.min((w * h) / 4);
    let mut boxes = vec![(0usize, 0usize, w, h, best_split(0, 0, w, h))];
    let mut wavelets = Vec::with_capacity(max_wavelets);
    let mut captured = 0.0f64;
    let mut captured_at = Vec::with_capacity(max_wavelets + 1);
    captured_at.push(0.0f64);
    while wavelets.len() < max_wavelets {
        let Some((best_i, _)) = boxes
            .iter()
            .enumerate()
            .max_by(|a, b| a.1 .4 .0.total_cmp(&b.1 .4 .0))
        else {
            break;
        };
        if boxes[best_i].4 .0 <= 1e-9 {
            break;
        }
        let (x0, y0, x1, y1, (gain, split_x, pos)) = boxes.swap_remove(best_i);
        let ((lx0, ly0, lx1, ly1), (rx0, ry0, rx1, ry1)) = if split_x {
            ((x0, y0, pos, y1), (pos, y0, x1, y1))
        } else {
            ((x0, y0, x1, pos), (x0, pos, x1, y1))
        };
        let al = ((lx1 - lx0) * (ly1 - ly0)) as f64;
        let ar = ((rx1 - rx0) * (ry1 - ry0)) as f64;
        let sl = rect_sum(lx0, ly0, lx1, ly1);
        let sr = rect_sum(rx0, ry0, rx1, ry1);
        let scale = (al * ar / (al + ar)).sqrt();
        let ct = [
            ((sl[0] / al - sr[0] / ar) * scale) as f32,
            ((sl[1] / al - sr[1] / ar) * scale) as f32,
            ((sl[2] / al - sr[2] / ar) * scale) as f32,
        ];
        captured += gain;
        wavelets.push(BgrHaarWavelet {
            lx0,
            ly0,
            lx1,
            ly1,
            rx0,
            ry0,
            rx1,
            ry1,
            inv_al: (1.0 / al) as f32,
            inv_ar: (1.0 / ar) as f32,
            scale: scale as f32,
            ct,
        });
        captured_at.push(captured);
        boxes.push((lx0, ly0, lx1, ly1, best_split(lx0, ly0, lx1, ly1)));
        boxes.push((rx0, ry0, rx1, ry1, best_split(rx0, ry0, rx1, ry1)));
    }
    let mut checkpoints = Vec::new();
    let mut prev = 0usize;
    for target in [2usize, 4, 8, 16, 31] {
        let end = target.min(wavelets.len());
        if end > prev {
            let rem = (norm_sq - captured_at[end]).max(0.0);
            checkpoints.push(BgrCheckpoint {
                end_idx: end,
                rem_norm_sq: (rem * (1.0 + 1e-3) + 1e-3) as f32,
            });
            prev = end;
        }
    }
    (wavelets, checkpoints)
}

struct ScreenTextScratch {
    resized: Mat,
    integral: BgrIntegral,
}

/// Text and search bounds are calibrated in the original 553 x 1050 client.
struct ScreenText {
    #[cfg(test)]
    text: Mat,
    area: Rect,
    tw: usize,
    th: usize,
    pixels: Vec<u8>,
    mean: [f64; 3],
    t_norm: f64,
    wavelets: Vec<BgrHaarWavelet>,
    checkpoints: Vec<BgrCheckpoint>,
    scratch: RefCell<ScreenTextScratch>,
}

impl ScreenText {
    fn new(png: &[u8], area: Rect) -> Result<Self> {
        let text = decode_mat(png, imgcodecs::IMREAD_COLOR).map_err(|e| e.to_string())?;
        let (tw, th) = (text.cols() as usize, text.rows() as usize);
        let (rw, rh) = (area.width as usize, area.height as usize);
        if tw == 0 || th == 0 || tw > rw || th > rh {
            return Err("UI 文本模板尺寸无效".into());
        }
        let bytes = text.data_bytes().map_err(|e| e.to_string())?.to_vec();
        let n = (tw * th) as f64;
        let mut sums = [0f64; 3];
        for p in bytes.as_chunks::<3>().0 {
            sums[0] += f64::from(p[0]);
            sums[1] += f64::from(p[1]);
            sums[2] += f64::from(p[2]);
        }
        let mean = [sums[0] / n, sums[1] / n, sums[2] / n];
        let mut norm_sq = 0.;
        for p in bytes.as_chunks::<3>().0 {
            for c in 0..3 {
                let d = f64::from(p[c]) - mean[c];
                norm_sq += d * d;
            }
        }
        let t_norm = norm_sq.sqrt();
        let (wavelets, checkpoints) = build_bgr_wavelets(&bytes, tw, th, mean, norm_sq);
        Ok(Self {
            #[cfg(test)]
            text,
            area,
            tw,
            th,
            pixels: bytes,
            mean,
            t_norm,
            wavelets,
            checkpoints,
            scratch: RefCell::new(ScreenTextScratch {
                resized: Mat::default(),
                integral: BgrIntegral::default(),
            }),
        })
    }

    fn is_solid_direct(&self, f: &Frame) -> bool {
        let a = self.area;
        let (x0, y0, w, h) = (
            a.x as usize,
            a.y as usize,
            a.width as usize,
            a.height as usize,
        );
        let f_stride = f.width * 3;
        let first = &f.bgr[y0 * f_stride + x0 * 3..][..3];
        (y0..y0 + h).all(|ry| {
            f.bgr[ry * f_stride + x0 * 3..ry * f_stride + (x0 + w) * 3]
                .as_chunks::<3>()
                .0
                .iter()
                .all(|p| p == first)
        })
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn finish_scalar_candidate(
        &self,
        integral: &BgrIntegral,
        ox: usize,
        oy: usize,
        rx: usize,
        ry: usize,
        sb: f64,
        sg: f64,
        sr: f64,
        variance: f64,
        mut dot_c: f32,
        mut ic2: f32,
        start_cp: usize,
        src: &[u8],
        src_stride: usize,
        avx2: bool,
        peak: &mut f64,
        at: &mut (usize, usize),
        cur_thresh: &mut f64,
        thresh_norm_f32: &mut f32,
        min_factor: &mut f64,
    ) -> bool {
        if variance <= 1e-6 {
            return false;
        }
        let stride = integral.stride;
        let var_f32 = variance as f32;
        let t_sqrt_v = *thresh_norm_f32 * var_f32.sqrt();
        let mut prev_idx = if start_cp == 0 {
            0
        } else {
            self.checkpoints[start_cp - 1].end_idx
        };
        let gx = ox + rx;
        let gy = oy + ry;
        let sb_p = &integral.sum_b;
        let sg_p = &integral.sum_g;
        let sr_p = &integral.sum_r;
        for cp in &self.checkpoints[start_cp..] {
            for wv in &self.wavelets[prev_idx..cp.end_idx] {
                let lt = (gy + wv.ly0) * stride;
                let lb = (gy + wv.ly1) * stride;
                let rt = (gy + wv.ry0) * stride;
                let rb = (gy + wv.ry1) * stride;
                let (lx0, lx1, rx0, rx1) = (gx + wv.lx0, gx + wv.lx1, gx + wv.rx0, gx + wv.rx1);
                for (plane, ct) in [(sb_p, wv.ct[0]), (sg_p, wv.ct[1]), (sr_p, wv.ct[2])] {
                    let bl = plane[lb + lx1]
                        .wrapping_sub(plane[lt + lx1])
                        .wrapping_sub(plane[lb + lx0].wrapping_sub(plane[lt + lx0]))
                        as f32;
                    let br = plane[rb + rx1]
                        .wrapping_sub(plane[rt + rx1])
                        .wrapping_sub(plane[rb + rx0].wrapping_sub(plane[rt + rx0]))
                        as f32;
                    let ci = (bl * wv.inv_al - br * wv.inv_ar) * wv.scale;
                    dot_c += ci * ct;
                    ic2 += ci * ci;
                }
            }
            prev_idx = cp.end_idx;
            let rhs = t_sqrt_v - dot_c;
            if rhs > 0.0 && (var_f32 - ic2).max(0.0) * cp.rem_norm_sq < rhs * rhs {
                return false;
            }
        }
        let dot_it = dot_u8_rect(
            src,
            src_stride,
            rx * 3,
            ry,
            &self.pixels,
            self.tw * 3,
            self.th,
            avx2,
        ) as f64;
        let c_val = dot_it - (self.mean[0] * sb + self.mean[1] * sg + self.mean[2] * sr);
        if c_val <= 0. || c_val * c_val < *min_factor * variance {
            return false;
        }
        let sim = (c_val / (self.t_norm * variance.sqrt())).clamp(-1., 1.);
        if sim > *peak {
            *peak = sim;
            *at = (rx, ry);
            if sim > *cur_thresh {
                *cur_thresh = sim;
                *thresh_norm_f32 = (*cur_thresh * self.t_norm * (1.0 - 1e-5)) as f32;
                *min_factor = (*cur_thresh * self.t_norm).powi(2) * (1.0 - 1e-12);
                return true;
            }
        }
        false
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn search_row_avx2(
        &self,
        integral: &BgrIntegral,
        ox: usize,
        oy: usize,
        ry: usize,
        rx_count: usize,
        src: &[u8],
        src_stride: usize,
        peak: &mut f64,
        at: &mut (usize, usize),
        cur_thresh: &mut f64,
        thresh_norm_f32: &mut f32,
        min_factor: &mut f64,
    ) -> usize {
        use std::arch::x86_64::*;
        let (tw, th) = (self.tw, self.th);
        let stride = integral.stride;
        let gy = oy + ry;
        let sb_ptr = integral.sum_b.as_ptr();
        let sg_ptr = integral.sum_g.as_ptr();
        let sr_ptr = integral.sum_r.as_ptr();
        let s2_ptr = integral.sum2_u32.as_ptr();

        let v_inv_area = _mm256_set1_pd(1.0 / (tw * th) as f64);
        let v_eps = _mm256_set1_ps(1e-6);
        let v_zero = _mm256_setzero_ps();
        let mut v_thresh = _mm256_set1_ps(*thresh_norm_f32);
        let v_rem0 = _mm256_set1_ps(self.checkpoints[0].rem_norm_sq);
        let v_rem1 = _mm256_set1_ps(self.checkpoints[1].rem_norm_sq);

        #[inline(always)]
        unsafe fn rect_i32_8(
            ptr: *const u32,
            stride: usize,
            y0: usize,
            y1: usize,
            x0: usize,
            x1: usize,
        ) -> __m256i {
            let r0 = y0 * stride;
            let r1 = y1 * stride;
            _mm256_sub_epi32(
                _mm256_sub_epi32(
                    _mm256_loadu_si256(ptr.add(r1 + x1).cast()),
                    _mm256_loadu_si256(ptr.add(r0 + x1).cast()),
                ),
                _mm256_sub_epi32(
                    _mm256_loadu_si256(ptr.add(r1 + x0).cast()),
                    _mm256_loadu_si256(ptr.add(r0 + x0).cast()),
                ),
            )
        }

        let mut rx = 0usize;
        while rx + 8 <= rx_count {
            let gx = ox + rx;
            let sb_i = rect_i32_8(sb_ptr, stride, gy, gy + th, gx, gx + tw);
            let sg_i = rect_i32_8(sg_ptr, stride, gy, gy + th, gx, gx + tw);
            let sr_i = rect_i32_8(sr_ptr, stride, gy, gy + th, gx, gx + tw);
            let s2_i = rect_i32_8(s2_ptr, stride, gy, gy + th, gx, gx + tw);

            let sb_lo = _mm256_cvtepi32_pd(_mm256_castsi256_si128(sb_i));
            let sg_lo = _mm256_cvtepi32_pd(_mm256_castsi256_si128(sg_i));
            let sr_lo = _mm256_cvtepi32_pd(_mm256_castsi256_si128(sr_i));
            let s2_lo = _mm256_cvtepi32_pd(_mm256_castsi256_si128(s2_i));
            let sq_lo = _mm256_add_pd(
                _mm256_add_pd(_mm256_mul_pd(sb_lo, sb_lo), _mm256_mul_pd(sg_lo, sg_lo)),
                _mm256_mul_pd(sr_lo, sr_lo),
            );
            let v_lo = _mm256_sub_pd(s2_lo, _mm256_mul_pd(sq_lo, v_inv_area));

            let sb_hi = _mm256_cvtepi32_pd(_mm256_extracti128_si256::<1>(sb_i));
            let sg_hi = _mm256_cvtepi32_pd(_mm256_extracti128_si256::<1>(sg_i));
            let sr_hi = _mm256_cvtepi32_pd(_mm256_extracti128_si256::<1>(sr_i));
            let s2_hi = _mm256_cvtepi32_pd(_mm256_extracti128_si256::<1>(s2_i));
            let sq_hi = _mm256_add_pd(
                _mm256_add_pd(_mm256_mul_pd(sb_hi, sb_hi), _mm256_mul_pd(sg_hi, sg_hi)),
                _mm256_mul_pd(sr_hi, sr_hi),
            );
            let v_hi = _mm256_sub_pd(s2_hi, _mm256_mul_pd(sq_hi, v_inv_area));

            let var_f32 = _mm256_insertf128_ps::<1>(
                _mm256_castps128_ps256(_mm256_cvtpd_ps(v_lo)),
                _mm256_cvtpd_ps(v_hi),
            );
            let valid_var = _mm256_cmp_ps::<_CMP_GT_OQ>(var_f32, v_eps);
            if _mm256_movemask_ps(valid_var) == 0 {
                rx += 8;
                continue;
            }
            let t_sqrt_v = _mm256_mul_ps(v_thresh, _mm256_sqrt_ps(var_f32));
            let mut dot_c = v_zero;
            let mut ic2 = v_zero;
            for wv in &self.wavelets[..2] {
                let v_inv_al = _mm256_set1_ps(wv.inv_al);
                let v_inv_ar = _mm256_set1_ps(wv.inv_ar);
                let v_scale = _mm256_set1_ps(wv.scale);
                let (ly0, ly1, lx0, lx1) = (gy + wv.ly0, gy + wv.ly1, gx + wv.lx0, gx + wv.lx1);
                let (ry0, ry1, rx0, rx1) = (gy + wv.ry0, gy + wv.ry1, gx + wv.rx0, gx + wv.rx1);
                for (plane, ct) in [(sb_ptr, wv.ct[0]), (sg_ptr, wv.ct[1]), (sr_ptr, wv.ct[2])] {
                    let bl = _mm256_cvtepi32_ps(rect_i32_8(plane, stride, ly0, ly1, lx0, lx1));
                    let br = _mm256_cvtepi32_ps(rect_i32_8(plane, stride, ry0, ry1, rx0, rx1));
                    let ci = _mm256_mul_ps(
                        _mm256_sub_ps(_mm256_mul_ps(bl, v_inv_al), _mm256_mul_ps(br, v_inv_ar)),
                        v_scale,
                    );
                    dot_c = _mm256_add_ps(dot_c, _mm256_mul_ps(ci, _mm256_set1_ps(ct)));
                    ic2 = _mm256_add_ps(ic2, _mm256_mul_ps(ci, ci));
                }
            }
            let rhs0 = _mm256_sub_ps(t_sqrt_v, dot_c);
            let rem0 = _mm256_max_ps(v_zero, _mm256_sub_ps(var_f32, ic2));
            let pass0 = _mm256_and_ps(
                valid_var,
                _mm256_or_ps(
                    _mm256_cmp_ps::<_CMP_LE_OQ>(rhs0, v_zero),
                    _mm256_cmp_ps::<_CMP_GE_OQ>(
                        _mm256_mul_ps(rem0, v_rem0),
                        _mm256_mul_ps(rhs0, rhs0),
                    ),
                ),
            );
            if _mm256_movemask_ps(pass0) == 0 {
                rx += 8;
                continue;
            }
            for wv in &self.wavelets[2..4] {
                let v_inv_al = _mm256_set1_ps(wv.inv_al);
                let v_inv_ar = _mm256_set1_ps(wv.inv_ar);
                let v_scale = _mm256_set1_ps(wv.scale);
                let (ly0, ly1, lx0, lx1) = (gy + wv.ly0, gy + wv.ly1, gx + wv.lx0, gx + wv.lx1);
                let (ry0, ry1, rx0, rx1) = (gy + wv.ry0, gy + wv.ry1, gx + wv.rx0, gx + wv.rx1);
                for (plane, ct) in [(sb_ptr, wv.ct[0]), (sg_ptr, wv.ct[1]), (sr_ptr, wv.ct[2])] {
                    let bl = _mm256_cvtepi32_ps(rect_i32_8(plane, stride, ly0, ly1, lx0, lx1));
                    let br = _mm256_cvtepi32_ps(rect_i32_8(plane, stride, ry0, ry1, rx0, rx1));
                    let ci = _mm256_mul_ps(
                        _mm256_sub_ps(_mm256_mul_ps(bl, v_inv_al), _mm256_mul_ps(br, v_inv_ar)),
                        v_scale,
                    );
                    dot_c = _mm256_add_ps(dot_c, _mm256_mul_ps(ci, _mm256_set1_ps(ct)));
                    ic2 = _mm256_add_ps(ic2, _mm256_mul_ps(ci, ci));
                }
            }
            let rhs1 = _mm256_sub_ps(t_sqrt_v, dot_c);
            let rem1 = _mm256_max_ps(v_zero, _mm256_sub_ps(var_f32, ic2));
            let pass1 = _mm256_and_ps(
                pass0,
                _mm256_or_ps(
                    _mm256_cmp_ps::<_CMP_LE_OQ>(rhs1, v_zero),
                    _mm256_cmp_ps::<_CMP_GE_OQ>(
                        _mm256_mul_ps(rem1, v_rem1),
                        _mm256_mul_ps(rhs1, rhs1),
                    ),
                ),
            );
            let mut mask = _mm256_movemask_ps(pass1) as u32;
            if mask != 0 {
                let mut sb_a = [0i32; 8];
                let mut sg_a = [0i32; 8];
                let mut sr_a = [0i32; 8];
                let mut var_a = [0.0f64; 8];
                let mut dot_a = [0.0f32; 8];
                let mut ic2_a = [0.0f32; 8];
                _mm256_storeu_si256(sb_a.as_mut_ptr().cast(), sb_i);
                _mm256_storeu_si256(sg_a.as_mut_ptr().cast(), sg_i);
                _mm256_storeu_si256(sr_a.as_mut_ptr().cast(), sr_i);
                _mm256_storeu_pd(var_a.as_mut_ptr(), v_lo);
                _mm256_storeu_pd(var_a.as_mut_ptr().add(4), v_hi);
                _mm256_storeu_ps(dot_a.as_mut_ptr(), dot_c);
                _mm256_storeu_ps(ic2_a.as_mut_ptr(), ic2);
                while mask != 0 {
                    let lane = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    if self.finish_scalar_candidate(
                        integral,
                        ox,
                        oy,
                        rx + lane,
                        ry,
                        f64::from(sb_a[lane]),
                        f64::from(sg_a[lane]),
                        f64::from(sr_a[lane]),
                        var_a[lane],
                        dot_a[lane],
                        ic2_a[lane],
                        2,
                        src,
                        src_stride,
                        true,
                        peak,
                        at,
                        cur_thresh,
                        thresh_norm_f32,
                        min_factor,
                    ) {
                        v_thresh = _mm256_set1_ps(*thresh_norm_f32);
                    }
                }
            }
            rx += 8;
        }
        rx
    }

    fn search_integral(
        &self,
        integral: &BgrIntegral,
        ox: usize,
        oy: usize,
        src: &[u8],
        src_stride: usize,
    ) -> Option<(usize, usize)> {
        let (rw, rh) = (self.area.width as usize, self.area.height as usize);
        let (tw, th) = (self.tw, self.th);
        let use_u32_sq = tw * th <= 11_008;
        let area_f = (tw * th) as f64;
        let stride = integral.stride;
        let mut peak = f64::NEG_INFINITY;
        let mut at = (0usize, 0usize);
        let mut cur_thresh = 0.90f64;
        let mut thresh_norm_f32 = (cur_thresh * self.t_norm * (1.0 - 1e-5)) as f32;
        let mut min_factor = (cur_thresh * self.t_norm).powi(2) * (1.0 - 1e-12);
        #[cfg(target_arch = "x86_64")]
        let avx2 = is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let avx2 = false;
        let simd_ok = avx2
            && use_u32_sq
            && self.wavelets.len() >= 4
            && self.checkpoints.len() >= 2
            && self.checkpoints[0].end_idx == 2
            && self.checkpoints[1].end_idx == 4;
        let rx_count = rw - tw + 1;
        for ry in 0..=rh - th {
            let mut rx = 0usize;
            #[cfg(target_arch = "x86_64")]
            if simd_ok && rx_count >= 8 {
                // SAFETY: AVX2 support, u32 signed-range bounds, and integral row bounds verified.
                rx = unsafe {
                    self.search_row_avx2(
                        integral,
                        ox,
                        oy,
                        ry,
                        rx_count,
                        src,
                        src_stride,
                        &mut peak,
                        &mut at,
                        &mut cur_thresh,
                        &mut thresh_norm_f32,
                        &mut min_factor,
                    )
                };
            }
            let gy0 = (oy + ry) * stride;
            let gy1 = (oy + ry + th) * stride;
            for rx in rx..rx_count {
                let gx0 = ox + rx;
                let gx1 = gx0 + tw;
                let sb = f64::from(
                    integral.sum_b[gy1 + gx1]
                        .wrapping_sub(integral.sum_b[gy0 + gx1])
                        .wrapping_sub(
                            integral.sum_b[gy1 + gx0].wrapping_sub(integral.sum_b[gy0 + gx0]),
                        ),
                );
                let sg = f64::from(
                    integral.sum_g[gy1 + gx1]
                        .wrapping_sub(integral.sum_g[gy0 + gx1])
                        .wrapping_sub(
                            integral.sum_g[gy1 + gx0].wrapping_sub(integral.sum_g[gy0 + gx0]),
                        ),
                );
                let sr = f64::from(
                    integral.sum_r[gy1 + gx1]
                        .wrapping_sub(integral.sum_r[gy0 + gx1])
                        .wrapping_sub(
                            integral.sum_r[gy1 + gx0].wrapping_sub(integral.sum_r[gy0 + gx0]),
                        ),
                );
                let sum2 = if use_u32_sq {
                    f64::from(
                        integral.sum2_u32[gy1 + gx1]
                            .wrapping_sub(integral.sum2_u32[gy0 + gx1])
                            .wrapping_sub(
                                integral.sum2_u32[gy1 + gx0]
                                    .wrapping_sub(integral.sum2_u32[gy0 + gx0]),
                            ),
                    )
                } else {
                    ((integral.sum2_u64[gy1 + gx1] - integral.sum2_u64[gy0 + gx1])
                        - (integral.sum2_u64[gy1 + gx0] - integral.sum2_u64[gy0 + gx0]))
                        as f64
                };
                let variance = sum2 - (sb * sb + sg * sg + sr * sr) / area_f;
                self.finish_scalar_candidate(
                    integral,
                    ox,
                    oy,
                    rx,
                    ry,
                    sb,
                    sg,
                    sr,
                    variance,
                    0.0,
                    0.0,
                    0,
                    src,
                    src_stride,
                    avx2,
                    &mut peak,
                    &mut at,
                    &mut cur_thresh,
                    &mut thresh_norm_f32,
                    &mut min_factor,
                );
            }
        }
        (peak >= 0.90).then_some(at)
    }

    fn center(&self, f: &Frame) -> opencv::Result<Option<[f64; 2]>> {
        let a = self.area;
        let x = |n: i32| (n as f64 * f.width as f64 / 553.).round() as i32;
        let y = |n: i32| (n as f64 * f.height as f64 / 1050.).round() as i32;
        let bounds = Rect::new(
            x(a.x),
            y(a.y),
            x(a.x + a.width) - x(a.x),
            y(a.y + a.height) - y(a.y),
        );
        if bounds.empty() {
            return Ok(None);
        }
        if bounds.x < 0
            || bounds.y < 0
            || bounds.x + bounds.width > f.width as i32
            || bounds.y + bounds.height > f.height as i32
        {
            let image = crate::template::bgr(f)?;
            let _ = Mat::roi(&image, bounds)?;
            return Ok(None);
        }
        let (x0, y0, bx_w, bx_h) = (
            bounds.x as usize,
            bounds.y as usize,
            bounds.width as usize,
            bounds.height as usize,
        );
        let f_stride = f.width * 3;
        let first = &f.bgr[y0 * f_stride + x0 * 3..][..3];
        let all_equal = (y0..y0 + bx_h).all(|ry| {
            f.bgr[ry * f_stride + x0 * 3..ry * f_stride + (x0 + bx_w) * 3]
                .as_chunks::<3>()
                .0
                .iter()
                .all(|p| p == first)
        });
        if all_equal {
            return Ok(None);
        }
        if self.t_norm <= f64::EPSILON {
            return Ok(Some([
                bounds.x as f64 + (self.tw as f64 / 2.) * bounds.width as f64 / a.width as f64,
                bounds.y as f64 + (self.th as f64 / 2.) * bounds.height as f64 / a.height as f64,
            ]));
        }

        let ScreenTextScratch { resized, integral } = &mut *self.scratch.borrow_mut();

        let (rw, rh) = (a.width as usize, a.height as usize);
        let (src_slice, src_stride, src_base): (&[u8], usize, usize) =
            if bounds.width == a.width && bounds.height == a.height {
                (&f.bgr, f_stride, y0 * f_stride + x0 * 3)
            } else {
                let image = crate::template::bgr(f)?;
                let roi = Mat::roi(&image, bounds)?;
                imgproc::resize(&roi, resized, a.size(), 0., 0., imgproc::INTER_LINEAR)?;
                (resized.data_bytes()?, rw * 3, 0)
            };

        let need_u64_sq = self.tw * self.th > 11_008;
        integral.build_from_bgr(&src_slice[src_base..], src_stride, rw, rh, need_u64_sq);
        let hit = self.search_integral(integral, 0, 0, &src_slice[src_base..], src_stride);
        Ok(hit.map(|at| {
            [
                bounds.x as f64
                    + (at.0 as f64 + self.tw as f64 / 2.) * bounds.width as f64 / a.width as f64,
                bounds.y as f64
                    + (at.1 as f64 + self.th as f64 / 2.) * bounds.height as f64 / a.height as f64,
            ]
        }))
    }
}

pub struct Screen {
    digits: Vec<Vec<f32>>,
    buttons: Vec<ButtonTemplate>,
    skin_title: ScreenText,
    play_again: ScreenText,
    new_record: ScreenText,
    fft_threads: usize,
    cache: RefCell<ButtonCache>,
}
static OPENCV_THREADS: Mutex<Option<i32>> = Mutex::new(None);

pub(crate) fn configure_opencv_threads(threads: i32) -> Result<()> {
    let mut guard = OPENCV_THREADS.lock().unwrap_or_else(|e| e.into_inner());
    if *guard != Some(threads) {
        core::set_num_threads(threads).map_err(|e| e.to_string())?;
        *guard = Some(threads);
    }
    Ok(())
}

impl Screen {
    pub fn new(path: &Path, cfg: &Config) -> Result<Self> {
        let threads_cfg = cfg.i("cv2_threads");
        let threads = if threads_cfg <= 0 {
            1
        } else {
            threads_cfg.min(128) as i32
        };
        // Avoid mutating OpenCV's global thread pool concurrently across parallel unit tests.
        if cfg!(not(test)) || threads_cfg > 0 {
            configure_opencv_threads(threads)?;
        }
        let fft_threads = if threads_cfg <= 0 {
            thread::available_parallelism().map_or(1, |n| n.get().min(4))
        } else {
            (threads_cfg as usize).clamp(1, 6)
        };
        let mut digits = Vec::with_capacity(10);
        for id in 0..10 {
            // IMREAD_GRAYSCALE also preserves the codec's grayscale conversion for colored, user-supplied digit templates.
            let path = path.join(format!("digit_{id}.png"));
            let bytes = fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
            let mono = decode_mat(&bytes, imgcodecs::IMREAD_GRAYSCALE)
                .map_err(|e| format!("{}: {e}", path.display()))?;
            let glyph = GrayImage::from_raw(
                mono.cols() as u32,
                mono.rows() as u32,
                mono.data_bytes().map_err(|e| e.to_string())?.to_vec(),
            )
            .ok_or("模板像素尺寸无效")?;
            digits.push(normalized(&glyph).map_err(|e| e.to_string())?);
        }
        let mut buttons = Vec::with_capacity(2);
        for name in ["ui_start.png", "ui_restart.png"] {
            let f = Frame::read(&path.join(name))?;
            if !f.valid() {
                return Err(format!("按钮模板 {name} 尺寸无效"));
            }
            let pixels: Vec<_> = f.bgr.as_chunks::<3>().0.iter().map(|p| gray(p)).collect();
            buttons.push(ButtonTemplate::new(f.width, f.height, pixels));
        }
        Ok(Self {
            digits,
            buttons,
            skin_title: ScreenText::new(
                include_bytes!("../ui/skin_title.png"),
                Rect::new(190, 160, 173, 105),
            )?,
            play_again: ScreenText::new(
                include_bytes!("../ui/play_again.png"),
                Rect::new(175, 815, 203, 129),
            )?,
            new_record: ScreenText::new(
                include_bytes!("../ui/new_record.png"),
                Rect::new(195, 147, 163, 130),
            )?,
            fft_threads,
            cache: RefCell::default(),
        })
    }
    pub(crate) fn dark_board_score(
        &self,
        f: &Frame,
        c: &Config,
        d: &crate::vision::Detection,
    ) -> Option<i32> {
        d.aim()?;
        self.score(f, c)
            .filter(|_| crate::vision::clear_dark_board(f, d, c))
    }

    pub fn score(&self, f: &Frame, c: &Config) -> Option<i32> {
        self.read_score(f, std::array::from_fn(|i| c.at("score_roi", i)), false)
    }

    pub(crate) fn result_score(&self, f: &Frame) -> Option<i32> {
        // Both the leaderboard and the personal-best panel use large, light digits.
        self.read_score(f, [0.08, 0.19, 0.92, 0.43], true)
    }

    fn read_score(&self, f: &Frame, bounds: [f64; 4], light: bool) -> Option<i32> {
        if !f.valid() {
            return None;
        }
        let [l, t, r, b] = [
            (bounds[0] * f.width as f64) as isize,
            (bounds[1] * f.height as f64) as isize,
            (bounds[2] * f.width as f64) as isize,
            (bounds[3] * f.height as f64) as isize,
        ];
        if l < 0 || t < 0 || l >= r || t >= b || r > f.width as isize || b > f.height as isize {
            return None;
        }
        let (l, t, r, b) = (l as usize, t as usize, r as usize, b as usize);
        let (rw, rh) = (r - l, b - t);
        #[cfg(target_arch = "x86_64")]
        let avx2 = is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let avx2 = false;
        let cache = &mut *self.cache.borrow_mut();
        let hud = &mut cache.hud;
        hud.gray.resize(rw * rh, 0);
        for y in 0..rh {
            bgr_row_to_gray(
                &f.bgr[((t + y) * f.width + l) * 3..][..rw * 3],
                &mut hud.gray[y * rw..(y + 1) * rw],
                false,
                avx2,
            );
        }
        if light {
            hud.gray.iter_mut().for_each(|p| *p = !*p);
        }
        let thresh = otsu_threshold_u8(&hud.gray);
        let mut mask = crate::regions::Mask::from_le_threshold_into(
            &hud.gray,
            rw,
            rh,
            thresh,
            &mut hud.mask_bits,
        );
        // 3x3 MORPH_CLOSE with BORDER_CONSTANT matches OpenCV's default kernel & border semantics bit-for-bit.
        mask.close_rect(1, &mut hud.morph_scratch);
        if light {
            // Colored confetti can touch a digit on the results panel.
            mask.open_rect((rh / 60).max(1), &mut hud.morph_scratch);
        }
        let height_ratio = if light { 0.25 } else { 0.35 };
        let min_height = 6.max((height_ratio * rh as f64) as i32);
        hud.boxes.clear();
        {
            let regions = mask.spans_with(&mut hud.cc_scratch);
            for s in regions.stats.iter().skip(1) {
                if s[3] >= min_height && s[4] >= 25 {
                    hud.boxes
                        .push([s[0] as usize, s[1] as usize, s[2] as usize, s[3] as usize]);
                }
            }
        }
        if hud.boxes.is_empty() {
            mask.recycle(&mut hud.mask_bits);
            return None;
        }
        hud.boxes.sort_by_key(|rect| rect[0]);
        let mut feat = [0.0f32; 24 * 32];
        let mut total = 0i32;
        for &[bx, by, bw, bh] in &hud.boxes {
            let scale = (24. / bw as f64).min(32. / bh as f64);
            let dst_w = (bw as f64 * scale).round_ties_even().max(1.) as usize;
            let dst_h = (bh as f64 * scale).round_ties_even().max(1.) as usize;
            if dst_w <= bw && dst_h <= bh {
                mask_glyph_feature_downscale(
                    &mask,
                    bx,
                    by,
                    bw,
                    bh,
                    dst_w,
                    dst_h,
                    &mut hud.area_row,
                    &mut feat,
                );
            } else {
                let raw = GrayImage::from_fn(bw as u32, bh as u32, |x, y| {
                    image::Luma([if mask.has(bx + x as usize, by + y as usize) {
                        255
                    } else {
                        0
                    }])
                });
                let Ok(v) = glyph_feature(&raw) else {
                    mask.recycle(&mut hud.mask_bits);
                    return None;
                };
                feat.copy_from_slice(&v);
            }
            let length = feat.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>().sqrt() + 1e-6;
            for x in &mut feat {
                *x = (f64::from(*x) / length) as f32;
            }
            let mut best = (0usize, f64::NEG_INFINITY);
            for (id, tpl) in self.digits.iter().enumerate() {
                let score: f64 = feat
                    .iter()
                    .zip(tpl)
                    .map(|(&a, &b)| f64::from(a) * f64::from(b))
                    .sum();
                if score > best.1 {
                    best = (id, score);
                }
            }
            if best.1 < 0.80 {
                mask.recycle(&mut hud.mask_bits);
                return None;
            }
            let Some(next) = total
                .checked_mul(10)
                .and_then(|v| v.checked_add(best.0 as i32))
            else {
                mask.recycle(&mut hud.mask_bits);
                return None;
            };
            total = next;
        }
        mask.recycle(&mut hud.mask_bits);
        Some(total)
    }
    /// Input and returned click coordinates use the same recognition frame (after for_recognition).
    pub(crate) fn state(&self, f: &Frame, cfg: &Config) -> Result<ScreenState> {
        if !f.valid() {
            return Err("图像缓冲区尺寸无效".into());
        }
        let center = |text: &ScreenText| text.center(f).map_err(|e| e.to_string());
        let union_ready = if f.width == 553 && f.height == 1050 {
            if self.skin_title.is_solid_direct(f) {
                false
            } else {
                let f_stride = f.width * 3;
                let hit = {
                    let mut cache = self.cache.borrow_mut();
                    // Union of skin_title (190,160,173,105) and new_record (195,147,163,130).
                    cache.text_union.build_from_bgr(
                        &f.bgr[147 * f_stride + 190 * 3..],
                        f_stride,
                        173,
                        130,
                        false,
                    );
                    self.skin_title.search_integral(
                        &cache.text_union,
                        0,
                        13,
                        &f.bgr[160 * f_stride + 190 * 3..],
                        f_stride,
                    )
                };
                if hit.is_some() {
                    return Ok(ScreenState::SkinModal);
                }
                true
            }
        } else {
            if center(&self.skin_title)?.is_some() {
                return Ok(ScreenState::SkinModal);
            }
            false
        };
        if let Some((restart, at)) = self.button(f)? {
            return Ok(if restart {
                ScreenState::Restart(at)
            } else {
                ScreenState::Start(at)
            });
        }
        let dark = f.has_dark_center(cfg);
        if dark {
            if let Some(at) = center(&self.play_again)? {
                return Ok(ScreenState::Restart(at));
            }
        }
        let new_record_hit = if union_ready {
            let f_stride = f.width * 3;
            let cache = self.cache.borrow();
            self.new_record
                .search_integral(
                    &cache.text_union,
                    5,
                    0,
                    &f.bgr[147 * f_stride + 195 * 3..],
                    f_stride,
                )
                .is_some()
        } else {
            center(&self.new_record)?.is_some()
        };
        if new_record_hit {
            return Ok(ScreenState::ResultPending);
        }
        Ok(if dark {
            ScreenState::UnknownDark
        } else {
            ScreenState::Board
        })
    }

    pub(crate) fn set_shared_pool(&self, pool: Option<Arc<WorkPool>>) {
        if self.fft_threads <= 1 {
            return;
        }
        if let Some(p) = pool.filter(|p| p.max_threads() == self.fft_threads) {
            let mut cache = self.cache.borrow_mut();
            if cache.pool.is_none() {
                cache.pool = Some(p);
            }
        }
    }

    pub fn button(&self, f: &Frame) -> Result<Option<(bool, [f64; 2])>> {
        if !f.valid() {
            return Err("图像缓冲区尺寸无效".into());
        }
        let (w, h) = (f.width, f.height);
        if self.buttons.iter().all(|t| !t.is_active(w, h)) {
            return Ok(None);
        }
        #[cfg(target_arch = "x86_64")]
        let avx2 = is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let avx2 = false;
        let cache = &mut *self.cache.borrow_mut();
        let use_pool = w * h >= 65_536 && self.fft_threads > 1;
        if use_pool && cache.pool.is_none() {
            cache.pool = Some(Arc::new(WorkPool::new(self.fft_threads - 1)));
        }
        let pool_threads = cache.pool.as_deref().map_or(1, WorkPool::max_threads);
        if cache
            .workspace
            .as_ref()
            .is_none_or(|s| s.size != (w, h) || s.max_threads < pool_threads)
        {
            cache.workspace = Some(ButtonWorkspace::new(&self.buttons, w, h, pool_threads));
        }
        let workspace = cache.workspace.as_mut().unwrap();
        let band_best = workspace.run_ncc(f, &self.buttons, cache.pool.as_deref(), avx2);
        let mut best = None;
        let mut best_score = 0.70f64;
        for (id, tpl) in self.buttons.iter().enumerate() {
            let BandBest { score, at } = band_best[id];
            if score >= best_score {
                best_score = score;
                best = Some((
                    id == 1,
                    [
                        at.0 as f64 + tpl.w as f64 * 0.5,
                        at.1 as f64 + tpl.h as f64 * 0.5,
                    ],
                ));
            }
        }
        Ok(best)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn score_rejects_a_panel_edge_but_reads_narrow_and_wide_digits() {
        let mut cfg = Config::default();
        cfg.0["score_roi"] = serde_json::json!([0., 0., 1., 1.]);
        let dir = crate::asset_dir().join("templates");
        let screen = Screen::new(&dir, &cfg).unwrap();

        // The two recorded result pages have a 398 x 47 panel edge in a 398 x 116 ROI.
        let mut frame = Frame {
            width: 398,
            height: 116,
            bgr: vec![255; 398 * 116 * 3],
        };
        frame.bgr[69 * 398 * 3..].fill(0);
        assert_eq!(screen.score(&frame, &cfg), None);

        for (digit, width) in [(1, 17), (8, 34), (8, 41)] {
            let template = image::open(dir.join(format!("digit_{digit}.png"))).unwrap();
            let mut glyph = template.resize_exact(width, 43, image::imageops::FilterType::Triangle);
            glyph.invert();
            // A tight crop may touch every edge and still contain a complete digit.
            let frame = Frame {
                width: width as usize,
                height: 43,
                bgr: glyph.to_rgb8().into_raw(),
            };
            assert_eq!(screen.score(&frame, &cfg), Some(digit), "width {width}");
        }
    }

    #[test]
    fn pasted_buttons_return_their_center_after_frame_dimensions_change() {
        let dir = crate::asset_dir().join("templates");
        let screen = Screen::new(&dir, &Config::default()).unwrap();
        for (file, restart) in [("ui_start.png", false), ("ui_restart.png", true)] {
            let t = Frame::read(&dir.join(file)).unwrap();
            let (width, height) = (t.width + 51, t.height + 49);
            let mut frame = Frame {
                width,
                height,
                bgr: vec![127; width * height * 3],
            };
            assert_eq!(screen.button(&frame).unwrap(), None);
            for (y, row) in t.bgr.chunks_exact(t.width * 3).enumerate() {
                let offset = ((13 + y) * width + 7) * 3;
                frame.bgr[offset..offset + row.len()].copy_from_slice(row);
            }
            assert_eq!(
                screen.button(&frame).unwrap(),
                Some((
                    restart,
                    [7. + t.width as f64 / 2., 13. + t.height as f64 / 2.]
                ))
            );
        }
    }
    #[test]
    fn new_restart_requires_a_dark_frame_and_skin_title_takes_priority() {
        let cfg = Config::default();
        let screen = Screen::new(&crate::asset_dir().join("templates"), &cfg).unwrap();
        let mut f = Frame {
            width: 553,
            height: 1050,
            bgr: vec![15; 553 * 1050 * 3],
        };
        fn paste(f: &mut Frame, data: &Mat, x: usize, y: usize) {
            for (dy, row) in data
                .data_bytes()
                .unwrap()
                .chunks_exact(data.cols() as usize * 3)
                .enumerate()
            {
                let i = ((y + dy) * f.width + x) * 3;
                f.bgr[i..i + row.len()].copy_from_slice(row);
            }
        }
        let d = crate::vision::Detection {
            piece: None,
            target: None,
            ambiguous_target: false,
            piece_mask: vec![],
            block_mask: vec![],
        };
        let unknown = screen.state(&f, &cfg).unwrap();
        assert_eq!(unknown, ScreenState::UnknownDark);
        assert!(!unknown.playable(&f, &cfg, &screen, &d));
        paste(&mut f, &screen.play_again.text, 217, 500);
        assert_eq!(screen.state(&f, &cfg).unwrap(), ScreenState::UnknownDark);
        paste(&mut f, &screen.new_record.text, 247, 191);
        let pending = screen.state(&f, &cfg).unwrap();
        assert_eq!(pending, ScreenState::ResultPending);
        assert!(pending.is_result());
        assert!(!pending.playable(&f, &cfg, &screen, &d));
        paste(&mut f, &screen.play_again.text, 217, 856);
        let restart = screen.state(&f, &cfg).unwrap();
        assert_eq!(restart, ScreenState::Restart([277., 872.5]));
        assert!(restart.is_result());
        paste(&mut f, &screen.skin_title.text, 219, 204);
        let skin = screen.state(&f, &cfg).unwrap();
        assert_eq!(skin, ScreenState::SkinModal);
        assert!(!skin.is_result());

        f.bgr.fill(230);
        paste(&mut f, &screen.play_again.text, 217, 856);
        let board = screen.state(&f, &cfg).unwrap();
        assert_eq!(board, ScreenState::Board);
        assert!(board.playable(&f, &cfg, &screen, &d));

        // Waiting on a confirmed title does not require a dark backdrop.
        paste(&mut f, &screen.new_record.text, 247, 191);
        assert_eq!(screen.state(&f, &cfg).unwrap(), ScreenState::ResultPending);
        let bytes = fs::read(crate::asset_dir().join("templates/ui_restart.png")).unwrap();
        let restart = decode_mat(&bytes, imgcodecs::IMREAD_COLOR).unwrap();
        paste(&mut f, &restart, 200, 825);
        assert!(matches!(
            screen.state(&f, &cfg).unwrap(),
            ScreenState::Restart(_)
        ));
        paste(&mut f, &screen.skin_title.text, 219, 204);
        assert_eq!(screen.state(&f, &cfg).unwrap(), ScreenState::SkinModal);
    }

    #[test]
    fn phase_reports_signed_motion_and_rejects_untextured_frames() {
        let (width, height) = (80, 60);
        let a = Frame {
            width,
            height,
            bgr: (0..width * height)
                .flat_map(|i| {
                    let n = (i as u32).wrapping_mul(0x9e3779b9);
                    let [b, g, r, _] = (n ^ n.rotate_left(13)).to_le_bytes();
                    [b, g, r]
                })
                .collect(),
        };
        let mut b = Frame {
            width,
            height,
            bgr: vec![0; width * height * 3],
        };
        assert_eq!(b.shift(&b, 0.1), None);
        for y in 2..height {
            for x in 0..width - 3 {
                let src = ((y - 2) * width + x + 3) * 3;
                let out = (y * width + x) * 3;
                b.bgr[out..out + 3].copy_from_slice(&a.bgr[src..src + 3]);
            }
        }
        let (dx, dy) = a.shift(&b, 0.1).unwrap();
        assert!((dx + 3.).hypot(dy - 2.) < 0.3, "({dx}, {dy})");
    }

    #[test]
    fn has_dark_center_early_exit_matches_exhaustive_scan_at_exact_threshold() {
        let cfg = Config::default();
        let threshold = cfg.f("modal_dark_threshold") as i32;
        fn reference_dark_center(f: &Frame, threshold: i32) -> bool {
            let mut dark = 0;
            let mut count = 0;
            for y in f.height / 4..f.height * 65 / 100 {
                for x in f.width * 15 / 100..f.width * 85 / 100 {
                    let p = &f.bgr[(y * f.width + x) * 3..];
                    let g = (1868 * p[0] as i32 + 9617 * p[1] as i32 + 4899 * p[2] as i32 + 8192)
                        >> 14;
                    dark += usize::from(g < threshold);
                    count += 1;
                }
            }
            count > 0 && dark * 100 > 85 * count
        }
        let (w, h) = (40, 25);
        for bright_pixels in 0..=15 {
            let mut f = Frame {
                width: w,
                height: h,
                bgr: vec![0; w * h * 3],
            };
            let mut placed = 0;
            'outer: for y in h / 4..h * 65 / 100 {
                for x in w * 15 / 100..w * 85 / 100 {
                    if placed >= bright_pixels {
                        break 'outer;
                    }
                    let i = (y * w + x) * 3;
                    f.bgr[i..i + 3].fill((threshold + 10).min(255) as u8);
                    placed += 1;
                }
            }
            assert_eq!(
                f.has_dark_center(&cfg),
                reference_dark_center(&f, threshold),
                "bright_pixels={bright_pixels}"
            );
        }
    }

    #[test]
    fn transpose_blocked_handles_non_tile_aligned_dimensions() {
        for (rows, cols) in [(23, 37), (65, 33), (1, 70), (70, 1)] {
            let src: Vec<Complex32> = (0..rows * cols)
                .map(|i| Complex32::new(i as f32, -(i as f32)))
                .collect();
            let mut dst = vec![Complex32::default(); rows * cols];
            transpose_blocked(&src, &mut dst, rows, cols);
            for r in 0..rows {
                for c in 0..cols {
                    assert_eq!(
                        dst[c * rows + r],
                        src[r * cols + c],
                        "{rows}x{cols} ({r},{c})"
                    );
                }
            }
        }
    }

    #[test]
    fn button_reuses_cache_across_empty_hits_and_dimension_changes() {
        let dir = crate::asset_dir().join("templates");
        let screen = Screen::new(&dir, &Config::default()).unwrap();
        let start = Frame::read(&dir.join("ui_start.png")).unwrap();
        let restart = Frame::read(&dir.join("ui_restart.png")).unwrap();
        let make = |w, h, tpl: Option<(&Frame, usize, usize)>| {
            let mut frame = Frame {
                width: w,
                height: h,
                bgr: vec![90; w * h * 3],
            };
            if let Some((t, ox, oy)) = tpl {
                for (y, row) in t.bgr.chunks_exact(t.width * 3).enumerate() {
                    let off = ((oy + y) * w + ox) * 3;
                    frame.bgr[off..off + row.len()].copy_from_slice(row);
                }
            }
            frame
        };
        let (w1, h1) = (
            start.width.max(restart.width) + 61,
            start.height.max(restart.height) + 57,
        );
        assert_eq!(screen.button(&make(w1, h1, None)).unwrap(), None);
        assert_eq!(
            screen
                .button(&make(w1, h1, Some((&start, 11, 17))))
                .unwrap(),
            Some((
                false,
                [11. + start.width as f64 / 2., 17. + start.height as f64 / 2.]
            ))
        );
        assert_eq!(
            screen
                .button(&make(w1, h1, Some((&restart, 23, 9))))
                .unwrap(),
            Some((
                true,
                [
                    23. + restart.width as f64 / 2.,
                    9. + restart.height as f64 / 2.
                ]
            ))
        );
        assert_eq!(screen.button(&make(w1, h1, None)).unwrap(), None);
        let (w2, h2) = (w1 + 40, h1 + 30);
        assert_eq!(
            screen
                .button(&make(w2, h2, Some((&start, 19, 25))))
                .unwrap(),
            Some((
                false,
                [19. + start.width as f64 / 2., 25. + start.height as f64 / 2.]
            ))
        );
    }

    #[test]
    fn constant_button_template_cannot_authorize_a_click() {
        let dir = crate::asset_dir().join("templates");
        let mut screen = Screen::new(&dir, &Config::default()).unwrap();
        screen.buttons[0] = ButtonTemplate::new(8, 8, vec![255; 64]);
        let mut frame = Frame::read(&dir.join("ui_restart.png")).unwrap();
        frame.bgr.fill(90);
        assert_eq!(screen.button(&frame).unwrap(), None);
    }

    #[test]
    fn button_match_template_matches_direct_ncc_on_even_and_odd_sizes() {
        let dir = crate::asset_dir().join("templates");
        let screen = Screen::new(&dir, &Config::default()).unwrap();
        let start = Frame::read(&dir.join("ui_start.png")).unwrap();
        let restart = Frame::read(&dir.join("ui_restart.png")).unwrap();
        // Covers both single-threaded small frames and >=65_536 px WorkPool frames (even and odd dims).
        for (dw, dh, ox, oy) in [
            (41usize, 37usize, 13usize, 11usize),
            (42, 38, 16, 14),
            (80, 210, 47, 133),
            (81, 209, 52, 129),
        ] {
            for (tpl, is_restart) in [(&start, false), (&restart, true)] {
                let (w, h) = (tpl.width + dw, tpl.height + dh);
                let mut frame = Frame {
                    width: w,
                    height: h,
                    bgr: (0..w * h)
                        .flat_map(|i| {
                            let v = ((i * 17 + (i / w) * 9) % 180 + 20) as u8;
                            [v, v, v]
                        })
                        .collect(),
                };
                for (y, row) in tpl.bgr.chunks_exact(tpl.width * 3).enumerate() {
                    let off = ((oy + y) * w + ox) * 3;
                    frame.bgr[off..off + row.len()].copy_from_slice(row);
                }
                assert_eq!(
                    screen.button(&frame).unwrap(),
                    Some((
                        is_restart,
                        [
                            ox as f64 + tpl.width as f64 * 0.5,
                            oy as f64 + tpl.height as f64 * 0.5
                        ]
                    )),
                    "{w}x{h} restart={is_restart}"
                );
            }
        }

        // Direct scalar NCC comparison on a medium odd-sized textured frame without exact paste.
        let (w, h) = (275, 193);
        let frame = Frame {
            width: w,
            height: h,
            bgr: (0..w * h)
                .flat_map(|i| {
                    let v = ((i * 31 + (i / w) * 19) % 210 + 15) as u8;
                    [v, (v ^ 0x25), (v.wrapping_add(11))]
                })
                .collect(),
        };
        let frame_gray: Vec<u8> = frame.bgr.as_chunks::<3>().0.iter().map(|p| gray(p)).collect();
        let mut expected = None;
        let mut expected_best = 0.70f64;
        for (id, tpl) in screen.buttons.iter().enumerate() {
            let area = (tpl.w * tpl.h) as f64;
            let mut best = (f64::NEG_INFINITY, (0, 0));
            for y in 0..=h - tpl.h {
                for x in 0..=w - tpl.w {
                    let (mut sum, mut sum2, mut dot) = (0f64, 0f64, 0f64);
                    for ty in 0..tpl.h {
                        for tx in 0..tpl.w {
                            let p = f64::from(frame_gray[(y + ty) * w + x + tx]);
                            let t = f64::from(tpl.pixels[ty * tpl.w + tx]) - tpl.mean;
                            sum += p;
                            sum2 += p * p;
                            dot += p * t;
                        }
                    }
                    let var = sum2 - sum * sum / area;
                    if var > 0. {
                        let ncc = (dot / (tpl.norm * var.sqrt())).clamp(-1., 1.);
                        if ncc > best.0 {
                            best = (ncc, (x, y));
                        }
                    }
                }
            }
            if best.0 >= expected_best {
                expected_best = best.0;
                expected = Some((
                    id == 1,
                    [
                        best.1 .0 as f64 + tpl.w as f64 * 0.5,
                        best.1 .1 as f64 + tpl.h as f64 * 0.5,
                    ],
                ));
            }
        }
        assert_eq!(screen.button(&frame).unwrap(), expected);
    }

    #[test]
    fn screen_text_fft_matches_opencv_match_template() {
        fn opencv_text_center(st: &ScreenText, f: &Frame) -> Option<[f64; 2]> {
            let image = crate::template::bgr(f).unwrap();
            let a = st.area;
            let x = |n: i32| (n as f64 * f.width as f64 / 553.).round() as i32;
            let y = |n: i32| (n as f64 * f.height as f64 / 1050.).round() as i32;
            let bounds = Rect::new(
                x(a.x),
                y(a.y),
                x(a.x + a.width) - x(a.x),
                y(a.y + a.height) - y(a.y),
            );
            if bounds.empty() {
                return None;
            }
            let roi = Mat::roi(&image, bounds).unwrap();
            let mut scores = Mat::default();
            if bounds.width == a.width && bounds.height == a.height {
                imgproc::match_template_def(&roi, &st.text, &mut scores, imgproc::TM_CCOEFF_NORMED)
                    .unwrap();
            } else {
                let mut search = Mat::default();
                imgproc::resize(&roi, &mut search, a.size(), 0., 0., imgproc::INTER_LINEAR)
                    .unwrap();
                imgproc::match_template_def(
                    &search,
                    &st.text,
                    &mut scores,
                    imgproc::TM_CCOEFF_NORMED,
                )
                .unwrap();
            }
            let mut peak = 0.;
            let mut at = core::Point::default();
            core::min_max_loc(
                &scores,
                None,
                Some(&mut peak),
                None,
                Some(&mut at),
                &core::no_array(),
            )
            .unwrap();
            (peak >= 0.90).then(|| {
                [
                    bounds.x as f64
                        + (at.x as f64 + st.text.cols() as f64 / 2.) * bounds.width as f64
                            / a.width as f64,
                    bounds.y as f64
                        + (at.y as f64 + st.text.rows() as f64 / 2.) * bounds.height as f64
                            / a.height as f64,
                ]
            })
        }
        fn paste(f: &mut Frame, data: &Mat, x: usize, y: usize) {
            for (dy, row) in data
                .data_bytes()
                .unwrap()
                .chunks_exact(data.cols() as usize * 3)
                .enumerate()
            {
                let i = ((y + dy) * f.width + x) * 3;
                f.bgr[i..i + row.len()].copy_from_slice(row);
            }
        }
        fn assert_close(a: Option<[f64; 2]>, b: Option<[f64; 2]>, label: &str) {
            match (a, b) {
                (None, None) => {}
                (Some(pa), Some(pb)) => assert!(
                    (pa[0] - pb[0]).abs() < 1e-6 && (pa[1] - pb[1]).abs() < 1e-6,
                    "{label}: {pa:?} vs {pb:?}"
                ),
                _ => panic!("{label}: mismatch {a:?} vs {b:?}"),
            }
        }

        let cfg = Config::default();
        let root = crate::asset_dir();
        let screen = Screen::new(&root.join("templates"), &cfg).unwrap();

        for (w, h) in [(553usize, 1050usize), (552, 1049)] {
            let f = Frame {
                width: w,
                height: h,
                bgr: (0..w * h)
                    .flat_map(|i| {
                        let v = ((i * 29 + (i / w) * 17) % 160 + 25) as u8;
                        [v, v.wrapping_add(13), 255 - v]
                    })
                    .collect(),
            };
            for (name, st) in [
                ("empty_skin", &screen.skin_title),
                ("empty_again", &screen.play_again),
                ("empty_record", &screen.new_record),
            ] {
                assert_close(
                    st.center(&f).unwrap(),
                    opencv_text_center(st, &f),
                    &format!("{w}x{h} {name}"),
                );
            }
            for (name, st, px, py) in [
                ("hit_skin", &screen.skin_title, 218usize, 203usize),
                ("hit_again", &screen.play_again, 217usize, 855usize),
                ("hit_record", &screen.new_record, 246usize, 190usize),
            ] {
                let mut hit = f.clone();
                paste(&mut hit, &st.text, px, py);
                let got = st.center(&hit).unwrap();
                let exp = opencv_text_center(st, &hit);
                assert!(got.is_some(), "{w}x{h} {name} expected hit (exp={exp:?})");
                assert_close(got, exp, &format!("{w}x{h} {name}"));
            }
        }

        for name in ["skin-gold-play.png", "purple-cylinder-stall.png"] {
            let f = Frame::read(&root.join("tests/fixtures").join(name))
                .unwrap()
                .for_recognition(&cfg)
                .unwrap();
            for (label, st) in [
                ("skin", &screen.skin_title),
                ("again", &screen.play_again),
                ("record", &screen.new_record),
            ] {
                assert_close(
                    st.center(&f).unwrap(),
                    opencv_text_center(st, &f),
                    &format!("{name}:{label}"),
                );
            }
        }
    }

    #[test]
    fn motion_sample_fast_matches_opencv_inter_area() {
        let cfg = Config::default();
        let root = crate::asset_dir();
        for name in ["skin-gold-play.png", "purple-cylinder-stall.png"] {
            let f = Frame::read(&root.join("tests/fixtures").join(name)).unwrap();
            let got = f.motion_sample(&cfg).unwrap();
            let top = (cfg.f("top_bar_ratio") * f.height as f64).round_ties_even() as i32;
            let src = crate::template::bgr(&f).unwrap();
            let roi = Mat::roi(&src, Rect::new(0, top, src.cols(), src.rows() - top)).unwrap();
            let mut mono = Mat::default();
            imgproc::cvt_color_def(&roi, &mut mono, imgproc::COLOR_BGR2GRAY).unwrap();
            let mut small = Mat::default();
            imgproc::resize(
                &mono,
                &mut small,
                Size::new(96, 176),
                0.,
                0.,
                imgproc::INTER_AREA,
            )
            .unwrap();
            let exp = small.data_bytes().unwrap();
            assert_eq!(got.len(), exp.len());
            let mut max_diff = 0u8;
            let mut sum_diff = 0u64;
            for (&a, &b) in got.iter().zip(exp) {
                let d = a.abs_diff(b);
                max_diff = max_diff.max(d);
                sum_diff += u64::from(d);
            }
            let mean_diff = sum_diff as f64 / exp.len() as f64;
            assert!(
                max_diff <= 1 && mean_diff < 0.05,
                "{name}: max_diff={max_diff}, mean_diff={mean_diff}"
            );
        }
    }

    #[test]
    fn button_matches_corners_and_low_contrast_1lsb() {
        let dir = crate::asset_dir().join("templates");
        let screen = Screen::new(&dir, &Config::default()).unwrap();
        let start = Frame::read(&dir.join("ui_start.png")).unwrap();
        let restart = Frame::read(&dir.join("ui_restart.png")).unwrap();

        // Test all four extreme corners on both even and odd >=65_536 px frame sizes.
        for (w, h) in [(553usize, 1050usize), (552, 1049)] {
            for (tpl, is_restart) in [(&start, false), (&restart, true)] {
                let max_x = w - tpl.width;
                let max_y = h - tpl.height;
                for (ox, oy) in [(0, 0), (max_x, 0), (0, max_y), (max_x, max_y)] {
                    let mut frame = Frame {
                        width: w,
                        height: h,
                        bgr: (0..w * h)
                            .flat_map(|i| {
                                let v = ((i * 23 + (i / w) * 13) % 140 + 40) as u8;
                                [v, v, v]
                            })
                            .collect(),
                    };
                    for (y, row) in tpl.bgr.chunks_exact(tpl.width * 3).enumerate() {
                        let off = ((oy + y) * w + ox) * 3;
                        frame.bgr[off..off + row.len()].copy_from_slice(row);
                    }
                    assert_eq!(
                        screen.button(&frame).unwrap(),
                        Some((
                            is_restart,
                            [
                                ox as f64 + tpl.width as f64 * 0.5,
                                oy as f64 + tpl.height as f64 * 0.5,
                            ]
                        )),
                        "corner ({ox},{oy}) on {w}x{h} restart={is_restart}"
                    );
                }
            }
        }

        // Low-contrast 1-LSB button pasted onto a uniform mid-gray canvas (variance ~ 1000 << normal, and 1-LSB binary).
        let (w, h) = (320usize, 260usize);
        let (ox, oy) = (37usize, 91usize);
        let mut frame = Frame {
            width: w,
            height: h,
            bgr: vec![128u8; w * h * 3],
        };
        for y in 0..start.height {
            for x in 0..start.width {
                let src = &start.bgr[(y * start.width + x) * 3..];
                let g = gray(src);
                let v = if g >= 200 { 129u8 } else { 128u8 };
                let off = ((oy + y) * w + ox + x) * 3;
                frame.bgr[off..off + 3].copy_from_slice(&[v, v, v]);
            }
        }
        assert_eq!(
            screen.button(&frame).unwrap(),
            Some((
                false,
                [
                    ox as f64 + start.width as f64 * 0.5,
                    oy as f64 + start.height as f64 * 0.5,
                ]
            ))
        );
    }

    #[test]
    fn motion_sample_matches_opencv_on_boundary_and_wide_sizes() {
        let cfg = Config::default();
        for (w, h) in [(96usize, 200usize), (97, 201), (552, 1049), (1200, 900)] {
            let f = Frame {
                width: w,
                height: h,
                bgr: (0..w * h)
                    .flat_map(|i| {
                        let x = i % w;
                        let y = i / w;
                        let b = ((x * 7 + y * 3) % 251) as u8;
                        let g = ((x * 5 + y * 11 + 40) % 251) as u8;
                        let r = ((x * 13 + y * 2 + 90) % 251) as u8;
                        [b, g, r]
                    })
                    .collect(),
            };
            let got = f.motion_sample(&cfg).unwrap();
            let top = (cfg.f("top_bar_ratio") * f.height as f64).round_ties_even() as i32;
            let src = crate::template::bgr(&f).unwrap();
            let roi = Mat::roi(&src, Rect::new(0, top, src.cols(), src.rows() - top)).unwrap();
            let mut mono = Mat::default();
            imgproc::cvt_color_def(&roi, &mut mono, imgproc::COLOR_BGR2GRAY).unwrap();
            let mut small = Mat::default();
            imgproc::resize(
                &mono,
                &mut small,
                Size::new(96, 176),
                0.,
                0.,
                imgproc::INTER_AREA,
            )
            .unwrap();
            let exp = small.data_bytes().unwrap();
            assert_eq!(got.len(), exp.len());
            let max_diff = got
                .iter()
                .zip(exp)
                .map(|(&a, &b)| a.abs_diff(b))
                .max()
                .unwrap_or(0);
            assert!(max_diff <= 1, "{w}x{h}: max_diff={max_diff}");
        }
    }

    #[test]
    fn work_pool_batches_excess_items_and_dark_center_rejects_invalid_frame() {
        let pool = WorkPool::new(1);
        let mut items = vec![0usize; 5];
        pool.for_each_mut(&mut items, |idx, slot| {
            *slot = idx * 10 + 1;
        });
        assert_eq!(items, vec![1, 11, 21, 31, 41]);

        let cfg = Config::default();
        let bad = Frame {
            width: 100,
            height: 100,
            bgr: vec![0u8; 10],
        };
        assert!(!bad.has_dark_center(&cfg));
        let empty_tpl = ButtonTemplate::new(0, 0, Vec::new());
        assert!(!empty_tpl.is_active(100, 100));
    }

    #[test]
    fn work_pool_handles_partial_batches_sleep_wake_and_worker_panics() {
        let pool = WorkPool::new(3);
        for iter in 0..100usize {
            let len = (iter % 7) + 1;
            let mut items = vec![0usize; len];
            pool.for_each_mut(&mut items, |idx, slot| {
                *slot = iter * 100 + idx + 1;
            });
            for (idx, &v) in items.iter().enumerate() {
                assert_eq!(v, iter * 100 + idx + 1);
            }
            if iter == 25 || iter == 75 {
                // Force workers through condvar sleep and wakeup cycle.
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        }
        // Verify worker panic propagates cleanly and pool remains usable afterwards.
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut items = vec![0usize; 4];
            pool.for_each_mut(&mut items, |idx, _| {
                if idx == 2 {
                    panic!("synthetic worker panic");
                }
            });
        }));
        assert!(res.is_err());
        let mut after = vec![0usize; 4];
        pool.for_each_mut(&mut after, |idx, slot| {
            *slot = idx + 7;
        });
        assert_eq!(after, vec![7, 8, 9, 10]);
    }

    #[test]
    fn bgr_row_to_gray_avx2_matches_scalar_and_opencv_across_tail_lengths() {
        for n in [0usize, 1, 7, 8, 9, 15, 16, 17, 23, 24, 25, 31, 32, 33, 63, 64, 67] {
            let bgr: Vec<u8> = (0..n)
                .flat_map(|i| {
                    let b = ((i * 53 + 11) % 256) as u8;
                    let g = ((i * 97 + 193) % 256) as u8;
                    let r = ((i * 131 + 29) % 256) as u8;
                    [b, g, r]
                })
                .collect();
            for cv_weights in [false, true] {
                let mut got = vec![0u8; n];
                let mut exp = vec![0u8; n];
                bgr_row_to_gray(&bgr, &mut got, cv_weights, true);
                bgr_row_to_gray(&bgr, &mut exp, cv_weights, false);
                assert_eq!(got, exp, "bgr_row_to_gray n={n} cv_weights={cv_weights}");
            }
            let mut acc_got: Vec<u32> = (0..n).map(|i| (i as u32) * 7 + 3).collect();
            let mut acc_exp = acc_got.clone();
            bgr_row_add_gray_cv_u32(&bgr, &mut acc_got, true);
            bgr_row_add_gray_cv_u32(&bgr, &mut acc_exp, false);
            assert_eq!(acc_got, acc_exp, "bgr_row_add_gray_cv_u32 n={n}");
        }
    }

    #[test]
    fn bgr_row_to_gray_and_integral_u32_matches_scalar_across_tail_lengths() {
        for n in [0usize, 1, 7, 8, 9, 15, 16, 17, 23, 24, 25, 31, 32, 33, 553] {
            let bgr: Vec<u8> = (0..n)
                .flat_map(|i| {
                    [
                        ((i * 53 + 11) % 256) as u8,
                        ((i * 97 + 193) % 256) as u8,
                        ((i * 131 + 29) % 256) as u8,
                    ]
                })
                .collect();
            let prev_s: Vec<u32> = (0..=n).map(|i| (i as u32).wrapping_mul(1009)).collect();
            let prev_s2: Vec<u32> = (0..=n).map(|i| (i as u32).wrapping_mul(65_521)).collect();
            for has_prev in [false, true] {
                let (mut g_avx, mut g_sca) = (vec![0u8; n], vec![0u8; n]);
                let (mut s_avx, mut s_sca) = (vec![99u32; n + 1], vec![99u32; n + 1]);
                let (mut s2_avx, mut s2_sca) = (vec![99u32; n + 1], vec![99u32; n + 1]);
                let ps = has_prev.then_some(prev_s.as_slice());
                let ps2 = has_prev.then_some(prev_s2.as_slice());
                bgr_row_to_gray_and_integral_u32(
                    &bgr,
                    &mut g_avx,
                    ps,
                    &mut s_avx,
                    ps2,
                    &mut s2_avx,
                    true,
                );
                bgr_row_to_gray_and_integral_u32(
                    &bgr,
                    &mut g_sca,
                    ps,
                    &mut s_sca,
                    ps2,
                    &mut s2_sca,
                    false,
                );
                assert_eq!(g_avx, g_sca, "gray n={n} prev={has_prev}");
                assert_eq!(s_avx, s_sca, "sum n={n} prev={has_prev}");
                assert_eq!(s2_avx, s2_sca, "sum2 n={n} prev={has_prev}");
            }
        }
    }

    #[test]
    fn count_bright_gray_cv_row_matches_scalar_across_widths() {
        for n in [0usize, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 387] {
            let bgr: Vec<u8> = (0..n)
                .flat_map(|i| {
                    [
                        ((i * 41 + 3) % 256) as u8,
                        ((i * 73 + 17) % 256) as u8,
                        ((i * 113 + 59) % 256) as u8,
                    ]
                })
                .collect();
            for thresh in [1i32, 55, 128, 255] {
                assert_eq!(
                    count_bright_gray_cv_row(&bgr, thresh, true),
                    count_bright_gray_cv_row(&bgr, thresh, false),
                    "n={n} thresh={thresh}"
                );
            }
        }
    }

    #[test]
    fn pure_rust_score_matches_opencv_across_all_fixtures() {
        let cfg = Config::default();
        let root = crate::asset_dir();
        let screen = Screen::new(&root.join("templates"), &cfg).unwrap();
        let mut paths = Vec::new();
        for dir in [
            root.join("tests").join("fixtures"),
            root.join("tests").join("fixtures").join("bottle-shadow"),
        ] {
            for entry in fs::read_dir(&dir).unwrap() {
                let p = entry.unwrap().path();
                if p.extension().is_some_and(|e| e == "png") {
                    paths.push(p);
                }
            }
        }
        assert!(paths.len() >= 20);
        for p in paths {
            let f = Frame::read(&p).unwrap();
            let roi = [
                (cfg.at("score_roi", 0) * f.width as f64) as usize,
                (cfg.at("score_roi", 1) * f.height as f64) as usize,
                (cfg.at("score_roi", 2) * f.width as f64) as usize,
                (cfg.at("score_roi", 3) * f.height as f64) as usize,
            ];
            let glyphs = segment_glyphs(&f, roi).unwrap();
            let expected = if glyphs.is_empty() {
                None
            } else {
                glyphs.iter().try_fold(0i32, |total, g| {
                    let v = normalized(g).ok()?;
                    let mut best = (0, f64::NEG_INFINITY);
                    for (id, tpl) in screen.digits.iter().enumerate() {
                        let s: f64 = v
                            .iter()
                            .zip(tpl)
                            .map(|(&a, &b)| f64::from(a) * f64::from(b))
                            .sum();
                        if s > best.1 {
                            best = (id, s);
                        }
                    }
                    (best.1 >= 0.80)
                        .then(|| total.checked_mul(10)?.checked_add(best.0 as i32))
                        .flatten()
                })
            };
            assert_eq!(
                screen.score(&f, &cfg),
                expected,
                "score mismatch on {}",
                p.display()
            );
        }
    }
}
