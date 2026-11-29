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
    cell::RefCell,
    fs,
    panic::{catch_unwind, resume_unwind, AssertUnwindSafe},
    path::Path,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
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
    let lo = _mm_setr_epi8(0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11, -1);
    let hi = _mm_setr_epi8(4, 5, 6, -1, 7, 8, 9, -1, 10, 11, 12, -1, 13, 14, 15, -1);
    let byte = _mm256_set1_epi32(255);
    let (cb, cg, cr, round) = if cv_weights {
        (
            _mm256_set1_epi32(1868),
            _mm256_set1_epi32(9617),
            _mm256_set1_epi32(4899),
            _mm256_set1_epi32(8192),
        )
    } else {
        (
            _mm256_set1_epi32(3735),
            _mm256_set1_epi32(19235),
            _mm256_set1_epi32(9798),
            _mm256_set1_epi32(16384),
        )
    };
    let mut x = 0usize;
    while x + 8 <= w {
        let p = row.as_ptr().add(3 * x);
        let a = _mm_shuffle_epi8(_mm_loadu_si128(p.cast()), lo);
        let b = _mm_shuffle_epi8(_mm_loadu_si128(p.add(8).cast()), hi);
        let packed = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(a), b);
        let blue = _mm256_and_si256(packed, byte);
        let green = _mm256_and_si256(_mm256_srli_epi32::<8>(packed), byte);
        let red = _mm256_srli_epi32::<16>(packed);
        let sum = _mm256_add_epi32(
            _mm256_add_epi32(_mm256_mullo_epi32(blue, cb), _mm256_mullo_epi32(green, cg)),
            _mm256_add_epi32(_mm256_mullo_epi32(red, cr), round),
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

pub(crate) fn bgr_row_to_gray(row: &[u8], out: &mut [u8], cv_weights: bool, avx2: bool) {
    #[cfg(target_arch = "x86_64")]
    if avx2 {
        // SAFETY: AVX2 support was verified by caller and row.len() >= out.len() * 3.
        unsafe {
            bgr_row_to_gray_avx2(row, out, cv_weights);
        }
        return;
    }
    let _ = avx2;
    if cv_weights {
        for (p, dst) in row.as_chunks::<3>().0.iter().zip(out.iter_mut()) {
            *dst = gray_cv(p);
        }
    } else {
        for (p, dst) in row.as_chunks::<3>().0.iter().zip(out.iter_mut()) {
            *dst = gray(p);
        }
    }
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
}

impl CaptureRows {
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
    // Measure a capture outline in the source grid, before interpolation mixes its color
    // into the board. Ignore the corners where two differently colored sides can meet.
    pub(crate) fn without_capture_outline(&self) -> Option<Self> {
        let (w, h) = (self.width, self.height);
        if w == 0 || h == 0 || !self.valid() {
            return None;
        }
        let pixels = self.bgr.as_chunks::<3>().0;
        let edge = |length: usize, depth: usize, index: &dyn Fn(usize, usize) -> usize| {
            let mid = length / 2;
            let corner = 3.min((length - 1) / 2);
            let color = pixels[index(0, mid)];
            // Reject ordinary image edges without walking their length.
            if pixels[index(0, corner)] != color || pixels[index(0, length - 1 - corner)] != color {
                return 0;
            }
            (0..depth.min(4))
                .find(|&i| (corner..length - corner).any(|p| pixels[index(i, p)] != color))
                .unwrap_or(0)
        };
        let left = edge(h, w, &|i, y| y * w + i);
        let right = edge(h, w, &|i, y| y * w + (w - 1 - i));
        let top = edge(w, h, &|i, x| i * w + x);
        let bottom = edge(w, h, &|i, x| (h - 1 - i) * w + x);
        if left + right + top + bottom == 0 || left + right >= w || top + bottom >= h {
            return None;
        }
        // Extend the nearest visible pixels without moving the canvas or its toolbar.
        let mut frame = self.clone();
        let rows = frame.bgr.as_chunks_mut::<3>().0;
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
        Some(frame)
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

    pub(crate) fn resized_for_recognition(
        &self,
        cfg: &Config,
    ) -> Result<(Option<Self>, CaptureRows)> {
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
        };
        if self.width.abs_diff(width) <= tolerance && self.height.abs_diff(height) <= tolerance {
            return Ok((None, rows));
        }
        let cleaned = self.without_capture_outline();
        let source = cleaned.as_ref().unwrap_or(self);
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
        let mut bgr = vec![
            0;
            width
                .checked_mul(height)
                .and_then(|n| n.checked_mul(3))
                .ok_or("目标尺寸过大")?
        ];
        let mut resize = || -> opencv::Result<()> {
            let src = crate::template::bgr(source)?;
            let mut dst =
                Mat::new_rows_cols_with_bytes_mut::<Vec3b>(height as i32, width as i32, &mut bgr)?;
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
        Ok((Some(Self { width, height, bgr }), rows))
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
        // Fused single-pass exact BGR->gray + INTER_AREA box filter (src_w >= 96, src_h >= 176).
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
        let mut gray_row = vec![0u8; src_w];
        let mut hsum = [0.0f32; DST_W];
        let mut acc = vec![0.0f32; DST_W * DST_H];
        let row_bytes = src_w * 3;
        let base_y = top as usize;
        for sy in 0..src_h {
            let row = &self.bgr[(base_y + sy) * row_bytes..(base_y + sy + 1) * row_bytes];
            bgr_row_to_gray(row, &mut gray_row, true, avx2);
            for (dx, &(sx0, sx1, wl, wr)) in x_spans.iter().enumerate() {
                if sx0 + 1 >= sx1 {
                    hsum[dx] = f32::from(gray_row[sx0]) * wl;
                } else {
                    let mut mid = 0u32;
                    for &v in &gray_row[sx0 + 1..sx1 - 1] {
                        mid += u32::from(v);
                    }
                    hsum[dx] = f32::from(gray_row[sx0]) * wl
                        + mid as f32
                        + f32::from(gray_row[sx1 - 1]) * wr;
                }
            }
            let dy0 = ((sy as f64) / scale_y).floor() as usize;
            let dy1 = (((sy + 1) as f64) / scale_y).ceil() as usize;
            let sy0_f = sy as f64;
            let sy1_f = (sy + 1) as f64;
            for dy in dy0..dy1.min(DST_H) {
                let fy0 = dy as f64 * scale_y;
                let fy1 = (dy + 1) as f64 * scale_y;
                let ov = (sy1_f.min(fy1) - sy0_f.max(fy0)) as f32;
                if ov > 0.0 {
                    let dst = &mut acc[dy * DST_W..(dy + 1) * DST_W];
                    for (a, &h) in dst.iter_mut().zip(&hsum) {
                        *a += h * ov;
                    }
                }
            }
        }
        out.resize(DST_W * DST_H, 0);
        for (dst, &v) in out.iter_mut().zip(&acc) {
            *dst = (v * inv_area).round_ties_even().clamp(0.0, 255.0) as u8;
        }
        Ok(())
    }
    pub fn has_dark_center(&self, cfg: &Config) -> bool {
        let y_range = self.height / 4..self.height * 65 / 100;
        let x_range = self.width * 15 / 100..self.width * 85 / 100;
        let total = y_range.len() * x_range.len();
        if total == 0 {
            return false;
        }
        let max_bright = (15 * total - 1) / 100;
        let mut bright = 0usize;
        let threshold = cfg.f("modal_dark_threshold") as i32;
        let row_bytes = self.width * 3;
        let x0 = x_range.start * 3;
        let x1 = x_range.end * 3;
        for y in y_range {
            for p in self.bgr[y * row_bytes + x0..y * row_bytes + x1]
                .as_chunks::<3>()
                .0
            {
                let gray =
                    (1868 * p[0] as i32 + 9617 * p[1] as i32 + 4899 * p[2] as i32 + 8192) >> 14;
                bright += usize::from(gray >= threshold);
            }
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
    generation: u64,
    shutdown: bool,
    sleeping: usize,
    remaining: usize,
    dispatch: Option<Dispatch>,
    panic: Option<Box<dyn Any + Send>>,
}

struct PoolShared {
    state: Mutex<PoolState>,
    cvar_work: Condvar,
    cvar_done: Condvar,
    ready_gen: AtomicU64,
    shutdown_flag: AtomicBool,
}

/// Persistent thread pool owned by `Masks` / `Skin` (joined deterministically on Drop).
pub(crate) struct WorkPool {
    shared: Arc<PoolShared>,
    workers: Vec<JoinHandle<()>>,
}

impl WorkPool {
    pub(crate) fn new(n_workers: usize) -> Self {
        let shared = Arc::new(PoolShared {
            state: Mutex::new(PoolState {
                generation: 0,
                shutdown: false,
                sleeping: 0,
                remaining: 0,
                dispatch: None,
                panic: None,
            }),
            cvar_work: Condvar::new(),
            cvar_done: Condvar::new(),
            ready_gen: AtomicU64::new(0),
            shutdown_flag: AtomicBool::new(false),
        });
        let mut workers = Vec::with_capacity(n_workers);
        for worker_idx in 0..n_workers {
            let shared = Arc::clone(&shared);
            let worker = thread::Builder::new().spawn(move || {
                let mut seen_gen = 0u64;
                loop {
                    // Brief spin bridges back-to-back phases (e.g. BGR2Lab -> Canny) without
                    // kernel condvar sleep/wakeup latency, while keeping idle CPU at 0%.
                    for _ in 0..1500 {
                        if shared.ready_gen.load(Ordering::Acquire) != seen_gen
                            || shared.shutdown_flag.load(Ordering::Acquire)
                        {
                            break;
                        }
                        std::hint::spin_loop();
                    }
                    let (idx, dispatch) = {
                        let mut st = shared.state.lock().unwrap_or_else(|e| e.into_inner());
                        if !st.shutdown && st.generation == seen_gen {
                            st.sleeping += 1;
                            while !st.shutdown && st.generation == seen_gen {
                                st = shared
                                    .cvar_work
                                    .wait(st)
                                    .unwrap_or_else(|e| e.into_inner());
                            }
                            st.sleeping -= 1;
                        }
                        if st.shutdown {
                            return;
                        }
                        seen_gen = st.generation;
                        (worker_idx + 1, st.dispatch)
                    };
                    if let Some(d) = dispatch {
                        if idx < d.count {
                            let res = catch_unwind(AssertUnwindSafe(|| unsafe {
                                (d.call)(d.func, d.items, idx);
                            }));
                            let mut st = shared.state.lock().unwrap_or_else(|e| e.into_inner());
                            if let Err(payload) = res {
                                if st.panic.is_none() {
                                    st.panic = Some(payload);
                                }
                            }
                            st.remaining -= 1;
                            if st.remaining == 0 {
                                shared.cvar_done.notify_one();
                            }
                        }
                    }
                }
            });
            match worker {
                Ok(handle) => workers.push(handle),
                Err(_) => break,
            }
        }
        Self { shared, workers }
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
        assert!(items.len() <= self.workers.len() + 1);
        unsafe fn invoke<T, F: Fn(usize, &mut T) + Sync>(
            func: *const (),
            items: *mut u8,
            idx: usize,
        ) {
            // SAFETY: `func` points to a live `F: Sync`, `items` points to a disjoint `&mut T` slot.
            let f = unsafe { &*(func as *const F) };
            let item = unsafe { &mut *(items as *mut T).add(idx) };
            f(idx, item);
        }
        {
            let mut st = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            assert!(st.dispatch.is_none() && st.remaining == 0);
            st.panic = None;
            st.remaining = items.len() - 1;
            st.dispatch = Some(Dispatch {
                func: (&f as *const F) as *const (),
                items: items.as_mut_ptr() as *mut u8,
                count: items.len(),
                call: invoke::<T, F>,
            });
            st.generation = st.generation.wrapping_add(1);
            let next_gen = st.generation;
            let sleeping = st.sleeping;
            self.shared.ready_gen.store(next_gen, Ordering::Release);
            drop(st);
            if sleeping > 0 {
                self.shared.cvar_work.notify_all();
            }
        }
        let main_res = catch_unwind(AssertUnwindSafe(|| f(0, &mut items[0])));
        let worker_panic = {
            let mut st = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            while st.remaining > 0 {
                st = self
                    .shared
                    .cvar_done
                    .wait(st)
                    .unwrap_or_else(|e| e.into_inner());
            }
            st.dispatch = None;
            st.panic.take()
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
            self.shared.shutdown_flag.store(true, Ordering::Release);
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
    if avx2 {
        // SAFETY: AVX2 support verified by caller and slice bounds hold.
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
unsafe fn add_assign_u32_avx2(dst: &mut [u32], off: &[u32]) {
    use std::arch::x86_64::*;
    let n = dst.len();
    let mut i = 0usize;
    while i + 8 <= n {
        let a = _mm256_loadu_si256(dst.as_ptr().add(i).cast());
        let b = _mm256_loadu_si256(off.as_ptr().add(i).cast());
        _mm256_storeu_si256(dst.as_mut_ptr().add(i).cast(), _mm256_add_epi32(a, b));
        i += 8;
    }
    while i < n {
        dst[i] = dst[i].wrapping_add(off[i]);
        i += 1;
    }
}

struct ButtonTemplate {
    w: usize,
    h: usize,
    pixels: Vec<u8>,
    mean: f64,
    norm: f64,
}

impl ButtonTemplate {
    fn new(w: usize, h: usize, pixels: Vec<u8>) -> Self {
        let mean = pixels.iter().map(|p| f64::from(*p)).sum::<f64>() / pixels.len() as f64;
        let norm_sq: f64 = pixels
            .iter()
            .map(|p| (f64::from(*p) - mean).powi(2))
            .sum();
        Self {
            w,
            h,
            pixels,
            mean,
            norm: norm_sq.sqrt(),
        }
    }

    fn is_active_fft(&self, w: usize, h: usize) -> bool {
        self.w < w && self.h < h && self.norm > f64::EPSILON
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

struct ScanTemplate<'a> {
    tpl: &'a ButtonTemplate,
    max_y: usize,
    use_imag: bool,
    scale: f64,
    stride: usize,
    w: usize,
    int_sum: &'a [u32],
    int_sum2_u32: &'a [u32],
    int_sum2_u64: &'a [u64],
    use_u32_sq: bool,
}

impl<'a> ScanTemplate<'a> {
    fn scan_row(
        &self,
        corr_row: &[Complex32],
        y: usize,
        best: &mut BandBest,
        min_needed: &mut f64,
        min_factor: &mut f64,
    ) {
        let (tw, th) = (self.tpl.w, self.tpl.h);
        let inv_area = 1.0 / (tw * th) as f64;
        let top = &self.int_sum[y * self.stride..];
        let bot = &self.int_sum[(y + th) * self.stride..];
        if self.use_u32_sq {
            let top2 = &self.int_sum2_u32[y * self.stride..];
            let bot2 = &self.int_sum2_u32[(y + th) * self.stride..];
            for x in 0..=self.w - tw {
                let c_val = f64::from(if self.use_imag {
                    corr_row[x].im
                } else {
                    corr_row[x].re
                }) * self.scale;
                if c_val <= 0. {
                    continue;
                }
                let s = f64::from(
                    bot[x + tw]
                        .wrapping_sub(top[x + tw])
                        .wrapping_sub(bot[x].wrapping_sub(top[x])),
                );
                let s2 = f64::from(
                    bot2[x + tw]
                        .wrapping_sub(top2[x + tw])
                        .wrapping_sub(bot2[x].wrapping_sub(top2[x])),
                );
                let variance = s2 - s * s * inv_area;
                if variance <= 0. || c_val * c_val < *min_factor * variance {
                    continue;
                }
                let sim = (c_val / (self.tpl.norm * variance.sqrt())).clamp(-1., 1.);
                if sim > best.score {
                    best.score = sim;
                    best.at = (x, y);
                    if sim > *min_needed {
                        *min_needed = sim;
                        *min_factor = (sim * self.tpl.norm).powi(2) * (1.0 - 1e-12);
                    }
                }
            }
        } else {
            let top2 = &self.int_sum2_u64[y * self.stride..];
            let bot2 = &self.int_sum2_u64[(y + th) * self.stride..];
            for x in 0..=self.w - tw {
                let c_val = f64::from(if self.use_imag {
                    corr_row[x].im
                } else {
                    corr_row[x].re
                }) * self.scale;
                if c_val <= 0. {
                    continue;
                }
                let s = f64::from(
                    bot[x + tw]
                        .wrapping_sub(top[x + tw])
                        .wrapping_sub(bot[x].wrapping_sub(top[x])),
                );
                let s2 = ((bot2[x + tw] - top2[x + tw]) - (bot2[x] - top2[x])) as f64;
                let variance = s2 - s * s * inv_area;
                if variance <= 0. || c_val * c_val < *min_factor * variance {
                    continue;
                }
                let sim = (c_val / (self.tpl.norm * variance.sqrt())).clamp(-1., 1.);
                if sim > best.score {
                    best.score = sim;
                    best.at = (x, y);
                    if sim > *min_needed {
                        *min_needed = sim;
                        *min_factor = (sim * self.tpl.norm).powi(2) * (1.0 - 1e-12);
                    }
                }
            }
        }
    }
}

struct ButtonSpectra {
    size: (usize, usize),
    grid: Fourier,
    half_w: usize,
    active: [bool; 2],
    valid_h: usize,
    use_u32_sq: bool,
    combined: Vec<Complex32>,
    row_packed: Vec<Complex32>,
    spec_half: Vec<Complex32>,
    corr_col: Vec<Complex32>,
    int_sum: Vec<u32>,
    int_sum2_u32: Vec<u32>,
    int_sum2_u64: Vec<u64>,
    band_sum_off: Vec<u32>,
    band_sum2_off_u32: Vec<u32>,
    band_sum2_off_u64: Vec<u64>,
    thread_gray: Vec<Vec<u8>>,
    thread_scratch: Vec<Vec<Complex32>>,
    thread_tiles: Vec<Vec<Complex32>>,
}

impl ButtonSpectra {
    fn new(buttons: &[ButtonTemplate], w: usize, h: usize, max_threads: usize) -> Self {
        let grid = Fourier::new(w, h);
        let (fw, fh) = (grid.width, grid.height);
        let half_w = fw / 2 + 1;
        let fft_len = fw * fh;
        let active = [
            buttons[0].is_active_fft(w, h),
            buttons[1].is_active_fft(w, h),
        ];
        let valid_h = (0..2)
            .filter(|&i| active[i])
            .map(|i| h - buttons[i].h + 1)
            .max()
            .unwrap_or(0);
        let max_tpl_area = (0..2)
            .filter(|&i| active[i])
            .map(|i| buttons[i].w * buttons[i].h)
            .max()
            .unwrap_or(0);
        let use_u32_sq = max_tpl_area <= 66_050;
        let mut combined = Vec::new();
        if active[0] || active[1] {
            let mut work = vec![Complex32::default(); fft_len];
            let mut scratch = vec![Complex32::default(); grid.scratch_len()];
            let mut specs = [Vec::new(), Vec::new()];
            for i in 0..2 {
                if !active[i] {
                    continue;
                }
                let t = &buttons[i];
                let mut out = vec![Complex32::default(); fft_len];
                grid.fill_grid(t.w, t.h, &mut work, |x, y| {
                    (f64::from(t.pixels[y * t.w + x]) - t.mean) as f32
                });
                grid.transform_forward_transposed(&mut work, &mut out, &mut scratch);
                specs[i] = out;
            }
            combined = vec![Complex32::default(); fft_len];
            for idx in 0..fft_len {
                let a = if active[0] {
                    specs[0][idx].conj()
                } else {
                    Complex32::default()
                };
                let b = if active[1] {
                    specs[1][idx].conj()
                } else {
                    Complex32::default()
                };
                combined[idx] = a + Complex32::new(0., 1.) * b;
            }
        }
        let n_pairs = h.div_ceil(2);
        let stride = w + 1;
        let scratch_len = grid.scratch_len();
        let off_len = max_threads.saturating_sub(1) * stride;
        Self {
            size: (w, h),
            grid,
            half_w,
            active,
            valid_h,
            use_u32_sq,
            combined,
            row_packed: vec![Complex32::default(); n_pairs * fw],
            spec_half: vec![Complex32::default(); half_w * fh],
            corr_col: vec![Complex32::default(); fft_len],
            int_sum: vec![0; stride * (h + 1)],
            int_sum2_u32: if use_u32_sq {
                vec![0; stride * (h + 1)]
            } else {
                Vec::new()
            },
            int_sum2_u64: if use_u32_sq {
                Vec::new()
            } else {
                vec![0; stride * (h + 1)]
            },
            band_sum_off: vec![0; off_len],
            band_sum2_off_u32: if use_u32_sq { vec![0; off_len] } else { Vec::new() },
            band_sum2_off_u64: if use_u32_sq { Vec::new() } else { vec![0; off_len] },
            thread_gray: (0..max_threads).map(|_| vec![0u8; w]).collect(),
            thread_scratch: (0..max_threads)
                .map(|_| vec![Complex32::default(); scratch_len])
                .collect(),
            thread_tiles: (0..max_threads)
                .map(|_| vec![Complex32::default(); 32 * fw])
                .collect(),
        }
    }

    fn run_fft_ncc(
        &mut self,
        f: &Frame,
        buttons: &[ButtonTemplate],
        pool: Option<&WorkPool>,
        avx2: bool,
    ) -> [BandBest; 2] {
        let (w, h) = self.size;
        let (fw, fh) = (self.grid.width, self.grid.height);
        let half_w = self.half_w;
        let n_pairs = h.div_ceil(2);
        let stride = w + 1;
        let pool_threads = pool.map_or(1, WorkPool::max_threads);
        let n_threads = if w * h >= 65_536 {
            pool_threads
                .min(n_pairs)
                .min(half_w)
                .min(self.valid_h.max(1))
                .max(1)
        } else {
            1
        };

        // Phase 1: Parallel AVX2 BGR -> gray, 2-rows-in-1 real packing, forward row FFT, and local band integrals.
        self.int_sum[..stride].fill(0);
        if self.use_u32_sq {
            self.int_sum2_u32[..stride].fill(0);
        } else {
            self.int_sum2_u64[..stride].fill(0);
        }
        {
            struct Band1<'a> {
                y0: usize,
                y1: usize,
                pairs: usize,
                packed: &'a mut [Complex32],
                sum: &'a mut [u32],
                sum2_u32: &'a mut [u32],
                sum2_u64: &'a mut [u64],
                gray: &'a mut [u8],
                scratch: &'a mut [Complex32],
            }
            let mut bands = Vec::with_capacity(n_threads);
            let mut rem_packed = self.row_packed.as_mut_slice();
            let mut rem_sum = &mut self.int_sum[stride..];
            let mut rem_sum2_u32 = if self.use_u32_sq {
                &mut self.int_sum2_u32[stride..]
            } else {
                &mut [][..]
            };
            let mut rem_sum2_u64 = if self.use_u32_sq {
                &mut [][..]
            } else {
                &mut self.int_sum2_u64[stride..]
            };
            let mut rem_gray = self.thread_gray.as_mut_slice();
            let mut rem_scratch = self.thread_scratch.as_mut_slice();
            for b in 0..n_threads {
                let pr = band_range(b, n_threads, n_pairs);
                let pairs = pr.len();
                let y0 = pr.start * 2;
                let y1 = (pr.end * 2).min(h);
                let rows = y1 - y0;
                let (packed, rest_p) = rem_packed.split_at_mut(pairs * fw);
                rem_packed = rest_p;
                let (sum, rest_s) = rem_sum.split_at_mut(rows * stride);
                rem_sum = rest_s;
                let (sum2_u32, rest_s2_32) = if self.use_u32_sq {
                    rem_sum2_u32.split_at_mut(rows * stride)
                } else {
                    (&mut [][..], &mut [][..])
                };
                rem_sum2_u32 = rest_s2_32;
                let (sum2_u64, rest_s2_64) = if self.use_u32_sq {
                    (&mut [][..], &mut [][..])
                } else {
                    rem_sum2_u64.split_at_mut(rows * stride)
                };
                rem_sum2_u64 = rest_s2_64;
                let (gray_slot, rest_g) = rem_gray.split_at_mut(1);
                rem_gray = rest_g;
                let (scratch_slot, rest_sc) = rem_scratch.split_at_mut(1);
                rem_scratch = rest_sc;
                bands.push(Band1 {
                    y0,
                    y1,
                    pairs,
                    packed,
                    sum,
                    sum2_u32,
                    sum2_u64,
                    gray: &mut gray_slot[0],
                    scratch: &mut scratch_slot[0],
                });
            }
            let row_fft = &self.grid.rows[0];
            let row_bytes = w * 3;
            let bgr = &f.bgr;
            let use_u32_sq = self.use_u32_sq;
            let phase1 = |_, band: &mut Band1<'_>| {
                for lr in 0..band.pairs {
                    let ly = lr * 2;
                    let y_even = band.y0 + ly;
                    let fft_row = &mut band.packed[lr * fw..(lr + 1) * fw];
                    let row0 = &bgr[y_even * row_bytes..(y_even + 1) * row_bytes];
                    bgr_row_to_gray(row0, band.gray, false, avx2);
                    let (prev_s, cur_s) = band.sum.split_at_mut(ly * stride);
                    let dst_s = &mut cur_s[..stride];
                    dst_s[0] = 0;
                    if use_u32_sq {
                        let (prev_s2, cur_s2) = band.sum2_u32.split_at_mut(ly * stride);
                        let dst_s2 = &mut cur_s2[..stride];
                        dst_s2[0] = 0;
                        let (mut rs, mut rs2) = (0u32, 0u32);
                        if ly == 0 {
                            for (x, (&g, slot)) in
                                band.gray.iter().zip(fft_row[..w].iter_mut()).enumerate()
                            {
                                slot.re = f32::from(g);
                                slot.im = 0.;
                                let gu = u32::from(g);
                                rs = rs.wrapping_add(gu);
                                rs2 = rs2.wrapping_add(gu * gu);
                                dst_s[x + 1] = rs;
                                dst_s2[x + 1] = rs2;
                            }
                        } else {
                            let prev_row_s = &prev_s[(ly - 1) * stride..];
                            let prev_row_s2 = &prev_s2[(ly - 1) * stride..];
                            for (x, (&g, slot)) in
                                band.gray.iter().zip(fft_row[..w].iter_mut()).enumerate()
                            {
                                slot.re = f32::from(g);
                                slot.im = 0.;
                                let gu = u32::from(g);
                                rs = rs.wrapping_add(gu);
                                rs2 = rs2.wrapping_add(gu * gu);
                                dst_s[x + 1] = prev_row_s[x + 1].wrapping_add(rs);
                                dst_s2[x + 1] = prev_row_s2[x + 1].wrapping_add(rs2);
                            }
                        }
                    } else {
                        let (prev_s2, cur_s2) = band.sum2_u64.split_at_mut(ly * stride);
                        let dst_s2 = &mut cur_s2[..stride];
                        dst_s2[0] = 0;
                        let (mut rs, mut rs2) = (0u32, 0u64);
                        if ly == 0 {
                            for (x, (&g, slot)) in
                                band.gray.iter().zip(fft_row[..w].iter_mut()).enumerate()
                            {
                                slot.re = f32::from(g);
                                slot.im = 0.;
                                let gu = u32::from(g);
                                rs = rs.wrapping_add(gu);
                                rs2 += u64::from(gu * gu);
                                dst_s[x + 1] = rs;
                                dst_s2[x + 1] = rs2;
                            }
                        } else {
                            let prev_row_s = &prev_s[(ly - 1) * stride..];
                            let prev_row_s2 = &prev_s2[(ly - 1) * stride..];
                            for (x, (&g, slot)) in
                                band.gray.iter().zip(fft_row[..w].iter_mut()).enumerate()
                            {
                                slot.re = f32::from(g);
                                slot.im = 0.;
                                let gu = u32::from(g);
                                rs = rs.wrapping_add(gu);
                                rs2 += u64::from(gu * gu);
                                dst_s[x + 1] = prev_row_s[x + 1].wrapping_add(rs);
                                dst_s2[x + 1] = prev_row_s2[x + 1] + rs2;
                            }
                        }
                    }
                    if y_even + 1 < band.y1 {
                        let row1 = &bgr[(y_even + 1) * row_bytes..(y_even + 2) * row_bytes];
                        bgr_row_to_gray(row1, band.gray, false, avx2);
                        let ly1 = ly + 1;
                        let (prev_s, cur_s) = band.sum.split_at_mut(ly1 * stride);
                        let prev_row_s = &prev_s[ly * stride..];
                        let dst_s = &mut cur_s[..stride];
                        dst_s[0] = 0;
                        if use_u32_sq {
                            let (prev_s2, cur_s2) = band.sum2_u32.split_at_mut(ly1 * stride);
                            let prev_row_s2 = &prev_s2[ly * stride..];
                            let dst_s2 = &mut cur_s2[..stride];
                            dst_s2[0] = 0;
                            let (mut rs, mut rs2) = (0u32, 0u32);
                            for (x, (&g, slot)) in
                                band.gray.iter().zip(fft_row[..w].iter_mut()).enumerate()
                            {
                                slot.im = f32::from(g);
                                let gu = u32::from(g);
                                rs = rs.wrapping_add(gu);
                                rs2 = rs2.wrapping_add(gu * gu);
                                dst_s[x + 1] = prev_row_s[x + 1].wrapping_add(rs);
                                dst_s2[x + 1] = prev_row_s2[x + 1].wrapping_add(rs2);
                            }
                        } else {
                            let (prev_s2, cur_s2) = band.sum2_u64.split_at_mut(ly1 * stride);
                            let prev_row_s2 = &prev_s2[ly * stride..];
                            let dst_s2 = &mut cur_s2[..stride];
                            dst_s2[0] = 0;
                            let (mut rs, mut rs2) = (0u32, 0u64);
                            for (x, (&g, slot)) in
                                band.gray.iter().zip(fft_row[..w].iter_mut()).enumerate()
                            {
                                slot.im = f32::from(g);
                                let gu = u32::from(g);
                                rs = rs.wrapping_add(gu);
                                rs2 += u64::from(gu * gu);
                                dst_s[x + 1] = prev_row_s[x + 1].wrapping_add(rs);
                                dst_s2[x + 1] = prev_row_s2[x + 1] + rs2;
                            }
                        }
                    }
                    fft_row[w..].fill(Complex32::default());
                    row_fft.process_with_scratch(fft_row, band.scratch);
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

        // Phase 1B: Fold vertical band totals into integral rows for bands 1..n_threads.
        if n_threads > 1 {
            let y1_0 = (band_range(0, n_threads, n_pairs).end * 2).min(h);
            self.band_sum_off[..stride]
                .copy_from_slice(&self.int_sum[y1_0 * stride..(y1_0 + 1) * stride]);
            if self.use_u32_sq {
                self.band_sum2_off_u32[..stride]
                    .copy_from_slice(&self.int_sum2_u32[y1_0 * stride..(y1_0 + 1) * stride]);
            } else {
                self.band_sum2_off_u64[..stride]
                    .copy_from_slice(&self.int_sum2_u64[y1_0 * stride..(y1_0 + 1) * stride]);
            }
            for b in 2..n_threads {
                let prev_end_y = (band_range(b - 1, n_threads, n_pairs).end * 2).min(h);
                let prev_row_s = &self.int_sum[prev_end_y * stride..(prev_end_y + 1) * stride];
                let (prev_off_s, cur_off_s) = self.band_sum_off.split_at_mut((b - 1) * stride);
                let prev_off_s = &prev_off_s[(b - 2) * stride..];
                for x in 1..stride {
                    cur_off_s[x] = prev_off_s[x].wrapping_add(prev_row_s[x]);
                }
                if self.use_u32_sq {
                    let prev_row_s2 =
                        &self.int_sum2_u32[prev_end_y * stride..(prev_end_y + 1) * stride];
                    let (prev_off_s2, cur_off_s2) =
                        self.band_sum2_off_u32.split_at_mut((b - 1) * stride);
                    let prev_off_s2 = &prev_off_s2[(b - 2) * stride..];
                    for x in 1..stride {
                        cur_off_s2[x] = prev_off_s2[x].wrapping_add(prev_row_s2[x]);
                    }
                } else {
                    let prev_row_s2 =
                        &self.int_sum2_u64[prev_end_y * stride..(prev_end_y + 1) * stride];
                    let (prev_off_s2, cur_off_s2) =
                        self.band_sum2_off_u64.split_at_mut((b - 1) * stride);
                    let prev_off_s2 = &prev_off_s2[(b - 2) * stride..];
                    for x in 1..stride {
                        cur_off_s2[x] = prev_off_s2[x] + prev_row_s2[x];
                    }
                }
            }
            struct Band1B<'a> {
                sum: &'a mut [u32],
                sum2_u32: &'a mut [u32],
                sum2_u64: &'a mut [u64],
                off_s: &'a [u32],
                off_s2_u32: &'a [u32],
                off_s2_u64: &'a [u64],
            }
            let mut bands = Vec::with_capacity(n_threads - 1);
            let mut rem_sum = &mut self.int_sum[(y1_0 + 1) * stride..];
            let mut rem_sum2_u32 = if self.use_u32_sq {
                &mut self.int_sum2_u32[(y1_0 + 1) * stride..]
            } else {
                &mut [][..]
            };
            let mut rem_sum2_u64 = if self.use_u32_sq {
                &mut [][..]
            } else {
                &mut self.int_sum2_u64[(y1_0 + 1) * stride..]
            };
            for b in 1..n_threads {
                let pr = band_range(b, n_threads, n_pairs);
                let rows = (pr.end * 2).min(h) - pr.start * 2;
                let (sum, rest_s) = rem_sum.split_at_mut(rows * stride);
                rem_sum = rest_s;
                let (sum2_u32, rest_s2_32) = if self.use_u32_sq {
                    rem_sum2_u32.split_at_mut(rows * stride)
                } else {
                    (&mut [][..], &mut [][..])
                };
                rem_sum2_u32 = rest_s2_32;
                let (sum2_u64, rest_s2_64) = if self.use_u32_sq {
                    (&mut [][..], &mut [][..])
                } else {
                    rem_sum2_u64.split_at_mut(rows * stride)
                };
                rem_sum2_u64 = rest_s2_64;
                let off_s = &self.band_sum_off[(b - 1) * stride..b * stride];
                let off_s2_u32 = if self.use_u32_sq {
                    &self.band_sum2_off_u32[(b - 1) * stride..b * stride]
                } else {
                    &[][..]
                };
                let off_s2_u64 = if self.use_u32_sq {
                    &[][..]
                } else {
                    &self.band_sum2_off_u64[(b - 1) * stride..b * stride]
                };
                bands.push(Band1B {
                    sum,
                    sum2_u32,
                    sum2_u64,
                    off_s,
                    off_s2_u32,
                    off_s2_u64,
                });
            }
            let use_u32_sq = self.use_u32_sq;
            let phase1b = |_, band: &mut Band1B<'_>| {
                for row in band.sum.chunks_exact_mut(stride) {
                    #[cfg(target_arch = "x86_64")]
                    if avx2 {
                        unsafe { add_assign_u32_avx2(&mut row[1..], &band.off_s[1..]) };
                        continue;
                    }
                    for (dst, &off) in row[1..].iter_mut().zip(&band.off_s[1..]) {
                        *dst = dst.wrapping_add(off);
                    }
                }
                if use_u32_sq {
                    for row in band.sum2_u32.chunks_exact_mut(stride) {
                        #[cfg(target_arch = "x86_64")]
                        if avx2 {
                            unsafe { add_assign_u32_avx2(&mut row[1..], &band.off_s2_u32[1..]) };
                            continue;
                        }
                        for (dst, &off) in row[1..].iter_mut().zip(&band.off_s2_u32[1..]) {
                            *dst = dst.wrapping_add(off);
                        }
                    }
                } else {
                    for row in band.sum2_u64.chunks_exact_mut(stride) {
                        for (dst, &off) in row[1..].iter_mut().zip(&band.off_s2_u64[1..]) {
                            *dst += off;
                        }
                    }
                }
            };
            if let Some(p) = pool {
                p.for_each_mut(&mut bands, phase1b);
            } else {
                for (i, band) in bands.iter_mut().enumerate() {
                    phase1b(i, band);
                }
            }
        }

        // Phase 2: Blocked unpack-transpose for columns 0..half_w + forward column FFT.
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
                let cr = band_range(b, n_threads, half_w);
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
            let col_fft = &self.grid.columns[0];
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
                                if 2 * r + 1 < h {
                                    col[2 * r + 1] =
                                        Complex32::new(0.5 * (a.im + b.im), 0.5 * (b.re - a.re));
                                }
                            }
                        }
                    }
                }
                for col in band.spec.chunks_exact_mut(fh) {
                    col[h..fh].fill(Complex32::default());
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

        // Phase 3: Conjugate-mirrored multiply against T0* + i*T1* and inverse column FFT.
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
            let col_fft_inv = &self.grid.columns[1];
            let phase3 = |_, band: &mut Band3<'_>| {
                for k in band.c0..band.c1 {
                    let dst = &mut band.corr[(k - band.c0) * fh..(k - band.c0 + 1) * fh];
                    let comb = &combined[k * fh..(k + 1) * fh];
                    if k < half_w {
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

        // Phase 4: 32-row L2-tiled transpose, inverse row FFT, and fused NCC search across active templates.
        let mut acc = [BandBest::default(); 2];
        {
            struct Band4<'a> {
                y0: usize,
                y1: usize,
                tile: &'a mut [Complex32],
                scratch: &'a mut [Complex32],
                best: [BandBest; 2],
            }
            let mut bands = Vec::with_capacity(n_threads);
            let mut rem_tiles = self.thread_tiles.as_mut_slice();
            let mut rem_scratch = self.thread_scratch.as_mut_slice();
            for b in 0..n_threads {
                let yr = band_range(b, n_threads, self.valid_h);
                let (tile_slot, rest_t) = rem_tiles.split_at_mut(1);
                rem_tiles = rest_t;
                let (scratch_slot, rest_sc) = rem_scratch.split_at_mut(1);
                rem_scratch = rest_sc;
                bands.push(Band4 {
                    y0: yr.start,
                    y1: yr.end,
                    tile: &mut tile_slot[0],
                    scratch: &mut scratch_slot[0],
                    best: [BandBest::default(); 2],
                });
            }
            let scale = 1. / (fw * fh) as f64;
            let scans = [
                self.active[0].then(|| ScanTemplate {
                    tpl: &buttons[0],
                    max_y: h - buttons[0].h,
                    use_imag: false,
                    scale,
                    stride,
                    w,
                    int_sum: &self.int_sum,
                    int_sum2_u32: &self.int_sum2_u32,
                    int_sum2_u64: &self.int_sum2_u64,
                    use_u32_sq: self.use_u32_sq,
                }),
                self.active[1].then(|| ScanTemplate {
                    tpl: &buttons[1],
                    max_y: h - buttons[1].h,
                    use_imag: true,
                    scale,
                    stride,
                    w,
                    int_sum: &self.int_sum,
                    int_sum2_u32: &self.int_sum2_u32,
                    int_sum2_u64: &self.int_sum2_u64,
                    use_u32_sq: self.use_u32_sq,
                }),
            ];
            let corr_col = &self.corr_col;
            let row_fft_inv = &self.grid.rows[1];
            let phase4 = |_, band: &mut Band4<'_>| {
                let mut min_needed = [0.70f64; 2];
                let mut min_factor = [
                    scans[0]
                        .as_ref()
                        .map_or(0., |s| (0.70 * s.tpl.norm).powi(2) * (1.0 - 1e-12)),
                    scans[1]
                        .as_ref()
                        .map_or(0., |s| (0.70 * s.tpl.norm).powi(2) * (1.0 - 1e-12)),
                ];
                for ry0 in (band.y0..band.y1).step_by(32) {
                    let ry1 = (ry0 + 32).min(band.y1);
                    let strip_h = ry1 - ry0;
                    let tile = &mut band.tile[..strip_h * fw];
                    for k0 in (0..fw).step_by(32) {
                        let k1 = (k0 + 32).min(fw);
                        for k in k0..k1 {
                            let col = &corr_col[k * fh + ry0..k * fh + ry1];
                            for (dy, &val) in col.iter().enumerate() {
                                tile[dy * fw + k] = val;
                            }
                        }
                    }
                    row_fft_inv.process_with_scratch(tile, band.scratch);
                    for dy in 0..strip_h {
                        let y = ry0 + dy;
                        let corr_row = &tile[dy * fw..dy * fw + w];
                        for (id, scan) in scans.iter().enumerate() {
                            if let Some(s) = scan {
                                if y <= s.max_y {
                                    s.scan_row(
                                        corr_row,
                                        y,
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
            if n_threads > 1 {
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
                    if band.best[id].score > acc[id].score {
                        acc[id] = band.best[id];
                    }
                }
            }
        }
        acc
    }
}

#[derive(Default)]
struct ButtonCache {
    pool: Option<WorkPool>,
    spectra: Option<ButtonSpectra>,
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
    int_sum: Vec<[u32; 3]>,
    int_sum2: Vec<u64>,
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
        let int_len = (rw + 1) * (rh + 1);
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
                int_sum: vec![[0; 3]; int_len],
                int_sum2: vec![0; int_len],
            }),
        })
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

        let ScreenTextScratch {
            resized,
            int_sum,
            int_sum2,
        } = &mut *self.scratch.borrow_mut();

        let (rw, rh) = (a.width as usize, a.height as usize);
        let stride = rw + 1;
        let (src_slice, src_stride, src_base): (&[u8], usize, usize) =
            if bounds.width == a.width && bounds.height == a.height {
                (&f.bgr, f_stride, y0 * f_stride + x0 * 3)
            } else {
                let image = crate::template::bgr(f)?;
                let roi = Mat::roi(&image, bounds)?;
                imgproc::resize(&roi, resized, a.size(), 0., 0., imgproc::INTER_LINEAR)?;
                (resized.data_bytes()?, rw * 3, 0)
            };

        int_sum[..stride].fill([0; 3]);
        int_sum2[..stride].fill(0);
        for ry in 0..rh {
            let row = &src_slice[src_base + ry * src_stride..][..rw * 3];
            let (prev_s, cur_s) = int_sum.split_at_mut((ry + 1) * stride);
            let prev_row_s = &prev_s[ry * stride..];
            let dst_s = &mut cur_s[..stride];
            let (prev_s2, cur_s2) = int_sum2.split_at_mut((ry + 1) * stride);
            let prev_row_s2 = &prev_s2[ry * stride..];
            let dst_s2 = &mut cur_s2[..stride];
            dst_s[0] = [0; 3];
            dst_s2[0] = 0;
            let (mut rs0, mut rs1, mut rs2, mut rs_sq) = (0u32, 0u32, 0u32, 0u64);
            for (rx, p) in row.as_chunks::<3>().0.iter().enumerate() {
                let (b, g, r) = (p[0], p[1], p[2]);
                rs0 += u32::from(b);
                rs1 += u32::from(g);
                rs2 += u32::from(r);
                rs_sq += u64::from(b) * u64::from(b)
                    + u64::from(g) * u64::from(g)
                    + u64::from(r) * u64::from(r);
                let ps = prev_row_s[rx + 1];
                dst_s[rx + 1] = [ps[0] + rs0, ps[1] + rs1, ps[2] + rs2];
                dst_s2[rx + 1] = prev_row_s2[rx + 1] + rs_sq;
            }
        }

        let (tw, th) = (self.tw, self.th);
        let area_f = (tw * th) as f64;
        let mut peak = f64::NEG_INFINITY;
        let mut at = (0usize, 0usize);
        let mut cur_thresh = 0.90f64;
        let mut thresh_norm_f32 = (cur_thresh * self.t_norm * (1.0 - 1e-5)) as f32;
        let mut min_factor = (cur_thresh * self.t_norm).powi(2) * (1.0 - 1e-12);
        #[cfg(target_arch = "x86_64")]
        let avx2 = is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let avx2 = false;

        for ry in 0..=rh - th {
            let top = &int_sum[ry * stride..];
            let bot = &int_sum[(ry + th) * stride..];
            let top2 = &int_sum2[ry * stride..];
            let bot2 = &int_sum2[(ry + th) * stride..];
            for rx in 0..=rw - tw {
                let [b0, g0, r0] = top[rx];
                let [b1, g1, r1] = top[rx + tw];
                let [b2, g2, r2] = bot[rx];
                let [b3, g3, r3] = bot[rx + tw];
                let sb = ((b3 - b1) - (b2 - b0)) as f64;
                let sg = ((g3 - g1) - (g2 - g0)) as f64;
                let sr = ((r3 - r1) - (r2 - r0)) as f64;
                let sum2 = ((bot2[rx + tw] - top2[rx + tw]) - (bot2[rx] - top2[rx])) as f64;
                let tot_sq_over_n = (sb * sb + sg * sg + sr * sr) / area_f;
                let variance = sum2 - tot_sq_over_n;
                if variance <= 1e-6 {
                    continue;
                }
                let var_f32 = variance as f32;
                let t_sqrt_v = thresh_norm_f32 * var_f32.sqrt();
                let mut dot_c = 0.0f32;
                let mut ic2 = 0.0f32;
                let mut prev_idx = 0usize;
                let mut ok = true;
                for cp in &self.checkpoints {
                    for wv in &self.wavelets[prev_idx..cp.end_idx] {
                        let lt = &int_sum[(ry + wv.ly0) * stride..];
                        let lb = &int_sum[(ry + wv.ly1) * stride..];
                        let (l0, l1, l2, l3) = (
                            lt[rx + wv.lx0],
                            lt[rx + wv.lx1],
                            lb[rx + wv.lx0],
                            lb[rx + wv.lx1],
                        );
                        let (r0, r1, r2, r3) = if wv.ry0 == wv.ly0 && wv.ry1 == wv.ly1 {
                            (
                                lt[rx + wv.rx0],
                                lt[rx + wv.rx1],
                                lb[rx + wv.rx0],
                                lb[rx + wv.rx1],
                            )
                        } else {
                            let rt = &int_sum[(ry + wv.ry0) * stride..];
                            let rb = &int_sum[(ry + wv.ry1) * stride..];
                            (
                                rt[rx + wv.rx0],
                                rt[rx + wv.rx1],
                                rb[rx + wv.rx0],
                                rb[rx + wv.rx1],
                            )
                        };
                        for c in 0..3 {
                            let bl = ((l3[c] - l1[c]) - (l2[c] - l0[c])) as f32;
                            let br = ((r3[c] - r1[c]) - (r2[c] - r0[c])) as f32;
                            let ci = (bl * wv.inv_al - br * wv.inv_ar) * wv.scale;
                            dot_c += ci * wv.ct[c];
                            ic2 += ci * ci;
                        }
                    }
                    prev_idx = cp.end_idx;
                    let rhs = t_sqrt_v - dot_c;
                    if rhs > 0.0 && (var_f32 - ic2).max(0.0) * cp.rem_norm_sq < rhs * rhs {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    continue;
                }
                let dot_it = dot_u8_rect(
                    &src_slice[src_base..],
                    src_stride,
                    rx * 3,
                    ry,
                    &self.pixels,
                    tw * 3,
                    th,
                    avx2,
                ) as f64;
                let c_val = dot_it - (self.mean[0] * sb + self.mean[1] * sg + self.mean[2] * sr);
                if c_val <= 0. || c_val * c_val < min_factor * variance {
                    continue;
                }
                let sim = (c_val / (self.t_norm * variance.sqrt())).clamp(-1., 1.);
                if sim > peak {
                    peak = sim;
                    at = (rx, ry);
                    if sim > cur_thresh {
                        cur_thresh = sim;
                        thresh_norm_f32 = (cur_thresh * self.t_norm * (1.0 - 1e-5)) as f32;
                        min_factor = (cur_thresh * self.t_norm).powi(2) * (1.0 - 1e-12);
                    }
                }
            }
        }
        Ok((peak >= 0.90).then(|| {
            [
                bounds.x as f64 + (at.0 as f64 + tw as f64 / 2.) * bounds.width as f64 / a.width as f64,
                bounds.y as f64 + (at.1 as f64 + th as f64 / 2.) * bounds.height as f64 / a.height as f64,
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

fn configure_opencv_threads(threads: i32) -> Result<()> {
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
        if !f.valid() {
            return None;
        }
        let roi = [
            (c.at("score_roi", 0) * f.width as f64) as isize,
            (c.at("score_roi", 1) * f.height as f64) as isize,
            (c.at("score_roi", 2) * f.width as f64) as isize,
            (c.at("score_roi", 3) * f.height as f64) as isize,
        ];
        let [l, t, r, b] = roi;
        if l < 0 || t < 0 || l >= r || t >= b || r > f.width as isize || b > f.height as isize {
            return None;
        }
        let glyphs = segment_glyphs(f, roi.map(|v| v as usize)).ok()?;
        if glyphs.is_empty() {
            return None;
        }
        glyphs.iter().try_fold(0i32, |total, g| {
            let v = normalized(g).ok()?;
            let mut best = (0, f64::NEG_INFINITY);
            for (id, tpl) in self.digits.iter().enumerate() {
                let score = v
                    .iter()
                    .zip(tpl)
                    .map(|(&a, &b)| f64::from(a) * f64::from(b))
                    .sum();
                if score > best.1 {
                    best = (id, score)
                }
            }
            if best.1 < 0.80 {
                return None;
            }
            total.checked_mul(10)?.checked_add(best.0 as i32)
        })
    }
    /// Input and returned click coordinates use the same recognition frame (after for_recognition).
    pub(crate) fn state(&self, f: &Frame, cfg: &Config) -> Result<ScreenState> {
        if !f.valid() {
            return Err("图像缓冲区尺寸无效".into());
        }
        let center = |text: &ScreenText| text.center(f).map_err(|e| e.to_string());
        if center(&self.skin_title)?.is_some() {
            return Ok(ScreenState::SkinModal);
        }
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
        if center(&self.new_record)?.is_some() {
            return Ok(ScreenState::ResultPending);
        }
        Ok(if dark {
            ScreenState::UnknownDark
        } else {
            ScreenState::Board
        })
    }

    pub fn button(&self, f: &Frame) -> Result<Option<(bool, [f64; 2])>> {
        if !f.valid() {
            return Err("图像缓冲区尺寸无效".into());
        }
        let (w, h) = (f.width, f.height);
        if self.buttons.iter().all(|t| t.w >= w || t.h >= h) {
            return Ok(None);
        }
        #[cfg(target_arch = "x86_64")]
        let avx2 = is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let avx2 = false;
        let cache = &mut *self.cache.borrow_mut();
        let use_pool = w * h >= 65_536 && self.fft_threads > 1;
        if use_pool && cache.pool.is_none() {
            cache.pool = Some(WorkPool::new(self.fft_threads - 1));
        }
        let pool_threads = cache.pool.as_ref().map_or(1, WorkPool::max_threads);
        if cache
            .spectra
            .as_ref()
            .is_none_or(|s| s.size != (w, h) || s.thread_scratch.len() < pool_threads)
        {
            cache.spectra = Some(ButtonSpectra::new(&self.buttons, w, h, pool_threads));
        }
        let spectra = cache.spectra.as_mut().unwrap();
        let band_best = (spectra.active[0] || spectra.active[1])
            .then(|| spectra.run_fft_ncc(f, &self.buttons, cache.pool.as_ref(), avx2));
        let mut best = None;
        let mut best_score = 0.70f64;
        for (id, tpl) in self.buttons.iter().enumerate() {
            if tpl.w >= w || tpl.h >= h {
                continue;
            }
            let (score, at) = if tpl.norm <= f64::EPSILON {
                (1., (0, 0))
            } else {
                let hit = band_best.as_ref().unwrap()[id];
                (hit.score, hit.at)
            };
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
            unresolved_target_shadow: false,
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
}
