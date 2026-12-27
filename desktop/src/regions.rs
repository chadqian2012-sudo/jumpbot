//! Binary masks stored in horizontal words. The morphology kernels visit 64 pixels at once.
#[derive(Clone, PartialEq, Eq)]
pub(crate) struct Mask {
    width: usize,
    height: usize,
    stride: usize,
    bits: Vec<u64>,
}

#[derive(Default)]
pub(crate) struct RegionScratch {
    morph: Vec<u64>,
    spans: Vec<Span>,
    parents: Vec<usize>,
    exterior: Vec<bool>,
    labels: Vec<i32>,
    span_heads: Vec<u32>,
    span_next: Vec<u32>,
}

impl RegionScratch {
    // component_stats resolves the IDs without changing the row order.
    pub(crate) fn component_overlap(&self, id: usize, bounds: [i32; 4]) -> usize {
        let [x, y, w, h] = bounds.map(|v| v as usize);
        let first = self.spans.partition_point(|s| s.y < y);
        self.spans[first..].iter()
            .take_while(|s| s.y < y + h)
            .filter(|s| s.id == id)
            .map(|s| s.end.min(x + w).saturating_sub(s.x.max(x)))
            .sum()
    }
}

pub(crate) struct PieceRegions {
    mask: Mask,
    pub(crate) stats: Vec<[i32; 5]>,
}

impl PieceRegions {
    pub(crate) fn recycle(self, buf: &mut Vec<u64>) {
        self.mask.recycle(buf);
    }

    pub(crate) fn foreground_in(&self, bounds: [i32; 4], mask: &[u8]) -> usize {
        let [x, y, w, h] = bounds.map(|n| n as usize);
        let mut count = 0;
        for row in 0..h {
            let words = &self.mask.bits[(y + row) * self.mask.stride..][..self.mask.stride];
            let sil = &mask[row * w..][..w];
            for (dx, &occupied) in sil.iter().enumerate() {
                if occupied != 0 {
                    let px = x + dx;
                    count += usize::from(((words[px / 64] >> (px % 64)) & 1) != 0);
                }
            }
        }
        count
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn pack_pixels_avx2(pixels: &[u8], width: usize, bits: &mut Vec<u64>) {
    use std::arch::x86_64::*;
    let zero256 = _mm256_setzero_si256();
    let zero128 = _mm_setzero_si128();
    for row in pixels.chunks_exact(width) {
        for word in row.chunks(64) {
            let mut value = 0u64;
            let mut start = 0usize;
            for lane in word.as_chunks::<32>().0 {
                let v = _mm256_loadu_si256(lane.as_ptr().cast());
                let nonzero = !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, zero256)) as u32);
                value |= u64::from(nonzero) << start;
                start += 32;
            }
            for lane in word[start..].as_chunks::<16>().0 {
                let v = _mm_loadu_si128(lane.as_ptr().cast());
                let nonzero = !_mm_movemask_epi8(_mm_cmpeq_epi8(v, zero128)) as u16;
                value |= u64::from(nonzero) << start;
                start += 16;
            }
            for (i, &p) in word[start..].iter().enumerate() {
                value |= u64::from(p != 0) << (start + i);
            }
            bits.push(value);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn pack_le_threshold_avx2(pixels: &[u8], width: usize, thresh: u8, bits: &mut Vec<u64>) {
    use std::arch::x86_64::*;
    let vt256 = _mm256_set1_epi8(thresh as i8);
    let vt128 = _mm_set1_epi8(thresh as i8);
    for row in pixels.chunks_exact(width) {
        for word in row.chunks(64) {
            let mut value = 0u64;
            let mut start = 0usize;
            for lane in word.as_chunks::<32>().0 {
                let v = _mm256_loadu_si256(lane.as_ptr().cast());
                let le = _mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_min_epu8(v, vt256), v)) as u32;
                value |= u64::from(le) << start;
                start += 32;
            }
            for lane in word[start..].as_chunks::<16>().0 {
                let v = _mm_loadu_si128(lane.as_ptr().cast());
                let le = _mm_movemask_epi8(_mm_cmpeq_epi8(_mm_min_epu8(v, vt128), v)) as u16;
                value |= u64::from(le) << start;
                start += 16;
            }
            for (i, &p) in word[start..].iter().enumerate() {
                value |= u64::from(p <= thresh) << (start + i);
            }
            bits.push(value);
        }
    }
}

impl Mask {
    pub(crate) fn zeros(width: usize, height: usize) -> Self {
        let stride = width.div_ceil(64);
        Self {
            width,
            height,
            stride,
            bits: vec![0u64; stride * height],
        }
    }

    pub(crate) fn zeros_into(width: usize, height: usize, buf: &mut Vec<u64>) -> Self {
        let stride = width.div_ceil(64);
        let mut bits = std::mem::take(buf);
        bits.clear();
        bits.resize(stride * height, 0);
        Self {
            width,
            height,
            stride,
            bits,
        }
    }

    #[inline]
    pub(crate) fn row_words_mut(&mut self, y: usize) -> &mut [u64] {
        &mut self.bits[y * self.stride..(y + 1) * self.stride]
    }

    #[inline]
    pub(crate) fn has(&self, x: usize, y: usize) -> bool {
        (self.bits[y * self.stride + (x >> 6)] >> (x & 63)) & 1 != 0
    }

    pub(crate) fn from_le_threshold_into(
        pixels: &[u8],
        width: usize,
        height: usize,
        thresh: u8,
        buf: &mut Vec<u64>,
    ) -> Self {
        let stride = width.div_ceil(64);
        let mut bits = std::mem::take(buf);
        bits.clear();
        bits.reserve(stride * height);
        if width == 0 || height == 0 {
            return Self {
                width,
                height,
                stride,
                bits,
            };
        }
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 support verified above.
            unsafe { pack_le_threshold_avx2(pixels, width, thresh, &mut bits) };
            return Self {
                width,
                height,
                stride,
                bits,
            };
        }
        for row in pixels.chunks_exact(width) {
            for word in row.chunks(64) {
                let mut value = 0u64;
                for (i, &p) in word.iter().enumerate() {
                    value |= u64::from(p <= thresh) << i;
                }
                bits.push(value);
            }
        }
        Self {
            width,
            height,
            stride,
            bits,
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.bits.iter().all(|&w| w == 0)
    }

    pub(crate) fn from_pixels(pixels: &[u8], width: usize, height: usize) -> Self {
        let mut bits = Vec::new();
        Self::from_pixels_into(pixels, width, height, &mut bits)
    }

    pub(crate) fn from_pixels_into(
        pixels: &[u8],
        width: usize,
        height: usize,
        buf: &mut Vec<u64>,
    ) -> Self {
        let stride = width.div_ceil(64);
        let mut bits = std::mem::take(buf);
        bits.clear();
        bits.reserve(stride * height);
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 support verified above.
            unsafe { pack_pixels_avx2(pixels, width, &mut bits) };
            return Self {
                width,
                height,
                stride,
                bits,
            };
        }
        for row in pixels.chunks_exact(width) {
            for word in row.chunks(64) {
                let mut value = 0u64;
                let mut start = 0;
                #[cfg(target_arch = "x86_64")]
                {
                    use std::arch::x86_64::*;
                    let zero128 = unsafe { _mm_setzero_si128() };
                    for lane in word.as_chunks::<16>().0 {
                        // SSE2 is part of x86-64. Each load is wholly inside this slice.
                        let nonzero = unsafe {
                            let v = _mm_loadu_si128(lane.as_ptr().cast());
                            !_mm_movemask_epi8(_mm_cmpeq_epi8(v, zero128)) as u16
                        };
                        value |= u64::from(nonzero) << start;
                        start += 16;
                    }
                }
                for (i, &p) in word[start..].iter().enumerate() {
                    value |= u64::from(p != 0) << (start + i);
                }
                bits.push(value);
            }
        }
        Self {
            width,
            height,
            stride,
            bits,
        }
    }

    pub(crate) fn recycle(self, buf: &mut Vec<u64>) {
        *buf = self.bits;
    }

    fn trim_rows(&mut self, y0: usize, y1: usize) {
        let tail = self.width % 64;
        if tail != 0 {
            let mask = (1u64 << tail) - 1;
            let stride = self.stride;
            for row in self.bits[y0 * stride..y1 * stride].chunks_exact_mut(stride) {
                row[stride - 1] &= mask;
            }
        }
    }

    fn active_rows(&self) -> Option<(usize, usize)> {
        let stride = self.stride;
        if stride == 0 || self.height == 0 {
            return None;
        }
        let first = self
            .bits
            .chunks_exact(stride)
            .position(|row| row.iter().any(|&w| w != 0))?;
        let last = self
            .bits
            .chunks_exact(stride)
            .rposition(|row| row.iter().any(|&w| w != 0))
            .unwrap();
        Some((first, last + 1))
    }

    fn invert(&mut self, lo: usize, hi: usize) {
        self.bits[lo * self.stride..hi * self.stride].iter_mut().for_each(|word| *word = !*word);
        self.trim_rows(lo, hi);
    }

    /// Grow a square by Chebyshev distance, doubling the covered interval at each pass.
    fn grow_with(&mut self, radius: usize, scratch: &mut Vec<u64>) {
        if radius == 0 {
            return;
        }
        let Some((mut y0, mut y1)) = self.active_rows() else {
            return;
        };
        let stride = self.stride;
        let len = self.bits.len();
        scratch.resize(len, 0);
        // Keep `scratch` all-zero outside `[y0, y1)` so swaps preserve the zero-row invariant.
        if y0 > 0 {
            scratch[..y0 * stride].fill(0);
        }
        if y1 < self.height {
            scratch[y1 * stride..].fill(0);
        }
        let mut covered = 0;
        while covered < radius {
            // Doubling (`covered + 1`) keeps boundary clipping exact with no interior gaps
            // and capping at 63 prevents `64 - shift` underflow for large radii.
            let shift = (covered + 1).min(radius - covered).min(63);
            let inv_shift = 64 - shift;
            let lo_idx = y0 * stride;
            let hi_idx = y1 * stride;
            for (row, out) in self.bits[lo_idx..hi_idx]
                .chunks_exact(stride)
                .zip(scratch[lo_idx..hi_idx].chunks_exact_mut(stride))
            {
                if stride == 1 {
                    let here = row[0];
                    out[0] = here | (here << shift) | (here >> shift);
                } else if stride >= 2 {
                    out[0] = row[0] | (row[0] << shift) | (row[0] >> shift) | (row[1] << inv_shift);
                    let last = stride - 1;
                    for i in 1..last {
                        let here = row[i];
                        out[i] = here
                            | (here << shift)
                            | (here >> shift)
                            | (row[i - 1] >> inv_shift)
                            | (row[i + 1] << inv_shift);
                    }
                    let here = row[last];
                    out[last] =
                        here | (here << shift) | (here >> shift) | (row[last - 1] >> inv_shift);
                }
            }
            std::mem::swap(&mut self.bits, scratch);
            self.trim_rows(y0, y1);
            if shift < self.height {
                let ny0 = y0.saturating_sub(shift);
                let ny1 = (y1 + shift).min(self.height);
                let step = shift * stride;
                let bits = &self.bits;
                // Only touch active rows `[ny0, ny1)`; outside this range both buffers stay zero.
                let seg_start = ny0 * stride;
                let seg_end = ny1 * stride;
                let mid_lo = seg_start.max(step).min(seg_end);
                let mid_hi = seg_end.min(len - step).max(seg_start);
                if mid_lo <= mid_hi {
                    // Top band `[seg_start..mid_lo)`: only `bits[i]` and `bits[i + step]`.
                    for (out, (&a, &b)) in scratch[seg_start..mid_lo].iter_mut().zip(
                        bits[seg_start..mid_lo]
                            .iter()
                            .zip(&bits[seg_start + step..mid_lo + step]),
                    ) {
                        *out = a | b;
                    }
                    // Interior `[mid_lo..mid_hi)`: `bits[i] | bits[i - step] | bits[i + step]`.
                    for (out, ((&a, &lo), &hi)) in scratch[mid_lo..mid_hi].iter_mut().zip(
                        bits[mid_lo..mid_hi]
                            .iter()
                            .zip(&bits[mid_lo - step..mid_hi - step])
                            .zip(&bits[mid_lo + step..mid_hi + step]),
                    ) {
                        *out = a | lo | hi;
                    }
                    // Bottom band `[mid_hi..seg_end)`: only `bits[i]` and `bits[i - step]`.
                    for (out, (&a, &b)) in scratch[mid_hi..seg_end].iter_mut().zip(
                        bits[mid_hi..seg_end]
                            .iter()
                            .zip(&bits[mid_hi - step..seg_end - step]),
                    ) {
                        *out = a | b;
                    }
                } else {
                    // `step > len / 2` (very short image): `mid_hi < mid_lo`.
                    for (out, (&a, &b)) in scratch[seg_start..mid_hi].iter_mut().zip(
                        bits[seg_start..mid_hi]
                            .iter()
                            .zip(&bits[seg_start + step..mid_hi + step]),
                    ) {
                        *out = a | b;
                    }
                    scratch[mid_hi..mid_lo].copy_from_slice(&bits[mid_hi..mid_lo]);
                    for (out, (&a, &b)) in scratch[mid_lo..seg_end].iter_mut().zip(
                        bits[mid_lo..seg_end]
                            .iter()
                            .zip(&bits[mid_lo - step..seg_end - step]),
                    ) {
                        *out = a | b;
                    }
                }
                std::mem::swap(&mut self.bits, scratch);
                y0 = ny0;
                y1 = ny1;
            }
            covered += shift;
        }
    }

    #[cfg(test)]
    fn grow(&mut self, radius: usize) {
        let mut scratch = Vec::new();
        self.grow_with(radius, &mut scratch);
    }

    fn erode_with(&mut self, radius: usize, scratch: &mut Vec<u64>) {
        let Some((first, end)) = self.active_rows() else {
            return;
        };
        // One empty row on each side supplies the nearest background for every column.
        let lo = first.saturating_sub(1);
        let hi = (end + 1).min(self.height);
        self.invert(lo, hi);
        self.grow_with(radius, scratch);
        self.invert(lo.saturating_sub(radius), hi.saturating_add(radius).min(self.height));
    }

    #[cfg(test)]
    fn erode(&mut self, radius: usize) {
        let mut scratch = Vec::new();
        self.erode_with(radius, &mut scratch);
    }

    pub(crate) fn erode_rect(&mut self, radius: usize, scratch: &mut Vec<u64>) {
        if radius > 0 {
            self.erode_with(radius, scratch);
        }
    }

    pub(crate) fn close_rect(&mut self, radius: usize, scratch: &mut Vec<u64>) {
        if radius > 0 {
            self.grow_with(radius, scratch);
            self.erode_with(radius, scratch);
        }
    }

    pub(crate) fn open_rect(&mut self, radius: usize, scratch: &mut Vec<u64>) {
        if radius > 0 {
            self.erode_with(radius, scratch);
            self.grow_with(radius, scratch);
        }
    }

    #[inline]
    pub(crate) fn dims(&self) -> (usize, usize) {
        (self.width, self.height)
    }

    pub(crate) fn write_padded_i8_interior(&self, out: &mut [i8], stride: usize) {
        debug_assert_eq!(stride, self.width + 2);
        debug_assert_eq!(out.len(), stride * (self.height + 2));
        for (y, row_bits) in self.bits.chunks_exact(self.stride).enumerate() {
            let out_row = &mut out[(y + 1) * stride + 1..(y + 1) * stride + 1 + self.width];
            for (wi, &word) in row_bits.iter().enumerate() {
                if word == 0 {
                    continue;
                }
                let base = wi * 64;
                if word == u64::MAX && base + 64 <= self.width {
                    out_row[base..base + 64].fill(1);
                    continue;
                }
                let mut w = word;
                while w != 0 {
                    let tz = w.trailing_zeros() as usize;
                    out_row[base + tz] = 1;
                    w &= w - 1;
                }
            }
        }
    }

    pub(crate) fn write_subrect_padded_i8(
        &self,
        ox: usize,
        oy: usize,
        w: usize,
        h: usize,
        out: &mut Vec<i8>,
    ) {
        let stride = w + 2;
        out.clear();
        out.resize(stride * (h + 2), 0);
        if w == 0 || h == 0 {
            return;
        }
        let end_x = ox + w;
        let first_w = ox / 64;
        let last_w = (end_x - 1) / 64;
        for dy in 0..h {
            let row_bits = &self.bits[(oy + dy) * self.stride..][..self.stride];
            let out_row = &mut out[(dy + 1) * stride + 1..(dy + 1) * stride + 1 + w];
            for (wi, &raw) in row_bits.iter().enumerate().take(last_w + 1).skip(first_w) {
                if raw == 0 {
                    continue;
                }
                let bit_lo = ox.saturating_sub(wi * 64);
                let bit_hi = (end_x - wi * 64).min(64);
                let mut word = raw & (u64::MAX << bit_lo) & (u64::MAX >> (64 - bit_hi));
                if word == 0 {
                    continue;
                }
                if word == u64::MAX && bit_lo == 0 && bit_hi == 64 {
                    let dst_off = wi * 64 - ox;
                    out_row[dst_off..dst_off + 64].fill(1);
                    continue;
                }
                let base = wi * 64;
                while word != 0 {
                    let tz = word.trailing_zeros() as usize;
                    out_row[base + tz - ox] = 1;
                    word &= word - 1;
                }
            }
        }
    }

    pub(crate) fn write_bytes(&self, out: &mut [u8]) {
        debug_assert_eq!(out.len(), self.width * self.height);
        out.fill(0);
        for (row_bits, out_row) in self
            .bits
            .chunks_exact(self.stride)
            .zip(out.chunks_exact_mut(self.width))
        {
            for (wi, &word) in row_bits.iter().enumerate() {
                if word == 0 {
                    continue;
                }
                let base = wi * 64;
                if word == u64::MAX && base + 64 <= self.width {
                    out_row[base..base + 64].fill(255);
                    continue;
                }
                let mut w = word;
                while w != 0 {
                    let tz = w.trailing_zeros() as usize;
                    out_row[base + tz] = 255;
                    w &= w - 1;
                }
            }
        }
    }

    pub(crate) fn piece_with(mut self, scratch: &mut RegionScratch) -> PieceRegions {
        self.erode_with(2, &mut scratch.morph);
        if self.is_empty() {
            return PieceRegions {
                mask: self,
                stats: vec![[0; 5]],
            };
        }
        self.grow_with(4, &mut scratch.morph);
        self.erode_with(2, &mut scratch.morph);
        let stats = self.component_stats(scratch);
        PieceRegions { mask: self, stats }
    }

    pub(crate) fn paint_span(&mut self, y: usize, x: usize, end: usize, fill: bool) {
        let row = &mut self.bits[y * self.stride..][..self.stride];
        let last = (end - 1) / 64;
        for (i, word) in row.iter_mut().enumerate().take(last + 1).skip(x / 64) {
            let a = x.saturating_sub(i * 64);
            let b = (end - i * 64).min(64);
            let mask = (u64::MAX << a) & (u64::MAX >> (64 - b));
            if fill {
                *word |= mask;
            } else {
                *word &= !mask;
            }
        }
    }

    fn prepare_blocks(&mut self, piece: &mut Mask, scratch: &mut RegionScratch) {
        piece.grow_with(2, &mut scratch.morph);
        for (dst, &pawn) in self.bits.iter_mut().zip(&piece.bits) {
            *dst &= !pawn;
        }
        // Closing can join an isolated rectangular strip to a nearby platform.
        // Its complete perimeter already encloses its final contour. Keep it
        // separate through closing, then restore it as an ordinary candidate.
        const CLOSE_RADIUS: usize = 2;
        let neighbor_distance = 2 * CLOSE_RADIUS + 1;
        let mut strips = Vec::new();
        for stats in self.component_stats(scratch).into_iter().skip(1) {
            let [x, y, w, h, _] = stats.map(|v| v as usize);
            if h < 3 || w / h < 3 {
                continue;
            }
            let (right, bottom) = (x + w - 1, y + h - 1);
            let set = |x: usize, y: usize| self.bits[y * self.stride + x / 64] >> (x % 64) & 1 != 0;
            if (x..=right).all(|i| set(i, y) && set(i, bottom))
                && (y + 1..bottom).all(|j| set(x, j) && set(right, j))
                && (bottom + 1..=(bottom + neighbor_distance).min(self.height - 1)).any(|j| {
                    (x.saturating_sub(neighbor_distance)
                        ..=(right + neighbor_distance).min(self.width - 1))
                        .any(|i| set(i, j))
                })
            {
                strips.push((x, y, w, h));
            }
        }
        for &(x, y, w, h) in &strips {
            for j in y..y + h {
                self.paint_span(j, x, x + w, false);
            }
        }
        self.grow_with(CLOSE_RADIUS, &mut scratch.morph);
        self.erode_with(CLOSE_RADIUS + 1, &mut scratch.morph);
        self.grow_with(1, &mut scratch.morph);
        for (x, y, w, h) in strips {
            for j in y..y + h {
                self.paint_span(j, x, x + w, true);
            }
        }
        // An exterior contour includes enclosed holes. The eight-connected
        // foreground has a four-connected background, including at diagonals.
        self.invert(0, self.height);
        self.label_runs::<true>(false, &mut scratch.spans, &mut scratch.parents);
        scratch.exterior.clear();
        scratch.exterior.resize(scratch.parents.len(), false);
        for span in &scratch.spans {
            if span.y == 0 || span.y + 1 == self.height || span.x == 0 || span.end == self.width {
                scratch.exterior[root(&mut scratch.parents, span.id)] = true;
            }
        }
        // Restore the foreground and fill only enclosed background spans.
        self.invert(0, self.height);
        for span in &scratch.spans {
            if !scratch.exterior[root(&mut scratch.parents, span.id)] {
                self.paint_span(span.y, span.x, span.end, true);
            }
        }
    }

    pub(crate) fn blocks(mut self, mut piece: Mask) -> Regions {
        let mut scratch = RegionScratch::default();
        self.prepare_blocks(&mut piece, &mut scratch);
        self.regions()
    }

    pub(crate) fn spans_with<'a>(&self, scratch: &'a mut RegionScratch) -> BlockRegionsRef<'a> {
        let stats = self.component_stats(scratch);
        scratch.span_heads.clear();
        scratch.span_heads.resize(stats.len(), u32::MAX);
        scratch.span_next.clear();
        for (idx, span) in scratch.spans.iter().enumerate() {
            scratch.span_next.push(scratch.span_heads[span.id]);
            scratch.span_heads[span.id] = idx as u32;
        }
        BlockRegionsRef {
            width: self.width,
            stats,
            spans: &scratch.spans,
            span_heads: &scratch.span_heads,
            span_next: &scratch.span_next,
        }
    }

    pub(crate) fn blocks_spans_with<'a>(
        &mut self,
        piece: &mut Mask,
        scratch: &'a mut RegionScratch,
    ) -> BlockRegionsRef<'a> {
        self.prepare_blocks(piece, scratch);
        self.spans_with(scratch)
    }

    fn label_runs<const KEEP: bool>(
        &self,
        diagonal: bool,
        spans: &mut Vec<Span>,
        parents: &mut Vec<usize>,
    ) {
        parents.clear();
        self.scan_runs::<KEEP>(diagonal, spans, |_, _, _, mut neighbors| {
            if let Some(first) = neighbors.next() {
                // A continuing run inherits its label. Only bridges need a union.
                let mut label = root(parents, first.id);
                for old in neighbors {
                    let other = root(parents, old.id);
                    parents[label.max(other)] = label.min(other);
                    label = label.min(other);
                }
                label
            } else {
                let label = parents.len();
                parents.push(label);
                label
            }
        });
    }

    // Special platforms need totals, not reusable contours. Keep just two rows
    // while resolving bridges, then replay the same runs in first-pixel order.
    pub(crate) fn collect_components<T>(
        &self,
        mut visit: impl FnMut(&mut Vec<T>, usize, usize, usize, usize),
    ) -> Vec<T> {
        let mut rows = Vec::new();
        let mut parents = Vec::new();
        self.label_runs::<false>(true, &mut rows, &mut parents);
        let mut stats = Vec::with_capacity(Self::compact(&mut parents));
        let mut ids = parents.into_iter();
        self.scan_runs::<false>(true, &mut rows, |y, start, end, mut neighbors| {
            // A new label was created exactly when there were no neighbours.
            let id = match neighbors.next() {
                Some(span) => span.id,
                None => ids.next().unwrap(),
            };
            visit(&mut stats, id, y, start, end);
            id
        });
        stats
    }

    fn scan_runs<const KEEP: bool>(
        &self,
        diagonal: bool,
        spans: &mut Vec<Span>,
        mut assign: impl FnMut(usize, usize, usize, std::slice::Iter<'_, Span>) -> usize,
    ) {
        spans.clear();
        if KEEP {
            spans.reserve(self.height.saturating_mul(2));
        }
        let mut previous = 0..0;
        for (y, row) in self.bits.chunks_exact(self.stride).enumerate() {
            let begin = spans.len();
            let mut next = previous.start;
            let mut x = 0;
            while x < self.width {
                let remaining = row[x / 64] >> (x % 64);
                if remaining == 0 {
                    x = (x / 64 + 1) * 64;
                    continue;
                }
                x += remaining.trailing_zeros() as usize;
                let start = x;
                loop {
                    let word = row[x / 64] >> (x % 64);
                    let n = word.trailing_ones() as usize;
                    x += n;
                    if x >= self.width || x % 64 != 0 || n == 0 {
                        break;
                    }
                }
                let margin = usize::from(diagonal);
                while next < previous.end && spans[next].end + margin <= start {
                    next += 1;
                }
                let mut limit = next;
                while limit < previous.end && spans[limit].x < x + margin {
                    limit += 1;
                }
                let id = assign(y, start, x, spans[next..limit].iter());
                spans.push(Span {
                    x: start,
                    end: x,
                    y,
                    id,
                });
            }
            if !KEEP {
                spans.drain(..begin);
            }
            previous = if KEEP { begin } else { 0 }..spans.len();
        }
    }

    fn compact(parents: &mut [usize]) -> usize {
        // Unions point to smaller indices. Compact in first-pixel order in place.
        let mut count = 0;
        for i in 0..parents.len() {
            let parent = parents[i];
            parents[i] = if i == parent {
                count += 1;
                count
            } else {
                parents[parent]
            };
        }
        count
    }

    pub(crate) fn component_stats(&self, scratch: &mut RegionScratch) -> Vec<[i32; 5]> {
        self.label_runs::<true>(true, &mut scratch.spans, &mut scratch.parents);
        let count = Self::compact(&mut scratch.parents);
        let mut stats = Vec::with_capacity(count + 1);
        stats.push([0; 5]);
        for span in &mut scratch.spans {
            span.id = scratch.parents[span.id];
            let (x, y, end) = (span.x as i32, span.y as i32, span.end as i32);
            if span.id == stats.len() {
                stats.push([x, y, end, y + 1, end - x]);
            } else {
                let s = &mut stats[span.id];
                s[0] = s[0].min(x);
                s[2] = s[2].max(end);
                s[3] = y + 1;
                s[4] += end - x;
            }
        }
        for s in &mut stats[1..] {
            s[2] -= s[0];
            s[3] -= s[1];
        }
        stats
    }

    pub(crate) fn regions_with<'a>(&self, scratch: &'a mut RegionScratch) -> RegionsRef<'a> {
        let stats = self.component_stats(scratch);
        let needed = self.width * self.height;
        scratch.labels.clear();
        scratch.labels.resize(needed, 0);
        for span in &scratch.spans {
            let base = span.y * self.width;
            scratch.labels[base + span.x..base + span.end].fill(span.id as i32);
        }
        RegionsRef {
            labels: &scratch.labels[..needed],
            stats,
        }
    }

    pub(crate) fn regions(&self) -> Regions {
        let mut scratch = RegionScratch::default();
        let res = self.regions_with(&mut scratch);
        let stats = res.stats;
        let labels = std::mem::take(&mut scratch.labels);
        Regions {
            width: self.width,
            stats,
            labels,
        }
    }
}

struct Span {
    x: usize,
    end: usize,
    y: usize,
    id: usize,
}

fn root(parents: &mut [usize], mut i: usize) -> usize {
    while parents[i] != i {
        parents[i] = parents[parents[i]];
        i = parents[i];
    }
    i
}

pub(crate) struct Regions {
    pub(crate) width: usize,
    pub(crate) labels: Vec<i32>,
    pub(crate) stats: Vec<[i32; 5]>,
}

pub(crate) struct RegionsRef<'a> {
    pub(crate) labels: &'a [i32],
    pub(crate) stats: Vec<[i32; 5]>,
}

pub(crate) struct BlockRegionsRef<'a> {
    pub(crate) width: usize,
    pub(crate) stats: Vec<[i32; 5]>,
    spans: &'a [Span],
    span_heads: &'a [u32],
    span_next: &'a [u32],
}

impl BlockRegionsRef<'_> {
    fn component_rows(&self, id: usize) -> impl Iterator<Item = (usize, usize, usize)> + '_ {
        let mut cur = self.span_heads[id];
        std::iter::from_fn(move || {
            if cur == u32::MAX {
                return None;
            }
            let span = &self.spans[cur as usize];
            cur = self.span_next[cur as usize];
            Some((span.y, span.x, span.end))
        })
    }

    pub(crate) fn fill_component(&self, id: usize, by: usize, value: u8, mask: &mut [u8]) {
        for (y, x, end) in self.component_rows(id) {
            let base = (y - by) * self.width;
            mask[base + x..base + end].fill(value);
        }
    }

    pub(crate) fn paint_component_into_mask(
        &self,
        id: usize,
        bx: usize,
        by: usize,
        pad: usize,
        dst: &mut Mask,
    ) {
        for (y, x, end) in self.component_rows(id) {
            dst.paint_span(y - by + pad, x - bx + pad, end - bx + pad, true);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn closing_keeps_a_detached_strip_and_the_platform_below_separate() {
        let (w, h) = (128, 80);
        let regions = |pixels: &[u8]| {
            Mask::from_pixels(pixels, w, h).blocks(Mask::from_pixels(&vec![0; w * h], w, h))
        };
        for gap in [1, 7, 8, 9] {
            let top = 20 + gap;
            let mut pixels = vec![0; w * h];
            for dy in 0..36 {
                let half = dy.min(18);
                pixels[(top + dy) * w + 90 - half..=(top + dy) * w + 90 + half].fill(1);
            }
            let platform = regions(&pixels);
            for y in 10..20 {
                pixels[y * w + 42..y * w + 96].fill(1);
            }
            pixels[14 * w + 61..14 * w + 72].fill(0); // Ink holes inside the strip.
            let both = regions(&pixels);
            assert_eq!(both.stats.len(), 3, "gap={gap}");
            assert_eq!(both.stats[1], [42, 10, 54, 10, 540]);
            assert_eq!(both.stats[2], platform.stats[1], "gap={gap}");
            assert!(both.labels[top * w..]
                .iter()
                .zip(&platform.labels[top * w..])
                .all(|(&a, &b)| (a != 0) == (b != 0)));
        }
    }

    #[test]
    fn word_boundaries_and_diagonal_holes_match_pixel_neighborhoods() {
        use std::collections::VecDeque;
        fn step(p: &[u8], w: usize, r: usize, grow: bool) -> Vec<u8> {
            let h = p.len() / w;
            (0..p.len())
                .map(|i| {
                    let (x, y) = (i % w, i / w);
                    let any = (y.saturating_sub(r)..=(y + r).min(h - 1)).any(|yy| {
                        p[yy * w + x.saturating_sub(r)..=yy * w + (x + r).min(w - 1)]
                            .iter()
                            .any(|v| (*v != 0) == grow)
                    });
                    u8::from(any == grow)
                })
                .collect()
        }
        for w in [1, 3, 63, 64, 65, 127, 129] {
            let h = 17;
            let mut original = vec![0; w * h];
            for (i, p) in original.iter_mut().enumerate() {
                let (x, y) = (i % w, i / w);
                *p = u8::from(
                    (3..w.saturating_sub(3)).contains(&x)
                        && (2..15).contains(&y)
                        && ((x / 11 + y / 7) % 4 != 2),
                );
            }
            let make = || Mask::from_pixels(&original, w, h);
            for radius in [1, 2, 4, 5, 8] {
                for grow in [false, true] {
                    let mut mask = make();
                    if grow {
                        mask.grow(radius)
                    } else {
                        mask.erode(radius)
                    }
                    let actual = mask
                        .regions()
                        .labels
                        .into_iter()
                        .map(|v| u8::from(v != 0))
                        .collect::<Vec<_>>();
                    assert_eq!(
                        actual,
                        step(&original, w, radius, grow),
                        "width {w} radius {radius}, dilation {grow}"
                    );
                }
            }
            let expected = step(
                &step(
                    &step(&step(&original, w, 2, true), w, 2, false),
                    w,
                    1,
                    false,
                ),
                w,
                1,
                true,
            );
            let mut outside = vec![false; w * h];
            let mut queue = VecDeque::new();
            for (i, &v) in expected.iter().enumerate() {
                if v == 0 && (i % w == 0 || i % w == w - 1 || i / w == 0 || i / w == h - 1) {
                    outside[i] = true;
                    queue.push_back(i);
                }
            }
            while let Some(i) = queue.pop_front() {
                for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                    let (x, y) = ((i % w) as isize + dx, (i / w) as isize + dy);
                    if (0..w as isize).contains(&x) && (0..h as isize).contains(&y) {
                        let j = y as usize * w + x as usize;
                        if !outside[j] && expected[j] == 0 {
                            outside[j] = true;
                            queue.push_back(j);
                        }
                    }
                }
            }
            let result = make().blocks(Mask::from_pixels(&vec![0; w * h], w, h));
            assert!(
                outside
                    .iter()
                    .zip(result.labels)
                    .all(|(&ex, id)| ex == (id == 0)),
                "exterior w={w}"
            );
        }

        fn reference_chebyshev_grow(p: &[u8], w: usize, h: usize, radius: usize) -> Vec<u8> {
            let mut out = vec![0u8; w * h];
            for y in 0..h {
                let y0 = y.saturating_sub(radius);
                let y1 = (y + radius).min(h - 1);
                for x in 0..w {
                    let x0 = x.saturating_sub(radius);
                    let x1 = (x + radius).min(w - 1);
                    let mut hit = false;
                    'scan: for yy in y0..=y1 {
                        for xx in x0..=x1 {
                            if p[yy * w + xx] != 0 {
                                hit = true;
                                break 'scan;
                            }
                        }
                    }
                    out[y * w + x] = u8::from(hit);
                }
            }
            out
        }

        for h in [1, 2, 3, 4, 5, 6] {
            for w in [1, 64, 65] {
                let mut original = vec![0; w * h];
                for (i, p) in original.iter_mut().enumerate() {
                    *p = u8::from((i * 7 + i / w) % 5 == 0);
                }
                for radius in [1, 2, 4, 5, 8] {
                    for grow in [false, true] {
                        let mut mask = Mask::from_pixels(&original, w, h);
                        let expected = if grow {
                            mask.grow(radius);
                            reference_chebyshev_grow(&original, w, h, radius)
                        } else {
                            mask.erode(radius);
                            let inv: Vec<u8> = original.iter().map(|&v| u8::from(v == 0)).collect();
                            reference_chebyshev_grow(&inv, w, h, radius)
                                .into_iter()
                                .map(|v| u8::from(v == 0))
                                .collect()
                        };
                        let actual: Vec<_> = mask
                            .regions()
                            .labels
                            .into_iter()
                            .map(|v| u8::from(v != 0))
                            .collect();
                        assert_eq!(
                            actual, expected,
                            "short {w}x{h} radius {radius}, dilation {grow}"
                        );
                    }
                }
            }
        }

        // Single border pixel at all 4 corners/edges must dilate without gaps, including radius >= 104.
        for &(w, h, px, py, radius) in &[
            (20usize, 10usize, 0usize, 0usize, 4usize),
            (20, 10, 19, 9, 8),
            (3, 3, 2, 2, 4),
            (5, 5, 0, 4, 4),
            (140, 3, 0, 0, 110),
        ] {
            let mut p = vec![0u8; w * h];
            p[py * w + px] = 1;
            let mut mask = Mask::from_pixels(&p, w, h);
            mask.grow(radius);
            let actual: Vec<_> = mask
                .regions()
                .labels
                .into_iter()
                .map(|v| u8::from(v != 0))
                .collect();
            let expected = reference_chebyshev_grow(&p, w, h, radius);
            assert_eq!(actual, expected, "border grow {w}x{h} ({px},{py}) r={radius}");
        }
    }

    #[test]
    fn from_pixels_avx2_handles_sign_bit_lanes_15_31_32_63() {
        for w in [32, 48, 63, 64, 65, 130] {
            let h = 5;
            let mut pixels = vec![0u8; w * h];
            for y in 0..h {
                for &lane in &[0usize, 15, 31, 32, 47, 63, 64, 95, 127] {
                    if lane < w {
                        pixels[y * w + lane] = 255;
                    }
                }
            }
            let mask = Mask::from_pixels(&pixels, w, h);
            let labels = mask.regions().labels;
            let got: Vec<u8> = labels.into_iter().map(|l| u8::from(l != 0)).collect();
            let want: Vec<u8> = pixels.iter().map(|&p| u8::from(p != 0)).collect();
            assert_eq!(got, want, "width={w}");
        }
    }

    #[test]
    fn piece_regions_foreground_in_matches_labeled_regions() {
        for w in [63, 64, 65, 129] {
            let h = 40;
            let mut pixels = vec![0u8; w * h];
            for y in 4..36 {
                for x in 3..w - 3 {
                    pixels[y * w + x] = u8::from((x / 13 + y / 9) % 3 != 0);
                }
            }
            let mut scratch = RegionScratch::default();
            let piece_regions = Mask::from_pixels(&pixels, w, h).piece_with(&mut scratch);
            let mut m = Mask::from_pixels(&pixels, w, h);
            let mut s = Vec::new();
            m.erode_with(2, &mut s);
            m.grow_with(4, &mut s);
            m.erode_with(2, &mut s);
            let labeled = m.regions();
            assert!(labeled.stats.len() > 1, "fixture lost all foreground at w={w}");
            assert_eq!(piece_regions.stats, labeled.stats, "stats w={w}");
            for &(bx, by, bw, bh) in &[
                (0i32, 0i32, w as i32, h as i32),
                (5, 6, 30.min(w as i32 - 5), 18),
                (31, 10, (w as i32 - 33).max(1), 15),
                (10, 12, 1, 10),
            ] {
                let expected_total = (0..bh as usize)
                    .map(|dy| {
                        let start = (by as usize + dy) * w + bx as usize;
                        labeled.labels[start..start + bw as usize]
                            .iter()
                            .filter(|&&l| l != 0)
                            .count()
                    })
                    .sum::<usize>();
                assert_eq!(
                    (1..piece_regions.stats.len())
                        .map(|id| scratch.component_overlap(id, [bx, by, bw, bh]))
                        .sum::<usize>(),
                    expected_total,
                    "total w={w} bbox=({bx},{by},{bw},{bh})"
                );
                let sil: Vec<u8> = (0..(bw * bh) as usize)
                    .map(|i| u8::from(i % 3 != 0))
                    .collect();
                let expected_sil = (0..bh as usize)
                    .map(|dy| {
                        let start = (by as usize + dy) * w + bx as usize;
                        labeled.labels[start..start + bw as usize]
                            .iter()
                            .zip(&sil[dy * bw as usize..][..bw as usize])
                            .filter(|(&l, &o)| l != 0 && o != 0)
                            .count()
                    })
                    .sum::<usize>();
                assert_eq!(
                    piece_regions.foreground_in([bx, by, bw, bh], &sil),
                    expected_sil,
                    "masked w={w} bbox=({bx},{by},{bw},{bh})"
                );
            }
        }

        // An arch surrounds the hit without entering it. The inner body
        // crosses its left edge and covers exactly 40% of the hit.
        let mut mask = Mask::zeros(64, 48);
        for y in 4..44 {
            mask.paint_span(y, 4, if y < 12 { 60 } else { 12 }, true);
            mask.paint_span(y, 52, 60, true);
        }
        for y in 20..36 {
            mask.paint_span(y, 24, 40, true);
        }
        let mut scratch = RegionScratch::default();
        mask.piece_with(&mut scratch);
        let hit = [30, 18, 20, 20];
        assert_eq!(scratch.component_overlap(1, hit), 0);
        assert_eq!(scratch.component_overlap(2, hit), 160);
    }

    #[test]
    fn fine_piece_occlusion_preserves_nearby_narrow_target() {
        let (w, h) = (128, 80);
        let mut fg = vec![0u8; w * h];
        let mut piece = vec![0u8; w * h];
        for y in 30..60 {
            for x in 20..36 {
                fg[y * w + x] = 1;
                piece[y * w + x] = 1;
            }
        }
        // Narrow target 4 px to the right of the piece (would be chewed by grow_with(8)).
        for y in 20..44 {
            for x in 40..54 {
                fg[y * w + x] = 1;
            }
        }
        let regions = Mask::from_pixels(&fg, w, h).blocks(Mask::from_pixels(&piece, w, h));
        assert_eq!(regions.stats.len(), 2);
        assert_eq!(regions.stats[1], [40, 20, 14, 24, 14 * 24]);
    }

    #[test]
    fn close_radius_2_keeps_adjacent_blocks_with_gap_at_least_5_separate() {
        let (w, h) = (128, 80);
        let empty_piece = vec![0u8; w * h];
        for gap in [5usize, 6, 8] {
            // Horizontal separation between two 16x16 blocks (not thin strips).
            let mut fg_h = vec![0u8; w * h];
            for y in 20..36 {
                fg_h[y * w + 20..y * w + 36].fill(1);
                fg_h[y * w + (36 + gap)..y * w + (52 + gap)].fill(1);
            }
            let regions_h =
                Mask::from_pixels(&fg_h, w, h).blocks(Mask::from_pixels(&empty_piece, w, h));
            assert_eq!(regions_h.stats.len(), 3, "horizontal gap={gap}");
            assert_eq!(regions_h.stats[1], [20, 20, 16, 16, 256], "gap={gap}");
            assert_eq!(
                regions_h.stats[2],
                [36 + gap as i32, 20, 16, 16, 256],
                "gap={gap}"
            );

            // Vertical separation between two 16x16 blocks.
            let mut fg_v = vec![0u8; w * h];
            for y in 16..32 {
                fg_v[y * w + 40..y * w + 56].fill(1);
            }
            for y in (32 + gap)..(48 + gap) {
                fg_v[y * w + 40..y * w + 56].fill(1);
            }
            let regions_v =
                Mask::from_pixels(&fg_v, w, h).blocks(Mask::from_pixels(&empty_piece, w, h));
            assert_eq!(regions_v.stats.len(), 3, "vertical gap={gap}");
            assert_eq!(regions_v.stats[1], [40, 16, 16, 16, 256], "gap={gap}");
            assert_eq!(
                regions_v.stats[2],
                [40, 32 + gap as i32, 16, 16, 256],
                "gap={gap}"
            );
        }
    }
}
