use super::{scalar_row_uninit, Tables};
use std::arch::x86_64::*;
use std::mem::MaybeUninit;

#[target_feature(enable = "avx2")]
unsafe fn store_mask(mask: __m256i, out: *mut u8) {
    let words = _mm_packs_epi32(
        _mm256_castsi256_si128(mask),
        _mm256_extracti128_si256::<1>(mask),
    );
    let bytes = _mm_packs_epi16(words, words);
    _mm_storel_epi64(out.cast(), bytes);
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn row(
    row: &[u8],
    bg: &[u8],
    base: [i32; 3],
    table: &Tables,
    piece: &mut [MaybeUninit<u8>],
    block: &mut [MaybeUninit<u8>],
) {
    let splat = |n| _mm256_set1_epi32(n);
    let add = |a, b| _mm256_add_epi32(a, b);
    let sub = |a, b| _mm256_sub_epi32(a, b);
    let gt = |a, b| _mm256_cmpgt_epi32(a, b);
    let and = |a, b| _mm256_and_si256(a, b);
    let or = |a, b| _mm256_or_si256(a, b);
    let abs = |a| _mm256_abs_epi32(a);
    let [bh, bs, bv] = base.map(splat);
    let [bg0, bg1, bg2] = [
        splat(bg[0].into()),
        splat(bg[1].into()),
        splat(bg[2].into()),
    ];
    let threshold = &table[512..];
    let t: [__m256i; 13] = std::array::from_fn(|i| splat(threshold[i]));
    let has_bright = threshold[13] != 0;
    let zero = splat(0);
    let byte = splat(255);
    let c11 = splat(11);
    let c25 = splat(25);
    let c110 = splat(110);
    let c180 = splat(180);
    let c2048 = splat(2048);
    let all_ones = splat(-1);
    let invert = |a| _mm256_xor_si256(a, all_ones);
    // Exact outputs for pixels identical to the row background color (`p == bg`).
    // Because `p == bg` has `white_dist == 0 < 12`, the white-foreground branch is always false.
    let [base_h, base_s, _base_v] = base;
    let bg_piece_byte = 255u8
        * u8::from(
            ((base_s > threshold[9] && _base_v < threshold[10]) || (_base_v < 110 && base_s > 25))
                && base_h >= threshold[11]
                && base_h <= threshold[12],
        );
    let bg_block_byte = 255u8
        * u8::from(
            0 > threshold[1]
                || (0 > threshold[2] && base_s > threshold[3])
                || 0 > threshold[4]
                || 0 > threshold[5]
                || 0 > threshold[0]
                || (has_bright && 0 > threshold[8]),
        );
    let bg_piece_u64 = u64::from_ne_bytes([bg_piece_byte; 8]);
    let bg_block_u64 = u64::from_ne_bytes([bg_block_byte; 8]);
    let (b0, g0, r0) = (bg[0] as i8, bg[1] as i8, bg[2] as i8);
    let bg_pat_a = _mm_setr_epi8(
        b0, g0, r0, b0, g0, r0, b0, g0, r0, b0, g0, r0, b0, g0, r0, b0,
    );
    let bg_pat_b = _mm_setr_epi8(
        r0, b0, g0, r0, b0, g0, r0, b0, g0, r0, b0, g0, r0, b0, g0, r0,
    );
    // Each pair of overlapping 16-byte loads stays inside the 24-byte group.
    // Shuffle four packed BGR pixels into four little-endian 32-bit lanes per half.
    let lo = _mm_setr_epi8(0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11, -1);
    let hi = _mm_setr_epi8(4, 5, 6, -1, 7, 8, 9, -1, 10, 11, 12, -1, 13, 14, 15, -1);
    let mut x = 0;
    while x + 8 <= piece.len() {
        let p = row.as_ptr().add(3 * x);
        let raw_a = _mm_loadu_si128(p.cast());
        let raw_b = _mm_loadu_si128(p.add(8).cast());
        let eq = _mm_and_si128(
            _mm_cmpeq_epi8(raw_a, bg_pat_a),
            _mm_cmpeq_epi8(raw_b, bg_pat_b),
        );
        if _mm_movemask_epi8(eq) == 0xFFFF {
            std::ptr::write_unaligned(piece.as_mut_ptr().add(x).cast::<u64>(), bg_piece_u64);
            std::ptr::write_unaligned(block.as_mut_ptr().add(x).cast::<u64>(), bg_block_u64);
            x += 8;
            continue;
        }
        let a = _mm_shuffle_epi8(raw_a, lo);
        let b = _mm_shuffle_epi8(raw_b, hi);
        let packed = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(a), b);
        let blue = and(packed, byte);
        let green = and(_mm256_srli_epi32::<8>(packed), byte);
        let red = _mm256_srli_epi32::<16>(packed);
        let v = _mm256_max_epi32(blue, _mm256_max_epi32(green, red));
        let delta = sub(v, _mm256_min_epi32(blue, _mm256_min_epi32(green, red)));
        let scale = |a, idx, offset| {
            let div = _mm256_i32gather_epi32::<4>(table.as_ptr().add(offset), idx);
            _mm256_srai_epi32::<12>(add(_mm256_mullo_epi32(a, div), c2048))
        };
        let s = scale(delta, v, 0);
        let piece_sv = or(and(gt(s, t[9]), gt(t[10], v)), and(gt(s, c25), gt(c110, v)));
        let db = abs(sub(blue, bg0));
        let dg = abs(sub(green, bg1));
        let dr = abs(sub(red, bg2));
        let diff = add(db, add(dg, dr));
        let white_dist = _mm256_max_epi32(db, _mm256_max_epi32(dg, dr));
        let dark = gt(sub(bv, v), t[1]);
        let chroma = or(gt(sub(s, bs), t[4]), gt(sub(bs, s), t[5]));
        let white = and(and(gt(t[6], s), gt(v, t[7])), gt(white_dist, c11));
        let mut block_no_hue = or(dark, or(chroma, or(white, gt(diff, t[0]))));
        if has_bright {
            block_no_hue = or(block_no_hue, and(gt(sub(v, bv), t[8]), invert(gt(s, bs))));
        }
        let need_h = or(piece_sv, and(invert(block_no_hue), gt(s, t[3])));
        if _mm256_testz_si256(need_h, need_h) != 0 {
            std::ptr::write_unaligned(piece.as_mut_ptr().add(x).cast::<u64>(), 0u64);
            store_mask(block_no_hue, block.as_mut_ptr().add(x).cast());
            x += 8;
            continue;
        }
        let mut raw = add(sub(red, green), _mm256_slli_epi32::<2>(delta));
        raw = _mm256_blendv_epi8(
            raw,
            add(sub(blue, red), add(delta, delta)),
            _mm256_cmpeq_epi32(v, green),
        );
        raw = _mm256_blendv_epi8(raw, sub(green, blue), _mm256_cmpeq_epi32(v, red));
        let h = scale(raw, delta, 256);
        let h = add(h, and(gt(zero, h), c180));
        let piece_bits = and(piece_sv, invert(or(gt(t[11], h), gt(h, t[12]))));
        let dh = abs(sub(h, bh));
        let hue_diff = _mm256_min_epi32(dh, sub(c180, dh));
        let hue = and(gt(hue_diff, t[2]), gt(s, t[3]));
        let block_bits = or(block_no_hue, hue);
        store_mask(piece_bits, piece.as_mut_ptr().add(x).cast());
        store_mask(block_bits, block.as_mut_ptr().add(x).cast());
        x += 8;
    }
    scalar_row_uninit(
        &row[3 * x..],
        bg,
        base,
        table,
        &mut piece[x..],
        &mut block[x..],
    );
}
