//! AVX2 `mc` kernel: strips of 8 columns, one `i32` lane per column. Each pass multiplies
//! pairs of 16-bit samples by pairs of taps with `vpmaddwd`; the horizontal pass narrows its
//! rows to `i16` with `vpackssdw` (exact, see the module doc of `mc`), the vertical pass keeps
//! the last 8 of them in registers. The pass of a whole-sample position is not run.

use super::{Block, WHOLE};
use crate::simd::x86::{load128_u16, store128_i32, store256_i32};
use std::arch::x86_64::*;

/// The taps `a` (low half) and `b` (high half) in every 32-bit lane: the multiplier of a pair
/// of taps for `vpmaddwd`.
#[inline]
#[target_feature(enable = "avx2")]
fn pair(a: i16, b: i16) -> __m256i {
    _mm256_set1_epi32((i32::from(b) << 16) | i32::from(a as u16))
}

/// The 4 tap pairs of the filter row `f`.
#[inline]
#[target_feature(enable = "avx2")]
fn pairs(f: &[i16; 8]) -> [__m256i; 4] {
    [
        pair(f[0], f[1]),
        pair(f[2], f[3]),
        pair(f[4], f[5]),
        pair(f[6], f[7]),
    ]
}

/// The 8 samples of `src` from `at`, zeros past its end (`super::block` checked that the
/// kernel reads none).
#[inline]
#[target_feature(enable = "avx2")]
fn load8(src: &[u16], at: usize) -> __m128i {
    let s = src.get(at..).and_then(|s| s.first_chunk());
    load128_u16(s.unwrap_or(&[0; 8]))
}

/// `pair` lanes of `a` and `b`: lane `i` holds `a[ i ]` (low half) and `b[ i ]`.
#[inline]
#[target_feature(enable = "avx2")]
fn zip(a: __m128i, b: __m128i) -> __m256i {
    _mm256_set_m128i(_mm_unpackhi_epi16(a, b), _mm_unpacklo_epi16(a, b))
}

/// The horizontal pass of the 8 columns from `at` of one row of `src`: `Round2( sum, 3 )` of
/// each column's 8 taps `f`, narrowed to `i16`.
#[inline]
#[target_feature(enable = "avx2")]
fn hrow(src: &[u16], at: usize, f: &[__m256i; 4]) -> __m128i {
    let mut acc = _mm256_set1_epi32(4);
    for (k, fk) in f.iter().enumerate() {
        // Lane `i`: the samples `at + i + 2k` and `at + i + 2k + 1`, for the taps 2k and 2k + 1.
        let v = zip(load8(src, at + 2 * k), load8(src, at + 2 * k + 1));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(v, *fk));
    }
    let s = _mm256_srai_epi32::<3>(acc);
    _mm_packs_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256::<1>(s))
}

/// `Round2( v, bits )` for positive `bits`, else `v` shifted up by `-bits`, in every lane.
#[inline]
#[target_feature(enable = "avx2")]
fn scale(v: __m256i, bits: i32) -> __m256i {
    let (up, down) = ((-bits).max(0), bits.max(0));
    let v = _mm256_sll_epi32(v, _mm_cvtsi32_si128(up));
    let v = _mm256_add_epi32(v, _mm256_set1_epi32((1 << down) >> 1));
    _mm256_sra_epi32(v, _mm_cvtsi32_si128(down))
}

/// The vertical pass of one output row of 8 columns from the 8 intermediate rows `v`:
/// [`scale`] by `bits` of each column's 8 taps `f`.
#[inline]
#[target_feature(enable = "avx2")]
fn vrow(v: &[__m128i; 8], f: &[__m256i; 4], bits: i32) -> __m256i {
    let mut acc = _mm256_setzero_si256();
    for (k, fk) in f.iter().enumerate() {
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(zip(v[2 * k], v[2 * k + 1]), *fk));
    }
    scale(acc, bits)
}

/// Writes the 8 columns from `c` of row `row` of `pred`; a 4-wide block keeps the first half.
#[inline]
#[target_feature(enable = "avx2")]
fn store(pred: &mut [i32], b: &Block, row: usize, c: usize, out: __m256i) {
    let at = row * b.w + c;
    if b.w >= 8 {
        if let Some(d) = pred.get_mut(at..).and_then(|s| s.first_chunk_mut()) {
            store256_i32(d, out);
        }
    } else if let Some(d) = pred.get_mut(at..).and_then(|s| s.first_chunk_mut()) {
        store128_i32(d, _mm256_castsi256_si128(out));
    }
}

/// Both passes, or with `WX` (a whole horizontal position) the vertical one alone, on the
/// samples: the horizontal pass would give them times 16, so it rounds by 4 bits less.
#[inline]
#[target_feature(enable = "avx2")]
fn columns<const WX: bool>(b: &Block, pred: &mut [i32]) {
    let [fx, fy] = &b.taps;
    let (hx, hy) = (pairs(fx), pairs(fy));
    // Negative (a left shift) for an unrounded prediction from the samples.
    let bits = b.round1 as i32 - if WX { 4 } else { 0 };
    for c in (0..b.w).step_by(8) {
        // Row `i` of the intermediate array, or of the samples under it.
        let line = |i: usize| {
            let at = i * b.stride + c;
            if WX {
                load8(b.src, at + 3)
            } else {
                hrow(b.src, at, &hx)
            }
        };
        // `v[ 1.. ]`: the rows 0 to 6; each output row shifts in the next one.
        let mut v = [_mm_setzero_si128(); 8];
        for (i, r) in v.iter_mut().enumerate().skip(1) {
            *r = line(i - 1);
        }
        for row in 0..b.h {
            let last = line(row + 7);
            v = [v[1], v[2], v[3], v[4], v[5], v[6], v[7], last];
            store(pred, b, row, c, vrow(&v, &hy, bits));
        }
    }
}

/// No vertical pass (a whole vertical position): row `row + 3` of the horizontal pass, rounded
/// by 7 bits less than the vertical pass (up, for an unrounded prediction), or with `WX` (a
/// copy) the sample shifted up by `11 - round1`.
#[inline]
#[target_feature(enable = "avx2")]
fn rows<const WX: bool>(b: &Block, pred: &mut [i32]) {
    let [fx, _] = &b.taps;
    let hx = pairs(fx);
    let bits = b.round1 as i32 - if WX { 11 } else { 7 };
    for c in (0..b.w).step_by(8) {
        for row in 0..b.h {
            let at = (row + 3) * b.stride + c;
            let v = if WX {
                load8(b.src, at + 3)
            } else {
                hrow(b.src, at, &hx)
            };
            store(pred, b, row, c, scale(_mm256_cvtepi16_epi32(v), bits));
        }
    }
}

/// `mc::block_inter_prediction` of the block `b` into `pred` (row stride `b.w`; at least
/// `b.w * b.h` long, which `super::block` checked).
#[target_feature(enable = "avx2")]
pub(super) fn prep(b: &Block, pred: &mut [i32]) {
    let [fx, fy] = &b.taps;
    match (*fx == WHOLE, *fy == WHOLE) {
        (false, false) => columns::<false>(b, pred),
        (true, false) => columns::<true>(b, pred),
        (false, true) => rows::<false>(b, pred),
        (true, true) => rows::<true>(b, pred),
    }
}
