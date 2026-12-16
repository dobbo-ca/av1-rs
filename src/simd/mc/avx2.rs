//! AVX2 `mc` kernel: strips of 8 columns, one `i32` lane per column. Each pass multiplies
//! pairs of 16-bit samples by pairs of taps with `vpmaddwd`; the horizontal pass narrows its
//! rows to `i16` with `vpackssdw` (exact, see the module doc of `mc`), the vertical pass keeps
//! the last 8 of them in registers.

use super::Block;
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

/// The vertical pass of one output row of 8 columns from the 8 intermediate rows `v`:
/// `Round2( sum, round1 )` of each column's 8 taps `f`, with `round` the `2^round1 / 2` to add
/// and `shift` `round1`.
#[inline]
#[target_feature(enable = "avx2")]
fn vrow(v: &[__m128i; 8], f: &[__m256i; 4], round: __m256i, shift: __m128i) -> __m256i {
    let mut acc = round;
    for (k, fk) in f.iter().enumerate() {
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(zip(v[2 * k], v[2 * k + 1]), *fk));
    }
    _mm256_sra_epi32(acc, shift)
}

/// `mc::block_inter_prediction` of the block `b` into `pred` (row stride `b.w`; at least
/// `b.w * b.h` long, which `super::block` checked).
#[target_feature(enable = "avx2")]
pub(super) fn prep(b: &Block, pred: &mut [i32]) {
    let [fx, fy] = &b.taps;
    let (hx, hy) = (pairs(fx), pairs(fy));
    let round = _mm256_set1_epi32((1 << b.round1) >> 1);
    let shift = _mm_cvtsi32_si128(b.round1 as i32);
    for c in (0..b.w).step_by(8) {
        // `v[ 1.. ]`: the intermediate rows 0 to 6; each output row shifts in the next one.
        let mut v = [_mm_setzero_si128(); 8];
        for (i, r) in v.iter_mut().enumerate().skip(1) {
            *r = hrow(b.src, (i - 1) * b.stride + c, &hx);
        }
        for row in 0..b.h {
            let last = hrow(b.src, (row + 7) * b.stride + c, &hx);
            v = [v[1], v[2], v[3], v[4], v[5], v[6], v[7], last];
            let out = vrow(&v, &hy, round, shift);
            let at = row * b.w + c;
            if b.w >= 8 {
                if let Some(d) = pred.get_mut(at..).and_then(|s| s.first_chunk_mut()) {
                    store256_i32(d, out);
                }
            } else if let Some(d) = pred.get_mut(at..).and_then(|s| s.first_chunk_mut()) {
                store128_i32(d, _mm256_castsi256_si128(out));
            }
        }
    }
}
