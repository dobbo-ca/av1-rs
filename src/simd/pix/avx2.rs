//! AVX2 `pix` kernels: 16 `u16` samples per step (8 for the next, then the scalar code for the
//! last 7), see the module doc of `pix` for why they are exact.

use crate::simd::x86::{load128_u16, load256_u16, store256_i32};
use std::arch::x86_64::*;

/// `|a - b|` per `u16` lane.
#[inline]
#[target_feature(enable = "avx2")]
fn abd(a: __m256i, b: __m256i) -> __m256i {
    _mm256_sub_epi16(_mm256_max_epu16(a, b), _mm256_min_epu16(a, b))
}

/// `|a - b|` per `u16` lane, 8 lanes.
#[inline]
#[target_feature(enable = "avx2")]
fn abd128(a: __m128i, b: __m128i) -> __m128i {
    _mm_sub_epi16(_mm_max_epu16(a, b), _mm_min_epu16(a, b))
}

/// The squares of the 8 `u32` lanes of `x` (each below `2^16`) added into the 4 `u64` lanes:
/// `vpmuludq` multiplies the even lanes, the odd ones are shifted down first.
#[inline]
#[target_feature(enable = "avx2")]
fn square_into(acc: __m256i, x: __m256i) -> __m256i {
    let odd = _mm256_srli_epi64::<32>(x);
    let acc = _mm256_add_epi64(acc, _mm256_mul_epu32(x, x));
    _mm256_add_epi64(acc, _mm256_mul_epu32(odd, odd))
}

/// The sum of the absolute differences of `a` and `b`, which the dispatch checked to be of the
/// same length, at most `MAX_SAD`.
#[target_feature(enable = "avx2")]
pub(super) fn sad(a: &[u16], b: &[u16]) -> u32 {
    let zero = _mm256_setzero_si256();
    let mut acc = zero;
    let ((a16, a8), (b16, b8)) = (a.as_chunks::<16>(), b.as_chunks::<16>());
    for (x, y) in a16.iter().zip(b16) {
        let d = abd(load256_u16(x), load256_u16(y));
        let (lo, hi) = (
            _mm256_unpacklo_epi16(d, zero),
            _mm256_unpackhi_epi16(d, zero),
        );
        acc = _mm256_add_epi32(acc, _mm256_add_epi32(lo, hi));
    }
    let ((a8, a1), (b8, b1)) = (a8.as_chunks::<8>(), b8.as_chunks::<8>());
    for (x, y) in a8.iter().zip(b8) {
        let d = abd128(load128_u16(x), load128_u16(y));
        acc = _mm256_add_epi32(acc, _mm256_cvtepu16_epi32(d));
    }
    let mut lanes = [0i32; 8];
    store256_i32(&mut lanes, acc);
    // At most `4096 * 65535 < 2^32` in all, so neither the lanes nor their sum wrap.
    let rest: u32 = a1
        .iter()
        .zip(b1)
        .map(|(&x, &y)| u32::from(x.abs_diff(y)))
        .sum();
    lanes.iter().map(|&l| l as u32).sum::<u32>() + rest
}

/// The sum of the squared differences of `a` and `b` (the same length).
#[target_feature(enable = "avx2")]
pub(super) fn sse(a: &[u16], b: &[u16]) -> u64 {
    let zero = _mm256_setzero_si256();
    let mut acc = zero;
    let ((a16, a8), (b16, b8)) = (a.as_chunks::<16>(), b.as_chunks::<16>());
    for (x, y) in a16.iter().zip(b16) {
        let d = abd(load256_u16(x), load256_u16(y));
        acc = square_into(acc, _mm256_unpacklo_epi16(d, zero));
        acc = square_into(acc, _mm256_unpackhi_epi16(d, zero));
    }
    let ((a8, a1), (b8, b1)) = (a8.as_chunks::<8>(), b8.as_chunks::<8>());
    for (x, y) in a8.iter().zip(b8) {
        let d = abd128(load128_u16(x), load128_u16(y));
        acc = square_into(acc, _mm256_cvtepu16_epi32(d));
    }
    let s = _mm_add_epi64(
        _mm256_castsi256_si128(acc),
        _mm256_extracti128_si256::<1>(acc),
    );
    let body = (_mm_cvtsi128_si64(s) as u64) + (_mm_extract_epi64::<1>(s) as u64);
    let rest: u64 = a1
        .iter()
        .zip(b1)
        .map(|(&x, &y)| u64::from(x.abs_diff(y)).pow(2))
        .sum();
    body + rest
}

/// `out[ i ] = a[ i ] - b[ i ]` for slices of the same length.
#[target_feature(enable = "avx2")]
pub(super) fn sub(out: &mut [i32], a: &[u16], b: &[u16]) {
    let ((o8, o1), (a8, a1), (b8, b1)) = (
        out.as_chunks_mut::<8>(),
        a.as_chunks::<8>(),
        b.as_chunks::<8>(),
    );
    for ((o, x), y) in o8.iter_mut().zip(a8).zip(b8) {
        let x = _mm256_cvtepu16_epi32(load128_u16(x));
        let y = _mm256_cvtepu16_epi32(load128_u16(y));
        store256_i32(o, _mm256_sub_epi32(x, y));
    }
    for ((o, &x), &y) in o1.iter_mut().zip(a1).zip(b1) {
        *o = i32::from(x) - i32::from(y);
    }
}
