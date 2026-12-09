//! AVX2 `satd` kernel: 16 `i16` lanes, see the module doc of `satd` for the bounds that make
//! them exact. The residual is packed from `i32` with `vpackssdw` (exact for `|r| <= 1023`).
//! Both sizes run the 2D transform as butterflies between registers: the columns first, then a
//! transpose in registers, then the rows; the last butterfly stage is not computed, since
//! `|a + b| + |a - b| = 2 * max( |a|, |b| )`.

use crate::simd::x86::{load128_i32, load256_i32};
use std::arch::x86_64::*;

type V = __m256i;

/// The `N` samples at `r[ at.. ]`, zeros past the end of `r` (`at = usize::MAX` is an empty
/// tile).
#[inline]
fn chunk<const N: usize>(r: &[i32], at: usize) -> [i32; N] {
    r.get(at..)
        .and_then(|s| s.first_chunk::<N>())
        .copied()
        .unwrap_or([0; N])
}

/// The offset of tile `k` of `nt` (`tw` per row of tiles, `n` x `n`) in a block of width `w`,
/// `usize::MAX` for a tile past the last one.
#[inline]
fn tile_at(k: usize, nt: usize, tw: usize, n: usize, w: usize) -> usize {
    if k < nt {
        (k / tw) * n * w + (k % tw) * n
    } else {
        usize::MAX
    }
}

/// `x[ i ] + x[ i + len ]` and `x[ i ] - x[ i + len ]` for every `i` with bit `len` clear.
#[inline]
#[target_feature(enable = "avx2")]
fn stage<const N: usize>(x: &mut [V; N], len: usize) {
    for i in 0..N {
        if i & len == 0 {
            let (a, b) = (x[i], x[i + len]);
            x[i] = _mm256_add_epi16(a, b);
            x[i + len] = _mm256_sub_epi16(a, b);
        }
    }
}

/// The sum over the `w` x `h` block `r` (`w` and `h` multiples of 8, at most 64, `r` at least
/// `w * h` long) of the absolute values of the 2D Walsh-Hadamard transform of each 8x8 tile.
/// Two tiles at a time, one per 128-bit half.
#[inline]
#[target_feature(enable = "avx2")]
fn tiles8(r: &[i32], w: usize, h: usize) -> u64 {
    let tw = w / 8;
    let nt = tw * (h / 8);
    if tw == 0 {
        return 0;
    }
    let ones = _mm256_set1_epi16(1);
    let mut acc = _mm256_setzero_si256();
    for k in (0..nt).step_by(2) {
        let (oa, ob) = (tile_at(k, nt, tw, 8, w), tile_at(k + 1, nt, tw, 8, w));
        let mut x = [_mm256_setzero_si256(); 8];
        for (i, v) in x.iter_mut().enumerate() {
            let a = load256_i32(&chunk::<8>(r, oa.saturating_add(i * w)));
            let b = load256_i32(&chunk::<8>(r, ob.saturating_add(i * w)));
            // `vpackssdw` interleaves the 128-bit halves (a0-3 b0-3 | a4-7 b4-7); the permute
            // of the 64-bit quarters (0, 2, 1, 3) restores a0-7 | b0-7.
            *v = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(a, b));
        }
        stage(&mut x, 1);
        stage(&mut x, 2);
        stage(&mut x, 4);
        // Transpose the 8x8 of `i16` in each half.
        let a0 = _mm256_unpacklo_epi16(x[0], x[1]);
        let a1 = _mm256_unpackhi_epi16(x[0], x[1]);
        let a2 = _mm256_unpacklo_epi16(x[2], x[3]);
        let a3 = _mm256_unpackhi_epi16(x[2], x[3]);
        let a4 = _mm256_unpacklo_epi16(x[4], x[5]);
        let a5 = _mm256_unpackhi_epi16(x[4], x[5]);
        let a6 = _mm256_unpacklo_epi16(x[6], x[7]);
        let a7 = _mm256_unpackhi_epi16(x[6], x[7]);
        let b0 = _mm256_unpacklo_epi32(a0, a2);
        let b1 = _mm256_unpackhi_epi32(a0, a2);
        let b2 = _mm256_unpacklo_epi32(a1, a3);
        let b3 = _mm256_unpackhi_epi32(a1, a3);
        let b4 = _mm256_unpacklo_epi32(a4, a6);
        let b5 = _mm256_unpackhi_epi32(a4, a6);
        let b6 = _mm256_unpacklo_epi32(a5, a7);
        let b7 = _mm256_unpackhi_epi32(a5, a7);
        let mut y = [
            _mm256_unpacklo_epi64(b0, b4),
            _mm256_unpackhi_epi64(b0, b4),
            _mm256_unpacklo_epi64(b1, b5),
            _mm256_unpackhi_epi64(b1, b5),
            _mm256_unpacklo_epi64(b2, b6),
            _mm256_unpackhi_epi64(b2, b6),
            _mm256_unpacklo_epi64(b3, b7),
            _mm256_unpackhi_epi64(b3, b7),
        ];
        stage(&mut y, 1);
        stage(&mut y, 2);
        // The last stage as `2 * max( |a|, |b| )`; after 5 stages `|v| <= 32736`, so `abs` and
        // the `vpmaddwd` pair sums (at most 65472) are exact.
        for i in 0..4 {
            let m = _mm256_max_epi16(_mm256_abs_epi16(y[i]), _mm256_abs_epi16(y[i + 4]));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(m, ones));
        }
    }
    // The lanes of `acc` add up to at most `64 * 64 / 2 * 32736` (one `max` per two outputs),
    // below 2^27 and non-negative.
    2 * hsum(acc)
}

/// The sum over the `w` x `h` block `r` (`w` and `h` multiples of 4, at most 64, `r` at least
/// `w * h` long) of the absolute values of the 2D Walsh-Hadamard transform of each 4x4 tile,
/// doubled like the oracle. Four tiles at a time.
#[inline]
#[target_feature(enable = "avx2")]
fn tiles4(r: &[i32], w: usize, h: usize) -> u64 {
    let tw = w / 4;
    let nt = tw * (h / 4);
    if tw == 0 {
        return 0;
    }
    let ones = _mm256_set1_epi16(1);
    let mut acc = _mm256_setzero_si256();
    for k in (0..nt).step_by(4) {
        let o = [
            tile_at(k, nt, tw, 4, w),
            tile_at(k + 1, nt, tw, 4, w),
            tile_at(k + 2, nt, tw, 4, w),
            tile_at(k + 3, nt, tw, 4, w),
        ];
        let mut x = [_mm256_setzero_si256(); 4];
        for (i, v) in x.iter_mut().enumerate() {
            let row = |t: usize| load128_i32(&chunk::<4>(r, o[t].saturating_add(i * w)));
            let a = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(row(0)), row(1));
            let b = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(row(2)), row(3));
            // Per 128-bit half: 4 samples of one tile, then 4 of another. The order of the
            // tiles (0 2 | 1 3) does not matter, they are independent.
            *v = _mm256_packs_epi32(a, b);
        }
        stage(&mut x, 1);
        stage(&mut x, 2);
        // Transpose the 4x4 of `i16` of each tile: `u0` has columns 0 and 1 of the tiles in
        // the low quarters of the halves, `u1` columns 2 and 3; `u2`, `u3` the same for the
        // tiles in the high quarters.
        let t0 = _mm256_unpacklo_epi16(x[0], x[1]);
        let t1 = _mm256_unpackhi_epi16(x[0], x[1]);
        let t2 = _mm256_unpacklo_epi16(x[2], x[3]);
        let t3 = _mm256_unpackhi_epi16(x[2], x[3]);
        let u = [
            mix(_mm256_unpacklo_epi32(t0, t2)),
            mix(_mm256_unpackhi_epi32(t0, t2)),
            mix(_mm256_unpacklo_epi32(t1, t3)),
            mix(_mm256_unpackhi_epi32(t1, t3)),
        ];
        // The last stage between columns (0, 2) and (1, 3) as `2 * max( |a|, |b| )`; the
        // values stay within `1023 * 16`, so the `i16` lanes are exact.
        for p in [0, 2] {
            let m = _mm256_max_epi16(_mm256_abs_epi16(u[p]), _mm256_abs_epi16(u[p + 1]));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(m, ones));
        }
    }
    // Twice the 2 of the last stage; the lanes of `acc` are non-negative and far below 2^31.
    4 * hsum(acc)
}

/// The butterfly of the two 64-bit halves of each 128-bit half of `x`: `( c0 + c1 | c1 - c0 )`,
/// the sign of the second does not matter to the sum of absolute values.
#[inline]
#[target_feature(enable = "avx2")]
fn mix(x: V) -> V {
    let s = _mm256_shuffle_epi32::<0x4E>(x);
    _mm256_blend_epi32::<0xCC>(_mm256_add_epi16(x, s), _mm256_sub_epi16(x, s))
}

/// The sum of the (non-negative) `i32` lanes of `v`.
#[inline]
#[target_feature(enable = "avx2")]
fn hsum(v: V) -> u64 {
    let mut a = [0i32; 8];
    crate::simd::x86::store256_i32(&mut a, v);
    a.iter().map(|&x| u64::from(x.unsigned_abs())).sum()
}

/// `rdo::satd` of `r` (`w` x `h`) for `|r| <= 1023`. The dispatch has checked: `w` and `h` at
/// most 64, multiples of 8 when both are at least 8 (else multiples of 4, at least 4),
/// `r.len() >= w * h`.
#[target_feature(enable = "avx2")]
pub(super) fn satd(r: &[i32], w: usize, h: usize) -> u64 {
    if w.min(h) >= 8 {
        tiles8(r, w, h)
    } else {
        tiles4(r, w, h)
    }
}
