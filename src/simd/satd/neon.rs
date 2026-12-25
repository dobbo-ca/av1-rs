//! NEON `satd` kernel: 8 `i16` lanes, see the module doc of `satd` for the bounds that make
//! them exact. The residual is narrowed from `i32` with `vmovn_s32` (exact for `|r| <= 1023`).
//! Both sizes run the 2D transform as butterflies between registers: the columns first, then a
//! transpose in registers (`trn1`/`trn2` on 16-, 32- and 64-bit lanes), then the rows; the last
//! butterfly stage is not computed, since `|a + b| + |a - b| = 2 * max( |a|, |b| )`.

use super::{Diff, chunk, offset, tile_at};
use crate::simd::arm::{load_i32x4, load_u16x8};
use std::arch::aarch64::*;

type V = int16x8_t;

/// The 4 residuals at `r[ at.. ]` as `i16`, zeros past the end of `r`.
#[inline]
#[target_feature(enable = "neon")]
fn narrow(r: &[i32], at: usize) -> int16x4_t {
    vmovn_s32(load_i32x4(&chunk(r, at)))
}

/// `x[ i ] + x[ i + len ]` and `x[ i ] - x[ i + len ]` for every `i` with bit `len` clear.
#[inline]
#[target_feature(enable = "neon")]
fn stage<const N: usize>(x: &mut [V; N], len: usize) {
    for i in 0..N {
        if i & len == 0 {
            let (a, b) = (x[i], x[i + len]);
            x[i] = vaddq_s16(a, b);
            x[i + len] = vsubq_s16(a, b);
        }
    }
}

/// `trn1` and `trn2` of `a` and `b` in `i16` lanes.
#[inline]
#[target_feature(enable = "neon")]
fn trn16(a: V, b: V) -> (V, V) {
    (vtrn1q_s16(a, b), vtrn2q_s16(a, b))
}

/// `trn1` and `trn2` of `a` and `b` in `i32` lanes (pairs of `i16`).
#[inline]
#[target_feature(enable = "neon")]
fn trn32(a: V, b: V) -> (V, V) {
    let (a, b) = (vreinterpretq_s32_s16(a), vreinterpretq_s32_s16(b));
    (
        vreinterpretq_s16_s32(vtrn1q_s32(a, b)),
        vreinterpretq_s16_s32(vtrn2q_s32(a, b)),
    )
}

/// `trn1` and `trn2` of `a` and `b` in `i64` lanes (quads of `i16`).
#[inline]
#[target_feature(enable = "neon")]
fn trn64(a: V, b: V) -> (V, V) {
    let (a, b) = (vreinterpretq_s64_s16(a), vreinterpretq_s64_s16(b));
    (
        vreinterpretq_s16_s64(vtrn1q_s64(a, b)),
        vreinterpretq_s16_s64(vtrn2q_s64(a, b)),
    )
}

/// The sum over a `w` x `h` block (`w` and `h` multiples of 8, at most 64) of the absolute
/// values of the 2D Walsh-Hadamard transform of each 8x8 tile; `row` gives the 8 residuals
/// from `( x, y )`. One tile at a time, a row per register.
#[inline]
#[target_feature(enable = "neon")]
fn tiles8(w: usize, h: usize, row: impl Fn((usize, usize)) -> V) -> u64 {
    let mut acc = vdupq_n_s32(0);
    for ty in (0..h).step_by(8) {
        for tx in (0..w).step_by(8) {
            let mut x = [vdupq_n_s16(0); 8];
            for (i, v) in x.iter_mut().enumerate() {
                *v = row((tx, ty + i));
            }
            stage(&mut x, 1);
            stage(&mut x, 2);
            stage(&mut x, 4);
            // Transpose the 8x8 of `i16`: `c[ j ]` is column `j` of the tile, rows in order.
            let (t0, t1) = trn16(x[0], x[1]);
            let (t2, t3) = trn16(x[2], x[3]);
            let (t4, t5) = trn16(x[4], x[5]);
            let (t6, t7) = trn16(x[6], x[7]);
            let (u0, u2) = trn32(t0, t2);
            let (u1, u3) = trn32(t1, t3);
            let (u4, u6) = trn32(t4, t6);
            let (u5, u7) = trn32(t5, t7);
            let (c0, c4) = trn64(u0, u4);
            let (c1, c5) = trn64(u1, u5);
            let (c2, c6) = trn64(u2, u6);
            let (c3, c7) = trn64(u3, u7);
            let mut y = [c0, c1, c2, c3, c4, c5, c6, c7];
            stage(&mut y, 1);
            stage(&mut y, 2);
            // The last stage as `2 * max( |a|, |b| )`; after 5 stages `|v| <= 32736`, so `abs`
            // is exact, and `vpadalq_s16` adds the pairs into `i32` lanes.
            for i in 0..4 {
                let m = vmaxq_s16(vabsq_s16(y[i]), vabsq_s16(y[i + 4]));
                acc = vpadalq_s16(acc, m);
            }
        }
    }
    // The lanes of `acc` add up to at most `64 * 64 / 2 * 32736` (one `max` per two outputs),
    // below 2^27 and non-negative, so the `i32` sum of the lanes does not wrap.
    2 * u64::from(vaddvq_s32(acc).unsigned_abs())
}

/// The sum over a `w` x `h` block (`w` and `h` multiples of 4, at most 64) of the absolute
/// values of the 2D Walsh-Hadamard transform of each 4x4 tile, doubled like the oracle; `row`
/// gives the 4 residuals from `( x, y )`, zeros for a row past the block. Two tiles at a time,
/// one per 64-bit half.
#[inline]
#[target_feature(enable = "neon")]
fn tiles4(w: usize, h: usize, row: impl Fn((usize, usize)) -> int16x4_t) -> u64 {
    let tw = w / 4;
    let nt = tw * (h / 4);
    if tw == 0 {
        return 0;
    }
    let mut acc = vdupq_n_s32(0);
    for k in (0..nt).step_by(2) {
        let (a, b) = (tile_at(k, nt, tw, 4), tile_at(k + 1, nt, tw, 4));
        let mut x = [vdupq_n_s16(0); 4];
        for (i, v) in x.iter_mut().enumerate() {
            let at = |(x, y): (usize, usize)| row((x, y.saturating_add(i)));
            *v = vcombine_s16(at(a), at(b));
        }
        stage(&mut x, 1);
        stage(&mut x, 2);
        // Transpose the 4x4 of `i16` in each half: `c[ j ]` is column `j` of both tiles.
        let (t0, t1) = trn16(x[0], x[1]);
        let (t2, t3) = trn16(x[2], x[3]);
        let (c0, c2) = trn32(t0, t2);
        let (c1, c3) = trn32(t1, t3);
        // The rows: one stage, then the last between columns (0, 2) and (1, 3) as
        // `2 * max( |a|, |b| )`; the values stay within `1023 * 16`, so the lanes are exact.
        let (y0, y1) = (vaddq_s16(c0, c1), vsubq_s16(c0, c1));
        let (y2, y3) = (vaddq_s16(c2, c3), vsubq_s16(c2, c3));
        acc = vpadalq_s16(acc, vmaxq_s16(vabsq_s16(y0), vabsq_s16(y2)));
        acc = vpadalq_s16(acc, vmaxq_s16(vabsq_s16(y1), vabsq_s16(y3)));
    }
    // Twice the 2 of the last stage; the lanes of `acc` are non-negative and far below 2^31.
    4 * u64::from(vaddvq_s32(acc).unsigned_abs())
}

/// `rdo::satd` of `r` (`w` x `h`) for `|r| <= 1023`. The dispatch has checked: `w` and `h` at
/// most 64, multiples of 8 when both are at least 8 (else multiples of 4, at least 4),
/// `r.len() >= w * h`.
#[target_feature(enable = "neon")]
pub(super) fn satd(r: &[i32], w: usize, h: usize) -> u64 {
    if w.min(h) >= 8 {
        tiles8(w, h, |at| {
            let at = offset(at, w);
            vcombine_s16(narrow(r, at), narrow(r, at.saturating_add(4)))
        })
    } else {
        tiles4(w, h, |at| narrow(r, offset(at, w)))
    }
}

/// `rdo::satd` of the difference `d` of `d.w` x `h`, a shape the dispatch has checked as for
/// [`satd`].
#[target_feature(enable = "neon")]
pub(super) fn satd_pred(d: Diff, h: usize) -> u64 {
    if d.w.min(h) >= 8 {
        tiles8(d.w, h, |at| vreinterpretq_s16_u16(load_u16x8(&d.row(at))))
    } else {
        tiles4(d.w, h, |at| {
            let mut r = [0; 8];
            r[..4].copy_from_slice(&d.row::<4>(at));
            vget_low_s16(vreinterpretq_s16_u16(load_u16x8(&r)))
        })
    }
}
