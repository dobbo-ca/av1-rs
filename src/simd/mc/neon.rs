//! NEON `mc` kernel: strips of 8 columns, in two `i32` vectors of 4 lanes. Each pass multiplies
//! 16-bit samples by one tap at a time into `i32` (`vmlal_n_s16`); the horizontal pass narrows
//! its rows to `i16` (exact, see the module doc of `mc`), the vertical pass keeps the last 8 of
//! them in registers. The pass of a whole-sample position is not run.

use super::{Block, WHOLE};
use crate::simd::arm::{load_u16x8, store_i32x4};
use std::arch::aarch64::*;

/// The 8 samples of `src` from `at`, zeros past its end (`super::block` checked that the
/// kernel reads none).
#[inline]
#[target_feature(enable = "neon")]
fn load8(src: &[u16], at: usize) -> int16x8_t {
    let s = src.get(at..).and_then(|s| s.first_chunk());
    vreinterpretq_s16_u16(load_u16x8(s.unwrap_or(&[0; 8])))
}

/// The horizontal pass of the 8 columns from `at` of one row of `src`: `Round2( sum, 3 )` of
/// each column's 8 taps `f`, narrowed to `i16`.
#[inline]
#[target_feature(enable = "neon")]
fn hrow(src: &[u16], at: usize, f: &[i16; 8]) -> int16x8_t {
    let (mut lo, mut hi) = (vdupq_n_s32(0), vdupq_n_s32(0));
    for (t, &ft) in f.iter().enumerate() {
        let a = load8(src, at + t);
        lo = vmlal_n_s16(lo, vget_low_s16(a), ft);
        hi = vmlal_high_n_s16(hi, a, ft);
    }
    vcombine_s16(
        vmovn_s32(vrshrq_n_s32::<3>(lo)),
        vmovn_s32(vrshrq_n_s32::<3>(hi)),
    )
}

/// The vertical pass of one output row of 8 columns from the 8 intermediate rows `v`:
/// `Round2( sum, round1 )` of each column's 8 taps `f`, with `shift` `-round1` in every lane.
#[inline]
#[target_feature(enable = "neon")]
fn vrow(v: &[int16x8_t; 8], f: &[i16; 8], shift: int32x4_t) -> [int32x4_t; 2] {
    let (mut lo, mut hi) = (vdupq_n_s32(0), vdupq_n_s32(0));
    for (&r, &ft) in v.iter().zip(f) {
        lo = vmlal_n_s16(lo, vget_low_s16(r), ft);
        hi = vmlal_high_n_s16(hi, r, ft);
    }
    [vrshlq_s32(lo, shift), vrshlq_s32(hi, shift)]
}

/// Writes the 8 columns from `c` of row `row` of `pred`; a 4-wide block keeps the first half.
#[inline]
#[target_feature(enable = "neon")]
fn store(pred: &mut [i32], b: &Block, row: usize, c: usize, out: [int32x4_t; 2]) {
    let n = if b.w >= 8 { 2 } else { 1 };
    for (k, &o) in out.iter().enumerate().take(n) {
        let at = row * b.w + c + 4 * k;
        if let Some(d) = pred.get_mut(at..).and_then(|s| s.first_chunk_mut()) {
            store_i32x4(d, o);
        }
    }
}

/// Both passes, or with `WX` (a whole horizontal position) the vertical one alone, on the
/// samples: the horizontal pass would give them times 16, so it rounds by 4 bits less.
#[inline]
#[target_feature(enable = "neon")]
fn columns<const WX: bool>(b: &Block, pred: &mut [i32]) {
    let [fx, fy] = &b.taps;
    // Negative (a left shift) for an unrounded prediction from the samples.
    let bits = b.round1 as i32 - if WX { 4 } else { 0 };
    let shift = vdupq_n_s32(-bits);
    for c in (0..b.w).step_by(8) {
        // Row `i` of the intermediate array, or of the samples under it.
        let line = |i: usize| {
            let at = i * b.stride + c;
            if WX {
                load8(b.src, at + 3)
            } else {
                hrow(b.src, at, fx)
            }
        };
        // `v[ 1.. ]`: the rows 0 to 6; each output row shifts in the next one.
        let mut v = [vdupq_n_s16(0); 8];
        for (i, r) in v.iter_mut().enumerate().skip(1) {
            *r = line(i - 1);
        }
        for row in 0..b.h {
            let last = line(row + 7);
            v = [v[1], v[2], v[3], v[4], v[5], v[6], v[7], last];
            store(pred, b, row, c, vrow(&v, fy, shift));
        }
    }
}

/// No vertical pass (a whole vertical position): row `row + 3` of the horizontal pass, rounded
/// by 7 bits less than the vertical pass (up, for an unrounded prediction), or with `WX` (a
/// copy) the sample shifted up by `11 - round1`.
#[inline]
#[target_feature(enable = "neon")]
fn rows<const WX: bool>(b: &Block, pred: &mut [i32]) {
    let [fx, _] = &b.taps;
    // `vrshlq_s32`: left for a positive count, else the rounding shift right.
    let shift = vdupq_n_s32(if WX { 11 } else { 7 } - b.round1 as i32);
    for c in (0..b.w).step_by(8) {
        for row in 0..b.h {
            let at = (row + 3) * b.stride + c;
            let v = if WX {
                load8(b.src, at + 3)
            } else {
                hrow(b.src, at, fx)
            };
            let out = [
                vrshlq_s32(vmovl_s16(vget_low_s16(v)), shift),
                vrshlq_s32(vmovl_high_s16(v), shift),
            ];
            store(pred, b, row, c, out);
        }
    }
}

/// `mc::block_inter_prediction` of the block `b` into `pred` (row stride `b.w`; at least
/// `b.w * b.h` long, which `super::block` checked).
#[target_feature(enable = "neon")]
pub(super) fn prep(b: &Block, pred: &mut [i32]) {
    let [fx, fy] = &b.taps;
    match (*fx == WHOLE, *fy == WHOLE) {
        (false, false) => columns::<false>(b, pred),
        (true, false) => columns::<true>(b, pred),
        (false, true) => rows::<false>(b, pred),
        (true, true) => rows::<true>(b, pred),
    }
}
