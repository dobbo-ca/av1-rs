//! NEON `mc` kernel: strips of 8 columns, in two `i32` vectors of 4 lanes. Each pass multiplies
//! 16-bit samples by one tap at a time into `i32` (`vmlal_n_s16`); the horizontal pass narrows
//! its rows to `i16` (exact, see the module doc of `mc`), the vertical pass keeps the last 8 of
//! them in registers.

use super::Block;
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

/// `mc::block_inter_prediction` of the block `b` into `pred` (row stride `b.w`; at least
/// `b.w * b.h` long, which `super::block` checked).
#[target_feature(enable = "neon")]
pub(super) fn prep(b: &Block, pred: &mut [i32]) {
    let [fx, fy] = &b.taps;
    let shift = vdupq_n_s32(-(b.round1 as i32));
    for c in (0..b.w).step_by(8) {
        // `v[ 1.. ]`: the intermediate rows 0 to 6; each output row shifts in the next one.
        let mut v = [vdupq_n_s16(0); 8];
        for (i, r) in v.iter_mut().enumerate().skip(1) {
            *r = hrow(b.src, (i - 1) * b.stride + c, fx);
        }
        for row in 0..b.h {
            let last = hrow(b.src, (row + 7) * b.stride + c, fx);
            v = [v[1], v[2], v[3], v[4], v[5], v[6], v[7], last];
            let out = vrow(&v, fy, shift);
            // A 4-wide block keeps the first half.
            let n = if b.w >= 8 { 2 } else { 1 };
            for (k, &o) in out.iter().enumerate().take(n) {
                let at = row * b.w + c + 4 * k;
                if let Some(d) = pred.get_mut(at..).and_then(|s| s.first_chunk_mut()) {
                    store_i32x4(d, o);
                }
            }
        }
    }
}
