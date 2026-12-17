//! NEON `pix` kernels: 8 `u16` samples per step (4 for `sub`, then the scalar code for the
//! rest), see the module doc of `pix` for why they are exact.

use crate::simd::arm::{load_u16x4, load_u16x8, store_i32x4};
use std::arch::aarch64::*;

/// The sum of the absolute differences of `a` and `b`, which the dispatch checked to be of the
/// same length, at most `MAX_SAD`.
#[target_feature(enable = "neon")]
pub(super) fn sad(a: &[u16], b: &[u16]) -> u32 {
    let mut acc = vdupq_n_u32(0);
    let ((a8, a1), (b8, b1)) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    for (x, y) in a8.iter().zip(b8) {
        let d = vabdq_u16(load_u16x8(x), load_u16x8(y));
        // `vpadalq_u16` adds the pairs of `u16` into the `u32` lanes.
        acc = vpadalq_u16(acc, d);
    }
    let rest: u32 = a1
        .iter()
        .zip(b1)
        .map(|(&x, &y)| u32::from(x.abs_diff(y)))
        .sum();
    // At most `4096 * 65535 < 2^32` in all, so neither the lanes nor their sum wrap.
    vaddvq_u32(acc) + rest
}

/// The sum of the squared differences of `a` and `b` (the same length).
#[target_feature(enable = "neon")]
pub(super) fn sse(a: &[u16], b: &[u16]) -> u64 {
    let mut acc = vdupq_n_u64(0);
    let ((a8, a1), (b8, b1)) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    for (x, y) in a8.iter().zip(b8) {
        let d = vabdq_u16(load_u16x8(x), load_u16x8(y));
        // `u16 * u16` fits `u32`; `vpadalq_u32` adds the pairs into the `u64` lanes.
        acc = vpadalq_u32(acc, vmull_u16(vget_low_u16(d), vget_low_u16(d)));
        acc = vpadalq_u32(acc, vmull_high_u16(d, d));
    }
    let rest: u64 = a1
        .iter()
        .zip(b1)
        .map(|(&x, &y)| u64::from(x.abs_diff(y)).pow(2))
        .sum();
    vaddvq_u64(acc) + rest
}

/// `out[ i ] = a[ i ] - b[ i ]` for slices of the same length.
#[target_feature(enable = "neon")]
pub(super) fn sub(out: &mut [i32], a: &[u16], b: &[u16]) {
    let ((o4, o1), (a4, a1), (b4, b1)) = (
        out.as_chunks_mut::<4>(),
        a.as_chunks::<4>(),
        b.as_chunks::<4>(),
    );
    for ((o, x), y) in o4.iter_mut().zip(a4).zip(b4) {
        // The `u32` wrap of the difference, read as `i32`, is the difference.
        let d = vsubl_u16(load_u16x4(x), load_u16x4(y));
        store_i32x4(o, vreinterpretq_s32_u32(d));
    }
    for ((o, &x), &y) in o1.iter_mut().zip(a1).zip(b1) {
        *o = i32::from(x) - i32::from(y);
    }
}
