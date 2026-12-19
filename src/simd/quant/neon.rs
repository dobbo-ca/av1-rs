//! NEON `quantize` kernel, see the module doc of `quant` for the bounds that make it exact.

use crate::enc::quantize::ROUND_INTRA_Q8;
use crate::simd::arm::{load_i32x4, store_i32x4};
use std::arch::aarch64::*;

/// The rounding offset of the quantizer `q` (`1 <= q < 2^15`).
#[inline]
fn offset(q: i32) -> i32 {
    (q * ROUND_INTRA_Q8 as i32) >> 8
}

/// `enc::quantize::quantize` of the `scan.len()` values of `coefs` in raster order, for a scan
/// that is a permutation of `0..scan.len()`: the levels land in `out[ 0..scan.len() ]`.
/// The caller guarantees `scan.len()` is a multiple of 4, at most 1024, at most the length of
/// `coefs` and `out`, and `1 <= dc_q, ac_q < 2^15`. `None` (the levels are then unspecified)
/// when some `|c| >= 2^21`: the `f32` quotient is exact only below `2^24 = ( |c| << shift ) +
/// offset`, and the caller takes the oracle.
#[target_feature(enable = "neon")]
pub(super) fn quantize(
    coefs: &[i32],
    out: &mut [i32],
    dc_q: i32,
    ac_q: i32,
    shift: u32,
    scan: &[u16],
) -> Option<usize> {
    let n = scan.len();
    let sh = vdupq_n_s32(shift as i32);
    let (qa, oa) = (vdupq_n_f32(ac_q as f32), vdupq_n_s32(offset(ac_q)));
    // Position 0 is the DC, lane 0 of the first vector.
    let q0 = vsetq_lane_f32::<0>(dc_q as f32, qa);
    let o0 = vsetq_lane_s32::<0>(offset(dc_q), oa);
    let mut seen = vdupq_n_u32(0);
    let (cc, _) = coefs.as_chunks::<4>();
    let (oc, _) = out.as_chunks_mut::<4>();
    for (k, (c, o)) in cc.iter().zip(oc).enumerate().take(n / 4) {
        let (q, off) = if k == 0 { (q0, o0) } else { (qa, oa) };
        let c = load_i32x4(c);
        let ab = vreinterpretq_u32_s32(vabsq_s32(c));
        seen = vorrq_u32(seen, ab);
        let a = vaddq_s32(vshlq_s32(vreinterpretq_s32_u32(ab), sh), off);
        // Truncation of the correctly rounded quotient, which is the floor (see `quant`).
        let lv = vcvtq_s32_f32(vdivq_f32(vcvtq_f32_s32(a), q));
        let s = vshrq_n_s32::<31>(c);
        store_i32x4(o, vsubq_s32(veorq_s32(lv, s), s));
    }
    if vmaxvq_u32(vandq_u32(seen, vdupq_n_u32(!((1 << 21) - 1)))) != 0 {
        return None;
    }
    // A level is nonzero exactly when `( |c| << shift ) + offset >= q`, as in the oracle.
    Some(
        scan.iter()
            .rposition(|&p| out.get(usize::from(p)).is_some_and(|&l| l != 0))
            .map_or(0, |c| c + 1),
    )
}
