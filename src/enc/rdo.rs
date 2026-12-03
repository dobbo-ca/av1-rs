//! The rate-distortion cost of the mode decisions, `D + lambda * R` in integers: `D` is the sum
//! of squared errors of the reconstruction against the source, `R` the rate in 1/512 bit
//! (`crate::enc::cost`).

use crate::quant::ac_q;

/// Fractional bits of [`lambda`].
const LAMBDA_SHIFT: u32 = 8;

/// The Lagrange multiplier of `base_q_idx` at `bit_depth`: the distortion (sum of squared
/// errors in samples of that bit depth) one bit is worth, in units of 1/256. It is
/// `(3.3 + 0.0015 * base_q_idx) * ac_q^2 / 2048` (libaom's key frame multiplier over its
/// distortion scale), in integers. `ac_q` is the luma AC quantizer of the bit depth, so the
/// multiplier grows with the squared sample scale as the distortion does.
pub(crate) fn lambda(base_q_idx: u8, bit_depth: u8) -> u64 {
    let q = u64::from(ac_q(i32::from(base_q_idx), u32::from(bit_depth)).unsigned_abs());
    // 256 * (33000 + 15 * qindex) / (10000 * 2048) = (33000 + 15 * qindex) / 80000.
    q * q * (33_000 + 15 * u64::from(base_q_idx)) / 80_000
}

/// `D + lambda * R` scaled by 2^17: `sse` in squared sample units, `rate` in 1/512 bit and
/// `lambda` from [`lambda`] (1/256 of SSE per bit), so `lambda * rate` is in the same units as
/// `sse << 17`. Saturates instead of wrapping.
pub(crate) fn rd_cost(sse: u64, rate: u32, lambda: u64) -> u64 {
    sse.saturating_mul(1 << (9 + LAMBDA_SHIFT))
        .saturating_add(lambda.saturating_mul(u64::from(rate)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lambda_grows_with_q() {
        for bd in [8u8, 10] {
            let l: Vec<u64> = (0..=255u8).map(|q| lambda(q, bd)).collect();
            assert!(l.windows(2).all(|w| w[0] <= w[1]), "{bd}-bit");
            assert!(l[1] > 0, "{bd}-bit");
        }
        // 10-bit samples are 4 times larger, so their squared errors 16 times: lambda follows
        // the 10-bit quantizer, which is about 4 times the 8-bit one at high qindex (and less
        // at low qindex, where the tables differ more).
        for q in [128u8, 255] {
            let (l8, l10) = (lambda(q, 8), lambda(q, 10));
            assert!(l10 > 12 * l8 && l10 < 20 * l8, "q {q}: {l8} {l10}");
        }
        assert!(lambda(32, 10) > 4 * lambda(32, 8));
    }

    #[test]
    fn cost_units() {
        // One bit (512) at lambda 256 (1 SSE per bit) costs as much as an SSE of 1.
        assert_eq!(rd_cost(0, 512, 256), rd_cost(1, 0, 256));
        assert_eq!(rd_cost(u64::MAX, u32::MAX, u64::MAX), u64::MAX);
    }
}
