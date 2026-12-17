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

/// The SATD of the `w` x `h` residual `r` (rows packed; `w` and `h` multiples of 4): the sum of
/// the absolute values of the 2-D Walsh-Hadamard transform of each 8x8 tile, or of each 4x4
/// tile when a side is 4, with the 4x4 sums doubled, so both are 8 times the sum over the
/// orthonormal transform. Missing samples count as 0.
pub(crate) fn satd(r: &[i32], w: usize, h: usize) -> u64 {
    if w.min(h) >= 8 {
        satd_tiles::<8>(r, w, h)
    } else {
        satd_tiles::<4>(r, w, h).saturating_mul(2)
    }
}

/// The sum over the `N` x `N` tiles of `r` (`w` x `h`, rows packed) of the absolute values of
/// their unnormalized 2-D Walsh-Hadamard transforms.
fn satd_tiles<const N: usize>(r: &[i32], w: usize, h: usize) -> u64 {
    let mut sum = 0u64;
    for ty in (0..h).step_by(N) {
        for tx in (0..w).step_by(N) {
            let mut t = [[0i32; N]; N];
            for (i, row) in t.iter_mut().enumerate() {
                let at = (ty + i) * w + tx;
                match r.get(at..at + N) {
                    Some(s) => row.copy_from_slice(s),
                    None => {
                        for (k, v) in row.iter_mut().enumerate() {
                            *v = r.get(at + k).copied().unwrap_or(0);
                        }
                    }
                }
            }
            // The columns, then (transposed) the rows: the sum of the absolute values does not
            // depend on the order of the outputs.
            hadamard(&mut t);
            let mut u = [[0i32; N]; N];
            for (i, row) in t.iter().enumerate() {
                for (j, &v) in row.iter().enumerate() {
                    u[j][i] = v;
                }
            }
            hadamard(&mut u);
            let s: u64 = u
                .iter()
                .flatten()
                .map(|v| u64::from(v.unsigned_abs()))
                .sum();
            sum = sum.saturating_add(s);
        }
    }
    sum
}

/// The unnormalized Walsh-Hadamard transform of length `N` along the first index of `t`, each
/// of the `N` columns at once.
fn hadamard<const N: usize>(t: &mut [[i32; N]; N]) {
    let mut len = 1;
    while len < N {
        for i in 0..N {
            if i & len == 0 {
                let (a, b) = (t[i], t[i + len]);
                for k in 0..N {
                    t[i][k] = a[k] + b[k];
                    t[i + len][k] = a[k] - b[k];
                }
            }
        }
        len *= 2;
    }
}

/// The rate multiplier of [`satd_cost`] for `lambda` from [`lambda`] (in SSE per bit times 256):
/// `sqrt( lambda ) / 2` per bit, the usual SATD-domain multiplier, scaled by 2^18. Computed once
/// per `lambda`.
pub(crate) fn satd_mult(lambda: u64) -> u64 {
    lambda.saturating_mul(256).isqrt()
}

/// The score that ranks the mode candidates before their RD trials: `satd` from [`satd`] plus
/// `mult` from [`satd_mult`] per bit of `rate` (1/512 bit), both scaled by 2^18. Saturates.
pub(crate) fn satd_cost(satd: u64, rate: u32, mult: u64) -> u64 {
    satd.saturating_mul(1 << 15)
        .saturating_add(mult.saturating_mul(u64::from(rate)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn satd_units() {
        // A flat tile has only its DC term: 8x8 of c gives 64 c; 4x4 gives 16 c, doubled.
        assert_eq!(satd(&[-3; 64], 8, 8), 192);
        assert_eq!(satd(&[5; 16], 4, 4), 160);
        assert_eq!(satd(&[0; 64], 8, 8), 0);
        // An impulse spreads over every coefficient with magnitude 1.
        let mut imp = [0i32; 64];
        imp[19] = 1;
        assert_eq!(satd(&imp, 8, 8), 64);
        // A 16x8 block is the sum of its two 8x8 tiles.
        let r: Vec<i32> = (0..128).map(|i| (i * 37 % 23) - 11).collect();
        let half = |x0: usize| -> Vec<i32> {
            (0..8)
                .flat_map(|y| r[y * 16 + x0..y * 16 + x0 + 8].to_vec())
                .collect()
        };
        assert_eq!(satd(&r, 16, 8), satd(&half(0), 8, 8) + satd(&half(8), 8, 8));
        // 4x16: 4x4 tiles.
        assert_eq!(satd(&[1; 64], 4, 16), 4 * 32);
        // At lambda 1024 (4 SSE per bit, sqrt 2), one bit weighs 1 orthonormal SATD unit:
        // 8 (8 times 1) against 512.
        let m = satd_mult(1024);
        assert_eq!(satd_cost(8, 0, m), satd_cost(0, 512, m));
    }

    /// The hoisted multiplier scores as the formula with `isqrt` inside, for the lambda of every
    /// qindex and depth, and for the extremes.
    #[test]
    fn satd_cost_with_hoisted_mult_is_the_inline_formula() {
        let old = |satd: u64, rate: u32, lambda: u64| {
            satd.saturating_mul(1 << 15).saturating_add(
                lambda
                    .saturating_mul(256)
                    .isqrt()
                    .saturating_mul(u64::from(rate)),
            )
        };
        let mut lambdas = vec![0, 1, 2, 1023, 1024, u64::MAX / 256, u64::MAX];
        for bd in [8u8, 10, 12] {
            lambdas.extend((0..=255u8).map(|q| lambda(q, bd)));
        }
        for l in lambdas {
            let m = satd_mult(l);
            for (s, r) in [(0, 0), (8, 512), (1 << 40, 70_000), (u64::MAX, u32::MAX)] {
                assert_eq!(satd_cost(s, r, m), old(s, r, l), "{l} {s} {r}");
            }
        }
    }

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
