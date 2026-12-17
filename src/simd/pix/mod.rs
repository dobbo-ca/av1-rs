//! Kernel family `pix`: the row loops over `u16` samples of the encoder's motion search (`sad`),
//! `TileEncoder::sse` (`sse`) and `TileEncoder::load_residual` (`sub`). The scalar fns of this
//! module are the oracle and the fallback.
//!
//! The kernels are exact for every `u16` sample, with no bound on the bit depth:
//! - `sad`: the absolute difference of two `u16` is a `u16` (`max - min`, `vabdq_u16`), widened
//!   to `u32` before it is added. A row of at most [`MAX_SAD`] samples sums to less than
//!   `2^32`, so no `u32` lane or total wraps; a longer row takes the oracle.
//! - `sse`: the absolute difference is widened to `u32` and squared into `u64` (`vpmuludq`,
//!   `vmull_u16`), which holds the `2^32` of `65535^2`; the `u64` sums cannot wrap within a
//!   row that fits memory.
//! - `sub`: `i32::from( a ) - i32::from( b )` is `vpsubd` / `vsubl_u16` on the widened samples
//!   (the `u32` wrap of `vsubl_u16` read as `i32` is the difference, which is within 16 bits).
//!
//! The kernels take slices of the same length (the dispatch checks it; unequal lengths take the
//! oracle) and run a SIMD body over whole chunks and the scalar code over the rest.

use crate::simd::Simd;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use crate::simd::Tier;

#[cfg(target_arch = "x86_64")]
mod avx2;
#[cfg(target_arch = "aarch64")]
mod neon;

/// The longest row `sad` gives to a SIMD kernel: `4096 * 65535 < 2^32`.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const MAX_SAD: usize = 4096;

/// The sum of `|a[ i ] - b[ i ]|` over the shorter of the two (a row of the encoder is at most
/// 128 samples, so the sum fits `u32`).
fn sad_scalar(a: &[u16], b: &[u16]) -> u32 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| u32::from(x.abs_diff(y)))
        .sum()
}

/// The sum of `( a[ i ] - b[ i ] )^2` over the shorter of the two.
fn sse_scalar(a: &[u16], b: &[u16]) -> u64 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| {
            let d = u64::from(x.abs_diff(y));
            d * d
        })
        .sum()
}

/// `out[ i ] = a[ i ] - b[ i ]` over the shortest of the three.
fn sub_scalar(out: &mut [i32], a: &[u16], b: &[u16]) {
    for ((o, &x), &y) in out.iter_mut().zip(a).zip(b) {
        *o = i32::from(x) - i32::from(y);
    }
}

/// The sum of the absolute differences of `a` and `b` on the tier `simd`.
#[allow(unsafe_code)]
pub(crate) fn sad(simd: Simd, a: &[u16], b: &[u16]) -> u32 {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    if a.len() == b.len() && a.len() <= MAX_SAD {
        #[cfg(target_arch = "x86_64")]
        if matches!(simd.tier(), Tier::Avx2 | Tier::Avx512) {
            // SAFETY: `simd` is a detected tier (only `simd::available`/`best` make one),
            // which guarantees AVX2 (the kernel's feature); AVX-512 implies AVX2.
            return unsafe { avx2::sad(a, b) };
        }
        #[cfg(target_arch = "aarch64")]
        if simd.tier() == Tier::Neon {
            // SAFETY: `simd` is a `Simd` of tier NEON, which only `simd::available()` and
            // `simd::best()` make after detecting NEON (the kernel's feature).
            return unsafe { neon::sad(a, b) };
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = simd;
    sad_scalar(a, b)
}

/// The sum of the squared differences of `a` and `b` on the tier `simd`.
#[allow(unsafe_code)]
pub(crate) fn sse(simd: Simd, a: &[u16], b: &[u16]) -> u64 {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    if a.len() == b.len() {
        #[cfg(target_arch = "x86_64")]
        if matches!(simd.tier(), Tier::Avx2 | Tier::Avx512) {
            // SAFETY: as in `sad`.
            return unsafe { avx2::sse(a, b) };
        }
        #[cfg(target_arch = "aarch64")]
        if simd.tier() == Tier::Neon {
            // SAFETY: as in `sad`.
            return unsafe { neon::sse(a, b) };
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = simd;
    sse_scalar(a, b)
}

/// `out[ i ] = a[ i ] - b[ i ]` on the tier `simd`.
#[allow(unsafe_code)]
pub(crate) fn sub(simd: Simd, out: &mut [i32], a: &[u16], b: &[u16]) {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    if out.len() == a.len() && a.len() == b.len() {
        #[cfg(target_arch = "x86_64")]
        if matches!(simd.tier(), Tier::Avx2 | Tier::Avx512) {
            // SAFETY: as in `sad`.
            return unsafe { avx2::sub(out, a, b) };
        }
        #[cfg(target_arch = "aarch64")]
        if simd.tier() == Tier::Neon {
            // SAFETY: as in `sad`.
            return unsafe { neon::sub(out, a, b) };
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = simd;
    sub_scalar(out, a, b);
}

/// A row of `n` samples of `bits` bits: uniform, or (a third each) all zeros or all the
/// largest value, the extremes of every sum.
#[cfg(any(test, feature = "fuzzing"))]
fn row(n: usize, bits: u32, next: &mut dyn FnMut() -> u32) -> Vec<u16> {
    let max = ((1u32 << bits) - 1) as u16;
    let mode = next() % 3;
    (0..n)
        .map(|_| match mode {
            0 => (next() & u32::from(max)) as u16,
            1 => 0,
            _ => max,
        })
        .collect()
}

/// Two rows from `next` (a bit depth of 8, 10, 12 or 16; lengths up to 150 or, one in eight,
/// past [`MAX_SAD`]; the second row shorter one time in four), `sad`, `sse` and `sub` of every
/// tier against the oracles.
#[cfg(any(test, feature = "fuzzing"))]
pub(crate) fn check_random(next: &mut dyn FnMut() -> u32) {
    let bits = [8, 10, 12, 16][next() as usize % 4];
    let n = if next().is_multiple_of(8) {
        4090 + next() as usize % 12
    } else {
        next() as usize % 151
    };
    let m = if next().is_multiple_of(4) {
        next() as usize % (n + 1)
    } else {
        n
    };
    let (a, b) = (row(n, bits, next), row(m, bits, next));
    let mut want = vec![i32::MIN; n];
    sub_scalar(&mut want, &a, &b);
    for simd in crate::simd::available() {
        let t = simd.tier();
        assert_eq!(sad(simd, &a, &b), sad_scalar(&a, &b), "{t:?} sad {n} {m}");
        assert_eq!(sse(simd, &a, &b), sse_scalar(&a, &b), "{t:?} sse {n} {m}");
        let mut got = vec![i32::MIN; n];
        sub(simd, &mut got, &a, &b);
        assert_eq!(got, want, "{t:?} sub {n} {m} bits {bits}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn xorshift(seed: u32) -> impl FnMut() -> u32 {
        let mut s = seed;
        move || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s
        }
    }

    #[test]
    fn check_random_passes() {
        let mut next = xorshift(0x0bad_cafe);
        for _ in 0..500 {
            check_random(&mut next);
        }
    }

    /// Every length from 0 to 150 (the chunk sizes and every tail), at 8, 10, 12 and 16 bits,
    /// on every available tier.
    #[test]
    fn random_rows_match_scalar() {
        let mut next = xorshift(0x1357_9bdf);
        for n in 0..=150 {
            for bits in [8, 10, 12, 16] {
                for _ in 0..6 {
                    let (a, b) = (row(n, bits, &mut next), row(n, bits, &mut next));
                    let mut want = vec![0; n];
                    sub_scalar(&mut want, &a, &b);
                    for simd in crate::simd::available() {
                        let t = simd.tier();
                        assert_eq!(sad(simd, &a, &b), sad_scalar(&a, &b), "{t:?} sad {n}");
                        assert_eq!(sse(simd, &a, &b), sse_scalar(&a, &b), "{t:?} sse {n}");
                        let mut got = vec![i32::MIN; n];
                        sub(simd, &mut got, &a, &b);
                        assert_eq!(got, want, "{t:?} sub {n} bits {bits}");
                    }
                }
            }
        }
    }

    /// The longest row of a SIMD `sad` at the largest difference, one past it, and rows of
    /// unequal length (the oracle zips to the shorter).
    #[test]
    fn long_and_unequal_rows() {
        let (zero, max) = (vec![0u16; MAX_SAD + 1], vec![u16::MAX; MAX_SAD + 1]);
        for simd in crate::simd::available() {
            for n in [MAX_SAD - 1, MAX_SAD, MAX_SAD + 1] {
                let (a, b) = (&zero[..n], &max[..n]);
                assert_eq!(sad(simd, a, b), sad_scalar(a, b), "{:?} {n}", simd.tier());
                assert_eq!(sse(simd, a, b), sse_scalar(a, b), "{:?} {n}", simd.tier());
            }
            let (a, b) = (&max[..37], &zero[..21]);
            assert_eq!(sad(simd, a, b), sad_scalar(a, b));
            assert_eq!(sse(simd, a, b), sse_scalar(a, b));
            let mut got = vec![7; 30];
            let mut want = got.clone();
            sub(simd, &mut got, a, b);
            sub_scalar(&mut want, a, b);
            assert_eq!(got, want);
        }
    }
}
