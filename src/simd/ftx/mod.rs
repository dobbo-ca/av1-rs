//! Kernel family `ftx`: the 2D forward transforms of the encoder (DCT 4..64, ADST 4..16,
//! identity 4..32, `enc::fdct`; FLIPADST as the ADST of the residual mirrored by `forward`).
//! The scalar oracle is `enc::fdct::forward`.
//!
//! The AVX2 kernel runs 8 1D transforms at once, one per `i32` lane: the column pass takes 8
//! columns of the residual, the row pass 8 coded rows of `mid` (column-major, so one load), and
//! each 1D transform is the scalar flow graph step by step on vectors. The AVX-512 kernel is the
//! same at 16 lanes, for blocks with both sides at least 16; the Avx512 tier runs the AVX2 kernel
//! on the narrower blocks. The NEON kernel is the same at 4 lanes, for every block the plan
//! accepts. Everything is exact:
//! - A rotation is `( c x + s y + 2048 ) >> 12` narrowed to `i32`. Splitting each input as
//!   `x = 4096 * hi + lo` (`hi = x >> 12`, `0 <= lo < 4096`) gives `sum c * hi + ( ( sum c * lo
//!   + 2048 ) >> 12 )`; the low sum is below `11586 * 4095 + 2048 < 2^26`, and the high sum
//!   wraps mod `2^32` in `vpmulld`/`vpaddd` exactly like the scalar `i64` sum narrowed with
//!   `as i32`. So the two are equal for every `i32` input, not only the range of `enc::fdct`.
//! - Hadamard steps are wrapping adds and subtracts on both tiers; the entry clamp and shift and
//!   the `Round2` into `mid` are the same integer operations.
//! - The scale (`fdct::finish`, the scalar oracle) runs in the kernels on the lanes of the row
//!   pass before the store. `a = ( |y| + half ) >> pow` is an unsigned lane op (`|y| + half <
//!   2^32` for every `i32`; `abs` of `i32::MIN` reads as `2^31`). `a` is then capped with an
//!   unsigned min at `lim` (`lim = 2^( 7 + bd )`), or for 2:1 sizes at `lim * 2896 < 2^31`, which
//!   leaves `min( floor( a / 2896 ), lim )` after the division. The division is `floor( floor( a
//!   / 16 ) / 181 ) = ( ( a >> 4 ) * 379665618 ) >> 36` (`2896 = 16 * 181`, `379665618 * 181 =
//!   2^36 + 122`, so it is exact for `a >> 4 < 2^28`, see `fdct::DIV181_MAGIC`), a 32 x 32 -> 64
//!   bit multiply on the even and the odd lanes. The sign is applied by xor and subtract (`y =
//!   0` gives `q = 0`, as in the scalar code), and the clamp is `min( d, lim - 1 )`: the
//!   negative end `-lim` is already held by the cap. So the lanes equal `fdct::finish` for every
//!   `i32`, which the tests check on each tier.
//!
//! So the output is bit-identical on every tier, for any `mid` contents (the lanes that read
//! stale `mid` entries are never stored). The dispatch checks the slice lengths in safe code
//! (`fdct::plan`) before any kernel runs.

use crate::enc::fdct;
use crate::simd::Simd;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use crate::simd::Tier;
use crate::transform::Plan;

#[cfg(target_arch = "x86_64")]
mod avx2;
#[cfg(target_arch = "x86_64")]
mod avx512;
#[cfg(target_arch = "aarch64")]
mod neon;

/// `fdct::forward` on the tier `simd`, after `fdct::plan`: returns false and leaves `out`
/// untouched for an invalid size, type or bit depth, a flipped type with a side above 16, an
/// ADST longer than 16, an identity longer than 32 or slices too short; otherwise writes every
/// value of `out[ ..tw * th ]` and returns true. A FLIPADST type runs the ADST kernels on the
/// mirrored residual, so every tier needs no flip of its own.
pub(crate) fn forward(
    simd: Simd,
    tx_type: usize,
    tx_sz: usize,
    bit_depth: u8,
    src: &[i32],
    out: &mut [i32],
    mid: &mut [i32; fdct::MID_LEN],
) -> bool {
    let Some(p) = fdct::plan(tx_type, tx_sz, bit_depth, src.len(), out.len()) else {
        return false;
    };
    if !(p.flip_ud || p.flip_lr) {
        run(simd, &p, src, out, mid);
        return true;
    }
    // FLIPADST is the ADST of the mirrored residual (the inverse mirrors its output); `plan`
    // keeps flipped types to 16x16, so 256 values hold it.
    let (w, h) = (p.w(), p.h());
    let mut buf = [0i32; 256];
    for (i, v) in buf.iter_mut().take(w * h).enumerate() {
        let (y, x) = (i / w, i % w);
        let y = if p.flip_ud { h - 1 - y } else { y };
        let x = if p.flip_lr { w - 1 - x } else { x };
        *v = src.get(y * w + x).copied().unwrap_or(0);
    }
    run(simd, &p, buf.get(..w * h).unwrap_or_default(), out, mid);
    true
}

/// The kernel of the tier `simd` for the plan `p` of `fdct::plan` (which checked the slice
/// lengths).
#[allow(unsafe_code)]
fn run(simd: Simd, p: &Plan, src: &[i32], out: &mut [i32], mid: &mut [i32; fdct::MID_LEN]) {
    #[cfg(target_arch = "x86_64")]
    if matches!(simd.tier(), Tier::Avx2 | Tier::Avx512) {
        if simd.tier() == Tier::Avx512 && p.w() >= 16 && p.h() >= 16 {
            // SAFETY: `simd` is a detected tier (only `simd::available`/`best` make one), and
            // the Avx512 tier guarantees AVX-512F (the kernel's feature).
            unsafe { avx512::forward(p, src, out, mid) }
        } else {
            // SAFETY: as above; AVX-512 implies AVX2 (the kernel's feature).
            unsafe { avx2::forward(p, src, out, mid) }
        }
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if simd.tier() == Tier::Neon {
        // SAFETY: `simd` is a `Simd` of tier NEON, which only `simd::available()` and
        // `simd::best()` make after detecting NEON (the kernel's feature).
        unsafe { neon::forward(p, src, out, mid) };
        return;
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = simd;
    fdct::forward(p, src, out, mid);
}

/// Checks every available tier against the scalar oracle on one block (tests and the fuzz
/// target): the residual comes from `next` shaped by `mode` (0 small, 1 uniform within
/// `±( 2^bd - 1 )`, 2 the extremes `±( 2^bd - 1 )`, 3 out of range values including `i32::MIN`
/// and `i32::MAX`, 4 a checkerboard of the extremes). `mid` starts as garbage, one fill for the
/// oracle and another for the tiers; `out` has 3 sentinel values past the block. The bool result and `out` must be equal.
#[cfg(any(test, feature = "fuzzing"))]
pub(crate) fn check(
    tx_sz: usize,
    tx_type: usize,
    bd: u8,
    mode: u32,
    next: &mut dyn FnMut() -> u32,
) {
    use crate::tables::{TX_HEIGHT, TX_WIDTH};

    let (Some(&w), Some(&h)) = (TX_WIDTH.get(tx_sz), TX_HEIGHT.get(tx_sz)) else {
        return;
    };
    let max = (1i32 << bd.clamp(8, 12)) - 1;
    let wild = [i32::MIN, i32::MAX, 5000, -5000, 4097, -4097, 0, 1];
    let src: Vec<i32> = (0..w * h)
        .map(|i| {
            let r = next();
            match mode {
                0 => (r % 7) as i32 - 3,
                1 => (r % (2 * max as u32 + 1)) as i32 - max,
                2 => {
                    if r & 1 == 0 {
                        max
                    } else {
                        -max
                    }
                }
                3 => wild[r as usize % wild.len()],
                _ => {
                    if (i / w + i % w).is_multiple_of(2) {
                        max
                    } else {
                        -max
                    }
                }
            }
        })
        .collect();
    let len = w.min(32) * h.min(32) + 3;
    let mut want = vec![0x5555; len];
    let mut mid = [0x5a5a_5a5a; fdct::MID_LEN];
    let want_ok = forward(
        Simd::scalar(),
        tx_type,
        tx_sz,
        bd,
        &src,
        &mut want,
        &mut mid,
    );
    for simd in crate::simd::available() {
        let mut got = vec![0x5555; len];
        let mut mid = [i32::MIN; fdct::MID_LEN];
        let ok = forward(simd, tx_type, tx_sz, bd, &src, &mut got, &mut mid);
        assert_eq!(
            (ok, got),
            (want_ok, want.clone()),
            "{:?} tx_sz {tx_sz} type {tx_type} bd {bd} mode {mode}",
            simd.tier()
        );
    }
}

/// [`check`] with every parameter taken from `next`.
#[cfg(any(test, feature = "fuzzing"))]
pub(crate) fn check_random(next: &mut dyn FnMut() -> u32) {
    let tx_sz = next() as usize % 19;
    let tx_type = next() as usize % 16;
    let bd = [8, 10, 12][next() as usize % 3];
    let mode = next() % 5;
    check(tx_sz, tx_type, bd, mode, next);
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

    /// The lane `finish` of each vector tier equals `fdct::finish` on the edges of every plan
    /// kind (rect or not, row shift 0..=2, bit depth 8, 10, 12) and on random `i32`.
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[test]
    #[allow(unsafe_code)]
    fn vector_finish_matches_scalar() {
        let mut next = xorshift(0x0bad_cafe);
        for tx_sz in 0..19 {
            for bd in [8u8, 10, 12] {
                let Some(p) = fdct::plan(0, tx_sz, bd, 64 * 64, 32 * 32) else {
                    continue;
                };
                let (half, pow) = fdct::finish_consts(&p);
                let lim = 1i64 << (7 + bd);
                let mut ys = vec![0, 1, -1, i32::MIN, i32::MIN + 1, i32::MAX, i32::MAX - 1];
                for unit in [1i64, 2896] {
                    for k in [0, 1, 2, 3, 4, 5, lim - 1, lim, lim + 1, lim + 2, 1 << 20] {
                        let base = (unit * k) << pow;
                        for c in [base, base - i64::from(half)] {
                            for d in -3..=3 {
                                for s in [c + d, -(c + d)] {
                                    ys.push(s.clamp(i32::MIN.into(), i32::MAX.into()) as i32);
                                }
                            }
                        }
                    }
                }
                ys.extend((0..4096).map(|_| next() as i32));
                for simd in crate::simd::available() {
                    for c in ys.chunks(16) {
                        let mut y = [0i32; 16];
                        y[..c.len()].copy_from_slice(c);
                        let want = y.map(|v| fdct::finish(&p, v));
                        let tag = format!("{:?} tx_sz {tx_sz} bd {bd} {y:?}", simd.tier());
                        match simd.tier() {
                            #[cfg(target_arch = "x86_64")]
                            Tier::Avx2 => {
                                let (lo, hi) = y.split_at(8);
                                // SAFETY: the tier is detected, so AVX2 is available.
                                let (a, b) = unsafe {
                                    (
                                        avx2::finish8(&p, lo.try_into().unwrap()),
                                        avx2::finish8(&p, hi.try_into().unwrap()),
                                    )
                                };
                                assert_eq!([a, b].concat(), want, "{tag}");
                            }
                            #[cfg(target_arch = "x86_64")]
                            Tier::Avx512 => {
                                // SAFETY: the tier is detected, so AVX-512F is available.
                                let got = unsafe { avx512::finish16(&p, &y) };
                                assert_eq!(got, want, "{tag}");
                            }
                            #[cfg(target_arch = "aarch64")]
                            Tier::Neon => {
                                // SAFETY: the tier is detected, so NEON is available.
                                let got: Vec<i32> = y
                                    .as_chunks::<4>()
                                    .0
                                    .iter()
                                    .flat_map(|c| unsafe { neon::finish4(&p, c) })
                                    .collect();
                                assert_eq!(got, want, "{tag}");
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn random_blocks_match_scalar() {
        let mut next = xorshift(0x1234_5678);
        for _ in 0..1500 {
            check_random(&mut next);
        }
    }

    /// Every size, type (the rejected ones return false and leave `out` untouched on every
    /// tier), bit depth and residual mode.
    #[test]
    fn every_size_type_and_depth() {
        let mut next = xorshift(99);
        for tx_sz in 0..19 {
            for tx_type in 0..16 {
                for bd in [8, 10, 12] {
                    for mode in 0..5 {
                        check(tx_sz, tx_type, bd, mode, &mut next);
                    }
                }
            }
        }
    }
}
