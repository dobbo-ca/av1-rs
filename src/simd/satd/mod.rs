//! Kernel family `satd`: the SATD of the encoder's mode ranking (`enc::rdo::satd`, the only
//! path to `rdo::hadamard`).
//!
//! The AVX2 and NEON kernels work in 16-bit lanes, which is exact for residuals of at most 10
//! bits:
//! - The caller guarantees `|r| < 2^bd` (`load_residual`: the source and the clipped
//!   prediction are both in `[0, 2^bd)`), so with `bd <= 10`, `|r| <= 1023` and `vpackssdw`
//!   (AVX2, saturating) or `vmovn_s32` (NEON, truncating) narrows `i32` to `i16` unchanged.
//!   The dispatch sends `bd > 10` to the oracle; it does not look at the values, so a residual
//!   outside that range gives an unspecified (but memory safe) sum on a SIMD tier.
//! - Each of the 6 stages of the 8x8 2D Hadamard at most doubles the magnitude, so after 5
//!   stages `|v| <= 1023 * 32 = 32736` fits `i16`. The 6th would reach 65472, so it is not
//!   computed: `|a + b| + |a - b| = 2 * max( |a|, |b| )`. A 4x4 tile peaks at `1023 * 16`.
//!   No lane reaches `-32768`, so `vpabsw` and `vabsq_s16` are exact too.
//! - The sums run in `i32` lanes (`vpmaddwd` against ones, `vpadalq_s16`): a block of at most
//!   64 x 64 sums to less than `2^28`. Integer sums do not depend on the order, so the result
//!   equals the oracle's.
//!
//! The dispatch checks the block shape and `r.len() >= w * h` in safe code; anything else
//! (including a block the oracle zero-pads) takes the oracle.
//!
//! [`satd_pred`] is the same transform on the difference of the source and a prediction, taken
//! a row at a time inside the kernel, so the caller writes no residual.

use crate::enc::rdo;
use crate::simd::Simd;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use crate::simd::Tier;

#[cfg(target_arch = "x86_64")]
mod avx2;
#[cfg(target_arch = "aarch64")]
mod neon;

/// The `N` values at `r[ at.. ]`, zeros past the end of `r`.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[inline]
fn chunk<T: Copy + Default, const N: usize>(r: &[T], at: usize) -> [T; N] {
    r.get(at..)
        .and_then(|s| s.first_chunk::<N>())
        .copied()
        .unwrap_or([T::default(); N])
}

/// The offset of column `x` of row `y` in rows `stride` apart; past every slice for a row
/// `usize::MAX`.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[inline]
fn offset((x, y): (usize, usize), stride: usize) -> usize {
    y.saturating_mul(stride).saturating_add(x)
}

/// The top-left `( x, y )` of tile `k` of `nt` (`tw` per row of tiles, `n` x `n`), a row past
/// every slice for a tile past the last one.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[inline]
fn tile_at(k: usize, nt: usize, tw: usize, n: usize) -> (usize, usize) {
    if k < nt {
        ((k % tw) * n, (k / tw) * n)
    } else {
        (0, usize::MAX)
    }
}

/// The prediction [`satd_pred`] takes from the source.
#[derive(Clone, Copy)]
pub(crate) enum Pred<'a> {
    /// Samples of the bit depth, rows this far apart.
    Samples(&'a [u16], usize),
    /// The output of `mc::block_inter_prediction`, rows of the block's width, to clip to the
    /// samples of the bit depth.
    Unclipped(&'a [i32]),
}

/// The source and prediction of one [`satd_pred`] block.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[derive(Clone, Copy)]
struct Diff<'a> {
    src: &'a [u16],
    stride: usize,
    pred: Pred<'a>,
    w: usize,
    /// The largest sample of the bit depth, at most 1023.
    max: u16,
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
impl Diff<'_> {
    /// Source minus prediction of the `N` samples from `( x, y )`, each an `i16` in the bits of
    /// a `u16` (exact: both are at most 1023); zeros for a row past the block.
    // Inlined into the kernels, so it is compiled with their features.
    #[inline(always)]
    fn row<const N: usize>(&self, at: (usize, usize)) -> [u16; N] {
        let src: [u16; N] = chunk(self.src, offset(at, self.stride));
        let pred: [u16; N] = match self.pred {
            Pred::Samples(p, stride) => chunk(p, offset(at, stride)),
            Pred::Unclipped(p) => chunk::<i32, N>(p, offset(at, self.w))
                .map(|v| v.clamp(0, i32::from(self.max)) as u16),
        };
        std::array::from_fn(|i| {
            let s = src.get(i).copied().unwrap_or(0).min(self.max);
            s.wrapping_sub(pred.get(i).copied().unwrap_or(0))
        })
    }
}

/// Whether the AVX2 and NEON kernels take a `w` x `h` block: sides at most 64 and tiles that
/// fit (multiples of 8 when both sides are at least 8, else multiples of 4).
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn shape(w: usize, h: usize) -> bool {
    let tile = if w.min(h) >= 8 { 8 } else { 4 };
    w.min(h) >= 4
        && w <= 64
        && h <= 64
        && w.is_multiple_of(tile)
        && h.is_multiple_of(tile)
}

/// Whether the kernels take the residual `r` of a `w` x `h` block: [`shape`] and `r` long
/// enough.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn fits(r: &[i32], w: usize, h: usize) -> bool {
    shape(w, h) && r.len() >= w * h
}

/// `rdo::satd` of the `w` x `h` block of `src` (rows `stride` apart) minus `pred`, the source
/// samples at most `2^bd - 1`; `None` where no kernel takes it (the scalar tier, `bd > 10`, a
/// shape or a short slice), for the caller to write the residual and call [`satd`].
#[allow(unsafe_code)]
pub(crate) fn satd_pred(
    simd: Simd,
    src: &[u16],
    stride: usize,
    pred: Pred<'_>,
    w: usize,
    h: usize,
    bd: u8,
) -> Option<u64> {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    {
        let holds = |len: usize, stride: usize| {
            len >= h.saturating_sub(1).saturating_mul(stride).saturating_add(w)
        };
        let long = holds(src.len(), stride)
            && match pred {
                Pred::Samples(p, s) => holds(p.len(), s),
                Pred::Unclipped(p) => holds(p.len(), w),
            };
        if bd > 10 || !shape(w, h) || !long {
            return None;
        }
        let max = (1u16 << bd) - 1;
        let d = Diff {
            src,
            stride,
            pred,
            w,
            max,
        };
        #[cfg(target_arch = "x86_64")]
        if matches!(simd.tier(), Tier::Avx2 | Tier::Avx512) {
            // SAFETY: `simd` is a detected tier (only `simd::available`/`best` make one), which
            // guarantees AVX2 (the kernel's feature); AVX-512 implies AVX2.
            return Some(unsafe { avx2::satd_pred(d, h) });
        }
        #[cfg(target_arch = "aarch64")]
        if matches!(simd.tier(), Tier::Neon) {
            // SAFETY: `simd` is a `Simd` of tier NEON, which only `simd::available()` and
            // `simd::best()` make after detecting NEON (the kernel's feature).
            return Some(unsafe { neon::satd_pred(d, h) });
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = (simd, src, stride, pred, w, h, bd);
    None
}

/// `rdo::satd` of the `w` x `h` residual `r` on the tier `simd`, for residuals of `bd` bits
/// (`|r| < 2^bd`, the caller's guarantee; see the module doc).
#[allow(unsafe_code)]
pub(crate) fn satd(simd: Simd, r: &[i32], w: usize, h: usize, bd: u8) -> u64 {
    #[cfg(target_arch = "x86_64")]
    if matches!(simd.tier(), Tier::Avx2 | Tier::Avx512) && bd <= 10 && fits(r, w, h) {
        // SAFETY: `simd` is a detected tier (only `simd::available`/`best` make one), which
        // guarantees AVX2 (the kernel's feature); AVX-512 implies AVX2.
        return unsafe { avx2::satd(r, w, h) };
    }
    #[cfg(target_arch = "aarch64")]
    if matches!(simd.tier(), Tier::Neon) && bd <= 10 && fits(r, w, h) {
        // SAFETY: `simd` is a `Simd` of tier NEON, which only `simd::available()` and
        // `simd::best()` make after detecting NEON (the kernel's feature).
        return unsafe { neon::satd(r, w, h) };
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = (simd, bd);
    rdo::satd(r, w, h)
}

/// Checks every available tier against the scalar oracle on one `w` x `h` block (tests and the
/// fuzz target): the residual comes from `next` shaped by `mode` (0 small, 1 uniform within
/// `±( 2^bd - 1 )`, 2 the extremes `±( 2^bd - 1 )`, 3 a checkerboard of the extremes, 4 one
/// Walsh pattern of the extremes), always within the contract of [`satd`]. A fifth of the
/// blocks give the tiers a slice one sample short.
#[cfg(any(test, feature = "fuzzing"))]
pub(crate) fn check(w: usize, h: usize, bd: u8, mode: u32, next: &mut dyn FnMut() -> u32) {
    let max = (1i32 << bd.clamp(8, 12)) - 1;
    let (p, q) = (next(), next());
    let r: Vec<i32> = (0..w * h)
        .map(|i| {
            let (y, x) = (i / w, i % w);
            let v = next();
            let sign = |neg: bool| if neg { -max } else { max };
            match mode {
                0 => (v % 7) as i32 - 3,
                1 => (v % (2 * max as u32 + 1)) as i32 - max,
                2 => sign(v & 1 == 0),
                3 => sign((y + x).is_multiple_of(2)),
                _ => sign(((y as u32 & p).count_ones() + (x as u32 & q).count_ones()) & 1 == 1),
            }
        })
        .collect();
    let short = next().is_multiple_of(5);
    let r = if short {
        &r[..r.len().saturating_sub(1)]
    } else {
        &r[..]
    };
    let want = rdo::satd(r, w, h);
    for simd in crate::simd::available() {
        assert_eq!(
            satd(simd, r, w, h, bd),
            want,
            "{:?} {w}x{h} bd {bd} mode {mode} short {short}",
            simd.tier()
        );
    }
}

/// Checks [`satd_pred`] on every available tier against the scalar residual and `rdo::satd` on
/// one `w` x `h` block of samples of `bd` bits (8 or 10): the source from `next` (some blocks
/// only 0 and the largest value) in rows up to 3 samples longer than the block, against a
/// prediction of samples and against an unclipped one that goes past both ends of the range.
#[cfg(any(test, feature = "fuzzing"))]
pub(crate) fn check_pred(w: usize, h: usize, bd: u8, next: &mut dyn FnMut() -> u32) {
    let max = (1u32 << bd) - 1;
    let (stride, pstride) = (w + (next() % 4) as usize, w + (next() % 4) as usize);
    let extremes = next().is_multiple_of(3);
    let mut sample = |len: usize| -> Vec<u16> {
        (0..len)
            .map(|_| {
                let v = next();
                (if extremes { (v & 1) * max } else { v & max }) as u16
            })
            .collect()
    };
    // The last rows end with the block: a kernel reads no further.
    let src = sample((h - 1) * stride + w);
    let pred = sample((h - 1) * pstride + w);
    let wide: Vec<i32> = (0..w * h)
        .map(|_| (next() % (3 * max + 1)) as i32 - max as i32)
        .collect();
    let want = |p: &dyn Fn(usize, usize) -> i32| {
        let r: Vec<i32> = (0..w * h)
            .map(|i| i32::from(src[i / w * stride + i % w]) - p(i % w, i / w))
            .collect();
        rdo::satd(&r, w, h)
    };
    let samples = want(&|x, y| i32::from(pred[y * pstride + x]));
    let unclipped = want(&|x, y| wide[y * w + x].clamp(0, max as i32));
    for simd in crate::simd::available() {
        let cases = [
            (Pred::Samples(&pred, pstride), samples),
            (Pred::Unclipped(&wide), unclipped),
        ];
        for (p, want) in cases {
            if let Some(got) = satd_pred(simd, &src, stride, p, w, h, bd) {
                assert_eq!(got, want, "{:?} {w}x{h} bd {bd}", simd.tier());
            }
        }
    }
}

/// [`check`] and [`check_pred`] with every parameter taken from `next`.
#[cfg(any(test, feature = "fuzzing"))]
pub(crate) fn check_random(next: &mut dyn FnMut() -> u32) {
    let sides = [4, 8, 16, 32, 64];
    let w = sides[next() as usize % sides.len()];
    let h = sides[next() as usize % sides.len()];
    let bd = [8, 10, 12][next() as usize % 3];
    let mode = next() % 5;
    check(w, h, bd, mode, next);
    check_pred(w, h, bd.min(10), next);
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
    fn random_blocks_match_scalar() {
        let mut next = xorshift(0x2468_ace1);
        for _ in 0..1500 {
            check_random(&mut next);
        }
    }

    /// Every size pair (squares, 2:1, 4:1 and beyond), bit depth and residual mode.
    #[test]
    fn every_size_and_depth() {
        let mut next = xorshift(77);
        for w in [4, 8, 16, 32, 64] {
            for h in [4, 8, 16, 32, 64] {
                for bd in [8, 10, 12] {
                    for mode in 0..5 {
                        for _ in 0..4 {
                            check(w, h, bd, mode, &mut next);
                        }
                    }
                }
            }
        }
    }

    /// Source and prediction of every size pair and both bit depths; every SIMD tier takes
    /// every one of them.
    #[test]
    fn fused_every_size_and_depth() {
        let mut next = xorshift(0x51f7_ed01);
        for w in [4, 8, 16, 32, 64] {
            for h in [4, 8, 16, 32, 64] {
                for bd in [8, 10] {
                    for _ in 0..12 {
                        check_pred(w, h, bd, &mut next);
                    }
                }
                let z = [0u16; 64 * 64];
                for simd in crate::simd::available() {
                    let got = satd_pred(simd, &z, 64, Pred::Samples(&z, 64), w, h, 10);
                    let scalar = simd.tier() == crate::simd::Tier::Scalar;
                    assert_eq!(got, (!scalar).then_some(0), "{:?} {w}x{h}", simd.tier());
                }
            }
        }
    }

    /// A flat 10-bit block puts the whole `1023 * 64` in one coefficient, the largest value of
    /// the 6th stage, on every tier; a 64x64 block is the largest sum.
    #[test]
    fn flat_extremes() {
        for simd in crate::simd::available() {
            for v in [1023, -1023] {
                assert_eq!(satd(simd, &[v; 64], 8, 8, 10), 65472, "{:?}", simd.tier());
                assert_eq!(
                    satd(simd, &[v; 16], 4, 4, 10),
                    2 * 16368,
                    "{:?}",
                    simd.tier()
                );
                let big = [v; 64 * 64];
                assert_eq!(
                    satd(simd, &big, 64, 64, 10),
                    rdo::satd(&big, 64, 64),
                    "{:?}",
                    simd.tier()
                );
            }
        }
    }

    /// Shapes the kernel does not take (not a multiple of the tile, too long, too short a
    /// slice) give the oracle's value on every tier.
    #[test]
    fn odd_shapes_take_the_oracle() {
        let r: Vec<i32> = (0..128 * 128).map(|i| (i * 7 % 33) - 16).collect();
        for simd in crate::simd::available() {
            for (w, h, len) in [
                (12, 12, 144),
                (8, 12, 96),
                (128, 4, 512),
                (16, 16, 200),
                (8, 8, 10),
            ] {
                let s = &r[..len];
                assert_eq!(satd(simd, s, w, h, 8), rdo::satd(s, w, h), "{w}x{h} {len}");
            }
        }
    }
}
