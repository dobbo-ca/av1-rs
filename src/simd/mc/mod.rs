//! Kernel family `mc`: the translational block prediction of 7.11.3.4 for the encoder
//! (docs/inter-encoder.md step 5c, part 3). The scalar oracle and fallback is
//! `mc::block_inter_prediction::<true>`; the decoder calls its own instance (`<false>`) and
//! not this family.
//!
//! One kernel, [`prep`]: the unscaled 2D sub-pixel prediction to `i32`, the horizontal pass
//! into a 16-bit intermediate, then the vertical pass. `InterRound1` 0 gives the unrounded
//! prediction, which `enc::tile` rounds for each trial that shares it. The filter row is an argument, so the
//! 4-tap rows of a side of 4 run the same kernel. It takes steps of 1024 only (the encoder never
//! scales a reference), `InterRound0` 3 (8 and 10 bit), widths 4 and 8 to 64 by 8, heights 4 to
//! 64, on a window inside the plane, so the clamp of the reference position never acts. A block
//! whose window is not inside is first copied with the clamp into a patch ([`prep_edge`]) that
//! the kernel reads. Anything else, and the scalar tier, run the oracle. The kernels work in
//! strips of 8 columns (a 4-wide block computes 8 and keeps 4) and are exact:
//! - The samples are at most 10 bits (the caller's guarantee: a reference of a frame of 8 or 10
//!   bits). The largest sum of positive taps of `Subpel_Filters` is 184 (`EIGHTTAP_SHARP`, phase
//!   8) and of negative ones 56, so a horizontal sum is within `[ -57288, 188232 ]` and its
//!   `Round2( , 3 )` within `[ -7161, 23529 ]`: it fits `i16`, and the narrowing is exact.
//! - Both passes multiply 16-bit lanes into `i32` sums (`vpmaddwd`, `vmlal_s16`), far from
//!   overflow, and integer sums do not depend on the order. `Round2` is an add and an
//!   arithmetic shift (AVX2) or the rounding shift `vrshr` / `vrshl` (NEON), which computes
//!   `( x + 2^( n - 1 ) ) >> n` too.
//!
//! A kernel skips the pass of a whole-sample position (phase 0, one filter tap of 128): a copy
//! and shift for two, one pass for one, with the same result.
//!
//! The dispatch checks the shape, the steps, the rounding, the window and every read and write
//! in safe code ([`block`]) before a kernel runs. A sample above 10 bits gives an unspecified
//! (but memory safe) prediction on a SIMD tier.

use crate::consts::{SCALE_SUBPEL_BITS, SUBPEL_FILTERS, SUBPEL_MASK};
use crate::mc::{self, Position, RefPlane, Rounding};
use crate::simd::{Simd, Tier};

#[cfg(target_arch = "x86_64")]
mod avx2;
#[cfg(target_arch = "aarch64")]
mod neon;

/// The filter row of a whole-sample position (every row of phase 0): its pass only scales by
/// 128, so the kernels do not run it.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const WHOLE: [i16; 8] = [0, 0, 0, 128, 0, 0, 0, 0];

/// The largest side of a block the kernels take.
const MAX_SIDE: usize = 64;

/// A block the kernels take ([`block`]).
struct Block<'a> {
    /// The reference plane from the top-left sample of the block's 8-tap window: `h + 7` rows
    /// of `max( w, 8 ) + 7` samples, `stride` apart, all inside the slice.
    src: &'a [u16],
    stride: usize,
    w: usize,
    h: usize,
    /// The horizontal then the vertical filter row.
    taps: [[i16; 8]; 2],
    /// `InterRound1`.
    round1: u32,
}

/// Whether a kernel takes the shape of the block of [`block`]: everything but where its window
/// lies in the plane.
fn shape_ok(
    r: &RefPlane,
    pos: Position,
    (w, h): (usize, usize),
    round: Rounding,
    (pred, tmp): (usize, usize),
) -> bool {
    let unit = 1i64 << SCALE_SUBPEL_BITS;
    let width = w == 4 || (w.is_multiple_of(8) && (8..=MAX_SIDE).contains(&w));
    width
        && (4..=MAX_SIDE).contains(&h)
        && pos.step_x == unit
        && pos.step_y == unit
        && round.round0 == 3
        && (round.round1 == 0 || (7..=11).contains(&round.round1))
        && pred >= w * h
        && tmp >= (h + 7) * w
        && r.last_x < r.stride
        && r.last_y < r.px.len() / r.stride
}

/// The block of [`prep`] when a kernel takes it (see the module doc), with `pred` and `tmp`
/// the lengths of the output and of the oracle's scratch: the oracle writes nothing when they
/// are short, so neither does a kernel.
fn block<'a>(
    r: &RefPlane<'a>,
    pos: Position,
    (w, h): (usize, usize),
    filter: [u8; 2],
    round: Rounding,
    lens: (usize, usize),
) -> Option<Block<'a>> {
    if !shape_ok(r, pos, (w, h), round, lens) {
        return None;
    }
    let left = usize::try_from((pos.start_x >> SCALE_SUBPEL_BITS) - 3).ok()?;
    let top = usize::try_from((pos.start_y >> SCALE_SUBPEL_BITS) - 3).ok()?;
    if left.checked_add(w + 6)? > r.last_x || top.checked_add(h + 6)? > r.last_y {
        return None;
    }
    let src = r.px.get(top.checked_mul(r.stride)?.checked_add(left)?..)?;
    let need = (h + 6).checked_mul(r.stride)?.checked_add(w.max(8) + 7)?;
    if src.len() < need {
        return None;
    }
    // With a step of 1024 every column (row) has the phase of the first.
    let row = |f: u8, n: usize, p: i64| {
        let phase = ((p >> 6) & SUBPEL_MASK as i64) as usize;
        SUBPEL_FILTERS[mc::filter_index(f, n)][phase].map(|t| t as i16)
    };
    Some(Block {
        src,
        stride: r.stride,
        w,
        h,
        taps: [
            row(filter[1], w, pos.start_x),
            row(filter[0], h, pos.start_y),
        ],
        round1: round.round1,
    })
}

/// `mc::block_inter_prediction::<true>` (same arguments and output) on the tier `simd`; the
/// reference samples must be at most 10 bits (see the module doc).
pub(crate) fn prep(
    simd: Simd,
    r: &RefPlane,
    pos: Position,
    size: (usize, usize),
    filter: [u8; 2],
    round: Rounding,
    pred: &mut [i32],
    tmp: &mut [i32],
) {
    let lens = (pred.len(), tmp.len());
    let b = if simd.tier() == Tier::Scalar {
        None
    } else {
        block(r, pos, size, filter, round, lens)
    };
    if b.is_none() && simd.tier() != Tier::Scalar && shape_ok(r, pos, size, round, lens) {
        return prep_edge(simd, r, pos, size, filter, round, pred, tmp);
    }
    run(simd, b, r, pos, size, filter, round, pred, tmp);
}

/// The side of the square patch of [`prep_edge`]: the 8-tap window of the largest block.
const PATCH: usize = MAX_SIDE + 7;

/// [`prep`] for a block of a shape the kernels take whose window is not inside the plane: the
/// window is copied with the clamp of the oracle's reads (`[ 0, last_x ] x [ 0, last_y ]`) into
/// a patch that holds it from its top-left, and the kernel predicts from the patch, so the
/// result is the oracle's. The phases are those of `pos`.
fn prep_edge(
    simd: Simd,
    r: &RefPlane,
    pos: Position,
    (w, h): (usize, usize),
    filter: [u8; 2],
    round: Rounding,
    pred: &mut [i32],
    tmp: &mut [i32],
) {
    let mut patch = [[0u16; PATCH]; PATCH];
    let (x0, y0) = (
        (pos.start_x >> SCALE_SUBPEL_BITS) - 3,
        (pos.start_y >> SCALE_SUBPEL_BITS) - 3,
    );
    let (last_x, last_y) = (r.last_x as i64, r.last_y as i64);
    for (i, out) in patch.iter_mut().take(h + 7).enumerate() {
        let row = (y0 + i as i64).clamp(0, last_y) as usize * r.stride;
        for (j, o) in out.iter_mut().take(w + 7).enumerate() {
            let x = (x0 + j as i64).clamp(0, last_x) as usize;
            *o = r.px.get(row + x).copied().unwrap_or(0);
        }
    }
    let unit = 1i64 << SCALE_SUBPEL_BITS;
    let at = Position {
        start_x: 3 * unit + (pos.start_x & (unit - 1)),
        start_y: 3 * unit + (pos.start_y & (unit - 1)),
        ..pos
    };
    let p = RefPlane {
        px: patch.as_flattened(),
        stride: PATCH,
        last_x: w + 6,
        last_y: h + 6,
    };
    let b = block(&p, at, (w, h), filter, round, (pred.len(), tmp.len()));
    run(simd, b, &p, at, (w, h), filter, round, pred, tmp);
}

/// The kernel of `simd` on `b`, or the oracle when there is none.
#[allow(unsafe_code)]
fn run(
    simd: Simd,
    b: Option<Block>,
    r: &RefPlane,
    pos: Position,
    size: (usize, usize),
    filter: [u8; 2],
    round: Rounding,
    pred: &mut [i32],
    tmp: &mut [i32],
) {
    match (simd.tier(), b) {
        #[cfg(target_arch = "x86_64")]
        (Tier::Avx2 | Tier::Avx512, Some(b)) => {
            // SAFETY: `simd` is a `Simd` of tier AVX2 or AVX-512, which `simd::available` or
            // `simd::best` made only after detecting AVX2 (the kernel's feature).
            unsafe { avx2::prep(&b, pred) }
        }
        #[cfg(target_arch = "aarch64")]
        (Tier::Neon, Some(b)) => {
            // SAFETY: `simd` is a `Simd` of tier NEON, which `simd::available` or `simd::best`
            // made only after detecting NEON (the kernel's feature).
            unsafe { neon::prep(&b, pred) }
        }
        _ => mc::block_inter_prediction::<true>(r, pos, size, filter, round, pred, tmp),
    }
}

/// One block of [`check`]: its size, its top-left in whole samples of the reference (outside
/// the plane too), the phases in 1/16 sample (horizontal, vertical), the filters
/// (`[ vertical, horizontal ]`), the bit depth, and the rounding of a compound prediction.
#[cfg(any(test, feature = "fuzzing"))]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Case {
    pub size: (usize, usize),
    pub at: (i64, i64),
    pub phase: (i64, i64),
    pub filter: [u8; 2],
    pub bd: u32,
    pub compound: bool,
}

/// Checks every available tier against the oracle on the block `c` (tests and the fuzz
/// target): the reference plane is 24 samples larger than the block each way, its rows 0 to 3
/// samples wider than the plane (the last row too, so a plane of rows as wide as the plane has
/// no padding after its last sample), with samples of `c.bd` bits from `next` (a third of the
/// planes take only 0 and the largest value). The bits of the position below the phase come
/// from `next` too. The oracle must write every sample of the block.
#[cfg(any(test, feature = "fuzzing"))]
pub(crate) fn check(c: &Case, next: &mut dyn FnMut() -> u32) {
    let (w, h) = c.size;
    let (pw, ph) = (w + 24, h + 24);
    let stride = pw + (next() % 4) as usize;
    let max = (1u32 << c.bd) - 1;
    let extremes = next().is_multiple_of(3);
    let px: Vec<u16> = (0..ph * stride)
        .map(|_| {
            let v = next();
            let v = if extremes { (v & 1) * max } else { v & max };
            v as u16
        })
        .collect();
    let r = RefPlane {
        px: &px,
        stride,
        last_x: pw - 1,
        last_y: ph - 1,
    };
    let unit = 1i64 << SCALE_SUBPEL_BITS;
    let pos = Position {
        start_x: c.at.0 * unit + (c.phase.0 << 6) + i64::from(next() & 63),
        start_y: c.at.1 * unit + (c.phase.1 << 6) + i64::from(next() & 63),
        step_x: unit,
        step_y: unit,
    };
    let round = mc::rounding(c.bd, c.compound);
    let mut tmp = vec![0; mc::INTERMEDIATE_LEN];
    // The rounding of the case, then the unrounded prediction.
    for round in [round, Rounding { round1: 0, ..round }] {
        let mut want = vec![i32::MIN; w * h];
        mc::block_inter_prediction::<true>(&r, pos, c.size, c.filter, round, &mut want, &mut tmp);
        assert!(!want.contains(&i32::MIN), "the oracle wrote nothing: {c:?}");
        for simd in crate::simd::available() {
            let mut got = vec![i32::MIN; w * h];
            prep(simd, &r, pos, c.size, c.filter, round, &mut got, &mut tmp);
            assert_eq!(got, want, "{:?} {round:?} {c:?}", simd.tier());
        }
    }
}

/// [`check`] with every parameter taken from `next`: sides 2 to 64, positions from 16 samples
/// before the plane to 16 after the block's place at its far edge.
#[cfg(any(test, feature = "fuzzing"))]
pub(crate) fn check_random(next: &mut dyn FnMut() -> u32) {
    let sides = [2, 4, 8, 16, 32, 64];
    let w = sides[next() as usize % sides.len()];
    let h = sides[next() as usize % sides.len()];
    let span = |n: usize, v: u32| i64::from(v % (n as u32 + 33)) - 16;
    let c = Case {
        size: (w, h),
        at: (span(w, next()), span(h, next())),
        phase: (i64::from(next() % 16), i64::from(next() % 16)),
        filter: [(next() % 4) as u8, (next() % 4) as u8],
        bd: if next() & 1 == 0 { 8 } else { 10 },
        compound: next().is_multiple_of(4),
    };
    check(&c, next);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::consts::{BILINEAR, EIGHTTAP, EIGHTTAP_SHARP, EIGHTTAP_SMOOTH};

    const SIDES: [usize; 6] = [2, 4, 8, 16, 32, 64];
    const FILTERS: [u8; 4] = [EIGHTTAP, EIGHTTAP_SMOOTH, EIGHTTAP_SHARP, BILINEAR];

    fn xorshift(seed: u32) -> impl FnMut() -> u32 {
        let mut s = seed;
        move || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s
        }
    }

    /// Every block size and every phase pair, 8 and 10 bit, inside the plane; the filter pair
    /// goes round all 16 along the phases, so every size takes every filter both ways.
    #[test]
    fn every_size_and_phase_pair() {
        let mut next = xorshift(0x1357_9bdf);
        for w in SIDES {
            for h in SIDES {
                for k in 0..256 {
                    let (fx, fy) = (k % 16, k / 16);
                    let f = ((fx + fy) % 16) as usize;
                    for bd in [8, 10] {
                        let c = Case {
                            size: (w, h),
                            at: (12, 12),
                            phase: (fx, fy),
                            filter: [FILTERS[f / 4], FILTERS[f % 4]],
                            bd,
                            compound: false,
                        };
                        check(&c, &mut next);
                    }
                }
            }
        }
    }

    /// Every block size at every position with a whole-sample component (the kernels' copy and
    /// one-pass paths), 8 and 10 bit, with both roundings, inside the plane and across its edge.
    #[test]
    fn whole_sample_positions() {
        let mut next = xorshift(0x7a11_c0de);
        for (w, h) in SIDES.iter().flat_map(|&w| SIDES.map(|h| (w, h))) {
            for k in 0..256 {
                let p = i64::from(k / 8 % 16);
                let f = (next() % 16) as usize;
                let c = Case {
                    size: (w, h),
                    at: if k & 1 == 0 { (12, 12) } else { (-5, 30) },
                    phase: if k & 2 == 0 { (p, 0) } else { (0, p) },
                    filter: [FILTERS[f / 4], FILTERS[f % 4]],
                    bd: if k & 4 == 0 { 8 } else { 10 },
                    compound: k >= 128,
                };
                check(&c, &mut next);
            }
        }
    }

    /// Every filter pair at every phase pair, with both roundings, on the 4-tap and 8-tap
    /// sides.
    #[test]
    fn every_filter_pair() {
        let mut next = xorshift(0x0bad_cafe);
        for size in [(4, 4), (8, 8), (16, 4), (4, 32)] {
            for f in 0..16 {
                for k in 0..512 {
                    let c = Case {
                        size,
                        at: (12, 12),
                        phase: (k % 16, k / 16 % 16),
                        filter: [FILTERS[f / 4], FILTERS[f % 4]],
                        bd: 10,
                        compound: k >= 256,
                    };
                    check(&c, &mut next);
                }
            }
        }
    }

    /// Blocks at, across and past every edge of the plane: the oracle clamps those reads, so
    /// the tiers must give the oracle's prediction (the edge patch feeds the kernel those not
    /// inside).

    #[test]
    fn blocks_at_the_edges() {
        let mut next = xorshift(0x2468_ace1);
        let edges = |n: usize| {
            let (n, p) = (n as i64, n as i64 + 24);
            [
                -n - 8,
                -4,
                -3,
                -2,
                0,
                3,
                4,
                p - n - 5,
                p - n - 4,
                p - n - 3,
                p - n,
                p,
                p + 8,
            ]
        };
        for w in SIDES {
            for h in SIDES {
                for x in edges(w) {
                    for y in edges(h) {
                        for bd in [8, 10] {
                            let c = Case {
                                size: (w, h),
                                at: (x, y),
                                phase: (i64::from(next() % 16), i64::from(next() % 16)),
                                filter: [(next() % 4) as u8, (next() % 4) as u8],
                                bd,
                                compound: false,
                            };
                            check(&c, &mut next);
                        }
                    }
                }
            }
        }
    }

    /// The edge patch clamps at `last_x` and `last_y`, not at the end of the stored rows: on a
    /// plane with stored samples past both, every filter pair and size at positions around its
    /// last column and row, and past its first, gives the oracle's prediction on each tier.
    #[test]
    fn edge_patch_clamps_at_last_x_and_y() {
        let mut next = xorshift(0x5eed_1234);
        let (stride, rows) = (131, 120);
        let px: Vec<u16> = (0..stride * rows).map(|_| (next() & 1023) as u16).collect();
        let r = RefPlane {
            px: &px,
            stride,
            last_x: 100,
            last_y: 90,
        };
        let round = mc::rounding(10, false);
        let mut tmp = vec![0; mc::INTERMEDIATE_LEN];
        let mut want = vec![0; mc::PRED_LEN];
        let at: [(i64, i64); 7] = [
            (-9, -9),
            (-3, 40),
            (0, 0),
            (90, 20),
            (97, 87),
            (101, 91),
            (120, 110),
        ];
        let sizes = [(4, 4), (8, 4), (4, 64), (16, 16), (64, 8), (64, 64)];
        for (w, h) in sizes {
            for f in 0..16 {
                let filter = [FILTERS[f / 4], FILTERS[f % 4]];
                for (x, y) in at {
                    let phase = |p: u32| i64::from(p & 15) << 6;
                    let pos = Position {
                        start_x: (x << 10) + phase(next()),
                        start_y: (y << 10) + phase(next()),
                        step_x: 1024,
                        step_y: 1024,
                    };
                    want.fill(i32::MIN);
                    let size = (w, h);
                    let oracle = mc::block_inter_prediction::<true>;
                    oracle(&r, pos, size, filter, round, &mut want, &mut tmp);
                    for simd in crate::simd::available() {
                        let mut got = vec![i32::MIN; mc::PRED_LEN];
                        prep(simd, &r, pos, size, filter, round, &mut got, &mut tmp);
                        assert_eq!(got, want, "{:?} {size:?} {x} {y} {f}", simd.tier());
                    }
                }
            }
        }
    }

    #[test]
    fn random_blocks_match_scalar() {
        let mut next = xorshift(0x9e37_79b9);
        for _ in 0..3000 {
            check_random(&mut next);
        }
    }

    /// The kernels take the encoder's blocks inside the plane (so the tests above reach them),
    /// and not a side of 2, a scaled step, 12-bit rounding, a window that crosses an edge, a
    /// 4-wide block whose 8-wide reads pass the end of the plane, or a short output.
    #[test]
    fn kernels_take_blocks_inside() {
        let px = vec![0u16; 100 * 100];
        let r = RefPlane {
            px: &px,
            stride: 100,
            last_x: 99,
            last_y: 99,
        };
        let at = |x: i64, y: i64| Position {
            start_x: (x << 10) + 32,
            start_y: (y << 10) + 32,
            step_x: 1024,
            step_y: 1024,
        };
        let r8 = mc::rounding(8, false);
        let len = (mc::PRED_LEN, mc::INTERMEDIATE_LEN);
        let f = [EIGHTTAP; 2];
        for w in [4, 8, 16, 32, 64] {
            for h in [4, 8, 16, 32, 64] {
                assert!(block(&r, at(3, 3), (w, h), f, r8, len).is_some(), "{w}x{h}");
            }
        }
        assert!(block(&r, at(3, 3), (2, 8), f, r8, len).is_none());
        assert!(block(&r, at(3, 3), (8, 2), f, r8, len).is_none());
        let scaled = Position {
            step_x: 1025,
            ..at(3, 3)
        };
        assert!(block(&r, scaled, (8, 8), f, r8, len).is_none());
        assert!(block(&r, at(3, 3), (8, 8), f, mc::rounding(12, false), len).is_none());
        assert!(block(&r, at(2, 3), (8, 8), f, r8, len).is_none());
        assert!(block(&r, at(3, 88), (8, 8), f, r8, len).is_some());
        assert!(block(&r, at(3, 89), (8, 8), f, r8, len).is_none());
        // A 4-wide block at the right of the last rows reads 8 + 7 samples from its window.
        assert!(block(&r, at(89, 92), (4, 4), f, r8, len).is_none());
        assert!(block(&r, at(89, 91), (4, 4), f, r8, len).is_some());
        assert!(block(&r, at(3, 3), (8, 8), f, r8, (63, mc::INTERMEDIATE_LEN)).is_none());
    }
}
