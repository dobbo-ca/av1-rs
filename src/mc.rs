//! Translational motion compensation: spec 7.11.3.2 rounding variables, 7.11.3.3 motion vector
//! scaling, 7.11.3.4 block inter prediction, the compound average and distance steps of
//! 7.11.3.1 and 7.11.3.15 distance weights. The inter prediction of a block (`src/intrabc.rs`)
//! calls them, for intra block copy as for the blocks of an inter frame.
//!
//! Free functions on plain arguments (planes, strides, sizes, MV, filter, rounding), so an
//! encoder can call them too. The block's position in the frame, which the scaling takes, and the
//! position its samples are written to in a tile's planes are separate arguments
//! (docs/inter-decode.md, sections 3.6 and 3.11). The scalar code is the spec's general form:
//! per-sample stepping with `xStep` / `yStep`, which covers unscaled and scaled references.

use crate::consts::{
    BILINEAR, EIGHTTAP, EIGHTTAP_SHARP, EIGHTTAP_SMOOTH, FILTER_BITS, MAX_FRAME_DISTANCE,
    MAX_SB_SIZE, QUANT_DIST_LOOKUP, QUANT_DIST_WEIGHT, REF_SCALE_SHIFT, SCALE_SUBPEL_BITS,
    SUBPEL_BITS, SUBPEL_FILTERS, SUBPEL_MASK,
};
use crate::mvpred::round2_signed;
use crate::predict::round2;

/// The largest `xStep` / `yStep`: a reference twice the size of the frame (the scale limits of
/// 7.11.3.3) gives `2 << SCALE_SUBPEL_BITS`.
const MAX_STEP: i64 = 2 << SCALE_SUBPEL_BITS;

/// The length of the `tmp` scratch of [`block_inter_prediction`] that every block fits:
/// `intermediateHeight * w` for `h` and `w` of 128 and `yStep` of [`MAX_STEP`].
pub(crate) const INTERMEDIATE_LEN: usize = (2 * (MAX_SB_SIZE - 1) + 8) * MAX_SB_SIZE;

/// The length of a prediction `pred` of [`block_inter_prediction`] that every block fits.
pub(crate) const PRED_LEN: usize = MAX_SB_SIZE * MAX_SB_SIZE;

/// The prediction scratch of a tile decoder: two predictions (one per reference of a compound
/// block), then the `tmp` of [`block_inter_prediction`].
pub(crate) const SCRATCH_LEN: usize = 2 * PRED_LEN + INTERMEDIATE_LEN;

/// The rounding variables of 7.11.3.2.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Rounding {
    /// `InterRound0`: the rounding after the horizontal filter.
    pub round0: u32,
    /// `InterRound1`: the rounding after the vertical filter.
    pub round1: u32,
    /// `InterPostRound`: the rounding of a compound prediction at the end.
    pub post_round: u32,
}

/// Spec 7.11.3.2 rounding variables derivation process.
pub(crate) fn rounding(bit_depth: u32, is_compound: bool) -> Rounding {
    let round0 = if bit_depth == 12 { 5 } else { 3 };
    let round1 = match (is_compound, bit_depth == 12) {
        (true, _) => 7,
        (false, true) => 9,
        (false, false) => 11,
    };
    Rounding {
        round0,
        round1,
        post_round: 2 * FILTER_BITS as u32 - (round0 + round1),
    }
}

/// The outputs of 7.11.3.3: the position of the block's top-left sample in the reference and the
/// step from one sample to the next, both in 1/1024 sample of the reference plane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Position {
    pub start_x: i64,
    pub start_y: i64,
    pub step_x: i64,
    pub step_y: i64,
}

/// Spec 7.11.3.3 motion vector scaling process.
///
/// `(x, y)` is the block's top-left sample in the frame's plane (not in a tile's planes), `mv`
/// the motion vector `[ row, col ]` in 1/8 luma sample and `(sub_x, sub_y)` the subsampling of
/// the plane (0 for luma). `ref_size` is `( RefUpscaledWidth, RefFrameHeight )` of the reference
/// and `frame_size` is `( FrameWidth, FrameHeight )`, in luma samples. For intra block copy the
/// caller gives the frame's own size as `ref_size`, so the scale is 1.
pub(crate) fn scale_mv(
    (x, y): (usize, usize),
    mv: [i16; 2],
    (sub_x, sub_y): (usize, usize),
    (ref_w, ref_h): (u32, u32),
    (frame_w, frame_h): (u32, u32),
) -> Position {
    // The frame size is at least 1; the guard keeps the division defined on any input.
    let scale = |r: u32, f: u32| {
        let f = i64::from(f.max(1));
        ((i64::from(r) << REF_SCALE_SHIFT) + f / 2) / f
    };
    let x_scale = scale(ref_w, frame_w);
    let y_scale = scale(ref_h, frame_h);
    let half_sample = 1i64 << (SUBPEL_BITS - 1);
    let orig_x = ((x as i64) << SUBPEL_BITS) + ((2 * i64::from(mv[1])) >> sub_x) + half_sample;
    let orig_y = ((y as i64) << SUBPEL_BITS) + ((2 * i64::from(mv[0])) >> sub_y) + half_sample;
    let base_x = orig_x * x_scale - (half_sample << REF_SCALE_SHIFT);
    let base_y = orig_y * y_scale - (half_sample << REF_SCALE_SHIFT);
    let off = (1i64 << (SCALE_SUBPEL_BITS - SUBPEL_BITS)) / 2;
    let shift = REF_SCALE_SHIFT + SUBPEL_BITS - SCALE_SUBPEL_BITS;
    Position {
        start_x: round2_signed(base_x, shift) + off,
        start_y: round2_signed(base_y, shift) + off,
        step_x: round2_signed(x_scale, REF_SCALE_SHIFT - SCALE_SUBPEL_BITS),
        step_y: round2_signed(y_scale, REF_SCALE_SHIFT - SCALE_SUBPEL_BITS),
    }
}

/// A plane of a reference as 7.11.3.4 reads it: `px` with row `stride`, read with the clamp to
/// `[ 0, last_x ] x [ 0, last_y ]` (the spec's `lastX` and `lastY`, given by the caller).
pub(crate) struct RefPlane<'a> {
    pub px: &'a [u16],
    pub stride: usize,
    pub last_x: usize,
    pub last_y: usize,
}

/// The index into `Subpel_Filters` of the interpolation filter `filter` for a block of `size`
/// samples in the filter's direction: the four tap versions for 4 samples or less (7.11.3.4).
pub(crate) fn filter_index(filter: u8, size: usize) -> usize {
    match filter {
        EIGHTTAP | EIGHTTAP_SHARP if size <= 4 => 4,
        EIGHTTAP_SMOOTH if size <= 4 => 5,
        _ => usize::from(filter.min(BILINEAR)),
    }
}

/// Spec 7.11.3.4 block inter prediction process: writes the `w x h` prediction `pred` (row
/// stride `w`) from `r` at `pos`. `filter` is `InterpFilters[ candRow ][ candCol ]`: `[ 0 ]` for
/// the vertical filter, `[ 1 ]` for the horizontal one. `tmp` is the `intermediate` array, at
/// least `intermediateHeight * w` long ([`INTERMEDIATE_LEN`] fits every block).
///
/// Nothing is written when `w` or `h` is 0 or above 128, a step is outside `1..=2048`, `pred` or
/// `tmp` is too short, or `last_x` / `last_y` are outside `r.px`.
pub(crate) fn block_inter_prediction(
    r: &RefPlane,
    pos: Position,
    (w, h): (usize, usize),
    filter: [u8; 2],
    round: Rounding,
    pred: &mut [i32],
    tmp: &mut [i32],
) {
    if w == 0
        || h == 0
        || w > MAX_SB_SIZE
        || h > MAX_SB_SIZE
        || !(1..=MAX_STEP).contains(&pos.step_x)
        || !(1..=MAX_STEP).contains(&pos.step_y)
        || pred.len() < w * h
        || r.last_x >= r.stride
        || r.last_y >= r.px.len() / r.stride
    {
        return;
    }
    // intermediateHeight; at most 262 with h 128 and yStep 2048.
    let unit = 1i64 << SCALE_SUBPEL_BITS;
    let inter_h = ((((h - 1) as i64 * pos.step_y + unit - 1) >> SCALE_SUBPEL_BITS) + 8) as usize;
    if tmp.len() < inter_h * w {
        return;
    }
    let (last_x, last_y) = (r.last_x as i64, r.last_y as i64);
    let fx = &SUBPEL_FILTERS[filter_index(filter[1], w)];
    let y0 = pos.start_y >> SCALE_SUBPEL_BITS;
    for (row, out) in tmp.chunks_exact_mut(w).take(inter_h).enumerate() {
        let ref_y = (y0 + row as i64 - 3).clamp(0, last_y);
        let src = &r.px[ref_y as usize * r.stride..][..r.stride];
        for (c, o) in out.iter_mut().enumerate() {
            let p = pos.start_x + pos.step_x * c as i64;
            let taps = &fx[((p >> 6) & SUBPEL_MASK as i64) as usize];
            let x0 = p >> SCALE_SUBPEL_BITS;
            let mut s = 0;
            for (t, &f) in taps.iter().enumerate() {
                let ref_x = (x0 + t as i64 - 3).clamp(0, last_x);
                s += f * i32::from(src[ref_x as usize]);
            }
            *o = round2(s, round.round0);
        }
    }
    let fy = &SUBPEL_FILTERS[filter_index(filter[0], h)];
    for (row, out) in pred.chunks_exact_mut(w).take(h).enumerate() {
        // (p >> 10) + 7 is below intermediateHeight for every row.
        let p = (pos.start_y & (unit - 1)) + pos.step_y * row as i64;
        let taps = &fy[((p >> 6) & SUBPEL_MASK as i64) as usize];
        let base = (p >> SCALE_SUBPEL_BITS) as usize;
        for (c, o) in out.iter_mut().enumerate() {
            let mut s = 0;
            for (t, &f) in taps.iter().enumerate() {
                s += f * tmp[(base + t) * w + c];
            }
            *o = round2(s, round.round1);
        }
    }
}

/// The compound steps of 7.11.3.1 before the final `Clip1`: `p0` becomes
/// `Round2( p0 + p1, 1 + InterPostRound )` for `COMPOUND_AVERAGE` (`weights` `None`), or
/// `Round2( FwdWeight * p0 + BckWeight * p1, 4 + InterPostRound )` for `COMPOUND_DISTANCE`
/// (`weights` `[ FwdWeight, BckWeight ]`). [`put_pred`] then writes it.
pub(crate) fn compound(p0: &mut [i32], p1: &[i32], weights: Option<[i32; 2]>, post_round: u32) {
    let ([w0, w1], shift) = match weights {
        Some(w) => (w, 4 + post_round),
        None => ([1, 1], 1 + post_round),
    };
    for (a, &b) in p0.iter_mut().zip(p1) {
        *a = round2(w0 * *a + w1 * b, shift);
    }
}

/// The last step of 7.11.3.1: `CurrFrame[ y + i ][ x + j ] = Clip1( pred[ i ][ j ] )` for the
/// `w x h` prediction `pred` (row stride `w`), written at `(x, y)` of the plane `dst` (row
/// `stride`): the position in the tile's planes. Nothing is written when the block does not fit.
pub(crate) fn put_pred(
    dst: &mut [u16],
    stride: usize,
    (x, y): (usize, usize),
    (w, h): (usize, usize),
    pred: &[i32],
    bit_depth: u32,
) {
    if w == 0
        || x.saturating_add(w) > stride
        || pred.len() < w.saturating_mul(h)
        || y.saturating_add(h) > dst.len() / stride
    {
        return;
    }
    let max = (1i32 << bit_depth) - 1;
    for (i, src) in pred.chunks_exact(w).take(h).enumerate() {
        let row = &mut dst[(y + i) * stride + x..][..w];
        for (d, &s) in row.iter_mut().zip(src) {
            *d = s.clamp(0, max) as u16;
        }
    }
}

/// Spec 7.11.3.15 distance weights process. `dist[ refList ]` is
/// `get_relative_dist( OrderHints[ RefFrames[ candRow ][ candCol ][ refList ] ], OrderHint )`;
/// the result is `[ FwdWeight, BckWeight ]`.
pub(crate) fn distance_weights(dist: [i32; 2]) -> [i32; 2] {
    let d = dist.map(|v| v.unsigned_abs().min(MAX_FRAME_DISTANCE as u32) as i32);
    let (d0, d1) = (d[1], d[0]);
    let order = usize::from(d0 <= d1);
    let i = if d0 == 0 || d1 == 0 {
        3
    } else {
        (0..3)
            .find(|&i| {
                let c0 = QUANT_DIST_WEIGHT[i][order];
                let c1 = QUANT_DIST_WEIGHT[i][1 - order];
                if order == 1 {
                    d0 * c0 > d1 * c1
                } else {
                    d0 * c0 < d1 * c1
                }
            })
            .unwrap_or(3)
    };
    [QUANT_DIST_LOOKUP[i][order], QUANT_DIST_LOOKUP[i][1 - order]]
}

#[cfg(test)]
mod tests {
    use super::*;

    const UNSCALED: (u32, u32) = (64, 32);

    /// A reference plane of `w x h` samples with `f( x, y )` at each.
    fn plane(w: usize, h: usize, f: impl Fn(usize, usize) -> u16) -> Vec<u16> {
        (0..w * h).map(|i| f(i % w, i / w)).collect()
    }

    /// Runs 7.11.3.4 on the whole plane `px` of width `w` and returns the prediction.
    fn predict(
        px: &[u16],
        w: usize,
        pos: Position,
        size: (usize, usize),
        filter: [u8; 2],
        round: Rounding,
    ) -> Vec<i32> {
        let r = RefPlane {
            px,
            stride: w,
            last_x: w - 1,
            last_y: px.len() / w - 1,
        };
        let mut pred = vec![i32::MIN; size.0 * size.1];
        let mut tmp = vec![0; INTERMEDIATE_LEN];
        block_inter_prediction(&r, pos, size, filter, round, &mut pred, &mut tmp);
        pred
    }

    /// An unscaled position at the whole sample `(x, y)` plus `(fx, fy)` sixteenths.
    fn at((x, y): (i64, i64), (fx, fy): (i64, i64)) -> Position {
        Position {
            start_x: x * 1024 + fx * 64 + 32,
            start_y: y * 1024 + fy * 64 + 32,
            step_x: 1024,
            step_y: 1024,
        }
    }

    #[test]
    fn rounding_variables() {
        let r = |r0, r1, p| Rounding {
            round0: r0,
            round1: r1,
            post_round: p,
        };
        for bd in [8, 10] {
            assert_eq!(rounding(bd, false), r(3, 11, 0));
            assert_eq!(rounding(bd, true), r(3, 7, 4));
        }
        assert_eq!(rounding(12, false), r(5, 9, 0));
        assert_eq!(rounding(12, true), r(5, 7, 2));
    }

    #[test]
    fn scale_unscaled_luma_and_chroma() {
        // origX = 8 * 16 + 10 + 8 = 146, baseX = 138 << 14, startX = 138 * 64 + 32.
        // origY = 4 * 16 - 6 + 8 = 66, baseY = 58 << 14, startY = 58 * 64 + 32.
        let p = scale_mv((8, 4), [-3, 5], (0, 0), UNSCALED, UNSCALED);
        let want = Position {
            start_x: 8864,
            start_y: 3744,
            step_x: 1024,
            step_y: 1024,
        };
        assert_eq!(p, want);
        // 4:2:0 chroma: origX = 64 + (10 >> 1) + 8 = 77, origY = 32 + (-6 >> 1) + 8 = 37.
        let p = scale_mv((4, 2), [-3, 5], (1, 1), UNSCALED, UNSCALED);
        assert_eq!((p.start_x, p.start_y), (69 * 64 + 32, 29 * 64 + 32));
    }

    #[test]
    fn scale_scaled_reference() {
        // Twice the size: xScale 32768, origX 146, baseX = 146 * 32768 - (8 << 14) = 4653056.
        let p = scale_mv((8, 0), [0, 5], (0, 0), (128, 64), UNSCALED);
        assert_eq!((p.start_x, p.step_x, p.step_y), (18176 + 32, 2048, 2048));
        // 5 / 3: xScale = ((5 << 14) + 1) / 3 = 27307, stepX = Round2Signed(27307, 4) = 1707.
        // origX = -80 + 8 = -72, baseX = -72 * 27307 - (8 << 14) = -2097176,
        // Round2Signed(-2097176, 8) = -8192.
        let p = scale_mv((0, 0), [0, -40], (0, 0), (5, 3), (3, 3));
        assert_eq!((p.start_x, p.step_x, p.step_y), (-8192 + 32, 1707, 1024));
    }

    #[test]
    fn filter_choice() {
        assert_eq!(filter_index(EIGHTTAP, 8), 0);
        assert_eq!(filter_index(EIGHTTAP_SMOOTH, 8), 1);
        assert_eq!(filter_index(EIGHTTAP_SHARP, 8), 2);
        assert_eq!(filter_index(BILINEAR, 8), 3);
        assert_eq!(filter_index(EIGHTTAP, 4), 4);
        assert_eq!(filter_index(EIGHTTAP_SHARP, 2), 4);
        assert_eq!(filter_index(EIGHTTAP_SMOOTH, 4), 5);
        assert_eq!(filter_index(BILINEAR, 4), 3);
    }

    #[test]
    fn subpel_filters_table() {
        for (f, filter) in SUBPEL_FILTERS.iter().enumerate() {
            assert_eq!(filter[0], [0, 0, 0, 128, 0, 0, 0, 0]);
            for taps in filter {
                assert_eq!(taps.iter().sum::<i32>(), 128);
                assert!(taps.iter().all(|t| t & 1 == 0));
                if f >= 3 {
                    assert_eq!([taps[0], taps[1], taps[6], taps[7]], [0; 4]);
                }
            }
        }
        assert_eq!(SUBPEL_FILTERS[2][8], [-4, 12, -24, 80, 80, -24, 12, -4]);
        assert_eq!(SUBPEL_FILTERS[5][15], [0, 0, 2, 34, 62, 30, 0, 0]);
    }

    #[test]
    fn whole_sample_is_a_copy() {
        let px = plane(16, 16, |x, y| (x * 7 + y * 13) as u16);
        let (pos, r8) = (at((3, 5), (0, 0)), rounding(8, false));
        let want: Vec<i32> = (0..32)
            .map(|i| i32::from(px[(5 + i / 8) * 16 + 3 + i % 8]))
            .collect();
        for f in [EIGHTTAP, EIGHTTAP_SMOOTH, EIGHTTAP_SHARP, BILINEAR] {
            assert_eq!(predict(&px, 16, pos, (8, 4), [f, f], r8), want);
        }
    }

    #[test]
    fn horizontal_filter_and_four_taps() {
        // A column of 128 at x 8: with integer y, pred[ c ] is the tap that meets it.
        let px = plane(24, 8, |x, _| if x == 8 { 128 } else { 0 });
        let row = |x, frac, w, f| {
            let pos = at((x, 0), (frac, 0));
            predict(&px, 24, pos, (w, 1), [EIGHTTAP, f], rounding(8, false))
        };
        // w 8 at x 4, position 4/16: tap 7 - c of Subpel_Filters[ EIGHTTAP ][ 4 ].
        assert_eq!(row(4, 4, 8, EIGHTTAP), [0, 2, -10, 38, 110, -14, 2, 0]);
        // w 4 at x 6: taps 5 - c of the four tap filter 4, for EIGHTTAP and EIGHTTAP_SHARP.
        for f in [EIGHTTAP, EIGHTTAP_SHARP] {
            assert_eq!(row(6, 4, 4, f), [-8, 38, 110, -12]);
        }
        // Position 1/16: filter 5 for w 4, Subpel_Filters[ EIGHTTAP_SMOOTH ][ 1 ] for w 8.
        assert_eq!(row(6, 1, 4, EIGHTTAP_SMOOTH), [2, 34, 62, 30]);
        assert_eq!(row(6, 1, 8, EIGHTTAP_SMOOTH), [2, 34, 62, 28, 2, 0, 0, 0]);
    }

    #[test]
    fn vertical_filter_is_the_first_of_the_pair() {
        // A row of 128 at y 8, integer x: pred[ r ][ 0 ] is the tap that meets it.
        let px = plane(4, 24, |_, y| if y == 8 { 128 } else { 0 });
        let r8 = rounding(8, false);
        let col = |y, h| {
            let pos = at((0, y), (0, 4));
            let pred = predict(&px, 4, pos, (2, h), [EIGHTTAP_SHARP, BILINEAR], r8);
            pred.iter().step_by(2).copied().collect::<Vec<_>>()
        };
        assert_eq!(col(4, 8), [-2, 6, -14, 38, 116, -22, 10, -4]);
        assert_eq!(col(6, 4), [-8, 38, 110, -12]);
    }

    #[test]
    fn clamp_at_the_edges() {
        let px = plane(16, 8, |x, y| (10 + x + 20 * y) as u16);
        let r8 = rounding(8, false);
        // Left and top of the plane.
        let pred = predict(&px, 16, at((-5, -2), (0, 0)), (8, 1), [EIGHTTAP; 2], r8);
        assert_eq!(pred, [10, 10, 10, 10, 10, 10, 11, 12]);
        // lastX and lastY inside the stored plane (as intrabc gives them): reads stop there.
        let r = RefPlane {
            px: &px,
            stride: 16,
            last_x: 11,
            last_y: 2,
        };
        let mut pred = [0; 8];
        let mut tmp = vec![0; INTERMEDIATE_LEN];
        let pos = at((9, 2), (0, 0));
        block_inter_prediction(&r, pos, (4, 2), [BILINEAR; 2], r8, &mut pred, &mut tmp);
        assert_eq!(pred, [59, 60, 61, 61, 59, 60, 61, 61]);
    }

    #[test]
    fn scaled_steps() {
        // Twice the size, whole sample start: every other sample of every other row.
        let px = plane(32, 16, |x, y| (x + 40 * y) as u16);
        let pos = Position {
            step_x: 2048,
            step_y: 2048,
            ..at((1, 2), (0, 0))
        };
        let r10 = rounding(10, false);
        let want = [81, 83, 85, 87, 161, 163, 165, 167, 241, 243, 245, 247];
        let pred = predict(&px, 32, pos, (4, 3), [EIGHTTAP_SHARP; 2], r10);
        assert_eq!(pred, want);
        // xStep 1536 with bilinear on a ramp 4 x: positions 2, 3.5, 5 and 6.5.
        let px = plane(16, 4, |x, _| 4 * x as u16);
        let pos = Position {
            step_x: 1536,
            ..at((2, 0), (0, 0))
        };
        let pred = predict(&px, 16, pos, (4, 1), [BILINEAR; 2], rounding(8, false));
        assert_eq!(pred, [8, 14, 20, 26]);
    }

    #[test]
    fn rounding_by_bit_depth() {
        // Half sample bilinear: (a + b + 1) >> 1 in 8, 10 and 12 bits.
        for (bd, a, b) in [(8, 254, 255), (10, 1022, 1023), (12, 4094, 4095)] {
            let (pos, round) = (at((1, 0), (8, 0)), rounding(bd, false));
            let px = plane(4, 1, |x, _| if x == 1 { a } else { b });
            let pred = predict(&px, 4, pos, (1, 1), [BILINEAR; 2], round);
            assert_eq!(pred, [i32::from(b)]);
            let px = plane(4, 1, |x, _| if x == 1 { b } else { a });
            let pred = predict(&px, 4, pos, (1, 1), [BILINEAR; 2], round);
            assert_eq!(pred, [i32::from(b)]);
        }
        // A compound prediction keeps InterPostRound more bits: 16 v in 8 bits, 4 v in 12.
        let px = plane(2, 1, |_, _| 100);
        let pos = at((0, 0), (0, 0));
        let pred = predict(&px, 2, pos, (1, 1), [EIGHTTAP; 2], rounding(8, true));
        assert_eq!(pred, [1600]);
        let pred = predict(&px, 2, pos, (1, 1), [EIGHTTAP; 2], rounding(12, true));
        assert_eq!(pred, [400]);
    }

    #[test]
    fn compound_average_and_distance() {
        let post = rounding(8, true).post_round;
        // Round2( 16 * 101 + 16 * 50, 5 ) = 76 (75.5 rounds up).
        let mut p0 = [16 * 101];
        compound(&mut p0, &[16 * 50], None, post);
        assert_eq!(p0, [76]);
        // Round2( 9 * 1600 + 7 * 800, 8 ) = Round2( 20000, 8 ) = 78.
        let mut p0 = [1600];
        compound(&mut p0, &[800], Some([9, 7]), post);
        assert_eq!(p0, [78]);
        // 12 bits: post round 2; Round2( 4 * 4095 + 4 * 4094, 3 ) = 4095.
        let mut p0 = [4 * 4095];
        compound(&mut p0, &[4 * 4094], None, rounding(12, true).post_round);
        assert_eq!(p0, [4095]);
    }

    #[test]
    fn put_clips_at_a_tile_position() {
        let mut dst = vec![7u16; 6 * 3];
        put_pred(&mut dst, 6, (3, 1), (2, 2), &[-5, 300, 128, 255], 8);
        assert_eq!(&dst[6..12], [7, 7, 7, 0, 255, 7]);
        assert_eq!(&dst[12..18], [7, 7, 7, 128, 255, 7]);
        put_pred(&mut dst, 6, (3, 1), (2, 2), &[1100, 1023, 1024, -1], 10);
        assert_eq!(&dst[9..11], [1023, 1023]);
        assert_eq!(&dst[15..17], [1023, 0]);
        // A block that does not fit writes nothing.
        let before = dst.clone();
        put_pred(&mut dst, 6, (5, 2), (2, 1), &[1, 1], 8);
        assert_eq!(dst, before);
    }

    #[test]
    fn non_zero_tile_origin() {
        // A block at x 8 of a tile whose origin is x 64 of the frame: the scaling takes the frame
        // position 72 and the write takes the tile position 8. With a reference twice the size,
        // the sample centre 72.5 maps to 145, so the top-left corner is at 144.5.
        let px = plane(256, 16, |x, _| x as u16);
        let pos = scale_mv((72, 0), [0, 0], (0, 0), (256, 16), (128, 8));
        assert_eq!((pos.start_x, pos.start_y), (148000, 544));
        let pred = predict(&px, 256, pos, (4, 2), [BILINEAR; 2], rounding(10, false));
        let mut tile = vec![0u16; 64 * 4];
        put_pred(&mut tile, 64, (8, 1), (4, 2), &pred, 10);
        assert_eq!(&tile[64 + 8..64 + 12], [145, 147, 149, 151]);
        assert_eq!(&tile[128 + 8..128 + 12], [145, 147, 149, 151]);
        // The tile position would give the corner at 16.5 instead.
        let local = scale_mv((8, 0), [0, 0], (0, 0), (256, 16), (128, 8));
        assert_eq!(local.start_x, 16 * 1024 + 512 + 32);
    }

    #[test]
    fn rejected_inputs_write_nothing() {
        let px = plane(8, 8, |_, _| 1);
        let r = RefPlane {
            px: &px,
            stride: 8,
            last_x: 7,
            last_y: 8,
        };
        let mut pred = [5; 4];
        let mut tmp = vec![0; INTERMEDIATE_LEN];
        let (pos, round) = (at((0, 0), (0, 0)), rounding(8, false));
        // lastY outside the plane.
        block_inter_prediction(&r, pos, (2, 2), [EIGHTTAP; 2], round, &mut pred, &mut tmp);
        assert_eq!(pred, [5; 4]);
        // intermediateHeight * w is 18.
        let r = RefPlane { last_y: 7, ..r };
        let mut few = [0; 17];
        block_inter_prediction(&r, pos, (2, 2), [EIGHTTAP; 2], round, &mut pred, &mut few);
        assert_eq!(pred, [5; 4]);
        // A step above 2048.
        let far = Position {
            step_x: 4096,
            ..pos
        };
        block_inter_prediction(&r, far, (2, 2), [EIGHTTAP; 2], round, &mut pred, &mut tmp);
        assert_eq!(pred, [5; 4]);
        block_inter_prediction(&r, pos, (2, 2), [EIGHTTAP; 2], round, &mut pred, &mut tmp);
        assert_eq!(pred, [1; 4]);
    }

    #[test]
    fn intermediate_len_fits_the_largest_block() {
        // intermediateHeight = ((127 * 2048 + 1023) >> 10) + 8 = 262.
        assert_eq!(INTERMEDIATE_LEN, 262 * 128);
        let px = plane(8, 8, |_, _| 9);
        let pos = Position {
            step_x: MAX_STEP,
            step_y: MAX_STEP,
            ..at((-100, -100), (3, 5))
        };
        let r8 = rounding(8, false);
        let pred = predict(&px, 8, pos, (128, 128), [EIGHTTAP_SHARP; 2], r8);
        assert!(pred.iter().all(|&p| p == 9));
    }

    #[test]
    fn distance_weights_table() {
        // A zero distance: Quant_Dist_Lookup[ 3 ], by order = d0 <= d1 (d0 is dist[ 1 ]).
        assert_eq!(distance_weights([0, 2]), [13, 3]);
        assert_eq!(distance_weights([2, 0]), [3, 13]);
        // Equal distances: order 1, 1 * 3 > 1 * 2 at i 0.
        assert_eq!(distance_weights([1, -1]), [7, 9]);
        // d0 2, d1 1: order 0, 2 * 2 < 1 * 3 fails, 2 * 2 < 1 * 5 holds at i 1.
        assert_eq!(distance_weights([1, 2]), [11, 5]);
        // d0 3, d1 1: order 0, 3 * 2 < 1 * 7 at i 2.
        assert_eq!(distance_weights([-1, 3]), [12, 4]);
        // d0 4, d1 1: no i below 3 breaks.
        assert_eq!(distance_weights([1, 4]), [13, 3]);
        assert_eq!(distance_weights([4, 1]), [3, 13]);
        // Distances clip to MAX_FRAME_DISTANCE: d0 1, d1 31, no i below 3 breaks.
        assert_eq!(distance_weights([i32::MIN, 1]), [3, 13]);
        assert_eq!(QUANT_DIST_WEIGHT[3], [1, 31]);
    }
}
