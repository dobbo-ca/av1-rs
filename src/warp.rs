//! Warped motion: spec 7.11.3.8 warp estimation, 7.11.3.6 setup shear, 7.11.3.7 resolve divisor
//! and 7.11.3.5 block warp, for local warp (`LocalWarpParams`) and global motion (`gm_params`).
//!
//! Free functions on plain arguments, like `src/mc.rs`. The positions they take (the block's
//! mode info position for the warp estimation, the block's top-left sample for the block warp)
//! are in the frame, not in a tile's planes (docs/inter-decode.md, sections 3.6 and 3.11).

// The inter prediction of a block (src/intrabc.rs) calls the setup shear and the block warp in
// every build; the warp estimation reads the samples of 7.10.4, which only the hidden feature
// `unstable-inter` builds.
#![cfg_attr(not(feature = "unstable-inter"), allow(dead_code))]

use crate::consts::{
    DIV_LUT, DIV_LUT_BITS, DIV_LUT_PREC_BITS, LEAST_SQUARES_SAMPLES_MAX, LS_MV_MAX, MAX_SB_SIZE,
    WARP_PARAM_REDUCE_BITS, WARPED_FILTERS, WARPEDDIFF_PREC_BITS, WARPEDMODEL_NONDIAGAFFINE_CLAMP,
    WARPEDMODEL_PREC_BITS, WARPEDMODEL_TRANS_CLAMP, WARPEDPIXEL_PREC_SHIFTS,
};
use crate::mc::{RefPlane, Rounding};
use crate::predict::round2;
use crate::tables::{NUM_4X4_BLOCKS_HIGH, NUM_4X4_BLOCKS_WIDE};

/// A bound on the sample offsets of [`warp_estimation`], in 1/8 luma sample: the samples of
/// 7.10.4 are the centres of neighbours, within 128 luma samples (1024) of the block's centre.
/// Below it the sums and the determinant fit in `i64`.
const LS_OFFSET_MAX: i64 = 1 << 14;

/// `Round2Signed( x, n )` for the products of the divisions.
fn round2_signed(x: i128, n: usize) -> i128 {
    let r = (x.abs() + ((1i128 << n) >> 1)) >> n;
    if x >= 0 { r } else { -r }
}

/// Spec 7.11.3.7 resolve divisor process: `( divShift, divFactor )` for `d`, or `None` when `d`
/// is 0 (the spec never resolves 0).
pub(crate) fn resolve_divisor(d: i64) -> Option<(usize, i64)> {
    let a = d.unsigned_abs();
    let n = a.checked_ilog2()? as usize;
    let e = a - (1 << n);
    // f is at most 256: e is below 2^n.
    let f = if n > DIV_LUT_BITS {
        (e + (1 << (n - DIV_LUT_BITS - 1))) >> (n - DIV_LUT_BITS)
    } else {
        e << (DIV_LUT_BITS - n)
    };
    let factor = i64::from(DIV_LUT[f as usize]);
    Some((n + DIV_LUT_PREC_BITS, if d < 0 { -factor } else { factor }))
}

/// Spec 7.11.3.6 setup shear process: `[ alpha, beta, gamma, delta ]` of `params`, or `None`
/// when `warpValid` is 0 (or `params[ 2 ]` is 0, which has no divisor).
pub(crate) fn setup_shear(params: &[i32; 6]) -> Option<[i32; 4]> {
    let (shift, factor) = resolve_divisor(i64::from(params[2]))?;
    let p = params.map(i128::from);
    let factor = i128::from(factor);
    let one = 1i128 << WARPEDMODEL_PREC_BITS;
    let clip = |v: i128| v.clamp(-32768, 32767);
    // The products are below 2^77: the parameters are i32 and the factor at most 2^14.
    let alpha0 = clip(p[2] - one);
    let beta0 = clip(p[3]);
    let v = p[4] << WARPEDMODEL_PREC_BITS;
    let gamma0 = clip(round2_signed(v * factor, shift));
    let w = p[3] * p[4];
    let delta0 = clip(p[5] - round2_signed(w * factor, shift) - one);
    let reduce = |v: i128| round2_signed(v, WARP_PARAM_REDUCE_BITS) << WARP_PARAM_REDUCE_BITS;
    let [alpha, beta, gamma, delta] = [alpha0, beta0, gamma0, delta0].map(reduce);
    if 4 * alpha.abs() + 7 * beta.abs() >= one || 4 * gamma.abs() + 4 * delta.abs() >= one {
        return None;
    }
    Some([alpha, beta, gamma, delta].map(|v| v as i32))
}

/// `ls_product( a, b )` of 7.11.3.8.
fn ls_product(a: i64, b: i64) -> i64 {
    ((a * b) >> 2) + (a + b)
}

/// Spec 7.11.3.8 warp estimation process: `LocalWarpParams` from the `CandList` `samples` of
/// 7.10.4 (`NumSamples` of them, at most 8 are read) for a block of `mi_size` at mode info
/// `(mi_row, mi_col)` of the frame with `Mv[ 0 ]` equal to `mv` (`[ row, col ]`), or `None` when
/// `LocalValid` is 0. A sample used by the fit with an offset of [`LS_OFFSET_MAX`] or more from
/// the block's centre, which 7.10.4 never gives, also gives `None`.
pub(crate) fn warp_estimation(
    samples: &[[i32; 4]],
    (mi_row, mi_col): (usize, usize),
    mi_size: usize,
    mv: [i32; 2],
) -> Option<[i32; 6]> {
    let mid_y = (mi_row * 4 + NUM_4X4_BLOCKS_HIGH[mi_size] * 2 - 1) as i64;
    let mid_x = (mi_col * 4 + NUM_4X4_BLOCKS_WIDE[mi_size] * 2 - 1) as i64;
    let (suy, sux) = (mid_y * 8, mid_x * 8);
    let (duy, dux) = (suy + i64::from(mv[0]), sux + i64::from(mv[1]));
    // [ A[ 0 ][ 0 ], A[ 0 ][ 1 ], A[ 1 ][ 1 ] ], Bx and By.
    let (mut a, mut bx, mut by) = ([0i64; 3], [0i64; 2], [0i64; 2]);
    for c in samples.iter().take(LEAST_SQUARES_SAMPLES_MAX) {
        let sy = i64::from(c[0]) - suy;
        let sx = i64::from(c[1]) - sux;
        let dy = i64::from(c[2]) - duy;
        let dx = i64::from(c[3]) - dux;
        let max = LS_MV_MAX as i64;
        if (sx - dx).abs() < max && (sy - dy).abs() < max {
            if sx.abs().max(sy.abs()) >= LS_OFFSET_MAX {
                return None;
            }
            a[0] += ls_product(sx, sx) + 8;
            a[1] += ls_product(sx, sy) + 4;
            a[2] += ls_product(sy, sy) + 8;
            bx[0] += ls_product(sx, dx) + 8;
            bx[1] += ls_product(sy, dx) + 4;
            by[0] += ls_product(sx, dy) + 4;
            by[1] += ls_product(sy, dy) + 8;
        }
    }
    // Each sum is below 2^30, so det and the products below are below 2^61.
    let det = a[0] * a[2] - a[1] * a[1];
    let (shift, factor) = resolve_divisor(det)?;
    let (shift, factor) = match shift.checked_sub(WARPEDMODEL_PREC_BITS) {
        Some(s) => (s, factor),
        None => (0, factor << (WARPEDMODEL_PREC_BITS - shift)),
    };
    let one = 1i64 << WARPEDMODEL_PREC_BITS;
    let clamp = WARPEDMODEL_NONDIAGAFFINE_CLAMP as i64;
    let div = |v: i64, lo: i64, hi: i64| {
        let q = round2_signed(i128::from(v) * i128::from(factor), shift);
        q.clamp(lo.into(), hi.into()) as i64
    };
    let diag = |v| div(v, one - clamp + 1, one + clamp - 1);
    let nondiag = |v| div(v, 1 - clamp, clamp - 1);
    let p2 = diag(a[2] * bx[0] - a[1] * bx[1]);
    let p3 = nondiag(-a[1] * bx[0] + a[0] * bx[1]);
    let p4 = nondiag(a[2] * by[0] - a[1] * by[1]);
    let p5 = diag(-a[1] * by[0] + a[0] * by[1]);
    let unit = 1i64 << (WARPEDMODEL_PREC_BITS - 3);
    let vx = i64::from(mv[1]) * unit - (mid_x * (p2 - one) + mid_y * p3);
    let vy = i64::from(mv[0]) * unit - (mid_x * p4 + mid_y * (p5 - one));
    let trans = WARPEDMODEL_TRANS_CLAMP as i64;
    let [p0, p1] = [vx, vy].map(|v| v.clamp(-trans, trans - 1));
    Some([p0, p1, p2, p3, p4, p5].map(|v| v as i32))
}

/// The `Warped_Filters` row of the position `s` (7.11.3.5). With the shear check passed, `s` is
/// within `( -2^16, 2^17 )`, so the row is within `0..=192`.
fn warp_taps(s: i64) -> &'static [i32; 8] {
    let offs = (s + (1 << (WARPEDDIFF_PREC_BITS - 1))) >> WARPEDDIFF_PREC_BITS;
    &WARPED_FILTERS[(offs + WARPEDPIXEL_PREC_SHIFTS as i64) as usize]
}

/// Spec 7.11.3.5 block warp process for every 8x8 of a `w x h` block (the `i8`, `j8` loop of
/// 7.11.3.1): writes the prediction `pred` (row stride `w`) from `r` with the model `params`
/// (`LocalWarpParams`, or `gm_params[ RefFrame[ refList ] ]`). `(x, y)` is the block's top-left
/// sample in the frame's plane (not in a tile's planes) and `(sub_x, sub_y)` the subsampling of
/// the plane (0 for luma).
///
/// Nothing is written when `params` fails the shear check (7.11.3.1 does not warp then), `w` or
/// `h` is 0 or above 128, `pred` is too short, or `last_x` / `last_y` are outside `r.px`.
pub(crate) fn block_warp(
    r: &RefPlane,
    params: &[i32; 6],
    (x, y): (usize, usize),
    (sub_x, sub_y): (usize, usize),
    (w, h): (usize, usize),
    round: Rounding,
    pred: &mut [i32],
) {
    let Some(shear) = setup_shear(params) else {
        return;
    };
    if w == 0
        || h == 0
        || w > MAX_SB_SIZE
        || h > MAX_SB_SIZE
        || pred.len() < w * h
        || r.last_x >= r.stride
        || r.last_y >= r.px.len() / r.stride
    {
        return;
    }
    let [alpha, beta, gamma, delta] = shear.map(i64::from);
    let p = params.map(i64::from);
    let (last_x, last_y) = (r.last_x as i64, r.last_y as i64);
    let mask = (1i64 << WARPEDMODEL_PREC_BITS) - 1;
    let mut intermediate = [[0i32; 8]; 15];
    for i8 in 0..h.div_ceil(8) {
        for j8 in 0..w.div_ceil(8) {
            let src_x = ((x + j8 * 8 + 4) << sub_x) as i64;
            let src_y = ((y + i8 * 8 + 4) << sub_y) as i64;
            let x4 = (p[2] * src_x + p[3] * src_y + p[0]) >> sub_x;
            let y4 = (p[4] * src_x + p[5] * src_y + p[1]) >> sub_y;
            let (ix4, sx4) = (x4 >> WARPEDMODEL_PREC_BITS, x4 & mask);
            let (iy4, sy4) = (y4 >> WARPEDMODEL_PREC_BITS, y4 & mask);
            for (i1, row) in (-7..8).zip(intermediate.iter_mut()) {
                let ref_y = (iy4 + i1).clamp(0, last_y) as usize;
                let src = &r.px[ref_y * r.stride..][..r.stride];
                for (i2, o) in (-4..4).zip(row.iter_mut()) {
                    let taps = warp_taps(sx4 + alpha * i2 + beta * i1);
                    let mut s = 0;
                    for (i3, &f) in (0..).zip(taps) {
                        let ref_x = (ix4 + i2 - 3 + i3).clamp(0, last_x) as usize;
                        s += f * i32::from(src[ref_x]);
                    }
                    *o = round2(s, round.round0);
                }
            }
            let cols = (w - j8 * 8).min(8);
            let rows = pred[i8 * 8 * w..].chunks_mut(w).take((h - i8 * 8).min(8));
            for (i1, out) in (-4..).zip(rows) {
                for (i2, o) in (-4..).zip(&mut out[j8 * 8..][..cols]) {
                    let taps = warp_taps(sy4 + gamma * i2 + delta * i1);
                    let mut s = 0;
                    for (i3, &f) in taps.iter().enumerate() {
                        s += f * intermediate[(i1 + 4) as usize + i3][(i2 + 4) as usize];
                    }
                    *o = round2(s, round.round1);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::consts::BLOCK_8X8;
    use crate::mc::rounding;

    #[test]
    fn tables() {
        for (i, &v) in DIV_LUT.iter().enumerate() {
            let d = 256 + i as i32;
            assert_eq!(v, ((1 << 22) + d / 2) / d, "Div_Lut[ {i} ]");
        }
        for row in &WARPED_FILTERS {
            assert_eq!(row.iter().sum::<i32>(), 128);
        }
        assert_eq!(WARPED_FILTERS[0], [0, 0, 127, 1, 0, 0, 0, 0]);
        assert_eq!(WARPED_FILTERS[96], [-2, 8, -21, 79, 79, -21, 8, -2]);
        assert_eq!(WARPED_FILTERS[192], [0, 0, 0, 0, 2, 127, -1, 0]);
    }

    #[test]
    fn resolve_divisor_values() {
        assert_eq!(resolve_divisor(0), None);
        assert_eq!(resolve_divisor(1), Some((14, 16384)));
        assert_eq!(resolve_divisor(-1), Some((14, -16384)));
        // n = 1, f = 1 << 7.
        assert_eq!(resolve_divisor(3), Some((15, 10923)));
        // n = 16, f = Round2( 1000, 8 ) = 4.
        assert_eq!(resolve_divisor(66536), Some((30, 16132)));
        // The extremes: f = 0 and f = 256.
        assert_eq!(resolve_divisor(i64::MIN), Some((77, -16384)));
        assert_eq!(resolve_divisor(i64::MAX), Some((76, 8192)));
    }

    #[test]
    fn setup_shear_valid_and_invalid() {
        let one = 1 << 16;
        assert_eq!(setup_shear(&[0, 0, one, 0, 0, one]), Some([0; 4]));
        // alpha0 1000, beta0 500, gamma0 Round2Signed( -500 << 16 * 16132, 30 ) = -492,
        // delta0 1004 - 1000 + 4 (with Round2Signed( -250000 * 16132, 30 ) = -4).
        let p = [0, 0, one + 1000, 500, -500, one + 1000];
        assert_eq!(setup_shear(&p), Some([1024, 512, -512, 1024]));
        // 4 * Abs( alpha ) reaches 1 << 16.
        assert_eq!(setup_shear(&[0, 0, one + 16384, 0, 0, one]), None);
        // 4 * Abs( gamma ) + 4 * Abs( delta ) reaches it.
        assert_eq!(setup_shear(&[0, 0, one, 0, 8192, one + 8192]), None);
        assert_eq!(setup_shear(&[0, 0, 0, 0, 0, one]), None);
    }

    #[test]
    fn warp_estimation_from_samples() {
        // An 8x8 block at mode info (2, 2): midY = midX = 11. Its above, left and top-left 8x8
        // neighbours move with the block (`[ row, col ]` of 1 and 2 samples), so dx = sx and
        // dy = sy: A[ 0 ][ 0 ] = A[ 1 ][ 1 ] = Bx[ 0 ] = By[ 1 ] = 1816 and A[ 0 ][ 1 ] = Bx[ 1 ]
        // = By[ 0 ] = 780, det 2689456 (n 21, f 72, Div_Lut 12788, divShift 19 after the
        // WARPEDMODEL_PREC_BITS), so LocalWarpParams[ 2 ] = [ 5 ] = Round2Signed( det * 12788,
        // 19 ) = 65599 and [ 0 ] = 16 * 8192 - 11 * 63, [ 1 ] = 8 * 8192 - 11 * 63.
        let mv = [8, 16];
        let cand = |row: i32, col: i32| [row * 8, col * 8, row * 8 + mv[0], col * 8 + mv[1]];
        let mut samples = vec![cand(3, 11), cand(11, 3), cand(3, 3)];
        let want = Some([130379, 64843, 65599, 0, 0, 65599]);
        assert_eq!(warp_estimation(&samples, (2, 2), BLOCK_8X8, mv), want);
        // A sample whose MV differs by LS_MV_MAX is left out.
        let mut far = cand(3, 11);
        far[3] += 256;
        samples.push(far);
        assert_eq!(warp_estimation(&samples, (2, 2), BLOCK_8X8, mv), want);
        assert_eq!(warp_estimation(&[], (2, 2), BLOCK_8X8, mv), None);
        let out = [[1 << 20, 0, (1 << 20) + 8, 16]];
        assert_eq!(warp_estimation(&out, (2, 2), BLOCK_8X8, mv), None);
    }

    /// A 32x32 plane with the sample `4 * ( x + y )` at `( x, y )`.
    fn ramp() -> Vec<u16> {
        (0..1024).map(|i| 4 * (i % 32 + i / 32) as u16).collect()
    }

    #[test]
    fn block_warp_samples() {
        let px = ramp();
        let r = RefPlane {
            px: &px,
            stride: 32,
            last_x: 31,
            last_y: 31,
        };
        let round = rounding(8, false);
        let one = 1 << 16;
        // The identity: Warped_Filters[ 64 ] ( 127, 1 at taps 3 and 4 ) both ways gives
        // Round2( 4 * 128 * ( x + y ) + 8, 3 ) = 64 * ( x + y ) + 1, then
        // Round2( 8192 * ( x + y ) + 192, 11 ) = 4 * ( x + y ): the reference itself, for luma
        // and for a subsampled plane.
        let id = [0, 0, one, 0, 0, one];
        for sub in [(0, 0), (1, 1)] {
            let mut pred = vec![0; 256];
            block_warp(&r, &id, (8, 8), sub, (16, 16), round, &mut pred);
            for (i, row) in pred.chunks(16).enumerate() {
                for (j, &v) in row.iter().enumerate() {
                    assert_eq!(v, i32::from(px[(8 + i) * 32 + 8 + j]), "{sub:?} {i} {j}");
                }
            }
        }
        // Half a sample right and down: Warped_Filters[ 96 ] (Sum of f[ t ] * ( t - 3 ) is 64)
        // both ways gives 64 * ( x + y ) + 32, then Round2( 8192 * ( x + y ) + 8192, 11 ).
        let mut pred = vec![0; 256];
        let half = [1 << 15, 1 << 15, one, 0, 0, one];
        block_warp(&r, &half, (8, 8), (0, 0), (16, 16), round, &mut pred);
        for (i, row) in pred.chunks(16).enumerate() {
            for (j, &v) in row.iter().enumerate() {
                assert_eq!(v, 4 * (16 + i + j) as i32 + 4, "{i} {j}");
            }
        }
        // A model that fails the shear check writes nothing.
        let bad = [0, 0, 2 * one, 0, 0, one];
        let mut pred = vec![-1; 64];
        block_warp(&r, &bad, (8, 8), (0, 0), (8, 8), round, &mut pred);
        assert!(pred.iter().all(|&v| v == -1));
    }
}
