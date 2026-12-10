//! Quantization of the forward transform output to the levels of `Quant[ ]` that the
//! coefficient syntax codes: the inverse of the dequantization of spec 7.12.3
//! (`crate::recon::Dequant`, flat quantizer matrix) with a dead-zone rounding offset.

use crate::recon::dq_shift;

/// The rounding offset of intra blocks in 1/256 of the quantizer: about 1/3 (a dead zone
/// below 2/3 of a step).
pub(crate) const ROUND_INTRA_Q8: i64 = 85;

/// Quantizes the `Dequant`-domain values `coefs` (layout of `Quant[ ]`, see
/// `crate::enc::fdct::forward`) of a transform block of size `tx_sz` with the quantizers
/// `dc_q` (position 0) and `ac_q`, so that `Dequant` of each level is near its value:
/// `level = ( |c| << dqShift + offset ) / q`, which is 0 (no division) when
/// `|c| << dqShift < q - offset`. Writes every position of `scan` in `out` and
/// returns `eob`, one past the scan index of the last nonzero level (0 when all are zero).
/// Positions outside `coefs` or `out` are skipped.
pub(crate) fn quantize(
    coefs: &[i32],
    out: &mut [i32],
    dc_q: i32,
    ac_q: i32,
    tx_sz: usize,
    scan: &[u16],
) -> usize {
    let shift = dq_shift(tx_sz);
    let mut eob = 0;
    for (c, &pos) in scan.iter().enumerate() {
        let pos = usize::from(pos);
        let (Some(&v), Some(o)) = (coefs.get(pos), out.get_mut(pos)) else {
            continue;
        };
        let q = i64::from(if pos == 0 { dc_q } else { ac_q }).max(1);
        let a = i64::from(v).abs() << shift;
        let off = (q * ROUND_INTRA_Q8) >> 8;
        // The level is 0 exactly when `a + off < q`: no division then.
        if a < q - off {
            *o = 0;
            continue;
        }
        let level = (a + off) / q;
        *o = (if v < 0 { -level } else { level }) as i32;
        if level != 0 {
            eob = c + 1;
        }
    }
    eob
}

/// The error of the level magnitude `k` for `a = |c| << dqShift` at the quantizer `q`, in the
/// domain of `a`: `a` minus the `Dequant` of `k` (flat matrix) shifted back up. The clamp of
/// `Dequant` to `2^( 7 + BitDepth )` is left out.
pub(crate) fn dq_err(a: i64, q: i64, k: u32, shift: u32) -> u64 {
    let dq = (i64::from(k).saturating_mul(q) & 0xFF_FFFF) >> shift << shift;
    a.abs_diff(dq)
}

/// The squared error of the levels `out` against the values `coefs` (as [`quantize`] takes
/// them) over the positions of `scan`, in the domain of `|c| << dqShift`. The squared error of
/// the reconstruction in samples is about 1/64 of it for every transform size (the scale of the
/// inverse transform, see `crate::enc::fdct`). Positions outside `coefs` or `out` are skipped.
pub(crate) fn tdist(
    coefs: &[i32],
    out: &[i32],
    dc_q: i32,
    ac_q: i32,
    tx_sz: usize,
    scan: &[u16],
) -> u64 {
    let shift = dq_shift(tx_sz);
    scan.iter().fold(0u64, |sum, &pos| {
        let pos = usize::from(pos);
        let (Some(&v), Some(&k)) = (coefs.get(pos), out.get(pos)) else {
            return sum;
        };
        let q = i64::from(if pos == 0 { dc_q } else { ac_q }).max(1);
        let e = dq_err(i64::from(v).abs() << shift, q, k.unsigned_abs(), shift);
        sum.saturating_add(e.saturating_mul(e))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::consts::{TX_4X4, TX_32X32};
    use crate::scan::get_scan;

    #[test]
    fn dead_zone_and_eob() {
        let scan = get_scan(TX_4X4, 0);
        let mut coefs = [0i32; 16];
        // q = 30, offset 9: 19 is in the dead zone (below 30 - 9), 21 is not; -55 gives -2.
        coefs[usize::from(scan[0])] = 21;
        coefs[usize::from(scan[3])] = -55;
        coefs[usize::from(scan[7])] = 19;
        let mut out = [7i32; 16];
        let eob = quantize(&coefs, &mut out, 30, 30, TX_4X4, scan);
        assert_eq!(eob, 4);
        assert_eq!(out[usize::from(scan[0])], 1);
        assert_eq!(out[usize::from(scan[3])], -2);
        assert_eq!(out.iter().filter(|&&v| v != 0).count(), 2);
        assert_eq!(quantize(&[0; 16], &mut out, 30, 30, TX_4X4, scan), 0);
        // TX_32X32 dequantizes with a shift of 1: 15 at q = 30 is one step.
        let scan = get_scan(TX_32X32, 0);
        let mut coefs = vec![0i32; 1024];
        coefs[0] = 15;
        let mut out = vec![0i32; 1024];
        assert_eq!(quantize(&coefs, &mut out, 30, 30, TX_32X32, scan), 1);
        assert_eq!(out[0], 1);
    }
}
