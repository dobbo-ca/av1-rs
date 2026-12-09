//! Quantization of the forward transform output to the levels of `Quant[ ]` that the
//! coefficient syntax codes: the inverse of the dequantization of spec 7.12.3
//! (`crate::recon::Dequant`, flat quantizer matrix) with a dead-zone rounding offset.

use crate::recon::dq_shift;

/// The rounding offset of intra blocks in 1/256 of the quantizer: about 1/3 (a dead zone
/// below 2/3 of a step).
const ROUND_INTRA_Q8: i64 = 85;

/// `floor( n / q )` for `0 <= n < 2^34` as a multiply and a shift: `( q, m, k )` with
/// `k = 34 + ceil( log2 q )` and `m = ceil( 2^k / q )` (at most `2^35`). Exact: `m q = 2^k + e`
/// with `0 <= e < q <= 2^( k - 34 )`, so `n m / 2^k = n / q + n e / ( q 2^k )`, and the second
/// term is below `2^34 2^( k - 34 ) / ( q 2^k ) <= 1 / q`, which never carries `n / q` past the
/// next integer.
#[derive(Clone, Copy)]
struct Recip {
    m: u64,
    k: u32,
}

impl Recip {
    /// For `q >= 1`.
    fn new(q: u64) -> Recip {
        let k = 34 + (64 - q.saturating_sub(1).leading_zeros());
        let m = (1u128 << k).div_ceil(u128::from(q.max(1)));
        Recip {
            m: u64::try_from(m).unwrap_or(u64::MAX),
            k,
        }
    }

    fn div(self, n: u64) -> u64 {
        ((u128::from(n) * u128::from(self.m)) >> self.k) as u64
    }
}

/// Quantizes the `Dequant`-domain values `coefs` (layout of `Quant[ ]`, see
/// `crate::enc::fdct::forward`) of a transform block of size `tx_sz` with the quantizers
/// `dc_q` (position 0) and `ac_q`, so that `Dequant` of each level is near its value:
/// `level = ( |c| << dqShift + offset ) / q`, which is 0 (no division) when
/// `|c| << dqShift < q - offset`, the division done by [`Recip`]: `|c| << dqShift <= 2^33` and `offset < q < 2^31`.
/// Writes every position of `scan` in `out` and returns `eob`, one past the scan index of the
/// last nonzero level (0 when all are zero). Positions outside `coefs` or `out` are skipped.
pub(crate) fn quantize(
    coefs: &[i32],
    out: &mut [i32],
    dc_q: i32,
    ac_q: i32,
    tx_sz: usize,
    scan: &[u16],
) -> usize {
    let shift = dq_shift(tx_sz);
    // ( offset, quantizer, reciprocal ) of `dc_q` and `ac_q`.
    let rq = |q: i32| {
        let q = i64::from(q).max(1);
        ((q * ROUND_INTRA_Q8) >> 8, q, Recip::new(q.unsigned_abs()))
    };
    let (dc, ac) = (rq(dc_q), rq(ac_q));
    let mut eob = 0;
    for (c, &pos) in scan.iter().enumerate() {
        let pos = usize::from(pos);
        let (Some(&v), Some(o)) = (coefs.get(pos), out.get_mut(pos)) else {
            continue;
        };
        let (off, q, r) = if pos == 0 { dc } else { ac };
        let a = i64::from(v).abs() << shift;
        // Most levels are 0: the dead zone `a + off < q` needs no multiply.
        if a < q - off {
            *o = 0;
            continue;
        }
        let level = r.div((a + off).unsigned_abs()) as i64;
        *o = (if v < 0 { -level } else { level }) as i32;
        if level != 0 {
            eob = c + 1;
        }
    }
    eob
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::consts::{TX_4X4, TX_32X32, TX_64X64};
    use crate::scan::get_scan;

    /// The reciprocal equals the division at both sides of every step, near the top of the
    /// range, for every quantizer up to 2^15 (the tables stop at 29247) and large ones.
    #[test]
    fn recip_is_exact() {
        const TOP: u64 = (1 << 34) - 1;
        let qs = (1..=1u64 << 15).chain([65_537, 1 << 20, 999_983, (1 << 31) - 1]);
        for q in qs {
            let r = Recip::new(q);
            let mut ns = vec![
                0,
                1,
                TOP,
                TOP - 1,
                TOP - TOP % q,
                (TOP - TOP % q).saturating_sub(1),
            ];
            for j in [1, 2, 3, 7, 255, 4096, 65_535] {
                let n = j * q;
                if n <= TOP {
                    ns.extend([n - 1, n, n + 1]);
                }
            }
            for n in ns {
                assert_eq!(r.div(n), n / q, "q {q} n {n}");
            }
        }
    }

    /// The old quantizer, with a division for each level.
    fn reference(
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
            let q = i64::from(if pos == 0 { dc_q } else { ac_q }).max(1);
            let v = coefs[pos];
            let a = i64::from(v).abs() << shift;
            let level = (a + ((q * ROUND_INTRA_Q8) >> 8)) / q;
            out[pos] = (if v < 0 { -level } else { level }) as i32;
            if level != 0 {
                eob = c + 1;
            }
        }
        eob
    }

    #[test]
    fn matches_division() {
        let mut s = 0x9e37_79b9u32;
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s
        };
        // dqShift 0, 1 and 2.
        for tx_sz in [TX_4X4, TX_32X32, TX_64X64] {
            let scan = get_scan(tx_sz, 0);
            let n = scan.len();
            let check = |coefs: &[i32], dc_q: i32, ac_q: i32| {
                let (mut got, mut want) = (vec![7; n], vec![7; n]);
                let e = quantize(coefs, &mut got, dc_q, ac_q, tx_sz, scan);
                assert_eq!(e, reference(coefs, &mut want, dc_q, ac_q, tx_sz, scan));
                assert_eq!(got, want, "tx_sz {tx_sz} dc_q {dc_q} ac_q {ac_q}");
            };
            let edges: Vec<i32> = (0..n)
                .map(|i| [i32::MIN, i32::MAX, -1, 0, 1][i % 5])
                .collect();
            for (dc_q, ac_q) in [(0, -7), (1, 1), (i32::MAX, 29_247), (i32::MIN, 1)] {
                check(&edges, dc_q, ac_q);
            }
            for round in 0..400 {
                let (dc_q, ac_q) = ((next() % 30_000) as i32 - 2, (next() % 30_000) as i32 - 2);
                let coefs: Vec<i32> = (0..n)
                    .map(|_| match round % 3 {
                        0 => (next() % 64) as i32 - 32,
                        1 => (next() % 600_000) as i32 - 300_000,
                        _ => next() as i32,
                    })
                    .collect();
                check(&coefs, dc_q, ac_q);
            }
        }
    }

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
