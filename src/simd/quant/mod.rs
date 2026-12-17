//! Kernel family `quant`: the dead-zone quantizer of the encoder (`enc::quantize::quantize`)
//! and the dequantization of its reconstruction (`recon::Dequant`, no quantizer matrix), which
//! `aarch64` also runs as scalar. `quantize` has a NEON kernel (4 lanes, `vdivq_f32` and
//! `vcvtq_s32_f32` for the same exact `f32` division; the scan length must be a multiple of 4
//! and `eob` is read from the nonzero levels written, equal to the AVX2 mask); `dequant` has
//! none.
//!
//! `quantize` (AVX2) runs `0..scan.len()` in raster order, 8 `i32` lanes at a time, which
//! writes the positions of the scan since a scan table is a permutation of `0..len` (tested
//! for every table in `scan`; the caller passes `get_scan`):
//! - `|c|` is `vpabsd` read as `u32` (`i32::MIN` is `2^31`). A level is nonzero exactly when
//!   `|c| << shift >= q - offset`, that is `|c| >= t = ceil( ( q - offset ) / 2^shift )`.
//!   `eob` comes from this mask, not from the levels written.
//! - The level is `( ( |c| << shift ) + offset ) / q` as an `f32` division truncated by
//!   `vcvttps2dq`. `vdivps` rounds the exact quotient to nearest, which cannot cross an integer
//!   when the numerator and `q` are below `2^24` (the error is under `1 / q`), so the
//!   truncation is the floor. The kernel checks `|c| < 2^21` on the whole block (with `shift`
//!   at most 2 and `offset < q < 2^15` the numerator is below `2^24`) and returns `None`
//!   otherwise, which the dispatch answers with the oracle for the whole block. The dispatch
//!   sends `q >= 2^15` and a scan length that is not a multiple of 8, or over 1024, there too.
//!
//! `dequant` (AVX2) is `|quant| * q` in `i32` (`vpmulld`, which has the low 32 bits of the
//! product and so the low 24 bits `Dequant::coef` keeps), then the shift, the sign of `quant`
//! (the sign of the product, as `q >= 0`) and the clamp. The dispatch takes the oracle with a
//! quantizer matrix, a negative quantizer or a region that does not fit.
//!
//! The dispatch checks every size in safe code before the unsafe call.

use crate::enc::quantize::quantize as quantize_scalar;
use crate::recon::Dequant;
use crate::simd::Simd;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use crate::simd::Tier;

#[cfg(target_arch = "x86_64")]
mod avx2;
#[cfg(target_arch = "aarch64")]
mod neon;

/// `enc::quantize::quantize` on the tier `simd`, for `scan = get_scan( tx_sz, .. )` (a
/// permutation of `0..scan.len()` when it has `scan.len() == n` entries, `n` the block size).
#[allow(unsafe_code)]
pub(crate) fn quantize(
    simd: Simd,
    coefs: &[i32],
    out: &mut [i32],
    dc_q: i32,
    ac_q: i32,
    tx_sz: usize,
    scan: &[u16],
) -> usize {
    #[cfg(target_arch = "x86_64")]
    {
        let n = scan.len();
        if matches!(simd.tier(), Tier::Avx2 | Tier::Avx512)
            && n.is_multiple_of(8)
            && n <= 1024
            && coefs.len() >= n
            && out.len() >= n
            && dc_q < 1 << 15
            && ac_q < 1 << 15
        {
            // SAFETY: `simd` is a detected tier (only `simd::available`/`best` make one), which
            // guarantees AVX2 (the kernel's feature); AVX-512 implies AVX2.
            let eob = unsafe {
                avx2::quantize(
                    coefs,
                    out,
                    dc_q.max(1),
                    ac_q.max(1),
                    crate::recon::dq_shift(tx_sz),
                    scan,
                )
            };
            if let Some(eob) = eob {
                return eob;
            }
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        let n = scan.len();
        if simd.tier() == Tier::Neon
            && n.is_multiple_of(4)
            && n <= 1024
            && coefs.len() >= n
            && out.len() >= n
            && dc_q < 1 << 15
            && ac_q < 1 << 15
        {
            // SAFETY: `simd` is a `Simd` of tier NEON, which only `simd::available()` and
            // `simd::best()` make after detecting NEON (the kernel's feature).
            let eob = unsafe {
                neon::quantize(
                    coefs,
                    out,
                    dc_q.max(1),
                    ac_q.max(1),
                    crate::recon::dq_shift(tx_sz),
                    scan,
                )
            };
            if let Some(eob) = eob {
                return eob;
            }
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = simd;
    quantize_scalar(coefs, out, dc_q, ac_q, tx_sz, scan)
}

/// Writes `dq[ j * DQ_STRIDE + i ] = d.coef( quant[ i * tw + j ], i * tw + j )` for `i < rows`,
/// `j < cols` on the tier `simd` and returns `true`, or returns `false` and writes nothing when
/// the kernel does not take the case (the caller runs that loop).
#[allow(unsafe_code)]
pub(crate) fn dequant(
    simd: Simd,
    d: &Dequant,
    quant: &[i32],
    tw: usize,
    (rows, cols): (usize, usize),
    dq: &mut [i32],
) -> bool {
    #[cfg(target_arch = "x86_64")]
    if matches!(simd.tier(), Tier::Avx2 | Tier::Avx512)
        && d.qm.is_none()
        && d.dq_shift <= 2
        && (1..=32).contains(&rows)
        && (1..=32).contains(&cols)
        && cols <= tw
        && rows.checked_mul(tw).is_some_and(|m| m <= quant.len())
        && (cols - 1) * crate::transform::DQ_STRIDE + rows <= dq.len()
        && let (Ok(dc_q), Ok(ac_q), Ok(lim)) = (
            i32::try_from(d.dc_q),
            i32::try_from(d.ac_q),
            i32::try_from(d.lim),
        )
        && dc_q >= 0
        && ac_q >= 0
        && lim >= 1
    {
        // SAFETY: `simd` is a detected tier (only `simd::available`/`best` make one), which
        // guarantees AVX2 (the kernel's feature); AVX-512 implies AVX2.
        unsafe { avx2::dequant(quant, tw, (rows, cols), (dc_q, ac_q), d.dq_shift, lim, dq) };
        return true;
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (simd, d, quant, tw, rows, cols, dq);
    false
}

/// One quantize block and one dequant region (sizes, types, quantizers, coefficients of any
/// magnitude and sign) with every parameter taken from `next`: every tier must equal the oracle.
#[cfg(any(test, feature = "fuzzing"))]
pub(crate) fn check_random(next: &mut dyn FnMut() -> u32) {
    use crate::recon::ReconParams;
    use crate::tables::{TX_HEIGHT, TX_WIDTH};
    use crate::transform::{DQ_LEN, DQ_STRIDE};
    const SENTINEL: i32 = 0x5555;
    // A value of any magnitude and sign, small ones the most likely.
    let val = |next: &mut dyn FnMut() -> u32| (next() as i32) >> (next() % 32);

    let tx_sz = next() as usize % 19;
    let scan = crate::scan::get_scan(tx_sz, next() as usize % 16);
    let n = TX_WIDTH[tx_sz].min(32) * TX_HEIGHT[tx_sz].min(32);
    let (dc_q, ac_q) = (val(next), val(next));
    let coefs: Vec<i32> = (0..n)
        .map(|_| {
            if next().is_multiple_of(3) {
                0
            } else {
                val(next)
            }
        })
        .collect();
    let mut want = vec![SENTINEL; n];
    let w = quantize_scalar(&coefs, &mut want, dc_q, ac_q, tx_sz, scan);
    for simd in crate::simd::available() {
        let mut got = vec![SENTINEL; n];
        let g = quantize(simd, &coefs, &mut got, dc_q, ac_q, tx_sz, scan);
        assert_eq!((g, &got), (w, &want), "{:?} quantize", simd.tier());
    }

    let Some(d) = Dequant::new(&ReconParams {
        tx_sz: next() as usize % 19,
        tx_type: next() as usize % 16,
        plane: next() as usize % 3,
        dc_q: val(next),
        ac_q: val(next),
        qm_level: next() as usize % 17,
        lossless: false,
        bit_depth: 8 + 2 * (next() % 3),
    }) else {
        return;
    };
    let (rows, cols) = (1 + next() as usize % 32, 1 + next() as usize % 32);
    let tw = 1 + next() as usize % 40;
    let len = (rows * tw).saturating_sub(usize::from(next().is_multiple_of(4)));
    let quant: Vec<i32> = (0..len).map(|_| val(next)).collect();
    for simd in crate::simd::available() {
        let mut got = vec![SENTINEL; DQ_LEN];
        if dequant(simd, &d, &quant, tw, (rows, cols), &mut got) {
            let mut want = vec![SENTINEL; DQ_LEN];
            for i in 0..rows {
                for j in 0..cols {
                    want[j * DQ_STRIDE + i] = d.coef(quant[i * tw + j], i * tw + j);
                }
            }
            assert_eq!(got, want, "{:?} dequant", simd.tier());
        } else {
            assert!(
                got.iter().all(|&v| v == SENTINEL),
                "{:?} dequant",
                simd.tier()
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::consts::IDTX;
    use crate::enc::quantize::ROUND_INTRA_Q8;
    use crate::recon::{ReconParams, dq_shift};
    use crate::scan::get_scan;
    use crate::tables::{TX_HEIGHT, TX_WIDTH};
    use crate::transform::{DQ_LEN, DQ_STRIDE};

    fn xorshift(seed: u32) -> impl FnMut() -> u32 {
        let mut s = seed;
        move || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s
        }
    }

    const SENTINEL: i32 = 0x5555;

    /// The level boundaries of `q` at `shift`: `|c|` where the level `k` starts (k = 1 is `t`).
    fn boundary(q: i32, shift: u32, k: i64) -> i64 {
        let q = i64::from(q.max(1));
        let off = (q * ROUND_INTRA_Q8) >> 8;
        (k * q - off + (1 << shift) - 1) >> shift
    }

    /// One coefficient of kind `mode`: 0 uniform in `[-lim, lim)`, 1 within one of a level
    /// boundary, 2 an extreme, 3 zero.
    fn value(mode: u32, lim: i32, q: i32, shift: u32, next: &mut dyn FnMut() -> u32) -> i32 {
        let neg = next() & 1 == 1;
        let v = match mode {
            0 => return (next() % (2 * lim as u32)) as i32 - lim,
            1 => boundary(q, shift, 1 + i64::from(next() % 8)) + i64::from(next() % 3) - 1,
            2 => {
                let e = [
                    i32::MIN,
                    i32::MAX,
                    1 << 21,
                    (1 << 21) - 1,
                    lim - 1,
                    lim,
                    1,
                    0,
                ];
                return e[next() as usize % e.len()];
            }
            _ => 0,
        };
        let v = v.clamp(0, i64::from(i32::MAX)) as i32;
        if neg { -v } else { v }
    }

    #[test]
    fn random_blocks_match_scalar() {
        let mut next = xorshift(0x0bad_cafe);
        for _ in 0..2000 {
            check_random(&mut next);
        }
    }

    #[test]
    fn quantize_matches_scalar() {
        let mut next = xorshift(0x1357_9bdf);
        let qs = [
            (4, 4),
            (49, 49),
            (30, 300),
            (4, 29247),
            (29247, 29247),
            (29247, 4),
            (1, 1),
            (0, 3),
            (1 << 15, 7),
        ];
        for tx_sz in 0..19 {
            let n = TX_WIDTH[tx_sz].min(32) * TX_HEIGHT[tx_sz].min(32);
            for tx_type in 0..16 {
                let scan = get_scan(tx_sz, tx_type);
                for &(dc_q, ac_q) in &qs {
                    for mode in 0..8 {
                        let bd = [8, 10, 12][next() as usize % 3];
                        let lim = 1i32 << (7 + bd);
                        let shift = dq_shift(tx_sz);
                        let sparse = mode >= 4;
                        let kind = if sparse { mode - 4 } else { mode };
                        let coefs: Vec<i32> = (0..n)
                            .map(|pos| {
                                let q = if pos == 0 { dc_q } else { ac_q };
                                if sparse && !next().is_multiple_of(24) {
                                    0
                                } else {
                                    value(kind, lim, q, shift, &mut next)
                                }
                            })
                            .collect();
                        let mut want = vec![SENTINEL; n];
                        let w = quantize_scalar(&coefs, &mut want, dc_q, ac_q, tx_sz, scan);
                        for simd in crate::simd::available() {
                            let mut got = vec![SENTINEL; n];
                            let g = quantize(simd, &coefs, &mut got, dc_q, ac_q, tx_sz, scan);
                            assert_eq!(
                                (g, &got),
                                (w, &want),
                                "{:?} tx {tx_sz} type {tx_type} q {dc_q} {ac_q} mode {mode}",
                                simd.tier()
                            );
                        }
                    }
                }
            }
        }
    }

    /// Every lane of every vector at the dead-zone edge `t - 1`, `t`, `t + 1`, with a lone
    /// nonzero level at each scan index, and an all-zero block.
    #[test]
    fn dead_zone_edges_and_eob() {
        for tx_sz in [0, 1, 2, 3, 4, 7, 9] {
            let n = TX_WIDTH[tx_sz].min(32) * TX_HEIGHT[tx_sz].min(32);
            let scan = get_scan(tx_sz, 0);
            let shift = dq_shift(tx_sz);
            for q in [4, 49, 29247] {
                let t = boundary(q, shift, 1) as i32;
                for v in [t - 1, t, t + 1, -(t - 1), -t, -(t + 1)] {
                    for c in (0..n).step_by(5) {
                        let mut coefs = vec![0i32; n];
                        coefs[usize::from(scan[c])] = v;
                        let mut want = vec![SENTINEL; n];
                        let w = quantize_scalar(&coefs, &mut want, q, q, tx_sz, scan);
                        for simd in crate::simd::available() {
                            let mut got = vec![SENTINEL; n];
                            assert_eq!(
                                (quantize(simd, &coefs, &mut got, q, q, tx_sz, scan), &got),
                                (w, &want),
                                "{:?} tx {tx_sz} q {q} v {v} at {c}",
                                simd.tier()
                            );
                        }
                    }
                }
                let zero = vec![0i32; n];
                for simd in crate::simd::available() {
                    let mut got = vec![SENTINEL; n];
                    assert_eq!(quantize(simd, &zero, &mut got, q, q, tx_sz, scan), 0);
                    assert!(got.iter().all(|&l| l == 0));
                }
            }
        }
    }

    fn params(tx_sz: usize, dc_q: i32, ac_q: i32, bit_depth: u32) -> Dequant {
        Dequant::new(&ReconParams {
            tx_sz,
            tx_type: IDTX,
            plane: 0,
            dc_q,
            ac_q,
            qm_level: 15,
            lossless: false,
            bit_depth,
        })
        .unwrap()
    }

    #[test]
    fn dequant_matches_scalar() {
        let mut next = xorshift(0x2468_ace1);
        let qs = [
            (4, 4),
            (49, 49),
            (4, 29247),
            (29247, 4),
            (i32::MAX, 3),
            (0, 0),
        ];
        let mut rounds = 0;
        for rows in 1..=32 {
            for cols in 1..=32 {
                for tw in [cols, 32] {
                    rounds += 1;
                    let (dc_q, ac_q) = qs[rounds % qs.len()];
                    let tx_sz = [0, 3, 4][rounds % 3];
                    let bd = [8, 10, 12][rounds / 3 % 3];
                    let d = params(tx_sz, dc_q, ac_q, bd);
                    let lim = 1i32 << (7 + bd);
                    let mode = [0, 2, 1][rounds / 7 % 3];
                    let quant: Vec<i32> = (0..tw * 32)
                        .map(|_| value(mode, lim, ac_q, 0, &mut next))
                        .collect();
                    let mut want = vec![SENTINEL; DQ_LEN];
                    for i in 0..rows {
                        for j in 0..cols {
                            want[j * DQ_STRIDE + i] = d.coef(quant[i * tw + j], i * tw + j);
                        }
                    }
                    for simd in crate::simd::available() {
                        let mut got = vec![SENTINEL; DQ_LEN];
                        let done = dequant(simd, &d, &quant, tw, (rows, cols), &mut got);
                        #[cfg(target_arch = "x86_64")]
                        assert_eq!(done, simd.tier() != Tier::Scalar);
                        if done {
                            assert_eq!(
                                got,
                                want,
                                "{:?} {rows}x{cols} tw {tw} q {dc_q} {ac_q} tx {tx_sz} bd {bd}",
                                simd.tier()
                            );
                        }
                    }
                }
            }
        }
    }

    /// Cases the kernel refuses give `false` and leave `dq` alone.
    #[test]
    fn dequant_refuses_what_it_does_not_take() {
        let d = params(0, 4, 4, 8);
        let quant = vec![1i32; 64];
        let neg = params(0, -4, 4, 8);
        for simd in crate::simd::available() {
            for (d, tw, region, len) in [
                (&d, 8, (0, 8), 64),
                (&d, 8, (8, 0), 64),
                (&d, 8, (8, 9), 64),
                (&d, 8, (9, 8), 64),
                (&d, 8, (8, 8), 63),
                (&d, 64, (1, 33), 64),
                (&neg, 8, (8, 8), 64),
            ] {
                let mut dq = vec![SENTINEL; DQ_LEN];
                assert!(!dequant(simd, d, &quant[..len], tw, region, &mut dq));
                assert!(dq.iter().all(|&v| v == SENTINEL));
            }
        }
    }
}
