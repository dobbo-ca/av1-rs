//! Forward transforms for the intra transform sets (`crate::ctx::get_tx_set`): DCT 4 to 64,
//! ADST and identity 4 to 16, as the inverse of the decoder's own (`crate::transform`).
//!
//! Every 1D inverse transform of spec 7.13.2 of length N is `sqrt( N / 2 )` times an orthonormal
//! matrix (the DCT and ADST to within the 12-bit rounding of their constants, the identity
//! exactly), so its inverse is its transpose over `N / 2`. The matrix is measured rather than
//! tabled: column k is the decoder's inverse 1D transform of the k-th unit vector times
//! `2^BASIS_LOG2`, so the forward transform follows the decoder's constants. The 2D inverse of
//! spec 7.13.3 is `r = M_h D M_w^T * rect / 2^( rowShift + 4 )`, `rect` = 2896 / 4096 for 2:1
//! sizes, so `D = M_h^T r M_w * 2^( rowShift + 4 ) / ( ( h / 2 ) ( w / 2 ) rect )`, computed in
//! integers and rounded once at the end. Speed is not a goal yet: the products are plain matrix
//! products.

use crate::transform::{Kind, Plan, inverse_1d};

/// The scale of the measured basis: `2^16` keeps the rounding of the inverse's butterflies
/// near 1e-4 of an entry, and the products inside `i64`.
const BASIS_LOG2: u32 = 16;

/// `m[ k ][ i ]` = sample `i` of the decoder's inverse 1D transform `kind` of length `1 << n`
/// of the unit vector `k` times `2^BASIS_LOG2`, for the `k` below 32 (the coded ones).
fn basis(kind: Kind, n: u32, m: &mut [[i32; 64]; 64]) {
    for (k, row) in m.iter_mut().enumerate().take((1usize << n).min(32)) {
        let mut t = [0i32; 64];
        t[k] = 1 << BASIS_LOG2;
        inverse_1d(&mut t, kind, n);
        *row = t;
    }
}

/// `n / d` rounded to the nearest, halves away from zero; `d` > 0.
fn div_round(n: i128, d: i128) -> i128 {
    if n < 0 {
        -((-n + d / 2) / d)
    } else {
        (n + d / 2) / d
    }
}

/// The forward transform `tx_type` of size `tx_sz` of the residual `src` (`w` x `h`, rows
/// packed): writes the `Dequant` values whose decoder inverse is `src`, within rounding, to
/// `out[ i * tw + j ]` (`tw = Min( 32, w )`, the layout of `Quant[ ]`), for the coded
/// `Min( 32, h )` x `tw` (a 64-point transform keeps its 32 lowest frequencies, as the
/// bitstream codes). Each value is clamped to the dequantizer range of `bit_depth`. `tx_type`
/// must not flip (no intra type does). Writes nothing for an invalid size, type or bit depth or
/// a slice too short.
pub(crate) fn forward(tx_type: usize, tx_sz: usize, bit_depth: u8, src: &[i32], out: &mut [i32]) {
    let Some(p) = Plan::new(tx_sz, tx_type, false, u32::from(bit_depth), 1, 1) else {
        return;
    };
    let (w, h) = (p.w(), p.h());
    let (tw, th) = (w.min(32), h.min(32));
    if src.len() < w * h || out.len() < tw * th {
        return;
    }
    let mut mw = [[0i32; 64]; 64];
    let mut mh = [[0i32; 64]; 64];
    basis(p.row_kind, p.log2_w, &mut mw);
    basis(p.col_kind, p.log2_h, &mut mh);
    // The columns: c = M_h^T r, the coded rows only.
    let mut c = [[0i64; 64]; 32];
    for (k, ck) in c.iter_mut().enumerate().take(th) {
        for (i, row) in src.chunks_exact(w).take(h).enumerate() {
            let m = i64::from(mh[k][i]);
            for (cj, &r) in ck.iter_mut().zip(row) {
                *cj += m * i64::from(r);
            }
        }
    }
    // The rows: c M_w, then the scale. The numerator carries 2896 (or 4096 for 2:1 sizes, the
    // inverse of `rect`) over a denominator of 2896.
    let f: i128 = if p.rect { 4096 } else { 2896 };
    let den = 2896i128 << (2 * BASIS_LOG2 + p.log2_w + p.log2_h - 2);
    let lim = 1i128 << (7 + bit_depth);
    for (k, ck) in c.iter().enumerate().take(th) {
        for l in 0..tw {
            let s: i64 = ck[..w]
                .iter()
                .zip(&mw[l])
                .map(|(&a, &b)| a * i64::from(b))
                .sum();
            let d = div_round((i128::from(s) * f) << (p.row_shift + 4), den);
            out[k * tw + l] = d.clamp(-lim, lim - 1) as i32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::consts::*;
    use crate::ctx::{TX_TYPE_INTRA_INV_SET1, TX_TYPE_INTRA_INV_SET2, get_tx_set};
    use crate::enc::quantize::quantize;
    use crate::recon::{ItxScratch, ReconParams, reconstruct};
    use crate::scan::get_scan;
    use crate::symbol::XorShift;
    use crate::tables::{TX_HEIGHT, TX_WIDTH};

    /// The types an intra block of size `tx_sz` can take.
    fn intra_types(tx_sz: usize) -> &'static [usize] {
        match get_tx_set(tx_sz, false, false) {
            TX_SET_INTRA_1 => &TX_TYPE_INTRA_INV_SET1,
            TX_SET_INTRA_2 => &TX_TYPE_INTRA_INV_SET2,
            _ => &[DCT_DCT],
        }
    }

    fn params(tx_sz: usize, tx_type: usize, bit_depth: u32) -> ReconParams {
        ReconParams {
            tx_sz,
            tx_type,
            plane: 0,
            dc_q: 1,
            ac_q: 1,
            qm_level: 15,
            lossless: false,
            bit_depth,
        }
    }

    /// The decoder's inverse of the forward transform, dequantized at q = 1 (so the levels are
    /// the forward output), gives back every sample within 4. Random residuals for the sizes up
    /// to 32; for a 64-point size the frequencies it drops would be lost, so its source is
    /// smooth: the decoder's inverse of random coded coefficients.
    #[test]
    fn forward_inverse_round_trip() {
        let mut rng = XorShift(0xf0d7);
        for tx_sz in 0..TX_SIZES_ALL {
            let (w, h) = (TX_WIDTH[tx_sz], TX_HEIGHT[tx_sz]);
            let (tw, th) = (w.min(32), h.min(32));
            for &tx_type in intra_types(tx_sz) {
                for n in 0..100 {
                    let bd = if n % 2 == 0 { 8u32 } else { 10 };
                    let max = (1i32 << bd) - 1;
                    let mut scratch = ItxScratch::new();
                    let (src, pred): (Vec<i32>, Vec<i32>) = if w == 64 || h == 64 {
                        let mut q = vec![0i32; tw * th];
                        for v in q.iter_mut().take(8 * tw) {
                            *v = (rng.next_u32() % 801) as i32 - 400;
                        }
                        let mut px = vec![1u16 << (bd - 1); w * h];
                        let p = params(tx_sz, tx_type, bd);
                        reconstruct(&mut px, w, 0, 0, &p, &q, &mut scratch, crate::simd::best());
                        let src = px.iter().map(|&v| i32::from(v)).collect();
                        (src, vec![1 << (bd - 1); w * h])
                    } else {
                        let mut r = || (rng.next_u32() % (max as u32 + 1)) as i32;
                        (0..w * h).map(|_| (r(), r())).unzip()
                    };
                    let resid: Vec<i32> = src.iter().zip(&pred).map(|(s, p)| s - p).collect();
                    let mut coefs = vec![0i32; tw * th];
                    forward(tx_type, tx_sz, bd as u8, &resid, &mut coefs);
                    let mut quant = vec![0i32; tw * th];
                    quantize(&coefs, &mut quant, 1, 1, tx_sz, get_scan(tx_sz, tx_type));
                    let mut px: Vec<u16> = pred.iter().map(|&v| v as u16).collect();
                    let p = params(tx_sz, tx_type, bd);
                    reconstruct(
                        &mut px,
                        w,
                        0,
                        0,
                        &p,
                        &quant,
                        &mut scratch,
                        crate::simd::best(),
                    );
                    for (i, (&got, &want)) in px.iter().zip(&src).enumerate() {
                        assert!(
                            (i32::from(got) - want).abs() <= 4,
                            "tx_sz {tx_sz} type {tx_type} bd {bd} block {n} sample {i}: \
                             {got} vs {want}"
                        );
                    }
                }
            }
        }
    }
}
