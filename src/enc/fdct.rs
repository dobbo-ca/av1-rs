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
//! integers and rounded once at the end. The bases are measured once per process into a fixed
//! table (`basis`); the products are plain matrix products, one coded row of `D` at a time.

use crate::transform::{Kind, Plan, inverse_1d};
use std::sync::OnceLock;

/// The scale of the measured basis: `2^16` keeps the rounding of the inverse's butterflies
/// near 1e-4 of an entry, and the products inside `i64`.
const BASIS_LOG2: u32 = 16;

/// The bases of the intra sets, in table order: the kind and the `log2` of the length.
const KINDS: [(Kind, u32); 11] = [
    (Kind::Dct, 2),
    (Kind::Dct, 3),
    (Kind::Dct, 4),
    (Kind::Dct, 5),
    (Kind::Dct, 6),
    (Kind::Adst, 2),
    (Kind::Adst, 3),
    (Kind::Adst, 4),
    (Kind::Identity, 2),
    (Kind::Identity, 3),
    (Kind::Identity, 4),
];

/// Entries of the basis of length `1 << n`: `Min( 32, N )` rows (the coded ones) of `N`.
const fn basis_len(n: u32) -> usize {
    let len = 1usize << n;
    if len < 32 { len * len } else { 32 * len }
}

/// Entries of the whole table: 3408 for the DCTs, 336 each for ADST and identity, 4080 `i32`
/// (16320 bytes) in all.
const TABLE_LEN: usize = {
    let mut len = 0;
    let mut i = 0;
    while i < KINDS.len() {
        len += basis_len(KINDS[i].1);
        i += 1;
    }
    len
};

/// The basis `kind` of length `1 << n`, rows packed: `m[ k * N + i ]` = sample `i` of the
/// decoder's inverse 1D transform `kind` of length `N` of the unit vector `k` times
/// `2^BASIS_LOG2`, for the `k` below `Min( 32, N )`. `None` for a basis no intra set uses.
/// All of them are measured on the first call into one process-wide immutable table of
/// `TABLE_LEN` entries: fixed in size, never grown, outside the heap (and so outside the
/// allocation ledger).
fn basis(kind: Kind, n: u32) -> Option<&'static [i32]> {
    static TABLE: OnceLock<[i32; TABLE_LEN]> = OnceLock::new();
    let table = TABLE.get_or_init(|| {
        let mut table = [0i32; TABLE_LEN];
        let mut off = 0;
        for &(kd, ln) in &KINDS {
            let len = basis_len(ln);
            if let Some(m) = table.get_mut(off..off + len) {
                for (k, row) in m.chunks_exact_mut(1 << ln).enumerate() {
                    let mut t = [0i32; 64];
                    if let Some(v) = t.get_mut(k) {
                        *v = 1 << BASIS_LOG2;
                    }
                    inverse_1d(&mut t, kd, ln);
                    for (d, &s) in row.iter_mut().zip(&t) {
                        *d = s;
                    }
                }
            }
            off += len;
        }
        table
    });
    let mut off = 0;
    for &(k, l) in &KINDS {
        let len = basis_len(l);
        if (k, l) == (kind, n) {
            return table.get(off..off + len);
        }
        off += len;
    }
    None
}

/// The forward transform `tx_type` of size `tx_sz` of the residual `src` (`w` x `h`, rows
/// packed): writes the `Dequant` values whose decoder inverse is `src`, within rounding, to
/// `out[ i * tw + j ]` (`tw = Min( 32, w )`, the layout of `Quant[ ]`), for the coded
/// `Min( 32, h )` x `tw` (a 64-point transform keeps its 32 lowest frequencies, as the
/// bitstream codes). Each value is clamped to the dequantizer range of `bit_depth`. `tx_type`
/// must not flip (no intra type does). Writes nothing for an invalid size, type or bit depth, a
/// type no intra set has at this size (ADST or identity longer than 16) or a slice too short.
///
/// `src` must be a residual of `bit_depth`, `|r| < 2^bit_depth <= 2^12`. Every basis entry is
/// below `2^18` in magnitude (the identity of 16, `2 sqrt( 2 ) 2^16`, is the largest; the test
/// `forward_matches_reference` checks the table), so a column sum is below `h 2^30` and a row
/// sum `s` below `w h 2^48 <= 2^60`: `s` fits `i64` and `|s| + den / 2` fits `u64`.
pub(crate) fn forward(tx_type: usize, tx_sz: usize, bit_depth: u8, src: &[i32], out: &mut [i32]) {
    let Some(p) = Plan::new(tx_sz, tx_type, false, u32::from(bit_depth), 1, 1) else {
        return;
    };
    let (w, h) = (p.w(), p.h());
    let (tw, th) = (w.min(32), h.min(32));
    let (Some(mw), Some(mh)) = (basis(p.row_kind, p.log2_w), basis(p.col_kind, p.log2_h)) else {
        return;
    };
    let mut cbuf = [0i64; 64];
    let Some(c) = cbuf.get_mut(..w) else {
        return;
    };
    if src.len() < w * h || out.len() < tw * th {
        return;
    }
    // The scale: `D = s * f * 2^( rowShift + 4 ) / ( 2896 * 2^( 2 BASIS_LOG2 + log2W + log2H -
    // 2 ) )`, `f` = 2896, or 4096 for 2:1 sizes (the inverse of `rect`), rounded to the nearest,
    // halves away from zero. Numerator and denominator share the factor `G` = 2896 *
    // 2^( rowShift + 4 ), or 2^( rowShift + 16 ) for 2:1, which leaves the even divisor
    // `den` = 2^( 26 + log2W + log2H - rowShift ), or 2896 * 2^( 14 + log2W + log2H - rowShift )
    // for 2:1 (the exponents are at least 14: rowShift <= 2). For an even `den`,
    // `( |s| G + G den / 2 ) / ( G den )` = `( |s| + den / 2 ) / den` (floors), so the `u64`
    // division below is the `i128` one it replaces, bit for bit. It is a shift by `pow`
    // (`floor( a / ( m 2^pow ) ) = floor( floor( a / 2^pow ) / m )`), then for 2:1 a division
    // by the constant 2896, so no `u64` division by a runtime divisor per coefficient.
    let shift = 26 + p.log2_w + p.log2_h - p.row_shift;
    let (half, pow): (u64, u32) = if p.rect {
        (2896 << (shift - 13), shift - 12)
    } else {
        (1 << (shift - 1), shift)
    };
    let lim = 1i64 << (7 + bit_depth);
    for (mk, ok) in mh.chunks_exact(h).zip(out.chunks_exact_mut(tw)).take(th) {
        // The column pass for coded row `k`: c = (M_h^T r)[ k ].
        c.fill(0);
        for (&m, row) in mk.iter().zip(src.chunks_exact(w)) {
            let m = i64::from(m);
            for (cj, &r) in c.iter_mut().zip(row) {
                *cj += m * i64::from(r);
            }
        }
        // The row pass: c M_w, then the scale.
        for (o, ml) in ok.iter_mut().zip(mw.chunks_exact(w)) {
            let s: i64 = c.iter().zip(ml).map(|(&a, &b)| a * i64::from(b)).sum();
            let a = (s.unsigned_abs() + half) >> pow;
            let q = (if p.rect { a / 2896 } else { a }) as i64;
            let d = if s < 0 { -q } else { q };
            *o = d.clamp(-lim, lim - 1) as i32;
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

    /// The forward transform as it was before the table: both bases measured on every call,
    /// the scale divided in `i128`. Kept as the reference `forward` must match bit for bit.
    mod reference {
        use crate::transform::{Kind, Plan, inverse_1d};

        const BASIS_LOG2: u32 = 16;

        fn basis(kind: Kind, n: u32, m: &mut [[i32; 64]; 64]) {
            for (k, row) in m.iter_mut().enumerate().take((1usize << n).min(32)) {
                let mut t = [0i32; 64];
                t[k] = 1 << BASIS_LOG2;
                inverse_1d(&mut t, kind, n);
                *row = t;
            }
        }

        fn div_round(n: i128, d: i128) -> i128 {
            if n < 0 {
                -((-n + d / 2) / d)
            } else {
                (n + d / 2) / d
            }
        }

        pub(super) fn forward(
            tx_type: usize,
            tx_sz: usize,
            bit_depth: u8,
            src: &[i32],
            out: &mut [i32],
        ) {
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
            let mut c = [[0i64; 64]; 32];
            for (k, ck) in c.iter_mut().enumerate().take(th) {
                for (i, row) in src.chunks_exact(w).take(h).enumerate() {
                    let m = i64::from(mh[k][i]);
                    for (cj, &r) in ck.iter_mut().zip(row) {
                        *cj += m * i64::from(r);
                    }
                }
            }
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
    }

    /// `forward` gives the reference's output bit for bit, for every size, every intra type of
    /// it and bit depths 8, 10 and 12, on residuals at the encoder's limits `±( 2^bitDepth - 1 )`
    /// (source minus prediction, both in `0..2^bitDepth`): constant, checkerboard, stripes,
    /// impulses at the corners, and the sign pattern that maximises one coefficient (DC, the
    /// last coded one and random ones), and on random residuals from a fixed seed: small ones
    /// (rounding halves) and uniform ones over the whole range. Also checks the bound the `u64`
    /// scale relies on: every basis entry below `2^18`.
    #[test]
    fn forward_matches_reference() {
        for &(kind, n) in &KINDS {
            let m = basis(kind, n).expect("basis");
            assert_eq!(m.len(), basis_len(n));
            assert!(m.iter().all(|v| v.unsigned_abs() < 1 << 18), "{kind:?} {n}");
        }
        let mut rng = XorShift(0x5eed_fdc7);
        for tx_sz in 0..TX_SIZES_ALL {
            let (w, h) = (TX_WIDTH[tx_sz], TX_HEIGHT[tx_sz]);
            let (tw, th) = (w.min(32), h.min(32));
            for &tx_type in intra_types(tx_sz) {
                let p = Plan::new(tx_sz, tx_type, false, 8, 1, 1).expect("plan");
                let mw = basis(p.row_kind, p.log2_w).expect("row basis");
                let mh = basis(p.col_kind, p.log2_h).expect("column basis");
                for bd in [8u8, 10, 12] {
                    let max = (1i32 << bd) - 1;
                    for case in 0..32 {
                        // The coefficient whose sign pattern cases 9 to 12 take.
                        let (k, l) = match case {
                            9 => (0, 0),
                            10 => (th - 1, tw - 1),
                            _ => (rng.next_u32() as usize % th, rng.next_u32() as usize % tw),
                        };
                        let mut src = vec![0i32; w * h];
                        for (idx, r) in src.iter_mut().enumerate() {
                            let (i, j) = (idx / w, idx % w);
                            let alt = |b: bool| if b { max } else { -max };
                            *r = match case {
                                0 => max,
                                1 => -max,
                                2 => alt((i + j) % 2 == 0),
                                3 => alt(i % 2 == 0),
                                4 => alt(j % 2 == 0),
                                5 => alt(i < h / 2),
                                6 => i32::from(idx == 0) * max,
                                7 => i32::from(idx == w * h - 1) * -max,
                                8 => i32::from(idx == w - 1) * max,
                                9..=12 => alt((mh[k * h + i] < 0) == (mw[l * w + j] < 0)),
                                13..=17 => (rng.next_u32() % 7) as i32 - 3,
                                _ => (rng.next_u32() % (2 * max as u32 + 1)) as i32 - max,
                            };
                        }
                        let mut got = vec![0x5555; tw * th];
                        let mut want = got.clone();
                        forward(tx_type, tx_sz, bd, &src, &mut got);
                        reference::forward(tx_type, tx_sz, bd, &src, &mut want);
                        assert_eq!(
                            got, want,
                            "tx_sz {tx_sz} type {tx_type} bd {bd} case {case}"
                        );
                    }
                }
            }
        }
    }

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
