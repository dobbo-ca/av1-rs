//! Forward transforms for the intra transform sets (`crate::ctx::get_tx_set`): DCT 4 to 64,
//! ADST and identity 4 to 16, as the inverse of the decoder's own (`crate::transform`).
//!
//! Every 1D inverse transform of spec 7.13.2 of length N is `sqrt( N / 2 )` times an orthonormal
//! matrix `M` (the DCT and ADST to within the 12-bit rounding of their constants, the identity
//! exactly), so its inverse is its transpose over `N / 2`. `M^T` is computed by the transpose of
//! the decoder's own flow graph: its steps in reverse order, each butterfly `B` rotated by the
//! opposite angle (same `cos128` / `sin128` constants), each Hadamard step `H` unchanged (the
//! matrix is symmetric) and each permutation transposed. ADST4 and the identity are single
//! matrices, transposed directly. The 2D inverse of spec 7.13.3 is
//! `r = M_h D M_w^T * rect / 2^( rowShift + 4 )`, `rect` = 2896 / 4096 for 2:1 sizes, so
//! `D = M_h^T r M_w * 2^( rowShift + 4 ) / ( ( h / 2 ) ( w / 2 ) rect )`: a column pass, then a
//! row pass on the coded rows only, then one rounding of the scale.
//!
//! Precision: the residual enters the passes as `r << FRAC`, in `i64`. Each transposed rotation
//! rounds like the inverse's (`Round2( x, 12 )`, half an ulp of `2^-FRAC`), so the scale stays
//! `2^FRAC` through both passes; Hadamard steps and permutations are exact. The accumulated
//! rounding stays below 0.01 of one output unit for every size, so the result is within 1 of the
//! exactly rounded `D` (the test `forward_close_to_reference` checks this against the matrix
//! product of the measured inverse bases).

use crate::transform::{
    Kind, Plan, SINPI_1_9, SINPI_2_9, SINPI_3_9, SINPI_4_9, brev, cos128, sin128,
};

/// Fraction bits of the forward passes: the residual enters as `r << FRAC`.
const FRAC: u32 = 16;

/// Transpose of `transform::b`: the pair the inverse wrote (swapped back if `flip`) is rotated
/// by `-angle`, then rounded like the inverse (`Round2( x, 12 )`). Indices are masked to `0..64`.
fn bt(t: &mut [i64; 64], a: i32, b: i32, angle: i32, flip: bool) {
    let (a, b) = ((a & 63) as usize, (b & 63) as usize);
    let (c, s) = (i64::from(cos128(angle)), i64::from(sin128(angle)));
    let (u, v) = (t[a], t[b]);
    let (x, y) = if flip { (v, u) } else { (u, v) };
    t[a] = (c * x + s * y + 2048) >> 12;
    t[b] = (c * y - s * x + 2048) >> 12;
}

/// Transpose of `transform::h`: `[[1, 1], [1, -1]]` is symmetric, so it is the same step,
/// without the clamp. Indices are masked to `0..64`.
fn ht(t: &mut [i64; 64], a: i32, b: i32, flip: bool) {
    let (a, b) = if flip { (b, a) } else { (a, b) };
    let (a, b) = ((a & 63) as usize, (b & 63) as usize);
    let (x, y) = (t[a], t[b]);
    t[a] = x + y;
    t[b] = x - y;
}

/// Transpose of `transform::inverse_dct` of length `1 << n`, `2 <= n <= 6`: its blocks in
/// reverse order. The outputs are in natural frequency order. The last layer of each 64-point
/// sub-transform could compute only its even outputs; left out for simplicity.
fn fwd_dct(t: &mut [i64; 64], n: u32) {
    if n == 6 {
        for i in 0..32 {
            ht(t, i, 63 - i, false);
        }
        for i in 0..8 {
            bt(t, 55 - i, 40 + i, 32, true);
        }
    }
    if n >= 5 {
        for i in 0..16 {
            ht(t, i, 31 - i, false);
        }
    }
    if n == 6 {
        for i in 0..8 {
            ht(t, 32 + i, 47 - i, false);
            ht(t, 48 + i, 63 - i, true);
        }
    }
    if n >= 5 {
        for i in 0..4 {
            bt(t, 27 - i, 20 + i, 32, true);
        }
    }
    if n >= 4 {
        for i in 0..8 {
            ht(t, i, 15 - i, false);
        }
    }
    if n == 6 {
        for i in 0..8 {
            bt(t, 59 - i, 36 + i, if i < 4 { 48 } else { 112 }, true);
        }
    }
    if n >= 5 {
        for i in 0..2 {
            for j in 0..4 {
                ht(t, 16 + i * 8 + j, 23 + i * 8 - j, i == 1);
            }
        }
    }
    if n >= 4 {
        for i in 0..2 {
            bt(t, 13 - i, 10 + i, 32, true);
        }
    }
    if n >= 3 {
        for i in 0..4 {
            ht(t, i, 7 - i, false);
        }
    }
    if n == 6 {
        for i in 0..4 {
            for j in 0..4 {
                ht(t, 32 + 8 * i + j, 39 + 8 * i - j, i & 1 == 1);
            }
        }
    }
    if n >= 5 {
        for i in 0..4 {
            bt(t, 29 - i, 18 + i, 48 + (i >> 1) * 64, true);
        }
    }
    if n >= 4 {
        for i in 0..2 {
            for j in 0..2 {
                ht(t, 8 + 4 * i + j, 11 + 4 * i - j, i == 1);
            }
        }
    }
    if n >= 3 {
        bt(t, 6, 5, 32, true);
    }
    for i in 0..2 {
        ht(t, i, 3 - i, false);
    }
    if n == 6 {
        for i in 0..2 {
            for j in 0..4 {
                bt(
                    t,
                    61 - i * 8 - j,
                    34 + i * 8 + j,
                    56 - i * 32 + (j >> 1) * 64,
                    true,
                );
            }
        }
    }
    if n >= 5 {
        for i in 0..4 {
            for j in 0..2 {
                ht(t, 16 + 4 * i + j, 19 + 4 * i - j, i & 1 == 1);
            }
        }
    }
    if n >= 4 {
        for i in 0..2 {
            bt(t, 14 - i, 9 + i, 48 + 64 * i, true);
        }
    }
    if n >= 3 {
        for i in 0..2 {
            ht(t, 4 + 2 * i, 5 + 2 * i, i == 1);
        }
    }
    for i in 0..2 {
        bt(t, 2 * i, 2 * i + 1, 32 + 16 * i, i == 0);
    }
    if n == 6 {
        for i in 0..8 {
            for j in 0..2 {
                ht(t, 32 + i * 4 + j, 35 + i * 4 - j, i & 1 == 1);
            }
        }
    }
    if n >= 5 {
        for i in 0..2 {
            for j in 0..2 {
                bt(
                    t,
                    30 - 4 * i - j,
                    17 + 4 * i + j,
                    24 + (j << 6) + ((1 - i) << 5),
                    true,
                );
            }
        }
    }
    if n >= 4 {
        for i in 0..4 {
            ht(t, 8 + 2 * i, 9 + 2 * i, i & 1 == 1);
        }
    }
    if n >= 3 {
        for i in 0..2 {
            bt(t, 4 + i, 7 - i, 56 - 32 * i, false);
        }
    }
    if n == 6 {
        for i in 0..4 {
            for j in 0..2 {
                bt(
                    t,
                    62 - i * 4 - j,
                    33 + i * 4 + j,
                    60 - 16 * brev(2, i) + 64 * j,
                    true,
                );
            }
        }
    }
    if n >= 5 {
        for i in 0..8 {
            ht(t, 16 + 2 * i, 17 + 2 * i, i & 1 == 1);
        }
    }
    if n >= 4 {
        for i in 0..4 {
            bt(t, 8 + i, 15 - i, 12 + (brev(2, 3 - i) << 4), false);
        }
    }
    if n == 6 {
        for i in 0..16 {
            ht(t, 32 + i * 2, 33 + i * 2, i & 1 == 1);
        }
    }
    if n >= 5 {
        for i in 0..8 {
            bt(t, 16 + i, 31 - i, 6 + (brev(3, 7 - i) << 3), false);
        }
    }
    if n == 6 {
        for i in 0..16 {
            bt(t, 32 + i, 63 - i, 63 - 4 * brev(4, i), false);
        }
    }
    // `dct_permute` is an involution: its own transpose, applied in place by swapping each pair
    // once.
    for i in 0..(1i32 << n) {
        let j = brev(n, i);
        if i < j {
            t.swap((i & 63) as usize, (j & 63) as usize);
        }
    }
}

/// Transpose of `transform::adst_in_permute` (`t[ i ] = copy[ idx( i ) ]`), `n` is 3 or 4.
fn adst_in_permute_t(t: &mut [i64; 64], n: u32) {
    let n0 = 1usize << n;
    let mut copy = [0i64; 16];
    copy.copy_from_slice(&t[..16]);
    for (i, &v) in copy.iter().enumerate().take(n0) {
        let idx = if i & 1 == 1 { i - 1 } else { n0 - i - 1 };
        t[idx & 63] = v;
    }
}

/// Transpose of `transform::adst_out_permute` (`t[ i ] = sign( i ) copy[ idx( i ) ]`), `n` is
/// 3 or 4.
fn adst_out_permute_t(t: &mut [i64; 64], n: u32) {
    let n0 = 1usize << n;
    let mut copy = [0i64; 16];
    copy.copy_from_slice(&t[..16]);
    for (i, &v) in copy.iter().enumerate().take(n0) {
        let a = (i >> 3) & 1;
        let b = ((i >> 2) & 1) ^ ((i >> 3) & 1);
        let c = ((i >> 1) & 1) ^ ((i >> 2) & 1);
        let d = (i & 1) ^ ((i >> 1) & 1);
        let idx = ((d << 3) | (c << 2) | (b << 1) | a) >> (4 - n);
        t[idx & 63] = if i & 1 == 1 { -v } else { v };
    }
}

/// Transpose of `transform::inverse_adst4`, whose matrix (with `S1 + S2 = S4`) has the rows
/// `[S1, S3, S4, S2]`, `[S2, S3, -S1, -S4]`, `[S3, 0, -S3, S3]`, `[S4, -S3, S2, -S1]`.
fn fwd_adst4(t: &mut [i64; 64]) {
    let [x0, x1, x2, x3] = [t[0], t[1], t[2], t[3]];
    let (s1, s2, s3, s4) = (SINPI_1_9, SINPI_2_9, SINPI_3_9, SINPI_4_9);
    let y = [
        s1 * x0 + s2 * x1 + s3 * x2 + s4 * x3,
        s3 * (x0 + x1 - x3),
        s4 * x0 - s1 * x1 - s3 * x2 + s2 * x3,
        s2 * x0 - s4 * x1 + s3 * x2 - s1 * x3,
    ];
    for (v, y) in t.iter_mut().zip(y) {
        *v = (y + 2048) >> 12;
    }
}

/// Transpose of `transform::inverse_adst8`.
fn fwd_adst8(t: &mut [i64; 64]) {
    adst_out_permute_t(t, 3);
    for i in 0..2 {
        bt(t, 2 + 4 * i, 3 + 4 * i, 32, true);
    }
    for i in 0..2 {
        for j in 0..2 {
            ht(t, 4 * j + i, 2 + 4 * j + i, false);
        }
    }
    for i in 0..2 {
        bt(t, 4 + 3 * i, 5 + i, 48 - 32 * i, true);
    }
    for i in 0..4 {
        ht(t, i, 4 + i, false);
    }
    for i in 0..4 {
        bt(t, 2 * i, 2 * i + 1, 60 - 16 * i, true);
    }
    adst_in_permute_t(t, 3);
}

/// Transpose of `transform::inverse_adst16`.
fn fwd_adst16(t: &mut [i64; 64]) {
    adst_out_permute_t(t, 4);
    for i in 0..4 {
        bt(t, 2 + 4 * i, 3 + 4 * i, 32, true);
    }
    for i in 0..2 {
        for j in 0..4 {
            ht(t, 4 * j + i, 2 + 4 * j + i, false);
        }
    }
    for i in 0..2 {
        for j in 0..2 {
            bt(t, 4 + 8 * j + 3 * i, 5 + 8 * j + i, 48 - 32 * i, true);
        }
    }
    for i in 0..4 {
        for j in 0..2 {
            ht(t, 8 * j + i, 4 + 8 * j + i, false);
        }
    }
    for i in 0..2 {
        bt(t, 8 + 2 * i, 9 + 2 * i, 56 - 32 * i, true);
        bt(t, 13 + 2 * i, 12 + 2 * i, 8 + 32 * i, true);
    }
    for i in 0..8 {
        ht(t, i, 8 + i, false);
    }
    for i in 0..8 {
        bt(t, 2 * i, 2 * i + 1, 62 - 8 * i, true);
    }
    adst_in_permute_t(t, 4);
}

/// The forward 1D transform `kind` of length `1 << n` (the transpose of the decoder's), for the
/// pairs of the intra sets; any other pair leaves `t` unchanged.
fn fwd_1d(t: &mut [i64; 64], kind: Kind, n: u32) {
    match (kind, n) {
        (Kind::Dct, 2..=6) => fwd_dct(t, n),
        (Kind::Adst, 2) => fwd_adst4(t),
        (Kind::Adst, 3) => fwd_adst8(t),
        (Kind::Adst, 4) => fwd_adst16(t),
        // The identity is diagonal: its own transpose.
        (Kind::Identity, 2..=4) => {
            for v in t.iter_mut().take(1 << n) {
                *v = match n {
                    2 => (*v * 5793 + 2048) >> 12,
                    3 => *v * 2,
                    _ => (*v * 11586 + 2048) >> 12,
                };
            }
        }
        _ => {}
    }
}

/// The forward transform `tx_type` of size `tx_sz` of the residual `src` (`w` x `h`, rows
/// packed): writes the `Dequant` values whose decoder inverse is `src`, within rounding, to
/// `out[ i * tw + j ]` (`tw = Min( 32, w )`, the layout of `Quant[ ]`), for the coded
/// `Min( 32, h )` x `tw` (a 64-point transform keeps its 32 lowest frequencies, as the
/// bitstream codes). Each value is clamped to the dequantizer range of `bit_depth`. `tx_type`
/// must not flip (no intra type does). Writes nothing for an invalid size, type or bit depth, a
/// type no intra set has at this size (ADST or identity longer than 16) or a slice too short.
///
/// `src` must be a residual of `bit_depth`, `|r| < 2^bit_depth <= 2^12` (it is clamped to
/// `±2^12`, which keeps the bounds below). The passes enter at `2^( 12 + FRAC )` = `2^28`; each
/// rotation preserves the norm and each Hadamard level grows it by `sqrt( 2 )`, so the column
/// pass stays below `2^34` and the row pass below `2^40`, with rotation sums below `2^53`: all
/// in `i64`, and `|y| + den / 2` fits `u64`.
///
/// `mid` is scratch, kept by the caller across calls: the column pass writes the part the row
/// pass reads (`th` rows of `w` values), so it needs no zeroing.
///
/// Returns whether it wrote: when true it wrote every value of `out[ ..tw * th ]`; when false
/// (the cases of the first paragraph) `out` is untouched.
pub(crate) fn forward(
    tx_type: usize,
    tx_sz: usize,
    bit_depth: u8,
    src: &[i32],
    out: &mut [i32],
    mid: &mut [[i64; 64]; 32],
) -> bool {
    let Some(p) = Plan::new(tx_sz, tx_type, false, u32::from(bit_depth), 1, 1) else {
        return false;
    };
    let (w, h) = (p.w(), p.h());
    let (tw, th) = (w.min(32), h.min(32));
    let intra = |k: Kind, n: u32| {
        matches!(
            (k, n),
            (Kind::Dct, 2..=6) | (Kind::Adst | Kind::Identity, 2..=4)
        )
    };
    if !intra(p.row_kind, p.log2_w)
        || !intra(p.col_kind, p.log2_h)
        || src.len() < w * h
        || out.len() < tw * th
    {
        return false;
    }
    // The column pass: mid[ k ] = (M_h^T r)[ k ] * 2^FRAC for the coded rows k.
    let mut t = [0i64; 64];
    for j in 0..w {
        for (v, row) in t.iter_mut().zip(src.chunks_exact(w).take(h)) {
            *v = i64::from(row.get(j).copied().unwrap_or(0).clamp(-4096, 4096)) << FRAC;
        }
        fwd_1d(&mut t, p.col_kind, p.log2_h);
        for (m, &v) in mid.iter_mut().zip(&t).take(th) {
            if let Some(d) = m.get_mut(j) {
                *d = v;
            }
        }
    }
    // The scale: `D = y * f * 2^( rowShift + 4 ) / ( 2896 * 2^( FRAC + log2W + log2H - 2 ) )`,
    // `f` = 2896, or 4096 for 2:1 sizes (the inverse of `rect`), rounded to the nearest, halves
    // away from zero. Numerator and denominator share the factor `G` = 2896 *
    // 2^( rowShift + 4 ), or 2^( rowShift + 16 ) for 2:1, which leaves the even divisor
    // `den` = 2^( 10 + log2W + log2H - rowShift ), or 2896 * 2^( log2W + log2H - rowShift - 2 )
    // for 2:1 (the exponents are at least 3: rowShift <= 2). For an even `den`,
    // `( |y| G + G den / 2 ) / ( G den )` = `( |y| + den / 2 ) / den` (floors). It is a shift by
    // `pow` (`floor( a / ( m 2^pow ) ) = floor( floor( a / 2^pow ) / m )`), then for 2:1 a
    // division by the constant 2896, so no `u64` division by a runtime divisor per coefficient.
    let shift = FRAC - 6 + p.log2_w + p.log2_h - p.row_shift;
    let (half, pow): (u64, u32) = if p.rect {
        (2896 << (shift - 13), shift - 12)
    } else {
        (1 << (shift - 1), shift)
    };
    let lim = 1i64 << (7 + bit_depth);
    // The row pass, in place on the coded rows, keeping the coded `tw` outputs, then the scale.
    for (m, ok) in mid.iter_mut().zip(out.chunks_exact_mut(tw)).take(th) {
        fwd_1d(m, p.row_kind, p.log2_w);
        for (o, &y) in ok.iter_mut().zip(m.iter()) {
            let a = (y.unsigned_abs() + half) >> pow;
            let q = (if p.rect { a / 2896 } else { a }) as i64;
            let d = if y < 0 { -q } else { q };
            *o = d.clamp(-lim, lim - 1) as i32;
        }
    }
    true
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

    /// The matrix forward the butterflies replaced, measured at `2^24` so its own basis
    /// rounding stays far below one output unit: both bases are measured on every call (column
    /// `k` is the decoder's inverse 1D transform of the `k`-th unit vector times `2^24`), the
    /// products are plain matrix products in `i128` and the scale is divided once.
    mod reference {
        use crate::transform::{Kind, Plan, inverse_1d};

        const BASIS_LOG2: u32 = 24;

        /// `m[ k ][ i ]`: sample `i` of the inverse of the unit vector `k` times `2^BASIS_LOG2`,
        /// for the `k` below `Min( 32, N )`.
        pub(super) fn basis(kind: Kind, n: u32) -> [[i32; 64]; 64] {
            let mut m = [[0i32; 64]; 64];
            for (k, row) in m.iter_mut().enumerate().take((1usize << n).min(32)) {
                row[k] = 1 << BASIS_LOG2;
                inverse_1d(row, kind, n);
            }
            m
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
            let mw = basis(p.row_kind, p.log2_w);
            let mh = basis(p.col_kind, p.log2_h);
            let mut c = [[0i128; 64]; 32];
            for (k, ck) in c.iter_mut().enumerate().take(th) {
                for (i, row) in src.chunks_exact(w).take(h).enumerate() {
                    let m = i128::from(mh[k][i]);
                    for (cj, &r) in ck.iter_mut().zip(row) {
                        *cj += m * i128::from(r);
                    }
                }
            }
            let f: i128 = if p.rect { 4096 } else { 2896 };
            let den = 2896i128 << (2 * BASIS_LOG2 + p.log2_w + p.log2_h - 2);
            let lim = 1i128 << (7 + bit_depth);
            for (k, ck) in c.iter().enumerate().take(th) {
                for l in 0..tw {
                    let s: i128 = ck[..w]
                        .iter()
                        .zip(&mw[l])
                        .map(|(&a, &b)| a * i128::from(b))
                        .sum();
                    let d = div_round((s * f) << (p.row_shift + 4), den);
                    out[k * tw + l] = d.clamp(-lim, lim - 1) as i32;
                }
            }
        }
    }

    /// `forward` is within 1 of the reference everywhere, and equal to it on at least 99% of
    /// the coefficients, for every size, every intra type of it and bit depths 8, 10 and 12, on
    /// residuals at the encoder's limits `±( 2^bitDepth - 1 )` (source minus prediction, both in
    /// `0..2^bitDepth`): constant, checkerboard, stripes, impulses at the corners, and the sign
    /// pattern that maximises one coefficient (DC, the last coded one and random ones), and on
    /// random residuals from a fixed seed: small ones (rounding halves) and uniform ones over the
    /// whole range. Every coded position is compared (`got` starts as a sentinel), so this also
    /// checks that `forward` writes the whole coded region. One `mid` scratch, never cleared,
    /// serves every call, as in the encoder.
    #[test]
    fn forward_close_to_reference() {
        let mut rng = XorShift(0x5eed_fdc7);
        let mut mid = [[0x5555i64; 64]; 32];
        let (mut exact, mut total) = (0usize, 0usize);
        for tx_sz in 0..TX_SIZES_ALL {
            let (w, h) = (TX_WIDTH[tx_sz], TX_HEIGHT[tx_sz]);
            let (tw, th) = (w.min(32), h.min(32));
            for &tx_type in intra_types(tx_sz) {
                let p = Plan::new(tx_sz, tx_type, false, 8, 1, 1).expect("plan");
                let mw = reference::basis(p.row_kind, p.log2_w);
                let mh = reference::basis(p.col_kind, p.log2_h);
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
                                9..=12 => alt((mh[k][i] < 0) == (mw[l][j] < 0)),
                                13..=17 => (rng.next_u32() % 7) as i32 - 3,
                                _ => (rng.next_u32() % (2 * max as u32 + 1)) as i32 - max,
                            };
                        }
                        let mut got = vec![0x5555; tw * th];
                        let mut want = got.clone();
                        forward(tx_type, tx_sz, bd, &src, &mut got, &mut mid);
                        reference::forward(tx_type, tx_sz, bd, &src, &mut want);
                        for (i, (&got, &want)) in got.iter().zip(&want).enumerate() {
                            assert!(
                                (got - want).abs() <= 1,
                                "tx_sz {tx_sz} type {tx_type} bd {bd} case {case} pos {i}: \
                                 {got} vs {want}"
                            );
                            exact += usize::from(got == want);
                            total += 1;
                        }
                    }
                }
            }
        }
        println!("butterfly vs reference: {exact} of {total} exact");
        assert!(
            exact * 100 >= total * 99,
            "butterfly vs reference: only {exact} of {total} exact"
        );
    }

    /// A type no intra set has at this size (ADST_ADST at 32x32) is left unwritten.
    #[test]
    fn forward_skips_non_intra_kinds() {
        let mut out = [0x5555; 1024];
        forward(
            ADST_ADST,
            TX_32X32,
            8,
            &[0; 1024],
            &mut out,
            &mut [[0; 64]; 32],
        );
        assert!(out.iter().all(|&v| v == 0x5555));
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
        let mut mid = [[0x5555i64; 64]; 32];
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
                    forward(tx_type, tx_sz, bd as u8, &resid, &mut coefs, &mut mid);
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
