//! AVX2 `quantize` and `dequant` kernels, see the module doc of `quant` for the bounds that
//! make them exact.

use crate::enc::quantize::ROUND_INTRA_Q8;
use crate::simd::x86::{load256_i32, store256_i32};
use crate::transform::DQ_STRIDE;
use std::arch::x86_64::*;

type V = __m256i;

/// The 8 values at `r[ at.. ]`, zeros past the end of `r`.
#[inline]
fn chunk(r: &[i32], at: usize) -> [i32; 8] {
    let mut t = [0; 8];
    for (d, &v) in t.iter_mut().zip(r.get(at..).unwrap_or(&[])) {
        *d = v;
    }
    t
}

/// The `f32` quantizer, the rounding offset and the dead-zone threshold `t` (a level is
/// nonzero exactly when `|c| >= t`) of the quantizer `q` (`1 <= q < 2^15`), in every lane.
#[inline]
#[target_feature(enable = "avx2")]
fn params(q: i32, shift: u32) -> (__m256, V, V) {
    let off = (q * ROUND_INTRA_Q8 as i32) >> 8;
    // `|c| << shift < q - off` is `|c| < ceil( ( q - off ) / 2^shift )` for integers.
    let t = ((q - off) + (1 << shift) - 1) >> shift;
    (
        _mm256_set1_ps(q as f32),
        _mm256_set1_epi32(off),
        _mm256_set1_epi32(t),
    )
}

/// `enc::quantize::quantize` of the `scan.len()` values of `coefs` in raster order, for a scan
/// that is a permutation of `0..scan.len()`: the levels land in `out[ 0..scan.len() ]`.
/// The caller guarantees `scan.len()` is a multiple of 8, at most 1024, at most the length of
/// `coefs` and `out`, and `1 <= dc_q, ac_q < 2^15`. `None` (the levels are then unspecified)
/// when some `|c| >= 2^21`: the `f32` quotient is exact only below `2^24 = ( |c| << shift ) +
/// offset`, and the caller takes the oracle.
#[target_feature(enable = "avx2")]
pub(super) fn quantize(
    coefs: &[i32],
    out: &mut [i32],
    dc_q: i32,
    ac_q: i32,
    shift: u32,
    scan: &[u16],
) -> Option<usize> {
    let n = scan.len();
    let sh = _mm_cvtsi32_si128(shift as i32);
    let (pa, pd) = (params(ac_q, shift), params(dc_q, shift));
    // Position 0 is the DC, lane 0 of the first vector.
    let p0 = (
        _mm256_blend_ps::<1>(pa.0, pd.0),
        _mm256_blend_epi32::<1>(pa.1, pd.1),
        _mm256_blend_epi32::<1>(pa.2, pd.2),
    );
    // One bit per position: the level is nonzero.
    let mut nz = [0u8; 128];
    let mut seen = _mm256_setzero_si256();
    let (cc, _) = coefs.as_chunks::<8>();
    let (oc, _) = out.as_chunks_mut::<8>();
    for (k, ((c, o), bits)) in cc.iter().zip(oc).zip(nz.iter_mut()).enumerate().take(n / 8) {
        let (q, off, t) = if k == 0 { p0 } else { pa };
        let c = load256_i32(c);
        let ab = _mm256_abs_epi32(c);
        seen = _mm256_or_si256(seen, ab);
        // `max( |c|, t ) == |c|` is `|c| >= t` on the unsigned values (`i32::MIN` is `2^31`).
        let m = _mm256_cmpeq_epi32(_mm256_max_epu32(ab, t), ab);
        *bits = _mm256_movemask_ps(_mm256_castsi256_ps(m)) as u8;
        let a = _mm256_add_epi32(_mm256_sll_epi32(ab, sh), off);
        let lv = _mm256_cvttps_epi32(_mm256_div_ps(_mm256_cvtepi32_ps(a), q));
        let s = _mm256_srai_epi32::<31>(c);
        store256_i32(o, _mm256_sub_epi32(_mm256_xor_si256(lv, s), s));
    }
    if _mm256_testz_si256(seen, _mm256_set1_epi32(-(1 << 21))) == 0 {
        return None;
    }
    // Walks the scan from the end, up to `n` bit tests; an inverse scan table and a
    // max over the set bits is the upgrade if the walk shows in a profile.
    let set = |p: u16| {
        nz.get(usize::from(p) >> 3)
            .is_some_and(|b| ((b >> (p & 7)) & 1) != 0)
    };
    Some(scan.iter().rposition(|&p| set(p)).map_or(0, |c| c + 1))
}

/// `Dequant::coef` of `quant[ i * tw + j ]` into `dq[ j * DQ_STRIDE + i ]` for `i < rows`,
/// `j < cols` (no quantizer matrix). The caller guarantees `rows, cols` in `1..=32`,
/// `cols <= tw`, `rows * tw <= quant.len()`, `dc_q, ac_q >= 0`, `shift <= 2` and `lim >= 1`.
#[target_feature(enable = "avx2")]
pub(super) fn dequant(
    quant: &[i32],
    tw: usize,
    (rows, cols): (usize, usize),
    (dc_q, ac_q): (i32, i32),
    shift: u32,
    lim: i32,
    dq: &mut [i32],
) {
    let qa = _mm256_set1_epi32(ac_q);
    let q0 = _mm256_blend_epi32::<1>(qa, _mm256_set1_epi32(dc_q));
    let (lo, hi) = (_mm256_set1_epi32(-lim), _mm256_set1_epi32(lim - 1));
    let sh = _mm_cvtsi32_si128(shift as i32);
    let low24 = _mm256_set1_epi32(0xFF_FFFF);
    for i in 0..rows {
        for j0 in (0..cols).step_by(8) {
            let c = load256_i32(&chunk(quant, i * tw + j0));
            let q = if i == 0 && j0 == 0 { q0 } else { qa };
            // `|quant| * q` mod 2^32 has the low 24 bits of the exact product.
            let prod = _mm256_mullo_epi32(_mm256_abs_epi32(c), q);
            let mag = _mm256_srl_epi32(_mm256_and_si256(prod, low24), sh);
            // The sign of the product is the sign of `quant` (`q >= 0`; a zero product is 0).
            let s = _mm256_srai_epi32::<31>(c);
            let v = _mm256_sub_epi32(_mm256_xor_si256(mag, s), s);
            let v = _mm256_min_epi32(_mm256_max_epi32(v, lo), hi);
            let mut t = [0i32; 8];
            store256_i32(&mut t, v);
            for (k, &x) in t.iter().enumerate().take(cols - j0) {
                if let Some(d) = dq.get_mut((j0 + k) * DQ_STRIDE + i) {
                    *d = x;
                }
            }
        }
    }
}
