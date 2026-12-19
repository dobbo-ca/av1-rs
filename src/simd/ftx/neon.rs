//! NEON `ftx` kernel: 4 `i32` lanes. Each 1D transform is the step by step transcription of
//! `fdct`'s (same index expressions) on vectors, the same as the AVX2 kernel; see the module doc
//! of `ftx` for why the rotation products are exact.

use crate::enc::fdct::{self, MID_LEN, MID_STRIDE};
use crate::simd::arm::{load_i32x4, store_i32x4};
use crate::transform::{
    Kind, Plan, SINPI_1_9, SINPI_2_9, SINPI_3_9, SINPI_4_9, brev, cos128, sin128,
};
use std::arch::aarch64::*;

type V = int32x4_t;
const L: usize = 4;

#[inline]
#[target_feature(enable = "neon")]
fn vsplat(x: i32) -> V {
    vdupq_n_s32(x)
}
#[inline]
#[target_feature(enable = "neon")]
fn vadd(a: V, b: V) -> V {
    vaddq_s32(a, b)
}
#[inline]
#[target_feature(enable = "neon")]
fn vsub(a: V, b: V) -> V {
    vsubq_s32(a, b)
}
#[inline]
#[target_feature(enable = "neon")]
fn vmul(a: V, b: V) -> V {
    vmulq_s32(a, b)
}
#[inline]
#[target_feature(enable = "neon")]
fn vand(a: V, b: V) -> V {
    vandq_s32(a, b)
}
#[inline]
#[target_feature(enable = "neon")]
fn vmin(a: V, b: V) -> V {
    vminq_s32(a, b)
}
#[inline]
#[target_feature(enable = "neon")]
fn vmax(a: V, b: V) -> V {
    vmaxq_s32(a, b)
}
/// Arithmetic shift right by `n < 32` (a negative `vshlq_s32` count).
#[inline]
#[target_feature(enable = "neon")]
fn vsra(a: V, n: u32) -> V {
    vshlq_s32(a, vdupq_n_s32(-(n as i32)))
}
#[inline]
#[target_feature(enable = "neon")]
fn vsll(a: V, n: u32) -> V {
    vshlq_s32(a, vdupq_n_s32(n as i32))
}
#[inline]
#[target_feature(enable = "neon")]
fn vload(a: &[i32; L]) -> V {
    load_i32x4(a)
}
#[inline]
#[target_feature(enable = "neon")]
fn vstore(a: &mut [i32; L], v: V) {
    store_i32x4(a, v)
}

/// `( sum v[ k ] * c[ k ] + 2048 ) >> 12`, narrowed to `i32` like the scalar code: each input is
/// split as `hi * 4096 + lo` (`0 <= lo < 4096`), so the sum is `sum c * hi + ( ( sum c * lo +
/// 2048 ) >> 12 )`, where the low sum is below `2^26` and the high sum wraps exactly like the
/// narrowing. Exact for every `i32` input.
#[inline]
#[target_feature(enable = "neon")]
fn lin<const K: usize>(v: [V; K], c: [i32; K]) -> V {
    let mask = vsplat(4095);
    let mut hi = vsplat(0);
    let mut lo = vsplat(2048);
    for (x, &ck) in v.iter().zip(&c) {
        let ck = vsplat(ck);
        hi = vadd(hi, vmul(vsra(*x, 12), ck));
        lo = vadd(lo, vmul(vand(*x, mask), ck));
    }
    vadd(hi, vsra(lo, 12))
}

/// `fdct::bt` on vectors. Indices are masked to `0..64`.
#[inline]
#[target_feature(enable = "neon")]
fn vbt<const N: usize>(t: &mut [V; N], a: i32, b: i32, angle: i32, flip: bool) {
    let (a, b) = ((a & 63) as usize, (b & 63) as usize);
    let (c, s) = (cos128(angle), sin128(angle));
    let (u, v) = (t[a], t[b]);
    let (x, y) = if flip { (v, u) } else { (u, v) };
    t[a] = lin([x, y], [c, s]);
    t[b] = lin([x, y], [-s, c]);
}

/// `fdct::ht` on vectors (wrapping, like the scalar). Indices are masked to `0..64`.
#[inline]
#[target_feature(enable = "neon")]
fn vht<const N: usize>(t: &mut [V; N], a: i32, b: i32, flip: bool) {
    let (a, b) = if flip { (b, a) } else { (a, b) };
    let (a, b) = ((a & 63) as usize, (b & 63) as usize);
    let (x, y) = (t[a], t[b]);
    t[a] = vadd(x, y);
    t[b] = vsub(x, y);
}

/// Transpose of `transform::inverse_dct` of length `1 << n`, `2 <= n <= 6`: its blocks in
/// reverse order. The outputs are in natural frequency order. The last layer of each 64-point
/// sub-transform could compute only its even outputs; left out for simplicity.
#[inline]
#[target_feature(enable = "neon")]
fn fwd_dct<const N: usize>(t: &mut [V; N], n: u32) {
    if n == 6 {
        for i in 0..32 {
            vht(t, i, 63 - i, false);
        }
        for i in 0..8 {
            vbt(t, 55 - i, 40 + i, 32, true);
        }
    }
    if n >= 5 {
        for i in 0..16 {
            vht(t, i, 31 - i, false);
        }
    }
    if n == 6 {
        for i in 0..8 {
            vht(t, 32 + i, 47 - i, false);
            vht(t, 48 + i, 63 - i, true);
        }
    }
    if n >= 5 {
        for i in 0..4 {
            vbt(t, 27 - i, 20 + i, 32, true);
        }
    }
    if n >= 4 {
        for i in 0..8 {
            vht(t, i, 15 - i, false);
        }
    }
    if n == 6 {
        for i in 0..8 {
            vbt(t, 59 - i, 36 + i, if i < 4 { 48 } else { 112 }, true);
        }
    }
    if n >= 5 {
        for i in 0..2 {
            for j in 0..4 {
                vht(t, 16 + i * 8 + j, 23 + i * 8 - j, i == 1);
            }
        }
    }
    if n >= 4 {
        for i in 0..2 {
            vbt(t, 13 - i, 10 + i, 32, true);
        }
    }
    if n >= 3 {
        for i in 0..4 {
            vht(t, i, 7 - i, false);
        }
    }
    if n == 6 {
        for i in 0..4 {
            for j in 0..4 {
                vht(t, 32 + 8 * i + j, 39 + 8 * i - j, i & 1 == 1);
            }
        }
    }
    if n >= 5 {
        for i in 0..4 {
            vbt(t, 29 - i, 18 + i, 48 + (i >> 1) * 64, true);
        }
    }
    if n >= 4 {
        for i in 0..2 {
            for j in 0..2 {
                vht(t, 8 + 4 * i + j, 11 + 4 * i - j, i == 1);
            }
        }
    }
    if n >= 3 {
        vbt(t, 6, 5, 32, true);
    }
    for i in 0..2 {
        vht(t, i, 3 - i, false);
    }
    if n == 6 {
        for i in 0..2 {
            for j in 0..4 {
                vbt(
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
                vht(t, 16 + 4 * i + j, 19 + 4 * i - j, i & 1 == 1);
            }
        }
    }
    if n >= 4 {
        for i in 0..2 {
            vbt(t, 14 - i, 9 + i, 48 + 64 * i, true);
        }
    }
    if n >= 3 {
        for i in 0..2 {
            vht(t, 4 + 2 * i, 5 + 2 * i, i == 1);
        }
    }
    for i in 0..2 {
        vbt(t, 2 * i, 2 * i + 1, 32 + 16 * i, i == 0);
    }
    if n == 6 {
        for i in 0..8 {
            for j in 0..2 {
                vht(t, 32 + i * 4 + j, 35 + i * 4 - j, i & 1 == 1);
            }
        }
    }
    if n >= 5 {
        for i in 0..2 {
            for j in 0..2 {
                vbt(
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
            vht(t, 8 + 2 * i, 9 + 2 * i, i & 1 == 1);
        }
    }
    if n >= 3 {
        for i in 0..2 {
            vbt(t, 4 + i, 7 - i, 56 - 32 * i, false);
        }
    }
    if n == 6 {
        for i in 0..4 {
            for j in 0..2 {
                vbt(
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
            vht(t, 16 + 2 * i, 17 + 2 * i, i & 1 == 1);
        }
    }
    if n >= 4 {
        for i in 0..4 {
            vbt(t, 8 + i, 15 - i, 12 + (brev(2, 3 - i) << 4), false);
        }
    }
    if n == 6 {
        for i in 0..16 {
            vht(t, 32 + i * 2, 33 + i * 2, i & 1 == 1);
        }
    }
    if n >= 5 {
        for i in 0..8 {
            vbt(t, 16 + i, 31 - i, 6 + (brev(3, 7 - i) << 3), false);
        }
    }
    if n == 6 {
        for i in 0..16 {
            vbt(t, 32 + i, 63 - i, 63 - 4 * brev(4, i), false);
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

/// Transpose of `transform::inverse_adst8`.
#[inline]
#[target_feature(enable = "neon")]
fn fwd_adst8<const N: usize>(t: &mut [V; N]) {
    adst_out_permute_t(t, 3);
    for i in 0..2 {
        vbt(t, 2 + 4 * i, 3 + 4 * i, 32, true);
    }
    for i in 0..2 {
        for j in 0..2 {
            vht(t, 4 * j + i, 2 + 4 * j + i, false);
        }
    }
    for i in 0..2 {
        vbt(t, 4 + 3 * i, 5 + i, 48 - 32 * i, true);
    }
    for i in 0..4 {
        vht(t, i, 4 + i, false);
    }
    for i in 0..4 {
        vbt(t, 2 * i, 2 * i + 1, 60 - 16 * i, true);
    }
    adst_in_permute_t(t, 3);
}

/// Transpose of `transform::inverse_adst16`.
#[inline]
#[target_feature(enable = "neon")]
fn fwd_adst16<const N: usize>(t: &mut [V; N]) {
    adst_out_permute_t(t, 4);
    for i in 0..4 {
        vbt(t, 2 + 4 * i, 3 + 4 * i, 32, true);
    }
    for i in 0..2 {
        for j in 0..4 {
            vht(t, 4 * j + i, 2 + 4 * j + i, false);
        }
    }
    for i in 0..2 {
        for j in 0..2 {
            vbt(t, 4 + 8 * j + 3 * i, 5 + 8 * j + i, 48 - 32 * i, true);
        }
    }
    for i in 0..4 {
        for j in 0..2 {
            vht(t, 8 * j + i, 4 + 8 * j + i, false);
        }
    }
    for i in 0..2 {
        vbt(t, 8 + 2 * i, 9 + 2 * i, 56 - 32 * i, true);
        vbt(t, 13 + 2 * i, 12 + 2 * i, 8 + 32 * i, true);
    }
    for i in 0..8 {
        vht(t, i, 8 + i, false);
    }
    for i in 0..8 {
        vbt(t, 2 * i, 2 * i + 1, 62 - 8 * i, true);
    }
    adst_in_permute_t(t, 4);
}

/// `fdct::adst_in_permute_t`, `n` is 3 or 4.
#[inline]
#[target_feature(enable = "neon")]
fn adst_in_permute_t<const N: usize>(t: &mut [V; N], n: u32) {
    let n0 = 1usize << n;
    let copy = *t;
    for (i, &v) in copy.iter().enumerate().take(n0) {
        let idx = if i & 1 == 1 { i - 1 } else { n0 - i - 1 };
        t[idx & 63] = v;
    }
}

/// `fdct::adst_out_permute_t`, `n` is 3 or 4.
#[inline]
#[target_feature(enable = "neon")]
fn adst_out_permute_t<const N: usize>(t: &mut [V; N], n: u32) {
    let n0 = 1usize << n;
    let copy = *t;
    let zero = vsplat(0);
    for (i, &v) in copy.iter().enumerate().take(n0) {
        let a = (i >> 3) & 1;
        let b = ((i >> 2) & 1) ^ ((i >> 3) & 1);
        let c = ((i >> 1) & 1) ^ ((i >> 2) & 1);
        let d = (i & 1) ^ ((i >> 1) & 1);
        let idx = ((d << 3) | (c << 2) | (b << 1) | a) >> (4 - n);
        t[idx & 63] = if i & 1 == 1 { vsub(zero, v) } else { v };
    }
}

/// `fdct::fwd_adst4`.
#[inline]
#[target_feature(enable = "neon")]
fn fwd_adst4<const N: usize>(t: &mut [V; N]) {
    let [x0, x1, x2, x3] = [t[0], t[1], t[2], t[3]];
    let (s1, s2, s3, s4) = (
        SINPI_1_9 as i32,
        SINPI_2_9 as i32,
        SINPI_3_9 as i32,
        SINPI_4_9 as i32,
    );
    t[0] = lin([x0, x1, x2, x3], [s1, s2, s3, s4]);
    t[1] = lin([x0, x1, x3], [s3, s3, -s3]);
    t[2] = lin([x0, x1, x2, x3], [s4, -s1, -s3, s2]);
    t[3] = lin([x0, x1, x2, x3], [s2, -s4, s3, -s1]);
}

/// `fdct::fwd_1d` on vectors.
#[inline]
#[target_feature(enable = "neon")]
fn fwd_1d<const N: usize>(t: &mut [V; N], kind: Kind, n: u32) {
    match (kind, n) {
        (Kind::Dct, 2..=6) => fwd_dct(t, n),
        (Kind::Adst, 2) => fwd_adst4(t),
        (Kind::Adst, 3) => fwd_adst8(t),
        (Kind::Adst, 4) => fwd_adst16(t),
        (Kind::Identity, 2..=5) => {
            for v in t.iter_mut().take(1 << n) {
                *v = match n {
                    2 => lin([*v], [5793]),
                    3 => vadd(*v, *v),
                    4 => lin([*v], [11586]),
                    // A logical shift: the scalar `wrapping_mul( 4 )` on every lane.
                    _ => vsll(*v, 2),
                };
            }
        }
        _ => {}
    }
}

/// `fdct::finish` on lanes (see there and `fdct::DIV181_MAGIC` for why the steps are exact):
/// the constants of one plan, built once per block.
struct Fin {
    half: uint32x4_t,
    /// The negated shift count of `vshlq_u32` (a logical shift right by `pow`).
    pow: V,
    /// The unsigned cap of `a`: `lim`, or `lim * 2896` for 2:1 sizes (before the division).
    cap: uint32x4_t,
    /// `lim - 1`, the positive end of the final clamp.
    max: V,
    rect: bool,
}

impl Fin {
    #[inline]
    #[target_feature(enable = "neon")]
    fn new(p: &Plan) -> Self {
        let (half, pow) = fdct::finish_consts(p);
        let lim = 1i32 << (7 + p.bit_depth);
        let cap = if p.rect { lim * 2896 } else { lim };
        Fin {
            half: vdupq_n_u32(half),
            pow: vsplat(-(pow as i32)),
            cap: vdupq_n_u32(cap as u32),
            max: vsplat(lim - 1),
            rect: p.rect,
        }
    }

    /// `fdct::finish( p, y )` of every lane of `y`, for every `i32`.
    #[inline]
    #[target_feature(enable = "neon")]
    fn apply(&self, y: V) -> V {
        let sign = vsra(y, 31);
        // `|y| + half` is below `2^32`: `abs` of `i32::MIN` reads as `2^31` unsigned.
        let a = vaddq_u32(vreinterpretq_u32_s32(vabsq_s32(y)), self.half);
        let a = vminq_u32(vshlq_u32(a, self.pow), self.cap);
        let q = if self.rect {
            // `floor( floor( a / 16 ) / 181 )` by the magic product in 64 bits; `a >> 4 < 2^28`
            // after the cap.
            let x = vshrq_n_u32::<4>(a);
            let m = vdupq_n_u32(fdct::DIV181_MAGIC);
            let lo = vshrq_n_u64::<36>(vmull_u32(vget_low_u32(x), vget_low_u32(m)));
            let hi = vshrq_n_u64::<36>(vmull_high_u32(x, m));
            vcombine_u32(vmovn_u64(lo), vmovn_u64(hi))
        } else {
            a
        };
        // Negate where `y < 0`, then the positive end of the clamp (`q <= lim`, so the
        // negative end holds).
        let d = vsub(veorq_s32(vreinterpretq_s32_u32(q), sign), sign);
        vmin(d, self.max)
    }
}

/// `Fin::apply` of `L` values, for the tests.
#[cfg(test)]
#[target_feature(enable = "neon")]
pub(super) fn finish4(p: &Plan, y: &[i32; L]) -> [i32; L] {
    let mut o = [0; L];
    vstore(&mut o, Fin::new(p).apply(vload(y)));
    o
}

/// `fdct::forward` for a plan from `fdct::plan` (so `src` and `out` are long enough).
#[target_feature(enable = "neon")]
pub(super) fn forward(p: &Plan, src: &[i32], out: &mut [i32], mid: &mut [i32; MID_LEN]) {
    match p.w().max(p.h()) {
        0..=8 => run::<8>(p, src, out, mid),
        9..=16 => run::<16>(p, src, out, mid),
        17..=32 => run::<32>(p, src, out, mid),
        _ => run::<64>(p, src, out, mid),
    }
}

/// `forward` with the transform array sized to the longest side `N`.
#[inline]
#[target_feature(enable = "neon")]
fn run<const N: usize>(p: &Plan, src: &[i32], out: &mut [i32], mid: &mut [i32; MID_LEN]) {
    let (w, h) = (p.w(), p.h());
    let (tw, th) = (w.min(32), h.min(32));
    let (a, b) = (fdct::col_shift(p), fdct::mid_shift(p));
    let zero = vsplat(0);
    let mut t = [zero; N];
    let (lo, hi) = (vsplat(-4096), vsplat(4096));
    let half = vsplat((1i32 << b) >> 1);
    let fin = Fin::new(p);

    // Column pass, lanes = columns j0..j0 + L. A load that runs past the end of `src` is padded
    // with zeros, and the lanes past `w` are not stored.
    let mut j0 = 0;
    while j0 < w {
        for (i, v) in t.iter_mut().enumerate().take(h) {
            let row = src.get(i * w + j0..).unwrap_or(&[]);
            let x = match row.first_chunk::<L>() {
                Some(c) => vload(c),
                None => {
                    let mut c = [0i32; L];
                    for (d, &s) in c.iter_mut().zip(row) {
                        *d = s;
                    }
                    vload(&c)
                }
            };
            *v = vsll(vmax(vmin(x, hi), lo), a);
        }
        fwd_1d(&mut t, p.col_kind, p.log2_h);
        let n = (w - j0).min(L);
        for (k, &v) in t.iter().enumerate().take(th) {
            let mut lanes = [0i32; L];
            vstore(&mut lanes, vsra(vadd(v, half), b));
            for (l, &x) in lanes.iter().enumerate().take(n) {
                if let Some(d) = mid.get_mut((j0 + l) * MID_STRIDE + k) {
                    *d = x;
                }
            }
        }
        j0 += L;
    }

    // Row pass, lanes = coded rows k0..k0 + L. `MID_STRIDE` is a multiple of `L`, so the loads
    // stay in the 32-entry column; the lanes past `th` are not stored.
    let mut k0 = 0;
    while k0 < th {
        for (j, v) in t.iter_mut().enumerate().take(w) {
            *v = match mid
                .get(j * MID_STRIDE + k0..)
                .and_then(|s| s.first_chunk::<L>())
            {
                Some(c) => vload(c),
                None => zero,
            };
        }
        fwd_1d(&mut t, p.row_kind, p.log2_w);
        let n = (th - k0).min(L);
        for (l, &v) in t.iter().enumerate().take(tw) {
            let mut lanes = [0i32; L];
            vstore(&mut lanes, fin.apply(v));
            for (i, &y) in lanes.iter().enumerate().take(n) {
                if let Some(o) = out.get_mut((k0 + i) * tw + l) {
                    *o = y;
                }
            }
        }
        k0 += L;
    }
}
