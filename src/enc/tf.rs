//! The temporal filter of the depth-1 hidden frame (`Prune::TF`, docs/inter-encoder.md 2.1):
//! the luma of its source blended toward the source of the frame before it in display order,
//! one weight per 16x16 block from libaom's decay terms, where a noise estimate of the source
//! reaches [`NOISE_MIN_Q8`]. Integer arithmetic only, so the output is the same on every CPU,
//! SIMD tier and thread count.

use super::Speed;
use super::api::Prune;
use super::inter::MvCost;
use super::motion::{
    Luma, Search, predict, prepass, quarter_size, reduce4, search_refine, search_seed, search_sub,
};
use super::rdo::{lambda, satd_mult};
use crate::cdf::CdfContext;
use crate::consts::EIGHTTAP;
use crate::decoder::check_cancel;
use crate::error::Error;
use crate::header::FrameHeader;
use crate::ledger::Ledger;
use crate::parallel::{lock, run_each};
use crate::quant::ac_q;
use crate::simd::Simd;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;

/// The side of the blocks the filter matches and weighs.
const BLOCK: usize = 16;

/// The least noise estimate (Q8, 8-bit units: sigma 1.0) of a frame that is filtered. A
/// calibration value.
pub(crate) const NOISE_MIN_Q8: u64 = 256;

/// The Sobel `|gx| + |gy|` (8-bit units) from which a pixel is an edge, left out of the noise
/// estimate.
const EDGE_LIMIT: u32 = 50;

/// `256 * (0.5 + ln(2 * i / 4 + 5))`, libaom's noise decay by `i`, the sigma in quarters.
const N_DECAY_Q8: [u16; 32] = [
    540, 564, 587, 607, 626, 644, 660, 676, 690, 704, 717, 730, 742, 753, 764, 775, 785, 794, 804,
    813, 821, 830, 838, 846, 853, 861, 868, 875, 882, 888, 895, 901,
];

/// `1024 * 2^(-i / 16)`.
const EXP2_Q10: [u16; 16] = [
    1024, 981, 939, 899, 861, 825, 790, 756, 724, 693, 664, 636, 609, 583, 558, 535,
];

/// libaom's noise estimate (Immerkaer's) of the luma `y`, over the interior pixels of every
/// 2nd row that are not edges: sigma in Q8, 8-bit units. `None` for fewer than 16 such pixels.
pub(crate) fn noise_q8(y: Luma<'_>, bit_depth: u8) -> Option<u64> {
    let shift = u32::from(bit_depth.saturating_sub(8));
    let row = |r: usize| {
        let start = r.saturating_mul(y.stride);
        y.px.get(start..start.saturating_add(y.w))
            .unwrap_or_default()
    };
    let (mut sum, mut n) = (0u64, 0u64);
    for r in (1..y.h.saturating_sub(1)).step_by(2) {
        let above = row(r - 1).array_windows::<3>();
        let rows = above.zip(row(r).array_windows::<3>());
        for ((a, b), c) in rows.zip(row(r + 1).array_windows::<3>()) {
            let [a0, a1, a2] = a.map(i32::from);
            let [b0, b1, b2] = b.map(i32::from);
            let [c0, c1, c2] = c.map(i32::from);
            let gx = (a0 - a2) + 2 * (b0 - b2) + (c0 - c2);
            let gy = (a0 - c0) + 2 * (a1 - c1) + (a2 - c2);
            if (gx.unsigned_abs() + gy.unsigned_abs()) >> shift >= EDGE_LIMIT {
                continue;
            }
            let lap = 4 * b1 - 2 * (a1 + c1 + b0 + b2) + (a0 + a2 + c0 + c2);
            sum += u64::from(lap.unsigned_abs());
            n += 1;
        }
    }
    // 1711 / 32 is 256 * sqrt( pi / 2 ) / 6.
    (n >= 16).then(|| (sum.saturating_mul(1711) / (32 * n)) >> shift)
}

/// The divisor of a block's error for `base_q_idx` and the frame's noise `sigma_q8`.
fn divisor(base_q_idx: u8, sigma_q8: u64) -> u64 {
    let q = u64::from(ac_q(i32::from(base_q_idx), 8).unsigned_abs());
    let qd_q16 = (q * q * 65536 / 6400).min(65536);
    let i = (sigma_q8 >> 6).min(31) as usize;
    20 * u64::from(N_DECAY_Q8.get(i).copied().unwrap_or(0)) * qd_q16
}

/// The Q10 weight of the prediction of a block of `area` samples whose squared error against
/// the source is `sse` (`shift` the bit depth above 8), against a source weight of 1024.
fn weight(sse: u64, area: u64, shift: u32, divisor: u64) -> u64 {
    let mse_q8 = ((sse >> (2 * shift)) << 8) / area.max(1);
    let x_q8 = (mse_q8.saturating_mul(1 << 24) / divisor.max(1)).min(1792);
    let y = (x_q8 * 369) >> 8;
    let e = EXP2_Q10.get(((y >> 4) & 15) as usize).copied();
    u64::from(e.unwrap_or(0)) >> (y >> 8)
}

/// `floor( 2^33 / d ) + 1`: `(n * r) >> 33` is `n / d` for `n` below 2^22 and `d` at most 2048.
fn reciprocal(d: u64) -> u64 {
    (1 << 33) / d.max(1) + 1
}

/// What every block of one call reads.
struct Filter<'a> {
    cur: Luma<'a>,
    prev: Luma<'a>,
    bit_depth: u8,
    cost: MvCost,
    satd_mult: u64,
    divisor: u64,
    speed: Speed,
    subpel5: bool,
    simd: Simd,
}

impl Filter<'_> {
    /// The block at `(x, y)` into `band`, the output rows from `y`: searched in `prev` from
    /// `seed` and zero, then blended with its prediction; copied when the search fails.
    fn block(&self, (x, y): (usize, usize), seed: [i32; 2], band: &mut [u16]) {
        let (w, h) = (self.cur.w, self.cur.h);
        let size = (BLOCK.min(w - x), BLOCK.min(h - y));
        let s = Search {
            src: self.cur,
            at: (x, y),
            pos: (x, y),
            size,
            reference: self.prev,
            filter: EIGHTTAP,
            bit_depth: self.bit_depth,
            cost: &self.cost,
            pred: [0; 2],
            satd_mult: self.satd_mult,
            speed: self.speed,
            integer: false,
            subpel5: self.subpel5,
            // Half sample only at `Fast`.
            quarter: false,
            simd: self.simd,
        };
        let mut pred = [0i32; BLOCK * BLOCK];
        let mut tmp = [0i32; (BLOCK + 7) * BLOCK];
        let found = search_seed(&s, &[seed, [0; 2]])
            .map(|start| search_refine(&s, start))
            .and_then(|(int, _)| search_sub(&s, int, &mut pred, &mut tmp))
            .and_then(|(v, _)| predict(&s, v.map(i32::from), &mut pred, &mut tmp));
        let max = (1i32 << self.bit_depth.min(16)) - 1;
        for p in &mut pred {
            *p = (*p).clamp(0, max);
        }
        let src = |i: usize| {
            let start = (y + i).saturating_mul(self.cur.stride).saturating_add(x);
            let row = self.cur.px.get(start..start.saturating_add(size.0));
            row.unwrap_or_default()
        };
        let rows = || pred.chunks_exact(size.0).take(size.1);
        let w_q10 = found.map_or(0, |()| {
            let mut sse = 0u64;
            for (i, p) in rows().enumerate() {
                for (&c, &p) in src(i).iter().zip(p) {
                    let d = u64::from((i32::from(c) - p).unsigned_abs());
                    sse += d * d;
                }
            }
            let shift = u32::from(self.bit_depth.saturating_sub(8));
            weight(sse, (size.0 * size.1) as u64, shift, self.divisor)
        });
        let d = 1024 + w_q10;
        let r = reciprocal(d);
        for (i, (out, p)) in band.chunks_mut(w).zip(rows()).enumerate() {
            let out = out.iter_mut().skip(x);
            for ((o, &c), &p) in out.zip(src(i)).zip(p) {
                let n = 1024 * u64::from(c) + w_q10 * u64::from(p.unsigned_abs()) + d / 2;
                *o = ((n * r) >> 33) as u16;
            }
        }
    }
}

/// The luma `cur` filtered against `prev` (the same size), rows packed: `sigma_q8` is
/// [`noise_q8`] of `cur` and `base_q_idx` the stream's, `rules` those of `Prune`. The output
/// stays charged to `ledger`, as the caller keeps it; the working memory is charged while it
/// lives.
///
/// # Errors
/// `AllocLimit`, `OutOfMemory`, `Cancelled`.
pub(crate) fn filter_luma(
    cur: Luma<'_>,
    prev: Luma<'_>,
    bit_depth: u8,
    sigma_q8: u64,
    base_q_idx: u8,
    speed: Speed,
    rules: u32,
    simd: Simd,
    ledger: &Ledger,
    max_threads: usize,
    cancel: &AtomicBool,
) -> Result<Vec<u16>, Error> {
    let (w, h) = (cur.w, cur.h);
    let area = w.checked_mul(h).ok_or(Error::AllocLimit)?;
    ledger.reserve(area.checked_mul(2).ok_or(Error::AllocLimit)?)?;
    let mut out = Vec::new();
    out.try_reserve_exact(area)
        .map_err(|_| Error::OutOfMemory)?;
    out.resize(area, 0u16);
    // The motion pre-pass of the two quarter planes, one vector per 64x64.
    let (w4, h4, n4) = quarter_size(w, h).ok_or(Error::AllocLimit)?;
    let mut cur4 = ledger.zeros::<u16>(n4)?;
    let mut prev4 = ledger.zeros::<u16>(n4)?;
    reduce4(cur, &mut cur4);
    reduce4(prev, &mut prev4);
    let quarter = |px| Luma {
        px,
        stride: w4,
        w: w4,
        h: h4,
    };
    let sb_cols = w.div_ceil(64);
    let sbs = sb_cols
        .checked_mul(h.div_ceil(64))
        .ok_or(Error::AllocLimit)?;
    let _vectors_held = ledger.charge(sbs.saturating_mul(size_of::<[i16; 2]>()))?;
    let mut vectors = Vec::new();
    vectors
        .try_reserve_exact(sbs)
        .map_err(|_| Error::OutOfMemory)?;
    vectors.resize(sbs, [0i16; 2]);
    prepass(quarter(&cur4), quarter(&prev4), &mut vectors, sb_cols);
    // The quarter planes would go back to the ledger's pool on drop and stay allocated while
    // the call codes its frames, uncharged there: free them now.
    drop((cur4, prev4));
    ledger.evict();
    let _cdf_held = ledger.charge(size_of::<CdfContext>())?;
    let filter = Filter {
        cur,
        prev,
        bit_depth,
        cost: MvCost::new(&CdfContext::new_boxed(), &FrameHeader::default()),
        satd_mult: satd_mult(lambda(base_q_idx, bit_depth)),
        divisor: divisor(base_q_idx, sigma_q8),
        speed,
        subpel5: rules & Prune::SUBPEL5 != 0,
        simd,
    };
    // One band per row of blocks; the band list grows with the height, so it is booked.
    let bands = h.div_ceil(BLOCK);
    let _bands_held = ledger.charge(bands.saturating_mul(size_of::<Mutex<&mut [u16]>>()))?;
    let mut chunks = Vec::new();
    chunks
        .try_reserve_exact(bands)
        .map_err(|_| Error::OutOfMemory)?;
    chunks.extend(
        out.chunks_mut(w.saturating_mul(BLOCK).max(1))
            .map(Mutex::new),
    );
    run_each(bands, max_threads, |b| {
        check_cancel(cancel)?;
        let Some(band) = chunks.get(b) else {
            return Ok(());
        };
        let mut band = lock(band);
        let y = b * BLOCK;
        for x in (0..w).step_by(BLOCK) {
            let v = vectors.get((y / 64) * sb_cols + x / 64);
            let seed = v.copied().unwrap_or_default().map(i32::from);
            filter.block((x, y), seed, &mut band);
        }
        Ok(())
    })?;
    drop(chunks);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A `w` x `h` plane of stride `w`.
    fn luma(px: &[u16], w: usize, h: usize) -> Luma<'_> {
        Luma {
            px,
            stride: w,
            w,
            h,
        }
    }

    /// The noise estimate of a flat 8- and 10-bit plane under hashed noise of -3 to 3 (8-bit
    /// units; sigma 2) is near sigma 2; a smooth gradient is below the gate.
    #[test]
    fn tf_noise_estimate() {
        let (w, h) = (128, 128);
        for bd in [8u8, 10] {
            let px: Vec<u16> = (0..(w * h) as u64)
                .map(|i| {
                    let z = i.wrapping_add(1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                    let z = (z ^ (z >> 31)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                    ((125 + (z >> 40) % 7) << (bd - 8)) as u16
                })
                .collect();
            let sigma = noise_q8(luma(&px, w, h), bd).unwrap();
            assert!((435..=589).contains(&sigma), "{bd}-bit {sigma}");
            let px: Vec<u16> = (0..w * h)
                .map(|i| ((i % w / 2 + i / w / 2 + 60) << (bd - 8)) as u16)
                .collect();
            let sigma = noise_q8(luma(&px, w, h), bd);
            assert!(sigma.is_none_or(|s| s < NOISE_MIN_Q8), "{bd}-bit {sigma:?}");
        }
        assert_eq!(noise_q8(luma(&[0; 16], 4, 4), 8), None);
    }

    /// The weight is 1024 without error, never increases with it and ends at 0; the worked
    /// example of q_idx 45, sigma 1.7 and an error of 6 per sample; the reciprocal gives the
    /// quotient of the division at the largest 10-bit dividends.
    #[test]
    fn tf_weights() {
        // With this divisor and one sample, `x_q8` is `sse`.
        let at = |x: u64| weight(x, 1, 0, 1 << 32);
        assert_eq!(at(0), 1024);
        for x in 1..=1792 {
            assert!(at(x) <= at(x - 1), "{x}");
        }
        assert_eq!((at(1792), at(u64::from(u32::MAX))), (0, 0));
        assert_eq!(weight(6 * 256, 256, 0, divisor(45, 435)), 790);
        for d in 1024..=2048u64 {
            let r = reciprocal(d);
            let k = ((1u64 << 22) - 1) / d;
            for n in [d - 1, d, k * d - 1, k * d, (1 << 22) - 1] {
                assert_eq!((n * r) >> 33, n / d, "{n} / {d}");
            }
        }
    }
}
