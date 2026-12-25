//! The motion search of docs/inter-encoder.md 4.5, on luma: the per-frame pre-pass against
//! `LAST_FRAME` on planes reduced to a quarter each way ([`reduce4`], [`prepass`]) and the
//! per-block search against one reference: the best seed, a window and a small diamond of whole
//! samples by SAD plus the MV rate (`search_int`), then half and quarter samples by the SATD
//! of the decoder's prediction (`mc::block_inter_prediction`, on the tier of `Search::simd`
//! through `simd::mc::prep`) plus the MV rate ([`search_sub`]).
//!
//! Integer arithmetic in a fixed order with fixed tie breaks (the lower score, then the earlier
//! candidate). The SAD is scalar, and the prediction and the SATD of every SIMD tier equal the
//! scalar ones, so the vectors are the same at every tier and thread count.

use super::Speed;
use super::inter::MvCost;
use super::rdo::satd_cost;
use crate::consts::MAX_SB_SIZE;
use crate::mc::{self, RefPlane};
use crate::mvpred::narrow_mv;
use crate::simd::Simd;
use crate::simd::mc::prep;
use crate::simd::satd::{Pred, satd, satd_pred};

/// How far the reference block of a searched vector may reach outside the frame, in luma
/// samples (docs/inter-encoder.md 4.5): the decoder clamps the reference position, so a farther
/// vector only repeats the edge.
pub(crate) const REF_MARGIN: isize = 128;

/// The pre-pass range each way around zero, in quarter-scale samples (64 luma samples).
const PREPASS_RANGE: i32 = 16;

/// [`REF_MARGIN`] at the quarter scale.
const PREPASS_MARGIN: isize = REF_MARGIN / 4;

/// A 64x64 superblock at the quarter scale.
const PREPASS_SB: usize = 16;

/// `satd_cost` of `8 * SAD` is `SAD << SAD_SHIFT` plus the rate term.
const SAD_SHIFT: u32 = 18;

/// A vector (`[ row, col ]`) and its score.
pub(crate) type Scored = ([i32; 2], u64);

/// A luma plane: `w` x `h` samples, rows `stride` apart in `px`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Luma<'a> {
    pub px: &'a [u16],
    pub stride: usize,
    pub w: usize,
    pub h: usize,
}

impl<'a> Luma<'a> {
    /// Up to `n` samples of row `y` from column `x`, cut to the plane (empty outside it).
    fn row(&self, (x, y): (usize, usize), n: usize) -> &'a [u16] {
        if y >= self.h {
            return &[];
        }
        let start = y.saturating_mul(self.stride).saturating_add(x);
        let n = n.min(self.w.saturating_sub(x));
        let row = self.px.get(start..).unwrap_or_default();
        row.get(..n).unwrap_or_default()
    }

    /// The sample at `(x, y)` clamped to the plane; 0 for an empty plane.
    fn sample(&self, x: usize, y: usize) -> u32 {
        let x = x.min(self.w.saturating_sub(1));
        let y = y.min(self.h.saturating_sub(1));
        let i = y.saturating_mul(self.stride).saturating_add(x);
        self.px.get(i).copied().map_or(0, u32::from)
    }
}

/// `(w4, h4, w4 * h4)` of the quarter scale of a `w` x `h` plane (`div_ceil( 4 )` each way);
/// `None` on overflow.
pub(crate) fn quarter_size(w: usize, h: usize) -> Option<(usize, usize, usize)> {
    let (w4, h4) = (w.div_ceil(4), h.div_ceil(4));
    Some((w4, h4, w4.checked_mul(h4)?))
}

/// The 2x2 box of the 2x2 box of `src`, in integers: `half[ y ][ x ]` is the sum of the 2x2
/// samples of `src` at `( 2x, 2y )` plus 2, shifted right by 2, and `out` is the same of `half`;
/// at both scales a read past the last row or column repeats it. `out` holds rows of `w4`
/// samples ([`quarter_size`]); a short `out` is filled as far as it goes.
pub(crate) fn reduce4(src: Luma<'_>, out: &mut [u16]) {
    let (w2, h2) = (src.w.div_ceil(2), src.h.div_ceil(2));
    let (w4, h4) = (w2.div_ceil(2), h2.div_ceil(2));
    if w4 == 0 || h4 == 0 {
        return;
    }
    let half = |x: usize, y: usize| {
        let (x, y) = (2 * x.min(w2 - 1), 2 * y.min(h2 - 1));
        let s = src.sample(x, y) + src.sample(x + 1, y);
        (s + src.sample(x, y + 1) + src.sample(x + 1, y + 1) + 2) >> 2
    };
    for (y, row) in out.chunks_mut(w4).take(h4).enumerate() {
        for (x, o) in row.iter_mut().enumerate() {
            let s = half(2 * x, 2 * y)
                + half(2 * x + 1, 2 * y)
                + half(2 * x, 2 * y + 1)
                + half(2 * x + 1, 2 * y + 1);
            *o = ((s + 2) >> 2) as u16;
        }
    }
}

/// Whether a reference block of `len` samples at `p`, moved by `lo` whole samples (its first
/// sample) and `hi` (its last sample, one more for a fractional vector), stays within a plane of
/// `n` samples plus `margin` on each side.
fn inside(p: usize, (lo, hi): (i32, i32), len: usize, n: usize, margin: isize) -> bool {
    let p = p as isize;
    p + lo as isize >= -margin && p + hi as isize + len as isize <= n as isize + margin
}

/// The SAD of the `w` x `h` block of `src` at `at` (cut to `src`) against the block of `r` whose
/// top-left is `(x, y)`, the reads of `r` clamped to the plane as 7.11.3.3 clamps the reference
/// position, so it is the SAD of the prediction of a whole-sample vector. It stops once the sum
/// is above `limit`. With `step` above 1 it sums every `step`th row only and scales by `step`.
fn sad(
    src: Luma<'_>,
    at: (usize, usize),
    r: Luma<'_>,
    (x, y): (isize, isize),
    (w, h): (usize, usize),
    limit: u64,
    step: usize,
) -> u64 {
    let scale = step.max(1) as u64;
    let limit = limit / scale;
    let (Some(last_x), Some(last_y)) = (r.w.checked_sub(1), r.h.checked_sub(1)) else {
        return u64::MAX;
    };
    let (last_x, last_y) = (last_x as isize, last_y as isize);
    let mut sum = 0u64;
    for i in (0..h).step_by(step.max(1)) {
        let s = src.row((at.0, at.1.saturating_add(i)), w);
        let rrow = r.row((0, (y + i as isize).clamp(0, last_y) as usize), r.w);
        // At most 128 x 65535 per row.
        let mut row = 0u32;
        if x >= 0 && x + s.len() as isize <= last_x + 1 {
            let rrow = rrow.get(x as usize..).unwrap_or_default();
            for (&a, &b) in s.iter().zip(rrow) {
                row += u32::from(a.abs_diff(b));
            }
        } else {
            for (j, &a) in s.iter().enumerate() {
                let rx = (x + j as isize).clamp(0, last_x) as usize;
                row += u32::from(a.abs_diff(rrow.get(rx).copied().unwrap_or(a)));
            }
        }
        sum += u64::from(row);
        if sum > limit {
            break;
        }
    }
    sum.saturating_mul(scale)
}

/// The cheapest of `seeds` mapped by `round`, each scored by `score( v, best )`: `None` for a
/// vector out of range, else its score or, once it cannot be below `best`, any value at least
/// `best`. Ties go to the earlier seed; a repeat is not scored again. `None` when no seed is in
/// range.
fn best_seed<F>(
    seeds: &[[i32; 2]],
    round: fn([i32; 2]) -> [i32; 2],
    score: &mut F,
) -> Option<Scored>
where
    F: FnMut([i32; 2], u64) -> Option<u64>,
{
    let mut best: Option<Scored> = None;
    for (i, &seed) in seeds.iter().enumerate() {
        let v = round(seed);
        if seeds.iter().take(i).any(|&p| round(p) == v) {
            continue;
        }
        let b = best.map_or(u64::MAX, |(_, c)| c);
        if let Some(c) = score(v, b).filter(|&c| c < b) {
            best = Some((v, c));
        }
    }
    best
}

/// The small diamond of docs/inter-encoder.md 4.5 step 3 from `start`: the neighbours at `step`
/// above, left, right and below the centre (those more than `radius` from `centre` in a
/// component, and the previous centre, left out), each scored by `score` as in [`best_seed`].
/// The cheapest one strictly cheaper than the centre (ties to the earlier) becomes the centre,
/// until the centre wins. The score falls at every move, so it ends.
fn diamond<F>(start: Scored, step: i32, window: ([i32; 2], i32), score: &mut F) -> Scored
where
    F: FnMut([i32; 2], u64) -> Option<u64>,
{
    let (centre, radius) = window;
    let (mut best, mut prev) = (start, None);
    loop {
        let from = best.0;
        for [dy, dx] in [[-step, 0], [0, -step], [0, step], [step, 0]] {
            let v = [from[0] + dy, from[1] + dx];
            let far = (v[0] - centre[0]).abs() > radius || (v[1] - centre[1]).abs() > radius;
            if far || prev == Some(v) {
                continue;
            }
            let b = best.1;
            if let Some(c) = score(v, b).filter(|&c| c < b) {
                best = (v, c);
            }
        }
        if best.0 == from {
            return best;
        }
        prev = Some(from);
    }
}

/// The whole-sample window searched in full around the best seed, in samples each way (at most
/// the diamond's radius): the pre-pass vector is known to one quarter-scale sample (4 luma
/// samples), and a textured block's SAD has local minima a sample apart that the small diamond
/// does not cross.
const WINDOW: i32 = 4;

/// Every whole-sample vector within `r` samples of `start` in raster order (row, then column),
/// each scored by `score` as in [`best_seed`]; one strictly cheaper than the best so far
/// replaces it.
fn window<F>(start: Scored, r: i32, score: &mut F) -> Scored
where
    F: FnMut([i32; 2], u64) -> Option<u64>,
{
    let mut best = start;
    for dy in -r..=r {
        for dx in -r..=r {
            let v = [start.0[0] + dy * 8, start.0[1] + dx * 8];
            if v == start.0 {
                continue;
            }
            if let Some(c) = score(v, best.1).filter(|&c| c < best.1) {
                best = (v, c);
            }
        }
    }
    best
}

/// The pre-pass of docs/inter-encoder.md 4.5: per 64x64 superblock (16x16 at the quarter scale,
/// cut at the edge) in raster order of the frame, the SAD search of `src4` against `last4` (both
/// from [`reduce4`]) within [`PREPASS_RANGE`] quarter samples of zero, the reference block within
/// `last4` plus [`PREPASS_MARGIN`]: the best of the seeds zero, the left and the above
/// superblock's result, then the diamond with steps of one quarter sample. Writes
/// `out[ r * sb_cols + c ]` in 1/8 luma samples (the quarter-scale vector times 32). Serial, in
/// integers and a fixed order: the same at every thread count. Returns the sum over the
/// superblocks of the SAD of the chosen vector (0 for a superblock with none).
pub(crate) fn prepass(
    src4: Luma<'_>,
    last4: Luma<'_>,
    out: &mut [[i16; 2]],
    sb_cols: usize,
) -> u64 {
    if sb_cols == 0 {
        return 0;
    }
    let mut sad_sum = 0u64;
    for k in 0..out.len() {
        let (r, c) = (k / sb_cols, k % sb_cols);
        let at = (c * PREPASS_SB, r * PREPASS_SB);
        let size = (
            PREPASS_SB.min(src4.w.saturating_sub(at.0)),
            PREPASS_SB.min(src4.h.saturating_sub(at.1)),
        );
        let (x, y) = (at.0 as isize, at.1 as isize);
        let mut score = |v: [i32; 2], best: u64| -> Option<u64> {
            if !inside(at.0, (v[1], v[1]), size.0, last4.w, PREPASS_MARGIN)
                || !inside(at.1, (v[0], v[0]), size.1, last4.h, PREPASS_MARGIN)
            {
                return None;
            }
            let p = (x + v[1] as isize, y + v[0] as isize);
            Some(sad(src4, at, last4, p, size, best.saturating_sub(1), 1))
        };
        // The neighbours' results at the quarter scale; a missing one repeats zero.
        let seed = |m: Option<&[i16; 2]>| m.map_or([0; 2], |m| m.map(|x| i32::from(x) >> 5));
        let left = k.checked_sub(1).filter(|_| c > 0).and_then(|i| out.get(i));
        let above = k.checked_sub(sb_cols).and_then(|i| out.get(i));
        let seeds = [[0; 2], seed(left), seed(above)];
        let best = best_seed(&seeds, |v| v, &mut score);
        let best = best.map(|b| diamond(b, 1, ([0; 2], PREPASS_RANGE), &mut score));
        if let Some(o) = out.get_mut(k) {
            *o = best.map_or([0; 2], |(v, _)| v.map(|x| (x * 32) as i16));
        }
        sad_sum = sad_sum.saturating_add(best.map_or(0, |(_, s)| s));
    }
    sad_sum
}

/// The per-block search of docs/inter-encoder.md 4.5 steps 2 to 4 for one block against one
/// reference's luma (`search_int`, [`search_sub`]).
#[derive(Clone, Copy)]
pub(crate) struct Search<'a> {
    /// The source luma (a tile's image is fine) and the block's top-left in it.
    pub src: Luma<'a>,
    pub at: (usize, usize),
    /// The block's top-left in the frame (the reference's coordinates) and its size in luma
    /// samples.
    pub pos: (usize, usize),
    pub size: (usize, usize),
    /// The reference's luma: its `w` x `h` is the frame size (the encoder never scales a
    /// reference), so it is both `ref_size` and `frame_size` of `mc::scale_mv`.
    pub reference: Luma<'a>,
    /// `interpolation_filter` of the frame header, `EIGHTTAP` for `SWITCHABLE` (both directions).
    pub filter: u8,
    pub bit_depth: u8,
    /// The MV rate: the costs of the superblock, `PredMv` of `RefMvIdx` 0.
    pub cost: &'a MvCost,
    pub pred: [i32; 2],
    /// `rdo::satd_mult` of the RD lambda.
    pub satd_mult: u64,
    pub speed: Speed,
    /// `force_integer_mv`: no sub-pixel steps.
    pub integer: bool,
    /// `Prune::SUBPEL5`: 5 points per sub-pixel step, not 8 ([`sub_step`]).
    pub subpel5: bool,
    /// `Prune::BESTSUB`: the quarter step at `Fast` too.
    pub quarter: bool,
    pub simd: Simd,
}

impl Search<'_> {
    /// The MV rate of `v` (1/8 samples) against `pred` in `cost`; `None` when `v` is out of
    /// range: a component beyond the spec's range, a difference [`MvCost::cost`] refuses (an odd
    /// one without `allow_high_precision_mv`, a fraction with `force_integer_mv`), or the
    /// reference block reaching more than [`REF_MARGIN`] outside the reference.
    fn rate(&self, v: [i32; 2]) -> Option<u32> {
        if narrow_mv(v).is_err() {
            return None;
        }
        let (x, y) = (v[1] >> 3, v[0] >> 3);
        let (x1, y1) = ((v[1] + 7) >> 3, (v[0] + 7) >> 3);
        if !inside(
            self.pos.0,
            (x, x1),
            self.size.0,
            self.reference.w,
            REF_MARGIN,
        ) || !inside(
            self.pos.1,
            (y, y1),
            self.size.1,
            self.reference.h,
            REF_MARGIN,
        ) {
            return None;
        }
        let diff = [
            v[0].saturating_sub(self.pred[0]),
            v[1].saturating_sub(self.pred[1]),
        ];
        Some(self.cost.cost(diff)).filter(|&r| r != u32::MAX)
    }
}

/// The SATD of the source block of `s` against its prediction with the vector `v` (7.11.3.3
/// and 7.11.3.4 as the decoder runs them on the reference, then `Clip1`); samples outside the
/// source image count 0. `pred` is `w * h` long, `tmp` the scratch of
/// `mc::block_inter_prediction`.
fn pred_satd(s: &Search<'_>, v: [i32; 2], pred: &mut [i32], tmp: &mut [i32]) -> Option<u64> {
    let (w, h) = s.size;
    let mv = narrow_mv(v).ok()?;
    let rw = u32::try_from(s.reference.w).ok()?;
    let size = (rw, u32::try_from(s.reference.h).ok()?);
    let r = RefPlane {
        px: s.reference.px,
        stride: s.reference.stride,
        last_x: s.reference.w.checked_sub(1)?,
        last_y: s.reference.h.checked_sub(1)?,
    };
    let pos = mc::scale_mv::<true>(s.pos, mv, (0, 0), size, size);
    let round = mc::rounding(u32::from(s.bit_depth), false);
    prep(s.simd, &r, pos, s.size, [s.filter; 2], round, pred, tmp);
    // Inside the source image the kernels subtract as they transform.
    let (x, y) = s.at;
    if x.saturating_add(w) <= s.src.w && y.saturating_add(h) <= s.src.h {
        let at = y.saturating_mul(s.src.stride).saturating_add(x);
        let src = s.src.px.get(at..).unwrap_or_default();
        let p = Pred::Unclipped(pred);
        if let Some(d) = satd_pred(s.simd, src, s.src.stride, p, w, h, s.bit_depth) {
            return Some(d);
        }
    }
    // Both terms in [ 0, 2^bd ), so |r| < 2^bd as `satd` requires.
    let max = (1i32 << s.bit_depth.min(16)) - 1;
    for (i, row) in pred.chunks_exact_mut(w.max(1)).enumerate() {
        let src = s.src.row((s.at.0, s.at.1.saturating_add(i)), w);
        for (j, p) in row.iter_mut().enumerate() {
            let q = (*p).clamp(0, max);
            *p = src.get(j).map_or(0, |&a| i32::from(a).min(max) - q);
        }
    }
    Some(satd(s.simd, pred, w, h, s.bit_depth))
}

/// Steps 2 and 3 of docs/inter-encoder.md 4.5 for the block of `s`: the best whole-sample
/// vector, in 1/8 samples, and its score, from `seeds` (1/8 samples, in the order stack, zero,
/// pre-pass):
/// - the seeds rounded to whole samples (ties up), each scored by `satd_cost( 8 * SAD, rate,
///   satd_mult )` with the rate of [`Search::rate`]; the cheapest, ties to the earlier;
/// - every whole sample within [`WINDOW`] of it ([`window`]; not at `Fast`), then from the best
///   of those the small diamond of whole samples within a radius by speed (`Slow` 32, `Default`
///   16, `Quick` 8, `Fast` 4 samples of the best seed), until the centre wins.
///
/// At `Fast` the SAD is that of every other row, doubled. A SAD is cut short only once it cannot
/// win. `None` when no seed is in range or the block is empty. [`search_seed`] then
/// [`search_refine`].
#[cfg(test)]
pub(crate) fn search_int(s: &Search<'_>, seeds: &[[i32; 2]]) -> Option<Scored> {
    search_seed(s, seeds).map(|start| search_refine(s, start))
}

/// The first part of `search_int`: the cheapest seed and its score. `None` when no seed is in
/// range or the block is empty.
pub(crate) fn search_seed(s: &Search<'_>, seeds: &[[i32; 2]]) -> Option<Scored> {
    let (w, h) = s.size;
    if w == 0 || h == 0 {
        return None;
    }
    let round: fn([i32; 2]) -> [i32; 2] = |v| v.map(|c| c.saturating_add(4) & !7);
    best_seed(seeds, round, &mut |v, best| sad_score(s, v, best))
}

/// The rest of `search_int` from the seed `start` of [`search_seed`]: the window (not at
/// `Fast`), then the diamond.
pub(crate) fn search_refine(s: &Search<'_>, start: Scored) -> Scored {
    let radius = match s.speed {
        Speed::Slow => 32,
        Speed::Default => 16,
        Speed::Quick => 8,
        Speed::Fast => 4,
    };
    let mut score = |v, best| sad_score(s, v, best);
    let from = if s.speed == Speed::Fast {
        start
    } else {
        window(start, WINDOW.min(radius), &mut score)
    };
    diamond(from, 8, (start.0, radius * 8), &mut score)
}

/// The score of the whole-sample vector `v` of `search_int` for the block of `s`:
/// `satd_cost( 8 * SAD, rate, satd_mult )`, or once it cannot be below `best` any value at least
/// `best`. `None` for a vector out of range.
fn sad_score(s: &Search<'_>, v: [i32; 2], best: u64) -> Option<u64> {
    let rate = s.rate(v)?;
    let base = satd_cost(0, rate, s.satd_mult);
    if base >= best {
        return Some(base);
    }
    // The largest SAD whose score is below `best`.
    let limit = (best - base - 1) >> SAD_SHIFT;
    let (x, y) = (s.pos.0 as isize, s.pos.1 as isize);
    let p = (x + (v[1] >> 3) as isize, y + (v[0] >> 3) as isize);
    let step = if s.speed == Speed::Fast { 2 } else { 1 };
    let sum = sad(s.src, s.at, s.reference, p, s.size, limit, step);
    Some(satd_cost(sum.saturating_mul(8), rate, s.satd_mult))
}

/// One step of [`search_sub`] from `start` at `step` (1/8 samples), each point scored by
/// `score` (`None` for a vector out of range, which never wins): without `five` the 8
/// neighbours in raster order; with it (`Prune::SUBPEL5`) the neighbours above, left, right and
/// below, then the one diagonal between the cheaper of above and below and the cheaper of left
/// and right (ties to above and to left). A point replaces the best only when strictly cheaper.
fn sub_step<F>(start: Scored, step: i32, five: bool, score: &mut F) -> Scored
where
    F: FnMut([i32; 2]) -> Option<u64>,
{
    let from = start.0;
    let mut best = start;
    let mut at = |d: [i32; 2], best: &mut Scored| {
        let v = [from[0] + d[0] * step, from[1] + d[1] * step];
        let c = score(v).unwrap_or(u64::MAX);
        if c < best.1 {
            *best = (v, c);
        }
        c
    };
    if five {
        let axes = [[-1, 0], [0, -1], [0, 1], [1, 0]];
        let [up, left, right, down] = axes.map(|d| at(d, &mut best));
        let diag = [
            if up <= down { -1 } else { 1 },
            if left <= right { -1 } else { 1 },
        ];
        at(diag, &mut best);
        return best;
    }
    for dy in -1..=1 {
        for dx in -1..=1 {
            if dy != 0 || dx != 0 {
                at([dy, dx], &mut best);
            }
        }
    }
    best
}

/// Step 4 of docs/inter-encoder.md 4.5 for the block of `s` from the whole-sample vector `int`
/// of `search_int`: without `integer`, the 8 neighbours at half a sample, then (not at
/// `Fast` without `quarter`) at a quarter, in raster order around the best (with `subpel5` the
/// 5 points of [`sub_step`]), each scored by `satd_cost( SATD, rate, satd_mult )` of the
/// decoder's prediction ([`pred_satd`]); a neighbour replaces the best only when strictly
/// cheaper. Returns the vector and whether this sub-pixel search ran (not
/// with `integer`, a block over 64 samples, short scratch or `int` out of range, which keep
/// `int`).
///
/// `pred` and `tmp` are the scratch of `mc::block_inter_prediction` (at least `w * h` and
/// `( h + 7 ) * w` long). `None` for an `int` the decoder refuses.
pub(crate) fn search_sub(
    s: &Search<'_>,
    int: [i32; 2],
    pred: &mut [i32],
    tmp: &mut [i32],
) -> Option<([i16; 2], bool)> {
    let whole = narrow_mv(int).ok().map(|v| (v, false));
    let (w, h) = s.size;
    let Some(n) = w.checked_mul(h) else {
        return whole;
    };
    let need = h.checked_add(7).and_then(|r| r.checked_mul(w));
    let room = need.is_some_and(|k| tmp.len() >= k);
    let sub = !s.integer && w <= MAX_SB_SIZE && h <= MAX_SB_SIZE && room;
    let pred = match pred.get_mut(..n) {
        Some(p) if sub => p,
        _ => return whole,
    };
    let mut satd_score = |v: [i32; 2]| -> Option<u64> {
        let rate = s.rate(v)?;
        Some(satd_cost(pred_satd(s, v, pred, tmp)?, rate, s.satd_mult))
    };
    let Some(c) = satd_score(int) else {
        return whole;
    };
    let mut best = (int, c);
    let halves = if s.speed == Speed::Fast && !s.quarter {
        1
    } else {
        2
    };
    for step in [4, 2].into_iter().take(halves) {
        best = sub_step(best, step, s.subpel5, &mut satd_score);
    }
    narrow_mv(best.0).ok().map(|v| (v, true))
}

/// The `NEWMV` vector of docs/inter-encoder.md 4.5 steps 2 to 4 for the block of `s`:
/// `search_int` from `seeds`, then [`search_sub`].
#[cfg(test)]
pub(crate) fn search_block(
    s: &Search<'_>,
    seeds: &[[i32; 2]],
    pred: &mut [i32],
    tmp: &mut [i32],
) -> Option<[i16; 2]> {
    let (int, _) = search_int(s, seeds)?;
    search_sub(s, int, pred, tmp).map(|(v, _)| v)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cdf::CdfContext;
    use crate::consts::EIGHTTAP;
    use crate::enc::rdo::{lambda, satd_mult};
    use crate::header::FrameHeader;
    use crate::mc::{INTERMEDIATE_LEN, PRED_LEN};

    /// A triangle wave of period `p`: 0 up to `p` and back.
    fn tri(v: i32, p: i32) -> i32 {
        (2 * v.rem_euclid(p) - p).abs()
    }

    /// A smooth texture of `bd` bits at any `(x, y)`: no period is below 136 samples, so at the
    /// quarter scale of the pre-pass a shift of a few tens of samples has no false minimum. It
    /// is piecewise planar, so at full scale the small diamond can stop on the line of near-zero
    /// SAD of a planar area: the search test uses `value_noise`.
    fn texture(x: i32, y: i32, bd: u8) -> u16 {
        let v = (tri(x, 160) + tri(y, 136)) * 3 / 4 + tri(x + 2 * y, 232) / 8;
        (v << (bd - 8)) as u16
    }

    /// Value noise of `bd` bits at `(x, y)`, both at least 0: pseudo-random levels on a grid of
    /// 6 samples, interpolated bilinearly. Every 16x16 area has gradients in many directions, so
    /// the SAD has one minimum within a few samples and the small diamond from zero reaches it.
    fn value_noise(x: i32, y: i32, bd: u8) -> u16 {
        let g = |i: i32, j: i32| (i * i * 37 + j * j * 91 + i * j * 53 + i * 17 + j * 29) % 251;
        let (i, j, a, b) = (x / 6, y / 6, x % 6, y % 6);
        let top = g(i, j) * (6 - a) + g(i + 1, j) * a;
        let bottom = g(i, j + 1) * (6 - a) + g(i + 1, j + 1) * a;
        let v = (top * (6 - b) + bottom * b) / 36;
        (v << (bd - 8)) as u16
    }

    /// A `w` x `h` plane (stride `w`) of `f( x, y )`.
    fn plane(w: usize, h: usize, f: impl Fn(i32, i32) -> u16) -> Vec<u16> {
        (0..w * h)
            .map(|i| f((i % w) as i32, (i / w) as i32))
            .collect()
    }

    /// `px` as a `w` x `h` plane of stride `w`.
    fn luma(px: &[u16], w: usize, h: usize) -> Luma<'_> {
        Luma {
            px,
            stride: w,
            w,
            h,
        }
    }

    /// The 2x2 box filter of the `w` x `h` plane `p`, the last row and column repeated.
    fn box2(p: &[u32], w: usize, h: usize) -> (Vec<u32>, usize, usize) {
        let (w2, h2) = (w.div_ceil(2), h.div_ceil(2));
        let at = |x: usize, y: usize| p[y.min(h - 1) * w + x.min(w - 1)];
        let out = (0..w2 * h2)
            .map(|i| {
                let (x, y) = (2 * (i % w2), 2 * (i / w2));
                (at(x, y) + at(x + 1, y) + at(x, y + 1) + at(x + 1, y + 1) + 2) >> 2
            })
            .collect();
        (out, w2, h2)
    }

    /// `reduce4` is the 2x2 box filter twice, also for odd sizes and a stride above the width.
    #[test]
    fn reduce4_is_two_box_filters() {
        for (w, h) in [(13, 9), (1, 1), (6, 5), (8, 8), (2, 7)] {
            let stride = w + 3;
            let px: Vec<u16> = (0..stride * h).map(|i| (i * 31 % 1021) as u16).collect();
            let dense: Vec<u32> = (0..w * h)
                .map(|i| u32::from(px[(i / w) * stride + i % w]))
                .collect();
            let (half, w2, h2) = box2(&dense, w, h);
            let (want, _, _) = box2(&half, w2, h2);
            let (_, _, n4) = quarter_size(w, h).unwrap();
            assert_eq!(want.len(), n4);
            let mut got = vec![0u16; n4];
            let src = Luma {
                px: &px,
                stride,
                w,
                h,
            };
            reduce4(src, &mut got);
            let want: Vec<u16> = want.iter().map(|&v| v as u16).collect();
            assert_eq!(got, want, "{w}x{h}");
        }
    }

    /// The pre-pass finds a whole-sample shift (a multiple of 4, so the quarter planes shift
    /// exactly) in every superblock whose reference block is inside LAST.
    #[test]
    fn prepass_finds_a_global_shift() {
        let (w, h) = (512, 256);
        for bd in [8, 10] {
            // The source is LAST 28 samples left and 12 down: the vector [ 12, -28 ] samples.
            let last = plane(w, h, |x, y| texture(x, y, bd));
            let src = plane(w, h, |x, y| texture(x - 28, y + 12, bd));
            let (w4, h4, n4) = quarter_size(w, h).unwrap();
            let (mut last4, mut src4) = (vec![0; n4], vec![0; n4]);
            reduce4(luma(&last, w, h), &mut last4);
            reduce4(luma(&src, w, h), &mut src4);
            let sb_cols = w.div_ceil(64);
            let mut out = vec![[0i16; 2]; sb_cols * h.div_ceil(64)];
            let (s4, l4) = (luma(&src4, w4, h4), luma(&last4, w4, h4));
            prepass(s4, l4, &mut out, sb_cols);
            for (k, v) in out.iter().enumerate() {
                // The quarter-scale reference block, 7 left and 3 down, is inside from the
                // second column and down to the third row.
                if k % sb_cols >= 1 && k / sb_cols <= 2 {
                    assert_eq!(*v, [96, -224], "{bd} bits, superblock {k}");
                }
            }
        }
    }

    /// The plane `last` (`w` x `h`, multiples of 64) predicted with `v` (1/8 samples) by the
    /// decoder's prediction: a source whose SATD at `v` is 0.
    fn predicted(last: &[u16], (w, h): (usize, usize), v: [i16; 2], bd: u8) -> Vec<u16> {
        let r = RefPlane {
            px: last,
            stride: w,
            last_x: w - 1,
            last_y: h - 1,
        };
        let size = (w as u32, h as u32);
        let round = mc::rounding(u32::from(bd), false);
        let (mut pred, mut tmp) = (vec![0; PRED_LEN], vec![0; INTERMEDIATE_LEN]);
        let mut out = vec![0; w * h];
        let max = (1i32 << bd) - 1;
        for y in (0..h).step_by(64) {
            for x in (0..w).step_by(64) {
                let pos = mc::scale_mv::<true>((x, y), v, (0, 0), size, size);
                mc::block_inter_prediction::<true>(
                    &r,
                    pos,
                    (64, 64),
                    [EIGHTTAP; 2],
                    round,
                    &mut pred,
                    &mut tmp,
                );
                let (rows, _) = pred.as_chunks::<64>();
                for (i, row) in rows.iter().take(64).enumerate() {
                    for (j, &p) in row.iter().enumerate() {
                        out[(y + i) * w + x + j] = p.clamp(0, max) as u16;
                    }
                }
            }
        }
        out
    }

    /// A source and LAST of `w` x `h` luma samples of `bd` bits, with the MV costs of the
    /// default CDFs.
    struct Case {
        src: Vec<u16>,
        last: Vec<u16>,
        w: usize,
        h: usize,
        bd: u8,
        cost: MvCost,
    }

    impl Case {
        fn new(src: Vec<u16>, last: Vec<u16>, (w, h): (usize, usize), bd: u8) -> Case {
            let cdf = CdfContext::new_boxed().init_symbol_cdfs();
            let cost = MvCost::new(&cdf, &FrameHeader::default());
            Case {
                src,
                last,
                w,
                h,
                bd,
                cost,
            }
        }

        /// The search state of the `size` block at `at`, with the predictor 0 and the lambda
        /// of qindex 1.
        fn search(
            &self,
            at: (usize, usize),
            size: (usize, usize),
            speed: Speed,
            simd: Simd,
        ) -> Search<'_> {
            Search {
                src: luma(&self.src, self.w, self.h),
                at,
                pos: at,
                size,
                reference: luma(&self.last, self.w, self.h),
                filter: EIGHTTAP,
                bit_depth: self.bd,
                cost: &self.cost,
                pred: [0; 2],
                satd_mult: satd_mult(lambda(1, self.bd)),
                speed,
                integer: false,
                subpel5: false,
                quarter: false,
                simd,
            }
        }

        /// `search_block` of the `size` block at `at` from `seeds` (`Case::search`).
        fn find(
            &self,
            at: (usize, usize),
            size: (usize, usize),
            speed: Speed,
            simd: Simd,
            seeds: &[[i32; 2]],
        ) -> Option<[i16; 2]> {
            let s = self.search(at, size, speed, simd);
            let (mut pred, mut tmp) = (vec![0; PRED_LEN], vec![0; INTERMEDIATE_LEN]);
            search_block(&s, seeds, &mut pred, &mut tmp)
        }
    }

    /// Every `size` block of `case` at least 16 samples from the edges finds `v` from the zero
    /// seed: exactly at `Slow` and `Default`, within a quarter sample at `Fast` (which stops at
    /// half samples).
    fn finds(case: &Case, v: [i16; 2], size: usize) {
        let inner = |p: &usize| *p >= 16 && p + size + 16 <= case.w.min(case.h);
        for y in (0..case.h).step_by(size).filter(inner) {
            for x in (0..case.w).step_by(size).filter(inner) {
                for speed in [Speed::Slow, Speed::Default, Speed::Fast] {
                    let got = case.find((x, y), (size, size), speed, Simd::scalar(), &[[0; 2]]);
                    let got = got.unwrap();
                    let off = |k: usize| (i32::from(got[k]) - i32::from(v[k])).abs();
                    let tol = if speed == Speed::Fast { 2 } else { 0 };
                    assert!(
                        off(0) <= tol && off(1) <= tol,
                        "{} bits, {v:?} {size} at {x},{y} {speed:?}: {got:?}",
                        case.bd
                    );
                }
            }
        }
    }

    /// The search finds a whole, a half and a quarter sample shift on 16x16 and 64x64 blocks.
    #[test]
    fn search_finds_whole_half_quarter_shift() {
        let (w, h) = (256, 256);
        for bd in [8, 10] {
            let last = plane(w, h, |x, y| value_noise(x, y, bd));
            for v in [[-24, 32], [20, -12], [10, 30]] {
                let src = predicted(&last, (w, h), v, bd);
                let case = Case::new(src, last.clone(), (w, h), bd);
                finds(&case, v, 16);
                finds(&case, v, 64);
            }
        }
    }

    /// The vectors are the same on every SIMD tier of the host as on scalar, on a shifted
    /// texture with noise, for every block including the ones the frame edge cuts.
    #[test]
    fn same_vector_every_tier() {
        let (w, h) = (200, 136);
        let noise = |x: i32, y: i32| {
            let n = (x as u32).wrapping_mul(0x9E37_79B9) ^ (y as u32).wrapping_mul(0x85EB_CA6B);
            (n.wrapping_mul(0xC2B2_AE35) >> 28) as i32 - 8
        };
        for bd in [8, 10] {
            let last = plane(w, h, |x, y| texture(x, y, bd));
            let src = plane(w, h, |x, y| {
                let t = i32::from(texture(x + 5, y - 3, bd)) + (noise(x, y) << (bd - 8));
                t.clamp(0, (1 << bd) - 1) as u16
            });
            let case = Case::new(src, last, (w, h), bd);
            let seeds = [[0, 0], [-20, 44], [6, -2]];
            for size in [16, 32] {
                let cols = w.div_ceil(size);
                for k in 0..cols * h.div_ceil(size) {
                    let at = ((k % cols) * size, (k / cols) * size);
                    for speed in [Speed::Slow, Speed::Default, Speed::Fast] {
                        let find = |simd| case.find(at, (size, size), speed, simd, &seeds);
                        let want = find(Simd::scalar());
                        assert!(want.is_some(), "{bd} bits, {size} at {at:?}");
                        for simd in crate::simd::available() {
                            assert_eq!(find(simd), want, "{simd:?} {bd} bits, {size} at {at:?}");
                        }
                    }
                }
            }
        }
    }

    /// The pattern of period 17 of `tests/encode.rs` (`tex`) shifted 2 down and 3 across: its
    /// SAD has a local minimum a sample from zero, where the small diamond alone stops. Not at
    /// `Fast`, which has no window.
    #[test]
    fn search_crosses_local_minima() {
        let (w, h) = (64, 48);
        let tex = |x: i32, y: i32| (40 + (x + y / 2) / 2 + (7 * x + 13 * y) % 17) as u16;
        let last = plane(w, h, tex);
        let src = plane(w, h, |x, y| tex(x + 3, y + 2));
        let case = Case::new(src, last, (w, h), 8);
        for at in [(0, 0), (16, 0), (16, 16), (32, 16)] {
            for speed in [Speed::Slow, Speed::Default, Speed::Quick] {
                let got = case.find(at, (16, 16), speed, Simd::scalar(), &[[0; 2]]);
                assert_eq!(got, Some([16, 24]), "{at:?} {speed:?}");
            }
        }
    }

    /// A seed out of range is dropped, and the vector found stays within the frame plus
    /// `REF_MARGIN` even from a seed at its edge.
    #[test]
    fn vectors_stay_in_range() {
        let (w, h) = (128, 64);
        let last = plane(w, h, |x, y| texture(x, y, 8));
        let src = plane(w, h, |x, y| texture(x + 3, y + 1, 8));
        let case = Case::new(src, last, (w, h), 8);
        let far = [-8000, -8000];
        let find =
            |speed, seeds: &[[i32; 2]]| case.find((0, 0), (16, 16), speed, Simd::scalar(), seeds);
        assert_eq!(find(Speed::Slow, &[far]), None);
        for speed in [Speed::Slow, Speed::Fast] {
            for seeds in [[far, [0, 0]], [far, [-1020, 0]], [far, [0, 1020]]] {
                let v = find(speed, &seeds).unwrap();
                let (row, col) = (i32::from(v[0]), i32::from(v[1]));
                assert!(row >> 3 >= -128 && col >> 3 >= -128, "{v:?}");
                assert!(((row + 7) >> 3) + 16 <= 64 + 128, "{v:?}");
                assert!(((col + 7) >> 3) + 16 <= 128 + 128, "{v:?}");
            }
        }
    }

    /// `search_sub` says that it ran (what `DebugHooks::subpel_counts` counts, once per call)
    /// only when it searched half and quarter samples: not with `integer` or with a scratch too
    /// short, which keep the whole-sample vector of `search_int`.
    #[test]
    fn search_sub_says_when_it_ran() {
        let (w, h) = (64, 64);
        let last = plane(w, h, |x, y| value_noise(x, y, 8));
        let src = predicted(&last, (w, h), [4, -6], 8);
        let case = Case::new(src, last, (w, h), 8);
        let s = case.search((16, 16), (16, 16), Speed::Default, Simd::scalar());
        let (int, _) = search_int(&s, &[[0; 2]]).unwrap();
        let whole = narrow_mv(int).unwrap();
        let (mut pred, mut tmp) = (vec![0; PRED_LEN], vec![0; INTERMEDIATE_LEN]);
        let (_, ran) = search_sub(&s, int, &mut pred, &mut tmp).unwrap();
        assert!(ran);
        let short = search_sub(&s, int, &mut pred, &mut tmp[..10]);
        assert_eq!(short, Some((whole, false)));
        let integer = Search { integer: true, ..s };
        let got = search_sub(&integer, int, &mut pred, &mut tmp);
        assert_eq!(got, Some((whole, false)));
    }

    /// `sub_step` scores the 8 neighbours, or 5 with `five`; on a bowl whose minimum is the
    /// centre or one of the 8 neighbours both find it, and a point out of range never wins.
    #[test]
    fn sub_step_five_points() {
        for five in [false, true] {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let t = [16 + 4 * dy, -8 + 4 * dx];
                    let mut n = 0;
                    let mut bowl = |v: [i32; 2]| {
                        n += 1;
                        let d = [v[0] - t[0], v[1] - t[1]];
                        Some((d[0] * d[0] + d[1] * d[1]) as u64)
                    };
                    let start = ([16, -8], 16 * (dy * dy + dx * dx) as u64);
                    let got = sub_step(start, 4, five, &mut bowl);
                    assert_eq!(got.0, t, "{five} {dy} {dx}");
                    assert_eq!(n, if five { 5 } else { 8 }, "{five} {dy} {dx}");
                }
            }
            // The minimum below right; every point right of the start is out of range.
            let mut edge = |v: [i32; 2]| {
                if v[1] > -8 {
                    None
                } else {
                    let d = [v[0] - 20, v[1] + 4];
                    Some((d[0] * d[0] + d[1] * d[1]) as u64)
                }
            };
            assert_eq!(
                sub_step(([16, -8], 32), 4, five, &mut edge).0,
                [20, -8],
                "{five}"
            );
        }
    }
}
