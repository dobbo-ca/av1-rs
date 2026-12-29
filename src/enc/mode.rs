//! The intra mode search (rate-distortion): every candidate mode of a block is predicted,
//! transformed, quantized, costed and reconstructed by the tile encoder's own transform block
//! path ([`TileEncoder::plane_pass`], which calls the decoder's prediction and reconstruction),
//! and the one of least `D + lambda * R` (`crate::enc::rdo`) wins. Ties go to the earlier
//! candidate, so the search is deterministic. Luma is searched first and its winner is left
//! in `CurrFrame`, because chroma from luma (CFL) predicts from it. The luma and chroma
//! searches are exhaustive at `Speed::Slow`; at `Default` and `Fast` they consider every mode
//! at angle delta 0 and the other deltas of only the best 2 or 1 directional modes, ranked by
//! the SATD of their prediction (`rdo::satd_cost`), and run the full trial on the best 6 or 3
//! (`staged_search`).

use super::Speed;
use super::cost::symbol_cost;
use super::rdo::{rd_cost, satd_cost};
use super::tile::{Done, TileEncoder};
use crate::consts::*;
use crate::ctx;
use crate::error::Error;
use crate::tables::{BLOCK_HEIGHT, BLOCK_WIDTH, SUBSAMPLED_SIZE};

/// The prediction of one plane of a block: `YMode` or `UVMode`, the angle delta (directional
/// modes only), and the CFL alpha of that plane (`UV_CFL_PRED` only).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PlaneMode {
    pub mode: usize,
    pub angle_delta: i32,
    pub cfl_alpha: i32,
}

/// `DC_PRED`, no angle delta, no alpha: the fixed decision of `DebugHooks::fixed_modes`.
pub(crate) const DC: PlaneMode = PlaneMode {
    mode: DC_PRED,
    angle_delta: 0,
    cfl_alpha: 0,
};

/// `is_directional_mode( mode )` (spec 5.11.44).
pub(crate) fn is_directional(mode: usize) -> bool {
    (V_PRED..=D67_PRED).contains(&mode)
}

/// Whether the block codes angle deltas (`intra_angle_info_y` / `_uv`, spec 5.11.42).
fn has_angle_delta(mi_size: usize, mode: usize) -> bool {
    mi_size >= BLOCK_8X8 && is_directional(mode)
}

/// The candidates of the search, in the order they are tried: `DC_PRED`, `V_PRED`, ...,
/// `PAETH_PRED`, each directional mode with every angle delta the block codes (-3..=3 from
/// 8x8 up). Only `DC_PRED` when `fixed`.
fn candidates(mi_size: usize, fixed: bool) -> impl Iterator<Item = PlaneMode> {
    let last = if fixed { DC_PRED } else { PAETH_PRED };
    (DC_PRED..=last).flat_map(move |mode| {
        let n = if has_angle_delta(mi_size, mode) {
            MAX_ANGLE_DELTA as i32
        } else {
            0
        };
        (-n..=n).map(move |angle_delta| PlaneMode {
            mode,
            angle_delta,
            cfl_alpha: 0,
        })
    })
}

/// The `angle_delta_y` / `angle_delta_uv` symbol of `m`, with its CDF row, if the block codes
/// one.
pub(crate) fn angle_symbol(mi_size: usize, m: PlaneMode) -> Option<(usize, usize)> {
    has_angle_delta(mi_size, m.mode).then(|| {
        (
            m.mode - V_PRED,
            (m.angle_delta + MAX_ANGLE_DELTA as i32) as usize,
        )
    })
}

/// The symbols of `read_cfl_alphas( )` (spec 5.11.45) for the alphas `alpha_u` and
/// `alpha_v` (-16..=16, not both 0): `cfl_alpha_signs`, then `cfl_alpha_u` and `cfl_alpha_v`
/// (when that sign is not zero) with the row of `cfl_alpha_cdf` each is coded with.
pub(crate) fn cfl_symbols(alpha_u: i32, alpha_v: i32) -> (usize, [Option<(usize, usize)>; 2]) {
    // CFL_SIGN_ZERO, CFL_SIGN_NEG, CFL_SIGN_POS.
    let sign = |a: i32| match a {
        0 => 0usize,
        ..0 => 1,
        _ => 2,
    };
    let (su, sv) = (sign(alpha_u), sign(alpha_v));
    let part = |s: usize, other: usize, a: i32| {
        (s != 0).then(|| {
            (
                (s - 1) * 3 + other,
                (a.unsigned_abs() as usize).saturating_sub(1),
            )
        })
    };
    (
        (su * 3 + sv).saturating_sub(1),
        [part(su, sv, alpha_u), part(sv, su, alpha_v)],
    )
}

/// The number of candidates that get a full RD trial after the ranking at `speed`; None: no
/// ranking, every candidate tried gets one.
fn kept(speed: Speed) -> Option<usize> {
    match speed {
        Speed::Slow => None,
        Speed::Default | Speed::Quick => Some(6),
        Speed::Fast => Some(3),
    }
}

/// Runs `eval` on the candidates of a block of size `mi_size` that `speed` tries:
/// `eval( m, true )` is one full RD trial of `m`, `eval( m, false )` only its ranking score
/// (`rdo::satd_cost`); each returns its cost. `Speed::Slow` (and `fixed`) tries every
/// candidate in full, in the order of `candidates` (61 from 8x8 up). `Default` and `Fast` search
/// in two stages: the 13 modes at angle delta 0, then the six non-zero deltas of the 2
/// (`Default`) or 1 (`Fast`) directional modes of least stage-1 cost, ties to the lower mode:
/// 25 and 19 candidates for sizes that code an angle delta (`BLOCK_8X8` and up in enum order, so
/// 4x16 and 16x4 too), 13 for 4x4, 4x8 and 8x4. Without `keep` each is a full trial. With
/// `keep` they are scored instead (`DC_PRED` is not, it counts as 0), and then the `keep` of
/// least score, ties to the earlier, get a full trial in that order, `DC_PRED` first. Every
/// score comes before every full trial. The caller keeps the least full cost.
///
/// With `keep` and `stop` (`Prune::INTRA`, docs/inter-encoder.md step 5b) `DC_PRED` is scored
/// too (it still ranks as 0), and when every score is at least `stop` no full trial runs.
/// Returns false then, else true.
fn staged_search(
    mi_size: usize,
    fixed: bool,
    speed: Speed,
    keep: Option<usize>,
    stop: Option<u64>,
    mut eval: impl FnMut(PlaneMode, bool) -> Result<u64, Error>,
) -> Result<bool, Error> {
    // The number of directional modes whose non-zero angle deltas are tried; None: every
    // candidate in full, in the order of `candidates`.
    let refine = match speed {
        Speed::Slow => None,
        Speed::Default | Speed::Quick => Some(2),
        Speed::Fast => Some(1),
    };
    let Some(k) = refine.filter(|_| !fixed) else {
        for m in candidates(mi_size, fixed) {
            eval(m, true)?;
        }
        return Ok(true);
    };
    let full = keep.is_none();
    // The candidates and their costs (scores with `keep`), in the order they were evaluated.
    let mut pool = [(0u64, DC); INTRA_MODES + 2 * 2 * MAX_ANGLE_DELTA];
    let mut np = 0;
    let mut least = u64::MAX;
    let mut run = |m: PlaneMode| -> Result<u64, Error> {
        let dc = !full && m.mode == DC_PRED;
        let cost = if dc && stop.is_none() {
            0
        } else {
            eval(m, full)?
        };
        least = least.min(cost);
        let cost = if dc { 0 } else { cost };
        if let Some(p) = pool.get_mut(np) {
            *p = (cost, m);
            np += 1;
        }
        Ok(cost)
    };
    let mut dir = [(u64::MAX, DC_PRED); DIRECTIONAL_MODES];
    let mut n = 0;
    for m in candidates(mi_size, false).filter(|m| m.angle_delta == 0) {
        let cost = run(m)?;
        if has_angle_delta(mi_size, m.mode)
            && let Some(d) = dir.get_mut(n)
        {
            *d = (cost, m.mode);
            n += 1;
        }
    }
    // Cheapest first; the modes are distinct, so ties go to the lower mode.
    dir.sort_unstable();
    let a = MAX_ANGLE_DELTA as i32;
    for &(_, mode) in dir.iter().take(n.min(k)) {
        for angle_delta in (-a..=a).filter(|&d| d != 0) {
            run(PlaneMode {
                mode,
                angle_delta,
                cfl_alpha: 0,
            })?;
        }
    }
    if let Some(keep) = keep {
        if stop.is_some_and(|s| least >= s) {
            return Ok(false);
        }
        // Least score first, ties to the earlier (a stable sort).
        let pool = pool.get_mut(..np).unwrap_or_default();
        pool.sort_by_key(|&(cost, _)| cost);
        for &(_, m) in pool.iter().take(keep) {
            eval(m, true)?;
        }
    }
    Ok(true)
}

/// Searches `YMode` and `AngleDeltaY` of the current block of `te` and leaves the winner's
/// luma reconstruction in `CurrFrame` (only with `fixed_modes` or in tests: otherwise
/// `search_tx` rewrites it next). The candidates and the full trials at each speed are
/// those of `staged_search` (61 full trials at `Slow` from 8x8 up; 6 and 3 of 25 and 19 ranked
/// at `Default` and `Fast`); the least full cost wins. `None` when `stop` (`Prune::INTRA`)
/// ends the search after the scores ([`staged_search`]); the luma of `CurrFrame` is then the
/// prediction of the last mode scored.
///
/// # Errors
/// `AllocLimit` / `OutOfMemory`, `Invalid` from the transform block path.
pub(crate) fn search_luma(
    te: &mut TileEncoder<'_>,
    stop: Option<u64>,
) -> Result<Option<PlaneMode>, Error> {
    // `intra_frame_y_mode` by the neighbours' modes, or in an inter frame `y_mode` by the
    // block size (spec 5.11.22).
    let y_cdf: &[u16] = if te.fh.frame_is_intra {
        let (above, left) =
            ctx::intra_y_mode_ctx(te.fs, te.mi_row, te.mi_col, te.avail_u, te.avail_l);
        &te.cdf.intra_frame_y_mode_cdf[above][left]
    } else {
        &te.cdf.y_mode_cdf[ctx::y_mode_ctx(te.mi_size)]
    };
    let y_cost: [u32; INTRA_MODES] = std::array::from_fn(|m| symbol_cost(y_cdf, m));
    let angle_cost = angle_costs(te);
    let (mi_size, fixed, speed) = (te.mi_size, te.fixed_modes, te.speed);
    let mut best = (u64::MAX, DC);
    let mut last = None;
    // No winner left over from an earlier block.
    te.keep_luma_win(None);
    // One full RD trial of `m`, or its score; returns its cost. Luma is one transform block
    // here (the search runs at the largest transform size).
    let ran = staged_search(mi_size, fixed, speed, kept(speed), stop, |m, full| {
        let rate = y_cost[m.mode].saturating_add(mode_angle_cost(&angle_cost, mi_size, m));
        if !full {
            let score = satd_cost(te.pred_satd(0, m)?, rate, te.satd_mult);
            #[cfg(test)]
            tests::record_score(m, score);
            return Ok(score);
        }
        let (sse, r) = te.plane_pass(0, m, false, true)?;
        let cost = rd_cost(sse, rate.saturating_add(r), te.lambda);
        if cost < best.0 {
            best = (cost, m);
            // `search_tx` follows (not with `fixed_modes`) and starts with this trial.
            te.keep_luma_win((!te.fixed_modes).then_some((sse, r)));
        }
        last = Some(m);
        #[cfg(test)]
        tests::record_trial(m, cost);
        Ok(cost)
    })?;
    if !ran {
        return Ok(None);
    }
    #[cfg(test)]
    tests::record_luma(te, best.1);
    // Without `fixed_modes` `search_tx` follows at once: its first trial predicts every luma
    // transform block again and reconstructs it or takes the kept winner, and nothing reads the
    // luma reconstruction before it, so the pass that puts the winner back is skipped.
    if cfg!(test) || (te.fixed_modes && last != Some(best.1)) {
        te.plane_pass(0, best.1, false, true)?;
    }
    Ok(Some(best.1))
}

/// Searches `UVMode`, `AngleDeltaUV` and the CFL alphas of the current block of `te`, whose
/// luma mode is `y_mode` and whose luma reconstruction is in `CurrFrame`. Returns the
/// prediction of U and of V (the same mode, each with its own alpha).
///
/// The `UVMode` and `AngleDeltaUV` candidates are those of `staged_search` for the luma block
/// size, which decides whether `AngleDeltaUV` is coded: 61, 25 or 19 (`Slow`, `Default`,
/// `Fast`) from 8x8 up, 13 below. At `Default` and `Fast` they are ranked by the SATD of U plus
/// V and the best 6 or 3 get the full trial, where each chroma plane is one transform block;
/// the 4:4:4 blocks with a side of 64 try all of them in full. Then `UV_CFL_PRED` is tried in
/// full at every speed when CFL is allowed and its alphas are not both 0. Each full trial runs U
/// and V; the least cost wins.
///
/// # Errors
/// `AllocLimit` / `OutOfMemory`, `Invalid` from the transform block path.
pub(crate) fn search_chroma(
    te: &mut TileEncoder<'_>,
    y_mode: usize,
) -> Result<([PlaneMode; 2], Done), Error> {
    let (ssx, ssy) = (te.fs.subsampling_x, te.fs.subsampling_y);
    let cfl = ctx::cfl_allowed(false, te.mi_size, ssx, ssy);
    let uv_cost: [u32; UV_INTRA_MODES_CFL_ALLOWED] = std::array::from_fn(|m| {
        if cfl {
            symbol_cost(&te.cdf.uv_mode_cfl_allowed_cdf[y_mode], m)
        } else {
            symbol_cost(&te.cdf.uv_mode_cfl_not_allowed_cdf[y_mode], m)
        }
    });
    let angle_cost = angle_costs(te);
    let (mi_size, fixed, speed) = (te.mi_size, te.fixed_modes, te.speed);
    // The candidates are ranked only where each chroma plane is one transform block (all but
    // the 4:4:4 blocks with a side of 64, whose later transform blocks predict from the
    // reconstruction of the earlier).
    let plane_sz = SUBSAMPLED_SIZE[mi_size][ssx][ssy];
    let one_tx = BLOCK_WIDTH
        .get(plane_sz)
        .zip(BLOCK_HEIGHT.get(plane_sz))
        .is_some_and(|(&w, &h)| w.max(h) <= 32);
    let keep = if one_tx { kept(speed) } else { None };
    let mut best: ChromaBest = (u64::MAX, [DC; 2], None);
    staged_search(mi_size, fixed, speed, keep, None, |m, full| {
        let rate = uv_cost[m.mode].saturating_add(mode_angle_cost(&angle_cost, mi_size, m));
        if full {
            try_chroma(te, [m; 2], rate, &mut best)
        } else {
            let satd = te.pred_satd(1, m)?.saturating_add(te.pred_satd(2, m)?);
            Ok(satd_cost(satd, rate, te.satd_mult))
        }
    })?;
    if cfl && !te.fixed_modes {
        let (alpha_u, alpha_v) = (cfl_alpha(te, 1), cfl_alpha(te, 2));
        if (alpha_u, alpha_v) != (0, 0) {
            let (signs, alphas) = cfl_symbols(alpha_u, alpha_v);
            let mut rate =
                uv_cost[UV_CFL_PRED].saturating_add(symbol_cost(&te.cdf.cfl_sign_cdf, signs));
            for (row, s) in alphas.into_iter().flatten() {
                rate = rate.saturating_add(symbol_cost(&te.cdf.cfl_alpha_cdf[row], s));
            }
            let m = |cfl_alpha| PlaneMode {
                mode: UV_CFL_PRED,
                angle_delta: 0,
                cfl_alpha,
            };
            try_chroma(te, [m(alpha_u), m(alpha_v)], rate, &mut best)?;
        }
    }
    if te.rdoq_final() {
        // The winner coded once more with RDOQ, as trials whose state is kept (each trial put
        // the contexts and `BlockDecoded` back; the passes rewrite the samples).
        let ms = best.1;
        te.rdoq_search = true;
        let (su, ru) = te.plane_pass(1, ms[0], false, true)?;
        let ctx_u = te.trial_ctx;
        let (sv, rv) = te.plane_pass(2, ms[1], false, true)?;
        te.rdoq_search = false;
        let ctx_v = te.trial_ctx;
        te.keep_trial(1, &ctx_u);
        te.keep_trial(2, &ctx_v);
        return Ok((ms, Some((su.saturating_add(sv), ru.saturating_add(rv)))));
    }
    Ok(finish_chroma(te, best))
}

/// Runs the chroma candidate `ms` (U, V) whose mode symbols cost `rate`, makes it `best` if
/// its RD cost is lower, and returns that cost.
fn try_chroma(
    te: &mut TileEncoder<'_>,
    ms: [PlaneMode; 2],
    rate: u32,
    best: &mut ChromaBest,
) -> Result<u64, Error> {
    let (su, ru) = te.plane_pass(1, ms[0], false, true)?;
    let ctx_u = te.trial_ctx;
    let (sv, rv) = te.plane_pass(2, ms[1], false, true)?;
    let rate = rate.saturating_add(ru).saturating_add(rv);
    let cost = rd_cost(su.saturating_add(sv), rate, te.lambda);
    if cost < best.0 {
        best.0 = cost;
        best.1 = ms;
        let w = best.2.get_or_insert_with(ChromaWin::empty);
        w.res = (su.saturating_add(sv), ru.saturating_add(rv));
        w.ctx = [ctx_u, te.trial_ctx];
        let [pu, pv] = &mut w.px;
        te.save_px(1, pu);
        te.save_px(2, pv);
        w.last = true;
    } else if let Some(w) = &mut best.2 {
        w.last = false;
    }
    #[cfg(test)]
    tests::record_chroma(ms[0], cost);
    Ok(cost)
}

/// The least RD cost of the chroma trials, its modes and the state its trial left.
type ChromaBest = (u64, [PlaneMode; 2], Option<ChromaWin>);

/// What the winning chroma trial left: its (squared error, rate) of U + V, the context entries
/// of U and V after it (`TileEncoder::trial_ctx`), their samples, and whether it was the last
/// trial run (so the samples are still in place).
struct ChromaWin {
    res: (u64, u32),
    ctx: [[[u8; 16]; 4]; 2],
    px: [[u16; 4096]; 2],
    last: bool,
}

impl ChromaWin {
    /// An empty slot, filled by the first winner.
    fn empty() -> Self {
        Self {
            res: (0, 0),
            ctx: [[[0; 16]; 4]; 2],
            px: [[0; 4096]; 2],
            last: true,
        }
    }
}

/// Leaves the winning chroma trial's state in place and returns its modes and result. Coding
/// the winner again (`plane_pass`, no trial) would rebuild exactly this: the CDFs do not change
/// without `write`, the samples are the winner's (CFL reads only the luma, which no chroma
/// trial changes), the contexts and `BlockDecoded` are `keep_trial`'s, and the (sse, rate) are
/// the trial's (a chroma type follows the mode). `None` (no trial had a finite cost): the
/// caller codes the passes.
fn finish_chroma(te: &mut TileEncoder<'_>, (_, modes, win): ChromaBest) -> ([PlaneMode; 2], Done) {
    let Some(w) = win else {
        return (modes, None);
    };
    if !w.last {
        te.load_px(1, &w.px[0]);
        te.load_px(2, &w.px[1]);
    }
    te.keep_trial(1, &w.ctx[0]);
    te.keep_trial(2, &w.ctx[1]);
    (modes, Some(w.res))
}

/// The costs of every `angle_delta` symbol of every directional mode, from the current CDFs.
fn angle_costs(te: &TileEncoder<'_>) -> [[u32; 2 * MAX_ANGLE_DELTA + 1]; DIRECTIONAL_MODES] {
    std::array::from_fn(|d| std::array::from_fn(|s| symbol_cost(&te.cdf.angle_delta_cdf[d], s)))
}

/// The cost of the angle delta of `m`, 0 when the block codes none.
fn mode_angle_cost(
    costs: &[[u32; 2 * MAX_ANGLE_DELTA + 1]; DIRECTIONAL_MODES],
    mi_size: usize,
    m: PlaneMode,
) -> u32 {
    angle_symbol(mi_size, m).map_or(0, |(row, s)| costs[row][s])
}

/// The CFL alpha of chroma `plane` for the current block of `te`: the least-squares fit of the
/// source samples (less their mean) by the subsampled luma reconstruction (less its mean), as
/// the CFL prediction of spec 7.11.5 adds `alpha * L / 64` to the DC prediction (`L` the luma
/// average in 1/8). Rounded to the nearest integer and clamped to -16..=16. Only samples
/// inside the image count; this chooses a candidate, the prediction itself is the decoder's.
fn cfl_alpha(te: &TileEncoder<'_>, plane: usize) -> i32 {
    let (sx, sy) = (te.fs.subsampling_x, te.fs.subsampling_y);
    let plane_sz = SUBSAMPLED_SIZE[te.mi_size][sx][sy];
    let (Some(&bw), Some(&bh)) = (BLOCK_WIDTH.get(plane_sz), BLOCK_HEIGHT.get(plane_sz)) else {
        return 0;
    };
    let x0 = (te.mi_col >> sx) * MI_SIZE;
    let y0 = (te.mi_row >> sy) * MI_SIZE;
    let pw = (te.img.width as usize + sx) >> sx;
    let ph = (te.img.height as usize + sy) >> sy;
    let (src, stride) = (te.img.planes[plane], te.img.strides[plane]);
    let luma = &te.fs.curr_frame[0];
    let shift = 3 - sx - sy;
    let (mut n, mut sl, mut ss, mut sll, mut sls) = (0i64, 0i64, 0i64, 0i64, 0i64);
    for y in y0..(y0 + bh).min(ph) {
        for x in x0..(x0 + bw).min(pw) {
            let mut l = 0i64;
            for dy in 0..=sy {
                for dx in 0..=sx {
                    let i = ((y << sy) + dy) * luma.stride + (x << sx) + dx;
                    l += i64::from(luma.px.get(i).copied().unwrap_or(0));
                }
            }
            let l = l << shift;
            let s = i64::from(src.get(y * stride + x).copied().unwrap_or(0));
            n += 1;
            sl += l;
            ss += s;
            sll += l * l;
            sls += l * s;
        }
    }
    // alpha = 64 * cov(L, S) / var(L), both times n^2.
    let var = n * sll - sl * sl;
    if var <= 0 {
        return 0;
    }
    let num = 64 * (n * sls - sl * ss);
    let alpha = (num + num.signum() * (var / 2)) / var;
    alpha.clamp(-16, 16) as i32
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    thread_local! {
        /// Per block searched: whether it has a row above, the winner, and the largest
        /// difference between its luma prediction and the `V_PRED` prediction (luma blocks of
        /// one transform block only).
        static SAME_AS_V: RefCell<Vec<(bool, PlaneMode, u16)>> = const { RefCell::new(Vec::new()) };
        /// The luma RD trials of `search_luma`, in order, with their costs.
        static TRIALS: RefCell<Vec<(PlaneMode, u64)>> = const { RefCell::new(Vec::new()) };
        /// The chroma RD trials of `search_chroma` (the U mode), in order, with their costs.
        static CHROMA: RefCell<Vec<(PlaneMode, u64)>> = const { RefCell::new(Vec::new()) };
        /// The luma ranking scores of `search_luma`, in order.
        static SCORES: RefCell<Vec<(PlaneMode, u64)>> = const { RefCell::new(Vec::new()) };
    }

    /// Records one luma ranking score.
    pub(super) fn record_score(m: PlaneMode, score: u64) {
        SCORES.with(|t| t.borrow_mut().push((m, score)));
    }

    /// Records one luma RD trial.
    pub(super) fn record_trial(m: PlaneMode, cost: u64) {
        TRIALS.with(|t| t.borrow_mut().push((m, cost)));
    }

    /// Records one chroma RD trial.
    pub(super) fn record_chroma(m: PlaneMode, cost: u64) {
        CHROMA.with(|t| t.borrow_mut().push((m, cost)));
    }

    /// The number of chroma full trials per speed, on one 4:4:4 block (`fixed_partition`).
    /// A 32x32 frame gives one 32x32 block (the 64x64 superblock is split at the frame edge, its
    /// one inside quarter is not) where CFL is allowed and angle deltas are coded: each chroma
    /// plane is one transform block, so `Default` and `Fast` rank the candidates and try the
    /// best 6 or 3 in full. The chroma follows the luma, so the CFL alphas are not 0 and
    /// `UV_CFL_PRED` is tried last. A 64x64 frame gives one 64x64 block, whose chroma is four
    /// 32x32 transform blocks: no ranking, and no CFL (the block is above 32x32).
    #[test]
    fn chroma_trials_follow_speed() {
        use crate::enc::{EncodeOptions, Image, Layout, Speed};
        use crate::{ColorInfo, Limits};
        let cancel = std::sync::atomic::AtomicBool::new(false);
        // (frame size, speed, fixed, full trials)
        for (size, speed, f, want) in [
            (32u32, Speed::Slow, false, 62),
            (32, Speed::Default, false, 7),
            (32, Speed::Fast, false, 4),
            (32, Speed::Default, true, 1),
            (64, Speed::Default, false, 25),
            (64, Speed::Fast, false, 19),
        ] {
            let y: Vec<u16> = (0..size * size)
                .map(|i| 20 + ((3 * (i % size) + 2 * (i / size)) % 200) as u16)
                .collect();
            let c: Vec<u16> = y.iter().map(|&v| v / 2 + 40).collect();
            let img = Image {
                width: size,
                height: size,
                bit_depth: 8,
                layout: Layout::Yuv444,
                planes: [&y[..], &c[..], &c[..]],
                strides: [size as usize; 3],
                color: ColorInfo {
                    color_primaries: 2,
                    transfer_characteristics: 2,
                    matrix_coefficients: 2,
                    color_range: false,
                    chroma_sample_position: 0,
                },
            };
            let hooks = crate::enc::api::DebugHooks {
                fixed_partition: true,
                fixed_modes: f,
                ..Default::default()
            };
            let opts = EncodeOptions {
                speed,
                ..Default::default()
            };
            CHROMA.with(|t| t.borrow_mut().clear());
            crate::enc::api::encode_frame(&img, &opts, &[], &Limits::default(), &cancel, &hooks)
                .unwrap();
            let t = CHROMA.with(|t| t.take());
            assert_eq!(t.len(), want, "{size} {speed:?} fixed {f}");
            if f {
                continue;
            }
            let cfl: Vec<usize> = t
                .iter()
                .enumerate()
                .filter(|(_, (m, _))| m.mode == UV_CFL_PRED)
                .map(|(i, _)| i)
                .collect();
            let want_cfl: &[usize] = if size == 32 { &[t.len() - 1] } else { &[] };
            assert_eq!(cfl, want_cfl, "{size} {speed:?}: CFL once, last");
            // Without ranking (64x64), stage 2 refines the k directional modes of least
            // stage-1 cost, cheapest first.
            let k = match speed {
                Speed::Default if size == 64 => 2,
                Speed::Fast if size == 64 => 1,
                _ => continue,
            };
            let mut stage1: Vec<(u64, usize)> = t
                .iter()
                .filter(|(m, _)| m.angle_delta == 0 && is_directional(m.mode))
                .map(|&(m, c)| (c, m.mode))
                .collect();
            stage1.sort_unstable();
            let best: Vec<usize> = stage1.iter().take(k).map(|&(_, m)| m).collect();
            let mut refined: Vec<usize> = t
                .iter()
                .filter(|(m, _)| m.angle_delta != 0)
                .map(|(m, _)| m.mode)
                .collect();
            refined.dedup();
            assert_eq!(refined, best, "{size} {speed:?}");
        }
    }

    /// The number of luma trials per speed: one 64x64 block (`fixed_partition`) of a diagonal
    /// texture, searched once (the second pass and the replay search nothing). The image is one
    /// tile, so the encode runs on this thread.
    #[test]
    fn luma_trials_follow_speed() {
        use crate::enc::{EncodeOptions, Image, Layout, Speed};
        use crate::{ColorInfo, Limits};
        let (w, h) = (64u32, 64u32);
        let y: Vec<u16> = (0..w * h)
            .map(|i| 20 + ((3 * (i % w) + 2 * (i / w)) % 200) as u16)
            .collect();
        let c = vec![128u16; (w as usize / 2) * (h as usize / 2)];
        let img = Image {
            width: w,
            height: h,
            bit_depth: 8,
            layout: Layout::Yuv420,
            planes: [&y[..], &c[..], &c[..]],
            strides: [w as usize, w as usize / 2, w as usize / 2],
            color: ColorInfo {
                color_primaries: 2,
                transfer_characteristics: 2,
                matrix_coefficients: 2,
                color_range: false,
                chroma_sample_position: 0,
            },
        };
        let cancel = std::sync::atomic::AtomicBool::new(false);
        // (speed, fixed, full trials, scores)
        for (speed, f, want, scored) in [
            (Speed::Slow, false, 61, 0),
            (Speed::Default, false, 6, 24),
            (Speed::Fast, false, 3, 18),
            (Speed::Default, true, 1, 0),
        ] {
            let hooks = crate::enc::api::DebugHooks {
                fixed_partition: true,
                fixed_modes: f,
                ..Default::default()
            };
            let opts = EncodeOptions {
                speed,
                ..Default::default()
            };
            TRIALS.with(|t| t.borrow_mut().clear());
            SCORES.with(|t| t.borrow_mut().clear());
            crate::enc::api::encode_frame(&img, &opts, &[], &Limits::default(), &cancel, &hooks)
                .unwrap();
            let t = TRIALS.with(|t| t.take());
            let s = SCORES.with(|t| t.take());
            assert_eq!(t.len(), want, "{speed:?} fixed {f}");
            assert_eq!(s.len(), scored, "{speed:?} fixed {f}");
            let k = match speed {
                Speed::Default if !f => 2,
                Speed::Fast => 1,
                _ => continue,
            };
            // Stage 2 refines the k directional modes of least stage-1 score, cheapest first.
            let mut stage1: Vec<(u64, usize)> = s
                .iter()
                .filter(|(m, _)| m.angle_delta == 0 && is_directional(m.mode))
                .map(|&(m, c)| (c, m.mode))
                .collect();
            stage1.sort_unstable();
            let best: Vec<usize> = stage1.iter().take(k).map(|&(_, m)| m).collect();
            let mut refined: Vec<usize> = s
                .iter()
                .filter(|(m, _)| m.angle_delta != 0)
                .map(|(m, _)| m.mode)
                .collect();
            refined.dedup();
            assert_eq!(refined, best, "{speed:?}");
            // The full trials: DC_PRED, then the candidates of least score, ties to the earlier.
            let mut ranked = s.clone();
            ranked.sort_by_key(|&(_, c)| c);
            let mut full = vec![DC];
            full.extend(ranked.iter().take(want - 1).map(|&(m, _)| m));
            let tried: Vec<PlaneMode> = t.iter().map(|&(m, _)| m).collect();
            assert_eq!(tried, full, "{speed:?}");
        }
    }

    /// Records how far the luma prediction of `best` is from that of `V_PRED` for the current
    /// block (whose luma is one transform block: the largest transform size).
    pub(super) fn record_luma(te: &mut TileEncoder<'_>, best: PlaneMode) {
        let v = PlaneMode { mode: V_PRED, ..DC };
        let a = te.predict_luma(v);
        let b = te.predict_luma(best);
        let diff = a
            .iter()
            .zip(&b)
            .map(|(x, y)| x.abs_diff(*y))
            .max()
            .unwrap_or(0);
        SAME_AS_V.with(|r| r.borrow_mut().push((te.avail_u, best, diff)));
    }

    /// Vertical stripes: `V_PRED` (or `PAETH_PRED`, which predicts the same there) continues
    /// the row above, so in most blocks with a row above the chosen luma prediction is that of
    /// `V_PRED`. The first row of 64x64 blocks has no row above, where the modes predict flat
    /// blocks from the left column or the mid value, so it is not counted. The stripes are a
    /// triangle wave: a 64x64 transform keeps only the lowest 32x32 coefficients, which cannot
    /// code sharp stripe edges, and the error left over would swamp the differences between
    /// modes.
    #[test]
    fn rd_picks_vertical() {
        use crate::enc::{EncodeOptions, Image, Layout};
        use crate::{ColorInfo, Limits};
        let (w, h) = (256u32, 256u32);
        let y: Vec<u16> = (0..w * h)
            .map(|i| {
                let t = (i % w) % 16;
                50 + 25 * t.min(16 - t) as u16
            })
            .collect();
        let c = vec![128u16; (w as usize / 2) * (h as usize / 2)];
        let img = Image {
            width: w,
            height: h,
            bit_depth: 8,
            layout: Layout::Yuv420,
            planes: [&y[..], &c[..], &c[..]],
            strides: [w as usize, w as usize / 2, w as usize / 2],
            color: ColorInfo {
                color_primaries: 2,
                transfer_characteristics: 2,
                matrix_coefficients: 2,
                color_range: false,
                chroma_sample_position: 0,
            },
        };
        SAME_AS_V.with(|r| r.borrow_mut().clear());
        let cancel = std::sync::atomic::AtomicBool::new(false);
        // One 64x64 block per superblock, so that every search is of a whole 64x64.
        let hooks = crate::enc::api::DebugHooks {
            fixed_partition: true,
            ..Default::default()
        };
        let opts = EncodeOptions::default();
        crate::enc::api::encode_frame(&img, &opts, &[], &Limits::default(), &cancel, &hooks)
            .unwrap();
        let all = SAME_AS_V.with(|r| r.take());
        assert_eq!(all.len(), 16, "one 64x64 block each");
        let below: Vec<_> = all.iter().filter(|r| r.0).collect();
        assert_eq!(below.len(), 12, "blocks with a row above");
        let hits = below.iter().filter(|r| r.2 == 0).count();
        assert!(
            hits * 4 >= below.len() * 3,
            "{hits} of {} blocks: {all:?}",
            below.len()
        );
    }
}
