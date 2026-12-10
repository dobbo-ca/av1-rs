//! The transform search of an intra block (rate-distortion): the luma transform size (`tx_depth`
//! 0 to 2 below the largest size of the block, spec 5.11.15) and, per luma transform block, the
//! transform type from the intra set `get_tx_set` (spec 5.11.48) gives for that size. Each
//! candidate runs through the tile encoder's own transform block path, which calls the
//! decoder's reconstruction. Ties go to the earlier candidate (`DCT_DCT` first, then the
//! smaller depth), so the search is deterministic. Chroma has no choice: its size follows the
//! block size and its type the chroma mode (`compute_tx_type`).

use super::Speed;
use super::coefw::RDOQ_FINAL_TYPES;
use super::cost::symbol_cost;
use super::mode::PlaneMode;
use super::rdo::rd_cost;
use super::tile::{Done, TileEncoder, copy_rect};
use crate::consts::*;
use crate::ctx;
use crate::error::Error;
use crate::tables::{MAX_TX_DEPTH, MAX_TX_SIZE_RECT, SPLIT_TX_SIZE, TX_HEIGHT, TX_WIDTH};

/// The most luma transform blocks of one block: 16 (a 64x64 block at depth 2 has 16x16 ones, a
/// 16x16 block 4x4 ones).
pub(crate) const MAX_TX_BLOCKS: usize = 16;

/// The deepest `tx_depth` the syntax codes (`MAX_TX_DEPTH` of spec 5.11.15).
const MAX_DEPTH: usize = 2;

/// The early exit of the depth search (not at `Fast`, not for a one-plane image such as an
/// alpha plane): a depth `>= 1` that is not the best so far, or costs more than
/// `(1000 - DEPTH_MARGIN) / 1000` of the best before it, is the last one tried.
const DEPTH_MARGIN: u64 = 20;

/// What `search_tx` picks: the depth, the type of each transform block, and the result of the
/// winning luma pass.
type TxChoice = (usize, [u8; MAX_TX_BLOCKS], Done);

/// A winning depth's (squared error, rate) and its context entries after the trial.
type Won = ((u64, u32), [[u8; 16]; 4]);

/// The transform size of luma at `tx_depth` `depth` for a block of size `mi_size` (the split
/// loop of `read_tx_size( )`, spec 5.11.15).
pub(crate) fn tx_size_at(mi_size: usize, depth: usize) -> usize {
    (0..depth).fold(MAX_TX_SIZE_RECT[mi_size], |t, _| SPLIT_TX_SIZE[t])
}

/// The luma transform types tried for a transform block of set `tx_set` at `speed`, `DCT_DCT`
/// first: the whole intra set at `Slow`, its DCT and ADST combinations at `Default`, `DCT_DCT`
/// only at `Fast` (and for `TX_SET_DCTONLY`).
fn type_candidates(speed: Speed, tx_set: usize) -> &'static [usize] {
    const SET1: [usize; 7] = [DCT_DCT, ADST_DCT, DCT_ADST, ADST_ADST, IDTX, V_DCT, H_DCT];
    const SET2: [usize; 5] = [DCT_DCT, ADST_DCT, DCT_ADST, ADST_ADST, IDTX];
    match (speed, tx_set) {
        (Speed::Fast, _) | (_, TX_SET_DCTONLY) => &[DCT_DCT],
        (Speed::Default | Speed::Quick, _) => &SET1[..4],
        (Speed::Slow, TX_SET_INTRA_1) => &SET1,
        (Speed::Slow, _) => &SET2,
    }
}

/// Searches the luma transform size and types of the current block of `te` for the luma mode
/// `y`, and leaves the winner's luma reconstruction in `CurrFrame` (chroma from luma predicts
/// from it). Returns `tx_depth`, the type of each luma transform block in coding order and the
/// winner's (squared error, rate) when its contexts and `BlockDecoded` were left as a coded
/// luma pass leaves them (`None`: they were not, and the caller codes the pass).
/// With `DebugHooks::fixed_modes` nothing is searched: depth 0 and `DCT_DCT`, whose
/// reconstruction the mode search left.
///
/// # Errors
/// `AllocLimit` / `OutOfMemory`, `Invalid` from the transform block path.
pub(crate) fn search_tx(te: &mut TileEncoder<'_>, y: PlaneMode) -> Result<TxChoice, Error> {
    let dct = [DCT_DCT as u8; MAX_TX_BLOCKS];
    if te.fixed_modes {
        return Ok((0, dct, None));
    }
    let coded = te.mi_size > BLOCK_4X4 && te.fh.tx_mode == TX_MODE_SELECT;
    let max_depth = if coded {
        MAX_TX_DEPTH[te.mi_size].min(MAX_DEPTH)
    } else {
        0
    };
    let mut depth_cost = [0u32; MAX_DEPTH + 1];
    if coded {
        let max_rect = MAX_TX_SIZE_RECT[te.mi_size];
        let ctx = ctx::tx_depth_ctx(
            te.fs, te.mi_row, te.mi_col, te.avail_u, te.avail_l, max_rect,
        );
        let row = ctx::tx_depth_cdf(&mut te.cdf, MAX_TX_DEPTH[te.mi_size], ctx);
        for (d, c) in depth_cost.iter_mut().enumerate().take(max_depth + 1) {
            *c = symbol_cost(row, d);
        }
    }
    // An error leaves the flag set, but it also ends the encode.
    let mut best = (u64::MAX, 0, dct);
    // The winner's (squared error, rate) and context entries after its trial, its samples and
    // `MaxLumaW` / `MaxLumaH`, saved before the next depth overwrites them.
    let mut won: Option<Won> = None;
    let mut px = [0u16; 4096];
    let mut saved_max = None;
    te.search_tx_types = true;
    let early = te.speed != Speed::Fast && te.fs.num_planes > 1;
    // The last depth tried: its trial's state is the live one.
    let mut last = 0;
    for (depth, &dc) in depth_cost.iter().enumerate().take(max_depth + 1) {
        if best.1 + 1 == depth && won.is_some() {
            te.save_px(0, &mut px);
            saved_max = Some((te.max_luma_w, te.max_luma_h));
        }
        te.tx_size = tx_size_at(te.mi_size, depth);
        // Depth 0 codes the block the mode search's winning trial coded (`DEPTH0_REPLAY`).
        te.trial_armed = depth == 0;
        let pass = te.plane_pass(0, y, false, true);
        te.trial_armed = false;
        let (sse, rate) = pass?;
        let cost = rd_cost(sse, rate.saturating_add(dc), te.lambda);
        let prev = best.0;
        last = depth;
        if cost < best.0 {
            best = (cost, depth, te.tx_types);
            won = Some(((sse, rate), te.trial_ctx));
        }
        if early
            && depth >= 1
            && (best.1 != depth
                || u128::from(cost).saturating_mul(1000)
                    > u128::from(prev)
                        .saturating_mul(u128::from(1000u64.saturating_sub(DEPTH_MARGIN))))
        {
            break;
        }
    }
    te.search_tx_types = false;
    te.tx_size = tx_size_at(te.mi_size, best.1);
    te.tx_types = best.2;
    if te.rdoq_final() {
        // The winner coded once more with RDOQ as a trial whose state is kept: the last trial
        // put the contexts and `BlockDecoded` back, and the pass rewrites the samples and
        // `MaxLumaW` / `MaxLumaH`. An error leaves the flags set, but it also ends the encode.
        te.rdoq_search = true;
        te.search_tx_types = RDOQ_FINAL_TYPES;
        let (sse, rate) = te.plane_pass(0, y, false, true)?;
        te.rdoq_search = false;
        te.search_tx_types = false;
        let post = te.trial_ctx;
        te.keep_trial(0, &post);
        return Ok((best.1, te.tx_types, Some((sse, rate))));
    }
    // Coding the winner again (`plane_pass`, no trial) would rebuild what its trial left: the
    // same samples and `MaxLumaW` / `MaxLumaH` (a copy of what was saved above), the same
    // (sse, rate) (the CDFs do not change without `write`, and a plane 0 type is the luma
    // type), and its contexts and `BlockDecoded` (`keep_trial`). `LoopfilterTxSizes` is
    // rewritten by the write pass before anything reads it.
    let kept = match (won, best.1 == last, saved_max) {
        (Some(w), true, _) => Some((w, None)),
        (Some(w), false, Some(m)) => Some((w, Some(m))),
        _ => None,
    };
    let Some((((sse, rate), post), max_luma)) = kept else {
        if best.1 != last {
            te.plane_pass(0, y, false, true)?;
        }
        return Ok((best.1, best.2, None));
    };
    if let Some((w, h)) = max_luma {
        te.load_px(0, &px);
        te.max_luma_w = w;
        te.max_luma_h = h;
    }
    te.keep_trial(0, &post);
    Ok((best.1, best.2, Some((sse, rate))))
}

/// The luma transform type of the transform block of size `tx_sz` at (`start_x`, `start_y`),
/// whose prediction is in `CurrFrame`: each candidate is transformed, quantized, costed and
/// reconstructed, then the prediction and the above / left contexts it changed are put back.
/// `intra_dir` is `YMode`. Returns `None` when the set has only `DCT_DCT` (nothing is run).
/// Otherwise the winner's reconstruction and contexts are left in place, as one more
/// `code_residual` call without `write` would leave them, and the result is the winner's type,
/// squared error and rate, so the caller does not run that call again. With `replay` the first
/// candidate, `DCT_DCT`, is taken from `TileEncoder::luma_trial` instead of being coded.
///
/// # Errors
/// `AllocLimit` / `OutOfMemory`, `Invalid` from the transform block path.
pub(crate) fn search_type(
    te: &mut TileEncoder<'_>,
    start_x: usize,
    start_y: usize,
    tx_sz: usize,
    intra_dir: usize,
    replay: bool,
) -> Result<Option<(usize, u64, u32)>, Error> {
    let tx_set = ctx::get_tx_set(tx_sz, false, te.fh.reduced_tx_set);
    let types = type_candidates(te.speed, tx_set);
    if types.len() < 2 {
        return Ok(None);
    }
    // A set other than DCT only is at most 16x16 (get_tx_set), so 4 context entries a side.
    let (w, h) = (TX_WIDTH[tx_sz].min(16), TX_HEIGHT[tx_sz].min(16));
    let stride = te.fs.curr_frame[0].stride;
    let at = (start_y * stride + start_x, stride);
    let mut pred = [0u16; 256];
    copy_rect(&mut pred, (0, w), &te.fs.curr_frame[0].px, at, (w, h));
    let (x4, y4, w4, h4) = (start_x >> 2, start_y >> 2, w >> 2, h >> 2);
    let spans = [(x4, w4), (x4, w4), (y4, h4), (y4, h4)];
    let mut saved = [[0u8; 4]; 4];
    for ((s, v), (i, n)) in saved.iter_mut().zip(ctx_arrays(te)).zip(spans) {
        copy_rect(s, (0, 4), v, (i, 4), (n, 1));
    }
    // The best candidate so far: its cost, result, reconstruction and contexts after the call.
    let mut best = (u64::MAX, (DCT_DCT, 0u64, 0u32));
    let mut best_px = [0u16; 256];
    let mut best_ctx = [[0u8; 4]; 4];
    for &t in types {
        let (sse, rate) = if replay && t == DCT_DCT {
            te.replay_residual(start_x, start_y, tx_sz, intra_dir)?
        } else {
            te.code_residual(0, start_x, start_y, tx_sz, t, intra_dir, false)?
        };
        let cost = rd_cost(sse, rate, te.lambda);
        if cost < best.0 {
            best = (cost, (t, sse, rate));
            copy_rect(&mut best_px, (0, w), &te.fs.curr_frame[0].px, at, (w, h));
            for ((s, v), (i, n)) in best_ctx.iter_mut().zip(ctx_arrays(te)).zip(spans) {
                copy_rect(s, (0, 4), v, (i, 4), (n, 1));
            }
        }
        copy_rect(&mut te.fs.curr_frame[0].px, at, &pred, (0, w), (w, h));
        for ((v, s), (i, n)) in ctx_arrays(te).zip(&saved).zip(spans) {
            copy_rect(v, (i, 4), s, (0, 4), (n, 1));
        }
    }
    copy_rect(&mut te.fs.curr_frame[0].px, at, &best_px, (0, w), (w, h));
    for ((v, s), (i, n)) in ctx_arrays(te).zip(&best_ctx).zip(spans) {
        copy_rect(v, (i, 4), s, (0, 4), (n, 1));
    }
    Ok(Some(best.1))
}

/// The luma `AboveLevelContext`, `AboveDcContext`, `LeftLevelContext` and `LeftDcContext` of
/// `te`.
fn ctx_arrays<'a>(te: &'a mut TileEncoder<'_>) -> impl Iterator<Item = &'a mut Vec<u8>> {
    [
        &mut te.above_level_context[0],
        &mut te.above_dc_context[0],
        &mut te.left_level_context[0],
        &mut te.left_dc_context[0],
    ]
    .into_iter()
}
