//! The transform search of an intra block (rate-distortion): the luma transform size (`tx_depth`
//! 0 to 2 below the largest size of the block, spec 5.11.15) and, per luma transform block, the
//! transform type from the intra set `get_tx_set` (spec 5.11.48) gives for that size. Each
//! candidate runs through the tile encoder's own transform block path, which calls the
//! decoder's reconstruction. Ties go to the earlier candidate (`DCT_DCT` first, then the
//! smaller depth), so the search is deterministic. Chroma has no choice: its size follows the
//! block size and its type the chroma mode (`compute_tx_type`).

use super::Speed;
use super::cost::symbol_cost;
use super::mode::PlaneMode;
use super::rdo::rd_cost;
use super::tile::{TileEncoder, copy_rect};
use crate::consts::*;
use crate::ctx;
use crate::error::Error;
use crate::tables::{MAX_TX_DEPTH, MAX_TX_SIZE_RECT, SPLIT_TX_SIZE, TX_HEIGHT, TX_WIDTH};

/// The most luma transform blocks of one block: 16 (a 64x64 block at depth 2 has 16x16 ones, a
/// 16x16 block 4x4 ones).
pub(crate) const MAX_TX_BLOCKS: usize = 16;

/// The deepest `tx_depth` the syntax codes (`MAX_TX_DEPTH` of spec 5.11.15).
const MAX_DEPTH: usize = 2;

/// Early exits of the transform search, all off. The depth ones (`DEPTH_EXIT`,
/// `ZERO_DEPTH_EXIT`) apply at `Default` and `Slow` only, so `Fast` stays as it is; the type
/// ones only matter where more than `DCT_DCT` is tried (not at `Fast`).
///
/// With `TYPE_ZERO_EXIT`, `search_type` stops after `DCT_DCT` when that left no non-zero level.
const TYPE_ZERO_EXIT: bool = false;

/// With `TYPE_RD_BOUND`, `search_type` would skip a type whose lower bound of the cost is at
/// least the best so far. Not implemented (a no-op): with distortion >= 0 the only bound on the
/// rate that holds for every outcome of the type is that of an all-zero block, the `all_zero`
/// symbol, which is no more than what `DCT_DCT` pays, so it never skips anything; and it needs
/// the `all_zero` context that only `code_residual` computes.
#[allow(dead_code)]
const TYPE_RD_BOUND: bool = false;

/// With `DEPTH_EXIT`, `search_tx` stops going deeper once a depth `>= 1` is not the best so
/// far, or costs more than `(1000 - DEPTH_MARGIN) / 1000` of the best before it.
const DEPTH_EXIT: bool = false;
/// See `DEPTH_EXIT`: per mille a deeper depth has to gain to go on.
const DEPTH_MARGIN: u64 = 0;

/// With `ZERO_DEPTH_EXIT`, `search_tx` does not try deeper depths when depth 0 left no
/// non-zero level in any luma transform block.
const ZERO_DEPTH_EXIT: bool = false;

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
        (Speed::Default, _) => &SET1[..4],
        (Speed::Slow, TX_SET_INTRA_1) => &SET1,
        (Speed::Slow, _) => &SET2,
    }
}

/// Searches the luma transform size and types of the current block of `te` for the luma mode
/// `y`, and leaves the winner's luma reconstruction in `CurrFrame` (chroma from luma predicts
/// from it). Returns `tx_depth` and the type of each luma transform block in coding order.
/// With `DebugHooks::fixed_modes` nothing is searched: depth 0 and `DCT_DCT`, whose
/// reconstruction the mode search left.
///
/// # Errors
/// `AllocLimit` / `OutOfMemory`, `Invalid` from the transform block path.
pub(crate) fn search_tx(
    te: &mut TileEncoder<'_>,
    y: PlaneMode,
) -> Result<(usize, [u8; MAX_TX_BLOCKS]), Error> {
    let dct = [DCT_DCT as u8; MAX_TX_BLOCKS];
    if te.fixed_modes {
        return Ok((0, dct));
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
    te.search_tx_types = true;
    let early = te.speed != Speed::Fast;
    let mut last = 0;
    for (depth, &dc) in depth_cost.iter().enumerate().take(max_depth + 1) {
        te.tx_size = tx_size_at(te.mi_size, depth);
        let nz = te.nz;
        let (sse, rate) = te.plane_pass(0, y, false, true)?;
        let cost = rd_cost(sse, rate.saturating_add(dc), te.lambda);
        let prev = best.0;
        last = depth;
        if cost < best.0 {
            best = (cost, depth, te.tx_types);
        }
        if early {
            if ZERO_DEPTH_EXIT && depth == 0 && te.nz == nz {
                break;
            }
            // A depth that did not win, or won by less than `DEPTH_MARGIN` per mille, is the
            // last one tried.
            if DEPTH_EXIT
                && depth >= 1
                && (best.1 != depth
                    || u128::from(cost) * 1000
                        > u128::from(prev) * u128::from(1000u64.saturating_sub(DEPTH_MARGIN)))
            {
                break;
            }
        }
    }
    te.search_tx_types = false;
    te.tx_size = tx_size_at(te.mi_size, best.1);
    te.tx_types = best.2;
    if best.1 != last {
        te.plane_pass(0, y, false, true)?;
    }
    Ok((best.1, best.2))
}

/// The luma transform type of the transform block of size `tx_sz` at (`start_x`, `start_y`),
/// whose prediction is in `CurrFrame`: each candidate is transformed, quantized, costed and
/// reconstructed, then the prediction and the above / left contexts it changed are put back.
/// `intra_dir` is `YMode`. Returns `None` when the set has only `DCT_DCT` (nothing is run).
/// Otherwise the winner's reconstruction and contexts are left in place, as one more
/// `code_residual` call without `write` would leave them, and the result is the winner's type,
/// squared error and rate, so the caller does not run that call again.
///
/// # Errors
/// `AllocLimit` / `OutOfMemory`, `Invalid` from the transform block path.
pub(crate) fn search_type(
    te: &mut TileEncoder<'_>,
    start_x: usize,
    start_y: usize,
    tx_sz: usize,
    intra_dir: usize,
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
    // `te.nz` before the search, and the winner's own count of it (all the other trials are
    // undone, so only the winner's blocks count for `search_tx`).
    let (nz0, mut best_nz) = (te.nz, 0u32);
    for &t in types {
        let before = te.nz;
        let (sse, rate) = te.code_residual(0, start_x, start_y, tx_sz, t, intra_dir, false)?;
        let nz = te.nz.wrapping_sub(before);
        let cost = rd_cost(sse, rate, te.lambda);
        if cost < best.0 {
            best = (cost, (t, sse, rate));
            best_nz = nz;
            copy_rect(&mut best_px, (0, w), &te.fs.curr_frame[0].px, at, (w, h));
            for ((s, v), (i, n)) in best_ctx.iter_mut().zip(ctx_arrays(te)).zip(spans) {
                copy_rect(s, (0, 4), v, (i, 4), (n, 1));
            }
        }
        copy_rect(&mut te.fs.curr_frame[0].px, at, &pred, (0, w), (w, h));
        for ((v, s), (i, n)) in ctx_arrays(te).zip(&saved).zip(spans) {
            copy_rect(v, (i, 4), s, (0, 4), (n, 1));
        }
        // The first type is `DCT_DCT`: when it left no level, the others are not tried.
        if TYPE_ZERO_EXIT && t == DCT_DCT && nz == 0 {
            break;
        }
    }
    te.nz = nz0.wrapping_add(best_nz);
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
