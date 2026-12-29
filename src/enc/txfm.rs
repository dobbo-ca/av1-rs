//! The transform search of an intra block (rate-distortion): the luma transform size (`tx_depth`
//! 0 to 2 below the largest size of the block, spec 5.11.15) and, per luma transform block, the
//! transform type from the intra set `get_tx_set` (spec 5.11.48) gives for that size. Each
//! candidate runs through the tile encoder's own transform block path, which calls the
//! decoder's reconstruction. Ties go to the earlier candidate (`DCT_DCT` first, then the
//! smaller depth), so the search is deterministic. Chroma has no choice: its size follows the
//! block size and its type the chroma mode (`compute_tx_type`).
//!
//! An inter block ([`search_inter_tx`], docs/inter-encoder.md step 9) picks one `txfm_split`
//! depth for the whole block (spec 5.11.17, at most `MAX_VARTX_DEPTH`) with `DCT_DCT`, then at
//! that depth the type of each luma transform block from the inter set; its chroma takes the
//! type of the luma block at its position (`compute_tx_type`). Only at `Slow`
//! ([`searches_inter_tx`]); elsewhere it keeps the largest transform with `DCT_DCT`.

use super::Speed;
use super::coefw::RDOQ_FINAL_TYPES;
use super::cost::symbol_cost;
use super::inter::codes_txfm_split;
use super::mode::{self, PlaneMode};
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

/// What [`search_inter_tx`] picks for an inter block: the `txfm_split` depth of the whole block
/// and the luma type of each transform block in coding order (`transform_tree( )`).
pub(crate) type InterTx = (usize, [u8; MAX_TX_BLOCKS]);

/// The transforms of an inter block without a search: the largest, `DCT_DCT`.
pub(crate) const DCT_TX: InterTx = (0, [DCT_DCT as u8; MAX_TX_BLOCKS]);

/// The transform size of luma at `tx_depth` `depth` for a block of size `mi_size` (the split
/// loop of `read_tx_size( )`, spec 5.11.15); for an inter block, the size of every leaf of
/// `read_var_tx_size( )` with every node above `depth` split.
pub(crate) fn tx_size_at(mi_size: usize, depth: usize) -> usize {
    (0..depth).fold(MAX_TX_SIZE_RECT[mi_size], |t, _| SPLIT_TX_SIZE[t])
}

/// The luma transform types tried for a transform block of set `tx_set` (an inter set with
/// `is_inter`) at `speed`, `DCT_DCT` first: the whole set at `Slow`, its DCT and ADST
/// combinations at `Default` and `Quick`, `DCT_DCT` only at `Fast` (and for `TX_SET_DCTONLY`);
/// inter set 3 (`DCT_DCT` and `IDTX`) whole except at `Fast`. Each list is a subset of its set.
fn type_candidates(speed: Speed, tx_set: usize, is_inter: bool) -> &'static [usize] {
    const SET1: [usize; 7] = [DCT_DCT, ADST_DCT, DCT_ADST, ADST_ADST, IDTX, V_DCT, H_DCT];
    const SET2: [usize; 5] = [DCT_DCT, ADST_DCT, DCT_ADST, ADST_ADST, IDTX];
    // Inter set 1 in type order; its first 12 are inter set 2.
    const INTER: [usize; 16] = [
        DCT_DCT,
        ADST_DCT,
        DCT_ADST,
        ADST_ADST,
        FLIPADST_DCT,
        DCT_FLIPADST,
        FLIPADST_FLIPADST,
        ADST_FLIPADST,
        FLIPADST_ADST,
        IDTX,
        V_DCT,
        H_DCT,
        V_ADST,
        H_ADST,
        V_FLIPADST,
        H_FLIPADST,
    ];
    match (speed, tx_set, is_inter) {
        (Speed::Fast, _, _) | (_, TX_SET_DCTONLY, _) => &[DCT_DCT],
        (_, TX_SET_INTER_3, true) => &[DCT_DCT, IDTX],
        (Speed::Default | Speed::Quick, _, _) => &SET1[..4],
        (Speed::Slow, TX_SET_INTER_1, true) => &INTER,
        (Speed::Slow, _, true) => &INTER[..12],
        (Speed::Slow, TX_SET_INTRA_1, false) => &SET1,
        (Speed::Slow, _, false) => &SET2,
    }
}

/// The early exit of the depth searches ([`DEPTH_MARGIN`]): the depth `depth` that cost `cost`
/// is the last one tried when it is at least 1 and not the best so far (`best_depth`), or costs
/// more than `(1000 - DEPTH_MARGIN) / 1000` of `prev`, the best cost before it.
fn depth_stop(depth: usize, best_depth: usize, cost: u64, prev: u64) -> bool {
    let keep = u128::from(1000u64.saturating_sub(DEPTH_MARGIN));
    depth >= 1
        && (best_depth != depth
            || u128::from(cost).saturating_mul(1000) > u128::from(prev).saturating_mul(keep))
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
        let (sse, rate) = te.plane_pass(0, y, false, true)?;
        let cost = rd_cost(sse, rate.saturating_add(dc), te.lambda);
        let prev = best.0;
        last = depth;
        if cost < best.0 {
            best = (cost, depth, te.tx_types);
            won = Some(((sse, rate), te.trial_ctx));
        }
        if early && depth_stop(depth, best.1, cost, prev) {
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
    let tx_set = ctx::get_tx_set(tx_sz, te.is_inter, te.fh.reduced_tx_set);
    let types = type_candidates(te.speed, tx_set, te.is_inter);
    if types.len() < 2 {
        // The winner of the mode search, if kept, is this block with `DCT_DCT`.
        return Ok(te.take_luma_win().map(|(sse, rate)| (DCT_DCT, sse, rate)));
    }
    // A set other than DCT only is at most 32x32 (get_tx_set; 16x16 for intra), so 8 context
    // entries a side.
    let (w, h) = (TX_WIDTH[tx_sz].min(32), TX_HEIGHT[tx_sz].min(32));
    let stride = te.fs.curr_frame[0].stride;
    let at = (start_y * stride + start_x, stride);
    let mut pred = [0u16; 1024];
    copy_rect(&mut pred, (0, w), &te.fs.curr_frame[0].px, at, (w, h));
    let (x4, y4, w4, h4) = (start_x >> 2, start_y >> 2, w >> 2, h >> 2);
    let spans = [(x4, w4), (x4, w4), (y4, h4), (y4, h4)];
    let mut saved = [[0u8; 8]; 4];
    for ((s, v), (i, n)) in saved.iter_mut().zip(ctx_arrays(te)).zip(spans) {
        copy_rect(s, (0, 8), v, (i, 8), (n, 1));
    }
    // The best candidate so far: its cost, result, reconstruction, contexts and (inter)
    // `TxTypes` entry after the call.
    let mut best = (u64::MAX, (DCT_DCT, 0u64, 0u32));
    let mut best_px = [0u16; 1024];
    let mut best_ctx = [[0u8; 8]; 4];
    let mut best_tt = DCT_DCT as u8;
    for &t in types {
        // `DCT_DCT` (the first type) of the mode search's winner was coded there already.
        let kept = (t == DCT_DCT).then(|| te.take_luma_win()).flatten();
        let (sse, rate) = match kept {
            Some(r) => r,
            None => te.code_residual(0, start_x, start_y, tx_sz, t, intra_dir, false)?,
        };
        let cost = rd_cost(sse, rate, te.lambda);
        if cost < best.0 {
            best = (cost, (t, sse, rate));
            copy_rect(&mut best_px, (0, w), &te.fs.curr_frame[0].px, at, (w, h));
            for ((s, v), (i, n)) in best_ctx.iter_mut().zip(ctx_arrays(te)).zip(spans) {
                copy_rect(s, (0, 8), v, (i, 8), (n, 1));
            }
            let tt = te.fs.tx_types.get(y4 * te.fs.mi_cols + x4).copied();
            best_tt = tt.unwrap_or(DCT_DCT as u8);
        }
        copy_rect(&mut te.fs.curr_frame[0].px, at, &pred, (0, w), (w, h));
        for ((v, s), (i, n)) in ctx_arrays(te).zip(&saved).zip(spans) {
            copy_rect(v, (i, 8), s, (0, 8), (n, 1));
        }
    }
    copy_rect(&mut te.fs.curr_frame[0].px, at, &best_px, (0, w), (w, h));
    for ((v, s), (i, n)) in ctx_arrays(te).zip(&best_ctx).zip(spans) {
        copy_rect(v, (i, 8), s, (0, 8), (n, 1));
    }
    // The chroma of an inter block reads the winner's type back (`compute_tx_type`).
    if te.is_inter {
        te.set_tx_types(x4, y4, tx_sz, best_tt);
    }
    Ok(Some(best.1))
}

/// Whether [`search_inter_tx`] runs at `speed`: only at `Slow`. At `Default` it gave about the
/// quality per byte of none for more bytes and time (docs/inter-encoder.md step 9), so
/// `Default`, `Quick` and `Fast` code the largest transform with `DCT_DCT`, as before it.
pub(crate) fn searches_inter_tx(speed: Speed) -> bool {
    speed == Speed::Slow
}

/// The transform search of the current inter block of `te` (docs/inter-encoder.md step 9),
/// whose prediction of every plane is in `CurrFrame`; `rate` is the rate of its symbols before
/// `read_block_tx_size( )`, with `skip` 0. First one `txfm_split` depth for the whole block
/// ([`TileEncoder::var_tx`]: 0 to [`MAX_DEPTH`] where the block codes `txfm_split`, else 0),
/// each depth a luma trial with `DCT_DCT`, with the early exit of [`depth_stop`] except at
/// `Slow`; then at that depth the type of each luma transform block ([`search_type`], the
/// inter set), and the chroma passes, which take their types from the luma ones as the decoder
/// does. Returns the RD cost of the block coded so and the choice; `None` with
/// `DebugHooks::fixed_modes` or when there is nothing to choose (`DCT_DCT` only and depth 0
/// best or the only one).
/// Every pass is a trial, so the contexts and `BlockDecoded` are put back; the samples of the
/// block, its `InterTxSizes` and `TxTypes` and `LoopfilterTxSizes` are left changed (whatever
/// is coded next predicts again and rewrites them).
///
/// # Errors
/// `AllocLimit` / `OutOfMemory`, `Invalid` from the transform block path.
pub(crate) fn search_inter_tx(
    te: &mut TileEncoder<'_>,
    rate: u32,
) -> Result<Option<(u64, InterTx)>, Error> {
    let size = te.mi_size;
    let max_depth = if codes_txfm_split(te.fh, size) {
        MAX_TX_DEPTH[size].min(MAX_DEPTH)
    } else {
        0
    };
    let set = ctx::get_tx_set(MAX_TX_SIZE_RECT[size], true, te.fh.reduced_tx_set);
    let one_type = type_candidates(te.speed, set, true).len() < 2;
    if te.fixed_modes || (max_depth == 0 && one_type) {
        return Ok(None);
    }
    te.is_inter = true;
    te.skip = false;
    te.tx_types = DCT_TX.1;
    let mut px = [0u16; 4096];
    te.save_px(0, &mut px);
    let early = te.speed != Speed::Slow;
    // The best depth so far and its cost; ties to the smaller depth.
    let mut best = (u64::MAX, 0);
    if max_depth > 0 {
        for depth in 0..=max_depth {
            te.load_px(0, &px);
            let split = te.var_tx(depth, false);
            te.tx_size = tx_size_at(size, depth);
            let (sse, coefs) = te.plane_pass(0, mode::DC, false, true)?;
            let cost = rd_cost(sse, coefs.saturating_add(split), te.lambda);
            let prev = best.0;
            if cost < best.0 {
                best = (cost, depth);
            }
            if early && depth_stop(depth, best.1, cost, prev) {
                break;
            }
        }
    }
    let depth = best.1;
    // Depth 0 with `DCT_DCT` only is the trial the caller already costed: nothing to choose.
    if depth == 0 && one_type {
        return Ok(None);
    }
    te.load_px(0, &px);
    let split = if max_depth > 0 {
        te.var_tx(depth, false)
    } else {
        0
    };
    te.tx_size = tx_size_at(size, depth);
    // An error leaves the flag set, but it also ends the encode.
    te.search_tx_types = true;
    let (mut sse, mut bits) = te.plane_pass(0, mode::DC, false, true)?;
    te.search_tx_types = false;
    let planes = if te.has_chroma { 3 } else { 1 };
    for plane in 1..planes {
        let (s, b) = te.plane_pass(plane, mode::DC, false, true)?;
        sse = sse.saturating_add(s);
        bits = bits.saturating_add(b);
    }
    let rate = rate.saturating_add(split).saturating_add(bits);
    Ok(Some((rd_cost(sse, rate, te.lambda), (depth, te.tx_types))))
}

/// The luma transform blocks of an inter block of `w4` x `h4` units of 4 samples whose
/// transform is `lw4` x `lh4` units, in the order of `transform_tree( )` (spec 5.11.36): the
/// position of each in units from the block's origin, into `out`. Returns how many there are.
/// Blocks outside the frame are listed too (`transform_block` skips them, as the decoder does).
pub(crate) fn tree_order(
    (w4, h4): (usize, usize),
    leaf: (usize, usize),
    out: &mut [(usize, usize); MAX_TX_BLOCKS],
) -> usize {
    let mut n = 0;
    tree_leaves((0, 0), (w4, h4), leaf, out, &mut n);
    n
}

/// [`tree_order`] from the node (`x`, `y`) of `w4` x `h4` units: a leaf when it is at most the
/// transform (`leaf`) or one unit, else its halves (the longer side split) or its quadrants in
/// `transform_tree( )` order.
fn tree_leaves(
    (x, y): (usize, usize),
    (w4, h4): (usize, usize),
    leaf: (usize, usize),
    out: &mut [(usize, usize); MAX_TX_BLOCKS],
    n: &mut usize,
) {
    if (w4 <= leaf.0 && h4 <= leaf.1) || (w4 <= 1 && h4 <= 1) {
        if let Some(o) = out.get_mut(*n) {
            *o = (x, y);
            *n += 1;
        }
    } else if w4 > h4 {
        let hw = w4 / 2;
        tree_leaves((x, y), (hw, h4), leaf, out, n);
        tree_leaves((x + hw, y), (hw, h4), leaf, out, n);
    } else if w4 < h4 {
        let hh = h4 / 2;
        tree_leaves((x, y), (w4, hh), leaf, out, n);
        tree_leaves((x, y + hh), (w4, hh), leaf, out, n);
    } else {
        let (hw, hh) = (w4 / 2, h4 / 2);
        for (dx, dy) in [(0, 0), (hw, 0), (0, hh), (hw, hh)] {
            tree_leaves((x + dx, y + dy), (hw, hh), leaf, out, n);
        }
    }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tables::{NUM_4X4_BLOCKS_HIGH, NUM_4X4_BLOCKS_WIDE};

    /// The leaves of `tree_order` for `size` at `depth`.
    fn leaves(size: usize, depth: usize) -> Vec<(usize, usize)> {
        let leaf = tx_size_at(size, depth);
        let dims = (NUM_4X4_BLOCKS_WIDE[size], NUM_4X4_BLOCKS_HIGH[size]);
        let mut out = [(0, 0); MAX_TX_BLOCKS];
        let n = tree_order(dims, (TX_WIDTH[leaf] >> 2, TX_HEIGHT[leaf] >> 2), &mut out);
        out[..n].to_vec()
    }

    /// The quadrants of side `s` of the square of side `2 s` at (`x`, `y`), in Z order.
    fn quad(x: usize, y: usize, s: usize) -> [(usize, usize); 4] {
        [(x, y), (x + s, y), (x, y + s), (x + s, y + s)]
    }

    /// `tree_order` is the order of `transform_tree( )`: Z order inside each square, halves
    /// first for a 2:1 node; and for every block size up to 64x64 and depth up to 2, the leaves
    /// tile the block, each once.
    #[test]
    fn tree_order_is_transform_trees() {
        let want: Vec<_> = [(0, 0), (8, 0), (0, 8), (8, 8)]
            .iter()
            .flat_map(|&(x, y)| quad(x, y, 4))
            .collect();
        assert_eq!(leaves(BLOCK_64X64, 2), want);
        let half = [quad(0, 0, 2), quad(4, 0, 2)].concat();
        assert_eq!(leaves(BLOCK_32X16, 2), half);
        let big = BLOCK_64X128..=BLOCK_128X128;
        for size in (0..BLOCK_SIZES).filter(|s| !big.contains(s)) {
            let (w4, h4) = (NUM_4X4_BLOCKS_WIDE[size], NUM_4X4_BLOCKS_HIGH[size]);
            for depth in 0..=MAX_TX_DEPTH[size].min(MAX_DEPTH) {
                let leaf = tx_size_at(size, depth);
                let (lw4, lh4) = (TX_WIDTH[leaf] >> 2, TX_HEIGHT[leaf] >> 2);
                let got = leaves(size, depth);
                assert_eq!(got.len(), (w4 / lw4) * (h4 / lh4), "{size} {depth}");
                let mut cover = vec![0u8; w4 * h4];
                for &(x, y) in &got {
                    let aligned = x.is_multiple_of(lw4) && y.is_multiple_of(lh4);
                    assert!(aligned, "{size} {depth} {x} {y}");
                    for i in y..y + lh4 {
                        for j in x..x + lw4 {
                            cover[i * w4 + j] += 1;
                        }
                    }
                }
                assert!(cover.iter().all(|&v| v == 1), "{size} {depth}");
            }
        }
    }
}
