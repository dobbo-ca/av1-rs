//! The partition search (rate-distortion): each 64x64 superblock is searched recursively, every
//! allowed partition of a block tried in turn (its blocks with their own mode and transform
//! searches, a `PARTITION_SPLIT` by recursion) and the one of least `D + lambda * R` kept. A
//! trial costs the symbols without writing them, from the CDFs as they are; it updates the
//! frame state, the contexts and `CurrFrame` as the coded blocks will, so the next block of the
//! trial sees them, and a [`Snapshot`] puts them back before the next partition is tried. The
//! decisions go to a list in coding order ([`Step`]); after the search the superblock is put
//! back and coded from that list. Ties go to the earlier partition in the list order
//! (`PARTITION_NONE` first, `PARTITION_SPLIT` last; the gated `Default` search tries SPLIT
//! second but still ranks it last), so the search is deterministic.
//!
//! The partitions tried depend on `Speed`: `Default` keeps every block side at 8 or more (from
//! 64x64 down to 8x8, with `PARTITION_HORZ` and `PARTITION_VERT` down to 16x8 and 8x16, tried
//! inside the frame only where the costs of `PARTITION_NONE` and `PARTITION_SPLIT` say they can
//! win: `rect_gate`, and at 16x16 with `Prune::RECT16` only where the split's 8x8 inter blocks
//! merge in pairs that way: [`rect_skips`]), `Fast` at 16 or more with no rectangle inside the
//! frame, and `Slow` adds the 4-sample sides (down to 4x4) and `PARTITION_HORZ_A` / `_B`,
//! `PARTITION_VERT_A` / `_B`, `PARTITION_HORZ_4` and `PARTITION_VERT_4`. At the frame edge
//! the syntax allows only the split, or the split and the one partition whose first half is
//! inside (spec 5.11.4). Except
//! at `Slow`, a block whose `PARTITION_NONE` is an inter block coded as a settled `GLOBALMV`,
//! `NEARESTMV`, `GLOBAL_GLOBALMV` or `NEAREST_NEARESTMV` skip tries no other partition
//! (docs/inter-encoder.md 4.6). At `Fast` in an inter frame, a square of side 64 or 32 whose
//! blocks in the previous frame were at most a quarter of its side tries no `PARTITION_NONE`.

use super::Speed;
use super::api::Prune;
use super::inter::InterDec;
use super::mode::PlaneMode;
use super::rdo::rd_cost;
use super::tile::{TileEncoder, copy_rect, put};
use super::txfm::MAX_TX_BLOCKS;
use crate::consts::*;
use crate::ctx;
use crate::error::Error;
use crate::tables::{BLOCK_HEIGHT, BLOCK_WIDTH, NUM_4X4_BLOCKS_WIDE, PARTITION_SUBSIZE};
use std::sync::atomic::Ordering;
use std::time::Instant;

/// The decisions of one block: the luma prediction, the U and V predictions (`DC_PRED` without
/// chroma), `tx_depth` and the luma transform type of each transform block in coding order;
/// for an inter block, its inter decision, with its `txfm_split` depth in `tx_depth` and its
/// luma types in `tx_types` (the prediction fields are not read).
#[derive(Debug, Clone, Copy)]
pub(crate) struct BlockDec {
    pub y: PlaneMode,
    pub uv: [PlaneMode; 2],
    pub tx_depth: usize,
    pub tx_types: [u8; MAX_TX_BLOCKS],
    pub inter: Option<InterDec>,
}

/// One entry of the decision list: the partition of a block (`decode_partition( )`), or the
/// decisions of a coded block (`decode_block( )`).
#[derive(Debug, Clone, Copy, Default)]
pub(crate) enum Step {
    #[default]
    Empty,
    Partition(usize),
    Block(BlockDec),
}

/// The length of the decision list of a tile. While a block is searched the list holds the
/// best partition found so far and the one being tried; for a 64x64 superblock down to 4x4
/// that is at most 1389 entries (`P(n) = E(n) + 1 + 3 E(n / 2) + P(n / 2)` with `E(n)`, the
/// entries of a searched block, `1 + 4 E(n / 2)`, `E(4) = P(4) = 2`).
pub(crate) const MAX_STEPS: usize = 1400;

/// Searches and codes the superblock at (`r`, `c`): the search leaves the decision list, then
/// the frame state, contexts and samples of the superblock are put back, the decisions are
/// coded and appended to the tile's records (`TileEncoder::records`). In pass 2
/// (`TileEncoder::replay`) the decision list is the tile's records and the superblock is coded
/// from its next entries, with no search.
///
/// # Errors
/// `AllocLimit` / `OutOfMemory`, `Invalid` from the block path or a full decision list.
pub(crate) fn encode_superblock(te: &mut TileEncoder<'_>, r: usize, c: usize) -> Result<(), Error> {
    if let Some(mut at) = te.replay {
        code(te, r, c, BLOCK_64X64, &mut at, true)?;
        te.replay = Some(at);
        return Ok(());
    }
    let snap = Snapshot::take(te, r, c, BLOCK_64X64);
    te.n_steps = 0;
    te.parent_inter = false;
    search(te, r, c, BLOCK_64X64)?;
    snap.restore(te);
    let mut at = 0;
    code(te, r, c, BLOCK_64X64, &mut at, true)?;
    let steps = te.steps.get(..at).unwrap_or_default();
    te.records.extend(steps)
}

/// Searches the partition of the block of size `b_size` at (`r`, `c`): appends the decisions of
/// the best partition to the list, leaves the state as that partition codes it and returns its
/// RD cost (0 for a block outside the frame, which the syntax skips).
fn search(te: &mut TileEncoder<'_>, r: usize, c: usize, b_size: usize) -> Result<u64, Error> {
    if r >= te.fs.mi_rows || c >= te.fs.mi_cols {
        return Ok(0);
    }
    let t0 = te.part_ns.map(|_| Instant::now());
    add_count(te, depth(b_size));
    let half = NUM_4X4_BLOCKS_WIDE[b_size] >> 1;
    let has_rows = r + half < te.fs.mi_rows;
    let has_cols = c + half < te.fs.mi_cols;
    let (mut parts, mut n, gated) =
        candidates(te.speed, te.fixed_partition, b_size, has_rows, has_cols);
    // At `Fast` in an inter frame, a square of side 64 or 32 whose blocks in the previous frame
    // were at most a quarter of its side tries no `PARTITION_NONE`.
    if te.speed == Speed::Fast
        && !te.fh.frame_is_intra
        && n == 2
        && parts[0] == PARTITION_NONE
        && prev_side(te, r, c, b_size)
            .is_some_and(|s| usize::from(s) <= BLOCK_WIDTH[b_size] >> 2)
    {
        (parts[0], n) = (PARTITION_SPLIT, 1);
    }
    let snap = (n > 1).then(|| Snapshot::take(te, r, c, b_size));
    let start = te.n_steps;
    // `DebugHooks::tdepth_counts`: the first slot of this square and whether the rule fires.
    let td = tdepth_base(te, r, c, b_size).filter(|_| parts.first() == Some(&PARTITION_NONE));
    // `DebugHooks::iparent_counts`: put back on every return.
    let parent_inter = te.parent_inter;
    // (cost, rank, index tried): the least cost wins, ties to the lower rank. The rank is the
    // place in the order NONE, HORZ, VERT, SPLIT (the partition values) for the gated list,
    // which tries SPLIT second, else the place in the list.
    let mut best = (u64::MAX, 0, 0);
    // The costs of NONE and SPLIT, and whether every quarter of the split is one block.
    let (mut none_cost, mut split_cost, mut leaf) = (0, 0, false);
    let mut last = 0;
    // The decisions of the block of NONE (gated search only).
    let mut none_dec: Option<BlockDec> = None;
    // The state the best partition left, taken once a later trial is about to overwrite it.
    let mut win: Option<Snapshot> = None;
    // Whether NONE's block ended the search (`InterDec::ends_search`, not at `Slow`).
    let mut ends = false;
    // `Prune::RECT16`: whether HORZ and VERT are skipped, once the split's quarters are known.
    let mut rect: Option<(bool, bool)> = None;
    for (i, &p) in parts.iter().take(n).enumerate() {
        if gated && i == 2 && !rect_gate(none_cost, split_cost, leaf) {
            break;
        }
        // docs/inter-encoder.md 4.6: a NONE block coded as a settled skip of a global or nearest
        // mode (one reference or two) tries no smaller partition.
        if i == 1 && ends {
            break;
        }
        // A block whose NONE is already cheap per sample tries nothing else (colour images).
        if gated && i == 1 && te.fs.num_planes > 1 {
            let px = (NUM_4X4_BLOCKS_WIDE[b_size] * NUM_4X4_BLOCKS_WIDE[b_size] * 16) as u128;
            if u128::from(none_cost) * 1000
                <= u128::from(te.lambda) * 512 * px * u128::from(BREAKOUT_MBPP)
            {
                break;
            }
        }
        if te.speed == Speed::Quick && gated && te.fs.num_planes > 1 {
            // `Quick` only: a block of at most 16x16 whose NONE is inter or kept `tx_depth` 0
            // is not split (nor tried as HORZ or VERT).
            if i == 1
                && b_size <= BLOCK_16X16
                && none_dec.is_some_and(|d| d.inter.is_some() || d.tx_depth == 0)
            {
                break;
            }
            // `Quick` only: no HORZ after a NONE of a vertical-ish luma mode, no VERT after a
            // horizontal-ish one.
            if i >= 2
                && let Some(d) = none_dec
                && ((p == PARTITION_HORZ && matches!(d.y.mode, V_PRED | D67_PRED | D113_PRED))
                    || (p == PARTITION_VERT && matches!(d.y.mode, H_PRED | D157_PRED | D203_PRED)))
            {
                continue;
            }
        }
        if let (true, Some((h, v))) = (te.rule(Prune::RECT16), rect)
            && ((p == PARTITION_HORZ && h) || (p == PARTITION_VERT && v))
        {
            continue;
        }
        if let (true, Some(s)) = (i > 0, &snap) {
            // The current best is about to be overwritten by this trial: keep its state.
            if best.2 == last {
                win = Some(Snapshot::take(te, r, c, b_size));
            }
            s.restore(te);
        }
        let mark = te.n_steps;
        let rank = if gated { p } else { i };
        // Partial exit: a trial stops once its cost so far cannot win (exact; not at `Fast`).
        let limit = if i > 0 && te.speed != Speed::Fast {
            if gated && i == 1 {
                // SPLIT: above this it loses to NONE and closes `rect_gate`.
                u64::try_from(u128::from(none_cost) * (1000 + u128::from(RECT_MARGIN)) / 1000)
                    .unwrap_or(u64::MAX)
            } else if rank > best.1 {
                best.0.saturating_sub(1)
            } else {
                best.0
            }
        } else {
            u64::MAX
        };
        // `tdepth_counts` times only the trials it keeps: NONE, HORZ and VERT.
        let timed = td.is_some() && p != PARTITION_SPLIT;
        let tp = (te.part_ns.is_some() || timed).then(Instant::now);
        let cost = try_partition(te, r, c, b_size, p, limit)?;
        add_ns(te, 10 + 10 * depth(b_size) + p, tp);
        add_count(te, 10 + 10 * depth(b_size) + p);
        if let Some((k, _)) = td {
            add_tdepth_ns(te, k, p, tp);
        }
        last = i;
        if i == 0 && p == PARTITION_NONE && te.speed != Speed::Slow {
            let inter = match te.steps.get(mark + 1) {
                Some(Step::Block(d)) => d.inter,
                _ => None,
            };
            ends = inter.is_some_and(|d| d.ends_search());
        }
        if i == 0
            && p == PARTITION_NONE
            && (te.iparent_counts.is_some() || te.rule(Prune::INTRAPARENT))
        {
            te.parent_inter = matches!(
                te.steps.get(mark + 1),
                Some(Step::Block(d)) if d.inter.is_some()
            );
        }
        match (gated, i) {
            (true, 0) => {
                none_cost = cost;
                none_dec = match te.steps.get(mark + 1) {
                    Some(Step::Block(d)) => Some(*d),
                    _ => None,
                };
            }
            (true, 1) => {
                split_cost = cost;
                // SPLIT, then per quarter its partition (NONE) and its block.
                leaf = te.n_steps - mark == 9
                    && te.steps.get(mark + 1..te.n_steps).is_some_and(|s| {
                        s.iter()
                            .step_by(2)
                            .all(|s| matches!(s, Step::Partition(PARTITION_NONE)))
                    });
                if leaf
                    && b_size == BLOCK_16X16
                    && (te.rule(Prune::RECT16) || te.rect_counts.is_some())
                {
                    rect = te.steps.get(mark + 1..te.n_steps).and_then(rect_skips);
                }
            }
            _ => {}
        }
        if i == 0 || (cost, rank) < (best.0, best.1) {
            // The new best moves to where the old one began.
            if let Some(s) = te.steps.get_mut(start..te.n_steps) {
                s.rotate_left(mark - start);
            }
            te.n_steps -= mark - start;
            best = (cost, rank, i);
        } else {
            te.n_steps = mark;
        }
    }
    // Coding the winner again from the snapshot would rebuild what its trial left: with the
    // CDFs frozen (no `write`) it is a function of the same inputs. The snapshot covers all of
    // that state (mode info, contexts, `BlockDecoded`, samples). `LoopfilterTxSizes` is not
    // read before the write pass rewrites it, and `steps` and the records are only read here.
    if let (true, Some(w)) = (best.2 != last, &win) {
        w.restore(te);
    }
    add_ns(te, depth(b_size), t0);
    if let Some(&p) = parts.get(best.2) {
        add_count(te, 60 + 10 * depth(b_size) + p);
        if let (Some(a), Some((h, v))) = (te.rect_counts, rect) {
            let hit = [
                true,
                h,
                h && p == PARTITION_HORZ,
                v,
                v && p == PARTITION_VERT,
            ];
            for (x, n) in a.iter().zip(hit) {
                x.fetch_add(u64::from(n), Ordering::Relaxed);
            }
        }
        if let Some((k, fired)) = td {
            add_tdepth(te, k, fired, p, ends);
        }
    }
    te.parent_inter = parent_inter;
    Ok(best.0)
}

/// The largest block side of the previous frame in the square of side 64 or 32 at (`r`, `c`);
/// `None` for another size or without the previous frame's map.
fn prev_side(te: &TileEncoder<'_>, r: usize, c: usize, b_size: usize) -> Option<u8> {
    let n = match b_size {
        BLOCK_64X64 => 2,
        BLOCK_32X32 => 1,
        _ => return None,
    };
    // The map is the frame's: frame coordinates (the tile's origin added) and the frame's stride.
    let cols = usize::try_from(te.fh.mi_cols).ok()?.div_ceil(8);
    let (r, c) = (r + te.fs.mi_row0, c + te.fs.mi_col0);
    let mut prev: Option<u8> = None;
    for y in (r >> 3)..(r >> 3) + n {
        for x in ((c >> 3)..(c >> 3) + n).filter(|&x| x < cols) {
            if let Some(&v) = te.last_sides.get(y * cols + x) {
                prev = prev.max(Some(v));
            }
        }
    }
    prev
}

/// `DebugHooks::tdepth_counts`: for a square of side 64 or 32 whose search tries
/// `PARTITION_NONE` first, in an inter frame not at `Slow` with the previous frame's map, the
/// first of its 6 slots (`(side * 4 + bucket) * 6`, side 0 for 64 and 1 for 32, bucket 0 to 3 for
/// the largest block side of the previous frame there: 64, 32, 16, at most 8) and whether the
/// rule would skip `PARTITION_NONE` (that side is at most half of the square's). `None` when
/// the counts are off.
fn tdepth_base(te: &TileEncoder<'_>, r: usize, c: usize, b_size: usize) -> Option<(usize, bool)> {
    let s = match b_size {
        BLOCK_64X64 => 0,
        BLOCK_32X32 => 1,
        _ => return None,
    };
    if te.tdepth_counts.is_none() || te.speed == Speed::Slow || te.fh.frame_is_intra {
        return None;
    }
    let b = match prev_side(te, r, c, b_size)? {
        64.. => 0,
        32.. => 1,
        16.. => 2,
        _ => 3,
    };
    Some(((s * 4 + b) * 6, b > s))
}

/// Adds the time since `t0` to the slot of `DebugHooks::tdepth_counts` for the trial of `p`:
/// `k + 4` for `PARTITION_NONE`, `k + 5` for `PARTITION_HORZ` and `PARTITION_VERT`.
fn add_tdepth_ns(te: &TileEncoder<'_>, k: usize, p: usize, t0: Option<Instant>) {
    let slot = match p {
        PARTITION_NONE => k + 4,
        PARTITION_HORZ | PARTITION_VERT => k + 5,
        _ => return,
    };
    if let (Some(a), Some(t)) = (te.tdepth_counts, t0)
        && let Some(x) = a.get(slot)
    {
        let ns = u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX);
        x.fetch_add(ns, Ordering::Relaxed);
    }
}

/// Records the square of `tdepth_base` (`k`, `fired`) whose winner is `p` and whose
/// `PARTITION_NONE` block ended the search when `ends`, in `DebugHooks::tdepth_counts` and
/// `DebugHooks::tdepth_cut`.
fn add_tdepth(te: &TileEncoder<'_>, k: usize, fired: bool, p: usize, ends: bool) {
    let none = p == PARTITION_NONE;
    let rect = p == PARTITION_HORZ || p == PARTITION_VERT;
    let hit = [true, none, rect, ends];
    if let Some(a) = te.tdepth_counts {
        for (x, n) in a.iter().skip(k).zip(hit) {
            x.fetch_add(u64::from(n), Ordering::Relaxed);
        }
    }
    if let (Some(a), true) = (te.tdepth_cut, fired) {
        for (x, n) in a.iter().skip(2 * te.tdepth_class).zip([true, none]) {
            x.fetch_add(u64::from(n), Ordering::Relaxed);
        }
    }
}

/// `Prune::RECT16`: whether HORZ and VERT are skipped after the split `s` of a 16x16 (the
/// partition and the block of each 8x8 quarter, in raster order). HORZ is kept only where the
/// top pair and the bottom pair each merge, VERT only where the left pair and the right pair
/// do. `None` (both kept) when a quarter is not an inter block.
fn rect_skips(s: &[Step]) -> Option<(bool, bool)> {
    let mut q = [None; 4];
    for (o, st) in q.iter_mut().zip(s.iter().skip(1).step_by(2)) {
        if let Step::Block(d) = st {
            *o = d.inter;
        }
    }
    let [Some(a), Some(b), Some(c), Some(d)] = q else {
        return None;
    };
    let h = merges(&a, &b) && merges(&c, &d);
    let v = merges(&a, &c) && merges(&b, &d);
    Some((!h, !v))
}

/// Whether two inter blocks have the same references and vectors within one sample (8 in
/// 1/8 sample) on each component of each reference they use.
fn merges(a: &InterDec, b: &InterDec) -> bool {
    let n = if a.ref_frame[1] > 0 { 2 } else { 1 };
    a.ref_frame == b.ref_frame
        && a.mv
            .iter()
            .zip(&b.mv)
            .take(n)
            .all(|(x, y)| x.iter().zip(y).all(|(p, q)| p.abs_diff(*q) <= 8))
}

/// The depth of the square `b_size`: 0 for 64x64 to 4 for 4x4.
fn depth(b_size: usize) -> usize {
    4usize.saturating_sub(NUM_4X4_BLOCKS_WIDE[b_size].trailing_zeros() as usize)
}

/// Adds the time since `t0` to `DebugHooks::part_ns` slot `slot` (`t0` is `None` when unset).
pub(crate) fn add_ns(te: &TileEncoder<'_>, slot: usize, t0: Option<Instant>) {
    if let (Some(a), Some(t)) = (te.part_ns, t0)
        && let Some(x) = a.get(slot)
    {
        let ns = u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX);
        x.fetch_add(ns, Ordering::Relaxed);
    }
}

/// Adds 1 to `DebugHooks::part_counts` slot `slot` (nothing when unset).
fn add_count(te: &TileEncoder<'_>, slot: usize) {
    if let Some(x) = te.part_counts.and_then(|a| a.get(slot)) {
        x.fetch_add(1, Ordering::Relaxed);
    }
}

/// Tries partition `p` of the block at (`r`, `c`): its blocks are searched and costed (a split
/// searches each quarter), the decisions appended. Returns the RD cost with the partition
/// symbol. Stops between its blocks, returning the partial cost, once that is above `limit`.
fn try_partition(
    te: &mut TileEncoder<'_>,
    r: usize,
    c: usize,
    b_size: usize,
    p: usize,
    limit: u64,
) -> Result<u64, Error> {
    push(te, Step::Partition(p))?;
    let mut cost = rd_cost(0, partition_symbol(te, r, c, b_size, p, false), te.lambda);
    let (blocks, n) = ctx::partition_blocks(p, r, c, b_size, te.fs.mi_rows, te.fs.mi_cols);
    for &(br, bc, bs) in blocks.iter().take(n) {
        let b = if p == PARTITION_SPLIT {
            search(te, br, bc, bs)?
        } else {
            let t0 = te.part_ns.map(|_| Instant::now());
            let (b, dec) = te.code_block(br, bc, bs, None, false)?;
            add_ns(te, 5 + depth(b_size), t0);
            add_count(te, 5 + depth(b_size));
            push(te, Step::Block(dec))?;
            b
        };
        cost = cost.saturating_add(b);
        if cost > limit {
            break;
        }
    }
    Ok(cost)
}

/// Codes the block of size `b_size` at (`r`, `c`) from the decision list at `at` (spec 5.11.4
/// `decode_partition( r, c, bSize )`), writing the symbols when `write`, else costing them.
/// Returns the RD cost.
///
/// # Errors
/// `AllocLimit` / `OutOfMemory`, `Invalid` from the block path or a list that does not match.
fn code(
    te: &mut TileEncoder<'_>,
    r: usize,
    c: usize,
    b_size: usize,
    at: &mut usize,
    write: bool,
) -> Result<u64, Error> {
    if r >= te.fs.mi_rows || c >= te.fs.mi_cols {
        return Ok(0);
    }
    let Some(Step::Partition(p)) = te.steps.get(*at).copied() else {
        return Err(Error::Invalid("partition decision missing"));
    };
    *at += 1;
    let mut cost = rd_cost(0, partition_symbol(te, r, c, b_size, p, write), te.lambda);
    if write {
        te.rd_cost = te.rd_cost.saturating_add(cost);
    }
    let (blocks, n) = ctx::partition_blocks(p, r, c, b_size, te.fs.mi_rows, te.fs.mi_cols);
    for &(br, bc, bs) in blocks.iter().take(n) {
        let b = if p == PARTITION_SPLIT {
            code(te, br, bc, bs, at, write)?
        } else {
            let Some(Step::Block(dec)) = te.steps.get(*at).copied() else {
                return Err(Error::Invalid("block decision missing"));
            };
            *at += 1;
            te.code_block(br, bc, bs, Some(dec), write)?.0
        };
        cost = cost.saturating_add(b);
    }
    Ok(cost)
}

/// Appends `s` to the decision list.
fn push(te: &mut TileEncoder<'_>, s: Step) -> Result<(), Error> {
    let e = te
        .steps
        .get_mut(te.n_steps)
        .ok_or(Error::Invalid("partition decision list full"))?;
    *e = s;
    te.n_steps += 1;
    Ok(())
}

/// The `partition` symbol of the block at (`r`, `c`) for partition `p` (spec 5.11.4): coded
/// with the `partition` CDF where the block has its rows and columns in the frame, as
/// `split_or_horz` / `split_or_vert` where it has only one of them, and implied (no symbol) for
/// a block under 8x8 or one with neither. Written when `write`. Returns its cost.
fn partition_symbol(
    te: &mut TileEncoder<'_>,
    r: usize,
    c: usize,
    b_size: usize,
    p: usize,
    write: bool,
) -> u32 {
    let half = NUM_4X4_BLOCKS_WIDE[b_size] >> 1;
    let has_rows = r + half < te.fs.mi_rows;
    let has_cols = c + half < te.fs.mi_cols;
    if b_size < BLOCK_8X8 || !(has_rows || has_cols) {
        return 0;
    }
    let avail_u = te.is_inside(r as isize - 1, c as isize);
    let avail_l = te.is_inside(r as isize, c as isize - 1);
    let ctx = ctx::partition_ctx(te.fs, r, c, b_size, avail_u, avail_l);
    te.twin(write, |enc, cdf| {
        let row = ctx::partition_cdf(cdf, b_size, ctx);
        if has_rows && has_cols {
            put(enc, write, p, row)
        } else {
            let mut tmp = ctx::split_or_cdf(row, b_size, has_cols);
            put(enc, write, usize::from(p == PARTITION_SPLIT), &mut tmp)
        }
    })
}

/// The partitions tried for a block of size `b_size` (a square) at `speed`, in order, and
/// their number; `has_rows` and `has_cols` as in spec 5.11.4. Every block they make (and the
/// quarters of a split) has both sides at least the smallest of the speed; where none is left,
/// or with `fixed` (`DebugHooks::fixed_partition`), the one partition is `PARTITION_NONE`, or
/// `PARTITION_SPLIT` at the frame edge.
fn candidates(
    speed: Speed,
    fixed: bool,
    b_size: usize,
    has_rows: bool,
    has_cols: bool,
) -> ([usize; 10], usize, bool) {
    let mut out = [PARTITION_NONE; 10];
    if b_size < BLOCK_8X8 {
        return (out, 1, false);
    }
    let forced = if has_rows && has_cols {
        PARTITION_NONE
    } else {
        PARTITION_SPLIT
    };
    if fixed {
        out[0] = forced;
        return (out, 1, false);
    }
    let (min, ext) = match speed {
        Speed::Slow => (4, b_size >= BLOCK_16X16),
        Speed::Default | Speed::Quick => (8, false),
        Speed::Fast => (16, false),
    };
    let all: &[usize] = match (has_rows, has_cols) {
        (true, true) if ext => &[
            PARTITION_NONE,
            PARTITION_HORZ,
            PARTITION_VERT,
            PARTITION_HORZ_A,
            PARTITION_HORZ_B,
            PARTITION_VERT_A,
            PARTITION_VERT_B,
            PARTITION_HORZ_4,
            PARTITION_VERT_4,
            PARTITION_SPLIT,
        ],
        (true, true) if speed == Speed::Slow => &[
            PARTITION_NONE,
            PARTITION_HORZ,
            PARTITION_VERT,
            PARTITION_SPLIT,
        ],
        // `Default` tries SPLIT second, then HORZ and VERT only where `rect_gate` lets them.
        (true, true) if matches!(speed, Speed::Default | Speed::Quick) => &[
            PARTITION_NONE,
            PARTITION_SPLIT,
            PARTITION_HORZ,
            PARTITION_VERT,
        ],
        // `Fast` tries no rectangular partition inside the frame.
        (true, true) => &[PARTITION_NONE, PARTITION_SPLIT],
        (false, true) => &[PARTITION_HORZ, PARTITION_SPLIT],
        (true, false) => &[PARTITION_VERT, PARTITION_SPLIT],
        (false, false) => &[PARTITION_SPLIT],
    };
    // 0 for BLOCK_INVALID.
    let side = |b: usize| {
        BLOCK_WIDTH
            .get(b)
            .zip(BLOCK_HEIGHT.get(b))
            .map_or(0, |(&w, &h)| w.min(h))
    };
    let mut n = 0;
    for &p in all {
        // The A and B partitions also code blocks of the split size.
        let ab = (PARTITION_HORZ_A..=PARTITION_VERT_B).contains(&p);
        let split = PARTITION_SUBSIZE[PARTITION_SPLIT][b_size];
        if side(PARTITION_SUBSIZE[p][b_size]) >= min
            && (!ab || side(split) >= min)
            && let Some(o) = out.get_mut(n)
        {
            *o = p;
            n += 1;
        }
    }
    if n == 0 {
        out[0] = forced;
        n = 1;
    }
    // Only `Default` inside the frame keeps all four of NONE, SPLIT, HORZ and VERT.
    (
        out,
        n,
        matches!(speed, Speed::Default | Speed::Quick) && n == 4,
    )
}

/// Whether the gated `Default` search tries HORZ and VERT, from the costs of NONE and SPLIT
/// and whether each quarter of the split is one block (`leaf`): only where SPLIT costs at most
/// `RECT_MARGIN` per mille more than NONE, and with `RECT_LEAF` only where the quarters are
/// leaves (a rectangle covers two quarters with one block, which detail inside a quarter rules
/// out).
fn rect_gate(none: u64, split: u64, leaf: bool) -> bool {
    (!RECT_LEAF || leaf)
        && u128::from(split) * 1000 <= u128::from(none) * (1000 + u128::from(RECT_MARGIN))
}

/// See [`rect_gate`].
const RECT_MARGIN: u64 = 500;
/// See [`rect_gate`].
const RECT_LEAF: bool = true;

/// The breakout of the gated search: a block whose NONE costs at most this many thousandths of
/// a bit (rate plus distortion over lambda) per luma sample tries nothing else. It does not
/// apply to a one-plane (`Mono`) image, the alpha plane.
const BREAKOUT_MBPP: u64 = 64;

/// `Prune::INTRAPARENT` skips the intra search of a block only when its inter cost is below
/// this many thousandths of a bit per luma sample (the unit of [`BREAKOUT_MBPP`]). Most of the
/// intra wins it would lose, nearly all on screen content, sit at or above it, and about 3% of the
/// time of that intra search (docs/inter-encoder.md, INTRAPARENT).
pub(crate) const INTRAPARENT_MBPP: u64 = 2048;

/// The RD cost `cost` of a block of size `b_size` in thousandths of a bit (rate plus distortion
/// over lambda) per luma sample, the unit of [`BREAKOUT_MBPP`].
pub(crate) fn mbpp(cost: u64, lambda: u64, b_size: usize) -> u64 {
    let px = (BLOCK_WIDTH[b_size] * BLOCK_HEIGHT[b_size]) as u128;
    let m = u128::from(cost) * 1000 / (u128::from(lambda) * 512 * px).max(1);
    u64::try_from(m).unwrap_or(u64::MAX)
}

/// What a trial changes in the area of a block, saved so that it can be put back: the mode
/// info arrays of the frame state the context derivations, `find_mv_stack` and the inter
/// prediction read, the above and left coefficient contexts, `BlockDecoded` and the samples of
/// `CurrFrame`. The arrays an inter frame leaves at one value in this encoder are not saved:
/// `CompGroupIdxs` (0) and `CompoundIdxs` (1); nor is `TxTypes`,
/// which only the chroma of an inter block reads, in its own area, after its luma (in every
/// pass) wrote it. Arrays the frame does not have (the inter ones in an intra frame) are
/// skipped by `copy_rect`.
struct Snapshot {
    r: usize,
    c: usize,
    /// The side of the area in units of 4 luma samples.
    n4: usize,
    /// `YModes`, `UVModes`, `TxSizes`, `MiSizes`, `InterTxSizes`, rows of `n4`.
    mi: [[u8; 256]; 5],
    /// `RefFrames[ ][ ][ 0 ]` and `[ 1 ]`.
    refs: [[i8; 256]; 2],
    is_inters: [bool; 256],
    mvs: [[[i16; 2]; 2]; 256],
    /// `InterpFilters`, which switchable filters (docs/inter-encoder.md step 10) change.
    filters: [[u8; 2]; 256],
    skips: [bool; 256],
    skip_modes: [bool; 256],
    /// Per plane: `AboveLevelContext`, `AboveDcContext`, `LeftLevelContext`, `LeftDcContext`.
    ctx: [[[u8; 16]; 4]; 3],
    bd: ctx::BlockDecoded,
    /// Per plane, rows of `n4 * 4` (luma) samples.
    px: [[u16; 4096]; 3],
}

impl Snapshot {
    /// Saves the area of the block of size `b_size` (a square) at (`r`, `c`).
    fn take(te: &TileEncoder<'_>, r: usize, c: usize, b_size: usize) -> Snapshot {
        let n4 = NUM_4X4_BLOCKS_WIDE[b_size].min(16);
        let mut s = Snapshot {
            r,
            c,
            n4,
            mi: [[0; 256]; 5],
            refs: [[0; 256]; 2],
            is_inters: [false; 256],
            mvs: [[[0; 2]; 2]; 256],
            filters: [[0; 2]; 256],
            skips: [false; 256],
            skip_modes: [false; 256],
            ctx: [[[0; 16]; 4]; 3],
            bd: te.block_decoded,
            px: [[0; 4096]; 3],
        };
        let fs = &*te.fs;
        let at = (r * fs.mi_cols + c, fs.mi_cols);
        let dims = s.mi_dims(te);
        let arrays = [
            &fs.y_modes,
            &fs.uv_modes,
            &fs.tx_sizes,
            &fs.mi_sizes,
            &fs.inter_tx_sizes,
        ];
        for (d, a) in s.mi.iter_mut().zip(arrays) {
            copy_rect(d, (0, n4), a, at, dims);
        }
        for (d, a) in s.refs.iter_mut().zip([&fs.ref_frames0, &fs.ref_frames1]) {
            copy_rect(d, (0, n4), a, at, dims);
        }
        copy_rect(&mut s.is_inters, (0, n4), &fs.is_inters, at, dims);
        copy_rect(&mut s.mvs, (0, n4), &fs.mvs, at, dims);
        copy_rect(&mut s.filters, (0, n4), &fs.interp_filters, at, dims);
        copy_rect(&mut s.skips, (0, n4), &fs.skips, at, dims);
        copy_rect(&mut s.skip_modes, (0, n4), &fs.skip_modes, at, dims);
        for plane in 0..fs.num_planes.min(3) {
            let ((x4, w4), (y4, h4)) = s.ctx_spans(te, plane);
            let arrays = [
                &te.above_level_context[plane],
                &te.above_dc_context[plane],
                &te.left_level_context[plane],
                &te.left_dc_context[plane],
            ];
            let spans = [(x4, w4), (x4, w4), (y4, h4), (y4, h4)];
            for ((d, a), (i, n)) in s.ctx[plane].iter_mut().zip(arrays).zip(spans) {
                copy_rect(d, (0, 16), a, (i, 16), (n, 1));
            }
            let (at, w, rows) = s.px_area(te, plane);
            let p = &fs.curr_frame[plane];
            copy_rect(&mut s.px[plane], (0, w), &p.px, at, (w, rows));
        }
        s
    }

    /// Puts the saved area back.
    fn restore(&self, te: &mut TileEncoder<'_>) {
        let n4 = self.n4;
        let dims = self.mi_dims(te);
        let px_areas: [_; 3] = std::array::from_fn(|p| self.px_area(te, p));
        let spans: [_; 3] = std::array::from_fn(|p| self.ctx_spans(te, p));
        te.block_decoded = self.bd;
        let fs = &mut *te.fs;
        let at = (self.r * fs.mi_cols + self.c, fs.mi_cols);
        let arrays = [
            &mut fs.y_modes,
            &mut fs.uv_modes,
            &mut fs.tx_sizes,
            &mut fs.mi_sizes,
            &mut fs.inter_tx_sizes,
        ];
        for (a, s) in arrays.into_iter().zip(&self.mi) {
            copy_rect(a, at, s, (0, n4), dims);
        }
        let refs = [&mut fs.ref_frames0, &mut fs.ref_frames1];
        for (a, s) in refs.into_iter().zip(&self.refs) {
            copy_rect(a, at, s, (0, n4), dims);
        }
        copy_rect(&mut fs.is_inters, at, &self.is_inters, (0, n4), dims);
        copy_rect(&mut fs.mvs, at, &self.mvs, (0, n4), dims);
        copy_rect(&mut fs.interp_filters, at, &self.filters, (0, n4), dims);
        copy_rect(&mut fs.skips, at, &self.skips, (0, n4), dims);
        copy_rect(&mut fs.skip_modes, at, &self.skip_modes, (0, n4), dims);
        for plane in 0..fs.num_planes.min(3) {
            let ((x4, w4), (y4, h4)) = spans[plane];
            let arrays = [
                &mut te.above_level_context[plane],
                &mut te.above_dc_context[plane],
                &mut te.left_level_context[plane],
                &mut te.left_dc_context[plane],
            ];
            let s = [(x4, w4), (x4, w4), (y4, h4), (y4, h4)];
            for ((a, d), (i, n)) in arrays.into_iter().zip(&self.ctx[plane]).zip(s) {
                copy_rect(a, (i, 16), d, (0, 16), (n, 1));
            }
            let (at, w, rows) = px_areas[plane];
            copy_rect(
                &mut fs.curr_frame[plane].px,
                at,
                &self.px[plane],
                (0, w),
                (w, rows),
            );
        }
    }

    /// The columns and rows of mode info of the area inside the frame.
    fn mi_dims(&self, te: &TileEncoder<'_>) -> (usize, usize) {
        let fs = &*te.fs;
        (
            self.n4.min(fs.mi_cols.saturating_sub(self.c)),
            self.n4.min(fs.mi_rows.saturating_sub(self.r)),
        )
    }

    /// The (start, length) of the above and of the left context entries of `plane` over the
    /// area.
    fn ctx_spans(&self, te: &TileEncoder<'_>, plane: usize) -> ((usize, usize), (usize, usize)) {
        let (sx, sy) = plane_ss(te, plane);
        (
            (self.c >> sx, ((self.n4 - 1) >> sx) + 1),
            (self.r >> sy, ((self.n4 - 1) >> sy) + 1),
        )
    }

    /// The (start, stride), width and rows of the samples of `plane` over the area, inside the
    /// plane's buffer (none for a plane the frame does not have).
    fn px_area(&self, te: &TileEncoder<'_>, plane: usize) -> ((usize, usize), usize, usize) {
        let (sx, sy) = plane_ss(te, plane);
        let Some(p) = te.fs.curr_frame.get(plane) else {
            return ((0, 0), 0, 0);
        };
        let (x0, y0) = ((self.c * MI_SIZE) >> sx, (self.r * MI_SIZE) >> sy);
        let side = |s: usize| ((self.n4 * MI_SIZE) >> s).max(MI_SIZE);
        let w = side(sx).min(p.stride.saturating_sub(x0));
        let rows = side(sy).min((p.px.len() / p.stride.max(1)).saturating_sub(y0));
        ((y0 * p.stride + x0, p.stride), w, rows)
    }
}

/// `(subX, subY)` of `plane` in `te`.
fn plane_ss(te: &TileEncoder<'_>, plane: usize) -> (usize, usize) {
    if plane > 0 {
        (te.fs.subsampling_x, te.fs.subsampling_y)
    } else {
        (0, 0)
    }
}

#[cfg(test)]
mod tests {
    use crate::consts::*;
    use crate::enc::api::{DebugHooks, encode_frame};
    use crate::enc::{EncodeOptions, Image, Layout, Speed};
    use crate::tables::{BLOCK_HEIGHT, BLOCK_WIDTH, PARTITION_SUBSIZE};
    use crate::{ColorInfo, Limits};

    /// `MiSizes` (16 x 16 entries) of the encode of a 64x64 8-bit 4:2:0 image whose luma is
    /// `f(x, y)` and whose chroma is flat.
    fn mi_sizes(f: impl Fn(usize, usize) -> u16, speed: Speed, fixed_partition: bool) -> Vec<u8> {
        let y: Vec<u16> = (0..64 * 64).map(|i| f(i % 64, i / 64)).collect();
        let c = vec![128u16; 32 * 32];
        let img = Image {
            width: 64,
            height: 64,
            bit_depth: 8,
            layout: Layout::Yuv420,
            planes: [&y[..], &c[..], &c[..]],
            strides: [64, 32, 32],
            color: ColorInfo {
                color_primaries: 2,
                transfer_characteristics: 2,
                matrix_coefficients: 2,
                color_range: false,
                chroma_sample_position: 0,
            },
        };
        let opts = EncodeOptions {
            speed,
            ..EncodeOptions::default()
        };
        let hooks = DebugHooks {
            fixed_partition,
            ..DebugHooks::default()
        };
        let cancel = std::sync::atomic::AtomicBool::new(false);
        let (_, out) = encode_frame(&img, &opts, &[], &Limits::default(), &cancel, &hooks).unwrap();
        assert_eq!(out.fs.mi_sizes.len(), 256);
        out.fs.mi_sizes.clone()
    }

    /// A flat 64x64 image stays one 64x64 block. With one textured 8x8 corner (a checkerboard,
    /// which costs many coefficients in any transform that covers more than it) the 64x64
    /// splits, and the flat bottom-right quarter away from the texture stays one 32x32 block.
    /// With `fixed_partition` the textured image is one 64x64 block too, so the split is the
    /// search's.
    #[test]
    fn partition_splits_on_detail() {
        let flat = |_: usize, _: usize| 100u16;
        let corner = |x: usize, y: usize| -> u16 {
            if x < 8 && y < 8 {
                if (x + y).is_multiple_of(2) { 30 } else { 220 }
            } else {
                100
            }
        };
        for speed in [Speed::Slow, Speed::Default, Speed::Quick, Speed::Fast] {
            let s = mi_sizes(flat, speed, false);
            let n = s.iter().filter(|&&b| usize::from(b) == BLOCK_64X64).count();
            assert_eq!(n, 256, "flat, {speed:?}: {s:?}");
            let s = mi_sizes(corner, speed, false);
            assert_ne!(usize::from(s[0]), BLOCK_64X64, "corner, {speed:?}: {s:?}");
            assert_eq!(
                usize::from(s[8 * 16 + 8]),
                BLOCK_32X32,
                "corner, {speed:?}: {s:?}"
            );
            // At `Fast` no block is under 16 (the 64x64 image has no frame edge to force one).
            let side = |b: &u8| BLOCK_WIDTH[usize::from(*b)].min(BLOCK_HEIGHT[usize::from(*b)]);
            if speed == Speed::Fast {
                assert!(s.iter().map(side).min() >= Some(16), "corner, Fast: {s:?}");
            }
        }
        let s = mi_sizes(corner, Speed::Default, true);
        let n = s.iter().filter(|&&b| usize::from(b) == BLOCK_64X64).count();
        assert_eq!(n, 256, "fixed partition: {s:?}");
    }

    /// The candidates of each speed, for every square size and frame edge case: every block a
    /// candidate makes (and the quarters of a split) has both sides at least 4 (`Slow`), 8
    /// (`Default`) or 16 (`Fast`), except the one forced partition when nothing else fits; the
    /// syntax allows each candidate there; `Slow` alone tries the A, B and 4-way partitions.
    /// The expected counts pin each rule: inside the frame a 64x64 has 10 candidates at
    /// `Slow`, 4 at `Default` (HORZ and VERT gated) and 2 at `Fast`; a 16x16 has 10, 4 and 1;
    /// an 8x8 has 4, 1 and 1.
    #[test]
    fn candidates_follow_speed() {
        let side = |b: usize| BLOCK_WIDTH[b].min(BLOCK_HEIGHT[b]);
        let mut checked = 0;
        for (speed, min) in [
            (Speed::Slow, 4),
            (Speed::Default, 8),
            (Speed::Quick, 8),
            (Speed::Fast, 16),
        ] {
            for b in [BLOCK_8X8, BLOCK_16X16, BLOCK_32X32, BLOCK_64X64] {
                for (has_rows, has_cols) in [(true, true), (false, true), (true, false)] {
                    let (parts, n, gated) = super::candidates(speed, false, b, has_rows, has_cols);
                    let parts = &parts[..n];
                    let allowed: &[usize] = match (has_rows, has_cols) {
                        (true, true) if b == BLOCK_8X8 => &[0, 1, 2, 3],
                        (true, true) => &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
                        (false, true) => &[PARTITION_HORZ, PARTITION_SPLIT],
                        _ => &[PARTITION_VERT, PARTITION_SPLIT],
                    };
                    for &p in parts {
                        assert!(allowed.contains(&p), "{speed:?} {b} {p}");
                        let ab = (PARTITION_HORZ_A..=PARTITION_VERT_B).contains(&p);
                        let fits = side(PARTITION_SUBSIZE[p][b]) >= min
                            && (!ab || side(PARTITION_SUBSIZE[PARTITION_SPLIT][b]) >= min);
                        assert!(fits || n == 1, "{speed:?} {b} {p}");
                        assert!(
                            p < PARTITION_HORZ_A || speed == Speed::Slow,
                            "{speed:?} {p}"
                        );
                        checked += 1;
                    }
                    if (has_rows, has_cols) == (true, true) {
                        let want = match (speed, b) {
                            (Speed::Slow, BLOCK_8X8) => 4,
                            (Speed::Slow, _) => 10,
                            (Speed::Default | Speed::Quick, BLOCK_8X8)
                            | (Speed::Fast, BLOCK_8X8) => 1,
                            (Speed::Fast, BLOCK_16X16) => 1,
                            (Speed::Default | Speed::Quick, _) => 4,
                            _ => 2,
                        };
                        assert_eq!(n, want, "{speed:?} {b}: {parts:?}");
                        assert_eq!(
                            gated,
                            matches!(speed, Speed::Default | Speed::Quick) && n == 4,
                            "{speed:?} {b}"
                        );
                        // `Default` tries SPLIT second (HORZ and VERT behind the gate); `Fast`
                        // tries no rectangle.
                        if gated {
                            assert_eq!(
                                parts,
                                &[
                                    PARTITION_NONE,
                                    PARTITION_SPLIT,
                                    PARTITION_HORZ,
                                    PARTITION_VERT
                                ],
                                "{b}"
                            );
                        }
                        if speed == Speed::Fast {
                            assert!(
                                !parts.contains(&PARTITION_HORZ)
                                    && !parts.contains(&PARTITION_VERT),
                                "{speed:?} {b}: {parts:?}"
                            );
                        }
                        // Every single candidate inside the frame is NONE, forced or not.
                        if n == 1 {
                            assert_eq!(parts, &[PARTITION_NONE], "{speed:?} {b}");
                        }
                    } else {
                        let edge = if has_rows {
                            PARTITION_VERT
                        } else {
                            PARTITION_HORZ
                        };
                        let want: &[usize] = if side(PARTITION_SUBSIZE[PARTITION_SPLIT][b]) >= min {
                            &[edge, PARTITION_SPLIT]
                        } else {
                            &[PARTITION_SPLIT]
                        };
                        assert_eq!(parts, want, "{speed:?} {b} edge");
                    }
                }
            }
        }
        assert!(checked > 60, "{checked}");
        let (parts, n, _) = super::candidates(Speed::Slow, true, BLOCK_64X64, false, true);
        assert_eq!(&parts[..n], &[PARTITION_SPLIT]);
    }
}
