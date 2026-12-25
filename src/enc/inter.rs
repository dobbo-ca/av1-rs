//! The mode info of an inter block written: the inverse of `inter_block_mode_info( )` (spec
//! 5.11.23) of `crate::inter` for one reference or an average compound pair, with
//! `read_ref_frames( )` (5.11.25), `compound_mode`, the DRL index, `assign_mv( isCompound )`
//! (5.11.26) and `read_mv( )` / `read_mv_component( )` (5.11.31, 5.11.32) of `crate::intrabc`.
//! The contexts are the decoder's: `crate::ctx` over [`RefNeighbours`] and the [`MvStack`] of
//! `find_mv_stack( )` (`crate::mvpred`).
//!
//! Each writer returns the cost of its symbols in 1/512 bit from the CDFs as they are, and
//! codes them only with `write`, so a call without `write` is the mode cost of the RD search.
//!
//! The inter decision of a block ([`search_inter`], docs/inter-encoder.md 4.6): `GLOBALMV`,
//! `NEARESTMV`, `NEARMV` and `NEWMV` on each of `LAST_FRAME`, `LAST2_FRAME`, `LAST3_FRAME`,
//! `GOLDEN_FRAME` and, in a frame shown after a hidden frame, `ALTREF_FRAME` ([`SEARCHED`]),
//! each with and without residual, the `NEWMV` vectors from the
//! motion search of `crate::enc::motion` ([`new_vectors`], fewer with `Prune::NEWREFS`); from
//! step 7 the average compound candidates of the pairs [`PAIRS`] (fewer with
//! `Prune::COMPREFS`) and skip mode; and the skip exit of 4.6 ([`skip_settled`]); with
//! `Prune::MODEL` only the 2 keys of least SATD score (1 at `Fast`) code a residual. The CDFs are
//! frozen while a superblock is searched, so the writers without `write` and [`MvCost`] are its
//! mode and vector cost tables.

use super::Speed;
use super::api::Prune;
use super::cost::symbol_cost;
use super::mode;
use super::motion::{self, Luma, Search};
use super::partition;
use super::rdo::{rd_cost, satd_cost};
use super::symbol::SymbolEncoder;
use super::tile::{TileEncoder, put};
use super::txfm::{self, DCT_TX, InterTx, MAX_TX_BLOCKS};
use crate::cdf::CdfContext;
use crate::consts::*;
use crate::ctx::{self, RefNeighbours};
use crate::error::Error;
use crate::header::{FrameHeader, get_relative_dist};
use crate::inter::{get_mode, has_nearmv, needs_interp_filter};
use crate::mc::PRED_LEN;
use crate::mvpred::{MvStack, narrow_mv};
use std::ops::RangeInclusive;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Instant;

/// The inter decision of one block: one reference (`RefFrame[ 1 ]` `NONE`) or an average
/// compound pair, or skip mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct InterDec {
    /// `RefFrame`: `[ 0 ]` `LAST_FRAME` to `ALTREF_FRAME`; `[ 1 ]` `NONE` for one reference,
    /// else the second reference of the pair.
    pub ref_frame: [i8; 2],
    /// `YMode`: `NEARESTMV` to `NEWMV` with one reference, `NEAREST_NEARESTMV` to `NEW_NEWMV`
    /// with two.
    pub mode: u8,
    /// `RefMvIdx`, one of [`ref_mv_idxs`].
    pub ref_mv_idx: u8,
    /// `Mv[ 0 ]` and `Mv[ 1 ]`, `[ row, col ]` in 1/8 sample units; `Mv[ 1 ]` is 0 with one
    /// reference, as the decoder stores it.
    pub mv: [[i16; 2]; 2],
    /// `skip`: no residual.
    pub skip: bool,
    /// `skip_mode` (spec 5.11.10): `NEAREST_NEARESTMV` on `SkipModeFrame`, `RefMvIdx` 0 and
    /// `skip`, none of them coded.
    pub skip_mode: bool,
    /// The encoder's, not coded: `skip` taken by the exit of docs/inter-encoder.md 4.6
    /// ([`skip_settled`], not at `Slow`), the prediction's error worth less than the rate any
    /// residual adds.
    pub settled: bool,
    /// `interp_filter[ 0 ]` and `[ 1 ]` (`enable_dual_filter` is 0): `EIGHTTAP`, or with
    /// switchable filters (docs/inter-encoder.md step 10) `EIGHTTAP_SMOOTH` or `EIGHTTAP_SHARP`
    /// where the block codes `interp_filter` ([`codes_interp_filter`]).
    pub filter: u8,
}

impl InterDec {
    /// Whether a block that chose `self` ends its search by the exits of docs/inter-encoder.md
    /// 4.6 (not at `Slow`): a `settled` skip with `GLOBALMV`, `NEARESTMV`, `GLOBAL_GLOBALMV` or
    /// `NEAREST_NEARESTMV` (skip mode among them), which tries no intra mode and, as
    /// `PARTITION_NONE`, no smaller partition. Its squared error over the whole block is at most
    /// `lambda` times a few bits ([`skip_settled`]), so no alternative can be visibly better.
    pub(crate) fn ends_search(&self) -> bool {
        let modes = matches!(
            usize::from(self.mode),
            GLOBALMV | NEARESTMV | GLOBAL_GLOBALMV | NEAREST_NEARESTMV
        );
        self.settled && modes
    }
}

/// `PredMv[ list ]` of `assign_mv( isCompound )` (spec 5.11.26, `src/inter.rs`) for the list
/// `list` of a block whose mode for that list (`get_mode( list )`) is `mode`, with `RefMvIdx`
/// equal to `ref_mv_idx`, from the stack `st`. Every list whose mode is not `NEWMV` has this as
/// its `Mv[ list ]` (after `narrow_mv`).
pub(crate) fn pred_mv(st: &MvStack, mode: usize, ref_mv_idx: usize, list: usize) -> [i32; 2] {
    let at = |m: &[[i32; 2]; 2]| m.get(list).copied().unwrap_or_default();
    if mode == GLOBALMV {
        at(&st.global_mvs)
    } else if mode == NEARESTMV || (mode == NEWMV && st.num <= 1) {
        at(&st.mv[0])
    } else {
        st.mv.get(ref_mv_idx).map_or([0; 2], at)
    }
}

/// The `RefMvIdx` values the `drl_mode` symbols of spec 5.11.23 code for a block with `YMode`
/// equal to `mode` and the stack `st`: up to 2 above 0 for `NEWMV` and `NEW_NEWMV`, up to 2
/// above 1 for the modes with `has_nearmv( )`, each only while `NumMvFound` has an entry past
/// it; 0 for the other modes.
pub(crate) fn ref_mv_idxs(st: &MvStack, mode: usize) -> RangeInclusive<usize> {
    match mode {
        NEWMV | NEW_NEWMV => 0..=st.num.saturating_sub(1).min(2),
        m if has_nearmv(m) => 1..=st.num.max(2).saturating_sub(1).min(3),
        _ => 0..=0,
    }
}

/// Whether `read_ref_frames( )` (spec 5.11.25) reads `comp_mode` for a block of size `size`:
/// with `reference_select`, for a block of at least 8x8 (`Min( bw4, bh4 )` at least 2), the
/// blocks where `read_skip_mode( )` reads `skip_mode` too when it is present.
pub(crate) fn codes_comp_mode(fh: &FrameHeader, size: usize) -> bool {
    use crate::tables::{NUM_4X4_BLOCKS_HIGH, NUM_4X4_BLOCKS_WIDE};
    let n4 = |t: &[usize]| t.get(size).copied().unwrap_or(0);
    fh.reference_select && n4(&NUM_4X4_BLOCKS_WIDE).min(n4(&NUM_4X4_BLOCKS_HIGH)) >= 2
}

/// One coded component of a motion vector difference: the symbols of spec 5.11.32
/// `read_mv_component( )`.
#[derive(Debug, Clone, Copy)]
struct MvComp {
    /// `mv_sign`.
    sign: usize,
    /// `mv_class`.
    class: usize,
    /// `mv_class0_bit` for class 0, else the `mv_bit`s (`mv_bit` `i` is bit `i`).
    int: usize,
    /// `mv_class0_fr` or `mv_fr` (3 when not coded).
    fr: usize,
    /// `mv_class0_hp` or `mv_hp` (1 when not coded).
    hp: usize,
}

/// The symbols of the difference component `v` (the inverse of `read_mv_component( )`), `None`
/// for 0 (not coded, by `mv_joint`). With `force_integer_mv` the fraction must be 3, without
/// `allow_high_precision_mv` the high precision bit must be 1 (the values the decoder takes when
/// it reads none).
///
/// # Errors
/// `Invalid` for `|v|` above 2^14 or a component finer than the precision.
fn mv_comp(force_integer_mv: bool, high_precision: bool, v: i32) -> Result<Option<MvComp>, Error> {
    if v == 0 {
        return Ok(None);
    }
    // v is not 0, so |v| - 1 does not wrap.
    let z = v.unsigned_abs() as usize - 1;
    if z >= 1 << 14 {
        return Err(Error::Invalid("motion vector difference out of range"));
    }
    let (class, int, off) = if z < CLASS0_SIZE << 3 {
        (MV_CLASS_0, z >> 3, z)
    } else {
        // z >> 3 is 2 to 2047, so the class is 1 to 10 and `int` has `class` bits.
        let class = (z >> 3).ilog2() as usize;
        let off = z - (CLASS0_SIZE << (class + 2));
        (class, off >> 3, off)
    };
    let (fr, hp) = ((off >> 1) & 3, off & 1);
    if (force_integer_mv && fr != 3) || (!high_precision && hp != 1) {
        return Err(Error::Invalid(
            "motion vector difference finer than the precision",
        ));
    }
    Ok(Some(MvComp {
        sign: usize::from(v < 0),
        class,
        int,
        fr,
        hp,
    }))
}

/// The components of the difference `diff` (`[ row, col ]`) at the precision of `fh`.
///
/// # Errors
/// As [`mv_comp`].
fn mv_comps(fh: &FrameHeader, diff: [i32; 2]) -> Result<[Option<MvComp>; 2], Error> {
    let comp = |v| mv_comp(fh.force_integer_mv, fh.allow_high_precision_mv, v);
    Ok([comp(diff[0])?, comp(diff[1])?])
}

/// Codes `mv_joint` and the components `comps` (row, then column) with `MvCtx` 0. Returns the
/// cost.
fn put_mv(
    enc: &mut SymbolEncoder,
    write: bool,
    cdf: &mut CdfContext,
    fh: &FrameHeader,
    comps: [Option<MvComp>; 2],
) -> u32 {
    // MV_JOINT_HZVNZ (2) has a row, MV_JOINT_HNZVZ (1) a column.
    let joint = (usize::from(comps[0].is_some()) << 1) | usize::from(comps[1].is_some());
    let mut rate = put(enc, write, joint, &mut cdf.mv_joint_cdf[0]);
    for (comp, m) in comps.into_iter().enumerate() {
        let Some(m) = m else {
            continue;
        };
        rate += put(enc, write, m.sign, &mut cdf.mv_sign_cdf[0][comp]);
        rate += put(enc, write, m.class, &mut cdf.mv_class_cdf[0][comp]);
        let (fr_cdf, hp_cdf) = if m.class == MV_CLASS_0 {
            rate += put(enc, write, m.int, &mut cdf.mv_class0_bit_cdf[0][comp]);
            (
                &mut cdf.mv_class0_fr_cdf[0][comp][m.int & 1],
                &mut cdf.mv_class0_hp_cdf[0][comp],
            )
        } else {
            let bits = cdf.mv_bit_cdf[0][comp].iter_mut().enumerate();
            for (i, row) in bits.take(m.class) {
                rate += put(enc, write, (m.int >> i) & 1, row);
            }
            (&mut cdf.mv_fr_cdf[0][comp], &mut cdf.mv_hp_cdf[0][comp])
        };
        if !fh.force_integer_mv {
            rate += put(enc, write, m.fr, fr_cdf);
        }
        if fh.allow_high_precision_mv {
            rate += put(enc, write, m.hp, hp_cdf);
        }
    }
    rate
}

/// Spec 5.11.31 `read_mv( 0 )` written for the difference `diff` (`Mv[ 0 ] - PredMv[ 0 ]`,
/// `[ row, col ]` in 1/8 sample units) of a block of an inter frame (`MvCtx` 0), at the
/// precision of `fh` (`force_integer_mv`, `allow_high_precision_mv`). Returns the cost; codes
/// the symbols when `write`.
///
/// # Errors
/// `Invalid`, before anything is coded, for a component above 2^14 in magnitude or finer than
/// the precision.
pub(crate) fn write_mv(
    enc: &mut SymbolEncoder,
    write: bool,
    cdf: &mut CdfContext,
    fh: &FrameHeader,
    diff: [i32; 2],
) -> Result<u32, Error> {
    let comps = mv_comps(fh, diff)?;
    Ok(put_mv(enc, write, cdf, fh, comps))
}

/// Whether the inter block of `MiSize` `size` with the decision `d` codes `interp_filter`
/// (`read_interp_filters( )` of spec 5.11.23): in a frame with switchable filters, where the
/// decoder's `needs_interp_filter( )` says (`motion_mode` is `SIMPLE`; never for skip mode).
pub(crate) fn codes_interp_filter(fh: &FrameHeader, size: usize, d: &InterDec) -> bool {
    let block = (size, d.skip_mode, SIMPLE);
    fh.interpolation_filter == SWITCHABLE
        && needs_interp_filter(fh, block, usize::from(d.mode), d.ref_frame)
}

/// The symbols of spec 5.11.23 `inter_block_mode_info( )` after `is_inter` for the decision
/// `d` (not skip mode, which codes none), in a frame with segmentation, interintra, switchable
/// motion modes, `enable_dual_filter`, `enable_jnt_comp` and `enable_masked_compound` off:
/// `read_ref_frames( )` (`comp_mode` where [`codes_comp_mode`]; then for one reference the
/// single reference bits, any of `LAST_FRAME` to `ALTREF_FRAME`, and `new_mv`, `zero_mv` and
/// `ref_mv`; for a compound pair `comp_ref_type` and either `UNIDIR_COMP_REFERENCE` with the
/// `uni_comp_ref` bits, or `BIDIR_COMP_REFERENCE` with `comp_ref`, `comp_ref_p1` or
/// `comp_ref_p2`, `comp_bwdref` and `comp_bwdref_p1`, for any of `LAST_FRAME` to `GOLDEN_FRAME`
/// with any of `BWDREF_FRAME` to `ALTREF_FRAME`; then `compound_mode`), the
/// `drl_mode` symbols, [`write_mv`] of the difference
/// `Mv[ i ] - PredMv[ i ]` of each list `i` whose mode is `NEWMV`, list 0 first, and
/// `interp_filter[ 0 ]` `d.filter` where [`codes_interp_filter`], with the context
/// `filter_ctx` (`crate::ctx::interp_filter_ctx` of the block for `d.ref_frame`, direction 0).
/// No `comp_group_idx` or `compound_idx` is coded: the compound type is `COMPOUND_AVERAGE`.
/// The block is `n`, its neighbours, `st`, the stack of `find_mv_stack::<true>` for `RefFrame`
/// `d.ref_frame`, and `size`, its `MiSize`. Returns the cost; codes the symbols when `write`.
///
/// # Errors
/// `Invalid`, before anything is coded, for skip mode, a reference or pair out of range (a
/// pair that is neither of those, or in a block that does not code `comp_mode`),
/// a mode of the other kind, a `RefMvIdx` outside [`ref_mv_idxs`], a nonzero `Mv[ 1 ]` with one
/// reference, a vector the decoder refuses (`narrow_mv`), a vector other than `PredMv[ i ]` for
/// a list whose mode is not `NEWMV`, a difference [`write_mv`] refuses, a filter above
/// `EIGHTTAP_SHARP` or a `filter_ctx` out of range where `interp_filter` is coded, or a filter
/// other than the one the decoder takes where it is not (the frame's, `EIGHTTAP` with
/// switchable filters).
pub(crate) fn write_inter_block_mode_info(
    enc: &mut SymbolEncoder,
    write: bool,
    cdf: &mut CdfContext,
    fh: &FrameHeader,
    (n, st, size): (&RefNeighbours, &MvStack, usize),
    d: &InterDec,
    filter_ctx: usize,
) -> Result<u32, Error> {
    let bad = Error::Invalid("inter decision the syntax cannot code");
    let r = usize::try_from(d.ref_frame[0]).map_err(|_| bad)?;
    let (mode, ref_mv_idx) = (usize::from(d.mode), usize::from(d.ref_mv_idx));
    let comp_mode = codes_comp_mode(fh, size);
    // The second reference of a compound pair.
    let second = usize::try_from(d.ref_frame[1])
        .ok()
        .filter(|&b| b > INTRA_FRAME);
    // A pair of a forward and a backward reference: `comp_ref_type` `BIDIR_COMP_REFERENCE`.
    let bidir = second.is_some_and(|b| (BWDREF_FRAME..=ALTREF_FRAME).contains(&b))
        && (LAST_FRAME..=GOLDEN_FRAME).contains(&r);
    let refs_ok = match second {
        Some(b) => {
            let pair = (r == LAST_FRAME && matches!(b, LAST2_FRAME | LAST3_FRAME | GOLDEN_FRAME))
                || (r == BWDREF_FRAME && b == ALTREF_FRAME);
            comp_mode && (pair || bidir)
        }
        None => {
            let single = d.ref_frame[1] == NONE && d.mv[1] == [0; 2];
            single && (LAST_FRAME..=ALTREF_FRAME).contains(&r)
        }
    };
    let modes = if second.is_some() {
        NEAREST_NEARESTMV..=NEW_NEWMV
    } else {
        NEARESTMV..=NEWMV
    };
    // `interp_filter`: coded, or the filter the decoder takes.
    let coded_filter = codes_interp_filter(fh, size, d);
    let filter_ok = if coded_filter {
        d.filter <= EIGHTTAP_SHARP && filter_ctx < INTERP_FILTER_CONTEXTS
    } else if fh.interpolation_filter == SWITCHABLE {
        d.filter == EIGHTTAP
    } else {
        d.filter == fh.interpolation_filter
    };
    if d.skip_mode
        || !filter_ok
        || !refs_ok
        || !modes.contains(&mode)
        || !ref_mv_idxs(st, mode).contains(&ref_mv_idx)
    {
        return Err(bad);
    }
    // The difference of each list whose mode is NEWMV; every other list must be its PredMv.
    let lists = 1 + usize::from(second.is_some());
    let mut diffs: [Option<[i32; 2]>; 2] = [None; 2];
    for (i, (diff, &v)) in diffs.iter_mut().zip(&d.mv).enumerate().take(lists) {
        let m = get_mode(mode, i);
        let pred = pred_mv(st, m, ref_mv_idx, i);
        if m == NEWMV {
            let mv = narrow_mv(v.map(i32::from))?.map(i32::from);
            let dv = [0, 1].map(|k| mv[k].saturating_sub(pred[k]));
            mv_comps(fh, dv)?;
            *diff = Some(dv);
        } else if narrow_mv(pred)? != v {
            return Err(bad);
        }
    }

    // read_ref_frames( ).
    let mut rate = 0;
    if comp_mode {
        let row = &mut cdf.comp_mode_cdf[ctx::comp_mode_ctx(n)];
        rate += put(enc, write, usize::from(second.is_some()), row);
    }
    if let Some(b) = second {
        let row = &mut cdf.comp_ref_type_cdf[ctx::comp_ref_type_ctx(n)];
        let ref_type = if bidir {
            BIDIR_COMP_REFERENCE
        } else {
            UNIDIR_COMP_REFERENCE
        };
        rate += put(enc, write, ref_type, row);
        if bidir {
            // read_bidir_comp_refs( ): comp_ref 1 is LAST3 or GOLDEN, then comp_ref_p2 1 is
            // GOLDEN, else comp_ref_p1 1 is LAST2; comp_bwdref 1 is ALTREF, else comp_bwdref_p1
            // 1 is ALTREF2.
            let mut fwd = |k: usize, c: usize, v: bool| {
                put(enc, write, usize::from(v), &mut cdf.comp_ref_cdf[c][k])
            };
            rate += fwd(0, ctx::comp_ref_ctx(n), r >= LAST3_FRAME);
            rate += if r >= LAST3_FRAME {
                fwd(2, ctx::comp_ref_p2_ctx(n), r == GOLDEN_FRAME)
            } else {
                fwd(1, ctx::comp_ref_p1_ctx(n), r == LAST2_FRAME)
            };
            let mut bwd = |k: usize, c: usize, v: bool| {
                put(enc, write, usize::from(v), &mut cdf.comp_bwd_ref_cdf[c][k])
            };
            rate += bwd(0, ctx::comp_bwdref_ctx(n), b == ALTREF_FRAME);
            if b != ALTREF_FRAME {
                rate += bwd(1, ctx::comp_bwdref_p1_ctx(n), b == ALTREF2_FRAME);
            }
        } else {
            // read_uni_comp_refs( ): 1 is (BWDREF, ALTREF); then 0 is (LAST, LAST2); then 1 is
            // (LAST, GOLDEN), 0 (LAST, LAST3).
            let mut bit = |k: usize, c: usize, v: bool| {
                put(enc, write, usize::from(v), &mut cdf.uni_comp_ref_cdf[c][k])
            };
            rate += bit(0, ctx::single_ref_p1_ctx(n), r == BWDREF_FRAME);
            if r == LAST_FRAME {
                rate += bit(1, ctx::uni_comp_ref_p1_ctx(n), b != LAST2_FRAME);
                if b != LAST2_FRAME {
                    rate += bit(2, ctx::comp_ref_p2_ctx(n), b == GOLDEN_FRAME);
                }
            }
        }
        // compound_mode, from the contexts of the compound stack.
        let k = ctx::compound_mode_ctx(st.new_mv_context, st.ref_mv_context);
        let s = mode.saturating_sub(NEAREST_NEARESTMV);
        rate += put(enc, write, s, &mut cdf.compound_mode_cdf[k]);
    } else {
        // read_single_ref( ).
        let mut bit = |k: usize, c: usize, b: bool| {
            put(enc, write, usize::from(b), &mut cdf.single_ref_cdf[c][k])
        };
        rate += bit(0, ctx::single_ref_p1_ctx(n), r >= BWDREF_FRAME);
        if r >= BWDREF_FRAME {
            rate += bit(1, ctx::comp_bwdref_ctx(n), r == ALTREF_FRAME);
            if r != ALTREF_FRAME {
                rate += bit(5, ctx::comp_bwdref_p1_ctx(n), r == ALTREF2_FRAME);
            }
        } else if r >= LAST3_FRAME {
            rate += bit(2, ctx::comp_ref_ctx(n), true);
            rate += bit(4, ctx::comp_ref_p2_ctx(n), r == GOLDEN_FRAME);
        } else {
            rate += bit(2, ctx::comp_ref_ctx(n), false);
            rate += bit(3, ctx::comp_ref_p1_ctx(n), r == LAST2_FRAME);
        }

        // new_mv, zero_mv, ref_mv: 0 is NEWMV, GLOBALMV, NEARESTMV in turn.
        let new_mv = usize::from(mode != NEWMV);
        rate += put(enc, write, new_mv, &mut cdf.new_mv_cdf[st.new_mv_context]);
        if mode != NEWMV {
            let zero_mv = usize::from(mode != GLOBALMV);
            let row = &mut cdf.zero_mv_cdf[st.zero_mv_context];
            rate += put(enc, write, zero_mv, row);
            if mode != GLOBALMV {
                let ref_mv = usize::from(mode == NEARMV);
                rate += put(enc, write, ref_mv, &mut cdf.ref_mv_cdf[st.ref_mv_context]);
            }
        }
    }

    // drl_mode: 1 moves on to the next index while the stack has an entry past it.
    if mode == NEWMV || mode == NEW_NEWMV || has_nearmv(mode) {
        let first = usize::from(has_nearmv(mode));
        for idx in first..first + 2 {
            if st.num > idx + 1 {
                let more = ref_mv_idx != idx;
                let row = &mut cdf.drl_mode_cdf[st.drl_ctx_stack[idx]];
                rate += put(enc, write, usize::from(more), row);
                if !more {
                    break;
                }
            }
        }
    }

    for diff in diffs.into_iter().flatten() {
        rate += write_mv(enc, write, cdf, fh, diff)?;
    }

    // read_interp_filters( ): one symbol, `enable_dual_filter` being 0.
    if coded_filter && let Some(row) = cdf.interp_filter_cdf.get_mut(filter_ctx) {
        rate += put(enc, write, usize::from(d.filter), row);
    }
    Ok(rate)
}

/// The cost of each motion vector symbol (`MvCtx` 0) from the CDFs as they are, for the motion
/// search: [`MvCost::cost`] is the cost [`write_mv`] returns.
pub(crate) struct MvCost {
    joint: [u32; MV_JOINTS],
    comp: [CompCost; 2],
    /// Per component, the cost of `|v|` = `z + 1` without the sign (`u32::MAX` for a `v`
    /// finer than the precision), for `z` below [`MAG_TAB`].
    mag: [[u32; MAG_TAB]; 2],
    force_integer_mv: bool,
    high_precision: bool,
}

/// The magnitudes (1/8 samples, less one) [`MvCost`] tabulates: 64 samples.
const MAG_TAB: usize = 512;

/// The costs of the symbols of one component in [`MvCost`].
struct CompCost {
    sign: [u32; 2],
    class: [u32; MV_CLASSES],
    class0_bit: [u32; 2],
    class0_fr: [[u32; 4]; 2],
    class0_hp: [u32; 2],
    bits: [[u32; 2]; MV_OFFSET_BITS],
    fr: [u32; 4],
    hp: [u32; 2],
}

impl MvCost {
    /// The costs from `cdf`, at the precision of `fh`.
    pub(crate) fn new(cdf: &CdfContext, fh: &FrameHeader) -> MvCost {
        fn costs<const N: usize>(cdf: &[u16]) -> [u32; N] {
            std::array::from_fn(|s| super::cost::symbol_cost(cdf, s))
        }
        let comp = |c: usize| CompCost {
            sign: costs(&cdf.mv_sign_cdf[0][c]),
            class: costs(&cdf.mv_class_cdf[0][c]),
            class0_bit: costs(&cdf.mv_class0_bit_cdf[0][c]),
            class0_fr: std::array::from_fn(|b| costs(&cdf.mv_class0_fr_cdf[0][c][b])),
            class0_hp: costs(&cdf.mv_class0_hp_cdf[0][c]),
            bits: std::array::from_fn(|i| costs(&cdf.mv_bit_cdf[0][c][i])),
            fr: costs(&cdf.mv_fr_cdf[0][c]),
            hp: costs(&cdf.mv_hp_cdf[0][c]),
        };
        let mut cost = MvCost {
            joint: costs(&cdf.mv_joint_cdf[0]),
            comp: [comp(0), comp(1)],
            mag: [[u32::MAX; MAG_TAB]; 2],
            force_integer_mv: fh.force_integer_mv,
            high_precision: fh.allow_high_precision_mv,
        };
        cost.mag = std::array::from_fn(|c| {
            std::array::from_fn(|z| cost.mag_rate(c, z as i32 + 1).unwrap_or(u32::MAX))
        });
        cost
    }

    /// The cost of the component `c` of magnitude `|v|` (not 0) without its sign; `None` for a
    /// `v` [`write_mv`] refuses.
    fn mag_rate(&self, c: usize, v: i32) -> Option<u32> {
        let Ok(Some(m)) = mv_comp(self.force_integer_mv, self.high_precision, v) else {
            return None;
        };
        let c = &self.comp[c];
        let mut rate = c.class[m.class];
        let (fr, hp) = if m.class == MV_CLASS_0 {
            rate += c.class0_bit[m.int];
            (c.class0_fr[m.int][m.fr], c.class0_hp[m.hp])
        } else {
            for (i, bit) in c.bits.iter().enumerate().take(m.class) {
                rate += bit[(m.int >> i) & 1];
            }
            (c.fr[m.fr], c.hp[m.hp])
        };
        if !self.force_integer_mv {
            rate += fr;
        }
        if self.high_precision {
            rate += hp;
        }
        Some(rate)
    }

    /// The cost of [`write_mv`] for `diff`; `u32::MAX` for a difference it refuses.
    pub(crate) fn cost(&self, diff: [i32; 2]) -> u32 {
        let joint = (usize::from(diff[0] != 0) << 1) | usize::from(diff[1] != 0);
        let mut rate = self.joint[joint];
        for (c, v) in diff.into_iter().enumerate() {
            if v == 0 {
                continue;
            }
            let z = v.unsigned_abs() as usize - 1;
            let mag = match self.mag[c].get(z) {
                Some(&r) => r,
                None => self.mag_rate(c, v.saturating_abs()).unwrap_or(u32::MAX),
            };
            if mag == u32::MAX {
                return u32::MAX;
            }
            rate += mag + self.comp[c].sign[usize::from(v < 0)];
        }
        rate
    }
}

/// The `ctx` of `txfm_split` (spec 9.3) of the node (`row`, `col`, `tx_sz`) of
/// `read_var_tx_size( )` in the block (`r`, `c`, `size`) of `fs`, as
/// `TileDecoder::txfm_split_ctx` derives it (`get_above_tx_width( )`, `get_left_tx_height( )`):
/// inside the block it reads the block's own `InterTxSizes`.
pub(crate) fn txfm_split_ctx(
    fs: &crate::frame::FrameState,
    (r, c, size): (usize, usize, usize),
    (row, col, tx_sz): (usize, usize, usize),
    avail_u: bool,
    avail_l: bool,
) -> usize {
    use crate::tables::{BLOCK_HEIGHT, BLOCK_WIDTH, TX_HEIGHT, TX_SIZE_SQR_UP, TX_WIDTH};
    let tab = |t: &[usize], i: usize| t.get(i).copied().unwrap_or(0);
    let flag = |v: &[bool], i: usize| v.get(i).copied().unwrap_or(false);
    let byte = |v: &[u8], i: usize| usize::from(v.get(i).copied().unwrap_or(0));
    // At the block's edge (`edge`), the above (left) block's width (height) when it is a skip
    // inter block; else the width (height) of the transform at the column (row).
    let side = |i: usize, edge: bool, block: &[usize], tx: &[usize]| {
        if edge && flag(&fs.skips, i) && flag(&fs.is_inters, i) {
            tab(block, byte(&fs.mi_sizes, i))
        } else {
            tab(tx, byte(&fs.inter_tx_sizes, i))
        }
    };
    let above_w = match row.checked_sub(1) {
        Some(up) if row > r || avail_u => {
            side(up * fs.mi_cols + col, row == r, &BLOCK_WIDTH, &TX_WIDTH)
        }
        _ => 64,
    };
    let left_h = match col.checked_sub(1) {
        Some(lc) if col > c || avail_l => {
            side(row * fs.mi_cols + lc, col == c, &BLOCK_HEIGHT, &TX_HEIGHT)
        }
        _ => 64,
    };
    let above = above_w < tab(&TX_WIDTH, tx_sz);
    let left = left_h < tab(&TX_HEIGHT, tx_sz);
    let (w, h) = (tab(&BLOCK_WIDTH, size), tab(&BLOCK_HEIGHT, size));
    let max_side = w.max(h).min(64);
    // find_tx_size( max_side, max_side ): the square transform sizes are in order of size.
    let max_tx_sz = max_side.trailing_zeros().saturating_sub(2) as usize;
    usize::from(tab(&TX_SIZE_SQR_UP, tx_sz) != max_tx_sz) * 3
        + (TX_SIZES - 1).saturating_sub(max_tx_sz) * 6
        + usize::from(above)
        + usize::from(left)
}

/// Whether `read_var_tx_size( )` (spec 5.11.17) reads a `txfm_split` for a non-skip inter
/// block of size `size`: with `TX_MODE_SELECT` for a block above 4x4, whose largest transform
/// is then not `TX_4X4` (no block is lossless).
pub(crate) fn codes_txfm_split(fh: &FrameHeader, size: usize) -> bool {
    size > BLOCK_4X4 && fh.tx_mode == TX_MODE_SELECT
}

/// The luma width and height of the current block of `te`.
fn block_dims(te: &TileEncoder<'_>) -> (usize, usize) {
    use crate::tables::{BLOCK_HEIGHT, BLOCK_WIDTH};
    let dim = |t: &[usize]| t.get(te.mi_size).copied().unwrap_or(0);
    (dim(&BLOCK_WIDTH), dim(&BLOCK_HEIGHT))
}

/// The references the inter search tries, in this order (docs/inter-encoder.md 4.1: BWDREF and
/// ALTREF2 are aliases of GOLDEN, never chosen; so is ALTREF except in a frame shown after a
/// hidden frame, where it names that frame, so [`distinct_refs`] drops it elsewhere).
const SEARCHED: [usize; 5] = [
    LAST_FRAME,
    LAST2_FRAME,
    LAST3_FRAME,
    GOLDEN_FRAME,
    ALTREF_FRAME,
];

/// The most distinct references a frame has: every slot plan names only slots 0 to 3
/// (docs/inter-encoder.md 4.1).
const MAX_REFS: usize = 4;

/// The seeds of the `NEWMV` search of the current block of `te` on `ref_frame`
/// (docs/inter-encoder.md 4.5 step 2), in order: the vectors of its stack `st`, zero, and the
/// pre-pass vector of the block's 64x64 superblock (`TileEncoder::prepass`, against LAST; none
/// when it is empty) times the order hint distance of `ref_frame` over LAST's, rounded toward
/// zero (none when LAST's is not positive). Returns the seeds and how many there are.
fn seeds(
    te: &TileEncoder<'_>,
    st: &MvStack,
    ref_frame: usize,
) -> ([[i32; 2]; MAX_REF_MV_STACK_SIZE + 2], usize) {
    // The block's position in the frame, in mode info units: a tile state's `mi_cols` is the
    // tile's, so the superblock columns are the frame header's.
    let (fr, fc) = (te.fs.mi_row0 + te.mi_row, te.fs.mi_col0 + te.mi_col);
    let sb_cols = (te.fh.mi_cols as usize).div_ceil(16);
    let k = (fr >> 4).saturating_mul(sb_cols).saturating_add(fc >> 4);
    let dist = |r: usize| {
        let hint = te.fh.order_hints.get(r).copied().unwrap_or(0);
        get_relative_dist(te.seq, te.fh.order_hint, hint)
    };
    let (last, this) = (dist(LAST_FRAME), dist(ref_frame));
    // Only where `last` is positive (the filter below).
    let scale = |v: i16| i32::from(v).saturating_mul(this) / last;
    let prepass = te.prepass.get(k).filter(|_| last > 0).map(|v| v.map(scale));
    let stack = st.mv.iter().take(st.num).map(|m| m[0]);
    let mut seeds = [[0i32; 2]; MAX_REF_MV_STACK_SIZE + 2];
    let mut n = 0;
    for v in stack.chain([[0; 2]]).chain(prepass) {
        if let Some(s) = seeds.get_mut(n) {
            *s = v;
            n += 1;
        }
    }
    (seeds, n)
}

/// Runs `f` on the motion search state of the current block of `te` on `ref_frame` (the MV
/// rate against `pred`) and the two halves of the prediction scratch (`PRED_LEN` long, then
/// the rest). `None` without the reference's luma or the scratch.
fn with_search<T>(
    te: &mut TileEncoder<'_>,
    ref_frame: usize,
    pred: [i32; 2],
    f: impl FnOnce(&Search<'_>, &mut [i32], &mut [i32]) -> Option<T>,
) -> Option<T> {
    let (fr, fc) = (te.fs.mi_row0 + te.mi_row, te.fs.mi_col0 + te.mi_col);
    let i = ref_frame.checked_sub(LAST_FRAME)?;
    let plane = te.fs.refs.get(i)?.as_ref()?.planes.first()?;
    let img = te.img;
    let subpel5 = te.rule(Prune::SUBPEL5);
    let s = Search {
        src: Luma {
            px: img.planes[0],
            stride: img.strides[0],
            w: img.width as usize,
            h: img.height as usize,
        },
        at: (te.mi_col * MI_SIZE, te.mi_row * MI_SIZE),
        pos: (fc * MI_SIZE, fr * MI_SIZE),
        size: block_dims(te),
        reference: Luma {
            px: &plane.px,
            stride: plane.stride,
            w: plane.width,
            h: plane.height,
        },
        // With switchable filters the search scores `EIGHTTAP`, every candidate's start.
        filter: match te.fh.interpolation_filter {
            SWITCHABLE => EIGHTTAP,
            f => f,
        },
        bit_depth: te.seq.bit_depth,
        cost: &te.mv_cost,
        pred,
        satd_mult: te.satd_mult,
        speed: te.speed,
        integer: te.fh.force_integer_mv,
        subpel5,
        quarter: false,
        simd: te.simd,
    };
    let (p, tmp) = te.inter_pred.as_mut()?.split_at_mut_checked(PRED_LEN)?;
    f(&s, p, tmp)
}

/// The references of [`SEARCHED`] that the current frame of `te` has, each frame once: a
/// reference whose slot holds the frame of an earlier one is left out (its candidates would
/// repeat that reference's predictions at other rates). Returns them in order and how many.
fn distinct_refs(te: &TileEncoder<'_>) -> ([usize; MAX_REFS], usize) {
    let frame = |r: usize| te.fs.refs.get(r - LAST_FRAME).and_then(Option::as_ref);
    let mut out = [LAST_FRAME; MAX_REFS];
    let mut n = 0;
    for (i, &r) in SEARCHED.iter().enumerate() {
        let Some(f) = frame(r) else {
            continue;
        };
        let mut earlier = SEARCHED.iter().take(i).filter_map(|&q| frame(q));
        if earlier.any(|g| Arc::ptr_eq(f, g)) {
            continue;
        }
        if let Some(o) = out.get_mut(n) {
            *o = r;
            n += 1;
        }
    }
    (out, n)
}

/// What [`new_vectors`] gives for each reference of its `refs`, in order: the `NEWMV` vector,
/// whether the reference is kept, among the `Prune::new_refs` of least integer cost, and whether
/// it is one of the two of `Prune::TWOREFS`: `LAST_FRAME` and the other one that ranks first.
type NewVectors = (
    [Option<[i16; 2]>; MAX_REFS],
    [bool; MAX_REFS],
    [bool; MAX_REFS],
);

/// The `NEWMV` vector of the current block of `te` on each reference of `refs` (stacks
/// `stacks`), docs/inter-encoder.md 4.5: first the integer search of every reference
/// (`motion::search_int`, from [`seeds`], the MV rate to the predictor of `RefMvIdx` 0), then
/// the sub-pixel search ([`motion::search_sub`]) of each, counted in
/// `TileEncoder::subpel_counts`. The references rank by integer cost (SAD plus MV rate; ties to
/// the earlier one in `refs`), a reference where no seed is in range after every one with a
/// result. With `Prune::NEWREFS` (docs/inter-encoder.md step 6b) only the `new_refs` first get
/// the sub-pixel search and a vector; the others get `None`, so no `NEWMV`. A reference is
/// kept when it ranks among the first `new_refs`, whether the rule is on or not
/// (`Prune::COMPREFS` reads it; with `new_refs` 4 or more every reference is kept). With
/// `Prune::BESTSUB` at `Fast` only the first gets the sub-pixel search, with the quarter step,
/// and the others of those get their integer vector. `None` for a reference where no seed is
/// in range (or without its luma or the scratch).
///
/// The integer search runs in two passes: the seeds of every reference
/// ([`motion::search_seed`]), then the rest ([`motion::search_refine`]). With `Prune::REFRANK`
/// and more references than `new_refs`, the reference of [`worst_seed`] skips the second pass
/// and has no result, so it ranks last.
fn new_vectors(te: &mut TileEncoder<'_>, refs: &[usize], stacks: &[MvStack]) -> NewVectors {
    let mut ints: [Option<motion::Scored>; MAX_REFS] = [None; MAX_REFS];
    for ((int, &r), st) in ints.iter_mut().zip(refs).zip(stacks) {
        let (list, n) = seeds(te, st, r);
        let pred = pred_mv(st, NEWMV, 0, 0);
        let from = list.get(..n).unwrap_or_default();
        let t0 = te.part_ns.map(|_| Instant::now());
        *int = with_search(te, r, pred, |s, _, _| motion::search_seed(s, from));
        partition::add_ns(te, if r == LAST_FRAME { 60 } else { 61 }, t0);
    }
    // `Prune::new_refs`, at most 2 at `Fast`.
    let most = if te.speed == Speed::Fast { 2 } else { MAX_REFS };
    let kept_refs = usize::from(te.prune.new_refs).min(most);
    let ranked = (te.rule(Prune::REFRANK) || te.rank_counts.is_some()) && refs.len() > kept_refs;
    let worst = worst_seed(refs, &ints).filter(|_| ranked);
    for (k, ((int, &r), st)) in ints.iter_mut().zip(refs).zip(stacks).enumerate() {
        let Some(seed) = *int else {
            continue;
        };
        if worst == Some(k) && te.rule(Prune::REFRANK) {
            *int = None;
            continue;
        }
        let pred = pred_mv(st, NEWMV, 0, 0);
        let t0 = te.part_ns.map(|_| Instant::now());
        *int = with_search(te, r, pred, |s, _, _| Some(motion::search_refine(s, seed)));
        partition::add_ns(te, if r == LAST_FRAME { 60 } else { 61 }, t0);
    }
    // Without the rule every reference ranks below `keep` (at most 3 others rank before it).
    let keep = if te.rule(Prune::NEWREFS) {
        kept_refs
    } else {
        MAX_REFS
    };
    let mut out = [None; MAX_REFS];
    let mut kept = [false; MAX_REFS];
    let mut two = [false; MAX_REFS];
    let lists = out.iter_mut().zip(&mut kept).zip(&mut two);
    let lists = lists.zip(refs).zip(stacks);
    for (k, ((((new, is_kept), is_two), &r), st)) in lists.enumerate() {
        let int = ints.get(k).copied().flatten();
        // The references that rank before this one: a lower cost, or the same and earlier; a
        // reference without a result ranks after every one with one, and after the earlier
        // ones without.
        // `others`: those of them other than `LAST_FRAME`.
        let (mut before, mut others) = (0, 0);
        for (j, o) in ints.iter().enumerate().take(refs.len()) {
            let first = match (o, int) {
                (Some((_, d)), Some((_, c))) => *d < c || (*d == c && j < k),
                (Some(_), None) => true,
                (None, None) => j < k,
                (None, Some(_)) => false,
            };
            before += usize::from(first);
            others += usize::from(first && refs.get(j) != Some(&LAST_FRAME));
        }
        *is_kept = before < kept_refs;
        *is_two = r == LAST_FRAME || others == 0;
        if let (Some(a), true) = (te.rank_counts, worst == Some(k)) {
            let hit = [true, *is_kept, before == 0];
            for (c, h) in a.iter().zip(hit) {
                c.fetch_add(u64::from(h), Ordering::Relaxed);
            }
        }
        let Some((v, _)) = int else {
            continue;
        };
        if before >= keep {
            continue;
        }
        // `Prune::BESTSUB` at `Fast`: only the reference ranked first gets the sub-pixel search,
        // with the quarter step; the others keep their integer vector for `NEWMV`.
        let best_only = te.speed == Speed::Fast && te.rule(Prune::BESTSUB);
        if best_only && before > 0 {
            *new = narrow_mv(v).ok();
            continue;
        }
        let pred = pred_mv(st, NEWMV, 0, 0);
        let t0 = te.part_ns.map(|_| Instant::now());
        let found = with_search(te, r, pred, |s, p, tmp| {
            let s = Search {
                quarter: best_only,
                ..*s
            };
            motion::search_sub(&s, v, p, tmp)
        });
        partition::add_ns(te, 64, t0);
        let i = r.checked_sub(LAST_FRAME);
        let count = te.subpel_counts.zip(i).and_then(|(a, i)| a.get(i));
        if let (Some(a), Some((_, true))) = (count, found) {
            a.fetch_add(1, Ordering::Relaxed);
        }
        *new = found.map(|(v, _)| v);
    }
    (out, kept, two)
}

/// The reference of `refs` that `Prune::REFRANK` takes out of the second pass of
/// [`new_vectors`]: of those other than `LAST_FRAME`, the one whose best seed (`starts`, from
/// [`motion::search_seed`]) scores highest, ties to the later one. `None` when one of them has
/// no seed in range (it has no result already) or there is none.
fn worst_seed(refs: &[usize], starts: &[Option<motion::Scored>]) -> Option<usize> {
    let mut worst: Option<(usize, u64)> = None;
    for (k, (&r, s)) in refs.iter().zip(starts).enumerate() {
        if r == LAST_FRAME {
            continue;
        }
        let (_, c) = (*s)?;
        if worst.is_none_or(|(_, w)| c >= w) {
            worst = Some((k, c));
        }
    }
    worst.map(|(k, _)| k)
}

/// The early exit of docs/inter-encoder.md 4.6, not at `Slow`: whether a candidate of the
/// current block of `te` whose prediction has the squared error `sse` over the block's planes
/// is coded as `skip` without the residual trial, from the rates of `skip` (`skip_rate`) and of
/// the root `txfm_split` (`split_rate`: 0, or the lesser of 0 and 1 where the transform search
/// runs and may split the block). With `R` the rest of the candidate's rate, the residual costs
/// at least `rd_cost( 0, R + skip_rate[ 0 ] + split_rate )` (no error, no coefficient bits) and
/// skip costs `rd_cost( sse, R + skip_rate[ 1 ] )`; when skip's cost is at most that bound the
/// residual cannot win (ties go to `skip`), so the decision is the one the trial would give.
/// Far below `u64::MAX`, `rd_cost` adds the rates linearly and `R` cancels. A skip mode
/// candidate takes the same test of its error for [`InterDec::ends_search`].
fn skip_settled(te: &TileEncoder<'_>, sse: u64, skip_rate: [u32; 2], split_rate: u32) -> bool {
    let bound = rd_cost(0, skip_rate[0].saturating_add(split_rate), te.lambda);
    te.speed != Speed::Slow && rd_cost(sse, skip_rate[1], te.lambda) <= bound
}

/// One inter candidate of [`search_inter`]: the decision and the rate of its mode info after
/// `is_inter` ([`write_inter_block_mode_info`]); for skip mode, the rate of `skip_mode` 1.
type Cand = (InterDec, u32);

/// The compound pairs [`search_inter`] tries (docs/inter-encoder.md 4.6), in this order: two
/// past references, then (LAST, ALTREF), a past and a later frame, where ALTREF is a distinct
/// reference ([`distinct_refs`]: only in a frame shown after a hidden frame).
const PAIRS: [[usize; 2]; 3] = [
    [LAST_FRAME, LAST2_FRAME],
    [LAST_FRAME, GOLDEN_FRAME],
    [LAST_FRAME, ALTREF_FRAME],
];

/// The most candidates of [`search_inter`]: per distinct reference (at most [`MAX_REFS`]),
/// `GLOBALMV`, `NEARESTMV`, `NEARMV` at 3 `RefMvIdx` and `NEWMV`; per pair of [`PAIRS`],
/// `GLOBAL_GLOBALMV`, `NEAREST_NEARESTMV` and `NEW_NEWMV`; skip mode.
pub(crate) const MAX_CANDS: usize = 6 * MAX_REFS + 3 * PAIRS.len() + 1;

/// The winner of [`search_inter`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct InterBest {
    /// The RD cost of `dec`.
    pub cost: u64,
    pub dec: InterDec,
    /// `Prune::INTRA` or `Prune::MODEL`: `satd_cost` of the SATD of the luma prediction of `dec`
    /// and the rate of `is_inter` 1 and its mode info (of `skip_mode` 1 for skip mode);
    /// `u64::MAX` without `INTRA` or `MODEL`.
    pub score: u64,
    /// `Prune::REUSE`: the slot of `TileEncoder::inter_saved` that holds the prediction of
    /// `dec` (the index of the candidate whose trial made it); none for a candidate whose
    /// filter the filter step of [`search_inter`] changed.
    pub slot: Option<usize>,
    /// The transforms of `dec` (`txfm::search_inter_tx`), `txfm::DCT_TX` where none was
    /// searched or `dec` is `skip`.
    pub tx: InterTx,
}

/// The decision of docs/inter-encoder.md 4.6 for the current block of `te`. The candidates, in
/// this fixed order:
/// - for each reference of [`distinct_refs`] in the order of [`SEARCHED`], `GLOBALMV`,
///   `NEARESTMV`, `NEARMV` at each `RefMvIdx` of [`ref_mv_idxs`], then `NEWMV` with the
///   reference's vector of [`new_vectors`] (none when its search finds none or
///   `Prune::NEWREFS` drops it) at the `RefMvIdx` whose mode info costs least, ties to the
///   lower; at `Fast` with `Prune::TWOREFS` all of these only for `LAST_FRAME` and the other
///   reference of least integer cost, `NEARESTMV` alone for the rest;
/// - in a block that codes `comp_mode` ([`codes_comp_mode`]), for each pair of [`PAIRS`] whose
///   references are both distinct references (ALTREF only after a hidden frame) and both kept
///   by [`new_vectors`] with `Prune::COMPREFS`, on the pair's own stack: `GLOBAL_GLOBALMV`,
///   `NEAREST_NEARESTMV`, then `NEW_NEWMV` with the two references' `NEWMV` vectors when both
///   have one, at the `RefMvIdx` of least mode rate;
/// - skip mode where the block codes `skip_mode` (`TileEncoder::skip_mode_ctx`), not bounded by
///   any rule.
///
/// Each is tried with `skip` (the squared error of the prediction) and with the residual (the
/// largest transform, `DCT_DCT`, `txfm_split` 0), the residual not tried for a candidate whose
/// skip is settled ([`skip_settled`]) nor for skip mode, which has no residual. The rates are
/// those of the writers from the CDFs of the superblock (`skip_mode` 0 where it is coded,
/// `skip`, `is_inter` 1, the mode info with the reference bits, `txfm_split`, the
/// coefficients; skip mode only `skip_mode` 1). Candidates with the same references and vectors
/// share one prediction and one trial, so the compound predictions are the only new ones and
/// no motion search runs for them. Every candidate starts with `EIGHTTAP` (and its
/// `interp_filter` rate in a frame with switchable filters). The least `D + lambda * R` wins,
/// ties to the earlier candidate and to `skip`. Before that, with switchable filters
/// (docs/inter-encoder.md step 10), the candidate of least cost so far, where it codes
/// `interp_filter`, takes the filter of [`screen_filter`] when one trial with it costs less;
/// then, at `Slow` ([`txfm::searches_inter_tx`]), the
/// candidate whose residual costs least (the first of them) gets the transform search of
/// docs/inter-encoder.md step 9 ([`txfm::search_inter_tx`], from its prediction) unless its
/// residual cannot win even with no error and no coefficient bits (`rd_cost` of its rates with
/// the lesser root `txfm_split` rate at least the least skip cost); the searched cost replaces
/// its residual cost when lower ([`InterBest::tx`]). Each trial stores the block's `YModes`,
/// `RefFrames`, `Mvs` and `InterpFilters` and its prediction, and runs its passes as trials,
/// which put the contexts and `BlockDecoded` back; those arrays, `LoopfilterTxSizes`,
/// `InterTxSizes`, `TxTypes` and the samples of the block are left changed. Returns the
/// winner; `None` without `LAST_FRAME` or a candidate the syntax codes. With
/// `DebugHooks::cand_counts` the candidates of each kind are counted.
///
/// The rules of docs/inter-encoder.md steps 5b, 6b and 7 that are on in `te.prune`: `INTRA`
/// scores the winner ([`InterBest::score`]); `MODEL` runs the residual trial only for the 2
/// keys of least score (the least score of a key's candidates that are not skip mode, ties
/// to the earlier key), the others keep their skip cost and no residual cost; `REUSE` keeps
/// the prediction of each trial in a slot ([`InterBest::slot`]) and predicts a list that several
/// trials take once ([`shared_lists`]); `NEWREFS` limits `NEWMV` and
/// the sub-pixel searches ([`new_vectors`]); `COMPREFS` the compound pairs; `TWOREFS`, at
/// `Fast`, the single reference candidates.
///
/// # Errors
/// `AllocLimit` / `OutOfMemory`, `Invalid` from the prediction or the transform block path.
pub(crate) fn search_inter(te: &mut TileEncoder<'_>) -> Result<Option<InterBest>, Error> {
    if te.fs.refs.first().is_none_or(Option::is_none) {
        return Ok(None);
    }
    let (r, c, size) = (te.mi_row, te.mi_col, te.mi_size);
    let (au, al) = (te.avail_u, te.avail_l);
    let n = RefNeighbours::new(te.fs, r, c, au, al);
    let skip_row = &te.cdf.skip_cdf[ctx::skip_ctx(te.fs, r, c, au, al)];
    let skip_rate = [symbol_cost(skip_row, 0), symbol_cost(skip_row, 1)];
    // `skip_mode` where the block codes it: 0 before the `skip` of every other candidate.
    let sm = te.skip_mode_ctx();
    let sm_rate = sm
        .and_then(|k| te.cdf.skip_mode_cdf.get(k))
        .map_or([0; 2], |row| [symbol_cost(row, 0), symbol_cost(row, 1)]);
    let is_inter = symbol_cost(&te.cdf.is_inter_cdf[ctx::is_inter_ctx(&n)], 1);
    let inter_rate = sm_rate[0].saturating_add(is_inter);
    // The rates of `txfm_split` 0 and 1 at the root (the largest transform at the origin):
    // the residual trials code 0; where the transform search runs it may code 1, so the bounds
    // of the skip exit (`skip_settled`) and of the search take the lesser.
    let search_tx = txfm::searches_inter_tx(te.speed);
    let split_cost = if codes_txfm_split(te.fh, size) {
        let max = crate::tables::MAX_TX_SIZE_RECT.get(size).copied();
        let root = (r, c, max.unwrap_or(TX_4X4));
        let k = txfm_split_ctx(te.fs, (r, c, size), root, au, al);
        let row = te.cdf.txfm_split_cdf.get(k);
        row.map_or([0; 2], |row| [symbol_cost(row, 0), symbol_cost(row, 1)])
    } else {
        [0; 2]
    };
    let split_rate = split_cost[0];
    let split_floor = if search_tx {
        split_rate.min(split_cost[1])
    } else {
        split_rate
    };
    let dec = |ref_frame: [i8; 2], mode: usize, ref_mv_idx: usize, mv: [[i16; 2]; 2]| InterDec {
        ref_frame,
        mode: mode as u8,
        ref_mv_idx: ref_mv_idx as u8,
        mv,
        skip: false,
        skip_mode: false,
        settled: false,
        filter: EIGHTTAP,
    };
    let (refs, nr) = distinct_refs(te);
    let refs = refs.get(..nr).unwrap_or_default();
    let mut stacks: [MvStack; MAX_REFS] = Default::default();
    for (s, &rf) in stacks.iter_mut().zip(refs) {
        *s = te.mv_stack([rf as i8, NONE]);
    }
    let (news, kept, two) = new_vectors(te, refs, &stacks);
    let two_only = te.speed == Speed::Fast && te.rule(Prune::TWOREFS);

    // The candidates in order, with the rates of their mode info.
    let none = dec([LAST_FRAME as i8, NONE], GLOBALMV, 0, [[0; 2]; 2]);
    let mut cands = [(none, 0); MAX_CANDS];
    let mut k = 0;
    for (((&rf, st), new), is_two) in refs.iter().zip(&stacks).zip(news).zip(two) {
        let nearest_only = two_only && !is_two;
        let rfs = [rf as i8, NONE];
        let near = ref_mv_idxs(st, NEARMV).map(|i| (NEARMV, i));
        for (mode, idx) in [(GLOBALMV, 0), (NEARESTMV, 0)].into_iter().chain(near) {
            if nearest_only && mode != NEARESTMV {
                continue;
            }
            let Ok(mv) = narrow_mv(pred_mv(st, mode, idx, 0)) else {
                continue;
            };
            let d = dec(rfs, mode, idx, [mv, [0; 2]]);
            if let (Some(rate), Some(slot)) = (mode_rate(te, &n, st, &d), cands.get_mut(k)) {
                *slot = (d, rate);
                k += 1;
            }
        }
        let mut best_new: Option<Cand> = None;
        if let Some(mv) = new
            && !nearest_only
        {
            for idx in ref_mv_idxs(st, NEWMV) {
                let d = dec(rfs, NEWMV, idx, [mv, [0; 2]]);
                if let Some(rate) = mode_rate(te, &n, st, &d)
                    && best_new.is_none_or(|(_, r)| rate < r)
                {
                    best_new = Some((d, rate));
                }
            }
        }
        if let (Some(cand), Some(slot)) = (best_new, cands.get_mut(k)) {
            *slot = cand;
            k += 1;
        }
    }
    // The compound pairs (docs/inter-encoder.md step 7). The stack of the pair that is
    // `SkipModeFrame` is kept for skip mode.
    let fh = te.fh;
    let mut skip_stack: Option<MvStack> = None;
    if codes_comp_mode(fh, size) {
        let comprefs = te.rule(Prune::COMPREFS);
        for pair in PAIRS {
            let [Some(i0), Some(i1)] = pair.map(|p| refs.iter().position(|&q| q == p)) else {
                continue;
            };
            let both = kept.get(i0).is_some_and(|&x| x) && kept.get(i1).is_some_and(|&x| x);
            if comprefs && !both {
                continue;
            }
            let rfs = pair.map(|p| p as i8);
            let st = te.mv_stack(rfs);
            // `Mv` of a mode with no `NEWMV` list: `PredMv` of each list.
            let preds = |m: usize| -> Option<[[i16; 2]; 2]> {
                let v = |i: usize| narrow_mv(pred_mv(&st, get_mode(m, i), 0, i)).ok();
                Some([v(0)?, v(1)?])
            };
            for mode in [GLOBAL_GLOBALMV, NEAREST_NEARESTMV] {
                let Some(mv) = preds(mode) else {
                    continue;
                };
                let d = dec(rfs, mode, 0, mv);
                if let (Some(rate), Some(slot)) = (mode_rate(te, &n, &st, &d), cands.get_mut(k)) {
                    *slot = (d, rate);
                    k += 1;
                }
            }
            if let (Some(&Some(a)), Some(&Some(b))) = (news.get(i0), news.get(i1)) {
                let mut best_new: Option<Cand> = None;
                for idx in ref_mv_idxs(&st, NEW_NEWMV) {
                    let d = dec(rfs, NEW_NEWMV, idx, [a, b]);
                    if let Some(rate) = mode_rate(te, &n, &st, &d)
                        && best_new.is_none_or(|(_, r)| rate < r)
                    {
                        best_new = Some((d, rate));
                    }
                }
                if let (Some(cand), Some(slot)) = (best_new, cands.get_mut(k)) {
                    *slot = cand;
                    k += 1;
                }
            }
            if pair == fh.skip_mode_frame {
                skip_stack = Some(st);
            }
        }
    }
    // Skip mode: `NEAREST_NEARESTMV` on `SkipModeFrame` with `RefMvIdx` 0, `skip`.
    if sm.is_some() {
        let pair = fh.skip_mode_frame;
        let rfs = pair.map(|p| p.min(ALTREF_FRAME) as i8);
        let st = skip_stack.unwrap_or_else(|| te.mv_stack(rfs));
        let v = |i: usize| narrow_mv(pred_mv(&st, NEARESTMV, 0, i)).ok();
        if let (Some(a), Some(b)) = (v(0), v(1))
            && let Some(slot) = cands.get_mut(k)
        {
            let d = InterDec {
                skip: true,
                skip_mode: true,
                ..dec(rfs, NEAREST_NEARESTMV, 0, [a, b])
            };
            *slot = (d, sm_rate[1]);
            k += 1;
        }
    }
    let cands = cands.get_mut(..k).unwrap_or_default();
    if let Some(counts) = te.cand_counts {
        // Single reference, compound (not skip mode), skip mode, blocks.
        let mut add = [0u64, 0, 0, 1];
        for (d, _) in cands.iter() {
            let kind = if d.skip_mode {
                2
            } else {
                usize::from(d.ref_frame[1] > INTRA_FRAME as i8)
            };
            if let Some(a) = add.get_mut(kind) {
                *a += 1;
            }
        }
        for (a, v) in counts.iter().zip(add) {
            a.fetch_add(v, Ordering::Relaxed);
        }
    }
    let grid = mv_grid(te);
    te.share_predictions(shared_lists(cands, grid));

    // The first candidate with the references and vectors of each candidate: the one whose
    // trial it shares.
    let key = |d: &InterDec| (d.ref_frame, d.mv);
    let first: [usize; MAX_CANDS] = std::array::from_fn(|i| {
        let want = cands.get(i).map(|c| key(&c.0));
        cands
            .iter()
            .position(|c| Some(key(&c.0)) == want)
            .unwrap_or(i)
    });
    let (lambda, mult) = (te.lambda, te.satd_mult);

    // (skip, residual) cost of each candidate, whether its skip is settled and its score
    // (`INTRA`), from one trial per references and vectors; `REUSE` keeps each trial's
    // prediction in the slot of its candidate. A trial whose candidates are all skip mode runs
    // no residual.
    let reuse = te.rule(Prune::REUSE);
    // The (skip, residual) cost, whether skip is settled and the score of the candidate `e`
    // whose mode info costs `rate`, from the trial `t` of its prediction.
    let cost_of = |te: &TileEncoder<'_>, e: &InterDec, rate: u32, t: Trial| {
        let (skip_sse, coded, satd, _) = t;
        if e.skip_mode {
            let settled = skip_settled(te, skip_sse, skip_rate, split_floor);
            let skip = rd_cost(skip_sse, rate, lambda);
            return (skip, u64::MAX, settled, satd_cost(satd, rate, mult));
        }
        let base = inter_rate.saturating_add(rate);
        // A settled skip (`skip_settled`) beats the residual, which is not tried.
        let res = coded.map_or(u64::MAX, |(sse, coef_rate)| {
            let res = base
                .saturating_add(skip_rate[0])
                .saturating_add(split_rate)
                .saturating_add(coef_rate);
            rd_cost(sse, res, lambda)
        });
        let skip = rd_cost(skip_sse, base.saturating_add(skip_rate[1]), lambda);
        let settled = skip_settled(te, skip_sse, skip_rate, split_floor);
        (skip, res, settled, satd_cost(satd, base, mult))
    };
    let mut costs = [(u64::MAX, u64::MAX, false, u64::MAX); MAX_CANDS];
    // The luma SATD of each candidate's trial (`u64::MAX` without `INTRA` or `MODEL`).
    let mut satds = [u64::MAX; MAX_CANDS];
    let mut done = [false; MAX_CANDS];
    // `Prune::MODEL`: the keys whose residual trial is left to the ranking below.
    let model = te.rule(Prune::MODEL);
    let mut wants = [false; MAX_CANDS];
    // The keys whose first trial left the chroma out (exact, docs/inter-encoder.md 4.6). Only with
    // `MODEL`, whose first trials code no residual and rank by the luma SATD alone.
    let mut cut = [false; MAX_CANDS];
    // `DebugHooks::trial_counts`: trials run, with a residual coded, settled, candidates that
    // took another's trial.
    let mut tc = [0u64; 4];
    for (i, &(d, _)) in cands.iter().enumerate() {
        if done.get(i).is_none_or(|&f| f) {
            continue;
        }
        let shared = |e: &InterDec| key(e) == key(&d);
        let residual = cands.iter().skip(i).any(|(e, _)| shared(e) && !e.skip_mode);
        let save = reuse.then_some(i);
        let beat = model.then(|| {
            // The rate of skip of each candidate of this trial, as `cost_of` takes it.
            let rates = cands.iter().filter(|(e, _)| shared(e)).map(|&(e, rate)| {
                if e.skip_mode {
                    rate
                } else {
                    inter_rate.saturating_add(rate).saturating_add(skip_rate[1])
                }
            });
            let best = costs.iter().map(|c| c.0).min();
            (rates.min().unwrap_or(0), best.unwrap_or(u64::MAX))
        });
        let residual_now = residual && !model;
        let t = trial(te, &d, skip_rate, split_floor, save, residual_now, beat)?;
        if let Some(x) = cut.get_mut(i) {
            *x = t.3;
        }
        let settled = skip_settled(te, t.0, skip_rate, split_floor);
        tc[0] += 1;
        tc[1] += u64::from(t.1.is_some());
        tc[2] += u64::from(residual && settled);
        if let Some(w) = wants.get_mut(i) {
            *w = model && residual && !settled;
        }
        for (j, &(e, rate)) in cands.iter().enumerate().skip(i) {
            if !shared(&e) {
                continue;
            }
            tc[3] += u64::from(j > i);
            let (Some(f), Some(cost)) = (done.get_mut(j), costs.get_mut(j)) else {
                continue;
            };
            *f = true;
            *cost = cost_of(te, &e, rate, t);
            if let Some(s) = satds.get_mut(j) {
                *s = t.2;
            }
        }
    }
    if model {
        // `Prune::MODEL`: the residual trial of the 2 keys of least score (1 at `Fast`; the
        // least score of the key's candidates that are not skip mode; ties to the earlier key).
        let mut rank = [(u64::MAX, usize::MAX); MAX_CANDS];
        for (j, (&(e, _), c)) in cands.iter().zip(&costs).enumerate() {
            let i = first.get(j).copied().unwrap_or(j);
            if !e.skip_mode
                && wants.get(i) == Some(&true)
                && let Some(r) = rank.get_mut(i)
            {
                *r = (r.0.min(c.3), i);
            }
        }
        rank.sort_unstable();
        let keys = if te.speed == Speed::Fast { 1 } else { 2 };
        for &(_, i) in rank.iter().take(keys).filter(|r| r.1 < MAX_CANDS) {
            let Some(&(d, _)) = cands.get(i) else {
                continue;
            };
            // A trial without the chroma saved nothing: its slot is filled now.
            let save = (reuse && cut.get(i) == Some(&true)).then_some(i);
            let t = trial(te, &d, skip_rate, split_floor, save, true, None)?;
            tc[1] += u64::from(t.1.is_some());
            for (j, &(e, rate)) in cands.iter().enumerate() {
                if first.get(j) == Some(&i)
                    && let Some(cost) = costs.get_mut(j)
                {
                    *cost = cost_of(te, &e, rate, t);
                }
            }
        }
    }
    // docs/inter-encoder.md step 10 (`Prune::FILTERS`, a frame with switchable filters): the
    // interpolation filter of the provisional winner (the least cost, as the choice below takes
    // it), before the transform search so that it searches the final prediction. A filter the
    // screen picks ([`screen_filter`]) is tried; when its cost is lower the candidate takes it,
    // with its rate and costs, and its prediction is in no slot (it is made again).
    let mut refiltered = None;
    let provisional = costs
        .get(..cands.len())
        .unwrap_or_default()
        .iter()
        .map(|c| c.0.min(c.1))
        .enumerate()
        .min_by_key(|&(_, v)| v);
    if let Some((j, _)) = provisional
        && let Some(&(d, rate)) = cands.get(j)
        && codes_interp_filter(te.fh, size, &d)
        && let Some((filter, rates)) = screen_filter(te, &n, &d, satds.get(j).copied())?
    {
        let e = InterDec { filter, ..d };
        // The rate of `d` with this filter's symbol for `EIGHTTAP`'s.
        let symbol = rates.get(usize::from(filter)).copied().unwrap_or(u32::MAX);
        let rate = rate.saturating_sub(rates[0]).saturating_add(symbol);
        let t = trial(te, &e, skip_rate, split_floor, None, true, None)?;
        tc[0] += 1;
        tc[1] += u64::from(t.1.is_some());
        tc[2] += u64::from(t.1.is_none());
        let c = cost_of(te, &e, rate, t);
        if let (Some(old), Some(cand)) = (costs.get_mut(j), cands.get_mut(j))
            && c.0.min(c.1) < old.0.min(old.1)
        {
            *old = c;
            *cand = (e, rate);
            refiltered = Some(j);
        }
    }
    // docs/inter-encoder.md step 9, at the speeds of `txfm::searches_inter_tx`: the transform
    // search, once per block, on the candidate whose residual costs least (the first of them),
    // from its prediction; not when that residual cannot beat the least skip cost even with no
    // error and no coefficient bits.
    let tried = costs.get(..cands.len()).unwrap_or_default();
    let least = tried
        .iter()
        .map(|c| c.1)
        .enumerate()
        .min_by_key(|&(_, res)| res);
    let skip_best = tried.iter().map(|c| c.0).min().unwrap_or(u64::MAX);
    let mut tx_won: Option<(usize, InterTx)> = None;
    if search_tx
        && let Some((j, res)) = least
        && res < u64::MAX
        && let Some(&(d, rate)) = cands.get(j)
    {
        // The rate before `read_block_tx_size( )`: `skip_mode` 0, `is_inter`, the mode info and
        // `skip` 0.
        let rate = inter_rate.saturating_add(rate).saturating_add(skip_rate[0]);
        if rd_cost(0, rate.saturating_add(split_floor), lambda) < skip_best {
            te.set_inter_arrays(&d);
            match first.get(j).filter(|_| reuse && refiltered != Some(j)) {
                Some(&k) => te.pred_slot(k, true),
                None => te.predict_inter_block()?,
            }
            if let Some((cost, t)) = txfm::search_inter_tx(te, rate)?
                && let Some(c) = costs.get_mut(j)
                && cost < c.1
            {
                c.1 = cost;
                tx_won = Some((j, t));
            }
        }
    }
    te.share_predictions(std::iter::empty());
    let mut best: Option<InterBest> = None;
    for (j, (&(d, _), &(skip_cost, res_cost, settled, score))) in
        cands.iter().zip(&costs).enumerate()
    {
        // The trial of the candidate's vectors ran, so its prediction is in that slot (not
        // for a candidate whose filter the step above changed).
        let slot = first
            .get(j)
            .copied()
            .filter(|_| reuse && refiltered != Some(j) && done.get(j) == Some(&true));
        // Skip mode has no residual.
        let tries = if d.skip_mode { 1 } else { 2 };
        for (cost, skip) in [(skip_cost, true), (res_cost, false)]
            .into_iter()
            .take(tries)
        {
            if best.is_none_or(|b| cost < b.cost) {
                let mut e = InterDec { skip, ..d };
                e.settled = skip && settled;
                let won = tx_won.filter(|&(w, _)| w == j && !skip);
                best = Some(InterBest {
                    cost,
                    dec: e,
                    score,
                    slot,
                    tx: won.map_or(DCT_TX, |(_, t)| t),
                });
            }
        }
    }
    if let Some(counts) = te.trial_counts {
        // Trials, coded, settled, shared, blocks, then the histogram of trials per block.
        let bin = match tc[0] {
            0 => None,
            1 => Some(0),
            2 => Some(1),
            3 | 4 => Some(2),
            5..=8 => Some(3),
            9..=16 => Some(4),
            _ => Some(5),
        };
        let add = tc.into_iter().chain([1]);
        for (a, v) in counts.iter().zip(add) {
            a.fetch_add(v, Ordering::Relaxed);
        }
        if let Some(a) = bin.and_then(|b| counts.get(5 + b)) {
            a.fetch_add(1, Ordering::Relaxed);
        }
    }
    // `DebugHooks::rank_counts`: a single reference winner that `Prune::TWOREFS` would drop.
    if let Some(a) = te.rank_counts
        && let Some(b) = best
        && !b.dec.skip_mode
        && b.dec.ref_frame[1] <= INTRA_FRAME as i8
        && usize::from(b.dec.mode) != NEARESTMV
    {
        let i = refs.iter().position(|&q| q as i8 == b.dec.ref_frame[0]);
        if i.and_then(|i| two.get(i)) == Some(&false) {
            a[3].fetch_add(1, Ordering::Relaxed);
        }
    }
    Ok(best)
}

/// The rate of the mode info of `d` after `is_inter` ([`write_inter_block_mode_info`] without
/// writing) for the current block of `te`, whose neighbours are `n` and stack `st`; `None` for
/// a decision the syntax cannot code.
fn mode_rate(
    te: &mut TileEncoder<'_>,
    n: &RefNeighbours,
    st: &MvStack,
    d: &InterDec,
) -> Option<u32> {
    let (fh, size) = (te.fh, te.mi_size);
    let k = filter_ctx(te, n, d.ref_frame);
    let b = (n, st, size);
    write_inter_block_mode_info(&mut te.enc, false, &mut te.cdf, fh, b, d, k).ok()
}

/// A vector component that is a multiple of this is on whole samples in every plane of `te`:
/// a whole chroma sample is 16 eighths of a luma sample in 4:2:0.
fn mv_grid(te: &TileEncoder<'_>) -> u16 {
    let sub = if te.fs.num_planes > 1 {
        te.fs.subsampling_x.max(te.fs.subsampling_y)
    } else {
        0
    };
    8u16 << sub
}

/// The lists (reference and vector) of the compound candidates of `cands` that a candidate of
/// other references or vectors predicts too, with a vector off the whole-sample `grid`
/// ([`mv_grid`]; a whole-sample prediction is a copy), for `TileEncoder::share_predictions`.
fn shared_lists(cands: &[Cand], grid: u16) -> impl Iterator<Item = (i8, [i16; 2])> + '_ {
    let lists = |d: InterDec| [(d.ref_frame[0], d.mv[0]), (d.ref_frame[1], d.mv[1])];
    cands
        .iter()
        .filter(|c| c.0.ref_frame[1] > INTRA_FRAME as i8)
        .flat_map(move |&(d, _)| lists(d).map(|list| (d, list)))
        .filter(move |&(d, list)| {
            list.1
                .iter()
                .any(|v| !v.unsigned_abs().is_multiple_of(grid))
                && cands.iter().any(|&(e, _)| {
                    (e.ref_frame, e.mv) != (d.ref_frame, d.mv) && lists(e).contains(&list)
                })
        })
        .map(|(_, list)| list)
}

/// The context of `interp_filter[ 0 ]` (`crate::ctx::interp_filter_ctx`) of the current block
/// of `te`, whose neighbours are `n`, with the references `ref_frame`.
pub(crate) fn filter_ctx(te: &TileEncoder<'_>, n: &RefNeighbours, ref_frame: [i8; 2]) -> usize {
    ctx::interp_filter_ctx(te.fs, n, te.mi_row, te.mi_col, ref_frame, 0)
}

/// docs/inter-encoder.md step 10: the filter the screen picks for the candidate `d` (coded
/// with `EIGHTTAP`; `satd`, the luma SATD of its trial where `INTRA` or `MODEL` measured it) of the
/// current block of `te`, whose neighbours are `n`: the least `satd_cost` of the luma SATD of
/// the prediction with each filter and the rate of its `interp_filter` symbol, ties to
/// `EIGHTTAP`, then `EIGHTTAP_SMOOTH`. `EIGHTTAP_SHARP` is not tried on a 4x4 block, where
/// `mc::filter_index` gives it the 4-tap filter of `EIGHTTAP`. Vectors on whole samples in every
/// plane predict the same with each filter, so they take the cheapest symbol with no
/// prediction. Returns the filter and the rate of each symbol, `None` for `EIGHTTAP`. Leaves
/// the block's arrays and luma samples changed, as a trial does.
///
/// # Errors
/// As [`search_inter`].
fn screen_filter(
    te: &mut TileEncoder<'_>,
    n: &RefNeighbours,
    d: &InterDec,
    satd: Option<u64>,
) -> Result<Option<(u8, [u32; 3])>, Error> {
    let k = filter_ctx(te, n, d.ref_frame);
    let Some(row) = te.cdf.interp_filter_cdf.get(k) else {
        return Ok(None);
    };
    // The symbol value is the filter.
    let rates = [0, 1, 2].map(|f| symbol_cost(row, f));
    let grid = mv_grid(te);
    let whole =
        d.mv.iter()
            .flatten()
            .all(|v| v.unsigned_abs().is_multiple_of(grid));
    let (w, h) = block_dims(te);
    let mut best = (u64::MAX, EIGHTTAP);
    for f in [EIGHTTAP, EIGHTTAP_SMOOTH, EIGHTTAP_SHARP] {
        if f == EIGHTTAP_SHARP && w.max(h) <= 4 {
            continue;
        }
        let s = match satd.filter(|&s| f == EIGHTTAP && s < u64::MAX) {
            _ if whole => 0,
            Some(s) => s,
            None => {
                te.set_inter_arrays(&InterDec { filter: f, ..*d });
                te.predict_inter(0..1)?;
                te.luma_satd()?
            }
        };
        let rate = rates.get(usize::from(f)).copied().unwrap_or(u32::MAX);
        let cost = satd_cost(s, rate, te.satd_mult);
        if cost < best.0 {
            best = (cost, f);
        }
    }
    if best.1 == EIGHTTAP {
        Ok(None)
    } else {
        Ok(Some((best.1, rates)))
    }
}

/// What [`trial`] gives: the skip squared error, the coded squared error and rate, the SATD, and
/// whether the chroma was left out (the skip squared error is then that of the luma).
type Trial = (u64, Option<(u64, u32)>, u64, bool);

/// One trial of [`search_inter`]: the current block of `te` predicted for `d`, then the
/// squared error of the prediction (`skip`) and, with `residual` and unless skip is settled by
/// the rates `skip_rate` and `split_rate` ([`skip_settled`]), the squared error and the
/// coefficient rate of the residual coded over it (the largest transform, `DCT_DCT`), each
/// plane as a trial pass. Last, the SATD of the luma prediction with `Prune::INTRA` or
/// `Prune::MODEL` (else `u64::MAX`). With `save` the prediction is kept in that slot
/// (`Prune::REUSE`, `TileEncoder::pred_slot`).
///
/// With `cut` (only without `residual`), the least rate of skip among the candidates of this
/// trial and the least skip cost so far: when the luma alone already costs more at that rate and
/// does not settle skip, no candidate of the trial can have the least cost (`rd_cost` never
/// falls as the error grows), so the chroma is neither predicted nor measured and nothing is
/// saved.
///
/// # Errors
/// As [`search_inter`].
fn trial(
    te: &mut TileEncoder<'_>,
    d: &InterDec,
    skip_rate: [u32; 2],
    split_rate: u32,
    save: Option<usize>,
    residual: bool,
    cut: Option<(u32, u64)>,
) -> Result<Trial, Error> {
    te.set_inter_arrays(d);
    te.predict_inter(0..1)?;
    let satd = if te.rule(Prune::INTRA) || te.rule(Prune::MODEL) {
        te.luma_satd()?
    } else {
        u64::MAX
    };
    te.is_inter = true;
    te.tx_size = crate::tables::MAX_TX_SIZE_RECT
        .get(te.mi_size)
        .copied()
        .unwrap_or(TX_4X4);
    te.tx_types = [DCT_DCT as u8; MAX_TX_BLOCKS];
    let planes = if te.has_chroma { 3 } else { 1 };
    te.skip = true;
    let (mut skip_sse, _) = te.plane_pass(0, mode::DC, false, true)?;
    if let Some((rate, best)) = cut
        && rd_cost(skip_sse, rate, te.lambda) > best
        && !skip_settled(te, skip_sse, skip_rate, split_rate)
    {
        te.skip = false;
        return Ok((skip_sse, None, satd, true));
    }
    // The skip pass of the luma changes no sample, so the slot takes the prediction.
    te.predict_inter(1..3)?;
    if let Some(k) = save {
        te.pred_slot(k, false);
    }
    for plane in 1..planes {
        let (s, _) = te.plane_pass(plane, mode::DC, false, true)?;
        skip_sse = skip_sse.saturating_add(s);
    }
    te.skip = false;
    if !residual || skip_settled(te, skip_sse, skip_rate, split_rate) {
        return Ok((skip_sse, None, satd, false));
    }
    let (mut sse, mut rate) = (0u64, 0u32);
    for plane in 0..planes {
        let (s, bits) = te.plane_pass(plane, mode::DC, false, true)?;
        sse = sse.saturating_add(s);
        rate = rate.saturating_add(bits);
    }
    Ok((skip_sse, Some((sse, rate)), satd, false))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::FrameState;
    use crate::header::{Starts, TileInfo};
    use crate::ledger::Ledger;
    use crate::mvpred::{Block, find_mv_stack};
    use crate::seq::SequenceHeader;
    use crate::tables::{MAX_TX_SIZE_RECT, TX_HEIGHT, TX_WIDTH};
    use crate::tile::{TileDecoder, fill_rows};
    use std::sync::Arc;

    /// The precisions of `read_mv_component( )`: (`force_integer_mv`,
    /// `allow_high_precision_mv`).
    const PRECISIONS: [(bool, bool); 3] = [(false, false), (false, true), (true, false)];

    /// A pseudo-random sequence.
    struct Rng(u32);

    impl Rng {
        /// A value below `n`.
        fn below(&mut self, n: usize) -> usize {
            self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (self.0 >> 8) as usize % n
        }
    }

    /// A 64x64 inter frame (16 x 16 mode info units, one tile) at the precision `prec`: its
    /// header, sequence header and frame state.
    fn frame((int, hp): (bool, bool)) -> (FrameHeader, SequenceHeader, FrameState) {
        let h = FrameHeader {
            force_integer_mv: int,
            allow_high_precision_mv: hp,
            frame_width: 64,
            frame_height: 64,
            upscaled_width: 64,
            mi_rows: 16,
            mi_cols: 16,
            tile_info: TileInfo {
                tile_cols: 1,
                tile_rows: 1,
                mi_col_starts: Starts::of(&[0, 16]),
                mi_row_starts: Starts::of(&[0, 16]),
                ..Default::default()
            },
            ..FrameHeader::default()
        };
        let seq = SequenceHeader::parse(&crate::seq::tests::still_sequence_header(), 0).unwrap();
        let ledger = Arc::new(Ledger::default());
        ledger.reset(64 << 20, 0).unwrap();
        let fs = FrameState::new(&h, &seq, &ledger).unwrap();
        (h, seq, fs)
    }

    /// Difference components of every class at the precision `prec`, of both signs: the first,
    /// a middle and the last magnitude of each class (made codable at the precision).
    fn components((int, hp): (bool, bool)) -> Vec<i32> {
        let mut v = Vec::new();
        for class in 0..MV_CLASSES {
            let zs = if class == MV_CLASS_0 {
                [0, 8, 15]
            } else {
                let base = (CLASS0_SIZE << (class + 2)) as i32;
                [base, base + (3 << class) + 5, base + (8 << class) - 1]
            };
            for z in zs {
                let z = if int {
                    z | 7
                } else if hp {
                    z
                } else {
                    z | 1
                };
                v.extend([z + 1, -(z + 1)]);
            }
        }
        v
    }

    /// (`PredMv`, difference) pairs: no difference, then each component of [`components`] as a
    /// row, as a column and with another component, so every joint, class and sign is coded.
    fn cases(prec: (bool, bool)) -> Vec<([i32; 2], [i32; 2])> {
        let comps = components(prec);
        let preds = [[0, 0], [16, -40], [-128, 64]];
        let mut out = vec![([0, 0], [0, 0])];
        for (i, &v) in comps.iter().enumerate() {
            let w = comps[(i * 7 + 3) % comps.len()];
            let pred = preds[i % preds.len()];
            out.extend([(pred, [v, 0]), (pred, [0, v]), (pred, [v, w])]);
        }
        out
    }

    /// `write_mv` then the decoder's `read_mv` on one stream gives each `PredMv + diff` back, or
    /// the decoder's refusal of a vector of 2^14 or more, at each precision. At the limit,
    /// `|Mv| = 2^14 - 2` (2^14 - 8 for integer vectors) reads back and 2^14 is refused.
    #[test]
    fn write_mv_round_trips_through_read_mv() {
        for prec in PRECISIONS {
            let (h, seq, mut fs) = frame(prec);
            let frame_cdf = CdfContext::new_boxed();
            let mut cdf = frame_cdf.init_symbol_cdfs();
            let mut e = SymbolEncoder::new(false);
            let (limit, step) = if prec.0 { (16376, 8) } else { (16382, 2) };
            let mut list = cases(prec);
            list.extend([([0, 0], [limit, -limit]), ([step, 0], [limit, 0])]);
            for &(_, diff) in &list {
                let r = write_mv(&mut e, true, &mut cdf, &h, diff);
                assert!(r.is_ok(), "{prec:?} {diff:?}");
            }
            let data = e.finish().unwrap();
            let mut td = TileDecoder::new(&data, 0, 0, &frame_cdf, &mut fs, &h, &seq).unwrap();
            for &(pred, diff) in &list {
                let want = narrow_mv([pred[0] + diff[0], pred[1] + diff[1]]);
                assert_eq!(td.read_mv(pred), want, "{prec:?} {pred:?} {diff:?}");
            }
            assert!(narrow_mv([limit, -limit]).is_ok());
            assert!(narrow_mv([limit + step, 0]).is_err());
        }
    }

    /// `write_mv` refuses a component above 2^14 or finer than the precision.
    #[test]
    fn write_mv_refuses_what_the_syntax_cannot_code() {
        for prec in PRECISIONS {
            let (h, _, _) = frame(prec);
            let mut cdf = CdfContext::new_boxed().init_symbol_cdfs();
            let mut e = SymbolEncoder::new(false);
            let mut ok = |diff: [i32; 2]| write_mv(&mut e, false, &mut cdf, &h, diff).is_ok();
            assert!(ok([16384, -16384]), "{prec:?}");
            assert!(!ok([16385, 0]), "{prec:?}");
            assert!(!ok([0, -16385]), "{prec:?}");
            assert_eq!(ok([3, 0]), prec.1, "{prec:?}");
            assert_eq!(ok([0, 4]), !prec.0, "{prec:?}");
            assert!(ok([8, -8]), "{prec:?}");
        }
    }

    /// `MvCost::cost` is the cost `write_mv` returns without writing, on adapted CDFs.
    #[test]
    fn mv_cost_is_the_cost_of_write_mv() {
        for prec in PRECISIONS {
            let (h, _, _) = frame(prec);
            let mut cdf = CdfContext::new_boxed().init_symbol_cdfs();
            let mut e = SymbolEncoder::new(false);
            for &(_, diff) in &cases(prec) {
                write_mv(&mut e, true, &mut cdf, &h, diff).unwrap();
            }
            let cost = MvCost::new(&cdf, &h);
            let mut list: Vec<[i32; 2]> = cases(prec).into_iter().map(|(_, d)| d).collect();
            list.extend([[16385, 0], [0, 3], [4, 0], [-16384, 16384]]);
            for diff in list {
                let want = write_mv(&mut e, false, &mut cdf, &h, diff).unwrap_or(u32::MAX);
                assert_eq!(cost.cost(diff), want, "{prec:?} {diff:?}");
            }
        }
    }

    /// The magnitude table of `MvCost` agrees with `write_mv` for every component from below the
    /// table to past its end, both signs, in each joint, at each precision.
    #[test]
    fn mv_cost_table_matches_write_mv_over_a_range() {
        let m = MAG_TAB as i32;
        for prec in PRECISIONS {
            let (h, _, _) = frame(prec);
            let mut cdf = CdfContext::new_boxed().init_symbol_cdfs();
            let mut e = SymbolEncoder::new(false);
            for &(_, diff) in &cases(prec) {
                write_mv(&mut e, true, &mut cdf, &h, diff).unwrap();
            }
            let cost = MvCost::new(&cdf, &h);
            for v in -(m + 40)..=(m + 40) {
                for diff in [[v, 0], [0, v], [v, 24 - v / 3]] {
                    let want = write_mv(&mut e, false, &mut cdf, &h, diff).unwrap_or(u32::MAX);
                    assert_eq!(cost.cost(diff), want, "{prec:?} {diff:?}");
                }
            }
        }
    }

    /// Fills `fs` with 8x8 blocks: each inter, `LAST_FRAME` or another reference, with a vector
    /// of its own, an inter mode and `skip` from `rng`, or intra (`INTRA_FRAME`, `DC_PRED`) at a
    /// fixed pattern of places. At another pattern a `LAST_FRAME` block is a compound block (a
    /// second reference and vector, a compound mode), and at a third an inter block has
    /// `skip_mode`. The `InterpFilters` take each of the three filters at a fourth pattern.
    fn neighbours(fs: &mut FrameState, rng: &mut Rng) {
        // The second references of the compound blocks, in turn.
        let second = [LAST2_FRAME, LAST3_FRAME, GOLDEN_FRAME, ALTREF_FRAME];
        for r in (0..fs.mi_rows).step_by(2) {
            for c in (0..fs.mi_cols).step_by(2) {
                let (r2, c2) = (r / 2, c / 2);
                let inter = (r2 + c2) % 5 != 4;
                let rf = if !inter {
                    INTRA_FRAME
                } else if (r2 * 3 + c2) % 4 != 3 {
                    LAST_FRAME
                } else {
                    LAST_FRAME + rng.below(7)
                };
                let k = (r * 16 + c) as i16;
                let mv = [2 * k - 256, 254 - 2 * k];
                let y = if inter {
                    NEARESTMV + rng.below(4)
                } else {
                    DC_PRED
                };
                let skip = rng.below(2) == 1;
                let (rf1, mv1, y) = if rf == LAST_FRAME && (r2 + 2 * c2).is_multiple_of(3) {
                    let y = NEAREST_NEARESTMV + (r2 + c2) % 8;
                    (second[(r2 + c2) % 4] as i8, [k - 100, 60 - k], y)
                } else {
                    (NONE, [0; 2], y)
                };
                let skip_mode = inter && (r2 * c2) % 3 == 1;
                let cols = fs.mi_cols;
                fill_rows(&mut fs.mi_sizes, cols, r, c, 2, 2, BLOCK_8X8 as u8);
                fill_rows(&mut fs.is_inters, cols, r, c, 2, 2, inter);
                fill_rows(&mut fs.ref_frames0, cols, r, c, 2, 2, rf as i8);
                fill_rows(&mut fs.ref_frames1, cols, r, c, 2, 2, rf1);
                fill_rows(&mut fs.mvs, cols, r, c, 2, 2, [mv, mv1]);
                fill_rows(&mut fs.y_modes, cols, r, c, 2, 2, y as u8);
                fill_rows(&mut fs.skips, cols, r, c, 2, 2, skip);
                fill_rows(&mut fs.skip_modes, cols, r, c, 2, 2, skip_mode);
                let filter = ((r2 * 5 + c2) % 3) as u8;
                fill_rows(&mut fs.interp_filters, cols, r, c, 2, 2, [filter; 2]);
            }
        }
    }

    /// The unidirectional compound pairs the writer codes.
    const UNI_PAIRS: [[usize; 2]; 4] = [
        [LAST_FRAME, LAST2_FRAME],
        [LAST_FRAME, LAST3_FRAME],
        [LAST_FRAME, GOLDEN_FRAME],
        [BWDREF_FRAME, ALTREF_FRAME],
    ];

    /// The `NEWMV` differences tried (list 1 takes `[ d[ 1 ], -d[ 0 ] ]`).
    const DIFFS: [[i32; 2]; 4] = [[0, 0], [6, -10], [-200, 34], [1000, 0]];

    /// The mode info of inter blocks written (`skip_mode`, `skip`, `is_inter` 1 and
    /// `write_inter_block_mode_info`) and read back by the decoder's `inter_frame_mode_info`,
    /// in a frame with `reference_select`, `skip_mode_present` and switchable filters: for
    /// every reference, every unidirectional and bidirectional pair where the block codes
    /// `comp_mode`, every mode and `RefMvIdx`, each filter in turn where the block codes
    /// `interp_filter`, and skip mode where the block codes it, with neighbours deep enough for
    /// every DRL index, compound and skip mode neighbours and neighbours of each filter; and
    /// the decisions the writer refuses.
    #[test]
    fn inter_mode_info_round_trips_through_the_decoder() {
        let (mut h, seq, mut fs) = frame((false, false));
        h.reference_select = true;
        h.skip_mode_present = true;
        h.skip_mode_frame = [LAST_FRAME, LAST2_FRAME];
        h.interpolation_filter = SWITCHABLE;
        neighbours(&mut fs, &mut Rng(7));
        let frame_cdf = CdfContext::new_boxed();
        let mut cdf = frame_cdf.init_symbol_cdfs();
        let mut e = SymbolEncoder::new(false);
        let targets = [
            (8, 8, BLOCK_16X16),
            (4, 6, BLOCK_8X8),
            (10, 2, BLOCK_16X8),
            (0, 4, BLOCK_8X8),
            (6, 0, BLOCK_8X8),
            (12, 5, BLOCK_4X8),
        ];
        let mut blocks = Vec::new();
        // The largest RefMvIdx coded for NEWMV and NEARMV.
        let mut deepest = [0, 0];
        for (r, c, size) in targets {
            let (au, al) = (r > 0, c > 0);
            let n = RefNeighbours::new(&fs, r, c, au, al);
            let inter_ctx = ctx::is_inter_ctx(&n);
            let skip_ctx = ctx::skip_ctx(&fs, r, c, au, al);
            // `skip_mode` is coded for a block of 8x8 or more, as `comp_mode` is.
            let codes_sm = codes_comp_mode(&h, size);
            let sm_ctx = ctx::skip_mode_ctx(&fs, r, c, au, al);
            let stack = |ref_frame: [i8; 2]| {
                let block = Block {
                    fs: &fs,
                    fh: &h,
                    rows: 0..16,
                    cols: 0..16,
                    mi_row: r,
                    mi_col: c,
                    mi_size: size,
                    ref_frame,
                    motion_field: &[],
                };
                find_mv_stack::<true>(&block)
            };
            let singles = (LAST_FRAME..=ALTREF_FRAME).map(|q| [q as i8, NONE]);
            let pairs = UNI_PAIRS.map(|p| p.map(|q| q as i8));
            let bidir = (LAST_FRAME..=GOLDEN_FRAME)
                .flat_map(|a| (BWDREF_FRAME..=ALTREF_FRAME).map(move |b| [a as i8, b as i8]));
            for rfs in singles.chain(pairs).chain(bidir) {
                let st = stack(rfs);
                let compound = rfs[1] > INTRA_FRAME as i8;
                let modes = if compound {
                    NEAREST_NEARESTMV..=NEW_NEWMV
                } else {
                    NEARESTMV..=NEWMV
                };
                let lists = 1 + usize::from(compound);
                for mode in modes {
                    let news = (0..lists).any(|i| get_mode(mode, i) == NEWMV);
                    let diffs: &[[i32; 2]] = if news { &DIFFS } else { &DIFFS[..1] };
                    for idx in ref_mv_idxs(&st, mode) {
                        for &diff in diffs {
                            let ds = [diff, [diff[1], -diff[0]]];
                            let list = |i: usize| {
                                let m = get_mode(mode, i);
                                let p = pred_mv(&st, m, idx, i);
                                let d = if m == NEWMV { ds[i] } else { [0; 2] };
                                narrow_mv([p[0] + d[0], p[1] + d[1]]).ok()
                            };
                            let second = if compound { list(1) } else { Some([0; 2]) };
                            let (Some(mv0), Some(mv1)) = (list(0), second) else {
                                continue;
                            };
                            let mut d = InterDec {
                                ref_frame: rfs,
                                mode: mode as u8,
                                ref_mv_idx: idx as u8,
                                mv: [mv0, mv1],
                                skip: blocks.len().is_multiple_of(3),
                                skip_mode: false,
                                settled: false,
                                filter: EIGHTTAP,
                            };
                            if codes_interp_filter(&h, size, &d) {
                                d.filter = (blocks.len() % 3) as u8;
                            }
                            let b = (&n, &st, size);
                            let k = ctx::interp_filter_ctx(&fs, &n, r, c, rfs, 0);
                            let cost =
                                write_inter_block_mode_info(&mut e, false, &mut cdf, &h, b, &d, k);
                            // A block below 8x8 codes no `comp_mode`, so no pair.
                            assert_eq!(cost.is_ok(), codes_sm || !compound, "{d:?}");
                            if cost.is_err() {
                                continue;
                            }
                            if codes_sm {
                                put(&mut e, true, 0, &mut cdf.skip_mode_cdf[sm_ctx]);
                            }
                            let skip = usize::from(d.skip);
                            put(&mut e, true, skip, &mut cdf.skip_cdf[skip_ctx]);
                            put(&mut e, true, 1, &mut cdf.is_inter_cdf[inter_ctx]);
                            write_inter_block_mode_info(&mut e, true, &mut cdf, &h, b, &d, k)
                                .unwrap();
                            blocks.push((r, c, size, d));
                            if mode == NEWMV {
                                deepest[0] = deepest[0].max(idx);
                            } else if mode == NEARMV {
                                deepest[1] = deepest[1].max(idx);
                            }
                        }
                    }
                }
            }
            let pair = [LAST_FRAME as i8, LAST2_FRAME as i8];
            let st2 = stack(pair);
            let p2 = |i| narrow_mv(pred_mv(&st2, NEARESTMV, 0, i)).unwrap();
            // Skip mode: only `skip_mode` 1 is coded.
            let skip_mode = InterDec {
                ref_frame: pair,
                mode: NEAREST_NEARESTMV as u8,
                ref_mv_idx: 0,
                mv: [p2(0), p2(1)],
                skip: true,
                skip_mode: true,
                settled: false,
                filter: EIGHTTAP,
            };
            if codes_sm {
                put(&mut e, true, 1, &mut cdf.skip_mode_cdf[sm_ctx]);
                blocks.push((r, c, size, skip_mode));
            }
            if (r, c) != (8, 8) {
                continue;
            }
            // `PredMv[ 1 ]` is read from the second list of the stack.
            assert_eq!(pred_mv(&st2, GLOBALMV, 0, 1), st2.global_mvs[1]);
            assert_eq!(pred_mv(&st2, NEARESTMV, 0, 1), st2.mv[0][1]);
            assert_eq!(pred_mv(&st2, NEARMV, 1, 1), st2.mv[1][1]);
            // Refusals, nothing written.
            let st = stack([LAST_FRAME as i8, NONE]);
            let pred = narrow_mv(pred_mv(&st, NEARESTMV, 0, 0)).unwrap();
            let good = InterDec {
                ref_frame: [LAST_FRAME as i8, NONE],
                mode: NEARESTMV as u8,
                ref_mv_idx: 0,
                mv: [pred, [0; 2]],
                skip: false,
                skip_mode: false,
                settled: false,
                filter: EIGHTTAP,
            };
            let new = InterDec {
                mode: NEWMV as u8,
                ..good
            };
            let good2 = InterDec {
                skip: false,
                skip_mode: false,
                ..skip_mode
            };
            let global = InterDec {
                mode: GLOBALMV as u8,
                mv: [narrow_mv(st.global_mvs[0]).unwrap(), [0; 2]],
                ..good
            };
            let mut ok = |d: InterDec| {
                let s = if d.ref_frame[1] > 0 { &st2 } else { &st };
                let b = (&n, s, size);
                let k = ctx::interp_filter_ctx(&fs, &n, r, c, d.ref_frame, 0);
                write_inter_block_mode_info(&mut e, false, &mut cdf, &h, b, &d, k).is_ok()
            };
            assert!(ok(good));
            assert!(ok(new));
            assert!(ok(good2));
            assert!(ok(global));
            // `interp_filter`: any of the three where it is coded, only `EIGHTTAP` where not
            // (`GLOBALMV` on a 16x16 block with identity global motion).
            assert!(ok(InterDec {
                filter: EIGHTTAP_SHARP,
                ..good
            }));
            assert!(!ok(InterDec { filter: 3, ..good }));
            assert!(!ok(InterDec {
                filter: EIGHTTAP_SMOOTH,
                ..global
            }));
            assert!(!ok(InterDec {
                mv: [[pred[0] + 2, pred[1]], [0; 2]],
                ..good
            }));
            assert!(!ok(InterDec { mode: 13, ..good }));
            assert!(!ok(InterDec {
                ref_frame: [INTRA_FRAME as i8, NONE],
                ..good
            }));
            assert!(!ok(InterDec {
                ref_frame: [8, NONE],
                ..good
            }));
            assert!(!ok(InterDec {
                mode: NEARMV as u8,
                ..good
            }));
            assert!(!ok(InterDec {
                ref_mv_idx: 3,
                ..new
            }));
            assert!(!ok(InterDec {
                mv: [[16384, 0], [0; 2]],
                ..new
            }));
            assert!(!ok(InterDec {
                mv: [[pred[0] + 1, pred[1]], [0; 2]],
                ..new
            }));
            // A second vector with one reference, a compound mode with one reference, a single
            // mode with two, a pair that is not coded (two past references that are not
            // (LAST, x), a backward reference first), a pair vector other than `PredMv[ 1 ]`,
            // and skip mode.
            let second_mv = InterDec {
                mv: [pred, [2, 0]],
                ..good
            };
            let one_ref = InterDec {
                mode: NEW_NEWMV as u8,
                ..good
            };
            let two_refs = InterDec {
                mode: NEWMV as u8,
                ..good2
            };
            let past_pair = InterDec {
                ref_frame: [LAST2_FRAME as i8, LAST3_FRAME as i8],
                ..good2
            };
            let reversed = InterDec {
                ref_frame: [ALTREF_FRAME as i8, LAST_FRAME as i8],
                ..good2
            };
            let off = InterDec {
                mv: [p2(0), [p2(1)[0] + 2, p2(1)[1]]],
                ..good2
            };
            for d in [
                second_mv, one_ref, two_refs, past_pair, reversed, off, skip_mode,
            ] {
                assert!(!ok(d), "{d:?}");
            }
        }
        assert_eq!(deepest, [2, 3]);
        assert!(blocks.iter().any(|b| b.3.skip_mode));
        assert!(blocks.iter().any(|b| b.3.mode == NEW_NEWMV as u8));
        assert!(blocks.iter().any(|b| {
            b.3.ref_frame[0] <= GOLDEN_FRAME as i8 && b.3.ref_frame[1] >= BWDREF_FRAME as i8
        }));
        let data = e.finish().unwrap();
        let mut td = TileDecoder::new(&data, 0, 0, &frame_cdf, &mut fs, &h, &seq).unwrap();
        let mut filters = [0; 3];
        for &(r, c, size, d) in &blocks {
            (td.mi_row, td.mi_col, td.mi_size) = (r, c, size);
            (td.avail_u, td.avail_l) = (r > 0, c > 0);
            td.inter_frame_mode_info().unwrap();
            let mode = usize::from(d.mode);
            let got = (td.skip_mode, td.skip, td.ref_frame, td.y_mode, td.mv);
            let want = (d.skip_mode, d.skip, d.ref_frame, mode, d.mv);
            assert_eq!(got, want, "{r} {c} {size} {d:?}");
            assert_eq!(td.interp_filter, [d.filter; 2], "{r} {c} {size} {d:?}");
            assert!(td.is_inter, "{r} {c} {size} {d:?}");
            filters[usize::from(d.filter)] += 1;
        }
        // Each filter coded (`SWITCHABLE`).
        assert!(filters.iter().all(|&n| n > 0), "{filters:?}");
    }

    /// `InterDec` stays 16 bytes with the filter, so the block records do not grow.
    #[test]
    fn inter_dec_is_16_bytes() {
        assert_eq!(size_of::<InterDec>(), 16);
    }

    /// `txfm_split_ctx` is the decoder's, on random neighbours and random `InterTxSizes` inside
    /// the block, for every block size, places in and at the edges of the frame, each
    /// availability, and every node of each `txfm_split` depth inside the frame.
    #[test]
    fn txfm_split_ctx_is_the_decoders() {
        let (h, seq, mut fs) = frame((false, false));
        let mut rng = Rng(11);
        let units = fs
            .mi_sizes
            .iter_mut()
            .zip(&mut fs.skips)
            .zip(&mut fs.is_inters)
            .zip(&mut fs.inter_tx_sizes);
        for (((size, skip), inter), tx) in units {
            *size = rng.below(BLOCK_SIZES) as u8;
            *skip = rng.below(2) == 1;
            *inter = rng.below(2) == 1;
            *tx = rng.below(TX_SIZES_ALL) as u8;
        }
        let frame_cdf = CdfContext::new_boxed();
        let data = [0u8; 8];
        let mut td = TileDecoder::new(&data, 0, 0, &frame_cdf, &mut fs, &h, &seq).unwrap();
        for size in 0..BLOCK_SIZES {
            for (r, c) in [(0, 0), (0, 5), (3, 0), (4, 4), (7, 9), (15, 15)] {
                for (au, al) in [(false, false), (false, true), (true, false), (true, true)] {
                    if (au && r == 0) || (al && c == 0) {
                        continue;
                    }
                    (td.mi_row, td.mi_col, td.mi_size) = (r, c, size);
                    (td.avail_u, td.avail_l) = (au, al);
                    for (row, col, tx) in var_tx_nodes(r, c, size) {
                        let want = td.txfm_split_ctx(row, col, tx);
                        let got = txfm_split_ctx(td.fs, (r, c, size), (row, col, tx), au, al);
                        assert_eq!(got, want, "{size} {r} {c} {au} {al} {row} {col} {tx}");
                    }
                }
            }
        }
    }

    /// The nodes (`row`, `col`, `txSz`) of each depth of `read_var_tx_size( )` in the block
    /// (`r`, `c`, `size`), inside the 16 x 16 test frame.
    fn var_tx_nodes(r: usize, c: usize, size: usize) -> Vec<(usize, usize, usize)> {
        let max = MAX_TX_SIZE_RECT[size];
        let mut out = Vec::new();
        for depth in 0..=MAX_VARTX_DEPTH {
            let tx = txfm::tx_size_at(size, depth);
            let (h4, w4) = (TX_HEIGHT[tx] >> 2, TX_WIDTH[tx] >> 2);
            for i in (0..TX_HEIGHT[max] >> 2).step_by(h4) {
                for j in (0..TX_WIDTH[max] >> 2).step_by(w4) {
                    if r + i < 16 && c + j < 16 {
                        out.push((r + i, c + j, tx));
                    }
                }
            }
        }
        out
    }
}
