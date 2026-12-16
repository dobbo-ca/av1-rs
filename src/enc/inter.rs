//! The mode info of an inter block written: the inverse of `inter_block_mode_info( )` (spec
//! 5.11.23) of `crate::inter` for one reference, with `read_ref_frames( )` (5.11.25), the DRL
//! index, `assign_mv( 0 )` (5.11.26) and `read_mv( )` / `read_mv_component( )` (5.11.31,
//! 5.11.32) of `crate::intrabc`. The contexts are the decoder's: `crate::ctx` over
//! [`RefNeighbours`] and the [`MvStack`] of `find_mv_stack( )` (`crate::mvpred`).
//!
//! Each writer returns the cost of its symbols in 1/512 bit from the CDFs as they are, and
//! codes them only with `write`, so a call without `write` is the mode cost of the RD search.
//!
//! The inter decision of a block ([`search_inter`], docs/inter-encoder.md 4.6, one reference
//! per candidate): `GLOBALMV`, `NEARESTMV`, `NEARMV` and `NEWMV` on each of `LAST_FRAME`,
//! `LAST2_FRAME`, `LAST3_FRAME` and `GOLDEN_FRAME` ([`SEARCHED`]), each with and without
//! residual, the `NEWMV` vectors from the motion search of `crate::enc::motion`
//! ([`new_vectors`], fewer with `Prune::NEWREFS`), and the skip exit of 4.6 ([`skip_settled`]).
//! The CDFs are frozen while a superblock is searched, so the writers without `write` and
//! [`MvCost`] are its mode and vector cost tables.

use super::Speed;
use super::api::Prune;
use super::cost::symbol_cost;
use super::mode;
use super::motion::{self, Luma, Search};
use super::rdo::{rd_cost, satd_cost};
use super::symbol::SymbolEncoder;
use super::tile::{TileEncoder, put};
use super::txfm::MAX_TX_BLOCKS;
use crate::cdf::CdfContext;
use crate::consts::*;
use crate::ctx::{self, RefNeighbours};
use crate::error::Error;
use crate::header::{FrameHeader, get_relative_dist};
use crate::mc::PRED_LEN;
use crate::mvpred::{MvStack, narrow_mv};
use std::ops::RangeInclusive;
use std::sync::Arc;
use std::sync::atomic::Ordering;

/// The inter decision of one block with one reference (`RefFrame[ 1 ]` is `NONE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct InterDec {
    /// `RefFrame[ 0 ]`, `LAST_FRAME` to `ALTREF_FRAME`.
    pub ref_frame: i8,
    /// `YMode`: `NEARESTMV`, `NEARMV`, `GLOBALMV` or `NEWMV`.
    pub mode: u8,
    /// `RefMvIdx`, one of [`ref_mv_idxs`].
    pub ref_mv_idx: u8,
    /// `Mv[ 0 ]`, `[ row, col ]` in 1/8 sample units.
    pub mv: [i16; 2],
    /// `skip`: no residual.
    pub skip: bool,
    /// The encoder's, not coded: `skip` taken by the exit of docs/inter-encoder.md 4.6
    /// ([`skip_settled`], not at `Slow`), the prediction's error worth less than the rate any
    /// residual adds.
    pub settled: bool,
}

impl InterDec {
    /// Whether a block that chose `self` ends its search by the exits of docs/inter-encoder.md
    /// 4.6 (not at `Slow`): a `settled` skip with `GLOBALMV` or `NEARESTMV`, which tries no
    /// intra mode and, as `PARTITION_NONE`, no smaller partition. Its squared error over the
    /// whole block is at most `lambda` times a few bits ([`skip_settled`]), so no alternative
    /// can be visibly better.
    pub(crate) fn ends_search(&self) -> bool {
        self.settled && matches!(usize::from(self.mode), GLOBALMV | NEARESTMV)
    }
}

/// `PredMv[ 0 ]` of `assign_mv( 0 )` (spec 5.11.26, `src/inter.rs`) for a block with one
/// reference, `YMode` equal to `mode` and `RefMvIdx` equal to `ref_mv_idx`, from the stack `st`.
/// Every mode but `NEWMV` has this as its `Mv[ 0 ]` (after `narrow_mv`).
pub(crate) fn pred_mv(st: &MvStack, mode: usize, ref_mv_idx: usize) -> [i32; 2] {
    if mode == GLOBALMV {
        st.global_mvs[0]
    } else if mode == NEARESTMV || (mode == NEWMV && st.num <= 1) {
        st.mv[0][0]
    } else {
        st.mv.get(ref_mv_idx).map_or([0; 2], |m| m[0])
    }
}

/// The `RefMvIdx` values the `drl_mode` symbols of spec 5.11.23 code for a block with `YMode`
/// equal to `mode` and the stack `st`: up to 2 above 0 for `NEWMV`, up to 2 above 1 for `NEARMV`,
/// each only while `NumMvFound` has an entry past it; 0 for the other modes.
pub(crate) fn ref_mv_idxs(st: &MvStack, mode: usize) -> RangeInclusive<usize> {
    match mode {
        NEWMV => 0..=st.num.saturating_sub(1).min(2),
        NEARMV => 1..=st.num.max(2).saturating_sub(1).min(3),
        _ => 0..=0,
    }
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

/// The symbols of spec 5.11.23 `inter_block_mode_info( )` after `is_inter` for the decision
/// `d`, in a frame with `reference_select`, segmentation, `skip_mode`, interintra, switchable
/// motion modes and switchable filters off: the single reference bits of `read_ref_frames( )`
/// (any of `LAST_FRAME` to `ALTREF_FRAME`), `new_mv`, `zero_mv` and `ref_mv`, the `drl_mode`
/// symbols, and for `NEWMV` [`write_mv`] of `d.mv - PredMv[ 0 ]`. `n` are the block's
/// neighbours and `st` the stack of `find_mv_stack::<true>` for `RefFrame` `[ d.ref_frame,
/// NONE ]`. Returns the cost; codes the symbols when `write`.
///
/// # Errors
/// `Invalid`, before anything is coded, for a reference or mode out of range, a `RefMvIdx`
/// outside [`ref_mv_idxs`], a vector the decoder refuses (`narrow_mv`), a vector other than
/// `PredMv[ 0 ]` for a mode other than `NEWMV`, or a difference [`write_mv`] refuses.
pub(crate) fn write_inter_block_mode_info(
    enc: &mut SymbolEncoder,
    write: bool,
    cdf: &mut CdfContext,
    fh: &FrameHeader,
    n: &RefNeighbours,
    st: &MvStack,
    d: &InterDec,
) -> Result<u32, Error> {
    let bad = Error::Invalid("inter decision the syntax cannot code");
    let r = usize::try_from(d.ref_frame).map_err(|_| bad)?;
    let (mode, ref_mv_idx) = (usize::from(d.mode), usize::from(d.ref_mv_idx));
    if !(LAST_FRAME..=ALTREF_FRAME).contains(&r)
        || !(NEARESTMV..=NEWMV).contains(&mode)
        || !ref_mv_idxs(st, mode).contains(&ref_mv_idx)
    {
        return Err(bad);
    }
    let pred = pred_mv(st, mode, ref_mv_idx);
    let mv = narrow_mv(d.mv.map(i32::from))?.map(i32::from);
    let diff = if mode == NEWMV {
        let diff = [0, 1].map(|i| mv[i].saturating_sub(pred[i]));
        mv_comps(fh, diff)?;
        Some(diff)
    } else if narrow_mv(pred)? == d.mv {
        None
    } else {
        return Err(bad);
    };

    // read_single_ref( ).
    let mut bit = |k: usize, c: usize, b: bool| {
        put(enc, write, usize::from(b), &mut cdf.single_ref_cdf[c][k])
    };
    let mut rate = bit(0, ctx::single_ref_p1_ctx(n), r >= BWDREF_FRAME);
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

    // drl_mode: 1 moves on to the next index while the stack has an entry past it.
    if mode == NEWMV || mode == NEARMV {
        let first = usize::from(mode == NEARMV);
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

    if let Some(diff) = diff {
        rate += write_mv(enc, write, cdf, fh, diff)?;
    }
    Ok(rate)
}

/// The cost of each motion vector symbol (`MvCtx` 0) from the CDFs as they are, for the motion
/// search: [`MvCost::cost`] is the cost [`write_mv`] returns.
pub(crate) struct MvCost {
    joint: [u32; MV_JOINTS],
    comp: [CompCost; 2],
    force_integer_mv: bool,
    high_precision: bool,
}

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
        MvCost {
            joint: costs(&cdf.mv_joint_cdf[0]),
            comp: [comp(0), comp(1)],
            force_integer_mv: fh.force_integer_mv,
            high_precision: fh.allow_high_precision_mv,
        }
    }

    /// The cost of [`write_mv`] for `diff`; `u32::MAX` for a difference it refuses.
    pub(crate) fn cost(&self, diff: [i32; 2]) -> u32 {
        let comp = |v| mv_comp(self.force_integer_mv, self.high_precision, v);
        let (Ok(row), Ok(col)) = (comp(diff[0]), comp(diff[1])) else {
            return u32::MAX;
        };
        let joint = (usize::from(row.is_some()) << 1) | usize::from(col.is_some());
        let mut rate = self.joint[joint];
        for (c, m) in self.comp.iter().zip([row, col]) {
            let Some(m) = m else {
                continue;
            };
            rate += c.sign[m.sign] + c.class[m.class];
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
        }
        rate
    }
}

/// The `ctx` of `txfm_split` (spec 9.3) at depth 0 of the block (`r`, `c`, `size`) of `fs`, for
/// its largest transform `Max_Tx_Size_Rect[ size ]` at the block's origin, as
/// `TileDecoder::txfm_split_ctx` derives it (`get_above_tx_width( )`, `get_left_tx_height( )`).
pub(crate) fn txfm_split_ctx(
    fs: &crate::frame::FrameState,
    (r, c, size): (usize, usize, usize),
    avail_u: bool,
    avail_l: bool,
) -> usize {
    use crate::tables::{
        BLOCK_HEIGHT, BLOCK_WIDTH, MAX_TX_SIZE_RECT, TX_HEIGHT, TX_SIZE_SQR_UP, TX_WIDTH,
    };
    let tab = |t: &[usize], i: usize| t.get(i).copied().unwrap_or(0);
    let flag = |v: &[bool], i: usize| v.get(i).copied().unwrap_or(false);
    let byte = |v: &[u8], i: usize| usize::from(v.get(i).copied().unwrap_or(0));
    // The above (left) block's width (height) when it is a skip inter block, else the width
    // (height) of its transform at the column (row).
    let side = |i: usize, block: &[usize], tx: &[usize]| {
        if flag(&fs.skips, i) && flag(&fs.is_inters, i) {
            tab(block, byte(&fs.mi_sizes, i))
        } else {
            tab(tx, byte(&fs.inter_tx_sizes, i))
        }
    };
    let tx_sz = tab(&MAX_TX_SIZE_RECT, size);
    let above_w = match r.checked_sub(1) {
        Some(above) if avail_u => side(above * fs.mi_cols + c, &BLOCK_WIDTH, &TX_WIDTH),
        _ => 64,
    };
    let left_h = match c.checked_sub(1) {
        Some(left) if avail_l => side(r * fs.mi_cols + left, &BLOCK_HEIGHT, &TX_HEIGHT),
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

/// The references the inter search tries, in this order (docs/inter-encoder.md 4.1: the three
/// aliases of GOLDEN are never chosen).
const SEARCHED: [usize; 4] = [LAST_FRAME, LAST2_FRAME, LAST3_FRAME, GOLDEN_FRAME];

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
        filter: te.fh.interpolation_filter,
        bit_depth: te.seq.bit_depth,
        cost: &te.mv_cost,
        pred,
        lambda: te.lambda,
        speed: te.speed,
        integer: te.fh.force_integer_mv,
        simd: te.simd,
    };
    let (p, tmp) = te.inter_pred.as_mut()?.split_at_mut_checked(PRED_LEN)?;
    f(&s, p, tmp)
}

/// The references of [`SEARCHED`] that the current frame of `te` has, each frame once: a
/// reference whose slot holds the frame of an earlier one is left out (its candidates would
/// repeat that reference's predictions at other rates). Returns them in order and how many.
fn distinct_refs(te: &TileEncoder<'_>) -> ([usize; SEARCHED.len()], usize) {
    let frame = |r: usize| te.fs.refs.get(r - LAST_FRAME).and_then(Option::as_ref);
    let mut out = [LAST_FRAME; SEARCHED.len()];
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

/// The `NEWMV` vector of the current block of `te` on each reference of `refs` (stacks
/// `stacks`), docs/inter-encoder.md 4.5: first the integer search of every reference
/// ([`motion::search_int`], from [`seeds`], the MV rate to the predictor of `RefMvIdx` 0), then
/// the sub-pixel search ([`motion::search_sub`]) of each, counted in
/// `TileEncoder::subpel_counts`. With `Prune::NEWREFS` (docs/inter-encoder.md step 6b) only the
/// `new_refs` references of least integer cost (SAD plus MV rate; ties to the earlier one in
/// `refs`) get the sub-pixel search and a vector; the others get `None`, so no `NEWMV`. `None`
/// for a reference where no seed is in range (or without its luma or the scratch).
fn new_vectors(
    te: &mut TileEncoder<'_>,
    refs: &[usize],
    stacks: &[MvStack],
) -> [Option<[i16; 2]>; SEARCHED.len()] {
    let mut ints: [Option<([i32; 2], u64)>; SEARCHED.len()] = [None; SEARCHED.len()];
    for ((int, &r), st) in ints.iter_mut().zip(refs).zip(stacks) {
        let (list, n) = seeds(te, st, r);
        let pred = pred_mv(st, NEWMV, 0);
        let from = list.get(..n).unwrap_or_default();
        *int = with_search(te, r, pred, |s, _, _| motion::search_int(s, from));
    }
    // Without the rule every reference ranks below `keep` (at most 3 others rank before it).
    let keep = if te.rule(Prune::NEWREFS) {
        usize::from(te.prune.new_refs)
    } else {
        SEARCHED.len()
    };
    let mut out = [None; SEARCHED.len()];
    for (k, ((new, &r), st)) in out.iter_mut().zip(refs).zip(stacks).enumerate() {
        let Some((v, c)) = ints.get(k).copied().flatten() else {
            continue;
        };
        // The references that rank before this one: a lower cost, or the same and earlier.
        let mut before = 0;
        for (j, o) in ints.iter().enumerate() {
            if o.is_some_and(|(_, d)| d < c || (d == c && j < k)) {
                before += 1;
            }
        }
        if before >= keep {
            continue;
        }
        let pred = pred_mv(st, NEWMV, 0);
        let found = with_search(te, r, pred, |s, p, tmp| motion::search_sub(s, v, p, tmp));
        let i = r.checked_sub(LAST_FRAME);
        let count = te.subpel_counts.zip(i).and_then(|(a, i)| a.get(i));
        if let (Some(a), Some((_, true))) = (count, found) {
            a.fetch_add(1, Ordering::Relaxed);
        }
        *new = found.map(|(v, _)| v);
    }
    out
}

/// The early exit of docs/inter-encoder.md 4.6, not at `Slow`: whether a candidate of the
/// current block of `te` whose prediction has the squared error `sse` over the block's planes
/// is coded as `skip` without the residual trial, from the rates of `skip` (`skip_rate`) and of
/// `txfm_split` 0 (`split_rate`). With `R` the rest of the candidate's rate, the residual costs
/// at least `rd_cost( 0, R + skip_rate[ 0 ] + split_rate )` (no error, no coefficient bits) and
/// skip costs `rd_cost( sse, R + skip_rate[ 1 ] )`; when skip's cost is at most that bound the
/// residual cannot win (ties go to `skip`), so the decision is the one the trial would give.
/// Far below `u64::MAX`, `rd_cost` adds the rates linearly and `R` cancels.
fn skip_settled(te: &TileEncoder<'_>, sse: u64, skip_rate: [u32; 2], split_rate: u32) -> bool {
    let bound = rd_cost(0, skip_rate[0].saturating_add(split_rate), te.lambda);
    te.speed != Speed::Slow && rd_cost(sse, skip_rate[1], te.lambda) <= bound
}

/// One inter candidate of [`search_inter`]: the decision and the rate of its mode info after
/// `is_inter` ([`write_inter_block_mode_info`]).
type Cand = (InterDec, u32);

/// The most candidates of [`search_inter`]: per reference of [`SEARCHED`], `GLOBALMV`,
/// `NEARESTMV`, `NEARMV` at 3 `RefMvIdx` and `NEWMV`.
pub(crate) const MAX_CANDS: usize = 6 * SEARCHED.len();

/// The winner of [`search_inter`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct InterBest {
    /// The RD cost of `dec`.
    pub cost: u64,
    pub dec: InterDec,
    /// `Prune::INTRA`: `satd_cost` of the SATD of the luma prediction of `dec` and the rate of
    /// `is_inter` 1 and its mode info; `u64::MAX` without the rule.
    pub score: u64,
    /// `Prune::REUSE`: the slot of `TileEncoder::inter_saved` that holds the prediction of
    /// `dec` (the index of the candidate whose trial made it).
    pub slot: Option<usize>,
}

/// The decision of docs/inter-encoder.md 4.6 for the current block of `te`, one reference per
/// candidate: for each reference of [`distinct_refs`] in the order of [`SEARCHED`], the
/// candidates in the fixed order `GLOBALMV`, `NEARESTMV`, `NEARMV` at each `RefMvIdx` of
/// [`ref_mv_idxs`], then `NEWMV` with the reference's vector of [`new_vectors`] (none when its
/// search finds none or `Prune::NEWREFS` drops it) at the `RefMvIdx` whose mode info costs
/// least, ties to the lower; each with `skip` (the squared error of the prediction) and with
/// the residual (the largest transform, `DCT_DCT`, `txfm_split` 0), the residual not tried for
/// a candidate whose skip is settled ([`skip_settled`]). The rates are those of the writers
/// from the CDFs of the superblock (`skip`, `is_inter` 1, the mode info with the reference bits,
/// `txfm_split`, the coefficients). Candidates with the same reference and vector share one
/// prediction and one residual trial. The least `D + lambda * R` wins, ties to the earlier
/// candidate and to `skip`. Each trial stores the block's `YModes`, `RefFrames`, `Mvs` and
/// `InterpFilters` and its prediction, and runs its passes as trials, which put the contexts and
/// `BlockDecoded` back; those arrays, `LoopfilterTxSizes` and the samples of the block are left
/// changed. Returns the winner; `None` without `LAST_FRAME` or a candidate the syntax codes.
///
/// The rules of docs/inter-encoder.md steps 5b and 6b that are on in `te.prune`: `INTRA` scores
/// the winner ([`InterBest::score`]); `REUSE` keeps the prediction of each trial in a slot
/// ([`InterBest::slot`]); `NEWREFS` limits `NEWMV` and the sub-pixel searches ([`new_vectors`]).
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
    let inter_rate = symbol_cost(&te.cdf.is_inter_cdf[ctx::is_inter_ctx(&n)], 1);
    let split_rate = if codes_txfm_split(te.fh, size) {
        let k = txfm_split_ctx(te.fs, (r, c, size), au, al);
        te.cdf
            .txfm_split_cdf
            .get(k)
            .map_or(0, |row| symbol_cost(row, 0))
    } else {
        0
    };
    let dec = |ref_frame: usize, mode: usize, ref_mv_idx: usize, mv: [i16; 2]| InterDec {
        ref_frame: ref_frame as i8,
        mode: mode as u8,
        ref_mv_idx: ref_mv_idx as u8,
        mv,
        skip: false,
        settled: false,
    };
    let (refs, nr) = distinct_refs(te);
    let refs = refs.get(..nr).unwrap_or_default();
    let mut stacks: [MvStack; SEARCHED.len()] = Default::default();
    for (s, &rf) in stacks.iter_mut().zip(refs) {
        *s = te.mv_stack(rf as i8);
    }
    let news = new_vectors(te, refs, &stacks);

    // The candidates in order, with the rates of their mode info.
    let mut cands = [(dec(LAST_FRAME, GLOBALMV, 0, [0; 2]), 0); MAX_CANDS];
    let mut k = 0;
    for ((&rf, st), new) in refs.iter().zip(&stacks).zip(news) {
        let near = ref_mv_idxs(st, NEARMV).map(|i| (NEARMV, i));
        for (mode, idx) in [(GLOBALMV, 0), (NEARESTMV, 0)].into_iter().chain(near) {
            let Ok(mv) = narrow_mv(pred_mv(st, mode, idx)) else {
                continue;
            };
            let d = dec(rf, mode, idx, mv);
            if let (Some(rate), Some(slot)) = (mode_rate(te, &n, st, &d), cands.get_mut(k)) {
                *slot = (d, rate);
                k += 1;
            }
        }
        let mut best_new: Option<Cand> = None;
        if let Some(mv) = new {
            for idx in ref_mv_idxs(st, NEWMV) {
                let d = dec(rf, NEWMV, idx, mv);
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
    let cands = cands.get(..k).unwrap_or_default();

    // The first candidate with the reference and vector of each candidate: the one whose trial
    // it shares.
    let first: [usize; MAX_CANDS] = std::array::from_fn(|i| {
        let key = cands.get(i).map(|c| (c.0.ref_frame, c.0.mv));
        cands
            .iter()
            .position(|c| Some((c.0.ref_frame, c.0.mv)) == key)
            .unwrap_or(i)
    });
    let lambda = te.lambda;

    // (skip, residual) cost of each candidate, whether its skip is settled and its score
    // (`INTRA`), from one trial per reference and vector; `REUSE` keeps each trial's prediction
    // in the slot of its candidate.
    let reuse = te.rule(Prune::REUSE);
    let mut costs = [(u64::MAX, u64::MAX, false, u64::MAX); MAX_CANDS];
    let mut done = [false; MAX_CANDS];
    for (i, &(d, _)) in cands.iter().enumerate() {
        if done.get(i).is_none_or(|&f| f) {
            continue;
        }
        let (skip_sse, coded, satd) = trial(te, &d, skip_rate, split_rate, reuse.then_some(i))?;
        for (j, &(e, rate)) in cands.iter().enumerate().skip(i) {
            if (e.ref_frame, e.mv) != (d.ref_frame, d.mv) {
                continue;
            }
            if let (Some(f), Some(cost)) = (done.get_mut(j), costs.get_mut(j)) {
                *f = true;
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
                *cost = (skip, res, coded.is_none(), satd_cost(satd, base, lambda));
            }
        }
    }
    let mut best: Option<InterBest> = None;
    for (j, (&(d, _), &(skip_cost, res_cost, settled, score))) in
        cands.iter().zip(&costs).enumerate()
    {
        // The trial of the candidate's vector ran, so its prediction is in that slot.
        let slot = first
            .get(j)
            .copied()
            .filter(|_| reuse && done.get(j) == Some(&true));
        for (cost, skip) in [(skip_cost, true), (res_cost, false)] {
            if best.is_none_or(|b| cost < b.cost) {
                let mut e = InterDec { skip, ..d };
                e.settled = skip && settled;
                best = Some(InterBest {
                    cost,
                    dec: e,
                    score,
                    slot,
                });
            }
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
    let fh = te.fh;
    write_inter_block_mode_info(&mut te.enc, false, &mut te.cdf, fh, n, st, d).ok()
}

/// What [`trial`] gives: the skip squared error, the coded squared error and rate, the SATD.
type Trial = (u64, Option<(u64, u32)>, u64);

/// One trial of [`search_inter`]: the current block of `te` predicted for `d`, then the
/// squared error of the prediction (`skip`) and, unless skip is settled by the rates
/// `skip_rate` and `split_rate` ([`skip_settled`]), the squared error and the coefficient rate
/// of the residual coded over it (the largest transform, `DCT_DCT`), each plane as a trial pass.
/// Last, the SATD of the luma prediction with `Prune::INTRA` (else `u64::MAX`). With `save`
/// the prediction is kept in that slot (`Prune::REUSE`, `TileEncoder::pred_slot`).
///
/// # Errors
/// As [`search_inter`].
fn trial(
    te: &mut TileEncoder<'_>,
    d: &InterDec,
    skip_rate: [u32; 2],
    split_rate: u32,
    save: Option<usize>,
) -> Result<Trial, Error> {
    te.set_inter_arrays(d);
    te.predict_inter_block()?;
    if let Some(k) = save {
        te.pred_slot(k, false);
    }
    let satd = if te.rule(Prune::INTRA) {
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
    let mut skip_sse = 0u64;
    for plane in 0..planes {
        let (s, _) = te.plane_pass(plane, mode::DC, false, true)?;
        skip_sse = skip_sse.saturating_add(s);
    }
    te.skip = false;
    if skip_settled(te, skip_sse, skip_rate, split_rate) {
        return Ok((skip_sse, None, satd));
    }
    let (mut sse, mut rate) = (0u64, 0u32);
    for plane in 0..planes {
        let (s, bits) = te.plane_pass(plane, mode::DC, false, true)?;
        sse = sse.saturating_add(s);
        rate = rate.saturating_add(bits);
    }
    Ok((skip_sse, Some((sse, rate)), satd))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::FrameState;
    use crate::header::{Starts, TileInfo};
    use crate::ledger::Ledger;
    use crate::mvpred::{Block, find_mv_stack};
    use crate::seq::SequenceHeader;
    use crate::tables::MAX_TX_SIZE_RECT;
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

    /// Fills `fs` with 8x8 blocks: each inter, `LAST_FRAME` or another reference, with a vector
    /// of its own, an inter mode and `skip` from `rng`, or intra (`INTRA_FRAME`, `DC_PRED`) at a
    /// fixed pattern of places.
    fn neighbours(fs: &mut FrameState, rng: &mut Rng) {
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
                let cols = fs.mi_cols;
                fill_rows(&mut fs.mi_sizes, cols, r, c, 2, 2, BLOCK_8X8 as u8);
                fill_rows(&mut fs.is_inters, cols, r, c, 2, 2, inter);
                fill_rows(&mut fs.ref_frames0, cols, r, c, 2, 2, rf as i8);
                fill_rows(&mut fs.ref_frames1, cols, r, c, 2, 2, NONE);
                fill_rows(&mut fs.mvs, cols, r, c, 2, 2, [mv, [0; 2]]);
                fill_rows(&mut fs.y_modes, cols, r, c, 2, 2, y as u8);
                fill_rows(&mut fs.skips, cols, r, c, 2, 2, skip);
            }
        }
    }

    /// The mode info of inter blocks written (`skip`, `is_inter` 1 and
    /// `write_inter_block_mode_info`) and read back by the decoder's `inter_frame_mode_info`,
    /// for every reference, mode and `RefMvIdx`, with neighbours deep enough for every DRL
    /// index; and the decisions the writer refuses.
    #[test]
    fn inter_mode_info_round_trips_through_the_decoder() {
        let (h, seq, mut fs) = frame((false, false));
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
        ];
        let mut blocks = Vec::new();
        // The largest RefMvIdx coded for NEWMV and NEARMV.
        let mut deepest = [0, 0];
        for (r, c, size) in targets {
            let (au, al) = (r > 0, c > 0);
            let n = RefNeighbours::new(&fs, r, c, au, al);
            let inter_ctx = ctx::is_inter_ctx(&n);
            for rf in LAST_FRAME..=ALTREF_FRAME {
                let block = Block {
                    fs: &fs,
                    fh: &h,
                    rows: 0..16,
                    cols: 0..16,
                    mi_row: r,
                    mi_col: c,
                    mi_size: size,
                    ref_frame: [rf as i8, NONE],
                    motion_field: &[],
                };
                let st = find_mv_stack::<true>(&block);
                for mode in NEARESTMV..=NEWMV {
                    let diffs: &[[i32; 2]] = if mode == NEWMV {
                        &[[0, 0], [6, -10], [-200, 34], [1000, 0]]
                    } else {
                        &[[0, 0]]
                    };
                    for idx in ref_mv_idxs(&st, mode) {
                        let pred = pred_mv(&st, mode, idx);
                        for &diff in diffs {
                            let Ok(mv) = narrow_mv([pred[0] + diff[0], pred[1] + diff[1]]) else {
                                continue;
                            };
                            let d = InterDec {
                                ref_frame: rf as i8,
                                mode: mode as u8,
                                ref_mv_idx: idx as u8,
                                mv,
                                skip: blocks.len().is_multiple_of(3),
                                settled: false,
                            };
                            let skip_ctx = ctx::skip_ctx(&fs, r, c, au, al);
                            let skip = usize::from(d.skip);
                            put(&mut e, true, skip, &mut cdf.skip_cdf[skip_ctx]);
                            put(&mut e, true, 1, &mut cdf.is_inter_cdf[inter_ctx]);
                            write_inter_block_mode_info(&mut e, true, &mut cdf, &h, &n, &st, &d)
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
                if (r, c, rf) != (8, 8, LAST_FRAME) {
                    continue;
                }
                // Refusals, nothing written.
                let pred = narrow_mv(pred_mv(&st, NEARESTMV, 0)).unwrap();
                let good = InterDec {
                    ref_frame: LAST_FRAME as i8,
                    mode: NEARESTMV as u8,
                    ref_mv_idx: 0,
                    mv: pred,
                    skip: false,
                    settled: false,
                };
                let new = InterDec {
                    mode: NEWMV as u8,
                    ..good
                };
                let mut ok = |d: InterDec| {
                    write_inter_block_mode_info(&mut e, false, &mut cdf, &h, &n, &st, &d).is_ok()
                };
                assert!(ok(good));
                assert!(ok(new));
                assert!(!ok(InterDec {
                    mv: [pred[0] + 2, pred[1]],
                    ..good
                }));
                assert!(!ok(InterDec { mode: 13, ..good }));
                assert!(!ok(InterDec {
                    ref_frame: INTRA_FRAME as i8,
                    ..good
                }));
                assert!(!ok(InterDec {
                    ref_frame: 8,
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
                    mv: [16384, 0],
                    ..new
                }));
                assert!(!ok(InterDec {
                    mv: [pred[0] + 1, pred[1]],
                    ..new
                }));
            }
        }
        assert_eq!(deepest, [2, 3]);
        let data = e.finish().unwrap();
        let mut td = TileDecoder::new(&data, 0, 0, &frame_cdf, &mut fs, &h, &seq).unwrap();
        for &(r, c, size, d) in &blocks {
            (td.mi_row, td.mi_col, td.mi_size) = (r, c, size);
            (td.avail_u, td.avail_l) = (r > 0, c > 0);
            td.inter_frame_mode_info().unwrap();
            let got = (td.skip, td.is_inter, td.ref_frame, td.y_mode, td.mv[0]);
            let want = (d.skip, true, [d.ref_frame, NONE], usize::from(d.mode), d.mv);
            assert_eq!(got, want, "{r} {c} {size} {d:?}");
        }
    }

    /// `txfm_split_ctx` is the decoder's, on random neighbours, for every block size, places
    /// in and at the edges of the frame, and each availability.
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
                    let want = td.txfm_split_ctx(r, c, MAX_TX_SIZE_RECT[size]);
                    let got = txfm_split_ctx(td.fs, (r, c, size), au, al);
                    assert_eq!(got, want, "{size} {r} {c} {au} {al}");
                }
            }
        }
    }
}
