//! The tile and block syntax of spec 5.11 written for the encoder's decisions: the mirror of
//! `crate::tile::TileDecoder`, with the CDF selection of `crate::ctx` and the frame state arrays
//! of `crate::frame`, so every symbol has the context the decoder derives. The reconstruction
//! of each block is the decoder's own prediction (`crate::predict`), dequantization and inverse
//! transform (`crate::recon`) into `CurrFrame`.
//!
//! Each 64x64 superblock is searched by `crate::enc::partition`, which codes each candidate
//! block with [`TileEncoder::code_block`] without writing; the block's luma and chroma modes
//! are chosen by the RD search of `crate::enc::mode` (each candidate run through
//! [`TileEncoder::plane_pass`] without writing) and its luma transform size and types by
//! `crate::enc::txfm`. The winning decisions are then written and reconstructed by the same
//! path. Every intra block is not `skip`; the residual of each transform block is coded (an
//! all-zero block codes `all_zero`).
//!
//! In an inter frame each block is also tried as an inter block on `LAST_FRAME`, `LAST2_FRAME`,
//! `LAST3_FRAME` and `GOLDEN_FRAME`, as an average compound block on two of them and as skip
//! mode (`crate::enc::inter::search_inter`), with or without residual, against the intra
//! search; the cheaper is coded ([`TileEncoder::code_inter`] for an inter block). Except at
//! `Slow`, a block whose inter search picks a settled `GLOBALMV`, `NEARESTMV`,
//! `GLOBAL_GLOBALMV` or `NEAREST_NEARESTMV` skip tries no intra mode (docs/inter-encoder.md
//! 4.6). With the test hook `DebugHooks::inter_skip` every block of an inter frame is `skip`
//! with `GLOBALMV` on `LAST_FRAME`.

use super::api::Prune;
use super::blocks::Records;
use super::coefw::{
    CoefCtx, CostTab, RDOQ_FINAL, RDOQ_LAMBDA_SIXTEENTHS, RDOQ_SEARCH, coeff_cost, quantize_rd,
    write_coeffs,
};
use super::cost::symbol_cost;
use super::fdct;
use super::inter::{
    self, InterBest, InterDec, MvCost, codes_interp_filter, codes_txfm_split, filter_ctx,
    txfm_split_ctx, write_inter_block_mode_info,
};
use super::mode::{self, PlaneMode};
use super::partition::{self, BlockDec, MAX_STEPS, Step};
use super::rdo::{lambda, rd_cost, satd_cost, satd_mult};
use super::symbol::SymbolEncoder;
use super::txfm::{self, DCT_TX, InterTx, MAX_TX_BLOCKS};
use super::{Image, Speed};
use crate::cdf::CdfContext;
use crate::coef::{QUANT_LEN, recon_params, set_ctx};
use crate::consts::*;
use crate::ctx;
use crate::ctx::ctx_run;
use crate::error::Error;
use crate::frame::{Charged, FrameState};
use crate::header::FrameHeader;
use crate::intrabc::{PlaneBlock, pred_parts, predict_translation};
use crate::mc::{INTERMEDIATE_LEN, PRED_LEN, Rounding, compound, put_pred, rounding};
use crate::mvpred::{Block, MvStack, find_mv_stack, narrow_mv};
use crate::predict::{IntraEdges, IntraParams, predict_cfl, predict_intra_simd, round2};
use crate::recon::{ItxScratch, reconstruct};
use crate::scan::get_scan;
use crate::seq::SequenceHeader;
use crate::simd::Simd;
use crate::simd::quant::quantize;
use crate::simd::satd::{Pred, satd_pred};
use crate::tables::{
    MAX_TX_DEPTH, MAX_TX_SIZE_RECT, NUM_4X4_BLOCKS_HIGH, NUM_4X4_BLOCKS_WIDE, SPLIT_TX_SIZE,
    SUBSAMPLED_SIZE, TX_HEIGHT, TX_HEIGHT_LOG2, TX_WIDTH, TX_WIDTH_LOG2,
};
use crate::tile::fill_rows;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::time::Instant;

/// The most symbols one coded level adds: a `coeff_base` (or `coeff_base_eob`), 4 `coeff_br`,
/// the sign and a Golomb code of at most 39 bits (`golomb_length_bit` stops at 20).
const LEVEL_SYMBOLS: usize = 45;

/// Largest superblock in units of 4 samples, as in `crate::tile`: the context arrays are a
/// multiple of it long.
const MAX_SB4: usize = 32;

/// Most symbols one 64x64 superblock codes: a partition symbol at each of the 85 nodes of its
/// quad tree down to 8x8, and `skip`, `y_mode`, `angle_delta_y`, `uv_mode`, `cfl_alpha_signs`,
/// `cfl_alpha_u`, `cfl_alpha_v`, `angle_delta_uv` and `tx_depth` for each of its at most 256
/// blocks.
const SB_SYMBOLS: usize = 85 + 256 * 9;

/// [`SB_SYMBOLS`] of an inter frame: at most 70 symbols per 4x4 unit, those of a compound
/// `NEW_NEWMV` block (`skip_mode`, `skip`, `is_inter`, `comp_mode`, `comp_ref_type`, 3
/// `uni_comp_ref` bits, `compound_mode`, 2 `drl_mode`, and per list `mv_joint` and per
/// component `mv_sign`, `mv_class`, 10 `mv_bit`, `mv_fr` and `mv_hp`, and one `txfm_split`); a
/// bidirectional pair codes 4 reference bits instead of 3, so 71 symbols, in a block of at
/// least 8x8 (4 units), at most 18 per unit; a
/// single reference block codes fewer, an intra block `skip_mode`, `is_inter` and the 9 above.
/// A block with more `txfm_split` (3 for a 2:1 block split in two, 5 for a square split in four)
/// is at least 4x16 or 16x16, so 4 or 16 units' worth. With switchable filters a block adds one
/// `interp_filter`: a compound block is at least 8x8 (4 units) and a single reference 4x4
/// block codes fewer than 45 symbols, so the bound holds.
const SB_SYMBOLS_INTER: usize = 85 + 256 * 70;

/// The buffers of [`TileEncoder::code_residual`], kept across its calls: each call writes the
/// part its transform block uses (`w * h` residuals, `Min( 32, w ) * Min( 32, h )` values)
/// before reading it, instead of zeroing whole arrays on every trial.
struct ResidScratch {
    resid: [i32; 64 * 64],
    coefs: [i32; QUANT_LEN],
    quant: [i32; QUANT_LEN],
    /// The intermediate columns of the forward transform (`simd::ftx`).
    mid: [i32; fdct::MID_LEN],
    /// The padded levels of the coefficient syntax (`coefw`), whose used part it clears.
    levels: [u8; ctx::LEVELS_LEN],
    /// The costs of the level symbols for the CDFs of the superblock being searched.
    tab: CostTab,
    /// What the winning full trial of `mode::search_luma` left, for the depth-0 `DCT_DCT` trial
    /// of `txfm::search_tx`, which is the same trial: its (squared error, rate), its context
    /// entries (`trial_ctx`) and its samples.
    win_res: Option<(u64, u32)>,
    win_ctx: [[u8; 16]; 4],
    win_px: [u16; 4096],
}

/// What [`TileEncoder::encode_tile`] returns: the bytes of one tile, the ledger bytes charged
/// for them, its RD cost, its block records and the exit CDFs it kept.
pub(crate) type TileOut = (Vec<u8>, usize, u64, Records, Option<Box<CdfContext>>);

/// The lists [`Sums`] holds at most.
const MAX_SUMS: usize = 8;

/// The samples of one list of [`Sums`]: a 64x64 block of luma and two of 32x32 of chroma.
const SUM_LEN: usize = 64 * 64 + 2 * 32 * 32;

/// The unrounded predictions ([`Rounding::round1`] 0) of the lists that several trials of one
/// block share ([`TileEncoder::share_predictions`]).
struct Sums {
    keys: [(i8, [i16; 2]); MAX_SUMS],
    /// Per list, bit `plane` once its samples of the plane are in `px`.
    have: [u8; MAX_SUMS],
    /// The lists of `keys` in use.
    len: usize,
    /// [`SUM_LEN`] per list: the luma, then the two chroma planes.
    px: Vec<i32>,
}

/// [`predict_translation`] of the list (`r`, `mv`) of the plane block `b` into `p`; a list of
/// `sums` is predicted once and rounded from there for each trial: the same samples.
///
/// # Errors
/// As [`predict_translation`].
fn predict_list(
    sums: Option<&mut Sums>,
    b: &PlaneBlock,
    r: i8,
    mv: [i16; 2],
    p: &mut [i32],
    tmp: &mut [i32],
    simd: Simd,
) -> Result<(), Error> {
    let n = b.size.0 * b.size.1;
    let shared = sums.filter(|_| b.filter == [EIGHTTAP; 2]).and_then(|s| {
        let k = s.keys.iter().take(s.len).position(|&k| k == (r, mv))?;
        let (at, len) = match b.plane {
            0 => (0, 64 * 64),
            i => (64 * 64 + (i - 1) * 32 * 32, 32 * 32),
        };
        let px = s.px.get_mut(k * SUM_LEN + at..)?.get_mut(..len)?;
        Some((px.get_mut(..n)?, s.have.get_mut(k)?))
    });
    let Some((sum, have)) = shared else {
        return predict_translation::<true>(b, r, mv, p, tmp, simd);
    };
    if *have & (1 << b.plane) == 0 {
        let raw = PlaneBlock {
            round: Rounding {
                round1: 0,
                ..b.round
            },
            ..*b
        };
        predict_translation::<true>(&raw, r, mv, sum, tmp, simd)?;
        *have |= 1 << b.plane;
    }
    for (o, &v) in p.iter_mut().zip(sum.iter()) {
        *o = round2(v, b.round.round1);
    }
    Ok(())
}

/// The state of the encode of one tile.
/// The (squared error, rate) of a plane pass that a search already ran, so the caller does not
/// code it again; `None` when it has to.
pub(crate) type Done = Option<(u64, u32)>;

pub(crate) struct TileEncoder<'a> {
    pub enc: SymbolEncoder,
    /// The tile's working copy of the CDFs, which every rate and decision reads.
    pub cdf: Box<CdfContext>,
    /// `Prune::CDFS` ([`TileEncoder::code_with`]): the CDFs `enc` codes with, when they
    /// are not `cdf`; [`twin`] adapts both.
    coded: Option<Box<CdfContext>>,
    /// The adapt-only encoder that [`twin`] adapts `cdf` with while `enc` codes with `coded`.
    shadow: SymbolEncoder,
    pub seq: &'a SequenceHeader,
    pub fh: &'a FrameHeader,
    /// The frame-level arrays and planes, which the decisions and the reconstruction go to.
    pub fs: &'a mut FrameState,
    /// The source samples.
    pub img: &'a Image<'a>,
    /// The scratch of the decoder's reconstruction.
    itx: Box<ItxScratch>,
    /// The scratch of [`TileEncoder::code_residual`].
    rd: Box<ResidScratch>,

    pub mi_row_start: usize,
    pub mi_row_end: usize,
    pub mi_col_start: usize,
    pub mi_col_end: usize,

    pub mi_row: usize,
    pub mi_col: usize,
    pub mi_size: usize,
    pub has_chroma: bool,
    pub avail_u: bool,
    pub avail_l: bool,
    pub avail_u_chroma: bool,
    pub avail_l_chroma: bool,
    /// `TxSize`.
    pub tx_size: usize,
    /// The luma transform type of each transform block of the current block, in coding order.
    pub tx_types: [u8; MAX_TX_BLOCKS],
    /// The luma transform blocks search their type (`crate::enc::txfm::search_type`) and store
    /// it in `tx_types`, instead of reading it from there.
    pub search_tx_types: bool,
    /// `code_residual` runs RDOQ in the search calls too.
    pub rdoq_search: bool,
    /// `is_inter` of the current block: `transform_block` does not predict (the prediction of
    /// [`TileEncoder::predict_inter_block`] is in `CurrFrame`) and the transform sets are the
    /// inter ones.
    pub is_inter: bool,
    /// `skip` of the current (inter) block: `transform_block` codes no residual and returns the
    /// squared error of the prediction.
    pub skip: bool,

    /// `AboveLevelContext[ plane ][ x4 ]`, as in `crate::tile::TileDecoder`.
    pub above_level_context: [Vec<u8>; 3],
    /// `AboveDcContext[ plane ][ x4 ]`.
    pub above_dc_context: [Vec<u8>; 3],
    /// `LeftLevelContext[ plane ][ y4 ]`.
    pub left_level_context: [Vec<u8>; 3],
    /// `LeftDcContext[ plane ][ y4 ]`.
    pub left_dc_context: [Vec<u8>; 3],
    /// `BlockDecoded` of the current superblock (`crate::ctx`).
    pub block_decoded: ctx::BlockDecoded,
    /// `MaxLumaW` and `MaxLumaH` (spec 5.11.35) of the current block, for CFL.
    pub max_luma_w: usize,
    pub max_luma_h: usize,
    /// The above / left context entries over the block that the last trial `plane_pass` left
    /// before it put them back (`keep_trial` writes them again).
    pub trial_ctx: [[u8; 16]; 4],

    /// The multiplier of the RD search (`crate::enc::rdo::lambda`).
    pub lambda: u64,
    /// `rdo::satd_mult( lambda )`, the rate multiplier of `rdo::satd_cost`.
    pub satd_mult: u64,
    /// `DebugHooks::fixed_modes`: the search tries `DC_PRED` only, with the largest transform
    /// size and `DCT_DCT`.
    pub fixed_modes: bool,
    /// `DebugHooks::fixed_partition`: `PARTITION_NONE`, split only at the frame edge.
    pub fixed_partition: bool,
    /// How hard the searches try (`crate::enc::partition`, `crate::enc::txfm`).
    pub speed: Speed,
    /// The pruning rules of the inter mode decision, resolved for the speed (`Prune::OFF` at
    /// `Speed::Slow`; docs/inter-encoder.md step 5b).
    pub prune: Prune,
    /// The tier of the motion compensation and the SATD (`simd::mc`, `simd::satd`):
    /// `simd::best()`, or scalar in an inter frame with `DebugHooks::scalar_inter`.
    pub simd: Simd,
    /// The sum of the RD cost of the coded blocks and partition symbols
    /// (`EncodeStats::rd_cost`).
    pub rd_cost: u64,
    /// The decision list of the partition search of the current superblock
    /// (`crate::enc::partition`), `n_steps` entries used. In pass 2, the tile's records.
    pub steps: Vec<Step>,
    pub n_steps: usize,
    /// The decisions of the coded superblocks, in coding order (pass 1).
    pub records: Records,
    /// Pass 2: the superblocks are coded from `steps`, from this entry on, without a search.
    pub replay: Option<usize>,
    /// The `cdef_idx` of the current superblock while it is still to be written (spec 5.11.56:
    /// at its first non-skip block): the filter search's pick, or 0
    /// ([`TileEncoder::write_cdef`]).
    cdef_pending: Option<i8>,
    /// The scratch of [`TileEncoder::predict_inter_block`] in an inter frame
    /// ([`TileEncoder::start_inter`]): two predictions (one per reference of a compound block),
    /// then the `tmp` of the motion compensation; also the scratch of the motion search
    /// (`crate::enc::inter`).
    pub inter_pred: Option<Vec<i32>>,
    /// `Prune::REUSE` in an inter frame: the prediction of each trial of the inter search
    /// ([`TileEncoder::pred_slot`]), `inter::MAX_CANDS` slots of 3 planes of 64x64 samples.
    inter_saved: Option<Vec<u16>>,
    /// `Prune::REUSE`: the predictions the trials of the inter search share
    /// ([`TileEncoder::share_predictions`]).
    inter_sums: Option<Sums>,
    /// `DebugHooks::inter_skip`: every block of the inter frame is `skip` with `GLOBALMV` on
    /// `LAST_FRAME`, with no search.
    inter_skip: bool,
    /// The costs of the motion vector symbols for the CDFs of the superblock being searched
    /// (inter frames).
    pub mv_cost: MvCost,
    /// The pre-pass vector of each 64x64 superblock of the frame in raster order, in 1/8
    /// samples (`crate::enc::motion::prepass`); empty where the frame has none (pass 2, key
    /// frames, `inter_skip`).
    pub prepass: &'a [[i16; 2]],
    /// `DebugHooks::subpel_counts`: the sub-pixel searches per reference (`LAST_FRAME` to
    /// `GOLDEN_FRAME`), added to by `crate::enc::inter`.
    pub subpel_counts: Option<&'a [AtomicU64; 4]>,
    /// `DebugHooks::cand_counts`: the single reference, compound and skip mode candidates of
    /// the inter search and the blocks searched, added to by `crate::enc::inter`.
    pub cand_counts: Option<&'a [AtomicU64; 4]>,
    /// `DebugHooks::inter_tx_counts`: the luma transform blocks of the coded non-skip inter
    /// blocks by `txfm_split` depth and type (`count_inter_tx`), added to when written.
    pub inter_tx_counts: Option<&'a [AtomicU64; 4]>,
    /// `DebugHooks::filter_counts`: the inter blocks that code `interp_filter`, per filter,
    /// added to when written.
    pub filter_counts: Option<&'a [AtomicU64; 3]>,
    /// `DebugHooks::mfmv_counts`: `[1]` is added to for each inter block written whose stack
    /// differs from the one without the motion field.
    pub mfmv_counts: Option<&'a [AtomicU64; 2]>,
    /// `DebugHooks::trial_counts`: the residual trials of the inter search, added to by
    /// `crate::enc::inter`.
    pub trial_counts: Option<&'a [AtomicU64; 11]>,
    /// `DebugHooks::part_ns`: the wall time of the partition search by block side and type, of
    /// the integer motion search, of the intra search and of the sub-pixel search, added to by
    /// `crate::enc::partition`, `crate::enc::inter` and [`TileEncoder::code_block`].
    pub part_ns: Option<&'a [AtomicU64; 65]>,
    /// `DebugHooks::part_counts`: the squares searched, the blocks coded, the trials and the
    /// winners of the partition search by depth and type, added to by `crate::enc::partition`.
    pub part_counts: Option<&'a [AtomicU64; 110]>,
    /// `DebugHooks::rect_counts`: the squares of the `Prune::RECT16` test, added to by
    /// `crate::enc::partition`.
    pub rect_counts: Option<&'a [AtomicU64; 5]>,
    /// `DebugHooks::rank_counts`: the blocks of the `Prune::REFRANK` test, added to by
    /// `crate::enc::inter`.
    pub rank_counts: Option<&'a [AtomicU64; 4]>,
    /// The partition of the previous frame by 32x32 cell (`VideoEncoder::last_sides`), for
    /// `DebugHooks::tdepth_counts`; empty when there is none.
    pub last_sides: &'a [u8],
    /// The change class of this frame (0 to 6) for `DebugHooks::tdepth_cut`.
    pub tdepth_class: usize,
    /// `DebugHooks::tdepth_counts`: the 64x64 and 32x32 squares by the previous frame's block
    /// side there, added to by `crate::enc::partition`.
    pub tdepth_counts: Option<&'a [AtomicU64; 48]>,
    /// `DebugHooks::tdepth_cut`: the squares the measured rule would skip, by frame class, added
    /// to by `crate::enc::partition`.
    pub tdepth_cut: Option<&'a [AtomicU64; 14]>,
    /// `DebugHooks::iparent_counts`: the blocks of the intra search by whether the parent
    /// square's `PARTITION_NONE` was inter (with `Prune::INTRAPARENT` on, those skip the intra
    /// search), added to by [`TileEncoder::code_block`].
    pub iparent_counts: Option<&'a [AtomicU64; 3]>,
    /// Whether the `PARTITION_NONE` block of the square that holds the block being searched is
    /// inter; kept only with `iparent_counts` set or `Prune::INTRAPARENT` on
    /// (`crate::enc::partition`).
    pub parent_inter: bool,
    /// [`TileEncoder::encode_tile`] returns the exit CDFs, still booked, for the frame end
    /// update (`Prune::CDFS`, docs/inter-encoder.md step 10).
    pub keep_cdf: bool,

    /// Ledger bytes of the symbol encoder's buffer, of the reconstruction scratch, of `cdf` and
    /// of `coded`.
    out_charged: usize,
    _charged: Charged,
}

impl<'a> TileEncoder<'a> {
    /// Sets up the encode of tile (`tile_row`, `tile_col`) of the frame state `fs` for the image
    /// `img`: the tile bounds, the tile's copy of `frame_cdf` (spec 8.2.2) and zeroed context
    /// arrays.
    ///
    /// # Errors
    /// `Invalid` for a tile outside the frame, `AllocLimit` / `OutOfMemory` from the context
    /// arrays.
    pub(crate) fn new(
        tile_row: usize,
        tile_col: usize,
        frame_cdf: &CdfContext,
        fs: &'a mut FrameState,
        fh: &'a FrameHeader,
        seq: &'a SequenceHeader,
        img: &'a Image<'a>,
    ) -> Result<TileEncoder<'a>, Error> {
        fn bound(v: &[usize], i: usize) -> Result<usize, Error> {
            v.get(i)
                .copied()
                .ok_or(Error::Invalid("tile index out of range"))
        }
        let mi_row_start = bound(&fs.mi_row_starts, tile_row)?;
        let mi_row_end = bound(&fs.mi_row_starts, tile_row + 1)?;
        let mi_col_start = bound(&fs.mi_col_starts, tile_col)?;
        let mi_col_end = bound(&fs.mi_col_starts, tile_col + 1)?;
        if mi_row_start > mi_row_end
            || mi_col_start > mi_col_end
            || mi_row_end > fs.mi_rows
            || mi_col_end > fs.mi_cols
        {
            return Err(Error::Invalid("tile outside the frame"));
        }
        let cols = fs.mi_cols.next_multiple_of(MAX_SB4);
        let rows = fs.mi_rows.next_multiple_of(MAX_SB4);
        let np = fs.num_planes;
        let mut charged = Charged::new(&fs.ledger);
        let mut arrays = |n: usize| -> Result<[Vec<u8>; 3], Error> {
            let pn = |plane: usize| if plane < np { n } else { 0 };
            Ok([
                charged.vec(pn(0))?,
                charged.vec(pn(1))?,
                charged.vec(pn(2))?,
            ])
        };
        let above_level_context = arrays(cols)?;
        let above_dc_context = arrays(cols)?;
        let left_level_context = arrays(rows)?;
        let left_dc_context = arrays(rows)?;
        let steps = charged.vec(MAX_STEPS)?;
        // The reconstruction and residual scratch and the tile's CDFs, released with the output
        // buffer at the end of the tile.
        let itx_bytes = size_of::<ItxScratch>()
            .saturating_add(size_of::<ResidScratch>())
            .saturating_add(size_of::<CdfContext>());
        fs.ledger.reserve(itx_bytes)?;
        let records = Records::new(&fs.ledger);
        let cdf = frame_cdf.init_symbol_cdfs();
        let mv_cost = MvCost::new(&cdf, fh);
        Ok(TileEncoder {
            enc: SymbolEncoder::new(fh.disable_cdf_update),
            cdf,
            coded: None,
            shadow: SymbolEncoder::adapt_only(fh.disable_cdf_update),
            seq,
            fh,
            fs,
            img,
            itx: ItxScratch::new(),
            rd: Box::new(ResidScratch {
                resid: [0; 64 * 64],
                coefs: [0; QUANT_LEN],
                quant: [0; QUANT_LEN],
                mid: [0; fdct::MID_LEN],
                levels: [0; ctx::LEVELS_LEN],
                tab: CostTab::ZERO,
                win_res: None,
                win_ctx: [[0; 16]; 4],
                win_px: [0; 4096],
            }),
            mi_row_start,
            mi_row_end,
            mi_col_start,
            mi_col_end,
            mi_row: 0,
            mi_col: 0,
            mi_size: 0,
            has_chroma: false,
            avail_u: false,
            avail_l: false,
            avail_u_chroma: false,
            avail_l_chroma: false,
            tx_size: TX_4X4,
            tx_types: [DCT_DCT as u8; MAX_TX_BLOCKS],
            search_tx_types: false,
            rdoq_search: false,
            is_inter: false,
            skip: false,
            above_level_context,
            above_dc_context,
            left_level_context,
            left_dc_context,
            block_decoded: [[[false; ctx::BD]; ctx::BD]; 3],
            max_luma_w: 0,
            max_luma_h: 0,
            trial_ctx: [[0; 16]; 4],
            lambda: lambda(fh.base_q_idx, seq.bit_depth),
            satd_mult: satd_mult(lambda(fh.base_q_idx, seq.bit_depth)),
            fixed_modes: false,
            fixed_partition: false,
            speed: Speed::Default,
            prune: Prune::OFF,
            simd: crate::simd::best(),
            rd_cost: 0,
            steps,
            n_steps: 0,
            records,
            replay: None,
            cdef_pending: None,
            inter_pred: None,
            inter_saved: None,
            inter_sums: None,
            inter_skip: false,
            mv_cost,
            prepass: &[],
            subpel_counts: None,
            cand_counts: None,
            inter_tx_counts: None,
            filter_counts: None,
            mfmv_counts: None,
            trial_counts: None,
            part_ns: None,
            part_counts: None,
            rect_counts: None,
            rank_counts: None,
            last_sides: &[],
            tdepth_class: 0,
            tdepth_counts: None,
            tdepth_cut: None,
            iparent_counts: None,
            parent_inter: false,
            keep_cdf: false,
            out_charged: itx_bytes,
            _charged: charged,
        })
    }

    /// Sets up this tile of an inter frame: books and makes the scratch of the inter prediction
    /// ([`TileEncoder::predict_inter_block`]), and with `Prune::REUSE` (set before) the slots
    /// of [`TileEncoder::pred_slot`] and of [`TileEncoder::share_predictions`]. With `inter_skip` (`DebugHooks::inter_skip`) every block
    /// is `skip` with `GLOBALMV` on `LAST_FRAME`, with no search.
    ///
    /// # Errors
    /// `AllocLimit` / `OutOfMemory` from the scratch.
    pub(crate) fn start_inter(&mut self, inter_skip: bool) -> Result<(), Error> {
        self.inter_pred = Some(self._charged.vec(2 * PRED_LEN + INTERMEDIATE_LEN)?);
        if self.rule(Prune::REUSE) {
            self.inter_saved = Some(self._charged.vec(inter::MAX_CANDS * 3 * 4096)?);
            self.inter_sums = Some(Sums {
                keys: [Default::default(); MAX_SUMS],
                have: [0; MAX_SUMS],
                len: 0,
                px: self._charged.vec(MAX_SUMS * SUM_LEN)?,
            });
        }
        self.inter_skip = inter_skip;
        Ok(())
    }

    /// The lists (reference and vector) that more than one trial of the current block predicts
    /// with `EIGHTTAP`: until the next call (with none at the end of the search),
    /// [`TileEncoder::predict_inter`] makes the prediction of each once per plane, before the
    /// rounding of 7.11.3.2, and rounds it for each trial. The first [`MAX_SUMS`] are taken.
    pub(crate) fn share_predictions(&mut self, keys: impl Iterator<Item = (i8, [i16; 2])>) {
        let Some(sums) = self.inter_sums.as_mut() else {
            return;
        };
        sums.len = 0;
        for key in keys {
            if sums.keys.iter().take(sums.len).any(|&k| k == key) {
                continue;
            }
            let n = sums.len;
            if let (Some(k), Some(have)) = (sums.keys.get_mut(n), sums.have.get_mut(n)) {
                (*k, *have) = (key, 0);
                sums.len += 1;
            }
        }
    }

    /// Whether the pruning rule `bit` (`Prune::INTRA` ...) is on in this tile.
    pub(crate) fn rule(&self, bit: u32) -> bool {
        self.prune.rules & bit != 0
    }

    /// `Prune::CDFS` (docs/inter-encoder.md step 10 (a1)): the tile codes its symbols
    /// with its copy of `frame_cdf` (spec 8.2.2), booked here, while `cdf`, the copy of the
    /// frame CDFs [`TileEncoder::new`] took, stays the set every rate and decision reads;
    /// [`twin`] adapts both over the symbols the write pass writes. The exit CDFs
    /// (`keep_cdf`) are the coded ones. `mv_cost` stays built from `cdf`.
    ///
    /// # Errors
    /// `AllocLimit` from the ledger.
    pub(crate) fn code_with(&mut self, frame_cdf: &CdfContext) -> Result<(), Error> {
        let bytes = size_of::<CdfContext>();
        self.fs.ledger.reserve(bytes)?;
        self.out_charged = self.out_charged.saturating_add(bytes);
        self.coded = Some(frame_cdf.init_symbol_cdfs());
        Ok(())
    }

    /// [`twin`] on this tile's encoders and CDFs.
    pub(crate) fn twin<R>(
        &mut self,
        write: bool,
        f: impl FnMut(&mut SymbolEncoder, &mut CdfContext) -> R,
    ) -> R {
        let coded = self.coded.as_deref_mut();
        twin(
            &mut self.enc,
            &mut self.shadow,
            &mut self.cdf,
            coded,
            write,
            f,
        )
    }

    /// Spec 5.11.2 `decode_tile( )` written: the superblocks in raster order, then the symbol
    /// encoder's flush. Returns the tile's bytes (`tileSize` bytes of `tile_group_obu`), which
    /// stay charged to the ledger, with the bytes charged for them, the sum of the RD cost of
    /// its blocks, its block records (empty in pass 2) and with `keep_cdf` its exit CDFs (spec
    /// 8.2.4), charged with the bytes.
    ///
    /// `cancel` is checked once per superblock row. `sb_rows` counts the superblock rows done
    /// in all tiles of the frame; when it reaches `cancel_after_sb_rows` the encoder sets
    /// `cancel` itself (a test hook); `rows_after_cancel` counts the rows that start with
    /// `cancel` set (a test hook).
    ///
    /// # Errors
    /// `Cancelled`, `AllocLimit` / `OutOfMemory` from the output buffer.
    pub(crate) fn encode_tile(
        mut self,
        cancel: &AtomicBool,
        cancel_after_sb_rows: Option<u32>,
        rows_after_cancel: Option<&AtomicU32>,
        sb_rows: &AtomicU32,
    ) -> Result<TileOut, Error> {
        let ledger = std::sync::Arc::clone(&self.fs.ledger);
        let hook = |done: u32| {
            if cancel_after_sb_rows.is_some_and(|n| done >= n) {
                cancel.store(true, Ordering::Relaxed);
            }
        };
        // Superblocks are 64x64 (`use_128x128_superblock` is 0).
        let sb_size4 = NUM_4X4_BLOCKS_WIDE[BLOCK_64X64];
        let sb_symbols = if self.fh.frame_is_intra {
            SB_SYMBOLS
        } else {
            SB_SYMBOLS_INTER
        };
        for r in (self.mi_row_start..self.mi_row_end).step_by(sb_size4) {
            // Checked before the row too, so `Some(0)` cancels before any row.
            hook(sb_rows.load(Ordering::Relaxed));
            if cancel.load(Ordering::Relaxed) {
                return Err(Error::Cancelled);
            }
            if let Some(n) = rows_after_cancel
                && cancel.load(Ordering::Relaxed)
            {
                n.fetch_add(1, Ordering::Relaxed);
            }
            self.clear_left_context();
            for c in (self.mi_col_start..self.mi_col_end).step_by(sb_size4) {
                // At most 2 output entries per symbol, and 2 for the flush.
                self.out_charged = self
                    .out_charged
                    .saturating_add(self.enc.reserve(2 * sb_symbols + 2, &ledger)?);
                ctx::clear_block_decoded_flags(
                    &mut self.block_decoded,
                    self.fs,
                    r,
                    c,
                    sb_size4,
                    self.mi_row_end,
                    self.mi_col_end,
                );
                // `cdef_idx` is -1 until the first non-skip block of the superblock, as the
                // decoder's `clear_cdef( )` leaves it.
                let at = r * self.fs.mi_cols + c;
                self.cdef_pending = self
                    .fs
                    .cdef_idx
                    .get_mut(at)
                    .map(|v| std::mem::replace(v, -1).max(0));
                // The CDFs only adapt in the write pass, so the search of this superblock sees
                // them as they are now. The replay pass does not search but RDOQ reads the table
                // when it writes, so it is built there too: `cdef_idx` is a literal, so the
                // CDFs at the start of each superblock are those of pass 1 and so is the table.
                self.rd.tab.build(&self.cdf);
                if !self.fh.frame_is_intra {
                    self.mv_cost = MvCost::new(&self.cdf, self.fh);
                }
                partition::encode_superblock(&mut self, r, c)?;
            }
            hook(sb_rows.fetch_add(1, Ordering::Relaxed).saturating_add(1));
        }
        // The flush adds at most 2 bytes to what is pending.
        let out_bytes = self.enc.pending().saturating_add(2);
        ledger.reserve(out_bytes)?;
        let (out_charged, rd) = (self.out_charged, self.rd_cost);
        let records = std::mem::replace(&mut self.records, Records::new(&ledger));
        let bytes = self.enc.finish()?;
        // Kept exit CDFs stay booked with the output bytes: the coded ones, which the decoder
        // has.
        let (cdf, cdf_bytes) = if self.keep_cdf {
            let exit = self.coded.unwrap_or(self.cdf);
            (Some(exit), size_of::<CdfContext>())
        } else {
            (None, 0)
        };
        ledger.release(out_charged.saturating_sub(cdf_bytes));
        Ok((bytes, out_bytes.saturating_add(cdf_bytes), rd, records, cdf))
    }

    /// `is_inside( candidateR, candidateC )` (spec 5.11.51).
    pub(crate) fn is_inside(&self, candidate_r: isize, candidate_c: isize) -> bool {
        candidate_c >= self.mi_col_start as isize
            && candidate_c < self.mi_col_end as isize
            && candidate_r >= self.mi_row_start as isize
            && candidate_r < self.mi_row_end as isize
    }

    /// `clear_left_context( )`: the left context arrays are set to 0.
    fn clear_left_context(&mut self) {
        for plane in 0..3 {
            self.left_level_context[plane].fill(0);
            self.left_dc_context[plane].fill(0);
        }
    }

    /// Spec 5.11.5 `decode_block( r, c, subSize )` for the decisions `dec`, with the block's
    /// reconstruction; without `dec` the modes and transforms are searched first. With `write`
    /// the symbols are written and the block's RD cost is added to `rd_cost`; without (a trial
    /// of the partition search) they are only costed, from the CDFs as they are. Either way the
    /// frame state and the contexts are updated as the decoder updates them. Returns the RD cost
    /// of the block (`D + lambda * R` of all its symbols) and its decisions.
    ///
    /// # Errors
    /// `AllocLimit` / `OutOfMemory` from the output buffer, `Invalid` from `write_coeffs`.
    pub(crate) fn code_block(
        &mut self,
        r: usize,
        c: usize,
        sub_size: usize,
        dec: Option<BlockDec>,
        write: bool,
    ) -> Result<(u64, BlockDec), Error> {
        self.mi_row = r;
        self.mi_col = c;
        self.mi_size = sub_size;
        let bw4 = NUM_4X4_BLOCKS_WIDE[sub_size];
        let bh4 = NUM_4X4_BLOCKS_HIGH[sub_size];
        let (ssx, ssy) = (self.fs.subsampling_x, self.fs.subsampling_y);
        let no_chroma =
            (bh4 == 1 && ssy != 0 && (r & 1) == 0) || (bw4 == 1 && ssx != 0 && (c & 1) == 0);
        self.has_chroma = !no_chroma && self.fs.num_planes > 1;
        self.avail_u = self.is_inside(r as isize - 1, c as isize);
        self.avail_l = self.is_inside(r as isize, c as isize - 1);
        self.avail_u_chroma = self.avail_u;
        self.avail_l_chroma = self.avail_l;
        if self.has_chroma {
            if ssy != 0 && bh4 == 1 {
                self.avail_u_chroma = self.is_inside(r as isize - 2, c as isize);
            }
            if ssx != 0 && bw4 == 1 {
                self.avail_l_chroma = self.is_inside(r as isize, c as isize - 2);
            }
        } else {
            self.avail_u_chroma = false;
            self.avail_l_chroma = false;
        }
        if self.fh.frame_is_intra {
            return self.code_intra(dec, write, None);
        }
        // An inter frame (spec 5.11.18 `inter_frame_mode_info( )`): an inter decision is coded
        // as it is; without a decision the inter search runs first, then the intra search,
        // and the inter winner is coded again over the intra state when it costs less (ties
        // to intra), with the coefficient contexts put back as they were before the intra
        // search, so its residual is coded on the contexts the write pass sees. Except at
        // `Slow`, an inter winner that ends the search (`InterDec::ends_search`) is coded
        // without the intra search; the trials of the inter search left the contexts as they
        // were. With `Prune::INTRAPARENT`, an eligible block (its parent square's
        // `PARTITION_NONE` inter, an inter cost below `partition::INTRAPARENT_MBPP`, no intra
        // block above or left) is coded
        // the same way. The winner of the search is coded from its kept prediction with
        // `Prune::REUSE` (its slot).
        let searched = match dec {
            Some(d) => match d.inter {
                Some(i) => {
                    let cost = self.code_inter(i, (d.tx_depth, d.tx_types), write, None)?;
                    return Ok((cost, d));
                }
                None => None,
            },
            None if self.inter_skip => {
                let i = self.global_skip()?;
                return Ok((
                    self.code_inter(i, DCT_TX, write, None)?,
                    inter_block(i, DCT_TX),
                ));
            }
            None => inter::search_inter(self)?,
        };
        if self.speed != Speed::Slow
            && let Some(b) = searched
            && b.dec.ends_search()
        {
            let i = b.dec;
            return Ok((
                self.code_inter(i, b.tx, write, b.slot)?,
                inter_block(i, b.tx),
            ));
        }
        // `Prune::INTRA` and `CHROMA` stop the intra search with the cost `u64::MAX` only below a
        // finite inter cost, so inter wins then.
        let bound = searched.filter(|b| b.cost < u64::MAX);
        // Only a search counts (`dec` is `None`), not the coding of a decided block.
        let searching = dec.is_none();
        let cap = partition::INTRAPARENT_MBPP;
        let low = bound.is_some_and(|b| partition::mbpp(b.cost, self.lambda, sub_size) < cap);
        let eligible = (self.rule(Prune::INTRAPARENT) || self.iparent_counts.is_some())
            && searching
            && self.parent_inter
            && low
            && !self.neighbour_intra(r, c);
        // `Prune::INTRAPARENT`: an eligible block codes its inter winner, with no intra search.
        if eligible
            && self.rule(Prune::INTRAPARENT)
            && let Some(b) = searched
        {
            if let Some(a) = self.iparent_counts {
                for k in [0, 2] {
                    if let Some(x) = a.get(k) {
                        x.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
            let i = b.dec;
            return Ok((
                self.code_inter(i, b.tx, write, b.slot)?,
                inter_block(i, b.tx),
            ));
        }
        let mut saved = [[[0u8; 16]; 4]; 3];
        self.block_coef_ctx(&mut saved, false);
        let t0 = self.part_ns.filter(|_| searching).map(|_| Instant::now());
        let (cost, d) = self.code_intra(dec, write, bound)?;
        partition::add_ns(self, 62, t0);
        if eligible {
            partition::add_ns(self, 63, t0);
        }
        if let (Some(a), true) = (self.iparent_counts, searching) {
            let won = bound.is_some_and(|b| b.cost >= cost);
            let hit = [eligible, eligible && won, true];
            for (x, n) in a.iter().zip(hit) {
                x.fetch_add(u64::from(n), Ordering::Relaxed);
            }
        }
        match searched {
            Some(b) if b.cost < cost => {
                self.block_coef_ctx(&mut saved, true);
                let i = b.dec;
                Ok((
                    self.code_inter(i, b.tx, write, b.slot)?,
                    inter_block(i, b.tx),
                ))
            }
            _ => Ok((cost, d)),
        }
    }

    /// Whether the block above or the block to the left of (`r`, `c`), inside the tile, is
    /// intra (`Prune::INTRAPARENT`, `DebugHooks::iparent_counts`).
    fn neighbour_intra(&self, r: usize, c: usize) -> bool {
        let cols = self.fs.mi_cols;
        let intra = |i: usize| self.fs.is_inters.get(i) == Some(&false);
        (self.avail_u && r.checked_sub(1).is_some_and(|y| intra(y * cols + c)))
            || (self.avail_l && c.checked_sub(1).is_some_and(|x| intra(r * cols + x)))
    }

    /// The intra block of spec 5.11.5 at the position `code_block` set up, for the decisions
    /// `dec`, searched first without them: `intra_frame_mode_info( )` (5.11.7) in an intra
    /// frame, `is_inter` 0 and `intra_block_mode_info( )` (5.11.22) in an inter frame. As
    /// [`TileEncoder::code_block`].
    ///
    /// `inter` is the inter winner of the block (finite cost), for the rules of
    /// docs/inter-encoder.md step 5b. Each returns `u64::MAX` (and the decisions of `inter`),
    /// with the block not coded:
    /// - `Prune::INTRA` (gated), when the least luma score of the search's scoring stage plus the
    ///   rate of `is_inter` 0 is above `(16 + intra_margin) / 16` of `inter.score`;
    /// - `Prune::CHROMA` (RD-safe), when the luma alone (its squared error, coefficient rate and
    ///   the rates of `is_inter` 0, `y_mode` and `angle_delta_y`) already costs more than
    ///   `inter.cost`: every other term of the intra cost is non-negative, so the intra cost
    ///   would be above it too and inter, which wins only when strictly cheaper, wins either way.
    ///
    /// # Errors
    /// As [`TileEncoder::code_block`].
    fn code_intra(
        &mut self,
        dec: Option<BlockDec>,
        write: bool,
        inter: Option<InterBest>,
    ) -> Result<(u64, BlockDec), Error> {
        let (r, c, sub_size) = (self.mi_row, self.mi_col, self.mi_size);
        let bw4 = NUM_4X4_BLOCKS_WIDE[sub_size];
        let bh4 = NUM_4X4_BLOCKS_HIGH[sub_size];
        let (ssx, ssy) = (self.fs.subsampling_x, self.fs.subsampling_y);
        let inter_frame = !self.fh.frame_is_intra;
        self.is_inter = false;
        self.skip = false;

        // The decisions: the luma mode at the largest transform size with DCT_DCT, then the
        // luma transform size and types for it, then the chroma modes.
        // `done`: the (squared error, rate) of luma and of U + V when the search left the
        // winner's state in place, so the pass below need not code it again.
        let (dec, done) = match dec {
            Some(d) => (d, (None, None)),
            None => {
                self.tx_size = MAX_TX_SIZE_RECT[sub_size];
                self.tx_types = [DCT_DCT as u8; MAX_TX_BLOCKS];
                let pruned = inter.map(|b| (u64::MAX, inter_block(b.dec, b.tx)));
                let stop = inter
                    .filter(|b| self.rule(Prune::INTRA) && b.score < u64::MAX)
                    .map(|b| self.intra_stop(b.score));
                let Some(y) = mode::search_luma(self, stop)? else {
                    return pruned.ok_or(Error::Invalid("intra search stopped without inter"));
                };
                let (tx_depth, tx_types, done_y) = txfm::search_tx(self, y)?;
                if let (Some(b), Some((sse_y, rate_y)), Some(p)) = (inter, done_y, pruned)
                    && self.rule(Prune::CHROMA)
                {
                    let rate = rate_y
                        .saturating_add(self.not_inter_rate())
                        .saturating_add(self.y_mode_rate(y));
                    if rd_cost(sse_y, rate, self.lambda) > b.cost {
                        return Ok(p);
                    }
                }
                let (uv, done_uv) = if self.has_chroma {
                    mode::search_chroma(self, y.mode)?
                } else {
                    ([mode::DC; 2], None)
                };
                (
                    BlockDec {
                        y,
                        uv,
                        tx_depth,
                        tx_types,
                        inter: None,
                    },
                    (done_y, done_uv),
                )
            }
        };
        let (y, uv) = (dec.y, dec.uv);
        self.tx_size = txfm::tx_size_at(sub_size, dec.tx_depth);
        self.tx_types = dec.tx_types;

        // intra_frame_mode_info( ) (spec 5.11.7), or in an inter frame the intra branch of
        // inter_frame_mode_info( ) (5.11.18: `is_inter` 0, then intra_block_mode_info( ) with
        // the y mode CDF of the block size, after `skip_mode` 0 where the frame codes it). This
        // frame has no segmentation, delta q / lf, intra block copy, palette or filter intra,
        // and cdef_idx is a literal. `rate` sums the costs of the symbols
        // (EncodeStats::rd_cost). The contexts are taken first, as [`twin`] runs each writer on
        // the encoder and the CDFs alone.
        let skip_mode = self.skip_mode_ctx();
        let ctx = ctx::skip_ctx(self.fs, r, c, self.avail_u, self.avail_l);
        let mut rate = self.twin(write, |enc, cdf| {
            let rate = match skip_mode {
                Some(k) => put(enc, write, 0, &mut cdf.skip_mode_cdf[k]),
                None => 0,
            };
            rate + put(enc, write, 0, &mut cdf.skip_cdf[ctx])
        });
        self.write_cdef(false, write);
        let (avail_u, avail_l, has_chroma) = (self.avail_u, self.avail_l, self.has_chroma);
        // (`is_inter` ctx, `y_mode` ctx) in an inter frame, else (above ctx, left ctx).
        let y_ctx = if inter_frame {
            let n = ctx::RefNeighbours::new(self.fs, r, c, avail_u, avail_l);
            (ctx::is_inter_ctx(&n), ctx::y_mode_ctx(sub_size))
        } else {
            ctx::intra_y_mode_ctx(self.fs, r, c, avail_u, avail_l)
        };
        rate += self.twin(write, |enc, cdf| {
            let mut rate = 0;
            if inter_frame {
                let row = &mut cdf.is_inter_cdf[y_ctx.0];
                rate += put(enc, write, 0, row);
                let row = &mut cdf.y_mode_cdf[y_ctx.1];
                rate += put(enc, write, y.mode, row);
            } else {
                let (above_ctx, left_ctx) = y_ctx;
                rate += put(
                    enc,
                    write,
                    y.mode,
                    &mut cdf.intra_frame_y_mode_cdf[above_ctx][left_ctx],
                );
            }
            if let Some((row, s)) = mode::angle_symbol(sub_size, y) {
                rate += put(enc, write, s, &mut cdf.angle_delta_cdf[row]);
            }
            if has_chroma {
                let u = uv[0];
                rate += if ctx::cfl_allowed(false, sub_size, ssx, ssy) {
                    put(enc, write, u.mode, &mut cdf.uv_mode_cfl_allowed_cdf[y.mode])
                } else {
                    put(
                        enc,
                        write,
                        u.mode,
                        &mut cdf.uv_mode_cfl_not_allowed_cdf[y.mode],
                    )
                };
                if u.mode == UV_CFL_PRED {
                    let (signs, alphas) = mode::cfl_symbols(u.cfl_alpha, uv[1].cfl_alpha);
                    rate += put(enc, write, signs, &mut cdf.cfl_sign_cdf);
                    for (row, s) in alphas.into_iter().flatten() {
                        rate += put(enc, write, s, &mut cdf.cfl_alpha_cdf[row]);
                    }
                }
                if let Some((row, s)) = mode::angle_symbol(sub_size, u) {
                    rate += put(enc, write, s, &mut cdf.angle_delta_cdf[row]);
                }
            }
            rate
        });

        // read_block_tx_size( ) of an intra block: read_tx_size( 1 ).
        if sub_size > BLOCK_4X4 && self.fh.tx_mode == TX_MODE_SELECT {
            let max_rect_tx_size = MAX_TX_SIZE_RECT[sub_size];
            let ctx =
                ctx::tx_depth_ctx(self.fs, r, c, self.avail_u, self.avail_l, max_rect_tx_size);
            let (depth, max_depth) = (dec.tx_depth, MAX_TX_DEPTH[sub_size]);
            rate += self.twin(write, |enc, cdf| {
                put(enc, write, depth, ctx::tx_depth_cdf(cdf, max_depth, ctx))
            });
        }

        let mi_cols = self.fs.mi_cols;
        let rows = bh4.min(self.fs.mi_rows.saturating_sub(r));
        let cols = bw4.min(mi_cols.saturating_sub(c));
        let fs = &mut *self.fs;
        fill_rows(&mut fs.y_modes, mi_cols, r, c, rows, cols, y.mode as u8);
        if self.has_chroma {
            fill_rows(
                &mut fs.uv_modes,
                mi_cols,
                r,
                c,
                rows,
                cols,
                uv[0].mode as u8,
            );
        }
        if inter_frame {
            let intra = INTRA_FRAME as i8;
            fill_rows(&mut fs.ref_frames0, mi_cols, r, c, rows, cols, intra);
            fill_rows(&mut fs.ref_frames1, mi_cols, r, c, rows, cols, NONE);
        }
        // residual( ) (spec 5.11.34): blocks are at most 64x64 here, so there is one chunk.
        let mut sse = 0u64;
        for (plane, m) in [y, uv[0], uv[1]]
            .into_iter()
            .enumerate()
            .take(if self.has_chroma { 3 } else { 1 })
        {
            // A searched block (`write` off) has the winner's reconstruction, contexts and
            // `BlockDecoded` in place and its result in `done` (with `RDOQ_FINAL`, those of the
            // RDOQ pass of the winner), so it is not coded again. U + V come as one result,
            // taken at U.
            let left = match plane {
                0 => done.0,
                1 => done.1,
                _ => done.1.map(|_| (0, 0)),
            };
            let (s, bits) = match left {
                Some(r) => r,
                None => self.plane_pass(plane, m, write, false)?,
            };
            sse = sse.saturating_add(s);
            rate = rate.saturating_add(bits);
        }
        let cost = rd_cost(sse, rate, self.lambda);
        if write {
            self.rd_cost = self.rd_cost.saturating_add(cost);
        }
        let fs = &mut *self.fs;
        fill_rows(&mut fs.skips, mi_cols, r, c, rows, cols, false);
        fill_rows(
            &mut fs.tx_sizes,
            mi_cols,
            r,
            c,
            rows,
            cols,
            self.tx_size as u8,
        );
        fill_rows(&mut fs.mi_sizes, mi_cols, r, c, rows, cols, sub_size as u8);
        if inter_frame {
            let tx = self.tx_size as u8;
            fill_rows(&mut fs.is_inters, mi_cols, r, c, rows, cols, false);
            fill_rows(&mut fs.skip_modes, mi_cols, r, c, rows, cols, false);
            fill_rows(&mut fs.inter_tx_sizes, mi_cols, r, c, rows, cols, tx);
        }
        Ok((cost, dec))
    }

    /// `Prune::INTRA`: the `stop` of `mode::search_luma` for the inter score `score`. The luma
    /// search stops when its least score `s` has `16 * (s + r) > (16 + intra_margin) * score`,
    /// `r` the `satd_cost` of the rate of `is_inter` 0: when `s` is at least
    /// `floor((16 + intra_margin) * score / 16) + 1 - r` (always when that is not positive).
    fn intra_stop(&self, score: u64) -> u64 {
        let t = u128::from(score) * (16 + u128::from(self.prune.intra_margin)) / 16;
        let r = satd_cost(0, self.not_inter_rate(), self.satd_mult);
        u64::try_from(t)
            .unwrap_or(u64::MAX)
            .saturating_add(1)
            .saturating_sub(r)
    }

    /// The rate of `is_inter` 0 of the current block of an inter frame.
    fn not_inter_rate(&self) -> u32 {
        let (r, c) = (self.mi_row, self.mi_col);
        let n = ctx::RefNeighbours::new(&*self.fs, r, c, self.avail_u, self.avail_l);
        let row = self.cdf.is_inter_cdf.get(ctx::is_inter_ctx(&n));
        row.map_or(0, |row| symbol_cost(row, 0))
    }

    /// The rate of `y_mode` (in an inter frame) and of `angle_delta_y`, where the block codes
    /// it, of the luma mode `y` of the current block.
    fn y_mode_rate(&self, y: PlaneMode) -> u32 {
        let cdf = &self.cdf;
        let row = cdf.y_mode_cdf.get(ctx::y_mode_ctx(self.mi_size));
        let mut rate = row.map_or(0, |row| symbol_cost(row, y.mode));
        if let Some((k, s)) = mode::angle_symbol(self.mi_size, y)
            && let Some(row) = cdf.angle_delta_cdf.get(k)
        {
            rate = rate.saturating_add(symbol_cost(row, s));
        }
        rate
    }

    /// `read_cdef( )` (spec 5.11.56) written for the current block, whose `skip` is `skip`: at
    /// the first non-skip block of the superblock, its `cdef_idx` ([`TileEncoder::cdef_pending`])
    /// as an `L(cdef_bits)` literal, so the CDFs do not depend on it, then stored as the decoder
    /// stores it. A skip block, or a block costed without `write`, writes nothing.
    fn write_cdef(&mut self, skip: bool, write: bool) {
        if skip || !write {
            return;
        }
        let Some(v) = self.cdef_pending.take() else {
            return;
        };
        let at = (self.mi_row & !15) * self.fs.mi_cols + (self.mi_col & !15);
        if let Some(e) = self.fs.cdef_idx.get_mut(at) {
            *e = v;
            self.enc.literal(u32::from(self.fh.cdef_bits), v as u32);
        }
    }

    /// The rest of spec 5.11.5 `decode_block( )` for the inter decision `d` at the block
    /// `code_block` set up: the symbols of `inter_frame_mode_info( )` (5.11.18) that this frame
    /// has, each with the context the decoder derives: `skip_mode` (5.11.10) where the frame
    /// and the block size code it ([`TileEncoder::skip_mode_ctx`]); for skip mode nothing else,
    /// else `skip` (5.11.11; the frame has no segmentation, delta q or delta lf), `cdef_idx` at
    /// the first non-skip block of the superblock ([`TileEncoder::write_cdef`]), `is_inter` 1
    /// (5.11.20), then [`write_inter_block_mode_info`] (with `interp_filter` where the frame is
    /// `SWITCHABLE` and the block codes it, counted in `filter_counts` when written). Nothing
    /// else of the mode info is coded: no interintra, motion mode or compound type (all off).
    /// Then `read_block_tx_size( )` (5.11.16): where `read_var_tx_size( )` reads
    /// `txfm_split` (a non-skip block, [`codes_txfm_split`]), every node above the depth `tx.0`
    /// split ([`TileEncoder::var_tx`]), else the largest transform; the prediction (5.11.33,
    /// [`TileEncoder::predict_inter_block`]); and the residual with the luma types `tx.1` in
    /// the order of `transform_tree( )`, none for `skip`. The frame state takes what the
    /// decoder stores for the block. With `write` the symbols are written and the RD cost is
    /// added to `rd_cost`. Returns the RD cost. With `reuse` (`Prune::REUSE`, exact) the
    /// prediction is the one a trial of the inter search kept in that slot
    /// ([`TileEncoder::pred_slot`]): it depends only on the block's references, vectors and
    /// filter, and the slots hold `EIGHTTAP` predictions only (a candidate whose filter the
    /// search changed has no slot).
    ///
    /// # Errors
    /// `Invalid` for a decision the syntax cannot code (skip mode where the block codes no
    /// `skip_mode`, or other than `NEAREST_NEARESTMV` on `SkipModeFrame` with the stack's
    /// vectors, `skip` and `EIGHTTAP`), a reference without the plane or a missing scratch;
    /// `AllocLimit` / `OutOfMemory` from the output buffer.
    fn code_inter(
        &mut self,
        d: InterDec,
        tx: InterTx,
        write: bool,
        reuse: Option<usize>,
    ) -> Result<u64, Error> {
        let (r, c, size) = (self.mi_row, self.mi_col, self.mi_size);
        let (avail_u, avail_l) = (self.avail_u, self.avail_l);
        let n = ctx::RefNeighbours::new(self.fs, r, c, avail_u, avail_l);
        let skip_ctx = ctx::skip_ctx(self.fs, r, c, avail_u, avail_l);
        let is_inter_ctx = ctx::is_inter_ctx(&n);
        let st = self.mv_stack(d.ref_frame);
        if write
            && self.fh.use_ref_frame_mvs
            && let Some(a) = self.mfmv_counts.and_then(|c| c.get(1))
        {
            let bare = self.stack_in(d.ref_frame, &[]);
            if st.mv[..st.num] != bare.mv[..bare.num] {
                a.fetch_add(1, Ordering::Relaxed);
            }
        }
        let bad = Error::Invalid("skip mode decision the frame cannot code");
        // read_skip_mode( ).
        let mut rate = match self.skip_mode_ctx() {
            Some(k) => {
                let s = usize::from(d.skip_mode);
                self.twin(write, |enc, cdf| {
                    put(enc, write, s, &mut cdf.skip_mode_cdf[k])
                })
            }
            None if d.skip_mode => return Err(bad),
            None => 0,
        };
        if d.skip_mode {
            // Skip mode implies the rest: `skip`, `is_inter`, `SkipModeFrame`,
            // `NEAREST_NEARESTMV` with `RefMvIdx` 0, and no `cdef_idx` (a skip block).
            let pair = self.fh.skip_mode_frame.map(|f| f.min(ALTREF_FRAME) as i8);
            let [a, b] = st.mv[0];
            let mv = [narrow_mv(a)?, narrow_mv(b)?];
            if d.ref_frame != pair
                || usize::from(d.mode) != NEAREST_NEARESTMV
                || d.ref_mv_idx != 0
                || d.mv != mv
                || !d.skip
                || d.filter != EIGHTTAP
            {
                return Err(bad);
            }
        } else {
            let skip = usize::from(d.skip);
            rate += self.twin(write, |enc, cdf| {
                put(enc, write, skip, &mut cdf.skip_cdf[skip_ctx])
            });
            self.write_cdef(d.skip, write);
            let k = filter_ctx(self, &n, d.ref_frame);
            let (fh, b) = (self.fh, (&n, &st, size));
            rate += self.twin(write, |enc, cdf| {
                let rate = put(enc, write, 1, &mut cdf.is_inter_cdf[is_inter_ctx]);
                let mode_info = write_inter_block_mode_info(enc, write, cdf, fh, b, &d, k);
                mode_info.map(|r| rate + r)
            })?;
            let f = usize::from(d.filter);
            if write
                && codes_interp_filter(self.fh, size, &d)
                && let Some(a) = self.filter_counts.and_then(|c| c.get(f))
            {
                a.fetch_add(1, Ordering::Relaxed);
            }
        }

        // read_block_tx_size( ) (no block is lossless, `base_q_idx` is never 0): where
        // read_var_tx_size( ) reads `txfm_split`, the leaves of the depth `tx.0` (uniform over
        // the block); else the largest transform.
        let coded = !d.skip && codes_txfm_split(self.fh, size);
        let depth = if coded {
            tx.0.min(MAX_TX_DEPTH[size]).min(MAX_VARTX_DEPTH)
        } else {
            0
        };
        self.tx_size = txfm::tx_size_at(size, depth);
        self.tx_types = tx.1;
        if coded {
            rate = rate.saturating_add(self.var_tx(depth, write));
        }

        // What the decoder stores for the block before compute_prediction( ), which reads it.
        self.set_inter_arrays(&d);
        match reuse {
            Some(k) if self.inter_saved.is_some() => self.pred_slot(k, true),
            _ => self.predict_inter_block()?,
        }

        // residual( ) (spec 5.11.34, one 64x64 chunk): the transform blocks over the
        // prediction, or for `skip` only their squared error, `LoopfilterTxSizes` and
        // `BlockDecoded`, with the coefficient contexts over the block cleared.
        self.is_inter = true;
        self.skip = d.skip;
        let planes = if self.has_chroma { 3 } else { 1 };
        let mut sse = 0u64;
        for plane in 0..planes {
            let (s, bits) = self.plane_pass(plane, mode::DC, write, false)?;
            sse = sse.saturating_add(s);
            rate = rate.saturating_add(bits);
        }
        if d.skip {
            self.reset_block_context();
        }

        // What the decoder stores for the block after residual( ). `SegmentIds`,
        // `PaletteSizes` and `DeltaLFs` stay 0, as the frame state starts; `TxTypes` was stored
        // by each luma transform block (`code_residual`). `TxSizes` and `InterTxSizes` take the
        // leaf size (uniform, so the last leaf's), or for `skip` the largest transform.
        let (mi_rows, mi_cols) = (self.fs.mi_rows, self.fs.mi_cols);
        let rows = NUM_4X4_BLOCKS_HIGH[size].min(mi_rows.saturating_sub(r));
        let cols = NUM_4X4_BLOCKS_WIDE[size].min(mi_cols.saturating_sub(c));
        let tx = self.tx_size as u8;
        let fs = &mut *self.fs;
        fill_rows(&mut fs.is_inters, mi_cols, r, c, rows, cols, true);
        fill_rows(&mut fs.skip_modes, mi_cols, r, c, rows, cols, d.skip_mode);
        fill_rows(&mut fs.skips, mi_cols, r, c, rows, cols, d.skip);
        fill_rows(&mut fs.tx_sizes, mi_cols, r, c, rows, cols, tx);
        fill_rows(&mut fs.inter_tx_sizes, mi_cols, r, c, rows, cols, tx);
        fill_rows(&mut fs.mi_sizes, mi_cols, r, c, rows, cols, size as u8);
        let cost = rd_cost(sse, rate, self.lambda);
        if write {
            self.rd_cost = self.rd_cost.saturating_add(cost);
        }
        Ok(cost)
    }

    /// `read_var_tx_size( )` (spec 5.11.17) of the current block written with every node above
    /// the depth `depth` split (at most `MAX_TX_DEPTH[ MiSize ]` and `MAX_VARTX_DEPTH`): first
    /// `InterTxSizes` over the block (clipped to the frame) takes the leaf size, which is what
    /// the decoder has stored at every position a later node's context reads (the units above
    /// and left of a node inside the block are in nodes coded before it), then each
    /// `txfm_split` is costed and, with `write`, coded. Returns the rate.
    pub(crate) fn var_tx(&mut self, depth: usize, write: bool) -> u32 {
        let (r, c, size) = (self.mi_row, self.mi_col, self.mi_size);
        let mi_cols = self.fs.mi_cols;
        let rows = NUM_4X4_BLOCKS_HIGH[size].min(self.fs.mi_rows.saturating_sub(r));
        let cols = NUM_4X4_BLOCKS_WIDE[size].min(mi_cols.saturating_sub(c));
        let leaf = txfm::tx_size_at(size, depth) as u8;
        fill_rows(&mut self.fs.inter_tx_sizes, mi_cols, r, c, rows, cols, leaf);
        self.var_tx_node((r, c, MAX_TX_SIZE_RECT[size]), 0, depth, write)
    }

    /// The node (`row`, `col`, `tx_sz`) at `depth` of [`TileEncoder::var_tx`], split when
    /// `depth < split_to`: its `txfm_split` where the decoder reads one (a node inside the
    /// frame, above `TX_4X4` and `MAX_VARTX_DEPTH`), then its children in raster order.
    fn var_tx_node(
        &mut self,
        (row, col, tx_sz): (usize, usize, usize),
        depth: usize,
        split_to: usize,
        write: bool,
    ) -> u32 {
        if row >= self.fs.mi_rows
            || col >= self.fs.mi_cols
            || tx_sz == TX_4X4
            || depth == MAX_VARTX_DEPTH
        {
            return 0;
        }
        let split = depth < split_to;
        let blk = (self.mi_row, self.mi_col, self.mi_size);
        let (au, al) = (self.avail_u, self.avail_l);
        let k = txfm_split_ctx(self.fs, blk, (row, col, tx_sz), au, al);
        let s = usize::from(split);
        let mut rate = self.twin(write, |enc, cdf| {
            let row = cdf.txfm_split_cdf.get_mut(k);
            row.map_or(0, |row| put(enc, write, s, row))
        });
        if split {
            let sub = SPLIT_TX_SIZE[tx_sz];
            let (sw, sh) = (TX_WIDTH[sub] >> 2, TX_HEIGHT[sub] >> 2);
            for i in (0..TX_HEIGHT[tx_sz] >> 2).step_by(sh.max(1)) {
                for j in (0..TX_WIDTH[tx_sz] >> 2).step_by(sw.max(1)) {
                    let n = self.var_tx_node((row + i, col + j, sub), depth + 1, split_to, write);
                    rate = rate.saturating_add(n);
                }
            }
        }
        rate
    }

    /// `TxTypes[ y4 + j ][ x4 + i ] = t` over the luma transform block of size `tx_sz` at
    /// (`x4`, `y4`), as the decoder stores it for an inter block (`crate::coef`); positions
    /// outside the frame are not stored.
    pub(crate) fn set_tx_types(&mut self, x4: usize, y4: usize, tx_sz: usize, t: u8) {
        let mi_cols = self.fs.mi_cols;
        let rows = (TX_HEIGHT[tx_sz] >> 2).min(self.fs.mi_rows.saturating_sub(y4));
        let cols = (TX_WIDTH[tx_sz] >> 2).min(mi_cols.saturating_sub(x4));
        fill_rows(&mut self.fs.tx_types, mi_cols, y4, x4, rows, cols, t);
    }

    /// The `ctx` of `skip_mode` (spec 8.3.2) of the current block where `read_skip_mode( )`
    /// (5.11.10) reads it: with `skip_mode_present`, for a block whose sides are both at least
    /// 8 (segmentation is off); `None` elsewhere.
    pub(crate) fn skip_mode_ctx(&self) -> Option<usize> {
        let size = self.mi_size;
        let min4 = NUM_4X4_BLOCKS_WIDE[size].min(NUM_4X4_BLOCKS_HIGH[size]);
        if !self.fh.skip_mode_present || min4 < 2 {
            return None;
        }
        let (r, c) = (self.mi_row, self.mi_col);
        Some(ctx::skip_mode_ctx(
            &*self.fs,
            r,
            c,
            self.avail_u,
            self.avail_l,
        ))
    }

    /// The stack of `find_mv_stack( isCompound )` (spec 7.10.2) of the current block with
    /// `RefFrame` `ref_frame` (`[ 1 ]` `NONE` for one reference), from the frame state as it is.
    pub(crate) fn mv_stack(&self, ref_frame: [i8; 2]) -> MvStack {
        let field = self.fs.motion_field.as_ref();
        self.stack_in(ref_frame, field.map_or(&[][..], |m| m.v.as_slice()))
    }

    /// [`TileEncoder::mv_stack`] with the motion field `motion_field` (empty: no entry).
    fn stack_in(&self, ref_frame: [i8; 2], motion_field: &[[i16; 2]]) -> MvStack {
        let fs = &*self.fs;
        let block = Block {
            fs,
            fh: self.fh,
            rows: self.mi_row_start..self.mi_row_end,
            cols: self.mi_col_start..self.mi_col_end,
            mi_row: self.mi_row,
            mi_col: self.mi_col,
            mi_size: self.mi_size,
            ref_frame,
            motion_field,
        };
        find_mv_stack::<true>(&block)
    }

    /// The decision of `DebugHooks::inter_skip` for the current block: `skip` with `GLOBALMV`
    /// on `LAST_FRAME`.
    ///
    /// # Errors
    /// `Invalid` for a global vector out of range.
    fn global_skip(&self) -> Result<InterDec, Error> {
        let ref_frame = [LAST_FRAME as i8, NONE];
        let st = self.mv_stack(ref_frame);
        Ok(InterDec {
            ref_frame,
            mode: GLOBALMV as u8,
            ref_mv_idx: 0,
            mv: [narrow_mv(st.global_mvs[0])?, [0; 2]],
            skip: true,
            skip_mode: false,
            settled: false,
            filter: EIGHTTAP,
        })
    }

    /// Stores what the decoder stores for the inter block `d` at the current position before
    /// `compute_prediction( )`, which reads it: `YModes`, `RefFrames`, `CompGroupIdxs` (0) and
    /// `CompoundIdxs` (1), as `read_compound_type( )` leaves them without masked or distance
    /// compound, `InterpFilters` (`d.filter` in both directions) and `Mvs`.
    pub(crate) fn set_inter_arrays(&mut self, d: &InterDec) {
        let (r, c, size) = (self.mi_row, self.mi_col, self.mi_size);
        let filter = [d.filter; 2];
        let fs = &mut *self.fs;
        let mi_cols = fs.mi_cols;
        let rows = NUM_4X4_BLOCKS_HIGH[size].min(fs.mi_rows.saturating_sub(r));
        let cols = NUM_4X4_BLOCKS_WIDE[size].min(mi_cols.saturating_sub(c));
        let [ref0, ref1] = d.ref_frame;
        fill_rows(&mut fs.y_modes, mi_cols, r, c, rows, cols, d.mode);
        fill_rows(&mut fs.ref_frames0, mi_cols, r, c, rows, cols, ref0);
        fill_rows(&mut fs.ref_frames1, mi_cols, r, c, rows, cols, ref1);
        fill_rows(&mut fs.comp_group_idxs, mi_cols, r, c, rows, cols, false);
        fill_rows(&mut fs.compound_idxs, mi_cols, r, c, rows, cols, true);
        fill_rows(&mut fs.interp_filters, mi_cols, r, c, rows, cols, filter);
        fill_rows(&mut fs.mvs, mi_cols, r, c, rows, cols, d.mv);
    }

    /// Copies the coefficient contexts (`AboveLevelContext`, `AboveDcContext`,
    /// `LeftLevelContext`, `LeftDcContext`, at most 16 entries each) of every plane over the
    /// current block into `saved` or, with `restore`, back from it.
    fn block_coef_ctx(&mut self, saved: &mut [[[u8; 16]; 4]; 3], restore: bool) {
        let planes = if self.has_chroma { 3 } else { 1 };
        for (plane, s) in saved.iter_mut().enumerate().take(planes) {
            let (sub_x, sub_y) = self.plane_subsampling(plane);
            let plane_sz = SUBSAMPLED_SIZE[self.mi_size][sub_x][sub_y];
            let (x4, y4) = (self.mi_col >> sub_x, self.mi_row >> sub_y);
            let w4 = NUM_4X4_BLOCKS_WIDE[plane_sz].min(16);
            let h4 = NUM_4X4_BLOCKS_HIGH[plane_sz].min(16);
            let spans = [(x4, w4), (x4, w4), (y4, h4), (y4, h4)];
            let arrays = [
                &mut self.above_level_context[plane],
                &mut self.above_dc_context[plane],
                &mut self.left_level_context[plane],
                &mut self.left_dc_context[plane],
            ];
            for ((v, s), (start, n)) in arrays.into_iter().zip(s.iter_mut()).zip(spans) {
                let end = (start + n).min(v.len());
                if let Some(v) = v.get_mut(start..end) {
                    if restore {
                        v.copy_from_slice(&s[..v.len()]);
                    } else {
                        s[..v.len()].copy_from_slice(v);
                    }
                }
            }
        }
    }

    /// `reset_block_context( )` (spec 5.11.5) of a skip block: the coefficient contexts over
    /// the current block are 0.
    fn reset_block_context(&mut self) {
        fn zero(v: &mut [u8], start: usize, end: usize) {
            if let Some(s) = v.get_mut(start..end.min(v.len())) {
                s.fill(0);
            }
        }
        let (r, c, size) = (self.mi_row, self.mi_col, self.mi_size);
        let (bw4, bh4) = (NUM_4X4_BLOCKS_WIDE[size], NUM_4X4_BLOCKS_HIGH[size]);
        let planes = if self.has_chroma { 3 } else { 1 };
        for plane in 0..planes {
            let (sub_x, sub_y) = self.plane_subsampling(plane);
            let (c0, c1) = (c >> sub_x, (c + bw4) >> sub_x);
            let (r0, r1) = (r >> sub_y, (r + bh4) >> sub_y);
            zero(&mut self.above_level_context[plane], c0, c1);
            zero(&mut self.above_dc_context[plane], c0, c1);
            zero(&mut self.left_level_context[plane], r0, r1);
            zero(&mut self.left_dc_context[plane], r0, r1);
        }
    }

    /// `compute_prediction( )` (spec 5.11.33) of the current inter block into `CurrFrame`, with
    /// one reference or an average compound pair and no warp, OBMC or inter-intra: each plane
    /// block in the parts of [`pred_parts`] (the sub-8x8 chroma rule), each part with the
    /// references, the vectors and the filters stored at its `candRow`, `candCol`. A compound
    /// part predicts each reference with the compound rounding into its own half of the
    /// scratch and averages them (`mc::compound`, `COMPOUND_AVERAGE`) before the `Clip1`. The
    /// block's own `RefFrames`, `Mvs` and `InterpFilters` must be stored first, as the decoder
    /// stores them before it predicts.
    ///
    /// # Errors
    /// `Invalid` for a chroma block size that is `BLOCK_INVALID`, a reference without the plane
    /// or a missing scratch.
    pub(crate) fn predict_inter_block(&mut self) -> Result<(), Error> {
        self.predict_inter(0..3)
    }

    /// [`TileEncoder::predict_inter_block`], of the planes in `planes` only: the luma for the
    /// filter screen of `crate::enc::inter`, the luma then the chroma for its first trial pass.
    ///
    /// # Errors
    /// As [`TileEncoder::predict_inter_block`].
    pub(crate) fn predict_inter(&mut self, planes: Range<usize>) -> Result<(), Error> {
        let (r, c, size) = (self.mi_row, self.mi_col, self.mi_size);
        let simd = self.simd;
        let bit_depth = u32::from(self.seq.bit_depth);
        let missing = Error::Invalid("inter prediction scratch missing");
        let end = planes.end.min(if self.has_chroma { 3 } else { 1 });
        for plane in planes.start..end {
            let (sub_x, sub_y) = self.plane_subsampling(plane);
            let plane_sz = SUBSAMPLED_SIZE[size][sub_x][sub_y];
            if plane_sz >= BLOCK_SIZES {
                return Err(Error::Invalid("invalid chroma block size"));
            }
            let w = 4 * NUM_4X4_BLOCKS_WIDE[plane_sz];
            let h = 4 * NUM_4X4_BLOCKS_HIGH[plane_sz];
            let (x, y) = ((c >> sub_x) * MI_SIZE, (r >> sub_y) * MI_SIZE);
            let (cand, (pw, ph)) = pred_parts::<true>(self.fs, (r, c, size), (sub_x, sub_y));
            // The parts are at least 2 x 2 samples: the smallest block is 4 x 4 luma samples.
            for (i, py) in (0..h).step_by(ph.max(1)).enumerate() {
                for (j, px) in (0..w).step_by(pw.max(1)).enumerate() {
                    let fs = &*self.fs;
                    let idx = (cand.0 + i) * fs.mi_cols + cand.1 + j;
                    let mvs = fs.mvs.get(idx).copied().unwrap_or_default();
                    let refs = [fs.ref_frame(idx, 0), fs.ref_frame(idx, 1)];
                    let is_compound = refs[1] > INTRA_FRAME as i8;
                    let (p0, rest) = self
                        .inter_pred
                        .as_mut()
                        .and_then(|s| s.split_at_mut_checked(PRED_LEN))
                        .ok_or(missing)?;
                    let (p1, tmp) = rest.split_at_mut_checked(PRED_LEN).ok_or(missing)?;
                    let round = rounding(bit_depth, is_compound);
                    // A part of a smaller block (sub8x8 chroma) shares nothing.
                    let mut sums = self.inter_sums.as_mut().filter(|_| (pw, ph) == (w, h));
                    let b = PlaneBlock {
                        fs,
                        fh: self.fh,
                        plane,
                        sub: (sub_x, sub_y),
                        // The position in the frame, (x, y) in this state's planes.
                        pos: (
                            x + px + ((fs.mi_col0 * MI_SIZE) >> sub_x),
                            y + py + ((fs.mi_row0 * MI_SIZE) >> sub_y),
                        ),
                        size: (pw, ph),
                        filter: fs.interp_filters.get(idx).copied().unwrap_or_default(),
                        round,
                        intrabc: false,
                    };
                    predict_list(sums.as_deref_mut(), &b, refs[0], mvs[0], p0, tmp, simd)?;
                    if is_compound {
                        predict_list(sums, &b, refs[1], mvs[1], p1, tmp, simd)?;
                        let n = pw.saturating_mul(ph);
                        let (Some(a0), Some(a1)) = (p0.get_mut(..n), p1.get(..n)) else {
                            return Err(missing);
                        };
                        compound::<true>(a0, a1, None, round.post_round);
                    }
                    let dst = self.fs.curr_frame.get_mut(plane).ok_or(missing)?;
                    let at = (x + px, y + py);
                    put_pred::<true>(&mut dst.px, dst.stride, at, (pw, ph), p0, bit_depth);
                }
            }
        }
        Ok(())
    }

    /// `(subX, subY)` of `plane`.
    fn plane_subsampling(&self, plane: usize) -> (usize, usize) {
        if plane > 0 {
            (self.fs.subsampling_x, self.fs.subsampling_y)
        } else {
            (0, 0)
        }
    }

    /// The transform blocks of `plane` of the current block in the decoder's order (spec 5.11.34
    /// `residual( )`, one 64x64 chunk), with the prediction `m`: each is predicted, transformed,
    /// quantized and reconstructed into `CurrFrame` ([`TileEncoder::transform_block`]). With
    /// `write` the levels are coded, else only costed. With `trial` (a candidate of the mode or
    /// transform search) the above / left contexts and `BlockDecoded` the pass changes are put
    /// back after it, so each candidate sees what the coded block will. Returns the sum of
    /// squared errors against the source inside the image and the rate of the coefficients in
    /// 1/512 bit.
    ///
    /// # Errors
    /// `AllocLimit` / `OutOfMemory` from the output buffer, `Invalid` from `write_coeffs`.
    pub(crate) fn plane_pass(
        &mut self,
        plane: usize,
        m: PlaneMode,
        write: bool,
        trial: bool,
    ) -> Result<(u64, u32), Error> {
        let (sub_x, sub_y) = self.plane_subsampling(plane);
        let tx_sz = ctx::get_tx_size(self.mi_size, plane, self.tx_size, sub_x, sub_y);
        let step_x = TX_WIDTH[tx_sz] >> 2;
        let step_y = TX_HEIGHT[tx_sz] >> 2;
        let plane_sz = SUBSAMPLED_SIZE[self.mi_size][sub_x][sub_y];
        let num4x4_w = NUM_4X4_BLOCKS_WIDE[plane_sz];
        let num4x4_h = NUM_4X4_BLOCKS_HIGH[plane_sz];
        let base_x = (self.mi_col >> sub_x) * MI_SIZE;
        let base_y = (self.mi_row >> sub_y) * MI_SIZE;
        // The context entries over the block: (x4, w4) above, (y4, h4) left, at most 16.
        let spans = [
            (base_x >> 2, num4x4_w.min(16)),
            (base_x >> 2, num4x4_w.min(16)),
            (base_y >> 2, num4x4_h.min(16)),
            (base_y >> 2, num4x4_h.min(16)),
        ];
        let mut saved = [[0u8; 16]; 4];
        if trial {
            let arrays = [
                &self.above_level_context[plane],
                &self.above_dc_context[plane],
                &self.left_level_context[plane],
                &self.left_dc_context[plane],
            ];
            for ((v, s), (start, n)) in arrays.into_iter().zip(&mut saved).zip(spans) {
                let src = v.get(start..(start + n).min(v.len())).unwrap_or_default();
                s[..src.len()].copy_from_slice(src);
            }
        }
        let (mut sse, mut rate) = (0u64, 0u32);
        if plane == 0 && self.is_inter {
            // The luma of an inter block goes in the order of `transform_tree( )` (5.11.36).
            let mut order = [(0, 0); MAX_TX_BLOCKS];
            let n = txfm::tree_order((num4x4_w, num4x4_h), (step_x, step_y), &mut order);
            for (k, &(x, y)) in order.iter().take(n).enumerate() {
                let (s, bits) =
                    self.transform_block(plane, base_x, base_y, tx_sz, (x, y, k), m, write)?;
                sse = sse.saturating_add(s);
                rate = rate.saturating_add(bits);
            }
        } else {
            let mut k = 0;
            for y in (0..num4x4_h).step_by(step_y) {
                for x in (0..num4x4_w).step_by(step_x) {
                    let (s, bits) =
                        self.transform_block(plane, base_x, base_y, tx_sz, (x, y, k), m, write)?;
                    sse = sse.saturating_add(s);
                    rate = rate.saturating_add(bits);
                    k += 1;
                }
            }
        }
        if trial {
            let post = [
                &self.above_level_context[plane],
                &self.above_dc_context[plane],
                &self.left_level_context[plane],
                &self.left_dc_context[plane],
            ];
            for ((v, s), (start, n)) in post.into_iter().zip(&mut self.trial_ctx).zip(spans) {
                let src = v.get(start..(start + n).min(v.len())).unwrap_or_default();
                s[..src.len()].copy_from_slice(src);
            }
            let arrays = [
                &mut self.above_level_context[plane],
                &mut self.above_dc_context[plane],
                &mut self.left_level_context[plane],
                &mut self.left_dc_context[plane],
            ];
            for ((v, s), (start, n)) in arrays.into_iter().zip(&saved).zip(spans) {
                let end = (start + n).min(v.len());
                if let Some(dst) = v.get_mut(start..end) {
                    dst.copy_from_slice(&s[..dst.len()]);
                }
            }
            // The block's transform blocks were not decoded before the trial.
            for y in (0..num4x4_h).step_by(step_y) {
                for x in (0..num4x4_w).step_by(step_x) {
                    let sb = ctx::sub_block_mi(
                        base_x + 4 * x,
                        base_y + 4 * y,
                        sub_x,
                        sub_y,
                        self.seq.use_128x128_superblock,
                    );
                    ctx::set_tx_block_decoded(&mut self.block_decoded, plane, sb, tx_sz, false);
                }
            }
        }
        Ok((sse, rate))
    }

    /// Whether the search codes each block's winner once more with RDOQ ([`RDOQ_FINAL`] at
    /// `Slow` and `Default`; not with `RDOQ_SEARCH`, where every search call has it).
    pub(crate) fn rdoq_final(&self) -> bool {
        RDOQ_FINAL && !RDOQ_SEARCH && matches!(self.speed, Speed::Slow | Speed::Default)
    }

    /// Leaves the state a non-trial `plane_pass` of `plane` (with `write` off) would leave after
    /// a trial of it: the context entries `post` (a `trial_ctx` the trial left) and
    /// `BlockDecoded` set for the transform blocks `transform_block` does not skip. The trial
    /// put both back; with the CDFs frozen the pass would rebuild exactly these. Samples and
    /// `LoopfilterTxSizes` are not touched (see `save_px`).
    pub(crate) fn keep_trial(&mut self, plane: usize, post: &[[u8; 16]; 4]) {
        let (sub_x, sub_y) = self.plane_subsampling(plane);
        let tx_sz = ctx::get_tx_size(self.mi_size, plane, self.tx_size, sub_x, sub_y);
        let step_x = TX_WIDTH[tx_sz] >> 2;
        let step_y = TX_HEIGHT[tx_sz] >> 2;
        let plane_sz = SUBSAMPLED_SIZE[self.mi_size][sub_x][sub_y];
        let num4x4_w = NUM_4X4_BLOCKS_WIDE[plane_sz];
        let num4x4_h = NUM_4X4_BLOCKS_HIGH[plane_sz];
        let base_x = (self.mi_col >> sub_x) * MI_SIZE;
        let base_y = (self.mi_row >> sub_y) * MI_SIZE;
        let spans = [
            (base_x >> 2, num4x4_w.min(16)),
            (base_x >> 2, num4x4_w.min(16)),
            (base_y >> 2, num4x4_h.min(16)),
            (base_y >> 2, num4x4_h.min(16)),
        ];
        let arrays = [
            &mut self.above_level_context[plane],
            &mut self.above_dc_context[plane],
            &mut self.left_level_context[plane],
            &mut self.left_dc_context[plane],
        ];
        for ((v, s), (start, n)) in arrays.into_iter().zip(post).zip(spans) {
            let end = (start + n).min(v.len());
            if let Some(dst) = v.get_mut(start..end) {
                dst.copy_from_slice(&s[..dst.len()]);
            }
        }
        let max_x = (self.fs.mi_cols * MI_SIZE) >> sub_x;
        let max_y = (self.fs.mi_rows * MI_SIZE) >> sub_y;
        for y in (0..num4x4_h).step_by(step_y) {
            for x in (0..num4x4_w).step_by(step_x) {
                // The test of `transform_block`: a block outside the frame is skipped.
                if base_x + 4 * x >= max_x || base_y + 4 * y >= max_y {
                    continue;
                }
                let sb = ctx::sub_block_mi(
                    base_x + 4 * x,
                    base_y + 4 * y,
                    sub_x,
                    sub_y,
                    self.seq.use_128x128_superblock,
                );
                ctx::set_tx_block_decoded(&mut self.block_decoded, plane, sb, tx_sz, true);
            }
        }
    }

    /// The (start, stride), width and rows of the samples of `plane` over the current block's
    /// area, inside the plane's buffer (`plane_pass` writes only there).
    fn block_px_area(&self, plane: usize) -> ((usize, usize), usize, usize) {
        let (sub_x, sub_y) = self.plane_subsampling(plane);
        let Some(p) = self.fs.curr_frame.get(plane) else {
            return ((0, 0), 0, 0);
        };
        let plane_sz = SUBSAMPLED_SIZE[self.mi_size][sub_x][sub_y];
        let x0 = (self.mi_col >> sub_x) * MI_SIZE;
        let y0 = (self.mi_row >> sub_y) * MI_SIZE;
        let w = (NUM_4X4_BLOCKS_WIDE[plane_sz].min(16) * 4).min(p.stride.saturating_sub(x0));
        let rows = (NUM_4X4_BLOCKS_HIGH[plane_sz].min(16) * 4)
            .min((p.px.len() / p.stride.max(1)).saturating_sub(y0));
        ((y0 * p.stride + x0, p.stride), w, rows)
    }

    /// Keeps what the luma trial `plane_pass` just ran left, with its result `res`, as the
    /// winner (`None`: no winner).
    pub(crate) fn keep_luma_win(&mut self, res: Option<(u64, u32)>) {
        self.rd.win_res = res;
        if res.is_some() {
            self.rd.win_ctx = self.trial_ctx;
            let (at, w, rows) = self.block_px_area(0);
            if let Some(p) = self.fs.curr_frame.first() {
                copy_rect(&mut self.rd.win_px, (0, w), &p.px, at, (w, rows));
            }
        }
    }

    /// Takes the kept winner, if any: puts its samples, contexts and `BlockDecoded` in place
    /// ([`TileEncoder::keep_trial`]) and returns its (squared error, rate). `tx_size` must be
    /// the trial's.
    pub(crate) fn take_luma_win(&mut self) -> Option<(u64, u32)> {
        let res = self.rd.win_res.take()?;
        let (at, w, rows) = self.block_px_area(0);
        if let Some(p) = self.fs.curr_frame.first_mut() {
            copy_rect(&mut p.px, at, &self.rd.win_px, (0, w), (w, rows));
        }
        let ctx = self.rd.win_ctx;
        self.keep_trial(0, &ctx);
        Some(res)
    }

    /// Copies the samples of `plane` over the current block's area (at most 64x64) into `buf`.
    pub(crate) fn save_px(&self, plane: usize, buf: &mut [u16; 4096]) {
        let (at, w, rows) = self.block_px_area(plane);
        if let Some(p) = self.fs.curr_frame.get(plane) {
            copy_rect(buf, (0, w), &p.px, at, (w, rows));
        }
    }

    /// Puts back what `save_px` copied.
    pub(crate) fn load_px(&mut self, plane: usize, buf: &[u16; 4096]) {
        let (at, w, rows) = self.block_px_area(plane);
        if let Some(p) = self.fs.curr_frame.get_mut(plane) {
            copy_rect(&mut p.px, at, buf, (0, w), (w, rows));
        }
    }

    /// `Prune::REUSE`: copies the samples of every plane of the current block (at most 64x64
    /// each) from `CurrFrame` into slot `k` of `inter_saved` or, with `load`, back. The areas are
    /// those [`TileEncoder::predict_inter_block`] writes: `CurrFrame` is a whole number of
    /// superblocks, so every block is inside it.
    pub(crate) fn pred_slot(&mut self, k: usize, load: bool) {
        let planes = if self.has_chroma { 3 } else { 1 };
        for plane in 0..planes {
            let (at, w, rows) = self.block_px_area(plane);
            let start = k.checked_mul(3).and_then(|s| s.checked_add(plane));
            let start = start.and_then(|s| s.checked_mul(4096));
            let range = start.zip(start.and_then(|s| s.checked_add(4096)));
            let saved = self.inter_saved.as_mut();
            let slot = saved.zip(range).and_then(|(v, (s, e))| v.get_mut(s..e));
            let (Some(buf), Some(p)) = (slot, self.fs.curr_frame.get_mut(plane)) else {
                continue;
            };
            if load {
                copy_rect(&mut p.px, at, buf, (0, w), (w, rows));
            } else {
                copy_rect(buf, (0, w), &p.px, at, (w, rows));
            }
        }
    }

    /// Spec 5.11.35 `transform_block( plane, baseX, baseY, txSz, x, y )`: the prediction `m`
    /// ([`TileEncoder::predict`]; an inter block has its prediction in place), then the
    /// residual ([`TileEncoder::code_residual`]; none for a skip block), coded when `write`.
    /// `k` counts the transform blocks of the plane in coding order: a luma one takes its type
    /// from `tx_types[ k ]`, or searches it into there with `search_tx_types`. Returns the
    /// squared error and the coefficient rate (0 for a transform block outside the frame).
    ///
    /// # Errors
    /// `AllocLimit` / `OutOfMemory` from the output buffer, `Invalid` from `write_coeffs`.
    fn transform_block(
        &mut self,
        plane: usize,
        base_x: usize,
        base_y: usize,
        tx_sz: usize,
        (x, y, k): (usize, usize, usize),
        m: PlaneMode,
        write: bool,
    ) -> Result<(u64, u32), Error> {
        let start_x = base_x + 4 * x;
        let start_y = base_y + 4 * y;
        let (sub_x, sub_y) = self.plane_subsampling(plane);
        let max_x = (self.fs.mi_cols * MI_SIZE) >> sub_x;
        let max_y = (self.fs.mi_rows * MI_SIZE) >> sub_y;
        if start_x >= max_x || start_y >= max_y {
            return Ok((0, 0));
        }
        // An inter block is predicted already ([`TileEncoder::predict_inter_block`]).
        let sb = if self.is_inter {
            let sb128 = self.seq.use_128x128_superblock;
            ctx::sub_block_mi(start_x, start_y, sub_x, sub_y, sb128)
        } else {
            let sb = self.predict(plane, start_x, start_y, tx_sz, x > 0, y > 0, m);
            if plane == 0 {
                self.max_luma_w = start_x + TX_WIDTH[tx_sz];
                self.max_luma_h = start_y + TX_HEIGHT[tx_sz];
            }
            sb
        };
        // A searched type (with `search_tx_types`, so `write` is off) comes with the winner's
        // result, and its reconstruction and contexts are already in place.
        let mut searched = None;
        let luma_tx_type = if plane > 0 {
            DCT_DCT
        } else if self.search_tx_types {
            let found = txfm::search_type(self, start_x, start_y, tx_sz, m.mode)?;
            let t = found.map_or(DCT_DCT, |(t, _, _)| t);
            searched = found.map(|(_, sse, rate)| (sse, rate));
            if let Some(v) = self.tx_types.get_mut(k) {
                *v = t as u8;
            }
            t
        } else {
            self.tx_types.get(k).map_or(DCT_DCT, |&t| usize::from(t))
        };
        let r = if self.skip {
            let (w, h) = (TX_WIDTH[tx_sz], TX_HEIGHT[tx_sz]);
            (self.sse(plane, start_x, start_y, w, h), 0)
        } else if let Some(r) = searched {
            r
        } else {
            let tx_type = ctx::compute_tx_type(
                self.fs,
                plane,
                tx_sz,
                start_x >> 2,
                start_y >> 2,
                luma_tx_type,
                self.mi_row,
                self.mi_col,
                m.mode,
                self.is_inter,
                false,
                self.fh.reduced_tx_set,
            );
            self.code_residual(plane, start_x, start_y, tx_sz, tx_type, m.mode, write)?
        };
        // `LoopfilterTxSizes`, as the decoder's `transform_block` stores it (a trial writes it
        // too; the coded blocks write the superblock's area again).
        let mi_cols = self.fs.mi_cols;
        let (r0, c0) = (start_y >> 2, start_x >> 2);
        let rows = (TX_HEIGHT[tx_sz] >> 2).min(self.fs.mi_rows.saturating_sub(r0));
        let cols = (TX_WIDTH[tx_sz] >> 2).min(mi_cols.saturating_sub(c0));
        fill_rows(
            &mut self.fs.loopfilter_tx_sizes[plane],
            mi_cols,
            r0,
            c0,
            rows,
            cols,
            tx_sz as u8,
        );
        // Set in a trial too, for the next transform blocks of the block; plane_pass clears
        // them after it.
        ctx::set_tx_block_decoded(&mut self.block_decoded, plane, sb, tx_sz, true);
        Ok(r)
    }

    /// The intra prediction of spec 5.11.35 for the transform block of size `tx_sz` at
    /// (`start_x`, `start_y`) of `plane` with `m` (`DC_PRED` then CFL for `UV_CFL_PRED`), into
    /// `CurrFrame`, by the decoder's `crate::predict`. `inner_x` / `inner_y`: not the first
    /// transform block column / row of the block. Returns `subBlockMiRow` and `subBlockMiCol`.
    fn predict(
        &mut self,
        plane: usize,
        start_x: usize,
        start_y: usize,
        tx_sz: usize,
        inner_x: bool,
        inner_y: bool,
        m: PlaneMode,
    ) -> (i32, i32) {
        let (sub_x, sub_y) = self.plane_subsampling(plane);
        let max_x = (self.fs.mi_cols * MI_SIZE) >> sub_x;
        let max_y = (self.fs.mi_rows * MI_SIZE) >> sub_y;
        let (avail_l, avail_u) = if plane == 0 {
            (self.avail_l, self.avail_u)
        } else {
            (self.avail_l_chroma, self.avail_u_chroma)
        };
        let is_cfl = plane > 0 && m.mode == UV_CFL_PRED;
        let pred_mode = if is_cfl { DC_PRED } else { m.mode };
        // Only the directional modes read haveAboveRt, haveBelowLft and the filter type.
        let dir = mode::is_directional(pred_mode);
        let sb = ctx::sub_block_mi(
            start_x,
            start_y,
            sub_x,
            sub_y,
            self.seq.use_128x128_superblock,
        );
        let edges = IntraEdges {
            have_left: avail_l || inner_x,
            have_above: avail_u || inner_y,
            have_above_right: dir && ctx::have_above_right(&self.block_decoded, plane, sb, tx_sz),
            have_below_left: dir && ctx::have_below_left(&self.block_decoded, plane, sb, tx_sz),
        };
        let bit_depth = u32::from(self.seq.bit_depth);
        let params = IntraParams {
            mode: pred_mode,
            angle_delta: m.angle_delta,
            log2w: TX_WIDTH_LOG2[tx_sz],
            log2h: TX_HEIGHT_LOG2[tx_sz],
            use_filter_intra: false,
            filter_intra_mode: 0,
            enable_intra_edge_filter: self.seq.enable_intra_edge_filter,
            smooth_neighbor: dir
                && self.seq.enable_intra_edge_filter
                && ctx::get_filter_type(self.fs, plane, self.mi_row, self.mi_col, avail_u, avail_l),
            max_x: max_x - 1,
            max_y: max_y - 1,
            bit_depth,
        };
        let fp = &mut self.fs.curr_frame[plane];
        predict_intra_simd(
            crate::simd::best(),
            &mut fp.px,
            fp.stride,
            start_x,
            start_y,
            edges,
            &params,
            &mut self.itx.edges,
        );
        if is_cfl {
            let (luma, chroma) = self.fs.curr_frame.split_at_mut(1);
            let (luma, chroma) = (&luma[0], &mut chroma[plane - 1]);
            predict_cfl(
                &mut chroma.px,
                chroma.stride,
                &luma.px,
                luma.stride,
                start_x,
                start_y,
                TX_WIDTH[tx_sz],
                TX_HEIGHT[tx_sz],
                sub_x != 0,
                sub_y != 0,
                self.max_luma_w,
                self.max_luma_h,
                m.cfl_alpha,
                bit_depth,
                &mut self.itx.ac,
            );
        }
        sb
    }

    /// The luma prediction of `m` for the current block, whose luma is one transform block (a
    /// test hook of the mode search): predicted into `CurrFrame` and copied out.
    #[cfg(test)]
    pub(crate) fn predict_luma(&mut self, m: PlaneMode) -> Vec<u16> {
        let (x, y) = (self.mi_col * MI_SIZE, self.mi_row * MI_SIZE);
        self.predict(0, x, y, self.tx_size, false, false, m);
        let fp = &self.fs.curr_frame[0];
        (0..TX_HEIGHT[self.tx_size])
            .flat_map(|i| {
                let row = (y + i) * fp.stride + x;
                fp.px[row..row + TX_WIDTH[self.tx_size]].to_vec()
            })
            .collect()
    }

    /// The ranking score of `m` for `plane` of the current block, whose `plane` must be one
    /// transform block: its prediction into `CurrFrame` (as the first transform block of a
    /// trial predicts it), then [`crate::simd::satd::satd`] of the source minus it. Changes no
    /// context.
    ///
    /// # Errors
    /// `Invalid` for a transform block above 64x64.
    pub(crate) fn pred_satd(&mut self, plane: usize, m: PlaneMode) -> Result<u64, Error> {
        let (sub_x, sub_y) = self.plane_subsampling(plane);
        let tx_sz = ctx::get_tx_size(self.mi_size, plane, self.tx_size, sub_x, sub_y);
        let (x, y) = (
            (self.mi_col >> sub_x) * MI_SIZE,
            (self.mi_row >> sub_y) * MI_SIZE,
        );
        self.predict(plane, x, y, tx_sz, false, false, m);
        self.resid_satd(plane, (x, y), (TX_WIDTH[tx_sz], TX_HEIGHT[tx_sz]))
    }

    /// `Prune::INTRA`: [`crate::simd::satd::satd`] of the source minus `CurrFrame` over the luma
    /// of the current block (at most 64x64), the inter prediction in place.
    ///
    /// # Errors
    /// `Invalid` for a block above 64x64.
    pub(crate) fn luma_satd(&mut self) -> Result<u64, Error> {
        let (w, h) = (
            4 * NUM_4X4_BLOCKS_WIDE[self.mi_size],
            4 * NUM_4X4_BLOCKS_HIGH[self.mi_size],
        );
        self.resid_satd(0, (self.mi_col * MI_SIZE, self.mi_row * MI_SIZE), (w, h))
    }

    /// [`crate::simd::satd::satd`] of the source minus `CurrFrame` over the `w` x `h` block at
    /// (`x`, `y`) of `plane`: subtracted inside the kernel for a block inside the image, else
    /// through [`TileEncoder::load_residual`].
    ///
    /// # Errors
    /// `Invalid` for a block above 64x64.
    fn resid_satd(
        &mut self,
        plane: usize,
        (x, y): (usize, usize),
        (w, h): (usize, usize),
    ) -> Result<u64, Error> {
        let (sub_x, sub_y) = self.plane_subsampling(plane);
        let pw = (self.img.width as usize + sub_x) >> sub_x;
        let ph = (self.img.height as usize + sub_y) >> sub_y;
        if x + w <= pw && y + h <= ph {
            let (stride, fp) = (self.img.strides[plane], &self.fs.curr_frame[plane]);
            let src = self.img.planes[plane].get(y * stride + x..);
            let pred = fp.px.get(y * fp.stride + x..);
            let pred = Pred::Samples(pred.unwrap_or_default(), fp.stride);
            let (simd, bd) = (self.simd, self.seq.bit_depth);
            if let Some(s) = satd_pred(simd, src.unwrap_or_default(), stride, pred, w, h, bd) {
                return Ok(s);
            }
        }
        self.load_residual(plane, x, y, w, h)?;
        // `load_residual`: the source and the clipped prediction are in `[0, 2^bit_depth)`.
        Ok(crate::simd::satd::satd(
            self.simd,
            self.rd.resid.get(..w * h).unwrap_or_default(),
            w,
            h,
            self.seq.bit_depth,
        ))
    }

    /// Writes the source minus the prediction in `CurrFrame` of the `w` x `h` block at
    /// (`start_x`, `start_y`) of `plane` to the residual scratch, rows packed; 0 outside the
    /// image.
    ///
    /// # Errors
    /// `Invalid` for a block above 64x64.
    fn load_residual(
        &mut self,
        plane: usize,
        start_x: usize,
        start_y: usize,
        w: usize,
        h: usize,
    ) -> Result<(), Error> {
        let (sub_x, sub_y) = self.plane_subsampling(plane);
        let pw = (self.img.width as usize + sub_x) >> sub_x;
        let ph = (self.img.height as usize + sub_y) >> sub_y;
        let (src, src_stride) = (self.img.planes[plane], self.img.strides[plane]);
        let fp = &self.fs.curr_frame[plane];
        let Some(resid) = self.rd.resid.get_mut(..w * h) else {
            return Err(Error::Invalid("transform block above 64x64"));
        };
        // The loop below writes every residual of a block inside the image; outside it they
        // are 0.
        if start_x + w > pw || start_y + h > ph {
            resid.fill(0);
        }
        let rows = h.min(ph.saturating_sub(start_y));
        let n = w.min(pw.saturating_sub(start_x));
        // Below the image `start_y * src_stride` can overflow: a one-row plane takes any stride.
        if rows == 0 {
            return Ok(());
        }
        let (s, p) = (
            src.get(start_y * src_stride + start_x..)
                .unwrap_or_default(),
            fp.px
                .get(start_y * fp.stride + start_x..)
                .unwrap_or_default(),
        );
        // A block not clipped on the right has a row length known at compile time.
        let fast = n == w
            && match w {
                4 => sub_rows::<4>(resid, s, src_stride, p, fp.stride, rows),
                8 => sub_rows::<8>(resid, s, src_stride, p, fp.stride, rows),
                16 => sub_rows::<16>(resid, s, src_stride, p, fp.stride, rows),
                32 => sub_rows::<32>(resid, s, src_stride, p, fp.stride, rows),
                64 => sub_rows::<64>(resid, s, src_stride, p, fp.stride, rows),
                _ => false,
            };
        if fast {
            return Ok(());
        }
        for (i, row) in resid.chunks_exact_mut(w).take(rows).enumerate() {
            let y = start_y + i;
            let (p0, s0) = (y * fp.stride + start_x, y * src_stride + start_x);
            if let (Some(p), Some(s), Some(row)) =
                (fp.px.get(p0..p0 + n), src.get(s0..s0 + n), row.get_mut(..n))
            {
                for ((r, &p), &s) in row.iter_mut().zip(p).zip(s) {
                    *r = i32::from(s) - i32::from(p);
                }
                continue;
            }
            for (j, r) in row.iter_mut().take(pw.saturating_sub(start_x)).enumerate() {
                let x = start_x + j;
                let pred = fp.px.get(y * fp.stride + x).copied().unwrap_or(0);
                let s = src.get(y * src_stride + x).copied().unwrap_or(pred);
                *r = i32::from(s) - i32::from(pred);
            }
        }
        Ok(())
    }

    /// The residual of a transform block at (`start_x`, `start_y`) of `plane`, predicted in
    /// `CurrFrame`: the forward transform of type `tx_type` (`PlaneTxType`) of the source minus
    /// the prediction (0 outside the image), quantization, the cost of `coeffs( )` and, when
    /// `write`, `coeffs( )` written with the above and left contexts updated as the decoder
    /// updates them, then the decoder's reconstruction of the levels. `intra_dir` is `YMode`
    /// (the CDF of the luma transform type). In a trial the contexts are updated too, for the
    /// next transform blocks; [`TileEncoder::plane_pass`] puts them back. Returns the squared
    /// error of the reconstruction against the source inside the image and the cost.
    ///
    /// # Errors
    /// `AllocLimit` / `OutOfMemory` from the output buffer, `Invalid` from `write_coeffs`.
    pub(crate) fn code_residual(
        &mut self,
        plane: usize,
        start_x: usize,
        start_y: usize,
        tx_sz: usize,
        tx_type: usize,
        intra_dir: usize,
        write: bool,
    ) -> Result<(u64, u32), Error> {
        let (sub_x, sub_y) = self.plane_subsampling(plane);
        let (w, h) = (TX_WIDTH[tx_sz], TX_HEIGHT[tx_sz]);
        self.load_residual(plane, start_x, start_y, w, h)?;
        let n = w.min(32) * h.min(32);
        let rd = &mut *self.rd;
        let (Some(resid), Some(coefs), Some(quant)) = (
            rd.resid.get_mut(..w * h),
            rd.coefs.get_mut(..n),
            rd.quant.get_mut(..n),
        ) else {
            return Err(Error::Invalid("transform block above 64x64"));
        };

        let levels = &mut rd.levels;
        let fh = self.fh;
        let bit_depth = self.seq.bit_depth;
        let qindex = i32::from(fh.base_q_idx);
        let p = recon_params::<true>(
            fh,
            u32::from(bit_depth),
            plane,
            0,
            qindex,
            false,
            tx_sz,
            tx_type,
        );
        // `ftx::forward` writes all of `coefs` unless it refuses the size or type (then it writes
        // nothing and the levels are all 0).
        let simd = crate::simd::best();
        if !crate::simd::ftx::forward(simd, tx_type, tx_sz, bit_depth, resid, coefs, &mut rd.mid) {
            coefs.fill(0);
        }
        // `quantize` (and `quantize_rd`) writes every position of a scan, and a scan of `n`
        // entries is a permutation of `0..n`; only a scan of another length (the 16x4 fallback
        // of `get_scan` for a 1D type the size has no table for) leaves levels to clear.
        let scan = get_scan(tx_sz, tx_type);
        if scan.len() != n {
            quant.fill(0);
        }

        let (x4, y4, w4, h4) = (start_x >> 2, start_y >> 2, w >> 2, h >> 2);
        let max_x4 = self.fs.mi_cols >> sub_x;
        let max_y4 = self.fs.mi_rows >> sub_y;
        let above_level = ctx_run(&self.above_level_context[plane], x4, w4, max_x4);
        let left_level = ctx_run(&self.left_level_context[plane], y4, h4, max_y4);
        let above_dc = ctx_run(&self.above_dc_context[plane], x4, w4, max_x4);
        let left_dc = ctx_run(&self.left_dc_context[plane], y4, h4, max_y4);
        let cc = CoefCtx {
            all_zero: ctx::all_zero_ctx(
                plane,
                tx_sz,
                SUBSAMPLED_SIZE[self.mi_size][sub_x][sub_y],
                above_level,
                left_level,
                above_dc,
                left_dc,
            ),
            dc_sign: ctx::dc_sign_ctx(above_dc, left_dc),
            tx_set: ctx::get_tx_set(tx_sz, self.is_inter, fh.reduced_tx_set),
            qindex: fh.get_qindex(true, 0, qindex),
            intra_dir,
            is_inter: self.is_inter,
        };
        // RDOQ in the calls that write, in the search's pass over each block's winner
        // (`rdoq_search`, set by `RDOQ_FINAL`), and with `RDOQ_SEARCH` in every search call at
        // `Slow` and `Default`; kept only where it costs less than the dead zone.
        let rdoq = write
            || self.rdoq_search
            || (RDOQ_SEARCH && matches!(self.speed, Speed::Slow | Speed::Default));
        let (eob, kept) = if rdoq {
            let lambda = self.lambda.saturating_mul(RDOQ_LAMBDA_SIXTEENTHS) / 16;
            let (eob, kept) = quantize_rd(
                &rd.tab,
                &mut self.cdf,
                &cc,
                coefs,
                quant,
                p.dc_q,
                p.ac_q,
                tx_sz,
                tx_type,
                plane,
                lambda,
                levels,
            );
            (eob, Some(kept))
        } else {
            (
                quantize(simd, coefs, quant, p.dc_q, p.ac_q, tx_sz, scan),
                None,
            )
        };
        let (rate, mut word) = match kept {
            Some(kept) if !write => kept,
            _ => coeff_cost(
                (!write).then_some(&rd.tab),
                &mut self.cdf,
                &cc,
                quant,
                eob,
                tx_sz,
                tx_type,
                plane,
                levels,
            ),
        };
        if write {
            let n = eob.saturating_mul(LEVEL_SYMBOLS).saturating_add(16);
            let ledger = std::sync::Arc::clone(&self.fs.ledger);
            self.out_charged = self
                .out_charged
                .saturating_add(self.enc.reserve(2 * n, &ledger)?);
            // [`twin`] on the fields, as `rd` holds `quant` and `levels`.
            let coeffs = |enc: &mut SymbolEncoder, cdf: &mut CdfContext| {
                write_coeffs(enc, cdf, &cc, quant, eob, tx_sz, tx_type, plane, levels)
            };
            let (enc, shadow) = (&mut self.enc, &mut self.shadow);
            let coded = self.coded.as_deref_mut();
            word = twin(enc, shadow, &mut self.cdf, coded, true, coeffs)?;
        }
        let (cul_level, dc_category) = (word & 63, word >> 6);
        set_ctx(&mut self.above_level_context[plane], x4, w4, cul_level);
        set_ctx(&mut self.above_dc_context[plane], x4, w4, dc_category);
        set_ctx(&mut self.left_level_context[plane], y4, h4, cul_level);
        set_ctx(&mut self.left_dc_context[plane], y4, h4, dc_category);
        if eob > 0 {
            let fp = &mut self.fs.curr_frame[plane];
            reconstruct(
                &mut fp.px,
                fp.stride,
                start_x,
                start_y,
                &p,
                quant,
                &mut self.itx,
                simd,
            );
        }
        // `TxTypes` of an inter block's luma, as the decoder stores it from what is coded:
        // `DCT_DCT` for `all_zero`, else the type.
        if plane == 0 && self.is_inter {
            let t = if eob == 0 { DCT_DCT } else { tx_type };
            self.set_tx_types(x4, y4, tx_sz, t as u8);
            if write && let Some(counts) = self.inter_tx_counts {
                count_inter_tx(counts, self.mi_size, tx_sz, t);
            }
        }
        Ok((self.sse(plane, start_x, start_y, w, h), rate))
    }

    /// The sum of squared errors of the `w` x `h` block at (`start_x`, `start_y`) of `plane` of
    /// `CurrFrame` against the source, inside the image.
    pub(crate) fn sse(
        &self,
        plane: usize,
        start_x: usize,
        start_y: usize,
        w: usize,
        h: usize,
    ) -> u64 {
        let (sub_x, sub_y) = self.plane_subsampling(plane);
        let pw = (self.img.width as usize + sub_x) >> sub_x;
        let ph = (self.img.height as usize + sub_y) >> sub_y;
        let (src, src_stride) = (self.img.planes[plane], self.img.strides[plane]);
        let fp = &self.fs.curr_frame[plane];
        let mut sse = 0u64;
        let cols = w.min(pw.saturating_sub(start_x));
        for y in start_y..(start_y + h).min(ph) {
            let (p0, s0) = (y * fp.stride + start_x, y * src_stride + start_x);
            // A row is at most 64 samples of `d < 2^12`, so its sum stays below `2^30`: no
            // overflow within a row, and the sum over rows saturates.
            let row = if let (Some(r), Some(s)) = (fp.px.get(p0..p0 + cols), src.get(s0..s0 + cols))
            {
                r.iter()
                    .zip(s)
                    .map(|(&r, &s)| {
                        let d = u64::from(r.abs_diff(s));
                        d * d
                    })
                    .sum::<u64>()
            } else {
                let mut row = 0u64;
                for x in start_x..start_x + cols {
                    let r = fp.px.get(y * fp.stride + x).copied().unwrap_or(0);
                    let s = src.get(y * src_stride + x).copied().unwrap_or(r);
                    let d = u64::from(r.abs_diff(s));
                    row = row.saturating_add(d * d);
                }
                row
            };
            sse = sse.saturating_add(row);
        }
        sse
    }
}

/// The decisions of a block coded as the inter decision `d` with the transforms `tx`: its
/// `txfm_split` depth and luma types go in `tx_depth` and `tx_types` (the intra fields are not
/// read).
fn inter_block(d: InterDec, (tx_depth, tx_types): InterTx) -> BlockDec {
    BlockDec {
        y: mode::DC,
        uv: [mode::DC; 2],
        tx_depth,
        tx_types,
        inter: Some(d),
    }
}

/// Adds a luma transform block of size `tx_sz` coded with the type `t` (`DCT_DCT` for
/// `all_zero`) in a non-skip inter block of size `mi_size` to `DebugHooks::inter_tx_counts`:
/// `[0]` at `txfm_split` depth 1, `[1]` at depth 2, `[2]` a FLIPADST type, `[3]` `IDTX` with a
/// side of 32.
fn count_inter_tx(counts: &[AtomicU64; 4], mi_size: usize, tx_sz: usize, t: usize) {
    const FLIPS: [usize; 7] = [
        FLIPADST_DCT,
        DCT_FLIPADST,
        FLIPADST_FLIPADST,
        ADST_FLIPADST,
        FLIPADST_ADST,
        V_FLIPADST,
        H_FLIPADST,
    ];
    let depth1 = txfm::tx_size_at(mi_size, 1);
    let hits = [
        tx_sz != MAX_TX_SIZE_RECT[mi_size] && tx_sz == depth1,
        tx_sz != depth1 && tx_sz == txfm::tx_size_at(mi_size, 2),
        FLIPS.contains(&t),
        t == IDTX && (TX_WIDTH[tx_sz] == 32 || TX_HEIGHT[tx_sz] == 32),
    ];
    for (n, hit) in counts.iter().zip(hits) {
        if hit {
            n.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Runs the writer `f` of a block's symbols: in the write pass (`write`) with the coded CDFs
/// `coded` of `Prune::CDFS` (docs/inter-encoder.md step 10 (a1)), first on them with the
/// real encoder `enc`, then on the decision CDFs `cdf` with the adapt-only `shadow`, and returns
/// what the second run returns: the rate the decisions read, counted once. The symbols a writer
/// codes depend on the decisions and the contexts, not on the CDF values, so both runs code the
/// same symbols (and fail alike) and both sets adapt over them. Otherwise `f` runs once, on
/// `enc` and `cdf`.
fn twin<R>(
    enc: &mut SymbolEncoder,
    shadow: &mut SymbolEncoder,
    cdf: &mut CdfContext,
    coded: Option<&mut CdfContext>,
    write: bool,
    mut f: impl FnMut(&mut SymbolEncoder, &mut CdfContext) -> R,
) -> R {
    match coded {
        Some(a) if write => {
            let _ = f(enc, a);
            f(shadow, cdf)
        }
        _ => f(enc, cdf),
    }
}

/// Returns the cost of symbol `s` of `cdf` before the adaptation, and codes it when `write`.
pub(crate) fn put(enc: &mut SymbolEncoder, write: bool, s: usize, cdf: &mut [u16]) -> u32 {
    let cost = symbol_cost(cdf, s);
    if write {
        enc.symbol(s, cdf);
    }
    cost
}

/// Copies `h` rows of `w` values from `src` (the first at offset `s0`, rows `ss` apart) to
/// `dst` (from `d0`, rows `ds` apart). A row that does not fit in either slice is skipped.
pub(crate) fn copy_rect<T: Copy>(
    dst: &mut [T],
    (d0, ds): (usize, usize),
    src: &[T],
    (s0, ss): (usize, usize),
    (w, h): (usize, usize),
) {
    for i in 0..h {
        let (d, s) = (d0 + i * ds, s0 + i * ss);
        if let (Some(d), Some(s)) = (dst.get_mut(d..d + w), src.get(s..s + w)) {
            d.copy_from_slice(s);
        }
    }
}

/// Row `i < rows` of `out` (rows of `N`, packed) = row `i` of `src` minus row `i` of `pred`
/// (rows `ss` and `ps` apart). Returns false at the first row either input slice is too
/// short for, the earlier rows written.
fn sub_rows<const N: usize>(
    out: &mut [i32],
    src: &[u16],
    ss: usize,
    pred: &[u16],
    ps: usize,
    rows: usize,
) -> bool {
    for (i, o) in out.as_chunks_mut::<N>().0.iter_mut().take(rows).enumerate() {
        let (Some(s), Some(p)) = (
            src.get(i * ss..).and_then(<[u16]>::first_chunk::<N>),
            pred.get(i * ps..).and_then(<[u16]>::first_chunk::<N>),
        ) else {
            return false;
        };
        for ((o, &s), &p) in o.iter_mut().zip(s).zip(p) {
            *o = i32::from(s) - i32::from(p);
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::sub_rows;

    fn check<const N: usize>() {
        let mut seed = 0x9e37_79b9_u32 ^ N as u32;
        let mut next = move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            seed >> 8
        };
        for bd in [8u32, 10] {
            let max = (1u32 << bd) - 1;
            for stride in [N, N + 7] {
                for rows in 0..=64usize {
                    let len = rows * stride;
                    let mut mk = || -> Vec<u16> {
                        (0..len)
                            .map(|_| match next() % 4 {
                                0 => 0,
                                1 => max as u16,
                                _ => (next() % (max + 1)) as u16,
                            })
                            .collect()
                    };
                    let (src, pred) = (mk(), mk());
                    let mut out = vec![i32::MIN; rows * N];
                    assert!(sub_rows::<N>(&mut out, &src, stride, &pred, stride, rows));
                    for r in 0..rows {
                        for c in 0..N {
                            let want =
                                i32::from(src[r * stride + c]) - i32::from(pred[r * stride + c]);
                            assert_eq!(out[r * N + c], want, "N={N} bd={bd} row {r} col {c}");
                        }
                    }
                    if rows > 0 {
                        let short = &src[..(rows - 1) * stride + N - 1];
                        assert!(!sub_rows::<N>(&mut out, short, stride, &pred, stride, rows));
                        let short = &pred[..(rows - 1) * stride + N - 1];
                        assert!(!sub_rows::<N>(&mut out, &src, stride, short, stride, rows));
                    }
                }
            }
        }
    }

    #[test]
    fn sub_rows_matches_naive() {
        check::<4>();
        check::<8>();
        check::<16>();
        check::<32>();
        check::<64>();
    }
}
