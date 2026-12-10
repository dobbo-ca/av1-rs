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
//! path. Every block is not `skip`; the residual of each transform block is coded (an all-zero
//! block codes `all_zero`).

use super::blocks::Records;
use super::coefw::{
    CoefCtx, CostTab, RDOQ_FINAL, RDOQ_LAMBDA_SIXTEENTHS, RDOQ_SEARCH, coeff_cost, quantize_rd,
    write_coeffs,
};
use super::cost::symbol_cost;
use super::fdct;
use super::mode::{self, PlaneMode};
use super::partition::{self, BlockDec, MAX_STEPS, Step};
use super::quantize::quantize;
use super::rdo::{lambda, rd_cost};
use super::symbol::SymbolEncoder;
use super::txfm::{self, MAX_TX_BLOCKS};
use super::{Image, Speed};
use crate::cdf::CdfContext;
use crate::coef::{QUANT_LEN, recon_params, set_ctx};
use crate::consts::*;
use crate::ctx;
use crate::ctx::ctx_run;
use crate::error::Error;
use crate::frame::{Charged, FrameState};
use crate::header::FrameHeader;
use crate::predict::{IntraEdges, IntraParams, predict_cfl, predict_intra_simd};
use crate::recon::{ItxScratch, reconstruct};
use crate::scan::get_scan;
use crate::seq::SequenceHeader;
use crate::tables::{
    MAX_TX_DEPTH, MAX_TX_SIZE_RECT, NUM_4X4_BLOCKS_HIGH, NUM_4X4_BLOCKS_WIDE, SUBSAMPLED_SIZE,
    TX_HEIGHT, TX_HEIGHT_LOG2, TX_WIDTH, TX_WIDTH_LOG2,
};
use crate::tile::fill_rows;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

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
}

/// The state of the encode of one tile.
/// The (squared error, rate) of a plane pass that a search already ran, so the caller does not
/// code it again; `None` when it has to.
pub(crate) type Done = Option<(u64, u32)>;

/// Whether `search_tx` takes the depth-0 `DCT_DCT` trial of luma from the full luma trial
/// that won the mode search ([`LumaTrial`]) instead of coding it again. Both run the same
/// transform block with the same inputs, so the output bytes are the same either way; `false`
/// codes it again. In tests every replay is checked against coding it again
/// (`TileEncoder::replay_residual`).
pub(crate) const DEPTH0_REPLAY: bool = false;

/// The full luma trial that won the mode search: for the block at `key` (`mi_row`, `mi_col`, luma
/// transform size, mode) its (squared error, rate), the luma samples over the block after it and
/// the context entries it left (`trial_ctx`). `valid` is false until a trial is stored.
pub(crate) struct LumaTrial {
    pub valid: bool,
    key: (usize, usize, usize, PlaneMode),
    res: (u64, u32),
    px: [u16; 4096],
    ctx: [[u8; 16]; 4],
}

pub(crate) struct TileEncoder<'a> {
    pub enc: SymbolEncoder,
    /// The tile's working copy of the CDFs.
    pub cdf: Box<CdfContext>,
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
    /// The full luma trial that won `search_luma` (see [`DEPTH0_REPLAY`]).
    pub luma_trial: Box<LumaTrial>,
    /// The next plane 0 transform block `k == 0` may take its result from `luma_trial`: set by
    /// `search_tx` for its depth-0 pass only.
    pub trial_armed: bool,

    /// The multiplier of the RD search (`crate::enc::rdo::lambda`).
    pub lambda: u64,
    /// `DebugHooks::fixed_modes`: the search tries `DC_PRED` only, with the largest transform
    /// size and `DCT_DCT`.
    pub fixed_modes: bool,
    /// `DebugHooks::fixed_partition`: `PARTITION_NONE`, split only at the frame edge.
    pub fixed_partition: bool,
    /// How hard the searches try (`crate::enc::partition`, `crate::enc::txfm`).
    pub speed: Speed,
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
    /// The `cdef_idx` of the current superblock is still to be written (spec 5.11.56: at its
    /// first non-skip block, and every block is non-skip).
    cdef_pending: bool,

    /// Ledger bytes of the symbol encoder's buffer, of the reconstruction scratch and of `cdf`.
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
        Ok(TileEncoder {
            enc: SymbolEncoder::new(fh.disable_cdf_update),
            cdf: frame_cdf.init_symbol_cdfs(),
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
            above_level_context,
            above_dc_context,
            left_level_context,
            left_dc_context,
            block_decoded: [[[false; ctx::BD]; ctx::BD]; 3],
            max_luma_w: 0,
            max_luma_h: 0,
            trial_ctx: [[0; 16]; 4],
            luma_trial: Box::new(LumaTrial {
                valid: false,
                key: (0, 0, 0, mode::DC),
                res: (0, 0),
                px: [0; 4096],
                ctx: [[0; 16]; 4],
            }),
            trial_armed: false,
            lambda: lambda(fh.base_q_idx, seq.bit_depth),
            fixed_modes: false,
            fixed_partition: false,
            speed: Speed::Default,
            rd_cost: 0,
            steps,
            n_steps: 0,
            records,
            replay: None,
            cdef_pending: false,
            out_charged: itx_bytes,
            _charged: charged,
        })
    }

    /// Spec 5.11.2 `decode_tile( )` written: the superblocks in raster order, then the symbol
    /// encoder's flush. Returns the tile's bytes (`tileSize` bytes of `tile_group_obu`), which
    /// stay charged to the ledger, with the bytes charged for them, the sum of the RD cost of
    /// its blocks and its block records (empty in pass 2).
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
    ) -> Result<(Vec<u8>, usize, u64, Records), Error> {
        let ledger = std::sync::Arc::clone(&self.fs.ledger);
        let hook = |done: u32| {
            if cancel_after_sb_rows.is_some_and(|n| done >= n) {
                cancel.store(true, Ordering::Relaxed);
            }
        };
        // Superblocks are 64x64 (`use_128x128_superblock` is 0).
        let sb_size4 = NUM_4X4_BLOCKS_WIDE[BLOCK_64X64];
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
                    .saturating_add(self.enc.reserve(2 * SB_SYMBOLS + 2, &ledger)?);
                ctx::clear_block_decoded_flags(
                    &mut self.block_decoded,
                    self.fs,
                    r,
                    c,
                    sb_size4,
                    self.mi_row_end,
                    self.mi_col_end,
                );
                self.cdef_pending = true;
                // The CDFs only adapt in the write pass, so the search of this superblock sees
                // them as they are now. The replay pass does not search but RDOQ reads the table
                // when it writes, so it is built there too: `cdef_idx` is a literal, so the
                // CDFs at the start of each superblock are those of pass 1 and so is the table.
                self.rd.tab.build(&self.cdf);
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
        ledger.release(out_charged);
        Ok((bytes, out_bytes, rd, records))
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

        // The decisions: the luma mode at the largest transform size with DCT_DCT, then the
        // luma transform size and types for it, then the chroma modes.
        // `done`: the (squared error, rate) of luma and of U + V when the search left the
        // winner's state in place, so the pass below need not code it again.
        let (dec, done) = match dec {
            Some(d) => (d, (None, None)),
            None => {
                self.tx_size = MAX_TX_SIZE_RECT[sub_size];
                self.tx_types = [DCT_DCT as u8; MAX_TX_BLOCKS];
                let y = mode::search_luma(self)?;
                let (tx_depth, tx_types, done_y) = txfm::search_tx(self, y)?;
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
                    },
                    (done_y, done_uv),
                )
            }
        };
        let (y, uv) = (dec.y, dec.uv);
        self.tx_size = txfm::tx_size_at(sub_size, dec.tx_depth);
        self.tx_types = dec.tx_types;

        // intra_frame_mode_info( ) (spec 5.11.7). This frame has no segmentation, delta q / lf,
        // intra block copy, palette or filter intra, and cdef_idx is a literal of cdef_bits = 0
        // bits. `rate` sums the costs of the symbols (EncodeStats::rd_cost).
        let ctx = ctx::skip_ctx(self.fs, r, c, self.avail_u, self.avail_l);
        let mut rate = put(&mut self.enc, write, 0, &mut self.cdf.skip_cdf[ctx]);
        // read_cdef( ) (spec 5.11.56): the superblock's `cdef_idx` (set by the filter search;
        // 0 if unset, which is then stored as the decoder stores it) at its first block, as an
        // L(cdef_bits) literal, so the CDFs do not depend on it.
        if write && self.cdef_pending {
            self.cdef_pending = false;
            let at = (r & !15) * self.fs.mi_cols + (c & !15);
            if let Some(v) = self.fs.cdef_idx.get_mut(at) {
                *v = (*v).max(0);
                self.enc.literal(u32::from(self.fh.cdef_bits), *v as u32);
            }
        }
        let (above_ctx, left_ctx) =
            ctx::intra_y_mode_ctx(self.fs, r, c, self.avail_u, self.avail_l);
        let enc = &mut self.enc;
        let cdf = &mut *self.cdf;
        rate += put(
            enc,
            write,
            y.mode,
            &mut cdf.intra_frame_y_mode_cdf[above_ctx][left_ctx],
        );
        if let Some((row, s)) = mode::angle_symbol(sub_size, y) {
            rate += put(enc, write, s, &mut cdf.angle_delta_cdf[row]);
        }
        if self.has_chroma {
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

        // read_block_tx_size( ) of an intra block: read_tx_size( 1 ).
        if sub_size > BLOCK_4X4 && self.fh.tx_mode == TX_MODE_SELECT {
            let max_rect_tx_size = MAX_TX_SIZE_RECT[sub_size];
            let ctx =
                ctx::tx_depth_ctx(self.fs, r, c, self.avail_u, self.avail_l, max_rect_tx_size);
            let row = ctx::tx_depth_cdf(&mut self.cdf, MAX_TX_DEPTH[sub_size], ctx);
            rate += put(&mut self.enc, write, dec.tx_depth, row);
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
        Ok((cost, dec))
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

    /// The luma context entries over the current block (`plane_pass`'s spans for plane 0): above
    /// level, above DC, left level, left DC.
    fn luma_ctx_spans(&self) -> [(usize, usize); 4] {
        let (w4, h4) = (
            NUM_4X4_BLOCKS_WIDE[self.mi_size].min(16),
            NUM_4X4_BLOCKS_HIGH[self.mi_size].min(16),
        );
        [
            (self.mi_col, w4),
            (self.mi_col, w4),
            (self.mi_row, h4),
            (self.mi_row, h4),
        ]
    }

    /// The luma samples and context entries over the current block, to compare a replay with
    /// the call it stands for.
    #[cfg(test)]
    fn luma_state(&self) -> ([u16; 4096], [[u8; 16]; 4]) {
        let mut px = [0u16; 4096];
        self.save_px(0, &mut px);
        let arrays = [
            &self.above_level_context[0],
            &self.above_dc_context[0],
            &self.left_level_context[0],
            &self.left_dc_context[0],
        ];
        let mut out = [[0u8; 16]; 4];
        for ((v, o), (start, n)) in arrays.into_iter().zip(&mut out).zip(self.luma_ctx_spans()) {
            let src = v.get(start..(start + n).min(v.len())).unwrap_or_default();
            o[..src.len()].copy_from_slice(src);
        }
        (px, out)
    }

    fn write_luma_ctx(&mut self, post: &[[u8; 16]; 4]) {
        let spans = self.luma_ctx_spans();
        let arrays = [
            &mut self.above_level_context[0],
            &mut self.above_dc_context[0],
            &mut self.left_level_context[0],
            &mut self.left_dc_context[0],
        ];
        for ((v, s), (start, n)) in arrays.into_iter().zip(post).zip(spans) {
            let end = (start + n).min(v.len());
            if let Some(dst) = v.get_mut(start..end) {
                dst.copy_from_slice(&s[..dst.len()]);
            }
        }
    }

    /// Keeps the full luma trial `m` that just ran (`plane_pass` of plane 0, result `res`) as
    /// the winner of the mode search, for [`DEPTH0_REPLAY`].
    pub(crate) fn store_luma_trial(&mut self, m: PlaneMode, res: (u64, u32)) {
        let tx_sz = ctx::get_tx_size(self.mi_size, 0, self.tx_size, 0, 0);
        let (at, w, rows) = self.block_px_area(0);
        let t = &mut *self.luma_trial;
        if let Some(p) = self.fs.curr_frame.first() {
            copy_rect(&mut t.px, (0, w), &p.px, at, (w, rows));
        }
        t.valid = true;
        t.key = (self.mi_row, self.mi_col, tx_sz, m);
        t.res = res;
        t.ctx = self.trial_ctx;
    }

    /// Whether the plane 0 transform block `k == 0` of size `tx_sz` with `m` that is about to
    /// run is the one `luma_trial` holds, and `search_tx` armed `trial_armed` for it. Uses the trial
    /// up (it is replayed at most once).
    fn take_replay(&mut self, tx_sz: usize, m: PlaneMode) -> bool {
        if !std::mem::take(&mut self.trial_armed) {
            return false;
        }
        let t = &mut *self.luma_trial;
        let hit = t.valid && t.key == (self.mi_row, self.mi_col, tx_sz, m);
        t.valid = false;
        hit
    }

    /// `code_residual` of the luma `DCT_DCT` transform block at (`start_x`, `start_y`) without
    /// `write`, from `luma_trial` (`take_replay` said it is the same call): puts its samples and
    /// context entries in place and returns its (squared error, rate). In tests the call is
    /// also run and must give the same result, samples and context entries.
    #[cfg_attr(not(test), allow(unused_variables))]
    pub(crate) fn replay_residual(
        &mut self,
        start_x: usize,
        start_y: usize,
        tx_sz: usize,
        intra_dir: usize,
    ) -> Result<(u64, u32), Error> {
        #[cfg(test)]
        let before = self.luma_state();
        let res = self.luma_trial.res;
        let (at, w, rows) = self.block_px_area(0);
        if let Some(p) = self.fs.curr_frame.first_mut() {
            copy_rect(&mut p.px, at, &self.luma_trial.px, (0, w), (w, rows));
        }
        let post = self.luma_trial.ctx;
        self.write_luma_ctx(&post);
        #[cfg(test)]
        {
            let replayed = self.luma_state();
            self.load_px(0, &before.0);
            self.write_luma_ctx(&before.1);
            let fresh =
                self.code_residual(0, start_x, start_y, tx_sz, DCT_DCT, intra_dir, false)?;
            let now = self.luma_state();
            assert_eq!(fresh, res, "depth-0 replay: (sse, rate)");
            assert!(now.0 == replayed.0, "depth-0 replay: samples");
            assert_eq!(now.1, replayed.1, "depth-0 replay: contexts");
            tests::REPLAYS.with(|c| c.set(c.get() + 1));
        }
        Ok(res)
    }

    /// Spec 5.11.35 `transform_block( plane, baseX, baseY, txSz, x, y )`: the prediction `m`
    /// ([`TileEncoder::predict`]), then the residual ([`TileEncoder::code_residual`]), coded
    /// when `write`. `k` counts the transform blocks of the plane in coding order: a luma one
    /// takes its type from `tx_types[ k ]`, or searches it into there with `search_tx_types`.
    /// Returns the squared error and the coefficient rate (0 for a transform block outside the
    /// frame).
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
        let sb = self.predict(plane, start_x, start_y, tx_sz, x > 0, y > 0, m);
        if plane == 0 {
            self.max_luma_w = start_x + TX_WIDTH[tx_sz];
            self.max_luma_h = start_y + TX_HEIGHT[tx_sz];
        }
        // A searched type (with `search_tx_types`, so `write` is off) comes with the winner's
        // result, and its reconstruction and contexts are already in place.
        let mut searched = None;
        // The depth-0 pass of `search_tx` repeats the luma trial that won the mode search.
        let replay = plane == 0 && k == 0 && self.take_replay(tx_sz, m);
        let luma_tx_type = if plane > 0 {
            DCT_DCT
        } else if self.search_tx_types {
            let found = txfm::search_type(self, start_x, start_y, tx_sz, m.mode, replay)?;
            let t = found.map_or(DCT_DCT, |(t, _, _)| t);
            searched = found.map(|(_, sse, rate)| (sse, rate));
            if let Some(v) = self.tx_types.get_mut(k) {
                *v = t as u8;
            }
            t
        } else {
            self.tx_types.get(k).map_or(DCT_DCT, |&t| usize::from(t))
        };
        let r = if let Some(r) = searched {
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
                false,
                false,
                self.fh.reduced_tx_set,
            );
            if replay && tx_type == DCT_DCT {
                self.replay_residual(start_x, start_y, tx_sz, m.mode)?
            } else {
                self.code_residual(plane, start_x, start_y, tx_sz, tx_type, m.mode, write)?
            }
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
        let (w, h) = (TX_WIDTH[tx_sz], TX_HEIGHT[tx_sz]);
        self.load_residual(plane, x, y, w, h)?;
        // `load_residual`: the source and the clipped prediction are in `[0, 2^bit_depth)`.
        Ok(crate::simd::satd::satd(
            crate::simd::best(),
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
        let pw = (self.img.width as usize + sub_x) >> sub_x;
        let ph = (self.img.height as usize + sub_y) >> sub_y;
        let (src, src_stride) = (self.img.planes[plane], self.img.strides[plane]);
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
        let p = recon_params(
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
            tx_set: ctx::get_tx_set(tx_sz, false, fh.reduced_tx_set),
            qindex: fh.get_qindex(true, 0, qindex),
            intra_dir,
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
            (quantize(coefs, quant, p.dc_q, p.ac_q, tx_sz, scan), None)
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
            word = write_coeffs(
                &mut self.enc,
                &mut self.cdf,
                &cc,
                quant,
                eob,
                tx_sz,
                tx_type,
                plane,
                levels,
            )?;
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
        Ok((sse, rate))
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
    use std::cell::Cell;

    thread_local! {
        /// The depth-0 replays `replay_residual` checked on this thread.
        pub(super) static REPLAYS: Cell<usize> = const { Cell::new(0) };
    }

    /// One block per frame (`fixed_partition`), so one `search_tx`, whose depth-0 trial is
    /// replayed (and checked against coding it again): through `search_type` at 16x16 and
    /// `Default`, without it at `Fast` and for the 64x64 transform. Not with `fixed_modes`,
    /// which searches nothing. The image is one tile, so the encode runs on this thread.
    #[test]
    fn depth0_replayed_once() {
        use crate::enc::{EncodeOptions, Image, Layout, Speed};
        use crate::{ColorInfo, Limits};
        let cancel = std::sync::atomic::AtomicBool::new(false);
        for (size, speed, f, want) in [
            (16u32, Speed::Default, false, 1),
            (16, Speed::Fast, false, 1),
            (64, Speed::Default, false, 1),
            (16, Speed::Default, true, 0),
        ] {
            let y: Vec<u16> = (0..size * size)
                .map(|i| 20 + ((3 * (i % size) + 2 * (i / size)) % 200) as u16)
                .collect();
            let c = vec![128u16; (size as usize / 2) * (size as usize / 2)];
            let img = Image {
                width: size,
                height: size,
                bit_depth: 8,
                layout: Layout::Yuv420,
                planes: [&y[..], &c[..], &c[..]],
                strides: [size as usize, size as usize / 2, size as usize / 2],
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
            REPLAYS.with(|r| r.set(0));
            crate::enc::api::encode_frame(&img, &opts, &Limits::default(), &cancel, &hooks)
                .unwrap();
            assert_eq!(REPLAYS.with(Cell::get), want, "{size} {speed:?} fixed {f}");
        }
    }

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
