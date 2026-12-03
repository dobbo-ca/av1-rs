//! The tile and block syntax of spec 5.11 written for the encoder's decisions: the mirror of
//! `crate::tile::TileDecoder`, with the CDF selection of `crate::ctx` and the frame state arrays
//! of `crate::frame`, so every symbol has the context the decoder derives. The reconstruction
//! of each block is the decoder's own prediction (`crate::predict`), dequantization and inverse
//! transform (`crate::recon`) into `CurrFrame`.
//!
//! The partition is fixed: every 64x64 superblock is `PARTITION_NONE`, split only where the
//! block crosses the frame edge (spec 5.11.4). Every block is not `skip`, with the largest
//! transform size (`tx_depth` 0) and `DCT_DCT` for luma. The luma and chroma modes are chosen
//! by the RD search of `crate::enc::mode`, which runs the transform blocks of each candidate
//! through [`TileEncoder::plane_pass`] without writing; the winner is then written and
//! reconstructed by the same path. The residual of each transform block is coded (an all-zero
//! block codes `all_zero`).

use super::Image;
use super::coefw::{CoefCtx, coeff_cost, write_coeffs};
use super::cost::symbol_cost;
use super::fdct::forward;
use super::mode::{self, PlaneMode};
use super::quantize::quantize;
use super::rdo::{lambda, rd_cost};
use super::symbol::SymbolEncoder;
use crate::cdf::CdfContext;
use crate::coef::{QUANT_LEN, recon_params, set_ctx};
use crate::consts::*;
use crate::ctx;
use crate::ctx::ctx_run;
use crate::error::Error;
use crate::frame::{Charged, FrameState};
use crate::header::FrameHeader;
use crate::predict::{IntraEdges, IntraParams, predict_cfl, predict_intra};
use crate::recon::{ItxScratch, reconstruct};
use crate::scan::get_scan;
use crate::seq::SequenceHeader;
use crate::tables::{
    MAX_TX_DEPTH, MAX_TX_SIZE_RECT, NUM_4X4_BLOCKS_HIGH, NUM_4X4_BLOCKS_WIDE, PARTITION_SUBSIZE,
    SUBSAMPLED_SIZE, TX_HEIGHT, TX_HEIGHT_LOG2, TX_WIDTH, TX_WIDTH_LOG2,
};
use crate::tile::fill_rows;
use std::sync::atomic::{AtomicBool, Ordering};

/// The most symbols one coded level adds: a `coeff_base` (or `coeff_base_eob`), 4 `coeff_br`,
/// the sign and a Golomb code of at most 39 bits (`golomb_length_bit` stops at 20).
const LEVEL_SYMBOLS: usize = 45;

/// Largest superblock in units of 4 samples, as in `crate::tile`: the context arrays are a
/// multiple of it long.
const MAX_SB4: usize = 32;

/// Most symbols one 64x64 superblock codes: a partition symbol at each of the 85 nodes of its
/// quad tree down to 8x8, and `skip`, `y_mode`, `angle_delta_y`, `uv_mode`, `cfl_alpha_signs`,
/// `cfl_alpha_u`, `cfl_alpha_v`, `angle_delta_uv` and `tx_depth` for each of its at most 64
/// blocks.
const SB_SYMBOLS: usize = 85 + 64 * 9;

/// The state of the encode of one tile.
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

    /// `AboveLevelContext[ plane ][ x4 ]`, as in `crate::tile::TileDecoder`.
    pub above_level_context: [Vec<u8>; 3],
    /// `AboveDcContext[ plane ][ x4 ]`.
    pub above_dc_context: [Vec<u8>; 3],
    /// `LeftLevelContext[ plane ][ y4 ]`.
    pub left_level_context: [Vec<u8>; 3],
    /// `LeftDcContext[ plane ][ y4 ]`.
    pub left_dc_context: [Vec<u8>; 3],
    /// `BlockDecoded` of the current superblock (`crate::ctx`).
    block_decoded: ctx::BlockDecoded,
    /// `MaxLumaW` and `MaxLumaH` (spec 5.11.35) of the current block, for CFL.
    max_luma_w: usize,
    max_luma_h: usize,

    /// The multiplier of the RD search (`crate::enc::rdo::lambda`).
    pub lambda: u64,
    /// `DebugHooks::fixed_modes`: the search tries `DC_PRED` only.
    pub fixed_modes: bool,
    /// The sum of the RD cost of the coded blocks (`EncodeStats::rd_cost`).
    rd_cost: u64,

    /// Ledger bytes of the symbol encoder's buffer.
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
        Ok(TileEncoder {
            enc: SymbolEncoder::new(fh.disable_cdf_update),
            cdf: frame_cdf.init_symbol_cdfs(),
            seq,
            fh,
            fs,
            img,
            // Not charged, as the decoder's own (`crate::tile::TileScratch`): one per tile.
            itx: ItxScratch::new(),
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
            above_level_context,
            above_dc_context,
            left_level_context,
            left_dc_context,
            block_decoded: [[[false; ctx::BD]; ctx::BD]; 3],
            max_luma_w: 0,
            max_luma_h: 0,
            lambda: lambda(fh.base_q_idx, seq.bit_depth),
            fixed_modes: false,
            rd_cost: 0,
            out_charged: 0,
            _charged: charged,
        })
    }

    /// Spec 5.11.2 `decode_tile( )` written: the superblocks in raster order, then the symbol
    /// encoder's flush. Returns the tile's bytes (`tileSize` bytes of `tile_group_obu`), which
    /// stay charged to the ledger, and the sum of the RD cost of its blocks.
    ///
    /// `cancel` is checked once per superblock row. `sb_rows` counts the superblock rows done
    /// in all tiles of the frame; when it reaches `cancel_after_sb_rows` the encoder sets
    /// `cancel` itself (a test hook).
    ///
    /// # Errors
    /// `Cancelled`, `AllocLimit` / `OutOfMemory` from the output buffer.
    pub(crate) fn encode_tile(
        mut self,
        cancel: &AtomicBool,
        cancel_after_sb_rows: Option<u32>,
        sb_rows: &mut u32,
    ) -> Result<(Vec<u8>, u64), Error> {
        let ledger = std::sync::Arc::clone(&self.fs.ledger);
        // Superblocks are 64x64 (`use_128x128_superblock` is 0).
        let sb_size4 = NUM_4X4_BLOCKS_WIDE[BLOCK_64X64];
        for r in (self.mi_row_start..self.mi_row_end).step_by(sb_size4) {
            // Checked before the row too, so `Some(0)` cancels before any row.
            if cancel_after_sb_rows.is_some_and(|n| *sb_rows >= n) {
                cancel.store(true, Ordering::Relaxed);
            }
            if cancel.load(Ordering::Relaxed) {
                return Err(Error::Cancelled);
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
                self.encode_partition(r, c, BLOCK_64X64)?;
            }
            *sb_rows = sb_rows.saturating_add(1);
            if cancel_after_sb_rows.is_some_and(|n| *sb_rows >= n) {
                cancel.store(true, Ordering::Relaxed);
            }
        }
        // The flush adds at most 2 bytes to what is pending.
        ledger.reserve(self.enc.pending().saturating_add(2))?;
        let (out_charged, rd) = (self.out_charged, self.rd_cost);
        let bytes = self.enc.finish()?;
        ledger.release(out_charged);
        Ok((bytes, rd))
    }

    /// `is_inside( candidateR, candidateC )` (spec 5.11.51).
    fn is_inside(&self, candidate_r: isize, candidate_c: isize) -> bool {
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

    /// Spec 5.11.4 `decode_partition( r, c, bSize )` written for the fixed decision:
    /// `PARTITION_NONE` where the block has rows and columns inside the frame, else
    /// `PARTITION_SPLIT` (coded with `split_or_horz` / `split_or_vert`, or implied). Frame sizes
    /// are whole 8x8 units of mode info, so an 8x8 block is always inside and the recursion
    /// ends there.
    ///
    /// # Errors
    /// `AllocLimit` / `OutOfMemory` from the output buffer.
    fn encode_partition(&mut self, r: usize, c: usize, b_size: usize) -> Result<(), Error> {
        if r >= self.fs.mi_rows || c >= self.fs.mi_cols {
            return Ok(());
        }
        let avail_u = self.is_inside(r as isize - 1, c as isize);
        let avail_l = self.is_inside(r as isize, c as isize - 1);
        let half_block4x4 = NUM_4X4_BLOCKS_WIDE[b_size] >> 1;
        let has_rows = (r + half_block4x4) < self.fs.mi_rows;
        let has_cols = (c + half_block4x4) < self.fs.mi_cols;
        if has_rows || has_cols {
            let ctx = ctx::partition_ctx(self.fs, r, c, b_size, avail_u, avail_l);
            let row = ctx::partition_cdf(&mut self.cdf, b_size, ctx);
            if has_rows && has_cols {
                self.enc.symbol(PARTITION_NONE, row);
            } else {
                // split_or_horz (has_cols) or split_or_vert: 1 is PARTITION_SPLIT.
                let mut tmp = ctx::split_or_cdf(row, b_size, has_cols);
                self.enc.symbol(1, &mut tmp);
            }
        }
        if has_rows && has_cols {
            return self.encode_block(r, c, b_size);
        }
        let sub_size = PARTITION_SUBSIZE[PARTITION_SPLIT][b_size];
        let h = half_block4x4;
        self.encode_partition(r, c, sub_size)?;
        self.encode_partition(r, c + h, sub_size)?;
        self.encode_partition(r + h, c, sub_size)?;
        self.encode_partition(r + h, c + h, sub_size)
    }

    /// Spec 5.11.5 `decode_block( r, c, subSize )` written, with the block's reconstruction.
    ///
    /// # Errors
    /// `AllocLimit` / `OutOfMemory` from the output buffer.
    fn encode_block(&mut self, r: usize, c: usize, sub_size: usize) -> Result<(), Error> {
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

        // The decisions: the transform size (the largest), then the modes.
        let max_rect_tx_size = MAX_TX_SIZE_RECT[sub_size];
        self.tx_size = max_rect_tx_size;
        let y = mode::search_luma(self)?;
        let uv = if self.has_chroma {
            mode::search_chroma(self, y.mode)?
        } else {
            [mode::DC; 2]
        };

        // intra_frame_mode_info( ) (spec 5.11.7). This frame has no segmentation, delta q / lf,
        // intra block copy, palette or filter intra, and cdef_idx is a literal of cdef_bits = 0
        // bits. `rate` sums the costs of the mode symbols (EncodeStats::rd_cost).
        let ctx = ctx::skip_ctx(self.fs, r, c, self.avail_u, self.avail_l);
        self.enc.symbol(0, &mut self.cdf.skip_cdf[ctx]);
        let (above_ctx, left_ctx) =
            ctx::intra_y_mode_ctx(self.fs, r, c, self.avail_u, self.avail_l);
        let enc = &mut self.enc;
        let cdf = &mut *self.cdf;
        let mut rate = put(
            enc,
            y.mode,
            &mut cdf.intra_frame_y_mode_cdf[above_ctx][left_ctx],
        );
        if let Some((row, s)) = mode::angle_symbol(sub_size, y) {
            rate += put(enc, s, &mut cdf.angle_delta_cdf[row]);
        }
        if self.has_chroma {
            let u = uv[0];
            rate += if ctx::cfl_allowed(false, sub_size, ssx, ssy) {
                put(enc, u.mode, &mut cdf.uv_mode_cfl_allowed_cdf[y.mode])
            } else {
                put(enc, u.mode, &mut cdf.uv_mode_cfl_not_allowed_cdf[y.mode])
            };
            if u.mode == UV_CFL_PRED {
                let (signs, alphas) = mode::cfl_symbols(u.cfl_alpha, uv[1].cfl_alpha);
                rate += put(enc, signs, &mut cdf.cfl_sign_cdf);
                for (row, s) in alphas.into_iter().flatten() {
                    rate += put(enc, s, &mut cdf.cfl_alpha_cdf[row]);
                }
            }
            if let Some((row, s)) = mode::angle_symbol(sub_size, u) {
                rate += put(enc, s, &mut cdf.angle_delta_cdf[row]);
            }
        }

        // read_block_tx_size( ) of an intra block: read_tx_size( 1 ), tx_depth 0.
        if sub_size > BLOCK_4X4 && self.fh.tx_mode == TX_MODE_SELECT {
            let ctx =
                ctx::tx_depth_ctx(self.fs, r, c, self.avail_u, self.avail_l, max_rect_tx_size);
            let row = ctx::tx_depth_cdf(&mut self.cdf, MAX_TX_DEPTH[sub_size], ctx);
            self.enc.symbol(0, row);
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
            let (s, bits) = self.plane_pass(plane, m, true)?;
            sse = sse.saturating_add(s);
            rate = rate.saturating_add(bits);
        }
        self.rd_cost = self.rd_cost.saturating_add(rd_cost(sse, rate, self.lambda));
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
    /// `write` the levels are coded; without (a trial of the mode search) they are only costed,
    /// and the above / left contexts and `BlockDecoded` the trial changes are put back after
    /// it, so the trial sees what the coded block will. Returns the sum of squared errors
    /// against the source inside the image and the rate of the coefficients in 1/512 bit.
    ///
    /// # Errors
    /// `AllocLimit` / `OutOfMemory` from the output buffer, `Invalid` from `write_coeffs`.
    pub(crate) fn plane_pass(
        &mut self,
        plane: usize,
        m: PlaneMode,
        write: bool,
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
        if !write {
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
        for y in (0..num4x4_h).step_by(step_y) {
            for x in (0..num4x4_w).step_by(step_x) {
                let (s, bits) =
                    self.transform_block(plane, base_x, base_y, tx_sz, x, y, m, write)?;
                sse = sse.saturating_add(s);
                rate = rate.saturating_add(bits);
            }
        }
        if !write {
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

    /// Spec 5.11.35 `transform_block( plane, baseX, baseY, txSz, x, y )`: the prediction `m`
    /// ([`TileEncoder::predict`]), then the residual ([`TileEncoder::code_residual`]), coded
    /// when `write`. Returns the squared error and the coefficient rate (0 for a transform block
    /// outside the frame).
    ///
    /// # Errors
    /// `AllocLimit` / `OutOfMemory` from the output buffer, `Invalid` from `write_coeffs`.
    fn transform_block(
        &mut self,
        plane: usize,
        base_x: usize,
        base_y: usize,
        tx_sz: usize,
        x: usize,
        y: usize,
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
        let tx_type = ctx::compute_tx_type(
            self.fs,
            plane,
            tx_sz,
            start_x >> 2,
            start_y >> 2,
            DCT_DCT,
            self.mi_row,
            self.mi_col,
            m.mode,
            false,
            false,
            self.fh.reduced_tx_set,
        );
        let r = self.code_residual(plane, start_x, start_y, tx_sz, tx_type, m.mode, write)?;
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
        predict_intra(&mut fp.px, fp.stride, start_x, start_y, edges, &params);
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
    fn code_residual(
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
        let fp = &self.fs.curr_frame[plane];
        let mut resid = [0i32; 64 * 64];
        for (i, row) in resid
            .chunks_exact_mut(w)
            .take(h.min(ph.saturating_sub(start_y)))
            .enumerate()
        {
            let y = start_y + i;
            for (j, r) in row.iter_mut().take(pw.saturating_sub(start_x)).enumerate() {
                let x = start_x + j;
                let pred = fp.px.get(y * fp.stride + x).copied().unwrap_or(0);
                let s = src.get(y * src_stride + x).copied().unwrap_or(pred);
                *r = i32::from(s) - i32::from(pred);
            }
        }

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
        let mut coefs = [0i32; QUANT_LEN];
        forward(tx_type, tx_sz, bit_depth, &resid[..w * h], &mut coefs);
        let mut quant = [0i32; QUANT_LEN];
        let eob = quantize(
            &coefs,
            &mut quant,
            p.dc_q,
            p.ac_q,
            tx_sz,
            get_scan(tx_sz, tx_type),
        );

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
        let (rate, mut word) = coeff_cost(&mut self.cdf, &cc, &quant, eob, tx_sz, tx_type, plane);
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
                &quant,
                eob,
                tx_sz,
                tx_type,
                plane,
            )?;
        }
        let (cul_level, dc_category) = (word & 63, word >> 6);
        set_ctx(&mut self.above_level_context[plane], x4, w4, cul_level);
        set_ctx(&mut self.above_dc_context[plane], x4, w4, dc_category);
        set_ctx(&mut self.left_level_context[plane], y4, h4, cul_level);
        set_ctx(&mut self.left_dc_context[plane], y4, h4, dc_category);
        if eob > 0 {
            let fp = &mut self.fs.curr_frame[plane];
            let simd = crate::simd::best();
            reconstruct(
                &mut fp.px,
                fp.stride,
                start_x,
                start_y,
                &p,
                &quant,
                &mut self.itx,
                simd,
            );
        }
        let fp = &self.fs.curr_frame[plane];
        let mut sse = 0u64;
        for y in start_y..(start_y + h).min(ph) {
            for x in start_x..(start_x + w).min(pw) {
                let r = fp.px.get(y * fp.stride + x).copied().unwrap_or(0);
                let s = src.get(y * src_stride + x).copied().unwrap_or(r);
                let d = u64::from(r.abs_diff(s));
                sse = sse.saturating_add(d * d);
            }
        }
        Ok((sse, rate))
    }
}

/// Codes symbol `s` of `cdf` and returns its cost before the adaptation.
fn put(enc: &mut SymbolEncoder, s: usize, cdf: &mut [u16]) -> u32 {
    let cost = symbol_cost(cdf, s);
    enc.symbol(s, cdf);
    cost
}
