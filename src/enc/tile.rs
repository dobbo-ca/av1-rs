//! The tile and block syntax of spec 5.11 written for the encoder's decisions: the mirror of
//! `crate::tile::TileDecoder`, with the CDF selection of `crate::ctx` and the frame state arrays
//! of `crate::frame`, so every symbol has the context the decoder derives. The reconstruction
//! of each block is the decoder's own prediction (`crate::predict`) into `CurrFrame`.
//!
//! The decisions are fixed: every 64x64 superblock is `PARTITION_NONE`, split only where the
//! block crosses the frame edge (spec 5.11.4); every block is `DC_PRED` for luma and chroma,
//! `skip`, with the largest transform size (`tx_depth` 0). So the frame is its DC prediction.

use super::symbol::SymbolEncoder;
use crate::cdf::CdfContext;
use crate::consts::*;
use crate::ctx;
use crate::error::Error;
use crate::frame::{Charged, FrameState};
use crate::header::FrameHeader;
use crate::predict::{IntraEdges, IntraParams, predict_intra};
use crate::seq::SequenceHeader;
use crate::tables::{
    MAX_TX_DEPTH, MAX_TX_SIZE_RECT, NUM_4X4_BLOCKS_HIGH, NUM_4X4_BLOCKS_WIDE, PARTITION_SUBSIZE,
    SUBSAMPLED_SIZE, TX_HEIGHT, TX_HEIGHT_LOG2, TX_WIDTH, TX_WIDTH_LOG2,
};
use crate::tile::fill_rows;
use std::sync::atomic::{AtomicBool, Ordering};

/// Largest superblock in units of 4 samples, as in `crate::tile`: the context arrays are a
/// multiple of it long.
const MAX_SB4: usize = 32;

/// Most symbols one 64x64 superblock codes: a partition symbol at each of the 85 nodes of its
/// quad tree down to 8x8, and `skip`, `y_mode`, `uv_mode` and `tx_depth` for each of its at
/// most 64 blocks.
const SB_SYMBOLS: usize = 85 + 64 * 4;

/// The state of the encode of one tile.
pub(crate) struct TileEncoder<'a> {
    pub enc: SymbolEncoder,
    /// The tile's working copy of the CDFs.
    pub cdf: Box<CdfContext>,
    pub seq: &'a SequenceHeader,
    pub fh: &'a FrameHeader,
    /// The frame-level arrays and planes, which the decisions and the reconstruction go to.
    pub fs: &'a mut FrameState,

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

    /// Ledger bytes of the symbol encoder's buffer.
    out_charged: usize,
    _charged: Charged,
}

/// Clears `v[ start..end ]`, clamped to the length of `v`.
fn clear_range(v: &mut [u8], start: usize, end: usize) {
    let end = end.min(v.len());
    let start = start.min(end);
    v[start..end].fill(0);
}

impl<'a> TileEncoder<'a> {
    /// Sets up the encode of tile (`tile_row`, `tile_col`) of the frame state `fs`: the tile
    /// bounds, the tile's copy of `frame_cdf` (spec 8.2.2) and zeroed context arrays.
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
            out_charged: 0,
            _charged: charged,
        })
    }

    /// Spec 5.11.2 `decode_tile( )` written: the superblocks in raster order, then the symbol
    /// encoder's flush. Returns the tile's bytes (`tileSize` bytes of `tile_group_obu`), which
    /// stay charged to the ledger.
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
    ) -> Result<Vec<u8>, Error> {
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
                self.encode_partition(r, c, BLOCK_64X64);
            }
            *sb_rows = sb_rows.saturating_add(1);
            if cancel_after_sb_rows.is_some_and(|n| *sb_rows >= n) {
                cancel.store(true, Ordering::Relaxed);
            }
        }
        // The flush adds at most 2 bytes to what is pending.
        ledger.reserve(self.enc.pending().saturating_add(2))?;
        let out_charged = self.out_charged;
        let bytes = self.enc.finish()?;
        ledger.release(out_charged);
        Ok(bytes)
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
    fn encode_partition(&mut self, r: usize, c: usize, b_size: usize) {
        if r >= self.fs.mi_rows || c >= self.fs.mi_cols {
            return;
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
            self.encode_block(r, c, b_size);
            return;
        }
        let sub_size = PARTITION_SUBSIZE[PARTITION_SPLIT][b_size];
        let h = half_block4x4;
        self.encode_partition(r, c, sub_size);
        self.encode_partition(r, c + h, sub_size);
        self.encode_partition(r + h, c, sub_size);
        self.encode_partition(r + h, c + h, sub_size);
    }

    /// Spec 5.11.5 `decode_block( r, c, subSize )` written, then the block's reconstruction.
    fn encode_block(&mut self, r: usize, c: usize, sub_size: usize) {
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

        // intra_frame_mode_info( ) (spec 5.11.7). This frame has no segmentation, delta q / lf,
        // intra block copy, palette or filter intra, and a skipped block codes no cdef_idx.
        let ctx = ctx::skip_ctx(self.fs, r, c, self.avail_u, self.avail_l);
        self.enc.symbol(1, &mut self.cdf.skip_cdf[ctx]);
        let (above_ctx, left_ctx) =
            ctx::intra_y_mode_ctx(self.fs, r, c, self.avail_u, self.avail_l);
        self.enc.symbol(
            DC_PRED,
            &mut self.cdf.intra_frame_y_mode_cdf[above_ctx][left_ctx],
        );
        if self.has_chroma {
            // DC_PRED is not directional: no angle delta; not UV_CFL_PRED: no alphas.
            if ctx::cfl_allowed(false, sub_size, ssx, ssy) {
                self.enc
                    .symbol(DC_PRED, &mut self.cdf.uv_mode_cfl_allowed_cdf[DC_PRED]);
            } else {
                self.enc
                    .symbol(DC_PRED, &mut self.cdf.uv_mode_cfl_not_allowed_cdf[DC_PRED]);
            }
        }

        // read_block_tx_size( ) of an intra block: read_tx_size( 1 ), tx_depth 0.
        let max_rect_tx_size = MAX_TX_SIZE_RECT[sub_size];
        if sub_size > BLOCK_4X4 && self.fh.tx_mode == TX_MODE_SELECT {
            let ctx =
                ctx::tx_depth_ctx(self.fs, r, c, self.avail_u, self.avail_l, max_rect_tx_size);
            let row = ctx::tx_depth_cdf(&mut self.cdf, MAX_TX_DEPTH[sub_size], ctx);
            self.enc.symbol(0, row);
        }
        self.tx_size = max_rect_tx_size;
        self.reset_block_context(bw4, bh4);

        let mi_cols = self.fs.mi_cols;
        let rows = bh4.min(self.fs.mi_rows.saturating_sub(r));
        let cols = bw4.min(mi_cols.saturating_sub(c));
        let fs = &mut *self.fs;
        fill_rows(&mut fs.y_modes, mi_cols, r, c, rows, cols, DC_PRED as u8);
        if self.has_chroma {
            fill_rows(&mut fs.uv_modes, mi_cols, r, c, rows, cols, DC_PRED as u8);
        }
        self.predict_block();
        let fs = &mut *self.fs;
        fill_rows(&mut fs.skips, mi_cols, r, c, rows, cols, true);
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
    }

    /// `reset_block_context( bw4, bh4 )` (spec 5.11.5), for a skipped block.
    fn reset_block_context(&mut self, bw4: usize, bh4: usize) {
        let planes = if self.has_chroma { 3 } else { 1 };
        for plane in 0..planes {
            let (sub_x, sub_y) = self.plane_subsampling(plane);
            let (c0, c1) = (self.mi_col >> sub_x, (self.mi_col + bw4) >> sub_x);
            let (r0, r1) = (self.mi_row >> sub_y, (self.mi_row + bh4) >> sub_y);
            clear_range(&mut self.above_level_context[plane], c0, c1);
            clear_range(&mut self.above_dc_context[plane], c0, c1);
            clear_range(&mut self.left_level_context[plane], r0, r1);
            clear_range(&mut self.left_dc_context[plane], r0, r1);
        }
    }

    /// `(subX, subY)` of `plane`.
    fn plane_subsampling(&self, plane: usize) -> (usize, usize) {
        if plane > 0 {
            (self.fs.subsampling_x, self.fs.subsampling_y)
        } else {
            (0, 0)
        }
    }

    /// The prediction half of spec 5.11.34 `residual( )` for a skipped block (no residual): the
    /// transform blocks of each plane in the decoder's order. Blocks are at most 64x64 here, so
    /// there is one chunk.
    fn predict_block(&mut self) {
        let planes = if self.has_chroma { 3 } else { 1 };
        for plane in 0..planes {
            let (sub_x, sub_y) = self.plane_subsampling(plane);
            let tx_sz = ctx::get_tx_size(self.mi_size, plane, self.tx_size, sub_x, sub_y);
            let step_x = TX_WIDTH[tx_sz] >> 2;
            let step_y = TX_HEIGHT[tx_sz] >> 2;
            let plane_sz = SUBSAMPLED_SIZE[self.mi_size][sub_x][sub_y];
            let num4x4_w = NUM_4X4_BLOCKS_WIDE[plane_sz];
            let num4x4_h = NUM_4X4_BLOCKS_HIGH[plane_sz];
            let base_x = (self.mi_col >> sub_x) * MI_SIZE;
            let base_y = (self.mi_row >> sub_y) * MI_SIZE;
            for y in (0..num4x4_h).step_by(step_y) {
                for x in (0..num4x4_w).step_by(step_x) {
                    self.predict_tx_block(plane, base_x, base_y, tx_sz, x, y);
                }
            }
        }
    }

    /// The prediction of spec 5.11.35 `transform_block( plane, baseX, baseY, txSz, x, y )` for
    /// `DC_PRED`, which reads neither `haveAboveRt`, `haveBelowLft` nor the filter type.
    fn predict_tx_block(
        &mut self,
        plane: usize,
        base_x: usize,
        base_y: usize,
        tx_sz: usize,
        x: usize,
        y: usize,
    ) {
        let start_x = base_x + 4 * x;
        let start_y = base_y + 4 * y;
        let (sub_x, sub_y) = self.plane_subsampling(plane);
        let max_x = (self.fs.mi_cols * MI_SIZE) >> sub_x;
        let max_y = (self.fs.mi_rows * MI_SIZE) >> sub_y;
        if start_x >= max_x || start_y >= max_y {
            return;
        }
        let (avail_l, avail_u) = if plane == 0 {
            (self.avail_l, self.avail_u)
        } else {
            (self.avail_l_chroma, self.avail_u_chroma)
        };
        let edges = IntraEdges {
            have_left: avail_l || x > 0,
            have_above: avail_u || y > 0,
            have_above_right: false,
            have_below_left: false,
        };
        let params = IntraParams {
            mode: DC_PRED,
            angle_delta: 0,
            log2w: TX_WIDTH_LOG2[tx_sz],
            log2h: TX_HEIGHT_LOG2[tx_sz],
            use_filter_intra: false,
            filter_intra_mode: 0,
            enable_intra_edge_filter: self.seq.enable_intra_edge_filter,
            smooth_neighbor: false,
            max_x: max_x - 1,
            max_y: max_y - 1,
            bit_depth: u32::from(self.seq.bit_depth),
        };
        let fp = &mut self.fs.curr_frame[plane];
        predict_intra(&mut fp.px, fp.stride, start_x, start_y, edges, &params);
    }
}
