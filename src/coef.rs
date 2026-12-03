//! Residual decoding and reconstruction wiring of an intra block: `residual( )` (spec 5.11.34),
//! `transform_block( )` (5.11.35) with the intra, palette and CFL prediction calls, `coeffs( )`
//! (5.11.39), `compute_tx_type` (5.11.40), `transform_type( )` (5.11.47), and the call of the
//! reconstruction process (7.12.3) with the quantizers of 7.12.2. `get_tx_size` (5.11.37),
//! `get_tx_set( )` (5.11.48) and the CDF selection of `coeffs( )` (9.3) are in `crate::ctx`.
//!
//! The only inter blocks of the frames this decoder handles are intra block copy blocks
//! (`is_inter` 1, spec 5.11.7), so the inter branches of the spec are the ones an intrabc
//! block takes: `transform_tree` (5.11.36), the inter transform sets and `inter_tx_type`. Their
//! prediction is done by `compute_prediction( )` (`src/intrabc.rs`) before `residual( )`.
//! `TxTypes` is only kept as a frame array (`FrameState::tx_types`) for inter blocks, whose
//! chroma reads the luma type back; an intra block's luma type is only read back by the same
//! transform block, and its chroma derives it from `UVMode`.
//!
//! Entry point: `TileDecoder::residual( )`, called by `decode_block` after the mode info.
//!
//! The linked list of nonzero positions that the sign pass walks is ported from dav1d's
//! `src/recon_tmpl.c` (`decode_coefs`; Copyright 2018-2019, VideoLAN and dav1d authors,
//! Copyright 2018-2019, Two Orioles, LLC; BSD-2-Clause, see NOTICE and docs/dependencies.md).

use crate::consts::*;
use crate::ctx::{
    LevelCtx, TX_PAD, TX_TYPE_INTRA_INV_SET1, TX_TYPE_INTRA_INV_SET2, coeff_base_eob_ctx, ctx_run,
    get_tx_class, pack_level, tx_sz_ctx,
};
use crate::error::Error;
use crate::header::FrameHeader;
use crate::predict::{IntraEdges, IntraParams, predict_cfl, predict_intra_simd, predict_palette};
use crate::quant::{ac_q, dc_q};
use crate::recon::{Dequant, ReconParams, transform_dq};
use crate::scan::get_scan;
use crate::symbol::SymbolDecoder;
use crate::tables::{
    BLOCK_HEIGHT, BLOCK_WIDTH, MODE_TO_TXFM, NUM_4X4_BLOCKS_HIGH, NUM_4X4_BLOCKS_WIDE,
    SUBSAMPLED_SIZE, TX_HEIGHT, TX_HEIGHT_LOG2, TX_SIZE_SQR, TX_SIZE_SQR_UP, TX_WIDTH,
    TX_WIDTH_LOG2,
};
use crate::tile::{TileDecoder, fill_cols, fill_rows};
use crate::transform::{DQ_LEN, DQ_STRIDE};

/// `Tx_Type_In_Set_Intra` (spec 5.11.40).
const TX_TYPE_IN_SET_INTRA: [[u8; TX_TYPES]; TX_SET_TYPES_INTRA] = [
    [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0],
    [1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0],
];

/// `Tx_Type_In_Set_Inter` (spec 5.11.40).
const TX_TYPE_IN_SET_INTER: [[u8; TX_TYPES]; TX_SET_TYPES_INTER] = [
    [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0],
    [1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0],
];

/// `Tx_Type_Inter_Inv_Set1` (spec 5.11.47).
const TX_TYPE_INTER_INV_SET1: [usize; 16] = [
    IDTX,
    V_DCT,
    H_DCT,
    V_ADST,
    H_ADST,
    V_FLIPADST,
    H_FLIPADST,
    DCT_DCT,
    ADST_DCT,
    DCT_ADST,
    FLIPADST_DCT,
    DCT_FLIPADST,
    ADST_ADST,
    FLIPADST_FLIPADST,
    ADST_FLIPADST,
    FLIPADST_ADST,
];

/// `Tx_Type_Inter_Inv_Set2` (spec 5.11.47).
const TX_TYPE_INTER_INV_SET2: [usize; 12] = [
    IDTX,
    V_DCT,
    H_DCT,
    DCT_DCT,
    ADST_DCT,
    DCT_ADST,
    FLIPADST_DCT,
    DCT_FLIPADST,
    ADST_ADST,
    FLIPADST_FLIPADST,
    ADST_FLIPADST,
    FLIPADST_ADST,
];

/// `Tx_Type_Inter_Inv_Set3` (spec 5.11.47).
const TX_TYPE_INTER_INV_SET3: [usize; 2] = [IDTX, DCT_DCT];

/// `Filter_Intra_Mode_To_Intra_Dir` (spec 9.3, `intra_tx_type`).
const FILTER_INTRA_MODE_TO_INTRA_DIR: [usize; 5] = [DC_PRED, V_PRED, H_PRED, D157_PRED, DC_PRED];

/// Largest `Quant[ ]` array (spec 5.11.39: `Min( 1024, w * h )`). `TileDecoder::quant` is
/// laid out `Quant[ i * tw + j ]`, `tw = Min( 32, w )`.
pub(crate) const QUANT_LEN: usize = 1024;

/// `SegQMLevel` value that disables the quantizer matrix (`NUM_QM_LEVELS - 1`).
const QM_LEVEL_FLAT: usize = 15;

/// Values that live across the transform blocks of one `residual( )` call.
struct ResidualScratch {
    /// `MaxLumaW` and `MaxLumaH` (spec 5.11.35).
    max_luma_w: usize,
    max_luma_h: usize,
}

/// `is_tx_type_in_set( txSet, txType )` for an intra block (spec 5.11.40).
fn is_tx_type_in_set(tx_set: usize, tx_type: usize) -> bool {
    TX_TYPE_IN_SET_INTRA[tx_set][tx_type] != 0
}

/// `is_tx_type_in_set( txSet, txType )` for an inter block (spec 5.11.40).
fn is_tx_type_in_set_inter(tx_set: usize, tx_type: usize) -> bool {
    TX_TYPE_IN_SET_INTER[tx_set][tx_type] != 0
}

/// `find_tx_size( w, h )` (spec 5.11.36): the transform size of `w` x `h` samples, if any.
fn find_tx_size(w: usize, h: usize) -> Option<usize> {
    (0..TX_SIZES_ALL).find(|&tx_sz| TX_WIDTH[tx_sz] == w && TX_HEIGHT[tx_sz] == h)
}

/// Reads the `coeff_base_eob`, `coeff_base` and `coeff_br` levels of the scan positions
/// `scan` (`eob` of them) from the last to the first, as the first loop of spec 5.11.39 does,
/// for the transform class `CLASS`. Stores each level in `levels` (padded) and, for each
/// nonzero one, `Quant[ pos ] = level << 11 | next` where `next` is the position of the next
/// nonzero level in scan order (0 ends the list); the position returned is the head of that
/// list (dav1d's way to visit only the nonzero positions in the sign pass). No node links to
/// position 0, which is `scan[ 0 ]` for every scan (tested), so 0 is free as the end mark.
/// The eob position is always nonzero, so the list is never empty.
#[inline(always)]
fn read_levels<const CLASS: usize>(
    sd: &mut SymbolDecoder<'_>,
    lc: &LevelCtx,
    scan: &[u16],
    eob_cdf: &mut [u16; 4],
    base_cdfs: &mut [[u16; 5]; 42],
    br_cdfs: &mut [[u16; 5]; 21],
    levels: &mut [u8],
    quant: &mut [i32],
) -> usize {
    // The brs of a level above NUM_BASE_LEVELS, from the neighbour sum `s3`.
    let mut read_br = |sd: &mut SymbolDecoder<'_>, s3, row, col, mut level: usize| {
        let br_cdf = &mut br_cdfs[lc.br_ctx::<CLASS>(s3, row, col)];
        for _ in 0..COEFF_BASE_RANGE / (BR_CDF_SIZE - 1) {
            let coeff_br = sd.read_cdf(br_cdf);
            level += coeff_br;
            if coeff_br < BR_CDF_SIZE - 1 {
                break;
            }
        }
        level
    };
    let last = scan.len() - 1;
    // The eob position: its level is at least 1.
    let mut next = {
        let pos = usize::from(scan[last]);
        let row = pos >> lc.bwl;
        let col = pos - (row << lc.bwl);
        let mut level = sd.read_cdf(eob_cdf) + 1;
        if level > NUM_BASE_LEVELS {
            level = read_br(&mut *sd, lc.neighbours(levels, row, col).1, row, col, level);
        }
        levels[row * lc.stride + col] = pack_level(level);
        quant[pos] = (level as i32) << 11;
        pos
    };
    for &pos in scan.get(1..last).unwrap_or_default().iter().rev() {
        let pos = usize::from(pos);
        let row = pos >> lc.bwl;
        let col = pos - (row << lc.bwl);
        let (s5, s3) = lc.neighbours(levels, row, col);
        let mut level = sd.read_cdf(&mut base_cdfs[lc.base_ctx::<CLASS>(s5, row, col)]);
        if level > NUM_BASE_LEVELS {
            level = read_br(&mut *sd, s3, row, col, level);
        }
        levels[row * lc.stride + col] = pack_level(level);
        if level != 0 {
            quant[pos] = ((level as i32) << 11) | next as i32;
            next = pos;
        }
    }
    if last > 0 {
        // DC: the context of a 2D class is 0, the other classes use the neighbours.
        let (s5, s3) = lc.neighbours(levels, 0, 0);
        let ctx = if CLASS == TX_CLASS_2D {
            0
        } else {
            lc.base_ctx::<CLASS>(s5, 0, 0)
        };
        let mut level = sd.read_cdf(&mut base_cdfs[ctx]);
        if level > NUM_BASE_LEVELS {
            level = read_br(&mut *sd, s3, 0, 0, level);
        }
        levels[0] = pack_level(level);
        if level != 0 {
            quant[0] = ((level as i32) << 11) | next as i32;
            next = 0;
        }
    }
    next
}

/// Sets `v[ start..start + n ]` to `val`, clamped to the length of `v`.
pub(crate) fn set_ctx(v: &mut [u8], start: usize, n: usize, val: u8) {
    let end = (start + n).min(v.len());
    if start < end {
        fill_cols(&mut v[start..end], val);
    }
}

/// The [`ReconParams`] of a transform block: `get_dc_quant( plane )` and
/// `get_ac_quant( plane )` (spec 7.12.2) and the quantizer matrix level. The encoder's
/// reconstruction takes them from here too.
pub(crate) fn recon_params(
    fh: &FrameHeader,
    bit_depth: u32,
    plane: usize,
    segment_id: usize,
    current_q_index: i32,
    lossless: bool,
    tx_sz: usize,
    plane_tx_type: usize,
) -> ReconParams {
    let qindex = fh.get_qindex(false, segment_id, current_q_index);
    let (dc_delta, ac_delta) = match plane {
        0 => (fh.delta_q_y_dc, 0),
        1 => (fh.delta_q_u_dc, fh.delta_q_u_ac),
        _ => (fh.delta_q_v_dc, fh.delta_q_v_ac),
    };
    let qm_level = if fh.using_qmatrix {
        usize::from(fh.seg_qm_level[plane][segment_id])
    } else {
        QM_LEVEL_FLAT
    };
    ReconParams {
        tx_sz,
        tx_type: plane_tx_type,
        plane,
        dc_q: dc_q(qindex + i32::from(dc_delta), bit_depth),
        ac_q: ac_q(qindex + i32::from(ac_delta), bit_depth),
        qm_level,
        lossless,
        bit_depth,
    }
}

impl TileDecoder<'_> {
    /// Spec 5.11.34 `residual( )` for an intra block, including the 64x64 chunking.
    ///
    /// # Errors
    /// `Invalid` if the chroma block size is `BLOCK_INVALID` (a 4:2:2 stream the spec forbids) or
    /// a `golomb_length_bit` rule is broken.
    pub(crate) fn residual(&mut self) -> Result<(), Error> {
        let width_chunks = (BLOCK_WIDTH[self.mi_size] >> 6).max(1);
        let height_chunks = (BLOCK_HEIGHT[self.mi_size] >> 6).max(1);
        let mi_size_chunk = if width_chunks > 1 || height_chunks > 1 {
            BLOCK_64X64
        } else {
            self.mi_size
        };
        let planes = if self.has_chroma { 3 } else { 1 };
        if self.has_chroma {
            let (ssx, ssy) = (self.fs.subsampling_x, self.fs.subsampling_y);
            if SUBSAMPLED_SIZE[self.mi_size][ssx][ssy] >= BLOCK_SIZES
                || SUBSAMPLED_SIZE[mi_size_chunk][ssx][ssy] >= BLOCK_SIZES
            {
                return Err(Error::Invalid("invalid chroma block size"));
            }
        }
        let mut s = ResidualScratch {
            max_luma_w: 0,
            max_luma_h: 0,
        };
        for chunk_y in 0..height_chunks {
            for chunk_x in 0..width_chunks {
                for plane in 0..planes {
                    let tx_sz = if self.lossless {
                        TX_4X4
                    } else {
                        let (ssx, ssy) = self.plane_subsampling(plane);
                        crate::ctx::get_tx_size(self.mi_size, plane, self.tx_size, ssx, ssy)
                    };
                    let step_x = TX_WIDTH[tx_sz] >> 2;
                    let step_y = TX_HEIGHT[tx_sz] >> 2;
                    let plane_sz = self.get_plane_residual_size(mi_size_chunk, plane);
                    let num4x4_w = NUM_4X4_BLOCKS_WIDE[plane_sz];
                    let num4x4_h = NUM_4X4_BLOCKS_HIGH[plane_sz];
                    let (sub_x, sub_y) = self.plane_subsampling(plane);
                    if self.is_inter && !self.lossless && plane == 0 {
                        let base_x = (self.mi_col + (chunk_x << 4)) * MI_SIZE;
                        let base_y = (self.mi_row + (chunk_y << 4)) * MI_SIZE;
                        self.transform_tree(base_x, base_y, num4x4_w * 4, num4x4_h * 4, &mut s)?;
                        continue;
                    }
                    let base_x_block = (self.mi_col >> sub_x) * MI_SIZE;
                    let base_y_block = (self.mi_row >> sub_y) * MI_SIZE;
                    for y in (0..num4x4_h).step_by(step_y) {
                        for x in (0..num4x4_w).step_by(step_x) {
                            self.transform_block(
                                plane,
                                base_x_block,
                                base_y_block,
                                tx_sz,
                                x + ((chunk_x << 4) >> sub_x),
                                y + ((chunk_y << 4) >> sub_y),
                                &mut s,
                            )?;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Spec 5.11.36 `transform_tree( startX, startY, w, h )`, for the luma of an inter block.
    ///
    /// # Errors
    /// `Invalid` if a size of the tree is not a transform size (not reachable from the block
    /// sizes the syntax allows).
    fn transform_tree(
        &mut self,
        start_x: usize,
        start_y: usize,
        w: usize,
        h: usize,
        s: &mut ResidualScratch,
    ) -> Result<(), Error> {
        let max_x = self.fs.mi_cols * MI_SIZE;
        let max_y = self.fs.mi_rows * MI_SIZE;
        if start_x >= max_x || start_y >= max_y {
            return Ok(());
        }
        let row = start_y >> MI_SIZE_LOG2;
        let col = start_x >> MI_SIZE_LOG2;
        let luma_tx_sz = usize::from(self.fs.inter_tx_sizes[self.mi_idx(row, col)]);
        let luma_w = TX_WIDTH[luma_tx_sz];
        let luma_h = TX_HEIGHT[luma_tx_sz];
        if w <= luma_w && h <= luma_h {
            let tx_sz = find_tx_size(w, h).ok_or(Error::Invalid("transform tree size"))?;
            self.transform_block(0, start_x, start_y, tx_sz, 0, 0, s)
        } else if w > h {
            self.transform_tree(start_x, start_y, w / 2, h, s)?;
            self.transform_tree(start_x + w / 2, start_y, w / 2, h, s)
        } else if w < h {
            self.transform_tree(start_x, start_y, w, h / 2, s)?;
            self.transform_tree(start_x, start_y + h / 2, w, h / 2, s)
        } else {
            self.transform_tree(start_x, start_y, w / 2, h / 2, s)?;
            self.transform_tree(start_x + w / 2, start_y, w / 2, h / 2, s)?;
            self.transform_tree(start_x, start_y + h / 2, w / 2, h / 2, s)?;
            self.transform_tree(start_x + w / 2, start_y + h / 2, w / 2, h / 2, s)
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

    /// Spec 5.11.38 `get_plane_residual_size( subsize, plane )`. The caller has checked that the
    /// result is not `BLOCK_INVALID`.
    fn get_plane_residual_size(&self, subsize: usize, plane: usize) -> usize {
        let (sub_x, sub_y) = self.plane_subsampling(plane);
        SUBSAMPLED_SIZE[subsize][sub_x][sub_y]
    }

    /// Spec 5.11.35 `transform_block( plane, baseX, baseY, txSz, x, y )`. An inter block was
    /// predicted by `compute_prediction( )`, so only its residual is added here.
    fn transform_block(
        &mut self,
        plane: usize,
        base_x: usize,
        base_y: usize,
        tx_sz: usize,
        x: usize,
        y: usize,
        s: &mut ResidualScratch,
    ) -> Result<(), Error> {
        let start_x = base_x + 4 * x;
        let start_y = base_y + 4 * y;
        let (sub_x, sub_y) = self.plane_subsampling(plane);
        let row = (start_y << sub_y) >> MI_SIZE_LOG2;
        let col = (start_x << sub_x) >> MI_SIZE_LOG2;
        let sb_mask = if self.seq.use_128x128_superblock {
            31
        } else {
            15
        };
        let sub_block_mi_row = ((row & sb_mask) >> sub_y) as i32;
        let sub_block_mi_col = ((col & sb_mask) >> sub_x) as i32;
        let step_x = TX_WIDTH[tx_sz] >> MI_SIZE_LOG2;
        let step_y = TX_HEIGHT[tx_sz] >> MI_SIZE_LOG2;
        let max_x = (self.fs.mi_cols * MI_SIZE) >> sub_x;
        let max_y = (self.fs.mi_rows * MI_SIZE) >> sub_y;
        if start_x >= max_x || start_y >= max_y {
            return Ok(());
        }
        let tw = TX_WIDTH[tx_sz];
        let th = TX_HEIGHT[tx_sz];
        let bit_depth = u32::from(self.seq.bit_depth);

        let palette_size = if plane == 0 {
            self.palette_size_y
        } else {
            self.palette_size_uv
        };
        if self.is_inter {
            // Predicted by compute_prediction( ) (spec 5.11.35: only `!is_inter` predicts here).
        } else if palette_size > 0 {
            // predict_palette( plane, startX, startY, x, y, txSz ), spec 7.11.4.
            if y * 4 + th > 64 || x * 4 + tw > 64 {
                return Err(Error::Invalid("palette map out of range"));
            }
            let (palette, map) = match plane {
                0 => (&self.palette_colors_y, &*self.color_map_y),
                1 => (&self.palette_colors_u, &*self.color_map_uv),
                _ => (&self.palette_colors_v, &*self.color_map_uv),
            };
            let fp = &mut self.fs.curr_frame[plane];
            predict_palette(
                &mut fp.px,
                fp.stride,
                start_x,
                start_y,
                tw,
                th,
                palette,
                &map.as_flattened()[y * 4 * 64 + x * 4..],
                64,
            );
        } else {
            let is_cfl = plane > 0 && self.uv_mode == UV_CFL_PRED;
            let (mode, angle_delta) = if plane == 0 {
                (self.y_mode, self.angle_delta_y)
            } else if is_cfl {
                (DC_PRED, self.angle_delta_uv)
            } else {
                (self.uv_mode, self.angle_delta_uv)
            };
            let (avail_l, avail_u) = if plane == 0 {
                (self.avail_l, self.avail_u)
            } else {
                (self.avail_l_chroma, self.avail_u_chroma)
            };
            let use_filter_intra = plane == 0 && self.use_filter_intra;
            // Only the directional modes read haveAboveRt and haveBelowLft (through the edge
            // entries past w and h) and the filter type, so the others skip computing them.
            let dir = !use_filter_intra && (V_PRED..=D67_PRED).contains(&mode);
            let edges = IntraEdges {
                have_left: avail_l || x > 0,
                have_above: avail_u || y > 0,
                have_above_right: dir
                    && self.block_decoded_at(
                        plane,
                        sub_block_mi_row - 1,
                        sub_block_mi_col + step_x as i32,
                    ),
                have_below_left: dir
                    && self.block_decoded_at(
                        plane,
                        sub_block_mi_row + step_y as i32,
                        sub_block_mi_col - 1,
                    ),
            };
            let params = IntraParams {
                mode,
                angle_delta,
                log2w: TX_WIDTH_LOG2[tx_sz],
                log2h: TX_HEIGHT_LOG2[tx_sz],
                use_filter_intra,
                filter_intra_mode: self.filter_intra_mode,
                enable_intra_edge_filter: self.seq.enable_intra_edge_filter,
                smooth_neighbor: dir
                    && self.seq.enable_intra_edge_filter
                    && self.get_filter_type(plane),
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
                let alpha = if plane == 1 {
                    self.cfl_alpha_u
                } else {
                    self.cfl_alpha_v
                };
                let (luma, chroma) = self.fs.curr_frame.split_at_mut(1);
                let luma = &luma[0];
                let chroma = &mut chroma[plane - 1];
                predict_cfl(
                    &mut chroma.px,
                    chroma.stride,
                    &luma.px,
                    luma.stride,
                    start_x,
                    start_y,
                    tw,
                    th,
                    sub_x != 0,
                    sub_y != 0,
                    s.max_luma_w,
                    s.max_luma_h,
                    alpha,
                    bit_depth,
                    &mut self.itx.ac,
                );
            }
        }
        if plane == 0 && !self.is_inter {
            s.max_luma_w = start_x + step_x * 4;
            s.max_luma_h = start_y + step_y * 4;
        }

        if !self.skip {
            let (eob, plane_tx_type, region) = self.coeffs(plane, start_x, start_y, tx_sz)?;
            if eob > 0 {
                self.reconstruct_block(plane, start_x, start_y, tx_sz, plane_tx_type, region);
            }
        }

        let mi_cols = self.fs.mi_cols;
        let (r0, c0) = (row >> sub_y, col >> sub_x);
        let rows = step_y.min(self.fs.mi_rows.saturating_sub(r0));
        let cols = step_x.min(mi_cols.saturating_sub(c0));
        fill_rows(
            &mut self.fs.loopfilter_tx_sizes[plane],
            mi_cols,
            r0,
            c0,
            rows,
            cols,
            tx_sz as u8,
        );
        // BlockDecoded[ plane ][ y ][ x ] is stored at [ y + 1 ][ x + 1 ] (set_block_decoded);
        // the subblock position is not negative.
        let (bd_row, bd_col) = (sub_block_mi_row as usize + 1, sub_block_mi_col as usize + 1);
        for r in self.block_decoded[plane]
            .iter_mut()
            .skip(bd_row)
            .take(step_y)
        {
            let end = (bd_col + step_x).min(r.len());
            fill_cols(&mut r[bd_col.min(end)..end], true);
        }
        Ok(())
    }

    /// The inverse transform and sample update of the reconstruction process (spec 7.12.3) on
    /// the `Dequant` values that `coeffs` wrote into `self.itx` for the coded `region` (rows,
    /// columns) it returned. That region of `self.itx` is all zero again afterwards, as
    /// `coeffs` expects for the next transform block.
    fn reconstruct_block(
        &mut self,
        plane: usize,
        start_x: usize,
        start_y: usize,
        tx_sz: usize,
        plane_tx_type: usize,
        region: (usize, usize),
    ) {
        let p = self.recon_params(plane, tx_sz, plane_tx_type);
        let fp = &mut self.fs.curr_frame[plane];
        transform_dq(
            &mut fp.px,
            fp.stride,
            start_x,
            start_y,
            &p,
            region,
            &mut self.itx,
            crate::simd::best(),
        );
    }

    /// The [`ReconParams`] of a transform block (see [`recon_params`]).
    fn recon_params(&self, plane: usize, tx_sz: usize, plane_tx_type: usize) -> ReconParams {
        recon_params(
            self.fh,
            u32::from(self.seq.bit_depth),
            plane,
            self.segment_id,
            self.current_q_index,
            self.lossless,
            tx_sz,
            plane_tx_type,
        )
    }

    /// `get_filter_type( plane )` (spec 7.11.2.8).
    fn get_filter_type(&self, plane: usize) -> bool {
        let ssx = self.fs.subsampling_x != 0;
        let ssy = self.fs.subsampling_y != 0;
        let mut above_smooth = false;
        let mut left_smooth = false;
        let avail_u = if plane == 0 {
            self.avail_u
        } else {
            self.avail_u_chroma
        };
        let avail_l = if plane == 0 {
            self.avail_l
        } else {
            self.avail_l_chroma
        };
        if avail_u {
            let mut r = self.mi_row as isize - 1;
            let mut c = self.mi_col as isize;
            if plane > 0 {
                if ssx && self.mi_col & 1 == 0 {
                    c += 1;
                }
                if ssy && self.mi_row & 1 != 0 {
                    r -= 1;
                }
            }
            above_smooth = self.is_smooth(r, c, plane);
        }
        if avail_l {
            let mut r = self.mi_row as isize;
            let mut c = self.mi_col as isize - 1;
            if plane > 0 {
                if ssx && self.mi_col & 1 != 0 {
                    c -= 1;
                }
                if ssy && self.mi_row & 1 == 0 {
                    r += 1;
                }
            }
            left_smooth = self.is_smooth(r, c, plane);
        }
        above_smooth || left_smooth
    }

    /// `is_smooth( row, col, plane )` (spec 7.11.2.8). Every block of an intra frame is intra, so
    /// the `RefFrames` test of the spec never returns early. A position outside the frame is not
    /// smooth.
    fn is_smooth(&self, row: isize, col: isize, plane: usize) -> bool {
        let (Ok(row), Ok(col)) = (usize::try_from(row), usize::try_from(col)) else {
            return false;
        };
        if row >= self.fs.mi_rows || col >= self.fs.mi_cols {
            return false;
        }
        let i = self.mi_idx(row, col);
        let mode = if plane == 0 {
            self.fs.y_modes[i]
        } else {
            self.fs.uv_modes[i]
        };
        matches!(
            usize::from(mode),
            SMOOTH_PRED | SMOOTH_V_PRED | SMOOTH_H_PRED
        )
    }

    /// Spec 5.11.48 `get_tx_set( txSz )`.
    fn get_tx_set(&self, tx_sz: usize) -> usize {
        crate::ctx::get_tx_set(tx_sz, self.is_inter, self.fh.reduced_tx_set)
    }

    /// Spec 5.11.40 `compute_tx_type( plane, txSz, blockX, blockY )`, with `blockX` and `blockY`
    /// the `x4` and `y4` of the transform block. `luma_tx_type` is `TxTypes[ blockY ][ blockX ]`
    /// of the luma transform block just decoded (only read when `plane` is 0).
    fn compute_tx_type(
        &self,
        plane: usize,
        tx_sz: usize,
        block_x: usize,
        block_y: usize,
        luma_tx_type: usize,
    ) -> usize {
        if self.lossless || TX_SIZE_SQR_UP[tx_sz] > TX_32X32 {
            return DCT_DCT;
        }
        let tx_set = self.get_tx_set(tx_sz);
        if plane == 0 {
            return luma_tx_type;
        }
        if self.is_inter {
            let x4 = self.mi_col.max(block_x << self.fs.subsampling_x);
            let y4 = self.mi_row.max(block_y << self.fs.subsampling_y);
            let tx_type = self
                .fs
                .tx_types
                .get(self.mi_idx(y4, x4))
                .map_or(DCT_DCT, |&t| usize::from(t));
            return if is_tx_type_in_set_inter(tx_set, tx_type) {
                tx_type
            } else {
                DCT_DCT
            };
        }
        let tx_type = MODE_TO_TXFM[self.uv_mode];
        if is_tx_type_in_set(tx_set, tx_type) {
            tx_type
        } else {
            DCT_DCT
        }
    }

    /// Spec 5.11.47 `transform_type( x4, y4, txSz )`: returns `TxType`. The caller stores it in
    /// `TxTypes` for an inter block.
    fn transform_type(&mut self, tx_sz: usize) -> usize {
        let set = self.get_tx_set(tx_sz);
        let qindex = self
            .fh
            .get_qindex(true, self.segment_id, self.current_q_index);
        if set == TX_SET_DCTONLY || qindex <= 0 {
            return DCT_DCT;
        }
        let sqr = TX_SIZE_SQR[tx_sz];
        if self.is_inter {
            // set 1 is only chosen for 4x4 and 8x8 squares (get_tx_set).
            return match set {
                TX_SET_INTER_1 => {
                    let sym = self.sd.read_cdf(&mut self.cdf.inter_tx_type_set1_cdf[sqr]);
                    TX_TYPE_INTER_INV_SET1[sym]
                }
                TX_SET_INTER_2 => {
                    let sym = self.sd.read_cdf(&mut self.cdf.inter_tx_type_set2_cdf);
                    TX_TYPE_INTER_INV_SET2[sym]
                }
                _ => {
                    let sym = self.sd.read_cdf(&mut self.cdf.inter_tx_type_set3_cdf[sqr]);
                    TX_TYPE_INTER_INV_SET3[sym]
                }
            };
        }
        let intra_dir = if self.use_filter_intra {
            FILTER_INTRA_MODE_TO_INTRA_DIR[self.filter_intra_mode]
        } else {
            self.y_mode
        };
        // set 1 is only chosen for 4x4 and 8x8 squares, set 2 for at most 16x16 (get_tx_set).
        if set == TX_SET_INTRA_1 {
            let sym = self
                .sd
                .read_cdf(&mut self.cdf.intra_tx_type_set1_cdf[sqr][intra_dir]);
            TX_TYPE_INTRA_INV_SET1[sym]
        } else {
            let sym = self
                .sd
                .read_cdf(&mut self.cdf.intra_tx_type_set2_cdf[sqr][intra_dir]);
            TX_TYPE_INTRA_INV_SET2[sym]
        }
    }

    /// `TxTypes[ y4 + j ][ x4 + i ] = tx_type` for the transform block (spec 5.11.39 and
    /// 5.11.47); positions outside the frame are not stored.
    fn set_tx_types(&mut self, x4: usize, y4: usize, tx_sz: usize, tx_type: usize) {
        let mi_cols = self.fs.mi_cols;
        let rows = (TX_HEIGHT[tx_sz] >> 2).min(self.fs.mi_rows.saturating_sub(y4));
        let cols = (TX_WIDTH[tx_sz] >> 2).min(mi_cols.saturating_sub(x4));
        fill_rows(
            &mut self.fs.tx_types,
            mi_cols,
            y4,
            x4,
            rows,
            cols,
            tx_type as u8,
        );
    }

    /// The `ctx` of `all_zero` (spec 9.3).
    fn all_zero_ctx(&self, plane: usize, x4: usize, y4: usize, tx_sz: usize) -> usize {
        let (sub_x, sub_y) = self.plane_subsampling(plane);
        let max_x4 = self.fs.mi_cols >> sub_x;
        let max_y4 = self.fs.mi_rows >> sub_y;
        let w4 = TX_WIDTH[tx_sz] >> 2;
        let h4 = TX_HEIGHT[tx_sz] >> 2;
        crate::ctx::all_zero_ctx(
            plane,
            tx_sz,
            self.get_plane_residual_size(self.mi_size, plane),
            ctx_run(&self.above_level_context[plane], x4, w4, max_x4),
            ctx_run(&self.left_level_context[plane], y4, h4, max_y4),
            ctx_run(&self.above_dc_context[plane], x4, w4, max_x4),
            ctx_run(&self.left_dc_context[plane], y4, h4, max_y4),
        )
    }

    /// The `ctx` of `dc_sign` (spec 9.3).
    fn dc_sign_ctx(&self, plane: usize, x4: usize, y4: usize, w4: usize, h4: usize) -> usize {
        let (sub_x, sub_y) = self.plane_subsampling(plane);
        let max_x4 = self.fs.mi_cols >> sub_x;
        let max_y4 = self.fs.mi_rows >> sub_y;
        crate::ctx::dc_sign_ctx(
            ctx_run(&self.above_dc_context[plane], x4, w4, max_x4),
            ctx_run(&self.left_dc_context[plane], y4, h4, max_y4),
        )
    }

    /// Spec 5.11.39 `coeffs( plane, startX, startY, txSz )`: writes `Dequant` (spec 7.12.3) of
    /// each nonzero coefficient of the spec's `Quant[ ]` into `self.itx` and fills the above /
    /// left level and dc contexts. Returns `eob`, `PlaneTxType` and the coded region of
    /// `Quant[ ]` (rows, columns; see `recon::reconstruct_region`).
    ///
    /// `self.quant` (the levels and the list of nonzero positions here), `self.levels` and the
    /// `Dequant` values of `self.itx` are all zero on entry (they start zeroed and only ever
    /// hold one transform block): the levels and `self.quant` are cleared here as the sign loop
    /// reads them, and the `Dequant` region by `reconstruct_block` (called for every block
    /// with eob > 0), so no block clears the whole arrays.
    ///
    /// # Errors
    /// `Invalid` when `golomb_length_bit` is 0 at `length` 20 (spec 6.10.35 conformance).
    fn coeffs(
        &mut self,
        plane: usize,
        start_x: usize,
        start_y: usize,
        tx_sz: usize,
    ) -> Result<(usize, usize, (usize, usize)), Error> {
        let x4 = start_x >> 2;
        let y4 = start_y >> 2;
        let w4 = TX_WIDTH[tx_sz] >> 2;
        let h4 = TX_HEIGHT[tx_sz] >> 2;
        let tx_sz_ctx = tx_sz_ctx(tx_sz);
        let ptype = usize::from(plane > 0);

        let mut eob = 0usize;
        let mut cul_level = 0u32;
        let mut dc_category = 0u8;
        let mut plane_tx_type = DCT_DCT;
        // The coded region: the last nonzero row and column of Quant[ ], plus 1 (at least 1).
        let (mut rows, mut cols) = (1, 1);

        let ctx = self.all_zero_ctx(plane, x4, y4, tx_sz);
        let all_zero = self.sd.read_cdf(&mut self.cdf.txb_skip_cdf[tx_sz_ctx][ctx]) != 0;
        if all_zero {
            if plane == 0 && self.is_inter {
                self.set_tx_types(x4, y4, tx_sz, DCT_DCT);
            }
        } else {
            let luma_tx_type = if plane == 0 {
                let tx_type = self.transform_type(tx_sz);
                if self.is_inter {
                    self.set_tx_types(x4, y4, tx_sz, tx_type);
                }
                tx_type
            } else {
                DCT_DCT
            };
            plane_tx_type = self.compute_tx_type(plane, tx_sz, x4, y4, luma_tx_type);
            let tx_class = get_tx_class(plane_tx_type);
            let scan = get_scan(tx_sz, plane_tx_type);

            let eob_multisize = TX_WIDTH_LOG2[tx_sz].min(5) + TX_HEIGHT_LOG2[tx_sz].min(5) - 4;
            let ctx = usize::from(tx_class != TX_CLASS_2D);
            let eob_pt = 1 + match eob_multisize {
                0 => self.sd.read_cdf(&mut self.cdf.eob_pt_16_cdf[ptype][ctx]),
                1 => self.sd.read_cdf(&mut self.cdf.eob_pt_32_cdf[ptype][ctx]),
                2 => self.sd.read_cdf(&mut self.cdf.eob_pt_64_cdf[ptype][ctx]),
                3 => self.sd.read_cdf(&mut self.cdf.eob_pt_128_cdf[ptype][ctx]),
                4 => self.sd.read_cdf(&mut self.cdf.eob_pt_256_cdf[ptype][ctx]),
                5 => self.sd.read_cdf(&mut self.cdf.eob_pt_512_cdf[ptype]),
                _ => self.sd.read_cdf(&mut self.cdf.eob_pt_1024_cdf[ptype]),
            };
            eob = if eob_pt < 2 {
                eob_pt
            } else {
                (1 << (eob_pt - 2)) + 1
            };
            if eob_pt >= 3 {
                let eob_extra = self
                    .sd
                    .read_cdf(&mut self.cdf.eob_extra_cdf[tx_sz_ctx][ptype][eob_pt - 3])
                    != 0;
                if eob_extra {
                    eob += 1 << (eob_pt - 3);
                }
                for i in 1..(eob_pt - 2) {
                    if self.sd.read_bool() {
                        eob += 1 << (eob_pt - 2 - 1 - i);
                    }
                }
            }

            // The first symbol read below is at scan index eob - 1, so refusing a too long eob
            // here reads the same symbols as refusing it there.
            let scan = scan
                .get(..eob)
                .ok_or(Error::Invalid("eob beyond the scan"))?;
            // The per-tx-size setup, hoisted out of the coefficient loops.
            let lc = LevelCtx::new(tx_sz, tx_class);
            let eob_cdf = &mut self.cdf.coeff_base_eob_cdf[tx_sz_ctx][ptype]
                [coeff_base_eob_ctx(tx_sz, eob - 1)];
            let base_cdfs = &mut self.cdf.coeff_base_cdf[tx_sz_ctx][ptype];
            let br_cdfs = &mut self.cdf.coeff_br_cdf[tx_sz_ctx.min(TX_32X32)][ptype];
            let (sd, levels, quant) = (&mut self.sd, &mut self.levels[..], &mut self.quant[..]);
            let mut pos = match tx_class {
                TX_CLASS_2D => read_levels::<TX_CLASS_2D>(
                    sd, &lc, scan, eob_cdf, base_cdfs, br_cdfs, levels, quant,
                ),
                TX_CLASS_HORIZ => read_levels::<TX_CLASS_HORIZ>(
                    sd, &lc, scan, eob_cdf, base_cdfs, br_cdfs, levels, quant,
                ),
                _ => read_levels::<TX_CLASS_VERT>(
                    sd, &lc, scan, eob_cdf, base_cdfs, br_cdfs, levels, quant,
                ),
            };

            // Reads no symbol, so it can run before the loop that needs it.
            let dc_ctx = self.dc_sign_ctx(plane, x4, y4, w4, h4);
            let dequant = Dequant::new(&self.recon_params(plane, tx_sz, plane_tx_type));
            let levels = &mut self.levels[..];
            let quant = &mut self.quant[..];
            let dq = &mut self.itx.dq;
            // The sign pass visits the nonzero positions in scan order (see `read_levels`).
            loop {
                let packed = quant[pos];
                let next = (packed & 0x7FF) as usize;
                let mut q = packed >> 11;
                let row = pos >> lc.bwl;
                levels[pos + row * TX_PAD] = 0;
                let sign = if pos == 0 {
                    self.sd.read_cdf(&mut self.cdf.dc_sign_cdf[ptype][dc_ctx]) != 0
                } else {
                    self.sd.read_bool()
                };
                if q > (NUM_BASE_LEVELS + COEFF_BASE_RANGE) as i32 {
                    let mut length = 0;
                    loop {
                        length += 1;
                        if self.sd.read_bool() {
                            break;
                        }
                        if length == 20 {
                            // Back to all zero for the next tile decoder that reuses them.
                            levels.fill(0);
                            quant.fill(0);
                            dq.fill(0);
                            return Err(Error::Invalid("golomb_length_bit"));
                        }
                    }
                    let mut x = 1i32;
                    for _ in 0..length - 1 {
                        x = (x << 1) | i32::from(self.sd.read_bool());
                    }
                    q = x + (COEFF_BASE_RANGE + NUM_BASE_LEVELS) as i32;
                }
                // q is at least 1 here.
                if pos == 0 {
                    dc_category = if sign { 1 } else { 2 };
                }
                q &= 0xFFFFF;
                cul_level += q as u32;
                let col = pos - (row << lc.bwl);
                if q != 0 {
                    rows = rows.max(row + 1);
                    cols = cols.max(col + 1);
                }
                // Dequant[ row ][ col ] at once (spec 7.12.3), so only the nonzero coefficients
                // are dequantized; row and col are below 32, so the mask changes nothing.
                if let Some(d) = &dequant {
                    dq[(col * DQ_STRIDE + row) & (DQ_LEN - 1)] =
                        d.coef(if sign { -q } else { q }, pos);
                }
                quant[pos] = 0;
                if next == 0 {
                    break;
                }
                pos = next;
            }
            cul_level = cul_level.min(63);
        }

        let cul_level = cul_level as u8;
        set_ctx(&mut self.above_level_context[plane], x4, w4, cul_level);
        set_ctx(&mut self.above_dc_context[plane], x4, w4, dc_category);
        set_ctx(&mut self.left_level_context[plane], y4, h4, cul_level);
        set_ctx(&mut self.left_dc_context[plane], y4, h4, dc_category);
        Ok((eob, plane_tx_type, (rows, cols)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `read_levels` links the nonzero positions with 0 as the end mark and never links to
    /// position 0, which needs every scan to start at 0.
    #[test]
    fn every_scan_starts_at_position_0() {
        for tx_sz in 0..TX_SIZES_ALL {
            for tx_type in 0..TX_TYPES {
                assert_eq!(
                    get_scan(tx_sz, tx_type)[0],
                    0,
                    "tx_sz {tx_sz} type {tx_type}"
                );
            }
        }
    }

    #[test]
    fn tx_type_sets_of_intra_blocks() {
        assert!(is_tx_type_in_set(TX_SET_INTRA_1, IDTX));
        assert!(is_tx_type_in_set(TX_SET_INTRA_1, H_DCT));
        assert!(!is_tx_type_in_set(TX_SET_INTRA_2, H_DCT));
        assert!(is_tx_type_in_set(TX_SET_INTRA_2, ADST_ADST));
        assert!(!is_tx_type_in_set(TX_SET_DCTONLY, ADST_DCT));
    }

    #[test]
    fn set_ctx_clamps() {
        let mut v = vec![7u8; 4];
        set_ctx(&mut v, 2, 8, 0);
        assert_eq!(v, [7, 7, 0, 0]);
        set_ctx(&mut v, 9, 2, 1);
        assert_eq!(v, [7, 7, 0, 0]);
    }
}
