//! Intra block copy (spec 5.11.7 `use_intrabc` branch of `intra_frame_mode_info( )`): the motion
//! vector prediction of `find_mv_stack( 0 )` (7.10.2, the general one of `src/mvpred.rs` with
//! `RefFrame` equal to `INTRA_FRAME`, `NONE`) and `assign_mv( 0 )` (5.11.26). `read_mv` and
//! `read_mv_component` (5.11.31, 5.11.32) are the ones of every inter block (`src/inter.rs` has
//! the rest of the inter syntax).
//!
//! Also `compute_prediction( )` (5.11.33) with the inter prediction process (7.11.3.1) of every
//! inter block, an intra block copy block (reference `CurrFrame`, bilinear filter) or a block of
//! an inter frame, on the functions of `src/mc.rs` and `src/warp.rs`, with OBMC (7.11.3.9).
//!
//! What an intra frame lets this module leave out of the spec text: `force_integer_mv` is 1 and
//! `allow_high_precision_mv` is 0, so `read_mv_component` reads no fractional bits there, and
//! `Mvs` and the neighbours' `IsInters` are only set for intrabc blocks.

use crate::consts::*;
use crate::error::Error;
use crate::frame::FrameState;
use crate::header::{FrameHeader, get_relative_dist};
use crate::mc::{self, PRED_LEN, RefPlane};
use crate::mvpred::{Block, MvStack, find_mv_stack, narrow_mv};
use crate::predict::{IntraEdges, IntraParams, predict_intra_simd};
use crate::simd::Simd;
use crate::tables::{
    BLOCK_HEIGHT, BLOCK_WIDTH, MI_HEIGHT_LOG2, MI_WIDTH_LOG2, NUM_4X4_BLOCKS_HIGH,
    NUM_4X4_BLOCKS_WIDE, SUBSAMPLED_SIZE,
};
use crate::tile::TileDecoder;
use crate::warp::{block_warp, setup_shear};

impl TileDecoder<'_> {
    /// This block, with `RefFrame` (`self.ref_frame`), for the processes of `src/mvpred.rs`.
    pub(crate) fn block(&self) -> Block<'_> {
        Block {
            fs: self.fs,
            fh: self.fh,
            rows: self.mi_row_start..self.mi_row_end,
            cols: self.mi_col_start..self.mi_col_end,
            mi_row: self.mi_row,
            mi_col: self.mi_col,
            mi_size: self.mi_size,
            ref_frame: self.ref_frame,
            motion_field: self
                .fs
                .motion_field
                .as_ref()
                .map_or(&[][..], |m| m.v.as_slice()),
        }
    }

    /// The `use_intrabc` part of spec 5.11.7: `find_mv_stack( 0 )` then `assign_mv( 0 )`. Sets
    /// `Mv[ 0 ]` (`self.mv`).
    ///
    /// # Errors
    /// `Invalid` for a vector outside the range of `is_mv_valid( )`.
    pub(crate) fn intrabc_mode_info(&mut self) -> Result<(), Error> {
        let st = find_mv_stack::<false>(&self.block());
        self.assign_mv(&st)
    }

    /// Spec 5.11.26 `assign_mv( 0 )` for `use_intrabc` (`compMode` is `NEWMV`): the prediction
    /// `PredMv[ 0 ]`, then `read_mv( 0 )`.
    fn assign_mv(&mut self, st: &MvStack) -> Result<(), Error> {
        let mut pred_mv = st.mv[0][0];
        if pred_mv == [0, 0] {
            pred_mv = st.mv[1][0];
        }
        if pred_mv == [0, 0] {
            let sb_size = if self.seq.use_128x128_superblock {
                BLOCK_128X128
            } else {
                BLOCK_64X64
            };
            let sb_size4 = NUM_4X4_BLOCKS_HIGH[sb_size];
            if (self.mi_row as isize) - (sb_size4 as isize) < self.mi_row_start as isize {
                pred_mv = [0, -((sb_size4 * MI_SIZE + INTRABC_DELAY_PIXELS) as i32) * 8];
            } else {
                pred_mv = [-((sb_size4 * MI_SIZE * 8) as i32), 0];
            }
        }
        self.mv = [self.read_mv(pred_mv)?, [0; 2]];
        Ok(())
    }

    /// Spec 5.11.31 `read_mv( ref )` for the prediction `pred_mv` (`PredMv[ ref ]`), with `MvCtx`
    /// equal to `MV_INTRABC_CONTEXT` for an intra block copy block, else 0: returns `Mv[ ref ]`,
    /// after the range check of the assign mv semantics, narrowed to the `i16` of `Mvs`.
    ///
    /// # Errors
    /// `Invalid` for a component outside `(-2^14, 2^14)`.
    pub(crate) fn read_mv(&mut self, pred_mv: [i32; 2]) -> Result<[i16; 2], Error> {
        let ctx = if self.use_intrabc {
            MV_INTRABC_CONTEXT
        } else {
            0
        };
        let mut diff_mv = [0i32; 2];
        let mv_joint = self.sd.read_cdf(&mut self.cdf.mv_joint_cdf[ctx]);
        if mv_joint == MV_JOINT_HZVNZ || mv_joint == MV_JOINT_HNZVNZ {
            diff_mv[0] = self.read_mv_component(ctx, 0);
        }
        if mv_joint == MV_JOINT_HNZVZ || mv_joint == MV_JOINT_HNZVNZ {
            diff_mv[1] = self.read_mv_component(ctx, 1);
        }
        // A difference is below 2^15; the sum saturates, and narrow_mv refuses it.
        narrow_mv([
            pred_mv[0].saturating_add(diff_mv[0]),
            pred_mv[1].saturating_add(diff_mv[1]),
        ])
    }

    /// Spec 5.11.32 `read_mv_component( comp )` with `MvCtx` equal to `ctx`. Without
    /// `force_integer_mv` it reads `mv_class0_fr` or `mv_fr` (else 3), with
    /// `allow_high_precision_mv` `mv_class0_hp` or `mv_hp` (else 1).
    fn read_mv_component(&mut self, ctx: usize, comp: usize) -> i32 {
        let (force_integer_mv, high_precision) =
            (self.fh.force_integer_mv, self.fh.allow_high_precision_mv);
        let mv_sign = self.sd.read_cdf(&mut self.cdf.mv_sign_cdf[ctx][comp]) != 0;
        let mv_class = self.sd.read_cdf(&mut self.cdf.mv_class_cdf[ctx][comp]);
        let mag = if mv_class == MV_CLASS_0 {
            let bit = self.sd.read_cdf(&mut self.cdf.mv_class0_bit_cdf[ctx][comp]);
            let fr = if force_integer_mv {
                3
            } else {
                self.sd
                    .read_cdf(&mut self.cdf.mv_class0_fr_cdf[ctx][comp][bit & 1])
            };
            let hp = if high_precision {
                self.sd.read_cdf(&mut self.cdf.mv_class0_hp_cdf[ctx][comp])
            } else {
                1
            };
            (((bit << 3) | (fr << 1) | hp) + 1) as i32
        } else {
            let mut d = 0usize;
            for i in 0..mv_class {
                let mv_bit = self.sd.read_cdf(&mut self.cdf.mv_bit_cdf[ctx][comp][i]);
                d |= mv_bit << i;
            }
            let mag = CLASS0_SIZE << (mv_class + 2);
            let fr = if force_integer_mv {
                3
            } else {
                self.sd.read_cdf(&mut self.cdf.mv_fr_cdf[ctx][comp])
            };
            let hp = if high_precision {
                self.sd.read_cdf(&mut self.cdf.mv_hp_cdf[ctx][comp])
            } else {
                1
            };
            // mv_class is at most 10: below 2^15.
            (mag + ((d << 3) | (fr << 1) | hp) + 1) as i32
        };
        if mv_sign { -mag } else { mag }
    }

    /// Spec 5.11.33 `compute_prediction( )` of an inter block (`is_inter` 1), intra block copy
    /// included.
    ///
    /// A `LOCALWARP` block first makes its `LocalWarpParams` (the warp estimation of 7.11.3.8 and
    /// the shear check of 7.11.3.6, which 7.11.3.1 runs with the luma plane); `predict_inter`
    /// warps with them, or with the global model, where `useWarp` says so. An `OBMC` block then
    /// blends the predictions of its neighbours into each plane block (7.11.3.9).
    ///
    /// An inter-intra block (`IsInterIntra`, `RefFrame[ 1 ]` equal to `INTRA_FRAME`) first predicts
    /// each plane block with the intra mode of its `interintra_mode`, which `predict_inter` then
    /// blends with the inter prediction.
    ///
    /// Each plane block is predicted by `predict_inter` with the motion of this block, unless it
    /// is the chroma of several luma blocks (a block narrower or shorter than 8 luma samples with
    /// subsampling) none of which is intra (`someUseIntra` 0): then each part is predicted with
    /// the motion of the luma block at its place (`candRow`, `candCol`). Every block of an intra
    /// frame is intra (`RefFrames[ ][ ][ 0 ]` is `INTRA_FRAME`), so an intra block copy block
    /// always predicts the whole plane block with its own vector.
    ///
    /// # Errors
    /// `Invalid` if the chroma block size is `BLOCK_INVALID` (a 4:2:2 stream the spec forbids) or
    /// a reference has no samples for the plane.
    pub(crate) fn compute_prediction(&mut self) -> Result<(), Error> {
        let local = self.local_warp_params();
        let planes = if self.has_chroma { 3 } else { 1 };
        for plane in 0..planes {
            let (sub_x, sub_y) = if plane > 0 {
                (self.fs.subsampling_x, self.fs.subsampling_y)
            } else {
                (0, 0)
            };
            let plane_sz = SUBSAMPLED_SIZE[self.mi_size][sub_x][sub_y];
            if plane_sz >= BLOCK_SIZES {
                return Err(Error::Invalid("invalid chroma block size"));
            }
            let num4x4_w = NUM_4X4_BLOCKS_WIDE[plane_sz];
            let num4x4_h = NUM_4X4_BLOCKS_HIGH[plane_sz];
            let base_x = (self.mi_col >> sub_x) * MI_SIZE;
            let base_y = (self.mi_row >> sub_y) * MI_SIZE;
            if self.ref_frame[1] == INTRA_FRAME as i8 {
                let log2w = MI_SIZE_LOG2 + MI_WIDTH_LOG2[plane_sz];
                let log2h = MI_SIZE_LOG2 + MI_HEIGHT_LOG2[plane_sz];
                self.predict_interintra_intra(plane, (base_x, base_y), (log2w, log2h));
            }
            let (cand, pred) = pred_parts::<false>(
                self.fs,
                (self.mi_row, self.mi_col, self.mi_size),
                (sub_x, sub_y),
            );
            // pred is at least 2 x 2 samples: the smallest block is 4 x 4 luma samples.
            for (r, y) in (0..num4x4_h * 4).step_by(pred.1).enumerate() {
                for (c, x) in (0..num4x4_w * 4).step_by(pred.0).enumerate() {
                    let at = (base_x + x, base_y + y);
                    self.predict_inter(plane, at, pred, (cand.0 + r, cand.1 + c), local)?;
                }
            }
            // An OBMC block is at least 8x8, so pred is the whole plane block.
            if self.motion_mode == OBMC {
                self.overlapped_mc(plane, pred)?;
            }
        }
        Ok(())
    }

    /// Spec 7.11.3.9 overlapped motion compensation process for plane `plane` of this block,
    /// whose `w x h` prediction is in `CurrFrame`: the predictions with the first motion vector
    /// and the filters of up to 4 inter blocks above (when the plane block is at least
    /// `BLOCK_8X8`) and then up to 4 on the left are blended into it. The neighbours are read in
    /// the coordinates of this state ([`Self::predict_overlap`] takes the frame position).
    ///
    /// # Errors
    /// As [`Self::predict_overlap`].
    fn overlapped_mc(&mut self, plane: usize, (w, h): (usize, usize)) -> Result<(), Error> {
        let (sub_x, sub_y) = if plane > 0 {
            (self.fs.subsampling_x, self.fs.subsampling_y)
        } else {
            (0, 0)
        };
        let (row, col, size) = (self.mi_row, self.mi_col, self.mi_size);
        if self.avail_u && SUBSAMPLED_SIZE[size][sub_x][sub_y] >= BLOCK_8X8 {
            let end = (col + NUM_4X4_BLOCKS_WIDE[size]).min(self.fs.mi_cols);
            let (mut x4, mut count) = (col, 0);
            while count < MI_WIDTH_LOG2[size].min(4) && x4 < end {
                let cand = (row - 1, x4 | 1);
                let idx = self.mi_idx(cand.0, cand.1);
                let cand_sz = self.fs.mi_sizes.get(idx).copied().unwrap_or(0);
                let step4 = NUM_4X4_BLOCKS_WIDE[usize::from(cand_sz)].clamp(2, 16);
                if self.fs.ref_frame(idx, 0) > INTRA_FRAME as i8 {
                    count += 1;
                    let pred_w = w.min((step4 * MI_SIZE) >> sub_x);
                    let pred_h = (h >> 1).min(32 >> sub_y);
                    self.predict_overlap(plane, cand, (x4, row), (pred_w, pred_h), false)?;
                }
                x4 += step4;
            }
        }
        if self.avail_l {
            let end = (row + NUM_4X4_BLOCKS_HIGH[size]).min(self.fs.mi_rows);
            let (mut y4, mut count) = (row, 0);
            while count < MI_HEIGHT_LOG2[size].min(4) && y4 < end {
                let cand = (y4 | 1, col - 1);
                let idx = self.mi_idx(cand.0, cand.1);
                let cand_sz = self.fs.mi_sizes.get(idx).copied().unwrap_or(0);
                let step4 = NUM_4X4_BLOCKS_HIGH[usize::from(cand_sz)].clamp(2, 16);
                if self.fs.ref_frame(idx, 0) > INTRA_FRAME as i8 {
                    count += 1;
                    let pred_w = (w >> 1).min(32 >> sub_x);
                    let pred_h = h.min((step4 * MI_SIZE) >> sub_y);
                    self.predict_overlap(plane, cand, (col, y4), (pred_w, pred_h), true)?;
                }
                y4 += step4;
            }
        }
        Ok(())
    }

    /// `predict_overlap( )` of spec 7.11.3.9: the `w x h` region of plane `plane` at mode info
    /// `(x4, y4)` (in the coordinates of this state) is predicted with the first motion vector,
    /// the reference and the filters of the neighbour at `cand`, through `Clip1`, then
    /// blended into `CurrFrame` (7.11.3.10) with `get_obmc_mask( )` by row, or by column for the
    /// `left` neighbour. The scaling (7.11.3.3) takes the region's position in the frame.
    ///
    /// # Errors
    /// `Invalid` for a reference without the plane, or a tile decoder without the prediction
    /// scratch.
    fn predict_overlap(
        &mut self,
        plane: usize,
        (cand_row, cand_col): (usize, usize),
        (x4, y4): (usize, usize),
        (w, h): (usize, usize),
        left: bool,
    ) -> Result<(), Error> {
        let missing = Error::Invalid("inter prediction without its reference or scratch");
        if w == 0 || h == 0 {
            return Ok(());
        }
        let idx = self.mi_idx(cand_row, cand_col);
        let fs = &*self.fs;
        let (sub_x, sub_y) = if plane > 0 {
            (fs.subsampling_x, fs.subsampling_y)
        } else {
            (0, 0)
        };
        let mv = fs.mvs.get(idx).map_or([0; 2], |m| m[0]);
        let filter = fs.interp_filters.get(idx).copied().unwrap_or_default();
        let r = fs.ref_frame(idx, 0);
        let (src, ref_size) = reference(fs, r, plane).ok_or(missing)?;
        let (x, y) = ((x4 * MI_SIZE) >> sub_x, (y4 * MI_SIZE) >> sub_y);
        let pos_x = x + ((fs.mi_col0 * MI_SIZE) >> sub_x);
        let pos_y = y + ((fs.mi_row0 * MI_SIZE) >> sub_y);
        let frame_size = (self.fh.frame_width, self.fh.frame_height);
        let pos = mc::scale_mv::<false>((pos_x, pos_y), mv, (sub_x, sub_y), ref_size, frame_size);
        let bit_depth = u32::from(fs.bit_depth);
        let round = mc::rounding(bit_depth, false);
        let (p, rest) = self
            .pred_scratch
            .split_at_mut_checked(PRED_LEN)
            .ok_or(missing)?;
        let (_, rest) = rest.split_at_mut_checked(PRED_LEN).ok_or(missing)?;
        let (mask, tmp) = rest.split_at_mut_checked(PRED_LEN).ok_or(missing)?;
        let simd = crate::simd::best();
        crate::simd::mc::prep(simd, &src, pos, (w, h), filter, round, p, tmp);
        // The mask blend of an inter-intra block is the blend of 7.11.3.10, with Clip1, given the
        // weights as a w x h mask.
        let weights = mc::obmc_mask(if left { w } else { h });
        for (i, row) in mask.chunks_exact_mut(w).take(h).enumerate() {
            for (j, m) in row.iter_mut().enumerate() {
                let k = if left { j } else { i };
                *m = weights.get(k).map_or(64, |&v| i32::from(v));
            }
        }
        let m = mc::Mask {
            m: mask,
            stride: w,
            sub: (0, 0),
        };
        let dst = self.fs.curr_frame.get_mut(plane).ok_or(missing)?;
        mc::mask_blend_intra(&mut dst.px, dst.stride, (x, y), (w, h), p, &m, bit_depth);
        Ok(())
    }

    /// The `predict_intra( )` (7.11.2) of an inter-intra block in 5.11.33: the
    /// `(1 << log2w) x (1 << log2h)` plane block at `(x, y)` of `CurrFrame` with `DC_PRED`,
    /// `V_PRED`, `H_PRED` or `SMOOTH_PRED` for `interintra_mode` `II_DC_PRED`, `II_V_PRED`,
    /// `II_H_PRED` or `II_SMOOTH_PRED`, no angle delta and no filter intra.
    ///
    /// `haveAboveRt`, `haveBelowLft` and the filter type are given as 0: none of these modes reads
    /// them. They only matter for the edges past the block (`numPx` of the directional modes other
    /// than `V_PRED` and `H_PRED`), and for the edge filter and upsampling, which the angles 90 and
    /// 180 of `V_PRED` and `H_PRED` skip.
    fn predict_interintra_intra(
        &mut self,
        plane: usize,
        (x, y): (usize, usize),
        (log2w, log2h): (usize, usize),
    ) {
        let mode = match self.interintra_mode {
            II_DC_PRED => DC_PRED,
            II_V_PRED => V_PRED,
            II_H_PRED => H_PRED,
            _ => SMOOTH_PRED,
        };
        let (sub_x, sub_y) = if plane > 0 {
            (self.fs.subsampling_x, self.fs.subsampling_y)
        } else {
            (0, 0)
        };
        let (have_left, have_above) = if plane == 0 {
            (self.avail_l, self.avail_u)
        } else {
            (self.avail_l_chroma, self.avail_u_chroma)
        };
        let edges = IntraEdges {
            have_left,
            have_above,
            have_above_right: false,
            have_below_left: false,
        };
        let params = IntraParams {
            mode,
            angle_delta: 0,
            log2w,
            log2h,
            use_filter_intra: false,
            filter_intra_mode: 0,
            enable_intra_edge_filter: self.seq.enable_intra_edge_filter,
            smooth_neighbor: false,
            max_x: ((self.fs.mi_cols * MI_SIZE) >> sub_x).saturating_sub(1),
            max_y: ((self.fs.mi_rows * MI_SIZE) >> sub_y).saturating_sub(1),
            bit_depth: u32::from(self.seq.bit_depth),
        };
        let Some(p) = self.fs.curr_frame.get_mut(plane) else {
            return;
        };
        predict_intra_simd(
            crate::simd::best(),
            &mut p.px,
            p.stride,
            x,
            y,
            edges,
            &params,
            &mut self.itx.edges,
        );
    }

    /// Spec 7.11.3.1 inter prediction process without OBMC (which `compute_prediction( )` runs
    /// after it), `predict_inter( plane, x, y, w, h, candRow, candCol )`: the `w x h` block at
    /// `(x, y)` of plane `plane` of this state's `CurrFrame`, from one reference or from two with
    /// the compound average, the distance weights (7.11.3.15) or a mask (wedge 7.11.3.11,
    /// difference weight 7.11.3.12), or from one reference blended into the intra prediction of an
    /// inter-intra block (7.11.3.13), each mask through the mask blend (7.11.3.14). Intra block
    /// copy predicts from `CurrFrame` itself (`refIdx` -1) with the bilinear filter, the blocks of
    /// an inter frame from `FrameState::refs`. Each reference's prediction is the block warp
    /// (7.11.3.5) where `useWarp` is not 0 ([`warp_model`], `local` being the block's
    /// `LocalWarpParams` when `LocalValid` is 1), else the translational one of
    /// [`predict_translation`] (7.11.3.3, 7.11.3.4).
    ///
    /// The wedge and difference weight masks are made for the luma plane only and kept in the
    /// scratch for the chroma planes, which `compute_prediction( )` predicts after it.
    ///
    /// # Errors
    /// `Invalid` for a reference without the plane, or a tile decoder without the prediction
    /// scratch.
    fn predict_inter(
        &mut self,
        plane: usize,
        (x, y): (usize, usize),
        (w, h): (usize, usize),
        (cand_row, cand_col): (usize, usize),
        local: Option<[i32; 6]>,
    ) -> Result<(), Error> {
        let missing = Error::Invalid("inter prediction without its reference or scratch");
        let idx = self.mi_idx(cand_row, cand_col);
        let fs = &*self.fs;
        let refs = [fs.ref_frame(idx, 0), fs.ref_frame(idx, 1)];
        let is_compound = refs[1] > INTRA_FRAME as i8;
        // IsInterIntra (5.11.33) of this block; compute_prediction( ) is only called for is_inter.
        let is_inter_intra = self.ref_frame[1] == INTRA_FRAME as i8;
        let compound_type = self.compound_type;
        let bit_depth = u32::from(fs.bit_depth);
        let round = mc::rounding(bit_depth, is_compound);
        let (sub_x, sub_y) = if plane > 0 {
            (fs.subsampling_x, fs.subsampling_y)
        } else {
            (0, 0)
        };
        let filter = if self.use_intrabc {
            [BILINEAR; 2]
        } else {
            fs.interp_filters.get(idx).copied().unwrap_or_default()
        };
        let mvs = fs.mvs.get(idx).copied().unwrap_or_default();
        let weights = if is_compound && compound_type == COMPOUND_DISTANCE {
            let dist = |r: i8| {
                let i = usize::try_from(r).unwrap_or(0);
                let h = self.fh.order_hints.get(i).copied().unwrap_or(0);
                get_relative_dist(self.seq, h, self.fh.order_hint)
            };
            Some(mc::distance_weights(refs.map(dist)))
        } else {
            None
        };
        // 7.11.3.3 takes the block's position in the frame; (x, y) is in this state's planes.
        let pos_x = x + ((fs.mi_col0 * MI_SIZE) >> sub_x);
        let pos_y = y + ((fs.mi_row0 * MI_SIZE) >> sub_y);
        let sub = (sub_x, sub_y);
        let block = PlaneBlock {
            fs,
            fh: self.fh,
            plane,
            sub,
            pos: (pos_x, pos_y),
            size: (w, h),
            filter,
            round,
            intrabc: self.use_intrabc,
        };
        let (p0, rest) = self
            .pred_scratch
            .split_at_mut_checked(PRED_LEN)
            .ok_or(missing)?;
        let (p1, rest) = rest.split_at_mut_checked(PRED_LEN).ok_or(missing)?;
        let (mask, tmp) = rest.split_at_mut_checked(PRED_LEN).ok_or(missing)?;
        let lists = refs.into_iter().zip(mvs).zip([&mut *p0, &mut *p1]);
        for ((r, mv), pred) in lists.take(1 + usize::from(is_compound)) {
            // An intra block copy block never warps: an intra frame has force_integer_mv.
            if let Some(params) = warp_model(self.fh, local, r, self.y_mode, (w, h)) {
                let (src, _) = reference(fs, r, plane).ok_or(missing)?;
                block_warp(&src, &params, (pos_x, pos_y), sub, (w, h), round, pred);
            } else {
                predict_translation::<false>(&block, r, mv, pred, tmp, crate::simd::best())?;
            }
        }
        let n = w * h;
        let (p0, p1) = (p0.get_mut(..n).ok_or(missing)?, p1.get(..n).ok_or(missing)?);
        let dst = self.fs.curr_frame.get_mut(plane).ok_or(missing)?;
        let masked = (is_compound || is_inter_intra)
            && compound_type != COMPOUND_AVERAGE
            && compound_type != COMPOUND_DISTANCE;
        if masked {
            // The Mask: a wedge or difference weight mask is made for the luma plane, at the
            // block's luma size, and read subsampled for chroma; the intra mode variant mask is
            // made for each plane at its size.
            let luma_w = BLOCK_WIDTH[self.mi_size];
            let (stride, sub) = if compound_type == COMPOUND_INTRA {
                mc::ii_mask(self.interintra_mode, (w, h), mask);
                (w, (0, 0))
            } else {
                if plane == 0 && compound_type == COMPOUND_WEDGE {
                    let wedge = mc::wedge_mask(self.mi_size, self.wedge_sign, self.wedge_index)
                        .ok_or(Error::Invalid("wedge mask of a block size without wedges"))?;
                    for (d, &s) in mask.iter_mut().zip(wedge) {
                        *d = i32::from(s);
                    }
                } else if plane == 0 && compound_type == COMPOUND_DIFFWTD {
                    mc::diffwtd_mask(p0, p1, self.mask_type, bit_depth, round.post_round, mask);
                }
                (luma_w, (sub_x, sub_y))
            };
            let m = mc::Mask {
                m: mask,
                stride,
                sub,
            };
            if is_inter_intra {
                mc::mask_blend_intra(&mut dst.px, dst.stride, (x, y), (w, h), p0, &m, bit_depth);
                return Ok(());
            }
            mc::mask_blend(p0, p1, &m, w, round.post_round);
        } else if is_compound {
            mc::compound::<false>(p0, p1, weights, round.post_round);
        }
        mc::put_pred::<false>(&mut dst.px, dst.stride, (x, y), (w, h), p0, bit_depth);
        Ok(())
    }
}

/// The warp model of `useWarp` (spec 7.11.3.1) for a `w x h` plane block predicted from the
/// reference `r` by a block with `YMode` equal to `y_mode`: `local` (`LocalWarpParams`, given
/// only for a `LOCALWARP` block whose `LocalValid` is 1), else `gm_params[ r ]` for a `GLOBALMV`
/// or `GLOBAL_GLOBALMV` block with a model above `TRANSLATION` on an unscaled reference whose
/// `globalValid` (the shear check) is 1; `None` when `useWarp` is 0, always when `w` or `h` is
/// below 8 or with `force_integer_mv`.
fn warp_model(
    fh: &FrameHeader,
    local: Option<[i32; 6]>,
    r: i8,
    y_mode: usize,
    (w, h): (usize, usize),
) -> Option<[i32; 6]> {
    if w < 8 || h < 8 || fh.force_integer_mv {
        return None;
    }
    if local.is_some() {
        return local;
    }
    let r = usize::try_from(r).ok()?;
    let params = fh.gm_params.get(r)?;
    let global = y_mode == GLOBALMV || y_mode == GLOBAL_GLOBALMV;
    if global
        && *fh.gm_type.get(r)? > TRANSLATION
        && !*fh.ref_scaled.get(r)?
        && setup_shear(params).is_some()
    {
        Some(*params)
    } else {
        None
    }
}

/// A plane block of an inter block for [`predict_translation`], with what 7.11.3.1 takes from
/// the block for each reference.
pub(crate) struct PlaneBlock<'a> {
    /// The state whose `CurrFrame` (intra block copy) or `refs` the prediction reads.
    pub fs: &'a FrameState,
    /// The header of the frame that `fs` codes.
    pub fh: &'a FrameHeader,
    /// The plane, 0 for luma.
    pub plane: usize,
    /// The subsampling of the plane, `(0, 0)` for luma.
    pub sub: (usize, usize),
    /// The block's top-left sample in the frame's plane (not in a tile's planes).
    pub pos: (usize, usize),
    /// `( w, h )` in samples of the plane.
    pub size: (usize, usize),
    /// `InterpFilters[ candRow ][ candCol ]`, `BILINEAR` for intra block copy.
    pub filter: [u8; 2],
    /// The rounding variables of 7.11.3.2.
    pub round: mc::Rounding,
    /// `use_intrabc`: the reference is `CurrFrame` itself (`refIdx` -1).
    pub intrabc: bool,
}

/// The translational prediction of 7.11.3.1 (motion vector scaling 7.11.3.3, block inter
/// prediction 7.11.3.4) of `b` from the reference `r` with the vector `mv`: writes the
/// `w x h` prediction `pred` (row stride `w`), before any compound step, mask or `Clip1`. `tmp`
/// is the `intermediate` scratch of [`mc::block_inter_prediction`]. The warp, the masks and OBMC
/// are the decoder's (`TileDecoder::predict_inter`); an encoder calls this without them. `ENC`
/// is true for the encoder's calls (see [`mc::scale_mv`]). Both predict on the tier `simd`
/// (`simd::mc::prep`), which runs the scalar prediction for 12-bit and scaled references; the
/// samples of the reference are at most the frame's bit depth.
///
/// # Errors
/// `Invalid` for a reference without the plane.
pub(crate) fn predict_translation<const ENC: bool>(
    b: &PlaneBlock,
    r: i8,
    mv: [i16; 2],
    pred: &mut [i32],
    tmp: &mut [i32],
    simd: Simd,
) -> Result<(), Error> {
    let missing = Error::Invalid("inter prediction without its reference or scratch");
    let (fs, fh, plane) = (b.fs, b.fh, b.plane);
    let (src, ref_size) = if b.intrabc {
        // RefUpscaledWidth[ -1 ] and RefFrameHeight[ -1 ] are the frame's size for the scaling,
        // then MiCols * MI_SIZE and MiRows * MI_SIZE for lastX and lastY, so the prediction is
        // not cropped to the frame size.
        let p = fs.curr_frame.get(plane).ok_or(missing)?;
        let last = |mi: u32, s: usize| ((mi as usize * MI_SIZE + s) >> s).saturating_sub(1);
        let src = RefPlane {
            px: &p.px,
            stride: p.stride,
            last_x: last(fh.mi_cols, b.sub.0),
            last_y: last(fh.mi_rows, b.sub.1),
        };
        (src, (fh.upscaled_width, fh.frame_height))
    } else {
        reference(fs, r, plane).ok_or(missing)?
    };
    let frame_size = (fh.frame_width, fh.frame_height);
    let pos = mc::scale_mv::<ENC>(b.pos, mv, b.sub, ref_size, frame_size);
    crate::simd::mc::prep(simd, &src, pos, b.size, b.filter, b.round, pred, tmp);
    Ok(())
}

/// The parts of spec 5.11.33 `compute_prediction( )` for the plane block with subsampling
/// (`sub_x`, `sub_y`) of the inter block (`row`, `col`, `size`) of `fs`: `(candRow, candCol)` of
/// its first part and `( w, h )` in samples of each part. The plane block is one part with the
/// block's own motion, unless it is the chroma of several luma blocks (a block narrower or
/// shorter than 8 luma samples with subsampling) none of which is intra (`someUseIntra` 0):
/// then each part takes the motion of the luma block at its place, `candRow + r`, `candCol + c`
/// for the part in row `r` and column `c`. A block size whose plane block is `BLOCK_INVALID`
/// gives the block itself (the callers refuse it first). `ENC` as in [`predict_translation`].
pub(crate) fn pred_parts<const ENC: bool>(
    fs: &FrameState,
    (row, col, size): (usize, usize, usize),
    (sub_x, sub_y): (usize, usize),
) -> ((usize, usize), (usize, usize)) {
    let plane_sz = SUBSAMPLED_SIZE
        .get(size)
        .and_then(|s| s.get(sub_x)?.get(sub_y))
        .copied()
        .unwrap_or(BLOCK_INVALID);
    let num4x4 = |t: &[usize]| t.get(plane_sz).copied().unwrap_or(1);
    let (w4, h4) = (num4x4(&NUM_4X4_BLOCKS_WIDE), num4x4(&NUM_4X4_BLOCKS_HIGH));
    let cand = ((row >> sub_y) << sub_y, (col >> sub_x) << sub_x);
    if plane_sz == BLOCK_INVALID || some_use_intra::<ENC>(fs, cand, (w4 << sub_x, h4 << sub_y)) {
        return ((row, col), (w4 * 4, h4 * 4));
    }
    let luma = |t: &[usize]| t.get(size).copied().unwrap_or(4);
    let pred = (luma(&BLOCK_WIDTH) >> sub_x, luma(&BLOCK_HEIGHT) >> sub_y);
    (cand, pred)
}

/// `someUseIntra` of 5.11.33: whether a mode info unit of the area of `w4 x h4` units at
/// (`row`, `col`) of `fs` has `RefFrames[ ][ ][ 0 ]` equal to `INTRA_FRAME`. The bounds only
/// keep the reads in the arrays: `MiRows`, `MiCols` and the tile edges inside the frame are
/// even, so the area is always inside the tile. `ENC` as in [`predict_translation`].
fn some_use_intra<const ENC: bool>(
    fs: &FrameState,
    (row, col): (usize, usize),
    (w4, h4): (usize, usize),
) -> bool {
    for r in row..(row + h4).min(fs.mi_rows) {
        for c in col..(col + w4).min(fs.mi_cols) {
            if fs.ref_frame(r * fs.mi_cols + c, 0) == INTRA_FRAME as i8 {
                return true;
            }
        }
    }
    false
}

/// Plane `plane` of the reference `r` (`LAST_FRAME` to `ALTREF_FRAME`) of the frame that `fs`
/// decodes, as 7.11.3.4 reads it, with the reference's `( RefUpscaledWidth, RefFrameHeight )`.
/// The stored planes are the reference's `LrFrame`, exactly that size, so `lastX` and `lastY`
/// are the last column and row of the plane.
fn reference(fs: &FrameState, r: i8, plane: usize) -> Option<(RefPlane<'_>, (u32, u32))> {
    let i = usize::try_from(r).ok()?.checked_sub(LAST_FRAME)?;
    let planes = &fs.refs.get(i)?.as_ref()?.planes;
    let (luma, p) = (planes.first()?, planes.get(plane)?);
    let src = RefPlane {
        px: &p.px,
        stride: p.stride,
        last_x: p.width.checked_sub(1)?,
        last_y: p.height.checked_sub(1)?,
    };
    let size = (
        u32::try_from(luma.width).ok()?,
        u32::try_from(luma.height).ok()?,
    );
    Some((src, size))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cdf::CdfContext;
    use crate::enc::symbol::SymbolEncoder;
    use crate::frame::{FrameState, Plane, RefFrame, Saved};
    use crate::header::{FrameHeader, Starts, TileInfo};
    use crate::ledger::Ledger;
    use crate::seq::SequenceHeader;
    use std::sync::Arc;

    /// `read_mv( 0 )` of an intrabc block whose row difference is class 10 with `mv_bit`s
    /// `bit0`, 1, ..., 1 (so `mag` is 16376 or 16384), on a zero prediction.
    fn intrabc_row_mv(bit0: usize) -> Result<[i16; 2], Error> {
        let h = FrameHeader {
            frame_is_intra: true,
            allow_intrabc: true,
            force_integer_mv: true,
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
        let mut fs = FrameState::new(&h, &seq, &ledger).unwrap();
        let frame_cdf = CdfContext::new_boxed();
        let mut c = frame_cdf.init_symbol_cdfs();
        let ctx = MV_INTRABC_CONTEXT;
        let mut e = SymbolEncoder::new(false);
        e.symbol(MV_JOINT_HZVNZ, &mut c.mv_joint_cdf[ctx]);
        e.symbol(0, &mut c.mv_sign_cdf[ctx][0]);
        e.symbol(10, &mut c.mv_class_cdf[ctx][0]);
        for (i, cdf) in c.mv_bit_cdf[ctx][0].iter_mut().enumerate() {
            e.symbol(if i == 0 { bit0 } else { 1 }, cdf);
        }
        let data = e.finish().unwrap();
        let mut td = TileDecoder::new(&data, 0, 0, &frame_cdf, &mut fs, &h, &seq).unwrap();
        td.use_intrabc = true;
        td.read_mv([0, 0])
    }

    #[test]
    fn an_intrabc_vector_out_of_range_is_invalid() {
        assert_eq!(intrabc_row_mv(0), Ok([16376, 0]));
        let bad = Err(Error::Invalid("motion vector out of range"));
        assert_eq!(intrabc_row_mv(1), bad);
    }

    /// `Mv[ 0 ]` of the block of [`predict_at`].
    const MV: [i16; 2] = [8, 16];

    /// Writes an inter block of `size` at the frame's mode info (`row`, `col`) into `fs`, whose
    /// origin is (`mi_row0`, `mi_col0`): `LAST_FRAME` with `mv` and the filters `EIGHTTAP`
    /// (vertical) and `EIGHTTAP_SHARP` (horizontal).
    fn put(fs: &mut FrameState, (row, col): (usize, usize), size: usize, mv: [i16; 2]) {
        let (row, col) = (row - fs.mi_row0, col - fs.mi_col0);
        for r in row..row + NUM_4X4_BLOCKS_HIGH[size] {
            for c in col..col + NUM_4X4_BLOCKS_WIDE[size] {
                let i = r * fs.mi_cols + c;
                fs.mi_sizes[i] = size as u8;
                fs.is_inters[i] = true;
                fs.ref_frames0[i] = LAST_FRAME as i8;
                fs.ref_frames1[i] = NONE;
                fs.mvs[i] = [mv, [0; 2]];
                fs.interp_filters[i] = [EIGHTTAP, EIGHTTAP_SHARP];
            }
        }
    }

    /// A 128x128 inter frame of 2 x 2 tiles whose `LAST_FRAME` has a rotation and zoom that
    /// passes the shear check: its header, sequence header and the frame state, or with `tile`
    /// the state of tile (1, 1), whose origin is (16, 16). The state holds the 16x16 block at the
    /// frame's mode info (24, 24), `LAST_FRAME` with [`MV`], and its inter neighbours, with
    /// vectors close to [`MV`]: 16x16 above left, above and above right, two 8x8 on the left.
    fn two_frame_state(tile: bool) -> (FrameHeader, SequenceHeader, FrameState) {
        let mut h = FrameHeader {
            frame_width: 128,
            frame_height: 128,
            upscaled_width: 128,
            mi_rows: 32,
            mi_cols: 32,
            tile_info: TileInfo {
                tile_cols: 2,
                tile_rows: 2,
                mi_col_starts: Starts::of(&[0, 16, 32]),
                mi_row_starts: Starts::of(&[0, 16, 32]),
                ..Default::default()
            },
            ..FrameHeader::default()
        };
        h.gm_type[LAST_FRAME] = ROTZOOM;
        h.gm_params[LAST_FRAME] = [1000, -2000, 65536 + 300, -200, 200, 65536 + 300];
        let seq = SequenceHeader::parse(&crate::seq::tests::still_sequence_header(), 0).unwrap();
        let ledger = Arc::new(Ledger::default());
        ledger.reset(64 << 20, 0).unwrap();
        let mut fs = if tile {
            FrameState::new_tile(&h, &seq, &ledger, 1, 1).unwrap()
        } else {
            FrameState::new(&h, &seq, &ledger).unwrap()
        };
        // A reference whose samples differ from one position to the next, also 64 apart.
        let planes = (0..3)
            .map(|p| {
                let n = if p == 0 { 128 } else { 64 };
                let mut plane = Plane::new(n, n, &ledger).unwrap();
                for (i, v) in plane.px.iter_mut().enumerate() {
                    let (x, y) = (i % n, i / n);
                    *v = ((x * 3 + y * 5 + x * y / 8 + p * 50) % 256) as u16;
                }
                plane
            })
            .collect();
        let last = Arc::new(RefFrame {
            planes,
            saved: Saved::default(),
        });
        fs.refs = std::array::from_fn(|_| Some(last.clone()));
        put(&mut fs, (20, 20), BLOCK_16X16, [8, 20]);
        put(&mut fs, (20, 24), BLOCK_16X16, [10, 14]);
        put(&mut fs, (20, 28), BLOCK_16X16, [4, 16]);
        put(&mut fs, (24, 22), BLOCK_8X8, [6, 18]);
        put(&mut fs, (26, 22), BLOCK_8X8, [12, 12]);
        put(&mut fs, (24, 24), BLOCK_16X16, MV);
        (h, seq, fs)
    }

    /// `compute_prediction( )` of the block of [`two_frame_state`], decoded on the frame state
    /// (in tile (1, 1)), or with `tile` on the state of tile (1, 1). Returns the predicted
    /// samples (luma, then each chroma plane, row by row) and the `LocalWarpParams` the block
    /// found.
    fn predict_at(tile: bool, motion_mode: usize, y_mode: usize) -> (Vec<u16>, Option<[i32; 6]>) {
        let (h, seq, mut fs) = two_frame_state(tile);
        let (row0, col0) = (fs.mi_row0, fs.mi_col0);
        let frame_cdf = CdfContext::new_boxed();
        let data = [0u8; 8];
        let at = usize::from(!tile);
        let mut td = TileDecoder::new(&data, at, at, &frame_cdf, &mut fs, &h, &seq).unwrap();
        (td.mi_row, td.mi_col, td.mi_size) = (24 - row0, 24 - col0, BLOCK_16X16);
        (td.has_chroma, td.is_inter) = (true, true);
        (td.avail_u, td.avail_l) = (true, true);
        (td.avail_u_chroma, td.avail_l_chroma) = (true, true);
        td.ref_frame = [LAST_FRAME as i8, NONE];
        td.mv = [MV, [0; 2]];
        (td.motion_mode, td.y_mode) = (motion_mode, y_mode);
        td.compound_type = COMPOUND_AVERAGE;
        let local = td.local_warp_params();
        td.compute_prediction().unwrap();
        let mut samples = Vec::new();
        for (p, plane) in td.fs.curr_frame.iter().enumerate() {
            let s = usize::from(p > 0);
            let (x, y, n) = ((96 - 4 * col0) >> s, (96 - 4 * row0) >> s, 16 >> s);
            for r in y..y + n {
                samples.extend_from_slice(&plane.px[r * plane.stride + x..][..n]);
            }
        }
        (samples, local)
    }

    /// Tile origin test of step 7 (docs/inter-decode.md, section 4): a block with OBMC, local
    /// warp or global warp predicts the same samples on the state of a tile at (16, 16) as on
    /// the frame state. The OBMC neighbours are read in the tile's coordinates and predicted at
    /// their frame position; the warp samples, the warp estimation and the block warp take frame
    /// positions. Each tool changes the prediction of the block's translation alone.
    #[test]
    fn obmc_and_warp_predict_the_same_at_a_tile_origin() {
        let (plain, none) = predict_at(false, SIMPLE, NEWMV);
        assert_eq!((plain.len(), none), (16 * 16 + 2 * 8 * 8, None));
        assert_eq!((plain.clone(), none), predict_at(true, SIMPLE, NEWMV));
        for (motion_mode, y_mode) in [(OBMC, NEWMV), (LOCALWARP, NEWMV), (SIMPLE, GLOBALMV)] {
            let in_frame = predict_at(false, motion_mode, y_mode);
            let in_tile = predict_at(true, motion_mode, y_mode);
            assert_eq!(in_frame, in_tile, "{motion_mode} {y_mode}");
            assert_ne!(in_frame.0, plain, "{motion_mode} {y_mode}");
            assert_eq!(in_frame.1.is_some(), motion_mode == LOCALWARP);
        }
    }

    /// The translational prediction alone, with no tile decoder, gives the decoder's samples for
    /// the block of [`two_frame_state`] (one reference, no warp, no OBMC), on the frame state and
    /// on the state of tile (1, 1): the block's position is the frame's in both.
    #[test]
    fn predict_translation_gives_the_decoders_samples() {
        for tile in [false, true] {
            let (h, _, fs) = two_frame_state(tile);
            let bit_depth = u32::from(fs.bit_depth);
            let max = (1i32 << bit_depth) - 1;
            let (mut pred, mut tmp) = (vec![0; PRED_LEN], vec![0; mc::INTERMEDIATE_LEN]);
            let mut samples = Vec::new();
            for plane in 0..3 {
                let s = usize::from(plane > 0);
                let n = 16 >> s;
                let block = PlaneBlock {
                    fs: &fs,
                    fh: &h,
                    plane,
                    sub: (s, s),
                    pos: (96 >> s, 96 >> s),
                    size: (n, n),
                    filter: [EIGHTTAP, EIGHTTAP_SHARP],
                    round: mc::rounding(bit_depth, false),
                    intrabc: false,
                };
                predict_translation::<false>(
                    &block,
                    LAST_FRAME as i8,
                    MV,
                    &mut pred,
                    &mut tmp,
                    Simd::scalar(),
                )
                .unwrap();
                samples.extend(pred[..n * n].iter().map(|&v| v.clamp(0, max) as u16));
            }
            assert_eq!(samples, predict_at(tile, SIMPLE, NEWMV).0, "tile {tile}");
        }
    }

    /// The translational prediction of every tier this CPU has is the scalar tier's, inside the
    /// reference and at and past each of its edges: 8 and 10 bit (the kernels, but the sides 2
    /// and 128), 12 bit and a scaled reference (the scalar fallback), from a reference frame and
    /// from `CurrFrame` (intra block copy).
    #[test]
    fn predict_translation_is_the_same_on_every_tier_at_the_edges() {
        for bit_depth in [8, 10, 12] {
            let (mut h, _, mut fs) = two_frame_state(false);
            let ledger = Arc::new(Ledger::default());
            ledger.reset(64 << 20, 0).unwrap();
            let mut seed = 0x1357_9bdf_u32;
            let mut sample = move || {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                (seed & ((1 << bit_depth) - 1)) as u16
            };
            let planes = [128, 64, 64]
                .map(|n| {
                    let mut plane = Plane::new(n, n, &ledger).unwrap();
                    plane.px.iter_mut().for_each(|v| *v = sample());
                    plane
                })
                .into_iter()
                .collect();
            let saved = Saved::default();
            let last = Arc::new(RefFrame { planes, saved });
            fs.refs = std::array::from_fn(|_| Some(last.clone()));
            for plane in fs.curr_frame.iter_mut() {
                plane.px.iter_mut().for_each(|v| *v = sample());
            }
            let (mut want, mut got) = (vec![0; PRED_LEN], vec![0; PRED_LEN]);
            let mut tmp = vec![0; mc::INTERMEDIATE_LEN];
            let sizes = [(2, 2), (4, 8), (8, 4), (16, 16), (64, 64), (128, 128)];
            // In 1/8 luma sample: whole, then fractions past the top left, past the bottom
            // right, and far outside.
            let mvs = [
                ([0, 0], false),
                ([-83, -85], true),
                ([85, 83], false),
                ([-2001, 1999], true),
                ([1999, -2001], false),
            ];
            // A frame of 96 reads the 128 wide reference scaled.
            for frame in [128, 96] {
                (h.frame_width, h.frame_height, h.upscaled_width) = (frame, frame, frame);
                for (intrabc, plane, size) in [false, true]
                    .into_iter()
                    .flat_map(|i| [0, 1].map(|p| (i, p)))
                    .flat_map(|(i, p)| sizes.map(|s| (i, p, s)))
                {
                    let s = usize::from(plane > 0);
                    let n = 128 >> s;
                    for (x, y) in [(0, 0), (n - size.0.min(n), n - size.1.min(n))] {
                        for (mv, compound) in mvs {
                            let block = PlaneBlock {
                                fs: &fs,
                                fh: &h,
                                plane,
                                sub: (s, s),
                                pos: (x, y),
                                size,
                                filter: [EIGHTTAP, EIGHTTAP_SHARP],
                                round: mc::rounding(bit_depth, compound),
                                intrabc,
                            };
                            let mut predict = |simd, pred: &mut [i32]| {
                                let r = LAST_FRAME as i8;
                                predict_translation::<false>(&block, r, mv, pred, &mut tmp, simd)
                                    .unwrap();
                            };
                            predict(Simd::scalar(), &mut want);
                            for simd in crate::simd::available() {
                                got.fill(i32::MIN);
                                predict(simd, &mut got);
                                let len = size.0 * size.1;
                                assert_eq!(
                                    got[..len],
                                    want[..len],
                                    "{:?} {bit_depth} {frame} {intrabc} {plane} {size:?} {x} {y} \
                                     {mv:?}",
                                    simd.tier()
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}
