//! Intra block copy (spec 5.11.7 `use_intrabc` branch of `intra_frame_mode_info( )`): the motion
//! vector prediction of `find_mv_stack( 0 )` (7.10.2, the general one of `src/mvpred.rs` with
//! `RefFrame` equal to `INTRA_FRAME`, `NONE`) and `assign_mv( 0 )` (5.11.26). `read_mv` and
//! `read_mv_component` (5.11.31, 5.11.32) are the ones of every inter block (`src/inter.rs` has
//! the rest of the inter syntax).
//!
//! Also `compute_prediction( )` (5.11.33) with the inter prediction process (7.11.3.1) of every
//! inter block, an intra block copy block (reference `CurrFrame`, bilinear filter) or a block of
//! an inter frame, on the functions of `src/mc.rs`.
//!
//! What an intra frame lets this module leave out of the spec text: `force_integer_mv` is 1 and
//! `allow_high_precision_mv` is 0, so `read_mv_component` reads no fractional bits there, and
//! `Mvs` and the neighbours' `IsInters` are only set for intrabc blocks.

use crate::consts::*;
use crate::error::Error;
use crate::frame::FrameState;
use crate::header::get_relative_dist;
use crate::mc::{self, PRED_LEN, RefPlane};
use crate::mvpred::{Block, MvStack, find_mv_stack, narrow_mv};
use crate::predict::{IntraEdges, IntraParams, predict_intra_simd};
use crate::tables::{
    BLOCK_HEIGHT, BLOCK_WIDTH, MI_HEIGHT_LOG2, MI_WIDTH_LOG2, NUM_4X4_BLOCKS_HIGH,
    NUM_4X4_BLOCKS_WIDE, SUBSAMPLED_SIZE,
};
use crate::tile::TileDecoder;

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
            #[cfg(feature = "unstable-inter")]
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
        let st = find_mv_stack(&self.block());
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
    /// included, without OBMC (docs/inter-decode.md, step 7).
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
    /// With the hidden feature `unstable-inter`, a block that uses a tool of a later step (OBMC,
    /// local or global warp) makes the frame `InterFrame`. In the syntax pass of the oracle
    /// (`FrameState::syntax_pass`) its plane blocks are set to mid-grey instead
    /// (`predict_mid_grey`, `src/inter.rs`) and the decode goes on.
    ///
    /// # Errors
    /// `Invalid` if the chroma block size is `BLOCK_INVALID` (a 4:2:2 stream the spec forbids) or
    /// a reference has no samples for the plane; `InterFrame` as above.
    pub(crate) fn compute_prediction(&mut self) -> Result<(), Error> {
        #[cfg(feature = "unstable-inter")]
        let grey = !self.use_intrabc && self.needs_later_step();
        #[cfg(feature = "unstable-inter")]
        if grey && !self.fs.syntax_pass {
            return Err(Error::InterFrame);
        }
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
            #[cfg(feature = "unstable-inter")]
            if grey {
                self.predict_mid_grey(plane, base_x, base_y, num4x4_w * 4, num4x4_h * 4);
                continue;
            }
            if self.ref_frame[1] == INTRA_FRAME as i8 {
                let log2w = MI_SIZE_LOG2 + MI_WIDTH_LOG2[plane_sz];
                let log2h = MI_SIZE_LOG2 + MI_HEIGHT_LOG2[plane_sz];
                self.predict_interintra_intra(plane, (base_x, base_y), (log2w, log2h));
            }
            let mut cand = (
                (self.mi_row >> sub_y) << sub_y,
                (self.mi_col >> sub_x) << sub_x,
            );
            let mut pred = (
                BLOCK_WIDTH[self.mi_size] >> sub_x,
                BLOCK_HEIGHT[self.mi_size] >> sub_y,
            );
            if self.some_use_intra(cand, (num4x4_w << sub_x, num4x4_h << sub_y)) {
                pred = (num4x4_w * 4, num4x4_h * 4);
                cand = (self.mi_row, self.mi_col);
            }
            // pred is at least 2 x 2 samples: the smallest block is 4 x 4 luma samples.
            for (r, y) in (0..num4x4_h * 4).step_by(pred.1).enumerate() {
                for (c, x) in (0..num4x4_w * 4).step_by(pred.0).enumerate() {
                    let at = (base_x + x, base_y + y);
                    self.predict_inter(plane, at, pred, (cand.0 + r, cand.1 + c))?;
                }
            }
        }
        Ok(())
    }

    /// `someUseIntra` of 5.11.33: whether a mode info unit of the area of `w4 x h4` units at
    /// (`row`, `col`) has `RefFrames[ ][ ][ 0 ]` equal to `INTRA_FRAME`. The bounds only keep the
    /// reads in the arrays: `MiRows`, `MiCols` and the tile edges inside the frame are even, so
    /// the area is always inside the tile.
    fn some_use_intra(&self, (row, col): (usize, usize), (w4, h4): (usize, usize)) -> bool {
        for r in row..(row + h4).min(self.fs.mi_rows) {
            for c in col..(col + w4).min(self.fs.mi_cols) {
                if self.fs.ref_frame(self.mi_idx(r, c), 0) == INTRA_FRAME as i8 {
                    return true;
                }
            }
        }
        false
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

    /// Spec 7.11.3.1 inter prediction process without warp and OBMC,
    /// `predict_inter( plane, x, y, w, h, candRow, candCol )`: the `w x h` block at `(x, y)` of
    /// plane `plane` of this state's `CurrFrame`, from one reference or from two with the
    /// compound average, the distance weights (7.11.3.15) or a mask (wedge 7.11.3.11, difference
    /// weight 7.11.3.12), or from one reference blended into the intra prediction of an
    /// inter-intra block (7.11.3.13), each mask through the mask blend (7.11.3.14). Intra block
    /// copy predicts from `CurrFrame` itself (`refIdx` -1) with the bilinear filter, the blocks of
    /// an inter frame from `FrameState::refs`.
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
        let frame_size = (self.fh.frame_width, self.fh.frame_height);
        let (p0, rest) = self
            .pred_scratch
            .split_at_mut_checked(PRED_LEN)
            .ok_or(missing)?;
        let (p1, rest) = rest.split_at_mut_checked(PRED_LEN).ok_or(missing)?;
        let (mask, tmp) = rest.split_at_mut_checked(PRED_LEN).ok_or(missing)?;
        let lists = refs.into_iter().zip(mvs).zip([&mut *p0, &mut *p1]);
        for ((r, mv), pred) in lists.take(1 + usize::from(is_compound)) {
            let (src, ref_size) = if self.use_intrabc {
                // RefUpscaledWidth[ -1 ] and RefFrameHeight[ -1 ] are the frame's size for the
                // scaling, then MiCols * MI_SIZE and MiRows * MI_SIZE for lastX and lastY, so the
                // prediction is not cropped to the frame size.
                let p = fs.curr_frame.get(plane).ok_or(missing)?;
                let last = |mi: u32, s: usize| ((mi as usize * MI_SIZE + s) >> s).saturating_sub(1);
                let src = RefPlane {
                    px: &p.px,
                    stride: p.stride,
                    last_x: last(self.fh.mi_cols, sub_x),
                    last_y: last(self.fh.mi_rows, sub_y),
                };
                (src, (self.fh.upscaled_width, self.fh.frame_height))
            } else {
                reference(fs, r, plane).ok_or(missing)?
            };
            let pos = mc::scale_mv((pos_x, pos_y), mv, (sub_x, sub_y), ref_size, frame_size);
            mc::block_inter_prediction(&src, pos, (w, h), filter, round, pred, tmp);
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
            mc::compound(p0, p1, weights, round.post_round);
        }
        mc::put_pred(&mut dst.px, dst.stride, (x, y), (w, h), p0, bit_depth);
        Ok(())
    }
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
    use crate::frame::FrameState;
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
}
