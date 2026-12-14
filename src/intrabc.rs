//! Intra block copy (spec 5.11.7 `use_intrabc` branch of `intra_frame_mode_info( )`): the motion
//! vector prediction of `find_mv_stack( 0 )` (7.10.2, the general one of `src/mvpred.rs` with
//! `RefFrame` equal to `INTRA_FRAME`, `NONE`), `assign_mv( 0 )` (5.11.26), and
//! `compute_prediction( )` (5.11.33) with the inter prediction process (7.11.3) for a block
//! predicted from the current frame. `read_mv` and `read_mv_component` (5.11.31, 5.11.32) are
//! the ones of every inter block (`src/inter.rs` has the rest of the inter syntax).
//!
//! What an intra frame lets this module leave out of the spec text: `force_integer_mv` is 1 and
//! `allow_high_precision_mv` is 0, so `read_mv_component` reads no fractional bits there, and
//! `Mvs` and the neighbours' `IsInters` are only set for intrabc blocks.

use crate::consts::*;
use crate::error::Error;
use crate::mvpred::{Block, MvStack, find_mv_stack, narrow_mv, round2_signed};
use crate::predict::predict_intrabc;
use crate::tables::{NUM_4X4_BLOCKS_HIGH, NUM_4X4_BLOCKS_WIDE, SUBSAMPLED_SIZE};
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

    /// Spec 5.11.33 `compute_prediction( )` for an intra block copy block (`is_inter` 1,
    /// `RefFrame[ 1 ]` is `NONE` so there is no inter-intra).
    ///
    /// Every block of an intra frame has `RefFrames[ ][ ][ 0 ]` equal to `INTRA_FRAME`, so
    /// `someUseIntra` is always 1: each plane is predicted by one `predict_inter` call of the
    /// whole plane block (`predW`, `predH` are `num4x4W * 4`, `num4x4H * 4`) with the motion
    /// vector of this block (`candRow`, `candCol` are `MiRow`, `MiCol`). For the chroma of a
    /// block narrower than 8 luma samples that is the 4x4 chroma block with this block's vector.
    ///
    /// An inter block of an inter frame (hidden feature `unstable-inter`) is not predicted yet:
    /// each plane block is set to mid-grey (`predict_mid_grey`, `src/inter.rs`).
    ///
    /// # Errors
    /// `Invalid` if the chroma block size is `BLOCK_INVALID` (a 4:2:2 stream the spec forbids).
    pub(crate) fn compute_prediction(&mut self) -> Result<(), Error> {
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
            if !self.use_intrabc {
                self.predict_mid_grey(plane, base_x, base_y, num4x4_w * 4, num4x4_h * 4);
                continue;
            }
            self.predict_inter(plane, base_x, base_y, num4x4_w * 4, num4x4_h * 4);
        }
        Ok(())
    }

    /// Spec 7.11.3.1 inter prediction process for `refIdx` -1 (the current frame), a single
    /// reference, no warp (`force_integer_mv` is 1) and `COMPOUND_AVERAGE`, `SIMPLE` motion.
    fn predict_inter(&mut self, plane: usize, x: usize, y: usize, w: usize, h: usize) {
        let bit_depth = u32::from(self.seq.bit_depth);
        // 7.11.3.2 rounding variables derivation process, isCompound 0.
        let (round0, round1) = if bit_depth == 12 { (5, 9) } else { (3, 11) };
        let (sub_x, sub_y) = if plane > 0 {
            (self.fs.subsampling_x, self.fs.subsampling_y)
        } else {
            (0, 0)
        };
        // 7.11.3.3 motion vector scaling process. RefUpscaledWidth[ -1 ] is UpscaledWidth, which
        // equals FrameWidth when allow_intrabc is 1, and RefFrameHeight[ -1 ] is FrameHeight:
        // xScale and yScale are 1 << REF_SCALE_SHIFT, stepX and stepY are 1 << SCALE_SUBPEL_BITS.
        let scale = 1i64 << REF_SCALE_SHIFT;
        let half_sample = 1i64 << (SUBPEL_BITS - 1);
        let off = (1i64 << (SCALE_SUBPEL_BITS - SUBPEL_BITS)) / 2;
        let mv = self.mv[0];
        let orig_x = ((x as i64) << SUBPEL_BITS) + ((2 * i64::from(mv[1])) >> sub_x) + half_sample;
        let orig_y = ((y as i64) << SUBPEL_BITS) + ((2 * i64::from(mv[0])) >> sub_y) + half_sample;
        let base_x = orig_x * scale - (half_sample << REF_SCALE_SHIFT);
        let base_y = orig_y * scale - (half_sample << REF_SCALE_SHIFT);
        let shift = REF_SCALE_SHIFT + SUBPEL_BITS - SCALE_SUBPEL_BITS;
        let start_x = round2_signed(base_x, shift) + off;
        let start_y = round2_signed(base_y, shift) + off;
        // 7.11.3.4: RefUpscaledWidth[ -1 ] and RefFrameHeight[ -1 ] are MiCols * MI_SIZE and
        // MiRows * MI_SIZE, so the prediction is not cropped to the frame size.
        let last_x = ((self.fs.mi_cols * MI_SIZE + sub_x) >> sub_x) - 1;
        let last_y = ((self.fs.mi_rows * MI_SIZE + sub_y) >> sub_y) - 1;
        let fp = &mut self.fs.curr_frame[plane];
        predict_intrabc(
            &mut fp.px,
            fp.stride,
            (x, y),
            (w, h),
            (start_x, start_y),
            (last_x, last_y),
            (round0, round1),
            bit_depth,
        );
    }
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
