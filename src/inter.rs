//! The mode info of a block of an inter frame (hidden feature `unstable-inter`): spec 5.11.18
//! `inter_frame_mode_info( )` and everything under it, `inter_segment_id( )` with
//! `get_segment_id( )`, `read_skip_mode( )`, `read_is_inter( )`, `intra_block_mode_info( )`,
//! `inter_block_mode_info( )` with `read_ref_frames( )`, the DRL index, `assign_mv( isCompound )`,
//! `read_interintra_mode( )`, `read_motion_mode( )`, `read_compound_type( )` and the
//! interpolation filters, with the CDF selection of spec 8.3.2 from `src/ctx.rs`. The vectors
//! are read by the `read_mv` of `src/intrabc.rs`.
//!
//! The prediction is in `src/intrabc.rs` (`compute_prediction( )`, translational only, step 5 of
//! docs/inter-decode.md). Each block records the coding tools it uses in `FrameState::tools`,
//! for the census of the syntax pass (docs/inter-decode.md, section 4); a block with a tool of a
//! later step ([`TileDecoder::needs_later_step`]) makes the frame `InterFrame`, or in the syntax
//! pass is set to mid-grey ([`TileDecoder::predict_mid_grey`]), as the syntax does not depend
//! on sample values.

use crate::consts::*;
use crate::ctx::{self, RefNeighbours};
use crate::error::Error;
use crate::header::get_relative_dist;
use crate::mvpred::{
    MvStack, find_mv_stack, find_warp_samples, has_overlappable_candidates, narrow_mv,
};
use crate::tables::{
    BLOCK_HEIGHT, BLOCK_WIDTH, NUM_4X4_BLOCKS_HIGH, NUM_4X4_BLOCKS_WIDE, WEDGE_BITS,
};
use crate::tile::TileDecoder;

/// The names of the bits of `FrameState::tools`, bit 0 first: a scaled reference, compound
/// average, distance weights, skip mode, wedge, difference weight, inter-intra, OBMC, local warp
/// and global warp.
pub(crate) const TOOLS: [&str; 10] = [
    "scaled",
    "average",
    "distance",
    "skip-mode",
    "wedge",
    "diffwtd",
    "interintra",
    "obmc",
    "localwarp",
    "globalwarp",
];
const SCALED: u16 = 1 << 0;
const AVERAGE: u16 = 1 << 1;
const DISTANCE: u16 = 1 << 2;
const SKIP_MODE: u16 = 1 << 3;
const WEDGE: u16 = 1 << 4;
const DIFFWTD: u16 = 1 << 5;
const INTERINTRA: u16 = 1 << 6;
const OBMC_TOOL: u16 = 1 << 7;
const LOCAL_WARP: u16 = 1 << 8;
const GLOBAL_WARP: u16 = 1 << 9;
/// The tools of steps 6 and 7 of docs/inter-decode.md, which the prediction does not have yet.
const LATER_STEPS: u16 = WEDGE | DIFFWTD | INTERINTRA | OBMC_TOOL | LOCAL_WARP | GLOBAL_WARP;

/// `get_mode( refList )` (spec 5.11.30) of a block with `YMode` equal to `y_mode`.
fn get_mode(y_mode: usize, ref_list: usize) -> usize {
    if ref_list == 0 {
        match y_mode {
            m if m < NEAREST_NEARESTMV => m,
            NEW_NEWMV | NEW_NEARESTMV | NEW_NEARMV => NEWMV,
            NEAREST_NEARESTMV | NEAREST_NEWMV => NEARESTMV,
            NEAR_NEARMV | NEAR_NEWMV => NEARMV,
            _ => GLOBALMV,
        }
    } else {
        match y_mode {
            NEW_NEWMV | NEAREST_NEWMV | NEAR_NEWMV => NEWMV,
            NEAREST_NEARESTMV | NEW_NEARESTMV => NEARESTMV,
            NEAR_NEARMV | NEW_NEARMV => NEARMV,
            _ => GLOBALMV,
        }
    }
}

/// `has_nearmv( )` (spec 5.11.23).
fn has_nearmv(y_mode: usize) -> bool {
    matches!(y_mode, NEARMV | NEAR_NEARMV | NEAR_NEWMV | NEW_NEARMV)
}

/// A reference frame of `RefFrame` as an index (`NONE` reads as `INTRA_FRAME`).
fn ref_index(r: i8) -> usize {
    usize::try_from(r).map_or(INTRA_FRAME, |r| r.min(ALTREF_FRAME))
}

impl TileDecoder<'_> {
    /// Spec 5.11.18 `inter_frame_mode_info( )`.
    ///
    /// # Errors
    /// `Invalid` for a segment id above `LastActiveSegId` or a motion vector out of range.
    pub(crate) fn inter_frame_mode_info(&mut self) -> Result<(), Error> {
        self.use_intrabc = false;
        let n = RefNeighbours::new(
            self.fs,
            self.mi_row,
            self.mi_col,
            self.avail_u,
            self.avail_l,
        );
        self.skip = false;
        self.inter_segment_id(true)?;
        self.read_skip_mode();
        if self.skip_mode {
            self.skip = true;
        } else {
            self.read_skip();
        }
        if !self.fh.seg_id_pre_skip {
            self.inter_segment_id(false)?;
        }
        self.lossless = self.fh.lossless_array[self.segment_id];
        self.read_cdef();
        self.read_delta_qindex();
        self.read_delta_lf();
        self.read_deltas = false;
        self.read_is_inter(&n);
        if self.is_inter {
            self.inter_block_mode_info(&n)
        } else {
            self.intra_block_mode_info();
            Ok(())
        }
    }

    /// Spec 5.11.19 `inter_segment_id( preSkip )`.
    fn inter_segment_id(&mut self, pre_skip: bool) -> Result<(), Error> {
        if !self.fh.segmentation_enabled {
            self.segment_id = 0;
            return Ok(());
        }
        let predicted_segment_id = self.get_segment_id();
        if !self.fh.segmentation_update_map {
            self.segment_id = predicted_segment_id;
            return Ok(());
        }
        if pre_skip && !self.fh.seg_id_pre_skip {
            self.segment_id = 0;
            return Ok(());
        }
        if !pre_skip && self.skip {
            self.set_seg_pred_context(false);
            return self.read_segment_id();
        }
        if !self.fh.segmentation_temporal_update {
            return self.read_segment_id();
        }
        let ctx = ctx::seg_id_predicted_ctx(
            &self.above_seg_pred_context,
            &self.left_seg_pred_context,
            self.mi_row,
            self.mi_col,
        );
        let seg_id_predicted = self
            .sd
            .read_cdf(&mut self.cdf.segment_id_predicted_cdf[ctx])
            != 0;
        if seg_id_predicted {
            self.segment_id = predicted_segment_id;
        } else {
            self.read_segment_id()?;
        }
        self.set_seg_pred_context(seg_id_predicted);
        Ok(())
    }

    /// Sets `AboveSegPredContext` and `LeftSegPredContext` over the block to `seg_id_predicted`.
    fn set_seg_pred_context(&mut self, seg_id_predicted: bool) {
        let v = u8::from(seg_id_predicted);
        let (c, w4) = (self.mi_col, NUM_4X4_BLOCKS_WIDE[self.mi_size]);
        let (r, h4) = (self.mi_row, NUM_4X4_BLOCKS_HIGH[self.mi_size]);
        if let Some(s) = self.above_seg_pred_context.get_mut(c..c + w4) {
            s.fill(v);
        }
        if let Some(s) = self.left_seg_pred_context.get_mut(r..r + h4) {
            s.fill(v);
        }
    }

    /// Spec 5.11.21 `get_segment_id( )`: the smallest id of `PrevSegmentIds` over the part of
    /// the block inside the frame. The map is the frame's, so the position and the size are the
    /// frame's (docs/inter-decode.md, section 3.11).
    pub(crate) fn get_segment_id(&self) -> usize {
        let Some(prev) = &self.fs.prev_segment_ids else {
            return 0;
        };
        let (mi_rows, mi_cols) = (self.fh.mi_rows as usize, self.fh.mi_cols as usize);
        let row = self.fs.mi_row0 + self.mi_row;
        let col = self.fs.mi_col0 + self.mi_col;
        let x_mis = mi_cols
            .saturating_sub(col)
            .min(NUM_4X4_BLOCKS_WIDE[self.mi_size]);
        let y_mis = mi_rows
            .saturating_sub(row)
            .min(NUM_4X4_BLOCKS_HIGH[self.mi_size]);
        let mut seg = 7;
        for y in 0..y_mis {
            let start = (row + y) * mi_cols + col;
            for &s in prev.v.get(start..start + x_mis).unwrap_or_default() {
                seg = seg.min(s);
            }
        }
        usize::from(seg)
    }

    /// Spec 5.11.10 `read_skip_mode( )`.
    fn read_skip_mode(&mut self) {
        self.skip_mode = if self.seg_feature_active(SEG_LVL_SKIP)
            || self.seg_feature_active(SEG_LVL_REF_FRAME)
            || self.seg_feature_active(SEG_LVL_GLOBALMV)
            || !self.fh.skip_mode_present
            || BLOCK_WIDTH[self.mi_size] < 8
            || BLOCK_HEIGHT[self.mi_size] < 8
        {
            false
        } else {
            let ctx = ctx::skip_mode_ctx(
                self.fs,
                self.mi_row,
                self.mi_col,
                self.avail_u,
                self.avail_l,
            );
            self.sd.read_cdf(&mut self.cdf.skip_mode_cdf[ctx]) != 0
        };
    }

    /// Spec 5.11.20 `read_is_inter( )`.
    fn read_is_inter(&mut self, n: &RefNeighbours) {
        self.is_inter = if self.skip_mode {
            true
        } else if self.seg_feature_active(SEG_LVL_REF_FRAME) {
            self.fh.feature_data[self.segment_id][SEG_LVL_REF_FRAME] != INTRA_FRAME as i16
        } else if self.seg_feature_active(SEG_LVL_GLOBALMV) {
            true
        } else {
            let ctx = ctx::is_inter_ctx(n);
            self.sd.read_cdf(&mut self.cdf.is_inter_cdf[ctx]) != 0
        };
    }

    /// Spec 5.11.22 `intra_block_mode_info( )`.
    fn intra_block_mode_info(&mut self) {
        self.ref_frame = [INTRA_FRAME as i8, NONE];
        let ctx = ctx::y_mode_ctx(self.mi_size);
        self.y_mode = self.sd.read_cdf(&mut self.cdf.y_mode_cdf[ctx]);
        self.intra_modes();
    }

    /// Spec 5.11.23 `inter_block_mode_info( )`.
    fn inter_block_mode_info(&mut self, n: &RefNeighbours) -> Result<(), Error> {
        self.palette_size_y = 0;
        self.palette_size_uv = 0;
        self.read_ref_frames(n);
        let is_compound = self.ref_frame[1] > INTRA_FRAME as i8;
        let st = find_mv_stack(&self.block());
        self.y_mode = if self.skip_mode {
            NEAREST_NEARESTMV
        } else if self.seg_feature_active(SEG_LVL_SKIP) || self.seg_feature_active(SEG_LVL_GLOBALMV)
        {
            GLOBALMV
        } else if is_compound {
            let ctx = ctx::compound_mode_ctx(st.new_mv_context, st.ref_mv_context);
            NEAREST_NEARESTMV + self.sd.read_cdf(&mut self.cdf.compound_mode_cdf[ctx])
        } else if self
            .sd
            .read_cdf(&mut self.cdf.new_mv_cdf[st.new_mv_context])
            == 0
        {
            NEWMV
        } else if self
            .sd
            .read_cdf(&mut self.cdf.zero_mv_cdf[st.zero_mv_context])
            == 0
        {
            GLOBALMV
        } else if self
            .sd
            .read_cdf(&mut self.cdf.ref_mv_cdf[st.ref_mv_context])
            == 0
        {
            NEARESTMV
        } else {
            NEARMV
        };
        let ref_mv_idx = if self.y_mode == NEWMV || self.y_mode == NEW_NEWMV {
            self.read_drl(&st, 0)
        } else if has_nearmv(self.y_mode) {
            self.read_drl(&st, 1)
        } else {
            0
        };
        self.assign_inter_mv(&st, is_compound, ref_mv_idx)?;
        let wedge_interintra = self.read_interintra_mode(is_compound);
        self.read_motion_mode(is_compound);
        self.read_compound_type(n, is_compound, wedge_interintra);
        self.read_interp_filters(n);
        self.record_tools(is_compound);
        Ok(())
    }

    /// The `drl_mode` loop of spec 5.11.23 from `idx` `first` (0 for a new MV, 1 with
    /// `has_nearmv( )`): returns `RefMvIdx`.
    fn read_drl(&mut self, st: &MvStack, first: usize) -> usize {
        let mut ref_mv_idx = first;
        for idx in first..first + 2 {
            if st.num > idx + 1 {
                let ctx = st.drl_ctx_stack[idx];
                if self.sd.read_cdf(&mut self.cdf.drl_mode_cdf[ctx]) == 0 {
                    return idx;
                }
                ref_mv_idx = idx + 1;
            }
        }
        ref_mv_idx
    }

    /// Spec 5.11.25 `read_ref_frames( )`.
    fn read_ref_frames(&mut self, n: &RefNeighbours) {
        let rf = |r: usize| r as i8;
        if self.skip_mode {
            let [a, b] = self.fh.skip_mode_frame;
            self.ref_frame = [rf(a.min(ALTREF_FRAME)), rf(b.min(ALTREF_FRAME))];
            return;
        }
        if self.seg_feature_active(SEG_LVL_REF_FRAME) {
            let r = self.fh.feature_data[self.segment_id][SEG_LVL_REF_FRAME];
            self.ref_frame = [r.clamp(0, ALTREF_FRAME as i16) as i8, NONE];
            return;
        }
        if self.seg_feature_active(SEG_LVL_SKIP) || self.seg_feature_active(SEG_LVL_GLOBALMV) {
            self.ref_frame = [rf(LAST_FRAME), NONE];
            return;
        }
        let bw4 = NUM_4X4_BLOCKS_WIDE[self.mi_size];
        let bh4 = NUM_4X4_BLOCKS_HIGH[self.mi_size];
        let comp_mode = if self.fh.reference_select && bw4.min(bh4) >= 2 {
            let ctx = ctx::comp_mode_ctx(n);
            self.sd.read_cdf(&mut self.cdf.comp_mode_cdf[ctx])
        } else {
            SINGLE_REFERENCE
        };
        self.ref_frame = if comp_mode == COMPOUND_REFERENCE {
            let ctx = ctx::comp_ref_type_ctx(n);
            let comp_ref_type = self.sd.read_cdf(&mut self.cdf.comp_ref_type_cdf[ctx]);
            let [a, b] = if comp_ref_type == UNIDIR_COMP_REFERENCE {
                self.read_uni_comp_refs(n)
            } else {
                self.read_bidir_comp_refs(n)
            };
            [rf(a), rf(b)]
        } else {
            [rf(self.read_single_ref(n)), NONE]
        };
    }

    /// The unidirectional compound references of `read_ref_frames( )`.
    fn read_uni_comp_refs(&mut self, n: &RefNeighbours) -> [usize; 2] {
        let mut bit = |cdf: usize, ctx: usize| {
            self.sd.read_cdf(&mut self.cdf.uni_comp_ref_cdf[ctx][cdf]) != 0
        };
        if bit(0, ctx::single_ref_p1_ctx(n)) {
            [BWDREF_FRAME, ALTREF_FRAME]
        } else if !bit(1, ctx::uni_comp_ref_p1_ctx(n)) {
            [LAST_FRAME, LAST2_FRAME]
        } else if bit(2, ctx::comp_ref_p2_ctx(n)) {
            [LAST_FRAME, GOLDEN_FRAME]
        } else {
            [LAST_FRAME, LAST3_FRAME]
        }
    }

    /// The bidirectional compound references of `read_ref_frames( )`.
    fn read_bidir_comp_refs(&mut self, n: &RefNeighbours) -> [usize; 2] {
        let mut fwd =
            |cdf: usize, ctx: usize| self.sd.read_cdf(&mut self.cdf.comp_ref_cdf[ctx][cdf]) != 0;
        let ref0 = if !fwd(0, ctx::comp_ref_ctx(n)) {
            if fwd(1, ctx::comp_ref_p1_ctx(n)) {
                LAST2_FRAME
            } else {
                LAST_FRAME
            }
        } else if fwd(2, ctx::comp_ref_p2_ctx(n)) {
            GOLDEN_FRAME
        } else {
            LAST3_FRAME
        };
        let mut bwd = |cdf: usize, ctx: usize| {
            self.sd.read_cdf(&mut self.cdf.comp_bwd_ref_cdf[ctx][cdf]) != 0
        };
        let ref1 = if !bwd(0, ctx::comp_bwdref_ctx(n)) {
            if bwd(1, ctx::comp_bwdref_p1_ctx(n)) {
                ALTREF2_FRAME
            } else {
                BWDREF_FRAME
            }
        } else {
            ALTREF_FRAME
        };
        [ref0, ref1]
    }

    /// The single reference of `read_ref_frames( )`.
    fn read_single_ref(&mut self, n: &RefNeighbours) -> usize {
        let mut p =
            |cdf: usize, ctx: usize| self.sd.read_cdf(&mut self.cdf.single_ref_cdf[ctx][cdf]) != 0;
        if p(0, ctx::single_ref_p1_ctx(n)) {
            if p(1, ctx::comp_bwdref_ctx(n)) {
                ALTREF_FRAME
            } else if p(5, ctx::comp_bwdref_p1_ctx(n)) {
                ALTREF2_FRAME
            } else {
                BWDREF_FRAME
            }
        } else if p(2, ctx::comp_ref_ctx(n)) {
            if p(4, ctx::comp_ref_p2_ctx(n)) {
                GOLDEN_FRAME
            } else {
                LAST3_FRAME
            }
        } else if p(3, ctx::comp_ref_p1_ctx(n)) {
            LAST2_FRAME
        } else {
            LAST_FRAME
        }
    }

    /// Spec 5.11.26 `assign_mv( isCompound )` of a block without `use_intrabc` (the intra block
    /// copy one is in `src/intrabc.rs`), `ref_mv_idx` being `RefMvIdx`. Every `Mv` passes the
    /// range check of the assign mv semantics.
    fn assign_inter_mv(
        &mut self,
        st: &MvStack,
        is_compound: bool,
        ref_mv_idx: usize,
    ) -> Result<(), Error> {
        self.mv = [[0; 2]; 2];
        for i in 0..1 + usize::from(is_compound) {
            let comp_mode = get_mode(self.y_mode, i);
            let pred_mv = if comp_mode == GLOBALMV {
                st.global_mvs[i]
            } else if comp_mode == NEARESTMV || (comp_mode == NEWMV && st.num <= 1) {
                st.mv[0][i]
            } else {
                st.mv[ref_mv_idx][i]
            };
            self.mv[i] = if comp_mode == NEWMV {
                self.read_mv(pred_mv)?
            } else {
                narrow_mv(pred_mv)?
            };
        }
        Ok(())
    }

    /// Spec 5.11.28 `read_interintra_mode( isCompound )`: returns `wedge_interintra`.
    fn read_interintra_mode(&mut self, is_compound: bool) -> bool {
        self.interintra = false;
        if self.skip_mode
            || !self.seq.enable_interintra_compound
            || is_compound
            || !(BLOCK_8X8..=BLOCK_32X32).contains(&self.mi_size)
        {
            return false;
        }
        let ctx = ctx::interintra_ctx(self.mi_size);
        self.interintra = self.sd.read_cdf(&mut self.cdf.inter_intra_cdf[ctx]) != 0;
        if !self.interintra {
            return false;
        }
        // interintra_mode is only read by the prediction (step 6 of docs/inter-decode.md).
        self.sd.read_cdf(&mut self.cdf.inter_intra_mode_cdf[ctx]);
        self.ref_frame[1] = INTRA_FRAME as i8;
        self.angle_delta_y = 0;
        self.angle_delta_uv = 0;
        self.use_filter_intra = false;
        let wedge_interintra = self
            .sd
            .read_cdf(&mut self.cdf.wedge_inter_intra_cdf[self.mi_size])
            != 0;
        if wedge_interintra {
            self.sd
                .read_cdf(&mut self.cdf.wedge_index_cdf[self.mi_size]);
        }
        wedge_interintra
    }

    /// Spec 5.11.27 `read_motion_mode( isCompound )`.
    fn read_motion_mode(&mut self, is_compound: bool) {
        self.motion_mode = SIMPLE;
        let ref0 = ref_index(self.ref_frame[0]);
        let global = self.y_mode == GLOBALMV || self.y_mode == GLOBAL_GLOBALMV;
        if self.skip_mode
            || !self.fh.is_motion_mode_switchable
            || BLOCK_WIDTH[self.mi_size].min(BLOCK_HEIGHT[self.mi_size]) < 8
            || (!self.fh.force_integer_mv && global && self.fh.gm_type[ref0] > TRANSLATION)
            || is_compound
            || self.ref_frame[1] == INTRA_FRAME as i8
            || !has_overlappable_candidates(&self.block())
        {
            return;
        }
        let mv = self.mv[0].map(i32::from);
        let num_samples = find_warp_samples(&self.block(), mv).num_samples;
        if self.fh.force_integer_mv
            || num_samples == 0
            || !self.fh.allow_warped_motion
            || self.fh.ref_scaled[ref0]
        {
            if self.sd.read_cdf(&mut self.cdf.use_obmc_cdf[self.mi_size]) != 0 {
                self.motion_mode = OBMC;
            }
        } else {
            self.motion_mode = self
                .sd
                .read_cdf(&mut self.cdf.motion_mode_cdf[self.mi_size]);
        }
    }

    /// Spec 5.11.29 `read_compound_type( isCompound )`.
    fn read_compound_type(&mut self, n: &RefNeighbours, is_compound: bool, wedge_interintra: bool) {
        self.comp_group_idx = false;
        self.compound_idx = true;
        if self.skip_mode {
            self.compound_type = COMPOUND_AVERAGE;
            return;
        }
        if !is_compound {
            self.compound_type = if !self.interintra {
                COMPOUND_AVERAGE
            } else if wedge_interintra {
                COMPOUND_WEDGE
            } else {
                COMPOUND_INTRA
            };
            return;
        }
        let (r, c) = (self.mi_row, self.mi_col);
        if self.seq.enable_masked_compound {
            let ctx = ctx::comp_group_idx_ctx(self.fs, n, r, c);
            self.comp_group_idx = self.sd.read_cdf(&mut self.cdf.comp_group_idx_cdf[ctx]) != 0;
        }
        self.compound_type = if self.comp_group_idx {
            if WEDGE_BITS[self.mi_size] == 0 {
                COMPOUND_DIFFWTD
            } else {
                self.sd
                    .read_cdf(&mut self.cdf.compound_type_cdf[self.mi_size])
            }
        } else if self.seq.enable_jnt_comp {
            let hint = |r: i8| self.fh.order_hints[ref_index(r)];
            let fwd = get_relative_dist(self.seq, hint(self.ref_frame[0]), self.fh.order_hint);
            let bck = get_relative_dist(self.seq, hint(self.ref_frame[1]), self.fh.order_hint);
            let ctx = ctx::compound_idx_ctx(self.fs, n, r, c, fwd, bck);
            self.compound_idx = self.sd.read_cdf(&mut self.cdf.compound_idx_cdf[ctx]) != 0;
            if self.compound_idx {
                COMPOUND_AVERAGE
            } else {
                COMPOUND_DISTANCE
            }
        } else {
            COMPOUND_AVERAGE
        };
        if self.compound_type == COMPOUND_WEDGE {
            // wedge_index, wedge_sign and mask_type are only read by the prediction (step 6).
            self.sd
                .read_cdf(&mut self.cdf.wedge_index_cdf[self.mi_size]);
            self.sd.read_literal(1);
        } else if self.compound_type == COMPOUND_DIFFWTD {
            self.sd.read_literal(1);
        }
    }

    /// The interpolation filters at the end of spec 5.11.23.
    fn read_interp_filters(&mut self, n: &RefNeighbours) {
        if self.fh.interpolation_filter != SWITCHABLE {
            self.interp_filter = [self.fh.interpolation_filter; 2];
            return;
        }
        let dirs = if self.seq.enable_dual_filter { 2 } else { 1 };
        for dir in 0..dirs {
            self.interp_filter[dir] = if self.needs_interp_filter() {
                let (r, c) = (self.mi_row, self.mi_col);
                let ctx = ctx::interp_filter_ctx(self.fs, n, r, c, self.ref_frame, dir);
                self.sd.read_cdf(&mut self.cdf.interp_filter_cdf[ctx]) as u8
            } else {
                EIGHTTAP
            };
        }
        if !self.seq.enable_dual_filter {
            self.interp_filter[1] = self.interp_filter[0];
        }
    }

    /// `needs_interp_filter( )` (spec 5.11.23).
    fn needs_interp_filter(&self) -> bool {
        let large = BLOCK_WIDTH[self.mi_size].min(BLOCK_HEIGHT[self.mi_size]) >= 8;
        let gm = |r: i8| self.fh.gm_type[ref_index(r)];
        if self.skip_mode || self.motion_mode == LOCALWARP {
            false
        } else if large && self.y_mode == GLOBALMV {
            gm(self.ref_frame[0]) == TRANSLATION
        } else if large && self.y_mode == GLOBAL_GLOBALMV {
            gm(self.ref_frame[0]) == TRANSLATION || gm(self.ref_frame[1]) == TRANSLATION
        } else {
            true
        }
    }

    /// Adds the coding tools of this inter block to `FrameState::tools` ([`TOOLS`]).
    fn record_tools(&mut self, is_compound: bool) {
        self.fs.tools |= self.tools(is_compound);
    }

    /// True when this inter block uses a tool that the prediction does not have yet: wedge,
    /// difference weight, inter-intra (step 6 of docs/inter-decode.md), OBMC, local or global
    /// warp (step 7). The same [`TOOLS`] as the census, so the frames this refuses are those
    /// that `tests/parity/inter-frames.txt` leaves out.
    pub(crate) fn needs_later_step(&self) -> bool {
        let is_compound = self.ref_frame[1] > INTRA_FRAME as i8;
        (self.tools(is_compound) & LATER_STEPS) != 0
    }

    /// The coding tools of this inter block ([`TOOLS`]). Global warp is counted from the
    /// conditions of `useWarp` (spec 7.11.3.1) without the shear check of `globalValid`, so a
    /// block it names may still predict without warp; local warp is counted without the
    /// `LocalValid` of the warp estimation.
    fn tools(&self, is_compound: bool) -> u16 {
        let mut t = 0;
        let large = BLOCK_WIDTH[self.mi_size].min(BLOCK_HEIGHT[self.mi_size]) >= 8;
        let global = self.y_mode == GLOBALMV || self.y_mode == GLOBAL_GLOBALMV;
        for &r in &self.ref_frame[..1 + usize::from(is_compound)] {
            let r = ref_index(r);
            if self.fh.ref_scaled[r] {
                t |= SCALED;
            } else if large
                && global
                && !self.fh.force_integer_mv
                && self.fh.gm_type[r] > TRANSLATION
            {
                t |= GLOBAL_WARP;
            }
        }
        if self.skip_mode {
            t |= SKIP_MODE;
        }
        t |= match self.compound_type {
            COMPOUND_AVERAGE if is_compound => AVERAGE,
            COMPOUND_DISTANCE => DISTANCE,
            COMPOUND_WEDGE => WEDGE,
            COMPOUND_DIFFWTD => DIFFWTD,
            _ => 0,
        };
        if self.interintra {
            t |= INTERINTRA;
        }
        t |= match self.motion_mode {
            OBMC => OBMC_TOOL,
            LOCALWARP => LOCAL_WARP,
            _ => 0,
        };
        t
    }

    /// The prediction of the syntax pass: the `w` x `h` block at (`x`, `y`) of plane `plane` of
    /// `CurrFrame` is set to mid-grey (`1 << (BitDepth - 1)`), clipped to the plane.
    pub(crate) fn predict_mid_grey(
        &mut self,
        plane: usize,
        x: usize,
        y: usize,
        w: usize,
        h: usize,
    ) {
        let grey = 1u16 << self.fs.bit_depth.saturating_sub(1).min(15);
        let Some(p) = self.fs.curr_frame.get_mut(plane) else {
            return;
        };
        let w = w.min(p.width.saturating_sub(x));
        for row in y..(y + h).min(p.height) {
            let start = row * p.stride + x;
            if let Some(s) = p.px.get_mut(start..start + w) {
                s.fill(grey);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cdf::CdfContext;
    use crate::frame::{Booked, FrameState};
    use crate::header::{FrameHeader, Starts, TileInfo};
    use crate::ledger::Ledger;
    use crate::seq::SequenceHeader;
    use std::sync::Arc;

    /// A 48 x 32 mode info frame of 3 x 2 tiles of 16 x 16.
    fn header() -> FrameHeader {
        FrameHeader {
            frame_width: 192,
            frame_height: 128,
            upscaled_width: 192,
            mi_cols: 48,
            mi_rows: 32,
            tile_info: TileInfo {
                tile_cols: 3,
                tile_rows: 2,
                mi_col_starts: Starts::of(&[0, 16, 32, 48]),
                mi_row_starts: Starts::of(&[0, 16, 32]),
                ..Default::default()
            },
            ..FrameHeader::default()
        }
    }

    /// `get_segment_id( )` of a `size` block at `MiRow`, `MiCol` (frame positions) of the
    /// frame, decoded by the frame state and by the state of tile (`tile_row`, `tile_col`).
    fn segment_ids(
        map: &[u8],
        (tile_row, tile_col): (usize, usize),
        (row, col, size): (usize, usize, usize),
    ) -> (usize, usize) {
        let h = header();
        let seq = SequenceHeader::parse(&crate::seq::tests::still_sequence_header(), 0).unwrap();
        let ledger = Arc::new(Ledger::default());
        ledger.reset(64 << 20, 0).unwrap();
        let mut prev = Booked::zeroed(map.len(), &ledger).unwrap();
        prev.v.copy_from_slice(map);
        let prev = Some(Arc::new(prev));
        let frame_cdf = CdfContext::new_boxed();
        let data = [0u8; 8];
        let mut fs = FrameState::new(&h, &seq, &ledger).unwrap();
        fs.prev_segment_ids = prev.clone();
        let mut ts = FrameState::new_tile(&h, &seq, &ledger, tile_row, tile_col).unwrap();
        ts.prev_segment_ids = prev;
        let (row0, col0) = (ts.mi_row0, ts.mi_col0);
        let mut f =
            TileDecoder::new(&data, tile_row, tile_col, &frame_cdf, &mut fs, &h, &seq).unwrap();
        (f.mi_row, f.mi_col, f.mi_size) = (row, col, size);
        let mut t = TileDecoder::new(&data, 0, 0, &frame_cdf, &mut ts, &h, &seq).unwrap();
        (t.mi_row, t.mi_col, t.mi_size) = (row - row0, col - col0, size);
        (f.get_segment_id(), t.get_segment_id())
    }

    /// The tile state of a frame of tiles reads `PrevSegmentIds` at the frame position of the
    /// block, as the frame state does, and only inside the frame.
    #[test]
    fn the_predicted_segment_id_is_read_at_the_frame_position() {
        let mut x = 0x2545_f491_u32;
        let map: Vec<u8> = (0..48 * 32)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                (x >> 24) as u8 & 7
            })
            .collect();
        for row in 16..32 {
            for col in 16..32 {
                let want = map[row * 48 + col];
                let got = segment_ids(&map, (1, 1), (row, col, BLOCK_4X4));
                assert_eq!(got, (usize::from(want), usize::from(want)), "{row}, {col}");
            }
        }
        let cells = [20 * 48 + 20, 20 * 48 + 21, 21 * 48 + 20, 21 * 48 + 21];
        let want = usize::from(cells.iter().map(|&i| map[i]).min().unwrap_or(7));
        assert_eq!(segment_ids(&map, (1, 1), (20, 20, BLOCK_8X8)), (want, want));
        // A 64x64 block at (24, 40) crosses the bottom and right frame edges: only rows 24..32
        // and columns 40..48 count, not the next rows the stride would wrap into.
        let mut edge = vec![0; 48 * 32];
        for row in 24..32 {
            edge[row * 48 + 40..row * 48 + 48].fill(5);
        }
        assert_eq!(segment_ids(&edge, (1, 2), (24, 40, BLOCK_64X64)), (5, 5));
    }
}
