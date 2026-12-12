//! Motion vector prediction: `find_mv_stack( )` (spec 7.10.2), has overlappable candidates
//! (7.10.3) and find warp samples (7.10.4), as free functions over a [`FrameState`], so an
//! encoder derives the same candidates as the decoder.
//!
//! A [`Block`] is given in the coordinates of its state: a tile state
//! ([`FrameState::new_tile`]) counts from its origin `mi_row0`, `mi_col0`. The neighbour scans,
//! `is_inside`, the parities and the 64x64 checks work in those coordinates (a tile starts on a
//! superblock, so the parities are the frame's). The clamps (5.11.53, 5.11.54), the global motion
//! vector (7.10.2.1), the index into `MotionFieldMvs` (7.10.2.6) and the positions of the warp
//! samples (7.10.4.2) take the position in the frame and the frame's `MiRows` and `MiCols`
//! (docs/inter-decode.md, section 3.11).
//!
//! Intra block copy calls [`find_mv_stack`] with `RefFrame` equal to `INTRA_FRAME`, `NONE`.
//! What only an inter frame uses (the temporal scan, the compound candidates, the contexts of
//! the inter syntax, 7.10.3 and 7.10.4) is built with the hidden feature `unstable-inter` only.

// The inter syntax (src/inter.rs) reads only `NumSamples` of 7.10.4; the warp of step 7 of
// docs/inter-decode.md reads the rest.
#![cfg_attr(feature = "unstable-inter", allow(dead_code))]

use crate::consts::*;
use crate::error::Error;
use crate::frame::FrameState;
use crate::header::FrameHeader;
use crate::tables::{BLOCK_HEIGHT, BLOCK_WIDTH, NUM_4X4_BLOCKS_HIGH, NUM_4X4_BLOCKS_WIDE};
use std::ops::Range;

/// The block the processes of this module run for, in the coordinates of `fs`.
pub(crate) struct Block<'a> {
    /// The decode state: the frame's, or a tile's.
    pub fs: &'a FrameState,
    pub fh: &'a FrameHeader,
    /// `MiRowStart..MiRowEnd` of the tile, in the coordinates of `fs`.
    pub rows: Range<usize>,
    /// `MiColStart..MiColEnd` of the tile, in the coordinates of `fs`.
    pub cols: Range<usize>,
    /// `MiRow`, in the coordinates of `fs`.
    pub mi_row: usize,
    /// `MiCol`, in the coordinates of `fs`.
    pub mi_col: usize,
    /// `MiSize`.
    pub mi_size: usize,
    /// `RefFrame[ 0 ]` and `RefFrame[ 1 ]`.
    pub ref_frame: [i8; 2],
    /// `MotionFieldMvs` of the frame (spec 7.9, `crate::mfmv`): `REFS_PER_FRAME` fields of
    /// `MiRows >> 1` x `MiCols >> 1`, from `LAST_FRAME` on. Read only with `use_ref_frame_mvs`.
    #[cfg(feature = "unstable-inter")]
    pub motion_field: &'a [[i16; 2]],
}

impl Block<'_> {
    /// The mode info index of (`r`, `c`) when `is_inside( r, c )` (spec 5.11.51), else `None`.
    fn pos(&self, r: isize, c: isize) -> Option<usize> {
        let (r, c) = (usize::try_from(r).ok()?, usize::try_from(c).ok()?);
        if self.rows.contains(&r) && self.cols.contains(&c) {
            Some(r * self.fs.mi_cols + c)
        } else {
            None
        }
    }

    /// `isCompound`: `RefFrame[ 1 ] > INTRA_FRAME`, as `inter_block_mode_info( )` sets it.
    fn is_compound(&self) -> bool {
        self.ref_frame[1] > INTRA_FRAME as i8
    }

    /// `GmType[ r ]`; `IDENTITY` for `INTRA_FRAME` and `NONE`.
    fn gm_type(&self, r: i8) -> usize {
        match usize::try_from(r) {
            Ok(r) if r > INTRA_FRAME => self.fh.gm_type.get(r).copied().unwrap_or(IDENTITY),
            _ => IDENTITY,
        }
    }

    /// `RefFrameSignBias[ r ]`.
    fn sign_bias(&self, r: i8) -> bool {
        let bias = usize::try_from(r)
            .ok()
            .and_then(|r| self.fh.ref_frame_sign_bias.get(r));
        bias == Some(&true)
    }

    /// `MiRow` in the frame.
    fn frame_row(&self) -> usize {
        self.fs.mi_row0 + self.mi_row
    }

    /// `MiCol` in the frame.
    fn frame_col(&self) -> usize {
        self.fs.mi_col0 + self.mi_col
    }
}

/// The output of [`find_mv_stack`].
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct MvStack {
    /// `RefStackMv[ idx ][ list ]`, `[ row, col ]` in 1/8 sample units.
    pub mv: [[[i32; 2]; 2]; MAX_REF_MV_STACK_SIZE],
    /// `WeightStack`.
    pub weight: [u32; MAX_REF_MV_STACK_SIZE],
    /// `NumMvFound`.
    pub num: usize,
    /// `GlobalMvs`.
    pub global_mvs: [[i32; 2]; 2],
    /// `NewMvContext`.
    #[cfg(feature = "unstable-inter")]
    pub new_mv_context: usize,
    /// `RefMvContext`.
    #[cfg(feature = "unstable-inter")]
    pub ref_mv_context: usize,
    /// `ZeroMvContext`.
    #[cfg(feature = "unstable-inter")]
    pub zero_mv_context: usize,
    /// `DrlCtxStack`.
    #[cfg(feature = "unstable-inter")]
    pub drl_ctx_stack: [usize; MAX_REF_MV_STACK_SIZE],
    /// `FoundMatch`.
    #[cfg(feature = "unstable-inter")]
    found_match: bool,
    /// `foundAboveMatch` and `foundLeftMatch`.
    #[cfg(feature = "unstable-inter")]
    found: [bool; 2],
    /// `NewMvCount`.
    #[cfg(feature = "unstable-inter")]
    new_mv_count: u32,
    /// `RefIdMvs[ list ]` and `RefIdCount[ list ]` of the compound extra search.
    #[cfg(feature = "unstable-inter")]
    ref_id: [([[i32; 2]; 2], usize); 2],
    /// `RefDiffMvs[ list ]` and `RefDiffCount[ list ]`.
    #[cfg(feature = "unstable-inter")]
    ref_diff: [([[i32; 2]; 2], usize); 2],
}

#[cfg(feature = "unstable-inter")]
impl MvStack {
    /// Adds `FoundMatch` of the scan just done to `foundAboveMatch` (`side` 0) or
    /// `foundLeftMatch` (`side` 1), and clears it.
    fn found_on(&mut self, side: usize) {
        self.found[side] |= std::mem::take(&mut self.found_match);
    }

    /// `foundAboveMatch + foundLeftMatch`.
    fn matches(&self) -> usize {
        self.found.iter().filter(|&&f| f).count()
    }
}

/// `Clip3( x, y, z )` (spec 4.7). Unlike `Ord::clamp` it does not panic when `x > y`.
pub(crate) fn clip3(x: i32, y: i32, z: i32) -> i32 {
    if z < x { x } else { z.min(y) }
}

/// `Round2Signed( x, n )` (spec 4.7).
pub(crate) fn round2_signed(x: i64, n: usize) -> i64 {
    let r = (x.abs() + ((1i64 << n) >> 1)) >> n;
    if x >= 0 { r } else { -r }
}

/// The range check of `is_mv_valid( )` (assign mv semantics): a component of magnitude `2^14` or
/// more breaks a requirement of bitstream conformance that the syntax does not guarantee, so it
/// is `Invalid`; else the vector as `Mvs` keeps it.
///
/// # Errors
/// `Invalid` for a component outside `(-2^14, 2^14)`.
pub(crate) fn narrow_mv(mv: [i32; 2]) -> Result<[i16; 2], Error> {
    let narrow = |v: i32| {
        if v.unsigned_abs() < 1 << 14 {
            Ok(v as i16)
        } else {
            Err(Error::Invalid("motion vector out of range"))
        }
    };
    Ok([narrow(mv[0])?, narrow(mv[1])?])
}

/// Spec 7.10.2 find MV stack process, with `isCompound` from `b.ref_frame`.
pub(crate) fn find_mv_stack(b: &Block<'_>) -> MvStack {
    let bw4 = NUM_4X4_BLOCKS_WIDE[b.mi_size];
    let bh4 = NUM_4X4_BLOCKS_HIGH[b.mi_size];
    let mut st = MvStack::default();
    st.global_mvs[0] = setup_global_mv(b, 0);
    if b.is_compound() {
        st.global_mvs[1] = setup_global_mv(b, 1);
    }
    scan_row(b, -1, &mut st);
    scan_col(b, -1, &mut st);
    if bw4.max(bh4) <= 16 {
        scan_point(b, -1, bw4 as isize, &mut st);
    }
    let num_nearest = st.num;
    // CloseMatches and numNew.
    #[cfg(feature = "unstable-inter")]
    let (close_matches, num_new) = (st.matches(), st.new_mv_count);
    for w in &mut st.weight[..num_nearest] {
        *w += REF_CAT_LEVEL as u32;
    }
    #[cfg(feature = "unstable-inter")]
    if b.fh.use_ref_frame_mvs {
        temporal_scan(b, &mut st);
    }
    scan_point(b, -1, -1, &mut st);
    scan_row(b, -3, &mut st);
    scan_col(b, -3, &mut st);
    if bh4 > 1 {
        scan_row(b, -5, &mut st);
    }
    if bw4 > 1 {
        scan_col(b, -5, &mut st);
    }
    sort_stack(&mut st, 0, num_nearest);
    let num = st.num;
    sort_stack(&mut st, num_nearest, num);
    if st.num < 2 {
        extra_search(b, &mut st);
    }
    #[cfg(feature = "unstable-inter")]
    set_contexts(&mut st, close_matches, num_new);
    // The clamping of 7.10.2.14.
    let bh = BLOCK_HEIGHT[b.mi_size] as i32;
    let bw = BLOCK_WIDTH[b.mi_size] as i32;
    let lists = if b.is_compound() { 2 } else { 1 };
    for entry in &mut st.mv[..st.num] {
        for m in &mut entry[..lists] {
            m[0] = clamp_mv_row(b, m[0], MV_BORDER as i32 + bh * 8);
            m[1] = clamp_mv_col(b, m[1], MV_BORDER as i32 + bw * 8);
        }
    }
    st
}

/// Spec 7.10.2.1 setup global MV process for `RefFrame[ list ]`, at the block's position in the
/// frame.
fn setup_global_mv(b: &Block<'_>, list: usize) -> [i32; 2] {
    let r = b.ref_frame[list];
    let typ = b.gm_type(r);
    let p = usize::try_from(r)
        .ok()
        .and_then(|r| b.fh.gm_params.get(r))
        .copied()
        .unwrap_or_default();
    let mut mv = if typ == IDENTITY {
        [0, 0]
    } else if typ == TRANSLATION {
        let shift = WARPEDMODEL_PREC_BITS - 3;
        [p[0] >> shift, p[1] >> shift]
    } else {
        // The parameters are bounded by the header syntax (below 2^23 in magnitude), so the
        // products fit an `i64` and the rounded results an `i32`.
        let p = p.map(i64::from);
        let x = (b.frame_col() * MI_SIZE + BLOCK_WIDTH[b.mi_size] / 2 - 1) as i64;
        let y = (b.frame_row() * MI_SIZE + BLOCK_HEIGHT[b.mi_size] / 2 - 1) as i64;
        let one = 1i64 << WARPEDMODEL_PREC_BITS;
        let xc = (p[2] - one) * x + p[3] * y + p[0];
        let yc = p[4] * x + (p[5] - one) * y + p[1];
        if b.fh.allow_high_precision_mv {
            let n = WARPEDMODEL_PREC_BITS - 3;
            [round2_signed(yc, n) as i32, round2_signed(xc, n) as i32]
        } else {
            let n = WARPEDMODEL_PREC_BITS - 2;
            let (row, col) = (round2_signed(yc, n) as i32, round2_signed(xc, n) as i32);
            [row * 2, col * 2]
        }
    };
    lower_mv_precision(b.fh, &mut mv);
    mv
}

/// Spec 7.10.2.2 scan row process.
fn scan_row(b: &Block<'_>, mut delta_row: isize, st: &mut MvStack) {
    let bw4 = NUM_4X4_BLOCKS_WIDE[b.mi_size];
    let end4 = bw4.min(b.fs.mi_cols.saturating_sub(b.mi_col)).min(16);
    let mut delta_col = 0isize;
    let use_step16 = bw4 >= 16;
    if delta_row.abs() > 1 {
        delta_row += (b.mi_row & 1) as isize;
        delta_col = 1 - (b.mi_col & 1) as isize;
    }
    let mut i = 0;
    while i < end4 {
        let mv_row = b.mi_row as isize + delta_row;
        let mv_col = b.mi_col as isize + delta_col + i as isize;
        let Some(idx) = b.pos(mv_row, mv_col) else {
            break;
        };
        let mut len = bw4.min(NUM_4X4_BLOCKS_WIDE[usize::from(b.fs.mi_sizes[idx])]);
        if delta_row.abs() > 1 {
            len = len.max(2);
        }
        if use_step16 {
            len = len.max(4);
        }
        add_ref_mv_candidate(b, idx, (len * 2) as u32, st);
        i += len;
    }
    #[cfg(feature = "unstable-inter")]
    st.found_on(0);
}

/// Spec 7.10.2.3 scan col process.
fn scan_col(b: &Block<'_>, mut delta_col: isize, st: &mut MvStack) {
    let bh4 = NUM_4X4_BLOCKS_HIGH[b.mi_size];
    let end4 = bh4.min(b.fs.mi_rows.saturating_sub(b.mi_row)).min(16);
    let mut delta_row = 0isize;
    let use_step16 = bh4 >= 16;
    if delta_col.abs() > 1 {
        delta_row = 1 - (b.mi_row & 1) as isize;
        delta_col += (b.mi_col & 1) as isize;
    }
    let mut i = 0;
    while i < end4 {
        let mv_row = b.mi_row as isize + delta_row + i as isize;
        let mv_col = b.mi_col as isize + delta_col;
        let Some(idx) = b.pos(mv_row, mv_col) else {
            break;
        };
        let mut len = bh4.min(NUM_4X4_BLOCKS_HIGH[usize::from(b.fs.mi_sizes[idx])]);
        if delta_col.abs() > 1 {
            len = len.max(2);
        }
        if use_step16 {
            len = len.max(4);
        }
        add_ref_mv_candidate(b, idx, (len * 2) as u32, st);
        i += len;
    }
    #[cfg(feature = "unstable-inter")]
    st.found_on(1);
}

/// Spec 7.10.2.4 scan point process. A position not decoded yet has `IsInters` 0, which
/// `add_ref_mv_candidate` ignores: the spec's "has been written" test.
fn scan_point(b: &Block<'_>, delta_row: isize, delta_col: isize, st: &mut MvStack) {
    let mv_row = b.mi_row as isize + delta_row;
    let mv_col = b.mi_col as isize + delta_col;
    if let Some(idx) = b.pos(mv_row, mv_col) {
        add_ref_mv_candidate(b, idx, 4, st);
    }
    #[cfg(feature = "unstable-inter")]
    st.found_on(0);
}

/// Spec 7.10.2.5 temporal scan process.
#[cfg(feature = "unstable-inter")]
fn temporal_scan(b: &Block<'_>, st: &mut MvStack) {
    let bw4 = NUM_4X4_BLOCKS_WIDE[b.mi_size];
    let bh4 = NUM_4X4_BLOCKS_HIGH[b.mi_size];
    let step_w4 = if bw4 >= 16 { 4 } else { 2 };
    let step_h4 = if bh4 >= 16 { 4 } else { 2 };
    for delta_row in (0..bh4.min(16)).step_by(step_h4) {
        for delta_col in (0..bw4.min(16)).step_by(step_w4) {
            add_tpl_ref_mv(b, delta_row as isize, delta_col as isize, st);
        }
    }
    let high = NUM_4X4_BLOCKS_HIGH[BLOCK_8X8]..NUM_4X4_BLOCKS_HIGH[BLOCK_64X64];
    let wide = NUM_4X4_BLOCKS_WIDE[BLOCK_8X8]..NUM_4X4_BLOCKS_WIDE[BLOCK_64X64];
    if high.contains(&bh4) && wide.contains(&bw4) {
        let (bh4, bw4) = (bh4 as isize, bw4 as isize);
        for (delta_row, delta_col) in [(bh4, -2), (bh4, bw4), (bh4 - 2, bw4)] {
            // check_sb_border( ): inside the same 64x64 block.
            let row = (b.mi_row & 15) as isize + delta_row;
            let col = (b.mi_col & 15) as isize + delta_col;
            if (0..16).contains(&row) && (0..16).contains(&col) {
                add_tpl_ref_mv(b, delta_row, delta_col, st);
            }
        }
    }
}

/// Spec 7.10.2.6 temporal sample process. `is_inside` is in the coordinates of the state, the
/// index into `MotionFieldMvs` in the frame's (a tile origin is even, so the `| 1` is the same).
#[cfg(feature = "unstable-inter")]
fn add_tpl_ref_mv(b: &Block<'_>, delta_row: isize, delta_col: isize, st: &mut MvStack) {
    let mv_row = (b.mi_row as isize + delta_row) | 1;
    let mv_col = (b.mi_col as isize + delta_col) | 1;
    if b.pos(mv_row, mv_col).is_none() {
        return;
    }
    let y8 = (mv_row as usize + b.fs.mi_row0) >> 1;
    let x8 = (mv_col as usize + b.fs.mi_col0) >> 1;
    let (h8, w8) = ((b.fh.mi_rows >> 1) as usize, (b.fh.mi_cols >> 1) as usize);
    let at_block = delta_row == 0 && delta_col == 0;
    if at_block {
        st.zero_mv_context = 1;
    }
    let lists = if b.is_compound() { 2 } else { 1 };
    let mut cand = [[0i32; 2]; 2];
    for (list, c) in cand.iter_mut().enumerate().take(lists) {
        let r = usize::try_from(b.ref_frame[list]).ok();
        let Some(r) = r.and_then(|r| r.checked_sub(LAST_FRAME)) else {
            return;
        };
        let Some(&mv) = b.motion_field.get((r * h8 + y8) * w8 + x8) else {
            return;
        };
        if mv[0] == crate::mfmv::INVALID_MV {
            return;
        }
        *c = mv.map(i32::from);
        lower_mv_precision(b.fh, c);
    }
    if at_block {
        let far = (0..lists).any(|l| {
            let (c, g) = (cand[l], st.global_mvs[l]);
            (c[0] - g[0]).abs() >= 16 || (c[1] - g[1]).abs() >= 16
        });
        st.zero_mv_context = usize::from(far);
    }
    let same = |m: &[[i32; 2]; 2]| m[..lists] == cand[..lists];
    match st.mv[..st.num].iter().position(same) {
        Some(i) => st.weight[i] += 2,
        None if st.num < MAX_REF_MV_STACK_SIZE => {
            st.mv[st.num] = cand;
            st.weight[st.num] = 2;
            st.num += 1;
        }
        None => {}
    }
}

/// Spec 7.10.2.7 add reference motion vector process for the candidate at mode info index
/// `idx`.
fn add_ref_mv_candidate(b: &Block<'_>, idx: usize, weight: u32, st: &mut MvStack) {
    if b.fs.is_inters.get(idx) != Some(&true) {
        return;
    }
    #[cfg(feature = "unstable-inter")]
    if b.is_compound() {
        if b.fs.ref_frame(idx, 0) == b.ref_frame[0] && b.fs.ref_frame(idx, 1) == b.ref_frame[1] {
            compound_search_stack(b, idx, weight, st);
        }
        return;
    }
    for cand_list in 0..2 {
        if b.fs.ref_frame(idx, cand_list) == b.ref_frame[0] {
            search_stack(b, idx, cand_list, weight, st);
        }
    }
}

/// Spec 7.10.2.8 search stack process.
fn search_stack(b: &Block<'_>, idx: usize, cand_list: usize, weight: u32, st: &mut MvStack) {
    let cand_mode = usize::from(b.fs.y_modes[idx]);
    let cand_size = usize::from(b.fs.mi_sizes[idx]);
    let large = BLOCK_WIDTH[cand_size].min(BLOCK_HEIGHT[cand_size]) >= 8;
    let global = cand_mode == GLOBALMV || cand_mode == GLOBAL_GLOBALMV;
    let mut cand_mv = if global && b.gm_type(b.ref_frame[0]) > TRANSLATION && large {
        st.global_mvs[0]
    } else {
        b.fs.mv(idx, cand_list)
    };
    lower_mv_precision(b.fh, &mut cand_mv);
    #[cfg(feature = "unstable-inter")]
    {
        st.new_mv_count += u32::from(has_newmv(cand_mode));
        st.found_match = true;
    }
    match st.mv[..st.num].iter().position(|m| m[0] == cand_mv) {
        Some(i) => st.weight[i] += weight,
        None if st.num < MAX_REF_MV_STACK_SIZE => {
            st.mv[st.num][0] = cand_mv;
            st.weight[st.num] = weight;
            st.num += 1;
        }
        None => {}
    }
}

/// Spec 7.10.2.9 compound search stack process.
#[cfg(feature = "unstable-inter")]
fn compound_search_stack(b: &Block<'_>, idx: usize, weight: u32, st: &mut MvStack) {
    let cand_mode = usize::from(b.fs.y_modes[idx]);
    let mut cand = [b.fs.mv(idx, 0), b.fs.mv(idx, 1)];
    if cand_mode == GLOBAL_GLOBALMV {
        for (list, c) in cand.iter_mut().enumerate() {
            if b.gm_type(b.ref_frame[list]) > TRANSLATION {
                *c = st.global_mvs[list];
            }
        }
    }
    for c in &mut cand {
        lower_mv_precision(b.fh, c);
    }
    st.found_match = true;
    match st.mv[..st.num].iter().position(|m| *m == cand) {
        Some(i) => st.weight[i] += weight,
        None if st.num < MAX_REF_MV_STACK_SIZE => {
            st.mv[st.num] = cand;
            st.weight[st.num] = weight;
            st.num += 1;
        }
        None => {}
    }
    st.new_mv_count += u32::from(has_newmv(cand_mode));
}

/// `has_newmv( mode )` (spec 7.10.2.9).
#[cfg(feature = "unstable-inter")]
fn has_newmv(mode: usize) -> bool {
    matches!(
        mode,
        NEWMV | NEW_NEWMV | NEAR_NEWMV | NEW_NEARMV | NEAREST_NEWMV | NEW_NEARESTMV
    )
}

/// Spec 7.10.2.10 lower precision process.
fn lower_mv_precision(fh: &FrameHeader, mv: &mut [i32; 2]) {
    if fh.allow_high_precision_mv {
        return;
    }
    for c in mv.iter_mut() {
        if fh.force_integer_mv {
            let a_int = ((c.unsigned_abs() + 3) >> 3) as i32;
            *c = if *c > 0 { a_int << 3 } else { -(a_int << 3) };
        } else if *c & 1 != 0 {
            *c -= c.signum();
        }
    }
}

/// Spec 7.10.2.11 sorting process on the stack entries `start..end`.
fn sort_stack(st: &mut MvStack, start: usize, mut end: usize) {
    while end > start {
        let mut new_end = start;
        for idx in (start + 1)..end {
            if st.weight[idx - 1] < st.weight[idx] {
                st.weight.swap(idx - 1, idx);
                st.mv.swap(idx - 1, idx);
                new_end = idx;
            }
        }
        end = new_end;
    }
}

/// Spec 7.10.2.12 extra search process.
fn extra_search(b: &Block<'_>, st: &mut MvStack) {
    let w4 = NUM_4X4_BLOCKS_WIDE[b.mi_size].min(16);
    let h4 = NUM_4X4_BLOCKS_HIGH[b.mi_size].min(16);
    let w4 = w4.min(b.fs.mi_cols.saturating_sub(b.mi_col));
    let h4 = h4.min(b.fs.mi_rows.saturating_sub(b.mi_row));
    let num4x4 = w4.min(h4);
    for pass in 0..2 {
        let mut idx = 0;
        while idx < num4x4 && st.num < 2 {
            let (mv_row, mv_col) = if pass == 0 {
                (b.mi_row as isize - 1, (b.mi_col + idx) as isize)
            } else {
                ((b.mi_row + idx) as isize, b.mi_col as isize - 1)
            };
            let Some(i) = b.pos(mv_row, mv_col) else {
                break;
            };
            add_extra_mv_candidate(b, i, st);
            let size = usize::from(b.fs.mi_sizes[i]);
            idx += if pass == 0 {
                NUM_4X4_BLOCKS_WIDE[size]
            } else {
                NUM_4X4_BLOCKS_HIGH[size]
            };
        }
    }
    #[cfg(feature = "unstable-inter")]
    if b.is_compound() {
        combine_extra(st);
        return;
    }
    let global = st.global_mvs[0];
    for entry in st.mv.iter_mut().take(2).skip(st.num) {
        entry[0] = global;
    }
}

/// Spec 7.10.2.13 add extra MV candidate process for the candidate at mode info index `idx`.
fn add_extra_mv_candidate(b: &Block<'_>, idx: usize, st: &mut MvStack) {
    #[cfg(feature = "unstable-inter")]
    if b.is_compound() {
        add_extra_compound(b, idx, st);
        return;
    }
    for cand_list in 0..2 {
        let cand_ref = b.fs.ref_frame(idx, cand_list);
        if cand_ref <= INTRA_FRAME as i8 {
            continue;
        }
        let mut cand_mv = b.fs.mv(idx, cand_list);
        if b.sign_bias(cand_ref) != b.sign_bias(b.ref_frame[0]) {
            cand_mv = cand_mv.map(|v| -v);
        }
        if !st.mv[..st.num].iter().any(|m| m[0] == cand_mv) && st.num < MAX_REF_MV_STACK_SIZE {
            st.mv[st.num][0] = cand_mv;
            st.weight[st.num] = 2;
            st.num += 1;
        }
    }
}

/// The compound half of spec 7.10.2.13: `RefIdMvs` and `RefDiffMvs`.
#[cfg(feature = "unstable-inter")]
fn add_extra_compound(b: &Block<'_>, idx: usize, st: &mut MvStack) {
    for cand_list in 0..2 {
        let cand_ref = b.fs.ref_frame(idx, cand_list);
        if cand_ref <= INTRA_FRAME as i8 {
            continue;
        }
        for list in 0..2 {
            let mut cand_mv = b.fs.mv(idx, cand_list);
            let (ids, id_count) = &mut st.ref_id[list];
            let (diffs, diff_count) = &mut st.ref_diff[list];
            if cand_ref == b.ref_frame[list] && *id_count < 2 {
                ids[*id_count] = cand_mv;
                *id_count += 1;
            } else if *diff_count < 2 {
                if b.sign_bias(cand_ref) != b.sign_bias(b.ref_frame[list]) {
                    cand_mv = cand_mv.map(|v| -v);
                }
                diffs[*diff_count] = cand_mv;
                *diff_count += 1;
            }
        }
    }
}

/// The compound end of spec 7.10.2.12: `combinedMvs` onto the stack, which holds 0 or 1
/// entries.
#[cfg(feature = "unstable-inter")]
fn combine_extra(st: &mut MvStack) {
    let mut combined = [[[0i32; 2]; 2]; 2];
    for list in 0..2 {
        let (ids, n_id) = &st.ref_id[list];
        let (diffs, n_diff) = &st.ref_diff[list];
        let globals = std::iter::repeat(st.global_mvs[list]);
        let found = ids[..*n_id].iter().chain(&diffs[..*n_diff]).copied();
        for (c, mv) in combined.iter_mut().zip(found.chain(globals)) {
            c[list] = mv;
        }
    }
    if st.num == 1 {
        st.mv[1] = if combined[0] == st.mv[0] {
            combined[1]
        } else {
            combined[0]
        };
        st.weight[1] = 2;
        st.num = 2;
    } else {
        st.mv[..2].copy_from_slice(&combined);
        st.weight[..2].fill(2);
        st.num = 2;
    }
}

/// The contexts of spec 7.10.2.14 (the clamping is at the end of [`find_mv_stack`]).
#[cfg(feature = "unstable-inter")]
fn set_contexts(st: &mut MvStack, close_matches: usize, num_new: u32) {
    let cat = REF_CAT_LEVEL as u32;
    for idx in 0..st.num {
        st.drl_ctx_stack[idx] = if idx + 1 >= st.num {
            0
        } else if st.weight[idx] < cat {
            2
        } else if st.weight[idx + 1] < cat {
            1
        } else {
            0
        };
    }
    let total = st.matches();
    let new = usize::from(num_new > 0);
    (st.new_mv_context, st.ref_mv_context) = match close_matches {
        0 => (total.min(1), total),
        1 => (3 - new, 2 + total),
        _ => (5 - new, 5),
    };
}

/// `clamp_mv_row( mvec, border )` (spec 5.11.53), at the block's position in the frame.
fn clamp_mv_row(b: &Block<'_>, mvec: i32, border: i32) -> i32 {
    let bh4 = NUM_4X4_BLOCKS_HIGH[b.mi_size] as i32;
    let (mi_row, mi_rows) = (b.frame_row() as i32, b.fh.mi_rows as i32);
    let mb_to_top_edge = -((mi_row * MI_SIZE as i32) * 8);
    let mb_to_bottom_edge = ((mi_rows - bh4 - mi_row) * MI_SIZE as i32) * 8;
    clip3(mb_to_top_edge - border, mb_to_bottom_edge + border, mvec)
}

/// `clamp_mv_col( mvec, border )` (spec 5.11.54), at the block's position in the frame.
fn clamp_mv_col(b: &Block<'_>, mvec: i32, border: i32) -> i32 {
    let bw4 = NUM_4X4_BLOCKS_WIDE[b.mi_size] as i32;
    let (mi_col, mi_cols) = (b.frame_col() as i32, b.fh.mi_cols as i32);
    let mb_to_left_edge = -((mi_col * MI_SIZE as i32) * 8);
    let mb_to_right_edge = ((mi_cols - bw4 - mi_col) * MI_SIZE as i32) * 8;
    clip3(mb_to_left_edge - border, mb_to_right_edge + border, mvec)
}

/// Spec 7.10.3 has overlappable candidates process.
#[cfg(feature = "unstable-inter")]
pub(crate) fn has_overlappable_candidates(b: &Block<'_>) -> bool {
    let (r, c) = (b.mi_row as isize, b.mi_col as isize);
    let inter =
        |row: usize, col: usize| b.fs.ref_frame(row * b.fs.mi_cols + col, 0) > INTRA_FRAME as i8;
    if b.pos(r - 1, c).is_some() {
        let end = b.fs.mi_cols.min(b.mi_col + NUM_4X4_BLOCKS_WIDE[b.mi_size]);
        for x4 in (b.mi_col..end).step_by(2) {
            if inter(b.mi_row - 1, x4 | 1) {
                return true;
            }
        }
    }
    if b.pos(r, c - 1).is_some() {
        let end = b.fs.mi_rows.min(b.mi_row + NUM_4X4_BLOCKS_HIGH[b.mi_size]);
        for y4 in (b.mi_row..end).step_by(2) {
            if inter(y4 | 1, b.mi_col - 1) {
                return true;
            }
        }
    }
    false
}

/// The output of [`find_warp_samples`].
#[cfg(feature = "unstable-inter")]
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct WarpSamples {
    /// `NumSamples`.
    pub num_samples: usize,
    /// `NumSamplesScanned`.
    pub num_samples_scanned: usize,
    /// `CandList`, in 1/8 luma samples of the frame.
    pub cand_list: [[i32; 4]; LEAST_SQUARES_SAMPLES_MAX],
}

/// Spec 7.10.4 find warp samples process for a block with `Mv[ 0 ]` equal to `mv`.
#[cfg(feature = "unstable-inter")]
pub(crate) fn find_warp_samples(b: &Block<'_>, mv: [i32; 2]) -> WarpSamples {
    let mut ws = WarpSamples::default();
    let w4 = NUM_4X4_BLOCKS_WIDE[b.mi_size];
    let h4 = NUM_4X4_BLOCKS_HIGH[b.mi_size];
    let (r, c) = (b.mi_row as isize, b.mi_col as isize);
    let (mut do_top_left, mut do_top_right) = (true, true);
    if let Some(idx) = b.pos(r - 1, c) {
        let src_w = NUM_4X4_BLOCKS_WIDE[usize::from(b.fs.mi_sizes[idx])];
        if w4 <= src_w {
            let col_offset = b.mi_col & (src_w - 1);
            if col_offset > 0 {
                do_top_left = false;
            }
            if src_w - col_offset > w4 {
                do_top_right = false;
            }
            add_sample(b, mv, -1, 0, &mut ws);
        } else {
            let mut i = 0;
            while i < w4.min(b.fs.mi_cols.saturating_sub(b.mi_col)) {
                let size = b.fs.mi_sizes.get(idx + i).copied().unwrap_or_default();
                let src_w = NUM_4X4_BLOCKS_WIDE[usize::from(size)];
                add_sample(b, mv, -1, i as isize, &mut ws);
                i += w4.min(src_w);
            }
        }
    }
    if let Some(idx) = b.pos(r, c - 1) {
        let src_h = NUM_4X4_BLOCKS_HIGH[usize::from(b.fs.mi_sizes[idx])];
        if h4 <= src_h {
            if b.mi_row & (src_h - 1) > 0 {
                do_top_left = false;
            }
            add_sample(b, mv, 0, -1, &mut ws);
        } else {
            let mut i = 0;
            while i < h4.min(b.fs.mi_rows.saturating_sub(b.mi_row)) {
                let at = idx + i * b.fs.mi_cols;
                let size = b.fs.mi_sizes.get(at).copied().unwrap_or_default();
                let src_h = NUM_4X4_BLOCKS_HIGH[usize::from(size)];
                add_sample(b, mv, i as isize, -1, &mut ws);
                i += h4.min(src_h);
            }
        }
    }
    if do_top_left {
        add_sample(b, mv, -1, -1, &mut ws);
    }
    if do_top_right && w4.max(h4) <= 16 {
        add_sample(b, mv, -1, w4 as isize, &mut ws);
    }
    if ws.num_samples == 0 && ws.num_samples_scanned > 0 {
        ws.num_samples = 1;
    }
    ws
}

/// Spec 7.10.4.2 add sample process. A position not decoded yet has `RefFrames[ ][ ][ 0 ]`
/// equal to 0 (`INTRA_FRAME`), never the `RefFrame[ 0 ]` of a block that warps, so the spec's
/// "has not been written" test is the reference test.
#[cfg(feature = "unstable-inter")]
fn add_sample(
    b: &Block<'_>,
    mv: [i32; 2],
    delta_row: isize,
    delta_col: isize,
    ws: &mut WarpSamples,
) {
    if ws.num_samples_scanned >= LEAST_SQUARES_SAMPLES_MAX {
        return;
    }
    let mv_row = b.mi_row as isize + delta_row;
    let mv_col = b.mi_col as isize + delta_col;
    let Some(idx) = b.pos(mv_row, mv_col) else {
        return;
    };
    if b.fs.ref_frame(idx, 0) != b.ref_frame[0] || b.fs.ref_frame(idx, 1) != NONE {
        return;
    }
    let cand_sz = usize::from(b.fs.mi_sizes[idx]);
    let cand_w4 = NUM_4X4_BLOCKS_WIDE[cand_sz];
    let cand_h4 = NUM_4X4_BLOCKS_HIGH[cand_sz];
    let cand_row = mv_row as usize & !(cand_h4 - 1);
    let cand_col = mv_col as usize & !(cand_w4 - 1);
    // The centre of the candidate in the frame.
    let mid_y = ((cand_row + b.fs.mi_row0) * 4 + cand_h4 * 2 - 1) as i32;
    let mid_x = ((cand_col + b.fs.mi_col0) * 4 + cand_w4 * 2 - 1) as i32;
    let size = BLOCK_WIDTH[b.mi_size].max(BLOCK_HEIGHT[b.mi_size]) as i32;
    let threshold = clip3(16, 112, size);
    let cand_mv = b.fs.mv(cand_row * b.fs.mi_cols + cand_col, 0);
    let mv_diff_row = (cand_mv[0] - mv[0]).abs();
    let mv_diff_col = (cand_mv[1] - mv[1]).abs();
    let valid = mv_diff_row + mv_diff_col <= threshold;
    let cand = [
        mid_y * 8,
        mid_x * 8,
        mid_y * 8 + cand_mv[0],
        mid_x * 8 + cand_mv[1],
    ];
    ws.num_samples_scanned += 1;
    if !valid && ws.num_samples_scanned > 1 {
        return;
    }
    if let Some(slot) = ws.cand_list.get_mut(ws.num_samples) {
        *slot = cand;
    }
    if valid {
        ws.num_samples += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ledger::Ledger;
    use crate::seq::SequenceHeader;
    use std::sync::Arc;

    const B8: usize = BLOCK_8X8;
    const B16: usize = BLOCK_16X16;

    /// The header of an inter frame of `mi` x `mi` mode info units, with
    /// `allow_high_precision_mv`.
    fn header(mi: u32) -> FrameHeader {
        FrameHeader {
            frame_width: mi * 4,
            frame_height: mi * 4,
            upscaled_width: mi * 4,
            mi_rows: mi,
            mi_cols: mi,
            allow_high_precision_mv: true,
            ..FrameHeader::default()
        }
    }

    /// A new state for the frame of `h`.
    fn state(h: &FrameHeader) -> FrameState {
        let seq = SequenceHeader::parse(&crate::seq::tests::still_sequence_header(), 0).unwrap();
        let ledger = Arc::new(Ledger::default());
        ledger.reset(64 << 20, 0).unwrap();
        FrameState::new(h, &seq, &ledger).unwrap()
    }

    /// Writes a decoded block of size `mi_size` at (`row`, `col`): `IsInters`, `RefFrames`,
    /// `Mvs` and `YModes`.
    fn put(
        fs: &mut FrameState,
        (row, col): (usize, usize),
        mi_size: usize,
        inter: bool,
        refs: [i8; 2],
        mvs: [[i16; 2]; 2],
        mode: usize,
    ) {
        for r in row..row + NUM_4X4_BLOCKS_HIGH[mi_size] {
            for c in col..col + NUM_4X4_BLOCKS_WIDE[mi_size] {
                let i = r * fs.mi_cols + c;
                fs.mi_sizes[i] = mi_size as u8;
                fs.is_inters[i] = inter;
                fs.ref_frames0[i] = refs[0];
                if let Some(r1) = fs.ref_frames1.get_mut(i) {
                    *r1 = refs[1];
                }
                fs.mvs[i] = mvs;
                fs.y_modes[i] = mode as u8;
            }
        }
    }

    /// The block of size `mi_size` at (`mi_row`, `mi_col`) of `fs`, in a tile that is the whole
    /// state, predicting from `ref_frame`.
    fn block<'a>(
        fs: &'a FrameState,
        fh: &'a FrameHeader,
        (mi_row, mi_col): (usize, usize),
        mi_size: usize,
        ref_frame: [i8; 2],
    ) -> Block<'a> {
        Block {
            fs,
            fh,
            rows: 0..fs.mi_rows,
            cols: 0..fs.mi_cols,
            mi_row,
            mi_col,
            mi_size,
            ref_frame,
            #[cfg(feature = "unstable-inter")]
            motion_field: &[],
        }
    }

    /// One reference, worked through 7.10.2.2 to 7.10.2.14: the above and the left block share
    /// a vector (weight 8 in each nearest scan, plus 640, plus 8 in each outer scan), the
    /// top-left block adds weight 4. Both sides matched and the above block is `NEWMV`.
    #[test]
    fn spatial_candidates_of_one_reference() {
        let h = header(32);
        let mut fs = state(&h);
        let last = [LAST_FRAME as i8, NONE];
        let (a, b) = ([[8, 16], [0; 2]], [[0, -24], [0; 2]]);
        put(&mut fs, (4, 8), B16, true, last, a, NEWMV);
        put(&mut fs, (8, 4), B16, true, last, a, NEARESTMV);
        put(&mut fs, (6, 6), B8, true, last, b, NEARMV);
        let st = find_mv_stack(&block(&fs, &h, (8, 8), B16, last));
        assert_eq!(st.num, 2);
        assert_eq!((st.mv[0][0], st.weight[0]), ([8, 16], 672));
        assert_eq!((st.mv[1][0], st.weight[1]), ([0, -24], 4));
        #[cfg(feature = "unstable-inter")]
        {
            assert_eq!((st.new_mv_context, st.ref_mv_context), (4, 5));
            assert_eq!(st.zero_mv_context, 0);
            assert_eq!(st.drl_ctx_stack[..2], [1, 0]);
        }
    }

    /// The extra search (7.10.2.12, 7.10.2.13) of a block without spatial matches: the above
    /// block's vector to `ALTREF_FRAME`, negated for the other sign bias and not lowered, then
    /// the global vector of a translation (`[ 5, -4 ]`, lowered to `[ 4, -4 ]`) in slot 1.
    #[test]
    fn extra_search_negates_and_adds_the_global_vector() {
        let mut h = header(32);
        h.allow_high_precision_mv = false;
        h.ref_frame_sign_bias[ALTREF_FRAME] = true;
        h.gm_type[LAST_FRAME] = TRANSLATION;
        h.gm_params[LAST_FRAME] = [5 << 13, -(3 << 13) - 1, 1 << 16, 0, 0, 1 << 16];
        let mut fs = state(&h);
        let alt = [ALTREF_FRAME as i8, NONE];
        let intra = [INTRA_FRAME as i8, NONE];
        let (a, z) = ([[5, -7], [0; 2]], [[0; 2]; 2]);
        put(&mut fs, (6, 8), B8, true, alt, a, NEWMV);
        put(&mut fs, (8, 6), B8, false, intra, z, DC_PRED);
        let last = [LAST_FRAME as i8, NONE];
        let st = find_mv_stack(&block(&fs, &h, (8, 8), B8, last));
        assert_eq!(st.num, 1);
        assert_eq!((st.mv[0][0], st.weight[0]), ([-5, 7], 2));
        assert_eq!((st.mv[1][0], st.global_mvs[0]), ([4, -4], [4, -4]));
        #[cfg(feature = "unstable-inter")]
        {
            assert_eq!((st.new_mv_context, st.ref_mv_context), (0, 0));
            assert_eq!(st.drl_ctx_stack[0], 0);
        }
    }

    /// Intra block copy (`RefFrame` `INTRA_FRAME`, `NONE`, in an intra frame without
    /// `RefFrames[ ][ ][ 1 ]`): `force_integer_mv` rounds `[ -12, 20 ]` to `[ -8, 16 ]`, and the
    /// extra search finds nothing but leaves `[ 0, 0 ]` in slot 1.
    #[test]
    fn intra_block_copy_rounds_to_whole_samples() {
        let h = FrameHeader {
            frame_is_intra: true,
            allow_intrabc: true,
            force_integer_mv: true,
            allow_high_precision_mv: false,
            ..header(32)
        };
        let mut fs = state(&h);
        assert!(fs.ref_frames1.is_empty());
        let ibc = [INTRA_FRAME as i8, NONE];
        let (a, z) = ([[-12, 20], [0; 2]], [[0; 2]; 2]);
        put(&mut fs, (6, 8), B8, true, ibc, a, DC_PRED);
        put(&mut fs, (8, 6), B8, false, ibc, z, DC_PRED);
        let st = find_mv_stack(&block(&fs, &h, (8, 8), B8, ibc));
        assert_eq!(st.num, 1);
        assert_eq!((st.mv[0][0], st.weight[0]), ([-8, 16], 644));
        assert_eq!(st.mv[1][0], [0, 0]);
    }

    #[test]
    fn narrow_mv_keeps_the_range_of_is_mv_valid() {
        assert_eq!(narrow_mv([16383, -16383]), Ok([16383, -16383]));
        let bad = Err(Error::Invalid("motion vector out of range"));
        assert_eq!(narrow_mv([1 << 14, 0]), bad);
        assert_eq!(narrow_mv([0, -(1 << 14)]), bad);
    }

    /// Compound candidates (7.10.2.9) and the compound extra search: the above block matches
    /// both references, the left one only `LAST_FRAME`, so it gives `RefIdMvs[ 0 ]` and, negated
    /// for `BWDREF_FRAME`, `RefDiffMvs[ 1 ]`. `combinedMvs[ 0 ]` is the stack's first entry, so
    /// `combinedMvs[ 1 ]` is added.
    #[cfg(feature = "unstable-inter")]
    #[test]
    fn compound_candidates_and_combined_extra_vectors() {
        let mut h = header(32);
        h.ref_frame_sign_bias[BWDREF_FRAME] = true;
        let mut fs = state(&h);
        let comp = [LAST_FRAME as i8, BWDREF_FRAME as i8];
        let last = [LAST_FRAME as i8, NONE];
        let (c, l) = ([[2, 4], [6, 8]], [[10, 12], [0; 2]]);
        put(&mut fs, (4, 8), B16, true, comp, c, NEAREST_NEARESTMV);
        put(&mut fs, (8, 4), B16, true, last, l, NEWMV);
        let st = find_mv_stack(&block(&fs, &h, (8, 8), B16, comp));
        assert_eq!(st.num, 2);
        assert_eq!((st.mv[0], st.weight[0]), ([[2, 4], [6, 8]], 656));
        assert_eq!((st.mv[1], st.weight[1]), ([[10, 12], [-2, -4]], 2));
        assert_eq!((st.new_mv_context, st.ref_mv_context), (3, 3));
        assert_eq!(st.drl_ctx_stack[..2], [1, 0]);
    }

    /// The temporal scan (7.10.2.5, 7.10.2.6) of a 16x16 block at (8, 8): samples at 8x8
    /// (4, 4), (4, 5), (5, 4), (5, 5), then (6, 3), (6, 6), (5, 6); holes are skipped, odd
    /// components lowered, and the sample at the block sets `ZeroMvContext`.
    #[cfg(feature = "unstable-inter")]
    #[test]
    fn temporal_candidates_from_the_motion_field() {
        let mut h = header(32);
        h.allow_high_precision_mv = false;
        h.use_ref_frame_mvs = true;
        let fs = state(&h);
        // The field of LAST_FRAME comes first, 16 x 16 entries.
        let mut mf = vec![[crate::mfmv::INVALID_MV; 2]; REFS_PER_FRAME * 16 * 16];
        mf[4 * 16 + 4] = [18, -3];
        mf[4 * 16 + 5] = [18, -3];
        mf[6 * 16 + 3] = [-40, 1];
        let last = [LAST_FRAME as i8, NONE];
        let b = Block {
            motion_field: &mf,
            ..block(&fs, &h, (8, 8), B16, last)
        };
        let st = find_mv_stack(&b);
        assert_eq!(st.num, 2);
        assert_eq!((st.mv[0][0], st.weight[0]), ([18, -2], 4));
        assert_eq!((st.mv[1][0], st.weight[1]), ([-40, 0], 2));
        assert_eq!(st.zero_mv_context, 1);
        assert_eq!(st.drl_ctx_stack[..2], [2, 0]);
    }

    /// 7.10.3 looks at the odd column of each 8x8 above and the odd row of each 8x8 on the left.
    #[cfg(feature = "unstable-inter")]
    #[test]
    fn overlappable_candidates_are_checked_at_odd_positions() {
        let h = header(32);
        let last = [LAST_FRAME as i8, NONE];
        let z = [[0; 2]; 2];
        let mut fs = state(&h);
        put(&mut fs, (7, 8), BLOCK_4X4, true, last, z, NEWMV);
        let b = block(&fs, &h, (8, 8), B8, last);
        assert!(!has_overlappable_candidates(&b));
        put(&mut fs, (7, 9), BLOCK_4X4, true, last, z, NEWMV);
        let b = block(&fs, &h, (8, 8), B8, last);
        assert!(has_overlappable_candidates(&b));
        let mut fs = state(&h);
        put(&mut fs, (8, 7), BLOCK_4X4, true, last, z, NEWMV);
        let b = block(&fs, &h, (8, 8), B8, last);
        assert!(!has_overlappable_candidates(&b));
        put(&mut fs, (9, 7), BLOCK_4X4, true, last, z, NEWMV);
        let b = block(&fs, &h, (8, 8), B8, last);
        assert!(has_overlappable_candidates(&b));
    }

    /// 7.10.4: a sample too far from the block's vector is kept only as the first one scanned.
    /// The centre of the 16x16 block at (8, 4) is luma (39, 23), of the one at (4, 8) (23, 39).
    #[cfg(feature = "unstable-inter")]
    #[test]
    fn warp_samples_keep_a_far_one_only_first() {
        let h = header(32);
        let mut fs = state(&h);
        let last = [LAST_FRAME as i8, NONE];
        let (up, left) = ([[8, 8], [0; 2]], [[100, 0], [0; 2]]);
        put(&mut fs, (8, 4), B16, true, last, left, NEWMV);
        let ws = find_warp_samples(&block(&fs, &h, (8, 8), B16, last), [0, 0]);
        assert_eq!((ws.num_samples, ws.num_samples_scanned), (1, 1));
        assert_eq!(ws.cand_list[0], [312, 184, 412, 184]);
        put(&mut fs, (4, 8), B16, true, last, up, NEWMV);
        let ws = find_warp_samples(&block(&fs, &h, (8, 8), B16, last), [0, 0]);
        assert_eq!((ws.num_samples, ws.num_samples_scanned), (1, 2));
        assert_eq!(ws.cand_list[0], [184, 312, 192, 320]);
    }

    /// The same block in the frame's state and in the state of a tile at (32, 32): the clamps,
    /// the global vector of a rotation and zoom, the index into `MotionFieldMvs` and the warp
    /// samples take frame positions, so both agree with the values worked in the frame.
    #[cfg(feature = "unstable-inter")]
    #[test]
    fn tile_origin_gives_the_frame_results() {
        let mut h = header(64);
        h.allow_high_precision_mv = false;
        h.use_ref_frame_mvs = true;
        h.gm_type[LAST_FRAME] = ROTZOOM;
        h.gm_params[LAST_FRAME] = [1000, -2000, 65536 + 300, -200, 200, 65536 + 300];
        // MotionFieldMvs[ ref ][ y8 ][ x8 ] is [ 8 * y8, 8 * x8 ].
        let mf: Vec<[i16; 2]> = (0..REFS_PER_FRAME * 32 * 32)
            .map(|i| [(i / 32 % 32 * 8) as i16, (i % 32 * 8) as i16])
            .collect();
        let last = [LAST_FRAME as i8, NONE];
        let (up, left) = ([[-16000, 16000], [0; 2]], [[0; 2]; 2]);
        let mut frame = state(&h);
        put(&mut frame, (36, 40), B16, true, last, up, NEWMV);
        put(&mut frame, (40, 36), B16, true, last, left, GLOBALMV);
        h.tile_info.mi_row_starts = crate::header::Starts::of(&[0, 32, 64]);
        h.tile_info.mi_col_starts = crate::header::Starts::of(&[0, 32, 64]);
        let seq = SequenceHeader::parse(&crate::seq::tests::still_sequence_header(), 0).unwrap();
        let ledger = Arc::new(Ledger::default());
        ledger.reset(64 << 20, 0).unwrap();
        let mut tile = FrameState::new_tile(&h, &seq, &ledger, 1, 1).unwrap();
        assert_eq!((tile.mi_row0, tile.mi_col0, tile.mi_rows), (32, 32, 32));
        put(&mut tile, (4, 8), B16, true, last, up, NEWMV);
        put(&mut tile, (8, 4), B16, true, last, left, GLOBALMV);
        let in_frame = Block {
            rows: 32..64,
            cols: 32..64,
            motion_field: &mf,
            ..block(&frame, &h, (40, 40), B16, last)
        };
        let in_tile = Block {
            motion_field: &mf,
            ..block(&tile, &h, (8, 8), B16, last)
        };
        let st = find_mv_stack(&in_frame);
        assert_eq!(st, find_mv_stack(&in_tile));
        // Luma (167, 167): yc = 81500 and xc = 17700, rounded to 1/4 samples.
        assert_eq!(st.global_mvs[0], [10, 2]);
        assert_eq!(st.num, 8);
        // Clamped to [ -1280 - 256, 640 + 256 ].
        assert_eq!((st.mv[0][0], st.weight[0]), ([-1536, 896], 656));
        assert_eq!((st.mv[1][0], st.weight[1]), ([10, 2], 656));
        assert_eq!(st.mv[2][0], [160, 160]);
        assert_eq!(st.mv[7][0], [176, 176]);
        let ws = find_warp_samples(&in_frame, [0, 0]);
        assert_eq!(ws, find_warp_samples(&in_tile, [0, 0]));
        assert_eq!((ws.num_samples, ws.num_samples_scanned), (1, 2));
        assert_eq!(ws.cand_list[0], [1336, 1208, 1336, 1208]);
    }
}
