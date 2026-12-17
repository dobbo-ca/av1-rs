//! The frame header OBU (spec 5.9) for every frame type, the reference slot state it reads and
//! updates (7.20, 7.21), and the tile group header (5.11.1).
//!
//! The header of an `INTER_FRAME` or `SWITCH_FRAME` is parsed in full, with the checks on its
//! references (6.8.2, 6.8.6); the decoder refuses the frame of a profile 1 or 2 sequence after
//! the parse (`Error::InterFrame`), while [`probe`](crate::probe) and
//! [`HeaderReader`](crate::HeaderReader) go on.
#![allow(dead_code)]

use crate::bits::BitReader;
use crate::consts::*;
use crate::error::Error;
use crate::seq::SequenceHeader;

/// The film grain syntax elements of spec 5.9.30, stored as read (the `_plus_128` and `_minus_8`
/// forms are kept as coded).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FilmGrainParams {
    pub apply_grain: bool,
    pub grain_seed: u16,
    pub update_grain: bool,
    pub film_grain_params_ref_idx: u8,
    pub num_y_points: u8,
    pub point_y_value: [u8; 16],
    pub point_y_scaling: [u8; 16],
    pub chroma_scaling_from_luma: bool,
    pub num_cb_points: u8,
    pub point_cb_value: [u8; 16],
    pub point_cb_scaling: [u8; 16],
    pub num_cr_points: u8,
    pub point_cr_value: [u8; 16],
    pub point_cr_scaling: [u8; 16],
    pub grain_scaling_minus_8: u8,
    pub ar_coeff_lag: u8,
    pub ar_coeffs_y_plus_128: [u8; 24],
    pub ar_coeffs_cb_plus_128: [u8; 25],
    pub ar_coeffs_cr_plus_128: [u8; 25],
    pub ar_coeff_shift_minus_6: u8,
    pub grain_scale_shift: u8,
    pub cb_mult: u8,
    pub cb_luma_mult: u8,
    pub cb_offset: u16,
    pub cr_mult: u8,
    pub cr_luma_mult: u8,
    pub cr_offset: u16,
    pub overlap_flag: bool,
    pub clip_to_restricted_range: bool,
}

/// `Remap_Lr_Type`: the `lr_type` syntax element to `FrameRestorationType`.
pub(crate) const REMAP_LR_TYPE: [u8; 4] = [
    RESTORE_NONE,
    RESTORE_SWITCHABLE,
    RESTORE_WIENER,
    RESTORE_SGRPROJ,
];

/// `Segmentation_Feature_Bits`.
pub(crate) const SEGMENTATION_FEATURE_BITS: [u32; SEG_LVL_MAX] = [8, 6, 6, 6, 6, 3, 0, 0];
/// `Segmentation_Feature_Signed`.
pub(crate) const SEGMENTATION_FEATURE_SIGNED: [bool; SEG_LVL_MAX] =
    [true, true, true, true, true, false, false, false];
/// `Segmentation_Feature_Max`.
pub(crate) const SEGMENTATION_FEATURE_MAX: [i32; SEG_LVL_MAX] = [
    255,
    MAX_LOOP_FILTER as i32,
    MAX_LOOP_FILTER as i32,
    MAX_LOOP_FILTER as i32,
    MAX_LOOP_FILTER as i32,
    7,
    0,
    0,
];

/// The default `loop_filter_ref_deltas` of `setup_past_independence()`, indexed by reference
/// frame (`INTRA_FRAME` first).
const DEFAULT_LOOP_FILTER_REF_DELTAS: [i8; TOTAL_REFS_PER_FRAME] = [1, 0, 0, 0, -1, 0, -1, -1];

/// `Ref_Frame_List` of the set frame refs process (spec 7.8).
const REF_FRAME_LIST: [usize; REFS_PER_FRAME - 2] = [
    LAST2_FRAME,
    LAST3_FRAME,
    BWDREF_FRAME,
    ALTREF2_FRAME,
    ALTREF_FRAME,
];

/// The warp model without motion: `gm_params` of a reference whose `GmType` is `IDENTITY`, and
/// `PrevGmParams` of every reference after `setup_past_independence()`.
const GM_IDENTITY: [i32; 6] = {
    let one = 1 << WARPEDMODEL_PREC_BITS;
    [0, 0, one, 0, 0, one]
};

/// `MiColStarts` or `MiRowStarts`: at most 65 entries (64 tiles and the end), kept inline so a
/// frame header allocates nothing. Reads as a slice of the entries pushed so far.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Starts {
    v: [u32; MAX_TILE_COLS + 1],
    n: usize,
}

impl Default for Starts {
    fn default() -> Starts {
        Starts {
            v: [0; MAX_TILE_COLS + 1],
            n: 0,
        }
    }
}

impl Starts {
    /// The entries of `v` (test headers).
    #[cfg(test)]
    pub(crate) fn of(v: &[u32]) -> Starts {
        let mut s = Starts::default();
        for &x in v {
            s.push(x).unwrap();
        }
        s
    }

    /// Appends `x`; `Invalid` past 65 entries (more than 64 tiles).
    fn push(&mut self, x: u32) -> Result<(), Error> {
        let slot = self
            .v
            .get_mut(self.n)
            .ok_or(Error::Invalid("too many tiles"))?;
        *slot = x;
        self.n += 1;
        Ok(())
    }
}

impl std::ops::Deref for Starts {
    type Target = [u32];
    fn deref(&self) -> &[u32] {
        &self.v[..self.n]
    }
}

/// Everything `tile_info()` computes (spec 5.9.15).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct TileInfo {
    pub tile_cols: usize,
    pub tile_rows: usize,
    pub tile_cols_log2: u32,
    pub tile_rows_log2: u32,
    /// `TileCols + 1` entries; the last is `MiCols`.
    pub mi_col_starts: Starts,
    /// `TileRows + 1` entries; the last is `MiRows`.
    pub mi_row_starts: Starts,
    pub context_update_tile_id: usize,
    pub tile_size_bytes: u32,
}

/// A parsed `frame_header_obu()`. Names are the spec's in snake case. For a `show_existing_frame`
/// only the first group of fields (up to `film_grain`, as loaded) is meaningful; the rest is
/// zero.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct FrameHeader {
    pub temporal_id: u8,
    pub spatial_id: u8,
    pub show_existing_frame: bool,
    pub frame_to_show_map_idx: usize,
    pub frame_type: u8,
    pub frame_is_intra: bool,
    pub show_frame: bool,
    pub showable_frame: bool,
    pub error_resilient_mode: bool,
    pub disable_cdf_update: bool,
    pub allow_screen_content_tools: bool,
    pub force_integer_mv: bool,
    pub current_frame_id: u32,
    pub frame_size_override_flag: bool,
    pub order_hint: u32,
    pub primary_ref_frame: usize,
    pub refresh_frame_flags: u8,
    /// `FrameWidth`: the coded width, after superres downscaling.
    pub frame_width: u32,
    pub frame_height: u32,
    pub upscaled_width: u32,
    pub render_width: u32,
    pub render_height: u32,
    pub use_superres: bool,
    pub superres_denom: u32,
    pub mi_cols: u32,
    pub mi_rows: u32,
    pub allow_intrabc: bool,
    pub disable_frame_end_update_cdf: bool,
    pub film_grain: FilmGrainParams,

    pub tile_info: TileInfo,

    pub base_q_idx: u8,
    pub delta_q_y_dc: i8,
    pub delta_q_u_dc: i8,
    pub delta_q_u_ac: i8,
    pub delta_q_v_dc: i8,
    pub delta_q_v_ac: i8,
    pub using_qmatrix: bool,
    pub qm_y: u8,
    pub qm_u: u8,
    pub qm_v: u8,

    pub segmentation_enabled: bool,
    pub segmentation_update_map: bool,
    pub segmentation_temporal_update: bool,
    pub segmentation_update_data: bool,
    pub feature_enabled: [[bool; SEG_LVL_MAX]; MAX_SEGMENTS],
    pub feature_data: [[i16; SEG_LVL_MAX]; MAX_SEGMENTS],
    pub seg_id_pre_skip: bool,
    pub last_active_seg_id: u8,

    pub delta_q_present: bool,
    pub delta_q_res: u8,
    pub delta_lf_present: bool,
    pub delta_lf_res: u8,
    pub delta_lf_multi: bool,

    pub coded_lossless: bool,
    pub lossless_array: [bool; MAX_SEGMENTS],
    /// `SegQMLevel[plane][segment_id]`, only set when `using_qmatrix`.
    pub seg_qm_level: [[u8; MAX_SEGMENTS]; 3],
    pub all_lossless: bool,

    pub loop_filter_level: [u8; 4],
    pub loop_filter_sharpness: u8,
    pub loop_filter_delta_enabled: bool,
    pub loop_filter_delta_update: bool,
    pub loop_filter_ref_deltas: [i8; TOTAL_REFS_PER_FRAME],
    pub loop_filter_mode_deltas: [i8; 2],

    /// `CdefDamping`.
    pub cdef_damping: u8,
    pub cdef_bits: u8,
    pub cdef_y_pri_strength: [u8; 8],
    pub cdef_y_sec_strength: [u8; 8],
    pub cdef_uv_pri_strength: [u8; 8],
    pub cdef_uv_sec_strength: [u8; 8],

    pub frame_restoration_type: [u8; 3],
    pub loop_restoration_size: [u16; 3],
    pub uses_lr: bool,

    /// `TxMode`.
    pub tx_mode: u8,
    pub reduced_tx_set: bool,

    /// `ref_frame_idx[ i ]`: the slot of reference `LAST_FRAME + i` (all 0 in an intra frame).
    pub ref_frame_idx: [usize; REFS_PER_FRAME],
    pub allow_high_precision_mv: bool,
    /// `EIGHTTAP` to `BILINEAR`, or `SWITCHABLE`.
    pub interpolation_filter: u8,
    pub is_motion_mode_switchable: bool,
    pub use_ref_frame_mvs: bool,
    /// `OrderHints[ refFrame ]`, from `LAST_FRAME` on (all 0 in an intra frame).
    pub order_hints: [u32; TOTAL_REFS_PER_FRAME],
    /// `RefFrameSignBias[ refFrame ]`, from `LAST_FRAME` on.
    pub ref_frame_sign_bias: [bool; TOTAL_REFS_PER_FRAME],
    pub reference_select: bool,
    pub skip_mode_present: bool,
    /// `SkipModeFrame`, only set when `skip_mode_present` was read.
    pub skip_mode_frame: [usize; 2],
    pub allow_warped_motion: bool,
    /// `GmType[ refFrame ]`: `IDENTITY` to `AFFINE`.
    pub gm_type: [usize; TOTAL_REFS_PER_FRAME],
    /// `gm_params[ refFrame ]`, from `LAST_FRAME` on.
    pub gm_params: [[i32; 6]; TOTAL_REFS_PER_FRAME],
    /// `is_scaled( refFrame )` (read motion mode syntax), from `LAST_FRAME` on.
    pub ref_scaled: [bool; TOTAL_REFS_PER_FRAME],
}

/// What the decoder remembers about one reference slot: the header half of the `Ref*` and
/// `Saved*` arrays of spec 7.20. (The pixels are kept by the decoder.)
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct RefInfo {
    pub ref_valid: bool,
    pub ref_frame_id: u32,
    pub ref_upscaled_width: u32,
    pub ref_frame_width: u32,
    pub ref_frame_height: u32,
    pub ref_render_width: u32,
    pub ref_render_height: u32,
    pub ref_mi_cols: u32,
    pub ref_mi_rows: u32,
    pub ref_frame_type: u8,
    pub ref_showable_frame: bool,
    pub ref_subsampling_x: u8,
    pub ref_subsampling_y: u8,
    pub ref_bit_depth: u8,
    pub ref_order_hint: u32,
    pub saved_order_hints: [u32; TOTAL_REFS_PER_FRAME],
    pub saved_gm_params: [[i32; 6]; TOTAL_REFS_PER_FRAME],
    pub saved_film_grain: FilmGrainParams,
    pub saved_loop_filter_ref_deltas: [i8; TOTAL_REFS_PER_FRAME],
    pub saved_loop_filter_mode_deltas: [i8; 2],
    pub saved_feature_enabled: [[bool; SEG_LVL_MAX]; MAX_SEGMENTS],
    pub saved_feature_data: [[i16; SEG_LVL_MAX]; MAX_SEGMENTS],
}

/// The eight reference slots.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct RefState {
    pub slots: [RefInfo; NUM_REF_FRAMES],
}

impl RefState {
    /// The header half of the reference frame update process (spec 7.20) for a decoded frame:
    /// every slot whose bit is set in `refresh_frame_flags` takes this frame's state.
    pub(crate) fn update(&mut self, h: &FrameHeader, seq: &SequenceHeader) {
        for (i, slot) in self.slots.iter_mut().enumerate() {
            if (h.refresh_frame_flags >> i) & 1 == 0 {
                continue;
            }
            *slot = RefInfo {
                ref_valid: true,
                ref_frame_id: h.current_frame_id,
                ref_upscaled_width: h.upscaled_width,
                ref_frame_width: h.frame_width,
                ref_frame_height: h.frame_height,
                ref_render_width: h.render_width,
                ref_render_height: h.render_height,
                ref_mi_cols: h.mi_cols,
                ref_mi_rows: h.mi_rows,
                ref_frame_type: h.frame_type,
                ref_showable_frame: h.showable_frame,
                ref_subsampling_x: seq.subsampling_x,
                ref_subsampling_y: seq.subsampling_y,
                ref_bit_depth: seq.bit_depth,
                ref_order_hint: h.order_hint,
                saved_order_hints: h.order_hints,
                saved_gm_params: h.gm_params,
                saved_film_grain: if seq.film_grain_params_present {
                    h.film_grain
                } else {
                    FilmGrainParams::default()
                },
                saved_loop_filter_ref_deltas: h.loop_filter_ref_deltas,
                saved_loop_filter_mode_deltas: h.loop_filter_mode_deltas,
                saved_feature_enabled: h.feature_enabled,
                saved_feature_data: h.feature_data,
            };
        }
    }

    /// The effect of a shown key frame through `show_existing_frame` (the reference frame
    /// loading process of 7.21 followed by the update process with `refresh_frame_flags` equal to
    /// all frames): every slot becomes a copy of slot `idx`, not showable again (spec 6.8.2: a key
    /// frame is shown through `show_existing_frame` at most once). `idx` is below `NUM_REF_FRAMES`.
    pub(crate) fn refresh_all_from(&mut self, idx: usize) {
        let mut src = self.slots[idx].clone();
        src.ref_showable_frame = false;
        for slot in self.slots.iter_mut() {
            *slot = src.clone();
        }
    }
}

/// `tile_log2( blkSize, target )` of spec 5.9.16.
pub(crate) fn tile_log2(blk_size: usize, target: usize) -> u32 {
    let mut k = 0;
    while (blk_size << k) < target {
        k += 1;
    }
    k
}

/// Reads one `read_delta_q()` (spec 5.9.13).
fn read_delta_q(r: &mut BitReader<'_>) -> Result<i8, Error> {
    if r.flag()? { Ok(r.su(7)? as i8) } else { Ok(0) }
}

/// `get_relative_dist( a, b )` (spec 5.9.3): the signed distance between two order hints, which
/// wrap at `OrderHintBits` (at most 8).
pub(crate) fn get_relative_dist(seq: &SequenceHeader, a: u32, b: u32) -> i32 {
    if !seq.enable_order_hint {
        return 0;
    }
    let diff = a as i32 - b as i32;
    let m = (1i32 << seq.order_hint_bits) >> 1;
    (diff & (m - 1)) - (diff & m)
}

/// `skipModeAllowed` and `SkipModeFrame` of spec 5.9.22 `skip_mode_params( )` for the
/// `OrderHint` `order_hint` and the `OrderHints` `order_hints` (`LAST_FRAME` to `ALTREF_FRAME`
/// read): the two references, lower first, or `None` where skip mode is not allowed (always
/// without `enable_order_hint`, where every distance is 0). The frame header parse and the
/// encoder's header writer both take it from here.
pub(crate) fn skip_mode_frames(
    seq: &SequenceHeader,
    order_hint: u32,
    order_hints: &[u32; TOTAL_REFS_PER_FRAME],
) -> Option<[usize; 2]> {
    let dist = |a: u32, b: u32| get_relative_dist(seq, a, b);
    let refs = || order_hints.iter().copied().enumerate().skip(LAST_FRAME);
    // (reference frame, its hint)
    let mut forward: Option<(usize, u32)> = None;
    let mut backward: Option<(usize, u32)> = None;
    for (ref_frame, ref_hint) in refs() {
        if dist(ref_hint, order_hint) < 0 {
            if forward.is_none_or(|(_, hint)| dist(ref_hint, hint) > 0) {
                forward = Some((ref_frame, ref_hint));
            }
        } else if dist(ref_hint, order_hint) > 0
            && backward.is_none_or(|(_, hint)| dist(ref_hint, hint) < 0)
        {
            backward = Some((ref_frame, ref_hint));
        }
    }
    let (forward_frame, forward_hint) = forward?;
    let mut second = backward;
    if backward.is_none() {
        for (ref_frame, ref_hint) in refs() {
            if dist(ref_hint, forward_hint) < 0
                && second.is_none_or(|(_, hint)| dist(ref_hint, hint) > 0)
            {
                second = Some((ref_frame, ref_hint));
            }
        }
    }
    // `skipModeAllowed` is 1 when there are two.
    let (second_frame, _) = second?;
    Some([
        forward_frame.min(second_frame),
        forward_frame.max(second_frame),
    ])
}

/// `decode_subexp( numSyms )` (spec 5.9.28), `num_syms` above 0: a value below it.
fn decode_subexp(r: &mut BitReader<'_>, num_syms: u32) -> Result<u32, Error> {
    let mut mk = 0;
    let mut b2 = 3;
    loop {
        let a = 1u32 << b2;
        if num_syms <= mk + 3 * a {
            return Ok(r.ns(num_syms - mk)? + mk); // subexp_final_bits
        }
        let subexp_more_bits = r.flag()?;
        if !subexp_more_bits {
            return Ok(r.f(b2)? + mk); // subexp_bits
        }
        // b2 is k = 3 for i = 0 and 1, then k + i - 1.
        if mk > 0 {
            b2 += 1;
        }
        mk += a;
    }
}

/// `inverse_recenter( r, v )` (spec 5.9.29).
fn inverse_recenter(r: i32, v: i32) -> i32 {
    if v > 2 * r {
        v
    } else if v & 1 != 0 {
        r - ((v + 1) >> 1)
    } else {
        r + (v >> 1)
    }
}

/// `decode_signed_subexp_with_ref( low, high, r )` (spec 5.9.26) with
/// `decode_unsigned_subexp_with_ref()` (5.9.27): a value in `low..high`, coded relative to
/// `reference`.
fn decode_signed_subexp_with_ref(
    r: &mut BitReader<'_>,
    low: i32,
    high: i32,
    reference: i32,
) -> Result<i32, Error> {
    let (mx, reference) = (high - low, reference - low);
    let v = decode_subexp(r, mx as u32)? as i32;
    let x = if reference << 1 <= mx {
        inverse_recenter(reference, v)
    } else {
        mx - 1 - inverse_recenter(mx - 1 - reference, v)
    };
    Ok(x + low)
}

/// `read_global_param( type, ref, idx )` (spec 5.9.25): the new `gm_params[ ref ][ idx ]`, coded
/// relative to `prev`, the `PrevGmParams[ ref ]` of the reference.
fn read_global_param(
    r: &mut BitReader<'_>,
    gm_type: usize,
    allow_high_precision_mv: bool,
    prev: &[i32; 6],
    idx: usize,
) -> Result<i32, Error> {
    let (abs_bits, prec_bits) = if idx >= 2 {
        (GM_ABS_ALPHA_BITS, GM_ALPHA_PREC_BITS)
    } else if gm_type == TRANSLATION {
        let low = usize::from(!allow_high_precision_mv);
        (GM_ABS_TRANS_ONLY_BITS - low, GM_TRANS_ONLY_PREC_BITS - low)
    } else {
        (GM_ABS_TRANS_BITS, GM_TRANS_PREC_BITS)
    };
    let prec_diff = WARPEDMODEL_PREC_BITS - prec_bits;
    let round = GM_IDENTITY[idx];
    let sub = round >> prec_diff;
    let mx = 1i32 << abs_bits;
    let reference = (prev[idx] >> prec_diff) - sub;
    let x = decode_signed_subexp_with_ref(r, -mx, mx + 1, reference)?;
    Ok((x << prec_diff) + round)
}

impl FrameHeader {
    /// Parses `uncompressed_header()` (spec 5.9.2) from `r`, which stands at the first bit of the
    /// frame header. `seq` is the active sequence header, `refs` the reference slot state, which
    /// this changes where the spec does (`RefValid` and `RefOrderHint` on a shown key frame,
    /// `RefValid` from the frame ids and from `ref_order_hint`).
    /// `temporal_id` and `spatial_id` come from the OBU extension header.
    ///
    /// The reader is left right after the last header bit; the caller does `byte_alignment()`
    /// for an `OBU_FRAME`.
    ///
    /// # Errors
    /// `Truncated` if the data ends early, `Invalid` for values the spec forbids: a frame larger
    /// than the sequence maximum, an intra only frame refreshing all slots, too many tiles, a
    /// `show_existing_frame` of an empty or not showable slot or with another frame id, an inter
    /// frame whose references are not valid (6.8.2) or outside the scale limits (6.8.6).
    pub(crate) fn parse(
        r: &mut BitReader<'_>,
        seq: &SequenceHeader,
        refs: &mut RefState,
        temporal_id: u8,
        spatial_id: u8,
    ) -> Result<FrameHeader, Error> {
        let mut h = FrameHeader {
            temporal_id,
            spatial_id,
            primary_ref_frame: PRIMARY_REF_NONE,
            // The `setup_past_independence()` defaults.
            loop_filter_delta_enabled: true,
            loop_filter_ref_deltas: DEFAULT_LOOP_FILTER_REF_DELTAS,
            ..FrameHeader::default()
        };
        let id_len = if seq.frame_id_numbers_present_flag {
            u32::from(seq.additional_frame_id_length_minus_1)
                + u32::from(seq.delta_frame_id_length_minus_2)
                + 3
        } else {
            0
        };
        let all_frames = ((1u32 << NUM_REF_FRAMES) - 1) as u8;
        if seq.reduced_still_picture_header {
            h.frame_type = KEY_FRAME;
            h.frame_is_intra = true;
            h.show_frame = true;
            h.error_resilient_mode = true;
        } else {
            h.show_existing_frame = r.flag()?;
            if h.show_existing_frame {
                h.frame_to_show_map_idx = r.f(3)? as usize;
                if seq.decoder_model_info_present_flag && !seq.equal_picture_interval {
                    r.f(u32::from(seq.frame_presentation_time_length_minus_1) + 1)?;
                }
                let display_frame_id = r.f(id_len)?; // no bits without frame ids
                let slot = &refs.slots[h.frame_to_show_map_idx];
                if !slot.ref_valid {
                    return Err(Error::Invalid("show_existing_frame of an empty slot"));
                }
                if seq.frame_id_numbers_present_flag && display_frame_id != slot.ref_frame_id {
                    return Err(Error::Invalid("show_existing_frame with another frame id"));
                }
                if !slot.ref_showable_frame {
                    return Err(Error::Invalid(
                        "show_existing_frame of a frame that is not showable",
                    ));
                }
                h.frame_type = slot.ref_frame_type;
                if h.frame_type == KEY_FRAME {
                    h.refresh_frame_flags = all_frames;
                }
                if seq.film_grain_params_present {
                    h.film_grain = slot.saved_film_grain;
                }
                return Ok(h);
            }
            h.frame_type = r.f(2)? as u8;
            h.frame_is_intra = h.frame_type == INTRA_ONLY_FRAME || h.frame_type == KEY_FRAME;
            h.show_frame = r.flag()?;
            if h.show_frame && seq.decoder_model_info_present_flag && !seq.equal_picture_interval {
                r.f(u32::from(seq.frame_presentation_time_length_minus_1) + 1)?;
            }
            h.showable_frame = if h.show_frame {
                h.frame_type != KEY_FRAME
            } else {
                r.flag()?
            };
            h.error_resilient_mode = h.frame_type == SWITCH_FRAME
                || (h.frame_type == KEY_FRAME && h.show_frame)
                || r.flag()?;
        }
        if h.frame_type == KEY_FRAME && h.show_frame {
            for slot in refs.slots.iter_mut() {
                slot.ref_valid = false;
                slot.ref_order_hint = 0;
            }
        }
        h.disable_cdf_update = r.flag()?;
        h.allow_screen_content_tools = if u32::from(seq.seq_force_screen_content_tools)
            == SELECT_SCREEN_CONTENT_TOOLS as u32
        {
            r.flag()?
        } else {
            seq.seq_force_screen_content_tools != 0
        };
        if h.allow_screen_content_tools {
            h.force_integer_mv = if seq.seq_force_integer_mv == SELECT_INTEGER_MV as u8 {
                r.flag()?
            } else {
                seq.seq_force_integer_mv != 0
            };
        }
        // An intra frame has it equal to 1 whatever is coded.
        h.force_integer_mv |= h.frame_is_intra;
        if seq.frame_id_numbers_present_flag {
            h.current_frame_id = r.f(id_len)?;
            mark_ref_frames(refs, h.current_frame_id, id_len, seq);
        }
        h.frame_size_override_flag =
            h.frame_type == SWITCH_FRAME || (!seq.reduced_still_picture_header && r.flag()?);
        h.order_hint = r.f(u32::from(seq.order_hint_bits))?;
        if !h.frame_is_intra && !h.error_resilient_mode {
            h.primary_ref_frame = r.f(3)? as usize;
        }
        if seq.decoder_model_info_present_flag {
            let buffer_removal_time_present_flag = r.flag()?;
            if buffer_removal_time_present_flag {
                for op_num in 0..=usize::from(seq.operating_points_cnt_minus_1) {
                    if !seq.decoder_model_present_for_this_op[op_num] {
                        continue;
                    }
                    let op_pt_idc = u32::from(seq.operating_point_idc[op_num]);
                    let in_temporal_layer = (op_pt_idc >> temporal_id) & 1 != 0;
                    let in_spatial_layer = (op_pt_idc >> (u32::from(spatial_id) + 8)) & 1 != 0;
                    if op_pt_idc == 0 || (in_temporal_layer && in_spatial_layer) {
                        r.f(u32::from(seq.buffer_removal_time_length_minus_1) + 1)?;
                    }
                }
            }
        }
        h.refresh_frame_flags =
            if h.frame_type == SWITCH_FRAME || (h.frame_type == KEY_FRAME && h.show_frame) {
                all_frames
            } else {
                r.f(8)? as u8
            };
        if h.frame_type == INTRA_ONLY_FRAME && h.refresh_frame_flags == all_frames {
            return Err(Error::Invalid("intra only frame refreshes every slot"));
        }
        if (!h.frame_is_intra || h.refresh_frame_flags != all_frames)
            && h.error_resilient_mode
            && seq.enable_order_hint
        {
            for slot in refs.slots.iter_mut() {
                let ref_order_hint = r.f(u32::from(seq.order_hint_bits))?;
                if ref_order_hint != slot.ref_order_hint {
                    slot.ref_valid = false;
                }
            }
        }
        if h.frame_is_intra {
            h.frame_size(r, seq)?;
            h.render_size(r)?;
            if h.allow_screen_content_tools && h.upscaled_width == h.frame_width {
                h.allow_intrabc = r.flag()?;
            }
        } else {
            h.inter_params(r, seq, refs, id_len)?;
        }
        h.disable_frame_end_update_cdf = if seq.reduced_still_picture_header || h.disable_cdf_update
        {
            true
        } else {
            r.flag()?
        };
        let mut prev_gm_params = [GM_IDENTITY; TOTAL_REFS_PER_FRAME];
        if h.primary_ref_frame != PRIMARY_REF_NONE {
            // load_previous(): the slot was checked with the references.
            let prev = &refs.slots[h.ref_frame_idx[h.primary_ref_frame]];
            prev_gm_params = prev.saved_gm_params;
            h.loop_filter_ref_deltas = prev.saved_loop_filter_ref_deltas;
            h.loop_filter_mode_deltas = prev.saved_loop_filter_mode_deltas;
            h.feature_enabled = prev.saved_feature_enabled;
            h.feature_data = prev.saved_feature_data;
        }
        h.tile_info = tile_info(r, seq, h.mi_cols as usize, h.mi_rows as usize)?;
        h.quantization_params(r, seq)?;
        h.segmentation_params(r)?;
        h.delta_q_params(r)?;
        h.delta_lf_params(r)?;
        h.lossless();
        h.loop_filter_params(r, seq)?;
        h.cdef_params(r, seq)?;
        h.lr_params(r, seq)?;
        h.tx_mode = if h.coded_lossless {
            ONLY_4X4
        } else if r.flag()? {
            TX_MODE_SELECT
        } else {
            TX_MODE_LARGEST
        };
        h.reference_select = !h.frame_is_intra && r.flag()?;
        h.skip_mode_params(r, seq)?;
        h.allow_warped_motion =
            !h.frame_is_intra && !h.error_resilient_mode && seq.enable_warped_motion && r.flag()?;
        h.reduced_tx_set = r.flag()?;
        h.global_motion_params(r, &prev_gm_params)?;
        h.film_grain_params(r, seq, refs)?;
        Ok(h)
    }

    /// The `FrameIsIntra == 0` branch of `uncompressed_header()` (spec 5.9.2): the references, the
    /// frame size and the motion vector elements, with the conformance requirements of 6.8.2 and
    /// 6.8.6 on all seven references, used by a block or not.
    fn inter_params(
        &mut self,
        r: &mut BitReader<'_>,
        seq: &SequenceHeader,
        refs: &RefState,
        id_len: u32,
    ) -> Result<(), Error> {
        let frame_refs_short_signaling = seq.enable_order_hint && r.flag()?;
        if frame_refs_short_signaling {
            let last_frame_idx = r.f(3)? as usize;
            let gold_frame_idx = r.f(3)? as usize;
            self.set_frame_refs(seq, refs, last_frame_idx, gold_frame_idx)?;
        }
        for i in 0..REFS_PER_FRAME {
            if !frame_refs_short_signaling {
                self.ref_frame_idx[i] = r.f(3)? as usize;
            }
            let slot = &refs.slots[self.ref_frame_idx[i]];
            if !slot.ref_valid {
                return Err(Error::Invalid("reference to an empty or invalid slot"));
            }
            if slot.ref_bit_depth != seq.bit_depth
                || slot.ref_subsampling_x != seq.subsampling_x
                || slot.ref_subsampling_y != seq.subsampling_y
            {
                return Err(Error::Invalid("reference of another sample format"));
            }
            if seq.frame_id_numbers_present_flag {
                // `id_len` is at most 25 and above the bit count of `DeltaFrameId`.
                let delta_frame_id = r.f(u32::from(seq.delta_frame_id_length_minus_2) + 2)? + 1;
                let ids = 1u32 << id_len;
                let expected_frame_id = (self.current_frame_id + ids - delta_frame_id) % ids;
                if expected_frame_id != slot.ref_frame_id {
                    return Err(Error::Invalid("reference with another frame id"));
                }
            }
        }
        if self.frame_size_override_flag && !self.error_resilient_mode {
            self.frame_size_with_refs(r, seq, refs)?;
        } else {
            self.frame_size(r, seq)?;
            self.render_size(r)?;
        }
        for (i, idx) in self.ref_frame_idx.into_iter().enumerate() {
            let slot = &refs.slots[idx];
            if 2 * self.frame_width < slot.ref_upscaled_width
                || 2 * self.frame_height < slot.ref_frame_height
                || self.frame_width > 16 * slot.ref_upscaled_width
                || self.frame_height > 16 * slot.ref_frame_height
            {
                return Err(Error::Invalid("reference size outside the scale limits"));
            }
            // xScale and yScale of is_scaled( ); the frame size is at least 1.
            let scale = |r: u32, f: u32| {
                let f = u64::from(f.max(1));
                ((u64::from(r) << REF_SCALE_SHIFT) + f / 2) / f
            };
            let no_scale = 1u64 << REF_SCALE_SHIFT;
            self.ref_scaled[LAST_FRAME + i] = scale(slot.ref_upscaled_width, self.frame_width)
                != no_scale
                || scale(slot.ref_frame_height, self.frame_height) != no_scale;
        }
        self.allow_high_precision_mv = !self.force_integer_mv && r.flag()?;
        // read_interpolation_filter() (5.9.10)
        let is_filter_switchable = r.flag()?;
        self.interpolation_filter = if is_filter_switchable {
            SWITCHABLE
        } else {
            r.f(2)? as u8
        };
        self.is_motion_mode_switchable = r.flag()?;
        self.use_ref_frame_mvs =
            !self.error_resilient_mode && seq.enable_ref_frame_mvs && r.flag()?;
        for i in 0..REFS_PER_FRAME {
            let hint = refs.slots[self.ref_frame_idx[i]].ref_order_hint;
            self.order_hints[LAST_FRAME + i] = hint;
            self.ref_frame_sign_bias[LAST_FRAME + i] =
                get_relative_dist(seq, hint, self.order_hint) > 0;
        }
        Ok(())
    }

    /// The set frame refs process (spec 7.8): `ref_frame_idx` from the slots of `LAST_FRAME` and
    /// `GOLDEN_FRAME` and the order hints of all slots.
    fn set_frame_refs(
        &mut self,
        seq: &SequenceHeader,
        refs: &RefState,
        last_frame_idx: usize,
        gold_frame_idx: usize,
    ) -> Result<(), Error> {
        // `shiftedOrderHints` less `curFrameHint`: below 0 for a forward reference.
        let mut hints = [0; NUM_REF_FRAMES];
        for i in 0..NUM_REF_FRAMES {
            hints[i] = get_relative_dist(seq, refs.slots[i].ref_order_hint, self.order_hint);
        }
        if hints[last_frame_idx] >= 0 || hints[gold_frame_idx] >= 0 {
            return Err(Error::Invalid("LAST or GOLDEN is not a forward reference"));
        }
        let mut idx = [None; REFS_PER_FRAME];
        idx[0] = Some(last_frame_idx);
        idx[GOLDEN_FRAME - LAST_FRAME] = Some(gold_frame_idx);
        let mut used_frame = [false; NUM_REF_FRAMES];
        used_frame[last_frame_idx] = true;
        used_frame[gold_frame_idx] = true;
        // `max_by_key` picks the last slot of equal hints and `min_by_key` the first, as the
        // `>=` and `<` of the spec do.
        for ref_frame in [ALTREF_FRAME, BWDREF_FRAME, ALTREF2_FRAME] {
            let backward = (0..NUM_REF_FRAMES).filter(|&i| !used_frame[i] && hints[i] >= 0);
            // find_latest_backward() for ALTREF_FRAME, else find_earliest_backward()
            let slot = if ref_frame == ALTREF_FRAME {
                backward.max_by_key(|&i| hints[i])
            } else {
                backward.min_by_key(|&i| hints[i])
            };
            if let Some(i) = slot {
                idx[ref_frame - LAST_FRAME] = Some(i);
                used_frame[i] = true;
            }
        }
        for ref_frame in REF_FRAME_LIST {
            if idx[ref_frame - LAST_FRAME].is_some() {
                continue;
            }
            // find_latest_forward()
            let slot = (0..NUM_REF_FRAMES)
                .filter(|&i| !used_frame[i] && hints[i] < 0)
                .max_by_key(|&i| hints[i]);
            if let Some(i) = slot {
                idx[ref_frame - LAST_FRAME] = Some(i);
                used_frame[i] = true;
            }
        }
        // The references left take the slot with the smallest output order.
        let earliest = (0..NUM_REF_FRAMES)
            .min_by_key(|&i| hints[i])
            .unwrap_or_default();
        self.ref_frame_idx = idx.map(|i| i.unwrap_or(earliest));
        Ok(())
    }

    /// `frame_size_with_refs()` (spec 5.9.7).
    fn frame_size_with_refs(
        &mut self,
        r: &mut BitReader<'_>,
        seq: &SequenceHeader,
        refs: &RefState,
    ) -> Result<(), Error> {
        for idx in self.ref_frame_idx {
            let found_ref = r.flag()?;
            if found_ref {
                let slot = &refs.slots[idx];
                self.frame_width = slot.ref_upscaled_width;
                self.frame_height = slot.ref_frame_height;
                self.render_width = slot.ref_render_width;
                self.render_height = slot.ref_render_height;
                return self.superres_params(r, seq);
            }
        }
        self.frame_size(r, seq)?;
        self.render_size(r)
    }

    /// `skip_mode_params()` (spec 5.9.22). `RefOrderHint[ ref_frame_idx[ i ] ]` is
    /// `OrderHints[ LAST_FRAME + i ]`.
    fn skip_mode_params(
        &mut self,
        r: &mut BitReader<'_>,
        seq: &SequenceHeader,
    ) -> Result<(), Error> {
        if self.frame_is_intra || !self.reference_select || !seq.enable_order_hint {
            return Ok(());
        }
        if let Some(f) = skip_mode_frames(seq, self.order_hint, &self.order_hints) {
            self.skip_mode_frame = f;
            self.skip_mode_present = r.flag()?;
        }
        Ok(())
    }

    /// `global_motion_params()` (spec 5.9.24).
    fn global_motion_params(
        &mut self,
        r: &mut BitReader<'_>,
        prev_gm_params: &[[i32; 6]; TOTAL_REFS_PER_FRAME],
    ) -> Result<(), Error> {
        self.gm_type = [IDENTITY; TOTAL_REFS_PER_FRAME];
        self.gm_params = [GM_IDENTITY; TOTAL_REFS_PER_FRAME];
        if self.frame_is_intra {
            return Ok(());
        }
        for ref_frame in LAST_FRAME..=ALTREF_FRAME {
            // is_global, is_rot_zoom, is_translation
            let gm_type = if !r.flag()? {
                IDENTITY
            } else if r.flag()? {
                ROTZOOM
            } else if r.flag()? {
                TRANSLATION
            } else {
                AFFINE
            };
            self.gm_type[ref_frame] = gm_type;
            let hp = self.allow_high_precision_mv;
            let prev = &prev_gm_params[ref_frame];
            let gm = &mut self.gm_params[ref_frame];
            if gm_type >= ROTZOOM {
                gm[2] = read_global_param(r, gm_type, hp, prev, 2)?;
                gm[3] = read_global_param(r, gm_type, hp, prev, 3)?;
                if gm_type == AFFINE {
                    gm[4] = read_global_param(r, gm_type, hp, prev, 4)?;
                    gm[5] = read_global_param(r, gm_type, hp, prev, 5)?;
                } else {
                    gm[4] = -gm[3];
                    gm[5] = gm[2];
                }
            }
            if gm_type >= TRANSLATION {
                gm[0] = read_global_param(r, gm_type, hp, prev, 0)?;
                gm[1] = read_global_param(r, gm_type, hp, prev, 1)?;
            }
        }
        Ok(())
    }

    /// `frame_size()` (spec 5.9.5).
    fn frame_size(&mut self, r: &mut BitReader<'_>, seq: &SequenceHeader) -> Result<(), Error> {
        if self.frame_size_override_flag {
            let frame_width_minus_1 = r.f(u32::from(seq.frame_width_bits_minus_1) + 1)?;
            let frame_height_minus_1 = r.f(u32::from(seq.frame_height_bits_minus_1) + 1)?;
            if frame_width_minus_1 > seq.max_frame_width_minus_1
                || frame_height_minus_1 > seq.max_frame_height_minus_1
            {
                return Err(Error::Invalid("frame size above the sequence maximum"));
            }
            self.frame_width = frame_width_minus_1 + 1;
            self.frame_height = frame_height_minus_1 + 1;
        } else {
            self.frame_width = seq.max_frame_width_minus_1 + 1;
            self.frame_height = seq.max_frame_height_minus_1 + 1;
        }
        self.superres_params(r, seq)
    }

    /// `superres_params()` and `compute_image_size()` (spec 5.9.8, 5.9.9) on `FrameWidth`.
    fn superres_params(
        &mut self,
        r: &mut BitReader<'_>,
        seq: &SequenceHeader,
    ) -> Result<(), Error> {
        self.use_superres = seq.enable_superres && r.flag()?;
        self.superres_denom = if self.use_superres {
            r.f(SUPERRES_DENOM_BITS as u32)? + SUPERRES_DENOM_MIN as u32
        } else {
            SUPERRES_NUM as u32
        };
        self.upscaled_width = self.frame_width;
        self.frame_width = (self.upscaled_width * SUPERRES_NUM as u32 + self.superres_denom / 2)
            / self.superres_denom;
        // libaom and dav1d never downscale below Min(16, UpscaledWidth) (the spec text has no
        // such floor; libaom is the reference). Superres is in effect only when the widths
        // differ (dav1d issue 322).
        self.frame_width = self.frame_width.max(self.upscaled_width.min(16));
        // compute_image_size()
        self.mi_cols = 2 * ((self.frame_width + 7) >> 3);
        self.mi_rows = 2 * ((self.frame_height + 7) >> 3);
        Ok(())
    }

    /// `render_size()` (spec 5.9.6).
    fn render_size(&mut self, r: &mut BitReader<'_>) -> Result<(), Error> {
        if r.flag()? {
            self.render_width = r.f(16)? + 1;
            self.render_height = r.f(16)? + 1;
        } else {
            self.render_width = self.upscaled_width;
            self.render_height = self.frame_height;
        }
        Ok(())
    }

    /// `quantization_params()` (spec 5.9.12).
    fn quantization_params(
        &mut self,
        r: &mut BitReader<'_>,
        seq: &SequenceHeader,
    ) -> Result<(), Error> {
        self.base_q_idx = r.f(8)? as u8;
        self.delta_q_y_dc = read_delta_q(r)?;
        if seq.num_planes > 1 {
            let diff_uv_delta = seq.separate_uv_delta_q && r.flag()?;
            self.delta_q_u_dc = read_delta_q(r)?;
            self.delta_q_u_ac = read_delta_q(r)?;
            if diff_uv_delta {
                self.delta_q_v_dc = read_delta_q(r)?;
                self.delta_q_v_ac = read_delta_q(r)?;
            } else {
                self.delta_q_v_dc = self.delta_q_u_dc;
                self.delta_q_v_ac = self.delta_q_u_ac;
            }
        }
        self.using_qmatrix = r.flag()?;
        if self.using_qmatrix {
            self.qm_y = r.f(4)? as u8;
            self.qm_u = r.f(4)? as u8;
            self.qm_v = if seq.separate_uv_delta_q {
                r.f(4)? as u8
            } else {
                self.qm_u
            };
        }
        Ok(())
    }

    /// `segmentation_params()` (spec 5.9.14). The features start from `load_previous()` or the
    /// `setup_past_independence()` defaults.
    fn segmentation_params(&mut self, r: &mut BitReader<'_>) -> Result<(), Error> {
        self.segmentation_enabled = r.flag()?;
        if !self.segmentation_enabled {
            self.feature_enabled = [[false; SEG_LVL_MAX]; MAX_SEGMENTS];
            self.feature_data = [[0; SEG_LVL_MAX]; MAX_SEGMENTS];
        } else if self.primary_ref_frame == PRIMARY_REF_NONE {
            self.segmentation_update_map = true;
            self.segmentation_update_data = true;
        } else {
            self.segmentation_update_map = r.flag()?;
            self.segmentation_temporal_update = self.segmentation_update_map && r.flag()?;
            self.segmentation_update_data = r.flag()?;
        }
        if self.segmentation_update_data {
            for i in 0..MAX_SEGMENTS {
                for j in 0..SEG_LVL_MAX {
                    let feature_enabled = r.flag()?;
                    self.feature_enabled[i][j] = feature_enabled;
                    let mut clipped_value = 0;
                    if feature_enabled {
                        let bits_to_read = SEGMENTATION_FEATURE_BITS[j];
                        let limit = SEGMENTATION_FEATURE_MAX[j];
                        if SEGMENTATION_FEATURE_SIGNED[j] {
                            let feature_value = r.su(1 + bits_to_read)?;
                            clipped_value = feature_value.clamp(-limit, limit);
                        } else {
                            let feature_value = r.f(bits_to_read)? as i32;
                            clipped_value = feature_value.clamp(0, limit);
                        }
                    }
                    self.feature_data[i][j] = clipped_value as i16;
                }
            }
        }
        self.seg_id_pre_skip = false;
        self.last_active_seg_id = 0;
        for i in 0..MAX_SEGMENTS {
            for j in 0..SEG_LVL_MAX {
                if self.feature_enabled[i][j] {
                    self.last_active_seg_id = i as u8;
                    if j >= SEG_LVL_REF_FRAME {
                        self.seg_id_pre_skip = true;
                    }
                }
            }
        }
        Ok(())
    }

    /// `delta_q_params()` (spec 5.9.17).
    fn delta_q_params(&mut self, r: &mut BitReader<'_>) -> Result<(), Error> {
        if self.base_q_idx > 0 {
            self.delta_q_present = r.flag()?;
        }
        if self.delta_q_present {
            self.delta_q_res = r.f(2)? as u8;
        }
        Ok(())
    }

    /// `delta_lf_params()` (spec 5.9.18).
    fn delta_lf_params(&mut self, r: &mut BitReader<'_>) -> Result<(), Error> {
        if self.delta_q_present {
            if !self.allow_intrabc {
                self.delta_lf_present = r.flag()?;
            }
            if self.delta_lf_present {
                self.delta_lf_res = r.f(2)? as u8;
                self.delta_lf_multi = r.flag()?;
            }
        }
        Ok(())
    }

    /// `seg_feature_active_idx( idx, feature )` of spec 5.11.14.
    pub(crate) fn seg_feature_active_idx(&self, idx: usize, feature: usize) -> bool {
        self.segmentation_enabled && self.feature_enabled[idx][feature]
    }

    /// `get_qindex( ignoreDeltaQ, segmentId )` of spec 7.12.2. `current_q_index` is the
    /// `CurrentQIndex` of the tile decode (only used when `ignore_delta_q` is false).
    /// `segment_id` is below `MAX_SEGMENTS`.
    pub(crate) fn get_qindex(
        &self,
        ignore_delta_q: bool,
        segment_id: usize,
        current_q_index: i32,
    ) -> i32 {
        if self.seg_feature_active_idx(segment_id, SEG_LVL_ALT_Q) {
            let data = i32::from(self.feature_data[segment_id][SEG_LVL_ALT_Q]);
            let mut qindex = i32::from(self.base_q_idx) + data;
            if !ignore_delta_q && self.delta_q_present {
                qindex = current_q_index + data;
            }
            qindex.clamp(0, 255)
        } else if !ignore_delta_q && self.delta_q_present {
            current_q_index
        } else {
            i32::from(self.base_q_idx)
        }
    }

    /// The `CodedLossless`, `LosslessArray`, `SegQMLevel` and `AllLossless` part of
    /// `uncompressed_header()`.
    fn lossless(&mut self) {
        self.coded_lossless = true;
        for segment_id in 0..MAX_SEGMENTS {
            let qindex = self.get_qindex(true, segment_id, 0);
            let lossless = qindex == 0
                && self.delta_q_y_dc == 0
                && self.delta_q_u_ac == 0
                && self.delta_q_u_dc == 0
                && self.delta_q_v_ac == 0
                && self.delta_q_v_dc == 0;
            self.lossless_array[segment_id] = lossless;
            if !lossless {
                self.coded_lossless = false;
            }
            if self.using_qmatrix {
                let levels = if lossless {
                    [15, 15, 15]
                } else {
                    [self.qm_y, self.qm_u, self.qm_v]
                };
                for plane in 0..3 {
                    self.seg_qm_level[plane][segment_id] = levels[plane];
                }
            }
        }
        self.all_lossless = self.coded_lossless && self.frame_width == self.upscaled_width;
    }

    /// `loop_filter_params()` (spec 5.9.11).
    fn loop_filter_params(
        &mut self,
        r: &mut BitReader<'_>,
        seq: &SequenceHeader,
    ) -> Result<(), Error> {
        if self.coded_lossless || self.allow_intrabc {
            self.loop_filter_level[0] = 0;
            self.loop_filter_level[1] = 0;
            self.loop_filter_ref_deltas = DEFAULT_LOOP_FILTER_REF_DELTAS;
            self.loop_filter_mode_deltas = [0; 2];
            return Ok(());
        }
        self.loop_filter_level[0] = r.f(6)? as u8;
        self.loop_filter_level[1] = r.f(6)? as u8;
        if seq.num_planes > 1 && (self.loop_filter_level[0] != 0 || self.loop_filter_level[1] != 0)
        {
            self.loop_filter_level[2] = r.f(6)? as u8;
            self.loop_filter_level[3] = r.f(6)? as u8;
        }
        self.loop_filter_sharpness = r.f(3)? as u8;
        self.loop_filter_delta_enabled = r.flag()?;
        if self.loop_filter_delta_enabled {
            self.loop_filter_delta_update = r.flag()?;
            if self.loop_filter_delta_update {
                for i in 0..TOTAL_REFS_PER_FRAME {
                    if r.flag()? {
                        self.loop_filter_ref_deltas[i] = r.su(1 + 6)? as i8;
                    }
                }
                for i in 0..2 {
                    if r.flag()? {
                        self.loop_filter_mode_deltas[i] = r.su(1 + 6)? as i8;
                    }
                }
            }
        }
        Ok(())
    }

    /// `cdef_params()` (spec 5.9.19).
    fn cdef_params(&mut self, r: &mut BitReader<'_>, seq: &SequenceHeader) -> Result<(), Error> {
        if self.coded_lossless || self.allow_intrabc || !seq.enable_cdef {
            self.cdef_bits = 0;
            self.cdef_y_pri_strength[0] = 0;
            self.cdef_y_sec_strength[0] = 0;
            self.cdef_uv_pri_strength[0] = 0;
            self.cdef_uv_sec_strength[0] = 0;
            self.cdef_damping = 3;
            return Ok(());
        }
        self.cdef_damping = r.f(2)? as u8 + 3;
        self.cdef_bits = r.f(2)? as u8;
        for i in 0..(1usize << self.cdef_bits) {
            self.cdef_y_pri_strength[i] = r.f(4)? as u8;
            self.cdef_y_sec_strength[i] = r.f(2)? as u8;
            if self.cdef_y_sec_strength[i] == 3 {
                self.cdef_y_sec_strength[i] += 1;
            }
            if seq.num_planes > 1 {
                self.cdef_uv_pri_strength[i] = r.f(4)? as u8;
                self.cdef_uv_sec_strength[i] = r.f(2)? as u8;
                if self.cdef_uv_sec_strength[i] == 3 {
                    self.cdef_uv_sec_strength[i] += 1;
                }
            }
        }
        Ok(())
    }

    /// `lr_params()` (spec 5.9.20).
    fn lr_params(&mut self, r: &mut BitReader<'_>, seq: &SequenceHeader) -> Result<(), Error> {
        self.frame_restoration_type = [RESTORE_NONE; 3];
        self.uses_lr = false;
        if self.all_lossless || self.allow_intrabc || !seq.enable_restoration {
            return Ok(());
        }
        let mut uses_chroma_lr = false;
        for i in 0..usize::from(seq.num_planes) {
            let lr_type = r.f(2)? as usize;
            self.frame_restoration_type[i] = REMAP_LR_TYPE[lr_type];
            if self.frame_restoration_type[i] != RESTORE_NONE {
                self.uses_lr = true;
                if i > 0 {
                    uses_chroma_lr = true;
                }
            }
        }
        if self.uses_lr {
            let mut lr_unit_shift = r.f(1)?;
            if seq.use_128x128_superblock {
                lr_unit_shift += 1;
            } else if lr_unit_shift != 0 {
                lr_unit_shift += r.f(1)?; // lr_unit_extra_shift
            }
            self.loop_restoration_size[0] =
                (RESTORATION_TILESIZE_MAX >> (2 - lr_unit_shift)) as u16;
            let lr_uv_shift = if seq.subsampling_x != 0 && seq.subsampling_y != 0 && uses_chroma_lr
            {
                r.f(1)?
            } else {
                0
            };
            self.loop_restoration_size[1] = self.loop_restoration_size[0] >> lr_uv_shift;
            self.loop_restoration_size[2] = self.loop_restoration_size[0] >> lr_uv_shift;
        }
        Ok(())
    }

    /// `film_grain_params()` (spec 5.9.30). `refs` supplies `load_grain_params()`.
    fn film_grain_params(
        &mut self,
        r: &mut BitReader<'_>,
        seq: &SequenceHeader,
        refs: &RefState,
    ) -> Result<(), Error> {
        self.film_grain = FilmGrainParams::default();
        if !seq.film_grain_params_present || (!self.show_frame && !self.showable_frame) {
            return Ok(());
        }
        let mut g = FilmGrainParams {
            apply_grain: r.flag()?,
            ..FilmGrainParams::default()
        };
        if !g.apply_grain {
            return Ok(());
        }
        g.grain_seed = r.f(16)? as u16;
        g.update_grain = if self.frame_type == INTER_FRAME {
            r.flag()?
        } else {
            true
        };
        if !g.update_grain {
            g.film_grain_params_ref_idx = r.f(3)? as u8;
            let ref_idx = usize::from(g.film_grain_params_ref_idx);
            if !self.ref_frame_idx.contains(&ref_idx) {
                return Err(Error::Invalid("film grain of a slot that is no reference"));
            }
            let temp_grain_seed = g.grain_seed;
            g = refs.slots[ref_idx].saved_film_grain;
            g.grain_seed = temp_grain_seed;
            self.film_grain = g;
            return Ok(());
        }
        g.num_y_points = r.f(4)? as u8;
        if g.num_y_points > 14 {
            return Err(Error::Invalid("num_y_points above 14"));
        }
        for i in 0..usize::from(g.num_y_points) {
            g.point_y_value[i] = r.f(8)? as u8;
            g.point_y_scaling[i] = r.f(8)? as u8;
        }
        g.chroma_scaling_from_luma = !seq.mono_chrome && r.flag()?;
        if seq.mono_chrome
            || g.chroma_scaling_from_luma
            || (seq.subsampling_x == 1 && seq.subsampling_y == 1 && g.num_y_points == 0)
        {
            g.num_cb_points = 0;
            g.num_cr_points = 0;
        } else {
            g.num_cb_points = r.f(4)? as u8;
            if g.num_cb_points > 10 {
                return Err(Error::Invalid("num_cb_points above 10"));
            }
            for i in 0..usize::from(g.num_cb_points) {
                g.point_cb_value[i] = r.f(8)? as u8;
                g.point_cb_scaling[i] = r.f(8)? as u8;
            }
            g.num_cr_points = r.f(4)? as u8;
            if g.num_cr_points > 10 {
                return Err(Error::Invalid("num_cr_points above 10"));
            }
            for i in 0..usize::from(g.num_cr_points) {
                g.point_cr_value[i] = r.f(8)? as u8;
                g.point_cr_scaling[i] = r.f(8)? as u8;
            }
        }
        g.grain_scaling_minus_8 = r.f(2)? as u8;
        g.ar_coeff_lag = r.f(2)? as u8;
        let num_pos_luma = 2 * usize::from(g.ar_coeff_lag) * (usize::from(g.ar_coeff_lag) + 1);
        let mut num_pos_chroma = num_pos_luma;
        if g.num_y_points != 0 {
            num_pos_chroma += 1;
            for i in 0..num_pos_luma {
                g.ar_coeffs_y_plus_128[i] = r.f(8)? as u8;
            }
        }
        if g.chroma_scaling_from_luma || g.num_cb_points != 0 {
            for i in 0..num_pos_chroma {
                g.ar_coeffs_cb_plus_128[i] = r.f(8)? as u8;
            }
        }
        if g.chroma_scaling_from_luma || g.num_cr_points != 0 {
            for i in 0..num_pos_chroma {
                g.ar_coeffs_cr_plus_128[i] = r.f(8)? as u8;
            }
        }
        g.ar_coeff_shift_minus_6 = r.f(2)? as u8;
        g.grain_scale_shift = r.f(2)? as u8;
        if g.num_cb_points != 0 {
            g.cb_mult = r.f(8)? as u8;
            g.cb_luma_mult = r.f(8)? as u8;
            g.cb_offset = r.f(9)? as u16;
        }
        if g.num_cr_points != 0 {
            g.cr_mult = r.f(8)? as u8;
            g.cr_luma_mult = r.f(8)? as u8;
            g.cr_offset = r.f(9)? as u16;
        }
        g.overlap_flag = r.flag()?;
        g.clip_to_restricted_range = r.flag()?;
        self.film_grain = g;
        Ok(())
    }
}

/// `mark_ref_frames( idLen )` (spec 5.9.4): slots whose frame id is too far from
/// `current_frame_id` are no longer valid.
fn mark_ref_frames(refs: &mut RefState, current_frame_id: u32, id_len: u32, seq: &SequenceHeader) {
    let diff_len = u32::from(seq.delta_frame_id_length_minus_2) + 2;
    for slot in refs.slots.iter_mut() {
        let id = u64::from(slot.ref_frame_id);
        let cur = u64::from(current_frame_id);
        if cur > (1u64 << diff_len) {
            if !(cur - (1u64 << diff_len)..=cur).contains(&id) {
                slot.ref_valid = false;
            }
        } else if id > cur && id < (1u64 << id_len) + cur - (1u64 << diff_len) {
            slot.ref_valid = false;
        }
    }
}

/// `tile_info()` (spec 5.9.15).
///
/// # Errors
/// `Truncated`, or `Invalid` for more than `MAX_TILE_COLS` or `MAX_TILE_ROWS` tiles, tile sizes
/// that do not add up, or a `context_update_tile_id` outside the tile list.
fn tile_info(
    r: &mut BitReader<'_>,
    seq: &SequenceHeader,
    mi_cols: usize,
    mi_rows: usize,
) -> Result<TileInfo, Error> {
    let sb128 = seq.use_128x128_superblock;
    let sb_cols = if sb128 {
        (mi_cols + 31) >> 5
    } else {
        (mi_cols + 15) >> 4
    };
    let sb_rows = if sb128 {
        (mi_rows + 31) >> 5
    } else {
        (mi_rows + 15) >> 4
    };
    let sb_shift = if sb128 { 5 } else { 4 };
    let sb_size = sb_shift + 2;
    let max_tile_width_sb = MAX_TILE_WIDTH >> sb_size;
    let mut max_tile_area_sb = MAX_TILE_AREA >> (2 * sb_size);
    let min_log2_tile_cols = tile_log2(max_tile_width_sb, sb_cols);
    let max_log2_tile_cols = tile_log2(1, sb_cols.min(MAX_TILE_COLS));
    let max_log2_tile_rows = tile_log2(1, sb_rows.min(MAX_TILE_ROWS));
    let min_log2_tiles = min_log2_tile_cols.max(tile_log2(max_tile_area_sb, sb_rows * sb_cols));

    let mut t = TileInfo::default();
    let uniform_tile_spacing_flag = r.flag()?;
    if uniform_tile_spacing_flag {
        t.tile_cols_log2 = min_log2_tile_cols;
        while t.tile_cols_log2 < max_log2_tile_cols {
            if r.flag()? {
                t.tile_cols_log2 += 1;
            } else {
                break;
            }
        }
        let tile_width_sb = (sb_cols + (1 << t.tile_cols_log2) - 1) >> t.tile_cols_log2;
        let mut start_sb = 0;
        while start_sb < sb_cols {
            t.mi_col_starts.push((start_sb << sb_shift) as u32)?;
            start_sb += tile_width_sb;
        }
        t.tile_cols = t.mi_col_starts.len();
        t.mi_col_starts.push(mi_cols as u32)?;

        let min_log2_tile_rows = min_log2_tiles.saturating_sub(t.tile_cols_log2);
        t.tile_rows_log2 = min_log2_tile_rows;
        while t.tile_rows_log2 < max_log2_tile_rows {
            if r.flag()? {
                t.tile_rows_log2 += 1;
            } else {
                break;
            }
        }
        let tile_height_sb = (sb_rows + (1 << t.tile_rows_log2) - 1) >> t.tile_rows_log2;
        let mut start_sb = 0;
        while start_sb < sb_rows {
            t.mi_row_starts.push((start_sb << sb_shift) as u32)?;
            start_sb += tile_height_sb;
        }
        t.tile_rows = t.mi_row_starts.len();
        t.mi_row_starts.push(mi_rows as u32)?;
    } else {
        let mut widest_tile_sb = 0;
        let mut start_sb = 0;
        while start_sb < sb_cols {
            if t.mi_col_starts.len() >= MAX_TILE_COLS {
                return Err(Error::Invalid("more than 64 tile columns"));
            }
            t.mi_col_starts.push((start_sb << sb_shift) as u32)?;
            let max_width = (sb_cols - start_sb).min(max_tile_width_sb);
            let size_sb = r.ns(max_width as u32)? as usize + 1;
            widest_tile_sb = widest_tile_sb.max(size_sb);
            start_sb += size_sb;
        }
        t.tile_cols = t.mi_col_starts.len();
        t.mi_col_starts.push(mi_cols as u32)?;
        t.tile_cols_log2 = tile_log2(1, t.tile_cols);

        if min_log2_tiles > 0 {
            max_tile_area_sb = (sb_rows * sb_cols) >> (min_log2_tiles + 1);
        } else {
            max_tile_area_sb = sb_rows * sb_cols;
        }
        let max_tile_height_sb = (max_tile_area_sb / widest_tile_sb).max(1);

        let mut start_sb = 0;
        while start_sb < sb_rows {
            if t.mi_row_starts.len() >= MAX_TILE_ROWS {
                return Err(Error::Invalid("more than 64 tile rows"));
            }
            t.mi_row_starts.push((start_sb << sb_shift) as u32)?;
            let max_height = (sb_rows - start_sb).min(max_tile_height_sb);
            let size_sb = r.ns(max_height as u32)? as usize + 1;
            start_sb += size_sb;
        }
        t.tile_rows = t.mi_row_starts.len();
        t.mi_row_starts.push(mi_rows as u32)?;
        t.tile_rows_log2 = tile_log2(1, t.tile_rows);
    }
    if t.tile_cols > MAX_TILE_COLS || t.tile_rows > MAX_TILE_ROWS {
        return Err(Error::Invalid("too many tiles"));
    }
    if t.tile_cols_log2 > 0 || t.tile_rows_log2 > 0 {
        t.context_update_tile_id = r.f(t.tile_rows_log2 + t.tile_cols_log2)? as usize;
        if t.context_update_tile_id >= t.tile_cols * t.tile_rows {
            return Err(Error::Invalid("context_update_tile_id out of range"));
        }
        t.tile_size_bytes = r.f(2)? + 1;
    }
    Ok(t)
}

/// The byte range of one tile's data.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TileRange {
    /// `TileNum`: the tile's index in raster order.
    pub tile_num: usize,
    /// Start of the tile data, as an offset into the data the caller passed in.
    pub start: usize,
    /// End (exclusive) of the tile data.
    pub end: usize,
}

/// The tiles of one tile group OBU (spec 5.11.1).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TileGroup {
    pub tg_start: usize,
    pub tg_end: usize,
}

/// Parses the header of a `tile_group_obu( sz )` and cuts out the byte range of each tile.
/// `data` is the tile group payload (for an `OBU_FRAME`, the bytes after the frame header and its
/// byte alignment); ranges are offsets into it plus `base`. `next_tile` is the `TileNum` the
/// group must start at. The tiles are appended to `tiles` (on an error, some may have been).
///
/// # Errors
/// `Truncated` if the header or a tile size is cut off, `Invalid` if `tg_start` is not
/// `next_tile`, `tg_end` is before `tg_start` or past the last tile, a tile is larger than
/// what is left of the OBU, or the last tile is empty.
pub(crate) fn parse_tile_group(
    data: &[u8],
    base: usize,
    ti: &TileInfo,
    next_tile: usize,
    tiles: &mut Vec<TileRange>,
) -> Result<TileGroup, Error> {
    let num_tiles = ti.tile_cols * ti.tile_rows;
    let mut r = BitReader::new(data);
    if num_tiles == 0 {
        return Err(Error::Invalid("no tiles"));
    }
    let tile_start_and_end_present_flag = num_tiles > 1 && r.flag()?;
    let (tg_start, tg_end) = if num_tiles == 1 || !tile_start_and_end_present_flag {
        (0, num_tiles - 1)
    } else {
        let tile_bits = ti.tile_cols_log2 + ti.tile_rows_log2;
        (r.f(tile_bits)? as usize, r.f(tile_bits)? as usize)
    };
    r.byte_alignment()?;
    if tg_start != next_tile {
        return Err(Error::Invalid("tg_start is not the next tile"));
    }
    if !(tg_start..num_tiles).contains(&tg_end) {
        return Err(Error::Invalid("tg_end out of range"));
    }
    let mut pos = r.get_position() / 8;
    tiles
        .try_reserve(tg_end - tg_start + 1)
        .map_err(|_| Error::OutOfMemory)?;
    for tile_num in tg_start..=tg_end {
        let left = data.len() - pos;
        let tile_size = if tile_num == tg_end {
            left
        } else {
            let mut tr = BitReader::new(&data[pos..]);
            let tile_size = tr.le(ti.tile_size_bytes)? as usize + 1;
            pos += ti.tile_size_bytes as usize;
            tile_size
        };
        let end = pos
            .checked_add(tile_size)
            .filter(|&e| e <= data.len())
            .ok_or(Error::Invalid("tile size passes the end of the OBU"))?;
        if tile_size == 0 {
            return Err(Error::Invalid("empty tile"));
        }
        tiles.push(TileRange {
            tile_num,
            start: base + pos,
            end: base + end,
        });
        pos = end;
    }
    Ok(TileGroup { tg_start, tg_end })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::seq::tests::{BitWriter, still_sequence_header};

    fn seq(sb128: bool) -> SequenceHeader {
        let mut s = SequenceHeader::parse(&still_sequence_header(), 0).unwrap();
        s.use_128x128_superblock = sb128;
        s
    }

    #[test]
    fn single_tile_reads_no_bits() {
        // 64x32 frame: MiCols 16, MiRows 8, one 64x64 superblock; uniform spacing flag only.
        let mut w = BitWriter::default();
        w.put(1, 1);
        let mut r = BitReader::new(&w.bytes);
        let t = tile_info(&mut r, &seq(false), 16, 8).unwrap();
        assert_eq!((t.tile_cols, t.tile_rows), (1, 1));
        assert_eq!(*t.mi_col_starts, [0, 16]);
        assert_eq!(*t.mi_row_starts, [0, 8]);
        assert_eq!(r.get_position(), 1);
    }

    #[test]
    fn uniform_four_tile_columns() {
        // 1024x256: MiCols 256 (16 superblocks), MiRows 64 (4). Increment twice, stop, no row
        // increment, context_update_tile_id = 3 (2 bits), tile_size_bytes_minus_1 = 1.
        let mut w = BitWriter::default();
        w.put(1, 1);
        w.put(3, 0b110);
        w.put(1, 0);
        w.put(2, 3);
        w.put(2, 1);
        let mut r = BitReader::new(&w.bytes);
        let t = tile_info(&mut r, &seq(false), 256, 64).unwrap();
        assert_eq!((t.tile_cols, t.tile_rows), (4, 1));
        assert_eq!((t.tile_cols_log2, t.tile_rows_log2), (2, 0));
        assert_eq!(*t.mi_col_starts, [0, 64, 128, 192, 256]);
        assert_eq!(*t.mi_row_starts, [0, 64]);
        assert_eq!((t.context_update_tile_id, t.tile_size_bytes), (3, 2));
    }

    #[test]
    fn explicit_tile_sizes() {
        // 256x128: 4 x 2 superblocks. Column widths 1 then 3 (ns(4) = 00, ns(3) = 11), one
        // row of height 2 (ns(2) = 1), context_update_tile_id 1 (1 bit), tile_size_bytes 4.
        let mut w = BitWriter::default();
        w.put(1, 0);
        w.put(2, 0b00);
        w.put(2, 0b11);
        w.put(1, 1);
        w.put(1, 1);
        w.put(2, 3);
        let mut r = BitReader::new(&w.bytes);
        let t = tile_info(&mut r, &seq(false), 64, 32).unwrap();
        assert_eq!((t.tile_cols, t.tile_rows), (2, 1));
        assert_eq!(*t.mi_col_starts, [0, 16, 64]);
        assert_eq!(*t.mi_row_starts, [0, 32]);
        assert_eq!((t.context_update_tile_id, t.tile_size_bytes), (1, 4));
    }

    #[test]
    fn large_frame_needs_more_tile_columns() {
        // 8192 wide with 64x64 superblocks: 128 superblocks and a tile is at most 64 wide, so
        // TileColsLog2 starts at 1. One increment bit (0) stops there; one row of superblocks
        // reads no row bits; then context_update_tile_id (1 bit) and tile_size_bytes_minus_1.
        let mut w = BitWriter::default();
        w.put(1, 1);
        w.put(1, 0); // no increment of TileColsLog2
        w.put(1, 0); // context_update_tile_id
        w.put(2, 0); // tile_size_bytes_minus_1
        let mut r = BitReader::new(&w.bytes);
        let t = tile_info(&mut r, &seq(false), 2048, 16).unwrap();
        assert_eq!(t.tile_cols, 2);
        assert_eq!(*t.mi_col_starts, [0, 1024, 2048]);
    }

    #[test]
    fn tile_group_single_tile_takes_all() {
        let ti = TileInfo {
            tile_cols: 1,
            tile_rows: 1,
            mi_col_starts: Starts::of(&[0, 16]),
            mi_row_starts: Starts::of(&[0, 8]),
            ..TileInfo::default()
        };
        let mut tiles = Vec::new();
        let tg = parse_tile_group(&[1, 2, 3], 10, &ti, 0, &mut tiles).unwrap();
        assert_eq!(
            tiles,
            [TileRange {
                tile_num: 0,
                start: 10,
                end: 13
            }]
        );
        assert_eq!((tg.tg_start, tg.tg_end), (0, 0));
    }

    #[test]
    fn tile_group_two_tiles_with_sizes() {
        let ti = TileInfo {
            tile_cols: 2,
            tile_rows: 1,
            tile_cols_log2: 1,
            tile_size_bytes: 2,
            mi_col_starts: Starts::of(&[0, 8, 16]),
            mi_row_starts: Starts::of(&[0, 8]),
            ..TileInfo::default()
        };
        // flag 0 (no start/end), padded to a byte; first tile has 3 bytes; the last the rest.
        let data = [0x00, 0x02, 0x00, 7, 8, 9, 5, 6];
        let mut tiles = Vec::new();
        parse_tile_group(&data, 0, &ti, 0, &mut tiles).unwrap();
        assert_eq!(
            tiles,
            [
                TileRange {
                    tile_num: 0,
                    start: 3,
                    end: 6
                },
                TileRange {
                    tile_num: 1,
                    start: 6,
                    end: 8
                }
            ]
        );
        // A first tile that claims more than what is there.
        let bad = [0x00, 0x09, 0x00, 7, 8];
        assert!(matches!(
            parse_tile_group(&bad, 0, &ti, 0, &mut Vec::new()),
            Err(Error::Invalid(_))
        ));
        // A group that starts at the wrong tile: flag 1, tg_start 1, tg_end 1.
        let late = [0b1110_0000, 5];
        assert!(matches!(
            parse_tile_group(&late, 0, &ti, 0, &mut Vec::new()),
            Err(Error::Invalid(_))
        ));
        let mut ok = Vec::new();
        parse_tile_group(&late, 0, &ti, 1, &mut ok).unwrap();
        assert_eq!(
            ok,
            [TileRange {
                tile_num: 1,
                start: 1,
                end: 2
            }]
        );
    }

    /// The frame header bits of the still picture of `still_sequence_header()` (64x32, key frame,
    /// reduced still picture header), without trailing bits.
    pub(crate) fn still_frame_header(w: &mut BitWriter) {
        w.put(1, 0); // disable_cdf_update
        w.put(1, 0); // allow_screen_content_tools (seq_force is SELECT: coded)
        w.put(1, 0); // render_and_frame_size_different (frame_size has no bits)
        // frame_size: no override, enable_superres = 0.
        w.put(1, 1); // uniform_tile_spacing_flag
        w.put(8, 100); // base_q_idx
        w.put(1, 0); // DeltaQYDc coded
        w.put(1, 0); // DeltaQUDc coded
        w.put(1, 0); // DeltaQUAc coded
        w.put(1, 0); // using_qmatrix
        w.put(1, 0); // segmentation_enabled
        w.put(1, 0); // delta_q_present
        w.put(6, 10); // loop_filter_level[0]
        w.put(6, 11); // loop_filter_level[1]
        w.put(6, 12); // loop_filter_level[2]
        w.put(6, 13); // loop_filter_level[3]
        w.put(3, 2); // loop_filter_sharpness
        w.put(1, 0); // loop_filter_delta_enabled
        w.put(2, 1); // cdef_damping_minus_3
        w.put(2, 1); // cdef_bits
        for i in 0..2 {
            w.put(4, i + 1); // cdef_y_pri_strength
            w.put(2, 3); // cdef_y_sec_strength (3 becomes 4)
            w.put(4, 5); // cdef_uv_pri_strength
            w.put(2, 0); // cdef_uv_sec_strength
        }
        w.put(2, 0); // lr_type[0] = NONE
        w.put(2, 1); // lr_type[1] = SWITCHABLE
        w.put(2, 0); // lr_type[2] = NONE
        w.put(1, 1); // lr_unit_shift
        w.put(1, 0); // lr_unit_extra_shift
        w.put(1, 1); // lr_uv_shift
        w.put(1, 1); // tx_mode_select
        w.put(1, 0); // reduced_tx_set
    }

    #[test]
    fn key_frame_header_of_a_still_picture() {
        let s = seq(false);
        let mut w = BitWriter::default();
        still_frame_header(&mut w);
        w.trailing();
        let mut refs = RefState::default();
        let mut r = BitReader::new(&w.bytes);
        let h = FrameHeader::parse(&mut r, &s, &mut refs, 0, 0).unwrap();
        assert_eq!(h.frame_type, KEY_FRAME);
        assert!(h.show_frame && h.frame_is_intra && !h.show_existing_frame);
        assert_eq!((h.frame_width, h.frame_height), (64, 32));
        assert_eq!((h.upscaled_width, h.mi_cols, h.mi_rows), (64, 16, 8));
        assert_eq!((h.render_width, h.render_height), (64, 32));
        assert_eq!(h.refresh_frame_flags, 0xff);
        assert_eq!(h.base_q_idx, 100);
        assert!(!h.coded_lossless);
        assert_eq!(h.loop_filter_level, [10, 11, 12, 13]);
        assert_eq!(h.loop_filter_sharpness, 2);
        assert_eq!(h.loop_filter_ref_deltas, [1, 0, 0, 0, -1, 0, -1, -1]);
        assert_eq!((h.cdef_damping, h.cdef_bits), (4, 1));
        assert_eq!(h.cdef_y_pri_strength[..2], [1, 2]);
        assert_eq!(h.cdef_y_sec_strength[..2], [4, 4]);
        assert_eq!(
            h.frame_restoration_type,
            [RESTORE_NONE, RESTORE_SWITCHABLE, RESTORE_NONE]
        );
        assert_eq!(h.loop_restoration_size, [128, 64, 64]);
        assert!(h.uses_lr);
        assert_eq!(h.tx_mode, TX_MODE_SELECT);
        assert!(!h.film_grain.apply_grain);
        // The reference update then fills every slot.
        refs.update(&h, &s);
        assert!(
            refs.slots
                .iter()
                .all(|s| s.ref_valid && s.ref_frame_type == KEY_FRAME)
        );
        assert_eq!(refs.slots[3].ref_upscaled_width, 64);
    }

    /// `seq()` as a video sequence: order hints of 7 bits, motion field and warped motion on,
    /// screen content tools, CDEF and loop restoration off.
    fn inter_seq() -> SequenceHeader {
        let mut s = seq(false);
        s.still_picture = false;
        s.reduced_still_picture_header = false;
        s.seq_force_screen_content_tools = 0;
        s.enable_order_hint = true;
        s.order_hint_bits = 7;
        s.enable_ref_frame_mvs = true;
        s.enable_warped_motion = true;
        s.enable_cdef = false;
        s.enable_restoration = false;
        s
    }

    /// Eight 64x32 intra frames with these order hints.
    fn filled(s: &SequenceHeader, hints: [u32; NUM_REF_FRAMES]) -> RefState {
        let mut refs = RefState::default();
        for (i, order_hint) in hints.into_iter().enumerate() {
            let h = FrameHeader {
                refresh_frame_flags: 1 << i,
                order_hint,
                frame_width: 64,
                frame_height: 32,
                upscaled_width: 64,
                render_width: 64,
                render_height: 32,
                loop_filter_ref_deltas: DEFAULT_LOOP_FILTER_REF_DELTAS,
                gm_params: [GM_IDENTITY; TOTAL_REFS_PER_FRAME],
                ..FrameHeader::default()
            };
            refs.update(&h, s);
        }
        refs
    }

    /// The order hints of `filled()` in most tests; the frame itself has 20.
    const HINTS: [u32; NUM_REF_FRAMES] = [10, 11, 12, 13, 14, 15, 16, 17];

    /// The header of a shown `INTER_FRAME` of `inter_seq()` that is not error resilient, up to
    /// `refresh_frame_flags` (0).
    fn put_inter_start(
        w: &mut BitWriter,
        s: &SequenceHeader,
        size_override: bool,
        primary_ref_frame: usize,
    ) {
        w.put(1, 0); // show_existing_frame
        w.put(2, 1); // frame_type
        w.put(1, 1); // show_frame
        w.put(1, 0); // error_resilient_mode
        w.put(1, 0); // disable_cdf_update
        if s.frame_id_numbers_present_flag {
            w.put(5, 20); // current_frame_id
        }
        w.put(1, u64::from(size_override)); // frame_size_override_flag
        w.put(7, 20); // order_hint
        w.put(3, primary_ref_frame as u64);
        w.put(8, 0); // refresh_frame_flags
    }

    /// The references coded one by one: slot `i` for reference `LAST_FRAME + i`.
    fn put_refs(w: &mut BitWriter) {
        w.put(1, 0); // frame_refs_short_signaling
        for i in 0..7 {
            w.put(3, i); // ref_frame_idx[i]
        }
    }

    /// From `allow_high_precision_mv` to `disable_frame_end_update_cdf`.
    fn put_mv_params(w: &mut BitWriter) {
        w.put(1, 1); // allow_high_precision_mv
        w.put(1, 1); // is_filter_switchable
        w.put(1, 0); // is_motion_mode_switchable
        w.put(1, 1); // use_ref_frame_mvs
        w.put(1, 0); // disable_frame_end_update_cdf
    }

    /// From `tile_info()` to `tx_mode_select`, for a frame of one superblock without CDEF or loop
    /// restoration: 31 bits and `segmentation_params()`, given as a bit count and its value.
    fn put_quant_to_tx(w: &mut BitWriter, segmentation: (u32, u64)) {
        w.put(1, 1); // uniform_tile_spacing_flag
        w.put(8, 100); // base_q_idx
        w.put(3, 0); // DeltaQYDc, DeltaQUDc, DeltaQUAc coded
        w.put(1, 0); // using_qmatrix
        w.put(segmentation.0, segmentation.1);
        w.put(1, 0); // delta_q_present
        w.put(12, 0); // loop_filter_level[0], loop_filter_level[1]
        w.put(3, 0); // loop_filter_sharpness
        w.put(1, 0); // loop_filter_delta_enabled
        w.put(1, 1); // tx_mode_select
    }

    /// From `reference_select` to the end, without skip mode, global motion or film grain.
    fn put_inter_end(w: &mut BitWriter) {
        w.put(1, 0); // reference_select
        w.put(1, 1); // allow_warped_motion
        w.put(1, 0); // reduced_tx_set
        w.put(7, 0); // is_global
    }

    /// Parses `w` and checks that the header ends at its last bit: the reader then stands on the
    /// byte written after it.
    fn parse_all(
        mut w: BitWriter,
        s: &SequenceHeader,
        refs: &mut RefState,
    ) -> Result<FrameHeader, Error> {
        let end = w.n;
        w.put(8, 0xa5);
        let mut r = BitReader::new(&w.bytes);
        let h = FrameHeader::parse(&mut r, s, refs, 0, 0)?;
        assert_eq!(r.get_position(), end);
        assert_eq!(r.f(8), Ok(0xa5));
        Ok(h)
    }

    /// A shown `SWITCH_FRAME` of `inter_seq()`, 32x16.
    fn switch_frame() -> BitWriter {
        let mut w = BitWriter::default();
        w.put(1, 0); // show_existing_frame
        w.put(2, 3); // frame_type = SWITCH_FRAME
        w.put(1, 1); // show_frame
        // error_resilient_mode, frame_size_override_flag, primary_ref_frame and
        // refresh_frame_flags are implied.
        w.put(1, 0); // disable_cdf_update
        w.put(7, 20); // order_hint
        for hint in HINTS {
            w.put(7, u64::from(hint)); // ref_order_hint[i]
        }
        put_refs(&mut w);
        w.put(8, 31); // frame_width_minus_1
        w.put(7, 15); // frame_height_minus_1
        w.put(1, 0); // render_and_frame_size_different
        w.put(1, 1); // allow_high_precision_mv
        w.put(1, 1); // is_filter_switchable
        w.put(1, 1); // is_motion_mode_switchable
        w.put(1, 0); // disable_frame_end_update_cdf
        put_quant_to_tx(&mut w, (1, 0));
        w.put(1, 0); // reference_select
        w.put(1, 1); // reduced_tx_set
        w.put(7, 0); // is_global
        w
    }

    #[test]
    fn switch_frame_header() {
        let s = inter_seq();
        let mut refs = filled(&s, HINTS);
        let w = switch_frame();
        assert_eq!(w.n, 151);
        let h = parse_all(w, &s, &mut refs).unwrap();
        assert_eq!(h.frame_type, SWITCH_FRAME);
        assert!(h.error_resilient_mode && h.frame_size_override_flag && !h.frame_is_intra);
        assert_eq!(h.primary_ref_frame, PRIMARY_REF_NONE);
        assert_eq!(h.refresh_frame_flags, 0xff);
        assert_eq!((h.frame_width, h.frame_height), (32, 16));
        assert_eq!((h.render_width, h.mi_cols, h.mi_rows), (32, 8, 4));
        assert_eq!(h.ref_frame_idx, [0, 1, 2, 3, 4, 5, 6]);
        assert_eq!(h.order_hints, [0, 10, 11, 12, 13, 14, 15, 16]);
        assert_eq!(h.interpolation_filter, SWITCHABLE);
        assert!(h.allow_high_precision_mv && h.is_motion_mode_switchable);
        assert!(!h.use_ref_frame_mvs && !h.allow_warped_motion && !h.reference_select);
        assert!(h.reduced_tx_set);
        assert_eq!(h.gm_params, [GM_IDENTITY; 8]);
        refs.update(&h, &s);
        for slot in &refs.slots {
            assert_eq!((slot.ref_frame_type, slot.ref_order_hint), (3, 20));
            assert_eq!(slot.saved_order_hints, h.order_hints);
            assert_eq!(slot.saved_gm_params, h.gm_params);
        }
    }

    /// An error resilient `INTER_FRAME` that refreshes every slot and codes `ref_order_hint`.
    fn error_resilient_inter(ref_order_hints: [u32; NUM_REF_FRAMES]) -> BitWriter {
        let mut w = BitWriter::default();
        w.put(1, 0); // show_existing_frame
        w.put(2, 1); // frame_type = INTER_FRAME
        w.put(1, 1); // show_frame
        w.put(1, 1); // error_resilient_mode
        w.put(1, 0); // disable_cdf_update
        w.put(1, 0); // frame_size_override_flag
        w.put(7, 20); // order_hint
        w.put(8, 0xff); // refresh_frame_flags
        for hint in ref_order_hints {
            w.put(7, u64::from(hint)); // ref_order_hint[i]
        }
        put_refs(&mut w);
        w.put(1, 0); // render_and_frame_size_different
        w.put(1, 0); // allow_high_precision_mv
        w.put(1, 0); // is_filter_switchable
        w.put(2, 2); // interpolation_filter
        w.put(1, 0); // is_motion_mode_switchable
        w.put(1, 1); // disable_frame_end_update_cdf
        put_quant_to_tx(&mut w, (1, 0));
        w.put(1, 1); // reference_select
        w.put(1, 1); // skip_mode_present
        w.put(1, 0); // reduced_tx_set
        w.put(7, 0); // is_global
        w
    }

    #[test]
    fn error_resilient_inter_frame_refreshing_every_slot() {
        let s = inter_seq();
        let mut refs = filled(&s, HINTS);
        let w = error_resilient_inter(HINTS);
        assert_eq!(w.n, 149);
        let h = parse_all(w, &s, &mut refs).unwrap();
        assert_eq!((h.frame_type, h.refresh_frame_flags), (INTER_FRAME, 0xff));
        assert!(h.error_resilient_mode && h.disable_frame_end_update_cdf);
        assert_eq!(h.primary_ref_frame, PRIMARY_REF_NONE);
        assert_eq!((h.frame_width, h.frame_height), (64, 32));
        assert_eq!(h.interpolation_filter, EIGHTTAP_SHARP);
        assert!(!h.allow_high_precision_mv && !h.is_motion_mode_switchable);
        // No reference is after the frame: the two nearest before it, hints 16 and 15.
        assert!(h.reference_select && h.skip_mode_present);
        assert_eq!(h.skip_mode_frame, [ALTREF2_FRAME, ALTREF_FRAME]);
        assert_eq!(h.ref_frame_sign_bias, [false; 8]);
    }

    #[test]
    fn ref_order_hint_empties_a_slot_with_another_hint() {
        let s = inter_seq();
        // Slot 7 is no reference, slot 6 is one.
        let mut refs = filled(&s, HINTS);
        let mut coded = HINTS;
        coded[7] = 99;
        let h = parse_all(error_resilient_inter(coded), &s, &mut refs);
        assert!(h.is_ok());
        let valid: Vec<bool> = refs.slots.iter().map(|slot| slot.ref_valid).collect();
        assert_eq!(valid, [true, true, true, true, true, true, true, false]);
        coded[6] = 99;
        assert_eq!(
            parse_all(error_resilient_inter(coded), &s, &mut refs),
            Err(Error::Invalid("reference to an empty or invalid slot"))
        );
    }

    /// A plain `INTER_FRAME` of `inter_seq()` at the sequence size.
    fn plain_inter(s: &SequenceHeader, primary_ref_frame: usize) -> BitWriter {
        let mut w = BitWriter::default();
        put_inter_start(&mut w, s, false, primary_ref_frame);
        put_refs(&mut w);
        w.put(1, 0); // render_and_frame_size_different
        put_mv_params(&mut w);
        put_quant_to_tx(&mut w, (1, 0));
        put_inter_end(&mut w);
        w
    }

    #[test]
    fn inter_header_ends_at_the_exact_bit() {
        let s = inter_seq();
        // Slots 4 to 6 (BWDREF, ALTREF2 and ALTREF) are after the frame.
        let mut refs = filled(&s, [10, 11, 12, 13, 24, 25, 26, 17]);
        let h = parse_all(plain_inter(&s, 7), &s, &mut refs).unwrap();
        assert_eq!((h.frame_type, h.refresh_frame_flags), (INTER_FRAME, 0));
        assert!(h.show_frame && h.showable_frame && !h.error_resilient_mode);
        assert!(!h.force_integer_mv && h.allow_high_precision_mv);
        assert_eq!(h.interpolation_filter, SWITCHABLE);
        assert!(h.use_ref_frame_mvs && h.allow_warped_motion);
        assert!(!h.is_motion_mode_switchable && !h.reference_select && !h.skip_mode_present);
        assert_eq!(h.order_hints, [0, 10, 11, 12, 13, 24, 25, 26]);
        let bias = [false, false, false, false, false, true, true, true];
        assert_eq!(h.ref_frame_sign_bias, bias);
    }

    #[test]
    fn force_integer_mv_has_three_sources() {
        // seq_force_screen_content_tools, seq_force_integer_mv, the coded bit, force_integer_mv
        let select = SELECT_INTEGER_MV as u8;
        for (tools, seq_force, coded, want) in [
            (1, select, Some(1), true),
            (1, select, Some(0), false),
            (1, 1, None, true),
            (1, 0, None, false),
            (0, select, None, false),
        ] {
            let mut s = inter_seq();
            s.seq_force_screen_content_tools = tools;
            s.seq_force_integer_mv = seq_force;
            let mut w = BitWriter::default();
            w.put(1, 0); // show_existing_frame
            w.put(2, 1); // frame_type
            w.put(1, 1); // show_frame
            w.put(1, 0); // error_resilient_mode
            w.put(1, 0); // disable_cdf_update
            if let Some(bit) = coded {
                w.put(1, bit); // force_integer_mv
            }
            w.put(1, 0); // frame_size_override_flag
            w.put(7, 20); // order_hint
            w.put(3, 7); // primary_ref_frame
            w.put(8, 0); // refresh_frame_flags
            put_refs(&mut w);
            w.put(1, 0); // render_and_frame_size_different
            if !want {
                w.put(1, 1); // allow_high_precision_mv
            }
            w.put(1, 0); // is_filter_switchable
            w.put(2, 3); // interpolation_filter
            w.put(1, 1); // is_motion_mode_switchable
            w.put(1, 0); // use_ref_frame_mvs
            w.put(1, 0); // disable_frame_end_update_cdf
            put_quant_to_tx(&mut w, (1, 0));
            put_inter_end(&mut w);
            let h = parse_all(w, &s, &mut filled(&s, HINTS)).unwrap();
            assert_eq!(h.force_integer_mv, want);
            assert_eq!(h.allow_high_precision_mv, !want);
            assert_eq!(h.interpolation_filter, BILINEAR);
            assert!(h.is_motion_mode_switchable && !h.use_ref_frame_mvs);
        }
    }

    #[test]
    fn references_must_be_usable() {
        let s = inter_seq();
        let invalid = |message: &'static str, change: fn(&mut RefInfo)| {
            let mut refs = filled(&s, HINTS);
            change(&mut refs.slots[3]);
            assert_eq!(
                parse_all(plain_inter(&s, 7), &s, &mut refs),
                Err(Error::Invalid(message))
            );
        };
        invalid("reference to an empty or invalid slot", |slot| {
            slot.ref_valid = false;
        });
        invalid("reference of another sample format", |slot| {
            slot.ref_bit_depth = 10;
        });
        invalid("reference of another sample format", |slot| {
            slot.ref_subsampling_y = 0;
        });
        // 6.8.6: at most twice as large, at most 16 times as small.
        let scale = "reference size outside the scale limits";
        invalid(scale, |slot| slot.ref_upscaled_width = 129);
        invalid(scale, |slot| slot.ref_frame_height = 65);
        invalid(scale, |slot| slot.ref_upscaled_width = 3);
        invalid(scale, |slot| slot.ref_frame_height = 1);
        for (width, height) in [(128, 64), (4, 2)] {
            let mut refs = filled(&s, HINTS);
            refs.slots[3].ref_upscaled_width = width;
            refs.slots[3].ref_frame_height = height;
            assert!(parse_all(plain_inter(&s, 7), &s, &mut refs).is_ok());
        }
    }

    #[test]
    fn frame_ids_name_the_references() {
        let mut s = inter_seq();
        s.frame_id_numbers_present_flag = true;
        s.delta_frame_id_length_minus_2 = 2; // 4 bits; the ids have 5
        for last_delta in [6, 5] {
            let mut refs = filled(&s, HINTS);
            for (i, slot) in refs.slots.iter_mut().enumerate() {
                slot.ref_frame_id = 19 - i as u32;
            }
            let mut w = BitWriter::default();
            put_inter_start(&mut w, &s, false, 7);
            w.put(1, 0); // frame_refs_short_signaling
            for i in 0..7 {
                w.put(3, i); // ref_frame_idx[i]
                w.put(4, if i == 6 { last_delta } else { i }); // delta_frame_id_minus_1
            }
            w.put(1, 0); // render_and_frame_size_different
            put_mv_params(&mut w);
            put_quant_to_tx(&mut w, (1, 0));
            put_inter_end(&mut w);
            let h = parse_all(w, &s, &mut refs);
            if last_delta == 6 {
                assert_eq!(h.unwrap().current_frame_id, 20);
            } else {
                assert_eq!(h, Err(Error::Invalid("reference with another frame id")));
            }
        }
    }

    #[test]
    fn frame_size_comes_from_a_reference() {
        let mut s = inter_seq();
        s.enable_superres = true;
        let mut refs = filled(&s, HINTS);
        refs.slots[1].ref_upscaled_width = 48;
        refs.slots[1].ref_frame_width = 24; // not used: the size is the upscaled one
        refs.slots[1].ref_frame_height = 24;
        refs.slots[1].ref_render_width = 40;
        refs.slots[1].ref_render_height = 20;
        let mut w = BitWriter::default();
        put_inter_start(&mut w, &s, true, 7);
        put_refs(&mut w);
        w.put(2, 0b01); // found_ref
        w.put(1, 1); // use_superres
        w.put(3, 3); // coded_denom
        put_mv_params(&mut w);
        put_quant_to_tx(&mut w, (1, 0));
        put_inter_end(&mut w);
        let h = parse_all(w, &s, &mut refs).unwrap();
        assert_eq!(
            (h.upscaled_width, h.frame_width, h.frame_height),
            (48, 32, 24)
        );
        assert_eq!((h.render_width, h.render_height), (40, 20));
        assert_eq!((h.mi_cols, h.mi_rows), (8, 6));

        // No reference has the size: it is coded.
        let mut w = BitWriter::default();
        put_inter_start(&mut w, &s, true, 7);
        put_refs(&mut w);
        w.put(7, 0); // found_ref
        w.put(8, 39); // frame_width_minus_1
        w.put(7, 29); // frame_height_minus_1
        w.put(1, 0); // use_superres
        w.put(1, 1); // render_and_frame_size_different
        w.put(16, 9); // render_width_minus_1
        w.put(16, 8); // render_height_minus_1
        put_mv_params(&mut w);
        put_quant_to_tx(&mut w, (1, 0));
        put_inter_end(&mut w);
        let h = parse_all(w, &s, &mut refs).unwrap();
        assert_eq!(
            (h.upscaled_width, h.frame_width, h.frame_height),
            (40, 40, 30)
        );
        assert_eq!((h.render_width, h.render_height), (10, 9));
    }

    #[test]
    fn global_motion_starts_from_prev_gm_params() {
        let s = inter_seq();
        let mut refs = filled(&s, HINTS);
        let prev = &mut refs.slots[2];
        prev.saved_loop_filter_ref_deltas = [1, 2, 3, 4, 5, 6, 7, 8];
        prev.saved_loop_filter_mode_deltas = [9, -9];
        prev.saved_feature_enabled[1][SEG_LVL_ALT_Q] = true;
        prev.saved_feature_data[1][SEG_LVL_ALT_Q] = -5;
        prev.saved_gm_params[LAST_FRAME][3] = 200;
        // primary_ref_frame 2 is reference LAST3_FRAME, in slot 2.
        let inter = |primary_ref_frame, segmentation| {
            let mut w = BitWriter::default();
            put_inter_start(&mut w, &s, false, primary_ref_frame);
            put_refs(&mut w);
            w.put(1, 0); // render_and_frame_size_different
            put_mv_params(&mut w);
            put_quant_to_tx(&mut w, segmentation);
            w.put(1, 0); // reference_select
            w.put(1, 0); // allow_warped_motion
            w.put(1, 0); // reduced_tx_set
            w.put(2, 0b11); // is_global, is_rot_zoom of LAST_FRAME
            for _ in 0..4 {
                w.put(4, 0); // gm_params 2, 3, 0 and 1 equal to the previous ones
            }
            w.put(6, 0); // is_global of the others
            w
        };
        // segmentation_enabled, update_map, temporal_update, no update_data.
        let h = parse_all(inter(2, (4, 0b1110)), &s, &mut refs).unwrap();
        assert_eq!(h.primary_ref_frame, 2);
        assert_eq!(h.loop_filter_ref_deltas, [1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(h.loop_filter_mode_deltas, [9, -9]);
        assert!(h.segmentation_update_map && h.segmentation_temporal_update);
        assert!(!h.segmentation_update_data);
        assert!(h.feature_enabled[1][SEG_LVL_ALT_Q]);
        assert_eq!(h.feature_data[1][SEG_LVL_ALT_Q], -5);
        assert_eq!(h.last_active_seg_id, 1);
        assert_eq!(h.gm_type[LAST_FRAME], ROTZOOM);
        let one = 1 << WARPEDMODEL_PREC_BITS;
        assert_eq!(h.gm_params[LAST_FRAME], [0, 0, one, 200, -200, one]);
        assert_eq!(h.gm_params[LAST2_FRAME], GM_IDENTITY);

        // segmentation_enabled, no update_map (so no temporal_update), no update_data.
        let h = parse_all(inter(2, (3, 0b100)), &s, &mut refs).unwrap();
        assert!(h.segmentation_enabled && !h.segmentation_update_map);
        assert!(!h.segmentation_temporal_update);
        // Without segmentation the features are cleared (5.9.14).
        let h = parse_all(inter(2, (1, 0)), &s, &mut refs).unwrap();
        assert!(!h.feature_enabled[1][SEG_LVL_ALT_Q]);
        assert_eq!(h.feature_data[1][SEG_LVL_ALT_Q], 0);
        // With PRIMARY_REF_NONE everything starts from the defaults.
        let h = parse_all(inter(7, (1, 0)), &s, &mut refs).unwrap();
        assert_eq!(h.loop_filter_ref_deltas, DEFAULT_LOOP_FILTER_REF_DELTAS);
        assert_eq!(h.loop_filter_mode_deltas, [0, 0]);
        assert_eq!(h.gm_params[LAST_FRAME], GM_IDENTITY);
    }

    #[test]
    fn film_grain_of_a_reference() {
        let mut s = inter_seq();
        s.film_grain_params_present = true;
        let mut refs = filled(&s, HINTS);
        refs.slots[4].saved_film_grain = FilmGrainParams {
            apply_grain: true,
            grain_seed: 1,
            update_grain: true,
            grain_scaling_minus_8: 3,
            ..FilmGrainParams::default()
        };
        let inter = |idx| {
            let mut w = plain_inter(&s, 7);
            w.put(1, 1); // apply_grain
            w.put(16, 0x1234); // grain_seed
            w.put(1, 0); // update_grain
            w.put(3, idx); // film_grain_params_ref_idx
            w
        };
        let h = parse_all(inter(4), &s, &mut refs).unwrap();
        let want = FilmGrainParams {
            grain_seed: 0x1234,
            ..refs.slots[4].saved_film_grain
        };
        assert_eq!(h.film_grain, want);
        assert_eq!(
            parse_all(inter(7), &s, &mut refs),
            Err(Error::Invalid("film grain of a slot that is no reference"))
        );
    }

    #[test]
    fn film_grain_of_a_switch_frame_is_always_coded() {
        let mut s = inter_seq();
        s.film_grain_params_present = true;
        let mut w = switch_frame();
        w.put(1, 1); // apply_grain
        w.put(16, 0x1234); // grain_seed; update_grain is implied
        w.put(4, 0); // num_y_points
        w.put(1, 0); // chroma_scaling_from_luma
        w.put(2, 3); // grain_scaling_minus_8
        w.put(2, 0); // ar_coeff_lag
        w.put(2, 1); // ar_coeff_shift_minus_6
        w.put(2, 2); // grain_scale_shift
        w.put(1, 1); // overlap_flag
        w.put(1, 0); // clip_to_restricted_range
        let h = parse_all(w, &s, &mut filled(&s, HINTS)).unwrap();
        let want = FilmGrainParams {
            apply_grain: true,
            grain_seed: 0x1234,
            update_grain: true,
            grain_scaling_minus_8: 3,
            ar_coeff_shift_minus_6: 1,
            grain_scale_shift: 2,
            overlap_flag: true,
            ..FilmGrainParams::default()
        };
        assert_eq!(h.film_grain, want);
    }

    #[test]
    fn film_grain_is_not_coded_for_a_frame_that_is_never_shown() {
        let mut s = inter_seq();
        s.film_grain_params_present = true;
        for showable in [false, true] {
            let mut w = BitWriter::default();
            w.put(1, 0); // show_existing_frame
            w.put(2, 1); // frame_type
            w.put(1, 0); // show_frame
            w.put(1, u64::from(showable)); // showable_frame
            w.put(1, 0); // error_resilient_mode
            w.put(1, 0); // disable_cdf_update
            w.put(1, 0); // frame_size_override_flag
            w.put(7, 20); // order_hint
            w.put(3, 7); // primary_ref_frame
            w.put(8, 1); // refresh_frame_flags
            put_refs(&mut w);
            w.put(1, 0); // render_and_frame_size_different
            put_mv_params(&mut w);
            put_quant_to_tx(&mut w, (1, 0));
            put_inter_end(&mut w);
            if showable {
                w.put(1, 0); // apply_grain
            }
            let h = parse_all(w, &s, &mut filled(&s, HINTS)).unwrap();
            assert_eq!((h.show_frame, h.showable_frame), (false, showable));
            assert_eq!(h.film_grain, FilmGrainParams::default());
        }
    }

    #[test]
    fn relative_dist_wraps() {
        let mut s = inter_seq();
        assert_eq!(get_relative_dist(&s, 3, 1), 2);
        assert_eq!(get_relative_dist(&s, 1, 3), -2);
        assert_eq!(get_relative_dist(&s, 1, 127), 2);
        assert_eq!(get_relative_dist(&s, 127, 1), -2);
        assert_eq!(get_relative_dist(&s, 64, 0), -64);
        s.enable_order_hint = false;
        assert_eq!(get_relative_dist(&s, 3, 1), 0);
    }

    #[test]
    fn set_frame_refs_fills_the_references() {
        let s = inter_seq();
        // `ref_frame_idx` with LAST in slot 0.
        let idx = |order_hint, hints, gold_frame_idx| {
            let mut h = FrameHeader {
                order_hint,
                ..FrameHeader::default()
            };
            h.set_frame_refs(&s, &filled(&s, hints), 0, gold_frame_idx)
                .unwrap();
            h.ref_frame_idx
        };
        // Backward references: the latest is ALTREF, the earliest BWDREF.
        assert_eq!(
            idx(20, [18, 16, 14, 12, 22, 24, 28, 10], 1),
            [0, 2, 3, 1, 4, 5, 6]
        );
        // Only forward references: the latest first.
        assert_eq!(
            idx(20, [18, 16, 14, 12, 10, 8, 6, 4], 1),
            [0, 2, 3, 1, 4, 5, 6]
        );
        // Equal hints: the last slot of the latest, the first of the earliest.
        assert_eq!(
            idx(20, [18, 16, 22, 22, 22, 12, 12, 12], 1),
            [0, 7, 6, 1, 2, 3, 4]
        );
        // Too few forward references: the earliest slot fills up.
        assert_eq!(
            idx(20, [18, 22, 23, 24, 25, 26, 27, 28], 0),
            [0, 0, 0, 0, 1, 2, 7]
        );
        // The hints wrap: 122 to 126 are before 2.
        assert_eq!(
            idx(2, [126, 125, 124, 123, 4, 5, 6, 122], 1),
            [0, 2, 3, 1, 4, 5, 6]
        );
        // LAST and GOLDEN must be before the frame.
        let refs = filled(&s, [18, 20, 14, 12, 22, 24, 28, 10]);
        let mut h = FrameHeader {
            order_hint: 20,
            ..FrameHeader::default()
        };
        for (last, gold) in [(1, 0), (0, 1), (0, 4)] {
            assert!(h.set_frame_refs(&s, &refs, last, gold).is_err());
        }
    }

    #[test]
    fn short_signaling_matches_the_worked_case() {
        let s = inter_seq();
        let mut refs = filled(&s, [18, 16, 14, 12, 22, 24, 28, 10]);
        let mut w = BitWriter::default();
        put_inter_start(&mut w, &s, false, 7);
        w.put(1, 1); // frame_refs_short_signaling
        w.put(3, 0); // last_frame_idx
        w.put(3, 1); // gold_frame_idx
        w.put(1, 0); // render_and_frame_size_different
        put_mv_params(&mut w);
        put_quant_to_tx(&mut w, (1, 0));
        put_inter_end(&mut w);
        let h = parse_all(w, &s, &mut refs).unwrap();
        assert_eq!(h.ref_frame_idx, [0, 2, 3, 1, 4, 5, 6]);
        assert_eq!(h.order_hints, [0, 18, 14, 12, 16, 22, 24, 28]);
    }

    #[test]
    fn short_signaling_with_frame_ids() {
        let mut s = inter_seq();
        s.frame_id_numbers_present_flag = true;
        s.delta_frame_id_length_minus_2 = 2; // 4 bits; the ids have 5
        let mut refs = filled(&s, [18, 16, 14, 12, 22, 24, 28, 10]);
        for (i, slot) in refs.slots.iter_mut().enumerate() {
            slot.ref_frame_id = 19 - i as u32;
        }
        let mut w = BitWriter::default();
        put_inter_start(&mut w, &s, false, 7);
        w.put(1, 1); // frame_refs_short_signaling
        w.put(3, 0); // last_frame_idx
        w.put(3, 1); // gold_frame_idx
        for slot in [0, 2, 3, 1, 4, 5, 6] {
            w.put(4, slot); // delta_frame_id_minus_1 of the slot derived for reference i
        }
        w.put(1, 0); // render_and_frame_size_different
        put_mv_params(&mut w);
        put_quant_to_tx(&mut w, (1, 0));
        put_inter_end(&mut w);
        let h = parse_all(w, &s, &mut refs).unwrap();
        assert_eq!(h.ref_frame_idx, [0, 2, 3, 1, 4, 5, 6]);
    }

    #[test]
    fn skip_mode_takes_the_nearest_references() {
        let s = inter_seq();
        // `SkipModeFrame` when skip_mode_present is coded, for the hints of LAST to ALTREF.
        let skip_mode = |s: &SequenceHeader, reference_select: bool, hints: [u32; 7]| {
            let mut h = FrameHeader {
                order_hint: 20,
                reference_select,
                ..FrameHeader::default()
            };
            h.order_hints[LAST_FRAME..].copy_from_slice(&hints);
            let mut r = BitReader::new(&[0x80]);
            h.skip_mode_params(&mut r, s).unwrap();
            assert_eq!(r.get_position(), usize::from(h.skip_mode_present));
            h.skip_mode_present.then_some(h.skip_mode_frame)
        };
        // The nearest before and the nearest after the frame.
        let both = [18, 16, 14, 12, 22, 24, 28];
        assert_eq!(skip_mode(&s, true, both), Some([LAST_FRAME, BWDREF_FRAME]));
        let after_first = [22, 16, 14, 18, 12, 24, 28];
        let want = Some([LAST_FRAME, GOLDEN_FRAME]);
        assert_eq!(skip_mode(&s, true, after_first), want);
        // None after it: the two nearest before it.
        let forward = [12, 16, 18, 14, 10, 8, 18];
        let want = Some([LAST2_FRAME, LAST3_FRAME]);
        assert_eq!(skip_mode(&s, true, forward), want);
        // One hint only, nothing before the frame, or no compound reference.
        assert_eq!(skip_mode(&s, true, [18; 7]), None);
        assert_eq!(skip_mode(&s, true, [22; 7]), None);
        assert_eq!(skip_mode(&s, false, both), None);
        let mut no_hints = s.clone();
        no_hints.enable_order_hint = false;
        assert_eq!(skip_mode(&no_hints, true, both), None);
    }

    /// The value `read` gives for the `bits` low bits of `value`, all of them read.
    fn read_bits<T>(
        bits: u32,
        value: u64,
        read: impl Fn(&mut BitReader<'_>) -> Result<T, Error>,
    ) -> T {
        let mut w = BitWriter::default();
        w.put(bits, value);
        let mut r = BitReader::new(&w.bytes);
        let x = read(&mut r).unwrap();
        assert_eq!(r.get_position(), bits as usize);
        x
    }

    #[test]
    fn subexp_values() {
        let subexp = |n, bits, value| read_bits(bits, value, |r| decode_subexp(r, n));
        // subexp_more_bits 0, then 3 bits; twice 3 bits, then 4.
        assert_eq!(subexp(8193, 4, 0b0101), 5);
        assert_eq!(subexp(8193, 5, 0b10011), 11);
        assert_eq!(subexp(8193, 7, 0b1101001), 25);
        // subexp_final_bits: ns(10) at once, and ns(22) after one more bit.
        assert_eq!(subexp(10, 3, 0b010), 2);
        assert_eq!(subexp(10, 4, 0b1111), 9);
        assert_eq!(subexp(30, 5, 0b10011), 11);
    }

    #[test]
    fn recentered_values() {
        let got = [0, 1, 2, 19, 20, 21].map(|v| inverse_recenter(10, v));
        assert_eq!(got, [10, 9, 11, 0, 20, 21]);
        assert_eq!(inverse_recenter(0, 0), 0);
        assert_eq!(inverse_recenter(0, 1), 1);
    }

    #[test]
    fn global_parameters_are_relative_to_the_reference() {
        // 0, 1 and 2 are the reference, one step below and one step above; the order turns when
        // the reference is above the middle of the range.
        let param = |gm_type, hp, idx: usize, prev: i32, coded: u64| {
            let mut gm = GM_IDENTITY;
            gm[idx] = prev;
            read_bits(4, coded, |r| read_global_param(r, gm_type, hp, &gm, idx))
        };
        let alpha = |prev| [0, 1, 2].map(|coded| param(ROTZOOM, true, 3, prev, coded));
        assert_eq!(alpha(0), [0, -2, 2]);
        assert_eq!(alpha(200), [200, 202, 198]);
        assert_eq!(alpha(-200), [-200, -202, -198]);
        // Diagonal parameters are coded less 1 << WARPEDMODEL_PREC_BITS.
        let diagonal = [0, 1, 2].map(|coded| param(AFFINE, true, 5, 65536, coded));
        assert_eq!(diagonal, [65536, 65534, 65538]);
        // Translations: 6 bits after the point, or 3 and 2 in a TRANSLATION model.
        assert_eq!(param(ROTZOOM, false, 0, 0, 2), 1 << 10);
        assert_eq!(param(TRANSLATION, true, 1, 0, 2), 1 << 13);
        assert_eq!(param(TRANSLATION, false, 1, 0, 2), 1 << 14);
        // The largest alpha parameter: ten times subexp_more_bits 1, then ns(4097) of 4096.
        let read = |r: &mut BitReader<'_>| read_global_param(r, ROTZOOM, true, &GM_IDENTITY, 3);
        assert_eq!(read_bits(23, (1 << 23) - 1, read), 4096 << 1);
    }

    #[test]
    fn global_motion_models() {
        let mut w = BitWriter::default();
        w.put(1, 0); // LAST: IDENTITY
        w.put(2, 0b11); // LAST2: is_global, is_rot_zoom
        w.put(8, 0x12); // gm_params 2 and 3
        w.put(8, 0x43); // gm_params 0 and 1
        w.put(3, 0b101); // LAST3: is_global, no is_rot_zoom, is_translation
        w.put(8, 0x21); // gm_params 0 and 1
        w.put(3, 0b100); // GOLDEN: is_global, neither of the two
        w.put(8, 0x12); // gm_params 2 and 3
        w.put(8, 0x21); // gm_params 4 and 5
        w.put(8, 0x02); // gm_params 0 and 1
        w.put(3, 0); // BWDREF, ALTREF2, ALTREF: IDENTITY
        let mut h = FrameHeader {
            allow_high_precision_mv: true,
            ..FrameHeader::default()
        };
        let mut r = BitReader::new(&w.bytes);
        h.global_motion_params(&mut r, &[GM_IDENTITY; 8]).unwrap();
        assert_eq!(r.get_position(), w.n);
        let (id, rz, tr, af) = (IDENTITY, ROTZOOM, TRANSLATION, AFFINE);
        assert_eq!(h.gm_type, [id, id, rz, tr, af, id, id, id]);
        assert_eq!(h.gm_params[1], GM_IDENTITY);
        assert_eq!(h.gm_params[2], [2048, -2048, 65534, 2, -2, 65534]);
        assert_eq!(h.gm_params[3], [8192, -8192, 65536, 0, 0, 65536]);
        assert_eq!(h.gm_params[4], [0, 1024, 65534, 2, 2, 65534]);
    }

    #[test]
    fn show_existing_frame_needs_a_showable_slot() {
        let mut s = seq(false);
        s.reduced_still_picture_header = false;
        let mut w = BitWriter::default();
        w.put(1, 1); // show_existing_frame
        w.put(3, 2); // frame_to_show_map_idx
        let mut refs = RefState::default();
        let mut r = BitReader::new(&w.bytes);
        assert!(FrameHeader::parse(&mut r, &s, &mut refs, 0, 0).is_err());
        refs.slots[2].ref_valid = true;
        refs.slots[2].ref_showable_frame = true;
        refs.slots[2].ref_frame_type = KEY_FRAME;
        let mut r = BitReader::new(&w.bytes);
        let h = FrameHeader::parse(&mut r, &s, &mut refs, 0, 0).unwrap();
        assert!(h.show_existing_frame);
        assert_eq!(h.frame_to_show_map_idx, 2);
        assert_eq!(h.refresh_frame_flags, 0xff);
    }

    #[test]
    fn show_existing_frame_names_the_frame_id() {
        let mut s = inter_seq();
        s.frame_id_numbers_present_flag = true;
        s.delta_frame_id_length_minus_2 = 2; // the ids have 5 bits
        let mut refs = filled(&s, HINTS);
        refs.slots[2].ref_showable_frame = true;
        refs.slots[2].ref_frame_id = 19;
        let mut show = |display_frame_id| {
            let mut w = BitWriter::default();
            w.put(1, 1); // show_existing_frame
            w.put(3, 2); // frame_to_show_map_idx
            w.put(5, display_frame_id);
            parse_all(w, &s, &mut refs)
        };
        assert!(show(19).is_ok());
        assert_eq!(
            show(18),
            Err(Error::Invalid("show_existing_frame with another frame id"))
        );
    }

    #[test]
    fn a_key_frame_is_shown_through_show_existing_frame_once() {
        let mut s = seq(false);
        s.reduced_still_picture_header = false;
        let mut w = BitWriter::default();
        w.put(1, 1); // show_existing_frame
        w.put(3, 2); // frame_to_show_map_idx
        let mut refs = RefState::default();
        refs.slots[2].ref_valid = true;
        refs.slots[2].ref_showable_frame = true;
        refs.slots[2].ref_frame_type = KEY_FRAME;
        let mut r = BitReader::new(&w.bytes);
        assert!(FrameHeader::parse(&mut r, &s, &mut refs, 0, 0).is_ok());
        refs.refresh_all_from(2);
        assert!(refs.slots.iter().all(|slot| !slot.ref_showable_frame));
        let mut r = BitReader::new(&w.bytes);
        assert!(FrameHeader::parse(&mut r, &s, &mut refs, 0, 0).is_err());
    }

    #[test]
    fn qindex_follows_the_segment_feature() {
        let mut h = FrameHeader {
            base_q_idx: 50,
            ..FrameHeader::default()
        };
        assert_eq!(h.get_qindex(true, 3, 99), 50);
        h.delta_q_present = true;
        assert_eq!(h.get_qindex(false, 3, 99), 99);
        h.segmentation_enabled = true;
        h.feature_enabled[3][SEG_LVL_ALT_Q] = true;
        h.feature_data[3][SEG_LVL_ALT_Q] = -255;
        assert_eq!(h.get_qindex(true, 3, 99), 0);
        assert_eq!(h.get_qindex(false, 3, 99), 0);
        h.feature_data[3][SEG_LVL_ALT_Q] = 10;
        assert_eq!(h.get_qindex(false, 3, 99), 109);
    }
}
