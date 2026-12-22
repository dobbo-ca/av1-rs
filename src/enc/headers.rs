//! The sequence header (spec 5.5), the frame header (spec 5.9) and the `av1C` bytes the encoder
//! writes: the field order mirrors `crate::seq` and `crate::header`.

use super::Layout;
use super::bitwriter::BitWriter;
use crate::ColorInfo;
use crate::consts::*;
use crate::error::Error;
use crate::header::tile_log2;

/// What the sequence header and `av1C` are made from.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SeqParams {
    pub width: u32,
    pub height: u32,
    /// 8 or 10.
    pub bit_depth: u8,
    pub layout: Layout,
    pub color: ColorInfo,
    pub still_picture: bool,
    /// The `seq_level_idx` to write (`seq_tier` 0); `None`: [`level_for`] of the size.
    pub level: Option<u8>,
    /// `enable_order_hint` with `OrderHintBits` [`ORDER_HINT_BITS`] (a video stream); needs
    /// `still_picture` false.
    pub order_hints: bool,
    /// `enable_ref_frame_mvs`; needs [`SeqParams::order_hints`].
    pub ref_frame_mvs: bool,
}

/// `OrderHintBits` of a sequence with [`SeqParams::order_hints`].
pub(crate) const ORDER_HINT_BITS: u32 = 7;

/// Uniform tile spacing, as the two `increment_tile_*_log2` runs of spec 5.9.15.
#[derive(Debug, Clone, Copy)]
pub(crate) struct TileLayout {
    pub cols_log2: u8,
    pub rows_log2: u8,
}

/// What the frame header carries.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FrameParams {
    pub base_q_idx: u8,
    pub delta_q_u_dc: i8,
    pub delta_q_u_ac: i8,
    /// `loop_filter_level[0..4]`; the last two are coded only for 3 planes and a nonzero
    /// `loop_filter_level[0]` or `[1]`.
    pub loop_filter_level: [u8; 4],
    pub loop_filter_sharpness: u8,
    pub cdef_damping_minus_3: u8,
    /// 0 to 3; `1 << cdef_bits` entries of `cdef_y` and `cdef_uv` are coded.
    pub cdef_bits: u8,
    /// Per entry `(pri_strength << 2) | sec_strength` with the coded `sec_strength` (0 to 3, 3
    /// meaning 4).
    pub cdef_y: [u8; 8],
    pub cdef_uv: [u8; 8],
    pub tiles: TileLayout,
    /// `order_hint`, coded when the sequence has [`SeqParams::order_hints`]; below 128.
    pub order_hint: u8,
    /// `None`: a `KEY_FRAME`. `Some((refresh_frame_flags, ref_frame_idx))`: an `INTER_FRAME`
    /// (full sequence header only), each `ref_frame_idx` below 8.
    pub inter: Option<(u8, [u8; REFS_PER_FRAME])>,
    /// An inter frame's `reference_select`.
    pub reference_select: bool,
    /// `skip_mode_present`, coded only where `skipModeAllowed` is 1
    /// ([`crate::header::skip_mode_frames`], which the caller computes): `None` where it is not.
    pub skip_mode_present: Option<bool>,
    /// An inter frame's `is_filter_switchable` (`interpolation_filter` `SWITCHABLE`); without
    /// it the frame codes `EIGHTTAP`.
    pub switchable: bool,
    /// An inter frame's `primary_ref_frame` is 0 (`LAST_FRAME`: its CDFs are those LAST
    /// saved), not `PRIMARY_REF_NONE`.
    pub load_last_cdfs: bool,
    /// `disable_frame_end_update_cdf` is 0 (full sequence header only): the frame saves the
    /// exit CDFs of tile `context_update_tile_id`.
    pub end_update_cdf: bool,
    /// An inter frame's `use_ref_frame_mvs` (coded only with [`SeqParams::ref_frame_mvs`]).
    pub use_ref_frame_mvs: bool,
    /// `show_frame`. 0 (a hidden frame) needs an inter frame; it is coded with
    /// `showable_frame` 1, so a later `show_existing_frame` can show it.
    pub show_frame: bool,
}

/// The colour rules of `color_config()` (spec 5.5.2): the identity matrix needs 4:4:4,
/// BT.709 + sRGB + identity (which implies full range and is not coded) also needs
/// `color_range`, and `chroma_sample_position` is at most 2.
pub(crate) fn check_color(layout: Layout, c: &ColorInfo) -> Result<(), Error> {
    if c.chroma_sample_position > CSP_COLOCATED {
        return Err(Error::InvalidInput("chroma_sample_position above 2"));
    }
    if c.matrix_coefficients == MC_IDENTITY && layout != Layout::Yuv444 {
        return Err(Error::InvalidInput("identity matrix needs 4:4:4"));
    }
    if c.color_primaries == CP_BT_709
        && c.transfer_characteristics == TC_SRGB
        && c.matrix_coefficients == MC_IDENTITY
        && !c.color_range
    {
        return Err(Error::InvalidInput("(1, 13, 0) needs full range"));
    }
    Ok(())
}

/// One level of spec Annex A table A.1: `(seq_level_idx, MaxPicSize,
/// MaxHSize, MaxVSize, MaxTiles, MaxTileCols, MaxDisplayRate, MaxDecodeRate, MaxHeaderRate)`,
/// with `seq_level_idx` `(major - 2) * 4 + minor`. The rates (samples or headers per second)
/// equal libaom's `av1_level_defs` (`av1/encoder/level.c`) and ffmpeg's
/// `libavcodec/av1_levels.c`.
type LevelRow = (u8, u64, u32, u32, u32, u32, u64, u64, u32);

/// The defined levels, 2.0 to 6.3.
#[rustfmt::skip]
const LEVELS: [LevelRow; 14] = [
    (0, 147_456, 2048, 1152, 8, 4, 4_423_680, 5_529_600, 150),
    (1, 278_784, 2816, 1584, 8, 4, 8_363_520, 10_454_400, 150),
    (4, 665_856, 4352, 2448, 16, 6, 19_975_680, 24_969_600, 150),
    (5, 1_065_024, 5504, 3096, 16, 6, 31_950_720, 39_938_400, 150),
    (8, 2_359_296, 6144, 3456, 32, 8, 70_778_880, 77_856_768, 300),
    (9, 2_359_296, 6144, 3456, 32, 8, 141_557_760, 155_713_536, 300),
    (12, 8_912_896, 8192, 4352, 64, 8, 267_386_880, 273_715_200, 300),
    (13, 8_912_896, 8192, 4352, 64, 8, 534_773_760, 547_430_400, 300),
    (14, 8_912_896, 8192, 4352, 64, 8, 1_069_547_520, 1_094_860_800, 300),
    (15, 8_912_896, 8192, 4352, 64, 8, 1_069_547_520, 1_176_502_272, 300),
    (16, 35_651_584, 16384, 8704, 128, 16, 1_069_547_520, 1_176_502_272, 300),
    (17, 35_651_584, 16384, 8704, 128, 16, 2_139_095_040, 2_189_721_600, 300),
    (18, 35_651_584, 16384, 8704, 128, 16, 4_278_190_080, 4_379_443_200, 300),
    (19, 35_651_584, 16384, 8704, 128, 16, 4_278_190_080, 4_706_009_088, 300),
];

/// The lowest defined level whose `MaxPicSize`, `MaxHSize` and `MaxVSize` hold, as
/// `seq_level_idx`; 31 (no limit) above level 6.3.
pub(crate) fn level_for(width: u32, height: u32) -> u8 {
    let pic = u64::from(width) * u64::from(height);
    LEVELS
        .iter()
        .find(|l| pic <= l.1 && width <= l.2 && height <= l.3)
        .map_or(31, |l| l.0)
}

/// `(MaxTiles, MaxTileCols)` of `seq_level_idx` `level`; `None` for 31 (no limit).
fn level_tile_limits(level: u8) -> Option<(u32, u32)> {
    LEVELS.iter().find(|l| l.0 == level).map(|l| (l.4, l.5))
}

/// One direction of a uniform tile layout (spec 5.9.15) over `size` samples: `(tile count,
/// samples of the first tile, samples of the last)`; only the last tile is cropped.
fn tile_span(size: u32, log2: u8) -> (u32, u32, u32) {
    let sb = size.div_ceil(64);
    let side = sb
        .div_ceil(1u32.checked_shl(u32::from(log2)).unwrap_or(u32::MAX))
        .max(1);
    let n = sb.div_ceil(side);
    let first = side.saturating_mul(64).min(size);
    let before_last = n.saturating_sub(1).saturating_mul(side).saturating_mul(64);
    (n, first, size.saturating_sub(before_last))
}

/// The lowest level from 2.0, Main tier, whose Annex A limits hold for a video of `width` x
/// `height` frames (both in 1..=65536) coded with the tile layout `t`, with `ts` ticks per
/// second, `g_min` the smallest presentation gap in ticks (`None` below 2 frames) and `s_max`
/// the most frames in any window `(p - ts, p]` ending on a frame: the checks
/// `crate::choose_level` lists. `TileWidth` is without superres (`SuperresDenom` 8), and
/// `TemporalParallelNum` and `TemporalParallelDen` are taken as 1.
///
/// # Errors
/// `InvalidInput` for `ts` 0 or a layout that fails [`tile_layout_in_spec`]; `LevelLimit` when
/// no level up to 6.3 fits.
pub(crate) fn level_for_rate(
    width: u32,
    height: u32,
    ts: u32,
    g_min: Option<u64>,
    s_max: u32,
    t: TileLayout,
) -> Result<u8, Error> {
    level_for_rate_k(width, height, ts, g_min, s_max, t, 1)
}

/// [`level_for_rate`] for a temporal unit that decodes `k` frames (`k` 1 is one frame per unit;
/// 0 is read as 1): `k` times the decode samples over the smallest gap, the frame headers, the
/// tiles and the tile area per second. The display rate and the minimum presentation interval
/// count shown frames, one per unit, so `k` leaves them as they are.
pub(crate) fn level_for_rate_k(
    width: u32,
    height: u32,
    ts: u32,
    g_min: Option<u64>,
    s_max: u32,
    t: TileLayout,
    k: u32,
) -> Result<u8, Error> {
    if ts == 0 {
        return Err(Error::InvalidInput("timescale 0"));
    }
    if !tile_layout_in_spec(width, height, t) {
        return Err(Error::InvalidInput("tile layout out of range"));
    }
    let pic = u128::from(width) * u128::from(height);
    let k = u128::from(k.max(1));
    // `s` counts decoded frames per second.
    let (ts, s) = (u128::from(ts), u128::from(s_max) * k);
    let (cols, tile_w, last_w) = tile_span(width, t.cols_log2);
    let (rows, tile_h, last_h) = tile_span(height, t.rows_log2);
    let tiles = u128::from(cols) * u128::from(rows);
    let tile_area = u128::from(tile_w) * u128::from(tile_h);
    let tiles_ok = width >= 16
        && height >= 16
        && last_w >= 8
        && last_h >= 8
        && (cols == 1 || tile_w >= 64)
        && u128::from(tile_w) <= MAX_TILE_WIDTH as u128
        && tile_area <= MAX_TILE_AREA as u128
        && tile_area * s <= 588_251_136;
    if !tiles_ok {
        return Err(Error::LevelLimit);
    }
    // Every product below is under 2^105 (u64 gap x 300 x a u32 rate), so u128 holds it.
    LEVELS
        .iter()
        .find(|l| {
            let (max_tiles, display, decode) = (u128::from(l.4), u128::from(l.6), u128::from(l.7));
            let header = u128::from(l.8);
            let gap_ok = g_min.is_none_or(|g| {
                let g = u128::from(g);
                pic * ts <= display * g
                    && pic * ts * k <= decode * g
                    && g * header * display >= ts * decode
            });
            pic <= u128::from(l.1)
                && width <= l.2
                && height <= l.3
                && s <= header
                && gap_ok
                && tiles <= max_tiles
                && cols <= l.5
                && tiles * s <= max_tiles * 120
        })
        .map(|l| l.0)
        .ok_or(Error::LevelLimit)
}

/// The checks every header writer runs first: width and height in 1..=65536 (16-bit
/// `frame_*_minus_1`), bit depth 8 or 10, order hints only in a full header, and
/// [`check_color`].
pub(crate) fn check_seq(p: &SeqParams) -> Result<(), Error> {
    if !(1..=65536).contains(&p.width) || !(1..=65536).contains(&p.height) {
        return Err(Error::InvalidInput("width or height outside 1..=65536"));
    }
    if p.bit_depth != 8 && p.bit_depth != 10 {
        return Err(Error::InvalidInput("bit depth not 8 or 10"));
    }
    if p.order_hints && p.still_picture {
        return Err(Error::InvalidInput("order hints need still_picture false"));
    }
    if p.ref_frame_mvs && !p.order_hints {
        return Err(Error::InvalidInput("ref_frame_mvs needs order hints"));
    }
    check_color(p.layout, &p.color)
}

/// `seq_profile`: 1 for 4:4:4, else 0 (8 and 10 bit).
fn seq_profile(p: &SeqParams) -> u8 {
    u8::from(p.layout == Layout::Yuv444)
}

/// The `seq_level_idx` written for `p`: `p.level`, else [`level_for`] of the size.
fn seq_level(p: &SeqParams) -> u8 {
    p.level.unwrap_or_else(|| level_for(p.width, p.height))
}

/// Bits of `frame_width_minus_1`-style fields: `n` bits to hold `v`, at least 1.
fn bits_for(v: u32) -> u32 {
    (32 - v.leading_zeros()).max(1)
}

/// `color_config()` (spec 5.5.2).
fn color_config(w: &mut BitWriter, p: &SeqParams) {
    let c = &p.color;
    w.f(1, u64::from(p.bit_depth > 8)); // high_bitdepth
    if seq_profile(p) != 1 {
        w.f(1, u64::from(p.layout == Layout::Mono)); // mono_chrome
    }
    let described = !(c.color_primaries == CP_UNSPECIFIED
        && c.transfer_characteristics == TC_UNSPECIFIED
        && c.matrix_coefficients == MC_UNSPECIFIED);
    w.f(1, u64::from(described)); // color_description_present_flag
    if described {
        w.f(8, u64::from(c.color_primaries));
        w.f(8, u64::from(c.transfer_characteristics));
        w.f(8, u64::from(c.matrix_coefficients));
    }
    if p.layout == Layout::Mono {
        w.f(1, u64::from(c.color_range));
        return;
    }
    if !(c.color_primaries == CP_BT_709
        && c.transfer_characteristics == TC_SRGB
        && c.matrix_coefficients == MC_IDENTITY)
    {
        w.f(1, u64::from(c.color_range));
        if p.layout == Layout::Yuv420 {
            w.f(2, u64::from(c.chroma_sample_position));
        }
    }
    w.f(1, 0); // separate_uv_delta_q
}

/// `sequence_header_obu()` (spec 5.5.1) payload, trailing bits included, no OBU header.
///
/// Fails with `InvalidInput` when `p` fails [`check_seq`].
pub(crate) fn sequence_header(p: &SeqParams) -> Result<Vec<u8>, Error> {
    check_seq(p)?;
    let mut w = BitWriter::new();
    let reduced = p.still_picture;
    let level = u64::from(seq_level(p));
    w.f(3, u64::from(seq_profile(p)));
    w.f(1, u64::from(p.still_picture));
    w.f(1, u64::from(reduced)); // reduced_still_picture_header
    if reduced {
        w.f(5, level);
    } else {
        w.f(1, 0); // timing_info_present_flag
        w.f(1, 0); // initial_display_delay_present_flag
        w.f(5, 0); // operating_points_cnt_minus_1
        w.f(12, 0); // operating_point_idc[0]
        w.f(5, level);
        if level > 7 {
            w.f(1, 0); // seq_tier[0]
        }
    }
    let wm1 = p.width.saturating_sub(1);
    let hm1 = p.height.saturating_sub(1);
    w.f(4, u64::from(bits_for(wm1) - 1));
    w.f(4, u64::from(bits_for(hm1) - 1));
    w.f(bits_for(wm1), u64::from(wm1));
    w.f(bits_for(hm1), u64::from(hm1));
    if !reduced {
        w.f(1, 0); // frame_id_numbers_present_flag
    }
    w.f(1, 0); // use_128x128_superblock
    w.f(1, 0); // enable_filter_intra
    w.f(1, 1); // enable_intra_edge_filter
    if !reduced {
        w.f(1, 0); // enable_interintra_compound
        w.f(1, 0); // enable_masked_compound
        w.f(1, 0); // enable_warped_motion
        w.f(1, 0); // enable_dual_filter
        w.f(1, u64::from(p.order_hints)); // enable_order_hint
        if p.order_hints {
            w.f(1, 0); // enable_jnt_comp
            w.f(1, u64::from(p.ref_frame_mvs)); // enable_ref_frame_mvs
        }
        w.f(1, 0); // seq_choose_screen_content_tools
        w.f(1, 0); // seq_force_screen_content_tools
        if p.order_hints {
            w.f(3, u64::from(ORDER_HINT_BITS - 1)); // order_hint_bits_minus_1
        }
    }
    w.f(1, 0); // enable_superres
    w.f(1, 1); // enable_cdef
    w.f(1, 0); // enable_restoration
    color_config(&mut w, p);
    w.f(1, 0); // film_grain_params_present
    w.trailing_bits();
    Ok(w.into_bytes())
}

/// The first four bytes of an `av1C` box (AV1-ISOBMFF 2.3.3): marker and version, profile and
/// level, tier / bit depth / chroma, and no initial presentation delay. Fails as
/// [`sequence_header`].
pub(crate) fn av1c(p: &SeqParams) -> Result<[u8; 4], Error> {
    check_seq(p)?;
    let mono = p.layout == Layout::Mono;
    let sub = u8::from(p.layout != Layout::Yuv444);
    let csp = if p.layout == Layout::Yuv420 {
        p.color.chroma_sample_position & 3
    } else {
        0
    };
    Ok([
        0x81,
        (seq_profile(p) << 5) | seq_level(p),
        (u8::from(p.bit_depth > 8) << 6) | (u8::from(mono) << 4) | (sub << 3) | (sub << 2) | csp,
        0,
    ])
}

/// One `read_delta_q()` (spec 5.9.13) value.
fn delta_q(w: &mut BitWriter, d: i8) {
    if d == 0 {
        w.f(1, 0);
    } else {
        w.f(1, 1);
        w.su(7, i32::from(d));
    }
}

/// The `tile_info()` (spec 5.9.15) bounds for 64x64 superblocks: `(minLog2TileCols,
/// maxLog2TileCols, maxLog2TileRows, minLog2Tiles)`.
fn tile_bounds(width: u32, height: u32) -> (u32, u32, u32, u32) {
    let mi_cols = 2 * (width.saturating_add(7) >> 3) as usize;
    let mi_rows = 2 * (height.saturating_add(7) >> 3) as usize;
    let sb_cols = (mi_cols + 15) >> 4;
    let sb_rows = (mi_rows + 15) >> 4;
    let min_log2_tile_cols = tile_log2(MAX_TILE_WIDTH >> 6, sb_cols);
    let max_log2_tile_cols = tile_log2(1, sb_cols.min(MAX_TILE_COLS));
    let max_log2_tile_rows = tile_log2(1, sb_rows.min(MAX_TILE_ROWS));
    let min_log2_tiles = min_log2_tile_cols.max(tile_log2(
        MAX_TILE_AREA >> 12,
        sb_rows.saturating_mul(sb_cols),
    ));
    (
        min_log2_tile_cols,
        max_log2_tile_cols,
        max_log2_tile_rows,
        min_log2_tiles,
    )
}

/// Whether `t` is within the `TileColsLog2` and `TileRowsLog2` bounds of spec 5.9.15 for a
/// frame of `width` x `height`.
fn tile_layout_in_spec(width: u32, height: u32, t: TileLayout) -> bool {
    let (min_cols, max_cols, max_rows, min_tiles) = tile_bounds(width, height);
    let (cols, rows) = (u32::from(t.cols_log2), u32::from(t.rows_log2));
    (min_cols..=max_cols).contains(&cols)
        && (min_tiles.saturating_sub(cols)..=max_rows).contains(&rows)
}

/// Whether `t` is a layout the decoder ends at exactly for a frame of `width` x `height`
/// (spec 5.9.15), within the MaxTileCols and MaxTiles of the frame's level (Annex A). Both
/// sizes are in 1..=65536 ([`check_seq`]).
pub(crate) fn tile_layout_valid(width: u32, height: u32, t: TileLayout) -> bool {
    if !tile_layout_in_spec(width, height, t) {
        return false;
    }
    let (cols, rows) = (u32::from(t.cols_log2), u32::from(t.rows_log2));
    let Some((max_tiles, max_tile_cols)) = level_tile_limits(level_for(width, height)) else {
        return true;
    };
    // Uniform spacing (spec 5.9.15): tiles of ceil(sb / 2^log2) superblocks, so the count is
    // ceil(sb / that), which can be below 2^log2.
    let count = |sb: u32, log2: u32| {
        let size = (sb + (1 << log2) - 1) >> log2;
        sb.div_ceil(size.max(1))
    };
    let sb_cols = width.div_ceil(64);
    let sb_rows = height.div_ceil(64);
    let tile_cols = count(sb_cols, cols);
    tile_cols <= max_tile_cols && tile_cols * count(sb_rows, rows) <= max_tiles
}

/// The layout with the fewest tiles that spec 5.9.15 allows for a `width` x `height` frame:
/// `minLog2TileCols` columns, then rows up to `minLog2Tiles`.
pub(crate) fn min_tile_layout(width: u32, height: u32) -> TileLayout {
    let (min_cols, _, _, min_tiles) = tile_bounds(width, height);
    // Both are at most 16 (tile_log2 of a superblock count below 2^16).
    TileLayout {
        cols_log2: min_cols as u8,
        rows_log2: min_tiles.saturating_sub(min_cols) as u8,
    }
}

/// Most 64x64 superblocks in a tile of [`tile_layout`] and [`video_tile_layout`]: 1 MP of luma
/// (`1 << 20` samples).
const TILE_SBS: u32 = 256;

/// The tile layout of a `width` x `height` frame (both in 1..=65536): from
/// [`min_tile_layout`], tile rows are added, then tile columns once the rows are at their
/// maximum, until a tile (uniform spacing, spec 5.9.15) holds at most [`TILE_SBS`]
/// superblocks, as long as [`tile_layout_valid`] holds (the spec bounds and the level's
/// MaxTiles and MaxTileCols). Depends on the size only, so every thread count gets the same.
pub(crate) fn tile_layout(width: u32, height: u32) -> TileLayout {
    let (sb_cols, sb_rows) = (width.div_ceil(64), height.div_ceil(64));
    // Superblocks along one side of a tile: ceil(sb / 2^log2), as spec 5.9.15 spaces them.
    let side = |sb: u32, log2: u8| (sb + (1 << log2) - 1) >> log2;
    let mut t = min_tile_layout(width, height);
    while side(sb_cols, t.cols_log2) * side(sb_rows, t.rows_log2) > TILE_SBS {
        let rows = TileLayout {
            rows_log2: t.rows_log2 + 1,
            ..t
        };
        let cols = TileLayout {
            cols_log2: t.cols_log2 + 1,
            ..t
        };
        t = if tile_layout_valid(width, height, rows) {
            rows
        } else if tile_layout_valid(width, height, cols) {
            cols
        } else {
            break;
        };
    }
    t
}

/// The tile layout of a video frame of `width` x `height` (both in 1..=65536), from the size
/// only (docs/inter-encoder.md step T2): [`min_tile_layout`] while its largest tile holds at
/// most [`TILE_SBS`] superblocks (one tile, as [`tile_layout`]); above, 4 to 8 tiles
/// (`TileColsLog2 + TileRowsLog2` 2, else 3; the 4-thread target): of the layouts that pass
/// [`tile_layout_valid`], whose last tile column and row are at least 8 samples (an Annex A
/// check, so the level holds) and whose largest tile (uniform spacing) holds at most
/// [`TILE_SBS`], the smallest largest tile, then the fewest columns. When 8 tiles are not enough,
/// [`tile_layout`], which keeps the tile count of a large frame within the level's MaxTiles
/// x 120 tiles per second.
pub(crate) fn video_tile_layout(width: u32, height: u32) -> TileLayout {
    let (sb_cols, sb_rows) = (width.div_ceil(64), height.div_ceil(64));
    let side = |sb: u32, log2: u8| (sb + (1 << log2) - 1) >> log2;
    // At most 2^20: a side is at most 1024 superblocks.
    let largest = |t: TileLayout| side(sb_cols, t.cols_log2) * side(sb_rows, t.rows_log2);
    let min = min_tile_layout(width, height);
    if largest(min) <= TILE_SBS {
        return min;
    }
    for n in min.cols_log2.saturating_add(min.rows_log2).max(2)..=3 {
        let fits = (0..=n)
            .map(|cols_log2| TileLayout {
                cols_log2,
                rows_log2: n - cols_log2,
            })
            .filter(|&t| {
                largest(t) <= TILE_SBS
                    && tile_layout_valid(width, height, t)
                    && tile_span(width, t.cols_log2).2 >= 8
                    && tile_span(height, t.rows_log2).2 >= 8
            })
            .min_by_key(|&t| largest(t));
        if let Some(t) = fits {
            return t;
        }
    }
    tile_layout(width, height)
}

/// `increment_tile_*_log2` bits (spec 5.9.15): from `min` up to `want`, then a 0 unless `want`
/// is `max`. The caller has checked `min <= want <= max`.
fn tile_increments(w: &mut BitWriter, min: u32, max: u32, want: u32) {
    for _ in min..want {
        w.f(1, 1);
    }
    if want < max {
        w.f(1, 0);
    }
}

/// `tile_info()` (spec 5.9.15) with `uniform_tile_spacing_flag = 1`; `t` passed
/// [`tile_layout_valid`].
fn tile_info(w: &mut BitWriter, width: u32, height: u32, t: TileLayout) {
    let (min_cols, max_cols, max_rows, min_tiles) = tile_bounds(width, height);
    let (cols, rows) = (u32::from(t.cols_log2), u32::from(t.rows_log2));
    w.f(1, 1); // uniform_tile_spacing_flag
    tile_increments(w, min_cols, max_cols, cols);
    tile_increments(w, min_tiles.saturating_sub(cols), max_rows, rows);
    if cols > 0 || rows > 0 {
        w.f(rows + cols, 0); // context_update_tile_id
        w.f(2, 3); // tile_size_bytes_minus_1
    }
}

/// `uncompressed_header()` (spec 5.9.2) of a shown KEY_FRAME, or of an INTER_FRAME
/// (`f.inter`), shown or with `f.show_frame` 0 (hidden, `showable_frame` 1), with
/// `primary_ref_frame` 0 or `PRIMARY_REF_NONE` (`f.load_last_cdfs`), no error resilience, the
/// sequence's frame size, `EIGHTTAP` or with `f.switchable`
/// `SWITCHABLE`, no high precision MVs, no switchable motion mode, `use_ref_frame_mvs` as
/// `f` says (coded with `s.ref_frame_mvs`), the `reference_select` and `skip_mode_present` of
/// `f` and identity global motion; `disable_frame_end_update_cdf` is 0 with
/// `f.end_update_cdf`, else 1 (not coded in a reduced header); without trailing bits.
///
/// Fails with `InvalidInput` when `s` fails [`check_seq`], a field is out of its coded range,
/// `f.tiles` fails [`tile_layout_valid`], an inter frame has a reduced sequence header, or
/// `reference_select`, `switchable`, `load_last_cdfs` or `use_ref_frame_mvs` is set in a key
/// frame, `use_ref_frame_mvs` without `s.ref_frame_mvs`, `skip_mode_present` without
/// `reference_select` and order hints, `end_update_cdf` with a reduced header, or a hidden key
/// frame.
pub(crate) fn frame_header(w: &mut BitWriter, s: &SeqParams, f: &FrameParams) -> Result<(), Error> {
    check_seq(s)?;
    let in_range = |d: i8| (-64..=63).contains(&d);
    if !in_range(f.delta_q_u_dc) || !in_range(f.delta_q_u_ac) {
        return Err(Error::InvalidInput("delta_q out of range"));
    }
    if f.loop_filter_level.iter().any(|&l| l > 63) || f.loop_filter_sharpness > 7 {
        return Err(Error::InvalidInput("loop filter parameter out of range"));
    }
    if f.cdef_damping_minus_3 > 3 || f.cdef_bits > 3 {
        return Err(Error::InvalidInput("CDEF parameter out of range"));
    }
    if f.cdef_y.iter().chain(&f.cdef_uv).any(|&c| c > 63) {
        return Err(Error::InvalidInput("CDEF strength out of range"));
    }
    if !tile_layout_valid(s.width, s.height, f.tiles) {
        return Err(Error::InvalidInput("tile layout out of range"));
    }
    if s.order_hints && u32::from(f.order_hint) >= 1 << ORDER_HINT_BITS {
        return Err(Error::InvalidInput("order_hint out of range"));
    }
    if let Some((_, idx)) = f.inter {
        if s.still_picture {
            return Err(Error::InvalidInput(
                "inter frame needs the full sequence header",
            ));
        }
        if idx.iter().any(|&i| usize::from(i) >= NUM_REF_FRAMES) {
            return Err(Error::InvalidInput("ref_frame_idx out of range"));
        }
    }
    if !f.show_frame && f.inter.is_none() {
        return Err(Error::InvalidInput("hidden key frame"));
    }
    if f.reference_select && f.inter.is_none() {
        return Err(Error::InvalidInput("reference_select in a key frame"));
    }
    if f.switchable && f.inter.is_none() {
        return Err(Error::InvalidInput("switchable filters in a key frame"));
    }
    if f.load_last_cdfs && f.inter.is_none() {
        return Err(Error::InvalidInput("primary_ref_frame in a key frame"));
    }
    if f.use_ref_frame_mvs && (f.inter.is_none() || !s.ref_frame_mvs) {
        return Err(Error::InvalidInput(
            "use_ref_frame_mvs in a key frame or without enable_ref_frame_mvs",
        ));
    }
    if f.end_update_cdf && s.still_picture {
        return Err(Error::InvalidInput(
            "disable_frame_end_update_cdf in a reduced header",
        ));
    }
    if f.skip_mode_present.is_some() && !(f.reference_select && s.order_hints) {
        return Err(Error::InvalidInput(
            "skip_mode_present needs reference_select and order hints",
        ));
    }
    let reduced = s.still_picture;
    let planes_gt1 = s.layout != Layout::Mono;
    if !reduced {
        w.f(1, 0); // show_existing_frame
        let frame_type = if f.inter.is_some() {
            INTER_FRAME
        } else {
            KEY_FRAME
        };
        w.f(2, u64::from(frame_type));
        w.f(1, u64::from(f.show_frame));
        if !f.show_frame {
            w.f(1, 1); // showable_frame
        }
        if f.inter.is_some() {
            w.f(1, 0); // error_resilient_mode
        }
    }
    w.f(1, 0); // disable_cdf_update
    if reduced {
        // seq_force_screen_content_tools is SELECT_SCREEN_CONTENT_TOOLS in a reduced header.
        w.f(1, 0); // allow_screen_content_tools
    } else {
        // seq_force_screen_content_tools is 0 in a full one: nothing coded.
        w.f(1, 0); // frame_size_override_flag
    }
    if s.order_hints {
        w.f(ORDER_HINT_BITS, u64::from(f.order_hint));
    }
    if let Some((refresh_frame_flags, ref_frame_idx)) = f.inter {
        let prf = if f.load_last_cdfs {
            0
        } else {
            PRIMARY_REF_NONE as u64
        };
        w.f(3, prf); // primary_ref_frame
        w.f(8, u64::from(refresh_frame_flags));
        if s.order_hints {
            w.f(1, 0); // frame_refs_short_signaling
        }
        for idx in ref_frame_idx {
            w.f(3, u64::from(idx));
        }
        // frame_size( ) codes nothing without frame_size_override_flag and superres.
        w.f(1, 0); // render_and_frame_size_different
        w.f(1, 0); // allow_high_precision_mv
        w.f(1, u64::from(f.switchable)); // is_filter_switchable
        if !f.switchable {
            w.f(2, u64::from(EIGHTTAP)); // interpolation_filter
        }
        w.f(1, 0); // is_motion_mode_switchable
        if s.ref_frame_mvs {
            w.f(1, u64::from(f.use_ref_frame_mvs));
        }
    } else {
        w.f(1, 0); // render_and_frame_size_different
    }
    if !reduced {
        w.f(1, u64::from(!f.end_update_cdf)); // disable_frame_end_update_cdf
    }
    tile_info(w, s.width, s.height, f.tiles);
    // quantization_params() (spec 5.9.12)
    w.f(8, u64::from(f.base_q_idx));
    delta_q(w, 0); // delta_q_y_dc
    if planes_gt1 {
        delta_q(w, f.delta_q_u_dc);
        delta_q(w, f.delta_q_u_ac);
    }
    w.f(1, 0); // using_qmatrix
    w.f(1, 0); // segmentation_enabled
    if f.base_q_idx > 0 {
        w.f(1, 0); // delta_q_present
    }
    // Spec 5.9.12: a one-plane frame codes no U/V deltas, so the decoder takes them as 0.
    let coded_lossless =
        f.base_q_idx == 0 && (!planes_gt1 || (f.delta_q_u_dc == 0 && f.delta_q_u_ac == 0));
    if !coded_lossless {
        // loop_filter_params() (spec 5.9.11)
        let l = &f.loop_filter_level;
        w.f(6, u64::from(l[0]));
        w.f(6, u64::from(l[1]));
        if planes_gt1 && (l[0] != 0 || l[1] != 0) {
            w.f(6, u64::from(l[2]));
            w.f(6, u64::from(l[3]));
        }
        w.f(3, u64::from(f.loop_filter_sharpness));
        w.f(1, 0); // loop_filter_delta_enabled
        // cdef_params() (spec 5.9.19)
        let bits = f.cdef_bits;
        w.f(2, u64::from(f.cdef_damping_minus_3));
        w.f(2, u64::from(bits));
        for (y, uv) in f.cdef_y.iter().zip(&f.cdef_uv).take(1 << bits) {
            w.f(4, u64::from(y >> 2));
            w.f(2, u64::from(y & 3));
            if planes_gt1 {
                w.f(4, u64::from(uv >> 2));
                w.f(2, u64::from(uv & 3));
            }
        }
        w.f(1, 1); // tx_mode_select
    }
    if f.inter.is_some() {
        w.f(1, u64::from(f.reference_select));
        // skip_mode_present only where skipModeAllowed; allow_warped_motion is not coded
        // without enable_warped_motion.
        if let Some(s) = f.skip_mode_present {
            w.f(1, u64::from(s));
        }
    }
    w.f(1, 0); // reduced_tx_set
    if f.inter.is_some() {
        // global_motion_params( ): is_global 0 for LAST_FRAME to ALTREF_FRAME.
        w.f(REFS_PER_FRAME as u32, 0);
    }
    Ok(())
}

/// `uncompressed_header()` (spec 5.9.2) of a `show_existing_frame` of slot
/// `frame_to_show_map_idx`, which holds a frame of `shown_frame_type`, without trailing bits.
/// The sequence header has no decoder model and no frame ids, so only the flag and the slot
/// are coded. Only inter frames are shown this way: a shown key frame also refreshes every
/// slot, which this writer does not handle.
///
/// Fails with `InvalidInput` when `s` fails [`check_seq`] or has a reduced header, the slot is
/// 8 or more, or `shown_frame_type` is `KEY_FRAME`.
#[cfg_attr(not(feature = "unstable-video"), allow(dead_code))]
pub(crate) fn show_existing_frame_header(
    w: &mut BitWriter,
    s: &SeqParams,
    frame_to_show_map_idx: u8,
    shown_frame_type: u8,
) -> Result<(), Error> {
    check_seq(s)?;
    if s.still_picture {
        return Err(Error::InvalidInput(
            "show_existing_frame needs the full sequence header",
        ));
    }
    if usize::from(frame_to_show_map_idx) >= NUM_REF_FRAMES {
        return Err(Error::InvalidInput("frame_to_show_map_idx out of range"));
    }
    if shown_frame_type == KEY_FRAME {
        return Err(Error::InvalidInput("show_existing_frame of a key frame"));
    }
    w.f(1, 1); // show_existing_frame
    w.f(3, u64::from(frame_to_show_map_idx));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bits::BitReader;
    use crate::header::{FrameHeader, RefState, skip_mode_frames};
    use crate::seq::SequenceHeader;

    fn ci(cp: u8, tc: u8, mc: u8, range: bool, csp: u8) -> ColorInfo {
        ColorInfo {
            color_primaries: cp,
            transfer_characteristics: tc,
            matrix_coefficients: mc,
            color_range: range,
            chroma_sample_position: csp,
        }
    }

    fn colors(layout: Layout) -> Vec<ColorInfo> {
        match layout {
            Layout::Yuv420 => vec![ci(9, 16, 9, false, 1), ci(2, 2, 2, true, 2)],
            Layout::Yuv444 => vec![ci(1, 13, 0, true, 0), ci(1, 1, 1, false, 0)],
            Layout::Mono => vec![ci(6, 6, 6, true, 0), ci(6, 6, 6, false, 0)],
        }
    }

    /// Every `SeqParams` of the test matrix.
    fn cases() -> Vec<SeqParams> {
        let mut v = Vec::new();
        for bit_depth in [8u8, 10] {
            for layout in [Layout::Yuv420, Layout::Yuv444, Layout::Mono] {
                for still_picture in [true, false] {
                    for (width, height) in
                        [(1, 1), (4000, 1), (1, 4000), (4000, 3000), (8192, 4352)]
                    {
                        for color in colors(layout) {
                            v.push(SeqParams {
                                width,
                                height,
                                bit_depth,
                                layout,
                                color,
                                still_picture,
                                level: None,
                                order_hints: false,
                                ref_frame_mvs: false,
                            });
                        }
                    }
                }
            }
        }
        v
    }

    #[test]
    fn check_color_rules() {
        assert!(check_color(Layout::Yuv444, &ci(1, 13, 0, true, 0)).is_ok());
        assert!(check_color(Layout::Yuv444, &ci(1, 13, 0, false, 0)).is_err());
        assert!(check_color(Layout::Yuv420, &ci(1, 13, 0, true, 0)).is_err());
        assert!(check_color(Layout::Mono, &ci(2, 2, 0, true, 0)).is_err());
        assert!(check_color(Layout::Yuv444, &ci(2, 2, 0, false, 0)).is_ok());
        assert!(check_color(Layout::Yuv420, &ci(2, 2, 2, false, 3)).is_err());
        assert!(check_color(Layout::Yuv420, &ci(2, 2, 2, false, 2)).is_ok());
    }

    #[test]
    fn sequence_header_parses() {
        for p in cases() {
            let s = SequenceHeader::parse(&sequence_header(&p).unwrap(), 0).unwrap();
            assert_eq!(s.still_picture, p.still_picture);
            assert_eq!(s.reduced_still_picture_header, p.still_picture);
            assert_eq!(s.seq_profile, seq_profile(&p));
            assert_eq!(s.max_frame_width_minus_1, p.width - 1);
            assert_eq!(s.max_frame_height_minus_1, p.height - 1);
            assert_eq!(s.bit_depth, p.bit_depth);
            assert_eq!(s.mono_chrome, p.layout == Layout::Mono);
            let sub = u8::from(p.layout != Layout::Yuv444);
            assert_eq!((s.subsampling_x, s.subsampling_y), (sub, sub));
            assert_eq!(s.color_primaries, p.color.color_primaries);
            assert_eq!(s.transfer_characteristics, p.color.transfer_characteristics);
            assert_eq!(s.matrix_coefficients, p.color.matrix_coefficients);
            assert_eq!(s.color_range, p.color.color_range);
            if p.layout == Layout::Yuv420 {
                assert_eq!(s.chroma_sample_position, p.color.chroma_sample_position);
            }
            assert_eq!(s.seq_level_idx[0], level_for(p.width, p.height));
            assert!(!s.use_128x128_superblock && !s.enable_filter_intra);
            assert!(s.enable_intra_edge_filter && s.enable_cdef);
            assert!(!s.enable_superres && !s.enable_restoration && !s.film_grain_params_present);
            assert!(!s.separate_uv_delta_q);
            assert_eq!(s.seq_force_screen_content_tools == 0, !p.still_picture);
        }
    }

    #[test]
    fn level_for_table() {
        assert_eq!(level_for(1920, 1080), 8);
        assert_eq!(level_for(4000, 3000), 16);
        assert_eq!(level_for(65536, 65536), 31);
        assert_eq!(level_for(1, 1), 0);
        assert_eq!(level_for(8192, 4352), 16);
        assert_eq!(level_for(16384, 8704), 31);
    }

    fn frame_cases() -> Vec<(SeqParams, FrameParams)> {
        let mut v = Vec::new();
        for still_picture in [true, false] {
            for layout in [Layout::Yuv420, Layout::Yuv444, Layout::Mono] {
                for (size, cols_log2, rows_log2) in [(64, 0, 0), (1024, 1, 1), (1024, 2, 0)] {
                    let s = SeqParams {
                        width: size,
                        height: size,
                        bit_depth: 8,
                        layout,
                        color: colors(layout)[0],
                        still_picture,
                        level: None,
                        order_hints: false,
                        ref_frame_mvs: false,
                    };
                    let f = FrameParams {
                        base_q_idx: 100,
                        delta_q_u_dc: -3,
                        delta_q_u_ac: 5,
                        loop_filter_level: [10, 20, 5, 6],
                        loop_filter_sharpness: 3,
                        cdef_damping_minus_3: 2,
                        cdef_bits: 1,
                        cdef_y: [(3 << 2) | 1, (15 << 2) | 3, 0, 0, 0, 0, 0, 0],
                        cdef_uv: [(7 << 2) | 2, (1 << 2) | 3, 0, 0, 0, 0, 0, 0],
                        tiles: TileLayout {
                            cols_log2,
                            rows_log2,
                        },
                        order_hint: 0,
                        inter: None,
                        reference_select: false,
                        skip_mode_present: None,
                        switchable: false,
                        load_last_cdfs: false,
                        end_update_cdf: false,
                        use_ref_frame_mvs: false,
                        show_frame: true,
                    };
                    v.push((s, f));
                }
            }
        }
        v
    }

    fn sec(coded: u8) -> u8 {
        if coded == 3 { 4 } else { coded }
    }

    #[test]
    fn frame_header_parses() {
        for (p, f) in frame_cases() {
            let seq = SequenceHeader::parse(&sequence_header(&p).unwrap(), 0).unwrap();
            let mut w = BitWriter::new();
            frame_header(&mut w, &p, &f).unwrap();
            let bits = w.bit_len();
            let bytes = w.into_bytes();
            let mut r = BitReader::new(&bytes);
            let h = FrameHeader::parse(&mut r, &seq, &mut RefState::default(), 0, 0).unwrap();
            assert_eq!(r.get_position(), bits);
            assert_eq!(h.frame_type, KEY_FRAME);
            assert!(h.show_frame && !h.show_existing_frame && !h.disable_cdf_update);
            assert!(!h.allow_screen_content_tools && !h.use_superres && !h.allow_intrabc);
            assert_eq!((h.frame_width, h.frame_height), (p.width, p.height));
            assert_eq!((h.render_width, h.render_height), (p.width, p.height));
            assert_eq!(h.tile_info.tile_cols_log2, u32::from(f.tiles.cols_log2));
            assert_eq!(h.tile_info.tile_rows_log2, u32::from(f.tiles.rows_log2));
            assert_eq!(h.tile_info.tile_cols, 1 << f.tiles.cols_log2);
            assert_eq!(h.tile_info.tile_rows, 1 << f.tiles.rows_log2);
            assert_eq!(h.base_q_idx, f.base_q_idx);
            assert_eq!(h.delta_q_y_dc, 0);
            let chroma = p.layout != Layout::Mono;
            if chroma {
                assert_eq!((h.delta_q_u_dc, h.delta_q_u_ac), (-3, 5));
                assert_eq!((h.delta_q_v_dc, h.delta_q_v_ac), (-3, 5));
            }
            assert!(!h.using_qmatrix && !h.segmentation_enabled && !h.delta_q_present);
            assert_eq!(h.loop_filter_level[..2], f.loop_filter_level[..2]);
            if chroma {
                assert_eq!(h.loop_filter_level[2..], f.loop_filter_level[2..]);
            }
            assert_eq!(h.loop_filter_sharpness, f.loop_filter_sharpness);
            assert!(!h.loop_filter_delta_enabled);
            assert_eq!(h.cdef_damping, f.cdef_damping_minus_3 + 3);
            assert_eq!(h.cdef_bits, f.cdef_bits);
            for i in 0..2 {
                assert_eq!(h.cdef_y_pri_strength[i], f.cdef_y[i] >> 2);
                assert_eq!(h.cdef_y_sec_strength[i], sec(f.cdef_y[i] & 3));
                if chroma {
                    assert_eq!(h.cdef_uv_pri_strength[i], f.cdef_uv[i] >> 2);
                    assert_eq!(h.cdef_uv_sec_strength[i], sec(f.cdef_uv[i] & 3));
                }
            }
            assert!(!h.uses_lr);
            assert_eq!(h.tx_mode, TX_MODE_SELECT);
            assert!(!h.reduced_tx_set);
        }
    }

    /// `parse_av1c` of `isobmff` is `pub(crate)` and a unit test cannot reach it without
    /// building a whole AVIF, so the four bytes are decoded here by hand against the bit layout
    /// of AV1-ISOBMFF 2.3.3 (marker 1, version 7, seq_profile 3, seq_level_idx_0 5, seq_tier_0
    /// 1, high_bitdepth 1, twelve_bit 1, monochrome 1, chroma_subsampling_x 1,
    /// chroma_subsampling_y 1, chroma_sample_position 2, reserved 3, initial presentation delay
    /// present 1, reserved or delay 4) and compared with the parsed sequence header.
    #[test]
    fn av1c_matches() {
        for p in cases() {
            let s = SequenceHeader::parse(&sequence_header(&p).unwrap(), 0).unwrap();
            let b = av1c(&p).unwrap();
            assert_eq!(b[0], 0x81); // marker = 1, version = 1
            assert_eq!(b[1] >> 5, s.seq_profile);
            assert_eq!(b[1] & 0x1f, s.seq_level_idx[0]);
            assert_eq!(b[2] >> 7, 0); // seq_tier_0
            assert_eq!((b[2] >> 6) & 1 == 1, s.bit_depth > 8);
            assert_eq!((b[2] >> 5) & 1, 0); // twelve_bit
            assert_eq!((b[2] >> 4) & 1 == 1, s.mono_chrome);
            assert_eq!((b[2] >> 3) & 1, s.subsampling_x);
            assert_eq!((b[2] >> 2) & 1, s.subsampling_y);
            assert_eq!(b[2] & 3, s.chroma_sample_position);
            assert_eq!(b[3], 0);
        }
    }

    /// Parses a frame header written for `p`, `f` and checks that every bit was read.
    fn parse_back(p: &SeqParams, f: &FrameParams) -> FrameHeader {
        let seq = SequenceHeader::parse(&sequence_header(p).unwrap(), 0).unwrap();
        let mut w = BitWriter::new();
        frame_header(&mut w, p, f).unwrap();
        let bits = w.bit_len();
        let bytes = w.into_bytes();
        let mut r = BitReader::new(&bytes);
        let h = FrameHeader::parse(&mut r, &seq, &mut RefState::default(), 0, 0).unwrap();
        assert_eq!(r.get_position(), bits);
        h
    }

    #[test]
    fn lossless_headers_parse() {
        // A one-plane frame at q 0 is lossless whatever U deltas the caller passes; a
        // three-plane frame only with zero deltas.
        for (layout, dc, ac, lossless) in [
            (Layout::Mono, -3, 5, true),
            (Layout::Yuv420, 0, 0, true),
            (Layout::Yuv420, -3, 5, false),
            (Layout::Yuv444, 0, 2, false),
        ] {
            for (mut p, mut f) in frame_cases() {
                p.layout = layout;
                p.color = colors(layout)[0];
                f.base_q_idx = 0;
                f.delta_q_u_dc = dc;
                f.delta_q_u_ac = ac;
                let h = parse_back(&p, &f);
                assert_eq!(h.coded_lossless, lossless, "{layout:?} {dc} {ac}");
                let tx_mode = if lossless { ONLY_4X4 } else { TX_MODE_SELECT };
                assert_eq!(h.tx_mode, tx_mode);
            }
        }
    }

    /// [`parse_back`] against the slot state `refs`, which the parse may change.
    fn parse_with(
        p: &SeqParams,
        f: &FrameParams,
        seq: &SequenceHeader,
        refs: &mut RefState,
    ) -> FrameHeader {
        let mut w = BitWriter::new();
        frame_header(&mut w, p, f).unwrap();
        let bits = w.bit_len();
        let bytes = w.into_bytes();
        let mut r = BitReader::new(&bytes);
        let h = FrameHeader::parse(&mut r, seq, refs, 0, 0).unwrap();
        assert_eq!(r.get_position(), bits);
        h
    }

    /// The headers of a video stream (`order_hints`), and inter frames without order hints:
    /// the sequence header has `enable_order_hint` with 7 bits and, with `ref_frame_mvs`,
    /// `enable_ref_frame_mvs` (never without order hints), no other inter tool; a key frame,
    /// then inter frames parsed against the slots the key frame left, field for field
    /// (`is_filter_switchable` 0 with `EIGHTTAP` and 1, `use_ref_frame_mvs` 0 and 1), every bit
    /// read, the slots unchanged by the parse.
    #[test]
    fn inter_headers_parse() {
        for (p, f) in frame_cases() {
            if p.still_picture {
                continue;
            }
            for (order_hints, ref_frame_mvs, bit_depth) in [
                (true, false, 8u8),
                (true, false, 10),
                (true, true, 8),
                (true, true, 10),
                (false, false, 8),
            ] {
                let p = SeqParams {
                    order_hints,
                    ref_frame_mvs,
                    bit_depth,
                    ..p
                };
                let seq = SequenceHeader::parse(&sequence_header(&p).unwrap(), 0).unwrap();
                assert_eq!(seq.enable_order_hint, order_hints);
                assert_eq!(seq.order_hint_bits, if order_hints { 7 } else { 0 });
                assert!(!seq.enable_jnt_comp);
                assert_eq!(seq.enable_ref_frame_mvs, ref_frame_mvs);
                assert!(!seq.enable_warped_motion && !seq.enable_dual_filter);
                assert!(!seq.enable_interintra_compound && !seq.enable_masked_compound);
                let mut refs = RefState::default();
                let key = parse_with(&p, &f, &seq, &mut refs);
                assert_eq!((key.frame_type, key.order_hint), (KEY_FRAME, 0));
                assert_eq!(key.refresh_frame_flags, 0xff);
                // A key frame with the frame end update (docs/inter-encoder.md step 10 (a)).
                let end = FrameParams {
                    end_update_cdf: true,
                    ..f
                };
                let k = parse_with(&p, &end, &seq, &mut RefState::default());
                assert!(key.disable_frame_end_update_cdf && !k.disable_frame_end_update_cdf);
                assert_eq!(k.primary_ref_frame, PRIMARY_REF_NONE);
                refs.update(&key, &seq);
                // Each combination of `load_last_cdfs` and `end_update_cdf` once.
                for (order_hint, refresh, idx, load_last_cdfs, end_update_cdf) in [
                    (1u8, 0x01u8, [2u8, 1, 0, 3, 3, 3, 3], false, false),
                    (16, 0xf9, [0, 2, 1, 3, 3, 3, 3], true, false),
                    (127, 0x04, [7, 6, 5, 4, 3, 2, 1], false, true),
                    (2, 0x02, [0, 2, 1, 3, 3, 3, 3], true, true),
                ] {
                    // Switchable filters (docs/inter-encoder.md step 10) in the last three.
                    let g = FrameParams {
                        order_hint,
                        inter: Some((refresh, idx)),
                        switchable: order_hint != 1,
                        load_last_cdfs,
                        end_update_cdf,
                        use_ref_frame_mvs: ref_frame_mvs && order_hint != 16,
                        ..f
                    };
                    let mut parsed = refs.clone();
                    let h = parse_with(&p, &g, &seq, &mut parsed);
                    assert_eq!(parsed, refs);
                    let hint = if order_hints {
                        u32::from(order_hint)
                    } else {
                        0
                    };
                    assert_eq!((h.frame_type, h.order_hint), (INTER_FRAME, hint));
                    assert!(h.show_frame && h.showable_frame && !h.error_resilient_mode);
                    assert!(!h.frame_is_intra && !h.disable_cdf_update);
                    assert!(!h.frame_size_override_flag && !h.allow_screen_content_tools);
                    let prf = if load_last_cdfs { 0 } else { PRIMARY_REF_NONE };
                    assert_eq!(h.primary_ref_frame, prf);
                    assert_eq!(h.refresh_frame_flags, refresh);
                    assert_eq!(h.ref_frame_idx, idx.map(usize::from));
                    assert_eq!((h.frame_width, h.frame_height), (p.width, p.height));
                    assert_eq!((h.render_width, h.render_height), (p.width, p.height));
                    assert!(!h.allow_high_precision_mv && !h.force_integer_mv);
                    let filter = if g.switchable { SWITCHABLE } else { EIGHTTAP };
                    assert_eq!(h.interpolation_filter, filter);
                    assert!(!h.is_motion_mode_switchable);
                    assert_eq!(h.use_ref_frame_mvs, g.use_ref_frame_mvs);
                    assert_eq!(h.disable_frame_end_update_cdf, !end_update_cdf);
                    assert!(!h.reference_select && !h.skip_mode_present);
                    assert!(!h.allow_warped_motion && !h.reduced_tx_set);
                    assert_eq!(h.gm_type, [IDENTITY; TOTAL_REFS_PER_FRAME]);
                    // Every slot holds the key frame, order hint 0: a backward reference only
                    // once the 7-bit distance wraps.
                    assert_eq!(h.order_hints[LAST_FRAME..], [0u32; REFS_PER_FRAME]);
                    let backward = order_hints && order_hint > 64;
                    assert_eq!(
                        h.ref_frame_sign_bias[LAST_FRAME..],
                        [backward; REFS_PER_FRAME]
                    );
                    assert_eq!(h.ref_scaled, [false; TOTAL_REFS_PER_FRAME]);
                    // The rest as in the key frame.
                    assert_eq!(h.tile_info, key.tile_info);
                    assert_eq!(h.base_q_idx, key.base_q_idx);
                    assert_eq!(h.loop_filter_level, key.loop_filter_level);
                    assert_eq!(h.cdef_y_pri_strength, key.cdef_y_pri_strength);
                    assert_eq!(h.tx_mode, key.tx_mode);
                }
            }
        }
    }

    /// A hidden inter frame parses back not shown and showable; a `show_existing_frame` of its
    /// slot parses back as that frame; shown frames keep their first bits (`show_frame` 1, no
    /// `showable_frame` bit: the encoder's bytes do not change, as `same_bytes_every_cpu` in
    /// `tests/encode.rs` checks for whole encodes).
    #[test]
    fn hidden_and_show_existing_headers() {
        let (p, f) = frame_cases()[0];
        let p = SeqParams {
            still_picture: false,
            order_hints: true,
            ..p
        };
        let seq = SequenceHeader::parse(&sequence_header(&p).unwrap(), 0).unwrap();
        let first_byte = |g: &FrameParams| {
            let mut w = BitWriter::new();
            frame_header(&mut w, &p, g).unwrap();
            w.into_bytes()[0]
        };
        let inter = FrameParams {
            order_hint: 4,
            inter: Some((0x04, [0; REFS_PER_FRAME])),
            ..f
        };
        // show_existing_frame 0, frame_type, show_frame (then showable_frame), error_resilient.
        assert_eq!(first_byte(&f) >> 4, 0b0001);
        assert_eq!(first_byte(&inter) >> 3, 0b00110);
        let hidden = FrameParams {
            show_frame: false,
            ..inter
        };
        assert_eq!(first_byte(&hidden) >> 2, 0b001010);
        let mut refs = RefState::default();
        let key = parse_with(&p, &f, &seq, &mut refs);
        refs.update(&key, &seq);
        let h = parse_with(&p, &hidden, &seq, &mut refs.clone());
        assert!(!h.show_frame && h.showable_frame && !h.show_existing_frame);
        assert!(!h.error_resilient_mode && !h.disable_cdf_update);
        assert_eq!((h.frame_type, h.order_hint), (INTER_FRAME, 4));
        assert_eq!(h.refresh_frame_flags, 0x04);
        let shown = parse_with(&p, &inter, &seq, &mut refs.clone());
        assert!(shown.show_frame && shown.showable_frame);
        refs.update(&h, &seq);
        let mut w = BitWriter::new();
        show_existing_frame_header(&mut w, &p, 2, INTER_FRAME).unwrap();
        let bits = w.bit_len();
        let bytes = w.into_bytes();
        let mut r = BitReader::new(&bytes);
        let e = FrameHeader::parse(&mut r, &seq, &mut refs.clone(), 0, 0).unwrap();
        assert_eq!(r.get_position(), bits);
        assert!(e.show_existing_frame && !e.show_frame);
        assert_eq!((e.frame_to_show_map_idx, e.frame_type), (2, INTER_FRAME));
    }

    /// A hidden key frame, and a `show_existing_frame` of a key frame, of a slot of 8 or more or
    /// under the reduced header, fail.
    #[test]
    fn hidden_and_show_existing_reject() {
        let (p, f) = frame_cases()[0];
        let full = SeqParams {
            still_picture: false,
            ..p
        };
        let hidden_key = FrameParams {
            show_frame: false,
            ..f
        };
        assert!(frame_header(&mut BitWriter::new(), &full, &hidden_key).is_err());
        let show = |s: &SeqParams, idx: u8, frame_type: u8| {
            show_existing_frame_header(&mut BitWriter::new(), s, idx, frame_type)
        };
        assert!(show(&full, 7, INTER_FRAME).is_ok());
        assert!(show(&full, 8, INTER_FRAME).is_err());
        assert!(show(&full, 0, KEY_FRAME).is_err());
        assert!(show(&p, 0, INTER_FRAME).is_err());
    }

    /// An inter frame needs the full sequence header, slots below 8 and an order hint below
    /// 128; order hints need the full sequence header.
    #[test]
    fn inter_header_rejects() {
        let (p, f) = frame_cases()[0];
        assert!(p.still_picture);
        let bad = |s: &SeqParams, g: FrameParams| {
            assert!(matches!(
                frame_header(&mut BitWriter::new(), s, &g),
                Err(Error::InvalidInput(_))
            ));
        };
        let inter = FrameParams {
            inter: Some((1, [0; REFS_PER_FRAME])),
            ..f
        };
        bad(&p, inter);
        let video = SeqParams {
            still_picture: false,
            order_hints: true,
            ..p
        };
        assert!(frame_header(&mut BitWriter::new(), &video, &inter).is_ok());
        bad(
            &video,
            FrameParams {
                inter: Some((1, [0, 0, 0, 8, 0, 0, 0])),
                ..f
            },
        );
        bad(
            &video,
            FrameParams {
                order_hint: 128,
                ..f
            },
        );
        // skip_mode_present without reference_select, reference_select and switchable filters
        // in a key frame.
        bad(
            &video,
            FrameParams {
                skip_mode_present: Some(false),
                ..inter
            },
        );
        bad(
            &video,
            FrameParams {
                reference_select: true,
                ..f
            },
        );
        bad(
            &video,
            FrameParams {
                switchable: true,
                ..f
            },
        );
        // primary_ref_frame 0 in a key frame, the frame end update in a reduced header.
        bad(
            &video,
            FrameParams {
                load_last_cdfs: true,
                ..f
            },
        );
        let end = FrameParams {
            end_update_cdf: true,
            ..f
        };
        bad(&p, end);
        assert!(frame_header(&mut BitWriter::new(), &video, &end).is_ok());
        // use_ref_frame_mvs in a key frame or without enable_ref_frame_mvs, and the sequence
        // flag without order hints.
        let mvs = SeqParams {
            ref_frame_mvs: true,
            ..video
        };
        let use_mvs = FrameParams {
            use_ref_frame_mvs: true,
            ..inter
        };
        assert!(frame_header(&mut BitWriter::new(), &mvs, &use_mvs).is_ok());
        bad(&video, use_mvs);
        bad(
            &mvs,
            FrameParams {
                use_ref_frame_mvs: true,
                ..f
            },
        );
        let no_hints = SeqParams {
            order_hints: false,
            ..mvs
        };
        bad(&no_hints, inter);
        assert!(matches!(
            sequence_header(&no_hints),
            Err(Error::InvalidInput(_))
        ));
        let still = SeqParams {
            order_hints: true,
            ..p
        };
        assert!(matches!(
            sequence_header(&still),
            Err(Error::InvalidInput(_))
        ));
    }

    /// docs/inter-encoder.md step 7: inter frames with `reference_select` parsed back, every
    /// bit read. The first after the key frame (every slot holds order hint 0) has no
    /// `skipModeAllowed`, so it codes `reference_select` alone; the second (LAST holds hint 1,
    /// the others 0) codes `skip_mode_present` too, with `SkipModeFrame` LAST and LAST2.
    #[test]
    fn compound_header_parses() {
        let (p, f) = frame_cases()[9];
        assert!(!p.still_picture);
        let p = SeqParams {
            order_hints: true,
            ..p
        };
        let seq = SequenceHeader::parse(&sequence_header(&p).unwrap(), 0).unwrap();
        let mut refs = RefState::default();
        let key = parse_with(&p, &f, &seq, &mut refs);
        refs.update(&key, &seq);
        let first = FrameParams {
            order_hint: 1,
            inter: Some((0x01, [2, 1, 0, 3, 3, 3, 3])),
            reference_select: true,
            ..f
        };
        let h = parse_with(&p, &first, &seq, &mut refs.clone());
        assert!(h.reference_select && !h.skip_mode_present);
        assert_eq!(skip_mode_frames(&seq, h.order_hint, &h.order_hints), None);
        refs.update(&h, &seq);
        for present in [true, false] {
            let second = FrameParams {
                order_hint: 2,
                inter: Some((0x02, [0, 2, 1, 3, 3, 3, 3])),
                reference_select: true,
                skip_mode_present: Some(present),
                ..f
            };
            let h = parse_with(&p, &second, &seq, &mut refs.clone());
            let pair = [LAST_FRAME, LAST2_FRAME];
            let allowed = skip_mode_frames(&seq, h.order_hint, &h.order_hints);
            assert_eq!(allowed, Some(pair));
            assert!(h.reference_select);
            assert_eq!((h.skip_mode_present, h.skip_mode_frame), (present, pair));
        }
    }

    #[test]
    fn frame_header_rejects_bad_fields() {
        let (p, f) = frame_cases()[0];
        let bad = |g: FrameParams, s: &SeqParams| {
            let mut w = BitWriter::new();
            assert!(matches!(
                frame_header(&mut w, s, &g),
                Err(Error::InvalidInput(_))
            ));
        };
        bad(
            FrameParams {
                delta_q_u_dc: 64,
                ..f
            },
            &p,
        );
        bad(
            FrameParams {
                delta_q_u_ac: -65,
                ..f
            },
            &p,
        );
        let mut l = f;
        l.loop_filter_level[3] = 64;
        bad(l, &p);
        bad(
            FrameParams {
                loop_filter_sharpness: 8,
                ..f
            },
            &p,
        );
        bad(
            FrameParams {
                cdef_damping_minus_3: 4,
                ..f
            },
            &p,
        );
        bad(FrameParams { cdef_bits: 4, ..f }, &p);
        let mut c = f;
        c.cdef_uv[7] = 64;
        bad(c, &p);
        // 64x64 is one superblock: one tile only.
        let one_sb = SeqParams {
            width: 64,
            height: 64,
            ..p
        };
        bad(
            FrameParams {
                tiles: TileLayout {
                    cols_log2: 1,
                    rows_log2: 0,
                },
                ..f
            },
            &one_sb,
        );
        bad(
            FrameParams {
                tiles: TileLayout {
                    cols_log2: 0,
                    rows_log2: 1,
                },
                ..f
            },
            &one_sb,
        );
        // 8192x4352 is 128x68 superblocks: at least 2 tile columns and 4 tiles.
        let big = SeqParams {
            width: 8192,
            height: 4352,
            ..p
        };
        bad(
            FrameParams {
                tiles: TileLayout {
                    cols_log2: 0,
                    rows_log2: 0,
                },
                ..f
            },
            &big,
        );
        bad(
            FrameParams {
                tiles: TileLayout {
                    cols_log2: 1,
                    rows_log2: 0,
                },
                ..f
            },
            &big,
        );
        assert!(!tile_layout_valid(
            8192,
            4352,
            TileLayout {
                cols_log2: 1,
                rows_log2: 0
            }
        ));
        assert!(tile_layout_valid(
            8192,
            4352,
            TileLayout {
                cols_log2: 1,
                rows_log2: 1
            }
        ));
        assert!(tile_layout_valid(
            8192,
            4352,
            TileLayout {
                cols_log2: 2,
                rows_log2: 0
            }
        ));
        let h = parse_back(
            &big,
            &FrameParams {
                tiles: TileLayout {
                    cols_log2: 1,
                    rows_log2: 1,
                },
                ..f
            },
        );
        assert_eq!(
            (h.tile_info.tile_cols_log2, h.tile_info.tile_rows_log2),
            (1, 1)
        );
        // Level 6.0 (8192x4352) allows 16 tile columns and 128 tiles.
        let h = parse_back(
            &big,
            &FrameParams {
                tiles: TileLayout {
                    cols_log2: 4,
                    rows_log2: 2,
                },
                ..f
            },
        );
        assert_eq!((h.tile_info.tile_cols, h.tile_info.tile_rows), (16, 4));
        for (cols_log2, rows_log2) in [(5, 0), (6, 6), (4, 4)] {
            let t = TileLayout {
                cols_log2,
                rows_log2,
            };
            assert!(!tile_layout_valid(8192, 4352, t), "{t:?}");
            bad(FrameParams { tiles: t, ..f }, &big);
        }
        // Level 4.0 (1920x1080, 30 superblock columns) allows 8 tile columns.
        assert!(tile_layout_valid(
            1920,
            1080,
            TileLayout {
                cols_log2: 3,
                rows_log2: 0
            }
        ));
        assert!(!tile_layout_valid(
            1920,
            1080,
            TileLayout {
                cols_log2: 4,
                rows_log2: 0
            }
        ));
    }

    #[test]
    fn check_seq_rejects() {
        let p = cases()[0];
        for q in [
            SeqParams { width: 0, ..p },
            SeqParams { height: 0, ..p },
            SeqParams { width: 65537, ..p },
            SeqParams { height: 65537, ..p },
            SeqParams { bit_depth: 12, ..p },
            SeqParams { bit_depth: 9, ..p },
            SeqParams {
                color: ci(1, 13, 0, true, 0),
                ..p
            },
        ] {
            assert!(
                matches!(sequence_header(&q), Err(Error::InvalidInput(_))),
                "{q:?}"
            );
            assert!(matches!(av1c(&q), Err(Error::InvalidInput(_))), "{q:?}");
            let (_, f) = frame_cases()[0];
            assert!(matches!(
                frame_header(&mut BitWriter::new(), &q, &f),
                Err(Error::InvalidInput(_))
            ));
        }
        let edge = SeqParams {
            width: 65536,
            height: 65536,
            ..p
        };
        let s = SequenceHeader::parse(&sequence_header(&edge).unwrap(), 0).unwrap();
        assert_eq!(
            (s.max_frame_width_minus_1, s.max_frame_height_minus_1),
            (65535, 65535)
        );
    }

    #[test]
    fn level_for_width_and_height_limits() {
        // MaxPicSize of level 2.0 holds, MaxHSize / MaxVSize do not.
        assert_eq!(level_for(2049, 1), 1);
        assert_eq!(level_for(1, 1153), 1);
        // 2048 x 72 = 147456: exactly MaxPicSize and MaxHSize of level 2.0.
        assert_eq!(level_for(2048, 72), 0);
        assert_eq!(level_for(2048, 73), 1);
        // MaxVSize of level 2.0 is 1152, inclusive.
        assert_eq!(level_for(1, 1152), 0);
    }

    /// Non-square sizes, so a width/height swap or a `1 << log2` tile count fails.
    #[test]
    fn tile_layout_not_square() {
        let t = |cols_log2, rows_log2| TileLayout {
            cols_log2,
            rows_log2,
        };
        // Level 3.0 allows 6 tile columns. 640 wide is 10 superblocks: (3, 0) gives tiles of 2
        // superblocks, thus 5 columns. 480 wide is 8 superblocks: 8 columns.
        assert!(tile_layout_valid(640, 480, t(3, 0)));
        assert!(!tile_layout_valid(480, 640, t(3, 0)));
        // Level 6.0: exactly 16 x 8 = 128 tiles.
        assert!(tile_layout_valid(8192, 4352, t(4, 3)));
        // 576x576 is 9x9 superblocks: (3, 2) gives 5 columns x 3 rows = 15 tiles <= 16.
        assert!(tile_layout_valid(576, 576, t(3, 2)));
        // 4096x128 is level 3.0 (6 tile columns); 128x4096 would be level 5.0 (8).
        assert!(!tile_layout_valid(4096, 128, t(3, 0)));
        // 4096x128 is 64x2 superblocks.
        let (p, f) = frame_cases()[0];
        let wide = SeqParams {
            width: 4096,
            height: 128,
            ..p
        };
        let h = parse_back(
            &wide,
            &FrameParams {
                tiles: t(2, 1),
                ..f
            },
        );
        assert_eq!(
            (h.tile_info.tile_cols_log2, h.tile_info.tile_rows_log2),
            (2, 1)
        );
        assert_eq!((h.tile_info.tile_cols, h.tile_info.tile_rows), (4, 2));
    }

    /// `tile_layout` and `video_tile_layout`: the layout parses back, passes
    /// `tile_layout_valid` (the spec bounds and the level's MaxTiles and MaxTileCols) for every
    /// size tried, and its largest tile is at most 1 MP unless no row or column can be added.
    /// Pinned cases of `tile_layout`: 8192x64 (128 superblock columns, over MAX_TILE_WIDTH) gets
    /// the 2 columns the spec requires and no row; 1024x1024 is one tile; 4000x3000 gets rows
    /// only (16 rows of at most 4000x192), 2048x1536 4 rows; 4160x512 2 columns and 2 rows. Of
    /// `video_tile_layout` (docs/inter-encoder.md step T2): 640x360 and 1280x720 one tile,
    /// 1920x1080 2x2, 2560x1440 4 columns, 3840x2160 4 columns and 2 rows; 4000x3000, which 8
    /// tiles do not get to 1 MP, as `tile_layout`.
    #[test]
    fn tile_layout_rules() {
        let (p, f) = frame_cases()[0];
        // (tile columns, tile rows, largest tile in luma samples, at the maximum)
        let layout = |rule: fn(u32, u32) -> TileLayout, width: u32, height: u32| {
            let t = rule(width, height);
            assert!(
                tile_layout_valid(width, height, t),
                "{width}x{height} {t:?}"
            );
            let s = SeqParams { width, height, ..p };
            let h = parse_back(&s, &FrameParams { tiles: t, ..f });
            let ti = &h.tile_info;
            let largest = |starts: &[u32], size: u32| {
                starts
                    .windows(2)
                    .map(|w| u64::from((w[1] * 4).min(size) - w[0] * 4))
                    .max()
                    .unwrap()
            };
            let area = largest(&ti.mi_col_starts, width) * largest(&ti.mi_row_starts, height);
            let up = |c: u8, r: u8| TileLayout {
                cols_log2: t.cols_log2 + c,
                rows_log2: t.rows_log2 + r,
            };
            let at_max = !tile_layout_valid(width, height, up(0, 1))
                && !tile_layout_valid(width, height, up(1, 0));
            (ti.tile_cols, ti.tile_rows, area, at_max)
        };
        let still = |w, h| layout(tile_layout, w, h);
        assert_eq!(still(8192, 64), (2, 1, 4096 * 64, false));
        assert_eq!(still(1024, 1024), (1, 1, 1 << 20, false));
        assert_eq!(still(4000, 3000), (1, 16, 4000 * 192, false));
        assert_eq!(still(2048, 1536), (1, 4, 2048 * 384, false));
        assert_eq!(still(4160, 512), (2, 2, 33 * 64 * 256, false));
        let video = |w, h| layout(video_tile_layout, w, h);
        assert_eq!(video(640, 360), (1, 1, 640 * 360, false));
        assert_eq!(video(1280, 720), (1, 1, 1280 * 720, false));
        assert_eq!(video(1920, 1080), (2, 2, 960 * 576, false));
        assert_eq!(video(2560, 1440), (4, 1, 640 * 1440, false));
        assert_eq!(video(3840, 2160), (4, 2, 960 * 1088, false));
        assert_eq!(video(4000, 3000), (1, 16, 4000 * 192, false));
        let mut n = 0;
        for rule in [tile_layout, video_tile_layout] {
            for w in [
                1u32, 63, 64, 65, 640, 1088, 2047, 4096, 4097, 8192, 16384, 65536,
            ] {
                for h in [1u32, 64, 65, 1080, 1536, 3000, 4352, 8704, 65536] {
                    let (_, _, area, at_max) = layout(rule, w, h);
                    assert!(area <= 1 << 20 || at_max, "{w}x{h}: {area}");
                    n += 1;
                }
            }
        }
        assert_eq!(n, 216);
    }

    /// [`level_for_rate`] with the video encoder's tile layout ([`video_tile_layout`]).
    fn rate_level(w: u32, h: u32, ts: u32, g_min: Option<u64>, s_max: u32) -> Result<u8, Error> {
        level_for_rate(w, h, ts, g_min, s_max, video_tile_layout(w, h))
    }

    /// Golden vectors. 640x360 at 30 fps is 2.1 (6,912,000 samples/s within 8,363,520), at 60
    /// fps 3.0; 1920x1080 at 30, 60, 120 and 240 fps is 4.0, 4.1, 5.0 and 5.1; 2160x1080 is
    /// 4.0 at 30 and 4.1 at 60 (MaxPicSize 2,359,296); 2582x1080 at 60 is 5.0; 3840x2160 at 120
    /// is 5.2. 640x360 at `ts` 6000 with frames 49 ticks apart is 4.0: 3.1 passes the display
    /// rate (1,382,400,000 <= 1,565,585,280) but not the minimum presentation interval
    /// (234,837,792,000 < 239,630,400,000). Frames 2 ticks apart at `ts` 600 fit no level (at
    /// 5.2, 641,728,512,000 < 656,916,480,000), nor do 302 frames 1 tick apart (`s_max` 301 is
    /// above every MaxHeaderRate), nor a duplicate presentation time. The display rate is
    /// checked over the smallest gap only, not over 1 s: 2160x1060 at `ts` 1000, gap 33 and 31
    /// frames in 1 s is 4.0 (2,289,600,000 <= 70,778,880 * 33), though 31 frames of it are
    /// 70,977,600 samples, above 4.0's 70,778,880.
    #[test]
    fn level_for_rate_vectors() {
        assert_eq!(rate_level(640, 360, 600, Some(20), 30), Ok(1));
        assert_eq!(rate_level(640, 360, 600, Some(10), 60), Ok(4));
        assert_eq!(rate_level(1920, 1080, 600, Some(20), 30), Ok(8));
        assert_eq!(rate_level(1920, 1080, 600, Some(10), 60), Ok(9));
        assert_eq!(rate_level(1920, 1080, 600, Some(5), 120), Ok(12));
        assert_eq!(rate_level(1920, 1080, 2400, Some(10), 240), Ok(13));
        assert_eq!(rate_level(2160, 1080, 600, Some(20), 30), Ok(8));
        assert_eq!(rate_level(2160, 1080, 600, Some(10), 60), Ok(9));
        assert_eq!(rate_level(2582, 1080, 600, Some(10), 60), Ok(12));
        assert_eq!(rate_level(3840, 2160, 600, Some(5), 120), Ok(14));
        assert_eq!(rate_level(640, 360, 6000, Some(49), 2), Ok(8));
        assert_eq!(rate_level(2160, 1060, 1000, Some(33), 31), Ok(8));
        let limit = Err(Error::LevelLimit);
        assert_eq!(rate_level(640, 360, 600, Some(2), 2), limit);
        assert_eq!(rate_level(1920, 1080, 600, Some(1), 301), limit);
        assert_eq!(rate_level(640, 360, 600, Some(0), 2), limit);
        // One frame: no gap, the level of the size.
        assert_eq!(rate_level(640, 360, 600, None, 1), Ok(level_for(640, 360)));
        assert_eq!(
            rate_level(640, 360, 0, None, 1),
            Err(Error::InvalidInput("timescale 0"))
        );
    }

    /// Every level boundary: a picture of the level's MaxPicSize at exactly its MaxDisplayRate
    /// (`ts` = MaxDisplayRate, frames W*H ticks apart, so `W*H*ts = MaxDisplayRate * g_min`,
    /// with the `s_max` that spacing gives) gets the lowest level with that size and display
    /// rate; one sample per second more (`ts + 1`) gets the next level with a higher display
    /// rate, or `LevelLimit` above 6.2 (6.3 has 6.2's display rate).
    #[test]
    fn level_for_rate_boundaries() {
        let limit = Err(Error::LevelLimit);
        // (seq_level_idx, W, H, the level at the rate, the level one sample above)
        type Case = (u8, u32, u32, Result<u8, Error>, Result<u8, Error>);
        let cases: [Case; 14] = [
            (0, 512, 288, Ok(0), Ok(1)),
            (1, 704, 396, Ok(1), Ok(4)),
            (4, 1088, 612, Ok(4), Ok(5)),
            (5, 1376, 774, Ok(5), Ok(8)),
            (8, 2048, 1152, Ok(8), Ok(9)),
            (9, 2048, 1152, Ok(9), Ok(12)),
            (12, 4096, 2176, Ok(12), Ok(13)),
            (13, 4096, 2176, Ok(13), Ok(14)),
            (14, 4096, 2176, Ok(14), Ok(17)),
            (15, 4096, 2176, Ok(14), Ok(17)),
            (16, 8192, 4352, Ok(16), Ok(17)),
            (17, 8192, 4352, Ok(17), Ok(18)),
            (18, 8192, 4352, Ok(18), limit),
            (19, 8192, 4352, Ok(18), limit),
        ];
        for (level, w, h, at, above) in cases {
            let l = LEVELS.iter().find(|l| l.0 == level).unwrap();
            let pic = u64::from(w) * u64::from(h);
            assert_eq!(pic, l.1, "{level}");
            let ts = u32::try_from(l.6).unwrap();
            let fps = u32::try_from(l.6 / pic).unwrap();
            assert_eq!(u64::from(fps) * pic, l.6, "{level}");
            assert_eq!(
                rate_level(w, h, ts, Some(pic), fps),
                at,
                "{level} at the rate"
            );
            assert_eq!(
                rate_level(w, h, ts + 1, Some(pic), fps + 1),
                above,
                "{level} above"
            );
        }
    }

    /// The tile checks never raise the level of the encoder's own layout: for every size
    /// tried (16 or more each way) and frame count per second up to 300, with no gap given, the
    /// level is the lowest whose size and MaxHeaderRate hold.
    #[test]
    fn level_for_rate_own_tiles() {
        for w in [16u32, 65, 640, 1088, 1920, 2048, 4096, 4097, 8192, 16384] {
            for h in [16u32, 64, 65, 360, 1080, 2176, 4352, 8704] {
                for s in [1u32, 30, 60, 120, 150, 151, 240, 300] {
                    let pic = u64::from(w) * u64::from(h);
                    let want = LEVELS
                        .iter()
                        .find(|l| pic <= l.1 && w <= l.2 && h <= l.3 && s <= l.8)
                        .map(|l| l.0)
                        .ok_or(Error::LevelLimit);
                    assert_eq!(rate_level(w, h, 600, None, s), want, "{w}x{h} {s}");
                }
            }
        }
    }

    /// The tile checks with a given layout: a last tile column or row cropped below 8
    /// samples, or a frame below 16, fits no level; 8 tiles at 150 frames per second need
    /// MaxTiles 16 (3.0), at 120 MaxTiles 8 holds; more tiles than the size's level allows
    /// raise the level; a layout spec 5.9.15 does not allow is `InvalidInput`.
    #[test]
    fn level_for_rate_tile_checks() {
        let t = |cols_log2, rows_log2| TileLayout {
            cols_log2,
            rows_log2,
        };
        let limit = Err(Error::LevelLimit);
        assert_eq!(level_for_rate(132, 64, 600, None, 1, t(1, 0)), limit);
        assert_eq!(level_for_rate(136, 64, 600, None, 1, t(1, 0)), Ok(0));
        assert_eq!(level_for_rate(64, 132, 600, None, 1, t(0, 1)), limit);
        assert_eq!(level_for_rate(64, 136, 600, None, 1, t(0, 1)), Ok(0));
        assert_eq!(level_for_rate(15, 64, 600, None, 1, t(0, 0)), limit);
        assert_eq!(level_for_rate(64, 15, 600, None, 1, t(0, 0)), limit);
        assert_eq!(level_for_rate(16, 16, 600, None, 1, t(0, 0)), Ok(0));
        // 200x72 is 4x2 superblocks: (2, 1) is 8 tiles, the last column 8 wide.
        assert_eq!(level_for_rate(200, 72, 600, None, 120, t(2, 1)), Ok(0));
        assert_eq!(level_for_rate(200, 72, 600, None, 150, t(2, 1)), Ok(4));
        // 640x360 in 5 x 3 tiles: above 2.1's MaxTiles 8, so 3.0 (MaxTiles 16).
        assert_eq!(level_for_rate(640, 360, 600, Some(20), 30, t(3, 2)), Ok(4));
        assert_eq!(
            level_for_rate(64, 64, 600, None, 1, t(1, 0)),
            Err(Error::InvalidInput("tile layout out of range"))
        );
        // The still picture layout of 4096x769 (1x4) ends in a tile row of 1 sample: no level.
        // The video layout (4x1) has rows of 769 samples: 5.0, the level of the size.
        assert_eq!(
            level_for_rate(4096, 769, 600, None, 1, tile_layout(4096, 769)),
            limit
        );
        assert_eq!(rate_level(4096, 769, 600, None, 1), Ok(12));
        // 65x8256 (2x129 superblocks): 2x2 (tiles of 1x65 superblocks, below 1x4's 2x33)
        // would end in a column of 1 sample, so the video layout is 1x4: 6.0, the size's level.
        assert_eq!(rate_level(65, 8256, 600, None, 1), Ok(16));
    }

    /// `k` decoded frames per unit: 1 is `level_for_rate`; the decode samples, `s`, tiles and
    /// tile area scale with `k`, the display rate does not. 1920x1080 at 30 fps (gap 20 of 600)
    /// is 4.0 at `k` 1 (62,208,000 <= 77,856,768) and 4.1 at 2 (124,416,000 <= 155,713,536);
    /// at 60 fps 4.1 and 5.0 (248,832,000 <= 273,715,200), and 5.1 at `k` 3.
    #[test]
    fn level_for_rate_k_frames() {
        let l = |w, h, g, s, k| level_for_rate_k(w, h, 600, Some(g), s, video_tile_layout(w, h), k);
        for (w, h, g, s) in [
            (640, 360, 20, 30),
            (1920, 1080, 10, 60),
            (1920, 1080, 5, 120),
        ] {
            assert_eq!(l(w, h, g, s, 1), rate_level(w, h, 600, Some(g), s));
            assert_eq!(l(w, h, g, s, 0), l(w, h, g, s, 1));
        }
        assert_eq!(l(1920, 1080, 20, 30, 1), Ok(8));
        assert_eq!(l(1920, 1080, 20, 30, 2), Ok(9));
        assert_eq!(l(1920, 1080, 10, 60, 1), Ok(9));
        assert_eq!(l(1920, 1080, 10, 60, 2), Ok(12));
        assert_eq!(l(1920, 1080, 10, 60, 3), Ok(13));
        // Header rate: 151 shown frames a second is 4.0 at `k` 1, 302 headers at `k` 2: no level.
        assert_eq!(l(640, 360, 4, 151, 1), Ok(8));
        assert_eq!(l(640, 360, 4, 151, 2), Err(Error::LevelLimit));
    }

    /// A `level` given is written as `seq_level_idx` (tier 0) and in `av1C`, whatever the
    /// size, in both sequence header forms.
    #[test]
    fn sequence_header_given_level() {
        for p in cases() {
            for level in [0u8, 9, 14] {
                let q = SeqParams {
                    level: Some(level),
                    ..p
                };
                let s = SequenceHeader::parse(&sequence_header(&q).unwrap(), 0).unwrap();
                assert_eq!((s.seq_level_idx[0], s.seq_tier[0]), (level, 0));
                assert_eq!(av1c(&q).unwrap()[1] & 0x1f, level);
            }
        }
    }
}
