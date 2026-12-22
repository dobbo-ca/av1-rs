//! The public entry point of the encoder: the input checks, the two passes over the tiles with
//! the filter search between them, the headers and the temporal unit.

use super::Layout;
use super::bitwriter::{BitWriter, obu_head, write_obu};
use super::filters::{self, Filters};
use super::headers::{
    FrameParams, SeqParams, TileLayout, av1c, check_seq, frame_header, level_for_rate,
    level_for_rate_k, sequence_header, tile_layout, video_tile_layout,
};
use super::motion::{self, Luma};
use super::rdo::lambda;
use super::tile::{TileEncoder, TileOut};
use crate::bits::BitReader;
use crate::cdf::CdfContext;
use crate::consts::{
    ALTREF_FRAME, EIGHTTAP, GOLDEN_FRAME, LAST_FRAME, LAST2_FRAME, METADATA_TYPE_HDR_CLL,
    METADATA_TYPE_HDR_MDCV, METADATA_TYPE_ITUT_T35, MI_SIZE, NUM_REF_FRAMES, OBU_FRAME,
    OBU_METADATA, OBU_SEQUENCE_HEADER, PRIMARY_REF_NONE, REFS_PER_FRAME, SWITCHABLE,
    TOTAL_REFS_PER_FRAME,
};
use crate::decoder::{self, RefSnapshot, check_cancel, init_frame_cdfs, save_end_cdfs};
use crate::error::Error;
use crate::frame::{Booked, Charged, FrameState, RefFrame};
use crate::header::{FrameHeader, RefState, skip_mode_frames};
use crate::ledger::Ledger;
use crate::parallel::{lock, read_lock, with_team, write_lock};
use crate::seq::SequenceHeader;
use crate::simd::Simd;
use crate::{ColorInfo, Limits, Metadata};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

/// An image to encode: samples, not RGB (colour conversion is the caller's).
#[derive(Debug, Clone, Copy)]
pub struct Image<'a> {
    /// Width in luma samples, 1 to 65536.
    pub width: u32,
    /// Height in luma samples, 1 to 65536.
    pub height: u32,
    /// 8 or 10.
    pub bit_depth: u8,
    pub layout: Layout,
    /// Y, U, V, one `u16` per sample at every bit depth; U and V empty for [`Layout::Mono`].
    /// Plane `p` holds `rows` rows of `cols` samples, row `y` starting at
    /// `planes[p][y * strides[p]]`, where `cols` x `rows` is the luma size for Y and 4:4:4
    /// chroma, and half of it rounded up for 4:2:0 chroma.
    pub planes: [&'a [u16]; 3],
    /// The row stride of each plane, in samples, at least the plane width.
    pub strides: [usize; 3],
    /// The colour description written to the sequence header as given.
    pub color: ColorInfo,
}

/// How hard the encoder searches. It changes the search, never the bitstream format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Speed {
    Slow,
    #[default]
    Default,
    /// About 1.3x to 1.5x faster than `Default` for about 1% to 3% more bytes at the same
    /// quality: `Default`'s search with two more early exits in the partition search. Meant for
    /// a quick first encode that a `Default` encode later replaces. The exits apply to colour
    /// images only: for `Layout::Mono` it is the same as `Default`.
    Quick,
    Fast,
}

/// What to encode and how.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EncodeOptions {
    /// 0 (smallest) to 100 (best, still lossy); default 85.
    pub quality: u8,
    pub speed: Speed,
    /// `true` (default): a still picture (`still_picture` and `reduced_still_picture_header`
    /// 1), as AVIF uses. `false`: a full sequence header and a shown key frame.
    pub still_picture: bool,
    /// `None` (default): `seq_level_idx` is the lowest level whose picture size limits hold.
    /// `Some`: the level [`choose_level`] gives for the frame size, this timing and the video
    /// tile layout (Main tier), in the sequence header and `av1C`; `LevelLimit` when
    /// none fits. Needs `still_picture` `false` (`InvalidInput` otherwise). Give every frame of a stream the same value, so every sequence header of the
    /// stream is the same. With `Some` the frame also takes the video tile layout
    /// (docs/inter-encoder.md step T2): the spec minimum while its largest tile holds at most
    /// 256 superblocks (one tile up to 256), as with `None`; above, 4 tiles, else 8, of at most
    /// 256 superblocks where they suffice (`video_tile_layout` has the full rule).
    pub video: Option<VideoTiming>,
}

impl Default for EncodeOptions {
    fn default() -> Self {
        Self {
            quality: DEFAULT_QUALITY,
            speed: Speed::Default,
            still_picture: true,
            video: None,
        }
    }
}

/// The presentation timing of a whole video, which sets its level (spec Annex A.3): times are
/// in ticks, `timescale` ticks per second.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VideoTiming {
    /// Ticks per second; not 0.
    pub timescale: u32,
    /// The smallest gap between the presentation times of two consecutive frames, in ticks;
    /// `None` for a video of fewer than 2 frames.
    pub min_gap: Option<u64>,
    /// The most frames whose presentation times lie in any window `(p - timescale, p]`, `p`
    /// the presentation time of a frame.
    pub max_frames_per_second: u32,
}

/// The lowest AV1 level from 2.0, Main tier, as `seq_level_idx` (`(major - 2) * 4 + minor`),
/// whose limits (spec Annex A.3) hold for a video of `width` x `height` frames with `timing`,
/// coded with the tile layout `tiles_log2` (`(TileColsLog2, TileRowsLog2)`, uniform spacing;
/// `None`: the layout [`encode`] uses for this size with `video`, docs/inter-encoder.md step
/// T2). Each temporal unit decodes one frame and carries one frame header ([`choose_level_depth`]
/// budgets hidden frames). The checks, in exact integers, with `W*H` the picture size, `ts` the
/// timescale, `g` the smallest gap and `s` the most frames in 1 s:
///
/// - picture size: `W*H <= MaxPicSize`, `W <= MaxHSize`, `H <= MaxVSize`;
/// - headers: `s <= MaxHeaderRate`;
/// - sample rates over the smallest gap (when `g` is given; there is no 1 s window):
///   `W*H*ts` at most `MaxDisplayRate*g` and `MaxDecodeRate*g`; and the minimum presentation interval
///   `MinFrameTime = MaxDecodeRate / (MaxHeaderRate * MaxDisplayRate)` s, as `g *
///   MaxHeaderRate * MaxDisplayRate >= ts * MaxDecodeRate`;
/// - tiles: `NumTiles <= MaxTiles`, `TileCols <= MaxTileCols`, `NumTiles * s <= MaxTiles *
///   120`; and at every level a frame at least 16 x 16, cropped tiles at least 8 x 8, tiles
///   other than the rightmost at least 64 wide, `TileWidth <= 4096`, `TileWidth * TileHeight
///   <= 4096 * 2304`, and `MaxTileSizeInLumaSamples * s <= 588,251,136`.
///
/// `MinFrameTime` is 1/120 s at 2.0 to 3.1 and 297/87,040 s (about 3.41 ms) to 11/3000 s from
/// 4.0, so a gap below 297/87,040 s fits no level, however small the picture. The bitrate limits (MainMbps, MainCR) are the encoder's
/// output, not checked here.
///
/// # Errors
/// `WidthLimit`, `HeightLimit`, `PixelLimit` for a size over `limits`; `InvalidInput` for a
/// size outside 1..=65536, `timescale` 0, or a tile layout that spec 5.9.15 does not allow;
/// `LevelLimit` when no level up to 6.3 fits, also when the tile layout (for `None`, the
/// encoder's own) fails a check that holds at no level, e.g. a last tile row or column under
/// 8 samples, which only a width or height that is not a multiple of 8 can give.
pub fn choose_level(
    width: u32,
    height: u32,
    timing: &VideoTiming,
    tiles_log2: Option<(u8, u8)>,
    limits: &Limits,
) -> Result<u8, Error> {
    level_with_frames(width, height, timing, tiles_log2, 1, limits)
}

/// [`choose_level`] for a temporal unit of `depth + 1` decoded frames (`depth` hidden frames
/// per unit, each also carrying a frame header), at the deepest `depth` up to `max_depth`
/// whose level is at most `ceiling` (a `seq_level_idx`): `(level, depth)`. The decode samples
/// over the smallest gap, the frame headers per second, the tiles per second and the tile area
/// per second count every decoded frame, so they grow with `depth`; the display rate and the
/// minimum presentation interval count shown frames and do not. The level at depth 0 is
/// `choose_level`'s.
///
/// # Errors
/// Those of [`choose_level`]; `LevelLimit` also when the level at depth 0 is above `ceiling`.
pub fn choose_level_depth(
    width: u32,
    height: u32,
    timing: &VideoTiming,
    tiles_log2: Option<(u8, u8)>,
    ceiling: u8,
    max_depth: u8,
    limits: &Limits,
) -> Result<(u8, u8), Error> {
    let base = choose_level(width, height, timing, tiles_log2, limits)?;
    if base > ceiling {
        return Err(Error::LevelLimit);
    }
    for depth in (1..=max_depth).rev() {
        let k = u32::from(depth) + 1;
        match level_with_frames(width, height, timing, tiles_log2, k, limits) {
            Ok(level) if level <= ceiling => return Ok((level, depth)),
            _ => {}
        }
    }
    Ok((base, 0))
}

/// [`choose_level`] with `k` decoded frames per temporal unit.
fn level_with_frames(
    width: u32,
    height: u32,
    timing: &VideoTiming,
    tiles_log2: Option<(u8, u8)>,
    k: u32,
    limits: &Limits,
) -> Result<u8, Error> {
    check_limits(width, height, limits)?;
    if !(1..=65536).contains(&width) || !(1..=65536).contains(&height) {
        return Err(Error::InvalidInput("width or height outside 1..=65536"));
    }
    let tiles = match tiles_log2 {
        Some((cols_log2, rows_log2)) => TileLayout {
            cols_log2,
            rows_log2,
        },
        None => video_tile_layout(width, height),
    };
    level_for_rate_k(
        width,
        height,
        timing.timescale,
        timing.min_gap,
        timing.max_frames_per_second,
        tiles,
        k,
    )
}

/// `WidthLimit`, `HeightLimit`, `PixelLimit` for a size over `limits`.
pub(crate) fn check_limits(width: u32, height: u32, limits: &Limits) -> Result<(), Error> {
    if width > limits.max_width {
        return Err(Error::WidthLimit);
    }
    if height > limits.max_height {
        return Err(Error::HeightLimit);
    }
    if u64::from(width) * u64::from(height) > limits.max_pixels {
        return Err(Error::PixelLimit);
    }
    Ok(())
}

/// The result of [`encode`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Encoded {
    /// One temporal unit (spec Section 5 format): a temporal delimiter OBU, the sequence header
    /// OBU, the metadata OBUs given to [`encode_with_metadata`] (none for [`encode`]) and the
    /// frame OBU.
    pub obus: Vec<u8>,
    /// The whole sequence header OBU, the same bytes as in `obus`: with `av1c` it is what an
    /// AVIF `av1C` box needs (`configOBUs`).
    pub sequence_header: Vec<u8>,
    /// The first four bytes of an `av1C` box (AV1-ISOBMFF 2.3.3).
    pub av1c: [u8; 4],
}

impl Encoded {
    /// `obus` without its temporal delimiter: an ISOBMFF sample or AVIF item.
    pub fn sample(&self) -> &[u8] {
        self.obus.get(2..).unwrap_or_default()
    }
}

/// Test hooks of the encoder (feature `fuzzing`, `av1::fuzzing::encode_debug`).
#[derive(Debug, Clone, Copy, Default)]
pub struct DebugHooks<'a> {
    /// Sets the cancel flag after this many superblock rows (counted over all tiles).
    pub cancel_after_sb_rows: Option<u32>,
    /// Counts the superblock rows that start with the cancel flag set (0 while every tile
    /// checks the flag before each row).
    pub rows_after_cancel: Option<&'a AtomicU32>,
    /// `DC_PRED`, the largest transform size and `DCT_DCT` for every block.
    pub fixed_modes: bool,
    /// `PARTITION_NONE` at 64x64 plus the forced splits at the frame edges.
    pub fixed_partition: bool,
    /// No filter search: loop filter and CDEF strengths 0, as before the search existed.
    pub no_filters: bool,
    /// The tile layout `(cols_log2, rows_log2)` instead of the one the size gives; a layout the
    /// spec or the level does not allow is `InvalidInput`.
    pub tile_layout_log2: Option<(u8, u8)>,
    /// Every block of an inter frame is `skip` with one reference, `GLOBALMV` on `LAST_FRAME`,
    /// at the partition of `fixed_partition`, with no search (`av1::fuzzing::encode_video_debug`).
    pub inter_skip: bool,
    /// The pruning rules of the inter mode decision (docs/inter-encoder.md step 5b); `None` is
    /// the speed's default, `Prune::DEFAULT`. `Speed::Slow` takes no rule, whatever is set,
    /// except the tool bits of step 10 (`Prune::CDFS` and `Prune::FILTERS`), which every speed
    /// reads per frame. `Prune::MFMV` is decided once per stream, when the video encoder is
    /// built (`VideoEncoder::new_with`), and every frame follows it.
    pub prune: Option<Prune>,
    /// The motion compensation and the SATD of an inter frame on the scalar tier, not
    /// `simd::best()` (the ablation of docs/inter-encoder.md step 5c). The output is the same.
    pub scalar_inter: bool,
    /// Counts the sub-pixel motion searches per reference (`LAST_FRAME`, `LAST2_FRAME`,
    /// `LAST3_FRAME`, `GOLDEN_FRAME`; docs/inter-encoder.md steps 6 and 6b): one per block and
    /// reference whose sub-pixel search ran (half sample, then quarter; at `Fast` only the
    /// reference ranked first by integer cost with `Prune::BESTSUB`, else half sample only). The
    /// output is the same.
    pub subpel_counts: Option<&'a [AtomicU64; 4]>,
    /// Counts the candidates of the inter mode decision (docs/inter-encoder.md step 7):
    /// single-reference, compound (skip mode not among them) and skip mode candidates, then the
    /// blocks searched (a block tried in several partitions counts once per try). The output is
    /// the same.
    pub cand_counts: Option<&'a [AtomicU64; 4]>,
    /// Counts the luma transform blocks of the non-skip inter blocks as the stream codes them
    /// (docs/inter-encoder.md step 9; not in the searches' trials): `[0]` those of
    /// `txfm_split` depth 1, `[1]` of depth 2, `[2]` those coded with a FLIPADST type (any of
    /// the seven: `FLIPADST_DCT`, `DCT_FLIPADST`, `FLIPADST_FLIPADST`, `ADST_FLIPADST`,
    /// `FLIPADST_ADST`, `V_FLIPADST`, `H_FLIPADST`), `[3]` those coded with `IDTX` on a transform
    /// with a side of 32. A block with no coefficient (`all_zero`) counts as `DCT_DCT`. All
    /// stay 0 where the transform search does not run (every speed but `Slow`). The output is
    /// the same.
    pub inter_tx_counts: Option<&'a [AtomicU64; 4]>,
    /// Counts the inter blocks that code `interp_filter` as the stream codes them
    /// (docs/inter-encoder.md step 10, `Prune::FILTERS`), per filter: `EIGHTTAP`,
    /// `EIGHTTAP_SMOOTH`, `EIGHTTAP_SHARP`. All stay 0 in a frame without switchable filters.
    /// The output is the same.
    pub filter_counts: Option<&'a [AtomicU64; 3]>,
    /// Counts the temporal motion vector projection (docs/inter-encoder.md step 10,
    /// `Prune::MFMV`): `[0]` the frames committed with `use_ref_frame_mvs` 1 (the video
    /// encoder's, once per frame), `[1]` the inter blocks written whose motion vector stack
    /// differs from the one without the motion field (a rate cap's retries count again). Both
    /// stay 0 without `Prune::MFMV`. The output is the same.
    pub mfmv_counts: Option<&'a [AtomicU64; 2]>,
    /// Counts the residual trials of the inter mode decision (docs/benchmarks.md): `[0]` the
    /// trials run (one per distinct mode, reference, vector and filter reaching the residual
    /// pass; with `Prune::MODEL` they predict and measure skip, and only the 2 of least score
    /// per block code a residual, in a second trial that `[0]` does not count again), `[1]` of
    /// them that coded a residual, `[2]` that skip settled (no residual coded), `[3]` the
    /// candidates answered from another candidate's shared trial, `[4]` the blocks searched,
    /// `[5..11]` the blocks with 1, 2, 3-4, 5-8, 9-16 and more than 16 trials. The output is
    /// the same.
    pub trial_counts: Option<&'a [AtomicU64; 11]>,
    /// Wall time in nanoseconds of the partition search (no clock is read when unset): `[0..5]`
    /// the search of the blocks of side 64, 32, 16, 8 and 4, children included, `[5..10]` the
    /// coding of the blocks of the partitions other than split, by the side of their parent
    /// square, `[10 + 10 * d + p]` the trials of partition `p` (`PARTITION_NONE` 0 to
    /// `PARTITION_VERT_4` 9) of the squares of depth `d` (0 for side 64 to 4 for side 4),
    /// children included, `[60]` the integer motion search on `LAST_FRAME` and `[61]` on the
    /// other references, `[62]` the intra search of the blocks of inter frames
    /// (`TileEncoder::code_block`), `[63]` of that the blocks counted in `[0]` of
    /// `iparent_counts` (so with it set too; with `Prune::INTRAPARENT` on those blocks skip the
    /// intra search and add no time) and `[64]` the sub-pixel search. The output is the same.
    pub part_ns: Option<&'a [AtomicU64; 65]>,
    /// The work of the partition search by depth `d` (0 to 4 for sides 64, 32, 16, 8 and 4)
    /// and partition `p` (`PARTITION_NONE` 0 to `PARTITION_VERT_4` 9), every frame: `[0..5]`
    /// the squares searched, `[5..10]` the blocks coded for the partitions other than split, by
    /// the side of their parent square, `[10 + 10 * d + p]` the trials of `p` (a trial a rule
    /// skips is not counted) and `[60 + 10 * d + p]` the squares whose winner is `p`. The
    /// output is the same.
    pub part_counts: Option<&'a [AtomicU64; 110]>,
    /// The squares where the `Prune::RECT16` test runs, whether the bit is on or not (16x16,
    /// gated search, a split into four 8x8 inter blocks): `[0]` how many, `[1]` of
    /// them where it skips `PARTITION_HORZ` and `[2]` where `PARTITION_HORZ` won, `[3]` where it
    /// skips `PARTITION_VERT` and `[4]` where `PARTITION_VERT` won. With the bit off nothing is
    /// skipped, so `[2]` and `[4]` count the winners the rule would lose. The output is the
    /// same.
    pub rect_counts: Option<&'a [AtomicU64; 5]>,
    /// The blocks where the `Prune::REFRANK` test runs, whether the bit is on or not (more
    /// references than `Prune::new_refs`, each other than `LAST_FRAME` with a seed in range):
    /// `[0]` how many, `[1]` of them where the reference it takes out ranks among the `new_refs`
    /// kept and `[2]` where it ranks first. With the bit off nothing is taken out, so `[1]` and
    /// `[2]` count the blocks the rule would change. The output is the same.
    pub rank_counts: Option<&'a [AtomicU64; 3]>,
    /// The squares of side 64 and 32 of the inter frames, not at `Slow`, that try
    /// `PARTITION_NONE` first, with the largest block side the previous frame had in the same
    /// 32x32 cell (the largest of up to 4 cells for side 64): bucket 0 for 64, 1 for 32, 2 for 16
    /// and 3 for at most 8. At `(side * 4 + bucket) * 6` (side 0 for 64, 1 for 32): `[0]` the
    /// squares, `[1]` those where `PARTITION_NONE` won, `[2]` where `PARTITION_HORZ` or
    /// `PARTITION_VERT` won, `[3]` where the `PARTITION_NONE` block ended the search, `[4]` the
    /// nanoseconds of the `PARTITION_NONE` trials and `[5]` of the `PARTITION_HORZ` and
    /// `PARTITION_VERT` trials. Nothing is counted for the first frame of a stream (no previous
    /// frame) or without a previous frame's map. The output is the same.
    pub tdepth_counts: Option<&'a [AtomicU64; 48]>,
    /// The squares of `tdepth_counts` where the previous frame's block side is at most half of
    /// the square's side, by the change class of the frame (0 after a key frame, else 1 to 6 by
    /// the mean SAD of the pre-pass per sample of the quarter-scale luma, in 8-bit units: below
    /// 1, 2, 4, 8, 16 and more): `[2 * class]` how many and `[2 * class + 1]` of them where
    /// `PARTITION_NONE` won. Set together with `tdepth_counts`. The output is the same.
    pub tdepth_cut: Option<&'a [AtomicU64; 14]>,
    /// The blocks of the intra search of the inter frames (`TileEncoder::code_block`): `[0]`
    /// those whose enclosing square's `PARTITION_NONE` block (tried before them) is inter, with
    /// an inter cost below 2048 thousandths of a bit per luma sample and no intra block above
    /// or to the left in the tile, `[1]` of them
    /// where the intra cost is not above the inter cost, and `[2]` all the blocks searched there
    /// (not the coding of a decided block). With `Prune::INTRAPARENT` on, the blocks of `[0]`
    /// skip the intra search: they count in `[0]` and `[2]`, and `[1]` stays 0. The output is
    /// the same.
    pub iparent_counts: Option<&'a [AtomicU64; 3]>,
    /// The noise estimate of the temporal filter (docs/inter-encoder.md 2.1, `Prune::TF`):
    /// each call of the video encoder that runs it stores the sigma (Q8, 8-bit units) of its
    /// hidden frame's source here, filtered or not. Nothing is stored without `Prune::TF` or
    /// for a frame with too few pixels to estimate. The output is the same.
    #[cfg_attr(not(feature = "unstable-video"), allow(dead_code))]
    pub tf_sigma: Option<&'a AtomicU64>,
}

/// The pruning rules of the inter mode decision (docs/inter-encoder.md steps 5b, 5c, 6b and 7)
/// and the tool bits of step 10: a mask of rules and the bounds of the measured ones. No rule
/// but `CDFS` applies to an intra frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Prune {
    /// The rules on, a sum of `INTRA`, `CHROMA`, `REUSE`, `NEWREFS`, `COMPREFS`, `CDFS`,
    /// `FILTERS`, `MFMV`, `MODEL`, `RECT16`, `REFRANK`, `INTRAPARENT`, `SUBPEL5`, `BESTSUB` and
    /// `TF`.
    pub rules: u32,
    /// `INTRA`: the margin in 1/16 by which the best intra score must lose to the inter one.
    pub intra_margin: u16,
    /// `NEWREFS` and `COMPREFS`: how many references of a block, the least integer search
    /// costs first, are kept: with `NEWREFS` they keep their `NEWMV` candidate and sub-pixel
    /// search, with `COMPREFS` only pairs of them are tried as compound references (0 keeps
    /// none, 4 or more keeps every one).
    pub new_refs: u16,
}

impl Prune {
    /// No intra search past its scoring stage when the inter score wins by `intra_margin`.
    pub const INTRA: u32 = 1;
    /// No chroma intra search when the luma intra cost already loses to inter (RD-safe).
    pub const CHROMA: u32 = 8;
    /// The winning inter candidate's prediction is kept, not made again (exact).
    pub const REUSE: u32 = 16;
    /// `NEWMV` and the sub-pixel search only for the `new_refs` references of least integer
    /// search cost; every reference keeps `GLOBALMV`, `NEARESTMV` and `NEARMV` (gated).
    pub const NEWREFS: u32 = 128;
    /// A compound pair (docs/inter-encoder.md step 7) only when both its references are among
    /// the `new_refs` of least integer search cost; skip mode is not bounded (gated).
    pub const COMPREFS: u32 = 256;
    /// Not a prune but a frame tool of docs/inter-encoder.md step 10 (a1), measured as a rule:
    /// every frame of a video stream saves its frame-end CDFs and an inter frame codes with
    /// LAST's (`primary_ref_frame` 0), but every rate and decision reads a second set that
    /// starts from the defaults and adapts over the same symbols, so the decisions and the
    /// reconstruction are those without `CDFS`; only the bytes change. Decided per frame from
    /// `DebugHooks::prune`, so it applies at `Speed::Slow` too; no effect without `video`.
    pub const CDFS: u32 = 512;
    /// A tool of docs/inter-encoder.md step 10, not a prune: switchable interpolation filters
    /// in every inter frame (`is_filter_switchable` 1), each inter block that codes
    /// `interp_filter` choosing `EIGHTTAP`, `EIGHTTAP_SMOOTH` or `EIGHTTAP_SHARP` (measured).
    /// Read once per frame, so at every speed, `Slow` too.
    pub const FILTERS: u32 = 2048;
    /// A tool of docs/inter-encoder.md step 10 (b), not a prune: the temporal motion vector
    /// projection. The sequence header sets `enable_ref_frame_mvs`, every inter frame saves its
    /// motion vectors and codes `use_ref_frame_mvs` 1, so the stacks of its blocks hold the
    /// projected candidates (measured). Decided once per stream, from `DebugHooks::prune` when
    /// the encoder is built, so it applies at every speed; no effect without `video`.
    pub const MFMV: u32 = 4096;
    /// Only the 2 distinct residual trials of least SATD score code a residual (gated).
    pub const MODEL: u32 = 32;
    /// At 16x16 in the gated search, after a split into four 8x8 inter blocks, `PARTITION_HORZ`
    /// is tried only where the top pair and the bottom pair each merge, `PARTITION_VERT` only
    /// where the left pair and the right pair do: the same references and vectors within one
    /// sample (gated). A quarter coded intra keeps both.
    pub const RECT16: u32 = 8192;
    /// With more references than `new_refs`, the integer motion search past the seeds is not
    /// run on the reference other than `LAST_FRAME` whose best seed scores highest; it gets no
    /// `NEWMV` and ranks last (gated).
    pub const REFRANK: u32 = 16384;
    /// A block of an inter frame searched inside a partition other than `PARTITION_NONE` of a
    /// square whose `PARTITION_NONE` block is inter skips the intra search and codes its inter
    /// winner, unless the block above or to the left in the tile is intra or its inter cost is
    /// not below 2048 thousandths of a bit per luma sample (gated).
    pub const INTRAPARENT: u32 = 32768;
    /// The sub-pixel motion search scores 5 points per step, not 8: the neighbours above, left,
    /// right and below, then the one diagonal between the cheaper of above and below and the
    /// cheaper of left and right, ties to above and to left (gated).
    pub const SUBPEL5: u32 = 65536;
    /// At `Speed::Fast` only the reference of least integer search cost gets the sub-pixel
    /// search, with the quarter step too; the other searched references keep their integer
    /// vector for `NEWMV` (gated; no effect at the other speeds).
    pub const BESTSUB: u32 = 131072;
    /// Not a prune but an encoder tool of docs/inter-encoder.md 2.1: the temporal filter of the
    /// depth-1 hidden frame's source luma, where its noise estimate reaches the gate. Read per
    /// call, so at every speed; no effect at depth 0. Not in `DEFAULT`.
    pub const TF: u32 = 262144;
    /// Every rule (2, 4, 64 and 1024 are free: `SPLIT` of step 5b, `KEEP`, `REFS` of step 6 and
    /// the split bit of step 10 (a1); 32, once `FLOOR` of step 5c, is `MODEL`; the bits from
    /// 524288 up have no rule).
    #[cfg_attr(not(feature = "fuzzing"), allow(dead_code))]
    pub const ALL: u32 = Prune::INTRA
        | Prune::CHROMA
        | Prune::REUSE
        | Prune::NEWREFS
        | Prune::COMPREFS
        | Prune::CDFS
        | Prune::FILTERS
        | Prune::MFMV
        | Prune::MODEL
        | Prune::RECT16
        | Prune::REFRANK
        | Prune::INTRAPARENT
        | Prune::SUBPEL5
        | Prune::BESTSUB
        | Prune::TF;
    /// The rules that passed their review: no split prune did (`SPLIT` in step 5b, the one of
    /// step 5c); `NEWREFS` passed its gate at `new_refs` 3 (docs/inter-encoder.md step 6b);
    /// `COMPREFS` bounds the compound pairs of step 7 from the start, at the same `new_refs`.
    /// `FILTERS`, `CDFS`, `MFMV` (step 10), `MODEL`, `RECT16`, `REFRANK`, `INTRAPARENT`,
    /// `SUBPEL5` and `BESTSUB` are kept, so the mask is 261049, `ALL` without `TF`; 129977 is the
    /// same without `BESTSUB`, 64441 without that and `SUBPEL5`, 31673 without those and
    /// `INTRAPARENT`, 15289 without those and `REFRANK`, 7097 without those and `RECT16`, 3001
    /// without those and `MFMV`, 2489 without those and `CDFS`, and 441 without those and
    /// `FILTERS`.
    pub const DEFAULT: Prune = Prune {
        rules: Prune::INTRA
            | Prune::CHROMA
            | Prune::REUSE
            | Prune::NEWREFS
            | Prune::COMPREFS
            | Prune::CDFS
            | Prune::FILTERS
            | Prune::MFMV
            | Prune::MODEL
            | Prune::RECT16
            | Prune::REFRANK
            | Prune::INTRAPARENT
            | Prune::SUBPEL5
            | Prune::BESTSUB,
        intra_margin: 8,
        new_refs: 3,
    };
    /// No rule: the full decision of step 5.
    pub const OFF: Prune = Prune {
        rules: 0,
        ..Prune::DEFAULT
    };
}

/// `EncodeOptions::default().quality`: the lowest quality (in steps of 5) whose SSIMULACRA2 on
/// the quality job's photographs was at least 80 at the 5th percentile for 8 and 10 bit,
/// 4:2:0 and 4:4:4, when every bit depth and layout had the map `255 - 254 * quality / 100`
/// (8-bit 4:2:0 was the last to reach it; `tests/parity/enc-quality.sh`, docs/parity.md).
const DEFAULT_QUALITY: u8 = 85;

/// `base_q_idx` at `DEFAULT_QUALITY`, per bit depth (8, 10) and layout (4:2:0, 4:4:4, Mono),
/// from the same sweep: 2 to 3 below the qindex at which the 5th percentile crossed
/// SSIMULACRA2 80 (colour) or alpha PSNR 45 dB (`Mono`), interpolated between the swept values.
/// 10-bit 4:4:4 is 3 lower (57 before RDOQ), which keeps its 5th percentile at or above the
/// lowest group's of the encoder before RDOQ.
const DEFAULT_Q_IDX: [[u8; 3]; 2] = [[45, 55, 27], [51, 54, 37]];

/// `base_q_idx` of `quality` (0..=100) for the bit depth and layout: 255 at 0, the
/// `DEFAULT_Q_IDX` entry at `DEFAULT_QUALITY`, 1 at 100, linear in between.
pub(crate) fn base_q_idx(quality: u8, bit_depth: u8, layout: Layout) -> u8 {
    let q = u32::from(quality.min(100));
    let d = u32::from(DEFAULT_QUALITY);
    let k = u32::from(DEFAULT_Q_IDX[usize::from(bit_depth > 8)][layout as usize]);
    let v = if q <= d {
        255 - (255 - k) * q / d
    } else {
        k - (k - 1) * (q - d) / (100 - d)
    };
    v as u8
}

/// The `InvalidInput` checks of an image and its options. The sizes are checked first, so the
/// plane checks run on a valid size and bit depth.
fn check_input(img: &Image<'_>, opts: &EncodeOptions, seq: &SeqParams) -> Result<(), Error> {
    if opts.quality > 100 {
        return Err(Error::InvalidInput("quality above 100"));
    }
    if opts.video.is_some() && opts.still_picture {
        return Err(Error::InvalidInput("video needs still_picture false"));
    }
    check_seq(seq)?;
    check_planes(img)
}

/// The `InvalidInput` checks of the planes of `img`, whose size and bit depth are valid.
pub(crate) fn check_planes(img: &Image<'_>) -> Result<(), Error> {
    let max = (1u16 << img.bit_depth) - 1;
    let sub = usize::from(img.layout == Layout::Yuv420);
    let num_planes = if img.layout == Layout::Mono { 1 } else { 3 };
    for p in 0..3 {
        let (plane, stride) = (img.planes[p], img.strides[p]);
        if p >= num_planes {
            if !plane.is_empty() {
                return Err(Error::InvalidInput("U or V plane not empty for Mono"));
            }
            continue;
        }
        let s = if p == 0 { 0 } else { sub };
        let w = (img.width as usize + s) >> s;
        let h = (img.height as usize + s) >> s;
        if stride < w {
            return Err(Error::InvalidInput("stride below the plane width"));
        }
        let need = stride
            .checked_mul(h - 1)
            .and_then(|n| n.checked_add(w))
            .ok_or(Error::InvalidInput("plane size overflows"))?;
        let plane = plane
            .get(..need)
            .ok_or(Error::InvalidInput("plane too short"))?;
        if plane
            .chunks(stride)
            .any(|row| row.iter().take(w).any(|&v| v > max))
        {
            return Err(Error::InvalidInput("sample above (1 << bit_depth) - 1"));
        }
    }
    Ok(())
}

/// Encodes `img` as one AV1 key frame.
///
/// The size limits of `limits` are checked before anything else, the input next, and every
/// working buffer is charged to `max_alloc` before it is allocated. The tiles of a frame over
/// 1 MP run on up to `max_threads` threads; the output is the same for every thread count.
/// Cancel is checked once per superblock row of each tile and before each filter stage.
///
/// # Errors
/// `WidthLimit`, `HeightLimit`, `PixelLimit` for an image over `limits`; `InvalidInput` for an
/// image or options the encoder cannot encode (a size outside 1..=65536, a bit depth other
/// than 8 or 10, a plane too short or a stride below its width, a sample above
/// `(1 << bit_depth) - 1`, U or V not empty for `Mono`, `quality` above 100, a colour
/// description `color_config` cannot carry, `video` with `still_picture`); with `video`, the
/// errors of [`choose_level`] (`InvalidInput` for `timescale` 0, `LevelLimit`); `AllocLimit`,
/// `OutOfMemory`; `Cancelled`.
pub fn encode(
    img: &Image<'_>,
    opts: &EncodeOptions,
    limits: &Limits,
    cancel: &AtomicBool,
) -> Result<Encoded, Error> {
    encode_with_metadata(img, opts, &[], limits, cancel)
}

/// [`encode`] with metadata OBUs (spec 5.8) in the temporal unit: one per item of `metadata`,
/// in order, after the sequence header OBU and before the frame OBU, each with
/// `obu_has_size_field` 1 and no extension. The payload is written as given, then
/// `trailing_bits( )`; a decode gives the items back unchanged in [`crate::Frame::metadata`].
///
/// `metadata_type` 1 (HDR CLL) needs a payload of 4 bytes, 2 (HDR MDCV) one of 24 bytes, 4
/// (ITU-T T.35) a country code (two bytes when the first is 0xFF); 6 to 31 (unregistered user
/// private) take any payload, empty included. Every other type is `InvalidInput`. The items,
/// each counted as its payload plus `size_of::<Metadata>()` as the decoder counts what it keeps,
/// may take at most `limits.max_metadata` bytes, so the output also decodes under `limits`; the
/// metadata OBUs are charged to `max_alloc` with the rest of the output.
///
/// # Errors
/// As [`encode`]; also `InvalidInput` for a `metadata_type` or a payload size above, and
/// `MetadataLimit` for items over `max_metadata`.
pub fn encode_with_metadata(
    img: &Image<'_>,
    opts: &EncodeOptions,
    metadata: &[Metadata],
    limits: &Limits,
    cancel: &AtomicBool,
) -> Result<Encoded, Error> {
    encode_frame(img, opts, metadata, limits, cancel, &DebugHooks::default()).map(|(e, _)| e)
}

/// The OBU header, `obu_size` and `metadata_type` of the metadata OBU of `m` (spec 5.8.1): the
/// OBU is these bytes, `m.payload` and `trailing_bits( )` (one byte, 0x80).
///
/// # Errors
/// `InvalidInput` for a type or payload size [`encode_with_metadata`] does not take, or an OBU
/// above `u32::MAX` bytes.
fn metadata_head(m: &Metadata) -> Result<Vec<u8>, Error> {
    let len = m.payload.len();
    let ok = match m.metadata_type {
        METADATA_TYPE_HDR_CLL => len == 4,
        METADATA_TYPE_HDR_MDCV => len == 24,
        METADATA_TYPE_ITUT_T35 => m.payload.first().is_some_and(|&c| c != 0xff || len >= 2),
        6..=31 => true,
        _ => return Err(Error::InvalidInput("metadata_type not supported")),
    };
    if !ok {
        return Err(Error::InvalidInput(
            "metadata payload size wrong for its type",
        ));
    }
    let mut w = BitWriter::new();
    w.leb128(m.metadata_type);
    let ty = w.into_bytes();
    let size = ty
        .len()
        .checked_add(len)
        .and_then(|n| n.checked_add(1))
        .ok_or(Error::InvalidInput("OBU too large"))?;
    let mut head = obu_head(OBU_METADATA, size)?;
    head.extend_from_slice(&ty);
    Ok(head)
}

/// The bytes `metadata` counts against `limits.max_metadata`: each item's payload plus
/// `size_of::<Metadata>()`, as the decoder counts what it keeps, so a stream encoded under
/// `limits` also decodes under them.
///
/// # Errors
/// `InvalidInput` as [`metadata_head`]; `MetadataLimit` above `max_metadata`.
pub(crate) fn metadata_bytes(metadata: &[Metadata], limits: &Limits) -> Result<usize, Error> {
    let mut len = 0usize;
    for m in metadata {
        metadata_head(m)?;
        len = m
            .payload
            .len()
            .checked_add(size_of::<Metadata>())
            .and_then(|n| n.checked_add(len))
            .filter(|&n| n <= limits.max_metadata)
            .ok_or(Error::MetadataLimit)?;
    }
    Ok(len)
}

/// Appends the metadata OBUs of `metadata` to `obus`, in order.
///
/// # Errors
/// `InvalidInput` as [`metadata_head`].
pub(crate) fn metadata_obus(obus: &mut Vec<u8>, metadata: &[Metadata]) -> Result<(), Error> {
    for m in metadata {
        obus.extend_from_slice(&metadata_head(m)?);
        obus.extend_from_slice(&m.payload);
        obus.push(0x80); // trailing_bits( )
    }
    Ok(())
}

/// What [`encode_frame`] leaves besides the bytes, for the test hooks.
#[cfg_attr(not(feature = "fuzzing"), allow(dead_code))]
pub(crate) struct FrameOut {
    /// The frame state, whose `CurrFrame` is the reconstruction after the in-loop filters.
    pub fs: FrameState,
    /// The sum of the RD cost of the coded blocks (pass 1, before the filters).
    pub rd_cost: u64,
    /// The most tile encodes that ran at once.
    pub max_live_threads: usize,
    /// The frame header parameters written, the filter strengths among them.
    pub fp: FrameParams,
    /// The decoder's parse of the frame header written.
    #[cfg_attr(not(feature = "unstable-video"), allow(dead_code))]
    pub fh: FrameHeader,
}

/// What a frame of a video stream adds to [`encode_frame_in`]: the header fields of order hints
/// and inter frames, and the reference slots. [`encode_frame`] passes those of a lone key frame.
pub(crate) struct FrameCtx<'a> {
    /// [`SeqParams::order_hints`].
    pub order_hints: bool,
    /// [`FrameParams::order_hint`].
    pub order_hint: u8,
    /// [`FrameParams::inter`]; `None` for a key frame.
    pub inter: Option<(u8, [u8; REFS_PER_FRAME])>,
    /// The header half of the slots, which the frame header is parsed against (a clone of it:
    /// the parse changes what it is given).
    pub refs: &'a RefState,
    /// The pixel half of the slots: an inter frame's `FrameState::refs` are those its
    /// `ref_frame_idx` name.
    pub store: &'a [Option<Arc<RefFrame>>; NUM_REF_FRAMES],
    /// Bytes of `max_alloc` the caller holds already (a stream's buffers).
    pub preload: usize,
    /// The luma of `LAST_FRAME` reduced by `motion::reduce4` (rows of `width.div_ceil( 4 )`
    /// samples), which the motion search's pre-pass reads; empty for none (no pre-pass).
    pub last_quarter: &'a [u16],
    /// [`SeqParams::ref_frame_mvs`]: the stream's `Prune::MFMV`, which every inter frame follows.
    pub ref_frame_mvs: bool,
    /// The previous frame's partition by 32x32 cell (`VideoEncoder::last_sides`), for
    /// `DebugHooks::tdepth_counts`; empty for none.
    pub last_sides: &'a [u8],
    /// The previous frame was a key frame.
    pub after_key: bool,
    /// [`FrameParams::show_frame`]: false for a hidden frame.
    pub show_frame: bool,
    /// Subtracted from the `base_q_idx` of the quality (at least 1 is left): a hidden frame's
    /// better quality.
    pub q_offset: u8,
    /// The `seq_level_idx` of a video stream's sequence header; `None`: the level of the
    /// frame's size, timing and tile layout at one frame per temporal unit.
    pub level: Option<u8>,
}

/// A stage of a frame on its team ([`encode_frame_in`]): item `i` is tile `i` of pass 1
/// (`Tile`) or of pass 2 (`Replay`), or item `i` of a stage of the filters (`Filter`).
#[derive(Debug, Clone, Copy)]
enum Job {
    Tile,
    Replay,
    Filter(filters::Job),
}

/// The frame header of `fp` (with `byte_alignment( )`, as in an `OBU_FRAME`), and the
/// decoder's parse of it against a clone of `refs`, which the decoder processes take.
fn frame_header_bytes(
    sp: &SeqParams,
    fp: &FrameParams,
    seq: &SequenceHeader,
    refs: &RefState,
) -> Result<(Vec<u8>, FrameHeader), Error> {
    let mut w = BitWriter::new();
    frame_header(&mut w, sp, fp)?;
    w.f(((8 - w.bit_len() % 8) % 8) as u32, 0);
    let header = w.into_bytes();
    let fh = FrameHeader::parse(&mut BitReader::new(&header), seq, &mut refs.clone(), 0, 0)?;
    // A `skip_mode_present` written where the parse reads none (or the reverse) could still
    // parse.
    if fh.reference_select != fp.reference_select
        || fh.skip_mode_present != fp.skip_mode_present.unwrap_or(false)
    {
        return Err(Error::Invalid("compound flags parsed back otherwise"));
    }
    let filter = if fp.switchable { SWITCHABLE } else { EIGHTTAP };
    if !fh.frame_is_intra && fh.interpolation_filter != filter {
        return Err(Error::Invalid("interpolation filter parsed back otherwise"));
    }
    if fh.use_ref_frame_mvs != fp.use_ref_frame_mvs {
        return Err(Error::Invalid("use_ref_frame_mvs parsed back otherwise"));
    }
    let prf = if fp.load_last_cdfs {
        0
    } else {
        PRIMARY_REF_NONE
    };
    if fh.primary_ref_frame != prf || fh.disable_frame_end_update_cdf == fp.end_update_cdf {
        return Err(Error::Invalid("CDF flags parsed back otherwise"));
    }
    Ok((header, fh))
}

/// The part of `img` from luma sample (`x0`, `y0`) on, both multiples of 64: the source of a
/// tile state ([`FrameState::new_tile`]), whose coordinates start there.
fn sub_image<'a>(img: &Image<'a>, x0: usize, y0: usize) -> Result<Image<'a>, Error> {
    let outside = Error::Invalid("tile outside the image");
    let mut s = *img;
    s.width = u32::try_from(x0)
        .ok()
        .and_then(|x| img.width.checked_sub(x))
        .ok_or(outside)?;
    s.height = u32::try_from(y0)
        .ok()
        .and_then(|y| img.height.checked_sub(y))
        .ok_or(outside)?;
    let sub = usize::from(img.layout == Layout::Yuv420);
    for (p, (plane, &stride)) in s.planes.iter_mut().zip(&img.strides).enumerate() {
        let full: &'a [u16] = plane;
        if full.is_empty() {
            continue;
        }
        let shift = if p == 0 { 0 } else { sub };
        let at = (y0 >> shift)
            .checked_mul(stride)
            .and_then(|v| v.checked_add(x0 >> shift))
            .ok_or(outside)?;
        *plane = full.get(at..).ok_or(outside)?;
    }
    Ok(s)
}

/// [`encode`] with test hooks; also returns the frame state, the RD cost, the thread count and
/// the header parameters ([`FrameOut`]).
///
/// Pass 1 searches and reconstructs the tiles (when there are several, each on its own tile
/// state, merged into the frame state after it); the filter search (`crate::enc::filters`)
/// then sets the loop filter and CDEF parameters, and when `cdef_bits` is not 0 pass 2 codes
/// the tiles again from their records with `cdef_idx` (on tile states as pass 1). Last the
/// decoder's loop filter and CDEF turn `CurrFrame` into the decoder's output. Every stage runs
/// on one team of at most `max_threads` threads (`Job`): the tiles of a pass take a thread
/// each, the filters split the frame as the decoder's threaded wrapup does, and the output is
/// the same for every thread count.
pub(crate) fn encode_frame(
    img: &Image<'_>,
    opts: &EncodeOptions,
    metadata: &[Metadata],
    limits: &Limits,
    cancel: &AtomicBool,
    hooks: &DebugHooks,
) -> Result<(Encoded, FrameOut), Error> {
    let (refs, store) = (RefState::default(), Default::default());
    let ctx = FrameCtx {
        order_hints: false,
        order_hint: 0,
        inter: None,
        refs: &refs,
        store: &store,
        preload: 0,
        last_quarter: &[],
        ref_frame_mvs: false,
        last_sides: &[],
        after_key: false,
        show_frame: true,
        q_offset: 0,
        level: None,
    };
    encode_frame_in(img, opts, metadata, limits, cancel, hooks, &ctx)
}

/// The pre-pass of docs/inter-encoder.md 4.5 for the luma of `img` against `last4`, LAST's luma
/// reduced by `motion::reduce4`: the vector of each 64x64 superblock of the frame in raster
/// order (`motion::prepass`), the sum of the SAD of those vectors and the samples of the reduced
/// luma. The result is booked on `charged`, the reduced source on the ledger until the pre-pass
/// ends.
///
/// # Errors
/// `AllocLimit` / `OutOfMemory`.
fn prepass(
    img: &Image<'_>,
    last4: &[u16],
    ledger: &Arc<Ledger>,
    charged: &mut Charged,
) -> Result<(Vec<[i16; 2]>, u64, usize), Error> {
    let (w, h) = (img.width as usize, img.height as usize);
    let (w4, h4, n4) = motion::quarter_size(w, h).ok_or(Error::AllocLimit)?;
    let sb_cols = w.div_ceil(64);
    let n = sb_cols
        .checked_mul(h.div_ceil(64))
        .ok_or(Error::AllocLimit)?;
    let mut out = charged.vec::<[i16; 2]>(n)?;
    let mut scratch = Charged::new(ledger);
    let mut src4 = scratch.vec::<u16>(n4)?;
    let src = Luma {
        px: img.planes[0],
        stride: img.strides[0],
        w,
        h,
    };
    motion::reduce4(src, &mut src4);
    let s4 = Luma {
        px: &src4,
        stride: w4,
        w: w4,
        h: h4,
    };
    let l4 = Luma { px: last4, ..s4 };
    let sad = motion::prepass(s4, l4, &mut out, sb_cols);
    Ok((out, sad, n4))
}

/// [`encode_frame`] for a frame of a video stream: the header fields, the reference slots and
/// the bytes already held of `ctx`. Only a key frame's unit carries the sequence header.
pub(crate) fn encode_frame_in(
    img: &Image<'_>,
    opts: &EncodeOptions,
    metadata: &[Metadata],
    limits: &Limits,
    cancel: &AtomicBool,
    hooks: &DebugHooks,
    ctx: &FrameCtx<'_>,
) -> Result<(Encoded, FrameOut), Error> {
    // Nothing is read or allocated for an image over the limits.
    check_limits(img.width, img.height, limits)?;
    let mut sp = SeqParams {
        width: img.width,
        height: img.height,
        bit_depth: img.bit_depth,
        layout: img.layout,
        color: img.color,
        still_picture: opts.still_picture,
        level: None,
        order_hints: ctx.order_hints,
        ref_frame_mvs: ctx.ref_frame_mvs,
    };
    check_input(img, opts, &sp)?;
    let metadata_len = metadata_bytes(metadata, limits)?;
    let tiles = match hooks.tile_layout_log2 {
        Some((cols_log2, rows_log2)) => TileLayout {
            cols_log2,
            rows_log2,
        },
        None if opts.video.is_some() => video_tile_layout(img.width, img.height),
        None => tile_layout(img.width, img.height),
    };
    if let Some(v) = &opts.video {
        sp.level = Some(match ctx.level {
            Some(level) => level,
            None => level_for_rate(
                img.width,
                img.height,
                v.timescale,
                v.min_gap,
                v.max_frames_per_second,
                tiles,
            )?,
        });
    }
    // docs/inter-encoder.md step 10 (a), `Prune::CDFS`, decided here for the frame (at every
    // speed): every frame of a video stream saves its frame-end CDFs, and an inter frame loads
    // LAST's where LAST's slot saved some.
    let rules = hooks.prune.unwrap_or(Prune::DEFAULT).rules;
    let cdfs = opts.video.is_some() && rules & Prune::CDFS != 0;
    let last_idx = ctx.inter.and_then(|(_, idx)| idx.first().copied());
    let last = last_idx.and_then(|i| ctx.store.get(usize::from(i)));
    let last_saved = last
        .and_then(Option::as_ref)
        .is_some_and(|f| f.saved.cdfs.is_some());
    let mut fp = FrameParams {
        // At least 1 (not lossless): `base_q_idx` is 1 at quality 100.
        base_q_idx: base_q_idx(opts.quality, img.bit_depth, img.layout)
            .saturating_sub(ctx.q_offset)
            .max(1),
        delta_q_u_dc: 0,
        delta_q_u_ac: 0,
        // Loop filter and CDEF off in pass 1; the filter search sets them.
        loop_filter_level: [0; 4],
        loop_filter_sharpness: 0,
        cdef_damping_minus_3: 0,
        cdef_bits: 0,
        cdef_y: [0; 8],
        cdef_uv: [0; 8],
        tiles,
        order_hint: ctx.order_hint,
        inter: ctx.inter,
        reference_select: false,
        skip_mode_present: None,
        // docs/inter-encoder.md step 10: a tool bit, read here for the frame (so at every
        // speed), not from the rules of the tiles, which are off at `Slow`.
        switchable: ctx.inter.is_some() && rules & Prune::FILTERS != 0,
        load_last_cdfs: cdfs && last_saved,
        end_update_cdf: cdfs,
        // docs/inter-encoder.md step 10 (b): every inter frame of a stream with the tool.
        use_ref_frame_mvs: ctx.inter.is_some() && ctx.ref_frame_mvs,
        show_frame: ctx.show_frame,
    };
    let seq_payload = sequence_header(&sp)?;
    let seq = SequenceHeader::parse(&seq_payload, 0)?;
    // docs/inter-encoder.md step 7: `reference_select` where a compound pair of the search,
    // (LAST, LAST2) or (LAST, GOLDEN), or (LAST, ALTREF) of a frame after a hidden frame (a
    // search pair, also its skip mode pair) names two different frames (not in the first frame
    // after a key frame, whose slots all hold it; ALTREF is GOLDEN's slot elsewhere), and then
    // `skip_mode_present` wherever `skipModeAllowed` is 1.
    if let Some((_, idx)) = ctx.inter {
        let frame = |r: usize| {
            let slot = r.checked_sub(LAST_FRAME).and_then(|k| idx.get(k));
            let slot = slot.and_then(|&i| ctx.store.get(usize::from(i)));
            slot.and_then(Option::as_ref)
        };
        let differ = |a: usize, b: usize| match (frame(a), frame(b)) {
            (Some(x), Some(y)) => !Arc::ptr_eq(x, y),
            _ => false,
        };
        fp.reference_select = differ(LAST_FRAME, LAST2_FRAME)
            || differ(LAST_FRAME, GOLDEN_FRAME)
            || differ(LAST_FRAME, ALTREF_FRAME);
        if fp.reference_select {
            // `OrderHints[ LAST_FRAME + i ]`, as the parse sets them.
            let mut hints = [0u32; TOTAL_REFS_PER_FRAME];
            for (h, &i) in hints.iter_mut().skip(LAST_FRAME).zip(&idx) {
                let slot = ctx.refs.slots.get(usize::from(i));
                *h = slot.map_or(0, |s| s.ref_order_hint);
            }
            let allowed = skip_mode_frames(&seq, u32::from(ctx.order_hint), &hints);
            fp.skip_mode_present = allowed.map(|_| true);
        }
    }
    let (_, fh) = frame_header_bytes(&sp, &fp, &seq, ctx.refs)?;
    // An inter frame's tiles predict from the references; with `DebugHooks::inter_skip` every
    // block is `skip` with `GLOBALMV` on `LAST_FRAME`, at the partition of `fixed_partition`.
    let inter = !fh.frame_is_intra;
    let inter_skip = hooks.inter_skip && inter;
    let ledger = Arc::new(Ledger::default());
    ledger.reset(limits.max_alloc, ctx.preload)?;
    let mut fs = FrameState::new(&fh, &seq, &ledger)?;
    // The references of an inter frame, in the frame state and in every tile state, as the
    // decoder gives them.
    let refs: [Option<Arc<RefFrame>>; REFS_PER_FRAME] = if fh.frame_is_intra {
        Default::default()
    } else {
        let slot = |i: usize| ctx.store.get(i).and_then(Option::clone);
        fh.ref_frame_idx.map(slot)
    };
    fs.refs = refs.clone();
    // docs/inter-encoder.md step 10 (b), `Prune::MFMV`: an inter frame of the stream saves its
    // motion vectors (spec 7.19, filled after the tiles), and one with `use_ref_frame_mvs`
    // first projects those of its references (spec 7.9), as the decoder does.
    if ctx.ref_frame_mvs && inter {
        let n8 = (fs.mi_rows >> 1)
            .checked_mul(fs.mi_cols >> 1)
            .ok_or(Error::AllocLimit)?;
        fs.saved.mv_field = Some(Booked::mv_field(n8, &ledger)?);
    }
    if fh.use_ref_frame_mvs
        && let Some(snap) = RefSnapshot::take(&fh, ctx.refs, ctx.store)?
    {
        decoder::motion_field(&mut fs, &fh, &seq, &snap, cancel)?;
    }
    let mf = fs.motion_field.clone();
    ledger.reserve(size_of::<CdfContext>())?;
    let mut frame_cdf = CdfContext::new_boxed();
    // As the decoder sets them up: the CDFs LAST saved with `primary_ref_frame` 0, else the
    // defaults for `base_q_idx` (`PRIMARY_REF_NONE` is past the references). With
    // `Prune::CDFS` the frame saves them, and after the tiles the exit CDFs of tile
    // `context_update_tile_id` replace them (spec 7.4).
    let prev = refs.get(fh.primary_ref_frame).and_then(Option::as_ref);
    init_frame_cdfs(&mut frame_cdf, &fh, prev.map(|f| &f.saved))?;
    if cdfs {
        fs.prepare_saved_cdfs(&frame_cdf)?;
    }
    // `Prune::CDFS` where the frame loads LAST's CDFs: the tiles decide on the defaults
    // for `base_q_idx`, as without `Prune::CDFS`, and code with `frame_cdf`
    // (`TileEncoder::code_with`). Elsewhere both sets would be the same, so there is one.
    let split = if fp.load_last_cdfs {
        ledger.reserve(size_of::<CdfContext>())?;
        let mut defaults = CdfContext::new_boxed();
        init_frame_cdfs(&mut defaults, &fh, None)?;
        Some(defaults)
    } else {
        None
    };
    let decide_cdf = split.as_deref().unwrap_or(&frame_cdf);
    // The pre-pass of the motion search, over the whole frame before the tiles, so that its
    // vectors depend on neither the tiles nor the thread count.
    let mut vectors_charged = Charged::new(&ledger);
    let (vectors, sad_sum, n4) = if inter && !inter_skip && !ctx.last_quarter.is_empty() {
        prepass(img, ctx.last_quarter, &ledger, &mut vectors_charged)?
    } else {
        (Vec::new(), 0, 0)
    };
    // `DebugHooks::tdepth_cut`: the change class of the frame from the pre-pass (0 after a key
    // frame, else 1 to 6 by the mean SAD per quarter-scale sample at 8 bits).
    let tdepth_class = if hooks.tdepth_counts.is_some() && !ctx.last_sides.is_empty() {
        let sad = sad_sum >> seq.bit_depth.saturating_sub(8);
        let m = sad.checked_div(n4 as u64).unwrap_or(0);
        match m {
            _ if ctx.after_key => 0,
            0 => 1,
            1 => 2,
            2..4 => 3,
            4..8 => 4,
            8..16 => 5,
            _ => 6,
        }
    } else {
        0
    };

    let ti = &fh.tile_info;
    let num_tiles = ti
        .tile_cols
        .checked_mul(ti.tile_rows)
        .ok_or(Error::AllocLimit)?;
    // The result list of the tiles, and the one it is collected into after the passes.
    ledger.reserve(num_tiles.saturating_mul(2 * size_of::<Option<TileOut>>()))?;
    let sb_rows = AtomicU32::new(0);
    let (live, peak) = (AtomicUsize::new(0), AtomicUsize::new(0));
    // Tile `t` of the frame on the state `tfs` (tile `(row, col)` of it) with the source `src`.
    let tile = |tfs: &mut FrameState, src: &Image<'_>, (row, col)| -> Result<TileOut, Error> {
        let mut te = TileEncoder::new(row, col, decide_cdf, tfs, &fh, &seq, src)?;
        if split.is_some() {
            te.code_with(&frame_cdf)?;
        }
        te.fixed_modes = hooks.fixed_modes;
        te.fixed_partition = hooks.fixed_partition || inter_skip;
        te.speed = opts.speed;
        te.prune = if opts.speed == Speed::Slow {
            Prune::OFF
        } else {
            hooks.prune.unwrap_or(Prune::DEFAULT)
        };
        if hooks.scalar_inter && inter {
            te.simd = Simd::scalar();
        }
        te.prepass = &vectors;
        te.subpel_counts = hooks.subpel_counts;
        te.cand_counts = hooks.cand_counts;
        te.inter_tx_counts = hooks.inter_tx_counts;
        te.filter_counts = hooks.filter_counts;
        te.mfmv_counts = hooks.mfmv_counts;
        te.trial_counts = hooks.trial_counts;
        te.part_ns = hooks.part_ns;
        te.part_counts = hooks.part_counts;
        te.rect_counts = hooks.rect_counts;
        te.rank_counts = hooks.rank_counts;
        te.last_sides = ctx.last_sides;
        te.tdepth_class = tdepth_class;
        te.tdepth_counts = hooks.tdepth_counts;
        te.tdepth_cut = hooks.tdepth_cut;
        te.iparent_counts = hooks.iparent_counts;
        te.keep_cdf = cdfs;
        if inter {
            te.start_inter(inter_skip)?;
        }
        te.encode_tile(
            cancel,
            hooks.cancel_after_sb_rows,
            hooks.rows_after_cancel,
            &sb_rows,
        )
    };
    // One team for every stage of the frame (`parallel::with_team`): the tiles of pass 1, the
    // filter search, the tiles of pass 2 and the in-loop filters. At most `max_threads` threads
    // and no more than the most items a stage has (the tiles, or the row bands of the filters):
    // with one thread nothing is spawned and every stage runs here, in item order.
    let bands = fs.mi_rows.div_ceil(16);
    let threads = limits.max_threads.max(1).min(num_tiles.max(bands));
    let filt = Filters::new(&fs, img, &seq, &fh, cancel, threads)?;
    let fs = RwLock::new(fs);
    let mut slots = Vec::new();
    slots
        .try_reserve_exact(num_tiles)
        .map_err(|_| Error::OutOfMemory)?;
    slots.resize_with(num_tiles, || None);
    let outs: Mutex<Vec<Option<TileOut>>> = Mutex::new(slots);
    // The header of pass 2 and of the final filters, set after the filter search.
    let fh2: OnceLock<FrameHeader> = OnceLock::new();
    // Pass 1 of tile `t` on its own tile state, merged into the frame state after it.
    let pass1 = |t: usize| -> Result<(), Error> {
        peak.fetch_max(live.fetch_add(1, Ordering::Relaxed) + 1, Ordering::Relaxed);
        let (row, col) = (t / ti.tile_cols, t % ti.tile_cols);
        let r = FrameState::new_tile(&fh, &seq, &ledger, row, col).and_then(|mut tfs| {
            tfs.refs = refs.clone();
            tfs.motion_field = mf.clone();
            let src = sub_image(img, tfs.mi_col0 * MI_SIZE, tfs.mi_row0 * MI_SIZE)?;
            let out = tile(&mut tfs, &src, (0, 0))?;
            write_lock(&fs).merge_tile(&tfs, 64);
            Ok(out)
        });
        live.fetch_sub(1, Ordering::Relaxed);
        let out = r?;
        if let Some(slot) = lock(&outs).get_mut(t) {
            *slot = Some(out);
        }
        Ok(())
    };
    // Pass 2 of tile `t` on the state `tfs` (tile (0, 0) of it): the blocks of pass 1 from the
    // tile's records, with `cdef_idx`; its bytes replace those of pass 1.
    let replay = |t: usize, tfs: &mut FrameState| -> Result<(), Error> {
        let fh = fh2
            .get()
            .ok_or(Error::Invalid("pass 2 without its header"))?;
        let src = sub_image(img, tfs.mi_col0 * MI_SIZE, tfs.mi_row0 * MI_SIZE)?;
        let steps = lock(&outs)
            .get_mut(t)
            .and_then(Option::as_mut)
            .map(|o| std::mem::take(&mut o.3.list));
        let mut te = TileEncoder::new(0, 0, decide_cdf, tfs, fh, &seq, &src)?;
        if split.is_some() {
            te.code_with(&frame_cdf)?;
        }
        te.steps = steps.ok_or(Error::Invalid("pass 2 without the records"))?;
        te.replay = Some(0);
        // As in pass 1, so whatever the write path reads of the speed matches.
        te.speed = opts.speed;
        if hooks.scalar_inter && inter {
            te.simd = Simd::scalar();
        }
        // The exit CDFs of the final pass are those the frame saves.
        te.keep_cdf = cdfs;
        if inter {
            te.start_inter(inter_skip)?;
        }
        let (bytes, charged, _, _, cdf) = te.encode_tile(cancel, None, None, &sb_rows)?;
        let mut g = lock(&outs);
        let out = g
            .get_mut(t)
            .and_then(Option::as_mut)
            .ok_or(Error::Invalid("pass 2 without the records"))?;
        ledger.release(out.1);
        (out.0, out.1, out.4) = (bytes, charged, cdf);
        Ok(())
    };
    // Pass 2 of tile `t` on its own tile state, which starts with the frame's `cdef_idx` of the
    // tile, merged into the frame state after it. The tile reads nothing else of the state that
    // it has not written itself: a position it has not coded yet reads `IsInters` 0 on a new
    // tile state as on the frame state after the fill below, and it reads no other tile.
    let pass2 = |t: usize| -> Result<(), Error> {
        check_cancel(cancel)?;
        let fh = fh2
            .get()
            .ok_or(Error::Invalid("pass 2 without its header"))?;
        let (row, col) = (t / ti.tile_cols, t % ti.tile_cols);
        let mut tfs = FrameState::new_tile(fh, &seq, &ledger, row, col)?;
        tfs.refs = refs.clone();
        tfs.motion_field = mf.clone();
        tfs.cdef_idx_from(&read_lock(&fs));
        replay(t, &mut tfs)?;
        write_lock(&fs).merge_tile(&tfs, 64);
        Ok(())
    };
    let item = |job: Job, i: usize| match job {
        Job::Tile => pass1(i),
        Job::Replay => pass2(i),
        Job::Filter(j) => filt.item(&read_lock(&fs), j, i),
    };
    let item: &(dyn Fn(Job, usize) -> Result<(), Error> + Sync) = &item;
    let (header, rd_cost) = with_team(threads, item, |team| -> Result<_, Error> {
        let run = |j, n| team.run(Job::Filter(j), n);
        if num_tiles == 1 {
            peak.store(1, Ordering::Relaxed);
            let out = tile(&mut write_lock(&fs), img, (0, 0))?;
            if let Some(slot) = lock(&outs).get_mut(0) {
                *slot = Some(out);
            }
        } else {
            team.run(Job::Tile, num_tiles)?;
        }
        let rd_cost = lock(&outs)
            .iter()
            .flatten()
            .fold(0u64, |s, o| s.saturating_add(o.2));

        if !hooks.no_filters {
            let lambda = lambda(fh.base_q_idx, seq.bit_depth);
            filt.search(&fs, &run, opts.speed, lambda, &mut fp)?;
        }
        let (header, fh) = frame_header_bytes(&sp, &fp, &seq, ctx.refs)?;
        let fh = fh2.get_or_init(|| fh);
        if fp.cdef_bits > 0 {
            // Pass 2: the same blocks with `cdef_idx`, from the records. A position not coded
            // yet must read `IsInters` 0 again, as the motion vector scan takes it ("not
            // written").
            if inter {
                write_lock(&fs).is_inters.fill(false);
            }
            if num_tiles == 1 {
                check_cancel(cancel)?;
                replay(0, &mut write_lock(&fs))?;
            } else {
                team.run(Job::Replay, num_tiles)?;
            }
        }
        // The decoder's in-loop filters (spec 7.14, 7.15) on the reconstruction.
        filt.finish(&fs, &run, fh)?;
        check_cancel(cancel)?;
        Ok((header, rd_cost))
    })?;
    let mut fs = fs.into_inner().unwrap_or_else(|e| e.into_inner());
    let fh = fh2
        .into_inner()
        .ok_or(Error::Invalid("frame without its header"))?;
    // Spec 7.19, for the next frames' projections (nothing without the field).
    crate::mfmv::motion_field_storage(&mut fs, &fh, &seq);
    let mut outs: Vec<TileOut> = outs
        .into_inner()
        .unwrap_or_else(|e| e.into_inner())
        .into_iter()
        .collect::<Option<_>>()
        .ok_or(Error::Invalid("work item skipped"))?;
    // The frame end update (spec 7.4) as the decoder makes it, from the exit CDFs of the final
    // pass of tile `context_update_tile_id`, picked by index: the same for every thread count.
    if cdfs {
        let t = fh.tile_info.context_update_tile_id;
        let exit = outs.get(t).and_then(|o| o.4.as_deref());
        // The header says the frame end update is on: without the exit CDFs the saved set would
        // be the frame's start, which the decoder does not save.
        if exit.is_none() {
            return Err(Error::Invalid("tile without its exit CDFs"));
        }
        save_end_cdfs(&mut fs.saved, exit, &fh, t);
    }

    // frame_obu( ): the header, then tile_group_obu( ). With more than one tile:
    // tile_start_and_end_present_flag 0 and byte_alignment( ) (one zero byte), then
    // tile_size_minus_1 in TileSizeBytes (4, as the header writes) before every tile but the
    // last.
    let tile_bytes = outs.iter().fold(0usize, |s, o| s.saturating_add(o.0.len()));
    let sizes = if num_tiles > 1 {
        (num_tiles - 1).saturating_mul(4).saturating_add(1)
    } else {
        0
    };
    let payload_len = header
        .len()
        .saturating_add(sizes)
        .saturating_add(tile_bytes);
    let frame_head = obu_head(OBU_FRAME, payload_len)?;
    // A few dozen bytes, inside the ledger's allowance for small allocations.
    let mut sequence_header = Vec::new();
    write_obu(&mut sequence_header, OBU_SEQUENCE_HEADER, &seq_payload)?;
    // A key frame's unit carries the sequence header, an inter frame's does not.
    let seq_obu: &[u8] = if fh.frame_is_intra {
        &sequence_header
    } else {
        &[]
    };
    // `obus`, exactly: the temporal delimiter, the sequence header OBU, the metadata OBUs and
    // the frame OBU, whose payload is written in place.
    let obus_len = 2usize
        .saturating_add(seq_obu.len())
        .saturating_add(metadata_len)
        .saturating_add(frame_head.len())
        .saturating_add(payload_len);
    ledger.reserve(obus_len)?;
    let mut obus = Vec::new();
    obus.try_reserve_exact(obus_len)
        .map_err(|_| Error::OutOfMemory)?;
    // The temporal delimiter OBU: obu_type 2, obu_has_size_field, size 0.
    obus.extend_from_slice(&[0x12, 0x00]);
    obus.extend_from_slice(seq_obu);
    metadata_obus(&mut obus, metadata)?;
    obus.extend_from_slice(&frame_head);
    obus.extend_from_slice(&header);
    if num_tiles > 1 {
        obus.push(0);
    }
    for (i, o) in outs.iter().enumerate() {
        if i + 1 < num_tiles {
            let size = u32::try_from(o.0.len().saturating_sub(1))
                .map_err(|_| Error::InvalidInput("tile too large"))?;
            obus.extend_from_slice(&size.to_le_bytes());
        }
        obus.extend_from_slice(&o.0);
    }
    // The tile bytes are in `obus` now.
    for o in outs.drain(..) {
        ledger.release(o.1);
    }
    let encoded = Encoded {
        obus,
        sequence_header,
        av1c: av1c(&sp)?,
    };
    let out = FrameOut {
        fs,
        rd_cost,
        max_live_threads: peak.load(Ordering::Relaxed),
        fp,
        fh,
    };
    Ok((encoded, out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tile::PADDING_CHECKS;

    fn meta(metadata_type: u64, payload: &[u8]) -> Metadata {
        Metadata {
            metadata_type,
            payload: payload.to_vec(),
        }
    }

    /// Encodes a 64x48 8-bit 4:2:0 gradient with `metadata`.
    fn encode_gradient(metadata: &[Metadata], limits: &Limits) -> Result<Encoded, Error> {
        let (w, h) = (64usize, 48usize);
        let y: Vec<u16> = (0..w * h).map(|i| (i % w * 2 + i / w) as u16).collect();
        let uv = vec![128u16; w / 2 * h / 2];
        let img = Image {
            width: w as u32,
            height: h as u32,
            bit_depth: 8,
            layout: Layout::Yuv420,
            planes: [&y, &uv, &uv],
            strides: [w, w / 2, w / 2],
            color: ColorInfo {
                color_primaries: 2,
                transfer_characteristics: 2,
                matrix_coefficients: 2,
                color_range: false,
                chroma_sample_position: 0,
            },
        };
        let opts = EncodeOptions::default();
        encode_with_metadata(&img, &opts, metadata, limits, &AtomicBool::new(false))
    }

    fn decode_one(obus: &[u8], limits: &Limits) -> crate::Frame {
        let mut frames = crate::decode(
            obus,
            crate::Format::Section5,
            &crate::Options::default(),
            limits,
            &AtomicBool::new(false),
        )
        .unwrap();
        assert_eq!(frames.len(), 1);
        frames.pop().unwrap()
    }

    /// Metadata OBUs of every type the encoder writes come back from the decoder byte-equal and
    /// in order, between the sequence header and the frame, and leave the picture unchanged.
    #[test]
    fn metadata_round_trip() {
        let mdcv: Vec<u8> = (0..24).collect();
        let items = [
            meta(6, b"private"),
            meta(6, &[]),
            meta(METADATA_TYPE_HDR_CLL, &[0x03, 0xe8, 0x01, 0x90]),
            meta(METADATA_TYPE_HDR_MDCV, &mdcv),
            meta(METADATA_TYPE_ITUT_T35, &[0xb5, 0x00, 0x3c, 0x00, 0x01]),
            // Payloads that end in 0x80 or zero bytes, as the trailing bits look.
            meta(31, &[0x00, 0x80]),
            meta(7, &[0x80, 0x00, 0x00]),
        ];
        let limits = Limits::default();
        let plain = encode_gradient(&[], &limits).unwrap();
        let with = encode_gradient(&items, &limits).unwrap();
        let types: Vec<u8> = crate::obu::ObuIter::new(&with.obus, crate::Format::Section5)
            .map(|o| {
                let o = o.unwrap();
                assert!(o.header.obu_has_size_field && !o.header.obu_extension_flag);
                o.header.obu_type
            })
            .collect();
        let mut want = vec![2, OBU_SEQUENCE_HEADER];
        want.extend([OBU_METADATA; 7]);
        want.push(OBU_FRAME);
        assert_eq!(types, want);
        // Only the metadata OBUs are added.
        let at = 2 + plain.sequence_header.len();
        assert_eq!(with.obus[..at], plain.obus[..at]);
        assert!(with.obus.ends_with(&plain.obus[at..]));
        assert_eq!(with.sequence_header, plain.sequence_header);
        let limits = Limits::default();
        let (a, b) = (
            decode_one(&plain.obus, &limits),
            decode_one(&with.obus, &limits),
        );
        assert_eq!(b.metadata, items);
        assert!(a.metadata.is_empty());
        assert_eq!(a.planes, b.planes);
    }

    /// The bytes of a metadata OBU head: header 0x2a (type 5, has size), `obu_size` as leb128,
    /// `metadata_type` as leb128.
    #[test]
    fn metadata_head_bytes() {
        assert_eq!(metadata_head(&meta(6, &[1, 2])).unwrap(), [0x2a, 4, 6]);
        assert_eq!(metadata_head(&meta(31, &[])).unwrap(), [0x2a, 2, 31]);
        // obu_size 1 + 200 + 1 = 202 takes two leb128 bytes.
        assert_eq!(
            metadata_head(&meta(6, &[0; 200])).unwrap(),
            [0x2a, 0xca, 0x01, 6]
        );
        let mut w = BitWriter::new();
        w.leb128(300);
        assert_eq!(w.into_bytes(), [0xac, 0x02]);
    }

    #[test]
    fn metadata_errors() {
        let limits = Limits::default();
        for m in [
            meta(0, &[]),
            meta(3, &[0]),
            meta(5, &[0]),
            meta(32, &[]),
            meta(300, &[]),
            meta(METADATA_TYPE_HDR_CLL, &[0; 3]),
            meta(METADATA_TYPE_HDR_MDCV, &[0; 25]),
            meta(METADATA_TYPE_ITUT_T35, &[]),
            meta(METADATA_TYPE_ITUT_T35, &[0xff]),
        ] {
            let r = encode_gradient(std::slice::from_ref(&m), &limits);
            assert!(matches!(r, Err(Error::InvalidInput(_))), "{m:?}: {r:?}");
        }
        // Two items of 10 payload bytes, each counted as the decoder counts it: `max` fits, and
        // decodes under the same limits; one byte less does not.
        let items = [meta(6, &[7; 10]), meta(9, &[8; 10])];
        let max = 2 * (10 + size_of::<Metadata>());
        let at = |max_metadata| Limits {
            max_metadata,
            ..Limits::default()
        };
        let e = encode_gradient(&items, &at(max)).unwrap();
        assert_eq!(decode_one(&e.obus, &at(max)).metadata, items);
        assert_eq!(
            encode_gradient(&items, &at(max - 1)),
            Err(Error::MetadataLimit)
        );
        assert_eq!(encode_gradient(&[], &at(0)).map(|_| ()), Ok(()));
    }

    /// Every tile of the odd-size encodes passes the padding check of the decoder's exit
    /// process (spec 8.2.4): a symbol the encoder writes and the decoder does not read, or the
    /// reverse, at the end of a tile fails it even where the decoded samples agree. Decoded on
    /// one thread, which records the checks.
    #[test]
    fn tile_exit_padding() {
        let mut x = 0x2545_f491_4f6c_dd1du64;
        let limits = Limits {
            max_threads: 1,
            ..Limits::default()
        };
        let cancel = AtomicBool::new(false);
        for (w, h) in [(1u32, 1u32), (1, 65), (65, 1), (63, 63), (130, 67)] {
            for layout in [Layout::Yuv420, Layout::Yuv444, Layout::Mono] {
                for bit_depth in [8u8, 10] {
                    let sub = usize::from(layout == Layout::Yuv420);
                    let np = if layout == Layout::Mono { 1 } else { 3 };
                    let max = (1u64 << bit_depth) - 1;
                    let mut planes: Vec<Vec<u16>> = Vec::new();
                    let mut strides = [0usize; 3];
                    for (p, stride) in strides.iter_mut().enumerate().take(np) {
                        let s = if p == 0 { 0 } else { sub };
                        let (pw, ph) = ((w as usize + s) >> s, (h as usize + s) >> s);
                        *stride = pw;
                        let plane = (0..pw * ph).map(|_| {
                            x ^= x << 13;
                            x ^= x >> 7;
                            x ^= x << 17;
                            (x % (max + 1)) as u16
                        });
                        planes.push(plane.collect());
                    }
                    let mut pl: [&[u16]; 3] = [&[]; 3];
                    for (d, p) in pl.iter_mut().zip(&planes) {
                        *d = p;
                    }
                    let img = Image {
                        width: w,
                        height: h,
                        bit_depth,
                        layout,
                        planes: pl,
                        strides,
                        color: ColorInfo {
                            color_primaries: 2,
                            transfer_characteristics: 2,
                            matrix_coefficients: 2,
                            color_range: false,
                            chroma_sample_position: 0,
                        },
                    };
                    for quality in [75, 100] {
                        let opts = EncodeOptions {
                            quality,
                            still_picture: bit_depth == 8,
                            ..EncodeOptions::default()
                        };
                        let enc = encode(&img, &opts, &limits, &cancel).unwrap();
                        PADDING_CHECKS.with(|v| v.borrow_mut().clear());
                        let frames = crate::decode(
                            &enc.obus,
                            crate::Format::Section5,
                            &crate::Options::default(),
                            &limits,
                            &cancel,
                        )
                        .unwrap();
                        assert_eq!(frames.len(), 1);
                        let checks = PADDING_CHECKS.with(|v| v.take());
                        let what = format!("{w}x{h} {layout:?} {bit_depth}-bit q {quality}");
                        assert!(!checks.is_empty(), "{what}: no tile decoded");
                        assert!(checks.iter().all(|&ok| ok), "{what}: {checks:?}");
                    }
                }
            }
        }
    }
}
