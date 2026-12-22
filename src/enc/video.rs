//! The video encoder (feature `unstable-video`, docs/inter-encoder.md): frames in presentation
//! order; without a hierarchy one temporal unit out per frame at once, with one ([`Hierarchy`])
//! the units of a group of two frames out together, the second frame coded first as a hidden
//! frame; key frames where the caller asks and at an interval; the reference slots, both halves,
//! kept from call to call and changed only when a call is done.

use super::Layout;
use super::api::{
    DebugHooks, EncodeOptions, FrameCtx, FrameOut, Image, Prune, Speed, VideoTiming, base_q_idx,
    check_limits, check_planes, choose_level, choose_level_depth, encode_frame_in, metadata_bytes,
    metadata_obus,
};
use super::bitwriter::{BitWriter, write_obu};
use super::headers::{
    ORDER_HINT_BITS, SeqParams, av1c, sequence_header, show_existing_frame_header,
};
use super::motion::{Luma, quarter_size, reduce4};
use super::tf::{NOISE_MIN_Q8, filter_luma, noise_q8};
use crate::cdf::CdfContext;
use crate::consts::{
    INTER_FRAME, NUM_REF_FRAMES, OBU_FRAME_HEADER, OBU_SEQUENCE_HEADER, REFS_PER_FRAME,
};
use crate::decoder::check_cancel;
use crate::error::Error;
use crate::frame::{FrameState, RefFrame};
use crate::header::{FrameHeader, RefState, get_relative_dist};
use crate::ledger::Ledger;
use crate::seq::SequenceHeader;
use crate::simd::Simd;
use crate::tables::{BLOCK_HEIGHT, BLOCK_WIDTH};
use crate::{ColorInfo, Limits, Metadata};
use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// Distinct frames the reference slots hold at most (docs/inter-encoder.md 4.1): the three
/// latest and the golden frame. At depth 1 a call holds one more while it codes the frame shown
/// after a hidden frame: the hidden frame, beside the slot's old frame.
const HELD_FRAMES: usize = 4;

/// Inter frames from one golden frame to the next.
const GOLDEN_INTERVAL: u64 = 16;

/// What a hidden frame whose source was filtered (`Prune::TF`) takes off the `base_q_idx` of
/// its quality (docs/inter-encoder.md 4.7); one that was not takes nothing off.
const FILTERED_Q_OFFSET: u8 = 0;

/// The picture format of a video stream: every frame has it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VideoFormat {
    /// Width in luma samples, 1 to 65536.
    pub width: u32,
    /// Height in luma samples, 1 to 65536.
    pub height: u32,
    /// 8 or 10.
    pub bit_depth: u8,
    /// `Yuv420` or `Mono` (profile 0); `Yuv444` is `InvalidInput`.
    pub layout: Layout,
    /// Written to the sequence header as given, under the rules of [`crate::encode`].
    pub color: ColorInfo,
}

/// How a video stream is coded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VideoOptions {
    /// 0 (smallest) to 100 (best, still lossy), the scale of [`crate::EncodeOptions`] (85 is its
    /// default).
    pub quality: u8,
    pub speed: Speed,
    /// The timing the level is chosen for ([`crate::choose_level`]), which every frame's `pts`
    /// holds to; `min_gap` must be `Some`.
    pub timing: VideoTiming,
    /// Most frames from one key frame to the next; 0: key frames only where forced.
    pub key_interval: u32,
    /// A byte cap over a sliding window of presentation time; `None`: no cap. Its buffer is
    /// booked at [`VideoEncoder::new`].
    pub rate_cap: Option<RateCap>,
}

/// The frame hierarchy of a video stream (docs/inter-encoder.md 2.1). The default is none: every
/// frame is shown as it is coded (depth 0).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Hierarchy {
    /// 0: every frame shown as it is coded. 1: the inter frames in groups of two, the second
    /// coded first as a hidden frame that the first may reference, where the level allows it
    /// ([`crate::choose_level_depth`]). Above 1 is `InvalidInput`.
    pub max_depth: u8,
    /// The highest `seq_level_idx` the hierarchy may take the stream to (9 is 4.1). A stream
    /// whose level with the hierarchy would be above it is coded at depth 0.
    pub level_ceiling: u8,
}

impl Hierarchy {
    /// No hierarchy: every frame is shown as it is coded (depth 0), whatever the default is.
    pub const FLAT: Hierarchy = Hierarchy {
        max_depth: 0,
        level_ceiling: 0,
    };
}

/// At most `max_bytes` bytes of the units whose `pts` lie in the `window` ticks up to and
/// including a frame's, `(pts - window, pts]` (from 0 while `pts` is below `window`). A unit
/// counts with all of [`Unit::obus`]: the temporal delimiter, the sequence header, the metadata
/// and the frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RateCap {
    /// Not 0.
    pub max_bytes: u64,
    /// In `timing.timescale` ticks; not 0.
    pub window: u64,
}

/// One frame of a video stream.
#[derive(Debug, Clone, Copy)]
pub struct VideoFrame<'a> {
    /// The samples; size, bit depth, layout and colour are the stream's [`VideoFormat`].
    pub image: Image<'a>,
    /// Presentation time in `timing.timescale` ticks, above the previous frame's by at least
    /// `timing.min_gap`.
    pub pts: u64,
    /// Code a key frame (the first frame is always one).
    pub force_key: bool,
    /// Metadata OBUs written in the unit that shows the frame, as
    /// [`crate::encode_with_metadata`] writes them.
    pub metadata: &'a [Metadata],
}

/// The temporal unit that shows one frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Unit {
    /// The temporal delimiter, on a key frame the sequence header, the metadata OBUs and one
    /// `OBU_FRAME` (spec Section 5 format). In a unit with a hidden frame, the hidden frame's
    /// `OBU_FRAME` comes first, right after the temporal delimiter, then the metadata OBUs and
    /// the shown frame's `OBU_FRAME`; a unit that shows a hidden frame holds an
    /// `OBU_FRAME_HEADER` with `show_existing_frame` instead of a frame OBU.
    pub obus: Vec<u8>,
    /// A key frame: a sync sample, which decodes on its own; every other unit depends on the
    /// units before it.
    pub key: bool,
    /// `base_q_idx` of the frame the unit shows (for a unit that shows a hidden frame, the
    /// hidden frame's, coded in the unit before).
    pub base_q_idx: u8,
    /// Presentation time of the shown frame, in `timing.timescale` ticks.
    pub pts: u64,
    /// Some later frame may depend on a frame of this unit (`refresh_frame_flags` not 0).
    pub referenced: bool,
    /// The number of frames decoded from this unit: 1; 2 with a hidden frame; 0 for a
    /// `show_existing_frame`.
    pub decoded: u32,
}

impl Unit {
    /// `obus` without its temporal delimiter: an ISOBMFF sample.
    pub fn sample(&self) -> &[u8] {
        self.obus.get(2..).unwrap_or_default()
    }
}

/// A video stream encoder: one [`VideoEncoder::encode`] call per frame, in presentation order,
/// each returning the temporal units that are ready, and [`VideoEncoder::flush`] for the units
/// still held at the end. Without a hierarchy each call returns the frame's own unit (no delay)
/// and `flush` none; at depth 1 ([`Hierarchy`]) a frame may wait for the next one. The frames
/// between key frames are inter frames.
#[derive(Debug)]
pub struct VideoEncoder {
    format: VideoFormat,
    opts: VideoOptions,
    seq: SequenceHeader,
    /// What `sequence_header` was made from.
    sp: SeqParams,
    /// The whole sequence header OBU.
    sequence_header: Vec<u8>,
    av1c: [u8; 4],
    /// 0 or 1: the hierarchy in use ([`Hierarchy`]), fixed at `new`.
    depth: u8,
    /// Bytes booked for the stream's buffers ([`stream_charge`]), held against `max_alloc` in
    /// every call.
    stream_bytes: usize,
    /// The header half of the reference slots (spec 7.20).
    refs: RefState,
    /// The pixel half; the slots that took the same frame share it.
    store: [Option<Arc<RefFrame>>; NUM_REF_FRAMES],
    /// The luma of the latest frame the slots kept, `LAST_FRAME` of the next inter frame,
    /// reduced to a quarter each way (`motion::reduce4`) for the motion search's pre-pass; made
    /// at every commit that keeps a frame.
    last_quarter: Vec<u16>,
    /// That frame's partition by 32x32 cell, the largest block side in samples of any block
    /// that overlaps it (`DebugHooks::tdepth_counts`); empty without that hook. For measuring
    /// only: it is not booked on any ledger.
    last_sides: Vec<u8>,
    /// That frame was a key frame.
    last_key: bool,
    /// [`FILTERED_Q_OFFSET`]; a field so that a test can compare the filter on and off at one
    /// offset.
    filtered_q_offset: u8,
    /// The display index since the last key frame of the latest frame taken (coded or held);
    /// `None` before the first frame.
    since_key: Option<u64>,
    /// Depth 1: the frames the slots kept since the last key frame ([`group_plan`]).
    kept: u64,
    /// Depth 1: the inter frame that waits for the next one, which is coded before it.
    held: Option<Held>,
    /// The `pts` of the frames in the last `timescale` ticks, oldest first; the last frame's is
    /// the newest.
    recent: VecDeque<u64>,
    /// With a rate cap, `(pts, bytes)` of the units in the last `window` ticks, oldest first.
    capped: VecDeque<(u64, u64)>,
    /// The highest ledger peak of the frames of the last call.
    #[cfg(test)]
    peak: u64,
    /// The 4x4 units of the last frame coded inter with each `RefFrame[ 0 ]` (`LAST_FRAME` to
    /// `ALTREF_FRAME`; entry 0 unused).
    #[cfg(test)]
    ref_units: [usize; NUM_REF_FRAMES],
    /// The 4x4 units of the last frame coded inter with two references (skip mode among them).
    #[cfg(test)]
    comp_units: usize,
    /// The 4x4 units of the last frame coded as skip mode.
    #[cfg(test)]
    skip_mode_units: usize,
    /// The 4x4 units of the last frame coded with a forward and a backward reference.
    #[cfg(test)]
    bidir_units: usize,
    /// The 4x4 units of the last frame coded inter, not `skip`, with a transform below the
    /// block's largest (`txfm_split`).
    #[cfg(test)]
    split_units: usize,
    /// The 4x4 units of the last frame coded inter, not `skip`, with a luma type other than
    /// `DCT_DCT`.
    #[cfg(test)]
    typed_units: usize,
    /// The last frame's RD cost (`FrameOut::rd_cost`), `cdef_bits` (pass 2 ran above 0) and a
    /// hash of the block decisions its frame state stores.
    #[cfg(test)]
    decisions: (u64, u8, u64),
    /// `SkipModeFrame` of the last frame.
    #[cfg(test)]
    skip_pair: [usize; 2],
}

/// A source frame held at depth 1, with what came with it.
#[derive(Debug)]
struct Held {
    /// The planes, rows packed (chroma rows half the width rounded up for 4:2:0; empty for an
    /// absent plane).
    planes: [Vec<u16>; 3],
    pts: u64,
    /// The display index since the key frame.
    n: u64,
    metadata: Vec<Metadata>,
    /// The bytes of `metadata` as `max_metadata` counts them, charged to `max_alloc` while it
    /// is held.
    metadata_bytes: usize,
}

/// What an inter frame is at depth 1 ([`group_plan`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Role {
    /// Shown as it is coded; kept in the slots.
    P,
    /// Coded before the frame before it in display order, not shown; kept in the slots.
    Hidden,
    /// Shown after the hidden frame of its group, which it may reference; not kept.
    B,
}

/// A frame to code in a call of [`VideoEncoder::push`].
#[derive(Clone, Copy)]
struct Job<'a> {
    img: Image<'a>,
    /// The metadata OBUs written before the frame OBU.
    metadata: &'a [Metadata],
    pts: u64,
    /// The display index since the key frame.
    n: u64,
    /// `None` for a key frame.
    role: Option<Role>,
    /// The hidden frame with its luma filtered (`Prune::TF`).
    filtered: bool,
}

/// A frame coded in a call, kept until the call commits.
struct Done {
    /// Its temporal unit as [`encode_frame_in`] writes it.
    obus: Vec<u8>,
    /// The reconstruction as the slots keep it.
    frame: Arc<RefFrame>,
    /// The decoder's parse of its header.
    fh: FrameHeader,
    base_q_idx: u8,
    /// `VideoEncoder::last_sides` after it.
    sides: Vec<u8>,
    #[cfg(test)]
    stats: Stats,
}

/// The test counters of a coded frame (`VideoEncoder::peak` to `VideoEncoder::skip_pair`).
#[cfg(test)]
#[derive(Debug, Clone, Copy, Default)]
struct Stats {
    peak: u64,
    ref_units: [usize; NUM_REF_FRAMES],
    comp_units: usize,
    skip_mode_units: usize,
    bidir_units: usize,
    split_units: usize,
    typed_units: usize,
    decisions: (u64, u8, u64),
    skip_pair: [usize; 2],
}

/// A call of [`VideoEncoder::push`] coded at one quality, which the commit takes whole.
struct Call {
    /// The slots after the call.
    refs: RefState,
    store: [Option<Arc<RefFrame>>; NUM_REF_FRAMES],
    /// The units in order, each with the reconstruction of the frame it shows.
    units: Vec<(Unit, Arc<RefFrame>)>,
    /// The last frame of the call the slots kept, whether it is a key frame, and its sides.
    last_kept: Option<(Arc<RefFrame>, bool, Vec<u8>)>,
    /// `VideoEncoder::kept` after the call.
    kept: u64,
    /// The frames coded with `use_ref_frame_mvs`.
    mfmv_frames: u64,
    /// The counters of the last frame, the highest peak of all.
    #[cfg(test)]
    stats: Stats,
}

impl VideoEncoder {
    /// Starts a stream of `format` frames coded with `opts`.
    ///
    /// The size is checked against `limits` first. The stream's buffers (the reference frames,
    /// the quarter-scale planes of the latest one and the presentation time windows) are booked
    /// against `max_alloc` here, so a stream whose buffers do not fit fails before its first
    /// frame.
    ///
    /// # Errors
    /// `WidthLimit`, `HeightLimit`, `PixelLimit` for a size over `limits`; the errors of
    /// [`crate::choose_level`] (`InvalidInput` for a size outside 1..=65536 or `timescale` 0,
    /// `LevelLimit`); `InvalidInput` for `timing.min_gap` `None`, a `rate_cap` with a 0,
    /// `quality` above 100, `Yuv444`, a bit depth other than 8 or 10 or a colour description
    /// `color_config` cannot carry; `AllocLimit`, `OutOfMemory`.
    pub fn new(
        format: &VideoFormat,
        opts: &VideoOptions,
        limits: &Limits,
    ) -> Result<VideoEncoder, Error> {
        Self::new_hierarchy(format, opts, &Hierarchy::default(), limits)
    }

    /// [`VideoEncoder::new`] with the frame hierarchy `hierarchy` (docs/inter-encoder.md 2.1):
    /// at `max_depth` 1, where [`crate::choose_level_depth`] finds a level at most
    /// `level_ceiling` for two decoded frames per temporal unit, the stream is coded at depth 1
    /// and its sequence header carries that level; elsewhere it is the stream of `new`. At
    /// depth 1 the stream's buffers also book a fifth reference frame and the source frame
    /// that waits for the next one.
    ///
    /// # Errors
    /// As [`VideoEncoder::new`]; `InvalidInput` for `max_depth` above 1.
    pub fn new_hierarchy(
        format: &VideoFormat,
        opts: &VideoOptions,
        hierarchy: &Hierarchy,
        limits: &Limits,
    ) -> Result<VideoEncoder, Error> {
        Self::new_hierarchy_with(format, opts, hierarchy, limits, &DebugHooks::default())
    }

    /// [`VideoEncoder::new`] at depth 0 ([`Hierarchy::FLAT`]) with test `hooks`, of which only
    /// `prune` is read: its `MFMV` bit
    /// (docs/inter-encoder.md step 10 (b); `Prune::DEFAULT`'s without a `prune`) decides
    /// `enable_ref_frame_mvs` for the whole stream, which [`VideoEncoder::push`] holds every
    /// frame's hooks to.
    ///
    /// # Errors
    /// As [`VideoEncoder::new`].
    #[cfg_attr(not(feature = "fuzzing"), allow(dead_code))]
    pub(crate) fn new_with(
        format: &VideoFormat,
        opts: &VideoOptions,
        limits: &Limits,
        hooks: &DebugHooks,
    ) -> Result<VideoEncoder, Error> {
        Self::new_hierarchy_with(format, opts, &Hierarchy::FLAT, limits, hooks)
    }

    /// [`VideoEncoder::new_hierarchy`] with test `hooks`: `prune` as [`VideoEncoder::new_with`]
    /// and, at depth 1, `tile_layout_log2` for the level.
    ///
    /// # Errors
    /// As [`VideoEncoder::new_hierarchy`].
    pub(crate) fn new_hierarchy_with(
        format: &VideoFormat,
        opts: &VideoOptions,
        hierarchy: &Hierarchy,
        limits: &Limits,
        hooks: &DebugHooks,
    ) -> Result<VideoEncoder, Error> {
        let timing = &opts.timing;
        let flat = choose_level(format.width, format.height, timing, None, limits)?;
        // Depth 1 where its level is at most the ceiling; elsewhere the stream of depth 0.
        let deep = match hierarchy.max_depth {
            0 => None,
            1 => {
                let (w, h, tiles) = (format.width, format.height, hooks.tile_layout_log2);
                let ceiling = hierarchy.level_ceiling;
                match choose_level_depth(w, h, timing, tiles, ceiling, 1, limits) {
                    Ok((level, 1)) => Some(level),
                    Ok(_) | Err(Error::LevelLimit) => None,
                    Err(e) => return Err(e),
                }
            }
            _ => return Err(Error::InvalidInput("max_depth above 1")),
        };
        let depth = u8::from(deep.is_some());
        if timing.min_gap.is_none() {
            return Err(Error::InvalidInput("timing.min_gap is None"));
        }
        let zero = |c: RateCap| c.max_bytes == 0 || c.window == 0;
        if opts.rate_cap.is_some_and(zero) {
            return Err(Error::InvalidInput("rate_cap with a 0"));
        }
        if opts.quality > 100 {
            return Err(Error::InvalidInput("quality above 100"));
        }
        if format.layout == Layout::Yuv444 {
            return Err(Error::InvalidInput("inter frames need profile 0"));
        }
        // What `encode_frame_in` writes for every key frame.
        let sp = SeqParams {
            width: format.width,
            height: format.height,
            bit_depth: format.bit_depth,
            layout: format.layout,
            color: format.color,
            still_picture: false,
            level: Some(deep.unwrap_or(flat)),
            order_hints: true,
            ref_frame_mvs: mfmv(hooks),
        };
        let payload = sequence_header(&sp)?;
        let seq = SequenceHeader::parse(&payload, 0)?;
        let mut seq_obu = Vec::new();
        write_obu(&mut seq_obu, OBU_SEQUENCE_HEADER, &payload)?;
        let stream_bytes = stream_charge(format, opts, depth).ok_or(Error::AllocLimit)?;
        Ledger::default().reset(limits.max_alloc, stream_bytes)?;
        let mut recent = VecDeque::new();
        let n = timing.max_frames_per_second as usize;
        recent
            .try_reserve_exact(n)
            .map_err(|_| Error::OutOfMemory)?;
        // Booked in `stream_charge`, as `recent`.
        let mut capped = VecDeque::new();
        capped
            .try_reserve_exact(cap_entries(opts).ok_or(Error::AllocLimit)?)
            .map_err(|_| Error::OutOfMemory)?;
        // Booked in `stream_charge` (as the quarter-scale planes).
        let (w, h) = (format.width as usize, format.height as usize);
        let (_, _, n4) = quarter_size(w, h).ok_or(Error::AllocLimit)?;
        let mut last_quarter = Vec::new();
        last_quarter
            .try_reserve_exact(n4)
            .map_err(|_| Error::OutOfMemory)?;
        last_quarter.resize(n4, 0);
        Ok(VideoEncoder {
            format: *format,
            opts: *opts,
            seq,
            sp,
            sequence_header: seq_obu,
            av1c: av1c(&sp)?,
            depth,
            stream_bytes,
            refs: RefState::default(),
            store: Default::default(),
            last_quarter,
            last_sides: Vec::new(),
            last_key: false,
            filtered_q_offset: FILTERED_Q_OFFSET,
            since_key: None,
            kept: 0,
            held: None,
            recent,
            capped,
            #[cfg(test)]
            peak: 0,
            #[cfg(test)]
            ref_units: [0; NUM_REF_FRAMES],
            #[cfg(test)]
            comp_units: 0,
            #[cfg(test)]
            skip_mode_units: 0,
            #[cfg(test)]
            bidir_units: 0,
            #[cfg(test)]
            split_units: 0,
            #[cfg(test)]
            typed_units: 0,
            #[cfg(test)]
            decisions: (0, 0, 0),
            #[cfg(test)]
            skip_pair: [0; 2],
        })
    }

    /// Takes `frame`, the next frame of the stream, and returns the temporal units now ready, in
    /// presentation order.
    ///
    /// A frame is a shown key frame when it is the first, when `force_key` is set, or when
    /// `key_interval` frames have passed since the last key frame; every other frame is an
    /// inter frame. At depth 0 the unit of the frame comes out at once. At depth 1
    /// ([`VideoEncoder::new_hierarchy`]) an inter frame waits for the next frame and no unit
    /// comes out; with the next inter frame both are coded, the later one first as a hidden
    /// frame, and two units come out: the earlier frame's (with the hidden frame) and the later
    /// one's, which shows the hidden frame (docs/inter-encoder.md 2.1). Before a key frame the
    /// frame that waits is coded alone, as a shown inter frame, and its unit comes out before
    /// the key frame's. A frame that waits has been checked (its image and metadata, under
    /// `limits`), and its copy and metadata are charged to `max_alloc` in every call until it
    /// is coded; a call under tighter `limits` may still refuse it then.
    ///
    /// The stream's buffers and the frames' working memory are charged to `limits.max_alloc`
    /// together; `max_threads` may change from call to call (the bytes do not depend on it) and
    /// `max_metadata` caps `frame.metadata`. Cancel is checked as in [`crate::encode`].
    ///
    /// With `rate_cap`, a call whose units would put a window over `max_bytes` (each unit's
    /// window counting the units before it) codes its frames again at `quality` minus 15, then
    /// minus 30 (at least 0).
    ///
    /// Any error, cancel included, leaves the encoder as it was before the call: the frame may
    /// be tried again or dropped.
    ///
    /// # Errors
    /// `InvalidInput` for an image not of the stream's format or one [`crate::encode`] refuses,
    /// a `pts` not above the previous frame's, a gap below `timing.min_gap`, or more than
    /// `timing.max_frames_per_second` frames in the window `(pts - timescale, pts]`; the
    /// metadata errors of [`crate::encode_with_metadata`]; the limit errors of
    /// [`crate::encode`]; `AllocLimit`, `OutOfMemory`; `Cancelled`; `RateCap` when the units
    /// break the rate cap at each quality tried (the same call fails the same way again, a
    /// frame that waits included, so the caller starts a new stream at a lower `quality`).
    pub fn encode(
        &mut self,
        frame: &VideoFrame<'_>,
        limits: &Limits,
        cancel: &AtomicBool,
    ) -> Result<Vec<Unit>, Error> {
        let hooks = DebugHooks::default();
        let units = self.push(Some(frame), limits, cancel, &hooks)?;
        Ok(units.into_iter().map(|(u, _)| u).collect())
    }

    /// Returns the units still held: at depth 1 the frame that waits, coded as a shown inter
    /// frame; none at depth 0. The stream may go on after it.
    ///
    /// # Errors
    /// As [`VideoEncoder::encode`] for the frame that waits.
    pub fn flush(&mut self, limits: &Limits, cancel: &AtomicBool) -> Result<Vec<Unit>, Error> {
        let hooks = DebugHooks::default();
        let units = self.push(None, limits, cancel, &hooks)?;
        Ok(units.into_iter().map(|(u, _)| u).collect())
    }

    /// [`VideoEncoder::encode`] at depth 0 with test `hooks`; also returns the frame the slots
    /// keep (the reconstruction).
    ///
    /// # Errors
    /// As [`VideoEncoder::push`]; `InvalidInput` at depth 1.
    #[cfg_attr(not(feature = "fuzzing"), allow(dead_code))]
    pub(crate) fn encode_with(
        &mut self,
        frame: &VideoFrame<'_>,
        limits: &Limits,
        cancel: &AtomicBool,
        hooks: &DebugHooks,
    ) -> Result<(Unit, Arc<RefFrame>), Error> {
        if self.depth > 0 {
            return Err(Error::InvalidInput("one unit per frame needs depth 0"));
        }
        let mut units = self.push(Some(frame), limits, cancel, hooks)?;
        units.pop().ok_or(Error::Invalid("frame without its unit"))
    }

    /// [`VideoEncoder::encode`] of `frame`, or [`VideoEncoder::flush`] for `None`, with test
    /// `hooks`; each unit with the reconstruction of the frame it shows.
    ///
    /// # Errors
    /// As [`VideoEncoder::encode`]; `InvalidInput` when the `Prune::MFMV` bit of `hooks` is not
    /// the stream's (see `VideoEncoder::new_with` / `video_encoder_debug`).
    pub(crate) fn push(
        &mut self,
        frame: Option<&VideoFrame<'_>>,
        limits: &Limits,
        cancel: &AtomicBool,
        hooks: &DebugHooks,
    ) -> Result<Vec<(Unit, Arc<RefFrame>)>, Error> {
        if frame.is_none() && self.held.is_none() {
            return Ok(Vec::new());
        }
        // The stream's `enable_ref_frame_mvs` was decided at `new_with`; a spec that says
        // otherwise would measure nothing.
        if mfmv(hooks) != self.seq.enable_ref_frame_mvs {
            return Err(Error::InvalidInput("Prune::MFMV not the stream's"));
        }
        let admitted = match frame {
            Some(f) => Some((f, self.admit(f)?)),
            None => None,
        };
        // Depth 1: an inter frame waits for the next one, which is coded before it.
        if let Some((f, (n, false, start))) = admitted
            && self.depth > 0
            && self.held.is_none()
        {
            self.hold(f, n, start, limits)?;
            return Ok(Vec::new());
        }
        // The hidden frame's luma filtered against the held frame's (`Prune::TF`); it outlives
        // the jobs. The filter's ledger keeps its peak for the tests.
        let tf_ledger = Ledger::default();
        let mut tf_y = None;
        if let Some((f, (_, false, _))) = admitted
            && let Some(h) = &self.held
            && hooks.prune.unwrap_or(Prune::DEFAULT).rules & Prune::TF != 0
        {
            tf_y = self.temporal_filter(&f.image, h, &tf_ledger, (limits, cancel, hooks))?;
        }
        // The frames of the call, in coding order (docs/inter-encoder.md 2.1), and the metadata
        // of the unit that shows a hidden frame.
        let (jobs, shown): ([Option<Job<'_>>; 2], &[Metadata]) = match admitted {
            None => ([self.held_job(Role::P), None], &[]),
            Some((f, (n, key, _))) => {
                let this = Job {
                    img: f.image,
                    metadata: f.metadata,
                    pts: f.pts,
                    n,
                    role: (!key).then_some(Role::P),
                    filtered: false,
                };
                match self.held.as_ref() {
                    Some(_) if !key => {
                        // The held frame's metadata goes after the hidden frame's OBU, right
                        // before its own frame OBU (docs/inter-encoder.md 2.1); the hidden
                        // frame's own goes in the unit that shows it.
                        let mut img = f.image;
                        if let Some(y) = &tf_y {
                            img.planes[0] = y;
                            img.strides[0] = self.format.width as usize;
                        }
                        let hidden = Job {
                            img,
                            metadata: &[],
                            role: Some(Role::Hidden),
                            filtered: tf_y.is_some(),
                            ..this
                        };
                        ([Some(hidden), self.held_job(Role::B)], f.metadata)
                    }
                    _ => ([self.held_job(Role::P), Some(this)], &[]),
                }
            }
        };
        // The unit that shows the hidden frame, which goes to slot `kept % 3`.
        let group = jobs.iter().flatten().any(|j| j.role == Some(Role::Hidden));
        let unit_b = if group {
            let slot = (self.kept % 3) as u8;
            show_existing_unit(&self.sp, slot, shown, limits)?
        } else {
            Vec::new()
        };
        // Held by the encoder through the call: the metadata of the held frame, `unit_b` and the
        // filtered luma.
        let extra = self.held.as_ref().map_or(0, |h| h.metadata_bytes);
        let extra = extra.checked_add(unit_b.len()).ok_or(Error::AllocLimit)?;
        let tf_bytes = tf_y.as_ref().map_or(0, |y| y.len().saturating_mul(2));
        let extra = extra.checked_add(tf_bytes).ok_or(Error::AllocLimit)?;
        // The rate cap (docs/inter-encoder.md 4.10): the units in (pts - window, pts] of each
        // unit of the call, that unit included, hold at most `max_bytes`. A call over it is
        // coded again at `quality` minus 15, then minus 30, each attempt dropped before the
        // next.
        let q = self.opts.quality;
        let (mut coded, mut tried) = (None, None);
        for quality in [q, q.saturating_sub(15), q.saturating_sub(30)] {
            if tried.replace(quality) == Some(quality) {
                continue;
            }
            let call = self.code(&jobs, quality, &unit_b, extra, (limits, cancel, hooks))?;
            if self.fits(&call.units) {
                coded = Some(call);
                break;
            }
        }
        let call = coded.ok_or(Error::RateCap)?;
        let taken = admitted.map(|(f, (n, key, start))| (f.pts, if key { 0 } else { n }, start));
        let units = self.commit(call, taken, hooks);
        #[cfg(test)]
        {
            self.peak = self.peak.max(tf_ledger.peak());
        }
        Ok(units)
    }

    /// The luma of the hidden frame's source `img` filtered against that of `held`, the frame
    /// before it (`tf::filter_luma`, docs/inter-encoder.md 2.1), rows packed; `None` when its
    /// noise estimate is below the gate. `img` is checked first, as `encode_frame_in` has not
    /// seen it yet. `ledger` takes the store, the stream's buffers, the held metadata, the
    /// filter's working memory and its output.
    ///
    /// # Errors
    /// The limit errors of [`crate::encode`], its `InvalidInput` of the image; `AllocLimit`,
    /// `OutOfMemory`, `Cancelled`.
    fn temporal_filter(
        &self,
        img: &Image<'_>,
        held: &Held,
        ledger: &Ledger,
        (limits, cancel, hooks): (&Limits, &AtomicBool, &DebugHooks),
    ) -> Result<Option<Vec<u16>>, Error> {
        check_limits(img.width, img.height, limits)?;
        check_planes(img)?;
        check_cancel(cancel)?;
        let (w, h) = (img.width as usize, img.height as usize);
        let luma = |px, stride| Luma { px, stride, w, h };
        let ([y, ..], [stride, ..], [prev, ..]) = (img.planes, img.strides, &held.planes);
        let cur = luma(y, stride);
        let Some(sigma) = noise_q8(cur, img.bit_depth) else {
            return Ok(None);
        };
        if let Some(a) = hooks.tf_sigma {
            a.store(sigma, Ordering::Relaxed);
        }
        if sigma < NOISE_MIN_Q8 {
            return Ok(None);
        }
        let preload = saved_bytes(&self.store)
            .checked_add(self.stream_bytes)
            .and_then(|b| b.checked_add(held.metadata_bytes))
            .ok_or(Error::AllocLimit)?;
        ledger.reset(limits.max_alloc, preload)?;
        let simd = if hooks.scalar_inter {
            Simd::scalar()
        } else {
            crate::simd::best()
        };
        let out = filter_luma(
            cur,
            luma(prev, w),
            img.bit_depth,
            sigma,
            base_q_idx(self.opts.quality, img.bit_depth, img.layout),
            self.opts.speed,
            hooks.prune.unwrap_or(Prune::DEFAULT).rules,
            simd,
            ledger,
            limits.max_threads,
            cancel,
        )?;
        Ok(Some(out))
    }

    /// The checks of `frame` against the stream and the frames before it. Returns its display
    /// index since the key frame, whether it is a key frame, and the start of its 1 s window.
    ///
    /// # Errors
    /// The `InvalidInput` of the format, the `pts` and the frame rate of
    /// [`VideoEncoder::encode`].
    fn admit(&self, frame: &VideoFrame<'_>) -> Result<(u64, bool, Option<u64>), Error> {
        let (f, img) = (&self.format, &frame.image);
        if (img.width, img.height, img.bit_depth, img.layout, img.color)
            != (f.width, f.height, f.bit_depth, f.layout, f.color)
        {
            return Err(Error::InvalidInput("image not of the stream's format"));
        }
        let timing = self.opts.timing;
        if let Some(&last) = self.recent.back() {
            if frame.pts <= last {
                return Err(Error::InvalidInput("pts not above the previous frame's"));
            }
            if timing.min_gap.is_some_and(|g| frame.pts - last < g) {
                return Err(Error::InvalidInput("pts gap below timing.min_gap"));
            }
        }
        // The frames in (pts - timescale, pts], this one included: at most
        // `max_frames_per_second`.
        let start = frame.pts.checked_sub(u64::from(timing.timescale));
        let in_window = |p: &&u64| start.is_none_or(|s| **p > s);
        let recent = self.recent.iter().filter(in_window).count();
        if recent >= timing.max_frames_per_second as usize {
            return Err(Error::InvalidInput(
                "more than max_frames_per_second frames in 1 s",
            ));
        }
        // Frames since the last key frame, this one included, if it is not one.
        let n = self.since_key.map_or(0, |k| k.saturating_add(1));
        let interval = u64::from(self.opts.key_interval);
        let key = frame.force_key || self.since_key.is_none() || (interval > 0 && n >= interval);
        Ok((n, key, start))
    }

    /// Holds `frame`, display index `n`, for the next call (depth 1): its image and metadata
    /// checked first, and its metadata charged with the stream's buffers to `max_alloc`
    /// (docs/inter-encoder.md 4.11); `start` is the start of its 1 s window.
    ///
    /// # Errors
    /// The limit errors of [`crate::encode`], its `InvalidInput` of the image; the metadata
    /// errors of [`crate::encode_with_metadata`]; `AllocLimit`, `OutOfMemory`.
    fn hold(
        &mut self,
        frame: &VideoFrame<'_>,
        n: u64,
        start: Option<u64>,
        limits: &Limits,
    ) -> Result<(), Error> {
        let img = &frame.image;
        check_limits(img.width, img.height, limits)?;
        check_planes(img)?;
        let bytes = metadata_bytes(frame.metadata, limits)?;
        let held = saved_bytes(&self.store)
            .checked_add(self.stream_bytes)
            .and_then(|b| b.checked_add(bytes))
            .ok_or(Error::AllocLimit)?;
        Ledger::default().reset(limits.max_alloc, held)?;
        let planes = packed_planes(img)?;
        let mut metadata = Vec::new();
        metadata
            .try_reserve_exact(frame.metadata.len())
            .map_err(|_| Error::OutOfMemory)?;
        for m in frame.metadata {
            metadata.push(Metadata {
                metadata_type: m.metadata_type,
                payload: copied(m.payload.as_slice())?,
            });
        }
        // Commit: nothing above changed the encoder.
        self.held = Some(Held {
            planes,
            pts: frame.pts,
            n,
            metadata,
            metadata_bytes: bytes,
        });
        self.since_key = Some(n);
        self.note_pts(start, frame.pts);
        Ok(())
    }

    /// The held frame as a frame of the call with `role`, with its metadata; `None` without one.
    fn held_job(&self, role: Role) -> Option<Job<'_>> {
        let h = self.held.as_ref()?;
        let f = &self.format;
        let s = usize::from(f.layout == Layout::Yuv420);
        let width = |p: usize| (f.width as usize + s * p.min(1)) >> (s * p.min(1));
        let [y, u, v] = &h.planes;
        let img = Image {
            width: f.width,
            height: f.height,
            bit_depth: f.bit_depth,
            layout: f.layout,
            planes: [y.as_slice(), u.as_slice(), v.as_slice()],
            strides: [width(0), width(1), width(2)],
            color: f.color,
        };
        Some(Job {
            img,
            metadata: &h.metadata,
            pts: h.pts,
            n: h.n,
            role: Some(role),
            filtered: false,
        })
    }

    /// Codes the frames `jobs` of a call in order at `quality`, each on the slots the earlier
    /// ones left, without changing the encoder; `unit_b` is the unit that shows a hidden frame
    /// and `extra` the bytes the encoder holds through the call besides the stream's buffers.
    ///
    /// # Errors
    /// As [`VideoEncoder::encode`], but `RateCap`.
    fn code(
        &self,
        jobs: &[Option<Job<'_>>],
        quality: u8,
        unit_b: &[u8],
        extra: usize,
        (limits, cancel, hooks): (&Limits, &AtomicBool, &DebugHooks),
    ) -> Result<Call, Error> {
        let opts = EncodeOptions {
            quality,
            speed: self.opts.speed,
            still_picture: false,
            video: Some(self.opts.timing),
        };
        let (mut refs, mut store) = (self.refs.clone(), self.store.clone());
        let mut kept = self.kept;
        let mut units = Vec::new();
        units
            .try_reserve_exact(jobs.len())
            .map_err(|_| Error::OutOfMemory)?;
        let (mut last_kept, mut hidden) = (None, None);
        let (mut earlier, mut mfmv_frames) = (0usize, 0u64);
        #[cfg(test)]
        let mut stats = Stats::default();
        for job in jobs.iter().flatten() {
            let (order_hint, inter, q_offset) = match job.role {
                None => (0, None, 0),
                Some(role) => {
                    let hint = (job.n % (1 << ORDER_HINT_BITS)) as u8;
                    let plan = if self.depth == 0 {
                        slot_plan(job.n)
                    } else {
                        if role != Role::B {
                            kept += 1;
                        }
                        // A shown frame refreshes the golden frame once it is 15 frames back
                        // (docs/inter-encoder.md 4.1).
                        let gold = refs.slots.get(3).map_or(0, |s| s.ref_order_hint);
                        let dist = get_relative_dist(&self.seq, u32::from(hint), gold);
                        let golden = role != Role::Hidden && dist >= GOLDEN_INTERVAL as i32 - 1;
                        group_plan(kept, role, golden)
                    };
                    let q_offset = if job.filtered {
                        self.filtered_q_offset
                    } else {
                        0
                    };
                    (hint, Some(plan), q_offset)
                }
            };
            // The stream's buffers, the bytes of `extra` and of the earlier frames' units, and
            // the saved CDFs and MV fields of the frames of the slots before and in the call
            // (`Prune::CDFS` and `Prune::MFMV`; none without them), which stay booked on the
            // ledgers of their frames as the planes do.
            let mut all: [Option<Arc<RefFrame>>; 2 * NUM_REF_FRAMES] = Default::default();
            for (a, s) in all.iter_mut().zip(self.store.iter().chain(&store)) {
                a.clone_from(s);
            }
            let preload = saved_bytes(&all)
                .checked_add(self.stream_bytes)
                .and_then(|b| b.checked_add(extra))
                .and_then(|b| b.checked_add(earlier))
                .ok_or(Error::AllocLimit)?;
            let ctx = FrameCtx {
                order_hints: true,
                order_hint,
                inter,
                refs: &refs,
                store: &store,
                preload,
                last_quarter: &self.last_quarter,
                ref_frame_mvs: self.seq.enable_ref_frame_mvs,
                last_sides: &self.last_sides,
                after_key: self.last_key,
                show_frame: job.role != Some(Role::Hidden),
                q_offset,
                level: self.sp.level.filter(|_| self.depth > 0),
            };
            let (encoded, out) =
                encode_frame_in(&job.img, &opts, job.metadata, limits, cancel, hooks, &ctx)?;
            let mut d = finish_frame(encoded.obus, out, hooks)?;
            for (i, slot) in store.iter_mut().enumerate() {
                if (d.fh.refresh_frame_flags >> i) & 1 != 0 {
                    *slot = Some(Arc::clone(&d.frame));
                }
            }
            refs.update(&d.fh, &self.seq);
            earlier = earlier.saturating_add(d.obus.len());
            mfmv_frames += u64::from(d.fh.use_ref_frame_mvs);
            #[cfg(test)]
            {
                stats = Stats {
                    peak: stats.peak.max(d.stats.peak),
                    ..d.stats
                };
            }
            if job.role.is_none() {
                kept = 0;
            }
            if job.role != Some(Role::B) {
                let sides = std::mem::take(&mut d.sides);
                last_kept = Some((Arc::clone(&d.frame), job.role.is_none(), sides));
            }
            match job.role {
                Some(Role::Hidden) => hidden = Some((d, job.pts)),
                Some(Role::B) => {
                    let (h, pts) = hidden
                        .take()
                        .ok_or(Error::Invalid("frame of a group without its hidden frame"))?;
                    // Unit A: the hidden frame's unit, then this one's metadata and frame OBU.
                    let mut obus = h.obus;
                    let tail = d.obus.get(2..).unwrap_or_default();
                    obus.try_reserve_exact(tail.len())
                        .map_err(|_| Error::OutOfMemory)?;
                    obus.extend_from_slice(tail);
                    let a = Unit {
                        obus,
                        key: false,
                        base_q_idx: d.base_q_idx,
                        pts: job.pts,
                        referenced: (h.fh.refresh_frame_flags | d.fh.refresh_frame_flags) != 0,
                        decoded: 2,
                    };
                    let b = Unit {
                        obus: copied(unit_b)?,
                        key: false,
                        base_q_idx: h.base_q_idx,
                        pts,
                        referenced: false,
                        decoded: 0,
                    };
                    units.push((a, d.frame));
                    units.push((b, h.frame));
                }
                role => {
                    let unit = Unit {
                        obus: d.obus,
                        key: role.is_none(),
                        base_q_idx: d.base_q_idx,
                        pts: job.pts,
                        referenced: d.fh.refresh_frame_flags != 0,
                        decoded: 1,
                    };
                    units.push((unit, d.frame));
                }
            }
        }
        Ok(Call {
            refs,
            store,
            units,
            last_kept,
            kept,
            mfmv_frames,
            #[cfg(test)]
            stats,
        })
    }

    /// Whether the units of a call keep the rate cap: each with the units of its window before
    /// it, of the cap ring and of the call.
    fn fits(&self, units: &[(Unit, Arc<RefFrame>)]) -> bool {
        let Some(c) = self.opts.rate_cap else {
            return true;
        };
        units.iter().enumerate().all(|(i, (u, _))| {
            let start = u.pts.checked_sub(c.window);
            let inside = |p: u64| start.is_none_or(|s| p > s);
            let ring = self.capped.iter().filter(|e| inside(e.0)).map(|e| e.1);
            let call = units.iter().take(i + 1).filter(|(v, _)| inside(v.pts));
            let call = call.map(|(v, _)| v.obus.len() as u64);
            ring.chain(call).fold(0, u64::saturating_add) <= c.max_bytes
        })
    }

    /// Takes the coded call `call` into the encoder; `taken` is the `pts`, `since_key` and 1 s
    /// window start of the call's frame, `None` for a flush. Nothing here fails.
    fn commit(
        &mut self,
        call: Call,
        taken: Option<(u64, u64, Option<u64>)>,
        hooks: &DebugHooks,
    ) -> Vec<(Unit, Arc<RefFrame>)> {
        if let Some(a) = hooks.mfmv_counts.and_then(|c| c.first()) {
            a.fetch_add(call.mfmv_frames, Ordering::Relaxed);
        }
        self.refs = call.refs;
        self.store = call.store;
        self.kept = call.kept;
        self.held = None;
        // The next inter frame's LAST is the last frame kept (docs/inter-encoder.md 4.1).
        if let Some((frame, key, sides)) = call.last_kept {
            self.last_sides = sides;
            self.last_key = key;
            if let Some(p) = frame.planes.first() {
                let luma = Luma {
                    px: &p.px,
                    stride: p.stride,
                    w: p.width,
                    h: p.height,
                };
                reduce4(luma, &mut self.last_quarter);
            }
        }
        if let Some((pts, since_key, start)) = taken {
            self.since_key = Some(since_key);
            self.note_pts(start, pts);
        }
        // Within the capacity booked at `new` (`cap_entries`); none without a cap.
        if let Some(c) = self.opts.rate_cap {
            for (u, _) in &call.units {
                if let Some(s) = u.pts.checked_sub(c.window) {
                    while self.capped.front().is_some_and(|&(p, _)| p <= s) {
                        self.capped.pop_front();
                    }
                }
                self.capped.push_back((u.pts, u.obus.len() as u64));
            }
        }
        #[cfg(test)]
        {
            let s = call.stats;
            self.peak = s.peak;
            self.ref_units = s.ref_units;
            self.comp_units = s.comp_units;
            self.skip_mode_units = s.skip_mode_units;
            self.bidir_units = s.bidir_units;
            self.split_units = s.split_units;
            self.typed_units = s.typed_units;
            self.decisions = s.decisions;
            self.skip_pair = s.skip_pair;
        }
        call.units
    }

    /// Takes `pts` into the 1 s window, whose start is `start`.
    fn note_pts(&mut self, start: Option<u64>, pts: u64) {
        if let Some(s) = start {
            while self.recent.front().is_some_and(|&p| p <= s) {
                self.recent.pop_front();
            }
        }
        self.recent.push_back(pts);
    }

    /// The whole sequence header OBU, the same in every key frame's unit: with
    /// [`VideoEncoder::av1c`], what an `av1C` box needs (`configOBUs`).
    pub fn sequence_header(&self) -> &[u8] {
        &self.sequence_header
    }

    /// The first four bytes of an `av1C` box (AV1-ISOBMFF 2.3.3).
    pub fn av1c(&self) -> [u8; 4] {
        self.av1c
    }
}

/// The frame `out` (whose unit is `obus`) as the slots keep it, with what the commit takes of
/// it.
///
/// # Errors
/// `AllocLimit` / `OutOfMemory` (the map of `DebugHooks::tdepth_counts`).
fn finish_frame(obus: Vec<u8>, out: FrameOut, hooks: &DebugHooks) -> Result<Done, Error> {
    #[cfg(test)]
    let rd_cost = out.rd_cost;
    let FrameOut { mut fs, fh, fp, .. } = out;
    // The slots keep the reconstruction at the decoder's `LrFrame` size, with the padding of
    // `CurrFrame` left in the row stride.
    let mut planes = std::mem::take(&mut fs.curr_frame);
    for (i, p) in planes.iter_mut().enumerate() {
        let (sx, sy) = if i == 0 {
            (0, 0)
        } else {
            (fs.subsampling_x, fs.subsampling_y)
        };
        p.width = (fs.upscaled_width + sx) >> sx;
        p.height = (fs.frame_height + sy) >> sy;
    }
    // The map of `DebugHooks::tdepth_counts` for the next frame; none (nothing held) without
    // the hook.
    let sides = if hooks.tdepth_counts.is_some() {
        largest_sides(&fs)?
    } else {
        Vec::new()
    };
    #[cfg(test)]
    let stats = {
        use std::hash::{Hash, Hasher};
        let mut ref_units = [0; NUM_REF_FRAMES];
        for (&r, &inter) in fs.ref_frames0.iter().zip(&fs.is_inters) {
            let r = usize::try_from(r).ok().filter(|_| inter);
            if let Some(count) = r.and_then(|r| ref_units.get_mut(r)) {
                *count += 1;
            }
        }
        // `RefFrame[ 1 ]` above 0 (`INTRA_FRAME`): a second reference.
        let units = fs.ref_frames1.iter().zip(&fs.is_inters);
        let comp_units = units.filter(|&(&r, &inter)| inter && r > 0).count();
        // A forward and a backward reference (`BIDIR_COMP_REFERENCE`), not skip mode.
        let bidir_units = (0..fs.is_inters.len())
            .filter(|&i| {
                let r = |v: &[i8]| v.get(i).copied().unwrap_or(0);
                let flag = |v: &[bool]| v.get(i).copied().unwrap_or(false);
                let fwd = r(&fs.ref_frames0) <= crate::consts::GOLDEN_FRAME as i8;
                let bwd = r(&fs.ref_frames1) >= crate::consts::BWDREF_FRAME as i8;
                flag(&fs.is_inters) && !flag(&fs.skip_modes) && fwd && bwd
            })
            .count();
        let coded = |i: usize| {
            let flag = |v: &[bool]| v.get(i).copied().unwrap_or(false);
            flag(&fs.is_inters) && !flag(&fs.skips)
        };
        let max_tx = |i: usize| {
            let size = usize::from(*fs.mi_sizes.get(i)?);
            crate::tables::MAX_TX_SIZE_RECT.get(size).copied()
        };
        let tx = |i: usize| fs.inter_tx_sizes.get(i).map(|&t| usize::from(t));
        let split = |i: usize| coded(i) && tx(i) != max_tx(i);
        let typed = |i: usize| coded(i) && fs.tx_types.get(i).is_some_and(|&t| t != 0);
        let units = 0..fs.is_inters.len();
        let mut h = std::hash::DefaultHasher::new();
        fs.mi_sizes.hash(&mut h);
        fs.skips.hash(&mut h);
        fs.skip_modes.hash(&mut h);
        fs.is_inters.hash(&mut h);
        fs.y_modes.hash(&mut h);
        fs.uv_modes.hash(&mut h);
        fs.ref_frames0.hash(&mut h);
        fs.ref_frames1.hash(&mut h);
        fs.mvs.hash(&mut h);
        fs.tx_sizes.hash(&mut h);
        fs.inter_tx_sizes.hash(&mut h);
        fs.tx_types.hash(&mut h);
        fs.cdef_idx.hash(&mut h);
        Stats {
            peak: fs.ledger.peak(),
            ref_units,
            comp_units,
            skip_mode_units: fs.skip_modes.iter().filter(|&&s| s).count(),
            bidir_units,
            split_units: units.clone().filter(|&i| split(i)).count(),
            typed_units: units.filter(|&i| typed(i)).count(),
            decisions: (rd_cost, fp.cdef_bits, h.finish()),
            skip_pair: fh.skip_mode_frame,
        }
    };
    // What a later frame inherits: the frame-end CDFs (`Prune::CDFS`), the MV field (`MFMV`).
    let saved = std::mem::take(&mut fs.saved);
    // The frame's ledger lives on in the planes (and the saved CDFs and MV field); what it
    // pooled goes now.
    let ledger = Arc::clone(&fs.ledger);
    drop(fs);
    ledger.evict();
    Ok(Done {
        obus,
        frame: Arc::new(RefFrame { planes, saved }),
        fh,
        base_q_idx: fp.base_q_idx,
        sides,
        #[cfg(test)]
        stats,
    })
}

/// The temporal unit that shows the hidden frame of slot `slot` again: the temporal delimiter,
/// the metadata OBUs of `metadata` and an `OBU_FRAME_HEADER` with `show_existing_frame`, whose
/// `refresh_frame_flags` is 0 (an inter frame).
///
/// # Errors
/// The metadata errors of [`crate::encode_with_metadata`]; `OutOfMemory`.
fn show_existing_unit(
    sp: &SeqParams,
    slot: u8,
    metadata: &[Metadata],
    limits: &Limits,
) -> Result<Vec<u8>, Error> {
    // Each item counts at least the bytes of its OBU.
    let m = metadata_bytes(metadata, limits)?;
    let mut w = BitWriter::new();
    show_existing_frame_header(&mut w, sp, slot, INTER_FRAME)?;
    w.trailing_bits();
    let header = w.into_bytes();
    let mut obus = Vec::new();
    obus.try_reserve_exact(m.saturating_add(4).saturating_add(header.len()))
        .map_err(|_| Error::OutOfMemory)?;
    // The temporal delimiter OBU: obu_type 2, obu_has_size_field, size 0.
    obus.extend_from_slice(&[0x12, 0x00]);
    metadata_obus(&mut obus, metadata)?;
    write_obu(&mut obus, OBU_FRAME_HEADER, &header)?;
    Ok(obus)
}

/// A copy of `v`.
///
/// # Errors
/// `OutOfMemory`.
fn copied<T: Copy>(v: &[T]) -> Result<Vec<T>, Error> {
    let mut out = Vec::new();
    out.try_reserve_exact(v.len())
        .map_err(|_| Error::OutOfMemory)?;
    out.extend_from_slice(v);
    Ok(out)
}

/// The planes of `img`, which [`check_planes`] took, with their rows packed (`Held::planes`).
///
/// # Errors
/// `AllocLimit`, `OutOfMemory`.
fn packed_planes(img: &Image<'_>) -> Result<[Vec<u16>; 3], Error> {
    let sub = usize::from(img.layout == Layout::Yuv420);
    let mut out: [Vec<u16>; 3] = Default::default();
    let planes = out.iter_mut().zip(img.planes).zip(img.strides);
    for (p, ((o, plane), stride)) in planes.enumerate() {
        if plane.is_empty() {
            continue;
        }
        let s = sub * p.min(1);
        let (w, h) = (
            (img.width as usize + s) >> s,
            (img.height as usize + s) >> s,
        );
        o.try_reserve_exact(w.checked_mul(h).ok_or(Error::AllocLimit)?)
            .map_err(|_| Error::OutOfMemory)?;
        for row in plane.chunks(stride.max(1)).take(h) {
            let row = row.get(..w).ok_or(Error::InvalidInput("plane too short"))?;
            o.extend_from_slice(row);
        }
    }
    Ok(out)
}

/// `(refresh_frame_flags, ref_frame_idx)` of inter frame `n` (1 for the first after the key
/// frame) by the slot plan of docs/inter-encoder.md 4.1: slots 0 to 2 hold the three latest
/// frames, frame `n` going to slot `(n - 1) % 3`, and every [`GOLDEN_INTERVAL`]th frame also
/// to slots 3 to 7, the golden frame (a key frame fills all eight). LAST, LAST2 and LAST3 are
/// the latest, second and third latest frames; GOLDEN, BWDREF, ALTREF2 and ALTREF slot 3.
fn slot_plan(n: u64) -> (u8, [u8; REFS_PER_FRAME]) {
    // The slot of frame `n - j`, `j` at most 3: `(n - j - 1) % 3`.
    let latest = |j: u64| ((n % 3 + 5 - j) % 3) as u8;
    let golden = if n.is_multiple_of(GOLDEN_INTERVAL) {
        0xf8
    } else {
        0
    };
    let refresh = (1 << latest(0)) | golden;
    (refresh, [latest(1), latest(2), latest(3), 3, 3, 3, 3])
}

/// `(refresh_frame_flags, ref_frame_idx)` of an inter frame of `role` at depth 1 by the slot
/// plan of docs/inter-encoder.md 4.1: slots 0 to 2 hold the three latest kept frames (the
/// hidden frames and the frames shown as they are coded; kept frame `j`, counted from 1 after
/// the key frame, goes to slot `(j - 1) % 3`), slots 3 to 7 the golden frame, which a shown
/// frame refreshes with `golden` (a hidden frame never: it would be a later frame than the frame
/// shown after it). A hidden frame or a frame shown as it is coded is kept frame `j`, with LAST,
/// LAST2 and LAST3 the kept frames `j - 1` to `j - 3`. A frame shown after hidden frame `j`
/// keeps nothing in the ring; its LAST and LAST2 are the kept frames `j - 1` and `j - 2`, LAST3
/// is LAST2 and ALTREF the hidden frame. GOLDEN, BWDREF, ALTREF2 and every other ALTREF name
/// slot 3.
fn group_plan(j: u64, role: Role, golden: bool) -> (u8, [u8; REFS_PER_FRAME]) {
    // The slot of kept frame `j - i`, `i` at most 3: `(j - i - 1) % 3`.
    let latest = |i: u64| ((j % 3 + 5 - i) % 3) as u8;
    let golden = if golden { 0xf8 } else { 0 };
    let last = [latest(1), latest(2), latest(3), 3, 3, 3, 3];
    match role {
        Role::Hidden => (1 << latest(0), last),
        Role::P => ((1 << latest(0)) | golden, last),
        Role::B => (
            golden,
            [latest(1), latest(2), latest(2), 3, 3, 3, latest(0)],
        ),
    }
}

/// Bytes of the `u16` planes of a `w` x `h` frame of `layout` (chroma sizes rounded up), each
/// side first rounded up to a multiple of `round`; `None` on overflow.
fn planes_bytes(w: usize, h: usize, layout: Layout, round: usize) -> Option<usize> {
    let w = w.checked_next_multiple_of(round)?;
    let h = h.checked_next_multiple_of(round)?;
    let luma = w.checked_mul(h)?;
    let chroma = match layout {
        Layout::Yuv420 => w.div_ceil(2).checked_mul(h.div_ceil(2))?,
        Layout::Yuv444 => luma,
        Layout::Mono => 0,
    };
    luma.checked_add(chroma.checked_mul(2)?)?.checked_mul(2)
}

/// Bytes of a stream's buffers at `depth` (docs/inter-encoder.md 4.11): [`HELD_FRAMES`] reference
/// frames, one more at depth 1, at the size of `CurrFrame` (rounded up to 128), at depth 1 the
/// source frame that waits (exact size), the quarter-scale planes of the latest frame, the `pts`
/// of 1 s of frames and, with a rate cap, the `(pts, bytes)` of the frames of its window; `None`
/// on overflow.
fn stream_charge(format: &VideoFormat, opts: &VideoOptions, depth: u8) -> Option<usize> {
    let (w, h, layout) = (format.width as usize, format.height as usize, format.layout);
    let d = usize::from(depth);
    let refs = planes_bytes(w, h, layout, 128)?.checked_mul(HELD_FRAMES + d)?;
    let source = planes_bytes(w, h, layout, 1)?.checked_mul(d)?;
    let quarter = planes_bytes(w.div_ceil(4), h.div_ceil(4), layout, 1)?;
    let fps = opts.timing.max_frames_per_second as usize;
    let cap = cap_entries(opts)?.checked_mul(16)?;
    let rings = fps.checked_mul(8)?.checked_add(cap)?;
    refs.checked_add(source)?
        .checked_add(quarter)?
        .checked_add(rings)
}

/// The stream's `enable_ref_frame_mvs`: the `MFMV` bit of the `prune` of `hooks`
/// (`Prune::DEFAULT` without one).
fn mfmv(hooks: &DebugHooks) -> bool {
    hooks.prune.unwrap_or(Prune::DEFAULT).rules & Prune::MFMV != 0
}

/// The largest block side in samples of the frame state `fs` by 32x32 cell (8x8 units of 4x4),
/// in raster order: the largest of the blocks that overlap the cell (`VideoEncoder::last_sides`).
///
/// # Errors
/// `AllocLimit` / `OutOfMemory`.
fn largest_sides(fs: &FrameState) -> Result<Vec<u8>, Error> {
    let cols = fs.mi_cols.div_ceil(8);
    let n = cols
        .checked_mul(fs.mi_rows.div_ceil(8))
        .ok_or(Error::AllocLimit)?;
    let mut out = Vec::new();
    out.try_reserve_exact(n).map_err(|_| Error::OutOfMemory)?;
    out.resize(n, 0u8);
    let side_of = |b: usize| Some(*BLOCK_WIDTH.get(b)?.max(BLOCK_HEIGHT.get(b)?));
    for y in 0..fs.mi_rows {
        for x in 0..fs.mi_cols {
            let size = fs.mi_sizes.get(y * fs.mi_cols + x);
            let side = size.and_then(|&b| side_of(usize::from(b)));
            if let (Some(side), Some(o)) = (side, out.get_mut((y >> 3) * cols + (x >> 3))) {
                *o = (*o).max(u8::try_from(side).unwrap_or(u8::MAX));
            }
        }
    }
    Ok(out)
}

/// Bytes of the CDFs and MV fields the slots `store` saved (`Prune::CDFS` and `Prune::MFMV`,
/// docs/inter-encoder.md step 10): per distinct frame, since the slots that took the same
/// frame share it, as the decoder books them, one `CdfContext` and 5 bytes per 8x8 unit of
/// its MV field (`Booked::mv_field`); 0 without the rules.
fn saved_bytes(store: &[Option<Arc<RefFrame>>]) -> usize {
    let mut n = 0usize;
    for (i, f) in store.iter().enumerate() {
        let Some(f) = f else { continue };
        if store.iter().take(i).flatten().any(|g| Arc::ptr_eq(f, g)) {
            continue;
        }
        if f.saved.cdfs.is_some() {
            n = n.saturating_add(size_of::<CdfContext>());
        }
        if let Some(m) = &f.saved.mv_field {
            n = n.saturating_add(m.v.mvs.len().saturating_mul(5));
        }
    }
    n
}

/// Entries of the cap ring (docs/inter-encoder.md 4.11): the frame rate times the window in
/// whole seconds, `ceil(window / timescale)`, the most frames in a window under the frame rate
/// check of [`VideoEncoder::encode`]; 0 without a rate cap; `None` on overflow.
fn cap_entries(opts: &VideoOptions) -> Option<usize> {
    let ts = u64::from(opts.timing.timescale.max(1));
    let seconds = opts.rate_cap.map_or(0, |c| c.window.div_ceil(ts));
    let n = u64::from(opts.timing.max_frames_per_second).checked_mul(seconds)?;
    usize::try_from(n).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::consts::{ALTREF_FRAME, GOLDEN_FRAME, LAST_FRAME, OBU_FRAME};
    use crate::ledger::SMALL;
    use std::sync::atomic::AtomicU64;

    fn format(width: u32, height: u32, bit_depth: u8, layout: Layout) -> VideoFormat {
        let color = ColorInfo {
            color_primaries: 2,
            transfer_characteristics: 2,
            matrix_coefficients: 2,
            color_range: false,
            chroma_sample_position: 0,
        };
        VideoFormat {
            width,
            height,
            bit_depth,
            layout,
            color,
        }
    }

    /// At most 30 frames per second, at least 20 ticks of 1/600 s apart.
    fn options(key_interval: u32) -> VideoOptions {
        VideoOptions {
            quality: 85,
            speed: Speed::Default,
            timing: VideoTiming {
                timescale: 600,
                min_gap: Some(20),
                max_frames_per_second: 30,
            },
            key_interval,
            rate_cap: None,
        }
    }

    /// The planes of frame `t` of an `f` stream: gradients that move with `t`.
    fn planes(f: &VideoFormat, t: usize) -> Vec<Vec<u16>> {
        let max = (1usize << f.bit_depth) - 1;
        let np = if f.layout == Layout::Mono { 1 } else { 3 };
        let plane = |p: usize| {
            let s = usize::from(p > 0);
            let (w, h) = ((f.width as usize + s) >> s, (f.height as usize + s) >> s);
            let v = (0..w * h).map(|i| (i % w * 3 + i / w * 2 + t * 5 + p * 40) % (max + 1));
            v.map(|x| x as u16).collect()
        };
        (0..np).map(plane).collect()
    }

    fn image<'a>(f: &VideoFormat, planes: &'a [Vec<u16>]) -> Image<'a> {
        let mut pl: [&[u16]; 3] = [&[]; 3];
        let mut strides = [0usize; 3];
        for (p, v) in planes.iter().enumerate() {
            let s = usize::from(p > 0);
            pl[p] = v;
            strides[p] = (f.width as usize + s) >> s;
        }
        Image {
            width: f.width,
            height: f.height,
            bit_depth: f.bit_depth,
            layout: f.layout,
            planes: pl,
            strides,
            color: f.color,
        }
    }

    /// Encodes frame `t` of `e`'s format at `pts` under `limits`, the cancel flag `cancel`.
    fn put_with(
        e: &mut VideoEncoder,
        t: usize,
        pts: u64,
        force_key: bool,
        metadata: &[Metadata],
        limits: &Limits,
        cancel: bool,
    ) -> Result<Unit, Error> {
        let f = e.format;
        let pl = planes(&f, t);
        let frame = VideoFrame {
            image: image(&f, &pl),
            pts,
            force_key,
            metadata,
        };
        let mut units = e.encode(&frame, limits, &AtomicBool::new(cancel))?;
        assert_eq!(units.len(), 1);
        let u = units.remove(0);
        assert_eq!((u.pts, u.referenced, u.decoded), (pts, true, 1));
        Ok(u)
    }

    /// `flush` of a fresh encoder returns no unit.
    #[test]
    fn flush_fresh_is_empty() {
        let f = format(64, 64, 8, Layout::Yuv420);
        let mut e = VideoEncoder::new(&f, &options(0), &Limits::default()).unwrap();
        let r = e.flush(&Limits::default(), &AtomicBool::new(false));
        assert!(r.unwrap().is_empty());
    }

    /// `put_with` with `DebugHooks::inter_skip`: every block of an inter frame is `skip` with
    /// `GLOBALMV`.
    fn put_inter(
        e: &mut VideoEncoder,
        t: usize,
        pts: u64,
        force_key: bool,
        metadata: &[Metadata],
        limits: &Limits,
        cancel: bool,
    ) -> Result<Unit, Error> {
        let f = e.format;
        let pl = planes(&f, t);
        let frame = VideoFrame {
            image: image(&f, &pl),
            pts,
            force_key,
            metadata,
        };
        let hooks = DebugHooks {
            inter_skip: true,
            ..DebugHooks::default()
        };
        e.encode_with(&frame, limits, &AtomicBool::new(cancel), &hooks)
            .map(|(u, _)| u)
    }

    fn put(e: &mut VideoEncoder, t: usize, pts: u64) -> Result<Unit, Error> {
        put_with(e, t, pts, false, &[], &Limits::default(), false)
    }

    /// The latest frame the slots keep, cropped, one `Vec` per plane.
    fn recon(e: &VideoEncoder) -> Vec<Vec<u16>> {
        let n = e.since_key.unwrap();
        let slot = if n == 0 { 0 } else { ((n - 1) % 3) as usize };
        cropped(e.store[slot].as_ref().unwrap())
    }

    /// The planes of `r`, cropped, one `Vec` per plane.
    fn cropped(r: &RefFrame) -> Vec<Vec<u16>> {
        let crop = |p: &crate::frame::Plane| {
            let mut v = Vec::new();
            for y in 0..p.height {
                v.extend_from_slice(&p.px[y * p.stride..y * p.stride + p.width]);
            }
            v
        };
        r.planes.iter().map(crop).collect()
    }

    fn decode_all(units: &[Unit]) -> Vec<crate::Frame> {
        let data: Vec<u8> = units.iter().flat_map(|u| u.obus.clone()).collect();
        crate::decode(
            &data,
            crate::Format::Section5,
            &crate::Options::default(),
            &Limits::default(),
            &AtomicBool::new(false),
        )
        .unwrap()
    }

    fn samples(p: &crate::Plane) -> Vec<u16> {
        match &p.data {
            crate::PlaneData::U8(v) => v.iter().map(|&x| u16::from(x)).collect(),
            crate::PlaneData::U16(v) => v.clone(),
        }
    }

    /// What a failed call must leave as it was.
    type State = (
        RefState,
        Vec<Option<usize>>,
        Option<u64>,
        Vec<u64>,
        Vec<u16>,
        Vec<(u64, u64)>,
        u64,
        Option<(u64, u64, Vec<Metadata>)>,
    );

    fn state(e: &VideoEncoder) -> State {
        let ptr = |s: &Option<Arc<RefFrame>>| s.as_ref().map(|a| Arc::as_ptr(a) as usize);
        let store: Vec<_> = e.store.iter().map(ptr).collect();
        (
            e.refs.clone(),
            store,
            e.since_key,
            e.recent.iter().copied().collect(),
            e.last_quarter.clone(),
            e.capped.iter().copied().collect(),
            e.kept,
            e.held.as_ref().map(|h| (h.pts, h.n, h.metadata.clone())),
        )
    }

    /// K P K P (`key_interval` 2) through the decoder, inter frames coded by the search: each
    /// key unit carries the sequence header and an inter unit does not, the slots keep the
    /// frame, and every decoded frame equals it.
    #[test]
    fn key_interval_round_trip() {
        for (w, h, bit_depth, layout) in [(64, 64, 8, Layout::Yuv420), (65, 33, 10, Layout::Mono)] {
            let f = format(w, h, bit_depth, layout);
            let mut e = VideoEncoder::new(&f, &options(2), &Limits::default()).unwrap();
            let (mut units, mut recons) = (Vec::new(), Vec::new());
            for t in 0..4 {
                let u = put(&mut e, t, t as u64 * 20).unwrap();
                assert_eq!(u.key, t.is_multiple_of(2));
                assert_eq!(u.sample(), &u.obus[2..]);
                assert_eq!(u.sample().starts_with(e.sequence_header()), u.key);
                assert!(e.store.iter().all(Option::is_some));
                assert_eq!(e.refs.slots[7].ref_order_hint, 0);
                units.push(u);
                recons.push(recon(&e));
            }
            let frames = decode_all(&units);
            assert_eq!(frames.len(), 4);
            for (t, (fr, r)) in frames.iter().zip(&recons).enumerate() {
                assert_eq!(fr.frame_type == 0, t.is_multiple_of(2));
                let got: Vec<Vec<u16>> = fr.planes.iter().map(samples).collect();
                assert_eq!(&got, r);
            }
        }
    }

    /// The slot plan of docs/inter-encoder.md 4.1 for the first frames after a key frame.
    #[test]
    fn slot_plan_rule() {
        assert_eq!(slot_plan(1), (0x01, [2, 1, 0, 3, 3, 3, 3]));
        assert_eq!(slot_plan(2), (0x02, [0, 2, 1, 3, 3, 3, 3]));
        assert_eq!(slot_plan(3), (0x04, [1, 0, 2, 3, 3, 3, 3]));
        assert_eq!(slot_plan(4), (0x01, [2, 1, 0, 3, 3, 3, 3]));
        assert_eq!(slot_plan(16), (0xf8 | 0x01, [2, 1, 0, 3, 3, 3, 3]));
        assert_eq!(slot_plan(32), (0xf8 | 0x02, [0, 2, 1, 3, 3, 3, 3]));
    }

    /// An error or a cancel in frame 3, an inter frame, leaves the encoder as it was: the next
    /// call's unit is that of a stream where frame 3 was never tried.
    #[test]
    fn failed_frame_leaves_no_trace() {
        let f = format(64, 64, 8, Layout::Yuv420);
        let limits = Limits::default();
        let mut a = VideoEncoder::new(&f, &options(0), &limits).unwrap();
        let mut b = VideoEncoder::new(&f, &options(0), &limits).unwrap();
        for t in 0..2 {
            let pts = t as u64 * 20;
            let u = put_inter(&mut a, t, pts, false, &[], &limits, false).unwrap();
            assert_eq!(u.key, t == 0);
            let r = put_inter(&mut b, t, pts, false, &[], &limits, false);
            assert_eq!(r, Ok(u));
        }
        let before = state(&b);
        let r = put_inter(&mut b, 2, 40, false, &[], &limits, true);
        assert_eq!(r, Err(Error::Cancelled));
        assert_eq!(state(&b), before);
        let bad = [Metadata {
            metadata_type: 0,
            payload: Vec::new(),
        }];
        let r = put_inter(&mut b, 2, 40, false, &bad, &limits, false);
        assert!(matches!(r, Err(Error::InvalidInput(_))));
        assert_eq!(state(&b), before);
        // Room for the stream's buffers, not for the frame.
        let small = Limits {
            max_alloc: b.stream_bytes + SMALL,
            ..limits
        };
        let r = put_inter(&mut b, 2, 40, false, &[], &small, false);
        assert_eq!(r, Err(Error::AllocLimit));
        assert_eq!(state(&b), before);
        let u = put_inter(&mut a, 3, 60, false, &[], &limits, false).unwrap();
        assert!(!u.key);
        let r = put_inter(&mut b, 3, 60, false, &[], &limits, false);
        assert_eq!(r, Ok(u));
        assert_eq!(
            (a.refs, a.since_key, a.recent),
            (b.refs, b.since_key, b.recent)
        );
    }

    /// With a cap of the key frame's bytes over 40 ticks, frame 1 (`pts` 20, the key frame in
    /// its window) breaks it at every quality: `RateCap`, the state unchanged. Frame 2 at `pts`
    /// 40, whose window `(0, 40]` leaves the key frame out, then gives the unit of a stream that
    /// never tried frame 1, and the cap ring holds that unit alone.
    #[test]
    fn rate_cap_leaves_no_trace() {
        let f = format(64, 64, 8, Layout::Yuv420);
        let o = options(0);
        let mut free = VideoEncoder::new(&f, &o, &Limits::default()).unwrap();
        let key = put(&mut free, 0, 0).unwrap().obus.len() as u64;
        let rate_cap = Some(RateCap {
            max_bytes: key,
            window: 40,
        });
        let o = VideoOptions { rate_cap, ..o };
        let mut a = VideoEncoder::new(&f, &o, &Limits::default()).unwrap();
        let mut b = VideoEncoder::new(&f, &o, &Limits::default()).unwrap();
        for e in [&mut a, &mut b] {
            put(e, 0, 0).unwrap();
            assert_eq!(e.capped, [(0, key)]);
        }
        let before = state(&a);
        assert_eq!(put(&mut a, 1, 20), Err(Error::RateCap));
        assert_eq!(state(&a), before);
        let u = put(&mut b, 2, 40).unwrap();
        assert_eq!(put(&mut a, 2, 40).as_ref(), Ok(&u));
        assert_eq!(a.capped, [(40, u.obus.len() as u64)]);
        assert_eq!(a.capped, b.capped);
    }

    /// A forced key frame that is cancelled leaves no trace; the next frame, an inter frame,
    /// encodes and decodes after the first.
    #[test]
    fn cancelled_forced_key() {
        let f = format(64, 64, 8, Layout::Yuv420);
        let limits = Limits::default();
        let mut e = VideoEncoder::new(&f, &options(0), &limits).unwrap();
        let first = put_inter(&mut e, 0, 0, false, &[], &limits, false).unwrap();
        let before = state(&e);
        let r = put_inter(&mut e, 1, 20, true, &[], &limits, true);
        assert_eq!(r, Err(Error::Cancelled));
        assert_eq!(state(&e), before);
        let next = put_inter(&mut e, 1, 20, false, &[], &limits, false).unwrap();
        assert!(!next.key);
        let frames = decode_all(&[first, next]);
        assert_eq!(frames.len(), 2);
        let got: Vec<Vec<u16>> = frames[1].planes.iter().map(samples).collect();
        assert_eq!(got, recon(&e));
    }

    /// `InvalidInput` at `new` for `min_gap` `None`, a rate cap with a 0, `quality` above 100
    /// and 4:4:4; at `encode` for a `pts` that does not increase, a gap below `min_gap`, one
    /// frame too many in 1 s and an image of another size, each with the state unchanged.
    #[test]
    fn invalid_input() {
        let f = format(64, 64, 8, Layout::Yuv420);
        let limits = Limits::default();
        let o = options(0);
        let new = |o: VideoOptions, f: VideoFormat| VideoEncoder::new(&f, &o, &limits).map(|_| ());
        let invalid = |r: Result<(), Error>| matches!(r, Err(Error::InvalidInput(_)));
        let timing = VideoTiming {
            min_gap: None,
            ..o.timing
        };
        assert!(invalid(new(VideoOptions { timing, ..o }, f)));
        for (max_bytes, window) in [(0, 600), (1000, 0)] {
            let rate_cap = Some(RateCap { max_bytes, window });
            assert!(invalid(new(VideoOptions { rate_cap, ..o }, f)));
        }
        assert!(invalid(new(VideoOptions { quality: 101, ..o }, f)));
        let yuv444 = VideoFormat {
            layout: Layout::Yuv444,
            ..f
        };
        assert!(invalid(new(o, yuv444)));
        let rate_cap = Some(RateCap {
            max_bytes: 1,
            window: 1,
        });
        assert_eq!(new(VideoOptions { rate_cap, ..o }, f), Ok(()));

        // At most 2 frames in any (pts - 600, pts].
        let two = VideoOptions {
            timing: VideoTiming {
                max_frames_per_second: 2,
                ..o.timing
            },
            ..o
        };
        let mut e = VideoEncoder::new(&f, &two, &limits).unwrap();
        put(&mut e, 0, 100).unwrap();
        let before = state(&e);
        // The same pts, an earlier one, a gap of 19.
        for pts in [100, 99, 119] {
            assert!(invalid(put(&mut e, 1, pts).map(|_| ())));
            assert_eq!(state(&e), before);
        }
        put(&mut e, 1, 120).unwrap();
        let before = state(&e);
        // A third frame within 600 ticks of the first: also at 699, not at 700.
        for pts in [140, 699] {
            assert!(invalid(put(&mut e, 2, pts).map(|_| ())));
            assert_eq!(state(&e), before);
        }
        let other = format(64, 48, 8, Layout::Yuv420);
        let pl = planes(&other, 0);
        let frame = VideoFrame {
            image: image(&other, &pl),
            pts: 700,
            force_key: false,
            metadata: &[],
        };
        let r = e.encode(&frame, &limits, &AtomicBool::new(false));
        assert!(invalid(r.map(|_| ())));
        assert_eq!(state(&e), before);
        put(&mut e, 2, 700).unwrap();
        assert_eq!(e.recent, [120, 700]);
    }

    /// The stream's buffers count in every frame's ledger, whose peak is the most the stream
    /// needs: with `max_alloc` at the peak the same units come out; with less than the stream's
    /// buffers `new` fails with `AllocLimit`. The buffers of 200x120 4:2:0: 4 frames of 256x128
    /// luma `u16` samples and their chroma (393,216 bytes), the quarter-scale planes of 50x30
    /// (4,500) and 30 `pts` (240).
    #[test]
    fn ledger_peak() {
        let f = format(200, 120, 10, Layout::Yuv420);
        let o = options(2);
        let one = Limits {
            max_threads: 1,
            ..Limits::default()
        };
        let mut e = VideoEncoder::new(&f, &o, &one).unwrap();
        assert_eq!(e.stream_bytes, 393_216 + 4_500 + 240);
        let (mut units, mut peak) = (Vec::new(), 0);
        for t in 0..3 {
            units.push(put_with(&mut e, t, t as u64 * 20, false, &[], &one, false).unwrap());
            peak = peak.max(e.peak);
        }
        let held = e.stream_bytes + SMALL;
        let peak = usize::try_from(peak).unwrap();
        assert!(peak > held);
        let at = |max_alloc: usize| Limits { max_alloc, ..one };
        let mut e = VideoEncoder::new(&f, &o, &at(peak)).unwrap();
        for (t, u) in units.iter().enumerate() {
            let r = put_with(&mut e, t, t as u64 * 20, false, &[], &at(peak), false);
            assert_eq!(r.as_ref(), Ok(u));
        }
        let r = VideoEncoder::new(&f, &o, &at(held - 1));
        assert_eq!(r.map(|_| ()), Err(Error::AllocLimit));
        assert!(VideoEncoder::new(&f, &o, &at(held)).is_ok());
    }

    /// docs/inter-encoder.md step 10 (a1): with `Prune::CDFS` every frame keeps its frame-end
    /// CDFs and each inter frame codes with LAST's. K P P P P P through the decoder gives each
    /// reconstruction, and after it the slots hold 4 saved sets (the three latest frames and the
    /// key frame), which the next frame's ledger preloads. Without the rule (2489) nothing is
    /// saved; the default rules without `MFMV` (3001; the default, 261049, also saves MV fields)
    /// have it. The stream is built from the same hooks, so `MFMV` is off in both.
    #[test]
    fn cdfs_saved_with_rule() {
        let f = format(64, 64, 8, Layout::Yuv420);
        let no_mfmv = Prune::DEFAULT.rules & !Prune::MFMV;
        let cases = [(no_mfmv & !Prune::CDFS, false), (no_mfmv, true)];
        for (rules, on) in cases {
            let hooks = DebugHooks {
                prune: Some(Prune {
                    rules,
                    ..Prune::DEFAULT
                }),
                ..DebugHooks::default()
            };
            let limits = Limits::default();
            let mut e = VideoEncoder::new_with(&f, &options(0), &limits, &hooks).unwrap();
            let (mut units, mut recons) = (Vec::new(), Vec::new());
            for t in 0..6 {
                let pl = planes(&f, t);
                let frame = VideoFrame {
                    image: image(&f, &pl),
                    pts: t as u64 * 20,
                    force_key: false,
                    metadata: &[],
                };
                let cancel = AtomicBool::new(false);
                let (u, r) = e
                    .encode_with(&frame, &Limits::default(), &cancel, &hooks)
                    .unwrap();
                assert_eq!(r.saved.cdfs.is_some(), on, "frame {t}");
                units.push(u);
                recons.push(recon(&e));
            }
            let sets = if on { 4 } else { 0 };
            assert_eq!(saved_bytes(&e.store), sets * size_of::<CdfContext>());
            let frames = decode_all(&units);
            assert_eq!(frames.len(), 6);
            for (fr, r) in frames.iter().zip(&recons) {
                let got: Vec<Vec<u16>> = fr.planes.iter().map(samples).collect();
                assert_eq!(&got, r);
            }
        }
    }

    /// docs/inter-encoder.md step 10 (b): with `Prune::MFMV` the stream has
    /// `enable_ref_frame_mvs` and every inter frame saves its MV field and codes
    /// `use_ref_frame_mvs` 1. K P P P P P through the decoder gives each reconstruction, the key
    /// frame's unit starts with `sequence_header()`, and after it the slots hold 4 distinct
    /// frames, 3 of them with a field (the key frame has none), which the next frame's ledger
    /// preloads with their CDFs. Without the bit (3001) nothing is saved, and a spec whose bit
    /// is not the stream's is `InvalidInput` (`VideoEncoder::new` has the bit, as the default).
    #[test]
    fn mfmv_saved_with_bit() {
        let f = format(64, 64, 8, Layout::Yuv420);
        let n8 = (64 / 8) * (64 / 8);
        let limits = Limits::default();
        let cancel = AtomicBool::new(false);
        let rules = |on: bool| Prune {
            rules: if on {
                Prune::DEFAULT.rules
            } else {
                Prune::DEFAULT.rules & !Prune::MFMV
            },
            ..Prune::DEFAULT
        };
        let hooks = |on| DebugHooks {
            prune: Some(rules(on)),
            ..DebugHooks::default()
        };
        for on in [false, true] {
            let mut e = VideoEncoder::new_with(&f, &options(0), &limits, &hooks(on)).unwrap();
            assert_eq!(e.seq.enable_ref_frame_mvs, on);
            let (mut units, mut recons) = (Vec::new(), Vec::new());
            for t in 0..6 {
                let pl = planes(&f, t);
                let frame = VideoFrame {
                    image: image(&f, &pl),
                    pts: t as u64 * 20,
                    force_key: false,
                    metadata: &[],
                };
                let r = e.encode_with(&frame, &limits, &cancel, &hooks(on));
                let (u, r) = r.unwrap();
                assert_eq!(r.saved.mv_field.is_some(), on && t > 0, "frame {t}");
                assert_eq!(u.sample().starts_with(e.sequence_header()), t == 0);
                units.push(u);
                recons.push(recon(&e));
            }
            let fields = if on { 3 * n8 * 5 } else { 0 };
            assert_eq!(
                saved_bytes(&e.store),
                4 * size_of::<CdfContext>() + fields,
                "{on}"
            );
            let frames = decode_all(&units);
            assert_eq!(frames.len(), 6);
            for (fr, r) in frames.iter().zip(&recons) {
                let got: Vec<Vec<u16>> = fr.planes.iter().map(samples).collect();
                assert_eq!(&got, r, "{on}");
            }
        }
        let mut plain = VideoEncoder::new(&f, &options(0), &limits).unwrap();
        assert!(plain.seq.enable_ref_frame_mvs);
        let pl = planes(&f, 0);
        let frame = VideoFrame {
            image: image(&f, &pl),
            pts: 0,
            force_key: false,
            metadata: &[],
        };
        let r = plain.encode_with(&frame, &limits, &cancel, &hooks(false));
        assert!(matches!(r, Err(Error::InvalidInput(_))));
    }

    /// A coded frame: its unit, its reconstruction and `VideoEncoder::decisions`.
    type Coded = (Unit, Vec<Vec<u16>>, (u64, u8, u64));

    /// Frames `0..n` of `content(t)` (`pts` `t * 20`) through a new stream of `f` and `o`
    /// under `limits`, with the rules `rules` and the tile layout `tiles`.
    fn encode_rules(
        (f, o): (&VideoFormat, &VideoOptions),
        limits: &Limits,
        tiles: Option<(u8, u8)>,
        n: u64,
        content: &dyn Fn(u64) -> Vec<Vec<u16>>,
        rules: u32,
    ) -> Vec<Coded> {
        let hooks = DebugHooks {
            prune: Some(Prune {
                rules,
                ..Prune::DEFAULT
            }),
            tile_layout_log2: tiles,
            ..DebugHooks::default()
        };
        let mut e = VideoEncoder::new_with(f, o, limits, &hooks).unwrap();
        let cancel = AtomicBool::new(false);
        let mut out = Vec::new();
        for t in 0..n {
            let pl = content(t);
            let frame = VideoFrame {
                image: image(f, &pl),
                pts: t * 20,
                force_key: false,
                metadata: &[],
            };
            let (u, _) = e.encode_with(&frame, limits, &cancel, &hooks).unwrap();
            out.push((u, recon(&e), e.decisions));
        }
        out
    }

    /// `a1` against `off`, frame by frame: the same reconstruction, RD cost, `cdef_bits` and
    /// block decisions, other units in the inter frames, and `a1` decodes to its
    /// reconstructions.
    fn same_decisions(off: &[Coded], a1: &[Coded], what: &str) {
        assert_eq!(off.len(), a1.len(), "{what}");
        for (t, (o, a)) in off.iter().zip(a1).enumerate() {
            assert!(o.1 == a.1, "{what} frame {t}: reconstruction");
            assert_eq!(o.2, a.2, "{what} frame {t}: decisions");
            assert!(t == 0 || o.0 != a.0, "{what} frame {t}: same unit");
        }
        let units: Vec<Unit> = a1.iter().map(|c| c.0.clone()).collect();
        let frames = decode_all(&units);
        assert_eq!(frames.len(), a1.len(), "{what}");
        for (t, (fr, c)) in frames.iter().zip(a1).enumerate() {
            let got: Vec<Vec<u16>> = fr.planes.iter().map(samples).collect();
            assert!(got == c.1, "{what} frame {t}: decoded");
        }
    }

    /// Frame `t` of 8-bit 4:2:0 `f` with regions that want different CDEF strengths (as the
    /// `quads` image of `tests/encode.rs`: a gradient, noise, hard edges, a fine texture),
    /// moving 2 samples across per frame.
    fn quads(f: &VideoFormat, t: u64) -> Vec<Vec<u16>> {
        let (w, h) = (f.width as usize, f.height as usize);
        let plane = |p: usize| -> Vec<u16> {
            let s = usize::from(p > 0);
            let (pw, ph) = ((w + s) >> s, (h + s) >> s);
            let px = |i: usize| {
                let (x, y) = (((i % pw) << s) + 2 * t as usize, (i / pw) << s);
                let n = ((x * 31 + y * 17 + p * 3) % 23) as u16;
                match (x < w / 2, y < h / 2) {
                    (true, true) => (40 + x / 3 + y / 3) as u16,
                    (false, true) => 60 + n * 6,
                    (true, false) if (x + y) % 16 < 8 => 50,
                    (true, false) => 200,
                    (false, false) => (100 + (x % 9) * 10 + y % 5) as u16,
                }
            };
            (0..pw * ph).map(px).collect()
        };
        (0..3).map(plane).collect()
    }

    /// docs/inter-encoder.md step 10 (a1): `Prune::CDFS` on the default rules without `MFMV`
    /// (3001) codes each inter frame with LAST's CDFs but decides on the defaults, as the rules
    /// without it (2489): [`same_decisions`] for K and 7 P of moving gradients
    /// under grain at 128x96 4:2:0 8-bit and monochrome 10-bit, and for K and 3 P of `quads` at
    /// 256x192 in 2x2 tiles at qualities 10, 40 and 70, at 1 and 2 threads, where pass 2 runs
    /// (`cdef_bits` above 0) in some P frame.
    #[test]
    fn cdfs_decides_as_without() {
        let off = Prune::DEFAULT.rules & !(Prune::CDFS | Prune::MFMV);
        let a1 = Prune::DEFAULT.rules & !Prune::MFMV;
        let one = Limits::default();
        for (bit_depth, layout) in [(8, Layout::Yuv420), (10, Layout::Mono)] {
            let f = format(128, 96, bit_depth, layout);
            let content = |t: u64| grain(&f, &planes(&f, t as usize), t + 1);
            let at = |rules| encode_rules((&f, &options(0)), &one, None, 8, &content, rules);
            let what = format!("128x96 {bit_depth}-bit");
            same_decisions(&at(off), &at(a1), &what);
        }
        let f = format(256, 192, 8, Layout::Yuv420);
        let content = |t: u64| quads(&f, t);
        let mut bits = Vec::new();
        for quality in [10, 40, 70] {
            let o = VideoOptions {
                quality,
                ..options(0)
            };
            for max_threads in [1, 2] {
                let limits = Limits {
                    max_threads,
                    ..Limits::default()
                };
                let tiles = Some((1, 1));
                let at = |rules| encode_rules((&f, &o), &limits, tiles, 4, &content, rules);
                let a = at(a1);
                let what = format!("2x2 tiles, quality {quality}, {max_threads} threads");
                same_decisions(&at(off), &a, &what);
                bits.extend(a.iter().skip(1).map(|c| c.2.1));
            }
        }
        assert!(bits.iter().any(|&b| b > 0), "{bits:?}");
    }

    /// The order hint of the golden frame that inter frame `n` refers to: the last frame at a
    /// multiple of `GOLDEN_INTERVAL` before it, the key frame (0) first.
    fn golden_before(n: u64) -> u64 {
        (n - 1) / GOLDEN_INTERVAL * GOLDEN_INTERVAL
    }

    /// docs/inter-encoder.md 4.1 for the 40 inter frames after a key frame, as the decoder's
    /// parse of each header gives it (`RefState::update` of the parsed header): frame `n` goes to
    /// slot `(n - 1) % 3`, and at every 16th frame to slots 3 to 7 too; the order hints its
    /// `ref_frame_idx` named are `n - 1`, `n - 2` and `n - 3` (the key frame below 0) for LAST,
    /// LAST2 and LAST3 and the golden frame's for GOLDEN and its aliases. The slots that hold one
    /// frame share one `Arc`, and the slots hold 3 or 4 distinct frames (`HELD_FRAMES`, the
    /// frames `stream_charge` books).
    #[test]
    fn slot_plan_40_frames() {
        let f = format(64, 64, 8, Layout::Yuv420);
        let limits = Limits::default();
        let mut e = VideoEncoder::new(&f, &options(0), &limits).unwrap();
        for n in 0..=40u64 {
            let u = put_inter(&mut e, n as usize, n * 20, false, &[], &limits, false).unwrap();
            assert_eq!(u.key, n == 0);
            let hint = |s: usize| u64::from(e.refs.slots[s].ref_order_hint);
            let golden = n / GOLDEN_INTERVAL * GOLDEN_INTERVAL;
            for s in 3..NUM_REF_FRAMES {
                assert_eq!(hint(s), golden, "frame {n} slot {s}");
            }
            for m in n.saturating_sub(2).max(1)..=n {
                assert_eq!(hint(((m - 1) % 3) as usize), m, "frame {n}");
            }
            if n > 0 {
                let (refresh, _) = slot_plan(n);
                let this = ((n - 1) % 3) as usize;
                let golden_bits = if n.is_multiple_of(GOLDEN_INTERVAL) {
                    0xf8
                } else {
                    0
                };
                assert_eq!(refresh, (1 << this) | golden_bits, "frame {n}");
                let used = e.refs.slots[this].saved_order_hints;
                let back = |k: u64| u32::try_from(n.saturating_sub(k)).unwrap();
                let g = u32::try_from(golden_before(n)).unwrap();
                let want = [back(1), back(2), back(3), g, g, g, g];
                assert_eq!(used[LAST_FRAME..], want, "frame {n}");
            }
            let ptr = |s: usize| e.store[s].as_ref().map(Arc::as_ptr);
            let mut held: Vec<u64> = (0..NUM_REF_FRAMES).map(hint).collect();
            for a in 0..NUM_REF_FRAMES {
                for b in 0..NUM_REF_FRAMES {
                    assert_eq!(
                        hint(a) == hint(b),
                        ptr(a) == ptr(b),
                        "frame {n} slots {a} {b}"
                    );
                }
            }
            held.sort_unstable();
            held.dedup();
            assert!(held.len() <= HELD_FRAMES, "frame {n}: {held:?}");
            assert!(n < 3 || held.len() >= 3, "frame {n}: {held:?}");
        }
    }

    /// Noise of the format `f` from `seed`: each sample a hash of its place, so no motion of
    /// another seed's planes predicts it.
    fn noise(f: &VideoFormat, seed: u64) -> Vec<Vec<u16>> {
        let max = (1u64 << f.bit_depth) - 1;
        let np = if f.layout == Layout::Mono { 1 } else { 3 };
        let plane = |p: usize| {
            let s = usize::from(p > 0);
            let n = ((f.width as usize + s) >> s) * ((f.height as usize + s) >> s);
            let v = (0..n as u64).map(|i| {
                let z = (i + ((seed * 3 + p as u64) << 32)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                ((z >> 40) % (max + 1)) as u16
            });
            v.collect()
        };
        (0..np).map(plane).collect()
    }

    /// Content that comes back every 16 frames (A at frames 0, 16 and 32, B between) is coded
    /// from GOLDEN when it comes back: the key frame, then frame 16, is the golden frame then.
    #[test]
    fn returning_content_picks_golden() {
        let f = format(64, 64, 8, Layout::Yuv420);
        let mut e = VideoEncoder::new(&f, &options(0), &Limits::default()).unwrap();
        let (a, b) = (noise(&f, 1), noise(&f, 2));
        for t in 0..=32u64 {
            let pl = if t.is_multiple_of(GOLDEN_INTERVAL) {
                &a
            } else {
                &b
            };
            let frame = VideoFrame {
                image: image(&f, pl),
                pts: t * 20,
                force_key: false,
                metadata: &[],
            };
            let hooks = DebugHooks::default();
            let cancel = AtomicBool::new(false);
            e.encode_with(&frame, &Limits::default(), &cancel, &hooks)
                .unwrap();
            if t > 0 && t.is_multiple_of(GOLDEN_INTERVAL) {
                let golden = e.ref_units[GOLDEN_FRAME];
                // 16 x 16 units of 4x4 at 64x64.
                assert!(golden * 2 > 256, "frame {t}: {:?}", e.ref_units);
            }
        }
    }

    /// `base` at 3/4 with fresh noise below 32 of the seed `seed` added: a still texture under
    /// grain.
    fn grain(f: &VideoFormat, base: &[Vec<u16>], seed: u64) -> Vec<Vec<u16>> {
        let mix = |(b, g): (&Vec<u16>, Vec<u16>)| -> Vec<u16> {
            b.iter().zip(g).map(|(&b, g)| b * 3 / 4 + g % 32).collect()
        };
        base.iter().zip(noise(f, seed)).map(mix).collect()
    }

    /// Codes the planes `pl` as frame `t` of `e` (`pts` `t * 20`) at the default hooks.
    fn put_planes(e: &mut VideoEncoder, pl: &[Vec<u16>], t: u64) -> Unit {
        let f = e.format;
        let frame = VideoFrame {
            image: image(&f, pl),
            pts: t * 20,
            force_key: false,
            metadata: &[],
        };
        let hooks = DebugHooks::default();
        let cancel = AtomicBool::new(false);
        e.encode_with(&frame, &Limits::default(), &cancel, &hooks)
            .unwrap()
            .0
    }

    /// The inter transform search (docs/inter-encoder.md step 9) on a still texture under
    /// grain: at `Slow` frames 1 and 2 code non-skip inter blocks with split transforms and
    /// with luma types other than `DCT_DCT`; at `Default`, which does not search, none; at both
    /// the decoder gives back each frame's reconstruction.
    #[test]
    fn grain_uses_inter_transforms() {
        let f = format(64, 64, 8, Layout::Yuv420);
        let base = planes(&f, 0);
        for speed in [Speed::Slow, Speed::Default] {
            let o = VideoOptions {
                speed,
                ..options(0)
            };
            let mut e = VideoEncoder::new(&f, &o, &Limits::default()).unwrap();
            let (mut units, mut recons) = (Vec::new(), Vec::new());
            let (mut split, mut typed) = (0, 0);
            for t in 0..3u64 {
                units.push(put_planes(&mut e, &grain(&f, &base, t + 1), t));
                recons.push(recon(&e));
                if t > 0 {
                    split += e.split_units;
                    typed += e.typed_units;
                }
            }
            if speed == Speed::Slow {
                assert!(split > 0 && typed > 0, "{speed:?} {split} {typed}");
            } else {
                assert_eq!((split, typed), (0, 0), "{speed:?}");
            }
            let frames = decode_all(&units);
            assert_eq!(frames.len(), 3, "{speed:?}");
            for (t, (fr, r)) in frames.iter().zip(&recons).enumerate() {
                let got: Vec<Vec<u16>> = fr.planes.iter().map(samples).collect();
                assert_eq!(&got, r, "{speed:?} frame {t}");
            }
        }
    }

    /// A still texture under fresh grain each frame is coded in good part from the average of
    /// two references, which halves the variance of their grain: compound blocks from frame 3
    /// on (frame 2 is the first with two distinct references). Frame 3 codes 12 of its 256
    /// units of 4x4 as compound (the first run, the same on every CPU).
    #[test]
    fn grain_picks_compound() {
        let f = format(64, 64, 8, Layout::Yuv420);
        let mut e = VideoEncoder::new(&f, &options(0), &Limits::default()).unwrap();
        let base = planes(&f, 0);
        let mut comp = 0;
        for t in 0..6u64 {
            put_planes(&mut e, &grain(&f, &base, t + 1), t);
            if t >= 3 {
                comp += e.comp_units;
            }
        }
        assert!(comp >= 12, "{comp}");
    }

    /// A still sequence is coded mostly as skip mode from frame 2 on, the first frame with
    /// `skip_mode_present` (two distinct forward references); without switchable filters,
    /// as the count was measured without them and without `MFMV` (953).
    #[test]
    fn still_picks_skip_mode() {
        use crate::enc::api::Prune;
        let f = format(64, 64, 8, Layout::Yuv420);
        let pl = planes(&f, 0);
        let hooks = DebugHooks {
            prune: Some(Prune {
                rules: Prune::DEFAULT.rules & !(Prune::FILTERS | Prune::MFMV),
                ..Prune::DEFAULT
            }),
            ..DebugHooks::default()
        };
        let mut e = VideoEncoder::new_with(&f, &options(0), &Limits::default(), &hooks).unwrap();
        let cancel = AtomicBool::new(false);
        for t in 0..5u64 {
            let frame = VideoFrame {
                image: image(&f, &pl),
                pts: t * 20,
                force_key: false,
                metadata: &[],
            };
            e.encode_with(&frame, &Limits::default(), &cancel, &hooks)
                .unwrap();
            if t >= 2 {
                let units = (e.comp_units, e.skip_mode_units);
                assert!(e.skip_mode_units * 2 > 256, "frame {t}: {units:?}");
            }
        }
    }

    /// A hierarchy of depth 1 under a ceiling (6.3) every size of these tests fits.
    const DEEP: Hierarchy = Hierarchy {
        max_depth: 1,
        level_ceiling: 19,
    };

    /// [`VideoEncoder::push`] of frame `t` of `e`'s format at `pts` with `force_key`
    /// (`frame` `(t, pts, force_key)`; `None` flushes), with `metadata`, under `limits`, the
    /// cancel flag `cancel` and `hooks`.
    fn push_t(
        e: &mut VideoEncoder,
        frame: Option<(usize, u64, bool)>,
        metadata: &[Metadata],
        limits: &Limits,
        cancel: bool,
        hooks: &DebugHooks,
    ) -> Result<Vec<(Unit, Arc<RefFrame>)>, Error> {
        let f = e.format;
        let cancel = AtomicBool::new(cancel);
        let Some((t, pts, force_key)) = frame else {
            return e.push(None, limits, &cancel, hooks);
        };
        let pl = planes(&f, t);
        let frame = VideoFrame {
            image: image(&f, &pl),
            pts,
            force_key,
            metadata,
        };
        e.push(Some(&frame), limits, &cancel, hooks)
    }

    /// `push_t` of frame `t` at `pts` `t * 20` (`None` flushes), with no metadata, the default
    /// limits and hooks.
    fn push_plain(e: &mut VideoEncoder, t: Option<usize>) -> Vec<(Unit, Arc<RefFrame>)> {
        let frame = t.map(|t| (t, t as u64 * 20, false));
        let hooks = DebugHooks::default();
        push_t(e, frame, &[], &Limits::default(), false, &hooks).unwrap()
    }

    /// The units of `v`.
    fn only(v: Vec<(Unit, Arc<RefFrame>)>) -> Vec<Unit> {
        v.into_iter().map(|(u, _)| u).collect()
    }

    /// The `obu_type` of each OBU of `u`.
    fn obu_types(u: &Unit) -> Vec<u8> {
        let obus = crate::obu::ObuIter::new(&u.obus, crate::Format::Section5);
        obus.map(|o| o.unwrap().header.obu_type).collect()
    }

    /// Checks that the decode of `units` gives one frame per unit, each the reconstruction of
    /// its unit.
    fn decodes_to(units: &[(Unit, Arc<RefFrame>)], what: &str) -> Vec<crate::Frame> {
        let frames = decode_all(&only(units.to_vec()));
        assert_eq!(frames.len(), units.len(), "{what}");
        for (i, (fr, (_, r))) in frames.iter().zip(units).enumerate() {
            let got: Vec<Vec<u16>> = fr.planes.iter().map(samples).collect();
            assert!(got == cropped(r), "{what} frame {i}");
        }
        frames
    }

    /// The slot plan of depth 1 (docs/inter-encoder.md 4.1) for the first kept frames after a
    /// key frame and for kept frame 8 with the golden frame.
    #[test]
    fn group_plan_rule() {
        use Role::{B, Hidden, P};
        assert_eq!(group_plan(1, Hidden, false), slot_plan(1));
        assert_eq!(group_plan(1, B, false), (0x00, [2, 1, 1, 3, 3, 3, 0]));
        assert_eq!(group_plan(1, P, false), (0x01, [2, 1, 0, 3, 3, 3, 3]));
        assert_eq!(group_plan(2, Hidden, true), (0x02, [0, 2, 1, 3, 3, 3, 3]));
        assert_eq!(group_plan(2, B, false), (0x00, [0, 2, 2, 3, 3, 3, 1]));
        assert_eq!(group_plan(8, B, true), (0xf8, [0, 2, 2, 3, 3, 3, 1]));
        assert_eq!(group_plan(8, P, true), (0xfa, [0, 2, 1, 3, 3, 3, 3]));
    }

    /// Depth 1 through the decoder: the key frame, then each inter frame held until the next,
    /// both units out with it, and frame 7, held at the end, out at the flush as a shown inter
    /// frame. Each unit has the fields of its kind, only the key frame's carries the sequence
    /// header, the unit that shows hidden frame `j` is the `show_existing_frame` of its slot
    /// `(j - 1) % 3` alone, the hidden frame's `base_q_idx` is its group's (no offset without
    /// the filter), and the decode gives every frame in presentation order, each the
    /// reconstruction of its unit.
    #[test]
    fn depth1_round_trip() {
        let cases = [
            (64, 64, 8, Layout::Yuv420),
            (65, 33, 10, Layout::Mono),
            (64, 64, 10, Layout::Yuv420),
        ];
        for (w, h, bit_depth, layout) in cases {
            let what = format!("{w}x{h} {bit_depth}-bit");
            let f = format(w, h, bit_depth, layout);
            let limits = Limits::default();
            let mut e = VideoEncoder::new_hierarchy(&f, &options(0), &DEEP, &limits).unwrap();
            assert_eq!(e.depth, 1, "{what}");
            let mut units = Vec::new();
            for t in 0..8 {
                let got = push_plain(&mut e, Some(t));
                let want = match t {
                    0 => 1,
                    _ if t.is_multiple_of(2) => 2,
                    _ => 0,
                };
                assert_eq!(got.len(), want, "{what} frame {t}");
                if t == 2 {
                    // The hidden frame (display index 2) went to slot 0.
                    assert_eq!(e.refs.slots[0].ref_order_hint, 2, "{what}");
                    assert_eq!(e.kept, 1, "{what}");
                }
                units.extend(got);
            }
            units.extend(push_plain(&mut e, None));
            assert_eq!(units.len(), 8, "{what}");
            for (i, (u, _)) in units.iter().enumerate() {
                let i = i as u64;
                let want = match i {
                    0 => (true, true, 1),
                    7 => (false, true, 1),
                    _ if i.is_multiple_of(2) => (false, false, 0),
                    _ => (false, true, 2),
                };
                let got = (u.key, u.referenced, u.decoded);
                assert_eq!((u.pts, got), (i * 20, want), "{what} unit {i}");
                assert_eq!(u.sample().starts_with(e.sequence_header()), i == 0);
                if want.2 == 0 {
                    let s = ((i / 2 - 1) % 3) as u8;
                    assert_eq!(u.obus, [0x12, 0x00, 0x1a, 0x01, 0x88 | (s << 4)], "{what}");
                    let shown = units[i as usize - 1].0.base_q_idx;
                    assert_eq!(u.base_q_idx, shown, "{what} unit {i}");
                }
            }
            decodes_to(&units, &what);
        }
    }

    /// A forced key frame while a frame is held: the held frame comes out first as a shown
    /// inter frame (order hint 1), then the key frame; then a group, and an odd tail out at the
    /// flush. The decode gives the six frames in order.
    #[test]
    fn depth1_forced_key_and_tail() {
        let f = format(64, 64, 8, Layout::Yuv420);
        let limits = Limits::default();
        let hooks = DebugHooks::default();
        let mut e = VideoEncoder::new_hierarchy(&f, &options(0), &DEEP, &limits).unwrap();
        let mut units = Vec::new();
        for (t, force_key, n) in [(0, false, 1), (1, false, 0), (2, true, 2)] {
            let frame = Some((t, t as u64 * 20, force_key));
            let got = push_t(&mut e, frame, &[], &limits, false, &hooks).unwrap();
            assert_eq!(got.len(), n, "frame {t}");
            units.extend(got);
        }
        // The held frame 1 was kept frame 1 (slot 0) with order hint 1, then the key frame.
        assert_eq!((e.since_key, e.kept), (Some(0), 0));
        let p1 = &units[1].0;
        assert_eq!((p1.key, p1.referenced, p1.decoded), (false, true, 1));
        for t in 3..6 {
            units.extend(push_plain(&mut e, Some(t)));
        }
        assert!(e.held.is_some());
        units.extend(push_plain(&mut e, None));
        assert!(e.held.is_none());
        let fields: Vec<_> = units
            .iter()
            .map(|(u, _)| (u.pts, u.key, u.decoded))
            .collect();
        let want = [
            (0, true, 1),
            (20, false, 1),
            (40, true, 1),
            (60, false, 2),
            (80, false, 0),
            (100, false, 1),
        ];
        assert_eq!(fields, want);
        decodes_to(&units, "forced key");
        // The stream goes on after a flush.
        assert_eq!(push_plain(&mut e, Some(6)).len(), 0);
    }

    /// The metadata of each frame comes out in the unit that shows it: in a group's first unit
    /// after the hidden frame's OBU, right before the shown frame's OBU; in the second, the
    /// hidden frame's own, alone with the `show_existing_frame`. A group last before a forced
    /// key frame, and last before a flush, loses and reorders nothing.
    #[test]
    fn depth1_metadata_review_case() {
        let f = format(64, 64, 8, Layout::Yuv420);
        let limits = Limits::default();
        let hooks = DebugHooks::default();
        let m = |t: u8| Metadata {
            metadata_type: 4,
            payload: vec![0xb5, 0, t],
        };
        let obu = |t: u8| [0x2a, 0x05, 0x04, 0xb5, 0x00, t, 0x80];
        let mut e = VideoEncoder::new_hierarchy(&f, &options(0), &DEEP, &limits).unwrap();
        let mut units = Vec::new();
        let calls = [
            (0, false, 1),
            (1, false, 0),
            (2, false, 2),
            (3, true, 1),
            (4, false, 0),
            (5, false, 2),
        ];
        for (t, force_key, n) in calls {
            let md = [m(t as u8)];
            let frame = Some((t, t as u64 * 20, force_key));
            let got = push_t(&mut e, frame, &md, &limits, false, &hooks).unwrap();
            assert_eq!(got.len(), n, "frame {t}");
            units.extend(got);
        }
        let tail = push_t(&mut e, None, &[], &limits, false, &hooks).unwrap();
        assert!(tail.is_empty());
        let (k, a, b) = ([2u8, 1, 5, 6], [2u8, 6, 5, 6], [2u8, 5, 3]);
        let want: [&[u8]; 6] = [&k, &a, &b, &k, &a, &b];
        for (t, ((u, _), w)) in units.iter().zip(want).enumerate() {
            assert_eq!(obu_types(u), w, "unit {t}");
        }
        for t in [1, 4] {
            let obus = &units[t].0.obus;
            assert!(obus.windows(7).any(|w| w == obu(t as u8)), "unit {t}");
        }
        let mut b2 = vec![0x12, 0x00];
        b2.extend(obu(2));
        b2.extend([0x1a, 0x01, 0x88]);
        assert_eq!(units[2].0.obus, b2);
        let frames = decodes_to(&units, "metadata");
        for (t, fr) in frames.iter().enumerate() {
            assert_eq!(fr.metadata, [m(t as u8)], "frame {t}");
        }
    }

    /// An error or a cancel leaves the encoder as it was, at the hold of a frame and in the
    /// call that codes a group: the next call's units are those of a stream where the failed
    /// call was never tried.
    #[test]
    fn depth1_failed_group_leaves_no_trace() {
        let f = format(64, 64, 8, Layout::Yuv420);
        let limits = Limits::default();
        let hooks = DebugHooks {
            inter_skip: true,
            ..DebugHooks::default()
        };
        let new = || VideoEncoder::new_hierarchy_with(&f, &options(0), &DEEP, &limits, &hooks);
        let (mut a, mut b) = (new().unwrap(), new().unwrap());
        let at = |e: &mut VideoEncoder, t: usize, md: &[Metadata], l: &Limits, cancel: bool| {
            push_t(e, Some((t, t as u64 * 20, false)), md, l, cancel, &hooks).map(only)
        };
        for e in [&mut a, &mut b] {
            assert_eq!(at(e, 0, &[], &limits, false).unwrap().len(), 1);
        }
        let bad = [Metadata {
            metadata_type: 0,
            payload: Vec::new(),
        }];
        let empty = [Metadata {
            metadata_type: 6,
            payload: Vec::new(),
        }];
        let before = state(&b);
        let r = at(&mut b, 1, &bad, &limits, false);
        assert!(matches!(r, Err(Error::InvalidInput(_))));
        assert_eq!(state(&b), before);
        let tight = Limits {
            max_metadata: 0,
            ..limits
        };
        let r = at(&mut b, 1, &empty, &tight, false);
        assert_eq!(r, Err(Error::MetadataLimit));
        assert_eq!(state(&b), before);
        for e in [&mut a, &mut b] {
            assert_eq!(at(e, 1, &[], &limits, false), Ok(Vec::new()));
        }
        let before = state(&b);
        assert_eq!(at(&mut b, 2, &[], &limits, true), Err(Error::Cancelled));
        assert_eq!(state(&b), before);
        let r = at(&mut b, 2, &bad, &limits, false);
        assert!(matches!(r, Err(Error::InvalidInput(_))));
        assert_eq!(state(&b), before);
        // Room for the stream's buffers, not for the frames.
        let small = Limits {
            max_alloc: b.stream_bytes + SMALL,
            ..limits
        };
        assert_eq!(at(&mut b, 2, &[], &small, false), Err(Error::AllocLimit));
        assert_eq!(state(&b), before);
        let u = at(&mut a, 2, &[], &limits, false).unwrap();
        assert_eq!(u.len(), 2);
        assert_eq!(at(&mut b, 2, &[], &limits, false), Ok(u));
        let (sa, sb) = (state(&a), state(&b));
        assert_eq!((sa.0, sa.2, sa.3, sa.6), (sb.0, sb.2, sb.3, sb.6));
    }

    /// The hold of a frame charges its metadata with the stream's buffers: an item of 1000
    /// bytes (counted as `max_metadata` counts it) fits a `max_alloc` with room for it and not
    /// one byte less, and `max_metadata` below it refuses it.
    #[test]
    fn depth1_hold_limits() {
        let f = format(64, 64, 8, Layout::Yuv420);
        let limits = Limits::default();
        let hooks = DebugHooks::default();
        let mut e = VideoEncoder::new_hierarchy(&f, &options(0), &DEEP, &limits).unwrap();
        push_plain(&mut e, Some(0));
        let md = [Metadata {
            metadata_type: 6,
            payload: vec![7; 1000],
        }];
        let m = 1000 + size_of::<Metadata>();
        let room = saved_bytes(&e.store) + e.stream_bytes + SMALL + m;
        let at = |max_alloc| Limits {
            max_alloc,
            ..limits
        };
        let before = state(&e);
        let frame = Some((1, 20, false));
        let r = push_t(&mut e, frame, &md, &at(room - 1), false, &hooks);
        assert_eq!(r.map(|v| v.len()), Err(Error::AllocLimit));
        assert_eq!(state(&e), before);
        let small = Limits {
            max_metadata: m - 1,
            ..limits
        };
        let r = push_t(&mut e, frame, &md, &small, false, &hooks);
        assert_eq!(r.map(|v| v.len()), Err(Error::MetadataLimit));
        assert_eq!(state(&e), before);
        let r = push_t(&mut e, frame, &md, &at(room), false, &hooks);
        assert_eq!(r.map(|v| v.len()), Ok(0));
        assert_eq!(e.held.as_ref().map(|h| h.metadata_bytes), Some(m));
    }

    /// The rate cap over a group. Without a binding cap the ring takes the key frame's unit and
    /// both units of the group. With a cap of the key frame's bytes over 40 ticks the group of
    /// frames 1 and 2 breaks it at every quality (its first unit, at `pts` 20, has the key
    /// frame in its window), and so does the flush of frame 1 alone: `RateCap`, the state
    /// unchanged. With a cap 1 byte below the three units over 6000 ticks, the second unit's
    /// window counts the first: the group is coded at a lower quality or refused.
    #[test]
    fn depth1_rate_cap_group() {
        let f = format(64, 64, 8, Layout::Yuv420);
        let limits = Limits::default();
        let hooks = DebugHooks::default();
        let with = |max_bytes, window| {
            let rate_cap = Some(RateCap { max_bytes, window });
            let o = VideoOptions {
                rate_cap,
                ..options(0)
            };
            VideoEncoder::new_hierarchy(&f, &o, &DEEP, &limits).unwrap()
        };
        let mut free = with(u64::MAX, 6000);
        let k = only(push_plain(&mut free, Some(0)));
        assert!(push_plain(&mut free, Some(1)).is_empty());
        let g = only(push_plain(&mut free, Some(2)));
        let len = |u: &Unit| u.obus.len() as u64;
        let (k, a, b) = (len(&k[0]), len(&g[0]), len(&g[1]));
        assert_eq!(free.capped, [(0, k), (20, a), (40, b)]);
        let mut e = with(k, 40);
        push_plain(&mut e, Some(0));
        assert!(push_plain(&mut e, Some(1)).is_empty());
        let before = state(&e);
        let r = push_t(&mut e, Some((2, 40, false)), &[], &limits, false, &hooks);
        assert_eq!(r.map(only), Err(Error::RateCap));
        assert_eq!(state(&e), before);
        let r = push_t(&mut e, None, &[], &limits, false, &hooks);
        assert_eq!(r.map(only), Err(Error::RateCap));
        assert_eq!(state(&e), before);
        let mut e = with(k + a + b - 1, 6000);
        push_plain(&mut e, Some(0));
        push_plain(&mut e, Some(1));
        let r = push_t(&mut e, Some((2, 40, false)), &[], &limits, false, &hooks).map(only);
        let lower = |v: &Vec<Unit>| v[0].base_q_idx > g[0].base_q_idx;
        assert!(
            r.as_ref().map_or_else(|e| *e == Error::RateCap, lower),
            "{r:?}"
        );
    }

    /// The level and the stream's buffers of depth 1: 1080p30 10-bit with a ceiling of 4.1 is
    /// coded at depth 1 at 4.1 (2 decoded frames per unit), its buffers 5 reference frames of
    /// 1920x1152 (33,177,600 bytes), the source frame (6,220,800), the quarter-scale planes
    /// (388,800) and 30 `pts` (240). At 60 frames per second, with a ceiling of 4.0, and at
    /// 2160p (whose level at depth 0 is above the ceiling) the stream is that of `new`; a
    /// `max_depth` of 2 is `InvalidInput`.
    #[test]
    fn depth1_level_and_charge() {
        let limits = Limits::default();
        let f = format(1920, 1080, 10, Layout::Yuv420);
        let o = options(0);
        let h = |max_depth, level_ceiling| Hierarchy {
            max_depth,
            level_ceiling,
        };
        let e = VideoEncoder::new_hierarchy(&f, &o, &h(1, 9), &limits).unwrap();
        assert_eq!((e.depth, e.av1c()[1] & 0x1f), (1, 9));
        assert_eq!(e.stream_bytes, 39_787_440);
        let flat = VideoEncoder::new(&f, &o, &limits).unwrap();
        assert_eq!(flat.av1c()[1] & 0x1f, 8);
        let o60 = VideoOptions {
            timing: VideoTiming {
                timescale: 600,
                min_gap: Some(10),
                max_frames_per_second: 60,
            },
            ..o
        };
        let same = |f: &VideoFormat, o: &VideoOptions, hierarchy: &Hierarchy| {
            let flat = VideoEncoder::new(f, o, &limits).unwrap();
            let e = VideoEncoder::new_hierarchy(f, o, hierarchy, &limits).unwrap();
            assert_eq!(e.depth, 0);
            assert_eq!(e.sequence_header(), flat.sequence_header());
            assert_eq!(e.stream_bytes, flat.stream_bytes);
        };
        same(&f, &o60, &h(1, 9));
        same(&f, &o, &h(1, 8));
        same(&format(3840, 2160, 10, Layout::Yuv420), &o, &h(1, 9));
        same(&f, &o, &Hierarchy::default());
        let r = VideoEncoder::new_hierarchy(&f, &o, &h(2, 9), &limits);
        assert!(matches!(r, Err(Error::InvalidInput(_))));
    }

    /// The stream's buffers count in every frame's ledger at depth 1 as at depth 0
    /// (`ledger_peak`): with `max_alloc` at the peak the same units come out; with less than the
    /// stream's buffers `new_hierarchy` fails with `AllocLimit`. The buffers of 200x120 4:2:0:
    /// 5 frames of 256x128 luma `u16` samples and their chroma (491,520 bytes), the source frame
    /// of 200x120 (72,000), the quarter-scale planes of 50x30 (4,500) and 30 `pts` (240).
    #[test]
    fn ledger_peak_depth1() {
        let f = format(200, 120, 10, Layout::Yuv420);
        let o = options(0);
        let one = Limits {
            max_threads: 1,
            ..Limits::default()
        };
        let hooks = DebugHooks::default();
        let mut e = VideoEncoder::new_hierarchy(&f, &o, &DEEP, &one).unwrap();
        assert_eq!(e.stream_bytes, 491_520 + 72_000 + 4_500 + 240);
        let frames = [Some(0), Some(1), Some(2), Some(3), None];
        let (mut units, mut peak) = (Vec::new(), 0);
        for t in frames {
            let frame = t.map(|t| (t, t as u64 * 20, false));
            units.push(only(
                push_t(&mut e, frame, &[], &one, false, &hooks).unwrap(),
            ));
            peak = peak.max(e.peak);
        }
        assert_eq!(units.iter().map(Vec::len).sum::<usize>(), 4);
        let held = e.stream_bytes + SMALL;
        let peak = usize::try_from(peak).unwrap();
        assert!(peak > held);
        let at = |max_alloc: usize| Limits { max_alloc, ..one };
        let mut e = VideoEncoder::new_hierarchy(&f, &o, &DEEP, &at(peak)).unwrap();
        for (t, u) in frames.into_iter().zip(&units) {
            let frame = t.map(|t| (t, t as u64 * 20, false));
            let r = push_t(&mut e, frame, &[], &at(peak), false, &hooks).map(only);
            assert_eq!(r.as_ref(), Ok(u));
        }
        let r = VideoEncoder::new_hierarchy(&f, &o, &DEEP, &at(held - 1));
        assert_eq!(r.map(|_| ()), Err(Error::AllocLimit));
        assert!(VideoEncoder::new_hierarchy(&f, &o, &DEEP, &at(held)).is_ok());
    }

    /// The ledger peak of a 1080p 10-bit stream at depth 1 (the key frame, then a group) at
    /// `Fast` on 4 threads stays under the encoder's budget of 160 MiB (docs/inter-encoder.md
    /// 4.11); printed with `--nocapture`.
    #[test]
    fn ledger_peak_1080p_depth1() {
        let f = format(1920, 1080, 10, Layout::Yuv420);
        let o = VideoOptions {
            speed: Speed::Fast,
            ..options(0)
        };
        let limits = Limits {
            max_threads: 4,
            ..Limits::default()
        };
        let hooks = DebugHooks::default();
        let mut e = VideoEncoder::new_hierarchy(&f, &o, &DEEP, &limits).unwrap();
        assert_eq!(e.depth, 1);
        let mut peak = 0;
        for t in 0..3 {
            let frame = Some((t, t as u64 * 20, false));
            push_t(&mut e, frame, &[], &limits, false, &hooks).unwrap();
            peak = peak.max(e.peak);
        }
        println!("1920x1080 10-bit depth 1: ledger peak {peak} bytes");
        assert!(peak < 160 << 20, "{peak}");
    }

    /// The default rules and `Prune::TF`.
    fn tf_hooks<'a>() -> DebugHooks<'a> {
        DebugHooks {
            prune: Some(Prune {
                rules: Prune::DEFAULT.rules | Prune::TF,
                ..Prune::DEFAULT
            }),
            ..DebugHooks::default()
        }
    }

    /// The planes of frame `t` of a still smooth picture of `f` under noise of -3 to 3 (8-bit
    /// units) that is new in every frame.
    fn noisy(f: &VideoFormat, t: usize) -> Vec<Vec<u16>> {
        let np = if f.layout == Layout::Mono { 1 } else { 3 };
        let plane = |p: usize| {
            let s = usize::from(p > 0);
            let (w, h) = ((f.width as usize + s) >> s, (f.height as usize + s) >> s);
            let v = (0..w * h).map(|i| {
                let z = (i as u64 + (((t * 3 + p) as u64) << 32) + 1)
                    .wrapping_mul(0x9e37_79b9_7f4a_7c15);
                let z = (z ^ (z >> 31)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                let base = 57 + i % w / 16 % 64 + i / w / 16 % 64;
                ((base + ((z >> 40) % 7) as usize) << (f.bit_depth - 8)) as u16
            });
            v.collect()
        };
        (0..np).map(plane).collect()
    }

    /// [`VideoEncoder::push`] of the planes `pl` as frame `t` of `e` at `pts` `t * 20`.
    fn push_pl(
        e: &mut VideoEncoder,
        pl: &[Vec<u16>],
        t: usize,
        limits: &Limits,
        cancel: bool,
        hooks: &DebugHooks,
    ) -> Result<Vec<(Unit, Arc<RefFrame>)>, Error> {
        let f = e.format;
        let frame = VideoFrame {
            image: image(&f, pl),
            pts: t as u64 * 20,
            force_key: false,
            metadata: &[],
        };
        e.push(Some(&frame), limits, &AtomicBool::new(cancel), hooks)
    }

    /// The units of 5 frames `src` of a depth 1 stream of `f` and of the flush, coded under
    /// `limits` with `hooks`.
    fn deep_run(
        f: &VideoFormat,
        src: fn(&VideoFormat, usize) -> Vec<Vec<u16>>,
        limits: &Limits,
        hooks: &DebugHooks,
    ) -> Vec<(Unit, Arc<RefFrame>)> {
        let e = VideoEncoder::new_hierarchy_with(f, &options(0), &DEEP, limits, hooks);
        let mut e = e.unwrap();
        let mut units = Vec::new();
        for t in 0..5 {
            let got = push_pl(&mut e, &src(f, t), t, limits, false, hooks);
            units.extend(got.unwrap());
        }
        units.extend(push_t(&mut e, None, &[], limits, false, hooks).unwrap());
        units
    }

    /// `Prune::TF` on a clean clip: the noise estimate is below the gate, so the units are those
    /// without it.
    #[test]
    fn tf_clean_same_bytes() {
        let f = format(64, 64, 8, Layout::Yuv420);
        let limits = Limits::default();
        let sigma = AtomicU64::new(u64::MAX);
        let hooks = DebugHooks {
            tf_sigma: Some(&sigma),
            ..tf_hooks()
        };
        let on = only(deep_run(&f, planes, &limits, &hooks));
        assert!(sigma.load(Ordering::Relaxed) < NOISE_MIN_Q8);
        let off = only(deep_run(&f, planes, &limits, &DebugHooks::default()));
        assert_eq!(on, off);
    }

    /// The filtered stream of a noisy clip is the same at every thread count and on the scalar
    /// tier, and is not the stream without the filter.
    #[test]
    fn tf_threads_same_bytes() {
        let f = format(128, 128, 8, Layout::Yuv420);
        let at = |max_threads, scalar_inter| {
            let limits = Limits {
                max_threads,
                ..Limits::default()
            };
            let hooks = DebugHooks {
                scalar_inter,
                ..tf_hooks()
            };
            only(deep_run(&f, noisy, &limits, &hooks))
        };
        let one = at(1, false);
        let off = deep_run(&f, noisy, &Limits::default(), &DebugHooks::default());
        assert_ne!(one, only(off));
        for max_threads in [2, 3, 8] {
            assert_eq!(at(max_threads, false), one, "{max_threads} threads");
        }
        assert_eq!(at(1, true), one, "scalar");
    }

    /// Noisy clips through the decoder with the filter on: every frame is its unit's
    /// reconstruction, and each filtered hidden frame's `base_q_idx` is `FILTERED_Q_OFFSET`
    /// below its group's.
    #[test]
    fn tf_round_trip() {
        let cases = [
            (64, 64, 8, Layout::Yuv420),
            (65, 33, 10, Layout::Mono),
            (64, 64, 10, Layout::Yuv420),
        ];
        for (w, h, bit_depth, layout) in cases {
            let what = format!("{w}x{h} {bit_depth}-bit");
            let f = format(w, h, bit_depth, layout);
            let sigma = AtomicU64::new(0);
            let hooks = DebugHooks {
                tf_sigma: Some(&sigma),
                ..tf_hooks()
            };
            let units = deep_run(&f, noisy, &Limits::default(), &hooks);
            assert!(sigma.load(Ordering::Relaxed) >= NOISE_MIN_Q8, "{what}");
            assert_eq!(units.len(), 5, "{what}");
            for pair in units[1..].chunks(2) {
                let shown = pair[1].0.base_q_idx.saturating_add(FILTERED_Q_OFFSET);
                assert_eq!(shown, pair[0].0.base_q_idx, "{what}");
            }
            decodes_to(&units, &what);
        }
    }

    /// The filtered hidden frame of a noisy clip takes fewer bytes than the unfiltered one at
    /// the same offset (quality 90, so that the noise is coded).
    #[test]
    fn tf_noise_hidden_bytes_fall() {
        let f = format(128, 128, 8, Layout::Yuv420);
        let o = VideoOptions {
            quality: 90,
            ..options(0)
        };
        let limits = Limits::default();
        let hidden_len = |hooks: &DebugHooks| {
            let e = VideoEncoder::new_hierarchy_with(&f, &o, &DEEP, &limits, hooks);
            let mut e = e.unwrap();
            e.filtered_q_offset = 0;
            let mut units = Vec::new();
            for t in 0..3 {
                units = push_pl(&mut e, &noisy(&f, t), t, &limits, false, hooks).unwrap();
            }
            // The first OBU_FRAME of the group's first unit is the hidden frame.
            let mut obus = crate::obu::ObuIter::new(&units[0].0.obus, crate::Format::Section5);
            let hidden = obus.find_map(|o| {
                let o = o.unwrap();
                (o.header.obu_type == OBU_FRAME).then_some(o.payload.len())
            });
            hidden.unwrap()
        };
        let (on, off) = (hidden_len(&tf_hooks()), hidden_len(&DebugHooks::default()));
        assert!(on < off, "{on} {off}");
    }

    /// The filter's limits and cancel: a `max_alloc` at the peak with the filter takes the
    /// group; one with room for the stream's buffers only, or at the peak without the filter,
    /// is `AllocLimit`; a cancel is `Cancelled`; each failure leaves the encoder as it was.
    #[test]
    fn tf_limits_and_cancel() {
        let f = format(128, 128, 8, Layout::Yuv420);
        let one = Limits {
            max_threads: 1,
            ..Limits::default()
        };
        let new = |limits: &Limits| {
            let hooks = tf_hooks();
            VideoEncoder::new_hierarchy_with(&f, &options(0), &DEEP, limits, &hooks).unwrap()
        };
        let run = |hooks: &DebugHooks| {
            let mut e = new(&one);
            let (mut units, mut peak) = (Vec::new(), 0);
            for t in 0..3 {
                let got = push_pl(&mut e, &noisy(&f, t), t, &one, false, hooks).unwrap();
                units = only(got);
                peak = peak.max(e.peak);
            }
            (units, usize::try_from(peak).unwrap())
        };
        let ((_, off), (units, on)) = (run(&DebugHooks::default()), run(&tf_hooks()));
        assert!(on > off, "{on} {off}");
        let hooks = tf_hooks();
        let at = |max_alloc| Limits { max_alloc, ..one };
        let mut e = new(&at(on));
        for t in 0..2 {
            push_pl(&mut e, &noisy(&f, t), t, &at(on), false, &hooks).unwrap();
        }
        let before = state(&e);
        let pl = noisy(&f, 2);
        let r = push_pl(&mut e, &pl, 2, &at(on), true, &hooks).map(only);
        assert_eq!(r, Err(Error::Cancelled));
        assert_eq!(state(&e), before);
        for max_alloc in [e.stream_bytes + SMALL, off] {
            let r = push_pl(&mut e, &pl, 2, &at(max_alloc), false, &hooks).map(only);
            assert_eq!(r, Err(Error::AllocLimit), "{max_alloc}");
            assert_eq!(state(&e), before);
        }
        let r = push_pl(&mut e, &pl, 2, &at(on), false, &hooks).map(only);
        assert_eq!(r, Ok(units));
    }

    /// [`ledger_peak_1080p_depth1`] on a noisy clip with the filter on: under 160 MiB too.
    #[test]
    fn ledger_peak_1080p_depth1_tf() {
        let f = format(1920, 1080, 10, Layout::Yuv420);
        let o = VideoOptions {
            speed: Speed::Fast,
            ..options(0)
        };
        let limits = Limits {
            max_threads: 4,
            ..Limits::default()
        };
        let sigma = AtomicU64::new(0);
        let hooks = DebugHooks {
            tf_sigma: Some(&sigma),
            ..tf_hooks()
        };
        let mut e = VideoEncoder::new_hierarchy(&f, &o, &DEEP, &limits).unwrap();
        let mut peak = 0;
        for t in 0..3 {
            push_pl(&mut e, &noisy(&f, t), t, &limits, false, &hooks).unwrap();
            peak = peak.max(e.peak);
        }
        assert!(sigma.load(Ordering::Relaxed) >= NOISE_MIN_Q8);
        println!("1920x1080 10-bit depth 1 with TF: ledger peak {peak} bytes");
        assert!(peak < 160 << 20, "{peak}");
    }

    /// A still sequence at depth 1: the frame shown after each hidden frame has the skip mode
    /// pair (LAST, ALTREF), a past and a later frame, and these frames code skip mode blocks; the
    /// decode gives every reconstruction (filters and `MFMV` off, as `still_picks_skip_mode`).
    #[test]
    fn depth1_skip_mode_bidir() {
        let f = format(64, 64, 8, Layout::Yuv420);
        let pl = planes(&f, 0);
        let hooks = DebugHooks {
            prune: Some(Prune {
                rules: Prune::DEFAULT.rules & !(Prune::FILTERS | Prune::MFMV),
                ..Prune::DEFAULT
            }),
            ..DebugHooks::default()
        };
        let limits = Limits::default();
        let e = VideoEncoder::new_hierarchy_with(&f, &options(0), &DEEP, &limits, &hooks);
        let mut e = e.unwrap();
        let cancel = AtomicBool::new(false);
        let mut units = Vec::new();
        let mut skip_modes = 0;
        for t in 0..7u64 {
            let frame = VideoFrame {
                image: image(&f, &pl),
                pts: t * 20,
                force_key: false,
                metadata: &[],
            };
            let got = e.push(Some(&frame), &limits, &cancel, &hooks).unwrap();
            if got.len() == 2 {
                assert_eq!(e.skip_pair, [LAST_FRAME, ALTREF_FRAME], "frame {t}");
                skip_modes += e.skip_mode_units;
            }
            units.extend(got);
        }
        // The first group's LAST is the key frame, so only the later groups (LAST and ALTREF both
        // hidden frames) are sure to pick skip mode.
        assert!(skip_modes > 0);
        units.extend(e.push(None, &limits, &cancel, &hooks).unwrap());
        decodes_to(&units, "still");
    }

    /// A moving ramp under fresh grain at depth 1: the frame shown after a hidden frame codes
    /// blocks from the average of its past and its later reference (`BIDIR_COMP_REFERENCE`),
    /// which halves their grain, and the decode gives every reconstruction.
    #[test]
    fn depth1_picks_bidir_compound() {
        let f = format(64, 64, 8, Layout::Yuv420);
        let limits = Limits::default();
        let hooks = DebugHooks::default();
        let e = VideoEncoder::new_hierarchy_with(&f, &options(0), &DEEP, &limits, &hooks);
        let mut e = e.unwrap();
        let cancel = AtomicBool::new(false);
        let mut units = Vec::new();
        let mut bidir = 0;
        for t in 0..9usize {
            let pl = grain(&f, &planes(&f, t), t as u64 + 1);
            let frame = VideoFrame {
                image: image(&f, &pl),
                pts: t as u64 * 20,
                force_key: false,
                metadata: &[],
            };
            let got = e.push(Some(&frame), &limits, &cancel, &hooks).unwrap();
            if got.len() == 2 {
                bidir += e.bidir_units;
            }
            units.extend(got);
        }
        units.extend(push_plain(&mut e, None));
        assert!(bidir > 0);
        decodes_to(&units, "bidir");
    }

    /// `last_quarter` is that of LAST of the next frame: the reduced luma of the latest frame
    /// the slots kept, at depth 0 and at depth 1 (where the frame shown after a hidden frame is
    /// coded last but not kept), and a hold leaves it.
    #[test]
    fn last_quarter_follows_last() {
        let f = format(64, 64, 8, Layout::Yuv420);
        let limits = Limits::default();
        for hierarchy in [Hierarchy::default(), DEEP] {
            let mut e = VideoEncoder::new_hierarchy(&f, &options(0), &hierarchy, &limits).unwrap();
            for t in 0..8 {
                let before = e.last_quarter.clone();
                if push_plain(&mut e, Some(t)).is_empty() {
                    assert_eq!(e.last_quarter, before, "frame {t}");
                    continue;
                }
                let latest = if e.depth == 0 {
                    e.since_key.unwrap()
                } else {
                    e.kept
                };
                let slot = if latest == 0 {
                    0
                } else {
                    ((latest - 1) % 3) as usize
                };
                let p = &e.store[slot].as_ref().unwrap().planes[0];
                let luma = Luma {
                    px: &p.px,
                    stride: p.stride,
                    w: p.width,
                    h: p.height,
                };
                let mut want = vec![0; e.last_quarter.len()];
                reduce4(luma, &mut want);
                assert!(e.last_quarter == want, "{hierarchy:?} frame {t}");
            }
        }
    }

    /// `new_hierarchy` with the default hierarchy gives the units of `new`.
    #[test]
    fn depth0_unchanged() {
        let f = format(64, 64, 8, Layout::Yuv420);
        let limits = Limits::default();
        let mut a = VideoEncoder::new(&f, &options(0), &limits).unwrap();
        let h = Hierarchy::default();
        let mut b = VideoEncoder::new_hierarchy(&f, &options(0), &h, &limits).unwrap();
        assert_eq!(b.stream_bytes, a.stream_bytes);
        for t in 0..6 {
            let u = only(push_plain(&mut a, Some(t)));
            assert_eq!(u.len(), 1);
            assert_eq!(only(push_plain(&mut b, Some(t))), u, "frame {t}");
        }
        assert!(push_plain(&mut b, None).is_empty());
    }
}
