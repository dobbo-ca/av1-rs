//! The video encoder (feature `unstable-video`, docs/inter-encoder.md): frames in presentation
//! order, one temporal unit out per frame at once; key frames where the caller asks and at an
//! interval; the reference slots, both halves, kept from frame to frame and changed only when a
//! frame is done.

use super::Layout;
use super::api::{
    DebugHooks, EncodeOptions, FrameCtx, FrameOut, Image, Prune, Speed, VideoTiming, choose_level,
    encode_frame_in,
};
use super::bitwriter::write_obu;
use super::headers::{ORDER_HINT_BITS, SeqParams, av1c, sequence_header};
use super::motion::{Luma, quarter_size, reduce4};
use crate::cdf::CdfContext;
use crate::consts::{NUM_REF_FRAMES, OBU_SEQUENCE_HEADER, REFS_PER_FRAME};
use crate::error::Error;
use crate::frame::{FrameState, RefFrame};
use crate::header::RefState;
use crate::ledger::Ledger;
use crate::seq::SequenceHeader;
use crate::tables::{BLOCK_HEIGHT, BLOCK_WIDTH};
use crate::{ColorInfo, Limits, Metadata};
use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// Distinct frames the reference slots hold at most (docs/inter-encoder.md 4.1): the three
/// latest and the golden frame.
const HELD_FRAMES: usize = 4;

/// Inter frames from one golden frame to the next.
const GOLDEN_INTERVAL: u64 = 16;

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

/// At most `max_bytes` bytes of the units whose `pts` lie in the `window` ticks up to and
/// including a frame's, `(pts - window, pts]` (from 0 while `pts` is below `window`). A unit
/// counts with all of [`Unit::obus`]: the temporal delimiter, the sequence header, the metadata
/// and the frame.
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
    /// Metadata OBUs written before the frame, as [`crate::encode_with_metadata`] writes them.
    pub metadata: &'a [Metadata],
}

/// The temporal unit of one frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Unit {
    /// The temporal delimiter, on a key frame the sequence header, the metadata OBUs and one
    /// `OBU_FRAME` (spec Section 5 format).
    pub obus: Vec<u8>,
    /// A key frame: a sync sample, which decodes on its own; every other unit depends on the
    /// units before it.
    pub key: bool,
    /// `base_q_idx` of the frame.
    pub base_q_idx: u8,
    /// Presentation time of the shown frame, in `timing.timescale` ticks.
    pub pts: u64,
    /// Some later frame may depend on a frame of this unit (`refresh_frame_flags` not 0).
    pub referenced: bool,
    /// The number of frames decoded from this unit.
    pub decoded: u32,
}

impl Unit {
    /// `obus` without its temporal delimiter: an ISOBMFF sample.
    pub fn sample(&self) -> &[u8] {
        self.obus.get(2..).unwrap_or_default()
    }
}

/// A video stream encoder: one [`VideoEncoder::encode`] call per frame, in presentation order,
/// each returning the temporal units that are ready (today exactly the frame's own: no delay),
/// and [`VideoEncoder::flush`] for the units still held at the end (none today). The frames
/// between key frames are inter frames.
#[derive(Debug)]
pub struct VideoEncoder {
    format: VideoFormat,
    opts: VideoOptions,
    seq: SequenceHeader,
    /// The whole sequence header OBU.
    sequence_header: Vec<u8>,
    av1c: [u8; 4],
    /// Bytes booked for the stream's buffers ([`stream_charge`]), held against `max_alloc` in
    /// every call.
    stream_bytes: usize,
    /// The header half of the reference slots (spec 7.20).
    refs: RefState,
    /// The pixel half; the slots that took the same frame share it.
    store: [Option<Arc<RefFrame>>; NUM_REF_FRAMES],
    /// The luma of the latest frame, `LAST_FRAME` of the next inter frame, reduced to a quarter
    /// each way (`motion::reduce4`) for the motion search's pre-pass; made at every commit.
    last_quarter: Vec<u16>,
    /// The latest frame's partition by 32x32 cell, the largest block side in samples of any
    /// block that overlaps it (`DebugHooks::tdepth_counts`); empty without that hook. For
    /// measuring only: it is not booked on any ledger.
    last_sides: Vec<u8>,
    /// The latest frame was a key frame.
    last_key: bool,
    /// Frames since the last key frame; `None` before the first frame.
    since_key: Option<u64>,
    /// The `pts` of the frames in the last `timescale` ticks, oldest first; the last frame's is
    /// the newest.
    recent: VecDeque<u64>,
    /// With a rate cap, `(pts, bytes)` of the units in the last `window` ticks, oldest first.
    capped: VecDeque<(u64, u64)>,
    /// The ledger peak of the last frame.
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
        Self::new_with(format, opts, limits, &DebugHooks::default())
    }

    /// [`VideoEncoder::new`] with test `hooks`, of which only `prune` is read: its `MFMV` bit
    /// (docs/inter-encoder.md step 10 (b); `Prune::DEFAULT`'s without a `prune`) decides
    /// `enable_ref_frame_mvs` for the whole stream, which [`VideoEncoder::encode_with`] holds
    /// every frame's hooks to.
    ///
    /// # Errors
    /// As [`VideoEncoder::new`].
    pub(crate) fn new_with(
        format: &VideoFormat,
        opts: &VideoOptions,
        limits: &Limits,
        hooks: &DebugHooks,
    ) -> Result<VideoEncoder, Error> {
        let timing = &opts.timing;
        let level = choose_level(format.width, format.height, timing, None, limits)?;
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
            level: Some(level),
            order_hints: true,
            ref_frame_mvs: mfmv(hooks),
        };
        let payload = sequence_header(&sp)?;
        let seq = SequenceHeader::parse(&payload, 0)?;
        let mut seq_obu = Vec::new();
        write_obu(&mut seq_obu, OBU_SEQUENCE_HEADER, &payload)?;
        let stream_bytes = stream_charge(format, opts).ok_or(Error::AllocLimit)?;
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
            sequence_header: seq_obu,
            av1c: av1c(&sp)?,
            stream_bytes,
            refs: RefState::default(),
            store: Default::default(),
            last_quarter,
            last_sides: Vec::new(),
            last_key: false,
            since_key: None,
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
            split_units: 0,
            #[cfg(test)]
            typed_units: 0,
            #[cfg(test)]
            decisions: (0, 0, 0),
        })
    }

    /// Codes `frame`, the next frame of the stream, and returns the temporal units now ready:
    /// with no look-ahead, exactly the frame's own.
    ///
    /// A frame is a shown key frame when it is the first, when `force_key` is set, or when
    /// `key_interval` frames have passed since the last key frame; every other frame is an
    /// inter frame. The stream's buffers and the frame's working memory are charged to
    /// `limits.max_alloc` together; `max_threads` may change from call to call (the bytes do
    /// not depend on it) and `max_metadata` caps `frame.metadata`. Cancel is checked as in
    /// [`crate::encode`].
    ///
    /// With `rate_cap`, a frame whose unit would put the window over `max_bytes` is coded again
    /// at `quality` minus 15, then minus 30 (at least 0).
    ///
    /// Any error, cancel included, leaves the encoder as it was before the call: the frame may
    /// be tried again or dropped.
    ///
    /// # Errors
    /// `InvalidInput` for an image not of the stream's format or one [`crate::encode`] refuses,
    /// a `pts` not above the previous frame's, a gap below `timing.min_gap`, or more than
    /// `timing.max_frames_per_second` frames in the window `(pts - timescale, pts]`; the
    /// metadata errors of [`crate::encode_with_metadata`]; the limit errors of
    /// [`crate::encode`]; `AllocLimit`, `OutOfMemory`; `Cancelled`; `RateCap` when the frame
    /// breaks the rate cap at each quality tried (the same frame fails the same way again, so
    /// the caller drops it or starts a new stream at a lower `quality`).
    pub fn encode(
        &mut self,
        frame: &VideoFrame<'_>,
        limits: &Limits,
        cancel: &AtomicBool,
    ) -> Result<Vec<Unit>, Error> {
        let hooks = DebugHooks::default();
        self.encode_with(frame, limits, cancel, &hooks)
            .map(|(u, _)| vec![u])
    }

    /// Ends the stream and returns the units still held: none, as no frame is held.
    ///
    /// # Errors
    /// None today; the signature is that of [`VideoEncoder::encode`].
    pub fn flush(&mut self, _limits: &Limits, _cancel: &AtomicBool) -> Result<Vec<Unit>, Error> {
        Ok(Vec::new())
    }

    /// [`VideoEncoder::encode`] with test `hooks`; also returns the frame the slots keep (the
    /// reconstruction).
    ///
    /// # Errors
    /// As [`VideoEncoder::encode`]; `InvalidInput` when the `Prune::MFMV` bit of `hooks` is not
    /// the stream's (see `VideoEncoder::new_with` / `video_encoder_debug`).
    pub(crate) fn encode_with(
        &mut self,
        frame: &VideoFrame<'_>,
        limits: &Limits,
        cancel: &AtomicBool,
        hooks: &DebugHooks,
    ) -> Result<(Unit, Arc<RefFrame>), Error> {
        // The stream's `enable_ref_frame_mvs` was decided at `new_with`; a spec that says
        // otherwise would measure nothing.
        if mfmv(hooks) != self.seq.enable_ref_frame_mvs {
            return Err(Error::InvalidInput("Prune::MFMV not the stream's"));
        }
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
        let (order_hint, inter) = if key {
            (0, None)
        } else {
            ((n % (1 << ORDER_HINT_BITS)) as u8, Some(slot_plan(n)))
        };
        let opts = EncodeOptions {
            quality: self.opts.quality,
            speed: self.opts.speed,
            still_picture: false,
            video: Some(timing),
        };
        // The stream's buffers, and the saved CDFs and MV fields the slots hold (`Prune::CDFS`
        // and `Prune::MFMV`; none without them), which stay booked on the ledgers of their
        // frames as the planes do.
        let preload = saved_bytes(&self.store)
            .checked_add(self.stream_bytes)
            .ok_or(Error::AllocLimit)?;
        let ctx = FrameCtx {
            order_hints: true,
            order_hint,
            inter,
            refs: &self.refs,
            store: &self.store,
            preload,
            last_quarter: &self.last_quarter,
            ref_frame_mvs: self.seq.enable_ref_frame_mvs,
            last_sides: &self.last_sides,
            after_key: self.last_key,
        };
        // The rate cap (docs/inter-encoder.md 4.10): the units in (pts - window, pts], this one
        // included, hold at most `max_bytes`. A frame over it is coded again at `quality` minus
        // 15, then minus 30, each attempt dropped before the next.
        let cap = self.opts.rate_cap;
        let cap_start = cap.and_then(|c| frame.pts.checked_sub(c.window));
        let in_cap = |e: &&(u64, u64)| cap_start.is_none_or(|s| e.0 > s);
        let held = self.capped.iter().filter(in_cap);
        let held = held.map(|e| e.1).fold(0, u64::saturating_add);
        let q = opts.quality;
        let (mut coded, mut tried) = (None, None);
        for quality in [q, q.saturating_sub(15), q.saturating_sub(30)] {
            if tried.replace(quality) == Some(quality) {
                continue;
            }
            let opts = EncodeOptions { quality, ..opts };
            let (encoded, out) =
                encode_frame_in(img, &opts, frame.metadata, limits, cancel, hooks, &ctx)?;
            let bytes = encoded.obus.len() as u64;
            let fits = |c: RateCap| held.saturating_add(bytes) <= c.max_bytes;
            if cap.is_none_or(fits) {
                coded = Some((encoded, out, bytes));
                break;
            }
        }
        let (encoded, out, bytes) = coded.ok_or(Error::RateCap)?;

        // Commit: nothing above changed the encoder.
        #[cfg(test)]
        let rd_cost = out.rd_cost;
        let FrameOut { mut fs, fh, fp, .. } = out;
        if fh.use_ref_frame_mvs
            && let Some(a) = hooks.mfmv_counts.and_then(|c| c.first())
        {
            a.fetch_add(1, Ordering::Relaxed);
        }
        // The slots keep the reconstruction at the decoder's `LrFrame` size, with the padding
        // of `CurrFrame` left in the row stride.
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
        self.last_sides = sides;
        self.last_key = key;
        // The next inter frame's LAST is this frame (docs/inter-encoder.md 4.1).
        if let Some(p) = planes.first() {
            let luma = Luma {
                px: &p.px,
                stride: p.stride,
                w: p.width,
                h: p.height,
            };
            reduce4(luma, &mut self.last_quarter);
        }
        #[cfg(test)]
        {
            use std::hash::{Hash, Hasher};
            self.peak = fs.ledger.peak();
            self.ref_units = [0; NUM_REF_FRAMES];
            for (&r, &inter) in fs.ref_frames0.iter().zip(&fs.is_inters) {
                let r = usize::try_from(r).ok().filter(|_| inter);
                if let Some(count) = r.and_then(|r| self.ref_units.get_mut(r)) {
                    *count += 1;
                }
            }
            // `RefFrame[ 1 ]` above 0 (`INTRA_FRAME`): a second reference.
            let units = fs.ref_frames1.iter().zip(&fs.is_inters);
            self.comp_units = units.filter(|&(&r, &inter)| inter && r > 0).count();
            self.skip_mode_units = fs.skip_modes.iter().filter(|&&s| s).count();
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
            self.split_units = units.clone().filter(|&i| split(i)).count();
            self.typed_units = units.filter(|&i| typed(i)).count();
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
            self.decisions = (rd_cost, fp.cdef_bits, h.finish());
        }
        // What a later frame inherits: the frame-end CDFs (`Prune::CDFS`), the MV field (`MFMV`).
        let saved = std::mem::take(&mut fs.saved);
        // The frame's ledger lives on in the planes (and the saved CDFs and MV field); what it
        // pooled goes now.
        let ledger = Arc::clone(&fs.ledger);
        drop(fs);
        ledger.evict();
        let frame_ref = Arc::new(RefFrame { planes, saved });
        for (i, slot) in self.store.iter_mut().enumerate() {
            if (fh.refresh_frame_flags >> i) & 1 != 0 {
                *slot = Some(Arc::clone(&frame_ref));
            }
        }
        self.refs.update(&fh, &self.seq);
        self.since_key = Some(if key { 0 } else { n });
        if let Some(s) = start {
            while self.recent.front().is_some_and(|&p| p <= s) {
                self.recent.pop_front();
            }
        }
        self.recent.push_back(frame.pts);
        // Within the capacity booked at `new` (`cap_entries`); none without a cap.
        if cap.is_some() {
            if let Some(s) = cap_start {
                while self.capped.front().is_some_and(|&(p, _)| p <= s) {
                    self.capped.pop_front();
                }
            }
            self.capped.push_back((frame.pts, bytes));
        }
        let unit = Unit {
            obus: encoded.obus,
            key,
            base_q_idx: fp.base_q_idx,
            pts: frame.pts,
            referenced: fh.refresh_frame_flags != 0,
            decoded: 1,
        };
        Ok((unit, frame_ref))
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

/// Bytes of a stream's buffers (docs/inter-encoder.md 4.11): [`HELD_FRAMES`] reference frames
/// at the size of `CurrFrame` (rounded up to 128), the quarter-scale planes of the latest
/// frame, the `pts` of 1 s of frames and, with a rate cap, the `(pts, bytes)` of the frames of
/// its window; `None` on overflow.
fn stream_charge(format: &VideoFormat, opts: &VideoOptions) -> Option<usize> {
    let (w, h, layout) = (format.width as usize, format.height as usize, format.layout);
    let refs = planes_bytes(w, h, layout, 128)?.checked_mul(HELD_FRAMES)?;
    let quarter = planes_bytes(w.div_ceil(4), h.div_ceil(4), layout, 1)?;
    let fps = opts.timing.max_frames_per_second as usize;
    let cap = cap_entries(opts)?.checked_mul(16)?;
    let rings = fps.checked_mul(8)?.checked_add(cap)?;
    refs.checked_add(quarter)?.checked_add(rings)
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
    use crate::consts::{GOLDEN_FRAME, LAST_FRAME};
    use crate::ledger::SMALL;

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
        let planes = &e.store[slot].as_ref().unwrap().planes;
        let crop = |p: &crate::frame::Plane| {
            let mut v = Vec::new();
            for y in 0..p.height {
                v.extend_from_slice(&p.px[y * p.stride..y * p.stride + p.width]);
            }
            v
        };
        planes.iter().map(crop).collect()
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
}
