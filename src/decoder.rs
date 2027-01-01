//! The decoder state machine: OBU dispatch, the sequence and frame header handling, tile group
//! collection, the reference slots (spec 7.20, 7.21), frame output (7.18) and the limit checks.
//!
//! The pixel work of a frame is [`Decoder::decode_frame_tiles`]: the tiles, then the in-loop
//! filters. [`probe`](crate::probe) runs the same path without it.
#![allow(dead_code)]

use crate::bits::BitReader;
use crate::cdef::{cdef_alloc, cdef_on, cdef_planes, cdef_rows};
use crate::cdf::CdfContext;
use crate::consts::*;
use crate::error::Error;
use crate::facts::{FrameFacts, SequenceFacts, UnitFacts};
use crate::frame::{FrameState, Plane as WorkPlane, RefFrame, Saved, SegmentMap, View};
use crate::grain::{GrainInput, apply_film_grain};
use crate::header::{FrameHeader, RefInfo, RefState, TileRange, parse_tile_group};
use crate::ledger::Ledger;
use crate::lf::{lf_on, lf_plane_on, loop_filter_frame, loop_filter_rows};
use crate::limits::Limits;
use crate::lr::{LrScratch, lr_frame, lr_plane, lr_stripe};
use crate::obu::{Obu, ObuIter, parse_metadata};
use crate::parallel::{Team, run_parallel, with_team};
use crate::seq::SequenceHeader;
use crate::superres::{upscale, upscale_rows};
use crate::tile::TileDecoder;
use crate::{ColorInfo, Format, Frame, FrameInfo, Metadata, Options, Plane, PlaneData};
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, RwLock, RwLockReadGuard, RwLockWriteGuard};

/// A frame whose header was read and whose tile groups are still coming.
#[derive(Debug)]
struct Pending {
    header: FrameHeader,
    /// The tiles received so far, in order.
    tiles: Vec<TileRange>,
    /// `TileNum` the next tile group must start at.
    next_tile: usize,
}

/// A frame of a batch ([`Decoder::decode_temporal_units`]) whose header is parsed and whose
/// reference update (the header half) is done; its pixels are decoded at the next flush.
#[derive(Debug)]
struct QueuedFrame {
    header: FrameHeader,
    seq: SequenceHeader,
    /// Index of its temporal unit in the batch; `tiles` point into that unit.
    unit: usize,
    tiles: Vec<TileRange>,
    /// The reference state after this frame's header was parsed and before its update: what a
    /// failed decode leaves behind.
    refs: RefState,
    /// The references of an inter frame (`None` for an intra frame).
    snapshot: Option<Box<RefSnapshot>>,
    /// The metadata an output frame takes (empty for a hidden frame).
    metadata: Vec<Metadata>,
    metadata_bytes: usize,
}

/// The seven references of an inter frame, both halves, indexed like `ref_frame_idx`, as they
/// were before the frame's own reference update: a frame may refresh a slot it predicts from, so
/// its decode reads this and never the slots. It keeps the references alive until the frame is
/// done.
#[derive(Debug)]
pub(crate) struct RefSnapshot {
    info: [RefInfo; REFS_PER_FRAME],
    frames: [Arc<RefFrame>; REFS_PER_FRAME],
}

impl RefSnapshot {
    /// The snapshot for the frame of header `h`, or `None` for an intra frame. Taken before
    /// `refs` and `store` change for the frame.
    ///
    /// # Errors
    /// `Invalid` for a reference to a slot without a frame.
    pub(crate) fn take(
        h: &FrameHeader,
        refs: &RefState,
        store: &[Option<Arc<RefFrame>>; NUM_REF_FRAMES],
    ) -> Result<Option<Box<RefSnapshot>>, Error> {
        if h.frame_is_intra {
            return Ok(None);
        }
        let frames = h.ref_frame_idx.iter().filter_map(|&i| store[i].clone());
        let Ok(frames) = <[_; REFS_PER_FRAME]>::try_from(frames.collect::<Vec<_>>()) else {
            return Err(Error::Invalid("reference to a slot without a frame"));
        };
        Ok(Some(Box::new(RefSnapshot {
            info: h.ref_frame_idx.map(|i| refs.slots[i].clone()),
            frames,
        })))
    }

    /// The reference `primary_ref_frame` names, or `None` for `PRIMARY_REF_NONE`.
    fn primary(&self, h: &FrameHeader) -> Option<(&RefInfo, &Arc<RefFrame>)> {
        let i = h.primary_ref_frame;
        Some((self.info.get(i)?, self.frames.get(i)?))
    }
}

/// The CDFs the frame of header `h` starts with (spec 5.9.2): those `prev`, the slot
/// `primary_ref_frame` names, saved (`load_cdfs( )`), or the defaults for `base_q_idx`. The
/// encoder sets up its frame CDFs with it too.
pub(crate) fn init_frame_cdfs(
    cdf: &mut CdfContext,
    h: &FrameHeader,
    prev: Option<&Saved>,
) -> Result<(), Error> {
    let Some(prev) = prev else {
        cdf.init_non_coeff_cdfs();
        cdf.init_coeff_cdfs(h.base_q_idx);
        return Ok(());
    };
    let Some(saved) = &prev.cdfs else {
        return Err(Error::Invalid("reference without saved CDFs"));
    };
    cdf.load_cdfs(&saved.v);
    Ok(())
}

/// `load_previous_segment_ids( )` (spec 6.8.2): the map saved with `prev`, the slot
/// `primary_ref_frame` names, when segmentation is on and the sizes agree; else `None`, all 0.
fn load_previous_segment_ids(
    h: &FrameHeader,
    prev: Option<(&RefInfo, &Arc<RefFrame>)>,
) -> Option<Arc<SegmentMap>> {
    let (info, frame) = prev?;
    let same_size = info.ref_mi_rows == h.mi_rows && info.ref_mi_cols == h.mi_cols;
    if !h.segmentation_enabled || !same_size {
        return None;
    }
    frame.saved.segment_ids.clone()
}

/// The frame end update CDF process (spec 7.7) and the copy of 8.2.4 it uses: when tile
/// `tile_num`, whose exit CDFs are `exit`, is the `context_update_tile_id` tile of a frame with
/// the frame end update, `saved` takes them. The encoder saves its tiles' CDFs with it too.
pub(crate) fn save_end_cdfs(
    saved: &mut Saved,
    exit: Option<&CdfContext>,
    h: &FrameHeader,
    tile_num: usize,
) {
    if !h.disable_frame_end_update_cdf
        && tile_num == h.tile_info.context_update_tile_id
        && let (Some(end), Some(s)) = (&mut saved.cdfs, exit)
    {
        end.v.as_mut().clone_from(s);
    }
}

/// True when the frames of `seq` keep what a later inter frame inherits ([`Saved`]). A still
/// picture has one frame, and an inter frame of profile 1 or 2 is refused, so in those sequences
/// no frame loads it: their frames make, charge and copy none of it.
fn saves(seq: &SequenceHeader) -> bool {
    !seq.still_picture && seq.seq_profile == 0
}

/// What the slot entry `spare` ([`Decoder::empty_slots`]) kept beside its planes, for the next
/// frame to fill again.
fn take_saved(spare: &mut Option<Arc<RefFrame>>) -> Saved {
    match spare.as_mut().and_then(Arc::get_mut) {
        Some(f) => std::mem::take(&mut f.saved),
        None => Saved::default(),
    }
}

/// What one [`Decoder::decode_temporal_units`] call has collected so far.
#[derive(Default)]
struct Batch {
    /// The output frames of the finished units, in order.
    out: Vec<Frame>,
    /// Ledger bytes held by `out` until the call returns.
    held: usize,
    /// The unit whose frames are in `Decoder::ready`.
    commit_unit: usize,
    /// The unit of the frame that failed to decode.
    stop_unit: Option<usize>,
}

/// Frames in flight and threads each for a flush of `queued` frames, with `left` bytes of
/// `max_alloc` free and `est` bytes at most per frame: `w * t <= max_threads`, and `w` is 1 when
/// the budget fits one frame only.
fn plan(max_threads: usize, queued: usize, left: usize, est: usize) -> (usize, usize) {
    let max_threads = max_threads.max(1);
    let w = max_threads.min(queued).min(left / est.max(1)).max(1);
    (w, (max_threads / w).max(1))
}

/// An upper estimate of the working memory of one frame decode: three sets of 16-bit planes
/// (`CurrFrame`, `CdefFrame`, `LrFrame`) of three times the luma area, with a margin, and what
/// the frame saves for later inter frames ([`saves`]): its frame-end CDFs and, with a new
/// segment map, the map (a byte per mode info unit). An inter frame decodes alone, so its
/// motion field is left out.
fn frame_estimate(h: &FrameHeader, seq: &SequenceHeader) -> usize {
    let w = (h.frame_width.max(h.upscaled_width) as usize + 127) & !127;
    let rows = (h.frame_height as usize + 127) & !127;
    let planes = w.saturating_mul(rows).saturating_mul(18);
    if !saves(seq) {
        return planes;
    }
    let map = if h.segmentation_enabled && h.segmentation_update_map {
        (h.mi_rows as usize).saturating_mul(h.mi_cols as usize)
    } else {
        0
    };
    planes
        .saturating_add(size_of::<CdfContext>())
        .saturating_add(map)
}

/// Most plane lists of recycled frames a decoder keeps.
const SPARE_LISTS: usize = 16;

/// The error of a frame refused by [`Options::tile_exit_check`].
const TILE_EXIT: Error = Error::Invalid("tile exit: trailing or padding bits (spec 8.2.4)");

/// Heap an output frame holds besides its samples, booked with them: two `Frame` slots (a
/// growing `Vec<Frame>` doubles), its list of `planes` entries, and an allocator chunk (32 bytes)
/// for the list and for each sample buffer, so a stream of tiny frames cannot outgrow
/// `max_alloc`.
fn frame_overhead(planes: usize) -> usize {
    const CHUNK: usize = 32;
    2 * size_of::<Frame>() + planes.saturating_mul(size_of::<Plane>() + CHUNK) + CHUNK
}

/// What an output frame needs to know about itself, from its frame header or, for a
/// `show_existing_frame`, from its reference slot.
struct Shown {
    frame_type: u8,
    /// `UpscaledWidth`.
    width: u32,
    /// `FrameWidth`.
    frame_width: u32,
    height: u32,
    render_width: u32,
    render_height: u32,
    bit_depth: u8,
    subsampling_x: u8,
    subsampling_y: u8,
}

impl Shown {
    fn of_header(h: &FrameHeader, seq: &SequenceHeader) -> Shown {
        Shown {
            frame_type: h.frame_type,
            width: h.upscaled_width,
            frame_width: h.frame_width,
            height: h.frame_height,
            render_width: h.render_width,
            render_height: h.render_height,
            bit_depth: seq.bit_depth,
            subsampling_x: seq.subsampling_x,
            subsampling_y: seq.subsampling_y,
        }
    }

    fn of_slot(slot: &RefInfo) -> Shown {
        Shown {
            frame_type: slot.ref_frame_type,
            width: slot.ref_upscaled_width,
            frame_width: slot.ref_frame_width,
            height: slot.ref_frame_height,
            render_width: slot.ref_render_width,
            render_height: slot.ref_render_height,
            bit_depth: slot.ref_bit_depth,
            subsampling_x: slot.ref_subsampling_x,
            subsampling_y: slot.ref_subsampling_y,
        }
    }
}

/// True when two sequence headers describe the same coded video sequence: equal in everything
/// except `operating_parameters_info()`, which the spec lets change inside a sequence.
fn same_sequence(a: &SequenceHeader, b: &SequenceHeader) -> bool {
    let (mut a, mut b) = (a.clone(), b.clone());
    for s in [&mut a, &mut b] {
        s.decoder_buffer_delay = [0; crate::seq::MAX_OPERATING_POINTS];
        s.encoder_buffer_delay = [0; crate::seq::MAX_OPERATING_POINTS];
        s.low_delay_mode_flag = [false; crate::seq::MAX_OPERATING_POINTS];
    }
    a == b
}

/// A streaming AV1 decoder. Feed it one temporal unit at a time; frames decoded before an
/// error are still available through [`Decoder::take_frames`].
///
/// A [`Decoder`] keeps the reference slots between calls, so the temporal units of one stream go
/// through one decoder in order. After an error the reference state is unspecified: stop reading
/// the stream.
#[derive(Debug)]
pub struct Decoder {
    options: Options,
    limits: Limits,
    ledger: Arc<Ledger>,
    /// Parse headers only (the `probe` mode): no pixels, no output frames.
    probe_only: bool,
    seq: Option<SequenceHeader>,
    refs: RefState,
    /// The pixel half of each reference slot (`RefState` is the header half). Slots that took the
    /// same frame share one allocation.
    store: [Option<Arc<RefFrame>>; NUM_REF_FRAMES],
    pending: Option<Pending>,
    /// The frame being decoded between `decode_frame_tiles` and the reference update.
    state: Option<FrameState>,
    metadata: Vec<Metadata>,
    metadata_bytes: usize,
    /// Charge the kept metadata to `ledger` (set with a shared ledger, so `max_metadata` is not
    /// counted per frame and per decoder on top of it). Also set for the decoder of a
    /// [`HeaderReader`](crate::HeaderReader).
    charge_metadata: bool,
    /// Output frames of the current temporal unit, before the layer selection.
    ready: Vec<Frame>,
    /// Ledger bytes held by the planes built for `ready` (and by a frame that failed half-built),
    /// given back when the unit's frames are handed out.
    ready_bytes: usize,
    /// The frame facts collected in probe mode.
    facts: Vec<FrameFacts>,
    /// Ledger bytes held by `facts`.
    facts_bytes: usize,
    /// The frame state of the last frame (mode-info arrays, tile buffers, frame CDFs; its planes
    /// are in the ledger's pool), reused by the next frame of the same shape.
    spare: Option<FrameState>,
    /// The empty tile list of the next frame (kept for its capacity).
    tile_buf: Vec<TileRange>,
    /// Empty plane lists of the frames handed back with [`Decoder::recycle`].
    spare_planes: Vec<Vec<Plane>>,
    /// False only for the `fuzzing` oracle: no frame state is reused.
    pub(crate) reuse: bool,
    /// Tiles of the frames decoded so far, and those whose exit check failed
    /// ([`FrameState::tile_exits`]).
    tile_exits: (u64, u64),
    /// True while [`Decoder::decode_temporal_units`] runs frames in parallel: a finished frame
    /// is queued in `jobs` instead of decoded.
    batching: bool,
    /// The frames queued since the last flush, in stream order.
    jobs: Vec<QueuedFrame>,
    /// The batch unit being parsed.
    parse_unit: usize,
    /// The frames of the finished units of a batch that failed, for [`Decoder::take_frames`].
    batch_done: Vec<Frame>,
    /// The most frames a flush had decoding at once.
    #[cfg(test)]
    jobs_peak: usize,
    /// The frame types of each flush, in order.
    #[cfg(test)]
    flushes: Vec<Vec<u8>>,
}

impl Decoder {
    /// A decoder with its own working memory budget (`limits.max_alloc`).
    pub fn new(options: Options, limits: Limits) -> Decoder {
        Self::build(options, limits, false)
    }

    /// A decoder that charges `ledger`, shared with the other decoders of one call (the tiles of
    /// an AVIF grid that decode at once); the caller has reset it to its `max_alloc`.
    pub(crate) fn with_ledger(options: Options, limits: Limits, ledger: Arc<Ledger>) -> Decoder {
        let mut d = Self::build(options, limits, false);
        d.ledger = ledger;
        d.charge_metadata = true;
        d
    }

    /// A decoder that only parses headers.
    pub(crate) fn probing(limits: Limits) -> Decoder {
        Self::build(Options::default(), limits, true)
    }

    /// The decoder of a [`HeaderReader`](crate::HeaderReader): a probe-mode decoder that charges
    /// what it collects to its ledger.
    pub(crate) fn header_reader(limits: Limits) -> Decoder {
        let mut d = Self::probing(limits);
        d.charge_metadata = true;
        d
    }

    /// Books `bytes` of the caller's own buffers on the ledger for the life of the decoder.
    pub(crate) fn book(&self, bytes: usize) -> Result<(), Error> {
        self.ledger.reserve(bytes)
    }

    fn build(options: Options, limits: Limits, probe_only: bool) -> Decoder {
        let ledger = Arc::new(Ledger::default());
        // A `max_alloc` below the small-allocation allowance only means that every later charge
        // fails with `AllocLimit`.
        let _ = ledger.reset(limits.max_alloc, 0);
        Decoder {
            options,
            limits,
            ledger,
            probe_only,
            seq: None,
            refs: RefState::default(),
            store: Default::default(),
            pending: None,
            state: None,
            metadata: Vec::new(),
            metadata_bytes: 0,
            charge_metadata: false,
            ready: Vec::new(),
            ready_bytes: 0,
            facts: Vec::new(),
            facts_bytes: 0,
            spare: None,
            tile_buf: Vec::new(),
            spare_planes: Vec::new(),
            reuse: true,
            tile_exits: (0, 0),
            batching: false,
            jobs: Vec::new(),
            parse_unit: 0,
            batch_done: Vec::new(),
            #[cfg(test)]
            jobs_peak: 0,
            #[cfg(test)]
            flushes: Vec::new(),
        }
    }

    /// Decodes one temporal unit and returns the frames it outputs. For
    /// [`Format::Section5`] `data` is the OBUs between temporal delimiters (a delimiter at the
    /// start is fine); for [`Format::AnnexB`] it is one `temporal_unit( sz )` payload without its
    /// leading size. [`split_temporal_units`](crate::split_temporal_units) cuts a stream the same
    /// way.
    ///
    /// Without layers (`OperatingPointIdc` 0) every shown frame is returned. With layers only
    /// the frame of the highest spatial layer is, unless `Options::all_layers` is set.
    ///
    /// # Errors
    /// `Truncated` or `Invalid` for a broken stream, `Unsupported` for a feature this decoder
    /// does not handle (large scale tile lists), `InterFrame` at the first inter frame of a
    /// profile 1 or 2 sequence, `WidthLimit`, `HeightLimit`, `PixelLimit`, `AllocLimit`,
    /// `OutOfMemory` and `MetadataLimit` from the limits, and `Cancelled` when `cancel` is set
    /// (checked before every OBU and by the tile decode). Frames of this temporal unit that were
    /// finished before the error are returned by [`Decoder::take_frames`].
    /// An inter frame whose header is broken, or whose references were not decoded before it, is
    /// `Truncated` or `Invalid` instead of `InterFrame`.
    pub fn decode_temporal_unit(
        &mut self,
        data: &[u8],
        format: Format,
        cancel: &AtomicBool,
    ) -> Result<Vec<Frame>, Error> {
        self.decode_obus(data, format, cancel)?;
        Ok(self.select_output())
    }

    /// [`Decoder::decode_temporal_unit`] up to the layer selection: the output frames are left in
    /// `ready`, still booked.
    fn decode_obus(
        &mut self,
        data: &[u8],
        format: Format,
        cancel: &AtomicBool,
    ) -> Result<(), Error> {
        // Tile ranges are offsets into one call's `data`: a frame cannot continue in the next call.
        self.pending = None;
        self.ready.clear();
        self.release_ready();
        self.clear_metadata();
        self.batch_done.clear();
        for (i, obu) in ObuIter::new(data, format).enumerate() {
            if cancel.load(Ordering::Relaxed) {
                self.refuse_pending();
                return Err(Error::Cancelled);
            }
            let r = obu.and_then(|o| {
                // Spec 7.5: a temporal unit starts with its temporal delimiter. A header reader
                // refuses one anywhere else in the unit.
                if i > 0 && o.header.obu_type == OBU_TEMPORAL_DELIMITER && self.header_reading() {
                    return Err(Error::Invalid("temporal delimiter inside a temporal unit"));
                }
                self.handle_obu(data, o, cancel)
            });
            if let Err(e) = r {
                // After an error the decoder keeps no frame state, only pooled buffers.
                self.spare = None;
                self.refuse_pending();
                return Err(e);
            }
        }
        Ok(())
    }

    /// [`Decoder::decode_temporal_unit`] for a caller that books the output itself (an AVIF
    /// item): the ledger bytes the output frames hold (their planes, plane lists and, on a shared
    /// ledger, their metadata) are not given back but returned with them, so the frames are never
    /// live without a booking. After an error nothing of the unit stays booked.
    pub(crate) fn decode_unit_booked(
        &mut self,
        data: &[u8],
        format: Format,
        cancel: &AtomicBool,
    ) -> Result<(Vec<Frame>, usize), Error> {
        if let Err(e) = self.decode_obus(data, format, cancel) {
            self.ready.clear();
            self.release_ready();
            self.clear_metadata();
            return Err(e);
        }
        let booked = std::mem::take(&mut self.ready_bytes);
        let frames = self.select_output();
        // Metadata after the last shown frame belongs to no frame: the next unit would drop it,
        // and an item's decoder sees no next unit, so it is given back now.
        self.clear_metadata();
        Ok((frames, booked))
    }

    /// Decodes `units`, consecutive temporal units of one stream, and returns their output
    /// frames in order: the frames of one [`Decoder::decode_temporal_unit`] call per unit.
    /// With `Limits::max_threads` 1 that is a loop of those calls, apart from the frames it keeps
    /// booked until it returns (see Errors).
    ///
    /// With more threads the headers are parsed and the reference slots updated in stream order
    /// on the calling thread, while the pixels of up to `W` frames decode at once, each with
    /// `max_threads / W` threads (`W * threads <= max_threads`, and `W` is lowered while the
    /// frames in flight would not fit in `max_alloc`). An intra frame never reads another
    /// frame's pixels, and an inter frame waits for the frames before it and decodes alone, so
    /// the output is the same for every thread count. A `show_existing_frame` and a sequence
    /// header that changes the sequence wait for the frames before them too. Frames are decoded
    /// in groups of at most `max_threads`.
    ///
    /// The output frames stay charged against `Limits::max_alloc` until the call returns, so
    /// pass a few units at a time to stream a long file.
    ///
    /// # Errors
    /// The error the first failing unit would give in a loop of
    /// [`Decoder::decode_temporal_unit`] calls (the lowest stream position wins, whatever the
    /// timing), except for [`Error::AllocLimit`]: the batch keeps every unit's frames booked until
    /// it returns and decodes with more threads, so it can be refused at an earlier unit than the
    /// loop, or where the loop is not refused at all. The frames output before the error, those
    /// of the earlier units included, are returned by
    /// [`Decoder::take_frames`], and the reference slots are as that loop leaves them.
    pub fn decode_temporal_units(
        &mut self,
        units: &[&[u8]],
        format: Format,
        cancel: &AtomicBool,
    ) -> Result<Vec<Frame>, Error> {
        self.pending = None;
        self.ready.clear();
        self.release_ready();
        self.clear_metadata();
        self.batch_done.clear();
        let mut b = Batch::default();
        let r = if self.limits.max_threads <= 1 || self.probe_only || self.charge_metadata {
            self.units_in_turn(units, format, cancel, &mut b)
        } else {
            self.batching = true;
            let r = self.units_batched(units, format, cancel, &mut b);
            self.batching = false;
            self.jobs.clear();
            r
        };
        self.ledger.release(b.held);
        match r {
            Ok(()) => Ok(b.out),
            Err(e) => {
                self.batch_done = b.out;
                Err(e)
            }
        }
    }

    /// [`Decoder::decode_temporal_units`] as a loop of [`Decoder::decode_temporal_unit`].
    fn units_in_turn(
        &mut self,
        units: &[&[u8]],
        format: Format,
        cancel: &AtomicBool,
        b: &mut Batch,
    ) -> Result<(), Error> {
        for unit in units {
            match self.decode_temporal_unit(unit, format, cancel) {
                Ok(frames) => self.hold(b, frames)?,
                Err(e) => {
                    let partial = self.select_output();
                    if b.out.try_reserve(partial.len()).is_ok() {
                        b.out.extend(partial);
                    }
                    return Err(e);
                }
            }
        }
        Ok(())
    }

    /// Adds the output frames of a finished unit to the batch and books them on the ledger until
    /// the call returns.
    fn hold(&self, b: &mut Batch, frames: Vec<Frame>) -> Result<(), Error> {
        for f in &frames {
            let n = crate::avif::frame_bytes(f).saturating_add(frame_overhead(f.planes.capacity()));
            self.ledger.reserve(n)?;
            b.held += n;
        }
        b.out
            .try_reserve(frames.len())
            .map_err(|_| Error::OutOfMemory)?;
        b.out.extend(frames);
        Ok(())
    }

    /// Finishes the units before `to`: their frames, all committed by now, get the layer
    /// selection (with the sequence header they were decoded under) and go to the batch.
    fn advance_unit(&mut self, b: &mut Batch, to: usize) -> Result<(), Error> {
        while b.commit_unit < to {
            let frames = self.select_output();
            b.commit_unit += 1;
            self.hold(b, frames)?;
        }
        Ok(())
    }

    /// The parallel half of [`Decoder::decode_temporal_units`]: parses every OBU in order and
    /// queues the frames, flushing the queue when it holds `max_threads` frames (or as many as
    /// can decode at once in what is left of `max_alloc`) and before anything that reads a
    /// decoded frame.
    fn units_batched(
        &mut self,
        units: &[&[u8]],
        format: Format,
        cancel: &AtomicBool,
        b: &mut Batch,
    ) -> Result<(), Error> {
        for (u, &unit) in units.iter().enumerate() {
            self.parse_unit = u;
            self.pending = None;
            self.clear_metadata();
            for obu in ObuIter::new(unit, format) {
                let r = if cancel.load(Ordering::Relaxed) {
                    Err(Error::Cancelled)
                } else {
                    obu.and_then(|o| self.batch_obu(units, unit, o, cancel, b))
                };
                if let Err(e) = r {
                    return self.batch_failed(units, cancel, b, u, e);
                }
            }
        }
        if let Err(e) = self.flush(units, cancel, b) {
            return self.batch_failed(units, cancel, b, units.len().saturating_sub(1), e);
        }
        self.advance_unit(b, units.len())
    }

    /// One OBU of [`Decoder::units_batched`].
    fn batch_obu(
        &mut self,
        units: &[&[u8]],
        unit: &[u8],
        obu: Obu<'_>,
        cancel: &AtomicBool,
        b: &mut Batch,
    ) -> Result<(), Error> {
        if self.is_barrier(&obu) {
            self.flush(units, cancel, b)?;
            self.advance_unit(b, self.parse_unit)?;
        }
        self.handle_obu(unit, obu, cancel)?;
        // An inter frame decodes alone: the barrier flushed the frames before it.
        let inter = self.jobs.last().is_some_and(|j| !j.header.frame_is_intra);
        // The queue is on the heap uncharged: no longer than `plan` can run at once.
        let fit = self.jobs.last().map_or(usize::MAX, |j| {
            self.ledger.left() / frame_estimate(&j.header, &j.seq).max(1)
        });
        if inter || self.jobs.len() >= self.limits.max_threads.min(fit) {
            self.flush(units, cancel, b)?;
        }
        Ok(())
    }

    /// True for an OBU that needs the decoded frames before it: a sequence header that starts a
    /// new coded video sequence (it empties the slots), and a frame header that may be a
    /// `show_existing_frame` (it reads a slot's planes) or an inter or switch frame (it predicts
    /// from the slots). A false alarm only flushes early.
    fn is_barrier(&self, obu: &Obu<'_>) -> bool {
        match obu.header.obu_type {
            OBU_SEQUENCE_HEADER => SequenceHeader::parse(obu.payload, self.options.operating_point)
                .is_ok_and(|new| {
                    self.seq
                        .as_ref()
                        .is_some_and(|old| !same_sequence(old, &new))
                }),
            // A redundant frame header with no frame pending parses as a frame header too. Bit 7
            // is show_existing_frame, bits 6 and 5 are frame_type: bit 5 is set for 1 and 3.
            OBU_FRAME | OBU_FRAME_HEADER | OBU_REDUNDANT_FRAME_HEADER => {
                self.seq
                    .as_ref()
                    .is_some_and(|s| !s.reduced_still_picture_header)
                    && obu.payload.first().is_some_and(|byte| byte & 0xa0 != 0)
            }
            _ => false,
        }
    }

    /// An error stopped the batch while parsing unit `u`: decodes the frames queued before it (a
    /// frame that fails there is the lower stream position, so its error wins), keeps the frames
    /// of the units before the failing one and its own partial output, and returns the error.
    fn batch_failed(
        &mut self,
        units: &[&[u8]],
        cancel: &AtomicBool,
        b: &mut Batch,
        u: usize,
        e: Error,
    ) -> Result<(), Error> {
        self.spare = None;
        let e = match self.flush(units, cancel, b) {
            Err(first) => first,
            Ok(()) => {
                self.refuse_pending();
                e
            }
        };
        let last = b.stop_unit.unwrap_or(u);
        self.advance_unit(b, last)?;
        let partial = self.select_output();
        if b.out.try_reserve(partial.len()).is_ok() {
            b.out.extend(partial);
        }
        Err(e)
    }

    /// Queues a frame whose tiles are all in: the header half of the reference update (7.20)
    /// happens now, in stream order, the pixels at the next flush.
    fn queue_frame(
        &mut self,
        header: FrameHeader,
        seq: SequenceHeader,
        tiles: Vec<TileRange>,
    ) -> Result<(), Error> {
        self.jobs.try_reserve(1).map_err(|_| Error::OutOfMemory)?;
        // Before the update. No frame is queued before an inter frame (a barrier), so `store`
        // holds the frames that its slots name.
        let snapshot = match RefSnapshot::take(&header, &self.refs, &self.store) {
            Ok(s) => s,
            Err(e) => {
                self.invalidate_refs(&header);
                return Err(e);
            }
        };
        let refs = self.refs.clone();
        self.refs.update(&header, &seq);
        // A shown frame takes the metadata before it; a hidden one leaves it for the next.
        let (metadata, metadata_bytes) = if header.show_frame {
            (
                std::mem::take(&mut self.metadata),
                std::mem::take(&mut self.metadata_bytes),
            )
        } else {
            (Vec::new(), 0)
        };
        self.jobs.push(QueuedFrame {
            header,
            seq,
            unit: self.parse_unit,
            tiles,
            refs,
            snapshot,
            metadata,
            metadata_bytes,
        });
        Ok(())
    }

    /// Decodes the queued frames and commits them in stream order: the slots, the output frames
    /// and the spare state, as [`Decoder::finish_frame`] does one by one.
    ///
    /// The pixels of up to `W` frames decode at once ([`plan`]). When a buffer does not fit in
    /// `max_alloc` the results are dropped and the frames decode one at a time, each with all the
    /// threads, so a refusal is not caused by the frames that decoded beside it (the batch still
    /// holds the earlier units' frames, which a loop has handed back). At the first frame that
    /// fails (the lowest in stream order) the reference state is the one a loop leaves, and the
    /// frames after it are dropped.
    fn flush(&mut self, units: &[&[u8]], cancel: &AtomicBool, b: &mut Batch) -> Result<(), Error> {
        if self.jobs.is_empty() {
            return Ok(());
        }
        let jobs = std::mem::take(&mut self.jobs);
        #[cfg(test)]
        self.flushes
            .push(jobs.iter().map(|j| j.header.frame_type).collect());
        let threads = self.limits.max_threads.max(1);
        let est = jobs
            .iter()
            .map(|j| frame_estimate(&j.header, &j.seq))
            .max()
            .unwrap_or(1);
        let (w, t) = plan(threads, jobs.len(), self.ledger.left(), est);
        let mut done: Vec<Option<Result<FrameState, Error>>> = Vec::new();
        if w > 1 {
            let spare = Mutex::new(self.spare.take().filter(|_| self.reuse));
            let (live, peak) = (AtomicUsize::new(0), AtomicUsize::new(0));
            let ledger = &self.ledger;
            let results = run_parallel(jobs.len(), w, |i| {
                let Some(job) = jobs.get(i) else {
                    return Err(Error::Invalid("batch job out of range"));
                };
                peak.fetch_max(live.fetch_add(1, Ordering::Relaxed) + 1, Ordering::Relaxed);
                let data = units.get(job.unit).copied().unwrap_or_default();
                let spare = spare.lock().unwrap_or_else(|e| e.into_inner()).take();
                let r = decode_job(ledger, t, job, data, spare, Saved::default(), cancel);
                live.fetch_sub(1, Ordering::Relaxed);
                Ok(r)
            })?;
            #[cfg(test)]
            {
                self.jobs_peak = self.jobs_peak.max(peak.load(Ordering::Relaxed));
            }
            let refused = results
                .iter()
                .any(|r| matches!(r, Err(Error::AllocLimit | Error::OutOfMemory)));
            if !refused {
                done = results.into_iter().map(Some).collect();
            }
        }
        let mut done = done.into_iter();
        for mut job in jobs {
            // The slots this frame refreshes are emptied first, as in `finish_frame`.
            let mut spare_ref = self.empty_slots(&job.header);
            let fs = match done.next().flatten() {
                Some(r) => r,
                None => {
                    let data = units.get(job.unit).copied().unwrap_or_default();
                    let spare = self.spare.take().filter(|_| self.reuse);
                    let saved = take_saved(&mut spare_ref);
                    decode_job(&self.ledger, threads, &job, data, spare, saved, cancel)
                }
            };
            let mut state = match fs {
                Ok(s) if self.options.tile_exit_check && s.tile_exits.1 > 0 => {
                    return Err(self.job_failed(&job, TILE_EXIT, false, b));
                }
                Ok(s) if s.lr_frame.len() == usize::from(job.seq.num_planes) => s,
                Ok(_) => {
                    let e = Error::Invalid("frame decode produced no output planes");
                    return Err(self.job_failed(&job, e, false, b));
                }
                Err(e) => return Err(self.job_failed(&job, e, false, b)),
            };
            let stored = self.ref_frame(spare_ref, &mut state);
            state.curr_frame.clear();
            self.spare = Some(state);
            let mut tiles = std::mem::take(&mut job.tiles);
            tiles.clear();
            self.tile_buf = tiles;
            for (i, slot) in self.store.iter_mut().enumerate() {
                if (job.header.refresh_frame_flags >> i) & 1 != 0 {
                    *slot = Some(stored.clone());
                }
            }
            if job.header.show_frame
                && let Err(e) = self.commit_output(&mut job, &stored.planes, cancel, b, &mut done)
            {
                return Err(self.job_failed(&job, e, true, b));
            }
        }
        Ok(())
    }

    /// The output frame of a committed job: its unit's earlier frames are finished first.
    ///
    /// A buffer that does not fit may only be short of room because `in_flight` (the decoded
    /// states of the frames after this one) still holds memory. A loop of single decodes does not
    /// have those, so they are dropped (those frames then decode one at a time) and the frame is
    /// made again; the error of the batch is then the one of the loop.
    fn commit_output(
        &mut self,
        job: &mut QueuedFrame,
        planes: &[WorkPlane],
        cancel: &AtomicBool,
        b: &mut Batch,
        in_flight: &mut std::vec::IntoIter<Option<Result<FrameState, Error>>>,
    ) -> Result<(), Error> {
        self.advance_unit(b, job.unit)?;
        let mut r = self.make_shown(job, planes, cancel);
        if matches!(r, Err(Error::AllocLimit | Error::OutOfMemory)) && in_flight.len() > 0 {
            *in_flight = Vec::new().into_iter();
            r = self.make_shown(job, planes, cancel);
        }
        self.ready.push(r?);
        Ok(())
    }

    /// `make_frame` for a queued job. On an error the job keeps its metadata and the ledger bytes
    /// the failed attempt booked for the unit's output are given back, so it can run again.
    fn make_shown(
        &mut self,
        job: &mut QueuedFrame,
        planes: &[WorkPlane],
        cancel: &AtomicBool,
    ) -> Result<Frame, Error> {
        // `make_frame` takes the metadata of the frame, not the live one of the parse position.
        let live = (
            std::mem::replace(&mut self.metadata, std::mem::take(&mut job.metadata)),
            std::mem::replace(&mut self.metadata_bytes, job.metadata_bytes),
        );
        let booked = self.ready_bytes;
        let s = Shown::of_header(&job.header, &job.seq);
        let r = self.make_frame(&s, &job.header, planes, cancel);
        if r.is_err() {
            job.metadata = std::mem::take(&mut self.metadata);
            job.metadata_bytes = self.metadata_bytes;
            self.ledger.release(self.ready_bytes - booked);
            self.ready_bytes = booked;
        }
        (self.metadata, self.metadata_bytes) = live;
        r
    }

    /// A frame failed in a flush: the references are as a loop of single decodes leaves them
    /// (`updated` once the frame went into the slots, else its slots invalid), and nothing after
    /// it runs.
    fn job_failed(&mut self, job: &QueuedFrame, e: Error, updated: bool, b: &mut Batch) -> Error {
        self.refs = job.refs.clone();
        if updated {
            self.refs.update(&job.header, &job.seq);
        } else {
            self.invalidate_refs(&job.header);
        }
        b.stop_unit = Some(job.unit);
        self.spare = None;
        // A frame still in progress comes after the failed one: a loop never reaches it.
        self.pending = None;
        e
    }

    /// Marks the slots a frame with `h` refreshes invalid (`RefValid` 0) when the frame failed
    /// after its header (a tile group error, `AllocLimit`, cancel, `InterFrame`, `WidthLimit`,
    /// `HeightLimit`, `PixelLimit`, [`Options::tile_exit_check`]): a later frame header or
    /// `show_existing_frame` that names one is `Invalid`, never the slot's old frame. dav1d
    /// empties them too. A probe decodes no tile and keeps the slots.
    fn invalidate_refs(&mut self, h: &FrameHeader) {
        if self.probe_only {
            return;
        }
        for (i, slot) in self.refs.slots.iter_mut().enumerate() {
            if (h.refresh_frame_flags >> i) & 1 != 0 {
                slot.ref_valid = false;
            }
        }
    }

    /// Drops the frame whose tile groups were still coming when its unit failed, and invalidates
    /// its slots ([`Decoder::invalidate_refs`]).
    fn refuse_pending(&mut self) {
        if let Some(p) = self.pending.take() {
            self.invalidate_refs(&p.header);
        }
    }

    /// Empties the slots a frame with `h` refreshes (a frame that fails leaves them empty, as in
    /// dav1d), so the planes no slot keeps any more are free for it. Returns the last
    /// `RefFrame` nobody else holds, without its planes, for the new frame to fill in place.
    fn empty_slots(&mut self, h: &FrameHeader) -> Option<Arc<RefFrame>> {
        let mut spare_ref = None;
        for (i, slot) in self.store.iter_mut().enumerate() {
            if (h.refresh_frame_flags >> i) & 1 != 0
                && let Some(mut a) = slot.take()
                && let Some(f) = Arc::get_mut(&mut a)
            {
                self.ledger.put_planes(std::mem::take(&mut f.planes));
                spare_ref = Some(a);
            }
        }
        spare_ref
    }

    /// The slot entry of the decoded frame `fs`, which gives up its final planes and what it
    /// saved, in the allocation `spare` ([`Decoder::empty_slots`]) when there is one. Counts the
    /// frame's tile exits.
    fn ref_frame(&mut self, spare: Option<Arc<RefFrame>>, fs: &mut FrameState) -> Arc<RefFrame> {
        self.tile_exits.0 += fs.tile_exits.0;
        self.tile_exits.1 += fs.tile_exits.1;
        let frame = RefFrame {
            planes: std::mem::take(&mut fs.lr_frame),
            saved: std::mem::take(&mut fs.saved),
        };
        match spare {
            Some(mut a) => match Arc::get_mut(&mut a) {
                Some(f) => {
                    *f = frame;
                    a
                }
                None => Arc::new(frame),
            },
            None => Arc::new(frame),
        }
    }

    /// The tile exit report, for this repository's oracle only (docs/parity.md): the tiles of
    /// the frames decoded so far, and how many of them broke the conformance requirement of the
    /// symbol decoder's exit process (spec 8.2.4), which libaom enforces and this decoder only
    /// with [`Options::tile_exit_check`]. A frame refused by it is not counted.
    #[doc(hidden)]
    pub fn tile_exits(&self) -> (u64, u64) {
        self.tile_exits
    }

    /// Hands frames returned by this decoder back for reuse: their sample buffers, the plane
    /// lists and the `Vec` itself. The next frames this decoder outputs are built in them, so with
    /// the frame buffers the decoder keeps from one frame to the next (`docs/limits.md`), a
    /// [`Decoder::decode_temporal_unit`] of the same shape as the previous one, with
    /// `Limits::max_threads` 1, allocates nothing once its frames were recycled, for single-tile
    /// frames (a frame of several tiles makes its tile decoder buffers again, docs/limits.md).
    ///
    /// The buffers count against `Limits::max_alloc` while the decoder keeps them; a buffer that
    /// does not fit is dropped, and kept buffers are dropped when a later allocation needs their
    /// room, so recycling never makes a decode fail. Frames of another decoder may be recycled
    /// too (only their buffers are kept).
    ///
    /// # Errors
    /// None: this cannot fail.
    pub fn recycle(&mut self, mut frames: Vec<Frame>) {
        for mut f in frames.drain(..) {
            for p in f.planes.drain(..) {
                match p.data {
                    PlaneData::U8(v) => self.ledger.adopt(v),
                    PlaneData::U16(v) => self.ledger.adopt(v),
                }
            }
            // The lists are not charged (a few words each), so only a few are kept.
            if f.planes.capacity() > 0
                && self.spare_planes.len() < SPARE_LISTS
                && self.spare_planes.try_reserve(1).is_ok()
            {
                self.spare_planes.push(f.planes);
            }
        }
        if self.ready.is_empty() && self.ready.capacity() < frames.capacity() {
            self.ready = frames;
        }
    }

    /// Gives back the ledger bytes held by the unit's output planes.
    fn release_ready(&mut self) {
        self.ledger.release(std::mem::take(&mut self.ready_bytes));
    }

    /// The frames of the current temporal unit that were output before an error stopped it,
    /// after those of the earlier units of a failed [`Decoder::decode_temporal_units`]. After a
    /// successful call there are none left.
    pub fn take_frames(&mut self) -> Vec<Frame> {
        let mut frames = std::mem::take(&mut self.batch_done);
        if frames.is_empty() {
            return self.select_output();
        }
        let partial = self.select_output();
        if frames.try_reserve(partial.len()).is_ok() {
            frames.extend(partial);
        }
        frames
    }

    /// The frame facts collected in probe mode; their ledger bytes are given back.
    pub(crate) fn take_facts(&mut self) -> Vec<FrameFacts> {
        self.ledger.release(std::mem::take(&mut self.facts_bytes));
        std::mem::take(&mut self.facts)
    }

    /// [`HeaderReader::read_unit`](crate::HeaderReader::read_unit) on a probe-mode decoder:
    /// parses one temporal unit and returns its facts. What the call charged to the ledger (the
    /// frame facts, the sequence header ranges, the metadata) is given back when it returns, on
    /// success and on error.
    pub(crate) fn read_facts(
        &mut self,
        data: &[u8],
        format: Format,
        cancel: &AtomicBool,
    ) -> Result<UnitFacts, Error> {
        let mut held = 0;
        let r = self.unit_facts(data, format, cancel, &mut held);
        self.ledger.release(held);
        let _ = self.take_facts();
        self.clear_metadata();
        r
    }

    /// [`Decoder::read_facts`] up to the release; `held` gets the bytes it books itself.
    fn unit_facts(
        &mut self,
        data: &[u8],
        format: Format,
        cancel: &AtomicBool,
        held: &mut usize,
    ) -> Result<UnitFacts, Error> {
        self.decode_obus(data, format, cancel)?;
        if self.pending.is_some() {
            return Err(Error::Invalid("temporal unit ends inside a frame"));
        }
        // The framing parsed above, so this pass finds no error.
        let mut sequence_headers = Vec::new();
        for obu in ObuIter::new(data, format) {
            let obu = obu?;
            if obu.header.obu_type != OBU_SEQUENCE_HEADER {
                continue;
            }
            // Two slots (a growing `Vec` doubles).
            let cost = 2 * size_of::<Range<usize>>();
            self.ledger.reserve(cost)?;
            *held += cost;
            sequence_headers
                .try_reserve(1)
                .map_err(|_| Error::OutOfMemory)?;
            sequence_headers.push(obu.start..obu.payload_start + obu.payload.len());
        }
        Ok(UnitFacts {
            sequence: self.seq.as_ref().map(SequenceFacts::of),
            sequence_headers,
            frames: std::mem::take(&mut self.facts),
            metadata: std::mem::take(&mut self.metadata),
        })
    }

    /// Collects the facts of a frame header in probe mode: for a `show_existing_frame` the frame
    /// shown comes from its slot, before the reference update the header causes.
    fn push_facts(&mut self, h: &FrameHeader, obu: &Obu<'_>) -> Result<(), Error> {
        let seq = self
            .seq
            .as_ref()
            .ok_or(Error::Invalid("frame header before the sequence header"))?;
        let s = if h.show_existing_frame {
            Shown::of_slot(&self.refs.slots[h.frame_to_show_map_idx])
        } else {
            Shown::of_header(h, seq)
        };
        let ti = &h.tile_info;
        let starts = ti.mi_col_starts.len() + ti.mi_row_starts.len();
        // Two slots of `facts` (a growing `Vec` doubles) and the start lists.
        let cost = 2 * size_of::<FrameFacts>() + starts.saturating_mul(size_of::<u32>());
        self.ledger.reserve(cost)?;
        self.facts_bytes += cost;
        // `probe` reports only `info`: it keeps no start lists, so its frames hold no heap.
        let keep = self.charge_metadata;
        let list = |v: &[u32]| -> Result<Vec<u32>, Error> {
            let mut out = Vec::new();
            if !keep {
                return Ok(out);
            }
            out.try_reserve_exact(v.len())
                .map_err(|_| Error::OutOfMemory)?;
            out.extend_from_slice(v);
            Ok(out)
        };
        let f = FrameFacts {
            info: frame_info(&s, h, seq.mono_chrome),
            obu: obu.start..obu.payload_start + obu.payload.len(),
            refresh_frame_flags: h.refresh_frame_flags,
            base_q_idx: h.base_q_idx,
            superres_denom: if h.use_superres {
                h.superres_denom as u8
            } else {
                SUPERRES_NUM as u8
            },
            mi_col_starts: list(&ti.mi_col_starts)?,
            mi_row_starts: list(&ti.mi_row_starts)?,
        };
        self.facts.try_reserve(1).map_err(|_| Error::OutOfMemory)?;
        self.facts.push(f);
        Ok(())
    }

    /// The layer selection of spec 7.18.1: frames of the highest spatial layer only, when the
    /// stream has layers.
    fn select_output(&mut self) -> Vec<Frame> {
        let frames = std::mem::take(&mut self.ready);
        self.release_ready();
        let layered = self
            .seq
            .as_ref()
            .is_some_and(|s| s.cur_operating_point_idc != 0);
        if self.options.all_layers || !layered {
            return frames;
        }
        match frames.iter().map(|f| f.spatial_id).max() {
            Some(top) => frames
                .into_iter()
                .rev()
                .find(|f| f.spatial_id == top)
                .into_iter()
                .collect(),
            None => frames,
        }
    }

    /// `open_bitstream_unit()` dispatch (spec 5.3.1). `data` is the whole temporal unit, which
    /// the tile ranges point into.
    fn handle_obu(&mut self, data: &[u8], obu: Obu<'_>, cancel: &AtomicBool) -> Result<(), Error> {
        let idc = self.seq.as_ref().map_or(0, |s| s.cur_operating_point_idc);
        if obu.header.dropped_by(idc) {
            return Ok(());
        }
        match obu.header.obu_type {
            OBU_SEQUENCE_HEADER => self.sequence_header(obu.payload),
            OBU_TEMPORAL_DELIMITER => {
                // `SeenFrameHeader = 0`: an unfinished frame is abandoned.
                self.abandon_pending()?;
                self.clear_metadata();
                Ok(())
            }
            OBU_FRAME_HEADER | OBU_REDUNDANT_FRAME_HEADER => {
                self.frame_header(data, &obu, false, cancel)
            }
            OBU_FRAME => self.frame_header(data, &obu, true, cancel),
            OBU_TILE_GROUP => self.tile_group(data, obu.payload, obu.payload_start, cancel),
            OBU_METADATA => self.metadata_obu(obu.payload),
            OBU_TILE_LIST => Err(Error::Unsupported("large scale tile")),
            // Padding and reserved OBU types are ignored.
            _ => Ok(()),
        }
    }

    /// `sequence_header_obu()`. A sequence that differs from the active one starts a new coded
    /// video sequence: the reference slots are emptied.
    fn sequence_header(&mut self, payload: &[u8]) -> Result<(), Error> {
        let new = SequenceHeader::parse(payload, self.options.operating_point)?;
        if self
            .seq
            .as_ref()
            .is_some_and(|old| !same_sequence(old, &new))
        {
            self.abandon_pending()?;
            self.refs = RefState::default();
            self.store = Default::default();
            self.state = None;
        }
        self.seq = Some(new);
        Ok(())
    }

    /// Drops the frame in progress. A [`HeaderReader`](crate::HeaderReader) refuses to: a frame
    /// whose tile groups never came is not reported as a frame.
    fn abandon_pending(&mut self) -> Result<(), Error> {
        if self.header_reading() && self.pending.is_some() {
            return Err(Error::Invalid("frame abandoned before its tile groups"));
        }
        self.pending = None;
        Ok(())
    }

    /// True for the decoder of a [`HeaderReader`](crate::HeaderReader), which refuses some
    /// non-conformant units that decode and probe accept.
    fn header_reading(&self) -> bool {
        self.probe_only && self.charge_metadata
    }

    /// `frame_header_obu()` and, for an `OBU_FRAME`, the tile group that follows the header.
    fn frame_header(
        &mut self,
        data: &[u8],
        obu: &Obu<'_>,
        is_frame: bool,
        cancel: &AtomicBool,
    ) -> Result<(), Error> {
        // Spec 6.8.1: `OBU_FRAME_HEADER` and `OBU_FRAME` need `SeenFrameHeader == 0`,
        // `OBU_REDUNDANT_FRAME_HEADER` needs `SeenFrameHeader == 1`. A header reader enforces both.
        let redundant = obu.header.obu_type == OBU_REDUNDANT_FRAME_HEADER;
        if self.pending.is_some() {
            if is_frame {
                return Err(Error::Invalid("frame OBU while a frame is unfinished"));
            }
            if !redundant && self.header_reading() {
                return Err(Error::Invalid(
                    "frame header OBU while a frame is unfinished",
                ));
            }
            // `frame_header_copy()`: a repeat of the header of the frame in progress.
            return Ok(());
        }
        if redundant && self.header_reading() {
            return Err(Error::Invalid(
                "redundant frame header without a frame in progress",
            ));
        }
        let seq = self
            .seq
            .as_ref()
            .ok_or(Error::Invalid("frame header before the sequence header"))?;
        let mut r = BitReader::new(obu.payload);
        let h = FrameHeader::parse(
            &mut r,
            seq,
            &mut self.refs,
            obu.header.temporal_id,
            obu.header.spatial_id,
        )?;
        if h.show_existing_frame {
            if is_frame {
                return Err(Error::Invalid("show_existing_frame in a frame OBU"));
            }
            if self.probe_only {
                self.push_facts(&h, obu)?;
            }
            return self.show_existing(h, cancel);
        }
        // An inter frame decodes in profile 0 only, the one the parity gates cover
        // (docs/inter-decode.md, section 4); it is refused before any buffer of the frame.
        if !h.frame_is_intra && !self.probe_only && seq.seq_profile != 0 {
            self.invalidate_refs(&h);
            return Err(Error::InterFrame);
        }
        if let Err(e) = self.check_limits(&h) {
            self.invalidate_refs(&h);
            return Err(e);
        }
        if self.probe_only {
            self.push_facts(&h, obu)?;
        }
        let mut tiles = std::mem::take(&mut self.tile_buf);
        tiles.clear();
        self.pending = Some(Pending {
            header: h,
            tiles,
            next_tile: 0,
        });
        if is_frame {
            r.byte_alignment()?;
            let header_bytes = r.get_position() / 8;
            let rest = obu.payload.get(header_bytes..).ok_or(Error::Truncated)?;
            self.tile_group(data, rest, obu.payload_start + header_bytes, cancel)?;
        }
        Ok(())
    }

    /// The size limits, checked before any buffer of the frame is allocated.
    fn check_limits(&self, h: &FrameHeader) -> Result<(), Error> {
        if h.upscaled_width > self.limits.max_width {
            return Err(Error::WidthLimit);
        }
        if h.frame_height > self.limits.max_height {
            return Err(Error::HeightLimit);
        }
        if u64::from(h.upscaled_width) * u64::from(h.frame_height) > self.limits.max_pixels {
            return Err(Error::PixelLimit);
        }
        Ok(())
    }

    /// A `show_existing_frame` header: outputs the frame in the slot and, for a key frame, runs
    /// the reference frame loading and update processes (7.21, 7.20), which copy it to every slot.
    fn show_existing(&mut self, h: FrameHeader, cancel: &AtomicBool) -> Result<(), Error> {
        let idx = h.frame_to_show_map_idx;
        if !self.probe_only {
            let s = Shown::of_slot(&self.refs.slots[idx]);
            let shown = self.store[idx].clone().ok_or(Error::Invalid(
                "show_existing_frame of a slot without a decoded frame",
            ))?;
            let frame = self.make_frame(&s, &h, &shown.planes, cancel)?;
            self.ready.push(frame);
        }
        if h.frame_type == KEY_FRAME {
            self.refs.refresh_all_from(idx);
            let shared = self.store[idx].clone();
            for slot in self.store.iter_mut() {
                *slot = shared.clone();
            }
        }
        Ok(())
    }

    /// `tile_group_obu()`: records the tiles; when the last tile of the frame is in, decodes it.
    fn tile_group(
        &mut self,
        data: &[u8],
        payload: &[u8],
        payload_start: usize,
        cancel: &AtomicBool,
    ) -> Result<(), Error> {
        let p = self
            .pending
            .as_mut()
            .ok_or(Error::Invalid("tile group without a frame header"))?;
        let tg = parse_tile_group(
            payload,
            payload_start,
            &p.header.tile_info,
            p.next_tile,
            &mut p.tiles,
        )?;
        p.next_tile = tg.tg_end + 1;
        let num_tiles = p.header.tile_info.tile_cols * p.header.tile_info.tile_rows;
        if p.next_tile == num_tiles {
            self.finish_frame(data, cancel)?;
        }
        Ok(())
    }

    /// All tiles of the frame are here: decode them, update the reference slots (7.20) and
    /// output the frame if it is shown (7.18).
    fn finish_frame(&mut self, data: &[u8], cancel: &AtomicBool) -> Result<(), Error> {
        let Some(p) = self.pending.take() else {
            return Ok(());
        };
        let seq = self
            .seq
            .clone()
            .ok_or(Error::Invalid("frame without a sequence header"))?;
        if self.batching {
            return self.queue_frame(p.header, seq, p.tiles);
        }
        let h = p.header;
        let stored = if self.probe_only {
            None
        } else {
            match self.decode_pending(&h, &seq, data, p.tiles, cancel) {
                Ok(f) => Some(f),
                Err(e) => {
                    self.invalidate_refs(&h);
                    return Err(e);
                }
            }
        };
        self.refs.update(&h, &seq);
        for (i, slot) in self.store.iter_mut().enumerate() {
            if (h.refresh_frame_flags >> i) & 1 != 0 {
                *slot = stored.clone();
            }
        }
        if h.show_frame
            && let Some(f) = &stored
        {
            let s = Shown::of_header(&h, &seq);
            let frame = self.make_frame(&s, &h, &f.planes, cancel)?;
            self.ready.push(frame);
        }
        Ok(())
    }

    /// The pixels of the frame of header `h` whose `tiles` are all in, in the slot entry it goes
    /// into. On an error the slots it refreshes may be empty, and the caller invalidates them.
    fn decode_pending(
        &mut self,
        h: &FrameHeader,
        seq: &SequenceHeader,
        data: &[u8],
        mut tiles: Vec<TileRange>,
        cancel: &AtomicBool,
    ) -> Result<Arc<RefFrame>, Error> {
        // The references first: the frame may refresh a slot it predicts from.
        let refs = RefSnapshot::take(h, &self.refs, &self.store)?;
        // The slots this frame refreshes are emptied first, as dav1d does (a frame that fails
        // leaves them empty), so the planes of a frame no slot keeps any more are free for this
        // one, and its `RefFrame` holds the new frame.
        let mut spare_ref = self.empty_slots(h);
        let spare = self.spare.take().filter(|_| self.reuse);
        let mut fs = FrameState::reuse(spare, h, seq, &self.ledger)?;
        fs.saved = take_saved(&mut spare_ref);
        self.state = Some(fs);
        let decoded = self.decode_frame_tiles(h, seq, refs.as_deref(), data, &tiles, cancel);
        tiles.clear();
        self.tile_buf = tiles;
        decoded?;
        let mut state = self
            .state
            .take()
            .ok_or(Error::Invalid("frame decode left no state"))?;
        if self.options.tile_exit_check && state.tile_exits.1 > 0 {
            return Err(TILE_EXIT);
        }
        if state.lr_frame.len() != usize::from(seq.num_planes) {
            return Err(Error::Invalid("frame decode produced no output planes"));
        }
        let stored = self.ref_frame(spare_ref, &mut state);
        // `CurrFrame` goes to the pool; the arrays wait for the next frame.
        state.curr_frame.clear();
        self.spare = Some(state);
        Ok(stored)
    }

    /// Decodes the tiles of the current frame (spec 5.11.1 `decode_tile()` for every tile in
    /// `tiles`, then the frame wrapup of 7.4: loop filter, CDEF, superres, loop restoration) and
    /// leaves the final frame in `self.state`'s `lr_frame`: one plane per colour plane, exactly
    /// `UpscaledWidth` x `FrameHeight` (chroma subsampled, rounded up) in size.
    ///
    /// `data` is the temporal unit; `tiles` are byte ranges into it, in tile order. `self.state`
    /// holds the allocated `CurrFrame`. The tiles and the filters run on up to
    /// `Limits::max_threads` threads (one scope per frame, see [`decode_frame`] and
    /// docs/threading.md); `cancel` is checked before every tile, by every tile once per
    /// superblock row and by every filter item.
    ///
    /// `refs` has the references of an inter frame. The frame CDFs, the previous segment map and
    /// what the frame saves for later ones are described at [`decode_frame`].
    ///
    /// # Errors
    /// `Truncated` and `Invalid` from the symbol decoder, `Cancelled`, `AllocLimit`,
    /// `OutOfMemory`.
    fn decode_frame_tiles(
        &mut self,
        h: &FrameHeader,
        seq: &SequenceHeader,
        refs: Option<&RefSnapshot>,
        data: &[u8],
        tiles: &[TileRange],
        cancel: &AtomicBool,
    ) -> Result<(), Error> {
        let fs = self
            .state
            .take()
            .ok_or(Error::Invalid("frame decode without a frame state"))?;
        let fs = decode_frame(
            fs,
            &self.ledger,
            self.limits.max_threads,
            h,
            seq,
            refs,
            data,
            tiles,
            cancel,
        )?;
        self.state = Some(fs);
        Ok(())
    }

    /// `metadata_obu()`: keeps the raw payload of every metadata OBU for the next output frame,
    /// within `Limits::max_metadata`, unless `Options::keep_metadata` is false.
    fn metadata_obu(&mut self, payload: &[u8]) -> Result<(), Error> {
        if !self.options.keep_metadata {
            return Ok(());
        }
        // An OBU larger than the whole limit is refused before it is copied.
        if payload.len() > self.limits.max_metadata {
            return Err(Error::MetadataLimit);
        }
        let m = parse_metadata(payload)?;
        let cost = m.payload.len() + size_of::<Metadata>();
        let total = self.metadata_bytes.saturating_add(cost);
        if total > self.limits.max_metadata {
            return Err(Error::MetadataLimit);
        }
        if self.charge_metadata {
            self.ledger.reserve(cost)?;
        }
        self.metadata_bytes = total;
        self.metadata.push(m);
        Ok(())
    }

    /// Drops the kept metadata, and gives back what a shared ledger was charged for it.
    fn clear_metadata(&mut self) {
        if self.charge_metadata {
            self.ledger.release(self.metadata_bytes);
        }
        self.metadata.clear();
        self.metadata_bytes = 0;
    }

    /// Builds the output frame from stored planes (spec 7.18): film grain on a copy when
    /// enabled, then the samples as `u8` or `u16`. The buffers it builds are charged to the
    /// ledger while it works; the returned frame is the caller's.
    fn make_frame(
        &mut self,
        s: &Shown,
        h: &FrameHeader,
        planes: &[WorkPlane],
        cancel: &AtomicBool,
    ) -> Result<Frame, Error> {
        // The frame's slot in `ready` and its plane list, booked until the unit is handed out.
        let overhead = frame_overhead(planes.len());
        self.ledger.reserve(overhead)?;
        self.ready_bytes += overhead;
        self.ready.try_reserve(1).map_err(|_| Error::OutOfMemory)?;
        let seq = self
            .seq
            .as_ref()
            .ok_or(Error::Invalid("output without a sequence header"))?;
        let mono = seq.mono_chrome;
        if planes.len() != if mono { 1 } else { 3 } {
            return Err(Error::Invalid("stored frame has the wrong plane count"));
        }
        let color = ColorInfo {
            color_primaries: seq.color_primaries,
            transfer_characteristics: seq.transfer_characteristics,
            matrix_coefficients: seq.matrix_coefficients,
            color_range: seq.color_range,
            chroma_sample_position: seq.chroma_sample_position,
        };
        let apply =
            self.options.film_grain && seq.film_grain_params_present && h.film_grain.apply_grain;
        let mut out = self.spare_planes.pop().unwrap_or_default();
        out.try_reserve_exact(planes.len())
            .map_err(|_| Error::OutOfMemory)?;
        if apply {
            let empty: &[u16] = &[];
            let input = GrainInput {
                bit_depth: u32::from(s.bit_depth),
                mono_chrome: mono,
                subsampling_x: s.subsampling_x != 0,
                subsampling_y: s.subsampling_y != 0,
                matrix_coefficients: seq.matrix_coefficients,
                width: s.width as usize,
                height: s.height as usize,
                planes: [
                    planes[0].px.as_slice(),
                    planes.get(1).map_or(empty, |p| p.px.as_slice()),
                    planes.get(2).map_or(empty, |p| p.px.as_slice()),
                ],
                strides: [
                    planes[0].stride,
                    planes.get(1).map_or(0, |p| p.stride),
                    planes.get(2).map_or(0, |p| p.stride),
                ],
            };
            // Same layout as the input: a plane as wide as the input stride.
            let mut grained = self.ledger.planes(planes.len())?;
            for p in planes {
                grained.push(WorkPlane::new(p.stride, p.height, &self.ledger)?);
            }
            {
                let mut it = grained.iter_mut().map(|p| p.px.as_mut_slice());
                let o0 = it.next().unwrap_or_default();
                let o1 = it.next().unwrap_or_default();
                let o2 = it.next().unwrap_or_default();
                apply_film_grain(
                    &h.film_grain,
                    &input,
                    [o0, o1, o2],
                    &self.ledger,
                    cancel,
                    self.limits.max_threads,
                    crate::simd::best(),
                )?;
            }
            for (g, p) in grained.iter().zip(planes) {
                out.push(self.public_plane(g, p.width, p.height, s.bit_depth)?);
            }
            self.ledger.put_planes(grained);
        } else {
            for p in planes {
                out.push(self.public_plane(p, p.width, p.height, s.bit_depth)?);
            }
        }
        // The frame owns the metadata now; a shared ledger keeps it booked with the frame's planes.
        let metadata = std::mem::take(&mut self.metadata);
        if self.charge_metadata {
            self.ready_bytes += self.metadata_bytes;
        }
        self.metadata_bytes = 0;
        Ok(Frame {
            width: s.width,
            height: s.height,
            render_width: s.render_width,
            render_height: s.render_height,
            bit_depth: s.bit_depth,
            mono_chrome: mono,
            subsampling_x: s.subsampling_x != 0,
            subsampling_y: s.subsampling_y != 0,
            color,
            planes: out,
            metadata,
            film_grain_applied: apply,
            frame_type: s.frame_type,
            temporal_id: h.temporal_id,
            spatial_id: h.spatial_id,
        })
    }

    /// Copies the visible `width` x `height` samples of `p` into an output plane, `u8` for 8-bit
    /// frames and `u16` otherwise. `width` and `height` are within the plane.
    fn public_plane(
        &mut self,
        p: &WorkPlane,
        width: usize,
        height: usize,
        bit_depth: u8,
    ) -> Result<Plane, Error> {
        let n = width.checked_mul(height).ok_or(Error::AllocLimit)?;
        // The buffer (recycled or new) stays charged until the unit's frames are handed out
        // (`release_ready`), so frames waiting in `ready` count against `max_alloc`.
        let data = if bit_depth == 8 {
            let (mut v, bytes) = self.ledger.take::<u8>(n)?;
            self.ready_bytes += bytes;
            for row in 0..height {
                v.extend(row_of(p, row, width)?.iter().map(|&x| x as u8));
            }
            PlaneData::U8(v)
        } else {
            let (mut v, bytes) = self.ledger.take::<u16>(n)?;
            self.ready_bytes += bytes;
            for row in 0..height {
                v.extend_from_slice(row_of(p, row, width)?);
            }
            PlaneData::U16(v)
        };
        Ok(Plane {
            width: width as u32,
            height: height as u32,
            data,
        })
    }
}

/// The pixel work of a frame: `decode_tile()` of every tile of `tiles` into `fs` (spec 5.11.1),
/// then the wrapup of 7.4 (loop filter, CDEF, superres, loop restoration); returns `fs` with
/// `LrFrame` in `lr_frame`.
///
/// `refs` has the references of an inter frame and is `None` for an intra frame. The frame CDFs
/// are those saved with the reference `primary_ref_frame` names, or the defaults for
/// `base_q_idx` ([`init_frame_cdfs`]; an intra frame names none). When the sequence [`saves`],
/// `fs.saved` gets what a later frame inherits: the frame-end CDFs, the segment map and, for an
/// inter frame, the MV field of 7.19; else the exit CDFs of the tiles are dropped. An inter frame
/// sets up its motion field (7.9, with `use_ref_frame_mvs`) before its tiles, which read it, and
/// the previous segment map, from the frame state; a tile state shares both.
///
/// With one thread ([`team_size`]) the tiles decode in order straight into `fs` and
/// [`wrapup`] runs on the whole frame, spawning nothing. Otherwise one team of threads
/// ([`with_team`], one scope per frame) runs the stages of [`Wrap::lead`]: the tiles (each
/// into its own tile-sized [`FrameState::new_tile`] state, merged into `fs`; an `allow_intrabc`
/// frame decodes them in order on the calling thread, since intra block copy reads other
/// tiles), then each filter in row bands, column strips or stripes. Every stage writes disjoint
/// samples and keeps the spec order where it matters, so the result is the same for every
/// `max_threads` (docs/threading.md). A threaded decode refused by the ledger decodes again on
/// one thread from a state that [`FrameState::reuse`] clears, so `fs` must be as `reuse` or
/// `new` made it (every caller but the `wrapup_frame` test frames passes one).
fn decode_frame(
    mut fs: FrameState,
    ledger: &Arc<Ledger>,
    max_threads: usize,
    h: &FrameHeader,
    seq: &SequenceHeader,
    refs: Option<&RefSnapshot>,
    data: &[u8],
    tiles: &[TileRange],
    cancel: &AtomicBool,
) -> Result<FrameState, Error> {
    let prev = refs.and_then(|r| r.primary(h));
    // Every field is set here, so the CDFs of an earlier frame can be reused.
    let mut frame_cdf = fs.frame_cdf.take().unwrap_or_else(CdfContext::new_boxed);
    init_frame_cdfs(&mut frame_cdf, h, prev.map(|(_, f)| &f.saved))?;
    fs.prev_segment_ids = load_previous_segment_ids(h, prev);
    if saves(seq) {
        fs.prepare_saved(h, &frame_cdf)?;
    } else {
        fs.saved = Saved::default();
    }
    if let Some(r) = refs {
        motion_field(&mut fs, h, seq, r, cancel)?;
    }
    share_refs(&mut fs, refs);
    let threads = team_size(max_threads, &fs, tiles.len());
    if threads <= 1 {
        let tile_cols = h.tile_info.tile_cols.max(1);
        for t in tiles {
            let (row, col) = (t.tile_num / tile_cols, t.tile_num % tile_cols);
            decode_tile(&mut fs, &frame_cdf, data, t, row, col, h, seq, cancel)?;
        }
        if splits(h, tiles) {
            fs.tile_scratch = None;
        }
        share_refs(&mut fs, None);
        fs.lr_frame = wrapup(&mut fs, seq, h, cancel)?;
        fs.frame_cdf = Some(frame_cdf);
        fs.finish_saved(h);
        crate::mfmv::motion_field_storage(&mut fs, h, seq);
        return Ok(fs);
    }
    let w = Wrap {
        h,
        seq,
        data,
        tiles,
        cancel,
        ledger,
        frame_cdf,
        threads,
        refs,
        prev_segment_ids: fs.prev_segment_ids.clone(),
        motion_field: fs.motion_field.clone(),
        tiles_fs: Mutex::new(Some(fs)),
        fs: OnceLock::new(),
        curr: RwLock::new(Vec::new()),
        cdef: RwLock::new(Vec::new()),
        up_cdef: RwLock::new(Vec::new()),
        up_curr: RwLock::new(Vec::new()),
        out: Mutex::new(Vec::new()),
    };
    let item: &(dyn Fn(Job, usize) -> Result<(), Error> + Sync) = &|job, i| w.item(job, i);
    let planes = match with_team(threads, item, |team| w.lead(team)) {
        Ok(p) => p,
        Err(Error::AllocLimit | Error::OutOfMemory) => {
            // Whether a refused booking of a band or a tile state comes depends on how many items
            // ran at once, so the frame decodes again on one thread, which books none of them:
            // the result is the one of `max_threads = 1`. Every buffer of the team goes back and
            // the pool is emptied first; what the pool holds does not change whether a charge
            // fits either way (`Ledger::take` reuses only a buffer charged exactly what is asked),
            // so the planes the serial path took from the pool give the same result as new ones.
            // The serial path never comes back here, so its refusal is final.
            // Cost: a refused frame decodes its tiles twice (the filters changed CurrFrame in
            // place); that costs time only near the limit.
            drop((w.curr, w.cdef, w.up_cdef, w.up_curr, w.out));
            // The tile states are gone: the motion field is the frame state's alone again.
            drop(w.prev_segment_ids);
            drop(w.motion_field);
            let spare =
                w.fs.into_inner()
                    .or_else(|| w.tiles_fs.into_inner().unwrap_or_else(|e| e.into_inner()));
            ledger.evict();
            let mut fs = FrameState::reuse(spare, h, seq, ledger)?;
            fs.frame_cdf = Some(w.frame_cdf);
            return decode_frame(fs, ledger, 1, h, seq, refs, data, tiles, cancel);
        }
        Err(e) => return Err(e),
    };
    let mut fs =
        w.fs.into_inner()
            .ok_or(Error::Invalid("frame decode left no state"))?;
    share_refs(&mut fs, None);
    fs.curr_frame = w.curr.into_inner().unwrap_or_else(|e| e.into_inner());
    fs.lr_frame = planes;
    fs.frame_cdf = Some(w.frame_cdf);
    fs.finish_saved(h);
    crate::mfmv::motion_field_storage(&mut fs, h, seq);
    Ok(fs)
}

/// Gives the tile decode on `fs` the references of `refs` ([`FrameState::refs`]); `None` (an
/// intra frame, or the end of the tiles) leaves none, so the references are not kept alive past
/// the frame's tiles.
fn share_refs(fs: &mut FrameState, refs: Option<&RefSnapshot>) {
    fs.refs = Default::default();
    if let Some(r) = refs {
        fs.refs = r.frames.clone().map(Some);
    }
}

/// Spec 7.9 motion field estimation, a frame stage before the tiles of a frame with
/// `use_ref_frame_mvs`: fills `fs.motion_field`, which is reused for a frame of the same size.
///
/// # Errors
/// `Cancelled`, `AllocLimit`, `OutOfMemory`, and `Invalid` from
/// [`crate::mfmv::motion_field_estimation`].
pub(crate) fn motion_field(
    fs: &mut FrameState,
    h: &FrameHeader,
    seq: &SequenceHeader,
    refs: &RefSnapshot,
    cancel: &AtomicBool,
) -> Result<(), Error> {
    if !h.use_ref_frame_mvs {
        return Ok(());
    }
    let n = ((fs.mi_rows >> 1) * (fs.mi_cols >> 1))
        .checked_mul(REFS_PER_FRAME)
        .ok_or(Error::AllocLimit)?;
    // A field the tile states of an earlier frame shared is free again: they are gone.
    let fits = fs
        .motion_field
        .as_mut()
        .and_then(Arc::get_mut)
        .is_some_and(|m| m.v.len() == n);
    if !fits {
        fs.motion_field = None;
        fs.motion_field = Some(Arc::new(crate::frame::Booked::zeroed(n, &fs.ledger)?));
    }
    if let Some(mf) = fs.motion_field.as_mut().and_then(Arc::get_mut) {
        crate::mfmv::motion_field_estimation(h, seq, &refs.info, &refs.frames, &mut mf.v, cancel)?;
    }
    Ok(())
}

/// The pixel work of a queued frame: its frame state (on the arrays of `spare` when the shape
/// fits, with the buffers of `saved`) and [`decode_frame`] with `threads` threads. `data` is the
/// frame's temporal unit.
fn decode_job(
    ledger: &Arc<Ledger>,
    threads: usize,
    job: &QueuedFrame,
    data: &[u8],
    spare: Option<FrameState>,
    saved: Saved,
    cancel: &AtomicBool,
) -> Result<FrameState, Error> {
    let mut fs = FrameState::reuse(spare, &job.header, &job.seq, ledger)?;
    fs.saved = saved;
    decode_frame(
        fs,
        ledger,
        threads,
        &job.header,
        &job.seq,
        job.snapshot.as_deref(),
        data,
        &job.tiles,
        cancel,
    )
}

/// True when a threaded decode runs the tiles of the frame on the team, each into a tile-sized
/// state freed after it is merged: several tiles and no intra block copy. Such a frame keeps no
/// whole-frame tile scratch (`FrameState::tile_scratch`) after it at any thread count, so what
/// stays booked after the frame, and whether a later booking fits, does not depend on
/// `max_threads`. A frame of one tile keeps it at every thread count (a decoder reused for the
/// next unit allocates nothing for it).
fn splits(h: &FrameHeader, tiles: &[TileRange]) -> bool {
    !h.allow_intrabc && tiles.len() > 1
}

/// The threads of a frame decode: `max_threads` (0 counts as 1), but no more than its largest
/// stage has items (the tiles, or the 64-row bands of all planes).
fn team_size(max_threads: usize, fs: &FrameState, tiles: usize) -> usize {
    let bands = fs.mi_rows.div_ceil(16) * fs.num_planes;
    max_threads.max(1).min(tiles.max(bands))
}

/// `decode_tile()` of tile `t` (tile row `row`, column `col` of `fs`'s tiling) into `fs`.
fn decode_tile(
    fs: &mut FrameState,
    frame_cdf: &CdfContext,
    data: &[u8],
    t: &TileRange,
    row: usize,
    col: usize,
    h: &FrameHeader,
    seq: &SequenceHeader,
    cancel: &AtomicBool,
) -> Result<(), Error> {
    check_cancel(cancel)?;
    let bytes = data
        .get(t.start..t.end)
        .ok_or(Error::Invalid("tile data outside the temporal unit"))?;
    TileDecoder::new(bytes, row, col, frame_cdf, fs, h, seq)?.decode_tile(cancel)?;
    let exit = fs.tile_scratch.as_ref().map(|s| &*s.cdf);
    save_end_cdfs(&mut fs.saved, exit, h, t.tile_num);
    Ok(())
}

/// A stage of the threaded frame decode; its items are listed at [`Wrap::item`].
#[derive(Debug, Clone, Copy)]
enum Job {
    Tile,
    LfRows,
    LfCols,
    Cdef,
    UpCdef,
    UpCurr,
    Lr,
}

/// The shared state of a threaded frame decode ([`decode_frame`]). Each buffer is written in
/// one stage and read in later ones. Readers hold a read lock for a whole item; writers fill a
/// private band (charged to the ledger) and copy it in under the lock, so threads only wait for
/// each other's copies. The calling thread holds no lock while it runs a stage.
struct Wrap<'a> {
    h: &'a FrameHeader,
    seq: &'a SequenceHeader,
    data: &'a [u8],
    tiles: &'a [TileRange],
    cancel: &'a AtomicBool,
    ledger: &'a Arc<Ledger>,
    frame_cdf: Box<CdfContext>,
    threads: usize,
    /// The references of an inter frame, which the tile states share ([`share_refs`]).
    refs: Option<&'a RefSnapshot>,
    /// `PrevSegmentIds` and `MotionFieldMvs` of the frame, which the tile states share.
    prev_segment_ids: Option<Arc<SegmentMap>>,
    motion_field: Option<Arc<crate::frame::MotionField>>,
    /// The frame state while the tiles merge into it.
    tiles_fs: Mutex<Option<FrameState>>,
    /// The frame state after the tiles: mode info, read only. Its `curr_frame` is in `curr`.
    fs: OnceLock<FrameState>,
    /// `CurrFrame`, loop filtered in place.
    curr: RwLock<Vec<WorkPlane>>,
    /// `CdefFrame`.
    cdef: RwLock<Vec<WorkPlane>>,
    /// `UpscaledCdefFrame` (exact size; superres only, `CdefFrame` is read as it is without).
    up_cdef: RwLock<Vec<WorkPlane>>,
    /// `UpscaledCurrFrame` (superres with loop restoration only).
    up_curr: RwLock<Vec<WorkPlane>>,
    /// `LrFrame` (loop restoration only).
    out: Mutex<Vec<WorkPlane>>,
}

impl Wrap<'_> {
    /// The stages, in the order of [`wrapup`] and with its allocations in the same order (the
    /// private bands of the items come on top). Returns `LrFrame`.
    fn lead(&self, team: &Team<'_, Job>) -> Result<Vec<WorkPlane>, Error> {
        let (h, seq, cancel) = (self.h, self.seq, self.cancel);
        if !splits(h, self.tiles) {
            let mut g = lock(&self.tiles_fs);
            let fs = g
                .as_mut()
                .ok_or(Error::Invalid("frame decode without a frame state"))?;
            let tile_cols = h.tile_info.tile_cols.max(1);
            for t in self.tiles {
                let (row, col) = (t.tile_num / tile_cols, t.tile_num % tile_cols);
                decode_tile(fs, &self.frame_cdf, self.data, t, row, col, h, seq, cancel)?;
            }
        } else {
            team.run(Job::Tile, self.tiles.len())?;
        }
        let mut fs = lock(&self.tiles_fs)
            .take()
            .ok_or(Error::Invalid("frame decode without a frame state"))?;
        if splits(h, self.tiles) {
            // A scratch left by an earlier frame, as the serial path drops it.
            fs.tile_scratch = None;
        }
        *write_lock(&self.curr) = std::mem::take(&mut fs.curr_frame);
        let fs = self.fs.get_or_init(|| fs);
        let bands = fs.mi_rows.div_ceil(16);
        if lf_on(h) {
            team.run(Job::LfRows, fs.num_planes * bands)?;
            team.run(Job::LfCols, fs.num_planes * self.strips(fs))?;
        }
        // With CDEF off `CdefFrame` is `CurrFrame` itself (`cdef` stays empty, see
        // `cdef_src`), so no copy is made.
        let on = {
            let curr = read_lock(&self.curr);
            cdef_on(fs, &curr, seq, h, &curr)
        };
        if on {
            // `CdefFrame` starts as a copy of `CurrFrame`, which the unfiltered blocks keep.
            let cdef = cdef_planes(&read_lock(&self.curr), self.ledger)?;
            *write_lock(&self.cdef) = cdef;
            team.run(Job::Cdef, bands)?;
        }
        let lr_items = fs.num_planes.min(3) * stripes(fs);
        if h.frame_width == h.upscaled_width {
            if !h.uses_lr {
                // Nothing reads the planes after this: they are the output, cropped.
                let planes = if on {
                    std::mem::take(&mut *write_lock(&self.cdef))
                } else {
                    let mut curr = write_lock(&self.curr);
                    let mut v = self.ledger.planes(curr.len())?;
                    v.append(&mut curr);
                    v
                };
                return Ok(crop_planes(fs, planes));
            }
            // No superres: loop restoration reads `CdefFrame` and `CurrFrame` as they are.
            *lock(&self.out) = exact_planes(fs, Some(read_lock(self.cdef_src()).as_slice()))?;
            team.run(Job::Lr, lr_items)?;
            return Ok(std::mem::take(&mut *lock(&self.out)));
        }
        let row_bands = fs.num_planes * fs.frame_height.div_ceil(64);
        *write_lock(&self.up_cdef) = exact_planes(fs, None)?;
        team.run(Job::UpCdef, row_bands)?;
        write_lock(&self.cdef).clear();
        if !h.uses_lr {
            return Ok(std::mem::take(&mut *write_lock(&self.up_cdef)));
        }
        *write_lock(&self.up_curr) = exact_planes(fs, None)?;
        team.run(Job::UpCurr, row_bands)?;
        *lock(&self.out) = exact_planes(fs, Some(read_lock(&self.up_cdef).as_slice()))?;
        team.run(Job::Lr, lr_items)?;
        Ok(std::mem::take(&mut *lock(&self.out)))
    }

    /// `CdefFrame`: `cdef`, or `CurrFrame` itself when CDEF did not run (`cdef` is empty).
    fn cdef_src(&self) -> &RwLock<Vec<WorkPlane>> {
        if read_lock(&self.cdef).is_empty() {
            &self.curr
        } else {
            &self.cdef
        }
    }

    /// Item `i` of stage `job`:
    /// - `Tile`: tile `i` of `tiles`.
    /// - `LfRows`: the vertical edges of plane `i / bands`, row band `i % bands` (16 mode info
    ///   rows; the last band runs to the plane end).
    /// - `LfCols`: the horizontal edges of plane `i / strips`, column strip `i % strips`.
    /// - `Cdef`: row band `i` of every plane.
    /// - `UpCdef`, `UpCurr`: plane `i / bands`, 64-row band `i % bands` of the plane.
    /// - `Lr`: plane `i / stripes`, stripe `i % stripes`.
    ///
    /// An index past the bands of its plane does nothing.
    fn item(&self, job: Job, i: usize) -> Result<(), Error> {
        match job {
            Job::Tile => self.tile(i),
            Job::LfRows => self.lf_rows(i),
            Job::LfCols => self.lf_cols(i),
            Job::Cdef => self.cdef_band(i),
            Job::UpCdef => self.upscale_band(self.cdef_src(), &self.up_cdef, i),
            Job::UpCurr => self.upscale_band(&self.curr, &self.up_curr, i),
            Job::Lr => self.lr_band(i),
        }
    }

    /// The frame state after the tile stage.
    fn state(&self) -> Result<&FrameState, Error> {
        self.fs
            .get()
            .ok_or(Error::Invalid("frame filters before the tiles"))
    }

    /// Column strips of the horizontal edges: one per thread, whole 16-unit columns each.
    fn strips(&self, fs: &FrameState) -> usize {
        self.threads.min(fs.mi_cols.div_ceil(16)).max(1)
    }

    fn tile(&self, i: usize) -> Result<(), Error> {
        let (h, seq) = (self.h, self.seq);
        let t = self
            .tiles
            .get(i)
            .ok_or(Error::Invalid("tile index out of range"))?;
        let tile_cols = h.tile_info.tile_cols.max(1);
        let (row, col) = (t.tile_num / tile_cols, t.tile_num % tile_cols);
        let mut local = FrameState::new_tile(h, seq, self.ledger, row, col)?;
        local.prev_segment_ids = self.prev_segment_ids.clone();
        share_refs(&mut local, self.refs);
        local.motion_field = self.motion_field.clone();
        decode_tile(
            &mut local,
            &self.frame_cdf,
            self.data,
            t,
            0,
            0,
            h,
            seq,
            self.cancel,
        )?;
        let sb_size = if seq.use_128x128_superblock { 128 } else { 64 };
        if let Some(fs) = lock(&self.tiles_fs).as_mut() {
            fs.merge_tile(&local, sb_size);
            let exit = local.tile_scratch.as_ref().map(|s| &*s.cdf);
            save_end_cdfs(&mut fs.saved, exit, h, t.tile_num);
        }
        Ok(())
    }

    /// Vertical edges of one row band: each edge filters samples of its own rows only.
    fn lf_rows(&self, i: usize) -> Result<(), Error> {
        let fs = self.state()?;
        let bands = fs.mi_rows.div_ceil(16).max(1);
        let (plane, b) = (i / bands, i % bands);
        if plane >= fs.num_planes || !lf_plane_on(self.h, plane) {
            return Ok(());
        }
        let (_, sy) = subsampling(fs, plane);
        let (mut buf, y0, y1) = {
            let curr = read_lock(&self.curr);
            let p = curr.get(plane).ok_or(Error::Invalid("plane missing"))?;
            let (y0, y1) = band_rows(b, bands, sy, p.height);
            let buf = WorkPlane::copy_of(
                rows_of(p, y0, y1)?,
                p.stride,
                p.stride,
                y1 - y0,
                self.ledger,
            )?;
            (buf, y0, y1)
        };
        let rows = 16 * b..(16 * b + 16).min(fs.mi_rows);
        let mut v = View {
            stride: buf.stride,
            px: buf.px.as_mut_slice(),
            x0: 0,
            y0,
        };
        loop_filter_rows(
            fs,
            self.h,
            plane,
            0,
            rows,
            0..fs.mi_cols,
            &mut v,
            self.cancel,
        )?;
        let mut curr = write_lock(&self.curr);
        let p = curr.get_mut(plane).ok_or(Error::Invalid("plane missing"))?;
        rows_of_mut(p, y0, y1)?.copy_from_slice(&buf.px);
        Ok(())
    }

    /// Horizontal edges of one column strip: each edge filters samples of its own columns only.
    fn lf_cols(&self, i: usize) -> Result<(), Error> {
        let fs = self.state()?;
        let strips = self.strips(fs);
        let (plane, s) = (i / strips, i % strips);
        if plane >= fs.num_planes || !lf_plane_on(self.h, plane) {
            return Ok(());
        }
        let (sx, _) = subsampling(fs, plane);
        // Strip `s` has the mode info columns of units `units * s / strips` up to the next
        // strip's, 16 columns a unit; the last strip runs to the plane end.
        let units = fs.mi_cols.div_ceil(16);
        let c0 = 16 * (s * units / strips);
        let c1 = (16 * ((s + 1) * units / strips)).min(fs.mi_cols);
        if c0 >= c1 {
            return Ok(());
        }
        let (mut buf, x0, x1, height) = {
            let curr = read_lock(&self.curr);
            let p = curr.get(plane).ok_or(Error::Invalid("plane missing"))?;
            let x0 = ((c0 * MI_SIZE) >> sx).min(p.stride);
            let x1 = if s + 1 == strips {
                p.stride
            } else {
                ((c1 * MI_SIZE) >> sx).clamp(x0, p.stride)
            };
            let src = p.px.get(x0..).unwrap_or_default();
            let buf = WorkPlane::copy_of(src, p.stride, x1 - x0, p.height, self.ledger)?;
            (buf, x0, x1, p.height)
        };
        let mut v = View {
            stride: buf.stride,
            px: buf.px.as_mut_slice(),
            x0,
            y0: 0,
        };
        loop_filter_rows(
            fs,
            self.h,
            plane,
            1,
            0..fs.mi_rows,
            c0..c1,
            &mut v,
            self.cancel,
        )?;
        let mut curr = write_lock(&self.curr);
        let p = curr.get_mut(plane).ok_or(Error::Invalid("plane missing"))?;
        let w = x1 - x0;
        for y in 0..height {
            let start = y * p.stride;
            p.px.get_mut(start + x0..start + x1)
                .ok_or(Error::Invalid("plane smaller than its size"))?
                .copy_from_slice(&buf.px[y * w..(y + 1) * w]);
        }
        Ok(())
    }

    /// CDEF of one row band of 8x8 blocks, every plane: reads `CurrFrame` (also outside the
    /// band), writes the band's rows of `CdefFrame`.
    fn cdef_band(&self, b: usize) -> Result<(), Error> {
        let fs = self.state()?;
        let (h, seq) = (self.h, self.seq);
        let bands = fs.mi_rows.div_ceil(16).max(1);
        let curr = read_lock(&self.curr);
        // `CdefFrame` has a plane per `CurrFrame` plane, same sizes.
        let num_planes = usize::from(seq.num_planes).min(curr.len());
        let mut bufs = Vec::with_capacity(num_planes);
        for (plane, p) in curr.iter().enumerate().take(num_planes) {
            let (_, sy) = subsampling(fs, plane);
            let (y0, y1) = band_rows(b, bands, sy, p.height);
            // The band starts as the copy of `CurrFrame` that unfiltered blocks keep.
            let buf = WorkPlane::copy_of(
                rows_of(p, y0, y1)?,
                p.stride,
                p.stride,
                y1 - y0,
                self.ledger,
            )?;
            bufs.push((buf, y0, y1));
        }
        {
            let mut views: Vec<View<'_>> = bufs
                .iter_mut()
                .map(|(buf, y0, _)| View {
                    stride: buf.stride,
                    px: buf.px.as_mut_slice(),
                    x0: 0,
                    y0: *y0,
                })
                .collect();
            let rows = 16 * b..(16 * b + 16).min(fs.mi_rows);
            cdef_rows(fs, &curr, seq, h, rows, &mut views, self.cancel)?;
        }
        drop(curr);
        let mut out = write_lock(&self.cdef);
        for (plane, (buf, y0, y1)) in bufs.iter().enumerate() {
            let p = out.get_mut(plane).ok_or(Error::Invalid("plane missing"))?;
            rows_of_mut(p, *y0, *y1)?.copy_from_slice(&buf.px);
        }
        Ok(())
    }

    /// Superres of one 64-row band of one plane, from `src` into the exact-size planes `dst`.
    fn upscale_band(
        &self,
        src: &RwLock<Vec<WorkPlane>>,
        dst: &RwLock<Vec<WorkPlane>>,
        i: usize,
    ) -> Result<(), Error> {
        let fs = self.state()?;
        let bands = fs.frame_height.div_ceil(64).max(1);
        let (plane, b) = (i / bands, i % bands);
        let input = read_lock(src);
        // `dst` has `num_planes` planes of `exact_size`.
        if plane >= fs.num_planes.min(input.len()) {
            return Ok(());
        }
        let (w, ht) = exact_size(fs, plane);
        let (y0, y1) = ((64 * b).min(ht), (64 * b + 64).min(ht));
        if y0 == y1 {
            return Ok(());
        }
        let mut buf = WorkPlane::new(w, y1 - y0, self.ledger)?;
        let mut v = View {
            stride: w,
            px: buf.px.as_mut_slice(),
            x0: 0,
            y0,
        };
        let (seq, h) = (self.seq, self.h);
        upscale_rows(
            &input[plane],
            plane,
            seq,
            h,
            (w, ht),
            y0..y1,
            &mut v,
            self.cancel,
        )?;
        drop(input);
        let mut out = write_lock(dst);
        let p = out.get_mut(plane).ok_or(Error::Invalid("plane missing"))?;
        rows_of_mut(p, y0, y1)?.copy_from_slice(&buf.px);
        Ok(())
    }

    /// Loop restoration of one stripe of one plane: reads `UpscaledCdefFrame` and
    /// `UpscaledCurrFrame` (also outside the stripe), writes the stripe's rows of `LrFrame`.
    fn lr_band(&self, i: usize) -> Result<(), Error> {
        check_cancel(self.cancel)?;
        let fs = self.state()?;
        let ns = stripes(fs);
        let (plane, n) = (i / ns, i % ns);
        // Without superres the upscaled frames are `CdefFrame` and `CurrFrame` themselves.
        let (cdef, curr) = if self.h.frame_width != self.h.upscaled_width {
            (read_lock(&self.up_cdef), read_lock(&self.up_curr))
        } else {
            (read_lock(self.cdef_src()), read_lock(&self.curr))
        };
        // `LrFrame` has `num_planes` planes of `exact_size`.
        if plane >= fs.num_planes.min(3).min(cdef.len()).min(curr.len()) {
            return Ok(());
        }
        let (w, ht) = exact_size(fs, plane);
        let (c, u) = (&cdef[plane], &curr[plane]);
        let Some(g) = lr_plane(fs, self.seq, self.h, plane, [c, u], (w, ht)) else {
            return Ok(());
        };
        let Some((y0, y1)) = g.stripe_rows(n) else {
            return Ok(());
        };
        // `LrFrame` starts as `UpscaledCdefFrame`, and only this item writes the stripe's rows.
        let mut buf = {
            let out = lock(&self.out);
            let p = out.get(plane).ok_or(Error::Invalid("plane missing"))?;
            WorkPlane::copy_of(rows_of(p, y0, y1 + 1)?, w, w, y1 + 1 - y0, self.ledger)?
        };
        let mut v = View {
            stride: w,
            px: buf.px.as_mut_slice(),
            x0: 0,
            y0,
        };
        let mut scratch = LrScratch::new(self.ledger)?;
        lr_stripe(fs, self.seq, &g, n, c, u, &mut v, &mut scratch);
        drop((cdef, curr));
        let mut out = lock(&self.out);
        let p = out.get_mut(plane).ok_or(Error::Invalid("plane missing"))?;
        rows_of_mut(p, y0, y1 + 1)?.copy_from_slice(&buf.px);
        Ok(())
    }
}

/// Loop restoration stripes of a frame's planes, at most (64 luma rows each, offset by 8).
fn stripes(fs: &FrameState) -> usize {
    fs.frame_height.div_ceil(64) + 1
}

/// `(subsampling_x, subsampling_y)` of plane `plane`.
pub(crate) fn subsampling(fs: &FrameState, plane: usize) -> (usize, usize) {
    if plane == 0 {
        (0, 0)
    } else {
        (fs.subsampling_x, fs.subsampling_y)
    }
}

/// The plane rows `y0..y1` of row band `b` of `bands` (16 mode info rows, 64 luma rows, each):
/// the last band runs to the plane end, `height` rows.
pub(crate) fn band_rows(b: usize, bands: usize, sy: usize, height: usize) -> (usize, usize) {
    let y0 = ((64 * b) >> sy).min(height);
    let y1 = if b + 1 >= bands {
        height
    } else {
        ((64 * (b + 1)) >> sy).min(height)
    };
    (y0, y1.max(y0))
}

/// The samples of rows `y0..y1` of `p`.
fn rows_of(p: &WorkPlane, y0: usize, y1: usize) -> Result<&[u16], Error> {
    p.px.get(y0 * p.stride..y1 * p.stride)
        .ok_or(Error::Invalid("plane smaller than its size"))
}

/// The samples of rows `y0..y1` of `p`, to write.
fn rows_of_mut(p: &mut WorkPlane, y0: usize, y1: usize) -> Result<&mut [u16], Error> {
    p.px.get_mut(y0 * p.stride..y1 * p.stride)
        .ok_or(Error::Invalid("plane smaller than its size"))
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn read_lock<T>(l: &RwLock<T>) -> RwLockReadGuard<'_, T> {
    l.read().unwrap_or_else(|e| e.into_inner())
}

fn write_lock<T>(l: &RwLock<T>) -> RwLockWriteGuard<'_, T> {
    l.write().unwrap_or_else(|e| e.into_inner())
}

/// The size of plane `plane` of `LrFrame`: `UpscaledWidth` x `FrameHeight`, chroma
/// `(size + ss) >> ss`.
fn exact_size(fs: &FrameState, plane: usize) -> (usize, usize) {
    let (sx, sy) = subsampling(fs, plane);
    ((fs.upscaled_width + sx) >> sx, (fs.frame_height + sy) >> sy)
}

/// Output planes of exactly `UpscaledWidth` x `FrameHeight` (chroma `(size + ss) >> ss`), each a
/// copy of the top left of the matching plane of `src` when given.
fn exact_planes(fs: &FrameState, src: Option<&[WorkPlane]>) -> Result<Vec<WorkPlane>, Error> {
    let mut out = fs.ledger.planes(fs.num_planes)?;
    for i in 0..fs.num_planes {
        let (w, ht) = exact_size(fs, i);
        let p = match src.and_then(|s| s.get(i)) {
            Some(s) => WorkPlane::copy_of(&s.px, s.stride, w, ht, &fs.ledger)?,
            None => WorkPlane::new(w, ht, &fs.ledger)?,
        };
        out.push(p);
    }
    Ok(out)
}

/// `planes` as output planes of exactly `UpscaledWidth` x `FrameHeight` (chroma `(size + ss) >>
/// ss`) without copying: the same buffers with the size cropped and the stride kept (the output
/// reads rows with the stride, see `row_of`).
fn crop_planes(fs: &FrameState, mut planes: Vec<WorkPlane>) -> Vec<WorkPlane> {
    for (i, p) in planes.iter_mut().enumerate() {
        let (w, ht) = exact_size(fs, i);
        p.width = p.width.min(w);
        p.height = p.height.min(ht);
    }
    planes
}

/// `Err(Cancelled)` once the flag is set. The wrapup filters and film grain check it per row band.
pub(crate) fn check_cancel(cancel: &AtomicBool) -> Result<(), Error> {
    if cancel.load(Ordering::Relaxed) {
        return Err(Error::Cancelled);
    }
    Ok(())
}

/// The frame wrapup of spec 7.4 after the last tile: deblocking (7.14), CDEF (7.15), superres
/// (7.16) on the CDEF output and, for loop restoration, on the deblocked frame, then loop
/// restoration (7.17). Returns `LrFrame`.
fn wrapup(
    fs: &mut FrameState,
    seq: &SequenceHeader,
    h: &FrameHeader,
    cancel: &AtomicBool,
) -> Result<Vec<WorkPlane>, Error> {
    loop_filter_frame(fs, seq, h, cancel)?;
    // With CDEF off `CdefFrame` is `CurrFrame` itself (`cdef_on` reads `out` only for its
    // strides and sizes, the same as `curr`'s), so no copy is made.
    let cdef = if cdef_on(fs, &fs.curr_frame, seq, h, &fs.curr_frame) {
        Some(cdef_alloc(fs, seq, h, cancel)?)
    } else {
        None
    };
    let cdef_ref = cdef.as_deref().unwrap_or(&fs.curr_frame);
    if h.frame_width == h.upscaled_width {
        if !h.uses_lr {
            // Nothing reads the planes after this: they are the output, cropped.
            let planes = match cdef {
                Some(c) => c,
                None => {
                    // Into a pooled list, so the next frame's `CurrFrame` list needs no allocation.
                    let mut v = fs.ledger.planes(fs.curr_frame.len())?;
                    v.append(&mut fs.curr_frame);
                    v
                }
            };
            return Ok(crop_planes(fs, planes));
        }
        // No superres: `UpscaledCdefFrame` and `UpscaledCurrFrame` are `CdefFrame` and
        // `CurrFrame`, which loop restoration reads as they are.
        let mut out = exact_planes(fs, Some(cdef_ref))?;
        lr_frame(fs, seq, h, cdef_ref, &fs.curr_frame, &mut out, cancel)?;
        if let Some(c) = cdef {
            fs.ledger.put_planes(c);
        }
        return Ok(out);
    }
    let mut up_cdef = exact_planes(fs, None)?;
    upscale(cdef_ref, fs, seq, h, &mut up_cdef, cancel)?;
    if let Some(c) = cdef {
        fs.ledger.put_planes(c);
    }
    if !h.uses_lr {
        return Ok(up_cdef);
    }
    let mut up_curr = exact_planes(fs, None)?;
    upscale(&fs.curr_frame, fs, seq, h, &mut up_curr, cancel)?;
    let mut out = exact_planes(fs, Some(up_cdef.as_slice()))?;
    lr_frame(fs, seq, h, &up_cdef, &up_curr, &mut out, cancel)?;
    fs.ledger.put_planes(up_cdef);
    fs.ledger.put_planes(up_curr);
    Ok(out)
}

/// The first `width` samples of row `row` of a plane.
fn row_of(p: &WorkPlane, row: usize, width: usize) -> Result<&[u16], Error> {
    let start = row * p.stride;
    p.px.get(start..start + width)
        .ok_or(Error::Invalid("plane smaller than its size"))
}

/// The header facts of a frame for [`probe`](crate::probe).
fn frame_info(s: &Shown, h: &FrameHeader, mono_chrome: bool) -> FrameInfo {
    FrameInfo {
        frame_type: s.frame_type,
        show_frame: h.show_frame,
        show_existing_frame: h.show_existing_frame,
        width: s.width,
        height: s.height,
        frame_width: s.frame_width,
        render_width: s.render_width,
        render_height: s.render_height,
        bit_depth: s.bit_depth,
        mono_chrome,
        subsampling_x: s.subsampling_x != 0,
        subsampling_y: s.subsampling_y != 0,
        temporal_id: h.temporal_id,
        spatial_id: h.spatial_id,
    }
}

/// The payload of a reduced still picture sequence header (64x32, 8-bit 4:2:0, CDEF and loop
/// restoration on), for [`wrapup_frame`] (`seq::tests::still_sequence_header` writes the same).
#[cfg(any(test, feature = "fuzzing"))]
const STILL_SEQUENCE_HEADER: [u8; 6] = [0x19, 0x1d, 0x8f, 0xcf, 0xb6, 0x01];

/// A frame whose tiles are done, drawn from `data`, through [`decode_frame`] with `threads`
/// threads and `max_alloc`; the ledger is returned to read its peak. `data[ 0 ]` picks the
/// format (4:2:0, 4:2:2, 4:4:4, mono), `data[ 1 ]` the bit depth (8, 10, 12), `data[ 2 ]`
/// superres off or on; a hash of all of `data` seeds the rest: the size (up to 200x200), loop
/// filter, CDEF and loop restoration parameters, the mode info and the `CurrFrame` samples
/// (8x8 blocks of a level plus noise, so the filters have edges to work on). The mode info and
/// transform sizes are random but laid out as a decode lays them out, as the loop filter
/// relies on ([`crate::lf::random_blocks`]); the CDEF indices are random at every position.
#[cfg(any(test, feature = "fuzzing"))]
pub(crate) fn wrapup_frame(
    data: &[u8],
    threads: usize,
    max_alloc: usize,
) -> (Result<FrameState, Error>, Arc<Ledger>) {
    let ledger = Arc::new(Ledger::default());
    let _ = ledger.reset(max_alloc, 0);
    let sel = |i: usize| u64::from(data.get(i).copied().unwrap_or(0));
    let mut x = data.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
    }) | 1;
    // A value in 0..n.
    let mut next = move |n: u64| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x % n
    };
    let Ok(mut seq) = SequenceHeader::parse(&STILL_SEQUENCE_HEADER, 0) else {
        return (Err(Error::Invalid("sequence header")), ledger);
    };
    seq.bit_depth = [8, 10, 12][(sel(1) % 3) as usize];
    (
        seq.mono_chrome,
        seq.num_planes,
        seq.subsampling_x,
        seq.subsampling_y,
    ) = match sel(0) % 4 {
        0 => (false, 3, 1, 1),
        1 => (false, 3, 1, 0),
        2 => (false, 3, 0, 0),
        _ => (true, 1, 1, 1),
    };
    seq.enable_superres = true;
    seq.enable_cdef = next(8) != 0;
    let upscaled = 16 + next(185) as u32;
    let height = 8 + next(193) as u32;
    let denom = if sel(2) % 2 == 1 {
        9 + next(8) as u32
    } else {
        8
    };
    let width = (upscaled * 8 + denom / 2) / denom;
    let mut h = FrameHeader {
        frame_width: width,
        frame_height: height,
        upscaled_width: upscaled,
        use_superres: denom != 8,
        superres_denom: denom,
        mi_cols: 2 * ((width + 7) >> 3),
        mi_rows: 2 * ((height + 7) >> 3),
        loop_filter_sharpness: next(8) as u8,
        loop_filter_delta_enabled: next(2) == 1,
        delta_lf_present: next(2) == 1,
        delta_lf_multi: next(2) == 1,
        cdef_damping: 3 + next(4) as u8,
        cdef_bits: 3,
        ..FrameHeader::default()
    };
    for l in h.loop_filter_level.iter_mut() {
        *l = next(64) as u8;
    }
    for d in h.loop_filter_ref_deltas.iter_mut() {
        *d = next(127) as i8 - 63;
    }
    for i in 0..8 {
        h.cdef_y_pri_strength[i] = next(16) as u8;
        h.cdef_y_sec_strength[i] = [0, 1, 2, 4][next(4) as usize];
        h.cdef_uv_pri_strength[i] = next(16) as u8;
        h.cdef_uv_sec_strength[i] = [0, 1, 2, 4][next(4) as usize];
    }
    let lr_size = [64u16, 128, 256][next(3) as usize];
    let uv_shift = if seq.subsampling_x == 1 && seq.subsampling_y == 1 {
        next(2) as u16
    } else {
        0
    };
    for plane in 0..usize::from(seq.num_planes) {
        h.frame_restoration_type[plane] = next(4) as u8;
        h.loop_restoration_size[plane] = if plane == 0 {
            lr_size
        } else {
            lr_size >> uv_shift
        };
    }
    h.uses_lr = h.frame_restoration_type.iter().any(|&t| t != RESTORE_NONE);
    let mut fs = match FrameState::new(&h, &seq, &ledger) {
        Ok(fs) => fs,
        Err(e) => return (Err(e), ledger),
    };
    crate::lf::random_blocks(&mut fs, h.delta_lf_present, &mut next);
    for i in 0..fs.mi_rows * fs.mi_cols {
        fs.cdef_idx[i] = next(9) as i8 - 1;
    }
    for plane in 0..3 {
        for u in 0..fs.lr_type[plane].len() {
            fs.lr_type[plane][u] = next(3) as u8;
            for pass in 0..2 {
                fs.lr_wiener[plane][u][pass] =
                    [next(16) as i8 - 5, next(32) as i8 - 23, next(64) as i8 - 17];
            }
            fs.lr_sgr_set[plane][u] = next(16) as u8;
            fs.lr_sgr_xqd[plane][u] = [next(128) as i8 - 96, next(128) as i8 - 32];
        }
    }
    let max = (1u64 << seq.bit_depth) - 1;
    let noise = 4u64 << (seq.bit_depth - 8);
    for p in fs.curr_frame.iter_mut() {
        let mut levels = vec![0u64; p.width.div_ceil(8)];
        for y in 0..p.height {
            if y.is_multiple_of(8) {
                levels.iter_mut().for_each(|l| *l = next(max + 1));
            }
            for (x, v) in p.px[y * p.stride..y * p.stride + p.width]
                .iter_mut()
                .enumerate()
            {
                *v = (levels[x / 8] + next(noise)).min(max) as u16;
            }
        }
    }
    let r = decode_frame(
        fs,
        &ledger,
        threads,
        &h,
        &seq,
        None,
        &[],
        &[],
        &AtomicBool::new(false),
    );
    (r, ledger)
}

/// [`wrapup_frame`] of `data` with each of `threads` against one thread: the same error, or
/// the same `LrFrame` and loop filtered `CurrFrame`.
#[cfg(any(test, feature = "fuzzing"))]
pub(crate) fn check_threads(data: &[u8], threads: &[usize]) {
    let (serial, _) = wrapup_frame(data, 1, 64 << 20);
    for &t in threads {
        let (par, _) = wrapup_frame(data, t, 64 << 20);
        match (&serial, &par) {
            (Ok(a), Ok(b)) => {
                for (p, q) in [(&a.lr_frame, &b.lr_frame), (&a.curr_frame, &b.curr_frame)] {
                    assert_eq!(p.len(), q.len());
                    for (pp, qq) in p.iter().zip(q.iter()) {
                        assert!(pp.px == qq.px, "{t} threads differ from 1");
                    }
                }
            }
            _ => assert_eq!(serial.as_ref().err(), par.as_ref().err()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::facts::tests::{encode_flat, inter_frame, show_existing, video_seq};
    use crate::header::tests::still_frame_header;
    use crate::seq::tests::{BitWriter, still_sequence_header};
    use crate::{decode, probe};

    /// An OBU with a one byte size field.
    fn obu(obu_type: u8, payload: &[u8]) -> Vec<u8> {
        let mut v = vec![(obu_type << 3) | 2, payload.len() as u8];
        v.extend_from_slice(payload);
        v
    }

    fn frame_obu_payload() -> Vec<u8> {
        let mut w = BitWriter::default();
        still_frame_header(&mut w);
        w.align();
        let mut payload = w.bytes;
        payload.extend_from_slice(&[1, 2, 3, 4]); // the tile data
        payload
    }

    /// Temporal delimiter, sequence header and one key frame (64x32), low-overhead format.
    fn still_obus() -> Vec<Vec<u8>> {
        vec![
            obu(OBU_TEMPORAL_DELIMITER, &[]),
            obu(OBU_SEQUENCE_HEADER, &still_sequence_header()),
            obu(OBU_FRAME, &frame_obu_payload()),
        ]
    }

    fn cancel() -> AtomicBool {
        AtomicBool::new(false)
    }

    #[test]
    fn probe_reads_the_headers() {
        let data: Vec<u8> = still_obus().concat();
        let p = probe(&data, Format::Section5, &Limits::default()).unwrap();
        assert_eq!(p.stopped, None);
        assert_eq!(p.frames.len(), 1);
        let f = &p.frames[0];
        assert_eq!(f.frame_type, KEY_FRAME);
        assert!(f.show_frame && !f.show_existing_frame);
        assert_eq!((f.width, f.height, f.frame_width), (64, 32, 64));
        assert_eq!((f.render_width, f.render_height), (64, 32));
        assert_eq!(f.bit_depth, 8);
        assert!(!f.mono_chrome && f.subsampling_x && f.subsampling_y);
    }

    #[test]
    fn probe_reads_annex_b_the_same() {
        let obus = still_obus();
        let mut frame_unit = Vec::new();
        for o in &obus {
            frame_unit.push(o.len() as u8); // obu_length
            frame_unit.extend_from_slice(o);
        }
        let mut stream = vec![(1 + frame_unit.len()) as u8, frame_unit.len() as u8];
        stream.extend_from_slice(&frame_unit);
        let p = probe(&stream, Format::AnnexB, &Limits::default()).unwrap();
        assert_eq!(p.stopped, None);
        assert_eq!(p.frames.len(), 1);
        assert_eq!(p.frames[0].width, 64);
    }

    #[test]
    fn size_limits_apply_before_allocation() {
        let data: Vec<u8> = still_obus().concat();
        let narrow = Limits {
            max_width: 32,
            ..Limits::default()
        };
        let p = probe(&data, Format::Section5, &narrow).unwrap();
        assert_eq!(p.stopped, Some(Error::WidthLimit));
        assert!(p.frames.is_empty());
        let flat = Limits {
            max_height: 16,
            ..Limits::default()
        };
        assert_eq!(
            probe(&data, Format::Section5, &flat).unwrap().stopped,
            Some(Error::HeightLimit)
        );
        let small = Limits {
            max_pixels: 64 * 31,
            ..Limits::default()
        };
        assert_eq!(
            probe(&data, Format::Section5, &small).unwrap().stopped,
            Some(Error::PixelLimit)
        );
    }

    #[test]
    fn frame_buffers_are_charged_to_max_alloc() {
        let data: Vec<u8> = still_obus().concat();
        // The 128x128 luma plane alone is 32 KiB of u16 samples.
        let tiny = Limits {
            max_alloc: 4096,
            ..Limits::default()
        };
        let e = decode(
            &data,
            Format::Section5,
            &Options::default(),
            &tiny,
            &cancel(),
        )
        .unwrap_err();
        assert_eq!(e, Error::AllocLimit);
    }

    #[test]
    fn ledger_peak_stays_within_max_alloc_and_is_released_on_error() {
        let data: Vec<u8> = still_obus().concat();
        for max_alloc in [1024, 4096, 40_000, 100_000, 1 << 20] {
            let mut d = Decoder::new(
                Options::default(),
                Limits {
                    max_alloc,
                    max_threads: 1,
                    ..Limits::default()
                },
            );
            let before = d.ledger.left();
            let r = d.decode_temporal_unit(&data, Format::Section5, &cancel());
            assert!(d.ledger.peak() <= max_alloc as u64);
            if r.is_err() {
                d.take_frames(); // hands out (and releases) the planes of a half-built unit
                assert_eq!(d.ledger.left(), before);
            }
        }
    }

    #[test]
    fn reuse_and_recycle_keep_the_output_and_the_ledger_peak() {
        let data: Vec<u8> = still_obus().concat();
        let one = Limits {
            max_threads: 1,
            ..Limits::default()
        };
        let want = Decoder::new(Options::default(), one).decode_temporal_unit(
            &data,
            Format::Section5,
            &cancel(),
        );
        for max_alloc in [1024, 40_000, 100_000, 150_000, 200_000, 400_000, 1 << 20] {
            let mut d = Decoder::new(Options::default(), Limits { max_alloc, ..one });
            let mut ok = None;
            for _ in 0..3 {
                let r = d.decode_temporal_unit(&data, Format::Section5, &cancel());
                assert!(d.ledger.peak() <= max_alloc as u64);
                // Reuse never makes the same unit fail where it fitted, nor the reverse.
                assert_eq!(*ok.get_or_insert(r.is_ok()), r.is_ok());
                match r {
                    Ok(frames) => {
                        assert_eq!(Ok(&frames), want.as_ref());
                        d.recycle(frames);
                    }
                    Err(_) => {
                        d.take_frames();
                    }
                }
            }
        }
        // The decoder that reuses nothing (the fuzz oracle) gives the same frames.
        let mut fresh = Decoder::new(Options::default(), one);
        fresh.reuse = false;
        for _ in 0..2 {
            let r = fresh.decode_temporal_unit(&data, Format::Section5, &cancel());
            assert_eq!(r.as_ref(), want.as_ref());
        }
    }

    #[test]
    fn cancel_flag_is_honoured() {
        let data: Vec<u8> = still_obus().concat();
        let stop = AtomicBool::new(true);
        let mut d = Decoder::new(Options::default(), Limits::default());
        assert_eq!(
            d.decode_temporal_unit(&data, Format::Section5, &stop),
            Err(Error::Cancelled)
        );
    }

    #[test]
    fn frame_before_sequence_header_is_invalid() {
        let data = [
            obu(OBU_TEMPORAL_DELIMITER, &[]),
            obu(OBU_FRAME, &frame_obu_payload()),
        ]
        .concat();
        let mut d = Decoder::new(Options::default(), Limits::default());
        let e = d
            .decode_temporal_unit(&data, Format::Section5, &cancel())
            .unwrap_err();
        assert_eq!(e.class(), "invalid");
    }

    #[test]
    fn tile_list_obu_is_unsupported() {
        let data = obu(OBU_TILE_LIST, &[0]);
        let mut d = Decoder::new(Options::default(), Limits::default());
        assert_eq!(
            d.decode_temporal_unit(&data, Format::Section5, &cancel()),
            Err(Error::Unsupported("large scale tile"))
        );
    }

    #[test]
    fn metadata_is_bounded_by_the_limit() {
        let m = obu(OBU_METADATA, &[1, 0x03, 0xe8, 0x01, 0x90, 0x80]);
        let mut d = Decoder::new(
            Options::default(),
            Limits {
                max_metadata: 8,
                ..Limits::default()
            },
        );
        assert_eq!(
            d.decode_temporal_unit(&m, Format::Section5, &cancel()),
            Err(Error::MetadataLimit)
        );
        let mut d = Decoder::new(Options::default(), Limits::default());
        assert!(
            d.decode_temporal_unit(&m, Format::Section5, &cancel())
                .unwrap()
                .is_empty()
        );
        assert_eq!(d.metadata.len(), 1);
    }

    // On a shared ledger the kept metadata is booked in it, so many decoders (or many frames of
    // one unit) cannot keep `max_metadata` each on top of `max_alloc`.
    #[test]
    fn shared_ledger_books_the_metadata() {
        let m = obu(OBU_METADATA, &[1, 0x03, 0xe8, 0x01, 0x90, 0x80]);
        let shared = |extra: usize| {
            let ledger = Arc::new(Ledger::default());
            ledger.reset(crate::ledger::SMALL + extra, 0).unwrap();
            ledger
        };
        let ledger = shared(4);
        let mut d = Decoder::with_ledger(Options::default(), Limits::default(), ledger.clone());
        assert_eq!(
            d.decode_temporal_unit(&m, Format::Section5, &cancel()),
            Err(Error::AllocLimit)
        );
        let ledger = shared(1 << 20);
        let mut d = Decoder::with_ledger(Options::default(), Limits::default(), ledger.clone());
        d.decode_temporal_unit(&m, Format::Section5, &cancel())
            .unwrap();
        assert!(ledger.left() < 1 << 20);
        // The next unit drops the kept metadata and gives its bytes back.
        d.decode_temporal_unit(&[], Format::Section5, &cancel())
            .unwrap();
        assert_eq!(ledger.left(), 1 << 20);
    }

    // An AVIF item's decoder is dropped after its one unit: metadata after the last shown frame
    // belongs to no frame, so `decode_unit_booked` gives its booking back.
    #[test]
    fn booked_unit_keeps_no_trailing_metadata_booked() {
        let m = obu(OBU_METADATA, &[1, 0x03, 0xe8, 0x01, 0x90, 0x80]);
        let ledger = Arc::new(Ledger::default());
        ledger.reset(crate::ledger::SMALL + (1 << 20), 0).unwrap();
        let mut d = Decoder::with_ledger(Options::default(), Limits::default(), ledger.clone());
        let (frames, booked) = d
            .decode_unit_booked(&m, Format::Section5, &cancel())
            .unwrap();
        assert!(frames.is_empty());
        ledger.release(booked);
        assert_eq!(ledger.left(), 1 << 20);
    }

    #[test]
    fn padding_and_reserved_obus_are_ignored() {
        let data = [obu(OBU_PADDING, &[1, 2, 3]), obu(9, &[7])].concat();
        let mut d = Decoder::new(Options::default(), Limits::default());
        assert!(
            d.decode_temporal_unit(&data, Format::Section5, &cancel())
                .unwrap()
                .is_empty()
        );
    }

    /// A 192x128 4:2:0 intra frame header with 3 x 2 tiles of 64x64, loop restoration on, and the
    /// bytes of its tiles: pseudo-random data, which the symbol decoder reads as some valid
    /// syntax (or a syntax error, the same for every thread count).
    fn six_tiles(seed: u64) -> (FrameHeader, Vec<u8>, Vec<TileRange>) {
        let h = FrameHeader {
            frame_is_intra: true,
            frame_width: 192,
            frame_height: 128,
            upscaled_width: 192,
            mi_cols: 48,
            mi_rows: 32,
            base_q_idx: 60,
            tx_mode: TX_MODE_SELECT,
            frame_restoration_type: [RESTORE_WIENER, RESTORE_SGRPROJ, RESTORE_SWITCHABLE],
            loop_restoration_size: [64, 32, 32],
            uses_lr: true,
            tile_info: crate::header::TileInfo {
                tile_cols: 3,
                tile_rows: 2,
                mi_col_starts: crate::header::Starts::of(&[0, 16, 32, 48]),
                mi_row_starts: crate::header::Starts::of(&[0, 16, 32]),
                ..Default::default()
            },
            ..FrameHeader::default()
        };
        let mut x = seed | 1;
        let (mut data, mut tiles) = (Vec::new(), Vec::new());
        for tile_num in 0..6 {
            let start = data.len();
            for _ in 0..2000 {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                data.push((x >> 24) as u8);
            }
            tiles.push(TileRange {
                tile_num,
                start,
                end: data.len(),
            });
        }
        (h, data, tiles)
    }

    /// The tiles and the wrapup of a [`six_tiles`] frame with `threads` threads and `max_alloc`;
    /// the ledger is returned to read its peak.
    fn decode_tiles(
        h: &FrameHeader,
        data: &[u8],
        tiles: &[TileRange],
        threads: usize,
        max_alloc: usize,
    ) -> (Result<FrameState, Error>, Arc<Ledger>) {
        let mut seq = SequenceHeader::parse(&still_sequence_header(), 0).unwrap();
        seq.still_picture = false; // a video frame, which saves what an inter frame inherits
        let ledger = Arc::new(Ledger::default());
        ledger.reset(max_alloc, 0).unwrap();
        let fs = match FrameState::new(h, &seq, &ledger) {
            Ok(fs) => fs,
            Err(e) => return (Err(e), ledger),
        };
        let go = cancel();
        let r = decode_frame(fs, &ledger, threads, h, &seq, None, data, tiles, &go);
        (r, ledger)
    }

    /// [`decode_tiles`] of `six_tiles( seed )`.
    fn run_tiles(
        seed: u64,
        threads: usize,
        max_alloc: usize,
    ) -> (Result<FrameState, Error>, Arc<Ledger>) {
        let (h, data, tiles) = six_tiles(seed);
        decode_tiles(&h, &data, &tiles, threads, max_alloc)
    }

    fn assert_same_state(a: &FrameState, b: &FrameState) {
        assert_eq!(a.mi_sizes, b.mi_sizes);
        assert_eq!(a.skips, b.skips);
        assert_eq!(a.is_inters, b.is_inters);
        assert_eq!(a.segment_ids, b.segment_ids);
        assert_eq!(a.y_modes, b.y_modes);
        assert_eq!(a.uv_modes, b.uv_modes);
        assert_eq!(a.ref_frames0, b.ref_frames0);
        assert_eq!(a.ref_frames1, b.ref_frames1);
        assert_eq!(a.mvs, b.mvs);
        assert_eq!(a.tx_sizes, b.tx_sizes);
        assert_eq!(a.inter_tx_sizes, b.inter_tx_sizes);
        assert_eq!(a.tx_types, b.tx_types);
        assert_eq!(a.interp_filters, b.interp_filters);
        assert_eq!(a.comp_group_idxs, b.comp_group_idxs);
        assert_eq!(a.compound_idxs, b.compound_idxs);
        assert_eq!(a.skip_modes, b.skip_modes);
        assert_eq!(a.palette_sizes, b.palette_sizes);
        assert_eq!(a.delta_lfs, b.delta_lfs);
        assert_eq!(a.loopfilter_tx_sizes, b.loopfilter_tx_sizes);
        assert_eq!(a.cdef_idx, b.cdef_idx);
        assert_eq!(a.lr_type, b.lr_type);
        assert_eq!(a.lr_wiener, b.lr_wiener);
        assert_eq!(a.lr_sgr_set, b.lr_sgr_set);
        assert_eq!(a.lr_sgr_xqd, b.lr_sgr_xqd);
        assert_eq!(a.tile_exits, b.tile_exits);
        let cdfs = |s: &FrameState| s.saved.cdfs.as_ref().map(|c| c.v.values());
        assert!(cdfs(a) == cdfs(b));
        let map = |s: &FrameState| s.saved.segment_ids.as_ref().map(|m| m.v.clone());
        assert_eq!(map(a), map(b));
        let field = |s: &FrameState| {
            let f = s.saved.mv_field.as_ref().map(|f| &f.v);
            f.map(|f| (f.ref_frames.clone(), f.mvs.clone()))
        };
        assert_eq!(field(a), field(b));
        for (x, y) in [(&a.curr_frame, &b.curr_frame), (&a.lr_frame, &b.lr_frame)] {
            assert_eq!(x.len(), y.len());
            for (p, q) in x.iter().zip(y) {
                assert_eq!(p.px, q.px);
            }
        }
    }

    /// Decoded tiles keep the invariant that the loop filter's segment walk rests on (the
    /// `lf` module doc): every transform block is whole, with the mode info of one block.
    #[test]
    fn decoded_transform_blocks_are_whole() {
        let mut decoded = 0;
        for seed in 1..=6 {
            if let (Ok(fs), _) = run_tiles(seed, 1, 64 << 20) {
                crate::lf::tests::assert_transform_blocks_whole(&fs);
                decoded += 1;
            }
        }
        assert!(decoded > 0);
    }

    #[test]
    fn tiles_decode_the_same_for_every_thread_count() {
        let mut decoded = 0;
        for seed in 1..=6 {
            let (serial, _) = run_tiles(seed, 1, 64 << 20);
            for threads in [2, 3, 6, 8] {
                let (par, ledger) = run_tiles(seed, threads, 64 << 20);
                match (&serial, &par) {
                    (Ok(a), Ok(b)) => assert_same_state(a, b),
                    (Err(a), Err(b)) => assert_eq!(a, b),
                    _ => panic!("serial and {threads} threads differ in Ok or Err"),
                }
                assert!(ledger.peak() <= 64 << 20);
                drop(par);
                assert_eq!(ledger.left(), (64 << 20) - crate::ledger::SMALL);
            }
            decoded += usize::from(serial.is_ok());
        }
        // Most random tile data is valid syntax; this guards against a test that compares nothing.
        assert!(decoded > 0);
    }

    /// The sequence header of [`inter_tiles`]: order hints of 7 bits and every inter tool the
    /// syntax reads.
    fn inter_sequence_header() -> SequenceHeader {
        let mut seq = SequenceHeader::parse(&still_sequence_header(), 0).unwrap();
        seq.still_picture = false;
        seq.enable_order_hint = true;
        seq.order_hint_bits = 7;
        seq.enable_interintra_compound = true;
        seq.enable_masked_compound = true;
        seq.enable_dual_filter = true;
        seq.enable_jnt_comp = true;
        seq
    }

    /// The planes of a 4:2:0 reference of `w x h` luma samples, with a pattern that differs from
    /// one sample to the next and from plane to plane.
    fn ref_planes(w: usize, h: usize, ledger: &Arc<Ledger>) -> Vec<WorkPlane> {
        (0..3)
            .map(|p| {
                let (pw, ph) = if p == 0 { (w, h) } else { (w / 2, h / 2) };
                let mut plane = WorkPlane::new(pw, ph, ledger).unwrap();
                for (i, v) in plane.px.iter_mut().enumerate() {
                    *v = (((i % pw) * 7 + (i / pw) * 13 + p * 50) % 256) as u16;
                }
                plane
            })
            .collect()
    }

    /// The header of [`six_tiles`] as an inter frame with `use_ref_frame_mvs`, a temporally
    /// predicted segment map, skip mode, compound references, switchable filters and motion
    /// modes (OBMC and local warp), a global rotation and zoom for `LAST_FRAME` that passes the
    /// shear check, and the CDFs and the segment map of the reference it inherits them from
    /// (slot 0); and its references: frames of the same size, each with a segment map, a motion
    /// field towards its `LAST_FRAME` and the default CDFs, but for `GOLDEN_FRAME`, a frame 1.5
    /// times the size (scaled) without them.
    fn inter_tiles(
        seed: u64,
        ledger: &Arc<Ledger>,
    ) -> (FrameHeader, Vec<u8>, Vec<TileRange>, RefSnapshot) {
        let seq = inter_sequence_header();
        let (mut h, data, tiles) = six_tiles(seed);
        h.frame_is_intra = false;
        h.order_hint = 10;
        h.order_hints = [0, 8, 6, 4, 2, 12, 14, 16];
        h.ref_frame_sign_bias = [false, false, false, false, false, true, true, true];
        h.use_ref_frame_mvs = true;
        h.reference_select = true;
        h.skip_mode_present = true;
        h.skip_mode_frame = [LAST_FRAME, BWDREF_FRAME];
        h.interpolation_filter = SWITCHABLE;
        h.is_motion_mode_switchable = true;
        h.allow_warped_motion = true;
        h.allow_high_precision_mv = true;
        h.gm_type[LAST_FRAME] = ROTZOOM;
        h.gm_params[LAST_FRAME] = [1000, -2000, 65536 + 300, -200, 200, 65536 + 300];
        h.ref_scaled[GOLDEN_FRAME] = true;
        h.segmentation_enabled = true;
        h.segmentation_update_map = true;
        h.segmentation_temporal_update = true;
        h.last_active_seg_id = 7;
        h.primary_ref_frame = 0;
        let mut donor = FrameState::new(&h, &seq, ledger).unwrap();
        let mut cdf = CdfContext::new_boxed();
        init_frame_cdfs(&mut cdf, &h, None).unwrap();
        donor.prepare_saved(&h, &cdf).unwrap();
        let mut saved = std::mem::take(&mut donor.saved);
        let map = Arc::get_mut(saved.segment_ids.as_mut().unwrap()).unwrap();
        for (i, s) in map.v.iter_mut().enumerate() {
            *s = ((i / 3 + i / 144) % 8) as u8;
        }
        let field = &mut saved.mv_field.as_mut().unwrap().v;
        field.ref_frames.fill(LAST_FRAME as i8);
        for (i, mv) in field.mvs.iter_mut().enumerate() {
            *mv = [(i % 9) as i16 * 8 - 32, (i % 7) as i16 * 16 - 48];
        }
        let frame = Arc::new(RefFrame {
            planes: ref_planes(192, 128, ledger),
            saved,
        });
        let golden = Arc::new(RefFrame {
            planes: ref_planes(288, 192, ledger),
            saved: Saved::default(),
        });
        let info = std::array::from_fn(|i| {
            let mut saved_order_hints = [0; TOTAL_REFS_PER_FRAME];
            saved_order_hints[LAST_FRAME] = (h.order_hints[i + LAST_FRAME] + 127) % 128;
            RefInfo {
                ref_mi_rows: h.mi_rows,
                ref_mi_cols: h.mi_cols,
                ref_frame_type: INTER_FRAME,
                saved_order_hints,
                ..RefInfo::default()
            }
        });
        let frames = std::array::from_fn(|i| {
            if i + LAST_FRAME == GOLDEN_FRAME {
                golden.clone()
            } else {
                frame.clone()
            }
        });
        let refs = RefSnapshot { info, frames };
        (h, data, tiles, refs)
    }

    /// Tile origin test of steps 4, 5 and 7 (docs/inter-decode.md, section 4): the inter frame
    /// of [`inter_tiles`] decodes the same at every thread count as on one thread, where every
    /// tile decodes on the frame state: the tile states share the previous segment map, the
    /// motion field and the references, read them at the position in the frame, and predict
    /// the same samples, from the scaled reference, with OBMC and with global warp (local warp:
    /// see the assert).
    #[test]
    fn inter_tiles_decode_the_same_for_every_thread_count() {
        use crate::tables::{BLOCK_HEIGHT, BLOCK_WIDTH};
        let seq = inter_sequence_header();
        let (mut decoded, mut inter, mut segmented, mut scaled) = (0, 0, 0, 0);
        let (mut obmc, mut local, mut global) = (0, 0, 0);
        for seed in 1..=16 {
            let run = |threads: usize| {
                let ledger = Arc::new(Ledger::default());
                ledger.reset(64 << 20, 0).unwrap();
                let (h, data, tiles, refs) = inter_tiles(seed, &ledger);
                let fs = FrameState::new(&h, &seq, &ledger).unwrap();
                let go = cancel();
                decode_frame(
                    fs,
                    &ledger,
                    threads,
                    &h,
                    &seq,
                    Some(&refs),
                    &data,
                    &tiles,
                    &go,
                )
            };
            crate::inter::MOTION_MODES.with(|m| m.set(0));
            let serial = run(1);
            let modes = crate::inter::MOTION_MODES.with(|m| m.get());
            for threads in [2, 3, 6, 8] {
                match (&serial, &run(threads)) {
                    (Ok(a), Ok(b)) => assert_same_state(a, b),
                    (Err(a), Err(b)) => assert_eq!(a, b),
                    _ => panic!("serial and {threads} threads differ in Ok or Err"),
                }
            }
            if let Ok(fs) = &serial {
                decoded += 1;
                inter += fs
                    .ref_frames0
                    .iter()
                    .filter(|&&r| r > INTRA_FRAME as i8)
                    .count();
                // A frame whose blocks took segment ids other than 0.
                segmented += usize::from(fs.segment_ids.iter().any(|&s| s > 0));
                // Frames with a block that predicts from the scaled reference (`GOLDEN_FRAME`),
                // with OBMC or local warp (the `motion_mode` bits of the one-thread decode), or
                // with global warp: a GLOBALMV block of at least 8 x 8 from `LAST_FRAME`, whose
                // ROTZOOM parameters pass the shear check.
                let golden = GOLDEN_FRAME as i8;
                let refs = fs.ref_frames0.iter().zip(&fs.ref_frames1);
                scaled += usize::from(refs.clone().any(|(&a, &b)| a == golden || b == golden));
                obmc += usize::from(modes & (1 << OBMC) != 0);
                local += usize::from(modes & (1 << LOCALWARP) != 0);
                let mut cells = refs.zip(&fs.y_modes).zip(&fs.mi_sizes);
                let warped = cells.any(|(((&a, &b), &y), &s)| {
                    let s = usize::from(s);
                    let last = a == LAST_FRAME as i8 || b == LAST_FRAME as i8;
                    let gmv = y == GLOBALMV as u8 || y == GLOBAL_GLOBALMV as u8;
                    last && gmv && BLOCK_WIDTH[s].min(BLOCK_HEIGHT[s]) >= 8
                });
                global += usize::from(warped);
            }
        }
        // Random tile data is mostly valid syntax; this guards against comparing nothing.
        assert!(decoded > 0 && inter > 0 && segmented > 0 && scaled > 0);
        // Random data does not give a LOCALWARP block with warp samples:
        // intrabc::tests::obmc_and_warp_predict_the_same_at_a_tile_origin covers local warp.
        assert!(obmc > 0 && global > 0, "{obmc} {local} {global}");
    }

    /// The motion field stage (7.9) of a frame without `use_ref_frame_mvs` does nothing: it
    /// reads no reference and leaves the kept field as it is.
    #[test]
    fn motion_field_stage_without_use_ref_frame_mvs_does_nothing() {
        let seq = inter_sequence_header();
        let ledger = Arc::new(Ledger::default());
        ledger.reset(64 << 20, 0).unwrap();
        let (mut h, _, _, _) = inter_tiles(1, &ledger);
        h.use_ref_frame_mvs = false;
        // References without a motion field, which a projection refuses.
        let refs = RefSnapshot {
            info: std::array::from_fn(|_| RefInfo {
                ref_mi_rows: h.mi_rows,
                ref_mi_cols: h.mi_cols,
                ref_frame_type: INTER_FRAME,
                ..RefInfo::default()
            }),
            frames: std::array::from_fn(|_| Arc::default()),
        };
        let mut fs = FrameState::new(&h, &seq, &ledger).unwrap();
        assert_eq!(motion_field(&mut fs, &h, &seq, &refs, &cancel()), Ok(()));
        assert!(fs.motion_field.is_none());
        let kept = Arc::new(crate::frame::Booked::zeroed(7, &ledger).unwrap());
        fs.motion_field = Some(kept.clone());
        assert_eq!(motion_field(&mut fs, &h, &seq, &refs, &cancel()), Ok(()));
        assert!(Arc::ptr_eq(fs.motion_field.as_ref().unwrap(), &kept));
        assert_eq!(kept.v, [[0; 2]; 7]);
        // With use_ref_frame_mvs the same references are refused.
        h.use_ref_frame_mvs = true;
        assert!(matches!(
            motion_field(&mut fs, &h, &seq, &refs, &cancel()),
            Err(Error::Invalid(_))
        ));
    }

    /// What a frame of several tiles leaves booked (its state, without the pool) is the same at
    /// every thread count, so a booking after the frame, such as the output planes, fits or is
    /// refused the same way as at one thread.
    #[test]
    fn a_frame_of_tiles_leaves_the_same_booked_for_every_thread_count() {
        let (serial, one) = run_tiles(1, 1, 64 << 20);
        let serial = serial.unwrap();
        let _ = one.evict();
        for threads in [2, 3, 6] {
            let (par, ledger) = run_tiles(1, threads, 64 << 20);
            let par = par.unwrap();
            let _ = ledger.evict();
            assert_eq!(ledger.left(), one.left(), "{threads} threads");
            drop(par);
        }
        drop(serial);
    }

    #[test]
    fn tile_threads_stay_within_max_alloc() {
        for max_alloc in [1024, 100 << 10, 120 << 10, 400 << 10, 1 << 20] {
            for threads in [1, 2, 3] {
                let (r, ledger) = run_tiles(1, threads, max_alloc);
                assert!(ledger.peak() <= max_alloc as u64);
                assert!(r.is_ok() || r.as_ref().err() != Some(&Error::OutOfMemory));
                drop(r);
                assert_eq!(
                    ledger.left(),
                    max_alloc.saturating_sub(crate::ledger::SMALL)
                );
            }
        }
    }

    /// At every `max_alloc` from too small for the frame to enough, 2, 3 and 6 threads give what
    /// 1 thread gives (the same state, or the same error), every time: a refusal that depends on
    /// how many tile states or bands were booked at once is retried on one thread.
    #[test]
    fn every_max_alloc_gives_the_one_thread_result() {
        let (mut fitted, mut refused) = (0, 0);
        for max_alloc in (crate::ledger::SMALL..1 << 20).step_by(8 << 10) {
            let (want, _) = run_tiles(1, 1, max_alloc);
            let no = matches!(want, Err(Error::AllocLimit));
            fitted += usize::from(!no);
            refused += usize::from(no);
            for _ in 0..3 {
                for threads in [2, 3, 6] {
                    let (got, ledger) = run_tiles(1, threads, max_alloc);
                    assert!(ledger.peak() <= max_alloc as u64);
                    match (&want, &got) {
                        (Ok(a), Ok(b)) => assert_same_state(a, b),
                        (Err(a), Err(b)) => assert_eq!(a, b, "max_alloc {max_alloc}"),
                        _ => panic!(
                            "max_alloc {max_alloc}: {threads} threads give {:?}, 1 thread {:?}",
                            got.as_ref().err(),
                            want.as_ref().err()
                        ),
                    }
                }
            }
        }
        // Both sides of the limit were checked.
        assert!(
            fitted > 0 && refused > 0,
            "{fitted} fitted, {refused} refused"
        );
    }

    #[test]
    fn still_sequence_header_constant_matches_the_writer() {
        assert_eq!(STILL_SEQUENCE_HEADER.as_slice(), still_sequence_header());
    }

    /// Every format (4:2:0, 4:2:2, 4:4:4, mono) and bit depth, superres off and on, with the
    /// loop filter, CDEF and loop restoration drawn per seed: 2, 3 and 8 threads give the
    /// samples of 1 thread.
    #[test]
    fn wrapup_is_the_same_for_every_thread_count() {
        let mut parallel = 0;
        for format in 0..4u8 {
            for depth in 0..3u8 {
                for superres in 0..2u8 {
                    for seed in 0..2u8 {
                        let data = [format, depth, superres, seed];
                        check_threads(&data, &[2, 3, 8]);
                        // Most frames have more than one band: the threaded path did run.
                        let (r, _) = wrapup_frame(&data, 1, 64 << 20);
                        let fs = r.unwrap();
                        parallel += usize::from(team_size(8, &fs, 0) > 1);
                    }
                }
            }
        }
        assert!(parallel > 24);
    }

    #[test]
    fn wrapup_threads_stay_within_max_alloc() {
        // 4:4:4 10-bit with superres: the most buffers.
        let data = [2u8, 1, 1, 5];
        let mut fitted = 0;
        for max_alloc in [1024, 64 << 10, 256 << 10, 512 << 10, 1 << 20, 4 << 20] {
            for threads in [1, 2, 3, 8] {
                let (r, ledger) = wrapup_frame(&data, threads, max_alloc);
                assert!(ledger.peak() <= max_alloc as u64);
                assert!(r.is_ok() || r.as_ref().err() == Some(&Error::AllocLimit));
                fitted += usize::from(r.is_ok());
                drop(r);
                assert_eq!(
                    ledger.left(),
                    max_alloc.saturating_sub(crate::ledger::SMALL)
                );
            }
        }
        assert!(fitted >= 4);
    }

    #[test]
    fn team_size_stays_within_max_threads() {
        let (r, _) = wrapup_frame(&[0, 0, 0, 0], 1, 64 << 20);
        let fs = r.unwrap();
        for max_threads in [0, 1, 2, 3, 8, 64] {
            for tiles in [0, 1, 6, 100] {
                let n = team_size(max_threads, &fs, tiles);
                assert!(n >= 1 && n <= max_threads.max(1));
            }
        }
    }

    #[test]
    fn wrapup_threads_honour_the_cancel_flag() {
        let seq = SequenceHeader::parse(&still_sequence_header(), 0).unwrap();
        let (h, data, tiles) = six_tiles(3);
        let ledger = Arc::new(Ledger::default());
        ledger.reset(64 << 20, 0).unwrap();
        for threads in [1, 3] {
            let fs = FrameState::new(&h, &seq, &ledger).unwrap();
            let stop = AtomicBool::new(true);
            let r = decode_frame(fs, &ledger, threads, &h, &seq, None, &data, &tiles, &stop);
            assert_eq!(r.err(), Some(Error::Cancelled));
        }
    }

    /// A temporal unit with one key frame (odd seeds: tile data known to decode; even seeds:
    /// random data, valid syntax or a syntax error) and the sequence header when `with_seq`.
    fn frame_unit(seed: u64, with_seq: bool) -> Vec<u8> {
        let mut w = BitWriter::default();
        still_frame_header(&mut w);
        w.align();
        let mut payload = w.bytes;
        if seed % 2 == 1 {
            payload.extend_from_slice(&[1, 2, 3, 4]); // tile data known to decode (still_obus)
        } else {
            let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
            for _ in 0..120 {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                payload.push((x >> 24) as u8);
            }
        }
        let mut v = obu(OBU_TEMPORAL_DELIMITER, &[]);
        if with_seq {
            v.extend(obu(OBU_SEQUENCE_HEADER, &still_sequence_header()));
        }
        v.extend(obu(OBU_FRAME, &payload));
        v
    }

    fn units_of(n: u64) -> Vec<Vec<u8>> {
        (0..n).map(|i| frame_unit(i + 1, i % 3 == 0)).collect()
    }

    /// `decode_temporal_units` with `threads` threads: the frames (the ones before an error
    /// too), the error and the decoder.
    fn run_batch(
        units: &[Vec<u8>],
        threads: usize,
        max_alloc: usize,
    ) -> (Vec<Frame>, Option<Error>, Decoder) {
        let limits = Limits {
            max_threads: threads,
            max_alloc,
            ..Limits::default()
        };
        let mut d = Decoder::new(Options::default(), limits);
        let units: Vec<&[u8]> = units.iter().map(Vec::as_slice).collect();
        match d.decode_temporal_units(&units, Format::Section5, &cancel()) {
            Ok(f) => (f, None, d),
            Err(e) => {
                let f = d.take_frames();
                (f, Some(e), d)
            }
        }
    }

    /// The reference: one `decode_temporal_unit` call per unit, one thread.
    fn run_loop(units: &[Vec<u8>], max_alloc: usize) -> (Vec<Frame>, Option<Error>, Decoder) {
        let limits = Limits {
            max_threads: 1,
            max_alloc,
            ..Limits::default()
        };
        let mut d = Decoder::new(Options::default(), limits);
        let mut frames = Vec::new();
        for u in units {
            match d.decode_temporal_unit(u, Format::Section5, &cancel()) {
                Ok(f) => frames.extend(f),
                Err(e) => {
                    frames.extend(d.take_frames());
                    return (frames, Some(e), d);
                }
            }
        }
        (frames, None, d)
    }

    #[test]
    fn batch_is_the_same_as_a_loop_of_units_for_every_thread_count() {
        let ok = units_of(10);
        let mut truncated = ok.clone();
        truncated[6] = [obu(OBU_TEMPORAL_DELIMITER, &[]), obu(OBU_FRAME, &[0x00])].concat();
        let mut no_frame = ok.clone();
        no_frame[4] = obu(OBU_TEMPORAL_DELIMITER, &[]);
        let (mut frames, mut errors) = (0, 0);
        for units in [&ok, &truncated, &no_frame] {
            let (want, want_err, want_d) = run_loop(units, 64 << 20);
            frames += want.len();
            errors += usize::from(want_err.is_some());
            for threads in [0, 1, 2, 3, 8] {
                let (got, err, d) = run_batch(units, threads, 64 << 20);
                assert_eq!(got, want, "{threads} threads");
                assert_eq!(err, want_err, "{threads} threads");
                assert_eq!(d.refs, want_d.refs, "{threads} threads");
                let held = |d: &Decoder| d.store.each_ref().map(|s| s.is_some());
                assert_eq!(held(&d), held(&want_d), "{threads} threads");
                let cdfs = |d: &Decoder| {
                    d.store.each_ref().map(|s| {
                        let saved = s.as_ref().and_then(|f| f.saved.cdfs.as_ref());
                        saved.map(|c| c.v.values())
                    })
                };
                assert!(cdfs(&d) == cdfs(&want_d), "{threads} threads");
                assert_eq!(d.tile_exits, want_d.tile_exits, "{threads} threads");
            }
        }
        // The streams decode some frames and the broken one fails: the test compares something.
        assert!(frames > 0);
        assert!(errors > 0);
    }

    /// The fuzz seed of `frames_threads`: a full (not reduced) sequence header with a hidden
    /// showable key frame in the first unit, and an `OBU_REDUNDANT_FRAME_HEADER` with
    /// `show_existing_frame` of its slot in the second.
    fn show_existing_units() -> Vec<Vec<u8>> {
        let seed = include_bytes!("../tests/fuzz/seeds/regress-show-existing-redundant-header.bin");
        let stream = &seed[..seed.len() - 1]; // without the fuzz option byte
        let units = crate::split_temporal_units(stream, Format::Section5, &Limits::default());
        units.unwrap().into_iter().map(<[u8]>::to_vec).collect()
    }

    #[test]
    fn a_hidden_frame_shown_by_a_redundant_header_is_the_same_for_every_thread_count() {
        let units = show_existing_units();
        assert_eq!(units.len(), 2);
        let (want, want_err, _) = run_loop(&units, 64 << 20);
        assert_eq!((want.len(), want_err), (1, None));
        for threads in [2, 3, 8] {
            let (got, err, _) = run_batch(&units, threads, 64 << 20);
            assert_eq!(err, None, "{threads} threads");
            assert_eq!(got, want, "{threads} threads");
        }
    }

    #[test]
    fn batch_refusals_are_the_ones_of_a_loop_at_every_max_alloc() {
        let units = units_of(8);
        let mut refused = 0;
        for max_alloc in (1 << 10..(1 << 10) + (80 << 10)).step_by(512) {
            let (want, want_err, _) = run_loop(&units, max_alloc);
            refused += usize::from(want_err == Some(Error::AllocLimit));
            for threads in [2, 3, 8] {
                let (got, err, _) = run_batch(&units, threads, max_alloc);
                assert_eq!(err, want_err, "{threads} threads at {max_alloc}");
                assert_eq!(got, want, "{threads} threads at {max_alloc}");
            }
        }
        // The sweep covers refusals: it compares something.
        assert!(refused > 0);
    }

    /// Each OBU type that can start a frame is a barrier with `show_existing_frame` or with an
    /// inter (1) or switch (3) `frame_type`, and not with a key (0) or intra only (2) one.
    #[test]
    fn show_existing_and_inter_headers_are_barriers_in_every_header_obu() {
        let (_, _, mut d) = run_batch(&units_of(1), 2, 64 << 20);
        for reduced in [true, false] {
            // The sequence is a still one, whose frame header has neither element: its first
            // bits are others. Then a full one.
            d.seq.as_mut().unwrap().reduced_still_picture_header = reduced;
            for obu_type in [OBU_FRAME, OBU_FRAME_HEADER, OBU_REDUNDANT_FRAME_HEADER] {
                for (byte, barrier) in [
                    (0x80, true),
                    (0x20, true),
                    (0x60, true),
                    (0x00, false),
                    (0x40, false),
                    (0x1f, false),
                ] {
                    let bytes = obu(obu_type, &[byte]);
                    let o = ObuIter::new(&bytes, Format::Section5)
                        .next()
                        .unwrap()
                        .unwrap();
                    assert_eq!(
                        d.is_barrier(&o),
                        barrier && !reduced,
                        "type {obu_type} byte {byte:#x}"
                    );
                }
            }
        }
    }

    /// Two key frames, an inter frame, whose header is in an `OBU_FRAME` or, with a tile group
    /// after it, in an `OBU_FRAME_HEADER` or an `OBU_REDUNDANT_FRAME_HEADER`, and a key frame.
    fn inter_units() -> [Vec<Vec<u8>>; 3] {
        let key = encode_flat(128, 64, 8, &[]).obus;
        let frame = inter_frame(false, 0);
        let (header, tile) = frame[2..].split_at(frame.len() - 6); // 4 bytes of tile data
        let mut header = header.to_vec();
        *header.last_mut().unwrap() |= 2; // trailing_one_bit: the header ends at bit 6
        let split = |obu_type| [obu(obu_type, &header), obu(OBU_TILE_GROUP, tile)].concat();
        [
            frame.clone(),
            split(OBU_FRAME_HEADER),
            split(OBU_REDUNDANT_FRAME_HEADER),
        ]
        .map(|inter| {
            let inter = [obu(OBU_TEMPORAL_DELIMITER, &[]), inter].concat();
            vec![key.clone(), key.clone(), inter, key.clone()]
        })
    }

    /// The frames before an inter frame are flushed before it is parsed, and it is flushed
    /// alone. As a profile 0 frame it is not refused, and a batch leaves what a loop of units
    /// leaves.
    #[test]
    fn an_inter_frame_is_alone_in_its_flush_in_every_header_obu() {
        for units in inter_units() {
            let (want, want_err, want_d) = run_loop(&units, 64 << 20);
            assert_ne!(want_err, Some(Error::InterFrame));
            for threads in [2, 4, 8] {
                let (got, err, d) = run_batch(&units, threads, 64 << 20);
                assert_eq!(got, want, "{threads} threads");
                assert_eq!(err, want_err, "{threads} threads");
                assert_eq!(d.refs, want_d.refs, "{threads} threads");
                let mut flushes = vec![vec![KEY_FRAME; 2], vec![INTER_FRAME]];
                if want_err.is_none() {
                    flushes.push(vec![KEY_FRAME]);
                }
                assert_eq!(d.flushes, flushes, "{threads} threads");
            }
        }
    }

    /// A temporal unit of [`video_seq`] (its sequence header first when `with_seq`) with a shown
    /// key frame of 128x32 whose segmentation is on, with `SEG_LVL_ALT_Q` on segment 7: the
    /// frame saves its frame-end CDFs and a segment map. `tile` is its tile data.
    fn segmented_unit(tile: &[u8], with_seq: bool) -> Vec<u8> {
        let mut w = BitWriter::default();
        w.put(1, 0); // show_existing_frame
        w.put(2, u64::from(KEY_FRAME));
        w.put(1, 1); // show_frame
        w.put(1, 0); // disable_cdf_update
        w.put(1, 0); // frame_size_override_flag
        w.put(1, 0); // render_and_frame_size_different
        w.put(1, 0); // disable_frame_end_update_cdf
        w.put(1, 1); // uniform_tile_spacing_flag
        w.put(1, 0); // increment_tile_cols_log2
        w.put(8, 100); // base_q_idx
        w.put(4, 0); // DeltaQYDc, DeltaQUDc, DeltaQUAc not coded; using_qmatrix 0
        w.put(1, 1); // segmentation_enabled; update_map and update_data are implied
        for segment in 0..8 {
            for feature in 0..8 {
                let on = segment == 7 && feature == 0;
                w.put(1, u64::from(on)); // feature_enabled
                if on {
                    w.put(9, 20); // feature_value of SEG_LVL_ALT_Q: a sign and 8 bits
                }
            }
        }
        w.put(1, 0); // delta_q_present
        w.put(12, 0); // loop_filter_level[0], loop_filter_level[1]
        w.put(3, 0); // loop_filter_sharpness
        w.put(1, 0); // loop_filter_delta_enabled
        w.put(1, 1); // tx_mode_select
        w.put(1, 0); // reduced_tx_set
        w.align();
        let mut payload = w.bytes;
        payload.extend_from_slice(tile);
        let mut v = obu(OBU_TEMPORAL_DELIMITER, &[]);
        if with_seq {
            v.extend(obu(OBU_SEQUENCE_HEADER, &video_seq()));
        }
        v.extend(obu(OBU_FRAME, &payload));
        v
    }

    /// Step 7 of docs/inter-decode.md: the batch estimate of a frame counts what it saves, its
    /// frame-end CDFs and, with a new segment map, the map. At every `max_alloc` stepped through,
    /// from too small for one frame to enough for several at once, a parallel batch of segmented
    /// frames gives the output, the error and the slots of a loop of units (frames that do not
    /// fit together decode one at a time). The ledger refuses any booking over `max_alloc`, so
    /// its peak needs no check here.
    #[test]
    fn batch_estimate_counts_saved_cdfs_and_segment_maps() {
        let still = SequenceHeader::parse(&still_sequence_header(), 0).unwrap();
        let video = SequenceHeader::parse(&video_seq(), 0).unwrap();
        let (mut h, _, _) = six_tiles(1);
        let planes = frame_estimate(&h, &still);
        let cdfs = size_of::<CdfContext>();
        assert_eq!(frame_estimate(&h, &video), planes + cdfs);
        h.segmentation_enabled = true;
        h.segmentation_update_map = true;
        let map = (h.mi_rows * h.mi_cols) as usize;
        assert_eq!(frame_estimate(&h, &video), planes + cdfs + map);
        // The first candidate tile whose syntax is valid.
        let tiles: [&[u8]; 7] = [
            &[1, 2, 3, 4],
            &[0],
            &[0x80, 0x00],
            &[0x55; 16],
            &[0x12, 0x34, 0x56, 0x78, 0x9a],
            &[0; 64],
            &[0xff; 8],
        ];
        let tile = tiles
            .into_iter()
            .find(|t| run_loop(&[segmented_unit(t, true)], 64 << 20).1.is_none())
            .unwrap();
        let units: Vec<Vec<u8>> = (0..6).map(|i| segmented_unit(tile, i == 0)).collect();
        let (all, err, d) = run_loop(&units, 64 << 20);
        assert_eq!((all.len(), err), (6, None));
        let saved = &d.store[0].as_ref().unwrap().saved;
        assert!(saved.cdfs.is_some() && saved.segment_ids.is_some());
        let (mut parallel, mut refused) = (false, 0);
        for max_alloc in (crate::ledger::SMALL..1536 << 10).step_by(8 << 10) {
            let (want, want_err, want_d) = run_batch(&units, 1, max_alloc);
            refused += usize::from(want_err == Some(Error::AllocLimit));
            for threads in [2, 3, 8] {
                let (got, err, d) = run_batch(&units, threads, max_alloc);
                assert_eq!(err, want_err, "{threads} threads at {max_alloc}");
                assert_eq!(got, want, "{threads} threads at {max_alloc}");
                assert_eq!(d.refs, want_d.refs, "{threads} threads at {max_alloc}");
                parallel |= d.jobs_peak > 1;
            }
        }
        // The sweep has refusals and frames decoded side by side: it compares something.
        assert!(parallel && refused > 0, "{parallel} {refused}");
    }

    /// Step 7 of docs/inter-decode.md: after an inter frame is refused (a tile group error,
    /// `AllocLimit`, cancel), the slot it refreshes (1) is invalid, and a later frame that
    /// predicts from it or a `show_existing_frame` of it is `Invalid`, never a panic or the
    /// slot's old frame, in a loop of units (1 thread) and in a batch (4 threads).
    #[test]
    fn refused_inter_frame_leaves_no_readable_slot() {
        let key = encode_flat(128, 64, 8, &[]).obus;
        let td = obu(OBU_TEMPORAL_DELIMITER, &[]);
        let frame = inter_frame(false, 0);
        let whole = [td.clone(), frame.clone()].concat();
        // The header alone, then a tile group without its tile.
        let (header, _) = frame[2..].split_at(frame.len() - 6); // 4 bytes of tile data
        let mut header = header.to_vec();
        *header.last_mut().unwrap() |= 2; // trailing_one_bit: the header ends at bit 6
        let header = obu(OBU_FRAME_HEADER, &header);
        let broken = [td.clone(), header, obu(OBU_TILE_GROUP, &[])].concat();
        let names_slot_1 = [td.clone(), inter_frame(false, 1)].concat();
        let shows_slot_1 = [td, show_existing(1)].concat();
        let decoder = |threads: usize, max_alloc: usize| {
            let limits = Limits {
                max_threads: threads,
                max_alloc,
                ..Limits::default()
            };
            Decoder::new(Options::default(), limits)
        };
        let after = |d: &mut Decoder, what: &str| {
            assert!(!d.refs.slots[1].ref_valid, "{what}");
            assert!(d.refs.slots[0].ref_valid, "{what}");
            for (unit, why) in [
                (&names_slot_1, "reference to an empty or invalid slot"),
                (&shows_slot_1, "show_existing_frame of an empty slot"),
            ] {
                let r = d.decode_temporal_units(&[unit.as_slice()], Format::Section5, &cancel());
                assert_eq!(r, Err(Error::Invalid(why)), "{what}");
            }
        };
        for threads in [1, 4] {
            // A tile group error.
            let mut d = decoder(threads, 64 << 20);
            let units = [key.as_slice(), broken.as_slice()];
            let r = d.decode_temporal_units(&units, Format::Section5, &cancel());
            assert_eq!(r, Err(Error::Invalid("empty tile")), "{threads} threads");
            after(&mut d, &format!("tile group error, {threads} threads"));
            // Cancel while the frame decodes (for the batch, in its flush).
            let mut d = decoder(threads, 64 << 20);
            let r = d.decode_temporal_units(&[key.as_slice()], Format::Section5, &cancel());
            assert_eq!(r.map(|f| f.len()), Ok(1));
            let stop = AtomicBool::new(true);
            let mut obus = ObuIter::new(&whole, Format::Section5);
            let first = obus.next().unwrap().unwrap();
            d.handle_obu(&whole, first, &cancel()).unwrap();
            d.batching = threads > 1;
            let mut r = d.handle_obu(&whole, obus.next().unwrap().unwrap(), &stop);
            if d.batching && r.is_ok() {
                r = d.flush(&[whole.as_slice()], &stop, &mut Batch::default());
            }
            d.batching = false;
            assert_eq!(r, Err(Error::Cancelled), "{threads} threads");
            after(&mut d, &format!("cancel, {threads} threads"));
            // AllocLimit: the key frame fits and the inter frame does not, at some `max_alloc`.
            let mut refused = 0;
            for max_alloc in (64 << 10..2 << 20).step_by(16 << 10) {
                let mut d = decoder(threads, max_alloc);
                let units = [key.as_slice(), whole.as_slice()];
                let r = d.decode_temporal_units(&units, Format::Section5, &cancel());
                // The inter frame failed in its decode, which empties its slot (not in its
                // output, after its slot update).
                if r == Err(Error::AllocLimit) && d.take_frames().len() == 1 && d.store[1].is_none()
                {
                    refused += 1;
                    let what = format!("AllocLimit at {max_alloc}, {threads} threads");
                    after(&mut d, &what);
                }
            }
            assert!(refused > 0, "{threads} threads");
        }
    }

    /// An inter frame refused right after its header, as an inter frame of profile 1 (the
    /// sequence header is marked profile 1 after the key frame: the frame header syntax does not
    /// depend on it) or over a size limit, leaves the slot it refreshes (1) invalid and the
    /// others valid, in a loop of units (1 thread) and in a batch (4 threads).
    #[test]
    fn frame_refused_after_its_header_leaves_its_slot_invalid() {
        let key = encode_flat(128, 64, 8, &[]).obus;
        let td = obu(OBU_TEMPORAL_DELIMITER, &[]);
        let inter = [td, inter_frame(false, 0)].concat();
        type Refuse = fn(&mut Decoder);
        let cases: [(Error, Refuse); 4] = [
            (Error::InterFrame, |d| {
                d.seq.as_mut().unwrap().seq_profile = 1
            }),
            (Error::WidthLimit, |d| d.limits.max_width = 127),
            (Error::HeightLimit, |d| d.limits.max_height = 63),
            (Error::PixelLimit, |d| d.limits.max_pixels = 128 * 64 - 1),
        ];
        for (want, refuse) in cases {
            for threads in [1, 4] {
                let what = format!("{want:?}, {threads} threads");
                let limits = Limits {
                    max_threads: threads,
                    ..Limits::default()
                };
                let mut d = Decoder::new(Options::default(), limits);
                let r = d.decode_temporal_units(&[key.as_slice()], Format::Section5, &cancel());
                assert_eq!(r.map(|f| f.len()), Ok(1), "{what}");
                refuse(&mut d);
                let r = d.decode_temporal_units(&[inter.as_slice()], Format::Section5, &cancel());
                assert_eq!(r, Err(want), "{what}");
                let valid = |i: usize| d.refs.slots[i].ref_valid;
                assert_eq!(
                    (valid(0), valid(1), valid(2)),
                    (true, false, true),
                    "{what}"
                );
            }
        }
    }

    /// A queued frame that fails in a flush while the header of a later frame is in (that frame
    /// still waits for its tiles) leaves the slots a loop of units leaves: the failed frame's
    /// slot (1) invalid and the later frame's (2) valid, as a loop never reaches that frame. The
    /// flush is called by hand at 1, 2 and 4 threads: cancel fails the queued inter frame, then
    /// `refuse_pending` runs as in `batch_failed`.
    #[test]
    fn a_failed_flush_drops_the_frame_in_progress() {
        let key = encode_flat(128, 64, 8, &[]).obus;
        let frame = inter_frame(false, 0);
        let whole = [obu(OBU_TEMPORAL_DELIMITER, &[]), frame.clone()].concat();
        // The header of the inter frame alone, with refresh_frame_flags (bits 10 to 17) 0x04.
        let (header, _) = frame[2..].split_at(frame.len() - 6); // 4 bytes of tile data
        let mut header = header.to_vec();
        *header.last_mut().unwrap() |= 2; // trailing_one_bit: the header ends at bit 6
        header[1] |= 0x01;
        header[2] &= !0x80;
        let next = obu(OBU_FRAME_HEADER, &header);
        for threads in [1, 2, 4] {
            let limits = Limits {
                max_threads: threads,
                ..Limits::default()
            };
            let mut d = Decoder::new(Options::default(), limits);
            let r = d.decode_temporal_units(&[key.as_slice()], Format::Section5, &cancel());
            assert_eq!(r.map(|f| f.len()), Ok(1), "{threads} threads");
            d.batching = true;
            for o in ObuIter::new(&whole, Format::Section5) {
                d.handle_obu(&whole, o.unwrap(), &cancel()).unwrap();
            }
            let o = ObuIter::new(&next, Format::Section5)
                .next()
                .unwrap()
                .unwrap();
            d.handle_obu(&next, o, &cancel()).unwrap();
            assert_eq!(
                (d.jobs.len(), d.pending.is_some()),
                (1, true),
                "{threads} threads"
            );
            let stop = AtomicBool::new(true);
            let r = d.flush(&[whole.as_slice()], &stop, &mut Batch::default());
            assert_eq!(r, Err(Error::Cancelled), "{threads} threads");
            d.refuse_pending();
            d.batching = false;
            let valid = |i: usize| d.refs.slots[i].ref_valid;
            assert_eq!(
                (valid(0), valid(1), valid(2)),
                (true, false, true),
                "{threads} threads"
            );
        }
    }

    /// A queued frame that refreshes every slot, those it predicts from included, still has the
    /// `RefInfo` and the `RefFrame` of the frames before it.
    #[test]
    fn the_snapshot_holds_the_references_from_before_the_frame() {
        let (_, err, mut d) = run_batch(&units_of(1), 2, 64 << 20);
        assert_eq!(err, None);
        // The key frame filled all slots alike: make two of them differ.
        d.store[3] = Some(Arc::default());
        d.refs.slots[3].ref_frame_id = 33;
        d.refs.slots[6].ref_frame_id = 66;
        let (old_refs, old_store) = (d.refs.clone(), d.store.clone());
        let h = FrameHeader {
            ref_frame_idx: [6, 3, 0, 3, 1, 2, 7],
            primary_ref_frame: 1,
            refresh_frame_flags: 0xff,
            frame_width: 16,
            ..FrameHeader::default()
        };
        assert!(!h.frame_is_intra);
        let seq = d.seq.clone().unwrap();
        d.queue_frame(h.clone(), seq.clone(), Vec::new()).unwrap();
        d.empty_slots(&h);
        assert!(d.store.iter().all(Option::is_none));
        assert!(d.refs.slots.iter().all(|s| s.ref_frame_width == 16));
        let snapshot = d.jobs[0].snapshot.as_deref().unwrap();
        for (i, &slot) in h.ref_frame_idx.iter().enumerate() {
            assert_eq!(snapshot.info[i], old_refs.slots[slot]);
            let old = old_store[slot].as_ref().unwrap();
            assert!(Arc::ptr_eq(&snapshot.frames[i], old));
            assert_eq!(snapshot.frames[i].planes.is_empty(), slot == 3);
        }
        let (info, frame) = snapshot.primary(&h).unwrap();
        assert_eq!(info.ref_frame_id, 33);
        assert!(Arc::ptr_eq(frame, old_store[3].as_ref().unwrap()));
        let none = FrameHeader {
            primary_ref_frame: 7,
            ..h.clone()
        };
        assert!(snapshot.primary(&none).is_none());
        // The slots are empty now: the same frame again has no references.
        let again = d.queue_frame(h, seq.clone(), Vec::new());
        assert!(matches!(again, Err(Error::Invalid(_))));
        // An intra frame needs none.
        let intra = FrameHeader {
            frame_is_intra: true,
            ..FrameHeader::default()
        };
        d.queue_frame(intra, seq, Vec::new()).unwrap();
        assert_eq!(d.jobs.len(), 2);
        assert!(d.jobs[1].snapshot.is_none());
    }

    /// Every tile of a decoded frame is in the tile exit report once, with the result of its own
    /// check, for every thread count (`assert_same_state`).
    #[test]
    fn tile_exits_count_every_tile_once() {
        let checks = || crate::tile::PADDING_CHECKS.with(|v| v.take());
        checks();
        let (serial, _) = run_tiles(1, 1, 64 << 20);
        let serial = serial.unwrap();
        let checks = checks();
        let failed = checks.iter().filter(|&&ok| !ok).count() as u64;
        assert_eq!(checks.len(), 6);
        assert!(failed > 0); // random data after the last symbol is no padding
        assert_eq!(serial.tile_exits, (6, failed));
        for threads in [2, 6] {
            let (par, _) = run_tiles(1, threads, 64 << 20);
            assert_eq!(par.unwrap().tile_exits, (6, failed), "{threads} threads");
        }
        // The encoder pads its tiles as the spec wants.
        let key = encode_flat(128, 64, 8, &[]).obus;
        let units = [key.clone(), key.clone(), key];
        let (frames, err, d) = run_loop(&units, 64 << 20);
        assert_eq!((frames.len(), err), (3, None));
        assert_eq!(d.tile_exits, (3, 0));
        let (_, _, d) = run_batch(&units, 3, 64 << 20);
        assert_eq!(d.tile_exits, (3, 0));
    }

    /// A tile with a one bit in its padding (spec 8.2.4) decodes by default and is counted;
    /// `Options::tile_exit_check` refuses its frame, in a loop and in a batch, and a key frame
    /// after it decodes.
    #[test]
    fn tile_exit_check_refuses_bad_padding() {
        let good = encode_flat(64, 64, 8, &[]).obus;
        let mut bad = Vec::new();
        for o in ObuIter::new(&good, Format::Section5) {
            let o = o.unwrap();
            if o.header.obu_type == OBU_FRAME {
                // One tile runs to the end of the payload: the one bit lands 31 bits after the
                // old end, past what the symbol decoder read (at most 14 bits), in the padding.
                let mut payload = o.payload.to_vec();
                payload.extend_from_slice(&[0, 0, 0, 1]);
                assert!(payload.len() < 128);
                bad.extend(obu(OBU_FRAME, &payload));
            } else {
                let end = o.payload_start + o.payload.len();
                bad.extend_from_slice(&good[o.start..end]);
            }
        }
        assert_ne!(bad, good);
        // By default the frame decodes the same, and the failed tile is counted.
        let (want, err, _) = run_loop(std::slice::from_ref(&good), 64 << 20);
        assert_eq!((want.len(), err), (1, None));
        let (got, err, d) = run_loop(std::slice::from_ref(&bad), 64 << 20);
        assert_eq!((&got, err), (&want, None));
        assert_eq!(d.tile_exits, (1, 1));
        let strict = Options {
            tile_exit_check: true,
            ..Options::default()
        };
        // A loop of units: the bad frame is `Invalid`, the next key frame decodes.
        let limits = Limits {
            max_threads: 1,
            ..Limits::default()
        };
        let mut d = Decoder::new(strict.clone(), limits);
        let f = d.decode_temporal_unit(&good, Format::Section5, &cancel());
        assert_eq!(f.unwrap(), want);
        let r = d.decode_temporal_unit(&bad, Format::Section5, &cancel());
        assert!(matches!(r, Err(Error::Invalid(_))));
        let f = d.decode_temporal_unit(&good, Format::Section5, &cancel());
        assert_eq!(f.unwrap(), want);
        assert_eq!(d.tile_exits, (2, 0));
        // A batch: the frame before the bad one is output, nothing after it.
        let limits = Limits {
            max_threads: 3,
            ..Limits::default()
        };
        let mut d = Decoder::new(strict, limits);
        let units: [&[u8]; 3] = [&good, &bad, &good];
        let r = d.decode_temporal_units(&units, Format::Section5, &cancel());
        assert!(matches!(r, Err(Error::Invalid(_))));
        assert_eq!(d.take_frames(), want);
    }

    /// The frame-end CDFs are the exit CDFs of the `context_update_tile_id` tile, for one thread
    /// and several, or the frame's own CDFs without the frame end update.
    #[test]
    fn saved_cdfs_come_from_the_context_update_tile() {
        let seq = SequenceHeader::parse(&still_sequence_header(), 0).unwrap();
        let (mut h, data, tiles) = six_tiles(1);
        let ledger = Arc::new(Ledger::default());
        ledger.reset(64 << 20, 0).unwrap();
        let mut first = CdfContext::new_boxed();
        init_frame_cdfs(&mut first, &h, None).unwrap();
        let first_values = first.values();
        // The exit CDFs of each tile decoded alone.
        let mut exits = Vec::new();
        for t in &tiles {
            let (row, col) = (t.tile_num / 3, t.tile_num % 3);
            let mut fs = FrameState::new_tile(&h, &seq, &ledger, row, col).unwrap();
            decode_tile(&mut fs, &first, &data, t, 0, 0, &h, &seq, &cancel()).unwrap();
            let exit = fs.tile_scratch.take().unwrap().cdf.values();
            assert!(exit != first_values && !exits.contains(&exit));
            exits.push(exit);
        }
        for threads in [1, 2, 6] {
            for (id, exit) in exits.iter().enumerate() {
                h.tile_info.context_update_tile_id = id;
                for disable in [false, true] {
                    h.disable_frame_end_update_cdf = disable;
                    let (fs, _) = decode_tiles(&h, &data, &tiles, threads, 64 << 20);
                    let saved = fs.unwrap().saved.cdfs.unwrap().v.values();
                    let want = if disable { &first_values } else { exit };
                    assert!(saved == *want, "{threads} threads, tile {id}, {disable}");
                }
            }
        }
    }

    /// `load_cdfs( )`: the saved values with the counters at 0.
    #[test]
    fn frame_cdfs_are_the_saved_ones_of_the_primary_reference() {
        let seq = SequenceHeader::parse(&still_sequence_header(), 0).unwrap();
        let (h, _, _) = six_tiles(1);
        let ledger = Arc::new(Ledger::default());
        ledger.reset(64 << 20, 0).unwrap();
        let mut fs = FrameState::new(&h, &seq, &ledger).unwrap();
        let mut cdf = CdfContext::new_boxed();
        cdf.skip_cdf[1] = [1234, 32768, 9];
        fs.prepare_saved(&h, &cdf).unwrap();
        let mut got = CdfContext::new_boxed();
        init_frame_cdfs(&mut got, &h, Some(&fs.saved)).unwrap();
        assert_eq!(got.skip_cdf[1], [1234, 32768, 0]);
        cdf.reset_counters();
        assert!(got.values() == cdf.values());
        let r = init_frame_cdfs(&mut got, &h, Some(&Saved::default()));
        assert!(matches!(r, Err(Error::Invalid(_))));
    }

    /// With a new segment map the frame saves the ids its blocks stored, for every thread count.
    #[test]
    fn saved_segment_map_is_the_one_of_the_frame() {
        let mut used = 0;
        for seed in (1..=23).step_by(2) {
            let (mut h, data, tiles) = six_tiles(seed);
            h.segmentation_enabled = true;
            h.segmentation_update_map = true;
            h.last_active_seg_id = 7;
            let (serial, _) = decode_tiles(&h, &data, &tiles, 1, 64 << 20);
            for threads in [2, 6] {
                let (par, _) = decode_tiles(&h, &data, &tiles, threads, 64 << 20);
                match (&serial, &par) {
                    (Ok(a), Ok(b)) => assert_same_state(a, b),
                    (Err(a), Err(b)) => assert_eq!(a, b),
                    _ => panic!("serial and {threads} threads differ in Ok or Err"),
                }
            }
            if let Ok(fs) = serial {
                assert_eq!(fs.saved.segment_ids.unwrap().v, fs.segment_ids);
                used += usize::from(fs.segment_ids.iter().any(|&s| s > 0));
            }
        }
        assert!(used > 0);
    }

    /// The rules of section 7.4 and of `load_previous_segment_ids( )`.
    #[test]
    fn segment_map_is_inherited_by_its_rules() {
        let seq = SequenceHeader::parse(&still_sequence_header(), 0).unwrap();
        let (mut h, _, _) = six_tiles(1);
        h.segmentation_enabled = true;
        h.segmentation_update_map = true;
        let ledger = Arc::new(Ledger::default());
        ledger.reset(64 << 20, 0).unwrap();
        let cdf = CdfContext::new_boxed();
        let mut fs = FrameState::new(&h, &seq, &ledger).unwrap();
        // The ids a frame stores, then what it saves.
        let mut save = |h: &FrameHeader, prev: Option<Arc<SegmentMap>>, id: u8| {
            fs.prev_segment_ids = prev;
            fs.prepare_saved(h, &cdf).unwrap();
            fs.segment_ids.fill(id);
            fs.finish_saved(h);
            fs.saved.segment_ids.clone()
        };
        let map = save(&h, None, 3).unwrap();
        assert_eq!(map.v.len(), 48 * 32);
        assert!(map.v.iter().all(|&s| s == 3));
        // A map that a slot shares is not written again.
        let next = save(&h, Some(map.clone()), 5).unwrap();
        assert_eq!((map.v[0], next.v[0]), (3, 5));

        let frame = Arc::new(RefFrame {
            planes: Vec::new(),
            saved: Saved {
                segment_ids: Some(map.clone()),
                ..Saved::default()
            },
        });
        let info = RefInfo {
            ref_mi_rows: h.mi_rows,
            ref_mi_cols: h.mi_cols,
            ..RefInfo::default()
        };
        // segmentation_update_map 0: the previous map, not the ids of the blocks.
        h.segmentation_update_map = false;
        let prev = load_previous_segment_ids(&h, Some((&info, &frame)));
        assert!(Arc::ptr_eq(prev.as_ref().unwrap(), &map));
        let kept = save(&h, prev, 1).unwrap();
        assert!(Arc::ptr_eq(&kept, &map));
        // All 0 (`None`): another size, no primary reference, segmentation off.
        for (rows, cols) in [(h.mi_rows + 2, h.mi_cols), (h.mi_rows, h.mi_cols - 2)] {
            let other = RefInfo {
                ref_mi_rows: rows,
                ref_mi_cols: cols,
                ..info.clone()
            };
            assert!(load_previous_segment_ids(&h, Some((&other, &frame))).is_none());
        }
        assert!(load_previous_segment_ids(&h, None).is_none());
        assert!(save(&h, None, 1).is_none());
        h.segmentation_enabled = false;
        assert!(load_previous_segment_ids(&h, Some((&info, &frame))).is_none());
        assert!(save(&h, None, 0).is_none());
    }

    #[test]
    fn plan_stays_within_max_threads() {
        for max_threads in 0..=17 {
            for queued in 0..=20 {
                for left in [0, 1 << 10, 5 << 20, usize::MAX] {
                    let (w, t) = plan(max_threads, queued, left, 2 << 20);
                    assert!(w >= 1 && t >= 1);
                    assert!(w * t <= max_threads.max(1));
                    assert!(w <= queued.max(1));
                }
            }
        }
        assert_eq!(plan(16, 16, usize::MAX, 1), (16, 1));
        assert_eq!(plan(16, 8, usize::MAX, 1), (8, 2));
        assert_eq!(plan(16, 16, 3 << 20, 2 << 20), (1, 16));
        assert_eq!(plan(1, 16, usize::MAX, 1), (1, 1));
    }

    #[test]
    fn batch_frames_in_flight_stay_within_max_threads_and_max_alloc() {
        let units = units_of(8);
        for threads in [2, 3, 8] {
            let (_, _, d) = run_batch(&units, threads, 64 << 20);
            assert!(d.jobs_peak <= threads, "{threads} threads");
        }
        // W frames in flight hold W frame states: the peak is above one frame's at a time.
        let (_, one_err, one) = run_batch(&units, 1, 64 << 20);
        let (_, eight_err, eight) = run_batch(&units, 8, 64 << 20);
        if one_err.is_none() && eight_err.is_none() {
            assert!(eight.ledger.peak() > one.ledger.peak());
        }
        // Whatever the limit, the peak stays within it, and a refusal is `AllocLimit`.
        for max_alloc in [2 << 10, 64 << 10, 256 << 10, 1 << 20, 4 << 20] {
            for threads in [2, 8] {
                let (_, e, d) = run_batch(&units, threads, max_alloc);
                assert!(d.ledger.peak() <= max_alloc as u64, "{max_alloc} {threads}");
                assert_ne!(e, Some(Error::OutOfMemory));
            }
        }
    }
}
