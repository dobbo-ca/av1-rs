//! The in-loop filter search, between pass 1 (decisions and reconstruction) and pass 2 (the
//! symbols with `cdef_idx`): the deblocking levels, then the CDEF strengths, that bring the
//! reconstruction closest to the source (least sum of squared errors). Each trial is the
//! decoder's own filter (`crate::lf::loop_filter_rows`, `crate::cdef::cdef_rows`) on a copy
//! of `CurrFrame`, with a copy of the frame header holding the trial values. After pass 2,
//! [`Filters::finish`] runs the decoder's loop filter and CDEF on `CurrFrame`.
//!
//! The CDEF part follows the shape of libaom's `av1_cdef_search` (`av1/encoder/pickcdef.c`,
//! BSD-2-Clause, see NOTICE): the error of every 64x64 for every candidate strength, then a
//! greedy pick of the `1 << cdef_bits` strengths, and `cdef_bits` by rate and distortion;
//! the damping is libaom's `3 + (base_q_idx >> 6)`.
//!
//! Every stage runs on the frame's team (`crate::parallel::with_team`, from `crate::enc::api`)
//! in the bands of the decoder's threaded wrapup (docs/threading.md): the vertical edges of a
//! plane in row bands of 16 mode info rows, its horizontal edges in column strips (one per
//! thread, whole 16-unit columns), CDEF in row bands. A vertical edge filters samples of its own
//! row only, a horizontal edge samples of its own column only, and CDEF reads the deblocked
//! frame, which no item of its stage writes, and writes the 8x8 blocks of its band only: each
//! band gets the samples of the whole-frame filter. An item filters a copy of its band (charged
//! to the ledger), then measures it or copies it in under the write lock. A single strip (one
//! thread) filters the whole plane in place instead, as the whole-frame filters did, so one
//! thread takes no plane copy beyond theirs. The squared errors are integers, added in band
//! order. So the levels, strengths, samples and bytes are the same for every thread count, and
//! the same as those of the whole-frame filters.

use super::headers::FrameParams;
use super::rdo::rd_cost;
use super::{Image, Speed};
use crate::cdef::{cdef_on, cdef_planes, cdef_rows};
use crate::consts::MI_SIZE;
use crate::decoder::{band_rows, check_cancel, subsampling};
use crate::error::Error;
use crate::frame::{Charged, FrameState, Plane, View};
use crate::header::FrameHeader;
use crate::ledger::Ledger;
use crate::lf::{lf_on, lf_plane_on, loop_filter_rows};
use crate::parallel::{lock, read_lock, write_lock};
use crate::quant::ac_q;
use crate::seq::SequenceHeader;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex, RwLock};

/// The CDEF strengths tried, `(pri_strength << 2) | sec_strength` with the coded
/// `sec_strength` (3 meaning 4), the most useful first: `Speed::Fast` tries the first 8.
const CDEF_STRENGTHS: [u8; 16] = [
    0,
    2 << 2,
    4 << 2 | 1,
    1 << 2,
    6 << 2 | 2,
    8 << 2 | 2,
    3 << 2 | 1,
    10 << 2 | 3,
    1 << 2 | 1,
    2 << 2 | 1,
    4 << 2,
    6 << 2 | 1,
    8 << 2 | 1,
    12 << 2 | 3,
    15 << 2 | 3,
    1,
];

/// Mode info units per 64x64 side.
const FB4: usize = 16;

/// Runs a stage on the frame's team: `run( job, n )` runs items 0 to `n - 1` of `job`
/// ([`Filters::item`]) and returns when all are done (`crate::parallel::Team::run`).
pub(crate) type Run<'r> = &'r dyn Fn(Job, usize) -> Result<(), Error>;

/// The samples of a plane or of a band of it, `(px, stride, x0, y0)`: rows `stride` apart, the
/// first sample at sample (`x0`, `y0`) of the plane.
type Samples<'s> = (&'s [u16], usize, usize, usize);

/// A row band's copy of each plane, with the plane row it starts at (`None` past the planes).
type Band = [Option<(Plane, usize)>; 3];

/// A stage of the filters; [`Filters::item`] runs its items.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Job {
    /// Deblocking: item `i` is row band `i` for the vertical edges, column strip `i` for the
    /// horizontal edges.
    Lf(Lf),
    /// The CDEF search on the deblocked frame: candidate `i / bands` of the first `k` of
    /// [`CDEF_STRENGTHS`] on row band `i % bands`, the luma and the chroma error of each 64x64
    /// of the band into the error table.
    CdefTrial { k: usize },
    /// CDEF of row band `i` of `CurrFrame` into `CdefFrame`.
    Cdef,
}

/// A deblocking stage: pass `pass` (0: vertical edges, 1: horizontal edges) of plane `plane` at
/// the levels of the stage's header, each item on a copy of its band of `from`, which goes to
/// `to`, or, with `to` `None` (a trial), is measured: its squared error against the source goes
/// to the band's entry of the sums.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Lf {
    plane: usize,
    pass: usize,
    from: Set,
    to: Option<Set>,
}

/// One of the two plane lists of [`Filters`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Set {
    /// The deblocked frame during the search, `CurrFrame` for the final filters.
    Planes,
    /// The chroma trials during the search, `CdefFrame` for the final filters.
    Other,
}

/// What the filter stages of a frame share. An item holds a read lock for the whole item; one
/// that writes fills a private band and copies it in under the write lock, as the decoder's
/// wrapup does. The lead (the calling thread) changes the header and the plane lists between
/// stages only, and holds no lock while a stage runs.
pub(crate) struct Filters<'a> {
    img: &'a Image<'a>,
    seq: &'a SequenceHeader,
    cancel: &'a AtomicBool,
    num_planes: usize,
    /// Row bands of a stage: 16 mode info rows each, the last to the plane end.
    bands: usize,
    /// Column strips of a horizontal edge stage: one per thread of the team, whole 16-unit
    /// columns each, the last to the plane end.
    strips: usize,
    /// The header a stage filters with: the trial values during the search, the frame's header
    /// for the final filters.
    hdr: RwLock<FrameHeader>,
    /// [`Set::Planes`].
    planes: RwLock<Vec<Plane>>,
    /// [`Set::Other`].
    other: RwLock<Vec<Plane>>,
    /// The squared error of each band (or strip) of a deblocking trial.
    sums: Mutex<Vec<u64>>,
    /// The CDEF search's error table: the error of 64x64 `fb` with candidate `j` at
    /// `2 * (fb * k + j)` (luma) and the entry after it (chroma).
    err: Mutex<Vec<u64>>,
    /// The booking of `sums`.
    _charged: Charged,
}

impl<'a> Filters<'a> {
    /// The filters of the frame state `fs`, whose source is `img`, on a team of `threads`
    /// threads; `fh` is the header pass 1 made the reconstruction with (filters off).
    ///
    /// # Errors
    /// `AllocLimit` / `OutOfMemory` from the sums.
    pub(crate) fn new(
        fs: &FrameState,
        img: &'a Image<'a>,
        seq: &'a SequenceHeader,
        fh: &FrameHeader,
        cancel: &'a AtomicBool,
        threads: usize,
    ) -> Result<Filters<'a>, Error> {
        let bands = fs.mi_rows.div_ceil(16).max(1);
        let strips = threads.min(fs.mi_cols.div_ceil(16)).max(1);
        let mut charged = Charged::new(&fs.ledger);
        let sums = charged.vec(bands.max(strips))?;
        Ok(Filters {
            img,
            seq,
            cancel,
            num_planes: fs.num_planes,
            bands,
            strips,
            hdr: RwLock::new(fh.clone()),
            planes: RwLock::new(Vec::new()),
            other: RwLock::new(Vec::new()),
            sums: Mutex::new(sums),
            err: Mutex::new(Vec::new()),
            _charged: charged,
        })
    }

    /// Item `i` of the stage `job` on the frame state `fs`.
    ///
    /// # Errors
    /// `Cancelled`, `AllocLimit` / `OutOfMemory` from the band's copy, `Invalid` for a plane
    /// smaller than its size (never one of the encoder's).
    pub(crate) fn item(&self, fs: &FrameState, job: Job, i: usize) -> Result<(), Error> {
        match job {
            Job::Lf(lf) => self.lf_item(fs, lf, i),
            Job::CdefTrial { k } => self.cdef_trial(fs, k, i),
            Job::Cdef => self.cdef_final(fs, i),
        }
    }

    fn set(&self, s: Set) -> &RwLock<Vec<Plane>> {
        match s {
            Set::Planes => &self.planes,
            Set::Other => &self.other,
        }
    }

    /// The items of a deblocking stage of pass `pass`.
    fn items(&self, pass: usize) -> usize {
        if pass == 0 { self.bands } else { self.strips }
    }

    /// Sets the loop filter levels and the CDEF parameters of `fp` for the reconstruction in
    /// `fs.curr_frame`, which it leaves as it is, and stores each 64x64's `cdef_idx` in
    /// `fs.cdef_idx`. `lambda` is the RD multiplier, which prices the `cdef_idx` and strength
    /// bits. The stages go to `run`, whose items are [`Filters::item`] on `fs`. At `Fast` an
    /// inter frame's CDEF strength comes from its qindex ([`Filters::cdef_from_q`]), not a search.
    ///
    /// # Errors
    /// `Cancelled` (checked before each search and in the filters), `AllocLimit` /
    /// `OutOfMemory` from the two frame copies, the bands and the error table.
    pub(crate) fn search(
        &self,
        fs: &RwLock<FrameState>,
        run: Run<'_>,
        speed: Speed,
        lambda: u64,
        fp: &mut FrameParams,
    ) -> Result<(), Error> {
        check_cancel(self.cancel)?;
        {
            // `planes` becomes the deblocked frame; `other` holds the chroma trials.
            let f = read_lock(fs);
            *write_lock(&self.planes) = cdef_planes(&f.curr_frame, &f.ledger)?;
            *write_lock(&self.other) = cdef_planes(&f.curr_frame, &f.ledger)?;
        }
        fp.loop_filter_sharpness = 0;
        write_lock(&self.hdr).loop_filter_sharpness = 0;
        fp.loop_filter_level = self.deblock(run)?;
        check_cancel(self.cancel)?;
        if speed == Speed::Fast && !read_lock(&self.hdr).frame_is_intra {
            self.cdef_from_q(fs, fp);
        } else {
            self.cdef(fs, run, speed, lambda, fp)?;
        }
        write_lock(&self.planes).clear();
        write_lock(&self.other).clear();
        Ok(())
    }

    /// The deblocking levels (`loop_filter_level[ 0..4 ]`), each searched by [`best_level`] on
    /// the frame as the levels before it leave it: luma vertical edges, luma horizontal edges,
    /// then U and V (both passes), which are filtered only when a luma level is not 0. Leaves
    /// `planes` deblocked with them and the header holding them.
    fn deblock(&self, run: Run<'_>) -> Result<[u8; 4], Error> {
        let mut levels = [0u8; 4];
        let planes = self.num_planes.min(read_lock(&self.planes).len());
        let planes = planes.min(read_lock(&self.other).len()).min(3);
        for plane in 0..planes {
            if plane > 0 && levels[0] == 0 && levels[1] == 0 {
                break;
            }
            let searches = if plane == 0 { 2 } else { 1 };
            for pass in 0..searches {
                // The level searched: one per luma pass, one per chroma plane.
                let i = if plane == 0 { pass } else { plane + 1 };
                let best = best_level(|l| {
                    write_lock(&self.hdr).loop_filter_level[i] = l;
                    self.trial(run, plane, pass)
                })?;
                levels[i] = best;
                write_lock(&self.hdr).loop_filter_level[i] = best;
                self.apply(run, plane, pass)?;
            }
        }
        Ok(levels)
    }

    /// The squared error against the source of plane `plane` of `planes` after the deblocking
    /// passes of one search (pass `pass` of luma, both passes of chroma) at the levels of the
    /// header, `planes` left as it is: the sum of the bands' errors in band order.
    fn trial(&self, run: Run<'_>, plane: usize, pass: usize) -> Result<u64, Error> {
        lock(&self.sums).fill(0);
        if plane == 0 {
            run(lf(plane, pass, Set::Planes, None), self.items(pass))?;
        } else {
            // The vertical edges into `other`, then its horizontal edges, measured.
            run(lf(plane, 0, Set::Planes, Some(Set::Other)), self.bands)?;
            run(lf(plane, 1, Set::Other, None), self.strips)?;
        }
        let sums = lock(&self.sums);
        Ok(sums.iter().fold(0u64, |s, &e| s.saturating_add(e)))
    }

    /// Deblocks `planes` in place with the passes of one search at the levels of the header.
    fn apply(&self, run: Run<'_>, plane: usize, pass: usize) -> Result<(), Error> {
        let passes = if plane == 0 { pass..pass + 1 } else { 0..2 };
        for p in passes {
            self.filter_pass(run, plane, p)?;
        }
        Ok(())
    }

    /// Deblocking pass `pass` of plane `plane` of `planes`, in place.
    fn filter_pass(&self, run: Run<'_>, plane: usize, pass: usize) -> Result<(), Error> {
        let job = lf(plane, pass, Set::Planes, Some(Set::Planes));
        run(job, self.items(pass))
    }

    /// One CDEF entry for an inter frame from its qindex, every 64x64 on it: the fits of
    /// libaom's `av1_pick_cdef_from_qp` (`av1/encoder/pickcdef.c`), in units of 1e-10.
    fn cdef_from_q(&self, fs: &RwLock<FrameState>, fp: &mut FrameParams) {
        let bd = u32::from(self.seq.bit_depth);
        let (idx, damping) = {
            let mut h = write_lock(&self.hdr);
            h.cdef_damping = (h.base_q_idx >> 6) + 3;
            h.cdef_bits = 0;
            (h.base_q_idx, h.cdef_damping - 3)
        };
        let q = i64::from(ac_q(i32::from(idx), bd) >> (bd - 8));
        let fit = |a: i64, b: i64, c: i64, max: i64| {
            let v = (a * q * q + b * q + c + 5_000_000_000) / 10_000_000_000;
            v.clamp(0, max) as u8
        };
        fp.cdef_damping_minus_3 = damping;
        fp.cdef_bits = 0;
        fp.cdef_y = [0; 8];
        fp.cdef_uv = [0; 8];
        fp.cdef_y[0] = fit(-23_594, 68_615_186, 270_988_600, 15) << 2
            | fit(-5_763, 13_993_345, 383_106_700, 3);
        if self.num_planes > 1 {
            fp.cdef_uv[0] = fit(-7_095, 34_628_846, 88_709_900, 15) << 2
                | fit(2_387, 2_822_359, 557_630_700, 3);
        }
        let mut f = write_lock(fs);
        let mi_cols = f.mi_cols;
        for r in (0..f.mi_rows).step_by(FB4) {
            for c in (0..mi_cols).step_by(FB4) {
                if let Some(v) = f.cdef_idx.get_mut(r * mi_cols + c) {
                    *v = 0;
                }
            }
        }
    }

    /// The CDEF search on the deblocked frame `planes`: the luma and the chroma error of every
    /// 64x64 with each candidate of [`CDEF_STRENGTHS`] (every 64x64 on entry 0), the greedy
    /// pick of up to 8 (luma, chroma) entries, each the pair that lowers the summed error most
    /// after the ones before it, and the `cdef_bits` (0 to 3, the first `1 << cdef_bits`
    /// entries) of least `D + lambda * R`, `R` the `cdef_idx` literals and the strength fields.
    /// Ties go to the earlier candidate and the fewer bits. Writes the result to `fp` and each
    /// 64x64's best entry to `fs.cdef_idx`.
    fn cdef(
        &self,
        fs: &RwLock<FrameState>,
        run: Run<'_>,
        speed: Speed,
        lambda: u64,
        fp: &mut FrameParams,
    ) -> Result<(), Error> {
        let k = if speed == Speed::Fast { 8 } else { 16 };
        let np = self.num_planes.min(3);
        let k_uv = if np > 1 { k } else { 1 };
        let mut f = write_lock(fs);
        let (fb_rows, fb_cols) = (f.mi_rows.div_ceil(FB4), f.mi_cols.div_ceil(FB4));
        let n_fb = fb_rows.checked_mul(fb_cols).ok_or(Error::AllocLimit)?;
        let mi_cols = f.mi_cols;
        let fb_at = |fb: usize| (fb / fb_cols * FB4, fb % fb_cols * FB4);
        for fb in 0..n_fb {
            let (r, c) = fb_at(fb);
            if let Some(v) = f.cdef_idx.get_mut(r * mi_cols + c) {
                *v = 0;
            }
        }
        let mut charged = Charged::new(&f.ledger);
        drop(f);
        let damping_minus_3 = {
            let mut h = write_lock(&self.hdr);
            let d = h.base_q_idx >> 6;
            h.cdef_damping = d + 3;
            h.cdef_bits = 0;
            d
        };
        let n = n_fb.checked_mul(2 * k).ok_or(Error::AllocLimit)?;
        *lock(&self.err) = charged.vec(n)?;
        let mut best_fb: Vec<u64> = charged.vec(n_fb)?;
        check_cancel(self.cancel)?;
        let items = k.checked_mul(self.bands).ok_or(Error::AllocLimit)?;
        run(Job::CdefTrial { k }, items)?;
        let err = std::mem::take(&mut *lock(&self.err));
        // The error of 64x64 `fb` with luma candidate `y` and chroma candidate `uv`.
        let at = |fb: usize, (y, uv): (usize, usize)| {
            let e = |i: usize| err.get(i).copied().unwrap_or(u64::MAX);
            e(2 * (fb * k + y)).saturating_add(e(2 * (fb * k + uv) + 1))
        };
        best_fb.fill(u64::MAX);
        let mut entries = [(0usize, 0usize); 8];
        let mut totals = [0u64; 8];
        for (entry, total) in entries.iter_mut().zip(&mut totals) {
            let mut pick = (u64::MAX, (0, 0));
            for y in 0..k {
                for uv in 0..k_uv {
                    let t = (0..n_fb).fold(0u64, |t, fb| {
                        let b = best_fb.get(fb).copied().unwrap_or(0);
                        t.saturating_add(b.min(at(fb, (y, uv))))
                    });
                    if t < pick.0 {
                        pick = (t, (y, uv));
                    }
                }
            }
            *entry = pick.1;
            *total = pick.0;
            for (fb, b) in best_fb.iter_mut().enumerate() {
                *b = (*b).min(at(fb, pick.1));
            }
        }
        let entry_bits = if np > 1 { 12 } else { 6 };
        let mut best = (u64::MAX, 0usize);
        for bits in 0..4usize {
            let total = totals.get((1 << bits) - 1).copied().unwrap_or(u64::MAX);
            let rate = n_fb
                .saturating_mul(bits)
                .saturating_add(entry_bits << bits)
                .saturating_mul(512);
            let cost = rd_cost(total, u32::try_from(rate).unwrap_or(u32::MAX), lambda);
            if cost < best.0 {
                best = (cost, bits);
            }
        }
        let bits = best.1;
        let n_entries = 1usize << bits;
        fp.cdef_damping_minus_3 = damping_minus_3;
        fp.cdef_bits = bits as u8;
        fp.cdef_y = [0; 8];
        fp.cdef_uv = [0; 8];
        for (i, &(y, uv)) in entries.iter().enumerate().take(n_entries) {
            fp.cdef_y[i] = CDEF_STRENGTHS.get(y).copied().unwrap_or(0);
            fp.cdef_uv[i] = CDEF_STRENGTHS.get(uv).copied().unwrap_or(0);
        }
        let mut f = write_lock(fs);
        for fb in 0..n_fb {
            let (r, c) = fb_at(fb);
            let mut pick = (u64::MAX, 0usize);
            for (i, &e) in entries.iter().enumerate().take(n_entries) {
                pick = pick.min((at(fb, e), i));
            }
            if let Some(v) = f.cdef_idx.get_mut(r * mi_cols + c) {
                *v = pick.1 as i8;
            }
        }
        Ok(())
    }

    /// The decoder's in-loop filters (spec 7.14, 7.15) on `fs.curr_frame` with the frame's
    /// header `fh`, as `decode_frame_wrapup` runs them: the loop filter in place, then CDEF into
    /// a new `CdefFrame`, which becomes `CurrFrame`. The stages go to `run`, as in
    /// [`Filters::search`].
    ///
    /// # Errors
    /// `Cancelled`, `AllocLimit` / `OutOfMemory` from `CdefFrame` and the bands.
    pub(crate) fn finish(
        &self,
        fs: &RwLock<FrameState>,
        run: Run<'_>,
        fh: &FrameHeader,
    ) -> Result<(), Error> {
        check_cancel(self.cancel)?;
        *write_lock(&self.hdr) = fh.clone();
        let ledger = Arc::clone(&read_lock(fs).ledger);
        *write_lock(&self.planes) = std::mem::take(&mut write_lock(fs).curr_frame);
        let r = self.filter_curr(fs, run, fh, &ledger);
        write_lock(fs).curr_frame = std::mem::take(&mut *write_lock(&self.planes));
        r
    }

    /// [`Filters::finish`] on `planes`, which holds `CurrFrame`.
    fn filter_curr(
        &self,
        fs: &RwLock<FrameState>,
        run: Run<'_>,
        fh: &FrameHeader,
        ledger: &Arc<Ledger>,
    ) -> Result<(), Error> {
        if lf_on(fh) {
            let planes = self.num_planes.min(read_lock(&self.planes).len());
            for plane in (0..planes).filter(|&p| lf_plane_on(fh, p)) {
                for pass in 0..2 {
                    self.filter_pass(run, plane, pass)?;
                }
            }
        }
        let on = {
            let (f, curr) = (read_lock(fs), read_lock(&self.planes));
            cdef_on(&f, &curr, self.seq, fh, &curr)
        };
        if on {
            // `CdefFrame` starts as a copy of `CurrFrame`, which the unfiltered blocks keep.
            let cdef = cdef_planes(&read_lock(&self.planes), ledger)?;
            *write_lock(&self.other) = cdef;
            run(Job::Cdef, self.bands)?;
            let out = std::mem::take(&mut *write_lock(&self.other));
            let old = std::mem::replace(&mut *write_lock(&self.planes), out);
            ledger.put_planes(old);
        }
        Ok(())
    }

    /// [`Job::Lf`] item `i`: the band's samples (rows `y0..y1` across the plane for the
    /// vertical edges, columns `x0..x1` down it for the horizontal edges, as the decoder's
    /// `lf_rows` and `lf_cols` take them) copied from `from`, filtered, then measured or copied
    /// into `to`. A single strip goes to [`Filters::lf_whole`].
    fn lf_item(&self, fs: &FrameState, job: Lf, i: usize) -> Result<(), Error> {
        let (plane, pass) = (job.plane, job.pass);
        if pass == 1 && self.strips == 1 {
            return self.lf_whole(fs, job);
        }
        let (sx, sy) = subsampling(fs, plane);
        let (rows, cols) = if pass == 0 {
            (16 * i..(16 * i + 16).min(fs.mi_rows), 0..fs.mi_cols)
        } else {
            let units = fs.mi_cols.div_ceil(16);
            let c1 = (16 * ((i + 1) * units / self.strips)).min(fs.mi_cols);
            (0..fs.mi_rows, 16 * (i * units / self.strips)..c1)
        };
        if cols.is_empty() {
            return Ok(());
        }
        let (mut buf, (x0, x1), (y0, y1)) = {
            let src = read_lock(self.set(job.from));
            let p = src.get(plane).ok_or(Error::Invalid("plane missing"))?;
            let (xs, ys) = if pass == 0 {
                ((0, p.stride), band_rows(i, self.bands, sy, p.height))
            } else {
                let x0 = ((cols.start * MI_SIZE) >> sx).min(p.stride);
                let x1 = if i + 1 == self.strips {
                    p.stride
                } else {
                    ((cols.end * MI_SIZE) >> sx).clamp(x0, p.stride)
                };
                ((x0, x1), (0, p.height))
            };
            let band = p.px.get(ys.0 * p.stride + xs.0..).unwrap_or_default();
            let (w, h) = (xs.1 - xs.0, ys.1 - ys.0);
            (Plane::copy_of(band, p.stride, w, h, &fs.ledger)?, xs, ys)
        };
        let mut v = View {
            stride: buf.stride,
            px: buf.px.as_mut_slice(),
            x0,
            y0,
        };
        let fh = read_lock(&self.hdr);
        loop_filter_rows(fs, &fh, plane, pass, rows, cols, &mut v, self.cancel)?;
        drop(fh);
        let w = x1 - x0;
        let Some(to) = job.to else {
            let band = (buf.px.as_slice(), buf.stride, x0, y0);
            let e = sse(fs, self.img, plane, band, (x0, y0, w, y1 - y0));
            if let Some(s) = lock(&self.sums).get_mut(i) {
                *s = e;
            }
            return Ok(());
        };
        let mut dst = write_lock(self.set(to));
        let p = dst.get_mut(plane).ok_or(Error::Invalid("plane missing"))?;
        for y in y0..y1 {
            let at = y * p.stride + x0;
            let row = buf.px.get((y - y0) * w..(y - y0 + 1) * w);
            match (p.px.get_mut(at..at + w), row) {
                (Some(d), Some(s)) => d.copy_from_slice(s),
                _ => return Err(Error::Invalid("plane smaller than its size")),
            }
        }
        Ok(())
    }

    /// The horizontal edges of [`Job::Lf`] as one strip (one thread, or a plane one 16-unit
    /// column wide): the whole plane, filtered in place in `to` (in `other` for a trial, which
    /// gets the plane of `from` first) and measured for a trial, so the stage copies no plane
    /// and charges nothing.
    fn lf_whole(&self, fs: &FrameState, job: Lf) -> Result<(), Error> {
        let plane = job.plane;
        let to = job.to.unwrap_or(Set::Other);
        let src = (job.from != to).then(|| read_lock(self.set(job.from)));
        let mut dst = write_lock(self.set(to));
        let p = dst.get_mut(plane).ok_or(Error::Invalid("plane missing"))?;
        if let Some(src) = &src {
            let s = src.get(plane).ok_or(Error::Invalid("plane missing"))?;
            if s.px.len() != p.px.len() {
                return Err(Error::Invalid("plane smaller than its size"));
            }
            p.px.copy_from_slice(&s.px);
        }
        drop(src);
        {
            let fh = read_lock(&self.hdr);
            let (rows, cols) = (0..fs.mi_rows, 0..fs.mi_cols);
            let mut v = View::of(p);
            loop_filter_rows(fs, &fh, plane, 1, rows, cols, &mut v, self.cancel)?;
        }
        if job.to.is_none() {
            let band = (p.px.as_slice(), p.stride, 0, 0);
            let e = sse(fs, self.img, plane, band, (0, 0, p.stride, p.height));
            if let Some(s) = lock(&self.sums).get_mut(0) {
                *s = e;
            }
        }
        Ok(())
    }

    /// CDEF of row band `b` with the header `fh`, as the decoder's `cdef_band`: a copy of the
    /// band's rows of each plane of `curr` (charged to the ledger) with the plane row it starts
    /// at, filtered when [`cdef_on`] holds (copies only, as `cdef_frame`, when it does not).
    fn cdef_band(
        &self,
        fs: &FrameState,
        fh: &FrameHeader,
        curr: &[Plane],
        b: usize,
    ) -> Result<Band, Error> {
        let mut bufs: Band = Default::default();
        for (plane, (p, buf)) in curr.iter().zip(&mut bufs).enumerate().take(fs.num_planes) {
            let (_, sy) = subsampling(fs, plane);
            let (y0, y1) = band_rows(b, self.bands, sy, p.height);
            let band = p.px.get(y0 * p.stride..).unwrap_or_default();
            let copy = Plane::copy_of(band, p.stride, p.stride, y1 - y0, &fs.ledger)?;
            *buf = Some((copy, y0));
        }
        if cdef_on(fs, curr, self.seq, fh, curr) {
            // At most 3 planes: the views live on the stack.
            let n = usize::from(self.seq.num_planes).min(curr.len()).min(3);
            let mut views: [View<'_>; 3] = std::array::from_fn(|_| View {
                px: &mut [],
                stride: 0,
                x0: 0,
                y0: 0,
            });
            for (v, (p, y0)) in views.iter_mut().zip(bufs.iter_mut().flatten()) {
                *v = View {
                    stride: p.stride,
                    px: p.px.as_mut_slice(),
                    x0: 0,
                    y0: *y0,
                };
            }
            let rows = 16 * b..(16 * b + 16).min(fs.mi_rows);
            cdef_rows(fs, curr, self.seq, fh, rows, &mut views[..n], self.cancel)?;
        }
        Ok(bufs)
    }

    /// [`Job::CdefTrial`] item `i`.
    fn cdef_trial(&self, fs: &FrameState, k: usize, i: usize) -> Result<(), Error> {
        let (j, b) = (i / self.bands, i % self.bands);
        let s = CDEF_STRENGTHS
            .get(j)
            .copied()
            .ok_or(Error::Invalid("CDEF candidate out of range"))?;
        let mut fh = read_lock(&self.hdr).clone();
        fh.cdef_y_pri_strength[0] = s >> 2;
        fh.cdef_y_sec_strength[0] = sec(s);
        fh.cdef_uv_pri_strength[0] = s >> 2;
        fh.cdef_uv_sec_strength[0] = sec(s);
        let bufs = self.cdef_band(fs, &fh, &read_lock(&self.planes), b)?;
        let fb_cols = fs.mi_cols.div_ceil(FB4);
        for c in 0..fb_cols {
            let mut e = [0u64; 2];
            for (plane, buf) in bufs.iter().enumerate().take(fs.num_planes.min(3)) {
                let Some((p, y0)) = buf else {
                    continue;
                };
                let (sx, sy) = subsampling(fs, plane);
                let (x, y) = ((c * FB4 * MI_SIZE) >> sx, (b * FB4 * MI_SIZE) >> sy);
                let band = (p.px.as_slice(), p.stride, 0, *y0);
                let region = (x, y, 64 >> sx, 64 >> sy);
                e[usize::from(plane > 0)] += sse(fs, self.img, plane, band, region);
            }
            let at = 2 * ((b * fb_cols + c) * k + j);
            if let Some(v) = lock(&self.err).get_mut(at..at + 2) {
                v.copy_from_slice(&e);
            }
        }
        Ok(())
    }

    /// [`Job::Cdef`] item `b`: the band of `CdefFrame`, from `CurrFrame` (`planes`) into
    /// `other`.
    fn cdef_final(&self, fs: &FrameState, b: usize) -> Result<(), Error> {
        let bufs = {
            let fh = read_lock(&self.hdr);
            self.cdef_band(fs, &fh, &read_lock(&self.planes), b)?
        };
        let mut out = write_lock(&self.other);
        for (p, buf) in out.iter_mut().zip(&bufs) {
            let Some((buf, y0)) = buf else {
                continue;
            };
            let at = y0 * p.stride;
            p.px.get_mut(at..at + buf.px.len())
                .ok_or(Error::Invalid("plane smaller than its size"))?
                .copy_from_slice(&buf.px);
        }
        Ok(())
    }
}

/// The deblocking stage of pass `pass` of `plane` from `from` into `to` (`None`: measured).
fn lf(plane: usize, pass: usize, from: Set, to: Option<Set>) -> Job {
    Job::Lf(Lf {
        plane,
        pass,
        from,
        to,
    })
}

/// The `sec_strength` of a [`CDEF_STRENGTHS`] entry (3 meaning 4).
fn sec(s: u8) -> u8 {
    if s & 3 == 3 { 4 } else { s & 3 }
}

/// The level in 0..=63 of least `cost`: 0 and every 8th level, then steps of 4, 2 and 1 on
/// each side of the best so far. Ties go to the lower level.
fn best_level(mut cost: impl FnMut(u8) -> Result<u64, Error>) -> Result<u8, Error> {
    let mut best = (cost(0)?, 0u8);
    for l in (8..64).step_by(8) {
        best = best.min((cost(l)?, l));
    }
    for step in [4u8, 2, 1] {
        let at = best.1;
        for l in [at.saturating_sub(step), at + step] {
            if l != at && l <= 63 {
                best = best.min((cost(l)?, l));
            }
        }
    }
    Ok(best.1)
}

/// The squared error of plane `plane` of the frame, whose samples (or a band of them) `p`
/// holds, against the source over the `w` x `h` samples at (`x0`, `y0`), clipped to the image.
fn sse(
    fs: &FrameState,
    img: &Image<'_>,
    plane: usize,
    (px, px_stride, ox, oy): Samples<'_>,
    (x0, y0, w, h): (usize, usize, usize, usize),
) -> u64 {
    let (sx, sy) = subsampling(fs, plane);
    let pw = (img.width as usize + sx) >> sx;
    let ph = (img.height as usize + sy) >> sy;
    let (Some(&src), Some(&stride)) = (img.planes.get(plane), img.strides.get(plane)) else {
        return 0;
    };
    let x1 = x0.saturating_add(w).min(pw);
    let (Some(dx), Some(n)) = (x0.checked_sub(ox), x1.checked_sub(x0)) else {
        return 0;
    };
    let mut s = 0u64;
    for y in y0..y0.saturating_add(h).min(ph) {
        let Some(dy) = y.checked_sub(oy) else {
            continue;
        };
        let at = dy * px_stride + dx;
        let a = px.get(at..at + n);
        let b = src.get(y * stride + x0..y * stride + x1);
        if let (Some(a), Some(b)) = (a, b) {
            for (&a, &b) in a.iter().zip(b) {
                let e = u64::from(a.abs_diff(b));
                s += e * e;
            }
        }
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cdef::{cdef_alloc, cdef_frame};
    use crate::enc::Layout;
    use crate::enc::api::{DebugHooks, EncodeOptions, encode_frame};
    use crate::enc::headers::{SeqParams, sequence_header};
    use crate::enc::rdo::lambda;
    use crate::lf::loop_filter_frame;
    use crate::parallel::with_team;
    use crate::{ColorInfo, Limits};

    /// `(width, height, layout, bit_depth)`: 4, 3 and 2 units of 16 mode info columns (so 4
    /// threads take 4, 3 and 2 column strips), and 3 row bands (the last of 2 mode info rows),
    /// 2 and 1.
    const FORMATS: [(u32, u32, Layout, u8); 3] = [
        (200, 136, Layout::Yuv420, 8),
        (136, 72, Layout::Yuv444, 10),
        (72, 40, Layout::Mono, 8),
    ];

    /// The planes of a `w` x `h` image: steps on the left half, a gradient with noise on the
    /// right, so the filters have edges to work on.
    fn planes(w: u32, h: u32, layout: Layout, bit_depth: u8) -> Vec<Vec<u16>> {
        let np = if layout == Layout::Mono { 1 } else { 3 };
        let sub = usize::from(layout == Layout::Yuv420);
        let mut x = 0x2545_f491_4f6c_dd1du64;
        let mut out = Vec::new();
        for p in 0..np {
            let s = if p == 0 { 0 } else { sub };
            let (pw, ph) = ((w as usize + s) >> s, (h as usize + s) >> s);
            let mut v = Vec::new();
            for i in 0..pw * ph {
                let (cx, cy) = (i % pw, i / pw);
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                let n = if cx < pw / 2 {
                    60 + 100 * ((cx / 5 + cy / 7) % 2)
                } else {
                    40 + cx + cy / 2 + (x % 9) as usize
                };
                v.push((n.min(255) << (bit_depth - 8)) as u16);
            }
            out.push(v);
        }
        out
    }

    fn image(w: u32, h: u32, layout: Layout, bit_depth: u8, planes: &[Vec<u16>]) -> Image<'_> {
        let sub = usize::from(layout == Layout::Yuv420);
        let mut pl: [&[u16]; 3] = [&[]; 3];
        let mut strides = [0usize; 3];
        for (p, v) in planes.iter().enumerate() {
            let s = if p == 0 { 0 } else { sub };
            pl[p] = v;
            strides[p] = (w as usize + s) >> s;
        }
        Image {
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
        }
    }

    /// `img` coded with the filters off (`DebugHooks::no_filters`) at quality 30: the frame
    /// state (mode info and the reconstruction), its header, the sequence header and the
    /// header parameters.
    fn pass1(img: &Image<'_>) -> (FrameState, FrameHeader, SequenceHeader, FrameParams) {
        let opts = EncodeOptions {
            quality: 30,
            ..EncodeOptions::default()
        };
        let hooks = DebugHooks {
            no_filters: true,
            ..DebugHooks::default()
        };
        let (limits, cancel) = (Limits::default(), AtomicBool::new(false));
        let r = encode_frame(img, &opts, &[], &limits, &cancel, &hooks);
        let (_, out) = r.unwrap();
        let sp = SeqParams {
            width: img.width,
            height: img.height,
            bit_depth: img.bit_depth,
            layout: img.layout,
            color: img.color,
            still_picture: true,
            level: None,
            order_hints: false,
            ref_frame_mvs: false,
        };
        let payload = sequence_header(&sp).unwrap();
        let seq = SequenceHeader::parse(&payload, 0).unwrap();
        (out.fs, out.fh, seq, out.fp)
    }

    /// `lead` with a team of `threads` threads whose items are those of `f` on `fs`.
    fn on_team<R>(
        threads: usize,
        fs: &RwLock<FrameState>,
        f: &Filters<'_>,
        lead: impl FnOnce(Run<'_>) -> R,
    ) -> R {
        let item = |job: Job, i: usize| f.item(&read_lock(fs), job, i);
        let item: &(dyn Fn(Job, usize) -> Result<(), Error> + Sync) = &item;
        with_team(threads, item, |team| lead(&|job, n| team.run(job, n)))
    }

    fn samples(planes: &[Plane]) -> Vec<Vec<u16>> {
        planes.iter().map(|p| p.px.clone()).collect()
    }

    /// A deblocking trial as the search made it before the bands: the passes of one search
    /// (pass `pass` of luma, both of chroma) on a copy of plane `plane` of `d`, each over the
    /// whole plane in one call, then the squared error of the whole plane.
    fn whole_trial(
        fs: &FrameState,
        fh: &FrameHeader,
        img: &Image<'_>,
        plane: usize,
        pass: usize,
        d: &[Plane],
    ) -> u64 {
        let p = &d[plane];
        let q = Plane::copy_of(&p.px, p.stride, p.stride, p.height, &fs.ledger);
        let mut q = q.unwrap();
        let cancel = AtomicBool::new(false);
        let passes = if plane == 0 { pass..pass + 1 } else { 0..2 };
        for pass in passes {
            let (rows, cols) = (0..fs.mi_rows, 0..fs.mi_cols);
            let mut v = View::of(&mut q);
            let r = loop_filter_rows(fs, fh, plane, pass, rows, cols, &mut v, &cancel);
            assert_eq!(r, Ok(()));
        }
        let all = (0, 0, usize::MAX, usize::MAX);
        sse(fs, img, plane, (q.px.as_slice(), q.stride, 0, 0), all)
    }

    /// The CDEF search's error table as the search made it before the bands: per candidate a
    /// copy of `d`, one `cdef_frame` over the whole frame, then the error of each 64x64.
    fn whole_cdef_table(
        fs: &FrameState,
        seq: &SequenceHeader,
        fh: &FrameHeader,
        img: &Image<'_>,
        d: &[Plane],
        k: usize,
    ) -> Vec<u64> {
        let (fb_rows, fb_cols) = (fs.mi_rows.div_ceil(FB4), fs.mi_cols.div_ceil(FB4));
        let mut err = vec![0u64; fb_rows * fb_cols * 2 * k];
        let cancel = AtomicBool::new(false);
        for (j, &s) in CDEF_STRENGTHS.iter().take(k).enumerate() {
            let mut fh = fh.clone();
            fh.cdef_y_pri_strength[0] = s >> 2;
            fh.cdef_y_sec_strength[0] = sec(s);
            fh.cdef_uv_pri_strength[0] = s >> 2;
            fh.cdef_uv_sec_strength[0] = sec(s);
            let mut work = cdef_planes(d, &fs.ledger).unwrap();
            cdef_frame(fs, d, seq, &fh, &mut work, &cancel).unwrap();
            for fb in 0..fb_rows * fb_cols {
                let (r, c) = (fb / fb_cols * FB4, fb % fb_cols * FB4);
                for (plane, p) in work.iter().enumerate().take(fs.num_planes.min(3)) {
                    let (sx, sy) = subsampling(fs, plane);
                    let region = ((c * 4) >> sx, (r * 4) >> sy, 64 >> sx, 64 >> sy);
                    let at = 2 * (fb * k + j) + usize::from(plane > 0);
                    err[at] += sse(fs, img, plane, (p.px.as_slice(), p.stride, 0, 0), region);
                }
            }
        }
        err
    }

    /// Checks the deblocking trials and the CDEF error table of `f`, its stages on `run`,
    /// against the whole-frame filters, on the reconstruction of `fs`.
    fn check_trials(
        f: &Filters<'_>,
        fs: &RwLock<FrameState>,
        seq: &SequenceHeader,
        run: Run<'_>,
        what: &str,
    ) {
        {
            let s = read_lock(fs);
            *write_lock(&f.planes) = cdef_planes(&s.curr_frame, &s.ledger).unwrap();
            *write_lock(&f.other) = cdef_planes(&s.curr_frame, &s.ledger).unwrap();
        }
        for (plane, pass) in [(0, 0), (0, 1), (1, 0), (2, 0)] {
            if plane >= f.num_planes {
                continue;
            }
            let i = if plane == 0 { pass } else { plane + 1 };
            let mut seen = Vec::new();
            for level in [0, 7, 22, 63] {
                write_lock(&f.hdr).loop_filter_level[i] = level;
                let got = f.trial(run, plane, pass).unwrap();
                let (s, hdr, d) = (read_lock(fs), read_lock(&f.hdr), read_lock(&f.planes));
                let want = whole_trial(&s, &hdr, f.img, plane, pass, &d);
                assert_eq!(got, want, "{what}: {plane} {pass} {level}");
                seen.push(got);
            }
            if plane == 0 {
                assert!(seen.iter().any(|&e| e != seen[0]), "{what}: {seen:?}");
            }
            write_lock(&f.hdr).loop_filter_level[i] = 0;
        }
        let k = CDEF_STRENGTHS.len();
        let n_fb = {
            let mut s = write_lock(fs);
            let (rows, cols) = (s.mi_rows.div_ceil(FB4), s.mi_cols.div_ceil(FB4));
            for fb in 0..rows * cols {
                let at = fb / cols * FB4 * s.mi_cols + fb % cols * FB4;
                s.cdef_idx[at] = 0;
            }
            rows * cols
        };
        {
            let mut hdr = write_lock(&f.hdr);
            hdr.cdef_damping = 3 + (hdr.base_q_idx >> 6);
            hdr.cdef_bits = 0;
        }
        *lock(&f.err) = vec![0; n_fb * 2 * k];
        run(Job::CdefTrial { k }, k * f.bands).unwrap();
        let got = std::mem::take(&mut *lock(&f.err));
        let (s, hdr, d) = (read_lock(fs), read_lock(&f.hdr), read_lock(&f.planes));
        let want = whole_cdef_table(&s, seq, &hdr, f.img, &d, k);
        assert!(got == want, "{what}: CDEF errors");
        let luma = |fb: usize, j: usize| want[2 * (fb * k + j)];
        let differs = |fb: usize| (1..k).any(|j| luma(fb, j) != luma(fb, 0));
        assert!((0..n_fb).any(differs), "{what}: CDEF changed nothing");
    }

    /// The banded deblocking trials and CDEF error table of the search equal those of the
    /// whole-frame filters it ran before the bands, and the search sets the same parameters
    /// and `cdef_idx`, at 1, 2, 3 and 4 threads.
    #[test]
    fn search_bands_match_the_whole_frame() {
        let cancel = AtomicBool::new(false);
        for (w, h, layout, bit_depth) in FORMATS {
            let px = planes(w, h, layout, bit_depth);
            let img = image(w, h, layout, bit_depth, &px);
            let mut searched = Vec::new();
            for threads in 1..=4 {
                let what = format!("{w}x{h} {layout:?} {threads} threads");
                let (fs, fh, seq, _) = pass1(&img);
                let f = Filters::new(&fs, &img, &seq, &fh, &cancel, threads);
                let (f, fs) = (f.unwrap(), RwLock::new(fs));
                on_team(threads, &fs, &f, |run| {
                    check_trials(&f, &fs, &seq, run, &what)
                });
                // The whole search, on a new frame state.
                let (fs, fh, seq, mut fp) = pass1(&img);
                let f = Filters::new(&fs, &img, &seq, &fh, &cancel, threads);
                let (f, fs) = (f.unwrap(), RwLock::new(fs));
                let lambda = lambda(fh.base_q_idx, seq.bit_depth);
                let r = on_team(threads, &fs, &f, |run| {
                    f.search(&fs, run, Speed::Default, lambda, &mut fp)
                });
                assert_eq!(r, Ok(()), "{what}");
                let cdef_idx = fs.into_inner().unwrap().cdef_idx;
                let params = (fp.loop_filter_level, fp.cdef_bits, fp.cdef_y, fp.cdef_uv);
                searched.push((params, cdef_idx));
            }
            let what = format!("{w}x{h} {layout:?}");
            assert!(searched.windows(2).all(|s| s[0] == s[1]), "{what}");
        }
    }

    /// The banded final filters give the samples of the whole-frame `loop_filter_frame` and
    /// `cdef_alloc` at 1, 2, 3 and 4 threads, with every level on and two CDEF strengths.
    #[test]
    fn final_bands_match_the_whole_frame() {
        let cancel = AtomicBool::new(false);
        for (w, h, layout, bit_depth) in FORMATS {
            let px = planes(w, h, layout, bit_depth);
            let img = image(w, h, layout, bit_depth, &px);
            let setup = || {
                let (mut fs, mut fh, seq, _) = pass1(&img);
                fh.loop_filter_level = [24, 17, 9, 5];
                fh.cdef_bits = 1;
                fh.cdef_damping = 4;
                fh.cdef_y_pri_strength[..2].copy_from_slice(&[4, 9]);
                fh.cdef_y_sec_strength[..2].copy_from_slice(&[2, 1]);
                fh.cdef_uv_pri_strength[..2].copy_from_slice(&[3, 0]);
                fh.cdef_uv_sec_strength[..2].copy_from_slice(&[4, 2]);
                // Every other 64x64 that is not all skip (-1) on entry 1.
                let (rows, cols) = (fs.mi_rows.div_ceil(FB4), fs.mi_cols.div_ceil(FB4));
                for fb in 0..rows * cols {
                    let at = fb / cols * FB4 * fs.mi_cols + fb % cols * FB4;
                    if fs.cdef_idx[at] >= 0 {
                        fs.cdef_idx[at] = (fb % 2) as i8;
                    }
                }
                (fs, fh, seq)
            };
            let what = format!("{w}x{h} {layout:?}");
            let (mut fs, fh, seq) = setup();
            assert!(
                cdef_on(&fs, &fs.curr_frame, &seq, &fh, &fs.curr_frame),
                "{what}"
            );
            let before = samples(&fs.curr_frame);
            loop_filter_frame(&mut fs, &seq, &fh, &cancel).unwrap();
            let want = samples(&cdef_alloc(&fs, &seq, &fh, &cancel).unwrap());
            assert!(want != before, "{what}: the filters changed nothing");
            for threads in 1..=4 {
                let (fs, fh, seq) = setup();
                let f = Filters::new(&fs, &img, &seq, &fh, &cancel, threads);
                let (f, fs) = (f.unwrap(), RwLock::new(fs));
                let r = on_team(threads, &fs, &f, |run| f.finish(&fs, run, &fh));
                assert_eq!(r, Ok(()), "{what}: {threads} threads");
                let got = samples(&fs.into_inner().unwrap().curr_frame);
                assert!(got == want, "{what}: {threads} threads");
            }
        }
    }
}
