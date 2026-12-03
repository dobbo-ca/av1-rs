//! The in-loop filter search, between pass 1 (decisions and reconstruction) and pass 2 (the
//! symbols with `cdef_idx`): the deblocking levels, then the CDEF strengths, that bring the
//! reconstruction closest to the source (least sum of squared errors). Each trial is the
//! decoder's own filter (`crate::lf::loop_filter_rows`, `crate::cdef::cdef_frame`) run on a copy
//! of `CurrFrame`, with a copy of the frame header holding the trial values.
//!
//! The CDEF part follows the shape of libaom's `av1_cdef_search` (`av1/encoder/pickcdef.c`,
//! BSD-2-Clause, see NOTICE): the error of every 64x64 for every candidate strength, then a
//! greedy pick of the `1 << cdef_bits` strengths, and `cdef_bits` by rate and distortion;
//! the damping is libaom's `3 + (base_q_idx >> 6)`.

use super::headers::FrameParams;
use super::rdo::rd_cost;
use super::{Image, Speed};
use crate::cdef::{cdef_frame, cdef_planes};
use crate::decoder::check_cancel;
use crate::error::Error;
use crate::frame::{Charged, FrameState, Plane, View};
use crate::header::FrameHeader;
use crate::lf::loop_filter_rows;
use crate::seq::SequenceHeader;
use std::ops::Range;
use std::sync::atomic::AtomicBool;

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

/// Sets the loop filter levels and the CDEF parameters of `fp` for the reconstruction in
/// `fs.curr_frame`, which it leaves as it is, and stores each 64x64's `cdef_idx` in
/// `fs.cdef_idx`. `fh` is the header the reconstruction was made with (filters off), `lambda`
/// the RD multiplier, which prices the `cdef_idx` and strength bits.
///
/// # Errors
/// `Cancelled` (checked before each stage and each trial), `AllocLimit` / `OutOfMemory` from
/// the two frame copies and the error table.
pub(crate) fn search(
    fs: &mut FrameState,
    seq: &SequenceHeader,
    fh: &FrameHeader,
    img: &Image<'_>,
    speed: Speed,
    lambda: u64,
    fp: &mut FrameParams,
    cancel: &AtomicBool,
) -> Result<(), Error> {
    check_cancel(cancel)?;
    let mut fh = fh.clone();
    // `d` becomes the deblocked frame; `work` holds each trial.
    let mut d = cdef_planes(&fs.curr_frame, &fs.ledger)?;
    let mut work = cdef_planes(&fs.curr_frame, &fs.ledger)?;
    fp.loop_filter_sharpness = 0;
    fh.loop_filter_sharpness = 0;
    fp.loop_filter_level = deblock(fs, &mut fh, img, &mut d, &mut work, cancel)?;
    check_cancel(cancel)?;
    cdef(
        fs, seq, &mut fh, img, speed, lambda, &d, &mut work, fp, cancel,
    )
}

/// The deblocking levels (`loop_filter_level[ 0..4 ]`), each searched by [`best_level`] on the
/// frame as the levels before it leave it: luma vertical edges, luma horizontal edges, then U
/// and V (both passes), which are filtered only when a luma level is not 0. Leaves `d`
/// deblocked with them and `fh` holding them.
fn deblock(
    fs: &FrameState,
    fh: &mut FrameHeader,
    img: &Image<'_>,
    d: &mut [Plane],
    work: &mut [Plane],
    cancel: &AtomicBool,
) -> Result<[u8; 4], Error> {
    let mut levels = [0u8; 4];
    let planes = fs.num_planes.min(d.len()).min(work.len()).min(3);
    for plane in 0..planes {
        if plane > 0 && levels[0] == 0 && levels[1] == 0 {
            break;
        }
        let searches = if plane == 0 { 2 } else { 1 };
        for pass in 0..searches {
            // The level and the passes it filters: each luma pass on its own, both passes of
            // a chroma plane.
            let (i, passes) = if plane == 0 {
                (pass, pass..pass + 1)
            } else {
                (plane + 1, 0..2)
            };
            let best = best_level(|l| {
                fh.loop_filter_level[i] = l;
                let (src, dst) = (&d[plane], &mut work[plane]);
                if dst.px.len() == src.px.len() {
                    dst.px.copy_from_slice(&src.px);
                }
                filter(fs, fh, plane, passes.clone(), dst, cancel)?;
                Ok(sse(fs, img, plane, dst, (0, 0, usize::MAX, usize::MAX)))
            })?;
            levels[i] = best;
            fh.loop_filter_level[i] = best;
            filter(fs, fh, plane, passes, &mut d[plane], cancel)?;
        }
    }
    Ok(levels)
}

/// The deblocking passes `passes` (0: vertical edges, 1: horizontal edges) of `plane` on `p`
/// at the levels of `fh`, by the decoder's `loop_filter_rows` over the whole frame.
fn filter(
    fs: &FrameState,
    fh: &FrameHeader,
    plane: usize,
    passes: Range<usize>,
    p: &mut Plane,
    cancel: &AtomicBool,
) -> Result<(), Error> {
    for pass in passes {
        let (rows, cols) = (0..fs.mi_rows, 0..fs.mi_cols);
        loop_filter_rows(fs, fh, plane, pass, rows, cols, &mut View::of(p), cancel)?;
    }
    Ok(())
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

/// The squared error of `p`, plane `plane` of the frame, against the source over the `w` x
/// `h` samples at (`x0`, `y0`), clipped to the image.
fn sse(
    fs: &FrameState,
    img: &Image<'_>,
    plane: usize,
    p: &Plane,
    (x0, y0, w, h): (usize, usize, usize, usize),
) -> u64 {
    let (sx, sy) = if plane > 0 {
        (fs.subsampling_x, fs.subsampling_y)
    } else {
        (0, 0)
    };
    let pw = (img.width as usize + sx) >> sx;
    let ph = (img.height as usize + sy) >> sy;
    let (Some(&src), Some(&stride)) = (img.planes.get(plane), img.strides.get(plane)) else {
        return 0;
    };
    let x1 = x0.saturating_add(w).min(pw);
    let mut s = 0u64;
    for y in y0..y0.saturating_add(h).min(ph) {
        let a = p.px.get(y * p.stride + x0..y * p.stride + x1);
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

/// The CDEF search on the deblocked frame `d`: the luma and the chroma error of every 64x64
/// with each candidate of [`CDEF_STRENGTHS`] (one `cdef_frame` per candidate, every 64x64 on
/// entry 0), the greedy pick of up to 8 (luma, chroma) entries, each the pair that lowers the
/// summed error most after the ones before it, and the `cdef_bits` (0 to 3, the first
/// `1 << cdef_bits` entries) of least `D + lambda * R`, `R` the `cdef_idx` literals and the
/// strength fields. Ties go to the earlier candidate and the fewer bits. Writes the result to
/// `fp` and each 64x64's best entry to `fs.cdef_idx`.
fn cdef(
    fs: &mut FrameState,
    seq: &SequenceHeader,
    fh: &mut FrameHeader,
    img: &Image<'_>,
    speed: Speed,
    lambda: u64,
    d: &[Plane],
    work: &mut [Plane],
    fp: &mut FrameParams,
    cancel: &AtomicBool,
) -> Result<(), Error> {
    let k = if speed == Speed::Fast { 8 } else { 16 };
    let np = fs.num_planes.min(3);
    let k_uv = if np > 1 { k } else { 1 };
    let (fb_rows, fb_cols) = (fs.mi_rows.div_ceil(FB4), fs.mi_cols.div_ceil(FB4));
    let n_fb = fb_rows.checked_mul(fb_cols).ok_or(Error::AllocLimit)?;
    let mi_cols = fs.mi_cols;
    let fb_at = |fb: usize| (fb / fb_cols * FB4, fb % fb_cols * FB4);
    for fb in 0..n_fb {
        let (r, c) = fb_at(fb);
        if let Some(v) = fs.cdef_idx.get_mut(r * mi_cols + c) {
            *v = 0;
        }
    }
    let damping_minus_3 = fh.base_q_idx >> 6;
    fh.cdef_damping = damping_minus_3 + 3;
    fh.cdef_bits = 0;
    let sec = |s: u8| if s & 3 == 3 { 4 } else { s & 3 };
    // The error of 64x64 `fb` with candidate `j`, at `2 * (fb * k + j)` (luma) and the entry
    // after it (chroma).
    let mut charged = Charged::new(&fs.ledger);
    let n = n_fb.checked_mul(2 * k).ok_or(Error::AllocLimit)?;
    let mut err: Vec<u64> = charged.vec(n)?;
    let mut best_fb: Vec<u64> = charged.vec(n_fb)?;
    for (j, &s) in CDEF_STRENGTHS.iter().take(k).enumerate() {
        check_cancel(cancel)?;
        fh.cdef_y_pri_strength[0] = s >> 2;
        fh.cdef_y_sec_strength[0] = sec(s);
        fh.cdef_uv_pri_strength[0] = s >> 2;
        fh.cdef_uv_sec_strength[0] = sec(s);
        for (o, p) in work.iter_mut().zip(d) {
            if o.px.len() == p.px.len() {
                o.px.copy_from_slice(&p.px);
            }
        }
        cdef_frame(fs, d, seq, fh, work, cancel)?;
        for fb in 0..n_fb {
            let (r, c) = fb_at(fb);
            let mut e = [0u64; 2];
            for (plane, p) in work.iter().enumerate().take(np) {
                let (sx, sy) = if plane > 0 {
                    (fs.subsampling_x, fs.subsampling_y)
                } else {
                    (0, 0)
                };
                let (x, y, side) = ((c * 4) >> sx, (r * 4) >> sy, (64 >> sx, 64 >> sy));
                e[usize::from(plane > 0)] += sse(fs, img, plane, p, (x, y, side.0, side.1));
            }
            if let Some(v) = err.get_mut(2 * (fb * k + j)..2 * (fb * k + j) + 2) {
                v.copy_from_slice(&e);
            }
        }
    }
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
    for fb in 0..n_fb {
        let (r, c) = fb_at(fb);
        let mut pick = (u64::MAX, 0usize);
        for (i, &e) in entries.iter().enumerate().take(n_entries) {
            pick = pick.min((at(fb, e), i));
        }
        if let Some(v) = fs.cdef_idx.get_mut(r * mi_cols + c) {
            *v = pick.1 as i8;
        }
    }
    Ok(())
}
