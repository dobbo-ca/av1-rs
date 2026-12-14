//! Motion field estimation (spec 7.9), a frame stage before the tiles of a frame with
//! `use_ref_frame_mvs`, and motion field motion vector storage (7.19), at the end of an inter
//! frame. Order hints wrap at `OrderHintBits`, so every distance goes through
//! `get_relative_dist`.
//!
//! 7.19 writes `MfRefFrames` and `MfMvs` for every 4x4, but the projection (7.9.2) reads only
//! row `2 * y8 + 1` and column `2 * x8 + 1` (`MiRows` and `MiCols` are even), so [`MvField`]
//! keeps one entry per 8x8. A frame with `FrameIsIntra` saves none: 7.9.2 never projects from a
//! `KEY_FRAME` or an `INTRA_ONLY_FRAME`.

use crate::consts::*;
use crate::decoder::check_cancel;
use crate::error::Error;
use crate::frame::{FrameState, RefFrame};
use crate::header::{FrameHeader, RefInfo, get_relative_dist};
use crate::mvpred::{clip3, round2_signed};
use crate::seq::SequenceHeader;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

/// `-1 << 15`, the component value of an entry of `MotionFieldMvs` that no projection wrote.
pub(crate) const INVALID_MV: i16 = i16::MIN;

/// `Div_Mult` (spec 7.9.3).
const DIV_MULT: [i32; 32] = [
    0, 16384, 8192, 5461, 4096, 3276, 2730, 2340, 2048, 1820, 1638, 1489, 1365, 1260, 1170, 1092,
    1024, 963, 910, 862, 819, 780, 744, 712, 682, 655, 630, 606, 585, 564, 546, 528,
];

/// `SavedRefFrames` and `SavedMvs` of a frame (spec 7.19, 7.20) at row `2 * y8 + 1`, column
/// `2 * x8 + 1` of each 8x8, index `y8 * ( MiCols >> 1 ) + x8`.
#[derive(Debug)]
pub(crate) struct MvField {
    /// `MfRefFrames`: `NONE`, or `LAST_FRAME` to `ALTREF_FRAME`.
    pub ref_frames: Vec<i8>,
    /// `MfMvs`, `[ row, col ]`, each component within `REFMVS_LIMIT`.
    pub mvs: Vec<[i16; 2]>,
}

/// Spec 7.19 motion field motion vector storage for the frame of header `h` decoded into `fs`:
/// fills `fs.saved.mv_field`, which [`FrameState::prepare_saved`] made for an inter frame. Does
/// nothing without one (an intra frame).
///
/// `RefOrderHint[ ref_frame_idx[ r - LAST_FRAME ] ]` of the spec is `OrderHints[ r ]`: the header
/// sets one from the other, and the slots do not change before 7.20.
pub(crate) fn motion_field_storage(fs: &mut FrameState, h: &FrameHeader, seq: &SequenceHeader) {
    let Some(mut field) = fs.saved.mv_field.take() else {
        return;
    };
    let (h8, w8) = (fs.mi_rows >> 1, fs.mi_cols >> 1);
    let limit = REFMVS_LIMIT as u16;
    for y8 in 0..h8 {
        for x8 in 0..w8 {
            let idx = (2 * y8 + 1) * fs.mi_cols + 2 * x8 + 1;
            let mut out = (NONE, [0i16; 2]);
            for list in 0..2 {
                let r = fs.ref_frame(idx, list);
                if r <= INTRA_FRAME as i8 {
                    continue;
                }
                let hint = h.order_hints.get(r as usize).copied().unwrap_or_default();
                if get_relative_dist(seq, hint, h.order_hint) < 0 {
                    let mv = fs.mvs.get(idx).map_or([0; 2], |m| m[list]);
                    if mv[0].unsigned_abs() <= limit && mv[1].unsigned_abs() <= limit {
                        out = (r, mv);
                    }
                }
            }
            let k = y8 * w8 + x8;
            if let (Some(r), Some(m)) = (field.v.ref_frames.get_mut(k), field.v.mvs.get_mut(k)) {
                (*r, *m) = out;
            }
        }
    }
    fs.saved.mv_field = Some(field);
}

/// Spec 7.9 motion field estimation for the frame of header `h`: `MotionFieldMvs` into `mf`
/// (`REFS_PER_FRAME` fields of `MiRows >> 1` x `MiCols >> 1`, from `LAST_FRAME` on), from the
/// references `info` and `frames`, indexed like `ref_frame_idx`. `cancel` is checked per row of
/// each projection.
///
/// # Errors
/// `Cancelled`; `Invalid` for a reference that 7.9.2 projects from without a saved MV field
/// (every inter frame saves one).
pub(crate) fn motion_field_estimation(
    h: &FrameHeader,
    seq: &SequenceHeader,
    info: &[RefInfo; REFS_PER_FRAME],
    frames: &[Arc<RefFrame>; REFS_PER_FRAME],
    mf: &mut [[i16; 2]],
    cancel: &AtomicBool,
) -> Result<(), Error> {
    mf.fill([INVALID_MV; 2]);
    let p = Projection {
        h,
        seq,
        info,
        frames,
    };
    let dist = |a: u32| get_relative_dist(seq, a, h.order_hint);
    let hints = &h.order_hints;
    // lastIdx is ref_frame_idx[ 0 ]: the first reference.
    if info[0].saved_order_hints[ALTREF_FRAME] != hints[GOLDEN_FRAME] {
        p.project(LAST_FRAME, -1, mf, cancel)?;
    }
    let mut ref_stamp = MFMV_STACK_SIZE as i32 - 2;
    if dist(hints[BWDREF_FRAME]) > 0 && p.project(BWDREF_FRAME, 1, mf, cancel)? {
        ref_stamp -= 1;
    }
    if dist(hints[ALTREF2_FRAME]) > 0 && p.project(ALTREF2_FRAME, 1, mf, cancel)? {
        ref_stamp -= 1;
    }
    if dist(hints[ALTREF_FRAME]) > 0 && ref_stamp >= 0 && p.project(ALTREF_FRAME, 1, mf, cancel)? {
        ref_stamp -= 1;
    }
    if ref_stamp >= 0 {
        p.project(LAST2_FRAME, -1, mf, cancel)?;
    }
    Ok(())
}

/// What the projections of one frame read.
struct Projection<'a> {
    h: &'a FrameHeader,
    seq: &'a SequenceHeader,
    info: &'a [RefInfo; REFS_PER_FRAME],
    frames: &'a [Arc<RefFrame>; REFS_PER_FRAME],
}

impl Projection<'_> {
    /// Spec 7.9.2 projection process from reference `src` with `dstSign` `dst_sign`; false
    /// (nothing written) for a source of another size or of an intra frame type.
    fn project(
        &self,
        src: usize,
        dst_sign: i32,
        mf: &mut [[i16; 2]],
        cancel: &AtomicBool,
    ) -> Result<bool, Error> {
        let h = self.h;
        let i = src - LAST_FRAME;
        let (Some(inf), Some(frame)) = (self.info.get(i), self.frames.get(i)) else {
            return Ok(false);
        };
        if inf.ref_mi_rows != h.mi_rows
            || inf.ref_mi_cols != h.mi_cols
            || inf.ref_frame_type == INTRA_ONLY_FRAME
            || inf.ref_frame_type == KEY_FRAME
        {
            return Ok(false);
        }
        let Some(field) = &frame.saved.mv_field else {
            return Err(Error::Invalid("reference without a motion field"));
        };
        let (w8, h8) = ((h.mi_cols >> 1) as usize, (h.mi_rows >> 1) as usize);
        let (src_refs, src_mvs) = (&field.v.ref_frames, &field.v.mvs);
        let dist = |a: u32, b: u32| get_relative_dist(self.seq, a, b);
        let src_hint = h.order_hints[src];
        let ref_to_cur = dist(src_hint, h.order_hint);
        let max = MAX_FRAME_DISTANCE as i32;
        for y8 in 0..h8 {
            check_cancel(cancel)?;
            for x8 in 0..w8 {
                let k = y8 * w8 + x8;
                let (Some(&src_ref), Some(&mv)) = (src_refs.get(k), src_mvs.get(k)) else {
                    continue;
                };
                if src_ref <= INTRA_FRAME as i8 {
                    continue;
                }
                let Some(&saved_hint) = inf.saved_order_hints.get(src_ref as usize) else {
                    continue;
                };
                let ref_offset = dist(src_hint, saved_hint);
                if ref_to_cur.abs() > max || ref_offset.abs() > max || ref_offset <= 0 {
                    continue;
                }
                let proj = get_mv_projection(mv, ref_to_cur * dst_sign, ref_offset);
                let Some((pos_y8, pos_x8)) = get_block_position(h, x8, y8, dst_sign, proj) else {
                    continue;
                };
                for (dst, &dst_hint) in h.order_hints.iter().enumerate().skip(LAST_FRAME) {
                    let ref_to_dst = dist(h.order_hint, dst_hint);
                    let k = ((dst - LAST_FRAME) * h8 + pos_y8) * w8 + pos_x8;
                    if let Some(out) = mf.get_mut(k) {
                        *out = get_mv_projection(mv, ref_to_dst, ref_offset);
                    }
                }
            }
        }
        Ok(true)
    }
}

/// Spec 7.9.3 get MV projection process. `denominator` is positive.
fn get_mv_projection(mv: [i16; 2], numerator: i32, denominator: i32) -> [i16; 2] {
    let max = MAX_FRAME_DISTANCE as i32;
    let den = denominator.clamp(0, max) as usize;
    let num = i64::from(clip3(-max, max, numerator));
    let mult = i64::from(DIV_MULT[den]);
    // |mv| < 2^15, so |scaled| < 2^15 * 31 * 2^14 / 2^14 fits an `i32`.
    mv.map(|c| {
        let scaled = round2_signed(i64::from(c) * num * mult, 14) as i32;
        clip3(-(1 << 14) + 1, (1 << 14) - 1, scaled) as i16
    })
}

/// Spec 7.9.4 get block position process: (`PosY8`, `PosX8`), or `None` when `posValid` is 0.
fn get_block_position(
    h: &FrameHeader,
    x8: usize,
    y8: usize,
    dst_sign: i32,
    proj: [i16; 2],
) -> Option<(usize, usize)> {
    let (h8, w8) = ((h.mi_rows >> 1) as usize, (h.mi_cols >> 1) as usize);
    let y = project(y8, proj[0], dst_sign, h8, MAX_OFFSET_HEIGHT)?;
    let x = project(x8, proj[1], dst_sign, w8, MAX_OFFSET_WIDTH)?;
    Some((y, x))
}

/// `project( v8, delta, dstSign, max8, maxOff8 )` of spec 7.9.4; `None` where it clears
/// `posValid`.
fn project(v8: usize, delta: i16, dst_sign: i32, max8: usize, max_off8: usize) -> Option<usize> {
    let shift = 3 + 1 + MI_SIZE_LOG2;
    let delta = i64::from(delta);
    let offset8 = if delta >= 0 {
        delta >> shift
    } else {
        -((-delta) >> shift)
    };
    let base8 = ((v8 >> 3) << 3) as i64;
    let v = v8 as i64 + i64::from(dst_sign) * offset8;
    let (max8, max_off8) = (max8 as i64, max_off8 as i64);
    let valid = (0..max8).contains(&v) && (base8 - max_off8..base8 + 8 + max_off8).contains(&v);
    valid.then_some(v as usize)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cdf::CdfContext;
    use crate::frame::{Booked, Saved};
    use crate::ledger::Ledger;

    /// A sequence header with order hints of `bits` bits.
    fn seq(bits: u8) -> SequenceHeader {
        let mut s = SequenceHeader::parse(&crate::seq::tests::still_sequence_header(), 0).unwrap();
        s.enable_order_hint = true;
        s.order_hint_bits = bits;
        s
    }

    fn ledger() -> Arc<Ledger> {
        let ledger = Arc::new(Ledger::default());
        ledger.reset(64 << 20, 0).unwrap();
        ledger
    }

    /// The header of an inter frame of 16 x 16 mode info units (8 x 8 entries of 8x8) with
    /// `OrderHint` `cur` and `OrderHints` `hints`.
    fn header(cur: u32, hints: [u32; TOTAL_REFS_PER_FRAME]) -> FrameHeader {
        FrameHeader {
            frame_width: 64,
            frame_height: 64,
            upscaled_width: 64,
            mi_rows: 16,
            mi_cols: 16,
            order_hint: cur,
            order_hints: hints,
            ..FrameHeader::default()
        }
    }

    /// The `RefInfo` of an inter frame of the same size, with `SavedOrderHints` `saved`.
    fn info(saved: [u32; TOTAL_REFS_PER_FRAME]) -> RefInfo {
        RefInfo {
            ref_mi_rows: 16,
            ref_mi_cols: 16,
            ref_frame_type: INTER_FRAME,
            saved_order_hints: saved,
            ..RefInfo::default()
        }
    }

    /// The infos of inter frames with the order hints `hints`, each saving its `LAST_FRAME` one
    /// hint (modulo `2^bits`) before its own.
    fn infos(bits: u8, hints: [u32; TOTAL_REFS_PER_FRAME]) -> [RefInfo; REFS_PER_FRAME] {
        std::array::from_fn(|i| {
            let mut saved = [0; TOTAL_REFS_PER_FRAME];
            saved[LAST_FRAME] = (hints[i + LAST_FRAME] + (1 << bits) - 1) % (1 << bits);
            info(saved)
        })
    }

    /// A reference whose MV field holds `cells`: (8x8 index, `MfRefFrames`, `MfMvs`).
    fn frame(ledger: &Arc<Ledger>, cells: &[(usize, usize, [i16; 2])]) -> Arc<RefFrame> {
        let mut field = Booked::mv_field(64, ledger).unwrap();
        for &(k, r, mv) in cells {
            field.v.ref_frames[k] = r as i8;
            field.v.mvs[k] = mv;
        }
        Arc::new(RefFrame {
            planes: Vec::new(),
            saved: Saved {
                mv_field: Some(field),
                ..Saved::default()
            },
        })
    }

    /// `MotionFieldMvs` of the frame of `h`.
    fn estimate(
        seq: &SequenceHeader,
        h: &FrameHeader,
        info: &[RefInfo; REFS_PER_FRAME],
        frames: &[Arc<RefFrame>; REFS_PER_FRAME],
    ) -> Vec<[i16; 2]> {
        let mut mf = vec![[0; 2]; REFS_PER_FRAME * 64];
        let cancel = AtomicBool::new(false);
        let r = motion_field_estimation(h, seq, info, frames, &mut mf, &cancel);
        assert_eq!(r, Ok(()));
        mf
    }

    /// The references 7.9 projects from: reference `LAST_FRAME + i` holds a zero vector at 8x8
    /// (i, 0) towards its `LAST_FRAME`, so entry (i, 0) of `MotionFieldMvs[ LAST_FRAME ]` is
    /// valid exactly when that reference was projected.
    fn projected(
        seq: &SequenceHeader,
        h: &FrameHeader,
        info: &[RefInfo; REFS_PER_FRAME],
    ) -> Vec<usize> {
        let ledger = ledger();
        let frames = std::array::from_fn(|i| frame(&ledger, &[(i * 8, LAST_FRAME, [0; 2])]));
        let mf = estimate(seq, h, info, &frames);
        (0..REFS_PER_FRAME)
            .filter(|&i| mf[i * 8] != [INVALID_MV; 2])
            .map(|i| i + LAST_FRAME)
            .collect()
    }

    /// Spec 7.9 worked for one vector: BWDREF_FRAME (hint 12, current 10) saved `[ -64, 128 ]`
    /// at 8x8 (2, 3) towards its LAST_FRAME (hint 8). refToCur is 2 and refOffset 4, so the
    /// projection `[ -32, 64 ]` moves it to (2, 4), where each reference gets the vector times
    /// its own distance (2, 4, 6, 8, -2, -4, -6) over 4. The other references are not inter
    /// frames of this size; every other entry is a hole.
    #[test]
    fn one_vector_is_projected_for_every_reference() {
        let s = seq(7);
        let h = header(10, [0, 8, 6, 4, 2, 12, 14, 16]);
        let ledger = ledger();
        let mut saved = [0; TOTAL_REFS_PER_FRAME];
        saved[LAST_FRAME] = 8;
        let mut refs: [RefInfo; REFS_PER_FRAME] = Default::default();
        refs[BWDREF_FRAME - LAST_FRAME] = info(saved);
        let cell = [(2 * 8 + 3, LAST_FRAME, [-64, 128])];
        let frames = std::array::from_fn(|i| match i + LAST_FRAME {
            BWDREF_FRAME => frame(&ledger, &cell),
            _ => frame(&ledger, &[]),
        });
        let mf = estimate(&s, &h, &refs, &frames);
        let want = [
            [-32, 64],
            [-64, 128],
            [-96, 192],
            [-128, 256],
            [32, -64],
            [64, -128],
            [96, -192],
        ];
        for (i, &got) in mf.iter().enumerate() {
            let (dst, k) = (i / 64, i % 64);
            let expect = if k == 2 * 8 + 4 {
                want[dst]
            } else {
                [INVALID_MV; 2]
            };
            assert_eq!(got, expect, "reference {dst}, entry {k}");
        }
    }

    /// The order and the exits of 7.9 and 7.9.2.
    #[test]
    fn references_are_projected_by_the_rules_of_7_9() {
        let s = seq(7);
        let hints = [0, 8, 6, 4, 2, 12, 14, 16];
        let h = header(10, hints);
        let all = infos(7, hints);
        // BWDREF_FRAME and ALTREF2_FRAME use up refStamp: neither ALTREF_FRAME nor LAST2_FRAME.
        let want = [LAST_FRAME, BWDREF_FRAME, ALTREF2_FRAME];
        assert_eq!(projected(&s, &h, &all), want);
        // ALTREF2_FRAME of another size projects nothing and leaves refStamp.
        let mut refs = all.clone();
        refs[ALTREF2_FRAME - LAST_FRAME].ref_mi_rows = 18;
        let want = [LAST_FRAME, BWDREF_FRAME, ALTREF_FRAME];
        assert_eq!(projected(&s, &h, &refs), want);
        let mut refs = all.clone();
        refs[ALTREF2_FRAME - LAST_FRAME].ref_mi_cols = 18;
        assert_eq!(projected(&s, &h, &refs), want);
        // Nor do intra frame types: LAST2_FRAME comes in.
        let mut refs = all;
        refs[BWDREF_FRAME - LAST_FRAME].ref_frame_type = KEY_FRAME;
        refs[ALTREF2_FRAME - LAST_FRAME].ref_frame_type = INTRA_ONLY_FRAME;
        let want = [LAST_FRAME, LAST2_FRAME, ALTREF_FRAME];
        assert_eq!(projected(&s, &h, &refs), want);
        // LAST_FRAME is not used when its ALTREF_FRAME is the current GOLDEN_FRAME.
        refs[0].saved_order_hints[ALTREF_FRAME] = hints[GOLDEN_FRAME];
        refs[ALTREF_FRAME - LAST_FRAME].ref_frame_type = KEY_FRAME;
        assert_eq!(projected(&s, &h, &refs), [LAST2_FRAME]);
        // Nor is a BWDREF_FRAME in the past.
        let past = [0, 8, 6, 4, 2, 9, 14, 16];
        let want = [LAST_FRAME, ALTREF2_FRAME, ALTREF_FRAME];
        assert_eq!(projected(&s, &header(10, past), &infos(7, past)), want);
        // Order hints wrap at OrderHintBits 3: 0, 1 and 2 come after 7.
        let wrap = [0, 6, 5, 4, 3, 0, 1, 2];
        let want = [LAST_FRAME, BWDREF_FRAME, ALTREF2_FRAME];
        assert_eq!(projected(&seq(3), &header(7, wrap), &infos(3, wrap)), want);
    }

    /// An inter frame reference of the same size that kept no motion field is refused.
    #[test]
    fn a_reference_without_a_motion_field_is_invalid() {
        let hints = [0, 8, 6, 4, 2, 12, 14, 16];
        let frames = std::array::from_fn(|_| Arc::default());
        let mut mf = vec![[0; 2]; REFS_PER_FRAME * 64];
        let cancel = AtomicBool::new(false);
        let r = motion_field_estimation(
            &header(10, hints),
            &seq(7),
            &infos(7, hints),
            &frames,
            &mut mf,
            &cancel,
        );
        assert_eq!(r, Err(Error::Invalid("reference without a motion field")));
    }

    /// The distance limits of 7.9.2: `refOffset` 31 is used, 32, 0 and -1 leave holes; so does
    /// `refToCur` -32, while -31 is used.
    #[test]
    fn projection_distances_are_limited() {
        let s = seq(7);
        let ledger = ledger();
        // BWDREF_FRAME at 41, the current frame at 40; its references LAST_FRAME to
        // GOLDEN_FRAME at 9, 10, 41 and 42.
        let mut hints = [0, 8, 6, 4, 2, 41, 50, 50];
        let mut saved = [0; TOTAL_REFS_PER_FRAME];
        saved[LAST_FRAME..=GOLDEN_FRAME].copy_from_slice(&[9, 10, 41, 42]);
        let mut refs: [RefInfo; REFS_PER_FRAME] = Default::default();
        refs[BWDREF_FRAME - LAST_FRAME] = info(saved);
        let cells: Vec<_> = (0..4).map(|i| (i * 8, LAST_FRAME + i, [0; 2])).collect();
        let frames = std::array::from_fn(|_| frame(&ledger, &cells));
        let valid = |mf: &[[i16; 2]], i: usize| mf[i * 8] != [INVALID_MV; 2];
        let mf = estimate(&s, &header(40, hints), &refs, &frames);
        let got: Vec<_> = (0..4).map(|i| valid(&mf, i)).collect();
        assert_eq!(got, [false, true, false, false]);
        // LAST_FRAME 32 and 31 before the current frame, with its LAST_FRAME one before it.
        for (last, want) in [(8, false), (9, true)] {
            hints[LAST_FRAME] = last;
            saved[LAST_FRAME] = last - 1;
            let mut refs: [RefInfo; REFS_PER_FRAME] = Default::default();
            refs[0] = info(saved);
            let mf = estimate(&s, &header(40, hints), &refs, &frames);
            assert_eq!(valid(&mf, 0), want, "LAST_FRAME at {last}");
        }
    }

    /// 7.9.4: offsets round towards zero in 8x8 units (deltas 63 and -63 move nothing, 64 and
    /// -64 one), a row stays in the 64x64 row of its source, a column within 8 more 8x8 on each
    /// side, and both inside the frame.
    #[test]
    fn block_positions_are_limited() {
        assert_eq!(project(2, 63, 1, 8, 0), Some(2));
        assert_eq!(project(2, -63, 1, 8, 0), Some(2));
        assert_eq!(project(2, 64, 1, 8, 0), Some(3));
        assert_eq!(project(2, -64, 1, 8, 0), Some(1));
        assert_eq!(project(2, -64, -1, 8, 0), Some(3));
        assert_eq!(project(7, 64, 1, 16, 0), None);
        assert_eq!(project(8, -64, 1, 16, 0), None);
        assert_eq!(project(7, 512, 1, 32, 8), Some(15));
        assert_eq!(project(7, 576, 1, 32, 8), None);
        assert_eq!(project(9, -576, 1, 32, 8), Some(0));
        assert_eq!(project(3, -704, 1, 32, 8), None);
        assert_eq!(project(6, 64, 1, 7, 8), None);
    }

    /// 7.9.3: `Div_Mult` scaling, a half rounded away from zero, the result clipped to
    /// `2^14 - 1` and both distances to 31.
    #[test]
    fn mv_projection_scales_rounds_and_clips() {
        assert_eq!(get_mv_projection([64, -64], 1, 2), [32, -32]);
        assert_eq!(get_mv_projection([-3, 3], 1, 2), [-2, 2]);
        assert_eq!(get_mv_projection([4095, -4095], 31, 1), [16383, -16383]);
        assert_eq!(get_mv_projection([16, 0], 40, 1), [496, 0]);
        assert_eq!(get_mv_projection([16, 0], -40, 1), [-496, 0]);
        // Div_Mult[ 31 ] is 528: 1000 * 528 / 2^14 is 32.2.
        assert_eq!(get_mv_projection([1000, 0], 1, 40), [32, 0]);
    }

    /// 7.19 with order hints of 3 bits and OrderHint 1: LAST_FRAME (7) and LAST2_FRAME (0) are
    /// in the past, BWDREF_FRAME (2) in the future and GOLDEN_FRAME (1) at distance 0. A
    /// component above 4095 is not kept, list 1 wins over list 0, only odd rows and columns are
    /// read, and every 8x8 is written.
    #[test]
    fn storage_keeps_past_references_within_the_limit() {
        let s = seq(3);
        let ledger = ledger();
        let h = FrameHeader {
            frame_width: 32,
            frame_height: 32,
            upscaled_width: 32,
            mi_rows: 8,
            mi_cols: 8,
            order_hint: 1,
            order_hints: [0, 7, 0, 0, 1, 2, 3, 3],
            ..FrameHeader::default()
        };
        let mut fs = FrameState::new(&h, &s, &ledger).unwrap();
        let mut field = Booked::mv_field(16, &ledger).unwrap();
        field.v.ref_frames.fill(GOLDEN_FRAME as i8);
        field.v.mvs.fill([1, 1]);
        fs.saved.mv_field = Some(field);
        let (last, last2) = (LAST_FRAME as i8, LAST2_FRAME as i8);
        let (gold, bwd) = (GOLDEN_FRAME as i8, BWDREF_FRAME as i8);
        let mut set = |(row, col): (usize, usize), refs: [i8; 2], mvs: [[i16; 2]; 2]| {
            let i = row * 8 + col;
            fs.ref_frames0[i] = refs[0];
            fs.ref_frames1[i] = refs[1];
            fs.mvs[i] = mvs;
        };
        set((1, 1), [last, NONE], [[4095, -4095], [0; 2]]);
        set((1, 3), [last, NONE], [[4096, 0], [0; 2]]);
        set((1, 5), [last, NONE], [[8, 8], [0; 2]]);
        set((1, 7), [last, bwd], [[10, 10], [12, 12]]);
        set((2, 0), [last, NONE], [[5, 5], [0; 2]]);
        set((5, 1), [bwd, NONE], [[8, 8], [0; 2]]);
        set((5, 3), [last, last2], [[2, 2], [6, 6]]);
        set((5, 5), [gold, NONE], [[8, 8], [0; 2]]);
        motion_field_storage(&mut fs, &h, &s);
        let field = fs.saved.mv_field.unwrap();
        let mut want = [(NONE, [0; 2]); 16];
        want[0] = (last, [4095, -4095]);
        want[2] = (last, [8, 8]);
        want[3] = (last, [10, 10]);
        want[9] = (last2, [6, 6]);
        for (k, &w) in want.iter().enumerate() {
            assert_eq!((field.v.ref_frames[k], field.v.mvs[k]), w, "entry {k}");
        }
    }

    /// The MV field of 7.19 comes with an inter frame only, and the next inter frame of the same
    /// size fills the same buffer without a new charge.
    #[test]
    fn saved_mv_field_is_made_for_inter_frames_and_reused() {
        let s = seq(7);
        let ledger = ledger();
        let h = header(0, [0; TOTAL_REFS_PER_FRAME]);
        let intra = FrameHeader {
            frame_is_intra: true,
            ..h.clone()
        };
        let cdf = CdfContext::new_boxed();
        let mut fs = FrameState::new(&h, &s, &ledger).unwrap();
        let ptr = |fs: &FrameState| fs.saved.mv_field.as_ref().map(|f| f.v.mvs.as_ptr());
        fs.prepare_saved(&intra, &cdf).unwrap();
        assert!(fs.saved.mv_field.is_none());
        fs.prepare_saved(&h, &cdf).unwrap();
        assert_eq!(fs.saved.mv_field.as_ref().map(|f| f.v.mvs.len()), Some(64));
        let (first, left) = (ptr(&fs), ledger.left());
        fs.prepare_saved(&h, &cdf).unwrap();
        assert_eq!((ptr(&fs), ledger.left()), (first, left));
        fs.prepare_saved(&intra, &cdf).unwrap();
        assert!(fs.saved.mv_field.is_none());
        assert!(ledger.left() > left);
    }
}
