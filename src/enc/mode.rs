//! The intra mode search (rate-distortion): every candidate mode of a block is predicted,
//! transformed, quantized, costed and reconstructed by the tile encoder's own transform block
//! path ([`TileEncoder::plane_pass`], which calls the decoder's prediction and reconstruction),
//! and the one of least `D + lambda * R` (`crate::enc::rdo`) wins. Ties go to the earlier
//! candidate, so the search is deterministic. Luma is searched first and its winner is left
//! in `CurrFrame`, because chroma from luma (CFL) predicts from it. The luma and chroma
//! searches are exhaustive at `Speed::Slow`; at `Default` and `Fast` they try every mode at
//! angle delta 0 and the other deltas of only the best 2 or 1 directional modes
//! (`staged_search`).

use super::Speed;
use super::cost::symbol_cost;
use super::rdo::rd_cost;
use super::tile::TileEncoder;
use crate::consts::*;
use crate::ctx;
use crate::error::Error;
use crate::tables::{BLOCK_HEIGHT, BLOCK_WIDTH, SUBSAMPLED_SIZE};

/// The prediction of one plane of a block: `YMode` or `UVMode`, the angle delta (directional
/// modes only), and the CFL alpha of that plane (`UV_CFL_PRED` only).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PlaneMode {
    pub mode: usize,
    pub angle_delta: i32,
    pub cfl_alpha: i32,
}

/// `DC_PRED`, no angle delta, no alpha: the fixed decision of `DebugHooks::fixed_modes`.
pub(crate) const DC: PlaneMode = PlaneMode {
    mode: DC_PRED,
    angle_delta: 0,
    cfl_alpha: 0,
};

/// `is_directional_mode( mode )` (spec 5.11.44).
pub(crate) fn is_directional(mode: usize) -> bool {
    (V_PRED..=D67_PRED).contains(&mode)
}

/// Whether the block codes angle deltas (`intra_angle_info_y` / `_uv`, spec 5.11.42).
fn has_angle_delta(mi_size: usize, mode: usize) -> bool {
    mi_size >= BLOCK_8X8 && is_directional(mode)
}

/// The candidates of the search, in the order they are tried: `DC_PRED`, `V_PRED`, ...,
/// `PAETH_PRED`, each directional mode with every angle delta the block codes (-3..=3 from
/// 8x8 up). Only `DC_PRED` when `fixed`.
fn candidates(mi_size: usize, fixed: bool) -> impl Iterator<Item = PlaneMode> {
    let last = if fixed { DC_PRED } else { PAETH_PRED };
    (DC_PRED..=last).flat_map(move |mode| {
        let n = if has_angle_delta(mi_size, mode) {
            MAX_ANGLE_DELTA as i32
        } else {
            0
        };
        (-n..=n).map(move |angle_delta| PlaneMode {
            mode,
            angle_delta,
            cfl_alpha: 0,
        })
    })
}

/// The `angle_delta_y` / `angle_delta_uv` symbol of `m`, with its CDF row, if the block codes
/// one.
pub(crate) fn angle_symbol(mi_size: usize, m: PlaneMode) -> Option<(usize, usize)> {
    has_angle_delta(mi_size, m.mode).then(|| {
        (
            m.mode - V_PRED,
            (m.angle_delta + MAX_ANGLE_DELTA as i32) as usize,
        )
    })
}

/// The symbols of `read_cfl_alphas( )` (spec 5.11.45) for the alphas `alpha_u` and
/// `alpha_v` (-16..=16, not both 0): `cfl_alpha_signs`, then `cfl_alpha_u` and `cfl_alpha_v`
/// (when that sign is not zero) with the row of `cfl_alpha_cdf` each is coded with.
pub(crate) fn cfl_symbols(alpha_u: i32, alpha_v: i32) -> (usize, [Option<(usize, usize)>; 2]) {
    // CFL_SIGN_ZERO, CFL_SIGN_NEG, CFL_SIGN_POS.
    let sign = |a: i32| match a {
        0 => 0usize,
        ..0 => 1,
        _ => 2,
    };
    let (su, sv) = (sign(alpha_u), sign(alpha_v));
    let part = |s: usize, other: usize, a: i32| {
        (s != 0).then(|| {
            (
                (s - 1) * 3 + other,
                (a.unsigned_abs() as usize).saturating_sub(1),
            )
        })
    };
    (
        (su * 3 + sv).saturating_sub(1),
        [part(su, sv, alpha_u), part(sv, su, alpha_v)],
    )
}

/// Runs `trial` (one full RD trial of a candidate, returning its cost) on the candidates of a
/// block of size `mi_size` that `speed` tries. `Speed::Slow` (and `fixed`) tries every
/// candidate, in the order of `candidates` (61 from 8x8 up). `Default` and `Fast` search in two
/// stages: the 13 modes at angle delta 0, then the six non-zero deltas of the 2 (`Default`) or
/// 1 (`Fast`) directional modes of least stage-1 cost, ties to the lower mode: 25 and 19 trials
/// for sizes that code an angle delta (`BLOCK_8X8` and up in enum order, so 4x16 and 16x4 too),
/// 13 for 4x4, 4x8 and 8x4. Every trial is costed in full; the caller keeps the least.
fn staged_search(
    mi_size: usize,
    fixed: bool,
    speed: Speed,
    mut trial: impl FnMut(PlaneMode) -> Result<u64, Error>,
) -> Result<(), Error> {
    // The number of directional modes whose non-zero angle deltas are tried; None: every
    // candidate, in the order of `candidates`.
    let refine = match speed {
        Speed::Slow => None,
        Speed::Default => Some(2),
        Speed::Fast => Some(1),
    };
    match refine {
        Some(k) if !fixed => {
            let mut dir = [(u64::MAX, DC_PRED); DIRECTIONAL_MODES];
            let mut n = 0;
            for m in candidates(mi_size, false).filter(|m| m.angle_delta == 0) {
                let cost = trial(m)?;
                if has_angle_delta(mi_size, m.mode)
                    && let Some(d) = dir.get_mut(n)
                {
                    *d = (cost, m.mode);
                    n += 1;
                }
            }
            // Cheapest first; the modes are distinct, so ties go to the lower mode.
            dir.sort_unstable();
            let a = MAX_ANGLE_DELTA as i32;
            for &(_, mode) in dir.iter().take(n.min(k)) {
                for angle_delta in (-a..=a).filter(|&d| d != 0) {
                    trial(PlaneMode {
                        mode,
                        angle_delta,
                        cfl_alpha: 0,
                    })?;
                }
            }
        }
        _ => {
            for m in candidates(mi_size, fixed) {
                trial(m)?;
            }
        }
    }
    Ok(())
}

/// Searches `YMode` and `AngleDeltaY` of the current block of `te` and leaves the winner's
/// luma reconstruction in `CurrFrame`. The candidates tried at each speed (61, 25 or 19 from
/// 8x8 up, 13 below) are those of `staged_search`; the least cost over all of them wins.
///
/// # Errors
/// `AllocLimit` / `OutOfMemory`, `Invalid` from the transform block path.
pub(crate) fn search_luma(te: &mut TileEncoder<'_>) -> Result<PlaneMode, Error> {
    let (above, left) = ctx::intra_y_mode_ctx(te.fs, te.mi_row, te.mi_col, te.avail_u, te.avail_l);
    let y_cost: [u32; INTRA_MODES] =
        std::array::from_fn(|m| symbol_cost(&te.cdf.intra_frame_y_mode_cdf[above][left], m));
    let angle_cost = angle_costs(te);
    let (mi_size, fixed, speed) = (te.mi_size, te.fixed_modes, te.speed);
    let mut best = (u64::MAX, DC);
    let mut last = None;
    // One full RD trial of `m`; returns its cost.
    staged_search(mi_size, fixed, speed, |m| {
        let rate = y_cost[m.mode].saturating_add(mode_angle_cost(&angle_cost, mi_size, m));
        let (sse, r) = te.plane_pass(0, m, false, true)?;
        let cost = rd_cost(sse, rate.saturating_add(r), te.lambda);
        if cost < best.0 {
            best = (cost, m);
        }
        last = Some(m);
        #[cfg(test)]
        tests::record_trial(m, cost);
        Ok(cost)
    })?;
    #[cfg(test)]
    tests::record_luma(te, best.1);
    if cfg!(test) || last != Some(best.1) {
        te.plane_pass(0, best.1, false, true)?;
    }
    Ok(best.1)
}

/// Searches `UVMode`, `AngleDeltaUV` and the CFL alphas of the current block of `te`, whose
/// luma mode is `y_mode` and whose luma reconstruction is in `CurrFrame`. Returns the
/// prediction of U and of V (the same mode, each with its own alpha).
///
/// The `UVMode` and `AngleDeltaUV` candidates tried are those of `staged_search` for the luma
/// block size, which decides whether `AngleDeltaUV` is coded: 61, 25 or 19 (`Slow`, `Default`,
/// `Fast`) from 8x8 up, 13 below. Then `UV_CFL_PRED` is tried at every speed when CFL is
/// allowed and its alphas are not both 0. Each trial runs U and V; the least cost wins.
///
/// # Errors
/// `AllocLimit` / `OutOfMemory`, `Invalid` from the transform block path.
pub(crate) fn search_chroma(
    te: &mut TileEncoder<'_>,
    y_mode: usize,
) -> Result<[PlaneMode; 2], Error> {
    let (ssx, ssy) = (te.fs.subsampling_x, te.fs.subsampling_y);
    let cfl = ctx::cfl_allowed(false, te.mi_size, ssx, ssy);
    let uv_cost: [u32; UV_INTRA_MODES_CFL_ALLOWED] = std::array::from_fn(|m| {
        if cfl {
            symbol_cost(&te.cdf.uv_mode_cfl_allowed_cdf[y_mode], m)
        } else {
            symbol_cost(&te.cdf.uv_mode_cfl_not_allowed_cdf[y_mode], m)
        }
    });
    let angle_cost = angle_costs(te);
    let (mi_size, fixed, speed) = (te.mi_size, te.fixed_modes, te.speed);
    let mut best = (u64::MAX, [DC; 2]);
    staged_search(mi_size, fixed, speed, |m| {
        let rate = uv_cost[m.mode].saturating_add(mode_angle_cost(&angle_cost, mi_size, m));
        try_chroma(te, [m; 2], rate, &mut best)
    })?;
    if cfl && !te.fixed_modes {
        let (alpha_u, alpha_v) = (cfl_alpha(te, 1), cfl_alpha(te, 2));
        if (alpha_u, alpha_v) != (0, 0) {
            let (signs, alphas) = cfl_symbols(alpha_u, alpha_v);
            let mut rate =
                uv_cost[UV_CFL_PRED].saturating_add(symbol_cost(&te.cdf.cfl_sign_cdf, signs));
            for (row, s) in alphas.into_iter().flatten() {
                rate = rate.saturating_add(symbol_cost(&te.cdf.cfl_alpha_cdf[row], s));
            }
            let m = |cfl_alpha| PlaneMode {
                mode: UV_CFL_PRED,
                angle_delta: 0,
                cfl_alpha,
            };
            try_chroma(te, [m(alpha_u), m(alpha_v)], rate, &mut best)?;
        }
    }
    Ok(best.1)
}

/// Runs the chroma candidate `ms` (U, V) whose mode symbols cost `rate`, makes it `best` if
/// its RD cost is lower, and returns that cost.
fn try_chroma(
    te: &mut TileEncoder<'_>,
    ms: [PlaneMode; 2],
    rate: u32,
    best: &mut (u64, [PlaneMode; 2]),
) -> Result<u64, Error> {
    let (su, ru) = te.plane_pass(1, ms[0], false, true)?;
    let (sv, rv) = te.plane_pass(2, ms[1], false, true)?;
    let rate = rate.saturating_add(ru).saturating_add(rv);
    let cost = rd_cost(su.saturating_add(sv), rate, te.lambda);
    if cost < best.0 {
        *best = (cost, ms);
    }
    #[cfg(test)]
    tests::record_chroma(ms[0], cost);
    Ok(cost)
}

/// The costs of every `angle_delta` symbol of every directional mode, from the current CDFs.
fn angle_costs(te: &TileEncoder<'_>) -> [[u32; 2 * MAX_ANGLE_DELTA + 1]; DIRECTIONAL_MODES] {
    std::array::from_fn(|d| std::array::from_fn(|s| symbol_cost(&te.cdf.angle_delta_cdf[d], s)))
}

/// The cost of the angle delta of `m`, 0 when the block codes none.
fn mode_angle_cost(
    costs: &[[u32; 2 * MAX_ANGLE_DELTA + 1]; DIRECTIONAL_MODES],
    mi_size: usize,
    m: PlaneMode,
) -> u32 {
    angle_symbol(mi_size, m).map_or(0, |(row, s)| costs[row][s])
}

/// The CFL alpha of chroma `plane` for the current block of `te`: the least-squares fit of the
/// source samples (less their mean) by the subsampled luma reconstruction (less its mean), as
/// the CFL prediction of spec 7.11.5 adds `alpha * L / 64` to the DC prediction (`L` the luma
/// average in 1/8). Rounded to the nearest integer and clamped to -16..=16. Only samples
/// inside the image count; this chooses a candidate, the prediction itself is the decoder's.
fn cfl_alpha(te: &TileEncoder<'_>, plane: usize) -> i32 {
    let (sx, sy) = (te.fs.subsampling_x, te.fs.subsampling_y);
    let plane_sz = SUBSAMPLED_SIZE[te.mi_size][sx][sy];
    let (Some(&bw), Some(&bh)) = (BLOCK_WIDTH.get(plane_sz), BLOCK_HEIGHT.get(plane_sz)) else {
        return 0;
    };
    let x0 = (te.mi_col >> sx) * MI_SIZE;
    let y0 = (te.mi_row >> sy) * MI_SIZE;
    let pw = (te.img.width as usize + sx) >> sx;
    let ph = (te.img.height as usize + sy) >> sy;
    let (src, stride) = (te.img.planes[plane], te.img.strides[plane]);
    let luma = &te.fs.curr_frame[0];
    let shift = 3 - sx - sy;
    let (mut n, mut sl, mut ss, mut sll, mut sls) = (0i64, 0i64, 0i64, 0i64, 0i64);
    for y in y0..(y0 + bh).min(ph) {
        for x in x0..(x0 + bw).min(pw) {
            let mut l = 0i64;
            for dy in 0..=sy {
                for dx in 0..=sx {
                    let i = ((y << sy) + dy) * luma.stride + (x << sx) + dx;
                    l += i64::from(luma.px.get(i).copied().unwrap_or(0));
                }
            }
            let l = l << shift;
            let s = i64::from(src.get(y * stride + x).copied().unwrap_or(0));
            n += 1;
            sl += l;
            ss += s;
            sll += l * l;
            sls += l * s;
        }
    }
    // alpha = 64 * cov(L, S) / var(L), both times n^2.
    let var = n * sll - sl * sl;
    if var <= 0 {
        return 0;
    }
    let num = 64 * (n * sls - sl * ss);
    let alpha = (num + num.signum() * (var / 2)) / var;
    alpha.clamp(-16, 16) as i32
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    thread_local! {
        /// Per block searched: whether it has a row above, the winner, and the largest
        /// difference between its luma prediction and the `V_PRED` prediction (luma blocks of
        /// one transform block only).
        static SAME_AS_V: RefCell<Vec<(bool, PlaneMode, u16)>> = const { RefCell::new(Vec::new()) };
        /// The luma RD trials of `search_luma`, in order, with their costs.
        static TRIALS: RefCell<Vec<(PlaneMode, u64)>> = const { RefCell::new(Vec::new()) };
        /// The chroma RD trials of `search_chroma` (the U mode), in order, with their costs.
        static CHROMA: RefCell<Vec<(PlaneMode, u64)>> = const { RefCell::new(Vec::new()) };
    }

    /// Records one luma RD trial.
    pub(super) fn record_trial(m: PlaneMode, cost: u64) {
        TRIALS.with(|t| t.borrow_mut().push((m, cost)));
    }

    /// Records one chroma RD trial.
    pub(super) fn record_chroma(m: PlaneMode, cost: u64) {
        CHROMA.with(|t| t.borrow_mut().push((m, cost)));
    }

    /// The number of chroma trials per speed: one 32x32 4:4:4 block (`fixed_partition`: the
    /// 64x64 superblock is split at the frame edge, its one inside quarter is not) where CFL is
    /// allowed and angle deltas are coded. The chroma follows the luma, so the CFL alphas are
    /// not 0 and `UV_CFL_PRED` is tried last.
    #[test]
    fn chroma_trials_follow_speed() {
        use crate::enc::{EncodeOptions, Image, Layout, Speed};
        use crate::{ColorInfo, Limits};
        let (w, h) = (32u32, 32u32);
        let y: Vec<u16> = (0..w * h)
            .map(|i| 20 + ((3 * (i % w) + 2 * (i / w)) % 200) as u16)
            .collect();
        let c: Vec<u16> = y.iter().map(|&v| v / 2 + 40).collect();
        let img = Image {
            width: w,
            height: h,
            bit_depth: 8,
            layout: Layout::Yuv444,
            planes: [&y[..], &c[..], &c[..]],
            strides: [w as usize; 3],
            color: ColorInfo {
                color_primaries: 2,
                transfer_characteristics: 2,
                matrix_coefficients: 2,
                color_range: false,
                chroma_sample_position: 0,
            },
        };
        let cancel = std::sync::atomic::AtomicBool::new(false);
        for (speed, f, want) in [
            (Speed::Slow, false, 62),
            (Speed::Default, false, 26),
            (Speed::Fast, false, 20),
            (Speed::Default, true, 1),
        ] {
            let hooks = crate::enc::api::DebugHooks {
                fixed_partition: true,
                fixed_modes: f,
                ..Default::default()
            };
            let opts = EncodeOptions {
                speed,
                ..Default::default()
            };
            CHROMA.with(|t| t.borrow_mut().clear());
            crate::enc::api::encode_frame(&img, &opts, &Limits::default(), &cancel, &hooks)
                .unwrap();
            let t = CHROMA.with(|t| t.take());
            assert_eq!(t.len(), want, "{speed:?} fixed {f}");
            if f {
                continue;
            }
            let cfl: Vec<usize> = t
                .iter()
                .enumerate()
                .filter(|(_, (m, _))| m.mode == UV_CFL_PRED)
                .map(|(i, _)| i)
                .collect();
            assert_eq!(cfl, [t.len() - 1], "{speed:?}: CFL once, last");
            // Stage 2 refines the k directional modes of least stage-1 cost, cheapest first.
            let k = match speed {
                Speed::Default => 2,
                Speed::Fast => 1,
                Speed::Slow => continue,
            };
            let mut stage1: Vec<(u64, usize)> = t
                .iter()
                .filter(|(m, _)| m.angle_delta == 0 && is_directional(m.mode))
                .map(|&(m, c)| (c, m.mode))
                .collect();
            stage1.sort_unstable();
            let best: Vec<usize> = stage1.iter().take(k).map(|&(_, m)| m).collect();
            let mut refined: Vec<usize> = t
                .iter()
                .filter(|(m, _)| m.angle_delta != 0)
                .map(|(m, _)| m.mode)
                .collect();
            refined.dedup();
            assert_eq!(refined, best, "{speed:?}");
        }
    }

    /// The number of luma trials per speed: one 64x64 block (`fixed_partition`) of a diagonal
    /// texture, searched once (the second pass and the replay search nothing). The image is one
    /// tile, so the encode runs on this thread.
    #[test]
    fn luma_trials_follow_speed() {
        use crate::enc::{EncodeOptions, Image, Layout, Speed};
        use crate::{ColorInfo, Limits};
        let (w, h) = (64u32, 64u32);
        let y: Vec<u16> = (0..w * h)
            .map(|i| 20 + ((3 * (i % w) + 2 * (i / w)) % 200) as u16)
            .collect();
        let c = vec![128u16; (w as usize / 2) * (h as usize / 2)];
        let img = Image {
            width: w,
            height: h,
            bit_depth: 8,
            layout: Layout::Yuv420,
            planes: [&y[..], &c[..], &c[..]],
            strides: [w as usize, w as usize / 2, w as usize / 2],
            color: ColorInfo {
                color_primaries: 2,
                transfer_characteristics: 2,
                matrix_coefficients: 2,
                color_range: false,
                chroma_sample_position: 0,
            },
        };
        let cancel = std::sync::atomic::AtomicBool::new(false);
        for (speed, f, want) in [
            (Speed::Slow, false, 61),
            (Speed::Default, false, 25),
            (Speed::Fast, false, 19),
            (Speed::Default, true, 1),
        ] {
            let hooks = crate::enc::api::DebugHooks {
                fixed_partition: true,
                fixed_modes: f,
                ..Default::default()
            };
            let opts = EncodeOptions {
                speed,
                ..Default::default()
            };
            TRIALS.with(|t| t.borrow_mut().clear());
            crate::enc::api::encode_frame(&img, &opts, &Limits::default(), &cancel, &hooks)
                .unwrap();
            let t = TRIALS.with(|t| t.take());
            assert_eq!(t.len(), want, "{speed:?} fixed {f}");
            // Stage 2 refines the k directional modes of least stage-1 cost, cheapest first.
            let k = match speed {
                Speed::Default if !f => 2,
                Speed::Fast => 1,
                _ => continue,
            };
            let mut stage1: Vec<(u64, usize)> = t
                .iter()
                .filter(|(m, _)| m.angle_delta == 0 && is_directional(m.mode))
                .map(|&(m, c)| (c, m.mode))
                .collect();
            stage1.sort_unstable();
            let best: Vec<usize> = stage1.iter().take(k).map(|&(_, m)| m).collect();
            let mut refined: Vec<usize> = t
                .iter()
                .filter(|(m, _)| m.angle_delta != 0)
                .map(|(m, _)| m.mode)
                .collect();
            refined.dedup();
            assert_eq!(refined, best, "{speed:?}");
        }
    }

    /// Records how far the luma prediction of `best` is from that of `V_PRED` for the current
    /// block (whose luma is one transform block: the largest transform size).
    pub(super) fn record_luma(te: &mut TileEncoder<'_>, best: PlaneMode) {
        let v = PlaneMode { mode: V_PRED, ..DC };
        let a = te.predict_luma(v);
        let b = te.predict_luma(best);
        let diff = a
            .iter()
            .zip(&b)
            .map(|(x, y)| x.abs_diff(*y))
            .max()
            .unwrap_or(0);
        SAME_AS_V.with(|r| r.borrow_mut().push((te.avail_u, best, diff)));
    }

    /// Vertical stripes: `V_PRED` (or `PAETH_PRED`, which predicts the same there) continues
    /// the row above, so in most blocks with a row above the chosen luma prediction is that of
    /// `V_PRED`. The first row of 64x64 blocks has no row above, where the modes predict flat
    /// blocks from the left column or the mid value, so it is not counted. The stripes are a
    /// triangle wave: a 64x64 transform keeps only the lowest 32x32 coefficients, which cannot
    /// code sharp stripe edges, and the error left over would swamp the differences between
    /// modes.
    #[test]
    fn rd_picks_vertical() {
        use crate::enc::{EncodeOptions, Image, Layout};
        use crate::{ColorInfo, Limits};
        let (w, h) = (256u32, 256u32);
        let y: Vec<u16> = (0..w * h)
            .map(|i| {
                let t = (i % w) % 16;
                50 + 25 * t.min(16 - t) as u16
            })
            .collect();
        let c = vec![128u16; (w as usize / 2) * (h as usize / 2)];
        let img = Image {
            width: w,
            height: h,
            bit_depth: 8,
            layout: Layout::Yuv420,
            planes: [&y[..], &c[..], &c[..]],
            strides: [w as usize, w as usize / 2, w as usize / 2],
            color: ColorInfo {
                color_primaries: 2,
                transfer_characteristics: 2,
                matrix_coefficients: 2,
                color_range: false,
                chroma_sample_position: 0,
            },
        };
        SAME_AS_V.with(|r| r.borrow_mut().clear());
        let cancel = std::sync::atomic::AtomicBool::new(false);
        // One 64x64 block per superblock, so that every search is of a whole 64x64.
        let hooks = crate::enc::api::DebugHooks {
            fixed_partition: true,
            ..Default::default()
        };
        let opts = EncodeOptions::default();
        crate::enc::api::encode_frame(&img, &opts, &Limits::default(), &cancel, &hooks).unwrap();
        let all = SAME_AS_V.with(|r| r.take());
        assert_eq!(all.len(), 16, "one 64x64 block each");
        let below: Vec<_> = all.iter().filter(|r| r.0).collect();
        assert_eq!(below.len(), 12, "blocks with a row above");
        let hits = below.iter().filter(|r| r.2 == 0).count();
        assert!(
            hits * 4 >= below.len() * 3,
            "{hits} of {} blocks: {all:?}",
            below.len()
        );
    }
}
