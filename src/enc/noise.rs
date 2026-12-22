//! The noise estimate of a source frame, which decides whether the depth-1 hierarchy makes a
//! group (docs/inter-encoder.md 2.1). Integer arithmetic only, so the result is the same on
//! every CPU.

use super::motion::Luma;

/// The Sobel `|gx| + |gy|` (8-bit units) from which a pixel is an edge, left out of the noise
/// estimate.
const EDGE_LIMIT: u32 = 50;

/// libaom's noise estimate (Immerkaer's) of the luma `y`, over the interior pixels of every
/// 2nd row that are not edges: sigma in Q8, 8-bit units. `None` for fewer than 16 such pixels.
pub(crate) fn noise_q8(y: Luma<'_>, bit_depth: u8) -> Option<u64> {
    let shift = u32::from(bit_depth.saturating_sub(8));
    let row = |r: usize| {
        let start = r.saturating_mul(y.stride);
        y.px.get(start..start.saturating_add(y.w))
            .unwrap_or_default()
    };
    let (mut sum, mut n) = (0u64, 0u64);
    for r in (1..y.h.saturating_sub(1)).step_by(2) {
        let above = row(r - 1).array_windows::<3>();
        let rows = above.zip(row(r).array_windows::<3>());
        for ((a, b), c) in rows.zip(row(r + 1).array_windows::<3>()) {
            let [a0, a1, a2] = a.map(i32::from);
            let [b0, b1, b2] = b.map(i32::from);
            let [c0, c1, c2] = c.map(i32::from);
            let gx = (a0 - a2) + 2 * (b0 - b2) + (c0 - c2);
            let gy = (a0 - c0) + 2 * (a1 - c1) + (a2 - c2);
            if (gx.unsigned_abs() + gy.unsigned_abs()) >> shift >= EDGE_LIMIT {
                continue;
            }
            let lap = 4 * b1 - 2 * (a1 + c1 + b0 + b2) + (a0 + a2 + c0 + c2);
            sum += u64::from(lap.unsigned_abs());
            n += 1;
        }
    }
    // 1711 / 32 is 256 * sqrt( pi / 2 ) / 6.
    (n >= 16).then(|| (sum.saturating_mul(1711) / (32 * n)) >> shift)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A `w` x `h` plane of stride `w`.
    fn luma(px: &[u16], w: usize, h: usize) -> Luma<'_> {
        Luma {
            px,
            stride: w,
            w,
            h,
        }
    }

    /// The noise estimate of a flat 8- and 10-bit plane under hashed noise of -3 to 3 (8-bit
    /// units; sigma 2) is near sigma 2; a smooth gradient is below sigma 1.
    #[test]
    fn noise_estimate() {
        let (w, h) = (128, 128);
        for bd in [8u8, 10] {
            let px: Vec<u16> = (0..(w * h) as u64)
                .map(|i| {
                    let z = i.wrapping_add(1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                    let z = (z ^ (z >> 31)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                    ((125 + (z >> 40) % 7) << (bd - 8)) as u16
                })
                .collect();
            let sigma = noise_q8(luma(&px, w, h), bd).unwrap();
            assert!((435..=589).contains(&sigma), "{bd}-bit {sigma}");
            let px: Vec<u16> = (0..w * h)
                .map(|i| ((i % w / 2 + i / w / 2 + 60) << (bd - 8)) as u16)
                .collect();
            let sigma = noise_q8(luma(&px, w, h), bd);
            assert!(sigma.is_none_or(|s| s < 256), "{bd}-bit {sigma:?}");
        }
        assert_eq!(noise_q8(luma(&[0; 16], 4, 4), 8), None);
    }
}
