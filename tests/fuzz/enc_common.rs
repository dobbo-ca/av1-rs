//! Shared by the encoder targets: the first input bytes pick the options, the rest is the pool
//! the samples are taken from.

use av1::{ColorInfo, Frame, Image, Layout, PlaneData, Speed};

/// The input, read from the front; zeros past its end.
pub struct Input<'a>(pub &'a [u8]);

impl Input<'_> {
    pub fn byte(&mut self) -> u8 {
        let Some((&b, rest)) = self.0.split_first() else {
            return 0;
        };
        self.0 = rest;
        b
    }

    pub fn word(&mut self) -> u16 {
        u16::from_le_bytes([self.byte(), self.byte()])
    }
}

pub fn speed(b: u8) -> Speed {
    match b % 4 {
        0 => Speed::Slow,
        1 => Speed::Default,
        2 => Speed::Quick,
        _ => Speed::Fast,
    }
}

/// Any colour description that `color_config` can carry for `layout`.
pub fn color(input: &mut Input<'_>, layout: Layout) -> ColorInfo {
    let mut c = ColorInfo {
        color_primaries: input.byte(),
        transfer_characteristics: input.byte(),
        matrix_coefficients: input.byte(),
        color_range: input.byte() & 1 != 0,
        chroma_sample_position: input.byte() % 3,
    };
    if c.matrix_coefficients == 0 {
        if layout != Layout::Yuv444 {
            c.matrix_coefficients = 1;
        } else if (c.color_primaries, c.transfer_characteristics) == (1, 13) {
            c.color_range = true;
        }
    }
    c
}

/// The three planes of one image and their strides.
pub struct Planes {
    data: [Vec<u16>; 3],
    strides: [usize; 3],
}

impl Planes {
    /// Samples from `pool`, read cyclically from `start`. The low 3 bits of `look` shift the
    /// noise down (flat content at 7, so frames are not all taken for grain), the next 2 pad
    /// the strides.
    pub fn new(
        pool: &[u8],
        start: usize,
        look: u8,
        (width, height): (u32, u32),
        bit_depth: u8,
        layout: Layout,
    ) -> Planes {
        let max = (1u16 << bit_depth) - 1;
        let pad = usize::from(look >> 3 & 3);
        let mut data = [Vec::new(), Vec::new(), Vec::new()];
        let mut strides = [0; 3];
        let mut at = start;
        let num_planes = if layout == Layout::Mono { 1 } else { 3 };
        for p in 0..num_planes {
            let s = u32::from(p > 0 && layout == Layout::Yuv420);
            let w = ((width + s) >> s) as usize;
            let h = ((height + s) >> s) as usize;
            strides[p] = w + pad;
            let len = strides[p] * (h - 1) + w;
            data[p] = (0..len)
                .map(|_| {
                    at += 1;
                    let b = pool.get(at % pool.len().max(1)).copied().unwrap_or(0);
                    let v = u16::from(b >> (look & 7)) << (bit_depth - 8);
                    // The low bits of a 10-bit sample, so that `max` is reached.
                    (v | u16::from(b) >> (16 - bit_depth)).min(max)
                })
                .collect();
        }
        Planes { data, strides }
    }

    pub fn image(
        &self,
        (width, height): (u32, u32),
        bit_depth: u8,
        layout: Layout,
        color: ColorInfo,
    ) -> Image<'_> {
        let [y, u, v] = &self.data;
        Image {
            width,
            height,
            bit_depth,
            layout,
            planes: [y, u, v],
            strides: self.strides,
            color,
        }
    }
}

/// Fails unless the planes of the decoded `frame` are the encoder's reconstruction `recon`.
pub fn assert_recon(frame: &Frame, recon: &[Vec<u16>]) {
    assert!(recon.len() >= frame.planes.len());
    for (i, (p, r)) in frame.planes.iter().zip(recon).enumerate() {
        let same = match &p.data {
            PlaneData::U8(d) => d.iter().map(|&v| u16::from(v)).eq(r.iter().copied()),
            PlaneData::U16(d) => d == r,
        };
        assert!(same, "plane {i}: the decoder and the encoder differ");
    }
}
