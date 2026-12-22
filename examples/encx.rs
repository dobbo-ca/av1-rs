//! Writes the encoder's output for synthetic images, for comparing with other decoders (CI
//! only, never part of the library; needs `--features fuzzing`).
//!
//! ```text
//! encx <out-dir>
//! ```
//!
//! For each image `<name>` the output directory gets `<name>.obu` (the whole temporal unit, a
//! low-overhead OBU stream that starts with the temporal delimiter) and `<name>.recon.yuv`, the
//! encoder's reconstruction after the in-loop filters (deblocking and CDEF) as dav1d and aomdec
//! write a decode: planes Y, U, V one after the other, visible size only; 8-bit samples as
//! bytes, 10-bit samples as little-endian `u16`; monochrome writes Y only (`dav1d -o x.yuv` and
//! `aomdec --rawvideo` both do).
//!
//! The images are those of `tests/encode.rs`: noise at odd sizes, photo-like gradients, a flat
//! image, the structured images of the RD test, the mixed images of the filter tests, small
//! images in multi-tile layouts (columns, rows and both, set by
//! `DebugHooks::tile_layout_log2`) and one wider than 4096 (two tile columns).
//! Each is encoded at every `Speed`: `Default` under its own name, `Slow`, `Quick` and `Fast`
//! with the suffix `_slow`, `_quick` and `_fast`; a 1280x1024 photo-like image (two tile rows
//! from its size) at `Fast` only, and a 96x72 one at `Fast` whose `.obu` comes from
//! `av1::encode_with_metadata` with metadata OBUs before the frame (the decoders must skip them
//! and still give the reconstruction). Prints the number of images written, then how many have a
//! nonzero loop filter level, `cdef_bits` above 0 and more than one tile; exits with status 1
//! if any of the three is 0.
//!
//! With `--features fuzzing,unstable-video` it also writes the video streams of `videos`
//! (`v-<name>.obu`, the temporal units one after another, and `v-<name>.recon.yuv`, every shown
//! frame in order; the streams with `h1_` in the name are coded with a frame hierarchy of depth
//! 1, hidden frames among them) and prints the number of streams and shown frames after the
//! counts above, then the luma
//! transform blocks the `Slow` streams code at `txfm_split` depth 1 and 2, with a FLIPADST type
//! and with `IDTX` at a side of 32 (`DebugHooks::inter_tx_counts`, docs/inter-encoder.md step
//! 9), then the blocks all `v-` streams code with each interpolation filter
//! (`DebugHooks::filter_counts`, step 10), then the frames of the `_mfmv` streams coded with
//! `use_ref_frame_mvs` and the blocks whose stack the projection changed
//! (`DebugHooks::mfmv_counts`, step 10 (b)); exits with status 1 if any of the four transform
//! counts is 0, `EIGHTTAP_SMOOTH` or `EIGHTTAP_SHARP` is never coded, or either `mfmv_counts`
//! total is 0.

use av1::fuzzing::{DebugHooks, encode_debug};
use av1::{ColorInfo, EncodeOptions, Image, Layout, Limits, Metadata, Speed, encode_with_metadata};
use std::sync::atomic::AtomicBool;

#[cfg(feature = "unstable-video")]
use av1::fuzzing::{Prune, encode_video_units_debug, video_encoder_hierarchy_debug};
#[cfg(feature = "unstable-video")]
use av1::{Hierarchy, VideoFormat, VideoFrame, VideoOptions, VideoTiming};
#[cfg(feature = "unstable-video")]
use std::sync::atomic::AtomicU64;

const LAYOUTS: [(Layout, &str); 3] = [
    (Layout::Yuv420, "420"),
    (Layout::Yuv444, "444"),
    (Layout::Mono, "400"),
];

/// The plane sizes of a `w` x `h` image.
fn plane_dims(w: u32, h: u32, layout: Layout) -> Vec<(usize, usize)> {
    let (w, h) = (w as usize, h as usize);
    match layout {
        Layout::Yuv420 => vec![
            (w, h),
            (w.div_ceil(2), h.div_ceil(2)),
            (w.div_ceil(2), h.div_ceil(2)),
        ],
        Layout::Yuv444 => vec![(w, h); 3],
        Layout::Mono => vec![(w, h)],
    }
}

/// Packed planes (stride = width) of samples from `f(plane, x, y)`.
fn make_planes(
    w: u32,
    h: u32,
    layout: Layout,
    mut f: impl FnMut(usize, usize, usize) -> u16,
) -> Vec<Vec<u16>> {
    plane_dims(w, h, layout)
        .iter()
        .enumerate()
        .map(|(p, &(pw, ph))| (0..pw * ph).map(|i| f(p, i % pw, i / pw)).collect())
        .collect()
}

/// The image of the packed `planes` of `make_planes`.
fn image((w, h, bit_depth, layout): (u32, u32, u8, Layout), planes: &[Vec<u16>]) -> Image<'_> {
    let dims = plane_dims(w, h, layout);
    let mut p: [&[u16]; 3] = [&[]; 3];
    let mut strides = [0; 3];
    for (i, v) in planes.iter().enumerate() {
        p[i] = v;
        strides[i] = dims[i].0;
    }
    Image {
        width: w,
        height: h,
        bit_depth,
        layout,
        planes: p,
        strides,
        color: UNSPECIFIED,
    }
}

/// The colour description of every image: unspecified.
const UNSPECIFIED: ColorInfo = ColorInfo {
    color_primaries: 2,
    transfer_characteristics: 2,
    matrix_coefficients: 2,
    color_range: false,
    chroma_sample_position: 0,
};

/// Planes as the decoders write a `.yuv` file: one after the other, 8-bit samples as bytes,
/// 10-bit samples as little-endian `u16`.
fn yuv_bytes(planes: &[Vec<u16>], bit_depth: u8) -> Vec<u8> {
    planes
        .iter()
        .flatten()
        .flat_map(|&s| {
            let b = s.to_le_bytes();
            if bit_depth == 8 {
                vec![b[0]]
            } else {
                b.to_vec()
            }
        })
        .collect()
}

/// The output directory, the number of images written, the speed of the encodes with the
/// suffix of their names, the hooks of the encodes, and the number of images with a nonzero
/// loop filter level, with `cdef_bits` above 0 and with more than one tile, and the metadata
/// that, when not empty, the `.obu` is encoded with (default hooks only).
struct Out(
    std::path::PathBuf,
    usize,
    Speed,
    &'static str,
    DebugHooks<'static>,
    [usize; 3],
    Vec<Metadata>,
);

impl Out {
    /// Encodes the planes at the speed of `self` and writes `<name><suffix>.obu` and
    /// `<name><suffix>.recon.yuv`.
    fn write(
        &mut self,
        name: &str,
        (w, h, bit_depth, layout): (u32, u32, u8, Layout),
        planes: &[Vec<u16>],
        opts: &EncodeOptions,
    ) {
        let name = format!("{name}{}", self.3);
        let opts = &EncodeOptions {
            speed: self.2,
            ..*opts
        };
        let img = image((w, h, bit_depth, layout), planes);
        let cancel = AtomicBool::new(false);
        let (enc, recon, stats) = encode_debug(&img, opts, &Limits::default(), &cancel, &self.4)
            .unwrap_or_else(|e| panic!("{name}: {e:?}"));
        let counts = [
            stats.loop_filter_level.iter().any(|&l| l > 0),
            stats.cdef_bits > 0,
            stats.tiles != (1, 1),
        ];
        for (n, c) in self.5.iter_mut().zip(counts) {
            *n += usize::from(c);
        }
        let yuv = yuv_bytes(&recon, bit_depth);
        let obus = if self.6.is_empty() {
            enc.obus
        } else {
            encode_with_metadata(&img, opts, &self.6, &Limits::default(), &cancel)
                .unwrap_or_else(|e| panic!("{name}: {e:?}"))
                .obus
        };
        std::fs::write(self.0.join(format!("{name}.obu")), obus).expect("write .obu");
        std::fs::write(self.0.join(format!("{name}.recon.yuv")), yuv).expect("write .recon.yuv");
        self.1 += 1;
    }
}

fn main() {
    let dir = std::env::args().nth(1).expect("usage: encx <out-dir>");
    std::fs::create_dir_all(&dir).expect("create out-dir");
    let mut out = Out(
        dir.into(),
        0,
        Speed::Default,
        "",
        DebugHooks::default(),
        [0; 3],
        Vec::new(),
    );
    for (speed, suffix) in [
        (Speed::Default, ""),
        (Speed::Slow, "_slow"),
        (Speed::Quick, "_quick"),
        (Speed::Fast, "_fast"),
    ] {
        out.2 = speed;
        out.3 = suffix;
        images(&mut out);
    }
    // Two tile rows from the size alone (over 1 MP).
    let (w, h) = (1280, 1024);
    let planes = make_planes(w, h, Layout::Yuv420, |p, x, y| {
        (40 + (x + y / 2) % 160 * (p + 1) / 2 + (x * 7 + y * 13) % 17).min(255) as u16
    });
    out.write(
        "photo_1280x1024_420_8b",
        (w, h, 8, Layout::Yuv420),
        &planes,
        &EncodeOptions::default(),
    );
    // Metadata OBUs of each type the encoder writes, user private ones among them.
    out.6 = [
        (6, b"user private".to_vec()),
        (6, Vec::new()),
        (1, vec![0x03, 0xe8, 0x01, 0x90]),
        (2, (0..24).collect()),
        (4, vec![0xb5, 0x00, 0x3c, 0x00, 0x01]),
    ]
    .into_iter()
    .map(|(metadata_type, payload)| Metadata {
        metadata_type,
        payload,
    })
    .collect();
    let planes = make_planes(96, 72, Layout::Yuv420, |p, x, y| {
        (40 + x + y + p * 10) as u16
    });
    out.write(
        "meta_96x72_420_8b",
        (96, 72, 8, Layout::Yuv420),
        &planes,
        &EncodeOptions::default(),
    );
    println!("{}", out.1);
    let [lf, cdef, tiles] = out.5;
    println!("loop filter on: {lf}, cdef_bits above 0: {cdef}, more than one tile: {tiles}");
    #[cfg(feature = "unstable-video")]
    {
        let (streams, frames, tx, filters, mfmv) = videos(&out.0);
        println!("v- streams: {streams}, frames: {frames}");
        let [d1, d2, flip, idtx32] = tx;
        println!(
            "Slow inter transforms: depth 1 {d1}, depth 2 {d2}, FLIPADST {flip}, IDTX 32 {idtx32}"
        );
        let [regular, smooth, sharp] = filters;
        println!("v- blocks: EIGHTTAP {regular}, SMOOTH {smooth}, SHARP {sharp}");
        let [mfmv_frames, mfmv_blocks] = mfmv;
        println!("_mfmv frames: {mfmv_frames}, blocks changed: {mfmv_blocks}");
        if tx.contains(&0) {
            eprintln!("encx: a Slow inter transform count is 0: {tx:?}");
            std::process::exit(1);
        }
        if smooth == 0 || sharp == 0 {
            eprintln!("encx: a switchable filter count is 0: {filters:?}");
            std::process::exit(1);
        }
        if mfmv.contains(&0) {
            eprintln!("encx: a use_ref_frame_mvs count is 0: {mfmv:?}");
            std::process::exit(1);
        }
    }
    if lf == 0 || cdef == 0 || tiles == 0 {
        eprintln!("encx: a filter or tile count is 0");
        std::process::exit(1);
    }
}

/// Writes the `v-` streams (feature `unstable-video`). With every inter block `skip` with
/// `GLOBALMV` on `LAST_FRAME` (`DebugHooks::inter_skip`): K P P at 64x64, 65x33 and 200x120,
/// 4:2:0 and monochrome, 8 and 10 bit; K P K P (`key_interval` 2) at 96x72; K P P in two tile
/// columns at 256x192; their frames are a gradient that moves and a pattern that changes from
/// frame to frame. With the inter frames coded by the search, the moving contents of
/// `tests/encode.rs` (whole and fractional sample shifts, noise, a cut, a moving block, a pan
/// whose vectors point past each frame edge): K P P P at 128x96 of each in 4:2:0 and
/// monochrome, 8 and 10 bit at `Default`, and of each in one of the four formats at `Slow`,
/// `Quick` and `Fast` (suffix `_slow`, `_quick`, `_fast`; each speed sees every format); K P P P
/// at 65x33 4:2:0 8-bit of the fractional shift and the pan at `Slow`; for the inter
/// transforms of docs/inter-encoder.md step 9, K P P P at 128x96 4:2:0 8-bit `Slow` of flat
/// 32x32 tiles under sharp dots new in each frame, dense in the left half and sparse in the
/// right (`dots_128x96_420_8b_slow`); K P K P of the moving block at 128x96; 40 frames at
/// 128x96 `Default` (suffix `_40f`; every reference slot of docs/inter-encoder.md 4.1 in use)
/// of noise that comes back every 16 frames in 4:2:0 8-bit, the fractional shift in 4:2:0
/// 10-bit and the pan in monochrome 8-bit; for the compound and skip mode of
/// docs/inter-encoder.md step 7, at 128x96 `Default`, a still texture under grain new in each
/// frame (6 frames, 4:2:0 8-bit and monochrome 10-bit) and the still texture (5 frames, 4:2:0
/// 10-bit); for the switchable filters of docs/inter-encoder.md step 10 (`Prune::FILTERS` on,
/// suffix `_filters`), 6 frames of the fractional shift under noise new in each frame at 128x96
/// 4:2:0 8-bit `Default`, 10-bit `Slow`, and at 256x192 8-bit `Default` in two tile columns
/// (a searched multi-tile stream); for the CDF inheritance of docs/inter-encoder.md step 10
/// (a1), with `Prune::CDFS` set explicitly (suffix `_cdfs`; it is in the default now), 8 frames
/// of the fractional shift at 128x96 4:2:0 8-bit `Default`, 6 of it at 128x96 monochrome 10-bit
/// `Slow` and 6 of
/// regions that want different CDEF strengths (the `quads` image of `tests/encode.rs`, moving)
/// in 2x2 tiles at 256x192 4:2:0 8-bit `Default`, quality 40. Each is `v-<name>.obu`, its
/// temporal units one after another, and `v-<name>.recon.yuv`, the reconstruction of every
/// frame in order. Returns the number of streams and of frames written,
/// `DebugHooks::inter_tx_counts` summed over every `Slow` stream and
/// `DebugHooks::filter_counts` over every stream and `DebugHooks::mfmv_counts` over the
/// `_mfmv` ones.
#[cfg(feature = "unstable-video")]
fn videos(dir: &std::path::Path) -> (usize, usize, [u64; 4], [u64; 3], [u64; 2]) {
    /// A moving content: `f(t, plane, x, y)` is sample `(x, y)` of frame `t` at 8 bit, with
    /// `(x, y)` in luma samples on every plane. As in `tests/encode.rs`.
    type Moving = fn(usize, usize, usize, usize) -> u16;
    /// A texture with gradients and a pattern of period 17.
    fn tex(p: usize, x: usize, y: usize) -> u16 {
        (40 + (x + y / 2) % 160 * (p + 1) / 2 + (x * 7 + y * 13) % 17).min(255) as u16
    }
    /// The distance of `a` to the nearest multiple of `period`: a triangle wave.
    fn tri(a: usize, period: usize) -> usize {
        let m = a % period;
        m.min(period - m)
    }
    /// A hash of the arguments (splitmix64), for noise.
    fn hash(t: usize, p: usize, x: usize, y: usize) -> u64 {
        let mut z = ((t as u64) << 48) ^ ((p as u64) << 40) ^ ((y as u64) << 20) ^ (x as u64);
        z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    let moving: [(&str, Moving); 6] = [
        ("shift", |t, p, x, y| tex(p, x + 3 * t, y + 2 * t)),
        ("frac", |t, p, x, y| {
            let (qx, qy) = (4 * x + 3 * t, 4 * y + 2 * t);
            (60 + tri(qx, 128) + tri(qy + qx / 3, 96) / 2 + p * 20) as u16
        }),
        ("noise", |t, p, x, y| {
            (24 + hash(0, p, x + 2 * t, y) % 192 + hash(t + 1, p, x, y) % 16) as u16
        }),
        ("cut", |t, p, x, y| {
            if t < 2 {
                tex(p, x + 2 * t, y + t)
            } else if (x / 8 + y / 8).is_multiple_of(2) {
                (50 + p * 30 + y / 4) as u16
            } else {
                (190 - p * 30) as u16
            }
        }),
        ("block", |t, p, x, y| {
            let (bx, by) = (8 + 5 * t, 6 + 3 * t);
            if (bx..bx + 24).contains(&x) && (by..by + 16).contains(&y) {
                (200 - ((x - bx) * 5 + (y - by) * 3) % 40 - p * 20) as u16
            } else {
                (30 + x / 2 + y / 3 + p * 10) as u16
            }
        }),
        ("pan", |t, p, x, y| {
            let (ox, oy) = [(16, 16), (23, 21), (16, 16), (9, 11)][t % 4];
            tex(p, x + ox, y + oy)
        }),
    ];
    let formats = [
        (Layout::Yuv420, "420", 8u8),
        (Layout::Yuv420, "420", 10),
        (Layout::Mono, "400", 8),
        (Layout::Mono, "400", 10),
    ];
    let mut streams = Vec::new();
    for (w, h) in [(64, 64), (65, 33), (200, 120)] {
        for (layout, l) in [(Layout::Yuv420, "420"), (Layout::Mono, "400")] {
            for bit_depth in [8u8, 10] {
                let name = format!("kpp_{w}x{h}_{l}_{bit_depth}b");
                let fmt = (w, h, bit_depth, layout);
                streams.push((name, fmt, 0, None, 3, Speed::Default, None));
            }
        }
    }
    let kpkp = "kpkp_96x72_420_8b".to_string();
    let fmt = (96, 72, 8, Layout::Yuv420);
    streams.push((kpkp, fmt, 2, None, 4, Speed::Default, None));
    let tiles = "tiles10_256x192_420_8b".to_string();
    let fmt = (256, 192, 8, Layout::Yuv420);
    streams.push((tiles, fmt, 0, Some((1, 0)), 3, Speed::Default, None));
    let speeds = [
        (Speed::Default, ""),
        (Speed::Slow, "_slow"),
        (Speed::Quick, "_quick"),
        (Speed::Fast, "_fast"),
    ];
    for (s, (speed, suffix)) in speeds.into_iter().enumerate() {
        for (i, (c, f)) in moving.into_iter().enumerate() {
            for (j, (layout, l, bit_depth)) in formats.into_iter().enumerate() {
                if speed != Speed::Default && j != (i + s) % 4 {
                    continue;
                }
                let name = format!("{c}_128x96_{l}_{bit_depth}b{suffix}");
                let fmt = (128, 96, bit_depth, layout);
                streams.push((name, fmt, 0, None, 4, speed, Some(f)));
            }
        }
    }
    for (c, f) in [moving[1], moving[5]] {
        let name = format!("{c}_65x33_420_8b_slow");
        let fmt = (65, 33, 8, Layout::Yuv420);
        streams.push((name, fmt, 0, None, 4, Speed::Slow, Some(f)));
    }
    // docs/inter-encoder.md step 9 at `Slow`: flat 32x32 tiles under sharp dots new in each
    // frame, dense on the left (for `IDTX` on 32x32 transforms) and sparse on the right (for
    // split transforms).
    let dots: Moving = |t, p, x, y| {
        let tile = 60 + (hash(0, p, x / 32, y / 32) % 128) as u16;
        let h = hash(t + 1, p, x, y);
        let dot = if x < 64 {
            h.is_multiple_of(24)
        } else {
            h.is_multiple_of(400)
        };
        tile + 64 * u16::from(dot)
    };
    let name = "dots_128x96_420_8b_slow".to_string();
    let fmt = (128, 96, 8, Layout::Yuv420);
    streams.push((name, fmt, 0, None, 4, Speed::Slow, Some(dots)));
    let kpkp = "kpkp_block_128x96_420_8b".to_string();
    let fmt = (128, 96, 8, Layout::Yuv420);
    streams.push((kpkp, fmt, 2, None, 4, Speed::Default, Some(moving[4].1)));
    // Noise that comes back every 16 frames (the golden interval), a moving texture between.
    let returning: Moving = |t, p, x, y| {
        if t.is_multiple_of(16) {
            (24 + hash(0, p, x, y) % 192) as u16
        } else {
            tex(p, x + 2 * t, y + t)
        }
    };
    for ((c, f), (layout, l, bit_depth)) in [
        (("returning", returning), formats[0]),
        (moving[1], formats[1]),
        (moving[5], formats[2]),
    ] {
        let name = format!("{c}_128x96_{l}_{bit_depth}b_40f");
        let fmt = (128, 96, bit_depth, layout);
        streams.push((name, fmt, 0, None, 40, Speed::Default, Some(f)));
    }
    // docs/inter-encoder.md step 7: a still texture under grain new in each frame (compound
    // blocks) and the still texture (skip mode).
    let grain: Moving = |t, p, x, y| tex(p, x, y) * 3 / 4 + (hash(t + 1, p, x, y) % 32) as u16;
    let still: Moving = |_, p, x, y| tex(p, x, y);
    for ((c, f), (layout, l, bit_depth), n) in [
        (("grain", grain), formats[0], 6),
        (("grain", grain), formats[3], 6),
        (("still", still), formats[1], 5),
    ] {
        let name = format!("{c}_128x96_{l}_{bit_depth}b");
        let fmt = (128, 96, bit_depth, layout);
        streams.push((name, fmt, 0, None, n, Speed::Default, Some(f)));
    }
    // docs/inter-encoder.md step 10, switchable filters (`Prune::FILTERS` on, suffix
    // `_filters`): the fractional shift under noise new in each frame, 6 frames.
    let frac_noise: Moving = |t, p, x, y| {
        let (qx, qy) = (4 * x + 3 * t, 4 * y + 2 * t);
        let v = 60 + tri(qx, 128) + tri(qy + qx / 3, 96) / 2 + p * 20;
        (v as u64 + hash(t + 1, p, x, y) % 16) as u16
    };
    let tiled = Some((1, 0));
    for (w, h, bit_depth, tiles, speed, suffix) in [
        (128, 96, 8u8, None, Speed::Default, ""),
        (128, 96, 10, None, Speed::Slow, "_slow"),
        (256, 192, 8, tiled, Speed::Default, "_tiles10"),
    ] {
        let name = format!("fracnoise_{w}x{h}_420_{bit_depth}b{suffix}_filters");
        let fmt = (w, h, bit_depth, Layout::Yuv420);
        streams.push((name, fmt, 0, tiles, 6, speed, Some(frac_noise)));
    }
    // docs/inter-encoder.md step 10 (a1): the streams named `..._cdfs` are coded with
    // `Prune::CDFS` on the default rules (frame-end CDFs saved, inter frames code with LAST's
    // and decide on the defaults): 8-bit, 10-bit at `Slow`, and one in 2x2 tiles at quality 40
    // (`_q40`) of regions that want different CDEF strengths, for pass 2. The bit is now in
    // `Prune::DEFAULT` and every stream has it; these set it explicitly and are kept.
    let name = "frac_128x96_420_8b_cdfs".to_string();
    let fmt = (128, 96, 8, Layout::Yuv420);
    streams.push((name, fmt, 0, None, 8, Speed::Default, Some(moving[1].1)));
    let name = "frac_128x96_400_10b_slow_cdfs".to_string();
    let fmt = (128, 96, 10, Layout::Mono);
    streams.push((name, fmt, 0, None, 6, Speed::Slow, Some(moving[1].1)));
    // The `quads` image of `tests/encode.rs` at 256x192, moving 2 samples across per frame.
    let quads: Moving = |t, p, x, y| {
        let x = x + 2 * t;
        let n = ((x * 31 + y * 17 + p * 3) % 23) as u16;
        match (x < 128, y < 96) {
            (true, true) => (40 + x / 3 + y / 3) as u16,
            (false, true) => 60 + n * 6,
            (true, false) if (x + y) % 16 < 8 => 50,
            (true, false) => 200,
            (false, false) => (100 + (x % 9) * 10 + y % 5) as u16,
        }
    };
    let name = "quads_256x192_420_8b_tiles11_q40_cdfs".to_string();
    let fmt = (256, 192, 8, Layout::Yuv420);
    let content = Some(quads);
    streams.push((name, fmt, 0, Some((1, 1)), 6, Speed::Default, content));
    // docs/inter-encoder.md step 10 (b), `Prune::MFMV` set explicitly (suffix `_mfmv`; the stream
    // has `enable_ref_frame_mvs` and every inter frame `use_ref_frame_mvs`; the bit is in
    // `Prune::DEFAULT` now and these are kept), 18 frames so that
    // frame 17, where LAST first projects, is coded: the fractional shift at 128x96 4:2:0
    // 10-bit, and under noise at 256x192 8-bit in two tile columns (a searched multi-tile
    // stream, whose tiles read the shared motion field).
    let name = "frac_128x96_420_10b_mfmv".to_string();
    let fmt = (128, 96, 10, Layout::Yuv420);
    streams.push((name, fmt, 0, None, 18, Speed::Default, Some(moving[1].1)));
    let name = "fracnoise_256x192_420_8b_tiles10_mfmv".to_string();
    let fmt = (256, 192, 8, Layout::Yuv420);
    streams.push((name, fmt, 0, tiled, 18, Speed::Default, Some(frac_noise)));
    // The hierarchy of depth 1 (docs/inter-encoder.md 2.1, names with `h1_`): each two inter
    // frames coded the later first, as a hidden frame that a `show_existing_frame` shows after
    // the earlier; the fractional shift at 10-bit (17 frames: the last one held to the flush),
    // in two tile columns under light noise (18 frames), and a still pattern, whose frames between
    // take skip mode from a past and a later frame.
    let name = "h1_frac_128x96_420_10b".to_string();
    let fmt = (128, 96, 10, Layout::Yuv420);
    streams.push((name, fmt, 0, None, 17, Speed::Default, Some(moving[1].1)));
    // Noise of 0 to 2, below the grain gate, so the stream has hidden frames.
    let light: Moving = |t, p, x, y| {
        let (qx, qy) = (4 * x + 3 * t, 4 * y + 2 * t);
        let v = 60 + tri(qx, 128) + tri(qy + qx / 3, 96) / 2 + p * 20;
        (v as u64 + hash(t + 1, p, x, y) % 3) as u16
    };
    let name = "h1_fracnoise_256x192_420_8b_tiles10".to_string();
    let fmt = (256, 192, 8, Layout::Yuv420);
    streams.push((name, fmt, 0, tiled, 18, Speed::Default, Some(light)));
    // The fractional shift's first frame: `still` is noisy to the grain gate.
    let smooth: Moving = |_, p, x, y| {
        let (qx, qy) = (4 * x, 4 * y);
        (60 + tri(qx, 128) + tri(qy + qx / 3, 96) / 2 + p * 20) as u16
    };
    let name = "still_h1_128x96_420_8b".to_string();
    let fmt = (128, 96, 8, Layout::Yuv420);
    streams.push((name, fmt, 0, None, 6, Speed::Default, Some(smooth)));
    let (count, mut frames) = (streams.len(), 0);
    let cancel = AtomicBool::new(false);
    // `DebugHooks::inter_tx_counts` over every `Slow` stream.
    let tx_counts: [AtomicU64; 4] = Default::default();
    // `DebugHooks::filter_counts` over every stream (every one switches filters).
    let filter_counts: [AtomicU64; 3] = Default::default();
    // `DebugHooks::mfmv_counts` over the `_mfmv` streams (every stream but `still_` has the bit
    // now; the counts stay those of the streams that set it explicitly).
    let mfmv_counts: [AtomicU64; 2] = Default::default();
    for (name, (w, h, bit_depth, layout), key_interval, tiles, n, speed, content) in streams {
        let format = VideoFormat {
            width: w,
            height: h,
            bit_depth,
            layout,
            color: UNSPECIFIED,
        };
        let opts = VideoOptions {
            quality: if name.contains("_q40") { 40 } else { 85 },
            speed,
            timing: VideoTiming {
                timescale: 30,
                min_gap: Some(1),
                max_frames_per_second: 30,
            },
            key_interval,
            rate_cap: None,
        };
        let filters = name.ends_with("_filters");
        let cdfs = name.ends_with("_cdfs");
        let mfmv = name.ends_with("_mfmv");
        // The still stream takes the filters and `MFMV` off (`Prune::DEFAULT.rules &
        // !(Prune::FILTERS | Prune::MFMV)`, 953: the CDF inheritance stays on, which decides as
        // without it), under which it is coded as skip mode: with switchable filters its first
        // inter frame can differ from the key frame, and skip mode then loses
        // (docs/inter-encoder.md step 10, still content).
        let still = name.starts_with("still_");
        let mut rules = if still {
            Prune::DEFAULT.rules & !(Prune::FILTERS | Prune::MFMV)
        } else {
            Prune::DEFAULT.rules | Prune::FILTERS
        };
        if cdfs {
            rules |= Prune::CDFS;
        }
        if mfmv {
            rules |= Prune::MFMV;
        }
        let hooks = DebugHooks {
            inter_skip: content.is_none(),
            tile_layout_log2: tiles,
            inter_tx_counts: if speed == Speed::Slow {
                Some(&tx_counts)
            } else {
                None
            },
            prune: (filters || cdfs || still || mfmv).then_some(Prune {
                rules,
                ..Prune::DEFAULT
            }),
            filter_counts: Some(&filter_counts),
            mfmv_counts: if mfmv { Some(&mfmv_counts) } else { None },
            ..DebugHooks::default()
        };
        // The `h1_` streams at depth 1, the others at depth 0.
        let hierarchy = Hierarchy {
            max_depth: u8::from(name.contains("h1_")),
            level_ceiling: 19,
        };
        let limits = Limits::default();
        let e = video_encoder_hierarchy_debug(&format, &opts, &hierarchy, &limits, &hooks);
        let mut e = e.unwrap_or_else(|e| panic!("v-{name}: {e:?}"));
        let mut shown = Vec::new();
        // Plane samples to luma samples, for the moving contents.
        let s = |p: usize| 1 + usize::from(p > 0 && layout == Layout::Yuv420);
        for t in 0..n {
            let k = t as usize;
            let planes = match content {
                Some(f) => make_planes(w, h, layout, |p, x, y| {
                    f(k, p, x * s(p), y * s(p)) << (bit_depth - 8)
                }),
                None => make_planes(w, h, layout, |p, x, y| {
                    let v =
                        40 + (x + 3 * k + y / 2) % 160 * (p + 1) / 2 + (x * 7 + y * 13 + k) % 17;
                    (v.min(255) << (bit_depth - 8)) as u16
                }),
            };
            let frame = VideoFrame {
                image: image((w, h, bit_depth, layout), &planes),
                pts: t,
                force_key: false,
                metadata: &[],
            };
            let units = encode_video_units_debug(&mut e, Some(&frame), &limits, &cancel, &hooks)
                .unwrap_or_else(|e| panic!("v-{name} frame {t}: {e:?}"));
            shown.extend(units);
        }
        // A frame held at the end (depth 1) comes out at the flush.
        let tail = encode_video_units_debug(&mut e, None, &limits, &cancel, &hooks)
            .unwrap_or_else(|e| panic!("v-{name} flush: {e:?}"));
        shown.extend(tail);
        let (mut obus, mut yuv) = (Vec::new(), Vec::new());
        for (unit, recon) in shown {
            obus.extend_from_slice(&unit.obus);
            yuv.extend(yuv_bytes(&recon, bit_depth));
            frames += 1;
        }
        std::fs::write(dir.join(format!("v-{name}.obu")), obus).expect("write .obu");
        std::fs::write(dir.join(format!("v-{name}.recon.yuv")), yuv).expect("write .recon.yuv");
    }
    let tx = tx_counts.map(AtomicU64::into_inner);
    let filters = filter_counts.map(AtomicU64::into_inner);
    let mfmv = mfmv_counts.map(AtomicU64::into_inner);
    (count, frames, tx, filters, mfmv)
}

/// Writes every image once, at the speed of `out`.
fn images(out: &mut Out) {
    let planes = make_planes(64, 64, Layout::Yuv420, |_, _, _| 100);
    let opts = EncodeOptions::default();
    out.write(
        "flat_64x64_420_8b",
        (64, 64, 8, Layout::Yuv420),
        &planes,
        &opts,
    );

    let mut x = 0x9e37_79b9_7f4a_7c15u64;
    for (w, h) in [(1, 1), (1, 65), (65, 1), (63, 63), (130, 67)] {
        for (layout, l) in LAYOUTS {
            for bit_depth in [8u8, 10] {
                let max = (1u64 << bit_depth) - 1;
                let planes = make_planes(w, h, layout, |_, _, _| {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    (x % (max + 1)) as u16
                });
                for quality in [0, 75, 100] {
                    let opts = EncodeOptions {
                        quality,
                        still_picture: bit_depth == 8,
                        ..EncodeOptions::default()
                    };
                    let name = format!("noise_{w}x{h}_{l}_{bit_depth}b_q{quality}");
                    out.write(&name, (w, h, bit_depth, layout), &planes, &opts);
                }
            }
        }
    }

    let (w, h) = (96, 72);
    for (layout, l) in LAYOUTS {
        for bit_depth in [8u8, 10] {
            let mut x = 0x1234_5678_9abc_def1u64;
            let max = (1i64 << bit_depth) - 1;
            let scale = 1i64 << (bit_depth - 8);
            let planes = make_planes(w, h, layout, |p, px, py| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                let noise = (x % 17) as i64 - 8;
                let v = 40 + (px as i64 * 2 + py as i64) * (p as i64 + 1) / 2 + noise;
                (v * scale).clamp(0, max) as u16
            });
            for quality in [20, 50, 90] {
                let opts = EncodeOptions {
                    quality,
                    ..EncodeOptions::default()
                };
                let name = format!("photo_{w}x{h}_{l}_{bit_depth}b_q{quality}");
                out.write(&name, (w, h, bit_depth, layout), &planes, &opts);
            }
        }
    }

    // The structured images of `rd_cost_drops`.
    type Gen = fn(usize, usize, usize) -> u16;
    let structured: [(&str, Gen); 5] = [
        ("gradient", |p, x, y| (20 + x + y / 2 + p * 10) as u16),
        ("edge", |p, x, y| {
            if x > y {
                200 - p as u16 * 20
            } else {
                40 + p as u16 * 20
            }
        }),
        ("vstripes", |_, x, _| {
            60 + 20 * (x % 12).min(12 - x % 12) as u16
        }),
        ("hstripes", |p, _, y| {
            60 + p as u16 * 10 + 25 * (y % 10).min(10 - y % 10) as u16
        }),
        ("box", |p, x, y| {
            if (24..88).contains(&x) && (40..100).contains(&y) {
                180 - p as u16 * 30
            } else {
                50 + p as u16 * 30
            }
        }),
    ];
    for (name, f) in structured {
        for (layout, l, bit_depth) in [(Layout::Yuv420, "420", 8u8), (Layout::Yuv444, "444", 10)] {
            let scale = 1u16 << (bit_depth - 8);
            let planes = make_planes(128, 128, layout, |p, x, y| f(p, x, y) * scale);
            let name = format!("{name}_128x128_{l}_{bit_depth}b");
            out.write(&name, (128, 128, bit_depth, layout), &planes, &opts);
        }
    }

    // The mixed images of `round_trip_filters`.
    let mixed: [(&str, Gen); 2] = [
        ("halves", |p, x, y| {
            if x < 128 {
                (30 + x / 2 + y / 4 + p * 10) as u16
            } else {
                let n = (x * 7 + y * 13 + p * 5) % 11;
                (if (x / 6) % 2 == 0 { 70 } else { 170 }) + n as u16
            }
        }),
        ("quads", |p, x, y| {
            let n = ((x * 31 + y * 17 + p * 3) % 23) as u16;
            match (x < 128, y < 128) {
                (true, true) => (40 + x / 3 + y / 3) as u16,
                (false, true) => 60 + n * 6,
                (true, false) => {
                    if (x + y) % 16 < 8 {
                        50
                    } else {
                        200
                    }
                }
                (false, false) => (100 + (x % 9) * 10 + y % 5) as u16,
            }
        }),
    ];
    for (name, f) in mixed {
        for (layout, l, bit_depth) in [
            (Layout::Yuv420, "420", 8u8),
            (Layout::Yuv444, "444", 10),
            (Layout::Mono, "400", 8),
        ] {
            let scale = 1u16 << (bit_depth - 8);
            let planes = make_planes(256, 256, layout, |p, x, y| f(p, x, y) * scale);
            for quality in [10, 40] {
                let opts = EncodeOptions {
                    quality,
                    ..EncodeOptions::default()
                };
                let name = format!("{name}_256x256_{l}_{bit_depth}b_q{quality}");
                out.write(&name, (256, 256, bit_depth, layout), &planes, &opts);
            }
        }
    }

    // The multi-tile layouts of `round_trip_tile_layouts`.
    for (w, h, cols_log2, rows_log2) in [
        (256u32, 192u32, 1u8, 0u8),
        (256, 192, 0, 1),
        (256, 192, 1, 1),
        (320, 200, 2, 1),
    ] {
        for (layout, l) in LAYOUTS {
            let planes = make_planes(w, h, layout, |p, x, y| {
                (40 + (x + y / 2) % 160 * (p + 1) / 2 + (x * 7 + y * 13) % 17).min(255) as u16
            });
            out.4.tile_layout_log2 = Some((cols_log2, rows_log2));
            let name = format!("tiles{cols_log2}{rows_log2}_{w}x{h}_{l}_8b");
            out.write(&name, (w, h, 8, layout), &planes, &opts);
            out.4.tile_layout_log2 = None;
        }
    }

    let planes = make_planes(4100, 8, Layout::Yuv420, |p, x, y| {
        ((p * 50 + x + y) % 256) as u16
    });
    out.write(
        "tiles_4100x8_420_8b",
        (4100, 8, 8, Layout::Yuv420),
        &planes,
        &opts,
    );
}
