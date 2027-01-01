//! Encoder round trips: `av1::decode` of every encoded temporal unit equals the encoder's own
//! reconstruction, sample for sample; and the input and limit checks. Images are synthetic.
//! `examples/encx.rs` repeats these images for the oracle job; keep the two sets the same.

use av1::fuzzing::{DebugHooks, EncodeStats, Prune, encode_debug, prune_spec};
use av1::{
    ColorInfo, EncodeOptions, Encoded, Error, Format, Image, Layout, Limits, Options, PlaneData,
    Speed, VideoTiming, choose_level, choose_level_depth, encode,
};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

const LAYOUTS: [Layout; 3] = [Layout::Yuv420, Layout::Yuv444, Layout::Mono];

fn unspecified() -> ColorInfo {
    ColorInfo {
        color_primaries: 2,
        transfer_characteristics: 2,
        matrix_coefficients: 2,
        color_range: false,
        chroma_sample_position: 0,
    }
}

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

fn image<'a>(w: u32, h: u32, bit_depth: u8, layout: Layout, planes: &'a [Vec<u16>]) -> Image<'a> {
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
        color: unspecified(),
    }
}

/// Encodes `img`, decodes the output and checks that the decode equals the reconstruction,
/// which it returns.
fn round_trip(img: &Image<'_>, opts: &EncodeOptions) -> Vec<Vec<u16>> {
    round_trip_with(img, opts, &DebugHooks::default()).0
}

/// [`round_trip`] with test `hooks`; also returns what the encode measured.
fn round_trip_with(
    img: &Image<'_>,
    opts: &EncodeOptions,
    hooks: &DebugHooks,
) -> (Vec<Vec<u16>>, EncodeStats) {
    let cancel = AtomicBool::new(false);
    let limits = Limits::default();
    let (enc, recon, stats) = encode_debug(img, opts, &limits, &cancel, hooks).unwrap();
    assert_eq!(&enc.obus[..2], &[0x12, 0x00], "temporal delimiter first");
    assert_eq!(enc.sample(), &enc.obus[2..]);
    assert_eq!(
        &enc.obus[2..2 + enc.sequence_header.len()],
        &enc.sequence_header[..]
    );
    // The same bytes come out of `encode`.
    // (`DebugHooks` holds a reference to a counter, so it has no `PartialEq`.)
    if format!("{hooks:?}") == format!("{:?}", DebugHooks::default()) {
        assert_eq!(encode(img, opts, &limits, &cancel).unwrap(), enc);
    }
    let frames = av1::decode(
        &enc.obus,
        Format::Section5,
        &Options::default(),
        &limits,
        &cancel,
    )
    .unwrap();
    let what = format!(
        "{}x{} {:?} {}-bit",
        img.width, img.height, img.layout, img.bit_depth
    );
    assert_eq!(frames.len(), 1, "{what}");
    let f = &frames[0];
    assert_eq!(
        (f.width, f.height, f.bit_depth),
        (img.width, img.height, img.bit_depth)
    );
    assert_eq!(f.planes.len(), recon.len(), "{what}");
    for (i, (p, r)) in f.planes.iter().zip(&recon).enumerate() {
        let got: Vec<u16> = match &p.data {
            PlaneData::U8(v) => v.iter().map(|&x| u16::from(x)).collect(),
            PlaneData::U16(v) => v.clone(),
        };
        assert_eq!(&got, r, "{what} plane {i}");
    }
    (recon, stats)
}

/// The structured synthetic images of the RD tests (smooth gradients, edges, stripes; no
/// noise), as `f(plane, x, y)` at 8 bit. The stripes are triangle waves: hard-edged stripes
/// leave error the 64x64 transform cannot code in any mode, which would swamp the sum.
type Gen = fn(usize, usize, usize) -> u16;
const STRUCTURED: [(&str, Gen); 5] = [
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

/// On the structured images, the RD cost (`EncodeStats::rd_cost`, the same lambda) of the mode
/// search is at most 1.02 times that of the fixed `DC_PRED` decisions on every image (the
/// fixed choice is one of the candidates; the 2% allows for the CDFs adapting along a
/// different path, and for the mode trials ranking on dead-zone levels while only each
/// block's winner and the write pass are coded with RDOQ; 1.015 on the 8-bit 4:2:0 gradient
/// when only the write pass had RDOQ) and below 0.9 times on the sum. Both round trip exactly.
/// The fixed
/// decisions keep the largest transform and `DCT_DCT`; the partition is searched in both
/// (measured 0.27 on the sum; 0.915 before the partition and transform search, when only the
/// 64x64 transform existed and sharp edges left error no mode removed).
#[test]
fn rd_cost_drops() {
    let (w, h) = (128u32, 128u32);
    let (mut sum_rd, mut sum_fixed) = (0u64, 0u64);
    let mut ratios = Vec::new();
    for (name, f) in STRUCTURED {
        for (layout, bit_depth) in [(Layout::Yuv420, 8u8), (Layout::Yuv444, 10)] {
            let scale = 1u16 << (bit_depth - 8);
            let planes = make_planes(w, h, layout, |p, x, y| f(p, x, y) * scale);
            let img = image(w, h, bit_depth, layout, &planes);
            let opts = EncodeOptions::default();
            let (_, rd) = round_trip_with(&img, &opts, &DebugHooks::default());
            let fixed_hooks = DebugHooks {
                fixed_modes: true,
                ..DebugHooks::default()
            };
            let (_, fixed) = round_trip_with(&img, &opts, &fixed_hooks);
            let what = format!("{name} {layout:?} {bit_depth}-bit");
            let ratio = rd.rd_cost as f64 / fixed.rd_cost as f64;
            ratios.push(format!("{what}: {ratio:.3}"));
            assert!(
                u128::from(rd.rd_cost) * 100 <= u128::from(fixed.rd_cost) * 102,
                "{what}: RD {} fixed {} ({ratio:.3}); {ratios:?}",
                rd.rd_cost,
                fixed.rd_cost
            );
            sum_rd += rd.rd_cost;
            sum_fixed += fixed.rd_cost;
        }
    }
    eprintln!("rd_cost ratios: {ratios:?}");
    assert!(
        u128::from(sum_rd) * 10 < u128::from(sum_fixed) * 9,
        "sum: RD {sum_rd} fixed {sum_fixed}; {ratios:?}"
    );
}

/// On the structured images, the RD cost of the partition search is at most 1.01 times that
/// of the fixed partition (`PARTITION_NONE` at 64x64, split only at the frame edge, which is
/// one of the candidates; the 1% allows for the CDFs adapting along a different path) on every
/// image and below 0.95 times on the sum. Both round trip exactly.
#[test]
fn rd_cost_partition() {
    let (w, h) = (128u32, 128u32);
    let (mut sum_rd, mut sum_fixed) = (0u64, 0u64);
    let mut ratios = Vec::new();
    for (name, f) in STRUCTURED {
        for (layout, bit_depth) in [(Layout::Yuv420, 8u8), (Layout::Yuv444, 10)] {
            let scale = 1u16 << (bit_depth - 8);
            let planes = make_planes(w, h, layout, |p, x, y| f(p, x, y) * scale);
            let img = image(w, h, bit_depth, layout, &planes);
            let opts = EncodeOptions::default();
            let (_, rd) = round_trip_with(&img, &opts, &DebugHooks::default());
            let fixed_hooks = DebugHooks {
                fixed_partition: true,
                ..DebugHooks::default()
            };
            let (_, fixed) = round_trip_with(&img, &opts, &fixed_hooks);
            let what = format!("{name} {layout:?} {bit_depth}-bit");
            let ratio = rd.rd_cost as f64 / fixed.rd_cost as f64;
            ratios.push(format!("{what}: {ratio:.3}"));
            assert!(
                u128::from(rd.rd_cost) * 100 <= u128::from(fixed.rd_cost) * 101,
                "{what}: RD {} fixed {} ({ratio:.3}); {ratios:?}",
                rd.rd_cost,
                fixed.rd_cost
            );
            sum_rd += rd.rd_cost;
            sum_fixed += fixed.rd_cost;
        }
    }
    assert_eq!(ratios.len(), 10);
    eprintln!("rd_cost ratios against the fixed partition: {ratios:?}");
    assert!(
        u128::from(sum_rd) * 20 < u128::from(sum_fixed) * 19,
        "sum: RD {sum_rd} fixed {sum_fixed}; {ratios:?}"
    );
}

/// Every `Speed` round trips exactly (odd sizes in each layout, and a photo-like image), and
/// on the photo-like image each speed writes different bytes, so each runs its own search.
#[test]
fn round_trip_speeds() {
    let mut x = 0x2545_f491_4f6c_dd1du64;
    for speed in [Speed::Slow, Speed::Default, Speed::Quick, Speed::Fast] {
        let opts = EncodeOptions {
            speed,
            ..EncodeOptions::default()
        };
        for (w, h) in [(65, 33), (33, 65)] {
            for layout in LAYOUTS {
                let planes = make_planes(w, h, layout, |p, px, py| {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    (40 + px + py / 2 + p * 20) as u16 + (x % 24) as u16
                });
                round_trip(&image(w, h, 8, layout, &planes), &opts);
            }
        }
    }
    let planes = make_planes(96, 72, Layout::Yuv420, |p, x, y| {
        let t = (x * 7 + y * 3) % 23;
        (20 + x / 2 + y / 2 + p * 10 + t * 4) as u16
    });
    let img = image(96, 72, 8, Layout::Yuv420, &planes);
    let bytes: Vec<Vec<u8>> = [Speed::Slow, Speed::Default, Speed::Quick, Speed::Fast]
        .into_iter()
        .map(|speed| {
            let opts = EncodeOptions {
                speed,
                ..EncodeOptions::default()
            };
            round_trip(&img, &opts);
            encode(&img, &opts, &Limits::default(), &AtomicBool::new(false))
                .unwrap()
                .obus
        })
        .collect();
    assert_eq!(bytes.len(), 4);
    assert_ne!(bytes[0], bytes[1], "Slow and Default");
    assert_ne!(bytes[3], bytes[1], "Fast and Default");
}

/// `EncodeOptions::speed` reaches the partition search. Both encodes use
/// `DebugHooks::fixed_modes` (`DC_PRED`, the largest transform size and `DCT_DCT`, so the
/// transform type search, the other user of the speed inside a tile, is off; with
/// `fixed_modes` the mode search tries `DC_PRED` alone at every speed; and the filter search
/// runs after the partitions are chosen), so the partition candidates are all that differs
/// between `Fast` and `Slow`. The
/// image is flat 8x8 tiles of different levels (a block that follows the tiles leaves at most a
/// DC residual; a larger one codes the tile edges; a periodic texture costs about the same at
/// every size, so it gives no split under `DC_PRED`), at 128x64 so that every superblock is
/// inside the frame and no frame edge forces a small block. `Fast` and `Slow` choose different
/// partitions (`EncodeStats::mi_sizes`), and no `Fast` block has a side under 16. If
/// `partition.rs` ignored `te.speed` (say a fixed `Speed::Default` in `candidates`), both
/// encodes would run the same search on the same input and choose the same partitions, so the
/// first assertion fails; if `Fast` lost its 16 minimum, the second does wherever smaller
/// blocks win.
#[test]
fn speed_reaches_partition_search() {
    let planes = make_planes(128, 64, Layout::Yuv420, |p, x, y| {
        (20 + (x / 8 * 73 + y / 8 * 151 + p * 29) % 11 * 20) as u16
    });
    let img = image(128, 64, 8, Layout::Yuv420, &planes);
    let hooks = DebugHooks {
        fixed_modes: true,
        ..DebugHooks::default()
    };
    let mi_sizes = |speed| {
        let opts = EncodeOptions {
            speed,
            ..EncodeOptions::default()
        };
        round_trip_with(&img, &opts, &hooks).1.mi_sizes
    };
    let (fast, slow) = (mi_sizes(Speed::Fast), mi_sizes(Speed::Slow));
    assert_eq!(fast.len(), 32 * 16, "MiCols x MiRows");
    assert_ne!(fast, slow, "Fast and Slow chose the same partitions");
    // The block sizes with a side under 16 (spec order): 4x4 to 16x8, 4x16 to 32x8.
    let small = |&b: &u8| matches!(b, 0..=5 | 16..=19);
    assert!(!fast.iter().any(small), "Fast: {fast:?}");
}

#[test]
fn round_trip_flat() {
    let planes = make_planes(64, 64, Layout::Yuv420, |_, _, _| 100);
    round_trip(
        &image(64, 64, 8, Layout::Yuv420, &planes),
        &EncodeOptions::default(),
    );
}

/// `cancel_after_sb_rows`: 0 cancels before any row, 1 after the first of two rows, 2 after the
/// last row (the flag is still set when the tiles end), and 3 never. No row starts once the
/// flag is set.
#[test]
fn cancel_hook() {
    let planes = make_planes(64, 128, Layout::Yuv420, |_, _, _| 100);
    let img = image(64, 128, 8, Layout::Yuv420, &planes);
    let opts = EncodeOptions::default();
    let limits = Limits::default();
    for (n, cancelled) in [(0, true), (1, true), (2, true), (3, false)] {
        let cancel = AtomicBool::new(false);
        let rows = AtomicU32::new(0);
        let hooks = DebugHooks {
            cancel_after_sb_rows: Some(n),
            rows_after_cancel: Some(&rows),
            ..DebugHooks::default()
        };
        let r = encode_debug(&img, &opts, &limits, &cancel, &hooks);
        assert_eq!(matches!(r, Err(Error::Cancelled)), cancelled, "n = {n}");
        assert_eq!(r.is_ok(), !cancelled, "n = {n}");
        assert_eq!(rows.load(Ordering::Relaxed), 0, "n = {n}");
    }
}

#[test]
fn round_trip_odd_sizes() {
    let mut x = 0x9e37_79b9_7f4a_7c15u64;
    for (w, h) in [(1, 1), (1, 65), (65, 1), (63, 63), (130, 67)] {
        for layout in LAYOUTS {
            for bit_depth in [8u8, 10] {
                let max = (1u64 << bit_depth) - 1;
                let planes = make_planes(w, h, layout, |_, _, _| {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    (x % (max + 1)) as u16
                });
                // The full sequence header and key frame path at 10 bit, the still picture at 8.
                // The residual is coded at every quality; 100 gives the largest levels.
                for quality in [0, 75, 100] {
                    let opts = EncodeOptions {
                        quality,
                        still_picture: bit_depth == 8,
                        ..EncodeOptions::default()
                    };
                    round_trip(&image(w, h, bit_depth, layout, &planes), &opts);
                }
            }
        }
    }
}

/// Smooth gradients with noise, as a photograph has: the round trip is exact, and the error
/// against the source (the sum of squares over the planes, so the PSNR) falls as `quality`
/// rises.
#[test]
fn round_trip_photo_like() {
    let (w, h) = (96, 72);
    for layout in LAYOUTS {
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
            let img = image(w, h, bit_depth, layout, &planes);
            let mut last = u64::MAX;
            for quality in [20, 50, 90] {
                let opts = EncodeOptions {
                    quality,
                    ..EncodeOptions::default()
                };
                let recon = round_trip(&img, &opts);
                let sse: u64 = recon
                    .iter()
                    .zip(&planes)
                    .flat_map(|(r, s)| r.iter().zip(s))
                    .map(|(&a, &b)| (i64::from(a) - i64::from(b)).pow(2) as u64)
                    .sum();
                assert!(
                    sse < last,
                    "{layout:?} {bit_depth}-bit quality {quality}: SSE {sse}, before {last}"
                );
                last = sse;
            }
        }
    }
}

/// Wider than 4096: the spec requires two tile columns.
#[test]
fn round_trip_tiles() {
    let planes = make_planes(4100, 8, Layout::Yuv420, |p, x, y| {
        ((p * 50 + x + y) % 256) as u16
    });
    round_trip(
        &image(4100, 8, 8, Layout::Yuv420, &planes),
        &EncodeOptions::default(),
    );
}

#[test]
fn invalid_input_is_an_error() {
    let cancel = AtomicBool::new(false);
    let limits = Limits {
        max_width: 1 << 20,
        max_height: 1 << 20,
        max_pixels: 1 << 40,
        ..Limits::default()
    };
    let opts = EncodeOptions::default();
    let p420 = make_planes(8, 8, Layout::Yuv420, |_, _, _| 0);
    let p444 = make_planes(8, 8, Layout::Yuv444, |_, _, _| 0);
    let mono = make_planes(8, 8, Layout::Mono, |_, _, _| 0);
    let good = image(8, 8, 8, Layout::Yuv420, &p420);
    assert!(encode(&good, &opts, &limits, &cancel).is_ok());

    let mut cases: Vec<(&str, Image<'_>, EncodeOptions)> = Vec::new();
    let high = make_planes(8, 8, Layout::Yuv420, |p, x, y| {
        if (p, x, y) == (2, 3, 3) { 256 } else { 0 }
    });
    cases.push((
        "sample above 255",
        image(8, 8, 8, Layout::Yuv420, &high),
        opts,
    ));
    let high10 = make_planes(8, 8, Layout::Mono, |_, x, _| if x == 7 { 1024 } else { 0 });
    cases.push((
        "sample above 1023",
        image(8, 8, 10, Layout::Mono, &high10),
        opts,
    ));
    let mut short = good;
    short.planes[1] = &p420[1][..15];
    cases.push(("plane too short", short, opts));
    let mut narrow = good;
    narrow.strides[0] = 7;
    cases.push(("stride below width", narrow, opts));
    let mut uv = image(8, 8, 8, Layout::Mono, &mono);
    uv.planes[1] = &p420[1];
    cases.push(("U not empty for Mono", uv, opts));
    let empty: [&[u16]; 3] = [&[]; 3];
    for (w, h) in [(0, 8), (8, 0), (65537, 1), (1, 65537)] {
        let img = Image {
            width: w,
            height: h,
            planes: empty,
            strides: [w as usize; 3],
            ..good
        };
        cases.push(("size outside 1..=65536", img, opts));
    }
    let mut bd = good;
    bd.bit_depth = 12;
    cases.push(("bit depth 12", bd, opts));
    let srgb = ColorInfo {
        color_primaries: 1,
        transfer_characteristics: 13,
        matrix_coefficients: 0,
        color_range: true,
        chroma_sample_position: 0,
    };
    let mut c = good;
    c.color = srgb;
    cases.push(("(1, 13, 0) with 4:2:0", c, opts));
    let mut c = good;
    c.color.matrix_coefficients = 0;
    cases.push(("identity matrix with 4:2:0", c, opts));
    let mut c = image(8, 8, 8, Layout::Yuv444, &p444);
    c.color = ColorInfo {
        color_range: false,
        ..srgb
    };
    cases.push(("(1, 13, 0) studio range", c, opts));
    let mut c = good;
    c.color.chroma_sample_position = 3;
    cases.push(("chroma_sample_position 3", c, opts));
    cases.push((
        "quality 101",
        good,
        EncodeOptions {
            quality: 101,
            ..opts
        },
    ));
    for (what, img, o) in &cases {
        let r = encode(img, o, &limits, &cancel);
        assert!(matches!(r, Err(Error::InvalidInput(_))), "{what}: {r:?}");
    }
}

#[test]
fn one_row_plane_takes_any_stride() {
    // No row starts at `stride` in a plane of one row, so a stride up to `usize::MAX` is valid
    // input and changes nothing.
    let cancel = AtomicBool::new(false);
    let (opts, limits) = (EncodeOptions::default(), Limits::default());
    // (2, 4:2:0) has one chroma row under two luma rows.
    for (h, layout) in [(1, Layout::Mono), (1, Layout::Yuv444), (2, Layout::Yuv420)] {
        let planes = make_planes(16, h, layout, |p, x, y| ((p + x + y) * 77 % 91) as u16);
        let packed = image(16, h, 8, layout, &planes);
        let want = encode(&packed, &opts, &limits, &cancel).unwrap();
        let mut wide = packed;
        for (stride, (_, rows)) in wide.strides.iter_mut().zip(plane_dims(16, h, layout)) {
            if rows == 1 {
                *stride = usize::MAX;
            }
        }
        let got = encode(&wide, &opts, &limits, &cancel).unwrap();
        assert!(got.obus == want.obus, "height {h} {layout:?}");
    }
}

#[test]
fn limits_checked_before_alloc() {
    let cancel = AtomicBool::new(false);
    let opts = EncodeOptions::default();
    // Empty planes: the limit error comes before the planes are read.
    let img = |w, h| Image {
        width: w,
        height: h,
        bit_depth: 8,
        layout: Layout::Yuv420,
        planes: [&[], &[], &[]],
        strides: [w as usize; 3],
        color: unspecified(),
    };
    assert_eq!(
        encode(&img(70000, 1), &opts, &Limits::default(), &cancel),
        Err(Error::WidthLimit)
    );
    let small = Limits {
        max_pixels: 100,
        ..Limits::default()
    };
    assert_eq!(
        encode(&img(11, 10), &opts, &small, &cancel),
        Err(Error::PixelLimit)
    );
}

/// Gradients plus noise, as a photograph has (`round_trip_photo_like`), of any size.
fn photo(w: u32, h: u32, layout: Layout, bit_depth: u8, seed: u64) -> Vec<Vec<u16>> {
    let mut x = seed | 1;
    let max = (1i64 << bit_depth) - 1;
    let scale = 1i64 << (bit_depth - 8);
    make_planes(w, h, layout, |p, px, py| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let noise = (x % 17) as i64 - 8;
        let v = 40 + ((px + py / 2) % 160) as i64 * (p as i64 + 1) / 2 + noise;
        (v * scale).clamp(0, max) as u16
    })
}

/// Images whose regions want different filters: a smooth gradient beside noisy stripes with
/// hard edges, at 256x256 (16 superblocks), `f(plane, x, y)` at 8 bit.
const MIXED: [(&str, Gen); 2] = [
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

/// The filter search on: every encode round trips (the decoders output the deblocked and CDEF
/// filtered frame, which the reconstruction must equal). Over these images and qualities the
/// search picks a nonzero luma loop filter level at least once, and `cdef_bits > 0` at least
/// once, so the `cdef_idx` literals of pass 2 are exercised. `Speed::Fast`, to keep the test
/// time down (the filter search does not depend on the speed, but for the 8 CDEF candidates of
/// `Fast` instead of 16).
#[test]
fn round_trip_filters() {
    let mut seen = Vec::new();
    for (name, f) in MIXED {
        for (layout, bit_depth) in [
            (Layout::Yuv420, 8u8),
            (Layout::Yuv444, 10),
            (Layout::Mono, 8),
        ] {
            let scale = 1u16 << (bit_depth - 8);
            let planes = make_planes(256, 256, layout, |p, x, y| f(p, x, y) * scale);
            let img = image(256, 256, bit_depth, layout, &planes);
            for quality in [10, 40, 70] {
                let opts = EncodeOptions {
                    quality,
                    speed: Speed::Fast,
                    ..EncodeOptions::default()
                };
                let (_, s) = round_trip_with(&img, &opts, &DebugHooks::default());
                seen.push((name, layout, quality, s.loop_filter_level, s.cdef_bits));
            }
        }
    }
    assert_eq!(seen.len(), 18);
    assert!(seen.iter().any(|s| s.3[0] > 0), "{seen:?}");
    assert!(seen.iter().any(|s| s.4 > 0), "{seen:?}");
}

/// Pass 2 in parallel (docs/inter-encoder.md step T1): the 4:2:0 images of
/// `round_trip_filters` in 2x2 tiles give the same bytes and reconstruction at 1, 2, 3 and 4
/// threads, which round trip, and pass 2 runs (`cdef_bits > 0`) for at least one of them.
#[test]
fn tiles_pass2_same_bytes() {
    let hooks = DebugHooks {
        tile_layout_log2: Some((1, 1)),
        ..DebugHooks::default()
    };
    let cancel = AtomicBool::new(false);
    let mut bits = Vec::new();
    for (name, f) in MIXED {
        let planes = make_planes(256, 256, Layout::Yuv420, f);
        let img = image(256, 256, 8, Layout::Yuv420, &planes);
        for quality in [10, 40, 70] {
            let opts = EncodeOptions {
                quality,
                speed: Speed::Fast,
                ..EncodeOptions::default()
            };
            let (recon, s) = round_trip_with(&img, &opts, &hooks);
            assert_eq!(s.tiles, (2, 2));
            bits.push(s.cdef_bits);
            let what = format!("{name} quality {quality}");
            let one = Limits {
                max_threads: 1,
                ..Limits::default()
            };
            let (want, want_recon, _) = encode_debug(&img, &opts, &one, &cancel, &hooks).unwrap();
            assert!(want_recon == recon, "{what}");
            for threads in [2, 3, 4] {
                let lim = Limits {
                    max_threads: threads,
                    ..Limits::default()
                };
                let (got, rec, _) = encode_debug(&img, &opts, &lim, &cancel, &hooks).unwrap();
                assert!(got == want && rec == recon, "{what}: {threads} threads");
            }
        }
    }
    assert!(bits.iter().any(|&b| b > 0), "{bits:?}");
}

/// The squared error against the source after the filters is at most that with the filters
/// off (`DebugHooks::no_filters`) on every image (level 0 and strength 0 are candidates, and
/// pass 1 is the same), and 5% below it on the sum, so the filters run and the search keeps what
/// helps. Both round trip. `Speed::Default` (16 CDEF candidates), quality 30.
#[test]
fn filters_lower_sse() {
    let (mut on, mut off) = (0u64, 0u64);
    let mut ratios = Vec::new();
    let mut check = |name: &str, (w, h): (u32, u32), bit_depth: u8, layout, planes: &[Vec<u16>]| {
        let img = image(w, h, bit_depth, layout, planes);
        let opts = EncodeOptions {
            quality: 30,
            ..EncodeOptions::default()
        };
        let off_hooks = DebugHooks {
            no_filters: true,
            ..DebugHooks::default()
        };
        let (r_on, s_on) = round_trip_with(&img, &opts, &DebugHooks::default());
        let (r_off, s_off) = round_trip_with(&img, &opts, &off_hooks);
        assert_eq!((s_off.loop_filter_level, s_off.cdef_bits), ([0; 4], 0));
        assert_eq!(s_on.rd_cost, s_off.rd_cost, "{name}: pass 1 differs");
        let sse = |recon: &[Vec<u16>]| -> u64 {
            recon
                .iter()
                .zip(planes)
                .flat_map(|(r, s)| r.iter().zip(s))
                .map(|(&a, &b)| (i64::from(a) - i64::from(b)).pow(2) as u64)
                .sum()
        };
        let (a, b) = (sse(&r_on), sse(&r_off));
        let what = format!("{name} {layout:?} {bit_depth}-bit");
        ratios.push(format!(
            "{what}: {:.3} lf {:?} cdef_bits {}",
            a as f64 / b as f64,
            s_on.loop_filter_level,
            s_on.cdef_bits
        ));
        assert!(
            a <= b,
            "{what}: SSE {a} with filters, {b} without; {ratios:?}"
        );
        on += a;
        off += b;
    };
    for (name, f) in MIXED {
        let planes = make_planes(256, 256, Layout::Yuv420, f);
        check(name, (256, 256), 8, Layout::Yuv420, &planes);
    }
    for (name, f) in STRUCTURED {
        let planes = make_planes(128, 128, Layout::Yuv420, f);
        check(name, (128, 128), 8, Layout::Yuv420, &planes);
    }
    for (layout, bit_depth) in [(Layout::Yuv444, 10u8), (Layout::Mono, 8)] {
        let planes = photo(160, 96, layout, bit_depth, 7);
        check("photo", (160, 96), bit_depth, layout, &planes);
    }
    assert_eq!(ratios.len(), 9);
    eprintln!("SSE with / without filters: {ratios:?}");
    // Measured 0.925 on the sum (x86_64 and arm64).
    assert!(
        on * 100 < off * 95,
        "sum: {on} with filters, {off} without; {ratios:?}"
    );
}

/// Multi-tile layouts (set by `DebugHooks::tile_layout_log2`): columns, rows and both round
/// trip in each layout, with the tile counts asked for, and give the same bytes with
/// `max_threads` 1 (one tile at a time) as with 4. Whether the tiles of the 4-thread encode ran
/// at once is not checked here (small tiles can finish one after the other);
/// `threads_same_bytes` checks bytes with two tiles live at once.
#[test]
fn round_trip_tile_layouts() {
    let mut n = 0;
    for (w, h, cols_log2, rows_log2, want) in [
        (256u32, 192u32, 1u8, 0u8, (2, 1)),
        (256, 192, 0, 1, (1, 2)),
        (256, 192, 1, 1, (2, 2)),
        (320, 200, 2, 1, (3, 2)),
    ] {
        for layout in LAYOUTS {
            let planes = photo(w, h, layout, 8, u64::from(w * 7 + h));
            let img = image(w, h, 8, layout, &planes);
            let hooks = DebugHooks {
                tile_layout_log2: Some((cols_log2, rows_log2)),
                ..DebugHooks::default()
            };
            let opts = EncodeOptions {
                speed: Speed::Fast,
                ..EncodeOptions::default()
            };
            let (_, s) = round_trip_with(&img, &opts, &hooks);
            assert_eq!(s.tiles, want, "{w}x{h} {layout:?}");
            let cancel = AtomicBool::new(false);
            let one = Limits {
                max_threads: 1,
                ..Limits::default()
            };
            let four = Limits {
                max_threads: 4,
                ..Limits::default()
            };
            let a = encode_debug(&img, &opts, &one, &cancel, &hooks).unwrap();
            let b = encode_debug(&img, &opts, &four, &cancel, &hooks).unwrap();
            assert_eq!(a.0, b.0, "{w}x{h} {layout:?}");
            assert_eq!(a.2.max_live_threads, 1);
            n += 1;
        }
    }
    assert_eq!(n, 12);
    // A layout the spec does not allow is an input error.
    let planes = photo(64, 64, Layout::Yuv420, 8, 1);
    let hooks = DebugHooks {
        tile_layout_log2: Some((1, 0)),
        ..DebugHooks::default()
    };
    let r = encode_debug(
        &image(64, 64, 8, Layout::Yuv420, &planes),
        &EncodeOptions::default(),
        &Limits::default(),
        &AtomicBool::new(false),
        &hooks,
    );
    assert!(
        matches!(r, Err(Error::InvalidInput(_))),
        "{:?}",
        r.map(|_| ())
    );
}

/// Review Focus 5: `max_threads` 0, 1, 2 and the default give the same bytes on a 2048x1536
/// image (4 tile rows, so the tiles run in parallel), which round trips. `Speed::Fast`, and one
/// encode per thread count (the default one also decoded), to keep the test time down. Two
/// threads were live at once with `max_threads` 2.
#[test]
fn threads_same_bytes() {
    let (w, h) = (2048, 1536);
    let planes = photo(w, h, Layout::Yuv420, 8, 11);
    let img = image(w, h, 8, Layout::Yuv420, &planes);
    let opts = EncodeOptions {
        speed: Speed::Fast,
        ..EncodeOptions::default()
    };
    let limits = Limits::default();
    let cancel = AtomicBool::new(false);
    let (want, recon, s) =
        encode_debug(&img, &opts, &limits, &cancel, &DebugHooks::default()).unwrap();
    assert_eq!(s.tiles, (1, 4));
    let frames = av1::decode(
        &want.obus,
        Format::Section5,
        &Options::default(),
        &limits,
        &cancel,
    )
    .unwrap();
    let got: Vec<Vec<u16>> = frames[0]
        .planes
        .iter()
        .map(|p| match &p.data {
            PlaneData::U8(v) => v.iter().map(|&x| u16::from(x)).collect(),
            PlaneData::U16(v) => v.clone(),
        })
        .collect();
    assert!(got == recon, "decode differs from the reconstruction");
    for threads in [0, 1, 2] {
        let limits = Limits {
            max_threads: threads,
            ..Limits::default()
        };
        let (got, _, s) = encode_debug(
            &img,
            &opts,
            &limits,
            &AtomicBool::new(false),
            &DebugHooks::default(),
        )
        .unwrap();
        assert!(got == want, "max_threads {threads}: different bytes");
        let live = if threads == 2 { 2 } else { 1 };
        assert_eq!(s.max_live_threads, live, "max_threads {threads}");
    }
}

/// The video tile layout (docs/inter-encoder.md step T2) is the one a frame with `video`
/// takes: 1088x1024 (17x16 superblocks, above 256) is 1x4 with `video` and 1x2, the still
/// picture rule, without. Fixed modes and partition and no filter search, to keep it fast.
#[test]
fn video_tile_layout_wired() {
    let planes = make_planes(1088, 1024, Layout::Yuv420, |p, x, y| {
        ((x * 3 + y * 5 + p * 40) % 256) as u16
    });
    let img = image(1088, 1024, 8, Layout::Yuv420, &planes);
    let hooks = DebugHooks {
        fixed_modes: true,
        fixed_partition: true,
        no_filters: true,
        ..DebugHooks::default()
    };
    let cancel = AtomicBool::new(false);
    let timing = VideoTiming {
        timescale: 30,
        min_gap: None,
        max_frames_per_second: 1,
    };
    for (video, want) in [(None, (1, 2)), (Some(timing), (1, 4))] {
        let opts = EncodeOptions {
            still_picture: false,
            video,
            ..EncodeOptions::default()
        };
        let (_, _, s) = encode_debug(&img, &opts, &Limits::default(), &cancel, &hooks).unwrap();
        assert_eq!(s.tiles, want, "video {video:?}");
    }
}

/// Review Focus 4: a cancel flag set before the call, and one set by the encoder after the
/// first superblock row of a 1024x1024 image (one tile of 16 superblock rows), give
/// `Cancelled` (`cancel_hook` covers the flag set after the last row, which the check before
/// the filter search catches). No superblock row starts after the flag is set: the check before
/// each row stops the tile, not only the check before the filter search. `Speed::Fast`, to
/// keep the test time down.
#[test]
fn cancel_returns_cancelled() {
    let planes = photo(1024, 1024, Layout::Yuv420, 8, 5);
    let img = image(1024, 1024, 8, Layout::Yuv420, &planes);
    let opts = EncodeOptions {
        speed: Speed::Fast,
        ..EncodeOptions::default()
    };
    let limits = Limits::default();
    let set = AtomicBool::new(true);
    assert_eq!(encode(&img, &opts, &limits, &set), Err(Error::Cancelled));
    let rows = AtomicU32::new(0);
    let hooks = DebugHooks {
        cancel_after_sb_rows: Some(1),
        rows_after_cancel: Some(&rows),
        ..DebugHooks::default()
    };
    let cancel = AtomicBool::new(false);
    let r = encode_debug(&img, &opts, &limits, &cancel, &hooks);
    assert!(matches!(r, Err(Error::Cancelled)), "{:?}", r.map(|_| ()));
    assert!(cancel.load(Ordering::Relaxed));
    assert_eq!(rows.load(Ordering::Relaxed), 0);
}

/// The ledger holds for every `max_alloc` and `max_threads`: each encode of a 2048x1536 image
/// either succeeds with `ledger_peak <= max_alloc` or fails with `AllocLimit`; 8 MiB fails
/// (one frame of samples is 9 MiB), 128 MiB succeeds, and no more tile encodes run at once than
/// threads are allowed (the filter stages and pass 2 run on the same team, which
/// `parallel::with_team` holds to `max_threads`). `Speed::Fast`, to keep the test time down.
#[test]
fn encode_alloc_peak() {
    let (w, h) = (2048, 1536);
    let planes = photo(w, h, Layout::Yuv420, 8, 3);
    let img = image(w, h, 8, Layout::Yuv420, &planes);
    let opts = EncodeOptions {
        speed: Speed::Fast,
        ..EncodeOptions::default()
    };
    let mut results = Vec::new();
    for mib in [8usize, 32, 128] {
        for threads in [1, 2, 4] {
            let limits = Limits {
                max_alloc: mib << 20,
                max_threads: threads,
                ..Limits::default()
            };
            let r = encode_debug(
                &img,
                &opts,
                &limits,
                &AtomicBool::new(false),
                &DebugHooks::default(),
            );
            let what = format!("{mib} MiB, {threads} threads");
            match &r {
                Ok((_, _, s)) => {
                    assert!(s.ledger_peak <= mib << 20, "{what}: {}", s.ledger_peak);
                    assert!(s.ledger_peak > 9 << 20, "{what}: {}", s.ledger_peak);
                    assert!(
                        (1..=threads).contains(&s.max_live_threads),
                        "{what}: {}",
                        s.max_live_threads
                    );
                }
                Err(e) => assert_eq!(*e, Error::AllocLimit, "{what}"),
            }
            results.push((mib, threads, r.map(|(e, _, s)| (e.obus, s.ledger_peak))));
        }
    }
    assert_eq!(results.len(), 9);
    for (mib, threads, r) in &results {
        match mib {
            8 => assert!(r.is_err(), "8 MiB, {threads} threads"),
            128 => assert!(r.is_ok(), "128 MiB, {threads} threads"),
            _ => {}
        }
    }
    let ok: Vec<_> = results.iter().filter_map(|r| r.2.as_ref().ok()).collect();
    assert!(ok.windows(2).all(|p| p[0].0 == p[1].0), "bytes differ");
    eprintln!(
        "ledger peaks: {:?}",
        results
            .iter()
            .map(|r| (r.0, r.1, r.2.as_ref().map(|o| o.1)))
            .collect::<Vec<_>>()
    );
}

/// FNV-1a 64 of `b`.
fn fnv1a(b: &[u8]) -> u64 {
    b.iter().fold(0xcbf2_9ce4_8422_2325, |h, &x| {
        (h ^ u64::from(x)).wrapping_mul(0x100_0000_01b3)
    })
}

/// Six fixed encodes (each layout, 8 and 10 bit, 300x200) give the stored hashes of `obus` on
/// every CPU and SIMD tier: this test runs in the x86_64 `test` job and the native `arm64` job,
/// each with the best tier and with the scalar tier forced. Any change to the encoder's
/// decisions changes them; the PR that makes it updates the hashes (from the failure message).
#[test]
fn same_bytes_every_cpu() {
    const WANT: [u64; 6] = [
        0xa8cc_0bf7_f135_5143,
        0x0bb3_f3df_add6_8a3a,
        0xaf35_c9ee_6339_7c92,
        0xda1f_f06d_390b_c1a3,
        0x7ba4_d04d_bdc3_bb8e,
        0x47a3_405a_c7b3_d5d5,
    ];
    let mut got = Vec::new();
    for layout in LAYOUTS {
        for bit_depth in [8u8, 10] {
            let planes = photo(300, 200, layout, bit_depth, 0x5eed);
            let img = image(300, 200, bit_depth, layout, &planes);
            let enc = encode(
                &img,
                &EncodeOptions::default(),
                &Limits::default(),
                &AtomicBool::new(false),
            )
            .unwrap();
            got.push(fnv1a(&enc.obus));
        }
    }
    let hex: Vec<String> = got.iter().map(|h| format!("{h:#018x}")).collect();
    assert_eq!(got, WANT, "hashes: [{}]", hex.join(", "));
}

/// `prune_spec`: `default`, a mask alone, a mask with one or both bounds, the prefix `scalar:`,
/// the rule `MODEL` (32), the tool bits `CDFS` (512), `FILTERS` (2048) and `MFMV` (4096) of
/// docs/inter-encoder.md step 10, the rules `RECT16` (8192), `REFRANK` (16384) and
/// `INTRAPARENT` (32768), `SUBPEL5` (65536), `BESTSUB` (131072) and `TWOREFS` (262144; `DEFAULT`
/// is 523193, `ALL`), and what it refuses (bits 2, 4, 64, 1024 and 524288, which no rule
/// has, a `new_refs` outside 1 to 4, a spec of four fields, an overflow and an unknown prefix,
/// among them).
#[test]
fn prune_spec_parses() {
    let parse = |s: &str| prune_spec(s).map(|h| (h.prune, h.scalar_inter));
    assert_eq!(parse("default"), Some((None, false)));
    assert_eq!(parse("0"), Some((Some(Prune::OFF), false)));
    assert_eq!(parse("523193"), Some((Some(Prune::DEFAULT), false)));
    assert_eq!(parse("523193-8-3"), Some((Some(Prune::DEFAULT), false)));
    assert_eq!(parse("scalar:523193"), Some((Some(Prune::DEFAULT), true)));
    // 261049 is the default without `TWOREFS`.
    let no_tworefs = Prune {
        rules: Prune::DEFAULT.rules & !Prune::TWOREFS,
        ..Prune::DEFAULT
    };
    assert_eq!(parse("261049"), Some((Some(no_tworefs), false)));
    assert_eq!(parse("261049-8-3"), Some((Some(no_tworefs), false)));
    // 129977 is that without `BESTSUB`.
    let no_bestsub = Prune {
        rules: no_tworefs.rules & !Prune::BESTSUB,
        ..Prune::DEFAULT
    };
    assert_eq!(parse("129977"), Some((Some(no_bestsub), false)));
    assert_eq!(parse("129977-8-3"), Some((Some(no_bestsub), false)));
    // 64441 is that without `SUBPEL5`.
    let no_subpel5 = Prune {
        rules: no_bestsub.rules & !Prune::SUBPEL5,
        ..Prune::DEFAULT
    };
    assert_eq!(parse("64441"), Some((Some(no_subpel5), false)));
    assert_eq!(parse("64441-8-3"), Some((Some(no_subpel5), false)));
    // 31673 is that without `INTRAPARENT`.
    let no_iparent = Prune {
        rules: no_subpel5.rules & !Prune::INTRAPARENT,
        ..Prune::DEFAULT
    };
    assert_eq!(parse("31673"), Some((Some(no_iparent), false)));
    assert_eq!(parse("31673-8-3"), Some((Some(no_iparent), false)));
    // 15289 is that without `REFRANK`.
    let no_rank = Prune {
        rules: no_iparent.rules & !Prune::REFRANK,
        ..Prune::DEFAULT
    };
    assert_eq!(parse("15289"), Some((Some(no_rank), false)));
    assert_eq!(parse("15289-8-3"), Some((Some(no_rank), false)));
    // 7097 is that without `RECT16`.
    let no_rect = Prune {
        rules: no_rank.rules & !Prune::RECT16,
        ..Prune::DEFAULT
    };
    assert_eq!(parse("7097"), Some((Some(no_rect), false)));
    assert_eq!(parse("7097-8-3"), Some((Some(no_rect), false)));
    // 7065 is that without `MODEL`.
    let no_model = Prune {
        rules: no_rect.rules & !Prune::MODEL,
        ..Prune::DEFAULT
    };
    assert_eq!(parse("7065"), Some((Some(no_model), false)));
    assert_eq!(parse("scalar:default"), Some((None, true)));
    // 3001 is that without `MFMV`.
    let no_mfmv = Prune {
        rules: no_rect.rules & !Prune::MFMV,
        ..Prune::DEFAULT
    };
    assert_eq!(parse("3001"), Some((Some(no_mfmv), false)));
    assert_eq!(parse("3001-8-3"), Some((Some(no_mfmv), false)));
    assert_eq!(parse("scalar:3001"), Some((Some(no_mfmv), true)));
    // 2489 is that without `CDFS`.
    let no_cdfs = Prune {
        rules: no_mfmv.rules & !Prune::CDFS,
        ..Prune::DEFAULT
    };
    assert_eq!(parse("2489"), Some((Some(no_cdfs), false)));
    // 441 is that without `FILTERS` and `CDFS`.
    let no_filters = Prune {
        rules: no_mfmv.rules & !(Prune::FILTERS | Prune::CDFS),
        ..Prune::DEFAULT
    };
    assert_eq!(parse("441"), Some((Some(no_filters), false)));
    assert_eq!(parse("441-8-3"), Some((Some(no_filters), false)));
    assert_eq!(parse("scalar:441"), Some((Some(no_filters), true)));
    // `COMPREFS`, `FILTERS` and `CDFS` off, the default bounds otherwise.
    let comprefs_off = Prune {
        rules: no_mfmv.rules & !(Prune::COMPREFS | Prune::FILTERS | Prune::CDFS),
        ..Prune::DEFAULT
    };
    assert_eq!(parse("185"), Some((Some(comprefs_off), false)));
    // `NEWREFS` and `COMPREFS` off (`new_refs` is then read by no rule).
    let newrefs_off = Prune {
        rules: Prune::INTRA | Prune::CHROMA | Prune::REUSE,
        ..Prune::DEFAULT
    };
    assert_eq!(parse("25"), Some((Some(newrefs_off), false)));
    assert_eq!(parse("scalar:25"), Some((Some(newrefs_off), true)));
    let p = Prune {
        rules: Prune::INTRA,
        intra_margin: 4,
        ..Prune::DEFAULT
    };
    assert_eq!(parse("1-4"), Some((Some(p), false)));
    let p = Prune { new_refs: 1, ..p };
    assert_eq!(parse("1-4-1"), Some((Some(p), false)));
    let new_refs = Prune {
        rules: Prune::NEWREFS,
        ..Prune::DEFAULT
    };
    assert_eq!(parse("128"), Some((Some(new_refs), false)));
    let comp_refs = Prune {
        rules: Prune::COMPREFS,
        ..Prune::DEFAULT
    };
    assert_eq!(parse("256"), Some((Some(comp_refs), false)));
    // The tool bits of docs/inter-encoder.md step 10: switchable filters and (a1) the CDF
    // inheritance, each alone.
    let filters = Prune {
        rules: Prune::FILTERS,
        ..Prune::DEFAULT
    };
    assert_eq!(parse("2048"), Some((Some(filters), false)));
    let cdfs = Prune {
        rules: Prune::CDFS,
        ..Prune::DEFAULT
    };
    assert_eq!(parse("512"), Some((Some(cdfs), false)));
    let mfmv = Prune {
        rules: Prune::MFMV,
        ..Prune::DEFAULT
    };
    assert_eq!(parse("4096"), Some((Some(mfmv), false)));
    let iparent = Prune {
        rules: Prune::INTRAPARENT,
        ..Prune::DEFAULT
    };
    let default4 = Prune {
        new_refs: 4,
        ..Prune::DEFAULT
    };
    assert_eq!(parse("523193-8-4"), Some((Some(default4), false)));
    assert_eq!(parse("scalar:523193-8-4"), Some((Some(default4), true)));
    let no_mfmv4 = Prune {
        new_refs: 4,
        ..no_mfmv
    };
    assert_eq!(parse("3001-8-4"), Some((Some(no_mfmv4), false)));
    // `ALL` is the default.
    assert_eq!(Prune::ALL, Prune::DEFAULT.rules);
    for bad in [
        "", "2", "4", "31", "64", "89", "89-8-24", "57-8-8", "27-8-2", "1-4-48", "153-8-0",
        "153-8-5", "409-8-0", "409-8-5", "1024", "3993", "3993-8-4", "1-4-1-2", "1-4-", "1-", "x",
        "x:25", "1-65536", "-1", "4-0", "scalar:", "scalar:2", "scalar25", "Scalar:1",
    ] {
        assert_eq!(parse(bad), None, "{bad}");
    }
    assert_eq!(parse("128-8-65536"), None);
    // The mask is a `u32`: 524288 parses but no rule has it; 2^32 overflows.
    assert_eq!(parse("524288"), None);
    let tworefs = Prune {
        rules: Prune::TWOREFS,
        ..Prune::DEFAULT
    };
    assert_eq!(parse("262144"), Some((Some(tworefs), false)));
    let bestsub = Prune {
        rules: Prune::BESTSUB,
        ..Prune::DEFAULT
    };
    assert_eq!(parse("131072"), Some((Some(bestsub), false)));
    let subpel5 = Prune {
        rules: Prune::SUBPEL5,
        ..Prune::DEFAULT
    };
    assert_eq!(parse("65536"), Some((Some(subpel5), false)));
    assert_eq!(parse("32768"), Some((Some(iparent), false)));
    assert_eq!(parse("4294967296"), None);
}

/// With `video`, every frame of a stream gets the same sequence header OBU and `av1C`, at the
/// level of the rate: 640x360 at 30 fps (`timescale` 600, gaps of 20 ticks) is 2.1, at 60 fps
/// 3.0. One frame with no gap is the level of the size, so the sequence header and `av1C`
/// equal those without `video` (the frame header does not: a video frame saves its frame-end
/// CDFs, `Prune::CDFS`). Frames 2 ticks apart fit no level, and `video` with `still_picture` is
/// refused.
/// `Speed::Fast`, to keep the test time down.
#[test]
fn video_level_same_sequence_header() {
    let (w, h) = (640, 360);
    let limits = Limits::default();
    let cancel = AtomicBool::new(false);
    let timing = |min_gap, max_frames_per_second| VideoTiming {
        timescale: 600,
        min_gap,
        max_frames_per_second,
    };
    let opts = |video| EncodeOptions {
        speed: Speed::Fast,
        still_picture: false,
        video,
        ..EncodeOptions::default()
    };
    for (gap, fps, level) in [(20, 30, 1), (10, 60, 4)] {
        let o = opts(Some(timing(Some(gap), fps)));
        assert_eq!(
            choose_level(w, h, &timing(Some(gap), fps), None, &limits),
            Ok(level)
        );
        let frames: Vec<Encoded> = [3, 5, 7]
            .iter()
            .map(|&seed| {
                let planes = photo(w, h, Layout::Yuv420, 8, seed);
                let img = image(w, h, 8, Layout::Yuv420, &planes);
                encode(&img, &o, &limits, &cancel).unwrap()
            })
            .collect();
        for e in &frames {
            assert_eq!(e.av1c[1] & 0x1f, level, "{fps} fps");
            assert!(e.sample().starts_with(&e.sequence_header));
            assert_eq!(e.sequence_header, frames[0].sequence_header, "{fps} fps");
            assert_eq!(e.av1c, frames[0].av1c);
        }
        assert_ne!(frames[1].obus, frames[0].obus);
    }
    let planes = photo(w, h, Layout::Yuv420, 8, 3);
    let img = image(w, h, 8, Layout::Yuv420, &planes);
    let plain = encode(&img, &opts(None), &limits, &cancel).unwrap();
    let one = encode(&img, &opts(Some(timing(None, 1))), &limits, &cancel).unwrap();
    assert_eq!(one.sequence_header, plain.sequence_header);
    assert_eq!(one.av1c, plain.av1c);
    let r = encode(&img, &opts(Some(timing(Some(2), 2))), &limits, &cancel);
    assert_eq!(r, Err(Error::LevelLimit));
    let still = EncodeOptions {
        video: Some(timing(Some(20), 30)),
        ..EncodeOptions::default()
    };
    assert_eq!(
        encode(&img, &still, &limits, &cancel),
        Err(Error::InvalidInput("video needs still_picture false"))
    );
    let small = Limits {
        max_width: 639,
        ..Limits::default()
    };
    assert_eq!(
        choose_level(w, h, &timing(Some(20), 30), None, &small),
        Err(Error::WidthLimit)
    );
    assert!(matches!(
        choose_level(0, h, &timing(Some(20), 30), None, &limits),
        Err(Error::InvalidInput(_))
    ));
}

/// `choose_level_depth` takes the deepest depth whose level (one more decoded frame per hidden
/// frame) is at most the ceiling, and the level of depth 0 otherwise. 1920x1080 at 30 fps
/// (`timescale` 600, gaps of 20 ticks) is 4.0 at depth 0 and 4.1 at depth 1; at 60 fps 4.1 and
/// 5.0; 1280x720 at 60 fps is 4.0, 4.1 at depth 1 and 5.0 at depth 2. A depth 0 level above the
/// ceiling is `LevelLimit`.
#[test]
fn level_depth_from_ceiling() {
    let limits = Limits::default();
    let timing = |gap, fps| VideoTiming {
        timescale: 600,
        min_gap: Some(gap),
        max_frames_per_second: fps,
    };
    let depth = |w, h, t: &VideoTiming, ceiling, max| {
        choose_level_depth(w, h, t, None, ceiling, max, &limits)
    };
    let (hd30, hd60) = (timing(20, 30), timing(10, 60));
    assert_eq!(depth(1920, 1080, &hd30, 9, 1), Ok((9, 1)));
    assert_eq!(depth(1920, 1080, &hd30, 9, 0), Ok((8, 0)));
    assert_eq!(depth(1920, 1080, &hd30, 8, 1), Ok((8, 0)));
    assert_eq!(depth(1920, 1080, &hd60, 9, 1), Ok((9, 0)));
    assert_eq!(depth(1920, 1080, &hd60, 12, 1), Ok((12, 1)));
    assert_eq!(depth(1920, 1080, &hd60, 8, 1), Err(Error::LevelLimit));
    assert_eq!(depth(1280, 720, &hd60, 9, 1), Ok((9, 1)));
    assert_eq!(depth(1280, 720, &hd60, 9, 2), Ok((9, 1)));
    assert_eq!(depth(1280, 720, &hd60, 12, 2), Ok((12, 2)));
    // Variable rate: 30 fps at most, but frames as close as 10 ticks apart.
    assert_eq!(depth(1920, 1080, &timing(10, 30), 9, 1), Ok((9, 0)));
    // Depth 0 is `choose_level`.
    for (w, h, t) in [(640, 360, &hd30), (1920, 1080, &hd30), (1920, 1080, &hd60)] {
        let level = choose_level(w, h, t, None, &limits).unwrap();
        assert_eq!(depth(w, h, t, 31, 0), Ok((level, 0)));
    }
    let small = Limits {
        max_width: 1279,
        ..Limits::default()
    };
    assert_eq!(
        choose_level_depth(1280, 720, &hd60, None, 9, 1, &small),
        Err(Error::WidthLimit)
    );
}

/// The video encoder's inter frames (feature `unstable-video`): all blocks `skip` with
/// `GLOBALMV` on `LAST_FRAME` (`DebugHooks::inter_skip`), and inter frames coded by the search
/// on moving content. `examples/encx.rs` writes the same kinds of streams (`v-` files) for the
/// oracle job.
#[cfg(feature = "unstable-video")]
mod video {
    use super::*;
    use av1::fuzzing::{
        encode_video_debug, encode_video_units_debug, video_encoder_debug,
        video_encoder_hierarchy_debug,
    };
    use av1::{Hierarchy, RateCap, Unit, VideoEncoder, VideoFormat, VideoFrame, VideoOptions};
    use std::sync::atomic::AtomicU64;

    /// The units of the frames `planes_at(t)`, `t` in `0..n`, of `w` x `h` at `speed` with
    /// `key_interval` and `hooks`, frame `t` under `limits[t % limits.len()]`, each with the
    /// reconstruction of its frame.
    fn encode_frames(
        (w, h, bit_depth, layout): (u32, u32, u8, Layout),
        (speed, key_interval): (Speed, u32),
        hooks: &DebugHooks<'_>,
        limits: &[Limits],
        n: u64,
        planes_at: impl Fn(u64) -> Vec<Vec<u16>>,
    ) -> Vec<(Unit, Vec<Vec<u16>>)> {
        let format = VideoFormat {
            width: w,
            height: h,
            bit_depth,
            layout,
            color: unspecified(),
        };
        let opts = VideoOptions {
            quality: 85,
            speed,
            timing: VideoTiming {
                timescale: 30,
                min_gap: Some(1),
                max_frames_per_second: 30,
            },
            key_interval,
            rate_cap: None,
        };
        let mut e = video_encoder_debug(&format, &opts, &limits[0], hooks).unwrap();
        let cancel = AtomicBool::new(false);
        (0..n)
            .map(|t| {
                let planes = planes_at(t);
                let frame = VideoFrame {
                    image: image(w, h, bit_depth, layout, &planes),
                    pts: t,
                    force_key: false,
                    metadata: &[],
                };
                let limits = &limits[t as usize % limits.len()];
                encode_video_debug(&mut e, &frame, limits, &cancel, hooks).unwrap()
            })
            .collect()
    }

    /// The units of `n` frames of `w` x `h` (`photo`, a seed per frame) with `inter_skip`,
    /// `key_interval` and the tile layout `tiles`, frame `t` under `limits[t % limits.len()]`,
    /// each with the reconstruction of its frame.
    fn stream(
        (w, h, bit_depth, layout): (u32, u32, u8, Layout),
        n: u64,
        key_interval: u32,
        tiles: Option<(u8, u8)>,
        limits: &[Limits],
    ) -> Vec<(Unit, Vec<Vec<u16>>)> {
        let hooks = DebugHooks {
            inter_skip: true,
            tile_layout_log2: tiles,
            ..DebugHooks::default()
        };
        encode_frames(
            (w, h, bit_depth, layout),
            (Speed::Default, key_interval),
            &hooks,
            limits,
            n,
            |t| photo(w, h, layout, bit_depth, t + 1),
        )
    }

    /// A moving content: `f(t, plane, x, y)` is sample `(x, y)` of frame `t` at 8 bit, with
    /// `(x, y)` in luma samples on every plane, so that all planes move together.
    /// `examples/encx.rs` has the same list.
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

    /// The moving contents of the inter tests.
    const MOVING: [(&str, Moving); 6] = [
        // Whole samples: 3 across and 2 down per frame.
        ("shift", |t, p, x, y| tex(p, x + 3 * t, y + 2 * t)),
        // An analytic pattern on the quarter-sample grid: 3/4 sample across and 1/2 down per
        // frame.
        ("frac", |t, p, x, y| {
            let (qx, qy) = (4 * x + 3 * t, 4 * y + 2 * t);
            (60 + tri(qx, 128) + tri(qy + qx / 3, 96) / 2 + p * 20) as u16
        }),
        // Noise that moves 2 samples across per frame, plus noise new in each frame.
        ("noise", |t, p, x, y| {
            (24 + hash(0, p, x + 2 * t, y) % 192 + hash(t + 1, p, x, y) % 16) as u16
        }),
        // A cut to another image at frame 2.
        ("cut", |t, p, x, y| {
            if t < 2 {
                tex(p, x + 2 * t, y + t)
            } else if (x / 8 + y / 8).is_multiple_of(2) {
                (50 + p * 30 + y / 4) as u16
            } else {
                (190 - p * 30) as u16
            }
        }),
        // A 24x16 block moving 5 across and 3 down per frame over a still background.
        ("block", |t, p, x, y| {
            let (bx, by) = (8 + 5 * t, 6 + 3 * t);
            if (bx..bx + 24).contains(&x) && (by..by + 16).contains(&y) {
                (200 - ((x - bx) * 5 + (y - by) * 3) % 40 - p * 20) as u16
            } else {
                (30 + x / 2 + y / 3 + p * 10) as u16
            }
        }),
        // A pan of 7 across and 5 down, then back, then the other way: the vectors point
        // past each frame edge.
        ("pan", |t, p, x, y| {
            let (ox, oy) = [(16, 16), (23, 21), (16, 16), (9, 11)][t % 4];
            tex(p, x + ox, y + oy)
        }),
    ];

    /// Frame `t` of `f` at `w` x `h`, scaled to `bit_depth`.
    fn moving_frame(
        f: Moving,
        t: u64,
        (w, h, bit_depth, layout): (u32, u32, u8, Layout),
    ) -> Vec<Vec<u16>> {
        let s = |p: usize| 1 + usize::from(p > 0 && layout == Layout::Yuv420);
        make_planes(w, h, layout, |p, x, y| {
            f(t as usize, p, x * s(p), y * s(p)) << (bit_depth - 8)
        })
    }

    /// The units of `n` frames of `f` with no hooks (inter frames coded by the search).
    fn moving(
        fmt: (u32, u32, u8, Layout),
        opts: (Speed, u32),
        f: Moving,
        n: u64,
    ) -> Vec<(Unit, Vec<Vec<u16>>)> {
        let limits = [Limits::default()];
        let hooks = DebugHooks::default();
        encode_frames(fmt, opts, &hooks, &limits, n, |t| moving_frame(f, t, fmt))
    }

    /// Checks that each unit is a key frame where `keys` says so (with the sequence header
    /// after the temporal delimiter) and an inter frame elsewhere (the frame OBU there), and that
    /// a decode of the units back to back gives each frame's reconstruction.
    fn check(s: &[(Unit, Vec<Vec<u16>>)], keys: &[bool], what: &str) {
        let got: Vec<bool> = s.iter().map(|(u, _)| u.key).collect();
        assert_eq!(got, keys, "{what}");
        let data: Vec<u8> = s.iter().flat_map(|(u, _)| u.obus.clone()).collect();
        let frames = av1::decode(
            &data,
            Format::Section5,
            &Options::default(),
            &Limits::default(),
            &AtomicBool::new(false),
        )
        .unwrap();
        assert_eq!(frames.len(), s.len(), "{what}");
        for (i, (f, (u, recon))) in frames.iter().zip(s).enumerate() {
            // OBU_SEQUENCE_HEADER or OBU_FRAME, with obu_has_size_field.
            let head = if u.key { 0x0a } else { 0x32 };
            assert_eq!(u.obus[2], head, "{what} frame {i}");
            assert_eq!(f.frame_type, u8::from(!u.key), "{what} frame {i}");
            let planes: Vec<Vec<u16>> = f
                .planes
                .iter()
                .map(|p| match &p.data {
                    PlaneData::U8(v) => v.iter().map(|&x| u16::from(x)).collect(),
                    PlaneData::U16(v) => v.clone(),
                })
                .collect();
            assert_eq!(&planes, recon, "{what} frame {i}");
        }
    }

    /// K P P at 64x64, 65x33 and 200x120, 4:2:0 and `Mono`, 8 and 10 bit.
    #[test]
    fn video_kpp_round_trip() {
        for (w, h) in [(64, 64), (65, 33), (200, 120)] {
            for layout in [Layout::Yuv420, Layout::Mono] {
                for bit_depth in [8, 10] {
                    let what = format!("{w}x{h} {layout:?} {bit_depth}-bit");
                    let s = stream((w, h, bit_depth, layout), 3, 0, None, &[Limits::default()]);
                    check(&s, &[true, false, false], &what);
                }
            }
        }
    }

    /// K P K P: `key_interval` 2.
    #[test]
    fn video_kpkp_round_trip() {
        let limits = [Limits::default()];
        let s = stream((96, 72, 8, Layout::Yuv420), 4, 2, None, &limits);
        check(&s, &[true, false, true, false], "K P K P");
    }

    /// Two tile columns: the same units and reconstructions at 1, 2, 3, 4 and 8 threads, and
    /// with 1, 4 and 2 threads for the three frames; all-skip frames (`inter_skip`) and frames
    /// coded by the search on the pan.
    #[test]
    fn video_threads_same_units() {
        let fmt = (256, 192, 8, Layout::Yuv420);
        for inter_skip in [true, false] {
            let at = |threads: [usize; 3]| {
                let limits = threads.map(|max_threads| Limits {
                    max_threads,
                    ..Limits::default()
                });
                if inter_skip {
                    return stream(fmt, 3, 0, Some((1, 0)), &limits);
                }
                let hooks = DebugHooks {
                    tile_layout_log2: Some((1, 0)),
                    ..DebugHooks::default()
                };
                let pan = MOVING[5].1;
                encode_frames(fmt, (Speed::Default, 0), &hooks, &limits, 3, |t| {
                    moving_frame(pan, t, fmt)
                })
            };
            let what = format!("two tile columns, inter_skip {inter_skip}");
            let one = at([1; 3]);
            check(&one, &[true, false, false], &what);
            for t in [2, 3, 4, 8] {
                assert_eq!(at([t; 3]), one, "{what}, {t} threads");
            }
            assert_eq!(at([1, 4, 2]), one, "{what}, 1, 4, 2 threads");
        }
    }

    /// The formats of the inter tests: 4:2:0 and `Mono`, 8 and 10 bit.
    const FORMATS: [(Layout, u8); 4] = [
        (Layout::Yuv420, 8),
        (Layout::Yuv420, 10),
        (Layout::Mono, 8),
        (Layout::Mono, 10),
    ];

    /// Inter frames coded by the search (no hooks), each shown frame equal to the
    /// reconstruction: K P P of each moving content at 64x48 in every format at `Default`, and at
    /// `Slow`, `Quick` and `Fast` each content in one format (each speed sees all four); K P K P
    /// of the moving block at every speed; 65x33 (odd; the edge splits stop at 8x8, so 4x4
    /// blocks and the sub-8x8 chroma rule only where the `Slow` search picks them) of the
    /// fractional shift and the pan at `Slow`; K P P of `frac_noise` at 64x48 at `Slow`.
    #[test]
    fn video_moving_round_trip() {
        let speeds = [Speed::Default, Speed::Slow, Speed::Quick, Speed::Fast];
        for (s, speed) in speeds.into_iter().enumerate() {
            for (i, (name, f)) in MOVING.into_iter().enumerate() {
                for (j, (layout, bit_depth)) in FORMATS.into_iter().enumerate() {
                    if speed != Speed::Default && j != (i + s) % 4 {
                        continue;
                    }
                    let what = format!("{name} 64x48 {layout:?} {bit_depth}-bit {speed:?}");
                    let units = moving((64, 48, bit_depth, layout), (speed, 0), f, 3);
                    check(&units, &[true, false, false], &what);
                }
            }
            let (layout, bit_depth) = FORMATS[s];
            let what = format!("K P K P block 64x48 {layout:?} {bit_depth}-bit {speed:?}");
            let units = moving((64, 48, bit_depth, layout), (speed, 2), MOVING[4].1, 4);
            check(&units, &[true, false, true, false], &what);
        }
        for (name, f) in [MOVING[1], MOVING[5]] {
            let what = format!("{name} 65x33 Yuv420 8-bit Slow");
            let units = moving((65, 33, 8, Layout::Yuv420), (Speed::Slow, 0), f, 3);
            check(&units, &[true, false, false], &what);
        }
        // Noise at `Slow`: split inter transforms and the whole inter sets, the chroma taking
        // the luma types (FLIPADST to 16x16, IDTX to 32x32).
        let fmt = (64, 48, 8, Layout::Yuv420);
        let units = moving(fmt, (Speed::Slow, 0), frac_noise, 3);
        check(
            &units,
            &[true, false, false],
            "frac_noise 64x48 Yuv420 8-bit Slow",
        );
    }

    /// On content shifted by whole samples, an inter frame costs less than 4/5 of the key frame.
    /// Not less: at 64x48 the strips that enter at the edges are 9% of the samples, the 4:2:0
    /// chroma moves 1.5 samples, whose interpolated prediction leaves a residual, and the period
    /// 17 texture has false minima for the seeded search (measured: key 540 bytes, inter 413; a
    /// +-16 full search gave 291). An inter frame without motion costs about as much as the key
    /// frame.
    #[test]
    fn video_inter_smaller_than_key() {
        let fmt = (64, 48, 8, Layout::Yuv420);
        let units = moving(fmt, (Speed::Default, 0), MOVING[0].1, 3);
        check(&units, &[true, false, false], "shift");
        let key = units[0].0.obus.len();
        for (u, _) in &units[1..] {
            assert!(
                u.obus.len() < key * 4 / 5,
                "{} bytes, key {key}",
                u.obus.len()
            );
        }
    }

    /// A still picture repeated, K P P at 128x128 at the speeds with the early exits of
    /// docs/inter-encoder.md 4.6 (`Default`, `Quick`, `Fast`) and at `Slow`: the inter frames
    /// round trip and cost less than 1/4 of the key frame. The RD search alone also chooses
    /// skip here, so this checks that the exits leave a valid stream, not that they fire.
    #[test]
    fn video_still_inter_round_trip() {
        let fmt = (128, 128, 8, Layout::Yuv420);
        let still: Moving = |_, p, x, y| tex(p, x, y);
        for speed in [Speed::Default, Speed::Quick, Speed::Fast, Speed::Slow] {
            let what = format!("still {speed:?}");
            let units = moving(fmt, (speed, 0), still, 3);
            check(&units, &[true, false, false], &what);
            let key = units[0].0.obus.len();
            for (u, _) in &units[1..] {
                let n = u.obus.len();
                assert!(n < key / 4, "{what}: {n} bytes, key {key}");
            }
        }
    }

    /// The squared error of the planes `recon` against `src`, and the number of samples.
    fn sse(recon: &[Vec<u16>], src: &[Vec<u16>]) -> (u64, u64) {
        let (mut e, mut n) = (0u64, 0u64);
        for (a, b) in recon.iter().zip(src) {
            assert_eq!(a.len(), b.len());
            for (&x, &y) in a.iter().zip(b) {
                let d = u64::from(x.abs_diff(y));
                e += d * d;
                n += 1;
            }
        }
        (e, n)
    }

    /// Inter frames do not hide error behind skip: K and 7 P at `Default`, 128x96 4:2:0 at 8 and
    /// 10 bit, of the shift, the moving block, the pan, a slide (a textured 64x48 window moving 6
    /// across and 2 down per frame over a still texture) and a fade (a flat luma 4 brighter per
    /// frame, flat chroma). Each inter frame is above 30 dB PSNR, and the fade's error is at most
    /// 1 squared step per sample (8-bit units): a skip of its DC step (MSE 10.7 over the planes)
    /// fails, where the RD decision codes the step for a few bits a block.
    #[test]
    fn video_inter_quality_holds() {
        let slide: Moving = |t, p, x, y| {
            let (bx, by) = (8 + 6 * t, 8 + 2 * t);
            if (bx..bx + 64).contains(&x) && (by..by + 48).contains(&y) {
                tex(p, 2 * (x - bx), 2 * (y - by))
            } else {
                tex(p, x, y)
            }
        };
        let fade: Moving = |t, p, _, _| {
            let step = if p == 0 { 4 * t } else { 0 };
            (100 + p * 30 + step) as u16
        };
        let contents = [
            MOVING[0],
            MOVING[4],
            MOVING[5],
            ("slide", slide),
            ("fade", fade),
        ];
        for bit_depth in [8, 10] {
            let fmt = (128, 96, bit_depth, Layout::Yuv420);
            let unit = 1u64 << (2 * (bit_depth - 8));
            for (name, f) in contents {
                let inter = moving(fmt, (Speed::Default, 0), f, 8);
                for (t, (u, recon)) in inter.iter().enumerate().skip(1) {
                    let src = moving_frame(f, t as u64, fmt);
                    let (e, n) = sse(recon, &src);
                    let what = format!("{name} {bit_depth}-bit frame {t}: SSE {e}, {n} samples");
                    assert!(!u.key, "{what}");
                    // MSE at most 255^2 / 1000 in 8-bit units.
                    assert!(e * 1000 <= 65_025 * n * unit, "{what}");
                    if name == "fade" {
                        assert!(e <= n * unit, "{what}");
                    }
                }
            }
        }
    }

    /// The units of `n` frames of `f` at `speed` with the pruning rules `prune`
    /// (`DebugHooks::prune`).
    fn pruned(
        fmt: (u32, u32, u8, Layout),
        speed: Speed,
        f: Moving,
        n: u64,
        prune: Option<Prune>,
    ) -> Vec<(Unit, Vec<Vec<u16>>)> {
        let limits = [Limits::default()];
        let hooks = DebugHooks {
            prune,
            ..DebugHooks::default()
        };
        encode_frames(fmt, (speed, 0), &hooks, &limits, n, |t| {
            moving_frame(f, t, fmt)
        })
    }

    /// docs/inter-encoder.md step 5b: `Prune::CHROMA` (RD-safe) and `Prune::REUSE` (exact)
    /// change no unit and no reconstruction, with every other rule on and alone: K P P at
    /// `Default`, 128x96 4:2:0, of the shift and the noise at 8 bit and the cut and the pan at
    /// 10 bit. `new_refs` 1, so that with every rule on `NEWREFS` drops `NEWMV` candidates in
    /// the second P frame (LAST and LAST2).
    #[test]
    fn video_prune_exact_rules() {
        let all = Prune {
            new_refs: 1,
            ..Prune::DEFAULT
        };
        for (i, (name, f)) in [MOVING[0], MOVING[2], MOVING[3], MOVING[5]]
            .into_iter()
            .enumerate()
        {
            let bit_depth = if i < 2 { 8 } else { 10 };
            let fmt = (128, 96, bit_depth, Layout::Yuv420);
            let at = |rules| pruned(fmt, Speed::Default, f, 3, Some(Prune { rules, ..all }));
            let (on, off) = (at(Prune::ALL), at(0));
            check(&on, &[true, false, false], name);
            for bit in [Prune::CHROMA, Prune::REUSE] {
                let what = format!("{name} {bit_depth}-bit rule {bit}");
                assert_eq!(at(Prune::ALL & !bit), on, "{what}, the others on");
                assert_eq!(at(bit), off, "{what} alone");
            }
        }
    }

    /// At `Slow` no rule of step 5b applies, whatever the hooks set: the same units with
    /// `None`, every rule and none (K P P of the pan at 64x48). The tool bits `FILTERS` and
    /// `CDFS` of step 10 are not rules and apply at `Slow` too (`None` has them), so they are
    /// on in each; without `CDFS` the units are others, which decode to the reconstructions.
    /// `MFMV` is a tool of the stream too, which `None` has on, so `no_rule` keeps it.
    #[test]
    fn video_prune_off_at_slow() {
        let fmt = (64, 48, 8, Layout::Yuv420);
        let at = |prune| pruned(fmt, Speed::Slow, MOVING[5].1, 3, prune);
        let none = at(None);
        let all = Prune {
            rules: Prune::ALL,
            ..Prune::DEFAULT
        };
        let no_rule = Prune {
            rules: Prune::CDFS | Prune::FILTERS | Prune::MFMV | Prune::MODEL,
            ..Prune::DEFAULT
        };
        assert_eq!(at(Some(all)), none, "every rule");
        assert_eq!(at(Some(no_rule)), none, "no rule");
        let no_cdfs = at(Some(Prune {
            rules: Prune::DEFAULT.rules & !Prune::CDFS,
            ..Prune::DEFAULT
        }));
        assert_ne!(no_cdfs, none, "no cdfs");
        check(&no_cdfs, &[true, false, false], "no cdfs at Slow");
        check(&none, &[true, false, false], "cdfs at Slow");
    }

    /// docs/inter-encoder.md step 10 (a1), `Prune::CDFS` with the default rules: every frame
    /// saves its frame-end CDFs and each inter frame codes with LAST's. K and 7 P of the
    /// fractional shift (8 bit) and the pan (10 bit) at 128x96 decode to the reconstructions,
    /// and so do K and 5 P of the pan in two tile columns at 256x192, with the same units at 1
    /// and 2 threads (the frame saves the CDFs of tile 0, whichever tile ends first).
    #[test]
    fn video_cdfs_round_trip() {
        let cdfs = Some(Prune {
            rules: Prune::DEFAULT.rules | Prune::CDFS,
            ..Prune::DEFAULT
        });
        for (bit_depth, (name, f)) in [(8, MOVING[1]), (10, MOVING[5])] {
            let fmt = (128, 96, bit_depth, Layout::Yuv420);
            let s = pruned(fmt, Speed::Default, f, 8, cdfs);
            let keys = [true, false, false, false, false, false, false, false];
            check(&s, &keys, &format!("{name} {bit_depth}-bit"));
        }
        let fmt = (256, 192, 8, Layout::Yuv420);
        let hooks = DebugHooks {
            prune: cdfs,
            tile_layout_log2: Some((1, 0)),
            ..DebugHooks::default()
        };
        let at = |max_threads| {
            let limits = [Limits {
                max_threads,
                ..Limits::default()
            }];
            encode_frames(fmt, (Speed::Default, 0), &hooks, &limits, 6, |t| {
                moving_frame(MOVING[5].1, t, fmt)
            })
        };
        let one = at(1);
        let keys = [true, false, false, false, false, false];
        check(&one, &keys, "two tile columns");
        assert_eq!(at(2), one, "two tile columns, 2 threads");
    }

    /// docs/inter-encoder.md step 10 (b), `Prune::MFMV` on the default rules (523193): the stream
    /// has `enable_ref_frame_mvs` and every inter frame codes `use_ref_frame_mvs` 1. K and 17 P
    /// (frame 17 is where LAST first projects) of the fractional shift (8 bit) and the pan (10
    /// bit) at 128x96 decode to the reconstructions, 17 frames code the tool, and the
    /// projection changes the stack of some blocks (`DebugHooks::mfmv_counts`, no rate cap); K
    /// and 17 P of the fractional shift in two tile columns at 256x192 give the same units at 1
    /// and 2 threads.
    #[test]
    fn video_mfmv_round_trip() {
        let mfmv = Some(Prune::DEFAULT);
        let keys: Vec<bool> = (0..18).map(|t| t == 0).collect();
        for (bit_depth, (name, f)) in [(8, MOVING[1]), (10, MOVING[5])] {
            let counts: [AtomicU64; 2] = Default::default();
            let hooks = DebugHooks {
                prune: mfmv,
                mfmv_counts: Some(&counts),
                ..DebugHooks::default()
            };
            let fmt = (128, 96, bit_depth, Layout::Yuv420);
            let limits = [Limits::default()];
            let s = encode_frames(fmt, (Speed::Default, 0), &hooks, &limits, 18, |t| {
                moving_frame(f, t, fmt)
            });
            let what = format!("{name} {bit_depth}-bit");
            check(&s, &keys, &what);
            let [frames, blocks] = counts.map(AtomicU64::into_inner);
            assert_eq!(frames, 17, "{what}");
            assert!(blocks > 0, "{what}");
        }
        let fmt = (256, 192, 8, Layout::Yuv420);
        let hooks = DebugHooks {
            prune: mfmv,
            tile_layout_log2: Some((1, 0)),
            ..DebugHooks::default()
        };
        let at = |max_threads| {
            let limits = [Limits {
                max_threads,
                ..Limits::default()
            }];
            encode_frames(fmt, (Speed::Default, 0), &hooks, &limits, 18, |t| {
                moving_frame(MOVING[1].1, t, fmt)
            })
        };
        let one = at(1);
        check(&one, &keys, "two tile columns");
        assert_eq!(at(2), one, "two tile columns, 2 threads");
    }

    /// docs/inter-encoder.md step 10 (a1): `Prune::CDFS` on the default rules without `MFMV`
    /// (3001) codes with LAST's CDFs but decides as those rules without it (2489). K and 7 P of
    /// the fractional shift (8 bit) and the pan (10 bit) at 128x96 give the same reconstruction
    /// in every frame and the same sub-pixel searches and candidates (`DebugHooks::subpel_counts`,
    /// `cand_counts`), other inter units, and decode to the reconstructions. The RD costs and
    /// block decisions, and tiles with pass 2, are compared in `src/enc/video.rs`
    /// (`cdfs_decides_as_without`).
    #[test]
    fn video_cdfs_decides_as_without() {
        let at = |rules: u32, fmt: (u32, u32, u8, Layout), f: Moving| {
            let subpel: [AtomicU64; 4] = Default::default();
            let cands: [AtomicU64; 4] = Default::default();
            let hooks = DebugHooks {
                prune: Some(Prune {
                    rules,
                    ..Prune::DEFAULT
                }),
                subpel_counts: Some(&subpel),
                cand_counts: Some(&cands),
                ..DebugHooks::default()
            };
            let limits = [Limits::default()];
            let units = encode_frames(fmt, (Speed::Default, 0), &hooks, &limits, 8, |t| {
                moving_frame(f, t, fmt)
            });
            let subpel = subpel.map(AtomicU64::into_inner);
            (units, (subpel, cands.map(AtomicU64::into_inner)))
        };
        let a1_rules = Prune::DEFAULT.rules & !Prune::MFMV;
        let off_rules = a1_rules & !Prune::CDFS;
        for (bit_depth, (name, f)) in [(8, MOVING[1]), (10, MOVING[5])] {
            let fmt = (128, 96, bit_depth, Layout::Yuv420);
            let what = format!("{name} {bit_depth}-bit");
            let (off, off_counts) = at(off_rules, fmt, f);
            let (a1, counts) = at(a1_rules, fmt, f);
            assert_eq!(counts, off_counts, "{what}");
            for (t, (o, a)) in off.iter().zip(&a1).enumerate() {
                assert!(o.1 == a.1, "{what} frame {t}: reconstruction");
                assert!(t == 0 || o.0 != a.0, "{what} frame {t}: same unit");
            }
            let keys = [true, false, false, false, false, false, false, false];
            check(&a1, &keys, &what);
        }
    }

    /// Each measured rule alone at its most pruning bound round trips on every moving content
    /// (K P P at `Default`, 128x96 4:2:0 8-bit): `INTRA` of step 5b at `intra_margin` 0,
    /// `NEWREFS` of step 6b at `new_refs` 1 and `COMPREFS` of step 7 at `new_refs` 1 (no pair:
    /// single references and skip mode).
    #[test]
    fn video_prune_gated_rules() {
        let fmt = (128, 96, 8, Layout::Yuv420);
        let intra = Prune {
            rules: Prune::INTRA,
            intra_margin: 0,
            ..Prune::DEFAULT
        };
        let new_refs = Prune {
            rules: Prune::NEWREFS,
            new_refs: 1,
            ..Prune::DEFAULT
        };
        let comp_refs = Prune {
            rules: Prune::COMPREFS,
            new_refs: 1,
            ..Prune::DEFAULT
        };
        let rules = [
            ("INTRA", intra),
            ("NEWREFS", new_refs),
            ("COMPREFS", comp_refs),
        ];
        for (rule, p) in rules {
            for (name, f) in MOVING {
                let units = pruned(fmt, Speed::Default, f, 3, Some(p));
                check(
                    &units,
                    &[true, false, false],
                    &format!("{name} rule {rule}"),
                );
            }
        }
    }

    /// The pattern of `frac` (3/4 sample across and 1/2 down per frame) plus noise new in
    /// each frame.
    fn frac_noise(t: usize, p: usize, x: usize, y: usize) -> u16 {
        let frac = MOVING[1].1;
        frac(t, p, x, y) + (hash(t + 1, p, x, y) % 16) as u16
    }

    /// docs/inter-encoder.md step 5c, as `same_bytes_every_cpu`: six frames (K and 5 P) of
    /// `frac_noise` at 256x144 4:2:0, `Default` with every prune rule and tool off (`MFMV`
    /// too: the stream is built from the same hooks, without `enable_ref_frame_mvs`), at 8 and
    /// 10 bit, give the stored hashes of the stream on every CPU and SIMD tier (the Dockerfile
    /// runs the video tests at each tier). A change to the encoder's inter decisions changes
    /// them; the PR that makes it updates them (from the failure message).
    #[test]
    fn video_same_bytes_every_cpu() {
        const WANT: [u64; 2] = [0xc9cb_0a5e_8fd8_f66b, 0xa486_af5b_2054_0a9c];
        let mut got = Vec::new();
        for bit_depth in [8u8, 10] {
            let fmt = (256, 144, bit_depth, Layout::Yuv420);
            let units = pruned(fmt, Speed::Default, frac_noise, 6, Some(Prune::OFF));
            let data: Vec<u8> = units.iter().flat_map(|(u, _)| u.obus.clone()).collect();
            got.push(fnv1a(&data));
        }
        let hex: Vec<String> = got.iter().map(|h| format!("{h:#018x}")).collect();
        assert_eq!(got, WANT, "hashes: [{}]", hex.join(", "));
    }

    /// As `video_same_bytes_every_cpu` with the default rules, at `Default` and `Fast`: a
    /// change of the inter search that is meant to be exact keeps these hashes.
    #[test]
    fn video_same_bytes_default_rules() {
        const WANT: [u64; 4] = [
            0x72c6_c03b_4363_e940,
            0xe11e_c224_f5cb_b830,
            0x4bfe_3551_ddb5_4dc5,
            0xa442_502d_1a31_5e6c,
        ];
        let mut got = Vec::new();
        for speed in [Speed::Default, Speed::Fast] {
            for bit_depth in [8u8, 10] {
                let fmt = (256, 144, bit_depth, Layout::Yuv420);
                let units = moving(fmt, (speed, 0), frac_noise, 6);
                let data: Vec<u8> = units.iter().flat_map(|(u, _)| u.obus.clone()).collect();
                got.push(fnv1a(&data));
            }
        }
        let hex: Vec<String> = got.iter().map(|h| format!("{h:#018x}")).collect();
        assert_eq!(got, WANT, "hashes: [{}]", hex.join(", "));
    }

    /// Noise that comes back every 16 frames (the golden interval of docs/inter-encoder.md
    /// 4.1), a moving texture between.
    fn returning(t: usize, p: usize, x: usize, y: usize) -> u16 {
        if t.is_multiple_of(16) {
            (24 + hash(0, p, x, y) % 192) as u16
        } else {
            tex(p, x + 2 * t, y + t)
        }
    }

    /// docs/inter-encoder.md step 6: 40 frames from a key frame (two golden refreshes, the
    /// ring of LAST, LAST2 and LAST3 wrapped many times) round trip, at 64x48 4:2:0 8 and 10
    /// bit; the noise that comes back at frames 16 and 32 is coded from GOLDEN (the key frame,
    /// then frame 16), for less than a quarter of the key frame's bytes.
    #[test]
    fn video_golden_40_frames() {
        for bit_depth in [8, 10] {
            let fmt = (64, 48, bit_depth, Layout::Yuv420);
            let units = moving(fmt, (Speed::Default, 0), returning, 40);
            let keys: Vec<bool> = (0..40).map(|t| t == 0).collect();
            let what = format!("returning {bit_depth}-bit");
            check(&units, &keys, &what);
            let key = units[0].0.obus.len();
            for t in [16, 32] {
                let n = units[t].0.obus.len();
                assert!(n < key / 4, "{what} frame {t}: {n} bytes, key {key}");
            }
        }
    }

    /// `DebugHooks::trial_counts`, `part_ns` and `part_counts` change no byte, count the blocks
    /// of `cand_counts`, run no more coded and settled trials than trials, bin each block at
    /// most once, time the partition search and the motion search on `LAST_FRAME`, and count
    /// the squares searched (every 64x64 of the 4 frames once) and won (one winner per square,
    /// each partition won at most as often as tried). K and 3 P of the fractional shift at
    /// 128x96.
    #[test]
    fn video_trial_counts_sane() {
        let fmt = (128, 96, 8, Layout::Yuv420);
        let limits = [Limits::default()];
        let run = |hooks: &DebugHooks<'_>| {
            encode_frames(fmt, (Speed::Default, 0), hooks, &limits, 4, |t| {
                moving_frame(frac_noise, t, fmt)
            })
        };
        let off = run(&DebugHooks::default());
        let cands: [AtomicU64; 4] = Default::default();
        let trials: [AtomicU64; 11] = Default::default();
        let ns: [AtomicU64; 65] = std::array::from_fn(|_| AtomicU64::new(0));
        let parts: [AtomicU64; 110] = std::array::from_fn(|_| AtomicU64::new(0));
        let on = run(&DebugHooks {
            cand_counts: Some(&cands),
            trial_counts: Some(&trials),
            part_ns: Some(&ns),
            part_counts: Some(&parts),
            ..DebugHooks::default()
        });
        assert_eq!(on, off, "same units");
        let p = parts.map(AtomicU64::into_inner);
        // 128x96: 2x2 superblocks (the lower row half outside) in each of 4 frames.
        assert_eq!(p[0], 16, "64x64 searched {p:?}");
        // One winner per square searched, and no partition wins more often than it is tried.
        for (d, &n) in p.iter().take(5).enumerate() {
            let won = &p[60 + 10 * d..70 + 10 * d];
            let tried = &p[10 + 10 * d..20 + 10 * d];
            assert_eq!(won.iter().sum::<u64>(), n, "winners {d} {p:?}");
            assert!(
                won.iter().zip(tried).all(|(w, t)| w <= t),
                "tried {d} {p:?}"
            );
        }
        assert!(p[5..10].iter().sum::<u64>() > 0, "blocks coded {p:?}");
        let cands = cands.map(AtomicU64::into_inner);
        let t = trials.map(AtomicU64::into_inner);
        assert!(t[0] > 0, "trials {t:?}");
        assert!(t[1] + t[2] <= t[0], "coded + settled {t:?}");
        assert_eq!(t[4], cands[3], "blocks {t:?}");
        let binned: u64 = t[5..].iter().sum();
        assert!(binned <= t[4], "histogram {t:?}");
        assert!(ns[0].load(Ordering::Relaxed) > 0, "partition time");
        assert!(ns[60].load(Ordering::Relaxed) > 0, "LAST_FRAME search");
    }

    /// `Prune::RECT16`, K P P P of `frac_noise` at 128x96 4:2:0 8-bit `Default`: with the bit
    /// off, `DebugHooks::rect_counts` changes no unit, the test runs, and no more rectangles
    /// win than are skipped; with it on the units decode and no skipped rectangle wins.
    #[test]
    fn video_rect16() {
        let fmt = (128, 96, 8, Layout::Yuv420);
        let limits = [Limits::default()];
        let run = |rules, counted: bool| {
            let rect: [AtomicU64; 5] = Default::default();
            let hooks = DebugHooks {
                prune: Some(Prune {
                    rules,
                    ..Prune::DEFAULT
                }),
                rect_counts: if counted { Some(&rect) } else { None },
                ..DebugHooks::default()
            };
            let units = encode_frames(fmt, (Speed::Default, 0), &hooks, &limits, 4, |t| {
                moving_frame(frac_noise, t, fmt)
            });
            (units, rect.map(AtomicU64::into_inner))
        };
        let off = Prune::DEFAULT.rules & !Prune::RECT16;
        let (plain, _) = run(off, false);
        let (counted, r) = run(off, true);
        assert_eq!(counted, plain, "same units");
        assert!(r[0] > 0, "tested {r:?}");
        assert!(r[1] <= r[0] && r[3] <= r[0], "skips {r:?}");
        assert!(r[2] <= r[1] && r[4] <= r[3], "lost {r:?}");
        let (on, r) = run(Prune::DEFAULT.rules, true);
        check(&on, &[true, false, false, false], "rect16");
        assert_eq!((r[2], r[4]), (0, 0), "a skipped rectangle won {r:?}");
    }

    /// `Prune::REFRANK`, K and 5 P of `frac_noise` at 128x96 4:2:0 8-bit `Default` (from the
    /// fifth frame on, four distinct references, more than `new_refs` 3): with the bit off,
    /// `DebugHooks::rank_counts` changes no unit, the test runs, and the reference it would
    /// take out ranks first no more often than it is kept; with it on the units decode and the
    /// reference taken out is never kept.
    #[test]
    fn video_refrank() {
        let fmt = (128, 96, 8, Layout::Yuv420);
        let limits = [Limits::default()];
        let run = |rules, counted: bool| {
            let rank: [AtomicU64; 4] = Default::default();
            let hooks = DebugHooks {
                prune: Some(Prune {
                    rules,
                    ..Prune::DEFAULT
                }),
                rank_counts: if counted { Some(&rank) } else { None },
                ..DebugHooks::default()
            };
            let units = encode_frames(fmt, (Speed::Default, 0), &hooks, &limits, 6, |t| {
                moving_frame(frac_noise, t, fmt)
            });
            (units, rank.map(AtomicU64::into_inner))
        };
        let off = Prune::DEFAULT.rules & !Prune::REFRANK;
        let (plain, _) = run(off, false);
        let (counted, r) = run(off, true);
        assert_eq!(counted, plain, "same units");
        assert!(r[0] > 0, "tested {r:?}");
        assert!(r[2] <= r[1] && r[1] <= r[0], "kept {r:?}");
        let (on, r) = run(Prune::DEFAULT.rules, true);
        check(&on, &[true, false, false, false, false, false], "refrank");
        assert!(r[0] > 0, "tested {r:?}");
        assert_eq!((r[1], r[2]), (0, 0), "a reference taken out was kept {r:?}");
    }

    /// `Prune::INTRAPARENT`, K and 5 P of `frac` at 128x96 4:2:0 8-bit `Default`: with the
    /// bit off, `DebugHooks::iparent_counts` changes no unit and some blocks are eligible; with
    /// it on the units decode, some blocks are eligible and the intra search won none of them.
    /// On `frac_noise` the new noise of each frame puts every block at or above the cost cap
    /// (`INTRAPARENT_MBPP`): none is eligible.
    #[test]
    fn video_intraparent() {
        let fmt = (128, 96, 8, Layout::Yuv420);
        let limits = [Limits::default()];
        let frac = MOVING[1].1;
        let run = |rules, counted: bool, f: Moving| {
            let ip: [AtomicU64; 3] = Default::default();
            let hooks = DebugHooks {
                prune: Some(Prune {
                    rules,
                    ..Prune::DEFAULT
                }),
                iparent_counts: if counted { Some(&ip) } else { None },
                ..DebugHooks::default()
            };
            let units = encode_frames(fmt, (Speed::Default, 0), &hooks, &limits, 6, |t| {
                moving_frame(f, t, fmt)
            });
            (units, ip.map(AtomicU64::into_inner))
        };
        let off = Prune::DEFAULT.rules & !Prune::INTRAPARENT;
        let (plain, _) = run(off, false, frac);
        let (counted, r) = run(off, true, frac);
        assert_eq!(counted, plain, "same units");
        assert!(r[0] > 0, "eligible {r:?}");
        let (_, r) = run(Prune::DEFAULT.rules, true, frac_noise);
        assert!(r[0] == 0 && r[2] > 0, "above the cap {r:?}");
        let (on, r) = run(Prune::DEFAULT.rules, true, frac);
        check(
            &on,
            &[true, false, false, false, false, false],
            "intraparent",
        );
        assert!(r[0] > 0, "eligible {r:?}");
        assert_eq!(r[1], 0, "intra won {r:?}");
    }

    /// `Prune::SUBPEL5`, K and 3 P of `frac_noise` at 128x96 4:2:0 8-bit, `Default` and `Fast`:
    /// with the bit on the units decode; at `Default` they differ from those without it (5 points
    /// per step find other vectors on the fractional shift). `video_prune_off_at_slow` has the
    /// bit in `Prune::ALL`: `Slow` ignores it.
    #[test]
    fn video_subpel5() {
        let fmt = (128, 96, 8, Layout::Yuv420);
        for speed in [Speed::Default, Speed::Fast] {
            let at = |rules| {
                let p = Prune {
                    rules,
                    ..Prune::DEFAULT
                };
                pruned(fmt, speed, frac_noise, 4, Some(p))
            };
            let on = at(Prune::DEFAULT.rules);
            check(&on, &[true, false, false, false], "subpel5");
            if speed == Speed::Default {
                let off = at(Prune::DEFAULT.rules & !Prune::SUBPEL5);
                assert_ne!(on, off, "subpel5 changed nothing");
            }
        }
    }

    /// `Prune::BESTSUB`, K and 3 P of `frac_noise` at 128x96 4:2:0 8-bit: at `Fast` the units
    /// decode and differ from those without it (the first reference takes the quarter step, the
    /// others keep their integer vector); at `Default` the bit changes nothing.
    #[test]
    fn video_bestsub() {
        let fmt = (128, 96, 8, Layout::Yuv420);
        for speed in [Speed::Default, Speed::Fast] {
            let at = |rules| {
                let p = Prune {
                    rules,
                    ..Prune::DEFAULT
                };
                pruned(fmt, speed, frac_noise, 4, Some(p))
            };
            let (on, off) = (
                at(Prune::DEFAULT.rules),
                at(Prune::DEFAULT.rules & !Prune::BESTSUB),
            );
            check(&on, &[true, false, false, false], "bestsub");
            if speed == Speed::Fast {
                assert_ne!(on, off, "bestsub changed nothing at Fast");
            } else {
                assert_eq!(on, off, "bestsub changed the units at Default");
            }
        }
    }

    /// `Prune::TWOREFS`, K and 5 P of `frac_noise` at 128x96 4:2:0 8-bit (from the fifth frame
    /// on, four distinct references): at `Fast` with the bit off, `DebugHooks::rank_counts`
    /// changes no unit; with it on the units decode, each block has at most 14 single reference
    /// candidates (6 on each of 2 references, `NEARESTMV` on 2 more), fewer per block than with it
    /// off, and no winner is a dropped candidate. At `Default` the bit changes nothing.
    #[test]
    fn video_tworefs() {
        let fmt = (128, 96, 8, Layout::Yuv420);
        let limits = [Limits::default()];
        let run = |speed, rules, counted: bool| {
            let rank: [AtomicU64; 4] = Default::default();
            let cands: [AtomicU64; 4] = Default::default();
            let hooks = DebugHooks {
                prune: Some(Prune {
                    rules,
                    ..Prune::DEFAULT
                }),
                rank_counts: if counted { Some(&rank) } else { None },
                cand_counts: if counted { Some(&cands) } else { None },
                ..DebugHooks::default()
            };
            let units = encode_frames(fmt, (speed, 0), &hooks, &limits, 6, |t| {
                moving_frame(frac_noise, t, fmt)
            });
            let rank = rank.map(AtomicU64::into_inner);
            (units, rank, cands.map(AtomicU64::into_inner))
        };
        let on = Prune::DEFAULT.rules;
        let off = on & !Prune::TWOREFS;
        let (plain, ..) = run(Speed::Fast, off, false);
        let (counted, _, c_off) = run(Speed::Fast, off, true);
        assert_eq!(counted, plain, "same units");
        let (units, r, c_on) = run(Speed::Fast, on, true);
        check(
            &units,
            &[true, false, false, false, false, false],
            "tworefs",
        );
        assert!(
            c_on[3] > 0 && c_on[0] <= 14 * c_on[3],
            "candidates {c_on:?}"
        );
        assert!(
            c_on[0] * c_off[3] < c_off[0] * c_on[3],
            "{c_on:?} {c_off:?}"
        );
        assert_eq!(r[3], 0, "a dropped candidate won {r:?}");
        assert_eq!(
            run(Speed::Default, on, false).0,
            run(Speed::Default, off, false).0,
            "tworefs changed the units at Default"
        );
    }

    /// `DebugHooks::tdepth_counts`, `tdepth_cut` and `iparent_counts`, K and 5 P of `frac`
    /// at 128x96 4:2:0 8-bit `Default`: with them set (and `part_ns`) the units are those
    /// without, squares are counted, no more squares are won than counted, the squares of a
    /// class where the rule fires include those `PARTITION_NONE` won, the blocks of the intra
    /// search are counted with the eligible ones among them, and the sub-pixel search is timed.
    /// The rules are the default without `INTRAPARENT`: with it on the eligible blocks skip the
    /// intra search, so none is timed and none is won.
    #[test]
    fn video_tdepth_counters() {
        let fmt = (128, 96, 8, Layout::Yuv420);
        let limits = [Limits::default()];
        let prune = Some(Prune {
            rules: Prune::DEFAULT.rules & !Prune::INTRAPARENT,
            ..Prune::DEFAULT
        });
        let run = |hooks: &DebugHooks<'_>| {
            encode_frames(fmt, (Speed::Default, 0), hooks, &limits, 6, |t| {
                moving_frame(MOVING[1].1, t, fmt)
            })
        };
        let off = run(&DebugHooks {
            prune,
            ..DebugHooks::default()
        });
        let td: [AtomicU64; 48] = std::array::from_fn(|_| AtomicU64::new(0));
        let tc: [AtomicU64; 14] = Default::default();
        let ip: [AtomicU64; 3] = Default::default();
        let ns: [AtomicU64; 65] = std::array::from_fn(|_| AtomicU64::new(0));
        let on = run(&DebugHooks {
            prune,
            tdepth_counts: Some(&td),
            tdepth_cut: Some(&tc),
            iparent_counts: Some(&ip),
            part_ns: Some(&ns),
            ..DebugHooks::default()
        });
        assert_eq!(on, off, "same units");
        let td = td.map(AtomicU64::into_inner);
        assert!(
            td.chunks(6).map(|s| s[0]).sum::<u64>() > 0,
            "squares {td:?}"
        );
        for s in td.chunks(6) {
            assert!(s[1] + s[2] <= s[0], "winners {td:?}");
        }
        let tc = tc.map(AtomicU64::into_inner);
        for s in tc.chunks(2) {
            assert!(s[1] <= s[0], "fired {tc:?}");
        }
        assert!(tc.chunks(2).any(|s| s[0] > 0), "fired {tc:?}");
        let ip = ip.map(AtomicU64::into_inner);
        assert!(ip[1] <= ip[0] && ip[0] <= ip[2], "intra {ip:?}");
        assert!(ip[0] > 0, "intra eligible {ip:?}");
        assert!(ns[63].load(Ordering::Relaxed) > 0, "eligible intra time");
        assert!(ns[64].load(Ordering::Relaxed) > 0, "sub-pixel search time");
    }

    /// docs/inter-encoder.md step 10 (d), `Prune::MODEL`: two frames (K and P) of `frac_noise`
    /// at 128x96 4:2:0 8-bit `Default`, the partition fixed, with every rule but `FILTERS` (its
    /// re-trial depends on the costs). The units decode (on this clip they can equal those
    /// without the bit: the winner is among the 2 keys of least score); about as many trials
    /// run, and fewer of them code a residual per block, at most 2 (the filter step's re-trial
    /// is off).
    #[test]
    fn video_model_rd() {
        let fmt = (128, 96, 8, Layout::Yuv420);
        let limits = [Limits::default()];
        let run = |rules| {
            let trials: [AtomicU64; 11] = Default::default();
            let hooks = DebugHooks {
                prune: Some(Prune {
                    rules,
                    ..Prune::DEFAULT
                }),
                trial_counts: Some(&trials),
                fixed_partition: true,
                ..DebugHooks::default()
            };
            let units = encode_frames(fmt, (Speed::Default, 0), &hooks, &limits, 2, |t| {
                moving_frame(frac_noise, t, fmt)
            });
            (units, trials.map(AtomicU64::into_inner))
        };
        let rules = Prune::DEFAULT.rules & !Prune::FILTERS;
        let (on, t_on) = run(rules);
        let (_, t_off) = run(rules & !Prune::MODEL);
        check(&on, &[true, false], "model");
        let (blocks_on, blocks_off) = (t_on[4], t_off[4]);
        assert!(t_off[1] > 0, "off {t_off:?}");
        assert!(
            t_on[1] * blocks_off < t_off[1] * blocks_on,
            "{t_on:?} {t_off:?}"
        );
        assert!(t_on[1] <= 2 * t_on[4], "{t_on:?}");
        assert!(
            t_on[0].abs_diff(t_off[0]) * 20 <= t_off[0],
            "{t_on:?} {t_off:?}"
        );
    }

    type Units = Vec<(Unit, Vec<Vec<u16>>)>;

    /// The units of `n` frames of `frac_noise` at 128x96 4:2:0 8-bit, `Default`, with the rules
    /// `prune`, the sub-pixel searches per reference (`DebugHooks::subpel_counts`) and the
    /// candidates of the inter search (`DebugHooks::cand_counts`: single reference, compound,
    /// skip mode, blocks). The partition is fixed (`DebugHooks::fixed_partition`), so every
    /// variant searches the same blocks in each frame. `Default` has no inter transform search
    /// (docs/inter-encoder.md step 9), so `DebugHooks::inter_tx_counts` must stay all 0.
    fn counted(prune: Prune, n: u64) -> (Units, [u64; 4], [u64; 4]) {
        let fmt = (128, 96, 8, Layout::Yuv420);
        let counts: [AtomicU64; 4] = Default::default();
        let cands: [AtomicU64; 4] = Default::default();
        let tx: [AtomicU64; 4] = Default::default();
        let hooks = DebugHooks {
            prune: Some(prune),
            subpel_counts: Some(&counts),
            cand_counts: Some(&cands),
            inter_tx_counts: Some(&tx),
            fixed_partition: true,
            ..DebugHooks::default()
        };
        let limits = [Limits::default()];
        let units = encode_frames(fmt, (Speed::Default, 0), &hooks, &limits, n, |t| {
            moving_frame(frac_noise, t, fmt)
        });
        let tx = tx.map(AtomicU64::into_inner);
        assert_eq!(tx, [0; 4], "inter transform counts at Default");
        (
            units,
            counts.map(AtomicU64::into_inner),
            cands.map(AtomicU64::into_inner),
        )
    }

    /// `Prune::DEFAULT` without `NEWREFS`, `COMPREFS` and `REFRANK`: all three read `new_refs`;
    /// and without `FILTERS` and `MFMV`, which the counts of steps 6 and 7 are taken without.
    fn refs_off() -> Prune {
        let refs = Prune::NEWREFS | Prune::COMPREFS | Prune::REFRANK;
        Prune {
            rules: Prune::DEFAULT.rules & !(refs | Prune::FILTERS | Prune::MFMV),
            ..Prune::DEFAULT
        }
    }

    /// docs/inter-encoder.md steps 6 and 6b, `DebugHooks::subpel_counts` and `Prune::NEWREFS`,
    /// at a fixed partition (the same blocks in every frame and variant), the rule off being
    /// [`refs_off`]:
    /// - K P: every slot holds the key frame, so only LAST is searched;
    /// - K P P: frame 2 searches LAST and LAST2 (the key frame), so LAST's count grows by
    ///   LAST2's over K P;
    /// - 8 frames: frame `t` searches the first `min( t, 4 )` references, so all four are
    ///   searched. With `NEWREFS` at `new_refs` `k` each block runs the sub-pixel search for
    ///   `min( k, t )` references, so the counts add up to those of the first `k` references
    ///   without the rule (at `k` 1, one search per block against four for most blocks); each
    ///   stream round trips, and at `k` 4 the units and counts are those of the rule off.
    ///
    /// At the partition search of `Default`, `new_refs` 4 also gives the units of the rule off.
    #[test]
    fn video_newrefs_rule() {
        let off = refs_off();
        let rule = |new_refs| Prune {
            rules: off.rules | Prune::NEWREFS,
            new_refs,
            ..Prune::DEFAULT
        };
        let (_, c1, _) = counted(off, 2);
        assert!(c1[0] > 0 && c1[1..] == [0; 3], "K P: {c1:?}");
        let (_, c2, _) = counted(off, 3);
        assert_eq!(c2, [c1[0] + c2[1], c2[1], 0, 0], "K P P");
        assert!(c2[1] > 0, "K P P: {c2:?}");
        let (units, c, _) = counted(off, 8);
        assert!(c.iter().all(|&k| k > 0), "8 frames: {c:?}");
        let keys: Vec<bool> = (0..8).map(|t| t == 0).collect();
        let sum = |s: &[u64]| s.iter().sum::<u64>();
        for k in 1..=4 {
            let (got, n, _) = counted(rule(k), 8);
            let what = format!("new_refs {k}: {n:?}, off {c:?}");
            check(&got, &keys, &what);
            assert_eq!(sum(&n), sum(&c[..usize::from(k)]), "{what}");
            if k == 4 {
                assert_eq!((&got, n), (&units, c), "{what}");
            }
        }
        let fmt = (128, 96, 8, Layout::Yuv420);
        let at = |p| pruned(fmt, Speed::Default, frac_noise, 8, Some(p));
        assert_eq!(at(rule(4)), at(off), "new_refs 4, partition search");
    }

    /// docs/inter-encoder.md step 7, `DebugHooks::cand_counts` and `Prune::COMPREFS`, at a
    /// fixed partition (the same `B` blocks in every frame and variant), K and 4 P frames, the
    /// rule off being [`refs_off`]:
    /// - frame 1 has no compound candidate and no skip mode (every slot holds the key frame, so
    ///   `reference_select` is 0); frames 2 and 3 try the pair (LAST, LAST2), GOLDEN being an
    ///   alias of LAST2 or LAST3, and frame 4 both pairs, each with `GLOBAL_GLOBALMV`,
    ///   `NEAREST_NEARESTMV` and `NEW_NEWMV`: `12 B` compound candidates. Frames 2 to 4 have
    ///   skip mode: `3 B`.
    /// - With `COMPREFS` at `new_refs` `k` a pair is tried only when both of its references
    ///   rank among the first `k`: no pair at 1, no more than without the rule at 2 and 3, and
    ///   at 4 the units and counts of the rule off. Skip mode is not bounded. Each stream round
    ///   trips.
    #[test]
    fn video_comprefs_rule() {
        let off = refs_off();
        let rule = |new_refs| Prune {
            rules: off.rules | Prune::COMPREFS,
            new_refs,
            ..Prune::DEFAULT
        };
        let keys: Vec<bool> = (0..5).map(|t| t == 0).collect();
        let (units, _, c) = counted(off, 5);
        check(&units, &keys, "COMPREFS off");
        let b = c[3] / 4;
        assert!(b > 0 && c[3] == 4 * b, "COMPREFS off: {c:?}");
        assert_eq!(c[1..3], [12 * b, 3 * b], "COMPREFS off: {c:?}");
        for k in 1..=4 {
            let (got, _, n) = counted(rule(k), 5);
            let what = format!("new_refs {k}: {n:?}, off {c:?}");
            check(&got, &keys, &what);
            assert_eq!(n[2..], c[2..], "{what}");
            match k {
                1 => assert_eq!(n[1], 0, "{what}"),
                4 => assert_eq!((&got, n), (&units, c), "{what}"),
                _ => assert!(n[1] <= c[1], "{what}"),
            }
        }
    }

    /// The units of 6 frames of `frac_noise` in `fmt` at `speed` with the rules `prune`, the
    /// tile layout `tiles` and `threads` threads, and the blocks coded with each interpolation
    /// filter (`DebugHooks::filter_counts`).
    fn filtered(
        fmt: (u32, u32, u8, Layout),
        speed: Speed,
        prune: Prune,
        tiles: Option<(u8, u8)>,
        threads: usize,
    ) -> (Units, [u64; 3]) {
        let counts: [AtomicU64; 3] = Default::default();
        let hooks = DebugHooks {
            prune: Some(prune),
            tile_layout_log2: tiles,
            filter_counts: Some(&counts),
            ..DebugHooks::default()
        };
        let limits = [Limits {
            max_threads: threads,
            ..Limits::default()
        }];
        let units = encode_frames(fmt, (speed, 0), &hooks, &limits, 6, |t| {
            moving_frame(frac_noise, t, fmt)
        });
        (units, counts.map(AtomicU64::into_inner))
    }

    /// docs/inter-encoder.md step 10, switchable filters (`Prune::FILTERS`), on 6 frames of
    /// `frac_noise`, each stream round tripping:
    /// - at 128x96 4:2:0 8-bit `Default`, the rules of `Prune::DEFAULT` without `MFMV` and the
    ///   bit (953) code no `interp_filter`; with the bit (3001, the default without `MFMV`) some
    ///   blocks code `EIGHTTAP_SMOOTH` (none of this content or of `MOVING` picks
    ///   `EIGHTTAP_SHARP` there; `examples/encx.rs` fails when no block of its `v-` streams
    ///   codes it);
    /// - at `Slow`, where no prune rule applies, the bit still codes `interp_filter` (64x48);
    /// - in two tile columns (256x192) with the bit, the same units and counts at 1 and 2
    ///   threads.
    #[test]
    fn video_switchable_filters() {
        let keys: Vec<bool> = (0..6).map(|t| t == 0).collect();
        let on = Prune {
            rules: Prune::DEFAULT.rules & !Prune::MFMV,
            ..Prune::DEFAULT
        };
        let off = Prune {
            rules: on.rules & !Prune::FILTERS,
            ..Prune::DEFAULT
        };
        let fmt = (128, 96, 8, Layout::Yuv420);
        let (units, n) = filtered(fmt, Speed::Default, off, None, 1);
        check(&units, &keys, "953");
        assert_eq!(n, [0; 3], "953");
        let (units, n) = filtered(fmt, Speed::Default, on, None, 1);
        check(&units, &keys, "3001");
        assert!(n[1] > 0, "3001: {n:?}");
        let fmt = (64, 48, 8, Layout::Yuv420);
        let (units, n) = filtered(fmt, Speed::Slow, on, None, 1);
        check(&units, &keys, "3001 Slow");
        assert!(n.iter().sum::<u64>() > 0, "3001 Slow: {n:?}");
        let fmt = (256, 192, 8, Layout::Yuv420);
        let tiles = Some((1, 0));
        let one = filtered(fmt, Speed::Default, on, tiles, 1);
        check(&one.0, &keys, "3001 two tile columns");
        assert!(
            one.1.iter().sum::<u64>() > 0,
            "3001 two tile columns: {:?}",
            one.1
        );
        let two = filtered(fmt, Speed::Default, on, tiles, 2);
        assert_eq!(two, one, "3001 two tile columns, 2 threads");
    }

    /// The contents of the compound tests: a still texture under grain new in each frame,
    /// which the average of two references predicts better than either, and the still texture,
    /// which skip mode codes.
    const STILL: [(&str, Moving); 2] = [
        ("grain", |t, p, x, y| {
            tex(p, x, y) * 3 / 4 + (hash(t + 1, p, x, y) % 32) as u16
        }),
        ("still", |_, p, x, y| tex(p, x, y)),
    ];

    /// docs/inter-encoder.md step 7: K and 5 P of each content of `STILL` (compound and skip
    /// mode from frame 2) round trip at 64x48 in every format at `Default`, and at 65x33 4:2:0
    /// 8-bit at `Slow` (no early exit; 4xN blocks, single reference only, beside compound ones).
    #[test]
    fn video_compound_round_trip() {
        let keys: Vec<bool> = (0..6).map(|t| t == 0).collect();
        for (name, f) in STILL {
            for (layout, bit_depth) in FORMATS {
                let what = format!("{name} 64x48 {layout:?} {bit_depth}-bit");
                let units = moving((64, 48, bit_depth, layout), (Speed::Default, 0), f, 6);
                check(&units, &keys, &what);
            }
            let what = format!("{name} 65x33 Yuv420 8-bit Slow");
            let units = moving((65, 33, 8, Layout::Yuv420), (Speed::Slow, 0), f, 6);
            check(&units, &keys, &what);
        }
    }

    /// The noise of `MOVING` at 64x48 4:2:0 8-bit, `Default`, timescale 30, at `quality` with
    /// `rate_cap`: frame `t` at `pts` for each `(t, pts)` of `frames`, the result of each call.
    /// A call that fails leaves the stream as it was, so the next frame follows the one before.
    fn capped(
        quality: u8,
        rate_cap: Option<RateCap>,
        frames: &[(u64, u64)],
    ) -> Vec<Result<Unit, Error>> {
        let fmt = (64, 48, 8, Layout::Yuv420);
        let format = VideoFormat {
            width: 64,
            height: 48,
            bit_depth: 8,
            layout: Layout::Yuv420,
            color: unspecified(),
        };
        let opts = VideoOptions {
            quality,
            speed: Speed::Default,
            timing: VideoTiming {
                timescale: 30,
                min_gap: Some(1),
                max_frames_per_second: 30,
            },
            key_interval: 0,
            rate_cap,
        };
        let mut e = VideoEncoder::new(&format, &opts, &Limits::default()).unwrap();
        let cancel = AtomicBool::new(false);
        let noise = MOVING[2].1;
        frames
            .iter()
            .map(|&(t, pts)| {
                let planes = moving_frame(noise, t, fmt);
                let frame = VideoFrame {
                    image: image(64, 48, 8, Layout::Yuv420, &planes),
                    pts,
                    force_key: false,
                    metadata: &[],
                };
                e.encode(&frame, &Limits::default(), &cancel)
                    .map(|mut units| {
                        assert_eq!(units.len(), 1);
                        let u = units.remove(0);
                        assert_eq!((u.pts, u.referenced, u.decoded), (pts, true, 1));
                        u
                    })
            })
            .collect()
    }

    /// The window check of docs/inter-encoder.md step 8 from the units alone: for each `Ok`
    /// unit of `got` (call `i` at `pts` `frames[i].1`), the units whose `pts` `p` has
    /// `p <= pts < p + window` hold at most `max_bytes` bytes; and the units decode, one frame
    /// each.
    fn check_cap(got: &[Result<Unit, Error>], frames: &[(u64, u64)], cap: RateCap) {
        let units: Vec<(u64, &Unit)> = frames
            .iter()
            .zip(got)
            .filter_map(|(f, r)| r.as_ref().ok().map(|u| (f.1, u)))
            .collect();
        for &(pts, _) in &units {
            let within = |p: u64| p <= pts && p.saturating_add(cap.window) > pts;
            let held = units.iter().filter(|(p, _)| within(*p));
            let bytes: u64 = held.map(|(_, u)| u.obus.len() as u64).sum();
            assert!(bytes <= cap.max_bytes, "pts {pts}: {bytes}, {cap:?}");
        }
        let data: Vec<u8> = units.iter().flat_map(|(_, u)| u.obus.clone()).collect();
        let decoded = av1::decode(
            &data,
            Format::Section5,
            &Options::default(),
            &Limits::default(),
            &AtomicBool::new(false),
        )
        .unwrap();
        assert_eq!(decoded.len(), units.len(), "{cap:?}");
    }

    /// docs/inter-encoder.md step 8 on the noise of `MOVING` at quality 100, K and 5 P at `pts`
    /// 0 to 5, each capped stream checked by `check_cap`:
    /// - a cap never reached gives the units of no cap;
    /// - a cap 1 byte below the first two units within 2 ticks codes frame 1 again at a lower
    ///   quality (a higher `base_q_idx`) and returns it;
    /// - a cap of the key frame's bytes within 2 ticks refuses frame 1 at every quality (the key
    ///   frame is in its window); frame 2, whose window leaves the key frame out, is coded, and
    ///   every call after the refusal gives the result of a stream that never had frame 1.
    #[test]
    fn video_rate_cap() {
        let frames: Vec<(u64, u64)> = (0..6).map(|t| (t, t)).collect();
        let free = capped(100, None, &frames);
        let never = RateCap {
            max_bytes: u64::MAX,
            window: 30,
        };
        assert_eq!(capped(100, Some(never), &frames), free);
        let free: Vec<Unit> = free.into_iter().map(Result::unwrap).collect();
        let len = |u: &Unit| u.obus.len() as u64;
        let tight = RateCap {
            max_bytes: len(&free[0]) + len(&free[1]) - 1,
            window: 2,
        };
        let got = capped(100, Some(tight), &frames);
        check_cap(&got, &frames, tight);
        assert_eq!(got[0].as_ref(), Ok(&free[0]));
        // Quality 85 (qindex about 45 against 1) fits well under the 1 byte cut.
        let u = got[1].as_ref().unwrap();
        assert!(u.base_q_idx > free[1].base_q_idx, "{u:?}");
        let key = RateCap {
            max_bytes: len(&free[0]),
            window: 2,
        };
        let a = capped(100, Some(key), &frames);
        check_cap(&a, &frames, key);
        assert_eq!(a[1], Err(Error::RateCap));
        assert!(a[2].is_ok(), "{:?}", a[2]);
        let skipped: Vec<(u64, u64)> = frames.iter().copied().filter(|f| f.0 != 1).collect();
        let b = capped(100, Some(key), &skipped);
        assert_eq!([&a[..1], &a[2..]].concat(), b);
    }

    /// The frame hierarchy through the public API (`VideoEncoder::new_hierarchy`, `encode`,
    /// `flush`) at 8 and 10 bit: 9 frames of the fractional shift give 9 units in presentation
    /// order, the key frame's then two per group (the first with the hidden frame, whose
    /// `base_q_idx` is its group's, the second showing it), the same units as
    /// `encode_video_units_debug` gives; the decode gives the 9 frames, each the
    /// reconstruction of its unit.
    #[test]
    fn video_hierarchy_round_trip() {
        let deep = Hierarchy {
            max_depth: 1,
            level_ceiling: 19,
        };
        let limits = Limits::default();
        let cancel = AtomicBool::new(false);
        let hooks = DebugHooks::default();
        for bit_depth in [8, 10] {
            let fmt = (96, 64, bit_depth, Layout::Yuv420);
            let format = VideoFormat {
                width: 96,
                height: 64,
                bit_depth,
                layout: Layout::Yuv420,
                color: unspecified(),
            };
            let opts = VideoOptions {
                quality: 85,
                speed: Speed::Default,
                timing: VideoTiming {
                    timescale: 30,
                    min_gap: Some(1),
                    max_frames_per_second: 30,
                },
                key_interval: 0,
                rate_cap: None,
            };
            let mut e = VideoEncoder::new_hierarchy(&format, &opts, &deep, &limits).unwrap();
            let d = video_encoder_hierarchy_debug(&format, &opts, &deep, &limits, &hooks);
            let mut d = d.unwrap();
            let (mut units, mut shown) = (Vec::new(), Vec::new());
            for t in 0..9 {
                let planes = moving_frame(MOVING[1].1, t, fmt);
                let frame = VideoFrame {
                    image: image(96, 64, bit_depth, Layout::Yuv420, &planes),
                    pts: t,
                    force_key: false,
                    metadata: &[],
                };
                units.extend(e.encode(&frame, &limits, &cancel).unwrap());
                let got = encode_video_units_debug(&mut d, Some(&frame), &limits, &cancel, &hooks);
                shown.extend(got.unwrap());
            }
            units.extend(e.flush(&limits, &cancel).unwrap());
            let got = encode_video_units_debug(&mut d, None, &limits, &cancel, &hooks);
            shown.extend(got.unwrap());
            let what = format!("{bit_depth}-bit");
            let pts: Vec<u64> = units.iter().map(|u| u.pts).collect();
            assert_eq!(pts, (0..9).collect::<Vec<u64>>(), "{what}");
            let decoded: Vec<u32> = units.iter().map(|u| u.decoded).collect();
            assert_eq!(decoded, [1, 2, 0, 2, 0, 2, 0, 2, 0], "{what}");
            for pair in units[1..].chunks(2) {
                assert_eq!(pair[1].base_q_idx, pair[0].base_q_idx, "{what}");
            }
            assert!(units.iter().eq(shown.iter().map(|(u, _)| u)), "{what}");
            let data: Vec<u8> = units.iter().flat_map(|u| u.obus.clone()).collect();
            let opt = Options::default();
            let frames = av1::decode(&data, Format::Section5, &opt, &limits, &cancel).unwrap();
            assert_eq!(frames.len(), 9, "{what}");
            for (i, (f, (_, recon))) in frames.iter().zip(&shown).enumerate() {
                let planes: Vec<Vec<u16>> = f
                    .planes
                    .iter()
                    .map(|p| match &p.data {
                        PlaneData::U8(v) => v.iter().map(|&x| u16::from(x)).collect(),
                        PlaneData::U16(v) => v.clone(),
                    })
                    .collect();
                assert_eq!(&planes, recon, "{what} frame {i}");
            }
        }
    }
}
