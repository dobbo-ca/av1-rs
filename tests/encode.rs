//! Encoder round trips: `av1::decode` of every encoded temporal unit equals the encoder's own
//! reconstruction, sample for sample; and the input and limit checks. Images are synthetic.
//! `examples/encx.rs` repeats these images for the oracle job; keep the two sets the same.

use av1::fuzzing::{DebugHooks, EncodeStats, encode_debug};
use av1::{
    ColorInfo, EncodeOptions, Error, Format, Image, Layout, Limits, Options, PlaneData, Speed,
    encode,
};
use std::sync::atomic::AtomicBool;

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
    if *hooks == DebugHooks::default() {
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
/// search is at most 1.01 times that of the fixed `DC_PRED` decisions on every image (the
/// fixed choice is one of the candidates; the 1% allows for the CDFs adapting along a
/// different path) and below 0.95 times on the sum. Both round trip exactly. With only the
/// 64x64 transform (which keeps the lowest 32x32 coefficients), sharp edges leave error no
/// mode removes, and that error dominates the sum (measured 0.915 against the fixed modes).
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
                u128::from(rd.rd_cost) * 100 <= u128::from(fixed.rd_cost) * 101,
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
        u128::from(sum_rd) * 20 < u128::from(sum_fixed) * 19,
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
    for speed in [Speed::Slow, Speed::Default, Speed::Fast] {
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
    let bytes: Vec<Vec<u8>> = [Speed::Slow, Speed::Default, Speed::Fast]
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
    assert_eq!(bytes.len(), 3);
    assert_ne!(bytes[0], bytes[1], "Slow and Default");
    assert_ne!(bytes[2], bytes[1], "Fast and Default");
}

/// Temporary: prints the RD cost ratios (CI only shows the output of a failing test).
#[test]
fn zz_measure_ratios() {
    let (w, h) = (128u32, 128u32);
    let mut out = Vec::new();
    let mut sums = [0u64; 4];
    for (name, f) in STRUCTURED {
        for (layout, bit_depth) in [(Layout::Yuv420, 8u8), (Layout::Yuv444, 10)] {
            let scale = 1u16 << (bit_depth - 8);
            let planes = make_planes(w, h, layout, |p, x, y| f(p, x, y) * scale);
            let img = image(w, h, bit_depth, layout, &planes);
            let opts = EncodeOptions::default();
            let run = |fixed_modes, fixed_partition| {
                let hooks = DebugHooks {
                    fixed_modes,
                    fixed_partition,
                    ..DebugHooks::default()
                };
                round_trip_with(&img, &opts, &hooks).1.rd_cost
            };
            let c = [
                run(false, false),
                run(false, true),
                run(true, false),
                run(true, true),
            ];
            for (s, v) in sums.iter_mut().zip(c) {
                *s += v;
            }
            let r = |i: usize| c[0] as f64 / c[i] as f64;
            out.push(format!(
                "{name} {layout:?} {bit_depth}: /fixed_part {:.3} /fixed_modes {:.3} /both {:.3}",
                r(1),
                r(2),
                r(3)
            ));
        }
    }
    let r = |i: usize| sums[0] as f64 / sums[i] as f64;
    panic!(
        "MEASURE sums: /fixed_part {:.3} /fixed_modes {:.3} /both {:.3}\n{}",
        r(1),
        r(2),
        r(3),
        out.join("\n")
    );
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
/// last row (the flag is still set when the tiles end), and 3 never.
#[test]
fn cancel_hook() {
    let planes = make_planes(64, 128, Layout::Yuv420, |_, _, _| 100);
    let img = image(64, 128, 8, Layout::Yuv420, &planes);
    let opts = EncodeOptions::default();
    let limits = Limits::default();
    for (n, cancelled) in [(0, true), (1, true), (2, true), (3, false)] {
        let cancel = AtomicBool::new(false);
        let hooks = DebugHooks {
            cancel_after_sb_rows: Some(n),
            ..DebugHooks::default()
        };
        let r = encode_debug(&img, &opts, &limits, &cancel, &hooks);
        assert_eq!(matches!(r, Err(Error::Cancelled)), cancelled, "n = {n}");
        assert_eq!(r.is_ok(), !cancelled, "n = {n}");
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
