//! Encoder round trips: `av1::decode` of every encoded temporal unit equals the encoder's own
//! reconstruction, sample for sample; and the input and limit checks. Images are synthetic.
//! `examples/encx.rs` repeats these images for the oracle job; keep the two sets the same.

use av1::fuzzing::{DebugHooks, encode_debug};
use av1::{
    ColorInfo, EncodeOptions, Error, Format, Image, Layout, Limits, Options, PlaneData, encode,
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
    let cancel = AtomicBool::new(false);
    let limits = Limits::default();
    let (enc, recon, _) =
        encode_debug(img, opts, &limits, &cancel, &DebugHooks::default()).unwrap();
    assert_eq!(&enc.obus[..2], &[0x12, 0x00], "temporal delimiter first");
    assert_eq!(enc.sample(), &enc.obus[2..]);
    assert_eq!(
        &enc.obus[2..2 + enc.sequence_header.len()],
        &enc.sequence_header[..]
    );
    // The same bytes come out of `encode`.
    assert_eq!(encode(img, opts, &limits, &cancel).unwrap(), enc);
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
    recon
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
