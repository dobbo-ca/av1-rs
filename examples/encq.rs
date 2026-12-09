//! The harness of the quality job (CI only, never part of the library;
//! `tests/parity/enc-quality.sh`).
//!
//! ```text
//! encq encode <png> <quality|default> <420|444> <out.obu>
//! encq encode-mono <plane.yuv> <w> <h> <bit_depth> <quality|default> <out.obu>
//! encq mask <edges|gradient|text> <w> <h> <bit_depth> <out.yuv>
//! encq luma <png> <bit_depth> <out.yuv>
//! encq torgb <dav1d.yuv> <w> <h> <bit_depth> <420|444> <out.ppm>
//! encq refppm <png> <out.ppm>
//! encq psnr <a.yuv> <b.yuv> <w> <h> <bit_depth>
//! encq toyuv <png> <420|444> <out.y4m>
//! ```
//!
//! Raw planes (`.yuv`) are row-packed, 1 byte per sample at 8 bit and 2 bytes little-endian
//! above, as `dav1d -o x.yuv` writes them. A PNG is read with the `png` crate: 8-bit (and
//! lower) PNGs give the 8-bit set, 16-bit PNGs the 10-bit set; grey is used as R = G = B and
//! alpha is ignored. With `ENCQ_CROP=<n>` in the environment every PNG is cut to its central
//! `n` x `n` (or less where the image is smaller). The conversion is Y'CbCr BT.601, full range,
//! with chroma averaged over 2x2 for 4:2:0, and the encode signals that (CICP 1, 13, 6, full
//! range). `encode` and `encode-mono` use the default `EncodeOptions`, with the speed of
//! `ENCQ_SPEED` in the environment (`slow`, `default`, `quick` or `fast`; `default` when unset),
//! with the given quality and print `quality <n>`; `default` is
//! `EncodeOptions::default().quality`. `refppm` prints the width, height and maximum sample
//! value (255 or 65535) it wrote, `psnr` the PSNR in dB with peak `(1 << bit_depth) - 1` (100
//! for equal planes).

use av1::{ColorInfo, EncodeOptions, Image, Layout, Limits, Speed, encode};
use std::sync::atomic::AtomicBool;

/// The colour description written for every encode: BT.709 primaries, sRGB transfer, BT.601
/// matrix, full range.
const COLOR: ColorInfo = ColorInfo {
    color_primaries: 1,
    transfer_characteristics: 13,
    matrix_coefficients: 6,
    color_range: true,
    chroma_sample_position: 0,
};

/// An RGB image, 3 samples per pixel, each at most `max` (255 or 65535).
struct Rgb {
    w: usize,
    h: usize,
    max: u32,
    px: Vec<u16>,
}

impl Rgb {
    /// The bit depth of the encode: 8 for an 8-bit source, 10 for a 16-bit one.
    fn bit_depth(&self) -> u8 {
        if self.max == 255 { 8 } else { 10 }
    }
}

fn load_png(path: &str) -> Rgb {
    let data = std::fs::read(path).expect("read png");
    let (opts, limits, cancel) = (
        png::Options::default(),
        png::Limits::default(),
        AtomicBool::new(false),
    );
    let (mut info, mut px) =
        png::decode(&data, png::Format::Native, &opts, &limits, &cancel).expect("decode png");
    let deep = info.header.bit_depth == 16;
    if !deep && (info.header.bit_depth != 8 || info.header.color_type == png::ColorType::Indexed) {
        (info, px) =
            png::decode(&data, png::Format::Eight, &opts, &limits, &cancel).expect("decode png");
    }
    let (w, h) = (info.header.width as usize, info.header.height as usize);
    let bytes = if deep { 2 } else { 1 };
    let channels = px.len() / (w * h * bytes);
    let sample = |i: usize| {
        if deep {
            u16::from_be_bytes([px[2 * i], px[2 * i + 1]])
        } else {
            u16::from(px[i])
        }
    };
    let crop = std::env::var("ENCQ_CROP")
        .ok()
        .map(|c| c.parse::<usize>().expect("ENCQ_CROP"));
    let (cw, ch) = crop.map_or((w, h), |c| (c.min(w), c.min(h)));
    let (x0, y0) = ((w - cw) / 2, (h - ch) / 2);
    let mut out = Vec::with_capacity(cw * ch * 3);
    for y in y0..y0 + ch {
        for x in x0..x0 + cw {
            let p = (y * w + x) * channels;
            for c in 0..3 {
                out.push(sample(if channels < 3 { p } else { p + c }));
            }
        }
    }
    Rgb {
        w: cw,
        h: ch,
        max: if deep { 65535 } else { 255 },
        px: out,
    }
}

fn round(v: f64, max: u32) -> u16 {
    v.round().clamp(0.0, f64::from(max)) as u16
}

/// Y', Cb, Cr of `rgb` at `bit_depth`, full resolution, before rounding.
fn ycc(rgb: &Rgb, bit_depth: u8) -> [Vec<f64>; 3] {
    let scale = f64::from((1u32 << bit_depth) - 1) / f64::from(rgb.max);
    let half = f64::from(1u32 << (bit_depth - 1));
    let mut out: [Vec<f64>; 3] = Default::default();
    for p in rgb.px.as_chunks::<3>().0 {
        let [r, g, b] = p.map(|v| f64::from(v) * scale);
        let y = 0.299 * r + 0.587 * g + 0.114 * b;
        out[0].push(y);
        out[1].push((b - y) / 1.772 + half);
        out[2].push((r - y) / 1.402 + half);
    }
    out
}

fn parse_layout(s: &str) -> Layout {
    match s {
        "420" => Layout::Yuv420,
        "444" => Layout::Yuv444,
        _ => panic!("layout {s}: 420 or 444"),
    }
}

/// The width and height of plane `p`.
fn plane_dims(w: usize, h: usize, layout: Layout, p: usize) -> (usize, usize) {
    if p > 0 && layout == Layout::Yuv420 {
        (w.div_ceil(2), h.div_ceil(2))
    } else {
        (w, h)
    }
}

/// The planes of `rgb` in `layout` at `bit_depth` (4:2:0 chroma: the mean of each 2x2).
fn planes(rgb: &Rgb, bit_depth: u8, layout: Layout) -> Vec<Vec<u16>> {
    let max = (1u32 << bit_depth) - 1;
    let (w, h) = (rgb.w, rgb.h);
    let [y, cb, cr] = ycc(rgb, bit_depth);
    let mut out = vec![y.iter().map(|&v| round(v, max)).collect::<Vec<_>>()];
    for c in [cb, cr] {
        let (cw, ch) = plane_dims(w, h, layout, 1);
        out.push(if layout == Layout::Yuv444 {
            c.iter().map(|&v| round(v, max)).collect()
        } else {
            (0..cw * ch)
                .map(|i| {
                    let (cx, cy) = (i % cw, i / cw);
                    let (mut sum, mut n) = (0.0, 0.0);
                    for yy in 2 * cy..(2 * cy + 2).min(h) {
                        for xx in 2 * cx..(2 * cx + 2).min(w) {
                            sum += c[yy * w + xx];
                            n += 1.0;
                        }
                    }
                    round(sum / n, max)
                })
                .collect()
        });
    }
    out
}

fn raw_bytes<'a>(samples: impl Iterator<Item = &'a u16>, bit_depth: u8) -> Vec<u8> {
    samples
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

fn read_raw(path: &str, n: usize, bit_depth: u8) -> Vec<u16> {
    let data = std::fs::read(path).expect("read yuv");
    let v: Vec<u16> = if bit_depth == 8 {
        data.iter().map(|&b| u16::from(b)).collect()
    } else {
        data.as_chunks::<2>()
            .0
            .iter()
            .map(|&b| u16::from_le_bytes(b))
            .collect()
    };
    assert!(v.len() >= n, "{path}: {} samples, need {n}", v.len());
    v
}

fn write_ppm(path: &str, w: usize, h: usize, max: u32, px: &[u16]) {
    let mut out = format!("P6\n{w} {h}\n{max}\n").into_bytes();
    for &s in px {
        if max == 255 {
            out.push(s as u8);
        } else {
            out.extend_from_slice(&s.to_be_bytes());
        }
    }
    std::fs::write(path, out).expect("write ppm");
}

fn num(s: &str) -> usize {
    s.parse().expect("number")
}

fn depth(s: &str) -> u8 {
    s.parse().expect("bit depth")
}

fn quality(s: &str) -> u8 {
    if s == "default" {
        EncodeOptions::default().quality
    } else {
        s.parse().expect("quality")
    }
}

fn encode_planes(
    (w, h, bit_depth, layout): (usize, usize, u8, Layout),
    planes: &[Vec<u16>],
    quality: u8,
    out: &str,
) {
    let mut p: [&[u16]; 3] = [&[]; 3];
    let mut strides = [0; 3];
    for (i, v) in planes.iter().enumerate() {
        p[i] = v;
        strides[i] = plane_dims(w, h, layout, i).0;
    }
    let img = Image {
        width: w as u32,
        height: h as u32,
        bit_depth,
        layout,
        planes: p,
        strides,
        color: COLOR,
    };
    let speed = match std::env::var("ENCQ_SPEED").as_deref() {
        Err(_) | Ok("default") => Speed::Default,
        Ok("slow") => Speed::Slow,
        Ok("quick") => Speed::Quick,
        Ok("fast") => Speed::Fast,
        Ok(s) => panic!("ENCQ_SPEED {s}: slow, default, quick or fast"),
    };
    let opts = EncodeOptions {
        quality,
        speed,
        ..EncodeOptions::default()
    };
    let enc = encode(&img, &opts, &Limits::default(), &AtomicBool::new(false)).expect("encode");
    std::fs::write(out, &enc.obus).expect("write obu");
    println!("quality {quality}");
}

/// A synthetic alpha mask: `edges` (a disc, a rectangle and a diagonal, hard-edged), `gradient`
/// (a soft-edged disc over a ramp) or `text` (rows of blocky glyphs with 2-pixel strokes).
fn mask(kind: &str, w: usize, h: usize, max: u32) -> Vec<u16> {
    let full = max as u16;
    let (cx, cy, r) = (w as f64 / 2.0, h as f64 / 2.0, w.min(h) as f64 / 3.0);
    (0..w * h)
        .map(|i| {
            let (x, y) = (i % w, i / w);
            let d = ((x as f64 - cx).powi(2) + (y as f64 - cy).powi(2)).sqrt() / r;
            match kind {
                "edges" => {
                    let on = d < 1.0
                        || (x > w / 8 && x < w / 3 && y > h / 8 && y < h / 2)
                        || x * h > y * w + w * h / 2;
                    if on { full } else { 0 }
                }
                "gradient" => {
                    let ramp = (x + y) as f64 / (w + h) as f64;
                    let disc = ((1.2 - d) / 0.4).clamp(0.0, 1.0);
                    round(f64::from(max) * (0.3 * ramp + 0.7 * disc), max)
                }
                "text" => {
                    // 12x16 cells, 5x7 glyph bits of 2x2 pixels, a line gap every fifth row.
                    let (col, row) = (x / 12, y / 16);
                    let (gx, gy) = ((x % 12) / 2, (y % 16) / 2);
                    let mut s = ((col as u64 * 0x9e37_79b9) ^ (row as u64 * 0x85eb_ca6b))
                        .wrapping_mul(0xc2b2_ae35)
                        ^ (gy as u64 * 5 + gx as u64);
                    s ^= s >> 13;
                    s = s.wrapping_mul(0x2545_f491_4f6c_dd1d);
                    let on = gx < 5 && gy < 7 && row % 5 != 4 && (s >> 40) & 3 != 0;
                    if on { full } else { 0 }
                }
                _ => panic!("mask {kind}: edges, gradient or text"),
            }
        })
        .collect()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let a: Vec<&str> = args.iter().map(String::as_str).collect();
    match a.as_slice() {
        ["encode", png, q, layout, out] => {
            let rgb = load_png(png);
            let (layout, bd) = (parse_layout(layout), rgb.bit_depth());
            let p = planes(&rgb, bd, layout);
            encode_planes((rgb.w, rgb.h, bd, layout), &p, quality(q), out);
        }
        ["encode-mono", yuv, w, h, bd, q, out] => {
            let (w, h, bd) = (num(w), num(h), depth(bd));
            let y = read_raw(yuv, w * h, bd);
            encode_planes((w, h, bd, Layout::Mono), &[y], quality(q), out);
        }
        ["mask", kind, w, h, bd, out] => {
            let (w, h, bd) = (num(w), num(h), depth(bd));
            let m = mask(kind, w, h, (1 << bd) - 1);
            std::fs::write(out, raw_bytes(m.iter(), bd)).expect("write yuv");
        }
        ["luma", png, bd, out] => {
            let (rgb, bd) = (load_png(png), depth(bd));
            let max = (1u32 << bd) - 1;
            let y: Vec<u16> = ycc(&rgb, bd)[0].iter().map(|&v| round(v, max)).collect();
            std::fs::write(out, raw_bytes(y.iter(), bd)).expect("write yuv");
        }
        ["torgb", yuv, w, h, bd, layout, out] => {
            let (w, h, bd, layout) = (num(w), num(h), depth(bd), parse_layout(layout));
            let (cw, ch) = plane_dims(w, h, layout, 1);
            let all = read_raw(yuv, w * h + 2 * cw * ch, bd);
            let (y, c) = all.split_at(w * h);
            let (u, v) = c.split_at(cw * ch);
            let max = (1u32 << bd) - 1;
            let half = f64::from(1u32 << (bd - 1));
            let (out_max, scale) = if bd == 8 {
                (255, 1.0)
            } else {
                (65535, 65535.0 / f64::from(max))
            };
            let s = usize::from(layout == Layout::Yuv420);
            let mut px = Vec::with_capacity(w * h * 3);
            for yy in 0..h {
                for xx in 0..w {
                    let l = f64::from(y[yy * w + xx]);
                    let ci = (yy >> s) * cw + (xx >> s);
                    let (cb, cr) = (f64::from(u[ci]) - half, f64::from(v[ci]) - half);
                    let rgb = [
                        l + 1.402 * cr,
                        l - 0.344_136 * cb - 0.714_136 * cr,
                        l + 1.772 * cb,
                    ];
                    px.extend(rgb.map(|c| round(c.clamp(0.0, f64::from(max)) * scale, out_max)));
                }
            }
            write_ppm(out, w, h, out_max, &px);
        }
        ["refppm", png, out] => {
            let rgb = load_png(png);
            write_ppm(out, rgb.w, rgb.h, rgb.max, &rgb.px);
            println!("{} {} {}", rgb.w, rgb.h, rgb.max);
        }
        ["psnr", a, b, w, h, bd] => {
            let (n, bd) = (num(w) * num(h), depth(bd));
            let (a, b) = (read_raw(a, n, bd), read_raw(b, n, bd));
            let sse: f64 = a
                .iter()
                .zip(&b)
                .take(n)
                .map(|(&x, &y)| (f64::from(x) - f64::from(y)).powi(2))
                .sum();
            let peak = f64::from((1u32 << bd) - 1);
            let psnr = if sse == 0.0 {
                100.0
            } else {
                (10.0 * (peak * peak * n as f64 / sse).log10()).min(100.0)
            };
            println!("{psnr:.3}");
        }
        ["toyuv", png, layout, out] => {
            let rgb = load_png(png);
            let (l, bd) = (parse_layout(layout), rgb.bit_depth());
            let tag = match (l, bd) {
                (Layout::Yuv420, 8) => "420",
                (Layout::Yuv444, 8) => "444",
                (Layout::Yuv420, _) => "420p10",
                _ => "444p10",
            };
            let mut y4m = format!(
                "YUV4MPEG2 W{} H{} F25:1 Ip A1:1 C{tag} XCOLORRANGE=FULL\nFRAME\n",
                rgb.w, rgb.h
            )
            .into_bytes();
            y4m.extend(raw_bytes(planes(&rgb, bd, l).iter().flatten(), bd));
            std::fs::write(out, y4m).expect("write y4m");
        }
        _ => {
            eprintln!("usage: see the doc comment of examples/encq.rs");
            std::process::exit(2);
        }
    }
}
