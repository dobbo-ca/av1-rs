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
//! encq vclip <motion> <w> <h> <frames> <png-a> <png-b> <quality|default> <key_interval> <prefix>
//! encq vy4m <motion> <w> <h> <frames> <png-a> <png-b> <out.y4m>
//! encq y4mclip <in.y4m> <out.y4m> <frames>
//! encq torgbn <dav1d.yuv> <w> <h> <bit_depth> <frames> <prefix>
//! ```
//!
//! The video clips (docs/inter-encoder.md 6.1): `<motion>` is `pan`, `zoom`, `noise`, `cut` or
//! `slide` (the quality job) or `pan-noise` (the video bench), over a window of `png-a` (`png-b`
//! is read for `cut` and `slide` only), built by integer arithmetic only, so every run gives the
//! same frames. `vclip` (feature `unstable-video`) codes the clip with `VideoEncoder` in 4:2:0 at
//! 30 frames per second with one thread, writes `<prefix>.obu` (the temporal units one after
//! another) and `<prefix>.<t>.ref.ppm` (the source of frame `t`), and prints `quality <n>`, then
//! `frame <t> <key 0|1> <bytes> <base_q_idx>` per unit (`t` is the unit's `pts`; at the library's
//! default hierarchy an `encode` call returns no unit or two, so the units of the last frames
//! come from a final `flush`, none after `ratecap`), then `hash <h>`, the FNV-1a of the RGB
//! samples of every frame. With `ENCQ_PRUNE=<spec>` in the environment `vclip` codes with those
//! pruning rules of the inter mode decision (`av1::fuzzing::prune_spec`, `DebugHooks::prune`;
//! docs/inter-encoder.md step 5b); unset or `default` is the speed's default, and any other spec
//! needs the feature `fuzzing` (else `vclip` panics). The spec is parsed before the stream is
//! built, since its `Prune::MFMV` bit (4096) sets `enable_ref_frame_mvs` for the whole stream.
//! With `ENCQ_RATECAP=<kbit/s>` set and not empty, `vclip` codes with a `RateCap` of that many
//! kbit over a 1 s window (`max_bytes` = 125 x kbit/s, as vidcopy sets it); a frame the encoder
//! codes again under the cap shows a `<base_q_idx>` above the stream's, and a frame over the cap
//! at every quality tried prints `ratecap <t>` and ends the stream there. The `iparent` and
//! `itime` counts below then include the attempts the cap dropped.
//! With the feature `fuzzing` and `ENCQ_COUNTS` set and not empty, `vclip` also measures the
//! clip (`DebugHooks::iparent_counts` and `part_ns`; the stream is the same) and prints after
//! `hash` the lines `iparent <eligible> <intra won> <searched>` (the blocks
//! `Prune::INTRAPARENT` skips or would skip, of them those where intra won, and all the blocks
//! of the intra search; with the rule on, `<intra won>` is 0) and
//! `itime <intra> <intra eligible> <sub-pixel> <encode>` (seconds, 3 decimals: the intra
//! search, of it the eligible blocks, the sub-pixel search, and every `encode` call); without
//! the feature or the variable nothing more is printed. With both, a call whose temporal filter
//! (`Prune::TF` in `ENCQ_PRUNE`) estimated the noise of a hidden frame also prints
//! `tfsigma <t> <sigma>` (`DebugHooks::tf_sigma`; `<t>` the hidden frame). `vy4m` writes the
//! same frames as 4:2:0 Y4M and prints the hash.
//! `vclip y4m:<path> <w> <h> <frames> <png-a> <png-b> ...` codes the first `<frames>` frames of
//! a 4:2:0 Y4M (`C420p10` or 8-bit) instead of a synthetic clip (`<png-a>` and `<png-b>` are
//! not read); the reference of a frame is its decoded-style RGB (`torgbn`).
//! `y4mclip` reads a 4:2:0 Y4M (`C420`, `C420jpeg`, `C420mpeg2`, `C420paldv` or no `C` tag:
//! 8-bit; `C420p10`: 10-bit), whatever its frame rate and FRAME parameters, and writes its first
//! `<frames>` frames as `C420p10` at 30 fps (8-bit samples shifted left by 2) with plain `FRAME`
//! lines. It fails on fewer frames, another chroma format or an odd or zero size, and prints
//! `y4mclip <frames> <source bits> <share of the luma samples of frame 1 with a low 2 bits
//! nonzero>` (0 for 8-bit; near 0 for a 10-bit source that is 8-bit in disguise).
//! `torgbn` is `torgb` (4:2:0) on each of the `<frames>` frames of a decode, to
//! `<prefix>.<t>.ppm`.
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
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::sync::atomic::AtomicBool;
#[cfg(all(feature = "unstable-video", feature = "fuzzing"))]
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(feature = "unstable-video")]
use av1::{RateCap, VideoEncoder, VideoFormat, VideoFrame, VideoOptions, VideoTiming};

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

/// The image of row-packed `planes`, with `COLOR`.
fn image((w, h, bit_depth, layout): (usize, usize, u8, Layout), planes: &[Vec<u16>]) -> Image<'_> {
    let mut p: [&[u16]; 3] = [&[]; 3];
    let mut strides = [0; 3];
    for (i, v) in planes.iter().enumerate() {
        p[i] = v;
        strides[i] = plane_dims(w, h, layout, i).0;
    }
    Image {
        width: w as u32,
        height: h as u32,
        bit_depth,
        layout,
        planes: p,
        strides,
        color: COLOR,
    }
}

/// The speed of `ENCQ_SPEED` in the environment (`default` when unset).
fn speed() -> Speed {
    match std::env::var("ENCQ_SPEED").as_deref() {
        Err(_) | Ok("default") => Speed::Default,
        Ok("slow") => Speed::Slow,
        Ok("quick") => Speed::Quick,
        Ok("fast") => Speed::Fast,
        Ok(s) => panic!("ENCQ_SPEED {s}: slow, default, quick or fast"),
    }
}

fn encode_planes(fmt: (usize, usize, u8, Layout), planes: &[Vec<u16>], quality: u8, out: &str) {
    let img = image(fmt, planes);
    let opts = EncodeOptions {
        quality,
        speed: speed(),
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

/// The RGB of one decoded frame `yuv` (planes Y, U, V) by the inverse BT.601, full range: the
/// maximum sample value (255 at 8 bit; 65535 above, scaled) and the samples.
fn to_rgb(yuv: &[u16], (w, h, bd, layout): (usize, usize, u8, Layout)) -> (u32, Vec<u16>) {
    let (cw, ch) = plane_dims(w, h, layout, 1);
    let (y, c) = yuv.split_at(w * h);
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
    (out_max, px)
}

/// The motions of the video clips (docs/inter-encoder.md 6.1); `PanNoise` is the bench clip.
enum Motion {
    Pan,
    Zoom,
    Noise,
    Cut,
    Slide,
    PanNoise,
}

impl Motion {
    fn parse(s: &str) -> Motion {
        match s {
            "pan" => Motion::Pan,
            "zoom" => Motion::Zoom,
            "noise" => Motion::Noise,
            "cut" => Motion::Cut,
            "slide" => Motion::Slide,
            "pan-noise" => Motion::PanNoise,
            _ => panic!("motion {s}: pan, zoom, noise, cut, slide or pan-noise"),
        }
    }
}

/// The pan per frame in 1/16 samples, across and down: 3.25 and 1.25 samples, so the phase
/// steps through 0, 1/4, 1/2 and 3/4 of a sample.
const PAN: (i64, i64) = (52, 20);

/// The start of `fnv`.
const FNV_START: u64 = 0xcbf2_9ce4_8422_2325;

/// FNV-1a (64-bit) of `px` as 16-bit little-endian samples, continued from `h`.
fn fnv(mut h: u64, px: &[u16]) -> u64 {
    for b in px.iter().flat_map(|s| s.to_le_bytes()) {
        h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// A hash of frame `t` and pixel (`x`, `y`) (splitmix64), for the noise.
fn hash(t: usize, x: i64, y: i64) -> u64 {
    let mut z = ((t as u64) << 40) ^ ((y as u64) << 20) ^ (x as u64);
    z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Sample `c` of `p` at (`xq`, `yq`) in 1/16 samples: bilinear, rounded, each position clamped
/// to the image.
fn at(p: &Rgb, xq: i64, yq: i64, c: usize) -> u16 {
    let (x0, y0) = (xq >> 4, yq >> 4);
    let (fx, fy) = ((xq & 15) as u32, (yq & 15) as u32);
    let s = |x: i64, y: i64| {
        let x = x.clamp(0, p.w as i64 - 1) as usize;
        let y = y.clamp(0, p.h as i64 - 1) as usize;
        u32::from(p.px[(y * p.w + x) * 3 + c])
    };
    let row = |y: i64| s(x0, y) * (16 - fx) + s(x0 + 1, y) * fx;
    ((row(y0) * (16 - fy) + row(y0 + 1) * fy + 128) >> 8) as u16
}

/// A video clip (docs/inter-encoder.md 6.1): `frames` frames of `w` x `h` made from the
/// photographs `a` and `b`.
struct Clip {
    motion: Motion,
    w: usize,
    h: usize,
    frames: usize,
    a: Rgb,
    /// Read by `Cut` and `Slide` only.
    b: Option<Rgb>,
}

/// The clip of `motion` over the PNGs `a` and `b` (`b` is read for `cut` and `slide` only).
fn load_clip(motion: &str, (w, h, frames): (usize, usize, usize), a: &str, b: &str) -> Clip {
    let motion = Motion::parse(motion);
    let uses_b = matches!(motion, Motion::Cut | Motion::Slide);
    let b = uses_b.then(|| load_png(b));
    let clip = Clip {
        motion,
        w,
        h,
        frames,
        a: load_png(a),
        b,
    };
    clip.check();
    clip
}

impl Clip {
    /// Panics unless there are 2 frames or more and each photograph holds the window and the
    /// whole pan: `PAN * (frames - 1) / 2` 1/16 samples either way from the centre.
    fn check(&self) {
        assert!(self.frames >= 2, "a clip of {} frames", self.frames);
        let margin = |v: i64| (v as usize * (self.frames - 1)).div_ceil(32) + 2;
        let need_w = self.w + 2 * margin(PAN.0);
        let need_h = self.h + 2 * margin(PAN.1);
        for p in std::iter::once(&self.a).chain(&self.b) {
            let (w, h) = (p.w, p.h);
            let fits = w >= need_w && h >= need_h;
            assert!(fits, "a {w}x{h} photograph, need {need_w}x{need_h}");
        }
    }

    fn b(&self) -> &Rgb {
        self.b.as_ref().expect("photograph b")
    }

    /// The corner of the centred `w` x `h` window of `p`, in 1/16 samples.
    fn centre(&self, p: &Rgb) -> (i64, i64) {
        let cx = (p.w - self.w) / 2 * 16;
        let cy = (p.h - self.h) / 2 * 16;
        (cx as i64, cy as i64)
    }

    /// Sample `c` at (`x`, `y`) of the centred window of `p`.
    fn still(&self, p: &Rgb, x: i64, y: i64, c: usize) -> u16 {
        let (cx, cy) = self.centre(p);
        at(p, cx + 16 * x, cy + 16 * y, c)
    }

    /// Sample `c` at (`x`, `y`) of the window of `p` moved by the pan to frame `t`; the
    /// middle of the pan is the centred window.
    fn pan(&self, p: &Rgb, t: usize, x: i64, y: i64, c: usize) -> u16 {
        let (cx, cy) = self.centre(p);
        let (n, t) = (self.frames as i64 - 1, t as i64);
        let ox = cx - PAN.0 * n / 2 + PAN.0 * t;
        let oy = cy - PAN.1 * n / 2 + PAN.1 * t;
        at(p, ox + 16 * x, oy + 16 * y, c)
    }

    /// `Zoom`: a zoom into the centre of `a`, from 1 to 6/5, at 1/4096 sample steps.
    fn zoom(&self, t: usize, x: i64, y: i64, c: usize) -> u16 {
        let a = &self.a;
        // The step between output samples, in 1/4096 samples: 1 down to 5/6.
        let s = 4096 - 683 * t as i64 / (self.frames as i64 - 1);
        let xq = (a.w / 2) as i64 * 16 + (((x - self.w as i64 / 2) * s) >> 8);
        let yq = (a.h / 2) as i64 * 16 + (((y - self.h as i64 / 2) * s) >> 8);
        at(a, xq, yq, c)
    }

    /// `Slide`: the centred window of `a`, and over it the centred `w / 2` x `h / 2` crop of
    /// `b`, its corner moved from (`w / 8`, `h / 8`) to (`w / 2`, `3 h / 8`) in 1/16 samples.
    fn slide(&self, t: usize, x: i64, y: i64, c: usize) -> u16 {
        let b = self.b();
        let (w, h) = (self.w as i64, self.h as i64);
        let (n, t) = (self.frames as i64 - 1, t as i64);
        // The position in the crop, in 1/16 samples.
        let xq = 16 * x - 2 * w - 6 * w * t / n;
        let yq = 16 * y - 2 * h - 4 * h * t / n;
        if (0..8 * w).contains(&xq) && (0..8 * h).contains(&yq) {
            let bx = (b.w as i64 - w / 2) / 2 * 16;
            let by = (b.h as i64 - h / 2) / 2 * 16;
            at(b, bx + xq, by + yq, c)
        } else {
            self.still(&self.a, x, y, c)
        }
    }

    /// Sample `c` of pixel (`x`, `y`) of frame `t`.
    fn sample(&self, t: usize, x: i64, y: i64, c: usize) -> u16 {
        let a = &self.a;
        let v = match self.motion {
            Motion::Pan | Motion::PanNoise => self.pan(a, t, x, y, c),
            Motion::Cut if t >= self.frames / 2 => self.pan(self.b(), t, x, y, c),
            Motion::Cut => self.pan(a, t, x, y, c),
            Motion::Zoom => self.zoom(t, x, y, c),
            Motion::Noise => self.still(a, x, y, c),
            Motion::Slide => self.slide(t, x, y, c),
        };
        if !matches!(self.motion, Motion::Noise | Motion::PanNoise) {
            return v;
        }
        // Grey noise, the same on R, G and B, so Y' gets all of it and Cb and Cr none: uniform
        // over -3..=3 (standard deviation 2) in 8-bit units, times 256 for a 16-bit photograph
        // (7.99 in 10-bit units).
        let n = (hash(t, x, y) % 7) as i64 - 3;
        let scale = if a.max == 255 { 1 } else { 256 };
        (i64::from(v) + n * scale).clamp(0, i64::from(a.max)) as u16
    }

    /// Frame `t`.
    fn frame(&self, t: usize) -> Rgb {
        let (w, h) = (self.w, self.h);
        let mut px = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            for x in 0..w {
                for c in 0..3 {
                    px.push(self.sample(t, x as i64, y as i64, c));
                }
            }
        }
        Rgb {
            w,
            h,
            max: self.a.max,
            px,
        }
    }
}

/// A 4:2:0 Y4M read frame by frame (`y4mclip`, `vclip y4m:<path>`).
struct Y4m {
    r: BufReader<std::fs::File>,
    w: usize,
    h: usize,
    /// 8 (`C420`, `C420jpeg`, `C420mpeg2`, `C420paldv` or no `C` tag) or 10 (`C420p10`).
    bits: u8,
    /// Samples of a frame (Y, U, V).
    len: usize,
}

fn open_y4m(path: &str) -> Result<Y4m, String> {
    let file = std::fs::File::open(path).map_err(|e| format!("{path}: {e}"))?;
    let mut r = BufReader::new(file);
    let mut head = String::new();
    r.read_line(&mut head).map_err(|e| format!("{path}: {e}"))?;
    let mut tokens = head.split_whitespace();
    if tokens.next() != Some("YUV4MPEG2") {
        return Err(format!("{path}: not a Y4M"));
    }
    let (mut w, mut h, mut bits) = (0usize, 0usize, 8);
    for t in tokens {
        let (key, v) = t.split_at(1);
        match key {
            "W" => w = v.parse().map_err(|_| format!("{path}: width {v}"))?,
            "H" => h = v.parse().map_err(|_| format!("{path}: height {v}"))?,
            "C" => {
                bits = match v {
                    "420" | "420jpeg" | "420mpeg2" | "420paldv" => 8,
                    "420p10" => 10,
                    _ => return Err(format!("{path}: chroma format C{v}")),
                };
            }
            _ => {}
        }
    }
    if w == 0 || h == 0 || !w.is_multiple_of(2) || !h.is_multiple_of(2) {
        return Err(format!("{path}: size {w}x{h}"));
    }
    let len = (w / 2)
        .checked_mul(h / 2)
        .and_then(|c| c.checked_mul(2))
        .and_then(|c| c.checked_add(w.checked_mul(h)?))
        .ok_or_else(|| format!("{path}: size {w}x{h}"))?;
    Ok(Y4m { r, w, h, bits, len })
}

impl Y4m {
    /// The next frame: the samples of Y, U and V one after another. The FRAME line may carry
    /// parameters up to the newline.
    fn next_frame(&mut self) -> Result<Vec<u16>, String> {
        let mut line = Vec::new();
        let n = self.r.read_until(b'\n', &mut line);
        let n = n.map_err(|e| e.to_string())?;
        if n == 0 || !line.starts_with(b"FRAME") {
            return Err("no more frames".to_string());
        }
        let size = if self.bits == 8 { 1 } else { 2 };
        let mut data = vec![0; self.len * size];
        let read = self.r.read_exact(&mut data);
        read.map_err(|e| format!("cut frame: {e}"))?;
        Ok(if size == 1 {
            data.iter().map(|&b| u16::from(b)).collect()
        } else {
            data.as_chunks::<2>()
                .0
                .iter()
                .map(|&b| u16::from_le_bytes(b))
                .collect()
        })
    }
}

/// `y4mclip <in.y4m> <out.y4m> <frames>` (see the doc comment at the top).
fn y4mclip(inp: &str, out: &str, frames: usize) -> Result<(), String> {
    let mut src = open_y4m(inp)?;
    let file = std::fs::File::create(out).map_err(|e| format!("{out}: {e}"))?;
    let mut y4m = BufWriter::new(file);
    let head = format!("YUV4MPEG2 W{} H{} F30:1 Ip A1:1 C420p10\n", src.w, src.h);
    y4m.write_all(head.as_bytes()).map_err(|e| e.to_string())?;
    let mut odd = 0;
    for t in 0..frames {
        let mut f = src
            .next_frame()
            .map_err(|e| format!("{inp}: frame {t} of {frames}: {e}"))?;
        if src.bits == 8 {
            f.iter_mut().for_each(|s| *s <<= 2);
        } else if t == 0 {
            let luma = &f[..src.w * src.h];
            odd = luma.iter().filter(|&&s| s & 3 != 0).count();
        }
        y4m.write_all(b"FRAME\n").map_err(|e| e.to_string())?;
        let bytes = raw_bytes(f.iter(), 10);
        y4m.write_all(&bytes).map_err(|e| e.to_string())?;
    }
    y4m.flush().map_err(|e| e.to_string())?;
    let share = odd as f64 / (src.w * src.h) as f64;
    println!("y4mclip {frames} {} {share:.4}", src.bits);
    Ok(())
}

/// One frame of `vclip`: its RGB (at most `max`) as the reference, and the planes coded.
#[cfg(feature = "unstable-video")]
struct Frame {
    max: u32,
    px: Vec<u16>,
    planes: Vec<Vec<u16>>,
}

/// The encoder of `vclip` built with the pruning rules of `ENCQ_PRUNE`, a spec of
/// `av1::fuzzing::prune_spec` (`default` when unset): its `Prune::MFMV` bit is the stream's. The
/// frame hierarchy is the library's default, as `VideoEncoder::new` takes it.
#[cfg(all(feature = "unstable-video", feature = "fuzzing"))]
fn new_encoder(format: &VideoFormat, opts: &VideoOptions, limits: &Limits) -> VideoEncoder {
    use av1::fuzzing::{prune_spec, video_encoder_hierarchy_debug};
    let spec = std::env::var("ENCQ_PRUNE").unwrap_or_else(|_| "default".to_string());
    let hooks = prune_spec(&spec).expect("ENCQ_PRUNE: a prune spec");
    let hierarchy = av1::Hierarchy::default();
    video_encoder_hierarchy_debug(format, opts, &hierarchy, limits, &hooks).expect("new")
}

/// The encoder of `vclip`; an `ENCQ_PRUNE` other than `default` needs the feature `fuzzing`
/// (`encode_frame` panics for it).
#[cfg(all(feature = "unstable-video", not(feature = "fuzzing")))]
fn new_encoder(format: &VideoFormat, opts: &VideoOptions, limits: &Limits) -> VideoEncoder {
    VideoEncoder::new(format, opts, limits).expect("new")
}

/// `DebugHooks::iparent_counts` and `part_ns` of the whole `vclip` run (`ENCQ_COUNTS`), and the
/// nanoseconds of its `encode_frame` calls.
#[cfg(all(feature = "unstable-video", feature = "fuzzing"))]
static IPARENT: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
#[cfg(all(feature = "unstable-video", feature = "fuzzing"))]
static PART_NS: [AtomicU64; 65] = [const { AtomicU64::new(0) }; 65];
#[cfg(all(feature = "unstable-video", feature = "fuzzing"))]
static ENCODE_NS: AtomicU64 = AtomicU64::new(0);

/// `e.encode` of one frame of `vclip` (`e.flush` for `None`) with the pruning rules of
/// `ENCQ_PRUNE`, a spec of `av1::fuzzing::prune_spec` (`default` when unset): the units now
/// ready, none or two included. With `ENCQ_COUNTS` set and not empty it also counts into
/// `IPARENT` and `PART_NS`, adds the call's time to `ENCODE_NS` and prints the `tfsigma` line;
/// the stream is the same.
#[cfg(all(feature = "unstable-video", feature = "fuzzing"))]
fn encode_frame(
    e: &mut VideoEncoder,
    frame: Option<&VideoFrame<'_>>,
    limits: &Limits,
    cancel: &AtomicBool,
) -> Result<Vec<av1::Unit>, av1::Error> {
    use av1::fuzzing::{encode_video_units_debug, prune_spec};
    // The temporal filter's noise estimate of this call's hidden frame; `MAX`: none.
    let sigma = AtomicU64::new(u64::MAX);
    let spec = std::env::var("ENCQ_PRUNE").unwrap_or_else(|_| "default".to_string());
    let mut hooks = prune_spec(&spec).expect("ENCQ_PRUNE: a prune spec");
    let counts = std::env::var("ENCQ_COUNTS").is_ok_and(|s| !s.is_empty());
    if counts {
        hooks.iparent_counts = Some(&IPARENT);
        hooks.part_ns = Some(&PART_NS);
        hooks.tf_sigma = Some(&sigma);
    }
    let t0 = std::time::Instant::now();
    let units = encode_video_units_debug(e, frame, limits, cancel, &hooks)?;
    // The hidden frame of a call is the frame the call takes.
    let s = sigma.load(Ordering::Relaxed);
    if let Some(f) = frame.filter(|_| s != u64::MAX) {
        println!("tfsigma {} {s}", f.pts);
    }
    if counts {
        let ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
        ENCODE_NS.fetch_add(ns, Ordering::Relaxed);
    }
    Ok(units.into_iter().map(|(unit, _)| unit).collect())
}

/// The `iparent` and `itime` lines of `vclip` (`ENCQ_COUNTS` set and not empty): the blocks of
/// `DebugHooks::iparent_counts` (eligible, intra won, searched), then the seconds of the intra
/// search, of that in the eligible blocks, of the sub-pixel search and of the encode calls.
#[cfg(all(feature = "unstable-video", feature = "fuzzing"))]
fn print_counts() {
    if !std::env::var("ENCQ_COUNTS").is_ok_and(|s| !s.is_empty()) {
        return;
    }
    let [eligible, won, searched] = IPARENT.each_ref().map(|a| a.load(Ordering::Relaxed));
    println!("iparent {eligible} {won} {searched}");
    let s = |n: u64| n as f64 / 1e9;
    let ns = |i: usize| PART_NS.get(i).map_or(0, |a| a.load(Ordering::Relaxed));
    let encode = ENCODE_NS.load(Ordering::Relaxed);
    println!(
        "itime {:.3} {:.3} {:.3} {:.3}",
        s(ns(62)),
        s(ns(63)),
        s(ns(64)),
        s(encode)
    );
}

/// No counts without the feature `fuzzing`.
#[cfg(all(feature = "unstable-video", not(feature = "fuzzing")))]
fn print_counts() {}

/// `e.encode` of one frame of `vclip` (`e.flush` for `None`): the units now ready, none or two
/// included. An `ENCQ_PRUNE` other than `default` needs the feature `fuzzing`.
#[cfg(all(feature = "unstable-video", not(feature = "fuzzing")))]
fn encode_frame(
    e: &mut VideoEncoder,
    frame: Option<&VideoFrame<'_>>,
    limits: &Limits,
    cancel: &AtomicBool,
) -> Result<Vec<av1::Unit>, av1::Error> {
    match std::env::var("ENCQ_PRUNE").as_deref() {
        Err(_) | Ok("default") => match frame {
            Some(f) => e.encode(f, limits, cancel),
            None => e.flush(limits, cancel),
        },
        Ok(s) => panic!("ENCQ_PRUNE {s}: needs the feature fuzzing"),
    }
}

/// The `frame` line of each unit, by the `pts` of the frame it shows (the frame's index), and
/// its OBUs appended to `obus`.
#[cfg(feature = "unstable-video")]
fn print_units(units: &[av1::Unit], obus: &mut Vec<u8>) {
    for unit in units {
        obus.extend_from_slice(&unit.obus);
        let (key, bytes) = (u8::from(unit.key), unit.obus.len());
        println!("frame {} {key} {bytes} {}", unit.pts, unit.base_q_idx);
    }
}

/// `vclip` (see the doc comment at the top).
#[cfg(feature = "unstable-video")]
fn vclip(
    (w, h, bit_depth): (usize, usize, u8),
    frames: usize,
    (quality, key_interval): (u8, u32),
    prefix: &str,
    next: &mut dyn FnMut(usize) -> Frame,
) {
    let format = VideoFormat {
        width: w as u32,
        height: h as u32,
        bit_depth,
        layout: Layout::Yuv420,
        color: COLOR,
    };
    let opts = VideoOptions {
        quality,
        speed: speed(),
        timing: VideoTiming {
            timescale: 30,
            min_gap: Some(1),
            max_frames_per_second: 30,
        },
        key_interval,
        // `ENCQ_RATECAP=<kbit/s>`: the cap over a 1 s window (30 ticks), as vidcopy sets it.
        rate_cap: std::env::var("ENCQ_RATECAP")
            .ok()
            .filter(|s| !s.is_empty())
            .map(|s| RateCap {
                max_bytes: s.parse::<u64>().expect("ENCQ_RATECAP: kbit/s") * 125,
                window: 30,
            }),
    };
    // One thread: the quality job runs one clip per CPU, and the bytes do not depend on it.
    let limits = Limits {
        max_threads: 1,
        ..Limits::default()
    };
    let mut e = new_encoder(&format, &opts, &limits);
    let cancel = AtomicBool::new(false);
    let (mut obus, mut hash) = (Vec::new(), FNV_START);
    let mut ratecap = false;
    println!("quality {quality}");
    for t in 0..frames {
        let f = next(t);
        write_ppm(&format!("{prefix}.{t}.ref.ppm"), w, h, f.max, &f.px);
        hash = fnv(hash, &f.px);
        let frame = VideoFrame {
            image: image((w, h, bit_depth, Layout::Yuv420), &f.planes),
            pts: t as u64,
            force_key: false,
            metadata: &[],
        };
        match encode_frame(&mut e, Some(&frame), &limits, &cancel) {
            Ok(units) => print_units(&units, &mut obus),
            // Over the cap at every quality tried: vidcopy refuses the copy at this frame. No
            // flush: the encoder is as before the call, so the frame that waits would fail the
            // same way.
            Err(av1::Error::RateCap) => {
                println!("ratecap {t}");
                ratecap = true;
                break;
            }
            Err(err) => panic!("encode: {err:?}"),
        }
    }
    if !ratecap {
        // The frame that waits at depth 1.
        let units = encode_frame(&mut e, None, &limits, &cancel).expect("flush");
        print_units(&units, &mut obus);
    }
    let out = format!("{prefix}.obu");
    std::fs::write(out, obus).expect("write obu");
    println!("hash {hash:016x}");
    print_counts();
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
            let (max, px) = to_rgb(&all, (w, h, bd, layout));
            write_ppm(out, w, h, max, &px);
        }
        ["torgbn", yuv, w, h, bd, n, prefix] => {
            let (w, h, bd, n) = (num(w), num(h), depth(bd), num(n));
            let (cw, ch) = plane_dims(w, h, Layout::Yuv420, 1);
            let size = w * h + 2 * cw * ch;
            let all = read_raw(yuv, n * size, bd);
            for (t, f) in all.chunks(size).take(n).enumerate() {
                let (max, px) = to_rgb(f, (w, h, bd, Layout::Yuv420));
                write_ppm(&format!("{prefix}.{t}.ppm"), w, h, max, &px);
            }
        }
        #[cfg(feature = "unstable-video")]
        ["vclip", m, w, h, n, pa, pb, q, ki, prefix] => {
            let ki = ki.parse().expect("key interval");
            if let Some(path) = m.strip_prefix("y4m:") {
                let mut src = open_y4m(path).expect("y4m");
                assert!((src.w, src.h) == (num(w), num(h)), "{path}: not {w}x{h}");
                let dims = (src.w, src.h, src.bits);
                let (cw, ch) = plane_dims(src.w, src.h, Layout::Yuv420, 1);
                let mut next = |_: usize| {
                    let yuv = src.next_frame().expect("y4m frame");
                    let (max, px) = to_rgb(&yuv, (dims.0, dims.1, dims.2, Layout::Yuv420));
                    let (y, c) = yuv.split_at(dims.0 * dims.1);
                    let (u, v) = c.split_at(cw * ch);
                    let planes = vec![y.to_vec(), u.to_vec(), v.to_vec()];
                    Frame { max, px, planes }
                };
                vclip(dims, num(n), (quality(q), ki), prefix, &mut next);
            } else {
                let clip = load_clip(m, (num(w), num(h), num(n)), pa, pb);
                let bd = clip.a.bit_depth();
                let mut next = |t: usize| {
                    let rgb = clip.frame(t);
                    let planes = planes(&rgb, bd, Layout::Yuv420);
                    let (max, px) = (rgb.max, rgb.px);
                    Frame { max, px, planes }
                };
                let dims = (clip.w, clip.h, bd);
                vclip(dims, clip.frames, (quality(q), ki), prefix, &mut next);
            }
        }
        ["vy4m", m, w, h, n, pa, pb, out] => {
            let clip = load_clip(m, (num(w), num(h), num(n)), pa, pb);
            let (w, h, bd) = (clip.w, clip.h, clip.a.bit_depth());
            let tag = if bd == 8 { "420" } else { "420p10" };
            let file = std::fs::File::create(out).expect("create y4m");
            let mut y4m = std::io::BufWriter::new(file);
            let head = format!("YUV4MPEG2 W{w} H{h} F30:1 Ip A1:1 C{tag}");
            y4m.write_all(head.as_bytes()).expect("write y4m");
            y4m.write_all(b" XCOLORRANGE=FULL\n").expect("write y4m");
            let mut hash = FNV_START;
            for t in 0..clip.frames {
                let rgb = clip.frame(t);
                hash = fnv(hash, &rgb.px);
                let bytes = raw_bytes(planes(&rgb, bd, Layout::Yuv420).iter().flatten(), bd);
                y4m.write_all(b"FRAME\n").expect("write y4m");
                y4m.write_all(&bytes).expect("write y4m");
            }
            y4m.flush().expect("write y4m");
            println!("hash {hash:016x}");
        }
        ["y4mclip", inp, out, n] => {
            if let Err(e) = y4mclip(inp, out, num(n)) {
                eprintln!("y4mclip: {e}");
                std::process::exit(1);
            }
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

#[cfg(test)]
mod tests {
    use super::*;

    /// A stand-in photograph of `w` x `h` at 8 bit: R is x, G is y, B a pattern.
    fn ramp(w: usize, h: usize) -> Rgb {
        let mut px = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            for x in 0..w {
                px.extend([x, y, (x * 7 + y * 13) % 256].map(|v| v as u16));
            }
        }
        Rgb { w, h, max: 255, px }
    }

    /// A stand-in photograph of 192x96 with every sample `v`.
    fn flat(max: u32, v: u16) -> Rgb {
        Rgb {
            w: 192,
            h: 96,
            max,
            px: vec![v; 192 * 96 * 3],
        }
    }

    /// A 64x32 clip of 30 frames.
    fn clip(motion: Motion, a: Rgb, b: Option<Rgb>) -> Clip {
        let clip = Clip {
            motion,
            w: 64,
            h: 32,
            frames: 30,
            a,
            b,
        };
        clip.check();
        clip
    }

    /// R of pixel (`x`, `y`) of `f`.
    fn red(f: &Rgb, x: usize, y: usize) -> u16 {
        f.px[(y * f.w + x) * 3]
    }

    /// The pan over a ramp lands on the exact positions, whole and fractional: R is x and G is
    /// y of the window's corner, which moves by 52 and 20 1/16 samples per frame.
    #[test]
    fn pan_positions() {
        let c = clip(Motion::Pan, ramp(192, 96), None);
        for t in 0..30 {
            let f = c.frame(t as usize);
            // The centre (64, 32) less 29 * (52, 20) / 2, in 1/16 samples.
            let (ox, oy) = (1024 - 754 + 52 * t, 512 - 290 + 20 * t);
            for (i, p) in f.px.as_chunks::<3>().0.iter().enumerate() {
                let (x, y) = ((i % 64) as i64, (i / 64) as i64);
                assert_eq!(i64::from(p[0]), (ox + 16 * x + 8) >> 4, "t {t} x {x}");
                assert_eq!(i64::from(p[1]), (oy + 16 * y + 8) >> 4, "t {t} y {y}");
            }
        }
    }

    /// The noise is grey, new in every frame, of mean 0 and variance 4 at 8 bit, and in steps
    /// of 256 from a 16-bit photograph.
    #[test]
    fn noise() {
        let c = clip(Motion::Noise, flat(255, 128), None);
        let (mut n, mut sum, mut sq) = (0.0, 0.0, 0.0);
        for t in 0..30 {
            let f = c.frame(t);
            assert_ne!(f.px, c.frame((t + 1) % 30).px, "frame {t}");
            for p in f.px.as_chunks::<3>().0 {
                assert!(p[0] == p[1] && p[1] == p[2], "frame {t}: {p:?}");
                let d = f64::from(p[0]) - 128.0;
                n += 1.0;
                sum += d;
                sq += d * d;
            }
        }
        let (mean, var) = (sum / n, sq / n - (sum / n).powi(2));
        assert!(mean.abs() < 0.05, "mean {mean}");
        assert!((3.9..4.1).contains(&var), "variance {var}");
        let c = clip(Motion::Noise, flat(65535, 32768), None);
        for v in c.frame(0).px {
            assert!(v.is_multiple_of(256) && v.abs_diff(32768) <= 768, "{v}");
        }
    }

    /// The cut changes photograph at frame 15, the slide's crop of `b` has its corner at
    /// (w / 8, h / 8) in frame 0, the zoom keeps its centre, and every motion gives the same
    /// frames twice.
    #[test]
    fn motions() {
        let c = clip(Motion::Cut, ramp(192, 96), Some(flat(255, 200)));
        // (270 + 52 * 14 + 8) / 16: the pan of `a`.
        assert_eq!(red(&c.frame(14), 0, 0), 62);
        assert!(c.frame(15).px.iter().all(|&v| v == 200));
        let c = clip(Motion::Slide, ramp(192, 96), Some(flat(255, 200)));
        let f = c.frame(0);
        let spots = [(7, 4), (8, 4), (39, 19), (40, 4), (39, 20)];
        let r = spots.map(|(x, y)| red(&f, x, y));
        assert_eq!(r, [71, 200, 200, 104, 103]);
        let c = clip(Motion::Zoom, ramp(192, 96), None);
        let (first, last) = (c.frame(0), c.frame(29));
        assert_eq!([red(&first, 0, 0), red(&first, 32, 0)], [64, 96]);
        assert_eq!([red(&last, 0, 0), red(&last, 32, 0)], [69, 96]);
        let all = |m: &str| {
            let c = clip(Motion::parse(m), ramp(192, 96), Some(flat(255, 200)));
            (0..30).fold(FNV_START, |h, t| fnv(h, &c.frame(t).px))
        };
        for m in ["pan", "zoom", "noise", "cut", "slide", "pan-noise"] {
            let first = all(m);
            assert_eq!(all(m), first, "{m}");
        }
    }
}
