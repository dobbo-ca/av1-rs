//! Photo path profile (CI only, never part of the library; tests/parity/photoprof.sh): the steps
//! a photo ingest runs on one JPEG or HEIC file, timed per stage. Standard library only, besides
//! the codecs.
//!
//! ```text
//! photopath time <file> <reps> <label>
//! photopath stage <name> <file> <min_seconds>
//! ```
//!
//! Pass 1: exif, decode, src, thumb, enc-thumb-fast, avif-thumb, enc-quick, avif-quick.
//! Pass 2: exif, decode, src, enc-default, avif-default.
//!
//! `time` runs both passes `reps` times and prints one markdown table of the median seconds.
//! `stage` runs the stages before `<name>` once, then `<name>` for `<min_seconds>` (at least once),
//! between the `enable` and `disable` of `perf record --control=fifo:ctl,ack` when the
//! PERF_CTL_FIFO and PERF_ACK_FIFO variables are set. Nothing from the file's metadata is
//! printed; a failure prints `error in <stage>` and exits 1.

use av1::isobmff as iso;
use av1::{ColorInfo, EncodeOptions, Encoded, Image, Layout, Speed, encode};
use std::fs::OpenOptions;
use std::io::{BufRead, BufReader, Write};
use std::sync::atomic::AtomicBool;
use std::time::Instant;

static CANCEL: AtomicBool = AtomicBool::new(false);

/// The memory budget of a job, less what the job holds: approximated by one large constant.
const ROOM: usize = 700 << 20;
const MAX_PIXELS: u64 = 1 << 26;

const PASS1: [&str; 8] = [
    "exif",
    "decode",
    "src",
    "thumb",
    "enc-thumb-fast",
    "avif-thumb",
    "enc-quick",
    "avif-quick",
];
const PASS2: [&str; 5] = ["exif", "decode", "src", "enc-default", "avif-default"];

#[derive(Clone, Copy)]
enum Kind {
    Heic,
    Jpeg,
}

struct Meta {
    orient: u16,
    icc: Option<Vec<u8>>,
}

enum Dec {
    /// The decoded image and the nclx of the main image (primaries, transfer, matrix, full range).
    Heic(hevc::HeicImage, Option<(u8, u8, u8, bool)>),
    Jpeg(jpeg::Decoded),
}

/// Three 4:2:0 planes of tightly packed samples.
struct Src {
    w: usize,
    h: usize,
    depth: u8,
    color: ColorInfo,
    p: [Vec<u16>; 3],
}

#[derive(Default)]
struct St {
    meta: Option<Meta>,
    dec: Option<Dec>,
    src: Option<Src>,
    thumb: Option<Src>,
    enc: Option<Encoded>,
    avif_len: usize,
}

fn iso_limits() -> iso::Limits {
    iso::Limits {
        max_alloc: ROOM,
        max_threads: 1,
        max_pixels: MAX_PIXELS,
        ..iso::Limits::default()
    }
}

fn read_meta(b: &[u8]) -> Meta {
    let lim = exif::Limits {
        max_alloc: 64 << 20,
        max_threads: 1,
        ..exif::Limits::default()
    };
    match exif::read(b, &lim, &CANCEL).ok() {
        Some(m) => Meta {
            orient: m.exif.as_ref().and_then(|e| e.orientation()).unwrap_or(1),
            icc: m.raw.icc.filter(|v| v.len() <= 1 << 20),
        },
        None => Meta {
            orient: 1,
            icc: None,
        },
    }
}

fn decode(b: &[u8], kind: Kind) -> Option<Dec> {
    match kind {
        Kind::Heic => {
            let opts = hevc::Options {
                metadata: true,
                apply_transforms: true,
                ..hevc::Options::default()
            };
            let lim = hevc::Limits {
                max_alloc: ROOM,
                max_threads: 1,
                max_pixels: MAX_PIXELS,
                ..hevc::Limits::default()
            };
            let img = hevc::decode_heic(b, &opts, &lim, &CANCEL).ok()?;
            let main = iso::parse(b, &iso_limits(), &CANCEL)
                .ok()
                .and_then(|h| h.primary_image().ok());
            let nclx = main.as_ref().and_then(|p| {
                p.colour.iter().find_map(|c| match *c {
                    iso::Colour::Nclx {
                        primaries,
                        transfer,
                        matrix,
                        full_range,
                    } => Some((primaries as u8, transfer as u8, matrix as u8, full_range)),
                    _ => None,
                })
            });
            // The alpha plane is premultiplied or not; the ingest reads it, this harness does not use it.
            let _premultiplied = main.is_some_and(|p| p.premultiplied);
            Some(Dec::Heic(img, nclx))
        }
        Kind::Jpeg => {
            let lim = jpeg::Limits {
                max_pixels: MAX_PIXELS,
                max_alloc: ROOM as u64,
                max_threads: 1,
            };
            let cfg = jpeg::decode_config(b, None, &lim).ok()?;
            let opts = jpeg::DecodeOptions {
                format: if cfg.rgb {
                    jpeg::Format::Rgba
                } else {
                    jpeg::Format::YCbCr
                },
                ..jpeg::DecodeOptions::default()
            };
            let d = jpeg::decode(b, &opts, &lim, &CANCEL).ok()?;
            d.error.is_none().then_some(Dec::Jpeg(d))
        }
    }
}

/// `v` of `from` bits as `to` bits.
fn fit(v: u16, from: u8, to: u8) -> u16 {
    if from >= to {
        v >> (from - to)
    } else {
        v << (to - from)
    }
}

fn widen(p: &hevc::Plane, from: u8, to: u8) -> Vec<u16> {
    match &p.samples {
        hevc::Samples::U8(v) => v.iter().map(|&x| fit(u16::from(x), 8, to)).collect(),
        hevc::Samples::U16(v) => v.iter().map(|&x| fit(x, from, to)).collect(),
    }
}

/// `w` x `h` samples of a plane with row stride `stride`, as u16.
fn copy_plane(src: &[u8], stride: usize, w: usize, h: usize) -> Option<Vec<u16>> {
    let mut out = Vec::with_capacity(w * h);
    for r in 0..h {
        let row = src.get(r * stride..r * stride + w)?;
        out.extend(row.iter().map(|&v| u16::from(v)));
    }
    Some(out)
}

/// The `irot` and `imir` list of an EXIF orientation, in the order they apply.
fn transforms(orient: u16) -> Vec<iso::Transform> {
    use iso::Axis::{LeftRight, TopBottom};
    use iso::Transform::{Mirror, Rotate};
    match orient {
        2 => vec![Mirror(LeftRight)],
        3 => vec![Rotate(180)],
        4 => vec![Mirror(TopBottom)],
        5 => vec![Mirror(LeftRight), Rotate(90)],
        6 => vec![Rotate(270)],
        7 => vec![Mirror(LeftRight), Rotate(270)],
        8 => vec![Rotate(90)],
        _ => vec![],
    }
}

fn source(dec: &Dec, meta: &Meta) -> Option<Src> {
    match dec {
        Dec::Heic(h, nclx) => {
            let pic = &h.image;
            let [y, cb, cr] = pic.planes.as_slice() else {
                return None;
            };
            let info = &pic.info;
            let depth = if info.bit_depth_luma <= 8 { 8 } else { 10 };
            let (cp, tc, mc, full) = nclx
                .or(info.vui.map(|v| {
                    (
                        v.colour_primaries,
                        v.transfer_characteristics,
                        v.matrix_coeffs,
                        v.video_full_range,
                    )
                }))
                .unwrap_or((1, 13, 6, false));
            Some(Src {
                w: y.width as usize,
                h: y.height as usize,
                depth,
                color: ColorInfo {
                    color_primaries: cp,
                    transfer_characteristics: tc,
                    matrix_coefficients: mc,
                    color_range: full,
                    chroma_sample_position: 0,
                },
                p: [
                    widen(y, info.bit_depth_luma, depth),
                    widen(cb, info.bit_depth_chroma, depth),
                    widen(cr, info.bit_depth_chroma, depth),
                ],
            })
        }
        Dec::Jpeg(d) => {
            let jpeg::Image::YCbCr(y) = &d.image else {
                return None;
            };
            if !matches!(y.ratio, jpeg::Subsample::S420) {
                return None;
            }
            let (w, h) = (y.rect.width() as usize, y.rect.height() as usize);
            let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
            let planes = [
                (copy_plane(&y.y, y.y_stride, w, h)?, w, h),
                (copy_plane(&y.cb, y.c_stride, cw, ch)?, cw, ch),
                (copy_plane(&y.cr, y.c_stride, cw, ch)?, cw, ch),
            ];
            let (cp, tc) = if meta.icc.is_some() { (2, 2) } else { (1, 13) };
            let color = ColorInfo {
                color_primaries: cp,
                transfer_characteristics: tc,
                matrix_coefficients: 6,
                color_range: true,
                chroma_sample_position: 0,
            };
            let planes = iso::Planes {
                width: w as u32,
                height: h as u32,
                chroma: iso::Chroma::Yuv420,
                planes: planes
                    .into_iter()
                    .map(|(v, pw, ph)| iso::Plane {
                        width: pw as u32,
                        height: ph as u32,
                        samples: iso::PlaneSamples::U16(v),
                    })
                    .collect(),
            };
            let out =
                iso::apply_transforms(planes, &transforms(meta.orient), &iso_limits(), &CANCEL)
                    .ok()?;
            let (w, h) = (out.width as usize, out.height as usize);
            let mut it = out.planes.into_iter().map(|p| match p.samples {
                iso::PlaneSamples::U16(v) => Some(v),
                iso::PlaneSamples::U8(_) => None,
            });
            Some(Src {
                w,
                h,
                depth: 8,
                color,
                p: [it.next()??, it.next()??, it.next()??],
            })
        }
    }
}

fn thumb(s: &Src) -> Option<Src> {
    let long = s.w.max(s.h);
    let (tw, th) = if long > 512 {
        (
            ((s.w * 512 + long / 2) / long).max(1),
            ((s.h * 512 + long / 2) / long).max(1),
        )
    } else {
        (s.w, s.h)
    };
    let lim = raster::Limits {
        max_alloc: ROOM,
        max_output: ROOM as u64,
        max_threads: 1,
        ..raster::Limits::default()
    };
    let mut planes = Vec::with_capacity(3);
    for (i, p) in s.p.iter().enumerate() {
        let (sw, sh, dw, dh) = if i == 0 {
            (s.w, s.h, tw, th)
        } else {
            (
                s.w.div_ceil(2),
                s.h.div_ceil(2),
                tw.div_ceil(2),
                th.div_ceil(2),
            )
        };
        let eight: Vec<u8> = p.iter().map(|&v| (v >> (s.depth - 8)) as u8).collect();
        let mut out = vec![0u8; dw * dh];
        raster::resample(
            &mut raster::PlaneMut {
                pix: &mut out,
                w: dw,
                h: dh,
                stride: dw,
                channels: 1,
            },
            &raster::Plane {
                pix: &eight,
                w: sw,
                h: sh,
                stride: sw,
                channels: 1,
            },
            &lim,
            &CANCEL,
        )
        .ok()?;
        planes.push(out.iter().map(|&v| u16::from(v)).collect());
    }
    Some(Src {
        w: tw,
        h: th,
        depth: 8,
        color: s.color,
        p: planes.try_into().ok()?,
    })
}

fn enc(s: &Src, speed: Speed) -> Option<Encoded> {
    let cw = s.w.div_ceil(2);
    let img = Image {
        width: s.w as u32,
        height: s.h as u32,
        bit_depth: s.depth,
        layout: Layout::Yuv420,
        planes: [s.p[0].as_slice(), s.p[1].as_slice(), s.p[2].as_slice()],
        strides: [s.w, cw, cw],
        color: s.color,
    };
    let opts = EncodeOptions {
        quality: 85,
        speed,
        still_picture: true,
    };
    let lim = av1::Limits {
        max_alloc: ROOM,
        max_threads: 1,
        max_pixels: MAX_PIXELS,
        ..av1::Limits::default()
    };
    encode(&img, &opts, &lim, &CANCEL).ok()
}

/// Writes the AVIF file and returns its length.
fn avif(s: &Src, e: &Encoded, m: &Meta) -> Option<usize> {
    let av1c = [e.av1c.as_slice(), e.sequence_header.as_slice()].concat();
    let c = s.color;
    let img = iso::AvifImage {
        width: s.w as u32,
        height: s.h as u32,
        av1c: &av1c,
        data: e.sample(),
        depth: s.depth,
        monochrome: false,
        colour: iso::AvifColour {
            nclx: Some(iso::Nclx {
                primaries: u16::from(c.color_primaries),
                transfer: u16::from(c.transfer_characteristics),
                matrix: u16::from(c.matrix_coefficients),
                full_range: c.color_range,
            }),
            icc: m.icc.as_deref(),
        },
        orientation: iso::Orientation::NONE,
        alpha: None,
        exif: None,
        xmp: None,
    };
    iso::write_avif(&img, &iso_limits(), &CANCEL)
        .ok()
        .map(|v| v.len())
}

/// Runs stage `name` on what `st` holds and stores its output there.
fn step(name: &str, st: &mut St, b: &[u8], kind: Kind) -> Option<()> {
    match name {
        "exif" => st.meta = Some(read_meta(b)),
        "decode" => st.dec = Some(decode(b, kind)?),
        "src" => st.src = Some(source(st.dec.as_ref()?, st.meta.as_ref()?)?),
        "thumb" => st.thumb = Some(thumb(st.src.as_ref()?)?),
        "enc-thumb-fast" => st.enc = Some(enc(st.thumb.as_ref()?, Speed::Fast)?),
        "avif-thumb" => {
            st.avif_len = avif(st.thumb.as_ref()?, st.enc.as_ref()?, st.meta.as_ref()?)?
        }
        "enc-quick" => st.enc = Some(enc(st.src.as_ref()?, Speed::Quick)?),
        "enc-default" => st.enc = Some(enc(st.src.as_ref()?, Speed::Default)?),
        "avif-quick" | "avif-default" => {
            st.avif_len = avif(st.src.as_ref()?, st.enc.as_ref()?, st.meta.as_ref()?)?
        }
        _ => return None,
    }
    Some(())
}

/// The stages that make the inputs of `name`, in order; None for an unknown name.
fn prereqs(name: &str) -> Option<&'static [&'static str]> {
    Some(match name {
        "exif" | "decode" => &[],
        "src" => &["exif", "decode"],
        "thumb" | "enc-quick" | "enc-default" => &["exif", "decode", "src"],
        "enc-thumb-fast" => &["exif", "decode", "src", "thumb"],
        "avif-thumb" => &["exif", "decode", "src", "thumb", "enc-thumb-fast"],
        "avif-quick" => &["exif", "decode", "src", "enc-quick"],
        "avif-default" => &["exif", "decode", "src", "enc-default"],
        _ => return None,
    })
}

fn median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    let n = s.len();
    if n % 2 == 1 {
        s[n / 2]
    } else {
        (s[n / 2 - 1] + s[n / 2]) / 2.0
    }
}

fn cpu_model() -> String {
    std::fs::read_to_string("/proc/cpuinfo")
        .ok()
        .and_then(|t| {
            t.lines()
                .find(|l| l.starts_with("model name"))
                .and_then(|l| l.split_once(':'))
                .map(|(_, m)| m.trim().to_string())
        })
        .unwrap_or_else(|| "unknown".to_string())
}

fn kind_of(b: &[u8]) -> Kind {
    if b.starts_with(&[0xFF, 0xD8]) {
        Kind::Jpeg
    } else {
        Kind::Heic
    }
}

fn run_time(file: &str, reps: &str, label: &str) -> Result<(), String> {
    let reps = reps
        .parse::<usize>()
        .ok()
        .filter(|&r| r >= 1)
        .ok_or("args")?;
    let b = std::fs::read(file).map_err(|_| "read")?;
    let kind = kind_of(&b);
    let mut times: Vec<Vec<f64>> = vec![Vec::new(); PASS1.len() + PASS2.len()];
    let mut totals = Vec::new();
    let (mut dims, mut tdims, mut sizes) = ((0, 0), (0, 0), [0usize; 3]);
    for _ in 0..reps {
        let mut total = 0.0;
        let mut k = 0;
        for (pass, names) in [&PASS1[..], &PASS2[..]].into_iter().enumerate() {
            let mut st = St::default();
            for &name in names {
                let t = Instant::now();
                step(name, &mut st, &b, kind).ok_or(name)?;
                let d = t.elapsed().as_secs_f64();
                times[k].push(d);
                total += d;
                k += 1;
                match (pass, name) {
                    (0, "src") => dims = st.src.as_ref().map_or((0, 0), |s| (s.w, s.h)),
                    (0, "thumb") => tdims = st.thumb.as_ref().map_or((0, 0), |s| (s.w, s.h)),
                    (0, "avif-thumb") => sizes[0] = st.avif_len,
                    (0, "avif-quick") => sizes[1] = st.avif_len,
                    (1, "avif-default") => sizes[2] = st.avif_len,
                    _ => {}
                }
            }
        }
        totals.push(total);
    }
    let job = median(&totals);
    println!("input: {label}");
    println!(
        "image: {}x{} (thumb {}x{})",
        dims.0, dims.1, tdims.0, tdims.1
    );
    println!("cpu: {}", cpu_model());
    println!("reps: {reps}, 1 thread");
    println!();
    println!("| stage | pass | median s | share of job % |");
    println!("|---|---|---|---|");
    let mut k = 0;
    for (pass, names) in [&PASS1[..], &PASS2[..]].into_iter().enumerate() {
        for name in names {
            let m = median(&times[k]);
            println!(
                "| {name} | {} | {m:.4} | {:.1} |",
                pass + 1,
                m / job * 100.0
            );
            k += 1;
        }
    }
    println!("| total | 1+2 | {job:.4} | 100.0 |");
    println!();
    println!(
        "output bytes: avif-thumb {}, avif-quick {}, avif-default {}",
        sizes[0], sizes[1], sizes[2]
    );
    Ok(())
}

/// The fifos of `perf record --control=fifo:ctl,ack`.
struct Perf {
    ctl: std::fs::File,
    ack: BufReader<std::fs::File>,
}

impl Perf {
    fn open() -> Result<Option<Perf>, String> {
        let (Ok(c), Ok(a)) = (
            std::env::var("PERF_CTL_FIFO"),
            std::env::var("PERF_ACK_FIFO"),
        ) else {
            return Ok(None);
        };
        let ctl = OpenOptions::new().write(true).open(c).map_err(|_| "perf")?;
        let ack = OpenOptions::new().read(true).open(a).map_err(|_| "perf")?;
        Ok(Some(Perf {
            ctl,
            ack: BufReader::new(ack),
        }))
    }

    fn send(&mut self, cmd: &str) -> Result<(), String> {
        self.ctl.write_all(cmd.as_bytes()).map_err(|_| "perf")?;
        let mut line = String::new();
        self.ack.read_line(&mut line).map_err(|_| "perf")?;
        if line.trim_matches(|c: char| c == '\0' || c.is_whitespace()) == "ack" {
            Ok(())
        } else {
            Err("perf".to_string())
        }
    }
}

fn run_stage(name: &str, file: &str, secs: &str) -> Result<(), String> {
    let pre = prereqs(name).ok_or("args")?;
    let min = secs.parse::<f64>().map_err(|_| "args")?;
    let b = std::fs::read(file).map_err(|_| "read")?;
    let kind = kind_of(&b);
    let mut st = St::default();
    for &p in pre {
        step(p, &mut st, &b, kind).ok_or(p)?;
    }
    let mut perf = Perf::open()?;
    if let Some(p) = perf.as_mut() {
        p.send("enable\n")?;
    }
    let start = Instant::now();
    let mut n = 0u32;
    loop {
        step(name, &mut st, &b, kind).ok_or(name)?;
        n += 1;
        if start.elapsed().as_secs_f64() >= min {
            break;
        }
    }
    let per = start.elapsed().as_secs_f64() / f64::from(n);
    if let Some(p) = perf.as_mut() {
        p.send("disable\n")?;
    }
    println!("stage {name}: {n} iterations, {per:.4} s per iteration");
    Ok(())
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let r = match (a.get(1).map(String::as_str), a.len()) {
        (Some("time"), 5) => run_time(&a[2], &a[3], &a[4]),
        (Some("stage"), 5) => run_stage(&a[2], &a[3], &a[4]),
        _ => {
            eprintln!(
                "usage: photopath time <file> <reps> <label> | stage <name> <file> <min_seconds>"
            );
            std::process::exit(2);
        }
    };
    if let Err(stage) = r {
        println!("error in {stage}");
        std::process::exit(1);
    }
}
