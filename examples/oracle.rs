//! Decodes every AV1 file in a directory and writes the results next to each other, for
//! comparing with other decoders.
//!
//! ```text
//! oracle [--info] [--null] [--threads N] [--no-filmgrain] [--op N] [--all-layers] [--transforms] <in-dir> <out-dir>
//! ```
//!
//! Inputs (sorted by name): `.ivf` (each IVF frame is one temporal unit), `.obu`, `.av1` and
//! `.bin` (low-overhead OBU stream), `.annexb` (Annex B), `.avif` (see below). Other files are
//! skipped. For each
//! `<stem>` the output directory gets:
//!
//! - `<stem>.yuv`: every output frame, planes Y, U, V one after the other, visible size only;
//!   8-bit samples as bytes, deeper samples as little-endian `u16` (the layout of `dav1d -o
//!   x.yuv`); monochrome writes Y only.
//! - `<stem>.frames`: one line per output frame, `W H bitdepth layout` (`420`, `422`, `444`,
//!   `400`).
//! - `<stem>.err`: only when the decode stopped on an error: the `Error::class()` token (the
//!   frames before the error are still written; `inter` is the expected stop of a stream with
//!   inter frames).
//!
//! An `.avif` input goes through `av1::decode_avif`: `<stem>.yuv` is the primary image (grid
//! assembled and cropped; transforms are not applied unless `--transforms` is given), `<stem>.frames` has its one line, and
//! `<stem>.alpha.yuv` the alpha image when there is one. `--info` does not apply to `.avif`.
//! With `--transforms` (`Options::apply_transforms`) `clap`, `irot` and `imir` are applied, and
//! `<stem>.tr` has the number of transform properties of the primary image; when that one
//! property is a `clap` of a coded (not derived) image, `<stem>.crop` has its rectangle on the
//! raw image, `x y w h`.
//!
//! With `--null` the samples are decoded but no `.yuv` is written (the bench and profile runs).
//!
//! Built with the hidden feature `unstable-inter` (CI only, docs/parity.md), a stream decode also
//! writes `<stem>.exits`: `tiles failed`, the tiles of the frames it decoded and how many of them
//! failed the padding check of the symbol decoder's exit process (spec 8.2.4). It decodes the inter
//! frames of profile 0 (a frame with a tool of a later step stops the decode with `inter`), and
//! `<stem>.census` has one line per decoded frame, in decode order: its tiles and the inter tools
//! its blocks used, `tiles tools` (tools separated by commas, or `-`; docs/inter-decode.md,
//! section 4). With `--syntax` (that build only) the blocks with such a tool are predicted
//! mid-grey instead and every frame decodes (the syntax pass, docs/parity.md).
//!
//! With `--info` the decode is replaced by `av1::HeaderReader`, which reads a stream to its end,
//! inter frames included. `<stem>.info` has one line per frame: `type show W H frameW bitdepth
//! layout existing unit` (`show` is 1 when the frame is output, `existing` for a
//! `show_existing_frame`, `unit` is the number of the temporal unit). `<stem>.seq` has the
//! `seq_profile` and the `operating_point_idc[0]` of the first sequence header.
//!
//! Exit status: 0 when every file was processed (whatever the decode result), 2 on a usage or
//! I/O error.

use av1::{
    Decoder, Error, Format, Frame, HeaderReader, Limits, Options, PlaneData, decode_avif,
    split_temporal_units,
};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::AtomicBool;

struct Args {
    info: bool,
    null: bool,
    threads: Option<usize>,
    film_grain: bool,
    operating_point: usize,
    all_layers: bool,
    transforms: bool,
    #[cfg(feature = "unstable-inter")]
    syntax: bool,
    in_dir: PathBuf,
    out_dir: PathBuf,
}

#[derive(Clone, Copy)]
enum Kind {
    Ivf,
    Obu(Format),
    Avif,
}

fn parse_args() -> Result<Args, String> {
    let mut args = Args {
        info: false,
        null: false,
        threads: None,
        film_grain: true,
        operating_point: 0,
        all_layers: false,
        transforms: false,
        #[cfg(feature = "unstable-inter")]
        syntax: false,
        in_dir: PathBuf::new(),
        out_dir: PathBuf::new(),
    };
    let mut dirs = Vec::new();
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        let mut number = |name: &str| -> Result<usize, String> {
            it.next()
                .and_then(|v| v.parse().ok())
                .ok_or_else(|| format!("{name} needs a number"))
        };
        match a.as_str() {
            "--info" => args.info = true,
            "--null" => args.null = true,
            "--no-filmgrain" => args.film_grain = false,
            "--all-layers" => args.all_layers = true,
            "--transforms" => args.transforms = true,
            #[cfg(feature = "unstable-inter")]
            "--syntax" => args.syntax = true,
            "--threads" => args.threads = Some(number("--threads")?),
            "--op" => args.operating_point = number("--op")?,
            s if s.starts_with("--") => return Err(format!("unknown option {s}")),
            _ => dirs.push(PathBuf::from(a)),
        }
    }
    let [in_dir, out_dir] =
        <[PathBuf; 2]>::try_from(dirs).map_err(|_| "expected <in-dir> <out-dir>".to_string())?;
    args.in_dir = in_dir;
    args.out_dir = out_dir;
    Ok(args)
}

fn kind_of(path: &Path) -> Option<Kind> {
    match path.extension()?.to_str()? {
        "ivf" => Some(Kind::Ivf),
        "obu" | "av1" | "bin" => Some(Kind::Obu(Format::Section5)),
        "annexb" => Some(Kind::Obu(Format::AnnexB)),
        "avif" => Some(Kind::Avif),
        _ => None,
    }
}

/// The payload of each IVF frame: a 32 byte file header ("DKIF"), then per frame a 12 byte
/// header (u32 size, u64 pts, little-endian) and the data.
fn ivf_frames(data: &[u8]) -> Result<Vec<&[u8]>, Error> {
    if data.len() < 32 || &data[..4] != b"DKIF" {
        return Err(Error::Invalid("not an IVF file"));
    }
    let header_len = usize::from(u16::from_le_bytes([data[6], data[7]]));
    let mut pos = header_len.max(32);
    let mut frames = Vec::new();
    while pos < data.len() {
        let size = data
            .get(pos..pos + 4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize)
            .ok_or(Error::Truncated)?;
        pos += 12;
        let end = pos.checked_add(size).ok_or(Error::Truncated)?;
        frames.push(data.get(pos..end).ok_or(Error::Truncated)?);
        pos = end;
    }
    Ok(frames)
}

fn layout(mono: bool, ssx: bool, ssy: bool) -> &'static str {
    match (mono, ssx, ssy) {
        (true, _, _) => "400",
        (false, true, true) => "420",
        (false, true, false) => "422",
        (false, false, false) => "444",
        (false, false, true) => "440",
    }
}

fn append_planes(yuv: &mut Vec<u8>, f: &Frame) {
    for p in &f.planes {
        match &p.data {
            PlaneData::U8(v) => yuv.extend_from_slice(v),
            PlaneData::U16(v) => yuv.extend(v.iter().flat_map(|s| s.to_le_bytes())),
        }
    }
}

/// `<stem>.<ext>`. Not `Path::with_extension`, which would replace a dot part of the stem
/// (`fox.yuv420` or `x.item1`).
fn out(stem: &Path, ext: &str) -> PathBuf {
    let mut s = stem.as_os_str().to_owned();
    s.push(".");
    s.push(ext);
    PathBuf::from(s)
}

fn write_frames(frames: &[Frame], stem: &Path, null: bool) -> std::io::Result<()> {
    let mut yuv = Vec::new();
    let mut lines = String::new();
    for f in frames {
        if !null {
            append_planes(&mut yuv, f);
        }
        let l = layout(f.mono_chrome, f.subsampling_x, f.subsampling_y);
        let _ = writeln!(lines, "{} {} {} {}", f.width, f.height, f.bit_depth, l);
    }
    if !null {
        fs::write(out(stem, "yuv"), yuv)?;
    }
    fs::write(out(stem, "frames"), lines)
}

fn write_err(stem: &Path, e: &Error) -> std::io::Result<()> {
    fs::write(out(stem, "why"), e.to_string())?;
    fs::write(out(stem, "err"), e.class())
}

/// Decodes or probes one file; only I/O errors are returned, decode errors go to `.err`.
fn run_file(
    path: &Path,
    kind: Kind,
    args: &Args,
    limits: &Limits,
    out_dir: &Path,
) -> std::io::Result<()> {
    let data = fs::read(path)?;
    let Some(name) = path.file_stem() else {
        return Ok(());
    };
    let stem = out_dir.join(name);
    if let Kind::Avif = kind {
        let options = Options {
            operating_point: args.operating_point,
            all_layers: args.all_layers,
            apply_transforms: args.transforms,
            film_grain: args.film_grain,
            ..Options::default()
        };
        return match decode_avif(&data, &options, limits, &AtomicBool::new(false)) {
            Ok(avif) => {
                write_frames(std::slice::from_ref(&avif.image), &stem, args.null)?;
                if args.transforms {
                    fs::write(out(&stem, "tr"), avif.transforms.len().to_string())?;
                    // A crop alone on a coded image: its rectangle on the raw image, so the gate
                    // can check the output against the raw decode sample by sample. A grid tile
                    // or an identity input can carry transforms of its own that the raw decode
                    // does not apply, so derived images get no rectangle.
                    let coded = av1::isobmff::parse(
                        &data,
                        &av1::isobmff::Limits::default(),
                        &AtomicBool::new(false),
                    )
                    .and_then(|h| h.primary_image())
                    .is_ok_and(|p| matches!(p.kind, av1::isobmff::ImageKind::Coded { .. }));
                    if let ([av1::isobmff::Transform::Clap(c)], true) =
                        (avif.transforms.as_slice(), coded)
                    {
                        let raw = Options {
                            apply_transforms: false,
                            ..options.clone()
                        };
                        if let Ok(r) = decode_avif(&data, &raw, limits, &AtomicBool::new(false))
                            && let Some(rect) = c.crop_rounded(r.image.width, r.image.height)
                        {
                            let line =
                                format!("{} {} {} {}", rect.x, rect.y, rect.width, rect.height);
                            fs::write(out(&stem, "crop"), line)?;
                        }
                    }
                }
                if let Some(alpha) = avif.alpha.as_ref().filter(|_| !args.null) {
                    let mut yuv = Vec::new();
                    append_planes(&mut yuv, alpha);
                    fs::write(out(&stem, "alpha.yuv"), yuv)?;
                }
                Ok(())
            }
            Err(e) => {
                write_frames(&[], &stem, args.null)?;
                write_err(&stem, &e)
            }
        };
    }
    let units: Result<(Format, Vec<&[u8]>), Error> = match kind {
        Kind::Ivf => ivf_frames(&data).map(|u| (Format::Section5, u)),
        Kind::Obu(format) => split_temporal_units(&data, format, limits).map(|u| (format, u)),
        Kind::Avif => return Ok(()),
    };
    let (format, units) = match units {
        Ok(u) => u,
        Err(e) => {
            if args.info {
                fs::write(out(&stem, "info"), "")?;
            } else {
                write_frames(&[], &stem, args.null)?;
            }
            return write_err(&stem, &e);
        }
    };
    if args.info {
        // An IVF frame may hold one layer of a temporal unit: joined, the frames are a
        // low-overhead stream, split again at its temporal delimiters.
        let joined: Vec<u8>;
        let units = match kind {
            Kind::Ivf => {
                joined = units.concat();
                split_temporal_units(&joined, format, limits)
            }
            Kind::Obu(_) | Kind::Avif => Ok(units),
        };
        let (units, mut stopped) = match units {
            Ok(u) => (u, None),
            Err(e) => (Vec::new(), Some(e)),
        };
        let mut reader = HeaderReader::new(limits);
        let mut text = String::new();
        let mut seq = None;
        for (n, unit) in units.iter().enumerate() {
            let facts = match reader.read_unit(unit, format, &AtomicBool::new(false)) {
                Ok(u) => u,
                Err(e) => {
                    stopped = Some(e);
                    break;
                }
            };
            for f in facts.frames.iter().map(|f| &f.info) {
                let show = u8::from(f.show_frame || f.show_existing_frame);
                let existing = u8::from(f.show_existing_frame);
                let l = layout(f.mono_chrome, f.subsampling_x, f.subsampling_y);
                let _ = writeln!(
                    text,
                    "{} {show} {} {} {} {} {l} {existing} {n}",
                    f.frame_type, f.width, f.height, f.frame_width, f.bit_depth
                );
            }
            seq = seq.or(facts.sequence);
        }
        fs::write(out(&stem, "info"), text)?;
        if let Some(s) = seq {
            let line = format!("{} {:#x}", s.seq_profile, s.operating_point_idc[0]);
            fs::write(out(&stem, "seq"), line)?;
        }
        return match stopped {
            Some(e) => write_err(&stem, &e),
            None => Ok(()),
        };
    }
    let options = Options {
        operating_point: args.operating_point,
        all_layers: args.all_layers,
        film_grain: args.film_grain,
        ..Options::default()
    };
    let cancel = AtomicBool::new(false);
    let mut decoder = Decoder::new(options, *limits);
    #[cfg(feature = "unstable-inter")]
    {
        decoder.set_syntax_pass(args.syntax);
    }
    let mut frames = Vec::new();
    let mut stopped = None;
    #[cfg(feature = "unstable-inter")]
    let mut census = String::new();
    // Groups of `max_threads` units: the frames of a group decode in parallel, and the output of
    // a group stays booked only until the group is done.
    for group in units.chunks(limits.max_threads.max(1)) {
        let decoded = decoder.decode_temporal_units(group, format, &cancel);
        #[cfg(feature = "unstable-inter")]
        for line in decoder.take_census() {
            let _ = writeln!(census, "{line}");
        }
        match decoded {
            Ok(f) => frames.extend(f),
            Err(e) => {
                frames.extend(decoder.take_frames());
                stopped = Some(e);
                break;
            }
        }
    }
    write_frames(&frames, &stem, args.null)?;
    #[cfg(feature = "unstable-inter")]
    {
        let (tiles, failed) = decoder.tile_exits();
        fs::write(out(&stem, "exits"), format!("{tiles} {failed}\n"))?;
        fs::write(out(&stem, "census"), census)?;
    }
    match stopped {
        Some(e) => write_err(&stem, &e),
        None => Ok(()),
    }
}

fn run(args: &Args) -> std::io::Result<()> {
    let mut limits = Limits::default();
    if let Some(n) = args.threads {
        limits.max_threads = n;
    }
    fs::create_dir_all(&args.out_dir)?;
    let mut files: Vec<PathBuf> = fs::read_dir(&args.in_dir)?
        .map(|e| e.map(|e| e.path()))
        .collect::<Result<_, _>>()?;
    files.sort();
    for path in files {
        if let Some(kind) = kind_of(&path) {
            run_file(&path, kind, args, &limits, &args.out_dir)?;
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    let args = match parse_args() {
        Ok(a) => a,
        Err(msg) => {
            eprintln!("oracle: {msg}");
            eprintln!(
                "usage: oracle [--info] [--null] [--threads N] [--no-filmgrain] [--op N] [--all-layers] [--transforms] <in-dir> <out-dir>"
            );
            return ExitCode::from(2);
        }
    };
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("oracle: {e}");
            ExitCode::from(2)
        }
    }
}
