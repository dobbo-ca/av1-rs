//! The encoder speed bench (CI only, never part of the library; `tests/parity/bench.sh enc`,
//! docs/benchmarks.md). Standard library only.
//!
//! ```text
//! encbench <y4m-dir> <slow|default|quick|fast> <threads> [<obu-dir>]
//! encbench video <clip.y4m> <threads> [slow|quick|fast]
//! encbench video <clip.y4m> <threads> <prune spec>...
//! ```
//!
//! Encodes every `.y4m` file of `<y4m-dir>` (one frame, 8-bit 4:2:0, as `encq toyuv` writes
//! them from the 8-bit corpus photographs), then a synthetic 4000x3000 (12 MP) 8-bit 4:2:0
//! photo-like image, once each, with the default options at the given speed and
//! `Limits::max_threads` = `<threads>`. The time is the wall time of the `encode` call
//! (`std::time::Instant`), not the file read. Every photograph must have 11 to 13 million
//! pixels, and there must be at least 5 of them, or nothing is encoded. At `slow` only the
//! first 3 photographs (by name) are encoded, then the synthetic image: the 1-thread job
//! would not finish all of them inside its time limit.
//!
//! Prints one line per image, `photo <name> <pixels> <seconds> <MP/s> <bytes>` (the synthetic
//! image as `synthetic`), then `median <photos> <seconds> <MP/s>`: the median over the
//! encoded photographs of the seconds and of the MP/s, each nearest-rank (the
//! `ceil(n / 2)`-th lowest).
//! With `<obu-dir>`, each photograph's output goes to `<obu-dir>/<name>.obu`.
//! Exit status 1 on a bad photograph, fewer than 5, or a failed encode; 2 on bad arguments.
//!
//! `video` (feature `unstable-video`; the video bench of docs/inter-encoder.md 6.2) codes every
//! frame of a 4:2:0 Y4M clip (`C420` or `C420p10`, as `encq vy4m` writes it; 30 fps) with
//! `VideoEncoder` at the speed named by the optional last argument (`slow`, `quick` or `fast`;
//! without it, that of `ENCBENCH_SPEED`, `Speed::Default` when unset, empty or `default`;
//! another value exits with 2; a lone `default` argument is the prune spec of the ablation
//! below), the default quality and `key_interval` 60, with
//! `Limits::max_threads` = `<threads>`, timing each `encode` call and the final `flush` (a call
//! returns no unit, one or two: its time counts as key if any unit is key, else as inter, and
//! the units count per kind). It prints
//! `vframe <t> <key|inter> <seconds> <bytes>` per call (`t` of the flush is the number of
//! frames), then
//! `video <w>x<h> <bit_depth> <frames> <seconds> <key frames> <seconds per key frame>
//! <inter frames> <seconds per inter frame> <bytes> <minutes per minute> <hash>` (one line;
//! minutes per minute is the encode time over the clip's duration, the hash the FNV-1a 64 of
//! the stream, all units in order, in hex), then `onetile <bytes>`: the same clip coded
//! again at one tile (`DebugHooks::tile_layout_log2`, untimed), or `onetile -` in a build
//! without the feature `fuzzing` or with `<threads>` other than 1.
//!
//! `video` with prune specs (feature `fuzzing` too; the ablation of docs/inter-encoder.md step
//! 5b): each spec is `default`, `<rules>`, `<rules>-<intra_margin>` or
//! `<rules>-<intra_margin>-<new_refs>` (`av1::fuzzing::prune_spec`; `default` is
//! `Prune::DEFAULT`, `523193-8-3`, `261049-8-3` without `TWOREFS`, `129977-8-3` without that and
//! `BESTSUB`, `64441-8-3` without those and
//! `SUBPEL5`, `31673-8-3` without those and `INTRAPARENT`, `15289-8-3` without those and
//! `REFRANK`, `7097-8-3` without those and `RECT16`, `3001-8-3` without those and `MFMV`,
//! `2489-8-3` without those and `CDFS` and `441-8-3` without those and the filters, whose
//! bounds a spec of rules alone takes, so `25` is `NEWREFS`, `COMPREFS`, `MODEL`, `CDFS`,
//! `FILTERS`, `MFMV`, `RECT16`, `REFRANK`, `INTRAPARENT`, `SUBPEL5`, `BESTSUB` and `TWOREFS` off),
//! the pruning rules
//! of one variant (`DebugHooks::prune`); the prefix `scalar:` also puts the variant's inter frames
//! on the scalar motion compensation and SATD (`DebugHooks::scalar_inter`; step 5c, the same bytes
//! as the spec without it); the prefix `flat:` (before `scalar:`) codes the variant with
//! `Hierarchy::FLAT` (depth 0), the others with the library's default hierarchy. Every variant
//! has its own `VideoEncoder` with the options above, at the speed of `ENCBENCH_SPEED` (no
//! speed argument here); each frame is read once and coded by
//! every variant in argument order, so all variants run in one process on one runner. The time
//! is that of each `encode_video_units_debug` call (which also copies out the reconstruction),
//! the flush of each variant after the last frame included, counted as in the bench above. It
//! prints `vframe <spec> <t> <key|inter> <seconds> <bytes>` per call and variant, then per variant
//! in argument order `variant <spec> <frames> <seconds> <key frames> <seconds per key frame>
//! <inter frames> <seconds per inter frame> <bytes> <minutes per minute> <hash> <last> <last2>
//! <last3> <golden> <single> <compound> <skip_mode> <blocks> <eighttap> <smooth> <sharp>
//! <mfmv_frames> <mfmv_blocks>` (the
//! hash as above, so that variants and SIMD tiers compare across jobs; then the sub-pixel
//! motion searches per reference, LAST, LAST2, LAST3 and GOLDEN, of `DebugHooks::subpel_counts`;
//! then the candidates of the inter search, single reference, compound and skip mode, and the
//! blocks searched, of `DebugHooks::cand_counts`, step 7; then the blocks coded with each
//! interpolation filter, `DebugHooks::filter_counts`, step 10, all 0 without `Prune::FILTERS`;
//! then the frames coded with `use_ref_frame_mvs` and the blocks whose stack the projection
//! changed, `DebugHooks::mfmv_counts`, step 10 (b), both 0 without `Prune::MFMV`;
//! `tests/parity/bench.sh` does not show the last five); no one-tile encode. More lines
//! follow each `variant` line: `pcount <spec>` and 110 counts (the squares searched and the
//! blocks coded for partitions other than split, each for sides 64, 32, 16, 8 and 4, then the
//! trials and the winners of each of the 10 partitions for each side, every frame,
//! `DebugHooks::part_counts`), `rect <spec> <tested> <horz skipped> <horz won of them> <vert
//! skipped> <vert won of them>` (the 16x16 squares of the `Prune::RECT16` test, with the bit off
//! the winners the rule would lose, `DebugHooks::rect_counts`), `rank <spec> <tested> <taken
//! out but kept> <taken out but first> <dropped won>` (the blocks of the `Prune::REFRANK` test,
//! with the bit off the blocks the rule would change; then the blocks searched whose inter winner is a single
//! reference `Prune::TWOREFS` drops at `Fast`, `DebugHooks::rank_counts`), `tdepth <spec>` and 48
//! values (the 64x64 and 32x32 squares of the inter frames by the largest block side the
//! previous frame had there, 64, 32, 16 and at most 8: squares, won by `PARTITION_NONE`, won by
//! a rectangle, `PARTITION_NONE` ended the search, then the seconds of the `PARTITION_NONE`
//! trials and of the rectangle trials, six values for each of the 8 buckets,
//! `DebugHooks::tdepth_counts`), `tcut <spec>` and 14 counts (by the frame's change class 0 to
//! 6: the squares where the previous frame's side is at most half, and of them where
//! `PARTITION_NONE` won, `DebugHooks::tdepth_cut`), `iparent <spec> <eligible> <intra won>
//! <intra searched>` (the blocks of the intra search of the inter frames whose square's
//! `PARTITION_NONE` block is inter with an inter cost below 2048 thousandths of a bit per luma
//! sample and no intra block above or left, of them those where the
//! intra cost is not above the inter cost, and all the blocks of the intra search,
//! `DebugHooks::iparent_counts`; with `INTRAPARENT` on the first are not searched, so the
//! second is 0 and they add no time to the eligible-intra `ptime` slot),
//! `trials <spec> <trials> <coded> <settled> <shared> <blocks>
//! <1> <2> <3-4> <5-8> <9-16> <over 16>` (the residual
//! trials of the inter search, `DebugHooks::trial_counts`: trials run, of them with a residual
//! coded and with skip settled, candidates that took another's trial, blocks searched, then
//! the blocks by trials per block) and `ptime <spec>` and 65 times (the seconds of the
//! partition search, printed only with ENCBENCH_PTIME set: by block side, children included,
//! the coding of the blocks of the partitions other than split by their parent square's side,
//! the trials of each of the 10 partitions for each side, then the integer motion search on
//! `LAST_FRAME` and on the other references, the intra search of the blocks of the inter
//! frames, of that the blocks counted as eligible in `iparent`, and the sub-pixel search,
//! `DebugHooks::part_ns`). A bad spec, or a build without `fuzzing`, is an error (exit status
//! 1). The `Prune::MFMV` bit (4096) of a spec is
//! that of the variant's stream, which is built from the spec's hooks.

use av1::{ColorInfo, EncodeOptions, Image, Layout, Limits, Speed, encode};
use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

/// The colour description of `encq`'s encodes: BT.709 primaries, sRGB transfer, BT.601
/// matrix, full range.
const COLOR: ColorInfo = ColorInfo {
    color_primaries: 1,
    transfer_characteristics: 13,
    matrix_coefficients: 6,
    color_range: true,
    chroma_sample_position: 0,
};

/// The photographs of the bench: 11 to 13 million pixels.
const PIXELS: std::ops::RangeInclusive<usize> = 11_000_000..=13_000_000;
const MIN_PHOTOS: usize = 5;
/// The photographs encoded at `slow` (the first by name), so the 1-thread job stays inside
/// its time limit on the slower hosted runners.
const SLOW_PHOTOS: usize = 3;

/// An 8-bit 4:2:0 picture, planes packed (stride = width).
struct Yuv {
    w: usize,
    h: usize,
    planes: [Vec<u16>; 3],
}

impl Yuv {
    fn image(&self) -> Result<Image<'_>, String> {
        let cw = self.w.div_ceil(2);
        Ok(Image {
            width: u32::try_from(self.w).map_err(|e| e.to_string())?,
            height: u32::try_from(self.h).map_err(|e| e.to_string())?,
            bit_depth: 8,
            layout: Layout::Yuv420,
            planes: [&self.planes[0], &self.planes[1], &self.planes[2]],
            strides: [self.w, cw, cw],
            color: COLOR,
        })
    }
}

/// The width, height and colour space (the `C` tag) of a Y4M header line.
fn y4m_header(header: &str) -> Result<(usize, usize, &str), String> {
    let (mut w, mut h, mut c) = (0usize, 0usize, "");
    for t in header.split(' ').skip(1) {
        let (k, v) = t.split_at_checked(1).unwrap_or(("", ""));
        match k {
            "W" => w = v.parse().map_err(|_| format!("width {v}"))?,
            "H" => h = v.parse().map_err(|_| format!("height {v}"))?,
            "C" => c = v,
            _ => {}
        }
    }
    Ok((w, h, c))
}

/// The first frame of a Y4M file with `C420` (8-bit 4:2:0).
fn read_y4m(path: &Path) -> Result<Yuv, String> {
    let data = std::fs::read(path).map_err(|e| e.to_string())?;
    let end = data
        .iter()
        .position(|&b| b == b'\n')
        .ok_or("no header line")?;
    let header = std::str::from_utf8(&data[..end]).map_err(|e| e.to_string())?;
    let (w, h, c) = y4m_header(header)?;
    if c != "420" {
        return Err(format!("colour space '{c}', want C420 (8-bit 4:2:0)"));
    }
    let frame = data[end + 1..]
        .strip_prefix(b"FRAME\n")
        .ok_or("no FRAME line")?;
    let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
    let (ny, nc) = (w.checked_mul(h).ok_or("size")?, cw * ch);
    if w == 0 || h == 0 || frame.len() < ny + 2 * nc {
        return Err(format!("{w}x{h}: frame too short ({} bytes)", frame.len()));
    }
    let plane =
        |a: usize, n: usize| -> Vec<u16> { frame[a..a + n].iter().map(|&b| b.into()).collect() };
    Ok(Yuv {
        w,
        h,
        planes: [plane(0, ny), plane(ny, nc), plane(ny + nc, nc)],
    })
}

/// A 4000x3000 photo-like picture (the `photo` images of tests/encode.rs: diagonal ramps with
/// noise), fixed seed.
fn synthetic() -> Yuv {
    let (w, h) = (4000, 3000);
    let mut x = 0x5eed_u64 | 1;
    let mut plane = |p: usize, pw: usize, ph: usize| -> Vec<u16> {
        (0..pw * ph)
            .map(|i| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                let noise = (x % 17) as i64 - 8;
                let (px, py) = (i % pw, i / pw);
                let v = 40 + ((px + py / 2) % 160) as i64 * (p as i64 + 1) / 2 + noise;
                v.clamp(0, 255) as u16
            })
            .collect()
    };
    let planes = [
        plane(0, w, h),
        plane(1, w / 2, h / 2),
        plane(2, w / 2, h / 2),
    ];
    Yuv { w, h, planes }
}

/// Encodes `yuv` and prints its line; returns the seconds, the MP/s and the output.
fn bench(
    kind: &str,
    name: &str,
    yuv: &Yuv,
    opts: &EncodeOptions,
    limits: &Limits,
) -> Result<(f64, f64, Vec<u8>), String> {
    let img = yuv.image()?;
    let t0 = Instant::now();
    let enc = encode(&img, opts, limits, &AtomicBool::new(false))
        .map_err(|e| format!("{name}: encode failed: {e:?}"))?;
    let s = t0.elapsed().as_secs_f64();
    let px = yuv.w * yuv.h;
    let rate = px as f64 / 1e6 / s;
    println!("{kind} {name} {px} {s:.3} {rate:.4} {}", enc.obus.len());
    Ok((s, rate, enc.obus))
}

/// The nearest-rank median: the `ceil(n / 2)`-th lowest.
fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v.get(v.len().saturating_sub(1) / 2).copied().unwrap_or(0.0)
}

fn run(dir: &str, speed: &str, threads: &str, out: Option<&str>) -> Result<(), String> {
    let (speed, timed) = match speed {
        "slow" => (Speed::Slow, SLOW_PHOTOS),
        "default" => (Speed::Default, usize::MAX),
        "quick" => (Speed::Quick, usize::MAX),
        "fast" => (Speed::Fast, usize::MAX),
        _ => return Err(format!("speed {speed}: slow, default, quick or fast")),
    };
    let threads: usize = threads.parse().map_err(|_| format!("threads {threads}"))?;
    let mut paths: Vec<_> = std::fs::read_dir(dir)
        .map_err(|e| format!("{dir}: {e}"))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "y4m"))
        .collect();
    paths.sort();
    let mut photos = Vec::new();
    for p in &paths {
        let yuv = read_y4m(p).map_err(|e| format!("{}: {e}", p.display()))?;
        if !PIXELS.contains(&(yuv.w * yuv.h)) {
            return Err(format!(
                "{}: {}x{}, not 11 to 13 million pixels",
                p.display(),
                yuv.w,
                yuv.h
            ));
        }
        let name = p.file_stem().unwrap_or_default().to_string_lossy();
        photos.push((name.into_owned(), yuv));
    }
    // ENCBENCH_ONE (set): one photograph and no synthetic image, for the A/B run of
    // tests/parity/bench.sh, which times each photograph on its own.
    let one = std::env::var_os("ENCBENCH_ONE").is_some();
    let min = if one { 1 } else { MIN_PHOTOS };
    if photos.len() < min {
        return Err(format!(
            "{} photographs of 11 to 13 MP in {dir}, need at least {min}",
            photos.len()
        ));
    }
    let opts = EncodeOptions {
        speed,
        ..EncodeOptions::default()
    };
    let limits = Limits {
        max_threads: threads,
        ..Limits::default()
    };
    let (mut secs, mut rates) = (Vec::new(), Vec::new());
    for (name, yuv) in photos.iter().take(timed) {
        let (s, rate, obus) = bench("photo", name, yuv, &opts, &limits)?;
        if let Some(out) = out {
            std::fs::write(Path::new(out).join(format!("{name}.obu")), obus)
                .map_err(|e| format!("{out}: {e}"))?;
        }
        secs.push(s);
        rates.push(rate);
    }
    if !one {
        bench(
            "synthetic",
            "synthetic-4000x3000",
            &synthetic(),
            &opts,
            &limits,
        )?;
    }
    println!(
        "median {} {:.3} {:.4}",
        secs.len(),
        median(secs),
        median(rates)
    );
    Ok(())
}

/// `encbench video <clip.y4m> <threads>` (feature `unstable-video`): the video bench of
/// docs/inter-encoder.md 6.2.
#[cfg(feature = "unstable-video")]
mod video {
    use av1::{
        EncodeOptions, Image, Layout, Limits, Speed, VideoEncoder, VideoFormat, VideoFrame,
        VideoOptions, VideoTiming,
    };
    use std::fs::File;
    use std::io::{BufRead, BufReader, Read};
    use std::sync::atomic::AtomicBool;
    use std::time::Instant;

    #[cfg(feature = "fuzzing")]
    use av1::Hierarchy;
    #[cfg(feature = "fuzzing")]
    use av1::fuzzing::{
        DebugHooks, encode_video_units_debug, prune_spec, video_encoder_hierarchy_debug,
    };
    #[cfg(feature = "fuzzing")]
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::COLOR;

    /// The frame rate of the clip (`F30:1`, as `encq vy4m` writes it).
    const FPS: u32 = 30;

    /// The FNV-1a 64 offset basis, the start of [`fnv`].
    const FNV_START: u64 = 0xcbf2_9ce4_8422_2325;

    /// FNV-1a 64 of `b`, continued from `h`: over the units in order, the hash of the stream.
    fn fnv(mut h: u64, b: &[u8]) -> u64 {
        for &x in b {
            h = (h ^ u64::from(x)).wrapping_mul(0x0100_0000_01b3);
        }
        h
    }

    /// The planes of one frame: Y, U, V, packed (stride = width).
    type Planes = [Vec<u16>; 3];

    /// A Y4M clip, `C420` (8 bit) or `C420p10` (10 bit, little-endian), read one frame at a
    /// time: 2 s of 1080p 10-bit is about 370 MB.
    struct Clip {
        r: BufReader<File>,
        w: usize,
        h: usize,
        fmt: VideoFormat,
    }

    impl Clip {
        fn open(path: &str) -> Result<Clip, String> {
            let file = File::open(path).map_err(|e| format!("{path}: {e}"))?;
            let mut r = BufReader::new(file);
            let mut line = Vec::new();
            r.read_until(b'\n', &mut line).map_err(|e| e.to_string())?;
            let header = std::str::from_utf8(&line).map_err(|e| e.to_string())?;
            let (w, h, c) = super::y4m_header(header.trim_end())?;
            let bit_depth = match c {
                "420" => 8,
                "420p10" => 10,
                _ => return Err(format!("colour space '{c}', want C420 or C420p10")),
            };
            let fmt = VideoFormat {
                width: u32::try_from(w).map_err(|e| e.to_string())?,
                height: u32::try_from(h).map_err(|e| e.to_string())?,
                bit_depth,
                layout: Layout::Yuv420,
                color: COLOR,
            };
            Ok(Clip { r, w, h, fmt })
        }

        /// The next frame; `None` at the end of the file.
        fn frame(&mut self) -> Result<Option<Planes>, String> {
            let rest = self.r.fill_buf().map_err(|e| e.to_string())?;
            if rest.is_empty() {
                return Ok(None);
            }
            let mut tag = [0u8; 6];
            self.r.read_exact(&mut tag).map_err(|e| e.to_string())?;
            if tag != *b"FRAME\n" {
                return Err("no FRAME line".into());
            }
            let (cw, ch) = (self.w.div_ceil(2), self.h.div_ceil(2));
            let (ny, nc) = (self.w * self.h, cw * ch);
            Ok(Some([self.plane(ny)?, self.plane(nc)?, self.plane(nc)?]))
        }

        /// `n` samples: bytes at 8 bit, little-endian 16-bit words at 10.
        fn plane(&mut self, n: usize) -> Result<Vec<u16>, String> {
            let mut b = vec![0u8; n * usize::from(self.fmt.bit_depth).div_ceil(8)];
            self.r.read_exact(&mut b).map_err(|e| e.to_string())?;
            if self.fmt.bit_depth == 8 {
                return Ok(b.into_iter().map(u16::from).collect());
            }
            let (words, _) = b.as_chunks::<2>();
            Ok(words.iter().map(|&s| u16::from_le_bytes(s)).collect())
        }

        fn image<'p>(&self, p: &'p Planes) -> Image<'p> {
            let cw = self.w.div_ceil(2);
            Image {
                width: self.fmt.width,
                height: self.fmt.height,
                bit_depth: self.fmt.bit_depth,
                layout: self.fmt.layout,
                planes: [&p[0], &p[1], &p[2]],
                strides: [self.w, cw, cw],
                color: self.fmt.color,
            }
        }
    }

    /// The options of the bench: `speed`, the default quality, `key_interval` 60 (2 s at 30
    /// fps).
    fn options(speed: Speed) -> VideoOptions {
        VideoOptions {
            quality: EncodeOptions::default().quality,
            speed,
            timing: VideoTiming {
                timescale: FPS,
                min_gap: Some(1),
                max_frames_per_second: FPS,
            },
            key_interval: 60,
            rate_cap: None,
        }
    }

    /// Opens the clip, starts a `VideoEncoder` (`options`, the library's default hierarchy) with
    /// `limits` and calls `code` on each frame in order, with its index, then once with `None`
    /// (the flush, index = the number of frames); returns the number of frames and the format.
    fn each_frame(
        path: &str,
        speed: Speed,
        limits: &Limits,
        mut code: impl FnMut(usize, &mut VideoEncoder, Option<&VideoFrame<'_>>) -> Result<(), String>,
    ) -> Result<(usize, VideoFormat), String> {
        let mut clip = Clip::open(path)?;
        let mut e = VideoEncoder::new(&clip.fmt, &options(speed), limits)
            .map_err(|err| format!("VideoEncoder::new: {err:?}"))?;
        let mut t = 0;
        while let Some(planes) = clip.frame()? {
            let frame = VideoFrame {
                image: clip.image(&planes),
                pts: t as u64,
                force_key: false,
                metadata: &[],
            };
            code(t, &mut e, Some(&frame)).map_err(|m| format!("{path} frame {t}: {m}"))?;
            t += 1;
        }
        code(t, &mut e, None).map_err(|m| format!("{path} flush: {m}"))?;
        Ok((t, clip.fmt))
    }

    /// The speed of `ENCBENCH_SPEED`, for the video bench without a speed argument and for the
    /// ablation: `slow`, `quick` or `fast`; unset, empty or `default` is `Speed::Default`;
    /// anything else exits with 2.
    pub fn env_speed() -> Speed {
        match std::env::var("ENCBENCH_SPEED").as_deref() {
            Err(_) | Ok("" | "default") => Speed::Default,
            Ok("slow") => Speed::Slow,
            Ok("quick") => Speed::Quick,
            Ok("fast") => Speed::Fast,
            Ok(s) => {
                eprintln!("encbench: ENCBENCH_SPEED {s}: slow, default, quick or fast");
                std::process::exit(2);
            }
        }
    }

    /// Encodes the clip, timing each `encode` call and the final `flush`, prints the lines of
    /// the doc comment at the top, then (feature `fuzzing`, 1 thread) encodes it again at one
    /// tile, untimed, for its bytes.
    pub fn run(path: &str, speed: Speed, threads: &str) -> Result<(), String> {
        let threads: usize = threads.parse().map_err(|_| format!("threads {threads}"))?;
        let limits = Limits {
            max_threads: threads,
            ..Limits::default()
        };
        let cancel = AtomicBool::new(false);
        let mut sum = Tally::new();
        let (frames, fmt) = each_frame(path, speed, &limits, |t, e, frame| {
            let t0 = Instant::now();
            let units = match frame {
                Some(f) => e.encode(f, &limits, &cancel),
                None => e.flush(&limits, &cancel),
            }
            .map_err(|err| format!("{err:?}"))?;
            let s = t0.elapsed().as_secs_f64();
            let (kind, n) = sum.add(s, &units);
            println!("vframe {t} {kind} {s:.3} {n}");
            Ok(())
        })?;
        if frames == 0 {
            return Err(format!("{path}: no frames"));
        }
        let mean = |(s, n): (f64, usize)| if n > 0 { s / n as f64 } else { 0.0 };
        let (key, inter) = (sum.key, sum.inter);
        let total = key.0 + inter.0;
        // Minutes of encode per minute of video: the encode time over the clip's duration.
        let per_min = total / (frames as f64 / f64::from(FPS));
        println!(
            "video {}x{} {} {frames} {total:.3} {} {:.3} {} {:.3} {} {per_min:.2} {:016x}",
            fmt.width,
            fmt.height,
            fmt.bit_depth,
            key.1,
            mean(key),
            inter.1,
            mean(inter),
            sum.bytes,
            sum.hash
        );
        // One tile uses one thread and the bytes do not depend on the thread count: only the
        // 1-thread run pays for the second encode.
        let one = if threads == 1 {
            one_tile(path, speed, &limits)?
        } else {
            "-".to_string()
        };
        println!("onetile {one}");
        Ok(())
    }

    /// The bytes of the clip coded at one tile (`DebugHooks::tile_layout_log2`).
    #[cfg(feature = "fuzzing")]
    fn one_tile(path: &str, speed: Speed, limits: &Limits) -> Result<String, String> {
        let hooks = DebugHooks {
            tile_layout_log2: Some((0, 0)),
            ..DebugHooks::default()
        };
        let cancel = AtomicBool::new(false);
        let mut bytes = 0_usize;
        each_frame(path, speed, limits, |_, e, frame| {
            let units = encode_video_units_debug(e, frame, limits, &cancel, &hooks)
                .map_err(|err| format!("one tile: {err:?}"))?;
            bytes += units.iter().map(|(u, _)| u.obus.len()).sum::<usize>();
            Ok(())
        })?;
        Ok(bytes.to_string())
    }

    /// `-`: only the `fuzzing` build can force the tile layout.
    #[cfg(not(feature = "fuzzing"))]
    fn one_tile(_: &str, _: Speed, _: &Limits) -> Result<String, String> {
        Ok("-".to_string())
    }

    /// The seconds and count of the key units and of the inter units, the bytes and the hash
    /// ([`fnv`]) of the bench or of one variant of `ablation`.
    #[derive(Default)]
    struct Tally {
        key: (f64, usize),
        inter: (f64, usize),
        bytes: usize,
        hash: u64,
    }

    impl Tally {
        fn new() -> Tally {
            Tally {
                hash: FNV_START,
                ..Tally::default()
            }
        }

        /// Adds one `encode` or `flush` call of `s` seconds that returned `units` (none, one or
        /// two): its time counts as key if any unit is key, else as inter; the units count per
        /// kind. Returns that kind and the call's bytes.
        fn add(&mut self, s: f64, units: &[av1::Unit]) -> (&'static str, usize) {
            let keys = units.iter().filter(|u| u.key).count();
            self.key.1 += keys;
            self.inter.1 += units.len() - keys;
            let kind = if keys > 0 {
                self.key.0 += s;
                "key"
            } else {
                self.inter.0 += s;
                "inter"
            };
            let n = units.iter().map(|u| u.obus.len()).sum();
            self.bytes += n;
            for u in units {
                self.hash = fnv(self.hash, &u.obus);
            }
            (kind, n)
        }
    }

    /// The ablation (`encbench video <clip> <threads> <spec>...`, feature `fuzzing`): one
    /// `VideoEncoder` (`options`) per prune spec (`av1::fuzzing::prune_spec`), fed in lockstep:
    /// each frame is read once and coded by every variant in argument order, so the runner's
    /// drift falls on all of them alike. Prints the lines of the doc comment at the top.
    #[cfg(feature = "fuzzing")]
    pub fn ablation(path: &str, threads: &str, specs: &[&str]) -> Result<(), String> {
        let threads: usize = threads.parse().map_err(|_| format!("threads {threads}"))?;
        let limits = Limits {
            max_threads: threads,
            ..Limits::default()
        };
        // The sub-pixel searches of each variant per reference (`DebugHooks::subpel_counts`).
        let counts: Vec<[AtomicU64; 4]> = specs.iter().map(|_| Default::default()).collect();
        // The candidates of each variant's inter search (`DebugHooks::cand_counts`).
        let cands: Vec<[AtomicU64; 4]> = specs.iter().map(|_| Default::default()).collect();
        // The blocks of each variant per interpolation filter (`DebugHooks::filter_counts`).
        let filters: Vec<[AtomicU64; 3]> = specs.iter().map(|_| Default::default()).collect();
        // The frames with `use_ref_frame_mvs` and the blocks it changed of each variant
        // (`DebugHooks::mfmv_counts`).
        let mfmvs: Vec<[AtomicU64; 2]> = specs.iter().map(|_| Default::default()).collect();
        // The residual trials and the partition search time of each variant
        // (`DebugHooks::trial_counts`, `DebugHooks::part_ns`).
        let trials: Vec<[AtomicU64; 11]> = specs.iter().map(|_| Default::default()).collect();
        // (`Default` covers arrays of at most 32.)
        let times: Vec<[AtomicU64; 65]> = specs
            .iter()
            .map(|_| std::array::from_fn(|_| AtomicU64::new(0)))
            .collect();
        // The work of each variant's partition search by depth (`DebugHooks::part_counts`).
        let parts: Vec<[AtomicU64; 110]> = specs
            .iter()
            .map(|_| std::array::from_fn(|_| AtomicU64::new(0)))
            .collect();
        // The squares of each variant's `Prune::RECT16` test (`DebugHooks::rect_counts`).
        let rects: Vec<[AtomicU64; 5]> = specs.iter().map(|_| Default::default()).collect();
        // The blocks of each variant's `Prune::REFRANK` test (`DebugHooks::rank_counts`).
        let ranks: Vec<[AtomicU64; 4]> = specs.iter().map(|_| Default::default()).collect();
        // The squares of each variant by the previous frame's block side there
        // (`DebugHooks::tdepth_counts`), by frame class (`DebugHooks::tdepth_cut`), and the
        // blocks of the intra search (`DebugHooks::iparent_counts`).
        let tdepths: Vec<[AtomicU64; 48]> = specs
            .iter()
            .map(|_| std::array::from_fn(|_| AtomicU64::new(0)))
            .collect();
        let tcuts: Vec<[AtomicU64; 14]> = specs.iter().map(|_| Default::default()).collect();
        let iparents: Vec<[AtomicU64; 3]> = specs.iter().map(|_| Default::default()).collect();
        // ENCBENCH_PTIME (set and not empty): time the partition search; its clock reads add to
        // the variants' times. `tdepth` reads the clock around the NONE, HORZ and VERT trials
        // of the squares it counts in every run.
        let ptime = std::env::var_os("ENCBENCH_PTIME").is_some_and(|v| !v.is_empty());
        let mut hooks = Vec::with_capacity(specs.len());
        let all = specs.iter().zip(&counts).zip(&cands);
        let all = all.zip(&filters).zip(&mfmvs);
        let tests = rects.iter().zip(&ranks);
        let more = tdepths.iter().zip(&tcuts).zip(&iparents);
        let tests = tests.zip(more);
        let extra = trials.iter().zip(&times).zip(&parts).zip(tests);
        let all = all.zip(extra);
        for (head, (((tr, tm), pc), tests)) in all {
            let ((((s, c), k), f), m) = head;
            let ((rc, rk), ((td, tc), ip)) = tests;
            let rules = s.strip_prefix("flat:").unwrap_or(s);
            let h = prune_spec(rules).ok_or_else(|| format!("prune spec '{s}'"))?;
            hooks.push(DebugHooks {
                subpel_counts: Some(c),
                cand_counts: Some(k),
                filter_counts: Some(f),
                mfmv_counts: Some(m),
                trial_counts: Some(tr),
                part_ns: ptime.then_some(tm),
                part_counts: Some(pc),
                rect_counts: Some(rc),
                rank_counts: Some(rk),
                tdepth_counts: Some(td),
                tdepth_cut: Some(tc),
                iparent_counts: Some(ip),
                ..h
            });
        }
        let speed = env_speed();
        let mut clip = Clip::open(path)?;
        let mut encs = Vec::with_capacity(specs.len());
        for (s, h) in specs.iter().zip(&hooks) {
            // `flat:` is depth 0; else the library's default hierarchy.
            let hier = if s.starts_with("flat:") {
                Hierarchy::FLAT
            } else {
                Hierarchy::default()
            };
            let e = video_encoder_hierarchy_debug(&clip.fmt, &options(speed), &hier, &limits, h)
                .map_err(|err| format!("VideoEncoder::new: {err:?}"))?;
            encs.push(e);
        }
        let mut tally: Vec<Tally> = specs.iter().map(|_| Tally::new()).collect();
        let cancel = AtomicBool::new(false);
        let mut t = 0_usize;
        loop {
            // `None` once the clip is over: the flush of each variant.
            let planes = clip.frame()?;
            let frame = planes.as_ref().map(|p| VideoFrame {
                image: clip.image(p),
                pts: t as u64,
                force_key: false,
                metadata: &[],
            });
            let variants = specs.iter().zip(&hooks).zip(&mut encs).zip(&mut tally);
            for (((spec, h), e), sum) in variants {
                let t0 = Instant::now();
                let units = encode_video_units_debug(e, frame.as_ref(), &limits, &cancel, h)
                    .map_err(|err| format!("{path} frame {t} {spec}: {err:?}"))?;
                let s = t0.elapsed().as_secs_f64();
                let units: Vec<av1::Unit> = units.into_iter().map(|(u, _)| u).collect();
                let (kind, n) = sum.add(s, &units);
                println!("vframe {spec} {t} {kind} {s:.3} {n}");
            }
            if frame.is_none() {
                break;
            }
            t += 1;
        }
        if t == 0 {
            return Err(format!("{path}: no frames"));
        }
        let mean = |(s, n): (f64, usize)| if n > 0 { s / n as f64 } else { 0.0 };
        let tallies = specs.iter().zip(&tally).zip(&counts);
        let tallies = tallies.zip(&cands).zip(&filters).zip(&mfmvs);
        let tests = rects.iter().zip(&ranks);
        let more = tdepths.iter().zip(&tcuts).zip(&iparents);
        let tests = tests.zip(more);
        let extra = trials.iter().zip(&times).zip(&parts).zip(tests);
        let tallies = tallies.zip(extra);
        for (head, (((tr, tm), pc), tests)) in tallies {
            let (((((spec, sum), c), k), f), m) = head;
            let ((rc, rk), ((td, tc), ip)) = tests;
            let total = sum.key.0 + sum.inter.0;
            let per_min = total / (t as f64 / f64::from(FPS));
            print!(
                "variant {spec} {t} {total:.3} {} {:.3} {} {:.3} {} {per_min:.2} {:016x}",
                sum.key.1,
                mean(sum.key),
                sum.inter.1,
                mean(sum.inter),
                sum.bytes,
                sum.hash
            );
            let [last, last2, last3, golden] = c.each_ref().map(|a| a.load(Ordering::Relaxed));
            print!(" {last} {last2} {last3} {golden}");
            let [one, comp, skip, n] = k.each_ref().map(|a| a.load(Ordering::Relaxed));
            print!(" {one} {comp} {skip} {n}");
            let [regular, smooth, sharp] = f.each_ref().map(|a| a.load(Ordering::Relaxed));
            print!(" {regular} {smooth} {sharp}");
            let [frames, blocks] = m.each_ref().map(|a| a.load(Ordering::Relaxed));
            println!(" {frames} {blocks}");
            // `trials <spec> <trials> <coded> <settled> <shared> <blocks> <1> <2> <3-4> <5-8>
            // <9-16> <>16>` (`DebugHooks::trial_counts`).
            let t: Vec<String> = tr
                .iter()
                .map(|a| a.load(Ordering::Relaxed).to_string())
                .collect();
            println!("trials {spec} {}", t.join(" "));
            // `pcount <spec> <searched 64..4> <coded 64..4> <tried 64..4 x 10> <won 64..4 x 10>`
            // (`DebugHooks::part_counts`).
            let p: Vec<String> = pc
                .iter()
                .map(|a| a.load(Ordering::Relaxed).to_string())
                .collect();
            println!("pcount {spec} {}", p.join(" "));
            // `rect <spec> <tested> <horz skipped> <of them horz won> <vert skipped> <of them vert
            // won>` (`DebugHooks::rect_counts`).
            let [n, h, hw, v, vw] = rc.each_ref().map(|a| a.load(Ordering::Relaxed));
            println!("rect {spec} {n} {h} {hw} {v} {vw}");
            // `rank <spec> <tested> <taken out but kept> <taken out but first> <dropped won>`
            // (`DebugHooks::rank_counts`).
            let [n, kept, first, won] = rk.each_ref().map(|a| a.load(Ordering::Relaxed));
            println!("rank {spec} {n} {kept} {first} {won}");
            // `tdepth <spec> <48 values>`: per (side, bucket) the squares, `PARTITION_NONE` won,
            // a rectangle won, `PARTITION_NONE` ended the search, then the seconds of the
            // `PARTITION_NONE` trials and of the rectangle trials (`DebugHooks::tdepth_counts`).
            let d: Vec<String> = td
                .iter()
                .enumerate()
                .map(|(i, a)| {
                    let v = a.load(Ordering::Relaxed);
                    if i % 6 >= 4 {
                        format!("{:.3}", v as f64 / 1e9)
                    } else {
                        v.to_string()
                    }
                })
                .collect();
            println!("tdepth {spec} {}", d.join(" "));
            // `tcut <spec> <14 counts>`: per class the squares and those `PARTITION_NONE` won
            // (`DebugHooks::tdepth_cut`).
            let d: Vec<String> = tc
                .iter()
                .map(|a| a.load(Ordering::Relaxed).to_string())
                .collect();
            println!("tcut {spec} {}", d.join(" "));
            // `iparent <spec> <eligible> <intra won> <intra searched>`
            // (`DebugHooks::iparent_counts`).
            let [eligible, won, searched] = ip.each_ref().map(|a| a.load(Ordering::Relaxed));
            println!("iparent {spec} {eligible} {won} {searched}");
            // `ptime <spec> <s64..4> <b64..4> <tried 64..4 x 10> <int LAST> <int other> <intra>
            // <intra eligible> <sub-pixel>` seconds, only with ENCBENCH_PTIME set
            // (`DebugHooks::part_ns`).
            if !ptime {
                continue;
            }
            let s: Vec<String> = tm
                .iter()
                .map(|a| format!("{:.3}", a.load(Ordering::Relaxed) as f64 / 1e9))
                .collect();
            println!("ptime {spec} {}", s.join(" "));
        }
        Ok(())
    }

    /// An error: only the `fuzzing` build can set the prune rules.
    #[cfg(not(feature = "fuzzing"))]
    pub fn ablation(_: &str, _: &str, _: &[&str]) -> Result<(), String> {
        Err("prune specs need the feature fuzzing".to_string())
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let a: Vec<&str> = args.iter().map(String::as_str).collect();
    let r = match a.as_slice() {
        #[cfg(feature = "unstable-video")]
        ["video", clip, threads] => video::run(clip, video::env_speed(), threads),
        #[cfg(feature = "unstable-video")]
        ["video", clip, threads, "slow"] => video::run(clip, Speed::Slow, threads),
        #[cfg(feature = "unstable-video")]
        ["video", clip, threads, "quick"] => video::run(clip, Speed::Quick, threads),
        #[cfg(feature = "unstable-video")]
        ["video", clip, threads, "fast"] => video::run(clip, Speed::Fast, threads),
        #[cfg(feature = "unstable-video")]
        ["video", clip, threads, specs @ ..] => video::ablation(clip, threads, specs),
        [dir, speed, threads] => run(dir, speed, threads, None),
        [dir, speed, threads, out] => run(dir, speed, threads, Some(out)),
        _ => {
            eprintln!("usage: encbench <y4m-dir> <slow|default|quick|fast> <threads> [<obu-dir>]");
            eprintln!("       encbench video <clip.y4m> <threads> [slow|quick|fast]");
            eprintln!("       encbench video <clip.y4m> <threads> <prune spec>... (and fuzzing)");
            std::process::exit(2);
        }
    };
    if let Err(e) = r {
        eprintln!("encbench: {e}");
        std::process::exit(1);
    }
}
