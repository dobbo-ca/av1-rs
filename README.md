# av1-rs

A pure-Rust AV1 decoder for AVIF stills and AV1 video, bit-exact to the AV1 Bitstream & Decoding
Process Specification. Profile 0 streams (8- and 10-bit 4:2:0 and monochrome) decode whole,
inter frames included; in a profile 1 or 2 stream an inter frame is refused with
`Error::InterFrame` (a `Decoder` keeps the frames before it; `av1::decode` returns only the
error). No C code, no `unsafe` outside the SIMD load/store helpers and
dispatch fns (docs/safety.md), every allocation bounded by `Limits`.

## Quick start

```toml
av1 = { git = "https://github.com/dobbo-ca/av1-rs", rev = "<sha>" }
```

```rust,no_run
use av1::{Format, Limits, Options};
use std::sync::atomic::AtomicBool;

let data = std::fs::read("still.obu")?;
let limits = Limits { max_threads: 2, max_alloc: 256 << 20, ..Limits::default() };
let frames = av1::decode(&data, Format::Section5, &Options::default(), &limits, &AtomicBool::new(false))?;
# Ok::<(), Box<dyn std::error::Error>>(())
```

A tile that breaks the padding check of the symbol decoder's exit process (spec 8.2.4) decodes,
as in dav1d; `Options { tile_exit_check: true, ..Options::default() }` refuses its frame with
`Error::Invalid`, as libaom does (docs/parity.md).

## Resource limits

| Field | Default | Error |
|---|---|---|
| `max_alloc` (bytes) | 1 GiB | `AllocLimit` |
| `max_threads` | `available_parallelism()` | - |
| `max_width`, `max_height` (pixels) | 65536 | `WidthLimit`, `HeightLimit` |
| `max_pixels` | 2^28 | `PixelLimit` |
| `max_metadata` (bytes) | 16 MiB | `MetadataLimit` |

`max_alloc` is the enforced peak working memory of one decoder or one `decode_avif` call, all
threads included, charged before each allocation. A frame size is checked before anything is
allocated; `max_threads = 1` spawns no thread, and the output is the same for every thread
count. The cancel flag returns `Error::Cancelled` at the next OBU, superblock row or filter row.
What is and is not counted: [docs/limits.md](docs/limits.md).

## AVIF and metadata

`av1::decode_avif` decodes the primary image and its alpha image (grids assembled);
`av1::decode_avif_item` decodes any image item of a parsed file. `clap`, `irot` and `imir` come
back raw in `AvifImage::transforms`; `Options { apply_transforms: true, .. }` applies them
(docs/design.md). Metadata OBUs are kept raw in `Frame::metadata` unless
`Options::keep_metadata = false`; the parsed colour configuration is always in `Frame::color`.
The encoder writes metadata OBUs with `av1::encode_with_metadata` (HDR CLL, HDR MDCV, ITU-T
T.35 and unregistered user private types 6 to 31, payloads as given, within `max_metadata`
per frame counted as the decoder counts it); a decode gives them back in `Frame::metadata`.
For video frames (`still_picture: false`), `EncodeOptions::video` (`VideoTiming`: timescale, smallest frame gap, most
frames in 1 s) sets `seq_level_idx` in the sequence header and `av1C` to the level
`av1::choose_level` picks from the size, the timing and the encoder's tile layout (spec Annex
A.3, Main tier; `LevelLimit` when no level up to 6.3 fits), the same for every frame of the
stream; without it the level follows the picture size only.

## Header facts

`av1::probe` lists the frame headers of a whole stream. `av1::HeaderReader::read_unit` takes
one temporal unit at a time (an ISOBMFF sample or `av1C` configOBUs) and returns its
`UnitFacts` without decoding any tile: the sequence header fields (`SequenceFacts`: profile,
level, tier, bit depth, subsampling, color, largest frame size, and the timing info, frame id,
superres and film grain flags), the byte ranges of its sequence header and frame OBUs, each
frame's type, sizes, `refresh_frame_flags`, `base_q_idx`, superres denominator and tile starts
(`FrameFacts`), and its metadata OBUs. Both read inter and switch frames, which `decode` refuses
in a profile 1 or 2 stream: a caller that needs intra frames only must check `frame_type` (0 and
2 are intra). An inter frame whose references were not read before it is `Invalid`. Unlike
`decode` and `probe`, `HeaderReader` refuses as `Invalid`:

- a unit that ends inside a frame, or drops one with a temporal delimiter or a new sequence;
- an `OBU_FRAME_HEADER` while a frame is in progress, and an `OBU_REDUNDANT_FRAME_HEADER` with
  none, after a finished frame or a `show_existing_frame` included (spec 6.8.1,
  `SeenFrameHeader`);
- a temporal delimiter anywhere but first in the unit (spec 7.5).

## Docs

- [docs/design.md](docs/design.md): method (spec-literal), modules, pipeline
- [docs/encoder.md](docs/encoder.md), [docs/encoder-plan.md](docs/encoder-plan.md): intra encoder design and plan (in progress)
- [docs/parity.md](docs/parity.md): oracles (dav1d, aomdec), corpus, gates, results
- [docs/fuzzing.md](docs/fuzzing.md), [docs/dependencies.md](docs/dependencies.md)
- [docs/threading.md](docs/threading.md), [docs/limits.md](docs/limits.md)
- [docs/safety.md](docs/safety.md), [docs/benchmarks.md](docs/benchmarks.md)
