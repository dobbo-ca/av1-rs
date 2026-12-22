# Encoder design (intra)

Status: design, before code. Scope of this note: an AV1 encoder for still images and key frames
(AVIF). Inter frames (video) are a later note in this file.

## Why and what

A pure-Rust AV1 intra encoder in this crate, so that a caller can make AVIF images without C code
or an external program. It writes bitstreams that this crate's decoder, dav1d and libaom decode
to the same samples, under the same `Limits` and cancel rules as the decoder.

Goals:

- 8- and 10-bit, 4:2:0, 4:4:4 and monochrome (the alpha plane of an AVIF). 4:2:2 and 12-bit are
  accepted only if they fall out at no cost; they are not tested goals.
- A quality knob whose default gives SSIMULACRA2 >= 80 against the source on the test corpus,
  at 8 and 10 bit.
- A speed target measured in CI (see Speed).
- Output byte-identical for every `max_threads`, every SIMD tier and x86_64 / aarch64.
- Bitstreams that decode bit-exactly: the encoder's own reconstruction equals the output of
  av1-rs, dav1d and aomdec.

Non-goals (this note): inter frames, rate control to a byte budget, lossless, film grain
synthesis, scalability layers, 128x128 superblocks, intra block copy, HDR tone mapping.

Anti-goals: no C, no FFI, no `-sys` crates, no third-party codec crate (rav1e, libaom bindings);
external encoders and metrics only in CI. No panic on any input; no allocation before the size
passes `Limits`.

## Approaches considered

1. **Module of this crate (chosen).** `src/enc/` beside the decoder. It calls the decoder's
   intra prediction, dequantization, inverse transforms, deblocking and CDEF for its
   reconstruction, so the reconstruction is the decoder's by construction, and it shares the
   spec tables, scan orders and default CDFs. One crate, one `Limits`, one `Error`.
2. **Separate crate in a workspace in this repo.** A clean public boundary, but every decoder
   internal the encoder needs (around 40 `pub(crate)` items) must become public API or move to a
   third shared crate. More API to keep stable, no gain for a caller.
3. **A port of an existing encoder (rav1e, BSD-2; libaom, BSD-2).** Fastest path to a tuned
   encoder, but it brings a second set of tables, transforms and state shapes that disagree with
   the decoder here, and a large port to keep. Used as a design reference only; where a small
   piece is ported (for example a forward transform), NOTICE names the source and the file.

## Public API

```rust
pub struct Image<'a> {
    pub width: u32, pub height: u32,
    pub bit_depth: u8,                 // 8 or 10 (12 if it works)
    pub layout: Layout,                // Yuv420, Yuv444, Mono (Yuv422 if it works)
    pub planes: [&'a [u16]; 3],        // Y, U, V; U and V empty for Mono
    pub strides: [usize; 3],           // in samples
    pub color: ColorInfo,              // the decoder's struct: CICP, range, chroma position, written as is
}
pub struct EncodeOptions { pub quality: u8 /* 0..=100 */, pub speed: Speed, pub still_picture: bool,
    pub video: Option<VideoTiming> }
pub struct VideoTiming { pub timescale: u32, pub min_gap: Option<u64>, pub max_frames_per_second: u32 }
pub fn choose_level(width: u32, height: u32, timing: &VideoTiming, tiles_log2: Option<(u8, u8)>,
    limits: &Limits) -> Result<u8, Error>;
pub fn choose_level_depth(width: u32, height: u32, timing: &VideoTiming,
    tiles_log2: Option<(u8, u8)>, ceiling: u8, max_depth: u8, limits: &Limits)
    -> Result<(u8, u8), Error>; // (level, hidden frames per temporal unit)
pub struct Encoded { pub obus: Vec<u8>, pub sequence_header: Vec<u8>, pub av1c: [u8; 4] }
pub fn encode(img: &Image, opts: &EncodeOptions, limits: &Limits, cancel: &AtomicBool)
    -> Result<Encoded, Error>;
pub fn encode_with_metadata(img: &Image, opts: &EncodeOptions, metadata: &[Metadata],
    limits: &Limits, cancel: &AtomicBool) -> Result<Encoded, Error>;
```

- `obus` is one Section 5 temporal unit: a temporal delimiter OBU (`0x12 0x00`), the sequence
  header OBU, the metadata OBUs (`encode_with_metadata` only), the frame OBU. dav1d and aomdec
  read it as is.
- Metadata (spec 5.8, 6.7): `encode_with_metadata` writes one metadata OBU per item of
  `metadata` (the decoder's `Metadata` struct), in order, between the sequence header and the
  frame: `obu_has_size_field` 1, no extension, `metadata_type` as leb128, the payload as given,
  `trailing_bits( )`. Types: 1 HDR CLL (4-byte payload), 2 HDR MDCV (24 bytes), 4 ITU-T T.35
  (a country code first, two bytes when it is 0xFF; the rest is not interpreted), 6 to 31
  unregistered user private (any payload, empty included). Other types (3 scalability, 5
  timecode, reserved ones) or a wrong payload size are `InvalidInput`. The items of a frame,
  each counted as its payload plus `size_of::<Metadata>()` as the decoder counts them, take at
  most `Limits::max_metadata` bytes (`MetadataLimit`), checked before the encode starts, so
  the output also decodes under the same limits; the OBUs are charged to `max_alloc` with
  `obus`. The crate's decoder gives the
  items back byte-equal in `Frame::metadata`; the picture is the same as without them. An ISOBMFF sample or AVIF item
  holds no temporal delimiter: `Encoded::sample(&self) -> &[u8]` is `obus` without its first
  2 bytes.
  `sequence_header` is the whole sequence header OBU (OBU header, size and payload), the same
  bytes as in `obus`; with `av1c` it is what an AVIF `av1C` box needs (`configOBUs`).
- Colour: the CICP is written as given, with these rules from `color_config` (spec 5.5.2):
  BT.709 primaries + sRGB transfer + identity matrix (1, 13, 0) and any identity matrix need
  `Yuv444`, else `InvalidInput`; (1, 13, 0) also needs `color_range = true` (the spec does not
  code it there and implies full range), else `InvalidInput`; `chroma_sample_position` above 2
  is `InvalidInput`; it is coded only for 4:2:0 and is written as 0 (unknown) for other layouts;
  `Mono` writes only `color_range` and the CICP.
- `still_picture: true` (default) writes `still_picture = 1` and `reduced_still_picture_header
  = 1`. `false` writes a full sequence header and a KEY_FRAME for a video key frame.
- Level (spec Annex A.3): with `video: None` (default) `seq_level_idx` is the lowest level whose
  MaxPicSize, MaxHSize and MaxVSize hold. With `video: Some(timing)` it is `choose_level` of
  the size, the timing and the video tile layout, Main tier, in the sequence header and
  `av1C`; the same options give the same sequence header for every frame of a stream.
  `video` needs `still_picture: false` (`InvalidInput` otherwise).
  `choose_level` walks the levels from 2.0 to 6.3 (one table with the size, tile and rate
  columns, from the spec and libaom `av1_level_defs`) and returns the first where, in exact
  integers: the picture size limits hold; `max_frames_per_second` is at most MaxHeaderRate;
  with `min_gap` given, `W*H` per `min_gap` ticks is at most MaxDisplayRate and
  MaxDecodeRate (the sample rates are checked over the smallest gap, not over a 1 s window)
  and `min_gap` is at least the minimum presentation
  interval `MaxDecodeRate / (MaxHeaderRate * MaxDisplayRate)` s; and the tiles checks hold
  (MaxTiles, MaxTileCols, MaxTiles x 120 tiles per second, frames at least 16x16, cropped
  tiles at least 8x8, tile width and area, `MaxTileSizeInLumaSamples` x frames per second at
  most 588,251,136). No level is `LevelLimit`, also when the tile layout fails a check that
  holds at no level, e.g. a last tile row or column under 8 samples, which only a width or
  height that is not a multiple of 8 can give. `choose_level` assumes one decoded frame per unit;
  `choose_level_depth` (same inputs, a `seq_level_idx` ceiling and a maximum depth) counts a hidden
  frame per depth step in the decode, header and tile rates (not the display rate) and returns the
  level and the deepest depth that fits the ceiling (4.1 for 1080p30 at depth 1). Examples:
  640x360 at 30 fps is 2.1, at 60 fps 3.0; 1920x1080 at 60 fps
  is 4.1, at 120 fps 5.0; frames 1/300 s apart fit no level. The bitrate limits are not
  checked. The video encoder (feature `unstable-video`) writes, by default (`Hierarchy` of
  `max_depth` 1 and `level_ceiling` 9), the level of `choose_level_depth` when it gives depth 1
  (1080p30 and 720p60: 4.1) and `choose_level`'s level otherwise (1080p60, 2160p);
  `VideoEncoder::new_hierarchy` with `Hierarchy::FLAT` always writes `choose_level`'s level
  (docs/inter-encoder.md 2.1).
- The input is samples, not RGB. Colour conversion is the caller's (the colour stays as the
  source signalled it; the encoder writes the CICP it gets and never converts).
- `Limits` is the decoder's struct: `max_alloc`, `max_threads`, `max_width`, `max_height`,
  `max_pixels`, and `max_metadata` for `encode_with_metadata`. The input size is checked first, then every working buffer is charged to the
  ledger. Cancel is checked per superblock row in each tile.
- `quality` 100 maps to the lowest lossy qindex (1), never to lossless. New error variant: `InvalidInput(&'static str)` (width or height 0 or above 65536, plane
  too short, stride below width, `quality` above 100, a sample above `(1 << bit_depth) - 1`, bad bit depth, U/V not
  empty for `Mono`, the colour rules above). The limit errors are the decoder's, apart from
  `LevelLimit` (no level fits `video`).

## Encoder structure

```
encode()
  check input vs Limits --> choose tiles (from size only)
  pass 1, per tile in parallel, per 64x64 superblock (raster):
        partition search (RD, recursive) --> per block:
          luma mode search  --> tx size + tx type search --> quantize --> recon (decoder code)
          chroma mode search (incl. CFL)  --> same
        decisions stored (FrameState + per-tile block list); CDFs adapted as the decoder does
  frame filters: deblock level search, CDEF strength search (on the recon, decoder code)
  pass 2, per tile in parallel: write the stored decisions as symbols, cdef_idx included
  write sequence header, frame header (filter params), tile group(s)
```

Two passes because `cdef_idx` is coded inside the tile data (spec 5.11.56, an `L(cdef_bits)`
literal) and `cdef_bits` and the strengths are only known after the filter search. Pass 2 makes
no decision; `cdef_idx` is a literal, so the CDFs follow the same path in both passes.
The decisions the decoder's filters read live in its `FrameState` (`src/frame.rs`). What only
the syntax needs (partition, angle deltas, CFL alphas, transform types, the quantized
coefficients up to each eob) is a per-tile list of block records in coding order, charged to
the ledger; pass 2 walks that list. The filter search calls
`crate::lf::loop_filter_frame` and `crate::cdef` with that state and with the
`SequenceHeader` / `FrameHeader` parsed back from the headers the encoder wrote.

Modules (`src/enc/`):

| Module | Content |
|---|---|
| `mod.rs` | module root, `Layout` |
| `api.rs` | `encode`, `encode_with_metadata`, `Image`, `EncodeOptions`, `VideoTiming`, `choose_level`, `Encoded`, input checks, metadata OBUs, qindex table |
| `tile.rs` | `TileEncoder`: per-tile contexts, superblock loop |
| `blocks.rs` | per-tile block records for pass 2 |
| `bitwriter.rs` | f(n), leb128, su, trailing bits; OBU framing |
| `headers.rs` | sequence header, frame header (KEY_FRAME, reduced still header), level table (Annex A.3) and level selection |
| `symbol.rs` | range encoder (spec 8.2 inverse, libaom `od_ec_enc` shape), CDF adaptation shared with `crate::symbol::adapt_cdf` |
| `cost.rs` | symbol costs in 1/512 bit from the current CDFs |
| `fdct.rs` | forward transforms for the intra and inter sets: DCT 4..64, ADST 4..16, identity 4..32, in `i32`, FLIPADST as the ADST of the residual that `simd::ftx::forward` mirrors (the scalar tier and oracle of `simd::ftx`; the module doc has the shifts, range and error bound) |
| `quantize.rs` | dead-zone quantization, and the transform-domain distortion RDOQ uses (RDOQ itself is in `coefw.rs`) |
| `rdo.rs` | lambda from qindex, RD cost `D + lambda * R` in integers |
| `partition.rs`, `mode.rs`, `txfm.rs` | the searches |
| `coefw.rs` | coefficient syntax writer (inverse of `crate::coef`), RDOQ, and the rate of a block; the search and RDOQ read the level symbol costs from a table built once per superblock from the frozen CDFs (`CostTab`), the rate of the written levels uses live `symbol_cost` |
| `filters.rs` | deblock level and CDEF strength searches |

Outside `src/enc/`: `src/ctx.rs` holds the context derivations moved out of the decoder's
`TileDecoder` so that both sides call one implementation; `src/fuzzing.rs` exposes the test entry
point `encode_debug`.

The tile state mirrors the decoder's `TileDecoder` fields the syntax needs (above and left
contexts, mode info), so the encoder writes each syntax element with the same context the
decoder derives. A context that differs desyncs the decode, so the bit-exact round trip tests
catch it.

## Decisions

- **Integer decisions.** Distortion (SSE, later a weighted SSE) and rate are integers; lambda is
  a fixed-point integer from a table by qindex. No floats in any decision, so every thread count,
  SIMD tier and CPU gives the same bytes.
- **Tiles from size only.** The tile layout depends on the frame size, never on `max_threads`.
  Uniform spacing; start at the spec minimums `minLog2TileCols` (MAX_TILE_WIDTH 4096) and
  `minLog2Tiles` (MAX_TILE_AREA); then add rows before columns until a tile is at most about
  1 MP; never above the level's MaxTiles and MaxTileCols (Annex A). A frame with `video` takes
  `video_tile_layout` instead (docs/inter-encoder.md step T2): the spec minimum while its
  largest tile holds at most 256 superblocks (one tile up to 256); above, 4 tiles, else 8, in
  the shape whose largest tile is smallest, if it holds at most 256 superblocks and its last
  tile column and row are at least 8 samples (2x2 at 1920x1080), and the rule above when 8 are
  not enough. Threads take whole
  tiles; the filter search and the in-loop filters take the decoder's row bands and column
  strips (docs/inter-encoder.md step T).
- **Tools in v1:** 64x64 superblocks; all partitions down to 8x8 (4x4 at the slowest speed); DC,
  V, H, the 6 directional modes with angle deltas, SMOOTH (3), PAETH; CFL; transform sizes from
  the block size down by RD (depth up to 2; above `Fast`, except for a one-plane image, the
  search stops at a deeper depth that does not gain at least 2% on the depth before it); the transform types of the intra set that
  `get_tx_set` (spec 5.11.48) gives for each size (TX_SET_INTRA_1, TX_SET_INTRA_2, or DCT only
  when the size squared up is 32 or more; flipADST is never an intra type; reduced_tx_set off); one base qindex, delta-q for chroma from a table; deblocking and CDEF with
  searched strengths; RDOQ (below). Loop restoration, palette, filter intra and quantizer matrices come
  after the quality and speed gates show where they pay.
- **Quality knob.** `quality` maps to `base_q_idx` by a table per bit depth and layout. The default value
  is the lowest-rate setting whose SSIMULACRA2 on the corpus is >= 80 at the 5th percentile
  (not the mean), so most images pass with margin. The `Mono` table is set so that the same
  default `quality` gives alpha PSNR >= 45 dB at the 5th percentile.
- **Speed presets:** `Speed::Slow`, `Default`, `Quick`, `Fast`. `Quick` is `Default`'s search
  plus two exits of the gated partition search, for colour images only: a block of at most
  16x16 whose `PARTITION_NONE` kept `tx_depth` 0 is not split (nor tried as HORZ or VERT), and
  HORZ is skipped after a NONE with a vertical-ish luma mode (`V_PRED`, `D67_PRED`,
  `D113_PRED`), VERT after a horizontal-ish one (`H_PRED`, `D157_PRED`, `D203_PRED`). About 1.3x
  to 1.5x faster than `Default` for about 1% to 3% more bytes at the same quality; meant for a
  quick first encode that a `Default` encode later replaces. They change search depth only (partition
  depth, modes tried, tx types tried), never the bitstream format. The luma and chroma mode
  searches try every mode and angle delta at `Slow`; at `Default`, `Quick` and `Fast` they try
  the 13 modes at angle delta 0, then the non-zero deltas of the best 2 (`Default`, `Quick`) or
  1 (`Fast`)
  directional modes. CFL is tried at every speed wherever it is allowed and its alphas are
  not both 0.
- **Partition early exits.** At `Default`, `Quick` and `Slow` (not `Fast`) a partition trial stops once
  its cost so far cannot win, which does not change the result. At `Default` and `Quick` only (the
  gated search), a colour block whose whole-block cost is low per sample skips every other partition.
- **RDOQ.** `coefw::rdoq` walks the scan from the last nonzero nearest level back to the first
  position and keeps, at each position, the cheapest of the nearest level, the level below it and
  (for small levels) 0. The rate is exact for the position's own symbols, since every neighbour its
  contexts read is decided first. In the same walk it tries each nonzero position, and the
  all-zero block, as a new end of block. The distortion is in the transform domain: the squared
  error in the domain of `|c| << dqShift` is 64 times the squared error in samples for every
  transform size (`quantize::tdist`; the `tdist_scale` test checks it over all sizes together). The pixel distortion that
  `code_residual` returns is unchanged. A guard (`coefw::quantize_rd`) costs both the dead-zone
  levels and the RDOQ levels exactly, with the superblock's cost table, and keeps the cheaper.
  It runs in the calls that write the block, at every speed. At `Slow` and `Default` the search
  also codes each block's winner once more with it (`RDOQ_FINAL`): the winning luma transforms
  in `txfm::search_tx`, then the winning U and V modes in `mode::search_chroma`, as trials whose
  state is kept. That pass's cost and reconstruction are the block's search result, so the
  partition comparison and the neighbours of later blocks see RDOQ levels, while the mode and
  transform ranking still uses dead-zone levels. Pass 2 builds the cost table too, so it writes
  the same levels as pass 1.
  Knobs in `coefw.rs`: `RDOQ_FINAL` turns that final pass on or off (off: only the write calls
  use RDOQ); `RDOQ_FINAL_TYPES` makes its luma pass search the transform types again;
  `RDOQ_SEARCH` runs RDOQ in every search call at `Slow` and `Default` (and turns the final
  pass off, since every call has it);
  `RDOQ_LAMBDA_SIXTEENTHS` is its lambda in 1/16 of the search's; `RDOQ_ZERO_MAX` is the
  largest level it also tries as 0; `RDOQ_TRIM` turns the end-of-block trimming on or off.

## Verification

- Unit tests per module (bit writer against the decoder's bit reader, range encoder against the
  symbol decoder on random symbol streams, forward vs inverse transform round trip within the
  spec's precision).
- Round trip in `cargo test`: encode synthetic images (gradients, noise, edges, text-like
  patterns, every size from 1x1 to non-multiple-of-8), decode with av1-rs, compare with the
  encoder's reconstruction: bit-exact.
- CI oracle job: the same outputs decoded by dav1d and aomdec, bit-exact against the
  reconstruction. AVIF wrapping is tested once the isobmff-rs writer exists (libavif reads it).
- Quality job (push to `main` and dispatch): the corpus encoded at the default and at a sweep of
  `quality` values; SSIMULACRA2 from libjxl's `ssimulacra2` tool; the job summary lists min,
  5th percentile and median per bit depth, and bytes per pixel against libaom at the same score.
- Corpus: synthetic images made by a test example, plus openly licensed photographs (public
  domain or CC0) pinned by URL and SHA-256 and kept in the CI caches (the Actions cache for the
  quality gates), never in the repository.
- Fuzz: a target that encodes arbitrary small images from fuzz bytes and decodes the result
  (no panic, round trip exact). Limits tests: the ledger peak stays under `max_alloc`, the thread
  count under `max_threads`, for several values including 1.
- Same bytes on every CPU: a test with fixed encodes and their stored 64-bit hashes runs in the
  x86_64 `test` job and the native `arm64` job, both SIMD tiers.


## Quality gate: what is measured

- **Reference:** the source as an RGB image (8-bit, or 16-bit for the 10-bit set). The test
  harness converts it to Y'CbCr (BT.601 matrix, full range, chroma by 2x2 box average for 4:2:0),
  encodes, decodes the AV1 with dav1d, converts back with the signalled matrix, and scores the
  result against the RGB reference. So the score counts the codec and the chroma subsampling,
  which is what a viewer sees. The conversion lives only in the test harness, not in the API.
- **Images that count:** the photographs only. The synthetic images (noise, text-like patterns)
  are round-trip and fuzz material; their scores are reported, not gated.
- **10-bit set:** real 16-bit sources (openly licensed 16-bit PNG) reduced to 10 bit, never
  8-bit images scaled up.
- **Layouts gated:** 4:2:0 and 4:4:4. A monochrome alpha plane has no SSIMULACRA2; it is gated by
  PSNR >= 45 dB against the source alpha. Alpha sources: synthetic masks (hard edges, soft
  gradients, text shapes) and the luma of the photographs.
- **Failing checks:** the quality job is a failing check (exit status 1 under the bar), a job of `ci.yml` like `parity`. It runs on
  push to `main` and on dispatch; a PR that changes any encoder decision runs it by dispatch on
  its branch before merge, and its numbers go in the PR description. `bench.yml` and
  `enc-bench.yml` report only.

## Priorities when goals conflict

1. Bit-exact decode (never traded).
2. The quality floor (SSIMULACRA2 >= 80 at the 5th percentile).
3. Speed: if `Speed::Default` misses the target, first SIMD and search shortcuts that keep the
   floor; if it still misses, the target moves to the measured number and the gap is reported.
   SIMD may come before quality tuning when the profile shows it is needed.
4. Compression: at the default, the median file size is within 1.25x of `aomenc --allintra
   --cpu-used=6` at the same SSIMULACRA2. This target ends the tuning work (loop restoration,
   RDOQ, palette, filter intra, quantizer matrices are added in that order of expected gain until
   it holds), but it does not block first use: a correct encoder that meets the floor ships first.

## Levels and profiles

- `seq_profile` 0 (Main) for 4:2:0 and monochrome, 1 (High) for 4:4:4, 2 only if 4:2:2 or 12-bit
  is ever enabled.
- With `video: None`, `seq_level_idx` is the lowest level whose limits (picture size, width,
  height) hold for the frame; above level 6.3 it is 31 (no level). With `video: Some`, it is
  `choose_level` of the size, timing and tile layout, or `LevelLimit` instead of 31. A 12 MP image is level 6.0, outside the AVIF
  Baseline profile (level 5.1); the encoder writes one frame with tiles, not an AVIF grid. A grid
  writer is a later option if a target decoder refuses large levels.
- The AVIF file (av1C, ispe, pixi, colr, alpha auxiliary item) is written by isobmff-rs, which
  gets its own design note; this crate returns `sequence_header` and `av1c` for it.

## Speed

Target for `Speed::Default` on a GitHub-hosted `ubuntu-24.04` x86_64 runner: a 12 MP 8-bit 4:2:0
photograph in at most 10 s with 1 thread and at most 3 s with 4 threads. `enc-bench.yml`
measures it on push to `main` and reports libaom (`aomenc --allintra`) at a matched SSIMULACRA2
as information. The target is revised once after the first measurement. SIMD (the forward transform has `simd::ftx`, the SATD `simd::satd`;
SSE/SAD next; intra prediction is already in the decoder) comes after the quality gate holds.

## Left to the plan

PR order and size, the exact tile size rule, the qindex table values (found by the quality job),
the lambda table, and which RD shortcuts each speed preset takes.
