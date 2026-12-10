# AV1 Intra Encoder Implementation Plan

> Each task is one PR. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** An AV1 intra encoder in this crate (`av1::encode`) whose output decodes bit-exactly in
av1-rs, dav1d and aomdec, meets SSIMULACRA2 >= 80 by default, and runs under `Limits` and cancel.

**Architecture:** `src/enc/` beside the decoder. The encoder decides modes, transforms and filter
strengths; its reconstruction calls the decoder's own prediction, dequantization, inverse
transform, deblocking and CDEF code, so reconstruction equals decoder output by construction.
Each task below is one PR.

**Tech Stack:** Rust 1.99.1, edition 2024, std only (plus the existing `isobmff` dependency).
CI oracles: dav1d, aomdec, aomenc, libjxl `ssimulacra2`, in `.github/ci/Dockerfile` stages.

**Spec:** `docs/encoder.md` (design), the AV1 specification (`docs/design.md` names the version).

## Global Constraints

- No local builds: every "run" step means push the branch and read CI (`gh run watch`,
  `gh run view --log-failed`). Locally only edit, `cargo fmt`, git and gh. No interpreters.
- No C, no FFI, no `-sys` crate, no new `[dependencies]` entry. One `[dev-dependencies]` entry
  is allowed, for the quality example only: our own `png` (`dobbo-ca/png-rs`, pinned by rev).
- Non-test code: no `unwrap`, `expect`, `panic!`, indexing that input can push out of bounds;
  `checked_*` on size arithmetic; `try_reserve_exact` after a ledger charge for every buffer that
  scales with the image.
- `unsafe` only in `src/simd` load/store helpers and dispatch, as today (`docs/safety.md`).
- Every decision is integer arithmetic; output bytes are equal for every `max_threads`, SIMD
  tier and architecture.
- Spec names: spec syntax elements and constants keep their spec names (`docs/design.md`).
- The reconstruction never re-implements a decoder process: it calls `crate::predict`,
  `crate::recon`, `crate::transform`, `crate::lf`, `crate::cdef`.
- Public text names no internal project, host or decision doc.
- Branch `enc-<topic>-<4 hex>`, squash-merge, `git branch --show-current` before every commit.
- CI runs `cargo clippy --all-targets -- -D warnings`: a module whose items only tests use until a
  later task carries `#![allow(dead_code)]` (as `src/seq.rs` does). The task that gives the
  module's last item a non-test caller removes its allow (for example `cost.rs` in Task 7).
  Task 12 checks that no `src/enc` module keeps one.
- Encoder integration tests need the reconstruction, which only the `fuzzing` feature exposes
  (`av1::fuzzing::encode_debug`, Task 4). `tests/encode.rs` and `examples/encx.rs` are declared
  in `Cargo.toml` with `required-features = ["fuzzing"]`, and Task 4 adds
  `cargo test --locked --features fuzzing --test encode` (both SIMD tiers) to the `test` and
  `arm64` steps of `.github/ci/Dockerfile`.
- Every target declared in `Cargo.toml` (`[[test]]`, `[[example]]`) or `tests/fuzz/Cargo.toml`
  (`[[bin]]`) must exist when the Dockerfile `toolchain` stage runs `cargo fetch` on the
  manifests alone: the task that declares one adds it to the stub line of that stage
  (`mkdir -p` its directory, `touch` the file, as the fuzz-target loop does) and to the same
  `rm -rf`. This includes Task 11's SIMD fuzz targets and Task 12's `encode` target.
- A new dependency (Task 10's `png` dev-dependency) updates `Cargo.lock` with
  `cargo generate-lockfile` (allowed locally) and `docs/dependencies.md` in the same PR.

## Review Focus

1. Odd sizes (1x1, 1x65, 65x1, 4:2:0 with odd width or height): must encode and round-trip
   exactly. Test: `round_trip_odd_sizes` in Task 4, extended in Task 5.
2. Samples above `(1 << bit_depth) - 1`, a plane shorter than `stride * (height - 1) + width`,
   stride below width, U/V non-empty for `Mono`, width or height 0 or above 65536 (with
   `max_width` raised), CICP (1, 13, 0) or matrix 0 with a layout other than `Yuv444`,
   (1, 13, 0) with `color_range = false`, `chroma_sample_position` above 2, `quality` above 100:
   `Err(InvalidInput)`, no panic. Test: `invalid_input_is_an_error` in Task 4.
3. An image over `max_width`, `max_height` or `max_pixels`: the limit error before any
   allocation. Test: `limits_checked_before_alloc` in Task 4.
4. Cancel set before or during the call: `Err(Cancelled)`, no partial output. Test:
   `cancel_returns_cancelled` in Task 9.
5. `max_threads` 0, 1, 2 and default: byte-identical output. Test: `threads_same_bytes` in Task 9.

---

### Task 1: Design note and plan (this PR)

**Files:** Create `docs/encoder.md`, `docs/encoder-plan.md`; modify `README.md` (one line in
"Docs" linking `docs/encoder.md`).

- [ ] Push; CI `test` is green (docs only). Squash-merge after verify review.

### Task 2: Bit writer, OBUs, headers

**Files:**
- Create: `src/enc/mod.rs` (module root only, `pub(crate)`), `src/enc/bitwriter.rs`,
  `src/enc/headers.rs`
- Modify: `src/lib.rs` (`mod enc;`)
- Test: unit tests in each file

**Interfaces:**
- Produces:
  - `pub(crate) struct BitWriter` with `new() -> Self`, `f(&mut self, n: u32, v: u64)`,
    `su(&mut self, n: u32, v: i32)`,
    `leb128(&mut self, v: u64)`, `trailing_bits(&mut self)` (spec 5.3.4),
    `bit_len(&self) -> usize`, `into_bytes(self) -> Vec<u8>`.
  - `pub(crate) fn write_obu(out: &mut Vec<u8>, obu_type: u8, payload: &[u8]) -> Result<(), Error>`
    (`obu_has_size_field = 1`, no extension).
  - `pub(crate) struct SeqParams { width: u32, height: u32, bit_depth: u8, layout: Layout,
    color: ColorInfo, still_picture: bool }` and
    `pub(crate) fn sequence_header(p: &SeqParams) -> Result<Vec<u8>, Error>` (payload, no OBU header;
    `Encoded::sequence_header` is this payload wrapped by `write_obu`).
    `chroma_sample_position` is written only for 4:2:0 (else 0 is implied).
    `reduced_still_picture_header = still_picture`; `use_128x128_superblock = 0`;
    `enable_filter_intra = 0`, `enable_intra_edge_filter = 1`, `enable_cdef = 1`,
    `enable_restoration = 0`, `film_grain_params_present = 0`; `seq_profile` 0 for 4:2:0 and
    mono, 1 for 4:4:4; `seq_level_idx` from `level_for(width, height)`.
  - `pub(crate) fn level_for(width: u32, height: u32) -> u8`: the lowest level of spec Annex A
    table A.1 whose MaxPicSize, MaxHSize and MaxVSize hold; 31 above level 6.3.
  - `pub(crate) fn av1c(p: &SeqParams) -> Result<[u8; 4], Error>` (AV1-ISOBMFF 2.3.3 first
    4 bytes). All three writers return `Error::InvalidInput` for a `SeqParams` outside
    width/height 1..=65536, bit depth 8 or 10, or the colour rules; `frame_header` also for
    out-of-range fields and a tile layout the spec or the level does not allow.
  - `pub(crate) struct FrameParams { base_q_idx: u8, delta_q_u_dc: i8, delta_q_u_ac: i8,
    loop_filter_level: [u8; 4], loop_filter_sharpness: u8, cdef_damping_minus_3: u8,
    cdef_bits: u8, cdef_y: [u8; 8], cdef_uv: [u8; 8], tiles: TileLayout }` and
    `pub(crate) fn frame_header(w: &mut BitWriter, s: &SeqParams, f: &FrameParams) -> Result<(), Error>`
    (KEY_FRAME, show_frame 1, `disable_cdf_update = 0`, `allow_screen_content_tools = 0`,
    `tx_mode_select = 1`, `reduced_tx_set = 0`, V delta = U delta).
  - `pub(crate) struct TileLayout { cols_log2: u8, rows_log2: u8 }` (uniform spacing).
  - `pub enum Layout { Yuv420, Yuv444, Mono }` (public, `src/enc/mod.rs`; Task 4 re-exports it).

- [ ] **Step 1: Tests.** `bitwriter_round_trip`: 1000 xorshift records of (kind, n, value) written
  by `BitWriter` then read by `crate::bits::BitReader` give the same values (f, su,
  leb128). `sequence_header_parses`: for each of {8, 10} x {Yuv420, Yuv444, Mono} x
  {still, not still} x sizes {1x1, 4000x3000, 8192x4352}, `crate::seq` parses the payload and
  its fields equal `SeqParams` (width-1, bit depth, mono, subsampling, CICP, range, level;
  `chroma_sample_position` compared for 4:2:0 only).
  `level_for_table`: `level_for(1920, 1080) == 8` (level 4.0), `level_for(4000, 3000) == 16`
  (6.0), `level_for(65536, 65536) == 31`. `frame_header_parses`: a header written for a 64x64
  still parses with `crate::header` and gives back `base_q_idx`, deltas, LF and CDEF fields.
  `av1c_matches`: for each `SeqParams` case above, the bytes of `av1c(p)`, decoded by hand
  against the AV1-ISOBMFF 2.3.3 bit layout (`isobmff`'s `parse_av1c` is `pub(crate)`), give
  the profile, level, high bit depth, monochrome, subsampling and chroma sample position of
  the sequence header.
- [ ] **Step 2:** Push; expect the five tests to fail to compile.
- [ ] **Step 3:** Implement the interfaces above. Field order follows spec 5.5 and 5.9 exactly.
- [ ] **Step 4:** Push; CI `test` green.
- [ ] **Step 5:** Commit `enc: bit writer, OBU framing, sequence and frame headers`.

### Task 3: Range encoder and symbol costs

**Files:** Create `src/enc/symbol.rs`, `src/enc/cost.rs`. Modify `NOTICE`,
`docs/dependencies.md` (the libaom port), `src/symbol.rs` (`cur` becomes `pub(crate)`).

**Interfaces:**
- Consumes: `crate::symbol::{SymbolDecoder, adapt_cdf}`.
- Produces:
  - `pub(crate) struct SymbolEncoder` with `new(disable_cdf_update: bool) -> Self`,
    `symbol(&mut self, s: usize, cdf: &mut [u16])` (encodes, then `adapt_cdf` unless disabled),
    `bool(&mut self, b: bool)`, `literal(&mut self, n: u32, v: u32)`,
    `finish(self) -> Vec<u8>` (spec 8.2.4 exit padding so `SymbolDecoder::exit` returns true).
    Structure of libaom `od_ec_enc` (BSD-2); NOTICE names the ported pieces in this same PR.
  - `pub(crate) fn symbol_cost(cdf: &[u16], s: usize) -> u32`: cost in 1/512 bit from the
    probability the CDF gives `s` (table of `-log2(p) * 512` over 15-bit probabilities in
    `const` integers; no float at run time).

- [ ] **Step 1: Tests.** `range_round_trip`: 200 xorshift streams of up to 5000 mixed operations
  (symbols on CDFs of size 2..16 taken from the default tables, bools, literals); decode with
  `SymbolDecoder`; same values, same final CDFs, `exit()` true. Also with
  `disable_cdf_update = true`. `cost_monotone`: cost does not increase as probability grows, cost of
  p = 1/2 is 512.
- [ ] **Step 2:** Push; fails. **Step 3:** Implement. **Step 4:** Push; green.
- [ ] **Step 5:** Commit `enc: range encoder and symbol costs`.

### Task 4: First valid frame (fixed decisions) and the public API

Every 64x64 superblock: PARTITION_NONE down to the frame edge rules of spec 5.11.4 (forced
splits at the edges), DC_PRED luma and chroma, `skip = 1` (no residual), CDEF and LF with zero strengths, the
fewest tiles spec 5.9.15 allows (`minLog2TileCols`, `minLog2Tiles`; Task 9 sets the real
layout). The image is the DC prediction only, but every header, partition and mode symbol path
is exercised.

**Files:**
- Create: `src/enc/tile.rs`, `src/enc/api.rs`
- Create: `src/ctx.rs` (context derivations moved out of `TileDecoder`)
- Modify: `src/enc/mod.rs`, `src/lib.rs` (re-exports), `src/fuzzing.rs` (`encode_debug`,
  `DebugHooks`, `EncodeStats`), `src/ledger.rs` (`peak` cfg),
  `src/tile.rs` (calls `src/ctx.rs`), `Cargo.toml` (`[[test]] encode`, `required-features`),
  `.github/ci/Dockerfile` (feature test step; stub `tests/encode.rs` in `toolchain`)
- Test: `tests/encode.rs`

**Interfaces:**
- Consumes: Tasks 2 and 3; `crate::predict::predict_intra`; `crate::cdf::CdfContext` defaults
  for `base_q_idx`; `crate::ledger::Ledger`.
- Produces (public):
  ```rust
  pub struct Image<'a> { pub width: u32, pub height: u32, pub bit_depth: u8, pub layout: Layout,
      pub planes: [&'a [u16]; 3], pub strides: [usize; 3], pub color: ColorInfo }
  pub enum Speed { Slow, Default, Fast }            // Default = Default
  pub struct EncodeOptions { pub quality: u8, pub speed: Speed, pub still_picture: bool }
                                                     // Default: quality from Task 10 (75 until then), Default, true
  // Until Task 10: base_q_idx = 255 - quality * 254 / 100 (100 -> 1, 0 -> 255), monotone.
  pub struct Encoded { pub obus: Vec<u8>, pub sequence_header: Vec<u8>, pub av1c: [u8; 4] }
  impl Encoded { pub fn sample(&self) -> &[u8] }  // obus without the 2-byte temporal delimiter
  pub fn encode(img: &Image, opts: &EncodeOptions, limits: &Limits, cancel: &AtomicBool)
      -> Result<Encoded, Error>;
  ```
- Produces (feature `fuzzing`, in `av1::fuzzing`, for tests, examples, fuzz):
  ```rust
  pub struct DebugHooks { pub cancel_after_sb_rows: Option<u32>, // sets cancel after N sb rows (all tiles)
      pub fixed_modes: bool,      // DC_PRED, largest tx, DCT_DCT (the Task 4/5 path)
      pub fixed_partition: bool } // PARTITION_NONE at 64x64 plus the forced edge splits
  pub struct EncodeStats { pub ledger_peak: usize, pub max_live_threads: usize }
  pub fn encode_debug(img: &Image, opts: &EncodeOptions, limits: &Limits, cancel: &AtomicBool,
      hooks: &DebugHooks) -> Result<(Encoded, Vec<Vec<u16>>, EncodeStats), Error>;
  ```
  The `Vec<Vec<u16>>` is the reconstruction planes, cropped to the image, rows packed.
  `encode` calls the same internal function with default hooks. `max_live_threads` is counted
  by an `AtomicUsize` the encoder's tile scheduler increments on worker entry (Task 9; until
  then the tiles run on the calling thread and it is 1). `DebugHooks` is defined in
  `src/enc/api.rs`, which reads it, and re-exported by `av1::fuzzing`.
  `ledger_peak` reads `Ledger::peak`, whose `#[cfg(test)]` (`src/ledger.rs`) this task widens
  to `#[cfg(any(test, feature = "fuzzing"))]`.
- Consumes from the decoder: `FrameState` (`src/frame.rs`) to store decisions, and the
  `crate::seq` / `crate::header` parsers to turn the written headers into the `SequenceHeader` /
  `FrameHeader` the decoder processes take. The context derivations the encoder needs (Task 4:
  partition, skip, intra mode and `tx_depth_ctx` contexts, because `tx_mode_select = 1` codes
  `tx_depth` for every intra block above 4x4 even when `skip` is set, with the partition and
  `tx_depth` CDF choice, the `split_or_horz` / `split_or_vert` CDF and `get_tx_size`; Task 5:
  `get_tx_set`, `all_zero_ctx`, `dc_sign_ctx` and the
  coefficient base / range contexts) are methods on `TileDecoder` today (`src/tile.rs`,
  `src/coef.rs`) and read its fields. Each task first moves the ones it needs into free
  `pub(crate)` functions in `src/ctx.rs` that take the frame header values and the context
  arrays as arguments; the decoder methods call them. That move is its own commit with no
  behaviour change (decoder tests and `parity` green) before any encoder code uses it.
- `TileEncoder` keeps the decoder's above/left context arrays (names as in `crate::tile`) so each
  symbol uses the context the decoder derives.

- [ ] **Step 1: Tests (`tests/encode.rs`).** `round_trip_flat`: 64x64, 8-bit 4:2:0, all samples
  100: `av1::decode` of `obus` gives one frame whose planes equal the reconstruction.
  `round_trip_odd_sizes`: sizes 1x1, 1x65, 65x1, 63x63, 130x67, each layout, 8 and 10 bit, random
  samples: decode equals reconstruction. `invalid_input_is_an_error`: the cases of Review Focus
  2 each give `Err(Error::InvalidInput(_))`. `limits_checked_before_alloc`: width 70000 with
  default limits gives `WidthLimit`; `max_pixels = 100` with 11x10 gives `PixelLimit`; neither
  reads the planes (pass empty slices).
- [ ] **Step 2:** Push; fails. **Step 3:** Implement. **Step 4:** Push; green.
- [ ] **Step 5:** Commit `enc: first valid key frame (DC prediction, no residual)`.

### Task 5: Forward transforms, quantization, coefficient writer

**Files:** Create `src/enc/fdct.rs`, `src/enc/quantize.rs`, `src/enc/coefw.rs`; modify `src/ctx.rs` and `src/coef.rs` (coefficient contexts moved out, first commit),
`src/enc/tile.rs` (residual on, transform size = largest allowed for the block, DCT_DCT, `skip`
always 0 until the RD search decides it), `src/coef.rs` (`recon_params` and `set_ctx` for the
encoder), `src/recon.rs` (`dq_shift`), `src/transform.rs` (`inverse_1d`, which the forward
transform's test reference measures its basis with; the forward transform itself runs the
transposed butterflies since the butterfly PR), `src/tile.rs` (the `#[cfg(test)]` padding record); test
`tests/encode.rs`, `src/enc/api.rs` (`tile_exit_padding`).

**Interfaces:**
- Produces:
  - `pub(crate) fn forward(tx_type: usize, tx_sz: usize, bit_depth: u8, src: &[i32], out: &mut [i32])`
    for every `TX_*` size and each type `get_tx_set` allows for an intra block of that size
    (no flipADST; ADST and identity up to 16; DCT only when the size squared up is 32 or more). For 64-point sizes only
    the top-left 32x32 outputs are kept, as the bitstream codes. Scaling matches the decoder's
    inverse so that `inverse(forward(x))` is x within the rounding of spec 7.13.3.
  - `pub(crate) fn quantize(coefs: &[i32], out: &mut [i32], dc_q: i32, ac_q: i32, tx_sz: usize,
    scan: &[u16]) -> usize` (returns eob; dead-zone rounding offset 1/3 intra, a fixed-point
    constant).
  - `pub(crate) fn write_coeffs(enc: &mut SymbolEncoder, cdf: &mut CdfContext, ctx: &CoefCtx,
    coefs: &[i32], eob: usize, tx_sz: usize, tx_type: usize, plane: usize) -> u8` (returns the
    culLevel/dcCategory context word the decoder stores, spec 5.11.39).
  - `pub(crate) fn coeff_cost(...) -> u32` with the same arguments minus the encoder (used by
    Task 7).
- [ ] **Step 1: Tests.** `forward_inverse_round_trip`: every valid (size, intra type) pair,
  100 xorshift blocks, `crate::transform` inverse of the dequantized-at-q=1 output is within 4
  per sample of the input for every size (the forward and the spec's integer inverse round at
  different stages; libaom's own round-trip tests allow errors of this order). For 64-point
  sizes the inputs are smooth (the inverse of random coefficients in the first coded rows
  only), so that the dropped coefficients stay small.
  `round_trip_photo_like`: synthetic gradients plus
  noise, 8 and 10 bit, three `quality` values, each layout: decode equals reconstruction, and
  PSNR against the source rises with `quality`. Extend `round_trip_odd_sizes` with residual on.
  `tile_exit_padding`: under `#[cfg(test)]`, the decoder records the result of the spec 8.2.4
  padding check (`SymbolDecoder::exit`) that it otherwise ignores; a crate test encodes the
  odd sizes, decodes them on one thread and asserts that every tile passed. (A symbol the
  encoder writes but the decoder does not read, or the reverse, at the end of a tile does not
  change a flat Task 4 image; the padding check catches it.)
- [ ] **Step 2:** Push; fails. **Step 3:** Implement. **Step 4:** Push; green.
- [ ] **Step 5:** Commit `enc: forward transforms, quantization, coefficient syntax`.

### Task 6: Oracle job (dav1d, aomdec)

**Files:** Create `examples/encx.rs` (`required-features = ["fuzzing"]`, built with
`--features fuzzing`; encodes every synthetic image the test generator makes, writes
`<name>.obu` (the whole `obus`, temporal delimiter first) and `<name>.recon.yuv` from
`encode_debug`); modify `Cargo.toml` (`[[example]] encx`), `.github/ci/Dockerfile` (stage `enc-oracle`
from the existing dav1d/aomdec stages), `.github/workflows/ci.yml` (job `enc-oracle`, push to
`main` and dispatch, like `parity`), `docs/parity.md` (encoder section).

- [ ] **Step 1:** Stage runs `encx`, decodes each `.obu` with `dav1d -o x.yuv` and
  `aomdec --rawvideo -o x.yuv`, `cmp` against `.recon.yuv`; any difference fails.
- [ ] **Step 2:** `gh workflow run ci.yml --ref <branch>`; `enc-oracle` green, count in summary.
- [ ] **Step 3:** Commit `ci: encoder oracle job (dav1d, aomdec)`.

### Task 7: RD mode decision

**Files:** Create `src/enc/rdo.rs`, `src/enc/mode.rs`; modify `src/enc/tile.rs`, `src/ctx.rs`,
`src/coef.rs`, `src/tile.rs`, `src/fuzzing.rs` (`EncodeStats::rd_cost`); test `tests/encode.rs`.

First commit, no behaviour change (decoder tests and `parity` green): move into `src/ctx.rs` the
prediction inputs that `TileDecoder::transform_block` derives today: `have_above_right` /
`have_below_left` (from `block_decoded_at`), the smooth-neighbour filter type
(`get_filter_type` / `is_smooth`) and `compute_tx_type` (chroma transform type from the chroma
mode). The encoder calls these; it never re-derives them.

The same commit moves the `BlockDecoded` array with its accessors and
`clear_block_decoded_flags`, which the encoder keeps per superblock as the decoder does.

**Interfaces:**
- Produces: `pub(crate) fn lambda(base_q_idx: u8, bit_depth: u8) -> u64` (fixed point: the SSE
  one bit is worth, in 1/256; `(3.3 + 0.0015 * qindex) * ac_q^2 / 2048`, libaom's key frame
  multiplier over its distortion scale, computed in integers from the decoder's `ac_q` table of
  the bit depth, which is a `static`, so not a `const` table);
  `pub(crate) fn rd_cost(sse: u64, rate: u32, lambda: u64) -> u64` (`(sse << 17) + lambda *
  rate`, rate in 1/512 bit);
  `mode::search_luma(...)` over DC, the 8 directional modes (V, H, D45, D135, D113, D157, D203, D67) with angle delta -3..3, SMOOTH, SMOOTH_V,
  SMOOTH_H, PAETH; `mode::search_chroma(...)` adds UV_CFL_PRED, whose alphas are the
  least-squares fit of the source chroma by the luma reconstruction (one candidate, not a search
  over all alphas).
  Each candidate is predicted by `crate::predict`, transformed, quantized, costed; the winner is
  re-run into the reconstruction. A trial updates the above / left coefficient contexts and
  `BlockDecoded` as the coded block will (so a block of several transform blocks is costed
  exactly) and puts them back after.
- Before `write_coeffs` writes anything, its contract (eob within the scan,
  luma `tx_type` in the set, a nonzero level at `scan[eob - 1]`, levels below the 20-bit Golomb
  limit) is checked and a breach returns an error instead of a silently wrong stream:
  `write_coeffs` returns `Result<u8, Error>`, and `coeff_cost` also returns the context word.
- [ ] **Step 1: Tests.** `rd_picks_vertical` (a crate test in `src/enc/mode.rs`, which records
  the predictions): an image of vertical triangle-wave stripes (hard-edged stripes leave
  error a 64x64 transform cannot code, which swamps the mode differences), and in most blocks
  that have a row above, the chosen
  luma prediction equals the V_PRED prediction (V_PRED and PAETH both give it there, and PAETH
  can cost fewer bits, so the test compares predictions, not modes);
  `rd_cost_drops`: on the structured synthetic images (gradients, edges, stripes;
  not noise), `EncodeStats::rd_cost` (sum of `D + lambda * R` over the chosen blocks, same
  lambda; `R` the mode and coefficient symbols, `D` the SSE of all planes) with RD is at most 1.01x that with `DebugHooks { fixed_modes: true, .. }` on every
  image and below 0.95x on the sum (the fixed choice is one of the RD candidates; 1% allows for
  CDF path effects); round trip still exact. The sum bound was 0.9 here; measured 0.915,
  because with only the 64x64 transform (lowest 32x32 coefficients kept) sharp edges leave
  error no mode removes, which dominates the sum; the Task 8 search is what removes it (Task 8
  restored the 0.9 bound; measured 0.271 there). The stripe
  images are triangle waves for the same reason. This task adds `rd_cost: u64` to `EncodeStats`.
- [ ] **Steps 2-5:** Push fails; implement; green; commit `enc: RD intra mode decision`.

### Task 8: Partition, transform size and type search

**Files:** Create `src/enc/partition.rs`, `src/enc/txfm.rs`; modify `src/enc/tile.rs`, and
`src/ctx.rs` / `src/tile.rs` for any further `TileDecoder` context
the search needs, moved first in a no-behaviour-change commit as in Task 7; test `tests/encode.rs`.

- Partition search: recursive RD over NONE, HORZ, VERT, SPLIT at every size from 64 down to 8
  (`Speed::Slow` adds 4x4 and HORZ_A/B, VERT_A/B, HORZ_4, VERT_4); `Speed::Fast` stops at 16.
- Transform: size depth 0..2 from the block size; types from the intra set `get_tx_set`
  (5.11.48) gives for that size (the whole set at `Slow`, the DCT/ADST combinations of it at
  `Default`, DCT only at `Fast`).
- [ ] **Step 1: Tests.** `partition_splits_on_detail`: a 64x64 block with one textured 8x8
  corner splits; flat stays NONE. On the structured synthetic images, `rd_cost` at most 1.01x
  that with `DebugHooks { fixed_partition: true, .. }` per image and below 0.95x on the sum.
  Round trip exact for each `Speed`.
- [ ] **Steps 2-5:** as above; commit `enc: partition and transform search`.

As built (deviations and choices the text above leaves open):
- The no-behaviour-change commit moved only `partition_blocks` (the blocks each partition of
  `decode_partition` codes, in order, with the edge rules of HORZ, VERT and the 4-way
  partitions) into `src/ctx.rs`; the `tx_depth` context and CDF were already shared.
- The speeds as block sides: `Default` tries NONE, HORZ, VERT, SPLIT and keeps every block side
  at 8 or more (so an 8x8 is not split, and HORZ / VERT reach 16x8 and 8x16); `Fast` keeps sides
  of 16 or more; `Slow` allows sides of 4 (down to 4x4) and adds the A, B and 4-way partitions
  from 16x16 up. (Since PR #100 `Fast` tries only NONE and SPLIT inside the frame, and
  `Default` tries HORZ and VERT only where `rect_gate` lets them; see the last bullet of Task
  11.) At the frame edge only what the syntax allows is tried (HORZ or SPLIT, VERT or SPLIT, or
  the implied SPLIT); where no candidate fits the speed, the forced one is taken.
- The luma mode is searched at the largest transform with `DCT_DCT` (as in Task 7), then the
  transform depth (0 to 2, with the `tx_depth` symbol cost) and, per luma transform block in
  coding order, the type, for that mode only: not a joint search of mode, size and type.
- A trial costs its symbols from the CDFs as they are, without writing; a snapshot of the area
  (mode info arrays, coefficient contexts, `BlockDecoded`, samples) puts it back between
  candidates. The chosen decisions go to a per-tile list (1400 entries, booked in the ledger),
  and the superblock is put back and coded from it after the search.
- `DebugHooks::fixed_modes` also keeps the largest transform and `DCT_DCT` but leaves the
  partition searched; `rd_picks_vertical` sets `fixed_partition` so that it still sees 64x64
  blocks. `EncodeStats::rd_cost` now also counts the `skip`, `tx_depth` and partition symbols.
- Tests added beyond the list: `candidates_follow_speed` (the speed rules, as a unit test of
  the candidate list) and `round_trip_speeds` (odd sizes at each speed, and different bytes per
  speed on a photo-like image). `examples/encx.rs` writes every image at each speed (360 files,
  the floor of `enc-oracle.sh`).
- Measured on the structured images (128x128, 4:2:0 8-bit and 4:4:4 10-bit): RD cost against
  the fixed partition 0.231 on the sum, per image 0.054 to 1.000 (gradient 4:2:0 1.000);
  against the fixed modes (partition searched in both) 0.271 on the sum, so `rd_cost_drops`
  is back to its 0.9 bound; against both fixed 0.029.

### Task 9: Loop filter and CDEF search, tiles, threads, cancel, limits

**Files:** Create `src/enc/filters.rs`, `src/enc/blocks.rs` (the per-tile block records of the
design: partition, modes, angle deltas, CFL alphas, tx sizes and types, quantized coefficients up
to eob; grown with `try_reserve_exact` after a ledger charge, so the capacity is the booking); modify `src/enc/api.rs`,
`src/enc/tile.rs`; test `tests/encode.rs`.

- Two passes (design "Encoder structure"): pass 1 decides and reconstructs into `FrameState`;
  then the filter search; pass 2 writes the symbols, `cdef_idx` included. Tasks 4 to 8 write in
  one pass with LF and CDEF off; this task splits them.
- Deblock: search `loop_filter_level[0..3]` (luma vertical, luma horizontal, U, V) by SSE after `crate::lf` on the reconstruction.
  CDEF: `cdef_bits` 0..3, strengths by SSE per 64x64 after `crate::cdef`.
- Tiles (`pub(crate) fn tile_layout(width: u32, height: u32, level: u8) -> TileLayout`): start at
  `minLog2TileCols` and `minLog2Tiles` of spec 5.9.15 (as `src/header.rs` computes them), add
  rows, then columns, until a tile is at most 1 MP of luma, never above the level's MaxTiles and
  MaxTileCols. Tiles run on `crate::parallel::run_parallel` with `max_threads`.
- Cancel checked per superblock row per tile and before each filter stage.
- `cdef_idx`: Tasks 5-8 rely on `cdef_bits = 0` (a 0-bit literal). This task writes
  `cdef_idx` as `L(cdef_bits)` at the first non-skip block of each 64x64, as `read_cdef` reads
  it, from `fh.cdef_bits`; a test with `cdef_bits > 0` round-trips.
- [ ] **Step 1: Tests.** `threads_same_bytes` (Review Focus 5) on a 2048x1536 image.
  `cancel_returns_cancelled`: flag set before the call, and `DebugHooks { cancel_after_sb_rows:
  Some(1), .. }` on a 1024x1024 image (several superblock rows per tile): `Err(Cancelled)`. `encode_alloc_peak` (as the decoder's alloc tests: the
  ledger pool can let a smaller budget pass, so no exact threshold): for `max_alloc` in
  {8, 32, 128} MiB and `max_threads` in {1, 2, 4}, every call either succeeds with
  `ledger_peak <= max_alloc` or fails with `AllocLimit`; 8 MiB on 2048x1536 fails; 128 MiB
  succeeds; `max_live_threads <= max_threads` in every case. `tile_layout_rules`:
  8192x64 gives 2 columns, 4000x3000 tiles at most 1 MP, every layout within level limits.
  `same_bytes_every_cpu`: 6 fixed encodes (each layout, 8 and 10 bit, 300x200) whose FNV-1a 64
  hashes of `obus` are stored in the test; it runs in `test` and `arm64`, both SIMD tiers.
  Round trip exact with filters on.
- [ ] **Steps 2-5:** as above; commit `enc: filter search, tiles and threads`.

As built (deviations and choices the text above leaves open):
- No decoder code moved: the encoder calls `crate::lf::loop_filter_rows`,
  `crate::lf::loop_filter_frame`, `crate::cdef::{cdef_frame, cdef_alloc}`,
  `FrameState::{new_tile, merge_tile}` and `crate::parallel::run_parallel` as they are.
- The block records hold the decisions (the partition search's step list per superblock), not
  quantized coefficients. Pass 2 recomputes each residual from the same unfiltered
  reconstruction, so it quantizes to the same coefficients; this keeps the records small
  (`src/enc/blocks.rs`, charged before each `try_reserve_exact`, released on drop).
- Pass 2 runs only when the search picks `cdef_bits > 0` (with `cdef_bits` 0 the `cdef_idx`
  literal has no bits and pass 1's bytes are final). It runs on the calling thread on the frame
  state, tile after tile: it makes no decision, so threads would buy little.
- With more than one tile, pass 1 always codes each tile on its own tile state
  (`FrameState::new_tile`, merged after it) whatever `max_threads` is, so the bytes do not
  depend on the thread count.
- `tile_layout(width, height)` has no `level` parameter: the level is a function of the size
  (`min_tile_layout`), and the layout is checked against it (`tile_layout_valid`) at every step.
  A tile is at most 256 superblocks (1 MP of luma).
- Deblocking: each level by SSE over 0 and every 8th level, then steps of 4, 2 and 1 around the
  best; luma vertical, then luma horizontal on the vertically filtered frame, then U and V (both
  passes each), searched only when a luma level is not 0. Sharpness 0.
- CDEF: 16 candidate strengths (8 at `Speed::Fast`), one `cdef_frame` each on the deblocked
  frame; a greedy pick of up to 8 (luma, chroma) entries; `cdef_bits` 0 to 3 by
  `D + lambda * R` with `R` the `cdef_idx` literals plus the strength fields. Damping
  `3 + (base_q_idx >> 6)`, as libaom (`pickcdef.c`, design only; NOTICE).
- New test hooks: `DebugHooks::no_filters` (filters off, for the comparison),
  `DebugHooks::tile_layout_log2` (a forced layout, for multi-tile coverage on small images) and
  `DebugHooks::rows_after_cancel` (counts the superblock rows that start with the cancel flag
  set; `cancel_hook` and `cancel_returns_cancelled` assert 0, which fails without the check
  before each row, since the check before the filter search would still return `Cancelled`);
  `EncodeStats` gains `loop_filter_level`, `cdef_bits` and `tiles`.
- Ledger: the reconstruction scratch (`ItxScratch`) and the working CDFs (`CdfContext`) of each
  tile are now charged, as is the frame's `CdfContext`; the tile bytes
  stay charged (pending bytes plus the 2 of the flush) only until they are copied into the
  output; the output is assembled in place at
  its exact size (one reservation, no payload copy), which removes the Task 8 over-count and
  the generous output reservation.
- Test speeds: the 1024x1024 and 2048x1536 encodes (`threads_same_bytes`,
  `cancel_returns_cancelled`, `encode_alloc_peak`), `round_trip_filters` and
  `round_trip_tile_layouts` use `Speed::Fast` to keep CI time down; `filters_lower_sse` and
  `same_bytes_every_cpu` use `Speed::Default`.
- Tests added beyond the list: `round_trip_filters` (mixed images, every layout, asserts a
  nonzero loop filter level and `cdef_bits > 0` occur), `filters_lower_sse` (SSE with the filters
  at most that without on every image and below it on the sum), `round_trip_tile_layouts`
  (columns, rows and both, each layout, same bytes on 1 and 4 threads). `examples/encx.rs` adds
  the mixed and multi-tile images and a 1280x1024 image (two tile rows from its size) at `Fast`
  (433 files, the floor of `enc-oracle.sh`), and prints how many have the filters on and more
  than one tile; it exits with status 1 when any of the three counts is 0, which fails the
  `enc-oracle` job (the line `encx failed: <counts>` in `enc.diff`).
- Measured (`filters_lower_sse`, `Speed::Default`, quality 30; the same on x86_64 and arm64):
  SSE with the filters against without, 0.925 on the sum (the test's bound is 0.95); per image
  0.796 (box) to 1.000 (hstripes, where every level stays 0). `cdef_bits` is 1 on the two
  mixed images and 0 on the rest; the deblocking levels are nonzero on all but hstripes.
- `threads_same_bytes` and `encode_alloc_peak` (2048x1536) are most of the encode tests' time:
  the `--test encode` run takes 1009 to 1129 s (best tier) and 1286 to 1426 s (scalar) on the
  x86_64 runner, 595 to 764 s and 695 to 911 s on arm64 (two runs of the same commit), so the
  `test` job takes 44 to 50 of its 60 minutes and the `arm64` job 24 to 32.

### Task 10: Quality job and default tuning

**Files:** Create `tests/parity/enc-corpus.txt` (URL, SHA-256, licence per photo: public domain
or CC0, at least 30 photographs 8-bit and 10 16-bit, all PNG; at least 5 of them 8-bit with 11 to 13 MP, for the speed bench of Task 11), `tests/parity/enc-quality.sh`,
`examples/encq.rs` with these subcommands (raw planes are row-packed, 1 byte per sample at 8 bit,
2 bytes little-endian above):
- `encq encode <png> <quality> <layout> <out.obu>`: PNG read with the `png` dev-dependency ->
  Y'CbCr BT.601 full range (10 bit from 16-bit PNGs) -> encode.
- `encq encode-mono <plane.yuv> <w> <h> <bit_depth> <quality> <out.obu>`: alpha as `Mono`.
- `encq mask <kind> <w> <h> <bit_depth> <out.yuv>`: synthetic alpha masks (`edges`,
  `gradient`, `text`); `encq luma <png> <bit_depth> <out.yuv>`: a photo's luma as alpha source.
- `encq torgb <dav1d.yuv> <w> <h> <bit_depth> <layout> <out.ppm>`: inverse matrix, chroma
  upsampled by repetition, 8-bit or 16-bit binary PPM, which `ssimulacra2` reads;
  `encq refppm <png> <out.ppm>`: the reference as PPM.
- `encq psnr <a.yuv> <b.yuv> <w> <h> <bit_depth>`: PSNR with peak `(1 << bit_depth) - 1`.
- `encq toyuv <png> <layout> <out.y4m>`: the same Y'CbCr as `encode`, as Y4M (`C420`, `C444`,
  `C420p10`, `C444p10`), for `aomenc`.

Also: a SHA-256 hash kind and a fifth (licence) field in `tests/parity/fetch.sh` (or a separate
fetcher for `enc-corpus.txt`), so the corpus lands in a CI cache mount; modify `Cargo.toml`
(`[dev-dependencies] png`, `[[example]] encq`), `Cargo.lock`, `docs/dependencies.md`,
`.github/workflows/ci.yml` (job `quality` with `if: github.event_name != 'pull_request'`, like
`parity`, so `gh workflow run ci.yml --ref <branch>` runs it before merge; fails on status 1),
`.github/ci/Dockerfile` (a `ssimulacra2` stage built from a pinned libjxl tag; a `quality` stage
from `oracles`, which already has dav1d and aomenc, that runs `enc-quality.sh`; a
`quality-report` stage exporting `summary.md` and `status`, as `parity-report` does; the
`toolchain` stub for `encq`), `src/enc/api.rs` (qindex tables per bit depth and layout, default `quality`), `tests/encode.rs` (stored hashes),
`docs/parity.md`.

- [ ] **Step 1:** The job decodes with dav1d, converts back to RGB with the signalled matrix,
  scores with `ssimulacra2`, sweeps `quality` in steps of 5, runs `aomenc --allintra
  --cpu-used=6` over a `--cq-level` sweep, and writes per bit depth and layout: min, 5th
  percentile, median score and bytes per pixel, plus our bytes / aomenc bytes at matched score.
- [ ] **Step 2:** Set the default `quality` to the lowest value with p5 >= 80 for 8-bit and
  10-bit, 4:2:0 and 4:4:4; set the `Mono` table so that this default gives alpha PSNR >= 45 dB at
  the 5th percentile. Gate fails below either bar.
- [ ] **Step 3:** Dispatch on the branch; green; numbers in the PR description; commit
  `enc: quality gate and default quality`. The new default changes the bytes: update the stored
  hashes of `same_bytes_every_cpu` in `tests/encode.rs` in the same PR (any later task that
  changes the bytes, Task 11 and the tuning PRs included, does the same and says so).

As built (deviations and choices the text above leaves open):
- Corpus: 42 photographs from Wikimedia Commons, 32 under `enc/8` (8-bit PNG; nine of 11 to
  13 MP; three greyscale) and 10 under `enc/16` (16-bit PNG,
  eight of them Poly Haven RAW exports); 28 CC0-1.0, 14 public domain. Each line of
  `enc-corpus.txt` has a sixth field, the Commons page that states the licence. The SHA-256
  values were taken in CI, and the SHA-1 of every file matched the one Commons publishes.
  `fetch.sh` reads the licence and page fields and ignores them; it sends a User-Agent, as
  Commons asks of scripts. Commons still answers 429 often and `curl --retry` waits, so the
  fetch takes about 40 minutes when the cache mount is cold (no `actions/cache`: the repository
  cache is already full). `enc-quality.sh` checks the licence and page.
- Each photograph is cut to its central 512x512 (`ENCQ_CROP`, set by `enc-quality.sh`): a
  full-size encode at `Speed::Default` takes minutes, and a first run over whole photographs at
  qualities 40 to 100 hit the 6-hour job limit. The sweep is 60 to 90 in steps of 5, which
  brackets the bar for every bit depth and layout; the default quality is one of the swept
  values and its rows are repeated as `default`; the script finds the default with `encq
  encode-mono <mask> ... default`, which prints `quality N`. The synthetic masks are 512x512 too.
  The bars compare the unrounded p5, not the 2-decimal value in the table.
- The crop hides each photograph's full size, so this job cannot check the "at least 5 of 11 to
  13 MP" rule. Task 11's bench reads the full-size photographs and must fail if fewer than 5
  8-bit ones are 11 to 13 MP.
- `Speed::Default` throughout (the options are `EncodeOptions::default()` with `quality` set).
- `encq refppm` prints `<w> <h> <max>`: the script checks the maximum (255 or 65535) against the
  set, so a file's bit depth must match its directory. The conversion runs in `f64` on RGB
  scaled by `1023 / 65535` (16-bit PNG) and rounds once, at the end; grey is read as R = G = B.
- The summary gives bits per pixel, not bytes per pixel. Percentiles are nearest-rank.
- aomenc: `--allintra --cpu-used=6 --passes=1 --end-usage=q --cq-level=4..40 step 4 --profile 0
  (4:2:0) or 1 (4:4:4) --bit-depth --obu`. Our bytes over aomenc's at the same score: per
  photograph at the default, aomenc's bytes interpolated linearly between the two cq levels whose
  scores bracket ours; the median and the number of photographs matched are listed.
- The quality map is piecewise linear with one knee: 255 at 0, `DEFAULT_Q_IDX[bd][layout]` at
  `DEFAULT_QUALITY`, 1 at 100. The default (85) was found with the old map `255 - 254 * quality
  / 100` for every bit depth and layout (8-bit 4:2:0 was the last to reach p5 80, at 85; the
  others at 80). The knee qindex per bit depth and layout (8 bit: 45, 55, 27; 10 bit: 51, 57 (54 since RDOQ, #120),
  37 for 4:2:0, 4:4:4, `Mono`) is 2 to 3 below the qindex at which p5 crossed the bar in that
  sweep, interpolated between the swept values. With the tables, 85 passes every bar and 80
  fails every colour bar, so 85 is still the lowest default in steps of 5.
- The gate fails on a hash mismatch (in `fetch.sh`, so the build fails), on a corpus line without
  SHA-256, a CC0-1.0 or public-domain licence and an https page, on a file under the wrong
  directory or bit depth, on any failed encode, decode or score, on fewer than 30 8-bit or 10
  16-bit photographs (plus the 3 masks for alpha) scored at the default, or below either bar.
- `same_bytes_every_cpu` hashes updated from the CI failure message (equal on x86_64 and
  arm64). No test was added to `--test encode`; the quality job is the only slow part.

### Task 11: Speed bench and SIMD

**Files:** Create `examples/encbench.rs` (`std::time::Instant`, std only; reads Y4M files that `encq toyuv` makes in the bench stage from the 11-13 MP 8-bit corpus photos
(the bench fails if fewer than 5 are found), plus a synthetic 12 MP one, 1 and 4 threads, each `Speed`); modify `Cargo.toml` (`[[example]]`),
the `bench` stage of `.github/ci/Dockerfile` (adds `aomenc`, `ssimulacra2` and the corpus cache
mount, and the `toolchain` stub), `tests/parity/bench.sh` (encoder column, aomenc at matched
SSIMULACRA2), `tests/parity/profile.sh` and the `profile` stage (an encoder profile of
`encbench`, as the decoder has), `docs/benchmarks.md`.
Then SIMD for the hot kernels the encoder profile names (expected: forward DCT/ADST, SSE, SAD), each in
`src/simd/<kernel>/{avx2,neon}.rs` with the cross-tier parity test and a fuzz target, one PR per
kernel, kept only at about 1% or more gain. Each kernel PR also adds its differential target to
`src/fuzzing.rs`, `tests/fuzz/Cargo.toml` (`[[bin]]`), the `toolchain` stub loop and the target
list of `fuzz.yml`.

- [x] **Step 1:** Bench PR; record the first number; send it with the target revision (Priorities
  rule 3 of the design).
- [ ] **Step 2:** One PR per kernel; each keeps `threads_same_bytes` and the oracle job green and
  gives the same bytes on every tier.

As built, Step 1 (deviations and choices the text above leaves open):
- The encoder bench is its own stage (`enc-bench`, target `enc-bench-report`) and its own
  workflow, `enc-bench.yml` (matrix job `enc`: architecture x `Speed` x 1 or 4 threads, timeout
  355 minutes; its own concurrency group, so the decoder's `bench.yml` on a push to `main` does
  not wait for it), not part of the decoder's `bench` stage: one 12 MP encode takes 1.3 to 46
  minutes. A push to `main` runs `Default` only (4 jobs); a dispatch runs all three speeds (12
  jobs). `bench.sh` takes `<report-dir> enc <speed> <threads>`; `encbench` takes one speed and
  one thread count per run.
- 5 photographs, not all nine: the first 5 by name of the 8-bit ones with 11 to 13 million
  pixels (read from the PNG header by `enc_photos` in `bench-lib.sh`; `encbench` checks the size
  again and fails below 5). At `Slow` `encbench` encodes only the first 3 (and the synthetic
  image), still failing below 5: with all 5 the 1-thread job took 4 h 50 min on the Xeon runner
  and would end at about 345 to 355 minutes on the EPYC (about 1.21 times slower), against the
  355-minute limit (GitHub stops hosted jobs at 360). One encode per image, no best-of-N. Only
  the `enc/8` lines of `enc-corpus.txt` are fetched; each job fetches into its own builder
  (about 30 minutes) and exports no cache (the repository cache is full).
- aomenc at a matched score: the highest `--cq-level`, from 40 down in steps of 2, whose
  SSIMULACRA2 is at least ours, in the `Default` jobs only, timed once with the job's thread
  count. Its bytes ratio is not a compression figure (aomenc scores 0.3 to 2.2 higher there).
- The profile is `perf record -F 499` without call graphs over a whole `encbench` run (one
  thread, `Default`); no callgrind fallback and no build with inlining off for the encoder.
- `EncodeStats` gains `mi_sizes` (so it is no longer `Copy`), and `speed_reaches_partition_search`
  in `tests/encode.rs` checks that `Fast` and `Slow` choose different partitions, and that no
  `Fast` block has a side under 16, with `DebugHooks::fixed_modes` (so the transform type sets,
  which also follow the speed, are out of it) on a 128x64 image of flat 8x8 tiles of
  different levels (no frame edge forces a small block; the photo-like texture of
  `round_trip_speeds` gave 32x32 blocks at both speeds with the modes fixed). The encoder's
  bytes are unchanged.
- First numbers (bench run 47413733369, profile run 47413738212, docs/benchmarks.md, "Encoder"):
  `Speed::Default`, 12 MP 8-bit 4:2:0, median of 5 photographs: x86_64 (AMD EPYC 7763) 921 s
  with 1 thread and 407 s with 4, against 10 s and 3 s; aarch64 (Neoverse-N2) 632 s and 163 s.
  aomenc `--cpu-used=6` at a matched score: 5.8 s and 2.6 s on x86_64. Profile (self
  time): `code_residual` 48.9% with the search inlined into it; `transform_1d` 15.9% (each
  `fdct::forward` call measures its bases again with it); `enc/fdct.rs` 18.2% by file; the
  `i128` division of `fdct::div_round` 7.5% (`u128_div_rem`) plus 2.7% (`__divti3`); memset
  12.3%, its link to the forward transform not shown (no call graph).
- Target revision (Priorities rule 3), proposed, not yet in docs/encoder.md: the target is about
  90 times away, which SIMD alone cannot close. Proposed: keep 10 s / 3 s as the goal of the
  search-shortcut work, and set the target that Step 2 is judged by to 120 s with 1 thread and
  40 s with 4 threads on the x86_64 runner (12 MP, `Speed::Default`); after Step 2 and the
  shortcuts the target moves to the measured number, as rule 3 says. Before the SIMD kernels, a
  forward transform that keeps its basis between calls (same bytes, no SIMD) is the largest
  single gain the profile shows.
- Forward transform without per-call basis builds (PR #90, same bytes, no SIMD): the bases are
  measured once per process into a fixed 16 KB table, the two passes run one coded row at a
  time, and the scale is an exact `u64` division instead of `i128`. The old code stays as a
  test reference (`forward_matches_reference`, every size, intra type and bit depth 8/10/12,
  extreme and random residuals). Bench run 47479634455, `Speed::Default`, 12 MP: x86_64 462 s
  with 1 thread (Xeon 6975P-C) and 213 s with 4 (Xeon 8573C); aarch64 (Neoverse-N2) 408 s and
  108 s, 1.55 and 1.51 times faster on the same CPU. Encoded bytes unchanged.
- RD scratch reuse (PR #91, same bytes, no SIMD): `code_residual` keeps its residual,
  coefficient and `Quant[ ]` arrays on `TileEncoder` (charged with the reconstruction scratch) and
  writes only what a transform block uses; `fdct::forward` scales by a shift, then for 2:1
  sizes divides by the constant 2896. The encoder profile now records call graphs (frame
  pointers, plus a 300-second DWARF record for inlined code and `mem*` callers). It showed the
  zeroing was smaller than thought once #90 landed: memset 3.7% of the frame-pointer samples
  (3.4% in the DWARF record, 3.1 points of it from `code_residual`), now 0.8%; memmove 0.8%, spread over callers under 0.5% each. Bench run
  47503905347, `Speed::Default`, 12 MP: x86_64 451 s with 1 thread (Xeon 6975P-C, 462 s
  before on the same CPU) and 181 s with 4 (Xeon 6975P-C; 213 s before was a Xeon 8573C);
  aarch64 (Neoverse-N2) 382 s and 101 s, 1.07 and 1.06 times faster. Next, by the call graph:
  the forward transform's matrix products (about 40% of the samples, more under frames
  labelled `code_residual`), the residual and SSE loops (share not measured: `tile.rs` itself
  is 2% by source file), coefficient costing (about 10%), the decoder's
  reconstruction (5.3%) and intra prediction (5.0%). The 120 s / 40 s bar needs fewer trials
  (search shortcuts) or SIMD on those, not more scratch reuse.
- Butterfly forward transforms (PR #93, may change bytes, no SIMD): `fdct::forward` runs the
  transpose of the decoder's own flow graphs (DCT 4 to 64, ADST 4 to 16, identity as a scale)
  in `i64` with 16 fraction bits and one final rounding, instead of two matrix products. Every
  coefficient is within 1 of the old exact result and at least 99% are equal
  (`forward_close_to_reference`, against the matrix version kept as a test reference). The six
  `same_bytes_every_cpu` encodes did not change. Quality run 47536622022: every gate within
  0.13 of main (8-bit 4:2:0 p5 81.11 to 81.24, 10-bit 4:4:4 80.90 to 80.97), bits per pixel
  unchanged. Bench run 47536625131, `Speed::Default`, 12 MP: x86_64 350 s with 1 thread and
  148 s with 4 (Xeon 6975P-C both; 451 s and 181 s before on the same CPU, 1.29 and 1.23 times);
  aarch64 (Neoverse-N2) 330 s and 89 s (382 s and 101 s before, 1.16 and 1.15 times).
- Staged luma mode search (changes bytes at `Default` and `Fast`; `Slow` unchanged): `Slow`
  tries all 61 luma candidates of a block from 8x8 up, as before. `Default` and `Fast` run
  stage 1 on the 13 modes at angle delta 0, rank the 8 directional modes by their stage-1 RD
  cost (ties to the lower mode), and run stage 2 on deltas -3..=3 except 0 of the best 2
  (`Default`) or 1 (`Fast`) of them: 25 and 19 trials instead of 61 for every size that codes
  an angle delta (`BLOCK_8X8` and up in enum order, so 4x16 and 16x4 too; 4x4, 4x8 and 8x4 get
  13 at every speed). Each tried candidate is costed exactly as before. Chroma is unchanged (a
  later PR, with its own quality reading). `luma_trials_follow_speed` pins the counts and that
  stage 2 refines the modes of least stage-1 cost. Quality run 47569891192: every gate passes,
  each p5 within 0.13 of PR #93 (8-bit 4:4:4 81.28 to 81.15; 10-bit 4:4:4 80.97 unchanged),
  bits per pixel unchanged. Bench run 47569894075, 12 MP: aarch64 (Neoverse-N2) `Default` 330 s
  to 216 s with 1 thread and 89 s to 58 s with 4 (1.53 times both); x86_64 `Fast` 204 s to
  112 s with 1 thread (Xeon 6975P-C, 1.83 times). The x86_64 `Default` jobs ran on EPYC CPUs
  (248 s with 1 thread on an EPYC 9V74, 139 s with 4 on an EPYC 7763), so they have no
  same-CPU ratio. `Slow` aarch64 with 1 thread is unchanged (968 s both times).
- Staged chroma mode search (changes bytes at `Default` and `Fast` where a block has chroma;
  `Slow` and Mono unchanged): `search_chroma` runs its `UVMode` / `AngleDeltaUV` candidates
  through the same two stages as luma, now one helper (`staged_search`) that both searches
  call. Whether `AngleDeltaUV` is coded follows the luma block size, so the counts are luma's:
  61, 25 and 19 (`Slow`, `Default`, `Fast`) from 8x8 up, 13 for 4x4, 4x8 and 8x4. CFL is
  unchanged: one more trial after those, at every speed, where CFL is allowed and its alphas
  are not both 0. Each trial still runs U and V and is costed exactly as before. The luma
  search is the same code with the same trial closure, so its decisions do not change; the
  Mono `same_bytes_every_cpu` hashes (no chroma search) stay as they were.
  `chroma_trials_follow_speed` pins the counts (62, 26, 20 on a 32x32 4:4:4 block with CFL),
  that CFL is tried once and last, and that stage 2 refines the modes of least stage-1 cost.
  Quality run 47910068054: every gate passes, each p5 within 0.11 of PR #94 (8-bit 4:4:4 81.15
  to 81.26; 10-bit 4:4:4 80.97 to 80.95, the tightest margin; Mono unchanged), bits per pixel
  within 0.002. A/B run 47909904637 against fe708dc, same runner per job, median of 5 photographs
  at 12 MP: `Default` 1.27 to 1.30 times faster (x86_64 EPYC 7763 310 s to 239 s with 1 thread,
  139 s to 107 s with 4; aarch64 Neoverse-N2 215 s to 166 s and 58 s to 45 s), `Fast` 1.42 to
  1.47 times (x86_64 Xeon 6975P-C 111 s to 76 s with 1 thread).
- Forward transform scratch (same bytes): `fdct::forward` takes its 32 x 64 intermediate rows
  from `ResidScratch` (16 KB more per tile, in the ledger) instead of zeroing them on every
  call, runs the row pass in place, applies the DCT output permutation (an involution) by swaps
  and copies only the 16-entry prefix in the ADST permutations. The forward tests share one
  never-cleared scratch across all calls. A/B run 47982544279 against 789671c, same runner per
  job, median of 5 photographs at 12 MP: `Default` 1.06 to 1.10 times faster (x86_64 EPYC 7763
  107 s to 97 s with 4 threads; Xeon 6975P-C 179 s to 169 s with 1), `Fast` 1.04 to 1.06.
- SATD mode ranking (changes bytes at `Default` and `Fast`; `Slow` unchanged): `staged_search`
  takes the same 25 or 19 candidates (13 below 8x8) but scores them first (`rdo::satd_cost`:
  the SATD of the prediction, 8x8 or 4x4 Hadamard tiles, plus `sqrt( lambda ) / 2` per bit of
  the mode rate) and runs the full RD trial only on `DC_PRED` and the 5 (`Default`) or 2
  (`Fast`) other candidates of least score. Stage 2 refines the directional modes of least
  score. Luma is one transform block in the search; chroma is ranked where each plane is one
  transform block (the 4:4:4 blocks with a side of 64 try every candidate in full). CFL is
  still tried in full. Every score comes before every full trial, so the luma re-pass skip
  holds. `luma_trials_follow_speed` pins 61 / 6 / 3 / 1 full trials and 24 / 18 scores and the
  order of the full trials; `chroma_trials_follow_speed` pins 62 / 7 / 4 / 1 on a 32x32 4:4:4
  block and 25 / 19 on a 64x64 one. Quality run 48004027163: every gate passes. Against run
  47910068054 the p5 moved by -0.29 (8-bit 4:2:0, 81.29 to 81.00) to +0.04; 10-bit 4:4:4, the
  tightest, 80.95 to 80.81. Bits per pixel fell in every row (by up to 0.013), and the bytes
  against aomenc at the same score moved from -0.7% to +0.7% (8-bit 4:2:0 0.962 to 0.955, 8-bit
  4:4:4 0.954 to 0.961). A/B run 48004030953 against 3bd3999, same runner per job, median of 5
  photographs at 12 MP: `Default` 1.23 to 1.33 times faster (x86_64 Xeon 6975P-C 169 s to 135 s
  with 1 thread, EPYC 9V74 75 s to 61 s with 4), `Fast` 1.44 to 1.47; the output 0.26% to
  0.88% smaller.
- Faster SATD (same bytes): `rdo::satd` keeps each 8x8 or 4x4 tile as rows of `[i32; N]` and
  runs fixed-length butterflies across the rows (they vectorize), transposes and runs them
  again; the sum of the absolute values does not depend on the order of the outputs.
  `load_residual` subtracts whole row slices. A/B run 48052457776 against 7f11bc7, same runner
  per job, median of 5 photographs at 12 MP: `Default` 1.28 to 1.38 times faster (x86_64 EPYC
  7763 167 s to 131 s with 1 thread, EPYC 9V74 79 s to 57 s with 4), `Fast` 1.46 to 1.53.
- Transform type search reuse (same bytes): `txfm::search_type` saves the winner's w×h luma
  pixels and its four context spans and writes them back after the loop, so `transform_block`
  skips the second `code_residual`. `search_luma` skips its last pass unless the modes are
  fixed, because the depth-0 trial of `search_tx` codes the same block again. A/B run
  48068683479 against 57be71a, same runner per job, median of 5 photographs at 12 MP:
  `Default` 1.08 to 1.09 times faster (x86_64 EPYC 7763 131 s to 121 s with 1 thread, Xeon
  6975P-C 43 s to 39 s with 4), `Fast` 1.04 to 1.06.
- Gated rectangular partitions: `Fast` tries only NONE and SPLIT inside the frame. `Default`
  tries NONE, then SPLIT, then HORZ and VERT only where `rect_gate` lets them: SPLIT costs at
  most 50% more than NONE (`RECT_MARGIN` 500 per mille) and each quarter of the split is one
  NONE block (`RECT_LEAF`). Ties keep the old order NONE, HORZ, VERT, SPLIT; with the gate
  always open the hashes equal those before. A sweep of the gate (margin 0, 10%, 25%, 50%; with
  and without the quarter test) against 57be71a gave the bytes against aomenc at the same
  score; this point moved them by +0.3% (8-bit 4:2:0, 0.955 to 0.958), -0.7% (8-bit 4:4:4),
  +0.6% (10-bit 4:2:0, 10 images) and +0.4% (10-bit 4:4:4), and every gate passes with the
  tightest p5 80.90 (10-bit 4:4:4). Without HORZ / VERT at `Default` the bytes were 1.4% to
  2.9% larger. A/B run 48082216761 against 57be71a, median of 5 photographs at 12 MP:
  `Default` 1.38 to 1.44 times faster (x86_64 EPYC 7763 131 s to 91 s with 1 thread, Xeon
  6975P-C 42 s to 29 s with 4); A/B run 48066701729, `Fast` 1.73 to 2.05.
- Quantizer fast path (same bytes): `quantize` skips the division where the level is 0 (the
  dead zone), the coefficient buffer is zero-filled only when `forward` refuses the size or
  type, the quantized buffer only when the scan does not cover the block, and the reconstruction
  SSE sums whole row slices. A/B run 48086902532 against 51d8e32, same runner per job, median
  of 5 photographs at 12 MP: `Default` 1.005 to 1.018 times faster (x86_64 Xeon 6975P-C 92.8 s
  to 92.4 s with 1 thread, 39.2 s to 38.5 s with 4), `Fast` 1.014 to 1.025.
- Interim target met at 49615ac (2026-12-08): 120 s with 1 thread and 40 s with 4 threads on the
  x86_64 EPYC 7763 runner (12 MP, `Speed::Default`). A/B run 48119519882 against 51d8e32:
  - 4 threads, measured on an EPYC 7763: 53.7 s to 37.4 s.
  - 1 thread, an estimate: no attempt of the job ran on an EPYC 7763. The ratio was 1.42 to 1.44
    on four runs: Xeon Platinum 8370C 120.9 s to 84.8 s, Xeon 6975P-C 92.9 s to 64.5 s (twice),
    EPYC 9V45 76.4 s to 53.8 s. The measured EPYC 7763 time of the base chain is 121 s (after
    PR #101, run 48068683479), so 49615ac is about 84 to 85 s there; the slowest CPU measured
    (Xeon 8370C, 84.8 s) is 35 s under the target. A later bench run replaces the estimate with
    the EPYC 7763 number when one runs on that CPU.
  The goal of 10 s / 3 s stays.
- Winner restore (#104, same bytes): the search keeps a copy of the winning trial (contexts,
  samples, `MaxLumaW` / `MaxLumaH`) and restores it instead of coding the winner again. A/B run
  48200607899 against f51911f: `Default` 1.054 to 1.069 times faster (EPYC 7763 37.2 s to
  35.1 s with 4 threads).
- Sweeps are judged by one rule: every row of bytes against aomenc at the same score within
  +0.5% of the base, the mean change near 0, every gate passes, and no group's p5 below the
  tightest p5 of the base (80.90, 10-bit 4:4:4; alpha 45.41 / 45.49). The fastest variant that
  passes is taken; a gain within run-to-run noise (about 1%) is not worth a switch. The
  rejected variants below are recorded so that they are not tried again.
- Transform search exits (sweep against f51911f, #105 merged): stopping the type search after
  `DCT_DCT` when it left no non-zero level cost +0.3% to +0.7% bytes (8-bit 4:2:0 +0.73%) for
  about 1% speed. A depth exit (stop at a depth that is not the best or gains less than a
  margin over the depth before it) gave 6% to 11% but, with the type exit and on the alpha
  plane, lowered the 10-bit 4:4:4 p5 to 80.82 to 80.88 and the alpha p5 to 45.35 to 45.37
  (margins 0, 2%, 5%; also with a "no deeper depth when depth 0 left no non-zero level" exit).
  Taken: the depth exit alone with a 2% margin, not at `Fast` and not for a one-plane image
  (#105): bytes -0.71% to +0.31% (mean -0.05%), p5 unchanged at 80.90, alpha unchanged; A/B run
  48215602355 against 7e11bd3: 1.070 to 1.079 times faster (x86_64 EPYC 9V74 63.4 s to 58.9 s
  with 1 thread).
- Partition search exits (sweep against 7e11bd3, #106 merged): the exact partial-cost exit
  alone gave no speed (losers rarely pass the bound before their last block). The low-cost
  breakout (NONE at most 64 thousandths of a bit per luma sample, rate plus distortion over
  lambda) with it was taken (#106; the partial exit at `Default` and `Slow`, not `Fast`; the
  breakout at `Default` only and not for a one-plane image): on 93f3765 the quality table is
  unchanged (on 7e11bd3 one row moved, 10-bit 4:2:0 0.986 to 0.988); A/B run 48221404692 against
  93f3765: 1.012 to 1.022 times faster (EPYC 7763 72.7 s to 71.2 s with 1 thread). Rejected:
  - not splitting a 16x16 whose NONE kept `tx_depth` 0: 1.29 to 1.43 times faster, but +1.5% to
    +2.7% bytes on every row and 10-bit 4:4:4 p5 80.72 (with a mode-based HORZ / VERT prune as
    well: 1.37 to 1.49, +1.0% to +2.7%, p5 80.62);
  - the same, only when the parent's NONE also kept `tx_depth` 0: 1.18 to 1.28 times faster,
    +0.9% to +1.5% on three rows, p5 80.84;
  - the same, only when NONE's cost is at most 128 or 256 thousandths of a bit per sample, or
    only when NONE left no non-zero luma level, or with both the parent test and the 256 cost
    test: at most 0.7% faster than the breakout alone (within noise), and the 256 and
    zero-luma forms add +0.7% / +0.8% on one row.
- A precision or rounding change gives noise in both directions, so it is judged by its own
  rule, not the sweep rule above: every gate passes, each group's p5 within 0.05 of the base
  (dB for alpha, score for SSIMULACRA2), every row of bytes against aomenc within +0.3%, and
  the module doc proves the range bound and the error bound against the exact transform.
- Forward transform in `i32` with an AVX2 kernel (`simd::ftx`, bit-identical to the scalar
  tier; the bounds are in the `enc::fdct` module doc). Against 0a93c4a: 8-bit 4:4:4 bytes
  against aomenc 0.954 to 0.955, the other rows unchanged; p5 8-bit 4:2:0 81.07 to 81.05,
  10-bit 4:2:0 81.59 to 81.58, alpha 45.41 to 45.39 (8-bit) and 45.49 to 45.50 (10-bit). A/B
  run 48235795441: x86_64 1.117 times faster (Xeon 6975P 55.3 s to 49.5 s with 1 thread) and
  1.133 times faster (EPYC 9V74 24.5 s to 21.7 s with 4 threads). arm64 runs the scalar tier
  and is 4% to 6% slower (Neoverse N2 with 4 threads, V3 with 1 thread); a NEON kernel is a
  later step.
- `Speed::Quick`: the rejected "not splitting a 16x16 whose NONE kept `tx_depth` 0, with a
  mode-based HORZ / VERT prune as well" variant (1.37 to 1.49 times faster, +1.0% to +2.7%
  bytes, p5 80.62) is offered as a preset, which trades bytes for speed. It is judged by the
  floors only (SSIMULACRA2 p5 at least 80 per colour group, alpha PSNR p5 at least 45 dB), not
  by the bytes rule above. It is `Default`'s search with those two partition exits (gated
  search, colour images only; the SPLIT_TX0 exit for blocks up to 16x16, the mode prune at
  every gated size). On 7f2d9ae (CI run 48281449908, `quality-quick`), at the same quality
  setting as `Default`: p5 8-bit 4:2:0 81.05 to 80.64, 8-bit 4:4:4 81.09 to 80.30, 10-bit
  4:2:0 81.58 to 81.41, 10-bit 4:4:4 80.90 to 80.59, medians 0.3 to 0.4 lower, bits per pixel
  within 0.4%, alpha unchanged. A/B run 48291153888 (`Quick` against `Default` on the same
  build): 1.549 times faster on x86_64 with 1 thread (EPYC 9V74 51.1 s to 33.0 s), 1.483 with 4
  threads (Xeon 6975P 21.2 s to 14.3 s), 1.37 to 1.49 on arm64; photograph bytes -2.3% to
  +0.5%.

#### Speed steps after the per-function profile (running total)

Each step is bit-identical (same bytes on every photograph) and kept only when the enc-bench
A/B against its base is more than 1% faster on x86_64. The base is the main commit the branch
started from; #115 was measured against 765e98c, in parallel with #114. Values are base / this
for the median of 5 photographs at `Default`; "a / b" pairs are 1 thread / 4 threads.

| Step | PR, merge | x86_64 | arm64 |
|---|---|---|---|
| AVX-512 forward transform (`simd::ftx`, 16 lanes, blocks with both sides >= 16) | #110, dfa54a0 | Xeon 6975P 1.016 to 1.039 (1 and 4 threads), EPYC 9V74 1.030 (4 threads), EPYC 7763 1.001 / 1.002 (no AVX-512) | unchanged |
| AVX2 SATD (`simd::satd`, i16 lanes) | #113, 765e98c | Xeon 8573C 1.088 (1 thread), Xeon 6975P 1.087 (4 threads); `Quick`: EPYC 9V74 1.165 (1 thread), Xeon 6975P 1.111 (4 threads) | unchanged |
| `fdct::finish` on vectors inside the `simd::ftx` kernels | #114, d3e3519 | EPYC 9V45 1.066 (1 thread, 35.76 s to 33.53 s), Xeon 8573C 1.058 (4 threads) | Neoverse N2 1.002 / V3 1.004 |
| Reused scratch: coefficient levels cleared only over the used rows, intra edges not zeroed per call | #115, 74d921f | EPYC 9V74 1.026 (4 threads), Xeon 6975P 1.004 (1 thread) | Neoverse N2 1.008 / 1.007 |
| Per-superblock cost table for the coefficient level symbols in the search | #117, 8a56557 | EPYC 7763 1.082 (1 thread, 53.19 s to 49.18 s), Xeon 8573C 1.057 (4 threads); `Quick`: Xeon 6975P 1.071 (1 thread), EPYC 9V74 1.052 (4 threads) | Neoverse N2 1.053 / 1.041; `Quick` N2 1.049 / V3 1.037 |

Running total, measured in one stacked A/B (run 48412931262: 8a56557 against 6cbdd50, the
same runner for both builds, bytes identical on every photograph):

| Speed | x86_64 1 thread | x86_64 4 threads | arm64 1 thread | arm64 4 threads |
|---|---|---|---|---|
| `Default` | EPYC 7763 1.286 (63.01 s to 49.02 s) | EPYC 9V74 1.239 (21.77 s to 17.58 s) | Neoverse N2 1.058 | Neoverse N2 1.050 |
| `Quick` | Xeon 8370C 1.101 (39.91 s to 36.25 s) | Xeon 6975P 1.311 (14.08 s to 10.75 s) | Neoverse V3 1.045 | Neoverse N2 1.035 |

#### RDOQ sweep (#120)

RDOQ changes bytes, so it was chosen by a sweep against 2cb21de rather than the 1% rule. To
merge, a variant had to pass every floor, give no group a 5th percentile below the base's
lowest (80.90, 10-bit 4:4:4), lower the bytes mean, and keep `Quick` at least 1.2 times faster
than `Default`. Speed was a cost, not a gate.

Variants (knobs in `coefw.rs` and `DEFAULT_Q_IDX`):

- V1: RDOQ in the write pass only.
- V2: V1 with lambda times 1.5.
- V3: RDOQ in every search call at `Slow` and `Default`.
- V4: V1 with zeroing only for level 1 and no eob trimming.
- V5a: V1, plus one more pass of the search over each block's winning luma transforms and
  chroma modes with RDOQ (`RDOQ_FINAL`).
- V5b: V5a, and that pass searches the transform types again.
- "+q": 10-bit 4:4:4 `DEFAULT_Q_IDX` 57 to 54.

"Equal score" is the change in bits at the same median SSIMULACRA2. Log(bits/px) is
interpolated in the score over the quality job's sweep (settings 60 to 90), then averaged over
the score range that both encodes share. Groups are given in the order 8-bit 4:2:0 / 8-bit
4:4:4 / 10-bit 4:2:0 / 10-bit 4:4:4. "Default q" is the enc-bench bytes of the 8-bit
photographs at the default quality. The time ratio is base / this at `Default`.

| Variant | Bits at equal score | p5 at the default quality | Default q bytes, mean | Time at `Default` | Result |
|---|---|---|---|---|---|
| base | - | 81.05 / 81.09 / 81.58 / 80.90 | - | 1 | - |
| V1 | +0.87 / -0.52 / -1.33 / -4.80% | 81.38 / 80.91 / 81.46 / 80.63 | -0.13% | EPYC 7763 0.965 | rejected: new lowest p5, almost no gain |
| V2 | +5.37 / +2.13 / +0.63 / -4.46% | 79.93 / 79.59 / 79.50 / 78.08 | -5.27% | EPYC 7763 0.968 | rejected: every floor fails |
| V3 | -1.65 / -3.56 / -4.10 / -7.60% | 81.50 / 81.06 / 81.63 / 80.53 | -2.30% | EPYC 9V45 0.493 | rejected: new lowest p5 |
| V4 | +1.32 / +1.18 / +0.92 / +0.07% | 81.41 / 81.10 / 81.65 / 80.90 | +2.19% | EPYC 7763 0.966 | rejected: bytes up |
| V3+q | -1.65 / -3.56 / -4.10 / -7.82% | 81.50 / 81.06 / 81.63 / 81.73 | -2.30% | EPYC 9V74 0.499 | passes; twice the `Default` time |
| V5a | -1.13 / -3.23 / -3.70 / -6.57% | 81.47 / 81.31 / 81.72 / 80.53 | -1.50% | EPYC 9V45 0.800 | rejected: new lowest p5 |
| V5a+q | -1.13 / -3.23 / -3.70 / -6.93% | 81.47 / 81.31 / 81.72 / 81.67 | -1.50% | EPYC 7763 0.854 | **taken** |
| V5b | -1.21 / -2.74 / -4.27 / -7.03% | 81.38 / 81.22 / 81.62 / 80.65 | -1.77% | Xeon 6975P 0.693 | rejected: new lowest p5, 1.4 times the time |

Every variant passes the alpha floor: its p5 is 45.09 dB or more at 8 and 10 bit, against a
bar of 45. Quick always has write-pass RDOQ only, so its bytes are -0.43% and its time is 0.93
to 0.98 of the base in every variant.

V5a+q gets 70 to 90% of the V3 gain at equal score for about a sixth of V3's extra time. Its
default-q rows are -4.29 / -3.46 / -7.12 / -0.74 / +1.36%. At the default quality, 10-bit
4:4:4 uses 2.2% more bits/px (1.799 to 1.839), because the retune raised its quality; at
equal score it uses 6.9% fewer. Its ours / aomenc ratio at the same score is 0.948 / 0.927 /
0.953 / 0.931, against the base's 0.961 / 0.955 / 0.979 / 0.993.

### Task 12: Fuzz target and docs

**Files:** Create `tests/fuzz/fuzz_targets/encode.rs` (image from fuzz bytes, up to 256x256,
every layout and depth; encode; decode; equal to reconstruction), modify `tests/fuzz/Cargo.toml`
(`[[bin]] encode`; the `av1` dependency already has `features = ["fuzzing"]`),
`.github/ci/Dockerfile` (the `toolchain` fuzz-target loop), `fuzz.yml` matrix,
`README.md` (encoder quick start with explicit `Limits`, still within about 60 lines),
`docs/limits.md`, `docs/threading.md`, `docs/fuzzing.md`, `NOTICE` (ported libaom pieces).

- [ ] `grep -rn "allow(dead_code)" src/enc` prints nothing.
- [ ] Fuzz dispatch 900 s, 0 crashes; docs PR merged. Commit `enc: fuzz target and docs`.

### After v1 (each its own PR, only while the compression target of the design is not met)

In order of expected gain, each with the quality job before and after: loop restoration search
(`enable_restoration = 1`), RDOQ (trellis), palette (screen content), filter intra, quantizer
matrices. A tool that does not move bytes at matched score by about 1% is dropped and recorded in
`docs/encoder.md`.
