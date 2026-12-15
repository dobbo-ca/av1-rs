# Design

av1-rs is an AV1 decoder: AVIF stills, and profile 0 video with its intra and inter frames (in
profile 1 and 2 the intra frames only). The AV1 specification (AV1 Bitstream & Decoding Process
Specification, v1.0.0 with errata, `github.com/AOMediaCodec/av1-spec`) is the source of truth.
The decoder is bit-exact to it; dav1d and libaom are the CI oracles (docs/parity.md).

## Method: spec-literal first

Parity comes first, speed later. The code follows the spec's processes one to one, with the
spec's names, so a reviewer can put a function next to its spec section:

- A syntax element keeps its spec name (`frame_type`, `delta_q_y_dc`, `cdef_bits`).
- A spec CamelCase variable becomes snake_case (`MiCols` -> `mi_cols`, `CdefDamping` ->
  `cdef_damping`, `TxSz` -> `tx_sz`).
- A spec constant keeps its name and value in `src/consts.rs` (`BLOCK_64X64`, `TX_16X16`,
  `DCT_DCT`, `DC_PRED`, `NUM_REF_FRAMES`, ...). Enumerations are `u8`/`usize` constants with the
  spec's numbers, not Rust enums, so spec tables index them directly.
- A spec table keeps its name in upper snake case (`Default_Scan_4x4` -> `DEFAULT_SCAN_4X4`,
  `Dc_Qlookup` -> `DC_QLOOKUP`) and is transcribed from the spec, section 10 or 9.
- Each function's doc comment names its spec section (`/// Spec 7.11.2.4`).

Speed work (SIMD, threads, dav1d-style restructuring) comes after parity holds, with this scalar
code kept as the oracle.

## Speed

A decoder change that keeps the output and is not made for speed (moved or shared code, or inter
decoding switched on) follows the
[speed rule for decoder changes](benchmarks.md#speed-rule-for-decoder-changes): instruction
counts of the A/B mode of bench.yml decide, times are a check.

## Modules

```
lib.rs        public API: decode(), Decoder, Frame, Plane, Options, Format; crate docs
error.rs      Error (one enum; limit errors are distinct variants)
limits.rs     Limits { max_alloc, max_threads, max_width, max_height, max_pixels, ... }
ledger.rs     max_alloc ledger (charge on allocate, release on drop)
consts.rs     spec constants (section 3) and enum values
bits.rs       BitReader: f(n), uvlc, le(n), leb128, su(n), ns(n), byte alignment (spec 4.10, 8.1)
obu.rs        OBU framing: low-overhead (section 5) and Annex B; OBU header, extension,
              operating point drop rule, metadata OBUs (HDR CLL / MDCV kept raw), padding
seq.rs        SequenceHeader (5.5) incl. color_config, timing/decoder model, operating points
header.rs     FrameHeader (5.9): uncompressed_header for every frame type, show_existing_frame,
              set_frame_refs (7.8); the ref state it reads (RefValid, RefOrderHint,
              SavedGmParams, ...) and the checks on the references of an inter frame
symbol.rs     symbol decoder (8.2): init, read_symbol + CDF adaptation, read_bool, read_literal,
              exit process (padding / trailing check)
cdf.rs        CdfContext: every CDF array; default init (spec "Default CDF tables"), coefficient
              CDFs by qindex, load/save/averaging per spec 7.20 and 8.2
cdf_tables.rs default CDF tables transcribed from the spec
tile.rs       tile group decode (5.11): partition, intra frame mode info, palette, filter intra,
              tx size, residual, read_cdef, read_lr, delta q/lf, segmentation ids; calls predict
              and recon in spec order (decode_block -> compute_prediction / residual)
intrabc.rs    intra block copy and inter prediction: assign_mv / read_mv (5.11.26, 5.11.32),
              compute_prediction (5.11.33) and the inter prediction of 7.11.3 (refIdx -1 for
              intra block copy), with OBMC and warp
inter.rs      inter frame mode info (5.11.18 and below): segment id, skip mode, is_inter,
              reference frames, modes, MVs, motion mode, compound type, filters
mvpred.rs     MV prediction (7.10.2), overlappable candidates (7.10.3), warp samples (7.10.4)
mfmv.rs       motion field estimation (7.9) and motion field MV storage (7.19)
warp.rs       warp estimation, setup shear and block warp (7.11.3.5 to 7.11.3.8)
mc.rs         motion compensation (7.11.3.2 to 7.11.3.4), masks and blends (7.11.3.9 to 7.11.3.15)
coef.rs       coefficients syntax (5.11.39), transform type (5.11.47), contexts (8.3.2),
              transform_tree (5.11.36) for inter (intrabc) blocks
scan.rs       scan tables
predict.rs    intra prediction (7.11.2) incl. directional + edge filter/upsample, smooth,
              paeth, DC, filter intra; palette (7.11.4); CFL (7.11.5); bilinear block copy (7.11.3.4)
recon.rs      dequant (7.12.2) and reconstruct (7.12.3)
transform.rs  1D and 2D inverse transforms (7.13): DCT 4..64, ADST 4/8/16, flipADST, identity,
              WHT, with the spec's intermediate rounding and clamping
quant.rs      Dc_Qlookup / Ac_Qlookup (8/10/12-bit), quantizer matrices (10, "Quantizer matrix")
lf.rs         deblocking loop filter (7.14)
cdef.rs       CDEF (7.15)
superres.rs   upscaling (7.16)
lr.rs         loop restoration (7.17): Wiener, self-guided
grain.rs      film grain synthesis (7.18.3), applied to a copy at output when enabled
frame.rs      FrameState: the spec's frame-level arrays; Plane buffers; tile-sized states
parallel.rs   run_each, run_parallel, with_team: the one-scope work schedulers
decoder.rs    the frame decode process (7.x "decode frame wrapup"), reference slots (7.20/7.21),
              show_existing_frame, output (7.18), operating point / layer selection
```

## Shared state (src/frame.rs)

The spec keeps decode state in global arrays. Here they are fields of `FrameState`, named by
the rule above, each a `Vec` of `mi_rows * mi_cols` entries in row-major order
(index `row * mi_cols + col`), charged to the ledger before allocation. Examples:
`mi_sizes`, `skips`, `segment_ids`, `y_modes`, `uv_modes`, `ref_frames0`/`ref_frames1`, `mvs`,
`is_inters`, `palette_sizes`, `palette_colors`, `tx_sizes`, `inter_tx_sizes`,
`loopfilter_tx_sizes[plane]`, `delta_lfs`, `cdef_idx` (per 64x64), `lr_type`/`lr_wiener`/
`lr_sgr_set`/`lr_sgr_xqd` (per restoration unit and plane).

Pixel planes (`CurrFrame`, `CdefFrame`, `UpscaledCdefFrame`, `LrFrame`) are
`Plane { width, height, stride, px: Vec<u16> }`: one sample type (`u16`) for every bit depth.
A decode plane is allocated with the luma width and height rounded up to a multiple of 128
(shifted by the chroma subsampling), so every block write of a superblock is in bounds; the
spec's own clamps (`maxX`, `maxY`) decide which samples prediction reads.

Function boundaries pass slices plus explicit parameters, not the whole state, where a process
is self-contained (transforms, intra prediction, filters, film grain). Each module documents its
entry point and the spec section it implements.

## Pipeline per frame

```
OBUs -> seq header -> frame header -> tile groups -> (per tile) blocks:
        mode info -> prediction -> residual (dequant + inverse transform) -> CurrFrame
     -> deblock (7.14) -> CDEF (7.15) -> superres (7.16) -> loop restoration (7.17)
     -> reference update (7.20) -> output (7.18) [-> film grain, optional]
```

Tiles decode (`TileDecoder`, one per tile) in tile group order, or in parallel on up to
`max_threads` threads, each on a tile-sized state merged into the frame state (docs/threading.md;
an `allow_intrabc` frame is serial); the frame CDFs are the defaults for `base_q_idx` (an intra
frame has `primary_ref_frame == NONE`), or for an inter frame those saved with the reference
`primary_ref_frame` names (`load_cdfs`). A frame of a profile 0 sequence that is not a still
picture saves its frame-end CDFs (those of tile `context_update_tile_id`), its segment map and,
for an inter frame, its MV field (7.19) in its reference slots; a still picture and a profile 1
or 2 sequence save none, as no frame of theirs loads them (`decoder::saves`). An inter frame
first sets up its motion field (7.9). The wrapup (`decoder.rs`) runs `loop_filter_frame` on
`CurrFrame` in place, `cdef_alloc` into `CdefFrame`, then, with `use_superres`, `upscale` of
`CdefFrame` (and of the deblocked `CurrFrame` when `UsesLr`), then `lr_frame`. `LrFrame` is
allocated exactly `UpscaledWidth` x `FrameHeight` (chroma `(size + ss) >> ss`) and is what the
reference slots store and the output reads; film grain runs at output on a copy. Large scale
tile is `Error::Unsupported`; intra block copy is decoded (`intrabc.rs`).

An inter or switch frame of a profile 1 or 2 sequence stops the decode with
`Error::InterFrame`, after its header is parsed and before any buffer of the frame is
allocated; frames decoded before it are returned by the streaming `Decoder`. `probe` and
`HeaderReader` decode no tile and read on.

## Untrusted input

Every size from the bitstream is checked against `Limits` before an allocation (ledger); every
read goes through the bit reader or the symbol decoder, which never read past the end (the spec
pads with zeros; a read past the end of a tile is an error after the tile, as the spec's
trailing check). Non-test code denies unwrap/expect/panic and indexing that can fail on input
values is guarded by earlier validation (sizes, mi bounds). Arithmetic on input values uses
checked or saturating forms where the spec does not bound it.

## AVIF layer

`src/avif.rs` joins the container parser `isobmff` (our crate, the only dependency) with the
decoder. `decode_avif` parses the file with `isobmff::Limits` taken from ours (`max_alloc`,
`max_threads`, `max_pixels`) and decodes the primary image and its alpha image the same way. A
coded `av01` item is one Section 5 temporal unit, the `av1C` configOBUs followed by the item
data, decoded by a fresh `Decoder`; the last output frame is the image (`Options::operating_point`
picks the layer of a layered item). The layer properties are read as libavif reads them: `a1op`
gives the operating point of the item's decoder, an `lsel` other than 0xFFFF turns
`all_layers` on and its layer's first frame is the image (`Error::Invalid` when the temporal unit
has no frame of that layer), and `a1lx` is not used (the whole item is decoded, with no
progressive output). An `a1op` at or above the sequence's operating point count is clamped to
the last point, as `Options::operating_point` is (dav1d decodes point 0 there, and libavif
rejects an `a1op` above 31). A grid decodes its tiles on up to `max_threads` threads and pastes each
into the output at `col * tile_w`, `row * tile_h` (chroma positions scaled by the subsampling),
clipped to the grid width and height; the tiles must agree on size, bit depth and subsampling,
and the output cannot be larger than `columns * tile_w` x `rows * tile_h`. An identity image is
its input; overlays and other item types are `Error::Unsupported`. The output size is checked
against `Limits` and its planes against `max_alloc` before allocation, the cancel flag is checked
between tiles, and `isobmff` errors are `Error::Container` with the `isobmff` error class.

Transforms (`clap`, `irot`, `imir`), the `colr` properties and the premultiplied flag are passed
through raw in `AvifImage` (the transforms always, in `ipma` order). With `Options::apply_transforms` (default off) `isobmff::apply_transforms` also runs: on each grid tile and identity input (its own transforms, before the tile is pasted at its new size), on the derived result, and on the alpha image (the transforms of its master). The input is booked in the ledger while it runs and the new buffers are charged against what is left of `max_alloc` (`transform_frame` in `src/avif.rs`); the frame size limits apply to the result. A 4:2:2 image rotated by 90 or 270 comes out 4:4:4 (isobmff-rs docs/transforms.md). Exif, XMP, gain map, depth and thumbnail items are
not returned and there is no option for them yet (a known gap against the owner metadata rule);
callers can use the re-exported `isobmff::parse` on the same file.

`decode_avif_item` decodes any image item of such a parse (same paths, no alpha, no re-parse); its
`max_alloc` is the peak of the call, an eighth for the item byte reads (split between the grid workers, so the copies live at once stay within it) and the rest for the ledger.
