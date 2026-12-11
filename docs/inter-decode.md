# Inter frame decoding: design and plan

Status: design note. Nothing here is implemented yet. Section numbers are those of the AV1
Bitstream & Decoding Process Specification (https://aomediacodec.github.io/av1-spec/).

Goal: decode every inter stream of profile 0 (Main: 8- and 10-bit 4:2:0, and monochrome, which
the intra decoder already handles) bit-exactly against dav1d and aomdec and against the per-frame
`.md5` of the libaom test vectors, without giving up any rule of the crate: pure Rust (no C, no
FFI, no `-sys` or third-party codec crate), `&Limits` and a cancel flag on every public entry, no
panic or `unwrap` outside tests, checked size arithmetic, every buffer that scales with the input
charged to `Limits::max_alloc` before it is allocated, and SIMD by runtime dispatch with the
scalar path as the reference.

## 1. Scope and non-goals

In scope:

- `INTER_FRAME` and `SWITCH_FRAME` headers (5.9), the reference frame update and loading
  processes (7.20, 7.21), `frame_refs_short_signaling` (7.8), `frame_size_with_refs` and
  superres with references, `primary_ref_frame` with CDF, loop filter delta, segmentation and
  film grain inheritance.
- The inter block syntax of 5.11 (inter frame mode info, inter segment id, is inter, inter
  block mode info, ref frames, read motion mode, read inter intra, read compound type, MV,
  assign MV, skip mode) and its CDFs.
- Motion vector prediction (7.10.2, 7.10.3, 7.10.4), motion field estimation (7.9) and motion
  field motion vector storage (7.19).
- Inter prediction (7.11.3.1 to 7.11.3.15): rounding variables, motion vector scaling (so
  scaled references and spatial layers), block inter prediction with every filter, block warp
  (local and global), OBMC, wedge, difference weight and inter-intra masks, mask blend and
  distance weights; intra block copy moved onto the same code.
- The inter parts of the loop filter (7.14), segmentation features `SEG_LVL_REF_FRAME`,
  `SEG_LVL_SKIP` and `SEG_LVL_GLOBALMV`, and skip mode.
- Tile parallelism inside an inter frame, and SIMD kernels for motion compensation.

Refused, and how:

- An inter frame in a profile 1 or 2 sequence (4:4:4, 4:2:2, 12-bit): `Error::InterFrame`
  (class `inter`), as today. The code is written for any subsampling and bit depth; lifting
  this is a later step (section 6).
- Large scale tile (`OBU_TILE_LIST`): `Error::Unsupported("large scale tile")`, unchanged
  (`src/decoder.rs:989`, `:2578`).
- A reference to an empty slot, a reference with another bit depth or subsampling, or one
  outside the scale limits of 7.11.3.3: `Error::Invalid` (conformance requirements; section 6
  says when the scale check runs).

Not changed: operating point selection and layer output (`Options::operating_point`,
`Options::all_layers`). A spatial layer that predicts from the layer below is an inter frame with
a scaled reference, so the layered streams decode through the same path.

Non-goals: frame-level parallelism for inter frames (section 3.11), an AVX-512 motion
compensation tier (later, if a profile shows it pays), the Annex E decoder model, and the
Argon streams (not used by this crate, `docs/parity.md:48`).

## 2. Current state

The decoder is intra only. The single refusal is in `FrameHeader::parse`: right after
`frame_type = f(2)`, an `INTER_FRAME` or `SWITCH_FRAME` returns `Error::InterFrame`
(`src/header.rs:403-405`), and `frame_is_intra` is set unconditionally after it
(`src/header.rs:406`). `Decoder`, `decode()`, `probe()` and `HeaderReader` all reach it through
`Decoder::frame_header` (`src/decoder.rs:1030`). The variant and its class are at
`src/error.rs:17` and `src/error.rs:51`; docs mention it in `src/lib.rs:2-3`, `src/lib.rs:284-299`
and `src/facts.rs:30`; tests pin it at `src/header.rs:1392` and `src/facts.rs:633`.

Frame header (`src/header.rs`, `FrameHeader` at `:145`):

- `primary_ref_frame` is never read: it is set to `PRIMARY_REF_NONE` (`:355`), and the
  intra-only paths of segmentation (`update_map` and `update_data` always 1,
  `temporal_update` 0), loop filter (defaults) and film grain assume it.
- Not parsed: `ref_frame_idx`, `frame_refs_short_signaling`, `frame_size_with_refs`,
  `interpolation_filter`, `is_motion_mode_switchable`, `use_ref_frame_mvs`,
  `allow_high_precision_mv`, `reference_select`, `skip_mode_params`, `allow_warped_motion`,
  `global_motion_params`, `OrderHints[]`, `RefFrameSignBias`. `FrameHeader` has no field for
  any of them.
- Parsed and general: `show_existing_frame`, `error_resilient_mode`, `disable_cdf_update`,
  screen content tools, `force_integer_mv` (forced to 1 for intra), `current_frame_id`,
  `order_hint`, `refresh_frame_flags`, `ref_order_hint[]` in error resilient mode
  (`:474-481`), `tile_info`, quantization, delta q / lf, loop filter, CDEF, LR, `tx_mode`,
  `reduced_tx_set`, film grain (`:834`).

Reference state:

- `RefInfo` (`src/header.rs:238`) and `RefState` (`:263`): the header half of 7.20 (validity,
  frame id, sizes, frame type, showable, subsampling, bit depth, order hint, film grain, loop
  filter deltas, segmentation feature data). `RefState::update` at `:270`,
  `refresh_all_from` at `:308`.
- Pixels: `Decoder::store: [Option<Arc<Vec<WorkPlane>>>; 8]` (`src/decoder.rs:174`), the
  `LrFrame` of a frame at `UpscaledWidth` x `FrameHeight`, shared by the slots that took it.
- Not saved: CDFs (`decode_frame` always runs `init_non_coeff_cdfs` and
  `init_coeff_cdfs`, `src/decoder.rs:1471-1472`; `load_cdfs` and `save_cdfs` exist and are
  tested but unused, `src/cdf.rs:184`, `:194`), motion vectors and reference frames for the
  motion field, segment ids, global motion parameters, `SavedOrderHints`.
- The slots a frame refreshes are emptied before its tiles decode (`empty_slots`,
  `src/decoder.rs:766`, called from `finish_frame` at `:1181`), so their planes are reused.

Tile and block decode:

- `decode_block` (`src/tile.rs:795`) always calls `intra_frame_mode_info` (`:964`).
  `read_var_tx_size` (`:1549`) and `txfm_split_ctx` (`:1589`), which inter blocks need, exist
  for intra block copy. `coef.rs` already handles `is_inter` for the inter transform sets and
  `transform_tree` (`src/coef.rs:269`, `:392`, `:575-601`).
- `src/intrabc.rs` holds a reduced `find_mv_stack` (`:80`), its scans (`:134-208`),
  `assign_mv` (`:228`), `read_mv` fixed to the intrabc MV context (`:250`),
  `read_mv_component` without the fractional bits (`:267`) and `compute_prediction` (`:299`).
  Its module doc (`:1-19`) lists what an intra frame lets it leave out.
- `predict_intrabc` (`src/predict.rs:685`) is a scalar separable 8-tap filter with the bilinear
  table (`:649`) on a stack buffer of `(IBC_MAX + 7) * IBC_MAX` `i32`, `IBC_MAX = 128`
  (`:669`), reading and writing `CurrFrame`.
- `FrameState` (`src/frame.rs:191`) has one reference (`ref_frames0`) and one MV per 4x4
  (`mvs`, only with `allow_intrabc`), and `prev_segment_ids` deliberately empty (`:200`).
- CDFs: the MV CDFs exist with an MV context dimension of 2 (`src/cdf.rs:~90-98`), as do the
  inter transform type CDFs; every other inter CDF is missing from `src/cdf.rs` and
  `src/cdf_tables.rs`.

Filters: `src/lf.rs` keys the skip rule on `ref_frames0` (`:243-262`, `:440`), which is the
spec's `RefFrames[ ][ ][ 0 ] <= INTRA_FRAME` test, but `filter_level` adds only the intra
reference delta (`:526`): no per-reference delta, no mode delta. CDEF reads only `skips`
(`src/cdef.rs:110`, `:160`). `ctx::is_smooth` (`src/ctx.rs:782`) reads `uv_modes` without the
`RefFrames[ ][ ][ 0 ] > INTRA_FRAME` test of 7.11.2, which only matters once a neighbour can be
an inter block.

Threading: tiles of a frame run in parallel except with `allow_intrabc` (`splits`,
`src/decoder.rs:1566`); `decode_temporal_units` overlaps whole frames, which is valid only
because every frame is self-contained (`docs/threading.md`, "Frames of a batch").

## 3. Design

### 3.1 Reference frame store

The header half and the pixel half stay apart, as now, because `probe()` and `HeaderReader`
parse every header (inter included, from step 1 on) and hold no pixels.

`RefInfo` (header half) gains what a header parse reads from a slot:

- `saved_gm_params: [[i32; 6]; 8]` (`SavedGmParams`, the `PrevGmParams` of
  `global_motion_params` when `primary_ref_frame` names the slot);
- `saved_order_hints: [u32; 8]` (`SavedOrderHints`, read by 7.9);
- the existing loop filter deltas, segmentation feature data and film grain cover
  `load_previous()` and `load_grain_params()`.

The pixel half becomes one `Arc` per frame, shared by every slot that took it:

```rust
/// The decode state a reference slot keeps beyond `RefInfo` (spec 7.20).
pub(crate) struct RefFrame {
    planes: Vec<WorkPlane>,        // FrameStore: LrFrame, UpscaledWidth x FrameHeight
    cdfs: Box<CdfContext>,         // save_cdfs(): the frame-end CDFs (7.7) or the loaded ones
    mf_ref_frames: Vec<i8>,        // SavedRefFrames, one per 8x8
    mf_mvs: Vec<[i16; 2]>,         // SavedMvs, one per 8x8
    segment_ids: Vec<u8>,          // SavedSegmentIds, one per 4x4; empty = all 0
}
store: [Option<Arc<RefFrame>>; NUM_REF_FRAMES]
```

- 7.19 writes `MfRefFrames` and `MfMvs` for every 4x4, but the projection process (7.9.2)
  reads only the 4x4 at `(2 * y8 + 1, 2 * x8 + 1)`, so storing one entry per 8x8 is exact and
  four times smaller (to check against the 7.9.2 text when it is written; if it reads other
  positions, store per 4x4).
- MVs are stored as `i16`: the spec keeps every MV inside `(MV_LOW, MV_UPP)` = `(-2^14, 2^14)`.
  Arithmetic on them is `i32`.
- A frame with `segmentation_enabled = 0` has `SegmentIds` all 0; it stores an empty vector.
- `show_existing_frame` of a key frame (7.21 then 7.20 with all slots) is one `Arc` clone into
  every slot, as `src/decoder.rs:1126-1127` does now.

Before a frame's slots are emptied (`empty_slots`), the frame takes its references: an
`[Option<Arc<RefFrame>>; 7]` indexed by `ref_frame_idx`, plus the `primary_ref_frame` slot. A
frame commonly refreshes a slot it also predicts from; the snapshot keeps that reference alive
until the frame is done, and the reuse of the emptied planes stays correct (`Arc::get_mut` fails
while the snapshot holds it, so a new allocation is made).

### 3.2 Memory accounting

Every allocation above goes through the existing ledger (`src/ledger.rs`), charged before it is
made. Per slot frame (4:2:0, `u16` samples, `W x H` luma): planes `3 W H` bytes, MV field
`W H / 64 * 5` (padded to 6), segment map `W H / 16`, CDFs fixed (the same `CdfContext` the tile
decoders copy). Per current frame, on top of what `docs/limits.md` lists: the inter mode info
arrays (second reference, two MVs, interpolation filters, motion mode, compound and inter-intra
flags, skip mode; about 16 bytes per 4x4, so 1 byte per pixel), `MotionFieldMvs` (7.9 keeps one
field per reference frame type: 7 x 4 bytes per 8x8, under 0.5 byte per pixel), the previous
segment map, and per tile decoder a prediction scratch (two 128x128 `i32` predictions, the
filter intermediate, a mask; about 220 KB), charged with the tile decoder.

Worst case: 8 distinct slot frames plus the current frame's working set (`CurrFrame`, `CdefFrame`,
the upscaled and `LrFrame` planes) plus the output frames of the unit, about
`(8 x 3 + 4 x 3 + 2) W H` bytes. For 4K (3840x2160) that is about 315 MB, inside the 1 GiB
default `max_alloc` (`src/limits.rs:40`). For 8K (7680x4320) it is about 1.26 GB, so a stream
that keeps 8 distinct 8K references is `AllocLimit` at the default and needs a larger
`max_alloc`; the docs say so. The frame fails with `AllocLimit` before its tile decode, never
after passing the limit, as now.

### 3.3 Frame header completion

`FrameHeader::parse` follows `uncompressed_header()` (5.9) in full:

- The `InterFrame` return at `src/header.rs:403-405` goes. `frame_is_intra` is computed.
  `Error::InterFrame` moves to the decode path (`Decoder::finish_frame` / `queue_frame`), and
  from step 6 on is returned only for profile 1 and 2 sequences.
- `primary_ref_frame` is read when the spec reads it (not intra, not error resilient); with a
  slot named, `load_cdfs`, `load_previous()` (loop filter deltas, `FeatureData`) and
  `load_previous_segment_ids()` use it, and the slot must be valid (`Invalid` if not).
- `ref_frame_idx[ 7 ]`, `frame_refs_short_signaling` with the set frame refs process (7.8),
  delta frame ids, `frame_size_with_refs` (found_ref copies sizes from `RefInfo`, then
  `superres_params` and `compute_image_size`), `allow_high_precision_mv` (0 when
  `force_integer_mv`), `interpolation_filter`, `is_motion_mode_switchable`,
  `use_ref_frame_mvs`, `OrderHints[ ]`, `RefFrameSignBias[ ]`.
- Segmentation with `segmentation_update_map`, `segmentation_temporal_update`,
  `segmentation_update_data` read as the spec reads them.
- `frame_reference_mode` (`reference_select`), `skip_mode_params` (`SkipModeFrame[ 2 ]`),
  `allow_warped_motion`, `global_motion_params` with `PrevGmParams` from the
  `primary_ref_frame` slot (or the defaults), and film grain with `update_grain` /
  `film_grain_params_ref_idx` (`load_grain_params`).
- `SWITCH_FRAME`: `frame_size_override_flag = 1`, error resilient, `refresh_frame_flags` must be
  all frames (`Invalid` otherwise).
- Checks: every `ref_frame_idx` slot valid with the sequence's bit depth and subsampling; the
  scale limits of 7.11.3.3 (`2 * FrameWidth >= RefUpscaledWidth`,
  `FrameWidth <= 16 * RefUpscaledWidth`, the same for heights).
- `FrameFacts` (`src/facts.rs`) and `FrameInfo` report inter frames like any other; the
  `Frame::frame_type` doc (`src/lib.rs:229`) widens to 0 to 3.

### 3.4 Inter mode info syntax

`decode_block` calls `intra_frame_mode_info` when `FrameIsIntra`, else a new
`inter_frame_mode_info` (5.11): `inter_segment_id` (with `seg_id_predicted` and the previous
segment map), `read_skip_mode`, `read_skip`, `read_cdef`, `read_delta_qindex`, `read_delta_lf`,
`read_is_inter`, then `intra_block_mode_info` (the `y_mode` CDF by size group, not the intra
frame one) or `inter_block_mode_info`: `read_ref_frames` (single, uni- and bidirectional
compound, `SEG_LVL_REF_FRAME`), the compound and single modes, `read_drl`, `assign_mv` for one
or two MVs, `read_interintra_mode`, `read_motion_mode`, `read_compound_type`, and the
interpolation filters (dual filter when `enable_dual_filter`).

- The contexts are free functions in `src/ctx.rs` from the start (the shape the encoder plan
  asks for, `docs/encoder-plan.md:208-221`), reading `FrameState` and the above / left arrays.
- `read_mv` takes the MV context as a parameter (0 normal, 1 intrabc) and reads the fractional
  and high precision bits when the header allows them; `read_mv_component` grows the
  `mv_class0_fr`, `mv_fr`, `mv_class0_hp`, `mv_hp` reads.
- New CDFs in `cdf_context!` and `cdf_tables.rs`, transcribed from the spec's default tables:
  `is_inter`, `comp_mode`, `comp_ref_type`, `uni_comp_ref*`, `comp_ref*`, `comp_bwdref*`,
  `single_ref`, `new_mv`, `zero_mv`, `ref_mv`, `drl_mode`, `compound_mode`, `interp_filter`,
  `motion_mode`, `use_obmc`, `comp_group_idx`, `compound_idx`, `compound_type`, `wedge_index`,
  `interintra`, `interintra_mode`, `wedge_interintra`, `skip_mode`, `y_mode`, the segment id
  predicted CDF. The map of the current code lists "inter partition variants" as missing; the
  spec has one partition CDF set for every frame type (to check against the default tables
  when transcribing; if so, nothing to add).
- `FrameState` gains `ref_frames1`, `mvs: Vec<[[i16; 2]; 2]>` (always allocated in an inter
  frame, still only with `allow_intrabc` in an intra one), `interp_filters`, `motion_modes`,
  `comp_group_idxs`, `compound_idxs`, `is_inter_intras`, `skip_modes`, `prev_segment_ids`,
  written by `fill_rows` (`src/tile.rs:418`) like the others. `Shape` (`src/frame.rs:~295`)
  gains an `inter: bool` so an intra frame allocates none of them.
- Frame CDFs: `load_cdfs` from the `primary_ref_frame` slot, else the defaults; the tile
  given by `context_update_tile_id` keeps its exit CDFs, which become the frame-end CDFs (7.7)
  when `disable_frame_end_update_cdf` is 0 and are saved into the `RefFrame`. Today these are
  dropped (`src/decoder.rs:1235-1237`); the threaded path must return that tile's CDFs too.

### 3.5 Motion vector prediction and motion field

- `find_mv_stack` (7.10.2) in a new `src/mvpred.rs`, written once for both refs: setup global
  MV (with the full warp model of `gm_params`), the row, column and point scans, the temporal
  scan and sample, the add reference MV, search stack and compound search stack processes,
  lower precision, sorting, the extra search, and the context and clamping process
  (`NewMvContext`, `RefMvContext`, `ZeroMvContext`, `DrlCtxStack`). `MvStack` entries hold two
  MVs. Has overlappable candidates (7.10.3) and find warp samples (7.10.4) are syntax inputs
  (`read_motion_mode`), so they land with the syntax.
- `src/intrabc.rs` keeps only the intrabc specifics (`assign_mv` default vector,
  `INTRABC_DELAY_PIXELS`) and calls the general `find_mv_stack` with `INTRA_FRAME`. The intra
  parity gate (the intrabc vector `av1-1-b8-16-intra_only-intrabc-extreme-dv` and the
  screen content AVIF files) proves the move changes nothing.
- 7.19 runs at the end of every frame (in the wrapup, before the slots are updated) and fills
  the `RefFrame` MV field. 7.9 (projection from `LAST_FRAME`, `BWDREF_FRAME`, `ALTREF2_FRAME`,
  `ALTREF_FRAME`, `LAST2_FRAME` with `MFMV_STACK_SIZE`, `MAX_OFFSET_*`, `MAX_FRAME_DISTANCE`)
  runs as a frame stage before the tiles when `use_ref_frame_mvs` is 1, writing
  `MotionFieldMvs[ ref ][ y8 ][ x8 ]`, which tiles read shared. It checks `cancel` per row.

### 3.6 Inter predictor

A new `src/mc.rs` holds 7.11.3 as functions on plain arguments (source plane and stride, the
reference's size, block position and size, MV, filter, rounding), not `TileDecoder` methods,
so the encoder can call them.

- Block inter prediction (7.11.3.4) with the rounding variables (7.11.3.2) and MV scaling
  (7.11.3.3). The scalar code is the spec's general form: per-sample position stepping with
  `xStep` / `yStep` and `SCALE_SUBPEL_BITS`, which covers unscaled and scaled references and
  superres in one path; the unscaled case is a fast path in SIMD only. Filter choice: the six
  `Subpel_Filters` with the 4-tap variants for widths or heights of 4 and below, dual filter per
  direction. References are read with the spec's clamp to `[0, lastX] x [0, lastY]`; the stored
  planes stay exact size, and a SIMD kernel that needs a border copies the clamped window into
  the scratch first.
- Compound: average (`isCompound` rounding), distance weights (7.11.3.15, `enable_jnt_comp`),
  wedge (7.11.3.11), difference weight (7.11.3.12) and mask blend (7.11.3.14). Wedge masks
  (about 100 KB for the 9 wedge block sizes x 2 signs x 16 wedges) are a `static` built by a
  `const fn` (no allocation, no runtime init; if const evaluation is too slow, a table built once
  per `Decoder` and charged).
- Inter-intra (7.11.3.13): the intra predictor of `src/predict.rs` for the interintra mode,
  smooth masks or a wedge, blended with 7.11.3.14.
- OBMC (7.11.3.9, 7.11.3.10): predictions from the above and left neighbours' first MVs with
  their filters, blended with the overlap masks.
- Warp (7.11.3.5 to 7.11.3.8): warp estimation from the 7.10.4 samples (`LocalValid`), setup
  shear, resolve divisor (`DIV_LUT` is in `src/consts.rs:220-224`), block warp per 8x8 with
  `Warped_Filters`; global warp for `GLOBALMV` / `GLOBAL_GLOBALMV` blocks when the model is
  above translation, the block is at least 8 wide and high and the reference is not scaled.
- Skip mode: two refs (`SkipModeFrame`), `NEAREST_NEARESTMV`, compound average.
- Intra block copy uses the same block inter prediction with reference `CurrFrame` (refIdx -1)
  and the bilinear filter; `predict_intrabc` goes.
- `compute_prediction` (5.11, `src/intrabc.rs:299` today) becomes the general one: per plane,
  the sub8x8 chroma case (`someUseIntra`, chroma built from up to four luma blocks' MVs), then
  OBMC and inter-intra in spec order.

### 3.7 Loop filter, CDEF, loop restoration

- 7.14 filter level: `lvlSeg + (loop_filter_ref_deltas[ ref ] << nShift)`, plus
  `loop_filter_mode_deltas[ modeType ] << nShift` for an inter block (`modeType` 0 for
  `GLOBALMV` and `GLOBAL_GLOBALMV`, 1 for the other inter modes) when
  `loop_filter_delta_enabled`; `filter_level` / `seg_level` (`src/lf.rs:492`, `:505`, `:526`)
  take the block's reference and mode. The duplicated skip logic (`:222` and `:440`) stays
  keyed on `ref_frames0`, which inter blocks now fill.
- A skipped inter block's `LoopfilterTxSizes` is its largest transform size, written where
  intrabc writes it now.
- CDEF (7.15) and loop restoration need no change: CDEF reads `skips` only, and `read_cdef` in
  an inter frame is the same syntax after `read_skip`.
- `ctx::is_smooth` adds the `RefFrames[ ][ ][ 0 ] > INTRA_FRAME` test for chroma.

### 3.8 `show_existing_frame` and output order

AV1 has no output reordering: a frame is output when it is decoded with `show_frame = 1` or
named by `show_existing_frame`. The existing `ready` list and layer selection per unit stay.
`show_existing_frame` of an inter frame outputs the slot's planes with its film grain
(`load_grain_params`) and refreshes nothing; of a key frame it loads and refreshes every slot
(7.21, 7.20), now including CDFs, MV field and segment map through the shared `Arc`.

### 3.9 Error resilience and short signaling

- `error_resilient_mode`: `primary_ref_frame` is NONE (defaults for CDFs, deltas, segmentation,
  `PrevGmParams`), and the existing `ref_order_hint[ ]` path (`src/header.rs:474-481`) marks a
  slot invalid on mismatch. A later reference to an invalid slot is `Invalid`. What libaom and
  dav1d do for such a slot is an open question (section 6).
- `frame_refs_short_signaling`: the set frame refs process (7.8) on `RefInfo` order hints. The
  dav1d-test-data stream `8-bit/features/frames_refs_short_signaling.ivf` is in the corpus.

### 3.10 Robustness

- No `unwrap`: every array access by block position is checked or proven in range by
  construction (`fill_rows` clamps to the frame); positions into references are `i64` and
  clamped as the spec clamps them; MV sums saturate where the spec clamps and are checked
  elsewhere.
- Allocation sizes are `checked_mul` / `checked_add` from `mi_rows`, `mi_cols` and plane sizes,
  as for the intra arrays.
- `cancel` is checked before each OBU and tile (now), per superblock row in tiles (now), and per
  row of the motion field stage (new).

### 3.11 Threading

- Inside a frame: tiles stay independent in an inter frame. Spatial candidates, OBMC neighbours
  and warp samples use `AvailU` / `AvailL` and `is_inside`, which stop at the tile edge;
  references, the previous segment map and `MotionFieldMvs` are read-only and shared. So
  `FrameState::new_tile` (`src/frame.rs:465`) and the existing team run inter tiles unchanged,
  each tile state gaining the inter arrays. The motion field stage runs before the tile stage
  (one thread first; split by rows if a profile shows it matters).
- Across frames: an inter frame is a barrier in `decode_temporal_units` (`is_barrier`,
  `src/decoder.rs:527`): the batch flushes, the inter frame decodes alone with all
  `max_threads`, and intra frames after it batch again. Output is unchanged for every thread
  count, which the existing `--threads 1` gate and `frames_threads` fuzz target check.
  Frame-parallel inter decoding (a dependency graph with row progress) is a non-goal.

### 3.12 SIMD

Scalar first: every step up to 6 is scalar only, and the scalar code is the reference. Then a new
family `src/simd/mc/{mod,avx2,neon}.rs` following the existing layout (`src/simd/lf/mod.rs:49`
is the model): dispatch on `simd.tier()`, guards that fall back to scalar, `unsafe` only in the
dispatch with a SAFETY comment and in the `simd/x86.rs` / `simd/arm.rs` load and store helpers.
Kernels, in order of expected time share (to confirm with a profile of the scalar decoder):
unscaled 8-tap and 4-tap put (single reference, `u16` out), unscaled prep (`i16`/`i32`
intermediate for compound), compound average and distance weights, mask blend. Scaled, warp
and OBMC stay scalar until a profile says otherwise. AVX-512 is later.

## 4. Parity and test plan

Oracles and corpus stay as they are (`docs/parity.md:3-44`): dav1d 1.0.0 on every stream,
aomdec 3.6.0 and the published per-frame `.md5` on the libaom vectors, all fetched and pinned by
`tests/parity/fetch.sh`. No new download: the corpus already has every libaom test vector of
`test/test_vectors.cc` (240 streams; the two `.mkv` vectors `av1-1-b8-03-sizeup` and
`-sizedown` are used through their dav1d-test-data IVF copies, `dtd/8-bit/resize/`) and 49
dav1d-test-data streams, many with inter frames (`issues/*tennis*`, `48_delayed`,
`86_decode_model`, `frames_refs_short_signaling`, `resize`, `svc`, `cdfupdate`). The gate already
accepts class `inter` as a stop (`tests/parity/run.sh:134`), so every step before the last keeps
the existing gate green with the same or higher counts.

Which coding tools each libaom vector uses is not recorded in the repo. Instead of guessing, the
inter oracle pass reports per stream the frames decoded and the first refusal reason; the floors
in `run.sh` are pinned from the first green run of each step and only rise.

Checks added over the series:

- Header pass (step 1): `oracle --info` (`probe`) on whole streams; for each libaom vector the
  shown-frame count equals the line count of its `.md5`, and the sizes and count equal dav1d's
  (the existing `info` mode, `run.sh:120-161`, without the `--limit` from the pixel pass).
- Syntax pass (steps 2 and 3): an oracle built with the hidden cargo feature `unstable-inter`
  decodes inter frames with prediction set to mid-grey and counts tiles whose symbol decoder
  exit (8.2.4, `SymbolDecoder::exit`, result ignored today at `src/tile.rs:637`) fails the
  trailing bit and padding check. AV1 parsing does not depend on sample values, only on syntax
  state (MVs, refs, segment map, CDFs), so a clean exit on every tile is a strong desync test.
  Gate: zero failed exits, no error other than `inter`.
- Pixel pass (steps 4 to 6): the same oracle, pixels on; per-frame `.md5`, aomdec and dav1d for
  every frame it outputs. A block that uses a tool not yet implemented makes the frame
  `Error::InterFrame`.
- Whole stream (step 6 on): the default build decodes every profile 0 stream to the end; every
  frame against the `.md5`, aomdec and dav1d; `--threads 1` against default threads; the
  `tiers` gate; the same on `parity-arm64`.
- Unit tests: CDF table spot checks against the spec's defaults; `find_mv_stack` on hand-built
  neighbourhoods; each 7.11.3 process on small blocks against values worked from the spec text;
  wedge mask symmetry and complement properties.
- Fuzz: `decode`, `probe`, `frames_threads` and `simd_alloc` cover inter once it decodes, with
  the parity corpus as seeds (`run.sh seeds`, `docs/fuzzing.md:5`), which now reach past the
  first frame. Step 7 adds `simd_mc` (every MC kernel, every tier against scalar, random size,
  position, MV, filter, bit depth, reference near the plane edges).
- Argon: not used (no licence stated, `docs/parity.md:48-50`); unchanged.

## 5. Plan

Each step is one PR, mergeable alone, with every existing gate green. The parity jobs do not run
on pull requests, so each step merges after a green `workflow_dispatch` run of `ci` on its
branch, with the run id in the PR. Estimates are working days.

| Step | Scope | Days |
|---|---|---|
| 1 | Inter frame header and reference header state; probe and `HeaderReader` through inter | 4 |
| 2 | Reference store, CDF and segment inheritance, inter syntax, spatial MV prediction | 10 |
| 3 | Motion field storage and estimation, temporal MV candidates | 4 |
| 4 | Translational MC (single, compound average and distance, scaled), skip mode, inter LF | 8 |
| 5 | Wedge and difference weight compound, inter-intra | 5 |
| 6 | OBMC, local and global warp; feature removed; whole-stream gate | 7 |
| 7 | SIMD MC kernels, AVX2 and NEON, `simd_mc` fuzz target | 8 |

Total: about 46 days.

**Step 1. Header and reference header state.**
Scope: section 3.3; `RefInfo` gains `saved_gm_params` and `saved_order_hints`; the
`InterFrame` refusal moves from `FrameHeader::parse` to the decode path, so `probe()` and
`HeaderReader` read whole inter streams; doc updates in `src/lib.rs`, `src/error.rs`,
`src/facts.rs`, `docs/design.md`.
Files: `src/header.rs`, `src/decoder.rs`, `src/facts.rs`, `src/lib.rs`, `src/error.rs`,
`tests/parity/run.sh`, `docs/design.md`, `docs/parity.md`.
Must pass: pixel gate unchanged (same counts); the header pass on all 289 streams, the frame
count equal to the `.md5` line count for the 240 libaom vectors, in particular
`frames_refs_short_signaling`, `resize/*` and `svc-*`; header unit tests for each new element.

**Step 2. Reference store and inter syntax.**
Scope: `RefFrame` and the reference snapshot (3.1), ledger charges (3.2), CDF load / save and
frame-end CDFs, previous segment map, inter CDFs and syntax (3.4), `find_mv_stack` without the
temporal scan, 7.10.3, 7.10.4 (3.5), intrabc moved onto it, the inter barrier in the batch
(3.11), the `unstable-inter` feature and its oracle build. Under the feature, a frame with
`use_ref_frame_mvs = 1` is `InterFrame`.
Files: `src/decoder.rs`, `src/frame.rs`, `src/tile.rs`, `src/ctx.rs`, `src/cdf.rs`,
`src/cdf_tables.rs`, `src/consts.rs`, `src/mvpred.rs` (new), `src/intrabc.rs`, `Cargo.toml`,
`.github/ci/Dockerfile`, `.github/workflows/ci.yml` (clippy and tests with the feature),
`tests/parity/run.sh`.
Must pass: intra gate unchanged (intrabc vector and AVIF files bit-exact); syntax pass with zero
failed exits on every frame it reaches in the libaom vectors and the profile 0 dav1d-test-data
streams; floor of syntax-checked frames pinned.

**Step 3. Motion field.**
Scope: 7.19 at frame end, 7.9 as a frame stage, temporal scan and sample in `find_mv_stack`.
Files: `src/mvpred.rs`, `src/mfmv.rs` (new), `src/decoder.rs`, `src/frame.rs`.
Must pass: syntax pass with zero failed exits on every frame of every profile 0 stream, including
`av1-1-b8-06-mfmv`.

**Step 4. Translational motion compensation.**
Scope: `src/mc.rs` with 7.11.3.1 to 7.11.3.4 and 7.11.3.15, compound average, the general
`compute_prediction` without OBMC and masks, skip mode prediction, 7.14 reference and mode
deltas, `is_smooth`; `predict_intrabc` replaced. Blocks with OBMC, warp, a masked compound or
inter-intra make the frame `InterFrame`.
Files: `src/mc.rs` (new), `src/intrabc.rs`, `src/predict.rs`, `src/tile.rs`, `src/lf.rs`,
`src/ctx.rs`, `tests/parity/run.sh`.
Must pass: intra gate unchanged; pixel pass with no mismatch against `.md5`, aomdec and dav1d on
every frame it outputs; `resize/*` and `svc-L2*` exercise scaled references as far as they
decode; floor of compared inter frames pinned.

**Step 5. Masked compound and inter-intra.**
Scope: 7.11.3.11 to 7.11.3.14, wedge tables, inter-intra with the intra predictors.
Files: `src/mc.rs`, `src/predict.rs`, `src/consts.rs`.
Must pass: pixel pass, no mismatch, floor raised.

**Step 6. OBMC and warp; inter on by default.**
Scope: 7.11.3.5 to 7.11.3.10, global warp; the `unstable-inter` feature and its second oracle
build removed; `InterFrame` only for profile 1 and 2; `docs/threading.md`, `docs/limits.md`,
`docs/design.md`, `docs/parity.md` updated; floors pinned from the run.
Files: `src/warp.rs` (new), `src/mc.rs`, `src/tile.rs`, `src/decoder.rs`, `Cargo.toml`,
`.github/ci/Dockerfile`, `.github/workflows/ci.yml`, `tests/parity/run.sh`, docs.
Must pass: all 240 libaom vectors whole stream against `.md5`, aomdec and dav1d (the known
layer difference for `svc-L2*` kept as in `docs/parity.md:94`); the 49 dav1d-test-data streams
against dav1d (profile 1 and 2 streams to their first inter frame); `--threads 1` equal to
default threads; `tiers` and `parity-arm64` green.

**Step 7. SIMD motion compensation.**
Scope: section 3.12; `av1::fuzzing::mc` and the `simd_mc` target; `docs/fuzzing.md`,
`docs/safety.md`, `docs/benchmarks.md`.
Files: `src/simd/mc/{mod,avx2,neon}.rs`, `src/simd/mod.rs`, `src/mc.rs`, `src/fuzzing.rs`,
`tests/fuzz/fuzz_targets/simd_mc.rs`, `tests/fuzz/Cargo.toml`.
Must pass: the whole-stream gate with each tier (`AV1_SIMD=scalar`, `avx2`, best) byte-equal on
x86_64 and NEON against scalar on aarch64; `simd_mc` clean in the weekly fuzz run.

## 6. Risks and open questions

Each has the default this plan takes until the evidence says otherwise.

1. Profile 1 and 2 inter. The code is generic over subsampling and bit depth, and the corpus
   has 4:2:2, 4:4:4 and 12-bit dav1d-test-data streams. Default: keep `InterFrame` for them;
   lifting it is one follow-up step gated by those streams against dav1d.
2. When to check the reference scale limits. Default: at the header, for all seven references,
   `Invalid` on failure. To check: what dav1d does (`src/decode.c`, `dav1d_submit_frame`) and
   whether any corpus stream names an out-of-range reference it never uses.
3. Error resilient frames whose `ref_order_hint` does not match a slot. Default: follow the
   spec text (slot invalid, a later reference to it `Invalid`). To check: the 5.9 text after
   `ref_order_hint[ i ]`, and libaom and dav1d, which may fill such a slot with a grey frame;
   if both oracles do the same thing there, match it.
4. Layer output of `svc-L2*` once the upper layer decodes. Default: the current layer selection
   (`Options::all_layers`); compare with whichever oracle uses the same rule and update
   "Known oracle differences" in `docs/parity.md`.
5. Oracle disagreement on an inter stream (dav1d 1.0.0 against libaom 3.6.0). Default: the
   `.md5` published with the vector decides; record the stream as a known difference.
6. Desync that still exits cleanly in the syntax pass. Low probability, and steps 4 to 6 compare
   pixels per frame, which is the real gate.
7. 8K memory (section 3.2). Default: keep `u16` reference planes and the 1 GiB default; document
   that 8 distinct 8K references need a larger `max_alloc`.
8. `MotionFieldMvs` follows the spec shape (one field per reference type) rather than a compact
   single field. Default: spec shape; compact only if a profile shows it matters and the result
   is bit-identical.
9. Saved MV granularity of 8x8 (section 3.1) rests on 7.9.2 reading only odd 4x4 positions.
   To check when writing step 3; fall back to per 4x4.
10. Prediction scratch per tile decoder (about 220 KB). Default: charged to the ledger, unlike
    the 27 KB of fixed tile state that is not.
11. Frame-end CDFs with threaded tiles: the `context_update_tile_id` tile's exit CDFs must leave
    the worker. A threaded and a serial decode of a multi-tile inter stream must match; the
    `--threads 1` gate catches it.
12. Batch barrier cost: inter streams lose the frame overlap intra streams have. Default: accept;
    tile and filter parallelism remain.

## 7. What an inter encoder reuses

The encoder lives in `src/enc/` and calls the decoder's code, so its reconstruction is the
decoder's by construction (`docs/encoder.md:32-34`, `docs/encoder-plan.md:8-10`). An inter
encoder needs, and this design provides:

- `src/mc.rs` and `src/warp.rs` as free functions on plain arguments (planes, strides, sizes,
  MV, filter, rounding), callable for motion search and for the final reconstruction.
- `find_mv_stack`, 7.10.3, 7.10.4 and 7.9 in `src/mvpred.rs` / `src/mfmv.rs` as free functions
  over `FrameState` and the reference store, so the encoder derives the same candidate lists and
  contexts it must code against.
- Inter syntax contexts in `src/ctx.rs`, not in `TileDecoder`.
- `FrameState` holding every inter decision (refs, MVs, modes, filters, compound and motion
  mode), which the filters read, as the intra encoder already does for intra decisions.
- `RefFrame` and `RefInfo` as the encoder's reference store; frame CDF setup in one function
  that `src/enc/api.rs:519-520` (which today repeats the decoder's two CDF inits) also calls.
- `FrameHeader` fields for every inter syntax element, so a header writer mirrors the parser.

The risk this guards against: a bug shared by encoder and decoder (MV clamping at frame edges,
temporal candidates, loop filter deltas) passes an encoder round trip while real decoders
drift. The whole-stream dav1d, aomdec and `.md5` gate of step 6 is what catches it, so it must be
green before an inter encoder ships.
