# Inter frame decoding: design and plan

Status: design note. Steps 1 to 7 are implemented ("As built (step 7a)", "As built (step 7b)"):
profile 0 inter frames decode by default. Of step 8 (SIMD motion compensation), the
translational prediction is (`src/simd/mc`, 8 and 10 bit, unscaled); the rest is not. Section
numbers are those of the AV1 Bitstream & Decoding Process Specification
(https://aomediacodec.github.io/av1-spec/).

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
  outside the scale limits: `Error::Invalid` at the frame header (conformance requirements on
  `ref_frame_idx[ i ]` and on the frame size with references, 6.8.2 and 6.8.6).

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
  screen content tools, `current_frame_id`, `order_hint`, `refresh_frame_flags`,
  `ref_order_hint[]` in error resilient mode (`:474-481`), `tile_info`, quantization, delta q /
  lf, loop filter, CDEF, LR, `tx_mode`, `reduced_tx_set`, film grain (`:834`).
- `force_integer_mv` is not general: the coded bit is read and dropped, and the field is `true`
  for every frame (`:436-439`), which is right only while inter frames are refused.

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
  `transform_tree` (`src/coef.rs:269`, `:392`, `:575-601`). The arrays they work on,
  `inter_tx_sizes` and `tx_types`, are allocated only with `allow_intrabc`
  (`src/frame.rs:641-644`).
- `src/intrabc.rs` holds a reduced `find_mv_stack` (`:80`), its scans (`:134-208`),
  `assign_mv` (`:228`), `read_mv` fixed to the intrabc MV context (`:250`),
  `read_mv_component` without the fractional bits (`:267`) and `compute_prediction` (`:299`).
  Its module doc (`:1-19`) lists what an intra frame lets it leave out.
- `predict_intrabc` (`src/predict.rs:685`) is a scalar separable 8-tap filter with the bilinear
  table (`:649`) on a stack buffer of `(IBC_MAX + 7) * IBC_MAX` `i32`, `IBC_MAX = 128`
  (`:669`), reading and writing `CurrFrame`. Step 5 removed it (section 3.6).
- `FrameState` (`src/frame.rs:191`) has one reference (`ref_frames0`) and one MV per 4x4
  (`mvs`, only with `allow_intrabc`), and `prev_segment_ids` deliberately empty (`:200`).
- CDFs: the MV CDFs exist with an MV context dimension of 2 (`src/cdf.rs:116-124`), as do the
  inter transform type CDFs; every other inter CDF is missing from `src/cdf.rs` and
  `src/cdf_tables.rs`.

Filters: `src/lf.rs` keys the skip rule on `ref_frames0` (`:243-262`, `:440`), which is the
spec's `RefFrames[ ][ ][ 0 ] <= INTRA_FRAME` test, but `filter_level` adds only the intra
reference delta (`:526`): no per-reference delta, no mode delta. With `delta_lf_present` equal to
0 the level does not come from `filter_level` at all, but from a table with one level per segment
(`:150`, `:172`, read at `:303`). CDEF reads only `skips` (`src/cdef.rs:110`, `:160`).
`ctx::is_smooth` (`src/ctx.rs:782`) reads `uv_modes` without the
`RefFrames[ ][ ][ 0 ] > INTRA_FRAME` test of 7.11.2, which only matters once a neighbour can be
an inter block.

Threading: tiles of a frame run in parallel except with `allow_intrabc` (`splits`,
`src/decoder.rs:1566`); `decode_temporal_units` overlaps whole frames, which is valid only
because every frame is self-contained (`docs/threading.md`, "Frames of a batch"). A tile on a
thread decodes as tile (0, 0) of a state of its own size (`FrameState::new_tile`,
`src/decoder.rs:1766-1777`), so its block positions, `mi_rows` and `mi_cols` are those of the tile;
only `read_lr` adds the tile's origin in the frame (`src/tile.rs:1655`).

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
    segment_ids: Option<Arc<Vec<u8>>>, // SavedSegmentIds, one per 4x4; None = all 0
}
store: [Option<Arc<RefFrame>>; NUM_REF_FRAMES]
```

- 7.19 writes `MfRefFrames` and `MfMvs` for every 4x4, but the projection process (7.9.2) reads
  only `row = 2 * y8 + 1`, `col = 2 * x8 + 1`, and the note at the end of 7.19 says that only odd
  rows and columns affect decoding. `MiRows` and `MiCols` are even, so one entry per 8x8 is exact
  and four times smaller.
- An intra frame (`FrameIsIntra`) stores no MV field: 7.9.2 never projects from a `KEY_FRAME` or
  `INTRA_ONLY_FRAME` reference, so its field would never be read.
- MVs are stored as `i16`. `|Mv| < 2^14` is a conformance requirement (`is_mv_valid` in the
  assign MV semantics), not something the syntax guarantees, so `assign_mv` checks it and returns
  `Error::Invalid` before the value is narrowed: no wrap and no clamp on hostile input. Saved MVs
  are smaller still (7.19 drops those above `REFMVS_LIMIT`). Arithmetic on MVs is `i32`.
- Segment map. A frame with `segmentation_enabled = 0` has `SegmentIds` all 0; it stores `None`.
  With `segmentation_enabled = 1` and `segmentation_update_map = 0`, the wrapup (7.4, after
  loop restoration and 7.19, before 7.20) sets `SegmentIds` to the whole `PrevSegmentIds`.
  That is not what the blocks stored while decoding (each stores the minimum over its area), so
  the saved map must be the previous map: the new `RefFrame` takes a clone of that `Arc`. The loop
  filter still reads the ids the blocks stored, because it runs before this rule.
- `show_existing_frame` of a key frame (7.21 then 7.20 with all slots) is one `Arc` clone into
  every slot, as `src/decoder.rs:1126-1127` does now.

A frame commonly refreshes a slot it also predicts from. So it decodes from a snapshot of its
references, both halves, indexed like `ref_frame_idx`: 7 `RefInfo` and 7 `Arc<RefFrame>` (the slot
that `primary_ref_frame` names is one of them, `ref_frame_idx[ primary_ref_frame ]`).

- Header half: the state before the frame's own update. The serial path updates `self.refs` after
  the decode (`src/decoder.rs:1207`), but `queue_frame` updates it when the frame is queued, before
  the decode (`:580-581`). A decode that read `self.refs` would, only with `max_threads` above 1,
  take the frame's own size, type and order hints for those of the reference it replaces (scaling,
  `is_scaled`, the `MiRows` and `MiCols` test of the segment map, 7.9). So the batch path takes the
  snapshot from `QueuedFrame.refs`, the copy made before the update.
- Pixel half: taken from `self.store` before `empty_slots` runs, in both paths (`:1181`, `:654`).
  It keeps the reference alive until the frame is done, and the reuse of the emptied buffers stays
  correct (`Arc::get_mut` fails while the snapshot holds it, so a new allocation is made).

Reuse. `tests/alloc.rs` (`second_unit_after_recycle_allocates_nothing`) requires that a repeated
intra unit allocates nothing, and every stored frame now has a CDF copy, perhaps an MV field and a
segment map. So `empty_slots`, which recovers only the planes and their `Arc` today, hands back the
whole `RefFrame` when nobody else holds it, and the new frame fills it in place: the CDFs are
copied into the same box (`save_cdfs`, `src/cdf.rs:194`, makes a new one), and the MV field and an
unshared segment map keep their buffer and charge when the size is the same.

### 3.2 Memory accounting

Every allocation above goes through the existing ledger (`src/ledger.rs`), charged before it is
made. Per slot frame (4:2:0, `u16` samples, `W x H` luma): planes `3 W H` bytes, MV field
`W H / 64 * 5` (padded to 6), segment map `W H / 16`, CDFs fixed (the same `CdfContext` the tile
decoders copy). Per current frame, on top of what `docs/limits.md` lists: the inter mode info
arrays (second reference, two MVs, interpolation filters, motion mode, compound and inter-intra
flags, skip mode, `InterTxSizes`, `TxTypes`; about 18 bytes per 4x4, so 1.1 bytes per pixel),
`MotionFieldMvs` (7.9 keeps one field per reference frame type: 7 x 4 bytes per 8x8, under 0.5
byte per pixel), the previous segment map, and per tile decoder a prediction scratch (two 128x128
`i32` predictions, the filter intermediate, a mask; about 220 KB), charged with the tile decoder.

Worst case: 8 distinct slot frames plus the current frame's working set (`CurrFrame`, `CdefFrame`,
the upscaled and `LrFrame` planes) plus the output frames of the unit, `(8 x 3 + 4 x 3 + 2) W H`
bytes of samples, and about `3 W H` of side data (MV field and segment map of 8 slots, inter mode
info, `MotionFieldMvs`, the previous segment map): about `41 W H`. For 4K (3840x2160) that is
about 340 MB, inside the 1 GiB default `max_alloc` (`src/limits.rs:40`). For 8K (7680x4320) it is
about 1.36 GB, so a stream
that keeps 8 distinct 8K references is `AllocLimit` at the default and needs a larger
`max_alloc`; the docs say so. The frame fails with `AllocLimit` before its tile decode or at the
wrapup, which allocates `CdefFrame` and the exact-size planes after the tiles
(`src/decoder.rs:1678`, `:1697`), and never after passing the limit, as now (`docs/limits.md`).

### 3.3 Frame header completion

`FrameHeader::parse` follows `uncompressed_header()` (5.9) in full:

- The `InterFrame` return at `src/header.rs:403-405` goes. `frame_is_intra` is computed.
  `Error::InterFrame` moves to the decode path (`Decoder::finish_frame` / `queue_frame`), and
  from step 7 on is returned only for profile 1 and 2 sequences.
- `primary_ref_frame` is read when the spec reads it (not intra, not error resilient); with a
  slot named, `load_cdfs`, `load_previous()` (loop filter deltas, `FeatureData`) and
  `load_previous_segment_ids()` use it, and the slot must be valid (`Invalid` if not). The
  previous segment map is used only when `segmentation_enabled` is 1 and the slot has the same
  `MiRows` and `MiCols`; otherwise it is all 0.
- `force_integer_mv` has three sources: the coded bit when `allow_screen_content_tools` is 1 and
  `seq_force_integer_mv` is `SELECT_INTEGER_MV`; `seq_force_integer_mv` when
  `allow_screen_content_tools` is 1 otherwise; 0 when `allow_screen_content_tools` is 0. Then it is
  1 if `FrameIsIntra`. Today's constant `true` (`src/header.rs:439`) would skip the
  `allow_high_precision_mv` bit of every inter frame and desync the header.
- `refresh_frame_flags` is `allFrames`, and not read, for a `SWITCH_FRAME` as for a shown
  `KEY_FRAME`; every other frame reads `f(8)`. Today's code (`src/header.rs:466-470`) reads the
  8 bits unless the frame is a shown key frame.
- The `ref_order_hint[ ]` loop runs when `!FrameIsIntra || refresh_frame_flags != allFrames` (and
  `error_resilient_mode && enable_order_hint`). Today's condition (`src/header.rs:474`) lacks the
  `!FrameIsIntra` term, which an intra-only decoder does not need. Without it, a `SWITCH_FRAME`,
  or an error resilient `INTER_FRAME` that refreshes every slot, skips `8 x OrderHintBits` bits
  and desyncs.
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
- `SWITCH_FRAME`: `frame_size_override_flag = 1` and `error_resilient_mode = 1` (neither read),
  plus the two rules above. No corpus file name points to a switch frame, so a unit test on a
  hand-built header covers it.
- Checks: every `ref_frame_idx` slot valid with the sequence's bit depth and subsampling; for all
  seven references, used by a block or not, the scale limits that 6.8.6 requires once the frame
  size is known (`2 * FrameWidth >= RefUpscaledWidth`, `FrameWidth <= 16 * RefUpscaledWidth`, the
  same for heights).
- `FrameFacts` (`src/facts.rs`) and `FrameInfo` report inter frames like any other; the
  `Frame::frame_type` doc (`src/lib.rs:229`) widens to 0 to 3.

### 3.4 Inter mode info syntax

`decode_block` calls `intra_frame_mode_info` when `FrameIsIntra`, else a new
`inter_frame_mode_info` (5.11): `inter_segment_id( 1 )` (with `seg_id_predicted` and the previous
segment map), `read_skip_mode`, `read_skip` (not read when `skip_mode` is 1), then
`inter_segment_id( 0 )` when `SegIdPreSkip` is 0 (the usual place where the id is read), `Lossless`
from that id, `read_cdef`, `read_delta_qindex`, `read_delta_lf`,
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
  predicted CDF. Partition needs nothing new: the spec has one set
  (`Default_Partition_W8_Cdf` to `Default_Partition_W128_Cdf`) for every frame type.
- `FrameState` gains `ref_frames1` and `mvs: Vec<[[i16; 2]; 2]>` in step 3, whose scans and 7.19
  read them, and in step 4 `interp_filters`, `comp_group_idxs`, `compound_idxs`, `skip_modes`,
  written by `fill_rows` (`src/tile.rs:418`) like the others.
  `Shape` (`src/frame.rs:292`) gains an `inter: bool`, so an intra frame allocates none of them
  but `mvs`, and that only with `allow_intrabc`. The previous segment map is the frame's, shared
  read-only by its tiles (section 3.11). Where `ref_frames1` is not allocated (every intra frame),
  `RefFrames[ ][ ][ 1 ]` reads as `NONE`, which the general `find_mv_stack` relies on for intrabc.
- `inter_tx_sizes` and `tx_types`, like `mvs`, are allocated today only with `allow_intrabc`
  (`src/frame.rs:641-644`). The condition becomes `allow_intrabc || !FrameIsIntra`: in every inter
  frame `txfm_split_ctx` (`src/tile.rs:1597`) and `transform_tree` (`src/coef.rs:316`) index the
  first, and the chroma transform type of an inter block (`src/ctx.rs:717`) reads the second.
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
  (`read_motion_mode`), so they land here, before the syntax that reads them (step 3). The clamps
  move here from `src/intrabc.rs:116-131`, where they use tile values; they, the global MVs and the
  motion field lookup take frame positions (section 3.11).
- `src/intrabc.rs` keeps only the intrabc specifics (`assign_mv` default vector,
  `INTRABC_DELAY_PIXELS`) and calls the general `find_mv_stack` with `INTRA_FRAME`. The intra
  parity gate (the intrabc vector `av1-1-b8-16-intra_only-intrabc-extreme-dv` and the
  screen content AVIF files) proves the move changes nothing.
- 7.19 runs at the end of every inter frame (in the wrapup, before the slots are updated) and
  fills the `RefFrame` MV field; intra frames skip it (section 3.1). 7.9 (projection from
  `LAST_FRAME`, `BWDREF_FRAME`, `ALTREF2_FRAME`, `ALTREF_FRAME`, `LAST2_FRAME` with
  `MFMV_STACK_SIZE`, `MAX_OFFSET_*`, `MAX_FRAME_DISTANCE`) runs as a frame stage
  before the tiles when `use_ref_frame_mvs` is 1, writing
  `MotionFieldMvs[ ref ][ y8 ][ x8 ]` (first filled with the invalid value `-1 << 15`), which
  tiles read shared. A source whose `RefMiRows` or `RefMiCols` differ from the frame's, or whose
  type is `KEY_FRAME` or `INTRA_ONLY_FRAME`, is not projected and does not count against
  `refStamp` (7.9.2). The stage checks `cancel` per row.
- Order hints wrap at `OrderHintBits`, so every comparison and distance in 7.8, 7.9, 7.19, skip
  mode, the sign biases and the distance weights goes through one `get_relative_dist`, never a
  plain subtraction.

### 3.6 Inter predictor

A new `src/mc.rs` holds 7.11.3 as functions on plain arguments (source plane and stride, the
reference's size, block position and size, MV, filter, rounding), not `TileDecoder` methods,
so the encoder can call them. The block's position in the frame, which scaling and warp use, and
the position its samples are written to in the tile's planes are separate arguments (section 3.11).

- Block inter prediction (7.11.3.4) with the rounding variables (7.11.3.2) and MV scaling
  (7.11.3.3). The scalar code is the spec's general form: per-sample position stepping with
  `xStep` / `yStep` and `SCALE_SUBPEL_BITS`, which covers unscaled and scaled references and
  superres in one path; the unscaled case is a fast path in SIMD only. Filter choice: the six
  `Subpel_Filters` with the 4-tap variants for widths or heights of 4 and below, dual filter per
  direction. Only the bilinear one exists today (`src/predict.rs:649`); the other five are
  transcribed into `src/consts.rs`. References are read with the spec's clamp to
  `[0, lastX] x [0, lastY]`, with `lastX` and `lastY` given by the caller; the stored reference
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
  shear, resolve divisor, block warp per 8x8. `src/consts.rs` had only the sizes of the divisor
  table (`DIV_LUT_*`), so `Div_Lut[ 257 ]` and `Warped_Filters[ 193 ][ 8 ]` are transcribed too.
  `useWarp` follows 7.11.3.1 for each plane block: 0 when `w < 8`, `h < 8` or `force_integer_mv`
  is 1; else local when `motion_mode` is `LOCALWARP` and `LocalValid` is 1 (after the shear
  check); else global when the mode is `GLOBALMV` or `GLOBAL_GLOBALMV`, the model is above
  `TRANSLATION`, the reference is not scaled and `globalValid` (its shear check) is 1.
- Skip mode: two refs (`SkipModeFrame`), `NEAREST_NEARESTMV`, compound average.
- Intra block copy uses the same block inter prediction with reference `CurrFrame` (refIdx -1)
  and the bilinear filter; `predict_intrabc` goes. Its `lastX` and `lastY` come from
  `MiCols * MI_SIZE` and `MiRows * MI_SIZE` (7.11.3.1), not from the frame size, so `CurrFrame`
  keeps its size in whole mode info units, as `src/intrabc.rs` uses it today.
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
- The level table of `Lines` (`src/lf.rs:150`, `:172`), used when `delta_lf_present` is 0, returns
  before `filter_level` is reached (`:303-314`), so it would drop both deltas. It becomes
  `[segment][ref][modeType]` (8 x 8 x 2), and `Lines::level` indexes it with the `RefFrames[ 0 ]`
  and `modeType` of the block it is asked for, the current one or the previous one. A reference of
  `INTRA_FRAME` or below is intra and ignores `modeType`.
- `LoopfilterTxSizes` is written per transform block also when the block is skipped (5.11.34 and
  the transform block syntax): `TX_4X4` when `Lossless`, else `get_tx_size( plane, TxSize )` for
  chroma, `TxSize` for the luma of an intra block, and for the luma of an inter block the leaf of
  `transform_tree` (5.11.36), which comes from `InterTxSizes`. `TxSize` is only the last leaf read,
  so it is wrong for an inter block whose parts split differently; it equals the leaf when the
  block is skipped (the largest size of the block). The write in `transform_block`
  (`src/coef.rs:520`) already stores the size it is given, so it needs no change.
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
  `PrevGmParams`), and the `ref_order_hint[ ]` loop, with the condition corrected as in section
  3.3, marks a slot invalid on mismatch. A later reference to an invalid slot is `Invalid`
  (section 6 has the alternative of Annex C).
- `frame_refs_short_signaling`: the set frame refs process (7.8) on `RefInfo` order hints. The
  dav1d-test-data stream `8-bit/features/frames_refs_short_signaling.ivf` is in the corpus.

### 3.10 Robustness

- No `unwrap`: every array access by block position is checked or proven in range by
  construction (`fill_rows` clamps to the frame); positions into references are `i64` and
  clamped as the spec clamps them; MV sums are `i32`, clamped where the spec clamps, and a block
  MV outside `(-2^14, 2^14)` is `Invalid` (section 3.1).
- Allocation sizes are `checked_mul` / `checked_add` from `mi_rows`, `mi_cols` and plane sizes,
  as for the intra arrays.
- `cancel` is checked before each OBU and tile (now), per superblock row in tiles (now), and per
  row of the motion field stage (new).

### 3.11 Threading

- Inside a frame: tiles stay independent in an inter frame. Spatial candidates, OBMC neighbours
  and warp samples use `AvailU` / `AvailL` and `is_inside`, which stop at the tile edge;
  references, the previous segment map and `MotionFieldMvs` are read-only and shared. The existing
  team runs them, each tile state (`FrameState::new_tile`, `src/frame.rs:465`) gaining the inter
  arrays. The motion field stage runs before the tile stage (one thread first; split by rows if a
  profile shows it matters).
- Tile coordinates. A tile state counts from its own origin (`mi_row0`, `mi_col0`), and its
  `mi_rows` and `mi_cols` are the size of the tile. That is exact for intra decode, and in an inter
  frame for neighbour scans, `is_inside`, parities, 64x64 checks, and every read and write of the
  tile's own mode info arrays and `CurrFrame`. These inter processes need the position in the
  frame, `MiRow + mi_row0` and `MiCol + mi_col0`, and take `MiRows` and `MiCols` from
  `FrameHeader`, never from the tile state:
  - `clamp_mv_row` and `clamp_mv_col` (5.11.53, 5.11.54);
  - the setup of the global MVs (7.10.2.1);
  - the index into `MotionFieldMvs` (7.10.2.6; its `is_inside` test stays in tile coordinates);
  - the index into `PrevSegmentIds`, whose stride is the frame's `MiCols`;
  - the position given to MV scaling (7.11.3.3), in samples of the plane, for the block, its
    sub8x8 chroma parts and the OBMC predictions;
  - warp: `midX` and `midY` of the candidates (7.10.4) and of the block (7.11.3.8, where the clamp
    of the translation makes the result depend on them), and the source position of block warp
    (7.11.3.5), local and global.

  `FrameState::merge_tile` (`src/frame.rs:507`) must also copy `ref_frames1`, and `mvs` with both
  vectors, because 7.19 reads them after the tiles; the other arrays the filters read are copied
  today. `docs/threading.md:171-173` ("Everything the decode takes from frame position is the same
  in tile coordinates") and the doc comment of `FrameState` (`src/frame.rs:185-189`) are right for
  today's intra tiles and wrong for inter ones; step 4, which lands threaded inter tiles, must
  correct both.
- Across frames: an inter frame is a barrier in `decode_temporal_units`: the batch flushes before
  it and again as soon as it is queued (`batch_obu`, `src/decoder.rs:505`, flushes today only for a
  barrier or a full queue). So the inter frame decodes alone with all `max_threads`, from the
  snapshot of section 3.1, and intra frames after it batch again.
  `is_barrier` (`src/decoder.rs:527-542`) looks only at `OBU_FRAME_HEADER` and
  `OBU_REDUNDANT_FRAME_HEADER`, for `show_existing_frame`; it must also look at `OBU_FRAME`, and
  in all three treat `frame_type` 1 or 3 (the two bits after `show_existing_frame`) as a
  barrier, unless `reduced_still_picture_header` is 1. Output is unchanged for every thread
  count, which the existing `--threads 1` gate and `frames_threads` fuzz target check.
  Frame-parallel inter decoding (a dependency graph with row progress) is a non-goal.

### 3.12 SIMD

Scalar first: every step up to 7 is scalar only, and the scalar code is the reference. Then a new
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
`86_decode_model`, `frames_refs_short_signaling`, `resize`, `svc`, `cdfupdate`). The pixel gate
already accepts class `inter` as a stop (`tests/parity/run.sh:134`), so every step before the last
keeps it green with the same or higher counts.

Which coding tools each libaom vector uses is not recorded in the repo. libaom's encoder is
expected to turn on most of them by default (reference frame MVs, OBMC, warp, masked compound,
inter-intra); that is not measured here. So a gate that only says "no mismatch in what was
decoded" could pass on almost no inter frame. The plan therefore lands the whole syntax first
(step 4), and the syntax pass measures the tools. The expected counts of the pixel steps come from
that measurement, never from the run that has to pass them.

Checks added over the series:

- Header pass (step 1): the `info` mode of `run.sh` (`oracle --info`, `probe`) on whole streams,
  run next to the pixel gate. Against dav1d, for every stream: the y4m size must equal the header
  plus the sum over the shown frames of each frame's own size. Today `run.sh:163-168` multiplies
  the size of the first shown frame by the count, which fails on `resize/*` and `svc-L2*`, where
  sizes change inside the stream. `probe` applies no layer selection, and neither does dav1d by
  default. Against `.md5`, for the libaom vectors other than `svc-L2*`: the shown-frame count
  equals the line count. `svc-L2*` is left out there because `probe` counts the frames of both
  layers and libaom outputs one layer (`docs/parity.md:94`). The dav1d-test-data streams have no
  `.md5`.

  A parser that stops early must not pass. Today it can: `run.sh:162` gives dav1d `--limit` with
  av1-rs's own count, and `:134` accepts a stop of class `inter`. So in `info` mode dav1d runs
  without `--limit`, and any `.err` of a stream or of an extracted AVIF item is a failure, class
  `inter` included. The existing exceptions (`poc_*`, `_tile_shared_in_dimg`) stay, and `.avif`
  inputs keep today's rule: `oracle --info` decodes them (`examples/oracle.rs:24`), and a layered
  item stops there with `inter` until step 7. The pixel gate also accepts `inter` until step 7.
- Expected counts (step 1): the header pass that passed these checks is written to
  `tests/parity/stream-counts.txt`: per stream and extracted item, the profile, the coded frames,
  the shown frames, the temporal units with a shown frame, and the shown frames before the first
  inter frame. Steps 4 and 7 take their expected values from this file. The `.info` line gains a
  `show_existing_frame` flag (today it counts as any shown frame, `examples/oracle.rs:283`) and the
  number of its temporal unit, which `HeaderReader` gives.
- What the header pass proves: only the elements up to the frame size. A slip after it, or a wrong
  `ref_frame_idx` that does not change the size, stays inside the header, because the next one
  starts at an OBU boundary. Unit tests prove the rest (step 1):
  - `inter_header_ends_at_the_exact_bit`: hand-built headers for each element after the frame size,
    with the value and the bit position at the end of the header;
  - `short_signaling_matches_the_worked_case`: a 7.8 case worked by hand from the spec text,
    compared on all seven `ref_frame_idx`;
  - `global_motion_starts_from_prev_gm_params`: `primary_ref_frame` names a slot whose
    `SavedGmParams` are not the defaults, against the same bits with `PRIMARY_REF_NONE`;
  - `force_integer_mv_has_three_sources`: an inter frame for each source of section 3.3, with the
    value and the bit position.
- Tile exit report (step 2): an oracle built with the hidden cargo feature `unstable-inter` counts
  the tiles whose symbol decoder exit (8.2.4, `SymbolDecoder::exit`, result ignored today at
  `src/tile.rs:637`) fails the trailing bit and padding check. libaom enforces that check: in
  v3.6.0 `check_trailing_bits_after_symbol_coder` (`av1/decoder/decodeframe.c:2632-2653`) marks the
  tile corrupted, and the frame fails with "Failed to decode tile data" (`:2846-2849`). dav1d 1.0.0
  only refuses a read well past the end of the tile (`src/decode.c:2810`). The comment at
  `src/tile.rs:635-636` says that neither enforces it; step 2 corrects it. So a failed exit in a
  stream that aomdec decodes to the end is a bug of av1-rs. `run.sh` may list a stream as an
  exception only if aomdec rejects it too, run on the whole stream, and the list is expected to be
  empty. The first run is on the intra frames that decode today.
- Syntax pass (step 4): the same oracle decodes inter frames with prediction set to mid-grey
  (from step 5, with `--syntax`, only the blocks with a tool of a later step; section 5).
  AV1 parsing does not depend on sample values, only on syntax state (MVs, refs, segment map,
  CDFs), so a clean exit on every tile is a strong desync test. Gate: the number of frames decoded
  in each profile 0 stream equals its coded frames in `stream-counts.txt` (so the expected value is
  known before the step is written), no error, and no failed exit outside the exceptions of step 2,
  whose rule also holds for inter tiles.
- Thread counts (step 4 on): the `unstable-inter` oracle runs with `--threads 1` and with default
  threads, and both must give the same output and reports, as the default build does today
  (`run.sh:110-111`, `:217`). This is the check of the tile coordinates and of the header half of
  the snapshot (section 3.1): both go wrong only with `max_threads` above 1.
- Tool census (step 4): the syntax pass also prints, per frame, the tools its blocks use: scaled
  reference, compound average, distance weights, skip mode, wedge, difference weight,
  inter-intra, OBMC, local warp, global warp, and the number of tiles. From it step 4 commits
  `tests/parity/inter-frames.txt`: per stream, the output frames, and the inter frames decoded
  for them, before the first frame that needs a tool of step 6 or 7. It must also confirm that a
  profile 0 stream has an inter frame of several tiles. If none has, the thread comparison says
  nothing about tile coordinates, the unit tests below are their only cover, and the PR says so.
- Pixel pass (steps 5 to 7): the same oracle, pixels on. A block that uses a tool not yet
  implemented makes the frame `Error::InterFrame`. Gate: every stream outputs exactly the frames
  `inter-frames.txt` gives for that step, all equal to the oracles below. Fallback, only if the
  census finds no inter frame for step 5 or 6: streams made in CI by the `aomenc` of the `oracles`
  image (`.github/ci/Dockerfile:78`) with the tools of the later steps turned off.
- Whole stream (step 7 on): the default build decodes every profile 0 stream to the end; every
  frame against the `.md5`, aomdec and dav1d; `--threads 1` against default threads; the
  `tiers` gate; the same on `parity-arm64`. For profile 0, dav1d and aomdec run without `--limit`
  and class `inter` is a failure; profile 1 and 2 streams keep both. The frame floor is per stream
  and per extracted AVIF item, from `stream-counts.txt`, not one total:
  - profile 0, one layer: the shown frames;
  - profile 0, layered: the shown frames with `--all-layers`, the temporal units with a shown frame
    with the default output (risk 5 has the case of `OperatingPointIdc` equal to 0);
  - profile 1 and 2: the shown frames before the first inter frame.
- Layered streams (`svc-L2*` and the items of the Xiph AVIF files): in steps 5 and 6
  `oracle --all-layers` against dav1d, which outputs all layers by default, because that holds
  also when a stream stops inside a temporal unit. From step 7 on the same, and also the default
  output (highest layer, `src/decoder.rs:947`) against aomdec and, for the libaom vectors, the
  `.md5`. The exclusion at `run.sh:177-180` goes, and the two entries of "Known oracle
  differences" (`docs/parity.md:94`, `:118`) are rewritten.
- AVIF files: `decode_avif` decodes only the coded items of the still image
  (`src/avif.rs:386-414`), not the tracks of an image sequence, so the animated files
  (`colors-animated-*`) keep their one-frame comparison with avifdec. What can change is an item
  that holds an inter frame, such as the Xiph ones: it is `inter` today and not compared as a
  file. From step 7 on those files are compared with both avifdecs like the others, and the
  floors 133 and 134 are raised.
- Unit tests: CDF table spot checks against the spec's defaults; spot checks of `Subpel_Filters`
  and `Warped_Filters` (first, middle and last rows, and every row's sum of 128) and of `Div_Lut`;
  `find_mv_stack` on hand-built neighbourhoods; each 7.11.3 process on small blocks against values
  worked from the spec text; wedge mask symmetry and complement properties.
- Tile origin tests: the same block decoded on a `new_tile` state with a non-zero origin and on the
  frame state gives the same result. Step 3: the clamped MVs (vectors that reach the clamps), the
  global MV, the temporal candidates and the warp samples. Step 4: the predicted segment id, and
  `tiles_decode_the_same_for_every_thread_count` (`src/decoder.rs:2758`) on a multi-tile inter
  frame with `use_ref_frame_mvs` and a previous segment map, at several thread counts against
  `--threads 1`. Step 5: the same two on predicted samples, scaled references included. Step 7:
  OBMC and warp.
- Fuzz: `decode`, `probe`, `frames_threads` and `simd_alloc` cover inter once it decodes, with
  the parity corpus as seeds (`run.sh seeds`, `docs/fuzzing.md:5`), which now reach past the
  first frame. Step 8 adds `simd_mc` (every MC kernel, every tier against scalar, random size,
  position, MV, filter, bit depth, reference near the plane edges).
- Argon: not used (no licence stated, `docs/parity.md:48-50`); unchanged.

## 5. Plan

Each step is one PR, mergeable alone, with every existing gate green. The parity jobs do not run
on pull requests, so each step merges after a green `workflow_dispatch` run of `ci` on its
branch, with the run id in the PR. Estimates are working days.

| Step | Scope | Days |
|---|---|---|
| 1 | Inter frame header and reference header state; probe and `HeaderReader` through inter | 5 |
| 2 | Reference store; CDF and segment map inheritance; tile exit report | 4 |
| 3 | Second reference and MV arrays; MV prediction, motion field; intrabc moved onto it | 7 |
| 4 | Inter CDFs and block syntax, threaded tiles; syntax pass on whole streams; tool census | 7 |
| 5 | Translational MC (single, compound average and distance, scaled), skip mode, inter LF | 8 |
| 6 | Wedge and difference weight compound, inter-intra | 5 |
| 7 | OBMC, local and global warp; feature removed; whole-stream gate | 7 |
| 8 | SIMD MC kernels, AVX2 and NEON, `simd_mc` fuzz target | 8 |

Total: about 51 days.

**Step 1. Header and reference header state.**
Scope: section 3.3, the three sources of `force_integer_mv` included; `RefInfo` gains
`saved_gm_params` and `saved_order_hints`; the `InterFrame` refusal moves from
`FrameHeader::parse` to the decode path, so `probe()` and `HeaderReader` read whole inter streams;
the `info` mode sums per-frame sizes, gives dav1d no `--limit`, fails on any `.err` of a stream,
writes the expected counts and runs in the parity jobs; doc updates in `src/lib.rs`,
`src/error.rs`, `src/facts.rs`, `docs/design.md`.
Files: `src/header.rs`, `src/decoder.rs`, `src/facts.rs`, `src/lib.rs`, `src/error.rs`,
`examples/oracle.rs`, `tests/parity/run.sh`, `tests/parity/stream-counts.txt` (new),
`.github/ci/Dockerfile`, `docs/design.md`, `docs/parity.md`.
Must pass: pixel gate unchanged (same counts); the header pass against dav1d on all 289 streams,
run to their end, `frames_refs_short_signaling`, `resize/*` and `svc-*` included; the `.md5` line
count on the 238 libaom vectors other than `svc-L2*`; header unit tests for each new element, the
four named in section 4 among them, with a hand-built `SWITCH_FRAME` and an error resilient
`INTER_FRAME` that refreshes every slot, both checked for the exact bit position after the header.

**Step 2. Reference store and inheritance.**
Scope: `RefFrame`, its reuse as a whole, and the reference snapshot of both halves (3.1), ledger
charges (3.2), CDF load / save and frame-end CDFs (3.4), the previous segment map with its wrapup
rule (3.1), the inter barrier in the batch with the flush after the frame (3.11), the
`unstable-inter` feature and its oracle build with the tile exit report, the comment at
`src/tile.rs:635`.
Files: `src/decoder.rs`, `src/frame.rs`, `src/tile.rs`, `src/cdf.rs`, `examples/oracle.rs`,
`Cargo.toml`, `.github/ci/Dockerfile`, `.github/workflows/ci.yml` (clippy and tests with the
feature), `tests/parity/run.sh`, `tests/alloc.rs`, `docs/limits.md`.
Must pass: intra gate unchanged; `tests/alloc.rs` with zero allocations for a repeated unit, as
now; unit tests: the frame-end CDFs come from the `context_update_tile_id` tile for one thread and
several, the saved map is the previous one when `segmentation_update_map` is 0, a map of another
size reads as 0, an inter frame is a barrier in each of the three OBU types and is alone in its
flush, the snapshot of a queued frame that refreshes a slot it references holds the old `RefInfo`
and the old `RefFrame`; the tile exit report on today's frames, with no exception that aomdec
decodes. No intra frame inherits CDFs or a segment map, so the real check of this step is the
syntax pass of step 4.

**Step 3. Motion vector prediction and motion field.**
Scope: section 3.5: `find_mv_stack` with the spatial and temporal scans, 7.10.3, 7.10.4, 7.19 at
frame end, 7.9 as a frame stage, `get_relative_dist`, all with the frame positions of section 3.11;
the arrays they read, `ref_frames1` and the two-vector `mvs`, with `Shape::inter` and their copy in
`merge_tile`; intrabc moved onto the general `find_mv_stack`, and the range check of `assign_mv`
(3.1) for its vectors, because this step narrows them to `i16`. What only inter frames call is
compiled under the feature until step 7.
Files: `src/mvpred.rs` (new), `src/mfmv.rs` (new), `src/intrabc.rs`, `src/frame.rs`,
`src/tile.rs`, `src/decoder.rs`, `src/consts.rs`.
Must pass: intra gate unchanged (the intrabc vector and the screen content AVIF files bit-exact
through the general `find_mv_stack`); unit tests on hand-built neighbourhoods and reference MV
fields: order hint wrap, each projection exit, holes left invalid, MVs at the limits, an intrabc
vector with a component of magnitude `2^14` or more is `Invalid`, and the tile origin tests of
section 4.

**Step 4. Inter syntax.**
Scope: section 3.4: inter CDFs, `inter_frame_mode_info` and everything under it, `assign_mv` for
one or two MVs under the same range check, the syntax arrays of `FrameState`, `inter_tx_sizes` and
`tx_types` in every inter frame; inter tiles on threads (3.11), with the correction of
`docs/threading.md:171-173` and of the `FrameState` doc comment; the syntax pass and the tool
census.
Files: `src/tile.rs`, `src/ctx.rs`, `src/cdf.rs`, `src/cdf_tables.rs`, `src/consts.rs`,
`src/frame.rs`, `src/intrabc.rs`, `src/decoder.rs`, `examples/oracle.rs`, `tests/parity/run.sh`,
`tests/parity/inter-frames.txt` (new), `docs/threading.md`.
Must pass: intra gate unchanged; the syntax pass of section 4 on every coded frame of every
profile 0 stream, `av1-1-b8-06-mfmv`, `av1-1-b8-04-cdfupdate`, `av1-1-b8-05-mv`, `svc-*`,
`resize/*` and `issues/*tennis*` included, equal for `--threads 1` and default threads; the tile
origin tests; the census says which stream has a multi-tile inter frame, or that none has. No frame
is skipped for `use_ref_frame_mvs`.

**Step 5. Translational motion compensation.**
Scope: `src/mc.rs` with 7.11.3.1 to 7.11.3.4 and 7.11.3.15, the five missing `Subpel_Filters`,
compound average, the general `compute_prediction` without OBMC and masks, skip mode prediction,
7.14 reference and mode deltas with the level table per segment, reference and mode type,
`is_smooth`; `predict_intrabc` replaced. Blocks with OBMC, warp, a masked compound or inter-intra
make the frame `InterFrame`.
Files: `src/mc.rs` (new), `src/consts.rs`, `src/intrabc.rs`, `src/predict.rs`, `src/tile.rs`,
`src/lf.rs`, `src/ctx.rs`, `tests/parity/run.sh`.
Must pass: intra gate unchanged; the pixel pass with exactly the frames `inter-frames.txt` gives
for this step, against `.md5`, aomdec and dav1d, equal for `--threads 1` and default threads; unit
tests for each process, scaled references and a non-zero tile origin included;
`segment_walk_matches_every_position` (`src/lf.rs:1032`) with all 8 references, both mode types and
random reference and mode deltas in `random_blocks` and `random_layout`. The table must give this
step at least one inter frame on a named stream (the `svc-*` and `resize/*` streams are the likely
ones, to be confirmed by the census). If it gives none, the pixel gate runs on the `aomenc` streams
of section 4 instead, and the PR says so. If OBMC and warp open more frames than masks do, steps 6
and 7 swap their tools.

As built (step 5), where the text above left it open:
- Refusal. A block refuses with `InterFrame` on the census bits of section 4 (`wedge`,
  `diffwtd`, `interintra`, `obmc`, `localwarp`, `globalwarp`; `inter::LATER_STEPS`), so the
  frames refused are exactly those `inter-frames.txt` counts out of step 5. `localwarp` is
  `motion_mode` `LOCALWARP` without the `LocalValid` and shear checks, and `globalwarp` a
  `GLOBALMV` or `GLOBAL_GLOBALMV` block of at least 8x8 on an unscaled reference with a model
  above `TRANSLATION`, without the `globalValid` check: a block that 7.11.3.1 would predict
  without warp after those checks is refused too, until step 7.
- Syntax pass. The oracle's `--syntax` (`Decoder::set_syntax_pass`, hidden) keeps the step 4
  pass: such a block is predicted mid-grey and the decode goes on; every other block gets the
  real prediction. Without it the frame stops with `InterFrame` at the first such block. The
  flag travels in the reference snapshot (`RefSnapshot::syntax_pass`) to `FrameState`.
- References. `FrameState::refs` holds the `Arc` of each of the 7 references while the tiles
  decode (each tile state too) and is cleared after them. Their planes are the stored
  `LrFrame`, exactly the reference's size, so `lastX` and `lastY` are the plane's last column and
  row; `RefUpscaledWidth` and `RefFrameHeight` are the luma plane's size.
- Scratch. Each tile decoder has one charged prediction scratch (`mc::SCRATCH_LEN` `i32`), made
  only for a frame with `allow_intrabc` or an inter frame (docs/limits.md).
- `someUseIntra` bounds its scan by the tile state's `mi_rows` and `mi_cols` only to keep the
  reads in the arrays: `MiRows` and `MiCols` are even, and so is every tile edge inside the
  frame, so the 8x8 luma area of a sub8x8 chroma block is always inside the tile.
- Intra block copy takes the same path (`predict_inter` with `CurrFrame`, the bilinear filter
  and `lastX`, `lastY` from `MiCols` and `MiRows`); its output is the one of the removed
  `predict_intrabc`, which the intra gate checks.
- The loop filter level table is `[ segment ][ ref ][ modeType ]` as planned; a reference below
  `INTRA_FRAME` reads as `INTRA_FRAME` (no decoded block has one).

**Step 6. Masked compound and inter-intra.**
Scope: 7.11.3.11 to 7.11.3.14, wedge tables, inter-intra with the intra predictors.
Files: `src/mc.rs`, `src/predict.rs`, `src/consts.rs`.
Must pass: the pixel pass with exactly the frames of this step's column, under the same rule as
step 5; unit tests for each mask.

As built (step 6):
- Wedge table. `WedgeMasks` (100352 bytes) is a `static` built by const evaluation of
  `initialise_wedge_mask_table( )` (`mc::wedge_mask`), as planned: under 100 thousand evaluation
  steps, no run time setup, no per-`Decoder` copy and nothing to charge.
- Mask. The prediction scratch gains a 128x128 `i32` `Mask` (`mc::SCRATCH_LEN`, about 330 KB in
  all): the wedge and difference weight masks are made on the luma plane and read subsampled by
  the chroma planes that follow, as 7.11.3.1 has it; the intra mode variant mask is made per plane.
- Inter-intra. `compute_prediction` predicts the intra part with `predict_intra_simd` and
  `haveAboveRt`, `haveBelowLft` and the filter type set to 0: `DC_PRED`, `V_PRED`, `H_PRED` and
  `SMOOTH_PRED` read none of them (no edge past the block, no edge filter or upsampling at the
  angles 90 and 180). The `Round2( preds[ 0 ], InterPostRound )` of the blend is the prediction
  itself: a single prediction has `InterPostRound` 0 at every bit depth.
- Refusal. `inter::LATER_STEPS` keeps `obmc`, `localwarp` and `globalwarp`, so the refused frames
  are those `inter-frames.txt` leaves out of the `step6` columns. Its `alt6` columns (for the
  record) count the frames that OBMC and warp first would open, and `summary.md` gives both totals.
- Order. The first CI run gave 66 inter frames (523 output) for masks and inter-intra first, and
  126 (580 output) for OBMC and warp first, so the rule of step 5 asked for the swap. It came after
  the masks were done, and the order stayed: step 7 turns inter on by default with a whole-stream
  gate on every vector, so the final cover is the same; only OBMC and warp lose a partial gate.
- Files. Also `src/intrabc.rs` (the prediction), `src/inter.rs` and `src/tile.rs`
  (`interintra_mode`, `wedge_index`, `wedge_sign` and `mask_type`, which step 4 read and dropped),
  `tests/parity/run.sh`; `src/predict.rs` needs no change.

**Step 7. OBMC and warp; inter on by default.**
Scope: 7.11.3.5 to 7.11.3.10, `Div_Lut` and `Warped_Filters`, global warp; the `unstable-inter`
feature and its second oracle build removed (the tile exit and census output with it), and
`inter-frames.txt`; `InterFrame` only for profile 1 and 2; `docs/threading.md`,
`docs/limits.md`, `docs/design.md`, `docs/parity.md` updated.
Files: `src/warp.rs` (new), `src/consts.rs`, `src/mc.rs`, `src/tile.rs`, `src/decoder.rs`,
`examples/oracle.rs`, `Cargo.toml`, `.github/ci/Dockerfile`, `.github/workflows/ci.yml`,
`tests/parity/run.sh`, docs.
Must pass: all 240 libaom vectors whole stream, every frame against `.md5` (monochrome against
aomdec and dav1d only, as now), aomdec and dav1d, with `svc-L2*` compared as section 4 says; the
profile 0 dav1d-test-data streams whole against dav1d and aomdec, the profile 1 and 2 ones to
their first inter frame; the frame floor of each stream and item as section 4 says; the OBMC and
warp tile origin tests; `--threads 1` equal to default threads; `tiers` and `parity-arm64` green.
Two limits that step 2 left behind the feature (`docs/limits.md`, "Reference slots") are closed
before the feature goes, each with its test:
- `batch_estimate_counts_saved_cdfs_and_segment_maps`: the batch estimate of a frame includes its
  saved frame-end CDFs and, with segmentation on, its saved segment map; the ledger peak of a
  parallel batch stays within `max_alloc`, and a batch of frames that do not fit together decodes
  one frame at a time with the output of a loop, at every `max_alloc` the test steps through.
- `refused_inter_frame_leaves_no_readable_slot`: after an inter frame is refused (a tile group
  error, `AllocLimit` or cancel), each slot it refreshes is invalid; a later frame or a
  `show_existing_frame` that names such a slot gets `Invalid`, never a panic or the slot's old
  data, in the loop and in a batch.

As built (step 7a). Step 7 is done in two parts. Step 7a adds OBMC and warp behind
`unstable-inter`, with the whole-stream pixel gate on profile 0. Step 7b turns inter on by default,
removes the feature and `inter-frames.txt`, and closes the two limits above. Step 7a's work:
- Warp. `src/warp.rs` holds 7.11.3.5 to 7.11.3.8 as free functions. `Div_Lut` and
  `Warped_Filters` are in `src/consts.rs`. Block warp is one call per plane block. It walks the
  8x8 parts and keeps its 15x8 intermediate on the stack, so it allocates nothing. The products
  of setup shear and warp estimation are `i128`, so no clamp in them can overflow. Warp estimation
  gives `None` (`LocalValid` 0) for a sample offset of `2^14` or more in 1/8 sample. 7.10.4 never
  gives one, so this bound only keeps the sums in range.
- `useWarp`. `intrabc::warp_model` applies the rules of 7.11.3.1 for each plane block, so a
  4x4 chroma block of an 8x8 luma block, or the sub8x8 chroma parts, predict without warp.
  `globalValid` is `setup_shear( gm_params[ ref ] )`. `LocalWarpParams` are computed again in
  `compute_prediction`, not kept from `read_motion_mode( )`. The 7.10.4 samples come from the
  neighbours only, which have not changed in between, so no per-block state is added.
  `LocalValid` is the warp estimation's result and the shear check together.
- Tile origin. Warp estimation and the block warp source position get the block's position in
  the frame (`mi_row0`, `mi_col0` added), as 3.11 asks. The samples of 7.10.4 are already in
  the frame.
- OBMC. `overlapped_mc` runs after each plane's `predict_inter` loop, as 7.11.3.1 orders it.
  Each neighbour's prediction goes into `p0` of the prediction scratch. Its
  `Mask` is filled with the overlap weights of that strip. The 7.11.3.10 blend is
  `mc::mask_blend_intra`, because `Round2( m * cur + ( 64 - m ) * obmc, 6 )` is the same formula.
  The scratch does not grow and the ledger is unchanged. The neighbour's rounding is that of a
  single prediction (`isCompound` 0).
- Refusal and syntax pass. `inter::LATER_STEPS`, `needs_later_step`, `predict_mid_grey`, the
  oracle's `--syntax`, `Decoder::set_syntax_pass` and `RefSnapshot::syntax_pass` are removed.
  Every block is now predicted, so the syntax pass is the `--null` decode of every frame.
- Census. `globalwarp` is now exact: `useWarp` 2 for luma, `globalValid` included. `localwarp`
  is still `motion_mode` `LOCALWARP` without `LocalValid`, which only the prediction computes.
  `inter-frames.txt` stays for the record. No gate reads it until step 7b removes it.
- `mod warp` is built without the feature too. Setup shear and block warp are on the shared
  `predict_inter` path, and only warp estimation is unused there.
- Gate. The pixel pass decodes each of the 381 profile 0 streams and items of
  `stream-counts.txt` whole, with no `--limit`. Every output frame is compared against `.md5`
  (monochrome against aomdec and dav1d only), aomdec and dav1d, and `svc-L2*` as before. The
  floors are 381 streams and items, 1962 coded frames (census lines) and 1887 output frames, and
  `--threads 1` must equal default threads (docs/parity.md).
- Tests. `mc::obmc_masks_and_blend` covers the masks and the blend.
  `intrabc::obmc_and_warp_predict_the_same_at_a_tile_origin` checks that OBMC, local warp and
  global warp predict the same on the frame state and on the state of tile (1, 1) (origin
  16, 16), and that each differs from plain translation.
  `inter_tiles_decode_the_same_for_every_thread_count` gains a `ROTZOOM` global model and asserts
  that OBMC, local warp and global warp blocks occur. `warp::tests` has a unit test for each warp
  process.

As built (step 7b). Inter decode is on by default:
- The feature. `unstable-inter` is gone from `Cargo.toml`, the code, the tests, the oracle, the
  fuzz targets, the Dockerfile and `ci.yml`, with the second oracle build (`av1-oracle-inter`
  and its target dir), the census (`FrameState::tools`, `inter::TOOLS`, `Decoder::take_census`,
  `<stem>.census`) and `tests/parity/inter-frames.txt`. The one oracle writes `<stem>.exits`.
  The test of OBMC and warp in random tile data reads the `motion_mode` of each block from a
  thread-local of the tests (`inter::MOTION_MODES`) and the scaled reference and global warp
  from the frame state's arrays, in place of the census bits.
- Refusal. `InterFrame` only for an inter or switch frame of profile 1 or 2, right after its
  header, before any buffer of the frame.
- Intra path. What a later inter frame inherits (frame-end CDFs, segment map, MV field) is made
  only when the sequence is profile 0 and not a still picture (`decoder::saves`): a still
  picture and a profile 1 or 2 stream make, charge and copy none of it, as before the step. An
  intra frame of profile 0 video saves its CDFs (about 16 KB, charged, one copy per frame into
  the reused buffer of its slot entry) and, with segmentation, its segment map: that is the cost
  of a stream whose later frames may be inter. An AVIF item whose sequence header has
  `still_picture` 0 pays it too, as a multi-frame item (a layered or progressive one) needs it.
  `decode_partition` and `decode_block` take `FrameIsIntra` as a const generic, so the block
  loop of an intra frame has no branch for it, and intra block copy calls
  `find_mv_stack::<false>`, which compiles out the temporal scan, the compound candidates and
  the contexts of the inter syntax. What intra block copy still does more than before: one
  `motion_mode` test in `local_warp_params`, the `motion_field` slice in `block()` and the larger
  `MvStack` it fills (about 190 bytes more). The inter CDF arrays are always in `CdfContext`
  (about 2.3 KB more per copy, so a CDF set is about 16 KB). `tests/alloc.rs` keeps one
  uncharged bound, 72 KiB: at its peak two CDF sets are alive (the frame's and the tile
  decoder's, about 32 KB), with the two palette colour maps (8 KB), the tile and plane lists and
  the output `Vec`s. The 64 KiB of the intra-only build left about 31 KB for the lists; the
  larger CDF sets cut that to about 26 KB, so the bound is the 72 KiB the feature build already
  passed with.
- Batch estimate. `frame_estimate` counts a frame's saved CDFs and, with a new segment map, the
  map; an inter frame decodes alone, so its MV field is left out
  (`batch_estimate_counts_saved_cdfs_and_segment_maps`).
- Refused frames. A frame that fails after its header (tile group error, `AllocLimit`, cancel,
  a refused inter frame of profile 1 or 2, `WidthLimit`, `HeightLimit`, `PixelLimit`) leaves
  the slots it refreshes invalid in `RefState` (`Decoder::invalidate_refs`): at its header
  (`frame_header`), in the loop where its decode or its tile group fails (`finish_frame`,
  `decode_obus`), in a batch where its queueing or its decode fails (`queue_frame`, `job_failed`,
  `batch_failed`). Only `RefState` changes: the slots emptied before the decode stay empty, and a
  slot that still holds the old frame (a failure before the decode) is never read, because every
  frame header and `show_existing_frame` that names it is `Invalid` first. A header reader keeps its slots
  (`refused_inter_frame_leaves_no_readable_slot`).
- Gate (`run.sh full`, docs/parity.md). One oracle run with `--threads 1` and one with default
  threads; the layered inputs again with `--all-layers`. Gate `frames` checks every stream and
  item against `stream-counts.txt` (section 4); dav1d runs without `--limit` (with
  `--all-layers` output for a layered input), aomdec and the md5 on the default output, both
  with `--limit` only for profile 1 and 2. The syntax and pixel passes are folded into that one
  decode. Frame floor 2033 (was 604). AVIF file floors 138 and 139 (were 133 and 134), from the
  first green run (49470048395).
- Fuzz. The work budgets of the `decode`, `frames_threads` and `alloc` targets count every
  frame, as inter frames now decode.
- Corrections to the text above: the step 7 file list leaves out what the feature touched
  (`src/frame.rs`, `src/cdf.rs`, `src/ctx.rs`, `src/inter.rs`, `src/mvpred.rs`,
  `src/intrabc.rs`, `src/facts.rs`, `src/lib.rs`, `src/error.rs`, `src/fuzzing.rs`,
  `tests/alloc.rs`, the fuzz targets, `README.md`); the two limits were closed in the same
  change as the feature removal, not before it.

**Step 8. SIMD motion compensation.**
Scope: section 3.12; `av1::fuzzing::mc` and the `simd_mc` target; `docs/fuzzing.md`,
`docs/safety.md`, `docs/benchmarks.md`.
Files: `src/simd/mc/{mod,avx2,neon}.rs`, `src/simd/mod.rs`, `src/mc.rs`, `src/fuzzing.rs`,
`tests/fuzz/fuzz_targets/simd_mc.rs`, `tests/fuzz/Cargo.toml`.
Must pass: the whole-stream gate with each tier (`AV1_SIMD=scalar`, `avx2`, best) byte-equal on
x86_64 and NEON against scalar on aarch64; `simd_mc` clean in the weekly fuzz run.

**When an inter encoder may start.** Development of an inter encoder may start after step 5, with
single-reference and average-compound translational prediction only, and the tools of steps 6 and 7
switched off in its headers. Its gate is the encoder oracle (`tests/parity/enc-oracle.sh`) on its
inter streams: dav1d and aomdec against the encoder's reconstruction. Since step 7b the default
decoder reads the profile 0 inter streams it writes; it still refuses the inter frames of
profile 1 and 2.

## 6. Risks and open questions

Each has the default this plan takes until the evidence says otherwise.

1. Profile 1 and 2 inter. The code is generic over subsampling and bit depth, and the corpus
   has 4:2:2, 4:4:4 and 12-bit dav1d-test-data streams. Default: keep `InterFrame` for them;
   lifting it is one follow-up step gated by those streams against dav1d.
2. How many inter frames steps 5 and 6 can compare. Expected to be few on the libaom vectors;
   the census of step 4 answers it. Default: the rule in step 5 (streams made by `aomenc` when the
   count is zero, swap the tools of steps 6 and 7 if that opens more frames). The first gate that
   covers every inter frame's pixels is step 7, so a mismatch found there may lie in any of steps 3
   to 7.
3. Scale limits at the header. The spec requires them for all seven references, so the default
   is `Invalid`. If a corpus stream names an out-of-range reference it never uses and both oracles
   decode it, move the check to the first block that uses the reference.
4. Error resilient frames whose `ref_order_hint` does not match a slot, and streams that start at
   a frame other than a key frame. Default: `Invalid` at the first frame that names an invalid
   slot. Annex C (informative) describes the other choice: set `RefOrderHint[ i ]` to the value
   read, ignore the `RefValid` requirement, and predict neutral grey (`1 << (BitDepth - 1)`) from
   such a slot; it does not require the output to match other decoders. Take it only if a corpus
   stream needs it and both oracles agree on the output.
5. Layers when `OperatingPointIdc` is 0. The comparison of layered streams in section 4 assumes
   it is not 0: if it is, av1-rs outputs every shown frame (`src/decoder.rs:947-957`), and libaom
   may still output one frame per unit. To check in step 1 from the sequence headers of `svc-L2*`
   and the Xiph items. Default: such a stream is compared with `--all-layers` against dav1d only
   and stays in "Known oracle differences".
6. Oracle disagreement on an inter stream (dav1d 1.0.0 against libaom 3.6.0). Default: the
   `.md5` published with the vector decides; record the stream as a known difference.
7. Desync that still exits cleanly in the syntax pass. Low probability, and steps 5 to 7 compare
   pixels per frame, which is the real gate.
8. Tools the corpus may not reach: switch frames, and segmentation with
   `segmentation_update_map = 0`. Default: unit tests (steps 1 and 2).
9. 8K memory (section 3.2). Default: keep `u16` reference planes and the 1 GiB default; document
   that 8 distinct 8K references need a larger `max_alloc`.
10. `MotionFieldMvs` follows the spec shape (one field per reference type) rather than a compact
    single field. Default: spec shape; compact only if a profile shows it matters and the result
    is bit-identical.
11. Prediction scratch per tile decoder (about 220 KB). Default: charged to the ledger, unlike
    the 27 KB of fixed tile state that is not.
12. Threaded inter tiles. The `context_update_tile_id` tile's exit CDFs must leave the worker, and
    the processes of section 3.11 must use frame positions. A threaded and a serial decode of a
    multi-tile inter stream must match; the `--threads 1` comparison catches it only if the corpus
    has such a stream, which the census of step 4 tells. Default: the unit tests of section 4 cover
    it in any case.
13. Batch barrier cost: inter streams lose the frame overlap intra streams have. Default: accept;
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
drift. The encoder oracle catches it for the tools the encoder uses, which is why development may
start after step 5. The whole-stream dav1d, aomdec and `.md5` gate of step 7 covers the rest of the
decoder; it is the condition for shipping inter streams (section 5). The encoder also codes each
tile on a state of its own (`src/enc/api.rs:553`), so the frame positions of section 3.11 apply to
it too.
