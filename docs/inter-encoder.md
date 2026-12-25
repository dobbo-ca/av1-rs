# Inter frame encoding: design and plan

Status: design note, before code. Scope: video in this crate's encoder, i.e. inter frames after
the key frames and still pictures of `docs/encoder.md`. Section numbers of the form 5.9.2 or
7.10.2 are those of the AV1 Bitstream & Decoding Process Specification
(https://aomediacodec.github.io/av1-spec/). Paths are relative to the repository root; line
numbers are those of `main` at `9150c61`.

## 1. Why and what

The intended caller is a video re-encoder that makes viewer copies of camera video: it decodes a
source, scales it down and decimates its frame rate, encodes an AV1 copy, muxes it into fragmented
MP4 and checks every frame of the copy against the source before the copy is used. Today it can
only make an all-intra AV1 copy, one `encode` call per frame (`src/enc/api.rs:306`), which costs
a key frame per picture in bytes and in time. What it needs from this crate:

- A stream encoder: frames in, in presentation order, temporal units out, one per frame, written
  as they are made (the body of the MP4 is streamed and never buffered whole).
- Profile 0: 8- and 10-bit 4:2:0. 10-bit HDR (HLG, PQ) is kept as given: the CICP is written
  unchanged, and the metadata OBUs the caller hands in (HDR CLL, HDR MDCV, ITU-T T.35, private
  types) are written before the frame they belong to, as `encode_with_metadata` does today
  (`src/enc/api.rs:330`).
- Key frames where the caller asks (each MP4 fragment starts with one, every 2 s of output time)
  and at a maximum interval; each key frame a clean random access point (SAP type 1).
- Bounded output: the smallest level that fits the size and frame rate (`choose_level`,
  `src/enc/api.rs:138`), and a byte cap over a sliding window of presentation time.
- A quality floor checked per frame, every frame: SSIMULACRA2 of the worst frame at least 60 and
  of the 1st percentile at least 70 at the default quality.
- Cost: the caller's speed is judged by encoder time per minute of 1080p30 10-bit video (section
  6), and its memory by a per-stage budget of about 160 MiB for the encoder at 1080p.
- `&Limits`, cancel, at most 8 threads, the same bytes for every thread count, SIMD tier and CPU.

Goal of this note: an inter encoder that meets those needs with the decoder's code as its
reconstruction (`docs/inter-decode.md` section 7), and the PR-sized steps to get there.

First scope (fixed): single-reference and average-compound translational prediction only. OBMC,
local and global warp, wedge and difference-weighted masks, inter-intra, distance-weighted
compound and dual filters are switched off in the headers. Profile 0 only.

Gate (fixed): every step that writes inter frames passes the encoder oracle
(`tests/parity/enc-oracle.sh`) on its inter streams, i.e. dav1d and aomdec decode them bit-exact
to the encoder's reconstruction, before it merges; the video quality gate of section 6 holds from
the step that introduces it. No inter stream is offered outside the `unstable-video` feature
(section 3) before both gates hold.

Non-goals (this note): the tools above, hidden frames and frame reordering (section 2),
two-pass rate control, scene-cut detection, film grain synthesis, scalability layers,
profile 1 and 2 inter, and anything the caller does to the metadata payloads.

## 2. Approaches considered

### 2.1 GOP shape

1. **Low-delay: every frame shown, references only in the past (chosen).** A key frame, then
   inter frames that each predict from up to four earlier reconstructions. No reordering, so no
   hidden frame and no `show_existing_frame`; each temporal unit holds exactly one decoded frame.
   At depth 0 (the default) the encoder holds no frame but the one it codes, so `encode` returns
   the unit of the frame it was given and `flush` returns nothing.
2. **Hierarchical with a hidden ALTREF (backward references).** In AV1, coding a future frame
   first means a hidden frame plus a later `show_existing_frame`; a mini-GOP of 4 puts up to
   three decoded frames into one temporal unit. Better compression (libaom's default), but:
   - `choose_level` assumes one frame per unit; `choose_level_depth` budgets the hidden frames from a
     level ceiling, and the Annex E decoder model would still have to come first.
   - It needs look-ahead frames (memory: 6.2 MB per 1080p 10-bit frame) and a flush.
   - The level's MaxDecodeRate counts every decoded frame, and `choose_level` checks the decode
     rate over the smallest gap. At 1080p30, a unit with one hidden frame needs
     2 x 1920 x 1080 x 30 = 124,416,000 samples/s, which moves the stream from level 4.0
     (77,856,768) to 4.1 (155,713,536); a unit with three decoded frames (the mini-GOP of 4)
     needs 186,624,000, above 4.1. A caller capped at a level that the low-delay shape fits would
     see `LevelLimit`.
   It is the first follow-up once those exist (section 8), and it is kept only if it pays by
   the keep rule of the measured tools (step 10).

   Decisions for the first hierarchy (one hidden ALTREF per mini-GOP of 2):
   - **Depth comes from the level budget, not a constant.** `choose_level_depth` returns the
     deepest depth whose level stays at or below a ceiling the caller passes in `VideoOptions`.
     Reason: a caller that later accepts a higher level (5.0 needs proof that devices decode it)
     changes only the ceiling. With a 4.1 ceiling, 1080p30 and 720p60 get depth 1 and 1080p60
     stays low delay (two decoded frames at 60 fps need 248,832,000 samples/s, above 4.1).
   - **Default switch budget: at most +10% single-thread encode time** (pinned to one thread,
     same runner, against the low-delay encoder), with bytes at the quality floors falling on
     every measured clip and min/p1 scores dropping by at most 1.0. Reason: the structure is the
     largest byte lever measured (6 to 26% fewer bytes at one level in a reference encoder), so it may
     cost more time than the 3% budget of the speed work.
   - **Default switch: measured, not made (depth 1 stays opt-in).** Pull request #198 made
     `Hierarchy::default()` depth 1 under a 4.1 ceiling. It failed the rule above at every
     hidden-frame offset tried, so it was closed without merge.
     - At quality 85 with the offset of 8 (ci 50957451061 against main 50948209188), the clips
       took 28% (8-bit) and 35% (10-bit) more bytes, and the 1080p30 bench clip (a pan with
       noise) 102% more at `Default`. The flat arm of the same bench process kept main's hash
       `0fa36205ab554b7e`, so only the hierarchy changed.
     - Cause, by code reading and the per-unit bytes: no coding fault. The shown frame takes the
       hidden frame as ALTREF, the slots, order hints and MV scaling are right, and the
       (LAST, ALTREF) pair is tried. 92 to 95% of the extra bytes are the `noise` clips (new grain
       in every frame): there the hidden frame codes the new grain in every group, while depth 0
       lets the grain freeze into skipped blocks at a lower score.
     - At matched score (qualities 83, 85 and 87 on both arms; main's bytes at its quality-85
       mean against the depth-1 bytes interpolated in log bytes, extrapolated a little past
       quality 83 for `noise` at offset 8; ci 50962971628 for depth 0,
       50962976378, 50962980725 and 50962985809 for the offsets 8, 0 and 4), depth 1 costs on
       `noise` +17.4% / +25.6% (offset 8), +22.7% / +27.2% (0) and +16.5% / +21.4% (4) at 8 and
       10 bit, with min down by 0.8 to 4.1 at matched bytes. On the other sets it saves bytes
       at every offset: at offset 0, `pan` -11.0% / -13.1%, `cut` -11.6% / -10.2%, `zoom`
       -5.8% / -4.7%, `slide` -4.0% / -3.1%; at offset 0 min and p1 of these sets are up at
       matched bytes.
     - Time is not the limit: at offset 0 the bench is -0.7% at `Default` and +3.4% at `Fast`
       (one thread, same process).
     - The rule asks for fewer bytes on every clip, so the switch waits for a hierarchy that
       does not lose on per-frame noise (for example depth chosen by a noise measure, or a
       temporally filtered hidden frame).
   - **Temporal filter of the hidden frame: measured, not made (decided: no).** Pull request
     #200 filtered the luma of the hidden frame's source against the held frame before coding
     it (one integer weight per 16x16 block, only where the noise estimate was at least 1.0),
     with depth 1 made the default on two measurement branches. It failed its keep rule at both
     offsets of the filtered frame (0 and 4), so it was closed without merge. Against main at
     depth 0, at matched score (qualities 83, 85 and 87; ci 50962971628, 50977362353 for offset
     0, 50977373897 for offset 4), at 8 / 10 bit:

     | rule | offset 0 | offset 4 |
     |---|---|---|
     | `noise` bytes | +54.2% / +64.5% | +18.8% / +23.9% |
     | `noise` min at matched bytes | -3.67 / -5.58 | -1.06 / -2.30 |
     | flicker F on `noise` (limits 0.296 / 0.400) | 1.925 / 2.762 | 1.008 / 1.553 |
     | flicker F on `pan` (limits 1.138 / 1.068) | 0.911 / 0.920 | 0.908 / 0.921 |
     | one-thread time, `Default` | +18.8% | +15.9% |
     | one-thread time, `Fast` | +7.5% | +6.6% |

     The flicker measure F is, per clip at quality 85, the mean over frames 1 to 29 of the score
     change from the frame before, and per set the mean over its clips; the limit was 1.20 F of
     main plus 0.10, set before any filtered result.
     Cause: the filter worked (the hidden frames on `noise` are smaller, 12,540 bytes against
     17,985 at frame 3), but the filtered frame is also the one shown, so against its grainy
     source it scores about 2.5 points below its neighbours, which costs score, bytes at matched
     score and flicker together. An overlay frame would code a frame more per group, adding time
     where `Default` already failed and bytes where `noise` already failed, so it was not built.

   Depth 1 is built as an opt-in (feature `unstable-video`, off by default); these are its
   decisions and their reasons:
   - **Opt-in by a separate struct.** `Hierarchy { max_depth, level_ceiling }` and
     `VideoEncoder::new_hierarchy`; `new` is `new_hierarchy` with `Hierarchy::default()`
     (depth 0). `VideoOptions` does not change: it has no `Default`, so a new field would break
     every caller's struct literal. The ceiling is taken from `Hierarchy`, not `VideoOptions`.
   - **Effective depth.** `max_depth` 1 asks `choose_level_depth` (the tile layout of the
     frames, the ceiling, at most depth 1); a stream it gives depth 0 (or `LevelLimit`, which a
     test tile layout can cause) is the stream of `new`, byte for byte, at the level of `new`. A
     level of `new` above the ceiling is not an error: the ceiling caps only the hierarchy.
     `max_depth` above 1 is `InvalidInput`.
   - **Emission: a group comes out whole.** The first inter frame of a group (display `k+1`) is
     held and its `encode` returns no unit; the next one (`k+2`) is coded first as a hidden frame
     (`show_frame` 0, `showable_frame` 1), then `k+1` as a shown frame that may reference it, and
     that call returns two units: A (`k+1`: the hidden frame's `OBU_FRAME`, then its metadata and
     its own; `decoded` 2) and B (`k+2`: its metadata and an `OBU_FRAME_HEADER` with
     `show_existing_frame`; `decoded` 0). So at most one source frame is held, and no hidden frame
     or metadata waits across calls. A key frame or `flush` codes the held frame alone as a shown
     inter frame (its unit before the key frame's).
   - **Grain gate: a noisy pair is not grouped.** When `k+2` arrives, the noise sigma of its
     source luma is estimated (libaom's estimator, Immerkaer's, over every 2nd row, edges left
     out; `src/enc/noise.rs`). At 1.5 (`sigma_q8` 384, 8-bit units) or above no group is made:
     `k+1`, then `k+2`, are each coded alone as shown inter frames, as at depth 0, and both units
     come out of that call. Where there is no estimate (fewer than 16 pixels that are not edges)
     the pair is treated as noisy, the fail-safe side. The stream stays a depth-1 stream (same
     sequence header and level). There is no switch: the gate is part of depth 1.
     - Threshold data: the lowest `sigma_q8` of any frame of the noise clips is 552 (8-bit) and
       506 (10-bit), the highest of any clean clip 468 and 427, the clean p90 at most 419. 384
       leaves every group of the grain clips flat, and some clean frames with them.
     - Limit of the threshold: it is fit on synthetic clips only (camera footage: below). It
       fails safe: more noise sends the pair to depth 0.
     - The decision is per group of two frames, not per clip, so a grainy part of an otherwise
       clean clip is coded flat on its own; `depth1_grain_gate_switches` checks a clip that moves
       between clean and grainy.
     - Keep rule, against depth 0 of main at matched score: fewer bytes on every set the gate
       leaves grouped, not more bytes on a gated set, min and p1 at matched bytes not worse,
       single-thread time within +10% at `Default` and `Fast`, and on the grouped sets the flicker
       measure F (per clip at quality 85, the mean of `|s(t) - s(t-1)|` over frames 1 to 29; per
       set, the mean over its clips) at most 1.20 F of main plus 0.10.
     - Result: the rule passes (runs 50988815956 for size, score and flicker, 50962971628 for
       depth 0). Bytes at the mean score of depth 0 at quality 85, 8 / 10 bit: cut -11.6 /
       -9.2%, pan -11.0 / -12.9%, zoom -5.8 / -4.7%, slide -3.2 / -3.0%, all clips -6.2 /
       -5.8%; min and p1 at those bytes are 0.2 to 2.0 points higher. The noise set is gated in
       every frame and gives the bytes and scores of depth 0. F stays under its limit on every
       set (the closest: zoom at 10 bit, 0.236 against 0.260).
     - Time, one thread: the `encbench` clip is noisy, so every pair of it is gated, and the
       noise estimate adds nothing measurable (runs 50988821277, 50989060057: the same bytes as
       depth 0). The cost of grouped pairs is from the same clip before the gate (runs
       50962990195, 50962994830): -0.7% at `Default`, +3.4% at `Fast`.
     - Real phone footage (tests/parity/real-video.sh, in the git history; ci.yml run
       50996826888): **the rule fails, so the default stays depth 0.** 11 camera files (5 low
       light, 6 daylight, tests/parity/real-clips.txt in the git history: licences and
       authors), first 60 frames at 1080p, 8 bit. No
       pair of any clip is gated, low light included. Bytes of depth 1 at the mean score of
       depth 0 at quality 85: low light +4.1%, daylight +9.9%, all +7.6% (per clip -7.8% to
       +19.9%; only one clip is smaller); min at those bytes -0.8 and -2.5 points; F 0.618 and
       0.405 against limits of 0.404 and 0.350. One-thread time +1.5% at `Default`, +4.7% at
       `Fast`. The gains on the synthetic sets (exact global motion on still photographs) do
       not carry to camera footage. Limits of the set: H.264 sources from phones of about 2012
       to 2018, 6 of the 11 by one author, no dim indoor scene.
   - **Metadata right before the shown frame.** Unit A's metadata (the shown frame's) comes
     after the hidden frame's `OBU_FRAME` and right before the shown frame's `OBU_FRAME`.
     Reason: libdav1d (through FFmpeg) attaches pending ITU-T T.35 metadata to the next frame
     it decodes, shown or not. With the metadata first it gave every frame shown after a hidden
     frame no Dolby Vision block (the copy pipeline's per-frame check, depth-1 row, every odd
     frame). Spec 7.5 allows it: "One or more metadata and padding OBUs may appear in any order
     within an OBU sequence"; a temporal unit has one shown frame, and its metadata is that
     frame's. The decoder here gives all of a unit's metadata to its output frame, so either
     order decodes the same here. A gate that refuses metadata after any frame header must
     allow it after a hidden frame (`show_frame` 0) and before the shown frame's header.
   - **Slot plan.** A ring of three over the frames the slots keep (key, hidden, and frames
     coded alone), slots 3 to 7 the golden frame (section 4.1). Every `ref_frame_idx` stays in
     slots 0 to 3, so no frame has more than four distinct references and the search arrays do
     not grow with the depth (`MAX_CANDS` grew once, by the pair in both directions below). A
     hidden frame never refreshes the golden frame: GOLDEN would then be a later frame for the
     frame shown after it, and (LAST, GOLDEN) a pair in both directions, which the search does
     not try.
   - **Hidden frame quality.** The `base_q_idx` of its quality, offset 0 (section 4.7): of the
     offsets 0, 4 and 8, 0 measured best on the clips without per-frame noise, and noisy pairs
     are not grouped.
   - **Skip mode and compound in both directions.** A frame shown after a hidden frame codes
     skip mode on (LAST, ALTREF) and searches the compound pair (LAST, ALTREF) after (LAST,
     LAST2) and (LAST, GOLDEN): `comp_ref_type` `BIDIR_COMP_REFERENCE`, then `comp_ref` and
     `comp_ref_p1` or `comp_ref_p2` for the forward reference and `comp_bwdref` and
     `comp_bwdref_p1` for the backward one (spec 5.11.25), with the decoder's contexts
     (`crate::ctx`). The writer codes every such pair (LAST to GOLDEN with BWDREF to ALTREF);
     the search tries only (LAST, ALTREF). Reason: they are the frames one before and one
     after, the nearest pair, whose average cancels linear motion and halves the references'
     noise; LAST2 is three frames back and GOLDEN older, so more pairs would add trials for
     less, to be measured when the default switches. With `enable_jnt_comp` and
     `enable_masked_compound` 0 the prediction is the plain average whatever the directions,
     and both stay off. The pair is tried where both references are distinct (`distinct_refs`)
     and the block codes `comp_mode`; ALTREF is distinct only after a hidden frame, so order
     hints are not checked again (the syntax codes the pair whatever they say). It shares the
     trial of `NEAREST_NEARESTMV` with skip mode, as (LAST, LAST2) does at depth 0, and adds
     the residual and the other modes. No rule bit: it acts only at depth 1, judged as a whole
     by its switch budget; `COMPREFS` bounds it as it bounds the other pairs. `MAX_CANDS`
     grows from 31 to 34, so the `REUSE` slots grow by 73,728 bytes per tile in every inter
     frame; no stream changes at depth 0, where ALTREF is never a distinct reference and the
     pair adds no candidate, rate or trial.
   - **Rate cap per call.** All frames of a call are coded at one quality of the ladder; each
     unit is checked in its own window (the cap ring and the earlier units of the call); the call
     commits whole or not at all (section 4.10).
   - **Errors of a held frame come early.** Its image and metadata are checked and its metadata
     charged when it is held, so a bad frame cannot block every later call. A call under tighter
     `limits` may still refuse it later. `RateCap` on a group is final for the held frame: the
     state is unchanged, the same call fails again, and the caller starts a new stream (a
     fallback that codes the held frame alone would be a second path for a case callers treat as
     fatal).
   - **The level of every frame** is the stream's (`FrameCtx::level`) at depth 1; at depth 0 each
     frame still takes the level of its own size, timing and tile layout, as before.
   - **Debug path.** The one-unit `encode_with` stays depth 0 only (`InvalidInput` at depth 1),
     so its callers do not change; `push` codes every call, and `fuzzing` gains
     `video_encoder_hierarchy_debug` and `encode_video_units_debug` for the oracle streams.
3. **All intra.** What the caller has today; it is the fallback and stays available
   (`key_interval` 1).

Option 1 loses compression against option 2 (how much is measured by the quality job against
`aomenc` in both modes, as information). It wins on every constraint the caller has, and it is the
smallest encoder that exercises the inter path end to end.

### 2.2 Motion search

1. **Seeded integer search plus sub-pixel refinement (chosen).** Seeds: the candidates of
   `find_mv_stack` (`src/mvpred.rs:163`), the zero vector, and the vector of a quarter-resolution
   pre-pass for the 64x64 superblock. A small diamond search around the best seed by SAD, then
   half- and quarter-sample refinement by SATD of the prediction that the decoder's own
   `block_inter_prediction` (`src/mc.rs:142`) makes, so the cost is that of the coded prediction.
2. **Full search in a window.** Exact within its window, but its cost grows with the square of the
   range and camera pans at 1080p need about 64 samples; too slow for section 6.
3. **Pre-pass only (vectors per 16x16 from the quarter-resolution frames).** Cheap, but misses
   small objects and gives no vector at the block sizes chosen later.

The pre-pass of option 1 covers large motion at the cost of one SAD search on a frame of a
sixteenth the size; the stack seeds cover the common case of motion like the neighbours'.

### 2.3 Rate control

1. **Constant quality with a byte cap (chosen).** `quality` maps to `base_q_idx` as today; key
   frames take an offset from it (section 4.7). If the caller gives a cap, the exact bytes of each
   unit are checked over a sliding window of presentation time; a frame that breaks it is coded
   again at a lower quality before it becomes a reference (section 4.10).
2. **Target bitrate (ABR/CBR with a buffer model).** What streaming encoders do. The caller wants
   a quality floor per frame, not a bitrate; a bitrate loop trades exactly that floor away on hard
   frames. Not needed.
3. **Two-pass.** Needs the whole clip first; the caller streams. Not needed.

## 3. Public API changes

New, beside `encode` and `encode_with_metadata`, which do not change (still pictures and single
key frames keep their bytes):

```rust
pub struct VideoFormat {
    pub width: u32, pub height: u32,
    pub bit_depth: u8,                 // 8 or 10
    pub layout: Layout,                // Yuv420 or Mono (profile 0); Yuv444 is InvalidInput
    pub color: ColorInfo,              // written as given, the rules of check_color
}
pub struct VideoOptions {
    pub quality: u8,                   // 0..=100, default 85, the same table as EncodeOptions
    pub speed: Speed,
    pub timing: VideoTiming,           // level choice, as today; min_gap must be Some
    pub key_interval: u32,             // max frames between key frames; 0: forced only
    pub rate_cap: Option<RateCap>,
}
pub struct RateCap { pub max_bytes: u64, pub window: u64 } // window in timing.timescale ticks
pub struct VideoFrame<'a> {
    pub image: Image<'a>,              // must match the VideoFormat
    pub pts: u64,                      // presentation time in timing.timescale ticks, increasing
    pub force_key: bool,
    pub metadata: &'a [Metadata],      // written before this frame, as encode_with_metadata
}
pub struct Unit {
    pub obus: Vec<u8>, pub key: bool,
    pub base_q_idx: u8,    // of the shown frame (the hidden frame's for show_existing_frame)
    pub pts: u64,          // the shown frame's pts
    pub referenced: bool,  // refresh_frame_flags != 0: a later frame may depend on it
    pub decoded: u32,      // frames decoded from the unit: 1; 2 with a hidden frame; 0 shown again
}
pub struct Hierarchy { pub max_depth: u8, pub level_ceiling: u8 } // Default: depth 0
pub struct VideoEncoder { /* reference store, RefState, ledger, frame counter, pts windows */ }
impl VideoEncoder {
    pub fn new(format: &VideoFormat, opts: &VideoOptions, limits: &Limits)
        -> Result<VideoEncoder, Error>;
    pub fn new_hierarchy(format: &VideoFormat, opts: &VideoOptions, hierarchy: &Hierarchy,
        limits: &Limits) -> Result<VideoEncoder, Error>;
    pub fn encode(&mut self, frame: &VideoFrame<'_>, limits: &Limits, cancel: &AtomicBool)
        -> Result<Vec<Unit>, Error>;   // the units now ready: today the frame's own
    pub fn flush(&mut self, limits: &Limits, cancel: &AtomicBool) -> Result<Vec<Unit>, Error>;
    pub fn sequence_header(&self) -> &[u8];  // the whole OBU, for av1C configOBUs
    pub fn av1c(&self) -> [u8; 4];
}
impl Unit { pub fn sample(&self) -> &[u8]; } // obus without the temporal delimiter
```

- **Frames in, units out.** One `encode` call per frame in presentation order; it returns the
  units now ready, today that frame's temporal unit: the temporal delimiter, on a key frame the
  sequence header, the metadata OBUs, then one `OBU_FRAME`. There is no delay, so `flush` at the
  end returns no unit (section 2.1). `Unit::pts` is the shown frame's `pts`, `Unit::referenced`
  says a later frame may depend on it and `Unit::decoded` counts its frames (1). The sequence
  header is byte-identical on every key frame of a stream. At depth 1 (`new_hierarchy`, section
  2.1) the call of a group's first inter frame returns no unit and the next call returns two
  (grouped or not, by the grain gate); `flush` returns the unit of a held frame.
- **Key frames and seeking.** A frame is a shown `KEY_FRAME` when it is the first, when
  `force_key` is set, or when `key_interval` frames have passed since the last key frame. A key
  frame refreshes all 8 slots, and no later frame references anything older, so each key frame
  with its sequence header is a sync sample (SAP type 1) and the caller cuts a fragment there.
  `Unit::key` is the sync flag; every other unit depends on earlier ones. A change of persisting
  metadata that needs a key frame is the caller's `force_key`.
- **Limits.** `new` checks the size against `max_width`, `max_height`, `max_pixels` and charges
  the stream's fixed buffers (reference store and pts windows, section 4.11) to a ledger owned by
  the encoder, so a stream that does not fit fails before its first frame (`AllocLimit`).
  `encode` takes `&Limits` again: `max_threads` may change between calls (the bytes do not
  depend on it), `max_alloc` bounds the stream charge plus the frame's working set,
  `max_metadata` bounds `metadata`. Look-ahead memory is zero at depth 0 (no frame is held); at
  depth 1 one source frame is booked at `new` and the held frame's metadata is charged in every
  call while it is held (section 4.11).
- **Input checks.** `new` returns `InvalidInput` when `timing.min_gap` is `None` (a single
  picture is `encode`'s case), or when `rate_cap` has `max_bytes` 0 or `window` 0. `encode`
  returns `InvalidInput`, state unchanged, when `pts` is not above the previous frame's, when the
  gap to it is below `timing.min_gap`, or when more than `timing.max_frames_per_second` frames
  would lie in the window `(pts - timescale, pts]`; so every stream holds to the level it
  signals. `pts` arithmetic is checked or saturating (`pts - window` at the start of a stream).
- **Cancel and errors.** Cancel is checked per superblock row and before each frame stage, as in
  `encode`. Any error, cancel included, leaves the encoder as it was before the call: references,
  `RefState`, frame counter and pts windows change only when `encode` returns `Ok` (the header is
  parsed against a clone of `RefState`, section 4.1). The caller may retry the frame, drop it, or
  drop the encoder.
- **Rate cap.** With `rate_cap`, the bytes of the units whose `pts` lie in the `window` ticks up
  to and including this frame's must be at most `max_bytes`. A frame that breaks it is coded again
  at `quality` minus 15, then minus 30 (floored at 0); if it still breaks it, `encode` returns
  `Error::RateCap` (new variant, class `rate_cap`) and the state is unchanged. The same frame
  fails the same way on a retry, so the caller drops it (the next frame predicts from the last
  committed one, and the window drains as `pts` moves on); if `RateCap` keeps coming, it starts a
  new encoder at a lower `quality`, whose first frame is a key frame. `Error` is not
  `#[non_exhaustive]` (`src/error.rs:8`), so the variant is unconditional (not behind
  `unstable-video`, which stays additive) and the release that adds it is a minor version bump
  (0.1 to 0.2).
- **Threads and bytes.** Tiles follow from the size only (section 4.9); output is the same for
  every `max_threads`, SIMD tier and architecture.
- **Level.** `choose_level(width, height, &timing, None, limits)` as today, Main tier: key and
  inter frames of a video stream use the tile layout of `encode` (section 4.9), which `None`
  names. Every unit holds one decoded frame, so its decode-rate check is exact for these streams,
  and the input checks above hold every `pts` to `timing`. Bitrate limits are the caller's,
  through `rate_cap`. At depth 1 every sequence header carries the level `choose_level_depth`
  gave for two decoded frames per unit.
- **10-bit and HDR.** Samples in, samples out; no tone mapping or conversion. `Mono` streams are
  allowed (profile 0). `Yuv444` is `InvalidInput("inter frames need profile 0")`, because the
  decoder refuses profile 1 inter frames (`src/decoder.rs:1289`).
- **Feature.** The whole API is behind a new cargo feature `unstable-video` until step 11 removes
  it (section 5), as the decoder's `unstable-inter` was. The tests and fuzz targets build with it.

## 4. Encoder structure

```
VideoEncoder::encode(frame)
  check frame against format, timing and Limits; frame type (key / inter); qindex (4.7)
  key:   the existing key frame path (src/enc/api.rs), with order hints on (4.3)
  inter: reference list from the store (4.1); header params (4.3)
         pre-pass: quarter-resolution SAD search per 64x64 against LAST (4.5)
         pass 1, per tile in parallel, per superblock: partition search; per block:
           intra candidates (today's search) + inter candidates (4.6), RD pick,
           reconstruction by the decoder's prediction and inverse transform
         filters: deblocking level and CDEF strength search (src/enc/filters.rs, unchanged)
         pass 2: replay of the block records with cdef_idx (as today)
  header written and parsed back with a clone of the encoder's RefState
  rate cap check (4.10): fail -> code again at lower quality
  commit: reconstruction -> RefFrame in the refreshed slots; RefState::update; counters
```

### 4.1 Reference store

The encoder keeps the decoder's two halves: `RefState` (`src/header.rs:304`, the header half of
7.20 with `RefState::update` at `:311`) and `[Option<Arc<RefFrame>>; 8]` (`RefFrame` at
`src/frame.rs:216`, the pixel half, as `Decoder::store` at `src/decoder.rs:298`). The frame's
`FrameState::refs` (`src/frame.rs:388`) take the `Arc`s named by `ref_frame_idx`, in the frame
state and in every tile state, as the decoder fills them.

`frame_header_bytes` (`src/enc/api.rs:403`) parses the written header with `RefState::default()`
today; the video path passes a clone of the encoder's `RefState` instead, so every header field
the decoder derives from the slots (order hints, `RefFrameSignBias`, `SkipModeFrame`, frame size)
comes from the decoder's own parse. A header the writer and the state disagree on fails at the
parse, in the encoder, before any block is coded. The clone matters: `FrameHeader::parse`
changes the `RefState` it is given (a shown key frame marks every slot invalid,
`src/header.rs:550-554`), so parsing into the live one would leave the slots invalid after a key
frame that then fails, and the next inter frame would fail too (`src/header.rs:691`). The live
`RefState` changes only by `RefState::update` at commit.

Slot plan (low delay, section 2.1). Slots 0 to 2 hold the three latest frames, slots 3 to 7 the
golden frame; a key frame fills all 8. Each inter frame refreshes the oldest of slots 0 to 2,
and slots 3 to 7 too when it is a golden frame (every 16th frame after a key frame), so no slot
keeps a frame that is no longer referenced and at most 4 distinct frames are held.
`ref_frame_idx`: LAST, LAST2, LAST3 are the latest, second and third latest; GOLDEN, BWDREF,
ALTREF2 and ALTREF all name slot 3. The search uses LAST only until step 6, then LAST, LAST2,
LAST3 and GOLDEN; the three aliases of GOLDEN are never chosen.

Slot plan at depth 1 (section 2.1). Slots 0 to 2 are a ring over the frames the slots keep since
the key frame (hidden frames and frames coded alone; kept frame `j` goes to slot `(j - 1) % 3`),
slots 3 to 7 the golden frame. A shown frame also refreshes slots 3 to 7 when the golden frame is
at least 16 frames before it by order hint (15 for a frame shown after a hidden frame), a
distance, not a count, so a `flush` in the middle of a stream does not shift it. A stream whose
pairs are all ungrouped thus codes, without a rate cap, the inter frames of the depth-0 stream (the
sequence header of its key frames still has the level of depth 1):

| Frame | `refresh_frame_flags` | LAST, LAST2, LAST3 | GOLDEN, BWDREF, ALTREF2 | ALTREF |
|---|---|---|---|---|
| hidden, kept frame `j` | slot of `j` | kept `j-1`, `j-2`, `j-3` | slot 3 | slot 3 |
| coded alone, kept frame `j` | slot of `j` (+ 3 to 7 golden) | kept `j-1`, `j-2`, `j-3` | slot 3 | slot 3 |
| shown after hidden frame `j` | 0 (3 to 7 golden) | kept `j-1`, `j-2`, `j-2` | slot 3 | hidden frame `j` |

The search adds ALTREF after GOLDEN; where ALTREF names slot 3 (every frame but one shown after
a hidden frame) it is GOLDEN's frame and is dropped, so a frame still has at most four distinct
references. The pre-pass and `last_quarter` follow LAST: the last frame the slots kept.

### 4.2 Sequence header

`sequence_header` (`src/enc/headers.rs:254`) for a video stream writes: `still_picture` 0
(`SeqParams::still_picture` false, so the full header, not the reduced one), `enable_order_hint` 1
with `order_hint_bits_minus_1` 6, `enable_jnt_comp` 0, `enable_ref_frame_mvs` as the stream's
`Prune::MFMV` bit says (step 10 (b); decided once, when the encoder is built, and 1 in the
default rules), and as today 0 for `enable_interintra_compound`, `enable_masked_compound`,
`enable_warped_motion`, `enable_dual_filter`, `enable_restoration`, `use_128x128_superblock`,
`enable_filter_intra`, screen content tools, superres and film grain. No timing or decoder model
info, one operating point. A still picture keeps its bytes (the hash test in `tests/encode.rs`).

### 4.3 Frame header writer

`frame_header` (`src/enc/headers.rs:461`) writes only a shown `KEY_FRAME` today. `FrameParams`
(`src/enc/headers.rs:34`) gains the inter fields and the writer mirrors `FrameHeader::parse`
(`src/header.rs`), which has all of them:

| Element (5.9.2) | Value in this scope |
|---|---|
| `frame_type`, `show_frame` | `KEY_FRAME` or `INTER_FRAME`, shown; at depth 1 a hidden `INTER_FRAME` with `show_frame` 0, `showable_frame` 1, shown later by an `OBU_FRAME_HEADER` with `show_existing_frame` 1 (`refresh_frame_flags` 0) |
| `error_resilient_mode`, `disable_cdf_update` | 0 |
| `primary_ref_frame` | `PRIMARY_REF_NONE`; 0 (LAST_FRAME) from step 10 if CDF inheritance pays |
| `order_hint` | frames since the last key frame in display order, mod 128 (a hidden frame takes its display index) |
| `refresh_frame_flags` | section 4.1 |
| `frame_refs_short_signaling` | 0; seven `ref_frame_idx` as section 4.1 |
| `frame_size_override_flag` | 0 (the size is the sequence's) |
| `allow_high_precision_mv` | 0 (step 10 measures 1) |
| `is_filter_switchable`, `interpolation_filter` | 1, `SWITCHABLE` (0, `EIGHTTAP` before step 10) |
| `is_motion_mode_switchable` | 0 (no OBMC) |
| `use_ref_frame_mvs` | not coded without `enable_ref_frame_mvs`; 1 in every inter frame of a stream with `Prune::MFMV` (step 10 (b)) |
| `reference_select` | 0 until step 7; then 1 when the slot of LAST holds another frame than that of LAST2, GOLDEN or ALTREF (0 in the first frame after a key frame, whose slots all hold it; ALTREF is GOLDEN's slot except after a hidden frame) |
| `skip_mode_present` | 0 until step 7; then 1 wherever it is coded (`skipModeAllowed`, which needs `reference_select`: from the second inter frame after a key frame, with `SkipModeFrame` LAST and LAST2; in a frame shown after a hidden frame LAST and ALTREF, one each way) |
| `allow_warped_motion` | not coded (sequence flag 0) |
| `global_motion_params` | `is_global` 0 for every reference |
| `disable_frame_end_update_cdf` | 1 (0 with CDF inheritance, step 10) |
| segmentation, delta q, delta lf, `loop_filter_delta_enabled` | 0, as for key frames |

Tests: for each combination a step introduces, written header parsed back field for field and the
bit position after it checked, in `src/enc/headers.rs` as the key frame header test does.

### 4.4 Inter block syntax and candidate lists

The writer mirrors `inter_frame_mode_info` (`src/inter.rs:67`) and the readers under it
(`read_ref_frames` `:295`, `read_drl` `:280`, `assign_inter_mv` `:407`, `read_mv`
`src/intrabc.rs:89`, `read_mv_component` `:113`). Each symbol is written with the context the
decoder derives, from the same free functions:

- Neighbour contexts from `src/ctx.rs` over `RefNeighbours` (`:942`): `is_inter_ctx` (`:1020`),
  `comp_mode_ctx` (`:1036`), `comp_ref_type_ctx` (`:1068`), the reference contexts
  (`:1134-1168`), `compound_mode_ctx` (`:1173`), `skip_mode_ctx` (`:1001`), `y_mode_ctx`
  (`:984`) for intra blocks in inter frames.
- The mode contexts (`NewMvContext`, `RefMvContext`, `ZeroMvContext`), the DRL contexts
  (`MvStack::drl_ctx_stack`) and the candidates themselves from `find_mv_stack::<true>`
  (`src/mvpred.rs:163`), which takes a `Block` over `&FrameState` and `&FrameHeader`
  (`src/mvpred.rs:25`) and needs no `TileDecoder`.
- MVs through a new `write_mv` (5.11.32 inverse: `mv_joint`, class, class0 or bits, `fr`, `hp`
  when `allow_high_precision_mv`), with the MV context of a normal block; the coded vector is
  checked by `narrow_mv` (`src/mvpred.rs:150`) before it is used.

The search costs symbols from the frozen CDFs of the superblock (as `CostTab` does for
coefficients, `docs/encoder.md:165`); the MV cost is a table per superblock by joint, class and
fraction. Block records (`src/enc/blocks.rs`) gain the inter decisions (references, mode,
`RefMvIdx`, MV difference, `skip_mode`), so pass 2 replays them.

Intra blocks in inter frames are coded with `is_inter` 0 and `intra_block_mode_info` (5.11.22):
the y mode CDF is chosen by block size (`y_mode_ctx`), not by the neighbours as in
`intra_frame_mode_info`; the rest is today's intra search and writer.

### 4.5 Motion search

Integer arithmetic only, with a fixed order and fixed tie breaks (lower cost, then the earlier
candidate), so every SIMD tier and CPU picks the same vector.

1. **Pre-pass (per frame).** The source and LAST's reconstruction reduced to a quarter in each
   direction (2x2 box twice, integers). Per 64x64 superblock (16x16 at that scale), SAD search
   over +-16 samples at that scale (+-64 at full size), seeded by zero and the left and above
   superblock results. LAST's reduced planes are made once at commit and kept for the latest
   frame only (the pre-pass never runs against another reference).
2. **Seeds (per block and reference).** The `find_mv_stack` candidates, zero, and the pre-pass
   vector (for LAST; for the other references scaled by the order hint distance).
3. **Integer search.** By SAD plus the MV rate: every whole sample within 4 of the best seed,
   then a small diamond from the best of those, radius by speed: `Slow` 32, `Default` 16,
   `Quick` 8, `Fast` 4 full samples around the seed, stopping when the centre wins.
4. **Sub-pixel.** Half then quarter sample: the 8 neighbours at each step, each predicted with
   `block_inter_prediction` and the frame's filter, costed by SATD (`crate::simd::satd`) plus the
   MV rate. `Fast` stops at half sample. With `Prune::SUBPEL5` (step 10 (j), in the default) 5
   points per step: the 4 axis neighbours, then the diagonal between the cheaper of each pair.
   With `Prune::BESTSUB` (step 10 (k), in the default) `Fast` instead searches the reference
   ranked first by integer cost only, with the quarter step too.

Range: the reference block stays within the frame plus 128 luma samples on each side, and every
component within the spec's range; beyond that the decoder clamps the reference position, so
farther vectors only waste search.

Chroma takes no search: its vector follows the luma one (7.11.3.3). Blocks under 8 samples in a
dimension (only at `Slow`, where 4x4 partitions exist) use the decoder's sub-8x8 chroma rule;
the step that first codes 4x4 partitions moves that rule (`some_use_intra` and the per-part
`candRow`/`candCol` loop) out of `TileDecoder` into a shared function over `&FrameState`.

### 4.6 Mode decision for inter blocks

Per block, in the partition search that exists today (`src/enc/partition.rs`), with RD cost
`D + lambda * R` in integers (`src/enc/rdo.rs`, the same lambda table by qindex):

- **Single reference.** For each reference: `GLOBALMV` (the zero vector, since global motion is
  identity), `NEARESTMV`, `NEARMV` for each DRL index the stack has, and `NEWMV` with the searched
  vector against each DRL predictor (the cheapest difference wins).
- **Average compound (from step 7).** For the pairs (LAST, LAST2) and (LAST, GOLDEN), and
  (LAST, ALTREF) in a frame shown after a hidden frame (section 2.1):
  `NEAREST_NEARESTMV`, `GLOBAL_GLOBALMV`, and `NEW_NEWMV` with the two single-reference vectors;
  prediction by `mc::compound` (`src/mc.rs:207`) with no weights.
- **Skip mode (from step 7).** When `skip_mode_present`, the block coded as skip mode
  (`NEAREST_NEARESTMV` on `SkipModeFrame`, no residual) is one more candidate.
- Compound and skip mode candidates only for blocks of at least 8x8: the decoder reads
  `comp_mode` only when `Min(bw4, bh4) >= 2` and `skip_mode` only when both sides are at least 8,
  so at `Slow` the 4xN and Nx4 blocks are single reference.
- **Intra.** Today's luma and chroma search, as a candidate beside the inter modes.
- **Residual.** For each inter candidate, `skip` (no residual; for inter blocks the deblocking
  then skips the inner transform edges) against coding the residual. The trials code the
  largest transform the block allows (`txfm_split` 0) with `DCT_DCT`; with `reduced_tx_set` 0 a
  non-skip inter block up to 32x32 still codes `inter_tx_type`, so the writer codes the type's
  index with the inter set CDFs wherever `get_tx_set` gives a set above 0. Step 9 adds, at
  `Slow` only, for the cheapest residual candidate of each block, the split search to depth 2
  and the other inter transform types, with the forward flipADST (an ADST of the reversed
  input) and identity 32 in `src/enc/fdct.rs`; `Default`, `Quick` and `Fast` keep the largest
  transform with `DCT_DCT`.
- **Early exits (search only, never the format).** A candidate whose skip RD cost is at most the
  least the residual could cost (no error, no coefficient bits) is coded as skip without the
  residual search: the decision the search would make. At `Default`, `Quick` and `Fast`, a block
  where such a `GLOBALMV` or `NEARESTMV` skip wins (from step 7 also `GLOBAL_GLOBALMV`,
  `NEAREST_NEARESTMV` and skip mode) tries no intra mode and no smaller partition;
  its error is then at most `lambda` times a few bits over the block. No fixed threshold: a test
  on the mean error per sample lets an error confined to part of the block, or to its DC, skip
  where coding it is cheap. `Slow` takes no exit that changes the result.
- **Chroma on demand (search only, exact).** With `MODEL` a first trial predicts the chroma only
  where the candidate can still have the least cost, or the luma alone settles skip (record (m)).

The quantizer, RDOQ, coefficient writer and reconstruction are today's: `get_tx_set`
(`src/ctx.rs:591`) already takes `is_inter`, and `crate::recon::reconstruct` adds the residual to
the inter prediction exactly as to an intra one.

### 4.7 Frame qindex

Key frames code at `base_q_idx` minus a key offset, inter frames at `base_q_idx`, golden frames at
`base_q_idx` minus a golden offset. The offsets start at 0 and are set in step 11 by the quality
job (lowest bytes that keep the floors and keep a key frame's score near its neighbours').

At depth 1 a hidden frame codes at its quality's `base_q_idx` minus its offset, which is 0, at
least 1 (0 would be lossless, another coding path); every other frame keeps its quality's. The
rate cap ladder steps the quality of the whole call, and the offset applies after it.

### 4.8 Loop filter, CDEF and loop restoration on inter frames

No new code: `lf::loop_filter_frame` (`src/lf.rs:52`) reads `ref_frames0` and the skip and
`is_inter` arrays of `FrameState`, and the mode and reference deltas, off here; `cdef_frame`
(`src/cdef.rs:51`) reads `skips`. The strength searches of `src/enc/filters.rs` run on the inter
reconstruction as they do on a key frame. Loop restoration stays off.

### 4.9 Tiles and threading

Inter frames of a stream form a chain (each predicts from the last), so frames are coded one
after another; parallelism is within a frame (step T): pass 1 and pass 2 by tile, each tile on
its own tile state, and the filter search and the in-loop filters in the decoder's row bands and
column strips, all on one team of threads per frame (`parallel::with_team`, at most
`Limits::max_threads`). Every frame of a video stream (`EncodeOptions::video`) takes
`video_tile_layout` (`src/enc/headers.rs`, step T2), from the size only, and `choose_level` is
given that layout; a still picture keeps `tile_layout`. The spec minimum while its largest tile
holds at most 256 superblocks (one tile up to 256: 640x360 and 1280x720); above, 4 tiles, else
8, in the shape whose largest tile is smallest, if it holds at most 256 superblocks and its last
tile column and row are at least 8 samples: 2x2 at 1920x1080 (135, 135, 120, 120
superblocks), 4x1 at 2560x1440, 4x2 at 3840x2160; when 8 tiles are not enough, `tile_layout`.
Motion search reads the whole reference frame, not only the tile, so tiles cost only the context
and candidate breaks at their edges; the 1080p `video` bench clip (section 6.2) reports the
bytes of the layout against one tile.

Each tile is coded on its own `FrameState` (`FrameState::new_tile`, `src/enc/api.rs:552`), so the
frame positions of `docs/inter-decode.md` section 3.11 apply: `find_mv_stack` and the reference
reads must see frame positions, which the decoder's tile states already provide.

### 4.10 Rate cap

The cap of section 3 is checked on the exact bytes after pass 2 of the frame. A frame that breaks
it is coded again from pass 1 at the lower quality; it is never committed before it passes. Only
the cap window (a ring of `(pts, bytes)` of the units within `window`) is new state.

The retry is per call: every frame of a call (a group at depth 1, or a held frame and a key
frame) is coded at the same quality, each unit is checked in its own window against the ring and
the earlier units of the call, and the call commits only when all of them fit; a call that does
not fit at any quality leaves no trace.

### 4.11 Memory

Charged to the encoder's ledger before allocation, with `checked_*` sizes and
`try_reserve_exact`, as every encoder buffer today:

- At `new`, for the stream: the reference store, 4 distinct frames (section 4.1) and 8 slots,
  `3 W H` bytes each for 4:2:0 `u16` planes (`docs/inter-decode.md:206`), plus the quarter-scale
  LAST planes (`3 W H / 16`); the pts windows: the frame-rate ring of at most
  `max_frames_per_second` entries and, with `rate_cap`, the cap ring of `(pts, bytes)`, at most
  `max_frames_per_second * ceil(window / timescale)` entries (the input checks of section 3 make
  that a bound), both sizes checked.
- Per frame: the frame state with the inter arrays (about 1.1 bytes per pixel,
  `docs/inter-decode.md:211`), the current and CDEF planes (`6 W H`), the source's working copy
  where today's path has one, the quarter-scale source of the pre-pass (`3 W H / 16`), block
  records, and per tile the prediction scratch (two 128x128 `i32` predictions and the filter
  intermediate, `src/mc.rs:34-42`).

Estimate (inference, to be measured by the ledger peak test of step 2): about `24 W H` bytes, so
about 50 MB at 1920x1080 and about 200 MB at 3840x2160. A key frame replaces all slots by one
`Arc`, and a golden frame refreshes slots 3 to 7 together, so the peak is the steady state of 4
distinct frames, not 8. A test pins the ledger peak per size, and a `max_alloc` below it gives
`AllocLimit` at `new`, not in the middle of a stream.

The stream charge at depth `d` (0 or 1) is `(4 + d)` reference frames at the `CurrFrame` size
(each side rounded up to 128), `d` source frames at the exact size (the held frame, rows
packed), the quarter-scale planes and the two rings; at `Speed::Fast` also `2 + d` maps of the
largest block side, 1 byte per 32x32 cell each. The fifth frame is the hidden frame held
beside the slot's old frame while the frame shown after it is coded (or, for a pair the grain gate
leaves ungrouped, the first of the two while the second is coded, with a second quarter-scale
luma plane charged in that frame). 200x120 10-bit 4:2:0 at depth
1 books 568,260 bytes; 1920x1080 10-bit 4:2:0, 39,787,440. While a frame is held, its metadata
(the bytes `max_metadata` counts) is charged with the stream's buffers in every call, and the
unit that shows the hidden frame counts as the call's.

## 5. Steps

Each step is one PR, mergeable alone, on a branch `enc-<topic>-<4 hex>`, with every existing gate
green and still-picture and key-frame bytes unchanged (the hash test). The parity, `enc-oracle`
and quality jobs do not run on pull requests, so each step merges after a green
`workflow_dispatch` run of `ci` on its branch, with the run id and the job summaries in the PR.

Shared code. A step that changes, or adds an encoder caller to, a function the decoder uses
carries the callgrind A/B of `bench.yml` (`base=<main SHA>`) under `docs/benchmarks.md` "Speed
rule for decoder changes" (which covers a second caller on a hot path, `docs/benchmarks.md:207`):
class totals at most +0.1% for the intra streams, the AVIF photo files and the inter streams;
times below +1% (one rerun, else a per-function review); x86_64 and arm64. A
function on the intra path that the encoder also calls gets one instance per caller through a
const generic parameter, not forced inlining. The steps that add such callers say so in their
Must-pass line.

Inter oracle streams. `examples/encx.rs` writes each video as `v-<name>.obu` (the temporal units
one after another) and `v-<name>.recon.yuv` (every shown frame in order, in the layout of
`docs/parity.md` "Encoder"). `enc-oracle.sh` decodes each `.obu` whole and compares the whole
output (dav1d `--demuxer section5 -o` and `aomdec --rawvideo -o` write every frame into the one
file; step 2 confirms it on its first stream), so it needs only a second floor, `MIN_V` for
the `v-` files, and the frame count that `encx` prints in its summary. Each step pins the new
floors from its first green run.

| Step | Scope | Days |
|---|---|---|
| 1 | Shared decoder code: translational inter prediction as a free function | 2 |
| 2 | Video API (feature), inter headers, reference store, all-skip `GLOBALMV` inter frames | 6 |
| 3 | Inter block syntax and MV writer, single reference, residual, intra in inter frames | 8 |
| 4 | Video quality job and video bench | 3 |
| 5 | Motion search (pre-pass, integer, sub-pixel), speeds, early exits | 4 |
| 6 | Four references (LAST, LAST2, LAST3, GOLDEN), refresh pattern | 3 |
| 7 | Average compound and skip mode | 5 |
| 8 | Rate cap and `RateCap` | 3 |
| 9 | Inter transform split and transform types (flipADST, identity 32 forward) | 5 |
| 10 | Measured tools: CDF inheritance, `use_ref_frame_mvs`, switchable filter, 1/8-sample MV | 7 |
| 11 | Tuning (qindex offsets, exits, tiles), fuzz target, feature removed, docs | 4 |

Total: about 50 days.

**Step 1. Shared decoder code.**
Scope: the translational part of `compute_prediction` / `predict_inter` (`src/intrabc.rs:177`,
`:440`), with `reference` (`:596`), as a free function over `&FrameState`, the block position
and size, one reference and its MV (warp is decided per reference, so compound calls it twice
and then `mc::compound`), the filter and a scratch, called by `TileDecoder` and later by the
encoder; masks, OBMC, warp and the sub-8x8 chroma rule stay in the decoder's path. No behaviour
change. The frame CDF setup that the encoder repeats (`src/enc/api.rs:519-520`) stays as it is
until step 10 needs it.
Files: `src/intrabc.rs`, `src/mc.rs`.
Tests: unchanged; one unit test that calls the free function on a hand-built two-frame state
and compares with the decoder's output on the same block.
Must pass: parity gates unchanged (frames, streams, md5); the count A/B (intra-block copy runs
this function in intra streams); `enc-oracle` unchanged.

**Step 2. Inter headers, reference store, all-skip inter frames.**
Scope: `VideoFormat`, `VideoOptions`, `VideoFrame`, `Unit`, `VideoEncoder` behind
`unstable-video` (sections 3, 4.1 to 4.3), the input checks of section 3, key frames by
`force_key` and `key_interval`, the sequence header of 4.2, the inter frame header of 4.3, a
`RefState` clone in `frame_header_bytes`, the reference store and commit, `FrameState::refs` in
frame and tile states, the ledger at `new`.
Inter blocks: a `DebugHooks` mode codes every block as a single-reference `GLOBALMV` on LAST with
`skip` 1, at 64x64 `PARTITION_NONE` plus the forced edge splits (as
`DebugHooks::fixed_partition`), the smallest inter frame dav1d and aomdec accept; this needs the
symbols up to the mode (`is_inter`, the LAST reference bits, `new_mv` 1, `zero_mv` 0), with the
contexts of 4.4.
Without the hook, inter frames are coded as key frames (`key_interval` forced to 1) until step 3.
Files: `src/enc/{mod,api,headers,tile,blocks}.rs`, `src/enc/video.rs` (new), `Cargo.toml`,
`examples/encx.rs`, `tests/encode.rs`, `tests/parity/enc-oracle.sh`,
`.github/ci/Dockerfile`, `.github/workflows/ci.yml` (clippy and tests with the feature).
Tests: header round trips (4.3); round trip through av1-rs's `Decoder` of K P P, K P K P and
10-bit and `Mono` variants, every shown frame equal to the reconstruction; the same bytes at 1, 2,
3, 4 and 8 threads; an error or cancel in frame 3 leaves the next call's bytes as if frame 3 was
never tried; a cancelled forced key frame followed by an inter frame that encodes; `InvalidInput`
for `min_gap` `None`, a `RateCap` with a 0, a `pts` that does not increase, a gap below
`min_gap` and one frame too many in 1 s, each with the state unchanged; ledger peak under
`max_alloc` and `AllocLimit` at `new` below it.
Oracle streams added: all-skip K P P at 64x64, 65x33 (odd), 200x120 4:2:0 and `Mono`, 8 and 10
bit; K P K P; a two-tile-column stream; about 12 streams.
Must pass: `enc-oracle` with the `v-` floor; the count A/B (new encoder callers of
`find_mv_stack`, the `src/ctx.rs` contexts and the step 1 prediction function).
As built, where it differs from the above:
- The hook is `DebugHooks::inter_skip` (it implies `fixed_partition`), and
  `av1::fuzzing::encode_video_debug` is the video encode with hooks and the reconstruction, for
  `tests/encode.rs` (module `video`) and `examples/encx.rs`. 14 `v-` streams: the 12 K P P, one
  K P K P and one of two tile columns, so `MIN_V` is 14 from the start.
- `.github/workflows/ci.yml` is unchanged: the clippy and test commands live in
  `.github/ci/Dockerfile`, which also builds `encx` with `unstable-video` for `enc-oracle`.
- `predict_translation` and `mc::put_pred` take a const generic, the encoder calling its own
  instance, so the decoder's (intra block copy runs both) is compiled as before.
- The sub-8x8 chroma rule of 5.11.33 is not in the encoder yet: the chroma of a 4x4 block is
  predicted as one block, which gives the decoder's samples while every block has the same
  vector on `LAST_FRAME`. Step 3 needs the rule.
- `read_cdef( )` reads nothing for a skip block, so the decoder leaves `cdef_idx` at -1 on an
  all-skip 64x64, where the encoder's filter search still stores an index. The output is the
  same (CDEF leaves an 8x8 whose blocks are all skip as it is); step 3 writes `cdef_idx` at
  the first non-skip block of the 64x64 instead of its first block.
- `new` books the stream's buffers only; a `max_alloc` that holds them but not a frame's
  working set fails at the frame's `encode` (state unchanged), not at `new`, because the
  working set has no bound before the frame is coded.

**Step 3. Inter block syntax, single reference.**
Scope: section 4.4 for one reference: `NEARESTMV`, `NEARMV` with DRL, `GLOBALMV`, `NEWMV`;
`write_mv`; intra blocks in inter frames; inter residual with the largest transform and
`DCT_DCT`, written as the `DCT_DCT` index of `inter_tx_type` with the inter set CDFs where the
set is above 0 (step 9 adds the other types); `skip` decided by RD; mode decision of 4.6 on LAST;
motion search as a +-16 integer full search without sub-pixel steps (step 5 replaces it); block
records with inter fields; MV and mode cost tables. `key_interval` no longer forced.
Files: `src/enc/{tile,mode,partition,blocks,cost,video}.rs`, `src/enc/inter.rs` (new: inter
candidates and writers), `examples/encx.rs`, `tests/encode.rs`.
Tests: `write_mv` against `read_mv` on every joint and class, both precisions; the MV at the range
limit; round trips as step 2 on moving content.
Oracle streams added: synthetic sequences of the existing test images (`tests/encode.rs`) shifted
by whole and fractional samples per frame, noise, a cut to another image, a block moving over a
background, vectors that point past each frame edge; 4:2:0 and `Mono`, 8 and 10 bit, at every
`Speed` (Slow brings 4x4 partitions and the sub-8x8 chroma rule).
Must pass: `enc-oracle` with the raised floors; the count A/B (the further `src/ctx.rs` contexts
and `find_mv_stack` paths that single-reference coding calls).
As built, where it differs from the above:
- The writers live in `src/enc/inter.rs` (`write_inter_block_mode_info`, `write_mv`,
  `MvCost`, the search) and the block coding in `src/enc/tile.rs` (`code_inter`, `code_intra`);
  `src/enc/cost.rs` and `src/enc/blocks.rs` are unchanged. The writers double as the mode cost:
  a write with `write` false returns the rate from the CDFs without coding, so the only table
  is `MvCost`, rebuilt per superblock for the motion search.
- The step 2 `code_inter_skip` is gone; `DebugHooks::inter_skip` still exists and goes through
  `code_inter` with the `GLOBALMV` skip decision (same symbols, so the step 2 `v-` streams
  keep their bytes).
- `cdef_idx` is written at the first non-skip block of the 64x64, as `read_cdef( )` reads it,
  and the encoder's stored index is -1 until then. An all-skip 64x64 ends at -1, as in the
  decoder, when pass 2 runs (`cdef_bits` above 0); without pass 2 it keeps the index the filter
  search gave it (output-neutral: CDEF leaves an 8x8 whose blocks are all skip as it is).
- The sub-8x8 chroma rule of 5.11.33 is `intrabc::pred_parts::<ENC>` over `&FrameState`, called
  by the decoder (`false`) and the encoder (`true`).
- Mode decision: the inter candidates on LAST in the order `GLOBALMV`, `NEARESTMV`, `NEARMV`
  (each `RefMvIdx`), `NEWMV`, each with skip and with residual; one prediction and residual
  trial per distinct vector; the least cost wins and ties go to the earlier. Intra runs after
  the inter trials (so its own fast path holds) and wins ties; a winning inter block is coded
  again over the intra state.
- `NEWMV`: the +-16 full search is centred on the zero vector, scored by SAD times 8 plus the
  MV rate against the `RefMvIdx` 0 predictor at the RD lambda, ties to the earlier position in
  raster order; the vector is then coded at the `RefMvIdx` with the least mode and MV rate.
  Positions whose reference block leaves the frame by more than 128 samples are not tried.
- `TxTypes` is not written for inter blocks: every inter transform is `DCT_DCT`, the initial
  value (step 9 now fills it; see its as-built notes).
- The RD `Snapshot` also saves `InterTxSizes`, `RefFrames`, `IsInters` and `Mvs`; `SkipModes`
  and the compound arrays are not saved (step 7 must add them).
- The encoder has its own `txfm_split_ctx` (depth 0), tested against the decoder's.
- The `Quick` rule that reads the `PARTITION_NONE` block's `tx_depth` sees 0 for an inter
  block.
- Pass 2 clears `IsInters` for every inter frame, so that positions not coded yet read as
  not written for the MV scan.
- 45 `v-` streams with the search join the 14 of step 2 (docs/parity.md), so `MIN_V` is 59.

**Step 4. Video quality job and bench.**
Scope: the video quality job of section 6.1 and the `video` bench mode of section 6.2, run first
on the encoder of step 3, so that step 5's search gain shows in its own PR.
Files: `examples/encq.rs`, `examples/encbench.rs`, `tests/parity/enc-quality.sh`,
`tests/parity/bench.sh`, `.github/ci/Dockerfile`, `.github/workflows/{ci,enc-bench}.yml`,
`docs/parity.md`, `docs/benchmarks.md`.
Tests: the clip builder gives the same frames on every run (hash of the first clip).
Must pass: `enc-oracle`; the video quality gate (section 6.1) at the default; the bench numbers
(minutes of encode per minute of 1080p30 10-bit video at 1 and 4 threads, section 6.2) and the
job time in the PR.
As built, where it differs from the above:
- The gate is a new `ci.yml` job, `quality-video`, one job per bit depth (matrix 8 and 10, in
  parallel), the Dockerfile target `quality-video-report` with the build-arg `ENCQ_VIDEO`,
  which selects a video mode of `tests/parity/enc-quality.sh`; the still `quality` job is
  unchanged. Like `quality`, it runs on push to `main` and on dispatch, not on pull requests.
  The 8-bit job uses the 32 `enc/8` photographs, the 10-bit job the 10 `enc/16` ones, both
  restored from the Actions cache that the job `enc-corpus` fills once (docs/parity.md
  "Encoder quality"). Later, for job time, each bit depth became n shard jobs
  `quality-video-shard` (`ENCQ_SHARD=<i>/<n>`, n = 5 for one spec; each codes and scores a
  fifth of the clips, no gate) and one merge job, which keeps the name `quality-video` and its
  artifact, reads the shards' result lines (`ENCQ_SHARD=merge/<n>`) and applies the whole gate.
- Each frame is scored by the still job's tools: dav1d decodes a clip into one `.yuv`, the new
  `encq torgbn` writes one PPM per frame, and the `ssimulacra2` binary runs once per frame.
  `encq vclip` (feature `unstable-video`) builds and codes a clip; `encq vy4m` (no feature)
  writes the same frames as Y4M for the bench, so there is one clip builder.
- Photographs: a set takes the first photographs in list order of at least 5/4 of the clip's
  width and height (800x450 and 1600x900); photograph B of `cut` and `slide` is the next
  photograph of the same set, cyclic. The motions need only about W + 100 by H + 42, which
  `encq` asserts.
- Motions: `pan` moves by 52 and 20 sixteenths of a sample per frame (3.25 and 1.25 samples, so
  the phase runs through 0, 1/4, 1/2 and 3/4); `zoom` steps from 1 down to 3413/4096 per output
  sample about the centre; `cut` switches to B's pan at frame 15; `slide` moves B's centred
  half-size crop from (W/8, H/8) to (W/2, 3H/8). All are bilinear at 1/16 sample, rounded.
- Noise: the same value on R, G and B (grey), uniform over -3 to 3 code values at 8 bit and that
  times 256 on a 16-bit photograph, added in RGB, so the scorer's reference is exactly the source
  frame and Y' gets a standard deviation of 2 at 8 bit and 7.99 at 10 bit (noise drawn per
  channel would give Y' about 1.34 at 8 bit).
- Coding: `key_interval` 60 (the caller's 2 s at 30 fps; one key frame per 30-frame clip),
  4:2:0, one thread per clip (`xargs -P` runs one clip per CPU; the bytes do not depend on the
  thread count). Each result line also carries the frame's `base_q_idx`.
- Failing floors: the clips with a frame below the failed floor (70 when the 1st percentile
  fails, else 60) are coded again at `key_interval` 1; a clip's floor is 60 when the minimum
  gate failed and its own minimum is below 60, else 70. The job fails whether the verdict is
  "content error" or "encoder"; only the label differs.
- The hash test is a unit test in `examples/encq.rs` on synthetic stand-in images (exact
  positions of the pan, the noise statistics, the cut, slide and zoom, and every motion built
  twice to the same hash), with `test = true` on the example in `Cargo.toml` so `cargo test`
  runs it. The real first clip's hash (the first 640x360 `pan` clip) is printed by every run
  and checked against `VHASH8` and `VHASH10` in the script, pinned from the first green run
  (ci 49596395079), and against the same clip built again in a second process (`encq vy4m`).
- The compression sweep (qualities 55, 70 and 85, `key_interval` 1 and `aomenc`) is left for a
  later step: `ci.yml` has no dispatch inputs, and the sweep (aomenc in two shapes, bytes
  interpolated per clip at the same mean score, a median over clips) is about 100 lines of
  shell and awk and about 2.5 hours per bit depth (risk 14), while nothing uses its number
  before step 6. `vclip` already takes `key_interval`, so only the orchestration is missing.
- The bench is the speed value `video` of `enc-bench.yml` (push to `main` and the default
  dispatch run it), `tests/parity/bench.sh enc video <threads>`: `encq vy4m pan-noise` over the
  first `enc/16` photograph (the only file fetched) and `encbench video`, built as a second
  binary `av1-encbench-video` with `--features fuzzing,unstable-video`, because only
  `av1::fuzzing::encode_video_debug` with `DebugHooks::tile_layout_log2` can force one tile.
  `av1-encbench` stays featureless, so the photograph A/B against older bases still builds. The
  one-tile encode is a second, untimed pass over the same frames, in the 1-thread job only
  (the bytes do not depend on the thread count). The clip is read one frame at a time (about
  370 MB in all).
- The scripts stay POSIX `sh` with `set -u`, as every script in `tests/parity` (ci.yml's
  `test` job checks them with `sh -n` under dash).
- Job time: the measured time of `quality-video` per bit depth goes in the PR; if the gate run
  alone passes 60 minutes, the 640x360 set drops to 4 photographs (risk 14).

**Step 5. Motion search and speeds.**
Scope: section 4.5 (pre-pass, seeds, diamond, half and quarter sample by SATD of the decoder's
prediction) and the early exits of 4.6.
Files: `src/enc/{inter,video,partition}.rs`, `src/enc/motion.rs` (new).
Tests: the search finds a known global shift (whole, half and quarter sample) on synthetic
frames; the same vector on every SIMD tier (`AV1_SIMD=scalar` against the best).
Must pass: `enc-oracle`; the quality gate; the count A/B (`block_inter_prediction` gets an
encoder caller); bytes and bench numbers against step 4 in the PR.
As built, where it differs from the above:
- Files: also `src/enc/tile.rs` (the intra exit, the `prepass` and `inter_pred` fields),
  `src/enc/api.rs` (`FrameCtx::last_quarter`, the pre-pass), `src/mc.rs` and `src/intrabc.rs`
  (`scale_mv` and `block_inter_prediction` take `const ENC: bool`, the decoder `false`).
- `src/enc/motion.rs` works on plain luma views (`Luma`) with the SIMD tier as an argument, so
  its tests need no frame state. The SAD is scalar (there is no SAD kernel); the SATD is
  `simd::satd`, equal to the scalar one on every tier, so the vector is the same on every tier
  and at every thread count.
- Pre-pass: luma only. LAST's quarter-scale luma is `VideoEncoder::last_quarter`, allocated at
  `new` and made again at every commit (key frames too); `stream_charge` already booked the
  quarter-scale planes with chroma, which is kept so the ledger figures do not move. The
  source's quarter-scale luma and the vectors are booked on the frame's ledger. The pre-pass
  runs on the calling thread before the tiles, over the whole frame in raster order, so it
  crosses tile edges and gives the same vectors at every thread count; not for key frames,
  `encode` or `DebugHooks::inter_skip`. Per superblock it is the best of the seeds zero, left
  and above by SAD, then a diamond of one quarter-scale sample within +-16 of zero (the
  reference block within the quarter-scale plane plus 32), not an exhaustive +-16 search: about
  10 to 30 SADs per superblock instead of 1089. If the quality job shows misses, the full
  search is the fallback (about 142 M sample differences per 1080p frame, serial).
- Seeds in the order stack, zero, pre-pass, rounded to whole samples (ties up), invalid and
  repeated ones dropped. Integer stage: `satd_cost( 8 * SAD, rate, lambda )` (the units of
  step 3's search) with the rate to the `RefMvIdx` 0 predictor; every whole sample within 4 of
  the best seed (`motion::WINDOW`, 80 SADs, each stopped once it cannot win), then the diamond
  from the best of them, which tries above, left, right, below and moves to the cheapest
  strictly cheaper one. Sub-pixel: the 8 neighbours at
  half a sample around the integer best, then at a quarter around the half best, each scored
  by `satd_cost( SATD, rate, lambda )`; a neighbour wins only when strictly cheaper. With
  `force_integer_mv` (never set today) there is no sub-pixel step. The `NEWMV` vector is then
  coded at the `RefMvIdx` with the least mode and MV rate, as in step 3; a block where no seed
  is in range has no `NEWMV` candidate.
- The window is there because the diamond alone stopped on false minima: on the period-17
  pattern of the 64x48 shift test the SAD from zero has a local minimum at one sample down, and
  the pre-pass seed (reduced 4 times each way, where the pattern averages out) lands about 1.5
  samples off, so `video_inter_smaller_than_key` coded the residual at near key-frame cost (534
  bytes against 540). The window crosses any minimum within 4 samples of the seed; past that,
  on a planar area, the diamond still stops on the first point of a line of near-zero SAD.
- Skip exit (`inter::skip_settled`): a candidate skips its residual trial when
  `rd_cost( SSE, skip_rate[ 1 ] ) <= rd_cost( 0, skip_rate[ 0 ] + split_rate )`, skip's cost
  against a lower bound of the residual's (the mode rates are the same on both sides), so the
  decision is the one the trial would make. It fires only on near-exact predictions (at 8 bit
  lambda is about 4.5 squared steps per bit, so the SSE over the whole block is a few tens at
  most). The first build tested the mean SSE per sample against the quantizer's dead zone,
  `64 * SSE < dz^2 * samples`; the dead zone bounds each coefficient, and one coefficient can
  hold a transform block's whole energy, so that test let a 64x64 block skip an error worth
  about 26,000 bits of lambda (a DC offset of 5 at 8 bit, or an error confined to a sixteenth
  of the block with an RMS of 21). The quality gate failed on it (8 bit min 76.8 to 46.0, 10 bit
  79.8 to 38.4; noise clips froze, pans blurred, the slide left trails, and inter frames were 5
  times smaller), and the video bench's 1.25 s per inter frame came mostly from it.
- Intra exit in `TileEncoder::code_block`, partition exit in `partition::search` after the
  `PARTITION_NONE` trial; both on `InterDec::ends_search`: a skip with `GLOBALMV` or
  `NEARESTMV` that the skip exit settled (`InterDec::settled`, the encoder's only), so its error
  is at most `lambda` times a few bits over the block and no alternative can be visibly better.
  The first build ended the search on any such skip that won, which mostly meant one forced by
  the dead-zone test, and so also lost the intra and split alternatives that would have
  contained the error. The partition exit applies at `Fast` too, where no gate exists, and not
  at the frame edge, where the first partition is not `PARTITION_NONE`. `Slow` takes none of
  the three exits, so it differs from step 4 by the search alone.
- `DebugHooks::inter_skip` returns before the search and runs no pre-pass, so the `v-` streams
  of step 2 keep their bytes; still and key-frame bytes are unchanged (no inter block, no
  pre-pass).
- Tests: the six of `src/enc/motion.rs` (the two box filters, the pre-pass and the per-block
  search on known whole, half and quarter sample shifts, the 64x48 shift's pattern whose SAD
  has local minima, the same vector on every tier of the host, vectors in range),
  `video_still_inter_round_trip` (a still picture at every speed),
  `video_inter_quality_holds` (below), and the failed-frame test now also checks
  `last_quarter`.
- `video_inter_quality_holds` puts the quality gate's failure in the test job: on the shift,
  the moving block, the pan, a slide and a fade at 128x96, 8 and 10 bit, 8 frames at
  `Default`, each inter frame's PSNR is above 30 dB, and on the fade (a flat luma 4 brighter per
  frame, flat chroma) the error is at most 1 squared step per sample in 8-bit units. The
  dead-zone exit skipped that step (`GLOBALMV` skip, MSE 10.7 over the planes, under its limit
  of 19 per sample) and then ended the search; the RD decision codes it for a few bits a block.
- Not measured when written: the split of an inter frame's time (no profile ran), the bench,
  the bytes and the quality gate; their numbers are in the PR. With the exits limited to
  settled skips, most of the bench's step 5 gain (21.1 s to 1.25 s per inter frame) goes:
  noisy content has no near-exact prediction, so every block runs its residual trial, the
  intra search and the partition tree again. What stays is the search's own saving (the
  window, diamond and sub-pixel stages against step 4's 1089 SADs a block).
- What a later step needs for the interim target, by reading (none is in 4.5 or 4.6):
  - A profile of `encbench video` first: the share of the filter search, pass 2, loop filter
    and CDEF in an inter frame is unknown, and none of them got faster here.
  - SIMD motion compensation (`docs/inter-decode.md` step 8): `block_inter_prediction` is
    scalar with a clamp per tap, and the search now calls it up to 17 times per block on top
    of every trial.
  - `NEWMV` is searched before the exits can fire. Trying `GLOBALMV` and `NEARESTMV` skip
    first and not searching when one ends the block changes results, so it needs the quality
    job.
  - A candidate whose skip SSE is far above the best one's still runs its residual trial (for
    example `GLOBALMV` on a pan); a SAD pre-screen would drop it.
  - Every trial predicts chroma, also for candidates that luma already rules out.
  - Content where the exits do not fire (anything but a near-exact prediction) still runs the
    full intra search and partition tree of a key frame. Pruning intra or the tree by the
    inter cost or the pre-pass SAD is outside 4.6.
  - The serial pre-pass and the two quarter-scale reductions (inference: 10 to 20 ms per 1080p
    frame) weigh at 4 threads, as does the row imbalance of the 1x4 tiles (4.9).

**Step 5b. Cheaper inter mode decision (accepted change).**
Added after step 5 and accepted in review. Reason: step 5 measured 341.56 minutes per minute at
1 thread and 163.57 at 4 on the x86_64 reference CPU (467.84 and 152.54 on arm64), 7.2 s per
key frame and 11.5 s per inter frame (x86_64, 1 thread), against the interim 60 and 20 of 6.2.
Per inter block the encoder runs the full intra search, the whole partition tree and a residual
trial per inter candidate, and the exact exits of step 5 rarely fire on noisy content. That
cost multiplies in steps 6 to 8 (four references, compound, skip mode), so it is cut before
them. Expected by reading (no profile ran): about 2 to 3 times faster, still short of the interim
target; the rest is sub-pixel motion compensation and the fixed per-frame cost (filter search,
pass 2), which this step does not touch.
Scope: pruning rules of the inter mode decision (4.6), each a bit of `Prune::rules`, in inter
frames only:
- `INTRA` (1, measured): the intra search stops after its SATD scoring stage when the best
  intra score loses to the inter winner's by the margin `intra_margin` (in 1/16). SATD is no
  lower bound of a coded cost (the transform size and type are searched after it), and no
  RD-safe bound across transform sizes and types was found, so the rule is measured.
- `SPLIT` (2, measured): no `SPLIT`, `HORZ` or `VERT` after a `PARTITION_NONE` block that is
  inter and whose luma error is spread evenly over its quadrants (`split_spread`, in 1/16; 48
  makes the test always true).
- `KEEP` (4, dropped, see "As built"): the distinct inter vectors were ranked by SATD of the
  luma prediction plus the mode rate, and only the best `inter_keep` got a residual trial.
- `CHROMA` (8, RD-safe): no chroma intra search when the partial intra cost of the luma alone
  (every term non-negative) already exceeds the inter winner's cost; the decision is the one
  the full search makes.
- `REUSE` (16, exact): the inter winner's prediction is kept from its trial, not made again.
Dropped: an RD-safe lower bound on the intra cost (none found, above), skipping `NEWMV` after
the `GLOBALMV`/`NEARESTMV` exits (it fires only on near-exact content), and new rectangular
pruning (`rect_gate` already does it).
Switches: `DebugHooks::prune: Option<Prune>` (feature `fuzzing`; `None` is the speed's
default). The public encoder takes `Prune::DEFAULT` (`INTRA`, `CHROMA` and `REUSE`; `SPLIT`
failed the held-out half, see "As built") at `Default`,
`Quick` and `Fast`; `Slow` takes no rule, whatever is set, so it keeps the full decision. A spec
string (`av1::fuzzing::prune_spec`: `default`, `<rules>` or
`<rules>-<intra_margin>-<split_spread>`) selects a variant in the bench and the quality job.
Conditions of the review, all required:
1. Every rule is RD-safe or exact (it never changes a decision the full search makes; a test
   shows the same units with it on and off) or measured: it lands with the quality job at both
   bit depths, the minimum and the 1st percentile within 1.0 of step 5 (8 bit: min 76.77, p1
   78.18; 10 bit: min 79.48, p1 80.32), and with the bench cells.
2. No fitting to the 50 clips: each measured bound is tuned on the clips of even index (6.1)
   and the PR reports the quality job on both halves (`video_half` of ci.yml: `even`, `odd`;
   the summary of a run of all clips has the sets `even` and `odd` beside `all`; a half run
   has only its own half).
3. The speed gain per rule is an ablation table: one `enc-bench.yml` dispatch with `speeds`
   `video` and `masks` (for example `27,26,25,19,11,0`: all on, each rule off in turn, all
   off) times every variant in one `encbench` process on one runner, each frame coded by every
   variant in order before the next, since the runner CPU moves the numbers by up to 30%.
4. This entry, with its reason.
5. The reference CPUs of 6.2: target progress is reported on them only, and the bench summary
   says whether its runner has one.
Tuning: one ci.yml dispatch with `video_half` `even` and `video_prune` set to `0` plus one spec
per bound value (for example `2-0-4,2-0-8,2-0-16,2-0-48` for `SPLIT`); the bound kept is the
most pruning one whose even-half minimum and 1st percentile are both within 0.5 of variant
`0`'s at 8 and 10 bit (0.5 leaves room for the rules together). `SPLIT` first, then `INTRA`
with `SPLIT` fixed. Then one dispatch with `video_half` empty and `video_prune` `0,1,2,27`
checks condition 1 on each half and on all clips. A rule whose own
bench cell gains under 3% is dropped.
Files: `src/enc/{api,tile,partition,inter,mode,motion}.rs`, `src/fuzzing.rs`,
`examples/{encbench,encq}.rs`, `tests/parity/{bench,enc-quality}.sh`, `.github/ci/Dockerfile`,
`.github/workflows/{ci,enc-bench}.yml`, `tests/encode.rs`.
Tests: `CHROMA` and `REUSE` give the same units and reconstruction on and off; `Slow` gives the
same units with every `prune` value; each measured rule changes the units on content where it
fires (a test of its switch); a round trip with every rule on; `video_inter_quality_holds` and
the still and key-frame hashes unchanged.
Must pass: `enc-oracle`; the quality gate on both halves (condition 1); the ablation table and
the bench cells at 1 and 4 threads in the PR, the reference CPU marked.
As built, where it differs from the above or adds to it:
- Every rule reads `TileEncoder::prune`, which is `Prune::OFF` at `Slow` and in pass 2; none
  can fire in an intra frame (each needs an inter block or the inter search), so still and
  key-frame bytes do not move. All arithmetic is integer, ties keep the order of step 5, and
  the SATD is `simd::satd` (equal on every tier), so the output is the same at every thread
  count and SIMD tier.
- `INTRA` (gated): each trial of `inter::search_inter` also takes the SATD of its luma
  prediction (`TileEncoder::luma_satd`); the winner's score is `satd_cost( SATD, rate )` with
  the rate of `is_inter` 1 and its mode info (`InterBest::score`). `mode::staged_search` gets a
  `stop`: with it `DC_PRED` is scored too (it still ranks as 0, so the full trials are those of
  step 5 when the rule does not fire), and when every stage-1 and stage-2 score `s` has
  `16 * (s + r) > (16 + intra_margin) * score`, `r` the `satd_cost` of the rate of `is_inter`
  0, no full trial runs, `search_luma` returns `None` and `code_intra` returns `u64::MAX`, so
  the block is coded inter. Not with `fixed_modes` or at `Slow` (no scoring stage).
  `TileEncoder::code_block` passes the inter winner to `code_intra` only with a finite cost.
- `SPLIT` (gated): in `partition::search`, next to the exit of 4.6, from the luma squared error
  of the four quarters of the `PARTITION_NONE` block as `CurrFrame` holds it after its trial
  (`partition::even_error`, `TileEncoder::sse`): no other partition when the block is inter
  and `64 * max <= (16 + split_spread) * sum`. Every speed but `Slow`, `Fast` too.
- `KEEP` (gated), dropped: before the trials, each distinct vector was scored by
  `motion::pred_satd` (one luma prediction into the search scratch) and `satd_cost` with the
  rate of `is_inter` 1 and its least mode rate; only the `inter_keep` of least score got a
  trial. The ablation (`enc-bench.yml` run 49684853409, one job, one runner, the 60 frames of
  1920x1080 10-bit) measured the rule on at +1.5% to +2.1% time per inter frame and -0.10%
  bytes: the scoring pass costs more than the trials it saves, so it does not pay. The rule,
  its bound `inter_keep` and its code are gone; bit 4 is free and `prune_spec` refuses it, so
  the other bits keep their values. The search state of `new_vector` stays
  `inter::with_search`.
- `CHROMA` (RD-safe): in `TileEncoder::code_intra` between `txfm::search_tx` and
  `mode::search_chroma`, from the luma result `search_tx` leaves (`done_y`): when
  `rd_cost( SSE_y, rate_y + is_inter 0 + y_mode + angle_delta_y )` is above the inter
  winner's cost, `code_intra` returns `u64::MAX`. The full intra cost adds only non-negative
  terms to that (`rd_cost` is monotone and saturates), and inter wins only when strictly
  cheaper, so the decision is the full search's. The state ends the same: `code_inter`
  rewrites every array and context it reads; `UVModes` of the block keeps an older value,
  which no reader of an inter block reads.
- `REUSE` (exact): each trial copies its 3-plane prediction into the slot of its candidate,
  and `code_inter` of the winner on the search path copies it back
  (`TileEncoder::pred_slot`) instead of predicting again. The slots are a charged `Vec` of
  `inter::MAX_CANDS` x 3 x 64x64 samples (835 KB per tile) made by `start_inter` only with the
  rule on, not in `ResidScratch` as planned, so key frames and still pictures book nothing
  more. The copied area is the one `predict_inter_block` writes: `CurrFrame` is a whole number
  of superblocks, so no block is clipped. The write pass and pass 2 predict as before.
  Kept although its bench cell gained 2%, under the 3% of the drop rule: the rule is exact
  (the output does not change) and the gain grows with the trials of steps 6 to 8.
- Tuning (even clips, ci.yml run 49696712428): `INTRA` lost no quality at any margin;
  `intra_margin` stays 8 (the best intra score must lose by half again, so only clear inter
  wins stop the search). `SPLIT` never fired at `split_spread` 0, lost up to 0.77 on the even
  half at 2, and more at 4 and 8.
- Held-out check (all clips, ci.yml run 49703732301), minimum / 1st percentile:

  | Variant | 8 bit, all | 8 bit, odd | 10 bit, all | 10 bit, odd |
  |---|---|---|---|---|
  | `0` (step 5) | 76.77 / 78.18 | 77.28 / 78.13 | 79.48 / 80.32 | 79.48 / 80.22 |
  | `25` (default) | 77.01 / 78.17 | 77.29 / 78.09 | 79.48 / 80.32 | 79.48 / 80.23 |
  | `27-8-2` (and `SPLIT`) | 74.43 / 75.00 | 74.43 / 74.76 | 77.61 / 77.90 | 77.61 / 77.73 |
  | `27-8-4` | 73.76 / 75.07 | 73.76 / 74.40 | 77.28 / 77.70 | 77.28 / 77.50 |

  `SPLIT` fails condition 1 on the odd half at every bound that fires (the even-half tuning
  overfit), so `Prune::DEFAULT` is rules 25 with `intra_margin` 8 (`split_spread` 16 is kept
  only as the bound of a `DebugHooks` variant). `SPLIT` stays as a `DebugHooks` option, off by
  default, as the base of comparison for the RD-based split prune of step 5c, which deletes
  it.
- Speed (ablation, enc-bench.yml run 49703728849, one job per cell, minutes per minute):
  variant `0` 342.70, `25` 170.41 on the x86_64 reference CPU at 1 thread (11.50 and 5.66 s
  per inter frame); 469.51 and 245.36 on arm64 at 1 thread, 153.15 and 90.17 at 4. Bytes of
  `25` against `0`: +0.007%. About 2 times faster, short of 60 and 20 (step 5c).
- Tests (`tests/encode.rs`, `mod video`): `video_prune_exact_rules` (`CHROMA` and `REUSE`
  each off with the others on, and alone against no rule: the same units and reconstruction,
  shift and noise at 8 bit, cut and pan at 10 bit, 128x96), `video_prune_off_at_slow`,
  `video_prune_gated_rules` (each measured rule alone at its most pruning bound round trips on
  the six moving contents, and `SPLIT` changes the units of at least one: a test of its
  switch; `INTRA` need not change these small clips, so it is checked for a valid stream
  only). The existing video tests run at the default hooks, which is `Prune::DEFAULT`.

**Step 5c. RD-based split prune and SIMD for the motion search (accepted change).**
Added after step 5b and accepted in review. Reason: step 5b measured 170.41 minutes per minute
on the x86_64 reference CPU at 1 thread (5.655 s per inter frame), and 245.36 and 90.17 on arm64
at 1 and 4 threads, against the interim 60 and 20 of 6.2. Its `SPLIT` rule had the largest gain
and failed quality, on the even half already and then on the held-out clips. The 5b ablation
(enc-bench.yml run 49703728849) bounds where the
time goes. Variant `27` (`SPLIT` on at `split_spread` 16) against `25` cuts the inter frame from
5.655 to 0.839 s on x86_64 at 1 thread (85%), 8.148 to 1.281 s on arm64 at 1 (84%) and 2.997
to 0.671 s at 4 (78%). So at least that share is spent in the partitions tried after an inter
`PARTITION_NONE`. Within each block, by reading, the motion search's sub-pixel stage
(`motion::pred_satd`: 17 calls of `mc::block_inter_prediction::<true>` and `simd::satd`) and
the trials' predictions (`predict_translation::<true>`) are scalar, except the AVX2 SATD. No
profile covers the video encoder. The last `profile.yml` run (48496329191, 2026-12-10) predates
it, and `profile.sh` profiles only the photo bench, from a build without `unstable-video`.
Why `SPLIT` failed (inference, ci.yml run 49703732301): the loss is on the noise clips. Their
8-bit minimum went from 77.95 to 74.43 and their inter bytes per frame from 18699 to 7043; the
other motions stayed within 1. Until step 9 an inter block takes its largest transform, and a
64-sample transform codes only its 32x32 corner. On noise drawn fresh per frame, the split is
then the only way to reach smaller transforms. Noise also spreads its error evenly over the
quarters, which is where `even_error` fired.
Correction of the 5b record ("the even-half tuning overfit"; the record itself stays as it is):
the even half already showed the failure. In the tuning run (ci.yml run 49696712428) bound 2
lost 0.75 (min) and 0.77 (p1) at 10 bit, outside the 0.5 of the tuning rule. Its noise clips
lost 2.15 at 8 bit (80.45 to 78.30) and 3.13 at 10 bit (83.07 to 79.94); at 8 bit the half's
minimum is the slide clip's (76.77), so a test of the half alone could not see the noise loss.
The tuning rule below therefore tests each motion set.
Scope, in this order:
1. Profile of the video encoder (no output change). `profile.sh` also builds the bench clip as
   `bench.sh` does (`encq vy4m pan-noise 1920 1080 60` over the first `enc/16` photograph) and
   runs `perf record` of `encbench video` at 1 thread. That needs a profile build with
   `--features fuzzing,unstable-video`, as `av1-encbench-video` is built. The reports are
   `video.*`, with the same sorts as `enc.*`. `profile.yml` gets an input `arch` (`x86_64` or
   `arm64`; the runner `ubuntu-24.04` or `ubuntu-24.04-arm`, as `enc-bench.yml` picks it). Two
   dispatches, both at the best tier: x86_64 and arm64. arm64 has NEON for every family but
   `ftx`, `quant` and `satd`, so a scalar x86_64 run would not stand in for it. If perf cannot
   record on the arm64 runner, a `simd=scalar` x86_64 run replaces it, read as an upper bound
   for the scalar families only. The self time by source file goes in this entry before part 3
   is chosen: `src/mc.rs` (motion compensation), `src/enc/motion.rs` (SAD), `src/enc/rdo.rs`
   and `src/simd/satd` (SATD), `src/simd/ftx` and the forward transform, `src/simd/quant` and
   the quantizer, and the rest (inverse transforms, entropy, intra, filters). Accepted in
   review: the self time of the intra search within inter frames is its own line (`INTRA` is
   the largest rule, +72% when off), and when the profile puts most of the gap to 60 and 20 in
   the algorithm rather than in exact SIMD work, the report gives one or two concrete options,
   none started before review.
2. `FLOOR` (32, gated, bound `split_floor` in 1/16) replaces `SPLIT`. After an inter
   `PARTITION_NONE` block, no `SPLIT`, `HORZ` or `VERT` is tried when every luma quarter of the
   block, as `CurrFrame` holds it after the trial, has
   `4096 * sse_q <= lambda * split_floor * n_q`. Here `sse_q` is `TileEncoder::sse` of the
   quarter, `n_q` its samples inside the image (`sse` clips to the image, so a quarter at the
   bottom or right edge counts only those; a quarter with none passes), and `lambda` is
   `rdo::lambda` (1/256 of SSE per bit). That is, the error per sample is at most
   `split_floor / 16` bits' worth of lambda.
   - Why this test: at the RD optimum of a high-rate quantizer, `-dD/dR = 2 ln 2 * D` per
     sample. So a quarter coded to the slope lambda keeps an error of about `lambda / 1.39` per
     sample, which is `split_floor` about 12, near the `q^2 / 12` of a uniform quantizer of
     step `q`. A quarter at or below that floor leaves little for its own partition to code. A
     quarter above it holds error that a smaller transform, another vector or a coded residual
     can reach (the zero-out of a 64 transform on noise, a skip, the dead zone).
   - What it does not see: the test reads error only. A `NONE` that reaches the floor through
     a costly residual passes, while a split with a vector per quarter might reach the same
     error at fewer bits. The quality score cannot see that loss, so the bytes are a condition
     of the tuning and of the held-out check (below).
   - Testing each quarter, not the block's mean, keeps an error confined to one quarter from
     passing, which is the lesson of the dead-zone exit of step 5.
   - It is the converse of `SPLIT`: `SPLIT` pruned by the shape of the error whatever its size,
     `FLOOR` prunes by its size in every quarter. On noise it should fire at 32x32 and below,
     where 32 transforms code the noise, and not at 64x64 (inference).
   - Speeds as `SPLIT`: every speed but `Slow`, `Fast` too. In code, `partition::even_error`
     becomes `partition::at_floor`, with the same four `te.sse` calls, the new comparison, and
     the same place in `search`, called only when the block has another partition to try
     (`n > 1`; at `Default` an 8x8 block has none).
3. `simd::mc` (exact), only if the x86_64 profile of part 1 gives `src/mc.rs` at least 15% of
   the video encoder's self time (the best tier, whose other families are the most vectorised,
   so the share is the lowest of the profiles).
   - It is the first kernel of the family `src/simd/mc/{mod,avx2,neon}.rs` that
     docs/inter-decode.md step 8 plans; that step later adds the decoder's kernels to it.
   - One kernel, `simd::mc::prep`: the unscaled 2-D sub-pixel prediction to `i32`, equal to
     `mc::block_inter_prediction`. The filter row is an argument, so the 4-tap rows of
     `filter_index` 4 use the same kernel.
   - It takes steps of 1024 only (the encoder never scales a reference), `round0` 3 (8 and 10
     bit), sides 4 to 64, and an 8-tap window inside the plane. Anything else goes to
     `mc::block_inter_prediction::<true>`.
   - Tiers: AVX2 (also on the AVX-512 tier, as `simd::satd` does) and NEON.
   - It is exact in 16-bit lanes. The regular filter's largest sum of positive taps is 156
     (`src/consts.rs`), so a 10-bit horizontal intermediate is at most 1023 * 156 / 8 < 2^15.
     Both passes multiply into `i32` (`vpmaddwd`, `vmlal_s16`), and `Round2` is an add and an
     arithmetic shift.
   - Edge blocks fall back to the scalar code, a known ceiling. If the profile shows their
     share matters, copy the clamped window into scratch as docs/inter-decode.md 3.6 plans.
4. NEON tier of `simd::satd` (exact). arm64 runs SATD as scalar today
   (`src/simd/satd/mod.rs`), and the 16-bit range argument of the AVX2 kernel holds on NEON.
   The forward transform and the quantizer, which every residual trial runs, are scalar on
   arm64 too (`src/simd/ftx` and `src/simd/quant` have no `neon.rs`). They are outside the
   accepted scope (the motion search's MC and SATD); the arm64 profile of part 1 gives their
   shares. Accepted in review: when either ranks above SATD there, its NEON tier joins part 4,
   under the same equal-output test across tiers; a finding that is not exact SIMD (an
   algorithm change) goes back to review.
Not done: SAD (LLVM may already vectorise its in-frame loop; the profile says if it matters),
`put_pred`, the residual loop of `pred_satd`, and AVX-512 kernels
(NEON `ftx` and `quant` now exist).
Const generic plan (part 3): `src/mc.rs` is unchanged. `block_inter_prediction::<false>` stays
the decoder's code; `block_inter_prediction::<true>`, the encoder's scalar instance, is the
fallback and the oracle. `motion::pred_satd` calls
`simd::mc::prep(s.simd, ...)`. `intrabc::predict_translation::<ENC>` takes the tier as a sixth
argument: it calls `simd::mc::prep` when `ENC` is true, else `mc::block_inter_prediction::<false>`
as now. `ENC` is a constant, so the decoder's instance compiles only its own branch, and its one
call (`intrabc.rs:486`) passes a tier it does not read. No `#[inline(always)]`. The encoder
takes its tier from a new `TileEncoder` field, `simd::best()`, or the scalar tier under
`DebugHooks::scalar_inter` in inter frames only. The field goes to `Search::simd`, `resid_satd`
and `predict_translation`, so MC and SATD switch together; on x86_64 that also turns off the
existing AVX2 SATD, and the ablation table says so. `resid_satd` also scores the intra modes of
key frames (`mode.rs:238`), so the key frame keeps `simd::best()` and stays the same in every
variant, as the bench summary says. The decoder changes in a signature only, so "Speed rule for
decoder changes" applies in full on x86_64 and arm64: the count A/B (class totals at most
+0.1%) decides and the times (below +1% in every cell, arm64 AVIF at 1 and 4 threads) are the
check. Expected near 0, not 0: the sixth argument of a non-inlined
`predict_translation::<false>` can add a few instructions per call.
Equal output (parts 3 and 4; no quality run):
- Kernels: `simd::mc::check` compares every tier against `block_inter_prediction::<true>`
  over all 16 x 16 fractional pairs, filter index 0 and 4, sides 2 to 64, bit depth 8 and 10,
  and positions at and past the plane edges. A fuzz target `simd_mc` is added, since
  docs/safety.md asks for one cross-tier target per family. NEON SATD joins `simd_satd`.
- Streams: `video_same_bytes_every_cpu` (`tests/encode.rs`, as `same_bytes_every_cpu`) pins the
  FNV-1a of a 6-frame 256x144 4:2:0 clip with fractional motion and noise, at 8 and 10 bit. It
  encodes at `Prune::OFF`, so part 2 does not move it. It is pinned on step 5b in part 1's PR,
  and part 3's PR must keep it. The Dockerfile runs the video tests also with `AV1_SIMD=scalar`
  and `avx2` on x86_64 and `scalar` on arm64; today only the best tier runs them.
- Bench: `encbench video` prints the FNV-1a of each variant's stream. The ablation's
  `scalar:57` row must print the hash of `57`: a byte compare of 1080p 10 bit on both reference
  CPUs.
- Already covered: the "same vector on every tier" test of `src/enc/motion.rs` then covers MC,
  and `enc-oracle` checks the reconstruction against dav1d and aomdec.
Dropped:
- An RD-safe split bound. It would have to cover `HORZ` and `VERT` too, since `FLOOR` prunes
  all three: no other partition when `NONE <= min(LB_split, LB_horz, LB_vert)` (`<=`, since
  `NONE` wins ties). Distortion has no lower bound above 0 on an untried block, so each bound is
  a rate only: the partition symbol plus, per sub-block, the least rate of its first symbols.
  With the CDFs frozen, the least rate of a symbol is a fraction of a bit, so each bound is a
  few bits and fires only when `NONE` costs a few bits in all, distortion included: near-exact
  content, which the settled-skip exit of 4.6 mostly ends already. `BREAKOUT_MBPP` (0.064 bit
  per luma sample) is no reason by itself: it ends the search below about 262 bits at 64x64
  but 65.5 at 32x32 and 16.4 at 16x16, and only on the gated search (`Default` and `Quick`
  inside the frame, colour images), not at `Fast`, at frame edges or on `Mono`.
- A cost budget passed into the quarters. The `SPLIT` limit of 1.5 times `NONE` feeds
  `rect_gate`, so a lower limit changes which rectangles are tried.
- A split estimate from pre-pass SATD. The pre-pass has one vector per superblock, so the four
  quarters' SATDs add up to the block's, and SATD does not see the transform size, which is
  what the split buys on noise.
- An extrapolated early stop of the `SPLIT` trial after its first quarters. It acts only
  between its cut and the existing cut at 1.5 times `NONE`, and detail in the first quarters in
  raster order wrongly cuts a split that would win.
- A lower `RECT_MARGIN`. It is shared with key frames and stills, whose bytes would move.
- A depth bound per 64x64 and 32x32 square from a SAD pass before the search. Measured with
  `DebugHooks::part_counts` and `part_ns` (enc-bench input `ptime`, docs/benchmarks.md): at
  `Default` only 9.3% of the 64x64 and 11.7% of the 32x32 squares of the bench clip end
  unsplit (28.3% and 32.5% at `Fast`), so even an exact bound gains at most about 1.1 to 1.18
  times at `Default`. HORZ and VERT at 16x16, tried on about every 16x16, take 37% of the
  search time instead.
- A cache of the integer SAD on `LAST_FRAME`: the integer search on `LAST_FRAME` is 4.2% of
  the search time at `Default`, that on the other references 12.7%.
Deleted with `SPLIT`:
- `Prune::SPLIT` and `split_spread`, with their docs.
- `partition::even_error`.
- The spec field and its parse.
- The `SPLIT` parts of `prune_spec_parses` and `video_prune_gated_rules`.
- The examples `2-0-8`, `27,26,...` and "2 split" in ci.yml, enc-bench.yml, `bench.sh`,
  `encbench.rs`, docs/benchmarks.md and docs/parity.md.
- In the ablation summary of `bench.sh`: the rule names become `"intra - - chroma reuse
  floor"` with the loop to `i <= 6`; a `scalar:` prefix is stripped before the mask is read
  (`"scalar:57" + 0` is 0 in awk, which would print "none") and the row says scalar MC and
  SATD; the header's rule list and its `default` text ("rules 25") follow `Prune::DEFAULT` in
  the PR that sets it.
Bits 2 and 4 are free and `prune_spec` refuses both, so an old spec such as `27-8-2` gives
`None`, not a new meaning. The 5b record above stays as it is.
Switches: `DebugHooks::prune` as in step 5b. The spec is `<rules>-<intra_margin>-<split_floor>`,
and a spec prefixed `scalar:` also sets `DebugHooks::scalar_inter`. `Prune::DEFAULT` becomes
rules 57 (`INTRA`, `CHROMA`, `REUSE`, `FLOOR`) with the tuned `split_floor` if `FLOOR` passes.
Otherwise it stays 25 and `FLOOR` is deleted as `KEEP` was (bit refused, numbers kept here).
Only one split prune exists at any time.
Conditions of the review, all required: those of step 5b, applied to `FLOOR`:
- Gated: the quality job at both bit depths and on both halves within 1.0 of step 5 (8 bit min
  76.77, p1 78.18; 10 bit min 79.48, p1 80.32).
- Tuned on the even half only.
- A per-rule ablation in one `encbench` process on the reference CPUs.
- This entry.
Parts 3 and 4 are exact: the equal output above replaces the quality run.
Tuning: one ci.yml dispatch with `video_half` `even` and `video_prune`
`0,32-8-4,32-8-8,32-8-12,32-8-16,32-8-24`. The bound kept is the most pruning one that, at 8
and 10 bit, keeps within 0.5 of variant `0` the minimum and the 1st percentile of every motion
set of the summary (`pan`, `zoom`, `noise`, `cut`, `slide`), not only the half's, and keeps the
half's bytes within +1% of `0`'s. Then one dispatch with `video_half` empty and `video_prune`
`0,25,32-8-F,57-8-F` checks the conditions on each half and on all clips, and also that every
motion set's minimum and 1st percentile are within 1.0 of `0`'s and each half's bytes within
+1%, at 8 and 10 bit. The PR gives the per-set table of both runs. Ablation: an enc-bench.yml
dispatch with `speeds` `video` and `masks`
`57,56,49,41,25,0` (all on, then `INTRA`, `CHROMA`, `REUSE` and `FLOOR` each off, then all off),
with `scalar:57` added once part 3 lands. `FLOOR` is dropped if its own bench cell gains under
3%.
Order of PRs, each mergeable alone:
1. Part 2 (`FLOOR`, `SPLIT` deleted). It needs no profile and has the largest expected gain.
2. Part 1, together with `video_same_bytes_every_cpu`, the Dockerfile tier lines and the hash
   print of `encbench`. No output changes, so it may be open beside the first.
3. Parts 3 and 4, after the second PR's profiles. A profile below the 15% bar leaves part 4
   alone, and the profile numbers go here.
Expected gain (inference, no profile yet). `FLOOR` gained nothing on the bench (as built,
below), so the gain of 5c rests on parts 1, 3 and 4:
- `simd::mc`: by reading, about 21 to 26 luma-sized predictions per block per level, at 100
  to 200 scalar instructions per sample. That puts motion compensation at 25 to 50% of an inter
  frame. With about 10 times on interior blocks, the inter frame loses 20 to 45%.
- NEON SATD: arm64 only. By reading, SATD costs a tenth of the scalar MC, so it is worth a few
  per cent, and more once MC is SIMD.
- Together, in minutes per minute (after `simd::mc` the inter frame keeps 0.55 to 0.80 of its
  time on x86_64, and 0.52 to 0.78 on arm64 with NEON SATD; key frames as measured in 5b):

  | Cell | Expected | Target |
  |---|---|---|
  | x86_64, 1 thread | 95 to 137 | 60: 1.91 s per inter frame |
  | arm64, 1 thread | 130 to 193 | 60 |
  | arm64, 4 threads | 48 to 71 | 20: 0.62 s per inter frame |
  | x86_64, 4 threads | 46 to 66 | 20 |

  The x86_64 4-thread row is not measured on the reference CPU: 5b has no cell there (the
  4-thread job of run 49703728849 ran on an EPYC 9V45), so it scales the 1-thread row by step
  5's 4-to-1-thread ratio on the reference CPU (163.57 / 341.56).
- So neither 60 at 1 thread nor 20 at 4 threads is expected from 5c on either architecture:
  60 on x86_64 needs the inter frame at 1.91 s, a third of the 5.66 s of 5b, and `simd::mc`
  is read to leave 0.55 of it at best. The most pruning 5b variant, which failed quality,
  measured 21.55 at 4 threads on arm64. The serial pre-pass, the row imbalance of the tiles
  and the 3.5 s key frame are outside this step.
- As planned, what passes is merged and step 6 follows, with no step 5d. The gap is reported in
  6.2 and goes to the tuning of step 11 with the profile's list.
Files: `src/enc/{api,partition,tile,motion}.rs`, `src/intrabc.rs`, `src/simd/mod.rs`,
`src/simd/mc/{mod,avx2,neon}.rs` (new), `src/simd/satd/{mod,neon}.rs`, `src/fuzzing.rs`,
`examples/encbench.rs`, `tests/encode.rs`, `tests/fuzz/fuzz_targets/simd_mc.rs`,
`tests/fuzz/Cargo.toml`, `tests/parity/{bench,profile}.sh`, `.github/ci/Dockerfile`,
`.github/workflows/{ci,enc-bench}.yml` (input examples only), `.github/workflows/profile.yml`
(input `arch`), `docs/{benchmarks,parity,fuzzing,safety}.md`.
Tests:
- `FLOOR` changes the units on at least one content at its most pruning bound and round trips
  on the six moving contents (`video_prune_gated_rules`).
- `video_prune_exact_rules` and `video_prune_off_at_slow` are unchanged.
- `prune_spec_parses`: its accepted bounded case becomes `32-4-<b>` (was `2-4-48`); it refuses
  2, 4, `2-4-48`, an unknown prefix and the overflow `32-4-65536` (was `2-4-65536`, which bit 2
  now refuses before the bound is read); `32` leaves the refused list, since `FLOOR` is in
  `Prune::ALL`; `scalar:57` parses.
- `simd::mc::check` and the NEON SATD against the oracle.
- `video_same_bytes_every_cpu` on every tier.
- The still and key-frame hashes are unchanged.
Must pass:
- `enc-oracle`.
- The quality gate on both halves with `FLOOR` at its bound, with the per-set and bytes
  conditions of the tuning paragraph.
- The ablation table and the bench cells at 1 and 4 threads in the PRs, the reference CPU
  marked.
- "Speed rule for decoder changes" for `predict_translation` (part 3): counts and times.
- `video_same_bytes_every_cpu` and the bench hash equal across tiers (parts 3 and 4).
As built (part 2), where it differs from the above or adds to it:
- `FLOOR` was built as planned, tuned and measured, then dropped under the 3% rule (below), so
  the first PR deletes `SPLIT` (the list under "Deleted with `SPLIT`") and adds no split prune.
  `Prune` is `{ rules, intra_margin }` with `INTRA` 1, `CHROMA` 8 and `REUSE` 16; `Prune::ALL`
  is 25, the rules of `Prune::DEFAULT`, which is unchanged. A spec is `default`, `<rules>` or
  `<rules>-<intra_margin>`; `prune_spec` refuses bits 2, 4 and 32 and any spec of three fields
  (`57-8-8`, `27-8-2`). `prune_spec_parses` accepts `1-4`; `video_prune_gated_rules` checks that
  `INTRA` alone at `intra_margin` 0 round trips on the six moving contents. The standard list
  of masks is `25,24,17,9,0` (all on, each rule off in turn, all off); `bench.sh` names the
  rules `"intra - - chroma reuse"` with the loop to `i <= 5`. The `scalar:` prefix comes with
  part 3, as `scalar:25`.
- Tuning (even clips, ci.yml run 49729931216): `split_floor` 8 was the largest bound with every
  motion set within 0.5 of variant `0` (worst: the 10-bit zoom minimum, 79.59 against 80.06)
  and the bytes within +1% (8 bit -0.03%, 10 bit +0.19%). 12 failed: the 8-bit cut minimum
  77.84 against 79.03, and the 10-bit bytes +2.34%.
- Held-out check (ci.yml run 49736477631, all clips, specs `0,25,32-8-8,57-8-8`): every half
  and every motion set within 0.5 of `0`. `FLOOR` did not change the noise clips (8 bit,
  minimum / 1st percentile: `0` and `32-8-8` 77.95 / 78.04, `25` and `57-8-8` 77.86 / 78.04).
- Ablation (enc-bench.yml run 49736481434, one process per job, the 1080p 10-bit clip), seconds
  per inter frame / minutes per minute, on the reference CPUs (Xeon 6975P-C, Neoverse-N2):

  | Variant | x86_64, 1 thread | arm64, 1 thread | arm64, 4 threads |
  |---|---|---|---|
  | `57-8-8` (all on) | 5.658 / 170.53 | 8.130 / 244.83 | 3.002 / 90.31 |
  | `56-8-8` (`INTRA` off) | 9.718 / 290.31 | 13.483 / 402.72 | 4.471 / 133.66 |
  | `49-8-8` (`CHROMA` off) | 5.706 / 171.97 | 8.180 / 246.31 | 3.047 / 91.65 |
  | `41-8-8` (`REUSE` off) | 5.851 / 176.24 | 8.395 / 252.64 | 3.077 / 92.54 |
  | `25` (`FLOOR` off) | 5.658 / 170.52 | 8.129 / 244.80 | 3.001 / 90.30 |
  | `0` (all off) | 11.540 / 344.05 | 15.739 / 469.28 | 5.141 / 153.43 |

  The x86_64 4-thread job ran on an AMD EPYC 9V45, not a reference CPU: `57-8-8` 73.97, `25`
  73.69 and `0` 128.22 minutes per minute.
- `FLOOR` dropped: `57-8-8` and `25` give the same bytes (9377679) and the same time in every
  cell, so `FLOOR` has no effect on the bench clip and its cell gains 0%, under the 3% of the
  drop rule. It is deleted as `KEEP` was: bit 32 is refused and the numbers stay here. The gain
  of 5c now rests on parts 1, 3 and 4 (the profile and exact SIMD).
- `CHROMA` now gains little: `49-8-8` against `57-8-8` is +0.6% to +1.5% per inter frame
  (+0.8% on x86_64 and +0.6% on arm64 at 1 thread, +1.5% at 4), where 5b measured -11.5% to
  -14.2% for `CHROMA` alone against no rule (enc-bench.yml run 49684853409); with `INTRA` on,
  little of the chroma search it skips is left. Recorded only: `CHROMA` is RD-safe (the output
  does not change) and stays on. `INTRA` gains 72%, 66% and 49% in the same cells, `REUSE`
  3.4%, 3.3% and 2.5%.
As built (part 1), where it differs from the above or adds to it (the numbers go in the PR):
- The profile codes the clip with `encbench video <clip> 1 default`: one encode at
  `Prune::DEFAULT`, since the plain `video` mode encodes the clip a second time at one tile.
  The photograph is in the image (`profile.sh video-prep`); `run` builds the clip.
- `perf report --sort srcfile` gives base names only (`mod.rs`, `avx2.rs`), so the groups
  (`video.groups.txt`) sum `--sort srcfile,sym --full-source-path`. A sample counts by its
  source file when that is the crate's own, else (a library helper such as `uint_macros.rs`
  inlined into the crate, glibc) by the module of the function it landed in. The forward
  transform is `src/enc/fdct.rs` and the quantizer `src/enc/quantize.rs`.
- The intra search inlines into `code_block` (`search_luma` does; `code_intra`, with two call
  sites, may not), so the frame-pointer record cannot tell it from the inter search. Its line
  (`video.intra.txt`) comes from the DWARF record (the first 300 s), whose inlined frames name
  it: the samples with `code_intra`, `search_luma`, `search_tx` or `search_chroma` in the
  stack, over the samples from the first one in `search_inter` or `prepass` (the first inter
  frame) on. The line includes what the intra search calls and overlaps the groups. It is a
  lower bound: a stack the 16 KB unwind cuts off below `code_block` cannot show the intra
  search, so the line also counts the inter-frame samples with no `code_block`.
- `profile.yml` also gets its own concurrency group per arch. Only x86_64 exports cache
  layers (the Actions cache is full); both read the layers `bench.yml` exports for the arch.
- `video_same_bytes_every_cpu` codes `frac` plus noise new in each frame (`hash % 16`) at
  `Prune::OFF`, K and 5 P, and hashes the concatenated units. The video tests run at
  `AV1_SIMD=scalar` and `avx2` (x86_64) and `scalar` (arm64) with
  `--features fuzzing,unstable-video`.
- `encbench video` prints the hash as the last field of its `video` and `variant` lines, and
  `bench.sh` adds a "stream hash" column to both tables.
- Measured (profile.yml runs 49753854023, x86_64 Xeon 6975P-C, and 49753859284, arm64
  Neoverse-V3, not the reference N2; both at the best tier, 1 thread, the default rules), self
  time by group, x86_64 / arm64: motion compensation (`src/mc.rs`) 41.1% / 38.7%, SAD 7.8% /
  6.5%, SATD 6.2% / 11.2%, forward transform 3.1% / 8.4%, quantizer 1.7% / 1.3%, the rest
  39.7% / 33.5%. The intra search in inter frames: at least 10.9% / 14.9%. The motion
  compensation is the symbol `mc::block_inter_prediction::<false>` (44.0% / 39.5% self, with
  the inlined `predict::round2`, which the `src/mc.rs` group counts in "the rest"); `ENC` is
  not used inside it, so both instances compile to the same code and perf shows one symbol,
  though the encoder calls `<true>`. Most of it (20.2 of 25.5 points in the x86_64 caller
  report) is called from the sub-pixel search of `motion::search_block`. Next in self time:
  `coefw::coeff_cost` 7.7% / 4.8%, `TileEncoder::code_residual` 4.0% / 5.8%, and on arm64 the
  scalar `rdo::hadamard::<8>` 6.7% and `fdct::fwd_1d` 5.9%.
- So part 3 (SIMD motion compensation) goes ahead: 41% is far above the 15% bar. Part 4 is the
  NEON SATD; the forward transform (8.4%) ranks below SATD (11.2%) on arm64, so NEON `ftx` does
  not join it. Exact SIMD alone is not expected to reach 60 and 20: with the motion
  compensation (44%, the symbol's share) 4 to 6 times faster (inference), x86_64 at 1 thread
  goes from 170 to about 108 to 114 minutes per minute. Most of the gap is in the algorithm:
  the sub-pixel search alone is about 35% of the time.
- Options for that gap, not started (review decides after 5c merges, with part 3's numbers):
  (A, exact) half-sample planes made once per reference frame (the horizontal, vertical and
  diagonal half phases), so the 8 half-sample neighbours read a plane instead of filtering;
  about 12 MB per reference at 1080p 10-bit, charged to `Limits`, and exact only with the
  block prediction's 2-D rounding and edge clamp, shown by the tier-equality test with blocks
  at the frame edges. (B, gated) the 16 neighbours scored with a bilinear prediction, the
  exact 8-tap only for the winner against the current best, measured like any gated rule.
As built (part 3), where it differs from the above or adds to it (the numbers go in the PR):
- `simd::mc::prep` (`src/simd/mc/{mod,avx2,neon}.rs`) takes the arguments of
  `mc::block_inter_prediction` plus the tier and replaces `block_inter_prediction::<true>` in
  the encoder's two callers: `motion::pred_satd` (the sub-pixel search) and
  `intrabc::predict_translation::<true>` (the trials' predictions,
  `TileEncoder::predict_inter_block`). What a kernel does not take goes to
  `block_inter_prediction::<true>`, the oracle, and so does the scalar tier.
- A kernel takes steps of 1024, `InterRound0` 3, `InterRound1` at most 11 (the single and the
  compound rounding), widths 4 and 8 to 64 by 8, heights 4 to 64, and an 8-tap window inside
  the plane. The 2x2 chroma parts go to the oracle (sides 4 to 64, as planned). The dispatch
  also asks for every read inside the slice (a 4-wide block is filtered as 8 wide, so its rows
  read 15 samples) and for the `pred` and `tmp` lengths the oracle needs, since the oracle
  writes nothing when they are short. Whole-sample and 1-D vectors have no path of their own:
  phase 0 is the row `[ 0, 0, 0, 128, 0, 0, 0, 0 ]`, filtered like any other.
- The 16-bit bound is taken from the sharp filter (184, phase 8; negative taps 56), not the
  regular one, so every filter is exact at 10 bit: the horizontal `Round2( , 3 )` is within
  `[ -7161, 23529 ]`. The vertical pass keeps the last 8 intermediate rows in registers, so the
  kernels use no scratch. AVX2 multiplies tap pairs with `vpmaddwd` (8 columns per strip, the
  AVX-512 tier runs it too); NEON multiplies one tap at a time with `vmlal_n_s16` and rounds
  with `vrshr` / `vrshl`. Bounds and checks: docs/safety.md, family `mc`.
- The tier is the new `TileEncoder::simd`: `simd::best()`, or the scalar tier in an inter frame
  with `DebugHooks::scalar_inter`. It goes to `Search::simd`, `resid_satd` and the sixth
  argument of `predict_translation`, so MC and SATD switch together; key frames keep
  `simd::best()`.
- The decoder: `src/mc.rs` is unchanged. `predict_translation` is `if ENC { simd::mc::prep }
  else { block_inter_prediction::<false> }` with a constant `ENC`, so the decoder's instance
  keeps only its own call; its one call (`intrabc.rs:487`) passes `Simd::scalar()`, which that
  instance does not read. The count A/B and the times of the speed rule are in the PR.
- `prune_spec` returns the hooks (`Option<DebugHooks<'static>>`: `prune` and `scalar_inter`)
  instead of `Option<Option<Prune>>`, so `scalar:25` parses; `encbench` and `encq` take them as
  they are. `bench.sh` strips `scalar:` before it reads the mask and adds "scalar MC and SATD"
  to the row's rules. The standard masks gain `scalar:25` (the example of `enc-bench.yml`).
- `profile.sh` counts `src/simd/mc` in the motion compensation group.
- Tests (`src/simd/mc/mod.rs`): every side pair of 2 to 64 at every phase pair, 8 and 10 bit,
  the filter pair going round all 16 along the phases; every filter pair at every phase pair on
  4x4, 8x8, 16x4 and 4x32 with both roundings; 13 positions each way at, across and past every
  edge of the plane; 3000 random blocks; and which blocks a kernel takes. A third of the planes
  hold only 0 and the largest sample. The fuzz target `simd_mc` (`av1::fuzzing::mc`) runs the
  random block. `prune_spec_parses` accepts `scalar:25` and `scalar:default` and refuses
  `scalar:`, `scalar:2`, `scalar25` and `Scalar:1`.

As built (part 4), where it differs from the above or adds to it (the numbers go in the PR):
- `src/simd/satd/neon.rs` mirrors the AVX2 kernel in 8 `i16` lanes: one 8x8 tile at a time (a
  row per register) or two 4x4 tiles (one per 64-bit half), the columns as butterflies, a
  transpose by `trn1`/`trn2` on 16-, 32- and 64-bit lanes, the rows, and the last stage as
  `2 * max( |a|, |b| )`. The dispatch takes it under the AVX2 conditions (`bd <= 10`, sides at
  most 64 and multiples of the tile, the slice long enough); anything else runs the oracle.
  `chunk` and `tile_at` moved from `avx2.rs` to `mod.rs`, shared by both kernels.
- The 16-bit range argument holds on NEON unchanged, since it bounds values, not
  instructions: `|r| <= 1023` at 8 and 10 bit, so `vmovn_s32` (a truncating narrow, where
  AVX2 saturates) keeps every residual; 3 column stages and 2 row stages give at most
  `1023 * 32 = 32736` (a 4x4 tile `1023 * 16`), below `2^15`, and no lane reaches `-32768`, so
  `vabsq_s16` and `vmaxq_s16` are exact; `vpadalq_s16` widens the pair sums into `i32`, at most
  `64 * 64 / 2 * 32736 < 2^27` per block, so `vaddvq_s32` does not wrap.
- `rdo::hadamard::<8>` has one caller, `rdo::satd_tiles`, reached only through `rdo::satd`,
  which only `simd::satd::satd` calls in the encoder (`motion::pred_satd`,
  `TileEncoder::resid_satd`). It showed in the arm64 profile because that dispatch had no NEON
  tier; with it, every NEON block of the profile's sizes runs the kernel, and no call needs
  rerouting.
- Tests: none added. The `satd` tests already compare every tier of `simd::available()` with
  `rdo::satd`, so on arm64 they now cover NEON: `every_size_and_depth` (every pair of the sides
  4, 8, 16, 32 and 64, bit depth 8, 10 and 12, residuals small, uniform, the extremes
  `±( 2^bd - 1 )`, their checkerboard and a Walsh pattern of them; other multiples of the tile,
  such as 4x12 or 24x8, are not tested on a SIMD tier), `random_blocks_match_scalar`,
  `flat_extremes`
  (the 6th stage's largest value, 65472) and `odd_shapes_take_the_oracle`. The fuzz target
  `simd_satd` runs the same check on the arm64 fuzz job.

**Step 6. Four references.**
Scope: the slot plan of 4.1 (LAST, LAST2, LAST3, GOLDEN, golden every 16 frames into slots 3 to
7), search over the four, pre-pass seeds scaled by order hint distance.
Files: `src/enc/{video,inter,motion}.rs`, `examples/encx.rs`, `tests/encode.rs`.
Tests: a stream whose content returns every 16 frames picks GOLDEN; refresh flags and
`ref_frame_idx` follow 4.1 for 40 frames after a key frame; the ledger peak stays at 4 frames.
Must pass: `enc-oracle` (streams of 40 frames added, so that the golden refresh and the slot
ring wrap); quality gate; bytes against step 5 in the PR.
Search cost: with four references every inter block runs the integer and sub-pixel search once
per reference, so the sub-pixel share of step 5c's profile (about 35%, all against LAST)
grows about four times. Two items come with this step:
- A count of sub-pixel searches per reference: `DebugHooks::subpel_counts`, four counters
  (LAST, LAST2, LAST3, GOLDEN) that the search adds to; `encbench video` prints them per spec.
  The counters do not change the bytes.
- The rule `REFS` (64, gated): the sub-pixel search runs only for the references whose best
  integer cost (SAD plus MV rate) is at most the best reference's times `1 + ref_margin / 16`;
  the others keep their integer vector for `NEWMV` and are still ranked by the mode decision.
  `ref_margin` is a new field of `Prune`, and `prune_spec` takes `<rules>-<intra_margin>-
  <ref_margin>`. As with the rules of step 5b, it is on by default only if it passes the gate
  of step 5c: the margin is tuned on the clips of even index, each motion set (pan, zoom,
  noise, cut, slide) within 0.5 of `REFS` off at the minimum and the 1st percentile, then
  checked once on the clips of odd index within 1.0, bytes within +1%. The PR shows the
  ablation (`REFS` on and off, and the counts) on the reference CPUs.
The half-sample planes per reference (option A of step 5c) are not built: at 3840x2160
they cost about 50 MB per reference (about 200 MB at four), for about 1.1 times. They stay a
recorded option.

As built (step 6), where it differs from the above or adds to it (the numbers go in the PR):
- `REFS` and `ref_margin` were removed in step 6b, whose `NEWREFS` bounds the sub-pixel search
  too; `video_refs_rule` became `video_newrefs_rule`. The items below record step 6 as built.
- The slot plan of 4.1 was in place before this step (`slot_plan`, `GOLDEN_INTERVAL`
  16, `HELD_FRAMES` 4); this step adds its tests and the search over the four references.
- `inter::distinct_refs`: of LAST, LAST2, LAST3 and GOLDEN, a reference whose slot holds the
  same frame (`Arc::ptr_eq`) as an earlier one is left out, so frame 1 after a key frame
  searches LAST only and codes the bytes of step 5; frame 2 searches LAST and LAST2, frame 3
  LAST, LAST2 and LAST3, and all four are distinct from frame 4 on. Later frames change bytes.
- The candidates are grouped per reference in the order LAST, LAST2, LAST3, GOLDEN, each group
  `GLOBALMV`, `NEARESTMV`, `NEARMV` per `RefMvIdx`, then `NEWMV` at its cheapest `RefMvIdx`
  (`MAX_CANDS` = 24), so ties go to LAST and to the earlier mode. Each reference has its own
  `find_mv_stack`. Trials are shared by candidates with the same reference and vector. The
  reference bits use the writer of step 3 (`read_single_ref( )` with the decoder's contexts).
- `motion::search_block` is split into `search_int` (seeds, window, diamond; returns the vector
  and its integer cost, SAD plus MV rate) and `search_sub` (half and quarter sample; says
  whether it ran). `inter::new_vectors` runs the integer search of every reference first, then
  the sub-pixel search per reference, so `REFS` can compare the integer costs. The test is
  exact: `16 * c <= (16 + ref_margin) * best` in `u128`.
- The pre-pass seed is the pre-pass vector (against LAST) times the reference's order hint
  distance over LAST's (`get_relative_dist`), truncated toward zero; none when LAST's distance
  is not positive.
- `DebugHooks::subpel_counts` counts a sub-pixel search when it ran (not in integer mode, not
  for a reference `REFS` skipped), with `Relaxed` adds; the bytes do not depend on it.
- `Prune::DEFAULT` keeps rules 25 (`REFS` off) with `ref_margin` 8; `Prune::ALL` is 89.
  `prune_spec` reads `<rules>-<intra_margin>-<ref_margin>` and refuses a fourth field.
- `REUSE` keeps one prediction slot per candidate, so its scratch grows from 6 to 24 slots of
  3 planes of 64x64 `u16` (about 590 KB per tile, charged to the ledger).
- Tests: `slot_plan_40_frames` (refresh flags and the order hints `ref_frame_idx` names, as the
  decoder parses each header, for 40 inter frames; slots with one frame share one `Arc`; 3 or 4
  distinct frames held) and `returning_content_picks_golden` (more than half of the 4x4 units
  of frames 16 and 32 coded from GOLDEN) in `src/enc/video.rs`; `ledger_peak` unchanged (4
  frames); `search_sub_says_when_it_ran` in `src/enc/motion.rs`; in `tests/encode.rs`
  `video_golden_40_frames` (40 frames round trip at 8 and 10 bit, the returning frames below a
  quarter of the key frame), `video_refs_rule` (the counts per reference over 2, 3 and 8
  frames; `REFS` at `ref_margin` 65535 gives the bytes and counts of `REFS` off, at 0 fewer
  searches), `video_prune_gated_rules` over `INTRA` and `REFS`, and the new spec forms in
  `prune_spec_parses`. `video_same_bytes_every_cpu` pins new hashes from the first CI run.
- `encx` writes 3 streams of 40 frames (docs/parity.md), so `MIN_V` is 62.
- `encbench video` with prune specs appends the four counts to each `variant` line, and the
  ablation table of `bench.sh` has a column for them and names rule 64 `refs`.

**Step T. Threading.**
Scope: the 4-thread target of 6.2 from the threads of a frame (section 4.9); frames stay in
order. Two parts, each its own PR:
- T1, exact (the same stream at every thread count, SIMD tier and CPU, and the same as before):
  pass 2 by tile on tile states (`new_tile`, `merge_tile`), the tile data in tile order; the
  filter search (deblock trials, CDEF candidates) and the final loop filter and CDEF in the
  decoder's split (vertical edges and CDEF in row bands of 16 MI rows, horizontal edges in
  column strips); one team of threads per frame for all stages; `Limits::max_threads` exact
  (1 runs inline, no spawn), the cancel flag as before. The ledger charges what it did, plus
  the copy each running filter item takes of its band (16 MI rows of a plane, or of each plane
  for CDEF; a column strip of the horizontal edges at more than one thread, one thread
  filtering the plane in place) and, with more than one tile, the mode info of a tile state
  per running tile in pass 2.
- T2, a balanced tile layout from the size only (for example 8 tile rows at 1080p instead of
  1x4, whose rows split 5/5/5/2 superblock rows). Gate: the even/odd clip check of step 5c and
  bytes within +0.5% of T1. The PR reports the superblocks per tile (the makespan of the
  largest) and the 4-thread speed-up.

Option not taken (recorded): a wavefront over superblock rows, each row starting from the CDFs
of the row above at a fixed position (as WPP does). It cannot give the same bytes: the CDFs
adapt per symbol in the in-order write, and every superblock's decisions read them
(`rd.tab.build` and `MvCost::new` per superblock, and RDOQ in the write pass). With a
deterministic change of the bytes accepted, the minimum lag is 2 superblocks, and every row
needs its own CDF snapshot and scratch memory. Revisit only if T1 and T2 leave 4 threads far
from the target.

As built (T1):
- `parallel::with_team` runs every stage of a frame on one team: the threads are spawned once
  in a scope per frame and take the items of each stage (`Job` of `src/enc/api.rs`: a tile of
  pass 1, a tile of pass 2, or a filter item, `filters::Job`). A spawn per stage would cost
  tens of spawns per frame (every deblock trial is a stage); a team kept across `encode` calls
  would need threads that outlive the call. The items are an enum rather than a closure per
  stage, so no stage needs `unsafe` to lend its borrows to the threads (docs/safety.md). The
  team has `min(max_threads, max(tiles, row bands))` threads; with 1 every item runs on the
  caller's thread in order, and a failing stage returns the error of its lowest item.
- Shared state: the frame state in an `RwLock`; an item holds the read lock while it runs and
  takes the write lock only to copy its result in. The leading thread holds no lock while it
  runs a stage.
- Pass 2 of a tile starts from a new tile state with the frame's `cdef_idx` of the tile
  (`FrameState::cdef_idx_from`, read only at superblock origins) and is merged after it. It is
  exact because a tile reads only its own positions: a position not coded yet reads
  `IsInters` 0 on a new tile state as on the frame state after the fill of the serial pass,
  and the positions it does not write are those pass 1 did not write. A frame of one tile runs
  both passes on the frame state, as before.
- `src/enc/filters.rs` (`Filters`): each band or strip item copies its rows or columns
  (`Plane::copy_of`, charged), filters them with the decoder's `loop_filter_rows` and
  `cdef_rows`, and either writes its squared error to its own slot or copies the samples back.
  Vertical edges change only their own rows and horizontal edges only their own columns, and
  CDEF reads the deblocked frame, which no item writes, so the edges of the bands change no
  sample. The squared errors are `u64` sums of disjoint regions added in item order with
  saturating adds, so they equal the whole-frame sums. A chroma trial filters the vertical
  edges into a second plane set and the horizontal edges from it, as the decoder does.
- Tests: `search_bands_match_the_whole_frame` and `final_bands_match_the_whole_frame` in
  `src/enc/filters.rs` (every trial, the CDEF table and the final filters equal the
  whole-frame code at 1 to 4 threads, on 4:2:0 8-bit, 4:4:4 10-bit and monochrome);
  `tiles_pass2_same_bytes` in `tests/encode.rs` (2x2 tiles, the same bytes and reconstruction
  at 1 to 4 threads, pass 2 run at least once); `threads_same_bytes`,
  `video_threads_same_units` and the pinned hashes unchanged.
- No unsafe code.

As built (T2):
- `video_tile_layout(width, height)` (`src/enc/headers.rs`) for every frame of a video stream
  (`EncodeOptions::video`, so `VideoEncoder`) and for `choose_level` with `None`; still
  pictures keep `tile_layout`, so their bytes and layout pins do not change. Up to `TILE_SBS`
  (256) superblocks one tile; above, from `TileColsLog2 + TileRowsLog2` 2 (at least 4 tiles,
  the 4-thread target of 6.2) to 3, the first sum with a layout whose largest tile holds at most
  256 superblocks and whose last tile column and row are at least 8 samples (an Annex A check:
  2x2 at 65x8256 would end in a column of 1 sample); of those the smallest largest tile, then
  the fewest columns. When 8 tiles are not enough (4096x2176, for one), `tile_layout`: the
  smallest largest tile at any sum gives 64 tiles at 8192x4352 and 16384x2176 (16x4 of 136 and
  144), above MaxTiles x 120 at 300 frames per second (64 x 300 > 128 x 120), where
  `tile_layout` gives 46 and 48; past 8 tiles a thread takes several tiles, so the balance
  matters less.
- Uniform spacing only. The decoder reads explicit sizes (`uniform_tile_spacing_flag` 0), but
  at these sizes they give no smaller largest tile: any 4 tile rows of 17 superblock rows
  have one of 5, and 2x2 at 1080p is 15/15 by 9/8 either way. The writer is unchanged.
- Superblocks per tile, and the makespan of a pass in superblocks at 1/2/4/8 threads (items
  in tile order):

  | Size      | Before              | Makespan          | T2                   | Makespan          |
  |-----------|---------------------|-------------------|----------------------|-------------------|
  | 640x360   | 1x1 (60)            | 60/60/60/60       | 1x1 (60)             | 60/60/60/60       |
  | 1280x720  | 1x1 (240)           | 240/240/240/240   | 1x1 (240)            | 240/240/240/240   |
  | 1920x1080 | 1x4 (150 x3, 60)    | 510/300/150/150   | 2x2 (135 x2, 120 x2) | 510/255/135/135   |
  | 2560x1440 | 1x4 (240 x3, 200)   | 920/480/240/240   | 4x1 (230 x4)         | 920/460/230/230   |
  | 3840x2160 | 1x12 (180 x11, 60)  | 2040/1080/540/360 | 4x2 (255 x8)         | 2040/1020/510/255 |

  No largest-first item order: in each T2 layout the in-order counter reaches the bound. The
  4-thread speed-up bound of a pass goes from 3.40 to 3.78 at 1080p, 3.83 to 4.00 at 1440p
  and 3.78 to 4.00 at 4K.
- Frames of 257 to about 500 superblocks get 4 tiles where `tile_layout` gives 2 (1088x1024:
  1x4, not 1x2). No gated clip is that size.
- Gate: the quality clips are one tile under both rules, so their bytes equal T1's (even and
  odd). Bench clip (1920x1080 10-bit): 6,098,402 bytes against 6,154,554 (-0.91%; -0.20%
  against one tile, where 1x4 was +0.72%). Minutes per minute, 1 / 4 threads: Xeon 6975P-C
  300.61 / 126.22 (2.38x), T1 298.17 / 134.34 (2.22x); Neoverse-N2 372.22 / 102.54 (3.63x),
  T1 371.57 / 113.00 (3.29x).
- Tests: `tile_layout_rules` runs both rules over its size grid and pins the five sizes above
  and 4000x3000 (the `tile_layout` fallback); `level_for_rate_*` take the video layout
  (4096x769 is 4x1 there, so it has a level; its still layout, 1x4, ends in a row of 1 sample
  and has none; 65x8256 is 1x4 and has 6.0); `encoder_tile_starts` (`src/facts.rs`, a frame
  with `video`) checks the video layout; `video_tile_layout_wired` in `tests/encode.rs`
  (1088x1024: 1x4 with `video`, 1x2 without); the pinned hashes are unchanged.

**Step 6b. Candidate-level reference pruning.**
Added after step 6. The entries follow the order of work: step 6, step T (T1 merged before this
step), this step, then T2 of step T, then step 7. Reason (step 6 PR, the bench clip, 1920x1080
10-bit): four references made the encoder about 2.9 times slower than one. `REFS` halved the
sub-pixel searches but saved only about 10% of the time, so the cost is in the residual trials
of the candidates (`MAX_CANDS` grew from 6 to 24) and in the integer search, run four times.
Scope:
- The rule `NEWREFS` (128, gated). Per block the integer search runs for every distinct
  reference, as in step 6. The references are ranked by their best integer cost (SAD plus MV
  rate), ties to the earlier reference (LAST, LAST2, LAST3, GOLDEN), and only the first
  `new_refs` keep their `NEWMV` candidate and its sub-pixel search. `GLOBALMV`, `NEARESTMV`
  and `NEARMV` at each `RefMvIdx` stay for every reference. A reference that loses the ranking
  gets no sub-pixel search, no `NEWMV` candidate and so no trial of its searched vector.
- `new_refs` is a new field of `Prune`, in place of `ref_margin`. The rule passed its gate
  at `new_refs` 3, so `Prune::DEFAULT` is rules 153 (`INTRA`, `CHROMA`, `REUSE` and
  `NEWREFS`) with `intra_margin` 8 and `new_refs` 3, the spec `153-8-3`. `Prune::ALL` is 153.
  A spec is `default`, `<rules>`, `<rules>-<intra_margin>` or
  `<rules>-<intra_margin>-<new_refs>`; `prune_spec` takes `new_refs` 1 to 4 only. A spec of
  rules alone takes the bounds of `Prune::DEFAULT`; with bit 128 clear `new_refs` is not read,
  so `25` (and `25-8`) is still `NEWREFS` off.
- `REFS` is deleted: `NEWREFS` bounds the sub-pixel search too (at most `new_refs` per block),
  so a second rule on it is not needed. Bit 64 is free and `prune_spec` refuses it, as bits 2,
  4 and 32. `DebugHooks::subpel_counts` stays and now shows the effect of `NEWREFS`; the
  ablation table of `bench.sh` names rule 128 `newrefs`.
Gate, as for `REFS` in step 6: `new_refs` is tuned on the clips of even index, each motion
set (pan, zoom, noise, cut, slide) within 0.5 of `NEWREFS` off at the minimum and the 1st
percentile, then checked once on the clips of odd index within 1.0, bytes within +1%. From
this step on, the bytes of the video bench clip (6.2, 1920x1080 10-bit, the enc-bench
ablation) are part of the gate of every gated rule too: within +1% of the rule off. The
quality clips are 640x360 and 1280x720, and the default copy is 1080p, so a rule that passes
them can still cost more at 1080p (`new_refs` 2: +0.18% to +0.25% on the even clips, +2.60%
on the bench clip). The
PR shows the ablation (`NEWREFS` off and on at each value tried, with the counts) on the four
reference cells (the reference CPUs of 6.2 at 1 and 4 threads). The quality is also reported
against step 5c (main 903a071, one reference): a total drop past 1.0 at the minimum or the 1st
percentile is the trigger of the cumulative check (section 6.1).
Files: `src/enc/{api,inter}.rs`, `src/fuzzing.rs`, `examples/encbench.rs`,
`tests/parity/bench.sh`, `tests/encode.rs`, `docs/{benchmarks,parity}.md`.
Gate result (spec `153-8-3` against `25`, `NEWREFS` off): every motion set of the even clips
within 0.5 (the worst, 10-bit zoom, -0.28 at the minimum), the odd clips within 1.0 (the
worst, 8-bit zoom, -0.17 at the 1st percentile), bytes +0.06% to +0.14% on the quality clips
and +0.26% on the bench clip; time -7.6% to -8.1% on the four reference cells.
Tests:
- `prune_spec_parses`: accepts `128`, `1-4-1` and `153-8-4`; refuses 64, `89`, `89-8-24`,
  `1-4-48`, `153-8-0`, `153-8-5` and the overflow `128-8-65536`.
- `video_newrefs_rule` (was `video_refs_rule`), at a fixed partition so that every variant
  searches the same blocks: the counts of step 6 over 2 and 3 frames; over 8 frames, where
  frame `t` searches the first `min( t, 4 )` references, `NEWREFS` at `new_refs` `k` gives a
  total count equal to the counts of the first `k` references with the rule off (one search
  per block at 1), each stream round trips, and at 4 the units and counts are those of the
  rule off. At the partition search of `Default`, `new_refs` 4 gives the units of the rule off.
- `video_prune_gated_rules` over `INTRA` and `NEWREFS` (at `new_refs` 1).
- `video_prune_exact_rules` at `new_refs` 1, so that `CHROMA` and `REUSE` stay exact while
  `NEWREFS` drops `NEWMV` candidates.
Must pass: the gate above; `video_same_bytes_every_cpu` and every pinned hash unchanged; the
ablation table in the PR.
Exactness: with `NEWREFS` off, `new_vectors` takes `keep` = 4 and at most 3 references rank
before any reference, so every reference keeps its sub-pixel search and `NEWMV` in the order of
step 6, and the bytes do not change. With `new_refs` 4 or more the same holds with the rule on.

As built (6b), where it differs from the above or adds to it (the numbers go in the PR):
- `Prune::DEFAULT` is `153-8-3`, so the public encoder (`Default`, `Quick` and `Fast`; `Slow`
  takes no rule) and the video tests at the default hooks run `NEWREFS` at `new_refs` 3.
  `Prune::OFF` is rules 0 with the bounds of `Prune::DEFAULT`, which no rule reads.
- At `new_refs` 3 a block with at most 3 distinct references keeps every `NEWMV` (at most 2
  rank before any one), so frames 1 to 3 after a key frame (1 to 3 references, step 6) code
  the bytes of the rule off; from frame 4 (four references) on the bytes can change, also in a
  frame of three after a golden frame (GOLDEN is then LAST), whose references differ.
- No pinned hash changes: `same_bytes_every_cpu` codes still images (no inter frame) and
  `video_same_bytes_every_cpu` codes at `Prune::OFF`; the pins of `enc-quality.sh`
  (`VHASH8`, `VHASH10`) hash the source frames, not the stream.
- Tests: `prune_spec_parses` checks `153` and `153-8-3` against `Prune::DEFAULT` and `25`
  against rules 25 with the default bounds; `video_newrefs_rule` builds its rule off as
  `Prune::DEFAULT` without bit 128.

**Step 7. Average compound and skip mode.**
Scope: `reference_select` 1, `skip_mode_present` when allowed; compound candidates and skip mode
of 4.6 (blocks of at least 8x8); the compound reference and mode writers (`comp_mode_ctx`,
`comp_ref_type_ctx`, `uni_comp_ref_*`, `compound_mode_ctx`); `compound_idx` is not coded
(`enable_jnt_comp` 0) and `comp_group_idx` is 0 (no masked compound).
Files: `src/enc/{inter,video,headers,blocks}.rs`, `examples/encx.rs`, `tests/encode.rs`.
Tests: a cross-fade sequence chooses compound; skip mode blocks on static content.
Must pass: `enc-oracle` (compound and skip mode streams added); quality gate; the count A/B
(`mc::compound` and the compound contexts get encoder callers); bytes in the PR.

As built (step 7), where it differs from the above or adds to it (the numbers go in the PR):
- Headers: `reference_select` is 1 when the slot of LAST holds another frame than that of
  LAST2 or of GOLDEN, so the first frame after a key frame (every slot the key frame) keeps the
  bytes of step 6. `skip_mode_present` is 1 wherever it is coded; `skipModeAllowed` is now
  `header::skip_mode_frames`, which the parser and the encoder share. The header writer
  refuses `reference_select` in a key frame and `skip_mode_present` without `reference_select`
  and order hints, and the parsed header must give both flags back.
- Candidates (`search_inter`), after the single reference ones: for (LAST, LAST2) and (LAST,
  GOLDEN), where both are distinct references (GOLDEN is an alias of LAST3 in the third frame
  after a key frame and of LAST after a golden refresh), on the pair's own stack,
  `GLOBAL_GLOBALMV`, `NEAREST_NEARESTMV`, and `NEW_NEWMV` with the two `NEWMV` vectors at the
  `RefMvIdx` of least mode rate; then skip mode. `MAX_CANDS` is 34. Candidates with the same
  references and vectors share one trial (skip mode shares that of `NEAREST_NEARESTMV` on
  `SkipModeFrame`), with the residual only when a candidate other than skip mode needs it.
  Skip mode costs only `skip_mode` 1; every other candidate adds `skip_mode` 0 where the block
  codes it. A settled skip of `GLOBAL_GLOBALMV` or `NEAREST_NEARESTMV`, skip mode among them,
  ends the search as one of `GLOBALMV` or `NEARESTMV` does (`InterDec::ends_search`).
- The rule `COMPREFS` (256, gated; in `Prune::ALL`, 409, and in `Prune::DEFAULT`, `409-8-3`):
  a pair is tried only when both of its references rank among the first `new_refs` of the
  integer cost ranking of step 6b, which `new_vectors` now makes whether `NEWREFS` is on or
  not. A reference without an integer result ranks after every one with one. With `new_refs` 4
  every reference ranks in, so the rule at 4 gives the bytes of the rule off. Skip mode is not
  bounded.
- Writers: `write_inter_block_mode_info` codes `comp_mode` where the block reads it
  (`codes_comp_mode`), `comp_ref_type` `UNIDIR_COMP_REFERENCE` and the `uni_comp_ref` bits (or,
  since section 2.1's pair, `BIDIR_COMP_REFERENCE` and the `comp_ref` and `comp_bwdref` bits)
  and `compound_mode`, with the decoder's contexts and the compound stack; it refuses skip mode,
  a reversed or other pair and a compound block below 8x8. `code_inter` codes `skip_mode` and, for
  skip mode, nothing after it, once it has checked the decision against what the decoder
  infers. No `comp_group_idx` or `compound_idx` is coded (both sequence flags 0). `InterDec`
  now has two references, two vectors and `skip_mode`; pass 2 replays it from the records.
- Prediction: `predict_inter_block` predicts each reference of a compound block with the
  compound rounding into its own part of `inter_pred` (now `2 * PRED_LEN + INTERMEDIATE_LEN`),
  then `mc::compound::<true>` (generic over `ENC` as `put_pred` is) averages them. The
  partition `Snapshot` saves `SkipModes` too; `SB_SYMBOLS_INTER` is 70 symbols per block.
- `DebugHooks::cand_counts` counts the single reference, compound and skip mode candidates and
  the blocks searched; `encbench` prints them after the sub-pixel counts and the ablation table
  of `bench.sh` has them per block.
- The cross-fade test of the plan is a grain test (a still texture under new noise in each
  frame, where the average of two references halves the variance of a reference's noise): with
  forward references only, the average of two earlier frames of a fade is never nearer the
  current frame than the latest one.
- Tests: `inter_mode_info_round_trips_through_the_decoder` over every pair in either direction,
  compound mode and `RefMvIdx`, skip mode, compound and skip mode neighbours, a 4x8 block and
  the refusals; `compound_header_parses`; `grain_picks_compound` and `still_picks_skip_mode`
  (`src/enc/video.rs`); in `tests/encode.rs` `video_comprefs_rule` (the counts over K and 4 P
  at a fixed partition: `12 B` compound and `3 B` skip mode candidates for `B` blocks per
  frame), `video_compound_round_trip`, `prune_spec_parses` (409, 153, 256; refuses 512), and
  `COMPREFS` in `video_prune_gated_rules`; `video_newrefs_rule` takes `COMPREFS` off with
  `NEWREFS`, as both read `new_refs`.
- Pins: `video_same_bytes_every_cpu` codes at `Prune::OFF`, which now has compound and skip
  mode, so its `WANT` changes (the same on x86_64 and arm64). enc-oracle has 3 more
  streams (`grain_128x96_420_8b`, `grain_128x96_400_10b`, `still_128x96_420_10b`), `MIN_V` 65.

**Step 8. Rate cap.**
Scope: section 4.10 and the `RateCap` error variant (unconditional, with its class in
`src/error.rs` and the facts in `src/facts.rs`; the minor version bump of section 3).
Files: `src/enc/video.rs`, `src/error.rs`, `src/facts.rs`, `Cargo.toml`, `tests/encode.rs`.
Tests: an independent window checker in the test over the returned units; a noise stream at
quality 100 with a small cap lowers the quality or returns `RateCap`, and after `RateCap` the
next call codes as if the failed frame was never tried.
Must pass: `enc-oracle`; quality gate (no cap in it, so unchanged).

As built (step 8), where it differs from the above or adds to it:
- Window: the units whose `pts` `p` lie in `(pts - window, pts]`, this frame's included. The
  start is `pts.checked_sub(window)`; while `pts` is below `window` the window starts at 0. A
  unit counts with all of `Unit::obus`: the temporal delimiter, the sequence header of a key
  frame, the metadata and the frame, so the cap holds for what `encode` returns (an ISOBMFF
  sample, `Unit::sample`, is 2 bytes less). Sums saturate.
- Retry: the whole frame (`encode_frame_in`, the pre-pass included) is coded again at
  `quality` minus 15, then minus 30, each `saturating_sub`; a quality equal to the one before
  is not tried again (quality 10: 10 and 0; quality 0: once). Each attempt's frame state and
  ledger are dropped before the next, so the memory peak is that of one attempt. Key frames are
  capped too; the frame type, order hint and slot plan do not change between attempts.
- State: the cap ring `capped` of `(pts, bytes)`, reserved at `new` (`try_reserve_exact`) for
  `cap_entries` = `max_frames_per_second * ceil(window / timescale)` entries, the 16 bytes each
  that `stream_charge` books (unchanged from step 2). The frame rate check bounds the frames in
  any `timescale` ticks, so the ring never grows past it. It is pruned and pushed only on `Ok`,
  so `RateCap`, like every other error, leaves it as it was. Without a cap it has no capacity
  and is not touched, and the first attempt is the only one: the bytes of step 7, every pinned
  hash unchanged.
- `Error::RateCap`: class `rate_cap`, Display `rate cap exceeded`, unconditional. `class` and
  `Display` in `src/error.rs` are the only exhaustive matches on `Error` in the crate, tests,
  examples and fuzz targets. `src/facts.rs` has no list of error classes, so it does not
  change. Version 0.2.0 in `Cargo.toml` and in both lock files (CI builds with `--locked`).
- Tests: `rate_cap_leaves_no_trace` (`src/enc/video.rs`: a cap of the key frame's bytes over
  40 ticks refuses frame 1 with the state, the cap ring included, unchanged; frame 2, its
  window past the key frame, gives the unit of a stream that never tried frame 1);
  `video_rate_cap` (`tests/encode.rs`, the moving noise at quality 100, every capped stream
  checked by `check_cap`, which sums the returned units per window on its own and decodes
  them): a cap never reached gives the units of no cap; a cap 1 byte below the first two units
  within 2 ticks codes frame 1 at a higher `base_q_idx` or refuses it; a cap of the key frame's
  bytes refuses frame 1, codes frame 2, and every result after the refusal equals that of a
  stream without frame 1; `class_and_display` checks the new class.

**First ship point.** Steps 1 to 8. The rate cap is in it because the caller needs the cap for
level conformance before any copy is used. The API stays behind `unstable-video` until step 11,
but from here every stream passes the `enc-oracle` and quality gates and conforms to its level
(with `rate_cap` set to the level's bitrate), so a caller that builds with the feature may use
the streams. Steps 9 to 11 improve bytes and speed.
Reached at version 0.2.0 (step 8, 08137bb). Speed then, on the bench clip at `Default`: x86 4
threads 146 minutes per minute (Xeon 6975P-C) against the interim 20 of 6.2; x86 1 thread 346
against 60.

**Step 9. Inter transforms.**
Scope: `txfm_split` search to depth 2 for inter blocks; the other inter transform types of
`get_tx_set` with `is_inter`; forward flipADST 4..16 and identity 32 in `src/enc/fdct.rs` and
their SIMD tier in `simd::ftx` where it exists.
Files: `src/enc/{txfm,fdct,coefw}.rs`, `src/simd/ftx/*`, `tests/encode.rs`.
Tests: forward against inverse for each new type and size; the `simd::ftx` tiers equal to the
scalar one.
Must pass: `enc-oracle` (streams at every speed); quality gate; bytes and time in the PR.

Measured (step 9), the full search (option A: the depth and type search below, on at every
speed) at `Default`, ci.yml runs 49974205022 (default) and 49979344343 (sweep
`409@87..91`): matched bytes against step 8 neutral (every clip -0.14 to +0.20 on the
minimum); pan worse at every point (8-bit -0.03 to -0.19, 10-bit -0.16 to -0.21 on the
minimum), zoom -0.34 to +0.11, noise 8-bit -0.31 and -0.25 at the two lowest points; against
5c better on every set. Bench clip bytes +19% (4,037,091 to 4,807,777), time +9 to +12% (x86 1
thread 346.31 to 383.14, x86 4 threads 146.02 to 159.59, arm 1 thread 434.14 to 486.65, arm 4
threads 122.40 to 135.30; enc-bench 49974213532).
Decision: the search is on only at `Slow` (`txfm::searches_inter_tx`, the one place that says
which speeds search). `Default`, `Quick` and `Fast` keep depth 0 with `DCT_DCT` and give the
bytes of step 8; do not turn the search on at another speed without new evidence.
One measured variant, C1: the depth search with `DCT_DCT` only, at `Default`, for an inter block
whose largest transform has a side of 64, as a rule bit off by default (ci 50004512593, enc-bench
50004518933, rule off against on). It passed, negligible: every motion set's minimum and 1st
percentile unchanged at 8 and 10 bit (the even half's 1st percentile -0.11 at 10 bit, +0.02 at
8 bit), set bytes -0.36% to +0.33%, so at matched bytes no set loses more than about 0.01;
bench clip bytes -0.14% (4,037,091 to 4,031,577) for +0.1 to +0.4% time on the four reference
cells. The depth search seldom picks a split at `Default`, so the +19% of the full search did not
come from the 64-sided case. A rule that pays nothing is not kept: C1's code was not merged.

As built (step 9), where it differs from the above or adds to it (the numbers go in the PR):
- Forward kernels: identity 32 (`wrapping_mul( 4 )`, the transpose of the decoder's) in the
  scalar `fwd_1d` and as `vsll( v, 2 )` in the AVX2 and AVX-512 ones. FLIPADST is not a kernel:
  `simd::ftx::forward` mirrors the residual (rows for `flip_ud`, columns for `flip_lr`) into a
  256-entry buffer and runs the ADST of every tier on it, as the decoder's inverse mirrors its
  output. `fdct::plan` accepts every type of the inter sets and refuses a flipped type with a
  side above 16 (no set has one).
- Speeds: the search runs only at `Slow` (`txfm::searches_inter_tx`, see the decision above);
  at the other speeds `search_inter` never calls it and every bound below takes `txfm_split`
  0, so their streams are byte for byte those of step 8 (`video_same_bytes_every_cpu` keeps
  its hashes). The writer changes (`var_tx`, the per-node `txfm_split_ctx`, the
  `transform_tree( )` order, `TxTypes`) code depth 0 with `DCT_DCT` as before.
- Ranking is unchanged: every trial of `search_inter` codes the largest transform with
  `DCT_DCT`. Then one search per block (`txfm::search_inter_tx`) on the candidate whose residual
  costs least (the first of them), from its prediction, unless its residual cannot beat the
  least skip cost even with no error and no coefficient bits. The searched cost replaces that
  candidate's residual cost when lower. That bound takes the lesser of the root `txfm_split`
  rates 0 and 1, as the search may code 1 (the skip exit, `skip_settled`, does not run at
  `Slow`).
- Depth: one `txfm_split` depth for the whole block, 0 to 2 (`MAX_VARTX_DEPTH`), each a luma
  trial with `DCT_DCT`, with the intra search's early exit (`depth_stop`, shared) except at
  `Slow` (so unused while only `Slow` searches). A depth per node is allowed by the syntax but
  not searched. `TileEncoder::var_tx`
  writes `read_var_tx_size( )` for it: `InterTxSizes` over the block takes the leaf size first,
  which is what the decoder has stored wherever a later node's context reads, then each
  `txfm_split` with the decoder's per-node context (`txfm_split_ctx` now takes the node).
- Types at that depth: `txfm::search_type` per luma transform block over the inter set, `Slow`
  the whole set (16, 12 or `DCT_DCT` and `IDTX`), `Default` and `Quick` `DCT_DCT`, `ADST_DCT`,
  `DCT_ADST`, `ADST_ADST` (inter set 3: `DCT_DCT`, `IDTX`), `Fast` `DCT_DCT` (it still searches
  the depth). The lists for `Default`, `Quick` and `Fast` are not tuned and unused while only
  `Slow` searches.
- Coding order: the luma of an inter block goes in the order of `transform_tree( )`
  (`txfm::tree_order`), which differs from raster order at depth 2 of 64x64, 32x32, 32x16 and
  others; chroma keeps the raster loop. `TxTypes` is written by each luma transform block from
  what is coded (`DCT_DCT` for `all_zero`), so chroma reads the decoder's type
  (`compute_tx_type`): a 4:2:0 chroma 32x32 takes `IDTX` or `DCT_DCT`, a chroma 16x16 can take
  FLIPADST at `Slow`. `TxTypes` is not in the `Snapshot`: only the chroma of the block that just
  wrote its luma reads it.
- Decisions: `InterBest::tx` and, in the records, `BlockDec::tx_depth` and `tx_types` (unused
  for inter blocks until now), so `BlockDec` does not grow; `code_inter` takes them. The
  `inter_skip` streams code `DCT_TX` and keep their bytes. The `Quick` rule that reads the
  `PARTITION_NONE` block's `tx_depth` skips inter blocks, which keeps the partitions of `Quick`.
- Tests (video is 4:2:0 or monochrome: `VideoEncoder::new` refuses 4:4:4):
  `grain_uses_inter_transforms` (`src/enc/video.rs`, 4:2:0: at `Slow` split transforms and
  types other than `DCT_DCT` in frames 1 and 2, at `Default` none; each frame decoded back to
  its reconstruction), `frac_noise` at `Slow` in `video_moving_round_trip`,
  `tree_order_is_transform_trees`, every node of each depth in
  `txfm_split_ctx_is_the_decoders`, and the fdct tests over the inter sets (every intra set is
  a subset of the inter set of the same size).
- Proof in the `enc-oracle` streams: `DebugHooks::inter_tx_counts` counts the luma transform
  blocks of the coded non-skip inter blocks at depth 1, at depth 2, with a FLIPADST type and
  with `IDTX` at a side of 32. `examples/encx.rs` sums them over its `Slow` streams, prints
  them and exits with status 1 if any is 0; a stream for that (`dots_128x96_420_8b_slow`, flat
  32x32 tiles under sharp dots new in each frame) joins them, so `MIN_V` is 66. At `Default`
  the counts stay 0 (`counted` in `tests/encode.rs`).
- Pins: `video_same_bytes_every_cpu` (`Default`) and `same_bytes_every_cpu` (key frames) keep
  the hashes of step 8.

**Step 10. Measured tools.**
Scope, each a separate commit kept only if the quality job shows at least 1% fewer bytes at the
same mean score for at most 5% more encode time (the keep rule; amended for a tool whose time
cost is at most 1%: it is kept if the bytes at the same score go down over all clips at both bit
depths, the bench clip goes down by at least 1%, and no motion set is beyond the gates;
otherwise the rule above applies. A tool whose reconstruction is identical to the tool off
carries no quality risk, so its rule is bytes against time only: with at most 1% more time on
the reference cells it is kept if the bytes go down on every motion set and on the 1080p bench
clip; with 1% to 3% more time the bench clip must also fall by at least 1%; above 3% the result
is reported for a decision. A rule bit that fails is removed, not kept off): CDF inheritance
(`primary_ref_frame` 0, i.e.
LAST_FRAME; `disable_frame_end_update_cdf` 0 with the exit CDFs of the `context_update_tile_id`
tile saved as the decoder saves them; one frame CDF setup that the decoder's `init_frame_cdfs`
(`src/decoder.rs:103-118`) and the encoder (`src/enc/api.rs:519-520`) both call);
`use_ref_frame_mvs` with `motion_field_estimation` (`src/mfmv.rs:86`) and `motion_field_storage`
(`:46`) and the saved MV fields charged per distinct frame, in the next frame's preload;
switchable `EIGHTTAP`, `EIGHTTAP_SMOOTH`,
`EIGHTTAP_SHARP` tried at the final sub-pixel vector (`interp_filter_ctx`, `src/ctx.rs:1179`);
`allow_high_precision_mv` below a qindex.
Files: `src/enc/{video,headers,inter,motion,tile}.rs`; `src/decoder.rs` and `src/cdf.rs` for the
shared CDF setup and frame-end save.
Must pass: `enc-oracle` with streams for each tool kept; quality gate; the count A/B for each
kept tool that shares or calls decoder code (CDF setup, `motion_field_estimation`,
`interp_filter_ctx`); the numbers per tool in the PR.

(a) CDF inheritance, measured and not kept. Built as a bit (512):
every video frame coded `disable_frame_end_update_cdf` 0 and saved the exit CDFs of the context
tile as the decoder does; an inter frame coded `primary_ref_frame` 0 and loaded LAST's CDFs with
the decoder's `init_frame_cdfs`, and the RD decisions read those CDFs. At quality 85 on against
off (ci 50023540753): more bytes for more quality, all clips +4.19% bytes at 8 bit and +5.33% at
10 bit, the noise set +18.9% and +25.0%, slide and zoom -0.9%; bench clip +6.74% bytes
(4,037,091 to 4,309,148) for 2.7 to 5.7% less time. From a sweep (ci 50028730576, on at 82 to
84, off at 86 and 87; log-bytes interpolation per set), the bytes at the same mean score: all
clips +1.06% (8 bit) and +2.41% (10 bit); zoom -2.47% and -2.02%, slide -1.17% and -0.85%, pan
-0.33% and +0.24%, cut +0.44% and -0.05%, noise +0.53% and +2.23%. It fails the keep rule.
Reading (inference): the inherited CDFs make coefficients look cheap on fresh grain, so the RD
search codes more of the noise. A variant, a1, codes with the inherited CDFs but decides with
the CDFs of the bit-off path, so only the bytes can change (as built below). The decision path
of (a), where the encoder decides with the inherited CDFs, was removed: a rule bit that fails
is removed, not kept off.

(a1) CDF inheritance with the decisions on the default CDFs, as built. One measured bit,
`Prune::CDFS` = 512, in `Prune::ALL` and in `Prune::DEFAULT` (kept, see the decision below), so
the A/B was `video_prune` specs `2457` (off) and `2969` (on, the default now) and `enc-bench`
masks `2457,2969`. Off, every
stream keeps its bytes. On, `encode_frame_in` decides per video frame, from
`DebugHooks::prune` and not from the tile's resolved rules: the tool applies at every speed,
`Slow` included (where the other rules are off, so `2457` and `2969` differ by the tool alone);
an encode without `video` never uses it.
Every frame then codes `disable_frame_end_update_cdf` 0 (key frames too, so frame 1 starts
from the key frame's adapted CDFs) and an inter frame codes `primary_ref_frame` 0 where LAST's
slot saved CDFs. Shared with the decoder: `init_frame_cdfs` (now `pub(crate)`) sets up the
frame CDFs on both sides; `save_end_cdfs` (now `pub(crate)`, taking the exit CDFs as
`Option<&CdfContext>` instead of the tile scratch) saves those of tile `context_update_tile_id`;
`FrameState::prepare_saved_cdfs`, split out of `prepare_saved`, which calls it first, books
and fills the saved copy. The decoder's behaviour is unchanged, but its code changed, so the
count A/B runs. The tile encoder keeps its exit CDFs (`TileEncoder::keep_cdf`, still booked)
and pass 2 replaces them, so the frame saves those of the final pass, picked by tile index
after the team: the same at every thread count. The slots keep `Saved` at commit. Memory: the
in-flight copies are on the frame ledger; the saved sets the slots hold, 1 `CdfContext` (about
16 KB) per distinct frame, at most `HELD_FRAMES`, are added to the next frame's preload
(`saved_cdf_bytes` in `src/enc/video.rs`, now `saved_bytes`), so `stream_charge` and the ledger
pins do not change with the bit off.
In a frame that loads LAST's CDFs, the tiles start from a second frame set, the defaults for
`base_q_idx` (`init_frame_cdfs` with no reference, as with the bit off): `TileEncoder::cdf` is
that set, which every rate, cost table and RDOQ reads (the switchable filter screen of (c)
too), and `TileEncoder::code_with` books the tile's copy of LAST's CDFs, which the symbols are
coded with. In the write pass each of the nine writers (skip mode and skip, the intra mode
info, `tx_depth`, the inter skip mode, skip, `is_inter` with `write_inter_block_mode_info`,
`txfm_split`, `write_coeffs`, `partition`) runs through `twin` in `src/enc/tile.rs`: once on
the coded set with the real encoder, once on the decision set with an adapt-only
`SymbolEncoder` (it adapts and codes nothing), and the rate of the second run is the one
counted. The filter context of the block is computed once before `twin` and passed to both
runs, and `DebugHooks::filter_counts` counts the block once, on the write. A writer's symbols
depend on the decisions and contexts, not on the CDF values, so both sets adapt over the same
symbols; the decisions, reconstruction and RD cost are those of `2457`, only the bytes differ.
The exit CDFs saved for the next frame are the coded ones. Key frames and frames that load
nothing have one set. Memory: one more `CdfContext` per frame and per tile encode, on the frame
ledger. Cost: the write pass walks the syntax twice in those frames; the search is unchanged.
No path decides on the inherited CDFs: the plain tool (a) was removed, and with it the bit
`CDFS_SPLIT` (1024), which `prune_spec` now refuses.
Tests: `video_cdfs_round_trip` (K and 7 P; K and 5 P in two tile columns at 1 and 2 threads),
`video_cdfs_decides_as_without` (K and 7 P of `frac` 8-bit and `pan` 10-bit at 128x96: the same
reconstructions and search counts as `2457`, other inter units, decodes), `cdfs_decides_as_without`
in `src/enc/video.rs` (also the RD cost, `cdef_bits` and a hash of the block decisions per
frame; 2x2 tiles at 1 and 2 threads with pass 2 in some frame), `cdfs_saved_with_rule`,
`video_prune_off_at_slow`, `adapt_only_adapts_and_codes_nothing`, `prune_spec_parses`, the
header parse-backs; three `_cdfs` streams in `encx` (`frac` 8-bit, `frac` monochrome 10-bit at
`Slow`, and `quads` in 2x2 tiles at quality 40), so `MIN_V` is 72 with them.
Measured (quality 85, on against off): the per-frame scores are identical on all 1500 frames
at both depths. Bytes over all clips: -1.17% (8 bit) and -0.95% (10 bit). Per set at 8 bit:
zoom -1.44%, noise -1.45%, pan -1.15%, slide -0.94%, cut -0.72%; at 10 bit: zoom -1.25%, pan
-1.05%, noise -0.91%, slide -0.83%, cut -0.63%. Bench clip (1080p), bytes and time: 3,957,546
to 3,927,684 bytes (-0.75%); time +0.1% (x86 1t 6975P-C 351.47 to 351.96, arm 1t N2 439.38 to
439.89, arm 4t N2 122.96 to 122.92; x86 4t to be filled).
Decision: kept and made the default (the mask goes from 2457 to 2969, `Prune::ALL`), under
the rule for a tool whose reconstruction is identical to the tool off: at most 1% more time
and bytes down on every motion set and on the bench clip. 2457 is now the default without
`CDFS`. The tests that build an off mask from `Prune::DEFAULT` take `CDFS` off or keep it, as
their counts and bytes need; `video_same_bytes_every_cpu` uses `Prune::OFF` and is unchanged.

(c) Switchable filters, as built (measured, kept, in the default):
- Bit: `Prune::FILTERS` = 2048, in `Prune::ALL` and in `Prune::DEFAULT`, whose mask was 2457 then
  (409 is the default without the filters; 512 is the tool a1, which joined the
  default as 2969). It is a tool bit, not a prune: `encode_frame_in` reads it once per frame from
  `DebugHooks::prune` (`None` is `Prune::DEFAULT`, so on) and sets `FrameParams::switchable` in
  inter frames, at every speed, `Slow` too (the tile rules are off at `Slow`, the bit is not).
  The A/B is `video_prune` `409` against `2457` and enc-bench `masks` `409,2457`.
- Header: `is_filter_switchable` 1 (`interpolation_filter` `SWITCHABLE`), checked when the
  header is parsed back. `enable_dual_filter` stays 0, so a block codes one `interp_filter` and
  stores it for both directions; compound blocks use it for both references, as the syntax has
  it. With the bit off (a spec without 2048, such as 409) the header and every stream are as
  before.
- Where the choice runs: in `search_inter`, after the trials of every candidate (all with
  `EIGHTTAP`, their rates with its symbol) and before the step 9 transform search and the final
  choice. The provisional winner (least cost, ties as the final choice takes them), when it
  codes `interp_filter`, is screened (`screen_filter`): luma SATD of the prediction with each
  filter plus the symbol rate, by `satd_cost`; `EIGHTTAP`'s SATD is reused from its trial where
  `Prune::INTRA` measured it (not at `Slow`); `EIGHTTAP_SHARP` is skipped on 4x4 blocks (the
  same 4-tap filter as `EIGHTTAP` there); vectors on whole samples in every plane predict the
  same with each filter, so the cheapest symbol decides with no prediction. A screened filter
  other than `EIGHTTAP` gets one confirming trial; when its cost (the lesser of skip and
  residual) is lower, the candidate takes the filter, its rate and its costs. Running it there
  keeps the RD choice consistent: the transform search, the `INTRA` score and the skip exit all
  see the filter the block codes. The changed candidate keeps no `REUSE` slot (the slots hold
  `EIGHTTAP` predictions shared by the candidates of the same vectors), so it is predicted
  again. The motion search scores `EIGHTTAP`.
- State: `InterDec::filter` (the decision stays 16 bytes); `set_inter_arrays` stores it in
  `InterpFilters`, which the partition `Snapshot` now saves and restores, so the filter
  context and the sub-8x8 chroma prediction of later blocks read what the decoder stores.
- Shared decoder code: `interp_filter_ctx` (`src/ctx.rs`, already `pub(crate)`) and
  `needs_interp_filter`, now a free function in `src/inter.rs` that the decoder's
  `read_interp_filters` and the encoder's `codes_interp_filter` both call: a decoder change,
  so the count A/B runs.
- Tests: `inter_headers_parse` (`is_filter_switchable` 0 and 1),
  `inter_mode_info_round_trips_through_the_decoder` (a `SWITCHABLE` frame, each filter where
  coded, the refusals), `video_switchable_filters` (921, the default without the bit and
  `MFMV`, codes no symbol; 2969, the default without `MFMV`, codes `EIGHTTAP_SMOOTH`; `Slow`; two tile columns the
  same at 1 and 2 threads), `prune_spec_parses` (2048 and 2457, the default without `MFMV` and
  `CDFS`; 409 is the default without the bit, `MFMV` and `CDFS`; 2969 was `Prune::DEFAULT` until
  (b), which made it 7065, `Prune::ALL`; refuses
  8192), `video_prune_exact_rules` (`REUSE` stays
  exact with the bit, which is in `Prune::ALL`). `video_newrefs_rule` and `video_comprefs_rule` take
  the bit off (`refs_off`), as their counts were measured without it.
  `DebugHooks::filter_counts` counts the written blocks per filter; `examples/encx.rs` adds
  three `_filters` streams (128x96 `Default`, 128x96 `Slow`, 256x192 in two tile columns),
  prints their counts and fails when `EIGHTTAP_SMOOTH` or `EIGHTTAP_SHARP` never fires, so
  `MIN_V` was 69 with them; `encbench` prints the counts per variant.
- Results (quality job `409@84,409@85,409@86,2457@85`, enc-bench `409,2457`): at the same
  mean score, bytes -0.46% (8-bit) and -0.96% (10-bit) over all clips. Per set at the same
  mean (8-bit / 10-bit): pan -0.86 / -1.40, slide -0.67 / -0.83, cut -0.34 / -0.80, zoom
  -0.59 / -0.41, noise +0.12 / -0.20. The 1080p bench clip: -1.97% bytes. Time +0.3% to +0.8%
  on the bench cells.
- Decision: kept and made the default (the mask goes from 409 to 2457). The time cost is at
  most 1%, so the amended keep rule of the scope applies: the bytes at the same score go down
  over all clips at both depths (noise at 8-bit is +0.12), the bench clip goes down by at least
  1% (-1.97%), and no motion set is beyond the gates. Every `Default`, `Quick` and `Fast` video
  stream, and `Slow`, now codes switchable filters; specs with 409 are the ablation without
  them. The three `_filters` streams of `encx` set the bit explicitly, which is now the default;
  they stay for their content and `MIN_V`. `encx` now counts the filters over all `v-` streams
  and still fails when `EIGHTTAP_SHARP` never fires; `video_switchable_filters` asks only for
  `EIGHTTAP_SMOOTH`, as no 128x96 8-bit `Default` stream of `frac_noise` or of `MOVING` picks
  `EIGHTTAP_SHARP` (`frac_noise`: 8, 178 and 0 blocks).
- Still content: on the still 64x64 gradient of `still_picks_skip_mode`, frame 1 codes one
  `EIGHTTAP_SMOOTH` block (25 bytes against 20 at 409), and frames 2 to 4 code 20 bytes each
  either way but no longer as skip mode or compound: frame 1 is a different reference. The
  test keeps 409, the rules its count was measured with.

(b) `use_ref_frame_mvs`, as built (measured, kept, in the default):
- Bit: `Prune::MFMV` = 4096, in `Prune::ALL` and in `Prune::DEFAULT`, both 7065 (2969 is the
  default without it, and was `Prune::DEFAULT` before (b)). Unlike
  `FILTERS` and `CDFS` it is decided once per stream, not per frame, because the sequence header
  carries `enable_ref_frame_mvs`: `VideoEncoder::new_with` (crate-internal; the examples and
  tests call it through `video_encoder_debug` of `av1::fuzzing`) reads the bit of
  `DebugHooks::prune` (`Prune::DEFAULT`'s without one), and `new` is `new_with` with default
  hooks. Every frame
  follows the stream through `FrameCtx::ref_frame_mvs`; `encode_with` returns `InvalidInput`
  when the hooks' bit is not the stream's, so a spec that differs from the encoder's bit fails
  at once instead of measuring nothing; with the bit in the default, a spec without 4096 (2969,
  2457, 409, 921, 25, `Prune::OFF`, the `refs_off` masks) needs an encoder built with
  `new_with` or `video_encoder_debug` from the same hooks. With the bit off every header bit,
  every `FrameParams`, the preload and the ledger numbers are those of main before (b) (2969:
  (a1) and (c)).
- Frames: every inter frame of the stream codes `use_ref_frame_mvs` 1 (after
  `is_motion_mode_switchable`); a key frame codes none. An inter frame first books its own MV
  field (`Booked::mv_field`, `n8 * 5` bytes with `n8` the 8x8 units), and projects those of its
  references with the decoder's `motion_field` (`RefSnapshot::take` and `motion_field`, now
  `pub(crate)`, called only when `use_ref_frame_mvs` is 1, so nothing runs with the bit off).
  The field is shared with every tile state (pass 1 and pass 2), so `TileEncoder::mv_stack`
  gives `find_mv_stack` the same `MotionFieldMvs` as the decoder; after the tiles
  `motion_field_storage` fills the saved field (spec 7.19). An all-invalid field is legal: the
  frames 1 and 2 after a key frame project nothing and only set `zero_mv_context`.
- Memory: the saved MV fields go in the next frame's preload with the saved CDFs, per distinct
  frame (`saved_bytes`, `Arc::ptr_eq` as `saved_cdf_bytes` was), so `stream_charge` and the
  `ledger_peak` pin do not change with the bit on or off. The transient `MotionFieldMvs` is
  `7 * n8 * 4` bytes on the frame's ledger.
- Counters: `DebugHooks::mfmv_counts`, `[0]` the frames committed with `use_ref_frame_mvs` 1,
  `[1]` the written inter blocks whose stack differs from the one without the motion field
  (counted in pass 1; a rate cap's retries count again).
- Tests: `inter_headers_parse` (the sequence flag and `use_ref_frame_mvs` 0 and 1, parsed
  back; the flag without order hints is refused), `inter_header_rejects` (the bit in a key
  frame or without the flag), `mfmv_saved_with_bit` in `src/enc/video.rs` (fields saved and
  preloaded with the bit, none without, the key unit starts with `sequence_header()`, the
  mismatch is `InvalidInput`), `video_mfmv_round_trip` (18 frames of `frac` 8-bit and `pan`
  10-bit at 128x96 decode exactly, 17 frames code the tool and some blocks change their stack;
  256x192 in two tile columns gives the same units at 1 and 2 threads), `prune_spec_parses`
  (4096 and 7065 parse, 7065 as `Prune::DEFAULT`; 8192 is refused), `video_prune_off_at_slow`
  (`None`, `ALL` and the tools alone are the same units), `video_prune_exact_rules` (with
  `MFMV` on under `ALL`); two `_mfmv` streams in
  `encx` (`frac` 128x96 10-bit and `fracnoise` 256x192 8-bit in two tile columns, 18 frames
  each; fails when either counter total is 0), so `MIN_V` is 74.
- A/B: quality `video_prune=2969@84,2969@85,2969@86,7065@85`; enc-bench `masks=2969,7065`; count A/B
  with `base` the commit before (b), because `RefSnapshot` and `motion_field` are decoder code.
- Results:
  - Bit off (2969) equals main 9447dae: 0 differing rows of 1500 per depth (bytes and scores).
  - Bytes at main's mean score (7065 at quality 84, 85 and 86 interpolated in log bytes): 8-bit
    all -3.37% (zoom -5.19, pan -3.70, slide -3.29, noise -0.57, cut -0.52); 10-bit all -1.15%
    (slide -2.55, zoom -1.70, pan -1.08, cut +0.12, noise +0.91).
  - At matched bytes against main, min/p1 per set: the worst -0.15/-0.08 (10-bit noise), all
    -0.13/-0.21 at 10-bit, 8-bit slide p1 -0.20; all within the gates. At quality 85: 8-bit
    min/p1 76.74/77.26 (main 76.63/77.34); 10-bit 77.74/78.00 (main 77.90/78.25). The 10-bit
    drop past step 5c stays above 1.0, as on main; at matched bytes no set is more than 0.21
    below main.
  - Bench clip 3,927,684 to 3,765,374 bytes (-4.13%). Time per inter frame is down on every
    cell: arm64 Neoverse-N2 1 thread -3.3%, 4 threads -3.0%; x86 EPYC 7763 1 thread -3.3%,
    EPYC 9V74 1 thread -3.5%, 4 threads -3.1%. Sub-pixel searches on LAST2 3.57 M to 1.47 M.
  - Count A/B against 9447dae: 0.000% on every class on both arches.
  - `enc-oracle`: 74 `v-` streams equal in dav1d and aomdec; the `_mfmv` streams have 34 frames
    with the bit and 2568 blocks whose stack changes.
- Decision: kept and made the default (the mask goes from 2969 to 7065, `Prune::DEFAULT` is
  `Prune::ALL`), under the amended keep rule of the scope (time cost at most 1%: the bytes at
  the same score go down over all clips at both depths, -3.37% and -1.15%; the bench clip goes
  down by at least 1%, -4.13%; no motion set is beyond the gates) and under the base rule alike
  (at least 1% fewer bytes at the same mean score at both depths, time down). The public
  `VideoEncoder::new` now builds streams with `enable_ref_frame_mvs` 1.
- The guard turned the other way: the tests and examples that build with `new` and pass a spec
  without 4096 now build from the same hooks: `cdfs_saved_with_rule` (2969 and 2457) and
  `still_picks_skip_mode` (921) in `src/enc/video.rs`, as their counts were measured without
  the bit; `mfmv_saved_with_bit` now checks that the plain `new` encoder refuses a spec
  without the bit; and `encx`'s `still_` streams (921). `video_same_bytes_every_cpu` uses
  `Prune::OFF` through `video_encoder_debug`, so its pinned bytes stay. The tests that compare
  counts without the tools (`refs_off`, `video_cdfs_decides_as_without`,
  `video_switchable_filters`, `cdfs_decides_as_without`) take `MFMV` off too, as their counts
  were measured without it; `Prune::ALL` equals `Prune::DEFAULT` again. No pinned hash
  changes: `video_same_bytes_every_cpu` codes at `Prune::OFF`, and `VHASH8`/`VHASH10` hash the
  source frames.

(d) Model-based RD in the inter search, as built (in the default):
- What: with `Prune::MODEL` the inter search runs the residual trial (transform, quantisation,
  coefficient rate, reconstruction error) for only the 2 distinct keys (references and vectors)
  of least SATD score, not for every key. Every key still runs one trial that predicts and
  measures the skip error and the luma SATD, so every candidate keeps its skip cost; a key the
  model drops keeps `u64::MAX` as its residual cost and so cannot win with a residual. The
  score is `satd_cost` of the luma SATD and the rate of `is_inter` 1 plus the mode info (the
  `score` that `Prune::INTRA` already reads), the least over the key's candidates that are not
  skip mode; ties go to the earlier key. Keys that skip settles (`skip_settled`) and keys only
  skip mode uses do not count toward the 2. Compound keys rank with single-reference keys.
- Why: before (d) the search ran about 14.9 distinct trials per searched block and 95.6% of them
  coded a full residual (`DebugHooks::trial_counts`, docs/benchmarks.md), each with the
  transform and quantiser passes of all planes; the SATD ranks the keys at the cost of one
  luma prediction each, which the trial makes anyway.
- Bit: `Prune::MODEL` = 32, in `Prune::ALL` and `Prune::DEFAULT`, so the masks are 7097 (7065 is
  the default without it), 3001 without `MFMV`, 2489 without that and `CDFS`, 441 without those
  and `FILTERS`. `Speed::Slow` takes no rule, as before (`Prune::OFF` in `encode_frame_in`),
  so the rule applies at `Default`, `Quick` and `Fast`.
- Code, in `search_inter` (`src/enc/inter.rs`): `trial` measures the SATD under `INTRA` or
  `MODEL`. The first pass runs each key with `residual && !model` and notes in `wants` the keys
  that would code a residual and are not settled; `cost_of` reads `settled` from `skip_settled`
  of the skip error, so a dropped key is not marked settled (which would end the partition
  search). The second pass ranks the keys, runs the residual trial of the best 2 (no `save`:
  the first pass saved the slot for `REUSE`, and the same samples are predicted again) and
  recomputes the costs of every candidate of the key. The filter step and the transform search
  are unchanged; the filter step's re-trial is a third coded residual, so a block codes at most
  3. With the bit off every expression is that of main, so the stream is byte-identical.
- Counters: `DebugHooks::trial_counts` `[0]` counts the first-pass trials (and the filter
  step's), so the second pass adds only to `[1]` (coded); `[2]` settled and `[3]` shared are as
  before. `trials - coded - settled` is the keys the model dropped plus the keys only skip mode
  uses.
- Files: `src/enc/api.rs` (bit, masks, doc), `src/enc/inter.rs`,
  `tests/encode.rs`, `tests/parity/bench.sh`, `docs/benchmarks.md`, `docs/parity.md`.
- Tests: `prune_spec_parses` (7097 is `Prune::DEFAULT`, 3001 the default without `MFMV`, 7065
  the default without `MODEL`; 32 is no longer refused), `video_model_rd` (`frac_noise`
  at 128x96, fixed partition: with the bit the units decode, code fewer residuals per
  block, at most 2, and run about as many trials). With the bit off the stream equals main's:
  the A/B below, not a unit test.
- A/B: quality `video_prune=7065@85` against main (byte identity), then
  `video_prune=7065@84,7065@85,7065@86,7097@85`; enc-bench `masks=7065,7097`.
- Gates: min and p1 of every motion set within 0.5 of 7065 on the clips of even index and
  within 1.0 on the clips of odd index, at 8 and 10 bit; the bench clip bytes within +1%; and the
  cumulative check against step 5c (main 903a071; the drop at either bit depth at most 1.0, else
  the matched-bytes comparison per motion set against main decides). Measured at `Default` and
  at `Fast` (dispatch inputs `video_speed`, docs/parity.md and docs/benchmarks.md).
- Results, `Default` (ci run 50433973506, enc-bench runs 50434029989 and 50437395873):
  - Bit off (7065) equals main: 0 differing rows of 1500 per depth at quality 84, 85 and 86
    (against the step 10 (b) runs 50109620522 and 50101858743), and the bench clip keeps
    3,765,374 bytes and stream hash 9f76f081e865ae85.
  - Gate: the even clips' worst -0.22 (8-bit slide and zoom minimum), the odd clips' worst
    -0.34 (8-bit cut minimum). At quality 85, 8-bit min/p1 76.50/77.09 (7065: 76.74/77.26),
    10-bit 77.62/77.94 (77.74/78.00); quality clip bytes -0.32% (8-bit), -0.25% (10-bit).
  - Matched bytes against main (7065 at quality 84, 85 and 86 interpolated in log bytes): no
    set more than 0.34 below at the minimum or 0.22 at p1; bytes at main's mean score +0.10%
    (8-bit), -0.05% (10-bit). The 10-bit drop past step 5c stays above 1.0, as on main.
  - Bench clip 3,765,374 to 3,724,408 bytes (-1.09%). Time per inter frame: Xeon 6975P-C 1
    thread -33.1% (10.306 to 6.894 s), 4 threads -29.6% (4.384 to 3.086 s); Neoverse-N2 1 thread
    -31.4% (11.697 to 8.027 s), 4 threads -30.0% (3.291 to 2.305 s); docs/benchmarks.md gives min per min.
  - Trials (`trials` line): 66,556,145 run, 63,597,719 coded without the bit; 66,594,901 run,
    9,152,777 coded with it (-85.6%), over the same 4.47 M blocks.
- Results, `Fast` (ci run 50437068510, enc-bench runs 50434079182 and 50439040642):
  - Gate: the even clips' worst -0.14 (8-bit slide minimum at matched bytes; -0.12 at quality
    85), the odd clips' worst -0.29 (8-bit noise p1). At quality 85, 8-bit min/p1 75.63/75.91
    (7065: 75.86/76.15), 10-bit 77.19/77.52 (77.17/77.52); bytes at the same mean score +0.03%
    (8-bit), +0.13% (10-bit).
  - Bench clip 3,233,807 to 3,213,384 bytes (-0.63%). Time per inter frame: Xeon 6975P-C 1
    thread -41.8% (3.532 to 2.055 s), 4 threads not on it in 3 tries (EPYC 9V74 -37.4%, 9V45 -37.9%); Neoverse-N2 1 thread -44.2% (4.354 to
    2.431 s), 4 threads -43.0% (1.177 to 0.671 s).
  - Trials: 11,329,604 run, 10,907,440 coded without the bit; 11,330,573 run, 1,325,919 coded
    with it (-87.8%), over the same 638,970 blocks.
- Risk (inferred, not measured): the luma SATD is blind to chroma error and to the coefficient
  rate on noisy content, so it can misrank `NEWMV` against `NEARMV` and compound against single.

(e) 16x16 rectangles only where the split's 8x8 blocks merge, as built (in the default):
- Rule: after the `SPLIT` trial of a 16x16 whose four 8x8 blocks are all inter, `HORZ` is tried
  only if the top pair and the bottom pair each merge, `VERT` only if the left pair and the
  right pair each merge. Two blocks merge when they have the same references and their vectors
  are within one sample (8 in 1/8 sample) on each component. A quarter coded intra keeps both.
- Why: `DebugHooks::part_ns` on the bench clip at `Default` (enc-bench input `ptime`): `HORZ`
  and `VERT` at 16x16 took 37% of the partition search, tried on about every 16x16 since the
  8x8 children are single blocks and `rect_gate` stays open; they won 22.7% and 19.1% of them.
- Bit: `Prune::RECT16` = 8192, in `Prune::ALL` and `Prune::DEFAULT`, both 15289 (7097 is the
  default without it). `Speed::Slow` takes no rule; `Quick` runs the gated search of `Default`,
  so the rule applies there too; `Fast` tries no rectangle inside the frame, so its stream does
  not change (bench clip hash 6a73309cc625f7ab with and without the bit).
- Counters: `DebugHooks::rect_counts` (measure mode, also with the bit off): the 16x16 squares
  tested, the `HORZ` skips, of them the squares `HORZ` won, then the same for `VERT`; encbench
  prints them as `rect`. With the bit off on the bench clip: 472,831 tested, 306,125 `HORZ`
  skips of which `HORZ` won 65,637, 306,139 `VERT` skips of which `VERT` won 58,218.
- Tests: `prune_spec_parses` (15289 is `Prune::DEFAULT`, 7097 the default without `RECT16`;
  16384 is refused), `video_rect16` (`frac_noise` at 128x96: the counter changes no unit,
  squares are tested, no skipped rectangle wins with the bit on, the units decode).
- Results, `Default` (ci run 50454254042, enc-bench runs 50453294279 and 50458848660):
  - Bit off (7097) keeps the bench clip's 3,724,408 bytes and stream hash 1175e65e762e2766.
  - Gate: the even clips' worst -0.25 (8-bit noise minimum), the odd clips' worst -0.39
    (8-bit zoom p1). At quality 85, 8-bit min/p1 76.52/76.88 (7097: 76.50/77.09), 10-bit
    77.47/77.76 (77.62/77.94); quality clip bytes -0.90% (8-bit), -0.09% (10-bit).
  - Matched bytes against 7097 (quality 84, 85 and 86 interpolated in log bytes): no set more
    than 0.18 below at the minimum or 0.19 at p1; bytes at the same mean score +0.34% (8-bit),
    +0.51% (10-bit), of it zoom +2.6% to +3.6% and slide +0.4% to +0.9%. The 10-bit drop past
    step 5c stays above 1.0, as on main.
  - Natural clips (enc-bench run 50455119806, gate mode, quality 84 to 86): bytes at the same
    mean score pan-noise -0.85%, pan -0.67%, pedestrian-area +0.45%, riverbed -0.02%, skater227
    -0.10%; the minimum at that score at most 0.11 below.
  - Bench clip 3,724,408 to 3,508,045 bytes (-5.81%). Time per inter frame: Xeon 6975P-C
    1 thread -21.3% (6.898 to 5.427 s), 4 threads -20.5% (3.142 to 2.499 s); Neoverse-N2 1
    thread -21.1% (8.049 to 6.349 s), 4 threads -19.3% (2.327 to 1.879 s); docs/benchmarks.md
    gives min per min. The 16x16 rectangle trials took 170 s of the search, 65 s with the bit
    (Neoverse-N2, 1 thread).
- Not kept: vectors within two samples. It skipped about as many rectangles (306,113 `HORZ`),
  so the time and the zoom bytes at the same mean score stayed where they were.

(f) The reference other than LAST of the worst seed takes no full integer search (gated):
- Rule: the integer search of `new_vectors` (`src/enc/inter.rs`) runs in two passes, the seeds
  of every reference (`motion::search_seed`), then the window and the diamond
  (`motion::search_refine`). With more references than `new_refs` (four distinct ones against
  3 at the default), the reference other than `LAST_FRAME` whose best seed scores highest
  (ties to the later one) skips the second pass: it has no integer result, so it ranks last,
  keeps no `NEWMV` and is not kept for `Prune::COMPREFS`. Where one of them has no seed in
  range, it has no result already and nothing more is taken out.
- Why: `DebugHooks::part_ns` at `Default` on the bench clip: the integer search on the
  references other than LAST is 12.7% of the partition search (LAST 4.2%), and the seeds are
  about 10 of the 90 or more SADs of a search, so the rule gains at most about a third of the
  12.7%. With `NEWREFS` at 3 the reference that ranks last already gets no `NEWMV`; the rule
  guesses it from the seeds.
- Bit: `Prune::REFRANK` = 16384, in `Prune::ALL` and `Prune::DEFAULT`, both 31673 (15289 is
  the default without it). `Speed::Slow` takes no rule. With the bit off the two passes give
  the result of the one search before, so the stream does not change.
- Counters: `DebugHooks::rank_counts` (measure mode, also with the bit off): the blocks tested,
  of them those where the reference taken out ranks among the `new_refs` kept and those where
  it ranks first; encbench prints them as `rank`.
- Tests: `prune_spec_parses` (31673 is `Prune::DEFAULT`, 15289 the default without `REFRANK`;
  32768 is refused), `video_refrank` (`frac_noise` at 128x96, K and 5 P: the counter changes
  no unit, blocks are tested, with the bit on the units decode and no reference taken out is
  kept).
- A/B and gates: as (e), with 15289 for the rule off: video bench 15289 against 31673 at
  `Default` and `Fast` (with `ptime`), quality-video at both depths (matched bytes against
  15289 at 84, 85 and 86), and the natural clips by the baseline gate mode.
- Keep rule of a speed lever (from this step on): it passes the gates and saves at least 3%
  of the encode time at `Default` on the reference cells measured; 2% is enough when it also
  lowers the bytes at the same mean score of the set of all quality clips (`all/all`) at both
  depths. Otherwise the PR is closed without merge and recorded here.
- Results, `Default` (ci run 50477512693, enc-bench runs 50473865653, 50476261625 and
  50490045208):
  - Bit off (15289) keeps the bench clip's 3,508,045 bytes and stream hash 194133add64f6eaa.
  - Gate: the even clips' worst -0.36 (8-bit zoom minimum), the odd clips' worst -0.13 (8-bit
    zoom p1). At quality 85, quality clip bytes -0.29% (8-bit), -0.32% (10-bit).
  - Matched bytes against 15289 (quality 84, 85 and 86 interpolated in log bytes): no set
    more than 0.35 below at the minimum or 0.21 at p1; bytes at the same mean score -0.29%
    (8-bit), -0.60% (10-bit).
  - Natural clips (enc-bench run 50475431716, gate mode): bytes at the same mean score
    pan-noise +0.29%, pan -0.24%, pedestrian-area +0.21%, riverbed +0.13%, skater227 +0.23%;
    the minimum at that score at most 0.05 below. At `Fast` -0.41% to +0.29%.
  - Bench clip 3,508,045 to 3,502,995 bytes (-0.14%). Time per inter frame: Xeon 6975P-C 1
    thread -4.2% (5.456 to 5.225 s), Neoverse-N2 1 thread -3.6% (6.388 to 6.160 s). The 4
    thread cells did not run on a reference CPU in 3 tries: Neoverse-V3 -2.4% each time,
    Xeon 8573C -3.2%, EPYC 9V45 -3.6%, EPYC 7763 -3.0%.
  - `rank` with the bit off: 2,585,408 blocks tested; in 199,073 (7.7%) the reference taken
    out is one of the 3 kept, in 6,365 (0.25%) the first.
  - Kept: the two reference cells measured save more than 3%; the 4 thread reference cells
    were not measured, and the non-reference ones lie from -2.4% to -3.6%, within the 2% rule,
    whose bytes condition holds (`all/all` -0.29% and -0.60%; single sets move from -1.68% to
    +0.73%).
- Results, `Fast` (enc-bench run 50473876591): bench clip 3,213,384 to 3,222,784 bytes
  (+0.29%); time per inter frame Neoverse-N2 1 thread -2.5% (2.408 to 2.348 s), EPYC 7763 1
  thread -2.7%.

(g) Measure counters for two levers (no rule, no `Prune` bit, the stream does not change):
- `DebugHooks::tdepth_counts` and `tdepth_cut`: the 64x64 and 32x32 squares of the inter frames
  (not at `Slow`) that try `PARTITION_NONE` first, by the largest block side the previous frame
  had in the same 32x32 cell (64, 32, 16, at most 8; the largest of up to 4 cells for a 64x64): the
  squares, those `PARTITION_NONE` won, those a rectangle won, those where the `NONE` block
  ended the search, and the time of the `NONE` trials and of the rectangle trials. `tdepth_cut`
  counts, by the frame's change class (0 right after a key frame, else 1 to 6 from the mean SAD
  of the pre-pass per quarter-scale sample), the squares where the previous side is at most
  half of the square's and of them those `PARTITION_NONE` won. encbench prints `tdepth` and
  `tcut`.
- `DebugHooks::iparent_counts`: of the blocks that reach the intra search in an inter frame,
  those whose enclosing square's `PARTITION_NONE` block was inter, with an inter cost below
  `INTRAPARENT_MBPP` (step 10 (i); a finite one before the cap) and no intra block above or to
  the left, and of them those where intra won; `part_ns` has three more
  slots (the intra search, of that the eligible blocks, the sub-pixel search); encbench prints
  `iparent` and 65 `ptime` values.
- The previous frame's map (`VideoEncoder::last_sides`) is built only with `tdepth_counts` set,
  is for measuring and is not booked on any ledger.
- Planned rules, if the counters support them: TDEPTH, no `PARTITION_NONE` at 64x64 and 32x32
  where the previous frame split the square, off on the first inter frame after a key frame and
  above a pre-pass change bound set from `tcut`, with a rotating refresh. INTRAPARENT, no intra
  search in a block whose own parent square's `PARTITION_NONE` was inter, unless the block above
  or to the left is intra.
- Test: `video_tdepth_counters` (`frac` at 128x96, K and 5 P: the counters change no
  unit, squares and intra blocks are counted, the counts stay within their totals).

(h) The rule mask `Prune::rules` is a `u32` from version 0.3.0 (it was a `u16`, whose last free
bit was 32768): the next rules take bits from 32768 up, in the one mask, not in a preset field.
The values of the existing bits and of `Prune::DEFAULT` (31673) do not change.

(i) A block inside a square whose `PARTITION_NONE` block is inter takes no intra search (gated):
- Rule: in an inter frame, a block searched inside a partition other than `PARTITION_NONE` of a
  square whose `PARTITION_NONE` block is inter skips the intra search and codes its inter
  winner, unless the block above or to the left in the tile is intra or its inter cost is not
  below `INTRAPARENT_MBPP`, 2048 thousandths of a bit per luma sample. The test is the one of
  `iparent_counts` (`TileEncoder::code_block`), made before the intra search; the block is
  coded as one whose inter winner ends the search.
- The cost cap: without it the rule cost the slide clips -0.55 min / -0.87 p1 at 8-bit and
  -0.84 / -0.73 at 10-bit at matched bytes. A histogram of the intra search under an inter
  parent `PARTITION_NONE` (blocks, intra wins, gain, time, by the block's inter cost per
  luma sample, with the bit off) puts 91% (8-bit) and 92% (10-bit) of the slide clips' gain
  at or above 2048, in 2.6% of the blocks and 3.2% to 3.5% of the time of that intra search on the
  bench clip; the slide clips hold 87% of the gain of all clips.
- Why (measured before the cost cap, with a finite inter cost as the only cost test): the
  counts of `DebugHooks::iparent_counts` on the bench clip. At `Default` 3,284,990 of
  the 3,317,566 blocks that reach the intra search are eligible and the intra search won in
  2,067 of them; the intra
  search is 9.1% of the `Default` time, 7.9% in the eligible blocks. At `Fast` 608,865 blocks
  are eligible and the intra search won 20; it is 6.0% of the time.
- Bit: `Prune::INTRAPARENT` = 32768, in `Prune::ALL` and `Prune::DEFAULT`, both 64441 then (31673 is
  the default without it). `Speed::Slow` takes no rule. With the bit off the stream does not
  change.
- Counters: with the bit on `iparent_counts` counts the eligible blocks in `[0]` and `[2]`;
  `[1]` stays 0 and `part_ns` `[62]` and `[63]` get no time from them.
- Tests: `prune_spec_parses` (64441 was `Prune::DEFAULT`, 31673 the default without
  `INTRAPARENT`; 32768 alone is accepted, 65536 then refused), `video_intraparent` (`frac` at
  128x96, K and 5 P: the counter changes no unit with the bit off, blocks are eligible, with
  the bit on the units decode and the intra search won none); `video_tdepth_counters` measures
  with the bit off.
- A/B and gates: as (f), with 31673 for the rule off; per-clip counts of the quality jobs
  (`ENCQ_COUNTS`, `counts` lines, `counts.txt` of the gate mode).
- Results (with the cost cap; the bound read on all clips, so the odd half is checked alone):
  - `Default` time per inter frame, 64441 against 31673 in one process: Neoverse-N2 1 thread
    -9.9%, 4 threads -11.7%; Xeon 6975P-C 1 thread -8.4%. Bench clip bytes +0.28% (+0.47%
    without the cap). `Fast` (6975P-C, 4 threads): -4.3%, the same bytes. No `Default` cell
    of the 6975P-C at 4 threads: that runner was not reached (nor in 3 tries before the cap);
    the gap is accepted, the three cells measured being at -8% or better.
  - Quality at matched bytes against 31673 (64441 at 84, 85 and 86, ci.yml run 50537941907),
    the slide clips, minimum / 1st percentile: 8 bit all -0.09 / -0.20, even -0.25 / -0.11,
    odd -0.06 / -0.20; 10 bit all -0.28 / -0.16, even 0.00 / +0.30, odd -0.31 / -0.06
    (without the cap: 8 bit -0.55 / -0.87, 10 bit -0.84 / -0.73). The other sets, each half,
    both bit depths: within 0.26 (the worst 8 bit cut, -0.22 / -0.22).

(j) The sub-pixel motion search scores 5 points per step, not 8 (gated):
- Rule: at each sub-pixel step `search_sub` (`sub_step`) scores the neighbours above, left,
  right and below, then the one diagonal between the cheaper of above and below and the
  cheaper of left and right. Ties go to above and to left, a vector out of range counts as the
  largest cost and never wins, and the diagonal is scored even when no axis point beat the
  centre. The best moves only on a strictly lower cost. Both steps at `Default` and `Quick`,
  the half step at `Fast`; `Speed::Slow` takes no rule.
- Why: the sub-pixel search is 31.3% of the `Default` time; 17 points per search become 11
  (-35.3%), a bound of 11.0% at `Default`; at `Fast` 9 become 6. It is libaom's per-step
  pattern, with the axis points in raster order (libaom scores left, right, up, down, so a tie
  between two axis points can pick another one) and without its optional second-level check.
- Bit: `Prune::SUBPEL5` = 65536, in `Prune::ALL` and `Prune::DEFAULT`, both 129977 (64441 is
  the default without it). `Speed::Slow` takes no rule. With the bit off the stream does not
  change.
- Counters: none new; `part_ns` `[64]` times every `search_sub` call, `itime` field 3 of
  the quality jobs, `ptime` of encbench.
- Tests: `sub_step_five_points` (the 8 or 5 points find the minimum of a bowl at the centre or
  a neighbour, a point out of range never wins), `prune_spec_parses` (129977 is
  `Prune::DEFAULT`, 64441 the default without `SUBPEL5`; 65536 alone is accepted, 131072
  refused), `video_subpel5` (K and 3 P of `frac_noise` at 128x96 at `Default` and `Fast`: the
  units decode, and at `Default` they differ from those without the bit).
- A/B and gates: as (i), with 64441 for the rule off.
- Results:
  - Bit off (64441) equals main: the bench clip keeps stream hash e636abd610579b04.
  - `Default` time per inter frame, 129977 against 64441 in one process: Neoverse-N2 1 thread
    -11.5%, 4 threads -11.9%; EPYC 9V45 1 thread -10.5%; Xeon 6973P-C 4 threads
    -11.6%. `Fast`: N2 1 thread -7.3%, 4 threads -7.1%; Xeon 8370C -6.7%; EPYC 9V45 4 threads -7.6%.
    Bench clip bytes +0.09% (`Default`), +0.10% (`Fast`).
  - Share of the encode time in the sub-pixel search (`itime`), 64441 to 129977, `Default` /
    `Fast`: pan 35.5 to 26.4 / 25.1 to 18.3; pan-noise 30.1 to 21.9 / 21.4 to 15.4;
    pedestrian-area 20.7 to 14.5 / 17.4 to 12.3; riverbed 15.6 to 10.7 / 13.3 to 9.3;
    skater227 24.9 to 17.8 / 18.3 to 13.1.
  - Natural clips (enc-bench gate mode, run 50567837819), bytes at the same mean score (129977
    at 84, 85 and 86 interpolated in log bytes at 64441's score at 85): `Default`
    pedestrian-area -0.10%, riverbed -0.02%, skater227 +0.30%; `Fast` -0.28%, +0.02%, +0.38%.
    The minimum at 85 is the same or higher on every clip; the floors pass.
  - Quality at matched bytes against 64441 (129977 at 84, 85 and 86, ci.yml run 50546415356),
    the slide clips, minimum / 1st percentile: 8 bit all -0.07 / -0.07, even -0.06 / -0.06,
    odd 0.00 / -0.08; 10 bit all +0.28 / +0.13, even +0.02 / -0.38, odd +0.27 / +0.04. The
    other sets, each half, both bit depths: within 0.20 (the worst 8 bit noise, -0.20 / -0.12).
  - Cumulative check against step 5c with `Prune::DEFAULT` 129977 (ci.yml run 50578881809; the
    default at 85 gives the rows of 129977 at 85 above, 0 differing of 1500 per depth). At 85,
    minimum / 1st percentile: 8 bit 76.33 / 76.73 (-0.68 / -1.44), 10 bit 77.54 / 78.02 (-1.94 /
    -2.30), so the matched-bytes comparison decides. The default at 84 to 93 interpolated in log
    bytes to step 5c's bytes of each set: every set, each half, both bit depths above step 5c,
    the least 8 bit slide odd +1.27 at the 1st percentile; the slide clips 8 bit even +2.00 /
    +2.44, odd +1.65 / +1.27, 10 bit even +2.69 / +2.57, odd +3.93 / +3.91.

(k) At `Fast` the sub-pixel search runs on the first reference only, with the quarter step
(gated, one trial of two parts):
- Rule: at `Speed::Fast`, in `new_vectors`, the kept reference of least integer search cost
  (rank 0) gets `search_sub` with both steps, half and quarter sample; the other kept references
  get no sub-pixel search and code their integer vector as `NEWMV` (they keep the candidate and
  their compound pairs; `NEWREFS` and `COMPREFS` do not change). `Default`, `Quick` and `Slow`
  do not change.
- Why: at `Fast` 66% of the sub-pixel searches are on references of rank 1 or more (one rank-0
  search per searched block). With `SUBPEL5` a search scores 6 points at `Fast` (the centre and
  one step of 5) and 11 with the quarter step: the quarter step on the first reference alone adds
  about 28% of the sub-pixel work, and the two parts together leave about 62% of it. Bound: about
  -38% of the sub-pixel share of `Fast` time (9.3 to 18.3% with `SUBPEL5` on the bench and
  natural clips, step 10 (j)), so about -3.5 to -7%. The
  quarter step was never measured at `Fast` (its half-sample stop is a design choice of 4.5), so
  the bytes can fall on clean motion. Prior work: rule `REFS` of step 6 (sub-pixel search only
  near the best integer cost, at `Default`, deleted in step 6b) halved the searches and saved
  about 10% then.
- Bit: `Prune::BESTSUB` = 131072, in `Prune::ALL` and `Prune::DEFAULT`, both 261049 (129977 is
  the default without it). No effect at the other speeds. With the bit off the stream does not
  change.
- Tests: `prune_spec_parses` (261049 is `Prune::DEFAULT`, 129977 the default without `BESTSUB`;
  131072 alone is accepted, 262144 refused), `video_bestsub` (K
  and 3 P of `frac_noise` at 128x96: at `Fast` the units decode and differ from those without
  the bit, at `Default` they are the same).
- A/B and gates: as (j) at `Fast`, with 129977 for the rule off: enc-bench `masks=261049,129977`
  at `Fast` (time and bench clip bytes), the gate mode on the natural clips at `Fast`, and
  ci.yml `video_speed=fast` with 261049 at 84, 85 and 86 and 129977 at 85 (quality at matched
  bytes, each half).
- Results (`Fast`):
  - Time, 261049 against 129977 in one process (enc-bench run 50584405924, min per min of
    1080p30): Neoverse-N2 1 thread 61.98 to 57.60 (-7.1%), 4 threads 17.18 to 15.97 (-7.0%);
    EPYC 9V74 1 thread 55.05 to 51.28 (-6.8%); Xeon 6973P-C 4 threads 26.02 to 24.20 (-7.0%).
    Bench clip bytes 3,225,991 to 3,188,086 (-1.17%). Sub-pixel searches 1,884,420 to 638,970,
    one per searched block, on LAST in 211,063 of them.
  - Quality clips (ci.yml run 50584409889, 261049 at 84, 85 and 86 against 129977 at 85): at 85
    the bytes fall 3.1% (8 bit) and 3.4% (10 bit) at the same minimum and 1st percentile (within
    0.08). At matched bytes no set and no half is more than 0.15 below (10 bit noise odd p1); the
    pan and cut sets fall 7 to 12% in bytes at 85, and at 86 they take fewer bytes than 129977 at
    85 or within 1% more, with a minimum 0.5 to 1.9 higher.
  - Natural clips (enc-bench gate mode, run 50584407954), bytes at the same mean score:
    pedestrian-area +0.89%, riverbed +0.10%, skater227 -0.05%; the floors pass. `Default` rows
    are those of 129977 (the bit has no effect there).
  - Natural clips at `Fast` 75, the setting of the copies (enc-bench gate mode, run 50595312773,
    60 frames per clip, so the 1st percentile is the minimum), 129977 to 261049: bytes
    pedestrian-area 1,682,693 to 1,666,966 (-0.93%), riverbed 8,425,165 to 8,433,965 (+0.10%),
    skater227 878,475 to 880,206 (+0.20%); minimum 72.12 to 72.03, 76.98 to 76.99, 78.21 to
    78.19. Every clip above the floors (minimum 60, 1st percentile 70).
  - Cumulative check against the `Fast` base (section 6.1; ci.yml runs 50595310430,
    50584409889 and 50601475676). At 85, minimum / 1st percentile: 8 bit 75.64 / 75.99 (-0.04 /
    -0.04), 10 bit 77.20 / 77.53 (-0.01 / -0.08): the trigger is not reached, so the check
    passes. At matched bytes (for information; 261049 at 82 to 94) no set, half or bit depth is
    more than 0.15 below (10 bit noise odd, 1st percentile); pan +0.66 to +2.11, cut +0.79 to
    +2.01.
  - Against step 5c at matched bytes, 129977 / 261049, minimum / 1st percentile: all clips 8 bit
    +1.04 / +2.29 and +1.05 / +2.49, 10 bit +2.77 / +2.45 and +2.90 / +2.55. Below step 5c
    before and after the bit, the worst half of each set: slide 8 bit odd -1.04 / -1.81 and
    -0.90 / -1.39, 10 bit even -1.04 / -1.32 and -0.96 / -1.24; zoom 10 bit odd -0.63 / -0.70
    and -0.54 / -0.61. So the loss against step 5c comes from `Fast` itself, not from this bit.

(l) At `Fast` single reference candidates on two references (gated):
- Rule: at `Speed::Fast`, `search_inter` tries `GLOBALMV`, `NEARMV` and the single reference
  `NEWMV` only for `LAST_FRAME` and the other reference of least integer search cost; the other
  references keep `NEARESTMV`. The motion searches, the compound pairs, `NEW_NEWMV` and skip
  mode do not change. `Default`, `Quick` and `Slow` do not change.
- Why: the fourth of up to 4 references already skips its full integer search (`REFRANK`), so
  its cost is mostly its candidate trials.
- Bit: `Prune::TWOREFS` = 262144, in `Prune::ALL` and `Prune::DEFAULT`, both 523193 (261049 is
  the default without it). With the bit off the stream does not change.
  `DebugHooks::rank_counts` `[3]` counts the inter winners the rule drops.
- Not kept, the first form: the other references had no single reference candidate at all. Time
  -10 to -11%, but the bench clip (the pan with noise) took 7.22% more bytes (3,188,086 to
  3,418,108; the gate is +1%), with 86,482 of 638,970 blocks won by a dropped candidate
  (enc-bench run 51712347719). The quality clips at 85 took 0.3% (8 bit) and 0.3% (10 bit) more
  bytes (ci.yml run 51712378273). With `NEARESTMV` kept, 18 blocks of the bench clip have a
  dropped candidate as winner with the bit off.
- Tests: `prune_spec_parses` (523193 is `Prune::DEFAULT`, 261049 the default without
  `TWOREFS`; 262144 alone is accepted, 524288 refused), `video_tworefs` (K and 5 P of
  `frac_noise` at 128x96: at `Fast` fewer single reference candidates per block, the units
  decode and no dropped candidate wins; at `Default` the same units).
- Results (`Fast`, 523193 against 261049):
  - Time in one process (enc-bench run 51714111250, min per min of 1080p30): Xeon 6975P-C 4
    threads 21.82 to 19.91 (-8.8%); Neoverse-N2 1 thread 57.31 to 52.47 (-8.4%), 4 threads
    16.02 to 14.71 (-8.2%); 1 thread on other x86 CPUs: EPYC 9V74 50.70 to 46.27 (-8.7%), EPYC
    9V45 37.05 to 33.71 (-9.0%), Xeon 8573C 65.82 to 60.01 (-8.8%); no attempt of the 1 thread
    x86 job drew a 6975P-C. Bench clip bytes 3,188,086
    to 3,172,557 (-0.49%).
  - Natural clips at `Fast` 75 (enc-bench gate mode, 60 frames per clip, so the 1st percentile
    is the minimum; runs 51714908692, 51714918020 and 51714927655), 261049 to 523193: bytes
    pedestrian-area 1,666,966 to 1,665,993 (-0.06%), riverbed 8,433,965 to 8,434,010 (0.00%),
    skater227 880,206 to 882,416 (+0.25%); at the same mean score (74 to 76) +0.19%, +0.02%,
    +0.19%; minimum 72.03 to 71.84, 76.99 to 76.99, 78.19 to 78.19. Every clip above the
    floors.
  - Quality clips (ci.yml run 51714931552), at 85, 261049 to 523193: bytes +0.14% (8 bit) and
    +0.15% (10 bit), mean 83.35 to 83.34 and 84.33 to 84.33.
  - Cumulative check against the `Fast` base (section 6.1; run 50601475676). At 85, minimum /
    1st percentile: 8 bit 75.65 / 75.95 (-0.03 / -0.08), 10 bit 77.21 / 77.54 (0.00 / -0.07):
    the trigger is not reached, so the check passes. At matched bytes (for information; 523193
    at 82 to 89) no set, half or bit depth is more than 0.14 below (10 bit slide, minimum).
- Decision: kept and in the default (more than 3% of time, the bench clip bytes down, every
  gate passed).

(m) Chroma of the inter candidates only where it can matter (exact):
- Rule: the first trial of a candidate predicts and measures the luma first. The chroma follows
  only when the luma skip cost, at the least rate of the candidates that share the trial, is not
  above the least skip cost so far, or when the luma alone settles skip. `rd_cost` never falls
  as the error grows and the `MODEL` ranking reads the luma SATD only, so every decision is the
  one made with all planes. A candidate left out here that the ranking still picks for a
  residual trial is predicted in full then, and its prediction slot is filled then. Only where
  `MODEL` is on (the first trials code no residual).
- No bit in `Prune`: the output does not depend on it.
- Test: `video_same_bytes_default_rules` holds the stream hashes of `Default` and `Fast` at 8
  and 10 bit, taken before the change.
- Results (with and without the rule in one process on the bench clip, min per min of 1080p30;
  enc-bench runs 51732124315 and 51732137372; bytes and stream hash equal in every cell:
  3516099, `0fa36205ab554b7e` at `Default` and 3172557, `91a7c7833726149c` at `Fast`):

| Speed, CPU | 1 thread | 4 threads |
|---|---|---|
| `Default`, Neoverse-N2 | 149.04 to 136.36 (-8.5%) | 43.57 to 39.92 (-8.4%) |
| `Default`, EPYC 7763 / 9V74 | 175.56 to 159.66 (-9.1%, 7763) | 63.20 to 57.39 (-9.2%, 9V74) |
| `Fast`, Neoverse-N2 | 52.53 to 48.88 (-6.9%) | 14.68 to 13.70 (-6.7%) |
| `Fast`, Xeon 8573C / EPYC 9V74 | 58.32 to 54.38 (-6.8%, 8573C) | 21.35 to 19.82 (-7.2%, 9V74) |

  No x86 job drew a Xeon 6975P-C.
- Decision: kept (more than 3% of time on the reference cells, no byte changes).

**Step 11. Tuning and release.**
Scope: the qindex offsets of 4.7 and the early-exit thresholds by the quality job; the tile
layout by the bench (section 4.9); a fuzz target `encode_video` (a few small frames from fuzz
bytes, round trip through the decoder exact, no panic); the `unstable-video` feature removed;
`README.md`, `docs/encoder.md` (its Non-goals and "Frames are never hidden" line),
`docs/limits.md`, `docs/fuzzing.md`.
Files: as listed, plus `tests/fuzz/fuzz_targets/encode_video.rs`, `tests/fuzz/Cargo.toml`.
Must pass: every gate of section 6 at the default on the final head; `enc-oracle`; the weekly
fuzz run clean for the new target.
Grain loss on noisy content at the default quality (step 7: the 10-bit noise set's minimum
77.64 at quality 85, against 79.45 at step 6b/T2). Low-light phone video has this grain. Cause:
at the same qindex the average of two references cancels part of the grain, so the prediction
is smooth and the residual of the grain falls under the quantizer. Fix option: a qindex offset
by content for inter frames, gated on the noise set at the default quality, with the bytes of
the bench clip. A flat offset (the `base_q_idx` of every inter frame raised by 8, 16 and 24 at
quality 85) was measured on the natural clips and is not kept: on riverbed the bytes at the
same mean score moved by +0.3%, +0.1% and -0.3%, and pedestrian-area was as flat; its debug
hook is removed.
The default quality stays 85 (`DEFAULT_QUALITY` in `src/enc/api.rs`): it sets the size and the
look of every stream, so changing it is a product decision outside these steps, not a tuning
item.

## 6. Quality and speed targets

### 6.1 Quality gate (failing check, from step 4)

- **Content.** Synthetic clips built by `examples/encq.rs` from the photographs the `quality` job
  already fetches (`tests/parity/enc-corpus.txt`, CC0-1.0 and public domain, SHA-256 pinned), so
  no new licence or download: a window of each photograph moved per frame by a pan (whole and
  fractional samples), a slow zoom (integer bilinear resampling), a static window with seeded
  noise (independent per frame, uniform integers with a standard deviation of 2 code values at 8
  bit and 8 at 10 bit), a cut to another photograph, and a second photograph's crop sliding over
  the first. 8-bit from the 8-bit PNGs, 10-bit from the 16-bit PNGs. Sizes 640x360 (8
  photographs x 5 motions x 30 frames per bit depth) and 1280x720 (2 x 5 x 30): 1,500 frames per
  bit depth. Openly licensed camera clips are open question 3.
- **Clip index.** The 0-based position of a clip in the job's order: the 1280x720 clips first,
  then the 640x360 ones; within a size the photographs in the order of
  `tests/parity/enc-corpus.txt`, and per photograph the motions pan, zoom, noise, cut, slide. So
  indices 0 to 9 are 1280x720 and the pinned `pan` clip is index 10. The order is fixed by the
  corpus list and the script (`tests/parity/enc-quality.sh`, `ENCQ_HALF`). The clips of even
  index and those of odd index are the two halves, 25 clips each with 5 per motion and 5 at
  1280x720; a photograph appears in both halves (3 and 2 of its clips), so the halves split
  clips, not photographs. A measured bound is tuned on the even half and reported on both
  (step 5b). The CI shards (`ENCQ_SHARD`) split by line of the run list (the clips after
  `ENCQ_HALF`), not by clip index, so a half run is split as evenly as a whole one.
- **Measure.** Each frame as the `quality` job does a still (`docs/parity.md` "Encoder
  quality"): BT.601 full range, encode, decode by dav1d, back to RGB, SSIMULACRA2 against the
  source frame. Per bit depth over all frames at the default quality: the minimum at least 60,
  the 1st percentile (nearest rank) at least 70. Reported: the mean, the largest drop of score
  from one frame to the next, and the bytes. When a floor fails, the job also scores the failing
  clips at `key_interval` 1; a clip whose all-intra coding fails the same floor is a content
  error to fix in the clip, not an encoder failure.
- **Fast at quality 75 on natural clips (from 2026-12-19).** The synthetic clips above are 30
  frames at `Speed::Default`. The same floors are also checked at `Speed::Fast`, quality 75, on
  the three natural clips of `tests/parity/ext-clips.txt` (the first 60 frames each, 1920x1080
  10-bit 30 fps, `key_interval` 60), by the gate mode of the baseline job
  (`docs/benchmarks.md`, External encoders), one dispatch per clip; it is dispatched, not run
  on each push. A clip has 60 frames, so its 1st percentile (nearest rank) is its minimum: each
  clip's minimum must be at least 70, stricter than the synthetic gate's 15th-lowest of 1,500.
- **Compression goal (not a gate).** At the same mean SSIMULACRA2 (bytes interpolated over
  `quality` 55, 70 and 85), the median clip at most 0.5x the bytes of the same clip coded with
  `key_interval` 1 after step 6, at most 0.4x after step 11; `aomenc --good --cpu-used=6
  --lag-in-frames=0 --end-usage=q` (low delay, the same shape) and with its default look-ahead,
  reported beside it as information. These two numbers are first guesses, revised once after the
  first measurement, as `docs/encoder.md` did for the intra speed target. The sweep, the
  `key_interval` 1 coding and `aomenc` run only when the dispatch asks for them (an input of the
  job), not on every run (risk 14).

A PR that changes an encoder decision runs the job by dispatch and puts its numbers in the PR.

**Dolby Vision / HLG copies (required for `Fast`, from 2026-12-25).** A PR that changes a `Fast`
decision is also checked on the five Dolby Vision 8.4 (HLG, 10-bit) copies of the `dv-gate` stage
of [vidcopy-rs](https://github.com/dobbo-ca/vidcopy-rs) (`dv84`, `dv84_60`, `dv84_360`,
`dv84_h1`, `dv84_b`; quality 75), built against the PR's revision. The synthetic clips above
and the natural clips below did not show this failure. Each copy's 1st percentile must be at
least 70 and fall by no more than 1.0 against the encoder revision vidcopy's main branch pins.
The stage stops at its first failure, so a failing run does not measure the later copies.

The measurement that set the check (vidcopy-rs runs 51807855383 and 51813376262), bytes / 1st
percentile / mean. a0a1bdb is all the levers of "`Fast` levers" below; "now" keeps two of them:

| copy | 684dd20 (base) | a0a1bdb | now |
|---|---|---|---|
| `dv84` | 119262 / 71.81 / 75.63 | 124040 / 69.25 / 73.64 | 120571 / 71.16 / 74.99 |
| `dv84_60` | 63630 / 71.31 / 75.37 | 64509 / 69.64 / 72.45 | 63927 / 71.61 / 74.99 |
| `dv84_360` | 229743 / 73.00 / 76.82 | 251575 / 73.38 / 76.78 | 232295 / 73.07 / 76.53 |
| `dv84_h1` | 126803 / 72.35 / 77.43 | 126955 / 70.25 / 74.38 | 123242 / 72.01 / 76.20 |
| `dv84_b` | 271360 / 72.71 / 77.03 | 282826 / 72.91 / 76.14 | 272326 / 73.14 / 76.82 |

No single lever explains the failure: all 128 on/off sets of the seven levers of the `Fast`
changes since 684dd20 (the six below and `Prune::TWOREFS`) were measured, and no set of 3 or
fewer switched off keeps every fall within 1.0. The copies are small `testsrc2` clips and the
same content as SDR was not measured, so HLG is not shown to be the cause.

**Cumulative check (from step 6b).** Each step's PR also checks the quality against step 5c, in
two parts. The fixed-quality check against step 5c (main 903a071; all clips, minimum / 1st
percentile: 8-bit 77.01 / 78.17, 10-bit 79.48 / 80.32) is the trigger: when the total drop at
either bit depth is more than 1.0, the step is not merged on it. Then a matched-bytes comparison
per motion set decides. The clips are coded again at higher qualities (a ci.yml dispatch with
`video_prune` `<spec>@<quality>`, comma separated, for example `409@87` to `409@91`), the
minimum and the 1st percentile of each set are interpolated linearly in log bytes to the bytes
of the base for that set, and the step passes if no set is below step 5c (or the last merged
step) at matched bytes. Caveats: the 1st percentile of a set at the default quality, from an
even and an odd run, is a lower bound (the lower of the two); and where the bytes change a lot
from one quality to the next, the values are linear estimates over a wide step. First use: step
7 (PR #163). At the default quality its 10-bit minimum was 77.64 (the noise set, coded with 62%
fewer bytes); at matched bytes every set was above step 5c and step 6b/T2.

**The `Fast` cumulative base (fixed 2026-12-20).** Step 5c was measured at `Default`. `Fast`
trades quality for time, so a `Fast` change is not judged against it: at matched bytes `Fast`
was already below step 5c on most slide halves and the 10-bit zoom set before step 10 (k). A
change that acts at `Fast` runs the same two-part check against `Fast` with `Prune::DEFAULT`
129977 (the default just before step 10 (k); ci.yml run 50601475676, `video_speed=fast`, 129977
at 82 to 90). At 85, all clips, minimum / 1st percentile: 8-bit 75.68 / 76.03 (10,386,024
bytes), 10-bit 77.21 / 77.61 (12,675,943 bytes). The trigger and the per-set comparison are those
above, with this base in place of step 5c.

**Compound lists shared across trials (2026-12-25, exact).** With `Prune::REUSE`, a list (a
reference and a vector) off the whole-sample grid that a compound trial and another trial both
predict is predicted once, before the rounding, and rounded for each. At most 8 lists of 6144
samples per tile (192 KiB), charged to `Limits`. The samples are the same.

**`Fast` levers (2026-12-25).** At `Speed::Fast`, inter frames only; key frames and the other
speeds keep their bytes:
- no `PARTITION_NONE` at 64x64 and 32x32 where the previous frame's blocks there were at most a
  quarter of the side (so `Fast` keeps that frame's map, 1 byte per 32x32 cell, charged to the
  stream);
- the residual trial of 1 key, not 2 (`Prune::MODEL`).

Four more levers were in a0a1bdb and are off again, because the Dolby Vision / HLG copies of 6.1
fell below their floor: the integer motion search without the full window, its SAD on every
other row, `new_refs` 2, and the CDEF strength from the qindex (libaom
`av1_pick_cdef_from_qp`). Without them the bench clip takes 35.76 to 36.06 minutes per minute at
1 thread and 10.38 to 10.53 at 4 (arm64 Neoverse-N2; a0a1bdb 25.35 to 25.77 and 7.22), with
3,081,544 bytes (a0a1bdb 3,050,372, +1.0%) (enc-bench runs 51814419274, 51815332898 and
51815336183; a0a1bdb 51814415801, 51815326068 and 51815329496).

With the two levers left, the natural clips at `Fast` quality 75 (enc-bench run 51817473350,
arm64, against the same dfbb9c6 figures and method as the table below) need +1.3%
(pedestrian-area), +0.1% (riverbed) and +2.0% (skater227) bytes at the same mean score, and
their minima are 71.89, 76.98 and 78.12. The synthetic clips at `Fast` quality 85 (ci.yml run
51817470502) have minimum / 1st percentile 75.48 / 75.99 with 10,025,251 bytes at 8 bit and
77.00 / 77.28 with 12,212,947 bytes at 10 bit; both are within 1.0 of the `Fast` cumulative
base of 6.1.

The rest of this paragraph measured a0a1bdb, with all six levers.

Measured against `Fast` at 9bcfa73, quality 85 (enc-bench runs 51780969522, 51769799693,
51769803305 and 51769806734; ci.yml dispatches 51782320056 and 51782323303):
- Bench clip, minutes per minute at 1 / 4 threads, arm64 Neoverse-N2: 42.88 / 12.13 to
  25.57 / 7.36 (targets 15 / 5, not reached); bytes -3.9%.
- Bytes at the same mean score: natural clips (10-bit) pedestrian-area +5.0%, riverbed 0.0%,
  skater227 +5.0%; synthetic clips 8-bit +2.7%, 10-bit +2.0%.
- Worst fall of a clip's minimum score at the same quality: 0.45 (8-bit synthetic); floors 60
  and 70 pass.

`Fast` on the natural clips at quality 75, the check of 6.1, against dfbb9c6 (enc-bench runs
51793735407 new and 51793738492 base, arm64; 60 frames, so the minimum is the 1st percentile).
"Same mean" interpolates the new bytes linearly in log bytes, and the minimum linearly, between
qualities 75 and 76 at the base's mean score:

| clip | base bytes / mean / min | new bytes / mean / min | bytes, same quality | bytes, same mean | min change, same quality / same mean |
|---|---|---|---|---|---|
| pedestrian-area | 1665993 / 73.62 / 71.84 | 1680458 / 73.38 / 71.65 | +0.9% | +3.2% | -0.19 / +0.13 |
| riverbed | 8434010 / 77.30 / 76.99 | 8431073 / 77.24 / 76.89 | 0.0% | +0.3% | -0.10 / -0.05 |
| skater227 | 882416 / 80.87 / 78.19 | 892909 / 80.51 / 77.90 | +1.2% | +4.6% | -0.29 / +0.09 |

It passes: every minimum is at least 70, none falls by more than 1.0, and the bytes at the same
mean score are +2.7% on the mean of the clips and at most +4.6% on one.

Bytes at the same mean score at higher qualities exceed 5% on some clips (runs 51782413389 new;
51769799693, 51769803305 and 51769806734 base). At 83 the new bytes are interpolated between 83
and 85, at 85 and 87 between 85 and 87; at 87 pedestrian-area and skater227 are extrapolated a
little past 87:

| clip | q83 | q85 | q87 |
|---|---|---|---|
| pedestrian-area | +5.4% | +5.0% | +4.1% |
| riverbed | +0.1% | 0.0% | -0.2% |
| skater227 | +5.2% | +5.0% | +4.1% |

### 6.2 Speed targets

The caller's cost targets for one minute of 1080p30 10-bit (1800 frames) at `Speed::Default` on
a GitHub-hosted `ubuntu-24.04` x86_64 runner are 60 minutes at 1 thread and 20 at 4 (interim),
then 15 and 5 (final). The unit is minutes of encode per minute of 1080p30 10-bit video, the
form of the hevc-rs encoder's speed targets (its `docs/encoder.md` section 11), so the two
encoders compare on one table. Per frame, key frames included, N minutes is N x 60 / 1800 s:

| Target (min per min of video) | 1 thread | 4 threads |
|---|---|---|
| Interim | 60 (2.0 s per frame) | 20 (0.67 s per frame) |
| Final | 15 (0.5 s per frame) | 5 (0.17 s per frame) |
| Stretch (not a gate) | 10 (0.33 s per frame) | 3 (0.1 s per frame) |

The stretch row is the hevc-rs encoder's final target, reported against, never gated.

Reference CPUs (step 5b). A hosted runner's CPU model moves the bench numbers by up to 30%, so
target progress is reported on one CPU per architecture only, the most common models seen on
the runners: x86_64 Intel Xeon 6975P-C (`ubuntu-24.04`) and arm64 Neoverse-N2
(`ubuntu-24.04-arm`). The bench summary prints the runner's CPU model and whether it is the
reference CPU; a run on another model is information only. On them, step 5 measured 341.56 and
163.57 minutes per minute at 1 and 4 threads (x86_64) and 467.84 and 152.54 (arm64), with 7.2 s
per key frame and 11.5 s per inter frame (x86_64, 1 thread). A comparison between two builds
(an ablation) runs every variant in one job (step 5b), never across dispatches.

For scale (inference): the latest key frame figure, 49.02 s for a 12 MP 8-bit frame at 1 thread
(`docs/encoder-plan.md:833`), is about 8.5 s for a 1080p frame by area. A key frame every 2 s
adds about 0.14 s per frame on average, so the interim target needs inter frames about 4.5 times
cheaper per sample than key frames are today, and the final target about 23 times (the figure
is 8-bit; 10-bit is not measured). That is why the early exits of 4.6 and the pre-pass of 4.5
are in the first steps rather than in tuning.

Measured by a `video` mode of `enc-bench.yml` (`tests/parity/bench.sh enc` with
`examples/encbench.rs`) from step 4: a 2 s clip (1 key and 59 inter frames) of 1920x1080 10-bit
4:2:0, a pan with noise over a cached 16-bit photograph, at 1 and 4 threads, on `ubuntu-24.04` and
`ubuntu-24.04-arm`, the runner CPU recorded. Reported: minutes of encode per minute of 1080p30
10-bit video (encode time over the clip's duration) at 1 and 4 threads, as in the table above,
then seconds per key frame and per inter frame, with the bytes, and the bytes of the same clip at
one tile (section 4.9). Not a failing check, as the intra bench; the PRs of steps 4 to 11 carry its
numbers. If `Default` misses the interim target at step 11, the order is that of
`docs/encoder.md` "Priorities": SIMD and search shortcuts that keep the floors first, then the
target moves to the measured number with the gap reported.

## 7. Risks and open questions

Each has the default this plan takes until the evidence says otherwise.

1. **Low delay costs bytes against a hierarchical GOP.** Default: low delay (section 2.1); the
   quality job reports `aomenc` in both shapes, which sizes the gap before anyone pays for hidden
   frames and the decoder model.
2. **A bug shared by encoder and decoder** (MV clamping at edges, candidate lists, deblocking of
   inter blocks) passes the round trip through av1-rs. Default: the oracle's two external decoders
   are the check, and the stress streams of step 3 aim at the edges.
3. **No real camera content in the gate.** Synthetic motion has no motion blur, rolling shutter,
   occlusion of real depth or sensor noise. Default: the synthetic set gates; a set of camera clips
   with a CC0-1.0 or public-domain licence, pinned by SHA-256 like the photographs, is added when
   one is found, first reported, then gated.
4. **Speed of the sub-pixel search.** It calls the decoder's scalar MC; SIMD MC is step 8 of
   `docs/inter-decode.md`, not done. Default: few sub-pixel candidates (8 per step) and the SATD
   kernel that exists; the decoder's SIMD MC is used when it lands, which is also an encoder gain.
5. **Threads.** Frames form a chain, so 4 tiles at 1080p cap the scaling; 8 threads give little
   more. Default: tiles and filter rows only; a pre-pass of the next frame on another thread (it
   needs only sources) comes if the 4-thread bench misses.
6. **Tiles cost bytes.** Default: `video_tile_layout` (2x2 at 1080p, step T2); the bench reports
   one tile against it, and step 11 changes the rule only if the measured cost is above 1%.
7. **Key frame flicker.** A key frame every 2 s at another qindex can pulse. Default: the key
   offset of 4.7 is set so a key frame's score is within a few points of its neighbours'; the
   largest frame-to-frame drop is reported, not gated (the caller gates its own temporal measure).
8. **Variable frame rate.** After decimation the frame gaps vary; order hints count frames, not
   time, so the scaling of seeds and (step 10) of temporal candidates is approximate. Only bytes
   are affected, never correctness. Default: order hint is the frame count.
9. **Re-encode cost under the cap.** A frame that breaks the cap is coded up to three times.
   Default: accept; a pressure rule (raise the quality step of later frames when the window is
   over half full) only if the bench shows retries matter.
10. **Annex E.** The encoder writes no decoder model and checks only the caller's window. Default:
    conformance to the decoder model stays the caller's check; with one frame per unit and the
    window cap it is expected to hold, to be confirmed by the caller's checker.
11. **`allow_high_precision_mv` and switchable filters off at first.** Default: off until step 10
    measures them. Step 10 measured the filters (c) and kept them on.
12. **Memory estimate (4.11) is an inference.** Default: the ledger peak test of step 2 pins it;
    if 1080p is above about 64 MB the slot plan keeps 3 distinct frames instead of 4.
13. **Error state.** Keeping the state unchanged on error needs the reconstruction and the new
    slots built beside the old ones until commit. Default: accept the one frame of extra memory
    (it is the current frame's planes, already counted).
14. **Quality job time.** The gate run is 1,500 frames per bit depth, 3,000 in all. Estimate
    (inference, from the interim target scaled by area: about 0.22 s per 640x360 frame and 0.9 s
    per 1280x720 frame at 1 thread): about 9 minutes per bit depth, 18 in all, plus decoding and
    scoring. The same frames at `key_interval` 1 cost about 38 minutes per bit depth from the key
    frame figure of 6.2, so a full sweep (3 qualities, both shapes, both bit depths, `aomenc`)
    is about 5 hours, at the job's 300-minute timeout (`.github/workflows/ci.yml:215`). Default: the
    gate run on every dispatch, the sweep only on request (section 6.1); step 4 records the
    measured time, and if the gate run alone passes 60 minutes, the 640x360 set drops to 4
    photographs.

## 8. Left to later steps

- OBMC, local and global warp, wedge and difference-weighted compound, inter-intra,
  distance-weighted compound and dual filters: the decoder has them (`docs/inter-decode.md` steps
  6 and 7); each would follow step 10's rule (kept only if it pays on the quality job).
- Hierarchical GOP: depth 1 (one hidden ALTREF per group of two) is in as an opt-in
  (`Hierarchy`, section 2.1). Next: deeper groups, a finer grain measure,
  scene-cut detection, an Annex E decoder model, and the default switch by its budget
  (section 2.1). `encq` and `encbench` follow the default hierarchy; `encbench`'s ablation
  takes the prefix `flat:` (`Hierarchy::FLAT`, depth 0) for a same-process A/B, and `encq` has no
  depth knob: a depth 0 base is the artifact of an earlier run.
- Profile 1 and 2 inter (4:4:4, 4:2:2, 12-bit): after the decoder lifts `InterFrame` for them.
- Loop restoration, segmentation and delta-q (adaptive quantization), quantizer matrices,
  palette and intra block copy for screen content, 128x128 superblocks, superres and resize.
- Scalability (spatial and temporal layers), several operating points, film grain synthesis.
- Frame-parallel encoding (needs a reference structure with independent frames).
- Rewriting or checking the content of metadata payloads (for example Dolby Vision RPUs carried
  in T.35): the caller's; this crate writes the OBUs as given.
