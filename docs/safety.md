# Safety

`src/lib.rs` has `#![deny(unsafe_code, unsafe_op_in_unsafe_fn, clippy::undocumented_unsafe_blocks)]`.
`unsafe` is allowed in two places only, each with a `// SAFETY:` comment:

1. The load/store helpers, `src/simd/x86.rs` and `src/simd/arm.rs` (`#![allow(unsafe_code)]`).
   Each helper takes an array reference (`&[u16; 16]`, `&mut [u8; 32]`, ...), so the type
   proves that every byte of the load or store is in bounds, and each is a
   `#[target_feature]` fn, so a caller must have the feature too.
2. The dispatch fn of each kernel family (`#[allow(unsafe_code)]` on that fn only). It matches
   on a `simd::Simd` and calls the `#[target_feature]` kernel of that tier. A `Simd` has a
   private field and only `simd::available()` and `simd::best()` make one, after runtime
   detection, so a dispatch fn can only reach a kernel the CPU has.

The kernels themselves are safe `#[target_feature]` fns: inside them the non-pointer
`std::arch` intrinsics are safe calls, and memory is reached only through the helpers above
and safe slice code.

There is no inline assembly and no unsafe threading (docs/threading.md).

## SIMD tiers

`src/simd/mod.rs` detects the tiers once: scalar (always), AVX2 (with FMA, BMI1, BMI2) and
AVX-512 (F, BW, VL, DQ, CD) on x86_64, NEON on aarch64. `AV1_SIMD=scalar|avx2|avx512|neon`
(read once; empty or unset = best) caps the tier; a tier the CPU lacks falls back to the best
one below it, except `avx512`, which panics on a CPU without the AVX-512 tier (for CI under an
emulator). This variable is the only one the crate reads.

The scalar code of every kernel stays and is the oracle: each SIMD kernel must give its output
bit for bit. CI checks this five ways:

- Unit tests per kernel family compare every available tier with scalar on many
  pseudo-random inputs (own xorshift) and on the edge sizes and values.
- `cargo test` runs three times in `test` (best tier, `AV1_SIMD=scalar`, `AV1_SIMD=avx2`) and
  twice natively on an arm64 runner in `arm64` (NEON, scalar). The hosted x86_64 runners do not
  all have AVX-512: the best tier there is AVX-512 or AVX2, whichever the CPU has (the job log
  prints it), so the AVX-512 tier is exercised only on a runner that has it. A job on a runner
  without it gets a "No AVX-512" warning annotation: such a run of the required check, and of
  the `tiers` gate, passes without the AVX-512 tier having run natively; `avx512-sde` (below)
  runs its unit tests in every run of `ci.yml`.
- SIMD tiers in CI: scalar, AVX2 (x86_64) and NEON (aarch64) natively; the AVX-512 tier under
  Intel SDE (job `avx512-sde`: the unit tests on `-spr` with `AV1_SIMD=avx512`, which fails on a
  CPU without AVX-512), and natively when the hosted runner has AVX-512.
- The parity gate decodes the corpus with the best tier against dav1d and aomdec, and with the
  scalar and AVX2 tiers against the best tier (gate `tiers`); parity-arm64 runs the same gate
  natively on aarch64 (NEON against dav1d and aomdec, scalar against NEON).
- A cross-tier fuzz target per kernel family (docs/fuzzing.md).

### Layout of a kernel family

- `src/simd/<family>/mod.rs`: the dispatch fn(s), `pub(crate) fn <kernel>(simd: Simd, ...)`,
  with the bounds checks in safe code before the match, and the cross-tier tests.
- `src/simd/<family>/{avx2,neon}.rs`: the kernels, no `unsafe`. A family has an `avx512.rs`
  only where wider vectors win (cdef, lf, ftx); otherwise the Avx512 tier runs the AVX2 kernels.
- The scalar oracle stays where it was (`src/cdef.rs`, `src/transform.rs`, ...); the scalar
  arm of the dispatch calls it.

Production code passes `simd::best()`; tests loop over `simd::available()`.

### Kernel families

| Family | Oracle | Kernels | Tiers |
|---|---|---|---|
| `lf` | `lf::sample_filter` | One run of samples along an edge (7.14.6): masks, narrow filter, 6/8/16 wide filters, vertical and horizontal, 8/10/12-bit; lanes along the edge; horizontal edges load the rows across the edge, vertical edges load 8 or 16 samples per lane and transpose them in registers (`filter_v`), and a run that does not fit those loads has the samples across it gathered into a 14-row buffer in safe code | AVX2 (16 lanes), NEON (8 lanes); AVX-512 runs the AVX2 kernel for vertical edges and for horizontal runs of at most 16 samples |
| `grain` | `grain::blend_luma_row`, `grain::blend_chroma_row` | `blend_luma`, `blend_chroma`: the film grain noise blend of one row (scaling lookup, `round2( scale * noise, ScalingShift )`, clip, chroma merge and chroma scaling from luma), 8/10/12-bit, all subsamplings. The scale is looked up in `grain::scale_table` (`scale_lut` at every sample value), so the high bit depth interpolation is exact by construction; the x86 helper `gather256_i32` masks every index to the 4096-entry table before the gather. The grain template generation (auto-regression) and the stripe building stay scalar (once per frame, and a copy) | AVX2 (8 lanes), NEON (4 lanes); AVX-512 runs the AVX2 kernel |
| `lr` | `lr::wiener_filter`, `lr::self_guided_filter` | `wiener`, `self_guided`: loop restoration of one block of at most 64 x 64 samples inside one stripe, from the source window that `lr::source_window` gathers (stripe edge rules unchanged): the Wiener filter and the self guided filter (box sums r = 1 and r = 2, the a/b computation, the weighted combination). The arithmetic is in 32-bit lanes; the module doc gives the bounds that make it exact. Blocks narrower than one vector use the oracle | AVX2 (8 x i32), NEON (4 x i32); AVX-512 runs the AVX2 kernel |
| `cdef` | `cdef::cdef_direction`, `cdef::cdef_filter` | `direction` (7.15.2, one 8x8 luma block), `filter` (7.15.3, one 8x8, 4x4, 4x8 or 8x4 block), 8/10/12-bit. The filter copies the block and a 2-sample border into a padded 16-bit block with the sentinel `0x8000` for unavailable taps (dav1d's design, see NOTICE), so the kernel has no per-tap check. The dispatch takes the oracle for a block whose premises do not hold (block not fully inside `MiRows` x `MiCols`, a sample of 4096 or more, strengths above 255, a plane too short); decoded frames always meet them (`MiRows` and `MiCols` are even, samples fit the bit depth) | AVX2 (16 lanes), NEON (8 lanes); AVX-512 (`filter`, 32 lanes, blocks of at least 32 samples; `direction` and 4x4 blocks run the AVX2 kernels) |
| `ipred` | `src/predict.rs` | Paeth; Smooth, Smooth_V, Smooth_H; directional zone 1 without upsampling; directional zones 2, 3 and upsampled zone 1 (`dr_runs`: rows and columns of one weight, safe code the compiler vectorizes, built with AVX2 on x86_64); intra edge filter; palette (rows of 8); CFL alpha step | AVX2 (8 x i32), NEON (4 x i32); AVX-512 runs the AVX2 kernels |
| `itx` | `transform::inverse_transform_add` | 2D inverse transform + add/clip into the samples: DCT 4..64, ADST 4/8/16, identity 4..32, flips, rect scaling, row/column shifts and clamps | AVX2 (8 x i32), NEON (4 x i32); AVX-512 runs the AVX2 kernel (the 16-lane kernel was dropped, see below) |
| `ftx` | `enc::fdct::forward` | 2D forward transform of the encoder: DCT 4..64, ADST 4/8/16, identity 4..32, FLIPADST 4..16 as the ADST of the residual mirrored in safe code before any tier runs, every size (square, 2:1, 4:1), 8/10/12-bit residuals; column pass on 8 (AVX-512: 16) columns, row pass on 8 (16) coded rows, the scale shared with the oracle (`fdct::finish`) | AVX2 (8 x i32), AVX-512 (16 x i32, blocks with both sides >= 16; narrower blocks run the AVX2 kernel); NEON (4 x i32, every plan) |
| `satd` | `enc::rdo::satd` | `satd` and `satd_pred` (the same on the source minus a prediction, subtracted inside the kernel): SATD of the encoder's mode ranking: the 2D Hadamard of each 8x8 tile (4x4 when a side is 4) of an `i32` residual, summed in absolute value; 16-bit lanes, in-register transpose; AVX2 2 tiles (8x8) or 4 tiles (4x4) per vector, NEON 1 tile (8x8) or 2 tiles (4x4) | AVX2 (16 x i16), NEON (8 x i16), both for bit depth <= 10 and blocks of at most 64 x 64 whose sides are multiples of the tile (anything else runs the oracle); AVX-512 runs the AVX2 kernel (tiles too small) |
| `mc` | `mc::block_inter_prediction::<true>` | `prep`: the encoder's translational prediction (7.11.3.4) without scaling, the horizontal 8-tap pass into a 16-bit intermediate and the vertical pass to `i32`, every filter and phase (the 4-tap rows too), 8 and 10 bit, non-compound and compound rounding; strips of 8 columns, the last 8 intermediate rows in registers; a whole-sample position skips its pass (a copy and shift for both); `InterRound1` 0 gives the unrounded prediction that trials of one block share. The decoder's instance (`<false>`) does not use it | AVX2 (8 x i32 from pairs of i16 by `vpmaddwd`), NEON (2 x 4 x i32 by `vmlal_n_s16`); widths 4 and 8 to 64 by 8, heights 4 to 64, blocks whose 8-tap window is inside the plane (anything else runs the oracle); AVX-512 runs the AVX2 kernel |
| `quant` | `enc::quantize::quantize`, `recon::Dequant::coef` | `quantize`: the dead-zone quantizer of one transform block (levels in raster order, `eob` from the dead-zone mask); `dequant`: `Dequant::coef` over the coded region of a block (flat quantizer matrix) into the transposed `dq` layout. The dispatch takes the oracle for what the arithmetic below does not cover | AVX2 (8 x i32); AVX-512 runs the AVX2 kernels; NEON `quantize` (4 x i32, scan length a multiple of 4); `dequant` scalar on aarch64 |
| `entropy` | `symbol::search`, `symbol::adapt_cdf` | `adapt_cdf`: the CDF update of `read_symbol` for 5 to 16 symbols (`read_cdf` adapts rows of up to 4 symbols inline), after the scalar `symbol::search` (`decode_symbol`) | AVX2, NEON; AVX-512 runs the AVX2 kernel (at most 16 lanes of `u16`, nothing for wider vectors to do) |

Tiers not written:

- `grain` AVX-512: the 8-lane gather of the scale bounds the loop, and a 16-lane gather is not
  faster per sample.
- `lr` AVX-512: a block row is at most 64 samples, so 16-lane vectors would save at most half of
  the vector ops while the fixed per-block work (window gather, the stack buffers) stays; it is
  worth writing only if the bench shows loop restoration still high in the profile after AVX2.

`ipred` notes:

- Every SIMD tier also predicts V_PRED and H_PRED (pAngle 90 and 180) as row copies and fills
  instead of the per-sample directional loop, and computes the CFL luma average once per
  sample (the oracle computes it twice) before the alpha kernel. Same arithmetic, so the same
  output.
- Directional zones 2 and 3 and upsampled edges run as rows of `AboveRow` and columns of
  `LeftCol`: the weight is the same along each, and the source advances by one sample (two when
  upsampled), so no gather is needed. It is one safe function (`dr_runs`) for every SIMD tier;
  AVX2 calls it from a `target_feature` wrapper.
- Not written, so the scalar oracle runs on that tier: DC (DC_TOP / LEFT / 128 included: one
  sum and a `fill` per row, already memset speed), the upsample itself,
  recursive filter intra (7-tap dependent cells; not in the profile).
- AVX-512: not written; the Avx512 tier runs the AVX2 kernels. Rows are 4 to 64 samples and
  most intra blocks are 4 to 16 wide, so 16-lane vectors would only help the widest blocks.
- Code written for this crate; dav1d's ipred was not ported.

`itx` notes: all tiers use `i32` lanes for 8, 10 and 12 bit. At 8 and 10 bit every rotation sum
fits `i32` (the dequantizer clamp bounds the inputs); at 12 bit each rotation splits its inputs
into `hi * 4096 + lo` so the wrapped result equals the scalar `i64` result (`src/simd/itx/mod.rs`
has the bounds). The lossless Walsh-Hadamard transform stays scalar on every tier (lossless 4x4
blocks only). The DC-only DCT_DCT fast path (`transform::dc_only`, used by `recon`) is scalar
and tier-independent. The 1D transforms of all tiers come from one macro (`itx_kernels!`) over
per-tier vector primitives, written from the spec code (not ported from dav1d).

`ftx` notes: the forward transform is `i32` throughout (the residual enters as `r << (18 - log2H)`,
one `Round2` by `log2W - 1` between the passes, one scale at the end), and every rotation is
computed exactly: the scalar tier takes the `i64` product and narrows with `as i32`, the AVX2
kernel splits each input into `hi * 4096 + lo` like `itx` at 12 bit, so the wrapped result is
equal for every `i32` input. Hadamard steps are wrapping adds on both tiers. The scale and clamp
of each output (`fdct::finish`) are shared code. The tiers are therefore bit-identical, and so is
the encoder output on every CPU; against the exactly rounded transform the value is within 1
(analytical worst case 0.032 of an output unit, `src/enc/fdct.rs` has the bounds and the test
`forward_close_to_reference` checks it on every tier). `ftx::forward` checks the slice lengths
and the (type, size) pair in safe code (`fdct::plan`) before a kernel runs. The AVX-512
kernel (`ftx/avx512.rs`, 16 lanes) takes blocks with both sides >= 16 and is the same code at
twice the width, so the argument above holds unchanged; narrower blocks run the AVX2 kernel.

`satd` notes: the kernels narrow the `i32` residual to `i16` (AVX2 a saturating pack, NEON
`vmovn_s32`, which truncates), which is exact only for `|r| <= 1023`. The caller guarantees
`|r| < 2^bd` (`load_residual`: source and clipped prediction are both in `[0, 2^bd)`) and the
dispatch takes the oracle for `bd > 10` (the encoder accepts 8 and 10 bit only); it does not look
at the values, so a residual outside the contract gives an unspecified sum, never an
out-of-bounds access. After 5 of the 6 butterfly stages of an 8x8 tile
`|v| <= 1023 * 32 = 32736`; the last stage is `2 * max( |a|, |b| )`, so no lane overflows, and
the integer sums (`i32` lanes, below 2^28 for 64 x 64) equal the oracle's in any order.
`satd::satd` checks the shape and the slice length in safe code before a kernel runs, and
`satd::satd_pred` the shape and the lengths of the source and prediction; it clips the source
and an unclipped prediction to the bit depth, and the encoder refuses source samples above it.

`mc` notes: a sample of at most 10 bits times the largest sum of positive taps (184, the sharp
filter at phase 8) is 188232, and of negative ones 57288, so the horizontal `Round2( , 3 )` is
within `[ -7161, 23529 ]` and the 16-bit intermediate is exact; both passes sum `i32` products
far from overflow, and `Round2` is an add and an arithmetic shift (AVX2) or `vrshr` / `vrshl`
(NEON), the same integers. `simd::mc::prep` checks the step, the rounding, the shape, the window
inside the plane (so the reference clamp never acts) and every read and write in safe code
before a kernel runs; a sample above 10 bits gives an unspecified prediction, never an
out-of-bounds access. The encoder's references are frames of 8 or 10 bits.

`quant` notes:

- `quantize` writes the positions of the scan in raster order, which is the same set as the
  scan order since a scan table is a permutation of `0..len`. A level is nonzero exactly when
  `|c| << shift >= q - offset`, and `eob` comes from that mask. The level is an `f32` division
  truncated toward zero: with the numerator and `q` below 2^24 the rounded quotient cannot
  cross an integer, so it is the floor. The kernel checks `|c| < 2^21` on the whole block and
  the dispatch sends `q >= 2^15` and scan lengths that are not a multiple of 8 or are over
  1024 to the oracle.
- `dequant` is `|quant| * q` in `i32` (the low 32 bits of the product hold the low 24 bits
  `Dequant::coef` keeps), then the shift, the sign and the clamp. The dispatch takes the
  oracle for a quantizer matrix, a negative quantizer, a shift above 2 or a region that does
  not fit `quant` or `dq`, and writes nothing then.
- Both dispatches check every size in safe code before the unsafe call.

- `threads` (speed round S): not a SIMD kernel family. It runs the frame wrapup (loop filter,
  CDEF, superres, loop restoration) in parallel bands (docs/threading.md); no tier is written
  (there is no arithmetic of its own: it calls the scalar filters, or whatever tier their own
  families dispatch to, on bands), and it has no `unsafe`. Its "cross-tier" checks compare
  thread counts instead: the unit tests in `decoder.rs` and the fuzz target `simd_threads`.

- `coefhot` (speed round S): not a SIMD kernel family. Scalar, safe-code changes to the
  coefficient path (`src/coef.rs`, `src/recon.rs`) with the same arithmetic and the same symbol
  reads: `Quant[ ]` and the padded levels stay all zero between transform blocks (the levels are
  cleared as the sign loop reads them, `Quant[ ]` over the coded region after the
  reconstruction) instead of being cleared whole per block; the coefficient reader tracks the
  coded region, so `recon::reconstruct_region` does not scan `Quant[ ]` again; the context
  offsets, CDF rows and scan bounds are set up once per transform block; the above / left
  context runs are slices; `BlockDecoded` and the loop filter transform sizes are filled by
  rows. No tier and no new kernel boundary, so no fuzz target: the unit tests compare the
  helpers with the spec loops (`coef::tests::context_runs_match_the_spec_loops`,
  `padded_contexts_match_the_oracle`, `recon::tests::tracked_region_matches_the_scan`) and the
  decode parity tests cover the rest.

`entropy` also holds the scalar symbol reader (`src/symbol.rs`, after dav1d's msac: a 64-bit
window, renormalisation by `leading_zeros`, a sequential symbol search that stops at the first
match, the equiprobable `read_bool` for every `L(1)` read) and the padded levels
of the coefficient contexts (`src/coef.rs`); neither has a SIMD tier beyond `adapt_cdf`
(the reader is serial, one symbol at a time). The spec's bit by bit reader stays as
`symbol::oracle` (tests and the `simd_entropy` fuzz target only, which also compare
`decode_symbol` on every tier with scalar on rows of any values).

## Kernels kept and dropped

A kernel stays only when the bench (docs/benchmarks.md) shows that it wins. Kernels and tiers
that were tried and dropped are listed here with their numbers.

| Kernel | Tier | Result |
|---|---|---|
| `grain` blend | AVX2, AVX-512 (runs AVX2) | Kept, not slower than scalar. Only the bench class `grain` has film grain (2 frames, about 17 ms, near the bench's 1 ms resolution). Tier table: scalar 18, avx2 17, avx512 17 ms (main before the change: 18, 17, 18). The gain is below what the bench can resolve. |
| `lr` wiener, self guided | AVX2, AVX-512 (runs AVX2) | Kept. Tier table (bench run 45324834732), scalar / avx2 / avx512 ms: avif8 144 / 115 / 115, avifhi 356 / 276 / 276, allintra 858 / 821 / 818, tiles8 565 / 535 / 535, tiles10 579 / 553 / 555 (main 68e575a before the change: avif8 138 / 131 / 131, avifhi 338 / 308 / 308, allintra 824 / 826 / 825, tiles8 537 / 511 / 552, tiles10 553 / 532 / 537). avx2 / scalar went from 94% to 79% on avif8 and from 91% to 77% on avifhi; the other classes are within the runner noise (dav1d itself ran about 3% slower on this run). NEON is not benched (the bench runs on x86_64 only). |
| `cdef` direction, filter | AVX2, AVX-512 (runs AVX2) | Kept. Tier table (bench run 45331809157), scalar / avx2 / avx512 ms: allintra 837 / 593 / 591, avif8 139 / 83 / 83, avifhi 343 / 231 / 235, tiles8 542 / 233 / 235, tiles10 558 / 235 / 236 (the `lr` bench before the change, scalar / avx2: allintra 858 / 821, avif8 144 / 115, avifhi 356 / 276, tiles8 565 / 535, tiles10 579 / 553). avx2 / scalar went from 96% to 71% on allintra, 80% to 60% on avif8, 78% to 67% on avifhi 95% to 43% on tiles8 and 96% to 42% on tiles10. AVX-512 runs the same kernel and is within the noise of AVX2. NEON is not benched (the bench runs on x86_64 only). |
| `ipred` Paeth, Smooth, zone 1, edge filter, palette, CFL; V/H fills | AVX2, AVX-512 (runs AVX2) | Kept, not slower than scalar; the gain is at the edge of what the bench resolves. Tier table (bench run 45345035593), scalar / avx2 / avx512 ms: allintra 824 / 583 / 584, avif8 138 / 82 / 82, avifhi 340 / 226 / 226, tiles8 538 / 230 / 229, tiles10 554 / 233 / 232 (the `cdef` bench before the change: allintra 837 / 593 / 591, avif8 139 / 83 / 83, avifhi 343 / 231 / 235, tiles8 542 / 233 / 235, tiles10 558 / 235 / 236). avx2 went down 1 to 2% on every class (allintra 593 to 583, avifhi 231 to 226), but the scalar tier, which runs the unchanged oracle, moved by the same amount, so avx2 / scalar stays within 1 point (allintra 71% / 71%, avifhi 67% / 66%). The kernels cover the cheap intra modes; DC and directional zones 2 and 3 ran the oracle at this bench (zones 2 and 3: row below). NEON is not benched (the bench runs on x86_64 only). |
| `ipred` directional zones 2 and 3, upsampled zone 1 (`dr_gather`, since replaced by `dr_runs`) | AVX2, AVX-512 (runs AVX2) | Kept. enc-bench A/B against 8ed6447 at Default, same bytes on every photograph, base / this time (median of 5): EPYC 7763 (Zen 3) 4 threads 1.032; Xeon 6975P (Granite Rapids) 1 thread 1.027 to 1.034, 4 threads 1.019 to 1.028 (four runs). Neoverse N2 / V3 (no kernel) 0.998 to 1.003. |
| `quant` quantize and dequant | AVX2, AVX-512 (runs AVX2) | Kept. enc-bench A/B against 28700c9 at Default, same bytes on every photograph, base / this time (median of 5): EPYC 7763 (Zen 3) 4 threads 1.075; Xeon 6975P (Granite Rapids) 1 thread 1.155 to 1.162, 4 threads 1.125. Neoverse N2 (no kernel) 0.996 to 1.002. |
| `itx` inverse transforms + add/clip; scalar coded-region recon and DC-only path | AVX2 | Kept. Tier table (bench run 45355824675), scalar / avx2 / avx512 ms: allintra 782 / 496 / 497, avif8 130 / 61 / 61, avifhi 317 / 149 / 148, tiles8 518 / 167 / 168, tiles10 530 / 169 / 168 (the `ipred` bench before the change: allintra 824 / 583 / 584, avif8 138 / 82 / 82, avifhi 340 / 226 / 226, tiles8 538 / 230 / 229, tiles10 554 / 233 / 232). The scalar tier (coded region only, no 32 KiB memsets, DC-only path) went down 3 to 6% (allintra 824 to 782, avifhi 340 to 317); avx2 went down 15 to 34% (allintra 583 to 496, avif8 82 to 61, avifhi 226 to 149, tiles8 230 to 167, tiles10 233 to 169). NEON is not benched (the bench runs on x86_64 only). |
| `itx` 16-lane kernel (blocks of at least 16x16) | AVX-512 | Dropped: no measurable win over AVX2. In bench run 45355824675 the AVX-512 tier (16-lane kernel for blocks of at least 16x16, AVX2 kernel for the rest) against AVX2 ms: allintra 497 / 496, avif8 61 / 61, avifhi 148 / 149, tiles8 168 / 167, tiles10 168 / 169. The Avx512 tier now runs the AVX2 kernel. |
| `entropy` CDF adaptation; scalar msac-style reader and padded coefficient levels | AVX2, AVX-512 (runs AVX2) | Kept. Tier table (bench run 45383238337, repeated within 1 ms of run 45379934968), scalar / avx2 / avx512 ms: allintra 719 / 414 / 414, avif8 125 / 55 / 55, avifhi 309 / 138 / 137, tiles8 513 / 153 / 154, tiles10 529 / 154 / 155 (the `threads` bench before the change, run 45371888091: allintra 790 / 499 / 499, avif8 130 / 61 / 61, avifhi 317 / 148 / 147, tiles8 519 / 168 / 167, tiles10 535 / 168 / 168). The scalar tier (new reader and levels, scalar adaptation) went down 1 to 9% (allintra 790 to 719); avx2 went down 7 to 17% (allintra 499 to 414, avif8 61 to 55, avifhi 148 to 138, tiles8 168 to 153, tiles10 168 to 154), avx2 / scalar from 63% to 57% on allintra. The bench does not separate the SIMD adaptation from the reader; AVX-512 runs the AVX2 kernel and is within the noise of it. NEON is not benched (the bench runs on x86_64 only). |
| `alloc` (buffer reuse, no kernel) | none | No SIMD tier: the family is allocation and buffer reuse (docs/limits.md, "Buffer reuse"), safe code only. Kept: needed for the zero-allocation guarantee (`tests/alloc.rs`) and neutral to slightly faster. 1 thread (bench run 45394312617 against the `entropy` bench 45383238337), av1-rs ms: allintra 410 / 414, avif8 55 / 56, avifhi 136 / 137, tiles8 152 / 153, tiles10 155 / 156; 16 threads: allintra 400 / 400, avif8 48 / 47, avifhi 111 / 113, tiles8 36 / 38, tiles10 38 / 38. Tiers scalar / avx2 / avx512 ms: allintra 720 / 409 / 410, avif8 126 / 55 / 55, avifhi 303 / 134 / 135, tiles8 505 / 152 / 152, tiles10 521 / 154 / 154. |
| `wrapup` (scalar loop filter edge setup, fewer whole-frame copies, LR window; no kernel) | none | Kept: small win, neutral elsewhere. Bench run 45431941106 against bench 45425421416 of the unmerged `pipeline` branch (`sp-pipeline-s7r4`; its 1 thread path is main, see the next row), 1 thread, av1-rs ms: avif8 51 / 52, avifhi 125 / 128, tiles8 145 / 145, tiles10 145 / 147, allintra 395 / 393 (noise), all 934 / 941. |
| `pipeline` (row pipelining of single-tile frames, no kernel) | none | Dropped: slower at 16 threads. The tile decode handed each finished 64-row band to filter threads (loop filter, CDEF, superres, loop restoration) through a shadow mode info state and a copy of the samples; CI was green (run 45420263790) and the code is on branch `sp-pipeline-s7r4`. 16 threads, av1-rs ms, two bench runs (45424324975, 45425421416) against the `coefhot` bench 45413270110: allintra 388, 390 / 383, avif8 47, 48 / 45, avifhi 109, 109 / 106, tiles8 35, 35 / 34, tiles10 37, 36 / 36, size 49, 14 / 11 (dav1d within 4%). 1 thread is unchanged (the pipeline needs 2 threads or more). The staged wrapup already runs the filters in parallel, so at 16 threads they are a few ms per frame; the per-band copies on the tile decode's thread cost more than the overlap saves. The serial entropy decode bounds single-tile frames; allintra (78 frames) needs frame parallelism instead. |
| `msac2` sequential symbol search, `read_bool` for every `L(1)` read (scalar, kept); vector symbol search + adaptation in one pass (dav1d `msac_decode_symbol_adapt16`) | AVX2, AVX-512 (runs AVX2), NEON | Scalar search kept; the vector decode kernel dropped: slower than the scalar search followed by the existing `adapt` kernel. Bench run 45456650034 (the first run, 45455554656, was contended: dav1d 1 thread all 501 ms against 357) against main 7d7e98e bench 45437423354, tiers scalar / avx2 / avx512 ms, branch then main: allintra 684 / 413 / 413 and 700 / 393 / 394, avif8 120 / 53 / 53 and 121 / 52 / 52, avifhi 290 / 128 / 130 and 293 / 125 / 124, tiles8 497 / 147 / 148 and 502 / 145 / 146, tiles10 512 / 147 / 149 and 516 / 147 / 147 (dav1d within 1%). The scalar tier went down 1 to 2%; avx2 with the vector decode went up 1 to 5% (allintra 393 to 413). The kernels are in the first commit of the msac2 PR (7a35770); `decode_symbol` now runs `symbol::search` then the `adapt` kernels. The two bench runs of that final version (45461480949, 45462480405) were both contended (dav1d 1 thread all 486 and 371 ms, aomdec allintra 379 and 335 ms against 357 and 306 on main), so they do not resolve it; avx2 ms in the less contended one: allintra 456, avif8 53, avifhi 128, tiles8 161, tiles10 159. It is kept because the search it adds is the one the clean run measured as 1 to 2% faster on the scalar tier, and the adapt kernels are the ones on main. NEON is not benched (the bench runs on x86_64 only); it follows AVX2. |
| `read_cdf<L>` for the coefficient CDFs (array search without bounds checks, dav1d's bool path for 2 symbols, inline branchless scalar adaptation for up to 4 symbols on every tier, the kernel above 4) and the 8-byte refill (scalar, kept) | all tiers (the inline adaptation replaces the AVX2/NEON kernel for 4-symbol rows) | Kept. Bench run 45563030150 (the first run, 45562275349, had a contended v4 column and a contended small-class tier table; its 1-thread and tier numbers agree with this one) against main 4a4b2ca push bench 45556813193, 1 thread av1-rs ms, branch then main: allintra 368 and 385, avif8 49 and 51, avifhi 120 and 122, tiles8 140 and 142, tiles10 141 and 144, q10 36 and 39. Tier table scalar / avx2 ms, branch then main: allintra 663 / 368 and 679 / 385, avif8 118 / 48 and 120 / 51, avifhi 284 / 120 and 291 / 123, tiles8 499 / 140 and 502 / 142, tiles10 516 / 140 and 517 / 143. Default threads allintra 358 and 376. No class is slower; the scalar tier gains 0.2 to 2.4% and avx2 2 to 6%, so the inline adaptation beats the kernel for 4-symbol rows. The two parts were benched together; the refill is a few instructions and was not measured alone. NEON is not benched (the bench runs on x86_64 only); it takes the same inline path. |

## Hostile input

Outside tests, `clippy::unwrap_used`, `clippy::expect_used`, `clippy::panic`, `clippy::todo` and
`clippy::unimplemented` are denied (`src/lib.rs`). A bitstream error is an `Error`, never a panic.
Sizes read from a stream are checked against `Limits` before anything is allocated, and buffers
that scale with the input are charged to the ledger and allocated with `try_reserve_exact`
(docs/limits.md). The fuzz targets are described in docs/fuzzing.md.
