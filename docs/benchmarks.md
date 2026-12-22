# Benchmarks

Information only: there is no speed bar (decoder changes not made for speed follow the
[speed rule](#speed-rule-for-decoder-changes)). `.github/workflows/bench.yml` runs
`tests/parity/bench.sh` in the `bench` image (push to `main` and dispatch). dav1d 1.0.0, aomdec
3.6.0 and av1-rs (`examples/oracle.rs --null`) decode the same frames of each bench class, once
with one thread and once with the default threads (`nproc`). av1-rs runs twice: the default
release build (runtime SIMD dispatch) and a release-binary build
(`-C target-cpu=x86-64-v4`, fat LTO,
`panic=abort`), and a third table times the default build with each SIMD tier forced
(`AV1_SIMD`). The figure is the wall time of the whole class, best of 5. No decoder writes
samples (`--null`, `-o /dev/null`).

## Runners

Both jobs run on GitHub-hosted runners: `bench` on `ubuntu-24.04` (x86_64, 4 vCPU, so "default
threads" is 4) and `bench-arm64` on `ubuntu-24.04-arm` (aarch64, 4 vCPU). The summary's first
line names the CPU model and `nproc`. Hosted runners are shared VMs and noisy: every figure is
the best of 5 runs, and a difference of a few percent between two runs means nothing. A hosted
x86_64 runner does not always have AVX-512; on one without it the v4 build cannot run, so the v4
columns and the avx512 tier show `-`. A dispatch with the input `avx512` stops the x86_64 job at
once on such a runner (dispatch it again) and skips `bench-arm64`. The numbers before the move (the self-hosted runner, 16
threads, AVX-512) are not comparable with these: compare runs on the same runner type only.

`bench-arm64` measures the NEON tier: dav1d 1.0.0 (bookworm's arm64 build, with its NEON asm;
`dav1d C` is the same binary with `--cpumask none`) and av1-rs with `AV1_SIMD=scalar` and with
NEON, with one thread and with the default threads. No aomdec and no v4 build there.

## Baseline on hosted runners

Bench run 45705147876 (dispatch, commit d86861a, the branch that moved CI to hosted runners).
`bench`: AMD EPYC 7763, 4 vCPU, no AVX-512, so this run has no v4 times and no avx512 tier.
Bench run 45709141819 (push to `main`, 523df8b) landed on an Intel Xeon 6975P-C with AVX-512
and has the v4 and avx512 figures in its job summary; they are not copied here.
`bench-arm64`: Neoverse-N2, 4 vCPU.

x86_64, 1 thread:

| class | streams | frames | dav1d ms | aomdec ms | av1-rs ms | av1-rs v4 ms | av1-rs / dav1d | av1-rs / aomdec |
|---|---|---|---|---|---|---|---|---|
| q8 | 5 | 5 | 27 | 49 | 33 | - | 122% | 67% |
| q10 | 5 | 5 | 46 | 94 | 74 | - | 160% | 78% |
| allintra | 2 | 78 | 293 | 570 | 681 | - | 232% | 119% |
| size | 16 | 16 | 52 | 88 | 24 | - | 46% | 27% |
| grain | 2 | 2 | 11 | 22 | 14 | - | 127% | 63% |
| avif8 | 4 | 4 | 45 | 106 | 97 | - | 215% | 91% |
| avifhi | 4 | 4 | 109 | 293 | 256 | - | 234% | 87% |
| tiles8 | 1 | 8 | 76 | 172 | 273 | - | 359% | 158% |
| tiles10 | 1 | 8 | 84 | 213 | 280 | - | 333% | 131% |
| all | | | 743 | 1607 | 1732 | - | 233% | 107% |

x86_64, default threads (4):

| class | streams | frames | dav1d ms | aomdec ms | av1-rs ms | av1-rs v4 ms | av1-rs / dav1d | av1-rs / aomdec |
|---|---|---|---|---|---|---|---|---|
| q8 | 5 | 5 | 35 | 51 | 33 | - | 94% | 64% |
| q10 | 5 | 5 | 57 | 93 | 71 | - | 124% | 76% |
| allintra | 2 | 78 | 170 | 568 | 317 | - | 186% | 55% |
| size | 16 | 16 | 73 | 88 | 30 | - | 41% | 34% |
| grain | 2 | 2 | 14 | 22 | 15 | - | 107% | 68% |
| avif8 | 4 | 4 | 50 | 102 | 88 | - | 176% | 86% |
| avifhi | 4 | 4 | 128 | 292 | 220 | - | 171% | 75% |
| tiles8 | 1 | 8 | 39 | 85 | 133 | - | 341% | 156% |
| tiles10 | 1 | 8 | 46 | 104 | 132 | - | 286% | 126% |
| all | | | 612 | 1405 | 1039 | - | 169% | 73% |

x86_64 SIMD tiers (default build, 1 thread; AVX2 is the best tier on this CPU):

| class | scalar ms | avx2 ms | avx512 ms | avx2 / scalar |
|---|---|---|---|---|
| q8 | 69 | 34 | - | 49% |
| q10 | 172 | 75 | - | 43% |
| allintra | 1243 | 684 | - | 55% |
| size | 84 | 29 | - | 34% |
| grain | 33 | 14 | - | 42% |
| avif8 | 226 | 97 | - | 42% |
| avifhi | 567 | 256 | - | 45% |
| tiles8 | 934 | 273 | - | 29% |
| tiles10 | 963 | 277 | - | 28% |

aarch64 NEON, 1 thread:

| class | dav1d ms | dav1d C ms | av1-rs scalar ms | av1-rs neon ms | neon / scalar | neon / dav1d |
|---|---|---|---|---|---|---|
| q8 | 27 | 38 | 48 | 27 | 56% | 100% |
| q10 | 48 | 78 | 121 | 60 | 49% | 125% |
| allintra | 273 | 356 | 840 | 486 | 57% | 178% |
| size | 56 | 75 | 60 | 28 | 46% | 50% |
| grain | 11 | 16 | 23 | 13 | 56% | 118% |
| avif8 | 48 | 88 | 157 | 80 | 50% | 166% |
| avifhi | 123 | 235 | 381 | 215 | 56% | 174% |
| tiles8 | 82 | 230 | 631 | 235 | 37% | 286% |
| tiles10 | 93 | 243 | 644 | 240 | 37% | 258% |
| all | 761 | 1359 | 2905 | 1384 | 47% | 181% |

aarch64 NEON, default threads (4):

| class | dav1d ms | dav1d C ms | av1-rs scalar ms | av1-rs neon ms | neon / scalar | neon / dav1d |
|---|---|---|---|---|---|---|
| q8 | 30 | 39 | 35 | 27 | 77% | 90% |
| q10 | 54 | 64 | 74 | 50 | 67% | 92% |
| allintra | 137 | 156 | 249 | 155 | 62% | 113% |
| size | 71 | 83 | 40 | 24 | 60% | 33% |
| grain | 13 | 15 | 16 | 12 | 75% | 92% |
| avif8 | 44 | 58 | 94 | 62 | 65% | 140% |
| avifhi | 107 | 178 | 245 | 163 | 66% | 152% |
| tiles8 | 29 | 67 | 170 | 70 | 41% | 241% |
| tiles10 | 33 | 72 | 170 | 70 | 41% | 212% |
| all | 518 | 732 | 1093 | 633 | 57% | 122% |

NEON roughly halves the scalar time (47% over all classes with one thread) and is 1.8x dav1d
with one thread, 1.2x with four. dav1d's own NEON asm saves less here (dav1d / dav1d C 55% with
one thread), so the gap to dav1d with one thread is smaller on aarch64 (1.8x) than on x86_64
with AVX2 (2.3x). `dav1d C` shows that the NEON asm is in use: the same dav1d with
`--cpumask none` is slower in every class.

## The v4 build

`-C target-cpu=x86-64-v4` makes `rustc 1.99.1` enable these target features
(`rustc -C target-cpu=x86-64-v4 --print cfg`): avx, avx2, avx512bw, avx512cd, avx512dq, avx512f,
avx512vl, bmi1, bmi2, cmpxchg16b, f16c, fma, fxsr, lzcnt, movbe, popcnt, sse, sse2, sse3, sse4.1,
sse4.2, ssse3, xsave.

An earlier build also passed `-C target-feature=+false-deps-tzcnt,+false-deps-bls`. Both
names are real LLVM tuning features (`rustc --print target-features` lists them with
`false-deps-lzcnt`, `-popcnt`, `-perm`, `-range`, `-getmant`, `-mulc`, `-mullq`, `-compress`
and `-expand`); `false-deps-lzcnt-tzcnt` is not one. rustc does not know them, so it warns
"unknown and unstable feature specified for `-Ctarget-feature`" and passes them to LLVM, which
accepts them. They work: with them, tzcnt and blsr in a loop get an `xor` of the destination
first (the same as `-C target-cpu=znver5`; `znver4` and plain v4 have none). On this decoder
they changed nothing measurable (v4 builds with and without them on the self-hosted runner used
before the move to hosted runners: the same to within 1 to 2 ms per class and the same 894/898 ms
totals), so the build dropped them and has no
warning. `tests/parity/v4-diag.sh` (workflow `v4-diag`, dispatch only) prints the toolchain's
list and the asm, to recheck on a new rustc.

## Classes

`tests/parity/bench-lib.sh` builds them from the parity corpus:

| Class | Inputs |
|---|---|
| q8 | libaom `av1-1-b8-00-quantizer-{00,16,31,48,63}` (352x288, 8-bit) |
| q10 | libaom `av1-1-b10-00-quantizer-{00,16,31,48,63}` (10-bit) |
| allintra | libaom `av1-1-b8-02-allintra` |
| size | libaom `av1-1-b8-01-size-{196,200,208,226}x{196,200,208,226}` |
| grain | libaom `av1-1-b{8,10}-23-film_grain-50` (film grain on) |
| avif8 | the AV1 items of `fox.profile0.8bpc.yuv420`, `kimono`, `kodim03`, `kodim23` |
| avifhi | the AV1 items of `fox.profile0.10bpc.yuv420`, `fox.profile2.12bpc.yuv444`, `cosmos1650_yuv444_10bpc_p3pq`, `hato.profile0.10bpc.yuv420.no-cdef.no-restoration` |
| tiles8, tiles10 | the fox picture (8-bit, 10-bit) 8 times, every frame a key frame, 4 x 2 tiles, encoded in CI by aomenc (the corpus has no large multi-tile intra stream) |

Each decoder decodes the frames that av1-rs outputs (every frame of a profile 0 stream, the
leading intra frames of a profile 1 or 2 stream).

A/B mode: `gh workflow run bench.yml --ref <branch> -f base=<ref>` (`<ref>` a branch, a tag or
a full commit SHA: `actions/checkout` cannot fetch a short SHA) also builds the default build of
`<ref>` in the same image, beside the branch's. The base must have the same `Cargo.lock` (the
build is offline). Each job then runs once per thread count, so there are four cells: x86_64
(`bench 1t`, `bench 4t`) and arm64 (`bench-arm64 1t`, `bench-arm64 4t`), each on one host, which
builds and times both commits. Each summary puts an A/B time table first: the base and this
commit, one run of each after the other in each of 7 rounds, best of the 7, at the cell's thread
count, the ratio in tenths of a percent. Both builds run on the same machine minutes apart, so
the A/B ratio is the figure for a change of a few percent, where two separate runs differ by
more than the change. Below the class rows, `all` sums every class, `streams (all but AVIF)`
every class but avif8 and avifhi, and `AVIF (avif8 + avifhi)` those two. Both builds decode the
same frames: each IVF stream is first cut to the frames the base decodes, so a base that stops at
an inter frame and a branch that decodes inter frames time the same work.

The 1-thread cells also count the instructions of both builds: `valgrind --tool=callgrind`
(bookworm's valgrind; the summary prints its version) on `av1-oracle --null --threads 1`, one
run per input of the fixed subset `tests/parity/bench-count.txt`: 2 streams each of q8, q10 and
size, the aom copy of allintra, both grain streams, tiles8 and tiles10 (the intra streams), the
8 AVIF files behind avif8 and avifhi, decoded whole by `decode_avif` (the AVIF files), and 20
profile 0 streams with inter frames, picked from the corpus like the AVIF files (the inter
streams, below). Since inter decoding is on, the q8, q10, size and grain streams decode their
inter frames too (one per q8, q10 and size stream, ten per grain stream); the group keeps the
name "intra streams" so that its totals compare with earlier runs, and most of its work is
still intra (allintra, tiles8 and tiles10 are all key frames). The counts run with the default
SIMD dispatch of each arch: avx2 on x86_64, NEON on arm64. callgrind cannot run AVX-512 code,
so on an x86_64 host whose default tier is avx512 the counts run with `AV1_SIMD=avx2`, and the
summary says so. The summary gives:

- a table per class (inputs, base instructions, this, change in % with 3 decimals) with the
  totals of the intra streams, of the AVIF files and of the inter streams;
- per group (intra, avif, inter), the 25 functions whose self instructions changed most
  (`callgrind_annotate` of both builds, joined by function name): base, this, and the change in
  % of the group's base total.

Counts are almost free of runner noise: they show whether a change adds work, where a time
difference of 1% may be the runner. Each IVF input is first cut to the frames the base build
outputs, so a branch that decodes more (inter decoding switched on) is counted on the same
frames. An input that then decodes to a different frame count or error in the two builds (or to
no frame), a count that fails, and a build with no function rows fail the cell. In A/B mode any
failure listed in the summary fails the cell. A 1-thread cell takes the callgrind runs on top of
the bench: the intra streams and AVIF files decode in about 1.3 s natively at 1 thread on x86_64
(the class times above), the inter streams in an estimated 0.5 to 0.7 s (about 100 coded frames,
none larger than 352x288; not yet timed), so at about 50 times native under callgrind the two
builds take about 3 to 6 minutes with valgrind's start per input (20 more inputs), well inside
the 90 minute timeout.

The inter streams (`inter` in `tests/parity/bench-count.txt`), all libaom vectors, with the
frames each decodes (coded / output). The tools are those of the inter tool census of the
parity gate before inter decoding was switched on (the `inter-frames.txt` it kept until
9150c61): "masks" is a wedge or difference weight compound or inter-intra, "OBMC/warp" is OBMC,
local or global warp, each seen in the first inter frame unless said otherwise.

| Input | Frames | Covers |
|---|---|---|
| `av1-1-b8-05-mv` | 4 / 4 | the libaom MV test vector (large motion vectors); masks, OBMC/warp |
| `av1-1-b8-06-mfmv` | 4 / 4 | motion field MVs (`use_ref_frame_mvs`); masks, OBMC/warp |
| `av1-1-b8-22-svc-L1T2` | 8 / 8 | two temporal layers, multi-tile inter frames; masks, OBMC/warp |
| `av1-1-b8-22-svc-L2T2-2` | 16 / 8 | two spatial layers (scaled reference); masks, OBMC/warp |
| `av1-1-b8-24-monochrome` | 10 / 10 | luma only; OBMC/warp, masks from the sixth coded frame |
| `av1-1-b10-24-monochrome` | 10 / 10 | 10-bit, else the same; OBMC/warp in its second inter frame |
| `av1-1-b8-00-quantizer-{16,31,48}` | 2 / 2 each | 352x288; masks, OBMC/warp at three quantizers |
| `av1-1-b10-00-quantizer-{16,31,48}` | 2 / 2 each | the same at 10 bit |
| `av1-1-b8-01-size-{16x16,64x64}` | 2 / 2 each | no mask, OBMC or warp: plain MC on tiny frames |
| `av1-1-b8-01-size-{18x18,34x34,66x66}` | 2 / 2 each | off the 8 pixel grid; OBMC/warp, no masks |
| `av1-1-b8-01-size-{200x226,226x200}` | 2 / 2 each | masks, OBMC/warp, non-square |
| `av1-1-b8-03-sizeup` (`dtd/8-bit/resize/`) | 22 / 20 | scaled references; masks, OBMC/warp |

All are profile 0 and 8-bit unless said so; the corpus has the `.md5` of each but the last
(dav1d-test-data's IVF copy of a libaom `.mkv` vector, checked against dav1d and aomdec).

The result is the job summary of the `bench` run (`summary.md`). A command that exits non-zero
is listed in the summary as a warning, and the times of that run mean nothing. The table of the
latest run on `main` is the record; the speed PRs copy theirs into the PR description.

## Speed rule for decoder changes

Decoder changes that keep the output and are not made for speed (moved or shared code, or inter
decoding switched on). Instruction counts decide, times are a check; all of it holds on the
final head with the parity jobs green.

Counts (callgrind, 1 thread, the fixed subset, in the A/B mode of bench.yml): the three class
totals, intra streams, AVIF photo files and inter streams, are each at most +0.1% against the
base, on x86_64 and arm64; a cell that failed is not a pass; above +0.1%, the per-function table
shows where the work is; an `#[inline(always)]` needs a count that shows the need. A decoder
function that new code (the encoder, or the inter path) also calls on a hot path gets one
instance per caller: a const generic parameter on it and on the functions it calls that were
inlined when the old caller was the only one, so each instance is compiled as before; forced
inlining level by level is not used for this.

Times: all streams together below +1% in every cell, and AVIF on arm64 below +1% at 1 and 4
threads; an arm64 AVIF cell at or above +1% runs once more, and if it is there again the change
does not merge before a review of the per-function counts. x86_64 AVIF times are information
only.

## Profile

`.github/workflows/profile.yml` (dispatch only, input `simd` sets `AV1_SIMD`) runs
`tests/parity/profile.sh` on the same classes with one thread: an oracle built with line tables
and frame pointers under `perf record` (in a `--privileged` container, because a BuildKit RUN
cannot open perf events), or under callgrind when perf cannot record. The job summary lists the
self time by source file per class; the artifact has the per-symbol and per-line reports. Never
profile on a workstation: CI only. dav1d (bookworm's build, its asm on, symbols from
`libdav1d6-dbgsym`) is profiled on the same frames with one thread: the "dav1d, all" list in the
summary and `all.dav1d.symbol.txt`.

The job summary starts with the runner's CPU model and AVX-512 subsets. With `simd=avx512`
the job stops before the image build on a runner without AVX-512; dispatch it again.

The input `arch` (`x86_64`, the default, or `arm64`) picks the runner (`ubuntu-24.04` or
`ubuntu-24.04-arm`, as `enc-bench.yml` does); each arch has its own concurrency group, so the
two dispatches run side by side, and reads the layers `bench.yml` exports for it (only x86_64
exports its own, since the Actions cache is full). After the decoders and the photo encoder,
the job profiles the video encoder (docs/inter-encoder.md step 5c): the clip of the video bench
(below, built in the container from the first `enc/16` photograph, which the image holds) coded
by `encbench video <clip> 1 default`, built with line tables and frame pointers and
`--features fuzzing,unstable-video` (one encode at `Prune::DEFAULT`, no one-tile pass), under
`perf record -F 199 -g`, then a DWARF record of its first 300 s. The reports are `video.*`
with the sorts of `enc.*`, and two more, in the summary too: `video.groups.txt`, the self time
in the groups of step 5c (`src/mc.rs` with `src/simd/mc`; `src/enc/motion.rs`; `src/enc/rdo.rs`
with `src/simd/satd`; `src/simd/ftx` with `src/enc/fdct.rs`; `src/simd/quant` with
`src/enc/quantize.rs`; the rest), where a sample counts by its source file when that is the
crate's own and else (an inlined library helper, glibc) by the module of the function it
landed in; and `video.intra.txt`, the share of the inter frames' samples in the intra search,
from the DWARF record, whose inlined frames name it (the frame-pointer record cannot, since
the intra search inlines, or may, into `code_block`).

### The SIMD kernels before the AVX-512 kernels

Profile run 45889645675 (`simd=avx512`, main e0275cf plus the CPU line), AMD EPYC 9V45 (Zen 5,
4 vCPU, AVX-512 F, BW, VL, DQ, CD, VBMI, VBMI2, VNNI, IFMA, BITALG, VPOPCNTDQ, BF16). The
AVX-512 tier then ran the AVX2 kernels. Self time over all classes, inlining off
(`all.noinline.symbol.txt`), one thread:

| kernel family | AVX2 symbols | share |
|---|---|---|
| itx | `inverse_transform_add` 5.5%, `transform_1d` 4.0% (N = 8: 1.8%, 16: 1.4%, 32: 0.6%, 64: 0.2%) | 9.5% |
| cdef | `filter` 4.8%, `dir_costs` 0.7% | 5.5% |
| lf | `filter` | 1.8% |
| lr | `box_pass` 1.0%, `weigh` 0.2% (and `wiener`, 1.3% in avifhi) | 1.2% |
| ipred | `smooth` 0.8%, `cfl` 0.4%, `filter_edge` 0.2% | 1.4% |
| entropy | `adapt` | 0.5% |

The rest is scalar: coefficient and symbol decoding (`coeffs` 27%, `transform_block` 17%,
`read_levels`, `read_symbol`), the CDEF and loop filter drivers (`cdef::filter` 4.5%,
`lf::filter_run`, `lf::edge_params`) and `memmove`/`memset`. By class, CDEF is the largest
kernel in tiles8 (9% + 8% for its driver) and q10; itx in allintra (9%) and avifhi; the loop
filter is 4% in avifhi and tiles8.

## AVX-512 kernels

Each candidate was benched on its branch (`bench` dispatch with `avx512`): the SIMD tiers table
times the same build with `AV1_SIMD=avx2` and with the AVX-512 tier in one run on one machine.
The figure is the sum of the nine classes, one thread; a kernel stays only if it is faster in
every run. No run showed a class that got slower with the AVX-512 tier (no sign of a
frequency drop on these CPUs).

| kernel | change | runs: CPU, avx2 ms, avx512 ms, avx512 / avx2 | result |
|---|---|---|---|
| cdef `filter` | 32 samples per vector (8x8, 8x4, 4x8 blocks), AVX-512 BW | 45895171894: Xeon Platinum 8573C, 1618, 1584, 97.9%; 45898261819: Xeon 6975P-C, 1274, 1263, 99.1% | kept |
| lf `filter` | 32 samples along the edge per vector for runs longer than 16, mask registers, AVX-512 BW | 45895175485: AMD EPYC 9V74, 1366, 1358, 99.4%; 45896617239: Xeon Platinum 8573C, 1753, 1742, 99.4%; 45898056586: Xeon 6975P-C, 1271, 1259, 99.1% | kept: the gain is in avifhi, tiles8 and tiles10 (2% to 3% there) |
| itx | `itx_kernels!` on 16 `i32` lanes for blocks at least 16 wide, AVX-512 F (commit f13d71f) | 45892560939: Xeon 6975P-C, 1266, 1267, 100% | dropped: most of the itx time is in blocks up to 8 wide (`transform_1d::<_, 8>`), which 16 lanes cannot fill |
| lr Wiener, self guided | 16 `i32` lanes for blocks at least 16 wide, AVX-512 F (commit 993c03a) | 45896614027: AMD EPYC 9V45, 1077, 1076, 100% | dropped: 1.2% of the time, below what a bench can show |

Not tried (each below 1% of the time in the profile): ipred `smooth`, `cfl`, `filter_edge`,
cdef `dir_costs`, entropy `adapt`.

## Speed work of 2026-11-27 (entropy, coefficients and the filter drivers)

Profile run 45968771362 (main 427b329 plus the dav1d profile, Intel Xeon 6975P-C, one thread, all
classes): av1-rs and dav1d on the same frames. Self time, av1-rs with inlining off
(`all.noinline.symbol.txt`) against dav1d (`all.dav1d.symbol.txt`; dav1d takes about 0.43 of
the av1-rs time):

| av1-rs | share | dav1d | share |
|---|---|---|---|
| `TileDecoder::coeffs` | 26.4% | `decode_coefs` (two copies) | 15.5% |
| `TileDecoder::transform_block` (intra edges, prediction, dequant inlined) | 14.9% | `msac_decode_symbol_adapt4` with its renorm labels | 19.7% |
| `simd::cdef::filter` (the driver) | 5.6% | `recon_b_intra` (8 and 16 bpc) | 6.1% |
| `itx::avx2::inverse_transform_add` | 4.9% | `msac_decode_bool_equi` | 2.7% |
| `coef::read_levels` br closure | 4.5% | `decode_b` | 3.0% |
| `SymbolDecoder::read_symbol` | 4.0% | `prepare_intra_edges` (8 and 16 bpc) | 2.8% |
| `lf::filter_run` | 3.0% | `msac_decode_symbol_adapt8`, `adapt16` | 3.8% |
| `lf::edge_params` | 2.9% | `decode_sb` | 1.5% |
| `cdef::avx512::filter` | 2.5% | `msac_decode_bool_adapt` | 1.3% |
| `memmove` | 2.4% | `selfguided_filter` | 1.3% |
| `decode_block` | 2.2% | `create_lf_mask_intra` | 1.2% |
| `cdef::avx2::filter` | 2.0% | `cdef_filter_8x8_16bpc_avx2` | 1.0% |
| `itx::avx2::transform_1d::<8>` | 1.9% | `memmove` | 0.9% |
| `itx::avx2::transform_1d::<16>` | 1.5% | `msac_decode_hi_tok` | 0.7% |
| `tile::fill_rows` | 1.4% | `cdef_filter_4x4_16bpc_avx2` | 0.6% |

Where av1-rs spends time that dav1d does not: the coefficient and symbol decoding (about 53% of
the av1-rs time against 43% of the dav1d time, so about 2.8 times the cycles), the CDEF driver
(a padded copy of every 8x8 block and no skip of zero-strength work: the driver alone took about
4.7 times all of dav1d's CDEF), the loop filter driver (`edge_params` at every 4x4 position) and
the zeroed intra edge arrays.

Each change was measured with the A/B table (bench input `base`) against the change before it,
one thread, all classes; a change stayed only if it was faster on x86_64 by about 1% or more, or
faster on both runners.

| change | A/B run | x86_64 CPU | x86_64 1 thread | aarch64 1 thread | result |
|---|---|---|---|---|---|
| branchless search of rows of up to 4 symbols (`read_cdf`) | 45974090122 | Xeon 6975P-C | 99.7% | 99.9% | dropped |
| dequantize in the sign pass, only the nonzero coefficients | 45978308736 | Xeon 6975P-C | 98.4% | 98.7% | kept (#67) |
| `read_cdf` at every fixed-size CDF site | 45978313092 | Xeon 6975P-C | 99.2% | 100.0% | kept (#68) |
| CDEF: skip zero-strength work, as dav1d | 45979960691 | Xeon 6975P-C | 93.9% | 91.3% | kept (#69) |
| CDEF: interior blocks read straight from the plane | 45979964804 | Xeon 6975P-C | 99.5% | 98.7% | kept (#70) |
| intra edges: persistent scratch, only the entries read | 45981476078 | Xeon Platinum 8573C | 99.1% | 97.7% | kept (#71) |
| loop filter: transform block segment walk | 45982986040 | EPYC 7763 | 97.3% | 99.1% | kept (#72) |
| symbol decoder: inline adaptation of every row, window not inverted | 45982990244 | Xeon 6973P-C | 100.5% | 99.5% | dropped |
| coefficients: one context byte, branchless list link | 45984571106 | EPYC 9V74 | 100.0% | 100.3% | dropped |
| CDEF: primary-only and secondary-only kernels | 45984575440 | EPYC 9V45 | 101.3% | 97.8% | dropped |
| loop filter: vertical edges by transposed loads | 45986169840 | Xeon 6975P-C | 98.3% | 97.1% | kept (#73) |
| ipred: AVX2/NEON directional zones 2 and 3 | 45986174416 | EPYC 7763 | 100.3% | 99.6% | dropped |

The dropped symbol decoder changes confirm the earlier result: the scalar search with early exit
and the inline adaptation of rows of up to 4 symbols are as fast as dav1d's shapes here. The
work stopped after three changes in a row below 1% on x86_64 (the symbol decoder, the context
byte and the CDEF kernel variants).

All seven kept changes against main a4a1167, one machine (A/B run 46003957795, the base and
main ac5e3c4 with the same dav1d times in one run):

| runner | av1-rs, this / base, 1 thread | 4 threads | av1-rs / dav1d before, 1 thread | after | before, 4 threads | after |
|---|---|---|---|---|---|---|
| x86_64 Intel Xeon 6975P-C | 1232 / 1071 ms, 86.9% | 724 / 644 ms, 88.9% | 2.14x | 1.86x | 1.64x | 1.46x |
| aarch64 Neoverse-N2 (NEON) | 1385 / 1166 ms, 84.1% | 677 / 610 ms, 90.1% | 1.81x | 1.55x | 1.27x | 1.15x |

The largest single gain was the CDEF zero-strength skip (most bench streams code zero
strengths for many blocks), then the loop filter segment walk and transposed loads, and the
dequantization in the sign pass.

After the changes (profile run 45998091759, main ac5e3c4, AMD EPYC 9V74, one thread, inlining
off): `coeffs` 34.2%, `transform_block` 12.9%, `itx::avx2::inverse_transform_add` 6.4%,
`read_levels` br closure 5.1%, `decode_block` 3.5%, `intra_frame_mode_info` 2.8%,
`cdef::avx512::filter` 2.8%, `memmove` 2.7%, `lf::Lines::line` 2.4%,
`itx::avx2::transform_1d::<8>` 1.9%, `<16>` 1.7%, `cdef::avx2::filter` 1.5%,
`lf::avx2::kernel` 1.4%, `tile::fill_rows` 1.4%, `lf::avx2::filter_v` 1.3%. The CDEF driver
(5.6% before) and `lf::edge_params` (2.9%) left the list. The gap to dav1d is now mostly the
coefficient and symbol decoding in `coeffs` and `read_levels`; the symbol decoder shapes tried
here (dav1d's branchless search, inline vector adaptation, the non-inverted window) did not
make it faster.

## Speed work, round 3 (codegen and bounds checks)

Start: main 5b0f0d1, bench run 46017403904. av1-rs / dav1d, all classes: x86_64 AMD EPYC 9V45
941 / 492 ms with 1 thread (1.91x), 573 / 406 ms with 4 threads (1.41x); aarch64 Neoverse-N2
1153 / 754 ms (1.53x) and 567 / 501 ms (1.13x).

### Where the cycles of the hot functions go

Profile run 46032212917 (main 5b0f0d1 plus `perf annotate` of the 10 hottest functions of the
build with inlining off, `all.noinline.annotate.<n>.txt`; AMD EPYC 7763, no AVX-512, one
thread). Self time: `coeffs` 34.4%, `transform_block` 12.8%, `itx::avx2::inverse_transform_add`
6.5%, `read_levels` br closure 4.9%, `cdef::avx2::filter` 3.9%, `memmove` 3.5%, `decode_block`
3.3%, `lf::Lines::line` 2.5%, `intra_frame_mode_info` 2.4%. dav1d on the same frames:
`decode_coefs` 16.2%, the `msac_decode_symbol_adapt4` entry and its renorm labels 22.8%,
`decode_b` 3.9%, `recon_b_intra` 4.4%.

The instructions of `coeffs` (with `read_levels`, `read_cdf`, `norm` and `refill` inlined), by
kind, as a share of its samples:

| kind | share | what it is |
|---|---|---|
| ALU (the `cur` products, the adaptation, the context sums) | 50% | the work itself |
| loads and stores of the stack frame | 10% | spilled locals and the reload of the `SymbolDecoder` pointer |
| other loads and stores | 10% | levels, CDFs, and `dif`, `rng`, `cnt` of the `SymbolDecoder` (offsets 0x168 to 0x178 from its pointer) |
| compares and branches | 19% | the search, the loop, the bounds checks |
| shifts | 9% | `shl %cl` of the renorm (`dif`, `rng`) and the class shifts of `row`, `col` |
| `bsr` + `xor $0x1f` (`leading_zeros`) | 0.5% | the renorm count; one more instruction than `lzcnt` |

- Decoder state: every symbol loads `dif` and `rng` from memory, and stores `dif`,
  `rng` and `cnt` back, and reloads `disable_cdf_update`, because the br closure is a call
  (`read_levels::<0>::{closure#0}`, 4.9% on its own) that takes the decoder by reference. The
  store of `dif` and the load of the next symbol are on the loop-carried chain.
- Bounds checks: per coefficient, five compares against the levels length (`cmp $0x510`, one for
  each neighbour), one against the 42 base CDFs and one for the level store. They are well
  predicted and off the dependency chain: about 3% of the `coeffs` samples, so about 1% of the
  run. No panic path is hot.
- The hottest single instructions follow the load of the CDF value whose address comes from the
  context (neighbours, sum, context, CDF load, `cur`, compare): the load latency, not the check.
- Renorm: `leading_zeros` compiles to `bsr` + `xor` and the shifts by a variable count to
  `shl %cl` (three micro-ops on Intel, one with BMI2 `shlx`) in the baseline x86-64 build.
- `transform_block`: 22% of its samples are stack loads and stores; the rest is the scalar parts
  of the intra prediction (edge preparation, the directional interpolation `edge[ix(base)]`,
  filter intra, `cfl_ac`), spread over many lines, with no single hot spot.

### The v4 build against the default build

Bench run 46017403904 (main 5b0f0d1, AMD EPYC 9V45 with AVX-512), 1 thread, default / v4
(`-C target-cpu=x86-64-v4`, fat LTO, panic=abort): q8 19 / 19 ms, q10 45 / 45, allintra
392 / 385, size 13 / 18, grain 8 / 9, avif8 56 / 55, avifhi 140 / 137, tiles8 132 / 130,
tiles10 136 / 133, all 941 / 931 ms (98.9%). The coefficient-heavy classes (allintra, avif,
tiles) gain 1.5 to 2.2%; the v4 build is slower on the small `size` and `grain` classes. On
Intel hosts the v4 build gains more, default / v4, 1 thread, all classes: 1108 / 1047 ms
(94.5%) on a Xeon 6973P-C (run 46035612706, the build of change A below) and 1064 / 1035 ms
(97.3%) on a Xeon 6975P-C (run 46040173047, the build of change C below, whose default build
already has the v3 twins), where `shl %cl` costs more micro-ops than on AMD. The v4 build
changes every function (and adds fat LTO and panic=abort), so these are upper bounds for a v3
build of the tile decode loop only.

### Changes tried

Each change was measured with the A/B table (bench input `base` = main 5b0f0d1, full SHA)
against the change before it, one thread, all classes; the rule was the same as in the round
before (about 1% or more on x86_64, or faster on both runners). The A/B runs of A and B ran from
their branches without a PR (to keep within two CI runs at a time); C had PR #77.

| change | branch, head | A/B run | x86_64 CPU | x86_64 1 thread | aarch64 1 thread | result |
|---|---|---|---|---|---|---|
| A: the `SymbolDecoder` as a local copy in `read_levels` and the sign pass, the br reads inlined (no call, so `dif`, `rng`, `cnt` can stay in registers) | `speed3-sdloc-2b8e`, 6ba88ee | 46035612706 | Xeon 6973P-C | 1095 / 1095 ms, 100.0% | 1129 / 1138 ms, 100.7% | dropped |
| B: levels and `Quant[ ]` indexed masked (levels buffer of 2048 bytes, a power of two), no bounds checks on them | `speed3-bchk-9e1a`, 5fd4bf9 | 46037506121 | Xeon 6975P-C | 1072 / 1090 ms, 101.6% | 1160 / 1162 ms, 100.1% | dropped |
| C: `coeffs` and `intra_frame_mode_info` built a second time for x86-64-v3 (`avx2,bmi1,bmi2,lzcnt,popcnt,fma`), chosen by the tier (`simd::codegen`) | `speed3-v3-5f1c`, b34db13 | 46038594929 | EPYC 7763 | 1459 / 1455 ms, 99.7% | 1148 / 1147 ms, 99.9% | dropped |
| C again, a second x86_64 host | same | 46040173047 | Xeon 6975P-C | 1073 / 1066 ms, 99.3% | 1140 / 1139 ms, 99.9% | dropped |

- A: the copy did not make the loop faster. Either LLVM keeps the window in memory anyway
  (the `refill` path), or the store and load forward fast enough that they are not the limit.
- B: slower. The `and` of the mask sits on the context path (neighbour loads, context, CDF
  load), which is the dependency chain of the loop, while the bounds checks it replaces are
  predicted branches off that chain. So the bounds checks cost less than a mask.
- C: below 1% on both x86_64 hosts. The "faster on both runners" part of the rule does not
  apply: C changes no aarch64 code (`simd::codegen` runs the baseline build there), so the
  aarch64 99.9% (1 ms) is noise, not a gain.

The work stopped after these three changes in a row below 1% on x86_64. The decoder did not
change in this round, so the ratios to dav1d stay where they were; they move with the host.
Bench run 46041900099 (main after PR #78), av1-rs / dav1d, all classes: x86_64 Intel Xeon
6975P-C 1051 / 556 ms (1.89x) with 1 thread, 633 / 424 ms (1.49x) with 4 threads; aarch64
Neoverse-N2 1178 / 749 ms (1.57x) and 594 / 505 ms (1.18x). The goal of 1.5x at 1 thread on
x86_64 is not met.

PGO (bench column from PR #78, CI only; the crate does not change; trained on the bench
classes, so this is the best case), default / PGO build, all classes, bench run 46035159115
(the percent is PGO / default): x86_64 AMD EPYC 7763 1497 / 1493 ms (99.7%) with 1 thread,
936 / 921 ms (98.3%) with 4 threads; aarch64 Neoverse-N2 1166 / 1148 ms (98.4%) and
619 / 614 ms (99.1%). Bench run 46041900099 (main after PR #78): x86_64 Intel Xeon 6975P-C
1050 / 1023 ms (97.4%) with 1 thread, 635 / 613 ms (96.5%) with 4 threads; aarch64 1143 / 1124
ms (98.3%) and 596 / 594 ms (99.6%). A user who builds
with PGO gets 0 to 3% (most on Intel x86_64, least on AMD); the small `size` and `grain` classes get slower (up to 26% on `size` on
aarch64), tiles8 and tiles10 get slower on the EPYC.

Unsafe (owner rule of this round: allowed in the entropy and coefficient code only where a
bounds check costs time and safe Rust cannot remove it): not tried. The bounds checks of the
coefficient loop take about 3% of the `coeffs` samples (about 1% of the run) and sit off the
dependency chain, so unchecked indexing can give at most about 1%; the stop rule came first.

## Encoder

Job `enc` of `enc-bench.yml` runs `tests/parity/bench.sh enc` in the `enc-bench` image, one job
per architecture (`ubuntu-24.04`, `ubuntu-24.04-arm`), `Speed` and thread count (1 and 4, or
the dispatch input `threads`, below): a 12 MP encode takes minutes. It is its own workflow
with its own concurrency group, so the decoder bench (`bench.yml`) on a push to `main` does not
wait for it. A push to `main` runs `Speed::Default` and the video bench ("Video" below; 8
jobs); a dispatch without `speeds` runs three speeds and the video bench (16 jobs).

`examples/encbench.rs` encodes 5 of the 8-bit photographs of `tests/parity/enc-corpus.txt` with
11 to 13 million pixels (the first 5 by name; the job fails when fewer than 5 exist), full size,
as 8-bit 4:2:0 Y4M from `encq toyuv`, then a synthetic 4000x3000 photo-like image; one encode
each, default quality, timed around the `encode` call. At `Speed::Slow` it encodes only the
first 3 photographs (and the synthetic image; it still fails when fewer than 5 exist): with all
5 the 1-thread job took 4 h 50 min on the faster runner (Intel Xeon 6975P-C), and on the AMD
EPYC 7763 (about 1.21 times slower) it would end at about 345 to 355 minutes, against the job's
355-minute limit (GitHub stops hosted jobs at 360). With 3 the encodes take about 2 h 50 min on
the Xeon and 3 h 30 min on the EPYC. The summary gives seconds and MP/s per image and the median
over the photographs it encoded, and "12 MP at the median rate". The jobs at `Speed::Default`
also encode the photographs with `aomenc --allintra --cpu-used=6` (bookworm's 3.6.0, same
thread count) at the highest `--cq-level` (40 down in steps of 2) whose SSIMULACRA2 is at least
ours, scored as the quality job scores; a photograph whose score at cq 40 is already at least
ours is marked "not bracketed" and left out of the medians, and one that no cq reaches is a
warning in the summary. aomenc's time is the whole process (startup, Y4M read, `.obu` write),
ours the `encode` call only. Each job fetches the `enc/8` photographs into its own builder
(about 30 minutes; no cache export).

A dispatch can take `speeds` (comma separated from `default`, `quick`, `fast`, `slow` and
`video`; empty = `default`, `fast`, `slow` and `video`), `base` (a commit or branch) and
`base_speed` (the speed of the base build; empty = the same speed; for example `default` with
`speeds` `quick`). With `base`,
each job also builds `encbench` of that ref (with this commit's `examples/encbench.rs` when the
base has `Speed::Quick`, else the base's own) and encodes each photograph with the base build and then with this one
(`ENCBENCH_ONE`: one photograph, no synthetic image), so the runner's CPU type and drift cancel;
the summary gives both times per photograph, their medians and base / this. No aomenc then.
`threads` (comma separated, for example `1,2,4,8`; empty = `1,4`) sets the thread counts, one
job per count for every architecture and speed, the video bench included, so a dispatch can
measure the thread scaling (docs/inter-encoder.md step T). The runners have 4 vCPU: above 4 the
threads share cores, so such a count shows the scheduling cost, not a speed-up.

`profile.yml` adds an encoder profile: `encbench` built with line tables and frame pointers, at
`Speed::Default` with one thread on the same photographs, under `perf record -F 499` (no call
graphs; about 75 minutes): `enc.symbol.txt` and `enc.srcfile.txt` (self time), in the summary.

### Video

The speed value `video` (docs/inter-encoder.md section 6.2) times the video encoder
(`unstable-video`) instead: a push to `main` runs it beside `default` (4 more jobs: both
architectures, 1 and 4 threads), a dispatch runs it when `speeds` is empty or names it. Its jobs
fetch only the first `enc/16` photograph of `tests/parity/enc-corpus.txt`. `encq vy4m pan-noise`
builds from it a 2 s clip, 60 frames of 1920x1080 10-bit 4:2:0 at 30 fps: a window moved by 3.25
and 1.25 samples per frame plus new uniform noise every frame (standard deviation 8 code values
at 10 bit), integer arithmetic only, so every run codes the same frames (the summary prints
their hash). `encbench video`, built as `av1-encbench-video` with
`--features fuzzing,unstable-video`, codes it with `VideoEncoder` at `Speed::Default`, the
default quality and `key_interval` 60 (1 key frame and 59 inter frames) with `Limits::max_threads`
= the job's thread count, timing each call, `flush` included (a call at depth 1 may return no
unit or two; its time counts as key if any unit is key). The summary gives the runner CPU,
minutes of encode per minute of 1080p30 10-bit video (the encode time over the clip's 2 s),
seconds per frame, per key frame and per inter frame (mean), the bytes, and the bytes of the
same clip coded again at one tile (`DebugHooks::tile_layout_log2`, untimed, in the 1-thread job
only, as the bytes do not depend on the thread count; the default layout at 1080p is 2 columns
by 2 rows, docs/inter-encoder.md step T2) with the cost of the tiles in percent. The targets
are 60 and 20 minutes per minute at 1 and 4 threads (interim), 15 and 5 (final), 10 and 3
(stretch, not a gate), tracked on the reference CPUs of docs/inter-encoder.md 6.2 only (x86_64
Intel Xeon 6975P-C, arm64 Neoverse-N2); the summary says whether the runner has one.
Information only: no `base` A/B and no aomenc in this mode. The video bench, the External
encoders rows (`tests/parity/ext-baseline.sh`) and the profile (`tests/parity/profile.sh`) code
with the library's default hierarchy: from the change that makes depth 1 the default, their
rows are depth 1, and earlier rows are depth 0.

The dispatch input `masks` (comma-separated prune specs: `default`, `<rules>`,
`<rules>-<intra_margin>` or `<rules>-<intra_margin>-<new_refs>`, `av1::fuzzing::prune_spec`;
rules 1 intra, 8 chroma, 16 reuse, 32 model (only the 2 distinct residual trials of least SATD
score code a residual, in the default), 128 newrefs, 256 comprefs, 512 cdfs (a tool of step 10,
not a prune: code with LAST's CDFs, decide on the default ones, in the default), 2048 filters
(the switchable filters of docs/inter-encoder.md step 10, a tool bit, in the default), 4096 mfmv
(the temporal motion vector projection of step 10 (b), a tool bit, in the default), 8192 rect16
(at 16x16 a rectangle only where the 8x8 inter blocks of the split merge in pairs, in the
default), 16384 refrank (with more references than `new_refs`, the integer motion search past
the seeds not run on the reference other than LAST whose best seed scores highest, in the
default), 32768 intraparent (no intra search for a block of a partition other than
`PARTITION_NONE` of a square whose `PARTITION_NONE` block is inter, unless the block above or to
the left is intra or its inter cost is 2048 thousandths of a bit per luma sample or more, in the
default), 65536 subpel5 (the sub-pixel motion search scores 5 points per step, not 8: the 4
axis neighbours, then the diagonal between the cheaper of each pair; in the default), 131072
bestsub (at `Fast` only the reference of least integer cost gets the sub-pixel search, with the
quarter step, the others keep their integer vector; in the default); `default` is
`Prune::DEFAULT`, `261049-8-3`, whose bounds a spec of rules alone takes (`129977` is the default
without bestsub, `64441` without that and subpel5, `31673` without those and intraparent, `15289`
without those and refrank, `7097` without those and rect16, `3001` without those and mfmv,
`2489` without those and the cdfs, `441` without those and the filters, `7065` without bestsub,
subpel5, intraparent, refrank, rect16 and model), so `25` is model, newrefs, comprefs, cdfs,
filters, mfmv, rect16, refrank, intraparent, subpel5 and bestsub off and `153` model, comprefs,
cdfs, filters, mfmv, rect16, refrank, intraparent, subpel5 and bestsub off (`261049` is every
rule but `TF`, 262144, not a prune: the temporal filter of the depth-1 hidden frame,
docs/inter-encoder.md 2.1, not in the default; `523193` is every rule, `Prune::ALL`);
a `flat:` prefix (before `scalar:`) codes the variant at depth 0 (`Hierarchy::FLAT`), the others with the library's default hierarchy, so a depth switch is timed in one process; a `scalar:` prefix also runs
the motion compensation and SATD of the inter frames on the scalar tier, step 5c, and must
print the stream hash of the spec without it) turns the video jobs into the ablation of
docs/inter-encoder.md step 5b (build-arg `ENC_MASKS`). The input `video_speed` (`default`,
`quick`, `fast` or `slow`; empty = `default`; build-arg `ENCBENCH_SPEED`) sets the speed of
every variant, and the summary names it. `encbench video <clip> <threads>
<spec>...` then makes one `VideoEncoder` per spec and codes each frame with every variant, in
the order given, before it reads the next, so all variants run in one process on one runner and
its drift falls on all of them; the times would not compare across dispatches (the runner CPU
moves them by up to 30%). The summary has one row per spec: minutes per minute, seconds per key
and per inter frame, bytes, the inter frame time and bytes against the first spec, the stream
hash (FNV-1a 64 of all units, which both tables print, so tiers compare across jobs), the
sub-pixel motion searches per reference (LAST / LAST2 / LAST3 / GOLDEN,
`DebugHooks::subpel_counts`, docs/inter-encoder.md steps 6 and 6b) and the candidates of the
inter search per block searched (single reference / compound / skip mode,
`DebugHooks::cand_counts`, step 7). The `variant` lines of `encbench.txt` end with the blocks
coded with each interpolation filter (`DebugHooks::filter_counts`, step 10), which the table
does not show. Two or three more lines follow each `variant` line, also not in the table.
`trials <spec> <trials> <coded> <settled> <shared> <blocks> <1> <2> <3-4> <5-8> <9-16> <over 16>`
counts the residual trials of the inter search (`DebugHooks::trial_counts`): the trials run (one per
distinct mode, reference, vector and filter that reaches the residual pass; with `Prune::MODEL`
they predict and measure skip, and a second trial codes the residual of the 2 keys of least SATD
score, which the count does not add again, so coded residuals are at most 2 per block plus the
filter re-trial), of them those that coded a residual and those where skip was settled (no
residual coded; `trials - coded - settled` is then the keys the model dropped plus the keys
only skip mode uses), the candidates answered
from another candidate's shared trial, the blocks searched, and how many blocks ran 1, 2, 3 to 4,
5 to 8, 9 to 16 and more than 16 trials. `ptime <spec>` and 65 times give the wall time in
seconds of the partition search (`DebugHooks::part_ns`): the search of the blocks of side 64, 32,
16, 8 and 4 with the searches inside them, then the coding of the blocks of the partitions other
than split (square and rectangular) by the side of their parent square, without the smaller
searches, then for each side (64 first) the trials of each of the 10 partitions (`PARTITION_NONE`
to `PARTITION_VERT_4`, the searches inside a split included), then the integer motion search on
`LAST_FRAME` and on the other references, then the intra search of the blocks of the inter
frames, of that the blocks `iparent` counts as eligible, and the sub-pixel search. This clock is
read only when the counter is set, which encbench does only with `ENCBENCH_PTIME` set (the line
is printed then); the dispatch input `ptime` (any text; build-arg `ENCBENCH_PTIME`) sets it.
`tdepth` reads the clock in every run, around the `NONE`, `HORZ` and `VERT` trials of the
squares it counts, so the variant times carry that small cost.
`pcount <spec>` and 110 counts (`DebugHooks::part_counts`, every
frame, always printed) give the work of the partition search by depth: the squares searched of
side 64, 32, 16, 8 and 4, the blocks coded for the partitions other than split by the side of
their parent square, then for each side the trials of each of the 10 partitions (a trial that a
rule skips is not counted), then the squares won by each partition at each side. `rect <spec>`
and 5 counts (`DebugHooks::rect_counts`, always printed) give the 16x16 squares the `RECT16`
rule tested, the `HORZ` skips and of them the squares `HORZ` won, then the same for `VERT` (with
the bit on nothing skipped is tried, so the two won counts are 0). `rank <spec>` and 3 counts
(`DebugHooks::rank_counts`, always printed) give the blocks the `REFRANK` rule tested, of them
those where the reference it takes out ranks among the `new_refs` kept by integer cost and
those where it ranks first (with the bit on that reference has no integer result and ranks
last, so both are 0). `tdepth <spec>` and 48 values (`DebugHooks::tdepth_counts`, always
printed) give, for the 64x64 squares and then the 32x32 squares of the inter frames (not at
`Slow`) that try `NONE` first, and for each bucket of the largest block side the previous frame
had there (64, 32, 16, at most 8), six values: the squares, those `NONE` won, those `HORZ` or
`VERT` won, those where the `NONE` block ended the search, then the seconds of the `NONE` trials
and of the `HORZ` and `VERT` trials. `tcut <spec>` and 14 counts (`DebugHooks::tdepth_cut`,
always printed) give, for each frame change class 0 to 6 (0 right after a key frame, else the
pre-pass SAD per quarter-scale sample at 8 bits below 1, 2, 4, 8, 16 and more), the squares
where the previous frame's side is at most half the square's and of them those `NONE` won.
`iparent <spec>` and 3 counts (`DebugHooks::iparent_counts`, always printed) give the blocks of
the intra search of the inter frames whose enclosing square's `NONE` block was inter with an inter
cost below 2048 thousandths of a bit per luma sample and no intra block above or left, of them
those where the intra cost is not above the inter cost, and all the blocks of the intra search;
with `INTRAPARENT` on, the first are not searched and the second count is 0. The three change no
byte. No one-tile encode in this mode. The key frame is the same in
every variant, so the spread of its time is the noise of the run. The standard list is
`409,408,401,393,281,153,0,scalar:409` (all on, each rule off in turn, all off, all on with the
scalar tier; all without the filters, the cdfs and mfmv, which `7065` adds). Before step 6b the five specs `25,24,17,9,0` took at most about 80 minutes at 1 thread
on the Xeon 6975P-C and 110 on the Neoverse-N2; the sixth adds about a fifth, still inside the
355-minute limit; `scalar:153` adds one slower variant, not timed yet. The eight specs of step 7,
with compound and skip mode in every variant, are not timed yet either.

### External encoders (baseline)

The speed value `baseline` (dispatch only: `gh workflow run enc-bench.yml -f speeds=baseline`;
`base` does not apply; `masks` selects the gate mode below) runs `tests/parity/ext-baseline.sh` in the Dockerfile stage
`ext-baseline` instead of `bench.sh`: 4 jobs (both architectures, 1 and 4 threads), artifacts
`enc-<arch>-baseline-<threads>` with `summary.md` (the tables, one pair per clip), `results.txt`
(machine readable: `cpu`, `pin` and `clip <name> <kind> <hash> <frames> <fps> <source>` lines (a
natural clip also has a `source <name> <SHA-256> y4mclip <frames> <bits> <share>` line),
and `enc <clip> <encoder> <setting> <rate control> <threads> <s> <min per min> <bytes> <mean>
<min> <av1-rs Default bytes at the mean> <key base_q_idx> <inter base_q_idx>` lines, `-` where
a column does not apply), `frames.txt` (one SSIMULACRA2 score per frame and stream),
`encbench.txt` (one `run <clip> <speed>` line before each encode) and `failures.txt`. The
summary starts with the CPU line of the video bench (`x86_64, <model>, N vCPU (nproc)`, and
whether it is a reference CPU) and ends with the topology of the runner: the whole `lscpu` and
`lscpu -e=CPU,CORE,SOCKET,NODE`, so the vCPU to core layout (threads per core, sockets, NUMA
nodes) is read from every cell. The video bench of `bench.sh enc video` ends its summary with
the same two listings.

Gate mode: with the input `masks` (build-arg `ENC_MASKS`, prune specs as for the video bench)
the job times nothing and runs no external encoder. Each clip is coded at the default (its
reference frames), then with each spec at `Default` and `Fast`, qualities 84, 85 and 86 or
those of the input `gate_qs` (build-arg `ENC_GATE_QS`, comma separated) (`encq vclip` with
`ENCQ_PRUNE`; rate control `q85@<spec>` in the tables), and every stream is scored. In this
mode the script sets `ENCQ_COUNTS`, so the clips also write their `iparent` and `itime` lines
(`encq vclip`) to `counts.txt`, per clip and tag (empty in the other modes). A pruning
rule is gated on the natural clips this way: the A/B lists the spec without
the rule and the spec with it. The gate mode also checks the floors of the video quality gate
(`docs/inter-encoder.md` 6.1) per stream, over the frames of every clip of the run: the minimum
SSIMULACRA2 at least 60 and the 1st percentile (nearest rank) at least 70. A stream under a
floor is a `FAIL floor` line in `failures.txt` and fails the job; the `floor` lines of
`results.txt` and a table in the summary give each stream's frames, minimum and 1st percentile.
A quality far below the default can fail the floors by design. The `Speed::Fast` row at quality
75 on the natural clips is the dispatch `speeds=baseline`, `masks=default`, `gate_qs=75`,
`clips` one of `pedestrian-area`, `riverbed`, `skater227` (one dispatch per clip; stream
`fast.75@default`). The external encoders stay CI-only oracles: built in the image, never
linked.

The clips (the input `clips` of the workflow, or `ENC_CLIPS`, picks some; empty = `pan-noise,pan` in the workflow, all in the script; in this
order, each done and cleaned up before the next):

- `pan-noise`: the clip of the `video` speed (`encq vy4m pan-noise`, 60 frames of 1920x1080
  10-bit 4:2:0 at 30 fps, its hash printed), the one the 1-thread bench times.
- `pan`: the same pan with no noise (`encq vy4m pan`): clean content, where a temporal
  filter has nothing to remove. Same encoders and settings; the table is per clip.
- The natural clips of `tests/parity/ext-clips.txt` (fetched by `fetch.sh`; Xiph AOM CTC
  `a2_2k`, `https://media.xiph.org/video/aomctc/test_set/a2_2k/`, which publishes MD5 only, so
  the lines pin `md5`; the report gives the SHA-256 of each source, so a later change can pin
  `sha256`). Each is a 4:2:0 Y4M of 130 frames of 1920x1080; `encq y4mclip` converts the first
  60 frames to `C420p10` at 30 fps (8-bit samples shifted left by 2) and prints the source
  depth and the share of luma samples with a nonzero low 2 bits, which shows whether a 10-bit
  source is true 10-bit. The 60 frames are the input of every encoder and are timed as 1080p30:
  the 25 fps sources are timed and reported as 30 fps frames, so min per min stays
  frames-based. They get every encoder and setting and the same av1-rs sweep (60 to 95, with
  the `base_q_idx` columns) as `pan`, scored against the decoded-style RGB of the converted
  frames (`encq vclip y4m:<path>`):

  | clip | source file | format | MD5 | licence |
  |---|---|---|---|---|
  | `pedestrian-area` | `PedestrianArea_1920x1080p25.y4m` | 25 fps, 8-bit | `2ded1b2064ee0c32ec07aa8bf6b3abf1` | no-copyright (`PedestrianArea_1920x1080p25_Copyright.txt`) |
  | `riverbed` | `Riverbed_1920x1080p25.y4m` | 25 fps, 8-bit | `e4170a0ade450fb9b6d06d74c7656cf8` | no-copyright (`Riverbed_1920x1080p25_Copyright.txt`) |
  | `skater227` | `Skater227_1920x1080_30fps.y4m` | 30 fps, 10-bit | `dce66dd6db8e9bf51782396f40e975a5` | CC-BY-SA-4.0, Copyright James Leslie Skinner (`Skater227_1920x1080_30fps_Copyright.txt`) |

  The CC-BY-SA-4.0 clip is used in CI only and never redistributed. Each natural clip takes
  about 2.5 h at 1 thread and the job limit is 355 min, so dispatch 1-thread runs one clip per
  run (`-f clips=riverbed`).

The encoders are built in the image (stage `ext-encoders`,
never linked into the crate), each a git tag checked against its full commit, installed under
`/opt/ext/bin` (bookworm's aomenc 3.6.0 of the photograph bench is untouched):

| tool | tag | commit | source |
|---|---|---|---|
| SVT-AV1 | v4.3.1 | `462771f87694e959cc1d3f9addde23d7015662e3` | `github.com/AOMediaCodec/SVT-AV1` |
| libaom (aomenc) | v3.15.3 | `b141d9c45db236335351c8a4b2a14b3ade27c937` | `aomedia.googlesource.com/aom` |
| rav1e | v0.8.1 | `1fe82de02510767539e89b2ee6fa846920ae2686` | `github.com/xiph/rav1e` |

Each timed encode runs alone on the first `min(threads, nproc)` CPUs (`taskset`), at most 3600 s (`timeout`):

- av1-rs: `av1-encbench-video video clip.y4m <threads> [quick|fast]`, as the video bench
  (default quality, `key_interval` 60), at `Speed::Default` (no argument), `Speed::Quick` and
  `Speed::Fast`: the rows `av1-rs default`, `quick` and `fast`, each scored (the argument is
  `slow`, `quick` or `fast`; `default` is the omitted argument, since a lone `default` is the
  prune spec of the ablation).
- SVT-AV1 presets 4, 6, 8, 10 at `--crf 20` and `30`: `SvtAv1EncApp -i clip.y4m --preset <p>
  --crf <c> --keyint 60 --input-depth 10 -n 60 --progress 0`, plus `--lp 1` at 1 thread (it
  sizes its threads from the online CPUs, not the affinity).
- aomenc `cpu-used` 4 and 6 (good mode) and 8 (`--rt`: good mode stops at 6) at `--cq-level` 16
  and 24: `aomenc --good|--rt --cpu-used=<s> --passes=1 --end-usage=q --cq-level=<c> --profile=0
  --bit-depth=10 --input-bit-depth=10 --threads=<threads> --kf-min-dist=60 --kf-max-dist=60
  --limit=60 --ivf`.
- rav1e speed 6 and 10 at `--quantizer` 64 and 96: `rav1e clip.y4m --speed <s> --quantizer <q>
  --threads <threads> --tile-cols 2 --tile-rows 2 --keyint 60 --min-keyint 60 --limit 60`
  (its default is one tile at 1080p, which barely scales with threads, so it gets our 2x2).
- On every clip, three more rows to see what the temporal filter and the
  lookahead do to the score (settings marked with `+`): aomenc `cpu-used` 6 at `--cq-level` 24
  with `--enable-keyframe-filtering=0 --arnr-strength=0` (no key frame or ALTREF filtering) and
  with `--lag-in-frames=0`, and SVT-AV1 preset 8 at `--crf 30` with `--enable-tf 0`.

Our curves: `encq vclip` codes each synthetic clip at `Speed::Default` at qualities default, 60,
65, 70, 75, 80, 90 and 95, at `Speed::Fast` (`ENCQ_SPEED=fast`) at default, 70 and 95, and at
`Speed::Quick` at the default (one thread, untimed, one per CPU). The tables of a clip show the
`base_q_idx` of the first key frame and of the first inter frame of every point (the `frame`
lines of `vclip`), so the quality to qindex map is on record. Every stream is decoded by dav1d
(IVF or Section 5), converted by `encq torgbn` and scored frame by frame with ssimulacra2
against the frames of `vclip`, as `enc-quality.sh` scores video; the table gives the mean and
minimum over the 60 frames. The last columns give our Default bytes at the mean score of each
row (the external points and our Quick and Fast rows), interpolated linearly
in log bytes between neighbouring points of our Default curve (never extrapolated: "outside our
curve" when the score is above or below it), and our Default bytes against it. The quantizer
points are first guesses: when a run shows both points of a setting outside our curve, move
them in the script header. Checks that fail the job: the clip hash of `vclip` and of `vy4m`
must be equal, the bytes of the default-quality `vclip` of each speed must equal those of the
timed encode of that speed, and each stream must have 60 scores.

Differences from our encoder, so the table is not like for like:

- Key frames: one per 60 frames in every tool. For aomenc and rav1e the minimum interval blocks
  scene-cut key frames; SVT-AV1's scene change detection is off by default.
- Prediction structure: SVT-AV1 random access (mini-GOP 32, temporally filtered alt-refs);
  aomenc good mode lag 35 with alt-refs; rav1e RDO lookahead (20 frames at speed 6, 10 at
  speed 10); av1-rs forward references only; aomenc `--rt` low delay. Each tool at its default.
- aomenc runs one pass (good mode defaults to two), as our single pass and `enc-quality.sh`.
- Tiles: ours 2x2 at 1080p and rav1e set to 2x2 (`--tile-cols 2 --tile-rows 2`; its default is
  one tile); SVT-AV1 and aomenc at their default, one tile column. SVT-AV1 `--tune` stays at its default; colour range and matrix are not signalled
  for the external streams (`torgbn` reads the raw planes the same way for every stream).
- Time: the wall time of the process for every tool, with the Y4M read, encoder setup and
  output (av1-rs: `av1-encbench-video`, built without `fuzzing`). Bytes: the IVF file; for av1-rs the OBU units.
- Rate control: fixed quantizer points per setting, not matched to a score; the table compares
  at equal score through the interpolation.

Time, from run 50130499337 (one clip, `pan-noise`, commit 9693fb5). At 1 thread the script took 63
minutes on arm64 and 66 minutes on x86 (Xeon); at 4 threads on an EPYC 7763 it took 79 minutes,
because the untimed 1-thread sweep of our encoder dominates there. The timed av1-rs encodes (Default,
Fast, Quick) took 853 s on arm64, 676 s on the Xeon and 415 s at 4 threads on the 7763. The 18
external encodes took 633 s on arm64 and 476 s on x86 at 1 thread; SVT-AV1 preset 4 took 12 to 13
s and aomenc `cpu-used` 4 81 to 113 s each on arm64, so no external setting is dropped. Both
clips in one job (15 sweep encodes on each, the timed encodes and the
external encoders on each) are projected at about 3.5 to 4 hours at 1 thread, and about 4.5 to 5
hours on the slowest cell (probably an EPYC 7763), under the 355-minute limit. A natural clip
adds about 2.5 hours each at 1 thread (dispatch them one per run). The jobs need about 5 GB of
disk at the peak (reference frames and
decoded streams as PPM files; the files of a clip are removed before the next).

### First run

Bench run 47413733369 and profile run 47413738212 (dispatch, branch of plan Task 11 step 1,
commit 8f54e6b). Median over the 5 photographs, seconds per image (12 MP at the median MP/s in
brackets). Hosted runners differ between jobs of one run, so the CPU of each job is given: the
x86_64 jobs landed on an AMD EPYC 7763 (E) or an Intel Xeon 6975P-C (X), the aarch64 jobs on a
Neoverse-N2, except `Fast` with 4 threads (Neoverse-V3).

| arch | speed | 1 thread | 4 threads |
|---|---|---|---|
| x86_64 | Slow | 2505 s (2449 s), X | 929 s (916 s), X |
| x86_64 | Default | 921 s (909 s), E | 407 s (400 s), E |
| x86_64 | Fast | 438 s (430 s), X | 174 s (171 s), X |
| aarch64 | Slow | 2017 s (2000 s) | 523 s (515 s) |
| aarch64 | Default | 632 s (622 s) | 163 s (160 s) |
| aarch64 | Fast | 373 s (367 s) | 83 s (82 s), V3 |

The synthetic 12 MP image takes 10 to 13% longer than the median photograph in every job.
Target (docs/encoder.md, Speed): 10 s with 1 thread and 3 s with 4 threads at `Speed::Default`
on x86_64; measured 921 s and 407 s, about 92 and 136 times the target.

aomenc at a matched SSIMULACRA2 (scores 80.7 to 85.0 against ours 78.6 to 83.7; cq 10 or 12):
on x86_64 (E) 5.83 s with 1 thread and 2.56 s with 4, so ours is 159 and 160 times slower; on
aarch64 5.67 s and 1.59 s (113 and 109 times). Our bytes are 0.87 of aomenc's at the median, but
aomenc's score is 0.3 to 2.2 above ours at the cq the 2-step sweep finds, so this is not a
compression figure (the quality job's interpolated ratio is).

Profile (Xeon 6975P-C, AVX2 and AVX-512 tiers available, 2M samples), self time by symbol with
LLVM inlining on, so the search code is folded into its callers:

| % | symbol |
|---|---|
| 48.9 | `TileEncoder::code_residual` (the forward transform, quantiser, cost and reconstruction of the RD search, inlined) |
| 15.9 | `transform::transform_1d` (scalar; `fdct::basis` measures the forward basis with it on every `fdct::forward` call) |
| 12.3 | `__memset_avx512_unaligned_erms` |
| 7.5 | `u128_div_rem` (the `i128` division of `fdct::div_round`) |
| 4.9 | `__memmove_avx512_unaligned_erms` |
| 2.7 | `__divti3` (same) |
| 2.3 | `predict::predict_intra_simd` |
| 1.4 | `simd::itx::avx2::inverse_transform_add` |
| 0.8 | `TileEncoder::plane_pass` |
| 0.5 | `simd::itx::avx2::transform_1d::<false, 16>` |

By source file: `enc/fdct.rs` 18.2%, memset 12.3%, `mod.rs` 8.3%, `transform.rs` 7.6%, `cmp.rs`
7.0%, memmove 4.9%, integer helpers (`uint_macros.rs`, `int_macros.rs`, `num.rs`) 11.5%,
`enc/cost.rs` 3.0%, `enc/coefw.rs` 2.4%, `enc/quantize.rs` 2.3%. What the profile shows of the
forward transform: `enc/fdct.rs` is 18.2% by file; `transform_1d` (15.9%), with which each
`fdct::forward` call measures its two bases again (up to 64 scalar inverse 1D transforms into
zeroed 64x64 arrays); and the `i128` division of `fdct::div_round` (`u128_div_rem` 7.5% and
`__divti3` 2.7%). `code_residual` (48.9% self) has the search inlined, so its share of the
forward transform is not separable. The memset (12.3%) may be those zeroed arrays, but without
a call graph the link is not shown. The reconstruction's inverse transform (the decoder's AVX2
path) is under 3%.

### Forward transform table

Bench run 47479634455 (dispatch, PR #90, commit 6e68bb8): `fdct::forward` measures its bases
once per process into a fixed table instead of on every call, works one coded row at a time
(no zeroed 64x64 arrays) and divides in `u64` instead of `i128`. The bytes are unchanged (every
image's size equals the first run's). Median over the 5 photographs, seconds per image; in
brackets, 12 MP at the median MP/s; then the runner's CPU:

| arch | speed | 1 thread | 4 threads |
|---|---|---|---|
| x86_64 | Default | 462 s (455 s), Xeon 6975P-C | 213 s (210 s), Xeon 8573C |
| x86_64 | Fast | 284 s (280 s), Xeon 6973P-C | 93 s (94 s), EPYC 9V45 |
| aarch64 | Default | 408 s (401 s) | 108 s (106 s) |
| aarch64 | Fast | 257 s (253 s) | 57 s (57 s), V3 |

On the same CPU (aarch64, Neoverse-N2) `Default` is 1.55 times faster with 1 thread (632 s to
408 s) and 1.51 times with 4 (163 s to 108 s). The x86_64 jobs landed on other CPUs than the
first run's, so their ratios mix in the runner. The `Slow` jobs are left out.

### RD scratch reuse

Bench run 47503905347 (dispatch, PR #91, commit dec63ec): `code_residual` keeps its residual,
coefficient and `Quant[ ]` arrays on the tile encoder and writes only the part a transform block
uses, instead of zeroing 24 KB on every trial, and `fdct::forward` scales by a shift (and a
division by the constant 2896 for 2:1 sizes) instead of a `u64` division by a runtime divisor.
The bytes are unchanged (every image's size equals the previous run's). Median over the 5
photographs, seconds per image; in brackets, 12 MP at the median MP/s; then the runner's CPU:

| arch | speed | 1 thread | 4 threads |
|---|---|---|---|
| x86_64 | Default | 451 s (444 s), Xeon 6975P-C | 181 s (178 s), Xeon 6975P-C |
| x86_64 | Fast | 301 s (296 s), Xeon 6975P-C | 162 s (159 s), EPYC 7763 |
| aarch64 | Default | 382 s (377 s), Neoverse-N2 | 101 s (100 s), Neoverse-N2 |
| aarch64 | Fast | 247 s (244 s), Neoverse-N2 | 65 s (64 s), Neoverse-N2 |

Same CPU as the forward transform run: x86_64 `Default` with 1 thread 462 s to 451 s (Xeon
6975P-C, 1.02 times); aarch64 `Default` 408 s to 382 s with 1 thread and 108 s to 101 s with 4
(Neoverse-N2, 1.07 and 1.06 times). The other x86_64 jobs ran on other CPUs than before, so
their ratios mix in the runner. The `Slow` jobs are left out.

The profile (profile.yml, now with call graphs: frame pointers at 199 Hz over the whole
`encbench` run, and DWARF unwinding over its first 300 seconds for the callers of the inlined
code and of the glibc `mem*` kernels) ran on a Xeon 6975P-C before (run 47494601860, commit
70d1772) and after (run 47503907702): median 477 s to 451 s with the profile build (1.06 times).
memset went from 3.7% to 0.8% of the frame-pointer samples (in the DWARF record it was 3.4%,
3.1 points of it from `code_residual`). Inclusive time: `code_residual` 91.5% (85.8% self,
with the forward transform, quantization, coefficient costing and SSE inlined into it), the
decoder's reconstruction (`transform_dq`) 5.3%, intra prediction 5.0%. Inside `code_residual`
(DWARF, inlined frames): branches through `fdct::forward` about 40% of all samples, plus more
under the frames labelled `code_residual` itself; coefficient costing (`code_levels`,
`symbol_cost`, `log2_q9`) about 10%; `quantize` 2.1%; the dequantization of the reconstruction
1.6%. A 24% entry labelled `code_residual` mixes the residual and SSE loops with further
forward-transform, costing, reconstruction and quantization frames, so the loops' own share is
not measured; the frame-pointer source-file report puts `tile.rs` itself at 2%.

### Butterfly forward transforms

Bench run 47536625131 (dispatch, PR #93, commit 777a078): `fdct::forward` runs the transpose of
the decoder's butterflies instead of two matrix products. Every coefficient is within 1 of the
old result, so the bytes can change (the quality gates moved by at most 0.13, run
47536622022). Median over the 5 photographs, seconds per image; in brackets, 12 MP at the
median MP/s; then the runner's CPU:

| arch | speed | 1 thread | 4 threads |
|---|---|---|---|
| x86_64 | Default | 350 s (345 s), Xeon 6975P-C | 148 s (145 s), Xeon 6975P-C |
| x86_64 | Fast | 204 s (201 s), Xeon 6975P-C | 118 s (116 s), Xeon 8573C |
| aarch64 | Default | 330 s (327 s), Neoverse-N2 | 89 s (87 s), Neoverse-N2 |
| aarch64 | Fast | 190 s (188 s), Neoverse-N2 | 51 s (50 s), Neoverse-N2 |

Same CPU as the RD scratch reuse run: x86_64 `Default` 451 s to 350 s with 1 thread and 181 s to
148 s with 4 (Xeon 6975P-C, 1.29 and 1.23 times), `Fast` 301 s to 204 s with 1 thread (1.47
times); aarch64 `Default` 382 s to 330 s and 101 s to 89 s (Neoverse-N2, 1.16 and 1.15 times),
`Fast` 247 s to 190 s and 65 s to 51 s (1.30 and 1.28 times). The `Slow` jobs are left out.

### Staged luma mode search

Bench run 47569894075 (dispatch, PR #94, commit 900a5b4): `Default` and `Fast` try 25 and 19 of
the 61 luma mode and angle candidates of a block (`Slow` all 61, unchanged). The quality gates
moved by at most 0.13 (run 47569891192). Median over the 5 photographs, seconds per image; in
brackets, 12 MP at the median MP/s; then the runner's CPU:

| arch | speed | 1 thread | 4 threads |
|---|---|---|---|
| x86_64 | Default | 248 s (244 s), EPYC 9V74 | 139 s (137 s), EPYC 7763 |
| x86_64 | Fast | 112 s (110 s), Xeon 6975P-C | 39 s (38 s), EPYC 9V45 |
| aarch64 | Default | 216 s (212 s), Neoverse-N2 | 58 s (57 s), Neoverse-N2 |
| aarch64 | Fast | 78 s (77 s), Neoverse-V3 | 28 s (28 s), Neoverse-N2 |

Same CPU as the butterfly run: aarch64 `Default` 330 s to 216 s with 1 thread and 89 s to 58 s
with 4 (Neoverse-N2, 1.53 times both), `Fast` 51 s to 28 s with 4 (1.81 times); x86_64 `Fast`
204 s to 112 s with 1 thread (Xeon 6975P-C, 1.83 times). The x86_64 `Default` jobs ran on other
CPUs than before, so their ratios mix in the runner. The `Slow` jobs are left out.

### Staged chroma mode search

A/B run 47909904637 (dispatch, PR #96, commit a96efa9, `base` fe708dc, `speeds` default,fast):
`Default` and `Fast` try 25 and 19 of the 61 chroma mode and angle candidates of a block, plus
CFL (`Slow` unchanged). The quality gates moved by at most 0.11 (run 47910068054; 10-bit 4:4:4
p5 80.97 to 80.95). Each job encodes every photograph with both builds on the same runner, the
order alternating; median over the 5 photographs, seconds per image:

| arch | speed | threads | CPU | base | this | base / this |
|---|---|---|---|---|---|---|
| x86_64 | Default | 1 | EPYC 7763 | 310 s | 239 s | 1.30 |
| x86_64 | Default | 4 | EPYC 7763 | 139 s | 107 s | 1.30 |
| x86_64 | Fast | 1 | Xeon 6975P-C | 111 s | 76 s | 1.45 |
| x86_64 | Fast | 4 | EPYC 9V45 | 38 s | 26 s | 1.44 |
| aarch64 | Default | 1 | Neoverse-N2 | 215 s | 166 s | 1.30 |
| aarch64 | Default | 4 | Neoverse-N2 | 58 s | 45 s | 1.27 |
| aarch64 | Fast | 1 | Neoverse-V3 | 79 s | 54 s | 1.47 |
| aarch64 | Fast | 4 | Neoverse-V3 | 22 s | 15 s | 1.42 |

The ratio is the base median over this median. Per photograph it is 1.26 to 1.35 at `Default`
and 1.42 to 1.56 at `Fast`. The output size moves by less than 0.25% per photograph.

### Forward transform scratch

A/B run 47982544279 (dispatch, PR #97, commit ea4a37c, `base` 789671c, `speeds` default,fast):
the forward transform keeps its intermediate rows in the tile's scratch and permutes in place,
instead of zeroing 16 KB and copying 512 bytes per row on every call. Each job encodes every
photograph with both builds on the same runner, the order alternating; median over the 5
photographs, seconds per image:

| arch | speed | threads | CPU | base | this | base / this |
|---|---|---|---|---|---|---|
| x86_64 | Default | 1 | Xeon 6975P-C | 179 s | 169 s | 1.06 |
| x86_64 | Default | 4 | EPYC 7763 | 107 s | 97 s | 1.10 |
| x86_64 | Fast | 1 | EPYC 9V74 | 80 s | 77 s | 1.05 |
| x86_64 | Fast | 4 | Xeon 6975P-C | 33 s | 32 s | 1.04 |
| aarch64 | Default | 1 | Neoverse-N2 | 165 s | 150 s | 1.10 |
| aarch64 | Default | 4 | Neoverse-N2 | 45 s | 41 s | 1.10 |
| aarch64 | Fast | 1 | Neoverse-N2 | 70 s | 66 s | 1.06 |
| aarch64 | Fast | 4 | Neoverse-N2 | 20 s | 19 s | 1.05 |

Per photograph the ratio is 1.05 to 1.13 at `Default` and 1.02 to 1.07 at `Fast`. The output
bytes are the same for every photograph. A rerun of the x86_64 `Default` 1-thread job (attempt
2) ran on an EPYC 7763: 239 s to 219 s, 1.09.

### SATD mode ranking

A/B run 48004030953 (dispatch, PR #98, commit 787269e, `base` 3bd3999, `speeds` default,fast):
at `Default` and `Fast` the mode candidates are ranked by the SATD of their prediction plus
their mode rate, and only the best 6 or 3 get the full RD trial (`Slow` unchanged). Each job
encodes every photograph with both builds on the same runner, the order alternating; median
over the 5 photographs, seconds per image:

| arch | speed | threads | CPU | base | this | base / this |
|---|---|---|---|---|---|---|
| x86_64 | Default | 1 | Xeon 6975P-C | 169 s | 135 s | 1.25 |
| x86_64 | Default | 4 | EPYC 9V74 | 75 s | 61 s | 1.23 |
| x86_64 | Fast | 1 | EPYC 9V74 | 77 s | 52 s | 1.47 |
| x86_64 | Fast | 4 | Xeon 6975P-C | 32 s | 22 s | 1.44 |
| aarch64 | Default | 1 | Neoverse-N2 | 150 s | 113 s | 1.33 |
| aarch64 | Default | 4 | Neoverse-N2 | 41 s | 32 s | 1.31 |
| aarch64 | Fast | 1 | Neoverse-V3 | 51 s | 35 s | 1.45 |
| aarch64 | Fast | 4 | Neoverse-N2 | 19 s | 13 s | 1.47 |

Per photograph the ratio is 1.16 to 1.36 at `Default` and 1.31 to 1.51 at `Fast`. The output is
smaller for every photograph: by 0.26% to 0.63% at `Default` and 0.35% to 0.88% at `Fast`. Reruns
of the x86_64 `Default` 1-thread job gave 1.25 (Xeon 6975P-C) and 1.28 (EPYC 9V74, 174 s to
136 s).

### Faster SATD

A/B run 48052457776 (dispatch, PR #99, commit d0973fd, `base` 7f11bc7, `speeds` default,fast):
`rdo::satd` transforms each tile as rows of `[i32; N]` with fixed-length butterflies, and
`load_residual` subtracts whole rows; the SATD values and the output bytes are the same. Each
job encodes every photograph with both builds on the same runner, the order alternating; median
over the 5 photographs, seconds per image:

| arch | speed | threads | CPU | base | this | base / this |
|---|---|---|---|---|---|---|
| x86_64 | Default | 1 | EPYC 7763 | 167 s | 131 s | 1.28 |
| x86_64 | Default | 4 | EPYC 9V74 | 79 s | 57 s | 1.38 |
| x86_64 | Fast | 1 | Xeon Platinum 8370C | 65 s | 43 s | 1.53 |
| x86_64 | Fast | 4 | Xeon 6975P-C | 22 s | 15 s | 1.49 |
| aarch64 | Default | 1 | Neoverse-N2 | 113 s | 86 s | 1.31 |
| aarch64 | Default | 4 | Neoverse-N2 | 32 s | 25 s | 1.28 |
| aarch64 | Fast | 1 | Neoverse-N2 | 43 s | 29 s | 1.48 |
| aarch64 | Fast | 4 | Neoverse-V3 | 11 s | 7 s | 1.46 |

Per photograph the ratio is 1.25 to 1.45 at `Default` and 1.43 to 1.61 at `Fast`. The output
bytes are the same for every photograph.

### Transform type search reuse

A/B run 48068683479 (dispatch, PR #101, commit c05ee2c, `base` 57be71a, `speeds` default,fast):
the transform type search keeps the winner's reconstruction and contexts, so the block is not
coded a second time, and `search_luma` skips its last pass when `search_tx` codes the block
again. The output bytes are the same. Each job encodes every photograph with both builds on the
same runner, the order alternating; median over the 5 photographs, seconds per image:

| arch | speed | threads | CPU | base | this | base / this |
|---|---|---|---|---|---|---|
| x86_64 | Default | 1 | EPYC 7763 | 131 s | 121 s | 1.08 |
| x86_64 | Default | 4 | Xeon 6975P-C | 43 s | 39 s | 1.09 |
| x86_64 | Fast | 1 | Xeon 6975P-C | 34 s | 32 s | 1.06 |
| x86_64 | Fast | 4 | EPYC 7763 | 20 s | 19 s | 1.04 |
| aarch64 | Default | 1 | Neoverse-V3 | 65 s | 60 s | 1.08 |
| aarch64 | Default | 4 | Neoverse-N2 | 25 s | 23 s | 1.09 |
| aarch64 | Fast | 1 | Neoverse-V3 | 22 s | 21 s | 1.05 |
| aarch64 | Fast | 4 | Neoverse-N2 | 9.2 s | 8.9 s | 1.04 |

Per photograph the ratio is 1.07 to 1.09 at `Default` and 1.03 to 1.06 at `Fast`. The output
bytes are the same for every photograph.

### Gated rectangular partitions

A/B run 48082216761 (dispatch, PR #100 gate point, `base` 57be71a, `speeds` default) and A/B
run 48066701729 (the same `Fast` code, `speeds` fast): `Fast` tries no HORZ / VERT inside the
frame, and `Default` tries them only where `rect_gate` lets them. The output bytes change (see
the plan, Task 11). Each job encodes every photograph with both builds on the same runner, the
order alternating; median over the 5 photographs, seconds per image:

| arch | speed | threads | CPU | base | this | base / this |
|---|---|---|---|---|---|---|
| x86_64 | Default | 1 | EPYC 7763 | 131 s | 91 s | 1.44 |
| x86_64 | Default | 4 | Xeon 6975P-C | 42 s | 29 s | 1.43 |
| x86_64 | Fast | 1 | Xeon 6975P-C | 34 s | 17 s | 2.05 |
| x86_64 | Fast | 4 | EPYC 9V74 | 16 s | 8.4 s | 1.88 |
| aarch64 | Default | 1 | Neoverse-N2 | 86 s | 61 s | 1.42 |
| aarch64 | Default | 4 | Neoverse-N2 | 25 s | 18 s | 1.38 |
| aarch64 | Fast | 1 | Neoverse-N2 | 29 s | 14 s | 2.05 |
| aarch64 | Fast | 4 | Neoverse-N2 | 9.3 s | 5.4 s | 1.73 |

Per photograph the ratio is 1.30 to 1.49 at `Default` and 1.70 to 2.08 at `Fast`.

### Quantizer fast path

A/B run 48086902532 (dispatch, PR #102, `base` 51d8e32, `speeds` default,fast): `quantize`
skips the division for coefficients inside the dead zone, the zero fills that `forward` and a
full scan overwrite are gone, and the reconstruction SSE works on whole rows. The output bytes
are the same. Each job encodes every photograph with both builds on the same runner, the order
alternating; median over the 5 photographs, seconds per image:

| arch | speed | threads | CPU | base | this | base / this |
|---|---|---|---|---|---|---|
| x86_64 | Default | 1 | Xeon 6975P-C | 92.8 s | 92.4 s | 1.005 |
| x86_64 | Default | 4 | Xeon 6975P-C | 39.2 s | 38.5 s | 1.018 |
| x86_64 | Fast | 1 | EPYC 9V74 | 34.0 s | 33.4 s | 1.018 |
| x86_64 | Fast | 4 | EPYC 7763 | 19.4 s | 18.9 s | 1.025 |
| aarch64 | Default | 1 | Neoverse-N2 | 79.1 s | 77.9 s | 1.016 |
| aarch64 | Default | 4 | Neoverse-N2 | 22.7 s | 22.5 s | 1.009 |
| aarch64 | Fast | 1 | Neoverse-N2 | 27.5 s | 26.8 s | 1.025 |
| aarch64 | Fast | 4 | Neoverse-N2 | 8.9 s | 8.7 s | 1.014 |

Per photograph the ratio is 0.98 to 1.05 at `Default` and 1.00 to 1.05 at `Fast`: a gain of
about 1% to 2%, near the noise of one photograph.

### Exact speed fixes, part 1

Three changes that leave every output byte as it was (the shares are those of the `video`
profile before them). The bench clip stays 3,765,374 bytes with stream hash 9f76f081e865ae85,
as on main. Neoverse-N2 (enc-bench runs 50154821899 and 50167640970 against run 50130499337 of
main): 1 thread 426.56 to 395.02 and 394.38 min per min (-7.5%), 4 threads 119.65 to 110.73
(-7.5%). The 1-thread x86_64 cell did not get the Xeon 6975P-C in three tries (EPYC 9V74 and
Xeon 8573C twice); the 6975P-C 4-thread cell is 130.90.

- `rdo::satd_mult` is `isqrt( lambda * 256 )`, taken once per tile (`TileEncoder::satd_mult`,
  `Search::satd_mult`) instead of in every `rdo::satd_cost` (about 4% of the time on x86_64,
  about 1.5% on aarch64).
- `MvCost` keeps the cost of each component magnitude below 64 samples without its sign, built
  with the CDFs of the superblock, so `Search::rate` adds two table entries and two sign costs
  (part of the 2.9% of `Search::rate`).
- `simd::mc::prep` copies the window of a block that crosses the edge of the reference, with
  the oracle's clamp, into a stack patch and runs the kernel on it, instead of the scalar
  oracle (the edge part of the 4.45% x86_64 and 3.37% aarch64 of
  `mc::block_inter_prediction`). The reference planes are not padded, so the ledger is
  unchanged.

Unit tests: `rdo::tests::satd_cost_with_hoisted_mult_is_the_inline_formula`,
`inter::tests::mv_cost_table_matches_write_mv_over_a_range` and
`simd::mc::tests::edge_patch_clamps_at_last_x_and_y` (with `blocks_at_the_edges`).

### NEON forward transform

On aarch64 the forward transform was the scalar `fdct::forward` (17% of the video bench
profile, 1 thread, against 6% on x86_64 with AVX2). `simd::ftx::neon` runs the same flow
graph on 4 `i32` lanes for every size and type the AVX2 kernel takes, and `simd::quant::neon`
runs `quantize` with `vdivq_f32` for scan lengths that are a multiple of 4; anything else takes
the scalar code. Both are bit-identical to it (`ftx::tests::every_size_type_and_depth`,
`random_blocks_match_scalar` and `vector_finish_matches_scalar`;
`quant::tests::quantize_matches_scalar`, `dead_zone_edges_and_eob`), so the streams do not
change. Bench clip (enc-bench run 50180668339 against run 50154821899, both after part 1 of
the exact speed fixes): 3,765,374 bytes and stream hash 9f76f081e865ae85 as before; Neoverse-N2
1 thread 395.02 to 348.06 min per min (-11.9%), 4 threads 110.73 to 98.07 (-11.4%).

### Model-based RD

`Prune::MODEL` (docs/inter-encoder.md step 10 (d)) runs the residual trial of the inter search
only for the 2 distinct keys of least SATD score; every other key keeps its skip cost. It
changes the stream (bench clip -1.09% bytes at `Default`, -0.63% at `Fast`) and passes the gates
of a gated rule at both speeds. Video bench, 7065 (the rule off) against 7097 (on) in one
process: s per inter frame (mean), and in brackets min per min of 1080p30 (key frame included):

| speed | Xeon 6975P-C 1t | Xeon 6975P-C 4t | Neoverse-N2 1t | Neoverse-N2 4t |
|---|---|---|---|---|
| `Default` | 10.306 to 6.894 (-33.1%) [307.65 to 206.97] | 4.384 to 3.086 (-29.6%) [130.80 to 92.49] | 11.697 to 8.027 (-31.4%) [349.12 to 240.84] | 3.291 to 2.305 (-30.0%) [98.14 to 69.06] |
| `Fast` | 3.532 to 2.055 (-41.8%) [104.98 to 61.39] | not run on the 6975P-C in 3 tries: EPYC 9V74 1.575 to 0.986 (-37.4%), EPYC 9V45 1.083 to 0.673 (-37.9%) | 4.354 to 2.431 (-44.2%) [129.40 to 72.65] | 1.177 to 0.671 (-43.0%) [34.98 to 20.05] |

Coded residual trials fall from 63.6 M to 9.15 M at `Default` and from
10.9 M to 1.33 M at `Fast`; the trials run stay the same.

### 16x16 rectangles

`Prune::RECT16` (docs/inter-encoder.md step 10 (e)) tries `HORZ` and `VERT` at 16x16 only where
the split's 8x8 blocks merge in pairs. It changes the stream at `Default` (bench clip -5.81%
bytes) and passes the gates of a gated rule; `Fast` tries no rectangle inside the frame, so its
stream does not change. Video bench, 7097 (the rule off) against 15289 (on) in one process, at
`Default`: s per inter frame (mean), and in brackets min per min of 1080p30 (key frame
included):

| speed | Xeon 6975P-C 1t | Xeon 6975P-C 4t | Neoverse-N2 1t | Neoverse-N2 4t |
|---|---|---|---|---|
| `Default` | 6.898 to 5.427 (-21.3%) [207.09 to 163.69] | 3.142 to 2.499 (-20.5%) [94.19 to 75.25] | 8.049 to 6.349 (-21.1%) [241.51 to 191.37] | 2.327 to 1.879 (-19.3%) [69.72 to 56.50] |

### Reference pre-rank

`Prune::REFRANK` (docs/inter-encoder.md step 10 (f)) skips the integer search past the seeds on
the reference other than LAST whose best seed scores highest, when a block has more references
than `new_refs`. It changes the stream (bench clip -0.14% bytes at `Default`, +0.29% at `Fast`)
and passes the gates. Video bench, 15289 (the rule off) against 31673 (on) in one process: s
per inter frame (mean), and in brackets min per min of 1080p30 (key frame included). The 4
thread cells ran on no reference CPU in 3 tries (`Default`: Neoverse-V3 -2.4% each time, Xeon
8573C -3.2%, EPYC 9V45 -3.6%, EPYC 7763 -3.0%):

| speed | Xeon 6975P-C 1t | Neoverse-N2 1t |
|---|---|---|
| `Default` | 5.456 to 5.225 (-4.2%) [164.59 to 157.78] | 6.388 to 6.160 (-3.6%) [192.52 to 185.79] |
| `Fast` | not on it (EPYC 7763 2.672 to 2.599, -2.7%) | 2.408 to 2.348 (-2.5%) [71.99 to 70.22] |

## Earlier runs

2026-11-23, main 49f2864 (old bench, 24 streams, 100 frames, `.yuv` written by av1-rs only):
dav1d 200 ms / av1-rs 1005 ms with one thread (5.0x); dav1d 115 ms / av1-rs 1134 ms with
default threads (9.9x; these streams have one tile).

The push benches of the #32 merge (3686fe1, run 45534769417) and the #33 merge (ab67402, run
45544772498) were cancelled. 10c1f47 (run 45550778331) is the first clean post-merge record after
both.
