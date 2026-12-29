# Fuzzing

`tests/fuzz` is a cargo-fuzz crate (`cargo +nightly fuzz run --fuzz-dir tests/fuzz <target>`).
The last input byte holds the options; an input that starts with an IVF header is split into
its temporal units. Seeds: the parity corpus (`run.sh seeds`). The encoder targets read their
options from the first bytes and take no seeds.

| Target | Entry point |
|---|---|
| `probe` | `av1::probe`: OBU framing, sequence, frame and tile group headers; then one `HeaderReader::read_unit` per temporal unit (IVF frames, or the units `split_temporal_units` cuts) until the first error; inter frame headers included, so a corpus stream is read to its end |
| `avif` | `av1::decode_avif`: isobmff-rs item graph, av1C, grid assembly, alpha (option bits: 2 threads, `apply_transforms`) |
| `decode` | `Decoder::decode_temporal_unit` on every temporal unit, inter frames included (profile 1 and 2 up to the first inter frame; option bits: Annex B, 2 threads, no film grain) |
| `frames_threads` | `Decoder::decode_temporal_units` with 1, 2, 3 and 8 threads against a loop of `decode_temporal_unit` on one thread: the same frames and the same error, or, when the ledger refused either side (`AllocLimit`: the batch books more), the same frames up to the refusal (option bits: Annex B, no film grain) |
| `encode` | `av1::encode` of a small image with any options and samples; the output decodes to one frame, the encoder's reconstruction |
| `encode_video` | `VideoEncoder` on up to 8 small frames (4 of at most 48 a side at `Slow` or with a rate cap) with any options (hierarchy, rate cap), forced key frames and flushes; the units decode to the encoder's reconstructions of the frames it took |
| `simd_lf` | `av1::fuzzing::lf`: one loop filter edge run, every SIMD tier against scalar |
| `simd_grain` | `av1::fuzzing::grain`: the film grain blend kernels (`simd::grain`), every tier against scalar |
| `simd_lr` | `av1::fuzzing::lr`: one loop restoration block (bit depth, size, taps, self guided set and weights, window), every tier against scalar |
| `simd_cdef` | `av1::fuzzing::cdef`: CDEF direction and filter kernels, every tier against scalar |
| `simd_ipred` | `av1::fuzzing::ipred`: intra prediction, palette, CFL and the intra edge filter on every SIMD tier against scalar (first byte picks the kernel) |
| `simd_itx` | `av1::fuzzing::itx`: one inverse transform + add block (size, type, bit depth, coded region, coefficients, samples) on every tier against scalar |
| `simd_ftx` | `av1::fuzzing::ftx`: one forward transform block (size, type, bit depth, residual of any value) on every tier against scalar |
| `simd_satd` | `av1::fuzzing::satd`: one residual block (size, bit depth, samples within the bit depth, sometimes a slice one sample short) on every tier against scalar |
| `simd_mc` | `av1::fuzzing::mc`: one block of the translational motion compensation (size, position inside, across or past the plane's edges, phases, filters, 8 or 10 bit, rounding) on every tier against scalar |
| `simd_quant` | `av1::fuzzing::quant`: one quantize block and one dequantization region (transform size, quantizers, coefficients of any magnitude and sign, sometimes a slice one sample short) on every tier against scalar |
| `simd_threads` | `av1::fuzzing::threads`: the threaded frame wrapup on a frame built from the input (format, bit depth, superres, filter parameters, mode info, samples) with 1, 2 and 3 threads; the outputs must be equal |
| `simd_entropy` | `av1::fuzzing::entropy`: the symbol reader against the spec's bit by bit reader on every tier, and the CDF adaptation of every tier against scalar |
| `simd_alloc` | `av1::fuzzing::alloc`: a `Decoder` that reuses its buffers and gets its frames back with `recycle`, against one that keeps no frame state (family `alloc` has no SIMD tiers) |

Each SIMD kernel family adds a cross-tier target `simd_<family>`: it calls
`av1::fuzzing::<family>` (feature `fuzzing`, enabled only by the fuzz crate), which builds kernel
inputs from the bytes, runs every available tier and asserts that each output equals the scalar
output.

`.github/workflows/fuzz.yml`: weekly (Thursday 12:23 UTC) and on dispatch, on GitHub-hosted
runners, up to eight jobs at a time, `-rss_limit_mb=2048 -malloc_limit_mb=512`, crashers
uploaded as artifacts.

Every target runs on x86_64 (`ubuntu-24.04`), and each `simd_*` target runs again natively on
aarch64 (`ubuntu-24.04-arm`; the same Dockerfile stage `fuzz`, ASan included), so the NEON tier
is compared with scalar. The dispatch input `only` picks one target. A hosted x86_64 runner does
not always have AVX-512, and a `simd_*` target compares the AVX-512 tier only where the CPU has
it: each job prints the CPU first, and the dispatch input `avx512` stops an x86_64 job at once
on a runner without AVX-512 (dispatch again). The arm64 artifacts are
`crashers-arm64-<target>` and `corpus-arm64-<target>`.

The corpus builds up across runs in the `corpus-<target>` artifacts, kept 90 days (the Actions
cache evicted it between weekly runs). Each job restores the newest one of its branch or `main`
with `tests/fuzz/restore-corpus.sh` (test: `sh tests/fuzz/restore-corpus-test.sh`); an arm64
target with none of its own starts from the x86_64 corpus of the same target. After 90 days
without a run a target starts from the seeds again, with a `No corpus` warning.

`max_total_time` (default 600 s) is mutation time: it counts from `INITED`, when every seed and
corpus input has run once, so a larger corpus makes a job longer and takes no mutation time. The
job then ends libFuzzer with SIGUSR1 (test: `sh tests/fuzz/mutate-time-test.sh`). The job summary
gives the seconds to `INITED`; from 1800 s on the run warns `Slow seeds`: minimize the corpus or
the seeds before it reaches the job's time limit. The `plan` job runs both script tests first.

Before the move to hosted runners the arm64 jobs ran under qemu-user, without a sanitizer, and
`simd_threads` restarted every 1800 execs because qemu-user 7.2 kept about 280 KB of RSS per
exited guest thread (fuzz runs 45490215220 and 45519136759). Native runs need neither.

## Runs on main

| Date | Commit | max_total_time | Targets | Fuzz hours | Crashes | Runs |
|---|---|---|---|---|---|---|
| 2026-11-23 | a5cb385 | 900 s | 3 | 0.75 | 0 | probe 9,965,781 / decode 7,930 / avif 4,341 |
| 2026-11-26 | 70a9212 | 900 s | 2, x86_64 and arm64 | 1.0 | 0 | simd_cdef 4.6M x86_64 / 4.4M arm64, simd_lf 15.5M x86_64 / 18.7M arm64 (runs 45907052285, 45907055157) |
| 2026-11-27 | 028d393 | 900 s | all 13, 22 jobs (simd_* also arm64) | 5.5 | 0 | run 45956868631, x86_64 / arm64: probe 2.32M, decode 5,698, frames_threads 2,314, avif 2,878, simd_lf 10.9M / 18.8M, simd_grain 14.7M / 9.0M, simd_lr 490K / 581K, simd_cdef 5.29M / 4.55M, simd_ipred 5.53M / 6.30M, simd_itx 3.46M / 5.03M, simd_threads 23,785 / 30,323, simd_entropy 37,804 / 96,678, simd_alloc 197,728 / 189,529 |
| 2026-11-27 | ac5e3c4 | 900 s | all 13, 22 jobs (simd_* also arm64), after the speed PRs #67-#73 | 5.5 | 0 | run 45998086602, x86_64 / arm64: probe 2.86M, decode 7,057, frames_threads 4,389, avif 3,664, simd_lf 14.3M / 16.3M, simd_grain 13.0M / 9.13M, simd_lr 539K / 595K, simd_cdef 5.18M / 4.37M, simd_ipred 4.18M / 4.45M, simd_itx 2.48M / 5.07M, simd_threads 11,321 / 33,194, simd_entropy 87,485 / 124,984, simd_alloc 173,188 / 185,551 |

`decode` and `avif` run whole frames under ASan, so they do few runs per second.
