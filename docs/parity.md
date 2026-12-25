# Parity

The AV1 spec requires a bit-exact decoder. The C reference decoders run in CI only, as oracle
tools, never as crate dependencies (.github/ci/Dockerfile, stages `oracles`, `parity`):

- dav1d 1.0.0 (Debian bookworm `dav1d`) on every stream: `dav1d --threads 1 --filmgrain 1
  -o <s>.yuv` (with `--limit N` for profile 1 and 2).
- aomdec 3.6.0 (bookworm `aom-tools`) on the libaom test vectors: `aomdec --rawvideo` (with
  `--limit=N` for profile 1 and 2).
- The per-frame md5 that libaom publishes with each test vector (`<vector>.md5`, one line per
  frame; 4:2:0 only, as the md5 always covers three planes).
- avifdec 0.11.1 (bookworm `libavif-bin`, libavif with dav1d) on the AVIF files:
  `avifdec --jobs 1 <file> <s>.y4m`.
- avifdec-new: avifdec of libavif v1.4.2 (commit `c5240fc79fe5c2407e10afd35f5505ef6333ea49`),
  built from github.com/AOMediaCodec/libavif in the Dockerfile stage `avifdec-new` with bookworm's
  `libdav1d-dev` (dav1d 1.0.0) as its only codec, on the same AVIF files with the same command.
  libavif 1.1.1 and later follow the `dimg` order and refuse an item used in two `dimg` boxes.

Every profile 0 stream and AVIF item decodes whole, inter frames included. A profile 1 or 2
stream stops at its first inter frame with `Error::InterFrame` (class `inter`); for those, `N`
is the number of frames av1-rs outputs. Any other error on a corpus stream fails the gate. The
gate also compares `--threads 1` with the default threads.
Job `parity` runs it on x86_64 (`ubuntu-24.04`); job `parity-arm64` runs the same gate natively
on aarch64 (`ubuntu-24.04-arm`, the bookworm arm64 builds of the same oracles), with the NEON
tier and with the scalar tier.

`examples/oracle.rs` writes `<stem>.yuv` (frames concatenated, planes Y U V, visible size,
8-bit as bytes and higher depths as little-endian u16; the dav1d `.yuv` layout), `<stem>.frames`
(one line per frame: `W H bitdepth layout`), `<stem>.err` (the error class) and, for a stream,
`<stem>.exits` (below).

`examples/oracle.rs` also takes `.avif` files (`av1::decode_avif`; the alpha image goes to `<stem>.alpha.yuv`).
`examples/avifx.rs` is a CI-only extraction tool, not part of the library: `avifx <out-dir> <file.avif>...` writes every AV1 coded item reachable from the primary image (itself, its grid tiles, its alpha item and the alpha's tiles) as `<out-dir>/<stem>.item<id>.obu`, the `av1C` configOBUs followed by the item data, a Section 5 stream that dav1d and aomdec read.

## Frame counts

Gate `frames`: every stream and AVIF item outputs exactly the frames that
`tests/parity/stream-counts.txt` (written by `run.sh info`, below) gives it:

- profile 0, one layer: its shown frames;
- profile 0, layered (`operating_point_idc[0]` != 0, read by `oracle --info`): one frame per
  temporal unit with a shown frame (the highest spatial layer) by default, and its shown frames
  with `--all-layers`;
- profile 1 and 2: its shown frames before the first inter frame.

The total, 2033 frames, is the floor of the frames compared against dav1d.

## Layered streams

The layered inputs (those whose `operating_point_idc[0]` is not 0, among them the `svc-L2*`
streams and the Xiph AVIF items) are decoded again with `--all-layers`, with one thread and
with default threads, and that output is compared with dav1d, which outputs every spatial layer.
The default output (the highest spatial layer of each temporal unit) is compared with aomdec
and, for the libaom vectors, the published md5. A layered
name whose `operating_point_idc[0]` is 0 would output every shown frame by default; it is
compared with dav1d only (risk 5 of docs/inter-decode.md).

The extracted items are decoded at operating point 0. The AVIF files are decoded as libavif
decodes them: `quebec_3layer_op2.avif` has `a1op` 2 (and `lsel` 0xFFFF), so its file is decoded
at operating point 2, the highest spatial layer of that point, and compared with avifdec; its
`.item1.obu` (operating point 0) is compared with dav1d and aomdec.

## Tile exit report

The exit process of the symbol decoder (spec 8.2.4) requires a trailing one bit and zero padding
after the last symbol of each tile. By default av1-rs does not refuse a tile that breaks it,
because dav1d 1.0.0 decodes such a stream: it only refuses a read well past the end of a tile
(`src/decode.c`). libaom v3.6.0 enforces the check (`check_trailing_bits_after_symbol_coder` in
`av1/decoder/decodeframe.c`), and the frame fails with "Failed to decode tile data". With
`Options::tile_exit_check` av1-rs does the same: a frame with a failed tile is `Error::Invalid`
and the slots it refreshes become invalid, and its tiles are not in the report.

`run.sh full` reports it. `examples/oracle.rs` writes `<stem>.exits`: `tiles failed`, the tiles
of the frames it decoded and how many of them failed the check. Gate `exits`, for every stream
and AVIF item that is compared with dav1d: at least one tile was counted, and no tile failed.
For a stream with a failed tile, the gate runs aomdec on the whole stream (no `--limit`) and
says whether it decodes it (a bug of av1-rs) or rejects it too. Only a stream that aomdec
rejects may become an exception; there is none, so the gate has no exception list.
`summary.md` has the totals.

## Header pass

`run.sh info`, run after `run.sh full` by the same jobs, reads the headers of every stream and
AVIF item to the end (`oracle --info`, `HeaderReader`) and checks:

- no error on any input, class `inter` included (`info-err`; the `poc_*` files are left out);
- the first shown frame has the size in the header of dav1d's y4m, and the y4m of the whole
  stream (no `--limit`) is as long as the shown frames together, each with its own size
  (`info-dav1d`);
- a libaom vector shows as many frames as its `.md5` has lines (`info-md5`). `svc-L2*` is left
  out: libaom outputs one of the two layers, `HeaderReader` reports both.

Floors: 289 streams, 238 AVIF items and 238 vectors with a `.md5`. The second table of
`summary.md` has the result and the `operating_point_idc[0]` of the layered streams.
`stream-counts.txt` in the report has, per input, the profile, the coded frames, the shown frames,
the temporal units with a shown frame and the shown frames before the first inter frame.

The pass proves the header elements up to the frame size: an error after it stays inside one
header, because the next one starts at an OBU boundary. The unit tests of `src/header.rs` check
the rest, with the bit position at the end of hand-built headers.

## Corpus

`tests/parity/corpus.txt`, fetched once into the BuildKit cache mount `id=av1-rs-data` and
checked against pinned upstream hashes (no hash is computed by us):

| Set | Files | Pin | Licence |
|---|---|---|---|
| libaom test vectors (`storage.googleapis.com/aom-test-data`) | 240 streams + their `.md5` | sha1 from libaom `test/test-data.sha1` at aom `04fc2a69e977` | BSD-2-Clause + AOM Patent License 1.0 (libaom) |
| dav1d-test-data (features, film grain, intra, issues, resize, svc, 10/12-bit features) | 49 streams | git blob id at `61afa1ce` | dav1d project, BSD-2-Clause |
| AVIF samples: av1-avif (Link-U, Xiph) and libavif test files (`tests/parity/corpus.txt`) | 151 files | pins in `corpus.txt` | av1-avif: Link-U CC-BY-SA-4.0, Xiph CC-BY-SA-3.0; libavif `tests/data`: BSD-2-Clause, Kodak unrestricted, CC-BY-3.0 (per file, see the pinned repositories) |

Not used: the AV1 Argon streams (no licence is stated: the generator repository says "All
rights reserved" and AOM's announcement gives no terms), the two libaom `.mkv` vectors (dav1d has
no Matroska input; dav1d-test-data has the same streams as IVF).

## Results

Last green run on `main`: ci run 45722022366 (b023b55, 2026-11-25, GitHub-hosted runners). `parity` (x86_64) and `parity-arm64` (aarch64, natively, the full gate) each: 679 inputs, 604 frames; 289 streams and 238 AVIF items bit-exact against dav1d, 518 inputs against aomdec, 236 libaom vectors against the published md5, 133 AVIF files against avifdec and 134 against avifdec-new; every gate green, `--threads 1` equal to the default threads.

Since step 7b of docs/inter-decode.md (inter frames on by default) every profile 0 stream and item decodes whole, and the layered inputs are compared as "Layered streams" says. The first green run of the branch (ci run 49470048395, b331dae, `parity` and `parity-arm64`): 679 inputs, 2033 frames; 289 streams and 238 AVIF items against dav1d (13 layered, with every layer), 527 inputs against aomdec, 238 against the published md5, 138 AVIF files against avifdec and 139 against avifdec-new (the Xiph files, which stopped at their first inter frame before, now decode; `quebec_3layer_op2` at the operating point of its `a1op`); 3129 tiles, none failed the exit check.

The `parity` job on `main` gates: 289 streams (240 libaom + 49 dav1d-test-data) against dav1d, and against aomdec and the published md5 where those apply, and 151 AVIF files against avifdec and avifdec-new (a file an avifdec cannot decode must be listed in `tests/parity/avifdec-known-failures.txt` or `tests/parity/avifdec-new-known-failures.txt`, and a listed file that decodes fails the gate as a stale entry) plus every coded item against dav1d and aomdec. The `tiers` gate decodes every input again with `AV1_SIMD=scalar` and `AV1_SIMD=avx2` (on aarch64 `AV1_SIMD=scalar` only) and compares the output with the best tier byte for byte. On x86_64 the best tier is AVX-512 only when the hosted runner has it, else AVX2, so a run on a runner without AVX-512 gates no AVX-512 kernel (the job then has a "No AVX-512" warning; docs/safety.md). `run.sh` fails the job if fewer than 289 streams or 151 AVIF files are present, or if fewer than 289 streams, 238 extracted AVIF items, 2033 frames, 138 AVIF files against avifdec or 139 against avifdec-new were actually compared (items are counted apart from streams). The exact counts of compared frames, streams and files are the first lines of the job `summary.md`; the known differences are listed below. Pin the floors in `run.sh` from the latest green run.

## Encoder

The `enc-oracle` job (`/ci` on a PR and `workflow_dispatch`) checks the encoder against dav1d and aomdec. `examples/encx.rs` (`--features fuzzing,unstable-video`) encodes the synthetic images of `tests/encode.rs` (a flat image, noise at odd sizes in 4:2:0, 4:4:4 and monochrome, 8 and 10 bit, three qualities, photo-like gradients, the structured images of the RD test (gradient, edge, stripes, box) in 4:2:0 8-bit and 4:4:4 10-bit, one image of two tile columns), each at every `Speed` (`Slow` and `Fast` with the suffixes `_slow` and `_fast`), plus one 96x72 4:2:0 8-bit image at `Fast` whose `.obu` is written by `encode_with_metadata` with metadata OBUs (types 6, 6 empty, 1, 2, 4) before the frame, and whose `.recon.yuv` is the reconstruction without metadata, so both decoders must skip the metadata and give the same picture, and writes `<name>.obu`, the whole temporal unit as a low-overhead OBU stream, and `<name>.recon.yuv`, the encoder's reconstruction. `tests/parity/enc-oracle.sh` decodes each `.obu` with `dav1d --demuxer section5 -o x.yuv` and `aomdec --rawvideo -o x.yuv` (it detects a raw OBU stream; it has no `--obu` flag in 3.6.0) and compares both outputs byte for byte with the reconstruction (`cmp`); any difference, any failed decode, or fewer than 433 files compared fails the job. The sample layout is that of the decoders' `.yuv` output: planes Y, U, V one after the other, visible size only, 8-bit samples as bytes, 10-bit samples as little-endian 16-bit words, and monochrome writes the Y plane only (dav1d writes Y only for I400, and `aomdec --rawvideo` does the same; the neutral chroma planes are written only for y4m output). The number of files compared is the first line of the job summary.

`encx` also writes video streams of the video encoder (`unstable-video`, docs/inter-encoder.md) as `v-<name>.obu`, the temporal units one after another, and `v-<name>.recon.yuv`, the reconstruction of every frame in order in the layout above. 14 streams code every block of an inter frame as `skip` with `GLOBALMV` on `LAST_FRAME` (the test hook `DebugHooks::inter_skip`): key frame, inter, inter (K P P) at 64x64, 65x33 and 200x120, 4:2:0 and monochrome, 8 and 10 bit; K P K P at 96x72; K P P in two tile columns at 256x192. 45 streams code their inter frames by the encoder's search (no hook), on the moving contents of `tests/encode.rs` (`shift`, whole samples per frame; `frac`, a pattern on the quarter-sample grid moved by 3/4 and 1/2 sample per frame; `noise`, moving noise plus new noise per frame; `cut`, a cut to another image at frame 2; `block`, a block moving over a still background; `pan`, vectors past each frame edge): K P P P at 128x96 of each content in 4:2:0 and monochrome, 8 and 10 bit at `Default` (24), of each content in one of the four formats at `Slow`, `Quick` and `Fast` (18, suffixes `_slow`, `_quick`, `_fast`, each speed in every format), `frac` and `pan` at 65x33 4:2:0 8-bit at `Slow` (2, odd size; 4x4 blocks, and with them the sub-8x8 chroma rule, only where the `Slow` search picks them: the edge splits stop at 8x8), and K P K P of `block` at 128x96 (1). 3 streams of 40 frames at 128x96 `Default` (suffix `_40f`; docs/inter-encoder.md step 6, every reference slot of 4.1 in use: LAST, LAST2, LAST3 and GOLDEN, two golden refreshes) of `returning` (noise that comes back every 16 frames, the golden interval, a moving texture between) in 4:2:0 8-bit, `frac` in 4:2:0 10-bit and `pan` in monochrome 8-bit. 3 streams at 128x96 `Default` for the average compound and skip mode of docs/inter-encoder.md step 7: `grain` (a still texture under grain new in each frame, which the average of two references predicts better than either) in 4:2:0 8-bit and monochrome 10-bit, 6 frames each, and `still` (the still texture, coded mostly as skip mode, with the filters and `MFMV` off, `Prune::DEFAULT` without `Prune::FILTERS` and `Prune::MFMV` (953): no switchable filters, no `enable_ref_frame_mvs`) in 4:2:0 10-bit, 5 frames. 1 stream at `Slow` for the inter transforms of docs/inter-encoder.md step 9 (`dots_128x96_420_8b_slow`, 4 frames). 3 streams with the switchable interpolation filters of docs/inter-encoder.md step 10 (`Prune::FILTERS` set explicitly, suffix `_filters`), 6 frames each of `frac` under noise new in each frame: 128x96 4:2:0 8-bit at `Default`, 10-bit at `Slow`, and 256x192 8-bit at `Default` in two tile columns (a searched multi-tile stream); `encx` prints the blocks all `v-` streams code with each filter (every stream switches filters, `Prune::DEFAULT`) and fails when `EIGHTTAP_SMOOTH` or `EIGHTTAP_SHARP` is never coded. 3 streams with the CDF inheritance of docs/inter-encoder.md step 10 (a1) (`Prune::CDFS`, set explicitly although it is in the default rules now: code with LAST's CDFs, decide on the default ones; suffix `_cdfs`): `frac` at 128x96 4:2:0 8-bit `Default` (8 frames), `frac` at 128x96 monochrome 10-bit `Slow` (6) and `quads` (the `quads` image of `tests/encode.rs`, moving 2 samples across per frame) in 2x2 tiles at 256x192 4:2:0 8-bit `Default` at quality 40 (6), for pass 2 where the CDEF search picks `cdef_bits` above 0. 2 streams with the temporal motion vector projection of docs/inter-encoder.md step 10 (b) (`Prune::MFMV` set explicitly although it is in the default rules now, suffix `_mfmv`; the sequence header has `enable_ref_frame_mvs` and every inter frame `use_ref_frame_mvs`), 18 frames each so that the projection from LAST is reached: `frac` at 128x96 4:2:0 10-bit `Default` and `frac` under noise in two tile columns at 256x192 4:2:0 8-bit `Default` (a searched multi-tile stream whose tiles share the motion field); `encx` prints the frames coded with `use_ref_frame_mvs` and the blocks whose motion vector stack the projection changed, and fails when either is 0. That is 74 streams and 438 frames; `encx` prints both counts after its image counts. The script decodes each `v-` stream whole, the same way (both decoders write every frame into the one `.yuv` file), and compares the whole output; fewer than 74 `v-` streams compared (`MIN_V`, counted apart from the 433 image files) fails the job. Pin `MIN_V` from the first green run.

## Encoder quality

The `quality` job (`/ci` on a PR, unless the PR changes nothing the quality jobs read, and
`workflow_dispatch`; 6 jobs `quality-shard` run its encodes, `ENCQ_SHARD`, and it merges their
results) gates the default `quality` (docs/encoder.md, "Quality gate: what is measured").
The job `enc-corpus` fetches the photographs of `tests/parity/enc-corpus.txt` once with
`tests/parity/fetch.sh`, which checks each SHA-256, into the Actions cache (only on a cache
miss; the key is the hash of the list, its URLs and hashes); every quality job restores them
and binds them at `/data` through the build context `encdata`, in a build with no network,
where `fetch.sh` hashes each file again: a stale or partial cache fails the build (it cannot
fetch), and the video gate also fails on a clip count other than 50. Then
`tests/parity/enc-quality.sh` runs `examples/encq.rs` on each photograph cut to its central
512x512: Y'CbCr BT.601 full range, encoded at `Speed::Default` at qualities 60 to 90 in steps of
5 (the default is one of them), 4:2:0 and 4:4:4, decoded by dav1d, converted back to RGB and
scored by `ssimulacra2` (libjxl v0.11.2) against the PNG. `aomenc --allintra --cpu-used=6
--end-usage=q` encodes the same Y4M at `--cq-level` 4 to 40 in steps of 4; our bytes over
aomenc's at the same score (aomenc's bytes interpolated linearly between the two cq levels that
bracket our score) are listed per bit depth and layout. Alpha: three synthetic masks (edges,
gradient, text, 512x512) and the luma of each photograph, encoded as `Mono`, PSNR against the
source plane.

The job fails when a corpus line is not SHA-256 with a CC0-1.0 or public-domain licence and the
page that states it, when any encode, decode or score fails, when fewer than 30 8-bit or 10
16-bit photographs (plus the 3 masks for alpha) are scored at the default, or when at the
default the 5th percentile SSIMULACRA2 is below 80 for 8 or 10 bit, 4:2:0 or 4:4:4, or the 5th
percentile alpha PSNR is below 45 dB for 8 or 10 bit. Percentiles are nearest-rank (p5 is the
`ceil(n / 20)`-th lowest).

`quality-quick` runs the same script with `ENCQ_SPEED=quick` (built with the Dockerfile ARG): the
same gates, no aomenc sweep, and `-` in the bytes column.

| Set | Files | Licence |
|---|---|---|
| Wikimedia Commons photographs (`tests/parity/enc-corpus.txt`) | 32 8-bit PNG (encoded at 8 bit; nine of 11 to 13 MP, three greyscale), 10 16-bit PNG (encoded at 10 bit) | 28 CC0-1.0, 14 public domain, per file with its Commons page |

## Encoder video quality

The `quality-video` job (`/ci` on a PR and `workflow_dispatch`) gates the video encoder
(`unstable-video`, docs/inter-encoder.md section 6.1) at the default quality. Per bit depth
(matrix `depth` 8 and 10, in parallel) it is n shard jobs `quality-video-shard` (n = 5 for one
spec) and one merge job `quality-video`, each the Dockerfile target `quality-video-report`
with the build-arg `ENCQ_VIDEO`, which runs `tests/parity/enc-quality.sh` in its video mode.
A shard job (`ENCQ_SHARD=<i>/<n>`) codes and scores the clips on the 0-based lines r of the
run list (the clips after `ENCQ_HALF`) with r mod n = i, applies no gate and uploads its
result lines as the artifact `quality-video-shard_<depth>_<spec>_<i>`. The merge job
(`ENCQ_SHARD=merge/<n>`) reads those artifacts through the build context `shards` in place of
coding the clips, then runs everything below (the key_interval 1 rerun, the hash checks, the
gates, the summary); a missing shard fails the gate. Each job checks only the photographs of
its bit depth from `tests/parity/enc-corpus.txt` (the 32 `enc/8` files, or the 10 `enc/16`
files), restored from the Actions cache of `enc-corpus` ("Encoder quality" above); no new
file and no new download.

Clips: `examples/encq.rs vclip` builds 30 frames at 30 fps from whole photographs (no crop),
with integer arithmetic only, so every run gives the same frames: `pan` (a window moved by 3.25
and 1.25 samples per frame, so whole and fractional positions), `zoom` (integer bilinear
resampling, the step from 1 down to 3413/4096 about the centre), `noise` (a still window plus
new uniform noise every frame, grey, -3 to 3 code values at 8 bit and that times 256 in the
16-bit source: a standard deviation of 2 code values at 8 bit and 8 at 10 bit), `cut` (the pan
of photograph A, then from frame 15 that of photograph B) and `slide` (a centred half-size crop
of B moving over a still window of A). 8-bit clips come from the 8-bit PNGs, 10-bit clips from
the 16-bit PNGs. 640x360: the first 8 photographs (list order) of at least 800x450, each in the
5 motions; 1280x720: the first 2 of at least 1600x900; photograph B is the next photograph of
the same set. That is 50 clips and 1,500 frames per bit depth.

Measure: as the still job measures a photograph ("Encoder quality" above). Each clip is
converted to Y'CbCr BT.601 full range, coded 4:2:0 by `VideoEncoder` at `Speed::Default`, the
default quality and `key_interval` 60 (one key frame per clip) with one thread per clip (the
clips run in parallel, one per CPU; the bytes do not depend on the thread count), decoded whole
by `dav1d --demuxer section5`, each frame converted back to RGB (`encq torgbn`) and scored by
`ssimulacra2` against its source frame.

The job fails when, over all frames of its bit depth, the minimum SSIMULACRA2 is below 60 or the
1st percentile (nearest rank, the `ceil(n / 100)`-th lowest) below 70; when fewer than 1,500
frames are scored or fewer photographs than the sets need are large enough; when any encode,
decode or score fails or a corpus line is not SHA-256 with its licence; or when the hash of the
first 640x360 `pan` clip's frames (FNV-1a over the RGB samples, printed by `encq`) differs from
its pin, `VHASH8` or `VHASH10` in the script (not checked while empty; pin each from the first
green run), or from the hash of the same clip built again in another process (`encq vy4m`).
The summary gives per set (all frames, each size, each motion) the minimum, 1st
percentile, mean, largest drop of the score from one frame to the next (with its clip and
frame; a cut can carry it), the mean bytes of key and inter frames, bits per pixel and bytes,
then the 10 clips with the lowest minimum and the time of each phase. When a floor fails, the
clips with a frame below it are coded again at `key_interval` 1 (all intra) and scored; a clip
whose all-intra coding also fails its floor is listed as a content error of the clip (to be
fixed in the clip), else as an encoder failure. The job fails in both cases.

Two dispatch inputs of `ci` tune and check the pruning rules of docs/inter-encoder.md step 5b;
a dispatch that sets either skips `parity`, `parity-arm64`, `enc-oracle`, `quality` and
`quality-quick`. `video_prune` is a comma-separated list of prune specs (`default`, `<rules>`,
`<rules>-<intra_margin>` or `<rules>-<intra_margin>-<new_refs>`, `av1::fuzzing::prune_spec`;
`default` is `Prune::DEFAULT`, `523193-8-3` (`261049` is the default without `TWOREFS`, 262144:
at `Fast` `GLOBALMV`, `NEARMV` and the single-reference `NEWMV` only on `LAST_FRAME` and the best
other reference. Without that bit, `129977` is the default without `BESTSUB`, 131072:
at `Fast` only the first reference gets the sub-pixel search, with the quarter step; `64441`
without those and `SUBPEL5`, 65536: the sub-pixel motion search scores 5 points per step, not 8;
`31673` without those and `INTRAPARENT`, `15289` without those and `REFRANK`, `7097` without
those and `RECT16`, `3001` without those and `MFMV`, `2489` without those and `CDFS`, `441`
without those and the filters, `7065` without `BESTSUB`, `SUBPEL5`, `INTRAPARENT`, `REFRANK`,
`RECT16` and `MODEL`), whose bounds a spec of rules alone takes, so `25` is `MODEL`, `NEWREFS`,
`COMPREFS`, `CDFS`, `FILTERS`, `MFMV`, `RECT16`, `REFRANK`, `INTRAPARENT`, `SUBPEL5` and
`BESTSUB` off):
n shard jobs (5 for one
spec, 5 / k for k specs, at least 1) and one merge job per spec and bit depth (job `video-plan`
makes the list and n; empty = `default`), each with the build-arg `ENCQ_PRUNE` (encq is built
with `--features fuzzing,unstable-video`), the merge job's artifact
`quality-video-<depth>-<spec>`. Its `results.txt` also has one `counts` line per clip: the
`iparent` and `itime` values of `encq vclip` with `ENCQ_COUNTS` (no byte changes, not gated).
`video_half` (`even` or `odd`; empty = all) sets `ENCQ_HALF`:
the job runs only the clips of that index parity (the clip index of docs/inter-encoder.md 6.1,
the 0-based position in the job order: 1280x720 first, photographs in list order, motions pan,
zoom, noise, cut, slide), wants 750 frames, and checks the hash pin only when the pinned clip
(index 10) is in the run; the rebuilt-hash check runs on the first 640x360 clip of the run. The
summary gives the spec and the half; a run of all clips has the sets `even` and `odd` beside
`all` in its table, a half run only its own half. `video_speed` (`default`, `quick`, `fast` or
`slow`; empty = `default`) sets `ENCQ_SPEED` for these jobs, so a rule is gated at another speed
with the same specs. `ci` cancels a running dispatch on the same
branch, so all variants go in one dispatch.

The compression sweep of section 6.1 (qualities 55, 70 and 85, the same clips at
`key_interval` 1, and `aomenc`) is not implemented yet: the job has no dispatch input for it
(docs/inter-encoder.md, step 4 "As built").

## Known oracle differences

- Layered streams (`svc-L2T1-2`, `svc-L2T2-2`, the dav1d-test-data `svc-L2*` copies, and the Xiph
  AVIF items, `a1lx` with 2 or 3 spatial layers in one item): dav1d outputs every spatial layer,
  libaom the highest layer of each temporal unit. The `--all-layers` output is compared with
  dav1d, the default output with aomdec and the md5 ("Layered streams" above).
- Superres floor: like libaom and dav1d, the coded width is never below Min(16, UpscaledWidth),
  and superres applies only when the coded and upscaled widths differ (dav1d issue 322; the spec
  text has no floor).
- AVIF (`avifdec` is libavif 0.11.1 from bookworm, `avifdec-new` libavif 1.4.2):
  `sofa_grid1x5_420_reversed_dimg_order` is compared with avifdec-new only, because libavif
  before 1.1.1 ignores the `dimg` order (HEIF says the `dimg` order is the tile order; av1-rs and
  libavif 1.1.1 follow it). `color_grid_alpha_grid_tile_shared_in_dimg` uses one tile item twice
  in `dimg`: av1-rs and avifdec-new must both refuse it (a decode by either fails the gate).
  The libavif `poc_*` files are security reproducers: fuzz seeds, not compared. When an image has
  alpha, avifdec's y4m holds the color planes then the alpha plane, so the gate compares it with
  `.yuv` followed by `.alpha.yuv`. Files an avifdec refuses and av1-rs decodes are listed in
  `tests/parity/avifdec-known-failures.txt` (0.11.1) and `tests/parity/avifdec-new-known-failures.txt`
  (1.4.2: `alpha_noispe`, refused by libavif's strict mode; `color_grid_alpha_grid_shared_tiles`,
  a tile shared by two grids; `sofa_grid1x5_420_dimg_repeat`, a tile repeated in one grid; and
  `clap_irot_imir_non_essential`, `pyramid_pymd`, `seine_sdr_gainmap_gammazero` and
  `supported_gainmap_writer_version_with_extra_bytes`, which the corpus pin (libavif main, newer
  than 1.4.2) has and 1.4.2 refuses; avifdec 0.11.1 decodes and matches them).
  `color_grid_alpha_nogrid` has its alpha items on the grid tiles, not on the grid: libavif >= 1.0
  assembles them into an alpha plane, av1-rs (isobmff-rs `Image::alpha`) and avifdec 0.11.1 return
  none, so against avifdec-new only its color planes are compared.
- `animated_alpha_sample_without_shown_frame`: the second
  sample of its alpha track has no shown frame; av1-rs returns no alpha plane, while both
  avifdecs decode the first frame of the track with its alpha plane, so the file is compared
  through its items only.

## Transforms

`Options::apply_transforms` (off by default; the default returns `clap`, `irot` and `imir` raw) is
checked against libheif 1.23.7 (LGPL-3.0, CI only, never linked into the crate), built in the
Dockerfile stage `c-oracle` with dav1d from bookworm as its AV1 decoder. `tests/parity/c/transform_oracle.c`
decodes the primary image of each file with the transforms applied by libheif and writes it in the
`oracle.rs` layout (`<stem>.yuv`, `.frames`); `tests/parity/transform.sh` (Dockerfile stage
`transform`, job `parity`, artifact `parity-transform`) compares it with `av1-oracle --transforms`
on two sets:

- the corpus AVIF files (the libavif `poc_*` reproducers excluded), some of which carry `clap`,
  `irot` or `imir` (`<stem>.tr` counts the properties);
- files that `avifenc` (libavif 0.11.1 from bookworm) writes in the image: 4:2:0, 4:2:2 and 4:4:4
  at 64x48, 63x47 and 33x17 with no transform, each `irot`, each `imir`, three `clap` rectangles
  (one with an odd origin, which avifenc writes only in 4:4:4) and combinations of the three. A
  combination that avifenc refuses is skipped. The chroma of these files is smooth, with a
  different slope across and down per plane, so a chroma plane left unmirrored or rotated the
  wrong way falls outside the by-position window below (the self-check shows it on every run). A
  shift of one chroma sample stays inside that window: it is caught only for a crop alone, by
  the exact check below. A subsampled crop with an odd origin is checked exactly only by the
  unit test `odd_crop_keeps_420_and_takes_the_chroma_rectangle` (avifenc does not write one).

A file whose only transform is a `clap` (`<stem>.crop` holds the rectangle) must also equal,
sample by sample, that rectangle of av1-rs's raw decode: luma `x, y, w, h`, and chroma with
factors `sx, sy` from `floor(x / sx), floor(y / sy)`, `ceil(w / sx) x ceil(h / sy)` samples (the
rule of isobmff-rs `apply_transforms`). At least `TRANSFORM_MIN_CROP` (4) such crops and
`TRANSFORM_MIN_CHROMA` (20) files compared by chroma position are required. A chroma part that is
not whole (a plane missing) fails the by-position check.

A file passes when the frame line (`W H bitdepth layout`) and every plane are equal. The documented
difference: libheif converts a 4:2:0 or 4:2:2 image to 4:4:4 when the geometry is odd (an odd crop
offset, an odd side that is rotated or mirrored), and av1-rs keeps the chroma format (isobmff-rs
docs/transforms.md; 4:2:2 rotated by 90 or 270 is 4:4:4 in both, but the chroma is interpolated by
libheif). When libheif's chroma format differs from the raw one and av1-rs's is the raw one (or
4:4:4 for raw 4:2:2), only the luma plane is compared with libheif, and it must be equal, or for 8-bit samples when libheif went through RGB (its 4:2:0 to 4:4:4 step refuses some inputs, and the conversion moves the luma to another range and rounds it twice) within 2 of ours or of ours rescaled from studio to full range, `round((v - 16) * 255 / 219)`. The chroma of av1-rs is checked against its own raw decode: the file size of its layout, the same bytes when there is no transform property, the same samples in another order when only rotations and mirrors apply. The chroma is also compared with libheif's by position, after the rotate, mirror or crop (both outputs have the same geometry): every libheif chroma sample, at its luma position, must be within `TRANSFORM_CHROMA_CAP` (3 in 8-bit units, scaled for deeper samples; the generated files stay within 1, the two cropped or mirrored kimono files of the corpus need 3, chroma going through RGB clips more than luma) of the range of the av1-rs chroma samples whose cells touch the 5x5 luma window around it (libheif's bilinear step to 4:4:4 blends neighbouring samples, and an odd crop or mirror shifts av1-rs's chroma by one luma sample); a file whose libheif samples all equal the av1-rs sample of their cell is counted as equal. For RGB files the av1-rs samples rescaled from studio to full range, `round((v - 128) * 255 / 224 + 128)`, may be used too. A missing raw decode fails, and so does an av1-rs layout other than the expected one. At most 29 images (`TRANSFORM_MAX_RGB`) may pass on the RGB tolerance; the per-file class is the artifact `transform-files.txt`. Any other difference fails the gate. The summary lists the counts:
files, compared, with transform properties, exact, luma only (format differs), luma through RGB, and
not compared (both decoders fail, libheif refuses and av1-rs decodes, or av1-rs stops at an inter frame of profile 1 or 2). Floors
(`TRANSFORM_MIN_CORPUS`, `TRANSFORM_MIN_TRANSFORMED`, `TRANSFORM_MIN_GENERATED`) keep a broken tool
from shrinking the gate.

Not covered by libheif: the alpha plane (libheif decodes an alpha item with its own `ipma` list
and does not transform it with its master, which av1-rs does), and the tile-own transforms of a
grid (no encoder here writes them). Both follow the order of isobmff-rs docs/transforms.md and are
covered by the unit tests of `src/avif.rs` and by the `avif` fuzz target (option bit 3).
