# Parity

The AV1 spec requires a bit-exact decoder. The C reference decoders run in CI only, as oracle
tools, never as crate dependencies (.github/ci/Dockerfile, stages `oracles`, `parity`):

- dav1d 1.0.0 (Debian bookworm `dav1d`) on every stream: `dav1d --threads 1 --filmgrain 1
  --limit N -o <s>.yuv`.
- aomdec 3.6.0 (bookworm `aom-tools`) on the libaom test vectors: `aomdec --rawvideo --limit=N`.
- The per-frame md5 that libaom publishes with each test vector (`<vector>.md5`, one line per
  frame; 4:2:0 only, as the md5 always covers three planes).
- avifdec 0.11.1 (bookworm `libavif-bin`, libavif with dav1d) on the AVIF files:
  `avifdec --jobs 1 <file> <s>.y4m`.
- avifdec-new: avifdec of libavif v1.4.2 (commit `c5240fc79fe5c2407e10afd35f5505ef6333ea49`),
  built from github.com/AOMediaCodec/libavif in the Dockerfile stage `avifdec-new` with bookworm's
  `libdav1d-dev` (dav1d 1.0.0) as its only codec, on the same AVIF files with the same command.
  libavif 1.1.1 and later follow the `dimg` order and refuse an item used in two `dimg` boxes.

`N` is the number of frames av1-rs outputs: the leading intra frames of a stream (a stream with
inter frames stops at the first one with `Error::InterFrame`, class `inter`). Any other error on
a corpus stream fails the gate. The gate also compares `--threads 1` with the default threads.
Job `parity` runs it on x86_64 (`ubuntu-24.04`); job `parity-arm64` runs the same gate natively
on aarch64 (`ubuntu-24.04-arm`, the bookworm arm64 builds of the same oracles), with the NEON
tier and with the scalar tier.

`examples/oracle.rs` writes `<stem>.yuv` (frames concatenated, planes Y U V, visible size,
8-bit as bytes and higher depths as little-endian u16; the dav1d `.yuv` layout), `<stem>.frames`
(one line per frame: `W H bitdepth layout`) and `<stem>.err` (the error class).

`examples/oracle.rs` also takes `.avif` files (`av1::decode_avif`; the alpha image goes to `<stem>.alpha.yuv`).
`examples/avifx.rs` is a CI-only extraction tool, not part of the library: `avifx <out-dir> <file.avif>...` writes every AV1 coded item reachable from the primary image (itself, its grid tiles, its alpha item and the alpha's tiles) as `<out-dir>/<stem>.item<id>.obu`, the `av1C` configOBUs followed by the item data, a Section 5 stream that dav1d and aomdec read.

## Tile exit report

The exit process of the symbol decoder (spec 8.2.4) requires a trailing one bit and zero padding
after the last symbol of each tile. av1-rs does not refuse a tile that breaks it, because dav1d
1.0.0 decodes such a stream: it only refuses a read well past the end of a tile
(`src/decode.c`). libaom v3.6.0 enforces the check (`check_trailing_bits_after_symbol_coder` in
`av1/decoder/decodeframe.c`), and the frame fails with "Failed to decode tile data".

`run.sh full` reports it. The parity stage also builds `examples/oracle.rs` with the hidden
feature `unstable-inter` (`av1-oracle-inter`, its own target dir), which writes `<stem>.exits`:
`tiles failed`, the tiles of the frames it decoded and how many of them failed the check. Gate
`exits`, for every stream and AVIF item that is compared with dav1d: the frames of its syntax
pass (`--syntax`, below) equal those of `av1-oracle` (for profile 0, the first ones:
`av1-oracle-inter` goes on through the inter frames), at least one tile was counted, and no
tile failed. A layered input
(`operating_point_idc[0]` != 0) is the exception to the first check: its upper layer, an inter
frame that `av1-oracle-inter` decodes, is output in place of the base layer, so the gate checks
only that it outputs one frame per unit with a shown frame. For a stream with a failed
tile, the gate runs aomdec on the whole stream (no `--limit`) and says whether it decodes it (a
bug of av1-rs) or rejects it too. Only a stream that aomdec rejects may become an exception;
there is none, so the gate has no exception list. `summary.md` has the totals.

## Syntax pass

`av1-oracle-inter --syntax` (`Decoder::set_syntax_pass`, hidden) decodes every frame of profile
0: a block with a tool of a later step is predicted mid-grey instead of stopping the decode
(docs/inter-decode.md, section 4), the other blocks are predicted as in the pixel pass. It
writes `<stem>.census`: per decoded frame, its tiles and the
inter tools its blocks used. Gate `syntax`, for every profile 0 stream and AVIF item of
`tests/parity/stream-counts.txt` that is compared with dav1d: no error, as many census lines as
coded frames, and the same output and reports with `--threads 1` as with default threads. From the
census and the frame types of `oracle --info`, `run.sh full` writes `inter-frames.txt` in the
report directory (format in `tests/parity/inter-frames.txt`), and `summary.md` names the first
stream with an inter frame of several tiles, or says that none has one.

## Pixel pass

Gate `pixel` checks the inter prediction of step 6 (docs/inter-decode.md): `av1-oracle-inter
--all-layers` without `--syntax`, on every stream and AVIF item of
`tests/parity/inter-frames.txt` (17 of them have inter frames of step 6; 66 inter frames and 523
output frames in all). There a block with a tool of a later step (OBMC, local or global warp)
stops the decode with `Error::InterFrame` (class `inter`), so each stream must output exactly its
`step6-output` frames with no other error, and match on them:

- dav1d, with the same command as above (`--limit` the `step6-output` count; dav1d outputs
  every spatial layer, hence `--all-layers`);
- aomdec and the published md5, as above, except the layered inputs (`operating_point_idc[0]` !=
  0, `svc-L2*`, the Xiph items: aomdec outputs only the top layer of a unit) and monochrome for the
  md5;
- the same output and reports with `--threads 1` as with default threads.

The floors are those totals: 17 streams with inter frames, 66 inter frames, 523 frames.
`inter-frames.txt` is copied from a CI report and never written by hand; when the syntax pass
changes it, copy the new one from the report directory. `summary.md` also gives the inter frames
that steps 6 and 7 would open in the other order (the `alt6` columns: OBMC and warp before the
masks and inter-intra), for the order rule of docs/inter-decode.md, step 5.

## Header pass

`run.sh full` compares pixels, so it ends at the first inter frame of a stream. `run.sh info`, run
after it by the same jobs, reads the headers of every stream and AVIF item to the end
(`oracle --info`, `HeaderReader`) and checks:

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

The `parity` job on `main` gates: 289 streams (240 libaom + 49 dav1d-test-data) against dav1d, and against aomdec and the published md5 where those apply, and 151 AVIF files against avifdec and avifdec-new (a file an avifdec cannot decode must be listed in `tests/parity/avifdec-known-failures.txt` or `tests/parity/avifdec-new-known-failures.txt`, and a listed file that decodes fails the gate as a stale entry) plus every coded item against dav1d and aomdec. The `tiers` gate decodes every input again with `AV1_SIMD=scalar` and `AV1_SIMD=avx2` (on aarch64 `AV1_SIMD=scalar` only) and compares the output with the best tier byte for byte. On x86_64 the best tier is AVX-512 only when the hosted runner has it, else AVX2, so a run on a runner without AVX-512 gates no AVX-512 kernel (the job then has a "No AVX-512" warning; docs/safety.md). `run.sh` fails the job if fewer than 289 streams or 151 AVIF files are present, or if fewer than 289 streams, 238 extracted AVIF items, 604 frames, 133 AVIF files against avifdec or 134 against avifdec-new were actually compared (items are counted apart from streams). The exact counts of compared frames, streams and files are the first lines of the job `summary.md`; the known differences are listed below. Pin the floors in `run.sh` from the latest green run.

## Encoder

The `enc-oracle` job (push to `main` and `workflow_dispatch`, not on pull requests) checks the encoder against dav1d and aomdec. `examples/encx.rs` (`--features fuzzing`) encodes the synthetic images of `tests/encode.rs` (a flat image, noise at odd sizes in 4:2:0, 4:4:4 and monochrome, 8 and 10 bit, three qualities, photo-like gradients, the structured images of the RD test (gradient, edge, stripes, box) in 4:2:0 8-bit and 4:4:4 10-bit, one image of two tile columns), each at every `Speed` (`Slow` and `Fast` with the suffixes `_slow` and `_fast`), plus one 96x72 4:2:0 8-bit image at `Fast` whose `.obu` is written by `encode_with_metadata` with metadata OBUs (types 6, 6 empty, 1, 2, 4) before the frame, and whose `.recon.yuv` is the reconstruction without metadata, so both decoders must skip the metadata and give the same picture, and writes `<name>.obu`, the whole temporal unit as a low-overhead OBU stream, and `<name>.recon.yuv`, the encoder's reconstruction. `tests/parity/enc-oracle.sh` decodes each `.obu` with `dav1d --demuxer section5 -o x.yuv` and `aomdec --rawvideo -o x.yuv` (it detects a raw OBU stream; it has no `--obu` flag in 3.6.0) and compares both outputs byte for byte with the reconstruction (`cmp`); any difference, any failed decode, or fewer than 433 files compared fails the job. The sample layout is that of the decoders' `.yuv` output: planes Y, U, V one after the other, visible size only, 8-bit samples as bytes, 10-bit samples as little-endian 16-bit words, and monochrome writes the Y plane only (dav1d writes Y only for I400, and `aomdec --rawvideo` does the same; the neutral chroma planes are written only for y4m output). The number of files compared is the first line of the job summary.

## Encoder quality

The `quality` job (push to `main` and `workflow_dispatch`, not on pull requests; its own
timeout) gates the default `quality` (docs/encoder.md, "Quality gate: what is measured").
`tests/parity/fetch.sh` fetches the photographs of `tests/parity/enc-corpus.txt` into the
`av1-rs-data` cache mount and checks each SHA-256 (a mismatch fails the build). Then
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

## Known oracle differences

- Layered streams (`svc-L2T1-2`, `svc-L2T2-2`, and the dav1d-test-data `svc-L2*` copies): the upper
  spatial layer predicts from the base layer, so it is an inter frame and av1-rs stops there;
  dav1d (all layers) and av1-rs output the base layer, libaom outputs the upper layer. These
  streams are compared with dav1d only.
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
- The Xiph AVIF files are layered (`a1lx`, 2 or 3 spatial layers in one item): as with the
  `svc-L2*` streams, av1-rs and dav1d output the base layer and aomdec the top layer, so these
  items are compared with dav1d only. `animated_alpha_sample_without_shown_frame`: the second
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
not compared (both decoders fail, libheif refuses and av1-rs decodes, or av1-rs stops at an inter frame of a layered Xiph item). Floors
(`TRANSFORM_MIN_CORPUS`, `TRANSFORM_MIN_TRANSFORMED`, `TRANSFORM_MIN_GENERATED`) keep a broken tool
from shrinking the gate.

Not covered by libheif: the alpha plane (libheif decodes an alpha item with its own `ipma` list
and does not transform it with its master, which av1-rs does), and the tile-own transforms of a
grid (no encoder here writes them). Both follow the order of isobmff-rs docs/transforms.md and are
covered by the unit tests of `src/avif.rs` and by the `avif` fuzz target (option bit 3).
