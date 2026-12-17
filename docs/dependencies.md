# Dependencies

The crate depends on `isobmff` (our container parser, pinned by rev) and otherwise on std only. The fuzz crate (`tests/fuzz`) uses `libfuzzer-sys`.

One dev-dependency: `png` (`github.com/dobbo-ca/png-rs`, Apache-2.0, pure Rust, pinned by rev;
it depends on `deflate` from `github.com/dobbo-ca/deflate-rs`, Apache-2.0, pinned by its own
manifest). Only `examples/encq.rs`, the harness of the quality job, uses it, to read the PNG
photographs of `tests/parity/enc-corpus.txt`; the library never links it.

## CI tools (never linked)

- libjxl v0.11.2 (BSD-3-Clause, Copyright (c) the JPEG XL Project Authors): its `ssimulacra2`
  tool scores the quality job (`.github/ci/Dockerfile`, stage `ssimulacra2`, built from the
  tag at commit `332feb17d173` with the highway, brotli and skcms submodules it pins).
- SVT-AV1 v4.3.1 (BSD-3-Clause-Clear), libaom v3.15.3 (BSD-2-Clause) and rav1e v0.8.1
  (BSD-2-Clause): the encoders of the baseline table (`.github/ci/Dockerfile`, stage
  `ext-encoders`, each a git tag checked against its commit; `docs/benchmarks.md`, External
  encoders). Timed and scored in CI only, never a dependency of the crate.
- dav1d, aomdec, aomenc (bookworm packages), libavif and libheif: the decoder and encoder
  oracles, in the stages named in `docs/parity.md`.

## Sources used as guides

- The AV1 specification (`github.com/AOMediaCodec/av1-spec`, Copyright 2018 The Alliance for
  Open Media): the source of truth; every table is transcribed from it (NOTICE).
- dav1d and rav1d (BSD-2-Clause): read as design guides. Ported parts are listed here and in
  NOTICE, and named in the file that carries them:
  - `src/simd/cdef/{mod,avx2,neon}.rs`: the CDEF filter design of dav1d's `src/cdef_tmpl.c`
    and `src/x86/cdef*.asm` (a padded 16-bit block with the sentinel `0x8000` for unavailable
    taps; signed max and unsigned min skip it). Copyright © 2018, VideoLAN and dav1d authors;
    Copyright © 2018, Two Orioles, LLC.
  - `src/symbol.rs`: the symbol reader's window, refill, renormalisation, sequential symbol
    search (`msac_decode_symbol_adapt`) and `read_bool` fast
    path, after dav1d's `src/msac.c`.
  - `src/ctx.rs` and `src/coef.rs`: the padded levels array behind the `coeff_base` and
    `coeff_br` contexts (`ctx.rs`) and the linked list of nonzero positions of the sign pass
    (`coef.rs`), after dav1d's `src/recon_tmpl.c` (`decode_coefs`).
- libaom (BSD-2-Clause, Copyright (c) 2016, Alliance for Open Media; also the AOMedia Patent
  License 1.0). Ported part, listed in NOTICE and named in the file:
  - `src/enc/symbol.rs`: the range encoder (interval update, renormalisation into a pre-carry
    buffer, final flush, carry propagation), after `aom_dsp/entenc.c` (`od_ec_enc`).
  - `src/enc/filters.rs` (design only, no code copied): the CDEF strength search after
    `av1/encoder/pickcdef.c` (`av1_cdef_search`): per-64x64 error for each candidate, a
    greedy pick of the signalled strengths, damping `3 + (base_q_idx >> 6)`.
