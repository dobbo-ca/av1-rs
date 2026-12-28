# CI image: the checks, oracles, benches and fuzzing run in this image, built with BuildKit on
# GitHub-hosted runners (ubuntu-24.04 for x86_64, ubuntu-24.04-arm for aarch64; every stage builds
# natively for the runner's architecture). The one git dependency, isobmff-rs, is fetched in
# `toolchain`; every later stage builds offline. The fuzz crate's
# dependency (libfuzzer-sys from crates.io) is fetched in `toolchain`, before the source is copied.
FROM mirror.gcr.io/library/rust:1.99.1-bookworm@sha256:e6f2cff35d0f309acf8433b4f05878ed77092602c5065cc81801177da0bb3a9c AS toolchain
# No rust:1.101.0-bookworm image is published yet, so rustup installs 1.101.0 (the channel of
# rust-toolchain.toml) into the 1.99.1 image. 1.99.1 stays for an A/B base that pins it.
RUN rustup component add rustfmt clippy \
    && rustup toolchain install 1.101.0 --profile minimal --component rustfmt,clippy \
    && rustup default 1.101.0
WORKDIR /src
COPY tests/fuzz/Cargo.toml tests/fuzz/Cargo.lock tests/fuzz/
COPY Cargo.toml Cargo.lock ./
RUN mkdir -p src examples tests/fuzz/fuzz_targets && touch src/lib.rs tests/encode.rs examples/encx.rs examples/encq.rs examples/encbench.rs \
    && for t in probe decode frames_threads avif simd_lf simd_grain simd_lr simd_cdef simd_ipred simd_itx simd_ftx simd_satd simd_mc simd_quant simd_threads simd_entropy simd_alloc encode encode_video; do touch tests/fuzz/fuzz_targets/$t.rs; done
RUN CARGO_NET_GIT_FETCH_WITH_CLI=true cargo fetch --locked \
    && CARGO_NET_GIT_FETCH_WITH_CLI=true cargo fetch --locked --manifest-path tests/fuzz/Cargo.toml \
    && rm -rf src examples tests/encode.rs tests/fuzz/fuzz_targets

FROM toolchain AS src
ENV CARGO_NET_OFFLINE=true
COPY . .

# The checks run in the build, so a red check fails the build. The target dir is a cache mount;
# every RUN touches the .rs files first, because the cache is shared by all branches and cargo
# compares mtimes. CI_PART picks what one job of ci.yml's matrix runs (test: lint, default, simd,
# simd-video); `all` (the default) is every part in one build. Any other name fails the build (the
# matrix comes from main's ci.yml, this file from the PR head): it would run no test.
FROM src AS ci
ARG CI_PART=all
RUN case $CI_PART in all|lint|default|simd|simd-video) ;; *) echo "unknown CI_PART '$CI_PART'"; exit 1 ;; esac
# No crate joins the build without a line in ci/allowed-crates.txt.
RUN --mount=type=cache,id=av1-rs-target-ci,sharing=locked,target=/src/target \
    case $CI_PART in all|lint) sh ci/check-deps.sh ;; esac
RUN --mount=type=cache,id=av1-rs-target-ci,sharing=locked,target=/src/target \
    case $CI_PART in all|lint) find src examples tests -name '*.rs' -exec touch {} + && cargo fmt --check ;; esac
RUN --mount=type=cache,id=av1-rs-target-ci,sharing=locked,target=/src/target \
    case $CI_PART in all|lint) find src examples tests -name '*.rs' -exec touch {} + && cargo clippy --locked --all-targets -- -D warnings \
    && cargo clippy --locked --lib --test encode --example encx --features fuzzing -- -D warnings \
    && cargo clippy --locked --all-targets --features unstable-video -- -D warnings \
    && cargo clippy --locked --lib --test encode --example encx --example encbench --example encq --features fuzzing,unstable-video -- -D warnings ;; esac
# The fuzz targets (their own workspace, built for fuzzing only by fuzz.yml) must still compile.
RUN --mount=type=cache,id=av1-rs-target-ci,sharing=locked,target=/src/target \
    case $CI_PART in all|lint) find src examples tests -name '*.rs' -exec touch {} + \
    && cargo check --locked --manifest-path tests/fuzz/Cargo.toml --target-dir target/fuzz-check ;; esac
RUN --mount=type=cache,id=av1-rs-target-ci,sharing=locked,target=/src/target \
    case $CI_PART in all|default) find src examples tests -name '*.rs' -exec touch {} + && cargo test --locked --no-fail-fast \
    && cargo test --locked --features unstable-video --lib enc::video \
    && cargo test --locked --features fuzzing,unstable-video --test encode \
    && cargo test --locked --lib -- --nocapture simd_is_detected ;; esac
# The whole suite again with each lower SIMD tier forced (src/simd; the default run above uses
# the best tier: AVX-512 when the runner's CPU has it, else AVX2). The cross-tier kernel tests
# compare every available tier anyway. The video tests (`video_same_bytes_every_cpu` among them)
# run at scalar and AVX2 too. The forced AVX2 commands run on every CPU: these parts may get a
# runner without AVX-512 while `default` gets one with it.
RUN --mount=type=cache,id=av1-rs-target-ci,sharing=locked,target=/src/target \
    case $CI_PART in all|simd) find src examples tests -name '*.rs' -exec touch {} + \
    && AV1_SIMD=scalar cargo test --locked --no-fail-fast \
    && AV1_SIMD=avx2 cargo test --locked --no-fail-fast ;; esac
RUN --mount=type=cache,id=av1-rs-target-ci,sharing=locked,target=/src/target \
    case $CI_PART in all|simd-video) find src examples tests -name '*.rs' -exec touch {} + \
    && AV1_SIMD=scalar cargo test --locked --features fuzzing,unstable-video --test encode \
    && AV1_SIMD=avx2 cargo test --locked --features fuzzing,unstable-video --test encode video:: ;; esac

# aarch64 (job arm64, built natively on an arm64 runner): clippy and the whole suite, with the
# NEON tier (CI_PART=default) and with the scalar tier forced (CI_PART=scalar), the video tests too.
FROM src AS arm64
ARG CI_PART=all
RUN case $CI_PART in all|default|scalar) ;; *) echo "unknown CI_PART '$CI_PART'"; exit 1 ;; esac
RUN --mount=type=cache,id=av1-rs-target-arm64,sharing=locked,target=/src/target \
    case $CI_PART in all|default) find src examples tests -name '*.rs' -exec touch {} + && cargo clippy --locked --all-targets -- -D warnings \
    && cargo clippy --locked --all-targets --features unstable-video -- -D warnings \
    && cargo test --locked --no-fail-fast && cargo test --locked --lib -- --nocapture simd_is_detected \
    && cargo test --locked --features unstable-video --lib enc::video \
    && cargo test --locked --features fuzzing,unstable-video --test encode ;; esac
RUN --mount=type=cache,id=av1-rs-target-arm64,sharing=locked,target=/src/target \
    case $CI_PART in all|scalar) find src examples tests -name '*.rs' -exec touch {} + \
    && AV1_SIMD=scalar cargo test --locked --no-fail-fast \
    && AV1_SIMD=scalar cargo test --locked --features fuzzing,unstable-video --test encode ;; esac

# avifdec-new: libavif v1.4.2 (commit c5240fc79fe5) built from source, a second AVIF oracle that
# follows the dimg order (libavif >= 1.1.1). Its only codec is bookworm's libdav1d-dev (dav1d
# 1.0.0). The apps need libargparse at the pin of libavif's cmake/Modules/LocalLibargparse.cmake,
# fetched into ext/ beside it; the build runs without network. Based on the rust image only
# because that image is already pulled: nothing of the crate is copied.
FROM mirror.gcr.io/library/rust:1.99.1-bookworm@sha256:e6f2cff35d0f309acf8433b4f05878ed77092602c5065cc81801177da0bb3a9c AS avifdec-new
RUN apt-get update && apt-get install -y --no-install-recommends cmake libdav1d-dev libpng-dev libjpeg-dev zlib1g-dev pkg-config \
    && rm -rf /var/lib/apt/lists/*
RUN git clone -q --depth 1 --branch v1.4.2 https://github.com/AOMediaCodec/libavif.git /libavif \
    && test "$(git -C /libavif rev-parse HEAD)" = c5240fc79fe5c2407e10afd35f5505ef6333ea49 \
    && git init -q /libavif/ext/libargparse \
    && git -C /libavif/ext/libargparse fetch -q --depth 1 https://github.com/kmurray/libargparse.git ee74d1b53bd680748af14e737378de57e2a0a954 \
    && git -C /libavif/ext/libargparse checkout -q FETCH_HEAD
RUN --network=none cmake -S /libavif -B /libavif/build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
       -DAVIF_CODEC_DAV1D=SYSTEM -DAVIF_LIBYUV=OFF -DAVIF_BUILD_APPS=ON \
    && cmake --build /libavif/build --target avifdec -j"$(nproc)" \
    && cp /libavif/build/avifdec /usr/local/bin/avifdec-new

# The C oracles (CI only, never linked into the crate): dav1d 1.0.0, aomdec 3.6.0 and avifdec
# 0.11.1 from bookworm, and avifdec-new (above; it needs the bookworm libdav1d6, libpng16-16 and
# libjpeg62-turbo). Nothing of the crate is copied here, so a crate change does not rebuild it.
FROM toolchain AS oracles
RUN apt-get update && apt-get install -y --no-install-recommends dav1d aom-tools libavif-bin libdav1d6 libpng16-16 libjpeg62-turbo \
    && rm -rf /var/lib/apt/lists/*
COPY --from=avifdec-new /usr/local/bin/avifdec-new /usr/local/bin/avifdec-new
RUN avifdec-new --version
ENV CARGO_NET_OFFLINE=true

# The public corpus (tests/parity/corpus.txt, every file checked against its pinned hash),
# downloaded into a cache mount and copied to the layer /corpus, which ci-cache.yml saves: a
# hosted runner starts with an empty mount, so only a layer saves the download. parity and
# transform bind /corpus; bench, profile and fuzz still mount the cache and run fetch.sh, and take
# only the list of the files (/data.list) from here. Based on the plain rust image (curl, git,
# sha1sum), so only fetch.sh and corpus.txt change the layer.
FROM mirror.gcr.io/library/rust:1.99.1-bookworm@sha256:e6f2cff35d0f309acf8433b4f05878ed77092602c5065cc81801177da0bb3a9c AS data
COPY tests/parity/fetch.sh tests/parity/corpus.txt /parity/
RUN --mount=type=cache,id=av1-rs-data,target=/data,sharing=locked \
    sh /parity/fetch.sh /parity/corpus.txt /data && cp -a /data /corpus \
    && (cd /corpus && find . -type f \( -name '*.ivf' -o -name '*.obu' -o -name '*.avif' \) | sort) > /data.list && wc -l /data.list

# Parity gate (tests/parity/run.sh full): av1-rs vs dav1d and aomdec on the corpus, and one
# thread vs default threads, and the tile exit report; then the header pass (run.sh info) on
# the whole streams, into the same report. The stage does not fail on a diff: the report
# (summary.md, *.diff, status) is the build output (target parity-report), and the workflow
# fails on `status`. Job `parity` builds it on x86_64, job `parity-arm64` on aarch64 (NEON, and
# the scalar tier). The scratch dir of the run (/work, several GB of decoded output; /work-tr for
# the transform gate, /work for the bench) is removed in the same RUN, so it never reaches the
# layer that the workflow exports to the Actions cache.
FROM oracles AS parity
COPY . .
COPY --from=data /data.list /data.list
RUN --mount=type=cache,id=av1-rs-target-parity,sharing=locked,target=/src/target \
    find src examples tests -name '*.rs' -exec touch {} + \
    && cargo build --locked --release --example oracle --example avifx && cp target/release/examples/oracle /usr/local/bin/av1-oracle && cp target/release/examples/avifx /usr/local/bin/av1-avifx
RUN --mount=type=bind,from=data,source=/corpus,target=/data \
    sh tests/parity/fetch.sh tests/parity/corpus.txt /data \
    && mkdir -p /report && { sh tests/parity/run.sh full /report; a=$?; sh tests/parity/run.sh info /report; echo $((a | $?)) > /report/status; } && rm -rf /work

FROM scratch AS parity-report
COPY --from=parity /report /

# Encoder oracle (tests/parity/enc-oracle.sh): examples/encx.rs encodes the synthetic images of
# tests/encode.rs; dav1d and aomdec decode each stream and the output must equal the encoder's
# reconstruction. Same layout as `parity`: the report (summary.md, enc.diff, status) is the build
# output (target enc-oracle-report), and the workflow fails on `status`.
FROM oracles AS enc-oracle
COPY . .
RUN --mount=type=cache,id=av1-rs-target-enc-oracle,sharing=locked,target=/src/target \
    find src examples tests -name '*.rs' -exec touch {} + \
    && cargo build --locked --release --features fuzzing,unstable-video --example encx && cp target/release/examples/encx /usr/local/bin/av1-encx
RUN mkdir -p /report && { sh tests/parity/enc-oracle.sh /usr/local/bin/av1-encx /report; echo $? > /report/status; } && rm -rf /work-enc

FROM scratch AS enc-oracle-report
COPY --from=enc-oracle /report /

# ssimulacra2 from libjxl v0.11.2 (BSD-3-Clause, commit 332feb17d173), the score of the quality
# gate (CI only, never linked into the crate). Only that tool is built, static, with highway,
# brotli and skcms from the submodules at the commits libjxl pins; it reads the PPM files that
# examples/encq.rs writes, so no image library is needed.
FROM mirror.gcr.io/library/debian:bookworm@sha256:1d04200c2ece1d4d75a2a6f8e11ebce7d86a2ae28b34bb2c9cbb3ee9f4953e75 AS ssimulacra2
RUN apt-get update && apt-get install -y --no-install-recommends build-essential cmake git ca-certificates \
    && rm -rf /var/lib/apt/lists/*
RUN git clone -q --depth 1 --branch v0.11.2 https://github.com/libjxl/libjxl.git /libjxl \
    && test "$(git -C /libjxl rev-parse HEAD)" = 332feb17d17311c748445f7ee75c4fb55cc38530 \
    && git -C /libjxl submodule update -q --init third_party/highway third_party/brotli third_party/skcms
RUN --network=none cmake -S /libjxl -B /b -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DBUILD_TESTING=OFF \
       -DJPEGXL_ENABLE_DEVTOOLS=ON -DJPEGXL_ENABLE_JPEGLI=OFF -DJPEGXL_ENABLE_SJPEG=OFF -DJPEGXL_ENABLE_OPENEXR=OFF \
       -DJPEGXL_ENABLE_BENCHMARK=OFF -DJPEGXL_ENABLE_EXAMPLES=OFF -DJPEGXL_ENABLE_MANPAGES=OFF \
       -DJPEGXL_ENABLE_DOXYGEN=OFF -DJPEGXL_ENABLE_JNI=OFF -DJPEGXL_ENABLE_TCMALLOC=OFF \
       -DJPEGXL_ENABLE_TRANSCODE_JPEG=OFF -DJPEGXL_BUNDLE_LIBPNG=OFF -DJPEGXL_ENABLE_SKCMS=ON \
    && cmake --build /b --target ssimulacra2 -j"$(nproc)" && cp /b/tools/ssimulacra2 /usr/local/bin/ssimulacra2

# Only the binary, so bench.yml (job bench-arm64) can export it to the Actions cache for the arm64
# jobs of enc-bench.yml.
FROM scratch AS ssimulacra2-bin
COPY --from=ssimulacra2 /usr/local/bin/ssimulacra2 /ssimulacra2

# The photographs of tests/parity/enc-corpus.txt (with fetch.sh's .ok stamps) and the shard
# results of the video gate: empty defaults, which ci.yml replaces with the named build contexts
# `encdata` (the job `enc-corpus` fetches the photographs once into the Actions cache) and
# `shards` (the artifacts of the jobs `quality-video-shard`). The builds that bind /data have no
# network: a local build needs `--build-context encdata=<dir>`, filled first by
# `sh tests/parity/fetch.sh tests/parity/enc-corpus.txt <dir>`.
FROM scratch AS encdata
FROM scratch AS shards

# The parts of `quality` that do not depend on the source (ci-cache.yml saves them).
FROM oracles AS quality-deps
COPY --from=ssimulacra2 /usr/local/bin/ssimulacra2 /usr/local/bin/ssimulacra2

# Quality gate (tests/parity/enc-quality.sh): examples/encq.rs, dav1d and aomenc (bookworm's
# aom-tools 3.6.0, in `oracles`) and ssimulacra2 (above) on the photographs of
# tests/parity/enc-corpus.txt, bound from the `encdata` context at /data (fetch.sh checks every
# SHA-256 again; with no network, a missing or wrong file fails the build). Same layout as
# `parity`: the report (summary.md, results.txt, status) is the build output (target
# quality-report), and the workflow fails on `status`. ENCQ_SHARD splits the encodes over jobs
# as in quality-video below (ci.yml jobs quality-shard and quality).
FROM oracles AS quality
COPY --from=ssimulacra2 /usr/local/bin/ssimulacra2 /usr/local/bin/ssimulacra2
COPY . .
RUN --mount=type=cache,id=av1-rs-target-quality,sharing=locked,target=/src/target \
    find src examples tests -name '*.rs' -exec touch {} + \
    && cargo build --locked --release --example encq && cp target/release/examples/encq /usr/local/bin/av1-encq
ARG ENCQ_SPEED=default
ARG ENCQ_SHARD=
RUN --network=none --mount=type=bind,from=encdata,target=/data,rw --mount=type=bind,from=shards,target=/shards \
    sh tests/parity/fetch.sh tests/parity/enc-corpus.txt /data \
    && mkdir -p /report && { sh tests/parity/enc-quality.sh /usr/local/bin/av1-encq tests/parity/enc-corpus.txt /data /report /shards; echo $? > /report/status; } \
    && rm -rf /work-q

FROM scratch AS quality-report
COPY --from=quality /report /

# Video quality gate (tests/parity/enc-quality.sh with ENCQ_VIDEO, docs/inter-encoder.md 6.1):
# clips built by examples/encq.rs (`--features unstable-video`) from the photographs of one bit
# depth, coded by VideoEncoder, decoded by dav1d, every frame scored by ssimulacra2. Only that
# bit depth's photographs are checked by fetch.sh (from `encdata`, as in `quality`): the 32 of
# the 8-bit set (the clips need 8 of at least 800x450 and 2 of 1600x900, picked in list order)
# or the 10 of the 16-bit set. Same layout as `quality` (target quality-video-report). encq is
# built with `fuzzing` too for ENCQ_PRUNE (the pruning rules of docs/inter-encoder.md step 5b, a
# spec of `av1::fuzzing::prune_spec`); ENCQ_HALF (all, even or odd) runs that half of the clips
# (ci.yml dispatch inputs). ENCQ_SHARD (empty: all clips; <i>/<n>: one shard, report shard.txt;
# merge/<n>: the shard files of the `shards` context at /shards, then the gates) splits the
# clips over jobs (ci.yml).
FROM oracles AS quality-video
COPY --from=ssimulacra2 /usr/local/bin/ssimulacra2 /usr/local/bin/ssimulacra2
COPY . .
RUN --mount=type=cache,id=av1-rs-target-quality,sharing=locked,target=/src/target \
    find src examples tests -name '*.rs' -exec touch {} + \
    && cargo build --locked --release --features fuzzing,unstable-video --example encq && cp target/release/examples/encq /usr/local/bin/av1-encq
ARG ENCQ_VIDEO=8
ARG ENCQ_PRUNE=default
ARG ENCQ_HALF=all
ARG ENCQ_SHARD=
# ENCQ_SPEED (ci.yml input `video_speed`): the speed of the clips (examples/encq.rs).
ARG ENCQ_SPEED=default
RUN --network=none --mount=type=bind,from=encdata,target=/data,rw --mount=type=bind,from=shards,target=/shards \
    if [ "$ENCQ_VIDEO" = 8 ]; then grep ' enc/8/' tests/parity/enc-corpus.txt; else grep ' enc/16/' tests/parity/enc-corpus.txt; fi > /encv.txt \
    && sh tests/parity/fetch.sh /encv.txt /data \
    && mkdir -p /report && { sh tests/parity/enc-quality.sh /usr/local/bin/av1-encq /encv.txt /data /report /shards; echo $? > /report/status; } \
    && rm -rf /work-q

FROM scratch AS quality-video-report
COPY --from=quality-video /report /

# libheif v1.23.7 (LGPL-3.0, commit 12a259a5882d), the oracle of the transform gate (CI only, never
# linked into the crate): built from git, static, with dav1d from bookworm as its AV1 decoder and
# no other codec. Only transform_oracle.c is copied, after the library build, so a change to it
# does not rebuild libheif. The -dev packages ship static libraries; the runtime package of dav1d
# is installed in `transform` (`oracles`) in case the link falls back to the shared one.
FROM mirror.gcr.io/library/debian:bookworm@sha256:1d04200c2ece1d4d75a2a6f8e11ebce7d86a2ae28b34bb2c9cbb3ee9f4953e75 AS c-oracle
RUN apt-get update && apt-get install -y --no-install-recommends build-essential cmake git ca-certificates pkg-config libdav1d-dev \
    && rm -rf /var/lib/apt/lists/*
RUN git clone -q --depth 1 --branch v1.23.7 https://github.com/strukturag/libheif /src/libheif \
    && test "$(git -C /src/libheif rev-parse HEAD)" = 12a259a5882dd99d45ec5fc77e296a3b620d1e2e \
    && cmake -S /src/libheif -B /b/heif -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/opt/oracle \
       -DBUILD_SHARED_LIBS=OFF -DENABLE_PLUGIN_LOADING=OFF -DBUILD_TESTING=OFF -DBUILD_DOCUMENTATION=OFF \
       -DWITH_DAV1D=ON -DWITH_LIBDE265=OFF -DWITH_X265=OFF -DWITH_X264=OFF -DWITH_OpenH264_DECODER=OFF -DWITH_KVAZAAR=OFF \
       -DWITH_AOM_DECODER=OFF -DWITH_AOM_ENCODER=OFF -DWITH_RAV1E=OFF -DWITH_SvtEnc=OFF \
       -DWITH_JPEG_DECODER=OFF -DWITH_JPEG_ENCODER=OFF -DWITH_OpenJPEG_DECODER=OFF -DWITH_OpenJPEG_ENCODER=OFF \
       -DWITH_OPENJPH_ENCODER=OFF -DWITH_FFMPEG_DECODER=OFF -DWITH_UVG266=OFF -DWITH_VVDEC=OFF -DWITH_VVENC=OFF \
       -DWITH_UNCOMPRESSED_CODEC=OFF -DWITH_HEADER_COMPRESSION=OFF -DWITH_LIBSHARPYUV=OFF \
       -DWITH_EXAMPLES=OFF -DWITH_GDK_PIXBUF=OFF \
    && cmake --build /b/heif -j"$(nproc)" && cmake --install /b/heif \
    && rm -rf /src/libheif /b/heif
ENV PKG_CONFIG_PATH=/opt/oracle/lib/pkgconfig:/opt/oracle/lib/x86_64-linux-gnu/pkgconfig
COPY tests/parity/c/transform_oracle.c /c/transform_oracle.c
# libheif is C++: the C oracle is compiled with gcc and linked with g++.
RUN gcc -O2 -std=gnu99 -Wall -c -o /tmp/transform_oracle.o /c/transform_oracle.c $(pkg-config --cflags libheif) \
    && g++ -o /usr/local/bin/heif-transform-oracle /tmp/transform_oracle.o -static-libstdc++ -static-libgcc $(pkg-config --static --libs libheif)

# Transform gate (tests/parity/transform.sh): libheif against decode_avif with
# Options::apply_transforms, on the corpus and on files that avifenc (libavif 0.11.1 from bookworm,
# in `oracles`) writes with clap, irot and imir. Same layout as the parity stage: the stage never
# fails on a diff, the report (summary.md, transform.diff, status) is the build output (target
# transform-report), and the workflow fails on `status`.
FROM oracles AS transform
COPY . .
COPY --from=c-oracle /usr/local/bin/heif-transform-oracle /usr/local/bin/heif-transform-oracle
COPY --from=data /data.list /data.list
RUN --mount=type=cache,id=av1-rs-target-parity,sharing=locked,target=/src/target \
    find src examples tests -name '*.rs' -exec touch {} + \
    && cargo build --locked --release --example oracle && cp target/release/examples/oracle /usr/local/bin/av1-oracle
RUN --mount=type=bind,from=data,source=/corpus,target=/data \
    sh tests/parity/fetch.sh tests/parity/corpus.txt /data \
    && mkdir -p /report && { sh tests/parity/transform.sh /report; echo $? > /report/status; } && rm -rf /work-tr

FROM scratch AS transform-report
COPY --from=transform /report /

# Fuzzing (fuzz.yml): nightly and cargo-fuzz, with the targets built into the image. The workflow
# runs it with `docker create` + `docker start`, so a BuildKit cache hit cannot skip the fuzzing.
FROM toolchain AS fuzz-tools
RUN rustup toolchain install nightly --profile minimal \
    && cargo install cargo-fuzz --locked --version 0.13.1
ENV CARGO_NET_OFFLINE=true

# Seeds: the raw corpus files (see run.sh seeds), each with one option
# byte at the end (the targets read their options from the last byte). The same stage on both
# architectures: on the arm64 runner the targets are built for aarch64, ASan included.
FROM fuzz-tools AS fuzz
COPY . .
COPY --from=data /data.list /data.list
RUN --mount=type=cache,id=av1-rs-data,target=/data,sharing=locked \
    sh tests/parity/fetch.sh tests/parity/corpus.txt /data && sh tests/parity/run.sh seeds tests/fuzz/seeds
RUN cargo +nightly fuzz build --fuzz-dir tests/fuzz

# valgrind (bookworm's apt) for the instruction counts of the A/B bench (tests/parity/bench.sh).
# Nothing of the crate is copied here, so a crate change does not reinstall it.
FROM oracles AS bench-tools
RUN apt-get update && apt-get install -y --no-install-recommends valgrind \
    && rm -rf /var/lib/apt/lists/* && valgrind --version

# Benchmark (bench.yml) and profile (profile.yml) binaries: av1-oracle (the default release
# build), av1-oracle-v4 (x86_64 only, the release-binary flags: x86-64-v4,
# fat LTO, panic=abort), av1-avifx (extracts AVIF items for the classes) and, with bench.yml
# input `base`, av1-oracle-base (the default build of the base commit in ab-base/). The base is
# built from inside ab-base/, so rustup takes the toolchain of its own rust-toolchain.toml.
FROM bench-tools AS bench-bin
COPY . .
COPY --from=data /data.list /data.list
RUN --mount=type=cache,id=av1-rs-target-bench,sharing=locked,target=/src/target \
    find src examples tests -name '*.rs' -exec touch {} + \
    && cargo build --locked --release --example oracle --example avifx \
    && cp target/release/examples/oracle /usr/local/bin/av1-oracle && cp target/release/examples/avifx /usr/local/bin/av1-avifx \
    && if [ "$(uname -m)" = x86_64 ]; then \
         RUSTFLAGS="-C target-cpu=x86-64-v4" \
         CARGO_PROFILE_RELEASE_LTO=fat CARGO_PROFILE_RELEASE_PANIC=abort \
         cargo build --locked --release --example oracle --target-dir target/v4 \
         && cp target/v4/release/examples/oracle /usr/local/bin/av1-oracle-v4; fi \
    && if [ -f ab-base/Cargo.toml ]; then \
         find ab-base/src ab-base/examples -name '*.rs' -exec touch {} + \
         && (cd ab-base && rustc -V && cargo build --locked --release --example oracle --target-dir ../target/ab-base) \
         && cp target/ab-base/release/examples/oracle /usr/local/bin/av1-oracle-base \
         && cat ab-base/REV > /ab-base.rev; fi

# av1-oracle-pgo: the default release build with profile-guided optimisation, which a user can do
# with the crate unchanged. Trained on the bench classes (1 thread and 4 threads) with
# -Cprofile-generate, then built with -Cprofile-use; llvm-profdata from rustup's llvm-tools.
FROM bench-bin AS bench-pgo
RUN rustup component add llvm-tools
RUN --mount=type=cache,id=av1-rs-target-bench,sharing=locked,target=/src/target \
    --mount=type=cache,id=av1-rs-data,target=/data,sharing=locked \
    sh tests/parity/fetch.sh tests/parity/corpus.txt /data \
    && sh tests/parity/profile.sh prep /pgo-c \
    && find src examples tests -name '*.rs' -exec touch {} + \
    && rm -rf /pgo && RUSTFLAGS="-Cprofile-generate=/pgo" \
       cargo build --locked --release --example oracle --target-dir target/pgo-gen \
    && for c in /pgo-c/*; do [ -n "$(ls "$c")" ] || { echo "no PGO training input in $c"; exit 1; }; \
         for t in 1 4; do target/pgo-gen/release/examples/oracle --null --threads $t "$c" /pgo-o >/dev/null || exit 1; done; done \
    && "$(rustc --print sysroot)/lib/rustlib/$(rustc -vV | sed -n 's/^host: //p')/bin/llvm-profdata" merge -o /pgo.profdata /pgo \
    && RUSTFLAGS="-Cprofile-use=/pgo.profdata" \
       cargo build --locked --release --example oracle --target-dir target/pgo-use \
    && cp target/pgo-use/release/examples/oracle /usr/local/bin/av1-oracle-pgo \
    && rm -rf /pgo /pgo-c /pgo-o /pgo.profdata

# Benchmark: dav1d, aomdec and av1-rs on the bench classes, in one container, so the ratio
# compares the same machine. Information only (no speed bar). BENCH_RUN changes per run and per
# attempt, so a cache hit of the same source (or a rerun) does not reuse an old timing.
# BENCH_THREADS: the threads of the A/B time table (bench.yml matrix); its 1-thread cells also
# count instructions (callgrind).
FROM bench-pgo AS bench
ARG BENCH_RUN=0
ARG BENCH_THREADS=1
RUN --mount=type=cache,id=av1-rs-data,target=/data,sharing=locked \
    echo "run $BENCH_RUN" && sh tests/parity/fetch.sh tests/parity/corpus.txt /data && mkdir -p /report && { sh tests/parity/bench.sh /report; echo $? > /report/status; } && rm -rf /work

FROM scratch AS bench-report
COPY --from=bench /report /

# Encoder bench (enc-bench.yml, tests/parity/bench.sh enc): examples/encbench.rs at the speed
# ENC_SPEED with ENC_THREADS threads on 5 (3 at `slow`) of the 8-bit photographs of 11 to 13 MP
# of tests/parity/enc-corpus.txt (only its enc/8 lines are fetched, into the data cache mount)
# and a synthetic 12 MP image; at `default` also aomenc (bookworm's aom-tools, in `oracles`) at
# a matched SSIMULACRA2 (ssimulacra2 from its stage above). Information only, but the stage
# reports a failure (status) when encbench fails, as when fewer than 5 such photographs exist.
# ENC_SPEED=video: the video clip of docs/inter-encoder.md 6.2 instead (1920x1080 10-bit, 60
# frames, `encq vy4m pan-noise` over the first enc/16 photograph, the only file fetched), timed
# by av1-encbench-video (`--features fuzzing,unstable-video`, for the one-tile bytes; built in
# this mode only). ENC_MASKS (comma separated prune specs, enc-bench.yml input `masks`): the
# ablation of docs/inter-encoder.md step 5b instead, every spec timed in the same process.
# BENCH_RUN changes per run, so a cache hit does not reuse an old timing.
FROM oracles AS enc-bench
COPY --from=ssimulacra2-bin /ssimulacra2 /usr/local/bin/ssimulacra2
COPY . .
ARG ENC_SPEED=default
RUN --mount=type=cache,id=av1-rs-target-bench,sharing=locked,target=/src/target \
    find src examples tests -name '*.rs' -exec touch {} + \
    && cargo build --locked --release --example encbench --example encq \
    && cp target/release/examples/encbench /usr/local/bin/av1-encbench && cp target/release/examples/encq /usr/local/bin/av1-encq \
    && if [ "$ENC_SPEED" = video ]; then \
         cargo build --locked --release --features fuzzing,unstable-video --example encbench \
         && cp target/release/examples/encbench /usr/local/bin/av1-encbench-video; fi \
    && if [ -f ab-base/Cargo.toml ]; then \
         { ! grep -q 'Quick,' ab-base/src/enc/api.rs || cp examples/encbench.rs ab-base/examples/encbench.rs; } \
         && find ab-base/src ab-base/examples -name '*.rs' -exec touch {} + \
         && (cd ab-base && rustc -V && cargo build --locked --release --example encbench --target-dir ../target/ab-base) \
         && cp target/ab-base/release/examples/encbench /usr/local/bin/av1-encbench-base \
         && cat ab-base/REV > /ab-base.rev; fi
ARG BENCH_RUN=0
ARG ENC_THREADS=1
ARG ENC_BASE_SPEED=
ARG ENC_MASKS=
# ENCBENCH_SPEED (enc-bench.yml input `video_speed`): the speed of the video bench (examples/encbench.rs).
ARG ENCBENCH_SPEED=
# ENCBENCH_PTIME (enc-bench.yml input `ptime`, not empty): the ablation times the partition search (examples/encbench.rs).
ARG ENCBENCH_PTIME=
RUN --mount=type=cache,id=av1-rs-data,target=/data,sharing=locked \
    echo "run $BENCH_RUN" \
    && if [ "$ENC_SPEED" = video ]; then grep -m 1 ' enc/16/' tests/parity/enc-corpus.txt; else grep -v ' enc/16/' tests/parity/enc-corpus.txt; fi > /enc-list.txt \
    && sh tests/parity/fetch.sh /enc-list.txt /data \
    && mkdir -p /report && { sh tests/parity/bench.sh /report enc "$ENC_SPEED" "$ENC_THREADS"; echo $? > /report/status; }

FROM scratch AS enc-bench-report
COPY --from=enc-bench /report /

# External encoders for the baseline table (enc-bench.yml speed `baseline`, docs/benchmarks.md;
# CI only, never linked into the crate): SVT-AV1 v4.3.1, libaom v3.15.3 (aomenc) and rav1e
# v0.8.1, each a git tag checked against its full commit. Installed under /opt/ext/bin, so
# bookworm's aomenc 3.6.0 (the photograph bench) is untouched; /opt/ext/pins lists the pins.
# Nothing of the crate is copied here, so a crate change does not rebuild it.
FROM toolchain AS ext-encoders
RUN apt-get update && apt-get install -y --no-install-recommends cmake nasm \
    && rm -rf /var/lib/apt/lists/*
RUN git clone -q --depth 1 --branch v4.3.1 https://github.com/AOMediaCodec/SVT-AV1.git /svt \
    && test "$(git -C /svt rev-parse HEAD)" = 462771f87694e959cc1d3f9addde23d7015662e3 \
    && git clone -q --depth 1 --branch v3.15.3 https://aomedia.googlesource.com/aom /aom \
    && test "$(git -C /aom rev-parse HEAD)" = b141d9c45db236335351c8a4b2a14b3ade27c937 \
    && git clone -q --depth 1 --branch v0.8.1 https://github.com/xiph/rav1e.git /rav1e \
    && test "$(git -C /rav1e rev-parse HEAD)" = 1fe82de02510767539e89b2ee6fa846920ae2686 \
    && mkdir -p /opt/ext/bin \
    && { echo "svt-av1 v4.3.1 462771f87694e959cc1d3f9addde23d7015662e3"; \
         echo "aomenc v3.15.3 b141d9c45db236335351c8a4b2a14b3ade27c937"; \
         echo "rav1e v0.8.1 1fe82de02510767539e89b2ee6fa846920ae2686"; } > /opt/ext/pins
RUN --network=none cmake -S /svt -B /b/svt -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DBUILD_TESTING=OFF \
    && cmake --build /b/svt --target SvtAv1EncApp -j"$(nproc)" \
    && cmake -S /aom -B /b/aom -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=0 -DENABLE_TESTS=0 -DENABLE_DOCS=0 \
       -DENABLE_EXAMPLES=0 -DENABLE_TOOLS=0 \
    && cmake --build /b/aom --target aomenc -j"$(nproc)" \
    && cp /svt/Bin/Release/SvtAv1EncApp /b/aom/aomenc /opt/ext/bin/
RUN cd /rav1e && cargo build --locked --release --bin rav1e && cp target/release/rav1e /opt/ext/bin/

# The baseline table (tests/parity/ext-baseline.sh): the video bench clip of the `video` speed
# coded by av1-rs (encbench, encq) and by the encoders above, scored with dav1d and ssimulacra2.
FROM oracles AS ext-baseline
COPY --from=ssimulacra2 /usr/local/bin/ssimulacra2 /usr/local/bin/ssimulacra2
COPY --from=ext-encoders /opt/ext /opt/ext
COPY . .
RUN --mount=type=cache,id=av1-rs-target-bench,sharing=locked,target=/src/target \
    find src examples tests -name '*.rs' -exec touch {} + \
    && cargo build --locked --release --features unstable-video --example encbench \
    && cp target/release/examples/encbench /usr/local/bin/av1-encbench-video \
    && cargo build --locked --release --features unstable-video,fuzzing --example encq \
    && cp target/release/examples/encq /usr/local/bin/av1-encq
ARG BENCH_RUN=0
ARG ENC_THREADS=1
# ENC_CLIPS (enc-bench.yml input `clips`): the clips of the job, names separated by commas; empty = all.
ARG ENC_CLIPS=
# ENC_MASKS (enc-bench.yml input `masks`): prune specs; set, the job is the gate mode of a pruning
# rule on these clips (tests/parity/ext-baseline.sh): nothing timed, no external encoder.
ARG ENC_MASKS=
# ENC_GATE_QS (enc-bench.yml input `gate_qs`): the qualities of the gate mode, separated by commas; empty = 84,85,86.
ARG ENC_GATE_QS=
# ENC_RATECAP (enc-bench.yml input `ratecap`): the rate cap of the gate mode in kbit/s; empty = off.
ARG ENC_RATECAP=
RUN --mount=type=cache,id=av1-rs-data,target=/data,sharing=locked \
    echo "run $BENCH_RUN" \
    && grep -m 1 ' enc/16/' tests/parity/enc-corpus.txt > /enc-list.txt \
    && sh tests/parity/fetch.sh /enc-list.txt /data \
    && sh tests/parity/fetch.sh tests/parity/ext-clips.txt /data \
    && mkdir -p /report && { sh tests/parity/ext-baseline.sh /report "$ENC_THREADS"; echo $? > /report/status; }

FROM scratch AS ext-baseline-report
COPY --from=ext-baseline /report /

# Profile (profile.yml): the oracle and examples/encbench.rs with line tables and frame pointers
# (encbench also with `--features fuzzing,unstable-video`, as av1-encbench-video-prof, for the
# video encoder), perf and valgrind (from bench-bin), and the bench classes, the encoder bench's
# photographs and the video bench's photograph copied into the image (the workflow runs it with
# `docker run --privileged`, because perf_event_open is not allowed inside a BuildKit RUN).
FROM bench-bin AS profile
RUN apt-get update && apt-get install -y --no-install-recommends linux-perf \
    && rm -rf /var/lib/apt/lists/*
# dav1d's symbols for its profile: the dbgsym package of the installed libdav1d6 (the same
# version), from the Debian debug archive. Without it the dav1d profile has addresses only.
RUN echo 'deb http://deb.debian.org/debian-debug bookworm-debug bookworm-proposed-updates-debug main' > /etc/apt/sources.list.d/debug.list \
    && apt-get update && { apt-get install -y --no-install-recommends "libdav1d6-dbgsym=$(dpkg-query -W -f '${Version}' libdav1d6)" \
       || echo 'no libdav1d6-dbgsym for this version'; } \
    && rm -rf /var/lib/apt/lists/*
RUN --mount=type=cache,id=av1-rs-target-bench,sharing=locked,target=/src/target \
    find src examples tests -name '*.rs' -exec touch {} + \
    && RUSTFLAGS="-C force-frame-pointers=yes" CARGO_PROFILE_RELEASE_DEBUG=line-tables-only \
       cargo build --locked --release --example oracle --example encbench --target-dir target/prof \
    && cp target/prof/release/examples/oracle /usr/local/bin/av1-oracle-prof \
    && cp target/prof/release/examples/encbench /usr/local/bin/av1-encbench-prof \
    && RUSTFLAGS="-C force-frame-pointers=yes" CARGO_PROFILE_RELEASE_DEBUG=line-tables-only \
       cargo build --locked --release --features fuzzing,unstable-video --example encbench --target-dir target/prof \
    && cp target/prof/release/examples/encbench /usr/local/bin/av1-encbench-video-prof \
    && cargo build --locked --release --example encq && cp target/release/examples/encq /usr/local/bin/av1-encq \
    && RUSTFLAGS="-C force-frame-pointers=yes -C llvm-args=-inline-threshold=0" CARGO_PROFILE_RELEASE_DEBUG=line-tables-only \
       cargo build --locked --release --example oracle --target-dir target/noinline \
    && cp target/noinline/release/examples/oracle /usr/local/bin/av1-oracle-noinline
RUN --mount=type=cache,id=av1-rs-data,target=/data,sharing=locked \
    sh tests/parity/fetch.sh tests/parity/corpus.txt /data && sh tests/parity/profile.sh prep /bench && du -sh /bench
# The encoder's input (profile.sh enc-prep): the photographs of the encoder bench as Y4M.
RUN --mount=type=cache,id=av1-rs-data,target=/data,sharing=locked \
    grep -v ' enc/16/' tests/parity/enc-corpus.txt > /enc8.txt && sh tests/parity/fetch.sh /enc8.txt /data \
    && sh tests/parity/profile.sh enc-prep /enc-bench && du -sh /enc-bench
# The video encoder's input (profile.sh video-prep): the first 16-bit photograph, over which
# `run` builds the clip of the video bench.
RUN --mount=type=cache,id=av1-rs-data,target=/data,sharing=locked \
    grep -m 1 ' enc/16/' tests/parity/enc-corpus.txt > /enc16.txt && sh tests/parity/fetch.sh /enc16.txt /data \
    && sh tests/parity/profile.sh video-prep /enc-video && du -sh /enc-video
