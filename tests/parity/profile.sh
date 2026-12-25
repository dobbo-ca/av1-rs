#!/bin/sh
# profile.sh prep <dir> | run <report-dir> (CI only, .github/workflows/profile.yml).
#   prep: copies the bench classes (bench-lib.sh) into <dir>; runs in the image build.
#   run:  where av1-oracle-prof (debug line tables, frame pointers) spends its time with one
#         thread, per class and over all classes: perf when the container may use it, else
#         callgrind. Reports: <class>.srcfile.txt (self time by source file),
#         <class>.symbol.txt, all.srcline.txt, all.memcallers.txt (callers of mem*),
#         all.annotate.<n>.txt and all.noinline.annotate.<n>.txt (instructions of the hottest
#         functions), summary.md.
#         Then the encoder (perf only): av1-encbench-prof (examples/encbench.rs, the same
#         build flags) at Speed::Default with one thread on /enc-bench, with call graphs;
#         enc.children.txt (inclusive), enc.symbol.txt, enc.srcfile.txt (self time),
#         enc.srcfile.callers.txt, enc.dwarf.txt, enc.bench.txt (its timings), in
#         summary.md too.
#         Then the video encoder (perf only, docs/inter-encoder.md step 5c): the clip of the
#         video bench (bench.sh enc video) coded by av1-encbench-video-prof at one thread, with
#         the same reports as video.* (video.bench.txt has the stream hash), and
#         video.groups.txt (self time by source file in the groups of step 5c) and
#         video.intra.txt (the intra search's share of the inter frames), in summary.md too.
#   enc-prep: the encoder bench's photographs (bench-lib.sh enc_photos) into <dir>.
#   video-prep: the first enc/16 photograph of enc-corpus.txt (from /data) into <dir>.
set -u
W=/work
B=/bench
case $1 in
prep)
  . tests/parity/bench-lib.sh
  classes "$2"
  exit 0 ;;
enc-prep)
  . tests/parity/bench-lib.sh
  enc_photos "$2"
  exit 0 ;;
video-prep)
  # The photograph bench.sh enc video builds its clip over.
  vp=$(awk '$1 == "sha256" && $4 ~ /^enc\/16\// { print $4; exit }' tests/parity/enc-corpus.txt)
  mkdir -p "$2" && cp "/data/$vp" "$2/"
  exit ;;
run) REP=$2 ;;
*) echo "usage: profile.sh prep <dir> | enc-prep <dir> | video-prep <dir> | run <report-dir>" >&2; exit 2 ;;
esac
. tests/parity/bench-lib.sh
rm -rf $W; mkdir -p $W/all "$REP"
for c in $CLASSES; do for f in $B/$c/*; do ln -sf "$f" $W/all/; done; done

PERF=
for p in perf $(ls /usr/bin/perf_* 2>/dev/null); do
  if $p record -q -o $W/probe.data -- true >/dev/null 2>&1; then PERF=$p; break; fi
done
{
  echo "## av1-rs profile (1 thread, scalar unless AV1_SIMD says otherwise)"
  echo
} > "$REP/summary.md"
for c in all $CLASSES; do
  d=$B/$c; [ $c = all ] && d=$W/all
  if [ -n "$PERF" ]; then
    $PERF record -q --all-user -F 1999 -g -o $W/$c.data -- sh -c "for i in 1 2 3 4 5; do av1-oracle-prof --null --threads 1 $d $W/o; done" >/dev/null 2>&1
    $PERF report -i $W/$c.data --stdio --no-children --sort srcfile --percent-limit 0.3 -g none > "$REP/$c.srcfile.txt" 2> "$REP/$c.srcfile.err"
    $PERF report -i $W/$c.data --stdio --no-children --sort symbol --percent-limit 0.2 -g none > "$REP/$c.symbol.txt" 2>/dev/null
    top=$REP/$c.srcfile.txt
    grep -q '%' "$top" || top=$REP/$c.symbol.txt
    if [ $c = all ]; then
      $PERF report -i $W/$c.data --stdio --no-children --sort srcline --percent-limit 0.1 -g none > "$REP/all.srcline.txt" 2> "$REP/all.srcline.err"
      # Who calls memmove/memset: one DWARF call-graph record (the glibc mem* kernels are leaf
      # functions without a frame pointer, so frame-pointer unwinding skips their caller).
      $PERF record -q --all-user -F 1999 --call-graph dwarf,65528 -o $W/cg.data -- av1-oracle-prof --null --threads 1 $d $W/o >/dev/null 2>&1
      $PERF report -i $W/cg.data --stdio --no-children -S __memmove_avx512_unaligned_erms,__memset_avx512_unaligned_erms -g graph,0.5,callee,function --percent-limit 0.5 > "$REP/all.memcallers.txt" 2> "$REP/all.memcallers.err"
      # The same run with LLVM inlining off (av1-oracle-noinline): the time of each function
      # on its own, instead of folded into its caller (the absolute times are higher).
      $PERF record -q --all-user -F 1999 -o $W/noinline.data -- sh -c "for i in 1 2 3; do av1-oracle-noinline --null --threads 1 $d $W/o; done" >/dev/null 2>&1
      $PERF report -i $W/noinline.data --stdio --no-children --sort symbol --percent-limit 0.1 -g none > "$REP/all.noinline.symbol.txt" 2>/dev/null
      # The instructions of the hottest functions, with their share of the samples: the top 6
      # symbols of the inlined build (all.annotate.<n>.txt) and the top 10 of the build with
      # inlining off, interleaved with the source lines (all.noinline.annotate.<n>.txt).
      top_syms() { grep -v '^#' "$1" | sed -n 's/.*\[\.\] //p' | sed 's/ *- *- *$//; s/ *$//' | head -n "$2"; }
      n=0
      top_syms "$REP/all.symbol.txt" 6 | while IFS= read -r s; do
        n=$((n + 1))
        { echo "# $s"; $PERF annotate -i $W/$c.data --stdio --no-source -s "$s"; } > "$REP/all.annotate.$n.txt" 2>&1
      done
      n=0
      top_syms "$REP/all.noinline.symbol.txt" 10 | while IFS= read -r s; do
        n=$((n + 1))
        { echo "# $s"; $PERF annotate -i $W/noinline.data --stdio -s "$s"; } > "$REP/all.noinline.annotate.$n.txt" 2>&1
      done
      {
        echo "### all, inlining off"
        echo
        echo '```'
        grep -v '^#' "$REP/all.noinline.symbol.txt" | grep -v '^$' | head -n 40
        echo '```'
        echo
      } >> "$REP/summary.md"
      # dav1d (bookworm's build, its asm on) on the same frames of the same files, one thread:
      # the frame counts come from the av1-rs runs above (<stem>.frames in $W/o).
      {
        echo 'for i in 1 2 3 4 5; do'
        for p in $W/all/*; do
          s=$(basename "${p%.*}")
          n=$(wc -l < "$W/o/$s.frames" 2>/dev/null || echo 0)
          [ "$n" -gt 0 ] && echo "dav1d -q --threads 1 --limit $n -i $p -o /dev/null --muxer null"
        done
        echo 'done'
      } > $W/dav1d.sh
      $PERF record -q --all-user -F 1999 -o $W/dav1d.data -- sh $W/dav1d.sh >/dev/null 2>&1
      $PERF report -i $W/dav1d.data --stdio --no-children --sort symbol --percent-limit 0.1 -g none > "$REP/all.dav1d.symbol.txt" 2>/dev/null
      $PERF report -i $W/dav1d.data --stdio --no-children --sort dso --percent-limit 0.1 -g none > "$REP/all.dav1d.dso.txt" 2>/dev/null
      {
        echo "### dav1d, all"
        echo
        echo '```'
        grep -v '^#' "$REP/all.dav1d.symbol.txt" | grep -v '^$' | head -n 40
        echo '```'
        echo
      } >> "$REP/summary.md"
    fi
  else
    valgrind --tool=callgrind --callgrind-out-file=$W/$c.cg av1-oracle-prof --null --threads 1 $d $W/o >/dev/null 2>&1
    callgrind_annotate --inclusive=no $W/$c.cg > "$REP/$c.symbol.txt" 2>/dev/null
    top=$REP/$c.symbol.txt
  fi
  {
    echo "### $c"
    echo
    echo '```'
    grep -v '^#' "$top" | grep -v '^$' | head -n 25
    echo '```'
    echo
  } >> "$REP/summary.md"
done
# The encoder: one encode per image of a full encbench run (about 50 minutes at one thread),
# with frame-pointer call graphs at 199 Hz: enc.children.txt (inclusive time by symbol),
# enc.symbol.txt (self), enc.srcfile.txt (self by source file), enc.srcfile.callers.txt (the
# functions each source file's samples land in, for inlined integer helpers). The glibc mem*
# kernels have no frame pointer, so their caller comes from a second record with DWARF
# unwinding, cut off after 300 seconds (the first photograph only): enc.dwarf.txt (all symbols,
# with the inlined frames under each). The summary says if that record holds no samples.
# callgrind would take days.
if [ -n "$PERF" ]; then
  $PERF record -q --all-user -F 199 -g -o $W/enc.data -- av1-encbench-prof /enc-bench default 1 > "$REP/enc.bench.txt" 2>&1
  $PERF report -i $W/enc.data --stdio --children --sort symbol --percent-limit 0.5 -g none > "$REP/enc.children.txt" 2>/dev/null
  $PERF report -i $W/enc.data --stdio --no-children --sort symbol --percent-limit 0.2 -g none > "$REP/enc.symbol.txt" 2>/dev/null
  $PERF report -i $W/enc.data --stdio --no-children --sort srcfile --percent-limit 0.3 -g none > "$REP/enc.srcfile.txt" 2> "$REP/enc.srcfile.err"
  $PERF report -i $W/enc.data --stdio --no-children --sort srcfile --percent-limit 1 -g graph,0.5,callee,function > "$REP/enc.srcfile.callers.txt" 2>/dev/null
  $PERF record -q --all-user -F 99 --call-graph dwarf,16384 -o $W/enccg.data -- timeout 300 av1-encbench-prof /enc-bench default 1 >/dev/null 2>&1
  $PERF report -i $W/enccg.data --stdio --no-children --sort symbol -g graph,0.5,callee,function --percent-limit 0.3 > "$REP/enc.dwarf.txt" 2> "$REP/enc.dwarf.err"
  {
    echo "### encoder: encbench, Speed::Default, 1 thread (199 Hz, call graphs)"
    echo
    echo '```'
    cat "$REP/enc.bench.txt"
    echo '```'
    echo
    echo '```'
    grep -v '^#' "$REP/enc.children.txt" | grep -v '^$' | head -n 40
    echo '```'
    echo
    echo '```'
    grep -v '^#' "$REP/enc.symbol.txt" | grep -v '^$' | head -n 40
    echo '```'
    echo
    echo '```'
    grep -v '^#' "$REP/enc.srcfile.txt" | grep -v '^$' | head -n 25
    echo '```'
    echo
    if grep -q '^# Samples:' "$REP/enc.dwarf.txt"; then
      echo "DWARF record (enc.dwarf.txt): $(grep -m 1 '^# Samples:' "$REP/enc.dwarf.txt" | sed 's/^# *//')"
    else
      echo "DWARF record FAILED: enc.dwarf.txt has no samples (see enc.dwarf.err)."
    fi
    echo
  } >> "$REP/summary.md"
else
  echo "No encoder profile: perf was not usable in the container." >> "$REP/summary.md"
fi
# The video encoder (docs/inter-encoder.md step 5c): the clip of bench.sh enc video (`encq vy4m
# pan-noise`, 60 frames of 1920x1080 10-bit over the photograph of video-prep), coded by
# av1-encbench-video-prof (`--features fuzzing,unstable-video`, as av1-encbench-video) with the
# prune spec `default` (Prune::DEFAULT, one encode: no one-tile pass) at one thread. The same
# records and reports as the encoder's, as video.*, and two more:
# - video.groups.txt: the self time in the groups of step 5c. A sample counts by its source file
#   when that is one of the crate's own (src/...), else (a library helper inlined into the
#   crate, glibc, no line table) by the module of the function it landed in; video.srcfile.sym.txt
#   has the pairs it sums.
# - video.intra.txt: the share of the inter frames' samples spent in the intra search, from the
#   DWARF record (300 s), whose inlined frames name it (`code_intra`, `search_luma`, `search_tx`
#   and `search_chroma` inline, or may, into `code_block`, so the frame-pointer record cannot
#   tell it from the inter search). The inter frames start at the first sample in `search_inter`
#   or `prepass`. It overlaps the groups: the intra search's samples are in them too. A lower
#   bound: a stack the unwind cuts off below `code_block` cannot show it; the line counts those.
if [ -n "$PERF" ]; then
  vp=$(ls /enc-video/* 2>/dev/null | head -n 1)
  if [ -n "$vp" ] && av1-encq vy4m pan-noise 1920 1080 60 "$vp" "$vp" $W/clip.y4m > $W/clip.hash 2> "$REP/video.clip.err"; then
    $PERF record -q --all-user -F 199 -g -o $W/video.data -- av1-encbench-video-prof video $W/clip.y4m 1 default > "$REP/video.bench.txt" 2>&1
    $PERF report -i $W/video.data --stdio --children --sort symbol --percent-limit 0.5 -g none > "$REP/video.children.txt" 2>/dev/null
    $PERF report -i $W/video.data --stdio --no-children --sort symbol --percent-limit 0.2 -g none > "$REP/video.symbol.txt" 2>/dev/null
    $PERF report -i $W/video.data --stdio --no-children --sort srcfile --percent-limit 0.3 -g none > "$REP/video.srcfile.txt" 2> "$REP/video.srcfile.err"
    $PERF report -i $W/video.data --stdio --no-children --sort srcfile --percent-limit 1 -g graph,0.5,callee,function > "$REP/video.srcfile.callers.txt" 2>/dev/null
    $PERF report -i $W/video.data --stdio --no-children --sort srcfile,sym --full-source-path --percent-limit 0 -g none > "$REP/video.srcfile.sym.txt" 2> "$REP/video.srcfile.sym.err"
    awk 'function grp(x) {
        if (x ~ /(^|\/)src\/mc\.rs$|src\/simd\/mc\/|av1::mc::|av1::simd::mc::/) return 1
        if (x ~ /src\/enc\/motion\.rs$|av1::enc::motion::/) return 2
        if (x ~ /src\/enc\/rdo\.rs$|src\/simd\/satd\/|av1::enc::rdo::|av1::simd::satd::/) return 3
        if (x ~ /src\/simd\/ftx\/|src\/enc\/fdct\.rs$|av1::simd::ftx::|av1::enc::fdct::/) return 4
        if (x ~ /src\/simd\/quant\/|src\/enc\/quantize\.rs$|av1::simd::quant::|av1::enc::quantize::/) return 5
        return 6 }
      /^#/ || !/%/ { next }
      { p = $1; sub(/%$/, "", p); i = index($0, "[.] "); s = (i ? substr($0, i + 4) : "")
        f = ($2 == "[.]" ? "" : $2)
        g = grp((f ~ /^(\/src\/)?src\//) ? f : s); t[g] += p; all += p }
      END {
        split("src/mc.rs and src/simd/mc (motion compensation)|src/enc/motion.rs (SAD)|src/enc/rdo.rs and src/simd/satd (SATD)|src/simd/ftx and src/enc/fdct.rs (forward transform)|src/simd/quant and src/enc/quantize.rs (quantizer)|the rest (inverse transforms, entropy, intra, filters, ...)", nm, "|")
        for (g = 1; g <= 6; g++) printf "%7.2f%%  %s\n", t[g], nm[g]
        printf "%7.2f%%  total of the samples read\n", all }' "$REP/video.srcfile.sym.txt" > "$REP/video.groups.txt"
    $PERF record -q --all-user -F 99 --call-graph dwarf,16384 -o $W/videocg.data -- timeout 300 av1-encbench-video-prof video $W/clip.y4m 1 default >/dev/null 2>&1
    $PERF report -i $W/videocg.data --stdio --no-children --sort symbol -g graph,0.5,callee,function --percent-limit 0.3 > "$REP/video.dwarf.txt" 2> "$REP/video.dwarf.err"
    $PERF script -i $W/videocg.data -F ip,sym --inline 2> "$REP/video.intra.err" | awk 'BEGIN { RS = "" }
      !on && /search_inter|prepass/ { on = 1 }
      on { n++; if (/code_intra|search_luma|search_tx|search_chroma/) i++; if (!/code_block/) c++ }
      END { if (n) printf "%7.2f%%  intra search in inter frames (%d of %d inter-frame samples, DWARF record; at least: %d have no code_block)\n", 100 * i / n, i, n, c
        else print "intra search in inter frames: no inter-frame sample in the DWARF record (video.intra.err)" }' > "$REP/video.intra.txt"
    {
      echo "### video encoder: encbench video, speed ${ENCBENCH_SPEED:-default}, 1 thread (199 Hz, call graphs)"
      echo
      echo "Clip: \`encq vy4m pan-noise\` 1920x1080 10-bit, 60 frames, over $(basename "$vp") ($(cat $W/clip.hash))."
      echo
      echo '```'
      grep -v '^vframe' "$REP/video.bench.txt"
      echo '```'
      echo
      echo '```'
      grep -v '^#' "$REP/video.children.txt" | grep -v '^$' | head -n 40
      echo '```'
      echo
      echo '```'
      grep -v '^#' "$REP/video.symbol.txt" | grep -v '^$' | head -n 40
      echo '```'
      echo
      echo '```'
      grep -v '^#' "$REP/video.srcfile.txt" | grep -v '^$' | head -n 25
      echo '```'
      echo
      echo "Self time by source file, grouped (video.groups.txt), and the intra search (video.intra.txt):"
      echo
      echo '```'
      cat "$REP/video.groups.txt" "$REP/video.intra.txt"
      echo '```'
      echo
      if grep -q '^# Samples:' "$REP/video.dwarf.txt"; then
        echo "DWARF record (video.dwarf.txt): $(grep -m 1 '^# Samples:' "$REP/video.dwarf.txt" | sed 's/^# *//')"
      else
        echo "DWARF record FAILED: video.dwarf.txt has no samples (see video.dwarf.err)."
      fi
      echo
    } >> "$REP/summary.md"
  else
    echo "No video encoder profile: the clip could not be built (video.clip.err)." >> "$REP/summary.md"
  fi
else
  echo "No video encoder profile: perf was not usable in the container." >> "$REP/summary.md"
fi
[ -n "$PERF" ] && echo "Tool: $PERF (user-space samples, 1999 Hz for the decoders, 199 Hz for the encoder)." >> "$REP/summary.md" || echo "Tool: callgrind (perf was not usable in the container)." >> "$REP/summary.md"
cat "$REP/summary.md"
