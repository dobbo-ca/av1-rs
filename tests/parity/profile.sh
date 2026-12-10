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
#         build flags) at Speed::Default (ENC_SPEED) with one thread on /enc-bench, with call graphs;
#         enc.children.txt (inclusive), enc.symbol.txt, enc.srcfile.txt (self time),
#         enc.srcfile.callers.txt, enc.srcline.txt (self by source line), enc.dwarf.txt,
#         enc.bench.txt (its timings), in
#         summary.md too.
#   enc-prep: the encoder bench's photographs (bench-lib.sh enc_photos) into <dir>.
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
run) REP=$2 ;;
*) echo "usage: profile.sh prep <dir> | enc-prep <dir> | run <report-dir>" >&2; exit 2 ;;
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
DEC="all $CLASSES"; [ -n "${ENC_ONLY:-}" ] && DEC=
for c in $DEC; do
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
S=${ENC_SPEED:-default}
if [ -n "$PERF" ]; then
  $PERF record -q --all-user -F 199 -g -o $W/enc.data -- av1-encbench-prof /enc-bench "$S" 1 > "$REP/enc.bench.txt" 2>&1
  $PERF report -i $W/enc.data --stdio --children --sort symbol --percent-limit 0.5 -g none > "$REP/enc.children.txt" 2>/dev/null
  $PERF report -i $W/enc.data --stdio --no-children --sort symbol --percent-limit 0.2 -g none > "$REP/enc.symbol.txt" 2>/dev/null
  $PERF report -i $W/enc.data --stdio --no-children --sort srcfile --percent-limit 0.3 -g none > "$REP/enc.srcfile.txt" 2> "$REP/enc.srcfile.err"
  $PERF report -i $W/enc.data --stdio --no-children --sort srcfile --percent-limit 1 -g graph,0.5,callee,function > "$REP/enc.srcfile.callers.txt" 2>/dev/null
  $PERF report -i $W/enc.data --stdio --no-children --sort srcline --percent-limit 0.1 -g none > "$REP/enc.srcline.txt" 2> "$REP/enc.srcline.err"
  for f in code_residual coeff_cost; do
    $PERF report -i $W/enc.data --stdio --no-children --sort symbol,srcline --percent-limit 0.05 -g none 2>/dev/null | grep -F "$f" > "$REP/enc.$f.srcline.txt"
  done
  $PERF record -q --all-user -F 99 --call-graph dwarf,16384 -o $W/enccg.data -- timeout 300 av1-encbench-prof /enc-bench "$S" 1 >/dev/null 2>&1
  $PERF report -i $W/enccg.data --stdio --no-children --sort symbol -g graph,0.5,callee,function --percent-limit 0.3 > "$REP/enc.dwarf.txt" 2> "$REP/enc.dwarf.err"
  # Who calls memmove/memset in the encoder (the same DWARF record): enc.memcallers.txt.
  $PERF report -i $W/enccg.data --stdio --no-children -S __memmove_avx512_unaligned_erms,__memset_avx512_unaligned_erms,__memmove_avx_unaligned_erms,__memset_avx2_unaligned_erms -g graph,0.5,callee,function --percent-limit 0.3 > "$REP/enc.memcallers.txt" 2> "$REP/enc.memcallers.err"
  {
    echo "### encoder: encbench, speed $S, 1 thread (199 Hz, call graphs)"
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
    echo '```'
    grep -v '^#' "$REP/enc.srcline.txt" | grep -v '^$' | head -n 60
    echo '```'
    echo
    for f in code_residual coeff_cost; do
      echo "Self time inside $f by source line:"
      echo '```'
      grep -v '^#' "$REP/enc.$f.srcline.txt" | grep -v '^$' | head -n 60
      echo '```'
      echo
    done
    echo '```'
    grep -v '^#' "$REP/enc.memcallers.txt" | grep -v '^$' | head -n 80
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
[ -n "$PERF" ] && echo "Tool: $PERF (user-space samples, 1999 Hz for the decoders, 199 Hz for the encoder)." >> "$REP/summary.md" || echo "Tool: callgrind (perf was not usable in the container)." >> "$REP/summary.md"
cat "$REP/summary.md"
