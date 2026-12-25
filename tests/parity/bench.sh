#!/bin/sh
# bench.sh <report-dir>: dav1d, aomdec and av1-rs (examples/oracle.rs, the default build and the
# x86-64-v4 build) decode the same frames of each bench class (tests/parity/bench-lib.sh), with
# one thread and with the default threads, in one container. Information only: there is no speed
# bar (docs/benchmarks.md). Wall time of the whole class, best of 5. No decoder writes samples.
# On aarch64: dav1d (with its NEON asm and with --cpumask none) and av1-rs with AV1_SIMD=scalar
# and with NEON, no aomdec and no v4 build.
# A/B mode (av1-oracle-base on PATH, bench.yml input `base`): the A/B time table at
# BENCH_THREADS threads, and at 1 thread the instruction counts of both builds; any failure in
# this mode exits 1.
#
# bench.sh <report-dir> enc <slow|default|quick|fast> <threads>: the encoder instead (enc-bench.yml).
# examples/encbench.rs at that speed and thread count on the photographs of `enc_photos`
# (bench-lib.sh; the first 3 of them at `slow`) and its synthetic 12 MP image, one encode each.
# At `default` also aomenc (--allintra --cpu-used=6, the same thread count) at a matched
# SSIMULACRA2: per photograph, the highest --cq-level (from 40 down in steps of 2) whose score
# is at least ours, scored as tests/parity/enc-quality.sh does (dav1d, `encq torgb`, ssimulacra2
# against `encq refppm`); "not bracketed" when cq 40 already scores at least ours (a higher cq
# might too), a failure when no cq does. Exit status: encbench's (1 when fewer than 5
# photographs are found).
# bench.sh <report-dir> enc video <threads>: the video bench instead (docs/inter-encoder.md 6.2):
# `encq vy4m pan-noise` builds 60 frames of 1920x1080 10-bit 4:2:0 from the first enc/16
# photograph and av1-encbench-video (`--features fuzzing,unstable-video`) times them; the A/B
# input `base` and aomenc do not apply. Exit status: encbench's (1 when the clip cannot be built).
# With ENC_MASKS (comma separated prune specs) the ablation of docs/inter-encoder.md step 5b
# instead: encbench codes the clip once per spec in one process and the table has a row each.
# The summary says whether the runner has the reference CPU of docs/inter-encoder.md 6.2.
set -u
W=/work
REP=$1
NT=$(nproc)
TH=${BENCH_THREADS:-1}
ARCH=$(uname -m)
CPU=$(lscpu 2>/dev/null | sed -n 's/^Model name: *//p' | head -n 1)
# The v4 build and the avx512 tier need AVX-512 (F, BW, VL, DQ, CD); not every hosted x86_64
# runner has it.
AVX512=yes
for f in avx512f avx512bw avx512vl avx512dq avx512cd; do grep -qw "$f" /proc/cpuinfo || AVX512=; done
. tests/parity/bench-lib.sh

if [ "${2:-}" = enc ]; then
  SPEED=$3 T=$4 E=/work-enc
  rm -rf $E; mkdir -p $E/obu "$REP"
  : > "$REP/failures.txt"
  if [ "$SPEED" = video ]; then
    # The video bench (docs/inter-encoder.md 6.2): 2 s of 1920x1080 10-bit 4:2:0 at 30 fps, a pan
    # with noise over the first 16-bit photograph of the corpus (the only file the image fetches
    # in this mode), built by `encq vy4m` and timed by av1-encbench-video. No A/B, no aomenc.
    vp=/data/$(awk '$1 == "sha256" && $4 ~ /^enc\/16\// { print $4; exit }' tests/parity/enc-corpus.txt)
    # ENC_MASKS (enc-bench.yml input `masks`): prune specs, comma separated, the variants of the
    # ablation of docs/inter-encoder.md step 5b, all timed by this one encbench process.
    M=$(echo "${ENC_MASKS:-}" | tr ',' ' ')
    # The speed targets are tracked on one CPU per architecture (docs/inter-encoder.md 6.2).
    case "$ARCH:$CPU" in
      x86_64:*6975P-C* | aarch64:*Neoverse-N2*) REF=yes ;;
      *) REF="no (the targets are tracked on the Intel Xeon 6975P-C and the Neoverse-N2 only)" ;;
    esac
    st=1
    if av1-encq vy4m pan-noise 1920 1080 60 "$vp" "$vp" $E/clip.y4m > $E/hash 2>> "$REP/failures.txt"; then
      # $M unquoted: one argument per spec.
      { av1-encbench-video video $E/clip.y4m "$T" $M; echo $? > $E/status; } | tee "$REP/encbench.txt"
      st=$(cat $E/status)
      [ "$st" = 0 ] || echo "encbench video failed (status $st)" >> "$REP/failures.txt"
    else
      echo "encq vy4m failed on $vp" >> "$REP/failures.txt"
    fi
    clip="Clip: 1920x1080 10-bit 4:2:0, 60 frames at 30 fps (2 s), a pan with noise over $(basename "$vp") (\`encq vy4m pan-noise\`, $(cat $E/hash 2>/dev/null))."
    if [ -n "$M" ]; then
      {
        echo "## av1-rs video encoder ablation (information only)"
        echo
        echo "$ARCH, ${CPU:-unknown CPU}, $NT vCPU (nproc). Reference CPU (docs/inter-encoder.md 6.2): $REF. speed \`${ENCBENCH_SPEED:-default}\` (\`ENCBENCH_SPEED\`), $T thread(s) (\`Limits::max_threads\`), default quality, \`key_interval\` 60 (examples/encbench.rs \`video\` with prune specs). $clip"
        echo "One variant per prune spec (docs/inter-encoder.md steps 5b, 6b and 7; rules 1 intra, 8 chroma, 16 reuse, 32 model (only the 2 distinct residual trials of least SATD score code a residual), 128 newrefs, 256 comprefs, 512 cdfs (a tool of step 10, not a prune: code with LAST's CDFs, decide on the default ones), 2048 filters (the switchable filters of step 10), 4096 mfmv (the temporal motion vector projection of step 10 (b): the stream has \`enable_ref_frame_mvs\`; in the default), 8192 rect16 (16x16 rectangles only where the 8x8 blocks of the split merge in pairs; in the default), 16384 refrank (the integer motion search past the seeds not run on the reference other than LAST whose best seed scores highest, when there are more references than new_refs; in the default), 32768 intraparent (no intra search for a block of a partition other than PARTITION_NONE of a square whose PARTITION_NONE block is inter, unless the block above or to the left is intra or its inter cost is 2048 thousandths of a bit per luma sample or more; in the default), 65536 subpel5 (the sub-pixel motion search scores 5 points per step, not 8: the 4 axis neighbours, then the diagonal between the cheaper of each pair; in the default), 131072 bestsub (at Fast only the reference of least integer cost gets the sub-pixel search, with the quarter step, the others keep their integer vector; in the default), 262144 tworefs (at Fast every single reference candidate only on LAST and the other reference of least integer cost, NEARESTMV alone on the rest; in the default, so the default is all rules, 523193); a spec is \`<rules>\`, \`<rules>-<intra_margin>\` or \`<rules>-<intra_margin>-<new_refs>\`; \`default\` is \`Prune::DEFAULT\`, \`523193-8-3\` (\`261049\` the default without tworefs, \`129977\` without that and bestsub, \`64441\` without that and subpel5, \`31673\` without those and intraparent, \`15289\` without those and refrank, \`7097\` without those and rect16, \`3001\` without those and mfmv, \`2489\` without those and the cdfs, \`441\` without those and the filters), whose bounds a spec of rules alone takes (\`25\` is model, newrefs, comprefs, cdfs, filters, mfmv, rect16, refrank, intraparent, subpel5, bestsub and tworefs off); a \`scalar:\` prefix also runs the motion compensation and SATD of the inter frames on the scalar tier, step 5c, and must print the stream hash of the spec without it), each with its own encoder, all in one process: each frame is coded by every variant in the order of the table before the next frame, so the variants share the runner and its drift. The time is the wall time of each encode call. The key frame is the same in every variant: the spread of its time is the noise of the run. The last two columns count the sub-pixel motion searches per reference (\`DebugHooks::subpel_counts\`; steps 6 and 6b) and the candidates of the inter search per block searched (\`DebugHooks::cand_counts\`; step 7)."
        if [ "${ENCBENCH_SPEED:-}" = slow ]; then
          echo
          echo "At \`slow\` the rules of the tile search (intra, chroma, reuse, model, newrefs, comprefs, rect16, refrank, intraparent, subpel5, bestsub, tworefs) are off whatever the spec: \`Speed::Slow\` takes \`Prune::OFF\` there. Only cdfs, filters and mfmv follow the spec, so the \"rules on\" column overstates the rows."
        fi
        echo
        echo "| spec | rules on | min per min of 1080p30 | s per key frame | s per inter frame (mean) | bytes | s per inter frame vs the first | bytes vs the first | stream hash | sub-pixel searches (LAST / LAST2 / LAST3 / GOLDEN) | candidates per block (single / compound / skip mode) |"
        echo "|---|---|---|---|---|---|---|---|---|---|---|"
        # variant <spec> <frames> <s> <keys> <s per key> <inters> <s per inter> <bytes>
        # <min per min> <hash> <last> <last2> <last3> <golden> <single> <compound> <skip mode> <blocks>
        # A `flat:` and a `scalar:` prefix are stripped before the mask is read ("scalar:25" + 0 is 0 in awk).
        awk 'function rules(s,   r, i, n, o, sc, fl) {
            fl = sub(/^flat:/, "", s) ? "; depth 0" : ""
            sc = (sub(/^scalar:/, "", s) ? "; scalar MC and SATD" : "") fl
            if (s == "default") return "intra, chroma, reuse, model, newrefs, comprefs, cdfs, filters, mfmv, rect16, refrank, intraparent, subpel5, bestsub, tworefs (default)" sc
            split(s, f, "-"); r = f[1] + 0; o = ""
            n = split("intra - - chroma reuse model - newrefs comprefs cdfs - filters mfmv rect16 refrank intraparent subpel5 bestsub tworefs", nm, " ")
            for (i = 1; i <= n; i++) if (int(r / 2 ^ (i - 1)) % 2) o = o (o == "" ? "" : ", ") nm[i]
            return (o == "" ? "none" : o) sc }
          # Candidates per block searched (field 19).
          function per(n) { return ($19 > 0 ? sprintf("%.2f", n / $19) : "-") }
          $1 == "variant" { if (!k++) { fi = $8; fb = $9 }
            printf "| %s | %s | %.2f | %.3f | %.3f | %d | %s | %s | %s | %s / %s / %s / %s | %s / %s / %s |\n", $2, rules($2), $10, $6, $8, $9, (fi > 0 ? sprintf("%+.1f%%", ($8 / fi - 1) * 100) : "-"), (fb > 0 ? sprintf("%+.2f%%", ($9 / fb - 1) * 100) : "-"), $11, $12, $13, $14, $15, per($16), per($17), per($18) }' "$REP/encbench.txt"
      } > "$REP/summary.md"
    else
      {
        echo "## av1-rs video encoder bench (information only)"
        echo
        echo "$ARCH, ${CPU:-unknown CPU}, $NT vCPU (nproc). Reference CPU (docs/inter-encoder.md 6.2): $REF. speed \`${ENCBENCH_SPEED:-default}\` (\`ENCBENCH_SPEED\`), $T thread(s) (\`Limits::max_threads\`), default quality, \`key_interval\` 60 (examples/encbench.rs \`video\`). $clip"
        echo "The time is the wall time of each \`VideoEncoder::encode\` call and of the final \`flush\`; minutes per minute is the encode time over the clip's duration. Targets (docs/inter-encoder.md 6.2, reported on the reference CPUs only), 1 / 4 threads: interim 60 / 20, final 15 / 5, stretch 10 / 3. The one-tile bytes come from a second, untimed encode with the tile layout forced to 1x1 (\`DebugHooks::tile_layout_log2\`), in the 1-thread job only (the bytes do not depend on the thread count)."
        echo
        echo "| min per min of 1080p30 | s per frame | key frames | s per key frame | inter frames | s per inter frame (mean) | bytes | bytes at one tile | tile cost | stream hash |"
        echo "|---|---|---|---|---|---|---|---|---|---|"
        # video <w>x<h> <bd> <frames> <s> <keys> <s per key> <inters> <s per inter> <bytes>
        # <min per min> <hash>
        awk '$1 == "video" { split($0, v, " ") } $1 == "onetile" { o = $2 }
          END { if (!(11 in v)) exit
            c = (o + 0 > 0 ? sprintf("%.2f%%", (v[10] / o - 1) * 100) : "-")
            printf "| %.2f | %.3f | %d | %.3f | %d | %.3f | %d | %s | %s | %s |\n", v[11], (v[4] > 0 ? v[5] / v[4] : 0), v[6], v[7], v[8], v[9], v[10], (o == "" ? "-" : o), c, v[12] }' "$REP/encbench.txt"
      } > "$REP/summary.md"
    fi
    # The vCPU to core layout of the runner (threads per core, cores, sockets, NUMA nodes).
    { echo; echo 'Topology (`lscpu`, then `lscpu -e`: CPU, CORE, SOCKET, NODE):'; echo; echo '```'
      lscpu 2>&1; lscpu -e=CPU,CORE,SOCKET,NODE 2>&1; echo '```'; } >> "$REP/summary.md"
    [ -s "$REP/failures.txt" ] && { echo; echo "WARNING: a command failed:"; sed 's/^/    /' "$REP/failures.txt"; } >> "$REP/summary.md"
    cat "$REP/summary.md"
    rm -rf $E
    exit "$st"
  fi
  enc_photos $E/y4m 2>> "$REP/failures.txt"
  if command -v av1-encbench-base >/dev/null; then
    # A/B (enc-bench.yml input `base`): each photograph encoded by the base build and by this one
    # (the same encbench.rs, ENCBENCH_ONE), the order alternating from one photograph to the
    # next, so drift and warm-up of the runner cancel. No aomenc.
    : > $E/ab-base; : > $E/ab
    n=0
    want=5; [ "$SPEED" = slow ] && want=3
    for y in $E/y4m/*.y4m; do
      n=$((n + 1))
      { [ "$SPEED" != slow ] || [ $n -le 3 ]; } || break
      if [ $((n % 2)) = 1 ]; then order="-base this"; else order="this -base"; fi
      for w in $order; do
        [ "$w" = this ] && w=
        rm -rf $E/one; mkdir $E/one; ln -s "$y" $E/one/
        s=$SPEED; [ -n "$w" ] && s=${ENC_BASE_SPEED:-$SPEED}
        ENCBENCH_ONE=1 av1-encbench$w $E/one "$s" "$T" > $E/one.txt || echo "encbench$w failed on $y" >> "$REP/failures.txt"
        echo "encbench$w: $(grep '^photo ' $E/one.txt)"
        grep '^photo ' $E/one.txt >> "$E/ab$([ -n "$w" ] && echo -base)"
      done
    done
    # As in the normal mode: too few photographs fail the job (3 for slow, else 5).
    [ "$(wc -l < $E/ab)" -ge $want ] || echo "A/B: only $(wc -l < $E/ab) photographs timed, $want needed" >> "$REP/failures.txt"
    {
      echo "## av1-rs encoder A/B (information only)"
      echo
      echo "$ARCH, ${CPU:-unknown CPU}, $NT vCPU (nproc). Speed $SPEED (base at ${ENC_BASE_SPEED:-$SPEED}), $T thread(s). Base $(cat /ab-base.rev) against this commit, same runner, each photograph encoded by both builds, the order alternating."
      echo
      echo "| photograph | base s | this s | base / this | base bytes | this bytes |"
      echo "|---|---|---|---|---|---|"
      awk 'function med(v, k,   i, j, x) { for (i = 2; i <= k; i++) { x = v[i]; for (j = i - 1; j >= 1 && v[j] > x; j--) v[j + 1] = v[j]; v[j + 1] = x } return v[int((k + 1) / 2)] }
        FILENAME == ARGV[1] { bs[$2] = $4; bb[$2] = $6; next }
        { k++; b[k] = bs[$2]; t[k] = $4; printf "| %s | %.3f | %.3f | %.3f | %d | %d |\n", $2, bs[$2], $4, (bs[$2] > 0 && $4 > 0 ? bs[$2] / $4 : 0), bb[$2], $6 }
        END { mb = med(b, k); mt = med(t, k); printf "| median of %d | %.3f | %.3f | %.3f | | |\n", k, mb, mt, (mt > 0 ? mb / mt : 0) }' $E/ab-base $E/ab
    } > "$REP/summary.md"
    [ -s "$REP/failures.txt" ] && { echo; echo "WARNING: a command failed:"; sed 's/^/    /' "$REP/failures.txt"; } >> "$REP/summary.md"
    cat "$REP/summary.md"
    st=0; [ -s "$REP/failures.txt" ] && st=1
    rm -rf $E
    exit $st
  fi
  { av1-encbench $E/y4m "$SPEED" "$T" $E/obu; echo $? > $E/status; } | tee "$REP/encbench.txt"
  st=$(cat $E/status)
  : > $E/aom
  # score <obu>: SSIMULACRA2 of its dav1d decode against $E/ref.ppm ($w x $h).
  score() {
    dav1d -q --threads "$T" --demuxer section5 -i "$1" -o $E/dec.yuv 2>/dev/null \
      && av1-encq torgb $E/dec.yuv "$w" "$h" 8 420 $E/dec.ppm \
      && ssimulacra2 $E/ref.ppm $E/dec.ppm 2>/dev/null
  }
  if [ "$SPEED" = default ] && [ "$st" = 0 ]; then
    for y in $E/y4m/*.y4m; do
      n=$(basename "$y" .y4m)
      av1-encq refppm "/data/enc/8/$n.png" $E/ref.ppm > $E/dim || { echo "refppm failed on $n" >> "$REP/failures.txt"; continue; }
      read -r w h _ < $E/dim
      s=$(score $E/obu/$n.obu) || { echo "score failed on $n" >> "$REP/failures.txt"; continue; }
      cq=40 found=
      while [ $cq -ge 0 ]; do
        t0=$(date +%s%N)
        aomenc --allintra --cpu-used=6 --threads="$T" --passes=1 --end-usage=q --cq-level=$cq --profile=0 \
          --bit-depth=8 --obu -q -o $E/aom.obu "$y" 2>/dev/null || { echo "aomenc failed on $n cq $cq" >> "$REP/failures.txt"; found=err; break; }
        t1=$(date +%s%N)
        a=$(score $E/aom.obu) || { echo "score failed on $n aomenc cq $cq" >> "$REP/failures.txt"; found=err; break; }
        if awk -v a="$a" -v s="$s" 'BEGIN { exit !(a + 0 >= s + 0) }'; then found=1; break; fi
        cq=$((cq - 2))
      done
      # <name> <our score> <our bytes> <cq> <aomenc score> <aomenc bytes> <aomenc ms> <bracketed>
      case $found in
        1) echo "$n $s $(stat -c %s $E/obu/$n.obu) $cq $a $(stat -c %s $E/aom.obu) $(((t1 - t0) / 1000000)) $([ $cq -lt 40 ] && echo yes || echo no)" >> $E/aom ;;
        '') echo "aomenc reaches our score ($s) at no cq from 40 to 0 on $n" >> "$REP/failures.txt" ;;
      esac
    done
  fi
  {
    echo "## av1-rs encoder bench (information only)"
    echo
    echo "$ARCH, ${CPU:-unknown CPU}, $NT vCPU (nproc). Speed $SPEED, $T thread(s) (\`Limits::max_threads\`), default quality, 8-bit 4:2:0 (examples/encbench.rs)."
    echo "One encode per image; the time is the wall time of the \`encode\` call. Target of \`Speed::Default\` (docs/encoder.md): a 12 MP photograph in at most 10 s with 1 thread, 3 s with 4 threads."
    echo
    echo "| image | MP | s | MP/s | bytes |"
    echo "|---|---|---|---|---|"
    awk '$1 == "photo" || $1 == "synthetic" { printf "| %s | %.2f | %s | %s | %s |\n", $2, $3 / 1e6, $4, $5, $6 }' "$REP/encbench.txt"
    awk '$1 == "median" { printf "| median of %s photographs | | %s | %s | |\n\n12 MP at the median rate: %.1f s.\n", $2, $3, $4, ($4 > 0 ? 12 / $4 : 0) }' "$REP/encbench.txt"
    if [ -s $E/aom ]; then
      echo
      echo "### aomenc at a matched SSIMULACRA2 ($T thread(s))"
      echo
      echo "aomenc 3.6.0 --allintra --cpu-used=6 --end-usage=q: the highest --cq-level (40 down in steps of 2) whose score is at least ours; \"40, not bracketed\" when cq 40 already is (aomenc's quality may be higher than ours, so the row is no match and is left out of the medians). Time: ours is the \`encode\` call only, aomenc's the whole process (startup, Y4M read, .obu write); one run, wall time."
      echo
      echo "| photograph | ours score | ours bytes | ours s | cq | aomenc score | aomenc bytes | aomenc s | ours / aomenc bytes | ours / aomenc time |"
      echo "|---|---|---|---|---|---|---|---|---|---|"
      awk 'FILENAME == ARGV[1] { if ($1 == "photo") t[$2] = $4; next }
        { s = t[$1] + 0; a = $7 / 1000; printf "| %s | %.2f | %d | %.1f | %s | %.2f | %d | %.2f | %.3f | %.1f |\n", $1, $2, $3, s, $4 ($8 == "no" ? ", not bracketed" : ""), $5, $6, a, $3 / $6, (a > 0 ? s / a : 0) }' \
        "$REP/encbench.txt" $E/aom
      awk 'FILENAME == ARGV[1] { if ($1 == "photo") t[$2] = $4; next }
        $8 == "no" { next }
        { n++; at[n] = $7 / 1000; br[n] = $3 / $6; tr[n] = (at[n] > 0 ? t[$1] / at[n] : 0) }
        function med(v,   i, j, x) { for (i = 2; i <= n; i++) { x = v[i]; for (j = i - 1; j >= 1 && v[j] > x; j--) v[j + 1] = v[j]; v[j + 1] = x } return v[int((n + 1) / 2)] }
        END { if (n) printf "\nMedian over %d bracketed photographs: aomenc %.2f s; ours / aomenc bytes %.3f, time %.1f.\n", n, med(at), med(br), med(tr) }' \
        "$REP/encbench.txt" $E/aom
    fi
  } > "$REP/summary.md"
  [ -s "$REP/failures.txt" ] && { echo; echo "WARNING: a command failed, or aomenc matched our score at no cq:"; sed 's/^/    /' "$REP/failures.txt"; } >> "$REP/summary.md"
  cat "$REP/summary.md"
  rm -rf $E
  exit "$st"
fi

rm -rf $W; mkdir -p "$REP" $W
: > "$REP/failures.txt"
classes $W/c 2>> "$REP/failures.txt"

# The frames av1-rs outputs per stream (every frame of profile 0, the leading intra frames of
# profile 1 and 2); dav1d and aomdec decode the same number.
for c in $CLASSES; do
  av1-oracle --null --threads 1 $W/c/$c $W/f/$c >/dev/null 2>&1 || echo "av1-oracle exited non-zero on $c" >> "$REP/failures.txt"
done

ms() {
  t0=$(date +%s%N); "$@" >/dev/null 2>&1 || echo "failed: $*" >> "$REP/failures.txt"; t1=$(date +%s%N)
  echo $(((t1 - t0) / 1000000))
}
best() {
  b=
  for _ in 1 2 3 4 5; do
    t=$(ms "$@")
    if [ -z "$b" ] || [ "$t" -lt "$b" ]; then b=$t; fi
  done
  echo "$b"
}
# each <class> <cmd...>: runs <cmd> <file> <frames> for every file of the class.
each() {
  c=$1; shift
  for p in $W/c/$c/*; do
    n=$(wc -l < "$W/f/$c/$(basename "${p%.*}").frames" 2>/dev/null || echo 0)
    [ "$n" -gt 0 ] || continue
    "$@" "$p" "$n" || return 1
  done
}
dav() { dav1d -q --threads "$1" --limit "$3" -i "$2" -o /dev/null --muxer null; }
davc() { dav1d -q --cpumask none --threads "$1" --limit "$3" -i "$2" -o /dev/null --muxer null; }
aom() { aomdec --rawvideo --threads="$1" --limit="$3" -o /dev/null "$2"; }
rs() { "$1" --null --threads "$2" "$W/c/$3" $W/o; }
num() { case ${1:-} in '' | *[!0-9]*) return 1 ;; esac; }
ratio() { num "$1" && num "$2" && [ "$2" -gt 0 ] && echo "$(($1 * 100 / $2))%" || echo "-"; }

table() {
  tn=$1 dt=$2 at=$3
  echo "| class | streams | frames | dav1d ms | aomdec ms | av1-rs ms | av1-rs v4 ms | av1-rs / dav1d | v4 / dav1d | av1-rs / aomdec |"
  echo "|---|---|---|---|---|---|---|---|---|---|"
  sd=0 sa=0 sr=0 sv=0
  for c in $CLASSES; do
    d=$(best each $c dav $dt); a=$(best each $c aom $at)
    r=$(best rs av1-oracle $tn $c)
    v=-; [ -n "$AVX512" ] && v=$(best rs av1-oracle-v4 $tn $c) && sv=$((sv + v))
    sd=$((sd + d)) sa=$((sa + a)) sr=$((sr + r))
    echo "| $c | $(ls $W/c/$c | wc -l) | $(cat $W/f/$c/*.frames 2>/dev/null | wc -l) | $d | $a | $r | $v | $(ratio $r $d) | $(ratio $v $d) | $(ratio $r $a) |"
  done
  [ -n "$AVX512" ] || sv=-
  echo "| all | | | $sd | $sa | $sr | $sv | $(ratio $sr $sd) | $(ratio $sv $sd) | $(ratio $sr $sa) |"
}

permille() { num "$1" && num "$2" && [ "$2" -gt 0 ] && { x=$(($1 * 1000 / $2)); echo "$((x / 10)).$((x % 10))%"; } || echo "-"; }
# ivfcut <file> <frames>: keeps the IVF file header (its length at bytes 6-7, at least 32, as
# examples/oracle.rs reads it) and the first <frames> frames (a 12 byte header whose first 4
# bytes are the little-endian size, then the data). od reads in host order: both hosts are
# little-endian.
ivfcut() {
  o=$(od -An -tu2 -j6 -N2 "$1" | tr -d ' '); [ "$o" -ge 32 ] || o=32
  i=0
  while [ $i -lt "$2" ]; do o=$((o + 12 + $(od -An -tu4 -j$o -N4 "$1" | tr -d ' '))); i=$((i + 1)); done
  head -c $o "$1" > "$1.cut" && mv "$1.cut" "$1"
}
# ab <threads>: the default build of the base commit (av1-oracle-base, bench.yml input `base`)
# against this commit's, the two runs of each round one after the other, best of 7 rounds; the
# ratio in tenths of a percent. Both decode the same frames: each IVF stream is cut to the frames
# the base decodes (a base that stops at an inter frame), in a copy of the class in $W/ab.
ab() {
  echo "| class | base ms | this ms | this / base |"
  echo "|---|---|---|---|"
  sb=0 st=0 vb=0 vt=0
  for c in $CLASSES; do
    rm -rf $W/ab/$c $W/abf; mkdir -p $W/ab/$c && cp $W/c/$c/* $W/ab/$c/
    av1-oracle-base --null --threads 1 $W/ab/$c $W/abf >/dev/null 2>&1
    for p in $W/ab/$c/*.ivf; do
      [ -f "$p" ] || continue
      k=$(cat "$W/abf/$(basename "${p%.*}").frames" 2>/dev/null | wc -l)
      [ "$k" -gt 0 ] && ivfcut "$p" "$k"
    done
    b= t=
    for _ in 1 2 3 4 5 6 7; do
      x=$(ms av1-oracle-base --null --threads $1 $W/ab/$c $W/o); { [ -z "$b" ] || [ "$x" -lt "$b" ]; } && b=$x
      x=$(ms av1-oracle --null --threads $1 $W/ab/$c $W/o); { [ -z "$t" ] || [ "$x" -lt "$t" ]; } && t=$x
    done
    sb=$((sb + b)) st=$((st + t))
    case $c in avif*) vb=$((vb + b)) vt=$((vt + t)) ;; esac
    echo "| $c | $b | $t | $(permille $t $b) |"
  done
  echo "| all | $sb | $st | $(permille $st $sb) |"
  echo "| streams (all but AVIF) | $((sb - vb)) | $((st - vt)) | $(permille $((st - vt)) $((sb - vb))) |"
  echo "| AVIF (avif8 + avifhi) | $vb | $vt | $(permille $vt $vb) |"
}

# pgo <threads>: the PGO build of this commit (av1-oracle-pgo, Dockerfile bench-pgo) against its
# default build, the two runs of each round one after the other, best of 7 rounds.
pgo() {
  echo "| class | default ms | pgo ms | pgo / default |"
  echo "|---|---|---|---|"
  sb=0 st=0
  for c in $CLASSES; do
    b= t=
    for _ in 1 2 3 4 5 6 7; do
      x=$(ms rs av1-oracle $1 $c); { [ -z "$b" ] || [ "$x" -lt "$b" ]; } && b=$x
      x=$(ms rs av1-oracle-pgo $1 $c); { [ -z "$t" ] || [ "$x" -lt "$t" ]; } && t=$x
    done
    sb=$((sb + b)) st=$((st + t))
    echo "| $c | $b | $t | $(permille $t $b) |"
  done
  echo "| all | $sb | $st | $(permille $st $sb) |"
}

# tiers: av1-rs with each SIMD tier forced (AV1_SIMD), one thread; which tier wins per class.
tiers() {
  echo "| class | scalar ms | avx2 ms | avx512 ms (best) | avx2 / scalar | avx512 / avx2 |"
  echo "|---|---|---|---|---|---|"
  for c in $CLASSES; do
    export AV1_SIMD=scalar; s=$(best rs av1-oracle 1 $c)
    export AV1_SIMD=avx2; x=$(best rs av1-oracle 1 $c)
    unset AV1_SIMD; z=-; [ -n "$AVX512" ] && z=$(best rs av1-oracle 1 $c)
    echo "| $c | $s | $x | $z | $(ratio $x $s) | $(ratio $z $x) |"
  done
}

# neon <av1-rs threads> <dav1d threads>: aarch64, dav1d with and without its asm, av1-rs scalar
# and NEON (the best tier).
neon() {
  tn=$1 dt=$2
  echo "| class | streams | frames | dav1d ms | dav1d C ms | av1-rs scalar ms | av1-rs neon ms | neon / scalar | neon / dav1d | dav1d / dav1d C |"
  echo "|---|---|---|---|---|---|---|---|---|---|"
  sd=0 sc=0 ss=0 sn=0
  for c in $CLASSES; do
    d=$(best each $c dav $dt); dc=$(best each $c davc $dt)
    export AV1_SIMD=scalar; s=$(best rs av1-oracle $tn $c)
    unset AV1_SIMD; n=$(best rs av1-oracle $tn $c)
    sd=$((sd + d)) sc=$((sc + dc)) ss=$((ss + s)) sn=$((sn + n))
    echo "| $c | $(ls $W/c/$c | wc -l) | $(cat $W/f/$c/*.frames 2>/dev/null | wc -l) | $d | $dc | $s | $n | $(ratio $n $s) | $(ratio $n $d) | $(ratio $d $dc) |"
  done
  echo "| all | | | $sd | $sc | $ss | $sn | $(ratio $sn $ss) | $(ratio $sn $sd) | $(ratio $sd $sc) |"
}

{
  echo "## av1-rs bench (information only)"
  echo
  echo "$ARCH, ${CPU:-unknown CPU}, $NT threads (nproc). Classes: tests/parity/bench-lib.sh. Best of 5 wall times; no decoder writes samples."
  echo
  if command -v av1-oracle-base >/dev/null; then
    echo "### A/B: this commit against the base $(cat /ab-base.rev 2>/dev/null) (default build, best of 7 rounds, $TH thread(s))"
    echo
    ab "$TH"
    echo
  fi
  if command -v av1-oracle-pgo >/dev/null; then
    echo "### PGO: this commit built with -Cprofile-use (trained on these classes) against its default build (best of 7 rounds)"
    echo
    echo "1 thread:"
    echo
    pgo 1
    echo
    echo "default threads ($NT):"
    echo
    pgo $NT
    echo
  fi
  if [ "$ARCH" = aarch64 ]; then
    echo "dav1d C: dav1d --cpumask none (its C code, no NEON asm). av1-rs scalar: AV1_SIMD=scalar."
    echo
    echo "### 1 thread"
    echo
    neon 1 1
    echo
    echo "### default threads ($NT)"
    echo
    neon $NT 0
  else
    echo "av1-rs v4: built with -C target-cpu=x86-64-v4, fat LTO and panic=abort.$([ -n "$AVX512" ] || echo " This CPU has no AVX-512: no v4 times and no avx512 tier.")"
    echo
    echo "### 1 thread"
    echo
    table 1 1 1
    echo
    echo "### default threads ($NT)"
    echo
    table $NT 0 $NT
    echo
    echo "### SIMD tiers (av1-rs default build, 1 thread)"
    echo
    tiers
  fi
} > "$REP/summary.md"

# Instruction counts (A/B mode, 1-thread cell): this build and the base build under callgrind,
# 1 thread, one oracle run per input of the fixed subset tests/parity/bench-count.txt; almost
# free of runner noise. An IVF input is first cut to the frames the base build outputs, so a
# branch that decodes more (inter decoding switched on) is counted on the same frames. An input
# must then give the same frame count and decode result in both builds (at least one frame), a
# count and function rows from both, else it is a failure. callgrind cannot run AVX-512
# code: on a host whose default tier is avx512 the counts run with AV1_SIMD=avx2.
#  ic.tsv: class input base this; fn.tsv: group build instructions function (self)
# icount <this|base> <group> <out-dir>: the instructions of one oracle run on $W/ic/in; adds the
# functions to $W/ic/fn.new.
icount() {
  o=av1-oracle; [ "$1" = base ] && o=av1-oracle-base
  rm -rf "$3" $W/ic/cg; mkdir -p "$3"
  valgrind --tool=callgrind --callgrind-out-file=$W/ic/cg $o --null --threads 1 $W/ic/in "$3" >/dev/null 2>&1 || return 1
  callgrind_annotate --threshold=99.9 $W/ic/cg 2>/dev/null | awk -v g="$2" -v v="$1" '
    /PROGRAM TOTALS/ { next }
    /^ *[0-9][0-9,]* +(\( *[0-9.]+%\) +)?[^ ]/ {
      c = $1; gsub(/,/, "", c); sub(/^ *[0-9,]+ +(\( *[0-9.]+%\) +)?/, ""); sub(/ \[[^]]*\]$/, "")
      sub(/^[^:]*:/, ""); print g "\t" v "\t" c "\t" $0 }' | sed -E 's/::h[0-9a-f]{16}$//' >> $W/ic/fn.new
  awk '/^(summary|totals):/ { n = $2 } END { if (n > 0) print n; else exit 1 }' $W/ic/cg
}
# sig <out-stem>: the frame count and the error class of one oracle decode.
sig() { echo "$(cat "$1.frames" 2>/dev/null | wc -l) $(cat "$1.err" 2>/dev/null)"; }
if command -v av1-oracle-base >/dev/null && [ "$TH" = 1 ]; then
  simd="the default dispatch of $ARCH"
  if [ "$ARCH" = x86_64 ] && [ -n "$AVX512" ]; then
    export AV1_SIMD=avx2
    simd="AV1_SIMD=avx2 (this host's default is avx512, which callgrind cannot run)"
  fi
  mkdir -p $W/ic; : > $W/ic.tsv; : > $W/fn.tsv
  while read -r c re; do
    case $c in '' | '#'*) continue ;; esac
    g=intra; case $c in avif | inter) g=$c ;; esac
    s=$W/ic/sel; rm -rf $s; mkdir -p $s
    if [ "$g" != intra ]; then
      pick $s "$re"
    else
      for p in $W/c/$c/*; do basename "$p" | grep -Eq "$re" && cp "$p" $s/; done
    fi
    [ -n "$(ls $s)" ] || echo "count: no input of $c matches $re" >> "$REP/failures.txt"
    for p in $s/*; do
      [ -f "$p" ] || continue
      n=$(basename "$p"); rm -rf $W/ic/in $W/ic/pre; mkdir -p $W/ic/in; cp "$p" $W/ic/in/
      av1-oracle-base --null --threads 1 $W/ic/in $W/ic/pre >/dev/null 2>&1
      k=$(cat "$W/ic/pre/${n%.*}.frames" 2>/dev/null | wc -l)
      case $n in *.ivf) [ "$k" -gt 0 ] && ivfcut "$W/ic/in/$n" "$k" ;; esac
      : > $W/ic/fn.new
      if t=$(icount this $g $W/ic/ot) && b=$(icount base $g $W/ic/ob); then
        y=$(sig "$W/ic/ot/${n%.*}"); z=$(sig "$W/ic/ob/${n%.*}")
        if [ "$(cut -f2 $W/ic/fn.new | sort -u | wc -l)" -ne 2 ]; then
          echo "count: no function table for $c $n" >> "$REP/failures.txt"
        elif [ "$y" = "$z" ] && [ "${y%% *}" -gt 0 ]; then
          printf '%s\t%s\t%s\t%s\n' "$c" "$n" "$b" "$t" >> $W/ic.tsv
          cat $W/ic/fn.new >> $W/fn.tsv
        else
          echo "count: $c $n decodes differently (frames, error): this '$y', base '$z'" >> "$REP/failures.txt"
        fi
      else
        echo "count: callgrind failed on $c $n" >> "$REP/failures.txt"
      fi
    done
  done < tests/parity/bench-count.txt
  unset AV1_SIMD
  {
    echo
    echo "### A/B: instructions, base build vs this build (callgrind, 1 thread, fixed subset)"
    echo
    echo "$(valgrind --version), $simd. Inputs: tests/parity/bench-count.txt. Change: (this - base) / base."
    echo
    echo "| class | inputs | base instructions | this instructions | change |"
    echo "|---|---|---|---|---|"
    awk -F'\t' '
      function row(k, l) { if (N[k]) printf "| %s | %d | %.0f | %.0f | %+.3f%% |\n", l, N[k], B[k], H[k], 100 * (H[k] - B[k]) / B[k] }
      { if (!($1 in N)) O[++m] = $1; N[$1]++; B[$1] += $3; H[$1] += $4
        g = ($1 == "avif" ? "AVIF files" : $1 == "inter" ? "inter streams" : "intra streams"); N[g]++; B[g] += $3; H[g] += $4 }
      END { for (i = 1; i <= m; i++) row(O[i], O[i]); row("intra streams", "**intra streams**"); row("AVIF files", "**AVIF files**"); row("inter streams", "**inter streams**") }' $W/ic.tsv
    for g in intra avif inter; do
      echo
      echo "Self instructions per function, $g, the 25 largest changes (base, this, change in % of the base total):"
      echo
      echo '```'
      awk -F'\t' -v g=$g '$1 == g { if ($2 == "base") { B[$4] += $3; T += $3 } else H[$4] += $3; S[$4] = 1 }
        END { if (T > 0) for (f in S) { d = H[f] - B[f]
          printf "%.0f\t%14.0f %14.0f %+8.3f%%  %s\n", (d < 0 ? -d : d), B[f], H[f], 100 * d / T, f } }' \
        $W/fn.tsv | sort -rn | head -n 25 | cut -f2- | cut -c1-220
      echo '```'
    done
  } >> "$REP/summary.md"
fi

[ -s "$REP/failures.txt" ] && { echo; echo "WARNING: a command failed, its times are not meaningful:"; sed 's/^/    /' "$REP/failures.txt"; } >> "$REP/summary.md"
cat "$REP/summary.md"
# A/B mode: a failed cell is never a pass.
if command -v av1-oracle-base >/dev/null && [ -s "$REP/failures.txt" ]; then exit 1; fi
