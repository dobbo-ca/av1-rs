#!/bin/sh
# bench.sh <report-dir>: dav1d, aomdec and av1-rs (examples/oracle.rs, the default build and the
# x86-64-v4 build) decode the same frames of each bench class (tests/parity/bench-lib.sh), with
# one thread and with the default threads, in one container. Information only: there is no speed
# bar (docs/benchmarks.md). Wall time of the whole class, best of 5. No decoder writes samples.
# On aarch64: dav1d (with its NEON asm and with --cpumask none) and av1-rs with AV1_SIMD=scalar
# and with NEON, no aomdec and no v4 build.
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
set -u
W=/work
REP=$1
NT=$(nproc)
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

# The frames av1-rs outputs per stream (the leading intra frames); dav1d and aomdec decode the
# same number.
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

# ab <threads>: the default build of the base commit (av1-oracle-base, bench.yml input `base`)
# against this commit's, the two runs of each round one after the other, best of 7 rounds; the
# ratio in tenths of a percent.
permille() { num "$1" && num "$2" && [ "$2" -gt 0 ] && { x=$(($1 * 1000 / $2)); echo "$((x / 10)).$((x % 10))%"; } || echo "-"; }
ab() {
  echo "| class | base ms | this ms | this / base |"
  echo "|---|---|---|---|"
  sb=0 st=0
  for c in $CLASSES; do
    b= t=
    for _ in 1 2 3 4 5 6 7; do
      x=$(ms rs av1-oracle-base $1 $c); { [ -z "$b" ] || [ "$x" -lt "$b" ]; } && b=$x
      x=$(ms rs av1-oracle $1 $c); { [ -z "$t" ] || [ "$x" -lt "$t" ]; } && t=$x
    done
    sb=$((sb + b)) st=$((st + t))
    echo "| $c | $b | $t | $(permille $t $b) |"
  done
  echo "| all | $sb | $st | $(permille $st $sb) |"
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
    echo "### A/B: this commit against the base $(cat /ab-base.rev 2>/dev/null) (default build, best of 7 rounds)"
    echo
    echo "1 thread:"
    echo
    ab 1
    echo
    echo "default threads ($NT):"
    echo
    ab $NT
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
[ -s "$REP/failures.txt" ] && { echo; echo "WARNING: a command failed, its times are not meaningful:"; sed 's/^/    /' "$REP/failures.txt"; } >> "$REP/summary.md"
cat "$REP/summary.md"
