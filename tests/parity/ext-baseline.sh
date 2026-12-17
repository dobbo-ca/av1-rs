#!/bin/sh
# ext-baseline.sh <report-dir> <threads>: the baseline table (enc-bench.yml speed `baseline`,
# docs/benchmarks.md, External encoders). The clip of `bench.sh enc video` (`encq vy4m pan-noise`,
# 60 frames of 1920x1080 10-bit 4:2:0 at 30 fps) is timed with av1-rs (`Speed::Default`, the
# default quality, av1-encbench-video) and with SVT-AV1, aomenc and rav1e (/opt/ext/bin, built in
# the image from pinned tags, never linked), each external setting at two fixed quality points, one
# encode at a time, on the first <threads> CPUs (taskset). av1-rs is also coded at a sweep of
# qualities (`encq vclip`, untimed). Every stream is decoded by dav1d and scored frame by frame
# with ssimulacra2 against the clip's frames, as tests/parity/enc-quality.sh scores video. The
# table gives, for each external point, our bytes at its mean score (linear in log bytes between
# our sweep points; never extrapolated). Files: summary.md, results.txt, frames.txt,
# encbench.txt, failures.txt. Exit status: 1 when failures.txt is not empty.
set -u
X=/opt/ext/bin E=/work-ext
N=60 FW=1920 FH=1080
# av1-rs qualities (`default` is EncodeOptions::default().quality and writes the reference
# frames) and the rate control points of the external encoders.
SWEEP="default 60 65 70 75 80 90 95"
SVT_PRESETS="4 6 8 10" SVT_CRFS="20 30"
AOM_SPEEDS="4 6 rt8" AOM_CQS="16 24"
RAV_SPEEDS="6 10" RAV_QS="64 96"

if [ "${1:-}" = job ]; then
  shift
  case $1 in
    vclip) # <quality> <photograph>
      q=$2 vp=$3
      av1-encq vclip pan-noise $FW $FH $N "$vp" "$vp" "$q" 60 "$E/v$q" > "$E/v$q.txt" \
        || { echo "FAIL vclip $q"; exit 0; }
      [ "$q" = default ] || rm -f "$E/v$q".*.ref.ppm ;;
    score) # <name> <stream>: prints `frame <name> <frame> <score>` per frame
      n=$2 s=$3 o=$E/s.$2
      d=ivf; case $s in *.obu) d=section5 ;; esac
      dav1d -q --threads 1 --demuxer "$d" -i "$s" -o "$o.yuv" 2>/dev/null \
        || { echo "FAIL score $n: dav1d"; rm -f "$o".*; exit 0; }
      av1-encq torgbn "$o.yuv" $FW $FH 10 $N "$o" \
        || { echo "FAIL score $n: torgbn"; rm -f "$o".*; exit 0; }
      t=0
      while [ $t -lt $N ]; do
        v=$(ssimulacra2 "$E/vdefault.$t.ref.ppm" "$o.$t.ppm" 2>/dev/null) && [ -n "$v" ] \
          || { echo "FAIL score $n $t: ssimulacra2"; break; }
        echo "frame $n $t $v"
        t=$((t + 1))
      done
      rm -f "$o".* ;;
  esac
  exit 0
fi

REP=$1 T=$2
NT=$(nproc)
ARCH=$(uname -m)
CPU=$(lscpu 2>/dev/null | sed -n 's/^Model name: *//p' | head -n 1)
# The speed targets are tracked on one CPU per architecture (docs/inter-encoder.md 6.2).
case "$ARCH:$CPU" in
  x86_64:*6975P-C* | aarch64:*Neoverse-N2*) REF=yes ;;
  *) REF="no (the targets are tracked on the Intel Xeon 6975P-C and the Neoverse-N2 only)" ;;
esac
C=$((T < NT ? T : NT))
rm -rf "$E"; mkdir -p "$E" "$REP"
: > "$REP/failures.txt"; : > "$E/timed"
vp=/data/$(awk '$1 == "sha256" && $4 ~ /^enc\/16\// { print $4; exit }' tests/parity/enc-corpus.txt)
av1-encq vy4m pan-noise $FW $FH $N "$vp" "$vp" "$E/clip.y4m" > "$E/hash" \
  || { echo "encq vy4m failed on $vp" >> "$REP/failures.txt"; cat "$REP/failures.txt"; exit 1; }

# timed <encoder> <setting> <rate control> <output> <command>...: the command on the first C
# CPUs, at most 3600 s; appends `<encoder> <setting> <rc> <ms> <bytes> <output>` to $E/timed.
timed() {
  e=$1 st=$2 rc=$3 out=$4; shift 4
  t0=$(date +%s%N)
  if timeout 3600 taskset -c "0-$((C - 1))" "$@" > "$E/log" 2>&1 && [ -s "$out" ]; then
    t1=$(date +%s%N)
    echo "$e $st $rc $(((t1 - t0) / 1000000)) $(stat -c %s "$out") $out" >> "$E/timed"
  else
    echo "$e $st $rc: failed or over 3600 s: $(tail -n 1 "$E/log")" >> "$REP/failures.txt"
  fi
}

# 1. Timed, one at a time, nothing else running: ours first (the video bench binary), then each
# external encoder. SVT-AV1 sizes its threads from the online CPUs, not the affinity, so it gets
# --lp 1 at one thread (taskset bounds it either way).
t0=$(date +%s%N)
timeout 3600 taskset -c "0-$((C - 1))" av1-encbench-video video "$E/clip.y4m" "$T" > "$REP/encbench.txt" \
  || echo "encbench video failed or over 3600 s" >> "$REP/failures.txt"
t1=$(date +%s%N)
lp=; [ "$T" = 1 ] && lp="--lp 1"
for p in $SVT_PRESETS; do for c in $SVT_CRFS; do
  o=$E/svt-$p-$c.ivf
  # $lp unquoted: empty, or the two words `--lp 1`.
  timed svt-av1 "preset$p" "crf$c" "$o" "$X/SvtAv1EncApp" -i "$E/clip.y4m" -b "$o" --preset "$p" --crf "$c" \
    --keyint 60 --input-depth 10 -n $N --progress 0 $lp
done; done
for p in $AOM_SPEEDS; do for c in $AOM_CQS; do
  # cpu-used 8 exists in realtime mode only (good mode: 0..6).
  case $p in rt*) u=--rt s=${p#rt} ;; *) u=--good s=$p ;; esac
  o=$E/aom-$p-$c.ivf
  timed aomenc "cpu$p" "cq$c" "$o" "$X/aomenc" "$u" --cpu-used="$s" --passes=1 --end-usage=q --cq-level="$c" \
    --profile=0 --bit-depth=10 --input-bit-depth=10 --threads="$T" --kf-min-dist=60 --kf-max-dist=60 \
    --limit=$N --ivf -q -o "$o" "$E/clip.y4m"
done; done
for p in $RAV_SPEEDS; do for c in $RAV_QS; do
  o=$E/rav1e-$p-$c.ivf
  timed rav1e "speed$p" "q$c" "$o" "$X/rav1e" "$E/clip.y4m" -o "$o" -y -q --speed "$p" --quantizer "$c" \
    --threads "$T" --tile-cols 2 --tile-rows 2 --keyint 60 --min-keyint 60 --limit $N
done; done

# 2. Untimed: our quality sweep, one clip per CPU, then every stream decoded and scored, one per
# CPU (the reference frames are those of the `default` clip).
for q in $SWEEP; do echo "vclip $q $vp"; done | xargs -P "$NT" -L 1 sh "$0" job >> "$REP/failures.txt"
{ for q in $SWEEP; do [ -s "$E/v$q.obu" ] && echo "score v$q $E/v$q.obu"; done
  awk '{ print "score", $1 "-" $2 "-" $3, $6 }' "$E/timed"; } \
  | xargs -P "$NT" -L 1 sh "$0" job > "$E/scores"
grep '^FAIL' "$E/scores" >> "$REP/failures.txt"; grep '^frame ' "$E/scores" > "$REP/frames.txt"

# 3. Checks. The clip of the sweep is the clip of the Y4M (the same hash), the sweep codes the
# bytes of the timed encode, and every scored stream has $N scores.
h0=$(sed -n 's/^hash //p' "$E/hash"); h1=$(sed -n 's/^hash //p' "$E/vdefault.txt" 2>/dev/null)
[ "$h0" = "$h1" ] || echo "clip hash differs: y4m '$h0', vclip '$h1'" >> "$REP/failures.txt"
db=$(awk '$1 == "frame" { s += $4 } END { print s + 0 }' "$E/vdefault.txt" 2>/dev/null)
eb=$(awk '$1 == "video" { print $10 }' "$REP/encbench.txt")
[ "$db" = "$eb" ] || echo "av1-rs bytes differ: vclip '$db', encbench '$eb'" >> "$REP/failures.txt"
# name, frames, mean, min per stream
awk '$1 == "frame" { n[$2]++; s[$2] += $4; if (!($2 in m) || $4 < m[$2]) m[$2] = $4 }
  END { for (k in n) printf "%s %d %.4f %.4f\n", k, n[k], s[k] / n[k], m[k] }' "$REP/frames.txt" > "$E/stats"
awk -v n=$N '$2 != n { print "FAIL " $1 ": " $2 " scores, not " n }' "$E/stats" >> "$REP/failures.txt"

# 4. results.txt. Ours (name, quality, bytes) sorted by quality, then the rows.
: > "$E/ours"
for q in $SWEEP; do
  [ -s "$E/v$q.txt" ] || continue
  echo "$(sed -n 's/^quality //p' "$E/v$q.txt") $(awk '$1 == "frame" { s += $4 } END { print s + 0 }' "$E/v$q.txt") v$q" >> "$E/ours"
done
sort -n "$E/ours" > "$E/ours.sorted"
# av1-rs time: the wall time of the process, as `timed` measures the external encoders.
dsec=$(awk -v ms=$(((t1 - t0) / 1000000)) 'BEGIN { printf "%.3f", ms / 1000 }'); dmpm=$(awk -v s="$dsec" -v n=$N 'BEGIN { printf "%.2f", s / (n / 30) }')
{
  echo "cpu $ARCH $NT $REF $T ${CPU:-unknown CPU}"
  echo "clip $h0 $N 30 $(basename "$vp")"
  sed 's/^/pin /' /opt/ext/pins
  # enc <encoder> <setting> <rc> <threads> <seconds|-> <min per min|-> <bytes> <mean> <min> <av1-rs bytes at the mean|->
  awk -v T="$T" -v N=$N -v dsec="${dsec:--}" -v dmpm="${dmpm:--}" '
    # Our bytes at the score S, linear in log bytes between consecutive points; -1 outside.
    function at(S,   i, f) {
      for (i = 1; i < k; i++)
        if ((s[i] - S) * (s[i + 1] - S) <= 0 && s[i] != s[i + 1]) {
          f = (S - s[i]) / (s[i + 1] - s[i])
          return exp(log(b[i]) + f * (log(b[i + 1]) - log(b[i])))
        }
      return -1
    }
    FILENAME == ARGV[1] { mean[$1] = $3; mn[$1] = $4; next }
    FILENAME == ARGV[2] { if ($3 in mean) { k++; q[k] = $1; b[k] = $2; s[k] = mean[$3]; lo[k] = mn[$3]; nm[k] = $3 } next }
    { name = $1 "-" $2 "-" $3
      if (!(name in mean)) next
      a = at(mean[name])
      sec = $4 / 1000
      x++; ext[x] = sprintf("enc %s %s %s %d %.1f %.2f %d %s %s %s", $1, $2, $3, T, sec, sec / (N / 30), $5, mean[name], mn[name], (a < 0 ? "-" : sprintf("%d", a + 0.5))) }
    END {
      for (i = 1; i <= k; i++) {
        d = (nm[i] == "vdefault")
        printf "enc av1-rs default q%s %d %s %s %d %s %s -\n", q[i], T, (d ? dsec : "-"), (d ? dmpm : "-"), b[i], s[i], lo[i]
      }
      for (i = 1; i <= x; i++) print ext[i]
    }' "$E/stats" "$E/ours.sorted" "$E/timed"
} > "$REP/results.txt"

# 5. summary.md, from results.txt.
{
  echo "## av1-rs against SVT-AV1, aomenc and rav1e on the video clip (information only)"
  echo
  echo "$ARCH, ${CPU:-unknown CPU}, $NT vCPU (nproc). Reference CPU (docs/inter-encoder.md 6.2): $REF. $T thread(s), 10-bit, one key frame per 60 frames; every encode on the first $C CPU(s) (taskset)."
  echo "Clip: 1920x1080 10-bit 4:2:0, $N frames at 30 fps (2 s), a pan with noise over $(basename "$vp") (\`encq vy4m pan-noise\`, $h0). Pins: $(awk '{ printf "%s%s %s %s", (NR > 1 ? "; " : ""), $1, $2, substr($3, 1, 12) }' /opt/ext/pins)."
  echo "Time: wall time of the encoder process, Y4M read and output included (av1-rs: the whole \`av1-encbench-video\` process); minutes per minute is the time over the clip's 2 s. Bytes: the IVF file (av1-rs: the OBU units). SSIMULACRA2: dav1d, \`encq torgbn\`, ssimulacra2 (tests/parity/enc-quality.sh) against the clip's frames, mean and minimum over the $N frames. The last two columns interpolate our sweep (table 2) in log bytes at the score of the row, and compare: negative = we need fewer bytes at that score. Differences of prediction structure, tiles and rate control: docs/benchmarks.md, External encoders."
  echo
  echo "| encoder | setting | rate control | min per min of 1080p30 | s | bytes | SSIMULACRA2 mean | SSIMULACRA2 min | av1-rs bytes at that mean | av1-rs vs it |"
  echo "|---|---|---|---|---|---|---|---|---|---|"
  awk '$1 == "enc" && $2 == "av1-rs" { if (!k++ || $9 < lo) lo = $9; if ($9 > hi) hi = $9 }
    $1 == "enc" && ($2 != "av1-rs" || $6 != "-") {
      if ($2 == "av1-rs") { at = "-"; vs = "-" }
      else if ($11 == "-") { at = "outside our curve (" lo ".." hi ")"; vs = "-" }
      else { at = $11; vs = sprintf("%+.1f%%", ($11 / $8 - 1) * 100) }
      printf "| %s | %s | %s | %.2f | %.1f | %d | %.2f | %.2f | %s | %s |\n", $2, $3, $4, $7, $6, $8, $9, $10, at, vs }' "$REP/results.txt"
  echo
  echo "Our curve (\`Speed::Default\`, \`encq vclip\`, one thread, untimed; the default quality is the row of table 1):"
  echo
  echo "| quality | bytes | SSIMULACRA2 mean | SSIMULACRA2 min |"
  echo "|---|---|---|---|"
  awk '$1 == "enc" && $2 == "av1-rs" { printf "| %s | %d | %.2f | %.2f |\n", substr($4, 2), $8, $9, $10 }' "$REP/results.txt"
  [ -s "$REP/failures.txt" ] && { echo; echo "WARNING: a command failed:"; sed 's/^/    /' "$REP/failures.txt"; }
} > "$REP/summary.md"
cat "$REP/summary.md"
rm -rf "$E"
[ -s "$REP/failures.txt" ] && exit 1
exit 0
