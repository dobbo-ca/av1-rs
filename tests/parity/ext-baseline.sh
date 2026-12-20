#!/bin/sh
# ext-baseline.sh <report-dir> <threads>: the baseline table (enc-bench.yml speed `baseline`,
# docs/benchmarks.md, External encoders). Per clip: the clips are `encq vy4m pan-noise` (the
# clip of `bench.sh enc video`: a pan with noise, 60 frames of 1920x1080 10-bit 4:2:0 at 30
# fps), `encq vy4m pan` (the same pan, clean) and the natural clips of ext-clips.txt (their first
# 60 frames, converted to 10-bit 30 fps). Each is timed with av1-rs (`av1-encbench-video`:
# Speed::Default, Fast and Quick at the default quality) and with SVT-AV1, aomenc and rav1e
# (/opt/ext/bin, built in the image from pinned tags, never linked), each external setting at
# two fixed quality points, one encode at a time,
# on the first <threads> CPUs (taskset). av1-rs is also coded at a sweep of qualities (`encq
# vclip`, untimed). Every stream is decoded by dav1d and scored frame
# by frame with ssimulacra2 against the clip's frames, as tests/parity/enc-quality.sh scores
# video. The table gives, for each row, our Default bytes at its mean score (linear in log
# bytes between our sweep points; never extrapolated). ENC_CLIPS (environment, names separated
# by commas or blanks; empty = all) picks the clips.
# Files: summary.md, results.txt, frames.txt, encbench.txt, failures.txt (and counts.txt in the
# gate mode: per clip and tag, `iparent` and `itime` of `encq vclip`). Exit status: 1 when
# failures.txt is not empty. ENC_RATECAP (environment, kbit/s, as enc-bench.yml input `ratecap`;
# empty = off; read in the gate mode only): the gate mode codes its spec sweeps with that rate
# cap (`ENCQ_RATECAP`) and adds the bytes of each frame, and any refused frame, to counts.txt.
# A refused stream ends early, so its score fails and the run is red; that failure is the record.
set -u
X=/opt/ext/bin E=/work-ext
N=60 FW=1920 FH=1080
# The synthetic clips (the `encq` motion is the name).
CLIPS="pan-noise pan"
# av1-rs <speed>:<quality> points (`default` is EncodeOptions::default().quality and writes
# the reference frames of a clip; the other qualities and Fast give the curves).
OURS="default:default default:60 default:65 default:70 default:75 default:80 default:90 default:95
  fast:default fast:70 fast:95 quick:default"
# ENC_MASKS (environment, prune specs separated by commas or blanks, as enc-bench.yml input
# `masks`; empty = off): the gate mode of a pruning rule on these clips. Nothing is timed and no
# external encoder runs; each clip is coded at the default (the reference frames), then with
# each spec (`ENCQ_PRUNE`) at Default and Fast, at the qualities of ENC_GATE_QS (environment,
# separated by commas or blanks, as enc-bench.yml input `gate_qs`; empty = 84, 85 and 86; tag
# `<speed>.<quality>@<spec>`), and scored.
MASKS=$(echo "${ENC_MASKS:-}" | tr ',' ' ')
GATE_QS=$(echo "${ENC_GATE_QS:-84 85 86}" | tr ',' ' ')
if [ -n "$MASKS" ]; then
  OURS="default:default"
  for m in $MASKS; do
    for sp in default fast; do
      for q in $GATE_QS; do OURS="$OURS $sp:$q@$m"; done
    done
  done
fi
# The rate control points of the external encoders.
SVT_PRESETS="4 6 8 10" SVT_CRFS="20 30"
AOM_SPEEDS="4 6 rt8" AOM_CQS="16 24"
RAV_SPEEDS="6 10" RAV_QS="64 96"

if [ "${1:-}" = job ]; then
  shift
  case $1 in
    vclip) # <clip> <speed> <quality>[@<prune spec>] <tag> <photograph> [<motion, default the clip>]
      c=$2 sp=$3 q=${4%@*} tag=$5 vp=$6 p=$E/$2/v.$5
      pr=default; case $4 in *@*) pr=${4#*@} ;; esac
      # Only the gate mode is capped, and never the reference run (it writes the frames every
      # score reads).
      rc=${ENC_RATECAP:-}; [ -n "$MASKS" ] && [ "$tag" != default.default ] || rc=
      ENCQ_RATECAP=$rc ENCQ_COUNTS=${MASKS:+1} ENCQ_PRUNE=$pr ENCQ_SPEED=$sp av1-encq vclip "${7:-$c}" $FW $FH $N "$vp" "$vp" "$q" 60 "$p" > "$p.txt" \
        || { echo "FAIL vclip $c $tag"; exit 0; }
      [ "$tag" = default.default ] || rm -f "$p".*.ref.ppm ;;
    score) # <name> <stream> <reference frames' prefix>: prints `frame <name> <frame> <score>` per frame
      n=$2 s=$3 r=$4 o=$E/s.$2
      d=ivf; case $s in *.obu) d=section5 ;; esac
      dav1d -q --threads 1 --demuxer "$d" -i "$s" -o "$o.yuv" 2>/dev/null \
        || { echo "FAIL score $n: dav1d"; rm -f "$o".*; exit 0; }
      av1-encq torgbn "$o.yuv" $FW $FH 10 $N "$o" \
        || { echo "FAIL score $n: torgbn"; rm -f "$o".*; exit 0; }
      t=0
      while [ $t -lt $N ]; do
        v=$(ssimulacra2 "$r.$t.ref.ppm" "$o.$t.ppm" 2>/dev/null) && [ -n "$v" ] \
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
: > "$REP/failures.txt"; : > "$REP/results.txt"; : > "$REP/frames.txt"; : > "$REP/encbench.txt"; : > "$REP/counts.txt"
# The vCPU to core layout of the runner: the whole `lscpu` and its per-CPU table.
{ lscpu 2>&1; lscpu -e=CPU,CORE,SOCKET,NODE 2>&1; } > "$E/lscpu"
{
  echo "cpu $ARCH $NT $REF $T ${CPU:-unknown CPU}"
  sed 's/^/pin /' /opt/ext/pins
} >> "$REP/results.txt"
vp=/data/$(awk '$1 == "sha256" && $4 ~ /^enc\/16\// { print $4; exit }' tests/parity/enc-corpus.txt)
WANT=$(echo "${ENC_CLIPS:-}" | tr ',' ' ')
lp=; [ "$T" = 1 ] && lp="--lp 1"

# The clips: `<name> <kind> <source>` (kind noise or clean: synthetic, over the photograph;
# natural: the Y4M of ext-clips.txt, fetched into /data, converted per clip).
: > "$E/clips"
echo "pan-noise noise $vp" >> "$E/clips"
echo "pan clean $vp" >> "$E/clips"
# Natural clips. Each line of tests/parity/ext-clips.txt (the layout of enc-corpus.txt, the
# local name ending in .y4m) is a 4:2:0 Y4M of 1920x1080, 8 or 10 bit, at any frame rate; the
# first 60 frames are converted (`encq y4mclip`) to 10-bit 30 fps. They are timed, scored and
# swept like the others, and a 25 fps clip is timed and reported as 30 fps frames.
grep -v '^#' tests/parity/ext-clips.txt | while read -r k s u name l; do
  [ -n "$name" ] && echo "$(basename "$name" .y4m) natural /data/$name"
done >> "$E/clips"
# A requested name that is no clip is a failure, not a silent empty run.
for w in $WANT; do
  grep -q "^$w " "$E/clips" || echo "ENC_CLIPS: no clip named $w" >> "$REP/failures.txt"
done

# timed <encoder> <setting> <rate control> <output> <command>...: the command on the first C
# CPUs, at most 3600 s; appends `<clip> <encoder> <setting> <rc> <ms> <bytes> <output>` to the
# clip's `timed`.
timed() {
  e=$1 st=$2 rc=$3 out=$4; shift 4
  t0=$(date +%s%N)
  if timeout 3600 taskset -c "0-$((C - 1))" "$@" > "$E/log" 2>&1 && [ -s "$out" ]; then
    t1=$(date +%s%N)
    echo "$cl $e $st $rc $(((t1 - t0) / 1000000)) $(stat -c %s "$out") $out" >> "$E/$cl/timed"
  else
    echo "$cl $e $st $rc: failed or over 3600 s: $(tail -n 1 "$E/log")" >> "$REP/failures.txt"
  fi
}
# SVT-AV1 sizes its threads from the online CPUs, not the affinity, so it gets --lp 1 at one
# thread (taskset bounds it either way). svt <preset> <crf> <tag> [<extra option>...]: the tag
# marks a setting with extra options.
svt() {
  sp=$1 q=$2 tag=$3; shift 3
  o=$E/$cl/svt-$sp$tag-$q.ivf
  # $lp unquoted: empty, or the two words `--lp 1`.
  timed svt-av1 "preset$sp$tag" "crf$q" "$o" "$X/SvtAv1EncApp" -i "$E/$cl/clip.y4m" -b "$o" --preset "$sp" \
    --crf "$q" --keyint 60 --input-depth 10 -n $N --progress 0 $lp "$@"
}
# aom <speed|rt speed> <cq> <tag> [<extra option>...]
aom() {
  sp=$1 q=$2 tag=$3; shift 3
  # cpu-used 8 exists in realtime mode only (good mode: 0..6).
  case $sp in rt*) u=--rt s=${sp#rt} ;; *) u=--good s=$sp ;; esac
  o=$E/$cl/aom-$sp$tag-$q.ivf
  timed aomenc "cpu$sp$tag" "cq$q" "$o" "$X/aomenc" "$u" --cpu-used="$s" --passes=1 --end-usage=q --cq-level="$q" \
    --profile=0 --bit-depth=10 --input-bit-depth=10 --threads="$T" --kf-min-dist=60 --kf-max-dist=60 \
    --limit=$N --ivf -q "$@" -o "$o" "$E/$cl/clip.y4m"
}

while read -r cl kind src <&3; do
  [ -z "$WANT" ] || case " $WANT " in *" $cl "*) ;; *) continue ;; esac
  mkdir -p "$E/$cl"; : > "$E/$cl/timed"; : > "$E/$cl/atime"
  y=$E/$cl/clip.y4m
  if [ "$kind" = natural ]; then
    # The first $N frames of the source, converted by `encq y4mclip` to 10-bit 30 fps (a 25 fps
    # source is timed and reported as 30 fps frames); they are the input of every encoder, and
    # the references come from the sweep (`encq vclip y4m:`), as for the synthetic clips.
    av1-encq y4mclip "$src" "$y" $N > "$E/$cl/y4mclip" \
      || { echo "encq y4mclip $cl failed on $src" >> "$REP/failures.txt"; rm -rf "$E/$cl"; continue; }
    echo "source $cl $(sha256sum "$src" | cut -d' ' -f1) $(cat "$E/$cl/y4mclip")" > "$E/$cl/source"
    ref=$E/$cl/v.default.default h0=-
  else
    av1-encq vy4m "$cl" $FW $FH $N "$src" "$src" "$y" > "$E/$cl/hash" \
      || { echo "encq vy4m $cl failed on $src" >> "$REP/failures.txt"; rm -rf "$E/$cl"; continue; }
    ref=$E/$cl/v.default.default h0=$(sed -n 's/^hash //p' "$E/$cl/hash")
  fi

  # 1. Timed, one at a time, nothing else running: ours first (the video bench binary, each
  # speed), then each external encoder. Not in the gate mode (ENC_MASKS).
  if [ -z "$MASKS" ]; then
  for sp in default fast quick; do
    a=; [ $sp = default ] || a=$sp
    a0=$(date +%s%N)
    # $a unquoted: empty, or the speed.
    timeout 3600 taskset -c "0-$((C - 1))" av1-encbench-video video "$y" "$T" $a > "$E/$cl/eb.$sp" \
      || echo "encbench video $cl $sp failed or over 3600 s" >> "$REP/failures.txt"
    a1=$(date +%s%N)
    # av1-rs time: the wall time of the process, as `timed` measures the external encoders.
    ds=$(awk -v ms=$(((a1 - a0) / 1000000)) 'BEGIN { printf "%.3f", ms / 1000 }')
    echo "$sp $ds $(awk -v s="$ds" -v n=$N 'BEGIN { printf "%.2f", s / (n / 30) }')" >> "$E/$cl/atime"
    { echo "run $cl $sp"; cat "$E/$cl/eb.$sp"; } >> "$REP/encbench.txt"
  done
  for p in $SVT_PRESETS; do
    for q in $SVT_CRFS; do svt "$p" "$q" ""; done
  done
  for p in $AOM_SPEEDS; do
    for q in $AOM_CQS; do aom "$p" "$q" ""; done
  done
  for p in $RAV_SPEEDS; do for q in $RAV_QS; do
    o=$E/$cl/rav1e-$p-$q.ivf
    timed rav1e "speed$p" "q$q" "$o" "$X/rav1e" "$y" -o "$o" -y -q --speed "$p" --quantizer "$q" \
      --threads "$T" --tile-cols 2 --tile-rows 2 --keyint 60 --min-keyint 60 --limit $N
  done; done
  # On every clip: what the temporal filter and the lookahead do to the score.
  aom 6 24 "+tf=0" --enable-keyframe-filtering=0 --arnr-strength=0
  aom 6 24 "+lag-in-frames=0" --lag-in-frames=0
  svt 8 30 "+enable-tf=0" --enable-tf 0
  fi

  # 2. Untimed: our quality sweep, one clip per CPU,
  # then every stream decoded and scored, one per CPU. A natural clip is swept on its converted
  # Y4M (`vclip y4m:<path>`).
  sw=$src mo=; [ "$kind" = natural ] && sw=$y mo=y4m:$y
  for s in $OURS; do echo "vclip $cl ${s%%:*} ${s#*:} ${s%%:*}.${s#*:} $sw${mo:+ $mo}"; done \
    | xargs -r -P "$NT" -L 1 sh "$0" job >> "$REP/failures.txt"
  { for f in "$E/$cl"/v.*.obu; do
      [ -s "$f" ] || continue
      t=${f%.obu}; t=${t##*/v.}
      echo "score $cl.$t $f $ref"
    done
    awk -v r="$ref" '{ print "score", $1 "." $2 "-" $3 "-" $4, $7, r }' "$E/$cl/timed"; } \
    | xargs -r -P "$NT" -L 1 sh "$0" job > "$E/scores"
  grep '^FAIL' "$E/scores" >> "$REP/failures.txt"
  grep '^frame ' "$E/scores" > "$E/$cl/frames"; cat "$E/$cl/frames" >> "$REP/frames.txt"
  # Our sweep always holds default.default (the reference of the others), so no row for it is a
  # failure, not an empty table, in both modes.
  grep -q "^frame $cl\.default\.default " "$E/$cl/frames" \
    || echo "FAIL $cl: our sweep not scored" >> "$REP/failures.txt"
  # Gate mode: the `iparent` and `itime` lines of each sweep (`ENCQ_COUNTS`), one per clip and tag.
  [ -z "$MASKS" ] || for f in "$E/$cl"/v.*.txt; do
    # A stream refused at its first frame has no bytes but keeps its `ratecap` line.
    [ -s "${f%.txt}.obu" ] || grep -q '^ratecap ' "$f" || continue
    t=${f%.txt}; t=${t##*/v.}
    echo "$cl $t $(grep '^iparent ' "$f") $(grep '^itime ' "$f")" >> "$REP/counts.txt"
    # With ENC_RATECAP: `bytes <clip> <tag> <t> <key> <bytes> <base_q_idx>` per frame, and
    # `ratecap <clip> <tag> <t>` for a frame over the cap at every quality tried.
    [ -z "${ENC_RATECAP:-}" ] || awk -v c="$cl" -v t="$t" '$1 == "frame" { print "bytes", c, t, $2, $3, $4, $5 }
      $1 == "ratecap" { print "ratecap", c, t, $2 }' "$f" >> "$REP/counts.txt"
  done

  # 3. Checks. The clip of the sweep is the clip of the Y4M (the same hash), the sweep codes
  # the bytes of the timed encode of its speed, and every scored stream has $N scores.
  if [ "$kind" != natural ]; then
    h1=$(sed -n 's/^hash //p' "$E/$cl/v.default.default.txt" 2>/dev/null)
    [ "$h0" = "$h1" ] || echo "$cl: clip hash differs: y4m '$h0', vclip '$h1'" >> "$REP/failures.txt"
    # Nothing is timed in the gate mode (ENC_MASKS), so there is no encbench output to match.
    [ -n "$MASKS" ] || for sp in default fast quick; do
      db=$(awk '$1 == "frame" { s += $4 } END { print s + 0 }' "$E/$cl/v.$sp.default.txt" 2>/dev/null)
      eb=$(awk '$1 == "video" { print $10 }' "$E/$cl/eb.$sp")
      [ "$db" = "$eb" ] || echo "$cl: av1-rs $sp bytes differ: vclip '$db', encbench '$eb'" >> "$REP/failures.txt"
    done
  fi
  # name, frames, mean, min per stream
  awk '$1 == "frame" { n[$2]++; s[$2] += $4; if (!($2 in m) || $4 < m[$2]) m[$2] = $4 }
    END { for (k in n) printf "%s %d %.4f %.4f\n", k, n[k], s[k] / n[k], m[k] }' "$E/$cl/frames" > "$E/$cl/stats"
  awk -v n=$N '$2 != n { print "FAIL " $1 ": " $2 " scores, not " n }' "$E/$cl/stats" >> "$REP/failures.txt"

  # 4. results.txt. Ours: `<speed> <rc> <tag> <quality> <bytes> <key qidx> <inter qidx>`,
  # sorted by speed and quality (the base_q_idx of the first key frame and of the first inter
  # frame, from the `frame` lines of `encq vclip`).
  : > "$E/$cl/ours"
  for f in "$E/$cl"/v.*.txt; do
    [ -s "${f%.txt}.obu" ] || continue
    tag=${f%.txt}; tag=${tag##*/v.}
    sp=${tag%%.*} rest=${tag#*.}
    q=$(sed -n 's/^quality //p' "$f")
    rc=q$q
    # The gate mode's rows carry their prune spec: `q85@<spec>`.
    case $rest in *@*) rc=$rc@${rest#*@} ;; esac
    echo "$sp $rc $tag $q $(awk '$1 == "frame" { s += $4; if ($3 == 1 && !a) { kq = $5; a = 1 }
      if ($3 == 0 && !b) { iq = $5; b = 1 } } END { print s + 0, kq + 0, iq + 0 }' "$f")" >> "$E/$cl/ours"
  done
  sort -k1,1 -k4,4n "$E/$cl/ours" > "$E/$cl/ours.sorted"
  echo "clip $cl $kind $h0 $N 30 $(basename "$src")" >> "$REP/results.txt"
  [ -s "$E/$cl/source" ] && cat "$E/$cl/source" >> "$REP/results.txt"
  # enc <clip> <encoder> <setting> <rc> <threads> <seconds|-> <min per min|-> <bytes> <mean>
  # <min> <av1-rs Default bytes at the mean|out|-> <key qidx|-> <inter qidx|->
  awk -v C="$cl" -v T="$T" -v N=$N '
    # Our Default bytes at the score S, linear in log bytes between consecutive points of the
    # curve; -1 outside.
    function at(S,   i, f) {
      for (i = 1; i < k; i++)
        if ((s[i] - S) * (s[i + 1] - S) <= 0 && s[i] != s[i + 1]) {
          f = (S - s[i]) / (s[i + 1] - s[i])
          return exp(log(b[i]) + f * (log(b[i + 1]) - log(b[i])))
        }
      return -1
    }
    function near(S,   a) { if (k < 2) return "-"; a = at(S); return (a < 0 ? "out" : sprintf("%d", a + 0.5)) }
    FILENAME == ARGV[1] { mean[$1] = $3; mn[$1] = $4; next }
    FILENAME == ARGV[2] { asec[$1] = $2; ampm[$1] = $3; next }
    FILENAME == ARGV[3] {
      m = C "." $3
      if (!(m in mean)) next
      n++; sp[n] = $1; rc[n] = $2; tg[n] = $3; by[n] = $5; kq[n] = $6; iq[n] = $7; sc[n] = mean[m]; lo[n] = mn[m]
      if ($1 == "default" && $2 !~ /@/) { k++; b[k] = $5; s[k] = mean[m] }
      next }
    { name = C "." $2 "-" $3 "-" $4
      if (!(name in mean)) next
      sec = $5 / 1000
      x++; ext[x] = sprintf("enc %s %s %s %s %d %.1f %.2f %d %s %s %s - -", C, $2, $3, $4, T, sec, sec / (N / 30), $6, mean[name], mn[name], near(mean[name])) }
    END {
      for (i = 1; i <= n; i++) {
        t = (tg[i] == sp[i] ".default" && sp[i] in asec)
        own = (sp[i] == "default")
        printf "enc %s av1-rs %s %s %d %s %s %d %s %s %s %d %d\n", C, sp[i], rc[i], (t ? T : 1), (t ? asec[sp[i]] : "-"), (t ? ampm[sp[i]] : "-"), by[i], sc[i], lo[i], (own ? "-" : near(sc[i])), kq[i], iq[i]
      }
      for (i = 1; i <= x; i++) print ext[i]
    }' "$E/$cl/stats" "$E/$cl/atime" "$E/$cl/ours.sorted" "$E/$cl/timed" >> "$REP/results.txt"
  rm -rf "$E/$cl"
done 3< "$E/clips"

# Floors of the gate mode (docs/inter-encoder.md 6.1): per stream tag, over the frames of
# every clip, the minimum SSIMULACRA2 at least 60 and the 1st percentile (the ceil(n/100)-th
# lowest) at least 70. `floor <tag> <frames> <min> <p1>` lines go to results.txt.
if [ -n "$MASKS" ]; then
  awk '$1 == "frame" { t = $2; sub(/^[^.]*\./, "", t); print t, $4 }' "$REP/frames.txt" \
    | sort -k1,1 -k2,2g \
    | awk '{ n[$1]++; v[$1, n[$1]] = $2 }
      END { for (t in n) { p = int((n[t] + 99) / 100); printf "floor %s %d %s %s\n", t, n[t], v[t, 1], v[t, p] } }' \
    | sort > "$E/floors"
  cat "$E/floors" >> "$REP/results.txt"
  awk '$4 < 60 { print "FAIL floor " $2 ": minimum SSIMULACRA2 " $4 " (floor 60)" }
    $5 < 70 { print "FAIL floor " $2 ": 1st percentile SSIMULACRA2 " $5 " (floor 70)" }' \
    "$E/floors" >> "$REP/failures.txt"
fi

# 5. summary.md, from results.txt: per clip, the table of every timed row and our
# curve.
{
  echo "## av1-rs against SVT-AV1, aomenc and rav1e on the video clips (information only)"
  echo
  echo "$ARCH, ${CPU:-unknown CPU}, $NT vCPU (nproc). Reference CPU (docs/inter-encoder.md 6.2): $REF. $T thread(s), 10-bit, one key frame per 60 frames; every encode on the first $C CPU(s) (taskset). Pins: $(awk '$1 == "pin" { printf "%s%s %s %s", (k++ ? "; " : ""), $2, $3, substr($4, 1, 12) }' "$REP/results.txt")."
  echo "Clips: 1920x1080 10-bit 4:2:0, $N frames at 30 fps (2 s): \`pan-noise\` is a pan with noise over $(basename "$vp") (\`encq vy4m pan-noise\`, the clip of the video bench), \`pan\` the same pan with no noise (\`encq vy4m pan\`), others the natural clips of tests/parity/ext-clips.txt (the first $N frames, converted to 10-bit 30 fps; a 25 fps source is timed and reported as 30 fps frames, so minutes per minute count frames)."
  echo "Time: wall time of the encoder process, Y4M read and output included (av1-rs: the whole \`av1-encbench-video\` process); minutes per minute is the time over the clip's 2 s. Bytes: the IVF file (av1-rs: the OBU units). SSIMULACRA2: dav1d, \`encq torgbn\`, ssimulacra2 (tests/parity/enc-quality.sh) against the clip's frames, mean and minimum over the $N frames. \`av1-rs Fast\` and \`Quick\` are timed at the default quality. The qindex column is that of the first key frame and the first inter frame. A setting with \`+\` is the encoder with that option (aomenc \`+tf=0\`: \`--enable-keyframe-filtering=0 --arnr-strength=0\`; \`--lag-in-frames=0\`; SVT-AV1 \`--enable-tf 0\`). The last two columns interpolate our Default sweep (the second table of the clip) in log bytes at the score of the row, and compare: negative = we need fewer bytes at that score. Differences of prediction structure, tiles and rate control: docs/benchmarks.md, External encoders."
  [ -z "$MASKS" ] || echo "Gate mode (ENC_MASKS: $MASKS; qualities $GATE_QS): nothing timed, no external encoder; a rate control \`q85@<spec>\` is our encoder at quality 85 with the pruning rules of that spec (\`ENCQ_PRUNE\`), at the speed of its row; the per-frame scores are in frames.txt and the intra-search counts and times of each sweep in counts.txt."
  if [ -n "$MASKS" ]; then
    echo
    echo "Floors (every clip's frames per stream; minimum >= 60, 1st percentile >= 70):"
    echo
    echo "| stream | frames | SSIMULACRA2 min | SSIMULACRA2 p1 | floors |"
    echo "|---|---|---|---|---|"
    awk '{ printf "| %s | %d | %.2f | %.2f | %s |\n", $2, $3, $4, $5, ($4 >= 60 && $5 >= 70 ? "PASS" : "FAIL") }' "$E/floors"
  fi
  grep '^clip ' "$REP/results.txt" | while read -r _ c kind h n fps src; do
    echo
    echo "### Clip $c ($kind, $h, $src)"
    echo
    awk -v C="$c" '$1 == "source" && $2 == C { printf "Source SHA-256 `%s`; conversion (`encq y4mclip`: frames, source bits, share of frame-1 luma samples with low 2 bits nonzero): %s %s %s.\n\n", $3, $5, $6, $7 }' "$REP/results.txt"
    lohi=$(awk -v C="$c" '$1 == "enc" && $2 == C && $3 == "av1-rs" && $4 == "default" && $10 != "-" {
      if (!k++ || $10 < lo) lo = $10; if ($10 > hi) hi = $10 } END { print lo "," hi }' "$REP/results.txt")
    echo "| encoder | setting | rate control | min per min of 1080p30 | s | bytes | SSIMULACRA2 mean | SSIMULACRA2 min | base_q_idx (key / inter) | av1-rs Default bytes at that mean | av1-rs Default vs it |"
    echo "|---|---|---|---|---|---|---|---|---|---|---|"
    awk -v C="$c" -v lohi="$lohi" '
      function f(x, fmt) { return (x == "-" ? "-" : sprintf(fmt, x)) }
      $1 == "enc" && $2 == C && ($3 != "av1-rs" || $7 != "-") {
        if ($12 == "-") { at = "-"; vs = "-" }
        else if ($12 == "out") { split(lohi, r, ","); at = "outside our curve (" r[1] ".." r[2] ")"; vs = "-" }
        else { at = $12; vs = sprintf("%+.1f%%", ($12 / $9 - 1) * 100) }
        printf "| %s | %s | %s | %s | %s | %d | %s | %s | %s | %s | %s |\n", $3, $4, $5, f($8, "%.2f"), f($7, "%.1f"), $9, f($10, "%.2f"), f($11, "%.2f"), ($13 == "-" ? "-" : $13 " / " $14), at, vs }' "$REP/results.txt"
    echo
    echo "Our curves (\`encq vclip\`, one thread, untimed; the default quality is the row of the first table):"
    echo
    echo "| speed | quality | base_q_idx (key / inter) | bytes | SSIMULACRA2 mean | SSIMULACRA2 min |"
    echo "|---|---|---|---|---|---|"
    awk -v C="$c" '$1 == "enc" && $2 == C && $3 == "av1-rs" && $10 != "-" {
      printf "| %s | %s | %s / %s | %d | %.2f | %.2f |\n", $4, substr($5, 2), $13, $14, $9, $10, $11 }' "$REP/results.txt"
  done
  echo
  echo "Topology of the runner (\`lscpu\`, then \`lscpu -e\`: CPU, CORE, SOCKET, NODE):"
  echo
  echo '```'
  cat "$E/lscpu"
  echo '```'
  [ -s "$REP/failures.txt" ] && { echo; echo "WARNING: a command failed:"; sed 's/^/    /' "$REP/failures.txt"; }
} > "$REP/summary.md"
cat "$REP/summary.md"
rm -rf "$E"
[ -s "$REP/failures.txt" ] && exit 1
exit 0
