#!/bin/sh
# Quality gate of the encoder (docs/encoder.md, "Quality gate: what is measured"):
#   enc-quality.sh <encq-binary> <enc-corpus.txt> <data-dir> <report-dir>
# Every photograph of enc-corpus.txt (enc/8: 8-bit PNG, encoded at 8 bit; enc/16: 16-bit PNG,
# encoded at 10 bit), cut to its central CROP x CROP, goes through examples/encq.rs: Y'CbCr
# BT.601 full range, encoded at each quality of SWEEP and the default quality, 4:2:0 and
# 4:4:4, decoded by dav1d, converted back to RGB and scored by ssimulacra2 against the RGB
# source. aomenc (--allintra --cpu-used=6) encodes the same Y'CbCr at each --cq-level of CQS,
# for its bytes at a matched score. Alpha: the masks of `encq mask` and the luma of every
# photograph, encoded as Mono (8 bit: the masks and the 8-bit photographs; 10 bit: the masks and
# the 16-bit photographs), PSNR of the dav1d decode against the source plane.
# Writes <report-dir>/summary.md and <report-dir>/results.txt (one line per encode: encoder,
# bit depth, layout, quality or cq, image, bytes, pixels, score). Exit status 1 when a corpus
# line is not sha256 with a CC0-1.0 or public-domain licence and its page, a file's bit depth
# does not match its set, any conversion, encode, decode or score fails, fewer than MIN8 8-bit
# or MIN16 16-bit photographs (plus the 3 masks for alpha) are scored at the default quality,
# or at the default quality the 5th percentile SSIMULACRA2 is below 80 for a bit depth and
# layout or the 5th percentile alpha PSNR is below 45 dB for a bit depth.
# ENCQ_SPEED (slow, default, quick or fast; encq reads it, default `default`) sets the speed of
# every encode of ours. At any speed but `default` the aomenc sweep and the comparison of bytes
# against aomenc are skipped; the gates are the same.
# Percentiles are nearest-rank: p5 is the ceil(n / 20)-th lowest, the median the
# ceil(n / 2)-th. Jobs run on every CPU (xargs -P).
set -u
CROP=512
SWEEP="60 65 70 75 80 85 90"
CQS="4 8 12 16 20 24 28 32 36 40"
MIN8=30
MIN16=10
W=/work-q
export ENCQ_CROP=$CROP
SPEED=${ENCQ_SPEED:-default}

# One job (run by xargs): prints one result line, or a line starting with FAIL.
if [ "${1:-}" = job ]; then
  ENCQ=$2 t=$3
  shift 3
  # score <prefix> <encoder> <setting>: decode <prefix>.obu, convert, score, print the line.
  score() {
    read -r w h _ < "$W/$n.dim"
    dav1d -q --threads 1 --demuxer section5 -i "$1.obu" -o "$1.yuv" 2>/dev/null \
      || { echo "FAIL $2 $n $l $3: dav1d"; return; }
    "$ENCQ" torgb "$1.yuv" "$w" "$h" "$bd" "$l" "$1.ppm" || { echo "FAIL $2 $n $l $3: torgb"; return; }
    s=$(ssimulacra2 "$W/$n.ref.ppm" "$1.ppm" 2>/dev/null) && [ -n "$s" ] \
      || { echo "FAIL $2 $n $l $3: ssimulacra2"; return; }
    echo "$2 $bd $l $3 $n $(stat -c %s "$1.obu") $((w * h)) $s"
    rm -f "$1.obu" "$1.yuv" "$1.ppm"
  }
  case $t in
    prep) # <png> <name> <bit depth>
      png=$1 n=$2 bd=$3
      d=$("$ENCQ" refppm "$png" "$W/$n.ref.ppm") || { echo "FAIL prep $n: refppm"; exit 0; }
      echo "$d" > "$W/$n.dim"
      want=255; [ "$bd" = 10 ] && want=65535
      [ "${d##* }" = "$want" ] || echo "FAIL prep $n: maximum sample ${d##* }, want $want for its set"
      for l in 420 444; do
        "$ENCQ" toyuv "$png" $l "$W/$n.$l.y4m" || echo "FAIL prep $n: toyuv $l"
      done
      "$ENCQ" luma "$png" "$bd" "$W/$n.luma.yuv" || echo "FAIL prep $n: luma" ;;
    ours) # <png> <name> <bit depth> <layout> <quality>
      png=$1 n=$2 bd=$3 l=$4 q=$5
      o=$W/$n.$l.q$q
      "$ENCQ" encode "$png" "$q" "$l" "$o.obu" > /dev/null || { echo "FAIL ours $n $l $q: encode"; exit 0; }
      score "$o" ours "$q" ;;
    aom) # <name> <bit depth> <layout> <cq>
      n=$1 bd=$2 l=$3 cq=$4
      o=$W/$n.$l.cq$cq
      p=0; [ "$l" = 444 ] && p=1
      aomenc --allintra --cpu-used=6 --passes=1 --end-usage=q --cq-level="$cq" --profile=$p \
        --bit-depth="$bd" --obu -q -o "$o.obu" "$W/$n.$l.y4m" 2>/dev/null \
        || { echo "FAIL aom $n $l $cq: aomenc"; exit 0; }
      score "$o" aom "$cq" ;;
    mono) # <source plane> <name> <bit depth> <quality>
      src=$1 n=$2 bd=$3 q=$4
      read -r w h _ < "$W/$n.dim"
      o=$W/$n.m$bd.q$q
      "$ENCQ" encode-mono "$src" "$w" "$h" "$bd" "$q" "$o.obu" > /dev/null \
        || { echo "FAIL mono $n $bd $q: encode"; exit 0; }
      dav1d -q --threads 1 --demuxer section5 -i "$o.obu" -o "$o.yuv" 2>/dev/null \
        || { echo "FAIL mono $n $bd $q: dav1d"; exit 0; }
      p=$("$ENCQ" psnr "$src" "$o.yuv" "$w" "$h" "$bd") || { echo "FAIL mono $n $bd $q: psnr"; exit 0; }
      echo "mono $bd 400 $q $n $(stat -c %s "$o.obu") $((w * h)) $p"
      rm -f "$o.obu" "$o.yuv" ;;
  esac
  exit 0
fi

ENCQ=$1 LIST=$2 DATA=$3 REP=$4
rm -rf "$W"; mkdir -p "$W" "$REP"
J=$(nproc)
run() { xargs -P "$J" -L 1 sh "$0" job "$ENCQ" < "$1" >> "$W/results"; }
: > "$W/results"
t0=$(date +%s)

# The corpus list: hash kind, licence and source page of every line, and the sets.
grep -v '^#' "$LIST" | while read -r kind sum url name lic page; do
  [ -n "$name" ] || continue
  [ "$kind" = sha256 ] || echo "FAIL corpus $name: hash kind $kind, want sha256"
  case $lic in CC0-1.0 | public-domain) ;; *) echo "FAIL corpus $name: licence '$lic'" ;; esac
  case $page in https://*) ;; *) echo "FAIL corpus $name: no source page" ;; esac
  case $name in
    enc/8/*.png) n=${name#enc/8/}; echo "${n%.png} 8 $DATA/$name" >> "$W/images" ;;
    enc/16/*.png) n=${name#enc/16/}; echo "${n%.png} 10 $DATA/$name" >> "$W/images" ;;
    *) echo "FAIL corpus $name: not under enc/8/ or enc/16/" ;;
  esac
done >> "$W/results"
n8=$(awk '$2 == 8' "$W/images" | wc -l)
n16=$(awk '$2 == 10' "$W/images" | wc -l)

# Masks (alpha sources besides the photographs' luma), at both bit depths.
for k in edges gradient text; do
  for bd in 8 10; do
    "$ENCQ" mask $k $CROP $CROP $bd "$W/mask-$k-$bd.luma.yuv" || echo "FAIL mask $k $bd" >> "$W/results"
    echo "$CROP $CROP" > "$W/mask-$k-$bd.dim"
  done
done

# The default quality (`encq` prints the quality of each encode): added to the sweep, and its
# results are also the rows of setting `default`.
DQ=$("$ENCQ" encode-mono "$W/mask-edges-8.luma.yuv" $CROP $CROP 8 default "$W/dq.obu") || DQ=
DQ=${DQ#quality }
[ -n "$DQ" ] || { echo "FAIL default quality" >> "$W/results"; DQ=none; }
QS=$(printf '%s\n' $SWEEP $DQ | grep -x '[0-9]*' | sort -nu)

awk '{ print "prep", $3, $1, $2 }' "$W/images" > "$W/jobs.prep"
run "$W/jobs.prep"
t1=$(date +%s)
for q in $QS; do
  for l in 420 444; do awk -v l=$l -v q="$q" '{ print "ours", $3, $1, $2, l, q }' "$W/images" >> "$W/jobs.ours"; done
  awk -v q="$q" '{ print "mono", "'"$W"'/" $1 ".luma.yuv", $1, $2, q }' "$W/images" >> "$W/jobs.mono"
  for k in edges gradient text; do
    for bd in 8 10; do echo "mono $W/mask-$k-$bd.luma.yuv mask-$k-$bd $bd $q" >> "$W/jobs.mono"; done
  done
done
: > "$W/jobs.aom"
if [ "$SPEED" = default ]; then
  for cq in $CQS; do
    for l in 420 444; do awk -v l=$l -v cq="$cq" '{ print "aom", $1, $2, l, cq }' "$W/images" >> "$W/jobs.aom"; done
  done
fi
run "$W/jobs.ours"
t2=$(date +%s)
run "$W/jobs.mono"
t3=$(date +%s)
[ -s "$W/jobs.aom" ] && run "$W/jobs.aom"
t4=$(date +%s)
cp "$W/results" "$REP/results.txt"
awk -v d="$DQ" '($1 == "ours" || $1 == "mono") && $4 == d { $4 = "default"; print }' "$W/results" > "$W/default"
cat "$W/default" >> "$W/results"

# Per encoder, bit depth, layout and setting: n, min, p5, median score, bits per pixel (all
# bytes over all pixels), then p5 unrounded, which the bars compare.
grep -v '^FAIL' "$W/results" | sort -k1,1 -k2,2n -k3,3 -k4,4 -k8,8g | awk '
function flush() {
  if (n) printf "%s %d %.2f %.2f %.2f %.3f %.17g\n", key, n, v[1], v[int((n * 5 + 99) / 100)], v[int((n + 1) / 2)], bits / px, v[int((n * 5 + 99) / 100)]
  n = 0; bits = 0; px = 0
}
{ k = $1 " " $2 " " $3 " " $4; if (k != key) { flush(); key = k } v[++n] = $8; bits += $6 * 8; px += $7 }
END { flush() }' > "$W/stats"

# The gates, at the default quality.
awk -v min8=$MIN8 -v min16=$MIN16 '
$4 == "default" && ($1 == "ours" || $1 == "mono") {
  mono = $1 == "mono"; need = ($2 == 8 ? min8 : min16) + (mono ? 3 : 0); bar = mono ? 45 : 80
  verdict = ($5 >= need && $10 + 0 >= bar) ? "PASS" : "FAIL"; what = mono ? "alpha PSNR" : "SSIMULACRA2"; lay = mono ? "Mono" : $3
  printf "%s %s %d-bit %s: p5 %.2f (bar %d), %d scored (at least %d)\n", verdict, what, $2, lay, $7, bar, $5, need
  seen[$1 " " $2 " " $3] = 1
}
END {
  split("ours 8 420,ours 8 444,ours 10 420,ours 10 444,mono 8 400,mono 10 400", want, ",")
  for (i = 1; i <= 6; i++) if (!(want[i] in seen)) printf "FAIL no result at the default quality for %s\n", want[i]
}' "$W/stats" > "$W/gates"

# Our bytes over aomenc bytes at the same score, per photograph at the default quality: aomenc's
# bytes interpolated between its two cq-levels whose scores are nearest below and above ours.
awk '
$1 == "ours" && $4 == "default" { k = $2 " " $3 " " $5; S[k] = $8; B[k] = $6 }
$1 == "aom" { k = $2 " " $3 " " $5; m = ++na[k]; as[k, m] = $8; ab[k, m] = $6 }
END {
  for (k in S) {
    lo = 0; hi = 0
    for (i = 1; i <= na[k]; i++) {
      if (as[k, i] <= S[k] && (!lo || as[k, i] > as[k, lo])) lo = i
      if (as[k, i] >= S[k] && (!hi || as[k, i] < as[k, hi])) hi = i
    }
    if (!lo || !hi) continue
    a = ab[k, lo]
    if (as[k, hi] > as[k, lo]) a += (ab[k, hi] - ab[k, lo]) * (S[k] - as[k, lo]) / (as[k, hi] - as[k, lo])
    split(k, p, " "); print p[1], p[2], B[k] / a
  }
}' "$W/results" | sort -k1,1n -k2,2 -k3,3g | awk '
function flush() { if (n) printf "%s %.3f %d\n", key, v[int((n + 1) / 2)], n; n = 0 }
{ k = $1 " " $2; if (k != key) { flush(); key = k } v[++n] = $3 }
END { flush() }' > "$W/ratio"

grep '^FAIL' "$W/results" > "$W/failed"
{
  echo "## Encoder quality (tests/parity/enc-quality.sh)"
  echo
  echo "$n8 8-bit and $n16 16-bit photographs (the 16-bit ones encoded at 10 bit), each cut to its central ${CROP}x${CROP};"
  echo "speed \`$SPEED\`, default quality $DQ. SSIMULACRA2 after dav1d and the inverse BT.601 matrix;"
  echo "alpha: PSNR of the Mono decode (3 masks plus the luma of each photograph). Bits per pixel: all bytes over all pixels."
  echo "Time on $J CPUs: preparation $((t1 - t0)) s, our colour encodes $((t2 - t1)) s ($(wc -l < "$W/jobs.ours") jobs), alpha $((t3 - t2)) s ($(wc -l < "$W/jobs.mono")), aomenc $((t4 - t3)) s ($(wc -l < "$W/jobs.aom"))."
  echo
  echo "### Gates (default quality)"
  echo
  sed 's/^/- /' "$W/gates"
  [ -s "$W/failed" ] && echo "- FAIL $(wc -l < "$W/failed") failed jobs or corpus lines (see results.txt): $(head -n 3 "$W/failed" | tr '\n' ';')"
  echo
  echo "### Default quality"
  echo
  echo "| bit depth | layout | n | min | p5 | median | bits/px | ours / aomenc bytes at the same score (median, images matched) |"
  echo "|---|---|---|---|---|---|---|---|"
  awk 'FILENAME == ARGV[1] { r[$1 " " $2] = $3 " (" $4 ")"; next }
    $4 == "default" { k = $2 " " $3; printf "| %s | %s | %d | %s | %s | %s | %s | %s |\n", $2, ($1 == "mono" ? "Mono (PSNR dB)" : $3), $5, $6, $7, $8, $9, (k in r) ? r[k] : "-" }' "$W/ratio" "$W/stats"
  echo
  echo "### Lowest swept quality at the bar (p5 >= 80, alpha p5 >= 45 dB)"
  echo
  awk '$4 != "default" && ($1 == "ours" || $1 == "mono") { bar = $1 == "mono" ? 45 : 80; k = $2 "-bit " ($1 == "mono" ? "Mono" : $3); if (!(k in low)) low[k] = "none"; if ($10 + 0 >= bar && (low[k] == "none" || $4 + 0 < low[k])) low[k] = $4 + 0 }
    END { for (k in low) print "- " k ": " low[k] }' "$W/stats" | sort
  echo
  echo "### Sweep (ours: quality; aomenc: cq-level)"
  echo
  echo "| encoder | bit depth | layout | setting | n | min | p5 | median | bits/px |"
  echo "|---|---|---|---|---|---|---|---|---|"
  sort -k1,1 -k2,2n -k3,3 -k4,4n "$W/stats" | awk '{ printf "| %s | %s | %s | %s | %s | %s | %s | %s | %s |\n", $1, $2, $3, $4, $5, $6, $7, $8, $9 }'
} > "$REP/summary.md"
cat "$REP/summary.md"
! grep -q '^FAIL' "$W/gates" && [ ! -s "$W/failed" ] && exit 0
exit 1
