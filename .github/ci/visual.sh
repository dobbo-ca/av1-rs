#!/bin/bash
# Visual comparison job (visual.yml; CI only, throwaway branch), run by .github/ci/Dockerfile.visual:
#   visual.sh <data-dir> <report-dir>
# Part A: six cases (corpus images by name prefix, encoded by the builds encq-main, -v3, -v4, -v5,
# -fast, decoded by dav1d, scored as tests/parity/enc-quality.sh does, images by visual.py).
# Part B: thumbnails of every corpus photograph at 3 sizes, timed on 1 thread, scored.
# Writes <report-dir>/pkg (the artifact), summary.md; exits non-zero on any failure.
set -euo pipefail
unset ENCQ_CROP
V=$(dirname "$(readlink -f "$0")")
W=/work-v
LIST=$V/enc-corpus.txt
CROP=512
fail() { echo "FAIL: $*" >&2; exit 1; }
cq() { ENCQ_CROP=$CROP "$@"; }   # the 512 central crop of the quality job (not set for part B)

# One case of part A (run by xargs): case <name> <enc/ dir: 8|16> <prefix> <444|420|mono> <mono bit depth> <label=build>...
if [ "${1:-}" = case ]; then
  shift
  name=$1 dir=$2 prefix=$3 kind=$4 mbd=$5
  shift 5
  C=$W/$name
  mkdir -p "$C"
  row=$(awk -v p="enc/$dir/$prefix" '/^#/ { next } index($4, p) == 1' "$LIST")
  [ -n "$row" ] && [ "$(printf '%s\n' "$row" | wc -l)" = 1 ] \
    || fail "case $name: prefix enc/$dir/$prefix does not match exactly one corpus line"
  read -r _ _ _ cname lic page <<< "$row"
  case $lic in CC0-1.0 | public-domain) ;; *) fail "case $name: licence $lic" ;; esac
  png=$DATA/$cname
  [ -f "$png" ] || fail "case $name: missing $png"
  read -r w h max <<< "$(cq encq-main refppm "$png" "$C/ref.ppm")"
  encq-main refppm "$png" "$C/full.ppm" > /dev/null   # the whole photograph (no crop)
  want=8; [ "$dir" = 16 ] && want=10
  if [ "$kind" = mono ]; then
    bd=$mbd; layout=400
    cq encq-main luma "$png" "$bd" "$C/src.yuv"
  else
    bd=8; [ "$max" = 255 ] || bd=10; layout=$kind
  fi
  [ "$bd" = "$want" ] || fail "case $name: bit depth $bd, enc/$dir wants $want"
  : > "$C/encodes.tsv"
  for e in "$@"; do
    label=${e%%=*} key=${e#*=}
    o=$C/$label
    if [ "$kind" = mono ]; then
      out=$(cq "encq-$key" encode-mono "$C/src.yuv" "$w" "$h" "$bd" default "$o.obu")
    else
      out=$(cq "encq-$key" encode "$png" default "$layout" "$o.obu")
    fi
    q=$(printf '%s\n' "$out" | sed -n 's/^quality //p')
    dav1d -q --threads 1 --demuxer section5 -i "$o.obu" -o "$o.yuv" 2>/dev/null || fail "case $name $label: dav1d"
    if [ "$kind" = mono ]; then
      dec=$o.yuv
      s=$(encq-main psnr "$C/src.yuv" "$o.yuv" "$w" "$h" "$bd") || fail "case $name $label: psnr"
    else
      dec=$o.ppm
      encq-main torgb "$o.yuv" "$w" "$h" "$bd" "$layout" "$dec"
      s=$(ssimulacra2 "$C/ref.ppm" "$dec" 2>/dev/null) || fail "case $name $label: ssimulacra2"
    fi
    [ -n "$s" ] || fail "case $name $label: no score"
    IFS=$'\t' read -r _ sha ref speed < <(awk -F'\t' -v k="$key" '$1 == k' "$V/refs.txt")
    [ -n "${sha:-}" ] || fail "case $name: no build $key in refs.txt"
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$label" "$sha" "$ref" "$speed" "$(stat -c %s "$o.obu")" "$s" "$dec" >> "$C/encodes.tsv"
  done
  {
    printf 'name\t%s\ncorpus\t%s\nlicence\t%s\npage\t%s\n' "$name" "$cname" "$lic" "$page"
    printf 'kind\t%s\nbd\t%s\nw\t%s\nh\t%s\nquality\t%s\n' "$layout" "$bd" "$w" "$h" "$q"
  } > "$C/case.tsv"
  python3 "$V/visual.py" case "$C" "$REP/pkg/$name"
  rm -f "$C"/*.ppm "$C"/*.yuv
  exit 0
fi

# Part B, one photograph (run by xargs): thumbnails of the full image and their reference PPMs.
if [ "${1:-}" = tprep ]; then
  n=$2 png=$3
  [ -f "$png" ] || fail "missing $png"
  encq-main refppm "$png" "$W/t/$n.full.ppm" > /dev/null
  python3 "$V/visual.py" thumbs "$W/t/$n.full.ppm" "$n" "$W/t" > "$W/t/$n.dims"
  rm -f "$W/t/$n.full.ppm"
  while read -r _ L _ _; do
    encq-main refppm "$W/t/$n.$L.png" "$W/t/$n.$L.ref.ppm" > /dev/null
  done < "$W/t/$n.dims"
  exit 0
fi

# Part B, one score (run by xargs): tscore <photo> <size> <speed> <quality> <w> <h>
if [ "${1:-}" = tscore ]; then
  n=$2 L=$3 sp=$4 q=$5 tw=$6 th=$7
  o=$W/t/$n.$L.$sp.q$q
  dav1d -q --threads 1 --demuxer section5 -i "$o.obu" -o "$o.yuv" 2>/dev/null || fail "tscore $n $L $sp $q: dav1d"
  encq-main torgb "$o.yuv" "$tw" "$th" 8 420 "$o.ppm"
  s=$(ssimulacra2 "$W/t/$n.$L.ref.ppm" "$o.ppm" 2>/dev/null) && [ -n "$s" ] || fail "tscore $n $L $sp $q: ssimulacra2"
  echo "$n $L $sp $q $s"
  rm -f "$o.yuv" "$o.ppm"
  exit 0
fi

DATA=$1 REP=$2
export DATA REP
J=$(nproc)
rm -rf "$W"
mkdir -p "$W/t" "$REP/pkg"
trap 'rc=$?; [ "$rc" = 0 ] || echo "## Visual comparison FAILED (exit $rc): see the build log" > "$REP/summary.md"' EXIT

# ---- Part A: the cases. name, enc/ dir, image prefix, layout, mono bit depth, label=build ...
cat > "$W/cases.txt" <<'EOF'
tenbit444_p5 16 backplate-pink-sunrise-img-0250-raw-expo 444 - main=main v3=v3 v5=v5
alpha_p5 8 dom-kapitell-img-5181 mono 8 main=main v4=v4
fast_worst_8bit444 8 crw-3254 444 - default=main fast=fast
fast_worst_10bit444 16 backplate-pink-sunrise-img-0250-raw-expo 444 - default=main fast=fast
fast_worst_alpha10 16 dsc0341-02052023 mono 10 default=main fast=fast
typical_8bit420 8 d-street-restoration-project-24337896810 420 - default=main fast=fast
EOF
xargs -P "$J" -L 1 bash "$0" case < "$W/cases.txt"
echo "part A done"

# ---- Part B: thumbnails, every photograph of the corpus.
awk -v d="$DATA" '!/^#/ && $4 ~ /^enc\// { n = $4; sub(/^enc\/[0-9]+\//, "", n); sub(/\.png$/, "", n); print n, d "/" $4 }' "$LIST" > "$W/images"
[ -s "$W/images" ] || fail "no photographs in the corpus list"
xargs -P "$J" -L 1 bash "$0" tprep < "$W/images"
cat "$W"/t/*.dims | sort -k1,1 -k2,2n > "$W/dims"
echo "thumbnails: $(wc -l < "$W/dims") from $(wc -l < "$W/images") photographs"

# The timed encodes run one at a time (nothing else is running): the minimum of 3 runs.
: > "$W/times"
while read -r n L tw th; do
  for q in 85 70; do
    for sp in default fast; do
      bin=encq-main; [ "$sp" = fast ] && bin=encq-fast
      o=$W/t/$n.$L.$sp.q$q
      best=
      for _ in 1 2 3; do
        ns=$("$bin" encode "$W/t/$n.$L.png" "$q" 420 "$o.obu" | sed -n 's/^ns //p')
        [ -n "$ns" ] || fail "no encode time from $bin for $n $L $q"
        if [ -z "$best" ] || [ "$ns" -lt "$best" ]; then best=$ns; fi
      done
      echo "$n $L $sp $q $tw $th $(stat -c %s "$o.obu") $(awk -v n="$best" 'BEGIN { printf "%.3f", n / 1e6 }')" >> "$W/times"
    done
  done
done < "$W/dims"
echo "timed encodes: $(wc -l < "$W/times")"

awk '{ print "tscore", $1, $2, $3, $4, $5, $6 }' "$W/times" | xargs -P "$J" -L 1 bash "$0" > "$W/scores"
{
  printf 'photo\tsize\tspeed\tquality\tw\th\tbytes\tms\tscore\n'
  awk 'NR == FNR { s[$1 SUBSEP $2 SUBSEP $3 SUBSEP $4] = $5; next }
    { k = $1 SUBSEP $2 SUBSEP $3 SUBSEP $4
      if (!(k in s)) { print "FAIL no score for " $1 " " $2 " " $3 " " $4 > "/dev/stderr"; exit 1 }
      printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n", $1, $2, $3, $4, $5, $6, $7, $8, s[k] }' "$W/scores" "$W/times"
} > "$REP/pkg/thumbs.tsv"
cpu=$(grep -m1 'model name' /proc/cpuinfo | sed 's/^[^:]*: *//' || true)
python3 "$V/visual.py" thumbstats "$REP/pkg/thumbs.tsv" "$REP/pkg/thumbs.md" "${cpu:-unknown}" "$J"

python3 "$V/visual.py" merge "$W" "$REP/pkg" "$V/refs.txt" "$REP/summary.md"
sz=$(du -sm "$REP/pkg" | cut -f1)
echo "artifact: ${sz} MB, $(find "$REP/pkg" -type f | wc -l) files"
[ "$sz" -le 30 ] || echo "WARNING: artifact is ${sz} MB, over the 30 MB target" | tee -a "$REP/summary.md"
