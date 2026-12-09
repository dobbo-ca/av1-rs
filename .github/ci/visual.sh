#!/bin/bash
# Visual comparison job (visual.yml; CI only, throwaway branch), run by .github/ci/Dockerfile.visual:
#   visual.sh <data-dir> <report-dir>
# Two cases (corpus images by name prefix, encoded by the builds encq-main and encq-v6, decoded by
# dav1d, scored as tests/parity/enc-quality.sh does, images by visual.py).
# Writes <report-dir>/pkg (the artifact), summary.md; exits non-zero on any failure.
set -euo pipefail
unset ENCQ_CROP
V=$(dirname "$(readlink -f "$0")")
W=/work-v
LIST=$V/enc-corpus.txt
CROP=512
fail() { echo "FAIL: $*" >&2; exit 1; }
cq() { ENCQ_CROP=$CROP "$@"; }   # the 512 central crop of the quality job

# One case (run by xargs): case <name> <enc/ dir: 8|16> <prefix> <444|420|mono> <mono bit depth> <label=build>...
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

DATA=$1 REP=$2
export DATA REP
J=$(nproc)
rm -rf "$W"
mkdir -p "$W" "$REP/pkg"
trap 'rc=$?; [ "$rc" = 0 ] || echo "## Visual comparison FAILED (exit $rc): see the build log" > "$REP/summary.md"' EXIT

# ---- The cases. name, enc/ dir, image prefix, layout, mono bit depth, label=build ...
cat > "$W/cases.txt" <<'EOF'
v6_tenbit444_p5 16 backplate-pink-sunrise-img-0250-raw-expo 444 - main=main v6=v6
v6_typical_8bit420 8 d-street-restoration-project-24337896810 420 - main=main v6=v6
EOF
xargs -P "$J" -L 1 bash "$0" case < "$W/cases.txt"
echo "cases done"

python3 "$V/visual.py" merge "$W" "$REP/pkg" "$V/refs.txt" "$REP/summary.md"
sz=$(du -sm "$REP/pkg" | cut -f1)
echo "artifact: ${sz} MB, $(find "$REP/pkg" -type f | wc -l) files"
[ "$sz" -le 30 ] || echo "WARNING: artifact is ${sz} MB, over the 30 MB target" | tee -a "$REP/summary.md"
