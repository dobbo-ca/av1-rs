#!/bin/sh
# Encoder oracle: av1-rs's encoder output (examples/encx.rs) decoded by dav1d and aomdec must equal
# the encoder's own reconstruction, byte for byte.
#   enc-oracle.sh <encx-binary> <report-dir>
# Writes <report-dir>/summary.md, <report-dir>/encx.txt (the counts encx prints) and, on a
# difference, <report-dir>/enc.diff. Exit status 1 on a difference, a failed decode, fewer than
# MIN image files or MIN_V video streams (`v-` files, every frame of the stream decoded and
# compared) compared, or encx failing (it fails when no image has a nonzero loop filter level,
# `cdef_bits` above 0 or more than one tile, when a `Slow` inter transform count is 0, or when
# the `v-` streams never code `EIGHTTAP_SMOOTH` or never code `EIGHTTAP_SHARP`, or when the
# `_mfmv` streams code no frame with `use_ref_frame_mvs` or no block the projection changed).
set -u
ENCX=$1
REP=$2
MIN=433
MIN_V=74
W=/work-enc
rm -rf "$W"; mkdir -p "$W" "$REP"
: > "$W/diff"
"$ENCX" "$W" > "$REP/encx.txt" || { echo "encx failed: $(tail -n 1 "$REP/encx.txt")" >> "$W/diff"; }
n=0
nv=0
for o in "$W"/*.obu; do
  [ -f "$o" ] || break
  s=${o##*/}; s=${s%.obu}
  case $s in v-*) nv=$((nv + 1)) ;; *) n=$((n + 1)) ;; esac
  dav1d -q --threads 1 --demuxer section5 -i "$o" -o "$W/$s.dav1d.yuv" 2>"$W/err" \
    || echo "$s: dav1d failed: $(head -c 160 "$W/err" | tr '\n' ' ')" >> "$W/diff"
  aomdec --rawvideo -o "$W/$s.aomdec.yuv" "$o" 2>"$W/err" \
    || echo "$s: aomdec failed: $(head -c 160 "$W/err" | tr '\n' ' ')" >> "$W/diff"
  for t in dav1d aomdec; do
    r=$(cmp "$W/$s.$t.yuv" "$W/$s.recon.yuv" 2>&1) || echo "$s: $t differs from the reconstruction: $r" >> "$W/diff"
  done
  rm -f "$W/$s.dav1d.yuv" "$W/$s.aomdec.yuv"
done
[ "$n" -ge "$MIN" ] || echo "only $n files compared, expected at least $MIN" >> "$W/diff"
[ "$nv" -ge "$MIN_V" ] || echo "only $nv v- streams compared, expected at least $MIN_V" >> "$W/diff"
{
  echo "enc-oracle: $n encoded files and $nv v- streams, each decoded by dav1d and by aomdec and compared with the encoder's reconstruction"
  echo
  echo "encx: $(tr '\n' ' ' < "$REP/encx.txt")"
  echo
  if [ "$(wc -l < "$W/diff")" -eq 0 ]; then echo "All $n files and $nv v- streams equal in both decoders."; else echo "FAIL, $(wc -l < "$W/diff") lines (see enc.diff)."; fi
} > "$REP/summary.md"
[ "$(wc -l < "$W/diff")" -eq 0 ] && exit 0
head -n 300 "$W/diff" > "$REP/enc.diff"
exit 1
