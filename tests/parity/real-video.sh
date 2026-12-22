#!/bin/sh
# real-video.sh <encq> <set>/<name> <source file> <report-dir>: one real phone clip
# (tests/parity/real-clips.txt) at depth 0 and depth 1. The first 60 frames are decoded to 8-bit
# 4:2:0 Y4M, coded by VideoEncoder at Speed::Default at qualities 83, 85 and 87 and at
# Speed::Fast at 85, decoded by dav1d and (Default only) scored frame by frame with ssimulacra2
# against the decoded source. results.txt: `video 8 <w>x<h> <set> <name> <depth>.<quality>
# <frame> <key 0|1> <bytes> <pixels> <score> <base_q_idx>` per frame and
# `time <name> <speed> <depth> <quality> <encode seconds> <bytes> <units that show a hidden
# frame>` per encode. The time is that of the encode calls alone (ENCQ_COUNTS).
set -eu
ENCQ=$1 CLIP=$2 SRC=$3 REP=$4
N=60
W=/work-r
rm -rf "$W"; mkdir -p "$W" "$REP"
set_=${CLIP%/*} name=${CLIP#*/}
ffmpeg -nostdin -v error -i "$SRC" -an -frames:v $N -fps_mode passthrough -pix_fmt yuv420p \
  -f yuv4mpegpipe "$W/s.y4m"
head=$(head -n 1 "$W/s.y4m")
w=$(echo "$head" | sed 's/.* W\([0-9]*\).*/\1/')
h=$(echo "$head" | sed 's/.* H\([0-9]*\).*/\1/')
echo "clip $CLIP ${w}x$h $(ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,profile,pix_fmt,color_transfer,avg_frame_rate,bit_rate -of csv=p=0 "$SRC")" > "$REP/results.txt"
for job in default.83 default.85 default.87 fast.85; do
  speed=${job%.*} q=${job#*.}
  for d in 0 1; do
    o=$W/v
    ENCQ_DEPTH=$d ENCQ_SPEED=$speed ENCQ_COUNTS=1 "$ENCQ" vclip "y4m:$W/s.y4m" "$w" "$h" $N - - "$q" 60 "$o" > "$o.txt"
    # A unit that shows a hidden frame is a delimiter and a short frame header.
    echo "time $name $speed $d $q $(awk '$1 == "itime" { print $5 }' "$o.txt") $(awk '$1 == "frame" { b += $4 } END { print b }' "$o.txt") $(awk '$1 == "frame" && $4 < 16 { n++ } END { print n + 0 }' "$o.txt")" >> "$REP/results.txt"
    if [ "$speed" = default ]; then
      dav1d -q --threads 1 --demuxer section5 -i "$o.obu" -o "$o.yuv"
      "$ENCQ" torgbn "$o.yuv" "$w" "$h" 8 $N "$o"
      while read -r tag f key bytes qi; do
        [ "$tag" = frame ] || continue
        s=$(ssimulacra2 "$o.$f.ref.ppm" "$o.$f.ppm")
        echo "video 8 ${w}x$h $set_ $name $d.$q $f $key $bytes $((w * h)) $s $qi" >> "$REP/results.txt"
      done < "$o.txt"
    fi
    rm -f "$o".*
  done
done
