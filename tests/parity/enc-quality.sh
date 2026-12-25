#!/bin/sh
# Quality gate of the encoder (docs/encoder.md, "Quality gate: what is measured"):
#   enc-quality.sh <encq-binary> <enc-corpus.txt> <data-dir> <report-dir> [<shard-dir>]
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
# Video mode, ENCQ_VIDEO=8 or 10 (the same arguments; docs/inter-encoder.md 6.1), instead of the
# above: the photographs of that bit depth only, as VFRAMES-frame clips at 30 fps of each motion
# of `encq vclip` (pan, zoom, noise, cut, slide), VN360 photographs at 640x360 and VN720 at
# 1280x720 (the first in list order of at least 5/4 of the clip's width and height; photograph
# B of the cut and the slide is the next of the same set), coded by VideoEncoder at the default
# quality with key_interval 60 (one key frame per clip), one thread per clip, decoded by dav1d,
# every frame converted back to RGB and scored by ssimulacra2 against its source frame. Exit
# status 1 when a corpus line or any job fails, fewer than (VN360 + VN720) * 5 * VFRAMES frames
# are scored, the hash of the first 640x360 clip's frames differs from its pin (VHASH8 or
# VHASH10; not checked while empty) or from the hash of the same clip built again in another
# process (`encq vy4m`), or over all frames the minimum SSIMULACRA2 is below 60 or
# the 1st percentile (the ceil(n / 100)-th lowest) below 70. When a floor fails, the clips with
# a frame below it are coded again at key_interval 1 (all intra) and scored: a clip whose
# all-intra coding also fails is a content error of the clip, else an encoder failure.
# The clip index is the 0-based position in that job order (the 1280x720 clips first, then the
# 640x360 ones; photographs in list order, motions in the order above). ENCQ_HALF=even or odd
# (default all) runs only the clips of even or odd index: the frame count wanted is that half's
# (25 clips each), and the pin is checked only when its clip is in the run. The summary gives
# the sets `even` and `odd` beside `all` (a half run: only its half). ENCQ_PRUNE (encq reads
# it; default `default`) sets the pruning rules of the inter mode decision
# (docs/inter-encoder.md step 5b); `<spec>@<quality>` also sets the quality of the clips
# (0 to 100; default the default quality), for a comparison at matched bytes.
# ENCQ_SHARD=<i>/<n> without ENCQ_VIDEO splits the colour, alpha and aomenc encodes the same way:
# the job prepares every photograph, runs the encodes on the 0-based lines r of each job list with
# (r + floor(r / n)) mod n = i (the lists repeat the photographs in blocks of 42 or 48 lines, so
# r mod 6 would give each photograph to one shard), writes shard.txt and applies no gate; ENCQ_SHARD=merge/<n> encodes no photograph,
# reads the shard files and applies the whole gate. Every encode of the lists must have exactly
# one result line.
# ENCQ_SHARD (default empty: everything here) splits the clip run of the video mode over jobs.
# ENCQ_SHARD=<i>/<n> runs only the clips on the 0-based lines r of the run list (the clips
# after ENCQ_HALF) with r mod n = i, writes <report-dir>/shard.txt (`shard <i> <n> <clip
# seconds>`, then the result lines of those clips) and a one-line summary.md, applies no gate
# and exits 0. ENCQ_SHARD=merge/<n> runs no clip of the run list: it reads
# <shard-dir>/shard.txt and <shard-dir>/*/shard.txt instead (a shard of 0 to n-1 missing or
# twice is a FAIL line), then the key_interval 1 rerun, the hash checks, the gates and the
# summary run as above.
set -u
CROP=512
SWEEP="60 65 70 75 80 85 90"
CQS="4 8 12 16 20 24 28 32 36 40"
MIN8=30
MIN16=10
VFRAMES=30
VN360=8
VN720=2
VHASH8=f15156b598a4f1e7
VHASH10=4fcf84faec5203fe
W=/work-q
export ENCQ_CROP=$CROP
SPEED=${ENCQ_SPEED:-default}
HALF=${ENCQ_HALF:-all}
VQUAL=${VQUAL:-default}
case ${ENCQ_PRUNE:-} in
  *@*) VQUAL=${ENCQ_PRUNE#*@} ENCQ_PRUNE=${ENCQ_PRUNE%@*}; export VQUAL ENCQ_PRUNE ;;
esac
SHARD=${ENCQ_SHARD:-}
SI=${SHARD%/*} SN=${SHARD#*/}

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
    vclip) # <bit depth> <w> <h> <motion> <png a> <png b> <photo name> <key interval>
      # Prints `vclip <bit depth> <clip> <key interval> <quality> <hash>`, then per frame
      # `video <bit depth> <w>x<h> <motion> <photo> <key interval> <frame> <key 0|1> <bytes>
      # <pixels> <score> <base_q_idx>`, then `counts <bit depth> <clip> <key interval> <eligible>
      # <intra won> <searched> <s intra> <s intra eligible> <s sub-pixel> <s encode>` (the
      # `iparent` and `itime` lines of `encq vclip` with ENCQ_COUNTS).
      bd=$1 w=$2 h=$3 m=$4 a=$5 b=$6 n=$7 ki=$8
      c=${w}x$h-$m-$n
      o=$W/v.$c.k$ki
      # The clips read whole photographs.
      unset ENCQ_CROP
      ENCQ_COUNTS=1 "$ENCQ" vclip "$m" "$w" "$h" $VFRAMES "$a" "$b" "$VQUAL" "$ki" "$o" > "$o.txt" \
        || { echo "FAIL video $c $ki: vclip"; rm -f "$o".*; exit 0; }
      dav1d -q --threads 1 --demuxer section5 -i "$o.obu" -o "$o.yuv" 2>/dev/null \
        || { echo "FAIL video $c $ki: dav1d"; rm -f "$o".*; exit 0; }
      "$ENCQ" torgbn "$o.yuv" "$w" "$h" "$bd" $VFRAMES "$o" \
        || { echo "FAIL video $c $ki: torgbn"; rm -f "$o".*; exit 0; }
      echo "vclip $bd $c $ki $(sed -n 's/^quality //p' "$o.txt") $(sed -n 's/^hash //p' "$o.txt")"
      echo "counts $bd $c $ki $(sed -n 's/^iparent //p' "$o.txt") $(sed -n 's/^itime //p' "$o.txt")"
      while read -r tag f key bytes qi; do
        [ "$tag" = frame ] || continue
        s=$(ssimulacra2 "$o.$f.ref.ppm" "$o.$f.ppm" 2>/dev/null) && [ -n "$s" ] \
          || { echo "FAIL video $c $ki $f: ssimulacra2"; continue; }
        echo "video $bd ${w}x$h $m $n $ki $f $key $bytes $((w * h)) $s $qi"
      done < "$o.txt"
      rm -f "$o".* ;;
  esac
  exit 0
fi

ENCQ=$1 LIST=$2 DATA=$3 REP=$4 SHARDS=${5:-}
rm -rf "$W"; mkdir -p "$W" "$REP"
J=$(nproc)
run() { xargs -P "$J" -L 1 sh "$0" job "$ENCQ" < "$1" >> "$W/results"; }
# The result lines of the shards into the results; a shard of 0 to n-1 missing or twice is a FAIL.
merge() {
  cat "$SHARDS"/shard.txt "$SHARDS"/*/shard.txt > "$W/shards.in" 2>/dev/null
  grep '^shard ' "$W/shards.in" > "$W/shards"
  grep -v '^shard ' "$W/shards.in" >> "$W/results"
  awk -v n="$SN" '$3 == n { c[$2]++ } END { for (i = 0; i < n; i++) if (c[i] != 1) printf "FAIL shard %d of %d: %d results files\n", i, n, c[i] }' "$W/shards" >> "$W/results"
}
slowest() { awk '{ s += $4; if ($4 + 0 > m) m = $4 + 0 } END { printf "%d s on the slowest of %d shards (%d s in all)", m, NR, s }' "$W/shards"; }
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

if [ -n "${ENCQ_VIDEO:-}" ]; then
  bd=$ENCQ_VIDEO
  # Name, path, width and height (the PNG header, big-endian, bytes 16 to 23) of each photograph
  # of this bit depth.
  awk -v bd="$bd" '$2 == bd { print $1, $3 }' "$W/images" | while read -r n png; do
    set -- $(od -An -tu1 -j16 -N8 "$png") 0 0 0 0 0 0 0 0
    echo "$n $png $((($1 << 24) + ($2 << 16) + ($3 << 8) + $4)) $((($5 << 24) + ($6 << 16) + ($7 << 8) + $8))"
  done > "$W/vphotos"
  # vsel <w> <h> <count>: the jobs of the clips of the first <count> photographs of at least 5/4
  # of <w> x <h>, each with the next of them as photograph B, into jobs.video; prints a FAIL line
  # when there are fewer.
  vsel() {
    awk -v w="$1" -v h="$2" -v k="$3" -v bd="$bd" -v jobs="$W/jobs.video" '
      $3 * 4 >= w * 5 && $4 * 4 >= h * 5 && c < k + 0 { c++; n[c] = $1; p[c] = $2 }
      END {
        if (c < k + 0) printf "FAIL video: %d photographs of at least 5/4 of %dx%d, need %d\n", c, w, h, k
        split("pan zoom noise cut slide", m, " ")
        for (i = 1; i <= c; i++) for (j = 1; j <= 5; j++) print "vclip", bd, w, h, m[j], p[i], p[i % c + 1], n[i], 60 >> jobs
      }' "$W/vphotos"
  }
  # The 1280x720 clips first, so the longest jobs start first.
  : > "$W/jobs.video"
  vsel 1280 720 $VN720 >> "$W/results"
  vsel 640 360 $VN360 >> "$W/results"
  # The clip index (docs/inter-encoder.md 6.1): the 0-based line of jobs.video, so fixed by the
  # order of the corpus list. ENCQ_HALF=even or odd runs only the clips of even or odd index.
  awk '{ print $3 "x" $4 "-" $5 "-" $8, NR - 1 }' "$W/jobs.video" > "$W/vindex"
  nclips=$(( (VN360 + VN720) * 5 ))
  [ "$(wc -l < "$W/jobs.video")" -eq "$nclips" ] \
    || echo "FAIL video: $(wc -l < "$W/jobs.video") clips, want $nclips" >> "$W/results"
  case $HALF in
    all) cp "$W/jobs.video" "$W/jobs.run" ;;
    even) awk 'NR % 2 == 1' "$W/jobs.video" > "$W/jobs.run"; nclips=$(( (nclips + 1) / 2 )) ;;
    odd) awk 'NR % 2 == 0' "$W/jobs.video" > "$W/jobs.run"; nclips=$((nclips / 2)) ;;
    *) echo "FAIL ENCQ_HALF '$HALF': all, even or odd" >> "$W/results"; : > "$W/jobs.run" ;;
  esac
  # The pinned clip, and the first 640x360 clip of this run (the same one unless ENCQ_HALF=odd).
  pinned=$(awk '$3 == 640 { print $3 "x" $4 "-" $5 "-" $8; exit }' "$W/jobs.video")
  first=$(awk '$3 == 640 { print $3 "x" $4 "-" $5 "-" $8; exit }' "$W/jobs.run")
  t1=$(date +%s)
  case $SHARD in
    '') run "$W/jobs.run" ;;
    merge/*) merge ;;
    *)
      awk -v i="$SI" -v n="$SN" '(NR - 1) % n == i' "$W/jobs.run" > "$W/jobs.shard"
      n0=$(wc -l < "$W/results"); run "$W/jobs.shard"; t2=$(date +%s)
      { echo "shard $SI $SN $((t2 - t1))"; tail -n +$((n0 + 1)) "$W/results"; } > "$REP/shard.txt"
      echo "Shard $SI of $SN: $(wc -l < "$W/jobs.shard") clips in $((t2 - t1)) s." > "$REP/summary.md"
      exit 0 ;;
  esac
  t2=$(date +%s)
  # The clip time: of this job, or of the shards (merge).
  ct="$((t2 - t1)) s"
  [ -s "$W/shards" ] && ct=$(slowest)

  want=$((nclips * VFRAMES))
  # The gates over all frames at key_interval 60; `floor` gets the floor the failing clips are
  # tried against (70 when the 1st percentile fails, else 60 when the minimum fails, else 0)
  # and 1 when the minimum fails.
  awk '$1 == "video" && $6 == 60 { print $11 }' "$W/results" | sort -g | awk -v want="$want" -v ff="$W/floor" '
    { v[++n] = $1 }
    END {
      if (!n) { print "FAIL no frame scored"; print 0, 0 > ff; exit }
      r = int((n + 99) / 100); p1 = v[r]
      printf "%s minimum SSIMULACRA2 %.2f (floor 60)\n", (v[1] >= 60 ? "PASS" : "FAIL"), v[1]
      printf "%s 1st percentile SSIMULACRA2 %.2f (floor 70; the %d-th lowest of %d)\n", (p1 >= 70 ? "PASS" : "FAIL"), p1, r, n
      printf "%s %d frames scored (want %d)\n", (n >= want + 0 ? "PASS" : "FAIL"), n, want
      f = p1 < 70 ? 70 : (v[1] < 60 ? 60 : 0); mf = v[1] < 60 ? 1 : 0
      print f, mf > ff
    }' > "$W/gates"
  F=0 MF=0
  [ -s "$W/floor" ] && read -r F MF < "$W/floor"

  # Per clip (key_interval 60): clip, size, motion, min, mean, largest drop from one frame to the
  # next, the frame after it (-1: none), bytes.
  awk '$1 == "video" && $6 == 60' "$W/results" | sort -k3,3 -k4,4 -k5,5 -k7,7n | awk '
    function flush() { if (n) printf "%s %s %s %.2f %.2f %.2f %d %d\n", key, sz, mo, mn, s / n, dr, df, b }
    { k = $3 "-" $4 "-" $5
      if (k != key) { flush(); key = k; sz = $3; mo = $4; n = 0; s = 0; mn = $11 + 0; dr = 0; df = -1; b = 0 }
      else if (prev - $11 > dr) { dr = prev - $11; df = $7 }
      n++; s += $11; b += $9; if ($11 + 0 < mn) mn = $11 + 0; prev = $11 + 0 }
    END { flush() }' > "$W/vclips"

  # Per set (all frames, each size, each motion, each half of the clip index): set, frames, min,
  # p1, mean, key frame mean bytes, inter frame mean bytes, bits per pixel, bytes.
  awk 'FILENAME == ARGV[1] { hf[$1] = ($2 % 2 ? "odd" : "even"); next }
    $1 == "video" && $6 == 60 { print "all", $11, $8, $9, $10; print $3, $11, $8, $9, $10; print $4, $11, $8, $9, $10; print hf[$3 "-" $4 "-" $5], $11, $8, $9, $10 }' "$W/vindex" "$W/results" \
    | sort -k1,1 -k2,2g | awk '
    function flush() {
      if (n) printf "%s %d %.2f %.2f %.2f %s %s %.4f %.0f\n", key, n, v[1], v[int((n + 99) / 100)], s / n, (nk ? sprintf("%.0f", kb / nk) : "-"), (ni ? sprintf("%.0f", ib / ni) : "-"), b * 8 / px, b
      n = 0; s = 0; nk = 0; kb = 0; ni = 0; ib = 0; b = 0; px = 0
    }
    { if ($1 != key) { flush(); key = $1 } v[++n] = $2; s += $2; b += $4; px += $5; if ($3 + 0) { nk++; kb += $4 } else { ni++; ib += $4 } }
    END { flush() }' > "$W/vstats"

  # The failing clips again at key_interval 1.
  : > "$W/jobs.rerun"
  if [ "$F" != 0 ]; then
    awk -v f="$F" 'FILENAME == ARGV[1] { if ($4 + 0 < f + 0) bad[$1] = 1; next }
      ($3 "x" $4 "-" $5 "-" $8) in bad { $9 = 1; print }' "$W/vclips" "$W/jobs.video" > "$W/jobs.rerun"
  fi
  [ -s "$W/jobs.rerun" ] && run "$W/jobs.rerun"
  t3=$(date +%s)

  # The hash of the first clip against its pin.
  hash=$(awk -v c="$first" '$1 == "vclip" && $3 == c && $4 == 60 { print $6 }' "$W/results")
  pin=$VHASH8
  [ "$bd" = 10 ] && pin=$VHASH10
  if [ "$first" != "$pinned" ]; then
    hnote="not pinned: the pinned clip $pinned is not in this half"
  elif [ -z "$pin" ]; then
    hnote="not pinned"
  elif [ "$hash" = "$pin" ]; then
    hnote="equal to its pin"
  else
    echo "FAIL hash of the first clip $first: $hash, pinned $pin" >> "$W/gates"
    hnote="pinned $pin"
  fi
  # The first clip built again in another process (`encq vy4m`) must give the same hash.
  set -- $(awk -v c="$first" '($3 "x" $4 "-" $5 "-" $8) == c { print $3, $4, $5, $6, $7; exit }' "$W/jobs.video") - - - - -
  rehash=$(unset ENCQ_CROP; "$ENCQ" vy4m "$3" "$1" "$2" $VFRAMES "$4" "$5" "$W/first.y4m" | sed -n 's/^hash //p')
  rm -f "$W/first.y4m"
  [ -n "$hash" ] && [ "$rehash" = "$hash" ] \
    || echo "FAIL hash of the first clip $first: $hash, built again $rehash" >> "$W/gates"
  hnote="$hnote; built again in another process: ${rehash:-none}"
  vq=$(awk '$1 == "vclip" { print $5; exit }' "$W/results")

  cp "$W/results" "$REP/results.txt"
  grep '^FAIL' "$W/results" > "$W/failed"
  {
    echo "## Encoder video quality, $bd-bit (tests/parity/enc-quality.sh, ENCQ_VIDEO=$bd)"
    echo
    echo "$(wc -l < "$W/jobs.run") of $(wc -l < "$W/jobs.video") clips (ENCQ_HALF=$HALF: the clips of $HALF index, docs/inter-encoder.md 6.1) of $VFRAMES frames at 30 fps (pan, zoom, noise, cut, slide): $VN720 photographs at 1280x720 and $VN360 at 640x360, from $(awk '{ print $8 }' "$W/jobs.video" | sort -u | tr '\n' ' ')."
    echo "VideoEncoder at speed \`$SPEED\`, quality ${vq:-none}, key_interval 60, one thread per clip, pruning rules ENCQ_PRUNE=${ENCQ_PRUNE:-default} (docs/inter-encoder.md step 5b); dav1d, the inverse BT.601 matrix, then ssimulacra2 per frame against the source frame."
    echo "Hash of the first clip's frames ($first): ${hash:-none} ($hnote)."
    echo "Time on $J CPUs: selection $((t1 - t0)) s, clips $ct ($(wc -l < "$W/jobs.run") jobs), key_interval 1 rerun $((t3 - t2)) s ($(wc -l < "$W/jobs.rerun") jobs)."
    echo
    echo "### Gates (default quality, all frames)"
    echo
    sed 's/^/- /' "$W/gates"
    [ -s "$W/failed" ] && echo "- FAIL $(wc -l < "$W/failed") failed jobs or corpus lines (see results.txt): $(head -n 3 "$W/failed" | tr '\n' ';')"
    echo
    echo "### Frames (key_interval 60)"
    echo
    echo "The largest drop is the largest fall of the score from one frame to the next in a clip (a cut can carry it). The sets \`even\` and \`odd\` are the clips of even and odd index (the bounds of the pruning rules are tuned on \`even\`)."
    echo
    echo "| set | frames | min | p1 | mean | largest drop (clip, frame) | key frame mean bytes | inter frame mean bytes | bits/px | bytes |"
    echo "|---|---|---|---|---|---|---|---|---|---|"
    awk 'FILENAME == ARGV[1] { for (i = 0; i < 3; i++) { k = i ? (i == 1 ? $2 : $3) : "all"; if (!(k in D) || $6 + 0 > D[k]) { D[k] = $6 + 0; C[k] = $1 " " $7 } }; next }
      { printf "| %s | %d | %s | %s | %s | %s | %s | %s | %s | %s |\n", $1, $2, $3, $4, $5, (($1 in D) ? sprintf("%.2f (%s)", D[$1], C[$1]) : "-"), $6, $7, $8, $9 }' "$W/vclips" "$W/vstats"
    echo
    echo "### Lowest 10 clips by minimum"
    echo
    echo "| clip | min | mean | largest drop (frame) | bytes |"
    echo "|---|---|---|---|---|"
    sort -k4,4g "$W/vclips" | head -n 10 | awk '{ printf "| %s | %s | %s | %s (%s) | %s |\n", $1, $4, $5, $6, $7, $8 }'
    if [ -s "$W/jobs.rerun" ]; then
      echo
      echo "### Failing clips at key_interval 1"
      echo
      echo "A clip whose all-intra coding also fails its floor is a content error of the clip, not an encoder failure."
      echo
      echo "| clip | floor | min (key_interval 60) | min (key_interval 1) | verdict |"
      echo "|---|---|---|---|---|"
      awk -v f="$F" -v mf="$MF" 'FILENAME == ARGV[1] { if ($1 == "video" && $6 == 1) { k = $3 "-" $4 "-" $5; if (!(k in m) || $11 + 0 < m[k]) m[k] = $11 + 0 }; next }
        $4 + 0 < f + 0 {
          fl = (mf + 0 && $4 + 0 < 60) ? 60 : 70
          v = !($1 in m) ? "not scored" : (m[$1] < fl ? "content error" : "encoder")
          printf "| %s | %d | %s | %s | %s |\n", $1, fl, $4, (($1 in m) ? sprintf("%.2f", m[$1]) : "-"), v
        }' "$W/results" "$W/vclips"
    fi
  } > "$REP/summary.md"
  cat "$REP/summary.md"
  ! grep -q '^FAIL' "$W/gates" && [ ! -s "$W/failed" ] && exit 0
  exit 1
fi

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
n0=$(wc -l < "$W/results")
case $SHARD in merge/*) ;; *) run "$W/jobs.prep" ;; esac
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
t2=$t1 t3=$t1
case $SHARD in
  merge/*) merge ;;
  *)
    if [ -n "$SHARD" ]; then
      for f in "$W/jobs.ours" "$W/jobs.mono" "$W/jobs.aom"; do
        awk -v i="$SI" -v n="$SN" '(NR - 1 + int((NR - 1) / n)) % n == i' "$f" > "$f.shard" && mv "$f.shard" "$f"
      done
    fi
    run "$W/jobs.ours"
    t2=$(date +%s)
    run "$W/jobs.mono"
    t3=$(date +%s)
    [ -s "$W/jobs.aom" ] && run "$W/jobs.aom" ;;
esac
t4=$(date +%s)
case $SHARD in
  '' | merge/*) ;;
  *)
    { echo "shard $SI $SN $((t4 - t0))"; tail -n +$((n0 + 1)) "$W/results"; } > "$REP/shard.txt"
    echo "Shard $SI of $SN: $(cat "$W/jobs.ours" "$W/jobs.mono" "$W/jobs.aom" | wc -l) encodes in $((t4 - t0)) s." > "$REP/summary.md"
    exit 0 ;;
esac
# Every encode of the lists has exactly one result line (or FAIL lines of its own).
cat "$W/jobs.ours" "$W/jobs.mono" "$W/jobs.aom" | awk '
  FILENAME != "-" { c[$1 " " $2 " " $3 " " $4 " " $5]++; next }
  { if ($1 == "ours") k = "ours " $4 " " $5 " " $6 " " $3
    else if ($1 == "aom") k = "aom " $3 " " $4 " " $5 " " $2
    else k = "mono " $4 " 400 " $5 " " $3
    if (c[k] != 1) printf "FAIL encode %s: %d result lines\n", k, c[k] }' "$W/results" - > "$W/missing"
cat "$W/missing" >> "$W/results"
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
  if [ -s "$W/shards" ]; then
    echo "Time on $J CPUs: $(slowest): $(wc -l < "$W/jobs.ours") colour, $(wc -l < "$W/jobs.mono") alpha and $(wc -l < "$W/jobs.aom") aomenc encodes."
  else
    echo "Time on $J CPUs: preparation $((t1 - t0)) s, our colour encodes $((t2 - t1)) s ($(wc -l < "$W/jobs.ours") jobs), alpha $((t3 - t2)) s ($(wc -l < "$W/jobs.mono")), aomenc $((t4 - t3)) s ($(wc -l < "$W/jobs.aom"))."
  fi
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
