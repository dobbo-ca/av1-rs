#!/bin/sh
# Parity gates of av1-rs (docs/parity.md). CI only, called by .github/ci/Dockerfile; needs
# av1-oracle (examples/oracle.rs), av1-oracle-inter (the same, feature unstable-inter), av1-avifx,
# dav1d, aomdec, avifdec and avifdec-new on PATH and the corpus in /data (/data.list).
#   run.sh full <report-dir>   av1-rs vs dav1d (every stream), aomdec and the published per-frame
#                              md5 (libaom vectors), the AVIF files vs avifdec and avifdec-new,
#                              --threads 1 vs default threads, and the lower SIMD tiers vs the
#                              best tier (AV1_SIMD; scalar and AVX2 on x86_64, scalar on
#                              aarch64, where the best tier is NEON), and the tile exit report,
#                              syntax pass, tool census and pixel pass (every profile 0
#                              stream and item, whole) of av1-oracle-inter (the oracle built
#                              with unstable-inter; inter-frames.txt in the report directory)
#   run.sh info <report-dir>   the header pass: every frame header of every stream
#                              vs the size of dav1d's y4m and the libaom frame counts
#   run.sh seeds <dst>         the corpus as fuzz seeds, one option byte (0x00) appended
# Exit status 0 only when every gate passes.
set -u
W=/work
TIERS="scalar avx2"; [ "$(uname -m)" = aarch64 ] && TIERS=scalar

# inputs <dst> [pattern]: link the corpus files into <dst>, flattened (/ -> __). A file whose
# name says annexb gets the .annexb extension, so the oracle reads it as Annex B.
inputs() {
  mkdir -p "$1"
  grep -E "${2:-.}" /data.list | while IFS= read -r f; do
    n=$(printf '%s' "${f#./}" | sed 's#/#__#g')
    case $n in *annexb*.obu) n=${n%.obu}.annexb ;; esac
    ln -sf "/data/${f#./}" "$1/$n"
  done
}

stem() { printf '%s' "${1%.*}"; }

# where <frames-file> <byte offset, 0-based>: "frame F plane P x X y Y" of a sample in the .yuv.
where() {
  off=$2 i=0
  while read -r w h bd lay; do
    b=1; [ "$bd" -gt 8 ] && b=2
    cw=$w ch=$h np=3
    case $lay in 420) cw=$(((w + 1) / 2)) ch=$(((h + 1) / 2)) ;; 422) cw=$(((w + 1) / 2)) ;; 400) np=1 ;; esac
    for p in $(seq 0 $((np - 1))); do
      pw=$w ph=$h; [ "$p" -gt 0 ] && pw=$cw ph=$ch
      sz=$((pw * ph * b))
      if [ "$off" -lt "$sz" ]; then
        s=$((off / b)); echo "frame $i plane $p x $((s % pw)) y $((s / pw)) (${w}x$h $lay $bd-bit)"; return
      fi
      off=$((off - sz))
    done
    i=$((i + 1))
  done < "$1"
  echo "past the end"
}

# mismatch <a.yuv> <b.yuv> <frames>: where the first difference is, and how many bytes differ.
mismatch() {
  first=$(cmp "$1" "$2" 2>&1 | head -n 1)
  case $first in *differ:*) o=$(printf '%s' "$first" | sed -E 's/.*char ([0-9]+).*/\1/'); echo "first at $(where "$3" $((o - 1))), $(cmp -l "$1" "$2" 2>/dev/null | head -n 100000 | wc -l) bytes differ (capped 1e5)" ;; *) echo "$first" ;; esac
}

# planes size of one frame: W H bitdepth layout
fsize() {
  b=1; [ "$3" -gt 8 ] && b=2
  case $4 in
    400) echo $(($1 * $2 * b)) ;;
    420) echo $((($1 * $2 + 2 * (($1 + 1) / 2) * (($2 + 1) / 2)) * b)) ;;
    422) echo $((($1 * $2 + 2 * (($1 + 1) / 2) * $2) * b)) ;;
    444) echo $((3 * $1 * $2 * b)) ;;
    *) echo 0 ;; # no such AV1 layout: a size mismatch, not a shell arithmetic error
  esac
}

# avifcmp <avifdec> <work-dir>: the whole AVIF image $p (grid assembled, before irot/imir/clap)
# against an avifdec (libavif with dav1d); its y4m minus the header and the one FRAME line is the
# same layout as .yuv, plus the alpha plane when there is one. A failure goes to
# $REP/<avifdec>-failed.txt, and fails the gate unless tests/parity/<avifdec>-known-failures.txt
# lists it, so a libavif update cannot silently drop files from the comparison. Status 0 when
# compared.
avifcmp() {
  "$1" --jobs 1 "$p" "$2/$s.y4m" >/dev/null 2>&1 || {
    echo "$f" >> "$REP/$1-failed.txt"
    grep -qxF "$f" "tests/parity/$1-known-failures.txt" \
      || echo "$f: $1 failed, not in $1-known-failures.txt" >> $W/d-avif
    return 1
  }
  hl=$(head -n 1 "$2/$s.y4m" | wc -c)
  tail -c +$((hl + 7)) "$2/$s.y4m" > "$2/$s.yuv"
  # - color_grid_alpha_nogrid: the alpha items hang on the grid tiles, not on the grid;
  #   libavif >= 1.0 assembles them into an alpha plane, av1-rs returns none: color planes only.
  case $1:$f in avifdec-new:*color_grid_alpha_nogrid.avif)
    head -c "$(wc -c < $W/r1/$s.yuv)" "$2/$s.yuv" > "$2/$s.c" && mv "$2/$s.c" "$2/$s.yuv" ;;
  esac
  cat $W/r1/$s.yuv $W/r1/$s.alpha.yuv > "$2/$s.ours" 2>/dev/null
  cmp -s "$2/$s.yuv" $W/r1/$s.yuv || cmp -s "$2/$s.yuv" "$2/$s.ours" \
    || echo "$f: differs from $1: $(mismatch "$2/$s.yuv" $W/r1/$s.yuv $W/r1/$s.frames)" >> $W/d-avif
  return 0
}

full() {
  REP=$1 bad=0
  rm -rf $W; mkdir -p "$REP" $W/in $W/r1 $W/rn $W/rx $W/rx1 $W/inp $W/ri $W/dav $W/aom $W/avd $W/avn
  rm -f "$REP/avifdec-failed.txt" "$REP/avifdec-new-failed.txt"
  inputs $W/in
  # AVIF: every coded item (av1C config OBUs + item bytes) becomes a Section 5 stream in the same
  # directory, so dav1d and aomdec check the AV1 decode of each item (examples/avifx.rs).
  ls $W/in/*.avif >/dev/null 2>&1 && { av1-avifx $W/in $W/in/*.avif > "$REP/avifx.log" 2>&1 || bad=1; }
  n=$(ls $W/in | wc -l)
  # 289 streams (240 libaom + 49 dav1d-test-data) and 151 AVIF files: a mount that did not arrive
  # must fail. The streams are counted in the list, before the extracted AVIF items join them.
  nav=$(ls $W/in/*.avif 2>/dev/null | wc -l)
  [ "$nav" -ge 151 ] || { echo "corpus has $nav AVIF files, want at least 151" >&2; bad=1; }
  nst=$(grep -vc '\.avif$' /data.list)
  [ "$nst" -ge 289 ] || { echo "corpus has $nst streams, want at least 289" >&2; bad=1; }
  av1-oracle --threads 1 $W/in $W/r1 || bad=1
  av1-oracle $W/in $W/rn || bad=1
  av1-oracle-inter --null $W/in $W/rx || bad=1
  # The syntax pass with one thread, and the frame types in decode order for the census.
  av1-oracle-inter --null --threads 1 $W/in $W/rx1 || bad=1
  # The pixel pass, every layer (as dav1d), with one thread and with default threads, on every
  # profile 0 stream and AVIF item of stream-counts.txt.
  awk '$2 == 0 { print $1 }' tests/parity/stream-counts.txt | while read -r f; do
    ln -sf "$W/in/$f" "$W/inp/$f"
  done
  av1-oracle-inter --all-layers --threads 1 $W/inp $W/rp || bad=1
  av1-oracle-inter --all-layers $W/inp $W/rpn || bad=1
  av1-oracle --info $W/in $W/ri || bad=1
  # Every lower SIMD tier (src/simd) must give the output of the best tier (r1), byte for byte.
  for t in $TIERS; do
    AV1_SIMD=$t av1-oracle --threads 1 $W/in $W/t-$t || bad=1
  done
  : > $W/d-dav1d; : > $W/d-aom; : > $W/d-md5; : > $W/d-err; : > $W/d-avif
  : > $W/d-exits; : > $W/d-syntax; : > $W/inter-frames
  frames=0 cmpd=0 itemd=0 aomd=0 md5d=0 avifd=0 avnd=0 xtiles=0 xfailed=0 syn=0 sframes=0
  for p in $W/in/*; do
    f=$(basename "$p"); s=$(stem "$f")
    out=$W/r1/$s.frames
    [ -f "$out" ] || : > "$out"
    N=$(wc -l < "$out")
    # Known oracle differences (docs/parity.md, "Known oracle differences"):
    # - libavif poc_* files are security reproducers (hostile input): fuzz seeds, no oracle.
    case $f in libavif__poc_*) continue ;; esac
    # - animated_alpha_sample_without_shown_frame: the second sample of the alpha track has no
    #   shown frame; av1-rs returns no alpha, both avifdecs output one: compared through its
    #   items only.
    if [ -f $W/r1/$s.err ] && [ "$(cat $W/r1/$s.err)" != inter ]; then
      case $f in
        *_tile_shared_in_dimg.avif) ;;
        *) echo "$f: av1-rs error $(cat $W/r1/$s.err) ($(cat $W/r1/$s.why 2>/dev/null)) after $N frames" >> $W/d-err ;;
      esac
    fi
    # - *_tile_shared_in_dimg: an item used twice in dimg; av1-rs and avifdec-new (libavif >= 1.1.1)
    #   must both refuse it.
    case $f in *_tile_shared_in_dimg.avif)
      [ -f $W/r1/$s.err ] || echo "$f: av1-rs decoded it, want a refusal" >> $W/d-err
      avifdec-new --jobs 1 "$p" $W/avn/$s.y4m >/dev/null 2>&1 \
        && echo "$f: avifdec-new decoded it, want a refusal as av1-rs" >> $W/d-avif
      continue ;;
    esac
    [ "$N" -gt 0 ] || continue
    case $f in *.avif)
      case $f in *animated_alpha_sample_without_shown_frame.avif) continue ;; esac
      # - *_reversed_dimg_order: libavif 0.11 ignores the dimg order (fixed in 1.1.1), so only
      #   avifdec-new compares it.
      case $f in
        *_reversed_dimg_order.avif) ;;
        *) avifcmp avifdec $W/avd && avifd=$((avifd + 1)) ;;
      esac
      avifcmp avifdec-new $W/avn && avnd=$((avnd + 1))
      continue ;;
    esac
    # Tile exit report (docs/parity.md): the syntax pass of the oracle built with unstable-inter
    # outputs the same frames (for profile 0 they come first, before its inter output), and every
    # tile it decoded passes the exit check of spec 8.2.4, which libaom enforces. A stream that
    # fails is an av1-rs bug unless aomdec rejects it too.
    pc=$(awk -v f="$f" '$1 == f { print $2, $3 }' tests/parity/stream-counts.txt)
    [ -n "$pc" ] || { echo "$f: not in stream-counts.txt" >> $W/d-syntax; pc="- 0"; }
    prof=${pc% *} coded=${pc#* }
    if [ "$prof" = 0 ]; then
      # A layered input (operating_point_idc[0] != 0) outputs the highest decoded spatial layer
      # of each temporal unit. Its enhancement layer is often an inter frame, which this oracle
      # now decodes, so its first frames are other frames by design: no prefix check, but one
      # output frame per unit with a shown frame (column 5 of stream-counts.txt).
      # TEMPORARY: put the full check back for layered inputs once the inter build outputs the
      # selected operating point the same way as av1-oracle (step 7 at the latest).
      opidc=$(cut -d' ' -f2 $W/ri/$s.seq 2>/dev/null)
      [ "${opidc:-0x0}" != 0x0 ] || head -n "$N" $W/rx/$s.frames 2>/dev/null | cmp -s - "$out" \
        || echo "$f: av1-oracle-inter output other frames" >> $W/d-exits
      if [ "${opidc:-0x0}" != 0x0 ]; then
        units=$(awk -v f="$f" '$1 == f { print $5 }' tests/parity/stream-counts.txt)
        got=0; [ -f $W/rx/$s.frames ] && got=$(wc -l < $W/rx/$s.frames)
        [ "$got" -eq "$units" ] \
          || echo "$f: av1-oracle-inter output $got frames, want $units (one per unit)" >> $W/d-exits
      fi
      # Syntax pass (docs/inter-decode.md, section 4): every coded frame decodes, no error. The
      # census has one line per decoded frame; the coded frames of .info ($8 == 0) are in the
      # same order and give the frame types.
      [ -f $W/rx/$s.err ] && echo "$f: syntax pass error $(cat $W/rx/$s.err) ($(cat $W/rx/$s.why 2>/dev/null))" >> $W/d-syntax
      c=0; [ -f $W/rx/$s.census ] && c=$(wc -l < $W/rx/$s.census)
      [ "$c" -eq "$coded" ] || echo "$f: syntax pass decoded $c frames, stream-counts.txt has $coded coded frames" >> $W/d-syntax
      syn=$((syn + 1)) sframes=$((sframes + c))
      # inter-frames.txt: the frames before the first that needs a tool of step 6 (wedge, diffwtd,
      # interintra) or of step 7 (obmc, localwarp, globalwarp), the multi-tile inter frames, and
      # (alt6, for the order of steps 6 and 7) the frames before the first that needs a tool of
      # step 6, OBMC and warp allowed.
      [ -f $W/rx/$s.census ] && [ -f $W/ri/$s.info ] && awk -v f="$f" '
        FILENAME == ARGV[1] { tiles[FNR] = $1; tools[FNR] = $2; next }
        $8 == 0 {
          k++
          if (tools[k] ~ /wedge|diffwtd|interintra|obmc|localwarp|globalwarp/) s6 = 1
          if (tools[k] ~ /obmc|localwarp|globalwarp/) s7 = 1
          if (tools[k] ~ /wedge|diffwtd|interintra/) sa = 1
          if ($1 == 1 || $1 == 3) {
            if (!s6) i5++; if (!s7) i6++; if (!sa) ia++; if (tiles[k] > 1) multi++
          }
        }
        $2 == 1 { if (!s6) o5++; if (!s7) o6++; if (!sa) oa++ }
        END { print f, o5 + 0, i5 + 0, o6 + 0, i6 + 0, multi + 0, oa + 0, ia + 0 }' $W/rx/$s.census $W/ri/$s.info >> $W/inter-frames
    else
      cmp -s $W/rx/$s.frames "$out" || echo "$f: av1-oracle-inter output other frames" >> $W/d-exits
    fi
    xt=0 xf=0
    [ -f $W/rx/$s.exits ] && read -r xt xf < $W/rx/$s.exits
    [ "$xt" -gt 0 ] || echo "$f: no tile in the exit report" >> $W/d-exits
    xtiles=$((xtiles + xt)) xfailed=$((xfailed + xf))
    if [ "$xf" -gt 0 ]; then
      ab=; case $f in *.annexb) ab=--annexb ;; esac
      if aomdec $ab --rawvideo -o /dev/null "$p" >/dev/null 2>&1; then
        v="aomdec decodes the whole stream: an av1-rs bug"
      else
        v="aomdec rejects the whole stream too: it may become an exception"
      fi
      echo "$f: $xf of $xt tiles fail the exit check; $v" >> $W/d-exits
    fi
    frames=$((frames + N))
    dav1d -q --threads 1 --filmgrain 1 --limit "$N" -i "$p" -o $W/dav/$s.yuv 2>$W/stderr \
      || echo "$f: dav1d failed: $(head -c 160 $W/stderr | tr '\n' ' ')" >> $W/d-dav1d
    cmp -s $W/dav/$s.yuv $W/r1/$s.yuv || echo "$f: differs from dav1d ($N frames): $(mismatch $W/dav/$s.yuv $W/r1/$s.yuv $W/r1/$s.frames)" >> $W/d-dav1d
    case $f in *.item[0-9]*.obu) itemd=$((itemd + 1)) ;; *) cmpd=$((cmpd + 1)) ;; esac
    case $f in
      # Two spatial layers: the upper layer is an inter frame (it predicts from the base), so
      # av1-rs and dav1d (all layers) output the base layer, while libaom outputs the upper
      # layer. Checked against dav1d only (docs/parity.md).
      *svc-L2*|av1-avif__Xiph__*) ;;
      *)
        ab=; case $f in *.annexb) ab=--annexb ;; esac
        aomdec $ab --rawvideo --limit="$N" -o $W/aom/$s.yuv "$p" 2>$W/stderr || echo "$f: aomdec failed: $(head -c 160 $W/stderr | tr '\n' ' ')" >> $W/d-aom
        cmp -s $W/aom/$s.yuv $W/r1/$s.yuv || echo "$f: differs from aomdec ($N frames): $(mismatch $W/aom/$s.yuv $W/r1/$s.yuv $W/r1/$s.frames)" >> $W/d-aom
        aomd=$((aomd + 1))
        # The published per-frame md5 (always 3 planes, so monochrome is checked by aomdec only).
        m=/data/aom/${f#aom__}.md5
        if [ "${f#aom__}" != "$f" ] && [ -f "$m" ] && ! grep -q ' 400$' $W/r1/$s.frames; then
          i=0 off=0
          while read -r w h bd lay; do
            i=$((i + 1)); sz=$(fsize "$w" "$h" "$bd" "$lay")
            got=$(tail -c +$((off + 1)) $W/r1/$s.yuv | head -c "$sz" | md5sum | cut -d' ' -f1)
            want=$(sed -n "${i}p" "$m" | cut -d' ' -f1)
            [ "$got" = "$want" ] || echo "$f: frame $i md5 $got, published $want" >> $W/d-md5
            off=$((off + sz))
          done < $W/r1/$s.frames
          md5d=$((md5d + 1))
        fi
        ;;
    esac
  done
  # Pixel pass (docs/parity.md): av1-oracle-inter on every profile 0 stream and AVIF item of
  # stream-counts.txt, whole, every layer. Each must decode its coded frames (one census line
  # each), output its shown frames, stop on nothing (`inter` included), and match dav1d, aomdec
  # and the published md5 on every frame; dav1d and aomdec run without --limit.
  : > $W/d-pixel
  pstreams=0 pframes=0 pcoded=0 pdav=0 paom=0 pmd5=0
  while read -r f prof coded shown rest; do
    case $f in '#'*|'') continue ;; esac
    [ "$prof" = 0 ] || continue
    s=$(stem "$f") p=$W/inp/$f
    got=0; [ -f $W/rp/$s.frames ] && got=$(wc -l < $W/rp/$s.frames)
    c=0; [ -f $W/rp/$s.census ] && c=$(wc -l < $W/rp/$s.census)
    ok=1
    [ "$got" -eq "$shown" ] || { ok=0; echo "$f: pixel pass output $got frames, stream-counts.txt has $shown shown frames" >> $W/d-pixel; }
    [ "$c" -eq "$coded" ] || { ok=0; echo "$f: pixel pass decoded $c frames, stream-counts.txt has $coded coded frames" >> $W/d-pixel; }
    if [ -f $W/rp/$s.err ]; then
      ok=0; echo "$f: pixel pass error $(cat $W/rp/$s.err) ($(cat $W/rp/$s.why 2>/dev/null))" >> $W/d-pixel
    fi
    [ "$ok" = 1 ] && pstreams=$((pstreams + 1)) pframes=$((pframes + got)) pcoded=$((pcoded + c))
    [ "$got" -gt 0 ] || continue
    ab=; case $f in *.annexb) ab=--annexb ;; esac
    dav1d -q --threads 1 --filmgrain 1 -i "$p" -o $W/dav/$s.p.yuv 2>$W/stderr \
      || echo "$f: dav1d failed: $(head -c 160 $W/stderr | tr '\n' ' ')" >> $W/d-pixel
    cmp -s $W/dav/$s.p.yuv $W/rp/$s.yuv || echo "$f: differs from dav1d ($got frames): $(mismatch $W/dav/$s.p.yuv $W/rp/$s.yuv $W/rp/$s.frames)" >> $W/d-pixel
    pdav=$((pdav + 1))
    # A layered input: aomdec outputs the upper layer of each unit, the oracle every layer
    # (--all-layers, as dav1d); checked against dav1d only.
    opidc=$(cut -d' ' -f2 $W/ri/$s.seq 2>/dev/null)
    case $f in *svc-L2*|av1-avif__Xiph__*) continue ;; esac
    [ "${opidc:-0x0}" = 0x0 ] || continue
    aomdec $ab --rawvideo -o $W/aom/$s.p.yuv "$p" 2>$W/stderr || echo "$f: aomdec failed: $(head -c 160 $W/stderr | tr '\n' ' ')" >> $W/d-pixel
    cmp -s $W/aom/$s.p.yuv $W/rp/$s.yuv || echo "$f: differs from aomdec ($got frames): $(mismatch $W/aom/$s.p.yuv $W/rp/$s.yuv $W/rp/$s.frames)" >> $W/d-pixel
    paom=$((paom + 1))
    m=/data/aom/${f#aom__}.md5
    if [ "${f#aom__}" != "$f" ] && [ -f "$m" ] && ! grep -q ' 400$' $W/rp/$s.frames; then
      lines=$(wc -l < "$m")
      [ "$lines" -eq "$got" ] || echo "$f: pixel pass output $got frames, the published md5 has $lines" >> $W/d-pixel
      i=0 off=0
      while read -r w h bd lay; do
        i=$((i + 1)); sz=$(fsize "$w" "$h" "$bd" "$lay")
        g=$(tail -c +$((off + 1)) $W/rp/$s.yuv | head -c "$sz" | md5sum | cut -d' ' -f1)
        want=$(sed -n "${i}p" "$m" | cut -d' ' -f1)
        [ "$g" = "$want" ] || echo "$f: frame $i md5 $g, published $want" >> $W/d-pixel
        off=$((off + sz))
      done < $W/rp/$s.frames
      pmd5=$((pmd5 + 1))
    fi
  done < tests/parity/stream-counts.txt
  # The 381 profile 0 entries of stream-counts.txt, decoded whole: their 1962 coded and 1887
  # shown frames, and each compared against dav1d.
  [ "$pstreams" -ge 381 ] || echo "only $pstreams pixel pass streams and items decoded whole, want 381" >> $W/d-pixel
  [ "$pcoded" -ge 1962 ] || echo "only $pcoded pixel pass coded frames, want 1962" >> $W/d-pixel
  [ "$pframes" -ge 1887 ] || echo "only $pframes pixel pass frames, want 1887" >> $W/d-pixel
  [ "$pdav" -ge 381 ] || echo "only $pdav pixel pass streams and items compared against dav1d, want 381" >> $W/d-pixel
  diff -r $W/rp $W/rpn >> $W/d-pixel
  # Floors: a gate that compared (almost) nothing must not pass. Pin these from a green run.
  # A listed avifdec failure that decoded after all is a stale entry.
  for o in avifdec avifdec-new; do
    while IFS= read -r k; do
      grep -qxF "$k" "$REP/$o-failed.txt" 2>/dev/null \
        || echo "$k: listed in $o-known-failures.txt but $o decoded it" >> $W/d-avif
    done < tests/parity/$o-known-failures.txt
  done
  # Every real stream outputs at least its first key frame; the extracted AVIF items are counted
  # apart, so they cannot make up for missing streams.
  [ "$cmpd" -ge 289 ] || echo "only $cmpd streams compared against dav1d, want at least 289" >> $W/d-err
  [ "$itemd" -ge 238 ] || echo "only $itemd AVIF items compared against dav1d, want at least 238" >> $W/d-err
  [ "$avifd" -ge 133 ] || echo "only $avifd AVIF files compared against avifdec, want at least 133" >> $W/d-err
  [ "$avnd" -ge 134 ] || echo "only $avnd AVIF files compared against avifdec-new, want at least 134" >> $W/d-err
  [ "$frames" -ge 604 ] || echo "only $frames frames compared against dav1d, want at least 604" >> $W/d-err
  # The profile 0 entries of stream-counts.txt and their coded frames.
  [ "$syn" -ge 381 ] || echo "only $syn syntax pass streams, want 381" >> $W/d-syntax
  [ "$sframes" -ge 1962 ] || echo "only $sframes syntax pass frames, want 1962" >> $W/d-syntax
  diff -r $W/r1 $W/rn > $W/d-threads
  # The syntax pass and its reports, --threads 1 against default threads.
  diff -r $W/rx $W/rx1 >> $W/d-syntax
  {
    echo "# file step5-output step5-inter step6-output step6-inter multi-tile-inter alt6-output alt6-inter"
    cat $W/inter-frames
  } > "$REP/inter-frames.txt"
  multi=$(awk '$6 > 0 { s++; if (!first) first = $1 } END { print s + 0, first }' $W/inter-frames)
  : > $W/d-tiers
  for t in $TIERS; do diff -r $W/r1 $W/t-$t >> $W/d-tiers; done
  {
    echo "## av1-rs parity (pixels)"
    echo
    echo "$n inputs (streams, AVIF files and their extracted items), $frames frames compared; $cmpd streams and $itemd AVIF items vs dav1d, $aomd vs aomdec, $md5d vs the published md5, $avifd AVIF files vs avifdec, $avnd vs avifdec-new."
    echo
    echo "| gate | result |"
    echo "|---|---|"
  } > "$REP/summary.md"
  for g in err dav1d aom md5 avif threads tiers exits syntax pixel; do
    l=$(wc -l < $W/d-$g)
    if [ "$l" -eq 0 ]; then echo "| $g | ok |" >> "$REP/summary.md"
    else echo "| $g | FAIL, $l lines |" >> "$REP/summary.md"; bad=1; head -n 300 $W/d-$g > "$REP/$g.diff"; fi
  done
  echo >> "$REP/summary.md"
  [ -f "$REP/avifdec-failed.txt" ] && echo "avifdec (libavif 0.11) could not decode $(wc -l < "$REP/avifdec-failed.txt") AVIF files; av1-rs output for them is checked through their items only (avifdec-failed.txt)." >> "$REP/summary.md"
  [ -f "$REP/avifdec-new-failed.txt" ] && echo "avifdec-new (libavif 1.4.2) could not decode $(wc -l < "$REP/avifdec-new-failed.txt") AVIF files (avifdec-new-failed.txt)." >> "$REP/summary.md"
  echo "Tile exit report (av1-oracle-inter): $xtiles tiles, $xfailed failed the exit check of spec 8.2.4." >> "$REP/summary.md"
  echo "Syntax pass (av1-oracle-inter): $sframes frames of $syn profile 0 streams and items." >> "$REP/summary.md"
  echo "Pixel pass (av1-oracle-inter, every layer): $pframes frames ($pcoded coded) of $pstreams profile 0 streams and items decoded whole; $pdav vs dav1d, $paom vs aomdec, $pmd5 vs the published md5." >> "$REP/summary.md"
  echo "Order of steps 6 and 7 (docs/inter-decode.md, step 5): masks and inter-intra first open $(awk '{ o += $4; i += $5 } END { print i + 0 " inter frames (" o + 0 " output)" }' $W/inter-frames), OBMC and warp first $(awk '{ o += $7; i += $8 } END { print i + 0 " (" o + 0 " output)" }' $W/inter-frames)." >> "$REP/summary.md"
  if [ "${multi% *}" -gt 0 ]; then
    echo "Multi-tile inter frames: in ${multi% *} profile 0 streams, the first $(printf '%s' "${multi#* }")." >> "$REP/summary.md"
  else
    echo "Multi-tile inter frames: no profile 0 stream has one; the tile origin unit tests are their only cover." >> "$REP/summary.md"
  fi
  echo "Inter frames with each tool (census): $(cat $W/rx/*.census 2>/dev/null | awk '{ n = split($2, t, ","); for (i = 1; i <= n; i++) if (t[i] != "-") c[t[i]]++ } END { for (k in c) printf "%s %d, ", k, c[k] }')" >> "$REP/summary.md"
  echo "Stop classes (av1-rs .err, one thread): $(for e in $W/r1/*.err; do [ -f "$e" ] && printf '%s\n' "$(cat "$e")"; done | sort | uniq -c | tr -s ' \n' ' ')" >> "$REP/summary.md"
  cat "$REP/summary.md"
  return $bad
}

# info <report-dir>: the header pass (docs/parity.md, "Header pass") over every stream and AVIF
# item. av1-oracle --info (av1::HeaderReader) must read every header, inter frames too; the sizes
# of the shown frames must add up to the size of dav1d's y4m of the whole stream, and a libaom
# vector must show as many frames as its published .md5 has lines. Appends to the summary.md of
# `full` and writes the frame counts of every input to stream-counts.txt.
info() {
  REP=$1 bad=0
  rm -rf $W; mkdir -p "$REP" $W/in
  inputs $W/in
  av1-avifx $W/in $W/in/*.avif > "$REP/info-avifx.log" 2>&1 || bad=1
  rm -f $W/in/*.avif
  av1-oracle --info $W/in $W/r1 || bad=1
  : > $W/d-err; : > $W/d-dav1d; : > $W/d-md5
  cmpd=0 itemd=0 md5d=0 frames=0
  echo "# file profile coded-frames shown-frames units-with-a-shown-frame shown-before-inter" > "$REP/stream-counts.txt"
  for p in $W/in/*; do
    f=$(basename "$p"); s=$(stem "$f")
    case $f in libavif__poc_*) continue ;; esac
    [ -f $W/r1/$s.err ] && echo "$f: av1-rs error $(cat $W/r1/$s.err) ($(cat $W/r1/$s.why)) after $(wc -l < $W/r1/$s.info) frames" >> $W/d-err
    awk -v name="$f $(cut -d' ' -f1 $W/r1/$s.seq 2>/dev/null)" '
      $1 == 1 || $1 == 3 { inter = 1 }
      $8 == 0 { coded++ }
      $2 == 1 { shown++; if (!($9 in unit)) { unit[$9]; units++ }; if (!inter) before++ }
      END { print name, coded + 0, shown + 0, units + 0, before + 0 }' $W/r1/$s.info >> "$REP/stream-counts.txt"
    awk '$2 == 1 { print $3, $4, $6, $7 }' $W/r1/$s.info > $W/shown
    N=$(wc -l < $W/shown)
    [ "$N" -gt 0 ] || continue
    frames=$((frames + N))
    if dav1d -q --threads 1 -i "$p" -o $W/x.y4m 2>$W/stderr; then
      hdr=$(head -n 1 $W/x.y4m)
      read -r w h bd lay < $W/shown
      case "$hdr" in *" W$w H$h "*) ;; *) echo "$f: y4m '$hdr', av1-rs ${w}x$h" >> $W/d-dav1d ;; esac
      want=$((${#hdr} + 1))
      while read -r w h bd lay; do
        want=$((want + 6 + $(fsize "$w" "$h" "$bd" "$lay")))
      done < $W/shown
      got=$(wc -c < $W/x.y4m)
      [ "$got" -eq "$want" ] || echo "$f: dav1d y4m $got bytes, the $N shown frames of av1-rs give $want" >> $W/d-dav1d
      case $f in *.item[0-9]*.obu) itemd=$((itemd + 1)) ;; *) cmpd=$((cmpd + 1)) ;; esac
    else
      echo "$f: dav1d failed: $(head -c 160 $W/stderr | tr '\n' ' ')" >> $W/d-dav1d
    fi
    rm -f $W/x.y4m
    # Two spatial layers: libaom outputs one frame per temporal unit, not every layer.
    case $f in *svc-L2*) continue ;; aom__*) ;; *) continue ;; esac
    lines=$(wc -l < "/data/aom/${f#aom__}.md5")
    [ "$lines" = "$N" ] || echo "$f: $N shown frames, the published md5 has $lines" >> $W/d-md5
    md5d=$((md5d + 1))
  done
  [ "$cmpd" -ge 289 ] || echo "only $cmpd streams compared against dav1d, want at least 289" >> $W/d-err
  [ "$itemd" -ge 238 ] || echo "only $itemd AVIF items compared against dav1d, want at least 238" >> $W/d-err
  [ "$md5d" -ge 238 ] || echo "only $md5d frame counts compared against the md5, want at least 238" >> $W/d-err
  {
    echo
    echo "## av1-rs headers (info)"
    echo
    echo "$frames shown frames; the sizes of $cmpd streams and $itemd AVIF items vs dav1d, the frame counts of $md5d vectors vs the published md5."
    echo
    echo "| gate | result |"
    echo "|---|---|"
  } > $W/info.md
  for g in err dav1d md5; do
    l=$(wc -l < $W/d-$g)
    if [ "$l" -eq 0 ]; then echo "| info-$g | ok |" >> $W/info.md
    else echo "| info-$g | FAIL, $l lines |" >> $W/info.md; bad=1; head -n 300 $W/d-$g > "$REP/info-$g.diff"; fi
  done
  {
    echo
    echo "operating_point_idc[0] of the layered inputs: $(for o in $W/r1/*svc-L2*.seq $W/r1/av1-avif__Xiph__*.seq; do [ -f "$o" ] && printf '%s ' "$(basename "$o" .seq)=$(cut -d' ' -f2 "$o")"; done)"
  } >> $W/info.md
  tee -a "$REP/summary.md" < $W/info.md
  return $bad
}

seeds() {
  rm -rf $W; mkdir -p $W/in "$1"
  inputs $W/in
  for p in $W/in/*; do
    b=$(basename "$p")
    # Option byte: bit 0 Annex B, bit 1 two threads (the parallel tile and grid paths).
    o=0; case $b in *.annexb) o=1 ;; esac
    cp "$p" "$1/$b" && printf "\\$(printf %03o $o)" >> "$1/$b"
    cp "$p" "$1/t2-$b" && printf "\\$(printf %03o $((o + 2)))" >> "$1/t2-$b"
    # Bit 3 (the avif target): apply_transforms, with one and two threads.
    case $b in *.avif)
      cp "$p" "$1/tr-$b" && printf "\\$(printf %03o $((o + 8)))" >> "$1/tr-$b"
      cp "$p" "$1/tr2-$b" && printf "\\$(printf %03o $((o + 10)))" >> "$1/tr2-$b" ;;
    esac
  done
  echo "$(ls "$1" | wc -l) seeds"
}

case ${1:-} in
  full) full "$2" ;;
  info) info "$2" ;;
  seeds) seeds "$2" ;;
  *) echo "usage: run.sh full|info|seeds <dir>" >&2; exit 2 ;;
esac
