#!/bin/sh
# photoprof.sh run <report-dir> (CI only, .github/workflows/profile.yml): where the steps of a
# photo ingest (examples/photopath.rs) spend their time, on a HEIC and a JPEG photograph, one
# thread. Per photograph: `photopath time` (3 reps, the median seconds per stage), then each stage
# under `perf record` (frame-pointer call graphs, 999 Hz, only the stage itself recorded: perf is
# controlled through --control fifos by `photopath stage`). Reports: <photo>.time.txt,
# <photo>.<stage>.self.txt and .children.txt, summary.md (the time table and the top 8 self
# symbols of each stage). Nothing of the photographs' metadata is printed.
set -u
W=/work
case ${1:-} in
run) REP=${2:?report dir} ;;
*) echo "usage: photoprof.sh run <report-dir>" >&2; exit 2 ;;
esac
rm -rf $W; mkdir -p $W "$REP"
STAGES="exif decode src thumb enc-thumb-fast avif-thumb enc-quick avif-quick enc-default avif-default"

# prof <stage> <file> <secs> <data> [perf record args]: one recording of one stage.
prof() {
  stg=$1; fl=$2; sc=$3; data=$4; shift 4
  rm -f $W/ctl $W/ack; mkfifo $W/ctl $W/ack
  PERF_CTL_FIFO=$W/ctl PERF_ACK_FIFO=$W/ack perf record -q --all-user -F 999 -g "$@" \
    --control=fifo:$W/ctl,$W/ack -D -1 -o "$data" -- photopath stage "$stg" "$fl" "$sc"
}

echo "## photo path profile (1 thread)" > "$REP/summary.md"
echo >> "$REP/summary.md"
for p in heic jpeg; do
  case $p in heic) f=/photo/heic.heic ;; *) f=/photo/jpeg.jpg ;; esac
  photopath time $f 3 $p > "$REP/$p.time.txt" 2>&1
  {
    echo "### $p"
    echo
    cat "$REP/$p.time.txt"
    echo
  } >> "$REP/summary.md"
  for s in $STAGES; do
    secs=5
    case $s in enc-default|enc-quick) secs=20 ;; esac
    d=$W/$p-$s.data
    # A hosted VM may have no PMU: retry with the software clock.
    prof $s $f $secs $d > "$W/$p-$s.run.txt" 2>&1 || prof $s $f $secs $d -e cpu-clock > "$W/$p-$s.run.txt" 2>&1
    perf report -i $d --no-children --sort symbol --percent-limit 1 --stdio -g none > "$REP/$p.$s.self.txt" 2>/dev/null
    perf report -i $d --children --sort symbol --percent-limit 3 --stdio -g none > "$REP/$p.$s.children.txt" 2>/dev/null
    {
      echo "#### $p, $s"
      echo
      grep -h '^stage ' "$W/$p-$s.run.txt"
      echo
      echo '```'
      grep -v '^#' "$REP/$p.$s.self.txt" | grep -v '^$' | head -n 8
      echo '```'
      echo
    } >> "$REP/summary.md"
    rm -f $d
  done
done
cat "$REP/summary.md"
