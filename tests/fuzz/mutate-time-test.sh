#!/bin/sh
# Test of the fuzz and report steps of fuzz.yml: the seeds and the restored corpus take none of the
# MAX_TOTAL_TIME s of mutation. Runs the two steps with stub `docker`, `cargo` (libFuzzer's time
# limit and SIGUSR1) and `pidof`; needs bash. Usage: sh tests/fuzz/mutate-time-test.sh
set -eu
root=$(cd "$(dirname "$0")/../.." && pwd)
t=$(mktemp -d)
trap 'rm -rf "$t"' EXIT
fail() { echo "FAIL: $1" >&2; exit 1; }

# step <text>: the `run: |` block of fuzz.yml that has <text>, for the target `probe`.
step() {
  awk -v want="$1" '
    function flush() {
      gsub(/\$\{\{ *matrix\.target *\}\}/, "probe", block)
      if (index(block, want)) printf "%s", block
      block = ""; ind = 0
    }
    ind && ($0 == "" || match($0, /[^ ]/) > ind) { block = block substr($0, ind + 3) "\n"; next }
    ind { flush() }
    /^ *(- )?run: \|$/ { ind = index($0, "run:") - 1 }
    END { flush() }
  ' "$root/.github/workflows/fuzz.yml"
}

mkdir "$t/bin"
cat > "$t/bin/docker" <<'EOF'
#!/bin/sh
case $1 in
  create) for a; do :; done; printf '%s' "$a" > "$T_DIR/cmd" ;;
  start) TARGET=probe sh -c "$(cat "$T_DIR/cmd")" ;;
  exec) shift 2; "$@" ;;
esac
EOF
# The seeds and corpus take 3 s; then it mutates until -max_total_time from its start, or SIGUSR1.
cat > "$t/bin/cargo" <<'EOF'
#!/usr/bin/env bash
for a; do case $a in -max_total_time=*) max=${a#*=} ;; esac; done
stop=
trap 'stop=1' USR1
echo $$ > "$T_DIR/pid"
SECONDS=0
sleep 3
echo '#100	INITED cov: 1'
while [ -z "$stop" ] && [ "$SECONDS" -lt "$max" ]; do sleep 0.1; done
echo $((SECONDS - 3)) > "$T_DIR/mutated"
echo 'stat::number_of_executed_units: 250'
EOF
cat > "$t/bin/pidof" <<'EOF'
#!/bin/sh
cat "$T_DIR/pid"
EOF
chmod +x "$t/bin/"*

step 'docker create --name fuzz' > "$t/fuzz.sh"
step 'INITED not reached' > "$t/report.sh"
[ -s "$t/fuzz.sh" ] && [ -s "$t/report.sh" ] || fail 'a step of fuzz.yml was not found'
cd "$t"
export T_DIR="$t" PATH="$t/bin:$PATH" MAX_TOTAL_TIME=3 T=probe GITHUB_STEP_SUMMARY="$t/summary"
bash -eo pipefail fuzz.sh > out.txt || fail 'the fuzz step failed'
m=$(cat mutated)
[ "$m" -ge 2 ] && [ "$m" -le 5 ] || fail "mutated for $m s after the seeds and corpus, want MAX_TOTAL_TIME (3 s)"
bash -eo pipefail report.sh > /dev/null
grep -q 'at run 100; then 150 mutation runs' summary || fail "report: $(cat summary)"
echo ok
