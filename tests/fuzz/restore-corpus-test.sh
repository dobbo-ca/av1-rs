#!/bin/sh
# Test of restore-corpus.sh and its use in fuzz.yml, with a stub `gh` (needs jq, zip, unzip).
# Usage: sh tests/fuzz/restore-corpus-test.sh
set -eu
root=$(cd "$(dirname "$0")/../.." && pwd)
t=$(mktemp -d)
trap 'rm -rf "$t"' EXIT
fail() { echo "FAIL: $1" >&2; exit 1; }

# The workflow must restore from artifacts and keep them past the next weekly run.
yml=$root/.github/workflows/fuzz.yml
grep -q 'run: sh tests/fuzz/restore-corpus.sh ' "$yml" || fail 'fuzz.yml does not run restore-corpus.sh'
grep -q 'retention-days: 90' "$yml" || fail 'fuzz.yml does not keep the corpus artifact 90 days'

# gh api [--paginate] <path> [--jq <filter>]: lists $FIX/<name>.json, downloads $FIX/<id>.zip.
mkdir "$t/bin" "$t/fix"
cat > "$t/bin/gh" <<'EOF'
#!/bin/sh
[ "$2" != --paginate ] || shift
case $2 in
  */zip) id=${2%/zip}; cat "$FIX/${id##*/}.zip" ;;
  *) name=${2#*name=}; f=$FIX/${name%%&*}.json
     if [ -f "$f" ]; then jq -r "$4" "$f"; else echo '{"artifacts":[]}' | jq -r "$4"; fi ;;
esac
EOF
chmod +x "$t/bin/gh"

# art <id> <day> <branch> <head repository> <expired>
art() {
  printf '{"id":%s,"created_at":"2026-01-%sT00:00:00Z","expired":%s,"workflow_run":{"head_branch":"%s","head_repository_id":%s,"repository_id":1}}' \
    "$1" "$2" "$5" "$3" "$4"
  mkdir "$t/z$1" && echo "$1" > "$t/z$1/input$1" && (cd "$t/z$1" && zip -q "$t/fix/$1.zip" "input$1")
}
# The newest artifact that counts is 2: 3 is from a fork, 4 expired, 5 of another branch.
echo "{\"artifacts\":[$(art 5 05 other 1 false),$(art 4 04 main 1 true),$(art 3 03 main 2 false),$(art 2 02 main 1 false),$(art 1 01 main 1 false)]}" \
  > "$t/fix/corpus-probe.json"

# run <dir> <ref> <target> [prefix], in an empty directory, as a runner with an empty cache.
run() {
  d=$1 ref=$2; shift 2
  mkdir "$t/$d"
  (cd "$t/$d" && PATH="$t/bin:$PATH" FIX="$t/fix" GITHUB_REPOSITORY=o/r GITHUB_REF_NAME="$ref" \
    sh "$root/tests/fuzz/restore-corpus.sh" "$@" > out.txt)
}
run a main probe ''
[ "$(ls "$t/a/corpus/probe")" = input2 ] || fail 'main: not the newest artifact of this repository and main'
run b other probe ''
[ "$(ls "$t/b/corpus/probe")" = input5 ] || fail 'a branch run does not take its own newer artifact'
run c main probe arm64-
[ "$(ls "$t/c/corpus/probe")" = input2 ] || fail 'arm64 does not start from the x86_64 corpus'
echo "{\"artifacts\":[$(art 6 01 main 1 false)]}" > "$t/fix/corpus-arm64-probe.json"
run d main probe arm64-
[ "$(ls "$t/d/corpus/probe")" = input6 ] || fail 'arm64 does not prefer its own corpus'
run e main decode ''
[ ! -e "$t/e/corpus" ] || fail 'no artifact: expected no corpus'
grep -q '::warning' "$t/e/out.txt" || fail 'no artifact: expected a warning'
rm "$t/fix/2.zip"
! run f main probe '' 2> /dev/null || fail 'a failed download does not fail the step'
[ ! -e "$t/f/corpus" ] || fail 'a failed download left a corpus to upload'
echo ok
