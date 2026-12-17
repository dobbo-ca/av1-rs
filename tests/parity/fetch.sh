#!/bin/sh
# fetch.sh <corpus.txt> <dir>: download every file of corpus.txt into <dir>/<local name> once, at
# most 20 MB/s, and check it against its pinned hash: `sha1` (sha1sum, libaom's test-data.sha1),
# `blob` (git hash-object, the blob id at the pinned commit of the source repo), `sha256`
# (sha256sum) or `md5` (md5sum, for a source that publishes MD5 only). A line may have a fifth
# field and more, the licence (enc-corpus.txt: the licence and the page that states it), which
# this script ignores. A file with its stamp (<file>.ok,
# written after the hash matched) is hashed again, since a restored cache can be stale or cut
# short, and downloaded again only when the hash differs, so a second run downloads nothing.
# Run it inside the BuildKit cache mount id=av1-rs-data, sharing=locked, or on a restored
# Actions cache with no network (a missing or wrong file then fails).
set -eu
[ $# -eq 2 ] || { echo "usage: fetch.sh <corpus.txt> <dir>" >&2; exit 2; }
list=$1 dir=$2
# hash <kind> <file>: the hash of <file> of that kind.
hash() {
  case $1 in
    sha1) sha1sum "$2" | cut -d' ' -f1 ;;
    sha256) sha256sum "$2" | cut -d' ' -f1 ;;
    md5) md5sum "$2" | cut -d' ' -f1 ;;
    blob) git hash-object "$2" ;;
  esac
}
grep -v '^#' "$list" | while read -r kind sum url name licence; do
  [ -n "$name" ] || continue
  case $kind in
    sha1 | sha256 | md5 | blob) ;;
    *) echo "$name: unknown hash kind $kind" >&2; exit 1 ;;
  esac
  f=$dir/$name
  [ -f "$f.ok" ] && [ -f "$f" ] && [ "$(hash "$kind" "$f")" = "$sum" ] && continue
  mkdir -p "$(dirname "$f")"
  rm -f "$f.ok"
  # A host can answer 200 with another body for a while (a rate limit or bot check page), so a
  # wrong hash is tried again, 3 times in all, before it fails.
  for try in 1 2 3; do
    curl -fsSL --retry 3 --limit-rate 20M -A 'av1-rs-ci/1.0 (+https://github.com/dobbo-ca/av1-rs; test corpus fetch)' -o "$f.part" "$url"
    have=$(hash "$kind" "$f.part")
    [ "$have" = "$sum" ] && break
    echo "$name: hash $have, want $sum (try $try of 3)" >&2
    rm -f "$f.part"
    [ "$try" = 3 ] && exit 1
    sleep $((try * 20))
  done
  mv "$f.part" "$f"
  touch "$f.ok"
done
echo "av1-rs-data: $(find "$dir" -type f ! -name '*.ok' | wc -l) files, $(du -sh "$dir" | cut -f1) in $dir"
