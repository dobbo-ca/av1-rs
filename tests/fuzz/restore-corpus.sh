#!/bin/sh
# Restores corpus/<target> from the newest corpus artifact that an earlier run of this repository
# uploaded on this branch or main (fuzz.yml). Not the Actions cache: that evicts it between weekly
# runs. Usage: restore-corpus.sh <target> [arm64-]; an arm64 target with no artifact of its own
# takes the x86_64 one. Needs GH_TOKEN (actions: read), GITHUB_REPOSITORY and GITHUB_REF_NAME.
# A failed download fails the step, so a run never goes on silently without the corpus.
set -eu
target=$1
for name in "corpus-${2-}$target" "corpus-$target"; do
  # Artifacts of a fork's run are listed too: take this repository's only.
  list=$(gh api --paginate "repos/$GITHUB_REPOSITORY/actions/artifacts?name=$name&per_page=100" --jq '.artifacts[]
    | select((.expired | not) and .workflow_run.head_repository_id == .workflow_run.repository_id
      and (.workflow_run.head_branch == "main" or .workflow_run.head_branch == env.GITHUB_REF_NAME))
    | "\(.created_at) \(.id)"')
  [ -n "$list" ] || continue
  id=$(printf '%s\n' "$list" | sort | tail -n 1 | cut -d' ' -f2)
  tmp=$(mktemp -d)
  gh api "repos/$GITHUB_REPOSITORY/actions/artifacts/$id/zip" > "$tmp/corpus.zip"
  unzip -q "$tmp/corpus.zip" -d "$tmp/corpus"
  mkdir -p corpus
  mv "$tmp/corpus" "corpus/$target"
  echo "restored $name, artifact $id: $(find "corpus/$target" -type f | wc -l) inputs"
  exit 0
done
echo "::warning title=No corpus::no corpus artifact for $target; starting from the seeds"
