#!/usr/bin/env bash
# changed-packages.sh FILE...: print, as a JSON list, the packages whose checks a change to FILE... must run.
# A file under packages/<name>/ runs <name>. A file under packages/common/ or outside packages/ (the workflows,
# the root Makefile) runs every package: they all depend on it.
set -euo pipefail
all=(assessment common corpus photos)
selected=()
for file in "$@"; do
  case "$file" in
    packages/common/*) selected=("${all[@]}"); break ;;
    packages/*/*) name="${file#packages/}"; selected+=("${name%%/*}") ;;
    *) selected=("${all[@]}"); break ;;
  esac
done
printf '%s\n' "${selected[@]}" | sort -u | sed '/^$/d' | jq -Rsc 'split("\n") | map(select(length > 0))'
