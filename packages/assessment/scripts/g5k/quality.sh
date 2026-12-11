#!/usr/bin/env bash
# OAR CPU job of the text quality audit, on one abaca node with node-local downloads.
# Modes:
#   test              pytest only, for the red and green steps of a change
#   check             make check on a copy of the code (lint, types, tests at 100%, CRAP, docs)
#   score <dataset>   score one stratified sample: corpus, captions-gemma or captions-lfm
#   report            summary table and boxplots of every scores file in gr-quality/scores
#   card              put the summary table and boxplots into the live root card, in one commit
# Submit from a frontend, one job per mode, for example:
#   oarsub -q abaca -p gpu_count=0 -l core=8,walltime=3:00:00 -n gr-quality-corpus \
#     -O georeset-logs/GeoReSeT-Corpus-Assessment/%jobid%.out -E georeset-logs/GeoReSeT-Corpus-Assessment/%jobid%.err \
#     "bash gr-quality/code/scripts/g5k/quality.sh score corpus"
# The code is the checkout this script sits in (~/gr-quality/code, which only this workstream uses); the
# scores, report and logs go to GR_QUALITY (default ~/gr-quality).
set -euo pipefail
MODE="${1:?usage: quality.sh test | check | score <dataset> | report}"
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT="${GR_QUALITY:-$HOME/gr-quality}"
UV_VERSION=0.11.32
W="/tmp/gr-quality-${OAR_JOB_ID:-local}"
trap 'rm -rf "$W"' EXIT

mkdir -p "$W/bin"
curl -LsSf "https://astral.sh/uv/$UV_VERSION/install.sh" \
  | env UV_INSTALL_DIR="$W/bin" UV_NO_MODIFY_PATH=1 sh -s -- -q
export PATH="$W/bin:$PATH" UV_CACHE_DIR="$W/cache" UV_LINK_MODE=copy \
  UV_PYTHON_PREFERENCE=only-system UV_PYTHON=3.13 UV_PROJECT_ENVIRONMENT="$W/venv"
# fasttext-wheel 0.9.2 has no Python 3.13 wheel, and its sdist misses <cstdint> on GCC 13.
export CXXFLAGS="-include cstdint"
# Downloads stay on the node; the Hub token, when there is one: HF_TOKEN, else the file HF_TOKEN_PATH.
export HF_HOME="$W/hf" HF_XET_HIGH_PERFORMANCE=1
TOKEN_FILE="${HF_TOKEN_PATH:-$HOME/.hf_token}"
if [ -z "${HF_TOKEN:-}" ] && [ -f "$TOKEN_FILE" ]; then HF_TOKEN="$(cat "$TOKEN_FILE")"; export HF_TOKEN; fi

cp -r "$CODE" "$W/code"
cd "$W/code"
uv sync --frozen --extra quality --group dev -q

case "$MODE" in
  test)
    uv run --no-sync pytest -q
    ;;
  check)
    make check
    echo "ALL CHECKS PASSED"
    ;;
  score)
    DATASET="${2:?usage: quality.sh score corpus | captions-gemma | captions-lfm}"
    mkdir -p "$OUT/scores"
    uv run --no-sync georeset-assess quality score \
      --dataset "$DATASET" --out "$OUT/scores"
    ;;
  report)
    mkdir -p "$OUT/report"
    uv run --no-sync georeset-assess quality report \
      --scores "$OUT/scores" --out "$OUT/report"
    ;;
  card)
    uv run --no-sync georeset-assess quality card \
      --report "$OUT/report"
    ;;
  *)
    echo "unknown mode: $MODE" >&2
    exit 2
    ;;
esac
