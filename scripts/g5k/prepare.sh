#!/usr/bin/env bash
# OAR CPU job on the home site, run once (rerun after a model change):
#   oarsub -q abaca -p gpu_count=0 -l core=16,walltime=4:00 -n gr-prep \
#     -O gr-eval/logs/%jobid%.out -E gr-eval/logs/%jobid%.err "bash gr-eval/code/scripts/g5k/prepare.sh [llm]"
# Builds the pool, the sentence order and the legend of one labelling round
# (ROUND, default: the default round) under GR_ROOT, from the image. With `llm`, it
# also downloads the model and copies it, the order and the legend to every site, for
# the LLM workers. Done steps are skipped.
# The model lives once in ~/gr-eval; other roots link to it.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

# A pool root other than gr-eval shares its code and model by link.
if [ "$ROOT" != "$HOME/gr-eval" ]; then
  mkdir -p "$HOME/gr-eval/model" "$ROOT"
  for d in code model; do [ -e "$ROOT/$d" ] || ln -s "$HOME/gr-eval/$d" "$ROOT/$d"; done
fi

B="/tmp/gr-prep-$OAR_JOB_ID"
mkdir -p "$B"
trap 'rm -rf "$B"' EXIT
export HF_HOME="$B/hf" HF_TOKEN="$(cat ~/.hf_token)" HF_XET_HIGH_PERFORMANCE=1
start_image

setting() {
  in_image python -c "from georeset_corpus_assessment import settings; print(settings.$1)"
}

# 1. Pool, sentence order and legend of the round, under this root.
ROUND="${ROUND:-$(setting DEFAULT_ROUND)}"
if [ ! -s "$ROOT/pool.parquet" ]; then
  georeset-assess prepare --root "$ROOT" --round "$ROUND"
fi
[ "${1:-}" = llm ] || { echo "prepared: pool of round $ROUND, order"; exit 0; }

# 2. LLM runs only: the model in the shared folder, then copied to every site.
MODEL_ID="$(setting MODEL_ID)"
MODEL_REV="$(setting MODEL_REVISION)"
MODEL_PRINT="$MODEL_ID@$MODEL_REV"
if [ "$(cat "$HOME/gr-eval/model/READY" 2>/dev/null)" != "$MODEL_PRINT" ]; then
  rm -rf "$HOME/gr-eval/model"
  in_image hf download "$MODEL_ID" --revision "$MODEL_REV" --local-dir "$HOME/gr-eval/model" \
    --exclude "assets/*" --exclude ".eval_results/*" > /dev/null
  rm -rf "$HOME/gr-eval/model/.cache"
  echo "$MODEL_PRINT" > "$HOME/gr-eval/model/READY"
fi
# Copy the shared model to every other site, and this root's
# order and legend next to the site's root. An unreachable site is reported, not fatal.
copy_to() {
  local site="$1.grid5000.fr" name
  name="$(basename "$ROOT")"
  rsync -a --delete -e "ssh -o ConnectTimeout=20" "$HOME/gr-eval/model/" "$site:gr-eval/model/" \
    && rsync -a -e "ssh -o ConnectTimeout=20" "$ROOT/order.parquet" "$ROOT/legend.parquet" "$site:$name/" \
    && ssh -o ConnectTimeout=20 "$site" "mkdir -p $name/queue $name/outbox $name/logs $name/results && cd $name && for d in code model; do [ -e \$d ] || ln -s ../gr-eval/\$d \$d; done" \
    && echo "copied to $1" || echo "NOT copied to $1"
}
for site in $SITES; do
  [ "$site" = "$HOME_SITE" ] || copy_to "$site" &
done
wait
echo "prepared: pool of round $ROUND, order, model $MODEL_PRINT"
