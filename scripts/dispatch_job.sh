#!/usr/bin/env bash
# One-hour CPU job running the dispatcher, then resubmitting itself until the project is done.
#   oarsub -n dispatch -p 'gpu_count=0' -l nodes=1,walltime=1:00 "bash ~/src/g5k-dispatch/scripts/dispatch_job.sh CONFIG"
set -uo pipefail
CONFIG="${1:?config file}"
SRC="$(cd "$(dirname "$0")/.." && pwd)"
LOG="$HOME/jobs/dispatch-$(basename "$CONFIG" .yaml).log"
export UV_CACHE_DIR="/tmp/uv-cache-${USER}" UV_PROJECT_ENVIRONMENT="/tmp/g5k-dispatch-venv-${USER}"
UV="${UV:-$HOME/.local/bin/uv}"
mkdir -p "$HOME/jobs"
echo "node: $(hostname)  start: $(date)" >> "$LOG"
timeout 3300 "$UV" run --project "$SRC" --frozen --no-dev g5k-dispatch run "$CONFIG" >> "$LOG" 2>&1
status=$?
echo "dispatcher stopped ($status): $(date)" >> "$LOG"
if [ "$status" -eq 0 ]; then
  echo "nothing pending; not resubmitting" >> "$LOG"
  exit 0
fi
for try in $(seq 1 15); do
  out=$(oarsub -n dispatch -p 'gpu_count=0' -l nodes=1,walltime=1:00 "bash $SRC/scripts/dispatch_job.sh $CONFIG" 2>&1)
  if echo "$out" | grep -q OAR_JOB_ID; then
    echo "resubmitted: $(echo "$out" | grep OAR_JOB_ID)" >> "$LOG"
    exit 0
  fi
  sleep 30
done
echo "resubmit gave up" >> "$LOG"
