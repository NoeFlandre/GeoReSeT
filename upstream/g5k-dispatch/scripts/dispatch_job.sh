#!/usr/bin/env bash
# One-hour CPU job running the dispatcher, then resubmitting itself until the project is done.
#   oarsub -n dispatch -p 'gpu_count=0' -l nodes=1,walltime=1:00 "bash ~/src/g5k-dispatch/scripts/dispatch_job.sh CONFIG"
# Everything it installs lives in node-local /tmp and is deleted when it ends. The project's ``pending``
# command may keep its own files in $DISPATCH_SCRATCH and use uv as $DISPATCH_UV.
set -uo pipefail
CONFIG="${1:?config file}"
SRC="$(cd "$(dirname "$0")/.." && pwd)"
LOG="$HOME/jobs/dispatch-$(basename "$CONFIG" .yaml).log"
export DISPATCH_SCRATCH="/tmp/g5k-dispatch-${OAR_JOB_ID:-$$}"
trap 'rm -rf "$DISPATCH_SCRATCH"' EXIT
mkdir -p "$HOME/jobs" "$DISPATCH_SCRATCH"
export UV_CACHE_DIR="$DISPATCH_SCRATCH/uv-cache" UV_PROJECT_ENVIRONMENT="$DISPATCH_SCRATCH/venv"
python3 -m venv "$DISPATCH_SCRATCH/uv" && "$DISPATCH_SCRATCH/uv/bin/pip" install --quiet uv
export DISPATCH_UV="$DISPATCH_SCRATCH/uv/bin/uv"
echo "node: $(hostname)  start: $(date)" >> "$LOG"
timeout 3000 "$DISPATCH_UV" run --project "$SRC" --frozen --no-dev g5k-dispatch run "$CONFIG" >> "$LOG" 2>&1
status=$?
echo "dispatcher stopped ($status): $(date)" >> "$LOG"
if [ "$status" -eq 0 ]; then
  echo "nothing pending; not resubmitting" >> "$LOG"
  exit 0
fi
# oarsub exists only on the frontends: submit through the site's frontend.
SITE="$(hostname -f | cut -d. -f2)"
for try in $(seq 1 15); do
  out=$(ssh -o BatchMode=yes -o ConnectTimeout=20 "$SITE" "oarsub -n dispatch -p 'gpu_count=0' -l nodes=1,walltime=1:00 -O '$HOME/jobs/dispatch.%jobid%.out' -E '$HOME/jobs/dispatch.%jobid%.err' 'bash $SRC/scripts/dispatch_job.sh $CONFIG'" 2>&1)
  if echo "$out" | grep -q OAR_JOB_ID; then
    echo "resubmitted: $(echo "$out" | grep OAR_JOB_ID)" >> "$LOG"
    exit 0
  fi
  sleep 30
done
echo "resubmit gave up" >> "$LOG"
