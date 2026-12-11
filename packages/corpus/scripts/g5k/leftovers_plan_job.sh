#!/usr/bin/env bash
# GPU job (SaT on the GPU), before the leftover shards: make v4.0's new rows, the edits and the texts to label,
# and stage them in the repair's pull request (georeset leftovers-plan).
# Usage: PR=<staging pull request> leftovers_plan_job.sh
set -euo pipefail
source "$(dirname "$0")/env.sh"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
georeset leftovers-plan --pr "${PR:?}" --scratch "$WORK/scratch"
