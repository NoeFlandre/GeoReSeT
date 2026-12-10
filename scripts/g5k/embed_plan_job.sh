#!/usr/bin/env bash
# CPU job, once the pull request's rows are translated: queue the relevant texts with no vector in the bucket
# and record the vectors no text needs. The node needs about 120 GB free in /tmp (the two vector folders).
# Usage: PR=<pull request> embed_plan_job.sh
set -euo pipefail
source "$(dirname "$0")/env.sh"
df -h /tmp | tail -1
georeset embed-plan --pr "${PR:?}" --scratch "$WORK/scratch"
