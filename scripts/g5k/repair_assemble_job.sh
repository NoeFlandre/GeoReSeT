#!/usr/bin/env bash
# CPU job, after repair_residual_job.sh: merge the staged repair into the release and open its pull request
# on the Hub (georeset repair-assemble). The node needs about 40 GB free in /tmp.
# Usage: PR=<staging pull request> repair_assemble_job.sh
set -euo pipefail
source "$(dirname "$0")/env.sh"
df -h /tmp | tail -1
georeset repair-assemble --staging "${PR:?}" --scratch "$WORK/scratch"
