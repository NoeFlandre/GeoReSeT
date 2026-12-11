#!/usr/bin/env bash
# g5k-dispatch's `pending` command: prints the work items.
set -euo pipefail
source "$(dirname "$0")/env.sh" > /dev/null
georeset "${1:-translate-pending}"
