#!/usr/bin/env bash
# CPU job: set `wrong_language` in translation_flags again with GlotLID v3 for every NLLB translation of the
# release on main, and open a pull request of the dataset with the data files whose flags changed (#248).
# One GlotLID v3 (1.7 GB) per worker: WORKERS (default: a quarter of the cores) times 2 GB of RAM.
# Usage: translate_recheck_job.sh
set -euo pipefail
source "$(dirname "$0")/env.sh"
pampa-corpus translate-recheck --scratch "$WORK/scratch" --workers "${WORKERS:-$(( $(nproc) / 4 ))}"
