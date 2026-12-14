#!/usr/bin/env bash
# CPU job (v5.1): tidy texts/ of the Corpus at REF (default v5.0) into one folder per source, and open one
# pull request that replaces it: the kept tables, texts/README.md and provenance/texts/tidy.json added, the
# sentence tables, the first labels and every other old file deleted. Nothing is opened if a table loses a
# key or changes a row. Reads about 15 GB once; a node needs about 40 GB free in /tmp and 32 GB of RAM.
# Usage: oarsub -q abaca -p "gpu_count=0" -l host=1,walltime=3:00 -O georeset-logs/GeoReSeT-Corpus/%jobid%.out -E georeset-logs/GeoReSeT-Corpus/%jobid%.err "REF=v5.0 scripts/g5k/texts_tidy_job.sh"
set -euo pipefail
source "$(dirname "$0")/env.sh"
georeset texts-tidy --ref "${REF:-v5.0}" --work "$WORK/texts"
rm -rf "$WORK/texts"
