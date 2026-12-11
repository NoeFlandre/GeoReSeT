#!/usr/bin/env bash
# CPU job (v5.0, issue #276), once texts/ is staged: build data/ and polygons/shapes/ from the 386 Geofabrik
# extracts (WORKERS at a time, each downloaded, SHA-256 checked, extracted and deleted) and texts/ of the
# pull request, keeping every sentence of the release; stage them in the pull request with a report
# (provenance/v5/rebuild.json). Nothing is uploaded if a row of the release loses its text or its places.
# A node needs about 150 GB free in /tmp and 128 GB of RAM.
# Usage: oarsub -q abaca -p "gpu_count=0" -l host=1,walltime=8:00 -O georeset-logs/GeoReSeT-Corpus/%jobid%.out -E georeset-logs/GeoReSeT-Corpus/%jobid%.err "PR=<n> WORKERS=16 scripts/g5k/rebuild_job.sh"
set -euo pipefail
source "$(dirname "$0")/env.sh"
georeset rebuild --pr "${PR:?}" --work "$WORK/rebuild" --workers "${WORKERS:-8}"
