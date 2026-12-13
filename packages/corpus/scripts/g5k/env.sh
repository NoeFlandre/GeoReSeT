# shellcheck shell=bash
# Sourced by the job scripts: `georeset` runs from the image CI built for this checkout's commit
# (scripts/g5k/image.sh), so a job installs nothing. Everything it writes lives in node-local
# /tmp/georeset-<job id> and is deleted when the job ends. The Hub token comes from hub_token (image.sh):
# $HF_TOKEN, else the file $HF_TOKEN_PATH (default ~/.hf_token).
# A label job sets IMAGE_FLAVOUR=label first, for the SGLang image.
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORK="/tmp/georeset-${OAR_JOB_ID:-$$}"
# Temporary files go to the job's scratch too: the default /var/tmp is the node's small system partition,
# which a large job fills (two v4.0 assemblies died of it). Polars' streaming engine spills to
# POLARS_OOC_SPILL_DIR and ignores POLARS_TEMP_DIR, which its other temporary files use.
export TMPDIR="$WORK/tmp" POLARS_TEMP_DIR="$WORK/polars" POLARS_OOC_SPILL_DIR="$WORK/polars/spill"
mkdir -p "$WORK" "$TMPDIR" "$POLARS_TEMP_DIR" "$POLARS_OOC_SPILL_DIR"
trap 'rm -rf "$WORK"' EXIT
export HF_HOME="$WORK/hf" XDG_CACHE_HOME="$WORK/xdg" HF_XET_HIGH_PERFORMANCE=1  # faster Hub downloads (#155)
IMAGE_REPO=cr.hf.co/noeflandre/georeset-corpus CODE="$SRC" IMAGE_PATHS=". ../common"  # the image of the last commit that touched this package or common
# shellcheck source=image.sh
source "$SRC/scripts/g5k/image.sh"
HF_TOKEN="$(hub_token)"
export HF_TOKEN
export GEORESET_TRACKIO="${GEORESET_TRACKIO-NoeFlandre/GeoReSeT-trackio}"  # the GPU workers' progress; empty: none
georeset() { in_image georeset "$@"; }
echo "node: $(hostname)  job: ${OAR_JOB_ID:-none}  code: $(git -C "$SRC" rev-parse --short HEAD)  start: $(date)"
