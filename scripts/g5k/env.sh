# Sourced by the job scripts: `georeset` runs from the image CI built for this checkout's commit
# (scripts/g5k/image.sh), so a job installs nothing. Everything it writes lives in node-local
# /tmp/georeset-<job id> and is deleted when the job ends. The Hugging Face token is read from $HOME.
# A label job sets IMAGE_FLAVOUR=label first, for the SGLang image.
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORK="/tmp/georeset-${OAR_JOB_ID:-$$}"
mkdir -p "$WORK"
trap 'rm -rf "$WORK"' EXIT
export HF_HOME="$WORK/hf" XDG_CACHE_HOME="$WORK/xdg"
TOKEN_FILE="$HOME/.hf_token"  # mode 600, as the tutorial says; else the Hub cache
[ -r "$TOKEN_FILE" ] || TOKEN_FILE="$HOME/.cache/huggingface/token"
export HF_TOKEN="$(cat "$TOKEN_FILE")"
IMAGE_REPO=cr.hf.co/noeflandre/georeset-corpus CODE="$SRC"
source "$SRC/scripts/g5k/image.sh"
georeset() { in_image georeset "$@"; }
echo "node: $(hostname)  job: ${OAR_JOB_ID:-none}  code: $(git -C "$SRC" rev-parse --short HEAD)  start: $(date)"
