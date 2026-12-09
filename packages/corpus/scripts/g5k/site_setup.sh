#!/usr/bin/env bash
# Run on a Grid'5000 abaca frontend: stage what a site needs to embed the queue of ORIGIN (default nancy).
# The queue and model are copied into node-local /tmp, not the home (homes are nearly full); jobs run from the
# image of the checked-out commit (image.sh). The code is a clone of BRANCH. Writes nothing to the Hub.
#   ssh grenoble 'bash -s' < scripts/g5k/site_setup.sh
set -euo pipefail
ORIGIN="${ORIGIN:-nancy.grid5000.fr}"
BRANCH="${BRANCH:-main}"
REPO_URL="${REPO_URL:-https://github.com/NoeFlandre/GeoReSeT.git}"
SITE_TMP="/tmp/georeset-site"
REPO="${GEORESET_REPO:-$HOME/georeset-repo}"  # the clone this site runs
SRC="${GEORESET_SRC:-$HOME/georeset-src}"     # a link to its packages/corpus, the folder the job lines run from
mkdir -p "$SITE_TMP"
if [ -d "$REPO/.git" ]; then
  git -C "$REPO" fetch -q origin "$BRANCH"
  git -C "$REPO" checkout -q "$BRANCH"
  git -C "$REPO" reset -q --hard "origin/$BRANCH"
else
  git clone -q --branch "$BRANCH" "$REPO_URL" "$REPO"
fi
# An old checkout of GeoReSeT-Corpus holds only code: it is replaced by the link.
[ -L "$SRC" ] || { rm -rf "$SRC" && ln -s "$REPO/packages/corpus" "$SRC"; }
for part in model queue hold; do
  rsync -a --delete "$ORIGIN:georeset-embed/$part/" "$SITE_TMP/$part/"
done
echo "site ready: $(hostname -s), queue items $(ls "$SITE_TMP/queue/items" | wc -l)"
