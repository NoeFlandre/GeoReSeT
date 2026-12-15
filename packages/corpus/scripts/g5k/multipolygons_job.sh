#!/usr/bin/env bash
# CPU job: rewrite polygons/shapes as MultiPolygons in row groups the Hub viewer reads, into a new Hub pull
# request whose number it prints (issue #397). The node needs about 6 GB free in /tmp.
set -euo pipefail
source "$(dirname "$0")/env.sh"
df -h /tmp | tail -1
pampa-corpus multipolygons --work "$WORK/multipolygons"
