#!/usr/bin/env bash
# shellcheck disable=SC2034  # every variable here is read by the scripts that source this file
# The Grid'5000 sites the evaluation runs on, shared by the laptop and job scripts.
# Sourced, never run.
SITES="nancy grenoble rennes sophia"
HOME_SITE=nancy
REMOTE_DIRS="gr-eval/code gr-eval/outbox gr-eval/queue georeset-logs/GeoReSeT-Corpus-Assessment"
