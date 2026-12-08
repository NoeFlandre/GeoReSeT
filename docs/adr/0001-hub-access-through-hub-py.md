# 0001. All Hub downloads go through `georeset_corpus_assessment.hub`

Status: Accepted (2026-12-08)

## Context

The Hub allows 12,000 resolver requests per 5 minutes for the whole account, shared by every job of the three
GeoReSeT repositories. Hundreds of GPU workers start at once on Grid'5000: if each one reads files one by one,
the account is rate limited (HTTP 429) and every job stalls.

## Decision

- Only `src/georeset_corpus_assessment/hub.py` imports `hf_hub_download`, `snapshot_download` and
  `HfFileSystem`. Ruff's `banned-api` rule (`TID251`) fails any other import.
- `hub.py` backs off on 429 (and on server errors for downloads from other servers). Many files come in one
  `snapshot`, never in a loop of single downloads.
- Source datasets are pinned to a revision in `settings.py`.
- Import contracts keep scoring, cards and figures free of Hub calls: they are computed from local files.

## Consequences

- The retry policy changes in one place, and tests replace one module.
- `hub.py` keeps its own copy of the back-off rather than importing `tools/abaca.py`: jobs run the package from
  `code/src` alone. See [Tech debt](../tech-debt.md).
