# Status

What is done and what is next. Last update: 2026-12-11. Open items are GitHub issues labelled `pending`.

## Done

Published on the Hub as [`NoeFlandre/GeoReSeT-Corpus-Assessment`](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus-Assessment), tag **v2.0** (version 0 of the preprint, tagged once reviewed):

- **EUNIS, corpus sentences:** the `yes` and `no` pools of both labelling rounds (LFM2.5 and Gemma), the translated pool and its matched English pool, scored on corpus v2.2 (`2d89d7c`; the two first LFM pools on earlier revisions, named per folder).
- **WorldCover, corpus sentences:** the same eight pools.
- **Photo captions:** both captioners (LFM3-VL-2B and Gemma 4 E4B-it) on the same photos, for EUNIS and for WorldCover, pinned to the photo dataset at `f5e6790`, with scores per SigLIP2 landscape-score bin.
- **Methods:** the LLM, the nearest-neighbour vote with held-out regions, and the per-place nearest neighbours, each with a one-word baseline and 95% bootstrap intervals; tables per source, per gold class and per source language.
- **Location-only baseline:** the nearest neighbours of every pool searched again by place, the text never read, with the paired gap to the text in each folder's `location/` and `location_places/` and location only beside the text in the root card's main chart ([evaluation](evaluation.md#location-only)).
- **Noise-filter audit:** nine filters on the eight sentence pools, rescored and searched again against matched controls ([evaluation](evaluation.md#noise-filter-audit)). No filter is applied; a fresh 100,000-sentence run would be needed to confirm any.
- **v1.2 to v1.4:** one config per kind of table, each row tagged with its folder and inputs; every table and
  figure introduced and captioned; the Results name the corpus and photo releases they score.
- **v2.0:** one naming across the GeoReSeT datasets ([#273](https://github.com/NoeFlandre/GeoReSeT/issues/273)):
  folders name models by alias (`lfm25`, `gemma4`, `lfm3_vl`), snake_case configs and figures, the answering model
  named once (`model`, `model_revision`), a root `CITATION.cff` and a STAC Collection.
- **Card:** a short root card (two result charts and takeaways computed from the scores, no tables of numbers) and one short card per folder. The root card's text is edited by hand on the Hub; `refresh-card` redraws its charts, the results table and the folder cards from the published files, as a Hub pull request.

## Next

Version 0 of the preprint uses this release: new work waits until after the preprint. Issues labelled `post-v0`
list what comes next, each with its plan.

## Design decisions

- Photo evaluation uses LLM captions only, never image embeddings. Its sample is a seeded round-robin over H3 cells, 100,000 photos.
- WorldCover has its own prompt, `worldcover-zero-shot-v1`, which mirrors the corpus prompt `zero-shot-v2`.
- The corpus and photo revisions are pinned in `settings.py`; each pool records the revision it was scored on.
