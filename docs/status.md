# Status

What is done and what is next. Last update: 2026-12-08. Open items are GitHub issues labelled `pending`.

## Done

Published on the Hub as [`NoeFlandre/GeoReSeT-Corpus-Assessment`](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus-Assessment), tag **v1.1**:

- **EUNIS, corpus sentences:** the `yes` and `no` pools of both labelling rounds (LFM2.5 and Gemma), the translated pool and its matched English pool, scored on corpus v2.2 (`2d89d7c`; the two first LFM pools on earlier revisions, named per folder).
- **WorldCover, corpus sentences:** the same eight pools.
- **Photo captions:** both captioners (LFM3-VL-2B and Gemma 4 E4B-it) on the same photos, for EUNIS and for WorldCover, pinned to the photo dataset at `67fb36d`, with scores per SigLIP2 landscape-score bin.
- **Methods:** the LLM, the nearest-neighbour vote with held-out regions, and the per-place nearest neighbours, each with a one-word baseline and 95% bootstrap intervals; tables per source, per gold class and per source language.
- **Card:** a short root card (headline table, takeaways, everything else folded) and one card per folder, all rebuilt from the published files by `refresh-card`.

## Next

1. Noise-filter audit ([evaluation](evaluation.md#noise-filter-audit)): `ablate-filters`, then `ablate-knn` on each sentence root, then `ablation-card`.
1. Location-only baseline ([evaluation](evaluation.md#location-only)): `knn_geo.sh` on each run root, then `location-card`.
1. WorldCover `no` pool, Gemma: the nearest-neighbour test kept only 1,884 sentences (about 19,500 elsewhere); rerun it ([#8](https://github.com/NoeFlandre/GeoReSeT-Corpus-Assessment/issues/8)).
1. Photo ablations by SigLIP2 landscape score, and LFM against Gemma on one shared pool.

## Design decisions

- Photo evaluation uses LLM captions only, never image embeddings. Its sample is a seeded round-robin over H3 cells, 100,000 photos.
- WorldCover has its own prompt, `worldcover-zero-shot-v1`, which mirrors the corpus prompt `zero-shot-v2`.
- The corpus and photo revisions are pinned in `settings.py`; each pool records the revision it was scored on.
