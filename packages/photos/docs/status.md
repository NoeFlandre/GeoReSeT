# Status

What is done and what is next. Last update: 2026-12-15. Open items are the [open issues](https://github.com/NoeFlandre/GeoReSeT/issues).

## Done

Published on the Hub as [`NoeFlandre/GeoReSeT-geotagged-photos`](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-geotagged-photos), version **v4.1.2** (reviewed and locked by Noé on 2026-12-12 at v4.1; latest Hub tag v4.1.1, v4.1.2 to be tagged; history squashed on 2026-12-08, so tags `v1.0` and `v1.1` are gone):

- **Photos:** recovered from eight platforms, at most 1,000 per H3 cell, stored as Parquet shards under 50 MB, with an index of every photo of the source table.
- **Licenses:** the images of the 2,128,220 photos whose license does not allow sharing them ("All Rights Reserved", "Do not reuse", none) are in the private dataset `NoeFlandre/GeoReSeT-geotagged-photos-private`. Their public rows keep everything but `image` ([ADR 0005](adr/0005-closed-licence-images-are-private.md)).
- **Per photo:** a SigLIP2 image embedding, a landscape score, two captions (Gemma 4 E4B-it and LFM3-VL-2B) and the Harrier embedding of each caption.
- **Layout:** shard files renumbered and index parts as `part-00000` to `part-00059`; the photo flags (360, location, caption similarity) under `flags/`; small tables packed into files of up to 40 MB with a `shard` column (repository: 26,494 files on 2026-12-11, down from 167,008).
- **v2.1 to v3.1:** every table and figure captioned, a takedown contact and a changelog; a STAC Collection
  (`stac/collection.json`); iNaturalist read like the other platforms (only its landscape subset in `index`,
  `embeddings` and `scores`); a "Considerations for using the data" section.
- **v4.0:** one naming with the other GeoReSeT datasets ([#273](https://github.com/NoeFlandre/GeoReSeT/issues/273)):
  the vector column is `vector`, caption folders and configs use the model aliases (`gemma4`, `lfm3_vl`), the vector
  and score files name their model, revision and code commit in their footer, and a root `CITATION.cff`; the photo
  data are unchanged.
- **v4.1:** columns `cluster_id`, `scene_id`, `origin` and `url_expires` removed, `country` and `continent` from
  the coordinates for every platform, public `url` links, `data/` with one row per stored photo, `scores/` one file
  per platform, `assets/` one folder per kind of figure.
- **v4.1.1:** landscape score mosaics with a public-facing header and band labels in powers of ten.
- **v4.1.2:** every map at H3 resolution 5, in the shared GeoReSeT map style.
- **Card:** maps and caption PCA at H3 resolution 5, caption configs named after their models.
- **Explorer:** the [GeoReSeT Photos Explorer](https://huggingface.co/spaces/NoeFlandre/GeoReSeT-Photos-Explorer) Space and its data repository, with a card.
- **Code:** package `georeset_photos`; `make check` green with 100% coverage and CRAP at most 5.

## Next

Version 0 of the preprint uses this release: new work waits until after the preprint. Issues labelled `post-v0`
list what comes next, each with its plan.
