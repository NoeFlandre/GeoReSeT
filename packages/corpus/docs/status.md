# Status

What is done and what is next. Last update: 2026-12-08. Open items are GitHub issues labelled `pending`.

## Done

Published on the Hub as [`NoeFlandre/GeoReSeT-Corpus`](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus):

- **v2.2:** relevance labels from two rounds, LFM2.5 (31.9M sentences labelled yes) and Gemma (34.7M yes; 4.65M rows failed and stay out of the yes pool).
- **v2.3:** vectors in top-level folders keyed by text: `embeddings/` by `text_sha256`, `embeddings_en/` by `text_en_sha256`.
- **v2.4:** vectors for the about 18M relevant texts that had none.
- **v2.5:** principal-component maps rebuilt on the text-keyed vectors, at H3 resolution 4.
- **v2.6:** layout pass: `embeddings`, `embeddings_en`, `unlabelled` and each round's `raw/` resharded to `train-NNNNN-of-MMMMM` files of 300 MB (vectors, `unlabelled`) or 1 GB (`raw/`); config `polygons` renamed `shapes`.
- **v3.0:** one config per kind of table (`sentences`, `unlabelled`, `labels_<model>`, `shapes`, `eunis`, `embeddings`, `embeddings_en`); the 99 source and language configs removed, since `language` and `source` are columns and folders.
- **Card:** both labelling rounds side by side, the explorer Space linked, the pipeline drawing, languages counted by ISO code.
- **Explorer:** the [GeoReSeT Corpus Explorer](https://huggingface.co/spaces/NoeFlandre/GeoReSeT-Corpus-Explorer) Space and its data repository.

## Next, in order

1. Drop translation vectors flagged as outliers or wrong language from `embeddings_en`, then rebuild the PCA inputs ([#5](https://github.com/NoeFlandre/GeoReSeT-Corpus/issues/5)).
2. Remove `embed_missing`, `translation_drop` and their job scripts once #5 has run ([#10](https://github.com/NoeFlandre/GeoReSeT-Corpus/issues/10)).

Not planned: retrying Gemma's 4,652,060 failed rows. Nearly all are unclosed thinking that stopped on its own, so a larger token budget would not recover them ([#8](https://github.com/NoeFlandre/GeoReSeT-Corpus/issues/8)).
