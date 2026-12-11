# Upstream repositories

The repositories whose code produced parts of the GeoReSeT datasets before the four packages took over. Each one
is here as it ran, with its full history (every commit SHA a card, a manifest or a `code_commit` column names
resolves in this repository). They are frozen: no CI runs them, their links are left as they were, and a change
belongs in a package instead. Where a stage must run again, it is rewritten as tested package code; for example,
`georeset extract` in [`packages/corpus`](../packages/corpus) reproduces the polygon selection of the three
`osm-polygon-*` repositories.

| Directory | What it produced | Used by |
|---|---|---|
| [`osm-polygon-description-tag`](osm-polygon-description-tag) | the polygons with a `description` tag, and their texts | Corpus `sources/description/` |
| [`osm-polygon-website-tag`](osm-polygon-website-tag) | the polygons with a website, and their web pages (Trafilatura) | Corpus `sources/website/` |
| [`osm-polygon-wikidata-only`](osm-polygon-wikidata-only) | the polygons with a Wikidata or Wikipedia tag, and their Wikipedia and Wikivoyage articles (V2) | Corpus `sources/wiki/` |
| [`filter-osm-datasets-llms-landuse`](filter-osm-datasets-llms-landuse) | the first land-use labels of the three sources (the `-landuse` datasets) | Corpus `sources/*/labels/` |
| [`benchmark-llms-landuse-relevance`](benchmark-llms-landuse-relevance) | the relevance benchmark that chose the labelling model, prompt and parser | Corpus `benchmarks/relevance/` |
| [`landuse-sentence-relevance-golden-human-set`](landuse-sentence-relevance-golden-human-set) | the 300 human-labelled sentences of the benchmark | Corpus `benchmarks/relevance/items.parquet` |
| [`llms-xx-to-en-translation`](llms-xx-to-en-translation) | the translation benchmark and its checks | Corpus `benchmarks/translation/`, `georeset/translate/checks.py` |
| [`g5k-dispatch`](g5k-dispatch) | the Grid'5000 GPU dispatcher of the translation and English-embedding jobs | Corpus `configs/translate.yaml`, `configs/embed.yaml` |
| [`GeoReSeT-Corpus-Eval`](GeoReSeT-Corpus-Eval) | the first polygon labelling of the Assessment | Assessment `labelling.py` (ported from `0f8d706`) |
| [`inat-landscape-filtering`](inat-landscape-filtering) | the iNaturalist landscape selection ([dataset](https://huggingface.co/datasets/NoeFlandre/inat-landscape-filtering)) | Photos `landscape.py` |

The same histories are kept as git bundles in the Corpus dataset, under
[`provenance/code/`](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus/tree/main/provenance/code).
