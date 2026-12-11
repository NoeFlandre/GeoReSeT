# GeoReSeT Corpus

Code that builds and publishes [`NoeFlandre/GeoReSeT-Corpus`](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus):
multilingual sentences tied to OpenStreetMap polygons, each labelled for land-use / land-cover relevance.

It merges three source datasets, mirrored in the corpus's own `sources/` folder with the per-source labels they
were first built from, into one clean, sentence-level dataset:

| Folder | Text |
|---|---|
| `sources/website/` | websites tagged on polygons |
| `sources/description/` | OSM `description*` tags |
| `sources/wiki/` | Wikipedia and Wikivoyage articles |

Start with the [status](status.md) page for what is done and what is next. The [pipeline](pipeline.md) page describes each stage.
