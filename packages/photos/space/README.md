---
title: GeoReSeT Photos Explorer
emoji: 🌍
colorFrom: yellow
colorTo: pink
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
license: mit
short_description: Geotagged photos of the Earth, on a map, by text and caption
datasets:
  - NoeFlandre/GeoReSeT-geotagged-photos
  - NoeFlandre/GeoReSeT-Corpus-Assessment
models:
  - microsoft/harrier-oss-v1-0.6b
tags:
  - geospatial
  - image-captioning
  - semantic-search
  - maps
---

# GeoReSeT photos explorer

Explore [GeoReSeT geotagged photos](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-geotagged-photos):
about 6.8 million openly licensed outdoor photos from Flickr, Mapillary, iNaturalist, Wikimedia Commons and four
camera-trap collections. Two vision-language models, Gemma 4 E4B and LFM3-VL 2B, described each photo in a
paragraph. The map counts every photo; search and the photos listed use a sample of about 462,000, one per
platform in each place the map shows, at every Detail size.

- **Places.** Click the map to see the photos taken nearest to a point, or press *Surprise me*.
- **Search.** Describe a landscape in a few words. The photos whose captions say the most similar thing come up,
  in pink on the map. Pick which model's captions to search.
- **Compare captions.** Read the two captions of a photo side by side, with their length and how much they agree.
  Jump to the photos where the two models agree least, or most.
- **PCA.** Colour each place by the first three principal components of its photos' mean caption vector: similar
  colours, similar photos. It is computed for the platforms you keep, at every zoom.
- **Detail.** The size of the hexagons follows the zoom, or pick one under *Detail* to keep it.

## How it works

The map's counts and each place's mean caption embedding, per [H3](https://h3geo.org) cell and platform, cover
every openly licensed photo of one pinned revision of the dataset. The sample keeps, in each cell the map shows (5
photos or more) at every Detail size, the photo of each platform with the smallest SHA-256 of its platform and id,
so the draw needs no seed and every cell's panel has photos, whatever the platform filter. Each photo of the sample comes with a WebP thumbnail (at most 384 px), both captions, the embeddings of both
captions and its landscape score.
The sample (about 14 GB, most of it thumbnails and per-place mean embeddings) is in the [`explorer/`](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-geotagged-photos/tree/main/explorer) folder of the photo dataset, which the Space downloads at startup. The sample is built on [Grid'5000](https://www.grid5000.fr) by `python -m georeset_photos explorer` in the
[code repository](https://github.com/NoeFlandre/GeoReSeT/tree/main/packages/photos);
`python -m georeset_photos explorer publish --revision <commit> --code-only` sends only this code, without the sample.

A search embeds the query with [microsoft/harrier-oss-v1-0.6b](https://huggingface.co/microsoft/harrier-oss-v1-0.6b),
behind the same instruction as the captions (`Identify the land use or land cover described`), on ZeroGPU. The
photos are ranked by the cosine similarity of their caption embeddings to the query. The agreement of two captions is
the cosine similarity of their embeddings.

How well these captions describe land use is measured in
[GeoReSeT-Corpus-Assessment](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus-Assessment).

## Licenses and credits

Every photo keeps its own license, shown under it, with a link to its page at the source, which names its author
(Flickr, iNaturalist, Wikimedia Commons). Wikimedia authors come from the attribution file of
[Google Landmarks v2](https://github.com/cvdfoundation/google-landmark). Only openly licensed photos are shown:
Creative Commons licenses, CC0, the Public Domain Mark, Flickr Commons ("no known copyright restrictions") and
CDLA Permissive. Photos marked "All Rights Reserved" are left out.

Street-level imagery © [Mapillary](https://www.mapillary.com) contributors, CC BY-SA 4.0. Camera-trap photos:
[Snapshot USA](https://www.snapshot-usa.org), [iWildCam](https://github.com/visipedia/iwildcam_comp) (Wildlife
Conservation Society, CDLA Permissive), [Wildlife Insights](https://www.wildlifeinsights.org) and
[WildObs](https://wildobs.org.au). Basemap © [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors ©
[CARTO](https://carto.com/attributions).

The captions are written by machines and nobody checked them: they can be wrong. Some coordinates are wrong, as in
the sources. To have a photo removed, open a discussion on this Space.

## Run it locally

```bash
uv sync --group gpu
EXPLORER_DATA=/path/to/sample uv run python app.py
```

The sample folder holds `photos.parquet`, `thumbs.parquet`, `vectors-gemma4.npy`, `vectors-lfm3_vl.npy`,
`counts.parquet`, `means.parquet` and `meta.json`. Without a GPU the encoder runs on the CPU.

| path | what |
|---|---|
| `app.py` | the Space: downloads the sample, loads the query encoder, serves the page |
| `photos_explorer/catalog.py` | the photos, thumbnails and caption embeddings of the sample |
| `photos_explorer/corpus.py` | what the map and the panels ask: cells, counts, PCA colours, searches, places alike |
| `photos_explorer/search.py` | the query encoder and the ranking |
| `photos_explorer/encoder.py` | the ZeroGPU encoder with its CPU fallback |
| `photos_explorer/views.py` | the HTML of the photo panels, escaped |
| `photos_explorer/ui.py` | the Gradio layout and events, and what each action shows |
| `photos_explorer/assets/map.js`, `assets/style.css` | the dark map (MapLibre and deck.gl) and the look shared with the GeoReSeT corpus explorer |

`make check` runs ruff, ty, the tests with 100% branch coverage and the CRAP score. A test keeps
`requirements.txt`, which the Space installs, in step with `pyproject.toml`.

## Citation

See [`CITATION.cff`](https://github.com/NoeFlandre/GeoReSeT/blob/main/packages/photos/CITATION.cff) in the code
repository.
