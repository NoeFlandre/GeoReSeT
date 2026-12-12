---
license:
- odbl
- cc-by-sa-4.0
- cc-by-4.0
- other
pretty_name: GeoReSeT Corpus Assessment
size_categories:
- 1M<n<10M
task_categories:
- text-classification
language:
- eng
tags:
- eunis
- habitat
- land-cover
- worldcover
- openstreetmap
- geospatial
---

# GeoReSeT Corpus Assessment: WorldCover land cover, photo captions: LFM3-VL-2B captions

How much does a photo's caption tell about the land cover under the photo, worldwide? A language model reads one caption and names the [ESA WorldCover 2021](https://esa-worldcover.org/en/data-access) classes it thinks the place has. The model, the prompt and the scoring are the WorldCover sentence eval's, so these numbers can be read beside the sentence runs.

![Map of the photos: one hexagon per sampling area, coloured by number of photos](assets/worldmap.png)

## Scoring

- **Truth:** the single WorldCover class of the map's pixel under the photo's coordinates. Nodata pixels are dropped.
- **Classes:** the eleven classes of the map, one level, no hierarchy.
- **F1** goes from 0 to 1, higher is better. **Micro F1** pools all answers. **Macro F1** scores each class on its own and averages them.
- **Baseline:** always answer the most common true class of the sample.
- **Intervals:** each score is followed by its 95% bootstrap interval in brackets (1,000 resamples of the texts with replacement, fixed seed). Two scores whose intervals overlap are not told apart.

## Photos

- **Source:** [NoeFlandre/GeoReSeT-geotagged-photos](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-geotagged-photos), revision `abcdef0`. Captions by [LFM3-VL-2B](https://huggingface.co/LiquidAI/LFM3-VL-2B).
- **Kept:** stored photos with both captions finished within the token budget and a classified pixel under them: 1,000 photos.
- **Sample:** each photo gets its H3 cell (resolution 5). Cells take turns, one photo from every cell, then a second from every cell, in a fixed random order (seed 42). The first 1,000 photos are kept.
- **Model:** `Qwen/Qwen3.5-9B`, revision `c202236`, bfloat16, prompt `worldcover-zero-shot-v1`.

## Results

| Level | Model micro F1 | Model macro F1 | Baseline micro F1 | Baseline macro F1 |
|---|---|---|---|---|
| 1 | 0.501 [0.467, 0.534] | 0.501 [0.467, 0.534] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |

**In short:** the model names fewer classes than the map shows (0.33 against 1.00 per photo). It beats the one-word baseline on micro F1 at no level and on macro F1 at no level. Macro F1 favours the model because the baseline never names a rare class.

## Files

One subfolder per method, each with its answers and scores, then the analyses and maps:

| File | What it holds |
|---|---|
| `README.md` | This card. |
| `summary.json` | The pool's record: its eval, texts, labeller or captioner, sizes and source revision. |
| `llm/predictions.parquet` | The language model's answer to every text, in sampling order. |
| `llm/metrics.parquet` | Its micro and macro F1 with 95% intervals, per sample size and level, and the baseline. |
| `assets/worldmap.png` | The sampled texts per H3 cell. |

*Table: one row per file of this folder, with what it holds.*
