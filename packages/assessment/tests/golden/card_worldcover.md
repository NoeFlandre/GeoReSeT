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

# GeoReSeT Corpus Assessment: WorldCover land cover, corpus sentences: Gemma 4 E4B-it, does not

How well does a language model name the land cover a sentence describes, worldwide? Each sentence is checked against [ESA WorldCover 2021](https://esa-worldcover.org/en/data-access), a 10 m land-cover map of the whole world with eleven classes. This eval is separate from the EUNIS one: it has its own prompt and its own sample.

![Map of the sentences: one hexagon per sampling area, coloured by number of sentences](assets/worldmap.png)

## Scoring

- **Truth:** every WorldCover class that covers at least 10% of the place's polygon.
- **Classes:** the eleven classes of the map, one level, no hierarchy.
- **F1** goes from 0 to 1, higher is better. **Micro F1** pools all answers. **Macro F1** scores each class on its own and averages them.
- **Baseline:** always answer the most common true class of the sample.
- **Intervals:** each score is followed by its 95% bootstrap interval in brackets (1,000 resamples of the texts with replacement, fixed seed). Two scores whose intervals overlap are not told apart.

## Sentences

- **Source:** [NoeFlandre/GeoReSeT-Corpus](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus), revision `2d89d7c`.
- **Kept:** sentences written in English, marked as not describing land use by Gemma 4 E4B-it, linked to exactly one polygon, anywhere in the world: 10 sentences.
- **Sample:** the corpus sampler (round-robin over H3 cells, seed 42), keeping the first 3 sentences whose polygon has a WorldCover class.
- **Model:** `Qwen/Qwen3.5-9B`, revision `c202236`, bfloat16, prompt `worldcover-zero-shot-v1`.

## Results

| Level | Model micro F1 | Model macro F1 | Baseline micro F1 | Baseline macro F1 |
|---|---|---|---|---|
| 1 | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |

**In short:** the model names fewer classes than the map shows (0.33 against 1.00 per sentence). It beats the one-word baseline on micro F1 at no level and on macro F1 at no level. Macro F1 favours the model because the baseline never names a rare class.

Scores on the first 1 sentences are in `llm/metrics.parquet`.
