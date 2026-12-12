---
pretty_name: GeoReSeT geotagged photos
license:
- {licenses}
size_categories:
- 1M<n<10M
task_categories:
- image-to-text
- image-feature-extraction
language:
- eng
tags:
- geospatial
- street-level-imagery
- landscape
- image-captioning
- photos
configs:
- config_name: photos
  data_files: "data/*/*.parquet"
  default: true
- config_name: flickr
  data_files: "data/flickr/*.parquet"
- config_name: inaturalist
  data_files: "data/inaturalist/*.parquet"
- config_name: iwildcam
  data_files: "data/iwildcam/*.parquet"
- config_name: mapillary
  data_files: "data/mapillary/*.parquet"
- config_name: snapshotusa
  data_files: "data/snapshotusa/*.parquet"
- config_name: wikimedia
  data_files: "data/wikimedia/*.parquet"
- config_name: wildlife_insights
  data_files: "data/wildlife_insights/*.parquet"
- config_name: wildobs
  data_files: "data/wildobs/*.parquet"
- config_name: index
  data_files: "index/*.parquet"
- config_name: embeddings
  data_files: "embeddings/*/*.parquet"
- config_name: scores
  data_files: "scores/*/*.parquet"
- config_name: flags
  data_files: "flags/*/*.parquet"
- config_name: captions_gemma4
  data_files: "captions/gemma4/*/*.parquet"
- config_name: captions_lfm3_vl
  data_files: "captions/lfm3_vl/*/*.parquet"
- config_name: caption_embeddings_gemma4
  data_files: "caption_embeddings/gemma4/*/*.parquet"
- config_name: caption_embeddings_lfm3_vl
  data_files: "caption_embeddings/lfm3_vl/*/*.parquet"
---
# GeoReSeT geotagged photos

How the dataset is made, from photo links to the tables published here:

![How the dataset is made: photo links from eight platforms are stored, deduplicated and capped per H3 cell; SigLIP2 embeds and scores each photo, Gemma 4 E4B and LFM3-VL-2B caption it, Harrier embeds the captions; every table is published here, joined on the photo.](assets/pipeline.png)

*Figure: the pipeline, step by step; [How it was built](#how-it-was-built) gives the details of each step.*

[**Photos Explorer**](https://huggingface.co/spaces/NoeFlandre/GeoReSeT-Photos-Explorer): browse the photos on a map
and compare their captions. [**GeoReSeT Corpus Assessment**](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus-Assessment):
how well the captions recover the habitat and land cover under each photo. [**Code**](https://github.com/NoeFlandre/GeoReSeT/tree/main/packages/photos).

> **TL;DR.** {stored} geotagged outdoor photos from eight platforms (Flickr, Mapillary, Wikimedia, an iNaturalist
> landscape subset and four camera-trap collections), each with its coordinates and license, a SigLIP2 image
> embedding, a landscape score, two independent captions (Gemma 4 E4B and LFM3-VL-2B) with their text embeddings,
> and per-photo quality flags. Every table joins on `platform` and `photo_id`.

| | |
|---|---:|
| photos stored | **{stored}** of {photos} links ({share}) |
| photos with captions | **{caption_count}** |
| words of Gemma captions | **{caption_words_total}** |
| photos with an image embedding | **{embedded}** |
| 360° panoramas flagged | **{shape_flagged}** |

*Table: the dataset in numbers, as counts of links, photos and words.*

Statistics updated {generated}.

## Quick start

```python
from datasets import load_dataset

photos = load_dataset("NoeFlandre/GeoReSeT-geotagged-photos", "mapillary", split="train", streaming=True)
captions = load_dataset("NoeFlandre/GeoReSeT-geotagged-photos", "captions_gemma4", split="train")
flags = load_dataset("NoeFlandre/GeoReSeT-geotagged-photos", "flags", split="train")

flat = flags.filter(lambda row: not row["is_360"])  # then join on platform and photo_id
```

## What is inside

Each config is one table, and every table joins on `platform` and `photo_id`:

| config | one row per | content |
|---|---|---|
| `photos` (default), or one platform: `flickr`, `mapillary`, `wikimedia`, `inaturalist`, ... | photo | the image, coordinates, date, license and source link |
| `captions_gemma4`, `captions_lfm3_vl` | photo | a one-paragraph English description, by each model |
| `caption_embeddings_gemma4`, `caption_embeddings_lfm3_vl` | caption | a Harrier text embedding, 1,024 numbers |
| `embeddings` | photo | a SigLIP2 image embedding, 768 numbers |
| `scores` | photo | the landscape score, from 0 to 1 |
| `flags` | photo | `is_360`, location artifacts and `caption_similarity` |
| `index` | link | every link of the source table, stored or not, and why |

*Table: one row per config, with what one of its rows is and what it holds.*

`inaturalist` always means the landscape subset described below. `assets/` holds the figures of this card,
`sources/inaturalist/` the upstream iNaturalist selection, and
`explorer/` the sample the
[Photos Explorer](https://huggingface.co/spaces/NoeFlandre/GeoReSeT-Photos-Explorer) reads (README inside). The [STAC Collection](stac/collection.json) gives the area and dates of the stored
photos, so that Earth-observation catalogues and tools such as pystac-client can find them; it is metadata only.

<details>
<summary>File layout</summary>

`data/<platform>/shard-NNNNN.parquet` holds about 40 MB of photos. The tables made from them are packed:
`shards-AAAAA-BBBBB.parquet` holds the rows of photo shards AAAAA to BBBBB, and its `shard` column names the photo
shard of each row as the index does (`<platform>/shard-NNNNN.parquet`). New rows may sit in single
`shard-NNNNN.parquet` files until the next pack. No file is larger than 50 MB. Shards are numbered in the order
they were added, so new photos never rename the files already published.

Caption folders are named by model: {models}. The files of `embeddings`, `scores` and
`caption_embeddings` name the model, its revision and the commit of the code that wrote them in their Parquet
footer (`model`, `model_revision`, `code_commit`); captions carry them on each row.

</details>

## Photos

The links and stored photos of each platform:

{platform_table}

*Table: one row per platform; links ('photos') and photos stored, as counts; the share of links stored; the median size of a stored image, in KB.*

Images are kept as downloaded (iNaturalist: the medium size, about 500 px). Coordinates, dates and licenses are
copied from the source table, not corrected: see the location flags below. `country` and `continent` are computed
from the coordinates for every platform, with one pinned border set: the `ADMIN` and `CONTINENT` fields of
[Natural Earth](https://www.naturalearthdata.com) 1:10m admin 0 countries
[v5.1.2](https://github.com/nvkelso/natural-earth-vector/tree/v5.1.2) (SHA-256 `{ne_sha256}`); a photo outside
every country takes the nearest one within 0.1°, and stays empty farther out at sea. `url` is the photo's public
page or file: for Mapillary, its page on mapillary.com (the signed image links that were downloaded, in `fetch_url`,
have expired); for Wikimedia, its file on Wikimedia Commons from the
[Google Landmarks Dataset v2](https://github.com/cvdfoundation/google-landmark) `train.csv`; the camera-trap
platforms (iWildCam, Snapshot USA, Wildlife Insights, WildObs) publish no link per photo, so their `url` is empty.

<details>
<summary>Why some links have no photo</summary>

Every link of the index, by the outcome of its download:

{status_table}

*Table: one row per download status, with its number of links; `ok` is a stored photo.*

</details>

### iNaturalist landscape subset

`inaturalist` holds the landscape selection (`contrast_ge_0_04`) of
[NoeFlandre/inat-landscape-filtering](https://huggingface.co/datasets/NoeFlandre/inat-landscape-filtering), copied
unchanged into [`sources/inaturalist/`](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-geotagged-photos/tree/main/sources/inaturalist)
(README inside): {landscape_photos} photos, of which {landscape_stored} are stored, {landscape_refused} were refused by the host
(HTTP 404) and {landscape_not_attempted} were not downloaded. The source lists some photos twice, once per observation;
the dataset keeps one row per photo.

iNaturalist is the only platform filtered by a landscape score before download. The source embedded up to 1,000 random
photos per H3 cell (resolution 5) from their 240 px image with SigLIP2, scored them with its own `score_contrast`
(three landscape prompts against eight specimen prompts), and kept those at 0.04 or above, at most the best 1,000 per
H3 cell. Its embeddings, and so its `score_landscape`, come from that 240 px image, not from the stored one as on the
other platforms. Every other platform keeps its photos whatever their landscape score.

The other iNaturalist photos that the source scored, and their embeddings, are in
the source dataset, and in this dataset up to tag [`v2.2`](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-geotagged-photos/tree/v2.2).

## How it was built

1. **Links.** Public https photo links with coordinates from the GeoReSeT source photo table, deduplicated and
   capped per H3 cell.
2. **Download.** Each image is stored as it was served, with its row of the source table. The `index` keeps every
   link and why it has no photo.
3. **Image embedding and landscape score.** [SigLIP2](https://huggingface.co/google/siglip2-base-patch16-224)
   embeds each photo (length 1, so a dot product is a cosine). The landscape score compares it with one positive
   prompt and 23 negative ones (see below).
4. **Captions.** Two vision-language models describe each photo in one English paragraph: the kind of image
   (photo, drawing, map...), the main ground cover in front, then the rest of the scene.
5. **Caption embeddings.** [Harrier](https://huggingface.co/microsoft/harrier-oss-v1-0.6b) embeds each caption.
6. **Flags.** Checks on the image shape, the coordinates, the date and the two captions add the `flags` table.
   No photo is removed.

All model steps ran on [Grid'5000](https://www.grid5000.fr) GPUs; every caption row keeps the prompt, model,
revision, sampling settings and token counts that produced it, and the code commit where it was recorded (3,491,216
Gemma rows from the first runs say `unknown`, and 6,301 `smoke`).

<details>
<summary>Caption models and settings</summary>

The two caption models and how they ran:

| | Gemma | LFM |
|---|---|---|
| config | `captions_gemma4` | `captions_lfm3_vl` |
| model | [google/gemma-4-E4B-it](https://huggingface.co/google/gemma-4-E4B-it), revision `4ecc2ba63bcac23ba4a767fc87025b1450f84c9c` | [LiquidAI/LFM3-VL-2B](https://huggingface.co/LiquidAI/LFM3-VL-2B), revision `23387beda43c60310348e83e25f78f33c3140d3a` |
| serving | vLLM, bfloat16, 280 visual tokens per photo | vLLM 0.34.0, bfloat16, thinking off, 280 visual tokens per photo |
| new tokens | 1,024 | 1,024; the 311 captions cut there were generated again with 2,048, and 18 of them with 4,096 |
| sampling | temperature 1.0, top_p 0.95, top_k 64 (the model card's defaults), seed from the photo | temperature 0.1, top_k 50, repetition penalty 1.1 (the model card's defaults) |
| captions | {caption_count} | {lfm_caption_count} |
| words per caption | {caption_words_mean} on average ({caption_words_range}) | {lfm_caption_words_mean} on average ({lfm_caption_words_range}) |
| sentences per caption | {caption_sentences_mean} | {lfm_caption_sentences_mean} |

*Table: one column per caption model; counts and means are over all of its captions.*

The 280 visual tokens per photo (one of Gemma's budgets, from 70 to 1,120; its model card suggests a low one for
captioning) and the 1,024-token budget were set once and not tuned: no other value was tried.

Gemma, per platform:

{caption_length_table}

*Table: Gemma captions, one row per platform, then all; the captions as a count; words, characters, sentences and tokens per caption (means, and the median of words); the captions cut at their last token budget, as a count.*

LFM, per platform:

{lfm_caption_length_table}

*Table: LFM captions, one row per platform, then all; the captions as a count; words, characters, sentences and tokens per caption (means, and the median of words); the captions cut at their last token budget, as a count.*

Words are counted between spaces, sentences end with `.`, `!` or `?`. A caption that reached its token budget
(`max_new_tokens`) has `finish_reason` `length`.

Caption embeddings: microsoft/harrier-oss-v1-0.6b, 1,024 numbers, last-token pooling, L2-normalised, float16,
computed behind the GeoReSeT corpus instruction `Instruct: Identify the land use or land cover described`.

</details>

<details>
<summary>Landscape score</summary>

`score_landscape` is the positive probability ("a photo of a landscape") times one minus the largest of 23
negative probabilities (animals, plants and people close up, text, signs, maps, views from a car, blurred or dark
photos, indoor scenes, and similar). Each probability is sigmoid(scale × cosine + bias) with the model's scale and
bias; the negatives are standardised on a sample of 54,082 photos from the eight platforms (prompt set
`landscape-v3`). Most scores are very small. The thresholds below are the 25th, 50th, 75th, 90th, 95th and 99th
percentiles of each platform:

{landscape_score_table}

*Table: one row per platform; the scored photos as a count; its six thresholds (scores from 0 to 1, the percentiles above); the photos at or above each threshold, as counts.*

Six random photos per score band, highest band on top, for
[Flickr](assets/scores_landscape_flickr.jpg), [Mapillary](assets/scores_landscape_mapillary.jpg),
[Wikimedia](assets/scores_landscape_wikimedia.jpg), [iNaturalist](assets/scores_landscape_inaturalist.jpg),
[WildObs](assets/scores_landscape_wildobs.jpg), [Wildlife Insights](assets/scores_landscape_wildlife_insights.jpg),
[iWildCam](assets/scores_landscape_iwildcam.jpg) and [Snapshot USA](assets/scores_landscape_snapshotusa.jpg).

![Landscape score, mapillary](assets/scores_landscape_mapillary.jpg)

*Figure: six random Mapillary photos per landscape-score band, the highest band on top.*

</details>

## Flags

`flags` has one row per stored photo. Nothing is filtered out of the other configs: join on `platform` and
`photo_id` and keep what you need.

### 360° panoramas: `is_360`

A photo is a 360 when it is at least 400 px wide and twice as wide as high ({shape_candidates} photos), and its
left and right edges join like a full-turn picture: its `edge_score` (the difference between its two edge columns,
over the typical difference between neighbouring columns) is at most {shape_threshold}. That threshold is the 98th
percentile of the edge scores of Mapillary's 2:1 photos, which are its 360° captures, so no photo was labelled by
hand. One rule holds for every platform; a few unusual 2:1 pictures elsewhere (spectrograms, for one) may pass.

{shape_table}

*Table: one row per platform; the stored photos checked, the 2:1 candidates among them and the 360s flagged, as counts; the 360s' share of the photos checked.*

### Location artifacts

Each check reads only `lat`, `lon`, `captured_at` and the Gemma caption, never the image.

| flag | rule |
|---|---|
| `bad_location` | Null Island, a coordinate exactly 0, or a broken GPS track: two photos of one platform within 5 s that share one coordinate (within 0.002°) while the other moves more than 0.05° |
| `coarse_location` | both coordinates rounded to 2 decimals or fewer, or to whole arcminutes, or one a whole degree |
| `stacked_location` | 10 or more photos of the platform on exactly the same point (`pile`) |
| `at_sea` | more than 20 km from the Natural Earth 1:10m coast (`sea_km`) |
| `aircraft_view` | the caption says the photo was taken from an aircraft or above the clouds |
| `not_photo` | the caption says the image is a map, drawing, scan or other non-photograph |
| `bad_timestamp` | `captured_at` missing, unreadable, in the future, or a camera default date |

*Table: one row per location flag, with the rule that sets it.*

How many photos each flag marks:

{location_table}

*Table: one row per flag; the photos it marks, as a count and as a share of the photos it could check.*

iNaturalist dates have no time of day, so its photos get no track check. The two caption flags come from a list of
phrases: expect some misses and some false hits.

### Caption agreement: `caption_similarity`

The cosine of the photo's Gemma and LFM caption embeddings: how alike its two captions are. It is a number, not a
flag; null without both captions.

## Results

These are measurements, reported without a recommendation.

### How alike are the two captions?

How alike the two captions of a photo are, against those of two random photos:

![Histogram of the cosine between the Gemma and LFM caption embeddings of each photo, against random pairs of photos of the same platform](assets/caption_similarity_histogram.png)

*Figure: histogram of the cosine (−1 to 1) between the Gemma and LFM caption embeddings of each photo, against random pairs of photos of the same platform, all platforms pooled; the red lines are the two means (solid: same photo; dashed: random pairs).*

Over {agreement_photos} photos (all platforms pooled, revision `{agreement_revision}`), the two captions of a photo
score {agreement_mean} on average, against {agreement_random_mean} for the captions of two random photos of the same
platform. Per platform:

{agreement_table}

*Table: one row per platform; the photos with both captions, as a count; the cosine of a photo's two caption embeddings (mean, median, 5th percentile) and of random pairs of photos of the same platform (mean).*

The ten most similar pairs describe plain scenes (snow, a cemetery, a station); the ten least similar are all charts
or text graphics, which Gemma calls non-photographs while LFM describes a landscape. Opening of each caption:

<details>
<summary>The ten most and ten least similar pairs</summary>

The ten pairs with the highest similarity, then the ten with the lowest:

{agreement_extremes}

*Table: one row per photo; the cosine of its two caption embeddings, then the opening of each caption.*

</details>

Gemma does not call the image a photograph in the opening of {agreement_gemma_not_photo} captions; LFM calls
{agreement_lfm_photo_share} of those images a photograph. Low similarity finds them precisely but rarely: below 0.6
({agreement_low} photos) {agreement_low_not_photo_share} are such images, yet they hold only
{agreement_not_photo_low_share} of the {agreement_gemma_not_photo}. `not_photo` (above) marks {not_photo_flagged}
photos, since its phrase list misses openings such as "a text graphic" or "a close-up indoor sign". The opening counts as calling it a photograph when its
first 160 characters contain "photo"; a check of 15 captions, not a labelled sample.

Where on the map the two captions agree most:

![Mean caption similarity per H3 cell (resolution 4, cells with at least 10 photos)](assets/caption_similarity_map.png)

*Figure: the mean cosine of the two caption embeddings per H3 cell (resolution 4), cells with at least 10 photos.*

### 360° and flat photos in the Assessment evaluations

The published photo predictions of [GeoReSeT Corpus Assessment](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus-Assessment),
re-scored on its Mapillary photos only: {evals_mapillary_360} of the {evals_mapillary_photos} are flagged `is_360`
({evals_mapillary_360_share}) and the rest flat. Level-1 micro F1 in %, gap = 360 − flat with its 95% bootstrap
interval (1,000 resamples, each group resampled on its own); kNN at k = {evals_knn_k}. "Class mix" reweights the flat
photos to the 360s' mix of gold classes; "same cells" keeps only the H3 cells (resolution 5) that hold both kinds,
which the WorldCover samples never do.

{evals_shape_table}

*Table: one row per task, captioner and method; level-1 micro F1 gaps (360 − flat) in percentage points, with their 95% bootstrap intervals in brackets; blank where no H3 cell holds both kinds.*

The LLM samples hold {evals_llm_360} 360s against {evals_llm_flat} flat photos; the kNN test sets only
{evals_knn_360} 360s, hence their wider intervals.

### Location flags in the Assessment evaluations

The same predictions, scored on the `flags` table above. Dropping the photos of any one flag moves level-1 macro F1
by at most {evals_llm_effect} points (LLM) and {evals_knn_effect} points (kNN at k = {evals_knn_k}), against
dropping as many photos of the same platform and gold classes. The flagged photos on their own, against unflagged
photos of the same platform and gold classes, in level-1 macro F1 points with 95% bootstrap intervals (LLM; flagged
photos per sample in parentheses):

{evals_alone_table}

*Table: one row per flag and one column per eval and captioner; level-1 macro F1 of the flagged photos minus that of unflagged photos of the same platform and gold classes, in points, with its 95% bootstrap interval in brackets, then the flagged photos per sample in parentheses.*

Both sections come from the `photo-flags` command of the
[Assessment package](https://github.com/NoeFlandre/GeoReSeT/tree/main/packages/assessment), run on Assessment
revision `{evals_assessment_revision}` and this dataset's revision `{evals_photos_revision}`. Every comparison, at
every level and for micro and macro F1, is in
[`assessment_flags.json`](https://github.com/NoeFlandre/GeoReSeT/blob/main/packages/photos/dataset/assessment_flags.json).

## Maps

Four maps per platform, from its stored photos: photos per H3 cell (resolution 4), and the first three principal
components of each cell's mean SigLIP2 image embedding, mean Gemma caption embedding and mean LFM caption embedding,
drawn as red, green and blue. Cells with similar colours hold similar photos or captions; a colour has no fixed
meaning. Cells with fewer than 100 photos are drawn fainter and count less in the components.

![Photos, PCA of their SigLIP2 embeddings, Mapillary](assets/photos_pca_mapillary.png)

*Figure: Mapillary photos, the first three principal components of the mean SigLIP2 image embedding per H3 cell (resolution 4), drawn as red, green and blue.*

Every map, per platform:

| platform | photos per cell | photos, PCA | Gemma captions, PCA | LFM captions, PCA |
|---|---|---|---|---|
| Flickr | [map](assets/photos_counts_flickr.png) | [map](assets/photos_pca_flickr.png) | [map](assets/captions_gemma4_pca_flickr.png) | [map](assets/captions_lfm3_vl_pca_flickr.png) |
| Mapillary | [map](assets/photos_counts_mapillary.png) | [map](assets/photos_pca_mapillary.png) | [map](assets/captions_gemma4_pca_mapillary.png) | [map](assets/captions_lfm3_vl_pca_mapillary.png) |
| Wikimedia | [map](assets/photos_counts_wikimedia.png) | [map](assets/photos_pca_wikimedia.png) | [map](assets/captions_gemma4_pca_wikimedia.png) | [map](assets/captions_lfm3_vl_pca_wikimedia.png) |
| iNaturalist | [map](assets/photos_counts_inaturalist.png) | [map](assets/photos_pca_inaturalist.png) | [map](assets/captions_gemma4_pca_inaturalist.png) | [map](assets/captions_lfm3_vl_pca_inaturalist.png) |
| WildObs | [map](assets/photos_counts_wildobs.png) | [map](assets/photos_pca_wildobs.png) | [map](assets/captions_gemma4_pca_wildobs.png) | [map](assets/captions_lfm3_vl_pca_wildobs.png) |
| Wildlife Insights | [map](assets/photos_counts_wildlife_insights.png) | [map](assets/photos_pca_wildlife_insights.png) | [map](assets/captions_gemma4_pca_wildlife_insights.png) | [map](assets/captions_lfm3_vl_pca_wildlife_insights.png) |
| iWildCam | [map](assets/photos_counts_iwildcam.png) | [map](assets/photos_pca_iwildcam.png) | [map](assets/captions_gemma4_pca_iwildcam.png) | [map](assets/captions_lfm3_vl_pca_iwildcam.png) |
| Snapshot USA | [map](assets/photos_counts_snapshotusa.png) | [map](assets/photos_pca_snapshotusa.png) | [map](assets/captions_gemma4_pca_snapshotusa.png) | [map](assets/captions_lfm3_vl_pca_snapshotusa.png) |

*Table: one row per platform, a link to each of its four maps.*

The [Photos Explorer](https://huggingface.co/spaces/NoeFlandre/GeoReSeT-Photos-Explorer) draws the same components
for any region.

## Columns

The columns of the configs:

| column | meaning |
|---|---|
| `platform`, `photo_id` | the photo on its platform; joins every config |
| `image` | the photo (Hugging Face `Image`); empty when its license does not allow sharing it |
| `lat`, `lon` | as in the source table |
| `country`, `continent` | from `lat` and `lon`, Natural Earth v5.1.2 (see [Photos](#photos)); empty at sea |
| `captured_at` | when the photo was taken, as its platform gives it, in text: iNaturalist gives the date only, and Flickr the camera's local time (its `Z` is not a real time zone) |
| `license` | the license of the photo |
| `url`, `fetch_url` | public link of the photo (its page for Mapillary, empty for the camera traps), link downloaded |
| `status` | `ok`, or why there is no photo (`http_404`, ...) |
| `bytes` | size of the image |
| `caption`, `finish_reason`, `n_new_tokens` | captions: the paragraph, why it stopped, its length in tokens |
| `vector` | `embeddings`: 768 numbers; caption embeddings: 1,024 numbers |
| `score_landscape` | `scores`: the landscape score |
| `shard` | `index`, `flags`: the file that holds the photo |
| `width`, `height`, `edge_score`, `is_360` | `flags`: image size, how well its edges join (filled only for the 360° candidates, photos at least 400 px wide and twice as wide as high; empty otherwise), 360° panorama |
| `bad_location`, `coarse_location`, `stacked_location`, `at_sea`, `aircraft_view`, `not_photo`, `bad_timestamp` | `flags`: location artifacts |
| `sea_km`, `pile` | `flags`: distance to the coast in km (0 on land), photos of the platform on the same point |
| `caption_similarity` | `flags`: cosine of the photo's two caption embeddings |

*Table: one row per column or group of columns, with what it holds.*

## Considerations for using the data

- **Personal information.** Some photos show people, faces or licence plates, as the platforms published them;
  nothing is blurred. Do not use the photos to identify or profile individuals.
- **Uneven coverage.** Photos follow where people take and share them: roads for Mapillary, sights for Flickr and
  Wikimedia, wildlife sites for the camera traps, and a landscape subset for iNaturalist. The cap per H3 cell thins
  the densest places but cannot fill the empty ones.
- **Flagged, not removed.** Wrong coordinates and dates, 360° panoramas and non-photographs are flagged in `flags`
  and kept everywhere else (see [Flags](#flags)). The flags miss some: `not_photo` marks {not_photo_flagged} photos, while
  {agreement_gemma_not_photo} Gemma captions do not call the image a photograph.
- **iNaturalist is selected differently.** Its photos were preselected by a separate pipeline, on a landscape score
  from a 240 px image (see [iNaturalist landscape subset](#inaturalist-landscape-subset)), while every other platform
  keeps its photos whatever their score. One selection for all platforms is future work
  ([#216](https://github.com/NoeFlandre/GeoReSeT/issues/216)).
- **Machine captions.** Both captions are written by models and nobody checked them; they can be wrong or invent
  details.

## License

Every photo keeps its own license, in `license`. Reuse a photo under its license and credit its author.

- **Images kept private.** The {private_images} stored photos whose license does not allow sharing them ("All Rights
  Reserved", "Do not reuse" or none, nearly all from Flickr) keep their row, embedding, captions, scores and flags
  here, but their `image` is empty: the images stay in a private dataset, for research only, and `url` links to the
  source.
- **NonCommercial and NoDerivatives.** {nc_photos} photos are under a NonCommercial (NC) Creative Commons license and
  {nd_photos} under a NoDerivatives (ND) one. They may not be used for commercial purposes (NC), or shared once
  changed (ND). Check that your use, model training included, fits these terms.
- Links rot: a stored photo stays here, a missing one may be gone at the source. Mapillary's signed links in `fetch_url` have expired.
- **Takedown.** To have a photo or its data removed, open a discussion on this repository.

<details>
<summary>Most common licenses</summary>

The licenses of the most stored photos:

{license_table}

*Table: one row per license, the most common first, with its number of stored photos; n/a where the source gives none.*

</details>

Code: {code}

## Changelog

Each Hub tag and its [code release](https://github.com/NoeFlandre/GeoReSeT/releases). From v4.0 on, each Hub tag has its own release, cut on the commit that built it; earlier rows name the release of the package's former repository, `GeoReSeT-geotagged-photos`, whose history is now part of GeoReSeT:

| Hub tag | Date | Change | Code release |
|---|---|---|---|
| v4.0 | 2026-12-11 | One naming with the other GeoReSeT datasets ([#273](https://github.com/NoeFlandre/GeoReSeT/issues/273)): the vector column is `vector`, caption folders and configs use the model aliases (`gemma4`, `lfm3_vl`), the vector and score files name their model, revision and code commit in their footer, a root `CITATION.cff`; the photo data are unchanged. Card: the card metadata lists the photos' licenses, caption settings, a license table, the seven authors, the iNaturalist flags counted without orphan rows (2,187,097), and the 360° and location-flag evaluations scored on the published `flags` table by the Assessment package instead of the audit's frozen lists, whose loose scripts and reports under `meta/audits/` are removed. Columns: `cluster_id`, `scene_id`, `origin` and `url_expires` are removed (leftovers of an earlier clustering and of signed links), `country` and `continent` are computed from the coordinates for every platform with Natural Earth v5.1.2 (iNaturalist had none), and `url` is a public link: the photo's page for Mapillary instead of `mapillary://<id>` or an expired signed link, Wikimedia Commons for Wikimedia, and empty for the camera traps instead of a path on its author's machine. Card: `edge_score` is filled only for the 360° candidates, the caption sampling settings are the model cards' defaults, the 280 visual tokens and 1,024-token budget were not tuned, and iNaturalist's different selection is a consideration | [`photos-v4.0`](https://github.com/NoeFlandre/GeoReSeT/releases/tag/photos-v4.0) |
| v3.1 | 2026-12-10 | A "Considerations for using the data" section, how the iNaturalist subset was preselected, and the location-flag evaluation names the frozen audit lists it was scored on | v1.0.0 |
| v3.0 | 2026-12-10 | iNaturalist reads like the other platforms: `index`, `embeddings` and `scores` keep only the photos of the landscape subset, and the iNaturalist embeddings and scores use the shard packs | v1.0.0 |
| v2.2 | 2026-12-10 | A STAC Collection of the stored photos' area and dates, `stac/collection.json` | v1.0.0 |
| v2.1 | 2026-12-10 | An intro and a caption for every table and figure, a takedown contact and this changelog | v1.0.0 |
| v2.0 | 2026-12-08 | Images whose license does not allow sharing them are private: their row, embedding, captions, scores and flags stay here, their `image` is empty | v1.0.0 |

*Table: one row per Hub tag, newest first; dates are UTC, as YYYY-MM-DD.*

## Citation

```bibtex
@misc{{flandre2026georesetphotos,
  author       = {{Flandre, No{{\'e}} Y. and Aniraj, Ananthu and Marcos, Diego and Interdonato, Roberto and Riffaud de Turckheim, Hugo and Beery, Sara and Lobry, Sylvain}},
  title        = {{GeoReSeT geotagged photos}},
  year         = {{2026}},
  publisher    = {{Hugging Face}},
  howpublished = {{\url{{https://huggingface.co/datasets/NoeFlandre/GeoReSeT-geotagged-photos}}}}
}}
```
