# Evaluation with Qwen3.5-9B

The model reads one text, a corpus sentence or a photo caption, and names the land classes of the place it
describes. Two maps give the truth: the EUNIS habitat map, whose finest-level answers roll up to coarser levels,
and ESA WorldCover 2021 (one level). Everything runs on Grid'5000; checks run there too (`scripts/g5k/check.sh`).

The pipeline below is written for the EUNIS corpus pools. The other pools differ only in how the pool is built:

| Pool | Built by | Truth |
|---|---|---|
| EUNIS, corpus sentences (`yes`, `no`) | `prepare` | the EUNIS shares of the sentence's polygon, every class at 0.1 or more |
| EUNIS, translated and matched English | `prepare-translated` | the same |
| WorldCover, corpus sentences | `prepare-worldcover` | the WorldCover shares of the polygon, every class at 0.1 or more, read through a VRT on ESA's public bucket |
| EUNIS, photo captions | `prepare-photos`, then `photo-root` per captioner | the EUNIS pixel under the photo |
| WorldCover, photo captions | `prepare-photos-worldcover`, then `photo-root` | the WorldCover pixel under the photo |

The corpus publishes the polygons' labels of both maps, one row per polygon, for anyone to use:
`polygons/eunis/` and `polygons/worldcover/`, one file per file of `polygons/shapes/`.
`georeset-assess label-corpus-eunis` writes the EUNIS ones from the wall-to-wall map (`eunis.label_corpus`:
each polygon projected to the map's EPSG:3035 and read whole; on 20,000 polygons of Corpus v4.0.2 it gives
the published labels exactly). `label-corpus-worldcover` writes the WorldCover ones with the same code and VRT
as the WorldCover pools (`worldcover.label_corpus`), in the same layout (`labelling.label_table`).
`publish-corpus-labels --labels eunis|worldcover` pushes either folder in one commit, to the corpus' main or
to a pull request (`--pr`), once the polygons it was read from are those of the target.

## Pipeline

1. **Pool** (`georeset-assess prepare --round <round> --landuse yes|no`): English
   sentences (`translation = original`) that the labelling round marks `yes`
   (or `no`), linked to exactly one polygon with an EUNIS label
   (`polygons/eunis/`). Rounds: `lfm25-dspark-p2fb4856` (the default) and
   `gemma4-e4b-p2fb4856`. Source: `NoeFlandre/GeoReSeT-Corpus` at `2d89d7c`
   (v2.2). Gold codes are the classes whose share is at least 0.1. Each sentence
   gets its H3 cell at resolution 5, from its coordinates.
2. **Order** (`round_robin`): seeded round-robin across H3 cells. Every round
   takes one sentence per cell that still has sentences, so any prefix stays
   balanced. The run keeps the first 100,000 positions.
3. **Answer** (`georeset-assess work`): vLLM, greedy, repetition penalty 1.1, the chat
   template's thinking mode off, up to 4,096 new tokens. Prompt `zero-shot-v2`:
   the habitats of the area around the place, one line per class with its full
   EUNIS path, the unnamed map classes described, `NODATA` left out. The answer
   is the last `FINAL:` after any `</think>`.
4. **Score** (`georeset-assess finalize`): micro and macro F1 at levels 1, 2 and 3 on
   the first 1,000, 10,000 and 100,000 positions, against an always-most-frequent
   baseline. A parent class is positive when any of its children is positive.
   Every F1, the model's and the baseline's, here and in the nearest-neighbour,
   per-place and per-language tables, has its 95% percentile bootstrap interval
   in `<column>_low` and `<column>_high` (1,000 resamples of the texts with
   replacement, fixed seed); the cards print it in brackets after the score.
   The record in `summary.json` names the model and its revision. The same step
   slices the answers, with no new run, into `analyses/breakdown/by_source.parquet` (micro
   and macro F1, each with its 95% percentile bootstrap interval over 1,000
   resamples of the slice's texts at a fixed seed, and the number of texts per
   source, at every level, for the model and the nearest neighbours at every k) and
   `analyses/breakdown/gold_labels.parquet` (how often each class is the truth, at every
   level, in the model's sample and the neighbours' test set, over all texts and
   per source). A sentence's source is its corpus source (`wikipedia`,
   `website`, `wikivoyage`, `osm_description`), looked up once in the corpus and
   kept in the root's `sources.parquet`; a photo's is its platform. A sentence can
   hold several gold classes: each one is counted once per sentence that holds it.
5. **Publish** (`georeset-assess publish`): one Hub folder per pool, named after the
   pool and the model that labelled it (`eunis/sentences/yes/lfm25/`, `eunis/sentences/no/lfm25/`,
   `eunis/sentences/yes/gemma4/`; photo and WorldCover runs name their own folder). Each
   folder holds its card and `summary.json`, then one subfolder per method, each with its
   `predictions.parquet` and `metrics.parquet`: `llm/` (the language model), `knn/` and
   `knn_places/` (nearest neighbours by text, per text and per place), `location/` and
   `location_places/` (by location only); then `analyses/` (`breakdown/`, `filters/`,
   `landscape/`, `shared/`) and `assets/` (the maps). `layout.py` names every file, and
   each folder card lists its files in a "Files" table.
   `georeset-assess publish-comparison --root <lfm-yes> --root <lfm-no> [--root <other-yes>] [--tag vX.Y]`
   adds the root README, the side-by-side comparison and its dataset configs
   (`llm_predictions` and `knn_predictions`, each listing that file of every folder; every
   other table stays a file), in the same commit, removes files of earlier layouts, and tags the commit
   when `--tag` is given. Every folder table goes up with its inputs as its first
   columns (`configs.TAGS`: eval, texts, source dataset and revision, labelling round
   or captioner, language model and revision), read from the folder's `summary.json`.
   `georeset-assess refresh-card [--pr refs/pr/N]` rebuilds the root card, its two
   result charts (`assets/results/signal.png`: each eval's best pool against the
   majority-class and location-only baselines, all four on the same held-out texts;
   `assets/results/texts.png`: the land-use split and the translated sentences, each group
   beside its own majority class; both drawn by `comparison/figures.py` in blue, white and
   grey on white), every folder
   card and `results/metrics.parquet` (every pool's language-model, nearest-neighbour
   and per-place scores in one table, the default `results` config) from the pools already
   on the Hub, reading only their small files (summaries, metrics, nearest-neighbour
   scores, per-source and gold tables). The root card holds no table of scores: its
   takeaways are computed from them, and every number is in the `results` config and the
   folder cards. Root figures under `assets/` that the card no longer shows are deleted in
   the same commit. The refresh refuses a root card that links to a file the dataset
   lacks, and the commit is refused if the card changed while it was being rebuilt.
   `georeset-assess landscape --snapshot <dir> --scores <dir>` slices the four
   photo pools by each photo's SigLIP2 landscape score (`scores/` of the photo
   dataset, `google/siglip2-base-patch16-224`, read at
   `settings.PHOTO_SCORES_REVISION`). Each pool's sample is ranked by score and cut
   into thirds and tenths of equal size; each part is scored like a source slice
   (micro and macro F1 with 95% intervals, model and neighbours at every k), beside a
   `majority` baseline that gives every photo of a part its most frequent true class
   (level 1), into `analyses/landscape/metrics.parquet`. The class mix of each part, not
   reweighted, goes to `analyses/landscape/gold_labels.parquet`, and the model's precision,
   recall and F1 on each true class of each part to `analyses/landscape/classes.parquet`, so a
   class can be followed across the parts with the mix held out. The command commits
   it all at once, refused if the dataset moved meanwhile. It runs on any machine
   with a few GB of memory: one download of the scores (about 1.3 GB) and of the
   photo answers. Example photos at each score are on the photo dataset's card. Then
   `refresh-card` adds a "Landscape score" section (each third's scores and class mix) to
   each photo pool's card; the root card does not chart it, since each part mixes other
   classes and platforms and a photo's truth is the single map pixel under it (#350).
   `georeset-assess held-out --snapshot <dir> [--pr refs/pr/N]` scores each pool's
   language-model answers again on its nearest neighbours' test texts alone, with their own
   majority-class baseline, into `llm/held_out.parquet`, in one commit. The root card's
   results chart reads it, so all four of its methods score the same texts.
   `georeset-assess shared --snapshot <dir>` scores each LFM and Gemma sentence
   pool of an eval and kind (`yes`, `no`, translated, matched) again on the
   sentences both samples hold: each round's pool gives it its own sample, so
   only about two thirds to three quarters of the sentences are in both. The
   published scores stay on the whole samples; each folder gets
   `analyses/shared/metrics.parquet` (as `by_source.parquet`, for the shared sentences, model
   and neighbours at every k), in one commit. `refresh-card` then adds a folded
   table to the root card and a section to each folder card.
6. **Maps** (`georeset-assess redraw-maps --snapshot <dir> [--shapes <folder>=<root> ...]`):
   every map of every folder is drawn by one function (`worldmap.plot`), in one
   design: a dark plate carrée frame with the 2:1 shape of the world, the title
   above and the key below, so all images have the same size. Shapes that cross
   the antimeridian are drawn on both sides of it. This command downloads the
   published predictions, summaries and KNN regions once, redraws every
   `assets/*.png` and uploads them in one commit, leaving the cards untouched.
   The places map of a folder needs the `shapes.parquet` of its run root.
## Noise-filter audit

Would dropping some corpus sentences make the evaluation say more about the land? Nine
candidate filters (`filters.FILTERS`) each flag sentences; nothing is removed from the
corpus and the audit chooses no filter. Flags are computed for every English sentence
tied to one polygon, from one download of the corpus at the pinned revision and of both
labelling rounds' decisions (`filters.corpus_flags`, about a minute and 7 GB of memory).

| Filter | Flags |
|---|---|
| `repeated` | a text that appears 10 times or more in the English corpus (case and outer spaces ignored) |
| `short` | fewer than 4 words |
| `boilerplate` | website interface text (read more, skip to, cookies, sign in, add to cart, …) |
| `marketing` | first or second person (we, our, us, you, your) |
| `listing` | phone, e-mail, web address, price, opening hours |
| `reference` | citations, reference entries, Wikipedia edit marks, coordinates |
| `coarse_place` | a polygon tagged `boundary=*` or `place=*` |
| `disagreement` | the LFM and Gemma rounds do not give the same decision |
| `indoor_terms` | indoor words (room, kitchen, menu, interior, nave, altar, …) |

Every arm of a comparison is a subset of the same scored sample, so the model, prompt,
seed and answers are the same (`ablation`). A filter is compared with the unfiltered
sample and with two kinds of control that drop as many sentences: at random, and in the
same number per stratum, a sentence's source and level-1 gold classes (*matched*), so the
mix stays the filter's. The **effect** is the filter's F1 minus the mean F1 of its matched
controls; the **change** is its F1 minus the unfiltered F1. Each gets a 95% paired
bootstrap interval (1,000 resamples; each resample goes to the arms it compares, and to a
different control draw), and the effect a two-sided p-value from the same resamples,
corrected over the filters with Holm's method. See [ADR 0005](adr/0005-filters-flag-and-are-compared-with-matched-controls.md).

1. **Rescoring** (`georeset-assess ablate-filters --snapshot <dir>`, any machine with
   16 GB): the published answers of the eight sentence pools (EUNIS and WorldCover, `yes`
   and `no`, LFM and Gemma), the LLM's and the nearest neighbours' at the pool's best k,
   scored without each filter's sentences, 1,000 control draws of each kind. Writes
   `<pool>/analyses/filters/rescored.parquet`, `removed.parquet` (flagged per source) and
   `examples.parquet` (50 flagged sentences per filter and source), in one commit.
2. **Search again** (`knn.sh ablate-knn --pool <folder>`, one GPU job per run root):
   rescoring only takes flagged sentences out of the test side. This searches the
   neighbours again with each filter's sentences out of the pool: per sentence, on the
   test sentences that no filter flags, and per place, on the test places that keep a
   sentence in every arm. Each arm is a search, so 10 control draws of each kind. The job
   rebuilds the root's vectors in node storage as the nearest-neighbour job does, names
   the pool folder (early roots record folder names of an earlier layout), and commits
   `<pool>/analyses/filters/rerun.parquet`.
3. **Card** (`georeset-assess ablation-card --snapshot <dir>`): the "Noise filters"
   section of the root card (level-1 macro F1 of the LFM `yes` pools, then every significant
   effect of the eight pools) and one dataset
   config per eval and table, in one commit. `refresh-card` keeps both.

```bash
GR_ROOT=<root> POOL=<pool.parquet, if not in the root> oarsub -q abaca -l gpu=1,walltime=6:00 -n gr-ablate-knn \
  -O georeset-logs/GeoReSeT-Corpus-Assessment/%jobid%.out -E georeset-logs/GeoReSeT-Corpus-Assessment/%jobid%.err \
  "bash <code>/scripts/g5k/knn.sh ablate-knn --pool eunis/sentences/yes/lfm25"
```

**Results** (December 2026, all eight pools; numbers on the
[card](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-Corpus-Assessment#noise-filters)).
On level-1 macro F1, against matched controls, after Holm:

- Most raw changes are explained by the size and mix of the drop: the effect is far
  smaller than the change, and the LLM label already removes most flagged text (the
  cheap flags hit far fewer sentences in the `yes` pools).
- `short` helps in every `no` pool scored by the LLM (+0.3 to +0.6 points) and in the
  nearest neighbours' answers on two of them; never significant in `yes` pools.
- `coarse_place` helps the LLM on the EUNIS `yes` pools (+0.3) but hurts the nearest
  neighbours' answers on the EUNIS `no` pools (−1.3 to −1.4).
- `disagreement` hurts in three `no` pools (−0.6 to −1.6 for the LLM): sentences the two
  rounds disagree on are easier than their stratum, not noise.
- `repeated` helps once (WorldCover `no` Gemma, +0.6). `marketing` hurts slightly in the
  WorldCover `no` pools. `boilerplate`, `listing`, `reference` and `indoor_terms` show no
  effect worth a tenth of a point.
- Searching the neighbours again changes none of this: with 10 control draws per arm, no
  rerun effect on level-1 macro F1 is significant.

## Photo evals on the photos dataset's flags

The published photo answers (both captioners, EUNIS and WorldCover; the LLM's and kNN's at
k = 10) scored again on subsets picked by the `flags` table of the
[photos dataset](https://huggingface.co/datasets/NoeFlandre/GeoReSeT-geotagged-photos)
(`photo_flags`). Nothing is answered or searched again; the numbers go into the root card's
"Photo flags" section, with the JSON at `photo_flags/results.json`.

- **360° and flat**, Mapillary photos only: the photos flagged `is_360` against the flat
  ones, raw; with the flat photos reweighted to the 360s' mix of level-1 gold classes; and
  only in the H3 cells (resolution 5) that hold both kinds, each cell's flat photos weighted
  as its 360s. Each group is resampled on its own (1,000 resamples).
- **Location flags** (`bad_location`, `coarse_location`, `stacked_location`, `at_sea`,
  `aircraft_view`, `not_photo`, `bad_timestamp`): each flag's photos dropped, against
  random and matched controls, with the noise-filter audit's `ablation.rescore` (strata:
  platform and level-1 gold classes); and the flagged photos alone against as many
  unflagged photos per stratum (1,000 matched draws, 1,000 resamples).

```bash
uv run georeset-assess photo-flags --snapshot /tmp/photo-flags --out /tmp/photo-flags.json
uv run georeset-assess photo-flags-card --snapshot /tmp/photo-flags-card --results /tmp/photo-flags.json
```

It reads about 400 MB (the photo pools' answers and the `flags` table), records both
datasets' revisions in the JSON, and takes about 45 minutes on 4 CPU cores. Then
`photo-flags-card` splices the section before the Limitations and opens a pull request on the dataset
with the card and the JSON, for its owner to merge.

## Land-use comparison

The same run on the two pools of the default round, and on the yes pool of the
Gemma round, to see whether the labelling changes the downstream scores. Only
the pool differs: the source, model, prompt, sample size and seed are identical.
Each run has its own root on the home compute site: one for LFM yes, one for LFM
no and one for Gemma yes. Each root keeps its own order, queue, results and
final. The code and the model live once in the first root; the other roots link
to them.

The LFM no pool was published without nearest-neighbour results, so the root
README gives it the model experiment only and leaves experiments 2 and 3 out.

Unparsable or truncated answers count as empty predictions, and the reason is
recorded.

## Labelling rounds: the yes pool of each round

Each round picks its own yes pool, with the same rules, seed and sample size, so
only the labeller differs. Gemma's 4,652,060 failed rows (mostly unclosed
thinking) are not in its pool.

| | LFM (`lfm25-dspark-p2fb4856`) | Gemma (`gemma4-e4b-p2fb4856`) |
|---|---|---|
| Yes sentences in the round | 31,942,259 | 34,681,125 |
| Sentences in the pool | 2,031,536 | 2,228,299 |
| Sample | 100,000 | 100,000 |
| Truncated answers in the sample | not recorded | 324 |

Model scores on the 100,000 sample (micro / macro F1):

| Level | LFM yes | Gemma yes | LFM baseline | Gemma baseline |
|---|---|---|---|---|
| 1 | 0.354 / 0.207 | 0.351 / 0.206 | 0.320 / 0.041 | 0.318 / 0.041 |
| 3 | 0.201 / 0.015 | 0.194 / 0.015 | 0.304 / 0.003 | 0.302 / 0.003 |

The two rounds score within 0.01 of each other at both levels.

The LFM pool was rebuilt at v2.2 and is identical to the v2.1 pool it was scored
on: same ids, polygons and gold codes.
## Pinned inputs

All in `settings.py`: source dataset revision `2d89d7c` (v2.2), model
`Qwen/Qwen3.5-9B` at `c202236` (bfloat16), `vllm==0.34.0` (locked in `uv.lock`,
extra `gpu`), seed 42.

Prompt and model were chosen on the first 1,000 sentences. Micro F1 at level
3: LFM3-1.7B with prompt v1 0.097, with v2 0.160; Qwen3.5-9B with v2 0.159,
but 0.352 at level 1 against 0.220. Gemma 4 26B-A4B with v2 scored close to
Qwen (0.331 at level 1) and needs 80 GB GPUs.
## Nearest-neighbour test

A second test of the corpus, with no language model. Each sentence's H3 cell
has a resolution-2 parent (about 87,000 km²); a seeded 20% of those parents
are test regions. Test sentences are the 100,000 LLM-eval sentences inside
test regions; neighbours are every pool sentence outside them, minus any
sentence whose text also appears in test. Vectors are the corpus's own
`harrier-oss-v1-0.6b` embeddings, so nothing is embedded again. A test
sentence takes every class held by at least half of its k nearest neighbours
(cosine), or the most held class, for k in 1, 5, 10, 25 and 50; scoring is the
same as for the LLM.

```bash
# Home site, one job after the other, each appending to the default root
bash <code>/scripts/g5k/run.sh knn-vectors
# GPU job: embed the pool texts the corpus has no vector for (a no-op when none)
bash <code>/scripts/g5k/run.sh knn-embed --model-dir <harrier>
bash <code>/scripts/g5k/run.sh knn
```

`knn` refuses to run while any test sentence has no vector, so a skipped
`knn-embed` cannot shrink the test set unnoticed.

## Nearest neighbours per place

Experiment 3 repeats the same split and vote per place: a place is one polygon,
its vector the re-normalised mean of all its sentences' vectors. Test places are
the polygons of experiment 2's test sentences, rebuilt from every pool sentence
they have in the test regions; neighbour places come from the other regions,
and a test polygon is never a neighbour. Scores are given for all places and by
sentences per place (1, 2–4, 5–19, 20+), for every k.

```bash
bash <code>/scripts/g5k/run.sh knn-places
```

`finalize` and `publish` (also through `run.sh`) add a section, the files and,
for experiment 2, the split map, for each of `<root>/knn` and
`<root>/knn_places` that exists.

## Location only

Do the nearest neighbours read the text, or the place? Similar texts often come
from nearby places, which share their land. This baseline (`location`) repeats
experiments 2 and 3 with the text never read: a text's vector is its point on
the unit sphere, at the centre of its H3 resolution-5 cell (about 9 km across:
every pool keeps the cell, not always the coordinates), so its nearest
neighbours are the training texts closest on the map (great-circle distance; a
k-d tree, exact, on the CPU). Texts of one cell share a point, and the search
breaks their ties in a fixed order. Everything else is the text test's: the same test texts, training pool
and held-out regions, so the closest neighbours lie outside the test text's
region too, the same copy rule, vote, k values and scores. Each row keeps its
own point, even when another row elsewhere has the same text. The photo pools
kept on Grid'5000 hold places but no captions, so for photos no training photo
is dropped as a copy of a test caption. A place's point is the mean
of its texts' points, normalised again.

1. **Search** (`knn_geo.sh --pool <folder>`, one CPU job per run root, minutes):
   stages the root's order, legend and pool in node storage (`POOL` as for
   `knn.sh`), runs `knn-geo`, and commits `<folder>/location/` (and, for
   sentence pools, `<folder>/location_places/`): predictions, metrics and a
   summary with the median distance to the closest training text. Nothing comes
   back to the home but the logs.
2. **Card** (`georeset-assess location-card --snapshot <dir>`, any machine): reads
   the text and location answers of every pool, writes `gap.parquet` beside each
   (per level and metric: each method at its own best k, text minus location,
   with a 95% paired bootstrap interval over the same test texts), and adds the
   "Location only" section and a `location-<eval>-gap` config to the root card,
   in one commit.

```bash
GR_ROOT=<root> POOL=<pool.parquet, if not in the root> oarsub -q abaca \
  -p "gpu_count=0 AND memnode>=65536" -l nodes=1,walltime=1:00 -n gr-knn-geo \
  -O georeset-logs/GeoReSeT-Corpus-Assessment/%jobid%.out -E georeset-logs/GeoReSeT-Corpus-Assessment/%jobid%.err \
  "bash <code>/scripts/g5k/knn_geo.sh --pool eunis/sentences/yes/lfm25"
```
## Translated sentences

Every run above reads sentences written in English (`translation = original`). The
translated runs read the others: sentences the corpus machine-translated into English
with NLLB-200 3.3B (`translation = nllb`), whose English (`text_en`) becomes the
sentence the model reads. The original sentence and its NLLB source language are kept
as `source_text` and `language`. Everything else is the run's usual pipeline: the yes
pool of a labelling round, one polygon, the gold, the sampler (seed 42, 100,000
sentences), the model, the prompt, both nearest-neighbour experiments and the scores.

Translated sentences come from other places than English ones. Each translated run
therefore has a matched run: English sentences of the same pool rules from the H3
cells of the translated sample, in the same round-robin order (`matched_order`). Both
are scored per source language too, for the eight most common languages
(`languages.parquet`, and `knn/languages.parquet` for the neighbours).

| Folder | Sentences | Map |
|---|---|---|
| `eunis/sentences/translated/{lfm,gemma}` | translated | EUNIS |
| `eunis/sentences/matched/{lfm,gemma}` | English, same cells | EUNIS |
| `worldcover/sentences/translated/{lfm,gemma}` | translated | WorldCover |
| `worldcover/sentences/matched/{lfm,gemma}` | English, same cells | WorldCover |

Neighbour vectors come from the corpus: `embeddings_en/` (keyed by the SHA-256 of
`text_en`) for translated sentences, `embeddings/` for English ones; the texts without
one (Gemma's yes sentences that LFM did not mark) are embedded in the job with the
same model. A translated EUNIS pool holds about 15 million sentences, so its
neighbours run in node-local storage on a large GPU (`scripts/g5k/knn.sh`), and the
search scores the keys a slice at a time.

```bash
# A whole abaca CPU node with a few hundred GB of memory: one local copy of the
# corpus (snapshot of data/, labels/<round>/decisions.parquet and polygons/), then
# both roots of one round and task
georeset-assess prepare-translated --source <copy> --round <round> --task eunis \
  --translated <node>/tr-eu-tr-lfm --matched <node>/tr-eu-en-lfm
# The EUNIS pools (several GB) are kept off the homes, for example on another
# site's home; each root's order, legend and record go to every site, with
# code -> ../<code>, env and model -> ../gr-eval/*, and a HOLD file at home so the
# controller scores but does not publish
GR_ROOT=<root> bash <root>/code/scripts/g5k/controller.sh
GR_ROOT=<root> POOL=<host>:<pool.parquet> bash <root>/code/scripts/g5k/knn.sh
# Once both are in: score and publish each root (one commit each), then the card
GR_ROOT=<root> bash <root>/code/scripts/g5k/run.sh finalize
GR_ROOT=<root> bash <root>/code/scripts/g5k/run.sh publish
georeset-assess card-translated --root <root> [--root <root> ...] --snapshot <dir> \
  --english eunis/sentences/yes/lfm25 --english eunis/sentences/yes/gemma4 \
  --english worldcover/sentences/yes/lfm25 --english worldcover/sentences/yes/gemma4
```

Workers are named after their run (`gr-w-<cluster>.<root>`), so the controllers of
runs going on at the same time each see and cancel only their own.
