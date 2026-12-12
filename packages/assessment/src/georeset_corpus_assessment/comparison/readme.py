"""The root README: the question, the headline results, how to use the data, the method."""

from __future__ import annotations

from typing import TYPE_CHECKING

from georeset_common.layout import glossary

from georeset_corpus_assessment import settings
from georeset_corpus_assessment.card import (
    LEGEND_RECORD,
    WORLDCOVER_RECORD,
    columns_table,
    exhibit,
    front_matter,
)
from georeset_corpus_assessment.comparison.by_source import breakdown_section
from georeset_corpus_assessment.comparison.folders import (
    folder_files,
    folders_table,
    maps_section,
)
from georeset_corpus_assessment.comparison.headline import headline_table, takeaways
from georeset_corpus_assessment.comparison.labellers import relevance_section, shared_section
from georeset_corpus_assessment.comparison.landscape_sections import landscape_section
from georeset_corpus_assessment.comparison.results import results_section
from georeset_corpus_assessment.comparison.splicing import folded, folded_section, pending_section
from georeset_corpus_assessment.configs import listing
from georeset_corpus_assessment.embedding import MODEL_ID as EMBEDDING_MODEL
from georeset_corpus_assessment.knn import KS, SPLIT_RESOLUTION, TEST_SHARE, VOTE_SHARE
from georeset_corpus_assessment.metrics import RESAMPLES
from georeset_corpus_assessment.photos import CAPTIONERS
from georeset_corpus_assessment.publish import (
    HERO,
)

if TYPE_CHECKING:
    from collections.abc import Collection, Sequence

    from georeset_corpus_assessment.comparison.pools import Variant


def render_comparison(
    pools: list[Variant],
    pending: Sequence[str] = (),
    extras: Sequence[str] = (),
    files: Collection[str] | None = None,
) -> str:
    """Return the root README: the question, the headline results, how to use it.

    The card is short on purpose: the purpose, one table of the best pool of each
    eval, the takeaways, then the method in brief. Every full table and map is
    folded under "More results". ``pending`` lists the runs not published yet, one
    line each; none hides the section. ``extras`` are whole ``## `` sections
    written by other runs, such as the text quality audit: each is kept, folded.
    The configs list the folder tables among ``files``, the dataset's files, or by
    default those of ``pools``.
    """
    configs = listing(_pool_files(pools) if files is None else files)
    texts = sum(pool.summary.sentences for pool in pools)
    added = "".join(f"\n{folded_section(section)}\n" for section in extras)
    body = f"""
# GeoReSeT Corpus Assessment

How a text is scored, from the text to the land-cover map at its place:

![The eval: corpus sentences and photo captions go to a predictor (LLM or nearest neighbours) and to the land-cover map at their place (EUNIS or WorldCover); F1 with 95% intervals compares the two, per source, place, label and language.]({HERO})

*Figure: the eval, step by step; [How it works](#how-it-works) gives the details of each step.*

> **Can a language model tell what the land looks like from one sentence, or one photo caption, about a place?** {texts:,} graded answers from {len(pools)} runs, scored against two land-cover maps.

[GeoReSeT](https://huggingface.co/datasets/{settings.SOURCE_DATASET}) collects texts tied to places on Earth: sentences from OpenStreetMap and the web, and captions of [geotagged photos](https://huggingface.co/datasets/{settings.PHOTO_DATASET}). This dataset measures how much those texts say about the land there. A language model, [`{settings.MODEL_ID}`](https://huggingface.co/{settings.MODEL_ID}), reads one text and names the land classes of its place; a nearest-neighbour method does the same with no language model. Both are scored against two independent maps: [EUNIS habitats]({LEGEND_RECORD}) for Europe and [ESA WorldCover 2021]({WORLDCOVER_RECORD}) for the world.

## Results

F1 at level 1 (0 to 1, higher is better) of the best pool of each eval, with 95% bootstrap intervals. The baseline always answers the most common true class.

{_releases_line()}

{headline_table(pools)}

*Table: one row per eval, its best pool in italics; each cell is F1 at level 1 (0 to 1) with its 95% bootstrap interval in brackets.*

{takeaways(pools)}

## Quick start

```python
from datasets import load_dataset

scores = load_dataset("{settings.RESULTS_DATASET}", "results", split="train")
answers = load_dataset("{settings.RESULTS_DATASET}", "predictions", split="train")
eunis = answers.filter(lambda row: (row["task"], row["pool"], row["labelling_round"]) == ("eunis", "yes", "{settings.DEFAULT_ROUND}"))
```

Three configs:

- `results` (the default): every score in one table, one row per run, `method` (`llm` for the language model, `knn` for nearest neighbours, `knn_places` for nearest neighbours split by place), `k` (empty for `llm`) and `level`, with `texts` scored, micro and macro F1 with their 95% intervals (`_low`, `_high`), and the same for the `baseline` class.
- `predictions`: the language model's answer to every text.
- `knn_predictions`: the nearest neighbours' answer to every test text.

Every row starts with the columns that name its run and inputs: `task`, `unit`, `pool` (empty for photos), `labelling_round` (sentences) or `captioner` (photos), `source_dataset` and `source_revision`, `model` and `model_revision` (the model that answers). One folder per run, each with its own card; the other tables of a run (neighbours, scores by source, language, place size or landscape score, the ablations) are files in its folder. To read many files, download the repository once with `snapshot_download` and read them locally.

## How it works

- **Texts.** {_texts_line()}
- **Truth.** A sentence's truth is every class covering at least 10% of its place's polygon; a photo's is the class of the pixel under it.
- **Sample.** {settings.LIMIT:,} texts per pool, spread over the map: H3 cells (resolution 5) take turns in a fixed random order (seed {settings.SEED}).
- **Models.** Folders and the `captioner` column name the labelling and captioning models by alias: {glossary(["gemma4", "lfm25", "lfm3_vl"])}, at the revisions the source datasets' cards give.
- **Language model.** Zero-shot, the full class list in the prompt, greedy decoding (`{settings.MODEL_ID}` at `{settings.MODEL_REVISION[:7]}`, `{settings.ENGINE}`).
- **Nearest neighbours.** Each test text takes the classes of its k most similar texts from other regions (H3 resolution {SPLIT_RESOLUTION}, {TEST_SHARE:.0%} of regions held out), by [`{EMBEDDING_MODEL}`](https://huggingface.co/{EMBEDDING_MODEL}) embeddings; a class wins with {VOTE_SHARE:.0%} of the votes. k in {", ".join(str(k) for k in KS)}; the table shows the best.
- **Scores.** Micro F1 pools every answer; macro F1 averages over classes, so rare classes count as much as common ones. EUNIS is a three-level tree, scored at every level; WorldCover has one level. Intervals: {RESAMPLES:,} bootstrap resamples of the texts; overlapping intervals are not told apart.

## More results

{_more_results(pools)}
{added}{pending_section(pending)}
## Limitations

- **The truth is a model too.** Both maps classify satellite data, with their own errors, and a polygon is larger than what one sentence speaks of.
- **One model, one prompt**, zero-shot. Other models or prompts may score differently.
- **English text, uneven coverage.** Places with few texts stay thin; translated runs cover the other languages.
- **Nearest-neighbour k** is chosen on the test set; every k is in each folder's card.

## License

Results and code are released for research; the code is MIT ([`packages/assessment`](https://github.com/NoeFlandre/GeoReSeT/tree/main/packages/assessment)). Texts inside the predictions keep their own licenses: see the [corpus card](https://huggingface.co/datasets/{settings.SOURCE_DATASET}) and the [photo dataset card](https://huggingface.co/datasets/{settings.PHOTO_DATASET}). The [EUNIS habitat maps](https://zenodo.org/records/16985100) and ESA WorldCover 2021, which give the truth classes, are under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (WorldCover: © ESA WorldCover project 2021, contains modified Copernicus Sentinel data (2021) processed by the ESA WorldCover consortium). To have a text removed, open a discussion on this repository.

## Changelog

Each Hub tag and its [code release](https://github.com/NoeFlandre/GeoReSeT/releases). From v2.0 on, each Hub tag has its own release, cut on the commit that built it; earlier rows name the release of the package's former repository, `GeoReSeT-Corpus-Assessment`, whose history is now part of GeoReSeT.

| Hub tag | Date | Change | Code release |
|---|---|---|---|
| v2.0 | 2026-12-11 | One naming across the GeoReSeT datasets: folders name models by alias (`lfm25`, `gemma4`, `lfm3_vl`), configs and figures are snake_case, the tables name the answering model `model` and `model_revision` once (`llm`, `llm_revision`, `model_id` and `dataset_revision` are gone), `CITATION.cff` and a STAC Collection at the root, every table's footer names the code commit that wrote it (`code_commit`), three configs instead of 23 (`results`, a new table of every score, then `predictions` and `knn_predictions`; every other table stays a file); also the WorldCover CC BY 4.0 credit, the photo revision sentence and the seven authors | [`assessment-v2.0`](https://github.com/NoeFlandre/GeoReSeT/releases/tag/assessment-v2.0) |
| v1.4 | 2026-12-10 | The Results say which corpus and photo releases the scores describe | v1.0.0 |
| v1.3 | 2026-12-09 | Every table and figure of the card has an intro sentence and a caption with its units | v1.0.0 |
| v1.2 | 2026-12-09 | One config per kind of table instead of one per file, each row tagged with its folder and inputs (source dataset and revision, labelling round or captioner, language model and revision); the per-file configs are gone | v1.0.0 |
| v1.1 | 2026-12-04 | Record each sentence pool's corpus revision and full pool size | v1.0.0 |
| v1.0 | 2026-12-02 | Publish the land-use pools, the labelling comparison and the comparison card | none |

*Table: one row per Hub tag, newest first; dates are UTC, as YYYY-MM-DD.*

## Citation

```bibtex
@misc{{flandre2026georesetassessment,
  author       = {{Flandre, No{{\\'e}} Y. and Aniraj, Ananthu and Marcos, Diego and Interdonato, Roberto and Riffaud de Turckheim, Hugo and Beery, Sara and Lobry, Sylvain}},
  title        = {{GeoReSeT Corpus Assessment}},
  year         = {{2026}},
  publisher    = {{Hugging Face}},
  howpublished = {{\\url{{https://huggingface.co/datasets/{settings.RESULTS_DATASET}}}}}
}}
```
"""
    return front_matter(configs) + body


def _pool_files(pools: list[Variant]) -> list[str]:
    return [path for pool in pools for path in folder_files(pool)]


def _releases_line() -> str:
    return (
        f"These results describe the corpus at tag `{settings.SOURCE_DATASET_TAG}` and the photos at tag "
        f"`{settings.PHOTO_DATASET_TAG}`, the revisions pinned in [How it works](#how-it-works); they are not "
        "recomputed for later releases. Corpus v4.0 repairs the labels that failed and labels the texts left "
        "unsplit, so pools drawn from it would hold more sentences; the photos and captions scored here are "
        "unchanged in later photo releases."
    )


def _texts_line() -> str:
    return (
        f"English corpus sentences from [`{settings.SOURCE_DATASET}`]"
        f"(https://huggingface.co/datasets/{settings.SOURCE_DATASET}) at tag "
        f"`{settings.SOURCE_DATASET_TAG}` (revision "
        f"`{settings.SOURCE_DATASET_REVISION[:7]}`, unless the folder table names "
        "another), linked to one OpenStreetMap polygon and split by a labelling model "
        f"({_labellers()}) into those that describe land use (`yes`) and the others "
        "(`no`); the same sentences machine-translated from other languages; and "
        f"captions by {_captioners()} of the same photos, from "
        f"[`{settings.PHOTO_DATASET}`](https://huggingface.co/datasets/{settings.PHOTO_DATASET}) "
        f"at tag `{settings.PHOTO_DATASET_TAG}` (revision "
        f"`{settings.PHOTO_DATASET_REVISION[:7]}`). The photo results were computed at revision "
        f"`{settings.PHOTO_RESULTS_REVISION}`, which the folder table names; the history rewrite of "
        f"`{settings.PHOTO_DATASET_TAG}` removed that revision, and its captions are the ones at "
        f"`{settings.PHOTO_DATASET_TAG}`."
    )


def _more_results(pools: list[Variant]) -> str:
    """Return every full table and map, each folded under its own line."""
    parts = [
        ("Every pool and method, at every level", results_section(pools)),
        ("Does the land-use label matter?", relevance_section(pools)),
        ("LFM and Gemma on the same sentences", shared_section(pools)),
        ("Does a photo that shows more of the land help?", landscape_section(pools)),
        ("Scores by source and gold classes", breakdown_section(pools)),
        ("The folders", folders_table(pools)),
        ("Maps", maps_section(pools)),
        (
            "Data fields",
            exhibit(
                "The columns of the `predictions` config:",
                columns_table(),
                "one row per column or group of columns, with what it holds.",
            ),
        ),
    ]
    return "\n".join(folded(summary, body) for summary, body in parts if body.strip())


def _labellers() -> str:
    return " or ".join(settings.LABELLER_NAMES.values())


def _captioners() -> str:
    return " and ".join(name for name, _ in CAPTIONERS.values())
