"""The root README: the land signal in a text, the headline results, how to use the data, the method."""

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
from georeset_corpus_assessment.comparison.headline import headline_tables, takeaways
from georeset_corpus_assessment.comparison.labellers import relevance_section, shared_section
from georeset_corpus_assessment.comparison.landscape_sections import landscape_section
from georeset_corpus_assessment.comparison.results import results_section
from georeset_corpus_assessment.comparison.splicing import folded, folded_section, pending_section
from georeset_corpus_assessment.configs import listing
from georeset_corpus_assessment.embedding import MODEL_ID as EMBEDDING_MODEL
from georeset_corpus_assessment.knn import KS, SPLIT_RESOLUTION, TEST_SHARE, VOTE_SHARE
from georeset_corpus_assessment.metrics import CONFIDENCE, RESAMPLES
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
    """Return the root README: what it measures, the headline results, how to use it, the method.

    The card is short on purpose: the question and what answers it, two tables of the
    best pool of each eval against the majority-class and location-only baselines, the
    takeaways, how to load the data, its layout, then the method in brief. Every full
    table and map is folded under "Detailed results". ``pending`` lists the runs not
    published yet, one line each; none hides the section. ``extras`` are whole ``## ``
    sections written by other runs, such as the location-only baseline: each is kept,
    folded, in ``ANALYSES`` order. The configs list the folder tables among ``files``,
    the dataset's files, or by default those of ``pools``.
    """
    configs = listing(_pool_files(pools) if files is None else files)
    texts = sum(pool.summary.sentences for pool in pools)
    added = "".join(f"\n{folded_section(section)}\n" for section in _ordered(extras))
    body = f"""
# GeoReSeT Corpus Assessment

**How much does a short text say about the land at its place?** This dataset measures the land signal in geolocated text: sentences of the [GeoReSeT Corpus](https://huggingface.co/datasets/{settings.SOURCE_DATASET}), each tied to an OpenStreetMap polygon, and captions of [GeoReSeT geotagged photos](https://huggingface.co/datasets/{settings.PHOTO_DATASET}). Each text is set against two independent maps at its place, [EUNIS habitats]({LEGEND_RECORD}) in Europe and [ESA WorldCover 2021]({WORLDCOVER_RECORD}) worldwide, and two predictors that read only the text try to name the classes there: nearest neighbours over text embeddings, and a zero-shot language model. Their F1, set against a majority-class baseline and a location-only baseline that never reads the text, is the signal. The predictors are probes of the text, not the object of the evaluation.

From a text to the EUNIS habitat and the WorldCover land cover at its place:

![The evaluation: corpus sentences and photo captions go to two predictors, nearest neighbours and a language model; their classes are checked against the EUNIS or WorldCover map at the text's place, and F1 with 95% intervals scores the match.]({HERO})

*Figure: the evaluation, step by step; [How the evaluation works](#how-the-evaluation-works) gives each step.*

- **Texts:** {texts:,} scored texts in {len(pools)} pools of up to {settings.LIMIT:,}, at Corpus tag `{settings.SOURCE_DATASET_TAG}` and photos tag `{settings.PHOTO_DATASET_TAG}`. {_pinned_line()}
- **Targets:** EUNIS habitats, a three-level class tree scored at each level, and WorldCover land cover, one level.
- **Predictors:** nearest neighbours over [`{EMBEDDING_MODEL}`](https://huggingface.co/{EMBEDDING_MODEL}) embeddings, learning from texts of other regions; [`{settings.MODEL_ID}`](https://huggingface.co/{settings.MODEL_ID}), zero-shot.
- **Baselines:** the majority class; nearest neighbours by location alone, which never read the text.
- **Scores:** micro and macro F1 with 95% bootstrap intervals; every answer and score is in the dataset.

## Results

Level-1 F1 (0 to 1, higher is better) of the best pool of each eval, the one where the language model scores highest. *Words add* is nearest neighbours by text minus by location, on the same test texts, with its 95% paired bootstrap interval: what the words say beyond where the text is.

{headline_tables(pools)}

{takeaways(pools)}

## Using the data

```python
from datasets import load_dataset

scores = load_dataset("{settings.RESULTS_DATASET}", split="train")  # the `results` config
answers = load_dataset("{settings.RESULTS_DATASET}", "llm_predictions", split="train")
eunis = answers.filter(lambda row: (row["task"], row["pool"], row["labelling_round"]) == ("eunis", "yes", "{settings.DEFAULT_ROUND}"))
```

Three configs:

- `results` (the default): every score in one table, one row per pool, `method` (`llm` for the language model, `knn` for nearest neighbours per text, `knn_places` for nearest neighbours per place), `k` (empty for `llm`) and `level`, with the `texts` scored, micro and macro F1 with the ends of their {CONFIDENCE:.0%} interval (`_low`, `_high`: percentiles of {RESAMPLES:,} bootstrap resamples of the texts scored), the same for the `baseline` (always the most common true class, named in `baseline`), and `labels`, the number of classes macro F1 averages over (every class in the truth or the answers at that level). `texts` is the whole sample for `llm`; `knn` and `knn_places` score only their test texts or places, those in the {TEST_SHARE:.0%} of held-out regions{_test_texts(pools)}.
- `llm_predictions`: the language model's answer to every text.
- `knn_predictions`: the nearest neighbours' answer to every test text.

Every row starts with the columns that name its pool and inputs: `task`, `unit`, `pool` (empty for photos), `labelling_round` (sentences) or `captioner` (photos), `source_dataset` and `source_revision`, `model` and `model_revision` (the model that answers). To read many files, download the repository once with `snapshot_download` and read them locally.

## Dataset structure

One folder per pool, `<task>/sentences/<pool>/<labeller>/` or `<task>/photos/<captioner>/`: for example `eunis/sentences/yes/lfm25/` holds the EUNIS eval of the sentences LFM2.5-2.6B labelled as describing land use, and `worldcover/photos/gemma4/` the WorldCover eval of the Gemma 4 captions. Each folder has its card and `summary.json`, then one subfolder per method, each with its answers (`predictions.parquet`) and scores (`metrics.parquet`): `llm/` the language model, `knn/` and `knn_places/` the nearest neighbours per text and per place, `location/` and `location_places/` the same by location only. `analyses/` holds the slices (scores by source, noise filters, landscape score, shared sentences) and `assets/` the folder's maps; each folder card lists its files. `results/` holds the default config; `assets/` the figures of this card.

{_structure(pools)}

## How the evaluation works

- **Texts.** {_texts_line()}
- **Truth.** A sentence's truth is every class covering at least 10% of its place's polygon; a photo's is the class of the pixel under it.
- **Sample.** {settings.LIMIT:,} texts per pool, spread over the map: H3 cells (resolution 5) take turns in a fixed random order (seed {settings.SEED}).
- **Nearest neighbours.** Each test text takes the classes of its k most similar texts from other regions (H3 resolution {SPLIT_RESOLUTION}, {TEST_SHARE:.0%} of regions held out), by [`{EMBEDDING_MODEL}`](https://huggingface.co/{EMBEDDING_MODEL}) embeddings; a class wins with {VOTE_SHARE:.0%} of the votes. k in {", ".join(str(k) for k in KS)}; the tables show the best. Per place, a polygon's texts are pooled into one vector.
- **Location only.** The same test with the text never read: each test text takes the classes of the k training texts closest on the map. The gap to nearest neighbours by text is what the words add.
- **Language model.** Zero-shot, the full class list in the prompt, greedy decoding (`{settings.MODEL_ID}` at `{settings.MODEL_REVISION[:7]}`, `{settings.ENGINE}`).
- **Majority class.** Always answers the most common true class of the texts scored.
- **Scores.** Micro F1 pools every answer; macro F1 averages over classes, so rare classes count as much as common ones. Intervals: {RESAMPLES:,} bootstrap resamples of the texts; overlapping intervals are not told apart.
- **Models.** Folders and the `captioner` column name the labelling and captioning models by alias: {glossary(["gemma4", "lfm25", "lfm3_vl"])}, at the revisions the source datasets' cards give.

## Detailed results

Every table behind the results, and the analyses run on the published answers, each folded under its question.

{_more_results(pools)}
{added}{pending_section(pending)}
## Limitations

- **The truth is a model too.** Both maps classify satellite data, with their own errors, and a polygon is larger than what one sentence speaks of.
- **Two probes of the signal.** One language model with one prompt, zero-shot, and one embedding model; other predictors may find more, so the scores are a lower bound on what a text says.
- **English text, uneven coverage.** Places with few texts stay thin; translated runs cover the other languages.
- **Nearest-neighbour k** is chosen on the test set; every k is in the `results` config.
- **Pinned inputs.** The scores describe Corpus `{settings.SOURCE_DATASET_TAG}` and photos `{settings.PHOTO_DATASET_TAG}`, not later releases.

## License

The results are released for research; the code is MIT ([`packages/assessment`](https://github.com/NoeFlandre/GeoReSeT/tree/main/packages/assessment)). Texts inside the predictions keep their own licenses: see the [corpus card](https://huggingface.co/datasets/{settings.SOURCE_DATASET}) and the [photo dataset card](https://huggingface.co/datasets/{settings.PHOTO_DATASET}). The [EUNIS habitat maps](https://zenodo.org/records/16985100) and ESA WorldCover 2021, which give the truth classes, are under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (WorldCover: © ESA WorldCover project 2021, contains modified Copernicus Sentinel data (2021) processed by the ESA WorldCover consortium). To have a text removed, open a discussion on this repository.

## Changelog

Each Hub tag and its [code release](https://github.com/NoeFlandre/GeoReSeT/releases). From v2.0 on, each Hub tag has its own release, cut on the commit that built it; earlier rows name the release of the package's former repository, `GeoReSeT-Corpus-Assessment`, whose history is now part of GeoReSeT.

| Hub tag | Date | Change | Code release |
|---|---|---|---|
| v2.0 | 2026-12-11 | One naming across the GeoReSeT datasets: folders name models by alias (`lfm25`, `gemma4`, `lfm3_vl`), configs and figures are snake_case, the tables name the answering model `model` and `model_revision` once (`llm`, `llm_revision`, `model_id` and `dataset_revision` are gone), `CITATION.cff` and a STAC Collection at the root, every table's footer names the code commit that wrote it (`code_commit`), three configs instead of 23 (`results`, a new table of every score, then `predictions` and `knn_predictions`; every other table stays a file), a card rewritten around the land signal in a text (location-only baseline in the headline, the photo flags, no example-photo grid); also the WorldCover CC BY 4.0 credit, the photo revision sentence and the seven authors | [`assessment-v2.0`](https://github.com/NoeFlandre/GeoReSeT/releases/tag/assessment-v2.0) |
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


def _pinned_line() -> str:
    return (
        "The scores describe these releases and are not recomputed for later ones: later Corpus releases "
        "repair failed labels and add sentences, so pools drawn from them would differ; the photos and "
        "captions scored here are unchanged in later photo releases."
    )


# The analyses that other commands add to the card, in the order the card gives them.
ANALYSES = ("Translated sentences", "Location only", "Noise filters", "Photo flags", "Text quality")


def _ordered(sections: Sequence[str]) -> list[str]:
    """Return the added ``## `` sections in ``ANALYSES`` order, any other after them as given."""

    def rank(section: str) -> int:
        heading = section.strip().partition("\n")[0].removeprefix("## ")
        return ANALYSES.index(heading) if heading in ANALYSES else len(ANALYSES)

    return sorted(sections, key=rank)


def _structure(pools: list[Variant]) -> str:
    """Return the folders and the columns of the answers, each folded under its own line."""
    return _folds(
        [
            ("The folders", folders_table(pools)),
            (
                "Data fields",
                exhibit(
                    "The columns of the `llm_predictions` config:",
                    columns_table(),
                    "one row per column or group of columns, with what it holds.",
                ),
            ),
        ]
    )


def _more_results(pools: list[Variant]) -> str:
    """Return every full table and map, each folded under its own line."""
    return _folds(
        [
            ("Every pool and method, at every level", results_section(pools)),
            ("Does the land-use label matter?", relevance_section(pools)),
            ("LFM and Gemma on the same sentences", shared_section(pools)),
            ("Does a photo that shows more of the land help?", landscape_section(pools)),
            ("Scores by source and gold classes", breakdown_section(pools)),
            ("Maps", maps_section(pools)),
        ]
    )


def _folds(parts: list[tuple[str, str]]) -> str:
    return "\n".join(folded(summary, body) for summary, body in parts if body.strip())


def _test_texts(pools: list[Variant]) -> str:
    """Return the range of the nearest neighbours' test texts per pool, in brackets, or nothing."""
    counts = [max(pool.knn.metrics["sentences"].to_list()) for pool in pools if pool.knn is not None]
    return f" ({min(counts):,} to {max(counts):,} texts per pool)" if counts else ""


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


def _labellers() -> str:
    return " or ".join(settings.LABELLER_NAMES.values())


def _captioners() -> str:
    return " and ".join(name for name, _ in CAPTIONERS.values())
