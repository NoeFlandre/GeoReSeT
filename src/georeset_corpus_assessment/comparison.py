"""The root card of the assessment dataset: what it is, how each eval works, results.

Every published pool has a place: EUNIS and WorldCover, on corpus sentences and on
photo captions. The card reads like a dataset paper in short: a summary, how to load
the data, the method, the results, the limitations and how to cite it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import polars as pl

from georeset_corpus_assessment import settings
from georeset_corpus_assessment.breakdown import (
    ALL_SOURCES,
    BREAKDOWN_DIR,
    BY_SOURCE,
    GOLD_LABELS,
)
from georeset_corpus_assessment.card import (
    EVALS,
    LEGEND_RECORD,
    MEANING,
    SENTENCES,
    WORLDCOVER_RECORD,
    columns_table,
    eval_heading,
    front_matter,
    markdown_table,
    pool_name,
    scored,
)
from georeset_corpus_assessment.embedding import MODEL_ID as EMBEDDING_MODEL
from georeset_corpus_assessment.knn import KS, SPLIT_RESOLUTION, TEST_SHARE, VOTE_SHARE
from georeset_corpus_assessment.landscape import (
    EXAMPLES_CREDITS,
    EXAMPLES_FIGURE,
    LANDSCAPE_CLASSES,
    LANDSCAPE_CLASSES_FIGURE,
    LANDSCAPE_DIR,
    LANDSCAPE_FIGURE,
    LANDSCAPE_GOLD,
    LANDSCAPE_SCORES,
    SCORE_MODEL,
    class_f1,
    class_name,
    frequent_classes,
    shrinking_class,
    tenth_change,
    third_change,
    third_micro_f1,
)
from georeset_corpus_assessment.metrics import RESAMPLES
from georeset_corpus_assessment.photos import CAPTIONERS
from georeset_corpus_assessment.publish import (
    HERO,
    KNN_DIR,
    KNN_MAP,
    MAP,
    PLACES_DIR,
    POLYGON_MAP,
    variant_prefix,
)
from georeset_corpus_assessment.shared import SHARED_DIR, SHARED_SCORES

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from georeset_corpus_assessment.breakdown import Breakdown
    from georeset_corpus_assessment.card import KnnResults, PlaceResults
    from georeset_corpus_assessment.landscape import Landscape
    from georeset_corpus_assessment.scoring import Summary

CONFIG_FILES = (
    ("predictions", "predictions.parquet"),
    ("metrics", "metrics.parquet"),
    ("knn-predictions", f"{KNN_DIR}/predictions.parquet"),
    ("knn-neighbours", f"{KNN_DIR}/neighbours.parquet"),
    ("knn-metrics", f"{KNN_DIR}/metrics.parquet"),
    ("knn-regions", f"{KNN_DIR}/regions.parquet"),
    ("places-predictions", f"{PLACES_DIR}/predictions.parquet"),
    ("places-metrics", f"{PLACES_DIR}/metrics.parquet"),
    ("by-source", BY_SOURCE),
    ("gold-labels", GOLD_LABELS),
    ("landscape-metrics", LANDSCAPE_SCORES),
    ("landscape-gold-labels", LANDSCAPE_GOLD),
    ("landscape-classes", LANDSCAPE_CLASSES),
    ("shared-metrics", SHARED_SCORES),
)
# Levels each task is scored at: EUNIS is a three-level tree, WorldCover is flat.
LEVELS = {"eunis": (1, 2, 3), "worldcover": (1,)}
_METRICS = ("micro", "macro")


@dataclass(frozen=True)
class Variant:
    """One pool's run: what the root card reads from it.

    ``knn`` and ``places`` are ``None`` for a run that only has the model experiment.
    ``folder`` is the pool's folder on the Hub; empty means the land-use pool's.
    ``breakdown`` holds its scores per source and gold class counts, once computed.
    ``source_revision`` is the dataset revision its texts were read at; empty means
    the pinned corpus revision.
    ``landscape`` holds a photo pool's scores per landscape-score bin, once computed.
    ``shared`` holds a sentence pool's scores on the sentences its sample shares
    with the other labeller's, once computed.
    """

    landuse: str
    metrics: pl.DataFrame
    summary: Summary
    pool: int
    knn: KnnResults | None = None
    places: PlaceResults | None = None
    labelling_round: str = settings.DEFAULT_ROUND
    polygon_map: bool = False
    folder: str = ""
    task: str = "eunis"
    unit: str = "sentence"
    captioner: str = ""
    sentences: str = "original"
    breakdown: Breakdown | None = None
    source_revision: str = ""
    landscape: Landscape | None = None
    shared: pl.DataFrame | None = None

    @property
    def prefix(self) -> str:
        """Return the pool's folder, ending with a slash."""
        return self.folder or variant_prefix(self.landuse, self.labelling_round)


def render_comparison(pools: list[Variant], pending: Sequence[str] = (), extras: Sequence[str] = ()) -> str:
    """Return the root README: the question, the headline results, how to use it.

    The card is short on purpose: the purpose, one table of the best pool of each
    eval, the takeaways, then the method in brief. Every full table and map is
    folded under "More results". ``pending`` lists the runs not published yet, one
    line each; none hides the section. ``extras`` are whole ``## `` sections
    written by other runs, such as the text quality audit: each is kept, folded.
    """
    configs = "".join(configs_for(pool) for pool in pools)
    texts = sum(pool.summary.sentences for pool in pools)
    added = "".join(f"\n{folded_section(section)}\n" for section in extras)
    body = f"""
# GeoReSeT Corpus Assessment

![The eval: corpus sentences and photo captions go to a predictor (LLM or nearest neighbours) and to the land-cover map at their place (EUNIS or WorldCover); F1 with 95% intervals compares the two, per source, place, label and language.]({HERO})

> **Can a language model tell what the land looks like from one sentence, or one photo caption, about a place?** {texts:,} graded answers from {len(pools)} runs, scored against two land-cover maps.

[GeoReSeT](https://huggingface.co/datasets/{settings.SOURCE_DATASET}) collects texts tied to places on Earth: sentences from OpenStreetMap and the web, and captions of [geotagged photos](https://huggingface.co/datasets/{settings.PHOTO_DATASET}). This dataset measures how much those texts say about the land there. A language model, [`{settings.MODEL_ID}`](https://huggingface.co/{settings.MODEL_ID}), reads one text and names the land classes of its place; a nearest-neighbour method does the same with no language model. Both are scored against two independent maps: [EUNIS habitats]({LEGEND_RECORD}) for Europe and [ESA WorldCover 2021]({WORLDCOVER_RECORD}) for the world.

## Results

F1 at level 1 (0 to 1, higher is better) of the best pool of each eval, with 95% bootstrap intervals. The baseline always answers the most common true class.

{headline_table(pools)}

{takeaways(pools)}

## Use it

```python
from datasets import load_dataset

answers = load_dataset("{settings.RESULTS_DATASET}", "{_config_name(pools[0])}-predictions", split="train")
```

One folder per run, each with its own card. Every file is a config named after its folder and file, slashes as hyphens: `<folder>-predictions`, `<folder>-metrics`, `<folder>-knn-predictions` and so on. To read many files, download the repository once with `snapshot_download` and read them locally.

## How it works

- **Texts.** {_texts_line()}
- **Truth.** A sentence's truth is every class covering at least 10% of its place's polygon; a photo's is the class of the pixel under it.
- **Sample.** {settings.LIMIT:,} texts per pool, spread over the map: H3 cells (resolution 5) take turns in a fixed random order (seed {settings.SEED}).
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

Results and code are released for research; the code is MIT ([GeoReSeT-Corpus-Assessment](https://github.com/NoeFlandre/GeoReSeT-Corpus-Assessment)). Texts inside the predictions keep their own licenses: see the [corpus card](https://huggingface.co/datasets/{settings.SOURCE_DATASET}) and the [photo dataset card](https://huggingface.co/datasets/{settings.PHOTO_DATASET}).

## Citation

```bibtex
@misc{{flandre2026georesetassessment,
  author       = {{Flandre, No{{\\'e}}}},
  title        = {{GeoReSeT Corpus Assessment}},
  year         = {{2026}},
  publisher    = {{Hugging Face}},
  howpublished = {{\\url{{https://huggingface.co/datasets/{settings.RESULTS_DATASET}}}}}
}}
```
"""
    return front_matter(configs) + body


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
        f"at revision `{settings.PHOTO_DATASET_REVISION[:7]}`."
    )


def folded(summary: str, body: str) -> str:
    """Return ``body`` folded under a ``summary`` line the reader clicks to open."""
    return f"<details>\n<summary>{summary}</summary>\n\n{body.strip()}\n\n</details>\n"


def folded_section(section: str) -> str:
    """Return a ``## `` section with its body folded, once: a folded one is kept."""
    heading, _, body = section.strip().partition("\n")
    if body.strip().startswith("<details>"):
        return f"{heading}\n\n{body.strip()}\n"
    return f"{heading}\n\n{folded('Show', body)}"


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
        ("Data fields", columns_table()),
    ]
    return "\n".join(folded(summary, body) for summary, body in parts if body.strip())


def _labellers() -> str:
    return " or ".join(settings.LABELLER_NAMES.values())


def _captioners() -> str:
    return " and ".join(name for name, _, _ in CAPTIONERS.values())


def _best_pools(pools: list[Variant]) -> list[tuple[str, Variant]]:
    """Return each eval's heading and its pool with the best model micro F1, L1.

    The matched English pools are controls for the translated runs, not part of
    the corpus: they are left out here and shown with the translated runs only.
    """
    best = []
    for task, unit, heading in EVALS:
        members = _corpus_members(pools, task, unit)
        if members:
            top = max(members, key=lambda pool: _level_one(pool, "micro_f1"))
            best.append((heading, top))
    return best


def _knn_level_one(pool: Variant) -> dict[str, Any] | None:
    """Return the neighbours' level-1 row at their best k, or None without them."""
    if pool.knn is None:
        return None
    at_k = _at_k(pool.knn.metrics, best_k(pool.knn.metrics))
    return at_k.filter(pl.col("level") == 1).to_dicts()[0]


def headline_table(pools: list[Variant]) -> str:
    """Return one row per eval: its best pool's model, neighbours and baseline F1."""
    rows = []
    for heading, pool in _best_pools(pools):
        model, knn = _level_one_row(pool), _knn_level_one(pool)
        rows.append(
            [
                f"{heading}<br>*{_pool_name(pool)}*",
                scored(model, "micro_f1"),
                scored(model, "macro_f1"),
                scored(knn, "micro_f1") if knn else _NONE,
                scored(knn, "macro_f1") if knn else _NONE,
                scored(model, "baseline_micro_f1"),
                scored(model, "baseline_macro_f1"),
            ]
        )
    header = [
        "Eval and best pool",
        "Language model, micro F1",
        "Macro F1",
        "Nearest neighbours, micro F1",
        "Macro F1",
        "Baseline, micro F1",
        "Macro F1",
    ]
    return markdown_table(header, rows)


def takeaways(pools: list[Variant]) -> str:
    """Return the findings in a few bullets, each computed from the scores."""
    best = [pool for _, pool in _best_pools(pools)]
    lines = [_baseline_takeaway(best), _knn_takeaway(best)]
    lines += [_label_takeaway(pools), _translation_takeaway(pools)]
    return "\n".join(f"- {line}" for line in lines if line)


def _baseline_takeaway(best: list[Variant]) -> str:
    rows = [_level_one_row(pool) for pool in best]
    macro = sum(row["macro_f1"] > row["baseline_macro_f1"] for row in rows)
    micro = sum(row["micro_f1"] > row["baseline_micro_f1"] for row in rows)
    why = (
        ": it names rare classes that always answering the commonest one never does" if macro > micro else ""
    )
    return (
        f"**The language model beats the baseline on macro F1 in {macro} of "
        f"{len(rows)} evals**, and on micro F1 in {micro}{why}."
    )


def _knn_takeaway(best: list[Variant]) -> str:
    pairs = [(_level_one_row(pool), knn) for pool in best if (knn := _knn_level_one(pool)) is not None]
    if not pairs:
        return ""
    wins = sum(knn["micro_f1"] > model["micro_f1"] for model, knn in pairs)
    return (
        f"**Nearest neighbours, with no language model, beat it on micro F1 in "
        f"{wins} of {len(pairs)} evals.**"
    )


def _label_gaps(pools: list[Variant]) -> list[float]:
    """Return yes minus no model micro F1 at level 1, per eval and labeller."""
    pairs = [
        _by_landuse(_originals(pools, task, unit), labelling_round)
        for task, unit, _ in EVALS
        for labelling_round in settings.LABELLER_NAMES
    ]
    return [
        _level_one(pair["yes"], "micro_f1") - _level_one(pair["no"], "micro_f1")
        for pair in pairs
        if {"yes", "no"} <= pair.keys()
    ]


def _label_takeaway(pools: list[Variant]) -> str:
    gaps = _label_gaps(pools)
    if not gaps:
        return ""
    claim = "say more about the land" if min(gaps) > 0 else "against the others"
    return (
        f"**Sentences labelled as describing land use {claim}**: "
        f"micro F1 {min(gaps):+.3f} to {max(gaps):+.3f} against the other "
        "sentences, per eval and labeller."
    )


def _translation_gaps(pools: list[Variant]) -> list[float]:
    """Return translated minus matched English model micro F1, per eval and round."""
    translated, matched = _by_eval(pools, "translated"), _by_eval(pools, "matched")
    return [
        _level_one(run, "micro_f1") - _level_one(matched[key], "micro_f1")
        for key, run in translated.items()
        if key in matched
    ]


def _by_eval(pools: list[Variant], sentences: str) -> dict[tuple[str, str], Variant]:
    """Return the pools of one kind of sentences, by task and labelling round."""
    return {(pool.task, pool.labelling_round): pool for pool in pools if pool.sentences == sentences}


def _translation_takeaway(pools: list[Variant]) -> str:
    gaps = _translation_gaps(pools)
    if not gaps:
        return ""
    return (
        "**Machine-translated sentences**, against English sentences of the same "
        f"cells: micro F1 {min(gaps):+.3f} to {max(gaps):+.3f}."
    )


def results_section(pools: list[Variant]) -> str:
    """Return one table per eval that has pools, under its heading."""
    return "\n\n".join(f"### {heading}\n\n{results_table(members)}" for heading, members in _evals(pools))


def _evals(pools: list[Variant]) -> list[tuple[str, list[Variant]]]:
    """Return the heading and the pools of each eval that has pools, in card order."""
    groups = [(heading, _members(pools, task, unit)) for task, unit, heading in EVALS]
    return [(heading, members) for heading, members in groups if members]


_NONE = "-"
# Slices smaller than this are marked on the card: their scores are indicative only.
SMALL_SLICE = 100
# Gold classes shown next to each source's scores.
GOLD_MIX = 3


def breakdown_section(pools: list[Variant]) -> str:
    """Return the scores per source and the gold classes of each eval, or nothing.

    Only pools whose tables are computed are shown.
    """
    groups = _evals([pool for pool in pools if pool.breakdown is not None])
    if not groups:
        return ""
    by_source, gold = _per_eval(groups, source_table), _per_eval(groups, gold_table)
    return f"""
### Scores by source

Micro and macro F1 at level 1 on the texts of each source alone: OpenStreetMap descriptions, websites, Wikipedia and Wikivoyage for the corpus, the photo platform for photos. These are slices of the runs above, not new samples, so their sizes differ, and each interval is drawn from the slice's own texts: where two sources' intervals overlap, the card does not tell them apart. † marks a slice of fewer than {SMALL_SLICE} texts, its scores in italics: read them as indicative only. The sources also differ in the places they describe, so a score gap can come from easier gold classes rather than better text: `Gold classes` gives each source's most frequent level-1 classes in the model's sample, with their share of class occurrences. Nearest neighbours are at the k of the table above, on their own test set. Every level and k is in each folder's `breakdown/by_source.parquet`, and every class of every source in `breakdown/gold_labels.parquet`.

{by_source}

### Gold classes

How often each level-1 class is the truth in each pool's whole sample: share of all class occurrences, then the number of texts. A sentence's truth holds every class that covers at least 10% of its polygon, so one sentence can hold several classes; each class is counted once per text that holds it. A photo has exactly one class. Every level, and the neighbours' test set, is in each folder's `breakdown/gold_labels.parquet`.

{gold}
"""


# The landscape-score thirds, lowest scores first.
THIRDS = ("bottom", "middle", "top")


type LandscapeEval = tuple[str, list[tuple[Variant, Landscape]]]
# The frequent classes followed per eval, in the class chart and the conclusion.
FOLLOWED_CLASSES = 6
# A class's F1 change between the bottom and top thirds this small reads as flat.
FLAT = 0.03


def landscape_evals(pools: list[Variant]) -> list[LandscapeEval]:
    """Return each photo eval that has landscape tables, with its pools, in card order."""
    by_eval: dict[tuple[str, str], list[tuple[Variant, Landscape]]] = {}
    for pool in pools:
        if pool.landscape is not None:
            by_eval.setdefault((pool.task, pool.unit), []).append((pool, pool.landscape))
    return [(heading, by_eval[task, unit]) for task, unit, heading in EVALS if (task, unit) in by_eval]


def short_heading(heading: str) -> str:
    """Return an eval heading's map, as ``EUNIS habitats``."""
    return heading.split(",", maxsplit=1)[0]


def eval_changes(evals: list[LandscapeEval]) -> str:
    """Say each eval's mean micro F1 change from the bottom tenth to the top one."""
    return " and ".join(
        f"{sum(tenth_change(tables) for _, tables in members) / len(members):+.2f}"
        f" on {short_heading(heading)}"
        for heading, members in evals
    )


def landscape_section(pools: list[Variant]) -> str:
    """Return the landscape-score charts, example photos and conclusion, or nothing."""
    evals = landscape_evals(pools)
    if not evals:
        return ""
    return f"""### Scores by landscape score

Does a caption say more about the land when its photo shows the land? Each photo has a landscape score from [`{SCORE_MODEL}`](https://huggingface.co/{SCORE_MODEL}): high for open views of the land, low for close-ups, people, text and maps. Each photo pool's sample is ranked by it and cut into tenths of equal size, each scored on its own (level 1, 95% intervals) and not reweighted to one class mix.

![Example photos of each tenth, from the lowest landscape scores to the highest.]({EXAMPLES_FIGURE})

![Micro and macro F1 of the language model per tenth, per eval and captioner, beside a baseline that answers each tenth's most frequent class.]({LANDSCAPE_FIGURE})

![F1 of each frequent true class per tenth, per eval and captioner.]({LANDSCAPE_CLASSES_FIGURE})

{landscape_conclusion(evals)}

Each photo folder's card gives its scores and class mix per third; every tenth, level and class is in its `{LANDSCAPE_DIR}/` tables, and the example photos are credited in [`{EXAMPLES_CREDITS}`]({EXAMPLES_CREDITS}).
"""


def landscape_conclusion(evals: list[LandscapeEval]) -> str:
    """Sum up the charts: the overall change, each class's trend, the mix shift."""
    return (
        "**In short:** from the lowest to the highest tenth, micro F1 changes by "
        f"{eval_changes(evals)}. Within one class, from the bottom to the top third, "
        f"F1 {_trend_clauses(_class_trends(evals))}. Meanwhile the class mix shifts: "
        f"{_shifts(evals)}.{_verdict(evals)}"
    )


def _class_trends(evals: list[LandscapeEval]) -> dict[str, float]:
    """Return each eval's frequent classes, by name, with their mean third change."""
    return {
        class_name(members[0][1], identifier): _mean_third_change(members, identifier)
        for _, members in evals
        for identifier in frequent_classes(members[0][1], FOLLOWED_CLASSES)
    }


def _trend_clauses(trends: dict[str, float]) -> str:
    """Say which classes rise, stay flat (within ``FLAT``) and fall."""
    groups: dict[str, list[str]] = {"rises": [], "stays flat": [], "falls": []}
    for name, change in trends.items():
        groups[_trend(change)].append(name)
    return "; ".join(f"{verb} for {', '.join(names)}" for verb, names in groups.items() if names)


def _trend(change: float) -> str:
    if abs(change) <= FLAT:
        return "stays flat"
    return "rises" if change > 0 else "falls"


def _shifts(evals: list[LandscapeEval]) -> str:
    """Say, per eval, which class loses most photos from the bottom third to the top."""
    shifts = []
    for _, members in evals:
        identifier, bottom, top = shrinking_class(members[0][1])
        shifts.append(
            f"{class_name(members[0][1], identifier)} goes from {bottom:,} photos in "
            f"the bottom third to {top:,} in the top one"
        )
    return ", and ".join(shifts)


def _verdict(evals: list[LandscapeEval]) -> str:
    """Put part of an overall fall down to the mix when the shrinking classes are easy."""
    leaving = [_leaving(members[0][1]) for _, members in evals]
    if not _easy_classes_leave(evals, leaving):
        return ""
    scores = ", ".join(f"{name} {f1:.2f} against {overall:.2f} overall" for name, f1, overall in leaving)
    return (
        " In the bottom third the model scores better on those classes than on the"
        f" rest ({scores}), so their leaving pulls the score down: part of the"
        " overall fall is the class mix, not the captions."
    )


def _easy_classes_leave(evals: list[LandscapeEval], leaving: list[tuple[str, float, float]]) -> bool:
    falls = any(_falls(members) for _, members in evals)
    return falls and all(f1 > overall for _, f1, overall in leaving)


def _leaving(tables: Landscape) -> tuple[str, float, float]:
    """Return the shrinking class's name, its F1 and the micro F1 at the bottom."""
    identifier = shrinking_class(tables)[0]
    return (
        class_name(tables, identifier),
        class_f1(tables, identifier, 1),
        third_micro_f1(tables, 1),
    )


def _mean_third_change(members: list[tuple[Variant, Landscape]], identifier: str) -> float:
    changes = [change for _, tables in members if (change := third_change(tables, identifier)) is not None]
    return sum(changes) / len(changes) if changes else 0.0


def _falls(members: list[tuple[Variant, Landscape]]) -> bool:
    return sum(tenth_change(tables) for _, tables in members) < 0


def _thirds(tables: Landscape) -> pl.DataFrame:
    return tables.scores.filter(pl.col("binning") == "tercile", pl.col("level") == 1)


def pool_landscape_section(pool: Variant, tables: Landscape) -> str:
    """Return a photo pool's own section: its scores and class mix per third."""
    return f"""## Landscape score

Each photo has a landscape score from [`{SCORE_MODEL}`](https://huggingface.co/{SCORE_MODEL}), as published with the [photos](https://huggingface.co/datasets/{settings.PHOTO_DATASET}): high for open views of the land, low for close-ups, people, text and maps. The sample is ranked by that score and cut into thirds of equal size, each scored on its own (micro and macro F1 at level 1, 95% intervals). The thirds are not reweighted to one class mix: `Gold classes` gives each third's most frequent classes, so a gap between thirds can come from easier classes as well as from better captions. Nearest neighbours are at the k with the best micro F1, on their own test photos. Every level, k and tenth, and a baseline that answers each part's most frequent class, are in `{LANDSCAPE_SCORES}`; every class of every part is in `{LANDSCAPE_GOLD}`, with the model's F1 on it in `{LANDSCAPE_CLASSES}`.

{_third_table(pool, tables)}

"""


def _third_table(pool: Variant, tables: Landscape) -> str:
    gold = tables.gold.filter(
        pl.col("binning") == "tercile",
        pl.col("sample") == "model",
        pl.col("level") == 1,
    )
    thirds = _thirds(tables)
    knn = (
        thirds.filter(pl.col("method") == "knn", pl.col("k") == best_k(pool.knn.metrics))
        if pool.knn is not None
        else thirds.clear()
    )
    rows = [
        [
            THIRDS[row["bin"] - 1],
            f"{row['score_low']:.1e} to {row['score_high']:.1e}",
            *_slice(row),
            _gold_mix(gold.filter(pl.col("bin") == row["bin"])),
            *_slice(next(iter(knn.filter(pl.col("bin") == row["bin"]).to_dicts()), None)),
        ]
        for row in thirds.filter(pl.col("method") == "model").to_dicts()
    ]
    return markdown_table(
        [
            "Third",
            "Landscape scores",
            "Photos",
            "Micro F1",
            "Macro F1",
            "Gold classes",
            "Neighbour photos",
            "Neighbour micro F1",
            "Neighbour macro F1",
        ],
        rows,
    )


def _per_eval(groups: list[tuple[str, list[Variant]]], table: Callable[[list[Variant]], str]) -> str:
    return "\n\n".join(f"#### {heading}\n\n{table(pools)}" for heading, pools in groups)


def source_table(pools: list[Variant]) -> str:
    """Return each pool's level-1 scores per source, model then neighbours."""
    rows = [row for pool in pools if pool.breakdown is not None for row in _source_rows(pool, pool.breakdown)]
    return markdown_table(
        [
            "Pool",
            "Source",
            "Texts",
            "Micro F1",
            "Macro F1",
            "Gold classes",
            "Neighbour texts",
            "Neighbour micro F1",
            "Neighbour macro F1",
        ],
        rows,
    )


def _source_rows(pool: Variant, tables: Breakdown) -> list[list[str]]:
    level_one = tables.by_source.filter(pl.col("level") == 1)
    model = level_one.filter(pl.col("method") == "model")
    knn = (
        level_one.filter(pl.col("method") == "knn", pl.col("k") == best_k(pool.knn.metrics))
        if pool.knn is not None
        else level_one.clear()
    )
    gold = _level_one_gold(tables)
    return [
        [
            _pool_name(pool) if index == 0 else "",
            row["source"],
            *_slice(row),
            _gold_mix(gold.filter(pl.col("source") == row["source"])),
            *_slice(next(iter(knn.filter(pl.col("source") == row["source"]).to_dicts()), None)),
        ]
        for index, row in enumerate(model.to_dicts())
    ]


def _slice(row: dict[str, Any] | None) -> list[str]:
    """Return a slice's size and its two scores, small slices marked."""
    if row is None:
        return [_NONE] * 3
    scores = [scored(row, column) for column in ("micro_f1", "macro_f1")]
    if row["texts"] < SMALL_SLICE:
        return [f"{row['texts']:,} †", *(f"_{score}_" for score in scores)]
    return [f"{row['texts']:,}", *scores]


def _gold_mix(gold: pl.DataFrame) -> str:
    """Return a source's most frequent gold classes and their shares."""
    return (
        ", ".join(
            f"`{identifier}` {share:.0%}"
            for identifier, share in gold.head(GOLD_MIX).select("identifier", "share").iter_rows()
        )
        or _NONE
    )


def gold_table(pools: list[Variant]) -> str:
    """Return the level-1 gold classes of the pools' samples, most frequent first."""
    tables = [(pool, pool.breakdown) for pool in pools if pool.breakdown is not None]
    gold = [_whole_sample_gold(table) for _, table in tables]
    names = [_pool_name(pool) for pool, _ in tables]
    return markdown_table(["Class", *names], _gold_rows(gold))


def _gold_rows(gold: list[pl.DataFrame]) -> list[list[str]]:
    """Return one row per class: its label, then its share in each pool."""
    return [
        [_class_label(identifier, name), *(_share(frame, identifier) for frame in gold)]
        for identifier, name in _classes(gold)
    ]


def _classes(gold: list[pl.DataFrame]) -> list[tuple[str, str | None]]:
    """Return the classes of every pool, the most texts first."""
    classes = (
        pl.concat(gold)
        .group_by("identifier", "name")
        .agg(pl.col("texts").sum())
        .sort(["texts", "identifier"], descending=[True, False])
    )
    return [(identifier, name) for identifier, name, _ in classes.iter_rows()]


def _level_one_gold(tables: Breakdown) -> pl.DataFrame:
    return tables.gold_labels.filter(pl.col("sample") == "model", pl.col("level") == 1)


def _whole_sample_gold(tables: Breakdown) -> pl.DataFrame:
    gold = _level_one_gold(tables)
    return gold.filter(pl.col("source") == ALL_SOURCES)


def _class_label(identifier: str, name: str | None) -> str:
    return f"`{identifier}` {name}" if name else f"`{identifier}`"


def _share(gold: pl.DataFrame, identifier: str) -> str:
    found = gold.filter(pl.col("identifier") == identifier)
    if found.is_empty():
        return _NONE
    return f"{found['share'][0]:.1%} ({found['texts'][0]:,})"


def relevance_section(pools: list[Variant]) -> str:
    """Return the yes pool against the no pool of each labeller, or nothing."""
    rows = [
        _relevance_row(heading, name, pair["yes"], pair["no"])
        for task, unit, heading in EVALS
        for labelling_round, name in settings.LABELLER_NAMES.items()
        if {"yes", "no"} <= (pair := _by_landuse(_originals(pools, task, unit), labelling_round)).keys()
    ]
    if not rows:
        return ""
    table = markdown_table(
        [
            "Eval",
            "Labeller",
            "Micro F1, yes",
            "Micro F1, no",
            "Difference",
            "Macro F1, yes",
            "Macro F1, no",
            "Difference",
        ],
        rows,
    )
    return f"""
### Does the land-use label matter?

F1 at level 1 of the same model on the sentences a labeller marked as describing land use (`yes`), and on the others (`no`). A positive difference means the label picks sentences that say more about the land. The difference is clear only where the two intervals do not overlap.

{table}
"""


def _by_landuse(pools: list[Variant], labelling_round: str) -> dict[str, Variant]:
    return {pool.landuse: pool for pool in pools if pool.labelling_round == labelling_round}


def _relevance_row(heading: str, name: str, yes: Variant, no: Variant) -> list[str]:
    cells = [heading, name]
    yes_row, no_row = _level_one_row(yes), _level_one_row(no)
    for column in ("micro_f1", "macro_f1"):
        difference = yes_row[column] - no_row[column]
        cells += [
            scored(yes_row, column),
            scored(no_row, column),
            f"{difference:+.3f}",
        ]
    return cells


def shared_section(pools: list[Variant]) -> str:
    """Return both labellers' scores on the sentences their samples share, or nothing.

    One row per eval and kind of sentence that has the two labellers' pools.
    """
    rows = [
        _shared_row(heading, pair)
        for task, unit, heading in EVALS
        for pair in _labeller_pairs(pools, task, unit)
    ]
    if not rows:
        return ""
    lfm, gemma = settings.LABELLER_NAMES.values()
    table = markdown_table(["Eval", "Sentences", "Shared", lfm, gemma, "Difference"], rows)
    return f"""
### Same sentences for both labellers

Each labeller's pool gives it its own sample, so the two labellers' rows above score partly different sentences. Here both are scored on the sentences their two samples share: micro F1 at level 1 of the language model. Each folder's card has every score on them.

{table}
"""


def _labeller_pairs(pools: list[Variant], task: str, unit: str) -> list[tuple[Variant, Variant]]:
    """Return the (LFM, Gemma) pools of one eval with shared scores, per kind."""
    rounds = list(settings.LABELLER_NAMES)
    by_kind: dict[tuple[str, str], dict[str, Variant]] = {}
    for pool in _members(pools, task, unit):
        if pool.shared is not None:
            kind = by_kind.setdefault((pool.landuse, pool.sentences), {})
            kind[pool.labelling_round] = pool
    return [(kind[rounds[0]], kind[rounds[1]]) for kind in by_kind.values() if len(kind) == len(rounds)]


def _shared_row(heading: str, pair: tuple[Variant, Variant]) -> list[str]:
    first, second = (_shared_model(pool) for pool in pair)
    return [
        heading,
        f"{MEANING[pair[0].landuse]}{SENTENCES[pair[0].sentences][0]}",
        f"{first['texts']:,}",
        scored(first, "micro_f1"),
        scored(second, "micro_f1"),
        f"{first['micro_f1'] - second['micro_f1']:+.3f}",
    ]


def _shared_model(pool: Variant) -> dict[str, Any]:
    """Return the language model's level-1 scores on the shared sentences."""
    assert pool.shared is not None  # noqa: S101
    return _shared_level_one(pool.shared, "model").to_dicts()[0]


def _shared_level_one(shared: pl.DataFrame, method: str) -> pl.DataFrame:
    return shared.filter(pl.col("level") == 1, pl.col("method") == method)


def pool_shared_section(pool: Variant, shared: pl.DataFrame) -> str:
    """Return a sentence pool's own section: its scores on the shared sentences."""
    other = next(
        name
        for labelling_round, name in settings.LABELLER_NAMES.items()
        if labelling_round != pool.labelling_round
    )
    full = _level_one_row(pool)
    rows = [
        _method_row("Language model, whole sample", full["sentences"], full),
        _method_row(
            "Language model, shared sentences",
            None,
            _shared_level_one(shared, "model").to_dicts()[0],
        ),
    ]
    if pool.knn is not None:
        rows += _knn_shared_rows(pool.knn.metrics, shared)
    table = markdown_table(["Method", "Sentences", "Micro F1", "Macro F1"], rows)
    return f"""## Same sentences as the other labeller

{other} labelled the corpus too, and its pool for this eval gives a sample that shares only part of this one's sentences. To compare the two labellers on identical text, this pool is scored again on the shared sentences alone (level 1, 95% intervals), beside its scores on its whole sample. All levels and k are in `{SHARED_SCORES}`.

{table}

"""


def _knn_shared_rows(metrics: pl.DataFrame, shared: pl.DataFrame) -> list[list[str]]:
    """Return the neighbours' rows: on their test set, then on its shared part."""
    k = best_k(metrics)
    knn = _at_k(metrics, k).filter(pl.col("level") == 1).to_dicts()[0]
    rows = [_method_row(f"Nearest neighbours, k={k}, test sentences", knn["sentences"], knn)]
    on_shared = _shared_level_one(shared, "knn").filter(pl.col("k") == k).to_dicts()
    rows += [_method_row(f"Nearest neighbours, k={k}, shared test sentences", None, row) for row in on_shared]
    return rows


def _method_row(name: str, texts: int | None, row: dict[str, Any]) -> list[str]:
    count = row["texts"] if texts is None else texts
    return [name, f"{count:,}", scored(row, "micro_f1"), scored(row, "macro_f1")]


def place_section(card: str, section: str, anchor: str) -> str:
    """Return ``card`` with ``section`` before its ``anchor`` section, else at its end.

    An earlier copy of the section is replaced either way.
    """
    if f"\n## {anchor}\n" in card:
        return splice_section(card, section, anchor)
    heading = section.splitlines()[0]
    kept = re.sub(
        rf"\n{re.escape(heading)}\n.*?(?=^## |\Z)",
        "",
        card,
        flags=re.DOTALL | re.MULTILINE,
    )
    return f"{kept}\n{section.rstrip()}\n"


_QUALITY_PENDING = "- **Text quality audit:**"


def splice_quality(readme: str, section: str) -> str:
    """Return a published root card with the text quality ``section`` before its maps.

    The pending line for the audit is dropped (see ``splice_section``).
    """
    kept = "".join(line for line in readme.splitlines(keepends=True) if not line.startswith(_QUALITY_PENDING))
    return splice_section(kept, section)


def splice_section(readme: str, section: str, anchor: str = "Limitations") -> str:
    """Return a published card with ``section`` placed before its ``anchor`` section.

    The limitations close the root card's own content, so they are the default
    anchor: a spliced section lands after the folded results. An earlier
    copy of the section (same ``## `` heading) is replaced. Every other section of
    the card is kept as it is.
    """
    if f"\n## {anchor}\n" not in readme:
        message = f"the card has no {anchor} section to splice before"
        raise ValueError(message)
    heading = section.splitlines()[0]
    without_old = re.sub(
        rf"^{re.escape(heading)}\n.*?(?=^## )",
        "",
        readme,
        flags=re.DOTALL | re.MULTILINE,
    )
    return without_old.replace(f"\n## {anchor}\n", f"\n{section}## {anchor}\n", 1)


def pending_section(pending: Sequence[str]) -> str:
    """Return the runs still to come, one bullet each, or nothing."""
    if not pending:
        return ""
    items = "\n".join(f"- {line}" for line in pending)
    return f"\n## Pending\n\nRuns that are not published yet. This card is updated as they land.\n\n{items}\n"


def _originals(pools: list[Variant], task: str, unit: str) -> list[Variant]:
    """Return an eval's pools of sentences as written: no translated or matched."""
    return [pool for pool in _members(pools, task, unit) if pool.sentences == "original"]


def _corpus_members(pools: list[Variant], task: str, unit: str) -> list[Variant]:
    """Return an eval's pools without the matched English controls."""
    return [pool for pool in _members(pools, task, unit) if pool.sentences != "matched"]


def _members(pools: list[Variant], task: str, unit: str) -> list[Variant]:
    return [pool for pool in pools if pool.task == task and pool.unit == unit]


def results_table(pools: list[Variant]) -> str:
    """Return every method's micro and macro F1 at every level, pool by pool.

    Each pool shows the language model and its baseline, then, when it has them, the
    nearest neighbours at the k with the best micro F1 at level 1, per text and per
    place, with the baseline of their own test set.
    """
    levels = LEVELS[pools[0].task]
    header = ["Pool", "Method", *_score_names(levels)]
    rows = [row for pool in pools for row in _pool_rows(pool, levels)]
    return markdown_table(header, rows)


def _score_names(levels: tuple[int, ...]) -> list[str]:
    if len(levels) == 1:
        return [f"{metric.capitalize()} F1" for metric in _METRICS]
    return [f"{metric.capitalize()} F1, L{level}" for metric in _METRICS for level in levels]


def _pool_rows(pool: Variant, levels: tuple[int, ...]) -> list[list[str]]:
    full = _full_run(pool.metrics)
    methods = [
        ("Language model", full, ""),
        ("Baseline: most common class", full, "baseline_"),
    ]
    if pool.knn is not None:
        k = best_k(pool.knn.metrics)
        methods.append((f"Nearest neighbours, k={k}", _at_k(pool.knn.metrics, k), ""))
        if pool.places is not None:
            places = pool.places.metrics.filter(pl.col("bucket") == "all")
            methods.append((f"Nearest neighbours per place, k={k}", _at_k(places, k), ""))
        methods.append(("Baseline on the neighbour test", _at_k(pool.knn.metrics, k), "baseline_"))
    return [
        [
            _pool_name(pool) if index == 0 else "",
            method,
            *_scores(frame, prefix, levels),
        ]
        for index, (method, frame, prefix) in enumerate(methods)
    ]


def best_k(metrics: pl.DataFrame) -> int:
    """Return the k with the best micro F1 at level 1, the smallest on a tie."""
    level_one = metrics.filter(pl.col("level") == 1)
    return int(level_one.sort(["micro_f1", "k"], descending=[True, False])["k"][0])


def _at_k(metrics: pl.DataFrame, k: int) -> pl.DataFrame:
    return metrics.filter(pl.col("k") == k)


def _scores(frame: pl.DataFrame, prefix: str, levels: tuple[int, ...]) -> list[str]:
    rows = {row["level"]: row for row in frame.to_dicts()}
    return [scored(rows[level], f"{prefix}{metric}_f1") for metric in _METRICS for level in levels]


def folders_table(pools: list[Variant]) -> str:
    """Return the folder of each pool, its eval, its size and who made its texts."""
    rows = [
        [
            f"[`{pool.prefix}`]({pool.prefix}README.md)",
            _heading(pool),
            _meaning(pool),
            f"{pool.pool:,}",
            _maker(pool),
            f"`{source_revision_of(pool)[:7]}`",
        ]
        for pool in pools
    ]
    return markdown_table(
        [
            "Folder",
            "Eval",
            "Texts",
            "In the pool",
            "Labelled or captioned by",
            "Source revision",
        ],
        rows,
    )


def source_revision_of(pool: Variant) -> str:
    """Return the revision of the dataset the pool's texts were read at."""
    if pool.source_revision:
        return pool.source_revision
    if pool.unit == "photo":
        return settings.PHOTO_DATASET_REVISION
    return settings.SOURCE_DATASET_REVISION


def maps_section(pools: list[Variant]) -> str:
    """Return each pool's maps: where its sample is, its places, its KNN regions."""
    return "\n\n".join(_pool_maps(pool) for pool in pools)


def _pool_maps(pool: Variant) -> str:
    name = f"{_heading(pool)}: {_pool_name(pool)}"
    lines = [
        f"### {name}",
        "",
        f"![Where the sample is: texts per H3 cell]({pool.prefix}{MAP})",
    ]
    if pool.polygon_map:
        lines.append(f"![The places (polygons) of the sample]({pool.prefix}{POLYGON_MAP})")
    if pool.knn is not None:
        lines.append(f"![Neighbour and test regions]({pool.prefix}{KNN_MAP})")
    return "\n".join(lines)


def configs_for(variant: Variant) -> str:
    """Return the dataset configs of one pool; the first pool's predictions lead.

    A pool lists its nearest-neighbour files only for the experiments it has.
    """
    name = _config_name(variant)
    return "".join(
        f"- config_name: {name}-{experiment}\n  data_files: {variant.prefix}{path}\n"
        f"{_default_flag(variant, experiment)}"
        for experiment, path in _config_files(variant)
    )


def _config_files(variant: Variant) -> list[tuple[str, str]]:
    """Return the (experiment, file) pairs that the pool has."""
    has = {
        KNN_DIR: variant.knn is not None,
        PLACES_DIR: variant.places is not None,
        BREAKDOWN_DIR: variant.breakdown is not None,
        LANDSCAPE_DIR: variant.landscape is not None,
        SHARED_DIR: variant.shared is not None,
    }
    return [item for item in CONFIG_FILES if has.get(item[1].rpartition("/")[0], True)]


def _default_flag(variant: Variant, experiment: str) -> str:
    """Return the default marker for the EUNIS yes predictions of the default round."""
    is_default = (
        variant.labelling_round == settings.DEFAULT_ROUND and not variant.folder and variant.landuse == "yes"
    )
    if is_default and experiment == "predictions":
        return "  default: true\n"
    return ""


def _config_name(variant: Variant) -> str:
    """Return the config prefix: the pool's folder path, with hyphens for the slashes."""
    return variant.prefix.rstrip("/").replace("/", "-")


def _heading(pool: Variant) -> str:
    return eval_heading(pool.task, pool.unit)


def _meaning(pool: Variant) -> str:
    if pool.unit == "photo":
        return "photo captions"
    return MEANING[pool.landuse]


def _maker(pool: Variant) -> str:
    if pool.unit == "photo":
        return CAPTIONERS[pool.captioner][0]
    return settings.LABELLER_NAMES[pool.labelling_round]


def _pool_name(pool: Variant) -> str:
    """Return the pool's name for the tables and maps."""
    return pool_name(
        pool.unit,
        pool.landuse,
        labelling_round=pool.labelling_round,
        captioner=pool.captioner,
        sentences=pool.sentences,
    )


def _level_one(pool: Variant, column: str) -> float:
    return float(_level_one_row(pool)[column])


def _level_one_row(pool: Variant) -> dict[str, Any]:
    full = _full_run(pool.metrics)
    return full.filter(pl.col("level") == 1).to_dicts()[0]


def _full_run(metrics: pl.DataFrame) -> pl.DataFrame:
    return metrics.filter(pl.col("prefix") == metrics["prefix"].max())
