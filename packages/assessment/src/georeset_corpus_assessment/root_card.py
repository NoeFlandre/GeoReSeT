"""Refresh the live root card from the pool folders already on the Hub.

``publish-comparison`` writes the card from local run roots. Once the runs are
published, this module rebuilds it from the Hub alone: it reads each pool's small
files (summary, metrics, nearest-neighbour scores, per-source and gold tables),
re-renders the card, and keeps what other runs spliced in, such as the text quality
section, untouched. The image at the top of the card is committed with it.
"""

from __future__ import annotations

import fnmatch
import json
import re
from typing import TYPE_CHECKING

import polars as pl
from georeset_common import retry
from huggingface_hub import CommitOperationAdd, HfApi

from georeset_corpus_assessment import hub, settings
from georeset_corpus_assessment.breakdown import BY_SOURCE, GOLD_LABELS, read_breakdown
from georeset_corpus_assessment.card import (
    LANGUAGES,
    KnnResults,
    PlaceResults,
    card_title,
    render_photo_card,
    render_worldcover_card,
)
from georeset_corpus_assessment.comparison import (
    Variant,
    place_section,
    pool_landscape_section,
    pool_shared_section,
    render_comparison,
    source_revision_of,
)
from georeset_corpus_assessment.configs import retired
from georeset_corpus_assessment.landscape import (
    LANDSCAPE_CLASSES,
    LANDSCAPE_GOLD,
    LANDSCAPE_SCORES,
    read_landscape,
)
from georeset_corpus_assessment.publish import (
    KNN_DIR,
    PLACES_DIR,
    POLYGON_MAP,
    SUMMARY,
    comparison_operations,
    locked,
)
from georeset_corpus_assessment.scoring import Summary
from georeset_corpus_assessment.shared import SHARED_SCORES, read_shared

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

# The pools of the root card, in the order it lists them.
ROOT_POOLS = (
    "eunis/sentences/yes/lfm25",
    "eunis/sentences/no/lfm25",
    "eunis/sentences/yes/gemma4",
    "eunis/sentences/no/gemma4",
    "eunis/photos/gemma4",
    "eunis/photos/lfm3_vl",
    "worldcover/sentences/yes/lfm25",
    "worldcover/sentences/no/lfm25",
    "worldcover/sentences/yes/gemma4",
    "worldcover/sentences/no/gemma4",
    "worldcover/photos/gemma4",
    "worldcover/photos/lfm3_vl",
    "eunis/sentences/translated/lfm25",
    "eunis/sentences/translated/gemma4",
    "eunis/sentences/matched/lfm25",
    "eunis/sentences/matched/gemma4",
    "worldcover/sentences/translated/lfm25",
    "worldcover/sentences/translated/gemma4",
    "worldcover/sentences/matched/lfm25",
    "worldcover/sentences/matched/gemma4",
)
METRICS = "metrics.parquet"
REGIONS = "regions.parquet"
# The only files a refresh reads: no predictions are downloaded.
SMALL_FILES = [
    "README.md",
    "*/README.md",
    f"*/{SUMMARY}",
    f"*/{METRICS}",
    f"*/{KNN_DIR}/{METRICS}",
    f"*/{KNN_DIR}/{REGIONS}",
    f"*/{PLACES_DIR}/{METRICS}",
    f"*/{POLYGON_MAP}",
    f"*/{BY_SOURCE}",
    f"*/{GOLD_LABELS}",
    f"*/{LANGUAGES}",
    f"*/{LANDSCAPE_SCORES}",
    f"*/{LANDSCAPE_GOLD}",
    f"*/{LANDSCAPE_CLASSES}",
    f"*/{SHARED_SCORES}",
]
# Sections of the earlier, longer root card: a refresh drops them, not keeps them.
RETIRED = (
    "Table of contents",
    "What is it?",
    "At a glance",
    "What is being released",
    "How to use it",
    "How the evaluation works",
    "Maps",
    "Data fields",
    "Licence",
)
_TITLE = re.compile(r"^# GeoReSeT Corpus Assessment: .*$", re.MULTILINE)
_SOURCE = re.compile(r"^(- \*\*Source:\*\* .*revision `)[0-9a-f]{7}(`)", re.MULTILINE)
# The section of a folder card that the added sections go before.
FILES = "Files"
_SECTION = re.compile(r"^## ([^\n]+)\n.*?(?=^## |\Z)", re.DOTALL | re.MULTILINE)
_CONFIG = re.compile(r"^- config_name: (\S+)\n(?:  .*\n)*", re.MULTILINE)
_CONFIGS = "configs:\n"
_DATA_FILES = re.compile(r"^  data_files: (\S+)$", re.MULTILINE)


def hub_variant(folder: Path, name: str | None = None) -> Variant:
    """Return the pool whose files the Hub keeps in ``folder``."""
    record = json.loads((folder / SUMMARY).read_text(encoding="utf-8"))
    knn, places = folder / KNN_DIR, folder / PLACES_DIR
    return Variant(
        landuse=record["landuse"],
        metrics=pl.read_parquet(folder / METRICS),
        summary=Summary(**record["summary"]),
        pool=record["pool"],
        knn=KnnResults(pl.read_parquet(knn / METRICS), {}, pl.read_parquet(knn / REGIONS))
        if (knn / METRICS).exists()
        else None,
        places=PlaceResults(pl.read_parquet(places / METRICS), {}) if (places / METRICS).exists() else None,
        labelling_round=record.get("labelling_round", settings.DEFAULT_ROUND),
        polygon_map=(folder / POLYGON_MAP).exists(),
        folder=f"{name or folder.name}/",
        task=record.get("task", "eunis"),
        unit=record.get("unit", "sentence"),
        captioner=record.get("captioner", ""),
        sentences=record.get("sentences", "original"),
        breakdown=read_breakdown(folder),
        source_revision=record.get("source_revision", ""),
        landscape=read_landscape(folder),
        shared=read_shared(folder),
    )


def folder_card(pool: Variant, folder: Path, live: str) -> str:
    """Return a pool folder's card, from its files on the Hub.

    Photo and WorldCover cards are rendered again in full, with their nearest
    neighbours. A EUNIS sentence card needs the run's legend and counts, which the
    Hub does not keep, so only its title is brought in line.
    """
    return _with_sections(pool, _card(pool, folder, live))


def _card(pool: Variant, folder: Path, live: str) -> str:
    """Return a folder's card as the eval writes it, before any added section."""
    if pool.unit == "photo":
        return render_photo_card(
            pool.metrics,
            pool.summary,
            pool.pool,
            pool.captioner,
            source_revision_of(pool),
            task=pool.task,
            knn=pool.knn,
        )
    if pool.task == "worldcover":
        return render_worldcover_card(
            pool.metrics,
            pool.summary,
            pool.pool,
            pool.labelling_round,
            pool.landuse,
            sentences=pool.sentences,
            source_revision=source_revision_of(pool),
            languages=_languages(folder),
            knn=pool.knn,
            places=pool.places,
        )
    return _retitled(pool, live)


def _with_sections(pool: Variant, card: str) -> str:
    """Return a card with the sections of the slices computed for its pool.

    Each goes before the card's file list, or at its end when it has none.
    """
    if pool.landscape is not None:
        card = place_section(card, pool_landscape_section(pool, pool.landscape), FILES)
    if pool.shared is not None:
        card = place_section(card, pool_shared_section(pool, pool.shared), FILES)
    return card


def _languages(folder: Path) -> pl.DataFrame | None:
    """Return a translated run's scores per language, or None for other runs."""
    path = folder / LANGUAGES
    return pl.read_parquet(path) if path.exists() else None


def _retitled(pool: Variant, live: str) -> str:
    """Return a live folder card with the pool's title and its own source revision."""
    title = card_title(
        pool.task,
        pool.unit,
        pool.landuse,
        labelling_round=pool.labelling_round,
        sentences=pool.sentences,
    )
    retitled = _TITLE.sub(f"# GeoReSeT Corpus Assessment: {title}", live, count=1)
    if not pool.source_revision:
        return retitled
    return _SOURCE.sub(rf"\g<1>{pool.source_revision[:7]}\g<2>", retitled, count=1)


def refresh_card(live: str, pools: list[Variant], pending: Sequence[str], files: Sequence[str]) -> str:
    """Return the root card re-rendered from ``pools``, keeping what others added.

    Sections this package does not write are carried over from the ``live`` card. So are
    dataset configs it does not list, unless their data files are gone from the repo or
    ``listing`` now holds them.
    """
    owned = _names(_SECTION, render_comparison(pools, ["-"])) | set(RETIRED)
    card = render_comparison(pools, pending, _others(_SECTION, live, owned), files)
    others = _others(_CONFIG, live, _names(_CONFIG, card))
    kept = [block for block in others if not _stale(block, files) and not retired(block)]
    return card.replace(_CONFIGS, _CONFIGS + "".join(kept), 1)


def _stale(block: str, files: Sequence[str]) -> bool:
    """Whether a config block points at data files that the repo does not hold."""
    match = _DATA_FILES.search(block)
    return match is not None and not any(fnmatch.fnmatch(path, match[1]) for path in files)


def _names(pattern: re.Pattern[str], text: str) -> set[str]:
    """Return the names (first group) of every block of ``text`` that matches."""
    return {match[1] for match in pattern.finditer(text)}


def _others(pattern: re.Pattern[str], text: str, known: set[str]) -> list[str]:
    """Return the blocks of ``text`` whose names are not in ``known``."""
    return [match[0] for match in pattern.finditer(text) if match[1] not in known]


def refresh_operations(root: Path, pending: Sequence[str], files: Sequence[str]) -> list[CommitOperationAdd]:
    """Return the root card and every pool folder's card, re-rendered from ``root``.

    ``root`` is a download of the dataset's ``SMALL_FILES``, ``files`` its file list.
    """
    pools = {name: hub_variant(root / name, name) for name in ROOT_POOLS if (root / name).is_dir()}
    card = refresh_card(
        (root / "README.md").read_text(encoding="utf-8"),
        list(pools.values()),
        pending,
        files,
    )
    return comparison_operations(card) + [
        CommitOperationAdd(
            f"{name}/README.md",
            folder_card(
                pool,
                root / name,
                (root / name / "README.md").read_text(encoding="utf-8"),
            ).encode("utf-8"),
        )
        for name, pool in pools.items()
    ]


def publish_root_card(pending: Sequence[str]) -> str:  # pragma: no cover
    """Refresh every card of the dataset in one commit, refused if it moved since."""
    api = HfApi()
    head = retry.retry(lambda: api.repo_info(settings.RESULTS_DATASET, repo_type="dataset").sha)
    root = hub.snapshot(settings.RESULTS_DATASET, list(SMALL_FILES), revision=head)
    files = retry.retry(
        lambda: api.list_repo_files(settings.RESULTS_DATASET, repo_type="dataset", revision=head)
    )
    info = api.create_commit(
        settings.RESULTS_DATASET,
        repo_type="dataset",
        operations=locked(refresh_operations(root, pending, files)),
        commit_message="Refresh the root and folder cards from the published pools",
        parent_commit=head,
    )
    return info.oid
