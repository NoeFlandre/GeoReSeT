"""Refresh the live root card from the pool folders already on the Hub.

``publish-comparison`` writes the card from local run roots. Once the runs are
published, this module rebuilds it from the Hub alone: it reads each pool's small
files (summary, metrics, nearest-neighbour scores, per-source and gold tables),
re-renders the card, and keeps what other runs spliced in, such as the text quality
section, untouched. The image at the top of the card is committed with it.
"""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING

import polars as pl
from georeset_common import retry
from huggingface_hub import CommitOperationAdd, HfApi

from georeset_corpus_assessment import hub, settings
from georeset_corpus_assessment.breakdown import BY_SOURCE, GOLD_LABELS, read_breakdown
from georeset_corpus_assessment.card import (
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
from georeset_corpus_assessment.landscape import (
    LANDSCAPE_CLASSES,
    LANDSCAPE_GOLD,
    LANDSCAPE_SCORES,
    read_landscape,
)
from georeset_corpus_assessment.layout import (
    GEO_DIR,
    KNN_DIR,
    LLM_LANGUAGES,
    LLM_METRICS,
    METRICS,
    PLACES_DIR,
    POLYGON_MAP,
    SUMMARY,
    with_files,
)
from georeset_corpus_assessment.location import GAP
from georeset_corpus_assessment.publish import (
    ASSETS_FOLDER,
    HERO,
    QUALITY_FOLDER,
    RESULTS,
    comparison_operations,
    locked,
)
from georeset_corpus_assessment.quality_report import quality_section
from georeset_corpus_assessment.results import results_operation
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
REGIONS = "regions.parquet"
QUALITY_SUMMARY = f"{QUALITY_FOLDER}summary.csv"
# The only files a refresh reads: no predictions are downloaded.
SMALL_FILES = [
    "README.md",
    "*/README.md",
    f"*/{SUMMARY}",
    f"*/{LLM_METRICS}",
    f"*/{KNN_DIR}/{METRICS}",
    f"*/{KNN_DIR}/{REGIONS}",
    f"*/{PLACES_DIR}/{METRICS}",
    f"*/{POLYGON_MAP}",
    f"*/{BY_SOURCE}",
    f"*/{GOLD_LABELS}",
    f"*/{LLM_LANGUAGES}",
    f"*/{LANDSCAPE_SCORES}",
    f"*/{LANDSCAPE_GOLD}",
    f"*/{LANDSCAPE_CLASSES}",
    f"*/{SHARED_SCORES}",
    f"*/{GEO_DIR}/{GAP}",
    QUALITY_SUMMARY,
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
    "Quick start",
    "How it works",
    "More results",
)
_TITLE = re.compile(r"^# GeoReSeT Corpus Assessment: .*$", re.MULTILINE)
_SOURCE = re.compile(r"^(- \*\*Source:\*\* .*revision `)[0-9a-f]{7}(`)", re.MULTILINE)
# The section of a folder card that the added sections go before.
FILES = "Files"
_SECTION = re.compile(r"^## ([^\n]+)\n.*?(?=^## |\Z)", re.DOTALL | re.MULTILINE)
# A Markdown link or image target, without its anchor; a bare anchor matches nothing.
_LINK = re.compile(r"\]\(([^)#\s]+)(?:#[^)]*)?\)")
_FIGURE = (".png", ".jpg", ".svg")


def hub_variant(folder: Path, name: str | None = None) -> Variant:
    """Return the pool whose files the Hub keeps in ``folder``."""
    record = json.loads((folder / SUMMARY).read_text(encoding="utf-8"))
    knn, places = folder / KNN_DIR, folder / PLACES_DIR
    return Variant(
        landuse=record["landuse"],
        metrics=pl.read_parquet(folder / LLM_METRICS),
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
        location=pl.read_parquet(gap) if (gap := folder / GEO_DIR / GAP).exists() else None,
    )


def folder_card(pool: Variant, folder: Path, live: str, files: Sequence[str]) -> str:
    """Return a pool folder's card, from its files on the Hub; ``files`` are its paths in the folder.

    Photo and WorldCover cards are rendered again in full, with their nearest
    neighbours. A EUNIS sentence card needs the run's legend and counts, which the
    Hub does not keep, so only its title is brought in line. Every card lists ``files``.
    """
    return with_files(_with_sections(pool, _card(pool, folder, live)), files)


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
    path = folder / LLM_LANGUAGES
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


def refresh_card(
    live: str,
    pools: list[Variant],
    pending: Sequence[str],
    files: Sequence[str],
    rendered: Sequence[str] = (),
) -> str:
    """Return the root card re-rendered from ``pools``, keeping the sections others added.

    Sections this package does not write are carried over from the ``live`` card, unless
    ``rendered`` holds a fresh copy of them (whole ``## `` sections rendered again from
    their published files); its dataset configs are only those of ``listing``.
    """
    owned = (
        _names(_SECTION, render_comparison(pools, ["-"])) | set(RETIRED) | _names(_SECTION, "".join(rendered))
    )
    return render_comparison(pools, pending, [*_others(_SECTION, live, owned), *rendered], files)


def broken_links(card: str, files: Sequence[str]) -> list[str]:
    """Return the files ``card`` links to, in the order it does, that ``files`` does not hold."""
    held = set(files)
    return [link for link in _links(card) if link not in held]


def orphan_figures(card: str, files: Sequence[str]) -> list[str]:
    """Return the root card's figures in ``files`` (under ``assets/``) that ``card`` never links to."""
    linked = set(_links(card))
    return sorted(
        path
        for path in files
        if path.startswith(ASSETS_FOLDER) and path.endswith(_FIGURE) and path not in linked
    )


def checked(card: str, files: Sequence[str]) -> str:
    """Return ``card``, refused if it links to a file the repo lacks or leaves a figure unlinked."""
    problems = [f"no such file: {path}" for path in broken_links(card, files)]
    problems += [f"not on the card: {path}" for path in orphan_figures(card, files)]
    if problems:
        raise ValueError("; ".join(problems))
    return card


def _links(card: str) -> list[str]:
    """Return the repository files ``card`` links to: no web addresses, no bare anchors."""
    return [
        target for target in _LINK.findall(card) if "://" not in target and not target.startswith("mailto:")
    ]


def _names(pattern: re.Pattern[str], text: str) -> set[str]:
    """Return the names (first group) of every block of ``text`` that matches."""
    return {match[1] for match in pattern.finditer(text)}


def _others(pattern: re.Pattern[str], text: str, known: set[str]) -> list[str]:
    """Return the blocks of ``text`` whose names are not in ``known``."""
    return [match[0] for match in pattern.finditer(text) if match[1] not in known]


def refresh_operations(root: Path, pending: Sequence[str], files: Sequence[str]) -> list[CommitOperationAdd]:
    """Return the root card, the results table and every pool folder's card, re-rendered from ``root``.

    ``root`` is a download of the dataset's ``SMALL_FILES``, ``files`` its file list. The root
    card is refused if it links to a file the repo lacks or leaves one of its figures unlinked.
    """
    pools = {name: hub_variant(root / name, name) for name in ROOT_POOLS if (root / name).is_dir()}
    listed = sorted({*files, RESULTS})
    card = checked(
        refresh_card(
            (root / "README.md").read_text(encoding="utf-8"),
            list(pools.values()),
            pending,
            listed,
            _rendered(root),
        ),
        [*listed, HERO],
    )
    return [
        *comparison_operations(card),
        results_operation(root, pools),
        *(
            CommitOperationAdd(
                f"{name}/README.md",
                folder_card(
                    pool,
                    root / name,
                    (root / name / "README.md").read_text(encoding="utf-8"),
                    in_folder(files, name),
                ).encode("utf-8"),
            )
            for name, pool in pools.items()
        ),
    ]


def in_folder(files: Sequence[str], name: str) -> list[str]:
    """Return the paths of ``files`` inside folder ``name``, relative to it."""
    prefix = f"{name}/"
    return [path.removeprefix(prefix) for path in files if path.startswith(prefix)]


def _rendered(root: Path) -> list[str]:
    """Return the added sections rendered again from their files in ``root``: the text quality audit."""
    summary = root / QUALITY_SUMMARY
    return [quality_section(pl.read_csv(summary))] if summary.exists() else []


def publish_root_card(pending: Sequence[str], pr: str | None = None) -> str:  # pragma: no cover
    """Refresh every card and the results table in one commit, refused if the target moved since.

    The target is the dataset's main, or the Hub pull request ``pr`` (``refs/pr/N``) when given.
    """
    api = HfApi()
    target = pr or "main"
    head = retry.retry(
        lambda: api.repo_info(settings.RESULTS_DATASET, repo_type="dataset", revision=target).sha
    )
    root = hub.snapshot(settings.RESULTS_DATASET, list(SMALL_FILES), revision=head)
    files = retry.retry(
        lambda: api.list_repo_files(settings.RESULTS_DATASET, repo_type="dataset", revision=head)
    )
    info = api.create_commit(
        settings.RESULTS_DATASET,
        repo_type="dataset",
        operations=locked(refresh_operations(root, pending, files)),
        commit_message="Refresh the root and folder cards and the results table from the published pools",
        parent_commit=head,
        revision=target,
    )
    return info.oid
