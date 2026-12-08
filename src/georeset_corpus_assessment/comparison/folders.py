"""Each pool's folder on the Hub: the folders table, the maps and the dataset configs."""

from __future__ import annotations

from georeset_corpus_assessment import settings
from georeset_corpus_assessment.breakdown import (
    BREAKDOWN_DIR,
    BY_SOURCE,
    GOLD_LABELS,
)
from georeset_corpus_assessment.card import (
    MEANING,
    markdown_table,
)
from georeset_corpus_assessment.comparison.pools import Variant, heading_of, name_of
from georeset_corpus_assessment.landscape import (
    LANDSCAPE_CLASSES,
    LANDSCAPE_DIR,
    LANDSCAPE_GOLD,
    LANDSCAPE_SCORES,
)
from georeset_corpus_assessment.photos import CAPTIONERS
from georeset_corpus_assessment.publish import (
    KNN_DIR,
    KNN_MAP,
    MAP,
    PLACES_DIR,
    POLYGON_MAP,
)
from georeset_corpus_assessment.shared import SHARED_DIR, SHARED_SCORES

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


def folders_table(pools: list[Variant]) -> str:
    """Return the folder of each pool, its eval, its size and who made its texts."""
    rows = [
        [
            f"[`{pool.prefix}`]({pool.prefix}README.md)",
            heading_of(pool),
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
    name = f"{heading_of(pool)}: {name_of(pool)}"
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
    name = config_name(variant)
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


def config_name(variant: Variant) -> str:
    """Return the config prefix: the pool's folder path, with hyphens for the slashes."""
    return variant.prefix.rstrip("/").replace("/", "-")


def _meaning(pool: Variant) -> str:
    if pool.unit == "photo":
        return "photo captions"
    return MEANING[pool.landuse]


def _maker(pool: Variant) -> str:
    if pool.unit == "photo":
        return CAPTIONERS[pool.captioner][0]
    return settings.LABELLER_NAMES[pool.labelling_round]
