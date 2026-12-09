"""Each pool's folder on the Hub: the folders table, the maps and the dataset configs."""

from __future__ import annotations

from georeset_corpus_assessment import settings
from georeset_corpus_assessment.breakdown import BREAKDOWN_DIR
from georeset_corpus_assessment.card import (
    LANGUAGES,
    MEANING,
    exhibit,
    markdown_table,
)
from georeset_corpus_assessment.comparison.pools import Variant, heading_of, name_of
from georeset_corpus_assessment.configs import KINDS
from georeset_corpus_assessment.knn import SPLIT_RESOLUTION
from georeset_corpus_assessment.landscape import LANDSCAPE_DIR
from georeset_corpus_assessment.photos import CAPTIONERS
from georeset_corpus_assessment.pool import H3_RESOLUTION
from georeset_corpus_assessment.publish import (
    KNN_DIR,
    KNN_MAP,
    MAP,
    PLACES_DIR,
    POLYGON_MAP,
)
from georeset_corpus_assessment.shared import SHARED_DIR

# The tables a pool folder can hold, as the root card's configs list them; languages are the translated runs'.
TABLES = tuple(dict.fromkeys(file for _, file in KINDS if not file.endswith(LANGUAGES)))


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
    table = markdown_table(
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
    return exhibit(
        "Each run's folder on the Hub, with its eval, its texts and the model that labelled or captioned them:",
        table,
        "one row per folder; 'In the pool' counts the texts the sample was drawn from; the source revision "
        "is the commit of the dataset the texts were read at.",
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
    figures = [f"![Where the sample is: texts per H3 cell]({pool.prefix}{MAP})"]
    caption = f"the number of sampled texts per H3 cell (resolution {H3_RESOLUTION})"
    if pool.polygon_map:
        figures.append(f"![The places (polygons) of the sample]({pool.prefix}{POLYGON_MAP})")
        caption += "; the polygons the texts are tied to"
    if pool.knn is not None:
        figures.append(f"![Neighbour and test regions]({pool.prefix}{KNN_MAP})")
        caption += f"; the H3 regions (resolution {SPLIT_RESOLUTION}) the nearest neighbours learn from and are tested on"
    return f"### {name}\n\n" + exhibit("Where this pool's sample lies:", "\n".join(figures), f"{caption}.")


def folder_files(variant: Variant) -> list[str]:
    """Return the dataset paths of the tables that the pool has."""
    has = {
        KNN_DIR: variant.knn is not None,
        PLACES_DIR: variant.places is not None,
        BREAKDOWN_DIR: variant.breakdown is not None,
        LANDSCAPE_DIR: variant.landscape is not None,
        SHARED_DIR: variant.shared is not None,
    }
    return [f"{variant.prefix}{file}" for file in TABLES if has.get(file.rpartition("/")[0], True)]


def _meaning(pool: Variant) -> str:
    if pool.unit == "photo":
        return "photo captions"
    return MEANING[pool.landuse]


def _maker(pool: Variant) -> str:
    if pool.unit == "photo":
        return CAPTIONERS[pool.captioner][0]
    return settings.LABELLER_NAMES[pool.labelling_round]
