"""Each pool's folder on the Hub: the folders table, the maps and the dataset configs."""

from __future__ import annotations

from typing import TYPE_CHECKING

from georeset_corpus_assessment import settings
from georeset_corpus_assessment.configs import KINDS
from georeset_corpus_assessment.layout import (
    BREAKDOWN_DIR,
    KNN_DIR,
    LANDSCAPE_DIR,
    LANGUAGES,
    PLACES_DIR,
    SHARED_DIR,
)

if TYPE_CHECKING:
    from georeset_corpus_assessment.comparison.pools import Variant

# The tables a pool folder can hold, as the root card's configs list them; languages are the translated runs'.
TABLES = tuple(dict.fromkeys(file for _, file in KINDS if not file.endswith(LANGUAGES)))


def source_revision_of(pool: Variant) -> str:
    """Return the revision of the dataset the pool's texts were read at."""
    if pool.source_revision:
        return pool.source_revision
    if pool.unit == "photo":
        return settings.PHOTO_DATASET_REVISION
    return settings.SOURCE_DATASET_REVISION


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
