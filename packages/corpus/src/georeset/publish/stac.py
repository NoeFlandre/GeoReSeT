"""The release's STAC Collection: where and when the corpus is, for Earth-observation tools.

The document is built by ``georeset_common.stac``, the same for the three datasets; this module gives it the
corpus's area, dates, licences and words. It is written beside the card, at ``PATH``, from the same release.
"""

from datetime import UTC, datetime
from pathlib import Path

import polars as pl
from georeset_common import stac

from georeset.publish import card

PATH = stac.PATH
# The corpus records no date per sentence. Its texts are those linked to the OpenStreetMap snapshot the
# polygons come from, whose latest edit is this one (the osm-polygon-* datasets' cards); when each text was
# written is not known, so the interval has no start.
SNAPSHOT = datetime(2026, 7, 25, 21, 38, 32, tzinfo=UTC)
LICENSES = {
    "ODbL-1.0": "https://opendatacommons.org/licenses/odbl/1-0/",
    "CC-BY-SA-4.0": "https://creativecommons.org/licenses/by-sa/4.0/",
}
DESCRIPTION = (
    "Sentences from the websites, `description` tags and Wikipedia / Wikivoyage articles linked to "
    "OpenStreetMap polygons, each with its language, the location of its polygon and its land-use / "
    "land-cover relevance labels. Website text is under `license = other`: see the dataset card."
)


def bbox(points: pl.LazyFrame) -> list[float]:
    """West, south, east and north of the points' ``lon`` and ``lat``."""
    lon, lat = pl.col("lon"), pl.col("lat")
    edges = points.select(west=lon.min(), south=lat.min(), east=lon.max(), north=lat.max())
    return list(edges.collect().row(0))


def collection(repo_id: str, box: list[float]) -> dict[str, object]:
    """The Collection of the dataset ``repo_id``, whose rows lie in ``box``."""
    return stac.collection(
        repo_id=repo_id,
        title=card.TITLE,
        description=DESCRIPTION,
        bbox=box,
        interval=[None, SNAPSHOT],
        keywords=card.TAGS,
        licenses=LICENSES,
    )


def write(points: pl.LazyFrame, out: Path, repo_id: str) -> Path:
    """Write the Collection of ``repo_id``, whose rows are at ``points``, to ``out / PATH``."""
    return stac.write(out, collection(repo_id, bbox(points)))
