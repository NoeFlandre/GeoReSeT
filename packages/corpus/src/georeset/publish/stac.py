"""The release's STAC Collection: where and when the corpus is, for Earth-observation tools.

A STAC Collection is metadata only. A catalogue or a client such as pystac-client finds the corpus by area
and date through it, then reads the rows from the Hub as the card shows. It is written beside the card, at
``PATH``, from the same release.
"""

import json
from datetime import UTC, datetime
from pathlib import Path

import polars as pl
import pystac

from georeset.publish import card

PATH = "stac/collection.json"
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


def collection(repo_id: str, box: list[float]) -> pystac.Collection:
    """The Collection of the dataset ``repo_id``, whose rows lie in ``box``."""
    page = f"https://huggingface.co/datasets/{repo_id}"
    result = pystac.Collection(
        id=repo_id.replace("/", "-"),
        title=card.TITLE,
        description=DESCRIPTION,
        extent=pystac.Extent(pystac.SpatialExtent([box]), pystac.TemporalExtent([[None, SNAPSHOT]])),
        license="other",  # several licences, each linked below
        keywords=list(card.TAGS),
    )
    result.set_self_href(f"{page}/resolve/main/{PATH}")
    result.add_link(pystac.Link("describedby", page, media_type="text/html", title="Dataset card"))
    for title, url in LICENSES.items():
        result.add_link(pystac.Link("license", url, media_type="text/html", title=title))
    return result


def write(points: pl.LazyFrame, out: Path, repo_id: str) -> Path:
    """Write the Collection of ``repo_id``, whose rows are at ``points``, to ``out / PATH``."""
    path = out / PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(collection(repo_id, bbox(points)).to_dict(), indent=2) + "\n")
    return path
