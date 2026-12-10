"""The dataset's STAC Collection: where and when the stored photos were taken, for Earth-observation tools.

A STAC Collection is metadata only. A catalogue or a client such as pystac-client finds the photos by area and
date through it, then reads them from the Hub as the card shows. `card` writes it from the index, beside the
card, at `PATH`.
"""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, time
from typing import TYPE_CHECKING

import polars as pl
import pystac

from georeset_photos import location

if TYPE_CHECKING:
    from pathlib import Path

PATH = "stac/collection.json"
TITLE = "GeoReSeT geotagged photos"
DESCRIPTION = (
    "Geotagged outdoor photos from Flickr, Mapillary, Wikimedia, an iNaturalist landscape subset and four "
    "camera-trap collections, each with its coordinates, date and license, image and caption embeddings, two "
    "captions, a landscape score and quality flags. Each photo keeps its own license: see the dataset card."
)
KEYWORDS = ["geospatial", "street-level-imagery", "landscape", "image-captioning", "photos"]
END_OF_DAY = time(23, 59, 59)
# The year of Niépce's view from the window at Le Gras, the oldest surviving photograph: no photo is older.
# The source table holds a few earlier dates (year 0, 1000, 1808), which `location.bad_timestamp` lets by.
FIRST_PHOTOGRAPH = date(1826, 1, 1)


def extent(index: pl.LazyFrame, now: datetime) -> tuple[list[float], list[datetime]]:
    """Bbox (west, south, east, north) and interval of the stored photos of the index (`status` ok).

    The interval runs from the first to the end of the last day with a good date: not `location.bad_timestamp`
    and not before `FIRST_PHOTOGRAPH`. Dates are read alone, as that check does: iNaturalist gives bare dates.
    """
    stored = index.filter(pl.col("status") == "ok")
    lon, lat = pl.col("lon"), pl.col("lat")
    box = stored.select(west=lon.min(), south=lat.min(), east=lon.max(), north=lat.max())
    captured_at = pl.col("captured_at")
    day = captured_at.str.slice(0, len("2000-01-01")).str.to_date("%Y-%m-%d", strict=False)
    good = ~location.bad_timestamp(captured_at, now) & (day >= FIRST_PHOTOGRAPH)
    days = stored.filter(good).select(first=day.min(), last=day.max())
    first, last = days.collect().row(0)
    interval = [datetime.combine(first, time(), UTC), datetime.combine(last, END_OF_DAY, UTC)]
    return list(box.collect().row(0)), interval


def collection(repo_id: str, bbox: list[float], interval: list[datetime]) -> pystac.Collection:
    """The Collection of the dataset `repo_id`, whose photos lie in `bbox` and were taken in `interval`."""
    page = f"https://huggingface.co/datasets/{repo_id}"
    result = pystac.Collection(
        id=repo_id.replace("/", "-"),
        title=TITLE,
        description=DESCRIPTION,
        extent=pystac.Extent(pystac.SpatialExtent([bbox]), pystac.TemporalExtent([interval])),
        license="other",  # each photo keeps its own license, in its row
        keywords=KEYWORDS,
    )
    result.set_self_href(f"{page}/resolve/main/{PATH}")
    result.add_link(pystac.Link("describedby", page, media_type="text/html", title="Dataset card"))
    licenses = f"{page}#licenses-and-limits"
    result.add_link(pystac.Link("license", licenses, media_type="text/html", title="Licenses and limits"))
    return result


def write(index: pl.LazyFrame, folder: Path, repo_id: str, now: datetime) -> Path:
    """Write the Collection of `repo_id`, from its `index`, to `folder / PATH`."""
    path = folder / PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    document = collection(repo_id, *extent(index, now)).to_dict()
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    return path
