"""One-off: the landscape score mosaics of v4.1 with a public-facing header, the same photos (GeoReSeT#311).

The v4.1 mosaics are titled like ``flickr: landscape score landscape-v3, open licences``, and their
font lacks ``≥``. Drawing them again would pick other photos, because the scores' row order changed in
v4.1. So each mosaic is read from the Hub, its tiles are cut out of its grid, and `landscape_mosaic.draw`
lays them out again under the platform's name, with the band labels of its thresholds. All go to a pull
request in one commit. Remove this module once the pull request is merged.
"""

from __future__ import annotations

import io
from typing import TYPE_CHECKING

from georeset_common.log import say
from PIL import Image

from georeset_photos import hub, layout
from georeset_photos import landscape_mosaic as mosaic
from georeset_photos.config import work_root
from georeset_photos.landscape_score import load_thresholds

if TYPE_CHECKING:
    from collections.abc import Sequence

OLD_LABEL_WIDTH = 230  # the v4.1 layout: labels on the left, a title above
OLD_TITLE_HEIGHT = 44


def tiles(image: Image.Image) -> list[list[Image.Image]]:
    """The squares of a v4.1 mosaic, row by row, left to right (a missing photo's grey square included)."""
    step = mosaic.TILE + mosaic.GAP
    count = (image.height - OLD_TITLE_HEIGHT) // step
    return [
        [
            image.crop((left, top, left + mosaic.TILE, top + mosaic.TILE))
            for left in range(OLD_LABEL_WIDTH, OLD_LABEL_WIDTH + mosaic.SAMPLE * step, step)
        ]
        for top in range(OLD_TITLE_HEIGHT, OLD_TITLE_HEIGHT + count * step, step)
    ]


def retitled(image: Image.Image, source: str, thresholds: Sequence[float]) -> Image.Image:
    """The mosaic of `source` drawn again from its own squares, with the new header and band labels."""
    labels = [mosaic.band_label(band) for band in mosaic.score_bands(thresholds)][::-1]
    rows = tiles(image)
    if len(rows) != len(labels):
        msg = f"{source}: {len(rows)} rows in the mosaic, {len(labels)} bands in its thresholds"
        raise ValueError(msg)
    return mosaic.draw(mosaic.title(source), list(zip(labels, rows, strict=True)))


def main(*, revision: str, pr: str) -> None:  # pragma: no cover
    """Command line: every mosaic at `revision`, retitled, into the pull request `pr` (refs/pr/N)."""
    api, _ = hub.connect()
    work = work_root() / "mosaic-retitle"
    work.mkdir(parents=True, exist_ok=True)
    thresholds = load_thresholds()
    adds = []
    for source in mosaic.PUBLISHED:
        path = layout.LANDSCAPE_MOSAIC.format(source=source)
        old = Image.open(io.BytesIO(hub.fetch_bytes(path, revision=hub.Revision(revision)))).convert("RGB")
        local = work / f"{source}.jpg"
        retitled(old, source, thresholds[source]).save(local, quality=mosaic.JPEG_QUALITY)
        adds.append((local, path))
    hub.commit(
        api, adds, [], "assets/mosaics/: a public-facing title, the same photos (GeoReSeT#311)", revision=pr
    )
    say({"mosaics": len(adds)})
