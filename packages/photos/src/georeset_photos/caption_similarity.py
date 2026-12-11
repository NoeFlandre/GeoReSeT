"""How alike the two captions of each photo are: the cosine of their Harrier embeddings, a `flags` column.

`caption_similarity` is the cosine between the Gemma and the LFM caption embeddings of a photo (both
`caption_embeddings` configs, L2-normalised). It is a number, with no threshold: 1 when both captions say the
same, about 0.73 for the captions of two random photos of one platform. A low value often means that one
captioner saw a photograph where the other saw a map, a chart or a text graphic. Null for a photo without both
captions.

The two models pack their shards into files differently (`shards-AAAAA-BBBBB.parquet`), so each Gemma file is
paired with the LFM files whose shard range overlaps its own: one file at a time, never a whole platform, in
memory.

Run:  HF_TOKEN=... PHOTOS_WORK=... python -m georeset_photos caption-similarity  (`shape.compare_captions`)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from georeset_photos import hub, layout
from georeset_photos.embed import normalise
from georeset_photos.schema import VECTOR

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

KEYS = ["platform", "photo_id"]
FOLDER = "caption_embeddings"
COLUMNS = pl.Schema({"caption_similarity": pl.Float32})
_SCHEMA = pl.Schema({"platform": pl.String, "photo_id": pl.String, **COLUMNS})


def _unit(embeddings: pl.Series) -> np.ndarray:
    return normalise(embeddings.to_numpy().astype(np.float32))


def similarity(gemma: pl.DataFrame, lfm: pl.DataFrame) -> pl.DataFrame:
    """KEYS and `caption_similarity` of each photo with an embedding (`embedding`) in both frames."""
    pairs = gemma.select(*KEYS, VECTOR).join(
        lfm.select(*KEYS, pl.col(VECTOR).alias("other")), on=KEYS, how="inner"
    )
    cosine = np.einsum("ij,ij->i", _unit(pairs[VECTOR]), _unit(pairs["other"]))
    return pairs.select(KEYS).with_columns(caption_similarity=pl.Series(cosine)).cast(dict(_SCHEMA))


def _span(name: str) -> tuple[int, int]:
    first, last = name.removeprefix("shards-").removesuffix(".parquet").split("-")
    return int(first), int(last)


def overlapping(name: str, others: list[str]) -> list[str]:
    """The names in `others` whose shard range meets that of `name` (all `shards-AAAAA-BBBBB.parquet`)."""
    first, last = _span(name)
    return [other for other in others if _span(other)[0] <= last and _span(other)[1] >= first]


def _source(gemma: Path, lfm: Path) -> Iterator[pl.DataFrame]:
    """`similarity` of each Gemma file of one source folder, against the LFM files that overlap it."""
    lfm_names = sorted(path.name for path in lfm.glob("*.parquet"))
    for path in sorted(gemma.glob("*.parquet")):
        others = [pl.read_parquet(lfm / name) for name in overlapping(path.name, lfm_names)]
        if others:
            yield similarity(pl.read_parquet(path), pl.concat(others))


def read(folder: Path) -> pl.DataFrame:
    """`similarity` of every photo of a local copy of `caption_embeddings/`, one Gemma file at a time."""
    sources = sorted(path.name for path in (folder / layout.GEMMA).glob("*"))
    frames = [
        frame
        for name in sources
        for frame in _source(folder / layout.GEMMA / name, folder / layout.LFM / name)
    ]
    return pl.concat([pl.DataFrame(schema=_SCHEMA), *frames])


def compute(work: Path) -> pl.DataFrame:  # pragma: no cover
    """`similarity` of every photo, from one download of both caption embedding folders."""
    folders = [f"{FOLDER}/{model}" for model in layout.CAPTION_MODELS]
    local = hub.download_folders(folders, work / "caption-similarity-hub", hub.MAIN)
    return read(local / FOLDER)
