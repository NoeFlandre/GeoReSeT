"""Write frames as ``train-XXXXX-of-YYYYY.parquet`` shards, atomically per directory."""

import json
import math
import shutil
from collections.abc import Iterable, Mapping
from pathlib import Path

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from georeset_common.layout import shard_file

ROW_GROUP_SIZE = 100_000
COMPRESSION = "zstd"


def _geo_metadata(column: str) -> dict[bytes, bytes]:
    geo = {
        "version": "1.1.0",
        "primary_column": column,
        "columns": {column: {"encoding": "WKB", "geometry_types": []}},
    }
    return {b"geo": json.dumps(geo).encode()}


def _table(df: pl.DataFrame, footer: Mapping[bytes, bytes]) -> pa.Table:
    table = df.to_arrow()
    return table.replace_schema_metadata(footer) if footer else table


class _Shards:
    """Fills ``count`` shards of ``size`` rows in order, opening each file on demand."""

    def __init__(
        self, folder: Path, count: int, size: int, row_group_size: int, footer: Mapping[bytes, bytes]
    ) -> None:
        self.folder, self.count, self.size = folder, count, size
        self.row_group_size, self.footer = row_group_size, footer
        self.index, self.filled, self.writer = 0, 0, None

    def _open(self, table: pa.Table) -> pq.ParquetWriter:
        return pq.ParquetWriter(
            self.folder / shard_file(self.index, self.count), table.schema, compression=COMPRESSION
        )

    def write(self, df: pl.DataFrame) -> None:
        while df.height:
            part = df.head(self.size - self.filled)
            table = _table(part, self.footer)
            self.writer = self.writer or self._open(table)
            self.writer.write_table(table, row_group_size=self.row_group_size)
            self.filled += part.height
            df = df.slice(part.height)
            if self.filled == self.size:
                self.close()

    def close(self) -> None:
        if self.writer:
            self.writer.close()
            self.index, self.filled, self.writer = self.index + 1, 0, None


def write_stream(
    frames: Iterable[pl.DataFrame],
    total: int,
    out: Path,
    rows_per_shard: int,
    *,
    row_group_size: int = ROW_GROUP_SIZE,
    geometry: str | None = None,
    metadata: Mapping[bytes, bytes] | None = None,
) -> list[Path]:
    """Replace ``out`` with ``total`` rows streamed from ``frames``; returns the shard paths.

    ``geometry`` names a WKB column to describe as GeoParquet; ``metadata`` goes in every shard's footer
    (``georeset_common.layout.provenance``).
    """
    if total == 0:
        return []
    tmp = out.with_name(out.name + ".tmp")  # pragma: no mutate (private scratch name)
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    footer = {**(_geo_metadata(geometry) if geometry else {}), **(metadata or {})}
    shards = _Shards(tmp, math.ceil(total / rows_per_shard), rows_per_shard, row_group_size, footer)
    for frame in frames:
        shards.write(frame)
    shards.close()
    shutil.rmtree(out, ignore_errors=True)
    tmp.rename(out)
    return sorted(out.iterdir())
