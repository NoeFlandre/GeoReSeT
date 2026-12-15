"""Reshard one folder of the published dataset into ``train-NNNNN-of-MMMMM.parquet`` files, into a Hub PR.

The folder's Parquet files are downloaded once at the pinned ``main`` revision and streamed in name order (a
file larger than memory is never loaded whole). They are written back in order, with their schema and footer,
as files of about ``target_bytes`` in row groups of about ``group_bytes`` uncompressed, each with a page
index. Readers that align two folders row by row still line up, and readers that stream the files hold one
small row group at a time. The new files are compared with the old ones row by row, and the data contracts
are checked, before one commit adds the new files and deletes the old ones in an open pull request
(``hub.open_pull_request``), so nothing reaches ``main`` before review.

Run it on a node with about twice the folder's size free in its scratch directory:
    pampa-corpus reshard --folder labels/gemma4/raw --pr 37 --work /tmp/reshard
"""

import math
from itertools import groupby
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from pampa_common.layout import shard_file
from pampa_common.log import say

from pampa_corpus import contracts, hub
from pampa_corpus.build.write import COMPRESSION, read_batches, rebatch, rows, same_rows


def _uncompressed(path: Path) -> int:
    """The bytes of the row groups of ``path`` once decompressed."""
    meta = pq.ParquetFile(path).metadata
    return sum(meta.row_group(i).total_byte_size for i in range(meta.num_row_groups))


def plan(paths: list[Path], target_bytes: int, group_bytes: int) -> tuple[int, int]:
    """Rows per group and groups per file, for groups of ``group_bytes`` raw and files of ``target_bytes``."""
    total = rows(paths)
    per_group = max(1, min(total, total * group_bytes // max(1, sum(map(_uncompressed, paths)))))
    files = max(1, round(sum(path.stat().st_size for path in paths) / target_bytes))
    return per_group, math.ceil(math.ceil(total / per_group) / files)


def _schema(paths: list[Path]) -> pa.Schema:
    """The one schema, footer included, of all ``paths``."""
    first = pq.read_schema(paths[0])
    for path in paths[1:]:
        if not pq.read_schema(path).equals(first, check_metadata=True):
            raise ValueError(f"{path.name}: another schema or footer than {paths[0].name}")
    return first


def reshard(paths: list[Path], out: Path, target_bytes: int, group_bytes: int) -> list[Path]:
    """Write the rows of ``paths`` to ``out`` as shards (see the module); returns their paths."""
    schema = _schema(paths)
    per_group, per_file = plan(paths, target_bytes, group_bytes)
    count = math.ceil(math.ceil(rows(paths) / per_group) / per_file)
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    groups = enumerate(rebatch(read_batches(paths, per_group), per_group))
    for _, part in groupby(groups, key=lambda item: item[0] // per_file):  # lazily, one file at a time
        written.append(out / shard_file(len(written), count))
        with pq.ParquetWriter(written[-1], schema, compression=COMPRESSION, write_page_index=True) as writer:
            for _, group in part:
                writer.write_table(group.replace_schema_metadata(schema.metadata), row_group_size=per_group)
    if not same_rows(paths, written, per_group):
        raise ValueError("the new shards differ from their source")
    return written


def _message(folder: str, old: int, new: int, target_bytes: int, group_bytes: int) -> str:
    return (
        f"{folder}: {old} files into {new} of about {target_bytes // 10**6} MB,"
        f" row groups of about {group_bytes // 10**6} MB"
    )


def run(repo: str, folder: str, work: Path, *, pr: int, target_bytes: int, group_bytes: int) -> list[str]:
    """Reshard ``folder`` of ``repo`` in one commit to pull request ``pr``; returns the new file names."""
    rev, old, local = hub.download_folder(repo, folder, work / "in")
    new = reshard([local / path for path in old], work / "out" / folder, target_bytes, group_bytes)
    contracts.enforce(work / "out")
    adds = {f"{folder}/{path.name}": path for path in new}
    message = _message(folder, len(old), len(new), target_bytes, group_bytes)
    hub.commit_to_pr(repo, pr, hub.operations(adds, sorted(set(old) - set(adds))), message)
    say(f"resharded {folder} of {repo} at {rev}: {len(old)} files into {len(new)}")
    return [path.name for path in new]
