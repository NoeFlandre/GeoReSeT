"""Rewrite the vector files of one dataset folder so the Hub viewer can read them, into a Hub pull request.

The Hub viewer reads a whole row group and gives up past 300 MB. Each file keeps its name, rows, order,
schema and footer; only its row groups change, to at most VECTOR_ROW_GROUP rows with a page index. Every
rewritten file is read back and compared with its source before any upload. The folder is read at the pinned
``main`` revision and committed in one commit to an open pull request (``hub.open_pull_request``), so nothing
reaches ``main`` before review. Two folders can run at once, into the same pull request.

Run it on a node with about twice the folder's size free in its scratch directory:
    georeset regroup --folder embeddings --pr 34 --work /tmp/regroup
"""

from pathlib import Path

import pyarrow.parquet as pq
from georeset_common.log import say

from georeset import hub
from georeset.build.write import VECTOR_ROW_GROUP, write_table


def _same(a: Path, b: Path) -> bool:
    """Whether the Parquet files ``a`` and ``b`` hold the same rows in the same order, schema and footer."""
    left, right = pq.ParquetFile(a), pq.ParquetFile(b)
    if left.metadata.num_rows != right.metadata.num_rows or not left.schema_arrow.equals(
        right.schema_arrow, check_metadata=True
    ):
        return False
    pairs = zip(left.iter_batches(VECTOR_ROW_GROUP), right.iter_batches(VECTOR_ROW_GROUP), strict=True)
    return all(x.equals(y) for x, y in pairs)


def regroup_file(path: Path, out: Path) -> Path:
    """``path`` rewritten into ``out`` under the same name, in row groups of at most VECTOR_ROW_GROUP rows."""
    new = write_table(pq.read_table(path), out / path.name, row_group_size=VECTOR_ROW_GROUP)
    if not _same(path, new):
        raise ValueError(f"{path.name}: the rewritten file differs from its source")
    return new


def run(repo: str, folder: str, work: Path, *, pr: int) -> list[str]:
    """Regroup every Parquet file of ``folder`` of ``repo`` and commit them to pull request ``pr``."""
    rev, old, local = hub.download_folder(repo, folder, work / "in")
    new = [regroup_file(local / path, work / "out" / folder) for path in old]
    message = f"{folder}: row groups of {VECTOR_ROW_GROUP:,} rows and a page index, for the Hub viewer"
    hub.add_to_pr(repo, pr, {f"{folder}/{path.name}": path for path in new}, message)
    say(f"regrouped {len(new)} files of {folder} of {repo} at {rev}")
    return [path.name for path in new]
