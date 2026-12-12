"""One-off merge of each platform's score files into one (``landscape_score.scores_file``, GeoReSeT#311).

Up to v4.1 the scores of a platform were split like its embeddings,
``scores/<source>/shards-AAAAA-BBBBB.parquet``.
Each platform's files are read once, joined in the order of their names (the order of the embedding shards),
and written as one file with the footer of the files they came from, so every score, its model and the code
commit that computed it are kept as they are. One commit to a pull request adds the merged files and deletes
the old ones. Remove this module once the merge is merged.
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import TYPE_CHECKING

import pyarrow as pa
import pyarrow.parquet as pq
from georeset_common.log import say

from georeset_photos import hub
from georeset_photos.landscape_score import SCORES_DIR, scores_file

if TYPE_CHECKING:
    from pathlib import Path


_SCORE = re.compile(rf"^{SCORES_DIR}/(\w+)/[^/]+\.parquet$")


def by_source(files: list[str]) -> dict[str, list[str]]:
    """The score files of each platform among `files`, in name order; merged platforms are left out."""
    grouped: defaultdict[str, list[str]] = defaultdict(list)
    for match in filter(None, map(_SCORE.match, sorted(files))):
        grouped[match[1]].append(match[0])
    return {source: paths for source, paths in grouped.items() if paths != [scores_file(source)]}


def merged(tables: list[pa.Table]) -> pa.Table:
    """The tables one after the other, with their shared footer; refused if their footers differ."""
    footers = {table.schema.metadata.get(b"code_commit") for table in tables}
    if len({tuple(sorted(table.schema.metadata.items())) for table in tables}) != 1:
        msg = f"the files to merge have different footers (code_commit {sorted(map(str, footers))})"
        raise ValueError(msg)
    return pa.concat_tables(tables)


def run(api: hub.HubApi, root: Path, files: list[str], out: Path, revision: str) -> dict[str, int]:
    """Merge the score files of each platform, downloaded under `root`, and commit them to `revision`."""
    adds: list[tuple[Path, str]] = []
    deletes: list[str] = []
    rows: dict[str, int] = {}
    for source, paths in by_source(files).items():
        table = merged([pq.read_table(root / path) for path in paths])
        target = scores_file(source)
        local = out / target
        local.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, local, compression="zstd")
        adds.append((local, target))
        deletes += [path for path in paths if path != target]
        rows[source] = table.num_rows
    hub.commit(api, adds, deletes, "scores/: one file per platform (GeoReSeT#311)", revision=revision)
    return rows


def main(*, pr: str, work: Path) -> None:  # pragma: no cover
    """Merge the score files of the pull request `pr` (refs/pr/N) into it, in one commit."""
    api = hub.connect()[0]
    files = api.list_repo_files(hub.REPO, repo_type="dataset", revision=pr)
    hub.download_folders([SCORES_DIR], work / "in", hub.Revision(pr))
    say(run(api, work / "in", files, work / "out", pr))
