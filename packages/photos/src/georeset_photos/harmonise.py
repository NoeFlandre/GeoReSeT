"""One-off move of the published tables to v4.0, the naming the GeoReSeT datasets share (GeoReSeT#273).

The photo data (``data/``, ``index/``) and the flags are not touched. The tables made from the photos are:

* ``captions/`` and ``caption_embeddings/``: their model folder becomes its alias (``gemma4``, ``lfm3_vl``);
* ``embeddings/``, ``scores/`` and ``caption_embeddings/``: the ``embedding`` column becomes ``vector``, and
  the footer names the model, its revision and the commit of the code that wrote the file;
* ``assets/``: the caption PCA maps take the alias in their name.

Captions are moved without being read (they carry model, revision and commit on each row). Each folder is
downloaded once, rewritten and committed, so the work folder holds one folder at a time. Remove this module
once the v4.0 tag is set.
"""

from __future__ import annotations

import re
import shutil
from typing import TYPE_CHECKING

import pyarrow.parquet as pq
from georeset_common.log import say

from georeset_photos import caption_embed, embed, hub, layout
from georeset_photos.schema import VECTOR, stamped

if TYPE_CHECKING:
    from pathlib import Path

    import pyarrow as pa

    from georeset_photos.hub import HubApi

VERSION = "v4.0"
OLD_COLUMN = "embedding"
FOLDERS = {"gemma-4-E4B-it": layout.GEMMA, "LFM3-VL-2B": layout.LFM}  # the model folders up to v3.1
ASSETS = {"gemma": layout.GEMMA, "lfm": layout.LFM}  # the caption PCA maps, by short name up to v3.1
_FOLDER = re.compile(r"^(captions|caption_embeddings)/([^/]+)/")
_ASSET = re.compile(r"^assets/captions_(gemma|lfm)_pca_")
# The model of each folder of vectors or scores, and its revision.
MODELS = {
    "embeddings": (embed.MODEL, embed.REVISION),
    "scores": (embed.MODEL, embed.REVISION),
    "caption_embeddings": (caption_embed.MODEL, caption_embed.REVISION),
}


def new_path(path: str) -> str:
    """Where a file of the dataset sits from v4.0 on."""
    path = _FOLDER.sub(lambda m: f"{m[1]}/{FOLDERS.get(m[2], m[2])}/", path)
    return _ASSET.sub(lambda m: f"assets/captions_{ASSETS[m[1]]}_pca_", path)


def rewritten(path: str) -> bool:
    """True for a file whose content changes: a Parquet file of a folder of vectors or scores."""
    return path.endswith(".parquet") and path.split("/", 1)[0] in MODELS


def table(path: str, read: pa.Table) -> pa.Table:
    """The table of the file `path` as v4.0 writes it: `vector` for `embedding`, and the provenance footer."""
    if OLD_COLUMN in read.column_names:
        footer = read.schema.metadata
        read = read.rename_columns([VECTOR if name == OLD_COLUMN else name for name in read.column_names])
        read = read.replace_schema_metadata(footer)  # renaming drops it
    model, revision = MODELS[path.split("/", 1)[0]]
    return stamped(read, model=model, model_revision=revision)


def moves(files: list[str]) -> list[tuple[str, str]]:
    """(old, new) of every file that only changes place: captions and assets."""
    return [(path, new_path(path)) for path in files if new_path(path) != path and not rewritten(path)]


def groups(files: list[str]) -> dict[str, list[str]]:
    """The files to rewrite, by the folder they are downloaded and committed with (one model folder each)."""
    found: dict[str, list[str]] = {}
    for path in sorted(files):
        if rewritten(path):
            parts = path.split("/")
            key = "/".join(parts[:2]) if parts[0] == "caption_embeddings" else parts[0]
            found.setdefault(key, []).append(path)
    return found


def rewrite(paths: list[str], local: Path, out: Path) -> list[tuple[Path, str]]:
    """Write the v4.0 table of each downloaded file of `paths` under `out`; return (file, its new path)."""
    adds = []
    for path in paths:
        target = out / new_path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table(path, pq.read_table(local / path)), target, compression="zstd")
        adds.append((target, new_path(path)))
    return adds


def moved_away(adds: list[tuple[Path, str]], olds: list[str]) -> list[str]:
    """The old paths that no rewritten file replaces: to delete in the same commit."""
    kept = {path for _, path in adds}
    return [old for old in olds if old not in kept]


def main(*, work: Path) -> None:  # pragma: no cover
    """Move the dataset to v4.0: one commit per folder of vectors or scores, then one for the moves."""
    api: HubApi = hub.connect()[0]
    head = hub.Revision(str(api.dataset_info(hub.REPO).sha))
    files = api.list_repo_files(hub.REPO, repo_type="dataset", revision=head)
    for key, paths in groups(files).items():
        local, out = work / "in", work / "out"
        hub.download_folders([key], local, head)
        adds = rewrite(paths, local, out)
        message = f"{VERSION}: {key}, the `vector` column and its provenance"
        hub.commit(api, adds, moved_away(adds, paths), message)
        say({"folder": key, "files": len(adds)})
        shutil.rmtree(work)
    pairs = moves(files)
    hub.move(api, pairs, f"{VERSION}: caption folders and maps named by model alias")
    say({"moved": len(pairs)})
