"""The dataset configs of the root card: one per kind of table, each row tagged with its inputs.

Every pool folder (``<task>/<unit>/[<pool>/]<labeller or captioner>/``) holds the
same kinds of tables: predictions, metrics, nearest-neighbour results and so on.
Each kind is one config that lists that file of every folder, so its files must
share one schema; the predictions of translated sentences carry two more columns,
so they are a kind of their own. Before a table goes to the Hub, ``tagged`` puts
``TAGS`` first: the folder's eval, its texts and their exact source (dataset and
revision, labelling round or captioner) and the language model with its revision,
read from the folder's ``summary.json``. A config's rows can so be filtered by
run, and every number traces back to its inputs. The tables' own columns and
values are kept as they are.
"""

from __future__ import annotations

import io
import re
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING

import polars as pl
from georeset_common import layout
from huggingface_hub import CommitOperationAdd

from georeset_corpus_assessment import settings
from georeset_corpus_assessment.breakdown import BY_SOURCE, GOLD_LABELS
from georeset_corpus_assessment.card import LANGUAGES
from georeset_corpus_assessment.landscape import LANDSCAPE_CLASSES, LANDSCAPE_GOLD, LANDSCAPE_SCORES
from georeset_corpus_assessment.publish import KNN_DIR, PLACES_DIR, PREDICTIONS
from georeset_corpus_assessment.shared import SHARED_SCORES

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Mapping, Sequence

    from huggingface_hub import CommitOperation

TAGS = (
    "task",
    "unit",
    "pool",
    "labelling_round",
    "captioner",
    "source_dataset",
    "source_revision",
    "model",
    "model_revision",
)
# A pool folder and the file in it; photo folders have no pool.
_FOLDER = re.compile(
    r"^(?P<task>eunis|worldcover)/(?P<unit>sentences|photos)/(?:(?P<pool>yes|no|matched|translated)/)?"
    r"(?P<alias>lfm25|lfm3_vl|gemma4)/(?P<file>.+\.parquet)$"
)
TRANSLATED = "translated"
# (config, file in the folder), in the card's order.
METRICS = "metrics.parquet"
KINDS = (
    ("predictions", PREDICTIONS),
    (f"{TRANSLATED}_predictions", PREDICTIONS),
    ("metrics", METRICS),
    ("knn_predictions", f"{KNN_DIR}/{PREDICTIONS}"),
    ("knn_neighbours", f"{KNN_DIR}/neighbours.parquet"),
    ("knn_metrics", f"{KNN_DIR}/{METRICS}"),
    ("knn_regions", f"{KNN_DIR}/regions.parquet"),
    ("places_predictions", f"{PLACES_DIR}/{PREDICTIONS}"),
    ("places_metrics", f"{PLACES_DIR}/{METRICS}"),
    ("by_source", BY_SOURCE),
    ("gold_labels", GOLD_LABELS),
    ("landscape_metrics", LANDSCAPE_SCORES),
    ("landscape_gold_labels", LANDSCAPE_GOLD),
    ("landscape_classes", LANDSCAPE_CLASSES),
    ("shared_metrics", SHARED_SCORES),
    ("languages", LANGUAGES),
    ("languages_knn", f"{KNN_DIR}/{LANGUAGES}"),
)
DEFAULT = KINDS[0][0]  # the config the Hub viewer opens on
_KIND_OF_FILE = {file: name for name, file in reversed(KINDS)}


def kind(path: str) -> str | None:
    """Return the config of a dataset file, or None for a file no config lists by folder."""
    match = _FOLDER.match(path)
    if match is None or match["file"] not in _KIND_OF_FILE:
        return None
    name = _KIND_OF_FILE[match["file"]]
    return f"{TRANSLATED}_{name}" if name == "predictions" and match["pool"] == TRANSLATED else name


def folder(path: str) -> str | None:
    """Return the pool folder of a table that a config lists, or None for any other file."""
    match = _FOLDER.match(path)
    return None if match is None or kind(path) is None else path.removesuffix(f"/{match['file']}")


def tagged(frame: pl.DataFrame, path: str, summary: Mapping[str, str]) -> pl.DataFrame:
    """Return the table at ``path`` led by its ``TAGS``, from its folder's ``summary``.

    A table that no config lists is returned as it is.
    """
    match = _FOLDER.match(path)
    if match is None or kind(path) is None:
        return frame
    values = {**match.groupdict(), **_inputs(summary, photos=match["unit"] == "photos")}
    tags = [pl.lit(values[tag], dtype=pl.String).alias(tag) for tag in TAGS]
    return frame.select(*tags, pl.exclude(TAGS))


def _inputs(summary: Mapping[str, str], *, photos: bool) -> dict[str, str | None]:
    """Return the tags read from a folder's ``summary``: the texts' source and the language model."""
    source = (
        {"captioner": summary["captioner"], "source_dataset": settings.PHOTO_DATASET}
        if photos
        else {"labelling_round": summary["labelling_round"], "source_dataset": settings.SOURCE_DATASET}
    )
    return {
        "labelling_round": None,
        "captioner": None,
        **source,
        "source_revision": _loadable(summary["source_revision"]),
        "model": summary["model"],
        "model_revision": summary["model_revision"],
    }


def tagged_operations(
    operations: Sequence[CommitOperation], summary_of: Callable[[str], Mapping[str, str]]
) -> list[CommitOperation]:
    """Return a commit's operations with each listed table's upload ``tagged``.

    Every table upload also names, in its Parquet footer, the code commit that wrote it (``code_commit``).
    ``summary_of`` gives the ``summary.json`` of a pool folder.
    """
    return [_tagged_upload(operation, summary_of) for operation in operations]


def _tagged_upload(
    operation: CommitOperation, summary_of: Callable[[str], Mapping[str, str]]
) -> CommitOperation:
    """Return the upload of a table from a local file with ``code_commit`` in its footer, tagged when listed.

    Any other operation is returned as it is.
    """
    local = operation.path_or_fileobj if isinstance(operation, CommitOperationAdd) else None
    if not operation.path_in_repo.endswith(".parquet") or not isinstance(local, (str, Path)):
        return operation
    table = pl.read_parquet(local)
    where = folder(operation.path_in_repo)
    if where is not None:
        table = tagged(table, operation.path_in_repo, summary_of(where))
    buffer = io.BytesIO()
    table.write_parquet(buffer, metadata={"code_commit": layout.code_commit()})
    return CommitOperationAdd(operation.path_in_repo, buffer.getvalue())


def _loadable(revision: str) -> str:
    """Return a source revision that still exists: the photo results' squashed one maps to its tag."""
    gone = revision.startswith(settings.PHOTO_RESULTS_REVISION)
    return settings.PHOTO_DATASET_REVISION if gone else revision


def listing(paths: Collection[str]) -> str:
    """Return the config entries of the folder tables among ``paths``, one per kind that has files.

    ``DEFAULT`` is the default config, so no other listing may mark one.
    """
    files: defaultdict[str, list[str]] = defaultdict(list)
    for path in sorted(paths):
        if (name := kind(path)) is not None:
            files[name].append(path)
    return "".join(_entry(name, files[name]) for name, _ in KINDS if name in files)


def _entry(name: str, paths: list[str]) -> str:
    listed = "".join(f"  - {path}\n" for path in paths)
    default = "  default: true\n" if name == DEFAULT else ""
    return f"- config_name: {name}\n  data_files:\n{listed}{default}"


_ONE_FILE = re.compile(r"^  data_files: (\S+)$", re.MULTILINE)


def retired(entry: str) -> bool:
    """Whether a card's config entry is an earlier one-file config of a folder table, now in ``listing``."""
    match = _ONE_FILE.search(entry)
    return match is not None and kind(match[1]) is not None
