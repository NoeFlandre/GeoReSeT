"""Check that a dataset card on the Hub matches the dataset's files.

Two rules, each a promise the card makes to its readers:

- every config's ``data_files`` pattern matches at least one file of the repository;
- every column that a field table of the card names (a table whose first header is ``Field`` or ``Column``)
  is held by at least one Parquet file of the repository.

Columns are read from the schema of the first Parquet file of each table: one footer per table, never the
rows, and never a glob on the Hub. Usage, which exits 1 on any problem:
``python -m georeset_common.card_check NoeFlandre/GeoReSeT-Corpus``.
"""

import posixpath
import re
import sys
import time
from collections.abc import Callable
from pathlib import PurePosixPath
from typing import Any

import polars as pl
from huggingface_hub import DatasetCard, HfApi
from huggingface_hub.hf_api import RepoFile

_FIELD_HEADER = re.compile(r"\|\s*(field|column)\s*\|", re.IGNORECASE)
_TABLE = re.compile(r"(?:^\|.*(?:\n|$))+", re.MULTILINE)  # a run of lines that start with |
_NAME = re.compile(r"`([^`]+)`")
_DIGITS = re.compile(r"\d+")
RETRY_WAITS = (5, 30, 120)  # seconds before each retry of a failed read (the Hub throttles bursts)


def _listed(value: str | list[str]) -> list[str]:
    """``value`` as a list: a lone string is a list of one."""
    return [value] if isinstance(value, str) else value


def _paths(entry: str | list[str] | dict[str, Any]) -> list[str]:
    """The patterns of one ``data_files`` entry: a pattern, a list of them, or a split with its ``path``."""
    return _listed(entry["path"] if isinstance(entry, dict) else entry)


def patterns(config: dict[str, Any]) -> list[str]:
    """The file patterns of one config, whichever form its ``data_files`` takes."""
    files = config["data_files"]
    entries = list(files.values()) if isinstance(files, dict) else _listed(files)
    return [path for entry in entries for path in _paths(entry)]


def unmatched(configs: list[dict[str, Any]], files: list[str]) -> list[str]:
    """The patterns of ``configs`` that no file of ``files`` matches (``*`` stays within a folder)."""
    paths = [PurePosixPath(file) for file in files]
    pairs = _named_patterns(configs)
    return [
        f"config {name}: no file matches {pattern}" for name, pattern in pairs if not _matched(pattern, paths)
    ]


def _named_patterns(configs: list[dict[str, Any]]) -> list[tuple[str, str]]:
    return [(config["config_name"], pattern) for config in configs for pattern in patterns(config)]


def _matched(pattern: str, paths: list[PurePosixPath]) -> bool:
    return any(path.full_match(pattern) for path in paths)


def named_columns(card: str) -> list[str]:
    """The columns named in the first cell of each row of the card's field tables, in order."""
    return [name for row in _field_rows(card) for name in _NAME.findall(row.split("|")[1])]


def _field_rows(card: str) -> list[str]:
    """The body rows of the card's field tables (a table whose first header is ``Field`` or ``Column``)."""
    tables = [block.splitlines() for block in _TABLE.findall(card)]
    return [row for header, _, *body in tables if _FIELD_HEADER.match(header) for row in body]


def table_files(files: list[str]) -> list[str]:
    """The first Parquet file of each table, in name order.

    A table is the files of one folder whose names differ only in their numbers (``train-00001-of-00004``,
    ``shard-00012``); any other Parquet file is a table of its own.
    """
    tables: dict[tuple[str, str], str] = {}
    for file in sorted(f for f in files if f.endswith(".parquet")):
        tables.setdefault((posixpath.dirname(file), _DIGITS.sub("N", posixpath.basename(file))), file)
    return list(tables.values())


def problems(card: str, files: list[str], columns_of: Callable[[str], list[str]]) -> list[str]:
    """Every broken promise of ``card`` about ``files``; ``columns_of`` gives the columns of one file."""
    configs = DatasetCard(card).data.to_dict().get("configs", [])
    held = set().union(*map(columns_of, table_files(files)))
    missing = [name for name in dict.fromkeys(named_columns(card)) if name not in held]
    return unmatched(configs, files) + [
        f"the card documents `{name}`, which no Parquet file holds" for name in missing
    ]


def read_card(repo: str) -> str:  # pragma: no cover (reads the Hub)
    """The README of a dataset repository."""
    return str(DatasetCard.load(repo, repo_type="dataset").content)


def list_files(repo: str) -> list[str]:  # pragma: no cover (reads the Hub)
    """Every file of a dataset repository, in one paginated listing."""
    tree = HfApi().list_repo_tree(repo, repo_type="dataset", recursive=True)
    return [item.path for item in tree if isinstance(item, RepoFile)]


def parquet_columns(repo: str) -> Callable[[str], list[str]]:  # pragma: no cover (reads the Hub)
    """A reader of the columns of one Parquet file of ``repo``, from its footer only, with a few retries."""

    def columns(file: str) -> list[str]:
        for wait in RETRY_WAITS:
            try:
                return pl.scan_parquet(f"hf://datasets/{repo}/{file}").collect_schema().names()
            except pl.exceptions.ComputeError:
                time.sleep(wait)
        return pl.scan_parquet(f"hf://datasets/{repo}/{file}").collect_schema().names()

    return columns


def main(argv: list[str]) -> int:
    """Entry point: ``python -m georeset_common.card_check <dataset repo>``."""
    repo = argv[0]
    found = problems(read_card(repo), list_files(repo), parquet_columns(repo))
    for line in found or ["the card matches its files"]:
        print(f"{repo}: {line}")  # noqa: T201
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
