from georeset_common import card_check as module
from georeset_common.card_check import named_columns, patterns, problems, table_files, unmatched

CARD = """---
configs:
- config_name: all
  data_files:
  - split: train
    path: data/*/*.parquet
---

# A dataset

### Fields

| Field | Type | Description |
|---|---|---|
| `id` | string | the row |
| `lat`, `lon` | float | where (`way/1`) |

| Source | Rows |
|---|---:|
| `wikipedia` | 3 |

| column | meaning |
|---|---|
| `decision` | `yes` or `no` |
"""

FILES = [
    "README.md",
    "data/a/train-00000-of-00002.parquet",
    "data/a/train-00001-of-00002.parquet",
    "labels/d.parquet",
]
COLUMNS = {
    "data/a/train-00000-of-00002.parquet": ["id", "lat", "lon"],
    "labels/d.parquet": ["id", "decision"],
}


def test_patterns_read_every_form_of_data_files() -> None:
    assert patterns({"data_files": "a/*.parquet"}) == ["a/*.parquet"]
    assert patterns({"data_files": ["a/*", "b/*"]}) == ["a/*", "b/*"]
    assert patterns(
        {"data_files": [{"split": "train", "path": "a/*"}, {"split": "test", "path": ["b/*", "c/*"]}]}
    ) == [
        "a/*",
        "b/*",
        "c/*",
    ]
    assert patterns({"data_files": {"train": "a/*", "test": ["b/*"]}}) == ["a/*", "b/*"]


def test_a_star_stays_within_one_folder() -> None:
    configs = [
        {"config_name": "one", "data_files": "data/*.parquet"},
        {"config_name": "deep", "data_files": "data/**/*.parquet"},
        {"config_name": "two", "data_files": "data/*/*.parquet"},
    ]

    assert unmatched(configs, FILES) == ["config one: no file matches data/*.parquet"]


def test_named_columns_come_from_field_and_column_tables_only() -> None:
    assert named_columns(CARD) == ["id", "lat", "lon", "decision"]


def test_table_files_reads_one_file_per_table() -> None:
    """Numbered shards of one name are one table; other files of a folder are tables of their own."""
    files = [
        *FILES,
        "eval/a/predictions.parquet",
        "eval/a/metrics.parquet",
        "p/shard-00001.parquet",
        "p/shard-00002.parquet",
    ]

    assert table_files(files) == [
        "data/a/train-00000-of-00002.parquet",
        "eval/a/metrics.parquet",
        "eval/a/predictions.parquet",
        "labels/d.parquet",
        "p/shard-00001.parquet",
    ]


def test_a_card_that_matches_its_files_has_no_problem() -> None:
    assert problems(CARD, FILES, COLUMNS.__getitem__) == []


def test_a_documented_column_no_file_holds_is_a_problem() -> None:
    card = CARD.replace("| `decision` |", "| `landuse` |")

    assert problems(card, FILES, COLUMNS.__getitem__) == [
        "the card documents `landuse`, which no Parquet file holds"
    ]


def test_a_config_without_files_is_a_problem() -> None:
    card = CARD.replace("data/*/*.parquet", "gone/*.parquet")

    assert problems(card, FILES, COLUMNS.__getitem__) == ["config all: no file matches gone/*.parquet"]


def test_main_reports_each_problem_and_fails(monkeypatch, capsys) -> None:
    card = CARD.replace("| `decision` |", "| `landuse` |")
    monkeypatch.setattr(module, "read_card", lambda repo: card)
    monkeypatch.setattr(module, "list_files", lambda repo: FILES)
    monkeypatch.setattr(module, "parquet_columns", lambda repo: COLUMNS.__getitem__)

    assert module.main(["me/data"]) == 1
    assert capsys.readouterr().out == "me/data: the card documents `landuse`, which no Parquet file holds\n"


def test_main_passes_a_matching_card(monkeypatch, capsys) -> None:
    monkeypatch.setattr(module, "read_card", lambda repo: CARD)
    monkeypatch.setattr(module, "list_files", lambda repo: FILES)
    monkeypatch.setattr(module, "parquet_columns", lambda repo: COLUMNS.__getitem__)

    assert module.main(["me/data"]) == 0
    assert capsys.readouterr().out == "me/data: the card matches its files\n"
