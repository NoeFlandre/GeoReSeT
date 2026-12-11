"""The noise-filter section of the root card, from each pool's audit files."""

from pathlib import Path

import polars as pl
from georeset_common.skeleton import missing_legends

from georeset_corpus_assessment.ablation import ABLATION_SCHEMA
from georeset_corpus_assessment.ablation_card import (
    REMOVED,
    RERUN,
    RESCORED,
    PoolFilters,
    filters_configs,
    filters_section,
    read_pool_filters,
)
from georeset_corpus_assessment.filters import FILTERS


def results(methods: tuple[str, ...], effect: float = 0.0123, p_holm: float = 0.01) -> pl.DataFrame:
    rows = [
        {
            **{name: 0.0 for name, dtype in ABLATION_SCHEMA.items() if dtype == pl.Float64},
            "filter": name,
            "level": level,
            "metric": metric,
            "sentences": 100,
            "removed": 10,
            "change": -0.002,
            "change_low": -0.004,
            "change_high": 0.001,
            "effect": effect,
            "effect_low": 0.01,
            "effect_high": 0.015,
            "p_holm": p_holm,
        }
        for name in FILTERS
        for level in (1, 2)
        for metric in ("micro_f1", "macro_f1")
    ]
    table = pl.DataFrame(rows, schema=ABLATION_SCHEMA)
    return pl.concat(table.with_columns(method=pl.lit(method)) for method in methods)


def removed() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "filter": [name for name in FILTERS for _ in range(2)],
            "source": ["website", "wikipedia"] * len(FILTERS),
            "sentences": [30, 70] * len(FILTERS),
            "removed": [3, 2] * len(FILTERS),
        }
    )


def test_the_section_has_one_table_per_shown_pool_and_a_row_per_filter() -> None:
    pool = PoolFilters(results(("model", "knn")), removed(), results(("knn", "knn_places"), p_holm=0.2))

    section = filters_section({"eunis/sentences/yes/lfm25": pool, "eunis/sentences/no/lfm25": pool})

    assert section.startswith("## Noise filters\n")
    assert missing_legends(section) == []
    assert section.count("**EUNIS, sentences labelled relevant by LFM2.5-2.6B**") == 1
    assert "labelled not relevant" not in section
    rows = [line for line in section.splitlines() if line.startswith("| `") and "%" in line]
    assert len(rows) == len(FILTERS)
    assert rows[0].startswith("| `repeated` | The same text")
    assert "| 5.0% | -0.20 [-0.40, +0.10] | **+1.23** [+1.00, +1.50] | +1.23 [+1.00, +1.50] |" in rows[0]


def test_a_pool_whose_search_has_not_run_shows_it_as_pending() -> None:
    section = filters_section(
        {"worldcover/sentences/yes/lfm25": PoolFilters(results(("model",), p_holm=0.3), removed(), None)}
    )

    assert "**WorldCover, sentences labelled relevant by LFM2.5-2.6B**" in section
    row = next(line for line in section.splitlines() if line.startswith("| `short`"))
    assert row.endswith("| +1.23 [+1.00, +1.50] | pending | pending |")


def test_pool_files_read_back_with_or_without_the_search(tmp_path: Path) -> None:
    assert read_pool_filters(tmp_path) is None
    (tmp_path / "filters").mkdir()
    results(("model",)).write_parquet(tmp_path / RESCORED)
    removed().write_parquet(tmp_path / REMOVED)

    without = read_pool_filters(tmp_path)
    assert without is not None
    assert without.rerun is None

    results(("knn",)).write_parquet(tmp_path / RERUN)
    with_search = read_pool_filters(tmp_path)
    assert with_search is not None
    assert with_search.rerun is not None
    assert with_search.rerun.height == len(FILTERS) * 4


def test_configs_name_the_tables_of_each_eval_that_exist() -> None:
    files = [
        "eunis/sentences/yes/lfm25/filters/rescored.parquet",
        "eunis/sentences/no/gemma4/filters/rerun.parquet",
    ]

    assert filters_configs(files) == (
        "- config_name: filters_eunis_rescored\n  data_files: eunis/sentences/*/*/filters/rescored.parquet\n"
        "- config_name: filters_eunis_rerun\n  data_files: eunis/sentences/*/*/filters/rerun.parquet\n"
    )
    assert filters_configs(["worldcover/sentences/yes/lfm25/summary.json"]) == ""


def test_the_significant_effects_of_every_pool_are_listed_with_their_count() -> None:
    pool = PoolFilters(results(("model", "knn")), removed(), results(("knn", "knn_places"), p_holm=0.2))

    section = filters_section({"eunis/sentences/no/gemma4": pool})

    assert "Of the 36 level-1 macro F1 effects in 1 pool, 18 are significant" in section
    rows = [line for line in section.splitlines() if line.startswith("| `repeated` | EUNIS")]
    assert rows == [
        "| `repeated` | EUNIS, not relevant, Gemma 4 E4B-it | LLM | **+1.23** [+1.00, +1.50] |",
        "| `repeated` | EUNIS, not relevant, Gemma 4 E4B-it | kNN, rescored | **+1.23** [+1.00, +1.50] |",
    ]


def test_a_pool_without_significant_effects_lists_none() -> None:
    pool = PoolFilters(results(("model",), p_holm=0.3), removed(), None)

    section = filters_section({"eunis/sentences/yes/lfm25": pool})

    assert "Of the 9 level-1 macro F1 effects in 1 pool, 0 are significant" in section
    assert "| Filter | Pool | Eval | Effect |" not in section
