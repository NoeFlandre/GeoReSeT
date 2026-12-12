"""Two groups of sentences scored on the cells both hold, at one class mix."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import polars as pl
import pytest

from georeset_corpus_assessment.balanced import (
    BALANCED,
    balanced_scores,
    mix_weights,
    read_balanced,
    write_balanced,
)

if TYPE_CHECKING:
    from pathlib import Path

    from georeset_corpus_assessment.legend import Legend


def test_both_groups_are_weighted_to_the_mix_of_the_two_together() -> None:
    first, second = mix_weights([["a", "a", "b"], ["a", "b", "b", "c"]])

    np.testing.assert_allclose(first, [0.75, 0.75, 1.5])
    np.testing.assert_allclose(second, [1.5, 0.75, 0.75, 0.0])
    # Each group now holds a and b in equal weight, and c, which one group lacks, weighs nothing.
    assert first[:2].sum() == first[2:].sum() == second[:1].sum() == second[1:3].sum()


def group(cells: list[str], gold: list[str], predicted: list[str]) -> pl.DataFrame:
    """Return answers of one text per cell, each with one true and one predicted class."""
    return pl.DataFrame(
        {"cell": cells, "gold_identifiers": [[g] for g in gold], "predicted": [[p] for p in predicted]}
    )


def test_each_group_is_scored_on_the_shared_cells_at_one_mix(legend: Legend) -> None:
    first = group(["c1", "c2", "c3"], ["URBAN", "MA2", "MA2"], ["URBAN", "URBAN", "MA2"])
    second = group(["c1", "c2", "c9"], ["MA2", "URBAN", "URBAN"], ["MA2", "URBAN", "URBAN"])

    one, two = (table.to_dicts()[0] for table in balanced_scores(first, second, legend))

    assert (one["cells"], one["sentences"], two["sentences"]) == (2, 2, 2)
    assert (one["sentences_weighted"], two["sentences_weighted"]) == (2, 2)
    assert one["micro_f1"] == pytest.approx(0.5)
    assert two["micro_f1"] == 1.0
    assert two["micro_f1_low"] <= two["micro_f1"] <= two["micro_f1_high"]
    assert one["baseline"] == two["baseline"] == "MA2"
    assert one["baseline_micro_f1"] == pytest.approx(0.5)


def test_the_scores_are_written_and_read_back(tmp_path: Path) -> None:
    scores = pl.DataFrame({"level": [1], "micro_f1": [0.5]})

    assert write_balanced(tmp_path, scores) == tmp_path / BALANCED
    assert read_balanced(tmp_path) is not None
    assert read_balanced(tmp_path / "missing") is None
