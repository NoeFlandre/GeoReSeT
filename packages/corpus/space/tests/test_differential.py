"""Differential tests: the optimised code against the code it replaced, on the same random inputs.

``pooled`` and ``pca_colours`` were rewritten for speed (#61): a sparse product instead of
``np.add.reduceat``, and the eigenvectors of the covariance instead of an SVD. The replaced versions are kept
here, as they were, as the reference the new ones must match.
"""

import numpy as np
import polars as pl
import pytest

from corpus_explorer.corpus import pca_colours, pooled

SEEDS = range(40)


def reference_pooled(rows: pl.DataFrame, reduced: np.ndarray) -> tuple[list[str], np.ndarray]:
    """``pooled`` before #61: a weighted sum per cell with ``np.add.reduceat``."""
    rows = rows.sort("cell", "at")
    groups = rows.group_by("cell", maintain_order=True).agg(n=pl.len(), texts=pl.col("embedded").sum())
    weights = rows["embedded"].to_numpy().astype(np.float32)[:, None]
    starts = np.concatenate([[0], np.cumsum(groups["n"].to_numpy())[:-1]]).astype(np.int64)
    sums = np.add.reduceat(reduced[rows["at"].to_numpy()].astype(np.float32) * weights, starts, axis=0)
    return groups["cell"].to_list(), sums / groups["texts"].to_numpy()[:, None]


def reference_pca_colours(means: np.ndarray) -> list[str]:
    """``pca_colours`` before #61: the axes from a full SVD of the centred rows."""
    centred = means - means.mean(axis=0)
    _, spread, axes = np.linalg.svd(centred, full_matrices=False)
    axes = axes[:3] * (spread[:3, None] > 1e-6 * spread[0])
    axes *= np.where(axes[np.arange(len(axes)), np.abs(axes).argmax(axis=1)] < 0, -1, 1)[:, None]
    scores = np.pad(centred @ axes.T, ((0, 0), (0, 3 - len(axes))))
    low, high = np.percentile(scores, [2, 98], axis=0)
    channels = np.clip((scores - low) / np.where(high > low, high - low, 1), 0, 1) * 255
    return [f"#{r:02x}{g:02x}{b:02x}" for r, g, b in channels.round().astype(int)]


def _rgb(colours: list[str]) -> np.ndarray:
    return np.array([[int(c[i : i + 2], 16) for i in (1, 3, 5)] for c in colours])


@pytest.mark.parametrize("seed", SEEDS)
def test_pooled_matches_the_reduceat_it_replaced(seed):
    rng = np.random.default_rng(seed)
    n, dims = int(rng.integers(1, 300)), int(rng.integers(1, 16))
    rows = pl.DataFrame(
        {
            "cell": rng.choice([f"c{i}" for i in range(int(rng.integers(1, 40)))], n),
            "at": rng.permutation(n),
            "embedded": rng.integers(1, 20, n),
        }
    )
    reduced = rng.normal(size=(n, dims)).astype(np.float16)
    cells, means = pooled(rows, reduced)
    expected_cells, expected = reference_pooled(rows, reduced)
    assert cells == expected_cells
    np.testing.assert_allclose(means, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("seed", SEEDS)
def test_pca_colours_match_the_svd_they_replaced(seed):
    rng = np.random.default_rng(seed)
    places, dims = int(rng.integers(2, 400)), int(rng.integers(1, 64))
    # Some axes with a lot of spread, some with little, some with none, as the places' means have.
    means = rng.normal(size=(places, dims)) * rng.choice([0.0, 0.01, 1.0, 5.0], dims)
    # The two methods give the same axes up to rounding: no channel moves by more than one step of 255.
    assert np.abs(_rgb(pca_colours(means)) - _rgb(reference_pca_colours(means))).max() <= 1
