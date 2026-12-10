"""Differential tests: the optimised code against the code it replaced, on the same random inputs.

``Places.pool`` and ``_pca_colours`` were rewritten for speed (GeoReSeT-geotagged-photos#58): float32 matrices
pooled with NumPy instead of ``np.add.at`` over Python lists, and the eigenvectors of the covariance instead
of an SVD. The replaced versions are kept here, as they were, as the reference the new ones must match. The
colours are checked from three dimensions up: the caption vectors have 1,024.
"""

from collections.abc import Sequence

import numpy as np
import polars as pl
import pytest

from photos_explorer.corpus import MIN_CELL_PHOTOS, Places, _pca_colours

SEEDS = range(40)
PLATFORMS = ["flickr", "mapillary", "wikimedia", "inaturalist"]


def _unit(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)


def reference_places(rows: pl.DataFrame, platforms: Sequence[str]) -> dict[str, np.ndarray]:
    """``_places`` before the speed-up: the unit mean caption vector of each place, with ``np.add.at``."""
    if platforms:
        rows = rows.filter(pl.col("platform").is_in(list(platforms)))
    if rows.is_empty():
        return {}
    cells, place = np.unique(rows["cell"].to_numpy(), return_inverse=True)
    photos = rows["photos"].to_numpy()
    vectors = np.array(rows["vector"].to_list(), dtype=np.float64)
    sums = np.zeros((len(cells), vectors.shape[1]))
    np.add.at(sums, place, vectors * photos[:, None])
    totals = np.bincount(place, weights=photos, minlength=len(cells))
    kept = totals >= MIN_CELL_PHOTOS
    return dict(zip(cells[kept].tolist(), _unit(sums[kept]).astype(np.float32), strict=True))


def reference_pca_colours(means: np.ndarray) -> list[str]:
    """``_pca_colours`` before the speed-up: the axes from a full SVD of the centred rows."""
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


def _rows(rng: np.random.Generator) -> pl.DataFrame:
    """One row per (cell, platform) with photos and the mean of their unit caption vectors."""
    cells = [f"c{i}" for i in range(int(rng.integers(1, 40)))]
    pairs = sorted(
        {(str(c), str(p)) for c, p in zip(rng.choice(cells, 80), rng.choice(PLATFORMS, 80), strict=True)}
    )
    dims = int(rng.integers(1, 16))
    return pl.DataFrame(
        {
            "cell": [c for c, _ in pairs],
            "platform": [p for _, p in pairs],
            "photos": rng.integers(1, 8, len(pairs)),
            "vector": rng.normal(size=(len(pairs), dims)).astype(np.float32).tolist(),
        },
        schema_overrides={"vector": pl.List(pl.Float32)},
    )


@pytest.mark.parametrize("seed", SEEDS)
def test_pool_matches_the_add_at_it_replaced(seed):
    rng = np.random.default_rng(seed)
    rows = _rows(rng)
    platforms = tuple(sorted(rng.choice(PLATFORMS, int(rng.integers(0, 3)), replace=False).tolist()))
    cells, vectors = Places(rows).pool(platforms)
    expected = reference_places(rows, platforms)
    assert cells.tolist() == sorted(expected)
    if expected:
        np.testing.assert_allclose(vectors, np.array([expected[c] for c in cells.tolist()]), atol=1e-5)


@pytest.mark.parametrize("seed", SEEDS)
def test_pca_colours_match_the_svd_they_replaced(seed):
    rng = np.random.default_rng(seed)
    places, dims = int(rng.integers(2, 400)), int(rng.integers(3, 64))
    # Some axes with a lot of spread, some with little, some with none, as the places' means have.
    means = rng.normal(size=(places, dims)) * rng.choice([0.0, 0.01, 1.0, 5.0], dims)
    # The two methods give the same axes up to rounding: no channel moves by more than one step of 255.
    assert np.abs(_rgb(_pca_colours(means)) - _rgb(reference_pca_colours(means))).max() <= 1
