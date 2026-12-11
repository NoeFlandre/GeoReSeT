"""E0 step 4: the feature sets the probes read, each fitted on the training places only.

A run's places are those of ``places.parquet`` that have an AlphaEarth vector (step 2) and a text
vector under the run's relevance definition (step 3), in sample order (``run_table``). Steps 2 and 3
leave their vectors in the run root:

- ``aef_2021/part-*.parquet`` (``AEF_DIR``, ``AEF_PARTS``): ``AEF_COLUMNS``, ``aef`` the 64-d unit
  vector of the place's pixels;
- ``text_<definition>.parquet`` (``text_file``), one per ``DEFINITIONS``: ``TEXT_COLUMNS``, ``text``
  the 1024-d unit mean of its relevant sentences' vectors.

A feature set (``FEATURE_SETS``) stacks blocks:

- ``loc``: the real spherical harmonics of the place's latitude and longitude up to degree
  ``DEGREE`` (121 columns), with no learning;
- ``aef`` (64) and ``text`` (1024): the vectors as they are;
- ``text64``: ``text`` projected on its first ``TEXT64_DIMS`` principal components, fitted on train,
  a control of dimension against ``aef``;
- ``tag``: one-hot ``osm_tag``, the ``TAGS`` most frequent tags of train (ties by name); any other tag
  is all zeros.

Each block is z-scored with the mean and spread of the training rows, then divided by the square root
of its width, so that every block weighs alike in a combination. Nothing is fitted on the validation
or test rows: changing them leaves the training rows' features unchanged.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import polars as pl
from scipy.special import sph_harm_y
from sklearn.decomposition import PCA

from georeset_corpus_assessment.alphaearth import aef as aef_step
from georeset_corpus_assessment.alphaearth import text as text_step

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray

# Step 2's files (one part per UTM zone) and step 3's (one per relevance definition).
AEF_YEAR = aef_step.YEAR
AEF_DIR = aef_step.FOLDER
AEF_PARTS = "part-*.parquet"
AEF = "aef"
AEF_DIMS = aef_step.BANDS
AEF_COLUMNS = aef_step.COLUMNS
DEFINITIONS = text_step.DEFINITIONS
TEXT = "text"
TEXT_DIMS = text_step.DIMENSIONS
TEXT_COLUMNS = text_step.COLUMNS
text_file = text_step.text_file

LOC, TEXT64, TAG = "loc", "text64", "tag"
DEGREE = 10
TEXT64_DIMS = 64
TAGS = 100
FEATURE_SETS: dict[str, tuple[str, ...]] = {
    LOC: (LOC,),
    AEF: (AEF,),
    TEXT: (TEXT,),
    TEXT64: (TEXT64,),
    "aef+text": (AEF, TEXT),
    "aef+text64": (AEF, TEXT64),
    "aef+loc": (AEF, LOC),
    TAG: (TAG,),
    "aef+tag": (AEF, TAG),
}


def read_aef(root: Path) -> pl.DataFrame:
    """Return the AlphaEarth vector of each place step 2 kept, with its pixel count and coherence."""
    aef = pl.read_parquet(root / AEF_DIR / AEF_PARTS, columns=list(AEF_COLUMNS))
    return aef.select("polygon_id", AEF, "n_pixels", "coherence")


def read_text(root: Path, definition: str) -> pl.DataFrame:
    """Return the text vector of each place with a relevant sentence under ``definition``."""
    text = pl.read_parquet(root / text_file(definition), columns=list(TEXT_COLUMNS))
    return text.select("polygon_id", TEXT, "n_sentences")


def run_table(places: pl.DataFrame, aef: pl.DataFrame, text: pl.DataFrame) -> pl.DataFrame:
    """Return the places with both vectors, in sample order, so that every feature set reads the same."""
    return places.join(aef, on="polygon_id", how="inner", maintain_order="left").join(
        text, on="polygon_id", how="inner", maintain_order="left"
    )


def spherical_harmonics(lat: NDArray[np.float64], lon: NDArray[np.float64], degree: int = DEGREE) -> NDArray:
    """Return the real orthonormal spherical harmonics of the points, (points, (degree + 1)²).

    Columns go by degree, then order from ``-l`` to ``l``. They are finite everywhere, the poles
    included, and depend on nothing but the point.
    """
    polar = np.radians(90.0 - np.asarray(lat, dtype=np.float64))
    azimuth = np.radians(np.asarray(lon, dtype=np.float64))
    columns = [
        _real(level, order, polar, azimuth)
        for level in range(degree + 1)
        for order in range(-level, level + 1)
    ]
    return np.stack(columns, axis=1)


def _real(level: int, order: int, polar: NDArray, azimuth: NDArray) -> NDArray:
    complex_value = sph_harm_y(level, abs(order), polar, azimuth)
    if order == 0:
        return complex_value.real
    sign = np.sqrt(2) * (-1) ** order
    return sign * (complex_value.real if order > 0 else complex_value.imag)


class Features:
    """The feature sets of one run table's rows, each block fitted on the ``train`` rows only.

    A block (harmonics, PCA, one-hot, z-scoring) is built the first time a feature set reads it, then
    reused by every other set of the same rows: a split builds each block once.
    """

    def __init__(self, table: pl.DataFrame, train: NDArray[np.bool_]) -> None:
        self._table = table
        self._train = train
        self._blocks: dict[str, NDArray] = {}

    def __call__(self, feature_set: str) -> NDArray[np.float32]:
        """Return the features of every row under ``feature_set``, its blocks side by side."""
        return np.hstack([self._block(block) for block in FEATURE_SETS[feature_set]]).astype(np.float32)

    def _block(self, block: str) -> NDArray:
        if block not in self._blocks:
            self._blocks[block] = _standardise(_block(self._table, block, self._train), self._train)
        return self._blocks[block]


def _block(table: pl.DataFrame, block: str, train: NDArray[np.bool_]) -> NDArray:
    if block == LOC:
        return spherical_harmonics(table["lat"].to_numpy(), table["lon"].to_numpy())
    if block == TEXT64:
        return _principal(_vectors(table, TEXT, TEXT_DIMS), train, TEXT64_DIMS)
    if block == TAG:
        return _one_hot(table["osm_tag"], train, TAGS)
    return _vectors(table, block, {AEF: AEF_DIMS, TEXT: TEXT_DIMS}[block])


def _vectors(table: pl.DataFrame, column: str, width: int) -> NDArray:
    """Return a column of vectors of ``width`` (a list or an array column) as a matrix."""
    return table[column].cast(pl.Array(pl.Float32, width)).to_numpy().astype(np.float64)


def _principal(values: NDArray, train: NDArray[np.bool_], dims: int) -> NDArray:
    """Project on the first ``dims`` principal components of the training rows.

    The eigendecomposition of the covariance (width²) is about 7 times faster than a full SVD of the
    training rows, for the same projection to 1e-10 (#191).
    """
    pca = PCA(n_components=dims, svd_solver="covariance_eigh").fit(values[train])
    return pca.transform(values)


def _one_hot(tags: pl.Series, train: NDArray[np.bool_], top: int) -> NDArray:
    """One column per tag among the ``top`` most frequent of train (ties by name)."""
    counts = tags.filter(pl.Series(train)).drop_nulls().value_counts(name="count")
    kept = counts.sort(["count", tags.name], descending=[True, False]).head(top)[tags.name].to_numpy()
    return (tags.to_numpy()[:, None] == kept[None, :]).astype(np.float64)


def _standardise(block: NDArray, train: NDArray[np.bool_]) -> NDArray:
    """Z-score on the training rows (a constant column stays at zero), then divide by sqrt(width)."""
    mean = block[train].mean(axis=0)
    spread = block[train].std(axis=0)
    spread[spread == 0] = 1.0
    return (block - mean) / spread / np.sqrt(block.shape[1])
