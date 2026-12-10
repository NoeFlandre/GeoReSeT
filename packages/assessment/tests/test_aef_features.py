"""E0 step 4: the feature sets the probes read, built on the training places only."""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from sklearn.decomposition import PCA

from georeset_corpus_assessment.alphaearth import features as features_module
from georeset_corpus_assessment.alphaearth.features import (
    AEF,
    AEF_COLUMNS,
    AEF_DIMS,
    AEF_DIR,
    DEFINITIONS,
    DEGREE,
    FEATURE_SETS,
    TAGS,
    TEXT,
    TEXT64_DIMS,
    TEXT_COLUMNS,
    TEXT_DIMS,
    Features,
    read_aef,
    read_text,
    run_table,
    spherical_harmonics,
    text_file,
)
from georeset_corpus_assessment.alphaearth.places import COLUMNS, TEST, TRAIN, VALIDATION, split_column

CLASSES = ("A", "B", "C")
LOC_DIMS = (DEGREE + 1) ** 2
TAG_OF = {"A": "landuse=forest", "B": "natural=water", "C": "landuse=farmland"}


def _gold(index: int) -> list[str]:
    """Every place has one class by turn; one in seven has A and B."""
    if index % 7 == 0:
        return ["A", "B"]
    return [CLASSES[index % 3]]


def _split(index: int, shift: int) -> str:
    position = (index + shift) % 10
    if position < 2:
        return TEST
    return VALIDATION if position == 2 else TRAIN


def _vectors(golds: list[list[str]], dims: int, seed: int) -> np.ndarray:
    """Unit vectors along each place's classes' directions, with a little noise: separable by class."""
    rng = np.random.default_rng(seed)
    directions = rng.normal(size=(len(CLASSES), dims))
    hot = np.array([[name in gold for name in CLASSES] for gold in golds], dtype=float)
    vectors = hot @ directions + rng.normal(scale=0.02, size=(len(golds), dims))
    return (vectors / np.linalg.norm(vectors, axis=1, keepdims=True)).astype(np.float32)


def places_table(size: int = 150) -> pl.DataFrame:
    golds = [_gold(index) for index in range(size)]
    rng = np.random.default_rng(1)
    return pl.DataFrame(
        {
            "polygon_id": [f"p{index}" for index in range(size)],
            "lat": rng.uniform(35, 70, size),
            "lon": rng.uniform(-10, 30, size),
            "area_m2": rng.uniform(1e3, 1e6, size),
            "osm_tag": [TAG_OF[gold[0]] for gold in golds],
            "cell": [f"c{index % 9}" for index in range(size)],
            "parent": [f"r{index % 4}" for index in range(size)],
            **{split_column(seed): [_split(index, seed) for index in range(size)] for seed in (42, 43, 44)},
            "gold_l1": golds,
        }
    ).select(COLUMNS)


def aef_table(places: pl.DataFrame) -> pl.DataFrame:
    golds = places["gold_l1"].to_list()
    return pl.DataFrame(
        {
            "polygon_id": places["polygon_id"],
            "aef": pl.Series(_vectors(golds, AEF_DIMS, 2).tolist(), dtype=pl.List(pl.Float32)),
            "n_pixels": [10 + index for index in range(places.height)],
            "method": ["mean"] * places.height,
            "coherence": [0.9] * places.height,
            "nodata_share": [0.0] * places.height,
        }
    ).select(AEF_COLUMNS)


def text_table(places: pl.DataFrame) -> pl.DataFrame:
    golds = places["gold_l1"].to_list()
    return pl.DataFrame(
        {
            "polygon_id": places["polygon_id"],
            "text": pl.Series(_vectors(golds, TEXT_DIMS, 3).tolist(), dtype=pl.List(pl.Float32)),
            "n_sentences": [1 + index % 5 for index in range(places.height)],
            "n_original": [1] * places.height,
            "n_translated": [index % 5 for index in range(places.height)],
        }
    ).select(TEXT_COLUMNS)


def write_inputs(root: Path, places: pl.DataFrame, definitions: tuple[str, ...] = DEFINITIONS) -> None:
    """Write the files of steps 2 and 3: AEF parts by zone (and a count file), a text file per definition."""
    aef = aef_table(places)
    (root / AEF_DIR).mkdir(parents=True)
    (root / AEF_DIR / "part-31.json").write_text("{}", encoding="utf-8")
    aef.head(places.height // 2).write_parquet(root / AEF_DIR / "part-31.parquet")
    aef.tail(places.height - places.height // 2).write_parquet(root / AEF_DIR / "part-32.parquet")
    for definition in definitions:
        text_table(places).write_parquet(root / text_file(definition))


def joined(size: int = 150) -> pl.DataFrame:
    places = places_table(size)
    return run_table(places, aef_table(places), text_table(places))


def _train(table: pl.DataFrame, seed: int = 42) -> np.ndarray:
    return (table[split_column(seed)] == TRAIN).to_numpy()


def test_spherical_harmonics_have_121_columns_finite_at_the_poles() -> None:
    lat = np.array([90.0, -90.0, 0.0, 45.5])
    lon = np.array([0.0, 180.0, -179.9, 7.2])
    values = spherical_harmonics(lat, lon)
    assert values.shape == (4, LOC_DIMS) == (4, 121)
    assert np.isfinite(values).all()
    # Degree 0 is the constant 1 / (2 sqrt(pi)) everywhere.
    assert np.allclose(values[:, 0], 1 / (2 * np.sqrt(np.pi)))
    assert np.array_equal(values, spherical_harmonics(lat, lon))


def test_spherical_harmonics_tell_places_apart_and_are_orthonormal() -> None:
    # On a fine grid of the sphere weighted by area, the real harmonics are orthonormal.
    lat = np.linspace(-89.75, 89.75, 360)
    lon = np.linspace(-179.5, 179.5, 360)
    grid_lat, grid_lon = np.meshgrid(lat, lon, indexing="ij")
    values = spherical_harmonics(grid_lat.ravel(), grid_lon.ravel(), degree=3)
    weights = np.cos(np.radians(grid_lat.ravel())) * np.radians(0.5) * np.radians(1.0)
    gram = (values * weights[:, None]).T @ values
    assert values.shape[1] == 16
    assert np.allclose(gram, np.eye(16), atol=1e-2)


def test_the_run_table_keeps_the_places_with_both_vectors_in_sample_order() -> None:
    places = places_table(20)
    aef = aef_table(places).filter(pl.col("polygon_id") != "p3").reverse()
    text = text_table(places).filter(pl.col("polygon_id") != "p5")
    table = run_table(places, aef, text)
    assert table["polygon_id"].to_list() == [f"p{index}" for index in range(20) if index not in {3, 5}]
    assert set(table.columns) >= {*COLUMNS, AEF, "n_pixels", "coherence", TEXT, "n_sentences"}
    assert table.filter(pl.col("polygon_id") == "p7")["n_pixels"].item() == 17


def test_the_inputs_are_read_from_the_steps_files(tmp_path: Path) -> None:
    places = places_table(10)
    write_inputs(tmp_path, places, ("lfm25",))
    aef = read_aef(tmp_path)
    assert sorted(aef["polygon_id"].to_list()) == sorted(places["polygon_id"].to_list())
    assert aef.columns == ["polygon_id", AEF, "n_pixels", "coherence"]
    text = read_text(tmp_path, "lfm25")
    assert text.columns == ["polygon_id", TEXT, "n_sentences"]
    assert text_file("both") == "text_both.parquet"


@pytest.mark.parametrize(
    ("feature_set", "dims"),
    [
        ("loc", LOC_DIMS),
        ("aef", AEF_DIMS),
        ("text", TEXT_DIMS),
        ("text64", TEXT64_DIMS),
        ("aef+text", AEF_DIMS + TEXT_DIMS),
        ("aef+text64", AEF_DIMS + TEXT64_DIMS),
        ("aef+loc", AEF_DIMS + LOC_DIMS),
        ("tag", 3),
        ("aef+tag", AEF_DIMS + 3),
    ],
)
def test_each_feature_set_stacks_its_blocks(feature_set: str, dims: int) -> None:
    table = joined()
    values = Features(table, _train(table))(feature_set)
    assert values.shape == (table.height, dims)
    assert values.dtype == np.float32
    assert np.isfinite(values).all()


def test_every_feature_set_of_the_issue_is_defined() -> None:
    assert list(FEATURE_SETS) == [
        "loc",
        "aef",
        "text",
        "text64",
        "aef+text",
        "aef+text64",
        "aef+loc",
        "tag",
        "aef+tag",
    ]


def test_each_block_is_z_scored_on_train_and_divided_by_the_root_of_its_dims() -> None:
    table = joined()
    train = _train(table)
    values = Features(table, train)("aef+text64")
    aef, text = values[:, :AEF_DIMS], values[:, AEF_DIMS:]
    for block, dims in ((aef, AEF_DIMS), (text, TEXT64_DIMS)):
        assert np.allclose(block[train].mean(axis=0), 0, atol=1e-5)
        assert np.allclose(block[train].std(axis=0), 1 / np.sqrt(dims), atol=1e-4)


@pytest.mark.parametrize("feature_set", list(FEATURE_SETS))
def test_scalers_pca_and_tags_are_fit_on_train_only(feature_set: str) -> None:
    table = joined()
    train = _train(table)
    before = Features(table, train)(feature_set)
    # Change every place outside train: vectors, coordinates and tags.
    outside = pl.Series(~train)
    changed = table.with_columns(
        pl.when(outside).then(pl.col(AEF).list.reverse()).otherwise(pl.col(AEF)).alias(AEF),
        pl.when(outside).then(pl.col(TEXT).list.reverse()).otherwise(pl.col(TEXT)).alias(TEXT),
        pl.when(outside).then(-pl.col("lat")).otherwise(pl.col("lat")).alias("lat"),
        pl.when(outside).then(pl.lit("amenity=other")).otherwise(pl.col("osm_tag")).alias("osm_tag"),
    )
    after = Features(changed, train)(feature_set)
    assert np.array_equal(before[train], after[train])
    assert np.array_equal(Features(changed, train)(feature_set), after)


def test_tags_keep_the_most_frequent_of_train_and_zero_the_others() -> None:
    table = joined()
    train = _train(table)
    assert TAGS == 100
    # Every training place has a tag of its own, past the TAGS limit: the first TAGS by name are kept.
    names = [f"tag={index:03d}" if keep else "never=seen" for index, keep in enumerate(train)]
    tagged = table.with_columns(pl.Series("osm_tag", names))
    values = Features(tagged, train)("tag")
    assert values.shape[1] == TAGS
    unseen = values[~train]
    assert np.array_equal(unseen, np.broadcast_to(unseen[0], unseen.shape))
    assert sum(train) > TAGS


def test_a_split_builds_each_block_once_whatever_sets_it_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    """Harmonics and the PCA are the costly blocks: every feature set of a split reuses them (#191)."""
    calls = {"loc": 0, "pca": 0}
    harmonics, principal = features_module.spherical_harmonics, features_module._principal

    def count(name: str, function: Callable[..., np.ndarray]) -> Callable[..., np.ndarray]:
        def counted(*args: object) -> np.ndarray:
            calls[name] += 1
            return function(*args)

        return counted

    monkeypatch.setattr(features_module, "spherical_harmonics", count("loc", harmonics))
    monkeypatch.setattr(features_module, "_principal", count("pca", principal))
    table = joined()
    built = Features(table, _train(table))
    for feature_set in FEATURE_SETS:
        built(feature_set)
    assert calls == {"loc": 1, "pca": 1}


def test_the_text_projection_matches_the_full_svd() -> None:
    rng = np.random.default_rng(0)
    values = rng.standard_normal((300, 128))
    train = np.arange(300) < 200
    full = PCA(n_components=TEXT64_DIMS, svd_solver="full").fit(values[train]).transform(values)
    assert np.allclose(features_module._principal(values, train, TEXT64_DIMS), full, atol=1e-8)
