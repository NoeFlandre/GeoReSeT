"""Commits name every file under its variant folder, and clear the old root files."""

import json
from pathlib import Path

import h3
import polars as pl

from georeset_corpus_assessment.publish import (
    HERO,
    comparison_operations,
    legacy_deletions,
    operations,
    photo_folder,
    redraw_operations,
)

LAND = [[(0.0, 40.0), (15.0, 40.0), (15.0, 50.0), (0.0, 40.0)]]


def test_operations_put_every_upload_under_the_variant_folder(tmp_path: Path) -> None:
    out = tmp_path / "final"
    out.mkdir()
    (out / "predictions.parquet").write_bytes(b"x")
    (out / "metrics.parquet").write_bytes(b"m")
    (out / "README.md").write_text("card", encoding="utf-8")
    (out / "breakdown").mkdir()
    (out / "breakdown" / "by_source.parquet").write_bytes(b"s")
    (out / "breakdown" / "gold_labels.parquet").write_bytes(b"g")
    knn = tmp_path / "knn"
    knn.mkdir()
    (knn / "metrics.parquet").write_bytes(b"k")

    paths = sorted(op.path_in_repo for op in operations(out, [knn], prefix="eunis/sentences/no/lfm/"))

    assert paths == [
        "eunis/sentences/no/lfm/README.md",
        "eunis/sentences/no/lfm/breakdown/by_source.parquet",
        "eunis/sentences/no/lfm/breakdown/gold_labels.parquet",
        "eunis/sentences/no/lfm/knn/metrics.parquet",
        "eunis/sentences/no/lfm/metrics.parquet",
        "eunis/sentences/no/lfm/predictions.parquet",
    ]


def test_legacy_deletions_clear_the_root_except_the_card_and_its_image() -> None:
    paths = [
        "README.md",
        ".gitattributes",
        "metrics.parquet",
        "data/item-00000.parquet",
        "assets/worldmap.png",
        HERO,
        "eunis/sentences/yes/lfm/README.md",
    ]

    deleted = sorted(op.path_in_repo for op in legacy_deletions(paths))

    assert deleted == [
        "assets/worldmap.png",
        "data/item-00000.parquet",
        "metrics.parquet",
    ]


def test_comparison_operations_write_the_root_readme_and_its_image() -> None:
    card, hero = comparison_operations("# card")
    assert (card.path_in_repo, card.path_or_fileobj) == ("README.md", b"# card")
    assert hero.path_in_repo == HERO
    assert isinstance(hero.path_or_fileobj, bytes)
    assert hero.path_or_fileobj.startswith(b"\x89PNG\r\n")


def _published_folder(snapshot: Path, name: str, unit: str) -> Path:
    folder = snapshot / name
    folder.mkdir(parents=True)
    (folder / "summary.json").write_text(json.dumps({"unit": unit}), encoding="utf-8")
    cell = h3.latlng_to_cell(48.85, 2.35, 5)
    rows = {"cell": [cell], "lon": [2.35], "lat": [48.85], "text": ["x"]}
    pl.DataFrame(rows).write_parquet(folder / "predictions.parquet")
    return folder


def test_redraw_operations_redraw_every_published_map(tmp_path: Path) -> None:
    from shapely.geometry import box  # noqa: PLC0415

    snapshot = tmp_path / "snapshot"
    _published_folder(snapshot, "eunis/photos/lfm", "photo")
    knn = _published_folder(snapshot, "worldcover/sentences/yes/lfm", "sentence") / "knn"
    knn.mkdir()
    paris = h3.latlng_to_cell(48.85, 2.35, 2)
    pl.DataFrame({"parent": [paris], "test": [True]}).write_parquet(knn / "regions.parquet")
    (snapshot / "README.md").write_text("root card", encoding="utf-8")

    shapes = {"worldcover/sentences/yes/lfm": [box(2.3, 48.8, 2.4, 48.9)]}
    ops = redraw_operations(snapshot, LAND, shapes)

    assert [op.path_in_repo for op in ops] == [
        "eunis/photos/lfm/assets/worldmap.png",
        "worldcover/sentences/yes/lfm/assets/worldmap.png",
        "worldcover/sentences/yes/lfm/assets/polygons.png",
        "worldcover/sentences/yes/lfm/assets/knn_split.png",
    ]
    assert all(Path(str(op.path_or_fileobj)).stat().st_size > 0 for op in ops)


def test_photo_folder_is_under_eunis_or_worldcover() -> None:
    assert photo_folder("gemma", "eunis") == "eunis/photos/gemma"
    assert photo_folder("lfm", "worldcover") == "worldcover/photos/lfm"
