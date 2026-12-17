import json

import numpy as np
import polars as pl
import pytest
from tables import caption_embeddings

from pampa_photos import caption_agreement, card, layout


def _write(root, model: str, platform: str, name: str, frame: pl.DataFrame) -> None:
    folder = root / "caption_embeddings" / model / platform
    folder.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(folder / name)


def _scores(platform: list[str], cosine: list[float], random_pair: list[float] | None = None) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "platform": platform,
            "photo_id": [str(i) for i in range(len(platform))],
            "caption_similarity": cosine,
            "random_pair": random_pair if random_pair is not None else cosine,
        },
        schema=caption_agreement.SCHEMA,
    )


def test_pair_scores_each_photo_against_its_own_and_a_random_other_caption():
    gemma = caption_embeddings([("a", [1.0, 0.0]), ("b", [0.0, 1.0])])
    lfm = caption_embeddings([("a", [1.0, 0.0]), ("b", [0.0, 1.0])])
    found = caption_agreement.pair(gemma, lfm, np.random.default_rng(0))
    assert found.schema == caption_agreement.SCHEMA
    assert found["caption_similarity"].to_list() == pytest.approx([1.0, 1.0], abs=1e-3)
    # Two photos: a permutation either keeps both (cosine 1) or swaps them (cosine 0), per photo alike.
    assert set(found["random_pair"].round(3).to_list()) <= {0.0, 1.0}


def test_pair_draws_the_same_random_pairs_for_the_same_seed():
    rows = [(str(i), [float(i), 1.0]) for i in range(50)]
    gemma, lfm = caption_embeddings(rows), caption_embeddings(rows[::-1])
    first = caption_agreement.pair(gemma, lfm, np.random.default_rng(0))
    second = caption_agreement.pair(gemma, lfm, np.random.default_rng(0))
    assert first.equals(second)
    assert first["photo_id"].to_list() == [str(i) for i in range(50)]  # the Gemma file's order


def test_measure_reads_every_platform_and_skips_photos_without_both_captions(tmp_path):
    _write(
        tmp_path,
        layout.GEMMA,
        "flickr",
        "shards-00000-00001.parquet",
        caption_embeddings([("a", [1.0, 0.0])]),
    )
    _write(
        tmp_path, layout.LFM, "flickr", "shards-00000-00001.parquet", caption_embeddings([("a", [1.0, 0.0])])
    )
    wiki = [("w", [0.0, 1.0]), ("only-gemma", [1.0, 0.0])]
    _write(
        tmp_path,
        layout.GEMMA,
        "wikimedia",
        "shards-00000-00000.parquet",
        caption_embeddings(wiki, "wikimedia"),
    )
    _write(
        tmp_path,
        layout.LFM,
        "wikimedia",
        "shards-00000-00000.parquet",
        caption_embeddings(wiki[:1], "wikimedia"),
    )
    found = caption_agreement.measure(tmp_path / "caption_embeddings")
    assert found.select("platform", "photo_id").rows() == [("flickr", "a"), ("wikimedia", "w")]
    assert found["random_pair"].to_list() == pytest.approx([1.0, 1.0], abs=1e-3)


def test_measure_is_empty_without_files(tmp_path):
    found = caption_agreement.measure(tmp_path / "caption_embeddings")
    assert found.is_empty()
    assert found.schema == caption_agreement.SCHEMA


def test_by_platform_sorts_platforms_by_their_mean_similarity():
    scores = _scores(["a", "a", "b"], [0.5, 0.7, 0.9], [0.1, 0.3, 0.2])
    table = caption_agreement.by_platform(scores)
    assert table["platform"].to_list() == ["b", "a"]
    row = table.row(1, named=True)
    assert row["photos"] == 2
    assert row["mean"] == pytest.approx(0.6)
    assert row["median"] == pytest.approx(0.6)
    assert row["random_pair_mean"] == pytest.approx(0.2)


def test_summary_round_trips_through_json_into_the_card_placeholders(tmp_path):
    scores = _scores(["flickr", "flickr", "mapillary"], [0.8, 0.9, 0.7], [0.6, 0.7, 0.65])
    path = tmp_path / "caption_agreement.json"
    caption_agreement.write_summary(caption_agreement.summary(scores), path)
    placeholders = card.agreement_placeholders(json.loads(path.read_text()))
    assert placeholders["agreement_photos"] == "3"
    assert placeholders["agreement_mean"] == "0.800"
    assert placeholders["agreement_random_mean"] == "0.650"
    assert "| flickr | 0.850 | 0.850 |" in placeholders["agreement_table"]


def test_histogram_and_map_are_written(tmp_path):
    scores = _scores(["p"] * 20, list(np.linspace(0.4, 1.0, 20)), list(np.linspace(0.5, 0.8, 20)))
    histogram = caption_agreement.histogram(scores, tmp_path / "histogram.png")
    points = pl.DataFrame(
        {
            "platform": ["p"] * 20,
            "photo_id": [str(i) for i in range(20)],
            "lat": [48.8] * 10 + [-33.9] * 10,
            "lon": [2.3] * 10 + [18.4] * 10,
        }
    )
    world = caption_agreement.similarity_map(scores, points, tmp_path / "map.png")
    assert histogram.stat().st_size > 0
    assert world.stat().st_size > 0


def test_histogram_is_a_wide_short_chart_on_white(tmp_path, monkeypatch):
    """The chart goes in a page column of the preprint: wide, at most 4 in tall, on the white of the page."""
    saved = []
    monkeypatch.setattr(caption_agreement.worldmap, "save", lambda fig, path: saved.append(fig) or path)
    scores = _scores(["p"] * 20, list(np.linspace(0.4, 1.0, 20)), list(np.linspace(0.5, 0.8, 20)))
    caption_agreement.histogram(scores, tmp_path / "histogram.png")
    width, height = saved[0].get_size_inches()
    assert height <= 4 < width
    assert saved[0].get_facecolor()[:3] == (1.0, 1.0, 1.0)


def test_cell_means_keep_only_cells_with_enough_photos():
    scores = _scores(["p"] * 3, [0.2, 0.4, 0.9])
    points = pl.DataFrame(
        {
            "platform": ["p"] * 3,
            "photo_id": ["0", "1", "2"],
            "lat": [10.0, 10.0, -40.0],
            "lon": [5.0, 5.0, 60.0],
        }
    )
    cells = caption_agreement.cell_means(scores, points, min_photos=2)
    assert cells.height == 1
    assert cells["mean"].to_list() == pytest.approx([0.3])
