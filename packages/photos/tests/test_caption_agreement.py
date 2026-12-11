import json

import numpy as np
import polars as pl
import pytest
from tables import caption_embeddings

from georeset_photos import caption_agreement, card, layout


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


def test_extremes_are_the_most_then_the_least_similar_photos():
    scores = _scores(["p"] * 5, [0.5, 0.9, 0.1, 0.7, 0.3])
    picks = caption_agreement.extremes(scores, 2)
    assert picks.select("end", "caption_similarity").rows() == [
        ("most", pytest.approx(0.9)),
        ("most", pytest.approx(0.7)),
        ("least", pytest.approx(0.1)),
        ("least", pytest.approx(0.3)),
    ]


def test_opening_cuts_a_long_caption_at_a_word_and_drops_the_trailing_comma():
    start = "This is a real-world photograph depicting a scene dominated by broadleaved trees"
    text = f"{start} in the foreground center, with vegetation"
    assert caption_agreement.opening(text) == f"{start} in the foreground center …"
    assert caption_agreement.opening("A short one.") == "A short one."


def test_calls_photo_reads_only_the_opening_of_the_caption():
    captions = pl.DataFrame({"caption": ["A Photograph of a lake", "A chart. " + "x" * 200 + " photo"]})
    assert captions.select(caption_agreement.calls_photo()).to_series().to_list() == [True, False]


def test_medium_counts_the_captions_gemma_does_not_call_a_photograph():
    scores = _scores(["p"] * 4, [0.3, 0.5, 0.9, 0.95])
    medium = pl.DataFrame(
        {
            "platform": ["p"] * 4,
            "photo_id": ["0", "1", "2", "3"],
            "gemma_photo": [False, True, False, True],
            "lfm_photo": [True, True, False, True],
        }
    )
    assert caption_agreement.medium(scores, medium) == {
        "gemma_not_photo": 2,
        "lfm_photo_share": pytest.approx(0.5),
        "low": 2,
        "low_not_photo_share": pytest.approx(0.5),
        "not_photo_low_share": pytest.approx(0.5),
    }


def test_summary_round_trips_through_json_into_the_card_placeholders(tmp_path):
    scores = _scores(["flickr", "flickr", "mapillary"], [0.8, 0.9, 0.7], [0.6, 0.7, 0.65])
    captions = pl.DataFrame(
        {
            "platform": ["flickr", "flickr", "mapillary"],
            "photo_id": ["0", "1", "2"],
            "gemma": ["Gemma says one", "Gemma says two", "Gemma says three"],
            "lfm": ["LFM says one", "LFM says two", "LFM says three"],
            "gemma_photo": [True, True, False],
            "lfm_photo": [True, True, True],
        }
    )
    path = tmp_path / "caption_agreement.json"
    caption_agreement.write_summary(caption_agreement.summary(scores, captions, n=1), path)
    placeholders = card.agreement_placeholders(json.loads(path.read_text()))
    assert placeholders["agreement_photos"] == "3"
    assert placeholders["agreement_mean"] == "0.800"
    assert placeholders["agreement_random_mean"] == "0.650"
    assert "| flickr | 2 | 0.850 | 0.850 |" in placeholders["agreement_table"]
    assert (
        "| most | flickr | `1` | 0.900 | Gemma says two | LFM says two |"
        in placeholders["agreement_extremes"]
    )
    assert "| least | mapillary | `2` | 0.700 |" in placeholders["agreement_extremes"]
    assert placeholders["agreement_gemma_not_photo"] == "1"
    assert placeholders["agreement_lfm_photo_share"] == "100%"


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


def _captions(root, model: str, rows: list[tuple[str, str]]) -> None:
    folder = root / model / "flickr"
    folder.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        {
            "platform": ["flickr"] * len(rows),
            "photo_id": [p for p, _ in rows],
            "caption": [c for _, c in rows],
        }
    ).write_parquet(folder / "shards-00000-00000.parquet")


def test_read_captions_flags_every_caption_and_keeps_the_text_of_the_picks_only(tmp_path):
    _captions(tmp_path, layout.GEMMA, [("a", "A photo of a lake"), ("b", "A chart of rain")])
    _captions(tmp_path, layout.LFM, [("a", "A photograph"), ("b", "A real-world photo")])
    picks = pl.DataFrame({"platform": ["flickr"], "photo_id": ["b"]})
    found = caption_agreement.read_captions(tmp_path, picks).sort("photo_id")
    assert found.rows() == [
        ("flickr", "a", True, None, True, None),
        ("flickr", "b", False, "A chart of rain", True, "A real-world photo"),
    ]
