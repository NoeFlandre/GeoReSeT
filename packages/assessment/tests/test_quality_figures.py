from pathlib import Path

import polars as pl

from georeset_corpus_assessment.quality_figures import (
    FIGURES,
    TOP_LANGUAGES,
    captions_length,
    captions_lexical_diversity,
    corpus_language_confidence,
    corpus_length,
    render_figures,
)

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
SCHEMA = ["dataset", "dimension", "group", "metric", "n", "median", "q25", "q75"]


def _rows(
    dataset: str, dimension: str, metric: str, medians: dict[str, float]
) -> list[tuple[str, str, str, str, int, float, float, float]]:
    return [
        (dataset, dimension, group, metric, 3000, median, median - 1, median + 1)
        for group, median in medians.items()
    ]


def _summary() -> pl.DataFrame:
    rows = [
        *_rows("corpus", "source", "words", {"wikipedia": 13.0, "osm_description": 3.0}),
        *_rows(
            "corpus",
            "source",
            "language_confidence",
            {"wikipedia": 0.998, "osm_description": 0.069},
        ),
        *[
            (
                "corpus",
                "language",
                f"lang{index}",
                "language_confidence",
                100 + index,
                0.5,
                0.4,
                0.6,
            )
            for index in range(10)
        ],
        *_rows("captions-gemma4", "source", "words", {"flickr": 165.0, "mapillary": 180.0}),
        *_rows("captions-lfm3_vl", "source", "words", {"flickr": 222.0, "mapillary": 150.0}),
        *_rows("captions-gemma4", "source", "mtld", {"flickr": 106.0, "mapillary": 105.0}),
        *_rows("captions-lfm3_vl", "source", "mtld", {"flickr": 112.0, "mapillary": 121.0}),
    ]
    return pl.DataFrame(rows, schema=SCHEMA, orient="row")


def test_render_figures_writes_the_four_figures(tmp_path: Path) -> None:
    paths = render_figures(_summary(), tmp_path)

    assert [path.name for path in paths] == list(FIGURES)
    for path in paths:
        assert path.read_bytes().startswith(PNG_SIGNATURE)


def test_corpus_length_title_gives_the_range_of_source_medians() -> None:
    figure = corpus_length(_summary())

    assert figure.get_suptitle() == "Corpus texts are short: medians run from 3 to 13 words by source"


def test_language_panel_shows_only_the_most_frequent_languages() -> None:
    figure = corpus_language_confidence(_summary())

    _, by_language = figure.axes
    assert len(by_language.get_yticks()) == TOP_LANGUAGES


def test_captions_length_title_counts_the_platforms_where_lfm_is_longer() -> None:
    figure = captions_length(_summary())

    assert (
        figure.get_suptitle() == "LFM3-VL-2B captions are longer than Gemma 4 E4B-it captions "
        "on 1 of 2 platforms"
    )


def test_lexical_diversity_title_counts_the_platforms_where_lfm_is_more_varied() -> None:
    figure = captions_lexical_diversity(_summary())

    assert figure.get_suptitle() == (
        "LFM3-VL-2B captions are more lexically varied than Gemma 4 E4B-it captions on 2 of 2 platforms"
    )
