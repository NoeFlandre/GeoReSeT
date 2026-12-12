"""The charts of the landscape-score ablation: F1 per tenth, overall and per class."""

from dataclasses import replace
from pathlib import Path

from georeset_corpus_assessment.comparison import Variant
from georeset_corpus_assessment.landscape_figure import (
    landscape_figure,
    render_landscape_figures,
)
from georeset_corpus_assessment.legend import Legend
from support import photo_pool

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def both_evals(legend: Legend) -> list[Variant]:
    return [
        photo_pool(legend, "eunis", [0.9, 0.5, 0.1]),
        photo_pool(legend, "eunis", [0.9, 0.5, 0.1], "lfm3_vl"),
        photo_pool(legend, "worldcover", [0.1, 0.5, 0.9]),
    ]


def test_rows_are_micro_and_macro_f1_and_columns_the_evals(legend: Legend) -> None:
    panels = landscape_figure(both_evals(legend)).get_axes()

    assert [axes.get_title() for axes in panels] == [
        "EUNIS habitats, photo captions",
        "WorldCover land cover, photo captions",
        "",
        "",
    ]
    assert [axes.get_ylabel() for axes in panels] == [
        "Micro F1, level 1",
        "",
        "Macro F1, level 1",
        "",
    ]


def test_each_captioner_has_a_line_beside_the_majority_baseline(
    legend: Legend,
) -> None:
    panel = landscape_figure(both_evals(legend)).get_axes()[0]

    assert [line.get_label() for line in panel.get_lines()] == [
        "Gemma 4 E4B-it captions",
        "LFM3-VL-2B captions",
        "Majority class",
    ]
    assert {text.get_text() for text in panel.texts} == {
        "Gemma 4 E4B-it captions",
        "LFM3-VL-2B captions",
        "Majority class",
    }


def test_the_title_gives_each_evals_change_from_bottom_to_top(
    legend: Legend,
) -> None:
    title = landscape_figure(both_evals(legend)).texts[0].get_text()

    assert title == (
        "From the lowest to the highest landscape tenth, language-model micro F1 "
        "changes by +1.00 on EUNIS habitats and -1.00 on WorldCover land cover"
    )


def test_the_chart_is_written_and_pools_without_tables_left_out(legend: Legend, tmp_path: Path) -> None:
    pool = photo_pool(legend, "eunis", [0.9, 0.5, 0.1])

    paths = render_landscape_figures([pool, replace(pool, landscape=None)], tmp_path)

    assert paths == [
        tmp_path / "assets" / "landscape" / "scores.png",
    ]
    assert all(path.read_bytes().startswith(PNG_SIGNATURE) for path in paths)
    assert len(landscape_figure([pool]).get_axes()) == 2
