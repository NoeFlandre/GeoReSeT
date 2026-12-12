"""The charts of the landscape-score ablation: F1 per tenth, overall and per class."""

from dataclasses import replace
from pathlib import Path

import polars as pl

from georeset_corpus_assessment.comparison import Variant
from georeset_corpus_assessment.landscape_figure import (
    classes_figure,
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


def test_the_class_chart_has_one_panel_per_eval_and_captioner(
    legend: Legend,
) -> None:
    panels = classes_figure(both_evals(legend)).get_axes()

    assert [axes.get_title() for axes in panels] == [
        "EUNIS habitats, Gemma 4 E4B-it captions",
        "EUNIS habitats, LFM3-VL-2B captions",
        "WorldCover land cover, Gemma 4 E4B-it captions",
        "",
    ]
    assert not panels[3].get_visible()


def test_a_class_keeps_its_colour_in_every_panel(legend: Legend) -> None:
    panels = classes_figure(both_evals(legend)).get_axes()

    colours = [{line.get_label(): line.get_color() for line in axes.get_lines()} for axes in panels[:2]]
    assert colours[0] == colours[1]
    assert set(colours[0]) == {legend.name_of("MA2")}


def test_both_charts_are_written_and_pools_without_tables_left_out(legend: Legend, tmp_path: Path) -> None:
    pool = photo_pool(legend, "eunis", [0.9, 0.5, 0.1])

    paths = render_landscape_figures([pool, replace(pool, landscape=None)], tmp_path)

    assert paths == [
        tmp_path / "assets" / "landscape" / "scores.png",
        tmp_path / "assets" / "landscape" / "classes.png",
    ]
    assert all(path.read_bytes().startswith(PNG_SIGNATURE) for path in paths)
    assert len(landscape_figure([pool]).get_axes()) == 2


def test_a_long_class_name_is_cut_at_the_line_end(legend: Legend) -> None:
    pool = photo_pool(legend, "eunis", [0.9, 0.5, 0.1])
    assert pool.landscape is not None
    long = replace(
        pool.landscape,
        classes=pool.landscape.classes.with_columns(
            name=pl.lit("Grasslands and lands dominated by forbs: wet")
        ),
    )

    panel = classes_figure([replace(pool, landscape=long)]).get_axes()[0]

    assert [text.get_text() for text in panel.texts] == ["Grasslands and lands domi…"]
