"""Noise filters: one yes/no flag per sentence and filter, nothing dropped."""

from typing import Any

import polars as pl
import pytest

from georeset_corpus_assessment.filters import FILTERS, REPEATED_MIN, corpus_flags


def rows(**columns: list[Any]) -> pl.DataFrame:
    """Corpus rows for the given texts; the other columns default to plain values."""
    texts = columns.pop("text")
    defaults = {
        "id": [f"s{index}" for index in range(len(texts))],
        "source": ["wikipedia"] * len(texts),
        "osm_tag": ["natural=wood"] * len(texts),
        "polygon_ids": [["way/1"]] * len(texts),
    }
    return pl.DataFrame({**defaults, "text": texts, **columns}, schema_overrides={"osm_tag": pl.String})


def decisions(ids: list[str], decision: str) -> pl.DataFrame:
    return pl.DataFrame({"id": ids, "decision": [decision] * len(ids)})


def flagged(text: str, **columns: list[Any]) -> set[str]:
    """The filters that flag one sentence, when both labelling rounds agree on it."""
    corpus = rows(text=[text], **columns)
    both = decisions(["s0"], "yes")
    table = corpus_flags(corpus.lazy(), both.lazy(), both.lazy()).collect()
    return {name for name in FILTERS if table[name][0]}


def test_every_filter_has_a_description() -> None:
    assert all(description.endswith(".") for description in FILTERS.values())


def test_a_plain_descriptive_sentence_is_flagged_by_nothing() -> None:
    assert flagged("The lake is surrounded by a dense beech forest and wet meadows.") == set()


@pytest.mark.parametrize(
    ("text", "name"),
    [
        ("Read more about our history", "boilerplate"),
        ("Skip to main content", "boilerplate"),
        ("Add to cart", "boilerplate"),
        ("We pride ourselves on friendly service and great coffee.", "marketing"),
        ("Book your stay with us today and enjoy the view.", "marketing"),
        ("Hotel Pepe Mesa, Calle Huertos, 33, ☏ +34 952 52 41 38.", "listing"),
        ("Adults €4.50, under-8s free, students and retired €3.", "listing"),
        ("Open Tu-Su 10:00-20:00 every week of the year.", "listing"),
        ("See https://example.org for the full timetable of the ferry.", "listing"),
        ("^ Hammond, N. G. L. (1989). The Journal of Roman Studies. 79: 11-25.", "reference"),
        ("[ edit ] The bell tower was built in 1796 in front of the church.", "reference"),
        ("63°18\u2032S 57°52\u2032W / 63.300°S 57.867°W, on the eastern side of the island.", "reference"),
        ("Fresh meals are prepared in the kitchen and served in the lounge.", "indoor_terms"),
        ("The interior is divided into three naves by two rows of columns.", "indoor_terms"),
    ],
)
def test_each_text_filter_flags_its_kind_of_noise(text: str, name: str) -> None:
    assert name in flagged(text)


def test_a_word_inside_another_does_not_trigger_a_filter() -> None:
    # "design in" holds "sign in", and "barn" holds "bar": neither is a whole phrase or word.
    text = "The wooden church was built in a long church design in 1901 next to the old barn."

    assert flagged(text) == set()


def test_short_texts_have_fewer_than_four_words() -> None:
    assert "short" in flagged("Village in Estonia")
    assert "short" not in flagged("A village in Estonia")


def test_coarse_places_are_boundaries_and_settlements() -> None:
    sentence = "The town lies on a wide plain of fields and orchards."

    assert "coarse_place" in flagged(sentence, osm_tag=["boundary=administrative"])
    assert "coarse_place" in flagged(sentence, osm_tag=["place=city"])
    assert "coarse_place" not in flagged(sentence, osm_tag=["landuse=farmland"])
    assert "coarse_place" not in flagged(sentence, osm_tag=[None])


def test_repeated_texts_are_counted_over_every_row_ignoring_case_and_outer_spaces() -> None:
    copies = ["Contact us"] * (REPEATED_MIN - 2) + [" contact US ", "CONTACT US"]
    corpus = rows(text=[*copies, "Contact us now"])
    everyone = decisions(corpus["id"].to_list(), "yes")

    table = corpus_flags(corpus.lazy(), everyone.lazy(), everyone.lazy()).collect()

    assert table["repeated"].to_list() == [True] * REPEATED_MIN + [False]


def test_repeats_count_rows_with_several_polygons_but_only_single_polygon_rows_are_flagged() -> None:
    copies = rows(text=["Same text."] * REPEATED_MIN, polygon_ids=[["way/1", "way/2"]] + [["way/1"]] * 9)
    everyone = decisions(copies["id"].to_list(), "yes")

    table = corpus_flags(copies.lazy(), everyone.lazy(), everyone.lazy()).collect()

    assert table.height == REPEATED_MIN - 1
    assert table["repeated"].all()


def test_disagreement_flags_rows_the_two_rounds_label_differently_or_not_at_all() -> None:
    corpus = rows(text=["A forest.", "A field.", "A marsh.", "A road."])
    lfm = pl.DataFrame({"id": ["s0", "s1", "s2", "s3"], "decision": ["yes", "yes", "no", "yes"]})
    gemma = pl.DataFrame({"id": ["s0", "s1", "s2"], "decision": ["yes", "no", "no"]})

    table = corpus_flags(corpus.lazy(), lfm.lazy(), gemma.lazy()).collect()

    assert table["disagreement"].to_list() == [False, True, False, True]


def test_the_table_keeps_the_id_and_source_of_every_single_polygon_row() -> None:
    corpus = rows(text=["A forest.", "A field."], source=["website", "wikivoyage"])
    both = decisions(["s0", "s1"], "yes")

    table = corpus_flags(corpus.lazy(), both.lazy(), both.lazy()).collect()

    assert table.columns == ["id", "source", *FILTERS]
    assert table.select("id", "source").to_dicts() == [
        {"id": "s0", "source": "website"},
        {"id": "s1", "source": "wikivoyage"},
    ]
