"""The root card's section on the photo evals by the photos dataset's flags (`photo-flags`)."""

from typing import Any

from georeset_common.skeleton import missing_legends

from georeset_corpus_assessment import photo_flags_card
from georeset_corpus_assessment.comparison.splicing import splice_section


def shape(task, captioner, method, comparison, gap, *, photos_360=10, level=1, metric="micro_f1"):
    return {
        "task": task,
        "captioner": captioner,
        "method": method,
        "comparison": comparison,
        "photos_360": photos_360,
        "photos_flat": 100,
        "level": level,
        "metric": metric,
        "gap": gap,
        "gap_low": gap - 0.01,
        "gap_high": gap + 0.01,
    }


def alone(flag, gap, method="llm", metric="macro_f1"):
    return {
        "task": "eunis",
        "captioner": "gemma4",
        "method": method,
        "flag": flag,
        "level": 1,
        "metric": metric,
        "flagged": 1234,
        "gap": gap,
        "gap_low": gap - 0.02,
        "gap_high": gap + 0.02,
    }


def rescored(method, effect, metric="macro_f1", level=1):
    return {"method": method, "level": level, "metric": metric, "effect": effect}


DATA: dict[str, Any] = {
    "assessment_revision": "2e273786b7e9",
    "photos_revision": "d215dc73f3dc",
    "knn_k": 10,
    "mapillary_photos": 52605,
    "mapillary_360": 3967,
    "shape": [
        shape("eunis", "gemma4", "llm", "raw", -0.012, photos_360=2178),
        shape("eunis", "lfm3_vl", "llm", "raw", 0.0004, photos_360=2227),
        shape("eunis", "gemma4", "knn", "raw", -0.09, photos_360=337),
        shape("eunis", "gemma4", "llm", "same_cells", 0.03),
        shape("eunis", "gemma4", "llm", "raw", 0.5, level=2),
        shape("eunis", "gemma4", "llm", "raw", 0.5, metric="macro_f1"),
    ],
    "alone": [
        alone("at_sea", 0.044),
        alone("at_sea", 0.9, method="knn"),
        alone("at_sea", 0.9, metric="micro_f1"),
    ],
    "rescored": [
        rescored("llm", 0.0004),
        rescored("llm", -0.0007),
        rescored("knn", 0.002),
        rescored("knn", 0.5, metric="micro_f1"),
        rescored("knn", 0.5, level=2),
    ],
}


def test_points_print_a_share_as_points_with_a_true_minus_and_no_negative_zero():
    assert photo_flags_card.points(-0.0123) == "\N{MINUS SIGN}1.2"
    assert photo_flags_card.points(-0.0001) == "0.0"
    assert photo_flags_card.points(0.0144, sign=True) == "+1.4"
    assert photo_flags_card.points(0.0001, sign=True) == "0.0"


def test_shape_table_puts_each_level_one_micro_gap_under_its_comparison():
    lines = photo_flags_card.shape_table(DATA["shape"]).splitlines()
    assert lines[0] == "| task | captions | method | raw gap | class mix gap | same cells gap |"
    m = "\N{MINUS SIGN}"
    assert lines[2] == f"| EUNIS | Gemma | LLM | {m}1.2 [{m}2.2, {m}0.2] |  | +3.0 [2.0, 4.0] |"
    assert lines[3] == "| EUNIS | LFM | LLM | 0.0 [\N{MINUS SIGN}1.0, 1.0] |  |  |"
    assert lines[4].startswith("| EUNIS | Gemma | kNN | \N{MINUS SIGN}9.0 ")
    assert len(lines) == 2 + 8


def test_alone_table_gives_each_flag_the_llm_level_one_macro_gap_and_its_count():
    lines = photo_flags_card.alone_table(DATA["alone"]).splitlines()
    assert lines[0] == "| flag | EUNIS Gemma | EUNIS LFM | WorldCover Gemma | WorldCover LFM |"
    at_sea = next(line for line in lines if line.startswith("| `at_sea`"))
    assert at_sea == "| `at_sea` | +4.4 [2.4, 6.4] (1,234) |  |  |  |"
    assert len(lines) == 2 + len(photo_flags_card.FLAGS)


def test_section_states_the_numbers_and_where_they_come_from():
    section = photo_flags_card.photo_flags_section(DATA)
    assert section.startswith("## Photo flags\n")
    assert "3,967 of the 52,605 are flagged `is_360` (7.5%)" in section
    assert "2,178 to 2,227 360s" in section
    assert "only 337 360s" in section
    assert "by at most 0.07 points (LLM) and 0.20 points (kNN at k = 10)" in section
    assert "Assessment revision `2e27378`" in section
    assert "photos dataset revision `d215dc7`" in section
    assert f"]({photo_flags_card.RESULTS})" in section
    assert missing_legends(section) == []


def test_section_splices_into_the_card_before_its_limitations():
    card = "# Card\n\n## Results\n\nx\n\n## Limitations\n\ny\n"
    spliced = splice_section(card, photo_flags_card.photo_flags_section(DATA))
    assert spliced.index("## Photo flags") < spliced.index("## Limitations")
    assert splice_section(spliced, photo_flags_card.photo_flags_section(DATA)) == spliced
