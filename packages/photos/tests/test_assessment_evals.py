"""The card's sections on the Assessment photo evals, filled from assessment_flags.json."""

from typing import Any

from georeset_photos import assessment_evals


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
    assert assessment_evals.points(-0.0123) == "\u22121.2"
    assert assessment_evals.points(-0.0001) == "0.0"
    assert assessment_evals.points(0.0144, sign=True) == "+1.4"
    assert assessment_evals.points(0.0001, sign=True) == "0.0"


def test_shape_table_puts_each_level_one_micro_gap_under_its_comparison():
    lines = assessment_evals.shape_table(DATA["shape"]).splitlines()

    assert lines[0] == "| task | captions | method | raw gap | class mix gap | same cells gap |"
    assert lines[2] == "| EUNIS | Gemma | LLM | \u22121.2 [\u22122.2, \u22120.2] |  | +3.0 [2.0, 4.0] |"
    assert lines[3] == "| EUNIS | LFM | LLM | 0.0 [\u22121.0, 1.0] |  |  |"
    assert lines[4].startswith("| EUNIS | Gemma | kNN | \u22129.0 ")
    assert len(lines) == 2 + 8


def test_alone_table_gives_each_flag_the_llm_level_one_macro_gap_and_its_count():
    lines = assessment_evals.alone_table(DATA["alone"]).splitlines()

    assert lines[0] == "| flag | EUNIS Gemma | EUNIS LFM | WorldCover Gemma | WorldCover LFM |"
    at_sea = next(line for line in lines if line.startswith("| `at_sea`"))
    assert at_sea == "| `at_sea` | +4.4 [2.4, 6.4] (1,234) |  |  |  |"
    assert len(lines) == 2 + len(assessment_evals.FLAGS)


def test_placeholders_fill_both_sections():
    filled = assessment_evals.placeholders(DATA)

    assert filled["evals_mapillary_360_share"] == "7.5%"
    assert filled["evals_llm_360"] == "2,178 to 2,227"
    assert filled["evals_knn_360"] == "337"
    assert filled["evals_llm_effect"] == "0.07"
    assert filled["evals_knn_effect"] == "0.20"
    assert filled["evals_assessment_revision"] == "2e27378"


def test_placeholders_are_none_without_the_file():
    assert assessment_evals.placeholders(None) == {}
