import polars as pl
import pytest

from georeset_corpus_assessment.quality import (
    METRICS,
    UNSPACED_LANGUAGES,
    duplicate_trigram_fraction,
    glotlid_scores,
    label_confidence,
    mtld,
    score_texts,
    sentence_count,
    stratified_head,
    text_metrics,
    tokens,
)
from tests.support import FakeLanguageIdentifier


def test_tokens_splits_on_spaces_and_strips_outer_punctuation() -> None:
    assert tokens("Hello, world!  «Bonjour» ") == ["hello", "world", "bonjour"]


def test_tokens_keeps_inner_punctuation_and_combining_marks() -> None:
    assert tokens("l'eau नमस्ते") == ["l'eau", "नमस्ते"]


def test_sentence_count_counts_terminal_punctuation_runs() -> None:
    assert sentence_count("Pond. Forest! Really?!") == 3
    assert sentence_count("森林很美。湖也是。") == 2


def test_sentence_count_is_one_for_text_without_a_final_stop() -> None:
    assert sentence_count("no final stop") == 1


def test_sentence_count_is_zero_for_blank_text() -> None:
    assert sentence_count("  ") == 0


def test_mtld_of_a_repeated_word_is_the_length_of_its_factors() -> None:
    assert mtld(["a", "a", "a", "a"]) == pytest.approx(2.0)


def test_mtld_counts_an_unfinished_factor_as_a_partial_factor() -> None:
    assert mtld(["a", "a", "a", "b"]) == pytest.approx(4.0)


def test_mtld_is_higher_for_more_varied_words() -> None:
    assert mtld(list("aabbaabb")) == pytest.approx(2.0)
    assert mtld(list("abcdabcd")) == pytest.approx(8.0)


def test_mtld_is_undefined_without_repetition_or_words() -> None:
    assert mtld(["a", "b", "c"]) is None
    assert mtld([]) is None


def test_duplicate_trigram_fraction_covers_the_repeated_trigram() -> None:
    fraction = duplicate_trigram_fraction(["a", "b", "c", "a", "b", "c"])
    assert fraction == pytest.approx(0.5)


def test_duplicate_trigram_fraction_is_zero_without_repeats() -> None:
    assert duplicate_trigram_fraction(["a", "b", "c", "d"]) == pytest.approx(0.0)


def test_duplicate_trigram_fraction_is_zero_for_texts_shorter_than_a_trigram() -> None:
    assert duplicate_trigram_fraction(["a", "b"]) == pytest.approx(0.0)


def test_duplicate_trigram_fraction_is_undefined_for_empty_text() -> None:
    assert duplicate_trigram_fraction([]) is None


def test_label_confidence_is_the_score_of_the_labelled_language() -> None:
    scores = {"eng_Latn": 0.97, "fra_Latn": 0.02}
    assert label_confidence(scores, "eng_Latn") == pytest.approx(0.97)


def test_label_confidence_is_zero_for_a_language_the_model_does_not_know() -> None:
    assert label_confidence({"eng_Latn": 0.97}, "deu_Latn") == 0.0


def test_glotlid_scores_strips_the_label_prefix_and_newlines() -> None:
    scores = glotlid_scores(FakeLanguageIdentifier(), "a\nb")
    assert scores == {"eng_Latn": 0.9, "fra_Latn": 0.05}


def test_text_metrics_measures_a_spaced_language() -> None:
    metrics = text_metrics("A lake. A lake near the lake.", "eng_Latn")
    assert metrics.words == 7
    assert metrics.sentences == 2
    assert metrics.mtld is not None
    assert metrics.duplicate_trigram_fraction == pytest.approx(0.0)


def test_text_metrics_leaves_word_metrics_out_for_unspaced_languages() -> None:
    metrics = text_metrics("这是一个湖。", "cmn_Hani")
    assert "cmn_Hani" in UNSPACED_LANGUAGES
    assert metrics.words is None
    assert metrics.mtld is None
    assert metrics.duplicate_trigram_fraction is None
    assert metrics.sentences == 1


def test_score_texts_returns_one_row_per_text() -> None:
    scores = score_texts(
        ["Hello world. Hello world.", "森林。"],
        ["eng_Latn", "cmn_Hani"],
        FakeLanguageIdentifier(),
    )
    assert scores.columns == list(METRICS)
    assert scores["words"].to_list() == [4, None]
    assert scores["sentences"].to_list() == [2, 1]
    assert scores["language_confidence"].to_list() == [0.9, 0.0]


def test_stratified_head_keeps_the_same_number_of_rows_per_cell() -> None:
    frame = pl.DataFrame(
        {
            "id": [f"row{i}" for i in range(10)],
            "source": ["web"] * 6 + ["wiki"] * 4,
            "language": ["eng_Latn"] * 10,
        }
    )
    head = stratified_head(frame, ["source", "language"], size=3, seed=7)
    counts = head.group_by("source").len().sort("source")
    assert counts["len"].to_list() == [3, 3]


def test_stratified_head_is_reproducible_under_one_seed() -> None:
    frame = pl.DataFrame(
        {
            "id": [f"row{i}" for i in range(10)],
            "source": ["web"] * 10,
            "language": ["eng_Latn"] * 10,
        }
    )
    first = stratified_head(frame, ["source", "language"], size=4, seed=7)
    again = stratified_head(frame, ["source", "language"], size=4, seed=7)
    assert first["id"].to_list() == again["id"].to_list()


def test_stratified_head_counts_each_id_once() -> None:
    frame = pl.DataFrame(
        {
            "id": ["x", "x", "y"],
            "source": ["web"] * 3,
            "language": ["eng_Latn"] * 3,
        }
    )
    head = stratified_head(frame, ["source", "language"], size=5, seed=1)
    assert sorted(head["id"].to_list()) == ["x", "y"]
