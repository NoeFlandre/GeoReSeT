import polars as pl
import pytest

from pampa_corpus.translation_benchmark import score


def test_chrf_is_sacrebleus_chrf_plus_plus():
    assert score.chrf("The cat sat.", "The cat sat.") == pytest.approx(100)
    assert 0 < score.chrf("The cat sat.", "A cat was sitting.") < 100


def test_check_adds_the_scores_and_the_corpus_checks():
    rows = pl.DataFrame(
        {
            "source": ["Bonjour le monde", "Le chat", "Un deux trois"],
            "reference": ["Hello world", "The cat", "One two three"],
            "hypothesis": ["Hello world", "", "Un deux trois"],
            "finish_reason": ["stop", "length", "stop"],
        }
    )
    checked = score.check(
        rows, lambda texts: ["eng_Latn" if t == "Hello world" else "fra_Latn" for t in texts]
    )
    assert checked["chrf_pp"][0] == pytest.approx(100)
    assert checked["detected_lang"].to_list() == ["eng_Latn", "fra_Latn", "fra_Latn"]
    assert checked["truncated"].to_list() == [False, True, False]
    assert checked["empty"].to_list() == [False, True, False]
    assert checked["untranslated_copy"].to_list() == [False, False, True]
    assert checked["wrong_language"].to_list() == [False, False, True]  # an empty output is in no language
    assert not checked["repetition_loop"].any()
