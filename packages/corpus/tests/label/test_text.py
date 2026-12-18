import pytest

from pampa_corpus.label.text import has_no_letters


@pytest.mark.parametrize("text", ["", "  ", "12 345", "?!...", "🙂 ...", "1990-2000"])
def test_texts_without_letters_are_letterless(text):
    assert has_no_letters(text)


@pytest.mark.parametrize("text", ["a", "Été", "漢字", "Привет", "مرحبا", "1 km²"])
def test_any_unicode_letter_counts(text):
    assert not has_no_letters(text)
