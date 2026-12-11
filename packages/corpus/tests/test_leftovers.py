import polars as pl
import pytest

from georeset import leftovers
from georeset.label.text import sha256_text
from georeset.normalize.languages import UNDETERMINED


def _stripped(texts):
    return (
        pl.select(pl.Series("text", texts, dtype=pl.String))
        .select(leftovers.without_edit_link(pl.col("text")))["text"]
        .to_list()
    )


def test_the_edit_link_before_a_sentence_goes_in_every_form_seen_in_the_release():
    assert _stripped(
        [
            "[ edit ] The lake drains north.",
            "[ edit | edit source ] Fields of barley.",
            "[ 編集 | ソースを編集 ] 水田が広がる。",
            "[ editar código · editar ] Un bosque.",
            "  [ modifier | modifier le code ]  Une forêt.",
        ]
    ) == ["The lake drains north.", "Fields of barley.", "水田が広がる。", "Un bosque.", "Une forêt."]


def test_brackets_that_are_not_an_edit_link_stay():
    kept = ["[PDF] Land cover map.", "[1] Smith 1998.", "The [ edit ] link.", "No link here."]
    assert _stripped(kept) == kept


def _rows(texts, source="wikipedia"):
    return pl.DataFrame({"id": [str(i) for i in range(len(texts))], "text": texts, "source": source}).lazy()


def test_edited_holds_the_wiki_rows_that_started_with_an_edit_link_with_their_new_text():
    rows = pl.concat(
        [
            _rows(["[ edit ] A forest.", "A meadow.", "[ edit ] 1990"]),
            _rows(["[ Home | Shop ] Opening hours."], source="website").with_columns(id=pl.lit("w")),
            _rows(["[ edit ] Beaches."], source="wikivoyage").with_columns(id=pl.lit("v")),
        ]
    )
    edited = leftovers.edited(rows).collect()
    assert edited.columns == ["id", "source", "text", "kept"]
    assert edited.select("id", "text", "kept").rows() == [
        ("0", "A forest.", True),
        ("2", "1990", False),
        ("v", "Beaches.", True),
    ]


def test_readable_pages_leave_out_no_language_labels_and_mojibake():
    pages = pl.DataFrame(
        {
            "text": ["A farm shop.", "���abc", "Fields", "Bad� but mostly fine text here"],
            "language": ["kiu_Latn", "deu_Latn", "zxx_Latn", "eng_Latn"],
        }
    )
    assert leftovers.readable(pages)["text"].to_list() == [
        "A farm shop.",
        "Bad� but mostly fine text here",
    ]


def test_a_page_becomes_its_sentences_each_with_a_stable_id_of_its_own():
    pages = pl.DataFrame({"id": ["p", "q"], "text": ["One. Two.", "Only one."], "url": ["u", "v"]})

    def split(texts):
        return [t.split(" ") if " " in t and t.startswith("One") else [t] for t in texts]

    rows = leftovers.sentences(pages, split)
    assert rows.select("text", "url").rows() == [("One.", "u"), ("Two.", "u"), ("Only one.", "v")]
    assert rows["id"].n_unique() == 3
    assert rows["id"].to_list() == leftovers.sentences(pages, split)["id"].to_list()
    assert "p" not in rows["id"].to_list()
    assert rows["page"].to_list() == ["p", "p", "q"]


def test_sentences_drop_pieces_without_two_letters_and_trim_whitespace():
    pages = pl.DataFrame({"id": ["p"], "text": ["x"], "url": ["u"]})
    rows = leftovers.sentences(pages, lambda texts: [["  A field. ", "- ", "12", "Ok"]])
    assert rows["text"].to_list() == ["A field.", "Ok"]


def test_a_sentence_glotlid_is_sure_of_in_a_known_language_keeps_it_the_others_take_their_page_s():
    rows = pl.DataFrame(
        {
            "text": ["A long English line.", "Hours", "Kurz.", "Telefon", "Annexe", "Mobil"],
            "page": ["p", "p", "p", "p", "d", "q"],
        }
    )

    def identify(texts):
        return ["eng_Latn", "eng_Latn", "deu_Latn", "swe_Latn", "tso_Latn", "deu_Latn"], [
            0.95,
            0.5,
            0.99,
            0.2,
            0.99,
            0.3,
        ]

    labelled = leftovers.languages(rows, identify, known={"eng_Latn", "deu_Latn"})
    assert labelled.columns == ["text", "page", "language"]
    assert labelled["language"].to_list() == [
        "eng_Latn",
        "eng_Latn",
        "deu_Latn",
        "eng_Latn",
        UNDETERMINED,
        UNDETERMINED,
    ]


def test_a_page_s_language_is_the_one_of_most_of_its_sure_characters_ties_by_name():
    rows = pl.DataFrame({"text": ["ab", "cd", "x"], "page": ["p", "p", "p"]})

    def identify(texts):
        return ["fra_Latn", "eng_Latn", "nld_Latn"], [0.99, 0.99, 0.1]

    labelled = leftovers.languages(rows, identify, known={"eng_Latn", "fra_Latn", "nld_Latn"})
    assert labelled["language"].to_list() == ["fra_Latn", "eng_Latn", "eng_Latn"]


def _unsplit():
    return pl.DataFrame(
        {
            "id": ["d1", "d2", "w1", "w2", "k1"],
            "text": ["fishpond", "Annexe", "Hours. A farm.", "��", "[ edit ] X is a lake."],
            "source": ["osm_description", "osm_description", "website", "website", "wikipedia"],
            "language": ["tso_Latn", "und_Zzzz", "kiu_Latn", "zxx_Zzzz", "arz_Arab"],
            "url": ["o1", "o2", "w", "w2", "k"],
            "text_en": ["x", None, None, None, None],
            "translation": ["unsplit"] * 5,
            "translation_language": [None] * 5,
            "translation_flags": [[]] * 5,
        },
        schema_overrides={"translation_language": pl.String, "translation_flags": pl.List(pl.String)},
    )


def test_rows_are_the_descriptions_whole_and_the_readable_websites_split_the_rest_dropped():
    def split(texts):
        return [t.split(" ", 1) for t in texts]

    def identify(texts):
        return ["eng_Latn"] * len(texts), [0.99] * len(texts)

    rows = leftovers.rows(_unsplit(), split, identify, known={"eng_Latn"})
    assert rows.select("source", "text", "language").rows() == [
        ("osm_description", "fishpond", "eng_Latn"),
        ("osm_description", "Annexe", "eng_Latn"),
        ("website", "Hours.", "eng_Latn"),
        ("website", "A farm.", "eng_Latn"),
    ]
    assert rows.filter(pl.col("source") == "osm_description")["id"].to_list() == ["d1", "d2"]
    assert rows.select(pl.col(leftovers.TRANSLATION).is_null().all()).row(0) == (True,) * 4


def test_rows_refuse_a_source_they_do_not_know():
    odd = _unsplit().with_columns(source=pl.lit("flickr"))
    with pytest.raises(ValueError, match="flickr"):
        leftovers.rows(odd, lambda t: [[x] for x in t], lambda t: ([], []), known=set())


def test_applied_edits_give_a_new_text_without_translation_and_drop_what_kept_nothing():
    rows = pl.LazyFrame(
        {
            "id": ["1", "2", "3"],
            "text": ["[ edit ] A.", "B.", "[ edit ] 1"],
            "text_en": ["x", "y", "z"],
            "translation": ["nllb"] * 3,
            "translation_language": ["fra_Latn"] * 3,
            "translation_flags": [["truncated"], [], []],
        }
    )
    edits = pl.LazyFrame({"id": ["1", "3"], "text": ["A.", "1"], "kept": [True, False]})
    out = leftovers.applied(rows, edits).collect()
    assert out.columns == rows.collect_schema().names()
    assert out.rows() == [("1", "A.", None, None, None, None), ("2", "B.", "y", "nllb", "fra_Latn", [])]


def test_texts_are_the_distinct_new_texts_and_edited_ones_kept_with_their_hash():
    new = pl.LazyFrame({"text": ["fishpond", "Annexe", "fishpond"]})
    edits = pl.LazyFrame({"text": ["A lake.", "1", "Annexe"], "kept": [True, False, True]})
    out = leftovers.texts(new, edits).collect()
    assert out["text"].to_list() == ["fishpond", "Annexe", "A lake."]
    assert out["text_sha256"].to_list() == [sha256_text(t) for t in out["text"]]


def test_known_languages_are_the_data_folders_of_the_release():
    files = [
        "data/wikipedia/fra_Latn/train-0.parquet",
        "data/website/eng_Latn/train-0.parquet",
        "unlabelled/x.parquet",
    ]
    assert leftovers.known_languages(files) == {"fra_Latn", "eng_Latn"}
