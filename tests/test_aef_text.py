"""E0 step 3: one English text vector per place and relevance definition."""

import hashlib
import json
import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from georeset_corpus_assessment import hub, settings
from georeset_corpus_assessment.alphaearth.places import PLACES_FILE, ROUNDS, SENTENCES
from georeset_corpus_assessment.alphaearth.text import (
    BOTH,
    COLUMNS,
    DEFINITIONS,
    DIMENSIONS,
    EITHER,
    ROUND_OF,
    SUMMARY_FILE,
    VECTOR_FOLDERS,
    VECTOR_PATTERNS,
    TextCorpus,
    attach_vectors,
    build_texts,
    describe,
    distinct_texts,
    english_texts,
    place_vectors,
    read_stored,
    read_texts,
    relevant,
    select_texts,
    sentence_bins,
    text_file,
    text_patterns,
    write_texts,
)
from georeset_corpus_assessment.cli import alphaearth as alphaearth_cli
from georeset_corpus_assessment.pool import NLLB, ORIGINAL
from test_command_output import TIME

LFM, GEMMA = ROUND_OF["lfm25"], ROUND_OF["gemma4"]
VECTOR = pl.Array(pl.Float32, DIMENSIONS)


def _basis(*indices: int) -> np.ndarray:
    """The unit vector along the mean of the given axes."""
    vector = np.zeros(DIMENSIONS, dtype=np.float32)
    vector[list(indices)] = 1.0
    return vector / np.linalg.norm(vector)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _decisions(pairs: dict[str, tuple[str, str]]) -> dict[str, pl.DataFrame]:
    """One table per round from ``id: (lfm25 decision, gemma4 decision)``."""
    return {
        name: pl.DataFrame({"id": list(pairs), "decision": [pair[index] for pair in pairs.values()]})
        for index, name in enumerate((LFM, GEMMA))
    }


# The six-row label table: yes, no and failed in both rounds.
SIX = {
    "s1": ("yes", "yes"),
    "s2": ("yes", "no"),
    "s3": ("no", "yes"),
    "s4": ("yes", "failed"),
    "s5": ("failed", "yes"),
    "s6": ("no", "no"),
}


def _sentences(rows: list[tuple[str, list[str], str, str, str | None, list[str] | None]]) -> pl.DataFrame:
    """Sentences from ``(id, polygon_ids, translation, text, text_en, translation_flags)``."""
    return pl.DataFrame(
        rows,
        schema={
            "id": pl.String,
            "polygon_ids": pl.List(pl.String),
            "translation": pl.String,
            "text": pl.String,
            "text_en": pl.String,
            "translation_flags": pl.List(pl.String),
        },
        orient="row",
    )


def _stored(rows: list[tuple[str, str, np.ndarray]]) -> pl.DataFrame:
    """Stored vectors from ``(translation, key, vector)``."""
    return pl.DataFrame(
        {
            "translation": [row[0] for row in rows],
            "key": [row[1] for row in rows],
            "vector": np.stack([row[2] for row in rows]) if rows else np.zeros((0, DIMENSIONS), np.float32),
        },
        schema={"translation": pl.String, "key": pl.String, "vector": VECTOR},
    )


# --- Definitions ----------------------------------------------------------------------------------------


def test_the_definitions_and_their_files() -> None:
    assert DEFINITIONS == ("lfm25", "gemma4", "both", "either")
    assert DEFINITIONS[2:] == (BOTH, EITHER)
    assert {"lfm25": ROUNDS[0], "gemma4": ROUNDS[1]} == ROUND_OF
    assert [text_file(name) for name in DEFINITIONS] == [
        "text_lfm25.parquet",
        "text_gemma4.parquet",
        "text_both.parquet",
        "text_either.parquet",
    ]
    assert COLUMNS == ("polygon_id", "text", "n_sentences", "n_original", "n_translated")


@pytest.mark.parametrize(
    ("definition", "expected"),
    [
        ("lfm25", ["s1", "s2", "s4"]),
        ("gemma4", ["s1", "s3", "s5"]),
        ("both", ["s1"]),
        ("either", ["s1", "s2", "s3", "s4", "s5"]),
    ],
)
def test_each_definition_selects_its_sentences(definition: str, expected: list[str]) -> None:
    assert sorted(relevant(_decisions(SIX), definition)["id"].to_list()) == expected


# --- English texts --------------------------------------------------------------------------------------


def test_english_texts_keep_unflagged_english_of_one_polygon() -> None:
    sentences = _sentences(
        [
            ("o", ["p"], ORIGINAL, "Fields.", None, []),
            ("n", ["p"], NLLB, "Champs.", "Fields and woods.", []),
            ("flagged", ["p"], NLLB, "Bois.", "Woods.", ["repetition_loop"]),
            ("unsupported", ["p"], "unsupported", "Xyz.", None, []),
            ("two", ["p", "q"], ORIGINAL, "Shared.", None, []),
            ("null_flags", ["q"], ORIGINAL, "Lake.", None, None),
            ("irrelevant", ["q"], ORIGINAL, "Menu.", None, []),
        ]
    )
    ids = ["o", "n", "flagged", "unsupported", "two", "null_flags"]
    kept = english_texts(sentences, pl.DataFrame({"id": ids})).sort("id")
    assert kept.columns == ["id", "polygon_id", "translation", "text", "key"]
    assert kept.rows() == [
        ("n", "p", NLLB, "Fields and woods.", _sha("Fields and woods.")),
        ("null_flags", "q", ORIGINAL, "Lake.", _sha("Lake.")),
        ("o", "p", ORIGINAL, "Fields.", _sha("Fields.")),
    ]


def test_select_texts_applies_each_definition_to_the_english_pool() -> None:
    sentences = _sentences([(name, ["p"], ORIGINAL, f"Text {name}.", None, []) for name in SIX])
    selected = select_texts(TextCorpus(sentences, _decisions(SIX)), ["both", "lfm25"])
    assert list(selected) == ["both", "lfm25"]
    assert selected["both"]["id"].to_list() == ["s1"]
    assert sorted(selected["lfm25"]["id"].to_list()) == ["s1", "s2", "s4"]
    assert distinct_texts(selected).sort("key").rows() == sorted(
        [(ORIGINAL, _sha(f"Text {name}."), f"Text {name}.") for name in ("s1", "s2", "s4")],
        key=lambda row: row[1],
    )


# --- Vectors --------------------------------------------------------------------------------------------


def _texts(rows: list[tuple[str, str]]) -> pl.DataFrame:
    """Distinct texts from ``(translation, text)``."""
    return pl.DataFrame(
        {
            "translation": [row[0] for row in rows],
            "key": [_sha(row[1]) for row in rows],
            "text": [row[1] for row in rows],
        }
    )


def test_original_and_translated_texts_take_the_vector_of_their_folder() -> None:
    texts = _texts([(ORIGINAL, "Same."), (NLLB, "Same."), (NLLB, "Other.")])
    stored = _stored(
        [
            (ORIGINAL, _sha("Same."), _basis(0)),
            (NLLB, _sha("Same."), _basis(1)),
            (NLLB, _sha("Other."), _basis(2)),
            (ORIGINAL, _sha("Other."), _basis(3)),
        ]
    )
    found = attach_vectors(texts, stored)
    assert found.record == {"texts": 3, "missing": 0, "embedding": None}
    vectors = {(row["translation"], row["key"]): row["vector"] for row in found.vectors.iter_rows(named=True)}
    assert len(vectors) == 3
    np.testing.assert_array_equal(vectors[ORIGINAL, _sha("Same.")], _basis(0))
    np.testing.assert_array_equal(vectors[NLLB, _sha("Same.")], _basis(1))
    np.testing.assert_array_equal(vectors[NLLB, _sha("Other.")], _basis(2))
    assert found.vectors.schema["vector"] == VECTOR


def test_a_text_with_no_stored_vector_fails_loudly() -> None:
    texts = _texts([(ORIGINAL, "Stored."), (NLLB, "Gemma only.")])
    stored = _stored([(ORIGINAL, _sha("Stored."), _basis(0))])
    with pytest.raises(ValueError, match="1 of 2 English texts have no stored vector"):
        attach_vectors(texts, stored)


def test_a_translation_takes_the_stored_vector_of_the_same_text() -> None:
    texts = _texts([(ORIGINAL, "Same."), (NLLB, "Same.")])
    found = attach_vectors(texts, _stored([(ORIGINAL, _sha("Same."), _basis(0))]))
    assert found.record["missing"] == 0
    assert found.vectors.height == 2


class FakeEncoder:
    """Embeds by lookup, as the real model would give the stored vector back."""

    def __init__(self, vectors: dict[str, np.ndarray]) -> None:
        self.vectors = vectors
        self.calls: list[list[str]] = []

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        self.calls.append(list(texts))
        return np.stack([self.vectors[text] for text in texts])


def test_missing_vectors_are_embedded_when_an_encoder_is_given() -> None:
    texts = _texts([(ORIGINAL, "Stored."), (NLLB, "Gemma only."), (ORIGINAL, "Gemma only.")])
    stored = _stored([(ORIGINAL, _sha("Stored."), _basis(0))])
    encode = FakeEncoder({"Stored.": _basis(0), "Gemma only.": _basis(5)})
    found = attach_vectors(texts, stored, encode)
    assert encode.calls == [["Stored."], ["Gemma only."]]  # the canary, then each missing text once
    assert found.record["missing"] == 2
    embedding = found.record["embedding"]
    assert embedding["embedded"] == 1
    assert embedding["canary_rows"] == 1
    assert found.vectors.height == 3
    assert found.vectors.schema["vector"] == VECTOR
    gemma = found.vectors.filter(pl.col("key") == _sha("Gemma only."))["vector"].to_numpy()
    np.testing.assert_allclose(gemma, np.stack([_basis(5), _basis(5)]))


def test_the_canary_stops_a_model_that_does_not_find_the_stored_vectors() -> None:
    texts = _texts([(ORIGINAL, "Stored."), (NLLB, "Gemma only.")])
    stored = _stored([(ORIGINAL, _sha("Stored."), _basis(0))])
    encode = FakeEncoder({"Stored.": _basis(1), "Gemma only.": _basis(5)})
    with pytest.raises(RuntimeError, match="canary failed"):
        attach_vectors(texts, stored, encode)


# --- One vector per place -------------------------------------------------------------------------------


def _rows(rows: list[tuple[str, str, str, str, np.ndarray]]) -> pl.DataFrame:
    """Sentences with their vector from ``(id, polygon_id, translation, text, vector)``."""
    return pl.DataFrame(
        {
            "id": [row[0] for row in rows],
            "polygon_id": [row[1] for row in rows],
            "translation": [row[2] for row in rows],
            "text": [row[3] for row in rows],
            "vector": np.stack([row[4] for row in rows]),
        },
        schema={
            "id": pl.String,
            "polygon_id": pl.String,
            "translation": pl.String,
            "text": pl.String,
            "vector": VECTOR,
        },
    )


def test_a_place_vector_is_the_renormalised_mean_with_duplicates_once() -> None:
    rows = _rows(
        [
            ("a1", "a", ORIGINAL, "Fields.", _basis(0)),
            ("a2", "a", NLLB, "Woods.", _basis(1)),
            ("a3", "a", ORIGINAL, "Fields.", _basis(0)),  # the same text again
            ("b1", "b", NLLB, "Lake.", _basis(2)),
        ]
    )
    places = pl.DataFrame({"polygon_id": ["b", "none", "a"]})
    table = place_vectors(rows, places)
    assert table.columns == list(COLUMNS)
    assert table.schema["polygon_id"] == places.schema["polygon_id"]
    assert table.schema["text"] == pl.List(pl.Float32)
    assert table["polygon_id"].to_list() == ["b", "a"]  # the places' order; no sentence, no row
    assert table.select("n_sentences", "n_original", "n_translated").rows() == [(1, 0, 1), (2, 1, 1)]
    vectors = np.asarray(table["text"].to_list(), dtype=np.float32)
    assert vectors.shape == (2, DIMENSIONS)
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), [1.0, 1.0], rtol=1e-6)
    np.testing.assert_allclose(vectors[1], _basis(0, 1), rtol=1e-6)
    np.testing.assert_array_equal(vectors[0], _basis(2))


def test_no_sentence_gives_an_empty_table() -> None:
    table = place_vectors(
        _rows([("a1", "a", ORIGINAL, "Fields.", _basis(0))]).clear(), pl.DataFrame({"polygon_id": ["a"]})
    )
    assert table.columns == list(COLUMNS)
    assert table.height == 0


def test_sentence_bins_and_the_description_of_a_table() -> None:
    counts = pl.Series([1, 2, 4, 5, 19, 20, 31])
    assert sentence_bins(counts) == {"1": 1, "2-4": 2, "5-19": 2, "20+": 2}
    table = pl.DataFrame({"n_sentences": [1, 3], "n_original": [1, 2], "n_translated": [0, 1]})
    assert describe(table) == {
        "places": 2,
        "sentences": 4,
        "original": 3,
        "translated": 1,
        "translated_share": 0.25,
        "bins": {"1": 1, "2-4": 1, "5-19": 0, "20+": 0},
    }
    assert describe(table.clear())["translated_share"] == 0.0


# --- The whole step, from local copies ------------------------------------------------------------------


def _corpus_rows() -> list[tuple[str, list[str], str, str, str | None, list[str] | None]]:
    return [
        ("s1", ["a"], ORIGINAL, "Fields.", None, []),
        ("s2", ["a"], NLLB, "Bois.", "Woods.", []),
        ("s3", ["b"], ORIGINAL, "Lake.", None, []),
        ("s4", ["b"], NLLB, "Prés.", "Meadows.", []),
        ("s5", ["c"], ORIGINAL, "Fields.", None, []),
        ("s6", ["outside"], ORIGINAL, "Elsewhere.", None, []),
    ]


STORED = {
    (ORIGINAL, "Fields."): _basis(0),
    (NLLB, "Woods."): _basis(1),
    (ORIGINAL, "Lake."): _basis(2),
    (ORIGINAL, "Elsewhere."): _basis(4),
}
# "Meadows." (nllb, s4) has no stored vector: Gemma said yes to it, LFM2.5 no.


def _write_corpus(folder: Path, decisions: dict[str, tuple[str, str]]) -> Path:
    data = folder / SENTENCES.replace("*/*/*", "wikipedia/eng_Latn/train-00000-of-00001")
    data.parent.mkdir(parents=True)
    _sentences(_corpus_rows()).with_columns(pl.lit("extra").alias("source")).write_parquet(data)
    for name, table in _decisions(decisions).items():
        path = folder / settings.LABELLING_ROUNDS[name]
        path.parent.mkdir(parents=True)
        table.with_columns(pl.lit(None, pl.String).alias("failure")).write_parquet(path)
    return folder


def _write_vectors(folder: Path) -> Path:
    for translation, (name, column) in VECTOR_FOLDERS.items():
        rows = [(key, vector) for (kind, key), vector in STORED.items() if kind == translation]
        (folder / name).mkdir(parents=True)
        pl.DataFrame(
            {column: [_sha(text) for text, _ in rows], "vector": np.stack([vector for _, vector in rows])},
            schema={column: pl.String, "vector": pl.Array(pl.Float16, DIMENSIONS)},
        ).write_parquet(folder / name / "train-00000-of-00001.parquet")
    return folder


DECISIONS = {
    "s1": ("yes", "no"),
    "s2": ("yes", "no"),
    "s3": ("no", "yes"),
    "s4": ("no", "yes"),
    "s5": ("yes", "yes"),
    "s6": ("yes", "yes"),
}


def test_texts_and_vectors_are_read_from_local_copies(tmp_path: Path) -> None:
    corpus = read_texts(_write_corpus(tmp_path / "corpus", DECISIONS), pl.Series(["a", "b", "c"]))
    assert sorted(corpus.sentences["id"].to_list()) == ["s1", "s2", "s3", "s4", "s5"]
    assert corpus.sentences.columns == [
        "id",
        "polygon_ids",
        "translation",
        "text",
        "text_en",
        "translation_flags",
    ]
    assert list(corpus.decisions) == list(ROUNDS)
    assert corpus.decisions[LFM].columns == ["id", "decision"]
    assert corpus.decisions[LFM].height == 5
    needed = _texts([(ORIGINAL, "Fields."), (NLLB, "Woods."), (NLLB, "Meadows.")])
    stored = read_stored(_write_vectors(tmp_path / "vectors"), needed)
    assert sorted(stored.select("translation", "key").rows()) == sorted(
        [(ORIGINAL, _sha("Fields.")), (NLLB, _sha("Woods."))]
    )
    assert stored.schema["vector"] == VECTOR


def test_the_patterns_download_the_files_read() -> None:
    assert text_patterns() == [SENTENCES, *settings.LABELLING_ROUNDS.values()]
    assert VECTOR_PATTERNS == ["embeddings/*.parquet", "embeddings_en/*.parquet"]


def test_build_and_write_every_definition(tmp_path: Path) -> None:
    corpus = read_texts(_write_corpus(tmp_path / "corpus", DECISIONS), pl.Series(["a", "b", "c"]))
    places = pl.DataFrame({"polygon_id": ["c", "b", "a"]})
    vectors = _write_vectors(tmp_path / "vectors")
    encode = FakeEncoder(
        {"Fields.": _basis(0), "Woods.": _basis(1), "Lake.": _basis(2), "Meadows.": _basis(3)}
    )
    run = build_texts(corpus, places, DEFINITIONS, lambda needed: read_stored(vectors, needed), encode)
    assert run.vectors["missing"] == 1
    assert [table["polygon_id"].to_list() for table in run.tables.values()] == [
        ["c", "a"],
        ["c", "b"],
        ["c"],
        ["c", "b", "a"],
    ]
    root = tmp_path / "root"
    write_texts(run, root, revision="abc", vectors_revision="v2.3")
    for definition in DEFINITIONS:
        assert pl.read_parquet(root / text_file(definition)).equals(run.tables[definition])
    summary = json.loads((root / SUMMARY_FILE).read_text(encoding="utf-8"))
    assert summary["revision"] == "abc"
    assert summary["vectors_revision"] == "v2.3"
    assert summary["rounds"] == ROUND_OF
    assert summary["vectors"]["embedding"]["embedded"] == 1
    assert summary["definitions"]["either"]["sentences"] == 5
    assert summary["definitions"]["both"]["bins"] == {"1": 1, "2-4": 0, "5-19": 0, "20+": 0}


def _patch_hub(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[dict[str, object]]:
    corpus = _write_corpus(tmp_path / "corpus", DECISIONS)
    vectors = _write_vectors(tmp_path / "vectors")
    asked: list[dict[str, object]] = []

    def snapshot(repo: str, patterns: list[str], *, revision: str | None = None) -> Path:
        asked.append({"repo": repo, "patterns": patterns, "revision": revision})
        return vectors if patterns == VECTOR_PATTERNS else corpus

    monkeypatch.setattr(hub, "snapshot", snapshot)
    root = tmp_path / "root"
    root.mkdir()
    pl.DataFrame({"polygon_id": ["c", "b", "a"], "lat": [0.0, 0.0, 0.0]}).write_parquet(root / PLACES_FILE)
    return asked


def test_aef_text_writes_the_lfm25_vectors_and_reports_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    asked = _patch_hub(monkeypatch, tmp_path)
    root = tmp_path / "root"

    alphaearth_cli._aef_text(
        root, revision="abc", vectors_revision="v9", definition=["lfm25"], model_dir=None
    )

    assert asked == [
        {"repo": settings.SOURCE_DATASET, "patterns": text_patterns(), "revision": "abc"},
        {"repo": settings.SOURCE_DATASET, "patterns": VECTOR_PATTERNS, "revision": "v9"},
    ]
    assert pl.read_parquet(root / text_file("lfm25"))["polygon_id"].to_list() == ["c", "a"]
    assert not (root / text_file("gemma4")).exists()
    lines = [re.sub(f"^{TIME} ", "", line) for line in capsys.readouterr().out.splitlines()]
    assert lines == [
        "texts: 2, no stored vector: 0",
        "lfm25: 2 places, 3 sentences, 33.3% translated; sentences per place 1: 1, 2-4: 1, 5-19: 0, 20+: 0",
    ]


def test_aef_text_fails_loudly_on_a_missing_vector_without_a_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_hub(monkeypatch, tmp_path)
    with pytest.raises(ValueError, match="no stored vector"):
        alphaearth_cli._aef_text(
            tmp_path / "root", revision="abc", vectors_revision="v9", definition=None, model_dir=None
        )


def test_aef_text_embeds_the_missing_vectors_with_a_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_hub(monkeypatch, tmp_path)
    encode = FakeEncoder(
        {"Fields.": _basis(0), "Woods.": _basis(1), "Lake.": _basis(2), "Meadows.": _basis(3)}
    )
    folders: list[Path] = []

    def encoder(model_dir: Path) -> FakeEncoder:
        folders.append(model_dir)
        return encode

    monkeypatch.setattr(alphaearth_cli, "_encoder", encoder)
    root = tmp_path / "root"
    alphaearth_cli._aef_text(
        root, revision="abc", vectors_revision="v9", definition=None, model_dir=tmp_path / "m"
    )
    assert folders == [tmp_path / "m"]
    assert all((root / text_file(definition)).exists() for definition in DEFINITIONS)
    assert json.loads((root / SUMMARY_FILE).read_text(encoding="utf-8"))["vectors"]["missing"] == 1
