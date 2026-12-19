import os
from dataclasses import replace
from pathlib import Path

import polars as pl
import pytest
from conftest import LABELS
from huggingface_hub import DatasetCard
from pampa_common.skeleton import changes, missing_legends

from pampa_corpus import pca
from pampa_corpus.build.release import EXPLORER_SPACE
from pampa_corpus.publish import card, themes


def test_fmt_and_pct():
    assert card.fmt(1234567) == "1,234,567"
    assert card.pct(0.1234) == "12.3%"


def test_table():
    df = pl.DataFrame({"a": ["x", "y"], "b": [1000, 2]})
    out = card.table(df, {"a": ("Source", str), "b": ("Rows", card.fmt)})
    assert out == "| Source | Rows |\n|---|---:|\n| x | 1,000 |\n| y | 2 |"


def test_configs_give_one_config_per_kind_of_table():
    configs = card.configs(("lfm25-dspark-p2fb4856", "gemma4-e4b-p2fb4856"))
    assert [c["config_name"] for c in configs] == [
        "sentences",
        "labels_lfm25",
        "labels_gemma4",
        "shapes",
    ]
    assert configs[0]["default"] is True
    assert [c["data_files"][0]["path"] for c in configs] == [
        "data/*/*/*.parquet",
        "labels/lfm25/decisions.parquet",
        "labels/gemma4/decisions.parquet",
        "polygons/shapes/*.parquet",
    ]


def test_folder_configs():
    assert card.folder_configs(("labels/r/embeddings", "polygons/eunis")) == [
        {
            "config_name": "embeddings",
            "data_files": [{"split": "train", "path": "labels/r/embeddings/*.parquet"}],
        },
        {"config_name": "eunis", "data_files": [{"split": "train", "path": "polygons/eunis/*.parquet"}]},
    ]
    assert card.folder_configs(()) == []


@pytest.mark.parametrize(
    ("n", "label"),
    [
        (0, "n<1K"),
        (999, "n<1K"),
        (1000, "1K<n<10K"),
        (99_999_999, "10M<n<100M"),
        (10**8, "100M<n<1B"),
        (10**9, "1B<n<10B"),
    ],
)
def test_size_category(n, label):
    assert card.size_category(n) == label


def test_iso_codes():
    assert card.iso_codes(["fra_Latn", "fra_Cyrl", "und_Zzzz", "eng_Latn"]) == ["eng", "fra"]


def _context():
    by_source = pl.DataFrame(
        {
            "source": ["wikipedia", "total"],
            "sentences": [10, 10],
            "words": [50, 50],
            "polygons": [3, 3],
            "languages": [1, 1],
            "regions": [2, 2],
            "landuse": [0.4, 0.4],
            "lfm_failed": [0.1, 0.1],
        }
    )
    return card.Context(
        repo_id="me/data",
        by_source=by_source,
        continents=pl.DataFrame({"continent": ["europe"], "sentences": [10], "polygons": [3]}),
        partitions=[("wikipedia", "fra_Latn")],
        polygons=7,
        areas=pl.DataFrame({"p10": [10.0], "p25": [25.0], "p50": [500.0], "p75": [20_000.0], "p90": [3e6]}),
        code_url="https://github.com/me/code",
        labels=LABELS,
    )


def test_render_is_a_valid_card():
    text = card.render(_context())
    meta = DatasetCard(text).data.to_dict()
    assert meta["license"] == ["odbl", "cc-by-sa-4.0", "other", "cc0-1.0", "cc-by-2.0"]
    assert meta["language"] == ["fra"]
    assert meta["size_categories"] == ["n<1K"]
    names = [c["config_name"] for c in meta["configs"]]
    assert names == ["sentences", "labels_lfm25", "shapes"]
    assert "# PAMPA Corpus" in text
    assert "| wikipedia | 10 | 50 | 3 | 1 | 2 | 40.0% |" in text
    assert "**total**" in text
    assert 'load_dataset("me/data", data_files="data/*/fra_Latn/*.parquet", split="train")' in text
    assert 'load_dataset("me/data", "labels_lfm25", split="train")' in text
    configs = "`sentences` (default), `labels_lfm25`, `shapes`"
    assert f"The configs are {configs}." in text
    assert "$" not in text.replace("$ ", "")


def test_card_links_the_explorer_space_above_the_quick_start():
    text = card.render(_context())
    link = text.index(f"(https://huggingface.co/spaces/{EXPLORER_SPACE})")
    assert link < text.index("## How to use it")


def test_card_keeps_the_top_short_the_detail_maps_folded_and_no_emoji():
    """The card opens like the other PAMPA cards: plain links, then the main map; detail maps fold away."""
    text = card.render(replace(_context(), translation=_translation()))
    top = text[: text.index("## How to use it")]
    assert "\N{WORLD MAP}" not in text
    assert "\N{BAR CHART}" not in text
    assert "[**Corpus Explorer**]" in top
    assert "[**PAMPA Assessment**]" in top
    maps = text.index("<summary>Maps per source and of the relevant sentences</summary>")
    assert maps < text.index("](assets/map_website.png)") < text.index("</details>", maps)


SNAPSHOT = Path(__file__).parents[1] / "data" / "card_snapshot.md"


def test_render_matches_snapshot():
    """Every heading, label and table of the card.

    Regenerate with ``UPDATE_SNAPSHOTS=1`` after reviewing a change.
    """
    text = card.render(_context())
    if os.environ.get("UPDATE_SNAPSHOTS"):
        SNAPSHOT.write_text(text)
    assert text == SNAPSHOT.read_text()


def test_card_presents_both_labelling_rounds_alike():
    """LFM2.5 and Gemma each get their model, round folder, benchmark score and relevant share."""
    text = card.render(_context())
    for model, folder in (
        ("LiquidAI/LFM2.5-2.6B", "labels/lfm25/"),
        ("google/gemma-4-E4B-it", "labels/gemma4/"),
    ):
        assert f"[`{model}`](https://huggingface.co/{model})" in text
        assert f"`{folder}`" in text
    assert "| Benchmark macro F1 | 0.81 | 0.75 |" in text
    assert "| Relevant | 31,777,817 (31.8%) | 36,187,145 (36.2%) |" in text
    assert "| No usable answer | 3,619,673 (3.6%) | 181 |" in text
    assert "The two models agree on 84.3% of the 96,267,323 sentences that both labelled." in text
    assert "{{" not in text


def test_source_table_gives_gemma_its_columns_when_by_source_has_them():
    ctx = _context()
    by_source = ctx.by_source.with_columns(gemma=pl.lit(0.45), gemma_failed=pl.lit(0.05))
    text = card.render(replace(ctx, by_source=by_source))
    assert "| Relevant (LFM2.5) | Relevant (Gemma) | No answer (LFM2.5) | No answer (Gemma) |" in text
    assert "| 40.0% | 45.0% | 10.0% | 5.0% |" in text


def test_card_gives_the_gemma_round_a_labels_config_when_by_source_has_it():
    ctx = _context()
    by_source = ctx.by_source.with_columns(gemma=pl.lit(0.45), gemma_failed=pl.lit(0.05))
    text = card.render(replace(ctx, by_source=by_source))
    names = [c["config_name"] for c in DatasetCard(text).data.to_dict()["configs"]]
    assert names[1:3] == ["labels_lfm25", "labels_gemma4"]


def test_source_table_names_the_labelling_model_without_gemma():
    assert "| Relevant (LFM2.5) | No answer (LFM2.5) |\n" in card.render(_context())


def test_source_table_gives_lfm25s_no_answer_share_of_the_rows():
    text = card.render(_context())
    assert "| wikipedia | 10 | 50 | 3 | 1 | 2 | 40.0% | 10.0% |" in text
    assert "No answer is the share with no usable label." in text
    assert "unlabelled" not in text.replace("unlabelled_reason", "")


def test_card_introduces_and_captions_the_language_chart():
    text = card.render(_context())
    chart = text.index("](assets/languages.png)")
    intro = text.rindex("\n\n", 0, chart)
    assert "The 20 most common language labels" in text[text.rindex("\n\n", 0, intro) : intro]
    assert text[chart:].startswith("](assets/languages.png)\n\n*Figure: sentences per language label")


def test_card_introduces_and_captions_the_continent_table():
    text = card.render(_context())
    assert "The sentences and polygons of each continent:" in text
    assert "| Continent | Sentences | Linked polygons |" in text
    table = text.index("| Continent |")
    assert text[table:].split("\n\n", 2)[1].startswith("*Table: sentences and their polygons per continent")


def test_card_names_the_language_detector_of_each_source():
    method = card.render(_context()).split("## How it was made\n", 1)[1].split("\n## ", 1)[0]
    assert "[GlotLID v3](https://huggingface.co/cis-lmu/glotlid) reads each web page." in method
    assert "[Lingua](https://github.com/pemistahl/lingua-py) reads each description." in method
    assert "A web sentence has the label of its page." in method


def test_card_documents_no_label_column_on_the_rows():
    """From v2.0 the rows carry no label: the card never offers a ``landuse`` column to read."""
    text = card.render(_context())
    assert "`landuse`" not in text
    assert "s.landuse" not in text
    assert '"landuse"' not in text


def test_card_reads_the_labels_from_the_current_rounds_decisions():
    text = card.render(_context())
    decisions = "hf://datasets/me/data/labels/lfm25/decisions.parquet"
    assert f"JOIN '{decisions}' l USING (id)" in text
    assert "l.decision = 'yes'" in text
    assert "path: labels/lfm25/decisions.parquet" in text


def _labels_fields(text: str) -> str:
    """The card's description of the labels folders, from its intro to the line on ``raw/``."""
    start = text.index("Each labelling model has its folder in `labels/`")
    return text[start : text.index("\n", text.index("`raw/` keeps", start))]


def test_card_describes_the_columns_of_the_decisions():
    labels = _labels_fields(card.render(_context()))
    for column in ("id", "text_sha256", "decision", "failure"):
        assert f"| `{column}` | string |" in labels


def test_card_has_no_scene_text():
    assert "scene" not in card.render(_context()).lower()


def test_parts():
    assert card.parts("<!-- a -->\nx\n\n<!-- b -->\n y\n") == {"a": "x\n", "b": " y"}


def test_example_language_prefers_french_else_first():
    def example(partitions):
        ctx = _context()
        text = card.render(replace(ctx, partitions=partitions))
        return text.split('load_dataset("me/data", data_files="data/*/')[1].split("/")[0]

    assert example([("s", "deu_Latn"), ("s", "fra_Latn")]) == "fra_Latn"
    assert example([("s", "eng_Latn"), ("s", "deu_Latn")]) == "deu_Latn"


def test_both_rounds_are_cited_side_by_side_from_the_corpus_alone():
    """The rounds table names each round's folder; no per-source dataset is cited."""
    text = card.render(_context())
    assert "| Folder | `labels/lfm25/` | `labels/gemma4/` |" in text
    assert "`labels/rounds.json` gives the settings of each round." in text
    assert not [d for d in ("website-tag", "description-tag", "wikipedia") if f"{d}-landuse" in text]
    assert "per source dataset" not in text


@pytest.mark.parametrize(
    ("m2", "text"),
    [
        (12.3, "12 m²"),
        (9_999, "9,999 m²"),
        (10_000, "1.0 ha"),
        (523_000, "52.3 ha"),
        (520_501, "52.1 ha"),
        (1_000_000, "1.0 km²"),
        (3_477_486_032_789.2, "3,477,486.0 km²"),
    ],
)
def test_area(m2, text):
    assert card.area(m2) == text


_LANDUSE = card.Corpus(
    name="landuse",
    source="data/*.parquet",
    folder="embeddings",
    what="relevant sentences",
    unit="sentences",
    selection="distinct sentences",
    min_texts=50,
    placement="at its location",
)


def _themes(corpus=_LANDUSE):
    return card.Themes(
        corpus=corpus,
        model="org/model",
        prompt="Instruct: x\nQuery: ",
        texts=1234,
        hexagons=56,
        explained=[0.4, 0.2, 0.1],
        vectors=987,
    )


def test_themed_card_lists_the_embeddings():
    text = card.render(replace(_context(), themes=(_themes(),)))
    assert [c["config_name"] for c in DatasetCard(text).data.to_dict()["configs"]][-1] == "embeddings"
    assert "\nembeddings/train-*.parquet                 relevant sentences, one vector each" in text
    assert "`shapes`, `embeddings`." in text
    assert "\n6. **Embeddings of the relevant sentences.** [`org/model`](" in text
    assert "`embeddings` holds 987 vectors" in text
    assert "`Instruct: x\\nQuery: `" in text
    assert "$" not in text.replace("$ ", "")
    assert "\n\n\n" not in text.split("---", 2)[2].replace("```\n\n", "")


def test_themes_step_follows_the_last_method_step():
    text = card.render(replace(_context(), themes=(_themes(),)))
    assert "in 85 languages.\n6. **Embeddings of the relevant sentences.**" in text


def test_english_pca_shares_the_sentences_vectors():
    english = replace(
        _LANDUSE,
        name="english",
        what="relevant sentences in English",
        suffix="_english",
    )
    text = card.render(replace(_context(), themes=(_themes(), _themes(corpus=english))))
    # Same vectors: one file line, one config, one method step.
    assert text.count("embeddings/train-*.parquet ") == 1
    configs = [c["config_name"] for c in DatasetCard(text).data.to_dict()["configs"]]
    assert configs.count("embeddings") == 1
    assert "**Embeddings of the relevant sentences in English.**" not in text


def _without_changelog(text: str) -> str:
    """The card without its changelog, which names past versions' features."""
    head, _, tail = text.partition("## Changelog")
    return head + tail.partition("## Citation")[2]


def test_card_without_themes_has_no_embeddings():
    assert card.theme_parts(_context()) == dict.fromkeys(card.THEME_PARTS, "")
    text = _without_changelog(card.render(_context()))
    assert "embeddings" not in text
    assert "map_pca" not in text


def test_themes_template_has_every_part():
    assert tuple(card.parts(card.THEMES_TEMPLATE.read_text())) == card.THEME_PARTS


def _translation():
    return card.Translation(
        kinds=pl.DataFrame({"translation": ["nllb", "original"], "sentences": [7, 3]}),
        flags=pl.DataFrame({"flag": ["truncated"], "sentences": [1], "share": [1 / 7]}),
        distinct=6,
        languages=2,
        redetected=1,
        redetected_sentences=3,
        model="facebook/nllb-200-3.3B",
        revision="1a07f7d195896b2114afcb79b7b57ab512e7b43e",
        threshold=0.9,
    )


TRANSLATED_SNAPSHOT = Path(__file__).parents[1] / "data" / "card_translated_snapshot.md"


def test_translation_says_where_its_extra_source_languages_come_from():
    text = card.render(replace(_context(), translation=_translation()))
    assert "1 of the 2 source languages come only from 3 web sentences." in text
    assert "But a web page gives one `language` to all its sentences" in text
    assert "with a probability of 0.9 or more" in text


def test_translated_card_matches_snapshot():
    """The plain card plus the translation columns. Regenerate with ``UPDATE_SNAPSHOTS=1``."""
    text = card.render(replace(_context(), translation=_translation()))
    if os.environ.get("UPDATE_SNAPSHOTS"):
        TRANSLATED_SNAPSHOT.write_text(text)
    assert text == TRANSLATED_SNAPSHOT.read_text()
    assert DatasetCard(text).data.to_dict()["pretty_name"] == "PAMPA Corpus"
    assert "$" not in text.replace("$ ", "")


def test_translated_card_states_what_was_translated():
    text = card.render(replace(_context(), translation=_translation()))
    assert "7 sentences have an English translation, and 3 are in English already." in text
    assert "translated 7 sentences (6 distinct texts from 2 source languages)" in text
    assert "| `nllb` | 7 |" in text
    assert "| truncated | 1 | 14.3% |" in text
    assert "[revision `1a07f7d`](https://huggingface.co/facebook/nllb-200-3.3B/tree/1a07f7d" in text
    assert "| `translation_flags` | list[string] |" in text
    assert text.index("## English translations") < text.index("## Files")
    assert text.index("5. **Labels.**") < text.index("6. **English translations.**")


def test_untranslated_card_has_no_translation_text():
    text = card.render(_context())
    assert "text_en" not in text
    assert card.translation_parts(_context()) == dict.fromkeys(card.TRANSLATION_PARTS, "")


def test_translation_template_has_every_part():
    assert tuple(card.parts(card.TRANSLATION_TEMPLATE.read_text())) == card.TRANSLATION_PARTS


def _extras():
    return card.Extras(labelled=6)


EXTRAS_SNAPSHOT = Path(__file__).parents[1] / "data" / "card_extras_snapshot.md"


def _with_extras(**more):
    return replace(_context(), extras=_extras(), **more)


def test_card_with_extras_matches_snapshot():
    """The translated card plus the EUNIS labels. Regenerate with ``UPDATE_SNAPSHOTS=1``."""
    text = card.render(_with_extras(translation=_translation()))
    if os.environ.get("UPDATE_SNAPSHOTS"):
        EXTRAS_SNAPSHOT.write_text(text)
    assert text == EXTRAS_SNAPSHOT.read_text()
    assert "$" not in text.replace("$ ", "")


def test_card_with_extras_lists_and_describes_the_eunis_labels():
    text = card.render(_with_extras(translation=_translation()))
    configs = [c["config_name"] for c in DatasetCard(text).data.to_dict()["configs"]]
    assert configs.count("eunis") == 1
    assert "6 of the 7 polygons have a label." in text
    assert "\npolygons/eunis/train-*.parquet " in text
    assert text.index("## English translations") < text.index("## EUNIS labels") < text.index("## Files")


def test_card_without_extras_has_no_extras_text():
    text = _without_changelog(card.render(_context()))
    assert "EUNIS" not in text
    assert card.extras_parts(_context()) == dict.fromkeys(card.EXTRAS_PARTS, "")


def test_card_with_extras_states_the_eunis_map_license():
    text = card.render(_with_extras())
    assert "cc-by-4.0" in DatasetCard(text).data.to_dict()["license"]
    assert (
        "* EUNIS labels (`polygons/eunis`): [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)" in text
    )


def test_card_with_eunis_and_worldcover_lists_cc_by_once():
    text = card.render(_with_worldcover(extras=_extras()))
    assert DatasetCard(text).data.to_dict()["license"].count("cc-by-4.0") == 1


def test_extras_template_has_every_part():
    assert tuple(card.parts(card.EXTRAS_TEMPLATE.read_text())) == card.EXTRAS_PARTS


def _themes_on(folder):
    corpus = card.Corpus("x", "s", folder, "w", "u", "sel", 1, "p")
    return card.Themes(corpus, "m", "p", 1, 1, [])


@pytest.mark.parametrize(
    ("more", "step"),
    [
        ({}, 6),
        ({"translation": _translation()}, 7),
        ({"themes": (_themes_on("a"), _themes_on("a"), _themes_on("b"))}, 8),
        ({"translation": _translation(), "themes": (_themes_on("a"),)}, 8),
    ],
)
def test_english_step_follows_every_earlier_step(more, step):
    assert card.english_step(_with_english(**more)) == step


def _english():
    return card.English(embedded=4)


def _with_english(**more):
    return replace(_context(), english=_english(), **more)


ENGLISH_SNAPSHOT = Path(__file__).parents[1] / "data" / "card_english_snapshot.md"


def test_card_with_english_vectors_matches_snapshot():
    """The card of v1.3: translations, EUNIS labels and the English vectors. ``UPDATE_SNAPSHOTS=1``."""
    text = card.render(_with_english(translation=_translation(), extras=_extras()))
    if os.environ.get("UPDATE_SNAPSHOTS"):
        ENGLISH_SNAPSHOT.write_text(text)
    assert text == ENGLISH_SNAPSHOT.read_text()
    assert "$" not in text.replace("$ ", "")


def test_card_with_english_vectors_lists_and_describes_them():
    text = card.render(_with_english(translation=_translation(), extras=_extras()))
    assert [c["config_name"] for c in DatasetCard(text).data.to_dict()["configs"]][-1] == "embeddings_en"
    assert "7. **Embeddings of the English translations.** The same model embeds the 4 distinct" in text
    assert "\nembeddings_en/train-*.parquet " in text
    assert "keyed by `text_en_sha256`, the SHA-256 of `text_en`" in text


def test_card_without_english_vectors_has_none_of_their_text():
    assert "embeddings_en" not in _without_changelog(card.render(_with_extras()))
    assert card.english_parts(_context()) == dict.fromkeys(card.ENGLISH_PARTS, "")


def test_english_template_has_every_part():
    assert tuple(card.parts(card.ENGLISH_TEMPLATE.read_text())) == card.ENGLISH_PARTS


def _pool():
    return _themes(corpus=replace(_LANDUSE, name="english_pool", suffix="_english_pool", what="pool"))


def _plain_with_pca():
    return replace(_context(), themes=(_themes(), _pool()))


def test_pca_embed_step_says_which_texts_it_counts():
    text = card.render(_plain_with_pca())
    assert (
        "1. **Embed.** [`org/model`](https://huggingface.co/org/model) embeds the 1,234 distinct sentences."
        in text
    )


def test_pca_maps_count_distinct_texts_and_cells():
    text = card.render(_plain_with_pca())
    assert "The relevant sentences in their original languages (1,234 distinct texts, 56 H3 cells):" in text
    assert (
        "The relevant sentences in English, original and translated (1,234 distinct texts, 56 H3 cells):"
        in text
    )
    assert "These maps colour each area of the world by its kind of text." in text


def test_pca_embed_step_says_why_the_english_map_has_other_texts():
    text = card.render(_plain_with_pca())
    assert (
        "The English map uses the English ones among them, "
        "and the distinct English translations of the others. "
        "It leaves out the translations flagged `length_ratio_outlier` or `wrong_language`." in text
    )
    assert pca.DROPPED_FLAGS == ("length_ratio_outlier", "wrong_language")


def test_pca_section_has_both_maps_and_a_method():
    text = card.render(_plain_with_pca())
    assert text.count("## Maps of the text") == 1
    assert (
        "![Colour map of the relevant sentences: red, green, blue = axes 1, 2, 3](assets/map_pca.png)" in text
    )
    assert "(assets/map_pc3_english_pool.png)" in text
    assert "[PCA](https://en.wikipedia.org/wiki/Principal_component_analysis)" in text
    assert "An embedding model turns each relevant sentence into a list of numbers." in text
    assert "They explain 40.0%, 20.0% and 10.0% of the variance." in text


def test_variance_names_each_axis_share_in_order():
    assert card._variance(_themes()) == "40.0%, 20.0% and 10.0%"


def test_pca_section_is_empty_without_both_maps():
    assert card.pca_parts(_context()) == {"section": ""}
    assert card.pca_parts(replace(_context(), themes=(_themes(),))) == {"section": ""}
    assert "## Maps of the text" in card.render(_plain_with_pca())


def test_plain_card_has_no_sentence_section_maps():
    text = card.render(_plain_with_pca())
    assert "assets/map_pca.png" in text
    assert text.count("assets/map_pca.png") == 1


PCA_SNAPSHOT = Path(__file__).parents[1] / "data" / "card_pca_snapshot.md"


def test_plain_card_with_pca_matches_snapshot():
    """Every line of the plain card's Principal components section. Regenerate with ``UPDATE_SNAPSHOTS=1``."""
    text = card.render(_plain_with_pca())
    if os.environ.get("UPDATE_SNAPSHOTS"):
        PCA_SNAPSHOT.write_text(text)
    assert text == PCA_SNAPSHOT.read_text()


def test_vectors_are_described_by_their_key():
    assert (
        card.key_text("text_sha256")
        == "one per distinct text. Join them on `text_sha256`, the SHA-256 of `text`"
    )
    assert card.key_text("id") == "one per sentence. Join them on `id`"


def test_headline_counts_languages_not_their_scripts():
    partitions = [
        ("wikipedia", "srp_Cyrl"),
        ("wikipedia", "srp_Latn"),
        ("website", "fra_Latn"),
        ("website", "und_Zzzz"),
    ]
    text = card.render(replace(_context(), partitions=partitions))
    assert "**10 sentences in 2 languages about" in text
    assert "![How the corpus is made. " in text
    assert "split into sentences in 2 languages." in text
    assert "The corpus has 2 languages. Some have more than one script, so there are 3 labels." in text


def test_card_gives_one_language_count_not_the_splitters():
    assert " 85 languages" not in card.render(_context()).replace(
        "25,500 hand-labelled sentences in 85 languages", ""
    )


def test_card_ends_with_its_citation_and_links_the_assessment():
    text = card.render(_context())
    assert text.rstrip().endswith("}\n```")
    assert "\n\n## Citation\n\n```bibtex\n@misc{flandre2026pampacorpus," in text
    assert "\n\n\n## Citation" not in text
    assert "(https://huggingface.co/datasets/NoeFlandre/PAMPA-Assessment)" in text


def test_card_closes_with_considerations_licence_changelog_and_citation():
    text = card.render(_context())
    ends = ["## Considerations for using the data", "## License", "## Changelog", "## Citation"]
    assert [text.index(section) for section in ends] == sorted(text.index(s) for s in ends)
    assert "| v2.6 | 2026-12-05 |" in text


def test_the_wiki_polygon_ids_are_no_longer_a_known_issue():
    """v5.0 takes the wiki polygons from the extracts with their OpenStreetMap ids (#226, #229)."""
    text = card.render(_context())
    assert "libosmium area ids" not in text[text.index("## Considerations") : text.index("## License")]


def test_card_says_how_many_polygons_of_shapes_have_a_sentence():
    text = card.render(_context())
    assert "3 of the 7 polygons in `shapes` have text." in text
    assert "about 3 places of OpenStreetMap." in text
    assert "has_text" not in text  # v4.1 never came: no promise of a column that does not exist


def test_card_no_longer_lists_unsplit_as_a_translation_kind():
    text = card.render(replace(_context(), translation=_translation()))
    assert "`unsplit`" not in text


def _with_worldcover(**more):
    return replace(_context(), worldcover=card.WorldCover(labelled=5), **more)


def test_card_with_worldcover_lists_and_describes_its_labels():
    text = card.render(_with_worldcover(extras=_extras()))
    configs = [c["config_name"] for c in DatasetCard(text).data.to_dict()["configs"]]
    assert configs.index("eunis") + 1 == configs.index("worldcover")
    assert "5 of the 7 polygons have a label." in text
    assert "\npolygons/worldcover/train-*.parquet " in text
    assert text.index("## EUNIS labels") < text.index("## WorldCover labels") < text.index("## Files")
    assert "cc-by-4.0" in DatasetCard(text).data.to_dict()["license"]
    assert "[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)" in text


def test_card_without_worldcover_has_none_of_its_text():
    text = _without_changelog(card.render(_with_extras()))
    assert "worldcover" not in text.lower()
    assert "cc-by-4.0" not in DatasetCard(card.render(_context())).data.to_dict()["license"]
    assert card.worldcover_parts(_context()) == dict.fromkeys(card.WORLDCOVER_PARTS, "")


def test_worldcover_template_has_every_part():
    assert tuple(card.parts(card.WORLDCOVER_TEMPLATE.read_text())) == card.WORLDCOVER_PARTS


def _full():
    """Every optional part at once: Gemma, translations, both maps' labels, English vectors, both PCAs."""
    ctx = _context()
    by_source = ctx.by_source.with_columns(gemma=pl.lit(0.45), gemma_failed=pl.lit(0.05))
    return replace(
        ctx,
        by_source=by_source,
        translation=_translation(),
        extras=_extras(),
        worldcover=card.WorldCover(labelled=5),
        english=_english(),
        themes=(_themes(), _pool()),
    )


def test_every_table_and_figure_of_the_card_has_a_legend():
    for ctx in (_context(), _full()):
        assert missing_legends(card.render(ctx)) == []


SKELETON = Path(card.__file__).parent / "templates" / "card.skeleton"


def test_the_full_card_has_the_frozen_structure():
    """The full card's headings and table columns, frozen: only generated numbers change between releases.

    A section, heading or column added, renamed or dropped rewrites the skeleton in the same pull request,
    with the reason (``python -m pampa_common.skeleton write README.md SKELETON``).
    """
    assert changes(card.render(_full()), SKELETON.read_text()) == []


def test_render_refuses_a_table_or_figure_without_a_legend(tmp_path, monkeypatch):
    template = tmp_path / "card.md"
    template.write_text(
        card.TEMPLATE.read_text().replace("*Figure: sentences per language label", "Sentences")
    )
    monkeypatch.setattr(card, "TEMPLATE", template)
    with pytest.raises(ValueError, match=r"languages\.png"):
        card.render(_context())


HUB = "https://huggingface.co/datasets/me/data/tree/main"


def test_card_points_at_the_texts_the_provenance_and_the_benchmarks():
    text = card.render(replace(_context(), translation=_translation()))
    for folder in ("texts", "benchmarks/relevance"):
        assert f"[`{folder}/`]({HUB}/{folder})" in text
    assert f"[`benchmarks/translation/`]({HUB}/benchmarks/translation)" in text
    assert "datasets/NoeFlandre/osm-polygon-website-tag)" not in text
    assert "datasets/NoeFlandre/benchmark-llms-landuse-relevance" not in text
    assert "datasets/NoeFlandre/llms-xx-to-en-translation" not in text
    assert "\ntexts/<source>/<table>/train-*.parquet     the fetched pages and articles" in text
    assert "\nprovenance/                                the upstream cards, manifests and code" in text
    assert "Each folder has a README." in text
    assert "/sources/" not in text.replace("provenance/sources/", "")


def test_card_licence_covers_the_sources_and_benchmarks():
    licence = card.render(_context()).split("## License\n", 1)[1].split("\n## ", 1)[0]
    assert "Wikidata facts in `texts/wikidata/`: [CC0 1.0]" in licence
    assert "`benchmarks/`: the terms above, and the licenses of FLORES+, Tatoeba, NTREX and WMT" in licence


def test_card_links_no_satellite_repo():
    """The satellite repos are private: the card links the monorepo and ``provenance/`` only."""
    text = card.render(replace(_context(), translation=_translation()))
    satellites = ("osm-polygon-", "filter-osm-datasets", "llms-xx-to-en", "benchmark-llms-landuse")
    assert not [s for s in satellites if f"github.com/NoeFlandre/{s}" in text]
    assert "* **Code.** https://github.com/me/code" in text


def test_card_cites_the_pinned_mirror_of_the_geofabrik_extracts():
    """The polygons' upstream is a Hub dataset at a fixed revision, not only the live Geofabrik server."""
    text = card.render(_context())
    assert (
        "datasets/NoeFlandre/osm-geofabrik-raw-pbf-extracts/tree/9424ac4df21cc9c14566d1f0ab3a92d17699cf33"
        in text
    )


def test_card_lists_the_explorer_folder():
    """The Space's data is a folder of the corpus, so the card's file list names it."""
    assert "\nexplorer/ " in card.render(_context())


def test_card_describes_the_answer_column_of_the_decisions():
    labels = _labels_fields(card.render(_context()))
    assert "| `answer` | string |" in labels
    assert "`reasoned`" in labels
    assert "`direct`" in labels


def test_card_says_raw_keeps_the_full_outputs():
    labels = _labels_fields(card.render(_context()))
    assert labels.endswith("`raw/` keeps the full output of the model, with its reasoning.")


def test_card_states_the_v4_repair_and_the_rule_behind_it():
    method = card.render(_context()).split("## How it was made\n", 1)[1].split("\n## ", 1)[0]
    repair = method[method.index("**Repair (v4.0).**") :]
    assert "below the bar of the benchmark" in repair
    assert "ADR 0004" in repair


def test_changelog_starts_with_the_benchmark_reruns_then_v5_1_then_the_antimeridian_fix_then_v5_0():
    changelog = card.render(_context()).split("## Changelog\n", 1)[1]
    rows = [line for line in changelog.splitlines() if line.startswith("| v")]
    assert rows[0].startswith("| v5.2 | 2026-12-19 |")
    assert "52 runs" in rows[0]
    assert "730,445 segments" in rows[0]
    assert "releases/tag/v3.0.0" in rows[0]
    assert rows[1].startswith("| v5.1 | 2026-12-15 |")
    assert rows[2].startswith("| v5.0.1 | 2026-12-15 |")
    assert "cross the antimeridian" in rows[2]
    assert "issues/432" in rows[2]
    assert rows[3].startswith("| v5.0 | 2026-12-13 |")
    assert "built from the Geofabrik extracts" in rows[3]
    assert "which stays at v4.0.2" in rows[3]
    assert "H3 resolution 5" in rows[3]
    assert rows[4].startswith("| v4.0.2 | 2026-12-11 |")
    assert "`sources/extracts.csv`" in rows[4]
    assert rows[5].startswith("| v4.0.1 | 2026-12-11 |")


def test_translation_section_gives_the_rerun_benchmark_scores():
    text = card.render(replace(_context(), translation=_translation()))
    assert "66.4" not in text
    assert "ranks 2nd on chrF++ (62.5), 4th on COMET-22 (0.877) and 5th on MetricX-24 (3.39)" in text


def test_methodology_names_the_website_pages_kept_on_their_release_polygon():
    method = card.render(_context()).split("## How it was made\n", 1)[1].split("\n## ", 1)[0]
    assert "79 web pages (2,399 sentences) keep their v4.0.2 polygons." in method
    assert "provenance/v5/rebuild.json" in method
    assert "issues/307" in method


def test_card_says_which_sentences_have_vectors_since_v4_0():
    text = card.render(replace(_context(), themes=(_themes(themes.LANDUSE),)))
    method = text.split("## How it was made\n", 1)[1].split("\n## ", 1)[0]
    assert "Gemma labelled relevant where LFM2.5 has no answer" in method
    assert "v3.5" not in method


def test_pca_section_maps_the_current_vectors():
    text = card.render(_plain_with_pca())
    section = text[text.index("## Maps of the text") :].split("\n## ", 1)[0]
    assert "v3.5" not in section
    assert "Each H3 cell of about 250 km²" in section


def test_card_cites_the_seven_authors_in_order():
    text = card.render(_context())
    assert "author       = {Flandre, No{\\'e} Y. and Aniraj, Ananthu and Interdonato, " in text
    assert "Riffaud de Turckheim, Hugo and Beery, Sara and Lobry, Sylvain and Marcos, Diego}," in text


def test_the_labels_step_counts_come_from_the_two_rounds():
    text = card.render(_context())
    assert "| Relevant | 31,777,817 (31.8%) | 36,187,145 (36.2%) |" in text
    assert "*Table: the two labelling rounds. Shares are of the 99,887,086 sentences.*" in text


def test_a_release_without_both_rounds_prints_no_label_counts():
    assert set(card.label_counts(None).values()) == {"n/a"}


def test_card_body_has_no_semicolon():
    """Plain English, short sentences: no semicolon anywhere in the full card (Noé, 2026-12-13)."""
    body = card.render(_full()).split("---", 2)[2]
    assert ";" not in body
