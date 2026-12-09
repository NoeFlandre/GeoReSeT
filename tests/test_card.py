from pathlib import Path

from georeset_common.skeleton import missing_legends, skeleton

from xx_to_en.card import ModelScore, render, results_table, winners_table

SKELETON = Path(__file__).resolve().parents[1] / "src" / "xx_to_en" / "card.skeleton"


def test_results_table_sorts_by_volume_weighted_score_and_formats_missing_values():
    rows = [
        ModelScore("low", 40.0, 41.0, None, None, 0.0, 10),
        ModelScore("high", 50.0, 52.5, 0.851, 1.23, 0.02, 20),
    ]
    table = results_table(rows)
    assert table.index("| high |") < table.index("| low |")
    assert "52.5" in table
    assert "0.851" in table
    assert "2.0%" in table
    assert "—" in table


def test_results_table_says_so_when_there_are_no_scores():
    assert "No scores yet" in results_table([])


def test_winners_table_is_collapsible_and_sorted_by_language():
    table = winners_table({"fra_Latn": ("a", 40.0), "deu_Latn": ("b", 50.0)})
    assert table.startswith("<details>")
    assert table.index("deu_Latn") < table.index("fra_Latn")


def test_render_has_front_matter_and_sections():
    card = render("2026-11-13 14:00 CET", "R", "")
    # FLORES+ and NTREX: CC BY-SA 4.0; Tatoeba: CC BY 2.0 FR; WMT: per test set.
    assert card.startswith("---\nlicense: [cc-by-sa-4.0, cc-by-2.0, other]\n")
    for section in (
        "## Results",
        "## Method",
        "## Data",
        "## Considerations for using the data",
        "## License",
        "## Changelog",
        "## Citation",
    ):
        assert section in card
    assert "To have content removed, open a discussion on this repository." in card
    assert "## Progress" not in card
    assert "## Known gaps" not in card


def test_render_adds_trade_offs_and_split_note_only_when_given():
    card = render("now", "R", "", trade_offs="![x](plots/x.svg)", split_note="`nllb-200-3.3b`: note")
    assert card.index("`nllb-200-3.3b`") < card.index("## Trade-offs") < card.index("## Method")
    bare = render("now", "R", "")
    assert "## Trade-offs" not in bare
    assert "`nllb-200-3.3b`" not in bare


def test_the_full_card_keeps_the_frozen_structure():
    """With every optional part present, the card renders exactly the committed skeleton."""
    score = ModelScore("m", 60.0, 61.0, 0.9, 2.5, 0.05, 1000)
    card = render(
        "now",
        results_table([score]),
        winners_table({"fra_Latn": ("m", 70.0)}),
        trade_offs="X against parameters.\n\n![x](plots/x.svg)\n\n*Figure: x.*",
        split_note="`m`: note",
    )
    assert skeleton(card) == SKELETON.read_text(encoding="utf-8")
    assert missing_legends(card) == []


def test_every_table_and_figure_is_captioned():
    score = ModelScore("m", 60.0, 61.0, 0.9, 2.5, 0.05, 1000)
    table = results_table([score])
    assert table.endswith("*Table: scores per model, highest volume-weighted chrF++ first.*")
    assert "*Table: the model with the highest chrF++ in each language.*" in winners_table({"x": ("m", 1.0)})
