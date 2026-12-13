"""Each pool folder lists its files, by method, with what each holds."""

from georeset_corpus_assessment.layout import FILES, LLM_METRICS, LLM_PREDICTIONS, files_section

COLUMNS = "| Column | Meaning |\n|---|---|\n| `id` | Sentence id |"


def test_the_files_are_listed_in_layout_order_with_what_they_hold() -> None:
    section = files_section([LLM_METRICS, "extra.csv", "README.md", LLM_PREDICTIONS])

    rows = [line for line in section.splitlines() if line.startswith("| `")]
    assert rows == [
        f"| `README.md` | {FILES['README.md']} |",
        f"| `{LLM_PREDICTIONS}` | {FILES[LLM_PREDICTIONS]} |",
        f"| `{LLM_METRICS}` | {FILES[LLM_METRICS]} |",
        "| `extra.csv` |  |",  # a file the layout does not know comes last, undescribed
    ]
    assert section.startswith("## Files\n\n")
    assert section.rstrip().endswith("*Table: one row per file of this folder, with what it holds.*")


def test_the_answer_columns_follow_the_files_with_their_own_legend() -> None:
    section = files_section(["README.md"], COLUMNS)

    assert section.index("| `README.md` |") < section.index(
        f"The columns of `{LLM_PREDICTIONS}`:\n\n{COLUMNS}"
    )
    assert section.rstrip().endswith("*Table: one row per column of the language model's answers.*")
