from pathlib import Path

import pytest

from georeset_common import skeleton as module
from georeset_common.skeleton import changes, skeleton

CARD = """---
license: cc-by-4.0
configs:
- config_name: all
---

# A dataset of 1,234 rows

Some prose that may change with the data: 1,234 rows from 12 sources.

## Fields

| Field | Type | Description |
|---|---|---|
| `id` | string | the row |

```python
# a comment, not a heading
| not | a table |
```

### Rows per source

| Source | Rows (2026) |
|--:|--:|
| wikipedia | 3 |

<details><summary>More</summary>

## Changelog

</details>
"""


def test_the_skeleton_is_the_headings_and_table_columns_in_order():
    assert skeleton(CARD) == (
        "# A dataset of N rows\n"
        "## Fields\n"
        "| Field | Type | Description |\n"
        "### Rows per source\n"
        "| Source | Rows (N) |\n"
        "## Changelog\n"
    )


def test_numbers_prose_and_table_rows_leave_the_skeleton_unchanged():
    changed = CARD.replace("1,234", "98,765").replace("12 sources", "3 sources").replace("| 3 |", "| 40 |")
    assert skeleton(changed) == skeleton(CARD)


@pytest.mark.parametrize(
    "edit",
    [
        ("## Fields", "## Columns"),  # a renamed heading
        ("### Rows per source", "## Rows per source"),  # a heading moved up a level
        ("| Field | Type | Description |", "| Field | Description |"),  # a column dropped
    ],
)
def test_a_structural_edit_changes_the_skeleton(edit):
    assert skeleton(CARD.replace(*edit)) != skeleton(CARD)


def test_a_card_matching_its_snapshot_has_no_changes():
    assert changes(CARD, skeleton(CARD)) == []


def test_changes_are_a_diff_from_the_snapshot_to_the_card():
    found = changes(CARD.replace("## Fields", "## Columns"), skeleton(CARD))
    assert "-## Fields" in found
    assert "+## Columns" in found


def test_write_then_check_a_snapshot(tmp_path: Path, capsys):
    card, snapshot = tmp_path / "README.md", tmp_path / "card.skeleton"
    card.write_text(CARD, encoding="utf-8")

    assert module.main(["write", str(card), str(snapshot)]) == 0
    assert snapshot.read_text(encoding="utf-8") == skeleton(CARD)
    assert module.main(["check", str(card), str(snapshot)]) == 0

    card.write_text(CARD.replace("## Fields", "## Columns"), encoding="utf-8")
    assert module.main(["check", str(card), str(snapshot)]) == 1
    assert "+## Columns" in capsys.readouterr().out
