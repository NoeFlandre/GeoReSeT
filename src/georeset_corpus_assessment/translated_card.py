"""The root card's "Translated sentences" section and its dataset configs.

The runs on machine-translated sentences, and on the English sentences of the same
H3 cells, are spliced into the live root card: one section before the maps, and
their configs at the end of the card's config list. Every other part of the card
is left as it is, so the card's own renders and this section can both update it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

from georeset_corpus_assessment import settings
from georeset_corpus_assessment.card import LANGUAGES, markdown_table, scored
from georeset_corpus_assessment.comparison import (
    configs_for,
    results_table,
    splice_section,
)

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence

    from georeset_corpus_assessment.comparison import Variant

HEADING = "## Translated sentences"
TASKS = (("eunis", "EUNIS habitats"), ("worldcover", "WorldCover land cover"))
# The per-language files a translated run adds: the model's, and the neighbours'.
LANGUAGE_FILES = (("languages", LANGUAGES), ("languages-knn", f"knn/{LANGUAGES}"))


def translation_section(runs: Sequence[Variant], languages: Mapping[str, pl.DataFrame]) -> str:
    """Return the section: what was run, the scores per eval, and per language.

    ``runs`` holds, per eval, the translated runs, their matched English runs and
    the English runs of the whole map; ``languages`` maps a translated run's folder
    to its model's scores per source language (``languages.parquet``).
    """
    parts = [
        f"""{HEADING}

Every eval above reads sentences written in English. These runs read the others: sentences written in another language and machine-translated into English with NLLB-200 3.3B (the corpus' `text_en`). Everything else is the eval's: the yes pool of the labelling round, the sampler (round-robin over H3 cells, seed {settings.SEED}, {settings.LIMIT:,} sentences), the truth, the model, the prompt, the nearest neighbours and the scores.

Translated sentences come from other places than English ones, so each translated run has a matched run: English sentences from the same H3 cells, sampled the same way. The English runs of the whole map are repeated for reference.
"""
    ]
    for task, title in TASKS:
        members = [run for run in runs if run.task == task]
        if members:
            parts.append(_task_part(title, members, languages))
    return "\n".join(parts) + "\n"


def _task_part(title: str, members: list[Variant], languages: Mapping[str, pl.DataFrame]) -> str:
    lines = [
        f"### {title}",
        "",
        results_table(members),
        "",
        f"**In short:** {_takeaway(members)}",
    ]
    tables = _language_scores(members, languages)
    if tables:
        lines += [
            "",
            (
                "Language model, micro / macro F1 at level 1, per source language "
                f"(the most common ones; all in each folder's `{LANGUAGES}`):"
            ),
            "",
            language_table(tables),
        ]
    return "\n".join(lines) + "\n"


def _language_scores(
    members: list[Variant], languages: Mapping[str, pl.DataFrame]
) -> list[tuple[Variant, pl.DataFrame]]:
    """Return each translated run that has scores per language, with them."""
    return [
        (run, languages[run.prefix.rstrip("/")]) for run in members if run.prefix.rstrip("/") in languages
    ]


def _takeaway(members: list[Variant]) -> str:
    """Return, per labelling round, translated against matched English micro F1."""
    text = "; ".join(_comparison(run, members) for run in members if run.sentences == "translated")
    return f"{text[:1].upper()}{text[1:]}."


def _comparison(run: Variant, members: list[Variant]) -> str:
    """Return one translated run's micro F1 at level 1 against its matched run's."""
    matched = next(
        other
        for other in members
        if (other.sentences, other.labelling_round) == ("matched", run.labelling_round)
    )
    labeller = settings.LABELLER_NAMES[run.labelling_round]
    return (
        f"in the {labeller} pool, translated sentences reach micro F1 "
        f"{_level_one(run)} at level 1, English sentences of the same cells "
        f"{_level_one(matched)}"
    )


def _level_one(run: Variant) -> str:
    full = run.metrics.filter(pl.col("prefix") == run.metrics["prefix"].max())
    return scored(full.filter(pl.col("level") == 1).row(0, named=True), "micro_f1")


def language_table(tables: Sequence[tuple[Variant, pl.DataFrame]]) -> str:
    """Return one row per language and one column per translated run, at level 1."""
    order = (
        pl.concat([scores.select("language") for _, scores in tables])["language"]
        .unique(maintain_order=True)
        .to_list()
    )
    header = [
        "Language",
        *(settings.LABELLER_NAMES[run.labelling_round] for run, _ in tables),
    ]
    rows = [[f"`{language}`", *(_cell(scores, language) for _, scores in tables)] for language in order]
    return markdown_table(header, rows)


def _cell(scores: pl.DataFrame, language: str) -> str:
    row = scores.filter((pl.col("language") == language) & (pl.col("level") == 1))
    if row.is_empty():
        return "n/a"
    first = row.row(0, named=True)
    return f"{scored(first, 'micro_f1')} / {scored(first, 'macro_f1')} ({first['sentences']:,} sentences)"


def configs(runs: Sequence[Variant], paths: Collection[str]) -> str:
    """Return the configs of the translated and matched runs.

    ``paths`` are the dataset's files, so the per-language configs are given only
    where the file exists. Names are the folder path with hyphens, then the file.
    """
    lines = []
    for run in runs:
        if run.sentences == "original":
            continue
        folder = run.prefix.rstrip("/")
        lines.append(configs_for(run))
        lines += [
            f"- config_name: {folder.replace('/', '-')}-{name}\n  data_files: {folder}/{path}\n"
            for name, path in LANGUAGE_FILES
            if f"{folder}/{path}" in paths
        ]
    return "".join(lines)


def splice(readme: str, section: str, config_lines: str) -> str:
    """Return the live card with the section before its maps and the configs added.

    The configs go at the end of the card's config list, replacing earlier configs
    of the same names, so a second splice changes nothing.
    """
    names = {_name(entry) for entry in _entries(config_lines)}
    end = readme.index("\n---\n", 4) + len("\n---\n")
    front, body = readme[:end], readme[end:]
    start = front.index(CONFIGS) + len(CONFIGS)
    entries = _entries(front[start:])
    kept = "".join(entry for entry in entries if _name(entry) not in names)
    rest = front[start + len("".join(entries)) :]
    return front[:start] + kept + config_lines + rest + splice_section(body, section)


CONFIGS = "configs:\n"


def _name(entry: str) -> str:
    """Return the name of a config entry."""
    return entry.removeprefix("- config_name: ").split("\n", 1)[0]


def _entries(text: str) -> list[str]:
    """Return the config entries that open ``text``, each with all its lines."""
    entries: list[str] = []
    for line in text.splitlines(keepends=True):
        if line.startswith("- "):
            entries.append(line)
        elif line.startswith("  ") and entries:
            entries[-1] += line
        else:
            break
    return entries
