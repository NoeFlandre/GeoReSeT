"""Rebuild the dataset card from the files in the dataset, save it, and upload it as README.md.

uv run xx2en card              # write docs/dataset_card.md and upload it
uv run xx2en card --no-upload
"""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from georeset_common.skeleton import changes, missing_legends
from huggingface_hub import CommitOperationAdd, HfApi, snapshot_download

from xx_to_en.card import ModelScore, render, results_table, winners_table
from xx_to_en.cli import Project
from xx_to_en.languages import corpus_languages
from xx_to_en.plots import Point, tradeoff_svg, wins_svg
from xx_to_en.report import per_language_winner, volume_weighted_mean
from xx_to_en.tables import read_table

ROOT = Path(__file__).resolve().parents[2]
REPO = "NoeFlandre/llms-xx-to-en-translation"
# The card's frozen structure: its headings and table columns. A new section, heading or column rewrites this
# file in the same pull request, with the reason (`python -m georeset_common.skeleton write README.md ...`).
SKELETON = Path(__file__).with_name("card.skeleton")
FAILURE_FLAGS = ("empty", "repetition_loop", "length_ratio_outlier", "untranslated_copy", "wrong_language")
SCORE_COLUMNS = ("corpus_lang", "chrf_pp", "comet22", "metricx24", *FAILURE_FLAGS)


def score_rows() -> dict[str, list[dict]]:
    """Every score record, by model: the ``scores/`` folder is downloaded once, then read locally."""
    root = Path(snapshot_download(repo_id=REPO, repo_type="dataset", allow_patterns="scores/**"))
    rows: dict[str, list[dict]] = defaultdict(list)
    for path in sorted((root / "scores").rglob("*.parquet")):
        rows[path.relative_to(root / "scores").parts[0]].extend(read_table(path, SCORE_COLUMNS))
    return rows


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def summarize(
    project: Project, rows: dict[str, list[dict]]
) -> tuple[list[ModelScore], dict[str, tuple[str, float]], int]:
    """Per-model scores. Overall chrF++ uses only the languages every scored model covers, so scopes match."""
    volumes = corpus_languages(project.inventory.corpus_rows)
    per_language = {model: _language_means(records) for model, records in rows.items()}
    common = set.intersection(*(set(lm) for lm in per_language.values())) if per_language else set()
    summaries = [
        _model_score(model, records, per_language[model], common, volumes) for model, records in rows.items()
    ]
    return summaries, _winners(per_language), len(common)


def _language_means(records: list[dict]) -> dict[str, float]:
    by_lang: dict[str, list[float]] = defaultdict(list)
    for record in records:
        by_lang[record["corpus_lang"]].append(record["chrf_pp"])
    return {lang: sum(v) / len(v) for lang, v in by_lang.items()}


def _model_score(
    model: str, records: list[dict], language_means: dict[str, float], common: set[str], volumes: dict
) -> ModelScore:
    return ModelScore(
        model=model,
        chrf_pp=mean([r["chrf_pp"] for r in records]) or 0.0,
        overall_chrf_pp=_overall_chrf(language_means, common, volumes),
        comet22=_metric_mean(records, "comet22"),
        metricx24=_metric_mean(records, "metricx24"),
        failure_rate=_failure_rate(records),
        segments=len(records),
    )


def _overall_chrf(language_means: dict[str, float], common: set[str], volumes: dict) -> float:
    common_scores = {lang: language_means[lang] for lang in common}
    return volume_weighted_mean(common_scores, volumes) if common_scores else 0.0


def _metric_mean(records: list[dict], key: str) -> float | None:
    return mean([r[key] for r in records if r.get(key) is not None])


def _failure_rate(records: list[dict]) -> float:
    return sum(any(r.get(flag) for flag in FAILURE_FLAGS) for r in records) / len(records)


def _winners(per_language: dict[str, dict[str, float]]) -> dict[str, tuple[str, float]]:
    if not per_language:
        return {}
    best = per_language_winner(per_language)
    return {lang: (model, per_language[model][lang]) for lang, model in best.items()}


TRADE_OFFS = (
    ("volume_chrf", "Volume-weighted chrF++", "overall_chrf_pp", True, 1),
    ("comet22", "COMET-22", "comet22", True, 3),
    ("metricx24", "MetricX-24", "metricx24", False, 2),
)
PLOTS_BASE = f"https://huggingface.co/datasets/{REPO}/resolve/main"


def split_note(project: Project) -> str:
    """One line per enabled model whose shards are cut into parts, so its totals count parts."""
    return "\n\n".join(
        f"`{name}`: {benchmark} shards are cut into parts of {size} languages, because the 8-language "
        f"shards did not finish within the one-hour job limit; its {benchmark} total counts parts."
        for name, model in project.models.items()
        if model.enabled
        for benchmark, size in model.split_shards.items()
    )


def trade_off_plots(summaries: list[ModelScore], project: Project) -> tuple[str, dict[str, str]]:
    """Markdown that embeds one trade-off plot per metric, and the SVG files behind it by repository path."""
    lines: list[str] = []
    files: dict[str, str] = {}
    for slug, title, field, higher_is_better, decimals in TRADE_OFFS:
        points = _trade_off_points(summaries, project, field)
        svg = tradeoff_svg(title, points, higher_is_better, decimals)
        if not svg:
            continue
        path = f"plots/{slug}.svg"
        files[path] = svg
        lines.append(
            f"{title} of each model against its total parameter count.\n\n"
            f"![{title} against parameters]({PLOTS_BASE}/{path})\n\n"
            f"*Figure: {title} against parameters; the red line is the Pareto frontier.*"
        )
    return "\n\n".join(lines), files


def wins_plot(
    summaries: list[ModelScore], winners: dict[str, tuple[str, float]]
) -> tuple[str, dict[str, str]]:
    """Markdown that embeds the best-per-language bar chart, and its SVG file by repository path."""
    counts = Counter(model for model, _ in winners.values())
    ordered = sorted(((s.model, counts.get(s.model, 0)) for s in summaries), key=lambda item: -item[1])
    svg = wins_svg("Best model per language", ordered)
    if not svg:
        return "", {}
    path = "plots/best_per_language.svg"
    markdown = (
        "Each bar counts the languages where a model has the highest chrF++ of all scored models.\n\n"
        f"![Languages where each model is best]({PLOTS_BASE}/{path})\n\n"
        "*Figure: how many languages each model is best in, by chrF++.*"
    )
    return markdown, {path: svg}


def _trade_off_points(summaries: list[ModelScore], project: Project, field: str) -> list[Point]:
    return [
        Point(s.model, project.models[s.model].params_b, getattr(s, field))
        for s in summaries
        if getattr(s, field) is not None
    ]


class CardStructureError(RuntimeError):
    """The rendered card leaves the frozen skeleton, or holds a table or figure without intro and caption."""


def _check_structure(card: str) -> None:
    """Raise unless ``card`` keeps the frozen skeleton and every table and figure has its legend."""
    unlegended = [f"no legend: {line}" for line in missing_legends(card)]
    if found := changes(card, SKELETON.read_text(encoding="utf-8")) + unlegended:
        raise CardStructureError("\n".join(found))


def run(no_upload: bool) -> None:
    project = Project(ROOT / "configs", ROOT / "data" / "benchmark_inventory.json")
    summaries, winners, common_count = summarize(project, score_rows())
    updated = datetime.now().strftime("%Y-%m-%d %H:%M CET")
    trade_offs, plot_files = trade_off_plots(summaries, project)
    wins_md, wins_files = wins_plot(summaries, winners)
    plot_files.update(wins_files)
    card = render(
        updated,
        _results_section(summaries, common_count),
        "\n\n".join(part for part in (wins_md, winners_table(winners)) if part),
        trade_offs=trade_offs,
        split_note=split_note(project),
    )
    _check_structure(card)
    out = ROOT / "docs" / "dataset_card.md"
    _write_local(out, card, plot_files)
    print(f"wrote {out.relative_to(ROOT)}; scored models: {len(summaries)}; plots: {len(plot_files)}")
    if not no_upload:
        _upload(out, plot_files, updated)
        print("uploaded README.md")


def _results_section(summaries: list[ModelScore], common_count: int) -> str:
    note = (
        f"Overall chrF++ uses the {common_count} languages every scored model covers.\n\n"
        if summaries
        else ""
    )
    return note + results_table(summaries)


def _write_local(out: Path, card: str, plot_files: dict[str, str]) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(card, encoding="utf-8")
    for path, svg in plot_files.items():
        local = ROOT / "docs" / path
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_text(svg, encoding="utf-8")


def _upload(out: Path, plot_files: dict[str, str], updated: str) -> None:
    """The card and its plots in one commit."""
    operations = [
        CommitOperationAdd(path_in_repo=path, path_or_fileobj=svg.encode("utf-8"))
        for path, svg in plot_files.items()
    ]
    operations.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(out)))
    HfApi().create_commit(
        repo_id=REPO,
        repo_type="dataset",
        operations=operations,
        commit_message=f"Update dataset card ({updated})",
    )
