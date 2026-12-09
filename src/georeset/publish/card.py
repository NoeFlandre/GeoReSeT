"""Render the dataset card (README.md) from computed stats."""

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from importlib.resources import files
from importlib.resources.abc import Traversable
from pathlib import PurePosixPath
from string import Template
from typing import Any

import polars as pl
from georeset_common.skeleton import missing_legends

from georeset.build.release import EXPLORER_SPACE
from georeset.label import attach
from georeset.normalize.languages import UNDETERMINED
from georeset.publish import geo

TEMPLATE = files("georeset.publish").joinpath("templates/card.md")
TRANSLATION_TEMPLATE = files("georeset.publish").joinpath("templates/translation.md")
TRANSLATION_PARTS = ("headline", "quickstart", "fields", "section", "files", "method", "license")
PCA_TEMPLATE = files("georeset.publish").joinpath("templates/pca.md")
EXTRAS_TEMPLATE = files("georeset.publish").joinpath("templates/extras.md")
EXTRAS_PARTS = ("files", "section")
EXTRAS_FOLDERS = ("embeddings", "polygons_labels_shares")
WORLDCOVER_TEMPLATE = files("georeset.publish").joinpath("templates/worldcover.md")
WORLDCOVER_PARTS = ("files", "section", "license")
ENGLISH_TEMPLATE = files("georeset.publish").joinpath("templates/english.md")
ENGLISH_PARTS = ("files", "method")
THEMES_TEMPLATE = files("georeset.publish").joinpath("templates/themes.md")
THEME_PARTS = ("files", "method")
_PART = re.compile(r"^<!-- (\w+) -->\n", re.MULTILINE)
_BLOCKS = re.compile(r"\n[ \t]*\n")
_CAPTION = ("*Figure:", "*Table:")
# What cannot introduce a table or figure: a heading, HTML, another table, figure or caption.
_NOT_INTRO = ("#", "<", "|", "![", *_CAPTION)


def fmt(n: int) -> str:
    """An integer with thousands separators."""
    return f"{n:,}"


def pct(x: float) -> str:
    """A share as a percentage with one decimal."""
    return f"{x:.1%}"


HECTARE, KM2 = 10_000, 1_000_000  # in m²


def area(m2: float) -> str:
    """Readable area: m² below a hectare, hectares below a km², then km²."""
    if m2 < HECTARE:
        return f"{m2:,.0f} m²"
    if m2 < KM2:
        return f"{m2 / HECTARE:,.1f} ha"
    return f"{m2 / KM2:,.1f} km²"


Column = tuple[str, Callable[[Any], str]]


def _line(cells: list[str]) -> str:
    return f"| {' | '.join(cells)} |"


def _align(formatter: Callable[[Any], str]) -> str:
    return "---" if formatter is str else "---:"


def table(df: pl.DataFrame, columns: dict[str, Column]) -> str:
    """Markdown table; text columns left-aligned, the rest right-aligned."""
    specs = list(columns.values())
    header = [_line([head for head, _ in specs]), f"|{'|'.join(_align(f) for _, f in specs)}|"]
    rows = (_line([f(row[c]) for c, (_, f) in columns.items()]) for row in df.iter_rows(named=True))
    return "\n".join([*header, *rows])


def _config(name: str, path: str) -> dict[str, Any]:
    return {"config_name": name, "data_files": [{"split": "train", "path": path}]}


POLYGONS_DIR = "polygons/shapes"


def configs(rounds: tuple[str, ...]) -> list[dict[str, Any]]:
    """One config per kind of table: ``sentences`` (default), ``unlabelled``, one per round, ``shapes``.

    A round's config is ``labels_`` and its model's slug (``lfm25-dspark-p2fb4856`` is ``labels_lfm25``).
    Languages and sources are columns of ``sentences``, and folders of ``data/``, not configs.
    """
    return [
        {**_config("sentences", "data/*/*/*.parquet"), "default": True},
        _config("unlabelled", "unlabelled/*.parquet"),
        *(_config(f"labels_{r.split('-')[0]}", f"labels/{r}/decisions.parquet") for r in rounds),
        _config("shapes", f"{POLYGONS_DIR}/*.parquet"),
    ]


def folder_configs(paths: tuple[str, ...]) -> list[dict[str, Any]]:
    """One config per folder, named by its last segment (``labels/<round>/embeddings`` is ``embeddings``)."""
    return [_config(PurePosixPath(path).name, f"{path}/*.parquet") for path in paths]


_SIZES = [
    (10**3, "n<1K"),
    (10**4, "1K<n<10K"),
    (10**5, "10K<n<100K"),
    (10**6, "100K<n<1M"),
    (10**7, "1M<n<10M"),
    (10**8, "10M<n<100M"),
    (10**9, "100M<n<1B"),
]


def size_category(n: int) -> str:
    """Hugging Face ``size_categories`` bucket of ``n`` rows."""
    return next((label for bound, label in _SIZES if n < bound), "1B<n<10B")


def hero_alt(languages: int) -> str:
    """The alt text of the hero image (drawn by tools/hero), with the corpus' ``languages`` count."""
    return (
        "How the corpus is made: OpenStreetMap polygons link to websites, description tags and Wikipedia / "
        f"Wikivoyage articles; their text is split into sentences in {fmt(languages)} languages; LFM2.5 and "
        "Gemma label each sentence for land-use relevance, NLLB translates it to English and Harrier "
        "embeds it; the corpus is published on the Hub, each sentence tied to its polygon"
    )


def _language_counts(languages: list[str]) -> dict[str, str]:
    """The card's ``languages`` (ISO codes, scripts ignored) and ``labels`` (language-script codes)."""
    labels = [lang for lang in languages if lang != UNDETERMINED]
    return {"languages": f"{fmt(len(iso_codes(labels)))} languages", "labels": fmt(len(labels))}


def iso_codes(languages: list[str]) -> list[str]:
    """The distinct ISO codes of ``languages``, without the undetermined one, sorted."""
    return sorted({lang.split("_")[0] for lang in languages if lang != UNDETERMINED})


@dataclass(frozen=True)
class Corpus:
    """The texts of one embeddings PCA, where their vectors live, and what its outputs are called."""

    name: str
    source: str  # parquet glob of the texts in the dataset repo
    folder: str  # of the dataset repo holding the vectors
    what: str  # the texts, plural
    unit: str  # what a hexagon's texts are counted in
    selection: str  # which texts, for the methodology
    min_texts: int  # per hexagon
    placement: str  # where a text counts on the map, for the card
    only_language: str = ""  # keep only the texts in this language; empty: all
    # Column the vectors are keyed by: ``id``, or ``text_sha256`` (one vector per distinct text).
    key: str = "id"
    suffix: str = ""  # of its maps


@dataclass(frozen=True)
class Themes:
    """The PCA of one corpus' embeddings per display cell (``themes``)."""

    corpus: Corpus
    model: str
    prompt: str
    texts: int
    hexagons: int
    explained: list[float]


@dataclass(frozen=True)
class Translation:
    """The English translations: rows per ``translation`` kind and per failed check, and the model."""

    kinds: pl.DataFrame  # translation, sentences
    flags: pl.DataFrame  # flag, sentences, share (of the translated sentences)
    distinct: int  # texts sent to the model
    languages: int  # NLLB source languages
    redetected: (
        int  # of those, only in website sentences GlotLID v4 read as another language than their page's
    )
    redetected_sentences: int  # the sentences translated from those
    model: str
    revision: str
    threshold: float


@dataclass(frozen=True)
class Extras:
    """The polygons' EUNIS labels (``polygons/eunis``) and the relevant sentences' vectors."""

    labelled: int  # polygons with a EUNIS label


@dataclass(frozen=True)
class WorldCover:
    """The polygons' ESA WorldCover labels (``polygons/worldcover``)."""

    labelled: int  # polygons with a WorldCover label


@dataclass(frozen=True)
class English:
    """The vectors of the English translations (``embeddings_en``)."""

    embedded: int  # distinct translations with a vector
    model: str
    prompt: str
    tokens: int  # longest input, in tokens


@dataclass(frozen=True)
class Context:
    """Everything the dataset card template needs, computed from the release."""

    repo_id: str
    by_source: pl.DataFrame
    continents: pl.DataFrame
    unlabelled: pl.DataFrame
    partitions: list[tuple[str, str]]
    polygons: int
    areas: pl.DataFrame
    sources: dict[str, str]
    code_url: str
    themes: tuple[Themes, ...] = ()
    translation: Translation | None = None
    extras: Extras | None = None
    english: English | None = None
    worldcover: WorldCover | None = None


def _bold_total(df: pl.DataFrame, column: str) -> pl.DataFrame:
    return df.with_columns(
        pl.when(pl.col(column) == "total").then(pl.lit("**total**")).otherwise(pl.col(column)).alias(column)
    )


def _total(ctx: Context) -> dict[str, Any]:
    return ctx.by_source.filter(pl.col("source") == "total").row(0, named=True)  # pragma: no mutate (one row)


TITLE = "GeoReSeT Corpus"
TOP_LANGUAGES = 20  # bars of the language chart
# The source table's label shares: relevant, then no answer; LFM2.5's, then Gemma's when the release has it.
LFM_SHARES: dict[str, Column] = {
    "landuse": ("Relevant (LFM2.5)", pct),
    "lfm_failed": ("No answer (LFM2.5)", pct),
}
GEMMA_SHARES: dict[str, Column] = {
    "gemma": ("Relevant (Gemma)", pct),
    "gemma_failed": ("No answer (Gemma)", pct),
}
_SHARE_ORDER = ("landuse", "gemma", "lfm_failed", "gemma_failed")
LICENSES = ("odbl", "cc-by-sa-4.0", "other")
TAGS = ("openstreetmap", "land-use", "land-cover", "geospatial", "multilingual")
EUNIS_DIR = "polygons/eunis"
WORLDCOVER_DIR = "polygons/worldcover"
WORLDCOVER_LICENSE = "cc-by-4.0"


def vectors_path(folder: str) -> str:
    """Where a folder of vectors sits in the repo: top-level, keyed by text."""
    return folder


def _folders(ctx: Context) -> tuple[str, ...]:
    """Folders beyond the corpus' own: PCA vectors, EUNIS labels and vectors, WorldCover labels, English."""
    pca = (vectors_path(themes.corpus.folder) for themes in ctx.themes)
    extras = (vectors_path("embeddings"), EUNIS_DIR) if ctx.extras else ()
    worldcover = (WORLDCOVER_DIR,) if ctx.worldcover else ()
    english = (vectors_path("embeddings_en"),) if ctx.english else ()
    return tuple(dict.fromkeys((*pca, *extras, *worldcover, *english)))


def _has_gemma(ctx: Context) -> bool:
    return "gemma" in ctx.by_source.columns


def _shares(ctx: Context) -> dict[str, Column]:
    shares = LFM_SHARES | (GEMMA_SHARES if _has_gemma(ctx) else {})
    return {name: shares[name] for name in _SHARE_ORDER if name in shares}


def _by_source(ctx: Context) -> pl.DataFrame:
    """``by_source`` with ``lfm_failed``: LFM2.5's failures (in ``unlabelled``) over the rows plus them."""
    failed = ctx.unlabelled.select("source", "failed")
    return (
        ctx.by_source.join(failed, on="source", how="left")
        .with_columns(
            lfm_failed=pl.col("failed").fill_null(0) / (pl.col("sentences") + pl.col("failed").fill_null(0))
        )
        .drop("failed")
    )


def _configs(ctx: Context) -> list[dict[str, Any]]:
    """The card's configs: the corpus' own tables, then the folders beyond them."""
    rounds = (attach.CURRENT, attach.GEMMA) if _has_gemma(ctx) else (attach.CURRENT,)
    return configs(rounds) + folder_configs(_folders(ctx))


def _config_names(ctx: Context) -> str:
    """The configs as the Files section lists them, e.g. ```sentences` (default), `unlabelled```."""
    names = (f"`{c['config_name']}`" + (" (default)" if c.get("default") else "") for c in _configs(ctx))
    return ", ".join(names)


def _front_matter(ctx: Context) -> str:
    meta = {
        "license": [*LICENSES, *((WORLDCOVER_LICENSE,) if ctx.worldcover else ())],
        "pretty_name": TITLE,
        "language": iso_codes([lang for _, lang in ctx.partitions]),
        "task_categories": ["text-classification"],
        "tags": list(TAGS),
        "size_categories": [size_category(_total(ctx)["sentences"])],
        "configs": _configs(ctx),
    }
    # JSON is valid YAML: no YAML dependency, no quoting surprises.
    return "\n".join(f"{key}: {json.dumps(value)}" for key, value in meta.items())


def pinned(repo: str, rev: str) -> str:
    """Markdown link to a dataset repo at one commit."""
    return f"[`{repo}` @ `{rev[:7]}`](https://huggingface.co/datasets/{repo}/tree/{rev})"


def parts(text: str) -> dict[str, str]:
    """Named parts of a template split on ``<!-- name -->`` lines, without their final newline."""
    pieces = _PART.split(text)
    pairs = zip(pieces[1::2], pieces[2::2], strict=True)  # pragma: no mutate (split pairs are always even)
    return {name: body.removesuffix("\n") for name, body in pairs}


def _fill(template: Traversable, values: dict[str, str]) -> dict[str, str]:
    """Each named part of ``template``, its ``$name`` placeholders replaced by ``values``."""
    return {name: Template(body).substitute(values) for name, body in parts(template.read_text()).items()}


_COLOURS = ("red", "green", "blue")


# Method steps are list items, one per line; the other parts carry their own separators.
_THEME_JOINS = {"method": "\n"}
# Where descriptions start in the card's Files block.
_FILES_COLUMN = 43


def _files_cell(path: str) -> str:
    """A file line's path, padded to the column of its description (one space when the path is longer)."""
    return path.ljust(_FILES_COLUMN) if len(path) < _FILES_COLUMN else path + " "


def key_text(key: str) -> str:
    """How the card says a folder of vectors is keyed and joined."""
    if key == "text_sha256":
        return (
            "one row per distinct text keyed by `text_sha256`, the SHA-256 (hex) of `text`; "
            "hash `text` to join them to the sentences"
        )
    return f"with their `{key}`; join on `{key}` for the rest"


def _theme_values(themes: Themes, step: int) -> dict[str, str]:
    corpus = themes.corpus
    folder = vectors_path(corpus.folder)
    return {
        "themes_model": themes.model,
        "themes_prompt": themes.prompt.replace("\n", "\\n"),
        "themes_texts": fmt(themes.texts),
        "themes_min": fmt(corpus.min_texts),
        "themes_what": corpus.what,
        "themes_unit": corpus.unit,
        "themes_selection": corpus.selection,
        "themes_placement": corpus.placement,
        "themes_resolution": str(geo.CELL_RESOLUTION),
        "themes_folder": corpus.folder,
        "themes_key_text": key_text(corpus.key),
        "themes_files": _files_cell(f"{folder}/train-*.parquet"),
        "themes_step": str(step),
    }


def _rendered_themes(ctx: Context) -> list[tuple[Themes, dict[str, str], bool]]:
    """Each PCA, the themes template's parts filled in for it, and whether its vectors are new.

    A PCA on vectors an earlier one already uses (a subset of them) gets no file, config or method step.
    """
    first = _themes_first(ctx)
    folders: dict[str, int] = {}  # each vectors folder and its method step, in order
    rendered = []
    for themes in ctx.themes:
        new = themes.corpus.folder not in folders
        step = folders.setdefault(themes.corpus.folder, first + len(folders))
        values = _theme_values(themes, step)
        rendered.append((themes, _fill(THEMES_TEMPLATE, values), new))
    return rendered


def theme_parts(ctx: Context) -> dict[str, str]:
    """The PCAs' files and method steps (empty strings without any)."""
    return _shared_parts([filled for _, filled, new in _rendered_themes(ctx) if new])


def _shared_parts(rendered: list[dict[str, str]]) -> dict[str, str]:
    """Files and method steps of the PCAs with vectors of their own, joined."""
    return {
        name: _THEME_JOINS.get(name, "").join(filled[name] for filled in rendered) for name in THEME_PARTS
    }


def _code(text: str) -> str:
    return f"`{text}`"


def _kind(translation: Translation, kind: str) -> int:
    return int(translation.kinds.filter(pl.col("translation") == kind)["sentences"].sum())


def _translation_values(ctx: Context, translation: Translation) -> dict[str, str]:
    return {
        "repo_id": ctx.repo_id,
        "code_url": ctx.code_url,
        "translated": fmt(_kind(translation, "nllb")),
        "original": fmt(_kind(translation, "original")),
        "distinct": fmt(translation.distinct),
        "languages": fmt(translation.languages),
        "redetected": fmt(translation.redetected),
        "redetected_sentences": fmt(translation.redetected_sentences),
        "threshold": f"{translation.threshold:g}",
        "model_url": f"https://huggingface.co/{translation.model}",
        "model_tree": f"https://huggingface.co/{translation.model}/tree/{translation.revision}",
        "model_short": translation.revision[:7],
        "kinds": table(
            translation.kinds, {"translation": ("`translation`", _code), "sentences": ("Sentences", fmt)}
        ),
        "flags": table(
            translation.flags,
            {"flag": ("Check", str), "sentences": ("Sentences", fmt), "share": ("Share of translated", pct)},
        ),
    }


def translation_parts(ctx: Context) -> dict[str, str]:
    """The translation columns' text, or empty strings for a card without them."""
    if ctx.translation is None:
        return dict.fromkeys(TRANSLATION_PARTS, "")
    return _fill(TRANSLATION_TEMPLATE, _translation_values(ctx, ctx.translation))


def extras_parts(ctx: Context) -> dict[str, str]:
    """The EUNIS labels' text, or empty strings for a card without them."""
    if ctx.extras is None:
        return dict.fromkeys(EXTRAS_PARTS, "")
    values = {
        "labelled": fmt(ctx.extras.labelled),
        "polygons": fmt(ctx.polygons),
        "shares_path": EUNIS_DIR,
        "files_cell": _files_cell(f"{EUNIS_DIR}/train-*.parquet"),
    }
    return _fill(EXTRAS_TEMPLATE, values)


def worldcover_parts(ctx: Context) -> dict[str, str]:
    """The WorldCover labels' text, or empty strings for a card without them."""
    if ctx.worldcover is None:
        return dict.fromkeys(WORLDCOVER_PARTS, "")
    values = {
        "labelled": fmt(ctx.worldcover.labelled),
        "polygons": fmt(ctx.polygons),
        "path": WORLDCOVER_DIR,
        "files_cell": _files_cell(f"{WORLDCOVER_DIR}/train-*.parquet"),
    }
    return _fill(WORLDCOVER_TEMPLATE, values)


def _themes_first(ctx: Context) -> int:
    """The step of the first PCA's method: after the six common steps and the translations."""
    return 7 + bool(ctx.translation)


def english_step(ctx: Context) -> int:
    """The English vectors' method step: after the PCAs' (one per folder of vectors)."""
    return _themes_first(ctx) + len({themes.corpus.folder for themes in ctx.themes})


def english_parts(ctx: Context) -> dict[str, str]:
    """The English vectors' text, or empty strings for a card without them."""
    if ctx.english is None:
        return dict.fromkeys(ENGLISH_PARTS, "")
    english = ctx.english
    values = {
        "embedded": fmt(english.embedded),
        "model": english.model,
        "prompt": english.prompt.replace("\n", "\\n"),
        "tokens": fmt(english.tokens),
        "code_url": ctx.code_url,
        "step": str(english_step(ctx)),
        "english_path": vectors_path("embeddings_en"),
    }
    return _fill(ENGLISH_TEMPLATE, values)


def _pca_table(theme: Themes) -> str:
    """Each axis: its colour and variance."""
    axes = pl.DataFrame(
        {
            "axis": [f"{i} ({_COLOURS[i - 1]})" for i in range(1, len(theme.explained) + 1)],
            "share": list(theme.explained),
        }
    )
    return table(axes, {"axis": ("Axis", str), "share": ("Variance", pct)})


def _pca_block(theme: Themes) -> str:
    """One corpus' colour map, its table, and each axis' own map, each with its legend."""
    suffix, what = theme.corpus.suffix, theme.corpus.what
    axes = [
        f"![Axis {i} ({_COLOURS[i - 1]})](assets/map_pc{i}{suffix}.png)"
        for i in range(1, len(theme.explained) + 1)
    ]
    return "\n".join(
        [
            f"![Colour map of the {what}: red, green, blue = axes 1, 2, 3](assets/map_pca{suffix}.png)",
            "",
            (
                "*Figure: each H3 cell's colour mixes its scores on axes 1 (red), 2 (green) and 3 (blue); "
                "cells of a similar colour have similar text.*"
            ),
            "",
            "How much of the differences between places each axis captures:",
            "",
            _pca_table(theme),
            "",
            "*Table: the share of variance of each axis.*",
            "",
            "<details>",
            "<summary>Each axis on its own</summary>",
            "",
            "Each cell's score on one axis, from negative to positive:",
            "",
            *axes,
            "",
            (
                f"*Figure: each cell's score on axes 1 to {len(axes)}, top to bottom, on a diverging colour "
                "scale centred on 0 and clipped at both ends.*"
            ),
            "",
            "</details>",
        ]
    )


def pca_parts(ctx: Context) -> dict[str, str]:
    """The Principal components section, with both PCA maps; empty without them."""
    by_name = {theme.corpus.name: theme for theme in ctx.themes}
    if not {"landuse", "english_pool"} <= by_name.keys():
        return {"section": ""}
    landuse, pool = by_name["landuse"], by_name["english_pool"]
    values = {
        "model": landuse.model,
        "model_url": f"https://huggingface.co/{landuse.model}",
        "texts": fmt(landuse.texts),
        "selection": landuse.corpus.selection,
        "pool_texts": fmt(pool.texts),
        "hexagons": fmt(landuse.hexagons),
        "pool_hexagons": fmt(pool.hexagons),
        "min_texts": fmt(landuse.corpus.min_texts),
        "cell_area": geo.cell_area_km2(),
        "landuse_block": _pca_block(landuse),
        "pool_block": _pca_block(pool),
    }
    return {"section": Template(PCA_TEMPLATE.read_text()).substitute(values)}


_OPTIONAL = {
    "pca": pca_parts,
    "translation": translation_parts,
    "extras": extras_parts,
    "worldcover": worldcover_parts,
    "english": english_parts,
    "themes": theme_parts,
}


def _optional_parts(ctx: Context) -> dict[str, str]:
    """``<section>_<part>`` template values of each optional section (empty strings when absent)."""
    return {
        f"{section}_{name}": text for section, made in _OPTIONAL.items() for name, text in made(ctx).items()
    }


METHOD_PARTS = ("translation_method", "themes_method", "english_method")


def _method_steps(parts: dict[str, str]) -> str:
    """The method steps, one per line; a part with nothing in it (no translations) leaves none."""
    return "\n".join(parts.get(name, "") for name in METHOD_PARTS if parts.get(name, ""))


def _lacks_legend(before: str, block: str, after: str) -> bool:
    """Whether ``block`` is a table or figure without an intro ``before`` it or a caption ``after`` it."""
    exhibit = block.startswith(("|", "!["))
    return exhibit and (before.startswith(_NOT_INTRO) or not after.startswith(_CAPTION))


def _body(text: str) -> str:
    """``text`` without its YAML front matter."""
    return text.partition("\n---\n")[2] if text.startswith("---\n") else text


def missing_legends(text: str) -> list[str]:
    """The first line of each table or figure of ``text`` without an intro before it or a caption after it.

    A legend is the paragraph just before (not a heading, HTML or another exhibit) and an italic
    ``*Figure: …*`` or ``*Table: …*`` caption just after. Figures on adjacent lines share one legend.
    """
    blocks = [block.strip() for block in _BLOCKS.split(_body(text)) if block.strip()]
    edges = ["#", *blocks, ""]  # nothing before the first block introduces it
    return [
        block.splitlines()[0]
        for before, block, after in zip(edges[:-2], blocks, edges[2:], strict=True)
        if _lacks_legend(before, block, after)
    ]


def render(ctx: Context) -> str:
    """The dataset card, rendered from its template; every table and figure must carry a legend."""
    text = _render(ctx)
    if missing := missing_legends(text):
        raise ValueError(f"tables or figures without an intro sentence and a caption: {missing}")
    return text


def _render(ctx: Context) -> str:
    """The dataset card, rendered from its template."""
    total = _total(ctx)
    template = Template(TEMPLATE.read_text())
    languages = sorted({lang for _, lang in ctx.partitions})
    optional = _optional_parts(ctx)
    return template.substitute(
        optional | {"method_steps": _method_steps(optional)},
        front_matter=_front_matter(ctx),
        title=TITLE,
        hero_alt=hero_alt(len(iso_codes(languages))),
        repo_id=ctx.repo_id,
        polygons_dir=POLYGONS_DIR,
        labels_dir=f"labels/{attach.CURRENT}",
        config_names=_config_names(ctx),
        polygons_files=_files_cell(f"{POLYGONS_DIR}/train-*.parquet"),
        sentences=fmt(total["sentences"]),
        polygons=fmt(ctx.polygons),
        **_language_counts(languages),
        regions=fmt(total["regions"]),
        cell_area=geo.cell_area_km2(),
        top_languages=TOP_LANGUAGES,
        example_language="fra_Latn" if "fra_Latn" in languages else languages[0],
        by_source=table(
            _bold_total(_by_source(ctx), "source"),
            {
                "source": ("Source", str),
                "sentences": ("Sentences", fmt),
                "words": ("Words", fmt),
                "polygons": ("Polygons", fmt),
                "languages": ("Languages", fmt),
                "regions": ("Regions", fmt),
            }
            | _shares(ctx),
        ),
        continents=table(
            ctx.continents,
            {
                "continent": ("Continent", str),
                "sentences": ("Sentences", fmt),
                "polygons": ("Linked polygons", fmt),
            },
        ),
        areas=table(
            ctx.areas,
            {
                "p10": ("10%", area),
                "p25": ("25%", area),
                "p50": ("Median", area),
                "p75": ("75%", area),
                "p90": ("90%", area),
            },
        ),
        unlabelled=table(
            _bold_total(ctx.unlabelled, "source"),
            {"source": ("Source", str), "failed": ("`failed`", fmt), "unsplit": ("`unsplit`", fmt)},
        ),
        sources="\n".join(f"   * {pinned(repo, rev)}" for repo, rev in ctx.sources.items()),
        code_url=ctx.code_url,
        explorer_space=EXPLORER_SPACE,
    )
