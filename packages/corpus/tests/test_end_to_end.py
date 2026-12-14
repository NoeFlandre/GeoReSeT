"""The whole pipeline on a tiny corpus: ``georeset run --publish`` from the downloads to a dry-run push.

Only the network is replaced: the upstream repos by two small sources (a few hundred sentences in three
regions), and the Hub by an API that records what it is sent. Everything in between runs as on Grid'5000:
staging, polygons and documents, rows, shards, the card, the data contracts and the upload units.
"""

import random
from pathlib import Path

import polars as pl
import pytest
import shapely
from huggingface_hub import DatasetCard
from typer.testing import CliRunner, Result

from georeset import cli, contracts, hub
from georeset.build import release, stage
from georeset.publish import card as card_module
from georeset.sources.base import Source, Staged

REGIONS = {"italy-latest": (42.0, 12.5), "centro-latest": (43.0, 12.0), "kenya-latest": (0.0, 37.9)}
DOCS = 30  # per source and region
SENTENCES = 4  # per document: 2 sources x 3 regions x 30 documents x 4 sentences = 720 sentences

SHAPE = shapely.to_wkb(shapely.box(0, 0, 1, 1))  # a Polygon: the shapes writer makes it a MultiPolygon


def _staged(source: str, stem: str) -> Staged:
    """A region of ``source``: a polygon per document, each document with ``SENTENCES`` labelled ones."""
    rng = random.Random(f"{source}{stem}")  # noqa: S311  a seeded corpus, the same on every run
    lat, lon = REGIONS[stem]
    ids = [f"way/{list(REGIONS).index(stem) * 1000 + i}" for i in range(DOCS)]
    docs = [f"{source}:{stem}:{i}" for i in range(DOCS)]
    polygons = pl.DataFrame(
        {
            "polygon_id": ids,
            "name": [f"place {i}" for i in range(DOCS)],
            "osm_tag": "landuse=farmland",
            "lat": [lat + rng.uniform(-0.5, 0.5) for _ in ids],
            "lon": [lon + rng.uniform(-0.5, 0.5) for _ in ids],
            "area_m2": [rng.uniform(1e3, 1e6) for _ in ids],
            "geometry": SHAPE,
        }
    )
    n = DOCS * SENTENCES
    sentences = pl.DataFrame(
        {
            "source": source if source == "website" else "wikipedia",
            "doc_key": [doc for doc in docs for _ in range(SENTENCES)],
            "position": [i % SENTENCES for i in range(n)],
            "text": [
                f"Fields and orchards around {doc}, sentence {i}." for i, doc in enumerate(docs * SENTENCES)
            ],
            "label": [rng.choice(["yes", "yes", "no", "failed"]) for _ in range(n)],
            "failure_reason": None,
            "language": rng.choice(["ita_Latn", "eng_Latn"]),
            "url": "https://example.org",
        },
        schema_overrides={"position": pl.Int32, "failure_reason": pl.String},
    )
    links = pl.DataFrame({"doc_key": docs, "polygon_id": ids})
    return Staged(polygons=polygons, links=links, sentences=sentences)


def _source(name: str) -> Source:
    def transform(local: dict[str, Path]) -> Staged:
        return _staged(name, local["region"].read_text())

    return Source(name, lambda stem: {"region": f"{stem}.txt"}, transform)


class _DryRunApi:
    """Records the pushes instead of making them."""

    def __init__(self) -> None:
        self.pushed: list[tuple[str, Path]] = []

    def create_repo(self, repo_id, **options):
        return f"https://huggingface.co/datasets/{repo_id}"

    def upload_folder(self, *, folder_path, path_in_repo, **options):
        self.pushed.append((path_in_repo, folder_path))

    def create_commit(self, *, operations, **options):
        self.pushed += [(op.path_in_repo, op.path_or_fileobj) for op in operations]


@pytest.fixture
def dry_run(tmp_path, monkeypatch) -> _DryRunApi:
    upstream = tmp_path / "upstream"
    upstream.mkdir()
    for stem in REGIONS:
        (upstream / f"{stem}.txt").write_text(stem)
    monkeypatch.setattr(cli, "SOURCES", (_source("wiki"), _source("website")))
    monkeypatch.setattr(stage.hub, "revision", lambda repo: "0" * 40)
    monkeypatch.setattr(
        stage.hub,
        "list_files",
        lambda repo, rev: frozenset(f"sources/{n}/{s}.txt" for n in ("wiki", "website") for s in REGIONS),
    )
    monkeypatch.setattr(stage.hub, "download", lambda repo, path, rev, dest: upstream / Path(path).name)
    api = _DryRunApi()
    monkeypatch.setattr(hub, "HfApi", lambda: api)
    return api


def _run(tmp_path: Path) -> Result:
    work, out = tmp_path / "work", tmp_path / "out"
    regions = [arg for stem in REGIONS for arg in ("--region", stem)]
    return CliRunner().invoke(cli.app, ["run", "--work", str(work), "--out", str(out), *regions, "--publish"])


def test_a_tiny_corpus_goes_from_the_downloads_to_a_dry_run_push(tmp_path, dry_run, monkeypatch):
    said = []
    monkeypatch.setattr(hub, "say", said.append)
    result = _run(tmp_path)
    assert result.exit_code == 0, result.output
    out = tmp_path / "out"
    units = hub.upload_units(out)
    assert [path for path, _ in dry_run.pushed] == [*units, "README.md", "CITATION.cff"]
    assert said[0].startswith(f"committed {units[0]} to ")
    assert said[0].endswith(f" (1/{len(units)})")
    assert len(said) == len(units) + 1
    assert said[-1].startswith("committed the card and its citation to ")
    assert contracts.problems(out) == []
    rows = pl.read_parquet(out / "data" / "*" / "*" / "*.parquet")
    unlabelled = pl.read_parquet(out / "unlabelled" / "*.parquet")
    assert rows.height + unlabelled.height == 2 * len(REGIONS) * DOCS * SENTENCES
    assert set(rows["source"]) == {"website", "wikipedia"}
    assert set(rows["region"]) == {"centro", "italy", "kenya"}
    card = DatasetCard((out / "README.md").read_text())
    assert card.data.to_dict()["pretty_name"] == "GeoReSeT Corpus"
    assert f"**{rows.height:,} sentences" in card.text
    assert release.REPO in card.text
    assert f'version: "{card_module.version()}"' in (out / "CITATION.cff").read_text()


def test_a_tiny_corpus_that_breaks_its_contracts_is_never_pushed(tmp_path, dry_run, monkeypatch):
    stage_region = stage.write_staged

    def twice(staged: Staged, out: Path) -> None:  # a staging bug: every sentence written twice
        sentences = pl.concat([staged.sentences, staged.sentences])
        stage_region(Staged(staged.polygons, staged.links, sentences), out)

    monkeypatch.setattr(stage, "write_staged", twice)
    result = _run(tmp_path)
    assert isinstance(result.exception, contracts.ContractError)
    assert "unlabelled: id: " in str(result.exception)
    assert dry_run.pushed == []
