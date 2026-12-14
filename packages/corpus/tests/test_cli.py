import json
from pathlib import Path

import polars as pl
from typer.testing import CliRunner

from georeset import cli, hub
from georeset.build import stage
from georeset.publish import report

runner = CliRunner()


def test_stems_default_lists_polygon_files(monkeypatch):
    files = frozenset(
        {
            "sources/wiki/polygons/b-latest.parquet",
            "sources/wiki/polygons/a-latest.parquet",
            "polygons/x.parquet",
        }
    )
    monkeypatch.setattr(stage.hub, "revision", {cli.REPO: "r"}.__getitem__)
    monkeypatch.setattr(stage.hub, "list_files", lambda repo, rev: {(cli.REPO, "r"): files}[(repo, rev)])
    assert cli._stems(None) == ["a-latest", "b-latest"]
    assert cli._stems(["z-latest"]) == ["z-latest"]


def test_run_chains_every_step(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(stage, "tasks", lambda sources, stems: calls.append(("tasks", stems)) or [])
    monkeypatch.setattr(stage, "stage", lambda todo, work, d, t: calls.append(("stage", d, t)))
    for name in ("build_meta", "build_shards"):
        monkeypatch.setattr(cli.pipeline, name, lambda *a, name=name: calls.append((name,)))
    monkeypatch.setattr(report, "build_card", lambda *a: calls.append(("card",)) or "README.md")
    monkeypatch.setattr(
        hub, "publish", lambda out, repo, private: calls.append(("publish", repo, private)) or "url"
    )
    args = ["run", "--work", str(tmp_path / "w"), "--out", str(tmp_path / "o"), "--region", "x-latest"]
    result = runner.invoke(cli.app, [*args, "--publish", "--downloads", "5", "--workers", "2"])
    assert result.exit_code == 0, result.output
    assert calls == [
        ("tasks", ["x-latest"]),
        ("stage", 5, 2),
        ("build_meta",),
        ("build_shards",),
        ("card",),
        ("publish", cli.REPO, False),
    ]


def test_run_without_publish(tmp_path, monkeypatch):
    published = []
    monkeypatch.setattr(stage, "tasks", lambda *a: [])
    monkeypatch.setattr(stage, "stage", lambda *a: None)
    monkeypatch.setattr(cli.pipeline, "build_meta", lambda *a: None)
    monkeypatch.setattr(cli.pipeline, "build_shards", lambda *a: None)
    monkeypatch.setattr(report, "build_card", lambda *a: "README.md")
    monkeypatch.setattr(hub, "publish", lambda *a: published.append(a))
    result = runner.invoke(cli.app, ["run", "--work", str(tmp_path), "--region", "x"])
    assert result.exit_code == 0, result.output
    assert published == []


def test_translate_commands_call_their_jobs(tmp_path, monkeypatch, capsys):

    calls = []
    monkeypatch.setattr(cli, "Bucket", lambda: "bucket")
    monkeypatch.setattr(
        cli.translation,
        "plan_all",
        lambda scratch, workers, unit, rev: calls.append(("plan", scratch, workers, unit, rev)),
    )
    monkeypatch.setattr(cli.hub, "pull_request_revision", lambda repo, pr: f"{repo}#{pr}")
    monkeypatch.setattr(cli.fill, "fill_all", lambda pr, b, o, s: calls.append(("fill", pr, b, o, s)) or 4)
    monkeypatch.setattr(cli.recheck, "recheck_all", lambda s, w: calls.append(("recheck", s, w)) or "url")
    monkeypatch.setattr(cli.translation, "pending", lambda bucket: f"pending {bucket}")
    monkeypatch.setattr(cli.translation, "translate", lambda s, o, b: calls.append(("work", s, o, b)) or 3)
    monkeypatch.setattr(cli.translation, "assemble_all", lambda o, w, s: calls.append(("assemble", o, w, s)))
    monkeypatch.setattr(
        report, "build_card", lambda layout, repo: calls.append(("card", repo)) or "README.md"
    )
    monkeypatch.setattr(cli.translation, "upload_model", lambda f, b: calls.append(("model", f, b)))
    monkeypatch.setattr(cli.translation, "propose", lambda o: f"pr {o}")
    monkeypatch.setattr(cli.next_release, "finalize", lambda n, tag, b: calls.append(("finalize", n, tag, b)))
    runner = CliRunner()
    assert (
        runner.invoke(
            cli.app, ["translate-plan", "--scratch", "s", "--workers", "2", "--unit", "a"]
        ).exit_code
        == 0
    )
    assert runner.invoke(cli.app, ["translate-plan", "--pr", "8"]).exit_code == 0
    assert runner.invoke(cli.app, ["translate-fill", "--pr", "8"]).output == "4 files filled\n"
    assert runner.invoke(cli.app, ["translate-recheck", "--scratch", "s", "--workers", "3"]).output == "url\n"
    assert runner.invoke(cli.app, ["translate-pending"]).output == "pending bucket\n"
    work = runner.invoke(cli.app, ["translate-work", "--scratch", "s", "--offset", "7", "--minutes", "2"])
    assert work.output == "3 shards translated\n"
    assert (
        runner.invoke(cli.app, ["translate-assemble", "--work", "w", "--out", "o", "--scratch", "s"]).output
        == "README.md\npr o\n"
    )
    assert runner.invoke(cli.app, ["translate-upload-model", "m"]).exit_code == 0
    assert runner.invoke(cli.app, ["translate-finalize", "--pr", "3"]).exit_code == 0
    assert calls == [
        ("plan", Path("s"), 2, ["a"], None),
        ("plan", Path("/tmp/georeset-plan"), 8, None, f"{cli.REPO}#8"),
        ("fill", 8, "bucket", Path("/tmp/georeset-out"), Path("/tmp/georeset-assemble")),
        ("recheck", Path("s"), 3),
        ("work", Path("s"), 7, 120.0),
        ("assemble", Path("o"), Path("w"), Path("s")),
        ("card", cli.REPO),
        ("model", Path("m"), "bucket"),
        ("finalize", 3, "v1.1", "bucket"),
    ]


def test_embed_commands_call_their_jobs(monkeypatch):
    calls = []
    monkeypatch.setattr(cli, "Bucket", lambda bucket_id: f"bucket {bucket_id}")
    monkeypatch.setattr(
        cli.embedding, "plan", lambda pr, s, b, f: calls.append(("plan", pr, s, b, f)) or {"n": 5}
    )
    monkeypatch.setattr(cli.embedding, "pending", lambda bucket: f"pending {bucket}")
    monkeypatch.setattr(cli.embedding, "work", lambda s, o, b: calls.append(("work", s, o, b)) or 3)
    monkeypatch.setattr(cli.embedding, "fill", lambda pr, s, b, f: calls.append(("fill", pr, s, b, f)))
    runner = CliRunner()
    bucket = f"bucket {cli.embedding.BUCKET}"
    assert runner.invoke(cli.app, ["embed-plan", "--pr", "4"]).output == '{\n  "n": 5\n}\n'
    assert runner.invoke(cli.app, ["embed-pending"]).output == f"pending {bucket}\n"
    work = runner.invoke(cli.app, ["embed-work", "--scratch", "s", "--offset", "7", "--minutes", "2"])
    assert work.output == "3 shards embedded\n"
    assert runner.invoke(cli.app, ["embed-work"]).exit_code == 0
    assert runner.invoke(cli.app, ["embed-fill", "--pr", "4", "--folder", "embeddings"]).exit_code == 0
    assert runner.invoke(cli.app, ["embed-fill", "--pr", "4", "--folder", "other"]).exit_code == 2
    assert calls == [
        ("plan", 4, Path("/tmp/georeset-embed-plan"), bucket, cli.embedding.FOLDERS),
        ("work", Path("s"), 7, 120.0),
        ("work", Path("/tmp/georeset-embed"), 0, 3000.0),
        ("fill", 4, Path("/tmp/georeset-embed-fill"), bucket, ("embeddings",)),
    ]


def test_pca_commands_call_their_jobs(monkeypatch):

    calls = []
    monkeypatch.setattr(cli, "Bucket", lambda bucket_id: f"bucket {bucket_id}")
    monkeypatch.setattr(cli.pca, "compute", lambda n, s, w, b: calls.append(("compute", n, s, w, b)))
    monkeypatch.setattr(cli.pca, "propose", lambda o, w, b: calls.append(("propose", o, w, b)) or "pr")
    monkeypatch.setattr(cli.pca, "render", lambda n, o, w, b: calls.append(("render", n, o, w, b)))
    runner = CliRunner()
    bucket = f"bucket {cli.pca.BUCKET}"
    assert (
        runner.invoke(cli.app, ["pca-compute", "--pr", "31", "--scratch", "s", "--work", "w"]).exit_code == 0
    )
    assert runner.invoke(cli.app, ["pca-propose", "--out", "o", "--work", "w"]).output == "pr\n"
    assert runner.invoke(cli.app, ["card-render", "--pr", "27", "--out", "o", "--work", "w"]).exit_code == 0
    assert calls == [
        ("compute", 31, Path("s"), Path("w"), bucket),
        ("propose", Path("o"), Path("w"), bucket),
        ("render", 27, Path("o"), Path("w"), bucket),
    ]


def test_reshard_command_calls_its_job(monkeypatch):
    calls = []
    monkeypatch.setattr(cli.reshard, "run", lambda *a: calls.append(a) or ["train-00000-of-00002.parquet"])
    result = runner.invoke(
        cli.app, ["reshard", "--folder", "embeddings", "--target-mb", "250", "--work", "w"]
    )
    assert result.output == "train-00000-of-00002.parquet\n"
    assert calls == [(cli.REPO, "embeddings", Path("w"), 250_000_000)]


def test_regroup_command_calls_its_job(monkeypatch):
    calls = []
    monkeypatch.setattr(
        cli.regroup, "run", lambda *a, **k: calls.append((a, k)) or ["train-00000-of-00002.parquet"]
    )
    result = runner.invoke(cli.app, ["regroup", "--folder", "embeddings", "--pr", "34", "--work", "w"])
    assert result.output == "train-00000-of-00002.parquet\n"
    assert calls == [((cli.REPO, "embeddings", Path("w")), {"pr": 34})]


def test_multipolygons_command_prints_its_pull_request(monkeypatch):
    calls = []
    monkeypatch.setattr(cli.multipolygons, "run", lambda *a: calls.append(a) or 37)
    result = runner.invoke(cli.app, ["multipolygons", "--work", "w"])
    assert result.output == "37\n"
    assert calls == [(cli.REPO, Path("w"))]


def test_repair_commands_call_their_jobs(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(hub, "open_pull_request", lambda repo, title: calls.append(("open", repo)) or 9)
    monkeypatch.setattr(cli.repair, "shard", lambda *a: calls.append(("shard", *a)))
    monkeypatch.setattr(
        cli.repair,
        "benchmark",
        lambda modes, scratch, cut_only, limit, running, draft: {
            "modes": modes,
            "cut": cut_only,
            "limit": limit,
            "running": running,
            "draft": draft,
        },
    )
    assert runner.invoke(cli.app, ["repair-open"]).output == "9\n"
    args = [
        "repair-shard",
        "--pr",
        "9",
        "--index",
        "1",
        "--count",
        "4",
        "--round",
        "gemma4",
        "--scratch",
        str(tmp_path),
    ]
    assert runner.invoke(cli.app, args).exit_code == 0
    assert calls == [("open", cli.REPO), ("shard", "gemma4", 1, 4, 9, tmp_path)]
    scored = runner.invoke(
        cli.app, ["repair-benchmark", "--mode", "gemma4", "--mode", "gemma4-direct", "--cut-only"]
    )
    assert json.loads(scored.output) == {
        "modes": ["gemma4", "gemma4-direct"],
        "cut": True,
        "limit": None,
        "running": 64,
        "draft": False,
    }
    canary = ["repair-benchmark", "--mode", "gemma4", "--limit", "2000", "--draft"]
    canary += ["--max-running-requests", "0"]
    scored = runner.invoke(cli.app, canary)
    assert json.loads(scored.output) == {
        "modes": ["gemma4"],
        "cut": False,
        "limit": 2000,
        "running": None,  # 0: the engine's own
        "draft": True,
    }


def test_repair_residual_calls_its_job(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(cli.repair, "residual", lambda *a: calls.append(("residual", *a)))
    residual = [
        "repair-residual",
        "--pr",
        "9",
        "--round",
        "gemma4",
        "--round",
        "lfm25",
        "--scratch",
        str(tmp_path),
    ]
    assert runner.invoke(cli.app, residual).exit_code == 0
    assert calls == [("residual", 9, ["gemma4", "lfm25"], 0, 1, tmp_path)]


def test_leftovers_commands_call_their_jobs(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(cli.leftovers, "plan", lambda *a: calls.append(("plan", *a)))
    monkeypatch.setattr(cli.leftovers, "shard", lambda *a: calls.append(("shard", *a)))
    assert runner.invoke(cli.app, ["leftovers-plan", "--pr", "9", "--scratch", str(tmp_path)]).exit_code == 0
    args = ["leftovers-shard", "--round", "gemma4", "--pr", "9", "--index", "1", "--count", "4"]
    assert runner.invoke(cli.app, [*args, "--scratch", str(tmp_path)]).exit_code == 0
    assert calls == [("plan", 9, tmp_path), ("shard", "gemma4", 1, 4, 9, tmp_path)]


def test_sources_extracts_reads_the_pinned_corpus_and_snapshot(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(hub, "revision_of", lambda repo, ref: f"{repo}@{ref}")
    monkeypatch.setattr(
        hub, "snapshot", lambda repo, rev, dest, patterns: calls.append((rev, dest, patterns))
    )
    written = []
    monkeypatch.setattr(
        cli.extracts,
        "write",
        lambda sources, index, out: written.append((sources, index, out)) or pl.DataFrame({"x": range(1158)}),
    )
    result = runner.invoke(cli.app, ["sources-extracts", "--out", "e.csv", "--ref", "v4.0", "--work", "w"])
    assert result.exit_code == 0, result.output
    assert calls == [
        (
            f"{cli.REPO}@v4.0",
            Path("w/corpus"),
            [
                "sources/description/manifests/*",
                "sources/website/manifests/sources.json",
                "sources/wiki/manifests/processed_pbfs.json",
            ],
        ),
        (f"{cli.geofabrik.EXTRACTS}@{cli.geofabrik.EXTRACTS_REVISION}", Path("w"), ["extracts.csv"]),
    ]
    assert result.output == "1,158 records to e.csv\n"
    assert written == [(Path("w/corpus"), Path("w/extracts.csv"), Path("e.csv"))]


def test_text_lengths_reads_texts_at_the_revision_and_writes_the_json(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(cli.lengths, "main", lambda *a: calls.append(a) or a[1])
    out = tmp_path / "lengths.json"
    result = runner.invoke(cli.app, ["text-lengths", "--revision", "refs/pr/31", "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert calls == [("refs/pr/31", out, Path("/tmp/georeset-text-lengths"))]


def test_texts_tidy_tidies_texts_at_v5_and_prints_the_pull_request(monkeypatch):
    calls = []
    monkeypatch.setattr(cli.texts, "publish", lambda *a: calls.append(a) or "https://pr")
    result = runner.invoke(cli.app, ["texts-tidy"])
    assert result.exit_code == 0, result.output
    assert calls == [("v5.0", Path("/tmp/georeset-texts"))]
    assert result.output == "https://pr\n"


def test_harmonise_prints_the_job_report(tmp_path, monkeypatch):
    monkeypatch.setattr(cli.harmonise, "run", lambda pr, work: {"pr": pr, "work": work.name})
    result = runner.invoke(cli.app, ["harmonise", "--pr", "31", "--work", str(tmp_path / "w")])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == {"pr": 31, "work": "w"}
