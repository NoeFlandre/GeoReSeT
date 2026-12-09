"""Public distribution metadata and typing marker tests."""

from __future__ import annotations

import os
import subprocess
import tomllib
from pathlib import Path

import pytest


def test_project_metadata_is_public_ready() -> None:
    root = Path(__file__).parents[1]
    metadata = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert metadata["authors"] == [{"name": "Noé Flandre"}]
    assert metadata["license"] == "MIT"
    assert metadata["license-files"] == ["LICENSE"]
    assert metadata["urls"]["Source"].endswith("NoeFlandre/osm-polygon-wikidata-only")
    assert "Programming Language :: Python :: 3.12" in metadata["classifiers"]
    assert metadata["scripts"]["osm-polygon-wikidata-only"].endswith(":run")
    description = metadata["description"].lower()
    assert all(source in description for source in ("osm", "wikidata", "wikipedia", "wikivoyage"))
    assert "wikivoyage" in metadata["keywords"]


def test_package_declares_inline_typing_support() -> None:
    marker = Path(__file__).parents[1] / "src/osm_polygon_wikidata_only/py.typed"
    assert marker.is_file()


def test_hatch_force_includes_reference_existing_public_resources() -> None:
    root = Path(__file__).parents[1]
    config = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    force_include = config["tool"]["hatch"]["build"]["targets"]["wheel"]["force-include"]

    for source, target in force_include.items():
        assert (root / source).is_file(), source
        assert target.startswith("osm_polygon_wikidata_only/"), target


def test_project_uses_ty_as_its_only_static_type_checker() -> None:
    root = Path(__file__).parents[1]
    config = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    development = config["dependency-groups"]["dev"]
    locked = _locked_versions(root / "uv.lock")
    ty_floors = [
        dependency.partition(">=")[2] for dependency in development if dependency.startswith("ty>=")
    ]

    assert len(ty_floors) == 1
    assert "ty" in locked
    assert not any(dependency.startswith("mypy") for dependency in development)
    assert "mypy" not in config["tool"]

    workflow = (root / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    makefile = (root / "Makefile").read_text(encoding="utf-8")
    assert "run: make check" in workflow
    assert "uv run ty check --error-on-warning src tests scripts" in makefile
    assert "uv run mypy" not in workflow


def test_project_declares_operator_and_quality_tooling_directly() -> None:
    root = Path(__file__).parents[1]
    config = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    runtime_names = {
        dependency.split("=", 1)[0].split(">", 1)[0]
        for dependency in config["project"]["dependencies"]
    }
    development_names = {
        dependency.split("=", 1)[0].split(">", 1)[0]
        for dependency in config["dependency-groups"]["dev"]
    }

    assert len(config["dependency-groups"]["dev"]) == len(set(config["dependency-groups"]["dev"]))
    assert {"rich", "tqdm", "trackio"} <= runtime_names
    assert "typer" not in runtime_names
    assert {
        "mutmut",
        "pytest",
        "pytest-cov",
        "ruff",
        "ty",
    } <= development_names
    assert (
        config["project"]["scripts"]["osm-polygon-wikidata-only-audit-remote"]
        == "osm_polygon_wikidata_only.cli.audit_remote:main"
    )
    assert (
        config["project"]["scripts"]["osm-polygon-wikidata-only-trackio"]
        == "osm_polygon_wikidata_only.hf.trackio_snapshot:main"
    )
    assert (
        config["project"]["scripts"]["osm-polygon-wikidata-and-wikipedia-trackio"]
        == "osm_polygon_wikidata_only.hf.v2_trackio_snapshot:main"
    )
    assert config["project"]["optional-dependencies"]["sentence-splitting"] == [
        "wtpsplit[onnx-cpu]==2.2.1"
    ]
    locked = _locked_versions(Path(__file__).parents[1] / "uv.lock")
    assert config["project"]["optional-dependencies"]["sentence-splitting-gpu"] == [
        "wtpsplit[onnx-gpu]==2.2.1",
        f"onnxruntime-gpu[cuda,cudnn]=={locked['onnxruntime-gpu']}",
    ]


def _dry_run(target: str, environment: dict[str, str] | None = None) -> str:
    rendered = subprocess.run(
        ["make", "--no-print-directory", "--dry-run", target],
        cwd=Path(__file__).parents[1],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert rendered.returncode == 0, rendered.stderr
    return rendered.stdout


def test_makefile_is_the_uv_managed_quality_command_catalog() -> None:
    root = Path(__file__).parents[1]
    makefile = (root / "Makefile").read_text(encoding="utf-8")
    stages = "baseline lint type test coverage-floor architecture crap mutate smoke diff-review"

    assert f"check: {stages}" in makefile
    for target in (*stages.split(), "sync", "format", "build", "docs", "package-smoke", "audit"):
        _dry_run(target)


def test_github_actions_runs_the_canonical_gate_once() -> None:
    root = Path(__file__).parents[1]
    workflow = (root / ".github/workflows/ci.yml").read_text(encoding="utf-8")

    assert workflow.count("run: make check") == 1


def test_pre_commit_runs_fast_uv_managed_quality_hooks() -> None:
    root = Path(__file__).parents[1]
    config = (root / ".pre-commit-config.yaml").read_text(encoding="utf-8")

    assert "repo: local" in config
    assert "entry: uv run ruff check --fix" in config
    assert "entry: uv run ruff format" in config
    assert "entry: make type" in config
    assert "mypy" not in config


def test_github_actions_delegates_quality_commands_to_make() -> None:
    root = Path(__file__).parents[1]
    workflow = (root / ".github/workflows/ci.yml").read_text(encoding="utf-8")

    for line in workflow.splitlines():
        if "uses:" in line:
            ref = line.split("@", 1)[1].split()[0]
            assert len(ref) == 40, f"action not pinned to a commit SHA: {line.strip()}"
    assert "run: make check" in workflow
    assert 'MUTMUT_MAX_CHILDREN: "4"' in workflow
    for target in ("lint", "type", "test", "build"):
        assert f"run: make {target}\n" not in workflow
    assert "uv sync --frozen" not in workflow


def test_coverage_recipes_use_configured_runtime_paths(tmp_path: Path) -> None:
    runtime = tmp_path / "quality runtime"
    environment = os.environ.copy()
    environment["QUALITY_RUNTIME_DIR"] = str(runtime)
    environment["TMPDIR"] = "/var/folders/hostile"
    for name in (
        "QUALITY_REPORT_DIR",
        "QUALITY_CACHE_DIR",
        "QUALITY_TMP_DIR",
        "UV_CACHE_DIR",
    ):
        environment.pop(name, None)
    output = _dry_run("test", environment)
    assert str(runtime / "reports" / "coverage.json") in output
    assert str(runtime / "tmp" / "tests-pytest") in output
    assert "/var/folders/hostile" not in output


def test_crap_report_covers_root_and_preprocessing_sources(tmp_path: Path) -> None:
    runtime = tmp_path / "quality runtime"
    environment = os.environ.copy()
    environment["QUALITY_RUNTIME_DIR"] = str(runtime)
    for name in (
        "QUALITY_REPORT_DIR",
        "QUALITY_CACHE_DIR",
        "QUALITY_TMP_DIR",
        "UV_CACHE_DIR",
    ):
        environment.pop(name, None)
    output = _dry_run("crap", environment)
    assert "radon cc --show-closures -j src scripts" in output
    assert (
        "cd preprocessing && uv run --project .. python -m radon cc --show-closures -j src"
        in output
    )
    assert str(runtime / "reports" / "coverage.json") in output
    assert str(runtime / "reports" / "preprocessing-coverage.json") in output
    assert "crap4py" not in output


def test_grid5000_protocol_is_in_the_pure_quality_scopes() -> None:
    root = Path(__file__).parents[1]
    config = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    mutation = config["tool"]["mutmut"]["source_to_tests"]

    protocol_source = "src/osm_polygon_wikidata_only/grid5000/sentence_protocol.py"
    protocol_tests = "tests/grid5000/test_sentence_protocol.py"
    artifact_tests = "tests/grid5000/test_sentence_artifacts.py"
    assert protocol_source in mutation
    assert protocol_tests in mutation[protocol_source]
    assert artifact_tests in mutation[protocol_source]


def test_file_boundary_refactors_stay_out_of_mutation_scope() -> None:
    root = Path(__file__).parents[1]
    config = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    mutation = config["tool"]["mutmut"]["source_to_tests"]
    test_selectors = {selector for selectors in mutation.values() for selector in selectors}

    for source_path, test_path in (
        (
            "src/osm_polygon_wikidata_only/v2/comparison.py",
            "tests/v2/test_comparison.py",
        ),
        (
            "src/osm_polygon_wikidata_only/v2/sentence_checkpoints.py",
            "tests/v2/test_sentence_checkpoints.py",
        ),
        (
            "src/osm_polygon_wikidata_only/hf/_geographic/parquet_inputs.py",
            "tests/hf/test_geographic_text_coverage.py",
        ),
        (
            "src/osm_polygon_wikidata_only/hf/_dataset_stats/aggregation.py",
            "tests/hf/test_dataset_stats.py",
        ),
        ("src/osm_polygon_wikidata_only/v2/sat.py", "tests/v2/test_sat.py"),
        # `io/atomic.py` is the shared temp-sibling + `os.replace` ritual. Its
        # remaining mutable surface is keyword values that the standard library
        # and pyarrow normalize themselves -- `"UTF-8"` for `"utf-8"`, an
        # omitted `compression` for pyarrow's own snappy default -- so those
        # mutants are equivalent and no test can kill them. It stays under the
        # `crap-atomic` scope instead.
        ("src/osm_polygon_wikidata_only/io/atomic.py", "tests/io/test_atomic.py"),
    ):
        assert source_path not in mutation
        assert test_path not in test_selectors


def test_upload_retry_policy_is_in_mutation_scope() -> None:
    root = Path(__file__).parents[1]
    config = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    mutation = config["tool"]["mutmut"]["source_to_tests"]

    source = "src/osm_polygon_wikidata_only/hf/_upload_retry.py"
    assert source in mutation
    assert "tests/hf/test_upload_operation_helpers.py" in mutation[source]


def test_package_smoke_helpers_are_quality_gated() -> None:
    root = Path(__file__).parents[1]
    config = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    mutation = config["tool"]["mutmut"]["source_to_tests"]

    assert "tests/quality/test_package_smoke.py" in mutation["scripts/quality/package_smoke.py"]


def _floors(requirements: list[str]) -> dict[str, str]:
    floors: dict[str, str] = {}
    for requirement in requirements:
        name, _, rest = requirement.partition(">=")
        if rest:
            floors[name.split("[")[0].strip()] = rest.split(",")[0].strip()
    return floors


def _locked_versions(lock_path: Path) -> dict[str, str]:
    lock = tomllib.loads(lock_path.read_text(encoding="utf-8"))
    return {package["name"]: package["version"] for package in lock["package"]}


def _version_key(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split(".") if part.isdigit())


@pytest.mark.repository
@pytest.mark.parametrize("project", [".", "preprocessing"])
def test_dependency_floors_are_the_tested_locked_versions(project: str) -> None:
    """Floors must not trail uv.lock by more than the final version component."""
    root = Path(__file__).parents[1] / project
    config = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    requirements = [
        *config["project"]["dependencies"],
        *config.get("dependency-groups", {}).get("dev", []),
    ]
    locked = _locked_versions(root / "uv.lock")
    for name, floor in _floors(requirements).items():
        tested = _version_key(locked[name])
        assert _version_key(floor) <= tested, name
        assert _version_key(floor)[:2] == tested[:2], f"{name}>={floor} trails lock {tested}"


@pytest.mark.repository
def test_root_and_preprocessing_agree_on_pytest() -> None:
    root = Path(__file__).parents[1]

    def pytest_floor(path: Path) -> str:
        config = tomllib.loads(path.read_text(encoding="utf-8"))
        return _floors(config["dependency-groups"]["dev"])["pytest"]

    assert pytest_floor(root / "pyproject.toml") == pytest_floor(
        root / "preprocessing/pyproject.toml"
    )


@pytest.mark.repository
def test_dependabot_covers_actions_and_both_uv_projects() -> None:
    root = Path(__file__).parents[1]
    text = (root / ".github/dependabot.yml").read_text(encoding="utf-8")
    assert "package-ecosystem: github-actions" in text
    assert text.count("package-ecosystem: uv") == 2
    assert "directory: /preprocessing" in text
    workflow = (root / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    assert "uv lock --check" in workflow
