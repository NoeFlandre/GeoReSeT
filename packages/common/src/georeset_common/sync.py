"""Write the files that every GeoReSeT repository shares, from the version of this package it pins.

A repository lists them in its ``pyproject.toml``, each path it holds mapped to the shared file's name:

```toml
[tool.georeset-common.files]
"scripts/g5k/image.sh" = "image.sh"
"docs/abaca.md" = "abaca.md"
```

``python -m georeset_common.sync`` writes them; ``--check`` writes nothing and exits 1 when one is missing
or differs, so CI catches a file edited in place. Edit them here, in GeoReSeT-common, never in a repository.
"""

import sys
import tomllib
from importlib.resources import files
from pathlib import Path

SHARED = ("abaca.md", "encoder.py", "image.sh", "mkdocs.base.yml")


def shared(name: str) -> str:
    """The text of the shared file ``name``, as this version of the package ships it."""
    return files("georeset_common").joinpath("files", name).read_text(encoding="utf-8")


def targets(root: Path) -> dict[Path, str]:
    """The files the repository at ``root`` takes from this package: its path to the shared file's name."""
    config = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    table = config.get("tool", {}).get("georeset-common", {}).get("files", {})
    unknown = sorted(set(table.values()) - set(SHARED))
    if unknown:
        raise ValueError(f"not a shared file: {', '.join(unknown)} (shared: {', '.join(SHARED)})")
    return {Path(path): name for path, name in table.items()}


def drift(root: Path) -> list[Path]:
    """The listed files that are missing under ``root`` or differ from the shared text."""
    return [
        path
        for path, name in targets(root).items()
        if not (root / path).is_file() or (root / path).read_text(encoding="utf-8") != shared(name)
    ]


def write(root: Path) -> list[Path]:
    """Write every listed file that drifted, scripts executable; return the paths written."""
    written = drift(root)
    names = targets(root)
    for path in written:
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(shared(names[path]), encoding="utf-8")
        if path.suffix == ".sh":
            target.chmod(0o755)
    return written


def main(argv: list[str]) -> int:
    """Entry point: ``python -m georeset_common.sync [--check]``, run at the repository's root."""
    root = Path.cwd()
    if "--check" in argv:
        stale = drift(root)
        for path in stale:
            print(f"{path} differs from GeoReSeT-common: run `python -m georeset_common.sync`")
        return int(bool(stale))
    for path in write(root):
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
