"""``python -m georeset_common.dispatch run CONFIG``: the dispatcher loop; ``free-gpus``: count free GPUs."""

from __future__ import annotations

import argparse
from pathlib import Path

from georeset_common.dispatch import config, oarnodes
from georeset_common.dispatch.loop import Dispatcher

STATE_DIR = Path.home() / ".cache" / "georeset-dispatch"


def parser() -> argparse.ArgumentParser:
    """Return the command line's parser: ``run CONFIG`` and ``free-gpus --site SITE``."""
    out = argparse.ArgumentParser(prog="python -m georeset_common.dispatch")
    commands = out.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="keep jobs running until the project reports nothing pending")
    run.add_argument("config", type=Path)
    run.add_argument("--dry-run", action="store_true", help="one cycle, print placements only")
    run.add_argument(
        "--state", type=Path, help="state file (default: ~/.cache/georeset-dispatch/<name>.json)"
    )
    free = commands.add_parser("free-gpus", help="count free GPUs from oarnodes output on stdin")
    free.add_argument("--site", required=True)
    return out


def main(argv: list[str] | None = None) -> None:
    """Run one command of the dispatcher's command line."""
    args = parser().parse_args(argv)
    if args.command == "free-gpus":
        print(oarnodes.run(args.site))  # noqa: T201 (a command's result on standard output)
        return
    settings = config.load(args.config)
    state = args.state or STATE_DIR / f"{settings.name}.json"
    Dispatcher(settings, state, dry_run=args.dry_run).run()
