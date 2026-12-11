"""``g5k-dispatch run CONFIG``: the dispatcher loop; ``g5k-dispatch free-gpus``: count free GPUs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from g5k_dispatch import config, oarnodes
from g5k_dispatch.loop import Dispatcher

STATE_DIR = Path.home() / ".cache" / "g5k-dispatch"


def parser() -> argparse.ArgumentParser:
    out = argparse.ArgumentParser(prog="g5k-dispatch")
    commands = out.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="keep jobs running until the project reports nothing pending")
    run.add_argument("config", type=Path)
    run.add_argument("--dry-run", action="store_true", help="one cycle, print placements only")
    run.add_argument("--state", type=Path, help="state file (default: ~/.cache/g5k-dispatch/<name>.json)")
    free = commands.add_parser("free-gpus", help="count free GPUs from oarnodes output on stdin")
    free.add_argument("--site", required=True)
    return out


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    if args.command == "free-gpus":
        print(oarnodes.run(args.site))
        return
    settings = config.load(args.config)
    state = args.state or STATE_DIR / f"{settings.name}.json"
    Dispatcher(settings, state, dry_run=args.dry_run).run()


if __name__ == "__main__":
    main(sys.argv[1:])
