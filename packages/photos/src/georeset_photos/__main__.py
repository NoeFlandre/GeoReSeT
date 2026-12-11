"""Run the command line: `python -m georeset_photos <command>`, the same as `georeset-photos <command>`."""

from georeset_photos.cli import app

if __name__ == "__main__":  # pragma: no cover
    app(prog_name="georeset-photos")
