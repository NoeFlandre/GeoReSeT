"""Log lines of the jobs: the one place the package prints."""


def say(*parts: object) -> None:
    """Write a line to the job's log (standard output) at once, so a long job shows where it is."""
    print(*parts, flush=True)
