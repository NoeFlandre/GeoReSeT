# 0004. Frontend tools use the standard library only

Status: Accepted (2026-12-08)

## Context

The job scripts and the person watching the captions use the Grid'5000 frontends, which have the system
Python and no project environment. Everything else runs as a `python -m georeset_photos` command inside a job.

## Decision

- `g5k.oar` (the `oarsub` lines), `g5k.models` (the captioner settings), `g5k.worksite` and `g5k.status` (the
  progress report) import the standard library only, with the package's own small modules. They run as
  `PYTHONPATH=<code>/src python3 -m georeset_photos.g5k.<module>`.
- They stay out of the main command line, which needs third-party packages.
- An import contract keeps third-party packages out of these modules and what they import.

## Consequences

- Job scripts and the progress report work on any frontend with no install.
- There are two entry styles: the command line in jobs, and these modules on frontends. Each module's docstring
  gives its usage.
