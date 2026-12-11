# 0004. Frontend tools use the standard library only

Status: Accepted (2026-12-08)

## Context

The controller runs on a Grid'5000 frontend and drives the queue of every other site over ssh. Frontends have
the system Python, with no project environment and no container runtime. Everything else in the package is a
`georeset-assess` command run inside the container image.

## Decision

- `siteops` (the queue operations the controller runs over ssh) and `status` (the progress dashboard) import
  the standard library only, with `workqueue`, and run as `python3 -m georeset_corpus_assessment.<module>`
  with `PYTHONPATH=<code>/src`.
- They stay out of the `georeset-assess` command line, which needs third-party packages.
- An import contract keeps third-party packages out of these modules.

## Consequences

- The controller works on any frontend with no install.
- There are two entry styles: the command line in the image, and these two modules on frontends. Each module's
  docstring gives its usage.
