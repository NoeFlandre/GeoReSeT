# 0002. Grid'5000 jobs run from container images on the Hugging Face registry

Status: Accepted (2026-12-08)

## Context

Jobs used to build a Python environment in each job or share a packed one in the home folder. That cost
minutes per job and several GB of the 25 GB home quota, and a job could run with an environment older than
its code.

## Decision

- CI (`.github/workflows/image.yml`) builds the `Dockerfile` on every merge to `main` and pushes it to
  `cr.hf.co/noeflandre/georeset-corpus`, tagged with the commit SHA (`label-<sha>` for the SGLang flavour).
- `scripts/g5k/image.sh` finds the tag of the commit checked out on the frontend, pins it to its digest, pulls
  it once per node into `/tmp` with Apptainer and runs the command in it. Cards name the digest they ran from.
- Images hold no model weights. Weights stay on the Hub at revisions pinned in the code.
- `image.sh` is copied into the other two repositories. It changes here first.

## Consequences

- A job starts in seconds, installs nothing and uses no home quota for its environment.
- Code and environment always match: the tag is the commit.
- A branch runs on Grid'5000 only after its image is built (the Image workflow, "Run workflow").
- Polars in the image needs AVX2, so a job stops at once on an older node (exit 7).
