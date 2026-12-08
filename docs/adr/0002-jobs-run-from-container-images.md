# 0002. Grid'5000 jobs run from container images on the Hugging Face registry

Status: Accepted (2026-12-08)

## Context

CPU jobs (embeddings on CPU torch, maps, card, explorer) need a large environment. Building it per job cost
minutes and home quota, and a job could run older code than the one checked out.

## Decision

- CI (`.github/workflows/image.yml`) builds the `Dockerfile` on every merge to `main` and pushes it to
  `cr.hf.co/noeflandre/georeset-geotagged-photos`, tagged with the commit SHA.
- `scripts/g5k/image.sh` pins the tag of the checked-out commit to its digest, pulls it once per node into
  `/tmp` and runs the command in it. It is a copy of the GeoReSeT-Corpus file; `make copies` fails when it
  drifts.
- The caption workers are the exception: vLLM and its CUDA wheels live in a packed environment per captioner
  (`scripts/g5k/caption-env`, `lfm-env`), prepared once per site by `prepare.sh` and fingerprinted.

## Consequences

- CPU jobs start in seconds, and their code and environment always match.
- Two ways to get an environment exist. Moving the caption workers into an image flavour would leave one.
  See [Tech debt](../tech-debt.md).
