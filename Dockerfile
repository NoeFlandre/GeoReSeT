# syntax=docker/dockerfile:1
# Runtime image of the Grid'5000 CPU jobs (scripts/g5k/cpu_job.sh), pushed by CI (.github/workflows/image.yml)
# to cr.hf.co/noeflandre/georeset-geotagged-photos, tagged with the commit it was built from: the package with
# the embed (SigLIP2 on CPU torch), maps, card, explorer and location groups. The caption GPU jobs keep their own
# environments (scripts/g5k/caption-env, lfm-env). Model weights are not included: jobs download them at the
# revisions pinned in the code.
#   docker build -t georeset-geotagged-photos .
FROM ghcr.io/astral-sh/uv:0.11.32 AS uv

FROM python:3.13-slim-trixie AS base
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH=/opt/venv/bin:$PATH

# The locked dependencies, a layer that changes only with uv.lock. Git fetches GeoReSeT-common (a git source).
FROM base AS deps
ARG GROUPS="--group embed --group maps --group card --group explorer --group location"
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    uv sync --frozen --no-dev --no-install-project $GROUPS

# The package itself, as a wheel: a small layer of its own on each commit.
FROM base AS wheel
WORKDIR /src
COPY pyproject.toml README.md LICENSE ./
COPY src src
RUN uv build --wheel --out-dir /dist

FROM base
COPY --from=deps /opt/venv /opt/venv
RUN --mount=from=wheel,source=/dist,target=/dist uv pip install --python /opt/venv --no-deps /dist/*.whl
CMD ["python", "-m", "georeset_photos"]
