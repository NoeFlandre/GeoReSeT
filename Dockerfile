# syntax=docker/dockerfile:1
# Runtime image of the Grid'5000 jobs (scripts/g5k), pushed by CI (.github/workflows/image.yml) to
# cr.hf.co/noeflandre/georeset-corpus-assessment, tagged with the commit it was built from: the package with
# the gpu (vLLM), labelling and quality extras. Model weights are not included: jobs download them at the
# revisions pinned in settings.py.
#   docker build -t georeset-corpus-assessment .
FROM ghcr.io/astral-sh/uv:0.11.32 AS uv

FROM python:3.13-slim-trixie AS base
COPY --from=uv /uv /usr/local/bin/uv
# The controller reaches the other sites' frontends over ssh and gathers their results with rsync.
RUN apt-get update && apt-get install -y --no-install-recommends openssh-client rsync && rm -rf /var/lib/apt/lists/*
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH=/opt/venv/bin:$PATH

# The locked dependencies, a layer that changes only with uv.lock. A compiler builds fasttext-wheel, which has no
# Python 3.13 wheel and whose sdist misses <cstdint> on recent GCC.
FROM base AS deps
ARG EXTRAS="--extra gpu --extra labelling --extra quality"
ENV CXXFLAGS="-include cstdint"
RUN apt-get update && apt-get install -y --no-install-recommends build-essential && rm -rf /var/lib/apt/lists/*
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    uv sync --frozen --no-dev --no-install-project $EXTRAS

# The package itself, as a wheel: a small layer of its own on each commit.
FROM base AS wheel
WORKDIR /src
COPY pyproject.toml README.md LICENSE ./
COPY src src
RUN uv build --wheel --out-dir /dist

FROM base
COPY --from=deps /opt/venv /opt/venv
RUN --mount=from=wheel,source=/dist,target=/dist uv pip install --python /opt/venv --no-deps /dist/*.whl
CMD ["georeset-assess", "--help"]
