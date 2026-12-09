# syntax=docker/dockerfile:1
# Runtime image of the Grid'5000 jobs (scripts/g5k), pushed by CI (.github/workflows/image.yml) to
# cr.hf.co/noeflandre/georeset-corpus-assessment, tagged with the commit it was built from: the package with
# the gpu (vLLM), labelling and quality extras. Model weights are not included: jobs download them at the
# revisions pinned in settings.py.
#   docker build -t georeset-corpus-assessment .
FROM ghcr.io/astral-sh/uv:0.11.32 AS uv

FROM python:3.13-slim-trixie AS base
COPY --from=uv /uv /usr/local/bin/uv
# The controller reaches the other sites' frontends over ssh and gathers their results with rsync. Rasterio's
# GDAL needs libexpat, and vLLM's Triton compiles its CUDA driver module with gcc when an engine starts.
RUN apt-get update \
    && apt-get install -y --no-install-recommends openssh-client rsync libexpat1 gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH=/opt/venv/bin:$PATH

# The locked dependencies, a layer that changes only with uv.lock. Git fetches GeoReSeT-common (a git source); a
# compiler builds fasttext-wheel, which has no Python 3.13 wheel and whose sdist misses <cstdint> on recent GCC.
FROM base AS deps
ARG EXTRAS="--extra gpu --extra labelling --extra quality --extra tracking"
ENV CXXFLAGS="-include cstdint"
RUN apt-get update && apt-get install -y --no-install-recommends build-essential git && rm -rf /var/lib/apt/lists/*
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
# Fail the build, not a job, when a compiled dependency misses a system library.
RUN python -c "import rasterio, shapely"
# vLLM's Triton builds its CUDA driver module with a C compiler when an engine starts.
RUN python -c "from triton.runtime.build import _find_compiler; _find_compiler('c')"
CMD ["georeset-assess", "--help"]
