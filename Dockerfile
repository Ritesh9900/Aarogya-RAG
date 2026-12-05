# syntax=docker/dockerfile:1

FROM python:3.13-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /uvx /bin/

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project


FROM python:3.13-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH" \
    FASTEMBED_CACHE_PATH="/app/.fastembed_cache"

WORKDIR /app

RUN groupadd --gid 10001 aarogya \
    && useradd --uid 10001 --gid aarogya --shell /bin/bash --create-home aarogya

COPY --from=builder --chown=aarogya:aarogya /app/.venv /app/.venv
COPY --chown=aarogya:aarogya app ./app
COPY --chown=aarogya:aarogya evaluation/__init__.py ./evaluation/__init__.py
COPY --chown=aarogya:aarogya evaluation/custom_evaluators.py ./evaluation/custom_evaluators.py

# Pre-cache lightweight CPU BM25 sparse model inside image as non-root user
RUN mkdir -p /app/.fastembed_cache && chown aarogya:aarogya /app/.fastembed_cache
USER aarogya
RUN python -c "from fastembed import SparseTextEmbedding; SparseTextEmbedding('Qdrant/bm25')"

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=5 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health/live', timeout=3)"]

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
