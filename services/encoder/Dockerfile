# Build from the repository root.
FROM python:3.12.16-slim-trixie@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14 AS python
FROM ghcr.io/astral-sh/uv:0.14.0@sha256:63f073253f2826c7776cfd6072c08003422c4ada0ed87c7edc734ad2358f2c7f AS uv
FROM python AS builder
COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock .python-version ./
COPY packages/contracts/pyproject.toml packages/contracts/
COPY packages/core/pyproject.toml packages/core/
COPY packages/adapters/pyproject.toml packages/adapters/
COPY pipelines/pyproject.toml pipelines/
RUN uv sync --locked --no-python-downloads --no-dev --no-install-workspace \
    --no-build --package openknowledge-adapters --extra encoder-cpu --group services
COPY packages/contracts/src/openknowledge_contracts openknowledge_contracts
COPY packages/core/src/openknowledge_core openknowledge_core
RUN HF_HOME=/models .venv/bin/python -c "from huggingface_hub import snapshot_download; \
from openknowledge_core.embedding_runs.models import GRANITE_R2_V1 as c; \
snapshot_download(c.model_id, revision=c.model_revision, allow_patterns=['*.json', c.weights_file])"

FROM python
WORKDIR /app
COPY --from=builder /app /app
COPY --from=builder /models /models
COPY packages/adapters/src/openknowledge_adapters/encoders openknowledge_adapters/encoders
COPY services/*.py services/
COPY services/encoder/*.py services/encoder/
ENV PYTHONDONTWRITEBYTECODE=1 HF_HOME=/models HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
USER 10001:10001
EXPOSE 8080
ENTRYPOINT ["/app/.venv/bin/python", "-m", "uvicorn", "--factory", "--host", "0.0.0.0", "--port", "8080", "--no-access-log", "--no-proxy-headers", "services.encoder.main:create_app"]
