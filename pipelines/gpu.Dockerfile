# The GPU image of embedding runs: okp with torch on CUDA and the run's model weights.
# Build it from the repository root: docker build -f pipelines/gpu.Dockerfile .
# Batch tasks run it by digest; the control VM keeps the small pipelines image.
#
# Layers, heaviest first, so a code change pushes only the last: third-party dependencies
# (torch and CUDA, several GB, change with uv.lock), the weights (change with the model), then
# the workspace packages (a few MB).

ARG PYTHON_IMAGE=python-base
FROM python:3.12-slim@sha256:a6e34c598f2467ed0e9a8d349809fcd8b5c603269512df273a0bb1784edc11b1 AS python-base

FROM ghcr.io/astral-sh/uv:0.13.0@sha256:cdc6093146eb3ff6a40107b38f008b789e050e77ad87865e381d9917da55a168 AS uv

FROM ${PYTHON_IMAGE} AS deps
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock .python-version ./
COPY packages/contracts/pyproject.toml packages/contracts/
COPY packages/core/pyproject.toml packages/core/
COPY packages/adapters/pyproject.toml packages/adapters/
COPY pipelines/pyproject.toml pipelines/
# encoder-gpu takes torch from the CUDA index; --locked fails when uv.lock is stale.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-workspace --all-packages --extra encoder-gpu \
    && touch /tmp/deps-installed

# The workspace on top, collected as only the files it adds to the environment.
FROM deps AS app
COPY packages/contracts/src packages/contracts/src
COPY packages/core/src packages/core/src
COPY packages/adapters/src packages/adapters/src
COPY pipelines/src pipelines/src
RUN --mount=type=cache,target=/root/.cache/uv \
    UV_COMPILE_BYTECODE=0 uv sync --locked --no-dev --no-editable --all-packages --extra encoder-gpu \
    && /app/.venv/bin/python -m compileall -q /app/.venv/lib/python3.12/site-packages/openknowledge_* \
    && mkdir /workspace \
    && cd /app/.venv \
    && find . -newer /tmp/deps-installed ! -type d -print0 | xargs -0 cp -a --parents -t /workspace

# The weights at the revision the run config pins, checked against its sha256, so tasks never
# reach Hugging Face. tests/test_gpu_image.py keeps these in step with GRANITE_R2_V1.
FROM deps AS weights
ARG MODEL_ID=ibm-granite/granite-embedding-english-r2
ARG MODEL_REVISION=47ea694b257b703fee9253d75c2b1f2985180498
ARG WEIGHTS_SHA256=23bd9625b32680f180703408ed9d8d7b3a9c1efe4c950111e3ae9d9695b21b29
ENV HF_HOME=/models
RUN /app/.venv/bin/python -c "import sys; from huggingface_hub import snapshot_download; \
snapshot_download(sys.argv[1], revision=sys.argv[2], allow_patterns=['*.json', 'model.safetensors'])" \
        "$MODEL_ID" "$MODEL_REVISION" \
    && echo "$WEIGHTS_SHA256  $(find /models -path "*${MODEL_REVISION}*" -name model.safetensors)" \
        | sha256sum -c -

FROM ${PYTHON_IMAGE}
RUN useradd --create-home --uid 10001 okp
COPY --from=deps /app/.venv /app/.venv
COPY --from=weights --chown=10001 /models /models
# The commit comes only after the heavy layers: an earlier ARG would change their cache key
# with every commit, and each publish would push them again under new digests.
ARG REVISION=unknown
LABEL org.opencontainers.image.source="https://github.com/OpenKnowledgeOrg/OpenKnowledge" \
      org.opencontainers.image.revision="${REVISION}" \
      org.opencontainers.image.title="openknowledge-pipelines-gpu"
COPY --from=app /workspace/ /app/.venv/
ENV PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/models \
    HF_HUB_OFFLINE=1
USER 10001
WORKDIR /home/okp
ENTRYPOINT ["okp"]
