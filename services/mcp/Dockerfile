# Build from the repository root:
#   docker build -f services/mcp/Dockerfile -t ok-mcp .
FROM python:3.12.16-slim-trixie@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14 AS python
RUN python -m compileall -q /usr/local/lib/python3.12

FROM ghcr.io/astral-sh/uv:0.14.0@sha256:63f073253f2826c7776cfd6072c08003422c4ada0ed87c7edc734ad2358f2c7f AS uv

FROM python AS builder
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1
WORKDIR /src
COPY packages/contracts/pyproject.toml packages/contracts/
COPY services/mcp/pyproject.toml services/mcp/uv.lock services/mcp/
WORKDIR /src/services/mcp
# Export reviewed hashes from services/mcp/uv.lock without executing third-party build scripts.
RUN uv export --locked --no-dev --no-emit-project --no-emit-local -o requirements.txt && \
    uv venv --no-python-downloads /app/.venv && \
    uv pip sync --python /app/.venv/bin/python --require-hashes --only-binary :all: requirements.txt

FROM python AS runtime
WORKDIR /app
COPY --from=builder /app/.venv .venv
COPY packages/contracts/src/openknowledge_contracts openknowledge_contracts
COPY services/mcp/src/ok_mcp ok_mcp
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app
USER 10001:10001
EXPOSE 8080
ENTRYPOINT ["/app/.venv/bin/python", "-m", "uvicorn", "--factory", "--host", "0.0.0.0", "--port", "8080", "--no-access-log"]
CMD ["--no-proxy-headers", "ok_mcp.main:create_app"]
