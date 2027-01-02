# Build from the repository root with --target search, app or graph.
FROM python:3.12.16-slim-trixie@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14 AS python
# Compile the standard library here and the dependencies below. Services never write bytecode at run time.
RUN python -m compileall -q /usr/local/lib/python3.12

FROM ghcr.io/astral-sh/uv:0.14.0@sha256:63f073253f2826c7776cfd6072c08003422c4ada0ed87c7edc734ad2358f2c7f AS uv
FROM python AS builder
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1
WORKDIR /app
COPY pyproject.toml uv.lock .python-version ./
COPY packages/contracts/pyproject.toml packages/contracts/
COPY packages/core/pyproject.toml packages/core/
COPY packages/adapters/pyproject.toml packages/adapters/
COPY pipelines/pyproject.toml pipelines/
# Export hashes from the reviewed lock. Never execute third-party build scripts.
RUN uv export --locked --only-group services --no-emit-workspace -o requirements.txt && \
    uv venv --no-python-downloads && \
    uv pip sync --require-hashes --only-binary :all: requirements.txt

FROM builder AS graph-builder
RUN uv export --locked --only-group graph --no-emit-workspace -o graph.txt && \
    uv pip install --require-hashes --only-binary :all: -r graph.txt

FROM builder AS app-builder
RUN uv export --locked --only-group app --no-emit-workspace -o app.txt && \
    uv pip install --require-hashes --only-binary :all: -r app.txt

# The public web client at one reviewed commit. BuildKit drops the .git directory.
FROM node:26.15.1-trixie-slim@sha256:a74d637856659a6f5bb7e8e815a0c9c0be1901711ae0d0279c1e8a53e8d0c27e AS web-build
ADD https://github.com/OpenKnowledgeOrg/OpenKnowledgeWeb.git#175b56cd7249b5849e3857b1baff0e502da931a4 /src
WORKDIR /src
RUN npm ci --ignore-scripts
# Shows the graph page. The app still answers it only for signed-in people.
RUN --network=none VITE_GRAPH=true npm run build

FROM python AS runtime
WORKDIR /app
COPY packages/contracts/src/openknowledge_contracts openknowledge_contracts
COPY services/*.py services/
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
USER 10001:10001
EXPOSE 8080
ENTRYPOINT ["/app/.venv/bin/python", "-m", "uvicorn", "--factory", "--host", "0.0.0.0", "--port", "8080", "--no-access-log"]

FROM runtime AS search
COPY --from=builder /app/.venv .venv
COPY services/search services/search
CMD ["--no-proxy-headers", "services.search.main:create_app"]

FROM runtime AS app
COPY --from=app-builder /app/.venv .venv
COPY services/app services/app
COPY --from=web-build /src/dist web
ENV FORWARDED_ALLOW_IPS=""
CMD ["--proxy-headers", "services.app.main:create_app"]

FROM runtime AS graph
COPY --from=graph-builder /app/.venv .venv
COPY services/graph services/graph
CMD ["--no-proxy-headers", "services.graph.main:create_app"]
