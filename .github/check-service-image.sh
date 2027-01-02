#!/bin/bash
# Starts one service image without network or privileges and checks what it serves.
set -euo pipefail
target=$1
image=$2

env_args=()
if [[ "$target" == mcp ]]; then env_args+=(-e OK_HIDDEN_AUTHOR_IDS='[]'); fi
if [[ "$target" == encoder ]]; then
    # PyTorch needs a temporary directory on startup.
    env_args+=(-e OK_SEARCH_TOKEN="$(openssl rand -hex 32)" --tmpfs "/tmp:size=64m,noexec,nosuid,nodev")
fi
id=$(docker run -d "${env_args[@]}" --read-only --network none --cap-drop ALL --security-opt no-new-privileges "$image")
trap 'docker logs "$id" && docker rm -f "$id" >/dev/null' EXIT
docker exec -i "$id" .venv/bin/python - "$target" <<'PY'
import math, os, re, socket, sys, time
from pathlib import Path
import httpx

assert os.getuid() != 0
target = sys.argv[1]
for sibling in {"app", "search", "graph", "encoder"} - {target}:
    assert not Path("services", sibling).exists()
assert Path("web").exists() == (target == "app")
if target == "encoder":
    deadline = time.monotonic() + 60
    while True:
        try:
            with socket.create_connection(("127.0.0.1", 8080), timeout=1):
                break
        except ConnectionRefusedError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.25)

with httpx.Client(base_url="http://127.0.0.1:8080", transport=httpx.HTTPTransport(retries=5)) as client:
    if target == "app":
        page = client.get("/")
        assert page.status_code == 200 and '<div id="root">' in page.text
        asset = client.get(re.search(r'/assets/[^"]+\.js', page.text).group())
        assert asset.status_code == 200 and "immutable" in asset.headers["cache-control"]
        assert client.get("/api/missing").headers["content-type"] == "application/problem+json"
        assert client.get("/api/v1/session").json()["mode"] == "disabled"
        assert client.post("/api/v1/papers", json={"q": "example"}).status_code == 403
    elif target == "encoder":
        query = {"q": "quantum error correction"}
        assert client.post("/v1/encode", json=query).status_code == 403
        headers = {"Authorization": "Bearer " + os.environ["OK_SEARCH_TOKEN"]}
        response = client.post("/v1/encode", json=query, headers=headers)
        assert response.status_code == 200
        result = response.json()
        assert result["run"] == "granite-r2-v1"
        vector = result["vector"]
        assert len(vector) == 768 and all(type(x) in (float, int) and math.isfinite(x) for x in vector)
        assert math.isclose(math.hypot(*vector), 1, abs_tol=1e-5)
    elif target == "mcp":
        assert client.get("/healthz").json()["mode"] == "disabled"
        assert client.post("/mcp", json={}).status_code == 401
    elif target == "graph":
        import asyncio
        from services.graph.main import compute_in_child
        from services.graph.main_path import Citation, GraphInput, Version
        from services.graph.postgres import PostgresRepository
        assert client.post("/v1/tasks/graph", json={}).status_code == 403
        graph = GraphInput(
            version=Version(release="2026-12-01", manifest_sha256="a" * 64,
                            layer="raw", algorithm="spc-forward-v1"),
            seeds=("1",),
            citations=(Citation(citation_id=1, cited="1", citing="2"),),
        )
        result = asyncio.run(asyncio.wait_for(compute_in_child(graph), timeout=10))
        assert result.version == graph.version and result.citations == graph.citations
    else:
        assert client.post("/v1/papers", json={"q": "example"}).status_code == 403
PY
