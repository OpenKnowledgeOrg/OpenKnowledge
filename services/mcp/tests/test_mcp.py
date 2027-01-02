"""Streamable HTTP through the real search app. Only the OpenSearch reply is synthetic."""

import asyncio
import json
import secrets
import socket
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from time import time
from typing import Any

import httpx
import jwt
import pytest
import uvicorn
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import FastAPI, Request
from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport
from fastmcp.exceptions import ToolError
from jwt.algorithms import RSAAlgorithm
from pydantic import ValidationError

from ok_mcp import create_app
from ok_mcp.settings import Settings
from services.search.main import create_app as search_app
from services.search.papers import Settings as SearchSettings


@pytest.fixture(autouse=True)
def isolate_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in Settings.model_fields | SearchSettings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)


@asynccontextmanager
async def serving(app: FastAPI) -> AsyncGenerator[str]:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen()
        server = uvicorn.Server(
            uvicorn.Config(app, proxy_headers=False, access_log=False, log_config=None, ws="none")
        )
        task = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            yield f"http://127.0.0.1:{sock.getsockname()[1]}"
        finally:
            server.should_exit = True
            await task


async def test_research(monkeypatch: pytest.MonkeyPatch) -> None:
    store = FastAPI()
    retry_times_out = True
    doi = "10.1038/nature14539"
    token = secrets.token_urlsafe()
    monkeypatch.setenv("OK_MCP_MODE", "dev")
    monkeypatch.setenv("OK_MCP_DEV_TOKEN", token)
    monkeypatch.setenv("OK_SEARCH_TOKEN", secrets.token_urlsafe())
    monkeypatch.setenv("OK_HIDDEN_AUTHOR_IDS", '["456789"]')
    monkeypatch.setenv("OK_MCP_MAX_RESPONSE_BYTES", "4096")
    monkeypatch.setenv("OPENSEARCH_USERNAME", "reader")
    monkeypatch.setenv("OPENSEARCH_PASSWORD", secrets.token_urlsafe())

    @store.post("/{index}/_search")
    async def reply(request: Request) -> dict[str, Any]:
        query = await request.json()
        offset = query.get("from", 0)
        terms = json.dumps(query["query"])
        total = 1 if "corpusid" in terms else 8
        suggest = None
        if query.get("suggest", {}).get("spelling", {}).get("text") == "deep & learning":
            word = {"text": "deep", "options": [{"text": "deeper", "score": 0.9}]}
            suggest = {"spelling": [word]}
        hits: list[dict[str, Any]] = []
        for i in range(offset, min(offset + query["size"], total)):
            paper = dict(
                corpusid=i + 1,
                title={0: "Deep learning", 1: None}.get(i, "数据" * 50),
                externalids={0: {"DOI": doi}, 1: {"ArXiv": "1801.00001"}}.get(i, {}),
                abstract="PRIVATE",
                abstract_source="s2",
                tldr="PRIVATE",
                authors=[None, "LeCun"],
                author_ids=["123", "456789"],
                cited_authors=["LeCun"],
                cited_author_ids=["456789"],
                publicationtypes=[],
                citationcount=123,
                source_release="2026-12-01",
            )
            hits.append({"_index": "papers-1", "fields": {"paper": [paper]}})
        return {
            "timed_out": retry_times_out and "deeper" in terms,
            "suggest": suggest,
            "_shards": {"total": 1, "successful": 1, "failed": 0},
            "hits": {"total": {"value": total, "relation": "eq"}, "hits": hits},
        }

    async with serving(store) as url:
        monkeypatch.setenv("OPENSEARCH_URL", url)
        async with serving(search_app()) as search:
            monkeypatch.setenv("OK_SEARCH_URL", search)
            async with serving(create_app()) as base, httpx.AsyncClient(base_url=base) as http:
                assert (await http.post("/mcp")).status_code == 401
                assert (
                    await http.post("/mcp", headers={"Forwarded": "for=127.0.0.1"})
                ).status_code == 403
                async with Client(StreamableHttpTransport(base + "/mcp", auth=token)) as client:
                    assert {t.name for t in await client.list_tools()} == {
                        "search_papers",
                        "get_paper",
                        "resolve_references",
                    }

                    async def call(name: str, **args: Any) -> dict[str, Any]:
                        raw = await client.call_tool_mcp(name, args)
                        wire = raw.model_dump_json(by_alias=True, exclude_none=True)
                        assert not raw.is_error, wire
                        assert "PRIVATE" not in wire and '"456789"' not in wire
                        assert len(wire.encode()) <= 4096
                        return raw.structured_content

                    preview = await call("search_papers", query="deep learning", preview=True)
                    assert preview["total"] == 8 and 0 < len(preview["papers"]) <= 3
                    page = await call("search_papers", query="deep & learning", open_access=True)
                    assert page["truncated_for_size"] and page["next_cursor"]
                    assert page["rerun_url"].startswith(
                        "https://app.openknowledgehub.app/#q=deep+%26+learning"
                    )
                    assert "open_access=true" in page["rerun_url"]
                    # The correction now succeeds on the same index with the same hit count.
                    retry_times_out = False
                    with pytest.raises(ToolError, match="invalid_cursor"):
                        await client.call_tool(
                            "search_papers",
                            {
                                "query": "deep & learning",
                                "open_access": True,
                                "cursor": page["next_cursor"],
                            },
                        )
                    retry_times_out = True
                    ids: list[str] = []
                    while True:
                        ids.extend(p["id"] for p in page["papers"])
                        if not page["next_cursor"]:
                            break
                        page = await call(
                            "search_papers",
                            query="deep & learning",
                            open_access=True,
                            cursor=page["next_cursor"],
                        )
                    assert ids == list("12345678")
                    record = await call("get_paper", id=doi)
                    assert record["openknowledge_url"].endswith("/#paper=1")
                    assert record["identifier_match_note"] and record["retracted"] is None
                    assert record["author_ids"] == ["123", None]
                    assert record["citation"]["author_ids"] == [None]
                    assert (await call("get_paper", id="1706.03762"))["id"] == "1"
                    refs = await call(
                        "resolve_references",
                        references=[
                            {"year": -1},
                            {"doi": doi, "title": "Deep reinforcement learning"},
                            {"doi": doi, "title": "Deep learning"},
                            {"doi": doi, "title": "Learning deep"},
                        ],
                    )
                    invalid, wrong, right, reordered = refs["results"]
                    assert invalid["status"] == "invalid"
                    assert wrong["status"] == "uncertain" and wrong["match_confidence"] == "low"
                    assert "another paper" in wrong["note"]
                    assert right["status"] == "matched" and right["match_confidence"] == "high"
                    assert reordered["match_confidence"] == "medium"
                    assert "wording" in reordered["note"]
                    partial = await call(
                        "resolve_references",
                        references=[
                            {"arxiv": "1801.00001", "title": "Missing title"},
                            {"doi": doi, "arxiv": "1901.00001"},
                        ],
                    )
                    untitled, unverified = partial["results"]
                    assert "Could not compare" in untitled["note"]
                    assert "unverified" in unverified["note"]
                    assert untitled["match_confidence"] == "medium"
                    assert unverified["match_confidence"] == "medium"
                    with pytest.raises(ToolError, match="response_too_large"):
                        await client.call_tool(
                            "resolve_references", {"references": [{"doi": doi}] * 10}
                        )


async def test_workos(monkeypatch: pytest.MonkeyPatch) -> None:
    origin = "https://mcp.openknowledgehub.app"
    issuer = "https://auth.example.org"
    monkeypatch.setenv("OK_MCP_MODE", "workos")
    monkeypatch.setenv("WORKOS_ISSUER", issuer)
    monkeypatch.setenv("FASTAPI_PUBLIC_URL", origin)
    monkeypatch.setenv("OK_SEARCH_URL", "https://search.run.app")
    monkeypatch.setenv("OK_SEARCH_AUTH", "cloud_run")
    monkeypatch.delenv("OK_HIDDEN_AUTHOR_IDS", raising=False)
    with pytest.raises(ValidationError, match="OK_HIDDEN_AUTHOR_IDS"):
        create_app()
    monkeypatch.setenv("OK_HIDDEN_AUTHOR_IDS", "[]")
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    jwk = json.loads(RSAAlgorithm.to_jwk(key.public_key()))

    async def jwks(self: httpx.AsyncHTTPTransport, request: httpx.Request) -> httpx.Response:
        assert str(request.url) == issuer + "/oauth2/jwks"
        data = json.dumps({"keys": [dict(jwk, kid="test", alg="RS256")]}).encode()
        return httpx.Response(200, stream=httpx.ByteStream(data))

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", jwks)
    app = create_app()
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=origin) as http,
    ):
        challenge = await http.post("/mcp")
        path = "/.well-known/oauth-protected-resource/mcp"
        assert challenge.status_code == 401
        assert f'resource_metadata="{origin}{path}"' in challenge.headers["www-authenticate"]
        metadata = (await http.get(path)).json()
        assert metadata["resource"] == origin + "/mcp"
        assert metadata["authorization_servers"] == [issuer]
        now = int(time())

        async def status(typ: str | None = "at+jwt", kid: str = "test", **changes: Any) -> int:
            claims = dict(
                iss=issuer,
                aud=origin + "/mcp",
                sub="user_1",
                sid="consent",
                client_id="client",
                exp=now + 290,
                iat=now,
            )
            token = jwt.encode(
                claims | changes, key, algorithm="RS256", headers={"kid": kid, "typ": typ}
            )
            response = await http.post(
                "/mcp",
                headers={
                    "Authorization": f"Bearer {token}",
                    "Accept": "application/json, text/event-stream",
                },
                json={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2025-11-25",
                        "capabilities": {},
                        "clientInfo": {"name": "test", "version": "1"},
                    },
                },
            )
            if response.status_code == 200:
                assert "serverInfo" in response.text
            return response.status_code

        invalid: tuple[dict[str, Any], ...] = (
            {"sub": "client_1"},
            {"sid": ""},
            {"client_id": ""},
            {"sub_profile": "ai_agent"},
            {"sub_profile": "unknown"},
            {"act": {}},
            {"typ": "JWT"},
            {"iss": issuer + "/"},
            {"aud": "client"},
            {"exp": now + 3600},
        )
        for changes in invalid:
            assert await status(**changes) == 401
        assert await status() == await status(typ=None) == 200
        # A new key cannot be checked during the refresh cooldown. Retry after rotation.
        assert await status(kid="rotated") == 503
        assert await status() == 200


async def test_failed_calls_consume_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    token = secrets.token_urlsafe()
    monkeypatch.setenv("OK_MCP_MODE", "dev")
    monkeypatch.setenv("OK_MCP_DEV_TOKEN", token)
    monkeypatch.setenv("OK_SEARCH_TOKEN", secrets.token_urlsafe())
    monkeypatch.setattr("ok_mcp.limits.monotonic", lambda: 1.0)
    unavailable = FastAPI()

    @unavailable.post("/v1/papers/resolve", status_code=504)
    async def timeout() -> str:
        return "private upstream error"

    async with serving(unavailable) as url:
        monkeypatch.setenv("OK_SEARCH_URL", url)
        with monkeypatch.context() as hosted:
            hosted.setenv("FASTAPI_PUBLIC_URL", "https://mcp.example.org")
            with pytest.raises(ValidationError, match="loopback"):
                create_app()
        app = create_app()
        remote = httpx.ASGITransport(app=app, client=("192.0.2.1", 1234))
        async with httpx.AsyncClient(transport=remote, base_url="http://127.0.0.1:8090") as http:
            assert (
                await http.post("/mcp", headers={"Authorization": f"Bearer {token}"})
            ).status_code == 403
        async with (
            serving(app) as base,
            Client(StreamableHttpTransport(base + "/mcp", auth=token)) as client,
        ):
            for outcome in ["upstream_timeout"] * 6 + ["rate_limited"]:
                with pytest.raises(ToolError, match=outcome) as error:
                    await client.call_tool(
                        "resolve_references", {"references": [{"title": "Test"}]}
                    )
                assert "private" not in str(error.value)
