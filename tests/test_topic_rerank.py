import asyncio
import secrets
import struct
from typing import Any

import httpx
import pytest
from fastapi import FastAPI, Request, Response

from openknowledge_contracts.api import SearchRequest
from openknowledge_core.embedding_runs.models import GRANITE_R2_V1
from services.search import rerank
from services.search.main import create_app
from services.search.query import is_topic
from tests.test_alpha_search import serving


def test_only_explicit_topic_relevance() -> None:
    assert is_topic(SearchRequest(q="transformers", flow="topic"))
    assert not is_topic(SearchRequest(q="vaswani attention"))
    for q in ["10.1234/abc", "corpusid:123", "123", "1706.03762", "arxiv:1706.03762"]:
        assert not is_topic(SearchRequest(q=q, flow="topic"))
    for sort in ("year_desc", "citations_desc"):
        assert not is_topic(SearchRequest(q="urban heat", flow="topic", sort=sort))


async def test_topic_window_and_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    upstream = FastAPI()
    token, encoder_token = secrets.token_urlsafe(), secrets.token_urlsafe()
    warm = asyncio.Event()
    calls: list[str] = []
    _mode = "normal"

    @upstream.post("/v1/encode")
    async def encode(request: Request) -> dict[str, Any]:
        assert request.headers["authorization"] == f"Bearer {encoder_token}"
        text = (await request.json())["q"]
        calls.append(text)
        if _mode == "slow_encode":
            await asyncio.sleep(1)
        if text == "warmup":
            await warm.wait()
            if len(calls) == 1:
                return {}  # Bad first warm-up must allow another attempt.
        return {
            "config_sha256": GRANITE_R2_V1.sha256,
            "run": GRANITE_R2_V1.run,
            "transform": "raw" if _mode != "mismatch" else "corpus_centered",
            "vector": [1.0] + [0.0] * 767,
        }

    @upstream.post("/")
    async def vectors(request: Request) -> Response:
        assert request.query_params["readonly"] == "1"
        assert request.query_params["param_ids"] == "[1, 2, 3]"
        if _mode == "slow":
            await asyncio.sleep(1)
        rows = b"".join(
            struct.pack("<Qf768s", i, 0.1, data)
            for i, data in [(3, b"\x00\x01"), (1, b"\xff"), (2, b"\x01")]
        )
        return Response(rows[:-1] if _mode == "partial" else rows)

    @upstream.post("/papers/_search")
    async def keywords(request: Request) -> dict[str, Any]:
        body = await request.json()
        assert body["query"]["bool"]["filter"] == [{"term": {"isopenaccess": True}}]
        hits = [{"_index": "papers", "fields": {"paper": [{"corpusid": i}]}} for i in range(1, 5)]
        start = body["from"]
        return {
            "timed_out": False,
            "_shards": {"total": 1, "successful": 1, "failed": 0},
            "hits": {
                "total": {"value": 4, "relation": "eq"},
                "hits": hits[start : start + body["size"]],
            },
        }

    async with serving(upstream) as origin:
        for name in ("OPENSEARCH", "OK_VECTORS", "OK_ENCODER"):
            monkeypatch.setenv(f"{name}_URL", origin)
        monkeypatch.setenv("OPENSEARCH_USERNAME", "keyword")
        monkeypatch.setenv("OPENSEARCH_PASSWORD", secrets.token_urlsafe())
        monkeypatch.setenv("OK_VECTORS_USER", "vector")
        monkeypatch.setenv("OK_VECTORS_PASSWORD", secrets.token_urlsafe())
        monkeypatch.setenv("OK_SEARCH_TOKEN", token)
        monkeypatch.setenv("OK_ENCODER_TOKEN", encoder_token)
        monkeypatch.setenv("OK_TOPIC_RERANK", "true")
        monkeypatch.setattr(rerank, "WINDOW", 3)
        app = create_app()
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app),
                base_url="http://test",
                headers={"Authorization": f"Bearer {token}"},
            ) as client,
        ):

            async def page(offset: int, expected: str = "") -> dict[str, Any]:
                response = await client.post(
                    "/v1/papers",
                    json={
                        "q": "urban heat",
                        "flow": "topic",
                        "offset": offset,
                        "limit": 2,
                        "open_access": True,
                    },
                )
                assert response.status_code == 200
                if expected:
                    assert response.headers["X-OK-Search-Order"] == expected
                return response.json()

            first, _ = await asyncio.gather(page(0, "keyword_warming"), page(0, "keyword_warming"))
            assert calls == ["warmup"]
            warm.set()
            async with asyncio.timeout(2):
                while (await page(0))["ranking"] == first["ranking"]:
                    pass
            assert calls[:2] == ["warmup", "warmup"]
            a, b = await page(0, "granite_rrf"), await page(2, "granite_rrf")
            assert [p["id"] for p in a["data"] + b["data"]] == ["2", "1", "3", "4"]
            assert a["meta"]["total"] == 4 and a["meta"]["next_offset"] == 2
            assert a["ranking"] == b["ranking"] != first["ranking"]
            for _mode, reason in [
                ("mismatch", "encoder"),
                ("partial", "vectors"),
                ("slow", "vectors_timeout"),
                ("slow_encode", "encoder_timeout"),
            ]:
                assert await page(0, f"keyword_{reason}") == first
