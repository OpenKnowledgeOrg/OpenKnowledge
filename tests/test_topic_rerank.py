import asyncio
import secrets
import struct
from typing import Any
from unittest.mock import Mock

import httpx
import pytest
from fastapi import FastAPI, HTTPException, Request, Response
from pydantic import HttpUrl, SecretStr

from openknowledge_contracts.api import SearchRequest
from openknowledge_core.embedding_runs.models import GRANITE_R2_V1
from services.http import Problem
from services.search import rerank
from services.search.main import create_app
from services.search.query import is_topic
from services.service_auth import CallerSettings
from tests.test_alpha_search import serving


def test_only_explicit_topic_relevance() -> None:
    assert is_topic(SearchRequest(q="transformers", flow="topic"))
    assert not is_topic(SearchRequest(q="vaswani attention"))
    for q in [
        "10.1234/abc",
        "corpusid:123",
        "123",
        "P17-1001",
        "conf/acl/Smith24",
        "1706.03762",
        "arxiv:1706.03762",
    ]:
        assert not is_topic(SearchRequest(q=q, flow="topic"))
    for sort in ("year_desc", "citations_desc"):
        assert not is_topic(SearchRequest(q="urban heat", flow="topic", sort=sort))


async def test_topic_window_and_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    upstream = FastAPI()
    token, encoder_token = secrets.token_urlsafe(), secrets.token_urlsafe()
    warm = asyncio.Event()
    blocked, release = asyncio.Event(), asyncio.Event()
    calls: list[str] = []
    _mode = "normal"

    @upstream.post("/v1/encode")
    async def encode(request: Request) -> dict[str, Any]:
        assert request.headers["authorization"] == f"Bearer {encoder_token}"
        text = (await request.json())["q"]
        calls.append(text)
        if _mode == "slow_encode" and text != "warmup":
            await asyncio.sleep(1)
        if text == "warmup":
            await warm.wait()
            if len(calls) == 1:
                return {}  # Bad first warm-up must allow another attempt.
        return {
            "config_sha256": GRANITE_R2_V1.sha256,
            "run": GRANITE_R2_V1.run,
            "transform": "raw" if _mode != "mismatch" or text == "warmup" else "corpus_centered",
            "vector": [1.0] + [0.0] * 767,
        }

    @upstream.post("/")
    async def vectors(request: Request) -> Response:
        assert request.query_params["cancel_http_readonly_queries_on_client_close"] == "1"
        assert request.query_params["readonly"] == "1"
        assert request.query_params["param_ids"] == "[1, 2, 3]"
        if _mode == "slow":
            await asyncio.sleep(1)
        if _mode == "parallel" and not blocked.is_set():
            blocked.set()
            await release.wait()
            return Response(b"")
        rows = b"".join(
            struct.pack("<Qf768s", i, 0.1, data)
            for i, data in [(3, b"\x00\x01"), (1, b"\xff"), (2, b"\x01")]
        )
        return Response(rows[:-1] if _mode == "partial" else rows)

    @upstream.post("/papers/_search")
    async def keywords(request: Request) -> dict[str, Any]:
        body = await request.json()
        filters = body["query"]["bool"]["filter"]
        ids = ["1", "2", "3", "4"]
        index = "papers"
        if "terms" in filters[0]:
            ids = sorted(filters[0]["terms"]["corpusid"])
            if _mode == "unavailable":
                raise HTTPException(503)
            if _mode == "rollover":
                index = "new-index"
            if _mode == "missing":
                ids.pop()
        else:
            assert filters == [{"term": {"isopenaccess": True}}]
        hits: list[dict[str, Any]] = [
            {"_index": index, "fields": {"paper": [{"corpusid": i}]}} for i in ids
        ]
        if "post_filter" in body:
            q = body["query"]["bool"]["should"][0]["multi_match"]["query"]
            title = {"query": q, "operator": "and", "_name": "title"}
            assert body["post_filter"] == {
                "bool": {"must": {"match_all": {}}, "should": {"match": {"title.exact": title}}}
            }
            if q == "partial title":
                hits[0]["matched_queries"] = ["title"]
            if q == "second title":
                hits[1]["matched_queries"] = ["title"]
        start = body.get("from", 0)
        return {
            "timed_out": False,
            "_shards": {"total": 1, "successful": 1, "failed": 0},
            "hits": {
                "total": {"value": len(ids), "relation": "eq"},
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

            async def page(
                q: str, offset: int = 0, expected: str = "", *, status: int = 200
            ) -> dict[str, Any]:
                response = await client.post(
                    "/v1/papers",
                    json={
                        "q": q,
                        "flow": "topic",
                        "offset": offset,
                        "limit": 2,
                        "open_access": True,
                    },
                )
                assert response.status_code == status
                if expected:
                    assert response.headers["X-OK-Search-Order"] == expected
                return response.json()

            async def until_warm() -> None:
                async with asyncio.timeout(3):
                    for i in range(50):
                        result = await page(f"probe {len(calls)} {i}")
                        if result["data"][0]["id"] == "2":
                            return
                pytest.fail("encoder did not recover")

            now = rerank.monotonic()
            monkeypatch.setattr(rerank, "monotonic", lambda: now)
            first, _ = await asyncio.gather(page("cold"), page("cold"))
            assert calls == ["warmup"]
            warm.set()
            await until_warm()
            assert calls[:2] == ["warmup", "warmup"]
            assert (await page("cold", 2, "keyword_cached"))["ranking"] == first["ranking"]
            assert (await page("cold", 3))["ranking"] == first["ranking"]

            await page("hot", 3, "keyword_tail")
            a = await page("hot", expected="granite_rrf")
            _mode = "unavailable"
            await page("hot", 2, status=503)
            _mode = "slow"
            b = await page("hot", 2, "granite_rrf")
            assert [p["id"] for p in a["data"] + b["data"]] == ["2", "1", "3", "4"]
            assert a["meta"]["total"] == 4 and a["meta"]["next_offset"] == 2
            assert a["ranking"] == b["ranking"] == (await page("hot", 3))["ranking"]
            assert calls.count("hot") == 1

            _mode = "normal"
            assert (await page("partial title", expected="keyword_title"))["data"] == first["data"]
            await page("second title", expected="granite_rrf")
            _mode = "partial"
            await page("retry", expected="keyword_vectors_invalid")
            _mode = "normal"
            now += 59
            for q in ("cold", "retry"):
                await page(q, 2, "keyword_cached")
            now += 1
            for q in ("cold", "retry"):
                await page(q, expected="granite_rrf")
            await page("partial title", 2, "keyword_cached")

            _mode = "parallel"
            pending = asyncio.create_task(page("race"))
            await asyncio.wait_for(blocked.wait(), 2)
            winner = await page("race", expected="granite_rrf")
            release.set()
            assert await pending == winner

            _mode = "normal"
            await page("renew")
            now += 14 * 60
            await page("renew", 2)
            now += 2 * 60
            await page("renew")
            assert calls.count("renew") == 1
            now += 15 * 60
            await page("renew")
            assert calls.count("renew") == 2

            for _mode, reason in [
                ("partial", "vectors_invalid"),
                ("slow", "vectors_timeout"),
                ("missing", "snapshot"),
                ("rollover", "snapshot"),
                ("slow_encode", "encoder_timeout"),
                ("mismatch", "encoder_invalid"),
            ]:
                if _mode == "slow_encode":
                    warm.clear()
                result = await page(_mode, expected=f"keyword_{reason}")
                assert result["data"] == first["data"]
                if _mode == "missing":
                    _mode = "normal"
                    now += 60
                    await page("missing", expected="granite_rrf")
                if _mode == "slow_encode":
                    await page("restarting", expected="keyword_warming")
                    warm.set()
                    _mode = "normal"
                    await until_warm()


@pytest.mark.parametrize(
    ("encoder", "store", "outcome"),
    [
        ("ok", "ok", "granite_rrf"),
        ("fail", "slow", "keyword_encoder_unavailable"),
        ("fail", "invalid", "keyword_encoder_unavailable"),
        ("slow", "slow", "keyword_encoder_timeout"),
        ("ok", "invalid", "keyword_vectors_invalid"),
        ("ok", "bad_id", "keyword_vectors_invalid"),
        ("ok", "slow", "keyword_vectors_timeout"),
        ("ok", "empty", "keyword_vectors_empty"),
    ],
)
async def test_order_overlaps_and_prioritizes_encoding(
    monkeypatch: pytest.MonkeyPatch, encoder: str, store: str, outcome: str
) -> None:
    origin = HttpUrl("https://example.org")
    ranker = rerank.Reranker(origin, CallerSettings(), origin, "user", SecretStr("test"), None)
    ready = Mock()
    started, cancelled = asyncio.Event(), asyncio.Event()

    async def encode() -> list[float]:
        if encoder != "ok":
            await started.wait()
            if encoder == "slow":
                await asyncio.Event().wait()
            raise Problem(503, "upstream_unavailable")
        await asyncio.sleep(0.1)
        return [1.0] + [0.0] * 767

    async def vectors(ids: list[int]) -> bytes:
        started.set()
        if store == "slow":
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
                raise
        if store == "invalid":
            raise ValueError
        if store == "empty":
            return b""
        await asyncio.sleep(0.1)
        return struct.pack("<Qf768s", ids[0], 1, b"\x01")

    monkeypatch.setattr(ranker, "ready", ready)
    monkeypatch.setattr(ranker, "vectors", vectors)
    loop = asyncio.get_running_loop()
    start = loop.time()
    papers = ["1", "bad" if store == "bad_id" else "2"]
    result, actual = await ranker.order(papers, asyncio.create_task(encode()), start + 0.3)
    assert actual == outcome
    assert started.is_set() == (store != "bad_id")
    if outcome == "granite_rrf":
        assert loop.time() - start < 0.2 and result == papers
    else:
        assert result is None
    if encoder != "ok":
        ready.assert_called_once_with(restart=True)
    else:
        ready.assert_not_called()
    assert cancelled.is_set() == (store == "slow")


def test_missing_and_zero_vectors_keep_their_rank() -> None:
    rows = b"".join(
        struct.pack("<Qf768s", i, 1, data)
        for i, data in [(1, b"\xff"), (2, b""), (4, b"\x01"), (5, b"\x00\x01")]
    )
    query = [1.0] + [0.0] * 767
    assert rerank.fuse([1, 2, 3, 4, 5], rows, query) == [1, 3, 0, 2, 4]
    with pytest.raises(ValueError):
        rerank.fuse([1, 2, 3, 4], rows, query)
