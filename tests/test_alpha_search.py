"""Real app and private search entry points against an explicit loopback store fixture."""

import asyncio
import json
import secrets
import socket
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any

import httpx
import pytest
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from openknowledge_contracts.api import SearchRequest
from services.app.main import create_app as web
from services.app.settings import Settings as AppSettings
from services.observability import logger
from services.search.main import create_app as search
from services.search.papers import Settings as SearchSettings
from services.search.query import build_query

PAPERS = "/api/v1/papers"


@asynccontextmanager
async def serving(app: FastAPI, *, proxy: bool = False) -> AsyncGenerator[str]:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen()
        url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        server = uvicorn.Server(
            uvicorn.Config(
                app,
                log_config=None,
                access_log=False,
                ws="none",
                proxy_headers=proxy,
                forwarded_allow_ips="127.0.0.1",
            )
        )
        task = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            yield url
        finally:
            server.should_exit = True
            await task


async def test_access_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in AppSettings.model_fields | SearchSettings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)
    for app, path in [(web(), PAPERS), (search(), "/v1/papers")]:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app), base_url="http://test"
        ) as c:
            denied = await c.post(
                path, json={"q": "example"}, headers={"Authorization": "Bearer x"}
            )
            assert denied.status_code == 403


@asynccontextmanager
async def search_client(origin: str) -> AsyncGenerator[httpx.AsyncClient]:
    with pytest.MonkeyPatch.context() as patch:
        for name in AppSettings.model_fields | SearchSettings.model_fields:
            patch.delenv(name.upper(), raising=False)
        patch.setenv("OK_SEARCH_TOKEN", secrets.token_urlsafe())
        patch.setenv("OPENSEARCH_USERNAME", "test-reader")
        patch.setenv("OPENSEARCH_PASSWORD", secrets.token_urlsafe())
        patch.setenv("OPENSEARCH_URL", origin)
        async with serving(search()) as private:
            patch.setenv("OK_APP_MODE", "dev")
            patch.setenv("OK_SEARCH_URL", private)
            async with (
                serving(web()) as public,
                httpx.AsyncClient(base_url=public, trust_env=False) as client,
            ):
                assert (await client.post(PAPERS, json={"q": "test"})).status_code == 401
                login = await client.get(
                    "/api/v1/auth/login", headers={"Sec-Fetch-Site": "same-origin"}
                )
                assert login.status_code == 303
                yield client


def covered(body: dict[str, Any]) -> list[list[str]] | None:
    """The words of a search's cover bonus, each with its accepted spellings, if it has one."""
    scored = body["rescore"][0]["query"]["rescore_query"]["bool"]["should"]
    bonus = [c["constant_score"] for c in scored if "constant_score" in c]
    if not bonus:
        return None
    assert len(bonus) == 1 and bonus[0]["boost"] == 30
    clauses = [
        m
        for word in bonus[0]["filter"]["bool"]["must"]
        for m in word.get("bool", {}).get("should", [word])
    ]
    # Every term the analyzer makes of a piece, all in the title or all in the authors.
    assert all(m["multi_match"]["operator"] == "and" for m in clauses)
    return [
        [m["multi_match"]["query"] for m in word["bool"]["should"]]
        if "bool" in word
        else [word["multi_match"]["query"]]
        for word in bonus[0]["filter"]["bool"]["must"]
    ]


def words(body: dict[str, Any]) -> dict[str, Any]:
    """What a paper search looks for in each field."""
    queries = body["query"]["bool"]["should"][0]["dis_max"]["queries"]
    return {field: match for query in queries for field, match in query["match"].items()}


def test_cover_bonus_counts_only_the_words_a_title_keeps() -> None:
    def bonus(request: SearchRequest | str) -> list[list[str]] | None:
        request = SearchRequest(q=request) if isinstance(request, str) else request
        _, body = build_query(request, fixes={"teh": "the", "smiht": "smith"})
        return covered(body) if "rescore" in body else None

    assert bonus("smiht graph") == [["smiht", "smith"], ["graph"]]
    # Stop words, also with "'s" or after a correction, leave too few words for a bonus.
    assert bonus("that's graph") is None
    assert bonus("teh graph") is None
    assert bonus("teh graph smiht") == [["graph"], ["smiht", "smith"]]
    # One clause per piece between spaces; the index's analyzer splits it as it split the title.
    assert bonus("graph 3.14 u-net") == [["graph"], ["3.14"], ["u-net"]]
    # At most seven words, also in scripts that split into more words than they hold.
    assert bonus("one two three four five six seven")
    assert bonus("x\u0301" * 250) is None
    # Identifiers, other sorts and the topic flow get no bonus.
    assert bonus("doi:10.1000/x") is None
    assert bonus(SearchRequest(q="smith graph", sort="year_desc")) is None
    assert bonus(SearchRequest(q="smith graph", flow="topic")) is None


def test_sorted_search_requires_each_word_with_either_spelling() -> None:
    request = SearchRequest(q="smiht and graph", sort="year_desc")
    body: dict[str, Any] = build_query(request, fixes={"smiht": "smith"})[1]
    name, topic = body["query"]["bool"]["should"][0]["bool"]["must"]
    assert [m["multi_match"]["query"] for m in name["bool"]["should"]] == ["smiht", "smith"]
    assert topic["multi_match"]["query"] == "graph"


async def check_indexed_search(origin: str, index: str) -> None:
    """Exercise both services on the real base index created by test_search_e2e."""
    async with search_client(origin) as client:
        for q, interpretation in (
            ("doi:10.1000/example.1", "DOI"),
            ("https://arxiv.org/abs/2609.00001", "ArXiv"),
            ("https://pubmed.ncbi.nlm.nih.gov/41486930/", "PubMed"),
            ("synthetci", "paper"),
        ):
            result = await client.post(PAPERS, json={"q": q})
            page = result.raise_for_status().json()
            assert page["meta"]["snapshot"] == index
            assert page["meta"]["interpretation"] == interpretation
            assert [item["id"] for item in page["data"]] == ["101"]
            assert page["data"][0]["authors"] == ["A. Doe", "B. Roe"]
            assert page["data"][0]["author_ids"] == ["1001", None]
        for query in ({"q": "synthetci", "flow": "topic"}, {"q": "doi:10.1000/example.2"}):
            result = await client.post(PAPERS, json=query)
            assert result.raise_for_status().json()["data"] == []
        query = dict(q="papers", flow="topic", year_from=2006, open_access=True, citation_max=3)
        result = await client.post(PAPERS, json=query)
        assert [item["id"] for item in result.raise_for_status().json()["data"]] == ["101"]


async def test_search(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    store = FastAPI()
    received: list[dict[str, Any]] = []
    source: dict[str, Any] = {
        "corpusid": "42",
        "title": "Test paper",
        "contract_version": 3,
        "citationcount": 0,
        "source_release": "2026-11-01",
        "private": "withheld",
        "abstract": "withheld without a known source",
        "externalids": {"ArXiv": "2401.12345"},
        "authors": ["Test Author"],
        "author_ids": ["12", "34"],
        "author_count": 1,
    }
    hit = {"_index": "papers-v3-test", "fields": {"paper": [source]}}
    reply: dict[str, Any] = {
        "timed_out": False,
        "_shards": {"total": 1, "successful": 1, "failed": 0},
        "hits": {"total": {"relation": "eq", "value": 1}, "hits": [hit]},
    }

    @store.post("/papers/_search")
    async def read(request: Request) -> JSONResponse:
        assert request.headers["authorization"].startswith("Basic ")
        assert "cookie" not in request.headers
        assert request.url.query == "allow_partial_search_results=true"
        received.append(await request.json())
        return JSONResponse(reply)

    async with serving(store) as origin, search_client(origin) as client:
        monkeypatch.setattr(logger, "handlers", [caplog.handler])
        for query in (
            {"q": "x", "limit": 21},
            {"q": "x", "offset": 9999},
            {"q": "x", "index": "other"},
            {"q": "doi:"},
            {"q": "字" * 101},
        ):
            assert (await client.post(PAPERS, json=query)).status_code == 400
        # Search text in a URL is refused, also next to a valid body. With a web build, the
        # static files answer the GET.
        assert (await client.get(PAPERS, params={"q": "x"})).status_code in {404, 405}
        in_url = await client.post(PAPERS, params={"q": "x"}, json={"q": "x"})
        assert in_url.status_code == 400
        assert not received

        result = await client.post(PAPERS, json={"q": "https://doi.org/10.48550/arXiv.2401.12345"})
        assert result.status_code == 200
        assert result.headers["cache-control"] == "no-store"
        trace = result.headers["x-request-id"]
        assert {
            json.loads(record.message)["service"]
            for record in caplog.records
            if trace in record.message
        } == {"ok-search", "ok-app"}
        assert "2401.12345" not in caplog.text
        assert "withheld" not in result.text
        meta = result.json()["meta"]
        assert meta["interpretation"] == "ArXiv" and meta["snapshot"] == "papers-v3-test"
        paper = result.json()["data"][0]
        assert paper["release"] == "2026-11-01" and paper["source"] == "s2"
        assert paper["citation_count"] == 0 and paper["authors"] == ["Test Author"]
        assert not any(paper["author_ids"] or [])
        assert paper["open_access"] is None and paper["retracted"] is None
        clauses = received.pop()["query"]["bool"]["should"]
        assert (
            len(clauses) == 1 and clauses[0]["term"]["externalids.ArXiv"]["value"] == "2401.12345"
        )

        source.update(abstract_source="openalex", abstract="a" * 650)
        query = dict(
            q="test topic",
            flow="topic",
            year_from=2012,
            open_access=False,
            citation_min=5,
            sort="citations_desc",
        )
        result = await client.post(PAPERS, json=query)
        paper = result.json()["data"][0]
        assert paper["abstract_source"] == "openalex" and paper["abstract"] == "a" * 599 + "…"
        body = received.pop()
        assert body["sort"][0]["citationcount"]["order"] == "desc"
        topic = body["query"]["bool"]
        required = topic["should"][0]["bool"]["must"]
        assert [c["multi_match"]["query"] for c in required] == ["test", "topic"]
        assert all("authors.name" not in c["multi_match"]["fields"] for c in required)
        assert topic["filter"] == [
            {"range": {"year": {"gte": 2012}}},
            {"range": {"citationcount": {"gte": 5}}},
            {"term": {"isopenaccess": False}},
        ]

        failed = {"total": 2, "successful": 1, "failed": 1}
        changes: list[tuple[dict[str, Any], int]] = [
            ({"terminated_early": True}, 503),
            ({"timed_out": True}, 504),
            ({"timed_out": True, "_shards": failed}, 503),
        ]
        for change, code in changes:
            with monkeypatch.context() as patch:
                for key, value in change.items():
                    patch.setitem(reply, key, value)
                error = await client.post(PAPERS, json={"q": "tset paper"})
            assert error.status_code == code and "Test paper" not in error.text
            assert error.headers["content-type"] == "application/problem+json"

        # A likely misspelling is searched again with the correction added.
        option = {"text": "test", "score": 0.8, "freq": 1000}
        unsure = {"text": "papers", "score": 0.7, "freq": 1000}
        reply["suggest"] = {
            "spelling": [
                {"text": "tset", "offset": 0, "length": 4, "options": [option]},
                {"text": "papr", "offset": 9, "length": 4, "options": [unsure]},
            ]
        }
        received.clear()
        result = await client.post(PAPERS, json={"q": "Tset the papr"})
        assert result.status_code == 200
        first, second = received
        assert first["suggest"]["spelling"]["text"] == "Tset the papr"
        assert "suggest" not in second
        assert words(first)["title"]["query"] == "Tset the papr"
        assert words(second)["title"]["query"] == "Tset the papr test"
        scored = second["rescore"][0]["query"]["rescore_query"]["bool"]["should"]
        phrases = [clause["match_phrase"]["title"]["query"] for clause in scored[1:3]]
        assert phrases == ["Tset the papr", "test the papr"]
        # A short search whose words are all in a title or the authors earns a bonus; a corrected
        # word counts as written or as corrected, and stop words do not count.
        assert covered(first) == [["Tset"], ["papr"]]
        assert covered(second) == [["Tset", "test"], ["papr"]]
        # A whole title may miss one word, and one of each pair of a word and its correction.
        await client.post(PAPERS, json={"q": "How does tset work on one two three four"})
        fields = words(received[-1])
        assert fields["title"]["query"] == "How does tset work on one two three four test"
        assert fields["title"]["minimum_should_match"] == "-2"
        assert covered(received[-1]) is None  # a whole title gets no bonus
        assert fields["abstract"]["query"].split() == "tset work on one two three four test".split()
        # Only title.exact finds a title of nothing but stop words.
        await client.post(PAPERS, json={"q": "That's it—or not?"})
        assert "title.exact" in words(received[-1])
        # A long search without a match is not repeated.
        del reply["suggest"]
        reply["hits"] = {"total": {"relation": "eq", "value": 0}, "hits": []}
        received.clear()
        for q, searches in (("one two three four five six seven eight", 1), ("one two", 3)):
            assert (await client.post(PAPERS, json={"q": q})).json()["data"] == []
            assert len(received) == searches
