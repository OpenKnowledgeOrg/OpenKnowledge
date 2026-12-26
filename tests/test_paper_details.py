"""The browser-facing detail route and private search against an isolated store."""

import os
from datetime import date
from typing import Any

import httpx
import pytest
from fastapi import FastAPI, Request

from openknowledge_contracts.api import MAX_ABSTRACT, MAX_LOOKUP, PaperBatch
from services.search.main import create_app
from services.search.papers import Settings
from tests.test_alpha_search import search_client, serving


async def test_detail_access(monkeypatch: pytest.MonkeyPatch) -> None:
    for field in Settings.model_fields:
        monkeypatch.delenv(field.upper(), raising=False)
    transport = httpx.ASGITransport(create_app())
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        assert (await c.get("/v1/papers/42")).status_code == 403


async def test_paper_details() -> None:
    store = FastAPI()
    corpus_id = str(2**64 - 1)
    path = f"/api/v1/papers/{corpus_id}"
    source: dict[str, Any] = {
        "corpusid": corpus_id,
        "contract_version": 3,
        "title": "Test record",
        "abstract": "a" * 900,
        "abstract_source": "openalex",
        "tldr": "b" * 500,
        "citationcount": 0,
        "externalids": {"DOI": "10.1000/example"},
        "authors": ["A. Doe"],
        "cited_authors": ["A. Doe", "B. Roe"],
        "cited_author_ids": ["123", None],
        "journal": "Journal",
        "volume": "3",
        "pages": "1-9",
        "publicationdate": "2026-13-01",
        "publicationtypes": ["Review"],
        "private": "withheld",
    }
    hit = {"fields": {"paper": [source]}, "_index": "papers-v3-test"}
    hits = [hit]
    reads = 0

    @store.post("/papers/_search")
    async def read(request: Request) -> dict[str, Any]:
        nonlocal reads
        reads += 1
        assert "cookie" not in request.headers
        assert request.headers["authorization"].startswith("Basic ")
        body = await request.json()
        assert body["size"] == 1
        assert body["query"]["bool"]["should"][0]["term"]["corpusid"]["value"] == corpus_id
        assert body["script_fields"]["paper"]["script"]["params"]["citation"]
        return {
            "timed_out": False,
            "_shards": {"total": 1, "successful": 1, "failed": 0},
            "hits": {"total": {"relation": "eq", "value": len(hits)}, "hits": hits},
        }

    async with serving(store) as origin, search_client(origin) as client:
        for invalid in ("01", "-1", "abc", str(2**64)):
            assert (await client.get(f"/api/v1/papers/{invalid}")).status_code == 400
        assert reads == 0
        result = await client.get(path)
        paper = result.raise_for_status().json()
        assert result.headers["cache-control"] == "no-store"
        assert paper["id"] == corpus_id and paper["snapshot"] == hit["_index"]
        assert paper["release"] is paper["licence"] is paper["retracted"] is None
        assert paper["abstract_source"] == "openalex" and paper["abstract"] == source["abstract"]
        assert paper["tldr"] == source["tldr"] and not paper["tldr_truncated"]
        assert paper["citation_count"] == 0 and "withheld" not in result.text
        assert paper["authors"] == ["A. Doe"]
        assert paper["citation"] == {
            "authors": ["A. Doe", "B. Roe"],
            "author_ids": ["123", None],
            "journal": "Journal",
            "volume": "3",
            "pages": "1-9",
            "publication_date": None,
            "publication_types": ["Review"],
        }

        source.update(abstract_source=None, source_release="2026-11-01")
        paper = (await client.get(path)).raise_for_status().json()
        assert paper["abstract"] is paper["abstract_source"] is None
        assert paper["release"] == "2026-11-01"
        source.update(abstract_source="s2", abstract="x" * (MAX_ABSTRACT + 1))
        paper = (await client.get(path)).raise_for_status().json()
        assert paper["abstract_truncated"] and len(paper["abstract"]) == MAX_ABSTRACT

        # A citation beyond its bounds is no paper page.
        source["volume"] = "x" * 65
        assert (await client.get(path)).status_code == 503
        source["volume"] = "3"
        source["corpusid"] = "42"
        assert (await client.get(path)).status_code == 503
        hits.clear()
        missing = await client.get(path)
        assert missing.status_code == 404 and missing.json()["code"] == "paper_not_found"
        client.cookies.clear()
        assert (await client.get(path)).status_code == 401
        assert reads == 6


async def test_batch_lookup() -> None:
    store = FastAPI()
    sources: list[dict[str, Any]] = [
        {"corpusid": i, "title": f"Paper {i}", "cited_authors": [], "publicationtypes": []}
        for i in ("7", "8")
    ]
    sources[0]["publicationdate"] = "2026-02-03"
    asked: list[Any] = []

    @store.post("/papers/_search")
    async def read(request: Request) -> dict[str, Any]:
        body = await request.json()
        asked.append(body["query"]["bool"]["filter"][0]["terms"]["corpusid"])
        assert body["size"] == len(asked[-1]) and not body.get("sort")
        assert body["script_fields"]["paper"]["script"]["params"]["authors_limit"] == 50
        hits = [{"fields": {"paper": [s]}, "_index": "papers-v3-test"} for s in sources]
        return {
            "timed_out": False,
            "_shards": {"total": 1, "successful": 1, "failed": 0},
            "hits": {"total": {"relation": "eq", "value": len(hits)}, "hits": hits},
        }

    async with serving(store) as origin, search_client(origin):
        headers = {"Authorization": f"Bearer {os.environ['OK_SEARCH_TOKEN']}"}
        url = os.environ["OK_SEARCH_URL"]
        async with httpx.AsyncClient(base_url=url, headers=headers, trust_env=False) as s:
            for ids in ([], ["7", "7"], [str(i) for i in range(MAX_LOOKUP + 1)], ["x"]):
                assert (await s.post("/v1/papers/batch", json={"ids": ids})).status_code == 400
            assert not asked
            found = await s.post("/v1/papers/batch", json={"ids": ["9", "8", "7"]})
            papers = PaperBatch.model_validate_json(found.raise_for_status().content).data
            assert [p.id for p in papers] == ["8", "7"] and asked == [["9", "8", "7"]]
            assert papers[1].citation.publication_date == date(2026, 2, 3)
            # A paper that was not asked for means the store is not what it seems.
            assert (await s.post("/v1/papers/batch", json={"ids": ["7"]})).status_code == 503
