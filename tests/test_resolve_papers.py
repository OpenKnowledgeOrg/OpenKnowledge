"""Matching reference lists through the app and search, against a real OpenSearch.

test_search_e2e runs ``check_resolve`` on the index it builds, and ``check_common_titles`` on an
index of its own. Set OK_TEST_OPENSEARCH_URL to a disposable OpenSearch on loopback, without
security, to run both here on a few hand-made documents.
"""

import json
import os
from typing import Any
from uuid import uuid4

import httpx
import pytest

from openknowledge_contracts.resolve import MAX_CANDIDATES, MAX_REFERENCES, Reference
from openknowledge_contracts.search.contract import index_body
from openknowledge_contracts.search.papers import PAPERS
from services.http import Problem
from services.search.resolve import resolutions
from tests.test_alpha_search import search_client

RESOLVE = "/api/v1/papers/resolve"
TITLE = "A Synthetic Paper"


async def check_resolve(origin: str, index: str) -> None:
    """Paper 101 has DOI 10.1000/EXAMPLE.1, arXiv 2609.00001, first author A. Doe, year 2006."""
    references: list[dict[str, Any]] = [
        {"doi": "10.1000/example.1"},
        {"arxiv": "2609.00001v2", "title": "Wrong title"},
        {"title": "A synthetic paper.", "author": "Doe", "year": 2006},
        {"doi": "10.1000/missing", "title": TITLE, "author": "Doe", "year": 2006},
        {"doi": "https://doi.org/10.1000/EXAMPLE.1"},
        {"arxiv": "arXiv:2609.00001"},
        {"title": TITLE, "author": "Doe", "year": 2007},
        {"title": TITLE, "author": "Roe", "year": 2006},
        {"title": TITLE},
        {"title": "A Synthetic Paper on Something Else Entirely", "year": 2006},
        {"doi": "10.1000/missing"},
        # The arXiv ID differs from the paper the DOI names: not sure.
        {"doi": "10.1000/example.1", "arxiv": "2609.99999"},
        {"doi": "https://doi.org/10.1000%2FEXAMPLE.1"},
        {"doi": "10.48550/arXiv.2609.00001"},
        {"arxiv": "https://arxiv.org/abs/2609.00001/"},
    ]
    async with search_client(origin) as client:
        response = await client.post(RESOLVE, json={"references": references})
        result = response.raise_for_status().json()
        assert result["snapshot"] == index
        assert [(r["status"], r["by"], [p["id"] for p in r["papers"]]) for r in result["data"]] == [
            ("matched", "doi", ["101"]),
            ("matched", "arxiv", ["101"]),
            ("matched", "title", ["101"]),
            # Another DOI may be the published version of a preprint, or the other way round.
            ("uncertain", None, ["101"]),
            ("matched", "doi", ["101"]),
            ("matched", "arxiv", ["101"]),
            ("uncertain", None, ["101"]),
            ("uncertain", None, ["101"]),
            ("uncertain", None, ["101"]),
            ("not_found", None, []),
            ("not_found", None, []),
            ("uncertain", None, ["101"]),
            ("matched", "doi", ["101"]),
            ("matched", "arxiv", ["101"]),
            ("matched", "arxiv", ["101"]),
        ]
        too_many = {"references": [{"doi": "10.1000/example.1"}] * (MAX_REFERENCES + 1)}
        bodies = [too_many, *({"references": [r]} for r in ({"year": 2006}, {"doi": "x"}))]
        # A DOI with a control character.
        bodies.append({"references": [{"doi": "10.1000/a\x01b"}]})
        for body in bodies:
            assert (await client.post(RESOLVE, json=body)).status_code == 400


def _paper(corpusid: str, title: str, year: int, author: str, **ids: str) -> dict[str, Any]:
    return {
        "corpusid": corpusid,
        "contract_version": 3,
        "title": title,
        "authors": [{"name": author}],
        "year": year,
        "externalids": ids,
        "source_release": "2026-10-13",
    }


# More papers with the same title and year than one search looks at, one of another year, and an
# old arXiv ID, which reference lists often write with its subject class.
_OTHERS = [
    *(_paper(str(400 + i), "Introduction", 2019, f"C. Li{i}") for i in range(11)),
    _paper("420", "Introduction", 2020, "D. Wang"),
    _paper("430", "Knots in three dimensions", 2003, "E. Roe", ArXiv="math/0309136"),
]


def _point(to: list[str], away: list[str]) -> dict[str, Any]:
    """Alias actions that move the papers alias from some indexes to others."""
    moves = [("remove", name) for name in away] + [("add", name) for name in to]
    return {"actions": [{move: {"index": name, "alias": PAPERS.name}} for move, name in moves]}


async def check_common_titles(origin: str) -> None:
    """Match against an index of its own, to which the alias points for as long as this runs."""
    references: list[dict[str, Any]] = [
        {"title": "Introduction", "author": "Wang", "year": 2020},
        # The paper has no DOI, so the reference's DOI does not differ from it.
        {"title": "Introduction", "author": "Wang", "year": 2020, "doi": "10.1000/other"},
        {"title": "Introduction", "author": "Li3", "year": 2019},
        {"arxiv": "math.GT/0309136v1"},
    ]
    index = f"papers-v3-common-{uuid4().hex}"
    mapped = index_body(PAPERS, shards=1)
    async with httpx.AsyncClient(base_url=origin, trust_env=False, timeout=30) as store:
        created = await store.put(
            index, json={"mappings": mapped.mappings, "settings": mapped.settings}
        )
        created.raise_for_status()
        aliased = await store.get(f"_alias/{PAPERS.name}")
        before = list(aliased.json()) if aliased.status_code == 200 else []

        try:
            for item in _OTHERS:
                put = await store.put(f"{index}/_doc/{item['corpusid']}", json=item)
                put.raise_for_status()
            (await store.post(f"{index}/_refresh")).raise_for_status()
            (await store.post("_aliases", json=_point([index], before))).raise_for_status()
            async with search_client(origin) as client:
                response = await client.post(RESOLVE, json={"references": references})
                result = response.raise_for_status().json()["data"]
        finally:
            if before:
                (await store.post("_aliases", json=_point(before, [index]))).raise_for_status()
            await store.delete(index)
    assert [(r["status"], r["by"]) for r in result] == [
        ("matched", "title"),
        ("matched", "title"),
        ("uncertain", None),
        ("matched", "arxiv"),
    ]
    assert [p["id"] for p in result[0]["papers"]] == ["420"]
    assert len(result[2]["papers"]) == MAX_CANDIDATES
    assert [p["id"] for p in result[3]["papers"]] == ["430"]


def test_failed_searches_are_not_checked() -> None:
    def reply(*, timed_out: bool) -> bytes:
        shards = {"total": 1, "successful": 1, "failed": 0}
        hits: dict[str, Any] = {"total": {"value": 0, "relation": "eq"}, "hits": []}
        return json.dumps({"timed_out": timed_out, "_shards": shards, "hits": hits}).encode()

    references = [Reference(doi=f"10.1000/{name}") for name in "abc"]
    answer = resolutions(references, [reply(timed_out=False), reply(timed_out=True), None])
    assert [r.status for r in answer.data] == ["not_found", "not_checked", "not_checked"]
    # An error never looks like "not found".
    with pytest.raises(Problem) as failed:
        resolutions(references[:2], [reply(timed_out=True), None])
    assert failed.value.status == 503


def test_reference_forms() -> None:
    assert Reference(doi="https://doi.org/10.1002/%28SICI%291097").doi == "10.1002/(SICI)1097"
    assert Reference(doi="doi:10.1000/a%28b").doi == "10.1000/a%28b"
    preprint = Reference(doi="10.48550/ARXIV.2609.00001", title="T")
    assert (preprint.doi, preprint.arxiv) == (None, "2609.00001")
    with pytest.raises(ValueError, match="conflicting arXiv"):
        Reference(doi="10.48550/arXiv.2609.00001", arxiv="2609.00002")
    same = Reference(doi="10.48550/arXiv.math/0309136", arxiv="math.GT/0309136v1")
    assert (same.doi, same.arxiv) == (None, "math.GT/0309136v1")
    assert Reference(arxiv="https://arxiv.org/abs/2609.00001v2/").arxiv == "2609.00001v2"
    for doi in ("10.1000/a\x01b", "10.1000/a\x7fb", "10.1000/a b"):
        with pytest.raises(ValueError):
            Reference(doi=doi)


def test_unreadable_hit_is_not_checked() -> None:
    shards = {"total": 1, "successful": 1, "failed": 0}
    hit = {"_index": "papers-v3-x", "fields": {"paper": [{"corpusid": "not a number"}]}}
    hits = {"total": {"value": 1, "relation": "eq"}, "hits": [hit]}
    bad = json.dumps({"timed_out": False, "_shards": shards, "hits": hits}).encode()
    empty: dict[str, Any] = {"total": {"value": 0, "relation": "eq"}, "hits": []}
    good = json.dumps({"timed_out": False, "_shards": shards, "hits": empty}).encode()
    references = [Reference(doi=f"10.1000/{name}") for name in "ab"]
    answer = resolutions(references, [bad, good])
    assert [r.status for r in answer.data] == ["not_checked", "not_found"]


async def test_resolve_against_opensearch() -> None:
    origin = os.environ.get("OK_TEST_OPENSEARCH_URL")
    if not origin:
        pytest.skip("requires a disposable OpenSearch")
    index = f"papers-v3-resolve-{uuid4().hex}"
    body = index_body(PAPERS, shards=1)
    document = {
        "corpusid": "101",
        "contract_version": 3,
        "title": TITLE,
        "authors": [{"name": "A. Doe", "authorId": "1001"}, {"name": "B. Roe"}],
        "year": 2006,
        "externalids": {"DOI": "10.1000/EXAMPLE.1", "ArXiv": "2609.00001"},
        "source_release": "2026-10-13",
    }
    async with httpx.AsyncClient(base_url=origin, trust_env=False, timeout=30) as store:
        created = await store.put(
            index, json={"mappings": body.mappings, "settings": body.settings}
        )
        created.raise_for_status()
        try:
            await store.put(f"{index}/_doc/{document['corpusid']}", json=document)
            await store.post(f"{index}/_refresh")
            await store.post(
                "_aliases", json={"actions": [{"add": {"index": index, "alias": PAPERS.name}}]}
            )
            await check_resolve(origin, index)
            await check_common_titles(origin)
        finally:
            await store.delete(index)
