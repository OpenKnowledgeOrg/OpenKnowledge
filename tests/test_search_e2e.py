"""The indexing flow against ClickHouse and OpenSearch in Docker, which CI must have."""

from __future__ import annotations

import asyncio
import json
from datetime import date
from itertools import product
from typing import Any, cast

import httpx
import pytest
from click.testing import CliRunner

from openknowledge_contracts.api import (
    MAX_ABSTRACT,
    MAX_CITED_AUTHORS,
    MAX_LOOKUP,
    MAX_PAGE,
    Citation,
    Flow,
    PaperBatch,
    SearchRequest,
)
from openknowledge_contracts.search.contract import index_body
from openknowledge_contracts.search.papers import PAPERS as PAPERS_CONTRACT
from openknowledge_pipelines import cli
from openknowledge_pipelines.index_deployment import search_index
from services.search.query import build_lookup, build_query
from services.search.result import Reply
from tests import test_load_e2e as load_e2e
from tests.test_alpha_search import check_indexed_search, search_client
from tests.test_load_e2e import BUCKET, FIXTURE, archive, archive_diff, ran
from tests.test_resolve_papers import check_common_titles, check_resolve

# The same compose stack, started once more for this module, and the same skip without Docker.
ports = load_e2e.ports
pytestmark = load_e2e.pytestmark

PAPERS = FIXTURE.with_name("papers.jsonl")
ABSTRACTS = FIXTURE.with_name("abstracts.jsonl")
INDEX = "papers"
BASE, NEXT = "2026-10-13", "2026-10-20"


def indexed(ports: dict[str, str]) -> dict[str, Any]:
    env = {
        "OKP_CLICKHOUSE_URL": f"http://127.0.0.1:{ports['CLICKHOUSE_PORT']}",
        "CLICKHOUSE_PASSWORD": "openknowledge",
        "OKP_CLICKHOUSE_RAW_BUCKET": BUCKET,
        "OKP_OPENSEARCH_URL": f"http://127.0.0.1:{ports['OPENSEARCH_PORT']}",
        "OPENSEARCH_PASSWORD": "unused-without-the-security-plugin",
        "OKP_INDEX_SHARDS": "1",
        "OKP_INDEX_BASE_PARTS": "2",
        "OKP_INDEX_DIFF_PARTS": "2",
        "OKP_INDEX_PARALLELISM": "2",
    }
    with pytest.MonkeyPatch.context() as patch:
        for name, value in env.items():
            patch.setenv(name, value)
        return asyncio.run(search_index()).model_dump(mode="json")


def build_read_tables(ports: dict[str, str]) -> None:
    """Bring the read tables current, ``paper_abstract_best`` among them, which search reads."""
    env = {
        "OKP_CLICKHOUSE_URL": f"http://127.0.0.1:{ports['CLICKHOUSE_PORT']}",
        "CLICKHOUSE_PASSWORD": "openknowledge",
        "OKP_CLICKHOUSE_RAW_BUCKET": BUCKET,
        # The diff deletes one of five papers, more than a full rebuild may drop.
        "OKP_READ_TABLES_MAX_DELTA_SHARE": "1",
    }
    result = CliRunner().invoke(cli.main, ["s2", "build-read-tables"], env=env)
    assert result.exit_code == 0, result.output


def document(ports: dict[str, str], corpusid: str) -> dict[str, Any] | None:
    """The stored document with its ``_version``, or None once the index no longer has it."""
    response = httpx.get(f"http://127.0.0.1:{ports['OPENSEARCH_PORT']}/{INDEX}/_doc/{corpusid}")
    if response.status_code == 404:
        return None
    response.raise_for_status()
    return response.json()


def search(ports: dict[str, str], query: dict[str, Any]) -> list[dict[str, Any]]:
    response = httpx.post(
        f"http://127.0.0.1:{ports['OPENSEARCH_PORT']}/{INDEX}/_search", json={"query": query}
    )
    response.raise_for_status()
    return response.json()["hits"]["hits"]


def paper_ids(ports: dict[str, str], q: str) -> list[str]:
    _, body = build_query(SearchRequest(q=q))
    url = f"http://127.0.0.1:{ports['OPENSEARCH_PORT']}/{INDEX}/_search"
    response = httpx.post(url, json=body).raise_for_status()
    return [hit.paper().id for hit in Reply.model_validate_json(response.content).hits.hits]


def version_of(release: str) -> int:
    """The table's ``version`` of a live row loaded at ``release``."""
    return (date.fromisoformat(release) - date(1970, 1, 1)).days * 2


def test_a_base_pass_then_a_diff_pass_keep_the_index_current(ports: dict[str, str]) -> None:
    papers = PAPERS.read_text().splitlines()
    abstracts = ABSTRACTS.read_text().splitlines()
    archive(ports, BASE, papers, "papers")
    archive(ports, BASE, abstracts, "abstracts")
    ran(ports, "load", "--release", BASE, "--dataset", "papers")
    ran(ports, "load", "--release", BASE, "--dataset", "abstracts")

    archive(ports, BASE, FIXTURE.with_name("tldrs.jsonl").read_text().splitlines(), "tldrs")
    ran(ports, "load", "--release", BASE, "--dataset", "tldrs")
    citations = FIXTURE.with_name("citations.jsonl").read_text().splitlines()
    archive(ports, BASE, citations, "citations")
    ran(ports, "load", "--release", BASE, "--dataset", "citations")
    assert indexed(ports)["outcome"].startswith("papers, abstracts, tldrs and paper_abstract_best")
    build_read_tables(ports)
    result = indexed(ports)
    assert result["outcome"] == "base"
    physical = result["index"]
    assert physical.startswith("papers-v3-") and physical != INDEX
    assert httpx.get(
        f"http://127.0.0.1:{ports['OPENSEARCH_PORT']}/_alias/papers"
    ).json().keys() == {physical}
    asyncio.run(check_indexed_search(f"http://127.0.0.1:{ports['OPENSEARCH_PORT']}", physical))
    asyncio.run(check_resolve(f"http://127.0.0.1:{ports['OPENSEARCH_PORT']}", physical))
    asyncio.run(check_common_titles(f"http://127.0.0.1:{ports['OPENSEARCH_PORT']}"))
    assert paper_ids(ports, "https://arxiv.org/abs/2609.00001v7") == ["101"]
    hits = search(ports, {"match_phrase": {"title": "A Synthetic Paper"}})
    assert [hit["_source"]["corpusid"] for hit in hits] == ["101"]
    hits = search(ports, {"match": {"title": "papers"}})  # stemmed, so it finds each "Paper"
    titled = {"101", "103", "104", "18446744073709551615"}
    assert {hit["_source"]["corpusid"] for hit in hits} == titled
    since = {"gte": "01/01/2000", "format": "dd/MM/yyyy"}  # a keyword field would match 1665 too
    hits = search(ports, {"range": {"publicationdate": since}})
    assert [hit["_source"]["corpusid"] for hit in hits] == ["101"]  # the others: 1665 and none
    expected = {
        str(json.loads(line)["corpusid"]): json.loads(line)["abstract"] for line in abstracts
    }
    for line in papers:
        corpusid = str(json.loads(line)["corpusid"])
        found = document(ports, corpusid)
        assert found is not None, corpusid
        assert found["_source"].get("abstract") == expected.get(corpusid), corpusid
        # No OpenAlex release is loaded, so every abstract is S2's and versions are S2's.
        source = "s2" if corpusid in expected else None
        assert found["_source"].get("abstract_source") == source, corpusid
        assert (found["_version"], found["_source"]["contract_version"]) == (version_of(BASE), 3)
    index_settings = httpx.get(f"http://127.0.0.1:{ports['OPENSEARCH_PORT']}/{INDEX}/_settings")
    assert "refresh_interval" not in index_settings.json()[physical]["settings"]["index"]

    title = "A Retitled Paper on Deep Learning Methods for Medical Image Analysis"
    retitled = {**json.loads(papers[4]), "title": title}
    assert retitled["corpusid"] == 104
    archive_diff(ports, BASE, NEXT, [json.dumps(retitled)], ['{"corpusid": 103}'], dataset="papers")
    ran(ports, "load-diff", "--from-release", BASE, "--release", NEXT, "--dataset", "papers")
    assert indexed(ports)["outcome"].startswith("papers, abstracts")
    for dataset in ("abstracts", "tldrs"):
        archive_diff(ports, BASE, NEXT, [], [], dataset=dataset)
        ran(ports, "load-diff", "--from-release", BASE, "--release", NEXT, "--dataset", dataset)
    build_read_tables(ports)
    result = indexed(ports)
    assert result == {"outcome": "diff", "index": physical}
    assert indexed(ports) == {"outcome": "current", "index": physical}
    assert document(ports, "103") is None
    found = document(ports, "104")
    assert found is not None
    assert (found["_source"]["title"], found["_version"]) == (title, version_of(NEXT))
    # One changed word is fine, but unrelated titles sharing "paper" must not match.
    assert paper_ids(ports, title.replace("Medical", "Clinical")) == ["104"]
    assert all(document(ports, key) is not None for key in ("101", "102", "18446744073709551615"))
    asyncio.run(check_author_pages(f"http://127.0.0.1:{ports['OPENSEARCH_PORT']}"))
    asyncio.run(check_long_sorted_retry(f"http://127.0.0.1:{ports['OPENSEARCH_PORT']}"))


async def check_author_pages(origin: str) -> None:
    async with httpx.AsyncClient(base_url=origin) as store:
        for i, name in enumerate(["A. Doe", "Ann Doe", "Ann Doe", "Ann Doe"]):
            paper = {
                "corpusid": str(900 + i),
                "authors": [{"name": "B"}] * 5 + [{"name": name, "authorId": "123"}],
                "citationcount": 10 - i,
                "year": 2000 + i,
                "venue": "Example Conference",
                "s2fieldsofstudy": [{"category": "Computer Science"}],
            }
            (await store.put(f"/papers/_doc/{900 + i}", json=paper)).raise_for_status()
        (await store.post("/papers/_refresh")).raise_for_status()
    async with search_client(origin) as client:
        path = "/api/v1/authors/123"
        first = (await client.get(path + "?limit=3")).raise_for_status().json()
        assert first["name"] == "Ann Doe" and first["names"] == ["Ann Doe", "A. Doe"]
        assert first["paper_count"] == 4 and first["citation_count"] == 34
        assert first["years"] == [{"year": year, "count": 1} for year in range(2000, 2004)]
        assert first["venues"] == ["Example Conference"]
        assert first["fields"] == ["Computer Science"]
        assert first["papers"][0]["id"] == "900" and first["meta"]["next_offset"] == 3
        last = (await client.get(path + "?offset=3&sort=year")).raise_for_status().json()
        assert last["papers"][0]["id"] == "900" and last["meta"]["next_offset"] is None
        assert (
            last["name"] == first["name"] and last["papers"][0]["matched_author_name"] == "A. Doe"
        )
        assert last["years"] == [] and last["citation_count"] is None
        past = await client.get(path + "?offset=4")
        assert past.raise_for_status().json()["papers"] == []
        assert past.json()["names"] == first["names"]
        missing = await client.get("/api/v1/authors/999")
        assert missing.status_code == 404 and missing.json()["code"] == "author_not_found"


async def check_long_sorted_retry(origin: str) -> None:
    """Seven misspelled words, each like over 50 terms per field, stay under the clause limit."""
    words = "brovalkin cradoplex drimestok flonarbik grapotlek klomerdup pritozvak".split()
    texts = [
        " ".join(w[:3] + a + w[4:6] + b + w[7:] for w in words)
        for a, b in product("bcdfghj", "klmnpqrt")
    ]
    async with httpx.AsyncClient(base_url=origin) as store:
        for i, text in enumerate([" ".join(w[:4] + "y" + w[5:] for w in words), *texts]):
            paper = {
                "corpusid": str(2000 + i),
                **dict.fromkeys(("title", "tldr", "abstract"), text),
                "authors": [{"name": text}],
                "citationcount": 100 - i,
            }
            (await store.put(f"/papers/_doc/{2000 + i}", json=paper)).raise_for_status()
        (await store.post("/papers/_refresh")).raise_for_status()
        flows: tuple[Flow, ...] = ("paper", "topic")
        async with search_client(origin) as client:
            for flow in flows:
                request = SearchRequest(q=" ".join(words), sort="citations_desc", flow=flow)
                first = await store.post("/papers/_search", json=build_query(request)[1])
                assert first.raise_for_status().json()["hits"]["total"]["value"] == 0
                found = await client.post("/api/v1/papers", json=request.model_dump(mode="json"))
                assert found.raise_for_status().json()["data"][0]["id"] == "2000"


def test_store_bounds_paper_text_before_transport(ports: dict[str, str]) -> None:
    url = f"http://127.0.0.1:{ports['OPENSEARCH_PORT']}/oversize-papers"
    mapping = {
        "dynamic": False,
        "properties": {"corpusid": {"type": "keyword"}, "title": {"type": "text"}},
    }
    httpx.put(url, json={"mappings": mapping}).raise_for_status()
    abstract = "🧬" * 530_000
    document = {
        "contract_version": 2,
        "title": "sample " + "\x01" * 2100,
        "venue": "\x02" * 600,
        "abstract": "\x03" * 2000,
        "tldr": "\x04" * 500,
        "authors": [{"name": "A" * 300, "authorId": str(i)} for i in range(120)],
        "externalids": {"DOI": "x" * 2000},
        "journal": {"name": "J" * 600, "volume": " ", "pages": "x" * 65},
        "publicationdate": "2026-01-02",
        "publicationtypes": [" Review ", "", " ", "x" * 65, *["Study"] * 20],
    }
    variants = {
        42: {"abstract": abstract},
        43: {"abstract_source": "x" * 17},
        44: {"abstract_source": 1},
    }
    rows: list[str] = []
    for cid in range(42, 42 + MAX_PAGE):
        row = {**document, "corpusid": str(cid), **variants.get(cid, {})}
        rows.extend(('{"index":{}}', json.dumps(row, ensure_ascii=False)))
    bulk = httpx.post(
        f"{url}/_bulk?refresh=true",
        content="\n".join(rows) + "\n",
        headers={"Content-Type": "application/x-ndjson"},
    )
    assert not bulk.raise_for_status().json()["errors"]
    for detail, limit in ((False, 600), (True, MAX_ABSTRACT)):
        request = (
            SearchRequest(q="corpusid:42", limit=1)
            if detail
            else SearchRequest(q="sample", flow="topic", limit=MAX_PAGE)
        )
        kind, body = build_query(request, detail=detail)
        payload = httpx.post(f"{url}/_search", json=body).raise_for_status().content
        assert len(payload) < 2 * 1024 * 1024
        reply = Reply.model_validate_json(payload, strict=True)
        assert reply.hits.hits[0].source.abstract == abstract[: limit + 1]
        page = reply.page(request, kind)
        assert len(page.data) == request.limit
        assert len(page.model_dump_json().encode()) < 2 * 1024 * 1024
        if not detail:
            assert page.data[1].abstract is None and page.data[2].abstract is None
        paper = page.data[0]
        assert paper.abstract == abstract[:599] + "…"
        assert paper.title == "sample " + "\x01" * 2040 + "…"
        assert paper.venue == "\x02" * 511 + "…"
        assert paper.author_count == 120 and paper.authors == ["A" * 255 + "…"] * 5
        assert paper.ids.doi is None
    ids = [str(cid) for cid in range(42, 42 + MAX_LOOKUP)]
    payload = httpx.post(f"{url}/_search", json=build_lookup(ids)).raise_for_status().content
    assert len(payload) < 2 * 1024 * 1024
    found = Reply.model_validate_json(payload, strict=True).found(ids)
    assert len(PaperBatch(data=found).model_dump_json().encode()) < 2 * 1024 * 1024
    assert [paper.id for paper in found] == ids
    assert found[0].citation == Citation(
        authors=["A" * 255 + "…"] * MAX_CITED_AUTHORS,
        author_ids=[str(i) for i in range(MAX_CITED_AUTHORS)],
        journal="J" * 511 + "…",
        volume=None,
        pages=None,
        publication_date=date(2026, 1, 2),
        publication_types=["Review", *["Study"] * 15],
    )


def test_cover_bonus_finds_the_paper_with_every_word(ports: dict[str, str]) -> None:
    """A surname and a title word find the paper that has both over a better-cited near miss."""
    url = f"http://127.0.0.1:{ports['OPENSEARCH_PORT']}/cover-papers"
    created = index_body(PAPERS_CONTRACT, shards=1)
    httpx.put(
        url, json={"mappings": created.mappings, "settings": created.settings}
    ).raise_for_status()
    papers = [
        # Both words, one in the authors, and no citations.
        {
            "corpusid": "1",
            "year": 2017,
            "title": "Graph theory",
            "authors": [{"name": "Ann Smith"}],
        },
        # "graph" as well in its title, "smith" only in the abstract, and many citations.
        {
            "corpusid": "2",
            "title": "Graph algorithms",
            "abstract": "Smith normal forms of graph matrices.",
            "authors": [{"name": "Bo Lee"}],
            "citationcount": 100_000,
        },
        # Other papers by Smiths, so that the surname is common, as it is in the real index.
        *(
            {"corpusid": str(i), "title": f"Protein folding {i}", "authors": [{"name": "J. Smith"}]}
            for i in range(3, 11)
        ),
        # The analyzer keeps "802.11" as one term and splits Han text into one term per character.
        {"corpusid": "11", "title": "802.11 wireless networks", "authors": [{"name": "Kim"}]},
        {"corpusid": "12", "title": "神 graph", "authors": [{"name": "Wu"}]},
        {"corpusid": "13", "title": "神经 graph", "authors": [{"name": "Wu"}]},
        {"corpusid": "14", "title": "Sequencing 1,000 genomes"},
        {
            "corpusid": "15",
            "title": "Attention Is All You Need",
            "authors": [{"name": "A. Vaswani"}],
            "year": 2017,
        },
    ]
    rows = [line for paper in papers for line in ('{"index":{}}', json.dumps(paper))]
    bulk = httpx.post(
        f"{url}/_bulk?refresh=true",
        content="\n".join(rows) + "\n",
        headers={"Content-Type": "application/x-ndjson"},
    )
    assert not bulk.raise_for_status().json()["errors"]

    def results(body: dict[str, Any]) -> list[str]:
        payload = httpx.post(f"{url}/_search", json=body).raise_for_status().content
        return [hit.paper().id for hit in Reply.model_validate_json(payload).hits.hits]

    for q, expected in (
        ("smith,graph 2017", "1"),
        ("1,000 genomes", "14"),
        ("Vaswani (2017)", "15"),
    ):
        _, body = build_query(SearchRequest(q=q, sort="citations_desc"))
        assert results(body) == [expected]

    def ranked(body: dict[str, Any]) -> list[str]:
        return [i for i in results(body) if i in ("1", "2")]

    _, body = build_query(SearchRequest(q="smith graph"))
    assert ranked(body) == ["1", "2"]
    # Without the bonus the citations win, so the bonus is what puts the first paper first.
    rescore = cast(list[Any], body["rescore"])
    scored: list[dict[str, Any]] = rescore[0]["query"]["rescore_query"]["bool"]["should"]
    scored[:] = [clause for clause in scored if "constant_score" not in clause]
    assert ranked(body) == ["2", "1"]
    # A corrected word counts too, as written or as corrected.
    _, body = build_query(SearchRequest(q="smiht graph"), fixes={"smiht": "smith"})
    assert ranked(body) == ["1", "2"]

    def covered(q: str) -> set[str]:
        """The papers that earn the bonus, as the index's analyzer decides it."""
        _, body = build_query(SearchRequest(q=q))
        rescore = cast(list[Any], body["rescore"])
        scored: list[dict[str, Any]] = rescore[0]["query"]["rescore_query"]["bool"]["should"]
        [cover] = [clause for clause in scored if "constant_score" in clause]
        payload = httpx.post(f"{url}/_search", json={"query": cover, "size": 20})
        return {
            hit["_source"]["corpusid"] for hit in payload.raise_for_status().json()["hits"]["hits"]
        }

    assert covered("802.11 wireless") == {"11"}
    # Every character of a Han word, not only one of them.
    assert covered("graph 神经") == {"13"}
