"""Seed similarity in the OK-Score: reading the vectors, comparing them and doing without them."""

import json
from array import array
from base64 import b64encode
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from openknowledge_contracts.graph import GraphExploreRequest, GraphExploreResponse
from services.graph import main
from services.graph.clickhouse import ClickHouseClient, ClickHouseConfig, ClickHouseError
from services.graph.explore import (
    GraphExplorePipeline,
    LoadedCitation,
    LoadedPaper,
    OKScorerAdapter,
    Subgraph,
)
from services.graph.scoring import CosineReference
from services.graph.similarity import VECTORS_SQL, PaperVectorLookup, SeedSimilarityScorer
from tests.clickhouse_local import clickhouse_local, needs_clickhouse, up
from tests.test_graph_contract import Loader

REFERENCE = CosineReference(floor=0.5, ceiling=1.0)
# Papers 1 and 5 are the seeds. Nobody knows the vector of paper 4, and the search found paper 6.
VECTORS = {"1": (1.0, 0.0), "2": (0.6, 0.8), "3": (0.8, 0.6), "5": (0.0, 1.0)}


class Vectors:
    model_id: str | None = "granite-r2-v1"

    def __init__(self, found: Mapping[str, Sequence[float]] | None) -> None:
        self.found = found

    async def get_vectors(self, corpusids: Sequence[str]) -> Mapping[str, Sequence[float]]:
        if self.found is None:
            raise ClickHouseError("ClickHouse query timed out")
        return self.found


class Expander:
    model_id: str | None = "granite-r2-v1"

    async def expand(
        self,
        seeds: Sequence[str],
        *,
        exclude: Collection[str],
        limit: int,
        year_min: int | None = None,
        year_max: int | None = None,
    ) -> tuple[tuple[str, float], ...]:
        return (("6", 0.9),)


async def explore(vectors: Vectors | None) -> GraphExploreResponse:
    papers = tuple(LoadedPaper(id=str(i), hop=int(i not in (1, 5))) for i in range(1, 6))
    loader = Loader(Subgraph(papers, (LoadedCitation("2", "1"), LoadedCitation("3", "2"))))
    scorer = SeedSimilarityScorer(REFERENCE) if vectors else OKScorerAdapter()
    pipeline = GraphExplorePipeline(loader, expander=Expander(), vectors=vectors, scorer=scorer)
    return await pipeline.run(GraphExploreRequest(seeds=("1", "5"), semantic_expansion_limit=1))


async def test_relevance_is_the_cosine_to_the_most_similar_seed() -> None:
    response = await explore(Vectors(VECTORS))
    relevance = {
        node.id: part.normalized
        for node in response.nodes
        for part in node.ok_score.breakdown
        if part.signal == "relevance"
    }
    assert relevance == pytest.approx({"1": 1, "2": 0.6, "3": 0.6, "4": None, "5": 1, "6": 0.8})
    assert response.provenance.embedding_model == "granite-r2-v1"


@pytest.mark.parametrize("found", [None, {}, {"2": (0.6, 0.8)}])
async def test_without_seed_vectors_the_score_stays_as_it_was(
    found: Mapping[str, Sequence[float]] | None,
) -> None:
    response, before = await explore(Vectors(found)), await explore(None)
    assert {n.id: n.ok_score for n in response.nodes} == {n.id: n.ok_score for n in before.nodes}
    assert any(n.ok_score.total for n in before.nodes)
    assert response.provenance.degraded == (("vectors",) if found is None else ())


async def test_the_lookup_returns_unit_vectors_of_one_run() -> None:
    rows = [
        {"corpusid": 7, "vector": b64encode(array("b", [-3, 4]).tobytes()).decode()},
        {"corpusid": 8, "vector": b64encode(bytes(2)).decode()},
    ]
    sent: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, stream=httpx.ByteStream(json.dumps(rows.pop(0)).encode()))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        config = ClickHouseConfig("http://clickhouse", "graph", "secret")
        lookup = PaperVectorLookup(ClickHouseClient(config, http), "granite-r2-v1")
        assert list((await lookup.get_vectors(["7"]))["7"]) == pytest.approx([-0.6, 0.8])
        # A vector of zeros has no direction.
        assert await lookup.get_vectors(["8"]) == {}
        rows.append({"corpusid": 9, "vector": "?"})
        with pytest.raises(ClickHouseError, match="Invalid ClickHouse vector"):
            await lookup.get_vectors(["9"])
    assert sent[0].url.params["param_run"] == "granite-r2-v1"
    assert b"\r\n\r\n7\n\r\n" in sent[0].content


async def test_a_missing_grant_shows_in_the_log(caplog: pytest.LogCaptureFixture) -> None:
    def refuse(_: httpx.Request) -> httpx.Response:
        code = {"X-ClickHouse-Exception-Code": "497"}
        return httpx.Response(403, headers=code, stream=httpx.ByteStream(b""))

    async with httpx.AsyncClient(transport=httpx.MockTransport(refuse)) as http:
        config = ClickHouseConfig("http://clickhouse", "graph", "secret")
        lookup = PaperVectorLookup(ClickHouseClient(config, http), "granite-r2-v1")
        with pytest.raises(ClickHouseError):
            await lookup.get_vectors(["7"])
    assert "ClickHouse error code 497" in caplog.text


@pytest.mark.parametrize("run", ["", "granite-r2-v1"])
async def test_the_worker_compares_papers_only_with_a_run(
    monkeypatch: pytest.MonkeyPatch, run: str
) -> None:
    async def query(*_: object) -> list[dict[str, object]]:
        return [{"corpusid": 1, "vector": b64encode(bytes([1, 2])).decode()}]

    def loader(_: object) -> Loader:
        return Loader(Subgraph((LoadedPaper(id="1", hop=0),)))

    token = "t" * 32
    for name, value in {
        "CLICKHOUSE_URL": "http://127.0.0.1:8123",
        "CLICKHOUSE_USER": "graph",
        "CLICKHOUSE_PASSWORD": "secret",
        "OK_EXPLORE_TOKEN": token,
        "OK_GRAPH_VECTOR_RUN": run,
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(ClickHouseClient, "query", query)
    monkeypatch.setattr(main, "ClickHouseSubgraphLoader", loader)
    transport = httpx.ASGITransport(main.create_app())
    async with httpx.AsyncClient(transport=transport, base_url="http://graph") as http:
        headers = {"Authorization": f"Bearer {token}"}
        response = await http.post("/v1/explore", json={"seeds": ["1"]}, headers=headers)
    assert response.json()["provenance"]["embedding_model"] == (run or None)


def test_an_unknown_run_stops_the_start(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OK_GRAPH_VECTOR_RUN", "granite-r3")
    with pytest.raises(ValidationError, match="must be one of granite-r2-v1"):
        main.Settings()


@needs_clickhouse
def test_the_latest_vector_of_the_run_is_read(tmp_path: Path) -> None:
    def row(corpusid: int, run: str, value: int, loaded: str) -> str:
        vector = f"unhex(repeat('{value:02x}', 768))"
        return f"({corpusid}, '{run}', 'abstract', {vector}, 1, 1, '{loaded}')"

    rows = ", ".join(
        [
            row(1, "a", 1, "2026-12-01"),
            row(1, "b", 3, "2026-12-03"),
            row(2, "b", 4, "2026-12-03"),
            row(3, "a", 5, "2026-12-01"),
        ]
    )
    found = clickhouse_local(
        f"{up()} SYSTEM STOP MERGES paper_vectors; INSERT INTO paper_vectors VALUES {rows};"
        f"INSERT INTO paper_vectors VALUES {row(1, 'a', 2, '2026-12-02')};"
        "CREATE TEMPORARY TABLE ids (id UInt64); INSERT INTO ids VALUES (1), (2);"
        f"{VECTORS_SQL} FORMAT JSONEachRow;",
        tmp_path,
        run="a",
    )
    assert found == [{"corpusid": 1, "vector": b64encode(bytes([2] * 768)).decode()}]
