"""End-to-end tests for graph exploration routes, OKScorerAdapter and ClickHouse loader."""

import asyncio
import gc
import json
import secrets
import ssl
import threading
import time
import tracemalloc
from collections.abc import AsyncGenerator, Sequence
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

import certifi
import httpx
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import FastAPI
from fastapi.responses import Response
from jwt.algorithms import RSAAlgorithm
from pydantic import ValidationError
from starlette.types import Message, Receive, Scope, Send

from openknowledge_contracts.graph import (
    Direction,
    GraphExploreRequest,
    GraphExploreResponse,
    NodeArchetype,
)
from services import http as service_http
from services import signing
from services.app import graph as app_graph
from services.app.limits import Work
from services.app.main import create_app as web_app
from services.app.settings import Settings as AppSettings
from services.graph import main as graph_worker
from services.graph.clickhouse import (
    ATTACH_EDGES_SQL,
    EDGES_SQL,
    METADATA_SQL,
    RELEASE_SQL,
    ClickHouseClient,
    ClickHouseConfig,
    ClickHouseError,
    ClickHouseSubgraphLoader,
    build_tls,
    neighbors_sql,
)
from services.graph.explore import (
    Archetypes,
    Clustering,
    GraphExplorePipeline,
    Intents,
    LoadedCitation,
    LoadedPaper,
    OKScorerAdapter,
    Subgraph,
)
from services.graph.main import Settings as GraphSettings
from services.graph.main import create_app as graph_app
from services.graph.naming import CachedClusterNamer, ClusterLabel, ClusterNamingInput
from services.http import Problem, fetch, run_blocking
from tests.clickhouse_local import clickhouse_local, needs_clickhouse, up
from tests.test_alpha_search import serving

EXPLORE_APP = "/api/v1/graph/explore"
EXPLORE_WORKER = "/v1/explore"


def _clear_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in AppSettings.model_fields | GraphSettings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)


def _sample_subgraph(*, count: int = 8, title_pad: str = "") -> Subgraph:
    papers = tuple(
        LoadedPaper(
            id=str(i),
            hop=0 if i in (1, 5) else 1,
            title=(
                f"{'Graph neural networks' if i <= 4 else 'Protein folding'} study {i}{title_pad}"
            ),
            year=2020 + (i % 5),
            venue="Nature" if i % 2 == 0 else "ICML",
            citation_count=i * 25,
        )
        for i in range(1, count + 1)
    )
    citations = tuple(
        LoadedCitation(str(b), str(a), is_influential=(a == 1))
        for start in (1, 5)
        for a in range(start, min(start + 4, count + 1))
        for b in range(a + 1, min(start + 4, count + 1))
    ) + ((LoadedCitation("5", "4"),) if count >= 5 else ())
    return Subgraph(
        papers=papers,
        citations=citations,
        releases={"papers_slim": "2026-12-08", "citation_edges_out": "2026-12-08"},
    )


class FakeLoader:
    def __init__(self, subgraph: Subgraph | None = None, *, delay: float = 0.0) -> None:
        self.subgraph = subgraph or _sample_subgraph()
        self.delay = delay
        self.requests: list[GraphExploreRequest] = []

    async def load(self, request: GraphExploreRequest) -> Subgraph:
        self.requests.append(request)
        if self.delay:
            await asyncio.sleep(self.delay)
        return self.subgraph

    async def attach(
        self, request: GraphExploreRequest, subgraph: Subgraph, candidates: Sequence[str]
    ) -> Subgraph:
        return Subgraph(papers=(), citations=())


class FakeSummarizer:
    model_id = "test-llm-v1"

    def __init__(self) -> None:
        self.calls = 0

    async def summarize(self, cluster_input: ClusterNamingInput) -> ClusterLabel:
        self.calls += 1
        return ClusterLabel(
            label=f"LLM Topic {self.calls}",
            long_label=f"A longer name for topic number {self.calls}",
            label_source="llm",
        )


@asynccontextmanager
async def graph_client(
    pipeline: GraphExplorePipeline,
    *,
    llm_labels: bool = False,
) -> AsyncGenerator[httpx.AsyncClient]:
    with pytest.MonkeyPatch.context() as patch:
        _clear_env(patch)
        token = secrets.token_urlsafe(32)
        patch.setenv("OK_EXPLORE_TOKEN", token)
        async with serving(graph_app(pipeline=pipeline)) as worker_url:
            patch.setenv("OK_APP_MODE", "dev")
            patch.setenv("OK_GRAPH_URL", worker_url)
            patch.setenv("OK_GRAPH_TOKEN", token)
            if llm_labels:
                patch.setenv("OK_GRAPH_LLM_LABELS", "true")
            async with (
                serving(web_app()) as public_url,
                httpx.AsyncClient(base_url=public_url, trust_env=False) as client,
            ):
                assert (await client.post(EXPLORE_APP, json={"seeds": ["1"]})).status_code == 401
                login = await client.get(
                    "/api/v1/auth/login", headers={"Sec-Fetch-Site": "same-origin"}
                )
                assert login.status_code == 303
                yield client


@asynccontextmanager
async def app_client(
    worker: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> AsyncGenerator[httpx.AsyncClient]:
    """Sign in to an app whose graph worker is the given stand-in."""
    _clear_env(monkeypatch)
    async with serving(worker) as worker_url:
        monkeypatch.setenv("OK_APP_MODE", "dev")
        monkeypatch.setenv("OK_GRAPH_URL", worker_url)
        monkeypatch.setenv("OK_GRAPH_TOKEN", secrets.token_urlsafe(32))
        async with (
            serving(web_app()) as public_url,
            httpx.AsyncClient(base_url=public_url, trust_env=False) as client,
        ):
            await client.get("/api/v1/auth/login", headers={"Sec-Fetch-Site": "same-origin"})
            yield client


async def test_explore_defaults_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_env(monkeypatch)
    for app, path in [(web_app(), EXPLORE_APP), (graph_app(), EXPLORE_WORKER)]:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app), base_url="http://test"
        ) as client:
            denied = await client.post(
                path, json={"seeds": ["1"]}, headers={"Authorization": "Bearer wrong"}
            )
            assert denied.status_code == 403


async def test_explore_credentials_stay_separate_from_task_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    now = int(time.time())
    audience = "https://ok-graph-123.europe-west4.run.app"

    async def jwks(request: httpx.Request, *, seconds: int) -> bytes:
        public = RSAAlgorithm.to_jwk(key.public_key(), as_dict=True)
        return json.dumps({"keys": [{**public, "kid": "k"}]}).encode()

    def sign(subject: str) -> str:
        token = jwt.encode(
            dict(
                iss="https://accounts.google.com",
                aud=audience,
                sub=subject,
                azp=subject,
                iat=now - 1,
                exp=now + 60,
            ),
            key,
            algorithm="RS256",
            headers={"kid": "k"},
        )
        return f"Bearer {token}"

    monkeypatch.setattr(signing, "fetch", jwks)
    monkeypatch.setenv("K_SERVICE", "ok-graph")
    monkeypatch.setenv("OK_GRAPH_AUDIENCE", audience)
    monkeypatch.setenv("OK_GRAPH_CALLER_IDS", '["111"]')
    monkeypatch.setenv("OK_EXPLORE_AUTH", "cloud_run")
    monkeypatch.setenv("OK_EXPLORE_AUDIENCE", audience)
    monkeypatch.setenv("OK_EXPLORE_CALLER_IDS", '["222"]')

    pipeline = GraphExplorePipeline(FakeLoader(), scorer=OKScorerAdapter())
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(graph_app(pipeline=pipeline)), base_url=audience
    ) as client:
        # Dispatcher (111) cannot call /v1/explore.
        assert (
            await client.post(
                EXPLORE_WORKER, json={"seeds": ["1", "5"]}, headers={"Authorization": sign("111")}
            )
        ).status_code == 403
        # App (222) cannot call /v1/tasks/graph.
        assert (
            await client.post(
                "/v1/tasks/graph",
                json={"job_id": "00000000-0000-4000-8000-000000000001"},
                headers={"Authorization": sign("222")},
            )
        ).status_code == 403
        # App (222) succeeds on /v1/explore.
        ok = await client.post(
            EXPLORE_WORKER, json={"seeds": ["1", "5"]}, headers={"Authorization": sign("222")}
        )
        assert ok.status_code == 200
        parsed = GraphExploreResponse.model_validate_json(ok.content, strict=True)
        assert len(parsed.nodes) == 8


def test_settings_validation_for_graph_and_explore(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_env(monkeypatch)
    # Cloud Run rejects bearer explore credentials.
    monkeypatch.setenv("K_SERVICE", "ok-graph")
    monkeypatch.setenv("OK_EXPLORE_TOKEN", secrets.token_urlsafe(32))
    with pytest.raises(ValidationError, match="OK_EXPLORE_AUTH=cloud_run"):
        GraphSettings()

    # Overlapping dispatcher and exploration caller IDs are rejected at startup.
    _clear_env(monkeypatch)
    audience = "https://ok-graph-123.europe-west4.run.app"
    monkeypatch.setenv("OK_GRAPH_AUDIENCE", audience)
    monkeypatch.setenv("OK_GRAPH_CALLER_IDS", '["111", "222"]')
    monkeypatch.setenv("OK_EXPLORE_AUTH", "cloud_run")
    monkeypatch.setenv("OK_EXPLORE_AUDIENCE", audience)
    monkeypatch.setenv("OK_EXPLORE_CALLER_IDS", '["222"]')
    with pytest.raises(ValidationError, match="disjoint"):
        GraphSettings()

    _clear_env(monkeypatch)
    monkeypatch.setenv("OK_APP_MODE", "dev")
    monkeypatch.setenv("OK_GRAPH_URL", "https://ok-graph-1.europe-west4.run.app")
    with pytest.raises(ValidationError, match="loopback"):
        AppSettings()

    _clear_env(monkeypatch)
    monkeypatch.setenv("K_SERVICE", "ok-app")
    monkeypatch.setenv("OK_SEARCH_AUTH", "cloud_run")
    monkeypatch.setenv("OK_SEARCH_AUDIENCE", "https://ok-search-1.europe-west4.run.app")
    monkeypatch.setenv("OK_SEARCH_URL", "https://ok-search-1.europe-west4.run.app")
    # Unconfigured graph still starts cleanly on Cloud Run.
    assert AppSettings().ok_graph_url is None
    # Mismatched graph audience is rejected.
    monkeypatch.setenv("OK_GRAPH_URL", "https://ok-graph-1.europe-west4.run.app")
    monkeypatch.setenv("OK_GRAPH_AUDIENCE", "https://ok-graph-2.europe-west4.run.app")
    with pytest.raises(ValidationError, match="OK_GRAPH_AUDIENCE"):
        AppSettings()


async def test_end_to_end_explore_and_input_validation() -> None:
    pipeline = GraphExplorePipeline(FakeLoader(), scorer=OKScorerAdapter())
    async with graph_client(pipeline) as client:
        response = await client.post(EXPLORE_APP, json={"seeds": ["1", "5"], "k": 2})
        assert response.status_code == 200
        graph = GraphExploreResponse.model_validate_json(response.content, strict=True)
        assert graph.schema_version == 1
        assert len(graph.nodes) == 8
        assert set(graph.provenance.seed_nodes) == {"1", "5"}
        assert graph.provenance.naming_model is None
        by_id = {node.id: node for node in graph.nodes}
        assert by_id["1"].ok_score.retraction_factor is None
        assert "recency_velocity" in by_id["1"].ok_score.active_signals
        assert "graph_authority" in by_id["1"].ok_score.active_signals

        # Query strings, invalid JSON and oversized bodies are refused cleanly.
        assert (await client.post(f"{EXPLORE_APP}?k=1", json={"seeds": ["1"]})).status_code == 400
        assert (await client.post(EXPLORE_APP, json={"seeds": []})).status_code == 400
        oversized = json.dumps({"seeds": ["1"], "extra": "x" * (20 * 1024)}).encode()
        assert (
            await client.post(
                EXPLORE_APP, content=oversized, headers={"Content-Type": "application/json"}
            )
        ).status_code == 413


async def test_llm_labels_require_server_flag_and_degrade_when_budget_spent() -> None:
    summarizer = FakeSummarizer()
    namer = CachedClusterNamer(summarizer=summarizer)
    pipeline = GraphExplorePipeline(FakeLoader(), scorer=OKScorerAdapter(), namer=namer)

    # With OK_GRAPH_LLM_LABELS=false (default), browser cannot forge X-OK-Generate-Labels.
    async with graph_client(pipeline, llm_labels=False) as client:
        resp = await client.post(
            EXPLORE_APP,
            json={"seeds": ["1", "5"], "include_labels": True},
            headers={"X-OK-Generate-Labels": "1"},
        )
        assert resp.status_code == 200
        parsed = GraphExploreResponse.model_validate_json(resp.content, strict=True)
        assert parsed.provenance.naming_model is None
        assert summarizer.calls == 0

    # With OK_GRAPH_LLM_LABELS=true, burst of 2 generates LLM labels; when rate-limited (3rd+),
    # cached graphs still get cached LLM labels while uncached graphs degrade to c-TF-IDF (200 OK).
    class MultiLoader(FakeLoader):
        async def load(self, request: GraphExploreRequest) -> Subgraph:
            self.requests.append(request)
            if request.seeds == ("1",):
                return _sample_subgraph(count=4)
            return self.subgraph

    summarizer2 = FakeSummarizer()
    pipeline2 = GraphExplorePipeline(
        MultiLoader(),
        scorer=OKScorerAdapter(),
        namer=CachedClusterNamer(summarizer=summarizer2),
    )
    async with graph_client(pipeline2, llm_labels=True) as client:
        r1 = await client.post(EXPLORE_APP, json={"seeds": ["1", "5"], "include_labels": True})
        calls_after_r1 = summarizer2.calls
        assert calls_after_r1 > 0
        r2 = await client.post(EXPLORE_APP, json={"seeds": ["1", "5"], "include_labels": True})
        # 3rd request hits GRAPH_NAMING rate limit -> cache-only mode serves cached LLM labels.
        r3 = await client.post(EXPLORE_APP, json={"seeds": ["1", "5"], "include_labels": True})
        # 4th request hits GRAPH_NAMING rate limit on an uncached graph -> degrades to c-TF-IDF.
        r4 = await client.post(EXPLORE_APP, json={"seeds": ["1"], "include_labels": True})
        assert [r1.status_code, r2.status_code, r3.status_code, r4.status_code] == [
            200,
            200,
            200,
            200,
        ]
        g1 = GraphExploreResponse.model_validate_json(r1.content, strict=True)
        g2 = GraphExploreResponse.model_validate_json(r2.content, strict=True)
        g3 = GraphExploreResponse.model_validate_json(r3.content, strict=True)
        g4 = GraphExploreResponse.model_validate_json(r4.content, strict=True)
        assert g1.provenance.naming_model == "test-llm-v1"
        assert g2.provenance.naming_model == "test-llm-v1"
        assert g3.provenance.naming_model == "test-llm-v1"
        assert g3.hierarchy == g1.hierarchy
        generated = next(
            c for layer in g3.hierarchy for c in layer.clusters if c.label_source == "llm"
        )
        assert generated.keyword_label and generated.long_label and generated.summary is None
        assert g4.provenance.naming_model is None
        assert all(
            cluster.label_source == "ctfidf" for layer in g4.hierarchy for cluster in layer.clusters
        )
        # Neither r2, r3, nor r4 should have triggered new LLM calls.
        assert summarizer2.calls == calls_after_r1


@pytest.mark.parametrize("admission", [1, 2])
async def test_slow_naming_bounds_admission_and_leaves_preparation_free(
    monkeypatch: pytest.MonkeyPatch,
    admission: int,
) -> None:
    monkeypatch.setattr(graph_worker, "MAX_NAMING_SLOTS", 1)
    monkeypatch.setattr(graph_worker, "MAX_INFLIGHT_EXPLORES", admission)
    naming_started = asyncio.Event()
    release_naming = asyncio.Event()

    class SlowSummarizer:
        model_id = "slow-llm-v1"

        async def summarize(self, cluster_input: ClusterNamingInput) -> ClusterLabel:
            naming_started.set()
            await release_naming.wait()
            return ClusterLabel(label="Slow Topic", label_source="llm")

    _clear_env(monkeypatch)
    token = secrets.token_urlsafe(32)
    monkeypatch.setenv("OK_EXPLORE_TOKEN", token)
    loader = FakeLoader()
    pipeline = GraphExplorePipeline(
        loader, scorer=OKScorerAdapter(), namer=CachedClusterNamer(SlowSummarizer())
    )
    async with (
        serving(graph_app(pipeline=pipeline)) as url,
        httpx.AsyncClient(base_url=url, trust_env=False) as client,
    ):
        headers = {"Authorization": f"Bearer {token}", "X-OK-Generate-Labels": "1"}
        body = {"seeds": ["1", "5"]}
        first = asyncio.create_task(client.post(EXPLORE_WORKER, json=body, headers=headers))
        await asyncio.wait_for(naming_started.wait(), timeout=2.0)
        try:
            async with asyncio.timeout(2):
                plain = await client.post(
                    EXPLORE_WORKER, json={**body, "include_labels": False}, headers=headers
                )
                if admission == 1:
                    assert plain.status_code == 429
                    assert len(loader.requests) == 1
                else:
                    assert plain.status_code == 200
                    bypassed = await client.post(EXPLORE_WORKER, json=body, headers=headers)
                    assert bypassed.status_code == 200
                    graph = GraphExploreResponse.model_validate_json(bypassed.content)
                    assert graph.provenance.naming_model is None
        finally:
            release_naming.set()
        result = await first
        assert result.status_code == 200
        assert (
            GraphExploreResponse.model_validate_json(result.content).provenance.naming_model
            == "slow-llm-v1"
        )


async def test_slow_naming_respects_remaining_worker_deadline_instead_of_504(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(graph_worker, "EXPLORE_DEADLINE", 0.6)
    monkeypatch.setattr(graph_worker, "RESPONSE_RESERVE", 0.15)

    started = asyncio.Event()

    class HangingSummarizer:
        model_id = "hang-llm-v1"

        async def summarize(self, cluster_input: ClusterNamingInput) -> ClusterLabel:
            started.set()
            await asyncio.sleep(5.0)
            raise AssertionError("naming should have been cancelled")

    _clear_env(monkeypatch)
    token = secrets.token_urlsafe(32)
    monkeypatch.setenv("OK_EXPLORE_TOKEN", token)
    # Prepare takes 0.25s of 0.6s; remaining minus reserve caps naming -> 200 c-TF-IDF.
    pipeline = GraphExplorePipeline(
        FakeLoader(delay=0.25),
        scorer=OKScorerAdapter(),
        namer=CachedClusterNamer(summarizer=HangingSummarizer(), budget=5.0),
    )
    async with (
        serving(graph_app(pipeline=pipeline)) as url,
        httpx.AsyncClient(base_url=url, trust_env=False) as client,
    ):
        resp = await client.post(
            EXPLORE_WORKER,
            json={"seeds": ["1", "5"]},
            headers={"Authorization": f"Bearer {token}", "X-OK-Generate-Labels": "1"},
        )
        assert started.is_set()
        assert resp.status_code == 200
        parsed = GraphExploreResponse.model_validate_json(resp.content, strict=True)
        assert parsed.provenance.naming_model is None
        assert all(c.label_source == "ctfidf" for layer in parsed.hierarchy for c in layer.clusters)


async def test_large_graph_response_passes_at_the_size_limit_and_fails_one_byte_above_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    large_subgraph = _sample_subgraph(count=450, title_pad=" " + ("analysis " * 600))
    pipeline = GraphExplorePipeline(FakeLoader(large_subgraph), scorer=OKScorerAdapter())
    async with graph_client(pipeline) as client:
        resp = await client.post(
            EXPLORE_APP, json={"seeds": ["1", "5"], "max_nodes": 500, "include_labels": False}
        )
        assert resp.status_code == 200
        assert len(resp.content) > 2 * 1024 * 1024
        parsed = GraphExploreResponse.model_validate_json(resp.content, strict=True)
        assert len(parsed.nodes) == 450

    # The same valid graph, so that only its size can be the reason to refuse it.
    big_app = FastAPI()

    @big_app.post(EXPLORE_WORKER)
    async def huge() -> Response:
        return Response(content=resp.content, media_type="application/json")

    async with serving(big_app) as url:
        with pytest.raises(Problem) as default_err:
            await fetch(httpx.Request("POST", f"{url}{EXPLORE_WORKER}"), seconds=5)
        assert default_err.value.status == 503

    async with app_client(big_app, monkeypatch) as client:
        monkeypatch.setattr(app_graph, "MAX_GRAPH_RESPONSE", len(resp.content))
        fits = await client.post(EXPLORE_APP, json={"seeds": ["1"]})
        assert fits.status_code == 200
        assert fits.content == resp.content
        monkeypatch.setattr(app_graph, "MAX_GRAPH_RESPONSE", len(resp.content) - 1)
        refused = await client.post(EXPLORE_APP, json={"seeds": ["1"]})
        assert refused.status_code == 503


async def test_app_relays_worker_bytes_unchanged_and_refuses_unreadable_answers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph = await GraphExplorePipeline(FakeLoader()).run(GraphExploreRequest(seeds=("1", "5")))
    # None of these strings is a number or a key. The last ones need two and four bytes in UTF-8.
    look_alikes = ["NaN", "schema_version", '"schema_version": 2', "é", "\U0001d6fc"]
    # Indented and with a field that this app does not know, so a parsed copy would differ.
    data: dict[str, Any] = {**graph.model_dump(mode="json"), "added_in_v1": look_alikes}
    # A release source can have any name. Only the top-level key is the version.
    data["provenance"]["releases"]["schema_version"] = None
    valid = json.dumps(data, indent=1, ensure_ascii=False).encode()
    GraphExploreResponse.model_validate_json(valid, strict=True)
    version = b'"schema_version": 1,'
    elapsed = f'"elapsed_ms": {graph.provenance.elapsed_ms}'.encode()

    def changed(old: bytes, new: bytes) -> bytes:
        assert old in valid
        return valid.replace(old, new, 1)

    def added(value: bytes) -> bytes:
        return changed(version, version + b'"added": ' + value + b",")

    json_type = ("application/json",)
    refusals = [
        (("text/html",), valid),
        (("",), valid),
        ((), valid),
        (("application/json; charset=utf-8", "text/html"), valid),
        (("application/json", "application/json"), valid),
        (json_type, b"\xef\xbb\xbf" + valid),
        (json_type, valid.decode().encode("utf-16")),
        (json_type, added(b"1e400")),
        (json_type, added(b"-1" + b"0" * 400)),
        (json_type, added(b"[" * 100_000 + b"]" * 100_000)),
        (json_type, added(b"[" + b"{}," * 1_000_000 + b"{}]")),
        (json_type, b"<html>secret upstream page</html>"),
        (json_type, b"[" + valid + b"]"),
        (json_type, valid[:-2]),
        (json_type, valid + b"{}"),
        (json_type, changed(b"Nature", b"Nat\xffre")),
        *(
            (json_type, changed(old, old.rpartition(b" ")[0] + b" " + number))
            for number in (b"NaN", b"Infinity", b"-Infinity")
            for old in (elapsed, b'"citation_count": 25', b'"weight": 1.0')
        ),
        *(
            (json_type, changed(version, b'"schema_version": ' + value + b","))
            for value in (b"true", b"1.0", b"1e0", b'"1"', b"2", b"null", b"{}")
        ),
        (json_type, changed(version, b"")),
        (json_type, changed(version, b'"schema_version": 2,' + version)),
        (json_type, changed(version, version + b'"schema_version" : 1,')),
        (json_type, changed(version, b'"schema_version": 2, "schema\\u005fversion": 1,')),
        (json_type, changed(version, version + b'"schema\\u005fversion": 1,')),
        *(
            (json_type, json.dumps({k: v for k, v in data.items() if k != missing}).encode())
            for missing in ("provenance", "nodes", "edges", "hierarchy")
        ),
    ]
    answers = iter([*refusals, (("Application/JSON; charset=utf-8",), valid)])
    worker = FastAPI()

    @worker.post(EXPLORE_WORKER)
    async def answer() -> Response:
        media_types, body = next(answers)
        response = Response(body)
        for media_type in media_types:
            response.headers.append("Content-Type", media_type)
        return response

    for name in ("GRAPH", "SEARCH_BODY"):
        work: Work = getattr(app_graph, name)
        monkeypatch.setattr(app_graph, name, replace(work, per_minute=6000, burst=100))
    async with app_client(worker, monkeypatch) as client:
        for media_types, body in refusals:
            refused = await client.post(EXPLORE_APP, json={"seeds": ["1", "5"]})
            assert refused.status_code == 503, (media_types, body[:80])
            assert refused.json()["code"] == "upstream_unavailable"
            assert b"secret" not in refused.content
        # A client has one slot, so this also shows that each refusal gave it back.
        relayed = await client.post(EXPLORE_APP, json={"seeds": ["1", "5"]})
        assert relayed.status_code == 200
        assert relayed.headers["Content-Type"] == "application/json"
        assert relayed.headers["Content-Length"] == str(len(valid))
        assert relayed.content == valid


async def test_app_keeps_no_objects_of_a_dense_graph_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph = await GraphExplorePipeline(FakeLoader()).run(GraphExploreRequest(seeds=("1", "5")))
    dense = b",".join([b"{}"] * 300_000)
    body = graph.model_dump_json().encode()[:-1] + b',"added_in_v1":[' + dense + b"]}"
    worker = FastAPI()

    @worker.post(EXPLORE_WORKER)
    async def answer() -> Response:
        return Response(body, media_type="application/json")

    async with app_client(worker, monkeypatch) as client:
        tracemalloc.start()
        try:
            relayed = await client.post(EXPLORE_APP, json={"seeds": ["1", "5"]})
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
    assert relayed.content == body
    # Keeping the 300,000 empty objects took 24 MiB.
    assert peak < 12 * 1024 * 1024


async def test_app_counts_only_separators_outside_strings(monkeypatch: pytest.MonkeyPatch) -> None:
    # Escaped quotes and backslashes cross the pieces that the check reads at every offset.
    titles = _sample_subgraph(title_pad='",[\\' * 150_000)
    graph = await GraphExplorePipeline(FakeLoader(titles)).run(
        GraphExploreRequest(seeds=("1", "5"), include_labels=False)
    )
    valid = graph.model_dump_json().encode()
    assert valid.count(b",") + valid.count(b"[") > app_graph.MAX_VALUES
    dense = valid[:-1] + b',"added":[' + b"0," * app_graph.MAX_VALUES + b"0]}"
    answers = iter([valid, dense])
    worker = FastAPI()

    @worker.post(EXPLORE_WORKER)
    async def answer() -> Response:
        return Response(next(answers), media_type="application/json")

    async with app_client(worker, monkeypatch) as client:
        relayed = await client.post(EXPLORE_APP, json={"seeds": ["1", "5"]})
        assert relayed.status_code == 200
        assert relayed.content == valid
        refused = await client.post(EXPLORE_APP, json={"seeds": ["1", "5"]})
        assert refused.status_code == 503


async def test_refused_answers_free_their_memory_without_the_garbage_collector(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph = await GraphExplorePipeline(FakeLoader()).run(GraphExploreRequest(seeds=("1", "5")))
    keys = b"".join(b',"added_%d":0' % number for number in range(50_000))
    valid = graph.model_dump_json().encode()[:-1] + keys + b"}"
    version = b'"schema_version":1'
    assert version in valid
    refusals = [
        valid.replace(version, b'"schema_version":2', 1),
        valid.replace(b'"nodes":', b'"other":', 1),
        valid + b"}",
        valid[:-1] + b',"added":' + b"[" * 100_000 + b"]" * 100_000 + b"}",
        valid[:-1] + b',"added":"\xff"}',
    ]
    answers = iter([refusals[0], *refusals])
    worker = FastAPI()

    @worker.post(EXPLORE_WORKER)
    async def answer() -> Response:
        return Response(next(answers), media_type="application/json")

    for name in ("GRAPH", "SEARCH_BODY"):
        work: Work = getattr(app_graph, name)
        monkeypatch.setattr(app_graph, name, replace(work, per_minute=6000, burst=100))
    async with app_client(worker, monkeypatch) as client:
        # The first request also allocates what the app keeps for good.
        assert (await client.post(EXPLORE_APP, json={"seeds": ["1"]})).status_code == 503
        gc.collect()
        gc.disable()
        tracemalloc.start()
        try:
            for _ in refusals:
                before = tracemalloc.get_traced_memory()[0]
                refused = await client.post(EXPLORE_APP, json={"seeds": ["1"]})
                assert refused.status_code == 503
                # The body takes 0.8 MiB, and its parsed keys several more. Both servers still
                # finish the exchange for a moment.
                kept = 0
                for _ in range(200):
                    kept = tracemalloc.get_traced_memory()[0] - before
                    if kept < 256 * 1024:
                        break
                    await asyncio.sleep(0.01)
                else:
                    pytest.fail(f"{kept} bytes stay allocated")
        finally:
            tracemalloc.stop()
            gc.enable()


async def test_requests_and_upstream_answers_need_one_exact_json_content_type(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    accepted = [
        ["application/json"],
        ["Application/JSON"],
        ["application/json; charset=utf-8"],
        ["application/json;charset=UTF-8"],
        ['application/json; charset="UTF-8"'],
    ]
    refused = [
        [],
        [""],
        ["text/html"],
        ["application/jsonp"],
        ["application/json", "application/json"],
        ["application/json; charset=utf-8", "text/html"],
        ["application/json, text/html"],
        ["application/json; charset=utf-8, text/html"],
        ["application/json; garbage"],
        ["application/json;"],
        ["application/json; charset"],
        ["application/json; charset="],
        ['application/json; charset="utf-8'],
        ["application/json; charset=utf-16"],
        ["application/json; charset=utf-8; charset=utf-8"],
        ["application/json; charset=utf-8; garbage"],
    ]
    graph = await GraphExplorePipeline(FakeLoader()).run(GraphExploreRequest(seeds=("1", "5")))
    valid = graph.model_dump_json().encode()
    worker = FastAPI()
    upstream_types: list[str] = []

    @worker.post(EXPLORE_WORKER)
    async def answer() -> Response:
        response = Response(valid)
        for value in upstream_types:
            response.headers.append("Content-Type", value)
        return response

    for name in ("GRAPH", "SEARCH_BODY"):
        work: Work = getattr(app_graph, name)
        monkeypatch.setattr(app_graph, name, replace(work, per_minute=6000, burst=100))
    async with app_client(worker, monkeypatch) as client:

        async def explore(request_types: list[str]) -> int:
            headers = [("Content-Type", value) for value in request_types]
            body = b'{"seeds": ["1"]}'
            return (await client.post(EXPLORE_APP, content=body, headers=headers)).status_code

        for content_types in accepted + refused:
            fine = content_types in accepted
            upstream_types = ["application/json"]
            assert await explore(content_types) == (200 if fine else 400), content_types
            upstream_types = content_types
            assert await explore(["application/json"]) == (200 if fine else 503), content_types


async def test_fetch_keeps_fragmented_bodies_small_and_stops_at_the_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    body = bytes(range(256)) * 512

    class Fragments(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncGenerator[bytes]:
            for at in range(0, len(body), 2):
                yield body[at : at + 2]

    async def respond(self: httpx.AsyncHTTPTransport, request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=Fragments())

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", respond)
    request = httpx.Request("GET", "http://fragments.test/")
    assert await fetch(request, seconds=5, max_bytes=len(body)) == body
    tracemalloc.start()
    try:
        await fetch(request, seconds=5, max_bytes=len(body))
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    # Keeping each fragment as an object of its own took 8 MiB for these 128 KiB.
    assert peak < 1024 * 1024
    with pytest.raises(Problem) as refused:
        await fetch(request, seconds=5, max_bytes=len(body) - 1)
    assert refused.value.status == 503


async def test_timeout_busy_worker_preserves_retry_after_and_unconfigured_graph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(graph_worker, "EXPLORE_DEADLINE", 0.15)
    slow_pipeline = GraphExplorePipeline(FakeLoader(delay=0.5), scorer=OKScorerAdapter())
    async with graph_client(slow_pipeline) as client:
        timed_out = await client.post(EXPLORE_APP, json={"seeds": ["1", "5"]})
        assert timed_out.status_code == 504

    # Busy worker returns 429 with Retry-After: 5, and ok-app preserves that value.
    monkeypatch.setattr(graph_worker, "EXPLORE_DEADLINE", 5.0)
    entered = asyncio.Event()
    release = asyncio.Event()

    class BlockingLoader:
        async def load(self, request: GraphExploreRequest) -> Subgraph:
            entered.set()
            await release.wait()
            return _sample_subgraph()

        async def attach(
            self, request: GraphExploreRequest, subgraph: Subgraph, candidates: Sequence[str]
        ) -> Subgraph:
            return Subgraph(papers=(), citations=())

    _clear_env(monkeypatch)
    token = secrets.token_urlsafe(32)
    monkeypatch.setenv("OK_EXPLORE_TOKEN", token)
    worker = graph_app(pipeline=GraphExplorePipeline(BlockingLoader()))
    async with serving(worker) as worker_url:
        monkeypatch.setenv("OK_APP_MODE", "dev")
        monkeypatch.setenv("OK_GRAPH_URL", worker_url)
        monkeypatch.setenv("OK_GRAPH_TOKEN", token)
        async with (
            serving(web_app()) as public_url,
            httpx.AsyncClient(base_url=worker_url, trust_env=False) as direct,
            httpx.AsyncClient(base_url=public_url, trust_env=False) as browser,
        ):
            headers = {"Authorization": f"Bearer {token}"}
            first = asyncio.create_task(
                direct.post(EXPLORE_WORKER, json={"seeds": ["1", "5"]}, headers=headers)
            )
            await entered.wait()
            await browser.get("/api/v1/auth/login", headers={"Sec-Fetch-Site": "same-origin"})
            proxied_busy = await browser.post(EXPLORE_APP, json={"seeds": ["1", "5"]})
            assert proxied_busy.status_code == 429
            assert proxied_busy.headers.get("Retry-After") == "5"
            release.set()
            assert (await first).status_code == 200

    # Unconfigured app returns 503 after auth.
    _clear_env(monkeypatch)
    monkeypatch.setenv("OK_APP_MODE", "dev")
    async with (
        serving(web_app()) as public_url,
        httpx.AsyncClient(base_url=public_url, trust_env=False) as client,
    ):
        await client.get("/api/v1/auth/login", headers={"Sec-Fetch-Site": "same-origin"})
        resp = await client.post(EXPLORE_APP, json={"seeds": ["1"]})
        assert resp.status_code == 503


async def test_cancellation_keeps_worker_slot_held_until_cpu_thread_exits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    unblock = threading.Event()

    class BlockingEngine:
        uses_vectors = False

        async def cluster(
            self, request: GraphExploreRequest, subgraph: Subgraph, intents: Intents
        ) -> Clustering:
            def _work() -> Clustering:
                loop.call_soon_threadsafe(started.set)
                unblock.wait(timeout=5.0)
                return Clustering("blocking", {p.id: (0,) for p in subgraph.papers})

            return await run_blocking(_work)

    monkeypatch.setattr(graph_worker, "EXPLORE_DEADLINE", 0.1)
    _clear_env(monkeypatch)
    token = secrets.token_urlsafe(32)
    monkeypatch.setenv("OK_EXPLORE_TOKEN", token)
    pipeline = GraphExplorePipeline(FakeLoader(), engine=BlockingEngine())
    async with (
        serving(graph_app(pipeline=pipeline)) as url,
        httpx.AsyncClient(base_url=url, trust_env=False) as client,
    ):
        headers = {"Authorization": f"Bearer {token}"}
        first = asyncio.create_task(
            client.post(EXPLORE_WORKER, json={"seeds": ["1", "5"]}, headers=headers)
        )
        await started.wait()
        # Wait past EXPLORE_DEADLINE while the thread is still blocked; the slot MUST stay held.
        await asyncio.sleep(0.2)
        second = await client.post(EXPLORE_WORKER, json={"seeds": ["1", "5"]}, headers=headers)
        assert second.status_code == 429
        assert not first.done()
        unblock.set()
        timed_out = await first
        assert timed_out.status_code == 504
        # Once the thread has exited, a subsequent request succeeds cleanly.
        monkeypatch.setattr(graph_worker, "EXPLORE_DEADLINE", 5.0)
        third = await client.post(EXPLORE_WORKER, json={"seeds": ["1", "5"]}, headers=headers)
        assert third.status_code == 200


async def test_slow_browser_delivery_holds_graph_slot(monkeypatch: pytest.MonkeyPatch) -> None:
    # Use a small piece size so the response streams across multiple sends, allowing a pause.
    monkeypatch.setattr(app_graph, "SEND_PIECE", 1024)
    first_send = asyncio.Event()
    release_send = asyncio.Event()
    original_call = app_graph.GraphResponse.__call__

    async def gated_call(
        self: app_graph.GraphResponse, scope: Scope, receive: Receive, send: Send
    ) -> None:
        async def slow_send(message: Message) -> None:
            if message.get("type") == "http.response.body" and not first_send.is_set():
                first_send.set()
                await release_send.wait()
            await send(message)

        await original_call(self, scope, receive, slow_send)

    monkeypatch.setattr(app_graph.GraphResponse, "__call__", gated_call)
    pipeline = GraphExplorePipeline(FakeLoader(), scorer=OKScorerAdapter())
    async with graph_client(pipeline) as client:
        # One client has slots_per_client=1 and waiting_per_client=1, so a 3rd request must 429.
        r1 = asyncio.create_task(client.post(EXPLORE_APP, json={"seeds": ["1", "5"]}))
        await first_send.wait()
        r2 = asyncio.create_task(client.post(EXPLORE_APP, json={"seeds": ["1", "5"]}))
        await asyncio.sleep(0.05)
        r3 = await client.post(EXPLORE_APP, json={"seeds": ["1", "5"]})
        assert r3.status_code == 429
        release_send.set()
        assert (await r1).status_code == 200
        assert (await r2).status_code == 200


async def test_ok_scorer_adapter_presets_custom_weights_and_archetypes() -> None:
    subgraph = _sample_subgraph(count=6)
    archetypes = Archetypes(
        model="archetype-v05",
        by_paper={
            "1": NodeArchetype(main_tags=("survey",), unsure=False, model_version="v0.5"),
            "2": NodeArchetype(main_tags=("non_research",), unsure=False, model_version="v0.5"),
        },
    )
    adapter = OKScorerAdapter()
    req = GraphExploreRequest(
        seeds=("1", "5"),
        score_preset="custom",
        custom_weights={"graph_authority": 0.6, "archetype_boost": 0.4},
    )
    scores = await adapter.score(req, subgraph, archetypes)
    assert scores["1"].preset == "custom"
    assert "archetype_boost" in scores["1"].active_signals
    assert scores["1"].total > scores["2"].total


def _parse_multipart_tables(raw_body: bytes) -> dict[str, list[int]]:
    """Extract TSV external table IDs from a ClickHouse multipart request."""
    body = raw_body.decode("latin1")
    tables: dict[str, list[int]] = {}
    for part in body.split('; name="'):
        if '"; filename="' not in part:
            continue
        name = part.split('"', 1)[0]
        _, _, payload = part.partition("\r\n\r\n")
        raw = payload.split("\r\n--", 1)[0]
        tables[name] = [int(line) for line in raw.splitlines() if line.strip()]
    return tables


async def test_clickhouse_loader_frontier_truncation_unicode_and_errors() -> None:
    # Realistic in-memory tables obeying SQL filters and LIMITs.
    # Paper 2 is cited by 1, but absent from papers_slim (tombstoned).
    papers_slim: dict[int, dict[str, Any]] = {
        1: {
            "corpusid": 1,
            # Includes U+0085 (NEL) which str.splitlines() wrongly splits.
            "title": "Seed\u0085one",
            "year": 2022,
            "venue": "ICML",
            "citationcount": 50,
        },
        3: {
            "corpusid": 3,
            "title": "Live neighbor",
            "year": 2023,
            "venue": "ACL",
            "citationcount": 10,
        },
        4: {"corpusid": 4, "title": "Second hop", "year": 2024, "venue": None, "citationcount": 5},
        5: {"corpusid": 5, "title": "Candidate A", "year": 2024, "venue": None, "citationcount": 3},
        6: {"corpusid": 6, "title": "Candidate B", "year": 2024, "venue": None, "citationcount": 2},
    }
    edges_out: list[tuple[int, int, bool]] = [
        (1, 2, False),  # 2 is dead/missing in papers_slim
        (1, 3, True),
        (3, 4, False),
        (5, 1, True),
        (5, 3, False),
        (6, 1, True),
    ]

    async def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("accept-encoding") == "identity"
        raw_body = await request.aread()
        query = request.url.params.get("query") or raw_body.decode("utf-8")
        limit = int(request.url.params.get("param_limit", "10000"))
        tables = _parse_multipart_tables(raw_body)
        if "FROM applied" in query:
            rows: list[dict[str, Any]] = [
                {"target": "papers_slim", "release": "2026-12-08"},
                {"target": "citation_edges_out", "release": "2026-12-08"},
                {"target": "citation_edges_in", "release": "2026-12-08"},
            ]
        elif "frontier" in tables:
            frontier = set(tables["frontier"])
            visited = set(tables["visited"])
            refs = {b for a, b, _ in edges_out if a in frontier and "citing IN frontier" in query}
            citers = {a for a, b, _ in edges_out if b in frontier and "cited IN frontier" in query}
            # Both citers outrank the references, including the missing one.
            rows = [
                {"neighbor": n, "is_reference": n in refs}
                for n in (sorted(citers - visited)[:limit] + sorted(refs - visited)[:limit])
            ]
            if "FROM papers_slim" in query:
                rows = [{"corpusid": r["neighbor"]} for r in rows if r["neighbor"] in papers_slim][
                    :1
                ]
        elif "FROM papers_slim" in query:
            ids = set(tables.get("ids", []))
            rows = [papers_slim[i] for i in sorted(ids) if i in papers_slim]
        elif "WHERE citing IN candidates" in query:
            cands = set(tables.get("candidates", []))
            existing = set(tables.get("existing", []))
            all_ids = set(tables.get("all_ids", []))
            found: dict[tuple[int, int], bool] = {}
            for citing, cited, infl in edges_out:
                if citing == cited:
                    continue
                if (citing in cands and cited in all_ids) or (
                    cited in cands and citing in existing
                ):
                    found[(citing, cited)] = found.get((citing, cited), False) or infl
            ordered = sorted(found.items(), key=lambda kv: (not kv[1], kv[0][0], kv[0][1]))
            rows = [
                {"citing": c, "cited": d, "isinfluential": infl} for (c, d), infl in ordered[:limit]
            ]
        elif "FROM citation_edges_out" in query:
            ids = set(tables.get("ids", []))
            found_e: dict[tuple[int, int], bool] = {}
            for citing, cited, infl in edges_out:
                if citing in ids and cited in ids and citing != cited:
                    found_e[(citing, cited)] = found_e.get((citing, cited), False) or infl
            ordered_e = sorted(found_e.items(), key=lambda kv: (not kv[1], kv[0][0], kv[0][1]))
            rows = [
                {"citing": c, "cited": d, "isinfluential": infl}
                for (c, d), infl in ordered_e[:limit]
            ]
        else:
            rows = []
        # Emit U+0085 literally (ensure_ascii=False), matching ClickHouse JSONEachRow.
        body = ("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n").encode("utf-8")
        return httpx.Response(200, stream=httpx.ByteStream(body))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        ch = ClickHouseClient(
            ClickHouseConfig(url="http://127.0.0.1:8123", user="reader", password="dev"),
            http_client,
        )
        loader = ClickHouseSubgraphLoader(ch)

        # 1. Dead paper 2 must not consume frontier capacity; paper 3 is reached, U+0085 preserved.
        req1 = GraphExploreRequest(seeds=("1",), k=1, direction="out", max_nodes=2, max_edges=5)
        sg1 = await loader.load(req1)
        assert [p.id for p in sg1.papers] == ["1", "3"]
        assert sg1.papers[0].title == "Seed\u0085one"
        assert sg1.nodes_truncated is False
        assert sg1.edges_truncated is False

        # 2. Seed fills max_nodes=1 while live neighbor 3 exists -> nodes_truncated=True.
        req2 = GraphExploreRequest(seeds=("1",), k=1, direction="out", max_nodes=1, max_edges=5)
        sg2 = await loader.load(req2)
        assert [p.id for p in sg2.papers] == ["1"]
        assert sg2.nodes_truncated is True

        # 3. Exact-fill intermediate hop (k=2, max_nodes=2 fills at hop 1 with {1, 3}, hop 2 has 4)
        #    -> nodes_truncated=True; max_edges=0 with live edge (1->3) -> edges_truncated=True.
        req3 = GraphExploreRequest(seeds=("1",), k=2, direction="out", max_nodes=2, max_edges=0)
        sg3 = await loader.load(req3)
        assert [p.id for p in sg3.papers] == ["1", "3"]
        assert sg3.nodes_truncated is True
        assert sg3.citations == ()
        assert sg3.edges_truncated is True

        # Even with a tombstone ahead of it, the live reference gets half the two slots.
        cut = await loader.load(GraphExploreRequest(seeds=("1",), max_nodes=3))
        assert [p.id for p in cut.papers] == ["1", "3", "5"]
        assert cut.nodes_truncated

        # 4. attach() selects only retained candidates (node_room=1 -> keeps 5, drops 6) before
        #    loading edges, and reports edges_truncated accurately when edge_room=1 vs 2 edges.
        req4 = GraphExploreRequest(seeds=("1",), k=1, direction="out", max_nodes=3, max_edges=2)
        sg4 = await loader.load(req4)  # nodes={1, 3}, edges=[(1->3)]
        assert len(sg4.papers) == 2 and len(sg4.citations) == 1
        attached = await loader.attach(req4, sg4, ["5", "6"])
        assert [p.id for p in attached.papers] == ["5"]
        assert attached.nodes_truncated is True
        assert len(attached.citations) == 1
        assert attached.citations[0].citing == "5"
        assert attached.edges_truncated is True

        # A long run of missing IDs must not trigger unbounded queries or skip to hop two.
        edges_out.extend((1, cid, False) for cid in range(1000, 2000))
        partial = await loader.load(GraphExploreRequest(seeds=("1",), direction="out", max_nodes=3))
        assert [p.id for p in partial.papers] == ["1", "3"]
        assert partial.nodes_truncated

    # Compressed ClickHouse response is refused before decompression.
    def gzip_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, headers={"Content-Encoding": "gzip"}, stream=httpx.ByteStream(b"fake")
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(gzip_handler)) as http_client:
        ch = ClickHouseClient(
            ClickHouseConfig(url="http://127.0.0.1:8123", user="reader", password="dev"),
            http_client,
        )
        with pytest.raises(ClickHouseError) as err:
            await ch.query("SELECT 1")
        assert err.value.status == 503

    # ClickHouse timeout exception code maps to 504.
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            500, headers={"X-ClickHouse-Exception-Code": "159"}, stream=httpx.ByteStream(b"slow")
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(timeout_handler)) as http_client:
        ch = ClickHouseClient(
            ClickHouseConfig(url="http://127.0.0.1:8123", user="reader", password="dev"),
            http_client,
        )
        with pytest.raises(ClickHouseError) as err:
            await ch.query("SELECT 1")
        assert err.value.status == 504


def test_clickhouse_tls_validation() -> None:
    assert build_tls(None, url_scheme="http") is None
    with pytest.raises(ValueError, match="HTTPS"):
        build_tls("cert", url_scheme="http")
    with pytest.raises(ValueError, match="Only CA certificates"):
        build_tls("-----BEGIN PRIVATE KEY-----\n...", url_scheme="https")
    with pytest.raises(ValueError, match="Invalid"):
        build_tls("not-a-cert", url_scheme="https")
    bundle = ssl.create_default_context(cafile=certifi.where())
    root = bundle.get_ca_certs(binary_form=True)[0]
    ctx = build_tls(ssl.DER_cert_to_PEM_cert(root), url_scheme="https")
    assert isinstance(ctx, ssl.SSLContext)


def test_http_fetch_rejects_nonpositive_max_bytes_and_handles_retry_after() -> None:
    assert service_http.DEFAULT_MAX_BYTES == 2 * 1024 * 1024
    with pytest.raises(ValueError, match="max_bytes"):
        asyncio.run(fetch(httpx.Request("GET", "http://127.0.0.1:1"), seconds=1, max_bytes=0))

    async def check_retry_after(header: str | None, expected: int) -> None:
        app = FastAPI()

        @app.get("/r")
        async def route() -> Response:
            headers = {} if header is None else {"Retry-After": header}
            return Response(status_code=429, headers=headers)

        async with serving(app) as url:
            with pytest.raises(Problem) as err:
                await fetch(httpx.Request("GET", f"{url}/r"), seconds=5, internal=True)
            assert err.value.status == 429 and err.value.retry_after == expected

    async def run_cases() -> None:
        for raw, expected in (
            ("5", 5),
            ("00005", 5),
            ("3601", 3600),
            ("9" * 4400, 3600),
            ("0", 1),
            ("00000", 1),
            ("\u00b2", 1),
            ("-3", 1),
            ("abc", 1),
            (None, 1),
        ):
            await check_retry_after(raw, expected)

    asyncio.run(run_cases())


@needs_clickhouse
def test_clickhouse_graph_sql_against_real_migrations(tmp_path: Path) -> None:
    seed_sql = """
        INSERT INTO papers_slim (
            corpusid, title, year, venue, citationcount, influentialcitationcount, referencecount
        ) VALUES
            (1, 'Seed paper', 2020, 'ICML', 100, 10, 5),
            (2, 'Citing paper', 2021, 'NeurIPS', 40, 4, 8),
            (3, 'Cited paper', 2019, 'ACL', 200, 20, 12),
            (4, 'Semantic paper', 2023, 'ICLR', 15, 2, 3);
        INSERT INTO citation_edges_out (citing, cited, isinfluential, intents) VALUES
            (1, 99, 0, 0),
            (1, 3, 1, 1),
            (2, 1, 0, 2),
            (4, 1, 1, 1),
            (1, 1, 0, 0);
        INSERT INTO citation_edges_in (citing, cited, isinfluential, intents) VALUES
            (1, 99, 0, 0),
            (1, 3, 1, 1),
            (2, 1, 0, 2),
            (4, 1, 1, 1),
            (1, 1, 0, 0);
    """
    setup = f"{up()}{seed_sql}"

    # 1. Metadata query
    meta_sql = (
        setup
        + "CREATE TEMPORARY TABLE ids (id UInt64); INSERT INTO ids VALUES (1), (2), (999);\n"
        + f"{METADATA_SQL} FORMAT JSONEachRow;\n"
    )
    meta_rows = clickhouse_local(meta_sql, tmp_path / "meta")
    assert [r["corpusid"] for r in meta_rows] == [1, 2]
    assert meta_rows[0]["title"] == "Seed paper"

    # The sample includes raw IDs. Only the subsequent metadata lookup can admit a paper.
    directions: tuple[tuple[Direction, list[int]], ...] = (
        ("both", [2, 3, 4, 99]),
        ("out", [3, 99]),
        ("in", [2, 4]),
    )
    for direction, expected in directions:
        hop_sql = (
            setup
            + "CREATE TEMPORARY TABLE frontier (id UInt64); INSERT INTO frontier VALUES (1);\n"
            + "CREATE TEMPORARY TABLE visited (id UInt64); INSERT INTO visited VALUES (1);\n"
            + f"{neighbors_sql(direction)} FORMAT JSONEachRow;\n"
        )
        rows = clickhouse_local(hop_sql, tmp_path / f"hop_{direction}", limit="10")
        assert sorted(r["neighbor"] for r in rows) == expected

    probe = (
        setup
        + "CREATE TEMPORARY TABLE frontier (id UInt64); INSERT INTO frontier VALUES (1);"
        + "CREATE TEMPORARY TABLE visited (id UInt64); INSERT INTO visited VALUES (1);"
    )
    probe_sql = f"{neighbors_sql('out', 'probe')} FORMAT JSONEachRow;\n"
    assert clickhouse_local(probe + probe_sql, tmp_path / "live") == [{"corpusid": 3}]
    missing = probe + "INSERT INTO visited VALUES (3);"
    assert clickhouse_local(missing + probe_sql, tmp_path / "missing") == []

    # 4 links to both frontier papers. 3 beats 2 on peer links. Neither duplicates nor
    # links to peers alone (8) make a paper more eligible.
    ranking = (
        setup
        + """
        INSERT INTO citation_edges_out (citing, cited, isinfluential, intents)
        VALUES (2,1,0,0),(3,2,0,0),(3,4,0,0),(3,8,0,0),(4,7,0,0);
        INSERT INTO citation_edges_in (citing, cited, isinfluential, intents)
        VALUES (2,1,0,0),(3,2,0,0),(3,4,0,0),(3,8,0,0),(4,7,0,0);
        CREATE TEMPORARY TABLE frontier (id UInt64); INSERT INTO frontier VALUES (1),(7);
        CREATE TEMPORARY TABLE visited (id UInt64); INSERT INTO visited VALUES (1),(7),(99);
        CREATE TEMPORARY TABLE peers (id UInt64); INSERT INTO peers VALUES (2),(3),(4);
        """
    )
    directions = (("both", [4, 3]), ("out", [3]), ("in", [4]))
    for direction, expected in directions:
        sql = ranking + f"{neighbors_sql(direction, 'rank')} FORMAT JSONEachRow;\n"
        ranked = clickhouse_local(sql, tmp_path / f"rank_{direction}", limit="1")
        assert [r["neighbor"] for r in ranked] == expected

    # 3. Induced edges query (excludes self-loop 1->1, orders influential first)
    edges_sql = (
        setup
        + "CREATE TEMPORARY TABLE ids (id UInt64); INSERT INTO ids VALUES (1), (2), (3);\n"
        + f"{EDGES_SQL} FORMAT JSONEachRow;\n"
    )
    edge_rows = clickhouse_local(edges_sql, tmp_path / "edges", limit="10")
    assert edge_rows == [
        {"citing": 1, "cited": 3, "isinfluential": True},
        {"citing": 2, "cited": 1, "isinfluential": False},
    ]

    # 4. Attach edges query (candidate 4 connecting to existing {1, 2, 3})
    attach_sql = (
        setup
        + "CREATE TEMPORARY TABLE candidates (id UInt64); INSERT INTO candidates VALUES (4);\n"
        + "CREATE TEMPORARY TABLE existing (id UInt64); "
        + "INSERT INTO existing VALUES (1), (2), (3);\n"
        + "CREATE TEMPORARY TABLE all_ids (id UInt64); "
        + "INSERT INTO all_ids VALUES (1), (2), (3), (4);\n"
        + f"{ATTACH_EDGES_SQL} FORMAT JSONEachRow;\n"
    )
    attach_rows = clickhouse_local(attach_sql, tmp_path / "attach", limit="10")
    assert attach_rows == [{"citing": 4, "cited": 1, "isinfluential": True}]

    # 5. Releases query runs cleanly against real `applied` table.
    rel_rows = clickhouse_local(f"{setup}{RELEASE_SQL} FORMAT JSONEachRow;\n", tmp_path / "rel")
    assert isinstance(rel_rows, list)
