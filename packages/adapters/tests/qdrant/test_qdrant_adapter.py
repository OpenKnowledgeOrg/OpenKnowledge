"""Adapter tests for QdrantSink, QdrantRetriever, and HttpxQdrantTransport."""

from __future__ import annotations

import json
import ssl
from dataclasses import replace
from typing import Any

import httpx
import numpy as np
import pytest
from pydantic import HttpUrl, SecretStr

from openknowledge_adapters.qdrant import (
    HttpxQdrantTransport,
    QdrantConfig,
    QdrantSink,
    collection_create_body,
    connect,
    payload_index_schema,
    translate_filter,
)
from openknowledge_contracts.vectors import (
    PAPERS_VECTORS,
    CollectionSpec,
    VectorContract,
    collection_name,
)
from openknowledge_core.embedding_runs.models import VectorFilter
from openknowledge_core.vectors import (
    VectorBatchRefused,
    VectorPoint,
    VectorRejected,
    VectorUnavailable,
    corpus_mean_digest,
)


def _config(api_key: str | None = "secret-key-xyz") -> QdrantConfig:
    return QdrantConfig(
        url=HttpUrl("http://127.0.0.1:6333"),
        api_key=SecretStr(api_key) if api_key else None,
        timeout_seconds=5.0,
        upsert_timeout_seconds=10.0,
        snapshot_timeout_seconds=30.0,
    )


def _held_config_for(contract: VectorContract, *, threshold: int) -> dict[str, Any]:
    body = collection_create_body(contract)
    params: dict[str, Any] = {
        "vectors": body["vectors"],
        "shard_number": body["shard_number"],
    }
    if "on_disk_payload" in body:
        params["on_disk_payload"] = body["on_disk_payload"]
    if "id_tracker" in body:
        params["id_tracker"] = body["id_tracker"]
    return {
        "params": params,
        "hnsw_config": body["hnsw_config"],
        "quantization_config": body["quantization_config"],
        "optimizer_config": {"indexing_threshold": threshold},
    }


def test_qdrant_config_rejects_url_credentials() -> None:
    with pytest.raises(ValueError, match="user or password"):
        QdrantConfig(url=HttpUrl("http://user:pass@192.0.2.9:6333"))


async def test_remote_qdrant_requires_tls_and_a_valid_private_ca() -> None:
    with pytest.raises(ValueError, match="requires HTTPS"):
        QdrantConfig(url=HttpUrl("http://qdrant.example:6333"))
    for ca in (None, SecretStr("broken"), SecretStr("invalid ☃")):
        with pytest.raises(VectorRejected, match="CA_CERT"):
            async with connect(
                QdrantConfig(url=HttpUrl("https://qdrant.example:8443"), ca_cert=ca)
            ):
                pytest.fail("unverified client opened")


def test_https_trusts_only_the_configured_ca() -> None:
    root = httpx.create_ssl_context(trust_env=False).get_ca_certs(binary_form=True)[0]
    config = QdrantConfig(
        url=HttpUrl("https://qdrant.example:8443"),
        ca_cert=SecretStr(ssl.DER_cert_to_PEM_cert(root)),
    )
    context = config.tls_context()
    assert context.check_hostname and context.verify_mode == ssl.CERT_REQUIRED
    assert context.get_ca_certs(binary_form=True) == [root]


def test_collection_create_body_supports_v115_binary_and_v118_turbo() -> None:
    v115 = collection_create_body(PAPERS_VECTORS)
    assert v115["vectors"] == {
        "size": 768,
        "distance": "Dot",
        "datatype": "float16",
        "on_disk": True,
    }
    assert v115["quantization_config"] == {
        "binary": {"encoding": "one_and_half_bits", "always_ram": True}
    }
    assert v115["optimizers_config"] == {"indexing_threshold": 0}

    # Qdrant 1.18 turbo (use_memory_tiers=False) uses always_ram & on_disk without memory tiers.
    turbo_118 = replace(
        PAPERS_VECTORS,
        collection_spec=CollectionSpec(
            shards=4,
            vector_datatype="float16",
            quantization_mode="turbo",
            quantization_bits="1.5bit",
            quantization_always_ram=True,
            use_memory_tiers=False,
        ),
    )
    v118 = collection_create_body(turbo_118)
    assert v118["vectors"] == {
        "size": 768,
        "distance": "Dot",
        "datatype": "float16",
        "on_disk": True,
    }
    assert v118["quantization_config"] == {"turbo": {"bits": "bits1_5", "always_ram": True}}
    assert "id_tracker" not in v118
    assert payload_index_schema(turbo_118.collection_spec, "integer") == {
        "type": "integer",
        "on_disk": True,
    }

    # Qdrant 1.20+ turbo (use_memory_tiers=True) emits memory tiers, turbo8, and id_tracker.
    turbo_120 = replace(
        PAPERS_VECTORS,
        collection_spec=CollectionSpec(
            shards=4,
            vector_datatype="turbo8",
            quantization_mode="turbo",
            quantization_bits="1.5bit",
            quantization_always_ram=True,
            use_memory_tiers=True,
            codes_memory="pinned",
            id_tracker_memory="cached",
            hnsw_memory="cold",
            payload_index_memory="cold",
            vectors_memory="cold",
        ),
    )
    v120 = collection_create_body(turbo_120)
    assert v120["vectors"]["datatype"] == "turbo8"
    assert v120["vectors"]["memory"] == "cold"
    assert v120["quantization_config"] == {"turbo": {"bits": "bits1_5", "memory": "pinned"}}
    assert v120["id_tracker"] == {"memory": "cached"}
    assert payload_index_schema(turbo_120.collection_spec, "integer") == {
        "type": "integer",
        "memory": "cold",
    }


async def test_transport_redacts_api_key_preserves_post_timeout_and_maps_transient() -> None:
    seen_timeouts: list[object] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_timeouts.append(request.extensions.get("timeout"))
        if request.url.path == "/secret-leak":
            return httpx.Response(400, json={"status": {"error": "invalid secret-key-xyz header"}})
        if request.url.path == "/busy":
            return httpx.Response(503, json={"status": {"error": "overloaded"}})
        if request.url.path == "/ok-post":
            return httpx.Response(200, json={"result": True})
        return httpx.Response(500, text="<html>not qdrant secret-key-xyz</html>")

    async with HttpxQdrantTransport(_config(), transport=httpx.MockTransport(handler)) as tr:
        await tr.post_json("/ok-post", {"a": 1})
        assert seen_timeouts[-1] == {"connect": 5.0, "read": 5.0, "write": 5.0, "pool": 5.0}

        with pytest.raises(VectorRejected) as exc_info:
            await tr.get_json("/secret-leak")
        assert "secret-key-xyz" not in str(exc_info.value)
        assert "***" in str(exc_info.value)

        with pytest.raises(VectorUnavailable, match="503"):
            await tr.get_json("/busy")

        with pytest.raises(VectorUnavailable) as non_qdrant:
            await tr.get_json("/html")
        assert "secret-key-xyz" not in str(non_qdrant.value)
        assert "not Qdrant's" in str(non_qdrant.value)


async def test_sink_full_lifecycle_prepare_write_finalize_publish_snapshot() -> None:
    contract = replace(PAPERS_VECTORS, dim=4)
    col = "papers-vec-v1-granite-r2-v1-raw-abc123def456"
    state: dict[str, Any] = {
        "exists": False,
        "threshold": 0,
        "payload_schema": {},
        "points": {},
        "polls": 0,
        "alias_target": "old-collection",
    }
    calls: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path))
        path = request.url.path
        if request.method == "GET" and path == f"/collections/{col}":
            if not state["exists"]:
                return httpx.Response(404, json={"status": {"error": "Not found"}})
            status = "green"
            indexed = len(state["points"])
            if state["threshold"] > 0:
                state["polls"] += 1
                # First poll after PATCH is yellow, next two are green.
                if state["polls"] == 1:
                    status = "yellow"
                    indexed = 0
            return httpx.Response(
                200,
                json={
                    "result": {
                        "status": status,
                        "optimizer_status": "ok",
                        "points_count": len(state["points"]),
                        "indexed_vectors_count": indexed,
                        "config": _held_config_for(contract, threshold=state["threshold"]),
                        "payload_schema": state["payload_schema"],
                    }
                },
            )
        if request.method == "PUT" and path == f"/collections/{col}":
            body = json.loads(request.content)
            state["exists"] = True
            state["threshold"] = body["optimizers_config"]["indexing_threshold"]
            return httpx.Response(200, json={"result": True})
        if request.method == "PUT" and path == f"/collections/{col}/index":
            body = json.loads(request.content)
            state["payload_schema"][body["field_name"]] = {"params": body["field_schema"]}
            return httpx.Response(200, json={"result": {"status": "completed"}})
        if request.method == "PUT" and path == f"/collections/{col}/points":
            assert request.url.params.get("wait") == "true"
            body = json.loads(request.content)
            for pt in body["points"]:
                state["points"][pt["id"]] = pt
            return httpx.Response(200, json={"result": {"status": "completed"}})
        if request.method == "PATCH" and path == f"/collections/{col}":
            body = json.loads(request.content)
            state["threshold"] = body["optimizers_config"]["indexing_threshold"]
            return httpx.Response(200, json={"result": True})
        if request.method == "POST" and path == f"/collections/{col}/points/count":
            assert json.loads(request.content) == {"exact": True}
            return httpx.Response(200, json={"result": {"count": len(state["points"])}})
        if request.method == "POST" and path == f"/collections/{col}/points/query":
            return httpx.Response(200, json={"result": {"points": [{"id": 1, "score": 0.99}]}})
        if request.method == "GET" and path == "/aliases":
            aliases = (
                [{"alias_name": "papers_vectors", "collection_name": state["alias_target"]}]
                if state["alias_target"]
                else []
            )
            return httpx.Response(200, json={"result": {"aliases": aliases}})
        if request.method == "POST" and path == "/collections/aliases":
            body = json.loads(request.content)
            assert body["actions"][0] == {"delete_alias": {"alias_name": "papers_vectors"}}
            assert body["actions"][1] == {
                "create_alias": {"collection_name": col, "alias_name": "papers_vectors"}
            }
            state["alias_target"] = col
            return httpx.Response(200, json={"result": True})
        if request.method == "POST" and path == f"/collections/{col}/snapshots":
            return httpx.Response(
                200, json={"result": {"name": "snap-1.snapshot", "size": 4096, "checksum": "abc"}}
            )
        raise AssertionError(f"unexpected request {request.method} {path}")

    async def no_sleep(_seconds: float) -> None:
        return None

    async with HttpxQdrantTransport(_config(), transport=httpx.MockTransport(handler)) as tr:
        sink = QdrantSink(tr, _config(), sleep=no_sleep, max_batch_bytes=200)
        assert await sink.prepare_generation(col, contract) is True
        # Payload indexes are created BEFORE any point writes.
        assert len(state["payload_schema"]) == 4

        # Tight max_batch_bytes forces automatic splitting across multiple PUT /points calls.
        pts = [
            VectorPoint(corpusid=i, vector=(1.0, 0.0, 0.0, 0.0), payload={"year": 2024})
            for i in range(1, 6)
        ]
        await sink.write_batch(col, pts)
        put_points_calls = [c for c in calls if c == ("PUT", f"/collections/{col}/points")]
        assert len(put_points_calls) >= 2
        assert len(state["points"]) == 5

        inspected = await sink.finalize(
            col,
            contract,
            expected_points=5,
            probe_vector=[1.0, 0.0, 0.0, 0.0],
            poll_interval_seconds=0.01,
            wait_timeout_seconds=10.0,
        )
        assert inspected.status == "green"
        assert inspected.points_count == 5
        assert inspected.smoke_query_ok is True
        assert state["polls"] >= 3  # 1 yellow + 2 consecutive green polls
        with pytest.raises(VectorRejected, match="not in bulk mode"):
            await sink.prepare_generation(col, contract)

        await sink.publish("papers_vectors", col)
        assert state["alias_target"] == col

        snap = await sink.create_snapshot(col)
        assert snap.name == "snap-1.snapshot" and snap.size_bytes == 4096


async def test_sink_maps_wait_timeout_and_optimizer_error() -> None:
    contract = replace(PAPERS_VECTORS, dim=4)
    col = "papers-vec-v1-err"

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "PUT" and request.url.path.endswith("/points"):
            return httpx.Response(200, json={"result": {"status": "wait_timeout"}})
        if request.method == "GET" and request.url.path == f"/collections/{col}":
            return httpx.Response(
                200,
                json={
                    "result": {
                        "status": "red",
                        "optimizer_status": {"error": "disk full"},
                        "points_count": 1,
                        "config": _held_config_for(contract, threshold=20_000),
                        "payload_schema": {
                            f.name: {
                                "params": payload_index_schema(contract.collection_spec, f.type)
                            }
                            for f in contract.payload_fields
                        },
                    }
                },
            )
        if request.method == "PATCH":
            return httpx.Response(200, json={"result": True})
        if request.method == "POST" and request.url.path.endswith("/points/count"):
            return httpx.Response(200, json={"result": {"count": 1}})
        return httpx.Response(200, json={"result": {"status": "acknowledged"}})

    async with HttpxQdrantTransport(_config(), transport=httpx.MockTransport(handler)) as tr:
        sink = QdrantSink(tr, _config())
        with pytest.raises(VectorUnavailable, match="timed out"):
            await sink.write_batch(col, [VectorPoint(corpusid=1, vector=(1.0, 0.0, 0.0, 0.0))])
        with pytest.raises(VectorRejected, match="disk full"):
            await sink.finalize(col, contract)


async def test_sink_refuses_non_completed_write_status() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"result": {"status": "acknowledged"}})

    async with HttpxQdrantTransport(_config(), transport=httpx.MockTransport(handler)) as tr:
        sink = QdrantSink(tr, _config())
        with pytest.raises(VectorBatchRefused, match="acknowledged"):
            await sink.write_batch("c", [VectorPoint(corpusid=1, vector=(1.0, 0.0, 0.0, 0.0))])


async def test_sink_checks_count_before_patch_and_handles_small_4shard_collection() -> None:
    # 20k turbo8 rows per segment fit below 20,000 KiB, unlike float16 rows.
    spec = replace(
        PAPERS_VECTORS.collection_spec,
        vector_datatype="turbo8",
        quantization_mode="turbo",
        use_memory_tiers=True,
    )
    contract = replace(PAPERS_VECTORS, collection_spec=spec)
    col = "papers-vec-v1-small"
    calls: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path))
        if request.method == "GET" and request.url.path == f"/collections/{col}":
            return httpx.Response(
                200,
                json={
                    "result": {
                        "status": "green",
                        "optimizer_status": "ok",
                        "segments_count": 4,
                        "points_count": 80_000,
                        "indexed_vectors_count": 0,
                        "config": _held_config_for(contract, threshold=20_000),
                        "payload_schema": {
                            f.name: {
                                "params": payload_index_schema(contract.collection_spec, f.type)
                            }
                            for f in contract.payload_fields
                        },
                    }
                },
            )
        if request.method == "POST" and request.url.path.endswith("/points/count"):
            return httpx.Response(200, json={"result": {"count": 80_000}})
        if request.method == "PATCH":
            return httpx.Response(200, json={"result": True})
        if request.method == "GET" and request.url.path == "/aliases":
            return httpx.Response(200, json={"result": {"aliases": []}})
        raise AssertionError(f"unexpected {request.method} {request.url.path}")

    async def no_sleep(_s: float) -> None:
        return None

    async with HttpxQdrantTransport(_config(), transport=httpx.MockTransport(handler)) as tr:
        sink = QdrantSink(tr, _config(), sleep=no_sleep)
        with pytest.raises(VectorRejected, match="exact point count 80000 does not match"):
            await sink.finalize(col, contract, expected_points=25_000)
        assert not any(m == "PATCH" for m, _ in calls)

        inspected = await sink.finalize(
            col,
            contract,
            expected_points=80_000,
            poll_interval_seconds=0.01,
            wait_timeout_seconds=1,
        )
        assert inspected.status == "green" and inspected.points_count == 80_000


async def test_retriever_implements_vector_search_verifies_and_pins_resolved_collection() -> None:
    contract = replace(PAPERS_VECTORS, dim=4)
    seen: list[tuple[str, dict[str, Any]]] = []
    alias_target = "papers-vec-v1-granite-r2-v1-centered-deadbeef1234"

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == "/aliases":
            return httpx.Response(
                200,
                json={
                    "result": {
                        "aliases": [
                            {"alias_name": "papers_vectors", "collection_name": alias_target}
                        ]
                    }
                },
            )
        if request.method == "GET" and request.url.path == f"/collections/{alias_target}":
            return httpx.Response(
                200,
                json={
                    "result": {"config": {"params": {"vectors": {"size": 4, "distance": "Dot"}}}}
                },
            )
        seen.append((request.url.path, json.loads(request.content)))
        return httpx.Response(
            200,
            json={"result": {"points": [{"id": 100, "score": 0.91}, {"id": 200, "score": 0.85}]}},
        )

    async with connect(_config(), contract=contract, transport=httpx.MockTransport(handler)) as qd:
        with pytest.raises(VectorRejected, match="does not match expected contract prefix"):
            await qd.retriever.verify_contract()

        mean = np.zeros(4, dtype=np.float32)
        centered = replace(
            contract, transform_mode="corpus_centered", corpus_mean_sha256=corpus_mean_digest(mean)
        )
        alias_target = collection_name(centered, generation_id="deadbeef1234")
        async with connect(
            _config(),
            contract=centered,
            corpus_mean=mean + 1,
            transport=httpx.MockTransport(handler),
        ) as wrong:
            with pytest.raises(VectorRejected, match="query corpus mean"):
                await wrong.retriever.search_similar(np.ones(4, dtype=np.float32), limit=1)
        assert not seen

        alias_target = "arbitrary_collection"
        with pytest.raises(VectorRejected, match="does not match expected contract prefix"):
            await qd.retriever.verify_contract()

        alias_target = collection_name(
            replace(contract, payload_schema_version=2), generation_id="deadbeef1234"
        )
        with pytest.raises(VectorRejected, match="expected contract prefix"):
            await qd.retriever.recommend([1], limit=1)
        alias_target = collection_name(contract, generation_id="deadbeef1234")
        assert await qd.retriever.verify_contract() == alias_target

        assert await qd.retriever.search_similar(np.zeros(4, dtype=np.float32), limit=5) == ()
        assert not seen

        flt = VectorFilter(
            year_min=2020,
            year_max=2025,
            citation_count_min=10,
            has_abstract=True,
            is_open_access=True,
            fields=("Computer Science",),
        )
        hits = await qd.retriever.search_similar(
            np.array([3.0, 4.0, 0.0, 0.0], dtype=np.float32),
            limit=2,
            filters=flt,
            score_threshold=0.5,
        )
        assert [(h.corpusid, h.score) for h in hits] == [(100, 0.91), (200, 0.85)]
        assert seen[0][0] == f"/collections/{alias_target}/points/query"
        assert seen[0][1]["score_threshold"] == 0.5
        assert seen[0][1]["params"] == {"quantization": {"rescore": True, "oversampling": 4.0}}
        assert seen[0][1]["filter"] == translate_filter(flt)

        recs = await qd.retriever.recommend([10, 10], [20], limit=2, filters=flt)
        assert len(recs) == 2
        assert seen[1][1]["params"] == seen[0][1]["params"]
        assert seen[1][1]["query"] == {"recommend": {"positive": [10], "negative": [20]}}
