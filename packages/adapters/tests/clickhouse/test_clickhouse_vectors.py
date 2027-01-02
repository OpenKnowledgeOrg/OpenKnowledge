"""Tests for ClickHouse vector metadata export, range source, and vector_indexed receipts."""

from __future__ import annotations

import base64
import json
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from uuid import UUID

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from pydantic import HttpUrl, SecretStr

from openknowledge_adapters.clickhouse import ClickHouseConfig, connect
from openknowledge_core.vectors import VectorGenerationPass, VectorIndexed, VectorRejected


def _config() -> ClickHouseConfig:
    return ClickHouseConfig(
        url=HttpUrl("http://127.0.0.1:8123"),
        user="openknowledge",
        password=SecretStr("pw"),
        timeout_seconds=10.0,
    )


async def test_clickhouse_vector_source_bounds_export_and_stream(tmp_path: Path) -> None:
    queries: list[str] = []
    uuids = iter((1, 1, 1, 2))
    vec_b64 = base64.b64encode(bytes([1, 2, 3, 4])).decode("ascii")

    def handler(request: httpx.Request) -> httpx.Response:
        sql = request.url.params.get("query") or request.content.decode()
        queries.append(sql)
        if "min(corpusid)" in sql:
            return httpx.Response(200, text=json.dumps({"low": 10, "high": 999}) + "\n")
        if "FORMAT Parquet" in sql:
            raw = BytesIO()
            pq.write_table(pa.table({"corpusid": [42]}), raw)  # pyright: ignore[reportUnknownMemberType]
            return httpx.Response(200, content=raw.getvalue())
        if "FROM applied a INNER JOIN system.tables" in sql:
            return httpx.Response(
                200, json={"release": "2026-12-08", "target_uuid": str(UUID(int=1))}
            )
        if "system.tables" in sql:
            return httpx.Response(
                200, json={"name": "papers", "uuid": str(UUID(int=next(uuids))), "block": 1}
            )
        row = {
            "corpusid": 42,
            "text_source": "s2_abstract",
            "vector_b64": vec_b64,
            "scale": 0.5,
            "year": 2024,
            "citation_count": 7,
            "is_open_access": True,
            "is_deleted": False,
            "paper_present": True,
        }
        return httpx.Response(200, text=json.dumps(row) + "\n")

    async with connect(_config(), transport=httpx.MockTransport(handler)) as ch:
        assert await ch.vectors.bounds("granite-r2-v1") == (10, 999)

        out = tmp_path / "meta.parquet"
        await ch.vectors.export_metadata(low=0, high=99999, file=out)
        assert (pq.ParquetFile(out).schema_arrow.metadata or {})[b"papers_uuid"] == str(
            UUID(int=1)
        ).encode()
        tags = pq.ParquetFile(out).schema_arrow.metadata or {}
        assert tags[b"papers_release"] == b"2026-12-08" and tags[b"papers_block"] == b"1"
        with pytest.raises(VectorRejected, match="changed"):
            await ch.vectors.export_metadata(low=0, high=99999, file=out)

        rows = [row async for row in await ch.vectors.base("granite-r2-v1", 0, 100)]
        assert len(rows) == 1
        assert rows[0].corpusid == 42
        assert rows[0].vector_int8 == bytes([1, 2, 3, 4])
        assert rows[0].resolved_has_abstract("embedding_text_source") is True


async def test_live_abstract_export_rejects_unfinished_update(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        sql = request.url.params.get("query") or request.content.decode()
        assert "SELECT name FROM system.tables" in sql
        return httpx.Response(200, json={"name": "openalex_delta"})

    async with connect(_config(), transport=httpx.MockTransport(handler)) as ch:
        with pytest.raises(VectorRejected, match="unfinished OpenAlex update"):
            await ch.vectors.export_metadata(
                low=0, high=100, file=tmp_path / "meta.parquet", include_live_abstract=True
            )


async def test_clickhouse_vector_indexed_uses_vector_indexed_table_only() -> None:
    queries: list[str] = []
    papers_uuid = UUID(int=77)
    newest = "2026-12-08"
    recorded_rows: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sql = request.url.params.get("query") or request.content.decode()
        queries.append(sql)
        if "FROM applied a INNER JOIN system.tables" in sql:
            return httpx.Response(
                200,
                text=json.dumps({"release": "2026-12-08", "target_uuid": str(papers_uuid)}) + "\n",
            )
        if "system.tables" in sql:
            return httpx.Response(
                200, json={"name": "papers", "uuid": str(papers_uuid), "block": 1}
            )
        if "max(source_release)" in sql:
            return httpx.Response(200, json={"release": newest})
        if "FROM paper_vectors FINAL" in sql:
            return httpx.Response(
                200,
                text="\n".join(
                    [
                        json.dumps({"shard": 0, "generation": 11, "papers": 500}),
                        json.dumps({"shard": 1, "generation": 22, "papers": 450}),
                    ]
                )
                + "\n",
            )
        if "INSERT INTO vector_indexed" in sql:
            recorded_rows.append(json.loads(request.content.decode()))
            return httpx.Response(200, text="")
        if "FROM vector_indexed" in sql:
            return httpx.Response(
                200,
                text="\n".join(json.dumps(r) for r in recorded_rows) + "\n",
            )
        raise AssertionError(f"unexpected SQL: {sql}")

    async with connect(_config(), transport=httpx.MockTransport(handler)) as ch:
        state = await ch.vector_indexed.state("granite-r2-v1")
        assert state.papers_uuid == papers_uuid
        newest = "2026-12-15"
        with pytest.raises(VectorRejected, match="applied release"):
            await ch.vector_indexed.state("granite-r2-v1")
        assert state.vector_manifest == {0: {11: 500}, 1: {22: 450}}

        plan = VectorGenerationPass(
            generation_id="gen123456789",
            collection="papers-vec-v1-granite-r2-v1-raw-gen123456789",
            semantic_fingerprint="a" * 12,
            physical_fingerprint="b" * 12,
            papers_uuid=papers_uuid,
            papers_release="2026-12-08",
            papers_block=1,
            vector_manifest_sha256="c" * 64,
            expected_vectors=950,
            parts=2,
        )
        receipt = VectorIndexed(
            plan=plan,
            kind="started",
            manifest=state.vector_manifest,
            recorded_at=datetime.now(UTC),
        )
        await ch.vector_indexed.record(receipt)
        loaded = await ch.vector_indexed.receipts()
        assert len(loaded) == 1
        assert loaded[0].plan == plan
        assert loaded[0].manifest == {0: {11: 500}, 1: {22: 450}}
        # Never touches search's indexed table.
        assert all("FROM indexed" not in q and "INTO indexed" not in q for q in queries)
