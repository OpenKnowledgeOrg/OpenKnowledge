"""The wire side of ``paper_vectors``; ``tests/test_vector_load_e2e.py`` runs it in ClickHouse."""

import base64
import json
from pathlib import Path

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from openknowledge_adapters.clickhouse import ClickHouseConfig, connect
from openknowledge_adapters.clickhouse.paper_vectors import DIM
from openknowledge_core.embedding_runs.errors import ShardInvalid, VectorStoreInvalid
from openknowledge_core.ingestion.errors import TableAccessDenied

CONFIG = ClickHouseConfig.model_validate(
    {"url": "http://clickhouse:8123", "user": "u", "password": "p", "timeout_seconds": 5}
)


async def test_many_ids_are_fetched_in_chunks_that_fit_a_url() -> None:
    asked: list[list[int]] = []

    def answer(request: httpx.Request) -> httpx.Response:
        ids = [int(key) for key in request.url.params["param_ids"].strip("[]").split(",")]
        asked.append(ids)
        vector = base64.b64encode(bytes(DIM)).decode()
        rows = [json.dumps({"corpusid": key, "vector": vector, "scale": 0.5}) for key in ids]
        return httpx.Response(200, text="\n".join(rows))

    longest = [2**64 - 1 - row for row in range(4_500)]
    async with connect(CONFIG, transport=httpx.MockTransport(answer)) as clickhouse:
        rows = await clickhouse.paper_vectors("granite-r2-v1").fetch_int8_rows(longest)
        assert await clickhouse.paper_vectors("granite-r2-v1").fetch_int8_rows([]) == []
    assert [len(ids) for ids in asked] == [2_000, 2_000, 500]
    assert rows == [(key, bytes(DIM), 0.5) for key in longest]


@pytest.mark.parametrize("vector", ["AAAA", "not base64"])
async def test_a_vector_of_another_size_is_refused(vector: str) -> None:
    def answer(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=json.dumps({"corpusid": 7, "vector": vector, "scale": 1.0}))

    async with connect(CONFIG, transport=httpx.MockTransport(answer)) as clickhouse:
        with pytest.raises(VectorStoreInvalid, match="no 768-byte vector for corpus ID 7"):
            await clickhouse.paper_vectors("granite-r2-v1").fetch_int8_rows([7])


async def test_a_scale_that_is_nan_or_infinite_is_refused() -> None:
    def answer(_: httpx.Request) -> httpx.Response:
        vector = base64.b64encode(bytes(DIM)).decode()
        row = {"corpusid": 7, "vector": vector, "scale": None}  # as ClickHouse writes them
        return httpx.Response(200, text=json.dumps(row))

    async with connect(CONFIG, transport=httpx.MockTransport(answer)) as clickhouse:
        with pytest.raises(VectorStoreInvalid, match="no finite scale for corpus ID 7"):
            await clickhouse.paper_vectors("granite-r2-v1").fetch_int8_rows([7])


async def test_a_file_of_another_dimension_is_not_sent(tmp_path: Path) -> None:
    def answer(_: httpx.Request) -> httpx.Response:
        raise AssertionError("nothing may be sent")

    file = tmp_path / "rows.parquet"
    async with connect(CONFIG, transport=httpx.MockTransport(answer)) as clickhouse:
        table = clickhouse.paper_vectors("granite-r2-v1")
        short = pa.table({"vector_int8": pa.array([b"a" * 512], pa.binary(512))})  # pyright: ignore[reportUnknownMemberType]
        pq.write_table(short, file)  # pyright: ignore[reportUnknownMemberType]
        with pytest.raises(ShardInvalid, match=r"fixed_size_binary\[512\], not 768 bytes each"):
            await table.insert(file, 1)
        file.write_bytes(b"garbage")
        with pytest.raises(ShardInvalid, match="not a Parquet file of paper_vectors rows"):
            await table.insert(file, 1)


async def test_a_missing_grant_on_the_disks_is_named() -> None:
    def answer(_: httpx.Request) -> httpx.Response:
        return httpx.Response(403, headers={"X-ClickHouse-Exception-Code": "497"}, text="denied")

    async with connect(CONFIG, transport=httpx.MockTransport(answer)) as clickhouse:
        with pytest.raises(TableAccessDenied, match="grant SELECT ON system.disks"):
            await clickhouse.paper_vectors("granite-r2-v1").disk()
