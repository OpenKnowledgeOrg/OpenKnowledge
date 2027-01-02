"""ClickHouse over HTTP, the only package that sends SQL."""

from __future__ import annotations

import socket
from collections.abc import AsyncGenerator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from functools import partial
from typing import NamedTuple

import httpx

from openknowledge_adapters.clickhouse.client import ClickHouseClient
from openknowledge_adapters.clickhouse.config import ClickHouseConfig
from openknowledge_adapters.clickhouse.duplicates import ClickHouseDuplicateInputs
from openknowledge_adapters.clickhouse.duplicates_publish import ClickHouseDuplicatePublisher
from openknowledge_adapters.clickhouse.embedding_inputs import ClickHouseEmbeddingInputs
from openknowledge_adapters.clickhouse.embedding_locations import EmbeddingLocations
from openknowledge_adapters.clickhouse.export import ExportLimits
from openknowledge_adapters.clickhouse.indexed import ClickHouseIndexed
from openknowledge_adapters.clickhouse.paper_vectors import ClickHousePaperVectors
from openknowledge_adapters.clickhouse.read_tables import ClickHouseReadTables
from openknowledge_adapters.clickhouse.s2orc_contexts import ClickHouseS2orcContexts
from openknowledge_adapters.clickhouse.search import ClickHouseSearchSource
from openknowledge_adapters.clickhouse.tables import ClickHouseAppliedReleases, ClickHouseTables
from openknowledge_adapters.clickhouse.telemetry import ClickHouseLoadTelemetry
from openknowledge_adapters.clickhouse.vector_indexed import ClickHouseVectorIndexed
from openknowledge_adapters.clickhouse.vectors import ClickHouseVectorSource


def keepalive_options() -> list[tuple[int, int, int]]:
    """Probe idle inserts before GCP drops their connection, using this platform's options."""
    options = [(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)]
    idle = getattr(socket, "TCP_KEEPIDLE", None)
    if idle is None:
        idle = getattr(socket, "TCP_KEEPALIVE", None)
    if idle is not None:
        options.append((socket.IPPROTO_TCP, idle, 60))
    interval = getattr(socket, "TCP_KEEPINTVL", None)
    if interval is not None:
        options.append((socket.IPPROTO_TCP, interval, 30))
    return options


class ClickHouse(NamedTuple):
    read_tables: ClickHouseReadTables
    tables: ClickHouseTables
    applied: ClickHouseAppliedReleases
    telemetry: ClickHouseLoadTelemetry
    search: ClickHouseSearchSource
    indexed: ClickHouseIndexed
    locations: EmbeddingLocations
    duplicate_inputs: ClickHouseDuplicateInputs
    duplicate_publisher: ClickHouseDuplicatePublisher
    embedding_inputs: ClickHouseEmbeddingInputs
    paper_vectors: Callable[[str], ClickHousePaperVectors]
    """The vectors of one embedding run, by its name."""
    s2orc_contexts: ClickHouseS2orcContexts
    vectors: ClickHouseVectorSource
    vector_indexed: ClickHouseVectorIndexed


@asynccontextmanager
async def connect(
    config: ClickHouseConfig,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
    read_table_stage: Callable[[str], AbstractAsyncContextManager[None]] | None = None,
    read_tables_max_delta_share: float = 0.1,
    read_tables_max_delta_keys: int = 100_000_000,
    read_tables_memory_share: float | None = None,
    export_limits: ExportLimits | None = None,
) -> AsyncGenerator[ClickHouse, None]:
    http = httpx.AsyncClient(
        base_url=str(config.url),
        headers={
            "X-ClickHouse-User": config.user,
            "X-ClickHouse-Key": config.password.get_secret_value(),
        },
        timeout=httpx.Timeout(config.timeout_seconds, connect=10.0),
        follow_redirects=False,
        transport=transport or httpx.AsyncHTTPTransport(socket_options=keepalive_options()),
    )
    async with http:
        client = ClickHouseClient(http, database=config.database)
        tables = ClickHouseTables(client, raw_bucket=config.raw_bucket)
        applied = ClickHouseAppliedReleases(client)
        yield ClickHouse(
            read_tables=ClickHouseReadTables(
                client,
                tables,
                applied,
                read_table_stage,
                read_tables_max_delta_share,
                read_tables_max_delta_keys,
                read_tables_memory_share,
            ),
            tables=tables,
            applied=applied,
            telemetry=ClickHouseLoadTelemetry(client),
            search=ClickHouseSearchSource(client),
            indexed=ClickHouseIndexed(client),
            locations=EmbeddingLocations(client),
            duplicate_inputs=ClickHouseDuplicateInputs(client, export_limits or ExportLimits()),
            duplicate_publisher=ClickHouseDuplicatePublisher(client),
            embedding_inputs=ClickHouseEmbeddingInputs(client, export_limits or ExportLimits()),
            paper_vectors=partial(ClickHousePaperVectors, client),
            s2orc_contexts=ClickHouseS2orcContexts(client),
            vectors=ClickHouseVectorSource(client, export_limits or ExportLimits()),
            vector_indexed=ClickHouseVectorIndexed(client),
        )


__all__ = [
    "ClickHouse",
    "ClickHouseAppliedReleases",
    "ClickHouseConfig",
    "ClickHouseDuplicateInputs",
    "ClickHouseDuplicatePublisher",
    "ClickHouseEmbeddingInputs",
    "ClickHousePaperVectors",
    "ClickHouseSearchSource",
    "ClickHouseTables",
    "ClickHouseVectorIndexed",
    "ClickHouseVectorSource",
    "ExportLimits",
    "connect",
]
