"""What every ClickHouse-to-GCS export shares: its query limits and its checks against loads.

Each part is one query over a key range, so it reads only the granules of that range. The
settings keep it to one thread under a read bandwidth cap, since the server keeps serving
DevTool meanwhile, and ``priority`` lets DevTool and reader queries go first.
"""

from __future__ import annotations

from collections.abc import Iterable
from uuid import UUID

from pydantic import BaseModel, ConfigDict, PositiveInt

from openknowledge_adapters.clickhouse.client import ClickHouseClient
from openknowledge_adapters.clickhouse.read_tables import DELTA, KEPT_DELTA
from openknowledge_contracts.datasets import ReleaseId
from openknowledge_core.ingestion.errors import TableAccessDenied
from openknowledge_core.ingestion.models import LiveTable

# The stop is exclusive, so it may be one past the largest UInt64 key.
RANGE = "{key} >= {{start:UInt64}} AND {key} < {{stop:UInt128}}"
# The small queries around the parts; the client's short timeout backs this limit.
SMALL = "SETTINGS max_threads = 1, priority = 10, max_execution_time = 60"


class ExportLimits(BaseModel):
    """How hard one export query may press on the server."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    read_bytes_per_second: PositiveInt = 60_000_000
    direct_io: bool = False
    """Read past the page cache, so the scan does not evict the pages DevTool keeps hot."""
    max_seconds: PositiveInt = 3600
    """Per part, which the server enforces; the client's read timeout is set past it."""

    @property
    def client_seconds(self) -> int:
        """A part may send nothing for minutes, so the client gives up only well past the server."""
        return self.max_seconds + 600


def export_settings(limits: ExportLimits) -> dict[str, str]:
    settings = {
        "readonly": "2",
        "max_threads": "1",
        "max_final_threads": "1",
        # Waits for running queries of a lower nonzero value, such as DevTool's and reader's 1.
        "priority": "10",
        "max_local_read_bandwidth": str(limits.read_bytes_per_second),
        "max_memory_usage": "4000000000",
        "max_execution_time": str(limits.max_seconds),
        "cancel_http_readonly_queries_on_client_close": "1",
        "output_format_parquet_compression_method": "zstd",
        "output_format_parquet_parallel_encoding": "0",
        "output_format_parquet_string_as_string": "1",
    }
    if limits.direct_io:
        settings["min_bytes_to_use_direct_io"] = "1"
    return settings


def _names(tables: Iterable[str]) -> str:
    return ", ".join(sorted({f"'{table}'" for table in tables}))


def live_tables_sql(tables: Iterable[str]) -> str:
    """Each table's UUID and highest block: a merge keeps them, an insert or a mutation not.

    A merge keeps the highest block number and data version of the parts it joins; an insert
    takes a new block number, and a mutation, a lightweight delete too, a new data version.
    """
    return (
        "SELECT t.name AS name, toString(t.uuid) AS uuid, p.block AS block "
        "FROM system.tables AS t "
        "LEFT JOIN (SELECT table, max(greatest(max_block_number, toInt64(data_version))) AS block "
        "FROM system.parts WHERE database = currentDatabase() AND active GROUP BY table) AS p "
        "ON p.table = t.name WHERE t.database = currentDatabase() "
        f"AND t.name IN ({_names(tables)}) "
        f"{SMALL}"
    )


# Statements of any user that are not reads: a load's inserts, deletes, swaps and drops.
# ClickHouse 26.8 requires an explicit GRANT SELECT ON system.processes even for own queries.
RUNNING_WRITES_SQL = (
    "SELECT query_id FROM system.processes WHERE current_database = currentDatabase() "
    "AND query_kind NOT IN ('Select', 'Show', 'Describe', 'Exists', 'Explain') "
    f"ORDER BY query_id {SMALL}"
)


def unfinished_mutations_sql(tables: Iterable[str]) -> str:
    """Unfinished mutations on ``tables``; needs ``GRANT SELECT ON system.mutations``.

    Background mutations, abandoned lightweight deletes too, rewrite parts one at a time, so
    the highest data version stops changing after the first part finishes.
    """
    return (
        "SELECT concat('mutation:', table, ':', mutation_id) AS query_id FROM system.mutations "
        f"WHERE database = currentDatabase() AND NOT is_done AND table IN ({_names(tables)}) "
        f"ORDER BY query_id {SMALL}"
    )


# Reads only the 2-byte source_release column across all papers rows (including deletion
# tombstones) while ClickHouse excludes lightweight-deleted rows automatically.
NEWEST_PAPERS_SQL = (
    f"SELECT toString(max(source_release)) AS release FROM papers HAVING count() > 0 {SMALL}"
)
# An in-place update of a kept-delta group (openalex) deletes delta keys from paper_xwalk and
# paper_abstract_best before recording a new release; a failed run leaves the delta table behind.
PENDING_DELTAS_SQL = (
    "SELECT name FROM system.tables WHERE database = currentDatabase() "
    f"AND name IN ({_names(DELTA[group] for group in KEPT_DELTA)}) ORDER BY name {SMALL}"
)


class ClickHouseExportGuard:
    """The checks an export of ``tables`` runs at its start and end, for ``what``."""

    def __init__(self, client: ClickHouseClient, tables: Iterable[str], *, what: str) -> None:
        self._client = client
        self._tables = tuple(sorted(set(tables)))
        self._what = what

    async def live_tables(self) -> dict[str, LiveTable]:
        rows = await self._client.rows(live_tables_sql(self._tables))
        return {row["name"]: LiveTable(UUID(row["uuid"]), int(row["block"])) for row in rows}

    async def running_writes(self) -> list[str]:
        try:
            processes = await self._client.rows(RUNNING_WRITES_SQL)
        except TableAccessDenied:
            raise TableAccessDenied(
                f"{self._what} checks running writes; grant SELECT ON system.processes"
            ) from None
        try:
            mutations = await self._client.rows(unfinished_mutations_sql(self._tables))
        except TableAccessDenied:
            raise TableAccessDenied(
                f"{self._what} checks unfinished mutations; grant SELECT ON system.mutations"
            ) from None
        return [row["query_id"] for row in (*processes, *mutations)]

    async def newest_papers_release(self) -> ReleaseId | None:
        rows = await self._client.rows(NEWEST_PAPERS_SQL)
        return rows[0]["release"] if rows else None

    async def pending_deltas(self) -> list[str]:
        rows = await self._client.rows(PENDING_DELTAS_SQL)
        return [row["name"] for row in rows]
