"""The live rows duplicate detection reads, streamed from ClickHouse as Parquet files.

Each part is one query over a key range, so it reads only the granules of that range and the
whole export scans each table once. The settings keep it to one thread under a read bandwidth
cap, since the server keeps serving DevTool meanwhile. Its ``priority`` only takes effect once
the DevTool and reader profiles set a nonzero priority themselves: the server never makes a
query wait for one of priority 0, which those profiles still have.
"""

from __future__ import annotations

from pathlib import Path
from uuid import UUID

from pydantic import BaseModel, ConfigDict, PositiveInt

from openknowledge_adapters.clickhouse.client import ClickHouseClient
from openknowledge_adapters.clickhouse.read_tables import DELTA, KEPT_DELTA
from openknowledge_contracts.datasets import ReleaseId
from openknowledge_core.duplicates.models import ExportDataset, KeyRange, LiveTable
from openknowledge_core.ingestion.errors import TableAccessDenied

# The stop is exclusive, so it may be one past the largest UInt64 key.
RANGE = "{key} >= {{start:UInt64}} AND {key} < {{stop:UInt128}}"
# Per dataset: the table, its first sort key and the query, whose rows are each paper or work
# as of now. Enums go out as text, since Parquet has no enum and DuckDB reads bytes as a BLOB.
SOURCES: dict[str, tuple[str, str, str]] = {
    "papers": (
        "papers",
        "corpusid",
        "SELECT corpusid, title, authors, authors_is_null, year, publicationdate, venue, "
        "publicationvenueid, journal, journal_is_null, externalids, publicationtypes, "
        "publicationtypes_is_null, citationcount, referencecount, influentialcitationcount, "
        "source_release FROM papers FINAL WHERE {range} AND is_deleted = 0",
    ),
    "xwalk": (
        "paper_xwalk",
        "corpusid",
        "SELECT corpusid, work_id, toString(match_key) AS match_key, rank, shared_work "
        "FROM paper_xwalk WHERE {range} AND chosen",
    ),
    # Papers with a non-empty abstract, and whose it is: their own (s2) or their work's.
    "abstracts": (
        "paper_abstract_best",
        "corpusid",
        "SELECT corpusid, toString(source) AS source FROM paper_abstract_best "
        "WHERE {range} AND notEmpty(abstract)",
    ),
    "openalex_works": (
        "openalex_works",
        "work_id",
        "SELECT work_id, type, language, is_retracted, is_paratext FROM openalex_works FINAL "
        "WHERE {range} AND is_deleted = 0 AND NOT removed",
    ),
}


# The small queries around the parts; the client's short timeout backs this limit.
SMALL = "SETTINGS max_threads = 1, priority = 10, max_execution_time = 60"


def export_sql(dataset: str) -> str:
    """The dataset's query, without a format, taking the range as ``start`` and ``stop``."""
    _, key, query = SOURCES[dataset]
    return query.format(range=RANGE.format(key=key))


def bound_sql(dataset: str, direction: str) -> str:
    """The dataset's first key in ``direction``, read in key order from one granule.

    Deleted rows widen the bounds harmlessly.
    """
    table, key, _ = SOURCES[dataset]
    return f"SELECT {key} AS key FROM {table} ORDER BY {key} {direction} LIMIT 1 {SMALL}"


_EXPORTED_TABLES = ", ".join(sorted({f"'{table}'" for table, _, _ in SOURCES.values()}))

# A merge keeps the highest block number and data version of the parts it joins; an insert
# takes a new block number, and a mutation, a lightweight delete too, a new data version.
LIVE_TABLES_SQL = (
    "SELECT t.name AS name, toString(t.uuid) AS uuid, p.block AS block FROM system.tables AS t "
    "LEFT JOIN (SELECT table, max(greatest(max_block_number, toInt64(data_version))) AS block "
    "FROM system.parts WHERE database = currentDatabase() AND active GROUP BY table) AS p "
    "ON p.table = t.name WHERE t.database = currentDatabase() "
    f"AND t.name IN ({_EXPORTED_TABLES}) "
    f"{SMALL}"
)
# Statements of any user that are not reads: a load's inserts, deletes, swaps and drops.
# ClickHouse 26.8 requires an explicit GRANT SELECT ON system.processes even for own queries.
RUNNING_WRITES_SQL = (
    "SELECT query_id FROM system.processes WHERE current_database = currentDatabase() "
    "AND query_kind NOT IN ('Select', 'Show', 'Describe', 'Exists', 'Explain') "
    f"ORDER BY query_id {SMALL}"
)
# Background mutations (including abandoned lightweight deletes) rewrite parts one at a time,
# so max(data_version) stops changing after the first part finishes.
# Requires GRANT SELECT ON system.mutations.
UNFINISHED_MUTATIONS_SQL = (
    "SELECT concat('mutation:', table, ':', mutation_id) AS query_id FROM system.mutations "
    f"WHERE database = currentDatabase() AND NOT is_done AND table IN ({_EXPORTED_TABLES}) "
    f"ORDER BY query_id {SMALL}"
)
# Reads only the 2-byte source_release column across all papers rows (including deletion
# tombstones) while ClickHouse excludes lightweight-deleted rows automatically.
NEWEST_PAPERS_SQL = (
    f"SELECT toString(max(source_release)) AS release FROM papers HAVING count() > 0 {SMALL}"
)
# An in-place update of a kept-delta group (openalex) deletes delta keys from paper_xwalk and
# paper_abstract_best before recording a new release; a failed run leaves the delta table behind.
_KEPT_DELTAS = ", ".join(sorted(f"'{DELTA[group]}'" for group in KEPT_DELTA))
PENDING_DELTAS_SQL = (
    "SELECT name FROM system.tables WHERE database = currentDatabase() "
    f"AND name IN ({_KEPT_DELTAS}) ORDER BY name {SMALL}"
)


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
        # Waits for running queries of a lower nonzero value; DevTool's are still 0, see above.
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


class ClickHouseDuplicateInputs:
    def __init__(self, client: ClickHouseClient, limits: ExportLimits) -> None:
        self._client = client
        self._settings = export_settings(limits)
        self._read_seconds = limits.client_seconds

    async def key_bounds(self, dataset: ExportDataset) -> tuple[int, int] | None:
        bounds: list[int] = []
        for direction in ("ASC", "DESC"):
            rows = await self._client.rows(bound_sql(dataset.name, direction))
            if not rows:
                return None
            bounds.append(int(rows[0]["key"]))
        return bounds[0], bounds[1]

    async def live_tables(self) -> dict[str, LiveTable]:
        rows = await self._client.rows(LIVE_TABLES_SQL)
        return {row["name"]: LiveTable(UUID(row["uuid"]), int(row["block"])) for row in rows}

    async def running_writes(self) -> list[str]:
        try:
            processes = await self._client.rows(RUNNING_WRITES_SQL)
        except TableAccessDenied:
            raise TableAccessDenied(
                "the duplicates export checks running writes; grant SELECT ON system.processes"
            ) from None
        try:
            mutations = await self._client.rows(UNFINISHED_MUTATIONS_SQL)
        except TableAccessDenied:
            raise TableAccessDenied(
                "the duplicates export checks unfinished mutations; "
                "grant SELECT ON system.mutations"
            ) from None
        return [row["query_id"] for row in (*processes, *mutations)]

    async def newest_papers_release(self) -> ReleaseId | None:
        rows = await self._client.rows(NEWEST_PAPERS_SQL)
        return rows[0]["release"] if rows else None

    async def pending_deltas(self) -> list[str]:
        rows = await self._client.rows(PENDING_DELTAS_SQL)
        return [row["name"] for row in rows]

    async def export(self, dataset: ExportDataset, keys: KeyRange, file: Path) -> None:
        await self._client.download(
            f"{export_sql(dataset.name)} FORMAT Parquet",
            file,
            settings=self._settings,
            read_seconds=self._read_seconds,
            start=str(keys.start),
            stop=str(keys.stop),
        )
