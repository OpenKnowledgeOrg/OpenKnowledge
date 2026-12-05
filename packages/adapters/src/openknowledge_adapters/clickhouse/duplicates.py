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
from openknowledge_core.duplicates.models import ExportDataset, KeyRange

RANGE = "{key} >= {{start:UInt64}} AND {key} < {{stop:UInt64}}"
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


def export_sql(dataset: str) -> str:
    """The dataset's query, without a format, taking the range as ``start`` and ``stop``."""
    _, key, query = SOURCES[dataset]
    return query.format(range=RANGE.format(key=key))


class ExportLimits(BaseModel):
    """How hard one export query may press on the server."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    read_bytes_per_second: PositiveInt = 60_000_000
    direct_io: bool = False
    """Read past the page cache, so the scan does not evict the pages DevTool keeps hot."""
    max_seconds: PositiveInt = 3600
    """Per part, which the server enforces; the client's read timeout is set past it."""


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

    async def key_bounds(self, dataset: ExportDataset) -> tuple[int, int] | None:
        table, key, _ = SOURCES[dataset.name]
        # In key order, so each reads one granule at either end; deleted rows widen it harmlessly.
        bounds: list[int] = []
        for direction in ("ASC", "DESC"):
            rows = await self._client.rows(
                f"SELECT {key} AS key FROM {table} ORDER BY {key} {direction} LIMIT 1 "
                "SETTINGS max_threads = 1, priority = 10, max_execution_time = 300"
            )
            if not rows:
                return None
            bounds.append(int(rows[0]["key"]))
        return bounds[0], bounds[1]

    async def table_uuids(self) -> dict[str, UUID]:
        rows = await self._client.rows(
            "SELECT name, uuid FROM system.tables WHERE database = currentDatabase() "
            f"AND name IN ({', '.join(f"'{table}'" for table, _, _ in SOURCES.values())})"
        )
        return {row["name"]: UUID(row["uuid"]) for row in rows}

    async def export(self, dataset: ExportDataset, keys: KeyRange, file: Path) -> None:
        await self._client.download(
            f"{export_sql(dataset.name)} FORMAT Parquet",
            file,
            settings=self._settings,
            start=str(keys.start),
            stop=str(keys.stop),
        )
