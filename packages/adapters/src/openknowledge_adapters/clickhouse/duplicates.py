"""The live rows duplicate detection reads, streamed from ClickHouse as Parquet files.

Each part is one query over a key range, so it reads only the granules of that range and the
whole export scans each table once. Limits and checks are shared with other exports
(``clickhouse.export``).
"""

from __future__ import annotations

from pathlib import Path

from openknowledge_adapters.clickhouse.client import ClickHouseClient
from openknowledge_adapters.clickhouse.export import (
    NEWEST_PAPERS_SQL,
    PENDING_DELTAS_SQL,
    RANGE,
    RUNNING_WRITES_SQL,
    SMALL,
    ClickHouseExportGuard,
    ExportLimits,
    export_settings,
    live_tables_sql,
    unfinished_mutations_sql,
)
from openknowledge_core.duplicates.models import ExportDataset, KeyRange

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


def bound_sql(dataset: str, direction: str) -> str:
    """The dataset's first key in ``direction``, read in key order from one granule.

    Deleted rows widen the bounds harmlessly.
    """
    table, key, _ = SOURCES[dataset]
    return f"SELECT {key} AS key FROM {table} ORDER BY {key} {direction} LIMIT 1 {SMALL}"


_EXPORTED = {table for table, _, _ in SOURCES.values()}
LIVE_TABLES_SQL = live_tables_sql(_EXPORTED)
UNFINISHED_MUTATIONS_SQL = unfinished_mutations_sql(_EXPORTED)

__all__ = [
    "LIVE_TABLES_SQL",
    "NEWEST_PAPERS_SQL",
    "PENDING_DELTAS_SQL",
    "RUNNING_WRITES_SQL",
    "UNFINISHED_MUTATIONS_SQL",
    "ExportLimits",
    "export_settings",
]


class ClickHouseDuplicateInputs(ClickHouseExportGuard):
    def __init__(self, client: ClickHouseClient, limits: ExportLimits) -> None:
        super().__init__(client, _EXPORTED, what="the duplicates export")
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

    async def export(self, dataset: ExportDataset, keys: KeyRange, file: Path) -> None:
        await self._client.download(
            f"{export_sql(dataset.name)} FORMAT Parquet",
            file,
            settings=self._settings,
            read_seconds=self._read_seconds,
            start=str(keys.start),
            stop=str(keys.stop),
        )
