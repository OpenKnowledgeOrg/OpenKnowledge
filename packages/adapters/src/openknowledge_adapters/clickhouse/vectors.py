"""ClickHouse vector metadata exporter and bounded range source."""

from __future__ import annotations

import base64
from collections.abc import AsyncGenerator
from contextlib import aclosing
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal

import pyarrow as pa
import pyarrow.parquet as pq

from openknowledge_adapters.clickhouse.client import ClickHouseClient
from openknowledge_adapters.clickhouse.export import (
    ClickHouseExportGuard,
    ExportLimits,
    export_settings,
)
from openknowledge_adapters.clickhouse.vector_indexed import applied_papers_release
from openknowledge_core.vectors.errors import VectorRejected
from openknowledge_core.vectors.models import VectorGenerationManifest, VectorRow

_RANGE = "corpusid BETWEEN {low:UInt64} AND {high:UInt64}"
_UNSHARED = (
    "NOT (source = 'openalex' AND corpusid IN "
    f"(SELECT corpusid FROM paper_xwalk WHERE {_RANGE} AND shared_work))"
)

BOUNDS_QUERY = (
    "SELECT min(corpusid) AS low, max(corpusid) AS high FROM paper_vectors WHERE run = {run:String}"
)

# Short, bounded metadata export to Parquet (used once per generation before Batch loads fp16).
METADATA_EXPORT_QUERY = f"""
SELECT
    corpusid,
    year,
    citationcount AS citation_count,
    isopenaccess AS is_open_access,
    is_deleted
FROM papers FINAL
WHERE {_RANGE} AND is_deleted = 0
ORDER BY corpusid
FORMAT Parquet
"""

METADATA_WITH_LIVE_ABSTRACT_EXPORT_QUERY = f"""
SELECT
    p.corpusid AS corpusid,
    p.year AS year,
    p.citationcount AS citation_count,
    p.isopenaccess AS is_open_access,
    p.is_deleted AS is_deleted,
    (b.corpusid IS NOT NULL) AS live_has_abstract
FROM (
    SELECT corpusid, year, citationcount, isopenaccess, is_deleted
    FROM papers FINAL
    WHERE {_RANGE} AND is_deleted = 0
) AS p
LEFT JOIN (
    SELECT corpusid FROM paper_abstract_best
    WHERE {_RANGE} AND {_UNSHARED}
) AS b ON b.corpusid = p.corpusid
ORDER BY p.corpusid
SETTINGS join_use_nulls = 1
FORMAT Parquet
"""

# Bounded fallback streaming query joining range-limited paper_vectors with narrow live papers.
BASE_STREAM_QUERY = f"""
SELECT
    v.corpusid AS corpusid,
    v.text_source AS text_source,
    base64Encode(v.vector_int8) AS vector_b64,
    v.scale AS scale,
    p.year AS year,
    p.citationcount AS citation_count,
    p.isopenaccess AS is_open_access,
    p.is_deleted AS is_deleted,
    (p.corpusid IS NOT NULL) AS paper_present
FROM (
    SELECT corpusid, text_source, vector_int8, scale
    FROM paper_vectors
    WHERE run = {{run:String}} AND {_RANGE}
    ORDER BY corpusid, loaded_at DESC, source_generation DESC
    LIMIT 1 BY corpusid
) AS v
INNER JOIN (
    SELECT corpusid, year, citationcount, isopenaccess, is_deleted
    FROM papers FINAL
    WHERE {_RANGE} AND is_deleted = 0
) AS p ON p.corpusid = v.corpusid
SETTINGS join_use_nulls = 1
"""


class ClickHouseVectorSource:
    """Bounded ClickHouse metadata exporter and optional streaming vector source."""

    def __init__(
        self,
        client: ClickHouseClient,
        limits: ExportLimits | None = None,
        *,
        wire_format: Literal["json_each_row"] = "json_each_row",
    ) -> None:
        self._client = client
        self._limits = limits or ExportLimits()
        self._wire_format = wire_format

    async def bounds(self, run: str) -> tuple[int, int]:
        rows = await self._client.rows(BOUNDS_QUERY, run=run)
        if not rows or rows[0]["low"] is None or rows[0]["high"] is None:
            raise VectorRejected(f"paper_vectors holds no rows for run {run!r}")
        return int(rows[0]["low"]), int(rows[0]["high"])

    async def export_metadata(
        self,
        *,
        low: int,
        high: int,
        file: Path,
        include_live_abstract: bool = False,
        expected: VectorGenerationManifest | None = None,
    ) -> None:
        """Stream bounded paper payload metadata directly from ClickHouse to a Parquet file."""
        query = (
            METADATA_WITH_LIVE_ABSTRACT_EXPORT_QUERY
            if include_live_abstract
            else METADATA_EXPORT_QUERY
        )
        tables = (
            ("papers", "paper_abstract_best", "paper_xwalk")
            if include_live_abstract
            else ("papers",)
        )
        guard = ClickHouseExportGuard(self._client, tables, what="vector metadata")
        if include_live_abstract and await guard.pending_deltas():
            raise VectorRejected("unfinished OpenAlex update before vector metadata export")
        before = await guard.live_tables()
        if set(before) != set(tables):
            raise VectorRejected("missing live tables for vector metadata export")
        papers = before["papers"]
        release = await applied_papers_release(self._client, papers.uuid)
        if release is None or (
            expected is not None
            and (
                papers.uuid != expected.papers_uuid
                or papers.block != expected.papers_block
                or release != expected.papers_release
            )
        ):
            raise VectorRejected("papers snapshot differs from planned metadata source")
        with TemporaryDirectory(dir=file.parent) as tmp:
            raw = Path(tmp) / "download.parquet"
            await self._client.download(
                query,
                raw,
                settings=export_settings(self._limits),
                read_seconds=float(self._limits.client_seconds),
                low=str(low),
                high=str(high),
            )
            if (
                await guard.live_tables() != before
                or await applied_papers_release(self._client, papers.uuid) != release
            ):
                raise VectorRejected("source tables changed during vector metadata export")
            if include_live_abstract and await guard.pending_deltas():
                raise VectorRejected("unfinished OpenAlex update during vector metadata export")
            stamped = Path(tmp) / "metadata.parquet"
            try:
                table = pq.ParquetFile(raw).read()
                tags = {
                    **(table.schema.metadata or {}),
                    b"papers_uuid": str(papers.uuid).encode(),
                    b"papers_release": release.encode(),
                    b"papers_block": str(papers.block).encode(),
                    b"low": str(low).encode(),
                    b"high": str(high).encode(),
                }
                pq.write_table(table.replace_schema_metadata(tags), stamped, compression="zstd")  # pyright: ignore[reportUnknownMemberType]
            except (OSError, ValueError, pa.ArrowException) as exc:
                raise VectorRejected(f"invalid metadata export: {exc}") from None
            stamped.replace(file)

    async def base(self, run: str, low: int, high: int) -> AsyncGenerator[VectorRow]:
        return self._stream_rows(run, low, high)

    async def _stream_rows(self, run: str, low: int, high: int) -> AsyncGenerator[VectorRow]:
        if low > high:
            return
        stream = self._client.stream(BASE_STREAM_QUERY, run=run, low=str(low), high=str(high))
        async with aclosing(stream):
            async for row in stream:
                yield _parse_stream_row(row)


def _parse_stream_row(row: dict[str, Any]) -> VectorRow:
    raw_b64 = row.get("vector_b64")
    vector_bytes: bytes | None = None
    if isinstance(raw_b64, str) and raw_b64:
        try:
            vector_bytes = base64.b64decode(raw_b64, validate=True)
        except ValueError as exc:
            raise VectorRejected(
                f"corpusid {row.get('corpusid')}: invalid base64 vector: {exc}"
            ) from None
    scale_raw = row.get("scale")
    scale = float(scale_raw) if isinstance(scale_raw, int | float) else None
    return VectorRow(
        corpusid=int(row["corpusid"]),
        is_deleted=bool(row.get("is_deleted", False)),
        paper_present=bool(row.get("paper_present", True)),
        year=int(row["year"]) if row.get("year") is not None else None,
        citation_count=int(row.get("citation_count") or 0),
        is_open_access=bool(row.get("is_open_access", False)),
        text_source=str(row["text_source"]) if row.get("text_source") is not None else None,
        vector_int8=vector_bytes,
        scale=scale,
    )
