"""The text of embedding runs, read from ClickHouse shard by shard as the search index reads it.

Titles come from live papers; abstracts from ``paper_abstract_best``, without the OpenAlex
abstract of a work several papers chose, as ``clickhouse.search`` leaves it out. Each shard is
one range of corpus IDs, which both tables are sorted by, so a shard reads only its granules.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from openknowledge_adapters.clickhouse.client import ClickHouseClient
from openknowledge_adapters.clickhouse.export import (
    ClickHouseExportGuard,
    ExportLimits,
    export_settings,
)

TABLES = ("papers", "paper_abstract_best", "paper_xwalk")
_RANGE = "corpusid >= {start:UInt64} AND corpusid < {stop:UInt128}"
# A work several papers chose is likely some of theirs only, so its abstract stays out.
_UNSHARED = (
    "NOT (source = 'openalex' AND corpusid IN "
    f"(SELECT corpusid FROM paper_xwalk WHERE {_RANGE} AND shared_work))"
)
# Nulls where a paper has no abstract, whatever the server's join default.
INPUT_SQL = f"""SELECT p.corpusid AS corpusid, p.title AS title, b.abstract AS abstract,
    b.abstract_source AS abstract_source
FROM (SELECT corpusid, title FROM papers FINAL WHERE {_RANGE} AND is_deleted = 0) AS p
LEFT JOIN (
    SELECT corpusid, abstract, toString(source) AS abstract_source FROM paper_abstract_best
    WHERE {_RANGE} AND {_UNSHARED}
) AS b ON b.corpusid = p.corpusid
ORDER BY corpusid
SETTINGS join_use_nulls = 1"""
# Live papers per shard, from the key and tombstone columns only.
SHARD_PAPERS_SQL = """SELECT intDiv(corpusid, {width:UInt64}) AS shard, count() AS papers,
    max(corpusid) AS highest
FROM papers FINAL WHERE is_deleted = 0
GROUP BY shard ORDER BY shard"""


class ClickHouseEmbeddingInputs(ClickHouseExportGuard):
    def __init__(self, client: ClickHouseClient, limits: ExportLimits) -> None:
        super().__init__(client, TABLES, what="the embedding input export")
        self._client = client
        self._settings = export_settings(limits)
        self._read_seconds = limits.client_seconds

    async def input_query(self) -> str:
        return INPUT_SQL

    async def export_inputs(self, start: int, stop: int, file: Path) -> None:
        await self._client.download(
            f"{INPUT_SQL} FORMAT Parquet",
            file,
            settings=self._settings,
            read_seconds=self._read_seconds,
            start=str(start),
            stop=str(stop),
        )

    async def shard_papers(self, width: int) -> tuple[int, dict[int, int]]:
        with TemporaryDirectory() as scratch:
            file = Path(scratch) / "shards.jsonl"
            await self._client.download(
                f"{SHARD_PAPERS_SQL} FORMAT JSONEachRow",
                file,
                settings=self._settings,
                read_seconds=self._read_seconds,
                width=str(width),
            )
            lines = (await asyncio.to_thread(file.read_text)).splitlines()
        rows = [json.loads(line) for line in lines if line]
        papers = {int(row["shard"]): int(row["papers"]) for row in rows}
        highest = max((int(row["highest"]) for row in rows), default=0)
        return highest, papers
