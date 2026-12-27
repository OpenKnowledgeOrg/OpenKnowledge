"""The table of citing sentences recovered from S2ORC, replaced whole through a staging copy."""

from __future__ import annotations

from collections.abc import AsyncIterable
from uuid import UUID

from openknowledge_adapters.clickhouse.client import ClickHouseClient
from openknowledge_adapters.clickhouse.tables import (
    require_free,
    stage_statements,
    staging_table,
    swap_statements,
)
from openknowledge_contracts.manifests import ObjectPath
from openknowledge_core.ingestion.errors import TableRejected
from openknowledge_core.ingestion.models import ContextCounts, ContextReleases
from openknowledge_core.ingestion.s2orc_contexts import COHORT, TABLE

STAGING = staging_table(TABLE)
# The cohort column is named after the graph release, so a file judged against another one fails.
INSERT = """INSERT INTO {staging}
    (citing_corpusid, cited_corpusid, occurrence_index, marked_sentence, marker_grade, is_best,
     license_tier, license_raw, source_release, graph_release, source_object)
SELECT citing_corpusid, cited_corpusid, occurrence_index, marked_sentence, marker_grade,
    is_best_occurrence, license_tier, license_raw, release, {{graph:Date}}, {{source_object:String}}
FROM input('citing_corpusid UInt64, cited_corpusid UInt64, occurrence_index UInt32,
    marked_sentence String, marker_grade String, is_best_occurrence Bool, license_tier String,
    license_raw String, release Date, canonical_occurrence Bool, {cohort} String')
WHERE {cohort} = {{wanted:String}} AND canonical_occurrence
    AND NOT throwIf(release != {{source:Date}}, 'the file is of another S2ORC release')
    AND NOT throwIf({cohort} = {{wanted:String}} AND empty(marked_sentence), 'a sentence is empty')
SETTINGS input_format_parquet_allow_missing_columns = 0, input_format_null_as_default = 0
FORMAT Parquet"""
# Grouped in key order, so the pairs never sit in memory at once.
STAGED = f"""SELECT source_object, count() AS pairs,
    countIf(best = 1 AND places = rows) AS sound_pairs, sum(rows) AS mentions
FROM (
    SELECT any(source_object) AS source_object, countIf(is_best) AS best, count() AS rows,
        uniqExact(occurrence_index) AS places
    FROM {STAGING} GROUP BY citing_corpusid, cited_corpusid
)
GROUP BY source_object SETTINGS optimize_aggregation_in_order = 1"""


class ClickHouseS2orcContexts:
    def __init__(self, client: ClickHouseClient) -> None:
        self._client = client

    async def held(self) -> ContextReleases | None:
        await self._uuid(TABLE)
        rows = await self._client.rows(f"SELECT source_release, graph_release FROM {TABLE} LIMIT 1")
        if not rows:
            return None
        return ContextReleases(source=rows[0]["source_release"], graph=rows[0]["graph_release"])

    async def require_free(self, needed: int) -> None:
        await require_free(self._client, needed, f"loading {TABLE}")

    async def stage(self) -> UUID:
        for statement in stage_statements(TABLE):
            await self._client.post(statement)
        return await self._uuid(STAGING)

    async def load(
        self, releases: ContextReleases, source: ObjectPath, parquet: AsyncIterable[bytes]
    ) -> int:
        return await self._client.written(
            INSERT.format(staging=STAGING, cohort=f"cohort_{releases.graph.replace('-', '_')}"),
            data=parquet,
            source=releases.source,
            graph=releases.graph,
            source_object=str(source),
            wanted=COHORT,
        )

    async def staged(self) -> dict[str, ContextCounts]:
        return {
            row["source_object"]: ContextCounts(row["pairs"], row["sound_pairs"], row["mentions"])
            for row in await self._client.rows(STAGED)
        }

    async def swap(self) -> None:
        for statement in swap_statements(TABLE):
            await self._client.post(statement)

    async def _uuid(self, table: str) -> UUID:
        rows = await self._client.rows(
            "SELECT uuid FROM system.tables "
            "WHERE database = currentDatabase() AND name = {table:String}",
            table=table,
        )
        if not rows:
            raise TableRejected(f"table {table} does not exist; run the migrations")
        return UUID(rows[0]["uuid"])
