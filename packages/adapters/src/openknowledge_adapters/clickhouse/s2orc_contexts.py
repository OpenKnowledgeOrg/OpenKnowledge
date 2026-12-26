"""The table of citing sentences recovered from S2ORC, replaced whole through a staging copy."""

from __future__ import annotations

from collections.abc import AsyncIterable
from uuid import UUID, uuid4

from openknowledge_adapters.clickhouse.client import ClickHouseClient
from openknowledge_adapters.clickhouse.load_sql import identifier
from openknowledge_adapters.clickhouse.tables import require_free
from openknowledge_contracts.manifests import ObjectPath
from openknowledge_core.ingestion.errors import TableRejected
from openknowledge_core.ingestion.models import ContextCounts, ContextReleases
from openknowledge_core.ingestion.s2orc_contexts import COHORT, TABLE

STAGE_PREFIX = f"{TABLE}__stage_"
# The cohort column is named after the graph release, so a file judged against another one fails.
# ClickHouse wraps a number its column cannot hold and reads the string '1' as an enum's first name,
# so both are refused here.
INSERT = """INSERT INTO {staging}
    (citing_corpusid, cited_corpusid, occurrence_index, marked_sentence, marker_grade, is_best,
     license_tier, license_raw, source_release, graph_release, source_object)
SELECT citing_corpusid, cited_corpusid, occurrence_index, marked_sentence, marker_grade,
    is_best_occurrence, license_tier, license_raw, release, {{graph:Date}}, {{source_object:String}}
FROM input('citing_corpusid UInt64, cited_corpusid UInt64, occurrence_index UInt64,
    marked_sentence String, marker_grade String, is_best_occurrence Bool, license_tier String,
    license_raw String, release Date, canonical_occurrence Bool, {cohort} String')
WHERE {cohort} = {{wanted:String}} AND canonical_occurrence
    AND NOT throwIf(release != {{source:Date}}, 'the file is of another S2ORC release')
    AND NOT throwIf({cohort} = {{wanted:String}} AND empty(marked_sentence), 'a sentence is empty')
    AND NOT throwIf({cohort} = {{wanted:String}}
        AND greatest(citing_corpusid, cited_corpusid, occurrence_index) >= 4294967295,
        'an ID or index is out of range')
    AND NOT throwIf({cohort} = {{wanted:String}}
        AND NOT (match(marker_grade, '^[a-z_]+$') AND match(license_tier, '^[a-z_]+$')),
        'a grade or tier is not a name')
SETTINGS input_format_parquet_allow_missing_columns = 0, input_format_null_as_default = 0
FORMAT Parquet"""
# Grouped in key order, so the pairs never sit in memory at once.
STAGED = """SELECT source_object, count() AS pairs,
    countIf(best = 1 AND places = rows) AS sound_pairs, sum(rows) AS mentions
FROM (
    SELECT any(source_object) AS source_object, countIf(is_best) AS best, count() AS rows,
        uniqExact(occurrence_index) AS places
    FROM {staging} GROUP BY citing_corpusid, cited_corpusid
)
GROUP BY source_object SETTINGS optimize_aggregation_in_order = 1"""


class ClickHouseS2orcContexts:
    def __init__(self, client: ClickHouseClient) -> None:
        self._client = client
        # This attempt's own name, so an earlier attempt can never swap in this one's copy.
        self._staging = f"{STAGE_PREFIX}{uuid4().hex}"

    async def held(self) -> ContextReleases | None:
        await self._uuid(TABLE)
        rows = await self._client.rows(f"SELECT source_release, graph_release FROM {TABLE} LIMIT 1")
        if not rows:
            return None
        return ContextReleases(source=rows[0]["source_release"], graph=rows[0]["graph_release"])

    async def require_free(self, needed: int) -> None:
        await require_free(self._client, needed, f"loading {TABLE}")

    async def stage(self) -> UUID:
        leftovers = await self._client.rows(
            "SELECT name FROM system.tables "
            "WHERE database = currentDatabase() AND startsWith(name, {prefix:String})",
            prefix=STAGE_PREFIX,
        )
        for row in leftovers:
            await self._client.post(f"DROP TABLE IF EXISTS {identifier(row['name'])} SYNC")
        await self._client.post(f"CREATE TABLE {identifier(self._staging)} AS {TABLE}")
        return await self._uuid(self._staging)

    async def load(
        self, releases: ContextReleases, source: ObjectPath, parquet: AsyncIterable[bytes]
    ) -> int:
        return await self._client.written(
            INSERT.format(
                staging=identifier(self._staging),
                cohort=f"cohort_{releases.graph.replace('-', '_')}",
            ),
            data=parquet,
            source=releases.source,
            graph=releases.graph,
            source_object=str(source),
            wanted=COHORT,
        )

    async def staged(self) -> dict[str, ContextCounts]:
        return {
            row["source_object"]: ContextCounts(row["pairs"], row["sound_pairs"], row["mentions"])
            for row in await self._client.rows(STAGED.format(staging=identifier(self._staging)))
        }

    async def swap(self) -> None:
        staging = identifier(self._staging)
        await self._client.post(f"EXCHANGE TABLES {TABLE} AND {staging}")
        await self._client.post(f"DROP TABLE IF EXISTS {staging} SYNC")

    async def _uuid(self, table: str) -> UUID:
        rows = await self._client.rows(
            "SELECT uuid FROM system.tables "
            "WHERE database = currentDatabase() AND name = {table:String}",
            table=table,
        )
        if not rows:
            raise TableRejected(f"table {table} does not exist; run the migrations")
        return UUID(rows[0]["uuid"])
