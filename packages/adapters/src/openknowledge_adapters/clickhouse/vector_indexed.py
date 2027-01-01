"""Managed vector generation receipts in ``vector_indexed`` and live source state."""

from __future__ import annotations

import json
from typing import Any
from uuid import UUID

from openknowledge_adapters.clickhouse.client import ClickHouseClient
from openknowledge_adapters.clickhouse.export import ClickHouseExportGuard
from openknowledge_core.embedding_runs.models import RUNS
from openknowledge_core.vectors.errors import VectorRejected
from openknowledge_core.vectors.progress import VectorIndexed, VectorManifest, VectorState

_SHARD_MANIFEST_QUERY = (
    "SELECT intDiv(corpusid, {width:UInt64}) AS shard, source_generation AS generation, "
    "count() AS papers FROM paper_vectors FINAL WHERE run = {run:String} "
    "GROUP BY shard, generation"
)

_PAPERS_STATE_QUERY = (
    "SELECT a.release AS release, a.target_uuid AS target_uuid "
    "FROM applied a INNER JOIN system.tables t "
    "ON t.name = a.target AND t.uuid = a.target_uuid "
    "WHERE a.target = 'papers' AND t.database = currentDatabase() "
    "ORDER BY a.applied_at DESC LIMIT 1"
)


async def applied_papers_release(client: ClickHouseClient, uuid: UUID) -> str | None:
    rows = await client.rows(_PAPERS_STATE_QUERY)
    if not rows or UUID(str(rows[0]["target_uuid"])) != uuid:
        return None
    return str(rows[0]["release"])


class ClickHouseVectorIndexed:
    """Durable ``vector_indexed`` receipt store, strictly separate from search's ``indexed``."""

    def __init__(self, client: ClickHouseClient, *, shard_width: int = 100_000) -> None:
        self._client = client
        self._shard_width = shard_width

    async def state(self, embedding_run: str) -> VectorState:
        guard = ClickHouseExportGuard(self._client, ("papers",), what="vector metadata")
        papers = (await guard.live_tables()).get("papers")
        release = await applied_papers_release(self._client, papers.uuid) if papers else None

        # A failed in-place diff can leave newer rows under the last applied receipt.
        # Read this column once per preflight, never once per exported shard.
        if release is not None:
            newest = await guard.newest_papers_release()
            if newest is None or newest > release:
                raise VectorRejected(f"papers rows do not match applied release {release}")

        manifest: VectorManifest = {}
        manifest_rows = await self._client.rows(
            _SHARD_MANIFEST_QUERY, run=embedding_run, width=str(self._shard_width)
        )
        for row in manifest_rows:
            shard = int(row["shard"])
            generation = int(row["generation"])
            count = int(row["papers"])
            manifest.setdefault(shard, {})[generation] = count

        run_cfg = RUNS.get(embedding_run)
        return VectorState(
            embedding_run=embedding_run,
            run_config_sha256=run_cfg.sha256 if run_cfg is not None else None,
            vector_manifest=manifest,
            shard_width=self._shard_width,
            papers_uuid=papers.uuid if papers else None,
            papers_release=release,
            papers_block=papers.block if papers else None,
        )

    async def receipts(self) -> list[VectorIndexed]:
        rows = await self._client.rows(
            "SELECT plan, kind, part, manifest, recorded_at "
            "FROM vector_indexed ORDER BY recorded_at"
        )
        parsed: list[VectorIndexed] = []
        for row in rows:
            raw_manifest = row.get("manifest")
            manifest: VectorManifest | None = None
            if isinstance(raw_manifest, str) and raw_manifest:
                loaded: dict[str, dict[str, int]] = json.loads(raw_manifest)
                manifest = {
                    int(shard): {int(gen): int(cnt) for gen, cnt in gens.items()}
                    for shard, gens in loaded.items()
                }
            parsed.append(
                VectorIndexed.model_validate(
                    {
                        "plan": json.loads(str(row["plan"])),
                        "kind": row["kind"],
                        "part": row["part"],
                        "manifest": manifest,
                        "recorded_at": row["recorded_at"],
                    }
                )
            )
        return parsed

    async def record(self, receipt: VectorIndexed) -> None:
        manifest_str = ""
        if receipt.manifest is not None:
            manifest_str = json.dumps(
                {
                    str(shard): {str(gen): count for gen, count in sorted(gens.items())}
                    for shard, gens in sorted(receipt.manifest.items())
                },
                separators=(",", ":"),
            )
        row: dict[str, Any] = {
            "plan": receipt.plan.model_dump_json(),
            "kind": receipt.kind,
            "part": receipt.part,
            "manifest": manifest_str,
            "recorded_at": receipt.recorded_at.isoformat(),
        }
        await self._client.post(
            "INSERT INTO vector_indexed FORMAT JSONEachRow", data=json.dumps(row)
        )
