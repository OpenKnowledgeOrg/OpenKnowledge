"""Atomic staging, verification, projection materialization, and swap for duplicate tables."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any
from uuid import UUID

from openknowledge_adapters.clickhouse.client import ClickHouseClient
from openknowledge_adapters.clickhouse.load_sql import identifier, literal
from openknowledge_adapters.clickhouse.tables import EXCHANGING_ENGINES
from openknowledge_core.duplicates.errors import PublishRefused
from openknowledge_core.duplicates.models import (
    PublishedTable,
    PublishPlan,
    TablePublishSpec,
)
from openknowledge_core.ingestion.errors import TableRejected

log = logging.getLogger(__name__)

UPLOAD_CHUNK_BYTES = 4 * 1024 * 1024
STALE_STAGE_REGEX = r"^(paper_groups|paper_links|paper_flags)__stage_([A-Za-z0-9_]+)$"


def _try_parse_nonzero_uuid(raw: Any) -> UUID | None:  # noqa: ANN401 - raw JSON cell from CH
    if not raw:
        return None
    try:
        parsed = UUID(str(raw))
    except ValueError:
        return None
    return parsed if parsed.int != 0 else None


def _parse_nonzero_uuid(raw: Any, table: str) -> UUID:  # noqa: ANN401 - raw JSON cell from CH
    parsed = _try_parse_nonzero_uuid(raw)
    if parsed is None:
        raise TableRejected(f"table {table} has missing or zero UUID: {raw!r}")
    return parsed


async def _stream_parquet(
    path: Path, chunk_size: int = UPLOAD_CHUNK_BYTES
) -> AsyncGenerator[bytes]:
    """Stream a local Parquet file in bounded chunks without holding it in RAM."""
    fh = await asyncio.to_thread(path.open, "rb")
    try:
        while chunk := await asyncio.to_thread(fh.read, chunk_size):
            yield chunk
    finally:
        await asyncio.to_thread(fh.close)


def stage_create_statements(table: str, staging_table: str) -> tuple[str, str]:
    """Drop any prior staging table of the same name and mirror the live table DDL."""
    live = identifier(table)
    staging = identifier(staging_table)
    return (
        f"DROP TABLE IF EXISTS {staging} SYNC",
        f"CREATE TABLE {staging} AS {live}",
    )


def exchange_statement(table: str, staging_table: str) -> str:
    """Atomically exchange the live table with its verified staging copy."""
    return f"EXCHANGE TABLES {identifier(table)} AND {identifier(staging_table)}"


def drop_staging_statement(staging_table: str) -> str:
    """Drop a staging table synchronously once it is no longer needed."""
    return f"DROP TABLE IF EXISTS {identifier(staging_table)} SYNC"


def materialize_projection_statement(staging_table: str, projection: str) -> str:
    """Synchronously materialize a MergeTree projection on a staging table before swap."""
    return (
        f"ALTER TABLE {identifier(staging_table)} "
        f"MATERIALIZE PROJECTION {identifier(projection)} SETTINGS mutations_sync = 1"
    )


class ClickHouseDuplicatePublisher:
    """Implements ``DuplicatePublishPort`` via staging tables and ``EXCHANGE TABLES``."""

    def __init__(self, client: ClickHouseClient) -> None:
        self._client = client

    async def publish(self, plan: PublishPlan) -> tuple[PublishedTable, ...]:
        preflight_live_uuids = await self._preflight(plan)

        created_staging: list[str] = []
        loaded_counts: dict[str, int] = {}
        try:
            for spec in plan.tables:
                for stmt in stage_create_statements(spec.table, spec.staging_table):
                    await self._client.post(stmt)
                created_staging.append(spec.staging_table)

                loaded_rows = await self._load_parquet(spec)
                loaded_counts[spec.table] = loaded_rows
                await self._verify_staged(spec, plan, loaded_rows)
                await self._materialize_projections(spec)
            snapshot = await self._snapshot_uuids(plan)
        except BaseException:
            await self._cleanup_staging(created_staging, protected_uuids=preflight_live_uuids)
            raise

        pre_live_uuids = {live_uuid for live_uuid, _ in snapshot.values()}
        pre_staging_by_name = {spec.staging_table: snapshot[spec.table][1] for spec in plan.tables}
        exchange_uncertain = False
        try:
            for spec in plan.tables:
                try:
                    await self._client.post(exchange_statement(spec.table, spec.staging_table))
                except BaseException:
                    exchange_uncertain = True
                    raise
            published = await self._verify_post_swap(plan, snapshot, loaded_counts)
        except BaseException:
            rollback_ok = await asyncio.shield(self._rollback_by_uuid(plan, snapshot))
            if rollback_ok and not exchange_uncertain:
                await self._cleanup_staging(
                    created_staging,
                    protected_uuids=pre_live_uuids,
                    expected_uuids=pre_staging_by_name,
                )
            elif exchange_uncertain:
                log.warning(
                    "Preserving staging tables %s after uncertain EXCHANGE error "
                    "to prevent an in-flight server swap from racing with DROP",
                    created_staging,
                )
            raise

        live_uuids_after = {staging_uuid for _, staging_uuid in snapshot.values()}
        replaced_by_name = {spec.staging_table: snapshot[spec.table][0] for spec in plan.tables}
        await self._cleanup_staging(
            created_staging,
            protected_uuids=live_uuids_after,
            expected_uuids=replaced_by_name,
        )
        await self._cleanup_stale_staging(protected_uuids=live_uuids_after)
        return published

    async def _preflight(self, plan: PublishPlan) -> set[UUID]:
        database = await self._client.rows(
            "SELECT engine FROM system.databases WHERE name = currentDatabase()"
        )
        if not database or database[0]["engine"] not in EXCHANGING_ENGINES:
            engine = database[0]["engine"] if database else "unknown"
            raise TableRejected(
                f"Duplicate publish requires an exchanging database engine (got {engine})"
            )

        live_names = [spec.table for spec in plan.tables]
        stage_names = [spec.staging_table for spec in plan.tables]
        found = await self._tables_info(live_names + stage_names)
        live_uuids: set[UUID] = set()
        live_build_ids: set[int] = set()
        for spec in plan.tables:
            info = found.get(spec.table)
            if info is None:
                raise TableRejected(f"table {spec.table} does not exist; run migration 00054 first")
            if info.get("engine") != "MergeTree":
                raise TableRejected(
                    f"table {spec.table} has engine {info.get('engine')!r}, expected 'MergeTree'"
                )
            live_uuid = _parse_nonzero_uuid(info.get("uuid"), spec.table)
            if live_uuid in live_uuids:
                raise TableRejected(f"Duplicate live table UUID {live_uuid} detected on preflight")
            live_uuids.add(live_uuid)
            create_sql = str(info.get("create_table_query", ""))
            for proj in spec.materialize_projections:
                if f"PROJECTION {proj}" not in create_sql:
                    raise TableRejected(
                        f"table {spec.table} is missing required PROJECTION {proj}; "
                        "run migration 00054 first"
                    )
            if int(info.get("total_rows") or 0) > 0:
                cnt, min_b, max_b = await self._build_id_range(spec.table)
                if cnt > 0:
                    live_build_ids.add(min_b)
                    live_build_ids.add(max_b)

        if len(live_build_ids) > 1:
            raise PublishRefused(
                f"Live duplicate tables hold mixed build_ids {sorted(live_build_ids)}; "
                "reconcile previous interrupted publish before retrying"
            )

        for spec in plan.tables:
            stage_info = found.get(spec.staging_table)
            if stage_info is not None and int(stage_info.get("total_rows") or 0) > 0:
                raise PublishRefused(
                    f"Existing non-empty staging table {spec.staging_table} "
                    f"({int(stage_info.get('total_rows') or 0)} rows) already exists; "
                    "refusing to overwrite potential preserved pre-swap live data. "
                    "Inspect UUIDs and reconcile/drop manually before retrying."
                )

        return live_uuids

    async def _snapshot_uuids(self, plan: PublishPlan) -> dict[str, tuple[UUID, UUID]]:
        all_names = [spec.table for spec in plan.tables] + [
            spec.staging_table for spec in plan.tables
        ]
        found = await self._tables_info(all_names)
        snapshot: dict[str, tuple[UUID, UUID]] = {}
        seen: set[UUID] = set()
        for spec in plan.tables:
            live_info = found.get(spec.table)
            if live_info is None:
                raise TableRejected(f"Live table {spec.table} missing before exchange")
            stage_info = found.get(spec.staging_table)
            if stage_info is None:
                raise TableRejected(f"Staging table {spec.staging_table} missing before exchange")
            live_uuid = _parse_nonzero_uuid(live_info.get("uuid"), spec.table)
            stage_uuid = _parse_nonzero_uuid(stage_info.get("uuid"), spec.staging_table)
            for candidate in (live_uuid, stage_uuid):
                if candidate in seen:
                    raise TableRejected(
                        f"Non-distinct table UUID {candidate} observed before exchange"
                    )
                seen.add(candidate)
            snapshot[spec.table] = (live_uuid, stage_uuid)
        return snapshot

    async def _verify_post_swap(
        self,
        plan: PublishPlan,
        snapshot: dict[str, tuple[UUID, UUID]],
        loaded_counts: dict[str, int],
    ) -> tuple[PublishedTable, ...]:
        live_info = await self._tables_info([spec.table for spec in plan.tables])
        published: list[PublishedTable] = []
        for spec in plan.tables:
            info = live_info.get(spec.table)
            if info is None:
                raise TableRejected(f"Live table {spec.table} missing after exchange")
            live_uuid = _parse_nonzero_uuid(info.get("uuid"), spec.table)
            _, expected_uuid = snapshot[spec.table]
            if live_uuid != expected_uuid:
                raise PublishRefused(
                    f"Post-swap live UUID mismatch on {spec.table}: "
                    f"expected {expected_uuid}, got {live_uuid}"
                )
            live_rows = int(info["total_rows"] or 0)
            if live_rows != spec.expected_rows:
                raise PublishRefused(
                    f"Post-swap live row count mismatch on {spec.table}: "
                    f"expected {spec.expected_rows}, got {live_rows}"
                )
            published.append(
                PublishedTable(
                    table=spec.table,
                    staging_table=spec.staging_table,
                    loaded_rows=loaded_counts[spec.table],
                    live_rows=live_rows,
                    table_uuid=live_uuid,
                    projections_materialized=spec.materialize_projections,
                )
            )
        return tuple(published)

    async def _build_id_range(self, table: str) -> tuple[int, int, int]:
        rows = await self._client.rows(
            f"SELECT count() AS total_rows, min(build_id) AS min_build_id, "
            f"max(build_id) AS max_build_id FROM {identifier(table)}"
        )
        row = rows[0]
        return (int(row["total_rows"]), int(row["min_build_id"]), int(row["max_build_id"]))

    async def _load_parquet(self, spec: TablePublishSpec) -> int:
        staging = identifier(spec.staging_table)
        return await self._client.written(
            f"INSERT INTO {staging} FORMAT Parquet",
            data=_stream_parquet(spec.parquet_path),
        )

    async def _verify_staged(
        self, spec: TablePublishSpec, plan: PublishPlan, loaded_rows: int
    ) -> None:
        if loaded_rows != spec.expected_rows:
            raise PublishRefused(
                f"Staged load count mismatch on {spec.staging_table}: "
                f"ClickHouse wrote {loaded_rows} rows, expected {spec.expected_rows}"
            )
        staging = identifier(spec.staging_table)
        sanity = await self._client.rows(
            f"SELECT count() AS total_rows, "
            f"countIf(build_id != {{build_id:UInt32}} OR build_id = 0) AS bad_build_id, "
            f"countIf(rule_version != {{rule_version:String}} OR empty(rule_version)) "
            f"AS bad_rule_version FROM {staging}",
            build_id=str(plan.build_id),
            rule_version=plan.rule_version,
        )
        row = sanity[0]
        total_rows = int(row["total_rows"])
        if total_rows != spec.expected_rows:
            raise PublishRefused(
                f"Post-load count mismatch on {spec.staging_table}: "
                f"found {total_rows}, expected {spec.expected_rows}"
            )
        if int(row["bad_build_id"]) > 0:
            raise PublishRefused(
                f"Post-load check failed on {spec.staging_table}: "
                f"{row['bad_build_id']} row(s) have empty or mismatched build_id"
            )
        if int(row["bad_rule_version"]) > 0:
            raise PublishRefused(
                f"Post-load check failed on {spec.staging_table}: "
                f"{row['bad_rule_version']} row(s) have empty or mismatched rule_version"
            )

        if spec.table == "paper_groups":
            group_check = await self._client.rows(
                f"SELECT count() - uniqExact(corpusid) AS duplicate_corpusids, "
                f"countIf(tier != 'sure') AS non_sure_rows, "
                f"countIf(is_hidden != (corpusid != record_keep)) AS inconsistent_hidden, "
                f"countIf(is_hidden) AS hidden_rows "
                f"FROM {staging}"
            )
            g = group_check[0]
            if int(g["duplicate_corpusids"]) > 0:
                raise PublishRefused(
                    f"Post-load check failed on {spec.staging_table}: "
                    f"{g['duplicate_corpusids']} duplicate corpusid(s)"
                )
            if int(g["non_sure_rows"]) > 0:
                raise PublishRefused(
                    f"Post-load check failed on {spec.staging_table}: "
                    f"{g['non_sure_rows']} row(s) have tier != 'sure'"
                )
            if int(g["inconsistent_hidden"]) > 0:
                raise PublishRefused(
                    f"Post-load check failed on {spec.staging_table}: "
                    f"{g['inconsistent_hidden']} row(s) violate "
                    "is_hidden == (corpusid != record_keep)"
                )
            if int(g["hidden_rows"]) != plan.hidden_records:
                raise PublishRefused(
                    f"Post-load check failed on {spec.staging_table}: "
                    f"found {g['hidden_rows']} hidden rows, expected {plan.hidden_records}"
                )

    async def _materialize_projections(self, spec: TablePublishSpec) -> None:
        if not spec.materialize_projections:
            return
        for projection in spec.materialize_projections:
            await self._client.post(
                materialize_projection_statement(spec.staging_table, projection)
            )
        pending = await self._client.rows(
            "SELECT count() AS pending FROM system.mutations "
            "WHERE database = currentDatabase() AND table = {staging:String} AND NOT is_done",
            staging=spec.staging_table,
        )
        if pending and int(pending[0]["pending"]) > 0:
            raise PublishRefused(
                f"Projection materialization left {pending[0]['pending']} unfinished mutation(s) "
                f"on {spec.staging_table}"
            )

    async def _tables_info(self, names: list[str]) -> dict[str, dict[str, Any]]:
        array_param = "[" + ", ".join(literal(name) for name in names) + "]"
        rows = await self._client.rows(
            "SELECT name, engine, uuid, total_rows, create_table_query FROM system.tables "
            "WHERE database = currentDatabase() AND has({names:Array(String)}, name)",
            names=array_param,
        )
        return {str(row["name"]): row for row in rows}

    async def _rollback_by_uuid(
        self,
        plan: PublishPlan,
        snapshot: dict[str, tuple[UUID, UUID]],
    ) -> bool:
        all_names = [spec.table for spec in plan.tables] + [
            spec.staging_table for spec in plan.tables
        ]
        try:
            current = await self._tables_info(all_names)
        except Exception:
            log.exception(
                "Failed to query system.tables during rollback; preserving all staging tables"
            )
            return False

        for spec in reversed(plan.tables):
            pre_live_uuid, pre_staging_uuid = snapshot[spec.table]
            cur_live_uuid = _try_parse_nonzero_uuid(current.get(spec.table, {}).get("uuid"))
            cur_stage_uuid = _try_parse_nonzero_uuid(
                current.get(spec.staging_table, {}).get("uuid")
            )
            if cur_live_uuid == pre_live_uuid:
                continue
            if cur_live_uuid == pre_staging_uuid and cur_stage_uuid == pre_live_uuid:
                try:
                    await self._client.post(exchange_statement(spec.table, spec.staging_table))
                except Exception:
                    log.exception(
                        "Failed to roll back EXCHANGE TABLES for %s <-> %s",
                        spec.table,
                        spec.staging_table,
                    )
            else:
                log.error(
                    "Unexpected UUID state for %s/%s during rollback "
                    "(expected live=%s staging=%s, observed live=%s staging=%s)",
                    spec.table,
                    spec.staging_table,
                    pre_live_uuid,
                    pre_staging_uuid,
                    cur_live_uuid,
                    cur_stage_uuid,
                )

        try:
            verified = await self._tables_info(all_names)
        except Exception:
            log.exception(
                "Failed to verify post-rollback UUIDs in system.tables; preserving staging tables"
            )
            return False

        for spec in plan.tables:
            pre_live_uuid, pre_staging_uuid = snapshot[spec.table]
            cur_live_uuid = _try_parse_nonzero_uuid(verified.get(spec.table, {}).get("uuid"))
            cur_stage_uuid = _try_parse_nonzero_uuid(
                verified.get(spec.staging_table, {}).get("uuid")
            )
            if cur_live_uuid != pre_live_uuid or cur_stage_uuid != pre_staging_uuid:
                log.error(
                    "Rollback verification failed for %s/%s "
                    "(expected live=%s staging=%s, observed live=%s staging=%s); "
                    "preserving all staging tables",
                    spec.table,
                    spec.staging_table,
                    pre_live_uuid,
                    pre_staging_uuid,
                    cur_live_uuid,
                    cur_stage_uuid,
                )
                return False
        return True

    async def _cleanup_staging(
        self,
        staging_tables: list[str],
        *,
        protected_uuids: set[UUID],
        expected_uuids: dict[str, UUID] | None = None,
    ) -> None:
        if not staging_tables:
            return
        try:
            current = await self._tables_info(staging_tables)
        except Exception:
            log.warning(
                "Cannot verify staging table UUIDs in system.tables; skipping staging cleanup",
                exc_info=True,
            )
            return

        for name in staging_tables:
            info = current.get(name)
            if info is None:
                continue
            cur_uuid = _try_parse_nonzero_uuid(info.get("uuid"))
            if cur_uuid is None:
                log.error(
                    "Refusing to drop staging table %s with missing or invalid UUID %r",
                    name,
                    info.get("uuid"),
                )
                continue
            if cur_uuid in protected_uuids:
                log.error(
                    "Refusing to drop staging table %s: UUID %s matches a protected live UUID",
                    name,
                    cur_uuid,
                )
                continue
            if expected_uuids is not None and cur_uuid != expected_uuids.get(name):
                log.error(
                    "Refusing to drop staging table %s: observed UUID %s != expected %s",
                    name,
                    cur_uuid,
                    expected_uuids.get(name),
                )
                continue
            try:
                await self._client.post(drop_staging_statement(name))
            except Exception:
                log.warning("Failed to drop staging table %s during cleanup", name, exc_info=True)

    async def _cleanup_stale_staging(self, *, protected_uuids: set[UUID]) -> None:
        try:
            rows = await self._client.rows(
                "SELECT name, uuid, total_rows FROM system.tables "
                "WHERE database = currentDatabase() AND match(name, {pattern:String})",
                pattern=STALE_STAGE_REGEX,
            )
        except Exception:
            log.warning("Failed to list stale staging tables", exc_info=True)
            return

        for row in rows:
            name = str(row["name"])
            cur_uuid = _try_parse_nonzero_uuid(row.get("uuid"))
            if cur_uuid is None or cur_uuid in protected_uuids:
                log.warning(
                    "Skipping stale staging table %s (uuid=%r is protected or invalid)",
                    name,
                    row.get("uuid"),
                )
                continue
            if int(row.get("total_rows") or 0) > 0:
                log.warning(
                    "Preserving non-empty stale staging table %s (%s rows); "
                    "inspect and drop manually if confirmed unneeded",
                    name,
                    int(row.get("total_rows") or 0),
                )
                continue
            try:
                await self._client.post(drop_staging_statement(name))
            except Exception:
                log.warning("Failed to drop stale staging table %s", name, exc_info=True)
