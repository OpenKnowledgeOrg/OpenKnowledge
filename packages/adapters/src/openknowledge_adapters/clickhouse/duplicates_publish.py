"""Atomic staging, verification, projection materialization, and swap for duplicate tables."""

from __future__ import annotations

import asyncio
import hashlib
import logging
from collections.abc import AsyncGenerator, Callable, Coroutine
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

from openknowledge_adapters.clickhouse.client import ClickHouseClient
from openknowledge_adapters.clickhouse.load_sql import identifier, literal
from openknowledge_adapters.clickhouse.tables import EXCHANGING_ENGINES
from openknowledge_core.duplicates.errors import PublishRefused, PublishUnrecovered
from openknowledge_core.duplicates.models import (
    PublishedTable,
    PublishPlan,
    TablePublishSpec,
)
from openknowledge_core.ingestion.errors import TableRejected, TableUnavailable

log = logging.getLogger(__name__)

UPLOAD_CHUNK_BYTES = 4 * 1024 * 1024
LEFTOVER_REGEX = r"^(paper_groups|paper_links|paper_flags)__stage_[A-Za-z0-9_]+$"
FENCE = "__fenced_"
RECOVERY_ROUNDS = 4
# 64 random bits, so a name of this attempt never reuses one an earlier statement may target.
NAME_HEX = 16
# Reads of system.tables back off 1, 2, 4, 8, 16, then 30 poll units, 181 s at the default 1 s
# poll, so a ClickHouse restart mid-recovery does not exhaust the retries. Each of the 11 reads
# gets its own 30 s deadline, so a server that never answers costs at most about 8.5 minutes.
TABLES_READ_RETRIES = 10
TABLES_READ_MAX_BACKOFF = 30
TABLES_READ_TIMEOUT_SECONDS = 30.0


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
    path: Path, hash_chunk: Callable[[bytes], None], chunk_size: int = UPLOAD_CHUNK_BYTES
) -> AsyncGenerator[bytes]:
    """Stream a local Parquet file in bounded chunks, hashing exactly the bytes sent."""
    fh = await asyncio.to_thread(path.open, "rb")
    try:
        while chunk := await asyncio.to_thread(fh.read, chunk_size):
            hash_chunk(chunk)
            yield chunk
    finally:
        await asyncio.to_thread(fh.close)


async def _to_completion[T](work: Coroutine[Any, Any, T]) -> T:
    """Await ``work`` until it settles, even across repeated cancellations.

    A cancellation is re-raised afterwards unless ``work`` failed, whose error then wins.
    """
    task = asyncio.ensure_future(work)
    cancelled: asyncio.CancelledError | None = None
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError as exc:
            if not task.done() or not task.cancelled():
                cancelled = exc
    if cancelled is not None and not task.cancelled() and task.exception() is None:
        raise cancelled
    return task.result()


def stage_create_statement(table: str, staging_table: str) -> str:
    """Mirror the live table DDL into a new staging table; it fails if the name is taken."""
    return f"CREATE TABLE {identifier(staging_table)} AS {identifier(table)}"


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


def _empty(row: dict[str, Any]) -> bool:
    """Only a MergeTree that reports zero rows is known empty; other engines may report NULL."""
    return (
        row.get("engine") == "MergeTree"
        and row.get("total_rows") is not None
        and (int(row["total_rows"]) == 0)
    )


class ClickHouseDuplicatePublisher:
    """Implements ``DuplicatePublishPort`` via staging tables and ``EXCHANGE TABLES``."""

    def __init__(
        self,
        client: ClickHouseClient,
        *,
        poll_seconds: float = 1.0,
    ) -> None:
        self._client = client
        self._poll_seconds = poll_seconds

    async def publish(self, plan: PublishPlan) -> tuple[PublishedTable, ...]:
        preflight_live_uuids = await self._preflight(plan)

        # Names of this attempt only, so an EXCHANGE of an earlier attempt can never land on them.
        attempt = uuid4().hex[:NAME_HEX]
        stages = {spec.table: f"{spec.staging_prefix}_{attempt}" for spec in plan.tables}
        created_staging: list[str] = []
        loaded_counts: dict[str, int] = {}
        try:
            for spec in plan.tables:
                stage = stages[spec.table]
                await self._client.post(stage_create_statement(spec.table, stage))
                created_staging.append(stage)

                loaded_rows = await self._load_parquet(spec, stage)
                loaded_counts[spec.table] = loaded_rows
                await self._verify_staged(spec, stage, plan, loaded_rows)
                await self._materialize_projections(spec, stage)
            snapshot = await self._snapshot_uuids(stages)
        except BaseException:
            await self._cleanup_staging(created_staging, protected_uuids=preflight_live_uuids)
            raise

        log.warning(
            "Swapping duplicate tables; restore these UUIDs if the publish stops part-way: %s",
            ", ".join(
                f"{table} live {old} <-> {stages[table]} {new}"
                for table, (old, new) in snapshot.items()
            ),
        )
        exchanges: list[str] = []
        try:
            for spec in plan.tables:
                exchanges.append(str(uuid4()))
                await self._client.post(
                    exchange_statement(spec.table, stages[spec.table]), query_id=exchanges[-1]
                )
            published = await self._verify_post_swap(plan, stages, snapshot, loaded_counts)
        except BaseException as exc:
            try:
                await _to_completion(self._recover(plan, stages, snapshot, exchanges))
            except PublishUnrecovered as unrecovered:
                raise unrecovered from exc
            raise

        live_uuids_after = {staging_uuid for _, staging_uuid in snapshot.values()}
        replaced_by_name = {stages[table]: old for table, (old, _) in snapshot.items()}
        await self._cleanup_staging(
            created_staging,
            protected_uuids=live_uuids_after,
            expected_uuids=replaced_by_name,
        )
        return published

    async def _recover(
        self,
        plan: PublishPlan,
        stages: dict[str, str],
        snapshot: dict[str, tuple[UUID, UUID]],
        exchanges: list[str],
    ) -> None:
        """Fence the staging tables, swap each live table back by UUID, then drop the new build.

        An EXCHANGE whose answer was lost may still land later. Renaming its staging table first
        makes it fail for want of that table, so the UUIDs read afterwards are final.
        """
        held = dict(stages)
        state: dict[str, UUID | None] = {}
        problem = ""
        try:
            # The last round only fences and reads, so the state reported is never older than a
            # rollback.
            for round_ in range(RECOVERY_ROUNDS + 1):
                state = {}
                held, state, unfenced = await self._fence(held)
                if unfenced:
                    problem = (
                        f"could not fence {', '.join(unfenced)}; an unanswered RENAME may still "
                        "move them to the fenced names logged"
                    )
                    break
                swapped = [s for s in plan.tables if state[s.table] != snapshot[s.table][0]]
                if not swapped:
                    await self._drop_new_build(held, state, snapshot)
                    return
                if round_ == RECOVERY_ROUNDS:
                    problem = f"rollback did not settle in {RECOVERY_ROUNDS} rounds"
                    break
                for spec in swapped:
                    old, new = snapshot[spec.table]
                    if (state[spec.table], state[held[spec.table]]) != (new, old):
                        raise PublishRefused(f"{spec.table} holds neither build in place")
                for spec in reversed(swapped):
                    exchanges.append(str(uuid4()))
                    try:
                        await self._client.post(
                            exchange_statement(spec.table, held[spec.table]),
                            query_id=exchanges[-1],
                        )
                    except Exception:
                        log.warning(
                            "Rollback EXCHANGE %s of %s unanswered; fencing again",
                            exchanges[-1],
                            spec.table,
                            exc_info=True,
                        )
        except Exception as exc:
            problem = str(exc)

        def seen(name: str) -> str:
            return str(state[name] or "missing") if name in state else "unknown, see log"

        message = (
            f"Live duplicate tables may hold mixed builds; recover by hand ({problem}). "
            + "; ".join(
                f"{spec.table}: restore UUID {snapshot[spec.table][0]}, failed build UUID "
                f"{snapshot[spec.table][1]}, live now {seen(spec.table)}, "
                f"counterpart table {held[spec.table]} ({seen(held[spec.table])})"
                for spec in plan.tables
            )
            + f". EXCHANGE query_ids: {', '.join(exchanges)}"
        )
        log.error(message)
        raise PublishUnrecovered(message)

    async def _fence(
        self, held: dict[str, str]
    ) -> tuple[dict[str, str], dict[str, UUID | None], list[str]]:
        """Rename each table holding a counterpart to a fresh name, then read what exists.

        Returns the name each counterpart has now, the UUIDs of the live tables and of those
        names (``None`` when missing), and the names that could not be fenced.
        """
        fenced = {
            table: f"{name.split(FENCE)[0]}{FENCE}{uuid4().hex[:NAME_HEX]}"
            for table, name in held.items()
        }
        log.warning("Fencing %s", ", ".join(f"{held[t]} -> {fenced[t]}" for t in held))
        for table, name in held.items():
            try:
                await self._client.post(
                    f"RENAME TABLE {identifier(name)} TO {identifier(fenced[table])}"
                )
            except Exception:
                log.warning("RENAME of %s unanswered", name, exc_info=True)
        state = await self._uuids([*held, *held.values(), *fenced.values()])
        now = {t: fenced[t] if state[fenced[t]] is not None else held[t] for t in held}
        unfenced = [held[t] for t in held if state[held[t]] is not None or state[fenced[t]] is None]
        return now, {name: state[name] for name in [*held, *now.values()]}, unfenced

    async def _uuids(self, names: list[str]) -> dict[str, UUID | None]:
        found = await self._tables_info_retrying(names)
        return {name: _try_parse_nonzero_uuid(found.get(name, {}).get("uuid")) for name in names}

    async def _drop_new_build(
        self,
        held: dict[str, str],
        state: dict[str, UUID | None],
        snapshot: dict[str, tuple[UUID, UUID]],
    ) -> None:
        """Drop each fenced table only when it holds the failed build, never the restored one."""
        for table, name in held.items():
            if state[name] != snapshot[table][1]:
                log.error("Keeping %s: UUID %s is not the failed build", name, state[name])
                continue
            try:
                await self._client.post(drop_staging_statement(name))
            except Exception:
                log.warning("Failed to drop fenced table %s", name, exc_info=True)

    async def _preflight(self, plan: PublishPlan) -> set[UUID]:
        database = await self._client.rows(
            "SELECT engine FROM system.databases WHERE name = currentDatabase()"
        )
        if not database or database[0]["engine"] not in EXCHANGING_ENGINES:
            engine = database[0]["engine"] if database else "unknown"
            raise TableRejected(
                f"Duplicate publish requires an exchanging database engine (got {engine})"
            )
        await self._fence_leftovers()

        found = await self._tables_info([spec.table for spec in plan.tables])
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

        return live_uuids

    async def _fence_leftovers(self) -> None:
        """Rename every staging or fenced table left by earlier attempts, then require them empty.

        An unanswered EXCHANGE or RENAME of an earlier attempt or recovery may still target a
        leftover by name, even an empty one; after the rename it fails for want of that name, so
        the live tables read afterwards are final. The empty leftovers are dropped under their new
        names, which no earlier statement knows, so nothing can fill them before the DROP.
        """
        names = [str(row["name"]) for row in await self._leftovers()]
        if not names:
            return
        fenced, _, unfenced = await self._fence({name: name for name in names})
        rows = await self._leftovers()
        kept = [row for row in rows if str(row["name"]) not in fenced.values() or not _empty(row)]
        if unfenced or kept:
            listed = ", ".join(
                f"{row['name']} (UUID {row['uuid']}, {row.get('engine')}, "
                f"{row.get('total_rows')} rows)"
                for row in rows
            )
            raise PublishRefused(
                f"Leftover staging tables need a check by hand: {listed or 'none listed'}"
                + (f"; could not fence {', '.join(unfenced)}" if unfenced else "")
                + ". Non-empty ones may preserve pre-swap live tables; compare their UUIDs with "
                "the publish log and drop them by hand before retrying."
            )
        for row in rows:
            try:
                await self._client.post(drop_staging_statement(str(row["name"])))
            except Exception:
                log.warning("Failed to drop empty leftover %s", row["name"], exc_info=True)

    async def _snapshot_uuids(self, stages: dict[str, str]) -> dict[str, tuple[UUID, UUID]]:
        found = await self._tables_info([*stages, *stages.values()])
        snapshot: dict[str, tuple[UUID, UUID]] = {}
        seen: set[UUID] = set()
        for table, stage in stages.items():
            live_info = found.get(table)
            if live_info is None:
                raise TableRejected(f"Live table {table} missing before exchange")
            stage_info = found.get(stage)
            if stage_info is None:
                raise TableRejected(f"Staging table {stage} missing before exchange")
            live_uuid = _parse_nonzero_uuid(live_info.get("uuid"), table)
            stage_uuid = _parse_nonzero_uuid(stage_info.get("uuid"), stage)
            for candidate in (live_uuid, stage_uuid):
                if candidate in seen:
                    raise TableRejected(
                        f"Non-distinct table UUID {candidate} observed before exchange"
                    )
                seen.add(candidate)
            snapshot[table] = (live_uuid, stage_uuid)
        return snapshot

    async def _verify_post_swap(
        self,
        plan: PublishPlan,
        stages: dict[str, str],
        snapshot: dict[str, tuple[UUID, UUID]],
        loaded_counts: dict[str, int],
    ) -> tuple[PublishedTable, ...]:
        live_info = await self._tables_info_retrying([spec.table for spec in plan.tables])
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
                    staging_table=stages[spec.table],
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

    async def _load_parquet(self, spec: TablePublishSpec, stage: str) -> int:
        staging = identifier(stage)
        digest = hashlib.sha256()
        loaded = await self._client.written(
            f"INSERT INTO {staging} FORMAT Parquet",
            data=_stream_parquet(spec.parquet_path, digest.update),
        )
        if digest.hexdigest() != spec.sha256.lower():
            raise PublishRefused(
                f"{spec.parquet_path} changed after the audit gate validated it: streamed sha256 "
                f"{digest.hexdigest()}, expected {spec.sha256.lower()}"
            )
        return loaded

    async def _verify_staged(
        self, spec: TablePublishSpec, stage: str, plan: PublishPlan, loaded_rows: int
    ) -> None:
        if loaded_rows != spec.expected_rows:
            raise PublishRefused(
                f"Staged load count mismatch on {stage}: "
                f"ClickHouse wrote {loaded_rows} rows, expected {spec.expected_rows}"
            )
        staging = identifier(stage)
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
                f"Post-load count mismatch on {stage}: "
                f"found {total_rows}, expected {spec.expected_rows}"
            )
        if int(row["bad_build_id"]) > 0:
            raise PublishRefused(
                f"Post-load check failed on {stage}: "
                f"{row['bad_build_id']} row(s) have empty or mismatched build_id"
            )
        if int(row["bad_rule_version"]) > 0:
            raise PublishRefused(
                f"Post-load check failed on {stage}: "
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
                    f"Post-load check failed on {stage}: "
                    f"{g['duplicate_corpusids']} duplicate corpusid(s)"
                )
            if int(g["non_sure_rows"]) > 0:
                raise PublishRefused(
                    f"Post-load check failed on {stage}: "
                    f"{g['non_sure_rows']} row(s) have tier != 'sure'"
                )
            if int(g["inconsistent_hidden"]) > 0:
                raise PublishRefused(
                    f"Post-load check failed on {stage}: "
                    f"{g['inconsistent_hidden']} row(s) violate "
                    "is_hidden == (corpusid != record_keep)"
                )
            if int(g["hidden_rows"]) != plan.hidden_records:
                raise PublishRefused(
                    f"Post-load check failed on {stage}: "
                    f"found {g['hidden_rows']} hidden rows, expected {plan.hidden_records}"
                )

    async def _materialize_projections(self, spec: TablePublishSpec, stage: str) -> None:
        if not spec.materialize_projections:
            return
        for projection in spec.materialize_projections:
            await self._client.post(materialize_projection_statement(stage, projection))
        pending = await self._client.rows(
            "SELECT count() AS pending FROM system.mutations "
            "WHERE database = currentDatabase() AND table = {staging:String} AND NOT is_done",
            staging=stage,
        )
        if pending and int(pending[0]["pending"]) > 0:
            raise PublishRefused(
                f"Projection materialization left {pending[0]['pending']} unfinished mutation(s) "
                f"on {stage}"
            )

    async def _tables_info_retrying(self, names: list[str]) -> dict[str, dict[str, Any]]:
        for attempt in range(TABLES_READ_RETRIES):
            try:
                return await self._tables_info_once(names)
            except TableUnavailable:
                log.warning("system.tables read failed; retrying", exc_info=True)
                await asyncio.sleep(self._poll_seconds * min(2**attempt, TABLES_READ_MAX_BACKOFF))
        return await self._tables_info_once(names)

    async def _tables_info_once(self, names: list[str]) -> dict[str, dict[str, Any]]:
        try:
            async with asyncio.timeout(TABLES_READ_TIMEOUT_SECONDS):
                return await self._tables_info(names)
        except TimeoutError as exc:
            raise TableUnavailable(
                f"system.tables read took over {TABLES_READ_TIMEOUT_SECONDS:g} s"
            ) from exc

    async def _tables_info(self, names: list[str]) -> dict[str, dict[str, Any]]:
        array_param = "[" + ", ".join(literal(name) for name in names) + "]"
        rows = await self._client.rows(
            "SELECT name, engine, uuid, total_rows, create_table_query FROM system.tables "
            "WHERE database = currentDatabase() AND has({names:Array(String)}, name)",
            names=array_param,
        )
        return {str(row["name"]): row for row in rows}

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
            current = await self._tables_info_retrying(staging_tables)
        except BaseException as exc:
            log.error(
                "Cannot verify staging table UUIDs in system.tables; skipping cleanup of %s, "
                "and the next publish refuses while any of them holds rows",
                ", ".join(staging_tables),
                exc_info=True,
            )
            if not isinstance(exc, Exception):
                raise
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
                log.error(
                    "Failed to drop staging table %s (UUID %s) during cleanup; if it holds rows, "
                    "the next publish refuses until it is dropped by hand",
                    name,
                    cur_uuid,
                    exc_info=True,
                )

    async def _leftovers(self) -> list[dict[str, Any]]:
        return await self._client.rows(
            "SELECT name, engine, uuid, total_rows FROM system.tables "
            "WHERE database = currentDatabase() AND match(name, {pattern:String})",
            pattern=LEFTOVER_REGEX,
        )
