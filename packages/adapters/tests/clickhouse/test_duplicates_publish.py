"""Unit tests for ClickHouseDuplicatePublisher staging, checks, UUID-safe swap, and rollback."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from collections.abc import AsyncIterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest

from openknowledge_adapters.clickhouse.client import ClickHouseClient
from openknowledge_adapters.clickhouse.duplicates_publish import (
    RECOVERY_ROUNDS,
    ClickHouseDuplicatePublisher,
)
from openknowledge_core.duplicates.errors import PublishRefused, PublishUnrecovered
from openknowledge_core.duplicates.models import (
    DuplicateTableName,
    PublishPlan,
    TablePublishSpec,
)
from openknowledge_core.ingestion.errors import TableRejected, TableUnavailable

_DROP_RE = re.compile(r"^DROP TABLE IF EXISTS `([^`]+)` SYNC$")
_CREATE_RE = re.compile(r"^CREATE TABLE `([^`]+)` AS `([^`]+)`$")
_EXCHANGE_RE = re.compile(r"^EXCHANGE TABLES `([^`]+)` AND `([^`]+)`$")
_RENAME_RE = re.compile(r"^RENAME TABLE `([^`]+)` TO `([^`]+)`$")


class _FakeResponse:
    def __init__(self, written_rows: int = 0) -> None:
        self.headers = {"X-ClickHouse-Summary": json.dumps({"written_rows": str(written_rows)})}


@dataclass
class _TableEntry:
    uuid: UUID
    total_rows: int
    build_ids: tuple[int, ...]
    create_table_query: str
    engine: str = "MergeTree"


class _FakeClickHouseClient:
    """Stateful ClickHouse HTTP fake that models table UUIDs, EXCHANGE TABLES, and failures."""

    def __init__(
        self,
        *,
        db_engine: str = "Atomic",
        missing_tables: set[str] | None = None,
        missing_projection: bool = False,
        fail_exchange_on: str | None = None,
        lost_response_exchange_on: str | None = None,
        late_exchange_on: str | None = None,
        late_lands_before: str | None = None,
        fail_rollback_on: str | None = None,
        fail_rollbacks: int = 99,
        failed_rename_on: str | None = None,
        unanswered_renames: int = 0,
        unanswered_rollback_on: str | None = None,
        unanswered_rollback_applies: bool = True,
        system_tables_outage: int = 0,
        post_swap_row_mismatch_on: str | None = None,
        bad_build_id_on: str | None = None,
        duplicate_corpusids: int = 0,
        non_sure_rows: int = 0,
        live_build_ids: dict[str, tuple[int, ...]] | None = None,
        extra_tables: dict[str, _TableEntry] | None = None,
    ) -> None:
        self.db_engine = db_engine
        self.missing_tables = missing_tables or set()
        self.missing_projection = missing_projection
        self.fail_exchange_on = fail_exchange_on
        self.lost_response_exchange_on = lost_response_exchange_on
        # The EXCHANGE on this table raises at once and is sent again by the server just before
        # the first query starting with late_lands_before, or only when land_late() is called.
        self.late_exchange_on = late_exchange_on
        self.late_lands_before = late_lands_before
        self.late: list[tuple[str, str]] = []
        self.late_results: list[bool] = []
        self.gate: asyncio.Event | None = None
        self.gate_entered = asyncio.Event()
        self.fail_rollback_on = fail_rollback_on
        self.fail_rollbacks = fail_rollbacks
        # A RENAME of a table starting with failed_rename_on fails; the first unanswered_renames
        # RENAMEs run but lose their answer.
        self.failed_rename_on = failed_rename_on
        self.unanswered_renames = unanswered_renames
        self.unanswered_rollback_on = unanswered_rollback_on
        self.unanswered_rollback_applies = unanswered_rollback_applies
        # How many system.tables reads fail once the first EXCHANGE has run.
        self.system_tables_outage = system_tables_outage
        self.post_swap_row_mismatch_on = post_swap_row_mismatch_on
        self.bad_build_id_on = bad_build_id_on
        self.duplicate_corpusids = duplicate_corpusids
        self.non_sure_rows = non_sure_rows
        self.queries: list[str] = []
        self.query_ids: list[tuple[str, str | None]] = []
        self.dropped_uuids: list[tuple[str, UUID]] = []
        self.loaded_payloads: dict[str, bytes] = {}
        self._next_uuid = 100
        self._in_rollback = False
        self._exchange_calls = 0
        self._stage_rows = {"paper_groups": 10, "paper_links": 4, "paper_flags": 2}
        self.tables: dict[str, _TableEntry] = {}
        default_live_builds = live_build_ids or {
            "paper_groups": (20261101,),
            "paper_links": (20261101,),
            "paper_flags": (20261101,),
        }
        for idx, name in enumerate(("paper_groups", "paper_links", "paper_flags"), 10):
            if name in self.missing_tables:
                continue
            create_sql = (
                "CREATE TABLE paper_groups (corpusid UInt64, "
                "PROJECTION by_work (SELECT * ORDER BY (work_group, corpusid)))"
                if (name == "paper_groups" and not self.missing_projection)
                else f"CREATE TABLE {name} (corpusid UInt64)"
            )
            builds = default_live_builds.get(name, ())
            self.tables[name] = _TableEntry(
                uuid=UUID(int=idx),
                total_rows=5 if builds else 0,
                build_ids=builds,
                create_table_query=create_sql,
            )
        if extra_tables:
            self.tables.update(extra_tables)

    def land_late(self) -> None:
        """Run every late EXCHANGE as the server would: it fails if either table is gone."""
        for live, staging in self.late:
            landed = live in self.tables and staging in self.tables
            if landed:
                self.tables[live], self.tables[staging] = self.tables[staging], self.tables[live]
            self.late_results.append(landed)
        self.late.clear()

    def _before(self, query: str) -> None:
        self.queries.append(query)
        if self.late_lands_before is not None and query.startswith(self.late_lands_before):
            self.land_late()

    def _alloc_uuid(self) -> UUID:
        self._next_uuid += 1
        return UUID(int=self._next_uuid)

    async def rows(
        self, query: str, *, query_id: str | None = None, **parameters: str
    ) -> list[dict[str, Any]]:
        self._before(query)
        if "FROM system.databases" in query:
            return [{"engine": self.db_engine}]
        if "FROM system.tables" in query and "match(name," in query:
            pattern = re.compile(parameters["pattern"])
            return [
                {
                    "name": name,
                    "engine": entry.engine,
                    "uuid": str(entry.uuid),
                    # Like ClickHouse, only MergeTree tables report a row count here.
                    "total_rows": entry.total_rows if entry.engine == "MergeTree" else None,
                }
                for name, entry in self.tables.items()
                if pattern.match(name)
            ]
        if "FROM system.tables" in query:
            if self.system_tables_outage and self._exchange_calls > 0:
                self.system_tables_outage -= 1
                raise TableUnavailable("simulated system.tables outage")
            names_param = parameters.get("names", "")
            requested = set(re.findall(r"'([^']+)'", names_param))
            out: list[dict[str, Any]] = []
            for name, entry in self.tables.items():
                if requested and name not in requested:
                    continue
                total_rows = entry.total_rows
                if (
                    self.post_swap_row_mismatch_on == name
                    and self._exchange_calls >= 3
                    and not self._in_rollback
                ):
                    total_rows = entry.total_rows + 1
                out.append(
                    {
                        "name": name,
                        "engine": entry.engine,
                        "uuid": str(entry.uuid),
                        "total_rows": total_rows,
                        "create_table_query": entry.create_table_query,
                    }
                )
            return out
        if "FROM system.mutations" in query:
            return [{"pending": 0}]
        if "min(build_id)" in query:
            table = query.split("FROM ")[-1].strip().strip("`")
            entry = self.tables[table]
            if not entry.build_ids:
                return [{"total_rows": 0, "min_build_id": 0, "max_build_id": 0}]
            return [
                {
                    "total_rows": entry.total_rows,
                    "min_build_id": min(entry.build_ids),
                    "max_build_id": max(entry.build_ids),
                }
            ]
        if "duplicate_corpusids" in query:
            return [
                {
                    "duplicate_corpusids": self.duplicate_corpusids,
                    "non_sure_rows": self.non_sure_rows,
                    "inconsistent_hidden": 0,
                    "hidden_rows": 3,
                }
            ]
        if "bad_build_id" in query:
            table = query.split("FROM ")[-1].strip().strip("`")
            return [
                {
                    "total_rows": self._stage_rows[table.split("__stage_")[0]],
                    "bad_build_id": int(table.split("__stage_")[0] == self.bad_build_id_on),
                    "bad_rule_version": 0,
                }
            ]
        raise AssertionError(f"Unexpected rows() query: {query}")

    async def written(
        self,
        query: str,
        *,
        data: str | bytes | AsyncIterable[bytes] | None = None,
        query_id: str | None = None,
        **parameters: str,
    ) -> int:
        self.queries.append(query)
        table = query.split()[2].strip("`")
        if data is not None and not isinstance(data, (str, bytes)):
            chunks = [chunk async for chunk in data]
            self.loaded_payloads[table] = b"".join(chunks)
        count = self._stage_rows[table.split("__stage_")[0]]
        entry = self.tables[table]
        entry.total_rows = count
        entry.build_ids = (20261207,)
        return count

    async def post(
        self,
        query: str,
        *,
        data: str | bytes | AsyncIterable[bytes] | None = None,
        query_id: str | None = None,
        **parameters: str,
    ) -> _FakeResponse:
        self._before(query)
        self.query_ids.append((query, query_id))
        if m := _DROP_RE.match(query):
            name = m.group(1)
            if name in self.tables:
                self.dropped_uuids.append((name, self.tables[name].uuid))
                del self.tables[name]
            return _FakeResponse()
        if m := _CREATE_RE.match(query):
            staging, live = m.group(1), m.group(2)
            self.tables[staging] = _TableEntry(
                uuid=self._alloc_uuid(),
                total_rows=0,
                build_ids=(),
                create_table_query=self.tables[live].create_table_query,
            )
            return _FakeResponse()
        if m := _RENAME_RE.match(query):
            source, target = m.group(1), m.group(2)
            if self.gate is not None:
                self.gate_entered.set()
                await self.gate.wait()
            failed = self.failed_rename_on is not None and source.startswith(self.failed_rename_on)
            if failed or source not in self.tables or target in self.tables:
                raise TableRejected(f"cannot rename {source} to {target}")
            self.tables[target] = self.tables.pop(source)
            if self.unanswered_renames:
                self.unanswered_renames -= 1
                raise TableUnavailable("simulated lost RENAME answer")
            return _FakeResponse()
        if m := _EXCHANGE_RE.match(query):
            live, staging = m.group(1), m.group(2)
            assert query_id is not None
            if live not in self.tables or staging not in self.tables:
                raise TableRejected(f"unknown table in {query}")
            self._exchange_calls += 1
            if self._in_rollback and self.fail_rollback_on == live and self.fail_rollbacks:
                self.fail_rollbacks -= 1
                raise TableUnavailable(f"simulated rollback failure on {live}")
            if self._in_rollback and self.unanswered_rollback_on == live:
                self.unanswered_rollback_on = None
                if not self.unanswered_rollback_applies:
                    self.late.append((live, staging))
                    raise TableUnavailable("simulated rollback still in flight")
                self.tables[live], self.tables[staging] = self.tables[staging], self.tables[live]
                raise TableUnavailable("simulated lost rollback answer")
            if not self._in_rollback and self.fail_exchange_on == live:
                self._in_rollback = True
                raise TableRejected("simulated exchange failure")
            if not self._in_rollback and self.late_exchange_on == live:
                self._in_rollback = True
                self.late.append((live, staging))
                raise TableUnavailable("simulated read timeout while EXCHANGE still in flight")
            # Perform the actual atomic swap on the server
            self.tables[live], self.tables[staging] = self.tables[staging], self.tables[live]
            if not self._in_rollback and self.lost_response_exchange_on == live:
                self._in_rollback = True
                raise TableUnavailable("simulated read timeout after server-side EXCHANGE")
            return _FakeResponse()
        return _FakeResponse()


def _publisher(fake: _FakeClickHouseClient) -> ClickHouseDuplicatePublisher:
    return ClickHouseDuplicatePublisher(fake, poll_seconds=0.0)  # type: ignore[arg-type]


def _assert_pre_swap_live_restored(
    fake: _FakeClickHouseClient, pre_live_uuids: dict[str, UUID]
) -> None:
    for name, expected_uuid in pre_live_uuids.items():
        assert fake.tables[name].uuid == expected_uuid
    assert not any(uuid in pre_live_uuids.values() for _, uuid in fake.dropped_uuids)
    assert not any("__stage_" in name for name in fake.tables)


def _make_plan(tmp_path: Path) -> PublishPlan:
    specs: list[TablePublishSpec] = []
    targets: tuple[tuple[DuplicateTableName, int], ...] = (
        ("paper_groups", 10),
        ("paper_links", 4),
        ("paper_flags", 2),
    )
    for table, count in targets:
        path = tmp_path / f"{table}.parquet"
        payload = b"PAR1DATA" + table.encode() + b"PAR1"
        path.write_bytes(payload)
        specs.append(
            TablePublishSpec(
                table=table,
                staging_prefix=f"{table}__stage_20261207",
                parquet_path=path,
                sha256=hashlib.sha256(payload).hexdigest(),
                expected_rows=count,
                materialize_projections=("by_work",) if table == "paper_groups" else (),
            )
        )
    return PublishPlan(
        export_id="20261207",
        build_id=20261207,
        rule_version="v2.2",
        manifest_sha256="a" * 64,
        approved_hide_passes=("P1",),
        hidden_records=3,
        tables=tuple(specs),
    )


async def test_publisher_stages_verifies_materializes_swaps_and_cleans_up(tmp_path: Path) -> None:
    def empty(name: str, uuid: int) -> _TableEntry:
        return _TableEntry(UUID(int=uuid), 0, (), f"CREATE TABLE {name} (corpusid UInt64)")

    stale = "paper_groups__stage_20261101_0a1b2c3d"
    fenced = "paper_links__stage_20261101_0a1b2c3d__fenced_0123456789ab"
    fake = _FakeClickHouseClient(
        extra_tables={stale: empty(stale, 901), fenced: empty(fenced, 902)}
    )
    # A killed attempt's unanswered EXCHANGE still targets the empty stale table.
    fake.late.append(("paper_groups", stale))
    plan = _make_plan(tmp_path)

    published = await _publisher(fake).publish(plan)
    fake.land_late()

    assert [p.table for p in published] == ["paper_groups", "paper_links", "paper_flags"]
    assert [p.live_rows for p in published] == [10, 4, 2]
    assert published[0].projections_materialized == ("by_work",)
    stages = [p.staging_table for p in published]
    assert set(fake.loaded_payloads) == set(stages)
    assert all(
        stage.startswith(spec.staging_prefix + "_") and stage[-17] == "_"
        for stage, spec in zip(stages, plan.tables, strict=True)
    )
    assert len({stage[-16:] for stage in stages}) == 1

    # Projection materialization precedes every EXCHANGE TABLES
    mat_idx = fake.queries.index(
        f"ALTER TABLE `{stages[0]}` MATERIALIZE PROJECTION `by_work` SETTINGS mutations_sync = 1"
    )
    first_exchange_idx = next(
        i for i, q in enumerate(fake.queries) if q.startswith("EXCHANGE TABLES ")
    )
    assert mat_idx < first_exchange_idx
    # Preflight fences both empty leftovers before dropping them, so the late EXCHANGE fails.
    assert fake.late_results == [False]
    assert {UUID(int=901), UUID(int=902)} <= {uuid for _, uuid in fake.dropped_uuids}
    assert published[0].table_uuid == fake.tables["paper_groups"].uuid
    assert not any("__stage_" in name for name in fake.tables)


async def test_publisher_rolls_back_earlier_exchanges_on_partial_swap_failure(
    tmp_path: Path,
) -> None:
    fake = _FakeClickHouseClient(fail_exchange_on="paper_links")
    pre_live_uuids = {name: fake.tables[name].uuid for name in fake.tables}

    with pytest.raises(TableRejected, match="simulated exchange failure"):
        await _publisher(fake).publish(_make_plan(tmp_path))

    exchanges = [q.split("`")[1::2] for q in fake.queries if q.startswith("EXCHANGE TABLES ")]
    assert [live for live, _ in exchanges] == ["paper_groups", "paper_links", "paper_groups"]
    assert exchanges[0][1].startswith("paper_groups__stage_20261207_")
    assert "__fenced_" in exchanges[2][1]
    _assert_pre_swap_live_restored(fake, pre_live_uuids)


@pytest.mark.parametrize("unanswered_renames", [0, 2])
async def test_publisher_reconciles_lost_response_exchange_by_uuid_and_never_drops_old_live(
    tmp_path: Path, unanswered_renames: int
) -> None:
    """An EXCHANGE that ran on the server but lost its answer is rolled back with the others.

    A fencing RENAME that ran but lost its answer is confirmed from system.tables.
    """
    fake = _FakeClickHouseClient(
        lost_response_exchange_on="paper_links", unanswered_renames=unanswered_renames
    )
    pre_live_uuids = {name: fake.tables[name].uuid for name in fake.tables}

    with pytest.raises(TableUnavailable, match="simulated read timeout"):
        await _publisher(fake).publish(_make_plan(tmp_path))

    rollbacks = [q.split("`")[1] for q in fake.queries if q.startswith("EXCHANGE TABLES ")][2:]
    assert rollbacks == ["paper_links", "paper_groups"]
    _assert_pre_swap_live_restored(fake, pre_live_uuids)


@pytest.mark.parametrize("lands_before", ["RENAME TABLE", "DROP TABLE", None])
async def test_publisher_fences_a_late_exchange_before_deciding(
    tmp_path: Path, lands_before: str | None
) -> None:
    """A lost EXCHANGE may reach the server at any later point, even after recovery ended.

    Landing before the fence, it is rolled back; landing after it, it fails for want of the
    staging table. Either way the pre-swap live data survives.
    """
    fake = _FakeClickHouseClient(late_exchange_on="paper_links", late_lands_before=lands_before)
    pre_live_uuids = {name: fake.tables[name].uuid for name in fake.tables}

    with pytest.raises(TableUnavailable, match="still in flight"):
        await _publisher(fake).publish(_make_plan(tmp_path))
    fake.land_late()

    assert fake.late_results == [lands_before == "RENAME TABLE"]
    _assert_pre_swap_live_restored(fake, pre_live_uuids)


@pytest.mark.parametrize("applies", [True, False])
async def test_publisher_fences_an_unanswered_rollback_exchange(
    tmp_path: Path, applies: bool
) -> None:
    fake = _FakeClickHouseClient(
        lost_response_exchange_on="paper_flags",
        unanswered_rollback_on="paper_links",
        unanswered_rollback_applies=applies,
        late_lands_before="DROP TABLE",
    )
    pre_live_uuids = {name: fake.tables[name].uuid for name in fake.tables}

    with pytest.raises(TableUnavailable, match="simulated read timeout"):
        await _publisher(fake).publish(_make_plan(tmp_path))
    fake.land_late()

    assert fake.late_results == ([] if applies else [False])
    _assert_pre_swap_live_restored(fake, pre_live_uuids)


async def test_publisher_recovery_outlasts_repeated_cancellation(tmp_path: Path) -> None:
    fake = _FakeClickHouseClient(lost_response_exchange_on="paper_links")
    fake.gate = asyncio.Event()
    pre_live_uuids = {name: fake.tables[name].uuid for name in fake.tables}
    task = asyncio.create_task(_publisher(fake).publish(_make_plan(tmp_path)))

    await fake.gate_entered.wait()
    for _ in range(2):
        task.cancel()
        await asyncio.sleep(0)
    assert not task.done()
    fake.gate.set()

    with pytest.raises(asyncio.CancelledError):
        await task
    _assert_pre_swap_live_restored(fake, pre_live_uuids)


async def test_publisher_refuses_parquet_changed_after_validation(tmp_path: Path) -> None:
    fake = _FakeClickHouseClient()
    plan = _make_plan(tmp_path)
    plan.tables[1].parquet_path.write_bytes(b"PAR1TAMPERED PAR1")

    with pytest.raises(PublishRefused, match="changed after the audit gate"):
        await _publisher(fake).publish(plan)

    assert not any(q.startswith("EXCHANGE TABLES ") for q in fake.queries)
    assert not any("__stage_" in name for name in fake.tables)


@pytest.mark.parametrize(
    ("kwargs", "problem"),
    [
        (
            {"lost_response_exchange_on": "paper_links", "fail_rollback_on": "paper_links"},
            "rollback did not settle in 4 rounds",
        ),
        (
            {"lost_response_exchange_on": "paper_links", "failed_rename_on": "paper_links__"},
            "could not fence paper_links__stage_20261207_",
        ),
        (
            {"lost_response_exchange_on": "paper_groups", "system_tables_outage": 10_000},
            "simulated system.tables outage",
        ),
    ],
)
async def test_publisher_reports_unrecovered_live_tables_and_keeps_every_copy(
    tmp_path: Path, kwargs: dict[str, Any], problem: str
) -> None:
    fake = _FakeClickHouseClient(**kwargs)
    pre_live_uuids = {name: fake.tables[name].uuid for name in fake.tables}

    with pytest.raises(PublishUnrecovered, match="may hold mixed builds") as raised:
        await _publisher(fake).publish(_make_plan(tmp_path))

    assert isinstance(raised.value.__cause__, TableUnavailable)
    message = str(raised.value)
    assert problem in message
    exchange_ids = [qid for query, qid in fake.query_ids if query.startswith("EXCHANGE TABLES ")]
    assert exchange_ids
    assert all(qid is not None and qid in message for qid in exchange_ids)
    assert all(str(uuid) in message for uuid in pre_live_uuids.values())
    assert not any(uuid in pre_live_uuids.values() for _, uuid in fake.dropped_uuids)
    held = {entry.uuid for entry in fake.tables.values()}
    assert set(pre_live_uuids.values()) <= held
    if "outage" not in problem:
        # The message names where every counterpart sits now, not where it sat before.
        assert all(
            f"{name} ({entry.uuid})" in message
            for name, entry in fake.tables.items()
            if "__stage_" in name
        )


async def test_publisher_recovers_when_only_the_last_rollback_round_succeeds(
    tmp_path: Path,
) -> None:
    fake = _FakeClickHouseClient(
        lost_response_exchange_on="paper_links",
        fail_rollback_on="paper_links",
        fail_rollbacks=RECOVERY_ROUNDS - 1,
    )
    pre_live_uuids = {name: fake.tables[name].uuid for name in fake.tables}

    with pytest.raises(TableUnavailable, match="simulated read timeout"):
        await _publisher(fake).publish(_make_plan(tmp_path))

    _assert_pre_swap_live_restored(fake, pre_live_uuids)


async def test_publisher_post_swap_row_count_mismatch_rolls_back_all_swaps(
    tmp_path: Path,
) -> None:
    fake = _FakeClickHouseClient(post_swap_row_mismatch_on="paper_flags")
    pre_live_uuids = {name: fake.tables[name].uuid for name in fake.tables}
    publisher = _publisher(fake)
    plan = _make_plan(tmp_path)

    with pytest.raises(PublishRefused, match="Post-swap live row count mismatch on paper_flags"):
        await publisher.publish(plan)

    rollbacks = [q.split("`")[1] for q in fake.queries if q.startswith("EXCHANGE TABLES ")][3:]
    assert rollbacks == ["paper_flags", "paper_links", "paper_groups"]
    _assert_pre_swap_live_restored(fake, pre_live_uuids)


async def test_publisher_post_swap_check_rides_out_a_system_tables_outage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sleeps: list[float] = []

    async def record(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr(asyncio, "sleep", record)
    fake = _FakeClickHouseClient(system_tables_outage=10)
    publisher = ClickHouseDuplicatePublisher(fake, poll_seconds=1.0)  # type: ignore[arg-type]

    published = await publisher.publish(_make_plan(tmp_path))

    assert [p.table_uuid for p in published] == [fake.tables[p.table].uuid for p in published]
    assert sleeps == [1, 2, 4, 8, 16, 30, 30, 30, 30, 30]


async def test_publisher_preflight_refuses_mixed_live_builds_and_leftover_staging(
    tmp_path: Path,
) -> None:
    # 1. Mixed live build_ids (left by an unrecovered mid-exchange crash)
    mixed = _FakeClickHouseClient(
        live_build_ids={
            "paper_groups": (20261207,),
            "paper_links": (20261101,),
            "paper_flags": (20261101,),
        }
    )
    plan = _make_plan(tmp_path)
    with pytest.raises(PublishRefused, match="mixed build_ids"):
        await _publisher(mixed).publish(plan)
    assert not any(q.startswith("DROP TABLE") for q in mixed.queries)

    # 2. A leftover staging or fenced table holding data may be a preserved pre-swap live table
    for leftover in (
        "paper_groups__stage_20261207_0a1b2c3d",
        "paper_links__stage_20261101_0a1b2c3d__fenced_0123456789ab",
    ):
        preserved = _FakeClickHouseClient(
            extra_tables={
                leftover: _TableEntry(
                    UUID(int=777), 10, (20261101,), f"CREATE TABLE {leftover} (corpusid UInt64)"
                )
            }
        )
        with pytest.raises(PublishRefused, match="Leftover staging tables") as refused:
            await _publisher(preserved).publish(plan)
        kept = [name for name, entry in preserved.tables.items() if entry.uuid == UUID(int=777)]
        assert kept[0].startswith(leftover.split("__fenced_")[0] + "__fenced_")
        assert f"{kept[0]} (UUID {UUID(int=777)}, MergeTree, 10 rows)" in str(refused.value)
        assert not any(q.startswith(("CREATE TABLE", "DROP TABLE")) for q in preserved.queries)

    # 3. A non-MergeTree leftover reports no row count, so it is not known empty and is kept
    leftover = "paper_flags__stage_20261207_0a1b2c3d"
    odd = _FakeClickHouseClient(
        extra_tables={
            leftover: _TableEntry(
                UUID(int=778), 1, (), f"CREATE TABLE {leftover} (corpusid UInt64)", "TinyLog"
            )
        }
    )
    with pytest.raises(PublishRefused, match=r"TinyLog, None rows"):
        await _publisher(odd).publish(plan)
    assert not any(q.startswith("DROP TABLE") for q in odd.queries)


async def test_publisher_cleans_up_staging_and_never_swaps_on_sanity_failure(
    tmp_path: Path,
) -> None:
    fake = _FakeClickHouseClient(bad_build_id_on="paper_links")
    pre_live_uuids = {name: fake.tables[name].uuid for name in fake.tables}
    publisher = _publisher(fake)
    plan = _make_plan(tmp_path)

    with pytest.raises(PublishRefused, match="bad_build_id|empty or mismatched build_id"):
        await publisher.publish(plan)

    assert not any(q.startswith("EXCHANGE TABLES ") for q in fake.queries)
    assert not any("__stage_" in name for name in fake.tables)
    assert not any(uuid in pre_live_uuids.values() for _, uuid in fake.dropped_uuids)


@pytest.mark.parametrize(
    ("kwargs", "exc", "match"),
    [
        ({"db_engine": "Memory"}, TableRejected, "exchanging database engine"),
        ({"missing_tables": {"paper_flags"}}, TableRejected, "paper_flags does not exist"),
        ({"missing_projection": True}, TableRejected, "PROJECTION by_work"),
        ({"duplicate_corpusids": 2}, PublishRefused, "duplicate corpusid"),
        ({"non_sure_rows": 1}, PublishRefused, "tier != 'sure'"),
    ],
)
async def test_publisher_preflight_and_integrity_refusals(
    tmp_path: Path, kwargs: dict[str, Any], exc: type[Exception], match: str
) -> None:
    fake = _FakeClickHouseClient(**kwargs)
    publisher = _publisher(fake)
    plan = _make_plan(tmp_path)
    with pytest.raises(exc, match=match):
        await publisher.publish(plan)
    assert not any(q.startswith("EXCHANGE TABLES ") for q in fake.queries)


def test_publisher_accepts_clickhouse_client_type() -> None:
    assert ClickHouseDuplicatePublisher.__init__.__annotations__["client"] in (
        "ClickHouseClient",
        ClickHouseClient,
    )
