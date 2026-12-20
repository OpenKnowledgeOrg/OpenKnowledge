"""Unit tests for ClickHouseDuplicatePublisher staging, checks, UUID-safe swap, and rollback."""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest

from openknowledge_adapters.clickhouse.client import ClickHouseClient
from openknowledge_adapters.clickhouse.duplicates_publish import ClickHouseDuplicatePublisher
from openknowledge_core.duplicates.errors import PublishRefused
from openknowledge_core.duplicates.models import (
    DuplicateTableName,
    PublishPlan,
    TablePublishSpec,
)
from openknowledge_core.ingestion.errors import TableRejected, TableUnavailable

_DROP_RE = re.compile(r"^DROP TABLE IF EXISTS `([^`]+)` SYNC$")
_CREATE_RE = re.compile(r"^CREATE TABLE `([^`]+)` AS `([^`]+)`$")
_EXCHANGE_RE = re.compile(r"^EXCHANGE TABLES `([^`]+)` AND `([^`]+)`$")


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
        fail_rollback_on: str | None = None,
        fail_system_tables_after_exchange: bool = False,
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
        self.fail_rollback_on = fail_rollback_on
        self.fail_system_tables_after_exchange = fail_system_tables_after_exchange
        self.post_swap_row_mismatch_on = post_swap_row_mismatch_on
        self.bad_build_id_on = bad_build_id_on
        self.duplicate_corpusids = duplicate_corpusids
        self.non_sure_rows = non_sure_rows
        self.queries: list[str] = []
        self.dropped_uuids: list[tuple[str, UUID]] = []
        self.loaded_payloads: dict[str, bytes] = {}
        self._next_uuid = 100
        self._in_rollback = False
        self._exchange_calls = 0
        self._stage_rows = {
            "paper_groups__stage_20261207": 10,
            "paper_links__stage_20261207": 4,
            "paper_flags__stage_20261207": 2,
        }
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

    def _alloc_uuid(self) -> UUID:
        self._next_uuid += 1
        return UUID(int=self._next_uuid)

    async def rows(
        self, query: str, *, query_id: str | None = None, **parameters: str
    ) -> list[dict[str, Any]]:
        self.queries.append(query)
        if "FROM system.databases" in query:
            return [{"engine": self.db_engine}]
        if "FROM system.tables" in query and "match(name," in query:
            pattern = re.compile(parameters["pattern"])
            return [
                {"name": name, "uuid": str(entry.uuid), "total_rows": entry.total_rows}
                for name, entry in self.tables.items()
                if pattern.match(name)
            ]
        if "FROM system.tables" in query:
            if self.fail_system_tables_after_exchange and self._exchange_calls > 0:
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
                    "total_rows": self._stage_rows[table],
                    "bad_build_id": 1 if table == self.bad_build_id_on else 0,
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
        count = self._stage_rows[table]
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
        self.queries.append(query)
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
        if m := _EXCHANGE_RE.match(query):
            live, staging = m.group(1), m.group(2)
            self._exchange_calls += 1
            if self._in_rollback and self.fail_rollback_on == live:
                raise TableUnavailable(f"simulated rollback failure on {live}")
            if not self._in_rollback and self.fail_exchange_on == live:
                self._in_rollback = True
                raise TableRejected("simulated exchange failure")
            # Perform the actual atomic swap on the server
            self.tables[live], self.tables[staging] = self.tables[staging], self.tables[live]
            if not self._in_rollback and self.lost_response_exchange_on == live:
                self._in_rollback = True
                raise TableUnavailable("simulated read timeout after server-side EXCHANGE")
            return _FakeResponse()
        return _FakeResponse()


def _make_plan(tmp_path: Path) -> PublishPlan:
    specs: list[TablePublishSpec] = []
    targets: tuple[tuple[DuplicateTableName, int], ...] = (
        ("paper_groups", 10),
        ("paper_links", 4),
        ("paper_flags", 2),
    )
    for table, count in targets:
        path = tmp_path / f"{table}.parquet"
        path.write_bytes(b"PAR1DATA" + table.encode() + b"PAR1")
        specs.append(
            TablePublishSpec(
                table=table,
                staging_table=f"{table}__stage_20261207",
                parquet_path=path,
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
    stale_empty = _TableEntry(
        uuid=UUID(int=901),
        total_rows=0,
        build_ids=(),
        create_table_query="CREATE TABLE paper_groups__stage_20261101 (corpusid UInt64)",
    )
    stale_non_empty = _TableEntry(
        uuid=UUID(int=902),
        total_rows=10,
        build_ids=(20261102,),
        create_table_query="CREATE TABLE paper_links__stage_20261102 (corpusid UInt64)",
    )
    fake = _FakeClickHouseClient(
        extra_tables={
            "paper_groups__stage_20261101": stale_empty,
            "paper_links__stage_20261102": stale_non_empty,
        }
    )
    publisher = ClickHouseDuplicatePublisher(fake)  # type: ignore[arg-type]
    plan = _make_plan(tmp_path)

    published = await publisher.publish(plan)

    assert [p.table for p in published] == ["paper_groups", "paper_links", "paper_flags"]
    assert [p.live_rows for p in published] == [10, 4, 2]
    assert published[0].projections_materialized == ("by_work",)
    assert set(fake.loaded_payloads) == {
        "paper_groups__stage_20261207",
        "paper_links__stage_20261207",
        "paper_flags__stage_20261207",
    }

    # Projection materialization precedes every EXCHANGE TABLES
    mat_idx = fake.queries.index(
        "ALTER TABLE `paper_groups__stage_20261207` "
        "MATERIALIZE PROJECTION `by_work` SETTINGS mutations_sync = 1"
    )
    first_exchange_idx = next(
        i for i, q in enumerate(fake.queries) if q.startswith("EXCHANGE TABLES ")
    )
    assert mat_idx < first_exchange_idx
    # Empty stale staging table was dropped; non-empty stale staging table was preserved
    assert "paper_groups__stage_20261101" not in fake.tables
    assert "paper_links__stage_20261102" in fake.tables


async def test_publisher_rolls_back_earlier_exchanges_on_partial_swap_failure(
    tmp_path: Path,
) -> None:
    fake = _FakeClickHouseClient(fail_exchange_on="paper_links")
    pre_live_uuids = {name: fake.tables[name].uuid for name in fake.tables}
    publisher = ClickHouseDuplicatePublisher(fake)  # type: ignore[arg-type]
    plan = _make_plan(tmp_path)

    with pytest.raises(TableRejected, match="simulated exchange failure"):
        await publisher.publish(plan)

    exchanges = [q for q in fake.queries if q.startswith("EXCHANGE TABLES ")]
    assert exchanges == [
        "EXCHANGE TABLES `paper_groups` AND `paper_groups__stage_20261207`",
        "EXCHANGE TABLES `paper_links` AND `paper_links__stage_20261207`",
        "EXCHANGE TABLES `paper_groups` AND `paper_groups__stage_20261207`",
    ]
    # Every live table is back on its pre-swap UUID; no pre-swap live UUID was ever dropped.
    # Staging tables are preserved after an uncertain EXCHANGE error so an in-flight swap cannot
    # race with DROP.
    for name, expected_uuid in pre_live_uuids.items():
        assert fake.tables[name].uuid == expected_uuid
    assert not any(uuid in pre_live_uuids.values() for _, uuid in fake.dropped_uuids)
    assert "paper_groups__stage_20261207" in fake.tables


async def test_publisher_reconciles_lost_response_exchange_by_uuid_and_never_drops_old_live(
    tmp_path: Path,
) -> None:
    """When EXCHANGE executes on the server but the HTTP response is lost (TableUnavailable),
    UUID reconciliation must detect the swap, roll back BOTH swapped tables, and never drop
    any table holding a pre-swap live UUID.
    """
    fake = _FakeClickHouseClient(lost_response_exchange_on="paper_links")
    pre_live_uuids = {name: fake.tables[name].uuid for name in fake.tables}
    publisher = ClickHouseDuplicatePublisher(fake)  # type: ignore[arg-type]
    plan = _make_plan(tmp_path)

    with pytest.raises(TableUnavailable, match="simulated read timeout"):
        await publisher.publish(plan)

    exchanges = [q for q in fake.queries if q.startswith("EXCHANGE TABLES ")]
    assert exchanges == [
        "EXCHANGE TABLES `paper_groups` AND `paper_groups__stage_20261207`",
        "EXCHANGE TABLES `paper_links` AND `paper_links__stage_20261207`",
        # UUID reconciliation detected paper_links ALSO swapped -> rolls back BOTH in reverse order
        "EXCHANGE TABLES `paper_links` AND `paper_links__stage_20261207`",
        "EXCHANGE TABLES `paper_groups` AND `paper_groups__stage_20261207`",
    ]
    for name, expected_uuid in pre_live_uuids.items():
        assert fake.tables[name].uuid == expected_uuid
    assert not any(uuid in pre_live_uuids.values() for _, uuid in fake.dropped_uuids)
    # Staging tables are preserved after an uncertain EXCHANGE transport error so an in-flight
    # server swap completing after UUID reconciliation can never race with DROP.
    assert "paper_groups__stage_20261207" in fake.tables
    assert "paper_links__stage_20261207" in fake.tables
    assert "paper_flags__stage_20261207" in fake.tables


async def test_publisher_failed_rollback_never_drops_staging_holding_pre_swap_live_uuid(
    tmp_path: Path,
) -> None:
    """If rolling back a swapped table fails, its staging table (which holds the old live data)
    and all other staging tables MUST remain untouched on the server.
    """
    fake = _FakeClickHouseClient(
        lost_response_exchange_on="paper_links",
        fail_rollback_on="paper_links",
    )
    pre_live_uuids = {name: fake.tables[name].uuid for name in fake.tables}
    publisher = ClickHouseDuplicatePublisher(fake)  # type: ignore[arg-type]
    plan = _make_plan(tmp_path)

    with pytest.raises(TableUnavailable, match="simulated read timeout"):
        await publisher.publish(plan)

    # paper_groups rolled back; paper_links failed rollback so its old live UUID sits in staging
    assert fake.tables["paper_groups"].uuid == pre_live_uuids["paper_groups"]
    assert fake.tables["paper_links__stage_20261207"].uuid == pre_live_uuids["paper_links"]
    # HARD INVARIANT: no staging table was dropped after failed rollback, and no pre-swap live UUID
    assert "paper_links__stage_20261207" in fake.tables
    assert "paper_groups__stage_20261207" in fake.tables
    assert "paper_flags__stage_20261207" in fake.tables
    assert not any(uuid in pre_live_uuids.values() for _, uuid in fake.dropped_uuids)


async def test_publisher_preserves_staging_when_system_tables_unreachable_during_rollback(
    tmp_path: Path,
) -> None:
    fake = _FakeClickHouseClient(
        lost_response_exchange_on="paper_groups",
        fail_system_tables_after_exchange=True,
    )
    pre_live_uuids = {name: fake.tables[name].uuid for name in fake.tables}
    publisher = ClickHouseDuplicatePublisher(fake)  # type: ignore[arg-type]
    plan = _make_plan(tmp_path)

    with pytest.raises(TableUnavailable, match="simulated read timeout"):
        await publisher.publish(plan)

    # system.tables could not be queried -> zero tables dropped, old live copy preserved in staging
    assert fake.tables["paper_groups__stage_20261207"].uuid == pre_live_uuids["paper_groups"]
    assert not any(uuid in pre_live_uuids.values() for _, uuid in fake.dropped_uuids)
    assert "paper_groups__stage_20261207" in fake.tables


async def test_publisher_post_swap_row_count_mismatch_rolls_back_all_swaps(
    tmp_path: Path,
) -> None:
    fake = _FakeClickHouseClient(post_swap_row_mismatch_on="paper_flags")
    pre_live_uuids = {name: fake.tables[name].uuid for name in fake.tables}
    publisher = ClickHouseDuplicatePublisher(fake)  # type: ignore[arg-type]
    plan = _make_plan(tmp_path)

    with pytest.raises(PublishRefused, match="Post-swap live row count mismatch on paper_flags"):
        await publisher.publish(plan)

    exchanges = [q for q in fake.queries if q.startswith("EXCHANGE TABLES ")]
    assert exchanges == [
        "EXCHANGE TABLES `paper_groups` AND `paper_groups__stage_20261207`",
        "EXCHANGE TABLES `paper_links` AND `paper_links__stage_20261207`",
        "EXCHANGE TABLES `paper_flags` AND `paper_flags__stage_20261207`",
        # Rolled back all 3 in reverse order!
        "EXCHANGE TABLES `paper_flags` AND `paper_flags__stage_20261207`",
        "EXCHANGE TABLES `paper_links` AND `paper_links__stage_20261207`",
        "EXCHANGE TABLES `paper_groups` AND `paper_groups__stage_20261207`",
    ]
    for name, expected_uuid in pre_live_uuids.items():
        assert fake.tables[name].uuid == expected_uuid
    assert not any(uuid in pre_live_uuids.values() for _, uuid in fake.dropped_uuids)


async def test_publisher_preflight_refuses_mixed_live_builds_and_preserved_staging(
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
        await ClickHouseDuplicatePublisher(mixed).publish(plan)  # type: ignore[arg-type]
    assert not any(q.startswith("DROP TABLE") for q in mixed.queries)

    # 2. Pre-existing non-empty staging table (whether older OR same build_id) is refused
    for existing_build in (20261101, 20261207):
        preserved = _FakeClickHouseClient(
            extra_tables={
                "paper_groups__stage_20261207": _TableEntry(
                    uuid=UUID(int=777),
                    total_rows=10,
                    build_ids=(existing_build,),
                    create_table_query=(
                        "CREATE TABLE paper_groups__stage_20261207 (corpusid UInt64)"
                    ),
                )
            }
        )
        with pytest.raises(PublishRefused, match="Existing non-empty staging table"):
            await ClickHouseDuplicatePublisher(preserved).publish(plan)  # type: ignore[arg-type]
        assert "paper_groups__stage_20261207" in preserved.tables
        assert not any(q.startswith("DROP TABLE") for q in preserved.queries)


async def test_publisher_cleans_up_staging_and_never_swaps_on_sanity_failure(
    tmp_path: Path,
) -> None:
    fake = _FakeClickHouseClient(bad_build_id_on="paper_links__stage_20261207")
    pre_live_uuids = {name: fake.tables[name].uuid for name in fake.tables}
    publisher = ClickHouseDuplicatePublisher(fake)  # type: ignore[arg-type]
    plan = _make_plan(tmp_path)

    with pytest.raises(PublishRefused, match="bad_build_id|empty or mismatched build_id"):
        await publisher.publish(plan)

    assert not any(q.startswith("EXCHANGE TABLES ") for q in fake.queries)
    assert "paper_groups__stage_20261207" not in fake.tables
    assert "paper_links__stage_20261207" not in fake.tables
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
    publisher = ClickHouseDuplicatePublisher(fake)  # type: ignore[arg-type]
    plan = _make_plan(tmp_path)
    with pytest.raises(exc, match=match):
        await publisher.publish(plan)
    assert not any(q.startswith("EXCHANGE TABLES ") for q in fake.queries)


def test_publisher_accepts_clickhouse_client_type() -> None:
    assert ClickHouseDuplicatePublisher.__init__.__annotations__["client"] in (
        "ClickHouseClient",
        ClickHouseClient,
    )
