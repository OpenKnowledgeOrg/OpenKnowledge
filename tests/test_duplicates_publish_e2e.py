"""ClickHouseDuplicatePublisher end-to-end against the pinned ClickHouse server in Docker."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import time
from collections.abc import AsyncIterable, Iterator
from pathlib import Path
from typing import Any
from uuid import UUID

import duckdb
import httpx
import pytest
from pydantic import HttpUrl, SecretStr

from openknowledge_adapters import clickhouse
from openknowledge_adapters.clickhouse.client import ClickHouseClient
from openknowledge_adapters.clickhouse.duplicates_publish import ClickHouseDuplicatePublisher
from openknowledge_core.duplicates import DuplicatePublishService, PublishDuplicates
from openknowledge_core.duplicates.quality_gate import final_sample
from openknowledge_core.ingestion.errors import TableRejected, TableUnavailable
from tests.clickhouse_local import up

E2E = Path(__file__).parent / "e2e"
DOCKER = shutil.which("docker")

pytestmark = pytest.mark.skipif(
    DOCKER is None and not os.environ.get("CI"), reason="no docker on PATH"
)


def _clickhouse_image() -> str:
    compose_text = (E2E / "compose.yaml").read_text(encoding="utf-8")
    match = re.search(r"^\s*image:\s*(clickhouse/clickhouse-server:\S+)\s*$", compose_text, re.M)
    assert match is not None, "clickhouse/clickhouse-server image not found in compose.yaml"
    return match.group(1)


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


@pytest.fixture(scope="module")
def clickhouse_url() -> Iterator[str]:
    port = _free_port()
    docker = DOCKER or "docker"
    container_id = subprocess.run(
        [
            docker,
            "run",
            "-d",
            "--pull",
            "never",
            "-p",
            f"127.0.0.1:{port}:8123",
            "-e",
            "OPENKNOWLEDGE_PASSWORD=openknowledge",
            "-e",
            "GCS_HMAC_KEY_ID=fake",
            "-e",
            "GCS_HMAC_SECRET=fake",
            "-e",
            "CLICKHOUSE_PASSWORD=default",
            "-e",
            "CLICKHOUSE_SKIP_USER_SETUP=1",
            "-v",
            f"{(E2E / 'clickhouse/config.d').resolve()}:/etc/clickhouse-server/config.d:ro",
            "-v",
            f"{(E2E / 'clickhouse/users.d').resolve()}:/etc/clickhouse-server/users.d:ro",
            _clickhouse_image(),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    ).stdout.strip()
    try:
        deadline = time.monotonic() + 60.0
        while True:
            probe = subprocess.run(
                [docker, "exec", container_id, "clickhouse-client", "--query", "SELECT 1"],
                capture_output=True,
                text=True,
                check=False,
            )
            if probe.returncode == 0:
                break
            if time.monotonic() >= deadline:
                logs = subprocess.run(
                    [docker, "logs", container_id], capture_output=True, text=True, check=False
                ).stdout
                pytest.fail(f"ClickHouse container did not become ready:\n{logs}")
            time.sleep(0.5)

        subprocess.run(
            [docker, "exec", "-i", container_id, "clickhouse-client", "--multiquery"],
            input=f"CREATE DATABASE openknowledge;\nUSE openknowledge;\n{up()}",
            text=True,
            check=True,
            timeout=30,
        )
        yield f"http://127.0.0.1:{port}"
    finally:
        subprocess.run([docker, "rm", "-fv", container_id], check=False, timeout=30)


def _ch_config(url: str) -> clickhouse.ClickHouseConfig:
    return clickhouse.ClickHouseConfig(
        url=HttpUrl(url),
        user="openknowledge",
        password=SecretStr("openknowledge"),
        raw_bucket="openknowledge-508216-raw",
        timeout_seconds=60.0,
    )


def _write_release_dir(
    out_dir: Path,
    *,
    export_id: str,
    works: int,
    rule_version: str = "v2.2",
) -> Path:
    """Create a complete audited release directory with real DuckDB Parquets and Stage 2 bundle."""
    out_dir.mkdir(parents=True, exist_ok=True)
    build_id = int(export_id)
    with duckdb.connect() as con:
        con.execute(
            """
            CREATE TABLE out_paper_groups (
                corpusid UBIGINT, work_group UBIGINT, record_keep UBIGINT, work_rep UBIGINT,
                is_hidden BOOLEAN, version_kind VARCHAR, subtype VARCHAR, tier VARCHAR,
                evidence UINTEGER, n_listings USMALLINT, n_versions USMALLINT,
                group_retracted BOOLEAN, rule_version VARCHAR, build_id UINTEGER
            )
            """
        )
        con.execute(
            """
            INSERT INTO out_paper_groups
            SELECT
                (w * 10 + off)::UBIGINT,
                (w * 10)::UBIGINT,
                (w * 10)::UBIGINT,
                (w * 10)::UBIGINT,
                (off = 1),
                'published',
                'same_doi',
                'sure',
                3::UINTEGER,
                2::USMALLINT,
                1::USMALLINT,
                FALSE,
                ?,
                ?::UINTEGER
            FROM range(1, ? + 1) AS r(w), (VALUES (0), (1)) AS o(off)
            """,
            [rule_version, build_id, works],
        )
        con.execute(
            f"COPY (SELECT * FROM out_paper_groups ORDER BY corpusid) "
            f"TO '{out_dir / 'paper_groups.parquet'}' "
            "(FORMAT PARQUET, COMPRESSION ZSTD)"
        )

        con.execute(
            """
            CREATE TABLE out_paper_links (
                corpusid UBIGINT, other_corpusid UBIGINT, relation VARCHAR, subtype VARCHAR,
                is_source BOOLEAN, tier VARCHAR, evidence UINTEGER,
                rule_version VARCHAR, build_id UINTEGER
            )
            """
        )
        con.executemany(
            "INSERT INTO out_paper_links VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (10, 20, "notice", "retraction", True, "sure", 8192, rule_version, build_id),
                (20, 10, "notice", "retraction", False, "sure", 8192, rule_version, build_id),
            ],
        )
        con.execute(
            f"COPY out_paper_links TO '{out_dir / 'paper_links.parquet'}' "
            "(FORMAT PARQUET, COMPRESSION ZSTD)"
        )

        con.execute(
            """
            CREATE TABLE out_paper_flags (
                corpusid UBIGINT, content_kind VARCHAR, series_id UBIGINT, series_type VARCHAR,
                series_ordinal INTEGER, series_size UINTEGER,
                rule_version VARCHAR, build_id UINTEGER
            )
            """
        )
        con.executemany(
            "INSERT INTO out_paper_flags VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (10, "retraction", None, None, None, None, rule_version, build_id),
                (30, "research", 999999999, "multipart", 1, 2, rule_version, build_id),
            ],
        )
        con.execute(
            f"COPY out_paper_flags TO '{out_dir / 'paper_flags.parquet'}' "
            "(FORMAT PARQUET, COMPRESSION ZSTD)"
        )

    output_sha256: dict[str, str] = {}
    for filename in ("paper_groups.parquet", "paper_links.parquet", "paper_flags.parquet"):
        output_sha256[filename] = hashlib.sha256((out_dir / filename).read_bytes()).hexdigest()

    manifest_sha = "a" * 64
    excl_sha = "c" * 64
    sample_seed = 20261207
    groups_rows = works * 2
    hidden_records = works
    decision_sha, drawn = final_sample(
        [(w * 10 + 1, w * 10) for w in range(1, works + 1)],
        manifest_sha256=manifest_sha,
        rule_version=rule_version,
        sample_seed=sample_seed,
    )
    sampled = len(drawn)
    pids = [pid for pid, _, _ in drawn]
    items = [
        {
            "idx": i,
            "pid": pid,
            "bucket": "final",
            "reveal": None,
            "paper_a": {"corpusid": a},
            "paper_b": {"corpusid": b},
        }
        for i, (pid, a, b) in enumerate(drawn, 1)
    ]
    final_items_path = out_dir / "final_items.json"
    final_items_path.write_text(json.dumps(items), encoding="utf-8")
    output_sha256["final_items.json"] = hashlib.sha256(final_items_path.read_bytes()).hexdigest()

    answers_path = out_dir / "final_answers.jsonl"
    answers_path.write_text(
        "".join(json.dumps({"pid": pid, "label": "same_record"}) + "\n" for pid in pids),
        encoding="utf-8",
    )
    answers_sha = hashlib.sha256(answers_path.read_bytes()).hexdigest()

    (out_dir / "counts.json").write_text(
        json.dumps(
            {
                "build_id": build_id,
                "rule_version": rule_version,
                "release_ready": True,
                "output_sha256": output_sha256,
                "export": {
                    "export_id": export_id,
                    "manifest_sha256": manifest_sha,
                    "subset_mode": False,
                },
                "groups": {
                    "paper_groups_rows": groups_rows,
                    "hidden_records": hidden_records,
                },
                "links": {"bidirectional_rows": 2},
                "flags": {"total_rows": 2},
                "quality_gate": {
                    "release_exclusions_sha256": excl_sha,
                    "sample_seed": sample_seed,
                    "strata": {"P1": {"passed": True}},
                    "final_audit": {
                        "decision_sha256": decision_sha,
                        "sampled": sampled,
                        "independent_review_required": True,
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    (out_dir / "gate_report.json").write_text(
        json.dumps(
            {
                "export_id": export_id,
                "build_id": build_id,
                "rule_version": rule_version,
                "manifest_sha256": manifest_sha,
                "stage1_passed": True,
                "stage2_passed": True,
                "approved_hide_passes": ["P1"],
                "decision_sha256": decision_sha,
                "final_audit_answers_sha256": answers_sha,
                "paper_groups_rows": groups_rows,
                "paper_links_rows": 2,
                "paper_flags_rows": 2,
                "hidden_records": hidden_records,
                "release_exclusions_sha256": excl_sha,
            }
        ),
        encoding="utf-8",
    )
    return out_dir


async def _live_state(client: ClickHouseClient) -> dict[str, tuple[UUID, int]]:
    rows = await client.rows(
        "SELECT name, uuid, total_rows FROM system.tables "
        "WHERE database = currentDatabase() "
        "AND name IN ('paper_groups', 'paper_links', 'paper_flags')"
    )
    return {str(r["name"]): (UUID(str(r["uuid"])), int(r["total_rows"] or 0)) for r in rows}


async def _staging_tables(client: ClickHouseClient) -> list[str]:
    rows = await client.rows(
        "SELECT name FROM system.tables "
        "WHERE database = currentDatabase() AND name LIKE '%__stage_%'"
    )
    return [str(r["name"]) for r in rows]


class _LostResponseClient:
    """Forwards every query to a real ClickHouseClient, but loses the answer of one EXCHANGE.

    With ``late_before`` the EXCHANGE is held back instead and reaches ClickHouse just before the
    first later query starting with that text, as a request stuck in a proxy would.
    """

    def __init__(
        self, inner: ClickHouseClient, *, lose_exchange_on: str, late_before: str | None = None
    ) -> None:
        self._inner = inner
        self._lose_exchange_on = lose_exchange_on
        self._late_before = late_before
        self._lost_once = False
        self.late: tuple[str, str | None] | None = None
        self.late_error: Exception | None = None

    async def land_late(self) -> None:
        if self.late is not None:
            query, query_id = self.late
            self.late = None
            try:
                await self._inner.post(query, query_id=query_id)
            except TableRejected as exc:
                self.late_error = exc

    async def _before(self, query: str) -> None:
        if self._late_before is not None and query.startswith(self._late_before):
            await self.land_late()

    async def rows(
        self, query: str, *, query_id: str | None = None, **parameters: str
    ) -> list[dict[str, Any]]:
        await self._before(query)
        return await self._inner.rows(query, query_id=query_id, **parameters)

    async def written(
        self,
        query: str,
        *,
        data: str | bytes | AsyncIterable[bytes] | None = None,
        query_id: str | None = None,
        **parameters: str,
    ) -> int:
        return await self._inner.written(query, data=data, query_id=query_id, **parameters)

    async def post(
        self,
        query: str,
        *,
        data: str | bytes | AsyncIterable[bytes] | None = None,
        query_id: str | None = None,
        **parameters: str,
    ) -> httpx.Response:
        await self._before(query)
        lose = not self._lost_once and query.startswith(
            f"EXCHANGE TABLES `{self._lose_exchange_on}` "
        )
        if lose and self._late_before is not None:
            self._lost_once = True
            self.late = (query, query_id)
            raise TableUnavailable("simulated lost HTTP response; EXCHANGE still in flight")
        response = await self._inner.post(query, data=data, query_id=query_id, **parameters)
        if lose:
            self._lost_once = True
            raise TableUnavailable("simulated lost HTTP response after server-side EXCHANGE")
        return response


async def test_duplicate_publisher_real_clickhouse_publish_replace_and_lost_response_rollback(
    clickhouse_url: str, tmp_path: Path
) -> None:
    rel1 = _write_release_dir(tmp_path / "build_1", export_id="20261207", works=500)
    rel2 = _write_release_dir(tmp_path / "build_2", export_id="20261214", works=600)
    rel3 = _write_release_dir(tmp_path / "build_3", export_id="20261221", works=700)
    rel4 = _write_release_dir(tmp_path / "build_4", export_id="20261228", works=800)

    async with (
        clickhouse.connect(_ch_config(clickhouse_url)) as ch,
        httpx.AsyncClient(
            base_url=clickhouse_url,
            headers={
                "X-ClickHouse-User": "openknowledge",
                "X-ClickHouse-Key": "openknowledge",
            },
            timeout=60.0,
        ) as http,
    ):
        probe = ClickHouseClient(http, database="openknowledge")
        service = DuplicatePublishService(ch.duplicate_publisher)

        # 1. Initial publish into empty tables created by migration 00054
        res1 = await service.publish(
            PublishDuplicates(source_dir=rel1, export_id="20261207", dry_run=False)
        )
        assert res1.applied is True
        assert [(t.table, t.live_rows) for t in res1.published] == [
            ("paper_groups", 1000),
            ("paper_links", 2),
            ("paper_flags", 2),
        ]
        assert await _staging_tables(probe) == []
        state1 = await _live_state(probe)
        assert state1["paper_groups"][1] == 1000
        builds1 = await probe.rows("SELECT DISTINCT build_id FROM paper_groups")
        assert builds1 == [{"build_id": 20261207}]

        # 2. Second publish atomically replaces build 1 with build 2 (new UUIDs)
        res2 = await service.publish(
            PublishDuplicates(source_dir=rel2, export_id="20261214", dry_run=False)
        )
        assert res2.applied is True
        assert await _staging_tables(probe) == []
        state2 = await _live_state(probe)
        assert state2["paper_groups"][1] == 1200
        for tbl in ("paper_groups", "paper_links", "paper_flags"):
            assert state2[tbl][0] != state1[tbl][0]
        builds2 = await probe.rows("SELECT DISTINCT build_id FROM paper_groups")
        assert builds2 == [{"build_id": 20261214}]

        # 3. Lost response after real server-side EXCHANGE on paper_links: UUID reconciliation
        #    rolls back BOTH paper_links and paper_groups, restoring exact build 2 UUIDs and rows
        #    and leaving no staging tables.
        plan3 = service.plan(
            PublishDuplicates(source_dir=rel3, export_id="20261221", dry_run=False)
        )
        flaky_publisher = ClickHouseDuplicatePublisher(
            _LostResponseClient(probe, lose_exchange_on="paper_links")  # type: ignore[arg-type]
        )
        with pytest.raises(TableUnavailable, match="simulated lost HTTP response"):
            await flaky_publisher.publish(plan3)

        state_after_rollback = await _live_state(probe)
        assert state_after_rollback == state2
        assert await _staging_tables(probe) == []
        for tbl in ("paper_groups", "paper_links", "paper_flags"):
            rows = await probe.rows(f"SELECT DISTINCT build_id FROM {tbl}")
            assert rows == [{"build_id": 20261214}]

        # 4. The lost EXCHANGE reaches ClickHouse late: before the fence it swaps and is rolled
        #    back; after it, between the UUID read and the DROP or after recovery, it fails.
        for late_before, lands in (
            ("RENAME TABLE", True),
            ("DROP TABLE", False),
            ("no query starts so", False),
        ):
            late_client = _LostResponseClient(
                probe, lose_exchange_on="paper_links", late_before=late_before
            )
            with pytest.raises(TableUnavailable, match="still in flight"):
                await ClickHouseDuplicatePublisher(late_client).publish(plan3)  # type: ignore[arg-type]
            await late_client.land_late()
            assert (late_client.late_error is None) is lands
            assert await _live_state(probe) == state2
            assert await _staging_tables(probe) == []

        # 5. A retry stages under names of its own: the first attempt's EXCHANGE, landing after
        #    the retry's cleanup has read its UUIDs, fails instead of swapping the new build out.
        first = _LostResponseClient(
            probe, lose_exchange_on="paper_links", late_before="no query starts so"
        )
        with pytest.raises(TableUnavailable, match="still in flight"):
            await ClickHouseDuplicatePublisher(first).publish(plan3)  # type: ignore[arg-type]
        retry = _LostResponseClient(probe, lose_exchange_on="none", late_before="DROP TABLE")
        retry.late = first.late
        published = await ClickHouseDuplicatePublisher(retry).publish(plan3)  # type: ignore[arg-type]
        assert retry.late is None and isinstance(retry.late_error, TableRejected)
        state3 = await _live_state(probe)
        assert {t.table: (t.table_uuid, t.live_rows) for t in published} == state3
        assert state3["paper_groups"][1] == 1400
        for tbl in ("paper_groups", "paper_links", "paper_flags"):
            rows = await probe.rows(f"SELECT DISTINCT build_id FROM {tbl}")
            assert rows == [{"build_id": 20261221}]
        assert await _staging_tables(probe) == []

        # 6. A killed attempt left an empty staging table that its unanswered EXCHANGE still
        #    targets. The next publish fences it first, so the EXCHANGE fails whether it lands
        #    during that publish or after it, and the live tables keep one build.
        plan4 = service.plan(
            PublishDuplicates(source_dir=rel4, export_id="20261228", dry_run=False)
        )
        for plan, late_before, build_id in (
            (plan4, "DROP TABLE", 20261228),
            (plan3, "no query starts so", 20261221),
        ):
            stale = "paper_flags__stage_20261207_0123456789abcdef"
            await probe.post(f"CREATE TABLE {stale} AS paper_flags")
            late_client = _LostResponseClient(
                probe, lose_exchange_on="none", late_before=late_before
            )
            late_client.late = (f"EXCHANGE TABLES `paper_flags` AND `{stale}`", None)
            published = await ClickHouseDuplicatePublisher(late_client).publish(plan)  # type: ignore[arg-type]
            await late_client.land_late()
            assert isinstance(late_client.late_error, TableRejected)
            live = await _live_state(probe)
            assert {t.table: (t.table_uuid, t.live_rows) for t in published} == live
            assert live["paper_flags"][1] == 2
            for tbl in ("paper_groups", "paper_links", "paper_flags"):
                rows = await probe.rows(f"SELECT DISTINCT build_id FROM {tbl}")
                assert rows == [{"build_id": build_id}]
            assert await _staging_tables(probe) == []
