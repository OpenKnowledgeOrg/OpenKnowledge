"""ClickHouse migration 00054, Parquet load, PROJECTION by_work pruning, and EXCHANGE TABLES."""

from __future__ import annotations

from pathlib import Path
from uuid import UUID

import duckdb
from pydantic import TypeAdapter

from openknowledge_adapters.clickhouse.duplicates_publish import (
    drop_staging_statement,
    exchange_statement,
    stage_create_statements,
)
from openknowledge_core.duplicates.projection import CitationSnapshot, Groups, Membership
from tests.clickhouse_local import clickhouse_local, needs_clickhouse, up


def _write_detector_parquets(
    out_dir: Path, *, build_id: int = 20261207, rule_version: str = "v2.2"
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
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
        # 10,000 works with 2 listings each (20,000 rows, >2 granules) so PROJECTION by_work prunes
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
            FROM range(1, 10001) AS r(w), (VALUES (0), (1)) AS o(off)
            """,
            [rule_version, build_id],
        )
        con.execute(
            f"COPY out_paper_groups TO '{out_dir / 'paper_groups.parquet'}' "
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


@needs_clickhouse
def test_duplicate_tables_parquet_load_exchange_projection_and_memberships_contract(
    tmp_path: Path,
) -> None:
    parquet_dir = tmp_path / "parquets"
    _write_detector_parquets(parquet_dir)

    statements: list[str] = [
        "CREATE DATABASE test_atomic ENGINE = Atomic;",
        "USE test_atomic;",
        up(),
    ]
    for table in ("paper_groups", "paper_links", "paper_flags"):
        staging = f"{table}__stage_20261207"
        # clickhouse local lacks Atomic's background drop worker, so strip SYNC in local SQL tests.
        statements.extend(
            f"{s.removesuffix(' SYNC')};" for s in stage_create_statements(table, staging)
        )
        parquet_file = parquet_dir / f"{table}.parquet"
        statements.append(f"INSERT INTO {staging} FROM INFILE '{parquet_file}' FORMAT Parquet;")
        if table == "paper_groups":
            statements.append(
                f"SELECT name, sum(rows) AS proj_rows FROM system.projection_parts "
                f"WHERE database = currentDatabase() AND table = '{staging}' AND active "
                f"GROUP BY name FORMAT JSONEachRow;"
            )
        statements.append(f"{exchange_statement(table, staging)};")
        statements.append(f"{drop_staging_statement(staging).removesuffix(' SYNC')};")

    # ClickHouseMemberships queries (matching ok-93-reader/memberships.py 100%)
    statements.extend(
        [
            "SELECT uuid, total_rows FROM system.tables "
            "WHERE database = currentDatabase() AND name = 'paper_groups' AND engine = 'MergeTree' "
            "FORMAT JSONEachRow;",
            "SELECT corpusid, work_group FROM paper_groups "
            "WHERE corpusid IN [10, 11] LIMIT 3 FORMAT JSONEachRow;",
            "SELECT corpusid, record_keep, work_group, build_id, tier, n_listings, n_versions, "
            "rule_version, is_hidden FROM paper_groups "
            "WHERE work_group IN [10] ORDER BY corpusid LIMIT 10 FORMAT JSONEachRow;",
            "SELECT corpusid, content_kind, series_id, series_type, series_ordinal, series_size "
            "FROM paper_flags ORDER BY corpusid FORMAT JSONEachRow;",
            "SELECT corpusid, other_corpusid, relation, subtype, is_source, tier, evidence "
            "FROM paper_links ORDER BY corpusid, relation, other_corpusid FORMAT JSONEachRow;",
            "EXPLAIN indexes = 1 SELECT corpusid, record_keep, work_group, build_id, tier, "
            "n_listings, n_versions, rule_version, is_hidden FROM paper_groups "
            "WHERE work_group IN [10] FORMAT JSONEachRow;",
        ]
    )

    rows = clickhouse_local("\n".join(statements), tmp_path / "db")

    proj_meta = rows[0]
    assert proj_meta["name"] == "by_work"
    assert int(proj_meta["proj_rows"]) == 20_000

    table_meta = rows[1]
    assert UUID(table_meta["uuid"]).int != 0
    assert table_meta["total_rows"] == 20_000

    lookup_rows = rows[2:4]
    assert lookup_rows == [
        {"corpusid": 10, "work_group": 10},
        {"corpusid": 11, "work_group": 10},
    ]

    expand_rows = rows[4:6]
    adapter = TypeAdapter(Membership)
    members: list[Membership] = []
    for raw in expand_rows:
        rule = raw.pop("rule_version")
        hidden = raw.pop("is_hidden")
        assert rule == "v2.2"
        assert isinstance(hidden, bool)
        member = adapter.validate_python(raw, strict=True)
        assert hidden is (member.corpusid != member.record_keep)
        members.append(member)
    snapshot = CitationSnapshot(
        release="2026-12-01",
        citations=UUID(int=1),
        citation_edges_out=UUID(int=2),
        citation_edges_in=UUID(int=3),
    )
    groups = Groups(20261207, members, snapshot=snapshot)
    assert groups.members(11, "work") == (10, 11)
    assert groups.node(11, "version") == 10

    flag_rows = rows[6:8]
    assert flag_rows == [
        {
            "corpusid": 10,
            "content_kind": "retraction",
            "series_id": None,
            "series_type": None,
            "series_ordinal": None,
            "series_size": None,
        },
        {
            "corpusid": 30,
            "content_kind": "research",
            "series_id": 999999999,
            "series_type": "multipart",
            "series_ordinal": 1,
            "series_size": 2,
        },
    ]

    link_rows = rows[8:10]
    assert link_rows == [
        {
            "corpusid": 10,
            "other_corpusid": 20,
            "relation": "notice",
            "subtype": "retraction",
            "is_source": True,
            "tier": "sure",
            "evidence": 8192,
        },
        {
            "corpusid": 20,
            "other_corpusid": 10,
            "relation": "notice",
            "subtype": "retraction",
            "is_source": False,
            "tier": "sure",
            "evidence": 8192,
        },
    ]

    explain_text = "\n".join(str(r.get("explain", "")) for r in rows[10:])
    assert "by_work" in explain_text
