"""The duplicate input export SQL, run with ``clickhouse local`` against the migrations."""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from openknowledge_adapters.clickhouse.duplicates import (
    LIVE_TABLES_SQL,
    NEWEST_PAPERS_SQL,
    PENDING_DELTAS_SQL,
    RUNNING_WRITES_SQL,
    SOURCES,
    UNFINISHED_MUTATIONS_SQL,
    ExportLimits,
    bound_sql,
    export_settings,
    export_sql,
)
from openknowledge_core.duplicates import DATASETS
from tests.clickhouse_local import clickhouse_local, needs_clickhouse, up

ROWS = """
    INSERT INTO papers (corpusid, title, authors, externalids, source_release, is_deleted) VALUES
        (1, 'old', [], {}, '2026-11-01', 0), (2, 'gone', [], {}, '2026-11-01', 0),
        (3, 'kept', [('7', 'A Smith')], {'DOI': '10.1/x', 'MAG': NULL}, '2026-11-01', 0),
        (20, 'past the range', [], {}, '2026-11-01', 0);
    INSERT INTO papers (corpusid, title, authors, externalids, source_release, is_deleted) VALUES
        (1, 'new', [], {}, '2026-11-24', 0), (2, '', [], {}, '2026-11-24', 1);
    INSERT INTO paper_xwalk VALUES
        (1, 10, 'title', 0, true, false), (1, 11, 'doi', 1, false, false);
    INSERT INTO paper_abstract_best VALUES (1, '', 's2', NULL), (3, 'text', 'openalex', 10);
    INSERT INTO openalex_works (work_id, type, is_retracted, source_release, is_deleted, removed)
    VALUES (10, 'erratum', true, '2026-11-01', 0, false),
        (11, 'article', false, '2026-11-01', 0, true),
        (12, 'article', NULL, '2026-11-01', 0, false);
    INSERT INTO openalex_works (work_id, source_release, is_deleted) VALUES (12, '2026-11-24', 1);
"""


@needs_clickhouse
def test_each_dataset_exports_only_live_rows_of_its_range(tmp_path: Path) -> None:
    # Every setting the server gets is set here, so a name this ClickHouse lacks fails.
    settings = export_settings(ExportLimits(direct_io=True))
    sets = "".join(f"SET {name} = '{value}';\n" for name, value in settings.items())
    parquet = tmp_path / "papers.parquet"
    queries = "".join(f"{export_sql(name)} FORMAT JSONEachRow;\n" for name in SOURCES)
    # A range without rows: start and stop are the same.
    empty = export_sql("papers").replace("{stop:UInt128}", "{start:UInt64}")
    sql = (
        f"{up()}{ROWS}{sets}{queries}"
        f"{export_sql('papers')} INTO OUTFILE '{parquet}' FORMAT Parquet;\n"
        f"{empty} INTO OUTFILE '{tmp_path / 'empty.parquet'}' FORMAT Parquet;\n"
    )
    rows = clickhouse_local(sql, tmp_path / "db", start="0", stop="20")

    assert [(r.get("corpusid"), r.get("work_id"), r.get("title")) for r in rows] == [
        (1, None, "new"),
        (3, None, "kept"),
        (1, 10, None),  # xwalk: the chosen row only
        (3, None, None),  # abstracts: the non-empty one
        (None, 10, None),  # works: neither removed nor deleted
    ]
    assert (rows[2]["match_key"], rows[3]["source"], rows[4]["type"]) == (
        "title",
        "openalex",
        "erratum",
    )
    table = pq.read_table(parquet)  # pyright: ignore[reportUnknownMemberType]
    # DuckDB reads Parquet bytes as a BLOB, so text must be marked as text.
    assert table.schema.types[table.schema.names.index("title")] == pa.string()
    assert table["externalids"].to_pylist()[1] == [
        ("DOI", "10.1/x"),
        ("MAG", None),
    ]
    # ClickHouse writes an empty range as a whole Parquet file without rows, not as nothing.
    assert pq.read_metadata(tmp_path / "empty.parquet").num_rows == 0  # pyright: ignore[reportUnknownMemberType]


@needs_clickhouse
def test_bounds_and_live_tables_read_what_the_export_checks(tmp_path: Path) -> None:
    bounds = "".join(
        f"{bound_sql(name, direction)} FORMAT JSONEachRow;\n"
        for name in SOURCES
        for direction in ("ASC", "DESC")
    )
    # The merge must not move the block, the lightweight delete must.
    sql = (
        f"{up()}{ROWS}{bounds}{LIVE_TABLES_SQL} FORMAT JSONEachRow;\n"
        "OPTIMIZE TABLE papers FINAL;\n"
        f"{LIVE_TABLES_SQL} FORMAT JSONEachRow;\n"
        "DELETE FROM paper_xwalk WHERE corpusid = 1;\n"
        f"{LIVE_TABLES_SQL} FORMAT JSONEachRow;\n"
        f"{RUNNING_WRITES_SQL} FORMAT JSONEachRow;\n"
        f"{UNFINISHED_MUTATIONS_SQL} FORMAT JSONEachRow;\n"
        f"{PENDING_DELTAS_SQL} FORMAT JSONEachRow;\n"
        "CREATE TABLE read_delta_openalex (key UInt64) ENGINE = MergeTree ORDER BY key;\n"
        f"{PENDING_DELTAS_SQL} FORMAT JSONEachRow;\n"
        f"{NEWEST_PAPERS_SQL} FORMAT JSONEachRow;\n"
    )
    rows = clickhouse_local(sql, tmp_path / "db")

    keys = [row["key"] for row in rows[:8]]
    assert keys == [1, 20, 1, 1, 1, 3, 10, 12]  # deleted and removed rows widen them
    first, merged, deleted = (
        {row["name"]: (row["uuid"], row["block"]) for row in rows[8 + 4 * n : 12 + 4 * n]}
        for n in range(3)
    )
    assert sorted(first) == sorted(table for table, _, _ in SOURCES.values())
    assert first == merged
    assert deleted["paper_xwalk"][1] > first["paper_xwalk"][1]
    assert rows[20:] == [
        {"name": "read_delta_openalex"},
        {"release": "2026-11-24"},
    ]  # no write or mutation running; kept delta shows once present


@needs_clickhouse
def test_newest_papers_includes_deletion_tombstones_and_max_uint64_key(tmp_path: Path) -> None:
    max_key = (1 << 64) - 1
    sql = (
        f"{up()}"
        f"{NEWEST_PAPERS_SQL} FORMAT JSONEachRow;\n"
        "INSERT INTO papers (corpusid, title, authors, externalids, source_release, is_deleted) "
        f"VALUES ({max_key}, 'edge', [], {{}}, '2026-11-24', 0), "
        "(9, '', [], {}, '2026-12-01', 1);\n"
        f"{NEWEST_PAPERS_SQL} FORMAT JSONEachRow;\n"
        f"{export_sql('papers')} FORMAT JSONEachRow;\n"
    )
    rows = clickhouse_local(sql, tmp_path / "db", start=str(max_key), stop=str(max_key + 1))
    assert len(rows) == 2
    assert rows[0] == {"release": "2026-12-01"}
    assert (rows[1]["corpusid"], rows[1]["title"], rows[1]["source_release"]) == (
        max_key,
        "edge",
        "2026-11-24",
    )


def test_every_dataset_has_a_query() -> None:
    assert SOURCES.keys() == {dataset.name for dataset in DATASETS}
