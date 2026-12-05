"""The duplicate input export SQL, run with ``clickhouse local`` against the migrations."""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from openknowledge_adapters.clickhouse.duplicates import (
    SOURCES,
    ExportLimits,
    export_settings,
    export_sql,
)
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
    sql = (
        f"{up()}{ROWS}{sets}{queries}"
        f"{export_sql('papers')} INTO OUTFILE '{parquet}' FORMAT Parquet;\n"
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
