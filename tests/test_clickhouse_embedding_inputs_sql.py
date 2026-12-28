"""The embedding input query and the plan's count, run against the migrated schema."""

from __future__ import annotations

from pathlib import Path

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import HttpUrl, SecretStr

from openknowledge_adapters.clickhouse import ClickHouseConfig, connect
from openknowledge_adapters.clickhouse.embedding_inputs import (
    INPUT_SQL,
    SHARD_PAPERS_SQL,
    TABLES,
    TOPIC_INPUT_SQL,
)
from openknowledge_adapters.clickhouse.export import (
    ExportLimits,
    export_settings,
    live_tables_sql,
    unfinished_mutations_sql,
)
from tests.clickhouse_local import clickhouse_local, needs_clickhouse, up

ROWS = """
    INSERT INTO papers (corpusid, title, authors, externalids, source_release, is_deleted) VALUES
        (1, 'old title', [], {}, '2026-11-01', 0), (2, 'gone', [], {}, '2026-11-01', 0),
        (3, 'kept', [], {}, '2026-11-01', 0), (4, 'shared', [], {}, '2026-11-01', 0),
        (5, 'no abstract', [], {}, '2026-11-01', 0), (100, 'next shard', [], {}, '2026-11-01', 0);
    INSERT INTO papers (corpusid, title, authors, externalids, source_release, is_deleted) VALUES
        (1, 'new title', [], {}, '2026-11-24', 0), (2, '', [], {}, '2026-11-24', 1);
    INSERT INTO paper_abstract_best VALUES
        (1, 'own abstract', 's2', NULL), (3, 'work abstract', 'openalex', 30),
        (4, 'shared work abstract', 'openalex', 40), (100, 'later', 's2', NULL);
    INSERT INTO paper_xwalk VALUES
        (3, 30, 'doi', 0, true, false), (4, 40, 'title', 0, true, true);
"""


@needs_clickhouse
def test_input_rows_follow_the_search_rule_in_corpusid_order(tmp_path: Path) -> None:
    settings = export_settings(ExportLimits())
    sets = "".join(f"SET {name} = '{value}';\n" for name, value in settings.items())
    parquet = tmp_path / "shard.parquet"
    sql = (
        f"{up()}{ROWS}{sets}"
        f"{INPUT_SQL} FORMAT JSONEachRow;\n"
        f"{INPUT_SQL} INTO OUTFILE '{parquet}' FORMAT Parquet;\n"
    )
    rows = clickhouse_local(sql, tmp_path / "db", start="0", stop="100")

    assert rows == [
        {"corpusid": 1, "title": "new title", "abstract": "own abstract", "abstract_source": "s2"},
        {
            "corpusid": 3,
            "title": "kept",
            "abstract": "work abstract",
            "abstract_source": "openalex",
        },
        # A work several papers chose keeps its abstract out, as in search.
        {"corpusid": 4, "title": "shared", "abstract": None, "abstract_source": None},
        {"corpusid": 5, "title": "no abstract", "abstract": None, "abstract_source": None},
    ]
    table = pq.read_table(parquet)  # pyright: ignore[reportUnknownMemberType]
    types = dict(zip(table.schema.names, table.schema.types, strict=True))
    assert (types["title"], types["corpusid"]) == (pa.string(), pa.uint64())


@needs_clickhouse
def test_topic_rows_are_the_live_papers_without_a_chosen_work(tmp_path: Path) -> None:
    unchosen = """
        INSERT INTO papers (corpusid, title, authors, externalids, source_release, is_deleted)
        VALUES (6, 'unchosen match', [], {}, '2026-11-01', 0);
        INSERT INTO paper_abstract_best VALUES (6, 'its abstract', 's2', NULL);
        INSERT INTO paper_xwalk VALUES (6, 60, 'title', 2, false, false);
    """
    rows = clickhouse_local(
        f"{up()}{ROWS}{unchosen}{TOPIC_INPUT_SQL} FORMAT JSONEachRow;\n",
        tmp_path / "db",
        start="0",
        stop="100",
    )
    # 2 is deleted; 3 and 4 have a chosen work.
    assert rows == [
        {"corpusid": 1, "title": "new title", "abstract": "own abstract", "abstract_source": "s2"},
        {"corpusid": 5, "title": "no abstract", "abstract": None, "abstract_source": None},
        {
            "corpusid": 6,
            "title": "unchosen match",
            "abstract": "its abstract",
            "abstract_source": "s2",
        },
    ]


async def test_each_source_names_the_query_it_sends(tmp_path: Path) -> None:
    sent: list[str] = []

    def answer(request: httpx.Request) -> httpx.Response:
        sent.append(request.content.decode())
        return httpx.Response(200, content=b"")

    config = ClickHouseConfig(
        url=HttpUrl("http://clickhouse:8123"),
        user="reader",
        password=SecretStr("dev"),
        timeout_seconds=1,
    )
    async with connect(config, transport=httpx.MockTransport(answer)) as ch:
        for source, query in ((ch.embedding_inputs, INPUT_SQL), (ch.topic_inputs, TOPIC_INPUT_SQL)):
            await source.export_inputs(0, 100, tmp_path / "shard.parquet")
            assert await source.input_query() == query
            assert sent.pop() == f"{query} FORMAT Parquet"
    assert INPUT_SQL != TOPIC_INPUT_SQL


@needs_clickhouse
def test_the_plan_counts_live_papers_per_shard(tmp_path: Path) -> None:
    rows = clickhouse_local(
        f"{up()}{ROWS}{SHARD_PAPERS_SQL} FORMAT JSONEachRow;\n", tmp_path / "db", width="100"
    )
    assert rows == [
        {"shard": 0, "papers": 4, "highest": 5},
        {"shard": 1, "papers": 1, "highest": 100},
    ]


@needs_clickhouse
def test_the_guard_reads_the_tables_the_inputs_come_from(tmp_path: Path) -> None:
    sql = (
        f"{up()}{ROWS}{live_tables_sql(TABLES)} FORMAT JSONEachRow;\n"
        f"{unfinished_mutations_sql(TABLES)} FORMAT JSONEachRow;\n"
    )
    rows = clickhouse_local(sql, tmp_path / "db")
    assert sorted(row["name"] for row in rows) == sorted(TABLES)
