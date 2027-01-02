"""ClickHouse migrations against the dataset contracts.

Apart from the file format, every check applies the migrations with ``clickhouse local``.
"""

from __future__ import annotations

import itertools
import re
from pathlib import Path
from typing import Any

import pytest

from openknowledge_contracts.sources import all_contracts
from openknowledge_contracts.tables import DatasetContract
from openknowledge_contracts.tables.clickhouse import Column, table_columns
from tests.clickhouse_local import (
    MIGRATIONS,
    clickhouse_local,
    down,
    migrations,
    needs_clickhouse,
    run,
    section,
    up,
)

type Catalog = dict[str, list[dict[str, Any]]]

# Tables that hold no dataset: which objects were loaded into which table, and which release each
# table holds.
BOOKKEEPING = {"loads", "applied", "indexed"}
DERIVED = {
    "papers_slim",
    "citation_edges_out",
    "citation_edges_in",
    "paper_xwalk",
    "paper_abstract_best",
    "paper_abstract_best_invalidations",
    "paper_embedding_locations",
    "paper_groups",
    "paper_links",
    "paper_flags",
    "paper_vectors",
    "s2orc_citation_contexts",
    "paper_archetypes",
}


def test_every_migration_is_a_numbered_goose_file_with_up_and_down() -> None:
    assert migrations()
    for path in migrations():
        assert re.fullmatch(r"\d{5}_\w+\.sql", path.name), path.name
        lines = path.read_text().splitlines()
        assert lines[:2] == ["-- +goose NO TRANSACTION", "-- +goose Up"], path.name
        assert "-- +goose Down" in lines, path.name


@pytest.fixture(scope="module")
def catalog(tmp_path_factory: pytest.TempPathFactory) -> Catalog:
    """``system.columns`` and ``system.tables`` after applying every migration."""
    sql = f"""
        {up()}
        SELECT table, name, type, default_kind, default_expression FROM system.columns
        WHERE database = currentDatabase() ORDER BY table, position FORMAT JSONEachRow;
        SELECT name AS table, engine_full, sorting_key FROM system.tables
        WHERE database = currentDatabase() FORMAT JSONEachRow;
    """
    rows = clickhouse_local(sql, tmp_path_factory.mktemp("clickhouse"))
    return {
        "columns": [row for row in rows if "type" in row],
        "tables": [row for row in rows if "engine_full" in row],
    }


@needs_clickhouse
def test_the_migrations_create_the_dataset_bookkeeping_and_derived_tables(
    catalog: Catalog,
) -> None:
    created = sorted(table["table"] for table in catalog["tables"])
    assert created == sorted(
        {contract.table for contract in all_contracts()} | BOOKKEEPING | DERIVED
    )


def expression(column: Column) -> tuple[str, str]:
    if column.materialized:
        return "MATERIALIZED", column.materialized
    return ("DEFAULT", column.default) if column.default else ("", "")


@needs_clickhouse
@pytest.mark.parametrize("contract", all_contracts(), ids=lambda c: c.name)
def test_columns_match_the_contract(catalog: Catalog, contract: DatasetContract) -> None:
    actual = [
        (c["name"], c["type"], c["default_kind"], c["default_expression"])
        for c in catalog["columns"]
        if c["table"] == contract.table
    ]
    expected = [(c.name, c.type, *expression(c)) for c in table_columns(contract)]
    assert actual == expected


@needs_clickhouse
@pytest.mark.parametrize("contract", all_contracts(), ids=lambda c: c.name)
def test_tables_keep_the_highest_version_per_key(
    catalog: Catalog, contract: DatasetContract
) -> None:
    (table,) = [t for t in catalog["tables"] if t["table"] == contract.table]
    assert table["engine_full"].startswith("ReplacingMergeTree(version, is_deleted) ")
    assert table["sorting_key"] == ", ".join(contract.key)


@needs_clickhouse
def test_up_and_down_rerun_and_down_drops_every_table_up_created(tmp_path: Path) -> None:
    """Goose records a version only after a file ran, so a crashed migration runs again."""
    sql = f"""
        {up(2)}
        {down(2)}
        SELECT name FROM system.tables WHERE database = currentDatabase() FORMAT JSONEachRow;
    """
    assert clickhouse_local(sql, tmp_path) == []


@needs_clickhouse
def test_authors_papercount_upgrade_preserves_counts_and_refuses_lossy_rollback(
    tmp_path: Path,
) -> None:
    migration = MIGRATIONS / "00011_make_authors_papercount_nullable.sql"
    upgrade, downgrade = section(migration, "Up"), section(migration, "Down")
    existing = [
        {"authorid": "1", "papercount": 0, "citationcount": 7, "hindex": 2},
        {"authorid": "2", "papercount": 4294967295, "citationcount": 9, "hindex": 3},
    ]
    select = (
        "SELECT authorid, papercount, citationcount, hindex FROM authors "
        "ORDER BY authorid FORMAT JSONEachRow;"
    )
    assert (
        clickhouse_local(
            f"""
        {section(MIGRATIONS / "00005_create_authors.sql", "Up")}
        INSERT INTO authors (authorid, papercount, citationcount, hindex)
        VALUES ('1', 0, 7, 2), ('2', 4294967295, 9, 3);
        {upgrade}
        {upgrade}
        {downgrade}
        ALTER TABLE authors MODIFY COLUMN papercount
        DEFAULT toUInt32(throwIf(1, 'interrupted rollback'));
        {upgrade}
        {select}
        """,
            tmp_path,
        )
        == existing
    )
    clickhouse_local("INSERT INTO authors (authorid, papercount) VALUES ('3', NULL);", tmp_path)
    refused = run(downgrade, tmp_path)
    assert refused.returncode != 0
    assert "authors.papercount contains NULL; rollback refused" in refused.stderr
    assert clickhouse_local(select, tmp_path) == [
        *existing,
        {"authorid": "3", "papercount": None, "citationcount": 0, "hindex": 0},
    ]
    assert clickhouse_local(
        "SELECT type, default_kind FROM system.columns WHERE database = currentDatabase() "
        "AND table = 'authors' AND name = 'papercount' FORMAT JSONEachRow;",
        tmp_path,
    ) == [{"type": "Nullable(UInt32)", "default_kind": ""}]


@needs_clickhouse
@pytest.mark.parametrize("unknown", ["url", "title", "venue", "authors"])
def test_papers_metadata_upgrade_and_safe_rollback(tmp_path: Path, unknown: str) -> None:
    migration = MIGRATIONS / "00013_make_papers_metadata_nullable.sql"
    upgrade, downgrade = section(migration, "Up"), section(migration, "Down")
    select = (
        "SELECT corpusid, url, title, venue, authors FROM papers "
        "ORDER BY corpusid FORMAT JSONEachRow;"
    )
    existing = clickhouse_local(
        f"""
        {section(MIGRATIONS / "00001_create_papers.sql", "Up")}
        INSERT INTO papers (corpusid, url, title, venue, authors)
        VALUES (1, 'https://example.org/1', 'Title', 'Venue', [('1', 'Author')]),
               (2, '', '', '', []), (3, 'Null', 'Null', 'Null', []);
        {select}
        """,
        tmp_path,
    )
    assert clickhouse_local(f"{upgrade}{upgrade}{select}", tmp_path) == existing
    assert (
        clickhouse_local(
            "SELECT authors_is_null FROM papers ORDER BY corpusid FORMAT JSONEachRow;", tmp_path
        )
        == [{"authors_is_null": False}] * 3
    )
    assert clickhouse_local(f"{downgrade}{downgrade}{select}", tmp_path) == existing
    # Recover an ALTER that completed before its migration version was recorded.
    clickhouse_local(
        "ALTER TABLE papers MODIFY COLUMN url DEFAULT toString(throwIf(1, 'interrupted rollback'));"
        + upgrade,
        tmp_path,
    )
    column, value = ("authors_is_null", "true") if unknown == "authors" else (unknown, "NULL")
    clickhouse_local(
        f"INSERT INTO papers (corpusid, url, title, venue, authors_is_null) "
        f"VALUES (4, '', '', '', false); ALTER TABLE papers UPDATE {column} = {value} "
        "WHERE corpusid = 4 SETTINGS mutations_sync = 2;",
        tmp_path,
    )
    stored = "SELECT * FROM papers ORDER BY corpusid FORMAT JSONEachRow;"
    before = clickhouse_local(stored, tmp_path)
    refused = run(downgrade, tmp_path)
    assert refused.returncode != 0
    assert "papers metadata contains NULL; rollback refused" in refused.stderr
    assert clickhouse_local(f"{upgrade}{stored}", tmp_path) == before


@needs_clickhouse
@pytest.mark.parametrize("whole_journal_null", [False, True])
def test_papers_journal_upgrade_and_safe_rollback(tmp_path: Path, whole_journal_null: bool) -> None:
    migration = MIGRATIONS / "00012_make_papers_journal_name_nullable.sql"
    upgrade, downgrade = section(migration, "Up"), section(migration, "Down")
    select = (
        "SELECT corpusid, journal, journal_is_null FROM papers "
        "ORDER BY corpusid FORMAT JSONEachRow;"
    )
    existing = clickhouse_local(
        f"""
        {section(MIGRATIONS / "00001_create_papers.sql", "Up")}
        INSERT INTO papers (corpusid, journal, journal_is_null)
        VALUES (1, ('J', '1-10', '7'), false), (2, ('', NULL, ''), false),
               (3, ('Null', '', NULL), false), (4, ('', NULL, NULL), true);
        {select}
        """,
        tmp_path,
    )
    assert clickhouse_local(f"{upgrade}{upgrade}{select}", tmp_path) == existing
    assert clickhouse_local(f"{downgrade}{downgrade}{select}", tmp_path) == existing
    rejected = run(
        "INSERT INTO papers (corpusid, journal) SELECT 5, "
        "CAST(tuple(NULL, 'p', 'v'), "
        "'Tuple(name Nullable(String), pages Nullable(String), volume Nullable(String))');",
        tmp_path,
    )
    assert rejected.returncode != 0
    assert clickhouse_local(select, tmp_path) == existing
    # A completed ALTER without a recorded migration version can be replayed.
    clickhouse_local(upgrade, tmp_path)
    clickhouse_local(
        "INSERT INTO papers (corpusid, journal, journal_is_null) "
        f"VALUES (5, (NULL, '11-20', '8'), {int(whole_journal_null)}), (6, DEFAULT, true);",
        tmp_path,
    )
    before = clickhouse_local(select, tmp_path)
    assert before[-2:] == [
        {
            "corpusid": 5,
            "journal": {"name": None, "pages": "11-20", "volume": "8"},
            "journal_is_null": whole_journal_null,
        },
        {
            "corpusid": 6,
            "journal": {"name": None, "pages": None, "volume": None},
            "journal_is_null": True,
        },
    ]
    refused = run(downgrade, tmp_path)
    assert refused.returncode != 0
    assert "papers.journal.name contains NULL; rollback refused" in refused.stderr
    assert clickhouse_local(f"{upgrade}{select}", tmp_path) == before
    assert clickhouse_local(
        "SELECT count() AS pending FROM system.mutations "
        "WHERE database = currentDatabase() AND table = 'papers' AND NOT is_done "
        "FORMAT JSONEachRow;",
        tmp_path,
    ) == [{"pending": 0}]


@needs_clickhouse
@pytest.mark.parametrize("order", list(itertools.permutations(range(3))))
def test_replays_converge_whatever_order_batches_land_in(
    tmp_path: Path, order: tuple[int, ...]
) -> None:
    """Corpus 1 is deleted by a later release, 2 restored by one, 3 deleted within one."""
    first, second = "2026-09-29", "2026-10-06"

    def row(corpusid: int, release: str, is_deleted: int) -> str:
        return f"({corpusid}, 'm', 'r{release}', '{release}', 'raw', {is_deleted})"

    batches = [
        [row(1, second, 1), row(2, second, 0)],
        [row(1, first, 0), row(2, first, 1)],
        [row(3, first, 1), row(3, first, 0)],
    ]
    landed = [batches[index] for index in order]
    inserts = "\n".join(
        "INSERT INTO tldrs (corpusid, model, text, source_release, source_object, is_deleted)"
        f" VALUES {', '.join(batch)};"
        for batch in [*landed, *landed]
    )
    sql = f"""
        {section(MIGRATIONS / "00004_create_tldrs.sql", "Up")}
        {inserts}
        SELECT corpusid, text FROM tldrs FINAL ORDER BY corpusid FORMAT JSONEachRow;
    """
    assert clickhouse_local(sql, tmp_path) == [{"corpusid": 2, "text": f"r{second}"}]


@needs_clickhouse
def test_edge_citationid_upgrade_and_rollback_preserve_existing_edges(tmp_path: Path) -> None:
    migration = MIGRATIONS / "00018_add_citation_edges_citationid.sql"
    upgrade, downgrade = section(migration, "Up"), section(migration, "Down")
    migration_in = MIGRATIONS / "00020_add_citation_edges_in_citationid.sql"
    upgrade_in, downgrade_in = section(migration_in, "Up"), section(migration_in, "Down")
    sql = f"""
        {section(MIGRATIONS / "00015_create_citation_edges.sql", "Up")}
        INSERT INTO citation_edges_out VALUES (1, 2, false, 0);
        INSERT INTO citation_edges_in VALUES (1, 2, false, 0);
        {upgrade}
        {upgrade}
        {upgrade_in}
        {upgrade_in}
        SELECT citationid FROM citation_edges_out FORMAT JSONEachRow;
        SELECT citationid FROM citation_edges_in FORMAT JSONEachRow;
        {downgrade_in}
        {downgrade_in}
        SELECT * FROM citation_edges_in FORMAT JSONEachRow;
        SELECT name FROM system.columns
        WHERE table = 'citation_edges_out' AND name = 'citationid' FORMAT JSONEachRow;
        {downgrade}
        {downgrade}
        SELECT * FROM citation_edges_out FORMAT JSONEachRow;
    """
    assert clickhouse_local(sql, tmp_path) == [
        {"citationid": 0},
        {"citationid": 0},
        {"citing": 1, "cited": 2, "isinfluential": False, "intents": 0},
        {"name": "citationid"},
        {"citing": 1, "cited": 2, "isinfluential": False, "intents": 0},
    ]


@needs_clickhouse
def test_paper_xwalk_title_key_upgrade_and_refused_rollback(tmp_path: Path) -> None:
    migration = MIGRATIONS / "00053_add_paper_xwalk_title_key.sql"
    upgrade, downgrade = section(migration, "Up"), section(migration, "Down")
    select = "SELECT corpusid, match_key FROM paper_xwalk ORDER BY corpusid FORMAT JSONEachRow;"
    sql = f"""
        {section(MIGRATIONS / "00024_create_paper_xwalk.sql", "Up")}
        INSERT INTO paper_xwalk (corpusid, work_id, match_key, rank, chosen, shared_work)
        VALUES (1, 10, 'mag', 1, 1, 0);
        {upgrade}
        {upgrade}
        {downgrade}
        {upgrade}
        INSERT INTO paper_xwalk (corpusid, work_id, match_key, rank, chosen, shared_work)
        VALUES (2, 20, 'title', 1, 1, 0);
        {select}
    """
    existing = [{"corpusid": 1, "match_key": "mag"}, {"corpusid": 2, "match_key": "title"}]
    assert clickhouse_local(sql, tmp_path) == existing
    refused = run(downgrade, tmp_path)
    assert refused.returncode != 0
    assert "paper_xwalk holds title matches; rollback refused" in refused.stderr
    assert clickhouse_local(select, tmp_path) == existing


def _archetype_rows(*corpusids: int, source: str = "gs://b/tags/shard-000000.parquet") -> str:
    return ", ".join(
        f"('archetype-v05-r1', {corpusid}, 'ok-corpus-2026-12-08', 's2_abstract', "
        "'title_abstract', 's2', 'v05_production_seed20261120', 'w', 'c', 181, false, "
        "[0.9, 0.05, 0.05], [2], [2], ['empirical'], [], 0.97, false, "
        f"'2026-12-28 10:00:00.000', '{source}', 7)"
        for corpusid in corpusids
    )


@needs_clickhouse
def test_paper_archetypes_refuses_a_repeated_shard_load(tmp_path: Path) -> None:
    """A retried or repeated INSERT of one shard, with its token, adds nothing; rows stay as
    they were, so a plain count without FINAL is exact."""
    migration = MIGRATIONS / "00058_create_paper_archetypes.sql"

    def load(token: str, rows: str) -> str:
        return (
            f"INSERT INTO paper_archetypes SETTINGS insert_deduplication_token = '{token}' "
            f"VALUES {rows};"
        )

    shard0 = _archetype_rows(1, 2)
    shard1 = _archetype_rows(100001, source="gs://b/tags/shard-000001.parquet")
    count = (
        "SELECT count() AS rows, uniqExact(tag_run, corpusid) AS keys FROM paper_archetypes "
        "FORMAT JSONEachRow;"
    )
    sql = f"""
        {section(migration, "Up")}
        {load("archetype-v05-r1/shard-000000@7", shard0)}
        {load("archetype-v05-r1/shard-000000@7", shard0)}
        {load("archetype-v05-r1/shard-000001@8", shard1)}
        {load("archetype-v05-r1/shard-000000@7", shard0)}
        {count}
    """
    assert clickhouse_local(sql, tmp_path) == [{"rows": 3, "keys": 3}]
