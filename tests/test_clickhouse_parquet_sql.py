"""The Parquet load SQL, run with ``clickhouse local`` on files in OpenAlex's own Arrow types.

The types copy the footer of the 2026-10-14 works files; a fixture names only the columns the
load reads, since ClickHouse reads no other.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from openknowledge_adapters.clickhouse.load_sql import query_parameters, sql_sha256
from openknowledge_adapters.clickhouse.parquet_sql import (
    SELECTS,
    broken_indexes_query,
    parquet_duplicates_parameters,
    parquet_duplicates_query,
    parquet_upsert_query,
)
from openknowledge_adapters.clickhouse.tables import (
    stage_statements,
    staging_table,
    swap_statements,
)
from openknowledge_contracts.tables import DatasetContract
from openknowledge_contracts.tables.clickhouse import table_columns
from openknowledge_contracts.tables.fields import ArrowField, fields_of
from openknowledge_contracts.tables.openalex import (
    CONTRACTS,
    OPENALEX_SOURCES,
    WORKS,
    WORKS_ABSTRACTS,
)
from openknowledge_contracts.tables.openalex.fields import id_prefix
from openknowledge_contracts.tables.openalex.work_projections import WORK_PROJECTIONS
from tests.clickhouse_local import clickhouse_local, needs_clickhouse, run, up

RELEASE = "2026-10-14"


def archived(field: ArrowField) -> ArrowField:
    """``field`` as OpenAlex's Parquet holds it: IDs and labels as text, everything nullable."""
    type_ = field.type
    if id_prefix(field) is not None or isinstance(type_, pa.DictionaryType):
        type_ = pa.string()
    elif isinstance(type_, pa.ListType):
        item = cast("pa.ListType[pa.DataType]", type_).value_field
        type_ = pa.list_(archived(item))
    elif isinstance(type_, pa.StructType):
        type_ = pa.struct([archived(member) for member in fields_of(type_)])
    return pa.field(field.name, type_)


def archive_fields(fields: list[ArrowField]) -> list[ArrowField]:
    """The Parquet columns ``fields`` are read from, without the ``has_<struct>`` flags."""
    flags = {f"has_{field.name}" for field in fields if isinstance(field.type, pa.StructType)}
    return [archived(field) for field in fields if field.name not in flags]


_WORKS_FIELDS = fields_of(WORKS.source)
# The columns after updated_date copy the work's own record.
_RECORD = _WORKS_FIELDS[[f.name for f in _WORKS_FIELDS].index("updated_date") + 1 :]

_S, _B, _LIST = pa.string(), pa.bool_(), pa.list_(pa.string())
_SOURCE = pa.struct(
    [
        ("id", _S), ("display_name", _S), ("issn_l", _S), ("issn", _LIST), ("is_oa", _B),
        ("is_in_doaj", _B), ("is_core", _B), ("listed_in", _LIST), ("host_organization", _S),
        ("host_organization_name", _S), ("host_organization_lineage", _LIST),
        ("host_organization_lineage_names", _LIST), ("type", _S),
    ]
)  # fmt: skip
_LOCATION = pa.struct(
    [
        ("id", _S), ("doi", _S), ("source", _SOURCE), ("is_oa", _B), ("is_published", _B),
        ("landing_page_url", _S), ("pdf_url", _S), ("raw_source_name", _S), ("raw_type", _S),
        ("provenance", _S), ("license", _S), ("license_id", _S), ("version", _S),
        ("is_accepted", _B),
    ]
)  # fmt: skip
WORKS_FILE = pa.schema(
    [
        ("id", _S),
        ("doi", _S),
        ("title", _S),
        ("ids", pa.map_(_S, _S)),
        ("publication_year", pa.int32()),
        ("language", _S),
        ("type", _S),
        ("primary_location", _LOCATION),
        ("best_oa_location", _LOCATION),
        ("open_access", pa.struct([("is_oa", _B), ("oa_status", _S),
                                   ("any_repository_has_fulltext", _B), ("oa_url", _S)])),
        ("is_paratext", _B),
        ("is_retracted", _B),
        ("is_xpac", _B),
        ("abstract_inverted_index", _S),
        ("has_content", pa.struct([("pdf", _B), ("grobid_xml", _B)])),
        ("has_fulltext", _B),
        ("updated_date", pa.timestamp("us", tz="UTC")),
        *((f.name, f.type) for f in archive_fields(_RECORD) if f.name != "ids"),
    ]
)  # fmt: skip

FULL_LOCATION = {
    "landing_page_url": "https://example.org/landing",
    "pdf_url": "https://example.org/a.pdf",
    "license": "cc-by",
    "version": "publishedVersion",
    "source": {"id": "https://openalex.org/S123", "issn": ["1234-5678"]},
}


def work(
    id: str | None,
    *,
    doi: str | None = "https://doi.org/10.1/x",
    title: str = "A title",
    ids: dict[str, str] | None = None,
    updated_date: str = "2026-10-01T00:00:00",
    best_oa: dict[str, Any] | None = FULL_LOCATION,
    has_content: tuple[bool, bool] | None = (False, False),
    abstract: str | None = None,
    is_retracted: bool | None = False,
) -> dict[str, Any]:
    return {
        "id": id,
        "doi": doi,
        "title": title,
        "ids": list((ids or {}).items()),
        "publication_year": 2020,
        "language": "en",
        "type": "article",
        "primary_location": best_oa,
        "best_oa_location": best_oa,
        "open_access": {"is_oa": best_oa is not None, "oa_status": "gold"},
        "is_paratext": False,
        "is_retracted": is_retracted,
        "is_xpac": False,
        "abstract_inverted_index": abstract,
        "has_content": None
        if has_content is None
        else {"pdf": has_content[0], "grobid_xml": has_content[1]},
        "has_fulltext": False,
        "updated_date": datetime.fromisoformat(updated_date).replace(tzinfo=UTC),
    }


def write_works(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows, schema=WORKS_FILE)
    pq.write_table(table, path)  # pyright: ignore[reportUnknownMemberType]


def params(path: Path, release: str = RELEASE) -> dict[str, str]:
    return query_parameters(
        source_file=str(path), release=release, source_object=f"gs://raw/openalex/{path.name}"
    )


def load_and_select(
    workdir: Path, contract: DatasetContract, name: str
) -> dict[str, dict[str, Any]]:
    """Every row loaded from ``name``, by work ID as text, with times printed in UTC."""
    columns = ", ".join(c.name for c in table_columns(contract) if not c.materialized)
    sql = f"""
        SET session_timezone = 'UTC';
        {up()}
        {parquet_upsert_query(contract, "file")};
        SELECT {columns} FROM {contract.table} ORDER BY work_id FORMAT JSONEachRow;
    """
    rows = clickhouse_local(sql, workdir / "db", **params(workdir / name))
    return {str(row["work_id"]): row for row in rows}


def test_each_parquet_projection_fills_its_contract_in_order() -> None:
    for contract in CONTRACTS.values():
        assert list(SELECTS[contract.name]) == contract.source.names


@needs_clickhouse
def test_a_works_file_lands_with_normalised_ids(tmp_path: Path) -> None:
    # In the archive's own folder, which must not stand in for the file's updated_date.
    name = "updated_date=2026-10-14/part_0000.parquet"
    record = {
        "created_date": datetime(2026, 10, 1, microsecond=123456, tzinfo=UTC),
        "awards": [{"id": "https://openalex.org/G7", "funder_id": "https://openalex.org/F9"}],
        "funders": [{"id": "https://openalex.org/F9", "display_name": "A funder"}],
        "apc_paid": {"value": 9.5, "currency": "USD"},
    }
    write_works(
        tmp_path / name,
        [
            record
            | work(
                "https://openalex.org/W2741809807",
                doi="https://doi.org/10.1000/ABC.Def",
                ids={
                    "openalex": "https://openalex.org/W2741809807",
                    "doi": "https://doi.org/10.1000/ABC.Def",
                    "pmid": "https://pubmed.ncbi.nlm.nih.gov/12345678",
                    "mag": "2741809807",
                },
                updated_date="2026-10-12T03:04:05.123456",
                has_content=(True, False),
                abstract='{"a":[0]}',
                is_retracted=True,
            ),
            work(
                "https://openalex.org/W5",
                doi=None,
                ids={"openalex": "https://openalex.org/W5"},
                best_oa=None,
                has_content=None,
                abstract=None,
                is_retracted=None,
            ),
            work("https://openalex.org/W6", doi="doi:10.5555/X"),
            work("https://openalex.org/W7", doi="https://dx.doi.org/10.1/Y"),
            work("https://openalex.org/W8", doi="not-a-doi"),
        ],
    )
    rows = load_and_select(tmp_path, WORKS, name)
    assert (
        rows["2741809807"].items()
        >= {
            "doi_norm": "10.1000/abc.def",
            "pmid": 12345678,
            "mag": 2741809807,
            "updated_date": "2026-10-12 03:04:05",
            "best_oa_source_id": "https://openalex.org/S123",
            "best_oa_license": "cc-by",
            "has_pdf": True,
            "has_grobid_xml": False,
            "has_abstract": True,
            "is_retracted": True,
            "created_date": "2026-10-01 00:00:00.123456",
            "has_apc_paid": True,
            "has_apc_list": False,
            "source_release": RELEASE,
            "removed": False,
        }.items()
    )
    assert (
        rows["5"].items()
        >= {
            "doi_norm": None,
            "pmid": None,
            "mag": None,
            "best_oa_pdf_url": None,
            "best_oa_source_id": None,
            "is_oa": False,
            "has_pdf": None,
            "has_abstract": False,
            "is_retracted": None,
        }.items()
    )
    assert [rows[k]["doi_norm"] for k in ("6", "7", "8")] == ["10.5555/x", "10.1/y", None]
    assert rows["2741809807"]["ids"]["pmid"] == "https://pubmed.ncbi.nlm.nih.gov/12345678"
    assert rows["2741809807"]["awards"][0] | {"display_name": None} == {
        "id": 7, "display_name": None, "funder_award_id": None, "funder_id": 9,
        "funder_display_name": None,
    }  # fmt: skip
    assert rows["2741809807"]["funders"][0]["id"] == 9 and rows["5"]["funders"] == []


@needs_clickhouse
@pytest.mark.parametrize(
    "bad",
    [
        "https://openalex.org/A123",
        "W123",
        "https://openalex.org/W",
        "https://openalex.org/W" + "1" * 20,
        None,
    ],
)
@pytest.mark.parametrize("contract", [WORKS, WORKS_ABSTRACTS], ids=lambda c: c.name)
def test_an_id_that_is_not_a_work_stops_the_insert(
    tmp_path: Path, bad: str | None, contract: DatasetContract
) -> None:
    write_works(tmp_path / "w.parquet", [work("https://openalex.org/W1"), work(bad)])
    result = run(
        f"{up()}\n{parquet_upsert_query(contract, 'file')};", tmp_path / "db",
        **params(tmp_path / "w.parquet"),
    )  # fmt: skip
    assert result.returncode != 0
    assert f"{contract.table}: id breaks the contract" in result.stderr


def decode(index: str | None) -> str:
    if index in (None, "", "null"):
        return ""
    pairs: list[tuple[str, list[int]]] = json.loads(index, object_pairs_hook=list)
    return " ".join(w for _, w in sorted((p, w) for w, ps in pairs if w != "" for p in ps))


INDEXES = {
    1: '{"Results":[0],"show,":[1],"that":[2],"it":[3],"works.":[4]}',
    2: '{"the":[0,3],"cat":[1],"saw":[2],"dog":[4]}',
    3: '{"\\u00dcber":[0],"die":[1],"Größe":[2],"von":[3],"细胞":[4]}',
    4: "{}",
    5: None,
    6: '{"gap":[0],"here":[5],"then":[9]}',
    7: '{"b":[1],"a":[1],"x":[0]}',
    8: "{ }",
    9: '{"proportional":[36],"proportional":[66],"is":[35]}',
    10: '{"of":[5],"the":[6],"":[7],"Savannah":[8]}',
    11: '{"proportional":[36],"":[40],"proportional":[66],"is":[35]}',
    12: '{"a":[1],"a":[1],"x":[0]}',
}


@needs_clickhouse
def test_the_rebuilt_abstract_matches_a_python_decode(tmp_path: Path) -> None:
    write_works(
        tmp_path / "a.parquet",
        [work(f"https://openalex.org/W{k}", abstract=v) for k, v in INDEXES.items()],
    )
    rows = load_and_select(tmp_path, WORKS_ABSTRACTS, "a.parquet")
    got = {int(key): row["abstract"] for key, row in rows.items()}
    flags = load_and_select(tmp_path, WORKS, "a.parquet")
    assert all(not row["index_broken"] for row in rows.values())
    assert {k: flags[str(k)]["has_abstract"] for k in got} == {k: v != "" for k, v in got.items()}
    assert got == {k: decode(v) for k, v in INDEXES.items()}
    assert got[1] == "Results show, that it works." and got[2] == "the cat saw the dog"
    assert got[3] == "Über die Größe von 细胞" and got[6] == "gap here then" and got[7] == "x a b"
    assert got[4] == got[5] == got[8] == ""
    assert got[9] == "is proportional proportional"
    assert got[10] == "of the Savannah"
    assert got[11] == "is proportional proportional"
    assert got[12] == "x a a"


BROKEN = [
    '{"neg":[-1]}',
    '{"big":[4294967296]}',
    '{"half":[1.5]}',
    '{"a":["x"]}',
    '{"a":0}',
    "[1, 2]",
    "not json",
    '{"empty":[]}',
    '{"":[0]}',
    '{"a":[0],"a":[-1]}',
    '{"a":[0],"":[-1]}',
]


@needs_clickhouse
def test_a_broken_index_loads_an_empty_abstract_and_is_counted(tmp_path: Path) -> None:
    write_works(
        tmp_path / "a.parquet",
        [
            work("https://openalex.org/W1", abstract=INDEXES[2]),
            work("https://openalex.org/W2", abstract=None),
            *(work(f"https://openalex.org/W{10 + i}", abstract=v) for i, v in enumerate(BROKEN)),
        ],
    )
    rows = load_and_select(tmp_path, WORKS_ABSTRACTS, "a.parquet")
    flags = load_and_select(tmp_path, WORKS, "a.parquet")
    got = {k: (r["abstract"], r["index_broken"], flags[k]["has_abstract"]) for k, r in rows.items()}
    assert got == {
        "1": ("the cat saw the dog", False, True),
        "2": ("", False, False),
        **{str(10 + i): ("", True, True) for i in range(len(BROKEN))},
    }
    query = broken_indexes_query(WORKS_ABSTRACTS)
    assert query is not None and broken_indexes_query(WORKS) is None
    (count,) = clickhouse_local(
        f"{query} FORMAT JSONEachRow;",
        tmp_path / "db",
        release=RELEASE,
        table=WORKS_ABSTRACTS.table,
    )
    assert int(count["rows"]) == len(BROKEN)


def duplicates(workdir: Path, contract: DatasetContract, names: list[str]) -> dict[str, Any]:
    sql = parquet_duplicates_query(contract, "file") + "\nFORMAT JSONEachRow"
    files = parquet_duplicates_parameters([str(workdir / name) for name in names])
    (row,) = clickhouse_local(sql, workdir / "db", **files)
    return row


def test_the_load_sql_receipts_hash_is_unchanged() -> None:
    hashes = "".join(sql_sha256(parquet_upsert_query(c)) for c in CONTRACTS.values())
    # Receipts hold these hashes; a change reloads every OpenAlex table.
    assert hashlib.sha256(hashes.encode()).hexdigest() == (
        "389f78351cfcbb5d819335938c9c3dd2917d2a3f075cf8f4d3d54c29d93275f8"
    )


@needs_clickhouse
def test_a_staged_load_swaps_in_under_the_live_name_with_the_copys_uuid(tmp_path: Path) -> None:
    write_works(tmp_path / "b.parquet", [work("https://openalex.org/W2")])
    live, staging = WORKS.table, staging_table(WORKS.table)
    uuids = (
        "SELECT name, toString(uuid) AS uuid FROM system.tables "
        f"WHERE database = currentDatabase() AND name IN ('{live}', '{staging}') "
        "ORDER BY name FORMAT JSONEachRow;"
    )
    works = f"SELECT work_id, source_release FROM {live} ORDER BY work_id FORMAT JSONEachRow;"
    # As on the server, an Atomic database, whose tables have UUIDs; clickhouse local's own
    # reports none. There it waits forever on DROP ... SYNC, so the exchange is run alone.
    sql = f"""
        CREATE DATABASE hub ENGINE = Atomic;
        USE hub;
        {up()}
        INSERT INTO {live} (work_id, source_release) VALUES (1, '2026-10-14');
        {";".join(stage_statements(live))};
        {uuids}
        {parquet_upsert_query(WORKS, "file", into=staging)};
        {works}
        {swap_statements(live)[0]};
        {uuids}
        {works}
    """
    rows = clickhouse_local(sql, tmp_path / "db", **params(tmp_path / "b.parquet", "2027-01-13"))
    before, after = rows[:2], rows[3:5]
    assert rows[2] == {"work_id": 1, "source_release": "2026-10-14"}
    assert after == [
        {"name": live, "uuid": before[1]["uuid"]},
        {"name": staging, "uuid": before[0]["uuid"]},
    ]
    assert rows[5:] == [{"work_id": 2, "source_release": "2027-01-13"}]


@needs_clickhouse
def test_a_work_repeated_across_files_is_identical_or_conflicting(tmp_path: Path) -> None:
    write_works(tmp_path / "x.parquet", [work("https://openalex.org/W5", title="T")])
    write_works(tmp_path / "y.parquet", [work("https://openalex.org/W5", title="T")])
    write_works(tmp_path / "z.parquet", [work("https://openalex.org/W5", title="U")])
    assert duplicates(tmp_path, WORKS, ["x.parquet", "y.parquet"]) == {
        "identical_rows": 1,
        "conflicting_keys": 0,
        "examples": [],
    }
    assert duplicates(tmp_path, WORKS, ["x.parquet", "z.parquet"])["examples"] == ["(5)"]
    # A release checks all of its 1,898 works files in one query.
    names = [f"updated_date=2026-10-{i % 28 + 1:02d}/part_{i:04d}.parquet" for i in range(1898)]
    for name in names:
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).hardlink_to(tmp_path / "x.parquet")
    assert duplicates(tmp_path, WORKS, names)["identical_rows"] == 1897


SOURCES_FILE = pa.schema(
    [
        ("id", _S), ("issn_l", _S), ("display_name", _S), ("host_organization", _S),
        ("host_organization_name", _S), ("is_oa", _B), ("is_in_doaj", _B), ("is_core", _B),
        ("homepage_url", _S), ("country_code", _S), ("type", _S),
        ("updated_date", pa.timestamp("us", tz="UTC")),
    ]
)  # fmt: skip


def write_sources(path: Path, ids: list[str]) -> None:
    rows = [
        {
            "id": id,
            "display_name": "A Journal",
            "type": "journal",
            "is_oa": True,
            "updated_date": datetime(2026, 2, 9, 1, 2, 3, 456, tzinfo=UTC),
        }
        for id in ids
    ]
    table = pa.Table.from_pylist(rows, schema=SOURCES_FILE)
    pq.write_table(table, path)  # pyright: ignore[reportUnknownMemberType]


@needs_clickhouse
def test_a_sources_file_lands_with_parsed_ids_and_refuses_a_work_id(tmp_path: Path) -> None:
    write_sources(
        tmp_path / "s.parquet", ["https://openalex.org/S4210194219", "https://openalex.org/S7"]
    )
    columns = ", ".join(c.name for c in table_columns(OPENALEX_SOURCES) if not c.materialized)
    sql = f"""
        SET session_timezone = 'UTC';
        {up()}
        {parquet_upsert_query(OPENALEX_SOURCES, "file")};
        SELECT {columns} FROM openalex_sources ORDER BY source_id FORMAT JSONEachRow;
    """
    rows = clickhouse_local(sql, tmp_path / "db", **params(tmp_path / "s.parquet"))
    assert [row["source_id"] for row in rows] == [7, 4210194219]
    assert rows[0].items() >= {
        "display_name": "A Journal", "type": "journal", "is_oa": True, "issn_l": None,
        "updated_date": "2026-02-09 01:02:03", "removed": False,
    }.items()  # fmt: skip
    write_sources(tmp_path / "bad.parquet", ["https://openalex.org/W1"])
    sql = f"{parquet_upsert_query(OPENALEX_SOURCES, 'file')};"
    result = run(sql, tmp_path / "db", **params(tmp_path / "bad.parquet"))
    assert result.returncode != 0
    assert "openalex_sources: id breaks the contract" in result.stderr


def entity_fields(contract: DatasetContract) -> list[ArrowField]:
    """The Parquet columns of ``contract``, with its key as OpenAlex's URL ``id``."""
    fields = archive_fields(fields_of(contract.source))
    return [pa.field("id", pa.string()) if f.name in contract.key else f for f in fields]


@needs_clickhouse
def test_nested_work_projections_round_trip(tmp_path: Path) -> None:
    schema = pa.schema(
        {
            field.name: field for contract in WORK_PROJECTIONS for field in entity_fields(contract)
        }.values()
    )
    rows = [
        {
            "id": "https://openalex.org/W1",
            "authorships": [
                {
                    "author": {"id": "https://openalex.org/A4"},
                    "author_position": "first",
                    "affiliations": [{"institution_ids": ["https://openalex.org/I5"]}],
                    "institutions": [{"id": "https://openalex.org/I5"}],
                }
            ],
            "corresponding_author_ids": ["https://openalex.org/A4"],
            "locations": [FULL_LOCATION],
            "primary_location": FULL_LOCATION,
            "referenced_works": ["https://openalex.org/W12345678901", None],
            "related_works": ["https://openalex.org/W2"],
            "topics": [{"id": "https://openalex.org/T3", "subfield": {"id": "subfields/1702"}}],
            "concepts": [{"id": "https://openalex.org/C41008148"}],
        },
        {"id": "https://openalex.org/W2"},
    ]
    path = tmp_path / "works.parquet"
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), path)  # pyright: ignore[reportUnknownMemberType]
    queries = [
        f"{parquet_upsert_query(contract, 'file')}; "
        f"SELECT * FROM {contract.table} ORDER BY work_id FORMAT JSONEachRow;"
        for contract in WORK_PROJECTIONS
    ]
    stored = clickhouse_local(up() + "\n".join(queries), tmp_path / "db", **params(path))
    assert [row["work_id"] for row in stored] == [1, 2] * 4
    author, no_author, location, no_location, refs, no_refs, topics, _ = stored
    (authorship,) = author["authorships"]
    assert authorship["author"]["id"] == 4 and authorship["author_position"] == "first"
    assert authorship["affiliations"][0]["institution_ids"] == [5]
    assert authorship["institutions"] == [{"id": 5}]
    assert author["institutions"] == [{"id": 5}]
    assert author["corresponding_author_ids"] == [4]
    assert no_author["authorships"] == []
    assert no_author["institutions"] == []
    assert location["locations"][0]["source"] == {"id": 123}
    assert location["has_primary_location"] is True
    assert no_location["has_primary_location"] is False
    assert no_location["primary_location"]["pdf_url"] is None
    assert no_location["locations"] == []
    # A null ID in a list keeps its place.
    assert refs["referenced_works"] == [12345678901, None] and refs["related_works"] == [2]
    assert no_refs["referenced_works"] == []
    assert topics["topics"][0]["id"] == 3
    assert topics["topics"][0]["subfield"]["id"] == "subfields/1702"
    assert topics["concepts"][0]["id"] == 41008148

    locations = CONTRACTS["works-locations"]
    duplicates = parquet_duplicates_query(locations, "file") + "\nFORMAT JSONEachRow"
    repeated = [rows[0], *rows, {**rows[1], "locations_count": 9}]
    pq.write_table(pa.Table.from_pylist(repeated, schema=schema), path)  # pyright: ignore[reportUnknownMemberType]
    assert clickhouse_local(duplicates, tmp_path / "db", source_files=str(path)) == [
        {"identical_rows": 1, "conflicting_keys": 1, "examples": ["(2)"]}
    ]

    # An ID of another entity fails the load instead of parsing.
    for dataset, column, bad in (
        ("works-references", "related_works", ["https://openalex.org/S2"]),
        ("works-authorships", "authorships", [{"author": {"id": "https://openalex.org/I4"}}]),
        ("works-locations", "locations", [{"source": {"id": "https://openalex.org/S1x"}}]),
    ):
        table = pa.Table.from_pylist([{**rows[0], column: bad}], schema=schema)
        pq.write_table(table, path)  # pyright: ignore[reportUnknownMemberType]
        rejected = run(
            parquet_upsert_query(CONTRACTS[dataset], "file"), tmp_path / "db", **params(path)
        )
        assert rejected.returncode != 0
        assert f"{CONTRACTS[dataset].table}: {column} breaks the contract" in rejected.stderr


@needs_clickhouse
def test_work_authorships_populates_institutions_from_real_shape_parquet(tmp_path: Path) -> None:
    """Real OpenAlex works Parquet leaves top-level institutions empty; derive from authorships."""
    nested_institution = pa.struct(
        [
            ("country_code", _S),
            ("display_name", _S),
            ("id", _S),
            ("lineage", pa.list_(_S)),
            ("ror", _S),
            ("type", _S),
        ]
    )
    top_institution = pa.struct(
        [
            ("id", _S),
            ("display_name", _S),
            ("ror", _S),
            ("country_code", _S),
            ("type", _S),
            ("lineage", pa.list_(_S)),
        ]
    )
    authorship = pa.struct(
        [
            (
                "author",
                pa.struct(
                    [
                        ("display_name", _S),
                        ("id", _S),
                        ("orcid", _S),
                        ("observed_orcids", pa.list_(_S)),
                    ]
                ),
            ),
            ("author_position", _S),
            (
                "affiliations",
                pa.list_(
                    pa.struct(
                        [
                            ("institution_ids", pa.list_(_S)),
                            ("raw_affiliation_string", _S),
                        ]
                    )
                ),
            ),
            ("countries", pa.list_(_S)),
            ("raw_author_name", _S),
            ("raw_orcid", _S),
            ("is_corresponding", _B),
            ("raw_affiliation_strings", pa.list_(_S)),
            ("institutions", pa.list_(nested_institution)),
        ]
    )
    schema = pa.schema(
        [
            ("id", _S),
            ("authorships", pa.list_(authorship)),
            ("authors_count", pa.int32()),
            ("corresponding_author_ids", pa.list_(_S)),
            ("corresponding_institution_ids", pa.list_(_S)),
            ("institutions", pa.list_(top_institution)),
            ("countries_distinct_count", pa.int32()),
            ("institutions_distinct_count", pa.int32()),
        ]
    )
    inst_5 = {
        "country_code": "CH",
        "display_name": "University of Zurich",
        "id": "https://openalex.org/I5",
        "lineage": ["https://openalex.org/I5"],
        "ror": "https://ror.org/02crff812",
        "type": "education",
    }
    inst_9 = {
        "country_code": "CH",
        "display_name": "ETH Zurich",
        "id": "https://openalex.org/I9",
        "lineage": ["https://openalex.org/I9"],
        "ror": "https://ror.org/05a28rw58",
        "type": "education",
    }
    rows: list[dict[str, Any]] = [
        # Real OpenAlex shape: top-level institutions is empty, authors share I5 and include a null.
        {
            "id": "https://openalex.org/W1",
            "authorships": [
                {
                    "author": {"id": "https://openalex.org/A1", "display_name": "Alice"},
                    "author_position": "first",
                    "affiliations": [{"institution_ids": ["https://openalex.org/I5"]}],
                    "countries": ["CH"],
                    "is_corresponding": True,
                    "institutions": [inst_5, {"id": None, "display_name": "Missing"}],
                },
                {
                    "author": {"id": "https://openalex.org/A2", "display_name": "Bob"},
                    "author_position": "middle",
                    "affiliations": [
                        {"institution_ids": ["https://openalex.org/I5", "https://openalex.org/I9"]}
                    ],
                    "countries": ["CH"],
                    "is_corresponding": False,
                    "institutions": [inst_5, inst_9],
                },
                {
                    "author": {"id": "https://openalex.org/A3", "display_name": "Carol"},
                    "author_position": "last",
                    "affiliations": [],
                    "countries": [],
                    "is_corresponding": False,
                    "institutions": [],
                },
            ],
            "authors_count": 3,
            "corresponding_author_ids": ["https://openalex.org/A1"],
            "corresponding_institution_ids": ["https://openalex.org/I5"],
            "institutions": [],
            "countries_distinct_count": 1,
            "institutions_distinct_count": 2,
        },
        # Work without authorships keeps an empty institutions list.
        {
            "id": "https://openalex.org/W2",
            "authorships": [],
            "authors_count": 0,
            "corresponding_author_ids": [],
            "corresponding_institution_ids": [],
            "institutions": [],
            "countries_distinct_count": 0,
            "institutions_distinct_count": 0,
        },
        # If upstream populates top-level institutions directly, keep it as-is.
        {
            "id": "https://openalex.org/W3",
            "authorships": [
                {
                    "author": {"id": "https://openalex.org/A4", "display_name": "Dan"},
                    "author_position": "first",
                    "affiliations": [],
                    "countries": [],
                    "is_corresponding": True,
                    "institutions": [inst_5],
                }
            ],
            "authors_count": 1,
            "corresponding_author_ids": ["https://openalex.org/A4"],
            "corresponding_institution_ids": [],
            "institutions": [
                {
                    "id": "https://openalex.org/I77",
                    "display_name": "Upstream Top-Level",
                    "ror": None,
                    "country_code": "US",
                    "type": "education",
                    "lineage": ["https://openalex.org/I77"],
                }
            ],
            "countries_distinct_count": 1,
            "institutions_distinct_count": 1,
        },
    ]
    path = tmp_path / "works_real_shape.parquet"
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), path)  # pyright: ignore[reportUnknownMemberType]
    contract = CONTRACTS["works-authorships"]
    loaded = clickhouse_local(
        f"{up()}\n{parquet_upsert_query(contract, 'file')};\n"
        "SELECT work_id, institutions, institutions_distinct_count "
        "FROM openalex_work_authorships ORDER BY work_id FORMAT JSONEachRow;",
        tmp_path / "db",
        **params(path),
    )
    assert loaded == [
        {"work_id": 1, "institutions": [{"id": 5}, {"id": 9}], "institutions_distinct_count": 2},
        {"work_id": 2, "institutions": [], "institutions_distinct_count": 0},
        {"work_id": 3, "institutions": [{"id": 77}], "institutions_distinct_count": 1},
    ]

    # Duplicate detection hashes the derived institutions column without error.
    dup_path = tmp_path / "works_dup.parquet"
    pq.write_table(pa.Table.from_pylist([rows[0], rows[0]], schema=schema), dup_path)  # pyright: ignore[reportUnknownMemberType]
    dup_sql = parquet_duplicates_query(contract, "file") + "\nFORMAT JSONEachRow"
    assert clickhouse_local(dup_sql, tmp_path / "db", source_files=str(dup_path)) == [
        {"identical_rows": 1, "conflicting_keys": 0, "examples": []}
    ]


@needs_clickhouse
def test_full_entities_round_trip_numeric_and_string_keys(tmp_path: Path) -> None:
    database = tmp_path / "db"
    clickhouse_local(up(), database)
    for name, row, projection, expected in (
        (
            "institutions",
            {
                "id": "https://openalex.org/I42",
                "associated_institutions": [
                    {"id": "https://openalex.org/I71", "relationship": "related"},
                ],
            },
            "institution_id AS key, associated_institutions[1].id AS related",
            {"key": 42, "related": "https://openalex.org/I71"},
        ),
        (
            "sources-full",
            {
                "id": "https://openalex.org/S137773608",
                "ids": {"mag": "137773608"},
                "apc_usd_by_year": [{"year": 2025, "price": 1250}],
                "updated_date": datetime(2026, 10, 1, microsecond=123456, tzinfo=UTC),
            },
            "source_id AS key, ids.mag AS mag, apc_usd_by_year[1].price AS price, updated_date",
            {
                "key": 137773608,
                "mag": "137773608",
                "price": 1250,
                "updated_date": "2026-10-01 00:00:00.123456",
            },
        ),
        (
            "countries",
            {"id": "https://openalex.org/countries/US", "display_name": "United States"},
            "id AS key, display_name",
            {"key": "https://openalex.org/countries/US", "display_name": "United States"},
        ),
    ):
        contract = CONTRACTS[name]
        path = tmp_path / f"{contract.archived}.parquet"
        table = pa.Table.from_pylist([row], schema=pa.schema(entity_fields(contract)))
        pq.write_table(table, path)  # pyright: ignore[reportUnknownMemberType]
        assert clickhouse_local(
            f"{parquet_upsert_query(contract, 'file')}; "
            f"SELECT {projection} FROM {contract.table} FORMAT JSONEachRow;",
            database,
            **params(path),
        ) == [expected]
