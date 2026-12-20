"""Synthetic copy of the detector columns. No production table is installed yet."""

import json
import re
from pathlib import Path
from typing import Any
from uuid import UUID

import httpx
import pytest

from openknowledge_adapters.clickhouse.client import ClickHouseClient
from openknowledge_adapters.clickhouse.memberships import (
    EXPAND,
    LOOKUP,
    TABLE,
    ClickHouseMemberships,
    GroupBuild,
)
from openknowledge_core.duplicates.evidence import (
    EV_AUTHOR_MATCH,
    EV_EXACT_TITLE,
    EV_NEAR_TITLE,
    EV_SAME_ARXIV,
    EV_SAME_DOI,
    EV_SAME_PMID,
    EV_YEAR_MATCH,
    REDACTED_EVIDENCE_SUMMARY,
)
from openknowledge_core.duplicates.ports import Direction, MembershipSource
from openknowledge_core.duplicates.projection import Citation, CitationSnapshot
from openknowledge_core.duplicates.traversal import Subgraph, Traversal, traverse
from tests.clickhouse_local import clickhouse_local, needs_clickhouse, run

PIN = CitationSnapshot(
    release="2026-12-01",
    citations=UUID(int=1),
    citation_edges_in=UUID(int=2),
    citation_edges_out=UUID(int=3),
)

ALIAS_EVIDENCE = EV_SAME_DOI | EV_EXACT_TITLE | EV_AUTHOR_MATCH
VERSION_EVIDENCE = EV_SAME_ARXIV | EV_NEAR_TITLE
PMID_EVIDENCE = EV_SAME_PMID | EV_YEAR_MATCH

PAPER_GROUPS_DDL = """
CREATE DATABASE test_groups ENGINE=Atomic;
USE test_groups;
CREATE TABLE paper_groups (
    corpusid UInt64, work_group UInt64, record_keep UInt64, is_hidden Bool,
    tier Enum8('sure' = 1, 'high' = 2), n_listings UInt16, n_versions UInt16,
    evidence UInt32, rule_version LowCardinality(String), build_id UInt32,
    PROJECTION by_work (SELECT * ORDER BY (work_group, corpusid))
) ENGINE=MergeTree ORDER BY corpusid SETTINGS index_granularity = 1024;
"""

FIXTURE = (
    PAPER_GROUPS_DDL
    + f"""
INSERT INTO paper_groups VALUES
    (10, 10, 11, true, 'sure', 2, 2, {ALIAS_EVIDENCE}, 'v2.2', 20261219),
    (11, 10, 11, false, 'sure', 2, 2, {VERSION_EVIDENCE}, 'v2.2', 20261219),
    (20, 10, 20, false, 'sure', 1, 2, {VERSION_EVIDENCE}, 'v2.2', 20261219),
    (30, 30, 30, false, 'sure', 2, 1, {PMID_EVIDENCE}, 'v2.2', 20261219),
    (31, 30, 30, true, 'sure', 2, 1, {PMID_EVIDENCE}, 'v2.2', 20261219);
"""
)


class _Citations:
    def __init__(self, rows: list[Citation]) -> None:
        self._rows = rows

    async def snapshot(self) -> CitationSnapshot:
        return PIN

    async def neighbours(self, ids: tuple[int, ...], direction: Direction, limit: int) -> list[int]:
        neighbours: list[int] = []
        for row in self._rows:
            if direction != "in" and row.citing in ids:
                neighbours.append(row.cited)
            if direction != "out" and row.cited in ids:
                neighbours.append(row.citing)
        return list(dict.fromkeys(neighbours))[:limit]

    async def induced(self, ids: tuple[int, ...], limit: int) -> list[Citation]:
        return [row for row in self._rows if row.citing in ids and row.cited in ids][:limit]


async def _assert_five_paper_journey(reader: MembershipSource) -> None:
    source = _Citations(
        [
            Citation(1, 30, 10),
            Citation(2, 30, 20),
            Citation(3, 20, 10),
            Citation(4, 11, 25),
        ]
    )
    request = Traversal(seeds=(30,), layer="work", hops=2)
    seed_only = await reader.groups((30,), raw_limit=10)
    partial = await traverse(source, seed_only, request, raw_limit=10)
    assert partial.depths == {30: 0, 10: 1, 20: 1}
    assert not partial.nodes_truncated and not partial.edges_truncated

    at_hop = await source.neighbours((30,), "out", 11)
    complete = await reader.groups((30, *at_hop, 25), raw_limit=10)
    result = await traverse(source, complete, request, raw_limit=10)
    assert await traverse(source, reader, request, raw_limit=10) == result
    assert Subgraph.model_validate_json(result.model_dump_json()) == result
    assert result.depths == {30: 0, 10: 1, 25: 2}
    assert [c.citationid for c in dict(result.edges)[30, 10]] == [1, 2]
    assert [c.citationid for c in dict(result.edges)[10, 25]] == [4]
    assert [c.citationid for c in result.internal[10]] == [3]

    version_request = Traversal(seeds=(30,), layer="version", hops=2)
    versions = await traverse(source, complete, version_request, raw_limit=10)
    assert await traverse(source, reader, version_request, raw_limit=10) == versions
    assert versions.depths == {30: 0, 10: 1, 20: 1, 25: 2}


@needs_clickhouse
async def test_hidden_listing_expands_to_a_complete_work(tmp_path: Path) -> None:
    db = tmp_path / "db"
    [table] = clickhouse_local(FIXTURE + TABLE + " FORMAT JSONEachRow", db)
    pin = GroupBuild(
        build_id=20261219, rule_version="v2.2", table_uuid=UUID(table["uuid"]), rows=5, snapshot=PIN
    )

    def respond(request: httpx.Request) -> httpx.Response:
        params = {k[6:]: v for k, v in request.url.params.items() if k.startswith("param_")}
        rows = clickhouse_local("USE test_groups;" + request.content.decode(), db, **params)
        return httpx.Response(200, text="".join(json.dumps(row) + "\n" for row in rows))

    async with httpx.AsyncClient(
        base_url="http://test_groups", transport=httpx.MockTransport(respond)
    ) as http:
        reader: MembershipSource = ClickHouseMemberships(
            ClickHouseClient(http, database="test_groups"), pin
        )
        groups = await reader.groups((10, 99), raw_limit=3)
        assert groups.snapshot == PIN and groups.build_id == pin.build_id
        assert groups.node(10, "version") == 11
        assert groups.members(10, "work") == (10, 11, 20)
        assert groups.members(99, "work") == (99,)
        alias_row = groups.membership(10)
        keeper_row = groups.membership(11)
        assert alias_row is not None and alias_row.evidence == ALIAS_EVIDENCE
        assert keeper_row is not None and keeper_row.evidence == VERSION_EVIDENCE
        assert groups.membership(99) is None
        alias_summary = groups.evidence(10)
        keeper_summary = groups.evidence(11)
        assert alias_summary is not None
        assert alias_summary.scope == "direct_link"
        assert alias_summary.raw_mask == ALIAS_EVIDENCE
        assert [b.code for b in alias_summary.badges] == [
            "same_doi",
            "exact_title",
            "author_match",
        ]
        assert keeper_summary is not None
        assert keeper_summary.scope == "group_representative"
        assert keeper_summary.raw_mask == VERSION_EVIDENCE
        assert [b.code for b in keeper_summary.badges] == ["same_arxiv", "near_title"]
        assert all(
            "version link in this work" in b.description.lower() for b in keeper_summary.badges
        )
        assert groups.evidence(99) is None
        assert (
            groups.evidence(10, blind_review=True)
            == groups.evidence(11, blind_review=True)
            == groups.evidence(99, blind_review=True)
            == REDACTED_EVIDENCE_SUMMARY
        )
        current = await reader.groups((31,), raw_limit=2)
        assert current.members(31, "version") == current.members(31, "work") == (30, 31)
        current_row = current.membership(31)
        assert current_row is not None and current_row.evidence == PMID_EVIDENCE
        current_keeper = current.evidence(30)
        assert current_keeper is not None
        assert all(
            "merged alias link in this group" in b.description.lower()
            for b in current_keeper.badges
        )
        with pytest.raises(ValueError, match="expansion limit"):
            await reader.groups((10,), raw_limit=2)


async def test_single_version_cannot_be_returned_in_part_or_after_a_swap() -> None:
    build = GroupBuild(
        build_id=20261219, rule_version="v2.2", table_uuid=UUID(int=4), rows=2, snapshot=PIN
    )
    live = {"uuid": str(build.table_uuid), "total_rows": 2}
    first = dict(
        corpusid=30,
        work_group=30,
        record_keep=30,
        build_id=20261219,
        tier="sure",
        n_listings=2,
        n_versions=1,
        evidence=PMID_EVIDENCE,
        is_hidden=False,
        rule_version="v2.2",
    )
    alias = dict(first, corpusid=31, is_hidden=True)
    hit = {"corpusid": 31, "work_group": 30, "evidence": PMID_EVIDENCE}
    swapped = {**live, "uuid": str(UUID(int=5))}

    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="".join(json.dumps(row) + "\n" for row in next(replies)))

    async with httpx.AsyncClient(
        base_url="http://test_groups", transport=httpx.MockTransport(respond)
    ) as http:
        reader = ClickHouseMemberships(ClickHouseClient(http, database="test_groups"), build)
        replies = iter([[live], [hit], [first, alias], [swapped]])
        with pytest.raises(ValueError, match="published"):
            await reader.groups((31,), raw_limit=2)
        for members in (
            [first],
            [alias],
            [first, dict(alias, rule_version="v2.1")],
            [first, dict(alias, evidence=EV_SAME_DOI)],
        ):
            replies = iter([[live], [hit], members, [live]])
            with pytest.raises(ValueError, match="membership"):
                await reader.groups((31,), raw_limit=2)
        for bad_hits in ([hit, hit], [{"corpusid": 99, "work_group": 99}]):
            replies = iter([[live], bad_hits])
            with pytest.raises(ValueError, match="Unexpected or duplicate paper_groups hit"):
                await reader.groups((31,), raw_limit=2)


async def test_large_paper_ids_fit_the_http_request_target() -> None:
    ids = tuple(range(2**64 - 2_000, 2**64))
    build = GroupBuild(
        build_id=20261219, rule_version="v2.2", table_uuid=UUID(int=4), rows=0, snapshot=PIN
    )
    seen: list[int] = []

    def respond(request: httpx.Request) -> httpx.Response:
        assert len(request.url.raw_path) < 8192
        if "param_ids" in request.url.params:
            seen.extend(json.loads(request.url.params["param_ids"]))
            return httpx.Response(200)
        return httpx.Response(200, json={"uuid": str(build.table_uuid), "total_rows": 0})

    async with httpx.AsyncClient(
        base_url="http://test_groups", transport=httpx.MockTransport(respond)
    ) as http:
        reader = ClickHouseMemberships(ClickHouseClient(http, database="test_groups"), build)
        await reader.groups(ids, raw_limit=len(ids))
        assert sorted(seen) == list(ids)


async def test_five_paper_two_hop_journey_recovers_hidden_alias_and_citations() -> None:
    rows: list[dict[str, Any]] = [
        dict(
            corpusid=10,
            work_group=10,
            record_keep=10,
            is_hidden=False,
            tier="sure",
            n_listings=2,
            n_versions=2,
            evidence=VERSION_EVIDENCE,
            rule_version="v2.2",
            build_id=20261219,
        ),
        dict(
            corpusid=11,
            work_group=10,
            record_keep=10,
            is_hidden=True,
            tier="sure",
            n_listings=2,
            n_versions=2,
            evidence=ALIAS_EVIDENCE,
            rule_version="v2.2",
            build_id=20261219,
        ),
        dict(
            corpusid=20,
            work_group=10,
            record_keep=20,
            is_hidden=False,
            tier="sure",
            n_listings=1,
            n_versions=2,
            evidence=VERSION_EVIDENCE,
            rule_version="v2.2",
            build_id=20261219,
        ),
    ]
    pin = GroupBuild(
        build_id=20261219, rule_version="v2.2", table_uuid=UUID(int=6), rows=len(rows), snapshot=PIN
    )

    def respond(request: httpx.Request) -> httpx.Response:
        if "param_ids" in request.url.params:
            wanted = set(json.loads(request.url.params["param_ids"]))
            cap = int(request.url.params["param_cap"])
            found = [
                {
                    "corpusid": r["corpusid"],
                    "work_group": r["work_group"],
                    "evidence": r["evidence"],
                }
                for r in rows
                if r["corpusid"] in wanted
            ][:cap]
        elif "param_works" in request.url.params:
            works = set(json.loads(request.url.params["param_works"]))
            cap = int(request.url.params["param_cap"])
            found = [dict(r) for r in rows if r["work_group"] in works][:cap]
        else:
            found = [{"uuid": str(pin.table_uuid), "total_rows": len(rows)}]
        return httpx.Response(200, text="".join(json.dumps(row) + "\n" for row in found))

    async with httpx.AsyncClient(
        base_url="http://test_groups", transport=httpx.MockTransport(respond)
    ) as http:
        reader = ClickHouseMemberships(ClickHouseClient(http, database="test_groups"), pin)
        await _assert_five_paper_journey(reader)


@needs_clickhouse
async def test_five_paper_two_hop_journey_against_clickhouse(tmp_path: Path) -> None:
    db = tmp_path / "db"
    fixture = (
        PAPER_GROUPS_DDL
        + f"""
INSERT INTO paper_groups VALUES
    (10, 10, 10, false, 'sure', 2, 2, {VERSION_EVIDENCE}, 'v2.2', 20261219),
    (11, 10, 10, true, 'sure', 2, 2, {ALIAS_EVIDENCE}, 'v2.2', 20261219),
    (20, 10, 20, false, 'sure', 1, 2, {VERSION_EVIDENCE}, 'v2.2', 20261219);
"""
    )
    [table] = clickhouse_local(fixture + TABLE + " FORMAT JSONEachRow", db)
    pin = GroupBuild(
        build_id=20261219, rule_version="v2.2", table_uuid=UUID(table["uuid"]), rows=3, snapshot=PIN
    )

    def respond(request: httpx.Request) -> httpx.Response:
        params = {k[6:]: v for k, v in request.url.params.items() if k.startswith("param_")}
        rows = clickhouse_local("USE test_groups;" + request.content.decode(), db, **params)
        return httpx.Response(200, text="".join(json.dumps(row) + "\n" for row in rows))

    async with httpx.AsyncClient(
        base_url="http://test_groups", transport=httpx.MockTransport(respond)
    ) as http:
        reader = ClickHouseMemberships(ClickHouseClient(http, database="test_groups"), pin)
        await _assert_five_paper_journey(reader)


@needs_clickhouse
def test_work_group_expansion_prunes_granules_via_projection(tmp_path: Path) -> None:
    db = tmp_path / "db"
    setup = (
        PAPER_GROUPS_DDL
        + """
INSERT INTO paper_groups
SELECT
    number + 1 AS corpusid,
    (number % 5000) + 1 AS work_group,
    (number % 5000) + 1 AS record_keep,
    number >= 5000 AS is_hidden,
    'sure' AS tier,
    4 AS n_listings,
    1 AS n_versions,
    toUInt32(3) AS evidence,
    'v2.2' AS rule_version,
    20261219 AS build_id
FROM numbers(20000);
"""
    )
    assert run(setup, db).returncode == 0

    expand = run(
        f"USE test_groups; EXPLAIN indexes = 1 {EXPAND}", db, works="[100, 4900]", cap="100"
    )
    assert expand.returncode == 0, expand.stderr
    assert "ReadFromMergeTree (by_work)" in expand.stdout
    expand_match = re.search(r"Granules:\s*(\d+)/(\d+)", expand.stdout)
    assert expand_match is not None, expand.stdout
    expand_read, expand_total = int(expand_match.group(1)), int(expand_match.group(2))
    assert 0 < expand_read < expand_total

    lookup = run(f"USE test_groups; EXPLAIN indexes = 1 {LOOKUP}", db, ids="[100, 19900]", cap="3")
    assert lookup.returncode == 0, lookup.stderr
    assert "ReadFromMergeTree (test_groups.paper_groups)" in lookup.stdout
    lookup_match = re.search(r"Granules:\s*(\d+)/(\d+)", lookup.stdout)
    assert lookup_match is not None, lookup.stdout
    lookup_read, lookup_total = int(lookup_match.group(1)), int(lookup_match.group(2))
    assert 0 < lookup_read < lookup_total
