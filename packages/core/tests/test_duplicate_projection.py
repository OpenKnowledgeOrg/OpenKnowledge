from uuid import UUID

import pytest

from openknowledge_core.duplicates.ports import Direction
from openknowledge_core.duplicates.projection import (
    Citation,
    CitationCount,
    CitationSnapshot,
    FieldValue,
    Groups,
    Membership,
)
from openknowledge_core.duplicates.traversal import Subgraph, Traversal, traverse

# A preprint with two listings and a journal version.
ROWS = [
    Membership(10, 10, 10, 1, "sure", 2, 2),
    Membership(11, 10, 10, 1, "sure", 2, 2),
    Membership(20, 20, 10, 1, "sure", 1, 2),
]
PIN = CitationSnapshot(
    release="2026-12-01",
    citations=UUID(int=1),
    citation_edges_out=UUID(int=2),
    citation_edges_in=UUID(int=3),
)


def test_both_directions_keep_original_citations_after_regrouping() -> None:
    groups = Groups(1, ROWS, snapshot=PIN)
    bare = Citation(1, 30, 10)
    context = Citation(2, 30, 11)
    journal = Citation(3, 30, 20)
    history = Citation(4, 20, 10)
    outgoing = Citation(5, 11, 40)
    raw = [journal, bare, context, context, history, outgoing]
    assert groups.members(20, "work") == (10, 11, 20)
    assert groups.members(11, "version") == (10, 11)
    versions = groups.project(raw, "version")
    assert versions.edges == {
        (30, 10): (bare, context),
        (30, 20): (journal,),
        (20, 10): (history,),
        (10, 40): (outgoing,),
    }
    work = groups.project(reversed(raw), "work")
    assert work.edges == {(30, 10): (bare, context, journal), (10, 40): (outgoing,)}
    assert work.internal == {10: (history,)}
    split = Groups(2, [r._replace(build_id=2, n_versions=1) for r in ROWS[:2]], snapshot=PIN)
    assert split.project(raw, "work") == versions


def test_alias_fill_and_notice_do_not_cross_versions() -> None:
    groups = Groups(1, ROWS, snapshot=PIN)
    assert groups.field(10, {11: "draft", 20: "journal"}) == FieldValue("draft", 11, ())
    assert groups.field(11, {10: "A", 11: "B"}) == FieldValue("A", 10, ((11, "B"),))
    assert groups.field(10, {20: "journal"}) is None
    aliases = [r._replace(n_listings=3) for r in ROWS[:2]]
    extra = aliases[0]._replace(corpusid=12)
    expanded = Groups(1, [*aliases, extra, ROWS[2]], snapshot=PIN)
    assert expanded.field(10, {11: "A", 12: "B"}) is None
    assert groups.retraction(11, {20}) == (False, True)
    assert groups.retraction(20, {20}) == (True, True)


def test_citation_count_is_attributed_to_one_listing_of_the_requested_version() -> None:
    groups = Groups(1, ROWS, snapshot=PIN)
    assert groups.citation_count(10, {10: 4, 11: 7, 20: 30}) == CitationCount(7, 11)
    assert groups.citation_count(10, {11: None, 20: 30}) is None
    changed = Groups(1, [r._replace(record_keep=11, n_versions=1) for r in ROWS[:2]], snapshot=PIN)
    assert changed.citation_count(10, {10: 0, 11: 0}) == CitationCount(0, 11)


def test_reject_mixed_duplicate_or_partial_memberships() -> None:
    with pytest.raises(ValueError, match="Unverified"):
        Groups(1, [*ROWS[:2], ROWS[2]._replace(tier="high")], snapshot=PIN)
    for rows in (
        ROWS + ROWS[:1],
        ROWS[1:],
        [ROWS[0]._replace(build_id=2), *ROWS[1:]],
        [ROWS[0], ROWS[2]],  # Missing alias, both keepers present.
        ROWS[:2],  # Missing an entire version.
        [r._replace(work_group=11) for r in ROWS],
    ):
        with pytest.raises(ValueError):
            Groups(1, rows, snapshot=PIN)


class Snapshot:
    def __init__(self, citations: list[Citation]) -> None:
        self.rows = citations

    async def snapshot(self) -> CitationSnapshot:
        return PIN

    async def neighbours(self, ids: tuple[int, ...], direction: Direction, limit: int) -> list[int]:
        neighbours: list[int] = []
        for row in self.rows:
            if direction != "in" and row.citing in ids:
                neighbours.append(row.cited)
            if direction != "out" and row.cited in ids:
                neighbours.append(row.citing)
        return list(dict.fromkeys(neighbours))[:limit]

    async def induced(self, ids: tuple[int, ...], limit: int) -> list[Citation]:
        return [row for row in self.rows if row.citing in ids and row.cited in ids][:limit]


async def test_expands_all_members_each_hop_and_caps_logical_arcs() -> None:
    preprint = Citation(1, 30, 10)
    journal = Citation(2, 30, 20)
    history = Citation(3, 20, 10)
    hidden_reference = Citation(4, 11, 25)
    # The first two neighbours collapse to one work. The third must still fit.
    source = Snapshot([journal, preprint, history, hidden_reference, Citation(5, 30, 40)])
    groups = Groups(1, ROWS, snapshot=PIN)
    request = Traversal(seeds=(30,), layer="work", hops=2, per_hop=2, max_edges=2)
    result = await traverse(source, groups, request, raw_limit=10)
    assert result.snapshot == PIN
    assert result.depths == {30: 0, 10: 1, 40: 1, 25: 2}
    assert not result.nodes_truncated
    assert result.edges_truncated
    assert result.edges == (((10, 25), (hidden_reference,)), ((30, 10), (preprint, journal)))
    assert result.internal == {10: (history,)}
    assert Subgraph.model_validate_json(result.model_dump_json()) == result

    # Reordering seeds and swapping an alias must preserve the serialized graph.
    left = Traversal(seeds=(30, 11), layer="work")
    right = Traversal(seeds=(10, 30), layer="work")
    assert (await traverse(source, groups, left, raw_limit=10)).model_dump_json() == (
        await traverse(source, groups, right, raw_limit=10)
    ).model_dump_json()

    versions = Traversal(seeds=(11, 10), layer="version", direction="both", hops=1, max_nodes=3)
    result = await traverse(source, groups, versions, raw_limit=10)
    assert result.depths == {10: 0, 20: 1, 25: 1}
    assert result.nodes_truncated
    assert dict(result.edges) == {(10, 25): (hidden_reference,), (20, 10): (history,)}
    assert not result.internal
    assert not result.edges_truncated

    # An exact fit with only an internal link has omitted no neighbours.
    full = Traversal(seeds=(20,), layer="work", max_nodes=1)
    result = await traverse(Snapshot([history]), groups, full, raw_limit=3)
    assert not result.nodes_truncated
    assert result.internal == {10: (history,)}


async def test_refuses_partial_raw_results_and_missing_provenance() -> None:
    groups = Groups(1, ROWS, snapshot=PIN)
    request = Traversal(seeds=(30,), layer="work", hops=1)
    with pytest.raises(ValueError, match="Raw neighbour"):
        await traverse(
            Snapshot([Citation(1, 30, 10), Citation(2, 30, 20)]), groups, request, raw_limit=1
        )
    with pytest.raises(ValueError, match="Listing limit"):
        await traverse(Snapshot([Citation(1, 30, 10)]), groups, request, raw_limit=3)
    parallel = Snapshot([Citation(i, 30, 40) for i in range(1, 4)])
    with pytest.raises(ValueError, match="Raw citation"):
        await traverse(parallel, groups, request, raw_limit=2)
    with pytest.raises(ValueError, match="original citation IDs"):
        await traverse(Snapshot([Citation(0, 30, 11)]), groups, request, raw_limit=10)


async def test_refuses_wrong_release_or_same_release_table_swap() -> None:
    request = Traversal(seeds=(10,), layer="work")
    old = PIN.model_copy(update={"release": "2026-11-01"})
    with pytest.raises(ValueError, match="does not match"):
        await traverse(Snapshot([]), Groups(1, ROWS, snapshot=old), request, raw_limit=10)

    class Rebuilt(Snapshot):
        live = PIN

        async def snapshot(self) -> CitationSnapshot:
            return self.live

        async def induced(self, ids: tuple[int, ...], limit: int) -> list[Citation]:
            self.live = PIN.model_copy(update={"citation_edges_in": UUID(int=4)})
            return []

    with pytest.raises(ValueError, match="changed during traversal"):
        await traverse(Rebuilt([]), Groups(1, ROWS, snapshot=PIN), request, raw_limit=10)
