from uuid import UUID

import pytest

from openknowledge_core.duplicates.projection import (
    Citation,
    CitationCount,
    CitationSnapshot,
    FieldValue,
    Groups,
    Membership,
)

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
