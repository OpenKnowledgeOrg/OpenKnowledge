from uuid import UUID

import pytest
from pydantic import ValidationError

import openknowledge_core.duplicates as duplicates_pkg
from openknowledge_core.duplicates import (
    EV_AUTHOR_CONFLICT,
    EV_AUTHOR_MATCH,
    EV_CONTAINER_DOI,
    EV_DOI_CONFLICT,
    EV_EXACT_TITLE,
    EV_GENERIC_TITLE,
    EV_JUDGE_AGREE,
    EV_NEAR_TITLE,
    EV_NOTICE_PREFIX,
    EV_NUMERAL_CONFLICT,
    EV_OA_LOCATION_LINK,
    EV_OA_NOTICE_TYPE,
    EV_ORCID_MATCH,
    EV_PAGES_MATCH,
    EV_PMID_CONFLICT,
    EV_SAME_ARXIV,
    EV_SAME_DOI,
    EV_SAME_MAG,
    EV_SAME_PMID,
    EV_SAME_WORK,
    EV_USER_REPORT,
    EV_VENUE_MATCH,
    EV_YEAR_MATCH,
    EVIDENCE_SCHEMA_VERSION,
    POPULATED_EVIDENCE_BITS,
    REDACTED_EVIDENCE_SUMMARY,
    RESERVED_EVIDENCE_BITS,
    EvidenceBadge,
    EvidenceSummary,
    Groups,
    Membership,
    decode_evidence,
)
from openknowledge_core.duplicates.projection import CitationSnapshot

CANONICAL_BITS: tuple[tuple[str, int, int, bool], ...] = (
    ("EV_SAME_WORK", EV_SAME_WORK, 0, True),
    ("EV_SAME_DOI", EV_SAME_DOI, 1, True),
    ("EV_SAME_ARXIV", EV_SAME_ARXIV, 2, True),
    ("EV_SAME_PMID", EV_SAME_PMID, 3, True),
    ("EV_SAME_MAG", EV_SAME_MAG, 4, True),
    ("EV_EXACT_TITLE", EV_EXACT_TITLE, 5, True),
    ("EV_NEAR_TITLE", EV_NEAR_TITLE, 6, True),
    ("EV_AUTHOR_MATCH", EV_AUTHOR_MATCH, 7, True),
    ("EV_ORCID_MATCH", EV_ORCID_MATCH, 8, False),
    ("EV_YEAR_MATCH", EV_YEAR_MATCH, 9, True),
    ("EV_VENUE_MATCH", EV_VENUE_MATCH, 10, True),
    ("EV_PAGES_MATCH", EV_PAGES_MATCH, 11, True),
    ("EV_OA_LOCATION_LINK", EV_OA_LOCATION_LINK, 12, False),
    ("EV_NOTICE_PREFIX", EV_NOTICE_PREFIX, 13, True),
    ("EV_OA_NOTICE_TYPE", EV_OA_NOTICE_TYPE, 14, True),
    ("EV_JUDGE_AGREE", EV_JUDGE_AGREE, 15, False),
    ("EV_USER_REPORT", EV_USER_REPORT, 16, False),
    ("EV_DOI_CONFLICT", EV_DOI_CONFLICT, 17, True),
    ("EV_NUMERAL_CONFLICT", EV_NUMERAL_CONFLICT, 18, True),
    ("EV_AUTHOR_CONFLICT", EV_AUTHOR_CONFLICT, 19, True),
    ("EV_CONTAINER_DOI", EV_CONTAINER_DOI, 20, True),
    ("EV_GENERIC_TITLE", EV_GENERIC_TITLE, 21, True),
    ("EV_PMID_CONFLICT", EV_PMID_CONFLICT, 22, True),
)

EXPECTED_PRIORITY_ORDER: tuple[tuple[str, int, str], ...] = (
    ("same_doi", EV_SAME_DOI, "identifier"),
    ("same_arxiv", EV_SAME_ARXIV, "identifier"),
    ("same_pmid", EV_SAME_PMID, "identifier"),
    ("same_mag", EV_SAME_MAG, "identifier"),
    ("same_work", EV_SAME_WORK, "identifier"),
    ("exact_title", EV_EXACT_TITLE, "title_author"),
    ("near_title", EV_NEAR_TITLE, "title_author"),
    ("author_match", EV_AUTHOR_MATCH, "title_author"),
    ("year_match", EV_YEAR_MATCH, "metadata"),
    ("venue_match", EV_VENUE_MATCH, "metadata"),
    ("pages_match", EV_PAGES_MATCH, "metadata"),
    ("notice_prefix", EV_NOTICE_PREFIX, "metadata"),
    ("oa_notice_type", EV_OA_NOTICE_TYPE, "metadata"),
    ("doi_conflict", EV_DOI_CONFLICT, "caution"),
    ("pmid_conflict", EV_PMID_CONFLICT, "caution"),
    ("numeral_conflict", EV_NUMERAL_CONFLICT, "caution"),
    ("author_conflict", EV_AUTHOR_CONFLICT, "caution"),
    ("container_doi", EV_CONTAINER_DOI, "caution"),
    ("generic_title", EV_GENERIC_TITLE, "caution"),
)


def test_canonical_bit_positions_and_populated_vs_reserved_partition() -> None:
    assert EVIDENCE_SCHEMA_VERSION == "v2"
    assert len(CANONICAL_BITS) == 23
    for name, value, pos, is_populated in CANONICAL_BITS:
        assert value == 1 << pos, f"{name} must equal 1 << {pos}"
        assert getattr(duplicates_pkg, name) == value
        if is_populated:
            assert value in POPULATED_EVIDENCE_BITS
            assert value not in RESERVED_EVIDENCE_BITS
        else:
            assert value in RESERVED_EVIDENCE_BITS
            assert value not in POPULATED_EVIDENCE_BITS

    assert len(POPULATED_EVIDENCE_BITS) == 19
    assert len(RESERVED_EVIDENCE_BITS) == 4
    assert POPULATED_EVIDENCE_BITS.isdisjoint(RESERVED_EVIDENCE_BITS)
    assert POPULATED_EVIDENCE_BITS | RESERVED_EVIDENCE_BITS == {1 << i for i in range(23)}


@pytest.mark.parametrize(("expected_code", "bit", "expected_category"), EXPECTED_PRIORITY_ORDER)
def test_every_populated_bit_decodes_cleanly_in_both_scopes(
    expected_code: str, bit: int, expected_category: str
) -> None:
    direct = decode_evidence(bit, scope="direct_link")
    grouped = decode_evidence(bit, scope="group_representative")

    assert direct.schema_version == EVIDENCE_SCHEMA_VERSION
    assert direct.scope == "direct_link"
    assert direct.raw_mask == bit
    assert direct.unmapped_bits == ()
    assert direct.redacted is False
    assert len(direct.badges) == 1

    assert grouped.schema_version == EVIDENCE_SCHEMA_VERSION
    assert grouped.scope == "group_representative"
    assert grouped.raw_mask == bit
    assert grouped.unmapped_bits == ()
    assert grouped.redacted is False
    assert len(grouped.badges) == 1

    d_badge = direct.badges[0]
    g_badge = grouped.badges[0]
    assert d_badge.code == g_badge.code == expected_code
    assert d_badge.bit == g_badge.bit == bit
    assert d_badge.category == g_badge.category == expected_category
    assert d_badge.scope == "direct_link"
    assert g_badge.scope == "group_representative"

    # Scope-safety: group_representative must never overclaim across the full cluster
    # and without n_versions must never assume a merged alias link.
    assert d_badge.label != g_badge.label
    assert d_badge.description != g_badge.description
    assert not g_badge.description.lower().startswith("both listings")
    assert "incident link" in g_badge.description.lower()
    assert "merged" not in g_badge.description.lower()

    alias_only = decode_evidence(bit, scope="group_representative", n_versions=1)
    multi_version = decode_evidence(bit, scope="group_representative", n_versions=2)
    assert "merged alias link" in alias_only.badges[0].description.lower()
    assert "incident version link" in multi_version.badges[0].description.lower()
    assert "merged" not in multi_version.badges[0].description.lower()
    assert decode_evidence(bit, scope="direct_link", n_versions=2) == direct


@pytest.mark.parametrize(
    "reserved_bit",
    [EV_ORCID_MATCH, EV_OA_LOCATION_LINK, EV_JUDGE_AGREE, EV_USER_REPORT],
)
def test_reserved_bits_emit_no_live_badges(reserved_bit: int) -> None:
    for scope in ("direct_link", "group_representative"):
        summary = decode_evidence(reserved_bit, scope=scope)
        assert summary.badges == ()
        assert summary.raw_mask == reserved_bit
        assert summary.unmapped_bits == (reserved_bit,)
        assert summary.redacted is False


def test_reserved_bits_mixed_with_populated_bits() -> None:
    mask = EV_SAME_DOI | EV_ORCID_MATCH | EV_USER_REPORT | EV_YEAR_MATCH
    summary = decode_evidence(mask, scope="direct_link")
    assert [b.code for b in summary.badges] == ["same_doi", "year_match"]
    assert summary.unmapped_bits == (EV_ORCID_MATCH, EV_USER_REPORT)
    assert summary.raw_mask == mask


def test_blind_review_output_is_constant_and_input_independent() -> None:
    expected = EvidenceSummary(
        schema_version=EVIDENCE_SCHEMA_VERSION,
        scope="redacted",
        raw_mask=None,
        badges=(),
        unmapped_bits=(),
        redacted=True,
    )
    assert REDACTED_EVIDENCE_SUMMARY == expected
    assert EvidenceSummary.model_validate_json(expected.model_dump_json()) == expected

    all_bits = sum(POPULATED_EVIDENCE_BITS) | sum(RESERVED_EVIDENCE_BITS) | (1 << 29)
    decoded_outputs = [
        decode_evidence(mask, scope=scope, n_versions=n_versions, blind_review=True)
        for mask in (0, EV_SAME_DOI, EV_ORCID_MATCH, 1 << 29, all_bits)
        for scope in ("direct_link", "group_representative")
        for n_versions in (None, 1, 2)
    ]
    for summary in decoded_outputs:
        assert summary == REDACTED_EVIDENCE_SUMMARY

    # Malformed mask/scope/n_versions must also return the constant without raising or echoing.
    assert decode_evidence(-1, scope="direct_link", blind_review=True) == REDACTED_EVIDENCE_SUMMARY
    assert (
        decode_evidence(0, scope="cluster", blind_review=True)  # type: ignore[arg-type]
        == REDACTED_EVIDENCE_SUMMARY
    )
    assert (
        decode_evidence(0, scope="group_representative", n_versions=0, blind_review=True)
        == REDACTED_EVIDENCE_SUMMARY
    )

    pin = CitationSnapshot(
        release="2026-12-01",
        citations=UUID(int=1),
        citation_edges_out=UUID(int=2),
        citation_edges_in=UUID(int=3),
    )
    groups = Groups(
        1,
        [
            # Multi-version work: keeper with alias, hidden alias, and version-only keeper.
            Membership(10, 10, 10, 1, "sure", 2, 2, EV_SAME_ARXIV | EV_NEAR_TITLE),
            Membership(11, 10, 10, 1, "sure", 2, 2, EV_SAME_DOI | EV_EXACT_TITLE),
            Membership(20, 20, 10, 1, "sure", 1, 2, EV_SAME_ARXIV),
            # Alias-only group with zero mask and unknown future bit.
            Membership(30, 30, 30, 1, "sure", 2, 1, 0),
            Membership(31, 30, 30, 1, "sure", 2, 1, 1 << 29),
        ],
        snapshot=pin,
    )
    # Cover keeper, alias, version-only member, zero-mask, unknown-bit, and ungrouped papers.
    blind_group_outputs = [
        groups.evidence(paper, blind_review=True) for paper in (10, 11, 20, 30, 31, 999)
    ]
    assert all(summary == REDACTED_EVIDENCE_SUMMARY for summary in blind_group_outputs)
    serialized = {
        summary.model_dump_json() for summary in blind_group_outputs if summary is not None
    }
    assert len(serialized) == 1


def test_unknown_high_bits_are_recorded_without_raising() -> None:
    future_a = 1 << 23
    future_b = 1 << 31
    future_c = 1 << 40
    mask = EV_SAME_ARXIV | future_c | future_a | future_b
    summary = decode_evidence(mask, scope="group_representative")
    assert [b.code for b in summary.badges] == ["same_arxiv"]
    assert summary.unmapped_bits == (future_a, future_b, future_c)
    assert summary.raw_mask == mask


def test_deterministic_priority_ordering_for_all_populated_bits() -> None:
    all_populated = sum(POPULATED_EVIDENCE_BITS)
    summary = decode_evidence(all_populated, scope="direct_link")
    assert [(b.code, b.bit, b.category) for b in summary.badges] == list(EXPECTED_PRIORITY_ORDER)
    assert summary.unmapped_bits == ()


def test_zero_mask_returns_empty_unredacted_summary() -> None:
    for scope in ("direct_link", "group_representative"):
        summary = decode_evidence(0, scope=scope)
        assert summary.badges == ()
        assert summary.unmapped_bits == ()
        assert summary.raw_mask == 0
        assert summary.redacted is False


def test_models_are_frozen_and_round_trip_json() -> None:
    summary = decode_evidence(EV_SAME_DOI | EV_CONTAINER_DOI, scope="direct_link")
    assert EvidenceSummary.model_validate_json(summary.model_dump_json()) == summary
    badge = summary.badges[0]
    assert isinstance(badge, EvidenceBadge)
    with pytest.raises(ValidationError):
        badge.label = "Mutated"  # type: ignore[misc]
    with pytest.raises(ValidationError):
        summary.redacted = True  # type: ignore[misc]

    # Contradictory redaction states must be rejected on direct construction / deserialization.
    with pytest.raises(ValidationError, match="scope='redacted'"):
        EvidenceSummary(scope="redacted", raw_mask=0, badges=(), unmapped_bits=(), redacted=False)
    with pytest.raises(ValidationError, match="non-negative raw_mask"):
        EvidenceSummary(
            scope="direct_link", raw_mask=None, badges=(), unmapped_bits=(), redacted=False
        )
    with pytest.raises(ValidationError, match="scope='redacted'"):
        EvidenceSummary(
            scope="direct_link", raw_mask=None, badges=(), unmapped_bits=(), redacted=True
        )
    with pytest.raises(ValidationError, match="raw_mask=None"):
        EvidenceSummary(scope="redacted", raw_mask=0, badges=(), unmapped_bits=(), redacted=True)
    with pytest.raises(ValidationError, match="badges or bits"):
        EvidenceSummary(
            scope="redacted", raw_mask=None, badges=(), unmapped_bits=(1,), redacted=True
        )


def test_invalid_inputs_raise_value_error() -> None:
    with pytest.raises(ValueError, match="non-negative integer"):
        decode_evidence(-1, scope="direct_link")
    with pytest.raises(ValueError, match="non-negative integer"):
        decode_evidence(True, scope="direct_link")
    with pytest.raises(ValueError, match="Unsupported evidence scope"):
        decode_evidence(0, scope="cluster")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unsupported evidence scope"):
        decode_evidence(0, scope="redacted")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="n_versions"):
        decode_evidence(0, scope="group_representative", n_versions=0)
    with pytest.raises(ValueError, match="n_versions"):
        decode_evidence(0, scope="group_representative", n_versions=True)
    with pytest.raises(ValueError, match="blind_review"):
        decode_evidence(0, scope="direct_link", blind_review=1)  # type: ignore[arg-type]


def test_groups_membership_and_evidence_select_scope_and_version_wording() -> None:
    pin = CitationSnapshot(
        release="2026-12-01",
        citations=UUID(int=1),
        citation_edges_out=UUID(int=2),
        citation_edges_in=UUID(int=3),
    )
    rows = [
        # Alias-only group (n_versions=1).
        Membership(10, 10, 10, 1, "sure", 2, 1, EV_SAME_DOI | EV_EXACT_TITLE),
        Membership(11, 10, 10, 1, "sure", 2, 1, EV_SAME_DOI | EV_AUTHOR_MATCH),
        # Multi-version work (n_versions=2).
        Membership(20, 20, 20, 1, "sure", 2, 2, EV_SAME_ARXIV | EV_DOI_CONFLICT),
        Membership(21, 20, 20, 1, "sure", 2, 2, EV_SAME_DOI),
        Membership(30, 30, 20, 1, "sure", 1, 2, EV_SAME_ARXIV | EV_NEAR_TITLE),
    ]
    # Backwards-compatible default evidence=0 still works.
    assert Membership(1, 1, 1, 1, "sure", 1, 1).evidence == 0

    groups = Groups(1, rows, snapshot=pin)
    alias_only_keeper = groups.evidence(10)
    alias = groups.evidence(11)
    multi_version_keeper = groups.evidence(20)
    multi_version_alias = groups.evidence(21)
    second_version_keeper = groups.evidence(30)

    assert alias_only_keeper is not None and alias_only_keeper.scope == "group_representative"
    assert [b.code for b in alias_only_keeper.badges] == ["same_doi", "exact_title"]
    assert all(
        "merged alias link in this group" in b.description.lower() for b in alias_only_keeper.badges
    )

    assert alias is not None and alias.scope == "direct_link"
    assert [b.code for b in alias.badges] == ["same_doi", "author_match"]

    assert multi_version_keeper is not None
    assert multi_version_keeper.scope == "group_representative"
    assert [b.code for b in multi_version_keeper.badges] == ["same_arxiv", "doi_conflict"]
    assert all(
        "version link" in b.description.lower() and "merged" not in b.description.lower()
        for b in multi_version_keeper.badges
    )
    assert multi_version_keeper.badges[0].description.startswith("At least one incident version")
    assert multi_version_keeper.badges[1].description.startswith(
        "This version's strongest incident version link"
    )

    assert multi_version_alias is not None and multi_version_alias.scope == "direct_link"
    assert multi_version_alias.badges[0].description.startswith("Both listings")

    assert second_version_keeper is not None
    assert second_version_keeper.scope == "group_representative"
    assert all(
        "version link in this work" in b.description.lower()
        and "merged" not in b.description.lower()
        for b in second_version_keeper.badges
    )

    assert groups.evidence(999) is None

    assert groups.evidence(11, blind_review=True) == REDACTED_EVIDENCE_SUMMARY
    assert groups.evidence(10, blind_review=True) == REDACTED_EVIDENCE_SUMMARY
    assert groups.evidence(20, blind_review=True) == REDACTED_EVIDENCE_SUMMARY
    assert groups.evidence(999, blind_review=True) == REDACTED_EVIDENCE_SUMMARY

    with pytest.raises(ValueError, match="blind_review"):
        groups.evidence(999, blind_review=1)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="UInt32 evidence"):
        Groups(1, [Membership(10, 10, 10, 1, "sure", 1, 1, -1)], snapshot=pin)
    with pytest.raises(ValueError, match="UInt32 evidence"):
        Groups(1, [Membership(10, 10, 10, 1, "sure", 1, 1, 2**32)], snapshot=pin)
