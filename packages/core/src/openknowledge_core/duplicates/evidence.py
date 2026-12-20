"""Deterministic, scope-safe evidence badges for duplicate-detection bitmasks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, model_validator

EVIDENCE_SCHEMA_VERSION: Final[str] = "v2"

# Canonical 23-bit UInt32 evidence bitmask matching the v2 duplicate detector.
EV_SAME_WORK: Final[int] = 1 << 0
EV_SAME_DOI: Final[int] = 1 << 1
EV_SAME_ARXIV: Final[int] = 1 << 2
EV_SAME_PMID: Final[int] = 1 << 3
EV_SAME_MAG: Final[int] = 1 << 4
EV_EXACT_TITLE: Final[int] = 1 << 5
EV_NEAR_TITLE: Final[int] = 1 << 6
EV_AUTHOR_MATCH: Final[int] = 1 << 7
EV_ORCID_MATCH: Final[int] = 1 << 8
EV_YEAR_MATCH: Final[int] = 1 << 9
EV_VENUE_MATCH: Final[int] = 1 << 10
EV_PAGES_MATCH: Final[int] = 1 << 11
EV_OA_LOCATION_LINK: Final[int] = 1 << 12
EV_NOTICE_PREFIX: Final[int] = 1 << 13
EV_OA_NOTICE_TYPE: Final[int] = 1 << 14
EV_JUDGE_AGREE: Final[int] = 1 << 15
EV_USER_REPORT: Final[int] = 1 << 16
# Conflict / caution bits (recorded on links / audit).
EV_DOI_CONFLICT: Final[int] = 1 << 17
EV_NUMERAL_CONFLICT: Final[int] = 1 << 18
EV_AUTHOR_CONFLICT: Final[int] = 1 << 19
EV_CONTAINER_DOI: Final[int] = 1 << 20
EV_GENERIC_TITLE: Final[int] = 1 << 21
EV_PMID_CONFLICT: Final[int] = 1 << 22

POPULATED_EVIDENCE_BITS: Final[frozenset[int]] = frozenset(
    {
        EV_SAME_WORK,
        EV_SAME_DOI,
        EV_SAME_ARXIV,
        EV_SAME_PMID,
        EV_SAME_MAG,
        EV_EXACT_TITLE,
        EV_NEAR_TITLE,
        EV_AUTHOR_MATCH,
        EV_YEAR_MATCH,
        EV_VENUE_MATCH,
        EV_PAGES_MATCH,
        EV_NOTICE_PREFIX,
        EV_OA_NOTICE_TYPE,
        EV_DOI_CONFLICT,
        EV_NUMERAL_CONFLICT,
        EV_AUTHOR_CONFLICT,
        EV_CONTAINER_DOI,
        EV_GENERIC_TITLE,
        EV_PMID_CONFLICT,
    }
)

RESERVED_EVIDENCE_BITS: Final[frozenset[int]] = frozenset(
    {
        EV_ORCID_MATCH,
        EV_OA_LOCATION_LINK,
        EV_JUDGE_AGREE,
        EV_USER_REPORT,
    }
)

_POPULATED_MASK: Final[int] = sum(POPULATED_EVIDENCE_BITS)

type EvidenceCategory = Literal["identifier", "title_author", "metadata", "caution"]
type EvidenceScope = Literal["direct_link", "group_representative"]
type EvidenceSummaryScope = Literal["direct_link", "group_representative", "redacted"]


class EvidenceBadge(BaseModel):
    """One human-readable evidence badge decoded from a populated detector bit."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    code: str
    bit: int
    label: str
    description: str
    category: EvidenceCategory
    scope: EvidenceScope


class EvidenceSummary(BaseModel):
    """Decoded evidence payload for one link or group representative row.

    When ``redacted`` is ``False``, every set bit in ``raw_mask`` is accounted for
    in either ``badges`` (for the 19 populated v2 bits) or ``unmapped_bits``
    (for reserved or unknown future bits). When ``redacted`` is ``True``, all
    signals and scope distinctions are replaced by ``REDACTED_EVIDENCE_SUMMARY``
    so blind-review views never leak rule hints, role, or grouping status.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = EVIDENCE_SCHEMA_VERSION
    scope: EvidenceSummaryScope
    raw_mask: int | None
    badges: tuple[EvidenceBadge, ...]
    unmapped_bits: tuple[int, ...]
    redacted: bool = False

    @model_validator(mode="after")
    def _check_redaction_invariants(self) -> EvidenceSummary:
        if self.redacted:
            if self.scope != "redacted":
                raise ValueError("Redacted EvidenceSummary must use scope='redacted'")
            if self.raw_mask is not None:
                raise ValueError("Redacted EvidenceSummary must have raw_mask=None")
            if self.badges or self.unmapped_bits:
                raise ValueError("Redacted EvidenceSummary must not contain badges or bits")
        else:
            if self.scope == "redacted":
                raise ValueError("Unredacted EvidenceSummary cannot use scope='redacted'")
            if self.raw_mask is None or self.raw_mask < 0:
                raise ValueError("Unredacted EvidenceSummary requires a non-negative raw_mask")
        return self


REDACTED_EVIDENCE_SUMMARY: Final[EvidenceSummary] = EvidenceSummary(
    schema_version=EVIDENCE_SCHEMA_VERSION,
    scope="redacted",
    raw_mask=None,
    badges=(),
    unmapped_bits=(),
    redacted=True,
)


@dataclass(frozen=True, slots=True)
class _BadgeSpec:
    code: str
    bit: int
    category: EvidenceCategory
    direct_label: str
    direct_description: str
    group_label: str
    group_clause: str


def _group_description(spec: _BadgeSpec, n_versions: int | None) -> str:
    if spec.category == "caution":
        if n_versions is None:
            return f"This listing's strongest incident link {spec.group_clause}"
        if n_versions == 1:
            return f"This group's strongest merged alias link {spec.group_clause}"
        return f"This version's strongest incident version link {spec.group_clause}"
    if n_versions is None:
        return f"At least one incident link in this group {spec.group_clause}"
    if n_versions == 1:
        return f"At least one merged alias link in this group {spec.group_clause}"
    return f"At least one incident version link in this work {spec.group_clause}"


# Deterministic display priority:
# strong identifiers (DOI -> arXiv -> PMID -> MAG -> OpenAlex)
# -> title / author -> metadata / notice -> caution / conflict.
_BADGE_SPECS: Final[tuple[_BadgeSpec, ...]] = (
    _BadgeSpec(
        code="same_doi",
        bit=EV_SAME_DOI,
        category="identifier",
        direct_label="Same DOI",
        direct_description="Both listings carry the exact same normalized DOI.",
        group_label="Shared DOI link",
        group_clause="matched on the same normalized DOI.",
    ),
    _BadgeSpec(
        code="same_arxiv",
        bit=EV_SAME_ARXIV,
        category="identifier",
        direct_label="Same arXiv ID",
        direct_description="Both listings carry the exact same normalized arXiv identifier.",
        group_label="Shared arXiv link",
        group_clause="matched on the same normalized arXiv identifier.",
    ),
    _BadgeSpec(
        code="same_pmid",
        bit=EV_SAME_PMID,
        category="identifier",
        direct_label="Same PMID",
        direct_description="Both listings carry the exact same PubMed identifier (PMID).",
        group_label="Shared PMID link",
        group_clause="matched on the same PubMed identifier (PMID).",
    ),
    _BadgeSpec(
        code="same_mag",
        bit=EV_SAME_MAG,
        category="identifier",
        direct_label="Same MAG ID",
        direct_description=(
            "Both listings carry the exact same Microsoft Academic Graph identifier."
        ),
        group_label="Shared MAG link",
        group_clause="matched on the same Microsoft Academic Graph identifier.",
    ),
    _BadgeSpec(
        code="same_work",
        bit=EV_SAME_WORK,
        category="identifier",
        direct_label="Same OpenAlex work",
        direct_description="Both listings map to the same OpenAlex work identifier.",
        group_label="Shared OpenAlex work link",
        group_clause="mapped to the same OpenAlex work identifier.",
    ),
    _BadgeSpec(
        code="exact_title",
        bit=EV_EXACT_TITLE,
        category="title_author",
        direct_label="Exact title match",
        direct_description="Both listings have identical normalized titles.",
        group_label="Exact title link",
        group_clause="matched on identical normalized titles.",
    ),
    _BadgeSpec(
        code="near_title",
        bit=EV_NEAR_TITLE,
        category="title_author",
        direct_label="Near-identical title",
        direct_description=(
            "Both listings have nearly identical normalized titles (4-gram distance below 0.10)."
        ),
        group_label="Near-identical title link",
        group_clause="matched on nearly identical normalized titles.",
    ),
    _BadgeSpec(
        code="author_match",
        bit=EV_AUTHOR_MATCH,
        category="title_author",
        direct_label="Matching authors",
        direct_description="Both listings share at least half of their normalized author surnames.",
        group_label="Matching authors link",
        group_clause="showed strong author surname overlap.",
    ),
    _BadgeSpec(
        code="year_match",
        bit=EV_YEAR_MATCH,
        category="metadata",
        direct_label="Matching publication year",
        direct_description="Both listings were published within one year of each other.",
        group_label="Matching year link",
        group_clause="had publication years within one year.",
    ),
    _BadgeSpec(
        code="venue_match",
        bit=EV_VENUE_MATCH,
        category="metadata",
        direct_label="Same venue",
        direct_description="Both listings report the same normalized venue or journal name.",
        group_label="Shared venue link",
        group_clause="matched on the same venue or journal name.",
    ),
    _BadgeSpec(
        code="pages_match",
        bit=EV_PAGES_MATCH,
        category="metadata",
        direct_label="Same page range",
        direct_description="Both listings report the same journal page range.",
        group_label="Shared page range link",
        group_clause="matched on the same journal page range.",
    ),
    _BadgeSpec(
        code="notice_prefix",
        bit=EV_NOTICE_PREFIX,
        category="metadata",
        direct_label="Editorial notice title",
        direct_description=(
            "One listing carries an editorial notice title prefix (such as retraction, erratum, "
            "or reply) relative to the other."
        ),
        group_label="Editorial notice link",
        group_clause="involved an editorial notice title prefix.",
    ),
    _BadgeSpec(
        code="oa_notice_type",
        bit=EV_OA_NOTICE_TYPE,
        category="metadata",
        direct_label="OpenAlex notice type",
        direct_description=(
            "One listing is typed as a retraction, erratum, or corrigendum in OpenAlex while "
            "the other is not."
        ),
        group_label="OpenAlex notice link",
        group_clause="involved an OpenAlex retraction, erratum, or corrigendum type.",
    ),
    _BadgeSpec(
        code="doi_conflict",
        bit=EV_DOI_CONFLICT,
        category="caution",
        direct_label="Different DOIs",
        direct_description="The two listings carry different normalized DOIs.",
        group_label="Different DOIs on link",
        group_clause="carried two different normalized DOIs.",
    ),
    _BadgeSpec(
        code="pmid_conflict",
        bit=EV_PMID_CONFLICT,
        category="caution",
        direct_label="Different PMIDs",
        direct_description="The two listings carry different PubMed identifiers (PMIDs).",
        group_label="Different PMIDs on link",
        group_clause="carried two different PubMed identifiers (PMIDs).",
    ),
    _BadgeSpec(
        code="numeral_conflict",
        bit=EV_NUMERAL_CONFLICT,
        category="caution",
        direct_label="Part or volume mismatch",
        direct_description=(
            "The two titles differ in explicit part, volume, year, or Roman numeral markers."
        ),
        group_label="Part or volume mismatch on link",
        group_clause="had differing part, volume, year, or Roman numeral markers.",
    ),
    _BadgeSpec(
        code="author_conflict",
        bit=EV_AUTHOR_CONFLICT,
        category="caution",
        direct_label="Disjoint authors",
        direct_description="Both listings report authors, but share no normalized author surnames.",
        group_label="Disjoint authors on link",
        group_clause="had no overlapping normalized author surnames.",
    ),
    _BadgeSpec(
        code="container_doi",
        bit=EV_CONTAINER_DOI,
        category="caution",
        direct_label="Shared container DOI",
        direct_description=(
            "At least one listing uses a container-level DOI shared across multiple articles."
        ),
        group_label="Container DOI on link",
        group_clause="involved a container-level DOI shared across multiple articles.",
    ),
    _BadgeSpec(
        code="generic_title",
        bit=EV_GENERIC_TITLE,
        category="caution",
        direct_label="Generic or front-matter title",
        direct_description=(
            "At least one listing has a recurring front-matter or highly generic title."
        ),
        group_label="Generic title on link",
        group_clause="involved a recurring front-matter or generic title.",
    ),
)


def decode_evidence(
    mask: int,
    *,
    scope: EvidenceScope,
    n_versions: int | None = None,
    blind_review: bool = False,
) -> EvidenceSummary:
    """Decode a detector evidence bitmask into scope-safe, deterministic badges.

    Args:
        mask: Non-negative integer evidence bitmask from ``paper_links`` or ``paper_groups``.
        scope: ``"direct_link"`` for pairwise links or hidden alias-to-keeper rows;
            ``"group_representative"`` for keeper/representative rows whose mask reflects
            only the strongest incident link in the group.
        n_versions: Optional version count for ``"group_representative"`` rows. When ``1``,
            descriptions reflect a merged alias link; when ``>= 2``, descriptions reflect
            a version link in the work; when ``None``, descriptions stay generic.
        blind_review: When ``True``, returns the constant ``REDACTED_EVIDENCE_SUMMARY``
            regardless of ``mask``, ``scope``, or ``n_versions`` so blind human audits
            never receive rule hints or role leaks.
    """
    if type(blind_review) is not bool:
        raise ValueError("blind_review must be a bool")
    if blind_review:
        return REDACTED_EVIDENCE_SUMMARY

    if type(mask) is not int or mask < 0:
        raise ValueError("Evidence mask must be a non-negative integer")
    if scope not in ("direct_link", "group_representative"):
        raise ValueError(f"Unsupported evidence scope: {scope!r}")
    if n_versions is not None and (type(n_versions) is not int or n_versions < 1):
        raise ValueError("n_versions must be a positive integer or None")

    is_direct = scope == "direct_link"
    badges = tuple(
        EvidenceBadge(
            code=spec.code,
            bit=spec.bit,
            label=spec.direct_label if is_direct else spec.group_label,
            description=(
                spec.direct_description if is_direct else _group_description(spec, n_versions)
            ),
            category=spec.category,
            scope=scope,
        )
        for spec in _BADGE_SPECS
        if mask & spec.bit
    )

    unmapped: list[int] = []
    remaining = mask & ~_POPULATED_MASK
    while remaining:
        lsb = remaining & -remaining
        unmapped.append(lsb)
        remaining ^= lsb

    return EvidenceSummary(
        schema_version=EVIDENCE_SCHEMA_VERSION,
        scope=scope,
        raw_mask=mask,
        badges=badges,
        unmapped_bits=tuple(unmapped),
        redacted=False,
    )
