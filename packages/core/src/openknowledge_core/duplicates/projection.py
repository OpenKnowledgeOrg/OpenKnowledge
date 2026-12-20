"""Resolve verified groups for an alias-complete subgraph from one immutable build."""

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from typing import Literal, NamedTuple
from uuid import UUID

from pydantic import BaseModel, ConfigDict

from openknowledge_contracts.datasets import ReleaseId
from openknowledge_core.duplicates.evidence import (
    REDACTED_EVIDENCE_SUMMARY,
    EvidenceScope,
    EvidenceSummary,
    decode_evidence,
)

type Layer = Literal["version", "work"]
type Arc = tuple[int, int]


class CitationSnapshot(BaseModel):
    """Frozen citation inputs paired with the group build, independent of its build date."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    release: ReleaseId
    citations: UUID
    citation_edges_out: UUID
    citation_edges_in: UUID


class Membership(NamedTuple):
    """Detector row with listing count per version and version count per work."""

    corpusid: int
    record_keep: int
    work_group: int
    build_id: int
    tier: str
    n_listings: int
    n_versions: int
    evidence: int = 0


class Citation(NamedTuple):
    # The original citation ID locates the contexts and model outputs in the pinned release.
    citationid: int
    citing: int
    cited: int


class Projection(NamedTuple):
    edges: dict[Arc, tuple[Citation, ...]]
    internal: dict[int, tuple[Citation, ...]]


class FieldValue(NamedTuple):
    value: str
    source: int
    alternatives: tuple[tuple[int, str], ...]


class CitationCount(NamedTuple):
    value: int
    source: int


class Groups:
    """Supply complete verified works, including aliases outside the subgraph.

    The detector uses the lowest listing ID as the work ID, even for a hidden alias.
    The reader must check coverage since a wholly omitted work looks like singletons.
    """

    def __init__(
        self, build_id: int, rows: Iterable[Membership], *, snapshot: CitationSnapshot
    ) -> None:
        self.build_id = build_id
        self.snapshot = snapshot
        self._rows: dict[int, Membership] = {}
        self._versions: dict[int, set[int]] = defaultdict(set)
        self._works: dict[int, set[int]] = defaultdict(set)
        for row in rows:
            if row.tier != "sure":
                raise ValueError("Unverified group membership")
            if row.build_id != build_id or row.corpusid in self._rows:
                raise ValueError("Expected unique memberships from the requested build")
            if type(row.evidence) is not int or not 0 <= row.evidence < 2**32:
                raise ValueError("Expected a UInt32 evidence bitmask")
            self._rows[row.corpusid] = row
            self._versions[row.record_keep].add(row.corpusid)
            self._works[row.work_group].add(row.corpusid)
        versions = Counter(r.work_group for r in self._rows.values() if r.corpusid == r.record_keep)
        for row in self._rows.values():
            keep = self._rows.get(row.record_keep)
            if (
                keep is None
                or keep.record_keep != row.record_keep
                or keep.work_group != row.work_group
                or row.n_listings != len(self._versions[row.record_keep])
                or row.n_versions != versions[row.work_group]
            ):
                raise ValueError("Incomplete or inconsistent group membership")
        if any(work != min(members) for work, members in self._works.items()):
            raise ValueError("Work group must be the lowest member corpus ID")

    def contains(self, paper: int) -> bool:
        return paper in self._rows

    def membership(self, paper: int) -> Membership | None:
        """Return the raw verified membership row for a grouped listing, if present."""
        return self._rows.get(paper)

    def evidence(self, paper: int, *, blind_review: bool = False) -> EvidenceSummary | None:
        """Decode the scope-safe evidence summary for a grouped listing.

        Hidden aliases store the direct edge to their version keeper (``direct_link``).
        Keepers store their strongest incident link (``group_representative``).
        When ``blind_review`` is ``True``, returns ``REDACTED_EVIDENCE_SUMMARY`` for
        grouped and ungrouped listings alike so blind packets cannot distinguish
        membership or role.
        """
        if type(blind_review) is not bool:
            raise ValueError("blind_review must be a bool")
        if blind_review:
            return REDACTED_EVIDENCE_SUMMARY
        row = self._rows.get(paper)
        if row is None:
            return None
        scope: EvidenceScope = (
            "direct_link" if row.corpusid != row.record_keep else "group_representative"
        )
        return decode_evidence(
            row.evidence,
            scope=scope,
            n_versions=row.n_versions,
            blind_review=False,
        )

    def resolve_more(self, extra: "Groups", *, raw_limit: int) -> "Groups":
        """Combine disjoint whole works from a single published build."""
        if (extra.build_id, extra.snapshot) != (self.build_id, self.snapshot):
            raise ValueError("Group build changed during traversal")
        if len(self._rows) + len(extra._rows) > raw_limit:
            raise ValueError("Membership cache limit exceeded")
        return Groups(
            self.build_id, (*self._rows.values(), *extra._rows.values()), snapshot=self.snapshot
        )

    def retain(self, papers: Iterable[int]) -> "Groups":
        """Keep only complete works touched by the given listings or logical nodes."""
        works = {row.work_group for paper in papers if (row := self._rows.get(paper)) is not None}
        if len(works) == len(self._works):
            return self
        return Groups(
            self.build_id,
            (row for row in self._rows.values() if row.work_group in works),
            snapshot=self.snapshot,
        )

    def node(self, paper: int, layer: Layer) -> int:
        row = self._rows.get(paper)
        if row is None:
            return paper
        return row.record_keep if layer == "version" else row.work_group

    def members(self, paper: int, layer: Layer) -> tuple[int, ...]:
        """Fetch citations for all these raw IDs before applying any neighbour cap."""
        groups = self._versions if layer == "version" else self._works
        return tuple(sorted(groups.get(self.node(paper, layer), {paper})))

    def field(self, paper: int, values: Mapping[int, str | None]) -> FieldValue | None:
        """Prefer the kept listing. Withhold ambiguous fills and leave raw values intact."""
        keep = self.node(paper, "version")
        sources = [
            (cid, value)
            for cid in self.members(paper, "version")
            if (value := values.get(cid)) and value.strip()
        ]
        if not sources:
            return None
        sources.sort(key=lambda pair: pair[0] != keep)
        source, value = sources[0]
        conflicts = tuple(pair for pair in sources if pair[1] != value)
        if source != keep and conflicts:
            return None
        return FieldValue(value, source, conflicts)

    def citation_count(self, paper: int, counts: Mapping[int, int | None]) -> CitationCount | None:
        """Display the largest reported count for this version, preferring its keep on ties."""
        keep = self.node(paper, "version")
        return max(
            (
                CitationCount(count, cid)
                for cid in self.members(paper, "version")
                if (count := counts.get(cid)) is not None
            ),
            key=lambda item: (item.value, item.source == keep),
            default=None,
        )

    def retraction(self, paper: int, targets: set[int]) -> tuple[bool, bool]:
        """Return the exact version flag and the independent work-level warning."""
        return (
            not targets.isdisjoint(self.members(paper, "version")),
            not targets.isdisjoint(self.members(paper, "work")),
        )

    def project(self, citations: Iterable[Citation], layer: Layer) -> Projection:
        """Count each logical arc once. Its citations are evidence and may include aliases."""
        external: dict[Arc, set[Citation]] = defaultdict(set)
        internal: dict[int, set[Citation]] = defaultdict(set)
        for citation in citations:
            src = self.node(citation.citing, layer)
            dst = self.node(citation.cited, layer)
            if src == dst:
                internal[src].add(citation)
            else:
                external[src, dst].add(citation)
        return Projection(
            {arc: tuple(sorted(external[arc])) for arc in sorted(external)},
            {node: tuple(sorted(internal[node])) for node in sorted(internal)},
        )
