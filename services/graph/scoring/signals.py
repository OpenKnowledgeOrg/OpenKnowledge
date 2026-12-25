"""The four OK-Score signals. Each rates every paper of a subgraph from 0 to 1, or abstains."""

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Annotated, Final, Literal, Protocol, Self

from pydantic import Field, FiniteFloat, model_validator

from services.graph.scoring.models import CitationEdge, PaperSignalInput, Record, Unit

ARCHETYPE_PREFERENCES: Final[Mapping[str, float]] = {
    "survey": 1.0,
    "methodological": 0.85,
    "dataset_benchmark": 0.80,
    "empirical": 0.65,
    "theoretical": 0.65,
    "artifact_system": 0.60,
    "interpretive": 0.55,
    "opinion": 0.35,
    "non_research": 0.05,
}


class SignalReading(Record):
    available: bool
    raw: FiniteFloat | None
    normalized: Unit | None
    explanation: Annotated[str, Field(min_length=1)]

    @model_validator(mode="after")
    def check_availability(self) -> Self:
        if self.available != (self.normalized is not None):
            raise ValueError("exactly the available readings have a normalized value")
        return self


class SignalProvider(Protocol):
    def compute(
        self,
        papers: Sequence[PaperSignalInput],
        edges: Sequence[CitationEdge],
        *,
        reference_year: int,
    ) -> Mapping[str, SignalReading]:
        """Return one reading per paper, keyed by corpus ID."""
        ...


def _unavailable(explanation: str) -> SignalReading:
    return SignalReading(available=False, raw=None, normalized=None, explanation=explanation)


def _check_weights(**weights: float) -> None:
    if not all(math.isfinite(w) and w >= 0 for w in weights.values()) or not any(weights.values()):
        raise ValueError(f"{', '.join(weights)} must be non-negative with at least one positive")


def _blend(*parts: tuple[float, float | None]) -> float | None:
    """Average (weight, value) pairs over the known values that have a weight."""
    known = [(weight, value) for weight, value in parts if weight > 0 and value is not None]
    if not known:
        return None
    total = math.fsum(weight for weight, _ in known)
    return min(1.0, math.fsum(weight * value for weight, value in known) / total)


@dataclass(frozen=True)
class NullSignalProvider:
    """Switches a signal off."""

    explanation: str = "Signal not loaded"

    def compute(
        self,
        papers: Sequence[PaperSignalInput],
        edges: Sequence[CitationEdge],
        *,
        reference_year: int,
    ) -> dict[str, SignalReading]:
        return {paper.corpusid: _unavailable(self.explanation) for paper in papers}


def _min_max(scores: Mapping[str, float]) -> dict[str, float]:
    low, high = min(scores.values()), max(scores.values())
    if low == high:
        return dict.fromkeys(scores, 1.0)
    return {paper: (score - low) / (high - low) for paper, score in scores.items()}


def _rank(scores: Mapping[str, float]) -> dict[str, float]:
    """Best 1, worst 0, evenly spaced. Equal scores share their best rank."""
    ordered = sorted(scores.values(), reverse=True)
    first: dict[float, int] = {}
    for position, score in enumerate(ordered):
        first.setdefault(score, position)
    last = max(1, len(ordered) - 1)
    return {paper: 1 - first[score] / last for paper, score in scores.items()}


@dataclass(frozen=True)
class RelevanceSignalProvider:
    """Blends BM25, scaled within the subgraph, with semantic similarity.

    A paper with only one of the two is rated on that one. The raw value is the BM25 score or the
    cosine if only one was used, else the blend.
    """

    bm25_weight: float = 0.5
    semantic_weight: float = 0.5
    bm25_scaling: Literal["min_max", "rank"] = "min_max"

    def __post_init__(self) -> None:
        _check_weights(bm25_weight=self.bm25_weight, semantic_weight=self.semantic_weight)

    def compute(
        self,
        papers: Sequence[PaperSignalInput],
        edges: Sequence[CitationEdge],
        *,
        reference_year: int,
    ) -> dict[str, SignalReading]:
        scores = {p.corpusid: p.bm25_score for p in papers if p.bm25_score is not None}
        scale = _min_max if self.bm25_scaling == "min_max" else _rank
        scaled = scale(scores) if scores else {}
        return {paper.corpusid: self._read(paper, scaled.get(paper.corpusid)) for paper in papers}

    def _read(self, paper: PaperSignalInput, scaled: float | None) -> SignalReading:
        bm25 = paper.bm25_score if self.bm25_weight > 0 else None
        cosine = paper.semantic_cosine if self.semantic_weight > 0 else None
        value = _blend(
            (self.bm25_weight, scaled),
            (self.semantic_weight, None if cosine is None else (cosine + 1) / 2),
        )
        if value is None:
            return _unavailable("No text match or semantic similarity")
        parts: list[str] = []
        if bm25 is not None:
            parts.append(f"text match {bm25:.1f} (BM25)")
        if cosine is not None:
            parts.append(f"semantic similarity {cosine:.2f}")
        raw = value if bm25 is not None and cosine is not None else bm25
        return SignalReading(
            available=True,
            raw=cosine if raw is None else raw,
            normalized=value,
            explanation=f"{_level(value)} relevance: {', '.join(parts)}",
        )


def _level(value: float) -> str:
    return "High" if value >= 2 / 3 else "Moderate" if value >= 1 / 3 else "Low"


@dataclass(frozen=True)
class RecencyVelocitySignalProvider:
    """Citations per year, FWCI and citation percentile, plus a bonus that fades with age.

    Velocity is log-scaled against the fastest paper of the subgraph. FWCI is log-scaled and
    reaches 1 at ``fwci_cap``. The bonus closes up to ``recency_bonus`` of the gap to 1. A paper
    without any citation evidence is unavailable, because its age alone says nothing about its
    uptake. The raw value is citations per year, if known.
    """

    velocity_weight: float = 0.5
    fwci_weight: float = 0.25
    percentile_weight: float = 0.25
    fwci_cap: float = 10.0
    recency_bonus: float = 0.3
    half_life_years: float = 3.0

    def __post_init__(self) -> None:
        _check_weights(
            velocity_weight=self.velocity_weight,
            fwci_weight=self.fwci_weight,
            percentile_weight=self.percentile_weight,
        )
        if not (0 < self.fwci_cap < math.inf and 0 < self.half_life_years < math.inf):
            raise ValueError("fwci_cap and half_life_years must be positive")
        if not 0 <= self.recency_bonus <= 1:
            raise ValueError("recency_bonus must be within [0, 1]")

    def compute(
        self,
        papers: Sequence[PaperSignalInput],
        edges: Sequence[CitationEdge],
        *,
        reference_year: int,
    ) -> dict[str, SignalReading]:
        # Papers dated after the reference year count as published in it.
        velocities = {
            p.corpusid: p.citation_count / max(1, reference_year - p.year + 1)
            for p in papers
            if p.year is not None and p.citation_count is not None
        }
        fastest = math.log1p(max(velocities.values(), default=0.0))
        return {
            paper.corpusid: self._read(
                paper, velocities.get(paper.corpusid), fastest, reference_year
            )
            for paper in papers
        }

    def _read(
        self, paper: PaperSignalInput, velocity: float | None, fastest: float, reference_year: int
    ) -> SignalReading:
        scaled = None
        if velocity is not None:
            scaled = math.log1p(velocity) / fastest if fastest > 0 else 0.0
        fwci = None
        if paper.fwci is not None:
            fwci = min(1.0, math.log1p(paper.fwci) / math.log1p(self.fwci_cap))
        impact = _blend(
            (self.velocity_weight, scaled),
            (self.fwci_weight, fwci),
            (self.percentile_weight, paper.citation_percentile),
        )
        if impact is None:
            return _unavailable("Citation velocity unknown")
        value = impact
        if paper.year is not None:
            age = max(0, reference_year - paper.year)
            value += self.recency_bonus * 0.5 ** (age / self.half_life_years) * (1 - impact)
        parts: list[str] = []
        if velocity is not None:
            parts.append(f"{velocity:.1f}/yr")
        if paper.citation_percentile is not None:
            parts.append(f"p{math.floor(paper.citation_percentile * 100 + 1e-9)}")
        if paper.fwci is not None:
            parts.append(f"FWCI {paper.fwci:.1f}")
        if paper.year is not None:
            parts.append(f"published {paper.year}")
        return SignalReading(
            available=True,
            raw=velocity,
            normalized=min(1.0, value),
            explanation=f"{_level(impact)} citation velocity ({', '.join(parts)})",
        )


def _links(
    papers: Iterable[str], edges: Iterable[CitationEdge]
) -> tuple[list[str], list[tuple[int, int]]]:
    """Sorted papers and the distinct links between them as positions, without self-citations."""
    order = sorted(set(papers))
    position = {paper: i for i, paper in enumerate(order)}
    links = {
        (position[citing], position[cited])
        for citing, cited in edges
        if citing != cited and citing in position and cited in position
    }
    return order, sorted(links)


def pagerank(
    papers: Iterable[str],
    edges: Iterable[CitationEdge],
    *,
    damping: float = 0.85,
    tolerance: float = 1e-10,
    max_iterations: int = 200,
) -> dict[str, float]:
    """PageRank from citing to cited paper. The scores add up to 1.

    Papers that cite nothing here spread their score over all papers. The error shrinks by
    ``damping`` per step, so the defaults always converge.
    """
    order, links = _links(papers, edges)
    n = len(order)
    if n == 0:
        return {}
    out = [0] * n
    for citing, _ in links:
        out[citing] += 1
    rank = [1 / n] * n
    for _ in range(max_iterations):
        dangling = math.fsum(r for r, degree in zip(rank, out, strict=True) if degree == 0)
        following = [(1 - damping + damping * dangling) / n] * n
        for citing, cited in links:
            following[cited] += damping * rank[citing] / out[citing]
        change = math.fsum(abs(a - b) for a, b in zip(rank, following, strict=True))
        rank = following
        if change < tolerance:
            break
    return dict(zip(order, rank, strict=True))


def _shares(values: list[float]) -> list[float]:
    total = math.fsum(values)
    return [value / total for value in values]


def hits(
    papers: Iterable[str],
    edges: Iterable[CitationEdge],
    *,
    tolerance: float = 1e-10,
    max_iterations: int = 200,
) -> tuple[dict[str, float], dict[str, float]]:
    """Kleinberg's (hub, authority) scores. Each adds up to 1, or is all zero without links.

    Hubs cite good authorities, and authorities are cited by good hubs. Starting from equal
    scores makes the result unique even where the graph is disconnected. If two communities are
    almost equally dense it may stop at ``max_iterations`` short of the tolerance.
    """
    order, links = _links(papers, edges)
    if not links:
        return dict.fromkeys(order, 0.0), dict.fromkeys(order, 0.0)
    hub = [1 / len(order)] * len(order)
    authority = [0.0] * len(order)
    for _ in range(max_iterations):
        cited_by = [0.0] * len(order)
        for citing, cited in links:
            cited_by[cited] += hub[citing]
        cited_by = _shares(cited_by)
        cites = [0.0] * len(order)
        for citing, cited in links:
            cites[citing] += cited_by[cited]
        cites = _shares(cites)
        change = math.fsum(
            abs(a - b) for a, b in zip(hub + authority, cites + cited_by, strict=True)
        )
        hub, authority = cites, cited_by
        if change < tolerance:
            break
    return dict(zip(order, hub, strict=True)), dict(zip(order, authority, strict=True))


def _relative(scores: Mapping[str, float]) -> dict[str, float]:
    top = max(scores.values(), default=0.0)
    return {paper: score / top if top > 0 else 0.0 for paper, score in scores.items()}


@dataclass(frozen=True)
class GraphAuthoritySignalProvider:
    """Blends PageRank and HITS over the citations inside the subgraph.

    HITS favours the densest community and PageRank does not, so the default uses both. Each is
    scaled to its highest score before blending, and the blend (the raw value) once more, so the
    top paper has 1. Without any citation in the subgraph the signal is unavailable.
    """

    pagerank_weight: float = 0.5
    authority_weight: float = 0.5
    hub_weight: float = 0.0
    damping: float = 0.85
    tolerance: float = 1e-10
    max_iterations: int = 200

    def __post_init__(self) -> None:
        _check_weights(
            pagerank_weight=self.pagerank_weight,
            authority_weight=self.authority_weight,
            hub_weight=self.hub_weight,
        )
        if not 0 <= self.damping < 1:
            raise ValueError("damping must be within [0, 1)")
        if self.max_iterations < 1:
            raise ValueError("max_iterations must be positive")

    def compute(
        self,
        papers: Sequence[PaperSignalInput],
        edges: Sequence[CitationEdge],
        *,
        reference_year: int,
    ) -> dict[str, SignalReading]:
        order, links = _links((paper.corpusid for paper in papers), edges)
        if not links:
            return dict.fromkeys(order, _unavailable("No citations between these papers"))
        cited_by = [0] * len(order)
        for _, cited in links:
            cited_by[cited] += 1
        ranks = pagerank(
            order,
            edges,
            damping=self.damping,
            tolerance=self.tolerance,
            max_iterations=self.max_iterations,
        )
        hubs, authorities = hits(
            order, edges, tolerance=self.tolerance, max_iterations=self.max_iterations
        )
        rank, hub, authority = _relative(ranks), _relative(hubs), _relative(authorities)
        blended = {
            paper: _blend(
                (self.pagerank_weight, rank[paper]),
                (self.authority_weight, authority[paper]),
                (self.hub_weight, hub[paper]),
            )
            or 0.0
            for paper in order
        }
        normalized = _relative(blended)
        return {
            paper: SignalReading(
                available=True,
                raw=blended[paper],
                normalized=normalized[paper],
                explanation=(
                    f"{_level(normalized[paper])} graph authority: cited by {count} of "
                    f"{len(order) - 1} other papers here (PageRank {ranks[paper]:.3f}, "
                    f"HITS authority {authorities[paper]:.3f}, hub {hubs[paper]:.3f})"
                ),
            )
            for paper, count in zip(order, cited_by, strict=True)
        }


def _no_preferences() -> dict[str, float]:
    return {}


@dataclass(frozen=True)
class ArchetypeBoostSignalProvider:
    """Rates a paper by the most preferred of its main archetypes.

    ``preferences`` override single entries of ``ARCHETYPE_PREFERENCES``. Papers that are
    untagged, unsure or have only unknown tags are unavailable, so they are not penalized.
    """

    preferences: Mapping[str, float] = field(default_factory=_no_preferences)

    def __post_init__(self) -> None:
        if not all(0 <= value <= 1 for value in self.preferences.values()):
            raise ValueError("archetype preferences must be within [0, 1]")

    def compute(
        self,
        papers: Sequence[PaperSignalInput],
        edges: Sequence[CitationEdge],
        *,
        reference_year: int,
    ) -> dict[str, SignalReading]:
        preferences = {**ARCHETYPE_PREFERENCES, **self.preferences}
        return {paper.corpusid: self._read(paper, preferences) for paper in papers}

    def _read(self, paper: PaperSignalInput, preferences: Mapping[str, float]) -> SignalReading:
        if paper.archetype_main_tags is None:
            return _unavailable("Archetype signal not loaded")
        if paper.archetype_unsure:
            return _unavailable("Archetype uncertain")
        known = [tag for tag in paper.archetype_main_tags if tag in preferences]
        if not known:
            return _unavailable("No known archetype")
        best = max(known, key=lambda tag: preferences[tag])
        return SignalReading(
            available=True,
            raw=preferences[best],
            normalized=preferences[best],
            explanation=f"Archetype {best.replace('_', ' ')} (preference {preferences[best]:.2f})",
        )
