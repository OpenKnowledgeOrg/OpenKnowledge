"""The four OK-Score signals. Each rates every paper of a subgraph from 0 to 1, or abstains."""

import math
from bisect import bisect_left, bisect_right
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Annotated, Final, Literal, Protocol, Self

from pydantic import Field, model_validator

from services.graph.scoring.models import CitationEdge, PaperSignalInput, Record, Unit

type Scaling = Literal["min_max", "rank"]

ARCHETYPE_PREFERENCES: Final[Mapping[str, float]] = MappingProxyType(
    {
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
)


class SignalReading(Record):
    available: bool
    raw: float | None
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
    """Best 1, worst 0. Equal scores are all best, unless they are zero and nothing matched."""
    low, high = min(scores.values()), max(scores.values())
    if high == 0:
        return dict.fromkeys(scores, 0.0)
    if low == high:
        return dict.fromkeys(scores, 1.0)
    return {paper: (score - low) / (high - low) for paper, score in scores.items()}


def _rank(scores: Mapping[str, float]) -> dict[str, float]:
    """Best 1, worst 0, evenly spaced. Equal scores share their best rank, but no match is 0."""
    ordered = sorted(scores.values(), reverse=True)
    first: dict[float, int] = {}
    for position, score in enumerate(ordered):
        first.setdefault(score, position)
    last = max(1, len(ordered) - 1)
    return {paper: 1 - first[score] / last if score > 0 else 0.0 for paper, score in scores.items()}


def _compare_cosines(
    cosines: Mapping[str, float], scaling: Scaling
) -> dict[str, tuple[float, int]]:
    """Each paper's scaled cosine and the percentage of the other papers it is above.

    Equal cosines share their average rank. The result is empty if no two cosines differ, because
    nothing then tells whether they are high or low for the model that made them.
    """
    # The last digits of a float32 dot product are noise.
    values = {paper: round(cosine, 6) for paper, cosine in cosines.items()}
    ordered = sorted(values.values())
    if not ordered or ordered[0] == ordered[-1]:
        return {}
    low, high, others = ordered[0], ordered[-1], len(ordered) - 1
    result: dict[str, tuple[float, int]] = {}
    for paper, value in values.items():
        below, equal_or_below = bisect_left(ordered, value), bisect_right(ordered, value)
        if scaling == "rank":
            scaled = (below + equal_or_below - 1) / 2 / others
        else:
            scaled = (value - low) / (high - low)
        result[paper] = scaled, 100 * below // others
    return result


@dataclass(frozen=True)
class RelevanceSignalProvider:
    """Blends BM25 with semantic similarity, each scaled within the subgraph.

    Embedding models differ in the cosine they give unrelated papers, often far above 0, so only
    the comparison with the other papers counts. Cosines are ranked by default: a seed is in its
    own subgraph with a cosine of 1, and under ``min_max`` it would squash all others.

    A paper with only one of the two is rated on that one. Cosines that do not differ, or a
    single one, are not used. The raw value is the BM25 score or the cosine if only one was used,
    else the blend.
    """

    bm25_weight: float = 0.5
    semantic_weight: float = 0.5
    bm25_scaling: Scaling = "min_max"
    semantic_scaling: Scaling = "rank"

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
        matches = scale(scores) if scores else {}
        cosines = {p.corpusid: p.semantic_cosine for p in papers if p.semantic_cosine is not None}
        similar = _compare_cosines(cosines, self.semantic_scaling)
        return {
            paper.corpusid: self._read(
                paper, matches.get(paper.corpusid), similar.get(paper.corpusid)
            )
            for paper in papers
        }

    def _read(
        self, paper: PaperSignalInput, match: float | None, similar: tuple[float, int] | None
    ) -> SignalReading:
        bm25 = paper.bm25_score if self.bm25_weight > 0 else None
        cosine = paper.semantic_cosine if self.semantic_weight > 0 else None
        parts: list[str] = []
        if bm25 is not None:
            parts.append(f"text match {bm25:.1f} (BM25)")
        if cosine is not None:
            standing = (
                f"above {similar[1]}% of the others"
                if similar
                else "no different one here to compare with"
            )
            parts.append(f"cosine {cosine:.2f} ({standing})")
        value = _blend(
            (self.bm25_weight, match), (self.semantic_weight, similar[0] if similar else None)
        )
        if value is None:
            if cosine is None:
                return _unavailable("No text match or semantic similarity")
            return SignalReading(
                available=False,
                raw=cosine,
                normalized=None,
                explanation=f"Relevance unknown: {parts[0]}",
            )
        if bm25 is None:
            raw = cosine
        else:
            raw = value if cosine is not None and similar else bm25
        return SignalReading(
            available=True,
            raw=raw,
            normalized=value,
            explanation=f"{_level(value)} relevance among these papers: {', '.join(parts)}",
        )


def _level(value: float) -> str:
    return "High" if value >= 2 / 3 else "Moderate" if value >= 1 / 3 else "Low"


@dataclass(frozen=True)
class RecencyVelocitySignalProvider:
    """Citations per year, FWCI and citation percentile, plus a bonus that fades with age.

    Velocity is log-scaled against the fastest paper of the subgraph. FWCI is log-scaled and
    reaches 1 at ``fwci_cap``. The bonus closes up to ``recency_bonus`` of the gap to 1. A paper
    without any citation evidence is unavailable, because its age alone says nothing about its
    uptake. The raw value is citations per year, if known and used.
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
            if self.velocity_weight > 0 and p.year is not None and p.citation_count is not None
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
        fwci = paper.fwci if self.fwci_weight > 0 else None
        percentile = paper.citation_percentile if self.percentile_weight > 0 else None
        impact = _blend(
            (self.velocity_weight, scaled),
            (
                self.fwci_weight,
                None if fwci is None else min(1.0, math.log1p(fwci) / math.log1p(self.fwci_cap)),
            ),
            (self.percentile_weight, percentile),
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
        if percentile is not None:
            parts.append(f"p{math.floor(percentile * 100 + 1e-9)}")
        if fwci is not None:
            parts.append(f"FWCI {fwci:.1f}")
        if paper.year is not None:
            parts.append(f"published {paper.year}")
        return SignalReading(
            available=True,
            raw=velocity,
            normalized=min(1.0, value),
            explanation=f"{_level(impact)} citation velocity ({', '.join(parts)})",
        )


type _Links = list[tuple[int, int]]


def _links(papers: Iterable[str], edges: Iterable[CitationEdge]) -> tuple[list[str], _Links]:
    """Sorted papers and the distinct links between them as positions, without self-citations."""
    order = sorted(set(papers))
    position = {paper: i for i, paper in enumerate(order)}
    links = {
        (position[citing], position[cited])
        for citing, cited in edges
        if citing != cited and citing in position and cited in position
    }
    return order, sorted(links)


def _check_iteration(tolerance: float, max_iterations: int, damping: float = 0.0) -> None:
    if not 0 < tolerance < math.inf:
        raise ValueError("tolerance must be positive and finite")
    if max_iterations < 1:
        raise ValueError("max_iterations must be positive")
    if not 0 <= damping < 1:
        raise ValueError("damping must be within [0, 1)")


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
    _check_iteration(tolerance, max_iterations, damping)
    order, links = _links(papers, edges)
    ranks = _pagerank(len(order), links, damping, tolerance, max_iterations)
    return dict(zip(order, ranks, strict=True))


def _pagerank(
    n: int, links: _Links, damping: float, tolerance: float, max_iterations: int
) -> list[float]:
    if n == 0:
        return []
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
    return rank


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
    _check_iteration(tolerance, max_iterations)
    order, links = _links(papers, edges)
    hub, authority = _hits(len(order), links, tolerance, max_iterations)
    return dict(zip(order, hub, strict=True)), dict(zip(order, authority, strict=True))


def _hits(
    n: int, links: _Links, tolerance: float, max_iterations: int
) -> tuple[list[float], list[float]]:
    if not links:
        return [0.0] * n, [0.0] * n
    hub = [1 / n] * n
    authority = [0.0] * n
    for _ in range(max_iterations):
        cited_by = [0.0] * n
        for citing, cited in links:
            cited_by[cited] += hub[citing]
        cited_by = _shares(cited_by)
        cites = [0.0] * n
        for citing, cited in links:
            cites[citing] += cited_by[cited]
        cites = _shares(cites)
        change = math.fsum(
            abs(a - b) for a, b in zip(hub + authority, cites + cited_by, strict=True)
        )
        hub, authority = cites, cited_by
        if change < tolerance:
            break
    return hub, authority


def _shares(values: list[float]) -> list[float]:
    total = math.fsum(values)
    return [value / total for value in values]


def _relative(scores: list[float]) -> list[float]:
    top = max(scores)
    return [score / top if top > 0 else 0.0 for score in scores]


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
        _check_iteration(self.tolerance, self.max_iterations, self.damping)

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
        ranks = _pagerank(len(order), links, self.damping, self.tolerance, self.max_iterations)
        hubs, authorities = _hits(len(order), links, self.tolerance, self.max_iterations)
        blended = [
            _blend(
                (self.pagerank_weight, rank),
                (self.authority_weight, authority),
                (self.hub_weight, hub),
            )
            or 0.0
            for rank, authority, hub in zip(
                _relative(ranks), _relative(authorities), _relative(hubs), strict=True
            )
        ]
        normalized = _relative(blended)
        return {
            paper: SignalReading(
                available=True,
                raw=blended[i],
                normalized=normalized[i],
                explanation=(
                    f"{_level(normalized[i])} graph authority: cited by {cited_by[i]} of "
                    f"{len(order) - 1} other papers here (PageRank {ranks[i]:.3f}, "
                    f"HITS authority {authorities[i]:.3f}, hub {hubs[i]:.3f})"
                ),
            )
            for i, paper in enumerate(order)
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
        # A caller that changes its dict later must not change this provider.
        object.__setattr__(self, "preferences", MappingProxyType(dict(self.preferences)))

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
        best = max(known, key=lambda tag: (preferences[tag], tag))
        return SignalReading(
            available=True,
            raw=preferences[best],
            normalized=preferences[best],
            explanation=f"Archetype {best.replace('_', ' ')} (preference {preferences[best]:.2f})",
        )
