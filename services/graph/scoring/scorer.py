"""Combines the signals of each paper into one explained score."""

import math
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime

from services.graph.scoring.models import (
    PRESETS,
    SIGNALS,
    CitationEdge,
    OKScoreResult,
    PaperSignalInput,
    PresetName,
    ScoreWeights,
    SignalBreakdown,
    SignalName,
)
from services.graph.scoring.signals import (
    ArchetypeBoostSignalProvider,
    GraphAuthoritySignalProvider,
    RecencyVelocitySignalProvider,
    RelevanceSignalProvider,
    SignalProvider,
    SignalReading,
)


class OKScorer:
    def __init__(self, providers: Mapping[SignalName, SignalProvider] | None = None) -> None:
        """Replace any of the default providers. ``NullSignalProvider`` switches one off."""
        self._providers: dict[SignalName, SignalProvider] = {
            "relevance": RelevanceSignalProvider(),
            "recency_velocity": RecencyVelocitySignalProvider(),
            "graph_authority": GraphAuthoritySignalProvider(),
            "archetype_boost": ArchetypeBoostSignalProvider(),
            **(providers or {}),
        }
        if unknown := self._providers.keys() - set(SIGNALS):
            raise ValueError(f"unknown signals: {', '.join(sorted(unknown))}")

    def read_signals(
        self,
        papers: Sequence[PaperSignalInput],
        edges: Iterable[CitationEdge],
        *,
        reference_year: int,
    ) -> dict[SignalName, Mapping[str, SignalReading]]:
        """Read every signal once. The readings do not depend on the weights."""
        ids = {paper.corpusid for paper in papers}
        if len(ids) != len(papers):
            raise ValueError("duplicate paper")
        links = tuple(edges)
        readings: dict[SignalName, Mapping[str, SignalReading]] = {}
        for name in SIGNALS:
            found = self._providers[name].compute(papers, links, reference_year=reference_year)
            if missing := ids - found.keys():
                raise ValueError(f"the {name} provider skipped {len(missing)} papers")
            readings[name] = found
        return readings

    def score_subgraph(
        self,
        papers: Sequence[PaperSignalInput],
        edges: Iterable[CitationEdge],
        *,
        preset: PresetName = "balanced",
        custom_weights: ScoreWeights | None = None,
        reference_year: int | None = None,
    ) -> list[OKScoreResult]:
        """Score every paper, best first, with ties in corpus ID order.

        Custom weights take precedence over the preset, and the results then say ``custom``. Pass
        a reference year for reproducible results; the default is the current one.
        """
        if custom_weights is not None:
            preset, weights = "custom", custom_weights
        elif preset == "custom":
            raise ValueError("the custom preset needs custom_weights")
        else:
            weights = PRESETS[preset]
        if reference_year is None:
            reference_year = datetime.now(UTC).year
        readings = self.read_signals(papers, edges, reference_year=reference_year)
        results = [
            _combine(
                paper.corpusid,
                {name: readings[name][paper.corpusid] for name in SIGNALS},
                weights,
                preset,
            )
            for paper in papers
        ]
        return sorted(results, key=lambda result: (-result.total, result.corpusid))


def _combine(
    corpusid: str,
    readings: Mapping[SignalName, SignalReading],
    weights: ScoreWeights,
    preset: PresetName,
) -> OKScoreResult:
    requested = weights.requested()
    values: dict[SignalName, float] = {
        name: reading.normalized
        for name, reading in readings.items()
        if reading.normalized is not None
    }
    effective = weights.normalized(values.keys())
    # The user weighted only signals this paper lacks, so the others stand in for them.
    fallback = bool(values) and not any(requested[name] for name in values)

    breakdown: list[SignalBreakdown] = []
    for name, reading in readings.items():
        weight = effective.get(name, 0.0)
        explanation = reading.explanation
        if name not in values and values and requested[name] > 0:
            explanation += "; weight redistributed"
        elif name in values and fallback:
            explanation += "; used because no weighted signal is available"
        breakdown.append(
            SignalBreakdown(
                signal=name,
                available=reading.available,
                raw_value=reading.raw,
                normalized_value=reading.normalized,
                requested_weight=requested[name],
                effective_weight=weight,
                contribution=weight * values.get(name, 0.0),
                explanation=explanation,
            )
        )
    # Rounding in the weights can push a perfect score a few ulps above 1.
    total = min(1.0, math.fsum(part.contribution for part in breakdown))
    return OKScoreResult(
        corpusid=corpusid,
        total=total,
        display_score=round(5 * total, 2),
        preset=preset,
        active_signals=tuple(name for name in readings if name in values),
        missing_signals=tuple(name for name in readings if name not in values),
        breakdown=tuple(breakdown),
    )
