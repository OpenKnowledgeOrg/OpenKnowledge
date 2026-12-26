"""Combines the signals of each paper into one explained score."""

import math
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime

from services.graph.scoring.models import (
    PRESETS,
    RETRACTION_FACTOR,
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
    def __init__(
        self,
        providers: Mapping[SignalName, SignalProvider] | None = None,
        *,
        retraction_factor: float = RETRACTION_FACTOR,
    ) -> None:
        """Replace any of the default providers. ``NullSignalProvider`` switches one off."""
        if not 0 <= retraction_factor <= 1:
            raise ValueError("the retraction factor must be between 0 and 1")
        self.retraction_factor = retraction_factor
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
        """Score every paper, best first, with ties in the numeric order of the corpus IDs.

        A signal that no paper has gives its weight to the others. If only some papers lack it,
        ``_assumed_values`` says what they get instead. A paper without any positively weighted
        signal scores 0 and ranks last.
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
        assumed = _assumed_values(papers, readings)
        shares = weights.normalized(assumed.keys())
        results = [
            _combine(
                paper.corpusid,
                {name: readings[name][paper.corpusid] for name in SIGNALS},
                weights=weights,
                shares=shares,
                assumed=assumed,
                preset=preset,
                retraction_factor=self.retraction_factor if paper.retracted else None,
            )
            for paper in papers
        ]
        return sorted(results, key=lambda r: (-r.total, not r.has_signal, int(r.corpusid)))


def _assumed_values(
    papers: Sequence[PaperSignalInput],
    readings: Mapping[SignalName, Mapping[str, SignalReading]],
) -> dict[SignalName, float]:
    """What a paper gets for a signal that it lacks, for each signal that at least one paper has.

    A paper without relevance was found through citations and not by the search, so it gets 0.
    The same goes for one that only has a cosine without a reference, which must not count.
    In the other signals a gap only means that the data is unknown. The average of the papers
    that have the signal then neither rewards nor punishes it.
    """
    assumed: dict[SignalName, float] = {}
    for name, found in readings.items():
        values = [
            value for paper in papers if (value := found[paper.corpusid].normalized) is not None
        ]
        if values:
            assumed[name] = 0.0 if name == "relevance" else math.fsum(values) / len(values)
    return assumed


def _combine(
    corpusid: str,
    readings: Mapping[SignalName, SignalReading],
    *,
    weights: ScoreWeights,
    shares: Mapping[SignalName, float],
    assumed: Mapping[SignalName, float],
    preset: PresetName,
    retraction_factor: float | None,
) -> OKScoreResult:
    requested = weights.requested()
    # Assumed values alone must not give a paper a score.
    scored = any(reading.available and requested[name] > 0 for name, reading in readings.items())

    breakdown: list[SignalBreakdown] = []
    for name, reading in readings.items():
        weight = shares.get(name, 0.0) if scored else 0.0
        stand_in = None
        explanation = reading.explanation
        if requested[name] == 0:
            explanation += "; weight is 0, excluded from score"
        elif not reading.available:
            if not scored:
                explanation += "; no positively weighted signal available"
            elif name not in assumed:
                explanation += "; no paper here has this signal, weight redistributed"
            else:
                stand_in = assumed[name]
                explanation += (
                    "; counted as 0 because other papers have it"
                    if name == "relevance"
                    else f"; counted as {stand_in:.2f}, the average of the papers that have it"
                )
        value = stand_in if reading.normalized is None else reading.normalized
        breakdown.append(
            SignalBreakdown(
                signal=name,
                available=reading.available,
                raw=reading.raw,
                normalized=reading.normalized,
                assumed=stand_in,
                requested_weight=requested[name],
                weight_effective=weight,
                contribution=weight * (value or 0.0),
                explanation=explanation,
            )
        )
    # Rounding in the weights can push a perfect score a few ulps above 1.
    total = min(1.0, math.fsum(part.contribution for part in breakdown))
    if retraction_factor is not None:
        total *= retraction_factor
    # Otherwise rounding, for example in an assumed average, would order papers that are equal.
    total = round(total, 12)
    return OKScoreResult(
        corpusid=corpusid,
        total=total,
        display_score=round(5 * total, 2),
        preset=preset,
        retraction_factor=retraction_factor,
        active_signals=tuple(name for name, reading in readings.items() if reading.available),
        missing_signals=tuple(name for name, reading in readings.items() if not reading.available),
        breakdown=tuple(breakdown),
    )
