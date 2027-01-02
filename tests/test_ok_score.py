"""OK-Score weighting, graph signals and explanations, and the ranking ablation."""

import math
import random
from collections.abc import Mapping, Sequence
from itertools import pairwise
from statistics import correlation
from typing import Any, get_args

import pytest
from pydantic import ValidationError

from openknowledge_contracts.graph import ArchetypeTag
from services.graph.scoring import (
    PRESETS,
    RETRACTION_FACTOR,
    CitationEdge,
    CosineReference,
    NullSignalProvider,
    OKScorer,
    OKScoreResult,
    PaperSignalInput,
    PresetName,
    ScoreWeights,
    SignalName,
    SignalReading,
)
from services.graph.scoring.ablation import (
    AblationConfig,
    default_ablations,
    rank_correlation,
    ranking_metrics,
    run_ablation,
)
from services.graph.scoring.models import SIGNALS
from services.graph.scoring.signals import (
    ARCHETYPE_PREFERENCES,
    ArchetypeBoostSignalProvider,
    GraphAuthoritySignalProvider,
    RecencyVelocitySignalProvider,
    RelevanceSignalProvider,
    hits,
    pagerank,
)

YEAR = 2026
CYCLE: list[CitationEdge] = [("1", "2"), ("2", "3"), ("3", "1")]
# An invented model, for which unrelated papers have a cosine of about 0.6.
REFERENCE = CosineReference(floor=0.6, ceiling=0.9)


def paper(
    corpusid: str,
    *,
    year: int | None = 2020,
    citations: int | None = 10,
    bm25: float | None = 5.0,
    cosine: float | None = 0.5,
    tags: tuple[str, ...] | None = ("empirical",),
    unsure: bool = False,
    retracted: bool | None = None,
) -> PaperSignalInput:
    return PaperSignalInput(
        corpusid=corpusid,
        year=year,
        citation_count=citations,
        bm25_score=bm25,
        semantic_cosine=cosine,
        archetype_main_tags=tags,
        archetype_unsure=unsure,
        retracted=retracted,
    )


def random_graph(seed: int, n: int = 30) -> tuple[list[PaperSignalInput], list[CitationEdge]]:
    """Papers with randomly missing signals and citations that may form cycles."""
    rng = random.Random(seed)

    def maybe[T](value: T) -> T | None:
        return value if rng.random() < 0.7 else None

    papers = [
        PaperSignalInput(
            corpusid=str(i),
            year=maybe(rng.randint(1980, 2027)),
            citation_count=maybe(rng.randint(0, 5000)),
            bm25_score=maybe(rng.uniform(0, 30)),
            semantic_cosine=maybe(rng.uniform(-1, 1)),
            fwci=maybe(rng.uniform(0, 40)),
            citation_percentile=maybe(rng.random()),
            archetype_main_tags=maybe((rng.choice(["survey", "opinion", "unheard_of"]),)),
            archetype_unsure=rng.random() < 0.2,
            retracted=maybe(rng.random() < 0.2),
        )
        for i in range(1, n + 1)
    ]
    edges = [(str(rng.randint(1, n)), str(rng.randint(1, n))) for _ in range(n * 2)]
    return papers, edges


def check_invariants(result: OKScoreResult) -> None:
    parts = result.breakdown
    assert tuple(part.signal for part in parts) == SIGNALS
    assert math.isfinite(result.total) and 0 <= result.total <= 1
    assert result.display_score == pytest.approx(5 * result.total, abs=0.005 + 1e-9)
    factor = 1 if result.retraction_factor is None else result.retraction_factor
    total = factor * sum(part.contribution for part in parts)
    assert total == pytest.approx(result.total, abs=1e-9)
    assert result.active_signals == tuple(part.signal for part in parts if part.available)
    assert set(result.active_signals) | set(result.missing_signals) == set(SIGNALS)
    counted = any(part.available and part.requested_weight > 0 for part in parts)
    weight = sum(part.weight_effective for part in parts)
    assert weight == pytest.approx(1 if counted else 0, abs=1e-9)
    if not counted:
        assert result.total == 0
    for part in parts:
        assert part.explanation
        assert part.available == (part.normalized is not None)
        if part.available or part.weight_effective == 0:
            assert part.assumed is None
        value = part.normalized if part.available else part.assumed
        assert part.contribution == part.weight_effective * (value or 0)
        if part.requested_weight == 0:
            assert part.weight_effective == 0


# Weights


def test_presets() -> None:
    assert {name: tuple(w.requested().values()) for name, w in PRESETS.items()} == {
        "balanced": (0.40, 0.25, 0.25, 0.10),
        "foundational": (0.30, 0.10, 0.50, 0.10),
        "recent_rising": (0.30, 0.50, 0.10, 0.10),
    }


def test_weights_are_shared_among_available_signals() -> None:
    weights = ScoreWeights(relevance=8, recency_velocity=2, graph_authority=0, archetype_boost=10)
    assert weights.normalized({"relevance", "recency_velocity"}) == pytest.approx(
        {"relevance": 0.8, "recency_velocity": 0.2}
    )
    assert weights.normalized(set()) == {}
    # A signal without weight is switched off, even if it is the only one left.
    assert weights.normalized({"graph_authority"}) == {}
    huge = ScoreWeights(relevance=1e308, recency_velocity=1e308, graph_authority=1e308)
    assert sum(huge.normalized(set(SIGNALS)).values()) == pytest.approx(1)


@pytest.mark.parametrize("bad", [0.0, -1.0, math.nan, math.inf])
def test_invalid_weights_are_rejected(bad: float) -> None:
    with pytest.raises(ValidationError):
        ScoreWeights(relevance=bad)
    with pytest.raises(ValidationError):
        SignalReading(available=True, raw=math.nan, normalized=0.5, explanation="x")


def test_inputs_are_validated() -> None:
    # Float rounding may overshoot, but a dot product of raw vectors is an error.
    assert paper("1", cosine=1.00001).semantic_cosine == 1
    with pytest.raises(ValidationError):
        paper("1", cosine=30.3)
    # A percentile is a fraction here.
    with pytest.raises(ValidationError):
        PaperSignalInput(corpusid="1", citation_percentile=94.0)


# Signals


def relevance(
    papers: list[PaperSignalInput], reference: CosineReference | None = REFERENCE
) -> dict[str, SignalReading]:
    provider = RelevanceSignalProvider(cosine_reference=reference)
    return provider.compute(papers, (), reference_year=YEAR)


def test_relevance_uses_what_is_there() -> None:
    papers = [
        paper("1", bm25=10, cosine=None),
        paper("2", bm25=20, cosine=0.75),
        paper("3", bm25=0, cosine=None),
        paper("4", bm25=None, cosine=0.95),
        paper("5", bm25=None, cosine=-0.001),
        paper("6", bm25=None, cosine=None),
    ]
    readings = relevance(papers)
    values = [reading.normalized for reading in readings.values()]
    assert values == pytest.approx([0.5, 0.75, 0, 1, 0, None])
    assert all(reading.raw is None for reading in readings.values())
    assert readings["2"].explanation == "High relevance: BM25 20.0 (best here 20.0), cosine 0.75"
    assert readings["5"].explanation == "Low relevance: cosine 0.00"

    # Without a reference nobody knows what a cosine means, so only text matches count.
    readings = relevance(papers, None)
    assert readings["2"].explanation == (
        "High text match among these papers: BM25 20.0 (best here 20.0), "
        "cosine 0.75 (not scored without a reference)"
    )
    assert readings["6"].explanation == "Relevance unknown: nothing to compare"
    values = [reading.normalized for reading in readings.values()]
    assert values == pytest.approx([0.5, 1, 0, None, None, None])
    assert readings["4"].explanation == (
        "Relevance unknown: cosine 0.95 (not scored without a reference)"
    )


def test_text_matches_are_relative_to_the_best_one() -> None:
    def values(*scores: float) -> list[float | None]:
        papers = [paper(str(i), bm25=score, cosine=None) for i, score in enumerate(scores)]
        return [reading.normalized for reading in relevance(papers).values()]

    assert values(0) == [0]
    assert values(0, 0) == [0, 0]
    assert values(7) == [1]
    # The weakest match does not depend on whether another paper did not match at all.
    assert values(20, 25) == pytest.approx([0.8, 1])
    assert values(20, 25, 0) == pytest.approx([0.8, 1, 0])


@pytest.mark.parametrize(
    ("floor", "ceiling"), [(0.7, 0.7), (0.8, 0.7), (math.nan, 0.9), (0.6, math.inf)]
)
def test_an_unusable_cosine_reference_is_rejected(floor: float, ceiling: float) -> None:
    with pytest.raises(ValidationError):
        CosineReference(floor=floor, ceiling=ceiling)


def noisy_graph(related: int, unrelated: int) -> tuple[list[PaperSignalInput], set[str]]:
    """Mostly unrelated papers, whose cosines spread around the floor of the reference.

    Every tenth unrelated paper has only a cosine, and every fifth related one only a text match.
    Without related papers no text matches either, because BM25 only compares papers.
    """
    rng = random.Random(2)
    good = [
        paper(
            str(i),
            bm25=rng.uniform(12, 35),
            cosine=None if i % 5 == 0 else rng.uniform(0.75, 0.9),
        )
        for i in range(1, related + 1)
    ]
    noise = [
        paper(
            str(1000 + i),
            bm25=None if i % 10 == 0 else rng.uniform(0, 4) if related else 0.0,
            cosine=rng.uniform(0.54, 0.66),
        )
        for i in range(unrelated)
    ]
    return [*noise, *good], {p.corpusid for p in good}


def test_unrelated_papers_stay_below_related_ones() -> None:
    papers, related = noisy_graph(related=25, unrelated=475)
    readings = relevance(papers)
    ranked = sorted(papers, key=lambda p: -(readings[p.corpusid].normalized or 0))
    assert {p.corpusid for p in ranked[:25]} == related


def test_a_graph_of_unrelated_papers_has_no_relevant_one() -> None:
    papers, _ = noisy_graph(related=0, unrelated=100)
    for reading in relevance(papers).values():
        assert reading.explanation.startswith("Low relevance")


def test_velocity_is_age_normalized_and_blends_openalex() -> None:
    provider = RecencyVelocitySignalProvider(recency_bonus=0)
    papers = [
        paper("1", year=2025, citations=85),  # 42.5 a year
        paper("2", year=2007, citations=85),  # 4.25 a year
        paper("3", year=2030, citations=0),  # dated ahead of the reference year
        paper("4", year=None),
        paper("5", citations=None),
        PaperSignalInput(corpusid="6", year=2025, citation_count=85, citation_percentile=0.94),
        PaperSignalInput(corpusid="7", fwci=1000.0),
    ]
    readings = provider.compute(papers, (), reference_year=YEAR)
    assert readings["1"].raw == 42.5 and readings["1"].normalized == 1
    assert readings["2"].normalized == pytest.approx(math.log1p(4.25) / math.log1p(42.5))
    assert readings["3"].normalized == 0
    assert not readings["4"].available and not readings["5"].available
    assert readings["6"].normalized == pytest.approx((0.5 + 0.25 * 0.94) / 0.75)
    assert readings["6"].explanation == "High citation velocity (42.5/yr, p94, published 2025)"
    assert readings["7"].normalized == 1 and readings["7"].raw is None

    # A part without weight neither counts nor shows up.
    only_fwci = RecencyVelocitySignalProvider(velocity_weight=0, percentile_weight=0)
    full = PaperSignalInput(
        corpusid="1", year=2025, citation_count=85, citation_percentile=0.94, fwci=1.0
    )
    reading = only_fwci.compute([full, paper("2")], (), reference_year=YEAR)["1"]
    assert reading.raw is None
    assert reading.explanation == "Low citation velocity (FWCI 1.0, published 2025)"

    uncited = [paper("1", year=2026, citations=0), paper("2", year=2023, citations=0)]
    readings = RecencyVelocitySignalProvider().compute(uncited, (), reference_year=YEAR)
    assert [readings[i].normalized for i in "12"] == pytest.approx([0.3, 0.15])


def test_archetypes_prefer_the_best_known_tag_or_abstain() -> None:
    papers = [
        paper("1", tags=("opinion", "survey")),
        paper("2", tags=("non_research", "from_a_later_taxonomy")),
        paper("3", tags=("from_a_later_taxonomy",)),
        paper("4", tags=()),
        paper("5", tags=None),
        paper("6", unsure=True),
    ]
    readings = ArchetypeBoostSignalProvider().compute(papers, (), reference_year=YEAR)
    assert [readings[i].normalized for i in "123456"] == [1.0, 0.05, None, None, None, None]
    # An override leaves the other preferences alone.
    preferences = {"survey": 0.1}
    custom = ArchetypeBoostSignalProvider(preferences)
    preferences["survey"] = 1.0
    assert custom.compute(papers, (), reference_year=YEAR)["1"].normalized == 0.35
    # Equal preferences do not depend on the order of the tags.
    tied = [
        paper("1", tags=("empirical", "theoretical")),
        paper("2", tags=("theoretical", "empirical")),
    ]
    first, second = ArchetypeBoostSignalProvider().compute(tied, (), reference_year=YEAR).values()
    assert first == second


def test_pagerank_and_hits_on_a_star() -> None:
    leaves = ["2", "3", "4", "5"]
    edges = [(leaf, "1") for leaf in leaves]
    ranks = pagerank(["1", *leaves], edges)
    # The hub is dangling: hub = leaf * (1 + 4d) and hub + 4 * leaf = 1.
    leaf = 1 / (5 + 4 * 0.85)
    assert ranks == pytest.approx({"1": leaf * (1 + 4 * 0.85), **dict.fromkeys(leaves, leaf)})
    hubs, authorities = hits(["1", *leaves], edges)
    assert authorities == {"1": 1, **dict.fromkeys(leaves, 0)}
    assert hubs == {"1": 0, **dict.fromkeys(leaves, 0.25)}


def test_pagerank_and_hits_on_a_dag() -> None:
    # 3 cites 1 and 2, and 4 cites 2.
    edges = [("3", "1"), ("3", "2"), ("4", "2")]
    d = 0.85
    base = 1 / (4 + 2 * d)
    expected = {"1": base * (1 + d / 2), "2": base * (1 + 3 * d / 2), "3": base, "4": base}
    assert sum(expected.values()) == pytest.approx(1)
    assert pagerank("1234", edges) == pytest.approx(expected)
    # The authorities are the leading eigenvector (1, phi) of [[1, 1], [1, 2]].
    phi = (1 + math.sqrt(5)) / 2
    hubs, authorities = hits("1234", edges)
    assert authorities == pytest.approx({"1": 1 / (1 + phi), "2": phi / (1 + phi), "3": 0, "4": 0})
    assert hubs["3"] / hubs["4"] == pytest.approx(phi)


def test_pagerank_and_hits_on_a_cycle_and_without_edges() -> None:
    third = dict.fromkeys("123", 1 / 3)
    assert pagerank("123", CYCLE) == pytest.approx(third)
    assert hits("123", CYCLE) == (pytest.approx(third), pytest.approx(third))
    assert pagerank("123", []) == pytest.approx(third)
    assert hits("123", []) == (dict.fromkeys("123", 0), dict.fromkeys("123", 0))
    assert pagerank([], []) == {} and hits([], []) == ({}, {})


@pytest.mark.parametrize("tolerance", [0.0, -1.0, math.nan, math.inf])
def test_an_unusable_tolerance_is_rejected(tolerance: float) -> None:
    for call in (
        lambda: GraphAuthoritySignalProvider(tolerance=tolerance),
        lambda: pagerank("123", CYCLE, tolerance=tolerance),
        lambda: hits("123", CYCLE, tolerance=tolerance),
    ):
        with pytest.raises(ValueError, match="tolerance"):
            call()


def test_graph_authority_sees_only_the_subgraph() -> None:
    provider = GraphAuthoritySignalProvider()
    papers = [paper(i) for i in "1234"]
    outside: list[CitationEdge] = [("1", "1"), ("1", "99"), ("99", "2")]
    readings = provider.compute(papers, outside, reference_year=YEAR)
    assert not any(reading.available for reading in readings.values())

    edges: list[CitationEdge] = [("2", "1"), ("3", "1"), ("3", "2")]
    readings = provider.compute(papers, edges, reference_year=YEAR)
    assert readings["1"].normalized == 1
    assert "cited by 2 of 3 other papers" in readings["1"].explanation
    # A repeated edge and the input order change nothing.
    again = provider.compute(papers[::-1], [*edges[::-1], *outside, edges[0]], reference_year=YEAR)
    assert again == readings


@pytest.mark.parametrize("damping", [0.0, 1.0, math.nan])
def test_an_unusable_damping_is_rejected(damping: float) -> None:
    with pytest.raises(ValueError, match="damping"):
        GraphAuthoritySignalProvider(damping=damping)


# With the second tolerance, the PageRanks of 1000 papers all look equal.
@pytest.mark.parametrize("tolerance", [1e-10, 0.1])
def test_uncited_papers_have_no_graph_authority(tolerance: float) -> None:
    provider = GraphAuthoritySignalProvider(authority_weight=0, tolerance=tolerance)
    papers = [paper(str(i)) for i in range(1000)]
    readings = provider.compute(papers, [("0", "1")], reference_year=YEAR)
    assert readings.pop("1").normalized == 1
    assert {reading.normalized for reading in readings.values()} == {0}
    # In a cycle all papers are cited equally, none of them less than the others.
    readings = provider.compute([paper(i) for i in "123"], CYCLE, reference_year=YEAR)
    assert {reading.normalized for reading in readings.values()} == {1}


def test_huge_provider_weights_do_not_overflow() -> None:
    provider = RelevanceSignalProvider(1e308, 1e308, REFERENCE)
    reading = provider.compute([paper("1", cosine=0.6)], (), reference_year=YEAR)["1"]
    assert reading.normalized == 0.5


# Scorer


@pytest.mark.parametrize("preset", PRESETS)
def test_invariants_hold_with_random_gaps(preset: PresetName) -> None:
    scorer = OKScorer({"relevance": RelevanceSignalProvider(cosine_reference=REFERENCE)})
    for seed in range(20):
        papers, edges = random_graph(seed)
        results = scorer.score_subgraph(papers, edges, preset=preset, reference_year=YEAR)
        assert len(results) == len(papers)
        for result in results:
            check_invariants(result)
            assert result.preset == preset
        keys = [(-r.total, not r.has_signal, int(r.corpusid)) for r in results]
        assert keys == sorted(keys)
        shuffled = scorer.score_subgraph(
            papers[::-1], edges[::-1], preset=preset, reference_year=YEAR
        )
        assert shuffled == results


def test_a_paper_without_a_text_match_does_not_tie_the_best_one() -> None:
    papers = [
        paper("1", year=YEAR, bm25=20, tags=None),
        paper("2", year=YEAR, bm25=10, tags=None),
        paper("3", year=YEAR, bm25=None, tags=None),
    ]
    results = OKScorer().score_subgraph(papers, CYCLE, reference_year=YEAR)
    for result in results:
        check_invariants(result)
    assert [result.corpusid for result in results] == ["1", "2", "3"]
    # No paper has an archetype, so that weight is shared, but the third paper keeps its 0.
    assert [r.total for r in results] == pytest.approx([1, 0.7 / 0.9, 0.5 / 0.9])
    found_by_citation = results[2]
    assert found_by_citation.missing_signals == ("relevance", "archetype_boost")
    relevance_part, *_, archetype_part = found_by_citation.breakdown
    assert (relevance_part.normalized, relevance_part.assumed) == (None, 0)
    assert relevance_part.explanation.endswith("; counted as 0 because other papers have it")
    assert (archetype_part.assumed, archetype_part.weight_effective) == (None, 0)
    assert archetype_part.explanation == (
        "Archetype signal not loaded; no paper here has this signal, weight redistributed"
    )


def test_a_survey_of_which_nothing_else_is_known_gets_no_perfect_score() -> None:
    survey = PaperSignalInput(corpusid="1", archetype_main_tags=("survey",))
    others = [paper("2", year=YEAR, bm25=20), paper("3", year=YEAR, bm25=10)]
    results = OKScorer().score_subgraph([survey, *others], [], reference_year=YEAR)
    assert [result.corpusid for result in results] == ["2", "3", "1"]
    # Without citations between the papers, three signals share the weight. The survey gets 0 for
    # relevance and the citation velocity of the others.
    assert results[2].total == pytest.approx((0.25 * 1 + 0.10 * 1) / 0.75)
    check_invariants(results[2])


def test_every_tag_of_the_classifier_is_served_and_scored() -> None:
    # The head names of the v0.5 classifier, which reach the graph unchanged.
    tags = {
        "survey",
        "dataset_benchmark",
        "artifact",
        "opinion",
        "theoretical",
        "methodological",
        "empirical",
        "non_research",
        "interpretive",
    }
    assert set(get_args(ArchetypeTag)) == tags == ARCHETYPE_PREFERENCES.keys()


@pytest.mark.parametrize(("tags", "unsure"), [(None, False), (("non_research",), True)])
def test_a_missing_archetype_counts_as_an_average_one(
    tags: tuple[str, ...] | None, unsure: bool
) -> None:
    papers = [
        paper("1", tags=tags, unsure=unsure),
        paper("2", tags=("survey",)),
        paper("3", tags=("opinion",)),
    ]
    results = OKScorer().score_subgraph(papers, CYCLE, reference_year=YEAR)
    # The papers differ in nothing else.
    assert [result.corpusid for result in results] == ["2", "1", "3"]
    result = results[1]
    check_invariants(result)
    assert result.missing_signals == ("archetype_boost",)
    part = result.breakdown[-1]
    assert (part.normalized, part.weight_effective) == (None, 0.1)
    assert part.assumed == pytest.approx((1 + 0.35) / 2)
    assert part.explanation.endswith("; counted as 0.68, the average of the papers that have it")


def test_only_papers_known_to_be_retracted_lose_score() -> None:
    papers = [paper("1", retracted=True), paper("2", retracted=False), paper("3")]

    def score(scorer: OKScorer) -> dict[str, OKScoreResult]:
        results = scorer.score_subgraph(papers, CYCLE, reference_year=YEAR)
        return {result.corpusid: result for result in results}

    results = score(OKScorer())
    assert results["1"].total == pytest.approx(RETRACTION_FACTOR * results["2"].total)
    assert results["1"].display_score == round(5 * results["1"].total, 2)
    assert results["1"].breakdown == results["2"].breakdown
    assert results["2"].total == results["3"].total
    assert [results[i].retraction_factor for i in "123"] == [RETRACTION_FACTOR, None, None]
    # A factor of 1 switches the penalty off, but the paper is still marked.
    results = score(OKScorer(retraction_factor=1))
    assert results["1"].total == results["2"].total
    assert results["1"].retraction_factor == 1
    for bad in (-0.1, 1.1, math.nan):
        with pytest.raises(ValueError, match="retraction factor"):
            OKScorer(retraction_factor=bad)


def test_equal_scores_are_ordered_by_the_number_of_the_id() -> None:
    papers = [paper(i) for i in ("100", "9", "10")]
    results = OKScorer().score_subgraph(papers, [], reference_year=YEAR)
    assert [result.corpusid for result in results] == ["9", "10", "100"]
    report = run_ablation(papers, [], {"9": 2, "10": 2, "100": 2}, reference_year=YEAR)
    assert {row.top_10 for row in report.rows} == {("9", "10", "100")}


def test_rounding_in_an_average_does_not_break_a_tie() -> None:
    # The average of 0.35, 0.35 and 0.35 is 0.3499999999999999.
    papers = [
        PaperSignalInput(corpusid=id, bm25_score=0, citation_percentile=None if id == "1" else 0.35)
        for id in "1234"
    ]
    results = OKScorer().score_subgraph(papers, (), reference_year=YEAR)
    assert [result.corpusid for result in results] == ["1", "2", "3", "4"]
    assert len({result.total for result in results}) == 1


def test_absent_embeddings_leave_the_other_signals_alone() -> None:
    papers = [paper("1", bm25=9, cosine=None), paper("2", bm25=1, cosine=None)]
    first, second = OKScorer().score_subgraph(papers, CYCLE, reference_year=YEAR)
    assert (first.corpusid, first.missing_signals, second.missing_signals) == ("1", (), ())


def test_a_paper_without_signals_scores_zero() -> None:
    papers = [PaperSignalInput(corpusid="1"), PaperSignalInput(corpusid="2")]
    for result in OKScorer().score_subgraph(papers, [], reference_year=YEAR):
        check_invariants(result)
        assert result.total == result.display_score == 0
        assert result.active_signals == () and result.missing_signals == SIGNALS
        assert not any("redistributed" in part.explanation for part in result.breakdown)
    assert OKScorer().score_subgraph([], []) == []


@pytest.mark.parametrize("signal", SIGNALS)
def test_a_single_slider_ranks_by_that_signal_alone(signal: SignalName) -> None:
    papers, edges = random_graph(11)
    results = OKScorer().score_subgraph(
        papers, edges, custom_weights=ScoreWeights(**{signal: 1.0}), reference_year=YEAR
    )
    for result in results:
        check_invariants(result)
        part = next(part for part in result.breakdown if part.signal == signal)
        factor = 1 if result.retraction_factor is None else result.retraction_factor
        assert result.total == pytest.approx(factor * (part.normalized or 0), abs=1e-9)


def test_a_switched_off_signal_never_ranks_a_paper() -> None:
    # Paper 1 lacks the only weighted signal but is perfect in the others.
    papers = [
        paper("1", tags=None, year=2026, citations=10**6, bm25=30, cosine=1.0),
        paper("2", tags=("non_research",), citations=0, bm25=1, cosine=-1.0),
    ]
    weights = ScoreWeights(archetype_boost=1)
    first, second = OKScorer().score_subgraph(
        papers, [("2", "1")], custom_weights=weights, reference_year=YEAR
    )
    for result in (first, second):
        check_invariants(result)
        assert result.preset == "custom"
    assert (first.corpusid, first.total) == ("2", 0.05)
    assert (second.corpusid, second.total) == ("1", 0)
    assert second.active_signals == ("relevance", "recency_velocity", "graph_authority")
    assert second.breakdown[0].explanation.endswith("; weight is 0, excluded from score")
    assert second.breakdown[-1].explanation == (
        "Archetype signal not loaded; no positively weighted signal available"
    )


def test_presets_and_sliders_move_the_expected_papers() -> None:
    papers = [
        paper("1", year=2025, citations=60),  # rising
        paper("2", year=2005, citations=60),  # stagnant
        paper("3", year=2005, citations=60),  # the foundation all others cite
        paper("4", year=2015, citations=60),
        paper("5", year=2015, citations=60),
    ]
    edges = [(str(i), "3") for i in (1, 2, 4, 5)]

    def order(preset: PresetName) -> list[str]:
        results = OKScorer().score_subgraph(papers, edges, preset=preset, reference_year=YEAR)
        return [result.corpusid for result in results]

    assert order("foundational")[0] == "3"
    assert order("recent_rising")[0] == "1"
    assert order("recent_rising").index("1") < order("recent_rising").index("2")


@pytest.mark.parametrize("signal", SIGNALS)
def test_raising_a_slider_never_reverses_a_lead_in_that_signal(signal: SignalName) -> None:
    papers, edges = random_graph(7)
    papers = [
        paper(p.corpusid, year=p.year or 2000, citations=p.citation_count or 0, bm25=float(i))
        for i, p in enumerate(papers)
    ]
    signal_values: dict[str, float] = {}
    places: list[dict[str, int]] = []
    for weight in (0.0, 0.1, 0.5, 2.0, 50.0):
        weights = ScoreWeights(**{**PRESETS["balanced"].requested(), signal: weight})
        results = OKScorer().score_subgraph(
            papers, edges, custom_weights=weights, reference_year=YEAR
        )
        places.append({result.corpusid: i for i, result in enumerate(results)})
        for result in results:
            value = next(p.normalized for p in result.breakdown if p.signal == signal)
            assert value is not None
            signal_values[result.corpusid] = value
    for before, after in pairwise(places):
        for a, a_value in signal_values.items():
            for b, b_value in signal_values.items():
                if a_value > b_value and before[a] < before[b]:
                    assert after[a] < after[b]


def test_providers_can_be_swapped() -> None:
    class Fixed:
        def compute(
            self,
            papers: Sequence[PaperSignalInput],
            edges: Sequence[CitationEdge],
            *,
            reference_year: int,
        ) -> Mapping[str, SignalReading]:
            reading = SignalReading(available=True, raw=7.0, normalized=1.0, explanation="Fixed")
            return {p.corpusid: reading for p in papers if p.corpusid != "9"}

    off = NullSignalProvider()
    scorer = OKScorer(
        {
            "relevance": Fixed(),
            "recency_velocity": off,
            "graph_authority": off,
            "archetype_boost": off,
        }
    )
    (result,) = scorer.score_subgraph([paper("1")], [])
    check_invariants(result)
    assert (result.total, result.active_signals) == (1, ("relevance",))
    with pytest.raises(ValueError, match="relevance provider skipped 1 papers"):
        scorer.score_subgraph([paper("9")], [])


def test_scorer_rejects_ambiguous_requests() -> None:
    with pytest.raises(ValueError, match="duplicate paper"):
        OKScorer().score_subgraph([paper("1"), paper("1")], [])
    with pytest.raises(ValueError, match="custom_weights"):
        OKScorer().score_subgraph([paper("1")], [], preset="custom")


# Ablation


def test_ablation_ranks_like_the_scorer() -> None:
    # Paper 1 has nothing that counts here, while paper 2 was compared and did not match.
    # The match of paper 4 is worth less than that of paper 3 because it is retracted.
    papers = [
        paper("1", bm25=None),
        paper("2", bm25=0),
        paper("3", bm25=5),
        paper("4", bm25=10, retracted=True),
    ]
    text = ScoreWeights(relevance=1)
    judgments = {p.corpusid: 2 for p in papers}
    configs = [AblationConfig(name="text", ranking=text)]
    for scorer, order in (
        (OKScorer(), ("3", "4", "2", "1")),
        (OKScorer(retraction_factor=0.9), ("4", "3", "2", "1")),
    ):
        results = scorer.score_subgraph(papers, [], custom_weights=text, reference_year=YEAR)
        assert tuple(result.corpusid for result in results) == order
        assert [result.has_signal for result in results] == [True, True, True, False]
        report = run_ablation(papers, [], judgments, configs, reference_year=YEAR, scorer=scorer)
        assert report.rows[0].top_10 == order


def test_metrics_match_the_validation_script() -> None:
    # The example of Validation/metrics.py: 4 relevant works, 2 of them found.
    grades = {str(i): int(i < 4) for i in range(12)}
    ideal = 1 + 1 / math.log2(3) + 1 / 2 + 1 / math.log2(5)
    metrics = ranking_metrics(["0", "1", "4"], grades, min_relevant=1)
    assert metrics.ndcg_at_10 == metrics.ndcg_at_20 == pytest.approx((1 + 1 / math.log2(3)) / ideal)
    assert (metrics.precision_at_10, metrics.recall_at_50, metrics.mrr) == (0.2, 0.5, 1)
    assert ranking_metrics([str(i) for i in range(10)], grades, min_relevant=1).ndcg_at_10 == 1


def test_metrics_use_graded_gains_and_cutoffs() -> None:
    # Gains 0, 7 and 1 at ranks 1 to 3, against the ideal 7, 1, 0.
    metrics = ranking_metrics(["1", "2", "3"], {"1": 0, "2": 3, "3": 1})
    assert metrics.ndcg_at_10 == pytest.approx((7 / math.log2(3) + 1 / 2) / (7 + 1 / math.log2(3)))
    assert metrics.mrr == 0.5
    # One relevant paper, at rank 11.
    ranking = [str(i) for i in range(1, 61)]
    metrics = ranking_metrics(ranking, {**dict.fromkeys(ranking, 0), "11": 2})
    assert metrics.ndcg_at_10 == metrics.precision_at_10 == 0
    assert metrics.ndcg_at_20 == pytest.approx(1 / math.log2(12))
    assert (metrics.recall_at_50, metrics.mrr) == (1, 1 / 11)
    # At rank 51 it is too late for recall.
    metrics = ranking_metrics(ranking, {**dict.fromkeys(ranking, 0), "51": 2})
    assert (metrics.recall_at_50, metrics.mrr) == (0, 1 / 51)


def test_tangential_papers_count_for_ndcg_only() -> None:
    # Three tangential papers were found, and the essential one was missed.
    papers = [paper(str(i), bm25=10 - i) for i in range(1, 4)]
    configs = [AblationConfig(name="text", ranking="bm25_score")]
    judgments = {"1": 1, "2": 1, "3": 1, "9": 3}
    for min_relevant, relevant, found in ((1, 4, (0.3, 0.75, 1)), (2, 1, (0, 0, 0))):
        report = run_ablation(
            papers, [], judgments, configs, reference_year=YEAR, min_relevant=min_relevant
        )
        metrics = report.rows[0].metrics
        assert (report.min_relevant, report.relevant) == (min_relevant, relevant)
        assert (metrics.precision_at_10, metrics.recall_at_50, metrics.mrr) == found
        assert 0 < metrics.ndcg_at_10 < 1
    assert ranking_metrics(["1"], judgments) == ranking_metrics(["1"], judgments, min_relevant=2)
    with pytest.raises(ValueError, match="grade 2 or higher"):
        ranking_metrics(["1"], {"1": 1})
    with pytest.raises(ValueError, match="1, 2 or 3"):
        ranking_metrics(["1"], {"1": 1}, min_relevant=0)


@pytest.mark.parametrize(
    ("ordered", "grades"),
    [
        (["1", "1"], {"1": 2}),
        (["2"], {"1": 2}),
        (["1"], {"1": 1}),
        (["1"], {"1": 4}),
        (["1"], {"1": True}),
        (["1"], {"1": 2.0}),
    ],
)
def test_metrics_reject_unusable_judgments(ordered: list[str], grades: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        ranking_metrics(ordered, grades)


def scoring(*values: float | None) -> dict[str, float | None]:
    return {str(i): value for i, value in enumerate(values)}


def test_rank_correlation_without_ties() -> None:
    ascending = scoring(1, 2, 3, 4)
    assert rank_correlation(ascending, ascending) == (1, 1)
    assert rank_correlation(scoring(4, 3, 2, 1), ascending) == (-1, -1)
    # One discordant pair of six, and two papers off by one.
    assert rank_correlation(scoring(2, 1, 3, 4), ascending) == pytest.approx(
        (1 - 2 / 6, 1 - 6 * 2 / 60)
    )
    with pytest.raises(ValueError):
        rank_correlation(scoring(1, 2), {"0": 1, "7": 2})
    for bad in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match="finite"):
            rank_correlation(scoring(bad, 2), scoring(1, 2))


def test_rank_correlation_with_ties() -> None:
    # Four concordant pairs and one tie in each. Midranks 1, 2.5, 2.5, 4 and 1.5, 3, 1.5, 4.
    tau, rho = rank_correlation(scoring(1, 2, 2, 3), scoring(1, 2, 1, 3))
    assert tau == pytest.approx(4 / 5)
    assert rho == pytest.approx(3.75 / 4.5)
    # Missing scores are one tie below zero.
    assert rank_correlation(scoring(None, None, 0, 1), scoring(1, 1, 2, 3)) == (1, 1)
    # Only rounding tells the first two papers apart.
    assert rank_correlation(scoring(0.1 + 0.2, 0.3, 1), scoring(1, 1, 2)) == (1, 1)
    assert rank_correlation(scoring(None, None), scoring(1, 2)) == (None, None)
    assert rank_correlation(scoring(1), scoring(1)) == (None, None)


def test_rank_correlation_agrees_with_counting_pairs() -> None:
    rng = random.Random(5)
    for _ in range(200):
        n = rng.randint(2, 25)
        xs, ys = ([rng.choice([None, 0, 1, 2, 3, 4]) for _ in range(n)] for _ in range(2))
        signs = [(compare(xs[i], xs[j]), compare(ys[i], ys[j])) for i in range(n) for j in range(i)]
        spread = math.sqrt(sum(a * a for a, _ in signs) * sum(b * b for _, b in signs))
        tau, rho = rank_correlation(scoring(*xs), scoring(*ys))
        if spread == 0:
            assert tau is None and rho is None
            continue
        assert tau == pytest.approx(sum(a * b for a, b in signs) / spread)
        ranks = [[sum(compare(v, w) for w in vs) for v in vs] for vs in (xs, ys)]
        assert rho == pytest.approx(correlation(*ranks))


def compare(a: float | None, b: float | None) -> int:
    x, y = (-1 if value is None else value for value in (a, b))
    return (x > y) - (x < y)


def test_ties_do_not_inflate_the_agreement_of_an_ablation() -> None:
    # Citations order the papers exactly against their IDs, and almost no text score is known.
    papers = [paper(str(i), citations=i, bm25=1 if i == 11 else None) for i in range(11, 31)]
    configs = [
        AblationConfig(name="text", ranking="bm25_score"),
        AblationConfig(name="cited", ranking="citation_count"),
    ]
    report = run_ablation(
        papers, [], {str(i): 2 for i in range(11, 31)}, configs, reference_year=YEAR
    )
    # 19 pairs differ in text score, all discordant, against 190 pairs of citation counts.
    assert report.rows[1].kendall_tau == pytest.approx(-19 / math.sqrt(19 * 190))


def test_default_ablation_covers_presets_signals_and_baselines() -> None:
    papers, edges = random_graph(3)
    judgments = {p.corpusid: i % 4 for i, p in enumerate(papers)}
    report = run_ablation(papers, edges, judgments, reference_year=YEAR)
    assert [row.name for row in report.rows] == [
        *PRESETS,
        *(f"balanced without {signal}" for signal in SIGNALS),
        "citation count only",
        "BM25 only",
    ]
    assert (report.baseline, report.rows[0].kendall_tau) == ("balanced", 1)
    # Replayed readings give the ranking of a direct call.
    for row, weights in zip(report.rows, PRESETS.values(), strict=False):
        results = OKScorer().score_subgraph(
            papers, edges, custom_weights=weights, reference_year=YEAR
        )
        assert row.top_10 == tuple(result.corpusid for result in results[:10])
    assert type(report).model_validate_json(report.model_dump_json()) == report


def test_ablation_exposes_popularity_bias() -> None:
    papers = [
        *(paper(str(i), year=1990, citations=1000 * i, bm25=1) for i in range(1, 11)),
        *(paper(str(i), year=2025, citations=i, bm25=i) for i in range(11, 21)),
    ]
    judgments = {p.corpusid: 3 if p.year == 2025 else 0 for p in papers}
    judgments["99"] = 0
    configs = [
        AblationConfig(name="cited most", ranking="citation_count"),
        AblationConfig(name="text", ranking="bm25_score"),
    ]
    report = run_ablation(papers, [], judgments, configs, reference_year=YEAR)
    popular, text = report.rows
    assert (popular.recent_share_at_10, popular.metrics.ndcg_at_10) == (0, 0)
    assert (text.recent_share_at_10, text.metrics.ndcg_at_10) == (1, 1)
    assert popular.metrics.mrr == pytest.approx(1 / 11)


def test_given_papers_count_in_the_scoring_but_are_not_ranked() -> None:
    # Paper 2 has no citation data. It gets the average, which paper 1 lifts above paper 3.
    papers = [paper("1", citations=1000), paper("2", citations=None), paper("3", citations=100)]
    weights = ScoreWeights(recency_velocity=1, graph_authority=1)
    report = run_ablation(
        papers,
        [("2", "1"), ("3", "1")],
        {"2": 2, "3": 2},
        [AblationConfig(name="both", ranking=weights)],
        reference_year=YEAR,
        given={"1"},
    )
    assert (report.papers, report.rows[0].top_10) == (2, ("2", "3"))


def test_ablation_needs_judgments_only_for_the_top_50() -> None:
    papers = [paper(str(i), bm25=100 - i) for i in range(1, 61)]
    configs = [AblationConfig(name="text", ranking="bm25_score")]
    judgments = {str(i): 2 for i in range(1, 51)}
    report = run_ablation(papers, [], judgments, configs, reference_year=YEAR)
    assert (report.papers, report.rows[0].metrics.recall_at_50) == (60, 1)
    # A relevant paper below the cutoff still counts for MRR, as in a direct call.
    late = {**dict.fromkeys(judgments, 0), "55": 3}
    report = run_ablation(papers, [], late, configs, reference_year=YEAR)
    assert report.rows[0].metrics.mrr == 1 / 55
    del judgments["50"]
    with pytest.raises(ValueError, match="judge these ranked papers first: 50$"):
        run_ablation(papers, [], judgments, configs, reference_year=YEAR)


def test_ablation_rejects_unclear_configurations() -> None:
    config = default_ablations()[0]
    with pytest.raises(ValueError, match="distinct names"):
        run_ablation([paper("1")], [], {"1": 1}, [config, config], reference_year=YEAR)
    with pytest.raises(ValueError, match="no configuration is named"):
        run_ablation([paper("1")], [], {"1": 1}, [config], reference_year=YEAR, baseline="x")
