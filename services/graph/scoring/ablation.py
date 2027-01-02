"""Compares OK-Score configurations and baselines against graded relevance judgements (RQ2)."""

import math
from bisect import bisect_left, bisect_right, insort
from collections import Counter
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import Field, NonNegativeInt, PositiveInt

from openknowledge_contracts.api import CorpusId
from services.graph.scoring.models import (
    PRESETS,
    SIGNALS,
    BuiltinPresetName,
    CitationEdge,
    PaperSignalInput,
    Record,
    ScoreWeights,
    SignalName,
    Unit,
)
from services.graph.scoring.scorer import OKScorer
from services.graph.scoring.signals import SignalReading

# The deepest cutoff. Every paper ranked this high needs a judgement.
DEPTH = 50
# Grades are 0 irrelevant, 1 tangential, 2 useful and 3 essential.
MIN_RELEVANT = 2
Baseline = Literal["citation_count", "bm25_score"]
Correlation = Annotated[float, Field(ge=-1, le=1)]


class AblationConfig(Record):
    """One ranking to evaluate: OK-Score weights, or a plain sort by one input field.

    A signal with weight zero is switched off. Papers left without any signal have no score and
    rank last. Retracted papers lose score as in the OK-Score, but not in the plain sorts.
    """

    name: Annotated[str, Field(min_length=1)]
    ranking: ScoreWeights | Baseline


class RankingMetrics(Record):
    ndcg_at_10: Unit
    ndcg_at_20: Unit
    precision_at_10: Unit
    recall_at_50: Unit
    # Reciprocal rank of the first relevant paper in the full ranking of this one topic.
    # Average it over topics.
    mrr: Unit


class AblationRow(Record):
    name: str
    metrics: RankingMetrics
    # Tau-b and midrank rho of the scores against the baseline's. None if either ties all papers.
    kendall_tau: Correlation | None
    spearman_rho: Correlation | None
    recent_share_at_10: Unit
    top_10: tuple[CorpusId, ...]


class AblationReport(Record):
    baseline: str
    reference_year: int
    recent_years: PositiveInt
    papers: NonNegativeInt
    judged: PositiveInt
    # Papers graded min_relevant or higher.
    relevant: PositiveInt
    min_relevant: PositiveInt
    rows: tuple[AblationRow, ...]


def default_ablations(preset: BuiltinPresetName = "balanced") -> tuple[AblationConfig, ...]:
    """The three presets, the given one without each signal in turn, and both baselines."""
    weights = PRESETS[preset]
    return (
        *(AblationConfig(name=name, ranking=ranking) for name, ranking in PRESETS.items()),
        *(
            AblationConfig(
                name=f"{preset} without {signal}",
                ranking=ScoreWeights(**{**weights.requested(), signal: 0.0}),
            )
            for signal in SIGNALS
        ),
        AblationConfig(name="citation count only", ranking="citation_count"),
        AblationConfig(name="BM25 only", ranking="bm25_score"),
    )


def _dcg(grades: Sequence[int]) -> float:
    return sum((2**grade - 1) / math.log2(i + 2) for i, grade in enumerate(grades))


def ranking_metrics(
    ordered: Sequence[str], judgments: Mapping[str, int], *, min_relevant: int = MIN_RELEVANT
) -> RankingMetrics:
    """Score a ranking by graded nDCG, and by precision, recall and MRR of the relevant papers.

    A paper is relevant from the grade ``min_relevant``, so that tangential papers alone do not
    look like a success. With 1 the results are those of ``Validation/metrics.py``. nDCG uses every
    grade. Relevant papers missing from the ranking still count in the ideal ranking and in recall,
    and precision divides by 10 even for shorter rankings. The top 50 must be judged. MRR looks
    further down, where a paper without a judgement is not relevant.
    """
    if min_relevant not in (1, 2, 3):
        raise ValueError("min_relevant must be 1, 2 or 3")
    if len(set(ordered)) != len(ordered):
        raise ValueError("a paper is ranked twice")
    if any(type(grade) is not int or grade not in range(4) for grade in judgments.values()):
        raise ValueError("grades must be the integers 0, 1, 2 or 3")
    relevant = sum(grade >= min_relevant for grade in judgments.values())
    if not relevant:
        raise ValueError(f"at least one judged paper must have grade {min_relevant} or higher")
    if unjudged := [paper for paper in ordered[:DEPTH] if paper not in judgments]:
        raise ValueError(f"judge these ranked papers first: {', '.join(unjudged)}")

    grades = [judgments.get(paper, 0) for paper in ordered]
    ideal = sorted(judgments.values(), reverse=True)
    first = next((i for i, grade in enumerate(grades, 1) if grade >= min_relevant), None)
    return RankingMetrics(
        ndcg_at_10=_dcg(grades[:10]) / _dcg(ideal[:10]),
        ndcg_at_20=_dcg(grades[:20]) / _dcg(ideal[:20]),
        precision_at_10=sum(grade >= min_relevant for grade in grades[:10]) / 10,
        recall_at_50=sum(grade >= min_relevant for grade in grades[:DEPTH]) / relevant,
        mrr=0.0 if first is None else 1 / first,
    )


def _tied_pairs(values: Iterable[object]) -> int:
    return sum(count * (count - 1) // 2 for count in Counter(values).values())


def _centered_midranks(values: Sequence[float]) -> list[int]:
    """Twice each value's average rank, minus twice the mean rank, which keeps it an integer."""
    ordered = sorted(values)
    return [
        bisect_left(ordered, value) + bisect_right(ordered, value) - len(ordered)
        for value in values
    ]


def rank_correlation(
    scores: Mapping[str, float | None], baseline: Mapping[str, float | None]
) -> tuple[float | None, float | None]:
    """Kendall's tau-b and Spearman's rho with midranks between two scorings of the same papers.

    Papers without a score are tied below all others. Scores that differ only by rounding are
    tied as well. Both results are None if either scoring ties every paper.
    """
    if scores.keys() != baseline.keys():
        raise ValueError("both scorings must cover the same papers")

    def comparable(value: float | None) -> float:
        if value is None:
            return -math.inf
        if not math.isfinite(value):
            raise ValueError("scores must be finite")
        return round(value, 12)

    pairs = sorted((comparable(scores[paper]), comparable(baseline[paper])) for paper in scores)
    xs, ys = [x for x, _ in pairs], [y for _, y in pairs]
    total = len(pairs) * (len(pairs) - 1) // 2
    ties_x, ties_y = _tied_pairs(xs), _tied_pairs(ys)
    if total in (ties_x, ties_y):
        return None, None
    # Pairs tied in x are sorted by y, so only discordant pairs are out of order.
    seen: list[float] = []
    discordant = 0
    for y in ys:
        discordant += len(seen) - bisect_right(seen, y)
        insort(seen, y)
    difference = total - ties_x - ties_y + _tied_pairs(pairs) - 2 * discordant
    tau = difference / math.sqrt((total - ties_x) * (total - ties_y))

    ranks_x, ranks_y = _centered_midranks(xs), _centered_midranks(ys)
    covariance = math.sumprod(ranks_x, ranks_y)
    rho = covariance / math.sqrt(math.sumprod(ranks_x, ranks_x) * math.sumprod(ranks_y, ranks_y))
    return max(-1.0, min(1.0, tau)), max(-1.0, min(1.0, rho))


@dataclass(frozen=True)
class KnownReadings:
    """Replays readings, so that the graph is analysed once and not once per configuration."""

    readings: Mapping[str, SignalReading]

    def compute(
        self,
        papers: Sequence[PaperSignalInput],
        edges: Sequence[CitationEdge],
        *,
        reference_year: int,
    ) -> Mapping[str, SignalReading]:
        return self.readings


def _score(
    config: AblationConfig,
    papers: Sequence[PaperSignalInput],
    readings: Mapping[SignalName, Mapping[str, SignalReading]],
    reference_year: int,
    retraction_factor: float,
) -> dict[str, float | None]:
    if isinstance(config.ranking, ScoreWeights):
        scorer = OKScorer(
            {name: KnownReadings(found) for name, found in readings.items()},
            retraction_factor=retraction_factor,
        )
        results = scorer.score_subgraph(
            papers, (), custom_weights=config.ranking, reference_year=reference_year
        )
        return {result.corpusid: result.total if result.has_signal else None for result in results}
    if config.ranking == "citation_count":
        return {paper.corpusid: paper.citation_count for paper in papers}
    return {paper.corpusid: paper.bm25_score for paper in papers}


def _order(scores: Mapping[str, float | None]) -> list[str]:
    """Best first, with ties in numeric corpus ID order and papers without a score last."""

    def key(paper: str) -> tuple[float, int]:
        score = scores[paper]
        return (math.inf if score is None else -score, int(paper))

    return sorted(scores, key=key)


def _score_each(
    configs: Iterable[AblationConfig],
    papers: Sequence[PaperSignalInput],
    edges: Iterable[CitationEdge],
    *,
    reference_year: int,
    scorer: OKScorer | None,
    given: Collection[CorpusId],
) -> dict[str, dict[str, float | None]]:
    scorer = scorer or OKScorer()
    readings = scorer.read_signals(papers, edges, reference_year=reference_year)
    scored = {
        config.name: _score(config, papers, readings, reference_year, scorer.retraction_factor)
        for config in configs
    }
    return {
        name: {paper: score for paper, score in scores.items() if paper not in given}
        for name, scores in scored.items()
    }


def judging_pool(
    papers: Sequence[PaperSignalInput],
    edges: Iterable[CitationEdge],
    configs: Sequence[AblationConfig],
    *,
    reference_year: int,
    scorer: OKScorer | None = None,
    given: Collection[CorpusId] = (),
) -> set[CorpusId]:
    """Every paper that any configuration ranks in its top 50, which ``run_ablation`` needs."""
    scores = _score_each(
        configs, papers, edges, reference_year=reference_year, scorer=scorer, given=given
    )
    return {paper for found in scores.values() for paper in _order(found)[:DEPTH]}


def run_ablation(
    papers: Sequence[PaperSignalInput],
    edges: Iterable[CitationEdge],
    judgments: Mapping[CorpusId, int],
    configs: Sequence[AblationConfig] | None = None,
    *,
    reference_year: int,
    baseline: str | None = None,
    recent_years: int = 3,
    min_relevant: int = MIN_RELEVANT,
    scorer: OKScorer | None = None,
    given: Collection[CorpusId] = (),
) -> AblationReport:
    """Evaluate each configuration on one topic.

    Every paper that any configuration ranks in its top 50 needs a judgement; the error lists
    those that lack one. Judged papers outside the subgraph count as missed. Scores are
    correlated with the configuration named by ``baseline``, by default the first. A paper is
    recent if it appeared in the last ``recent_years`` years, counting the reference year.
    ``min_relevant`` is as in ``ranking_metrics``. ``given`` papers, such as the seeds, take part in
    the scoring but are neither ranked nor judged.
    """
    configs = default_ablations() if configs is None else configs
    names = [config.name for config in configs]
    if not names or len(set(names)) != len(names):
        raise ValueError("configurations need distinct names, and at least one is required")
    baseline = names[0] if baseline is None else baseline
    if baseline not in names:
        raise ValueError(f"no configuration is named {baseline!r}")
    if recent_years < 1:
        raise ValueError("recent_years must be positive")
    if judged := judgments.keys() & set(given):
        raise ValueError(f"these papers were given, so do not judge them: {', '.join(judged)}")

    scores = _score_each(
        configs, papers, edges, reference_year=reference_year, scorer=scorer, given=given
    )
    rankings = {name: _order(found) for name, found in scores.items()}
    pool = {paper for ranking in rankings.values() for paper in ranking[:DEPTH]}
    if unjudged := pool - judgments.keys():
        raise ValueError(f"judge these ranked papers first: {', '.join(sorted(unjudged))}")

    recent = {
        paper.corpusid
        for paper in papers
        if paper.year is not None and paper.year > reference_year - recent_years
    }
    rows: list[AblationRow] = []
    for name, ranking in rankings.items():
        tau, rho = rank_correlation(scores[name], scores[baseline])
        top = ranking[:10]
        rows.append(
            AblationRow(
                name=name,
                metrics=ranking_metrics(ranking, judgments, min_relevant=min_relevant),
                kendall_tau=tau,
                spearman_rho=rho,
                recent_share_at_10=sum(paper in recent for paper in top) / max(1, len(top)),
                top_10=tuple(top),
            )
        )
    return AblationReport(
        baseline=baseline,
        reference_year=reference_year,
        recent_years=recent_years,
        papers=len(scores[baseline]),
        judged=len(judgments),
        relevant=sum(grade >= min_relevant for grade in judgments.values()),
        min_relevant=min_relevant,
        rows=tuple(rows),
    )
