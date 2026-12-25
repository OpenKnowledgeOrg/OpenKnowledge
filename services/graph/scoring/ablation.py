"""Compares OK-Score configurations and baselines against graded relevance judgements (RQ2)."""

import math
from bisect import bisect_right, insort
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import Field, FiniteFloat, NonNegativeInt, PositiveInt

from openknowledge_contracts.api import CorpusId
from services.graph.scoring.models import (
    PRESETS,
    SIGNALS,
    CitationEdge,
    PaperSignalInput,
    PresetName,
    Record,
    ScoreWeights,
    SignalName,
    Unit,
)
from services.graph.scoring.scorer import OKScorer
from services.graph.scoring.signals import NullSignalProvider, SignalReading

# The deepest metric. Every paper ranked this high needs a judgement.
DEPTH = 50
Baseline = Literal["citation_count", "bm25_score"]
Correlation = Annotated[FiniteFloat, Field(ge=-1, le=1)]


class AblationConfig(Record):
    """One ranking to evaluate: OK-Score weights, or a plain sort by one input field.

    A signal with weight zero is switched off, so papers left without any signal rank last
    instead of falling back to a signal the configuration excludes.
    """

    name: Annotated[str, Field(min_length=1)]
    ranking: ScoreWeights | Baseline


class RankingMetrics(Record):
    ndcg_at_10: Unit
    ndcg_at_20: Unit
    precision_at_10: Unit
    recall_at_50: Unit
    # Reciprocal rank of the first relevant paper for this one topic. Average it over topics.
    mrr: Unit


class AblationRow(Record):
    name: str
    metrics: RankingMetrics
    # Agreement of the full ranking with the baseline's. None with fewer than two papers.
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
    relevant: PositiveInt
    rows: tuple[AblationRow, ...]


def default_ablations(preset: PresetName = "balanced") -> tuple[AblationConfig, ...]:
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


def ranking_metrics(ordered: Sequence[str], judgments: Mapping[str, int]) -> RankingMetrics:
    """Score a ranking as ``Validation/metrics.py`` does.

    Any positive grade is relevant. Relevant papers missing from the ranking still count in the
    ideal ranking and in recall, and precision divides by 10 even for shorter rankings.
    """
    if len(set(ordered)) != len(ordered):
        raise ValueError("a paper is ranked twice")
    if any(grade not in range(4) for grade in judgments.values()):
        raise ValueError("grades must be 0, 1, 2 or 3")
    relevant = sum(grade > 0 for grade in judgments.values())
    if not relevant:
        raise ValueError("at least one judged paper must be relevant")
    if unjudged := [paper for paper in ordered if paper not in judgments]:
        raise ValueError(f"judge these ranked papers first: {', '.join(unjudged)}")

    grades = [judgments[paper] for paper in ordered]
    ideal = sorted(judgments.values(), reverse=True)
    first = next((i for i, grade in enumerate(grades, 1) if grade > 0), None)
    return RankingMetrics(
        ndcg_at_10=_dcg(grades[:10]) / _dcg(ideal[:10]),
        ndcg_at_20=_dcg(grades[:20]) / _dcg(ideal[:20]),
        precision_at_10=sum(grade > 0 for grade in grades[:10]) / 10,
        recall_at_50=sum(grade > 0 for grade in grades[:50]) / relevant,
        mrr=0.0 if first is None else 1 / first,
    )


def rank_correlation(
    ordered: Sequence[str], baseline: Sequence[str]
) -> tuple[float | None, float | None]:
    """Kendall's tau and Spearman's rho between two orders of the same papers.

    Both orders are strict, since ties were already broken by corpus ID.
    """
    position = {paper: i for i, paper in enumerate(baseline)}
    if len(position) != len(baseline) or len(ordered) != len(baseline):
        raise ValueError("both rankings must order the same papers")
    if position.keys() != set(ordered):
        raise ValueError("both rankings must order the same papers")
    n = len(ordered)
    if n < 2:
        return None, None
    places = [position[paper] for paper in ordered]
    seen: list[int] = []
    discordant = 0
    for place in places:
        discordant += len(seen) - bisect_right(seen, place)
        insort(seen, place)
    squares = sum((i - place) ** 2 for i, place in enumerate(places))
    return 1 - 4 * discordant / (n * (n - 1)), 1 - 6 * squares / (n * (n * n - 1))


@dataclass(frozen=True)
class _KnownReadings:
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


def _rank(
    config: AblationConfig,
    papers: Sequence[PaperSignalInput],
    readings: Mapping[SignalName, Mapping[str, SignalReading]],
    reference_year: int,
) -> list[str]:
    if isinstance(config.ranking, ScoreWeights):
        scorer = OKScorer(
            {
                name: _KnownReadings(readings[name]) if weight > 0 else NullSignalProvider()
                for name, weight in config.ranking.requested().items()
            }
        )
        results = scorer.score_subgraph(
            papers, (), custom_weights=config.ranking, reference_year=reference_year
        )
        return [result.corpusid for result in results]
    values = {
        paper.corpusid: paper.citation_count
        if config.ranking == "citation_count"
        else paper.bm25_score
        for paper in papers
    }

    def key(paper: str) -> tuple[float, str]:
        value = values[paper]
        return (math.inf if value is None else -value, paper)

    return sorted(values, key=key)


def run_ablation(
    papers: Sequence[PaperSignalInput],
    edges: Iterable[CitationEdge],
    judgments: Mapping[CorpusId, int],
    configs: Sequence[AblationConfig] | None = None,
    *,
    reference_year: int,
    baseline: str | None = None,
    recent_years: int = 3,
    scorer: OKScorer | None = None,
) -> AblationReport:
    """Evaluate each configuration on one topic.

    Every paper that any configuration ranks in its top 50 needs a judgement; the error lists
    those that lack one. Judged papers outside the subgraph count as missed. Rankings are
    correlated with the configuration named by ``baseline``, by default the first. A paper is
    recent if it appeared in the last ``recent_years`` years, counting the reference year.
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

    readings = (scorer or OKScorer()).read_signals(papers, edges, reference_year=reference_year)
    rankings = {config.name: _rank(config, papers, readings, reference_year) for config in configs}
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
        tau, rho = rank_correlation(ranking, rankings[baseline])
        top = ranking[:10]
        rows.append(
            AblationRow(
                name=name,
                metrics=ranking_metrics(ranking[:DEPTH], judgments),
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
        papers=len(papers),
        judged=len(judgments),
        relevant=sum(grade > 0 for grade in judgments.values()),
        rows=tuple(rows),
    )


def format_markdown(report: AblationReport) -> str:
    """Render the report as a Markdown table, one row per configuration."""

    def number(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.3f}"

    header = (
        "Configuration",
        "nDCG@10",
        "nDCG@20",
        "P@10",
        "R@50",
        "MRR",
        "Kendall τ",
        "Spearman ρ",
        "Recent@10",
    )
    lines = [f"| {' | '.join(header)} |", f"|---|{'---:|' * (len(header) - 1)}"]
    for row in report.rows:
        name = row.name.replace("|", "\\|")
        metrics = row.metrics
        cells = (
            f"{name} (baseline)" if row.name == report.baseline else name,
            number(metrics.ndcg_at_10),
            number(metrics.ndcg_at_20),
            number(metrics.precision_at_10),
            number(metrics.recall_at_50),
            number(metrics.mrr),
            number(row.kendall_tau),
            number(row.spearman_rho),
            number(row.recent_share_at_10),
        )
        lines.append(f"| {' | '.join(cells)} |")
    lines.append("")
    lines.append(
        f"{report.papers} papers, {report.relevant} relevant of {report.judged} judged. "
        f"τ and ρ compare with {report.baseline}. Recent means published since "
        f"{report.reference_year - report.recent_years + 1}."
    )
    return "\n".join(lines) + "\n"
