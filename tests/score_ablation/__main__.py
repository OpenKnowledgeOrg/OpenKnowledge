"""Compares OK-Score configurations on stored graphs with human grades (RQ2).

Not a test and not run in CI. Offline: each topic is a file ``<topic>.json`` with one answer of
``/v1/graph/explore``. The signals are the ones in that answer, so this ranks what people saw.

    uv run python -m tests.score_ablation pool graphs/*.json > anna.csv
    uv run python -m tests.score_ablation run graphs/*.json --grades anna.csv ben.csv final.csv

``pool`` lists what any configuration ranks in its top 50, shuffled and without scores. Assessors
see the name of the topic, so it must not hint at a ranking. Each fills in a copy: 0 irrelevant,
1 tangential, 2 useful, 3 essential. Where they disagree, a row with the assessor ``final``
decides; the script does not choose. Rows can be added for relevant papers that the graph lacks,
which then count as missed.

The seeds are not ranked, since people started from them. BM25 is left out, as a graph has none.
"""

import argparse
import csv
import random
import sys
from collections import defaultdict
from collections.abc import Iterable, Sequence
from itertools import combinations
from pathlib import Path
from statistics import fmean

from pydantic import TypeAdapter, ValidationError

from openknowledge_contracts.api import CorpusId
from openknowledge_contracts.graph import GraphExploreResponse
from services.graph.scoring import (
    RETRACTION_FACTOR,
    OKScorer,
    PaperSignalInput,
    SignalName,
    SignalProvider,
    SignalReading,
)
from services.graph.scoring.ablation import (
    MIN_RELEVANT,
    AblationConfig,
    AblationReport,
    KnownReadings,
    default_ablations,
    judging_pool,
    run_ablation,
)
from services.graph.scoring.models import SIGNALS

COLUMNS = ("topic", "corpusid", "title", "year", "url", "assessor", "grade")
FINAL = "final"
CORPUS_ID: TypeAdapter[str] = TypeAdapter(CorpusId)
type Grades = dict[str, dict[str, int]]


class Topic:
    def __init__(self, path: Path) -> None:
        self.name = path.stem.strip()
        self.graph = GraphExploreResponse.model_validate_json(path.read_bytes())
        if not (release := self.graph.provenance.releases.get("papers_slim")):
            raise SystemExit(f"{path} does not name its papers_slim release")
        self.year = int(release[:4])
        # A seed can be shown as another listing of the same paper. Neither may be graded.
        seeds = self.graph.provenance.seed_nodes
        self.seeds = {*seeds.keys(), *seeds.values()}
        self.papers = [
            PaperSignalInput(
                corpusid=node.id,
                year=node.year,
                citation_count=node.citation_count,
                retracted=node.ok_score.retraction_factor is not None,
            )
            for node in self.graph.nodes
        ]
        readings: dict[SignalName, dict[str, SignalReading]] = {
            signal: {
                node.id: SignalReading(
                    available=part.available,
                    raw=part.raw,
                    normalized=part.normalized,
                    explanation=part.explanation,
                )
                for node in self.graph.nodes
                for part in node.ok_score.breakdown
                if part.signal == signal
            }
            for signal in SIGNALS
        }
        recorded: dict[SignalName, SignalProvider] = {
            name: KnownReadings(found) for name, found in readings.items()
        }
        factors = {node.ok_score.retraction_factor for node in self.graph.nodes} - {None}
        if len(factors) > 1:
            raise SystemExit(f"{path} has more than one retraction factor")
        factor = next(iter(factors), None)
        self.scorer = OKScorer(
            recorded, retraction_factor=RETRACTION_FACTOR if factor is None else factor
        )
        self.measured = {
            name for name, found in readings.items() if any(r.available for r in found.values())
        }


def configurations(topics: Iterable[Topic]) -> tuple[list[AblationConfig], list[str]]:
    """Leave out the ablations of signals that no graph has, which would change nothing."""
    measured = {name for topic in topics for name in topic.measured}
    missing = [name for name in SIGNALS if name not in measured]
    unchanged = {f"balanced without {name}" for name in missing}
    return [
        config
        for config in default_ablations()
        if config.ranking != "bm25_score" and config.name not in unchanged
    ], missing


def write_pool(topics: Sequence[Topic]) -> None:
    configs, _ = configurations(topics)
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(COLUMNS)
    for topic in topics:
        pool = judging_pool(
            topic.papers,
            [],
            configs,
            reference_year=topic.year,
            scorer=topic.scorer,
            given=topic.seeds,
        )
        nodes = sorted((n for n in topic.graph.nodes if n.id in pool), key=lambda n: int(n.id))
        random.Random(topic.name).shuffle(nodes)
        for node in nodes:
            url = f"https://api.semanticscholar.org/CorpusID:{node.id}"
            out.writerow((topic.name, node.id, node.title or "", node.year or "", url, "", ""))


def read_grades(paths: Iterable[Path]) -> dict[str, Grades]:
    """The grade of each assessor, by topic and paper. A file's name stands for a blank one."""
    found: dict[str, Grades] = {}
    for path in paths:
        with path.open(newline="", encoding="utf-8-sig") as lines:
            rows = csv.DictReader(lines, restval="")
            if absent := {"topic", "corpusid", "assessor", "grade"} - set(rows.fieldnames or ()):
                raise SystemExit(f"{path} lacks the columns {', '.join(sorted(absent))}")
            for row in rows:
                if not (grade := row["grade"].strip()):
                    continue
                where = f"{path}:{rows.line_num}"
                if grade not in {"0", "1", "2", "3"}:
                    raise SystemExit(f"{where}: the grade is {grade!r}, not 0, 1, 2 or 3")
                try:
                    paper = CORPUS_ID.validate_python(row["corpusid"].strip())
                except ValidationError:
                    raise SystemExit(f"{where}: {row['corpusid']!r} is no corpus ID") from None
                grades = found.setdefault(row["topic"].strip(), {}).setdefault(paper, {})
                assessor = row["assessor"].strip() or path.stem
                if assessor in grades:
                    raise SystemExit(f"{where}: {assessor} graded this paper twice")
                grades[assessor] = int(grade)
    return found


def decide(topic: str, grades: Grades) -> dict[str, int]:
    """One grade per paper."""
    decided: dict[str, int] = {}
    open_papers: list[str] = []
    for paper, by_assessor in grades.items():
        if FINAL in by_assessor:
            decided[paper] = by_assessor[FINAL]
        elif len(set(by_assessor.values())) == 1:
            decided[paper] = next(iter(by_assessor.values()))
        else:
            open_papers.append(paper)
    if open_papers:
        raise SystemExit(f"{topic}: add a {FINAL} grade for {', '.join(open_papers)}")
    return decided


def agreement(grades: Iterable[Grades]) -> Iterable[str]:
    """Equal grades and Cohen's kappa with quadratic weights, per two assessors, without final."""
    pairs: defaultdict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
    for topic in grades:
        for by_assessor in topic.values():
            for a, b in combinations(sorted(by_assessor.keys() - {FINAL}), 2):
                pairs[a, b].append((by_assessor[a], by_assessor[b]))
    if not pairs:
        yield "no paper was graded by two people"
    for (a, b), both in sorted(pairs.items()):
        first, second = zip(*both, strict=True)
        expected = fmean((x - y) ** 2 for x in first for y in second)
        kappa = f"{1 - fmean((x - y) ** 2 for x, y in both) / expected:.2f}" if expected else "-"
        yield (
            f"{a} and {b}: {len(both)} papers, {fmean(x == y for x, y in both):.0%} equal, "
            f"quadratic kappa {kappa}"
        )


def table(reports: Sequence[AblationReport]) -> Iterable[str]:
    """Averages over the topics, and on how many of them nDCG@10 beats or trails the baseline."""
    yield (
        f"{'':34} nDCG@10 nDCG@20  P@10  R@50   MRR    tau recent@10  better/worse than "
        f"{reports[0].baseline}"
    )
    for rows in zip(*(report.rows for report in reports), strict=True):
        metrics = [row.metrics for row in rows]
        taus = [row.kendall_tau for row in rows if row.kendall_tau is not None]
        gains = [
            round(row.metrics.ndcg_at_10 - report.rows[0].metrics.ndcg_at_10, 9)
            for row, report in zip(rows, reports, strict=True)
        ]
        yield (
            f"{rows[0].name:34} {fmean(m.ndcg_at_10 for m in metrics):7.3f} "
            f"{fmean(m.ndcg_at_20 for m in metrics):7.3f} "
            f"{fmean(m.precision_at_10 for m in metrics):5.2f} "
            f"{fmean(m.recall_at_50 for m in metrics):5.2f} {fmean(m.mrr for m in metrics):5.2f} "
            f"{f'{fmean(taus):6.3f}' if taus else '     -'} "
            f"{fmean(row.recent_share_at_10 for row in rows):9.2f}  "
            f"{sum(g > 0 for g in gains)}/{sum(g < 0 for g in gains)}"
        )


def evaluate(topics: Sequence[Topic], paths: Iterable[Path], *, min_relevant: int) -> None:
    configs, missing = configurations(topics)
    grades = read_grades(paths)
    if unknown := grades.keys() - {topic.name for topic in topics}:
        raise SystemExit(f"no graph for the topics {', '.join(sorted(unknown))}")
    reports: list[AblationReport] = []
    for topic in topics:
        try:
            report = run_ablation(
                topic.papers,
                [],
                decide(topic.name, grades.get(topic.name, {})),
                configs,
                reference_year=topic.year,
                min_relevant=min_relevant,
                scorer=topic.scorer,
                given=topic.seeds,
            )
        except ValueError as error:
            raise SystemExit(f"{topic.name}: {error}") from None
        reports.append(report)
    print(
        f"{len(reports)} topics, {sum(r.judged for r in reports)} graded papers, "
        f"{sum(r.relevant for r in reports)} with grade {min_relevant} or higher"
    )
    print("\n".join(agreement(grades.values())))
    if missing:
        print(f"not measured in these graphs: {', '.join(missing)}")
    print("\n".join(table(reports)))


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m tests.score_ablation")
    commands = parser.add_subparsers(dest="command", required=True)
    pool, run = commands.add_parser("pool"), commands.add_parser("run")
    for command in (pool, run):
        command.add_argument("graphs", nargs="+", type=Path)
    run.add_argument("--grades", nargs="+", type=Path, required=True)
    run.add_argument("--min-relevant", type=int, choices=(1, 2, 3), default=MIN_RELEVANT)
    args = parser.parse_args(argv)
    topics = [Topic(path) for path in args.graphs]
    if len({topic.name for topic in topics}) != len(topics):
        raise SystemExit("two graphs have the same file name")
    if args.command == "pool":
        write_pool(topics)
    else:
        evaluate(topics, args.grades, min_relevant=args.min_relevant)


if __name__ == "__main__":
    main()
