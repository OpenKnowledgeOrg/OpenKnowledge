"""The offline OK-Score comparison, from a stored graph to the printed table."""

import csv
from pathlib import Path

import pytest

from openknowledge_contracts.graph import GraphExploreRequest
from services.graph.explore import GraphExplorePipeline, OKScorerAdapter
from tests.score_ablation.__main__ import COLUMNS, main
from tests.test_graph_explore_route import FakeLoader


async def test_grades_of_a_stored_graph_become_a_table(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pipeline = GraphExplorePipeline(FakeLoader(), scorer=OKScorerAdapter())
    graph = tmp_path / "proteins.json"
    response = await pipeline.run(GraphExploreRequest(seeds=("1", "5")))
    graph.write_text(response.model_dump_json())
    main(["pool", str(graph)])
    rows = list(csv.DictReader(capsys.readouterr().out.splitlines()))
    # Every paper but the seeds, without a hint at any ranking.
    assert {row["corpusid"] for row in rows} == {"2", "3", "4", "6", "7", "8"}
    assert tuple(rows[0]) == COLUMNS

    def grade(name: str, grades: dict[str, int]) -> str:
        path = tmp_path / f"{name}.csv"
        with path.open("w", newline="") as out:
            writer = csv.DictWriter(out, COLUMNS)
            writer.writeheader()
            writer.writerows(
                {"topic": "proteins", "corpusid": paper, "grade": grade}
                for paper, grade in grades.items()
            )
        return str(path)

    # Paper 8 has the most citations. The graph lacks paper 99.
    anna = grade("anna", {"2": 1, "3": 0, "4": 1, "6": 1, "7": 0, "8": 2, "99": 3})
    ben = grade("ben", {"2": 1, "3": 0, "4": 1, "6": 1, "7": 0, "8": 1, "99": 3})
    with pytest.raises(SystemExit, match="proteins: add a final grade for 8$"):
        main(["run", str(graph), "--grades", anna, ben])
    main(["run", str(graph), "--grades", anna, ben, grade("final", {"8": 2})])
    out = capsys.readouterr().out
    assert "1 topics, 7 graded papers, 2 with grade 2 or higher" in out
    # Cohen's kappa is 1 - (1 / 7) / (13 / 7).
    assert "anna and ben: 7 papers, 86% equal, quadratic kappa 0.92" in out
    assert "not measured in these graphs: relevance, archetype_boost" in out
    assert "without relevance" not in out and "BM25" not in out
    cited = next(line for line in out.splitlines() if line.startswith("citation count only"))
    # Precision, recall and MRR: one of the two relevant papers, in first place.
    assert cited.split()[5:8] == ["0.10", "0.50", "1.00"]

    with pytest.raises(SystemExit, match="judge these ranked papers first: 2, 3"):
        main(["run", str(graph), "--grades", grade("carl", {"8": 2})])
    for paper, problem in (
        ("1", "proteins: these papers were given, so do not judge them: 1"),
        ("x", "'x' is no corpus ID"),
    ):
        with pytest.raises(SystemExit, match=problem):
            main(["run", str(graph), "--grades", grade("dora", {paper: 2})])
