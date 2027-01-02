"""Search quality check against a real papers index, through the search service's own code.

Not a test and not run in CI. One query at a time, read only, with the search service's own store
credentials (read-only access to the ``papers`` alias, see ``services/README.md``):

    OPENSEARCH_URL=http://127.0.0.1:<port> OPENSEARCH_USERNAME=... OPENSEARCH_PASSWORD=... \
        uv run python -m tests.search_quality run [variant|baseline [kind ...]] > results.jsonl
    uv run python -m tests.search_quality report results.jsonl [baseline.jsonl]
    uv run python -m tests.search_quality semantic-synthetic
    uv run python -m tests.search_quality semantic-eval pools.jsonl [corpus_mean.npy mean_sha256]
    uv run python -m tests.search_quality resolve   # expected corpus IDs from DOIs and arXiv IDs
    uv run python -m tests.search_quality sample    # draw the ordinary papers again (sample.py)

Known-item queries name their papers in ``queries.json``, each by its DOI or arXiv ID; the IDs of
three papers whose records lack them were found once by exact title, year and author. Topic results
are graded in ``judgments.json`` from title and TLDR or abstract: 2 on topic, 1 partly (the topic
with another outcome, or a narrow case), 0 off topic. A result without a grade counts as 0 and is
reported as unjudged; grade it before comparing. A topic query without any grades is left out of
its row and counted there as ``ungraded``.

Each result records the ranking and variant it measured, and ``report`` prints both. Files from
before the cover bonus show ``before cover`` without their variant; they still compare, and the
difference then holds the bonus too.

Titles, identifiers and counts in ``queries.json`` come from the Semantic Scholar Academic Graph
(ODC-By 1.0).
"""

import asyncio
import contextlib
import json
import os
import secrets
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Literal, Unpack, get_args

import httpx
from pydantic import BaseModel

from openknowledge_contracts.api import Flow, SearchRequest, SearchResponse
from services.search import papers
from services.search.main import create_app
from tests.search_quality.sample import PAUSE_SECONDS, sample
from tests.search_quality.variants import VARIANTS, BuildArgs, Built

# The service's ranking that a run measured; change it with the ranking. Files from before the
# cover bonus have none and count as "before cover".
RANKING = "cover"
HERE = Path(__file__).parent
QUERIES = HERE / "queries.json"
JUDGMENTS = HERE / "judgments.json"

Kind = Literal[
    "title",
    "typo",
    "partial",
    "author_year",
    "author_word",
    "abbreviation",
    "identifier",
    "german_title",
    "topic_sorted",
    "topic_short",
    "topic_question",
    "topic_german",
    "odd",
    "overlap",
    "topic_paper",
]


class Expected(BaseModel):
    id: str
    title: str
    corpusids: list[str] = []
    # Ordinary papers were drawn at random (``sample.py``); famous ones picked by hand.
    group: Literal["famous", "ordinary"] = "famous"
    bucket: str | None = None
    citations: int | None = None
    year: int | None = None
    field: str | None = None
    half: Literal["a", "b"] | None = None


Sort = Literal["relevance", "year_desc", "citations_desc"]


class Query(BaseModel):
    q: str
    kind: Kind
    sort: Sort = "relevance"
    flow: Flow = "paper"
    expect: list[str] = []
    status: int = 200


class QuerySet(BaseModel):
    papers: dict[str, Expected]
    queries: list[Query]


class Result(BaseModel):
    q: str
    kind: Kind
    sort: Sort = "relevance"
    status: int
    ms: float
    store_ms: list[float]
    took_ms: list[int]
    interpretation: str | None = None
    total: int | None = None
    ids: list[str] = []
    titles: list[str | None] = []
    # For judging: the TLDR, else the abstract, shortened.
    texts: list[str | None] = []
    years: list[int | None] = []
    citations: list[int | None] = []
    rank: int | None = None
    ranking: str = "before cover"
    variant: str | None = None


def _load() -> QuerySet:
    return QuerySet.model_validate_json(QUERIES.read_text())


async def _search(variant: str | None, items: list[Query]) -> list[Result]:
    calls: list[tuple[float, int]] = []
    fetch = papers.fetch

    async def timed(request: httpx.Request, **kwargs: Any) -> bytes:  # noqa: ANN401
        start = time.perf_counter()
        took = -1  # No answer, or one without a time: the service decides what it means.
        try:
            payload = await fetch(request, **kwargs)
            with contextlib.suppress(ValueError, TypeError, KeyError):
                took = int(json.loads(payload)["took"])
            return payload
        finally:
            calls.append(((time.perf_counter() - start) * 1000, took))

    papers.fetch = timed
    if variant:
        build = papers.build_query
        change = VARIANTS[variant]

        def changed(request: SearchRequest, **args: Unpack[BuildArgs]) -> Built:
            return change(request, build(request, **args), args)

        papers.build_query = changed
    os.environ["OK_SEARCH_TOKEN"] = token = secrets.token_urlsafe()
    results: list[Result] = []
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(create_app()),
        base_url="http://search",
        headers={"Authorization": f"Bearer {token}"},
        timeout=30,
    ) as client:
        for item in items:
            calls.clear()
            start = time.perf_counter()
            reply = await client.post(
                "/v1/papers", json={"q": item.q, "flow": item.flow, "sort": item.sort}
            )
            ms = (time.perf_counter() - start) * 1000
            result = Result(
                q=item.q,
                kind=item.kind,
                sort=item.sort,
                status=reply.status_code,
                ms=ms,
                store_ms=[c[0] for c in calls],
                took_ms=[c[1] for c in calls],
            )
            if reply.status_code == 200:
                page = SearchResponse.model_validate_json(reply.content)
                result.interpretation = page.meta.interpretation
                result.total = page.meta.total
                result.ids = [p.id for p in page.data]
                result.titles = [p.title for p in page.data]
                result.texts = [(p.tldr or p.abstract or "")[:300] or None for p in page.data]
                result.years = [p.year for p in page.data]
                result.citations = [p.citation_count for p in page.data]
            results.append(result)
            print(
                f"{item.kind:15} {reply.status_code} {ms:7.0f} ms  {item.q[:60]}", file=sys.stderr
            )
            await asyncio.sleep(PAUSE_SECONDS)
    return results


def _rank(result: Result, wanted: set[str]) -> int | None:
    return next((i + 1 for i, id in enumerate(result.ids) if id in wanted), None)


def run(variant: str | None, kinds: list[str]) -> None:
    if variant is not None and variant not in VARIANTS:
        sys.exit(f"unknown variant {variant!r}; known: {', '.join(VARIANTS)}")
    if unknown := set(kinds) - set(get_args(Kind)):
        sys.exit(f"unknown kinds {sorted(unknown)}; known: {', '.join(get_args(Kind))}")
    queries = _load()
    items = [q for q in queries.queries if not kinds or q.kind in kinds]
    for result, item in zip(asyncio.run(_search(variant, items)), items, strict=True):
        wanted = {c for key in item.expect for c in queries.papers[key].corpusids}
        result.rank = _rank(result, wanted) if wanted else None
        result.ranking, result.variant = RANKING + " + sorted coverage", variant
        print(result.model_dump_json())


def resolve() -> None:
    queries = _load()
    keys = [k for k, p in queries.papers.items() if p.group == "famous"]
    found = asyncio.run(
        _search(None, [Query(q=queries.papers[k].id, kind="identifier") for k in keys])
    )
    for key, result in zip(keys, found, strict=True):
        paper = queries.papers[key]
        # Some records lack the identifier; their IDs were found once by title, year and author.
        paper.corpusids = result.ids or paper.corpusids
        print(key, result.ids, result.titles[:1], "| expected:", paper.title, file=sys.stderr)
    QUERIES.write_text(queries.model_dump_json(indent=1, exclude_defaults=True) + "\n")


def _percentile(values: list[float], share: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(share * (len(ordered) - 1)))]


def _store(result: Result) -> float:
    """Time inside the store, without the network to it; the whole time if a search has none."""
    known = result.took_ms and all(t >= 0 for t in result.took_ms)
    return sum(result.took_ms) if known else result.ms


type Key = tuple[str, str, str]


def _key(item: Query | Result) -> Key:
    return item.q, item.kind, item.sort


def _labels(item: Query, papers: dict[str, Expected]) -> list[str]:
    """The report rows a query counts in: its kind, split into famous and ordinary papers."""
    if not item.expect:
        return [item.kind]
    paper = papers[item.expect[0]]
    if paper.group == "famous":
        return [item.kind, "famous, all"]
    if paper.half is None:
        return [f"{item.kind}, ordinary"]
    return [f"{item.kind}, ordinary", "ordinary, all", f"ordinary, half {paper.half}"]


def _summary(
    results: list[Result], judged: dict[str, dict[str, int]], before: dict[Key, Result]
) -> dict[str, dict[str, Any]]:
    data = _load()
    queries = {_key(q): q for q in data.queries}
    rows: dict[str, list[Result]] = {}
    for r in results:
        for label in _labels(queries[_key(r)], data.papers):
            rows.setdefault(label, []).append(r)
    table: dict[str, dict[str, Any]] = {}
    for label, group in rows.items():
        row: dict[str, Any] = {
            "n": len(group),
            "ok": sum(r.status == queries[_key(r)].status for r in group),
            "store_p50": statistics.median(_store(r) for r in group),
            "store_p95": _percentile([_store(r) for r in group], 0.95),
        }
        known = [r for r in group if queries[_key(r)].expect]
        if known:
            row["hit@1"] = sum(r.rank == 1 for r in known) / len(known)
            row["hit@10"] = sum(r.rank is not None for r in known) / len(known)
            row["mrr@10"] = sum(1 / r.rank for r in known if r.rank) / len(known)
        if known and before:
            # Lower than in the baseline: how many, how many left the first 10, the median drop
            # of those still in it.
            pairs = [(before[_key(r)].rank or 11, r.rank or 11) for r in known]
            down = [(b, a) for b, a in pairs if a > b]
            row["down"] = len(down)
            row["out"] = sum(a == 11 for _, a in down)
            row["up"] = sum(a < b for b, a in pairs)
            kept = [a - b for b, a in down if a <= 10]
            row["drop"] = statistics.median(kept) if kept else 0
        topics = [r for r in group if r.kind.startswith("topic")]
        topic = [r for r in topics if r.q in judged]
        if len(topic) < len(topics):
            row["ungraded"] = len(topics) - len(topic)
        if topic:
            grades = [[judged[r.q].get(id, 0) for id in r.ids[:10]] for r in topic]
            row["judged"] = len(topic)
            row["p@10"] = statistics.mean(sum(g > 0 for g in gs) / 10 for gs in grades)
            row["grade@10"] = statistics.mean(sum(gs) / 10 for gs in grades)
            row["unjudged"] = sum(id not in judged[r.q] for r in topic for id in r.ids[:10])
            years = [y for r in topic for y in r.years[:10] if y]
            cited = [c for r in topic for c in r.citations[:10] if c is not None]
            row["year_med"] = statistics.median(years) if years else 0
            row["cited_med"] = statistics.median(cited) if cited else 0
            row["cited_10k"] = sum(c >= 10_000 for c in cited)
        table[label] = row
    return table


def _read(path: str) -> list[Result]:
    results = [Result.model_validate_json(line) for line in Path(path).read_text().splitlines()]
    if len({_key(r) for r in results}) < len(results):
        sys.exit(f"{path} holds a query more than once; report one run per file")
    if len({(r.ranking, r.variant) for r in results}) > 1:
        sys.exit(f"{path} mixes runs of different rankings or variants; report one run per file")
    return results


def _measured(results: list[Result]) -> str:
    ranking, variant = results[0].ranking, results[0].variant
    return f"{ranking} + {variant}" if variant else ranking


def report(path: str, baseline: str | None) -> None:
    judged: dict[str, dict[str, int]] = json.loads(JUDGMENTS.read_text())
    results = _read(path)
    known = {_key(q) for q in _load().queries}
    # After a new sample, older runs hold queries that queries.json no longer has.
    gone = sum(_key(r) not in known for r in results)
    results = [r for r in results if _key(r) in known]
    if gone:
        print(f"left out: {gone} queries that queries.json no longer has")
    if not results:
        print("no query of this run is in queries.json; nothing to report")
        return
    old = {_key(r): r for r in _read(baseline)} if baseline else {}
    print(f"run: {_measured(results)}")
    if baseline and old:
        # A baseline from an older ranking still compares, but the difference holds that change.
        print(f"baseline: {_measured(list(old.values()))}")
    if baseline:
        # Compare only what both runs searched, for example a run on a few kinds.
        keys = {_key(r) for r in results}
        only_new = sum(k not in old for k in keys)
        only_old = sum(k not in keys for k in old)
        results = [r for r in results if _key(r) in old]
        if only_new or only_old:
            print(
                f"left out: {only_new} queries that only this run has, "
                f"{only_old} that only the baseline has"
            )
        if not results:
            print("no query is in both runs; nothing to compare")
            return
    now = _summary(results, judged, old)
    shown = [r for r in old.values() if _key(r) in {_key(x) for x in results}]
    before = _summary(shown, judged, {}) if baseline else {}
    every = [r.ms for r in results]
    store = [_store(r) for r in results]
    print(
        f"all: n={len(results)} p50={statistics.median(every):.0f} ms "
        f"p95={_percentile(every, 0.95):.0f} ms, in the store "
        f"p50={statistics.median(store):.0f} ms p95={_percentile(store, 0.95):.0f} ms"
    )
    for label, row in sorted(now.items(), key=lambda item: ("all" in item[0], item[0])):
        cells: list[str] = []
        for name, value in row.items():
            text = f"{value:.2f}" if isinstance(value, float) and value < 10 else f"{value:.0f}"
            if label in before and name in before[label] and name != "n":
                text += f" ({value - before[label][name]:+.2f})"
            cells.append(f"{name}={text}")
        print(f"{label:22} " + " ".join(cells))
    queries = {_key(q): q for q in _load().queries}
    misses = [r for r in results if queries[_key(r)].expect and r.rank != 1]
    misses.sort(key=lambda r: (r.rank or 99, r.kind))
    print("\nknown items not first:")
    for r in reversed(misses):
        top = (r.titles or [None])[0] or ""
        print(f"  {r.rank or '-':>2} {r.kind:12} {r.q[:50]!r:54} top: {top[:50]}")
    if baseline:
        print("\nknown items ranked lower than in the baseline:")
        for r in results:
            b = old[_key(r)].rank
            if queries[_key(r)].expect and (r.rank or 99) > (b or 99):
                print(f"  {b or '-'} -> {r.rank or '-'} {r.kind:12} {r.q[:50]!r}")
    failed = [r for r in results if r.status != queries[_key(r)].status]
    for r in failed:
        print(f"  status {r.status} (expected {queries[_key(r)].status}): {r.q[:60]!r}")


def main() -> None:
    match sys.argv[1:]:
        case ["run"]:
            run(None, [])
        case ["run", variant, *kinds]:
            run(None if variant == "baseline" else variant, kinds)
        case ["resolve"]:
            resolve()
        case ["sample"]:
            drawn = QuerySet.model_validate(sample(json.loads(QUERIES.read_text())))
            QUERIES.write_text(drawn.model_dump_json(indent=1, exclude_defaults=True) + "\n")
        case ["report", path]:
            report(path, None)
        case ["report", path, baseline]:
            report(path, baseline)
        case ["semantic-synthetic"]:
            from tests.search_quality.semantic import run_synthetic_cli

            print(run_synthetic_cli())
        case ["semantic-eval", path]:
            from tests.search_quality.semantic import run_eval_cli

            print(run_eval_cli(Path(path), JUDGMENTS))
        case ["semantic-eval", path, mean_path, mean_sha256]:
            from tests.search_quality.semantic import run_eval_cli

            print(run_eval_cli(Path(path), JUDGMENTS, Path(mean_path), mean_sha256))
        case _:
            sys.exit(__doc__)


if __name__ == "__main__":
    main()
