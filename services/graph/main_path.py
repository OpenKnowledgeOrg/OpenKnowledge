"""DevTool's forward search path count (SPC) with exact ties on a frozen raw graph."""

import sys
from hashlib import sha256
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from openknowledge_contracts.api import CorpusId
from openknowledge_contracts.datasets import ReleaseId

Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
MAX_PAPERS = 4096


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, hide_input_in_errors=True)


class Version(_Frozen):
    release: ReleaseId
    manifest_sha256: Digest
    layer: Literal["raw"]
    algorithm: Literal["spc-forward-v1"]


class Citation(_Frozen):
    citation_id: Annotated[int, Field(gt=0, lt=2**64)]
    citing: CorpusId
    cited: CorpusId


class GraphInput(_Frozen):
    version: Version
    seeds: tuple[CorpusId, ...] = Field(min_length=1, max_length=MAX_PAPERS)
    citations: tuple[Citation, ...] = Field(max_length=20_000)

    @model_validator(mode="after")
    def validate_graph(self) -> Self:
        papers = set(self.seeds)
        if len(papers) != len(self.seeds):
            raise ValueError("duplicate seed")
        ids: set[int] = set()
        for edge in self.citations:
            if edge.citation_id in ids:
                raise ValueError("duplicate citation ID")
            ids.add(edge.citation_id)
            papers.update((edge.citing, edge.cited))
            if len(papers) > MAX_PAPERS:
                raise ValueError("too many papers")
        return self

    def fingerprint(self) -> str:
        """Pin the entire ordered input at submission, including settings and original edges."""
        return sha256(self.model_dump_json().encode()).hexdigest()


class MainPath(_Frozen):
    version: Version
    # Non-empty paths in the condensed graph. Decimal text preserves arbitrary precision.
    total_paths: Annotated[str, Field(pattern=r"^[0-9]+$")]
    components: tuple[tuple[CorpusId, ...], ...]
    citations: tuple[Citation, ...]


def _components(graph: GraphInput) -> tuple[tuple[str, ...], ...]:
    """Iterative Kosaraju in knowledge-flow order (cited to citing), including isolated seeds."""
    out: dict[str, set[str]] = {paper: set() for paper in graph.seeds}
    back: dict[str, set[str]] = {}
    for edge in graph.citations:
        out.setdefault(edge.cited, set()).add(edge.citing)
        out.setdefault(edge.citing, set())
        back.setdefault(edge.citing, set()).add(edge.cited)

    seen: set[str] = set()
    finished: list[str] = []
    for root in sorted(out):
        stack = [(root, False)]
        while stack:
            paper, exiting = stack.pop()
            if exiting:
                finished.append(paper)
            elif paper not in seen:
                seen.add(paper)
                stack.append((paper, True))
                stack.extend((child, False) for child in sorted(out[paper]))

    groups: list[tuple[str, ...]] = []
    for root in reversed(finished):
        if root not in seen:
            continue
        pending = [root]
        members: list[str] = []
        while pending:
            paper = pending.pop()
            if paper in seen:
                seen.remove(paper)
                members.append(paper)
                pending.extend(back.get(paper, ()))
        groups.append(tuple(sorted(members)))
    return tuple(groups)


def main_path(graph: GraphInput) -> MainPath:
    groups = _components(graph)
    group = {paper: i for i, members in enumerate(groups) for paper in members}
    successors: list[set[int]] = [set() for _ in groups]
    sources = set(range(len(groups)))
    for edge in graph.citations:
        u, v = group[edge.cited], group[edge.citing]
        if u != v:
            successors[u].add(v)
            sources.discard(v)

    # SPC(u,v) = paths to u * paths from v. Sources have one prefix each, and
    # at every later choice all candidates share u, so only suffix counts matter.
    suffix = [1] * len(groups)
    for u in reversed(range(len(groups))):
        if successors[u]:
            suffix[u] = sum(suffix[v] for v in successors[u])
    total = sum(suffix[u] for u in sources if successors[u])
    first = max((suffix[v] for u in sources for v in successors[u]), default=0)
    selected: set[int] = set()
    links: set[tuple[int, int]] = set()
    for u, targets in enumerate(successors):
        if not targets or (u not in sources and u not in selected):
            continue
        best = first if u in sources else max(suffix[v] for v in targets)
        for v in targets:
            if suffix[v] == best:
                selected.update((u, v))
                links.add((u, v))

    def included(edge: Citation) -> bool:
        u, v = group[edge.cited], group[edge.citing]
        return (u, v) in links or (u == v and u in selected and edge.cited != edge.citing)

    return MainPath(
        version=graph.version,
        total_paths=str(total),
        components=tuple(groups[i] for i in sorted(selected)),
        citations=tuple(sorted(filter(included, graph.citations), key=lambda e: e.citation_id)),
    )


def serve() -> None:
    """Child process entry point: one graph as JSON on stdin, its main path as JSON on stdout."""
    graph = GraphInput.model_validate_json(sys.stdin.buffer.read())
    sys.stdout.buffer.write(main_path(graph).model_dump_json().encode())
