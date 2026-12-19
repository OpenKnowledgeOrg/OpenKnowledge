"""Breadth-first expansion on a verified membership map and its matching citation release."""

from collections.abc import Iterable
from itertools import islice
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from openknowledge_core.duplicates.ports import CitationSource, Direction
from openknowledge_core.duplicates.projection import Arc, Citation, CitationSnapshot, Groups, Layer

type PaperId = Annotated[int, Field(strict=True, ge=0, lt=2**64)]


class Traversal(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    seeds: tuple[PaperId, ...] = Field(min_length=1, max_length=20_000)
    layer: Layer
    direction: Direction = "out"
    hops: int = Field(default=3, ge=1, le=5)
    per_hop: int = Field(default=5_000, ge=1, le=10_000)
    max_nodes: int = Field(default=10_000, ge=1, le=20_000)
    max_edges: int = Field(default=50_000, ge=1, le=200_000)


class Subgraph(BaseModel):
    build_id: int
    snapshot: CitationSnapshot
    layer: Layer
    depths: dict[int, int]
    # Store arcs as rows. Tuple keys in a mapping cannot round-trip through JSON.
    edges: tuple[tuple[Arc, tuple[Citation, ...]], ...]
    internal: dict[int, tuple[Citation, ...]]
    nodes_truncated: bool
    edges_truncated: bool


async def traverse(
    source: CitationSource, groups: Groups, request: Traversal, *, raw_limit: int
) -> Subgraph:
    """Traverse a bounded graph with validated seeds and complete group coverage.

    The caller must supply memberships for all reachable works. A missing work
    looks like unrelated listings. Caps retain the lowest logical IDs first,
    with one shared neighbour budget when following both directions.
    """
    layer = request.layer
    if raw_limit < 1:
        raise ValueError("Expected a positive raw read limit")

    def listings(nodes: Iterable[int]) -> tuple[int, ...]:
        ids: list[int] = []
        for node in nodes:
            ids.extend(groups.members(node, layer))
            if len(ids) > raw_limit:
                raise ValueError("Listing limit exceeded during alias expansion")
        return tuple(ids)

    depths = dict.fromkeys(sorted({groups.node(seed, layer) for seed in request.seeds}), 0)
    if len(depths) > request.max_nodes:
        raise ValueError("Too many distinct seeds for the node limit")
    # Snapshot checks detect table swaps, but the source must still prevent in-place writes.
    expected = groups.snapshot
    if await source.snapshot() != expected:
        raise ValueError("Citation snapshot does not match the group build")
    frontier = list(depths)
    truncated = False
    for hop in range(1, request.hops + 1):
        neighbours = await source.neighbours(listings(frontier), request.direction, raw_limit + 1)
        if len(neighbours) > raw_limit:
            raise ValueError("Raw neighbour limit exceeded before grouping")
        candidates = {groups.node(paper, layer) for paper in neighbours} - depths.keys()
        limit = min(request.per_hop, request.max_nodes - len(depths))
        truncated |= len(candidates) > limit
        frontier = sorted(candidates)[:limit]
        if not frontier:
            break
        depths.update(dict.fromkeys(frontier, hop))

    selected = listings(depths)
    citations = await source.induced(selected, raw_limit + 1)
    if len(citations) > raw_limit:
        raise ValueError("Raw citation limit exceeded before grouping")
    allowed = set(selected)
    for row in citations:
        if row.citationid <= 0:
            raise ValueError("Rebuild the citation table with original citation IDs")
        if row.citing not in allowed or row.cited not in allowed:
            raise ValueError("Citation outside the selected listings")
    if await source.snapshot() != expected:
        raise ValueError("Citation snapshot changed during traversal")
    graph = groups.project(citations, layer)
    return Subgraph(
        build_id=groups.build_id,
        snapshot=expected,
        layer=layer,
        depths=depths,
        edges=tuple(islice(graph.edges.items(), request.max_edges)),
        internal=graph.internal,
        nodes_truncated=truncated,
        edges_truncated=len(graph.edges) > request.max_edges,
    )
