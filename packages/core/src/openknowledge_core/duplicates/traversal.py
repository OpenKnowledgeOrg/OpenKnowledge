"""Breadth-first expansion on a verified membership map and its matching citation release."""

from collections.abc import Iterable
from itertools import islice
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from openknowledge_core.duplicates.ports import CitationSource, Direction, MembershipSource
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
    """Depth is the hop that admitted a node. It can exceed its shortest distance.

    nodes_truncated means a hop skipped candidates. Even a later admission
    can leave too few hops to expand that node and recover its neighbours.
    """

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
    source: CitationSource, groups: Groups | MembershipSource, request: Traversal, *, raw_limit: int
) -> Subgraph:
    """Traverse a bounded graph with validated seeds and complete group coverage.

    Pass a reader for on-demand traversal, or a map covering all reachable works.
    A seed-only map silently misses aliases. Raw reads and the membership cache
    raise ValueError on overflow, even for one highly cited seed.
    Display caps retain the lowest logical IDs first,
    with one shared neighbour budget when following both directions.
    """
    layer = request.layer
    if raw_limit < 1:
        raise ValueError("Expected a positive raw read limit")

    if isinstance(groups, Groups):
        reader, resolved = None, groups
    else:
        reader = groups
        resolved = await reader.groups(tuple(sorted(set(request.seeds))), raw_limit=raw_limit)

    def listings(nodes: Iterable[int]) -> tuple[int, ...]:
        ids: list[int] = []
        for node in nodes:
            ids.extend(resolved.members(node, layer))
            if len(ids) > raw_limit:
                raise ValueError("Listing limit exceeded during alias expansion")
        return tuple(ids)

    depths = dict.fromkeys(sorted({resolved.node(seed, layer) for seed in request.seeds}), 0)
    if len(depths) > request.max_nodes:
        raise ValueError("Too many distinct seeds for the node limit")
    # Snapshot checks detect table swaps, but the source must still prevent in-place writes.
    expected = resolved.snapshot
    if await source.snapshot() != expected:
        raise ValueError("Citation snapshot does not match the group build")
    frontier = list(depths)
    truncated = False
    for hop in range(1, request.hops + 1):
        neighbours = await source.neighbours(listings(frontier), request.direction, raw_limit + 1)
        if len(neighbours) > raw_limit:
            raise ValueError("Raw neighbour limit exceeded before grouping")
        if reader is not None:
            # Each lookup already returned every version and alias of each hit.
            unseen = tuple(
                sorted({n for n in neighbours if n not in depths and not resolved.contains(n)})
            )
            if unseen:
                extra = await reader.groups(unseen, raw_limit=raw_limit)
                if any(extra.contains(node) for node in depths):
                    raise ValueError("Membership changed for an already reached node")
                resolved = resolved.resolve_more(extra, raw_limit=raw_limit)
        candidates = {resolved.node(paper, layer) for paper in neighbours} - depths.keys()
        limit = min(request.per_hop, request.max_nodes - len(depths))
        truncated |= len(candidates) > limit
        frontier = sorted(candidates)[:limit]
        if not frontier:
            break
        depths.update(dict.fromkeys(frontier, hop))
        if reader is not None:
            # Drop unadmitted works so later hops count only admitted works plus the current hop.
            resolved = resolved.retain(depths)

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
    graph = resolved.project(citations, layer)
    return Subgraph(
        build_id=resolved.build_id,
        snapshot=expected,
        layer=layer,
        depths=depths,
        edges=tuple(islice(graph.edges.items(), request.max_edges)),
        internal=graph.internal,
        nodes_truncated=truncated,
        edges_truncated=len(graph.edges) > request.max_edges,
    )
