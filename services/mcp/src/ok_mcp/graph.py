"""Small public projections of the citation graph, cached as bounded, immutable bytes."""

import json
import secrets
from collections import OrderedDict, defaultdict
from hashlib import sha256
from time import monotonic

from fastmcp.exceptions import ToolError
from fastmcp.server.auth import AccessToken
from fastmcp.tools import ToolResult
from pydantic import BaseModel

from ok_mcp.models import fit
from openknowledge_contracts.graph import GraphExploreRequest, GraphExploreResponse

_CACHE_BYTES = 32 * 1024 * 1024
_TTL = 600


def _scope(token: AccessToken) -> bytes:
    identity = (token.subject, token.client_id, token.claims.get("sid"), sorted(token.scopes))
    return sha256(json.dumps(identity).encode()).digest()


class GraphCache:
    def __init__(self) -> None:
        self.entries: OrderedDict[tuple[bytes, str], tuple[float, bytes]] = OrderedDict()

    def put(self, token: AccessToken, handle: str, data: bytes) -> None:
        if len(data) > _CACHE_BYTES:
            raise ToolError("response_too_large: reduce max_nodes.")
        now = monotonic()
        for key, (expires, _) in list(self.entries.items()):
            if expires <= now:
                del self.entries[key]
        size = len(data) + sum(len(payload) for _, payload in self.entries.values())
        while len(self.entries) >= 64 or size > _CACHE_BYTES:
            _, (_, removed) = self.entries.popitem(last=False)
            size -= len(removed)
        self.entries[_scope(token), handle] = (now + _TTL, data)

    def get(self, token: AccessToken, handle: str) -> bytes:
        key = (_scope(token), handle)
        entry = self.entries.get(key)
        if entry is None or entry[0] <= monotonic():
            self.entries.pop(key, None)
            raise ToolError("invalid_handle: run explore_graph again in this session.")
        self.entries.move_to_end(key)
        return entry[1]


class Brief(BaseModel):
    cluster_id: int
    parent_id: int | None
    size: int
    label: str


class Topic(Brief):
    keyphrases: list[str]
    top_papers: dict[str, float]
    bridges: dict[str, int]


class Layer(BaseModel):
    depth: int
    total_clusters: int
    clusters: list[Topic | Brief]


class Overview(BaseModel):
    graph_handle: str
    clustering_engine: str
    releases: dict[str, str | None]
    seed_nodes: dict[str, str]
    nodes: int
    edges: int
    nodes_truncated: bool
    edges_truncated: bool
    layers: list[Layer]
    compact: bool = False


class Member(BaseModel):
    id: str
    title: str | None
    year: int | None
    ok_score: float
    cluster_path: tuple[int, ...]
    cites: list[str]
    references_in_graph: int


class Snapshot(BaseModel):
    papers: list[Member]
    layers: list[list[Topic]]


class ClusterPage(BaseModel):
    depth: int
    cluster: Topic
    child_count: int
    child_ids: list[int]
    papers: list[Member]
    offset: int
    next_offset: int | None
    has_next: bool


def _short(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def prepare(
    request: GraphExploreRequest, graph: GraphExploreResponse, cap: int
) -> tuple[str, bytes, ToolResult]:
    p = graph.provenance
    if not graph.nodes:
        raise ToolError("not_found: no seed papers in the graph index.")
    if (
        not p.seed_nodes
        or not set(p.seed_nodes) <= set(request.seeds)
        or len(graph.nodes) > request.max_nodes
        or len(graph.edges) > request.max_edges
        or len(graph.hierarchy) > request.layers
    ):
        raise ToolError("upstream_unavailable: inconsistent graph.")
    citations: defaultdict[str, list[str]] = defaultdict(list)
    for edge in graph.edges:
        citations[edge.citing].append(edge.cited)
    scores = {n.id: n.ok_score.display_score for n in graph.nodes}
    papers = [
        Member(
            id=n.id,
            title=_short(n.title, 300) if n.title else None,
            year=n.year,
            ok_score=scores[n.id],
            cluster_path=n.cluster_path,
            cites=citations[n.id][:5],
            references_in_graph=len(citations[n.id]),
        )
        for n in graph.nodes
    ]
    layers: list[list[Topic]] = []
    for layer in graph.hierarchy:
        topics: list[Topic] = []
        for c in layer.clusters:
            # ok-graph numbers clusters from zero in descending size order.
            if c.cluster_id != len(topics):
                raise ToolError("upstream_unavailable: unexpected cluster numbering.")
            topics.append(
                Topic(
                    cluster_id=c.cluster_id,
                    parent_id=c.parent_id,
                    size=c.size,
                    label=_short(c.label, 80),
                    keyphrases=[_short(k, 40) for k in c.keyphrases[:3]],
                    top_papers={i: scores[i] for i in c.representative_ids[:3]},
                    bridges={str(b.target_cluster_id): b.edge_count for b in c.bridges[:3]},
                )
            )
        layers.append(topics)
    data = Snapshot(papers=papers, layers=layers).model_dump_json().encode()
    # The version is part of the lookup key. Never reuse an earlier handle, even on a rerun.
    version = sha256(request.fingerprint().encode())
    version.update(p.model_dump_json(exclude={"elapsed_ms"}).encode())
    version.update(data)
    handle = f"g{graph.schema_version}_{version.hexdigest()[:24]}_{secrets.token_urlsafe(18)}"
    overview = Overview(
        graph_handle=handle,
        clustering_engine=p.clustering_engine,
        releases=p.releases,
        seed_nodes=p.seed_nodes,
        nodes=len(papers),
        edges=len(graph.edges),
        nodes_truncated=p.nodes_truncated,
        edges_truncated=p.edges_truncated,
        layers=[
            Layer(depth=d, total_clusters=len(row), clusters=list(row))
            for d, row in enumerate(layers)
        ],
    )
    if result := fit(overview, cap):
        return handle, data, result
    # Shed detail before limiting the number of topics. Keep every depth represented.
    overview.compact = True
    for layer in overview.layers:
        layer.clusters = [
            Brief(
                cluster_id=c.cluster_id,
                parent_id=c.parent_id,
                size=c.size,
                label=_short(c.label, 32),
            )
            for c in layer.clusters
        ]
    count = max(layer.total_clusters for layer in overview.layers)
    while True:
        if result := fit(overview, cap):
            return handle, data, result
        if count == 1:
            raise ToolError("response_too_large: use fewer seeds or layers.")
        count = (count + 1) // 2
        for layer in overview.layers:
            layer.clusters = layer.clusters[:count]


def cluster_page(
    data: bytes, depth: int, cluster_id: int, offset: int, limit: int, cap: int
) -> ToolResult:
    graph = Snapshot.model_validate_json(data)
    try:
        topic = graph.layers[depth][cluster_id]
    except IndexError:
        raise ToolError("not_found: check the cluster ID and depth.") from None
    if offset >= topic.size:
        raise ToolError("invalid_parameter: offset outside this cluster.")
    below = graph.layers[depth + 1] if depth + 1 < len(graph.layers) else []
    children = [c.cluster_id for c in below if c.parent_id == cluster_id]
    members = [p for p in graph.papers if p.cluster_path[depth] == cluster_id]
    papers = members[offset : offset + limit]
    while papers:
        end = offset + len(papers)
        page = ClusterPage(
            depth=depth,
            cluster=topic,
            child_count=len(children),
            child_ids=children[:10],
            papers=papers,
            offset=offset,
            next_offset=end if end < topic.size else None,
            has_next=end < topic.size,
        )
        if result := fit(page, cap):
            return result
        if len(papers) == 1 and papers[0].title:
            # A single title with many four-byte characters may exceed even a one-paper page.
            papers[0].title = _short(papers[0].title, 64)
            if result := fit(page, cap):
                return result
        papers.pop()
    raise ToolError("response_too_large: a cluster paper exceeds the result limit.")
