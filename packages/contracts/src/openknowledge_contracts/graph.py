"""The v1 graph exploration API shared by the app, the graph worker and the web client.

``OpenKnowledgeWeb/src/api/graphTypes.ts`` mirrors these models. No model is named here, so an
embedding, archetype, intent, scoring or naming model can arrive without a new version: a missing
signal is null, and ``GraphProvenance`` states which ones were used.

Version 1 always starts from seed papers. To explore a topic, search for it first and use the best
results as seeds.
"""

from hashlib import sha256
from math import inf
from typing import Annotated, Literal, Self, get_args

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveInt,
    model_validator,
)

from openknowledge_contracts.api import CorpusId
from openknowledge_contracts.datasets import ReleaseId

Direction = Literal["out", "in", "both"]
# The name is historical and no longer means lowest IDs. References have first claim on
# half a truncated hop. Rank by links to the frontier, then to a stable sample of neighbors,
# breaking ties by corpus ID hash and ID.
FrontierSelection = Literal["corpusid"]
# The listings that share a node: those of one version of a paper, or of all versions of a work.
DuplicateLayer = Literal["version", "work"]
ClusteringMethod = Literal[
    "hybrid_leiden", "leiden", "bib_cocitation", "embedding_knn", "openalex_hierarchy", "paris"
]
OKScorePreset = Literal["balanced", "foundational", "recent_rising", "custom"]
# The signals that a request can weigh. A response can name others.
SignalName = Literal["relevance", "recency_velocity", "graph_authority", "archetype_boost"]
LabelSource = Literal["ctfidf", "llm"]
# How a paper got into the graph: requested, over citations, or by similarity to the seeds.
DiscoverySource = Literal["seed", "citation", "semantic_ann"]
# The v0.5 taxonomy. A paper can have several tags.
ArchetypeTag = Literal[
    "empirical",
    "methodological",
    "survey",
    "dataset_benchmark",
    "theoretical",
    "artifact_system",
    "opinion",
    "interpretive",
    "non_research",
]

# The parts of an exploration that can fail without failing the request.
OptionalStage = Literal["semantic_expansion", "vectors", "intents", "archetypes"]

MAX_SEEDS = 50
MAX_HOPS = 3
MAX_NODES = 4096
MAX_EDGES = 20_000
MAX_LAYERS = 4
MAX_SEMANTIC_CANDIDATES = 500
# Characters of a cluster's label and summary.
MAX_LABEL = 200
MAX_SUMMARY = 1000

UnitFloat = Annotated[float, Field(ge=0, le=1)]
Year = Annotated[int, Field(ge=0, le=9999)]
ModelName = Annotated[str, Field(pattern=r"\S")]
ReportedSignal = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]{0,63}$")]


def _repeats(values: tuple[object, ...]) -> bool:
    return len(set(values)) != len(values)


class _Frozen(BaseModel):
    # Strict still reads JSON arrays as tuples, so use model_validate_json for wire data.
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        allow_inf_nan=False,
        hide_input_in_errors=True,
        # A response always states its version.
        json_schema_serialization_defaults_required=True,
    )


class _Response(_Frozen):
    # Fields and signals can be added within v1. A reader skips fields that it does not know yet and
    # accepts new signals by any name. It refuses other unknown enum values, so update every Python
    # reader before a worker sends a new one.
    model_config = ConfigDict(extra="ignore")


class GraphExploreRequest(_Frozen):
    schema_version: Literal[1] = 1
    seeds: tuple[CorpusId, ...] = Field(min_length=1, max_length=MAX_SEEDS)
    k: int = Field(default=2, ge=1, le=MAX_HOPS)
    direction: Direction = "both"
    frontier_selection: FrontierSelection = "corpusid"
    # Seeds count towards this limit.
    max_nodes: int = Field(default=500, ge=1, le=MAX_NODES)
    max_edges: int = Field(default=5000, ge=0, le=MAX_EDGES)
    # Papers similar to the seeds to add where citations leave room under max_nodes. 0 is off.
    semantic_expansion_limit: int = Field(default=0, ge=0, le=MAX_SEMANTIC_CANDIDATES)
    # Inclusive publication years. They restrict only those similar papers.
    expansion_year_min: Year | None = None
    expansion_year_max: Year | None = None
    clustering_method: ClusteringMethod = "hybrid_leiden"
    # At most, since a layer that splits no cluster is left out.
    layers: int = Field(default=2, ge=1, le=MAX_LAYERS)
    score_preset: OKScorePreset = "balanced"
    # Relative weights, for the custom preset only. A signal left out weighs nothing.
    custom_weights: dict[SignalName, NonNegativeFloat] | None = None
    # The server decides whether a language model may improve them.
    include_labels: bool = True

    @model_validator(mode="after")
    def check(self) -> Self:
        if _repeats(self.seeds):
            raise ValueError("duplicate seed")
        if len(self.seeds) > self.max_nodes:
            raise ValueError("more seeds than max_nodes")
        first, last = self.expansion_year_min, self.expansion_year_max
        if first is not None and last is not None and first > last:
            raise ValueError("inverted expansion year range")
        if (self.score_preset == "custom") != (self.custom_weights is not None):
            raise ValueError("custom_weights go with the custom preset, and only with it")
        if self.custom_weights is not None and not 0 < sum(self.custom_weights.values()) < inf:
            raise ValueError("custom_weights need a positive, finite sum")
        return self

    def fingerprint(self) -> str:
        """Pin the whole request with its defaults.

        Seed order counts. The order of weights does not, nor does a weight of zero.
        """
        weights = self.custom_weights
        if weights is not None:
            weights = {name: weights[name] for name in get_args(SignalName) if weights.get(name)}
        canonical = self.model_copy(update={"custom_weights": weights})
        return sha256(canonical.model_dump_json().encode()).hexdigest()


class GraphProvenance(_Response):
    """What produced a response. A null model means that its signal was not used."""

    # Release per source, such as s2 or openalex. Null if the source did not state it.
    releases: dict[str, ReleaseId | None]
    # The verified duplicate groups behind the nodes. Null if every listing is a node of its own.
    duplicate_layer: DuplicateLayer | None
    group_build: PositiveInt | None
    # The node that stands for each requested seed. With duplicate groups that can be another
    # listing of the same paper, and two seeds can share one. Seeds that the store lacks are absent.
    seed_nodes: dict[CorpusId, CorpusId] = Field(max_length=MAX_SEEDS)
    # Behind similar papers, clusters or scores, which never mix two models.
    embedding_model: ModelName | None
    intent_model: ModelName | None
    archetype_model: ModelName | None
    naming_model: ModelName | None
    # As requested. clustering_engine is what ran, which can be a fallback.
    clustering_method: ClusteringMethod
    clustering_engine: ModelName
    # max_nodes left out papers, or max_edges left out citations between the papers shown. A graph
    # that citations fill is not searched for similar papers, which does not count as a cut.
    nodes_truncated: bool = False
    edges_truncated: bool = False
    # Nodes whose discovery_source is semantic_ann.
    semantic_candidates_added: NonNegativeInt = 0
    # Stages that failed or took too long, so that the response does without them.
    degraded: tuple[OptionalStage, ...] = ()
    elapsed_ms: NonNegativeFloat

    @model_validator(mode="after")
    def check(self) -> Self:
        if (self.duplicate_layer is None) != (self.group_build is None):
            raise ValueError("duplicate_layer and group_build go together")
        if self.duplicate_layer is None and any(a != b for a, b in self.seed_nodes.items()):
            raise ValueError("another listing stands for a seed without duplicate groups")
        return self


class ScoreSignalDetail(_Response):
    signal: ReportedSignal
    available: bool
    raw: float | None
    normalized: UnitFloat | None
    # Stands in for the missing value of a signal that other papers have. It was not measured.
    assumed: UnitFloat | None
    # As in the preset or custom_weights. Only the ratios between signals matter.
    requested_weight: NonNegativeFloat
    # The share of the total after signals without a measured or assumed value gave up theirs.
    weight_effective: UnitFloat
    # weight_effective times the normalized or assumed value.
    contribution: UnitFloat
    explanation: str

    @model_validator(mode="after")
    def check(self) -> Self:
        if self.available != (self.normalized is not None):
            raise ValueError("a signal is available if and only if it has a normalized value")
        if self.available and self.assumed is not None:
            raise ValueError("a measured signal also has an assumed value")
        counts = self.weight_effective > 0 or self.contribution > 0
        if counts and not self.available and self.assumed is None:
            raise ValueError("a signal without a value counts towards the total")
        if counts and self.requested_weight == 0:
            raise ValueError("a switched-off signal counts towards the total")
        return self


class NodeOKScore(_Response):
    # The sum of the contributions, times the retraction factor if there is one.
    total: UnitFloat
    # The total on the 0 to 5 scale of the web app, rounded for display.
    display_score: Annotated[float, Field(ge=0, le=5)]
    preset: OKScorePreset
    # Null unless the paper is known to be retracted.
    retraction_factor: UnitFloat | None
    # Measured for this paper. An assumed value leaves a signal missing.
    active_signals: tuple[ReportedSignal, ...]
    missing_signals: tuple[ReportedSignal, ...]
    breakdown: tuple[ScoreSignalDetail, ...]

    @model_validator(mode="after")
    def check(self) -> Self:
        signals = self.active_signals + self.missing_signals
        if _repeats(signals):
            raise ValueError("signal listed twice")
        if _repeats(tuple(detail.signal for detail in self.breakdown)):
            raise ValueError("signal broken down twice")
        if len(self.breakdown) != len(signals):
            raise ValueError("breakdown does not cover the active and missing signals")
        for detail in self.breakdown:
            listed = self.active_signals if detail.available else self.missing_signals
            if detail.signal not in listed:
                raise ValueError("breakdown disagrees with the active and missing signals")
        return self


class NodeArchetype(_Response):
    # Loaders create these themselves, possibly without validation.
    model_config = ConfigDict(revalidate_instances="always")

    main_tags: tuple[ArchetypeTag, ...]
    unsure: bool
    model_version: str | None

    @model_validator(mode="after")
    def check(self) -> Self:
        if _repeats(self.main_tags):
            raise ValueError("duplicate archetype tag")
        return self


class GraphNode(_Response):
    id: CorpusId
    discovery_source: DiscoverySource = "citation"
    # 0 for the nodes of seeds only. A paper found by similarity counts as one step away.
    hop: int = Field(ge=0, le=MAX_HOPS)
    title: str | None
    year: int | None
    venue: str | None
    citation_count: NonNegativeInt | None
    # The paper's cluster_id in each layer of the hierarchy, coarsest first.
    cluster_path: tuple[NonNegativeInt, ...]
    ok_score: NodeOKScore
    archetype: NodeArchetype | None

    @model_validator(mode="after")
    def check(self) -> Self:
        if (self.discovery_source == "seed") != (self.hop == 0):
            raise ValueError("discovery_source and hop disagree about a seed")
        if self.discovery_source == "semantic_ann" and self.hop != 1:
            raise ValueError("a paper found by similarity is not one step away")
        return self


class GraphEdge(_Response):
    citing: CorpusId
    cited: CorpusId
    is_influential: bool
    intent_label: Annotated[str, Field(min_length=1)] | None
    intent_confidence: UnitFloat | None
    # The strength that clustering gave this citation, 1 if it did not weigh citations.
    weight: NonNegativeFloat

    @model_validator(mode="after")
    def check(self) -> Self:
        if self.citing == self.cited:
            raise ValueError("a paper cites itself")
        if self.intent_label is None and self.intent_confidence is not None:
            raise ValueError("intent confidence without a label")
        return self


class ClusterBridge(_Response):
    """Citations in either direction between two clusters with the same parent."""

    target_cluster_id: NonNegativeInt
    edge_count: PositiveInt
    weight: NonNegativeFloat


class ClusterSummary(_Response):
    # Unique within its layer only.
    cluster_id: NonNegativeInt
    parent_id: NonNegativeInt | None
    size: PositiveInt
    member_ids: tuple[CorpusId, ...]
    representative_ids: tuple[CorpusId, ...]
    keyphrases: tuple[str, ...]
    # Empty if labels were not requested or no member has a usable title.
    label: Annotated[str, Field(max_length=MAX_LABEL)]
    # For generated labels, label is the short name. Older servers omit these alternatives.
    keyword_label: Annotated[str, Field(max_length=MAX_LABEL)] | None = None
    long_label: Annotated[str, Field(max_length=MAX_LABEL)] | None = None
    summary: Annotated[str, Field(max_length=MAX_SUMMARY)] | None
    label_source: LabelSource
    # Papers per tag, leaving out those the model was unsure about. Null without archetypes.
    role_counts: dict[ArchetypeTag, PositiveInt] | None
    bridges: tuple[ClusterBridge, ...]

    @model_validator(mode="after")
    def check(self) -> Self:
        members = set(self.member_ids)
        if len(members) != len(self.member_ids) or len(members) != self.size:
            raise ValueError("size differs from the number of distinct members")
        if _repeats(self.representative_ids) or not members.issuperset(self.representative_ids):
            raise ValueError("representatives are not distinct members")
        if self.role_counts and max(self.role_counts.values()) > self.size:
            raise ValueError("more papers in a role than in the cluster")
        targets = tuple(bridge.target_cluster_id for bridge in self.bridges)
        if _repeats(targets) or self.cluster_id in targets:
            raise ValueError("bridges do not lead to distinct other clusters")
        return self


class ClusterLayer(_Response):
    # The position in the hierarchy. 0 is the coarsest layer.
    depth: int = Field(ge=0, lt=MAX_LAYERS)
    clusters: tuple[ClusterSummary, ...]


class GraphExploreResponse(_Response):
    """A citation graph whose papers are partitioned by every layer of a nested hierarchy."""

    schema_version: Literal[1] = 1
    provenance: GraphProvenance
    nodes: tuple[GraphNode, ...] = Field(max_length=MAX_NODES)
    edges: tuple[GraphEdge, ...] = Field(max_length=MAX_EDGES)
    hierarchy: tuple[ClusterLayer, ...] = Field(max_length=MAX_LAYERS)

    @model_validator(mode="after")
    def check(self) -> Self:
        paths = {node.id: node.cluster_path for node in self.nodes}
        if len(paths) != len(self.nodes):
            raise ValueError("duplicate node")
        seeds = {node.id for node in self.nodes if node.hop == 0}
        if seeds != set(self.provenance.seed_nodes.values()):
            raise ValueError("seed_nodes differ from the nodes at hop 0")
        if any(self.provenance.seed_nodes.get(paper, paper) != paper for paper in paths):
            raise ValueError("a seed that is a node itself leads to another node")
        semantic = sum(node.discovery_source == "semantic_ann" for node in self.nodes)
        if semantic != self.provenance.semantic_candidates_added:
            raise ValueError("semantic_candidates_added differs from the semantic nodes")
        if bool(self.nodes) != bool(self.hierarchy):
            raise ValueError("nodes and hierarchy must both be empty or both be filled")
        if any(len(path) != len(self.hierarchy) for path in paths.values()):
            raise ValueError("cluster_path and hierarchy differ in length")
        if _repeats(tuple((edge.citing, edge.cited) for edge in self.edges)):
            raise ValueError("duplicate edge")
        if any(edge.citing not in paths or edge.cited not in paths for edge in self.edges):
            raise ValueError("edge endpoint is not a node")
        parents: dict[int, int | None] = {}
        for depth, layer in enumerate(self.hierarchy):
            if layer.depth != depth:
                raise ValueError("layers are not in order of depth")
            parents = _check_layer(layer, paths, set(parents))
        return self


def _check_layer(
    layer: ClusterLayer, paths: dict[str, tuple[int, ...]], above: set[int]
) -> dict[int, int | None]:
    """Check one layer against the nodes and the cluster IDs above it. Return its parents."""
    depth = layer.depth
    parents = {cluster.cluster_id: cluster.parent_id for cluster in layer.clusters}
    if len(parents) != len(layer.clusters):
        raise ValueError("duplicate cluster in a layer")
    for cluster in layer.clusters:
        if depth == 0 and cluster.parent_id is not None:
            raise ValueError("a cluster of the first layer has a parent")
        if depth > 0 and cluster.parent_id not in above:
            raise ValueError("parent_id is not a cluster of the previous layer")
        for member in cluster.member_ids:
            path = paths.get(member)
            if path is None:
                raise ValueError("cluster member is not a node")
            if path[depth] != cluster.cluster_id:
                raise ValueError("cluster member has another cluster_path")
            if depth > 0 and path[depth - 1] != cluster.parent_id:
                raise ValueError("cluster member is outside the parent cluster")
        for bridge in cluster.bridges:
            target = bridge.target_cluster_id
            if target not in parents or parents[target] != cluster.parent_id:
                raise ValueError("bridge does not lead to a sibling cluster")
    # No member is listed twice, since cluster_path names one cluster per layer.
    if sum(cluster.size for cluster in layer.clusters) != len(paths):
        raise ValueError("a node is in no cluster of a layer")
    return parents
