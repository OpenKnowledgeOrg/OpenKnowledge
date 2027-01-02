"""Turn an exploration request into a named, scored cluster hierarchy.

Only the subgraph loader is required. Every other part has a default that needs no model, and a
model arrives as another implementation of the same protocol. CPU-bound clustering, scoring,
ranking and final response validation run off the event loop via ``asyncio.to_thread``.
"""

import asyncio
import logging
from collections import Counter, defaultdict
from collections.abc import Awaitable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from math import fsum, inf, isfinite, log1p
from time import perf_counter
from typing import Annotated, Any, Protocol, cast, get_args

from graspologic_native import leiden
from pydantic import (
    ConfigDict,
    Field,
    FiniteFloat,
    NonNegativeInt,
    TypeAdapter,
    ValidationError,
)

from openknowledge_contracts.api import CorpusId
from openknowledge_contracts.graph import (
    ArchetypeTag,
    ClusterBridge,
    ClusterLayer,
    ClusterSummary,
    DiscoverySource,
    DuplicateLayer,
    GraphEdge,
    GraphExploreRequest,
    GraphExploreResponse,
    GraphNode,
    GraphProvenance,
    NodeArchetype,
    NodeOKScore,
    OKScorePreset,
    OptionalStage,
    ScoreSignalDetail,
    SignalName,
    UnitFloat,
)
from services.graph.naming import (
    CachedClusterNamer,
    ClusterDocuments,
    ClusterLabel,
    ClusterNamingInput,
    NamedCluster,
    PaperEvidence,
    instant_label,
)
from services.graph.scoring import (
    OKScorer,
    PaperSignalInput,
    ScoreWeights,
)
from services.http import run_blocking

logger = logging.getLogger("openknowledge.graph")

REPRESENTATIVES = 5
# Seconds that each optional stage may take, unless the pipeline is given others.
STAGE_TIMEOUT = 2.0
# Characters that naming reads of a title.
NAMING_TITLE = 400
# Stated for a source that names no model, since null means that its signal was not used.
UNKNOWN_MODEL = "unknown"
UNNAMED = NamedCluster((), ClusterLabel(label="", label_source="ctfidf"))

# (citing, cited)
type Pair = tuple[str, str]

_HIT: TypeAdapter[tuple[str, float]] = TypeAdapter(tuple[CorpusId, FiniteFloat])


@dataclass(frozen=True, slots=True)
class LoadedPaper:
    """What a store knows of a paper.

    There is no abstract or TLDR, since public search can hide them: a label made from one would
    publish it, and a language model would receive it.
    """

    id: CorpusId
    hop: int
    title: str | None = None
    year: int | None = None
    venue: str | None = None
    citation_count: NonNegativeInt | None = None
    # Cosine similarity to the seeds. The pipeline sets it on papers from semantic expansion only.
    similarity: float | None = None


@dataclass(frozen=True, slots=True)
class LoadedCitation:
    citing: str
    cited: str
    is_influential: bool = False


# Checks what a store returned. Dataclasses do not check their fields themselves.
_CHECKED = ConfigDict(strict=True, revalidate_instances="always", hide_input_in_errors=True)
_ATTACHED: TypeAdapter[tuple[tuple[LoadedPaper, ...], tuple[LoadedCitation, ...]]] = TypeAdapter(
    tuple[tuple[LoadedPaper, ...], tuple[LoadedCitation, ...]], config=_CHECKED
)


@dataclass(frozen=True, slots=True)
class DuplicateGrouping:
    """The verified groups whose listings share a node."""

    layer: DuplicateLayer
    build: int
    # The node of each requested seed that the store has. It represents the seed's group, so it can
    # be a listing that nobody asked for.
    seed_nodes: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class Subgraph:
    papers: tuple[LoadedPaper, ...]
    citations: tuple[LoadedCitation, ...] = ()
    # Release per source.
    releases: Mapping[str, str | None] = field(default_factory=dict[str, str | None])
    # Only the loader knows whether max_nodes or max_edges made it leave something out.
    nodes_truncated: bool = False
    edges_truncated: bool = False
    # Null if every listing is a node of its own.
    grouping: DuplicateGrouping | None = None
    # Unit vectors for the engine and scorer, from the pipeline's vector lookup, which is their only
    # source of embeddings. Papers without a vector are absent.
    vectors: Mapping[CorpusId, Sequence[float]] = field(
        default_factory=dict[CorpusId, Sequence[float]]
    )
    # The model behind the vectors and similarities, set by the pipeline along with them.
    embedding_model: str | None = None


@dataclass(frozen=True, slots=True)
class Intent:
    label: Annotated[str, Field(min_length=1)]
    confidence: UnitFloat | None = None


@dataclass(frozen=True, slots=True)
class Intents:
    """The model is null if there is none, which differs from a model that found nothing."""

    model: str | None = None
    by_citation: Mapping[Pair, Intent] = field(default_factory=dict[Pair, Intent])


@dataclass(frozen=True, slots=True)
class Archetypes:
    """The model is null if there is none, which differs from a model that found nothing."""

    model: str | None = None
    by_paper: Mapping[str, NodeArchetype] = field(default_factory=dict[str, NodeArchetype])


_INTENTS: TypeAdapter[Mapping[Pair, Intent]] = TypeAdapter(Mapping[Pair, Intent], config=_CHECKED)
_ARCHETYPES: TypeAdapter[Mapping[str, NodeArchetype]] = TypeAdapter(
    Mapping[str, NodeArchetype], config=_CHECKED
)


@dataclass(frozen=True, slots=True)
class Clustering:
    # Names the implementation in the provenance.
    engine: str
    # One label per layer for each paper, coarsest first. Labels need only differ between clusters
    # with the same parent. Give each noise paper a label of its own.
    paths: Mapping[str, tuple[int, ...]]
    # Citations left out weigh 1.
    weights: Mapping[Pair, float] = field(default_factory=dict[Pair, float])


class SubgraphLoader(Protocol):
    async def load(self, request: GraphExploreRequest) -> Subgraph:
        """Expand the seeds within the request's hop, node and edge limits.

        Mark the result as truncated if the node or edge limit left something out. For a hop
        that does not fit, give references first claim on half the room. Rank by links to the
        frontier, then links among neighbors. With duplicate groups, every paper is the one that
        represents its group.
        """
        ...

    async def attach(
        self, request: GraphExploreRequest, subgraph: Subgraph, candidates: Sequence[CorpusId]
    ) -> Subgraph:
        """Return only what adding the candidates to the subgraph brings.

        That is their metadata and the citations among them and with the subgraph, most important
        first, since the pipeline cuts them at max_edges. Leave out papers the store lacks and,
        with duplicate groups, those that do not represent their group.
        The pipeline drops the least similar papers beyond max_nodes.
        """
        ...


class SemanticCandidateExpander(Protocol):
    @property
    def model_id(self) -> str | None:
        """The embedding model that similarities come from."""
        ...

    async def expand(
        self,
        seeds: Sequence[CorpusId],
        *,
        exclude: Collection[CorpusId],
        limit: int,
        year_min: int | None = None,
        year_max: int | None = None,
    ) -> tuple[tuple[CorpusId, float], ...]:
        """Search the whole index for papers similar to the seeds, with their cosine similarity.

        Leave out ``exclude``, which holds the seeds and the papers that citations found.
        """
        ...


class SubgraphVectorLookup(Protocol):
    @property
    def model_id(self) -> str | None: ...

    async def get_vectors(
        self, corpusids: Sequence[CorpusId]
    ) -> Mapping[CorpusId, Sequence[float]]:
        """Return unit vectors, so that a dot product is a cosine. Leave out unknown papers."""
        ...


class IntentLoader(Protocol):
    async def load(self, citations: Sequence[LoadedCitation]) -> Intents: ...


class ArchetypeLoader(Protocol):
    async def load(self, papers: Sequence[LoadedPaper]) -> Archetypes: ...


class ClusterEngine(Protocol):
    @property
    def uses_vectors(self) -> bool:
        """Whether it reads Subgraph.vectors, which are otherwise not loaded for it."""
        ...

    async def cluster(
        self, request: GraphExploreRequest, subgraph: Subgraph, intents: Intents
    ) -> Clustering:
        """Partition the papers into at most ``request.layers`` nested layers.

        The pipeline drops a layer that splits no cluster.

        Archetypes are not an input: they are roles within a cluster, not topics.
        """
        ...


class NodeScorer(Protocol):
    @property
    def uses_vectors(self) -> bool:
        """Whether it reads Subgraph.vectors, which are otherwise not loaded for it."""
        ...

    async def score(
        self, request: GraphExploreRequest, subgraph: Subgraph, archetypes: Archetypes
    ) -> Mapping[str, NodeOKScore]:
        """Score every paper."""
        ...


class SeedLoader:
    """Loads only the seeds, without metadata, to run the pipeline without a graph store."""

    async def load(self, request: GraphExploreRequest) -> Subgraph:
        return Subgraph(tuple(LoadedPaper(id=seed, hop=0) for seed in request.seeds))

    async def attach(
        self, request: GraphExploreRequest, subgraph: Subgraph, candidates: Sequence[CorpusId]
    ) -> Subgraph:
        return Subgraph(tuple(LoadedPaper(id=candidate, hop=1) for candidate in candidates))


class NullSemanticCandidateExpander:
    model_id: str | None = None

    async def expand(
        self,
        seeds: Sequence[CorpusId],
        *,
        exclude: Collection[CorpusId],
        limit: int,
        year_min: int | None = None,
        year_max: int | None = None,
    ) -> tuple[tuple[CorpusId, float], ...]:
        return ()


class NoIntents:
    async def load(self, citations: Sequence[LoadedCitation]) -> Intents:
        return Intents()


class NoArchetypes:
    async def load(self, papers: Sequence[LoadedPaper]) -> Archetypes:
        return Archetypes()


class NestedLeidenEngine:
    """Nested clusters from citations alone, whichever method was requested.

    A stopgap until OK-38 decides on the method. The first layer holds the Leiden communities of
    the graph, and each further layer splits every cluster above ``split_above`` papers again. A
    citation weighs 1 plus the neighbours that its two papers share.
    """

    # With 40, the second layer of five real graphs of 300 papers has 12 to 20 clusters.
    split_above = 40
    # A part with fewer than 3 papers, or 1/200 of the graph, joins the part it is linked to most.
    # Those without links share one cluster. With about 200 clusters per layer at most, the largest
    # answer stays below the limit of ok-app.
    most_clusters = 200
    # A layer needs this many times the clusters of the one above, or the hierarchy ends there.
    growth = 1.25
    uses_vectors = False

    async def cluster(
        self, request: GraphExploreRequest, subgraph: Subgraph, intents: Intents
    ) -> Clustering:
        return await run_blocking(self._cluster, request, subgraph)

    def _cluster(self, request: GraphExploreRequest, subgraph: Subgraph) -> Clustering:
        neighbours: dict[str, set[str]] = {paper.id: set() for paper in subgraph.papers}
        for citation in subgraph.citations:
            neighbours[citation.citing].add(citation.cited)
            neighbours[citation.cited].add(citation.citing)
        weights = {
            (c.citing, c.cited): 1.0 + len(neighbours[c.citing] & neighbours[c.cited])
            for c in subgraph.citations
        }
        # Sorted, since Leiden's result depends on the order of its input.
        papers = sorted(neighbours, key=int)
        links: dict[str, dict[str, float]] = {
            paper: {
                other: weights.get((paper, other)) or weights[other, paper]
                for other in sorted(neighbours[paper], key=int)
            }
            for paper in papers
        }
        paths: dict[str, tuple[int, ...]] = dict.fromkeys(papers, ())
        groups = [papers]
        smallest = max(3, len(papers) // self.most_clusters)
        for layer in range(request.layers):
            above = self.split_above if layer else 0
            parts: list[list[str]] = []
            for group in groups:
                parts += self._split(group, links, smallest) if len(group) > above else [group]
            if layer and len(parts) < self.growth * len(groups):
                break
            groups = parts
            for label, group in enumerate(groups):
                for paper in group:
                    paths[paper] = (*paths[paper], label)
        return Clustering("nested-leiden-v1", paths, weights)

    def _split(
        self, group: Sequence[str], links: Mapping[str, Mapping[str, float]], smallest: int
    ) -> list[list[str]]:
        unlinked = -1
        members = set(group)
        edges = [
            (paper, other, weight)
            for paper in group
            for other, weight in links[paper].items()
            if other in members and int(paper) < int(other)
        ]
        home: dict[str, int] = {}
        if edges:  # Leiden refuses a graph without any.
            _, home = leiden(
                edges,
                starting_communities=None,
                resolution=1.0,
                randomness=0.001,
                iterations=2,
                use_modularity=True,
                seed=1,
                trials=1,
            )
        parts: defaultdict[int, list[str]] = defaultdict(list)
        for paper in group:
            parts[home.setdefault(paper, unlinked)].append(paper)
        for label in list(parts):
            if label == unlinked or len(parts[label]) >= smallest:
                continue
            votes: defaultdict[int, float] = defaultdict(float)
            for paper in parts[label]:
                for other, weight in links[paper].items():
                    if other in members and home[other] != label:
                        votes[home[other]] += weight
            target = max(votes, key=lambda part: (votes[part], -part), default=unlinked)
            home.update(dict.fromkeys(parts[label], target))
            parts[target] += parts.pop(label)
        return list(parts.values())


class BaselineScorer:
    """Scores papers by distance to the seeds and by citations relative to the most cited paper.

    Velocity and archetypes stay missing, and the weights of the other signals make up for them.
    """

    uses_vectors = False
    # Untuned. The OK-Score replaces this scorer.
    weights: Mapping[OKScorePreset, Mapping[SignalName, float]] = {
        "balanced": {"relevance": 0.5, "graph_authority": 0.5},
        "foundational": {"relevance": 0.3, "graph_authority": 0.7},
        "recent_rising": {"relevance": 0.7, "graph_authority": 0.3},
    }

    async def score(
        self, request: GraphExploreRequest, subgraph: Subgraph, archetypes: Archetypes
    ) -> Mapping[str, NodeOKScore]:
        return await run_blocking(self._score_all, request, subgraph)

    def _score_all(
        self, request: GraphExploreRequest, subgraph: Subgraph
    ) -> dict[str, NodeOKScore]:
        weights = request.custom_weights or self.weights[request.score_preset]
        most = max((paper.citation_count or 0 for paper in subgraph.papers), default=0)
        return {
            paper.id: self._score(paper, request.score_preset, weights, most)
            for paper in subgraph.papers
        }

    def _score(
        self,
        paper: LoadedPaper,
        preset: OKScorePreset,
        weights: Mapping[SignalName, float],
        most_cited: int,
    ) -> NodeOKScore:
        signals: dict[SignalName, tuple[float, float]] = {
            "relevance": (float(paper.hop), 1 / (1 + paper.hop))
        }
        explanations: dict[SignalName, str] = {
            "relevance": f"{paper.hop} {'step' if paper.hop == 1 else 'steps'} from the seeds"
            if paper.similarity is None
            else "found by similarity to the seeds",
            "graph_authority": "citation count unknown",
        }
        if (count := paper.citation_count) is not None:
            authority = log1p(count) / log1p(most_cited) if most_cited else 0.0
            signals["graph_authority"] = (float(count), authority)
            explanations["graph_authority"] = (
                f"{count} citations, at most {most_cited} in the graph"
            )
        # A signal with weight zero is switched off. If only missing signals have a weight, the
        # paper scores 0, as in the OK-Score.
        shares = {name: weights.get(name, 0.0) for name in signals}
        available = sum(shares.values()) or 1.0
        breakdown: list[ScoreSignalDetail] = []
        for name in cast(tuple[SignalName, ...], get_args(SignalName)):
            raw, normalized = signals.get(name, (None, None))
            share = shares.get(name, 0.0) / available
            breakdown.append(
                ScoreSignalDetail(
                    signal=name,
                    available=name in signals,
                    raw=raw,
                    normalized=normalized,
                    assumed=None,
                    requested_weight=weights.get(name, 0.0),
                    weight_effective=share,
                    contribution=share * (normalized or 0.0),
                    explanation=explanations.get(name, "not measured by the baseline"),
                )
            )
        # Rounding can push a perfect score slightly above 1.
        total = min(1.0, fsum(detail.contribution for detail in breakdown))
        return NodeOKScore(
            total=total,
            display_score=round(5 * total, 2),
            preset=preset,
            retraction_factor=None,
            active_signals=tuple(detail.signal for detail in breakdown if detail.available),
            missing_signals=tuple(detail.signal for detail in breakdown if not detail.available),
            breakdown=tuple(breakdown),
        )


def _reference_year(releases: Mapping[str, str | None]) -> int:
    """Derive a reproducible year from dataset releases, falling back to current UTC year."""
    for key in ("papers_slim", "papers", "s2"):
        release = releases.get(key)
        if release and len(release) >= 4 and release[:4].isdigit():
            return int(release[:4])
    return datetime.now(UTC).year


class OKScorerAdapter:
    """Adapts ``OKScorer`` to the graph exploration ``NodeScorer`` protocol off the event loop."""

    uses_vectors = False

    def __init__(self, scorer: OKScorer | None = None) -> None:
        self._scorer = scorer or OKScorer()

    async def score(
        self, request: GraphExploreRequest, subgraph: Subgraph, archetypes: Archetypes
    ) -> Mapping[str, NodeOKScore]:
        return await run_blocking(self._score_sync, request, subgraph, archetypes)

    def _score_sync(
        self, request: GraphExploreRequest, subgraph: Subgraph, archetypes: Archetypes
    ) -> dict[str, NodeOKScore]:
        papers = [
            PaperSignalInput(
                corpusid=paper.id,
                year=paper.year,
                citation_count=paper.citation_count,
                semantic_cosine=paper.similarity,
                archetype_main_tags=(
                    archetypes.by_paper[paper.id].main_tags
                    if paper.id in archetypes.by_paper
                    else None
                ),
                archetype_unsure=(
                    archetypes.by_paper[paper.id].unsure
                    if paper.id in archetypes.by_paper
                    else False
                ),
            )
            for paper in subgraph.papers
        ]
        edges = [(citation.citing, citation.cited) for citation in subgraph.citations]
        custom = (
            ScoreWeights(
                relevance=request.custom_weights.get("relevance", 0.0),
                recency_velocity=request.custom_weights.get("recency_velocity", 0.0),
                graph_authority=request.custom_weights.get("graph_authority", 0.0),
                archetype_boost=request.custom_weights.get("archetype_boost", 0.0),
            )
            if request.custom_weights is not None
            else None
        )
        results = self._scorer.score_subgraph(
            papers,
            edges,
            preset=request.score_preset,
            custom_weights=custom,
            reference_year=_reference_year(subgraph.releases),
        )
        return {
            result.corpusid: NodeOKScore(
                total=result.total,
                display_score=result.display_score,
                preset=result.preset,
                retraction_factor=result.retraction_factor,
                active_signals=result.active_signals,
                missing_signals=result.missing_signals,
                breakdown=tuple(
                    ScoreSignalDetail(
                        signal=part.signal,
                        available=part.available,
                        raw=part.raw,
                        normalized=part.normalized,
                        assumed=part.assumed,
                        requested_weight=part.requested_weight,
                        weight_effective=part.weight_effective,
                        contribution=part.contribution,
                        explanation=part.explanation,
                    )
                    for part in result.breakdown
                ),
            )
            for result in results
        }


@dataclass(slots=True)
class _Cluster:
    parent: int | None
    members: list[str]


class _StageError(Exception):
    """Ends an optional stage. The text is our own, so it can be logged."""


@dataclass(frozen=True, slots=True)
class PreparedExploration:
    """Computed graph state ready for async cluster naming outside the compute slot."""

    request: GraphExploreRequest
    subgraph: Subgraph
    intents: Intents
    clustering: Clustering
    archetypes: Archetypes
    scores: Mapping[str, NodeOKScore]
    ranked: tuple[LoadedPaper, ...]
    layers: tuple[tuple[_Cluster, ...], ...]
    paths: Mapping[str, tuple[int, ...]]
    edges: tuple[GraphEdge, ...]
    naming_inputs: tuple[dict[int, ClusterNamingInput], ...]
    degraded: tuple[OptionalStage, ...]
    start: float


class GraphExplorePipeline:
    """Runs the stages in turn.

    An optional stage that fails or exceeds its entry in ``timeouts`` is left out, and the
    provenance lists it as degraded. An error of the loader, engine or scorer fails the request.
    """

    def __init__(
        self,
        loader: SubgraphLoader,
        *,
        expander: SemanticCandidateExpander | None = None,
        vectors: SubgraphVectorLookup | None = None,
        intents: IntentLoader | None = None,
        engine: ClusterEngine | None = None,
        archetypes: ArchetypeLoader | None = None,
        scorer: NodeScorer | None = None,
        namer: CachedClusterNamer | None = None,
        timeouts: Mapping[OptionalStage, float] | None = None,
    ) -> None:
        self._loader = loader
        self._expander = expander or NullSemanticCandidateExpander()
        self._intents = intents or NoIntents()
        self._engine = engine or NestedLeidenEngine()
        self._archetypes = archetypes or NoArchetypes()
        self._scorer = scorer or BaselineScorer()
        self._namer = namer or CachedClusterNamer()
        # Read both here, so that one without a declaration fails at once.
        reads_vectors = [self._engine.uses_vectors, self._scorer.uses_vectors]
        self._lookup = vectors if any(reads_vectors) else None
        stages = cast(tuple[OptionalStage, ...], get_args(OptionalStage))
        self._timeouts = {**dict.fromkeys(stages, STAGE_TIMEOUT), **(timeouts or {})}
        if not all(0 < seconds < inf for seconds in self._timeouts.values()):
            raise ValueError("timeouts must be positive and finite")

    @property
    def has_llm_namer(self) -> bool:
        """Whether a language-model summarizer is configured on the namer."""
        return self._namer.model_id is not None

    async def run(
        self,
        request: GraphExploreRequest,
        *,
        generate_labels: bool = False,
        use_label_cache: bool | None = None,
    ) -> GraphExploreResponse:
        """Explore the graph.

        ``generate_labels`` lets a language model improve the labels that the request asks for. That
        costs money, so it is the server's decision and no part of the request. ``use_label_cache``
        defaults to ``generate_labels`` so default runs stay pure c-TF-IDF, while callers can pass
        ``generate_labels=False, use_label_cache=True`` to serve cached LLM labels on rate limits.
        """
        cache_flag = generate_labels if use_label_cache is None else use_label_cache
        prepared = await self.prepare(request, rich_naming=(generate_labels or cache_flag))
        return await self.finish(
            prepared,
            generate_labels=generate_labels,
            use_label_cache=cache_flag,
        )

    async def prepare(
        self,
        request: GraphExploreRequest,
        *,
        rich_naming: bool = True,
    ) -> PreparedExploration:
        """Run ClickHouse loading, clustering, scoring, layout, and CPU-bound naming prep."""
        start = perf_counter()
        subgraph = _checked(request, await self._loader.load(request))
        degraded: list[OptionalStage] = []

        async def optional[T](stage: OptionalStage, work: Awaitable[T], without: T) -> T:
            try:
                async with asyncio.timeout(self._timeouts[stage]):
                    return await work
            except Exception as error:
                # Any other exception text can contain paper texts or upstream bodies.
                reason = str(error) if isinstance(error, _StageError) else type(error).__name__
                logger.warning("graph exploration: %s failed with %s", stage, reason)
                degraded.append(stage)
                return without

        subgraph = await optional("semantic_expansion", self._expand(request, subgraph), subgraph)
        subgraph = await optional("vectors", self._load_vectors(subgraph), subgraph)
        intents = await optional("intents", self._load_intents(subgraph), Intents())
        clustering = await self._engine.cluster(request, subgraph, intents)
        # Loaded after clustering, which must not see them.
        archetypes = await optional("archetypes", self._load_archetypes(subgraph), Archetypes())
        scores = await self._scorer.score(request, subgraph, archetypes)

        ranked, layers, paths, edges = await run_blocking(
            _prepare_layout, request, subgraph, intents, clustering, scores
        )
        naming_inputs: tuple[dict[int, ClusterNamingInput], ...] = ()
        if request.include_labels:
            use_rich = rich_naming and self.has_llm_namer
            documents = _cluster_documents(layers, ranked, archetypes, rich=use_rich)
            naming_inputs = tuple(
                await run_blocking(self._namer.prepare_inputs, documents, rich=use_rich)
            )
        return PreparedExploration(
            request=request,
            subgraph=subgraph,
            intents=intents,
            clustering=clustering,
            archetypes=archetypes,
            scores=scores,
            ranked=tuple(ranked),
            layers=tuple(tuple(layer) for layer in layers),
            paths=paths,
            edges=edges,
            naming_inputs=naming_inputs,
            degraded=tuple(degraded),
            start=start,
        )

    async def finish(
        self,
        prepared: PreparedExploration,
        *,
        generate_labels: bool = False,
        use_label_cache: bool = True,
        naming_budget: float | None = None,
    ) -> GraphExploreResponse:
        """Resolve cluster names (async I/O only) and assemble the response."""
        names = await self._resolve_names(
            prepared,
            generate=generate_labels,
            use_cache=use_label_cache,
            naming_budget=naming_budget,
        )
        return await run_blocking(
            _build_response,
            request=prepared.request,
            subgraph=prepared.subgraph,
            intents=prepared.intents,
            clustering=prepared.clustering,
            archetypes=prepared.archetypes,
            scores=prepared.scores,
            ranked=prepared.ranked,
            layers=prepared.layers,
            paths=prepared.paths,
            edges=prepared.edges,
            names=names,
            namer_model_id=self._namer.model_id,
            degraded=prepared.degraded,
            start=prepared.start,
        )

    async def _expand(self, request: GraphExploreRequest, subgraph: Subgraph) -> Subgraph:
        """Fill the room that citations left with the papers most similar to the seeds."""
        limit = request.semantic_expansion_limit
        full = len(subgraph.papers) >= request.max_nodes
        if limit == 0 or full or isinstance(self._expander, NullSemanticCandidateExpander):
            return subgraph
        model = _model(self._expander.model_id, used=True)
        if self._lookup is not None:
            other = _model(self._lookup.model_id, used=True)
            if model != other or model == UNKNOWN_MODEL:
                # Their cosines may not compare, for example while an index is rebuilt.
                raise _StageError(f"embedding model {model}, but the vector lookup has {other}")
        known = {paper.id for paper in subgraph.papers}.union(request.seeds)
        hits = await self._expander.expand(
            request.seeds,
            exclude=known,
            limit=limit,
            year_min=request.expansion_year_min,
            year_max=request.expansion_year_max,
        )
        novel = _novel(hits, known, limit)
        if not novel:
            return subgraph
        found = await self._loader.attach(request, subgraph, list(novel))
        merged = _merged(request, subgraph, found, novel)
        added = len(merged.papers) > len(subgraph.papers)
        return replace(merged, embedding_model=model) if added else merged

    async def _load_vectors(self, subgraph: Subgraph) -> Subgraph:
        if self._lookup is None or not subgraph.papers:
            return subgraph
        vectors = await self._lookup.get_vectors([paper.id for paper in subgraph.papers])
        if not vectors:
            return subgraph
        # A sum is finite only if all its terms are, and much faster than checking each of them.
        if len({len(vector) for vector in vectors.values()}) > 1 or not all(
            len(vector) and isfinite(sum(vector)) for vector in vectors.values()
        ):
            raise _StageError("empty, non-finite or differently long vectors")
        model = _model(self._lookup.model_id, used=True)
        return replace(subgraph, vectors=vectors, embedding_model=model)

    async def _load_intents(self, subgraph: Subgraph) -> Intents:
        if not subgraph.citations:
            return Intents()
        found = await self._intents.load(subgraph.citations)
        intents = _INTENTS.validate_python(found.by_citation)
        return Intents(_model(found.model, used=bool(intents)), intents)

    async def _load_archetypes(self, subgraph: Subgraph) -> Archetypes:
        if not subgraph.papers:
            return Archetypes()
        found = await self._archetypes.load(subgraph.papers)
        archetypes = _ARCHETYPES.validate_python(found.by_paper)
        return Archetypes(_model(found.model, used=bool(archetypes)), archetypes)

    async def _resolve_names(
        self,
        prepared: PreparedExploration,
        *,
        generate: bool,
        use_cache: bool,
        naming_budget: float | None = None,
    ) -> list[list[NamedCluster]]:
        if not prepared.request.include_labels:
            return [[UNNAMED] * len(layer) for layer in prepared.layers]
        named = await self._namer.name_prepared(
            prepared.naming_inputs,
            allow_llm=generate,
            use_cache=use_cache,
            budget=naming_budget,
        )
        return [[names[cluster_id] for cluster_id in range(len(names))] for names in named]


def _cluster_documents(
    layers: Sequence[Sequence[_Cluster]],
    papers: Sequence[LoadedPaper],
    archetypes: Archetypes,
    *,
    rich: bool = False,
) -> list[dict[int, ClusterDocuments]]:
    by_id = {paper.id: paper for paper in papers}
    roles = None if archetypes.model is None else archetypes.by_paper
    documents: list[dict[int, ClusterDocuments]] = []
    for layer in layers:
        layer_docs: dict[int, ClusterDocuments] = {}
        for cluster_id, cluster in enumerate(layer):
            if not rich:
                titles = tuple(
                    _excerpt(title) for member in cluster.members if (title := by_id[member].title)
                )
                layer_docs[cluster_id] = ClusterDocuments(
                    member_ids=tuple(cluster.members),
                    titles=titles,
                    evidence_tier="public_metadata",
                )
                continue
            evidences: list[PaperEvidence] = []
            titles_list: list[str] = []
            years: list[int] = []
            citations: list[int] = []
            for member in cluster.members:
                paper = by_id[member]
                if paper.year is not None:
                    years.append(paper.year)
                if paper.citation_count is not None:
                    citations.append(paper.citation_count)
                if paper.title:
                    excerpt = _excerpt(paper.title)
                    titles_list.append(excerpt)
                    evidences.append(
                        PaperEvidence(
                            id=paper.id,
                            title=excerpt,
                            year=paper.year,
                            citation_count=paper.citation_count,
                        )
                    )
            role_pairs = (
                tuple(sorted(_roles(cluster.members, roles).items())) if roles is not None else ()
            )
            layer_docs[cluster_id] = ClusterDocuments(
                member_ids=tuple(cluster.members),
                titles=tuple(titles_list),
                parent_id=cluster.parent,
                evidence_tier="public_metadata",
                papers=tuple(evidences),
                year_range=(min(years), max(years)) if years else None,
                citation_spread=(min(citations), max(citations)) if citations else None,
                archetype_counts=role_pairs,
            )
        documents.append(layer_docs)
    return documents


def _prepare_layout(
    request: GraphExploreRequest,
    subgraph: Subgraph,
    intents: Intents,
    clustering: Clustering,
    scores: Mapping[str, NodeOKScore],
) -> tuple[
    list[LoadedPaper], list[list[_Cluster]], dict[str, tuple[int, ...]], tuple[GraphEdge, ...]
]:
    ranked = sorted(
        subgraph.papers,
        key=lambda p: (-scores[p.id].total, not _measured(scores[p.id]), int(p.id)),
    )
    layers, paths = _layers(request, [paper.id for paper in ranked], clustering.paths)
    edges = _edges(subgraph, intents, clustering.weights)
    return ranked, layers, paths, edges


def _build_response(
    *,
    request: GraphExploreRequest,
    subgraph: Subgraph,
    intents: Intents,
    clustering: Clustering,
    archetypes: Archetypes,
    scores: Mapping[str, NodeOKScore],
    ranked: Sequence[LoadedPaper],
    layers: Sequence[Sequence[_Cluster]],
    paths: Mapping[str, tuple[int, ...]],
    edges: tuple[GraphEdge, ...],
    names: Sequence[Sequence[NamedCluster]],
    namer_model_id: str | None,
    degraded: tuple[OptionalStage, ...],
    start: float,
) -> GraphExploreResponse:
    roles = None if archetypes.model is None else archetypes.by_paper
    hierarchy = tuple(
        ClusterLayer(
            depth=depth,
            clusters=_summaries(layer, _bridges(depth, layer, edges, paths), names[depth], roles),
        )
        for depth, layer in enumerate(layers)
    )
    grouping = subgraph.grouping
    generated = any(name.label.label_source == "llm" for layer in names for name in layer)
    return GraphExploreResponse(
        provenance=GraphProvenance(
            releases=dict(subgraph.releases),
            duplicate_layer=grouping.layer if grouping else None,
            group_build=grouping.build if grouping else None,
            seed_nodes=_seed_nodes(request, subgraph),
            embedding_model=subgraph.embedding_model,
            intent_model=intents.model,
            archetype_model=archetypes.model,
            naming_model=_model(namer_model_id, used=True) if generated else None,
            clustering_method=request.clustering_method,
            clustering_engine=clustering.engine,
            nodes_truncated=subgraph.nodes_truncated,
            edges_truncated=subgraph.edges_truncated,
            semantic_candidates_added=sum(p.similarity is not None for p in ranked),
            degraded=degraded,
            elapsed_ms=(perf_counter() - start) * 1000,
        ),
        nodes=tuple(
            GraphNode(
                id=paper.id,
                discovery_source=_source(paper),
                hop=paper.hop,
                title=paper.title,
                year=paper.year,
                venue=paper.venue,
                citation_count=paper.citation_count,
                cluster_path=paths[paper.id],
                ok_score=scores[paper.id],
                archetype=archetypes.by_paper.get(paper.id),
            )
            for paper in ranked
        ),
        edges=edges,
        hierarchy=hierarchy,
    )


def _measured(score: NodeOKScore) -> bool:
    """Whether anything that counts was measured. If not, a total of 0 means unknown."""
    return any(detail.available and detail.requested_weight > 0 for detail in score.breakdown)


def _source(paper: LoadedPaper) -> DiscoverySource:
    if paper.hop == 0:
        return "seed"
    return "citation" if paper.similarity is None else "semantic_ann"


def _seed_nodes(request: GraphExploreRequest, subgraph: Subgraph) -> dict[str, str]:
    """Return the node of each seed that the store has."""
    if subgraph.grouping is not None:
        return dict(subgraph.grouping.seed_nodes)
    found = {paper.id for paper in subgraph.papers}
    return {seed: seed for seed in request.seeds if seed in found}


def _checked(request: GraphExploreRequest, subgraph: Subgraph) -> Subgraph:
    """Refuse a subgraph beyond the request's limits, and drop citations that cannot be drawn."""
    if len(subgraph.papers) > request.max_nodes or any(
        not 0 <= paper.hop <= request.k for paper in subgraph.papers
    ):
        raise ValueError("the loader exceeded the request's node or hop limit")
    seed_nodes = _seed_nodes(request, subgraph)
    if not seed_nodes.keys() <= set(request.seeds):
        raise ValueError("the loader mapped a paper that is no seed")
    starts = {paper.id for paper in subgraph.papers if paper.hop == 0}
    if starts != set(seed_nodes.values()):
        raise ValueError("the loader gave hop 0 to a paper that is no seed, or not to a seed")
    found = {paper.id for paper in subgraph.papers}
    if any(seed_nodes.get(seed) != seed for seed in found.intersection(request.seeds)):
        raise ValueError("the loader did not map a seed to itself although it is a node")
    citations = _drawable(subgraph.papers, subgraph.citations)
    if len(citations) > request.max_edges:
        raise ValueError("the loader exceeded the request's edge limit")
    papers = tuple(replace(paper, similarity=None) for paper in subgraph.papers)
    return replace(subgraph, papers=papers, citations=citations, vectors={}, embedding_model=None)


def _novel(hits: Iterable[object], known: Collection[str], limit: int) -> dict[str, float]:
    """Return the most similar papers that the graph lacks, best first, skipping invalid hits."""
    best: dict[str, float] = {}
    invalid = 0
    for hit in hits:
        try:
            paper, similarity = _HIT.validate_python(hit)
        except ValidationError:
            invalid += 1
            continue
        if paper not in known:
            best[paper] = max(similarity, best.get(paper, similarity))
    if invalid:
        logger.warning("graph exploration: skipped %d invalid semantic candidates", invalid)
    ranked = sorted(best.items(), key=lambda item: (-item[1], int(item[0])))
    return dict(ranked[:limit])


def _merged(
    request: GraphExploreRequest, subgraph: Subgraph, found: Subgraph, novel: Mapping[str, float]
) -> Subgraph:
    """Add the attached papers and citations as far as the request's limits allow."""
    papers, citations = _ATTACHED.validate_python((found.papers, found.citations))
    attached = {paper.id: paper for paper in papers}
    if len(attached) != len(papers) or not attached.keys() <= novel.keys():
        raise _StageError("a paper that the loader attached twice or that is no candidate")
    if found.nodes_truncated:
        subgraph = replace(subgraph, nodes_truncated=True)
    added = [
        replace(attached[paper], hop=1, similarity=similarity)
        for paper, similarity in novel.items()
        if paper in attached
    ]
    room = request.max_nodes - len(subgraph.papers)
    if len(added) > room:
        subgraph = replace(subgraph, nodes_truncated=True)
        added = added[:room]
    if not added:
        return subgraph
    papers = (*subgraph.papers, *added)
    citations = _drawable(papers, (*subgraph.citations, *citations))
    return replace(
        subgraph,
        papers=papers,
        citations=citations[: request.max_edges],
        edges_truncated=subgraph.edges_truncated
        or found.edges_truncated
        or len(citations) > request.max_edges,
    )


def _model(name: str | None, *, used: bool) -> str | None:
    """Return what the provenance states for a model, given whether its results were used."""
    return (name or "").strip() or (UNKNOWN_MODEL if used else None)


def _excerpt(text: str) -> str:
    """Cut a text at the last whole word that fits, or anywhere if it has no spaces."""
    if len(text) <= NAMING_TITLE or text[NAMING_TITLE].isspace():
        return text[:NAMING_TITLE]
    cut = text[:NAMING_TITLE]
    return cut.rsplit(maxsplit=1)[0] if any(map(str.isspace, cut)) else cut


def _drawable(
    papers: Sequence[LoadedPaper], citations: Sequence[LoadedCitation]
) -> tuple[LoadedCitation, ...]:
    """Keep one citation per pair of different papers, in the given order."""
    known = {paper.id for paper in papers}
    if len(known) != len(papers):
        raise ValueError("the loader returned a paper twice")
    kept: dict[Pair, LoadedCitation] = {}
    for citation in citations:
        pair = (citation.citing, citation.cited)
        if citation.citing == citation.cited or not known.issuperset(pair):
            continue
        if pair not in kept or citation.is_influential:
            kept[pair] = citation
    return tuple(kept.values())


def _layers(
    request: GraphExploreRequest, ranked: Sequence[str], labels: Mapping[str, tuple[int, ...]]
) -> tuple[list[list[_Cluster]], dict[str, tuple[int, ...]]]:
    """Number the clusters of each layer from 0, largest first, whatever labels the engine used.

    A cluster is a distinct prefix of the engine's paths, which makes the layers nested. Members
    keep the order of ``ranked``. A layer that splits no cluster of the one above is dropped.
    """
    if not ranked:
        return [], {}
    depths = {len(labels[paper]) for paper in ranked}
    if len(depths) != 1 or not 1 <= (depth := depths.pop()) <= request.layers:
        raise ValueError("the cluster engine returned an unexpected number of layers")
    layers: list[list[_Cluster]] = []
    paths: dict[str, tuple[int, ...]] = dict.fromkeys(ranked, ())
    for level in range(depth):
        groups: defaultdict[tuple[int, ...], list[str]] = defaultdict(list)
        for paper in ranked:
            groups[labels[paper][: level + 1]].append(paper)
        if layers and len(groups) == len(layers[-1]):
            continue
        layer: list[_Cluster] = []
        for members in sorted(groups.values(), key=lambda m: (-len(m), min(map(int, m)))):
            above = paths[members[0]]
            for paper in members:
                paths[paper] = (*paths[paper], len(layer))
            layer.append(_Cluster(above[-1] if above else None, members))
        layers.append(layer)
    return layers, paths


def _edges(
    subgraph: Subgraph, intents: Intents, weights: Mapping[Pair, float]
) -> tuple[GraphEdge, ...]:
    edges: list[GraphEdge] = []
    for citation in subgraph.citations:
        pair = (citation.citing, citation.cited)
        intent = intents.by_citation.get(pair)
        edges.append(
            GraphEdge(
                citing=citation.citing,
                cited=citation.cited,
                is_influential=citation.is_influential,
                intent_label=intent.label if intent else None,
                intent_confidence=intent.confidence if intent else None,
                weight=weights.get(pair, 1.0),
            )
        )
    return tuple(sorted(edges, key=lambda edge: (int(edge.citing), int(edge.cited))))


def _bridges(
    depth: int,
    layer: Sequence[_Cluster],
    edges: Collection[GraphEdge],
    paths: Mapping[str, tuple[int, ...]],
) -> list[tuple[ClusterBridge, ...]]:
    """Sum the citations between siblings. Those between cousins show up in a layer above."""
    counts: Counter[tuple[int, int]] = Counter()
    weights: defaultdict[tuple[int, int], float] = defaultdict(float)
    for edge in edges:
        a, b = paths[edge.citing][depth], paths[edge.cited][depth]
        if a != b and layer[a].parent == layer[b].parent:
            for pair in ((a, b), (b, a)):
                counts[pair] += 1
                weights[pair] += edge.weight
    bridges: list[list[ClusterBridge]] = [[] for _ in layer]
    for source, target in sorted(counts, key=lambda pair: (-weights[pair], pair)):
        bridges[source].append(
            ClusterBridge(
                target_cluster_id=target,
                edge_count=counts[source, target],
                weight=weights[source, target],
            )
        )
    return [tuple(found) for found in bridges]


def _summaries(
    layer: Sequence[_Cluster],
    bridges: Sequence[tuple[ClusterBridge, ...]],
    names: Sequence[NamedCluster],
    archetypes: Mapping[str, NodeArchetype] | None,
) -> tuple[ClusterSummary, ...]:
    return tuple(
        ClusterSummary(
            cluster_id=cluster_id,
            parent_id=cluster.parent,
            size=len(cluster.members),
            member_ids=tuple(cluster.members),
            representative_ids=tuple(cluster.members[:REPRESENTATIVES]),
            keyphrases=name.keyphrases,
            label=name.label.label,
            keyword_label=instant_label(name.keyphrases)
            if name.label.label_source == "llm"
            else None,
            long_label=name.label.long_label,
            summary=None,
            label_source=name.label.label_source,
            role_counts=None if archetypes is None else _roles(cluster.members, archetypes),
            bridges=bridges[cluster_id],
        )
        for cluster_id, (cluster, name) in enumerate(zip(layer, names, strict=True))
    )


def _roles(
    members: Sequence[str], archetypes: Mapping[str, NodeArchetype]
) -> dict[ArchetypeTag, int]:
    counts: Counter[ArchetypeTag] = Counter()
    for member in members:
        archetype = archetypes.get(member)
        if archetype is not None and not archetype.unsure:
            counts.update(archetype.main_tags)
    return dict(sorted(counts.items()))


def export_json_schema() -> dict[str, Any]:
    """Return what a client may send and will receive, to compare with its own types."""
    return {
        "request": GraphExploreRequest.model_json_schema(mode="validation"),
        "response": GraphExploreResponse.model_json_schema(mode="serialization"),
    }
