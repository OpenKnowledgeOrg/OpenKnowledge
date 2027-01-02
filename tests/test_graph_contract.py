"""The v1 exploration contract, and the pipeline that must always produce a valid response."""

import asyncio
import json
import random
from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import fields, replace
from itertools import pairwise
from typing import Any, Never, cast, get_args

import pytest
from pydantic import ValidationError

from openknowledge_contracts.graph import (
    ArchetypeTag,
    DuplicateLayer,
    GraphExploreRequest,
    GraphExploreResponse,
    GraphNode,
    NodeArchetype,
    NodeOKScore,
    ScoreSignalDetail,
)
from openknowledge_core.duplicates.projection import Layer
from services.graph.explore import (
    Archetypes,
    BaselineScorer,
    Clustering,
    DuplicateGrouping,
    GraphExplorePipeline,
    Intent,
    Intents,
    LoadedCitation,
    LoadedPaper,
    NestedLeidenEngine,
    SeedLoader,
    Subgraph,
    export_json_schema,
)
from services.graph.naming import CachedClusterNamer, ClusterLabel, ClusterNamingInput

REQUEST = GraphExploreRequest(seeds=("1", "6"))


def request(**changes: object) -> GraphExploreRequest:
    return GraphExploreRequest.model_validate_json(json.dumps({"seeds": ["1", "6"], **changes}))


# Two cliques of five papers, {1..5} on graphs and {6..10} on proteins, joined by 6 citing 5.
# Paper 11 cites nothing.
SUBGRAPH = Subgraph(
    papers=tuple(
        LoadedPaper(
            id=str(i),
            hop=0 if i in (1, 6) else 1,
            title=f"Graph neural networks, part {i}" if i <= 5 else f"Protein folding, part {i}",
            year=2020,
            citation_count=None if i == 11 else i * 10,
        )
        for i in range(1, 12)
    ),
    citations=(
        *(
            LoadedCitation(str(b), str(a), is_influential=a == 1)
            for start in (1, 6)
            for a in range(start, start + 5)
            for b in range(a + 1, start + 5)
        ),
        LoadedCitation("6", "5"),
        # Noise that a store can return: a repeat, a self-citation and a paper beyond the limit.
        LoadedCitation("6", "5", is_influential=True),
        LoadedCitation("3", "3"),
        LoadedCitation("3", "999"),
    ),
    releases={"s2": "2026-12-01", "openalex": None},
)


class Loader:
    def __init__(self, subgraph: Subgraph = SUBGRAPH) -> None:
        self.subgraph = subgraph

    async def load(self, request: GraphExploreRequest) -> Subgraph:
        return self.subgraph

    async def attach(
        self, request: GraphExploreRequest, subgraph: Subgraph, candidates: Sequence[str]
    ) -> Subgraph:
        """Paper 404 is not in the store. Each other candidate cites papers 1 and 2."""
        found = [candidate for candidate in candidates if candidate != "404"]
        return Subgraph(
            tuple(LoadedPaper(id=i, hop=3, title=f"Similar {i}") for i in found),
            tuple(LoadedCitation(i, cited) for i in found for cited in ("1", "2")),
        )


BAD_REQUESTS: tuple[dict[str, object], ...] = (
    {"schema_version": 2},
    {"seeds": []},
    {"seeds": ["1", "1"]},
    {"seeds": [1]},
    {"seeds": ["01"]},
    {"seeds": [str(i) for i in range(51)]},
    {"max_nodes": 1},
    {"max_nodes": 4097},
    {"max_edges": 20_001},
    {"k": 0},
    {"k": 4},
    {"k": "2"},
    {"layers": 5},
    {"clustering_method": "archetype"},
    {"include_labels": 1},
    {"semantic_expansion_limit": 501},
    {"semantic_expansion_limit": -1},
    {"expansion_year_min": 2021, "expansion_year_max": 2020},
    {"expansion_year_max": 10_000},
    # Not what the traversal does.
    {"frontier_selection": "citation_velocity"},
    # The server's decision.
    {"allow_llm_labels": True},
    {"unknown": True},
)


def test_request_defaults_and_bounds() -> None:
    assert request() == REQUEST
    assert (REQUEST.k, REQUEST.max_nodes, REQUEST.max_edges, REQUEST.layers) == (2, 500, 5000, 2)
    assert REQUEST.include_labels and REQUEST.frontier_selection == "corpusid"
    assert GraphExploreRequest.model_validate_json(REQUEST.model_dump_json()) == REQUEST
    for change in BAD_REQUESTS:
        with pytest.raises(ValidationError):
            request(**change)


def test_custom_weights_belong_to_the_custom_preset() -> None:
    assert request(score_preset="custom", custom_weights={"relevance": 2})
    for preset, weights in (
        ("custom", None),
        ("balanced", {"relevance": 1}),
        ("custom", {}),
        ("custom", {"relevance": 0}),
        ("custom", {"relevance": -1, "graph_authority": 2}),
        ("custom", {"relevance": float("nan")}),
        ("custom", {"relevance": 1e308, "graph_authority": 1e308}),
        ("custom", {"novelty": 1}),
    ):
        with pytest.raises(ValidationError):
            request(score_preset=preset, custom_weights=weights)


def test_fingerprint_pins_meaning_and_not_spelling() -> None:
    # A new value here invalidates stored fingerprints.
    assert REQUEST.fingerprint() == request(k=2, schema_version=1).fingerprint()
    assert len(REQUEST.fingerprint()) == 64
    one = request(score_preset="custom", custom_weights={"relevance": 1, "graph_authority": 0})
    two = request(score_preset="custom", custom_weights={"graph_authority": -0.0, "relevance": 1.0})
    assert one.fingerprint() == two.fingerprint()
    # A weight of zero is the same as none.
    three = request(score_preset="custom", custom_weights={"relevance": 1})
    assert one.fingerprint() == three.fingerprint()
    others = [request(k=1), request(seeds=["6", "1"]), request(include_labels=False), one]
    assert len({item.fingerprint() for item in [REQUEST, *others]}) == 5


class TwoLayerEngine:
    """Parts paper 11 from the two cliques, and then the cliques from each other."""

    uses_vectors = False

    async def cluster(
        self, request: GraphExploreRequest, subgraph: Subgraph, intents: Intents
    ) -> Clustering:
        return Clustering(
            "two-layers", {p.id: (int(p.id) // 11, (int(p.id) - 1) // 5) for p in subgraph.papers}
        )


async def explored() -> dict[str, Any]:
    response = await GraphExplorePipeline(Loader(), engine=TwoLayerEngine()).run(REQUEST)
    return json.loads(response.model_dump_json())


type Change = Callable[[dict[str, Any]], object]


def signal(data: dict[str, Any], name: str) -> dict[str, Any]:
    return next(d for d in data["nodes"][0]["ok_score"]["breakdown"] if d["signal"] == name)


def cluster(data: dict[str, Any], depth: int, position: int = 0) -> dict[str, Any]:
    return data["hierarchy"][depth]["clusters"][position]


CHANGES: dict[str, tuple[Change, str]] = {
    "version": (lambda d: d.update(schema_version=2), "schema_version"),
    "blank model": (lambda d: d["provenance"].update(intent_model=" "), "intent_model"),
    "unknown stage": (lambda d: d["provenance"].update(degraded=["scoring"]), "degraded"),
    "long label": (lambda d: cluster(d, 0).update(label="x" * 201), "label"),
    "long summary": (lambda d: cluster(d, 0).update(summary="x" * 1001), "summary"),
    "infinite score": (lambda d: d["nodes"][0]["ok_score"].update(total=float("inf")), "finite"),
    "retired archetype": (
        lambda d: d["nodes"][0].update(
            archetype={"main_tags": ["review"], "unsure": False, "model_version": None}
        ),
        "main_tags",
    ),
    "unmarked seed": (
        lambda d: next(n for n in d["nodes"] if n["hop"] == 0).update(discovery_source="citation"),
        "about a seed",
    ),
    "layer without a build": (
        lambda d: d["provenance"].update(duplicate_layer="work"),
        "go together",
    ),
    "build without a layer": (lambda d: d["provenance"].update(group_build=1), "go together"),
    "replaced seed without groups": (
        lambda d: d["provenance"]["seed_nodes"].update({"7": "6"}),
        "without duplicate groups",
    ),
    "seed shown apart from its node": (
        lambda d: d["provenance"].update(
            duplicate_layer="work", group_build=1, seed_nodes={"1": "1", "6": "6", "2": "6"}
        ),
        "leads to another node",
    ),
    "swapped seeds": (
        lambda d: d["provenance"].update(
            duplicate_layer="work", group_build=1, seed_nodes={"1": "6", "6": "1"}
        ),
        "leads to another node",
    ),
    "seed without its node": (lambda d: d["provenance"]["seed_nodes"].popitem(), "hop 0"),
    "wrong semantic count": (
        lambda d: d["provenance"].update(semantic_candidates_added=1),
        "semantic nodes",
    ),
    "repeated node": (lambda d: d["nodes"].append(d["nodes"][0]), "duplicate node"),
    "unknown endpoint": (lambda d: d["edges"][0].update(citing="999"), "edge endpoint"),
    "repeated edge": (lambda d: d["edges"].append(d["edges"][0]), "duplicate edge"),
    "self-citation": (lambda d: d["edges"][0].update(citing="1", cited="1"), "cites itself"),
    "confidence alone": (lambda d: d["edges"][0].update(intent_confidence=0.5), "without a label"),
    "short path": (lambda d: d["nodes"][0]["cluster_path"].pop(), "differ in length"),
    "missing layer": (lambda d: d["hierarchy"].pop(), "differ in length"),
    "layer order": (lambda d: d["hierarchy"].reverse(), "order of depth"),
    "unknown member": (
        lambda d: cluster(d, 0).update(
            member_ids=["999", *cluster(d, 0)["member_ids"][1:]], representative_ids=[]
        ),
        "not a node",
    ),
    "wrong size": (lambda d: cluster(d, 0).update(size=1), "size differs"),
    "other path": (lambda d: d["nodes"][0].update(cluster_path=[1, 0]), "another cluster_path"),
    "lost cluster": (lambda d: d["hierarchy"][1]["clusters"].pop(), "in no cluster"),
    "repeated cluster": (
        lambda d: d["hierarchy"][0]["clusters"].append(cluster(d, 0)),
        "duplicate cluster",
    ),
    "top parent": (lambda d: cluster(d, 0).update(parent_id=0), "first layer has a parent"),
    "unknown parent": (lambda d: cluster(d, 1).update(parent_id=7), "previous layer"),
    "no parent": (lambda d: cluster(d, 1).update(parent_id=None), "previous layer"),
    "other parent": (lambda d: cluster(d, 1).update(parent_id=1, bridges=[]), "outside the parent"),
    "outside representative": (
        lambda d: cluster(d, 0).update(representative_ids=["11"]),
        "representatives",
    ),
    "bridge to itself": (
        lambda d: cluster(d, 1)["bridges"][0].update(target_cluster_id=0),
        "distinct other",
    ),
    "bridge to a cousin": (
        lambda d: cluster(d, 1)["bridges"][0].update(target_cluster_id=2),
        "sibling",
    ),
    "signal in both lists": (
        lambda d: d["nodes"][0]["ok_score"]["missing_signals"].append("relevance"),
        "listed twice",
    ),
    "breakdown disagrees": (
        lambda d: signal(d, "relevance").update(
            available=False, normalized=None, weight_effective=0, contribution=0
        ),
        "breakdown disagrees",
    ),
    "no breakdown": (
        lambda d: d["nodes"][0]["ok_score"].update(breakdown=[]),
        "breakdown does not cover",
    ),
    "available without a value": (
        lambda d: signal(d, "relevance").update(normalized=None),
        "if and only if",
    ),
    "value of a missing signal": (
        lambda d: signal(d, "archetype_boost").update(normalized=0.5),
        "if and only if",
    ),
    "assumed value of a measured signal": (
        lambda d: signal(d, "relevance").update(assumed=0.5),
        "also has an assumed",
    ),
    "assumed value above 1": (
        lambda d: signal(d, "archetype_boost").update(assumed=1.5),
        "assumed",
    ),
    "retraction factor above 1": (
        lambda d: d["nodes"][0]["ok_score"].update(retraction_factor=1.5),
        "retraction_factor",
    ),
    "unreadable signal": (lambda d: signal(d, "relevance").update(signal="Open access"), "pattern"),
    "weight of a missing signal": (
        lambda d: signal(d, "archetype_boost").update(requested_weight=1, weight_effective=0.5),
        "without a value",
    ),
    "contribution of a missing signal": (
        lambda d: signal(d, "archetype_boost").update(requested_weight=1, contribution=0.5),
        "without a value",
    ),
    "weight of a switched-off signal": (
        lambda d: signal(d, "relevance").update(requested_weight=0),
        "switched-off",
    ),
    "contribution of a switched-off signal": (
        lambda d: signal(d, "relevance").update(requested_weight=0, weight_effective=0),
        "switched-off",
    ),
    "total above 1": (lambda d: d["nodes"][0]["ok_score"].update(total=1.01), "total"),
    "display score above 5": (
        lambda d: d["nodes"][0]["ok_score"].update(display_score=5.01),
        "display_score",
    ),
    "distant similar paper": (
        lambda d: next(n for n in d["nodes"] if n["hop"] == 1).update(
            discovery_source="semantic_ann", hop=2
        ),
        "one step away",
    ),
    "empty intent": (lambda d: d["edges"][0].update(intent_label=""), "intent_label"),
    "nodes without a hierarchy": (
        lambda d: (d["hierarchy"].clear(), [n["cluster_path"].clear() for n in d["nodes"]]),
        "both be empty",
    ),
    "hierarchy without nodes": (
        lambda d: (
            d["nodes"].clear(),
            d["edges"].clear(),
            d["provenance"]["seed_nodes"].clear(),
            d.update(hierarchy=[{"depth": 0, "clusters": []}]),
        ),
        "both be empty",
    ),
}


@pytest.mark.parametrize("name", CHANGES)
async def test_response_rejects(name: str) -> None:
    change, message = CHANGES[name]
    data = await explored()
    GraphExploreResponse.model_validate_json(json.dumps(data))
    change(data)
    with pytest.raises(ValidationError, match=message):
        GraphExploreResponse.model_validate_json(json.dumps(data))


async def test_a_reader_skips_fields_that_it_does_not_know() -> None:
    data = await explored()
    known = GraphExploreResponse.model_validate_json(json.dumps(data))
    score = data["nodes"][0]["ok_score"]
    for part in (data, data["provenance"], data["nodes"][0], score, cluster(data, 0)):
        part["added_later"] = 1
    assert GraphExploreResponse.model_validate_json(json.dumps(data)) == known


async def test_a_reader_accepts_a_signal_that_it_does_not_know() -> None:
    data = await explored()
    score = data["nodes"][0]["ok_score"]
    added = {**score["breakdown"][0], "signal": "open_access", "weight_effective": 0.0}
    score["breakdown"].append({**added, "contribution": 0.0})
    score["active_signals"].append("open_access")
    response = GraphExploreResponse.model_validate_json(json.dumps(data))
    assert response.nodes[0].ok_score.breakdown[-1].signal == "open_access"
    # Its values are still checked.
    score["breakdown"][-1]["normalized"] = None
    with pytest.raises(ValidationError, match="if and only if"):
        GraphExploreResponse.model_validate_json(json.dumps(data))


async def test_a_missing_signal_can_count_with_an_assumed_value_and_a_retraction_lowers_it() -> (
    None
):
    data = await explored()
    score = data["nodes"][0]["ok_score"]
    for name, value, weight in (
        ("relevance", 1.0, 0.4),
        ("graph_authority", 0.7, 0.4),
        ("archetype_boost", 0.5, 0.2),
    ):
        measured = name != "archetype_boost"
        signal(data, name).update(
            normalized=value if measured else None,
            assumed=None if measured else value,
            requested_weight=weight,
            weight_effective=weight,
            contribution=value * weight,
        )
    score.update(total=0.312, display_score=1.56, retraction_factor=0.4)
    read = GraphExploreResponse.model_validate_json(json.dumps(data)).nodes[0].ok_score
    assert sum(d.weight_effective for d in read.breakdown) == pytest.approx(1)
    assert read.retraction_factor is not None
    assert read.total == pytest.approx(
        sum(d.contribution for d in read.breakdown) * read.retraction_factor, rel=0, abs=1e-12
    )
    detail = next(d for d in read.breakdown if d.signal == "archetype_boost")
    assert (detail.available, detail.normalized, detail.assumed) == (False, None, 0.5)
    assert detail.signal in read.missing_signals


async def test_pipeline_without_any_model() -> None:
    response = await GraphExplorePipeline(Loader()).run(REQUEST)
    assert GraphExploreResponse.model_validate_json(response.model_dump_json()) == response
    made = response.provenance
    assert made.releases == {"s2": "2026-12-01", "openalex": None}
    assert (made.embedding_model, made.intent_model, made.archetype_model) == (None, None, None)
    # The requested method did not run, and the response says so.
    assert (made.clustering_method, made.clustering_engine) == (
        "hybrid_leiden",
        "nested-leiden-v1",
    )
    assert made.naming_model is None and made.degraded == ()

    # The clusters are too small to split again, so there is no second layer.
    (layer,) = response.hierarchy
    assert [set(c.member_ids) for c in layer.clusters] == [
        set(map(str, range(1, 6))),
        set(map(str, range(6, 11))),
        {"11"},
    ]
    assert layer.clusters[0].label.startswith("Graph Neural Networks")
    assert layer.clusters[1].label.startswith("Protein Folding")
    assert {c.label_source for c in layer.clusters} == {"ctfidf"}
    assert all(c.role_counts is None for c in layer.clusters)
    (bridge,) = layer.clusters[0].bridges
    assert (bridge.target_cluster_id, bridge.edge_count, bridge.weight) == (1, 1, 1.0)
    assert layer.clusters[1].bridges[0].target_cluster_id == 0

    assert len(response.edges) == 21
    joint = next(e for e in response.edges if (e.citing, e.cited) == ("6", "5"))
    assert joint.is_influential  # Either repeat may carry the mark.
    # Seeds and well-cited papers come first. A missing count hands its weight to relevance.
    assert response.nodes[0].id == layer.clusters[1].representative_ids[0] == "6"
    lone = next(node for node in response.nodes if node.id == "11").ok_score
    assert lone.active_signals == ("relevance",) and lone.total == 0.5
    assert lone.display_score == 2.5
    detail = lone.breakdown[0]
    assert (detail.signal, detail.requested_weight) == ("relevance", 0.5)
    assert (detail.weight_effective, detail.contribution) == (1, 0.5)
    assert all(detail.explanation for detail in lone.breakdown)


@pytest.mark.parametrize(
    "weights",
    [
        {"relevance": 0.1, "graph_authority": 0.2},
        {"relevance": 1e-300, "graph_authority": 1e300},
    ],
)
async def test_scores_stay_on_their_scale(weights: dict[str, float]) -> None:
    changed = request(score_preset="custom", custom_weights=weights)
    response = await GraphExplorePipeline(Loader()).run(changed)
    for score in (node.ok_score for node in response.nodes):
        assert sum(d.weight_effective for d in score.breakdown) == pytest.approx(1)
        assert sum(d.contribution for d in score.breakdown) == pytest.approx(score.total)
        assert score.display_score == pytest.approx(5 * score.total, abs=0.005)
    assert response.nodes[0].ok_score.total > 0


async def test_a_missing_signal_does_not_give_its_weight_to_signals_switched_off() -> None:
    # The baseline has no archetypes, and the request asks for nothing else.
    only = request(score_preset="custom", custom_weights={"archetype_boost": 1})
    response = await GraphExplorePipeline(Loader()).run(only)
    for score in (node.ok_score for node in response.nodes):
        assert score.total == 0
        assert all(d.weight_effective == d.contribution == 0 for d in score.breakdown)


async def test_result_does_not_depend_on_the_loader_order() -> None:
    backwards = Subgraph(SUBGRAPH.papers[::-1], SUBGRAPH.citations[::-1], SUBGRAPH.releases)
    first, second = [
        (await GraphExplorePipeline(Loader(s)).run(REQUEST)).model_dump(exclude={"provenance"})
        for s in (SUBGRAPH, backwards)
    ]
    assert first == second


async def test_pipeline_with_every_model() -> None:
    class IntentModel:
        async def load(self, citations: Sequence[LoadedCitation]) -> Intents:
            assert len(citations) == 21
            return Intents("intent-v1", {("6", "5"): Intent("background", 0.75)})

    class ArchetypeModel:
        async def load(self, papers: Sequence[LoadedPaper]) -> Archetypes:
            tags: tuple[ArchetypeTag, ...] = ("survey", "empirical")
            sure = NodeArchetype(main_tags=tags, unsure=False, model_version="a-v1")
            unsure = NodeArchetype(main_tags=("opinion",), unsure=True, model_version="a-v1")
            return Archetypes("archetype-v1", {"1": sure, "2": sure, "3": unsure})

    class Engine:
        uses_vectors = False

        async def cluster(
            self, request: GraphExploreRequest, subgraph: Subgraph, intents: Intents
        ) -> Clustering:
            assert intents.model == "intent-v1"
            # Labels of the second layer repeat under different parents.
            return Clustering(
                "leiden-test",
                {p.id: (int(p.id) // 6, int(p.id) % 2) for p in subgraph.papers},
                {("6", "5"): 0.25},
            )

    class Scorer:
        uses_vectors = False

        async def score(
            self, request: GraphExploreRequest, subgraph: Subgraph, archetypes: Archetypes
        ) -> Mapping[str, NodeOKScore]:
            assert archetypes.model == "archetype-v1"
            return {
                p.id: NodeOKScore(
                    total=int(p.id) / 100,
                    display_score=int(p.id) / 20,
                    preset=request.score_preset,
                    retraction_factor=None,
                    active_signals=("relevance",),
                    missing_signals=(),
                    breakdown=(
                        ScoreSignalDetail(
                            signal="relevance",
                            available=True,
                            raw=None,
                            normalized=int(p.id) / 100,
                            assumed=None,
                            requested_weight=1,
                            weight_effective=1,
                            contribution=int(p.id) / 100,
                            explanation="The number of the paper.",
                        ),
                    ),
                )
                for p in subgraph.papers
            }

    class Summarizer:
        model_id = "llm-v1"

        async def summarize(self, cluster_input: ClusterNamingInput) -> ClusterLabel:
            # The papers with the best scores lead.
            assert list(cluster_input.member_ids) == sorted(
                cluster_input.member_ids, key=int, reverse=True
            )
            return ClusterLabel(
                label=f"Generated {cluster_input.member_ids[0]}",
                long_label=f"Long name {cluster_input.member_ids[0]}",
                label_source="llm",
            )

    pipeline = GraphExplorePipeline(
        Loader(),
        intents=IntentModel(),
        engine=Engine(),
        archetypes=ArchetypeModel(),
        scorer=Scorer(),
        namer=CachedClusterNamer(Summarizer()),
    )
    response = await pipeline.run(request(clustering_method="leiden"), generate_labels=True)
    assert response.provenance.model_dump(exclude={"releases", "elapsed_ms"}) == {
        "duplicate_layer": None,
        "group_build": None,
        "seed_nodes": {"1": "1", "6": "6"},
        "embedding_model": None,
        "intent_model": "intent-v1",
        "archetype_model": "archetype-v1",
        "naming_model": "llm-v1",
        "clustering_method": "leiden",
        "clustering_engine": "leiden-test",
        "nodes_truncated": False,
        "edges_truncated": False,
        "semantic_candidates_added": 0,
        "degraded": (),
    }
    top, fine = response.hierarchy
    assert [c.size for c in top.clusters] == [6, 5] and len(fine.clusters) == 4
    first = next(c for c in top.clusters if "1" in c.member_ids)
    assert first.role_counts == {"empirical": 2, "survey": 2}
    assert next(c for c in top.clusters if "6" in c.member_ids).role_counts == {}
    assert (first.label, first.summary, first.label_source) == (
        f"Generated {first.member_ids[0]}",
        None,
        "llm",
    )
    assert first.long_label == f"Long name {first.member_ids[0]}" and first.keyword_label
    joint = next(e for e in response.edges if (e.citing, e.cited) == ("6", "5"))
    assert (joint.intent_label, joint.intent_confidence, joint.weight) == ("background", 0.75, 0.25)
    assert first.bridges[0].weight == 0.25
    # Unless the server switches them on, the same pipeline names no model.
    instant = await pipeline.run(request())
    assert instant.provenance.naming_model is None


class Expander:
    model_id: str | None = "granite-r2-v1"

    def __init__(self, *hits: tuple[str, float]) -> None:
        self.hits = hits
        self.calls: list[tuple[object, ...]] = []

    async def expand(
        self,
        seeds: Sequence[str],
        *,
        exclude: Collection[str],
        limit: int,
        year_min: int | None = None,
        year_max: int | None = None,
    ) -> tuple[tuple[str, float], ...]:
        assert set(exclude) == {paper.id for paper in SUBGRAPH.papers}
        self.calls.append((tuple(seeds), limit, year_min, year_max))
        return self.hits


async def test_semantic_expansion_adds_marked_papers() -> None:
    # Out of order, with a repeat, a seed, a paper that citations found and one the store lacks.
    expander = Expander(
        ("30", 0.5), ("20", 0.9), ("20", 0.4), ("1", 1.0), ("2", 0.95), ("404", 0.6)
    )
    pipeline = GraphExplorePipeline(Loader(), expander=expander)
    before = await pipeline.run(REQUEST)
    assert not expander.calls and before.provenance.semantic_candidates_added == 0
    assert before.provenance.embedding_model is None

    response = await pipeline.run(
        request(semantic_expansion_limit=10, expansion_year_min=2019, expansion_year_max=2024)
    )
    assert expander.calls == [(("1", "6"), 10, 2019, 2024)]
    source = {node.id: node.discovery_source for node in response.nodes}
    assert {i for i, name in source.items() if name == "seed"} == {"1", "6"}
    assert {i for i, name in source.items() if name == "semantic_ann"} == {"20", "30"}
    assert source["2"] == "citation" and len(source) == 13
    assert {node.hop for node in response.nodes if node.id in ("20", "30")} == {1}
    assert response.provenance.semantic_candidates_added == 2
    assert response.provenance.embedding_model == "granite-r2-v1"
    assert not response.provenance.nodes_truncated and not response.provenance.edges_truncated
    assert len(response.edges) == len(before.edges) + 4
    assert GraphExploreResponse.model_validate_json(response.model_dump_json()) == response


def similar(response: GraphExploreResponse) -> set[str]:
    return {node.id for node in response.nodes if node.discovery_source == "semantic_ann"}


async def test_known_and_repeated_papers_do_not_use_up_the_expansion_limit() -> None:
    expander = Expander(
        ("1", 1.0), ("2", 0.95), ("20", 0.9), ("20", 0.85), ("30", 0.8), ("40", 0.7)
    )
    response = await GraphExplorePipeline(Loader(), expander=expander).run(
        request(semantic_expansion_limit=2)
    )
    assert similar(response) == {"20", "30"}
    assert not response.provenance.nodes_truncated

    # Nothing new means that no embedding shaped the graph.
    response = await GraphExplorePipeline(Loader(), expander=Expander(("2", 0.9))).run(
        request(semantic_expansion_limit=2)
    )
    assert not similar(response) and response.provenance.embedding_model is None


async def test_invalid_candidates_are_skipped(caplog: pytest.LogCaptureFixture) -> None:
    broken: tuple[Any, ...] = (
        ("private-id", 0.99),
        ("020", 0.99),
        (20, 0.99),
        ("50", float("nan")),
        ("60", float("inf")),
        ("70", None),
        ("80",),
        None,
    )
    response = await GraphExplorePipeline(Loader(), expander=Expander(*broken, ("20", 0.5))).run(
        request(semantic_expansion_limit=1)
    )
    assert similar(response) == {"20"}
    assert "skipped 8 invalid" in caplog.text and "private-id" not in caplog.text


async def test_a_failed_attachment_leaves_the_citation_graph(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class Failing(Loader):
        async def attach(self, *args: object, **kwargs: object) -> Subgraph:
            raise ConnectionError("private text")

    class Returning(Loader):
        def __init__(self, paper: LoadedPaper, *citations: LoadedCitation) -> None:
            super().__init__()
            self.found = Subgraph((paper,), citations, nodes_truncated=True)

        async def attach(self, *args: object, **kwargs: object) -> Subgraph:
            return self.found

    paper = LoadedPaper(id="20", hop=1, title="private text")
    wrong: Any = None
    for loader in (
        Failing(),
        Returning(replace(paper, id="999")),
        Returning(replace(paper, citation_count=-1)),
        Returning(replace(paper, year=cast(Any, "2020"))),
        Returning(paper, LoadedCitation("20", "1", is_influential=wrong)),
    ):
        pipeline = GraphExplorePipeline(loader, expander=Expander(("20", 0.9)))
        response = await pipeline.run(request(semantic_expansion_limit=5))
        assert len(response.nodes) == 11 and not similar(response)
        assert not response.provenance.nodes_truncated
        assert response.provenance.embedding_model is None
        assert response.provenance.degraded == ("semantic_expansion",)
    assert "semantic_expansion failed with ConnectionError" in caplog.text
    assert "no candidate" in caplog.text and "private" not in caplog.text

    # What the store itself left out is reported.
    made = (
        await GraphExplorePipeline(Returning(paper), expander=Expander(("20", 0.9))).run(
            request(semantic_expansion_limit=5)
        )
    ).provenance
    assert made.nodes_truncated and made.semantic_candidates_added == 1 and not made.degraded


async def test_expansion_keeps_to_the_limits_and_reports_what_they_cut() -> None:
    expander = Expander(("20", 0.9), ("30", 0.8), ("40", 0.7))
    pipeline = GraphExplorePipeline(Loader(), expander=expander)

    async def added(**limits: int) -> tuple[set[str], int, bool, bool]:
        response = await pipeline.run(request(**limits))
        made = response.provenance
        found = {n.id for n in response.nodes if n.discovery_source == "semantic_ann"}
        assert len(found) == made.semantic_candidates_added
        return found, len(response.edges), made.nodes_truncated, made.edges_truncated

    # The expansion limit is what was asked for, so it cuts nothing.
    assert await added(semantic_expansion_limit=2) == ({"20", "30"}, 25, False, False)
    assert await added(semantic_expansion_limit=9, max_nodes=12) == ({"20"}, 23, True, False)
    # A full graph is not searched at all.
    calls = len(expander.calls)
    assert await added(semantic_expansion_limit=9, max_nodes=11) == (set(), 21, False, False)
    assert len(expander.calls) == calls
    assert await added(semantic_expansion_limit=1, max_edges=22) == ({"20"}, 22, False, True)
    # A candidate that the store lacks was not cut by the node limit.
    expander.hits = (("20", 0.9), ("404", 0.8))
    assert await added(semantic_expansion_limit=9, max_nodes=12) == ({"20"}, 23, False, False)


async def test_truncation_by_the_loader_is_reported() -> None:
    cut = replace(SUBGRAPH, nodes_truncated=True, edges_truncated=True)
    made = (await GraphExplorePipeline(Loader(cut)).run(REQUEST)).provenance
    assert made.nodes_truncated and made.edges_truncated


async def test_vectors_of_all_papers_reach_the_engine_and_scorer() -> None:
    seen: list[Mapping[str, Sequence[float]]] = []

    class Vectors:
        model_id: str | None = "granite-r2-v1"

        async def get_vectors(self, corpusids: Sequence[str]) -> Mapping[str, Sequence[float]]:
            assert len(corpusids) == 12
            return {"1": (1.0, 0.0), "20": (0.6, 0.8)}

    class Engine(NestedLeidenEngine):
        uses_vectors = True

        async def cluster(
            self, request: GraphExploreRequest, subgraph: Subgraph, intents: Intents
        ) -> Clustering:
            seen.append(subgraph.vectors)
            return await super().cluster(request, subgraph, intents)

    class Scorer(BaselineScorer):
        uses_vectors = True

        async def score(
            self, request: GraphExploreRequest, subgraph: Subgraph, archetypes: Archetypes
        ) -> Mapping[str, NodeOKScore]:
            seen.append(subgraph.vectors)
            assert {p.id: p.similarity for p in subgraph.papers if p.similarity} == {"20": 0.9}
            return await super().score(request, subgraph, archetypes)

    pipeline = GraphExplorePipeline(
        Loader(),
        expander=Expander(("20", 0.9)),
        vectors=Vectors(),
        engine=Engine(),
        scorer=Scorer(),
    )
    response = await pipeline.run(request(semantic_expansion_limit=1))
    assert seen == [{"1": (1.0, 0.0), "20": (0.6, 0.8)}] * 2
    assert response.provenance.embedding_model == "granite-r2-v1"


async def test_provenance_names_the_embedding_model_only_if_vectors_were_used() -> None:
    class Vectors:
        def __init__(self, model_id: str | None, *found: str) -> None:
            self.model_id = model_id
            self.found = found
            self.calls = 0

        async def get_vectors(self, corpusids: Sequence[str]) -> Mapping[str, Sequence[float]]:
            self.calls += 1
            return dict.fromkeys(self.found, (1.0, 0.0))

    class Scorer(BaselineScorer):
        uses_vectors = True

    async def model(vectors: Vectors, scorer: BaselineScorer) -> str | None:
        pipeline = GraphExplorePipeline(Loader(), vectors=vectors, scorer=scorer)
        return (await pipeline.run(REQUEST)).provenance.embedding_model

    assert await model(Vectors("granite-r2-v1", "1"), Scorer()) == "granite-r2-v1"
    assert await model(Vectors(None, "1"), Scorer()) == "unknown"
    assert await model(Vectors("granite-r2-v1"), Scorer()) is None
    # Neither the default engine nor the baseline reads vectors.
    unread = Vectors("granite-r2-v1", "1")
    assert await model(unread, BaselineScorer()) is None and unread.calls == 0


async def test_expansion_with_another_embedding_model_is_skipped(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class Vectors:
        model_id: str | None = "granite-r3"

        async def get_vectors(self, corpusids: Sequence[str]) -> Mapping[str, Sequence[float]]:
            return {"1": (1.0, 0.0)}

    class Scorer(BaselineScorer):
        uses_vectors = True

    expander = Expander(("20", 0.9))
    changed = request(semantic_expansion_limit=1)
    pipeline = GraphExplorePipeline(Loader(), expander=expander, vectors=Vectors(), scorer=Scorer())
    response = await pipeline.run(changed)
    assert not expander.calls and not similar(response)
    assert response.provenance.embedding_model == "granite-r3"
    assert response.provenance.degraded == ("semantic_expansion",)
    assert "granite-r2-v1, but the vector lookup has granite-r3" in caplog.text
    # Vectors that nothing reads cannot disagree.
    response = await GraphExplorePipeline(Loader(), expander=expander, vectors=Vectors()).run(
        changed
    )
    assert similar(response) == {"20"} and not response.provenance.degraded


def test_every_engine_and_scorer_must_state_whether_it_reads_vectors() -> None:
    class Undeclared:
        async def cluster(self, *args: object) -> Clustering: ...

        async def score(self, *args: object) -> Mapping[str, NodeOKScore]: ...

    undeclared: Any = Undeclared()
    for part in ("engine", "scorer"):
        with pytest.raises(AttributeError, match="uses_vectors"):
            GraphExplorePipeline(Loader(), **{part: undeclared})


async def test_a_model_without_a_name_is_still_reported() -> None:
    class Unnamed:
        async def load(self, citations: Sequence[LoadedCitation]) -> Intents:
            return Intents(" ", {("6", "5"): Intent("background")})

    class UnnamedArchetypes:
        async def load(self, papers: Sequence[LoadedPaper]) -> Archetypes:
            tagged = NodeArchetype(main_tags=("survey",), unsure=False, model_version=None)
            return Archetypes(None, {"1": tagged})

    response = await GraphExplorePipeline(
        Loader(), intents=Unnamed(), archetypes=UnnamedArchetypes()
    ).run(REQUEST)
    made = response.provenance
    assert (made.intent_model, made.archetype_model) == ("unknown", "unknown")
    assert response.hierarchy[0].clusters[0].role_counts == {"survey": 1}


class Hanging:
    """Stands in for every optional part and never answers."""

    model_id: str | None = "granite-r2-v1"

    async def hang(self, *args: object, **kwargs: object) -> Never:
        await asyncio.sleep(60)
        raise AssertionError

    load = expand = get_vectors = hang


class VectorScorer(BaselineScorer):
    uses_vectors = True


async def test_optional_stages_time_out_one_by_one() -> None:
    hanging = Hanging()
    pipeline = GraphExplorePipeline(
        Loader(),
        expander=hanging,
        vectors=hanging,
        intents=hanging,
        archetypes=hanging,
        scorer=VectorScorer(),
        timeouts={"semantic_expansion": 0.01, "vectors": 0.01, "intents": 0.01, "archetypes": 0.01},
    )
    async with asyncio.timeout(5):
        response = await pipeline.run(request(semantic_expansion_limit=1))
    assert len(response.nodes) == 11
    assert response.provenance.degraded == (
        "semantic_expansion",
        "vectors",
        "intents",
        "archetypes",
    )
    for seconds in (0, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="timeouts"):
            GraphExplorePipeline(Loader(), timeouts={"intents": seconds})


async def test_cancelling_the_request_is_no_stage_failure() -> None:
    pipeline = GraphExplorePipeline(Loader(), intents=Hanging(), timeouts={"intents": 60})
    task = asyncio.create_task(pipeline.run(REQUEST))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


async def test_an_empty_graph_asks_no_model() -> None:
    hanging = Hanging()
    empty = Loader(Subgraph(()))
    pipeline = GraphExplorePipeline(
        empty, vectors=hanging, intents=hanging, archetypes=hanging, scorer=VectorScorer()
    )
    async with asyncio.timeout(1):
        assert (await pipeline.run(REQUEST)).provenance.degraded == ()


async def test_failing_optional_models_degrade_to_none() -> None:
    class FailingIntents:
        async def load(self, citations: Sequence[LoadedCitation]) -> Intents:
            raise ConnectionError

    class FailingArchetypes:
        async def load(self, papers: Sequence[LoadedPaper]) -> Archetypes:
            raise ConnectionError

    class FailingExpander(Expander):
        async def expand(self, *args: object, **kwargs: object) -> tuple[tuple[str, float], ...]:
            raise ConnectionError

    class FailingVectors:
        model_id: str | None = "granite-r2-v1"

        async def get_vectors(self, corpusids: Sequence[str]) -> Mapping[str, Sequence[float]]:
            raise ConnectionError

    class Scorer(BaselineScorer):
        uses_vectors = True

    response = await GraphExplorePipeline(
        Loader(),
        scorer=Scorer(),
        expander=FailingExpander(),
        vectors=FailingVectors(),
        intents=FailingIntents(),
        archetypes=FailingArchetypes(),
    ).run(request(semantic_expansion_limit=5))
    assert len(response.nodes) == 11 and response.provenance.semantic_candidates_added == 0
    assert response.provenance.embedding_model is None
    assert response.provenance.intent_model is None
    assert response.provenance.archetype_model is None
    assert len(response.provenance.degraded) == 4
    assert all(node.archetype is None for node in response.nodes)


async def test_malformed_model_results_drop_only_their_stage() -> None:
    class Overconfident:
        async def load(self, citations: Sequence[LoadedCitation]) -> Intents:
            return Intents("intent-v1", {("6", "5"): Intent("background", 1.5)})

    class UnknownRole:
        async def load(self, papers: Sequence[LoadedPaper]) -> Archetypes:
            tagged = NodeArchetype.model_construct(
                main_tags=("poetry",), unsure=False, model_version=None
            )
            return Archetypes("archetype-v1", {"1": tagged})

    response = await GraphExplorePipeline(
        Loader(), intents=Overconfident(), archetypes=UnknownRole()
    ).run(REQUEST)
    made = response.provenance
    assert made.degraded == ("intents", "archetypes")
    assert (made.intent_model, made.archetype_model) == (None, None)
    assert all(edge.intent_label is None for edge in response.edges)


@pytest.mark.parametrize(
    "found",
    [
        {"1": (1.0, float("nan"))},
        {"1": (float("inf"), float("-inf"))},
        {"1": (1.0, 0.0), "5": (1.0,)},
        {"1": ()},
    ],
)
async def test_unusable_vectors_are_not_passed_on(found: dict[str, tuple[float, ...]]) -> None:
    class Vectors:
        model_id: str | None = "granite-r2-v1"

        async def get_vectors(self, corpusids: Sequence[str]) -> Mapping[str, Sequence[float]]:
            return found

    pipeline = GraphExplorePipeline(Loader(), scorer=VectorScorer(), vectors=Vectors())
    made = (await pipeline.run(REQUEST)).provenance
    assert made.degraded == ("vectors",) and made.embedding_model is None


async def test_seeds_alone_no_papers_and_no_labels() -> None:
    response = await GraphExplorePipeline(SeedLoader()).run(REQUEST)
    assert [node.id for node in response.nodes] == ["1", "6"]
    assert {c.label for layer in response.hierarchy for c in layer.clusters} == {""}
    empty = await GraphExplorePipeline(Loader(Subgraph(()))).run(REQUEST)
    assert (empty.nodes, empty.edges, empty.hierarchy) == ((), (), ())
    assert empty.provenance.seed_nodes == {}
    quiet = await GraphExplorePipeline(Loader()).run(
        request(include_labels=False), generate_labels=True
    )
    assert {(c.label, c.keyphrases) for x in quiet.hierarchy for c in x.clusters} == {("", ())}


@pytest.mark.parametrize("limits", [{"max_nodes": 10}, {"max_edges": 20}])
async def test_a_loader_beyond_the_limits_is_an_error(limits: dict[str, int]) -> None:
    with pytest.raises(ValueError, match="limit"):
        await GraphExplorePipeline(Loader()).run(request(**limits))


async def test_a_hop_outside_the_request_is_an_error() -> None:
    for hop in (-1, 3):
        papers = (*SUBGRAPH.papers[:-1], replace(SUBGRAPH.papers[-1], hop=hop))
        with pytest.raises(ValueError, match="hop limit"):
            await GraphExplorePipeline(Loader(replace(SUBGRAPH, papers=papers))).run(REQUEST)


@pytest.mark.parametrize("depth", [0, 3])
async def test_an_engine_must_return_the_requested_layers(depth: int) -> None:
    class Engine(NestedLeidenEngine):
        async def cluster(
            self, request: GraphExploreRequest, subgraph: Subgraph, intents: Intents
        ) -> Clustering:
            return Clustering("broken", {p.id: (0,) * depth for p in subgraph.papers})

    with pytest.raises(ValueError, match="number of layers"):
        await GraphExplorePipeline(Loader(), engine=Engine()).run(REQUEST)


def grouped(seed_nodes: Mapping[str, str]) -> Subgraph:
    """Two versions of a work, listings 6 and 9, share the node 6."""
    papers = tuple(paper for paper in SUBGRAPH.papers if paper.id != "9")
    return replace(SUBGRAPH, papers=papers, grouping=DuplicateGrouping("work", 7, seed_nodes))


async def test_a_seed_is_shown_as_the_paper_that_represents_its_group() -> None:
    def pipeline_for(seed_nodes: Mapping[str, str]) -> GraphExplorePipeline:
        return GraphExplorePipeline(Loader(grouped(seed_nodes)))

    response = await pipeline_for({"1": "1", "6": "6", "9": "6"}).run(
        request(seeds=["9", "1", "6", "404"])
    )
    assert {node.id for node in response.nodes if node.hop == 0} == {"1", "6"}
    made = response.provenance
    assert (made.duplicate_layer, made.group_build) == ("work", 7)
    # Both versions of the work lead to its node. The store lacks paper 404.
    assert made.seed_nodes == {"1": "1", "6": "6", "9": "6"}
    assert GraphExploreResponse.model_validate_json(response.model_dump_json()) == response
    # Nobody asked for paper 6 itself.
    response = await pipeline_for({"1": "1", "9": "6"}).run(request(seeds=["1", "9"]))
    assert response.provenance.seed_nodes == {"1": "1", "9": "6"}
    assert next(node for node in response.nodes if node.id == "6").discovery_source == "seed"
    # The contract cannot import the layers of the duplicate groups.
    assert get_args(DuplicateLayer) == get_args(Layer.__value__)


@pytest.mark.parametrize(
    ("seeds", "seed_nodes", "message"),
    [
        (["1", "9"], {"1": "1"}, "gave hop 0"),  # Paper 6 is at hop 0 for no reason.
        (["1", "9"], {"1": "1", "9": "8"}, "gave hop 0"),  # Paper 8 is at hop 1.
        (["1", "9"], {"1": "1", "7": "6"}, "mapped a paper"),  # Nobody asked for paper 7.
        (["1", "9", "404"], {"1": "1", "9": "6", "404": "404"}, "gave hop 0"),  # Not a node.
        (["1", "6", "9"], {"1": "1", "9": "6"}, "to itself"),  # Nor is paper 6 a mapped seed.
        (["1", "6"], {"1": "6", "6": "1"}, "to itself"),
        (["1", "2", "9"], {"1": "1", "9": "6", "2": "6"}, "to itself"),  # Paper 2 is a node too.
    ],
)
async def test_a_seed_map_that_differs_from_the_nodes_is_an_error(
    seeds: list[str], seed_nodes: dict[str, str], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        await GraphExplorePipeline(Loader(grouped(seed_nodes))).run(request(seeds=seeds))


async def test_a_measured_zero_ranks_before_an_unknown_score_and_citations_break_no_tie() -> None:
    def scored(paper: LoadedPaper) -> NodeOKScore:
        # Only relevance counts. The seed and paper 30 have it, but it is 0.
        known = paper.id in ("1", "30")
        details = tuple(
            ScoreSignalDetail(
                signal=name,
                available=available,
                raw=None,
                normalized=0.0 if available else None,
                assumed=None,
                requested_weight=weight,
                weight_effective=0,
                contribution=0,
                explanation="",
            )
            for name, available, weight in (("relevance", known, 1), ("graph_authority", True, 0))
        )
        return NodeOKScore(
            total=0,
            display_score=0,
            preset="custom",
            retraction_factor=None,
            active_signals=tuple(d.signal for d in details if d.available),
            missing_signals=tuple(d.signal for d in details if not d.available),
            breakdown=details,
        )

    class Scorer(BaselineScorer):
        async def score(
            self, request: GraphExploreRequest, subgraph: Subgraph, archetypes: Archetypes
        ) -> Mapping[str, NodeOKScore]:
            return {paper.id: scored(paper) for paper in subgraph.papers}

    papers = tuple(
        LoadedPaper(id=paper, hop=0 if paper == "1" else 1, citation_count=count)
        for paper, count in (("20", 999), ("3", 5), ("30", 1), ("1", 0))
    )
    citations = tuple(LoadedCitation(paper.id, "1") for paper in papers[:-1])
    response = await GraphExplorePipeline(Loader(Subgraph(papers, citations)), scorer=Scorer()).run(
        request(seeds=["1"])
    )
    assert [node.id for node in response.nodes] == ["1", "30", "3", "20"]
    assert response.hierarchy[0].clusters[0].representative_ids == ("1", "30", "3", "20")


async def test_leiden_finds_planted_communities_in_any_order() -> None:
    """20 groups of 200 papers, 14,000 citations within them and 6,000 between any two papers.

    This is the largest request. The response checks that the layers are nested and complete.
    """
    rng = random.Random(1)
    papers = [str(i) for i in range(1, 4097)]
    groups = [papers[i * 200 : (i + 1) * 200] for i in range(20)]
    pairs: set[tuple[str, ...]] = set()
    while len(pairs) < 14_000:
        pairs.add(tuple(rng.sample(rng.choice(groups), 2)))
    while len(pairs) < 20_000:
        pairs.add(tuple(rng.sample(papers, 2)))
    nodes = [LoadedPaper(id=i, hop=0 if i == "1" else 1) for i in papers]
    citations = [LoadedCitation(citing, cited) for citing, cited in sorted(pairs)]

    async def run() -> GraphExploreResponse:
        return await GraphExplorePipeline(Loader(Subgraph(tuple(nodes), tuple(citations)))).run(
            request(seeds=["1"], max_nodes=4096, max_edges=20_000, layers=4)
        )

    response = await run()
    first = response.hierarchy[0]
    assert max(c.size for c in first.clusters) < 400
    home = {paper: i for i, group in enumerate(groups) for paper in group}
    kept = sum(
        max(Counter(home.get(paper) for paper in c.member_ids).values()) for c in first.clusters
    )
    assert kept > 0.8 * 4096
    # Every layer is worth showing, and the answer stays small enough for ok-app.
    counts = [len(layer.clusters) for layer in response.hierarchy]
    assert len(counts) > 1 and max(counts) <= 200
    assert all(finer >= 1.25 * coarser for coarser, finer in pairwise(counts))
    rng.shuffle(nodes)
    rng.shuffle(citations)
    assert (await run()).model_dump(exclude={"provenance"}) == response.model_dump(
        exclude={"provenance"}
    )


async def test_small_parts_join_a_neighbour_and_papers_without_links_share_a_cluster() -> None:
    # Leiden halves the chain 1 to 4. Papers 5 and 6 are linked to each other only, 7 to none.
    graph = Subgraph(
        tuple(LoadedPaper(id=str(i), hop=0 if i == 1 else 1) for i in range(1, 8)),
        tuple(LoadedCitation(*pair) for pair in (("2", "1"), ("3", "2"), ("4", "3"), ("6", "5"))),
    )
    (layer,) = (await GraphExplorePipeline(Loader(graph)).run(request(seeds=["1"]))).hierarchy
    assert [set(c.member_ids) for c in layer.clusters] == [set("1234"), set("567")]


async def test_a_layer_that_splits_no_cluster_is_left_out() -> None:
    class Engine(NestedLeidenEngine):
        async def cluster(
            self, request: GraphExploreRequest, subgraph: Subgraph, intents: Intents
        ) -> Clustering:
            # The second layer only renames the first, and the last one splits it.
            return Clustering(
                "repeating",
                {p.id: (int(p.id) // 6, 5, int(p.id) % 2) for p in subgraph.papers},
            )

    response = await GraphExplorePipeline(Loader(), engine=Engine()).run(request(layers=3))
    assert [len(layer.clusters) for layer in response.hierarchy] == [2, 4]
    assert all(len(node.cluster_path) == 2 for node in response.nodes)


def test_a_loaded_paper_holds_nothing_that_the_response_does_not_show() -> None:
    # Such as an abstract, which public search can hide and which naming would pass on.
    assert {field.name for field in fields(LoadedPaper)} - {"similarity"} <= set(
        GraphNode.model_fields
    )


async def test_names_come_from_whole_words() -> None:
    seen: list[str] = []

    class Summarizer:
        model_id = "llm-v1"

        async def summarize(self, cluster_input: ClusterNamingInput) -> ClusterLabel:
            seen.extend(cluster_input.titles)
            return ClusterLabel(label="Generated", label_source="llm")

    async def read(text: str) -> str:
        seen.clear()
        papers = tuple(LoadedPaper(id=seed, hop=0, title=text) for seed in REQUEST.seeds)
        citations = (LoadedCitation("6", "1"),)
        await GraphExplorePipeline(
            Loader(Subgraph(papers, citations)), namer=CachedClusterNamer(Summarizer())
        ).run(request(layers=1), generate_labels=True)
        # Identical titles are deduplicated before reaching the summarizer.
        assert len(seen) == 1
        return seen[0]

    assert await read("x" * 395 + " photosynthesis") == "x" * 395
    assert await read("x" * 395 + " leaf photosynthesis") == "x" * 395 + " leaf"
    assert await read("x" * 500) == "x" * 400


def test_json_schema_describes_the_wire_format() -> None:
    schema = export_json_schema()
    json.dumps(schema)
    assert schema["request"]["required"] == ["seeds"]
    assert set(schema["response"]["required"]) == {
        "schema_version",
        "provenance",
        "nodes",
        "edges",
        "hierarchy",
    }
    tags = schema["response"]["$defs"]["NodeArchetype"]["properties"]["main_tags"]["items"]["enum"]
    assert tags == list(cast(tuple[str, ...], get_args(ArchetypeTag))) and len(tags) == 9
    # Only requests refuse unknown fields.
    assert schema["request"]["additionalProperties"] is False
    assert "additionalProperties" not in schema["response"]
