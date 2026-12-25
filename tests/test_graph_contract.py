"""The v1 exploration contract, and the pipeline that must always produce a valid response."""

import json
from collections.abc import Callable, Mapping, Sequence
from typing import Any, cast, get_args

import pytest
from pydantic import ValidationError

from openknowledge_contracts.graph import (
    ArchetypeTag,
    GraphExploreRequest,
    GraphExploreResponse,
    NodeArchetype,
    NodeOKScore,
)
from services.graph.explore import (
    Archetypes,
    Clustering,
    GraphExplorePipeline,
    Intent,
    Intents,
    LoadedCitation,
    LoadedPaper,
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
    {"unknown": True},
)


def test_request_defaults_and_bounds() -> None:
    assert request() == REQUEST
    assert (REQUEST.k, REQUEST.max_nodes, REQUEST.max_edges, REQUEST.layers) == (2, 500, 5000, 2)
    assert REQUEST.include_labels and not REQUEST.allow_llm_labels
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
    others = [request(k=1), request(seeds=["6", "1"]), request(allow_llm_labels=True), one]
    assert len({item.fingerprint() for item in [REQUEST, *others]}) == 5


async def explored() -> dict[str, Any]:
    response = await GraphExplorePipeline(Loader()).run(REQUEST)
    return json.loads(response.model_dump_json())


type Change = Callable[[dict[str, Any]], object]


def cluster(data: dict[str, Any], depth: int, position: int = 0) -> dict[str, Any]:
    return data["hierarchy"][depth]["clusters"][position]


CHANGES: dict[str, tuple[Change, str]] = {
    "version": (lambda d: d.update(schema_version=2), "schema_version"),
    "extra field": (lambda d: d["nodes"][0].update(score=1), "Extra inputs"),
    "infinite score": (lambda d: d["nodes"][0]["ok_score"].update(total=float("inf")), "finite"),
    "retired archetype": (
        lambda d: d["nodes"][0].update(
            archetype={"main_tags": ["review"], "unsure": False, "model_version": None}
        ),
        "main_tags",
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
        lambda d: d["nodes"][0]["ok_score"]["breakdown"][0].update(available=False),
        "breakdown disagrees",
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


async def test_pipeline_without_any_model() -> None:
    response = await GraphExplorePipeline(Loader()).run(REQUEST)
    assert GraphExploreResponse.model_validate_json(response.model_dump_json()) == response
    made = response.provenance
    assert made.releases == {"s2": "2026-12-01", "openalex": None}
    assert (made.embedding_model, made.intent_model, made.archetype_model) == (None, None, None)
    # The requested method did not run, and the response says so.
    assert (made.clustering_method, made.clustering_engine) == (
        "hybrid_leiden",
        "label-propagation-v1",
    )
    assert made.naming_model is None

    top, fine = response.hierarchy
    assert [c.size for c in top.clusters] == [10, 1]
    assert [set(c.member_ids) for c in fine.clusters] == [
        set(map(str, range(1, 6))),
        set(map(str, range(6, 11))),
        {"11"},
    ]
    assert [c.parent_id for c in fine.clusters] == [0, 0, 1]
    assert fine.clusters[0].label.startswith("Graph Neural Networks")
    assert fine.clusters[1].label.startswith("Protein Folding")
    assert {c.label_source for c in fine.clusters} == {"ctfidf"}
    assert all(c.role_counts is None for c in fine.clusters)
    (bridge,) = fine.clusters[0].bridges
    assert (bridge.target_cluster_id, bridge.edge_count, bridge.weight) == (1, 1, 1.0)
    assert fine.clusters[1].bridges[0].target_cluster_id == 0

    assert len(response.edges) == 21
    joint = next(e for e in response.edges if (e.citing, e.cited) == ("6", "5"))
    assert joint.is_influential  # Either repeat may carry the mark.
    # Seeds and well-cited papers come first. A missing count hands its weight to relevance.
    assert response.nodes[0].id == fine.clusters[1].representative_ids[0] == "6"
    lone = next(node for node in response.nodes if node.id == "11").ok_score
    assert lone.active_signals == ("relevance",) and lone.total == 0.5
    assert {detail.signal: detail.weight_effective for detail in lone.breakdown}["relevance"] == 1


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
        async def cluster(
            self, request: GraphExploreRequest, subgraph: Subgraph, intents: Intents
        ) -> Clustering:
            assert intents.model == "intent-v1"
            # Labels of the second layer repeat under different parents.
            return Clustering(
                "leiden-test",
                {p.id: (int(p.id) // 6, int(p.id) % 2) for p in subgraph.papers},
                {("6", "5"): 0.25},
                embedding_model="granite-r2-v1",
            )

    class Scorer:
        async def score(
            self, request: GraphExploreRequest, subgraph: Subgraph, archetypes: Archetypes
        ) -> Mapping[str, NodeOKScore]:
            assert archetypes.model == "archetype-v1"
            return {
                p.id: NodeOKScore(
                    total=int(p.id) / 100,
                    preset=request.score_preset,
                    active_signals=("relevance",),
                    missing_signals=(),
                    breakdown=(),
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
            return ClusterLabel(label="Generated", summary="Why.", label_source="llm")

    pipeline = GraphExplorePipeline(
        Loader(),
        intents=IntentModel(),
        engine=Engine(),
        archetypes=ArchetypeModel(),
        scorer=Scorer(),
        namer=CachedClusterNamer(Summarizer()),
    )
    response = await pipeline.run(request(allow_llm_labels=True, clustering_method="leiden"))
    assert response.provenance.model_dump(exclude={"releases", "elapsed_ms"}) == {
        "embedding_model": "granite-r2-v1",
        "intent_model": "intent-v1",
        "archetype_model": "archetype-v1",
        "naming_model": "llm-v1",
        "clustering_method": "leiden",
        "clustering_engine": "leiden-test",
    }
    top, fine = response.hierarchy
    assert [c.size for c in top.clusters] == [6, 5] and len(fine.clusters) == 4
    first = next(c for c in top.clusters if "1" in c.member_ids)
    assert first.role_counts == {"empirical": 2, "survey": 2}
    assert next(c for c in top.clusters if "6" in c.member_ids).role_counts == {}
    assert (first.label, first.summary, first.label_source) == ("Generated", "Why.", "llm")
    joint = next(e for e in response.edges if (e.citing, e.cited) == ("6", "5"))
    assert (joint.intent_label, joint.intent_confidence, joint.weight) == ("background", 0.75, 0.25)
    assert first.bridges[0].weight == 0.25
    # Without the opt-in the same pipeline names no model.
    instant = await pipeline.run(request())
    assert instant.provenance.naming_model is None


async def test_failing_optional_models_degrade_to_none() -> None:
    class FailingIntents:
        async def load(self, citations: Sequence[LoadedCitation]) -> Intents:
            raise ConnectionError

    class FailingArchetypes:
        async def load(self, papers: Sequence[LoadedPaper]) -> Archetypes:
            raise ConnectionError

    response = await GraphExplorePipeline(
        Loader(), intents=FailingIntents(), archetypes=FailingArchetypes()
    ).run(REQUEST)
    assert response.provenance.intent_model is None
    assert response.provenance.archetype_model is None
    assert all(node.archetype is None for node in response.nodes)


async def test_seeds_alone_no_papers_and_no_labels() -> None:
    response = await GraphExplorePipeline(SeedLoader()).run(REQUEST)
    assert [node.id for node in response.nodes] == ["1", "6"]
    assert {c.label for layer in response.hierarchy for c in layer.clusters} == {""}
    empty = await GraphExplorePipeline(Loader(Subgraph(()))).run(REQUEST)
    assert (empty.nodes, empty.edges, empty.hierarchy) == ((), (), ())
    quiet = await GraphExplorePipeline(Loader()).run(
        request(include_labels=False, allow_llm_labels=True, layers=4)
    )
    assert len(quiet.hierarchy) == 4
    assert {(c.label, c.keyphrases) for x in quiet.hierarchy for c in x.clusters} == {("", ())}


@pytest.mark.parametrize("limits", [{"max_nodes": 10}, {"max_edges": 20}])
async def test_a_loader_beyond_the_limits_is_an_error(limits: dict[str, int]) -> None:
    with pytest.raises(ValueError, match="limit"):
        await GraphExplorePipeline(Loader()).run(request(**limits))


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
    for definition in (
        schema["request"],
        schema["response"],
        *schema["response"]["$defs"].values(),
    ):
        assert definition["additionalProperties"] is False
