"""Keyphrases, generated labels, their cache and every way in which generation can fail."""

import asyncio
import time
from collections.abc import Awaitable, Callable
from math import log
from typing import Any, cast

import pytest

from services.graph.naming import (
    CachedClusterNamer,
    ClusterDocuments,
    ClusterLabel,
    ClusterNamingInput,
    InMemoryLabelCache,
    NullClusterSummarizer,
    extract_ctfidf_keyphrases,
    instant_label,
    label_cache_key,
)

TOPICS = {
    0: [
        "Graph Neural Networks for Link Prediction: A Novel Approach",
        "A Study of Link Prediction Using Graph Neural Networks",
        "Scalable graph neural networks based on sampling",
    ],
    1: [
        "Citation Intent Classification: A Novel Approach",
        "A Study of Citation Intent Using BERT",
        "BERT-based methods for citation intent in scientific papers",
    ],
    2: [
        "Protein Structure Prediction: A Novel Approach",
        "A Study of Protein Folding Using Cryo-EM",
        "Results on protein structure and protein folding",
    ],
}


def test_each_topic_recovers_its_own_phrases_without_boilerplate() -> None:
    found = extract_ctfidf_keyphrases(TOPICS)
    assert found[0][:2] == ("graph neural networks", "link prediction")
    assert found[1][0] == "citation intent" and "BERT" in found[1]
    assert {"protein folding", "protein structure"} <= set(found[2])
    words = {word.lower() for phrases in found.values() for p in phrases for word in p.split()}
    assert not words & {"a", "novel", "approach", "study", "using", "based", "methods", "results"}
    assert instant_label(found[0]).startswith("Graph Neural Networks · Link Prediction")
    assert instant_label(["BERT", "x-ray optics"]) == "BERT · X-ray Optics"


def test_shared_terms_rank_by_the_ctfidf_formula() -> None:
    # Both words occur three times in cluster 0, but "shared" also fills cluster 1.
    documents = {0: ["shared. zebra."] * 3, 1: ["shared. other."] * 3}
    assert 3 * log(1 + 6 / 3) > 3 * log(1 + 6 / 6)
    assert extract_ctfidf_keyphrases(documents)[0] == ("zebra", "shared")
    # A word that is frequent enough in the cluster still wins, unlike under a hard filter.
    documents[0].append("shared. " * 4)
    assert extract_ctfidf_keyphrases(documents)[0] == ("shared", "zebra")


def test_a_pair_replaces_its_words_but_not_a_more_frequent_one() -> None:
    assert extract_ctfidf_keyphrases({0: ["quantum entanglement"] * 3}) == {
        0: ("quantum entanglement",)
    }
    found = extract_ctfidf_keyphrases({0: ["quantum entanglement", "quantum", "quantum"]})
    assert found[0] == ("quantum", "quantum entanglement")
    # Two overlapping pairs become one phrase only if they mostly occur as one.
    found = extract_ctfidf_keyphrases({0: ["peer review", "peer review", "open peer review"]})
    assert found[0] == ("peer review", "open peer")
    # Contractions of stopwords are stopwords too.
    assert extract_ctfidf_keyphrases({0: ["It's yeast, that’s one's"]}) == {0: ("yeast",)}
    # No phrase crosses a stopword or punctuation, and plurals count as one word.
    found = extract_ctfidf_keyphrases({0: ["Genomes of yeast: Fungi", "genome", "genomes"]})
    assert found[0] == ("genomes", "fungi", "yeast")


def test_contractions_end_phrases_but_names_keep_their_apostrophes() -> None:
    text = "O'Reilly I'm we're don't can't let's they've I'll he'd Parkinson's. Van't Hoff Equation"
    found = extract_ctfidf_keyphrases({0: [text], 1: [text.replace("'", "’")]})
    assert set(found[0]) == {"O'Reilly", "parkinson's", "van't hoff equation"}
    assert set(found[1]) == {"O’Reilly", "parkinson’s", "van’t hoff equation"}


def test_order_does_not_matter_and_unusable_text_gets_no_phrase() -> None:
    shuffled = {key: TOPICS[key][::-1] for key in reversed(TOPICS)}
    assert extract_ctfidf_keyphrases(shuffled) == extract_ctfidf_keyphrases(TOPICS)
    assert extract_ctfidf_keyphrases({}) == {}
    assert extract_ctfidf_keyphrases({3: [], 4: ["", "The 2020 of 7", "<i>&amp;</i>"]}) == {
        3: (),
        4: (),
    }
    assert instant_label(()) == ""


def test_a_hundred_clusters_are_named_quickly() -> None:
    documents = {
        c: [f"topic{c} method{p} for graph learning in domain{c} number{p}" for p in range(40)]
        for c in range(100)
    }
    start = time.process_time()
    found = extract_ctfidf_keyphrases(documents)
    assert time.process_time() - start < 2  # About 0.1 s of CPU time, with room for a slow machine.
    assert all(f"topic{c}" in " ".join(found[c]) for c in documents)


def test_only_the_suffix_based_is_cut_from_a_compound() -> None:
    found = extract_ctfidf_keyphrases(
        {0: ["co-author", "self-study", "BERT-based", "multi-method"]}
    )
    assert set(found[0]) == {"co-author", "self-study", "BERT", "multi-method"}


class Summarizer:
    def __init__(self, reply: Callable[[ClusterNamingInput], Awaitable[ClusterLabel]]) -> None:
        self.reply = reply
        self.seen: list[ClusterNamingInput] = []
        self.model_id = "test-model"

    async def summarize(self, cluster_input: ClusterNamingInput) -> ClusterLabel:
        self.seen.append(cluster_input)
        return await self.reply(cluster_input)


async def generated(cluster: ClusterNamingInput) -> ClusterLabel:
    return ClusterLabel(
        label=f"About {cluster.keyphrases[0]}",
        long_label="Long name for " + cluster.keyphrases[0],
        label_source="llm",
    )


LAYER = {
    key: ClusterDocuments(member_ids=(str(key * 10 + 1), str(key * 10 + 2)), titles=tuple(texts))
    for key, texts in TOPICS.items()
}


async def test_generated_labels_are_opt_in_and_cached_by_content() -> None:
    cache, summarizer = InMemoryLabelCache(), Summarizer(generated)
    namer = CachedClusterNamer(summarizer, cache)
    (instant,) = await namer.name([LAYER])
    assert not summarizer.seen
    assert instant[1].label.label_source == "ctfidf" and instant[1].label.long_label is None
    # Both layers hold the same clusters, so each needs only one label.
    unchanged = {i: docs.model_copy(update={"parent_id": i}) for i, docs in LAYER.items()}
    first = await namer.name([LAYER, unchanged], allow_llm=True)
    assert len(summarizer.seen) == 3
    assert first[0] == first[1]
    assert first[0][1].label == ClusterLabel(
        label="About citation intent",
        long_label="Long name for citation intent",
        label_source="llm",
    )
    assert first[0][1].keyphrases == instant[1].keyphrases
    # Another process with the same cache, and members in another order.
    reordered = {
        key: docs.model_copy(update={"member_ids": docs.member_ids[::-1]})
        for key, docs in LAYER.items()
    }
    again = await CachedClusterNamer(summarizer, cache).name([reordered], allow_llm=True)
    assert len(summarizer.seen) == 3 and again[0] == first[0]
    # A new prompt or model must not reuse them.
    await CachedClusterNamer(summarizer, cache, prompt_version="v2").name([LAYER], allow_llm=True)
    summarizer.model_id = "newer-model"
    await namer.name([LAYER], allow_llm=True)
    assert len(summarizer.seen) == 9


async def test_children_cannot_reuse_parent_or_sibling_names_even_from_cache() -> None:
    async def reply(cluster: ClusterNamingInput) -> ClusterLabel:
        short, long = {
            "1": ("Parent", "Parent topic"),
            "2": ("PARENT", "Distinct long name"),
            "4": ("Child", "First child topic"),
            "6": ("Another", "First Child Topic"),
        }[cluster.member_ids[0]]
        return ClusterLabel(label=short, long_label=long, label_source="llm")

    provider = Summarizer(reply)
    namer = CachedClusterNamer(provider)
    parent = ClusterDocuments(member_ids=tuple("1234567"), titles=("Citation analysis",))
    children = {
        i: ClusterDocuments(
            member_ids=(str(i), str(i + 1)), parent_id=0, titles=("Citation networks",)
        )
        for i in (2, 4, 6)
    }
    for generate in (True, False):
        top, fine = await namer.name([{0: parent}, children], allow_llm=generate)
        assert top[0].label.label == "Parent"
        assert [x.label.label_source for x in fine.values()] == ["ctfidf", "llm", "ctfidf"]
    assert len(provider.seen) == 4


async def test_fallback_collisions_expire_only_where_the_pair_conflicts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def reply(cluster: ClusterNamingInput) -> ClusterLabel:
        return ClusterLabel(
            label="Graph Neural Networks" if len(provider.seen) <= 2 else "Message Passing",
            label_source="llm",
        )

    now = 100.0
    monkeypatch.setattr("services.graph.naming.monotonic", lambda: now)
    provider = Summarizer(reply)
    namer = CachedClusterNamer(provider)

    def topic(ids: str, text: str, parent: int | None = None) -> ClusterNamingInput:
        return ClusterNamingInput(
            member_ids=tuple(ids), titles=(text,), keyphrases=(text,), parent_id=parent
        )

    parent = {0: topic("123", "networks")}
    children = {0: topic("12", "graphs", 0), 1: topic("3", "graph neural networks", 0)}
    for generate in (True, False, True):
        top, fine = await namer.name_prepared([parent, children], allow_llm=generate)
        assert top[0].label.label == "Networks"
        assert [x.label.label for x in fine.values()] == ["Graphs", "Graph Neural Networks"]
    assert len(provider.seen) == 2

    now += 61.0
    # Same evidence without the conflicting child is still a valid cache hit.
    (solo,) = await namer.name_prepared([parent], allow_llm=True)
    assert solo[0].label.label == "Graph Neural Networks" and len(provider.seen) == 2
    top, fine = await namer.name_prepared([parent, children], allow_llm=True)
    assert len(provider.seen) == 4 and top[0].label.label == "Message Passing"
    assert fine[0].label.label == "Graphs"


async def test_a_null_summarizer_only_gives_instant_labels() -> None:
    namer = CachedClusterNamer(NullClusterSummarizer())
    assert namer.model_id is None
    assert await namer.name([LAYER], allow_llm=True) == await namer.name([LAYER])


async def test_a_lone_paper_or_missing_text_needs_no_model() -> None:
    summarizer = Summarizer(generated)
    layer = {
        0: ClusterDocuments(member_ids=("1",), titles=("Citation intent",)),
        1: ClusterDocuments(member_ids=("2", "3"), titles=()),
    }
    (named,) = await CachedClusterNamer(summarizer).name([layer], allow_llm=True)
    assert not summarizer.seen
    assert [named[key].label.label for key in (0, 1)] == ["Citation Intent", ""]


async def test_the_number_of_model_calls_is_limited() -> None:
    async def failing(cluster: ClusterNamingInput) -> ClusterLabel:
        raise ConnectionError

    cache = InMemoryLabelCache()
    coarse = {0: ClusterDocuments(member_ids=("1", "2"), titles=("Citation intent",))}
    broken, summarizer = Summarizer(failing), Summarizer(generated)
    # A failed call costs money too.
    await CachedClusterNamer(broken, cache, max_calls=2).name([coarse, LAYER], allow_llm=True)
    assert len(broken.seen) == 2
    namer = CachedClusterNamer(summarizer, cache, max_calls=2)
    first = await namer.name([coarse, LAYER], allow_llm=True)
    assert len(summarizer.seen) == 2
    # The coarse layer comes first, and the rest keep their keyphrases.
    assert first[0][0].label.label_source == "llm"
    assert [first[1][i].label.label_source for i in range(3)] == ["llm", "ctfidf", "ctfidf"]
    # Cached labels cost no call, so the next graph gets the others.
    again = await namer.name([coarse, LAYER], allow_llm=True)
    assert len(summarizer.seen) == 4
    assert {name.label.label_source for name in again[1].values()} == {"llm"}


async def test_a_slow_cache_does_not_give_the_calls_to_a_finer_layer() -> None:
    class Slow(InMemoryLabelCache):
        async def get(self, cache_key: str) -> ClusterLabel | None:
            if not self.asked:
                self.asked = True  # The coarse cluster is looked up first.
                await asyncio.sleep(0.05)
            return None

        asked = False

    coarse = {0: ClusterDocuments(member_ids=("1", "2"), titles=("Citation intent",))}
    namer = CachedClusterNamer(Summarizer(generated), Slow(), max_calls=1)
    top, fine = await namer.name([coarse, LAYER], allow_llm=True)
    assert top[0].label.label_source == "llm"
    assert {name.label.label_source for name in fine.values()} == {"ctfidf"}


def test_cache_key_covers_every_part_unambiguously() -> None:
    def key(
        members: tuple[str, ...] = ("1", "2"),
        phrases: tuple[str, ...] = ("a",),
        titles: tuple[str, ...] = ("One", "Two"),
        version: str = "v1",
    ) -> str:
        cluster = ClusterNamingInput(member_ids=members, keyphrases=phrases, titles=titles)
        return label_cache_key(cluster, version)

    assert key() == key(members=("2", "1")) and len(key()) == 64
    others = {
        key(members=("12",)),
        key(phrases=("b",)),
        key(titles=("One", "Three")),
        key(titles=("Two", "One")),  # the first ones matter most
        key(titles=("OneTwo",)),
        key(version="v2"),
    }
    assert len(others) == 6 and key() not in others


async def test_a_full_cache_drops_the_least_recently_used_label() -> None:
    cache = InMemoryLabelCache(max_entries=2)
    label = ClusterLabel(label="x", label_source="llm")
    await cache.put("a", label)
    await cache.put("b", label)
    assert await cache.get("a") == label
    await cache.put("c", label)
    assert await cache.get("b") is None and await cache.get("a") == label


async def test_a_failed_or_late_label_falls_back_alone(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def reply(cluster: ClusterNamingInput) -> ClusterLabel:
        if "citation intent" in cluster.keyphrases:
            raise RuntimeError("secret upstream body")
        if "protein folding" in cluster.keyphrases:
            await asyncio.sleep(30)
        return await generated(cluster)

    cache = InMemoryLabelCache()
    provider = Summarizer(reply)
    namer = CachedClusterNamer(provider, cache, budget=0.2)
    async with asyncio.timeout(5):
        (named,) = await namer.name([LAYER], allow_llm=True)
    assert [named[key].label.label_source for key in (0, 1, 2)] == ["llm", "ctfidf", "ctfidf"]
    assert named[1].label.label == instant_label(named[1].keyphrases)
    assert "RuntimeError" in caplog.text and "TimeoutError" in caplog.text
    assert "secret" not in caplog.text
    provider.reply = generated
    assert (await namer.name([LAYER], allow_llm=True))[0] == named
    assert len(provider.seen) == 3
    monkeypatch.setattr("services.graph.naming.monotonic", lambda: float("inf"))
    (named,) = await namer.name([LAYER], allow_llm=True)
    assert len(provider.seen) == 5
    assert {name.label.label_source for name in named.values()} == {"llm"}


@pytest.mark.parametrize(
    "limits",
    [
        {"budget": 0},
        {"budget": float("nan")},
        {"budget": float("inf")},
        {"concurrency": 0},
        {"max_titles": 0},
        {"max_calls": 0},
    ],
)
def test_limits_that_allow_no_label_are_refused(limits: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="must be positive"):
        CachedClusterNamer(**limits)


async def test_a_generated_label_is_stored_without_outer_spaces() -> None:
    async def padded(cluster: ClusterNamingInput) -> ClusterLabel:
        return ClusterLabel(label="  Citation intent\n", label_source="llm")

    cache = InMemoryLabelCache()
    for summarizer in (Summarizer(padded), Summarizer(generated)):
        # The second summarizer is not asked, so its label comes from the cache.
        namer = CachedClusterNamer(summarizer, cache)
        (named,) = await namer.name([{1: LAYER[1]}], allow_llm=True)
        assert (named[1].label.label, named[1].label.long_label) == ("Citation intent", None)
    assert not summarizer.seen


@pytest.mark.parametrize(
    "output",
    [
        None,
        "Citation intent",
        {"label": "Citation intent"},
        {"label": "  ", "label_source": "llm"},
        {"label": "x" * 201, "label_source": "llm"},
        {"label": "Citation intent", "long_label": "x" * 201, "label_source": "llm"},
        ClusterLabel.model_construct(label="x" * 201, long_label=None, label_source="llm"),
        ClusterLabel.model_construct(label=None, long_label=None, label_source="llm"),
    ],
)
async def test_unusable_output_falls_back_to_keyphrases(output: object) -> None:
    async def reply(cluster: ClusterNamingInput) -> ClusterLabel:
        return cast(ClusterLabel, output)

    class Store(InMemoryLabelCache):
        async def get(self, cache_key: str) -> ClusterLabel | None:
            return cast(ClusterLabel | None, output)

    (named,) = await CachedClusterNamer(Summarizer(reply)).name([LAYER], allow_llm=True)
    assert {name.label.label_source for name in named.values()} == {"ctfidf"}
    # From a cache it is ignored, and the label is generated again.
    (named,) = await CachedClusterNamer(Summarizer(generated), Store()).name(
        [LAYER], allow_llm=True
    )
    assert {name.label.label_source for name in named.values()} == {"llm"}


def test_an_instant_label_leaves_out_phrases_beyond_the_limit() -> None:
    word = "x" * 40
    phrases = [" ".join([word] * 3), " ".join([word] * 3), "short"]
    assert instant_label(phrases) == " ".join(["X" + word[1:]] * 3)


async def test_the_concurrency_limit_covers_the_cache() -> None:
    running, most = 0, 0

    class Slow(InMemoryLabelCache):
        async def get(self, cache_key: str) -> ClusterLabel | None:
            nonlocal running, most
            running += 1
            most = max(most, running)
            await asyncio.sleep(0)
            running -= 1
            return None

    layer = {i: LAYER[0].model_copy(update={"member_ids": (str(i + 1), "99")}) for i in range(20)}
    namer = CachedClusterNamer(Summarizer(generated), Slow(), concurrency=3)
    await namer.name([layer], allow_llm=True)
    assert most == 3


async def test_a_broken_cache_does_not_matter() -> None:
    class Broken:
        async def get(self, cache_key: str) -> ClusterLabel | None:
            raise ConnectionError

        async def put(self, cache_key: str, label: ClusterLabel) -> None:
            raise ConnectionError

    (named,) = await CachedClusterNamer(Summarizer(generated), Broken()).name(
        [LAYER], allow_llm=True
    )
    assert {name.label.label_source for name in named.values()} == {"llm"}


async def test_cancelling_the_request_stops_generation_without_delaying_retry() -> None:
    started, stopped = asyncio.Event(), asyncio.Event()

    async def hang(cluster: ClusterNamingInput) -> ClusterLabel:
        started.set()
        try:
            await asyncio.sleep(30)
        finally:
            stopped.set()
        raise AssertionError

    provider = Summarizer(hang)
    namer = CachedClusterNamer(provider)
    task = asyncio.create_task(namer.name([LAYER], allow_llm=True))
    async with asyncio.timeout(5):
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert stopped.is_set()
    provider.reply = generated
    (retry,) = await namer.name([LAYER], allow_llm=True)
    assert all(item.label.label_source == "llm" for item in retry.values())


async def test_cancelling_one_caller_keeps_generation_for_the_other() -> None:
    started, release = asyncio.Event(), asyncio.Event()

    async def reply(cluster: ClusterNamingInput) -> ClusterLabel:
        started.set()
        await release.wait()
        return await generated(cluster)

    provider = Summarizer(reply)
    namer = CachedClusterNamer(provider)
    inputs = namer.prepare_inputs([{0: LAYER[0]}])
    async with asyncio.timeout(5):
        first = asyncio.create_task(namer.name_prepared(inputs, allow_llm=True))
        second = asyncio.create_task(namer.name_prepared(inputs, allow_llm=True))
        await started.wait()
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        release.set()
        (named,) = await second
    assert named[0].label.label_source == "llm"
    assert provider.seen == [inputs[0][0]]
